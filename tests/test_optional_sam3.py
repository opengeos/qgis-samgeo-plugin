"""The plugin without a working ``sam3`` package, as on macOS.

``sam3`` imports ``triton``, which has no macOS wheels.
"""

import os
import types
from unittest.mock import MagicMock

import pytest

from samgeo_plugin import _samgeo_lib
from samgeo_plugin import samgeo_plugin as sp
from samgeo_plugin.core import python_manager, uv_manager, venv_manager


@pytest.fixture
def venv(monkeypatch, tmp_path):
    """A venv with all packages in place, on a platform the test can set."""
    packages = tmp_path / "site-packages"
    for name in ("torch", "torchvision", "samgeo", "sam3"):
        (packages / name).mkdir(parents=True)
    monkeypatch.setattr(venv_manager, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(venv_manager, "VENV_DIR", str(tmp_path))
    monkeypatch.setattr(venv_manager, "DEPS_HASH_FILE", str(tmp_path / "hash.txt"))
    monkeypatch.setattr(venv_manager, "CUDA_FLAG_FILE", str(tmp_path / "cuda.txt"))
    monkeypatch.setattr(
        venv_manager, "get_venv_site_packages", lambda *_args: str(packages)
    )
    monkeypatch.setattr(venv_manager, "venv_exists", lambda *_args: True)
    monkeypatch.setattr(python_manager, "standalone_python_exists", lambda: True)
    monkeypatch.setattr(uv_manager, "uv_exists", lambda: True)
    monkeypatch.setattr(venv_manager, "_log_system_info", lambda: None)
    monkeypatch.setattr(venv_manager, "_get_subprocess_kwargs", lambda: {})
    monkeypatch.setattr(venv_manager, "cleanup_old_venv_directories", lambda: [])
    return packages


def set_platform(monkeypatch, platform):
    monkeypatch.setattr(venv_manager, "sys", types.SimpleNamespace(platform=platform))


def break_packages(monkeypatch, *names):
    """Make the import check of these packages fail."""

    def run(cmd, **_kwargs):
        failed = any(f"import {name}" in cmd[-1] for name in names)
        error = "No module named 'triton'" if failed else ""
        return types.SimpleNamespace(returncode=int(failed), stdout="", stderr=error)

    monkeypatch.setattr(venv_manager.subprocess, "run", run)


@pytest.mark.parametrize(
    "platform, verified", [("darwin", True), ("win32", True), ("linux", False)]
)
def test_broken_sam3(monkeypatch, venv, platform, verified):
    set_platform(monkeypatch, platform)
    break_packages(monkeypatch, "sam3")
    success, message = venv_manager.verify_venv()
    assert success is verified
    assert "sam3" in message


def test_other_packages_are_still_required_on_macos(monkeypatch, venv):
    set_platform(monkeypatch, "darwin")
    break_packages(monkeypatch, "transformers")
    assert venv_manager.verify_venv()[0] is False


@pytest.mark.parametrize(
    "platform, ready", [("darwin", True), ("win32", True), ("linux", False)]
)
def test_status_without_sam3_folder(monkeypatch, venv, platform, ready):
    """An optional package that could not be installed must not block the panel."""
    set_platform(monkeypatch, platform)
    os.rmdir(venv / "sam3")
    venv_manager._write_deps_hash()
    assert venv_manager.get_venv_status()[0] is ready


def test_failed_verification_is_not_ready(monkeypatch, venv):
    set_platform(monkeypatch, "darwin")
    monkeypatch.setattr(
        venv_manager, "install_dependencies", lambda **_kwargs: (True, "ok")
    )
    # From an earlier install that worked
    venv_manager._write_deps_hash()

    break_packages(monkeypatch, "transformers")
    assert venv_manager.create_venv_and_install()[0] is False
    # The panel asks for the status more than once.
    assert venv_manager.get_venv_status()[0] is False
    assert venv_manager.get_venv_status()[0] is False

    break_packages(monkeypatch)
    assert venv_manager.create_venv_and_install()[0] is True
    assert venv_manager.get_venv_status()[0] is True


def test_install_stops_when_the_old_hash_stays(monkeypatch, venv):
    """With the old hash in place, a failed install would look ready."""
    installs = []
    monkeypatch.setattr(
        venv_manager,
        "install_dependencies",
        lambda **_kwargs: installs.append(1) or (True, "ok"),
    )
    venv_manager._write_deps_hash()

    remove = os.remove

    def remove_others(path):
        if path == venv_manager.DEPS_HASH_FILE:
            raise PermissionError("in use")
        remove(path)

    monkeypatch.setattr(os, "remove", remove_others)
    success, message = venv_manager.create_venv_and_install()
    assert success is False
    assert "in use" in message
    assert installs == []


def test_install_fails_when_the_hash_cannot_be_written(monkeypatch, venv, tmp_path):
    """Without the hash, the install would look incomplete after a restart."""
    monkeypatch.setattr(
        venv_manager, "install_dependencies", lambda **_kwargs: (True, "ok")
    )
    break_packages(monkeypatch)
    hash_file = tmp_path / "no-folder" / "hash.txt"
    (tmp_path / "no-folder").touch()
    monkeypatch.setattr(venv_manager, "DEPS_HASH_FILE", str(hash_file))
    monkeypatch.setattr(venv_manager, "_remove_deps_hash", lambda: None)
    success, message = venv_manager.create_venv_and_install()
    assert success is False
    assert str(hash_file) in message


@pytest.mark.parametrize(
    "backend, weights, meta_available, used",
    [
        ("meta", "facebook/sam3", False, "transformers"),
        ("meta", "facebook/sam3", True, "meta"),
        ("transformers", "facebook/sam3", False, "transformers"),
        # The transformers backend cannot load SAM 3.1.
        ("meta", "facebook/sam3.1", False, "meta"),
    ],
)
def test_backend_fallback(monkeypatch, backend, weights, meta_available, used):
    library = types.SimpleNamespace(
        SamGeo3=MagicMock(),
        samgeo3=types.SimpleNamespace(SAM3_META_AVAILABLE=meta_available),
    )
    monkeypatch.setattr(_samgeo_lib, "get_samgeo", lambda: library)
    plugin = sp.SamGeoPlugin(MagicMock())
    for name in (
        "progress_bar model_status weights_combo model_combo backend_combo "
        "device_combo conf_spin interactive_check"
    ).split():
        setattr(plugin, name, MagicMock())
    plugin.model_combo.currentText.return_value = "SamGeo3 (SAM3)"
    plugin.weights_combo.currentData.return_value = weights
    plugin.backend_combo.currentText.return_value = backend

    plugin.load_model()

    assert library.SamGeo3.call_args.kwargs["backend"] == used
    if used != backend:
        plugin.backend_combo.setCurrentText.assert_called_once_with(used)
        assert used in plugin.model_status.setText.call_args[0][0]
    else:
        plugin.backend_combo.setCurrentText.assert_not_called()
