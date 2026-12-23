"""Tests for keeping the CUDA build of torch during dependency installs."""

import re
import types

import pytest

from samgeo_plugin.core import python_manager, uv_manager, venv_manager

# Newest versions on each index. The CUDA index is behind PyPI.
CUDA_INDEX = {"torch": "2.14.1+cu126", "torchvision": "0.29.1+cu126"}
PYPI = {
    "torch": "2.16.0+cpu",
    "torchvision": "0.29.2+cpu",
    "segment-geospatial": "1.6.0",
    "triton-windows": "3.9.0",
    "sam3": "0.1.4",
    "psutil": "7.2.2",
    "scikit-image": "0.26.0",
    "scikit-learn": "1.9.1",
    "transformers": "5.27.1",
}


def _name(argument):
    """Return the package name of a requirement such as ``torch>=2.0.0``."""
    return re.split("[><=]", argument)[0]


class FakeUv:
    """Applies ``uv pip install`` commands to a dict of installed versions.

    Follows uv's upgrade rule: ``--upgrade`` moves the named packages and all
    of their dependencies (here torch and torchvision) to the newest version,
    ``--upgrade-package`` only the package it names.
    """

    def __init__(self, installed, broken_package=None):
        self.installed = dict(installed)
        self.broken_package = broken_package

    def __call__(self, cmd, **_kwargs):
        named = {_name(argument) for argument in cmd} & set(PYPI)
        if self.broken_package in named:
            error = f"error: Failed to build {self.broken_package}"
            return venv_manager._PipResult(1, "", error)

        index = CUDA_INDEX if "--index-url" in cmd else PYPI
        upgraded = {
            _name(value)
            for flag, value in zip(cmd, cmd[1:])
            if flag == "--upgrade-package"
        }
        for name in named | {"torch", "torchvision"}:
            if name not in self.installed or "--upgrade" in cmd or name in upgraded:
                self.installed[name] = index[name]
        return venv_manager._PipResult(0, "", "")


def _install(monkeypatch, tmp_path, uv, platform="win32", cuda_enabled=True):
    """Run the dependency install on a machine with an NVIDIA GPU."""
    fake_sys = types.SimpleNamespace(platform=platform, version_info=(3, 12, 10))
    monkeypatch.setattr(venv_manager, "sys", fake_sys)
    monkeypatch.setattr(venv_manager, "venv_exists", lambda _venv_dir: True)
    monkeypatch.setattr(venv_manager, "_get_subprocess_kwargs", lambda: {})
    monkeypatch.setattr(venv_manager, "_is_cpu_torch_installed", lambda *_args: False)
    monkeypatch.setattr(
        venv_manager,
        "detect_nvidia_gpu",
        lambda: (True, {"compute_cap": 8.9, "driver_version": "566.36"}),
    )
    monkeypatch.setattr(venv_manager, "_run_pip_install", uv)
    monkeypatch.setattr(uv_manager, "uv_exists", lambda: True)
    return venv_manager.install_dependencies(
        venv_dir=str(tmp_path), cuda_enabled=cuda_enabled
    )


def test_batch_install_keeps_the_cuda_torch(monkeypatch, tmp_path):
    uv = FakeUv({"segment-geospatial": "1.5.0"})

    assert _install(monkeypatch, tmp_path, uv)[0]

    assert uv.installed["torch"] == "2.14.1+cu126"
    assert uv.installed["torchvision"] == "0.29.1+cu126"
    assert uv.installed["segment-geospatial"] == "1.6.0"


def test_retry_without_an_optional_package_keeps_the_cuda_torch(monkeypatch, tmp_path):
    uv = FakeUv({"segment-geospatial": "1.5.0"}, broken_package="triton-windows")

    assert _install(monkeypatch, tmp_path, uv)[0]

    assert "triton-windows" not in uv.installed
    assert uv.installed["torch"] == "2.14.1+cu126"
    assert uv.installed["segment-geospatial"] == "1.6.0"


@pytest.mark.parametrize("platform, cuda_enabled", [("win32", False), ("linux", True)])
def test_other_installs_still_upgrade_torch(
    monkeypatch, tmp_path, platform, cuda_enabled
):
    # On Linux PyPI's torch is a CUDA build too, and newer than the cu124 one.
    uv = FakeUv({"torch": "2.10.0"})

    assert _install(monkeypatch, tmp_path, uv, platform, cuda_enabled)[0]

    assert uv.installed["torch"] == PYPI["torch"]


def test_cuda_marker_is_not_written_when_the_smoke_test_fails(monkeypatch, tmp_path):
    flag_file = str(tmp_path / "cuda_installed.txt")
    monkeypatch.setattr(venv_manager, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(venv_manager, "CUDA_FLAG_FILE", flag_file)
    monkeypatch.setattr(venv_manager, "DEPS_HASH_FILE", str(tmp_path / "hash.txt"))
    monkeypatch.setattr(python_manager, "standalone_python_exists", lambda: True)
    monkeypatch.setattr(uv_manager, "uv_exists", lambda: True)
    monkeypatch.setattr(venv_manager, "venv_exists", lambda: True)
    monkeypatch.setattr(
        venv_manager, "install_dependencies", lambda **_kwargs: (True, "installed")
    )
    monkeypatch.setattr(venv_manager, "verify_venv", lambda **_kwargs: (True, "ready"))
    monkeypatch.setattr(venv_manager, "_verify_cuda_in_venv", lambda _venv_dir: False)

    assert venv_manager.create_venv_and_install(cuda_enabled=True)[0]

    assert venv_manager._read_cuda_flag() == "cuda_fallback"
