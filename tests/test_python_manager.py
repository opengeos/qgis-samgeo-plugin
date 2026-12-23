"""Tests for the download of the standalone Python."""

import types

import pytest

from samgeo_plugin.core import python_manager, uv_manager, venv_manager


def _add_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")


@pytest.fixture
def python_3_13(tmp_path, monkeypatch):
    """Return a function that installs the files of a standalone Python 3.13."""

    def install(platform, qgis_python):
        fake_sys = types.SimpleNamespace(platform=platform, version_info=qgis_python)
        for module in (python_manager, venv_manager):
            monkeypatch.setattr(module, "sys", fake_sys)
            monkeypatch.setattr(module, "CACHE_DIR", str(tmp_path))
        standalone = tmp_path / "python_standalone"
        monkeypatch.setattr(python_manager, "STANDALONE_DIR", str(standalone))
        monkeypatch.setattr(venv_manager, "VENV_DIR", str(tmp_path / "venv"))
        names = ("bin/python3", "bin/python3.13")
        if platform == "win32":
            names = ("python.exe", "python313.dll")
        for name in names:
            _add_file(standalone / "python" / name)
        return tmp_path

    return install


def test_python_3_14_is_downloaded_from_a_release_that_has_it(monkeypatch):
    monkeypatch.setattr(python_manager, "get_qgis_python_version", lambda: (3, 14))
    monkeypatch.setattr(
        python_manager,
        "_get_platform_info",
        lambda: ("x86_64-pc-windows-msvc", ".tar.gz"),
    )

    assert python_manager.get_download_url() == (
        "https://github.com/astral-sh/python-build-standalone/releases/download/"
        "20260718/cpython-3.14.6+20260718-x86_64-pc-windows-msvc-install_only.tar.gz"
    )


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_standalone_python_must_have_the_version_of_qgis(python_3_13, platform):
    python_3_13(platform, types.SimpleNamespace(major=3, minor=14))
    assert not python_manager.standalone_python_exists()


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_standalone_python_of_the_same_version_is_kept(python_3_13, platform):
    python_3_13(platform, types.SimpleNamespace(major=3, minor=13))
    assert python_manager.standalone_python_exists()


def test_windows_venv_from_an_older_standalone_python_is_not_ready(
    python_3_13, monkeypatch
):
    cache = python_3_13("win32", types.SimpleNamespace(major=3, minor=14))
    _add_file(cache / "venv" / "Scripts" / "python.exe")
    monkeypatch.setattr(
        venv_manager, "_quick_check_packages", lambda: (True, "All packages found")
    )
    assert not venv_manager.get_venv_status()[0]


def test_install_replaces_an_older_standalone_python_and_its_venv(
    python_3_13, monkeypatch
):
    cache = python_3_13("linux", types.SimpleNamespace(major=3, minor=14, micro=6))
    _add_file(cache / "venv" / "bin" / "python3")
    left_over = []  # Content of the cache folder at each download

    def download(**_kwargs):
        left_over.append([path.name for path in cache.iterdir()])
        return False, "offline"

    monkeypatch.setattr(python_manager, "download_python_standalone", download)

    assert not venv_manager.create_venv_and_install()[0]

    assert left_over == [[]]
