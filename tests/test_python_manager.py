"""Tests for the download of the standalone Python."""

from samgeo_plugin.core import python_manager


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
