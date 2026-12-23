"""Unit tests for the PROJ setup in ``core.venv_manager``."""

import os
import sqlite3
from contextlib import closing

import pytest

from samgeo_plugin.core import venv_manager as vm


def make_proj_db(folder, major, minor):
    """Write a proj.db that holds only its layout version."""
    folder.mkdir(parents=True)
    db = sqlite3.connect(folder / "proj.db")
    db.execute("CREATE TABLE metadata (key TEXT, value TEXT)")
    db.executemany(
        "INSERT INTO metadata VALUES (?, ?)",
        [
            ("DATABASE.LAYOUT.VERSION.MAJOR", str(major)),
            ("DATABASE.LAYOUT.VERSION.MINOR", str(minor)),
        ],
    )
    db.commit()
    db.close()
    return str(folder)


@pytest.fixture
def site_packages(tmp_path, monkeypatch):
    """A venv whose wheels ship layout 1.6, and no PROJ or GDAL variables set."""
    for name in ("PROJ_DATA", "PROJ_LIB", "GDAL_DATA"):
        # Set first, so that monkeypatch also removes what the code sets.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    site = tmp_path / "site packages"
    make_proj_db(site / "pyproj" / "proj_dir" / "share" / "proj", 1, 6)
    return site


def use_qgis_proj(monkeypatch, path):
    monkeypatch.setenv("PROJ_DATA", path)
    monkeypatch.setenv("PROJ_LIB", path)


def test_leaves_proj_data_unset(site_packages):
    vm._fix_proj_data(str(site_packages))
    assert "PROJ_DATA" not in os.environ
    assert "PROJ_LIB" not in os.environ


@pytest.mark.parametrize("major, minor", [(1, 7), (1, 6), (2, 0), (0, 9)])
def test_keeps_qgis_proj_data(site_packages, tmp_path, monkeypatch, major, minor):
    qgis = make_proj_db(tmp_path / "qgis", major, minor)
    use_qgis_proj(monkeypatch, qgis)
    vm._fix_proj_data(str(site_packages))
    assert os.environ["PROJ_DATA"] == qgis
    assert os.environ["PROJ_LIB"] == qgis


def test_uses_the_newest_venv_proj_data_when_qgis_has_an_older_one(
    site_packages, tmp_path, monkeypatch
):
    newest = make_proj_db(site_packages / "rasterio" / "proj_data", 1, 10)
    use_qgis_proj(monkeypatch, make_proj_db(tmp_path / "qgis", 1, 4))
    vm._fix_proj_data(str(site_packages))
    assert os.environ["PROJ_DATA"] == newest
    assert os.environ["PROJ_LIB"] == newest


def test_reads_proj_lib_when_proj_data_is_not_set(site_packages, tmp_path, monkeypatch):
    qgis = make_proj_db(tmp_path / "qgis", 1, 7)
    monkeypatch.setenv("PROJ_LIB", qgis)
    vm._fix_proj_data(str(site_packages))
    assert "PROJ_DATA" not in os.environ
    assert os.environ["PROJ_LIB"] == qgis


def test_finds_the_qgis_database_in_a_list_of_folders(
    site_packages, tmp_path, monkeypatch
):
    qgis = make_proj_db(tmp_path / "qgis", 1, 7)
    grids = tmp_path / "grids"
    grids.mkdir()
    folders = os.pathsep.join([str(grids), qgis])
    use_qgis_proj(monkeypatch, folders)
    vm._fix_proj_data(str(site_packages))
    assert os.environ["PROJ_DATA"] == folders


def test_keeps_proj_data_when_its_version_cannot_be_read(
    site_packages, tmp_path, monkeypatch
):
    broken = tmp_path / "qgis"
    broken.mkdir()
    (broken / "proj.db").write_text("not a database")
    use_qgis_proj(monkeypatch, str(broken))
    vm._fix_proj_data(str(site_packages))
    assert os.environ["PROJ_DATA"] == str(broken)


def test_skips_a_venv_copy_with_another_major_version(
    site_packages, tmp_path, monkeypatch
):
    make_proj_db(site_packages / "rasterio" / "proj_data", 2, 0)
    use_qgis_proj(monkeypatch, make_proj_db(tmp_path / "qgis", 1, 4))
    vm._fix_proj_data(str(site_packages))
    pyproj = site_packages / "pyproj" / "proj_dir" / "share" / "proj"
    assert os.environ["PROJ_DATA"] == str(pyproj)


def test_skips_a_venv_copy_without_a_version_number(
    site_packages, tmp_path, monkeypatch
):
    broken = make_proj_db(site_packages / "rasterio" / "proj_data", 1, 10)
    with closing(sqlite3.connect(os.path.join(broken, "proj.db"))) as db:
        db.execute("UPDATE metadata SET value = NULL")
        db.commit()
    use_qgis_proj(monkeypatch, make_proj_db(tmp_path / "qgis", 1, 4))
    vm._fix_proj_data(str(site_packages))
    pyproj = site_packages / "pyproj" / "proj_dir" / "share" / "proj"
    assert os.environ["PROJ_DATA"] == str(pyproj)
