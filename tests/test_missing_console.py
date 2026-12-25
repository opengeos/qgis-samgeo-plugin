"""QGIS on Windows has no console, so sys.stdout and sys.stderr can be None."""

import sys
import types

import pytest

from samgeo_plugin import _samgeo_lib


@pytest.fixture
def cached_samgeo(monkeypatch):
    """Let get_samgeo() return a stand-in library without importing it."""
    library = types.ModuleType("samgeo")
    monkeypatch.setattr(_samgeo_lib, "_CACHED", library)
    return library


@pytest.mark.parametrize("name", ["stdout", "stderr"])
def test_missing_stream_is_replaced(monkeypatch, cached_samgeo, name):
    monkeypatch.setattr(sys, name, None)
    assert _samgeo_lib.get_samgeo() is cached_samgeo

    stream = getattr(sys, name)
    assert stream.isatty() is False
    # Progress bars draw with characters that a Windows code page may lack.
    stream.write("\r 50%|█████     | ✓")
    stream.flush()


def test_streams_are_replaced_before_samgeo_is_imported(monkeypatch):
    seen = []

    def import_module(name):
        seen.append((name, sys.stderr is not None))
        return types.ModuleType(name)

    monkeypatch.setattr(_samgeo_lib, "_CACHED", None)
    monkeypatch.setattr(_samgeo_lib, "_ensure_venv_on_path", lambda: False)
    monkeypatch.setattr(_samgeo_lib.importlib, "import_module", import_module)
    monkeypatch.setattr(sys, "stderr", None)
    _samgeo_lib.get_samgeo()
    assert seen == [("samgeo", True)]


def test_existing_streams_are_kept(cached_samgeo):
    before = sys.stdout, sys.stderr
    _samgeo_lib.get_samgeo()
    assert (sys.stdout, sys.stderr) == before
