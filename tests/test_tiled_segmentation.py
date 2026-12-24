"""Tiled text segmentation in the background thread."""

import os
import sys
import threading
import time
import types
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QMainWindow

from samgeo_plugin import _samgeo_lib
from samgeo_plugin import samgeo_plugin as sp
from samgeo_plugin.workers import tiled_segmentation_worker as tsw


def tqdm(iterable, **_kwargs):
    """The name that samgeo loops over its tiles with."""
    return iterable


LIBRARY_TQDM = tqdm


class FakeSam3:
    """Has the tile loop of ``samgeo.SamGeo3.generate_masks_tiled``."""

    n_tiles = 4
    failing_tile = None
    after_tiles = staticmethod(lambda: None)

    def __init__(self):
        self.masks = None
        self.thread = None
        self.options = None
        self.tiles = []
        self.hold = threading.Event()
        self.hold.set()

    def generate_masks_tiled(self, source, output, verbose, **options):
        self.thread = threading.get_ident()
        self.options = options
        for tile in tqdm(range(self.n_tiles), desc="Processing tiles"):
            try:
                self.tiles.append(tile)
                self.hold.wait(10)
                if tile == self.failing_tile:
                    raise RuntimeError("out of memory")
            except Exception as e:
                print(f"Warning: Failed to process tile ({tile}, 0): {e}")
                continue
        self.after_tiles()
        with open(output, "w") as f:
            f.write("mask")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def plugin(app, monkeypatch, tmp_path):
    window = QMainWindow()
    iface = MagicMock()
    iface.mainWindow.return_value = window
    plugin = sp.SamGeoPlugin(iface)
    plugin.dock_widget = plugin.create_dock_widget()
    plugin.sam = FakeSam3()
    plugin.errors = []
    monkeypatch.setattr(plugin, "show_error", plugin.errors.append)

    source = tmp_path / "image.tif"
    source.touch()
    plugin.current_image_path = str(source)
    layer = MagicMock()
    layer.width.return_value = 1000
    layer.height.return_value = 1000
    layer.featureCount.return_value = 7
    monkeypatch.setattr(sp, "QgsRasterLayer", MagicMock(return_value=layer))
    monkeypatch.setattr(sp, "QgsVectorLayer", MagicMock(return_value=layer))
    plugin.output = tmp_path / "out.tif"
    plugin.output_path_edit.setText(str(plugin.output))
    plugin.output_format_combo.setCurrentText("Raster (GeoTIFF)")
    plugin.text_prompt_edit.setText("tree")
    plugin.tiled_check.setChecked(True)
    yield plugin
    plugin.sam.hold.set()
    if plugin._tiled_worker is not None:
        plugin._tiled_worker.wait()


def wait_until(app, condition):
    end = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < end, "timed out"
        app.processEvents()
        time.sleep(0.002)


def test_runs_in_another_thread(app, plugin):
    plugin.sam.hold.clear()
    plugin.segment_by_text()

    # The call returns while the first tile is still being processed.
    wait_until(app, lambda: plugin.progress_bar.maximum() == 4)
    assert not plugin.output.exists()
    assert not plugin.progress_bar.isHidden()
    assert not plugin.cancel_tiled_btn.isHidden()
    assert not plugin.tab_widget.isEnabled()
    assert plugin.text_status_label.text() == "Processing tile 1 of 4..."
    # Another run may use the library at the same time.
    assert tqdm is LIBRARY_TQDM
    assert "print" not in globals()

    plugin.sam.hold.set()
    wait_until(app, lambda: plugin._tiled_worker is None)
    assert plugin.errors == []
    assert plugin.sam.thread != threading.get_ident()
    assert plugin.sam.options["prompt"] == "tree"
    assert plugin.output.read_text() == "mask"
    assert plugin.text_status_label.text() == "Done. Saved to out.tif"
    assert plugin.progress_bar.isHidden()
    assert plugin.cancel_tiled_btn.isHidden()
    assert plugin.tab_widget.isEnabled()
    assert plugin.image_needs_reset


def test_cancel_stops_between_tiles(app, plugin):
    plugin.sam.hold.clear()
    plugin.segment_by_text()
    wait_until(app, lambda: plugin.sam.tiles == [0])
    plugin.cancel_tiled()
    plugin.sam.hold.set()
    wait_until(app, lambda: plugin._tiled_worker is None)

    assert plugin.sam.tiles == [0]
    assert plugin.errors == []
    assert not plugin.output.exists()
    assert plugin.text_status_label.text() == "Cancelled. Nothing was saved."
    assert plugin.tab_widget.isEnabled()
    assert tqdm is LIBRARY_TQDM


def test_cancel_during_the_last_tile(app, plugin):
    plugin.sam.n_tiles = 1
    plugin.sam.hold.clear()
    plugin.segment_by_text()
    wait_until(app, lambda: plugin.sam.tiles == [0])
    plugin.cancel_tiled()
    plugin.sam.hold.set()
    wait_until(app, lambda: plugin._tiled_worker is None)
    assert not plugin.output.exists()
    assert plugin.text_status_label.text() == "Cancelled. Nothing was saved."


@pytest.fixture
def conversions(plugin, monkeypatch, tmp_path):
    """Set the output to a vector file and collect the conversions to it."""
    calls = []
    common = types.SimpleNamespace(raster_to_vector=lambda *args: calls.append(args))
    library = types.SimpleNamespace(common=common)
    monkeypatch.setattr(_samgeo_lib, "get_samgeo", lambda: library)
    monkeypatch.setattr(plugin, "_attach_mask_attributes", MagicMock())
    plugin.output_format_combo.setCurrentText("Vector (GeoPackage)")
    plugin.output_path_edit.setText(str(tmp_path / "out.gpkg"))
    return calls


def test_cancel_before_the_conversion(app, plugin, conversions):
    plugin.sam.after_tiles = lambda: plugin._tiled_worker.cancel()
    plugin.segment_by_text()
    wait_until(app, lambda: plugin._tiled_worker is None)
    assert conversions == []
    assert plugin.text_status_label.text() == "Cancelled. Nothing was saved."


def test_cancel_is_too_late_while_saving(app, plugin):
    """The file is being written, so do not claim that nothing was saved."""
    saving, go_on = threading.Event(), threading.Event()
    plugin.sam.after_tiles = lambda: (saving.set(), go_on.wait(10))
    plugin.segment_by_text()
    wait_until(app, saving.is_set)
    plugin.cancel_tiled()
    assert "already being saved" in plugin.text_status_label.text()
    go_on.set()
    wait_until(app, lambda: plugin._tiled_worker is None)
    assert plugin.output.exists()
    assert plugin.text_status_label.text() == "Done. Saved to out.tif"


def test_failed_preparation_is_shown(app, plugin, monkeypatch):
    def fail(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(plugin, "_resolve_output_path", fail)
    plugin.segment_by_text()
    assert plugin.errors == ["Tiled segmentation failed: disk full"]
    assert plugin._tiled_worker is None
    assert plugin.tab_widget.isEnabled()


def test_failed_tiles_are_reported(app, plugin):
    plugin.sam.failing_tile = 2
    plugin.segment_by_text()
    wait_until(app, lambda: plugin._tiled_worker is None)
    assert "Incomplete: 1 tile(s) failed" in plugin.text_status_label.text()
    assert "Failed tiles: 1" in plugin.results_text.toPlainText()


def test_error_is_shown(app, plugin, monkeypatch):
    def fail(self, **_kwargs):
        raise ValueError("bad raster")

    monkeypatch.setattr(FakeSam3, "generate_masks_tiled", fail)
    plugin.segment_by_text()
    wait_until(app, lambda: plugin._tiled_worker is None)
    assert plugin.errors == ["Tiled segmentation failed: bad raster"]
    assert plugin.tab_widget.isEnabled()


def test_vector_output(app, plugin, monkeypatch, tmp_path):
    threads = []

    def raster_to_vector(raster, output):
        threads.append(threading.get_ident())
        assert os.path.exists(raster)
        plugin.temp_raster = raster

    library = types.SimpleNamespace(
        common=types.SimpleNamespace(raster_to_vector=raster_to_vector)
    )
    monkeypatch.setattr(_samgeo_lib, "get_samgeo", lambda: library)
    monkeypatch.setattr(plugin, "_attach_mask_attributes", MagicMock())
    plugin.output_format_combo.setCurrentText("Vector (GeoPackage)")
    plugin.output_path_edit.setText(str(tmp_path / "out.gpkg"))
    plugin.segment_by_text()
    wait_until(app, lambda: plugin._tiled_worker is None)

    assert plugin.errors == []
    assert threads == [plugin.sam.thread]
    assert not os.path.exists(plugin.temp_raster)
    assert "Polygons: 7" in plugin.results_text.toPlainText()


@pytest.mark.parametrize("answer, started", [("Yes", True), ("No", False)])
def test_many_tiles_need_confirmation(app, plugin, monkeypatch, answer, started):
    questions = []

    def question(*args):
        questions.append(args[2])
        return getattr(sp.QMessageBox.StandardButton, answer)

    monkeypatch.setattr(sp.QMessageBox, "question", question)
    plugin.tile_size_spin.setValue(256)
    plugin.tile_overlap_spin.setValue(200)
    plugin.segment_by_text()
    wait_until(app, lambda: plugin._tiled_worker is None)
    assert "225 tiles" in questions[0]
    assert bool(plugin.sam.tiles) is started


def test_model_is_kept_during_a_run(app, plugin):
    plugin.sam.hold.clear()
    plugin.segment_by_text()
    plugin.clear_gpu_memory()
    assert plugin.sam is not None
    assert len(plugin.errors) == 1


def test_unload_during_a_run(app, plugin):
    sam = plugin.sam
    sam.hold.clear()
    plugin.segment_by_text()
    wait_until(app, lambda: sam.tiles == [0])
    worker = plugin._tiled_worker
    threading.Timer(0.05, sam.hold.set).start()
    plugin.unload()
    assert worker.isFinished()
    assert sam.tiles == [0]
    plugin.sam = sam


@pytest.mark.parametrize(
    "format_text", ["Raster (GeoTIFF)", "Vector (Shapefile)"], ids=["tif", "shp"]
)
def test_unload_removes_the_temporary_output(app, plugin, monkeypatch, format_text):
    library = types.SimpleNamespace(
        common=types.SimpleNamespace(raster_to_vector=MagicMock())
    )
    monkeypatch.setattr(_samgeo_lib, "get_samgeo", lambda: library)
    plugin.save_to_source_dir_check.setChecked(False)
    plugin.output_path_edit.clear()
    plugin.output_format_combo.setCurrentText(format_text)
    sam = plugin.sam
    sam.hold.clear()
    plugin.segment_by_text()
    wait_until(app, lambda: sam.tiles == [0])
    output = plugin._tiled_job["output_path"]
    created = os.path.dirname(output) if output.endswith(".shp") else output
    assert os.path.exists(created)
    threading.Timer(0.05, sam.hold.set).start()
    plugin.unload()
    assert not os.path.exists(created)
    plugin.sam = sam


def test_finished_worker_is_not_kept(app):
    worker = tsw.TiledSegmentationWorker(FakeSam3(), "in.tif", 100, os.devnull)
    worker.start()
    assert worker.wait(10000)
    app.processEvents()
    worker.keep_until_finished()
    assert tsw._unfinished == set()


def test_unload_during_a_long_tile(app, plugin, monkeypatch):
    sam = plugin.sam
    sam.hold.clear()
    plugin.segment_by_text()
    wait_until(app, lambda: sam.tiles == [0])
    worker = plugin._tiled_worker
    monkeypatch.setattr(worker, "wait", lambda _msecs: False)
    plugin.unload()
    # The application would delete a running thread that is its child.
    assert worker.parent() is None
    assert tsw._unfinished == {worker}
    sam.hold.set()
    wait_until(app, lambda: not tsw._unfinished)
    assert worker.isFinished()
    assert sam.tiles == [0]
    plugin.sam = sam


def test_cancel_during_resampling(app, plugin, monkeypatch):
    def translate(_output, _source, **options):
        while options["callback"](0.5, "", None):
            time.sleep(0.002)
        raise RuntimeError("User terminated")

    gdal = types.SimpleNamespace(Translate=translate)
    monkeypatch.setitem(sys.modules, "osgeo", types.SimpleNamespace(gdal=gdal))
    plugin.tile_scale_spin.setValue(50)
    plugin.segment_by_text()
    wait_until(app, lambda: "Resampling" in plugin.text_status_label.text())
    plugin.cancel_tiled()
    wait_until(app, lambda: plugin._tiled_worker is None)
    assert plugin.errors == []
    assert plugin.sam.tiles == []
    # The model was not touched yet.
    assert not plugin.image_needs_reset
