"""Point and box prompts with the SAM1 and SAM2 models.

The fakes below copy the parts of ``samgeo.SamGeo`` and ``samgeo.SamGeo2``
that the plugin uses, including what makes them differ from ``SamGeo3``:
there is a predictor only with ``automatic=False``, ``predict`` takes ``boxes``
and ignores a box that is not a list, ``masks`` is an array with several
candidate masks for one object, and ``save_masks`` cannot write those.
"""

import os
import types
from unittest.mock import MagicMock

import pytest

from samgeo_plugin import samgeo_plugin as sp


class FakeArray(list):
    """List with the array behavior that matters here."""

    def __bool__(self):
        raise ValueError("The truth value of an array is ambiguous.")

    def argmax(self, axis=None):
        return max(range(len(self)), key=self.__getitem__)

    def any(self):
        return any(list.__iter__(self))


class FakePromptModel:
    """Stand-in for ``samgeo.SamGeo`` / ``samgeo.SamGeo2``."""

    best_mask = [0, 1, 1]

    def __init__(self, automatic=True, device=None, **kwargs):
        self.kwargs = kwargs
        self.masks = None
        self.scores = None
        self.mask_scores = None
        self.prompts = None
        self.saved = []
        if automatic:
            self.mask_generator = object()
        else:
            self.predictor = MagicMock()

    def set_image(self, image):
        self.predictor.set_image(image)

    def predict(self, point_coords=None, point_labels=None, boxes=None):
        if not isinstance(boxes, list):
            boxes = None
        self.prompts = (point_coords, point_labels, boxes)
        self.masks = FakeArray(
            [FakeArray([0, 0, 0]), FakeArray(self.best_mask), FakeArray([1, 0, 0])]
        )
        self.scores = FakeArray([0.2, 0.9, 0.4])

    def save_masks(self, output=None, unique=True):
        raise TypeError("save_masks needs masks from the automatic generator")

    def save_prediction(self, output, mask_multiplier=255, dtype="float32"):
        if not output.endswith(".tif"):
            raise TypeError("Cannot handle this data type")
        self.saved.append((output, mask_multiplier, dtype))
        if os.path.isdir(os.path.dirname(output)):
            with open(output, "w", encoding="utf-8") as f:
                f.write("mask")


class FakeSam3:
    """Stand-in for ``samgeo.SamGeo3``."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.masks = None
        self.saved = []

    def generate_masks_by_points(self, point_coords, point_labels):
        self.prompts = (point_coords, point_labels)
        self.masks = ["mask 1", "mask 2"]

    def generate_masks_by_boxes(self, boxes):
        self.prompts = boxes
        self.masks = ["mask 1", "mask 2"]

    def save_masks(self, output=None, unique=True):
        self.saved.append((output, unique))


@pytest.fixture
def plugin(monkeypatch):
    plugin = sp.SamGeoPlugin(MagicMock())
    for name in (
        "progress_bar model_status image_status image_path_edit weights_combo "
        "model_combo backend_combo device_combo conf_spin interactive_check "
        "point_status_label box_status_label results_text auto_show_check "
        "add_fg_point_btn add_bg_point_btn draw_box_btn output_path_edit "
        "output_format_combo unique_check add_to_map_check layer_combo"
    ).split():
        setattr(plugin, name, MagicMock())
    plugin.auto_show_check.isChecked.return_value = False
    plugin.add_to_map_check.isChecked.return_value = False
    plugin.weights_combo.currentData.return_value = None
    plugin.errors = []
    monkeypatch.setattr(plugin, "show_error", plugin.errors.append)
    monkeypatch.setattr(plugin, "_image_ready", lambda: True)
    return plugin


def load(plugin, monkeypatch, label):
    """Load a fake model through ``load_model``."""
    library = types.SimpleNamespace(
        SamGeo=FakePromptModel, SamGeo2=FakePromptModel, SamGeo3=FakeSam3
    )
    from samgeo_plugin import _samgeo_lib

    monkeypatch.setattr(_samgeo_lib, "get_samgeo", lambda: library)
    plugin.model_combo.currentText.return_value = label
    plugin.load_model()
    assert plugin.errors == []
    return plugin.sam


PROMPT_MODELS = pytest.mark.parametrize("label", ["SamGeo2 (SAM2)", "SamGeo (SAM1)"])


@PROMPT_MODELS
def test_image_can_be_set(plugin, monkeypatch, tmp_path, label):
    load(plugin, monkeypatch, label)
    image = tmp_path / "image.tif"
    image.touch()
    plugin.image_path_edit.text.return_value = str(image)

    plugin.set_image_from_file()

    assert plugin.errors == []
    plugin.sam.predictor.set_image.assert_called_once_with(str(image))


@PROMPT_MODELS
def test_point_prompt_finds_one_object(plugin, monkeypatch, label):
    load(plugin, monkeypatch, label)
    plugin.point_coords = [[10.0, 20.0], [5.0, 6.0]]
    plugin.point_labels = [1, 0]

    plugin.segment_by_points()

    assert plugin.errors == []
    assert plugin.sam.prompts == ([[10.0, 20.0], [5.0, 6.0]], [1, 0], None)
    # Three candidate masks, but they all describe the same object.
    assert "Objects found: 1" in plugin.results_text.setText.call_args[0][0]


@PROMPT_MODELS
def test_box_prompt_reaches_the_model(plugin, monkeypatch, label):
    load(plugin, monkeypatch, label)
    plugin.box_coords = [1.0, 2.0, 30.0, 40.0]

    plugin.segment_by_box()

    assert plugin.errors == []
    assert plugin.sam.prompts == (None, None, [1.0, 2.0, 30.0, 40.0])
    assert "Objects found: 1" in plugin.results_text.setText.call_args[0][0]


@PROMPT_MODELS
def test_empty_prediction_is_no_object(plugin, monkeypatch, label):
    load(plugin, monkeypatch, label)
    plugin.sam.best_mask = [0, 0, 0]
    plugin.box_coords = [1.0, 2.0, 30.0, 40.0]

    plugin.segment_by_box()
    assert "Objects found: 0" in plugin.results_text.setText.call_args[0][0]

    plugin.save_masks()
    assert plugin.errors == ["No masks to save. Please run segmentation first."]
    assert plugin.sam.saved == []


@PROMPT_MODELS
@pytest.mark.parametrize("unique, value", [(True, 1), (False, 255)])
def test_prediction_is_saved(plugin, monkeypatch, label, unique, value):
    load(plugin, monkeypatch, label)
    plugin.box_coords = [1.0, 2.0, 30.0, 40.0]
    plugin.segment_by_box()
    plugin.output_format_combo.currentText.return_value = "Raster (GeoTIFF)"
    plugin.output_path_edit.text.return_value = "/data/out.tif"
    plugin.unique_check.isChecked.return_value = unique

    plugin.save_masks()

    assert plugin.errors == []
    assert plugin.sam.saved == [("/data/out.tif", value, "uint8")]
    # The vector output looks the score up by raster value.
    assert plugin.sam.mask_scores == {value: 0.9}


@pytest.mark.parametrize("name", ["out.tiff", "out.TIF"])
def test_other_geotiff_suffixes(plugin, monkeypatch, tmp_path, name):
    """samgeo writes a GeoTIFF only when the name ends in ``.tif``."""
    load(plugin, monkeypatch, "SamGeo2 (SAM2)")
    plugin.box_coords = [1.0, 2.0, 30.0, 40.0]
    plugin.segment_by_box()
    plugin.output_format_combo.currentText.return_value = "Raster (GeoTIFF)"
    plugin.output_path_edit.text.return_value = str(tmp_path / name)

    plugin.save_masks()

    assert plugin.errors == []
    assert os.listdir(tmp_path) == [name]


def test_sam3_is_unchanged(plugin, monkeypatch):
    load(plugin, monkeypatch, "SamGeo3 (SAM3)")
    plugin.box_coords = [1.0, 2.0, 30.0, 40.0]
    plugin.segment_by_box()
    assert plugin.sam.prompts == [[1.0, 2.0, 30.0, 40.0]]
    assert "Objects found: 2" in plugin.results_text.setText.call_args[0][0]

    plugin.output_format_combo.currentText.return_value = "Raster (GeoTIFF)"
    plugin.output_path_edit.text.return_value = "/data/out.tif"
    plugin.unique_check.isChecked.return_value = True
    plugin.save_masks()

    assert plugin.errors == []
    assert plugin.sam.saved == [("/data/out.tif", True)]
