"""Tests for choosing the PyTorch CUDA wheel index."""

import types

import pytest

from samgeo_plugin.core import venv_manager


def _select(monkeypatch, python, platform, driver):
    """Choose the index for an RTX 40 GPU, which works with any of them."""
    fake_sys = types.SimpleNamespace(platform=platform, version_info=python)
    monkeypatch.setattr(venv_manager, "sys", fake_sys)
    return venv_manager._select_cuda_index(
        {"name": "RTX 4090", "compute_cap": 8.9, "driver_version": driver}
    )


@pytest.mark.parametrize(
    "platform, driver, index",
    [
        ("linux", "570.86", "cu126"),
        # Older than the driver that cu126 needs
        ("linux", "550.54", None),
        ("win32", "552.22", None),
    ],
)
def test_python_3_14_does_not_use_cu124(monkeypatch, platform, driver, index):
    # The cu124 index has no wheels for Python 3.14.
    assert _select(monkeypatch, (3, 14, 6), platform, driver) == index


def test_older_python_still_uses_cu124(monkeypatch):
    assert _select(monkeypatch, (3, 13, 1), "linux", "570.86") == "cu124"
