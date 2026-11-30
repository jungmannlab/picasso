"""The slicer (``SlicerDialog``) of ``picasso.gui.render``.

The slicer shows the localizations within a continuous range
``[range_min, range_max)`` of a property (z by default; the upper end is
inclusive at the largest value, so the full range shows everything).
Opening the dialog used to fail for z ranges where the slider's
``valueChanged`` signal was not emitted, and for data thinner than one
slice.

:author: Rafal Kowalewski, 2026
:copyright: Copyright (c) 2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from picasso.gui import render as gui_render

WIDTH = HEIGHT = 32.0
PIXELSIZE = 130.0
N_LOCS = 2000


def _locs(z_range: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "frame": rng.integers(0, 1000, size=N_LOCS).astype(np.int32),
            "x": rng.uniform(0.0, WIDTH, size=N_LOCS) * PIXELSIZE,
            "y": rng.uniform(0.0, HEIGHT, size=N_LOCS) * PIXELSIZE,
            "z": np.linspace(-z_range / 2, z_range / 2, N_LOCS),
            "lpx": np.full(N_LOCS, 13.0),
            "lpy": np.full(N_LOCS, 13.0),
            "photons": np.full(N_LOCS, 1000.0),
        }
    )


def _info() -> list[dict]:
    return [
        {
            "Width": WIDTH,
            "Height": HEIGHT,
            "Frames": 1000,
            "Pixelsize": PIXELSIZE,
        }
    ]


def _window(tmp_path, z_range: float) -> gui_render.Window:
    window = gui_render.Window(plugins_loaded=True)
    path = str(tmp_path / "locs.hdf5")
    window.view.add(path, _locs(z_range), _info(), render_=False)
    window.view.viewport = [
        (0.0, 0.0),
        (HEIGHT * PIXELSIZE, WIDTH * PIXELSIZE),
    ]
    window.view.resize(256, 256)
    return window


def _n_rendered(window) -> int:
    locs, _ = window.view._prepare_locs_for_rendering()
    return len(locs)


@pytest.mark.parametrize("z_range", [2500.0, 1600.0, 10.0, 0.0])
def test_slicer_opens_on_the_full_range(qt_offscreen, tmp_path, z_range):
    window = _window(tmp_path, z_range)
    dialog = window.slicer_dialog
    dialog.initialize()

    assert dialog.slice_check.isChecked()
    assert dialog.column == "z"
    z = window.view.locs[0]["z"]
    assert dialog.range_min == z.min()
    assert dialog.range_max == z.max()
    assert dialog.min_box.value() == pytest.approx(z.min(), abs=0.01)
    assert dialog.range_slider.values() == (z.min(), z.max())
    # the largest value is included
    assert _n_rendered(window) == len(z)
    dialog.close()
    window.close()


def test_slicer_clips_to_the_range(qt_offscreen, tmp_path):
    window = _window(tmp_path, 1000.0)
    dialog = window.slicer_dialog
    dialog.initialize()
    z = window.view.locs[0]["z"]

    dialog.min_box.setValue(-100.0)
    dialog.max_box.setValue(100.0)
    assert dialog.width_box.value() == pytest.approx(200.0)
    assert dialog.range_slider.values() == (-100.0, 100.0)
    assert _n_rendered(window) == ((z >= -100.0) & (z < 100.0)).sum()

    # a minimum above the maximum moves the maximum along
    dialog.min_box.setValue(300.0)
    assert dialog.range_max == 300.0
    dialog.close()
    assert _n_rendered(window) == len(z)
    window.close()


def test_slicer_width_and_step(qt_offscreen, tmp_path):
    window = _window(tmp_path, 1000.0)
    dialog = window.slicer_dialog
    dialog.initialize()

    # the width resizes the range around its center
    dialog.width_box.setValue(100.0)
    assert (dialog.range_min, dialog.range_max) == pytest.approx((-50.0, 50.0))
    dialog.step(1)
    assert (dialog.range_min, dialog.range_max) == pytest.approx((50.0, 150.0))
    dialog.step(-1)
    dialog.step(-1)
    assert dialog.range_min == pytest.approx(-150.0)
    # the range stops at the ends of the values, keeping its width
    for _ in range(20):
        dialog.step(1)
    assert dialog.range_max == pytest.approx(500.0)
    assert dialog.range_min == pytest.approx(400.0)
    # a width at the bottom end is shifted into the values
    dialog.min_box.setValue(-500.0)
    dialog.max_box.setValue(-450.0)
    dialog.width_box.setValue(200.0)
    assert (dialog.range_min, dialog.range_max) == pytest.approx(
        (-500.0, -300.0)
    )
    dialog.close()
    window.close()


def test_slicer_span_drag_keeps_the_width(qt_offscreen, tmp_path):
    window = _window(tmp_path, 1000.0)
    dialog = window.slicer_dialog
    dialog.initialize()
    dialog.show()
    dialog.min_box.setValue(-100.0)
    dialog.max_box.setValue(100.0)
    slider = dialog.range_slider
    slider.resize(400, slider.height())
    x0 = slider._value_to_x(0.0)
    slider._pressed_handle = slider._handle_at(x0)
    assert slider._pressed_handle == "span"
    slider._span_origin = (x0, -100.0, 100.0)
    slider._move_handle("span", slider._value_to_x(200.0))
    slider._pressed_handle = None
    assert dialog.range_max - dialog.range_min == pytest.approx(200.0)
    assert dialog.range_min == pytest.approx(100.0, abs=5.0)
    # dragged past the end, the span stops there
    slider._move_handle("span", slider._value_to_x(1e6))
    assert (dialog.range_min, dialog.range_max) == pytest.approx(
        (300.0, 500.0)
    )
    dialog.close()
    window.close()


def test_slicer_other_property(qt_offscreen, tmp_path):
    window = _window(tmp_path, 1000.0)
    dialog = window.slicer_dialog
    dialog.initialize()
    columns = [
        dialog.property_box.itemText(i)
        for i in range(dialog.property_box.count())
    ]
    assert columns[0] == "z"
    assert "frame" in columns and "photons" in columns

    dialog.property_box.setCurrentText("frame")
    frame = window.view.locs[0]["frame"]
    assert dialog.column == "frame"
    assert (dialog.range_min, dialog.range_max) == (frame.min(), frame.max())
    dialog.max_box.setValue(499.0)
    assert _n_rendered(window) == (frame < 499).sum()
    dialog.close()
    window.close()


def test_slicer_2d_data_default_property(qt_offscreen, tmp_path):
    window = gui_render.Window(plugins_loaded=True)
    locs = _locs(0.0).drop(columns="z")
    window.view.add(str(tmp_path / "2d.hdf5"), locs, _info(), render_=False)
    dialog = window.slicer_dialog
    dialog.initialize()
    assert dialog.column == "frame"
    dialog.close()
    window.close()


def test_slicer_before_opening_keeps_all_locs(qt_offscreen, tmp_path):
    """Ticking "Slice Dataset" before the dialog was opened renders all
    localizations instead of failing."""
    window = _window(tmp_path, 1000.0)
    dialog = window.slicer_dialog
    dialog.slice_check.setChecked(True)
    assert _n_rendered(window) == len(window.view.locs[0])
    window.close()


def test_slicer_export_ranges(qt_offscreen, tmp_path):
    window = _window(tmp_path, 1234.0)
    dialog = window.slicer_dialog
    dialog.initialize()
    dialog.width_box.setValue(100.0)
    ranges = dialog.export_ranges()
    z = window.view.locs[0]["z"]
    assert ranges[0][0] == z.min()
    assert ranges[-1][1] >= z.max()
    assert len(ranges) == 13
    assert all(high - low == pytest.approx(100.0) for low, high in ranges)
    # a range at least as wide as the values is a single slice
    dialog.width_box.setValue(dialog.width_box.maximum())
    assert len(dialog.export_ranges()) == 1
    dialog.close()
    window.close()


def test_slicer_apply_filters_and_undoes(qt_offscreen, tmp_path):
    from picasso import lib

    window = _window(tmp_path, 1000.0)
    dialog = window.slicer_dialog
    dialog.initialize()
    view = window.view
    z = view.locs[0]["z"]
    n_all = len(z)
    dialog.min_box.setValue(-100.0)
    dialog.max_box.setValue(100.0)
    n_kept = ((z >= -100.0) & (z < 100.0)).sum()

    dialog.apply_button.click()
    assert len(view.locs[0]) == n_kept
    assert view.locs[0]["z"].between(-100.0, 100.0, inclusive="left").all()
    # recorded as a Filter step that can be replayed
    entry = view.infos[0][-1]
    assert entry["Step"] == "Filter"
    assert entry[lib.FILTER_STEPS_KEY] == ["-100.0 <= z < 100.0"]
    assert entry["z"] == [-100.0, 100.0]
    # the dialog follows the remaining values, which are all shown
    assert dialog.value_max < 100.0
    assert _n_rendered(window) == n_kept

    view.undo()
    assert len(view.locs[0]) == n_all
    assert dialog.value_max == z.max()
    dialog.close()
    window.close()


def test_slicer_apply_refuses_an_empty_range(
    qt_offscreen, tmp_path, monkeypatch
):
    from PyQt6 import QtWidgets

    messages = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda *args: messages.append(args[2]),
    )
    window = _window(tmp_path, 1000.0)
    # a gap in z without localizations
    locs = window.view.locs[0]
    window.view.locs[0] = locs[locs["z"].abs() > 200.0].reset_index(drop=True)
    dialog = window.slicer_dialog
    dialog.initialize()
    dialog.min_box.setValue(-100.0)
    dialog.max_box.setValue(100.0)
    n = len(window.view.locs[0])
    dialog.apply_button.click()
    assert len(window.view.locs[0]) == n
    assert messages and "No localizations" in messages[0]
    dialog.close()
    window.close()
