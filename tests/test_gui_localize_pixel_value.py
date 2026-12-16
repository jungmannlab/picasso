"""Localize's pixel value readout in the status bar.

Hovering over the movie shows the position and the value of the pixel
under the cursor, independent of the contrast; outside the frame it
shows "-". With an identification filter (or a channel sum) on, the
displayed frame is not the raw movie, so both values are shown.

:author: Rafal Kowalewski, 2026
:copyright: Copyright (c) 2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt6 import QtCore

from picasso.gui import localize as gui_localize
from tests.test_gui_localize_calibration import _load
from tests.test_gui_localize_dialogs import _memmap, _spot_movie, _wait


@pytest.fixture
def window(qt_offscreen):
    window = gui_localize.Window()
    yield window
    _wait(window)
    window.close()


@pytest.fixture
def loaded(window, tmp_path):
    _load(window, [_memmap(_spot_movie(), tmp_path / "movie.raw")], tmp_path)
    return window


def _hover(window, x, y):
    window.update_pixel_value(QtCore.QPointF(x, y))
    return window.pixel_value_label.text()


class TestPixelValue:
    def test_hidden_without_a_movie(self, window):
        window.update_pixel_value(QtCore.QPointF(1, 1))
        assert window.pixel_value_label.isHidden()

    def test_the_raw_value_under_the_cursor(self, loaded):
        loaded.set_frame(3)
        value = int(loaded.movie[3][9, 8])
        # anywhere inside the pixel
        assert _hover(loaded, 8.7, 9.2) == f"Pixel x 8, y 9: {value:,}"
        assert not loaded.pixel_value_label.isHidden()

    def test_independent_of_the_contrast(self, loaded):
        before = _hover(loaded, 8.5, 9.5)
        loaded.contrast_dialog.change_contrast_silently(0, 10)
        loaded.draw_frame()
        assert _hover(loaded, 8.5, 9.5) == before

    def test_a_dash_outside_the_frame(self, loaded):
        assert _hover(loaded, -0.5, 3) == "Pixel value: -"
        assert _hover(loaded, 3, 32.0) == "Pixel value: -"
        loaded.update_pixel_value(None)
        assert loaded.pixel_value_label.text() == "Pixel value: -"

    def test_follows_the_frame(self, loaded):
        loaded.set_frame(0)
        loaded.movie[5][2, 1] = 4321
        loaded.set_frame(5)
        assert _hover(loaded, 1.5, 2.5) == "Pixel x 1, y 2: 4,321"

    def test_a_filtered_display_also_shows_the_raw_value(
        self, loaded, monkeypatch
    ):
        filtered = loaded.movie.astype(np.float32) / 3
        monkeypatch.setattr(loaded, "identification_movie", lambda: filtered)
        loaded.set_frame(2)
        raw = int(loaded.movie[2][9, 8])
        shown = gui_localize._format_pixel_value(filtered[2][9, 8])
        assert _hover(loaded, 8.5, 9.5) == (
            f"Pixel x 8, y 9: {raw:,}, displayed {shown}"
        )


@pytest.mark.parametrize(
    "value, text",
    [
        (np.uint16(12345), "12,345"),
        (np.float32(7.0), "7"),
        (np.float32(1234.5678), "1,234.57"),
        (np.float64(0.000123456), "0.000123456"),
        (np.float32(np.nan), "nan"),
    ],
)
def test_format_pixel_value(value, text):
    assert gui_localize._format_pixel_value(value) == text
