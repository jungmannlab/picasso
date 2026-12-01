"""Entering the 3D view from Picasso: Render (``View > 3D view``).

One entry point that always works: with exactly one pick selected it
opens that pick in the rotation window, as ``Update rotation window``
did; otherwise it opens the current field of view, rotated about its
center. Opened again it reloads, so it shows what changed in the main
window since, keeping the rotation.

:author: Rafal Kowalewski, 2026
:copyright: Copyright (c) 2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PyQt6 import QtGui, QtWidgets

from picasso.gui import render as gui_render


WIDTH = HEIGHT = 64.0  # camera pixels
PIXELSIZE = 130.0
WIDTH_NM = WIDTH * PIXELSIZE
HEIGHT_NM = HEIGHT * PIXELSIZE
# a zoomed field of view and a pick center, nm (10-40 and 32 px)
ZOOMED = [(1300.0, 2600.0), (3900.0, 5200.0)]
PICK = (4160.0, 4160.0)


def _locs(n: int = 3000, seed: int = 0, with_z: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    locs = pd.DataFrame(
        {
            "x": rng.uniform(0.0, WIDTH_NM, size=n),
            "y": rng.uniform(0.0, HEIGHT_NM, size=n),
            "lpx": rng.uniform(0.05, 0.3, size=n) * PIXELSIZE,
            "lpy": rng.uniform(0.05, 0.3, size=n) * PIXELSIZE,
            "photons": rng.uniform(500.0, 5000.0, size=n),
            "frame": rng.integers(0, 1000, size=n).astype(np.int32),
        }
    )
    if with_z:
        locs["z"] = rng.normal(0.0, 20.0, size=n)  # nm
    return locs


def _info() -> list[dict]:
    return [
        {
            "Width": WIDTH,
            "Height": HEIGHT,
            "Frames": 1000,
            "Pixelsize": PIXELSIZE,
        }
    ]


@pytest.fixture
def window(qt_offscreen, tmp_path, monkeypatch):
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        staticmethod(lambda *a, **k: None),
    )
    window = gui_render.Window(plugins_loaded=True)
    for i in range(2):
        window.view.add(
            str(tmp_path / f"locs{i}.hdf5"),
            _locs(seed=i),
            _info(),
            render_=False,
        )
    window.view.viewport = [(0.0, 0.0), (HEIGHT_NM, WIDTH_NM)]
    window.view.resize(128, 128)
    yield window
    window.window_rot.view_rot.stop_render_worker()
    window.view.stop_render_worker()


def _in_view(locs: pd.DataFrame, viewport) -> int:
    (y_min, x_min), (y_max, x_max) = viewport
    return int(
        (
            (locs["x"] >= x_min)
            & (locs["x"] < x_max)
            & (locs["y"] >= y_min)
            & (locs["y"] < y_max)
        ).sum()
    )


def test_one_pick_opens_that_pick(window):
    view = window.view
    view._pick_shape = "Circle"
    window.tools_settings_dialog.pick_diameter.setValue(10.0 * PIXELSIZE)
    view._picks = [PICK]
    window.open_3d_view()
    view_rot = window.window_rot.view_rot
    assert window.window_rot.isVisible()
    assert view_rot._source == "pick"
    assert view_rot.pick_shape == "Circle"
    assert view_rot.pick == PICK
    for i in range(2):
        expected = len(view.picked_locs(i, add_group=False)[0])
        assert len(view_rot.locs[i]) == expected
    # the z column stays in nm, only centered on the loaded mean
    picked = view.picked_locs(0, add_group=False)[0]
    np.testing.assert_allclose(
        np.sort(view_rot.locs[0]["z"].to_numpy()) + view_rot._z_shift,
        np.sort(picked["z"].to_numpy()),
    )


def test_no_pick_opens_the_field_of_view(window):
    view = window.view
    zoomed = ZOOMED
    view.viewport = zoomed
    window.open_3d_view()
    view_rot = window.window_rot.view_rot
    assert window.window_rot.isVisible()
    assert view_rot._source == "fov"
    assert view_rot.pick_shape is None and view_rot.pick is None
    # the field of view is the main window's, at most widened to the
    # window's aspect ratio
    (y0, x0), (y1, x1) = view_rot.viewport
    assert y0 <= 1300.0 and x0 <= 2600.0
    assert y1 >= 3900.0 and x1 >= 5200.0
    for i in range(2):
        n = len(view_rot.locs[i])
        assert _in_view(view.locs[i], zoomed) <= n <= len(view.locs[i])
        # nothing far away from the field of view is copied
        assert n < 0.6 * len(view.locs[i])
    assert view_rot.rotation.as_quat()[3] == pytest.approx(1.0)  # identity


def test_several_picks_count_as_none(window):
    view = window.view
    view._pick_shape = "Circle"
    view._picks = [(2600.0, 2600.0), (5200.0, 5200.0)]
    window.open_3d_view()
    assert window.window_rot.view_rot._source == "fov"


def test_opening_again_reloads_and_keeps_the_rotation(window):
    view = window.view
    view.viewport = ZOOMED
    window.open_3d_view()
    view_rot = window.window_rot.view_rot
    n_before = len(view_rot.locs[0])
    view_rot.apply_rotation(np.array([0.2, 0.3, 0.0]))
    rotation_before = view_rot.rotation.as_quat().copy()
    # the localizations change in the same field of view (e.g., a
    # filter): the 3D view follows
    view.locs[0] = view.locs[0].iloc[::2].reset_index(drop=True)
    view.invalidate_locs_index(0)
    window.open_3d_view()
    assert len(view_rot.locs[0]) == _in_view(view.locs[0], ZOOMED)
    assert len(view_rot.locs[0]) < n_before
    np.testing.assert_allclose(view_rot.rotation.as_quat(), rotation_before)
    loaded = view_rot.locs
    # so does a changed field of view
    view.viewport = [(0.0, 0.0), (HEIGHT_NM, WIDTH_NM)]
    window.open_3d_view()
    assert view_rot.locs is not loaded
    assert len(view_rot.locs[0]) == len(view.locs[0])
    # so does switching to a pick
    view._pick_shape = "Circle"
    window.tools_settings_dialog.pick_diameter.setValue(10.0 * PIXELSIZE)
    view._picks = [PICK]
    window.open_3d_view()
    assert view_rot._source == "pick"
    assert view_rot.pick_shape == "Circle"


def test_arrow_pan_in_the_field_of_view_keeps_following(window):
    view = window.view
    view.viewport = ZOOMED
    window.open_3d_view()
    view_rot = window.window_rot.view_rot
    before = [(y0, x0) for (y0, x0), _ in [view_rot.viewport]]
    view_rot._arrow_pan(5.0, 0.0)  # screen x, no rotation: world x
    (y0, x0), _ = view_rot.viewport
    assert x0 == pytest.approx(before[0][1] + 5.0)
    assert y0 == pytest.approx(before[0][0])
    assert view.viewport == ZOOMED  # main untouched
    assert view._picks == []  # no pick was invented


def test_fit_in_view_works_without_a_pick(window):
    view = window.view
    loaded = ZOOMED
    view.viewport = loaded
    window.open_3d_view()
    view_rot = window.window_rot.view_rot
    fitted = view_rot.viewport
    for _ in range(3):
        view_rot.zoom_in()
    assert view_rot.viewport != fitted
    view_rot.fit_in_view_rotated()
    # back to the loaded field of view (widened to the window's aspect)
    (y0, x0), (y1, x1) = view_rot.viewport
    assert y0 <= 1300.0 and x0 <= 2600.0
    assert y1 >= 3900.0 and x1 >= 5200.0
    assert y1 - y0 == pytest.approx(fitted[1][0] - fitted[0][0], rel=1e-6)
    # the pick-based fit is unchanged
    view._pick_shape = "Circle"
    window.tools_settings_dialog.pick_diameter.setValue(10.0 * PIXELSIZE)
    view._picks = [PICK]
    window.open_3d_view()
    view_rot.zoom_in()
    view_rot.fit_in_view_rotated()
    (y0, x0), (y1, x1) = view_rot.viewport
    assert y0 <= 3510.0 and y1 >= 4810.0  # the 1300 nm diameter


def test_two_dimensional_data_is_refused(qt_offscreen, tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        staticmethod(lambda *a, **k: shown.append(a)),
    )
    window = gui_render.Window(plugins_loaded=True)
    window.view.add(
        str(tmp_path / "locs.hdf5"),
        _locs(with_z=False),
        _info(),
        render_=False,
    )
    window.view.viewport = [(0.0, 0.0), (HEIGHT_NM, WIDTH_NM)]
    window.open_3d_view()
    assert len(shown) == 1 and "z" in shown[0][2]
    assert not window.window_rot.isVisible()
    window.view.stop_render_worker()


def test_menu_entry_and_shortcut(window):
    actions = [
        a for a in window.findChildren(QtGui.QAction) if a.text() == "3D view"
    ]
    assert len(actions) == 1
    assert actions[0].shortcut().toString() == "Ctrl+Shift+R"
