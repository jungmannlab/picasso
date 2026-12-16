"""Navigation gestures of Render's main window that work in every
tool: panning with the middle button or Alt + left, the
Shift + left zoom rectangle (any direction, canceled by a right click
or Esc), and the Zoom tool's triple click / Home key fit.

:author: Rafal Kowalewski, 2026
:copyright: Copyright (c) 2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt6 import QtCore, QtGui, QtWidgets

from picasso import render
from picasso.gui import render as render_gui

from tests.test_gui_render_async import window  # noqa: F401 (fixture)
from tests.test_gui_rotation_navigation import (
    Btn,
    Mod,
    _Mouse,
    _press_esc,
    _triple_click,
)


@pytest.fixture
def view(window):  # noqa: F811
    view = window.view
    view.async_rendering = False
    window.show()  # the rubber band is only visible in a shown window
    view.update_scene()
    return view


def _drag(
    view, x0, y0, x1, y1, button=Btn.LeftButton, modifiers=Mod.NoModifier
):
    view.mousePressEvent(_Mouse(x0, y0, button, modifiers))
    view.mouseMoveEvent(_Mouse(x1, y1, button, modifiers))
    view.mouseReleaseEvent(_Mouse(x1, y1, button, modifiers))


def _viewport(view):
    return [tuple(v) for v in view.viewport]


@pytest.mark.parametrize("tool", ["Zoom", "Pick", "Measure"])
def test_middle_button_and_alt_left_pan_in_every_tool(view, tool):
    view._mode = tool
    start = _viewport(view)
    _drag(view, 40, 40, 70, 60, modifiers=Mod.ControlModifier)  # reference
    ctrl = _viewport(view)
    assert ctrl != start
    view.viewport = list(start)
    _drag(view, 40, 40, 70, 60, button=Btn.MiddleButton)
    assert _flat(view) == pytest.approx(np.ravel(ctrl))
    view.viewport = list(start)
    _drag(view, 40, 40, 70, 60, modifiers=Mod.AltModifier)
    assert _flat(view) == pytest.approx(np.ravel(ctrl))
    assert not view._pan
    # the drags added no picks or measure points
    assert view._picks == []
    assert view._points == []


@pytest.mark.parametrize("tool", ["Zoom", "Pick", "Measure"])
def test_shift_left_drags_a_zoom_rectangle_in_every_tool(view, tool):
    view._mode = tool
    x0, y0, x1, y1 = 20, 30, 84, 94
    target = view.map_to_movie(QtCore.QPoint((x0 + x1) // 2, (y0 + y1) // 2))
    corner = view.map_to_movie(QtCore.QPoint(x0, y0))
    view.mousePressEvent(_Mouse(x0, y0, modifiers=Mod.ShiftModifier))
    view.mouseMoveEvent(_Mouse(x1, y1, modifiers=Mod.ShiftModifier))
    assert view.zoom_rectangle.active
    assert view.zoom_rectangle.band.geometry() == QtCore.QRect(
        QtCore.QPoint(x0, y0), QtCore.QPoint(x1, y1)
    )
    view.mouseReleaseEvent(_Mouse(x1, y1, modifiers=Mod.ShiftModifier))
    assert not view.zoom_rectangle.active
    # the rectangle became the field of view: its center is the new
    # center and it is widened to the window's aspect ratio, so one of
    # its corners is on the new field's edge
    cy, cx = render.viewport_center(view.viewport)
    assert (cx, cy) == pytest.approx(target, abs=1e-6)
    (y_min, x_min), _ = view.viewport
    assert x_min == pytest.approx(
        corner[0], abs=1e-6
    ) or y_min == pytest.approx(corner[1], abs=1e-6)
    vh, vw = render.viewport_size(view.viewport)
    assert vw / vh == pytest.approx(view.width() / view.height(), rel=1e-6)
    assert view._picks == []
    assert view._points == []


@pytest.mark.parametrize("tool", ["Zoom", "Pick"])
def test_the_rectangle_can_be_dragged_in_any_direction(view, tool):
    view._mode = tool
    modifiers = Mod.NoModifier if tool == "Zoom" else Mod.ShiftModifier
    start = _viewport(view)
    _drag(view, 20, 30, 84, 94, modifiers=modifiers)
    zoomed = _viewport(view)
    assert zoomed != start
    # from the other corners of the same rectangle
    for x0, y0, x1, y1 in [
        (84, 94, 20, 30),
        (84, 30, 20, 94),
        (20, 94, 84, 30),
    ]:
        view.viewport = list(start)
        view.mousePressEvent(_Mouse(x0, y0, modifiers=modifiers))
        view.mouseMoveEvent(_Mouse(x1, y1, modifiers=modifiers))
        assert view.zoom_rectangle.band.geometry() == QtCore.QRect(
            QtCore.QPoint(20, 30), QtCore.QPoint(84, 94)
        )
        view.mouseReleaseEvent(_Mouse(x1, y1, modifiers=modifiers))
        assert _flat(view) == pytest.approx(np.ravel(zoomed))
    assert view._picks == []


def test_a_click_with_the_zoom_tool_zooms_nowhere(view):
    view._mode = "Zoom"
    before = _viewport(view)
    _drag(view, 40, 40, 42, 43)
    assert not view.zoom_rectangle.active
    assert _viewport(view) == before


@pytest.mark.parametrize("tool", ["Zoom", "Pick"])
def test_right_click_or_esc_cancels_the_rectangle(view, tool):
    view._mode = tool
    view._pick_shape = "Circle"  # releases would add or remove picks
    modifiers = Mod.NoModifier if tool == "Zoom" else Mod.ShiftModifier
    before = _viewport(view)
    held = Btn.LeftButton | Btn.RightButton
    view.mousePressEvent(_Mouse(20, 30, modifiers=modifiers))
    view.mouseMoveEvent(_Mouse(84, 94, modifiers=modifiers))
    view.mousePressEvent(_Mouse(84, 94, Btn.RightButton, buttons=held))
    assert not view.zoom_rectangle.active
    assert not view._pan  # the right press started no pan
    view.mouseMoveEvent(_Mouse(90, 99, Btn.NoButton, buttons=held))
    view.mouseReleaseEvent(_Mouse(90, 99, Btn.RightButton))
    view.mouseReleaseEvent(_Mouse(90, 99))
    assert _viewport(view) == before
    assert view._picks == []
    # Esc while dragging
    view.mousePressEvent(_Mouse(20, 30, modifiers=modifiers))
    view.mouseMoveEvent(_Mouse(84, 94, modifiers=modifiers))
    _press_esc(view)
    assert not view.zoom_rectangle.active
    view.mouseReleaseEvent(_Mouse(84, 94))
    assert _viewport(view) == before
    assert view._picks == []
    # the next click acts normally again
    if tool == "Pick":
        view.mousePressEvent(_Mouse(50, 50))
        view.mouseReleaseEvent(_Mouse(50, 50))
        assert len(view._picks) == 1


def test_triple_click_fits_with_the_zoom_tool_only(view):
    view.fit_in_view()
    fitted = _viewport(view)
    view._mode = "Zoom"
    view.zoom_in()
    view.zoom_in()
    zoomed = _viewport(view)
    # a double click is not enough
    view.mousePressEvent(_Mouse(50, 50))
    view.mouseReleaseEvent(_Mouse(50, 50))
    view.mouseDoubleClickEvent(_Mouse(50, 50))
    view.mouseReleaseEvent(_Mouse(50, 50))
    assert _viewport(view) == zoomed
    _triple_click(view, 50, 50)
    assert _flat(view) == pytest.approx(np.ravel(fitted))
    assert not view.zoom_rectangle.active
    # picking keeps its clicks: a triple click adds no fit
    view._mode = "Pick"
    view.zoom_in()
    zoomed = _viewport(view)
    _triple_click(view, 50, 50)
    assert _viewport(view) == zoomed


def test_home_fits_the_image_to_the_window(view):
    view.fit_in_view()
    fitted = _viewport(view)
    view.zoom_in()
    action = next(
        a
        for a in view.window.findChildren(QtCore.QObject)
        if hasattr(a, "shortcuts") and a.text() == "Fit image to window"
    )
    assert QtGui.QKeySequence("Home") in action.shortcuts()
    assert QtGui.QKeySequence("Ctrl+W") in action.shortcuts()
    action.trigger()
    assert _flat(view) == pytest.approx(np.ravel(fitted))


def _flat(view):
    return [v for corner in view.viewport for v in corner]


def _action(window, text):
    return next(
        a
        for a in window.findChildren(QtCore.QObject)
        if hasattr(a, "shortcuts") and a.text() == text
    )


def test_save_and_load_fov_txt_from_the_view_menu(view, tmp_path, monkeypatch):
    window = view.window
    save = _action(window, "Save FOV...")
    load = _action(window, "Load FOV...")
    assert save.shortcut() == QtGui.QKeySequence("Ctrl+Shift+B")
    assert load.shortcut() == QtGui.QKeySequence("Ctrl+B")
    path = str(tmp_path / "fov.txt")
    monkeypatch.setattr(
        render_gui.lib,
        "get_save_filename_ext_dialog",
        lambda *a, **k: (path, ".txt"),
    )
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *a, **k: (path, "*.txt")),
    )
    view.zoom_in()
    start = _flat(view)
    save.trigger()
    y_min, x_min, y_max, x_max = start
    assert render_gui.load_fov_file(path).tolist() == pytest.approx(
        [x_min, y_min, x_max - x_min, y_max - y_min], abs=0.01
    )
    # move away and come back
    view.zoom_in()
    view.to_left()
    assert _flat(view) != pytest.approx(start, abs=0.01)
    load.trigger()
    assert _flat(view) == pytest.approx(start, abs=0.01)


def test_fov_shortcuts_are_unique(view):
    shortcuts = [
        s.toString()
        for a in view.window.findChildren(QtGui.QAction)
        for s in a.shortcuts()
    ]
    for key in ("Ctrl+B", "Ctrl+Shift+B"):
        assert shortcuts.count(key) == 1
