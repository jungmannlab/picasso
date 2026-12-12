"""Cursors of the Render tools: the pick outline at any size, the live
measuring cross and the hand while panning."""

from __future__ import annotations

import pytest
from PyQt6 import QtCore, QtGui

from picasso import lib_qt
from tests.test_gui_render_async import WIDTH_NM
from tests.test_gui_render_async import window  # noqa: F401 (fixture)
from tests.test_gui_rotation_navigation import Btn, Mod, _Mouse

Shape = QtCore.Qt.CursorShape


@pytest.fixture
def view(window):  # noqa: F811
    view = window.view
    view.async_rendering = False
    view.update_scene()
    return view


@pytest.fixture
def mouse_at(monkeypatch):
    """Place the mouse over the view (offscreen there is none)."""

    def place(x, y):
        monkeypatch.setattr(
            lib_qt, "mouse_position", lambda widget: QtCore.QPoint(x, y)
        )

    return place


def _pick_tool(view, shape, size_nm):
    view._mode = "Pick"
    view._pick_shape = shape
    view._tool_pick_size = lambda shape: size_nm
    view.update_cursor()


@pytest.mark.parametrize("shape", ["Circle", "Square"])
def test_small_pick_outline_is_the_system_cursor(view, shape):
    _pick_tool(view, shape, 0.2 * WIDTH_NM)  # about 25 display pixels
    assert view.cursor().shape() == Shape.BitmapCursor
    assert view._cursor_outline is None


@pytest.mark.parametrize("shape", ["Circle", "Square"])
def test_large_pick_outline_is_drawn_on_the_view(view, shape, mouse_at):
    _pick_tool(view, shape, WIDTH_NM)  # as wide as the view
    assert view.cursor().shape() == Shape.CrossCursor
    assert view._cursor_outline == (shape, view.width())
    # the outline is painted around the mouse
    mouse_at(64, 64)
    view.grab()  # runs paintEvent
    # shrinking the pick brings the system cursor back
    _pick_tool(view, shape, 0.2 * WIDTH_NM)
    assert view._cursor_outline is None


def test_brush_outline_follows_the_stroke_width(view):
    view._mode = "Pick"
    view._pick_shape = "Brush"
    view.window.tools_settings_dialog.brush_width.setValue(WIDTH_NM)
    view.update_cursor()
    assert view._cursor_outline is not None
    assert view._cursor_outline[0] == "Circle"


def test_cleared_measurements_keep_the_cross_under_the_mouse(view, mouse_at):
    view._mode = "Measure"
    mouse_at(30, 40)
    view.add_point(view.map_to_movie(QtCore.QPoint(10, 10)))
    view.remove_points()
    # the system cursor is hidden, so the cross must be there at once
    assert view.cursor().shape() == Shape.BlankCursor
    assert view._live_measure_cursor() == pytest.approx(
        view.map_to_movie(QtCore.QPoint(30, 40))
    )


def test_no_cross_off_the_canvas(view):
    view._mode = "Measure"
    assert view._live_measure_cursor() is None  # offscreen: no mouse


def test_finishing_a_set_keeps_the_measure_cursor(view, mouse_at):
    view._mode = "Measure"
    mouse_at(30, 40)
    view.add_point(view.map_to_movie(QtCore.QPoint(10, 10)))
    view.finalize_measure_set()  # the first right click
    assert view.cursor().shape() == Shape.BlankCursor
    assert view._live_measure_cursor() == pytest.approx(
        view.map_to_movie(QtCore.QPoint(30, 40))
    )
    # no set is being drawn, so no distance to the finished one
    assert view._points == []


def test_measure_cursor_is_visible_without_localizations(view, monkeypatch):
    # no cross is drawn without localizations, so the cursor must show
    monkeypatch.setattr(type(view), "n_channels", property(lambda v: 0))
    view._mode = "Measure"
    view.update_cursor()
    assert view.cursor().shape() != Shape.BlankCursor


@pytest.mark.parametrize("tool", ["Pick", "Measure"])
def test_redraws_while_panning_keep_the_hand(view, tool):
    view._mode = tool
    view.mousePressEvent(_Mouse(40, 40, Btn.MiddleButton, Mod.NoModifier))
    view.update_scene()  # calls update_cursor
    assert view.cursor().shape() == Shape.ClosedHandCursor
    view.mouseReleaseEvent(_Mouse(40, 40, Btn.MiddleButton, Mod.NoModifier))
    assert view.cursor().shape() != Shape.ClosedHandCursor


def test_mouse_position_is_none_off_the_widget(view):
    assert lib_qt.mouse_position(view) is None
    assert isinstance(QtGui.QCursor.pos(), QtCore.QPoint)


def test_cursor_images_stay_small_on_high_dpi_screens(view, monkeypatch):
    # 75 display pixels are a 150 pixel image at 200 % scaling, too
    # large for remote desktop sessions: drawn on the view instead
    monkeypatch.setattr(type(view), "devicePixelRatioF", lambda v: 2.0)
    _pick_tool(view, "Circle", 75 / view.width() * WIDTH_NM)
    assert view._cursor_outline is not None
    assert view.cursor().shape() == Shape.CrossCursor
