"""The busy cursor of short blocking GUI steps: ``lib_qt.wait_cursor``.

Qt 6.11.0 and 6.11.1 crash on macOS when they draw a cursor from an
image, as the busy cursor (QTBUG-147602), so with them it is not set,
neither by Picasso nor by matplotlib's plot canvases.

:author: Rafal Kowalewski, 2026
:copyright: Copyright (c) 2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import pytest
from PyQt6 import QtCore, QtWidgets

from picasso import lib_qt


def _override_shape():
    cursor = QtWidgets.QApplication.overrideCursor()
    return None if cursor is None else cursor.shape()


@pytest.fixture
def not_macos(monkeypatch):
    monkeypatch.setattr(lib_qt.sys, "platform", "linux")


@pytest.fixture
def macos(monkeypatch):
    """macOS with a Qt that crashes on image cursors."""
    monkeypatch.setattr(lib_qt.sys, "platform", "darwin")
    monkeypatch.setattr(lib_qt.QtCore, "qVersion", lambda: "6.11.1")


@pytest.fixture
def macos_fixed_qt(monkeypatch):
    monkeypatch.setattr(lib_qt.sys, "platform", "darwin")
    monkeypatch.setattr(lib_qt.QtCore, "qVersion", lambda: "6.11.2")


@pytest.mark.parametrize(
    "platform, version, crash",
    [
        ("darwin", "6.11.0", True),
        ("darwin", "6.11.1", True),
        ("darwin", "6.11.2", False),
        ("darwin", "6.12.1", False),
        ("darwin", "6.10.2", False),
        ("linux", "6.11.0", False),
        ("win32", "6.11.1", False),
    ],
)
def test_image_cursors_crash(monkeypatch, platform, version, crash):
    monkeypatch.setattr(lib_qt.sys, "platform", platform)
    monkeypatch.setattr(lib_qt.QtCore, "qVersion", lambda: version)
    assert lib_qt.image_cursors_crash() is crash


def test_shown_while_the_block_runs(qt_offscreen, not_macos):
    with lib_qt.wait_cursor():
        assert _override_shape() == QtCore.Qt.CursorShape.WaitCursor
    assert _override_shape() is None


def test_restored_when_the_block_raises(qt_offscreen, not_macos):
    with pytest.raises(ValueError):
        with lib_qt.wait_cursor():
            raise ValueError("failed")
    assert _override_shape() is None


def test_nested_blocks_restore_in_turn(qt_offscreen, not_macos):
    with lib_qt.wait_cursor():
        with lib_qt.wait_cursor():
            pass
        assert _override_shape() == QtCore.Qt.CursorShape.WaitCursor
    assert _override_shape() is None


def test_not_set_on_macos(qt_offscreen, macos):
    with lib_qt.wait_cursor():
        assert _override_shape() is None
    assert _override_shape() is None


def test_shown_on_macos_with_a_fixed_qt(qt_offscreen, macos_fixed_qt):
    with lib_qt.wait_cursor():
        assert _override_shape() == QtCore.Qt.CursorShape.WaitCursor
    assert _override_shape() is None


@pytest.fixture
def fresh_set_cursor(monkeypatch):
    """Undo the patch applied when lib_qt was imported, and restore the
    patched method after the test."""
    from matplotlib.backends import backend_qt

    canvas = backend_qt.FigureCanvasQT
    calls = []
    monkeypatch.setattr(
        canvas, "set_cursor", lambda self, cursor: calls.append(cursor)
    )
    return canvas, calls


def test_matplotlib_wait_cursor_skipped_on_macos(
    qt_offscreen, macos, fresh_set_cursor
):
    from matplotlib.backend_tools import Cursors

    canvas, calls = fresh_set_cursor
    lib_qt._skip_matplotlib_wait_cursor()
    lib_qt._skip_matplotlib_wait_cursor()  # patches once
    canvas.set_cursor(None, Cursors.WAIT)
    canvas.set_cursor(None, Cursors.POINTER)
    assert calls == [Cursors.POINTER]


@pytest.mark.parametrize("platform", ["not_macos", "macos_fixed_qt"])
def test_matplotlib_wait_cursor_kept_elsewhere(
    qt_offscreen, request, platform, fresh_set_cursor
):
    from matplotlib.backend_tools import Cursors

    request.getfixturevalue(platform)
    canvas, calls = fresh_set_cursor
    lib_qt._skip_matplotlib_wait_cursor()
    canvas.set_cursor(None, Cursors.WAIT)
    assert calls == [Cursors.WAIT]


def test_first_draw_of_a_plot_sets_no_wait_cursor(qt_offscreen, macos):
    """The first draw of a plot with a toolbar (as in Picasso's plot
    windows) leaves the cursor alone; unpatched matplotlib sets the
    busy cursor there."""
    from matplotlib.backends.backend_qtagg import (
        FigureCanvasQTAgg,
        NavigationToolbar2QT,
    )
    from matplotlib.figure import Figure

    lib_qt._skip_matplotlib_wait_cursor()
    canvas = FigureCanvasQTAgg(Figure())
    NavigationToolbar2QT(canvas)
    shapes = []

    def set_cursor(cursor):
        if not isinstance(cursor, QtCore.Qt.CursorShape):
            cursor = cursor.shape()
        shapes.append(cursor)

    canvas.setCursor = set_cursor
    canvas.draw()
    assert QtCore.Qt.CursorShape.WaitCursor not in shapes
