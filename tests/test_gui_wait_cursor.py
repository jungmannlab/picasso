"""The busy cursor of short blocking GUI steps: ``lib_qt.wait_cursor``.

Qt draws the busy cursor from an image on macOS, which crashed Picasso
on macOS 27 after the display woke from sleep, so it is not set there.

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
    monkeypatch.setattr(lib_qt.sys, "platform", "darwin")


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
