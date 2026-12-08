"""Confirmation before Render's File > Remove all localizations.

Render reads ``Confirm removing all localizations`` from the ``Render``
section of the user settings (False, i.e., no question, by default);
when it is on, ticking
"Don't ask again" in the question turns it off.

:author: Rafal Kowalewski, 2026
:copyright: Copyright (c) 2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pandas as pd
import pytest
from PyQt6 import QtCore, QtGui, QtWidgets

from picasso import io
from picasso.gui import render as gui_render

Button = QtWidgets.QMessageBox.StandardButton


def _set_confirm(value) -> None:
    settings = io.load_user_settings()
    settings["Render"][gui_render.CONFIRM_REMOVE_LOCS_KEY] = value
    io.save_user_settings(settings)


def _locs(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "frame": np.arange(100, dtype=np.uint32),
            "x": rng.uniform(0, 32 * 130.0, 100).astype(np.float32),
            "y": rng.uniform(0, 32 * 130.0, 100).astype(np.float32),
            "photons": np.full(100, 1000, dtype=np.float32),
            "sx": np.full(100, 130.0, dtype=np.float32),
            "sy": np.full(100, 130.0, dtype=np.float32),
            "lpx": np.full(100, 13.0, dtype=np.float32),
            "lpy": np.full(100, 13.0, dtype=np.float32),
        }
    )


def _add(window, path, locs: pd.DataFrame) -> None:
    info = [{"Frames": 100, "Width": 32, "Height": 32, "Pixelsize": 130.0}]
    window.view.add(str(path), locs, info, render_=False)


@pytest.fixture
def window(qt_offscreen, tmp_path, monkeypatch):
    """A Render window with one channel; ``remove_locs`` only records
    that it was called."""
    window = gui_render.Window(plugins_loaded=True)
    _add(window, tmp_path / "a.hdf5", _locs())
    window.removed = 0

    def remove_locs():
        window.removed += 1

    monkeypatch.setattr(window, "remove_locs", remove_locs)
    return window


@pytest.fixture
def asking(window):
    """``window``, with the confirmation turned on."""
    _set_confirm(True)
    return window


def _answer(monkeypatch, button, dont_ask=False) -> list:
    """Answer the question with ``button``; returns the list of the
    message boxes shown."""
    shown = []

    def exec_(box):
        shown.append(box)
        box.checkBox().setChecked(dont_ask)
        return button

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", exec_)
    return shown


def test_setting_is_written_with_the_default():
    assert gui_render.confirm_remove_locs_setting() is False
    render_settings = io.load_user_settings()["Render"]
    assert render_settings[gui_render.CONFIRM_REMOVE_LOCS_KEY] is False


def test_render_writes_the_setting_on_start(qt_offscreen):
    gui_render.Window(plugins_loaded=True)
    render_settings = io.load_user_settings()["Render"]
    assert render_settings[gui_render.CONFIRM_REMOVE_LOCS_KEY] is False


def test_invalid_value_falls_back_to_not_asking():
    _set_confirm("yes")
    assert gui_render.confirm_remove_locs_setting() is False


def test_no_question_by_default(window, monkeypatch):
    shown = _answer(monkeypatch, Button.Cancel)
    window.ask_remove_locs()
    assert shown == []
    assert window.removed == 1


def test_cancel_keeps_the_localizations(asking, monkeypatch):
    window = asking
    shown = _answer(monkeypatch, Button.Cancel)
    window.ask_remove_locs()
    assert len(shown) == 1
    assert window.removed == 0


def test_yes_removes_the_localizations(asking, monkeypatch):
    window = asking
    _answer(monkeypatch, Button.Yes)
    window.ask_remove_locs()
    assert window.removed == 1
    render_settings = io.load_user_settings()["Render"]
    assert render_settings[gui_render.CONFIRM_REMOVE_LOCS_KEY] is True


def test_dont_ask_again_turns_the_setting_off(asking, monkeypatch):
    window = asking
    _answer(monkeypatch, Button.Yes, dont_ask=True)
    window.ask_remove_locs()
    assert window.removed == 1
    assert gui_render.confirm_remove_locs_setting() is False
    shown = _answer(monkeypatch, Button.Cancel)
    window.ask_remove_locs()
    assert shown == []
    assert window.removed == 2


def test_dont_ask_again_ignored_on_cancel(asking, monkeypatch):
    window = asking
    _answer(monkeypatch, Button.Cancel, dont_ask=True)
    window.ask_remove_locs()
    assert window.removed == 0
    assert gui_render.confirm_remove_locs_setting() is True


def test_no_question_without_localizations(qt_offscreen, monkeypatch):
    window = gui_render.Window(plugins_loaded=True)
    _set_confirm(True)
    calls = []
    monkeypatch.setattr(window, "remove_locs", lambda: calls.append(1))
    shown = _answer(monkeypatch, Button.Cancel)
    window.ask_remove_locs()
    assert shown == []
    assert calls == [1]


# --- memory of the removed localizations ---


def _delete_scheduled() -> None:
    """Delete the widgets scheduled with ``deleteLater`` and run the
    event loop once, as the application would: only then does PyQt
    release the Python functions connected to the deleted widgets'
    signals. Then collect what only they kept."""
    deferred = QtCore.QEvent.Type.DeferredDelete.value
    QtCore.QCoreApplication.sendPostedEvents(None, deferred)
    QtWidgets.QApplication.processEvents()
    QtCore.QCoreApplication.sendPostedEvents(None, deferred)
    gc.collect()


def test_remove_locs_frees_the_removed_localizations(qt_offscreen, tmp_path):
    # the replaced dialogs used to stay as hidden children of the
    # window, keeping the old view and its localizations in memory
    # until the window closed (tens of GB after many removals)
    window = gui_render.Window(plugins_loaded=True)
    locs = _locs()
    _add(window, tmp_path / "a.hdf5", locs)
    removed_locs = weakref.ref(locs)
    removed_view = weakref.ref(window.view)
    removed_dialog = weakref.ref(window.display_settings_dlg)
    del locs
    window.remove_locs()
    _delete_scheduled()
    assert removed_dialog() is None
    assert removed_view() is None
    assert removed_locs() is None
    window.view.stop_render_worker()


def test_remove_locs_does_not_accumulate_widgets(qt_offscreen, tmp_path):
    window = gui_render.Window(plugins_loaded=True)
    counts = []
    for i in range(3):
        _add(window, tmp_path / f"a{i}.hdf5", _locs(seed=i))
        window.remove_locs()
        _delete_scheduled()
        counts.append(len(window.findChildren(QtWidgets.QWidget)))
    assert counts[0] == counts[1] == counts[2]
    window.view.stop_render_worker()


def test_render_finished_after_remove_locs_is_ignored(qt_offscreen, tmp_path):
    # a render the worker completed before remove_locs stopped it is
    # still queued for the old view; applying it read the rebuilt,
    # empty Files dialog (IndexError in draw_legend)
    window = gui_render.Window(plugins_loaded=True)
    _add(window, tmp_path / "a.hdf5", _locs())
    old_view = window.view
    window.remove_locs()
    image = QtGui.QImage(8, 8, QtGui.QImage.Format.Format_ARGB32)
    old_view._on_render_finished(
        old_view._render_request_id,
        old_view.viewport,
        image,
        100,
        (0.0, 1.0),
        np.zeros((1, 8, 8), dtype=np.float32),
    )
    window.view.stop_render_worker()


def test_remove_locs_while_loading_cancels_the_load(
    qt_offscreen, tmp_path, monkeypatch
):
    # closing the last channel while another file was still being read
    # aborted Picasso: the old view received the file once read and
    # rendered it with the rebuilt, empty Files dialog (IndexError in
    # a slot); its load thread, a child of the old view, could also be
    # destroyed while running
    import threading
    import time

    info = [{"Frames": 100, "Width": 32, "Height": 32, "Pixelsize": 130.0}]
    paths = [str(tmp_path / f"{name}.hdf5") for name in ("a", "b")]
    for path in paths:
        io.save_locs(path, _locs(), info)
    release = threading.Event()
    read = gui_render._read_locs_channels

    def read_slowly(path, *args, **kwargs):
        if path == paths[1]:  # a big file, read until released
            release.wait(30)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(gui_render, "_read_locs_channels", read_slowly)

    def wait_until(condition):
        start = time.monotonic()
        while not condition():
            qt_offscreen.processEvents()
            time.sleep(0.005)
            assert time.monotonic() - start < 30

    window = gui_render.Window(plugins_loaded=True)
    window.view.add_multiple(paths)
    wait_until(lambda: len(window.view.locs) == 1)
    old_view = weakref.ref(window.view)
    window.dataset_dialog.close_file(0)  # the last channel
    assert window.view._load_thread is None
    assert len(gui_render._abandoned_loads) == 1
    release.set()
    gui_render._wait_for_abandoned_loads()
    _delete_scheduled()
    assert window.view.locs == []
    assert old_view() is None
    # the window loads files again
    window.view.add_multiple(paths[:1])
    wait_until(lambda: window.view._load_thread is None)
    assert len(window.view.locs) == 1
    window.view.stop_render_worker()
