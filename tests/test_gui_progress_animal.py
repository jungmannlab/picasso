"""The turtle (and rabbit) on the progress bars:
``picasso.lib_qt.AnimalProgressBar``, off unless switched on in the user
settings.

:author: Rafal Kowalewski, 2026
:copyright: Copyright (c) 2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

from PyQt6 import QtCore, QtWidgets

from picasso import io, lib_qt


def _switch_on() -> None:
    settings = io.load_user_settings()
    settings[lib_qt.PROGRESS_ANIMAL_SETTING] = True
    io.save_user_settings(settings)


def test_off_by_default_and_written(qt_offscreen):
    assert lib_qt.progress_animal_shown() is False
    # written on first read, so it is visible in the settings file
    settings = io.load_user_settings()
    assert settings[lib_qt.PROGRESS_ANIMAL_SETTING] is False


def test_dialogs_keep_plain_bar_by_default(qt_offscreen):
    dialog = lib_qt.ProgressDialog("Working", 0, 10, None)
    try:
        bars = dialog.findChildren(QtWidgets.QProgressBar)
        assert not any(isinstance(b, lib_qt.AnimalProgressBar) for b in bars)
    finally:
        dialog.close()


def test_dialogs_use_animal_bar_when_on(qt_offscreen):
    _switch_on()
    assert lib_qt.progress_animal_shown() is True
    dialog = lib_qt.ProgressDialog("Working", 2, 10, None)
    try:
        bar = dialog.findChild(lib_qt.AnimalProgressBar)
        assert bar is not None
        # the range survives the new bar
        assert (dialog.minimum(), dialog.maximum()) == (2, 10)
        dialog.set_value(5)
        assert bar.value() == 5
    finally:
        dialog.close()
    status = lib_qt.StatusDialog("Busy", None)
    try:
        bar = status.findChild(lib_qt.AnimalProgressBar)
        assert bar is not None and bar.maximum() == 0
    finally:
        status.close()


def test_rabbit_when_fast_turtle_when_slow(qt_offscreen):
    bar = lib_qt.AnimalProgressBar()
    bar.setRange(0, 100)
    assert bar.animal == "turtle"
    # whole bar in 5 s
    for i in range(11):
        bar._record(0.1 * i, 0.02 * i)
    assert bar.animal == "rabbit"
    # slows down to the whole bar in 100 s: back to the turtle
    for i in range(1, 40):
        bar._record(1.0 + 0.1 * i, 0.2 + 0.001 * i)
    assert bar.animal == "turtle"


def test_slow_task_keeps_turtle_and_new_phase_resets(qt_offscreen):
    bar = lib_qt.AnimalProgressBar()
    bar.setRange(0, 100)
    for i in range(30):  # whole bar in 60 s
        bar._record(0.2 * i, i / 300)
    assert bar.animal == "turtle"
    for i in range(40):  # speeds up to the whole bar in 5 s
        bar._record(6 + 0.1 * i, 0.1 + 0.02 * i)
    assert bar.animal == "rabbit"
    bar._record(11.0, 0.0)  # a new phase starts from the left
    assert bar.animal == "turtle"
    bar._record(12.0, 0.01)
    bar.setRange(0, 0)  # busy indicator: no pace
    assert bar.animal == "turtle"


def test_paints_and_animates(qt_offscreen):
    bar = lib_qt.AnimalProgressBar()
    bar.resize(300, bar.sizeHint().height())
    plain = QtWidgets.QProgressBar()
    assert bar.sizeHint().height() > plain.sizeHint().height()
    bar.show()
    for maximum, animal in ((100, "turtle"), (100, "rabbit"), (0, "turtle")):
        bar.setRange(0, maximum)
        bar.setValue(40)
        bar.animal = animal
        bar._animate()
        bar._animate()
        assert not bar.grab().isNull()
    # busy indicator: the turtle walks to and fro
    bar._x = 299.0
    bar._last_frame = None
    bar._animate()
    bar._animate()
    assert bar._facing == -1
    bar.set_animal_shown(False)
    assert bar.sizeHint().height() == plain.sizeHint().height()
    assert not bar._timer.isActive()
    assert not bar.grab().isNull()
    bar.close()


# ---------------------------------------------------------------------------
# Status bars that end long messages with "..."
# ---------------------------------------------------------------------------

LONG = (
    "Identifying spots: frame 4,321 / 10,000 "
    "(Box Size: 7; Min. Net Gradient: 5,000) ..."
)


def test_status_bar_elides_long_message(qt_offscreen):
    window = QtWidgets.QMainWindow()
    status_bar = lib_qt.use_elided_status_bar(window)
    assert window.statusBar() is status_bar
    label = QtWidgets.QLabel("Frame 1,234 / 10,000")
    status_bar.addPermanentWidget(label)
    window.resize(300, 200)
    window.show()
    qt_offscreen.processEvents()
    status_bar.showMessage(LONG)
    text = status_bar.elided_message()
    assert text != LONG and text.endswith("…")
    # it ends before the permanent widget
    assert status_bar.message_rect().right() < label.x()
    status_bar.grab()  # paints
    assert status_bar._elided
    window.resize(1600, 200)
    qt_offscreen.processEvents()
    assert status_bar.elided_message() == LONG
    status_bar.removeWidget(label)
    assert status_bar._items == []
    window.close()


def test_localize_play_button_shrinks_to_icon(qt_offscreen):
    from picasso.gui import localize, minigame

    settings = io.load_user_settings()
    settings[minigame.SETTINGS_KEY] = {minigame.OFFER_KEY: True}
    io.save_user_settings(settings)
    window = localize.Window()
    try:
        assert isinstance(window.status_bar, lib_qt.ElidedStatusBar)
        window.show()
        widget = window.task_status
        widget._begin()
        button = widget.play_button
        style = QtCore.Qt.ToolButtonStyle
        window.resize(1600, window.height())
        qt_offscreen.processEvents()
        assert button.toolButtonStyle() == style.ToolButtonTextBesideIcon
        window.resize(600, window.height())
        qt_offscreen.processEvents()
        assert button.toolButtonStyle() == style.ToolButtonIconOnly
        assert button.toolTip() == button.text()
        window.resize(1600, window.height())
        qt_offscreen.processEvents()
        assert button.toolButtonStyle() == style.ToolButtonTextBesideIcon
        widget._end_if_idle()
    finally:
        window.close()
