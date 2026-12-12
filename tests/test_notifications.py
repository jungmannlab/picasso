"""Sound notifications (``picasso.notifications``) and the shared
``File > Sound notifications`` submenu (``lib.add_sound_notifications_menu``).

:author: Rafal Kowalewski, 2026
:copyright: Copyright (c) 2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import pytest

from picasso import diagnostics, io, notifications


@pytest.fixture
def sounds_dir(tmp_path, monkeypatch):
    """An isolated sounds folder with two supported files and one not."""
    directory = tmp_path / "notification_sounds"
    directory.mkdir()
    for name in ("Bell.wav", "Ding_dong.mp3", "notes.txt"):
        (directory / name).write_bytes(b"")
    monkeypatch.setattr(
        io, "notification_sounds_directory", lambda: str(directory)
    )
    return directory


@pytest.fixture
def played(monkeypatch):
    """Record the files ``notifications.play`` would play."""
    calls = []
    monkeypatch.setattr(notifications, "play", calls.append)
    return calls


def test_available_sounds_lists_supported_files(sounds_dir):
    assert notifications.available_sounds() == ["Bell.wav", "Ding_dong.mp3"]


def test_selected_sound_defaults_to_none(sounds_dir):
    assert notifications.selected_sound() is None


def test_select_sound_roundtrip(sounds_dir):
    notifications.select_sound("Bell.wav")
    assert notifications.selected_sound() == "Bell.wav"
    notifications.select_sound(None)
    assert notifications.selected_sound() is None


@pytest.mark.parametrize("stored", ["None", "gone.wav", "notes.txt", 3])
def test_selected_sound_ignores_unavailable(sounds_dir, stored):
    # "None" is what earlier versions stored for no sound
    settings = io.load_user_settings()
    settings["Sound_notification"]["filename"] = stored
    io.save_user_settings(settings)
    assert notifications.selected_sound() is None


def test_notify_finished_respects_min_duration(sounds_dir, played):
    notifications.select_sound("Bell.wav")
    notifications.notify_finished(notifications.MIN_DURATION - 1)
    notifications.notify_finished(notifications.MIN_DURATION + 1)
    assert played == ["Bell.wav"]


def test_notify_finished_without_selection_plays_nothing(sounds_dir, played):
    notifications.notify_finished(notifications.MIN_DURATION + 1)
    assert played == []


def test_play_logs_a_broken_backend(sounds_dir, monkeypatch):
    import playsound3

    def broken(*args, **kwargs):
        raise RuntimeError("no audio backend")

    monkeypatch.setattr(playsound3, "playsound", broken)
    messages = []
    monkeypatch.setattr(diagnostics, "log_message", messages.append)
    notifications.play("Bell.wav")  # must not raise
    assert len(messages) == 1 and "no audio backend" in messages[0]


def test_play_none_plays_nothing(monkeypatch):
    import playsound3

    monkeypatch.setattr(
        playsound3, "playsound", lambda *a, **k: pytest.fail("played")
    )
    notifications.play(None)


def _sound_actions(menu):
    return [a for a in menu.actions() if a.isCheckable()]


def test_menu_lists_and_selects_sounds(qapp, sounds_dir, played):
    from PyQt6 import QtWidgets

    from picasso import lib

    file_menu = QtWidgets.QMenu("File")
    menu = lib.add_sound_notifications_menu(file_menu)
    actions = _sound_actions(menu)
    assert [a.text() for a in actions] == ["None", "Bell", "Ding dong"]
    assert actions[0].isChecked()

    actions[1].trigger()
    assert notifications.selected_sound() == "Bell.wav"
    assert played == ["Bell.wav"]  # preview
    assert actions[1].isChecked() and not actions[0].isChecked()


def test_menu_updates_in_place_on_show(qapp, sounds_dir, played):
    from PyQt6 import QtWidgets

    from picasso import lib

    file_menu = QtWidgets.QMenu("File")  # keep the parent alive
    menu = lib.add_sound_notifications_menu(file_menu)
    before = _sound_actions(menu)
    # another window changes the choice; a sound is added and one removed
    notifications.select_sound("Ding_dong.mp3")
    (sounds_dir / "Chime.wav").write_bytes(b"")
    (sounds_dir / "Bell.wav").unlink()
    menu.aboutToShow.emit()

    after = _sound_actions(menu)
    assert after[:3] == before  # kept, e.g. for toolbars holding them
    assert [a.text() for a in after] == ["None", "Bell", "Ding dong", "Chime"]
    bell, ding = after[1], after[2]
    assert not bell.isEnabled()
    assert ding.isChecked()
    # the open-folder action stays last, after the separator
    assert menu.actions()[-2].isSeparator()


class _FakeSound:
    """Stands in for ``playsound3.Sound``."""

    def __init__(self, path):
        self.path = path
        self.alive = True

    def is_alive(self):
        return self.alive

    def stop(self):
        self.alive = False


@pytest.fixture
def fake_backend(monkeypatch):
    """Make ``playsound3.playsound`` return fake sounds, recorded here."""
    import playsound3

    sounds = []

    def fake_playsound(path, block=True):
        assert block is False
        sounds.append(_FakeSound(path))
        return sounds[-1]

    monkeypatch.setattr(playsound3, "playsound", fake_playsound)
    yield sounds
    notifications.stop()


def test_stop_stops_the_playing_sound(sounds_dir, fake_backend):
    notifications.play("Bell.wav")
    assert notifications.is_playing()
    notifications.stop()
    assert not fake_backend[0].alive
    assert not notifications.is_playing()
    notifications.stop()  # nothing playing: no-op


def test_play_stops_the_previous_sound(sounds_dir, fake_backend):
    notifications.play("Bell.wav")
    notifications.play("Ding_dong.mp3")
    first, second = fake_backend
    assert not first.alive and second.alive


def test_stop_logs_a_broken_backend(sounds_dir, fake_backend, monkeypatch):
    notifications.play("Bell.wav")

    def broken():
        raise RuntimeError("cannot stop")

    monkeypatch.setattr(fake_backend[0], "stop", broken)
    messages = []
    monkeypatch.setattr(diagnostics, "log_message", messages.append)
    notifications.stop()  # must not raise
    assert len(messages) == 1 and "cannot stop" in messages[0]


def test_menu_stop_sound_action(qapp, sounds_dir, fake_backend):
    from PyQt6 import QtWidgets

    from picasso import lib

    file_menu = QtWidgets.QMenu("File")
    menu = lib.add_sound_notifications_menu(file_menu)
    (stop_action,) = [a for a in menu.actions() if a.text() == "Stop sound"]
    assert stop_action.isEnabled()  # so that a shortcut always works
    stop_action.trigger()  # nothing playing: no error
    notifications.play("Bell.wav")
    stop_action.trigger()
    assert not fake_backend[0].alive


def _escape_dialog(with_shortcut):
    """A shown dialog, optionally with an Escape shortcut action."""
    from PyQt6 import QtCore, QtGui, QtWidgets

    dialog = QtWidgets.QDialog()
    field = QtWidgets.QLineEdit(dialog)
    fired = []
    if with_shortcut:
        action = QtGui.QAction("Cancel tool", dialog)
        action.setShortcut(QtGui.QKeySequence("Esc"))
        action.setShortcutContext(
            QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut
        )
        action.triggered.connect(lambda: fired.append(True))
        dialog.addAction(action)
    dialog.show()
    dialog.activateWindow()
    field.setFocus()
    return dialog, field, fired


@pytest.mark.parametrize("with_shortcut", [False, True])
@pytest.mark.parametrize("playing", [False, True])
def test_escape_stops_sound_and_nothing_else(
    qapp, sounds_dir, fake_backend, with_shortcut, playing
):
    from PyQt6 import QtCore, QtWidgets
    from PyQt6.QtTest import QTest

    from picasso import lib

    file_menu = QtWidgets.QMenu("File")  # installs the Escape filter
    lib.add_sound_notifications_menu(file_menu)
    dialog, field, fired = _escape_dialog(with_shortcut)
    qapp.processEvents()
    if playing:
        notifications.play("Bell.wav")
    QTest.keyClick(field, QtCore.Qt.Key.Key_Escape)
    qapp.processEvents()
    if playing:
        # only the sound stops: the dialog stays, the shortcut is idle
        assert not fake_backend[0].alive
        assert dialog.isVisible() and fired == []
    elif with_shortcut:
        assert fired == [True]
    else:
        assert not dialog.isVisible()  # Escape closes it as usual
    dialog.close()
    dialog.deleteLater()


def test_min_duration_written_with_default(sounds_dir):
    assert notifications.min_duration() == notifications.MIN_DURATION
    settings = io.load_user_settings()
    assert (
        settings["Sound_notification"]["min_duration"]
        == notifications.MIN_DURATION
    )


@pytest.mark.parametrize(
    "stored, expected",
    [(5, 5.0), (0, 0.0), (2.5, 2.5), (-1, 60.0), ("x", 60.0), (True, 60.0)],
)
def test_min_duration_from_settings(sounds_dir, stored, expected):
    settings = io.load_user_settings()
    settings["Sound_notification"]["min_duration"] = stored
    io.save_user_settings(settings)
    assert notifications.min_duration() == expected


def test_notify_finished_uses_min_duration_setting(sounds_dir, played):
    notifications.select_sound("Bell.wav")
    settings = io.load_user_settings()
    settings["Sound_notification"]["min_duration"] = 5
    io.save_user_settings(settings)
    notifications.notify_finished(4)
    notifications.notify_finished(6)
    assert played == ["Bell.wav"]


def test_menu_writes_min_duration_default(qapp, sounds_dir):
    from PyQt6 import QtWidgets

    from picasso import lib

    file_menu = QtWidgets.QMenu("File")
    lib.add_sound_notifications_menu(file_menu)
    assert "min_duration" in io.load_user_settings()["Sound_notification"]
