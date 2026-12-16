"""
picasso.notifications
~~~~~~~~~~~~~~~~~~~~~

Sound notifications played when a long-running job finishes.

The user picks one sound file from ``~/.picasso/notification_sounds``
(see :func:`picasso.io.notification_sounds_directory`); the choice is
stored under ``Sound_notification: filename`` in the user settings and
shared by all Picasso modules. Jobs report their duration to
:func:`notify_finished`, which plays the sound if the job took longer
than :func:`min_duration` seconds (``Sound_notification: min_duration``
in the user settings, :data:`MIN_DURATION` by default). A playing sound can be stopped with
:func:`stop`; it is also stopped when Picasso exits. The
``File > Sound notifications`` submenu (with its ``Stop sound`` entry)
is built by ``lib.add_sound_notifications_menu``.

:authors: Rafal Kowalewski
:copyright: Copyright (c) 2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import atexit
import os
import threading
import traceback

from picasso import diagnostics, io

#: Default minimum duration (seconds) of a job for its end to play a
#: sound, used if the user settings hold no valid value.
MIN_DURATION = 60

#: File extensions of the supported sound files.
SOUND_EXTENSIONS = (".mp3", ".wav")

# the sound being played (a playsound3.Sound), so it can be stopped
_current_sound = None
_sound_lock = threading.Lock()


def sounds_directory() -> str:
    """Return the user notification sounds directory, creating it if
    needed (``~/.picasso/notification_sounds``)."""
    return io.notification_sounds_directory()


def available_sounds() -> list[str]:
    """List the supported sound files in the notification sounds
    directory.

    Returns
    -------
    filenames : list of str
        Sorted file names (with extension) of the ``.mp3`` and ``.wav``
        files in ``~/.picasso/notification_sounds``.
    """
    directory = sounds_directory()
    return sorted(
        name
        for name in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, name))
        and os.path.splitext(name)[1].lower() in SOUND_EXTENSIONS
    )


def selected_sound() -> str | None:
    """Return the file name of the selected sound.

    Returns
    -------
    filename : str or None
        The selected file name, or None if no sound is selected or the
        selected file is no longer available.
    """
    section = io.load_user_settings().get("Sound_notification")
    filename = section.get("filename") if isinstance(section, dict) else None
    if isinstance(filename, str) and filename in available_sounds():
        return filename
    return None


def select_sound(filename: str | None) -> None:
    """Store the selected sound in the user settings.

    Parameters
    ----------
    filename : str or None
        File name (with extension) of a sound in the notification
        sounds directory, or None for no sound.
    """
    settings = io.load_user_settings()
    settings["Sound_notification"]["filename"] = filename
    io.save_user_settings(settings)


def min_duration() -> float:
    """Return the minimum duration of a job for its end to play a sound.

    Read from ``min_duration`` in the ``Sound_notification`` section of
    the user settings; a missing key is written with
    :data:`MIN_DURATION` (so that it is visible in the file), unless the
    file on disk could not be read.

    Returns
    -------
    seconds : float
        The minimum duration in seconds. Invalid values (not a number,
        negative) give :data:`MIN_DURATION`.
    """
    settings = io.load_user_settings()
    section = settings["Sound_notification"]
    if not isinstance(section, dict):
        return float(MIN_DURATION)
    # AutoDict creates an empty dict for a missing key: check membership
    if "min_duration" not in section:
        if not io.settings_file_is_broken():
            section["min_duration"] = MIN_DURATION
            io.save_user_settings(settings)
        return float(MIN_DURATION)
    value = section["min_duration"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return float(MIN_DURATION)
    if not value >= 0:  # also rejects NaN
        return float(MIN_DURATION)
    return float(value)


def play(filename: str | None) -> None:
    """Play a sound from the notification sounds directory without
    blocking.

    A sound that is still playing is stopped first. A missing or broken
    audio backend (which happens in the one-click builds) is logged,
    not raised: a notification must never interrupt the job that
    triggered it.

    Parameters
    ----------
    filename : str or None
        File name of the sound. None plays nothing.
    """
    global _current_sound
    if filename is None:
        return
    path = os.path.join(sounds_directory(), filename)
    stop()
    try:
        from playsound3 import playsound

        sound = playsound(path, block=False)
        with _sound_lock:
            _current_sound = sound
    except Exception:  # noqa: BLE001 - notification only
        diagnostics.log_message(
            f"Could not play the sound notification {path}:\n"
            f"{traceback.format_exc()}"
        )


def is_playing() -> bool:
    """Return True if a notification sound is playing."""
    with _sound_lock:
        sound = _current_sound
    try:
        return sound is not None and sound.is_alive()
    except Exception:  # noqa: BLE001 - notification only
        return False


def stop() -> None:
    """Stop the notification sound that is playing, if any.

    Useful for long sound files. Errors from the audio backend are
    logged, not raised.
    """
    global _current_sound
    with _sound_lock:
        sound, _current_sound = _current_sound, None
    if sound is None:
        return
    try:
        if sound.is_alive():
            sound.stop()
    except Exception:  # noqa: BLE001 - notification only
        diagnostics.log_message(
            f"Could not stop the sound notification:\n{traceback.format_exc()}"
        )


# some backends play in a subprocess that would outlive Picasso
atexit.register(stop)


def notify_finished(elapsed: float) -> None:
    """Play the selected sound if a job ran long enough.

    Parameters
    ----------
    elapsed : float
        Duration of the job in seconds. The sound plays only if it
        exceeds :func:`min_duration`.
    """
    if (filename := selected_sound()) is not None and elapsed > min_duration():
        play(filename)
