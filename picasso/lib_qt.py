"""
picasso.lib_qt
~~~~~~~~~~~~~~

Qt-dependent (PyQt6) handy classes and functions, split out of
``picasso.lib`` so that importing ``picasso.lib`` does not require
PyQt6. All names defined here remain accessible as ``lib.<name>`` -
``picasso.lib`` forwards them lazily via a module ``__getattr__``, so
PyQt6 is only imported on first use.

:authors: Joerg Schnitzbauer, Rafal Kowalewski
:copyright: Copyright (c) 2016-2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import sys
import time
import traceback
import weakref
from collections.abc import Callable
from typing import Any

import yaml
import matplotlib.pyplot as plt

from PyQt6 import QtCore, QtWidgets, QtGui, sip

from picasso import diagnostics, docs_url, io, notifications
from picasso.lib import (
    _dialogs,
    REQUIRED_COLUMNS,
    OperationCanceled,
    is_path_available,
)


class Dialog(QtWidgets.QDialog):
    """Base class for dialogs without 'What's this?' help."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._focus_buttons = ["OK"]
        self.setWindowFlag(
            QtCore.Qt.WindowType.WindowContextHelpButtonHint, False
        )

    def showEvent(self, event):
        """Remove focus from any QPushButton when the dialog is shown,
        so that pressing Enter does not trigger any button by default
        (unless it's called "OK").

        Parameters
        ----------
        event : QtGui.QShowEvent
            The Qt show event.
        """
        super().showEvent(event)
        for button in self.findChildren(QtWidgets.QPushButton):
            if button.text() in self._focus_buttons:
                continue
            button.setDefault(False)
            button.setAutoDefault(False)


def _yaml_indent(text: str) -> float | None:
    """Nesting depth of a YAML line from its leading spaces, or None
    for blank and comment lines.

    A list item ("- ...") counts as half a level deeper than its
    leading spaces, so that it is nested under a key with the same
    indentation (``key:`` followed by ``- item``) while its own
    mapping keys (``  - a: 1`` followed by ``    b: 2``) are nested
    under it.
    """
    stripped = text.lstrip(" ")
    if not stripped or stripped.startswith("#"):
        return None
    indent = float(len(text) - len(stripped))
    if stripped == "-" or stripped.startswith("- "):
        indent += 0.5
    return indent


def yaml_parent_blocks(block: QtGui.QTextBlock) -> list[QtGui.QTextBlock]:
    """Lines that ``block`` is nested under in a YAML document, from
    the outermost (a top-level key) to the innermost.

    Parents are found by indentation. Blank and comment lines belong
    to the next content line.

    Parameters
    ----------
    block : QtGui.QTextBlock
        A line of the YAML document.

    Returns
    -------
    parents : list of QtGui.QTextBlock
        The parent lines, outermost first; empty for top-level lines.
    """
    current = block
    indent = _yaml_indent(current.text())
    while indent is None:
        current = current.next()
        if not current.isValid():
            return []
        indent = _yaml_indent(current.text())
    parents = []
    previous = block.previous()
    while previous.isValid() and indent > 0:
        previous_indent = _yaml_indent(previous.text())
        if previous_indent is not None and previous_indent < indent:
            parents.append(previous)
            indent = previous_indent
        previous = previous.previous()
    return parents[::-1]


def yaml_key(text: str) -> str:
    """Key of a YAML line (``"  pixel_size: 130"`` -> ``"pixel_size"``),
    or the item itself for a list item without a key."""
    stripped = text.strip()
    if stripped.startswith("- "):
        stripped = stripped[2:].lstrip()
    key, separator, _ = stripped.partition(":")
    return key.strip().strip("'\"") if separator else stripped


class StickyParentLines(QtWidgets.QWidget):
    """Overlay that pins the parent lines of the topmost visible line
    of a YAML editor to its top, so that one can see which section
    is shown after scrolling down (like "sticky scroll" in code
    editors). Clicking a pinned line jumps to it.

    Parameters
    ----------
    editor : QtWidgets.QPlainTextEdit
        The YAML editor; the overlay is placed over its viewport.
    max_lines : int, optional
        Maximum number of pinned lines; the innermost ones are kept.
        Default is 5.
    """

    def __init__(
        self, editor: QtWidgets.QPlainTextEdit, max_lines: int = 5
    ) -> None:
        # a child of the editor, not of its viewport: scrolling moves
        # the viewport's children with the text, which made the pinned
        # lines jump with every scroll step
        super().__init__(editor)
        self.editor = editor
        self.max_lines = max_lines
        #: the pinned lines, outermost first
        self.blocks: list[QtGui.QTextBlock] = []
        #: what is drawn, to repaint only when it changes
        self._drawn: tuple = ()
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Parent settings - click to jump to one")
        self.hide()
        # scrolling updates at once, in step with the text; edits and
        # resizing once the editor has laid out its text
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self.refresh)
        editor.verticalScrollBar().valueChanged.connect(
            lambda _: self.refresh()
        )
        editor.horizontalScrollBar().valueChanged.connect(
            lambda _: self.refresh()
        )
        editor.textChanged.connect(lambda: self._timer.start())
        editor.viewport().installEventFilter(self)

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Update when the editor's viewport is resized (re-wrapping
        the lines) or moved.

        Parameters
        ----------
        obj : QtCore.QObject
            The watched object (the editor's viewport).
        event : QtCore.QEvent
            The event.

        Returns
        -------
        bool
            Always False: the event is not consumed.
        """
        if event.type() in (
            QtCore.QEvent.Type.Resize,
            QtCore.QEvent.Type.Move,
        ):
            self._timer.start()
        return False

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Scroll the editor when the wheel turns over the overlay.

        Parameters
        ----------
        event : QtGui.QWheelEvent
            The Qt wheel event.
        """
        QtWidgets.QApplication.sendEvent(self.editor.viewport(), event)

    def _line_height(self) -> int:
        return self.editor.fontMetrics().lineSpacing()

    def refresh(self) -> None:
        """Find the parent lines of the first line below the overlay
        and show them, or hide the overlay if there are none."""
        line_height = self._line_height()
        blocks: list[QtGui.QTextBlock] = []
        # the overlay hides the top lines, so the line whose parents
        # are shown is the one just below it, which depends on how
        # many lines are pinned; a few rounds settle it
        for _ in range(self.max_lines + 1):
            y = len(blocks) * line_height + 1
            top = self.editor.cursorForPosition(QtCore.QPoint(0, y)).block()
            new_blocks = yaml_parent_blocks(top)[-self.max_lines :]
            if [b.blockNumber() for b in new_blocks] == [
                b.blockNumber() for b in blocks
            ]:
                break
            blocks = new_blocks
        self.blocks = blocks
        if not blocks:
            self._drawn = ()
            self.hide()
            return
        viewport = self.editor.viewport().geometry()
        geometry = QtCore.QRect(
            viewport.x(),
            viewport.y(),
            viewport.width(),
            len(blocks) * line_height + 1,
        )
        drawn = (
            tuple(b.blockNumber() for b in blocks),
            tuple(b.text() for b in blocks),
            self.editor.horizontalScrollBar().value(),
            geometry,
        )
        if drawn == self._drawn and self.isVisible():
            return
        self._drawn = drawn
        self.setGeometry(geometry)
        self.show()
        self.raise_()
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Draw the pinned lines on a shaded background with a line
        below them.

        Parameters
        ----------
        event : QtGui.QPaintEvent
            The Qt paint event.
        """
        palette = self.editor.palette()
        painter = QtGui.QPainter(self)
        background = palette.color(QtGui.QPalette.ColorRole.Base)
        background = (
            background.darker(106)
            if background.lightness() > 128
            else background.lighter(130)
        )
        painter.fillRect(self.rect(), background)
        painter.setFont(self.editor.font())
        painter.setPen(palette.color(QtGui.QPalette.ColorRole.Text))
        line_height = self._line_height()
        x = int(
            self.editor.contentOffset().x()
            + self.editor.document().documentMargin()
        )
        for i, block in enumerate(self.blocks):
            rect = QtCore.QRect(x, i * line_height, self.width(), line_height)
            painter.drawText(
                rect,
                QtCore.Qt.AlignmentFlag.AlignLeft
                | QtCore.Qt.AlignmentFlag.AlignVCenter,
                block.text(),
            )
        painter.setPen(palette.color(QtGui.QPalette.ColorRole.Mid))
        bottom = self.height() - 1
        painter.drawLine(0, bottom, self.width(), bottom)
        painter.end()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Move the editor's cursor to the clicked line and scroll it
        into view below the pinned lines.

        Parameters
        ----------
        event : QtGui.QMouseEvent
            The Qt mouse event.
        """
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        index = int(event.position().y()) // self._line_height()
        if not 0 <= index < len(self.blocks):
            return
        block = self.blocks[index]
        cursor = QtGui.QTextCursor(block)
        self.editor.setTextCursor(cursor)
        # the line's own parents are pinned above it once scrolled
        self.editor.verticalScrollBar().setValue(
            max(0, block.firstLineNumber() - index)
        )
        self.editor.setFocus()


class UserSettingsDialog(Dialog):
    """Dialog for inspecting and editing the user settings YAML file.

    ``saved`` is emitted after the edited settings were written, so
    that windows can apply settings that take effect immediately.
    """

    #: Reference listing every settings key, its default and what it
    #: does, grouped by section - see docs/others.rst.
    DOCS_URL = docs_url("others.html#user-settings-file")

    saved = QtCore.pyqtSignal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("User Settings")
        self.setWindowIcon(
            QtGui.QIcon(
                os.path.join(
                    os.path.dirname(__file__), "gui", "icons", "picasso.ico"
                )
            )
        )
        self.setModal(False)
        self.resize(600, 500)

        layout = QtWidgets.QVBoxLayout(self)

        header = QtWidgets.QHBoxLayout()
        path_label = QtWidgets.QLabel(
            f"Settings file: {io._user_settings_filename()}\n"
            "Warning: editing this file can affect the behavior of Picasso.\n"
            "Clearing the file will reset all settings to their default "
            "values."
        )
        path_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        header.addWidget(path_label, 1)
        help_button = HelpButton(self.DOCS_URL)
        header.addWidget(help_button, 0, QtCore.Qt.AlignmentFlag.AlignTop)
        layout.addLayout(header)

        # text search: all matches are highlighted, Enter / Shift+Enter
        # (or the arrows) step through them, Ctrl+F focuses the field
        search_layout = QtWidgets.QHBoxLayout()
        self.search_edit = QtWidgets.QLineEdit()
        self.search_edit.setPlaceholderText("Search settings (Ctrl+F)")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._on_search_text_changed)
        self.search_edit.returnPressed.connect(self.find_next)
        QtGui.QShortcut(
            QtGui.QKeySequence("Shift+Return"),
            self.search_edit,
            self.find_previous,
            context=QtCore.Qt.ShortcutContext.WidgetShortcut,
        )
        QtGui.QShortcut(
            QtGui.QKeySequence.StandardKey.Find, self, self._focus_search
        )
        search_layout.addWidget(self.search_edit, 1)
        self.match_label = QtWidgets.QLabel()
        search_layout.addWidget(self.match_label)
        previous_button = QtWidgets.QToolButton()
        previous_button.setArrowType(QtCore.Qt.ArrowType.UpArrow)
        previous_button.setToolTip("Previous match (Shift+Enter)")
        previous_button.clicked.connect(self.find_previous)
        search_layout.addWidget(previous_button)
        next_button = QtWidgets.QToolButton()
        next_button.setArrowType(QtCore.Qt.ArrowType.DownArrow)
        next_button.setToolTip("Next match (Enter)")
        next_button.clicked.connect(self.find_next)
        search_layout.addWidget(next_button)
        layout.addLayout(search_layout)
        #: (start, end) character positions of the search matches
        self._matches: list[tuple[int, int]] = []
        #: index of the current match in ``_matches``, -1 if none
        self._current_match = -1

        self.editor = QtWidgets.QPlainTextEdit()
        self.editor.setAccessibleName("User settings")
        # fixed width for the YAML indentation, in the size of the
        # application's font
        font = QtGui.QFontDatabase.systemFont(
            QtGui.QFontDatabase.SystemFont.FixedFont
        )
        if self.font().pointSizeF() > 0:
            font.setPointSizeF(self.font().pointSizeF())
        self.editor.setFont(font)
        # edits shift the positions of the matches
        self.editor.textChanged.connect(self._update_matches)
        # clicking elsewhere ends the current match
        self.editor.cursorPositionChanged.connect(self._sync_current_match)
        layout.addWidget(self.editor)
        # the sections of the lines scrolled out of view stay visible
        self.sticky_lines = StickyParentLines(self.editor)
        # full key of the line with the cursor, e.g., Render > Display
        self.path_label = QtWidgets.QLabel()
        self.path_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.path_label.setToolTip("Setting at the cursor")
        self.editor.cursorPositionChanged.connect(self._update_path_label)
        layout.addWidget(self.path_label)

        button_layout = QtWidgets.QHBoxLayout()
        # imported here: picasso.gui.theme imports picasso.lib
        from picasso.gui import theme

        reload_button = QtWidgets.QPushButton("Reload")
        reload_button.setIcon(theme.icon("reload"))
        reload_button.setToolTip(
            "Read the settings file again, discarding unsaved edits."
        )
        reload_button.clicked.connect(self._reload)
        button_layout.addWidget(reload_button)
        button_layout.addStretch()
        save_button = QtWidgets.QPushButton("Save")
        save_button.setIcon(theme.icon("save"))
        save_button.clicked.connect(self.save_settings)
        button_layout.addWidget(save_button)
        layout.addLayout(button_layout)

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """Re-read the settings from disk each time the dialog opens.

        Parameters
        ----------
        event : QtGui.QShowEvent
            The Qt show event.
        """
        super().showEvent(event)
        self.load_settings()

    def load_settings(self) -> None:
        """Read the settings file and display its contents."""
        filename = io._user_settings_filename()
        try:
            with open(filename, "r") as f:
                self.editor.setPlainText(f.read())
        except FileNotFoundError:
            self.editor.setPlainText(
                "# No settings file found. Edit and save to create one."
            )
        self.editor.document().setModified(False)

    def _reload(self) -> None:
        """Reload the settings file, asking first if there are unsaved
        edits."""
        if self.editor.document().isModified():
            reply = QtWidgets.QMessageBox.question(
                self,
                "Reload settings",
                "Reloading the settings file discards your unsaved edits.\n"
                "Do you want to continue?",
                QtWidgets.QMessageBox.StandardButton.Discard
                | QtWidgets.QMessageBox.StandardButton.Cancel,
                QtWidgets.QMessageBox.StandardButton.Cancel,
            )
            if reply != QtWidgets.QMessageBox.StandardButton.Discard:
                return
        self.load_settings()

    def _update_path_label(self) -> None:
        """Show the full key of the line with the cursor, e.g.,
        "Localize > Columns to save > photons"."""
        block = self.editor.textCursor().block()
        keys = [yaml_key(b.text()) for b in yaml_parent_blocks(block)]
        if _yaml_indent(block.text()) is not None:
            keys.append(yaml_key(block.text()))
        self.path_label.setText(" > ".join(keys))

    def _focus_search(self) -> None:
        """Move the focus to the search field, its text selected."""
        self.search_edit.setFocus()
        self.search_edit.selectAll()

    def _on_search_text_changed(self) -> None:
        """Find the new search text and jump to its first match at or
        after the cursor of the editor."""
        self._update_matches()
        if not self._matches:
            return
        position = self.editor.textCursor().selectionStart()
        index = next(
            (
                i
                for i, (start, _) in enumerate(self._matches)
                if start >= position
            ),
            0,
        )
        self._go_to_match(index)

    def _update_matches(self) -> None:
        """Find all (case-insensitive) occurrences of the search text
        in the editor and highlight them; the current match is the one
        under the editor's selection, if any."""
        text = self.search_edit.text()
        self._matches = []
        if text:
            document = self.editor.document()
            cursor = document.find(text, 0)
            while not cursor.isNull():
                self._matches.append(
                    (cursor.selectionStart(), cursor.selectionEnd())
                )
                cursor = document.find(text, cursor)
        self._current_match = self._match_under_selection()
        self._highlight_matches()

    def _match_under_selection(self) -> int:
        """Index of the match selected in the editor, -1 if none."""
        selection = self.editor.textCursor()
        span = (selection.selectionStart(), selection.selectionEnd())
        return next(
            (i for i, match in enumerate(self._matches) if match == span),
            -1,
        )

    def _sync_current_match(self) -> None:
        """Follow the editor's cursor: the current match is the one
        selected, if any."""
        index = self._match_under_selection()
        if index != self._current_match:
            self._current_match = index
            self._highlight_matches()

    def _highlight_matches(self) -> None:
        """Mark all matches in the editor, the current one stronger,
        and show the match count."""
        palette = self.editor.palette()
        match_color = QtGui.QColor(
            palette.color(QtGui.QPalette.ColorRole.Highlight)
        )
        match_color.setAlpha(70)
        selections = []
        for i, (start, end) in enumerate(self._matches):
            selection = QtWidgets.QTextEdit.ExtraSelection()
            selection.cursor = self.editor.textCursor()
            selection.cursor.setPosition(start)
            selection.cursor.setPosition(
                end, QtGui.QTextCursor.MoveMode.KeepAnchor
            )
            if i == self._current_match:
                selection.format.setBackground(
                    palette.color(QtGui.QPalette.ColorRole.Highlight)
                )
                selection.format.setForeground(
                    palette.color(QtGui.QPalette.ColorRole.HighlightedText)
                )
            else:
                selection.format.setBackground(match_color)
            selections.append(selection)
        self.editor.setExtraSelections(selections)

        if not self.search_edit.text():
            self.match_label.setText("")
        elif not self._matches:
            self.match_label.setText("No matches")
        elif self._current_match < 0:
            n = len(self._matches)
            self.match_label.setText(f"{n} match{'es' if n > 1 else ''}")
        else:
            self.match_label.setText(
                f"{self._current_match + 1} of {len(self._matches)}"
            )

    def _go_to_match(self, index: int) -> None:
        """Select the match ``index`` in the editor and scroll to it."""
        self._current_match = index
        start, end = self._matches[index]
        cursor = self.editor.textCursor()
        cursor.setPosition(start)
        cursor.setPosition(end, QtGui.QTextCursor.MoveMode.KeepAnchor)
        self.editor.setTextCursor(cursor)
        self.editor.centerCursor()
        self._highlight_matches()

    def find_next(self) -> None:
        """Go to the next match of the search text, wrapping around."""
        self._step_match(1)

    def find_previous(self) -> None:
        """Go to the previous match of the search text, wrapping
        around."""
        self._step_match(-1)

    def _step_match(self, step: int) -> None:
        """Go ``step`` (1 or -1) matches from the current one, or from
        the editor's cursor if no match is current."""
        if not self._matches:
            return
        n = len(self._matches)
        if self._current_match >= 0:
            index = (self._current_match + step) % n
        else:
            position = self.editor.textCursor().position()
            if step > 0:
                index = next(
                    (
                        i
                        for i, (start, _) in enumerate(self._matches)
                        if start >= position
                    ),
                    0,
                )
            else:
                index = next(
                    (
                        i
                        for i in reversed(range(n))
                        if self._matches[i][1] <= position
                    ),
                    n - 1,
                )
        self._go_to_match(index)

    def save_settings(self) -> None:
        """Validate YAML and write back to the settings file."""
        text = self.editor.toPlainText()
        try:
            parsed = yaml.safe_load(text)
        except yaml.YAMLError as e:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid YAML",
                f"Cannot save — the YAML is invalid:\n\n{e}",
            )
            return
        if parsed is None:
            parsed = {}
        if not isinstance(parsed, dict):
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid settings",
                "Settings must be a YAML mapping (key: value pairs).",
            )
            return
        io.save_user_settings(parsed)
        self.editor.document().setModified(False)
        self.saved.emit()
        QtWidgets.QMessageBox.information(
            self, "Saved", "User settings saved successfully."
        )


def notify_settings_load_error(parent=None) -> bool:
    """Tell the user, once, when the settings file could not be read
    (see ``io.settings_load_error``): default settings are in use, the
    unreadable file was kept as a copy and the file will be rewritten by
    the next save. Returns whether a message was shown."""
    error = io.settings_load_error()
    if error is None:
        return False
    message, kept = error
    text = (
        "The user settings file could not be read, so default settings "
        f"are in use:\n\n{message}\n\n"
    )
    if kept:
        text += f"A copy of the unreadable file was kept as\n{kept}\n\n"
    text += (
        "Picasso rewrites the settings file whenever settings change and "
        "keeps the previous version as settings.yaml.bak. To recover your "
        "settings, fix the YAML in the kept copy and paste it into "
        "File > Picasso settings."
    )
    QtWidgets.QMessageBox.warning(parent, "Settings could not be read", text)
    io.dismiss_settings_load_error()
    return True


_config_load_error_notified = False


def notify_config_load_error(parent=None) -> bool:
    """Tell the user, once per process, when the camera configuration
    could not be read (see ``picasso.load_config``), so no camera is
    configured. Returns whether a message was shown."""
    global _config_load_error_notified
    import picasso

    if picasso.CONFIG_LOAD_ERROR is None or _config_load_error_notified:
        return False
    _config_load_error_notified = True
    QtWidgets.QMessageBox.warning(
        parent,
        "Camera configuration could not be read",
        f"{picasso.CONFIG_LOAD_ERROR}\n\nFix the file and restart Picasso, "
        "see "
        f"{picasso.docs_url('localize/camera.html#localize-camera-config')}",
    )
    return True


def contrast_slider_setting(section: str, default: bool) -> bool:
    """Whether a module shows the contrast slider below its image.

    Reads ``contrast_slider`` from the module's section of the user
    settings; a missing key is written with ``default`` (as the other
    settings are, so that it is visible in the file), unless the file
    on disk could not be read.

    Parameters
    ----------
    section : str
        The module's section of the settings, e.g., ``"Render"``.
    default : bool
        Used if the key is missing or not a boolean.

    Returns
    -------
    show : bool
        True if the slider is shown.
    """
    return bool_setting(section, "contrast_slider", default)


def bool_setting(section: str, key: str, default: bool) -> bool:
    """An on/off user setting of a module.

    Reads ``key`` from the module's section of the user settings; a
    missing key is written with ``default`` (as the other settings are,
    so that it is visible in the file), unless the file on disk could
    not be read.

    Parameters
    ----------
    section : str
        The module's section of the settings, e.g., ``"Render"``.
    key : str
        The setting, e.g., ``"contrast_slider"``.
    default : bool
        Used if the key is missing or not a boolean.

    Returns
    -------
    value : bool
    """
    settings = io.load_user_settings()
    module_settings = settings[section]
    if not isinstance(module_settings, dict):
        return default
    value = module_settings.get(key)
    if isinstance(value, bool):
        return value
    if value is None and not io.settings_file_is_broken():
        module_settings[key] = default
        io.save_user_settings(settings)
    return default


def picks_summary(regions: dict) -> str:
    """Short description of pick regions recorded in the metadata (see
    ``io.recorded_picks``), e.g., "1523 picks (Circle)", shown in place
    of the (often long) list of picks."""
    shape = regions.get("Shape", "Circle")
    try:
        # pixel size 1: the number of picks does not depend on it
        picks = io._picks_from_regions_dict(regions, 1.0, "")[0]
        n = f"{len(picks)} pick" + ("" if len(picks) == 1 else "s")
    except Exception:
        n = "pick regions"
    if shape == io._MIXED_PICKS_SHAPE:
        shape = "different shapes"
    return f"{n} ({shape})"


class MetadataDialog(Dialog):
    """Dialog for inspecting YAML metadata (list of lists of dicts).

    Can be used standalone with any ``infos`` data, making it reusable
    across Picasso modules.

    Pick regions recorded in the metadata (see ``io.recorded_picks``)
    are shown as one row with their number and shape. If
    ``load_picks_requested`` is connected, the context menu of that row
    offers to load them.

    Parameters
    ----------
    parent : QWidget or None
        Parent widget.
    """

    #: (channel index, metadata entry index) of picks the user asked to
    #: load from the context menu
    load_picks_requested = QtCore.pyqtSignal(int, int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Metadata")
        self.setModal(False)
        self.resize(700, 500)

        layout = QtWidgets.QVBoxLayout(self)

        # channel selector
        selector_layout = QtWidgets.QHBoxLayout()
        selector_layout.addWidget(QtWidgets.QLabel("Channel:"))
        self.channel_box = QtWidgets.QComboBox()
        self.channel_box.currentIndexChanged.connect(self._on_channel_changed)
        selector_layout.addWidget(self.channel_box)
        selector_layout.addStretch(1)

        # copy button
        copy_button = QtWidgets.QPushButton("Copy to clipboard")
        copy_button.clicked.connect(self._copy_to_clipboard)
        selector_layout.addWidget(copy_button)

        layout.addLayout(selector_layout)

        # tree widget for structured metadata display
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Key", "Value"])
        self.tree.setAlternatingRowColors(True)
        self.tree.header().setStretchLastSection(True)
        self.tree.setColumnWidth(0, 250)
        self.tree.setContextMenuPolicy(
            QtCore.Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.tree.customContextMenuRequested.connect(self._context_menu)
        layout.addWidget(self.tree)

        self._infos: list[list[dict]] = []
        self._labels: list[str] = []

    def set_infos(
        self,
        infos: list[list[dict]] | list[dict],
        labels: list[str] | str | None = None,
    ) -> None:
        """Set metadata and refresh the display. The user can provide
        the metadata and the label for a single channel as a list of
        dicts and a single string, respectively, or for multiple
        channels as a list of lists of dicts and a list of strings,
        respectively.

        Parameters
        ----------
        infos : list of list of dict or list of dict
            Metadata for each channel. Each element is a list of dicts
            as loaded from a YAML file.
        labels : list of str, optional
            Display labels for each channel (e.g., file paths).
        """
        if isinstance(infos, list) and all(isinstance(i, dict) for i in infos):
            infos = [infos]  # wrap single list of dicts into a list
        if isinstance(labels, str):
            labels = [labels]  # wrap single label into a list
        self._infos = infos
        self._labels = labels or [f"Channel {i}" for i in range(len(infos))]
        self.channel_box.blockSignals(True)
        self.channel_box.clear()
        self.channel_box.addItems(self._labels)
        self.channel_box.blockSignals(False)
        if infos:
            self._on_channel_changed(0)

    def _on_channel_changed(self, index: int) -> None:
        """Populate tree with metadata from the selected channel."""
        self.tree.clear()
        if index < 0 or index >= len(self._infos):
            return
        info_list = self._infos[index]
        for i, info_dict in enumerate(info_list):
            section_label = info_dict.get("Generated by", f"Section {i}")
            section_item = QtWidgets.QTreeWidgetItem(
                [f"[{i}] {section_label}", ""]
            )
            section_item.setExpanded(True)
            font = section_item.font(0)
            font.setBold(True)
            section_item.setFont(0, font)
            if io._is_regions(info_dict.get(io.PICKS_KEY)):
                info_dict = {
                    **info_dict,
                    io.PICKS_KEY: _PicksRow(i, info_dict[io.PICKS_KEY]),
                }
            self._add_dict_to_tree(section_item, info_dict)
            self.tree.addTopLevelItem(section_item)
        self.tree.expandAll()

    def _add_dict_to_tree(
        self,
        parent: QtWidgets.QTreeWidgetItem,
        data: dict | list | object,
    ) -> None:
        """Recursively add dict/list contents to a tree item."""
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, (dict, list)):
                    child = QtWidgets.QTreeWidgetItem([str(key), ""])
                    self._add_dict_to_tree(child, value)
                    parent.addChild(child)
                elif isinstance(value, _PicksRow):
                    child = QtWidgets.QTreeWidgetItem(
                        [str(key), picks_summary(value.regions)]
                    )
                    child.setData(
                        0, QtCore.Qt.ItemDataRole.UserRole, value.entry
                    )
                    if self._can_load_picks():
                        child.setToolTip(1, "Right-click to load these picks.")
                    parent.addChild(child)
                else:
                    child = QtWidgets.QTreeWidgetItem([str(key), str(value)])
                    parent.addChild(child)
        elif isinstance(data, list):
            for i, value in enumerate(data):
                if isinstance(value, (dict, list)):
                    child = QtWidgets.QTreeWidgetItem([f"[{i}]", ""])
                    self._add_dict_to_tree(child, value)
                    parent.addChild(child)
                else:
                    child = QtWidgets.QTreeWidgetItem([f"[{i}]", str(value)])
                    parent.addChild(child)

    def _can_load_picks(self) -> bool:
        """Whether a receiver loads the picks the user asks for."""
        return self.receivers(self.load_picks_requested) > 0

    def _context_menu(self, position: QtCore.QPoint) -> None:
        """Offer to load the picks of the row at ``position``."""
        item = self.tree.itemAt(position)
        if item is None or not self._can_load_picks():
            return
        entry = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if entry is None:
            return
        menu = QtWidgets.QMenu(self)
        action = menu.addAction("Load these picks")
        if menu.exec(self.tree.viewport().mapToGlobal(position)) is action:
            self.load_picks_requested.emit(
                self.channel_box.currentIndex(), int(entry)
            )

    def _copy_to_clipboard(self) -> None:
        """Copy the current channel's metadata to clipboard as YAML,
        with recorded picks summarized as in the tree."""

        index = self.channel_box.currentIndex()
        if index < 0 or index >= len(self._infos):
            return
        info = [
            (
                {**entry, io.PICKS_KEY: picks_summary(entry[io.PICKS_KEY])}
                if isinstance(entry, dict)
                and io._is_regions(entry.get(io.PICKS_KEY))
                else entry
            )
            for entry in self._infos[index]
        ]
        text = yaml.dump_all(info, default_flow_style=False, sort_keys=False)
        QtWidgets.QApplication.clipboard().setText(text)


class _PicksRow:
    """Pick regions of metadata entry ``entry``, shown as one row of the
    ``MetadataDialog``."""

    __slots__ = ("entry", "regions")

    def __init__(self, entry: int, regions: dict) -> None:
        self.entry = entry
        self.regions = regions


def format_time_remaining(elapsed: float, value: int, maximum: int) -> str:
    """Time left until ``maximum`` items are done, extrapolated from
    ``value`` items done in ``elapsed`` seconds, e.g., "03m:12s" or
    "01h:02m:03s" (at most 10 hours are shown).

    Parameters
    ----------
    elapsed : float
        Seconds since the first item was done.
    value : int
        Items done.
    maximum : int
        Number of items.

    Returns
    -------
    remaining : str
        The estimate.
    """
    remaining = int((maximum - value) * elapsed / (value + 1e-6))
    hours, remainder = divmod(remaining, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours > 0:
        hours = min(10, hours)  # limit hours to 10 for display
        return f"{hours:02d}h:{minutes:02d}m:{seconds:02d}s"
    return f"{minutes:02d}m:{seconds:02d}s"


class ElidedStatusBar(QtWidgets.QStatusBar):
    """Status bar that shortens a message too long for it with "...".

    ``QStatusBar`` cuts a long message off mid-word wherever the
    permanent widgets (a progress bar, a frame counter) begin. This one
    ends it with an ellipsis instead and shows the whole message as the
    tooltip of the message area. Otherwise it is a ``QStatusBar``;
    install it with :func:`use_elided_status_bar`.

    Parameters
    ----------
    parent : QtWidgets.QWidget, optional
        The parent widget.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        # (widget, permanent) in the order of the status bar's layout:
        # QStatusBar keeps its items private
        self._items: list[tuple[QtWidgets.QWidget, bool]] = []
        self._elided = False
        self.messageChanged.connect(self._on_message_changed)

    # -- items -------------------------------------------------------------

    def addWidget(self, widget: QtWidgets.QWidget, stretch: int = 0) -> None:
        """See ``QStatusBar.addWidget``."""
        super().addWidget(widget, stretch)
        normal = sum(1 for _, permanent in self._items if not permanent)
        self._items.insert(normal, (widget, False))

    def insertWidget(
        self, index: int, widget: QtWidgets.QWidget, stretch: int = 0
    ) -> int:
        """See ``QStatusBar.insertWidget``."""
        index = super().insertWidget(index, widget, stretch)
        if index >= 0:
            self._items.insert(index, (widget, False))
        return index

    def addPermanentWidget(
        self, widget: QtWidgets.QWidget, stretch: int = 0
    ) -> None:
        """See ``QStatusBar.addPermanentWidget``."""
        super().addPermanentWidget(widget, stretch)
        self._items.append((widget, True))

    def insertPermanentWidget(
        self, index: int, widget: QtWidgets.QWidget, stretch: int = 0
    ) -> int:
        """See ``QStatusBar.insertPermanentWidget``."""
        index = super().insertPermanentWidget(index, widget, stretch)
        if index >= 0:
            self._items.insert(index, (widget, True))
        return index

    def removeWidget(self, widget: QtWidgets.QWidget) -> None:
        """See ``QStatusBar.removeWidget``."""
        super().removeWidget(widget)
        self._items = [item for item in self._items if item[0] is not widget]

    # -- message -----------------------------------------------------------

    def message_rect(self) -> QtCore.QRect:
        """Where the message is drawn: from the left margin to the first
        visible permanent widget (as in ``QStatusBar``)."""
        rtl = self.layoutDirection() == QtCore.Qt.LayoutDirection.RightToLeft
        left, right = 6, self.width() - 12
        for widget, permanent in self._items:
            if sip.isdeleted(widget):
                continue
            if permanent and widget.isVisible():
                if rtl:
                    left = max(left, widget.x() + widget.width() + 2)
                else:
                    right = min(right, widget.x() - 2)
                break
        return QtCore.QRect(left, 0, right - left, self.height())

    def elided_message(self) -> str:
        """The current message as drawn: on one line, ending with "..."
        if it does not fit."""
        message = " ".join(self.currentMessage().split())
        return self.fontMetrics().elidedText(
            message,
            QtCore.Qt.TextElideMode.ElideRight,
            max(self.message_rect().width(), 0),
        )

    def _on_message_changed(self, message: str) -> None:
        if not message:
            self._elided = False
            QtWidgets.QToolTip.hideText()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Paint as ``QStatusBar`` does, with the message elided."""
        message = self.currentMessage()
        painter = QtGui.QPainter(self)
        option = QtWidgets.QStyleOption()
        option.initFrom(self)
        style = self.style()
        style.drawPrimitive(
            QtWidgets.QStyle.PrimitiveElement.PE_PanelStatusBar,
            option,
            painter,
            self,
        )
        for widget, permanent in self._items:
            if sip.isdeleted(widget) or not widget.isVisible():
                continue
            if message and not permanent:
                continue
            rect = widget.geometry().adjusted(-2, -1, 2, 1)
            if not event.rect().intersects(rect):
                continue
            item = QtWidgets.QStyleOption()
            item.rect = rect
            item.palette = self.palette()
            item.state = QtWidgets.QStyle.StateFlag.State_None
            style.drawPrimitive(
                QtWidgets.QStyle.PrimitiveElement.PE_FrameStatusBarItem,
                item,
                painter,
                widget,
            )
        if message:
            text = self.elided_message()
            self._elided = text != " ".join(message.split())
            painter.setPen(self.palette().windowText().color())
            painter.drawText(
                self.message_rect(),
                QtCore.Qt.AlignmentFlag.AlignLeading
                | QtCore.Qt.AlignmentFlag.AlignVCenter
                | QtCore.Qt.TextFlag.TextSingleLine,
                text,
            )
        else:
            self._elided = False

    def event(self, event: QtCore.QEvent) -> bool:
        """Show the whole message as the tooltip if it was shortened."""
        if event.type() == QtCore.QEvent.Type.ToolTip:
            message = self.currentMessage()
            if (
                message
                and self._elided
                and self.message_rect().contains(event.pos())
            ):
                QtWidgets.QToolTip.showText(
                    event.globalPos(), message, self, self.message_rect()
                )
                return True
        return super().event(event)


def use_elided_status_bar(
    window: QtWidgets.QMainWindow,
) -> ElidedStatusBar:
    """Give ``window`` an :class:`ElidedStatusBar`, which ends messages
    too long for it with "..." instead of cutting them off.

    Call before the window's first ``statusBar()``.

    Parameters
    ----------
    window : QtWidgets.QMainWindow
        The window.

    Returns
    -------
    ElidedStatusBar
        The window's new status bar, also returned by
        ``window.statusBar()``.
    """
    status_bar = ElidedStatusBar(window)
    window.setStatusBar(status_bar)
    return status_bar


#: Top-level key of the user settings that puts a turtle on the
#: progress bars (False by default, see :func:`progress_animal_shown`).
PROGRESS_ANIMAL_SETTING = "Turtle on progress bars"


def progress_animal_shown() -> bool:
    """Whether the progress bars show a turtle (a rabbit when the task
    goes fast), see :class:`AnimalProgressBar`.

    Read anew for every progress display, so a change in the user
    settings applies from the next one on. A missing setting is saved
    as False (off by default).

    Returns
    -------
    bool
        The setting ``PROGRESS_ANIMAL_SETTING``.
    """
    settings = io.load_user_settings()
    # AutoDict creates a (falsy) empty dict for a missing key
    if PROGRESS_ANIMAL_SETTING not in settings:
        settings[PROGRESS_ANIMAL_SETTING] = False
        io.save_user_settings(settings)
        return False
    return settings[PROGRESS_ANIMAL_SETTING] is True


class AnimalProgressBar(QtWidgets.QProgressBar):
    """Progress bar with a turtle walking along on top of it, at the
    front of the progress. When the task goes fast (the whole bar would
    take less than ``RABBIT_ENTER`` s at the current pace), a rabbit
    hops along instead. With a busy indicator (no progress known), the
    turtle walks to and fro.

    The animals are painted, so they look alike on every platform and
    in every theme. Without the animal (``set_animal_shown(False)``)
    the bar is a plain ``QProgressBar``.

    Parameters
    ----------
    parent : QtWidgets.QWidget, optional
        The parent widget.
    animal_height : int, optional
        Height of the strip above the bar where the animal walks, in
        pixels. Default: a little more than the height of a line of
        text.
    bar_height : int, optional
        Fixed height of the bar below the animal, in pixels; the style's
        height if None (default).
    """

    #: The rabbit takes over when the whole bar would take less than
    #: this many seconds at the current pace...
    RABBIT_ENTER = 10.0
    #: ...and hands back to the turtle above this many seconds.
    RABBIT_LEAVE = 15.0
    #: Pace measured over the last seconds.
    PACE_WINDOW = 3.0
    #: The animal keeps walking this long after the last progress, in s.
    WALK_AFTER = 1.5
    #: Frame interval of the animation, in ms.
    FRAME_MS = 40

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        animal_height: int | None = None,
        bar_height: int | None = None,
    ) -> None:
        super().__init__(parent)
        self._animal_height = animal_height
        self._bar_height = bar_height
        self._shown = True
        #: "turtle" or "rabbit"
        self.animal = "turtle"
        # (time, fraction) of the recent progress, for the pace
        self._samples: list[tuple[float, float]] = []
        self._last_progress = -math.inf
        # left edge of the animal on screen (None: place it at once)
        self._x: float | None = None
        self._phase = 0.0  # of the steps or hops, in radians
        self._facing = 1  # 1: right, -1: left (busy indicator)
        self._last_frame: float | None = None
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(self.FRAME_MS)
        self._timer.timeout.connect(self._animate)
        self.valueChanged.connect(self._on_value_changed)

    # -- public ------------------------------------------------------------

    def set_animal_shown(self, shown: bool) -> None:
        """Show or hide the animal.

        Parameters
        ----------
        shown : bool
            Whether the animal walks on the bar.
        """
        shown = bool(shown)
        if shown == self._shown:
            return
        self._shown = shown
        self._reset_pace()
        self._x = None
        if not shown:
            self._timer.stop()
        elif self.isVisible():
            self._start()
        self.updateGeometry()
        self.update()

    def animal_shown(self) -> bool:
        """Whether the animal walks on the bar."""
        return self._shown

    def setRange(self, minimum: int, maximum: int) -> None:
        """Set the range; a new range starts the pace anew."""
        super().setRange(minimum, maximum)
        self._reset_pace()

    # -- sizes -------------------------------------------------------------

    def _strip_height(self) -> int:
        if self._animal_height is not None:
            return int(self._animal_height)
        return max(14, round(1.2 * self.fontMetrics().height()))

    def _bar_rect(self) -> QtCore.QRect:
        strip = self._strip_height()
        height = self.height() - strip
        if self._bar_height is not None:
            height = min(height, int(self._bar_height))
        return QtCore.QRect(0, self.height() - height, self.width(), height)

    def _with_strip(self, hint: QtCore.QSize) -> QtCore.QSize:
        if not self._shown:
            return hint
        height = hint.height()
        if self._bar_height is not None:
            height = int(self._bar_height)
        return QtCore.QSize(hint.width(), height + self._strip_height())

    def sizeHint(self) -> QtCore.QSize:
        """The style's size, plus the strip for the animal."""
        return self._with_strip(super().sizeHint())

    def minimumSizeHint(self) -> QtCore.QSize:
        """The style's minimum size, plus the strip for the animal."""
        return self._with_strip(super().minimumSizeHint())

    # -- pace --------------------------------------------------------------

    def _fraction(self) -> float | None:
        """Progress as a fraction of the bar; None for a busy
        indicator."""
        span = self.maximum() - self.minimum()
        if span <= 0:
            return None
        value = min(max(self.value(), self.minimum()), self.maximum())
        return (value - self.minimum()) / span

    def _reset_pace(self) -> None:
        self._samples.clear()
        self.animal = "turtle"

    def _on_value_changed(self, value: int) -> None:
        self._record(time.monotonic(), self._fraction())

    def _record(self, now: float, fraction: float | None) -> None:
        """Note the progress ``fraction`` at time ``now`` (s) and choose
        the animal from the pace."""
        if fraction is None:
            self._reset_pace()
            return
        if self._samples and fraction < self._samples[-1][1]:
            self._reset_pace()  # a new phase starts from the left
        if self._samples and fraction > self._samples[-1][1]:
            self._last_progress = now
        self._samples.append((now, fraction))
        while len(self._samples) > 2 and (
            now - self._samples[1][0] >= self.PACE_WINDOW
        ):
            self._samples.pop(0)
        self._choose_animal(now)

    def _choose_animal(self, now: float) -> None:
        if len(self._samples) < 2:
            return
        t0, f0 = self._samples[0]
        # no progress since the last sample counts as slowing down
        elapsed = now - t0
        if elapsed < 0.5:  # too short to tell
            return
        rate = (self._samples[-1][1] - f0) / elapsed
        whole_bar = math.inf if rate <= 0 else 1 / rate
        if self.animal == "turtle" and whole_bar < self.RABBIT_ENTER:
            self.animal = "rabbit"
        elif self.animal == "rabbit" and whole_bar > self.RABBIT_LEAVE:
            self.animal = "turtle"

    # -- animation ---------------------------------------------------------

    def _start(self) -> None:
        self._last_frame = None
        self._timer.start()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        """Start the animation."""
        super().showEvent(event)
        if self._shown:
            self._start()

    def hideEvent(self, event: QtGui.QHideEvent) -> None:
        """Stop the animation, which costs nothing while hidden."""
        super().hideEvent(event)
        self._timer.stop()
        self._x = None

    def _animal_width(self) -> float:
        return self._strip_height() * (1.6 if self.animal == "turtle" else 1.0)

    def _animate(self) -> None:
        now = time.monotonic()
        dt = 0.0 if self._last_frame is None else now - self._last_frame
        dt = min(dt, 0.2)  # a busy GUI thread: no leaps
        self._last_frame = now
        if self._samples:
            self._choose_animal(now)  # a stall slows the rabbit down
        width = self._animal_width()
        room = max(self.width() - width, 0.0)
        fraction = self._fraction()
        walking = True
        if fraction is None:  # busy indicator: to and fro
            if self._x is None:
                self._x = 0.0
            self._x += self._facing * dt * max(0.12 * self.width(), 20.0)
            if self._x >= room:
                self._x, self._facing = room, -1
            elif self._x <= 0:
                self._x, self._facing = 0.0, 1
        else:
            self._facing = 1
            target = min(max(fraction * self.width() - width, 0.0), room)
            if self._x is None:
                self._x = target
            # stroll to the front of the progress
            self._x += (target - self._x) * min(1.0, 4 * dt)
            walking = (
                abs(target - self._x) > 0.5
                or now - self._last_progress < self.WALK_AFTER
            )
        if walking:
            steps = 2.0 if self.animal == "turtle" else 2.5  # per s
            self._phase = (self._phase + 2 * math.pi * steps * dt) % (
                2 * math.pi
            )
        else:
            self._phase = 0.0  # stands (sits) still
        self.update()

    # -- painting ----------------------------------------------------------

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Paint the bar below the strip and the animal on top of it."""
        if not self._shown:
            super().paintEvent(event)
            return
        painter = QtWidgets.QStylePainter(self)
        option = QtWidgets.QStyleOptionProgressBar()
        self.initStyleOption(option)
        option.rect = self._bar_rect()
        painter.drawControl(
            QtWidgets.QStyle.ControlElement.CE_ProgressBar, option
        )
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        width = self._animal_width()
        x = self._x
        if x is None:
            fraction = self._fraction() or 0.0
            x = fraction * self.width() - width
        x = min(max(x, 0.0), max(self.width() - width, 0.0))
        ground = float(self._bar_rect().top())
        painter.save()
        painter.translate(x + (width if self._facing < 0 else 0), ground)
        painter.scale(self._facing, 1)
        if self.animal == "rabbit":
            self._paint_rabbit(painter, self._strip_height())
        else:
            self._paint_turtle(painter, self._strip_height())
        painter.restore()

    @staticmethod
    def _outlined(
        painter: QtGui.QPainter, fill: QtGui.QColor, width: float = 1.0
    ) -> None:
        pen = QtGui.QPen(fill.darker(165), width)
        pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(fill)

    def _paint_face(
        self,
        painter: QtGui.QPainter,
        eye: QtCore.QPointF,
        cheek: QtCore.QPointF,
    ) -> None:
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor("#2B2B2B"))
        painter.drawEllipse(eye, 1.25, 1.35)
        painter.setBrush(QtGui.QColor("white"))
        painter.drawEllipse(eye + QtCore.QPointF(0.4, -0.5), 0.45, 0.45)
        blush = QtGui.QColor("#F49AB0")
        blush.setAlphaF(0.8)
        painter.setBrush(blush)
        painter.drawEllipse(cheek, 1.3, 0.85)

    def _paint_turtle(self, painter: QtGui.QPainter, height: int) -> None:
        """A turtle facing right, standing on y = 0; 32 x 20 units."""
        painter.scale(height / 20, height / 20)
        painter.translate(0, -20)
        phase = self._phase
        painter.translate(0, -0.6 * abs(math.sin(phase)))  # waddle
        skin = QtGui.QColor("#9BCB6B")
        # legs: the pairs lift in turn
        self._outlined(painter, skin)
        for x, offset in ((7.0, 0.0), (19.0, math.pi)):
            lift = 1.6 * max(0.0, math.sin(phase + offset))
            painter.drawRoundedRect(
                QtCore.QRectF(x, 14.0 - lift, 4.5, 6.0), 2.0, 2.0
            )
        # tail
        painter.drawPolygon(
            QtGui.QPolygonF(
                [
                    QtCore.QPointF(5.0, 13.5),
                    QtCore.QPointF(1.5, 15.5),
                    QtCore.QPointF(5.0, 16.0),
                ]
            )
        )
        # head, nodding a little
        nod = 0.5 * math.sin(2 * phase)
        head = QtCore.QPointF(27.2, 11.0 + nod)
        painter.drawRoundedRect(QtCore.QRectF(21.0, 10.5, 5.0, 4.5), 2, 2)
        painter.drawEllipse(head, 4.4, 4.0)
        # shell: a dome with a rim
        shell = QtGui.QColor("#4E9A55")
        self._outlined(painter, shell)
        dome = QtGui.QPainterPath()
        dome.moveTo(3.5, 15.5)
        dome.arcTo(QtCore.QRectF(3.5, 2.5, 21.0, 26.0), 180.0, -180.0)
        dome.closeSubpath()
        painter.drawPath(dome)
        self._outlined(painter, QtGui.QColor("#7CC07A"))
        painter.drawRoundedRect(QtCore.QRectF(2.5, 14.5, 23.0, 3.0), 1.5, 1.5)
        # spots on the shell
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor("#6DB56F"))
        painter.drawEllipse(QtCore.QPointF(14.0, 8.5), 3.6, 2.8)
        painter.drawEllipse(QtCore.QPointF(8.3, 12.0), 2.3, 1.8)
        painter.drawEllipse(QtCore.QPointF(19.7, 12.0), 2.3, 1.8)
        # face
        self._paint_face(
            painter,
            QtCore.QPointF(28.6, 10.0 + nod),
            QtCore.QPointF(27.6, 12.6 + nod),
        )
        smile = QtGui.QPen(QtGui.QColor("#3D6B2E"), 0.7)
        smile.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        painter.setPen(smile)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawArc(
            QtCore.QRectF(28.8, 11.0 + nod, 2.4, 2.0), 200 * 16, 140 * 16
        )

    def _paint_rabbit(self, painter: QtGui.QPainter, height: int) -> None:
        """A rabbit facing right, hopping on y = 0; 25 x 25 units, the
        top 3 for the hops."""
        painter.scale(height / 25, height / 25)
        painter.translate(0, -22)
        phase = self._phase
        hop = abs(math.sin(phase))
        painter.translate(0, -3.0 * hop)
        fur = QtGui.QColor("#F2EEEA")
        inner = QtGui.QColor("#F6B3C2")
        # ears, laid back while in the air
        for x, tilt in ((15.5, -14.0), (18.0, -4.0)):
            painter.save()
            painter.translate(x, 7.5)
            painter.rotate(tilt - 18.0 * hop)
            self._outlined(painter, fur)
            painter.drawEllipse(QtCore.QRectF(-1.8, -8.0, 3.6, 9.5))
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(inner)
            painter.drawEllipse(QtCore.QRectF(-0.8, -6.5, 1.6, 6.5))
            painter.restore()
        self._outlined(painter, fur)
        # hind foot, stretched out in the air
        painter.drawEllipse(QtCore.QRectF(5.0 - 2.0 * hop, 18.5, 7.0, 3.5))
        # body, tail, front paw, head
        painter.drawEllipse(QtCore.QPointF(10.5, 14.5), 8.5, 5.8)
        painter.drawEllipse(QtCore.QPointF(2.4, 12.5), 2.5, 2.5)
        painter.drawEllipse(QtCore.QRectF(15.5 + 1.5 * hop, 18.8, 3.4, 3.0))
        painter.drawEllipse(QtCore.QPointF(18.8, 10.0), 4.8, 4.4)
        # face
        self._paint_face(
            painter, QtCore.QPointF(20.3, 9.2), QtCore.QPointF(19.6, 11.8)
        )
        painter.setBrush(inner)
        painter.drawEllipse(QtCore.QPointF(23.3, 10.6), 0.9, 0.7)


class ProgressDialog(QtWidgets.QProgressDialog):
    """ProgressDialog displays a progress dialog with a progress bar."""

    # pump the event loop on every update, such that the dialog repaints
    # while the computation blocks the GUI thread; not needed (and
    # re-entrant) when the computation runs on a worker thread
    _process_events = True
    # play the finish sound when the bar reaches its maximum; a task with
    # several phases plays it once the whole task is done instead
    _sound_on_maximum = True

    def __init__(self, description, minimum, maximum, parent):
        # append time estimate to description
        super().__init__(
            description,
            None,
            minimum,
            maximum,
            parent,
            QtCore.Qt.WindowType.CustomizeWindowHint,
        )
        self.description_base = description  # without time estimate
        self.initalized = None
        if progress_animal_shown():
            # a new bar has the default range
            self.setBar(AnimalProgressBar())
            self.setRange(minimum, maximum)
        # functions report several phases to one dialog: Qt's auto-reset
        # would hide it whenever a phase reaches its maximum; the caller
        # closes it when the function returns
        self.setAutoReset(False)
        self.setAutoClose(False)

    def init(self):
        """Arm the dialog: register it, make it modal and start the clock.

        Called lazily on the first :meth:`set_value` so that a fast operation
        never flashes a dialog.
        """
        _dialogs.append(self)
        self.setMinimumDuration(500)
        self.setModal(True)
        self.t0 = time.time()
        self.app = QtCore.QCoreApplication.instance()
        self.initalized = True
        self.count_started = False
        self.finished = False

    def set_value(self, value):
        """Advance the bar, arming the dialog and the time estimate as needed.

        Parameters
        ----------
        value : int
            Cumulative progress so far.
        """
        if not self.initalized:
            self.init()
        self.setValue(value)
        if self.count_started and self.maximum() > 0:
            # estimate time left (none for a busy indicator)
            time_estimate = format_time_remaining(
                time.time() - self.t0_est, value, self.maximum()
            )
            description = (
                f"{self.description_base}"
                f"\nEstimated time remaining: {time_estimate}"
            )
            self.setLabelText(description)
        # sound notification
        if (
            self._sound_on_maximum
            and self.maximum() > 0  # not a busy indicator
            and value >= self.maximum()
            and self.finished is False
        ):
            self.finished = True
            self.play_sound_notification()
        # if value is above zero, count has started, enabling time estimate
        if not self.count_started:
            if value > 0:
                self.count_started = True
                self.t0_est = time.time()
        if self._process_events:
            self.app.processEvents()

    def close(self):
        """Close the dialog for good, cancelling a pending delayed show.

        The first ``set_value`` arms Qt's ``minimumDuration`` timer, which
        calls ``forceShow()`` when it fires. If the task finishes before
        that (which happens with small datasets, while long tasks show the
        dialog on time), the timer would pop the dialog up *after* it was
        closed, leaving it on screen with no one left to close it.
        ``reset()`` stops that timer, hides the bar and clears Qt's
        internal show state, so the dialog cannot re-appear.
        """
        if self.initalized:
            self.reset()
        return super().close()

    def closeEvent(self, event):
        """Unregister the dialog and play the finish sound if it was not
        already played.

        Parameters
        ----------
        event : QtGui.QCloseEvent
            The Qt close event.
        """
        if self in _dialogs:  # not armed yet, or closed twice
            _dialogs.remove(self)
        if self.finished is False:
            self.finished = True
            self.play_sound_notification()

    def zero_progress(self, description=None, *args, **kwargs):
        """Set progress dialog to zero and change the title if given.

        Parameters
        ----------
        description : str, optional
            Label of the new phase. None keeps the current one.
        *args, **kwargs
            Accepted and ignored (e.g. the console bar's ``unit``), for
            ``lib.Progress`` compatibility.
        """
        if description:
            self.setLabelText(description)
            self.description_base = description
        if self.initalized:
            # restart the time-estimate baseline so the next non-zero
            # set_value re-arms the timer for the new phase
            self.count_started = False
        # a function reporting phases may start another one once this one
        # reaches its maximum, so the finish sound waits for close()
        self._sound_on_maximum = False
        self.set_value(0)

    def play_sound_notification(self):
        """Play the selected notification sound if the dialog has been
        open long enough, see :func:`picasso.notifications.notify_finished`.
        """
        if self.initalized:
            notifications.notify_finished(time.time() - self.t0)


class StatusDialog(Dialog):
    """StatusDialog displays the description string and a busy indicator
    in a dialog.

    The busy indicator only moves while the event loop runs, so run the
    work with :func:`run_with_status`, which keeps it on a worker thread.
    """

    def __init__(self, description, parent):
        super(StatusDialog, self).__init__(
            parent,
            QtCore.Qt.WindowType.CustomizeWindowHint,
        )
        _dialogs.append(self)
        vbox = QtWidgets.QVBoxLayout(self)
        label = QtWidgets.QLabel(description)
        label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        vbox.addWidget(label)
        if progress_animal_shown():
            bar = AnimalProgressBar()
        else:
            bar = QtWidgets.QProgressBar()
        bar.setRange(0, 0)  # busy indicator
        bar.setTextVisible(False)
        bar.setMinimumWidth(250)
        vbox.addWidget(bar)
        self.t0 = time.time()
        self.show()
        self.raise_()
        # Paint the dialog before the caller starts its (blocking) work.
        # A single processEvents() is not enough: the window may be mapped
        # before its paint event is delivered, leaving an empty dialog for
        # the whole computation. repaint() forces the paint synchronously.
        app = QtCore.QCoreApplication.instance()
        if app is not None:
            app.processEvents()
        self.repaint()
        if app is not None:
            app.processEvents()

    def closeEvent(self, event):
        """Unregister the dialog and play the notification sound if the task
        ran long enough to warrant one.

        Parameters
        ----------
        event : QtGui.QCloseEvent
            The Qt close event.
        """
        if self in _dialogs:  # closed twice
            _dialogs.remove(self)
        notifications.notify_finished(time.time() - self.t0)


class TaskProgressDialog(ProgressDialog):
    """Progress dialog of a task running on a worker thread, see
    :func:`run_task`.

    Unlike :class:`ProgressDialog`, it has a Cancel button and is driven
    by the worker's progress signals instead of pumping the event loop.
    Cancel (also Escape or closing the dialog) does not hide it: it
    emits ``cancel_requested`` and shows "Canceling..." until the worker
    has reached its next cancellation point and stopped. The task closes
    the dialog with :meth:`finish`.

    A maximum of 0 shows a busy indicator, for steps that report no
    progress.

    If the user switched the minigame on (it is off by default), "Play a
    minigame" (``play_requested``) lets the task hand its progress over
    to it, see :mod:`picasso.gui.minigame`.
    """

    _process_events = False
    _sound_on_maximum = False

    cancel_requested = QtCore.pyqtSignal()
    play_requested = QtCore.pyqtSignal()

    def __init__(self, description, maximum, parent, title=None):
        super().__init__(description, 0, maximum, parent)
        self.setCancelButtonText("Cancel")
        self._cancel_button = self.findChild(QtWidgets.QPushButton)
        # QProgressDialog has no layout to add a button to: the Play
        # button is placed left of Cancel in resizeEvent; none unless the
        # user switched the game on
        from picasso.gui import minigame

        self._play_button = None
        if minigame.offered():
            self._play_button = QtWidgets.QPushButton(
                minigame.play_button_text(), self
            )
            self._play_button.setIcon(minigame.play_icon())
            self._play_button.setAutoDefault(False)
            self._play_button.clicked.connect(self.play_requested)
        # QProgressDialog hides itself on cancel and, with auto-reset and
        # auto-close, at the maximum; only the task may close this one
        self.canceled.disconnect(self.cancel)
        self.canceled.connect(self.request_cancel)
        self.setAutoReset(False)
        self.setAutoClose(False)
        if title:
            self.setWindowTitle(title)
        self.cancel_was_requested = False
        self._closing = False
        self.set_value(0)  # arm: modal, delayed show, clock

    def sizeHint(self) -> QtCore.QSize:
        """Wide enough for the Play button next to Cancel."""
        hint = super().sizeHint()
        # Qt asks while the dialog is being built, before the buttons
        cancel = getattr(self, "_cancel_button", None)
        play = getattr(self, "_play_button", None)
        if cancel is None or play is None:
            return hint
        margin = self.style().pixelMetric(
            QtWidgets.QStyle.PixelMetric.PM_LayoutLeftMargin
        )
        width = (
            play.sizeHint().width() + cancel.sizeHint().width() + 4 * margin
        )
        return QtCore.QSize(max(hint.width(), width), hint.height())

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Place the Play button left of Cancel, on the dialog's left
        margin."""
        super().resizeEvent(event)
        cancel = getattr(self, "_cancel_button", None)
        play = getattr(self, "_play_button", None)
        if cancel is None or play is None:
            return
        size = play.sizeHint()
        margin = self.style().pixelMetric(
            QtWidgets.QStyle.PixelMetric.PM_LayoutLeftMargin
        )
        play.setGeometry(
            margin,
            cancel.geometry().center().y() - size.height() // 2,
            min(size.width(), max(cancel.x() - 2 * margin, 0)),
            size.height(),
        )

    def set_value(self, value):
        """Advance the bar; see :meth:`ProgressDialog.set_value`.

        Parameters
        ----------
        value : int
            Cumulative progress so far, ignored by the busy indicator.
        """
        if self.maximum() == 0:  # busy indicator, no time estimate
            if not self.initalized:
                self.init()
            self.setValue(0)
            return
        super().set_value(value)

    def request_cancel(self):
        """Show that the task is being canceled and emit
        ``cancel_requested``, once."""
        if self.cancel_was_requested:
            return
        self.cancel_was_requested = True
        self.finished = True  # no finish sound for a canceled task
        self.setRange(0, 0)  # busy until the worker has stopped
        self.setLabelText(
            "Canceling...\nWaiting for the current step to finish."
        )
        if self._cancel_button is not None:
            self._cancel_button.setEnabled(False)
        if self._play_button is not None:
            self._play_button.hide()
        self.cancel_requested.emit()

    def reject(self):
        """Escape cancels the task instead of hiding the dialog."""
        self.canceled.emit()

    def closeEvent(self, event):
        """Cancel the task instead of closing, unless the task closes the
        dialog via :meth:`finish`.

        Parameters
        ----------
        event : QtGui.QCloseEvent
            The Qt close event.
        """
        if self._closing:
            super().closeEvent(event)
        else:
            event.ignore()
            self.canceled.emit()

    def finish(self, completed: bool) -> None:
        """Close the dialog for good.

        Parameters
        ----------
        completed : bool
            Whether the task ran to completion, which plays the finish
            sound if the task took long enough.
        """
        try:
            self.canceled.disconnect()
        except TypeError:  # finished twice
            pass
        if completed and not self.finished:
            self.play_sound_notification()
        self.finished = True
        self._closing = True
        self.close()


class TaskProgress(QtCore.QObject):
    """Progress tracker handed to the function run by :func:`run_task`.

    Implements the ``lib.Progress`` interface, so analysis functions that
    take a ``progress`` argument run unchanged on the worker thread.
    Updates reach the dialog on the GUI thread through queued signals,
    at most every ``INTERVAL`` seconds.

    Once the user canceled the task, the next ``set_value`` (or
    ``zero_progress``, ``check_canceled``) raises
    ``lib.OperationCanceled``, so every progress update is a
    cancellation point.

    Parameters
    ----------
    description : str
        Label of the first phase.
    maximum : int
        Maximum of the first phase; 0 shows a busy indicator.
    """

    #: Minimum time between two value updates sent to the dialog, in s.
    INTERVAL = 0.05

    value_changed = QtCore.pyqtSignal(int)
    maximum_changed = QtCore.pyqtSignal(int)
    label_changed = QtCore.pyqtSignal(str)
    phase_changed = QtCore.pyqtSignal(str)

    def __init__(self, description: str, maximum: int) -> None:
        super().__init__()
        self.description_base = description
        self._maximum = int(maximum)
        self._value = 0
        self._last_emit = 0.0
        self._canceled = False  # set from the GUI thread

    @property
    def canceled(self) -> bool:
        """Whether the user canceled the task."""
        return self._canceled

    def cancel(self) -> None:
        """Request cancellation, which the next update raises."""
        self._canceled = True

    def check_canceled(self) -> None:
        """Raise ``lib.OperationCanceled`` if the task was canceled.

        For explicit cancellation points between steps that report no
        progress, e.g. before saving the result.

        Raises
        ------
        OperationCanceled
            If the user canceled the task.
        """
        if self._canceled:
            raise OperationCanceled

    def set_value(self, value, *args, **kwargs) -> None:
        """Report the cumulative progress of the current phase.

        Parameters
        ----------
        value : int
            Cumulative progress so far.
        *args, **kwargs
            Accepted and ignored, for ``ProgressDialog`` compatibility.

        Raises
        ------
        OperationCanceled
            If the user canceled the task.
        """
        self.check_canceled()
        self._value = int(value)
        now = time.monotonic()
        if (
            now - self._last_emit >= self.INTERVAL
            or self._value >= self._maximum
        ):
            self._last_emit = now
            self.value_changed.emit(self._value)

    def value(self) -> int:
        """The progress last reported."""
        return self._value

    def setMaximum(self, maximum, *args, **kwargs) -> None:
        """Set the maximum of the current phase.

        Parameters
        ----------
        maximum : int
            The value progress runs up to; 0 shows a busy indicator.
        *args, **kwargs
            Accepted and ignored, for ``ProgressDialog`` compatibility.
        """
        self._maximum = int(maximum)
        self.maximum_changed.emit(self._maximum)

    def maximum(self) -> int:
        """The maximum of the current phase."""
        return self._maximum

    def setLabelText(self, text, *args, **kwargs) -> None:
        """Show ``text`` in the dialog, until the next time estimate.

        Parameters
        ----------
        text : str
            Label text.
        *args, **kwargs
            Accepted and ignored, for ``ProgressDialog`` compatibility.
        """
        self.label_changed.emit(str(text))

    def zero_progress(self, description=None, *args, **kwargs) -> None:
        """Start a new phase at zero progress.

        Parameters
        ----------
        description : str, optional
            Label of the new phase. None keeps the current one.
        *args, **kwargs
            Accepted and ignored, for ``ProgressDialog`` compatibility.

        Raises
        ------
        OperationCanceled
            If the user canceled the task.
        """
        self.check_canceled()
        if description:
            self.description_base = description
        self._value = 0
        self._last_emit = time.monotonic()
        self.phase_changed.emit(self.description_base)

    def init(self, *args, **kwargs) -> None:
        """Do nothing; the dialog is armed by the task."""

    def update(self, *args, **kwargs) -> None:
        """Do nothing."""

    def close(self, *args, **kwargs) -> None:
        """Do nothing; the task closes the dialog when the function
        returns."""

    def closeEvent(self, *args, **kwargs) -> None:
        """Do nothing."""

    def play_sound_notification(self, *args, **kwargs) -> None:
        """Do nothing; the dialog plays it when the task completes."""


class _TaskThread(QtCore.QThread):
    """Runs a task's function and keeps its outcome for the GUI thread."""

    def __init__(self, fn: Callable, progress: TaskProgress) -> None:
        super().__init__()
        self._fn = fn
        self._progress = progress
        self.outcome = None  # "finished", "canceled" or "failed"
        self.result = None
        self.error = None

    def run(self) -> None:
        try:
            self.result = self._fn(self._progress)
            self.outcome = "finished"
        except OperationCanceled:
            self.outcome = "canceled"
        except BaseException as error:  # noqa: BLE001 - reported by Task
            self.error = error
            self.outcome = "failed"


class _InputBlocker(QtCore.QObject):
    """Swallow user input to all windows except modal dialogs, i.e.,
    the task's progress dialog and any message box, while tasks run.

    A computation on the GUI thread froze all input; a task keeps that
    guarantee (the user cannot change the data the worker reads, start a
    second task or close a window under it) while windows still repaint.
    The filter covers the time before the progress dialog shows (which
    is delayed, so quick tasks do not flash a dialog) and non-modal
    windows the modal dialog does not block, e.g. linked windows.
    """

    _BLOCKED = frozenset(
        {
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.QEvent.Type.MouseButtonRelease,
            QtCore.QEvent.Type.MouseButtonDblClick,
            QtCore.QEvent.Type.Wheel,
            QtCore.QEvent.Type.KeyPress,
            QtCore.QEvent.Type.KeyRelease,
            QtCore.QEvent.Type.ShortcutOverride,
            QtCore.QEvent.Type.Shortcut,
            QtCore.QEvent.Type.ContextMenu,
            QtCore.QEvent.Type.Close,
            QtCore.QEvent.Type.DragEnter,
            QtCore.QEvent.Type.DragMove,
            QtCore.QEvent.Type.Drop,
            QtCore.QEvent.Type.TouchBegin,
            QtCore.QEvent.Type.TouchUpdate,
            QtCore.QEvent.Type.TouchEnd,
            QtCore.QEvent.Type.TabletPress,
            QtCore.QEvent.Type.TabletRelease,
            QtCore.QEvent.Type.NativeGesture,
            QtCore.QEvent.Type.Gesture,
        }
    )

    def __init__(self) -> None:
        super().__init__()
        self._count = 0

    def acquire(self) -> None:
        if self._count == 0:
            QtCore.QCoreApplication.instance().installEventFilter(self)
        self._count += 1

    def release(self) -> None:
        self._count -= 1
        if self._count == 0:
            QtCore.QCoreApplication.instance().removeEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() not in self._BLOCKED:
            return False
        # window-level objects (QWindow) forward input to their widgets,
        # which are filtered below
        if not isinstance(obj, QtWidgets.QWidget):
            return False
        # unbound: many widgets shadow window() with a ``window`` attribute
        if QtWidgets.QWidget.window(obj).isModal():
            return False
        if event.type() in (
            QtCore.QEvent.Type.Close,
            QtCore.QEvent.Type.ShortcutOverride,
        ):
            # a close event must be ignored to keep the window open; an
            # accepted override stops the key from triggering a shortcut
            if event.type() == QtCore.QEvent.Type.Close:
                event.ignore()
            else:
                event.accept()
        return True


_input_blocker = None
# running tasks, referenced such that a running QThread is never
# garbage-collected (which aborts the process)
_running_tasks = []


def _stop_running_tasks() -> None:
    """Cancel all running tasks and wait for their threads, called when
    the application quits."""
    for task in list(_running_tasks):
        task.cancel()
        task.wait()


def _acquire_input_blocker() -> None:
    """Block user input to non-modal windows until the matching
    ``_input_blocker.release()``, see :class:`_InputBlocker`."""
    global _input_blocker
    if _input_blocker is None:
        _input_blocker = _InputBlocker()
        app = QtCore.QCoreApplication.instance()
        app.aboutToQuit.connect(_stop_running_tasks)
    _input_blocker.acquire()


def gui_busy() -> bool:
    """Whether a task (``run_task``) or a status step
    (``run_with_status``) is running, i.e., user input is blocked."""
    return _input_blocker is not None and _input_blocker._count > 0


def image_cursors_crash() -> bool:
    """Whether the running Qt crashes when it shows a cursor drawn from
    an image: Qt 6.11.0 and 6.11.1 on macOS (QTBUG-147602)."""
    return sys.platform == "darwin" and QtCore.qVersion() in (
        "6.11.0",
        "6.11.1",
    )


def mouse_position(widget: QtWidgets.QWidget) -> QtCore.QPoint | None:
    """Position of the mouse in ``widget``'s coordinates, or None when
    the mouse is not over the widget.

    Read from the system rather than from the last mouse event, so it
    is also correct after the widget changed without the mouse moving
    (e.g., a keyboard shortcut or a menu action).
    """
    if not widget.underMouse():
        return None
    pos = widget.mapFromGlobal(QtGui.QCursor.pos())
    return pos if widget.rect().contains(pos) else None


@contextlib.contextmanager
def wait_cursor():
    """Show the busy cursor while the ``with`` block runs.

    With Qt 6.11.0 and 6.11.1 on macOS the cursor is left as it is: Qt
    draws the busy cursor from an image there, which crashes on recent
    macOS versions (QTBUG-147602, fixed in Qt 6.11.2). macOS shows its
    own busy cursor when the application does not respond.
    """
    if image_cursors_crash():
        yield
        return
    QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
    try:
        yield
    finally:
        QtWidgets.QApplication.restoreOverrideCursor()


def _skip_matplotlib_wait_cursor() -> None:
    """Keep matplotlib's Qt canvases from showing the busy cursor where
    it crashes (:func:`image_cursors_crash`).

    matplotlib sets it on the first draw of a plot (and on draws more
    than a second apart), which crashed the plot windows of Filter,
    Render and the other modules. Other cursors are left as they are.
    """
    if not image_cursors_crash():
        return
    from matplotlib.backend_tools import Cursors
    from matplotlib.backends import backend_qt

    canvas = backend_qt.FigureCanvasQT
    if getattr(canvas.set_cursor, "_picasso_skips_wait", False):
        return
    set_cursor = canvas.set_cursor

    def set_cursor_without_wait(self, cursor):
        if cursor != Cursors.WAIT:
            set_cursor(self, cursor)

    set_cursor_without_wait._picasso_skips_wait = True
    canvas.set_cursor = set_cursor_without_wait


_skip_matplotlib_wait_cursor()


class Task(QtCore.QObject):
    """A function running on a worker thread behind a cancelable progress
    dialog. Created and started by :func:`run_task`, which describes the
    behavior.

    Attributes
    ----------
    progress : TaskProgress
        Progress tracker passed to the function.
    dialog : TaskProgressDialog
        The progress dialog.
    outcome : {"finished", "canceled", "failed"} or None
        How the task ended; None while it runs.
    """

    def __init__(
        self,
        fn: Callable,
        description: str,
        parent: QtWidgets.QWidget,
        maximum: int,
        on_finished: Callable | None,
        on_failed: Callable | None,
        on_canceled: Callable | None,
        title: str | None,
    ) -> None:
        super().__init__()
        self._on_finished = on_finished
        self._on_failed = on_failed
        self._on_canceled = on_canceled
        self.outcome = None
        self.description = description
        self._parent = parent
        self.progress = TaskProgress(description, maximum)
        self.dialog = TaskProgressDialog(description, maximum, parent, title)
        self.progress.value_changed.connect(self._on_value)
        self.progress.maximum_changed.connect(self._on_maximum)
        self.progress.label_changed.connect(self._on_label)
        self.progress.phase_changed.connect(self._on_phase)
        self.dialog.cancel_requested.connect(self.cancel)
        self.dialog.play_requested.connect(self.play)
        # the task as the minigame shows it, once the user played
        self.game_link = None
        self._thread = _TaskThread(fn, self.progress)
        self._thread.finished.connect(self._on_thread_finished)

    def start(self) -> None:
        """Block input and start the worker thread."""
        _acquire_input_blocker()
        _running_tasks.append(self)
        self._thread.start()

    def cancel(self) -> None:
        """Request cancellation. The function stops at its next progress
        update; its result, if it still completes, is discarded."""
        self.progress.cancel()

    def is_running(self) -> bool:
        """Whether the task has not ended yet, i.e., its callbacks have
        not been called."""
        return self.outcome is None

    def wait(self, msecs: int | None = None) -> bool:
        """Block until the worker thread has stopped. The callbacks run
        later, from the event loop.

        Parameters
        ----------
        msecs : int, optional
            Timeout in ms. None waits indefinitely.

        Returns
        -------
        stopped : bool
            False if the timeout expired first.
        """
        if msecs is None:
            return self._thread.wait()
        return self._thread.wait(msecs)

    def _dialog_alive(self) -> bool:
        return not sip.isdeleted(self.dialog)

    def _forward(self) -> bool:
        """Whether progress updates should reach the dialog."""
        return self._dialog_alive() and not self.progress.canceled

    def _on_value(self, value: int) -> None:
        if self._forward():
            self.dialog.set_value(value)

    def _on_maximum(self, maximum: int) -> None:
        if self._forward():
            self.dialog.setMaximum(maximum)

    def _on_label(self, text: str) -> None:
        if self._forward():
            self.dialog.setLabelText(text)

    def _on_phase(self, description: str) -> None:
        if self._forward():
            self.dialog.zero_progress(description)

    def play(self) -> None:
        """Open the minigame (:mod:`picasso.gui.minigame`) in place of
        the progress dialog: the game shows the progress and blocks the
        other windows until the task ended, as the dialog did. Closing
        the game brings the dialog back."""
        from picasso.gui import minigame

        if not self.is_running():
            return
        if self.game_link is None:
            # QWidget.window: views (e.g. Render's) shadow it with an
            # attribute holding their main window
            window = (
                QtWidgets.QWidget.window(self._parent)
                if self._parent
                else None
            )
            link = minigame.TaskLink(self.description, window=window)
            dialog = self.dialog
            link.start_phase(dialog.description_base, dialog.maximum())
            link.set_progress(max(dialog.value(), 0))
            progress = self.progress
            progress.value_changed.connect(link.set_progress)
            progress.maximum_changed.connect(link.set_maximum)
            progress.label_changed.connect(link.set_label)
            progress.phase_changed.connect(link.start_phase)
            link.detached.connect(self._on_game_detached)
            self.game_link = link
        if self._dialog_alive():
            self.dialog.hide()
        minigame.play(self.game_link, modal=True)

    def _on_game_detached(self) -> None:
        """The game was closed while the task runs: show the dialog."""
        if self.is_running() and self._dialog_alive():
            self.dialog.show()

    def _on_thread_finished(self) -> None:
        thread = self._thread
        thread.wait()  # run() has returned; make sure the thread is done
        outcome = thread.outcome
        if self.progress.canceled and outcome != "canceled":
            # the user asked to cancel: discard a late result, and only
            # log an error, which the cancellation may have caused
            if outcome == "failed":
                diagnostics.log_message(
                    "Error in a canceled task:\n"
                    + "".join(
                        traceback.format_exception(
                            type(thread.error),
                            thread.error,
                            thread.error.__traceback__,
                        )
                    )
                )
            outcome = "canceled"
        self.outcome = outcome
        result, error = thread.result, thread.error
        thread.result = thread.error = None

        # tear down before calling back, so a callback can start a task
        if self._dialog_alive():
            self.dialog.finish(completed=outcome == "finished")
            self.dialog.deleteLater()
        _input_blocker.release()
        _running_tasks.remove(self)
        if self.game_link is not None:
            # the game stays open (and stops blocking the windows)
            self.game_link.end(outcome)

        if outcome == "finished":
            if self._on_finished is not None:
                self._on_finished(result)
        elif outcome == "failed":
            if self._on_failed is not None:
                self._on_failed(error)
            else:
                sys.excepthook(type(error), error, error.__traceback__)
        elif self._on_canceled is not None:
            self._on_canceled()


def run_task(
    fn: Callable,
    description: str,
    parent: QtWidgets.QWidget,
    on_finished: Callable | None = None,
    *,
    maximum: int = 0,
    on_failed: Callable | None = None,
    on_canceled: Callable | None = None,
    title: str | None = None,
) -> Task:
    """Run ``fn(progress)`` on a worker thread behind a cancelable
    progress dialog.

    The GUI stays responsive (windows repaint) while user input is
    blocked as during a computation on the GUI thread, except for the
    dialog's Cancel button. ``fn`` receives a :class:`TaskProgress`,
    which can be passed to any function that takes a progress dialog or
    a progress callback (``progress.set_value``). Cancel makes the next
    progress update raise ``lib.OperationCanceled``, which ends the task
    as canceled.

    ``fn`` runs on the worker thread, so it must not touch widgets or
    mutate GUI state: read the inputs before, and apply the result in
    ``on_finished``, which runs on the GUI thread.

    Parameters
    ----------
    fn : callable
        Takes the ``TaskProgress`` and returns the result.
    description : str
        Label of the progress dialog.
    parent : QWidget
        Parent of the progress dialog.
    on_finished : callable, optional
        Called with the result of ``fn`` if it completed and was not
        canceled. Default None.
    maximum : int, optional
        Maximum of the progress bar; 0 (default) shows a busy indicator
        until ``fn`` sets a maximum.
    on_failed : callable, optional
        Called with the exception raised by ``fn``. None (default) shows
        it like any uncaught exception (see :func:`install_excepthook`).
    on_canceled : callable, optional
        Called once the task stopped after the user canceled it. Default
        None.
    title : str, optional
        Window title of the progress dialog. Default None.

    Returns
    -------
    task : Task
        The started task.
    """
    task = Task(
        fn,
        description,
        parent,
        maximum,
        on_finished,
        on_failed,
        on_canceled,
        title,
    )
    task.start()
    return task


def run_with_status(
    fn: Callable,
    description: str,
    parent: QtWidgets.QWidget,
) -> Any:
    """Run ``fn()`` on a worker thread behind a :class:`StatusDialog`
    and return its result.

    For steps that report no progress and cannot be canceled. Unlike
    :func:`run_task`, the call blocks until ``fn`` returns, so the
    caller reads like a computation on the GUI thread, while the event
    loop keeps running: windows repaint and the busy indicator moves.
    User input is blocked meanwhile, as in :func:`run_task`.

    ``fn`` runs on the worker thread, so it must not touch widgets or
    mutate GUI state: read the inputs before and apply the result after
    the call.

    Parameters
    ----------
    fn : callable
        Takes no arguments and returns the result.
    description : str
        Label of the status dialog.
    parent : QWidget
        Parent of the status dialog.

    Returns
    -------
    result : Any
        What ``fn`` returned.

    Raises
    ------
    BaseException
        Whatever ``fn`` raised, re-raised on the GUI thread.
    """
    status = StatusDialog(description, parent)
    thread = _TaskThread(lambda progress: fn(), None)
    loop = QtCore.QEventLoop()
    # queued to the GUI thread, so it cannot quit the loop before exec()
    thread.finished.connect(loop.quit)
    _acquire_input_blocker()
    try:
        thread.start()
        loop.exec()
        thread.wait()
    finally:
        _input_blocker.release()
        status.close()
    if thread.outcome == "failed":
        raise thread.error
    return thread.result


class CollapsibleHeader(QtWidgets.QAbstractButton):
    """Clickable header of a ``CollapsibleGroupBox``.

    Shows a chevron that turns from right (collapsed) to down
    (expanded), the title and, while collapsed, a muted summary on the
    right. The header is highlighted on hover and shows a focus ring
    when reached with the Tab key. All colors come from the palette, so
    that light and dark themes work alike.

    Parameters
    ----------
    title : str
        Title, shown in bold.
    summary : str, optional
        Short description of the contents, shown on the right while
        collapsed. Default "".
    parent : QWidget or None, optional
        Parent widget. Default None.

    Attributes
    ----------
    checkbox : QCheckBox or None
        Shown between the chevron and the title for a checkable
        ``CollapsibleGroupBox``, see ``set_checkbox``. Clicking it does
        not expand or collapse the contents.
    """

    #: Duration of the chevron's turn in ms.
    ANIMATION_MS = 160
    _PADDING = 8  # horizontal padding in pixels
    _CHEVRON = 5  # half the height of the chevron in pixels

    def __init__(
        self,
        title: str,
        summary: str = "",
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setText(title)
        self.setAccessibleName(title)
        self._summary = summary
        self.checkbox = None
        # fraction of the turn, 0 when collapsed and 1 when expanded
        self._progress = 0.0
        self._animation = QtCore.QVariantAnimation(self)
        self._animation.setDuration(self.ANIMATION_MS)
        self._animation.setEasingCurve(QtCore.QEasingCurve.Type.OutCubic)
        self._animation.valueChanged.connect(self._set_progress)
        font = self.font()
        font.setBold(True)
        self.setFont(font)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        # a click does not leave a focus ring behind, the Tab key does
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.TabFocus)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )

    def progress(self) -> float:
        """How far the chevron has turned: 0 collapsed, 1 expanded."""
        return self._progress

    def set_expanded(self, expanded: bool, animate: bool = True) -> None:
        """Turn the chevron to the expanded or collapsed state.

        Parameters
        ----------
        expanded : bool
            The new state.
        animate : bool, optional
            Turn smoothly if the header is visible, otherwise at once.
            Default True.
        """
        end = 1.0 if expanded else 0.0
        self._animation.stop()
        if animate and self.isVisible():
            self._animation.setStartValue(self._progress)
            self._animation.setEndValue(end)
            self._animation.start()
        else:
            self._set_progress(end)

    def summary(self) -> str:
        """Short description shown on the right while collapsed."""
        return self._summary

    def set_summary(self, summary: str) -> None:
        """Change the description shown on the right while collapsed.

        Parameters
        ----------
        summary : str
            The new description; "" shows none.
        """
        if summary == self._summary:
            return
        self._summary = summary
        self.updateGeometry()
        self.update()

    def set_checkbox(self, checkbox: QtWidgets.QCheckBox) -> None:
        """Show a checkbox between the chevron and the title.

        Parameters
        ----------
        checkbox : QCheckBox
            The checkbox, without text; it is reparented to the header.
        """
        self.checkbox = checkbox
        checkbox.setParent(self)
        checkbox.setAccessibleName(self.text())
        checkbox.show()
        self._place_checkbox()
        self.updateGeometry()
        self.update()

    def _place_checkbox(self) -> None:
        if self.checkbox is None:
            return
        size = self.checkbox.sizeHint()
        self.checkbox.setGeometry(
            1 + 2 * self._PADDING + 2 * self._CHEVRON,
            (self.height() - size.height()) // 2,
            size.width(),
            size.height(),
        )

    def _checkbox_width(self) -> int:
        """Width taken by the checkbox, including the gap to the title."""
        if self.checkbox is None:
            return 0
        return self.checkbox.sizeHint().width() + self._PADDING // 2

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._place_checkbox()

    def _set_progress(self, value: float) -> None:
        self._progress = float(value)
        self.update()

    def _summary_font(self) -> QtGui.QFont:
        font = self.font()
        font.setBold(False)
        return font

    def minimumSizeHint(self) -> QtCore.QSize:
        metrics = self.fontMetrics()
        width = (
            3 * self._PADDING
            + 2 * self._CHEVRON
            + self._checkbox_width()
            + metrics.horizontalAdvance(self.text())
        )
        return QtCore.QSize(width, max(metrics.height() + 12, 28))

    def sizeHint(self) -> QtCore.QSize:
        hint = self.minimumSizeHint()
        if self._summary:
            metrics = QtGui.QFontMetrics(self._summary_font())
            hint.setWidth(
                hint.width()
                + 2 * self._PADDING
                + metrics.horizontalAdvance(self._summary)
            )
        return hint

    def enterEvent(self, event: QtGui.QEnterEvent) -> None:
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        super().leaveEvent(event)
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        palette = self.palette()
        highlight = palette.color(QtGui.QPalette.ColorRole.Highlight)
        text_color = palette.color(QtGui.QPalette.ColorRole.WindowText)
        muted = palette.color(QtGui.QPalette.ColorRole.PlaceholderText)
        progress = self._progress
        rect = QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1)

        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)

        # background: a tint of the accent color on hover and press
        alpha = 0
        if self.isDown():
            alpha = 55
        elif self.underMouse():
            alpha = 28
        if alpha:
            tint = QtGui.QColor(highlight)
            tint.setAlpha(alpha)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(tint)
            painter.drawRoundedRect(rect, 5, 5)
        if self.hasFocus():
            ring = QtGui.QColor(highlight)
            ring.setAlpha(180)
            painter.setPen(QtGui.QPen(ring, 1.5))
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect, 5, 5)

        # divider under the header, fading in as the contents open
        if progress > 0:
            divider = QtGui.QColor(muted)
            divider.setAlphaF(0.35 * progress * divider.alphaF())
            painter.setPen(QtGui.QPen(divider, 1))
            y = rect.bottom() - 0.5
            painter.drawLine(
                QtCore.QPointF(rect.left() + self._PADDING, y),
                QtCore.QPointF(rect.right() - self._PADDING, y),
            )

        # chevron, turning from right to down and taking on the accent
        # color as it does
        c = self._CHEVRON
        center = QtCore.QPointF(
            rect.left() + self._PADDING + c, rect.center().y()
        )
        # (the muted color is often translucent, so alpha is blended too)
        chevron_color = QtGui.QColor.fromRgbF(
            *(
                m + (h - m) * progress
                for m, h in zip(muted.getRgbF(), highlight.getRgbF())
            )
        )
        pen = QtGui.QPen(chevron_color, 1.8)
        pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
        painter.save()
        painter.translate(center)
        painter.rotate(90 * progress)
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawPolyline(
            QtGui.QPolygonF(
                [
                    QtCore.QPointF(-c / 2, -c),
                    QtCore.QPointF(c / 2, 0),
                    QtCore.QPointF(-c / 2, c),
                ]
            )
        )
        painter.restore()

        # title
        text_left = rect.left() + 2 * self._PADDING + 2 * c
        text_left += self._checkbox_width()
        text_rect = QtCore.QRectF(
            text_left, rect.top(), rect.right() - text_left, rect.height()
        )
        painter.setPen(text_color)
        painter.setFont(self.font())
        align = (
            QtCore.Qt.AlignmentFlag.AlignLeft
            | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        painter.drawText(text_rect, align, self.text())

        # summary, fading out as the contents open
        if self._summary and progress < 1:
            title_width = self.fontMetrics().horizontalAdvance(self.text())
            summary_rect = text_rect.adjusted(
                title_width + 2 * self._PADDING, 0, -self._PADDING, 0
            )
            font = self._summary_font()
            summary = QtGui.QFontMetrics(font).elidedText(
                self._summary,
                QtCore.Qt.TextElideMode.ElideRight,
                int(summary_rect.width()),
            )
            color = QtGui.QColor(muted)
            color.setAlphaF(color.alphaF() * (1 - progress))
            painter.setPen(color)
            painter.setFont(font)
            painter.drawText(
                summary_rect,
                QtCore.Qt.AlignmentFlag.AlignRight
                | QtCore.Qt.AlignmentFlag.AlignVCenter,
                summary,
            )
        painter.end()


class CollapsibleGroupBox(QtWidgets.QGroupBox):
    """QGroupBox whose contents are shown or hidden by clicking its
    header, which carries the title, see ``CollapsibleHeader``.

    Lay out the contents on ``content``, e.g.,
    ``QtWidgets.QGridLayout(box.content)``.

    Like a QGroupBox, the box can be checkable (``setCheckable``): a
    checkbox in the header then turns what the section controls on or
    off, and the contents are grayed out while it is unchecked.
    ``isChecked``, ``setChecked`` and ``toggled`` work as for a
    QGroupBox. The box keeps the width of its contents while collapsed,
    so that a dialog does not change its width when a section opens.

    Parameters
    ----------
    title : str
        Title shown in the header.
    expanded : bool, optional
        Whether the contents are shown initially. Default True.
    summary : str, optional
        Short description of the contents, shown in the header while
        collapsed. Default "".
    parent : QWidget or None, optional
        Parent widget. Default None.

    Attributes
    ----------
    content : QWidget
        Holds the contents.
    expandedChanged : pyqtSignal
        Emitted with the new state when the contents are shown or
        hidden.
    toggle_button : CollapsibleHeader
        The header.
    toggled : pyqtSignal
        Emitted with the new state when a checkable box is checked or
        unchecked (replaces QGroupBox's signal of the same name).
    """

    expandedChanged = QtCore.pyqtSignal(bool)
    toggled = QtCore.pyqtSignal(bool)

    def __init__(
        self,
        title: str,
        expanded: bool = True,
        summary: str = "",
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        self.toggle_button = CollapsibleHeader(title, summary)
        self.toggle_button.setToolTip(f"Show or hide the {title} settings.")
        layout.addWidget(self.toggle_button)
        self.content = QtWidgets.QWidget()
        layout.addWidget(self.content)
        self._expanded = True
        self.toggle_button.clicked.connect(
            lambda: self.setExpanded(not self._expanded)
        )
        self.setExpanded(expanded)
        self.toggle_button.set_expanded(expanded, animate=False)

    def title(self) -> str:
        """Title shown in the header."""
        return self.toggle_button.text()

    def setTitle(self, title: str) -> None:
        """Change the title shown in the header."""
        self.toggle_button.setText(title)
        self.toggle_button.setAccessibleName(title)
        self.toggle_button.updateGeometry()

    def summary(self) -> str:
        """Short description shown in the header while collapsed."""
        return self.toggle_button.summary()

    def setSummary(self, summary: str) -> None:
        """Change the description shown in the header while collapsed,
        e.g., to list the settings that are on."""
        self.toggle_button.set_summary(summary)

    def isExpanded(self) -> bool:
        """Whether the contents are shown."""
        return self._expanded

    def setExpanded(self, expanded: bool) -> None:
        """Show or hide the contents."""
        expanded = bool(expanded)
        if expanded == self._expanded:
            return
        self._expanded = expanded
        self.toggle_button.set_expanded(expanded)
        self.content.setVisible(expanded)
        self.expandedChanged.emit(expanded)

    def isCheckable(self) -> bool:
        """Whether the header has a checkbox."""
        return self.toggle_button.checkbox is not None

    def setCheckable(self, checkable: bool) -> None:
        """Add a checkbox to the header, checked at first; a checkable
        box cannot be made uncheckable again.

        Parameters
        ----------
        checkable : bool
            Whether the header has a checkbox.
        """
        if not checkable or self.isCheckable():
            return
        checkbox = QtWidgets.QCheckBox()
        checkbox.setChecked(True)
        checkbox.setToolTip(f"Tick to turn the {self.title()} on.")
        checkbox.toggled.connect(self._on_checkbox_toggled)
        self.toggle_button.set_checkbox(checkbox)

    def isChecked(self) -> bool:
        """Whether the header's checkbox is ticked; False if the box is
        not checkable, as for a QGroupBox."""
        checkbox = self.toggle_button.checkbox
        return checkbox is not None and checkbox.isChecked()

    def setChecked(self, checked: bool) -> None:
        """Tick or untick the header's checkbox; ignored if the box is
        not checkable."""
        checkbox = self.toggle_button.checkbox
        if checkbox is not None:
            checkbox.setChecked(bool(checked))

    def _on_checkbox_toggled(self, checked: bool) -> None:
        self.content.setEnabled(checked)
        self.toggled.emit(checked)

    def _with_content_width(
        self, hint: QtCore.QSize, content_hint: QtCore.QSize
    ) -> QtCore.QSize:
        if not self._expanded:
            # the layout's margins and the frame's
            margins = self.layout().contentsMargins()
            frame = self.contentsMargins()
            hint.setWidth(
                max(
                    hint.width(),
                    content_hint.width()
                    + margins.left()
                    + margins.right()
                    + frame.left()
                    + frame.right(),
                )
            )
        return hint

    def sizeHint(self) -> QtCore.QSize:
        return self._with_content_width(
            super().sizeHint(), self.content.sizeHint()
        )

    def minimumSizeHint(self) -> QtCore.QSize:
        return self._with_content_width(
            super().minimumSizeHint(), self.content.minimumSizeHint()
        )


#: Key of the user settings sections (``Render``, ``Localize``, ...)
#: that records which sections of each dialog are expanded, see
#: ``remember_expanded_sections``.
EXPANDED_SECTIONS_KEY = "Expanded sections"


def remember_expanded_sections(
    dialog: QtWidgets.QWidget,
    module: str,
    name: str,
) -> None:
    """Restore which ``CollapsibleGroupBox`` sections of a dialog are
    expanded from the user settings and save every change there, so
    that users keep the layout they set up across sessions.

    The states are kept under
    ``settings[module]["Expanded sections"][name]``, keyed by the
    section titles. Sections missing there are written with their
    current (default) state, unless the settings file could not be
    read. Call this once all sections are built and before the dialog
    is sized to its contents.

    Parameters
    ----------
    dialog : QWidget
        Dialog whose ``CollapsibleGroupBox`` children are remembered,
        nested ones included.
    module : str
        Section of the settings file, e.g., "Render".
    name : str
        Name of the dialog in the settings file, e.g.,
        "Display Settings".
    """
    settings = io.load_user_settings()
    states = _expanded_section_states(settings, module, name)
    missing = False
    for box in dialog.findChildren(CollapsibleGroupBox):
        title = box.title()
        stored = states.get(title)
        if isinstance(stored, bool):
            box.setExpanded(stored)
        else:
            states[title] = box.isExpanded()
            missing = True
        box.expandedChanged.connect(
            lambda expanded, title=title: _save_expanded_section(
                module, name, title, expanded
            )
        )
    if missing and not io.settings_file_is_broken():
        io.save_user_settings(settings)


def _expanded_section_states(settings: dict, module: str, name: str) -> dict:
    """The expanded states of the sections of one dialog in
    ``settings``, created (empty) where missing or not a mapping."""
    node = settings
    for key in (module, EXPANDED_SECTIONS_KEY, name):
        if not isinstance(node.get(key), dict):
            node[key] = {}
        node = node[key]
    return node


def _save_expanded_section(
    module: str, name: str, title: str, expanded: bool
) -> None:
    """Write whether one section of a dialog is expanded to the user
    settings, see ``remember_expanded_sections``."""
    if io.settings_file_is_broken():
        return
    settings = io.load_user_settings()
    _expanded_section_states(settings, module, name)[title] = expanded
    io.save_user_settings(settings)


def resize_with_sections(
    dialog: QtWidgets.QWidget, scroll_area: QtWidgets.QScrollArea
) -> None:
    """Grow or shrink a dialog whose contents scroll when one of its
    ``CollapsibleGroupBox`` sections is expanded or collapsed.

    The dialog changes its height by that of the section's contents,
    so that it keeps any room the user gave it: an expanded section
    is shown in full up to the height of the screen, and a collapsed
    one leaves no empty space behind. A dialog the user made too short
    for its contents keeps its height when a section collapses, unless
    the remaining contents fit into less.

    Parameters
    ----------
    dialog : QWidget
        Dialog to resize.
    scroll_area : QScrollArea
        Holds the dialog's contents, including the sections.
    """

    def on_expanded_changed(box: CollapsibleGroupBox, expanded: bool):
        if not dialog.isVisible():
            return
        # the layouts settle in the event loop (until then, the height
        # of contents just shown can be out of date); resize afterwards
        QtCore.QTimer.singleShot(
            0, lambda: _resize_by(dialog, scroll_area, box, expanded)
        )

    for box in dialog.findChildren(CollapsibleGroupBox):
        box.expandedChanged.connect(
            lambda expanded, box=box: on_expanded_changed(box, expanded)
        )


def resize_with_contents(
    dialog: QtWidgets.QWidget,
    scroll_area: QtWidgets.QScrollArea,
    change: Callable[[], None],
) -> None:
    """Run ``change``, which shows or hides widgets of a dialog whose
    contents scroll, and grow or shrink the dialog by the change in the
    height of its contents, as ``resize_with_sections`` does for a
    section: added contents are shown in full up to the height of the
    screen, and removed ones leave no empty space behind.

    Parameters
    ----------
    dialog : QWidget
        Dialog to resize.
    scroll_area : QScrollArea
        Holds the dialog's contents.
    change : callable
        Called without arguments; shows or hides the widgets.
    """
    before = scroll_area.widget().sizeHint().height()
    change()
    if not dialog.isVisible():
        return

    def resize():
        if sip.isdeleted(dialog) or sip.isdeleted(scroll_area):
            return
        # nested layouts settle one level per layout request, and the
        # height of the contents is out of date until they all have
        after = None
        for _ in range(20):
            QtCore.QCoreApplication.sendPostedEvents(
                None, QtCore.QEvent.Type.LayoutRequest
            )
            height = scroll_area.widget().sizeHint().height()
            if height == after:
                break
            after = height
        delta = after - before
        if delta:
            _resize_by_delta(dialog, scroll_area, abs(delta), delta > 0)

    # the layouts settle in the event loop, see resize_with_sections
    QtCore.QTimer.singleShot(0, resize)


def _resize_by(
    dialog: QtWidgets.QWidget,
    scroll_area: QtWidgets.QScrollArea,
    box: CollapsibleGroupBox,
    expanded: bool,
) -> None:
    """Resize ``dialog`` after ``box`` was expanded or collapsed, see
    ``resize_with_sections``."""
    if sip.isdeleted(dialog) or not dialog.isVisible():
        return
    delta = box.content.sizeHint().height() + box.layout().spacing()
    _resize_by_delta(dialog, scroll_area, delta, expanded)


def _resize_by_delta(
    dialog: QtWidgets.QWidget,
    scroll_area: QtWidgets.QScrollArea,
    delta: int,
    grown: bool,
) -> None:
    """Resize ``dialog`` after its contents grew (``grown``) or shrank
    by ``delta`` pixels, see ``resize_with_sections``."""
    if sip.isdeleted(dialog) or not dialog.isVisible():
        return
    height = dialog.height()
    if grown:
        screen = dialog.screen()
        cap = 1000 if screen is None else screen.size().height() - 200
        target = min(height + delta, max(cap, height))
    else:
        # height at which the remaining contents fit without scrolling
        frame = height - scroll_area.viewport().height()
        needed = scroll_area.widget().sizeHint().height() + frame
        target = max(height - delta, min(height, needed))
    if target != height:
        dialog.resize(dialog.width(), max(target, 1))


class ScrollableGroupBox(QtWidgets.QGroupBox):
    """QGroupBox with QScrollArea as the top widget that enables
    scrolling."""

    def __init__(self, title, parent=None, layout="grid"):
        super().__init__(title, parent=parent)

        # Create a layout for the content of the group box
        if layout == "grid":
            self.content_layout = QtWidgets.QGridLayout(self)
        elif layout == "form":
            self.content_layout = QtWidgets.QFormLayout(self)
        self.content_layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        self.content_layout.setSpacing(10)
        self.content_layout.setContentsMargins(10, 10, 10, 10)

        # Create a scroll area and set its content to the content layout
        self.scroll_area = QtWidgets.QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setWidget(QtWidgets.QWidget(self))
        self.scroll_area.widget().setLayout(self.content_layout)

        # Set the layout of the group box to the scroll area
        self.setLayout(QtWidgets.QGridLayout(self))
        self.layout().addWidget(self.scroll_area, 0, 0, 1, 2)

    def add_widget(self, widget, row, column, height=1, width=1):
        """Add a widget to the grid layout inside the scroll area.

        Parameters
        ----------
        widget : QtWidgets.QWidget
            The widget to add.
        row, column : int
            Where to place it in the grid.
        height, width : int, optional
            How many rows and columns it spans. Default 1.
        """
        self.content_layout.addWidget(widget, row, column, height, width)

    def remove_widget(self, widget):
        """Remove a widget from the grid layout inside the scroll area.

        Parameters
        ----------
        widget : QtWidgets.QWidget
            The widget to remove.
        """
        self.content_layout.removeWidget(widget)

    def remove_all_widgets(self, keep_labels=False):
        """Remove all widgets from the grid layout.

        Parameters
        ----------
        keep_labels : bool, optional
            If True, the QLabels are kept. Default False.
        """
        for i in reversed(range(self.content_layout.count())):
            widget = self.content_layout.itemAt(i).widget()
            if keep_labels and isinstance(widget, QtWidgets.QLabel):
                continue
            widget.setParent(None)
            widget.deleteLater()


class LogDoubleSpinBox(QtWidgets.QDoubleSpinBox):
    """QDoubleSpinBox with logarithmic step size."""

    def __init__(
        self, parent: QtWidgets.QWidget | None = None, factor: float = 1.2
    ) -> None:
        super().__init__(parent)
        self._factor = factor  # multiply/divide by this on each step

    def stepBy(self, steps: int) -> None:
        """Step the value multiplicatively, so the arrows move it by a factor
        rather than by a fixed amount.

        Parameters
        ----------
        steps : int
            Number of steps; negative steps divide instead of multiply.
        """
        if steps > 0:
            if self.value() <= 10 ** (-self.decimals()):
                self.setValue(2 * 10 ** (-self.decimals()))
            else:
                self.setValue(self.value() * (self._factor**steps))
        elif steps < 0:
            self.setValue(self.value() / (self._factor ** abs(steps)))


class TailElidedComboBox(QtWidgets.QComboBox):
    """Combo box that shows only the end of a long current item, so that
    long file names and paths do not widen their window. The popup list
    shows the items in full.

    The closed box shows as much of the end of the current item as fits
    its width, which may be larger than its preferred width when a
    layout stretches it.

    Parameters
    ----------
    max_chars : int, optional
        Preferred width of the box, in average characters, for items
        longer than that; shorter items set the width themselves.
        Default is 60.
    parent : QWidget, optional
        Parent widget.
    """

    # the box can shrink to this many average characters in a layout
    MIN_CHARS = 8

    def __init__(
        self,
        max_chars: int = 60,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.max_chars = max_chars
        # the widths are set by sizeHint; this keeps Qt from measuring
        # the items for its own hint
        policy = QtWidgets.QComboBox.SizeAdjustPolicy
        self.setSizeAdjustPolicy(policy.AdjustToMinimumContentsLengthWithIcon)

    def _style_option(self) -> QtWidgets.QStyleOptionComboBox:
        option = QtWidgets.QStyleOptionComboBox()
        self.initStyleOption(option)
        return option

    def _text_width(self) -> int:
        """Width available for the text in the closed box."""
        rect = self.style().subControlRect(
            QtWidgets.QStyle.ComplexControl.CC_ComboBox,
            self._style_option(),
            QtWidgets.QStyle.SubControl.SC_ComboBoxEditField,
            self,
        )
        return rect.width()

    def displayed_text(self) -> str:
        """Text shown in the closed box: the current item, or as much of
        its end as fits the box after an ellipsis."""
        return self.fontMetrics().elidedText(
            self.currentText(),
            QtCore.Qt.TextElideMode.ElideLeft,
            self._text_width(),
        )

    def _hint_for_text_width(self, width: int) -> QtCore.QSize:
        """Size of the box with ``width`` pixels for the text."""
        height = super().sizeHint().height()
        return self.style().sizeFromContents(
            QtWidgets.QStyle.ContentsType.CT_ComboBox,
            self._style_option(),
            QtCore.QSize(width, height),
            self,
        )

    def sizeHint(self) -> QtCore.QSize:
        """Size for the widest item, at most ``max_chars`` average
        characters wide."""
        metrics = self.fontMetrics()
        widest = max(
            (
                metrics.horizontalAdvance(self.itemText(i))
                for i in range(self.count())
            ),
            default=0,
        )
        limit = self.max_chars * metrics.averageCharWidth()
        return self._hint_for_text_width(min(widest, limit))

    def minimumSizeHint(self) -> QtCore.QSize:
        """A layout may shrink the box to ``MIN_CHARS`` characters."""
        metrics = self.fontMetrics()
        hint = self._hint_for_text_width(
            self.MIN_CHARS * metrics.averageCharWidth()
        )
        return hint.boundedTo(self.sizeHint())

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Paint the box with the end of the current item."""
        painter = QtWidgets.QStylePainter(self)
        option = self._style_option()
        option.currentText = self.displayed_text()
        painter.drawComplexControl(
            QtWidgets.QStyle.ComplexControl.CC_ComboBox, option
        )
        painter.drawControl(
            QtWidgets.QStyle.ControlElement.CE_ComboBoxLabel, option
        )

    def showPopup(self) -> None:
        """Open the popup list wide enough for the full items."""
        view = self.view()
        metrics = view.fontMetrics()
        widest = max(
            (
                metrics.horizontalAdvance(self.itemText(i))
                for i in range(self.count())
            ),
            default=0,
        )
        view.setMinimumWidth(widest + 4 * metrics.averageCharWidth())
        super().showPopup()


class ElidedCheckBox(QtWidgets.QCheckBox):
    """Check box whose label is elided in the middle when the box is
    narrower than its text, so that long file names do not widen their
    window. ``text`` still returns the full label.

    While the label is elided, the tooltip starts with the full label.

    Parameters
    ----------
    text : str
        Label of the check box.
    parent : QWidget, optional
        Parent widget.
    """

    # the box can shrink to this many average characters in a layout
    MIN_CHARS = 10

    def __init__(
        self, text: str = "", parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(text, parent)
        # a check box does not shrink below its text by default
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            self.sizePolicy().verticalPolicy(),
        )

    def _style_option(self) -> QtWidgets.QStyleOptionButton:
        option = QtWidgets.QStyleOptionButton()
        self.initStyleOption(option)
        return option

    def _text_width(self) -> int:
        """Width available for the label."""
        option = self._style_option()
        option.rect = self.rect()
        rect = self.style().subElementRect(
            QtWidgets.QStyle.SubElement.SE_CheckBoxContents, option, self
        )
        return rect.width()

    def displayed_text(self) -> str:
        """Label as painted: the full text, or its start and end around
        an ellipsis if it does not fit."""
        return self.fontMetrics().elidedText(
            self.text(),
            QtCore.Qt.TextElideMode.ElideMiddle,
            self._text_width(),
        )

    def is_elided(self) -> bool:
        """Whether the label is shown shortened."""
        return self.displayed_text() != self.text()

    def minimumSizeHint(self) -> QtCore.QSize:
        """A layout may shrink the box to ``MIN_CHARS`` characters."""
        hint = self.sizeHint()
        metrics = self.fontMetrics()
        excess = metrics.horizontalAdvance(self.text()) - (
            self.MIN_CHARS * metrics.averageCharWidth()
        )
        if excess > 0:
            hint.setWidth(hint.width() - excess)
        return hint

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Paint the box with the (possibly elided) label."""
        painter = QtWidgets.QStylePainter(self)
        option = self._style_option()
        option.text = self.displayed_text()
        painter.drawControl(
            QtWidgets.QStyle.ControlElement.CE_CheckBox, option
        )

    def event(self, event: QtCore.QEvent) -> bool:
        """Show the full label in the tooltip while it is elided."""
        if event.type() == QtCore.QEvent.Type.ToolTip and self.is_elided():
            tooltip = self.text()
            if self.toolTip():
                tooltip += "\n\n" + self.toolTip()
            QtWidgets.QToolTip.showText(event.globalPos(), tooltip, self)
            return True
        return super().event(event)


class PathItemDialog(Dialog):
    """Input dialog choosing one of several items, typically file paths,
    in a ``TailElidedComboBox``. See ``get_path_item``."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None,
        title: str,
        label: str,
        items: list[str],
        current: int = 0,
        max_chars: int = 60,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel(label))
        self.combo = TailElidedComboBox(max_chars)
        self.combo.addItems(items)
        self.combo.setCurrentIndex(current)
        layout.addWidget(self.combo)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


def get_path_item(
    parent: QtWidgets.QWidget | None,
    title: str,
    label: str,
    items: list[str],
    current: int = 0,
    max_chars: int = 60,
) -> tuple[str, bool]:
    """Ask for one of ``items`` like ``QInputDialog.getItem``, showing
    only the end of a long chosen item, so that long file paths do not
    widen the dialog. The popup list shows the items in full.

    Parameters
    ----------
    parent : QWidget or None
        Parent widget of the dialog.
    title : str
        Window title.
    label : str
        Text shown above the items.
    items : list of str
        Items to choose from.
    current : int, optional
        Index of the item chosen initially. Default is 0.
    max_chars : int, optional
        Width of the box, in average characters, for items longer than
        that. Default is 60.

    Returns
    -------
    item : str
        The chosen item, empty if canceled.
    ok : bool
        False if the dialog was canceled.
    """
    dialog = PathItemDialog(parent, title, label, items, current, max_chars)
    ok = dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted
    item = dialog.combo.currentText() if ok else ""
    dialog.deleteLater()
    return item, ok


class WrappingLabel(QtWidgets.QLabel):
    """Word-wrapped QLabel for file names, which tend to be long and to
    use ``_``, ``-`` and ``.`` instead of spaces.

    The text may break after these characters, too, and a stretch
    without any of them that is wider than the label is split where it
    reaches the edge. A layout inside a scroll area or a fixed-size
    window does not always give a wrapped label the height its lines
    need, so the label sets its minimum height for its current width
    itself.

    Parameters
    ----------
    text : str, optional
        Text to be displayed. Default is an empty string.
    parent : QWidget, optional
        Parent widget. Default is None.
    max_chars : int, optional
        Wrap after about this many characters (of the font's average
        width), even if the layout leaves more room. As lines break
        at spaces and after ``_``, ``-`` and ``.`` where possible, they
        may be shorter. Default is None, i.e., the label's width is set by the
        layout alone.
    """

    def __init__(
        self,
        text: str = "",
        parent: QtWidgets.QWidget | None = None,
        max_chars: int | None = None,
    ) -> None:
        super().__init__(parent)
        self.max_chars = max_chars
        self.setWordWrap(True)
        self._fit_max_width()
        self.setText(text)

    def setText(self, text: str) -> None:
        """Set the text, allowing breaks after ``_``, ``-`` and ``.``
        and inside stretches wider than the label (a zero-width space
        is inserted, which is not displayed).

        Parameters
        ----------
        text : str
            Text to be displayed.
        """
        self._text = text
        self._update_display_text()

    def text(self) -> str:
        """The text as set, without the inserted zero-width spaces."""
        return self._text

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Rewrap the text and refit the height at the new width."""
        super().resizeEvent(event)
        self._update_display_text()

    def _update_display_text(self) -> None:
        """Insert a zero-width space after each ``_``, ``-``, ``.`` and
        whitespace, and inside each stretch between them that does not
        fit into the label's width, which QLabel's word wrap would
        otherwise clip."""
        width = self.contentsRect().width()
        metrics = self.fontMetrics()
        pieces = []
        for piece in re.split(r"(?<=[_\-.\s])", self._text):
            while width > 0 and metrics.horizontalAdvance(piece) > width:
                # longest head that fits, at least one character
                n = 1
                while (
                    n < len(piece)
                    and metrics.horizontalAdvance(piece[: n + 1]) <= width
                ):
                    n += 1
                pieces.append(piece[:n])
                piece = piece[n:]
            pieces.append(piece)
        text = "\u200b".join(p for p in pieces if p)
        if text != super().text():
            super().setText(text)
        self._fit_height()

    def sizeHint(self) -> QtCore.QSize:
        """Ask for the width of the unwrapped text, up to ``max_chars``
        characters, rather than QLabel's narrow default for wrapped
        text, so that a label aligned within its layout cell is not
        wrapped more than needed."""
        hint = super().sizeHint()
        if self.max_chars is None:
            return hint
        margins = self.contentsMargins()
        text_width = max(
            (
                self.fontMetrics().horizontalAdvance(line)
                for line in self._text.splitlines()
            ),
            default=0,
        )
        width = min(
            text_width + margins.left() + margins.right(),
            self.maximumWidth(),
        )
        return QtCore.QSize(width, self.heightForWidth(width))

    def minimumSizeHint(self) -> QtCore.QSize:
        """Allow shrinking to about ten characters: QLabel's minimum is
        its longest unbreakable stretch, which would keep the label at
        the width the stretches were split for (see
        ``_update_display_text``)."""
        margins = self.contentsMargins()
        width = min(
            10 * self.fontMetrics().averageCharWidth()
            + margins.left()
            + margins.right(),
            self.maximumWidth(),
        )
        return QtCore.QSize(width, super().minimumSizeHint().height())

    def changeEvent(self, event: QtCore.QEvent) -> None:
        """Refit the maximum width when the font changes, e.g., with
        the theme."""
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.Type.FontChange:
            self._fit_max_width()

    def _fit_max_width(self) -> None:
        """Cap the width at ``max_chars`` characters, if set."""
        if self.max_chars is not None:
            char_width = self.fontMetrics().averageCharWidth()
            margins = self.contentsMargins()
            self.setMaximumWidth(
                self.max_chars * char_width + margins.left() + margins.right()
            )

    def _fit_height(self) -> None:
        """Set the minimum height to that of the wrapped lines."""
        height = self.heightForWidth(self.width())
        if height > 0 and height != self.minimumHeight():
            self.setMinimumHeight(height)


class RangeSlider(QtWidgets.QWidget):
    """Horizontal slider with two handles, spanning a value range.

    Qt has no two-handle slider, so this is a minimal one: a groove with
    a low and a high handle, painted to match the stylesheet of the plain
    ``QSlider``s used elsewhere in Picasso. Values are floats, so that the
    slider is not limited to the integer positions of ``QSlider``.

    ``valuesChanged`` is emitted whenever the pair changes, both on user
    interaction and on a programmatic ``setValues`` / ``setRange`` (like
    ``QSlider.setValue``); block the signals to update silently.

    The track is linear by default; ``setLogScale`` switches it to a
    logarithmic one, which is what strongly skewed quantities (rendered
    localization densities, for instance) need to be adjustable at all.

    With ``setSpanDragEnabled``, the selected span between the handles
    can be grabbed and dragged as a whole, keeping its width.
    """

    valuesChanged = QtCore.pyqtSignal(float, float)

    HANDLE_WIDTH = 10
    HANDLE_HEIGHT = 12
    GROOVE_HEIGHT = 4

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._minimum = 0.0
        self._maximum = 1.0
        self._low = 0.0
        self._high = 1.0
        # Smallest allowed distance between the handles. 0 lets them meet;
        # consumers that quantize the values (e.g. to integers) set it to
        # the quantum so that low and high cannot collapse onto each other.
        self._min_gap = 0.0
        # Number of decades the track spans when logarithmic; 0 is linear.
        # See ``setLogScale``.
        self._log_decades = 0.0
        self._pressed_handle = None  # None, "low", "high" or "span"
        self._last_handle = "low"  # the one the arrow keys move
        self._span_drag = False  # see ``setSpanDragEnabled``
        # where a span drag started: the press x and the values then
        self._span_origin = (0.0, 0.0, 0.0)
        self._value_labels = ("Min", "Max")
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self._update_tooltip()

    # -- API ---------------------------------------------------------

    def setRange(self, minimum: float, maximum: float) -> None:
        """Set the ends of the track, re-clamping the current values.

        Parameters
        ----------
        minimum, maximum : float
            The new ends; ``maximum`` is raised to ``minimum`` if it is below
            it.
        """
        minimum = float(minimum)
        maximum = max(float(maximum), minimum)
        self._minimum = minimum
        self._maximum = maximum
        self.setValues(self._low, self._high)
        self.update()

    def range(self) -> tuple[float, float]:
        """The ends of the track, as ``(minimum, maximum)``."""
        return self._minimum, self._maximum

    def minimum(self) -> float:
        """The lower end of the track."""
        return self._minimum

    def maximum(self) -> float:
        """The upper end of the track."""
        return self._maximum

    def setValues(
        self, low: float, high: float, moved: str | None = None
    ) -> bool:
        """Set both handles, clamped into the track and kept ``_min_gap``
        apart.

        Parameters
        ----------
        low, high : float
            The requested handle positions.
        moved : str, optional
            Names the handle the user is dragging (``"low"`` or ``"high"``),
            which is the one that gives way when the two would cross. Default
            None.

        Returns
        -------
        changed : bool
            Whether anything changed; ``valuesChanged`` is emitted if so.
        """
        low = min(max(float(low), self._minimum), self._maximum)
        high = min(max(float(high), self._minimum), self._maximum)
        gap = min(self._min_gap, self._maximum - self._minimum)
        if high - low < gap:
            if moved == "low":
                low = high - gap
                if low < self._minimum:
                    low = self._minimum
                    high = low + gap
            else:
                high = low + gap
                if high > self._maximum:
                    high = self._maximum
                    low = high - gap
        if low == self._low and high == self._high:
            return False
        self._low = low
        self._high = high
        self._update_tooltip()
        self.update()
        self.valuesChanged.emit(low, high)
        return True

    def values(self) -> tuple[float, float]:
        """The handle positions, as ``(low, high)``."""
        return self._low, self._high

    def setMinimumGap(self, gap: float) -> None:
        """Set how far apart the two handles must stay.

        Parameters
        ----------
        gap : float
            Minimum distance, in track units; negative values are clipped to
            0.
        """
        self._min_gap = max(0.0, float(gap))
        self.setValues(self._low, self._high)

    def setValueLabels(self, low_label: str, high_label: str) -> None:
        """Name the two handles, for the tooltip.

        Parameters
        ----------
        low_label, high_label : str
            Names of the lower and upper handle.
        """
        self._value_labels = (low_label, high_label)
        self._update_tooltip()

    def setLogScale(self, log: bool, decades: float = 3.0) -> None:
        """Make the track logarithmic (or linear again).

        The mapping is a symmetric-log one, ``log10(1 + f / c)`` of the
        linear fraction ``f`` with ``c = 10 ** -decades``, normalized to
        span the widget. It is scale-free (it only depends on where a
        value sits within the track) and, unlike a plain logarithm, it is
        defined at the lower end of the track, so a track starting at
        zero works.

        Parameters
        ----------
        log : bool
            True for a logarithmic track, False for a linear one.
        decades : float, optional
            Number of decades below the top of the track that stay
            resolvable; everything below is squeezed into the first
            pixels. Default is 3.
        """
        self._log_decades = max(0.0, float(decades)) if log else 0.0
        self.update()

    def logScale(self) -> bool:
        """Whether the track is logarithmic."""
        return bool(self._log_decades)

    def setSpanDragEnabled(self, enabled: bool) -> None:
        """Let the span between the handles be dragged as a whole.

        When enabled, a press on the selected span (between the handles,
        not on one) grabs both handles, which then move together, keeping
        their distance; the arrow keys move the span, too, once it was
        grabbed. Otherwise, such a press moves the nearer handle there.

        Parameters
        ----------
        enabled : bool
            True to allow dragging the span.
        """
        self._span_drag = bool(enabled)
        if not self._span_drag and self._last_handle == "span":
            self._last_handle = "low"

    def isSliderDown(self) -> bool:
        """Whether a handle (or the span) is being dragged with the
        mouse."""
        return self._pressed_handle is not None

    # -- Painting ----------------------------------------------------

    def sizeHint(self) -> QtCore.QSize:
        """The size the slider would like to have."""
        return QtCore.QSize(150, self.HANDLE_HEIGHT + 3)

    def minimumSizeHint(self) -> QtCore.QSize:
        """The smallest size at which both handles still fit."""
        return QtCore.QSize(4 * self.HANDLE_WIDTH, self.HANDLE_HEIGHT + 3)

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        """Draw the groove, the selected span and the two handles.

        Parameters
        ----------
        _event : QtGui.QPaintEvent
            The Qt paint event; unused.
        """
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        # from the palette, so that the slider follows the theme
        palette = self.palette()
        if self.isEnabled():
            groove_color = palette.color(QtGui.QPalette.ColorRole.Mid)
            handle_color = palette.color(QtGui.QPalette.ColorRole.Highlight)
        else:
            groove_color = palette.color(
                QtGui.QPalette.ColorGroup.Disabled,
                QtGui.QPalette.ColorRole.Midlight,
            )
            handle_color = palette.color(
                QtGui.QPalette.ColorGroup.Disabled,
                QtGui.QPalette.ColorRole.Mid,
            )
        mid_y = self.height() / 2
        radius = self.GROOVE_HEIGHT / 2
        groove = QtCore.QRectF(
            0.0,
            mid_y - radius,
            float(self.width()),
            float(self.GROOVE_HEIGHT),
        )
        painter.setBrush(groove_color)
        painter.drawRoundedRect(groove, radius, radius)
        # the selected span, so that the covered part of the range reads
        # at a glance
        x_low = self._value_to_x(self._low)
        x_high = self._value_to_x(self._high)
        painter.setBrush(handle_color)
        painter.drawRoundedRect(
            QtCore.QRectF(
                x_low,
                mid_y - radius,
                max(0.0, x_high - x_low),
                groove.height(),
            ),
            radius,
            radius,
        )
        for x in (x_low, x_high):
            painter.drawRoundedRect(
                QtCore.QRectF(
                    x - self.HANDLE_WIDTH / 2,
                    mid_y - self.HANDLE_HEIGHT / 2,
                    float(self.HANDLE_WIDTH),
                    float(self.HANDLE_HEIGHT),
                ),
                3.0,
                3.0,
            )
        painter.end()

    # -- Interaction -------------------------------------------------

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Grab the handle nearest the click and move it there, or grab
        the span (see ``setSpanDragEnabled``).

        Parameters
        ----------
        event : QtGui.QMouseEvent
            The Qt mouse event; anything but a left click is passed on.
        """
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        x = event.position().x()
        self._pressed_handle = self._handle_at(x)
        self._last_handle = self._pressed_handle
        if self._pressed_handle == "span":
            self._span_origin = (x, self._low, self._high)
        else:
            self._move_handle(self._pressed_handle, x)
        event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """Drag the grabbed handle (or span).

        Parameters
        ----------
        event : QtGui.QMouseEvent
            The Qt mouse event; passed on when no handle is grabbed.
        """
        if self._pressed_handle is None:
            super().mouseMoveEvent(event)
            return
        self._move_handle(self._pressed_handle, event.position().x())
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """Release the grabbed handle.

        Parameters
        ----------
        event : QtGui.QMouseEvent
            The Qt mouse event; passed on when no handle is grabbed.
        """
        if self._pressed_handle is None:
            super().mouseReleaseEvent(event)
            return
        self._pressed_handle = None
        event.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """Move the last-touched handle (or span) with the arrow keys.

        Parameters
        ----------
        event : QtGui.QKeyEvent
            The Qt key event; anything but the arrow keys is passed on.
        """
        key = event.key()
        if key in (
            QtCore.Qt.Key.Key_Left,
            QtCore.Qt.Key.Key_Right,
            QtCore.Qt.Key.Key_Down,
            QtCore.Qt.Key.Key_Up,
        ):
            direction = (
                -1
                if key in (QtCore.Qt.Key.Key_Left, QtCore.Qt.Key.Key_Down)
                else 1
            )
            if self._last_handle == "span":
                low, high = self._low, self._high
                self._shift_span(
                    low, high, self._stepped(low, direction) - low
                )
            elif self._last_handle == "high":
                self.setValues(
                    self._low,
                    self._stepped(self._high, direction),
                    moved="high",
                )
            else:
                self.setValues(
                    self._stepped(self._low, direction),
                    self._high,
                    moved="low",
                )
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Ignore the wheel, so that scrolling passes through to the parent.

        The slider sits under a scrollable movie view; scrolling over it
        should not silently change the contrast.

        Parameters
        ----------
        event : QtGui.QWheelEvent
            The Qt wheel event.
        """
        event.ignore()

    # -- Helpers -----------------------------------------------------

    def _step(self) -> float:
        span = self._maximum - self._minimum
        return max(self._min_gap, span / 100.0) if span else 0.0

    def _stepped(self, value: float, direction: int) -> float:
        """The value one arrow-key step away from ``value``.

        On a logarithmic track the step is a constant fraction of the
        widget's width, so that the handle moves by the same distance
        everywhere; on a linear one it is a constant value.

        Parameters
        ----------
        value : float
            The handle's current value.
        direction : int
            +1 to step up, -1 to step down.

        Returns
        -------
        float
            The stepped value.
        """
        if self._log_decades:
            fraction = self._value_to_fraction(value) + direction / 100.0
            return self._fraction_to_value(fraction)
        return value + direction * self._step()

    def _value_to_fraction(self, value: float) -> float:
        """Where ``value`` sits along the track, as a fraction in [0, 1],
        after the log mapping (if any)."""
        span = self._maximum - self._minimum
        fraction = (value - self._minimum) / span if span else 0.0
        fraction = min(max(fraction, 0.0), 1.0)
        if self._log_decades:
            c = 10.0**-self._log_decades
            fraction = math.log10(1.0 + fraction / c) / math.log10(1.0 + 1 / c)
        return fraction

    def _fraction_to_value(self, fraction: float) -> float:
        """Inverse of ``_value_to_fraction``."""
        fraction = min(max(fraction, 0.0), 1.0)
        if self._log_decades:
            c = 10.0**-self._log_decades
            fraction = c * ((1.0 + 1 / c) ** fraction - 1.0)
        return self._minimum + fraction * (self._maximum - self._minimum)

    def _usable_width(self) -> float:
        return max(1.0, self.width() - self.HANDLE_WIDTH)

    def _value_to_x(self, value: float) -> float:
        """Pixel position of a handle's center, inset by half a handle so
        that the handles stay inside the widget at both ends."""
        fraction = self._value_to_fraction(value)
        return self.HANDLE_WIDTH / 2 + fraction * self._usable_width()

    def _x_to_value(self, x: float) -> float:
        fraction = (x - self.HANDLE_WIDTH / 2) / self._usable_width()
        return self._fraction_to_value(fraction)

    def _handle_at(self, x: float) -> str:
        """The handle a click at ``x`` grabs: the one under the cursor, or
        else the one nearer to it (so clicking the bare groove moves the
        closer handle there). With span dragging enabled, a click on the
        span between the handles grabs the span ("span")."""
        x_low = self._value_to_x(self._low)
        x_high = self._value_to_x(self._high)
        if x < x_low:
            return "low"
        if x > x_high:
            return "high"
        half = self.HANDLE_WIDTH / 2
        if self._span_drag and x_low + half < x < x_high - half:
            return "span"
        return "low" if (x - x_low) <= (x_high - x) else "high"

    def _shift_span(self, low: float, high: float, delta: float) -> None:
        """Set the handles to ``low + delta`` and ``high + delta``, with
        ``delta`` clamped so that the span stays in the track and keeps
        its width."""
        delta = min(max(delta, self._minimum - low), self._maximum - high)
        self.setValues(low + delta, high + delta)

    def _move_handle(self, handle: str, x: float) -> None:
        if handle == "span":
            x0, low, high = self._span_origin
            delta = self._x_to_value(x) - self._x_to_value(x0)
            self._shift_span(low, high, delta)
            return
        value = self._x_to_value(x)
        if handle == "low":
            self.setValues(value, self._high, moved="low")
        else:
            self.setValues(self._low, value, moved="high")

    def _update_tooltip(self) -> None:
        low_label, high_label = self._value_labels
        low = self._format_value(self._low)
        high = self._format_value(self._high)
        self.setToolTip(f"{low_label}: {low}, {high_label}: {high}")

    def _format_value(self, value: float) -> str:
        """Format a handle value for the tooltip, keeping the decimals
        that a small track (e.g. localization densities below one) needs
        and dropping them for a large one (e.g. camera counts)."""
        span = self._maximum - self._minimum
        if span >= 100:
            return f"{value:,.0f}"
        if span >= 10:
            return f"{value:,.1f}"
        return f"{value:,.4g}"


class SpinBoxRangeSlider(RangeSlider):
    """Two-handle slider bound to a pair of spin boxes.

    The spin boxes stay the single source of truth: the slider writes
    into them (so their usual signals fire) and is moved back onto their
    values by ``sync``. The track runs from zero to ``upper()``, raised
    to the spin box values if needed so that a set value is never cut
    off.

    Attributes
    ----------
    minimum_box, maximum_box : QDoubleSpinBox
        The spin boxes holding the low and the high value.
    """

    # ids of the spin boxes a slider is writing into, so that the other
    # sliders bound to them can tell a drag from a typed value
    _driven_boxes: set[int] = set()

    def __init__(
        self,
        minimum_box: QtWidgets.QDoubleSpinBox,
        maximum_box: QtWidgets.QDoubleSpinBox,
        upper: Callable[[], float] | None = None,
        log_scale: bool = False,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """Bind the slider to the minimum and maximum spin boxes.

        Parameters
        ----------
        minimum_box, maximum_box : QDoubleSpinBox
            The spin boxes the slider is bound to.
        upper : callable, optional
            Returns the top of the track (before it is raised to the
            spin box values). Called on every ``sync``. Default is None,
            which sizes the track from the spin box values alone.
        log_scale : bool, optional
            If True, the track is logarithmic, see ``setLogScale``.
            Default is False.
        parent : QWidget, optional
            The parent widget. Default is None.
        """
        super().__init__(parent)
        self.minimum_box = minimum_box
        self.maximum_box = maximum_box
        self._upper = upper
        # guards the two-way binding: while the slider writes into the
        # spin boxes, their signals must not move the slider back
        self._updating = False
        self.setLogScale(log_scale)
        # the spin boxes quantize the values, so the handles must not be
        # able to collapse onto each other
        self.setMinimumGap(10 ** -maximum_box.decimals())
        self.setMaximumHeight(15)
        self.valuesChanged.connect(self._on_values_changed)
        minimum_box.valueChanged.connect(self.sync)
        maximum_box.valueChanged.connect(self.sync)
        self.sync()

    def sync(self, *args) -> None:
        """Re-derive the track and move the handles onto the spin box
        values, without emitting ``valuesChanged``.

        Parameters
        ----------
        *args
            Ignored; lets the method be connected to value signals.
        """
        if self._updating:  # the slider itself is driving the change
            return
        low = self.minimum_box.value()
        high = self.maximum_box.value()
        # never cut off a value the user (or autoscaling) has set
        upper = self._upper() if self._upper is not None else 0.0
        upper = max(upper, low, high)
        if upper <= 0:
            upper = 1.0
        self.blockSignals(True)
        try:
            self.setRange(0.0, upper)
            self.setValues(low, high)
        finally:
            self.blockSignals(False)
        self.update()

    def _on_values_changed(self, low: float, high: float) -> None:
        """Write a dragged handle into its spin box.

        Parameters
        ----------
        low, high : float
            The new handle positions.
        """
        self._updating = True
        boxes = {id(self.minimum_box), id(self.maximum_box)}
        SpinBoxRangeSlider._driven_boxes |= boxes
        try:
            # only the handle that actually moved, so that a drag
            # triggers a single update
            if low != self.minimum_box.value():
                self.minimum_box.setValue(low)
            if high != self.maximum_box.value():
                self.maximum_box.setValue(high)
        finally:
            self._updating = False
            SpinBoxRangeSlider._driven_boxes -= boxes

    def _driven_by_slider(self) -> bool:
        """Whether a slider (this one or another bound to the same spin
        boxes) is writing into the spin boxes right now."""
        return id(self.maximum_box) in SpinBoxRangeSlider._driven_boxes


class DensityContrastSlider(SpinBoxRangeSlider):
    """Log-scale two-handle slider bound to a pair of density spin boxes.

    Used by the Display Settings dialogs of Picasso: Render and of the
    rotation window to drag the minimum and maximum rendered density
    instead of typing them. The spin boxes stay the single source of
    truth: the slider writes into them (so their usual re-render is
    triggered) and is moved back onto their values by ``sync``.

    The track runs from zero to the brightest pixel of the currently
    rendered image, and is logarithmic, because rendered densities are
    strongly skewed - on a linear track the useful part of the range
    would sit within a couple of pixels of the left end.

    The track is raised to a higher value typed into the spin boxes and
    keeps its length while a slider is dragged, so that all sliders
    bound to the same spin boxes (e.g., in the dialog and below the
    image) keep the same track. Typing a value, a new image or a double
    click fits the track to the values again.

    Attributes
    ----------
    minimum_box, maximum_box : QDoubleSpinBox
        The spin boxes holding the minimum and maximum density.
    """

    # all density sliders, so that a double click fits the tracks of
    # every slider bound to the same spin boxes
    _instances: weakref.WeakSet = weakref.WeakSet()

    def __init__(
        self,
        minimum_box: QtWidgets.QDoubleSpinBox,
        maximum_box: QtWidgets.QDoubleSpinBox,
        image: Callable[[], object] | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """Bind the slider to the minimum and maximum spin boxes.

        Parameters
        ----------
        minimum_box, maximum_box : QDoubleSpinBox
            The spin boxes the slider is bound to.
        image : callable, optional
            Returns the raw (grayscale) rendered image, whose maximum
            gives the top of the track, or None if nothing is rendered
            yet. Called on every ``sync``. Default is None, which sizes
            the track from the spin box values alone.
        parent : QWidget, optional
            The parent widget. Default is None.
        """
        self._image = image
        # the last image the track was sized from, and its maximum, so
        # that dragging does not scan the image on every mouse move
        self._last_image = None
        self._last_upper = 0.0
        # see release_image
        self._keep_upper = False
        # top of the track at the last sync: the track never shrinks
        # below it while the image stays the same, so that dragging one
        # slider does not rescale the other slider bound to the same
        # spin boxes (both keep the same track); reset by a new image
        self._peak = 0.0
        # set when the last sync met a new image, see sync
        self._new_image = False
        DensityContrastSlider._instances.add(self)
        super().__init__(
            minimum_box,
            maximum_box,
            upper=self._image_maximum,
            log_scale=True,
            parent=parent,
        )
        self.setValueLabels("Min. density", "Max. density")

    def sync(self, *args) -> None:
        """Re-derive the track and move the handles onto the spin box
        values, without emitting ``valuesChanged``. The track keeps its
        top while the image stays the same, see ``_image_maximum``.

        Parameters
        ----------
        *args
            The new value when connected to the spin boxes' value
            signals; a value not written by a slider fits the track to
            the values.
        """
        if self._updating:  # the slider itself is driving the change
            return
        if args and not self._driven_by_slider():
            # a value typed (or set) in a spin box: the track fits it
            self._peak = 0.0
        self._new_image = False
        super().sync()
        # a new render updates the minimum and maximum one after the
        # other, so the sync that meets the new image may still see the
        # previous values; the track is remembered from the next sync on
        self._peak = 0.0 if self._new_image else self.maximum()

    def fit_track(self) -> None:
        """Fit the track of this slider and of every other density
        slider bound to the same spin boxes to the brightest pixel of
        the image or the values, whichever is higher."""
        for slider in list(DensityContrastSlider._instances):
            if sip.isdeleted(slider):
                continue
            if slider.maximum_box is self.maximum_box:
                slider._peak = 0.0
                slider.sync()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Remember the values before a click moves a handle, so that a
        double click can restore them, see ``mouseDoubleClickEvent``.

        Parameters
        ----------
        event : QtGui.QMouseEvent
            The Qt mouse event.
        """
        self._values_before_press = self.values()
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        """Fit the track to the values, see ``fit_track``. The first
        click of the double click moved a handle; it is moved back.

        Parameters
        ----------
        event : QtGui.QMouseEvent
            The Qt mouse event; anything but a left double click is
            passed on.
        """
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            super().mouseDoubleClickEvent(event)
            return
        self._pressed_handle = None
        values = getattr(self, "_values_before_press", None)
        if values is not None:
            self.setValues(*values)
        self.fit_track()
        event.accept()

    def _update_tooltip(self) -> None:
        super()._update_tooltip()
        self.setToolTip(
            self.toolTip() + "\nDouble-click to fit the range to the values."
        )

    def _image_maximum(self) -> float:
        """The top of the track before it is raised to the spin box
        values: the brightest pixel of the rendered image (0 if there is
        none), or the track's previous top if higher, unless the image
        changed since. Cached, as ``sync`` runs on every drag step."""
        if self._image is None:
            return self._peak
        image = self._image()
        if image is None or not getattr(image, "size", 0):
            upper = self._last_upper if self._keep_upper else 0.0
            return max(upper, self._peak)
        if image is not self._last_image:
            upper = float(image.max())
            # a contrast redraw re-renders the cached image, with the
            # same maximum; only a new image (new data, pan, zoom)
            # lets the track shrink to it
            if upper != self._last_upper:
                self._peak = 0.0
                self._new_image = True
            self._last_image = image
            self._last_upper = upper
            self._keep_upper = False
        return max(self._last_upper, self._peak)

    def release_image(self) -> None:
        """Let go of the last image, so that its memory can be freed
        once its owner drops it too (see ``picasso.gui.idle``). Its
        maximum still sizes the track until the next image."""
        self._last_image = None
        self._keep_upper = True


class ContrastBar(QtWidgets.QWidget):
    """Density contrast slider with an Auto button, shown below the
    image of Render's main and 3D windows.

    The slider is a second view onto the minimum and maximum density
    spin boxes of a display settings dialog (see
    ``DensityContrastSlider``). Its colors follow the background of the
    rendered image, see ``set_background``.

    Attributes
    ----------
    auto_button : QToolButton
        Sets the contrast automatically once.
    background : tuple of int or None
        RGB color the bar is painted in, None for the theme's colors.
    slider : DensityContrastSlider
        Slider bound to the minimum and maximum density spin boxes.
    """

    def __init__(
        self,
        minimum_box: QtWidgets.QDoubleSpinBox,
        maximum_box: QtWidgets.QDoubleSpinBox,
        image: Callable[[], object],
        autoscale: Callable[[], None],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """Build the bar, hidden and in the theme's colors.

        Parameters
        ----------
        minimum_box, maximum_box : QDoubleSpinBox
            The spin boxes holding the minimum and maximum density.
        image : callable
            Returns the raw rendered image or None, see
            ``DensityContrastSlider``.
        autoscale : callable
            Called by the Auto button.
        parent : QWidget, optional
            The parent widget. Default is None.
        """
        super().__init__(parent)
        self.slider = DensityContrastSlider(
            minimum_box, maximum_box, image=image
        )
        self.slider.setToolTip(
            "Drag the minimum and maximum density rendered (localizations"
            " per display pixel)."
        )
        self.auto_button = QtWidgets.QToolButton()
        self.auto_button.setText("Auto")
        self.auto_button.setToolTip("Set the contrast automatically.")
        font = self.auto_button.font()
        font.setPointSizeF(font.pointSizeF() * 0.8)
        self.auto_button.setFont(font)
        self.auto_button.setFixedHeight(
            max(15, self.auto_button.fontMetrics().height() + 2)
        )
        self.auto_button.clicked.connect(lambda: autoscale())
        self.setObjectName("contrastBar")
        # paints the background of its style sheet (a plain QWidget
        # does not), see ``set_background``
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        # keeps its height when the window grows; all extra height goes
        # to the image above it
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(4)
        layout.addWidget(self.slider)
        layout.addWidget(self.auto_button)
        self.background = None
        self.set_background(None)
        self.setVisible(False)

    def set_background(self, background: Any) -> None:
        """Color the bar like the background of the rendered image, so
        that it continues the image instead of the window.

        The groove, the outline and the text of the Auto button are
        light on a dark background and dark on a light one; the handles
        keep the accent color.

        Parameters
        ----------
        background : array-like or None
            RGB color (0-255) of pixels without localizations, see
            ``render.color_range``. None restores the colors of the
            theme, e.g., while nothing is rendered.
        """
        if background is None:
            self.background = None
            self.setStyleSheet("")
            self.slider.setPalette(QtGui.QPalette())
            self.auto_button.setStyleSheet(
                """
                QToolButton {
                    border: 1px solid palette(mid);
                    border-radius: 3px;
                    padding: 0px 4px;
                    background: transparent;
                }
                QToolButton:pressed {
                    border-color: palette(highlight);
                    background: palette(highlight);
                    color: palette(highlighted-text);
                }
                """
            )
            return
        r, g, b = (int(c) for c in background[:3])
        if self.background == (r, g, b):
            return
        self.background = (r, g, b)
        # perceived lightness (Rec. 709 luma) decides light or dark text
        light = 0.2126 * r + 0.7152 * g + 0.0722 * b > 127.5
        fg = (0, 0, 0) if light else (255, 255, 255)
        # the groove and the outline: the text color, blended into the
        # background
        mid = tuple(round(0.65 * c + 0.35 * f) for c, f in zip((r, g, b), fg))
        dim = tuple(round(0.8 * c + 0.2 * f) for c, f in zip((r, g, b), fg))
        fg_css = "rgb({}, {}, {})".format(*fg)
        mid_css = "rgb({}, {}, {})".format(*mid)
        self.setStyleSheet(
            f"#contrastBar {{ background: rgb({r}, {g}, {b}); }}"
        )
        palette = self.slider.palette()
        palette.setColor(QtGui.QPalette.ColorRole.Mid, QtGui.QColor(*mid))
        palette.setColor(
            QtGui.QPalette.ColorGroup.Disabled,
            QtGui.QPalette.ColorRole.Midlight,
            QtGui.QColor(*dim),
        )
        self.slider.setPalette(palette)
        self.auto_button.setStyleSheet(
            f"""
            QToolButton {{
                border: 1px solid {mid_css};
                border-radius: 3px;
                padding: 0px 4px;
                background: transparent;
                color: {fg_css};
            }}
            QToolButton:pressed {{
                border-color: palette(highlight);
                background: palette(highlight);
                color: palette(highlighted-text);
            }}
            """
        )


class GenericPlotWindow(QtWidgets.QTabWidget):
    """Interface for displaying matplotlib plots in a separate
    window.

    The plots take the shared appearance of Picasso's chart windows
    (``picasso.gui.plot_style``) when drawn inside ``plot_context``.
    The toolbar opens the plot settings; when they change, ``redraw``
    is called if set, otherwise the drawn figure is restyled (keeping
    the colors of the data).

    Attributes
    ----------
    figure : plt.Figure
        The figure to draw on.
    canvas : FigureCanvas
        Canvas showing ``figure``.
    toolbar : NavigationToolbar2QT
        Toolbar of the canvas; callers may add widgets.
    plot_style : picasso.gui.plot_style.PlotStyle
        The current appearance.
    redraw : Callable[[], None] or None
        Draws the plot again (inside ``plot_context``); set by the
        caller so that style changes also recolor the data.
    """

    def __init__(self, window_title, app_name):
        from matplotlib.backends.backend_qt5agg import (
            FigureCanvas,
            NavigationToolbar2QT,
        )

        # imported here: picasso.gui.plot_style imports picasso.lib
        from picasso.gui import plot_style, theme

        super().__init__()
        self.setWindowTitle(window_title)
        this_directory = os.path.dirname(os.path.realpath(__file__))
        icon_path = os.path.join(this_directory, "icons", f"{app_name}.ico")
        icon = QtGui.QIcon(icon_path)
        self.setWindowIcon(icon)
        self.resize(1000, 500)
        self.figure = plt.Figure(constrained_layout=True)
        self.canvas = FigureCanvas(self.figure)
        vbox = QtWidgets.QVBoxLayout()
        self.setLayout(vbox)
        vbox.addWidget(self.canvas)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        vbox.addWidget(self.toolbar)
        self.plot_style = plot_style.current()
        self.plot_style.style_figure(self.figure)
        self.redraw = None
        self.toolbar.addSeparator()
        settings_action = self.toolbar.addAction("Plot settings")
        settings_action.setIcon(theme.icon("plot-settings"))
        settings_action.setToolTip("Appearance of all chart windows")
        settings_action.triggered.connect(lambda: plot_style.show_dialog())
        theme.follow_toolbar_style(self.toolbar, settings_action)
        plot_style.hub().changed.connect(self._on_style_changed)

    @contextlib.contextmanager
    def plot_context(self):
        """Context in which to draw on ``figure`` with the current plot
        style, see ``PlotStyle.context``."""
        self.plot_style.style_figure(self.figure)
        with self.plot_style.context():
            yield
        # ticks created at draw time, after the context, would take the
        # global defaults (e.g., on log axes); store the style on the axes
        self.plot_style.apply(self.figure)

    def _on_style_changed(self, style) -> None:
        if sip.isdeleted(self):
            return
        self.plot_style = style
        if self.redraw is not None:
            self.redraw()
        else:
            style.apply(self.figure)
        self.canvas.draw_idle()


class RemoveColumnsDialog(Dialog):
    """Allow the user to select columns to be removed from the locs
    DataFrame."""

    def __init__(
        self, window: QtWidgets.QMainWindow, columns: list[str]
    ) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Remove columns")
        self.setModal(True)
        vbox = QtWidgets.QVBoxLayout(self)
        self.setLayout(vbox)
        self.checks = {}
        for column in columns:
            check = QtWidgets.QCheckBox(column)
            check.setChecked(False)
            if column in REQUIRED_COLUMNS:
                check.setEnabled(False)
            vbox.addWidget(check)
            self.checks[column] = check
        # OK and Cancel buttons
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )
        vbox.addWidget(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    @staticmethod
    def getParams(
        parent: QtWidgets.QMainWindow, columns: list[str]
    ) -> tuple[list[str], bool]:
        """Open the dialog and return the columns to be removed.

        Parameters
        ----------
        parent : QMainWindow
            Instance of the main window.
        columns : list of str
            List of column names in the locs DataFrame.

        Returns
        -------
        to_remove : list of str
            List of column names to be removed.
        accepted : bool
            True if the user clicked OK, False if the user clicked
            Cancel.
        """
        dialog = RemoveColumnsDialog(parent, columns)
        result = dialog.exec()
        to_remove = []
        for col in columns:
            if dialog.checks[col].isChecked():
                to_remove.append(col)
        return to_remove, result == QtWidgets.QDialog.DialogCode.Accepted


class HelpButton(QtWidgets.QToolButton):
    """A reusable ? button that opens a URL or calls a function, e.g.,
    one that shows a help dialog.

    Parameters
    ----------
    url : str or callable
        URL to open, or a function without arguments to call on click.
    parent : QWidget, optional
        Parent widget.
    size : int or tuple of ints, optional
        Width and height of the button. Default is 22.
    tooltip : str, optional
        Tooltip of the button. Default is "Open documentation".
    """

    def __init__(
        self,
        url: str | Callable[[], Any],
        parent=None,
        size: int | tuple[int, int] = 22,
        tooltip: str = "Open documentation",
    ) -> None:
        super().__init__(parent)
        self.help_url = url
        self.setText("?")
        if isinstance(size, int):
            size = (size, size)
        self.setFixedSize(*size)
        self.setToolTip(tooltip)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        # filled with the accent color, so that the button stands out;
        # inverted on hover. Shows the help icon, or "?" without it.
        # imported here: picasso.gui.theme imports picasso.lib
        from picasso.gui import theme

        Role = QtGui.QPalette.ColorRole
        self._icons = (
            theme.icon("help", role=Role.HighlightedText),
            theme.icon("help", role=Role.Highlight),  # on hover
        )
        if not self._icons[0].isNull():
            self.setIcon(self._icons[0])
            side = max(8, min(size) - 8)
            self.setIconSize(QtCore.QSize(side, side))
        radius = min(size) // 2
        self.setStyleSheet(
            f"""
            QToolButton {{
                border: 1px solid palette(highlight);
                border-radius: {radius}px;
                padding: 0px;
                font-weight: bold;
                font-size: 12px;
                color: palette(highlighted-text);
                background: palette(highlight);
            }}
            QToolButton:hover {{
                color: palette(highlight);
                background: palette(highlighted-text);
            }}
        """
        )
        self.clicked.connect(self._open_docs)

    def enterEvent(self, event) -> None:
        if not self._icons[1].isNull():
            self.setIcon(self._icons[1])
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        if not self._icons[0].isNull():
            self.setIcon(self._icons[0])
        super().leaveEvent(event)

    def _open_docs(self) -> None:
        if callable(self.help_url):
            self.help_url()
        else:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl(self.help_url))


#: Emitter of the excepthook installed by ``install_excepthook``, kept
#: alive here because the hook outlives the call that installed it.
_error_signaler = None


class TripleClick:
    """Recognize a triple click of the left mouse button.

    Qt reports a double click but no triple click; a widget calls
    ``double_clicked`` from its ``mouseDoubleClickEvent`` and
    ``is_third`` from its ``mousePressEvent``, which is true for the
    press that follows the double click within the platform's
    double-click interval and drag distance.
    """

    def __init__(self) -> None:
        self._double: tuple[float, QtCore.QPoint] | None = None

    def double_clicked(self, event: QtGui.QMouseEvent) -> None:
        """Remember a double click so the next press may complete a
        triple click."""
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._double = (time.monotonic(), QtCore.QPoint(event.pos()))

    def is_third(self, event: QtGui.QMouseEvent) -> bool:
        """Return whether ``event`` (a mouse press) is the third click
        of a triple click; the remembered double click is consumed."""
        if self._double is None:
            return False
        started, pos = self._double
        self._double = None
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return False
        app = QtWidgets.QApplication.instance()
        interval = (app.doubleClickInterval() if app else 400) / 1000.0
        distance = app.startDragDistance() if app else 10
        return (
            time.monotonic() - started <= interval
            and (event.pos() - pos).manhattanLength() <= distance
        )


class ZoomRectangle(QtCore.QObject):
    """The zoom-in rectangle dragged over a view with the left mouse
    button, shared by Render's main and 3D windows.

    The rectangle can be dragged from its start in any direction.
    Pressing another mouse button (e.g., the right one) or Esc while
    dragging cancels it; the releases of the buttons involved are then
    swallowed (see ``swallows_release``) so they do not act as clicks
    of the active tool, e.g., add a pick.

    A view calls ``press`` first in its ``mousePressEvent``,
    ``swallows_release`` first in its ``mouseReleaseEvent``, ``start``,
    ``move`` and ``finish`` to drag the rectangle and ``drop`` to end
    one whose release was lost.

    Parameters
    ----------
    parent : QtWidgets.QWidget
        The view the rectangle is drawn over.

    Attributes
    ----------
    band : QtWidgets.QRubberBand
        The rectangle's outline, shown while dragging.
    """

    #: a smaller rectangle (display pixels, either side) comes from a
    #: stray click rather than a drag and zooms nowhere
    MIN_SIZE = 5

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.band = QtWidgets.QRubberBand(
            QtWidgets.QRubberBand.Shape.Rectangle, parent
        )
        self.band.setStyleSheet("selection-background-color: white")
        self._origin = QtCore.QPoint()
        # buttons whose next release belongs to a canceled rectangle
        self._swallowed = set()

    @property
    def active(self) -> bool:
        """True while the rectangle is being dragged."""
        return self.band.isVisible()

    def start(self, pos: QtCore.QPoint) -> None:
        """Begin dragging the rectangle at ``pos`` (widget pixels);
        nothing happens if one is being dragged already."""
        if self.active:
            return
        self._origin = QtCore.QPoint(pos)
        self.band.setGeometry(QtCore.QRect(self._origin, QtCore.QSize()))
        self.band.show()
        app = QtWidgets.QApplication.instance()
        if app is not None:  # Esc cancels, whichever widget has focus
            app.installEventFilter(self)

    def move(self, pos: QtCore.QPoint) -> None:
        """Stretch the rectangle from its start to ``pos``."""
        self.band.setGeometry(self._rect(pos))

    def finish(self, pos: QtCore.QPoint) -> QtCore.QRect | None:
        """End the drag at ``pos`` and return the rectangle (widget
        pixels; its corners ``topLeft`` and ``bottomRight`` are the
        start and the end of the drag), or None if it is smaller than
        ``MIN_SIZE``."""
        rect = self._rect(pos)
        self._hide()
        width = rect.right() - rect.left()
        height = rect.bottom() - rect.top()
        if width < self.MIN_SIZE or height < self.MIN_SIZE:
            return None
        return rect

    def drop(self) -> None:
        """End the drag without zooming, e.g., if its release was
        lost."""
        self._hide()

    def press(self, button: QtCore.Qt.MouseButton) -> bool:
        """Handle a mouse press; return True if it canceled the
        rectangle (any button but the left one, while dragging), in
        which case the view ignores the press otherwise."""
        # a new press of a button means its swallowed release was lost
        self._swallowed.discard(button)
        if self.active and button != QtCore.Qt.MouseButton.LeftButton:
            self._cancel(button)
            return True
        return False

    def swallows_release(self, button: QtCore.Qt.MouseButton) -> bool:
        """Return True if the release of ``button`` belongs to a
        canceled rectangle; the view then ignores it."""
        if button in self._swallowed:
            self._swallowed.discard(button)
            return True
        return False

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Cancel the rectangle on Esc; while dragging, Esc triggers no
        shortcut (e.g., closing a dialog)."""
        Type = QtCore.QEvent.Type
        if (
            event.type() in (Type.KeyPress, Type.ShortcutOverride)
            and event.key() == QtCore.Qt.Key.Key_Escape
            and self.active
        ):
            if event.type() == Type.ShortcutOverride:
                event.accept()  # deliver Esc as a key press, below
                return False
            self._cancel()
            return True
        return False

    def _cancel(self, button: QtCore.Qt.MouseButton | None = None) -> None:
        """Hide the rectangle and swallow the releases of the left
        button and, if given, ``button``."""
        self._hide()
        self._swallowed.add(QtCore.Qt.MouseButton.LeftButton)
        if button is not None:
            self._swallowed.add(button)

    def _hide(self) -> None:
        self.band.hide()
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)

    def _rect(self, pos: QtCore.QPoint) -> QtCore.QRect:
        """The rectangle spanned by the start and ``pos``, whichever
        way it was dragged."""
        # not QRect.normalized, which shifts a reversed rectangle by a
        # pixel
        x0, y0, x1, y1 = self._origin.x(), self._origin.y(), pos.x(), pos.y()
        return QtCore.QRect(
            QtCore.QPoint(min(x0, x1), min(y0, y1)),
            QtCore.QPoint(max(x0, x1), max(y0, y1)),
        )


def confirm_restore_defaults(
    parent: QtWidgets.QWidget | None = None,
    what: str = "all settings in this dialog",
) -> bool:
    """Ask the user to confirm restoring the default settings, which
    discards their changes.

    Parameters
    ----------
    parent : QtWidgets.QWidget or None, optional
        Parent of the message box. Default None.
    what : str, optional
        What is restored, completing "This resets ... to the defaults".
        Default "all settings in this dialog".

    Returns
    -------
    confirmed : bool
        True if the user chose to restore the defaults.
    """
    reply = QtWidgets.QMessageBox.question(
        parent,
        "Restore defaults",
        f"This resets {what} to the defaults; your changes are lost.\n"
        "Do you want to continue?",
        QtWidgets.QMessageBox.StandardButton.RestoreDefaults
        | QtWidgets.QMessageBox.StandardButton.Cancel,
        QtWidgets.QMessageBox.StandardButton.Cancel,
    )
    return reply == QtWidgets.QMessageBox.StandardButton.RestoreDefaults


def cancel_dialogs():
    """Closes all open dialogs (``ProgressDialog`` and ``StatusDialog``)
    in the GUI.

    Called from the excepthook while an error is being reported, so a
    dialog that fails to close is logged and skipped: it must not stop
    the remaining dialogs from closing, nor the error from reaching the
    user.
    """
    dialogs = [_ for _ in _dialogs]
    for dialog in dialogs:
        try:
            if isinstance(dialog, TaskProgressDialog):
                # stop the worker; the task closes its dialog
                dialog.request_cancel()
            elif isinstance(dialog, ProgressDialog):
                dialog.cancel()
            else:
                dialog.close()
        except Exception:  # noqa: BLE001 - cleanup must not raise
            diagnostics.log_message(
                f"Failed to close {type(dialog).__name__}:\n"
                f"{traceback.format_exc()}"
            )
            if dialog in _dialogs:
                _dialogs.remove(dialog)
    QtCore.QCoreApplication.instance().processEvents()  # just in case...


def install_excepthook(window=None) -> None:
    """Install hooks that show uncaught exceptions in a QMessageBox and
    write them to the Picasso log (``~/.picasso/logs/picasso.log``).

    Covers the main thread, worker threads (``threading.excepthook``) and
    unraisable exceptions - see ``picasso.diagnostics``. Safe to call from
    QThread workers because the error signal is queued to the main thread
    by Qt's event loop.

    Call it again once the main window exists to parent the box on it;
    the previous hooks are replaced, not chained.

    Parameters
    ----------
    window : QtWidgets.QWidget, optional
        Parent of the message box. None (default) shows a parentless box,
        which is what ``picasso.gui.app.run_gui`` uses to report failures
        that happen while the main window is still being built.
    """

    # no-op unless the GUI runs without a console (one-click builds),
    # where sys.stdout/sys.stderr are None
    diagnostics.ensure_std_streams()

    class _ErrorSignaler(QtCore.QObject):
        error = QtCore.pyqtSignal(str)

    signaler = _ErrorSignaler()
    showing = []  # non-empty while an error box is open

    def _show_error(message: str) -> None:
        if showing:  # do not stack one box per failed worker
            return
        showing.append(True)
        try:
            try:
                cancel_dialogs()
            except Exception:  # noqa: BLE001 - report the original error
                diagnostics.log_message(traceback.format_exc())
            lines = message.strip().splitlines()
            summary = lines[-1] if lines else "An unknown error occurred."
            box = QtWidgets.QMessageBox(window)
            box.setIcon(QtWidgets.QMessageBox.Icon.Critical)
            box.setWindowTitle("An error occurred")
            box.setText(summary)
            box.setInformativeText(
                f"The full traceback was written to\n{diagnostics.log_path()}"
            )
            box.setDetailedText(message)
            box.exec()
        finally:
            showing.clear()

    signaler.error.connect(_show_error)
    # keep the signaler (and hence the connection) alive; module level
    # because ``window`` may not exist yet
    global _error_signaler
    _error_signaler = signaler

    diagnostics.install_excepthooks(report=signaler.error.emit)


def adjust_widget_size(
    widget: QtWidgets.QWidget,
    size_hint: QtCore.QSize,
    width_offset: int = 0,
    height_offset: int = 0,
    max_height: int | None = None,
) -> None:
    """Adjust the size of a QWidget based on its size hint. The user
    can specify the offsets to be added to the width and height of the
    size hint. The user can also specify whether to limit the width
    and height to the screen size.

    Parameters
    ----------
    widget : QtWidgets.QWidget
        The widget to be adjusted.
    size_hint : QtCore.QSize
        The size hint of the widget. Can be obtained with
        widget.sizeHint().
    width_offset : int, optional
        The offset to be added to the width of the size hint. Default is
        0.
    height_offset : int, optional
        The offset to be added to the height of the size hint. Default
        is 0.
    max_height : int or None, optional
        Absolute cap (in pixels) on the resulting height, applied on top
        of the screen-size-based cap below. Use this so a widget with a
        scrollable area does not grow to fill very tall/large screens.
        Default is None, i.e., no additional cap.
    """
    intended_width = size_hint.width() + width_offset
    intended_height = size_hint.height() + height_offset
    # a vertical scroll bar that is not overlaid (as it is on macOS'
    # native style) takes width from the contents
    style = widget.style()
    if widget.findChild(QtWidgets.QScrollArea) is not None and not (
        style.styleHint(QtWidgets.QStyle.StyleHint.SH_ScrollBar_Transient)
    ):
        intended_width += style.pixelMetric(
            QtWidgets.QStyle.PixelMetric.PM_ScrollBarExtent
        )
    # adjust to the screen size if necessary
    screen = QtWidgets.QApplication.primaryScreen()
    screen_height = 1000 if screen is None else screen.size().height()
    screen_width = 1000 if screen is None else screen.size().width()
    intended_width = min(intended_width, screen_width - 200)
    intended_height = min(intended_height, screen_height - 200)
    if max_height is not None:
        intended_height = min(intended_height, max_height)
    widget.resize(intended_width, intended_height)


def fit_button_labels(widget: QtWidgets.QWidget) -> None:
    """Keep the labels of the push buttons in ``widget`` whole.

    The theme's stylesheet gives the buttons of dialogs a minimum
    width, which Qt layouts use instead of the width of the label; a
    message box, which takes the smallest width of its layout, then
    cuts long labels off. Call this after adding the buttons and before
    showing ``widget``.

    Parameters
    ----------
    widget : QtWidgets.QWidget
        The message box or dialog.
    """
    for button in widget.findChildren(QtWidgets.QPushButton):
        # sizeHint polishes the button first, which applies the
        # stylesheet's minimum width that is replaced here
        button.setMinimumWidth(button.sizeHint().width())


def _confirm_overwrite(parent: QtWidgets.QWidget | None, path: str) -> bool:
    """Ask whether to overwrite the existing file or folder ``path``."""
    box = QtWidgets.QMessageBox(parent)
    box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
    box.setWindowTitle("File or folder already exists")
    box.setText(
        f"The path '{path}' already exists.\nDo you wish to overwrite it?"
    )
    box.setStandardButtons(
        QtWidgets.QMessageBox.StandardButton.Yes
        | QtWidgets.QMessageBox.StandardButton.No
    )
    return box.exec() == QtWidgets.QMessageBox.StandardButton.Yes


#: What ``picasso.io``'s loaders raise for a file that cannot be opened:
#: a missing file or metadata (``io.NoMetadataFileError``), a missing
#: dataset (KeyError) and a file of the wrong kind or format
#: (``io.FileFormatError`` and other ValueErrors), see
#: ``show_load_error``.
FILE_LOAD_ERRORS = (OSError, KeyError, ValueError)


def show_load_error(
    parent: QtWidgets.QWidget | None, path: str, error: BaseException
) -> None:
    """Tell the user why a file could not be opened.

    The I/O functions of ``picasso.io`` raise errors whose messages say
    what is wrong and show no dialogs themselves; a window catches
    ``FILE_LOAD_ERRORS`` around a loader and passes the error here.

    Parameters
    ----------
    parent : QWidget or None
        The window the message box belongs to.
    path : str
        The file that could not be opened.
    error : BaseException
        The error raised by the loader.
    """
    # a KeyError's str() quotes its message
    if isinstance(error, KeyError) and error.args:
        reason = str(error.args[0])
    else:
        reason = str(error)
    QtWidgets.QMessageBox.critical(
        parent,
        "Could not open the file",
        f"{os.path.basename(path)} could not be opened:\n\n{reason}",
    )


def ask_pixelsize(
    parent: QtWidgets.QWidget | None, path: str, default: float = 130.0
) -> float | None:
    """Ask for the camera pixel size that converts a file written before
    Picasso 1.0 (lengths in camera pixels) to nm.

    Parameters
    ----------
    parent : QWidget or None
        The window the dialog belongs to.
    path : str
        The file, named in the dialog.
    default : float, optional
        The pixel size (nm) the dialog starts with. Default is 130.

    Returns
    -------
    pixelsize : float or None
        The camera pixel size in nm, or None if the dialog was canceled.
    """
    value, ok = QtWidgets.QInputDialog.getDouble(
        parent,
        "Camera pixel size",
        f"{os.path.basename(path)} was written before Picasso 1.0, with "
        "lengths in camera pixels, and does not record the camera pixel "
        "size.\nEnter the camera pixel size (nm) to convert it to nm:",
        default,
        0.01,
        1e6,
        2,
    )
    return float(value) if ok else None


def load_or_ask_pixelsize(
    parent: QtWidgets.QWidget | None,
    loader: Callable,
    path: str,
    *args,
    **kwargs,
):
    """Load a file, asking for the camera pixel size when the file was
    written before Picasso 1.0 and does not record it.

    Parameters
    ----------
    parent : QWidget or None
        The window the pixel size dialog belongs to.
    loader : callable
        A loader of ``picasso.io`` taking ``(path, ..., pixelsize=None)``
        and raising ``io.MissingPixelsizeError`` without the pixel size,
        e.g., ``io.load_locs``, ``io.load_picks`` or ``io.load_drift``.
    path : str
        The file to load.
    *args, **kwargs
        Passed on to ``loader``.

    Returns
    -------
    result
        What ``loader`` returns, or None if the pixel size dialog was
        canceled.

    Raises
    ------
    FILE_LOAD_ERRORS
        As ``loader`` does for any other problem (see
        ``show_load_error``).
    """
    try:
        return loader(path, *args, **kwargs)
    except io.MissingPixelsizeError:
        pixelsize = ask_pixelsize(parent, path)
        if pixelsize is None:
            return None
        kwargs["pixelsize"] = pixelsize
        return loader(path, *args, **kwargs)


def get_save_filename_ext_dialog(
    parent: QtWidgets.QWidget,
    caption: str = "",
    directory: str = "",
    filter: str = "",
    check_ext: str | list[str] = "",
) -> tuple[str, str]:
    """Custom getSaveFileName dialog that can check for the existence of
    files with other extensions (for example, if the user tries to save
    a .yaml file with the same name as an existing .hdf5 file, it will
    ask if the user wants to overwrite the .hdf5 file). The output is
    the same as for QtWidgets.QFileDialog.getSaveFileName.

    Parameters
    ----------
    parent : QWidget
        Parent widget for the dialog.
    caption : str, optional
        Dialog caption. Default is "".
    directory : str, optional
        Initial directory. Default is "".
    filter : str, optional
        File filter, e.g., "YAML files (*.yaml);;HDF5 files (*.hdf5)".
        Default is "".
    check_ext : str or list of str, optional
        Other extension(s) to be checked if they're available. Does not
        have to be a strict ".ext" format, can also include a suffix to
        the path, e.g., "_1.hdf5". If "", extensions are not checked,
        giving the standard getSaveFileName dialog behavior. Default is
        "".

    Returns
    -------
    selected_path : str
        Selected file path.
    selected_filter : str
        Selected file filter.
    """
    # first run the standard dialog to get the initial path and filter
    selected_path, selected_filter = QtWidgets.QFileDialog.getSaveFileName(
        parent, caption, directory, filter
    )
    # check for the existence of files with other extensions and ask the
    # user if they want to overwrite them
    if selected_path and check_ext:
        extensions = [check_ext] if isinstance(check_ext, str) else check_ext
        available = is_path_available(selected_path, check_ext=extensions)
        base = os.path.splitext(selected_path)[0]
        for extension, free in zip(extensions, available):
            if not free and not _confirm_overwrite(parent, base + extension):
                return "", ""
    # if the user selected a .yml file, change the extension to .yaml
    # for consistency
    if selected_path.endswith(".yml"):
        selected_path = selected_path[:-4] + ".yaml"
    return selected_path, selected_filter


class _StopSoundOnEscape(QtCore.QObject):
    """Application-wide event filter: Escape stops a playing
    notification sound and nothing else.

    While a sound plays, the Escape key events are consumed, so a
    dialog is not closed and no Escape shortcut fires. The key stays
    consumed until it is released, so holding it does not close a
    dialog once the sound has stopped.
    """

    def __init__(self, parent: QtCore.QObject) -> None:
        super().__init__(parent)
        self._held = False

    def eventFilter(self, obj, event):
        event_type = event.type()
        if (
            event_type
            not in (
                QtCore.QEvent.Type.ShortcutOverride,
                QtCore.QEvent.Type.KeyPress,
                QtCore.QEvent.Type.KeyRelease,
            )
            or event.key() != QtCore.Qt.Key.Key_Escape
        ):
            return False
        if event_type == QtCore.QEvent.Type.KeyRelease:
            if self._held and not event.isAutoRepeat():
                self._held = False
                return True
            return self._held
        if not (self._held or notifications.is_playing()):
            return False
        if event_type == QtCore.QEvent.Type.ShortcutOverride:
            # accepting the override keeps Escape shortcuts from firing;
            # the key press that follows stops the sound
            event.accept()
            return True
        notifications.stop()
        self._held = True
        return True


def _install_stop_sound_on_escape() -> None:
    """Install :class:`_StopSoundOnEscape` on the application, once."""
    app = QtWidgets.QApplication.instance()
    if app is None or app.findChild(_StopSoundOnEscape) is not None:
        return
    app.installEventFilter(_StopSoundOnEscape(app))


def add_sound_notifications_menu(menu: QtWidgets.QMenu) -> QtWidgets.QMenu:
    """Add the ``Sound notifications`` submenu to a menu.

    The submenu lists "None" and the sound files in the notification
    sounds directory, with the selected one checked; choosing one saves
    it (see :mod:`picasso.notifications`) and plays it as a preview.
    ``Stop sound`` stops the sound that is playing, e.g., a long file;
    so does Escape in any Picasso window, without closing a dialog.
    The entries are updated each time the submenu opens, so sounds
    added to the folder, or a choice made in another window, show up
    without a restart. Entries are never deleted (a toolbar may hold
    them); a sound removed from the folder is disabled instead.

    Parameters
    ----------
    menu : QtWidgets.QMenu
        The menu (usually ``File``) to add the submenu to.

    Returns
    -------
    sounds_menu : QtWidgets.QMenu
        The added submenu.
    """
    # imported here: picasso.gui.theme imports picasso.lib
    from picasso.gui import theme

    sounds_menu = menu.addMenu("Sound notifications")
    sounds_menu.setIcon(theme.icon("sound"))
    group = QtGui.QActionGroup(sounds_menu)
    actions = {}  # file name (None for no sound) -> action

    def select(action: QtGui.QAction) -> None:
        filename = action.data()
        notifications.select_sound(filename)
        notifications.play(filename)

    def update() -> None:
        available = notifications.available_sounds()
        for filename in [None] + available:
            if filename in actions:
                continue
            if filename is None:
                name = "None"
            else:
                name = os.path.splitext(filename)[0].replace("_", " ")
            action = QtGui.QAction(name, sounds_menu, checkable=True)
            action.setData(filename)
            group.addAction(action)
            sounds_menu.insertAction(separator, action)
            actions[filename] = action
        selected = notifications.selected_sound()
        for filename, action in actions.items():
            action.setEnabled(filename is None or filename in available)
            action.setChecked(filename == selected)

    separator = sounds_menu.addSeparator()
    # always enabled so that a keyboard shortcut assigned to it works
    # while the menu is closed; does nothing if no sound is playing
    stop_action = sounds_menu.addAction("Stop sound")
    stop_action.setToolTip("Stop the notification sound that is playing.")
    stop_action.triggered.connect(notifications.stop)
    sounds_menu.addSeparator()
    open_action = sounds_menu.addAction("Open notification sounds folder...")
    open_action.setIcon(theme.icon("open"))
    open_action.triggered.connect(
        lambda: QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(notifications.sounds_directory())
        )
    )
    group.triggered.connect(select)
    sounds_menu.aboutToShow.connect(update)
    update()
    _install_stop_sound_on_escape()
    notifications.min_duration()  # write the default into the file
    return sounds_menu
