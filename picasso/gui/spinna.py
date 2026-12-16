"""
picasso.gui.spinna
~~~~~~~~~~~~~~~~~~

Graphical user interface for simulating single proteins in
DNA-PAINT using SPINNA (Masullo et al., 2025).

References
----------
Masullo, L. A. et al. Spatial and stoichiometric in situ analysis of
biomolecular oligomerization at single-protein resolution. Nat Commun
16, 4202 (2025).
https://doi.org/10.1038/s41467-025-59500-z

:authors: Rafal Kowalewski, Luciano A Masullo
:copyright: Copyright (c) 2022-2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import html
import inspect
import os
import sys
import time
import re
from functools import partial
from datetime import datetime
from copy import deepcopy
from decimal import Decimal
from math import isclose
from typing import Callable, Literal
from PIL import Image

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.font_manager
import matplotlib.pyplot as plt
from PyQt6 import QtCore, QtGui, QtWidgets

# must come after the PyQt6 import so that matplotlib's qt_compat
# selects the PyQt6 binding (picasso core no longer imports PyQt6)
from matplotlib.backends.backend_qt5agg import FigureCanvas
from matplotlib.figure import Figure
from scipy.spatial.transform import Rotation

from .. import io, lib, lib_qt, render, spinna, __version__, docs_url
from .app import run_gui
from . import shortcuts, theme
from .scalebar_settings import ScaleBarOptions

matplotlib.use("agg")

MASK_PREVIEW_MIN_SIZE = 300  # display pixels
MASK_PREVIEW_WHEEL_ZOOM = 1.2  # zoom factor per mouse wheel notch
MASK_PREVIEW_MIN_PX = 5  # max zoom: mask pixels across the preview
MASK_PREVIEW_KEY_PAN = 0.2  # arrow key pan, fraction of the preview

STRUCTURE_PREVIEW_SIZE = 584
STRUCTURE_PREVIEW_SCALING = 0.8 * 1.44
STRUCTURE_PREVIEW_MOL_SIZE = 12
STRUCTURE_PREVIEW_COLORS = [
    [31, 119, 180],
    [255, 127, 14],
    [44, 160, 44],
    [214, 39, 40],
    [148, 103, 189],
    [140, 86, 75],
    [227, 119, 194],
    [127, 127, 127],
    [188, 189, 34],
    [23, 190, 207],
]

NND_DPI = 150
NND_FIGSIZE = (470 / NND_DPI, 352.5 / NND_DPI)  # width, height in inches
MASK_LEGEND_DPI = 100
MASK_LEGEND_FIGSIZE = (
    290 / MASK_LEGEND_DPI,
    70 / MASK_LEGEND_DPI,
)  # width, height in inches
FIT_RESULT_LIM = 100
# number of molecules (before labeling efficiency) of the first target
# in a single simulation run without experimental data
SINGLE_SIM_N_MOL = 10_000
# errors of the loaders of structures and masks; both raise TypeError
# for a file that was not written by SPINNA
SPINNA_LOAD_ERRORS = lib.FILE_LOAD_ERRORS + (TypeError,)

# The font matplotlib actually resolves for its default family
# (e.g. "DejaVu Sans"), used as the default in the NND plot font
# selectors so the plots match matplotlib's out-of-the-box appearance.
DEFAULT_PLOT_FONT = matplotlib.font_manager.FontProperties().get_name()


# Font families matplotlib can actually render with the Latin
# characters used in plot labels. The NND plot font selectors are
# restricted to these (rather than all OS fonts) so a chosen font
# never triggers a "findfont: Font family '...' not found" warning nor a
# "Glyph ... missing from font" warning (the latter happens for fonts
# without Latin coverage, e.g. Arabic/CJK-only fonts like "Al Nile").
def _latin_capable_fonts() -> list[str]:
    from matplotlib.ft2font import FT2Font

    # basic Latin letters and a digit must be present; the right-arrow
    # in the default title ("t1 -> t2") is not required (few fonts carry
    # it and matplotlib falls back per-glyph without warning noise here).
    required = [ord(c) for c in "AaZz0"]
    names = set()
    for font in matplotlib.font_manager.fontManager.ttflist:
        if font.name.startswith(".") or font.name in names:
            continue  # hidden OS fonts / already accepted
        try:
            cmap = FT2Font(font.fname).get_charmap()
        except Exception:
            continue
        if all(c in cmap for c in required):
            names.add(font.name)
    return sorted(names)


MATPLOTLIB_FONTS = _latin_capable_fonts()

# Default font sizes for the NND plot elements (tuned to the small
# embedded canvas). Also used as fallbacks when loading user settings.
DEFAULT_NND_FONTSIZES = {"title": 8, "labels": 8, "ticks": 6}


def ignore_escape_key(event: QtCore.QEvent) -> None:
    """Ignore the escape key. This function is applied to each of the
    tabs in the main window since we do not want to hide the currently
    viewed tab."""
    if event.key() == QtCore.Qt.Key.Key_Escape:
        event.ignore()


def _icon_only(
    button: QtWidgets.QAbstractButton, name: str, tooltip: str
) -> None:
    """Show the icon ``name`` instead of the text of ``button``, with
    ``tooltip``; without the icon file, the text stays."""
    icon = theme.icon(name)
    if not icon.isNull():
        button.setIcon(icon)
        button.setText("")
    button.setToolTip(tooltip)


def split_name(name: str) -> tuple[str, int]:
    """Extract str with name (without integer at the end) and the
    integer from name. name is assumed to consist of a few lower
    characters followed by an integer.

    Parameters
    ----------
    name : str
        Name to be processed.

    Returns
    -------
    result : tuple
        Two elements; first is the base of the name (without the
        number), the other is the number.
    """
    split = re.match(r"([a-z]+)(\d+)", name)
    base = split.group(1)
    num = int(split.group(2))
    return base, num


def check_structures_loaded(f: Callable) -> Callable:
    """Decorator that checks if structures are loaded. Displays a
    warning if not."""

    def wrapper(*args, **kwargs):
        if not args[0].structures:
            message = "Please load structures first."
            QtWidgets.QMessageBox.warning(args[0], "", message)
            return
        else:
            return f(*args, **kwargs)

    return wrapper


def check_exp_data_loaded(f: Callable) -> Callable:
    """Decorator that checks if experimental data is loaded. Displays
    a warning if not."""

    def wrapper(*args, **kwargs):
        message = "Please load experimental data first."
        if not args[0].targets:
            QtWidgets.QMessageBox.warning(args[0], "", message)
            return
        for target in args[0].targets:
            if target not in args[0].exp_data.keys():
                QtWidgets.QMessageBox.warning(args[0], "", message)
                return
        return f(*args, **kwargs)

    return wrapper


def check_search_space_loaded(f: Callable) -> Callable:
    """Decorator that checks if the stoichiometry search space is
    loaded. Displays a warning if not."""

    def wrapper(*args, **kwargs):
        if not args[0].N_structures_fit or not args[0].granularity:
            message = "Please generate/load search space."
            QtWidgets.QMessageBox.information(args[0], "Warning", message)
            return
        else:
            return f(*args, **kwargs)

    return wrapper


class MaskPreview(QtWidgets.QWidget):
    """Interactive display of the mask.

    Scroll (or pinch) to zoom at the cursor, drag to pan, double-click
    to fit the whole mask. When the preview has focus, the arrow keys
    pan, +/- zoom and 0 fits the mask. The mask value under the cursor
    is shown in ``mask_tab.cursor_info``.

    ...

    Attributes
    ----------
    center : tuple[float, float]
        Mask point ``(x, y)``, in mask pixels, shown at the widget
        center.
    fit : bool
        Whether the view shows the whole mask; kept on resizing.
    image : lib.FloatArray2D
        Displayed 2D mask (sum projection or z-slice of a 3D mask).
    mask_tab : MaskGeneratorTab
        Parent tab, used for generating masks.
    qimage : QtGui.QImage
        Colormapped ``image``, one image pixel per mask pixel.
    scale : float
        Zoom, display pixels per mask pixel.
    """

    def __init__(self, mask_tab: MaskGeneratorTab) -> None:
        super().__init__(mask_tab)
        self.mask_tab = mask_tab
        self.image = None
        self.qimage = None
        self.scale = 1.0
        self.center = (0.0, 0.0)
        self.fit = True
        self._drag_pos = None
        self.setMinimumSize(MASK_PREVIEW_MIN_SIZE, MASK_PREVIEW_MIN_SIZE)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

    def on_mask_generated(self, full_fov: bool = True) -> None:
        """Display the current mask, either fitted to the widget or
        keeping the current view."""
        if self.mask_tab.mask is None:
            return

        self.image = self.to_2D(self.mask_tab.mask)
        img = render.to_8bit(self.image / (self.image.max() or 1))
        img = render.apply_colormap(img, "magma")
        self.qimage = render.rgb_to_qimage(img)
        self.mask_tab.on_preview_updated(self.image)
        self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
        if full_fov:
            self.fit_view()
        else:
            self.set_view(self.scale, self.center)

    def clear(self) -> None:
        """Remove the displayed mask."""
        self.image = None
        self.qimage = None
        self._drag_pos = None
        self.unsetCursor()
        self.mask_tab.cursor_info.setText("")
        self.update()

    def to_2D(
        self, image: lib.FloatArray2D | lib.FloatArray3D
    ) -> lib.FloatArray2D:
        """Convert mask to 2D that can be displayed (viewed from +z)."""
        if image.ndim == 3:
            if self.mask_tab.zslice_check.isChecked():
                image = image[:, :, self.mask_tab.zslice_slider.value()]
            else:
                image = np.sum(image, axis=2)
        elif image.ndim != 2:
            raise IndexError("Image is neither 3D or 2D.")
        return np.asarray(image, dtype=np.float64)

    def fit_scale(self) -> float:
        """Zoom at which the whole mask fits the widget."""
        h, w = self.image.shape
        return min(self.width() / w, self.height() / h)

    def fit_view(self) -> None:
        """Show the whole mask."""
        if self.image is None:
            return
        h, w = self.image.shape
        self.set_view(self.fit_scale(), (w / 2, h / 2))

    def set_view(self, scale: float, center: tuple[float, float]) -> None:
        """Set the zoom and center, limited so that the mask fills
        the widget along each axis it does not fit in."""
        if self.image is None:
            return
        h, w = self.image.shape
        fit_scale = self.fit_scale()
        max_scale = max(
            fit_scale, min(self.width(), self.height()) / MASK_PREVIEW_MIN_PX
        )
        self.scale = min(max(scale, fit_scale), max_scale)
        self.fit = isclose(self.scale, fit_scale)
        clamped = []
        for c, n, size in zip(center, (w, h), (self.width(), self.height())):
            half = size / (2 * self.scale)
            if 2 * half >= n:
                clamped.append(n / 2)
            else:
                clamped.append(min(max(c, half), n - half))
        self.center = tuple(clamped)
        self.update()

    def zoom(
        self, factor: float, anchor: QtCore.QPointF | None = None
    ) -> None:
        """Zoom by ``factor``, keeping the mask point under ``anchor``
        (widget coordinates; default: widget center) in place."""
        if self.image is None:
            return
        if anchor is None:
            anchor = QtCore.QPointF(self.width() / 2, self.height() / 2)
        x, y = self.to_mask(anchor)
        scale = self.scale * factor
        dx = anchor.x() - self.width() / 2
        dy = anchor.y() - self.height() / 2
        self.set_view(scale, (x - dx / scale, y - dy / scale))

    def pan(self, dx: float, dy: float) -> None:
        """Move the mask by ``(dx, dy)`` display pixels."""
        if self.image is None:
            return
        cx, cy = self.center
        self.set_view(self.scale, (cx - dx / self.scale, cy - dy / self.scale))

    def to_mask(self, pos: QtCore.QPointF) -> tuple[float, float]:
        """Convert widget coordinates to mask pixels ``(x, y)``."""
        cx, cy = self.center
        x = cx + (pos.x() - self.width() / 2) / self.scale
        y = cy + (pos.y() - self.height() / 2) / self.scale
        return x, y

    def pixelsize(self) -> float:
        """Mask pixel size in the xy plane (nm)."""
        binsize = self.mask_tab.mask_generator.binsize
        if isinstance(binsize, (int, float)):
            return binsize
        return binsize[0]

    def render_view(self) -> tuple[QtGui.QImage, QtCore.QPointF] | None:
        """Render the visible part of the mask at display resolution,
        with the scale bar if enabled.

        Returns
        -------
        view : QtGui.QImage
            Visible part of the mask.
        origin : QtCore.QPointF
            Position of ``view`` in the widget.
        """
        if self.qimage is None:
            return None
        h, w = self.image.shape
        x_min, y_min = self.to_mask(QtCore.QPointF(0, 0))
        x_max, y_max = self.to_mask(
            QtCore.QPointF(self.width(), self.height())
        )
        x_min, y_min = max(x_min, 0), max(y_min, 0)
        x_max, y_max = min(x_max, w), min(y_max, h)
        view_w = round((x_max - x_min) * self.scale)
        view_h = round((y_max - y_min) * self.scale)
        if view_w < 1 or view_h < 1:
            return None
        view = QtGui.QImage(view_w, view_h, QtGui.QImage.Format.Format_RGB32)
        painter = QtGui.QPainter(view)
        # no smoothing: each mask pixel stays a crisp square
        painter.scale(self.scale, self.scale)
        painter.translate(-x_min, -y_min)
        painter.drawImage(QtCore.QPointF(0, 0), self.qimage)
        painter.end()
        if self.mask_tab.scalebar_check.isChecked():
            # the viewport is in nm; (x_min, ...) are mask pixels
            pixelsize = self.pixelsize()
            view = render.draw_scalebar(
                view,
                viewport=(
                    (y_min * pixelsize, x_min * pixelsize),
                    (y_max * pixelsize, x_max * pixelsize),
                ),
                scalebar_length_nm=self.mask_tab.scalebar_length.value(),
                **self.mask_tab.scalebar_options.draw_kwargs(),
            )
        cx, cy = self.center
        origin = QtCore.QPointF(
            round((x_min - cx) * self.scale + self.width() / 2),
            round((y_min - cy) * self.scale + self.height() / 2),
        )
        return view, origin

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        rendered = self.render_view()
        if rendered is None:
            painter.setPen(self.palette().color(QtGui.QPalette.ColorRole.Mid))
            painter.drawText(
                self.rect(),
                QtCore.Qt.AlignmentFlag.AlignCenter,
                "Load molecules and generate a mask to preview it here.",
            )
        else:
            view, origin = rendered
            painter.drawImage(origin, view)
        painter.end()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        if self.image is not None:
            if self.fit:
                self.fit_view()
            else:
                self.set_view(self.scale, self.center)
        super().resizeEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        if self.image is None:
            return
        notches = event.angleDelta().y() / 120
        self.zoom(MASK_PREVIEW_WHEEL_ZOOM**notches, event.position())
        self.update_cursor_info(event.position())

    def event(self, event: QtCore.QEvent) -> bool:
        # trackpad pinch (macOS)
        if (
            event.type() == QtCore.QEvent.Type.NativeGesture
            and event.gestureType()
            == QtCore.Qt.NativeGestureType.ZoomNativeGesture
        ):
            self.zoom(1 + event.value(), event.position())
            return True
        return super().event(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if (
            event.button() == QtCore.Qt.MouseButton.LeftButton
            and self.image is not None
        ):
            self._drag_pos = event.position()
            self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._drag_pos is not None:
            delta = event.position() - self._drag_pos
            self._drag_pos = event.position()
            self.pan(delta.x(), delta.y())
        self.update_cursor_info(event.position())

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._drag_pos = None
            if self.image is not None:
                self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        self.fit_view()

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        self.mask_tab.cursor_info.setText("")
        super().leaveEvent(event)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        step = MASK_PREVIEW_KEY_PAN * min(self.width(), self.height())
        key = event.key()
        Key = QtCore.Qt.Key
        if key == Key.Key_Left:
            self.pan(step, 0)
        elif key == Key.Key_Right:
            self.pan(-step, 0)
        elif key == Key.Key_Up:
            self.pan(0, step)
        elif key == Key.Key_Down:
            self.pan(0, -step)
        elif key in (Key.Key_Plus, Key.Key_Equal):
            self.zoom(MASK_PREVIEW_WHEEL_ZOOM)
        elif key == Key.Key_Minus:
            self.zoom(1 / MASK_PREVIEW_WHEEL_ZOOM)
        elif key in (Key.Key_0, Key.Key_Home):
            self.fit_view()
        else:
            super().keyPressEvent(event)

    def update_cursor_info(self, pos: QtCore.QPointF) -> None:
        """Show the position and mask value under the cursor."""
        if self.image is None:
            return
        x, y = self.to_mask(pos)
        h, w = self.image.shape
        if not (0 <= x < w and 0 <= y < h):
            self.mask_tab.cursor_info.setText("")
            return
        pixelsize = self.pixelsize()
        value = self.image[int(y), int(x)]
        self.mask_tab.cursor_info.setText(
            f"x = {x * pixelsize / 1e3:.2f} μm, "
            f"y = {y * pixelsize / 1e3:.2f} μm, "
            f"p = {value:.2E}"
        )

    def save_current_view(self) -> None:
        """Save the current view as png or tif."""
        # with the text sizes exports always had
        with theme.unscaled_text():
            rendered = self.render_view()
        if rendered is None:
            return
        path, _ = lib.get_save_filename_ext_dialog(
            self,
            "Save current view",
            directory=self.mask_tab.window.pwd,
            filter="*.png;;*.tif",
        )
        if path:
            self.mask_tab.window.pwd = os.path.dirname(path)
            rendered[0].save(path)


class MaskGeneratorTab(lib.Dialog):
    """Tab for generating masks for heterogenous density simulations.

    ...

    Attributes
    ----------
    cursor_info : QtWidgets.QLabel
        Position and mask value under the cursor in the preview.
    fit_view_button, save_view_button : QtWidgets.QToolButton
        Buttons that fit the whole mask in the preview and save the
        current view.
    generate_mask_button : QtWidgets.QPushButton
        Button that generates the mask.
    legend : FigureCanvas
        Displays the legend for the mask.
    load_locs_button : QtWidgets.QPushButton
        Button that loads the molecules.
    locs : pd.DataFrame
        Localization list to be used for generating the mask.
    locs_path : str
        Path to the molecules.
    mask : lib.FloatArray2D | lib.FloatArray3D
        Generated mask; pixel/voxel values give probability mass
        function for find a molecule in the pixel/voxel.
    mask_binsize_xy, mask_binsize_z : QtWidgets.QSpinBox
        Size of the mask pixel/voxel (nm) in each dimension.
    mask_blur_xy, mask_blur_z : QtWidgets.QSpinBox
        Size of the Gaussian blur (nm) in each dimension.
    mask_generator : spinna.MaskGenerator
        Mask generator.
    mask_area_label, mask_area_value, mask_dims_value : QtWidgets.QLabel
        Display the mask area/volume and dimensions.
    mask_ndim : QtWidgets.QComboBox
        Dimensionality of the mask (2D/3D).
    mask_type : QtWidgets.QComboBox
        Type of the mask (binary or density map).
    preview : MaskPreview
        Displays the mask.
    save_mask_button : QtWidgets.QPushButton
        Button that saves the mask.
    scalebar_check : QtWidgets.QCheckBox
        Checkbox that enables/disables the scalebar.
    scalebar_length : QtWidgets.QSpinBox
        Length of the scalebar.
    thresholding_check : QtWidgets.QCheckBox
        Checkbox that enables/disables the thresholding for density map.
    thresholding_value : QtWidgets.QDoubleSpinBox
        Value of the threshold for the density map mask type. Gives the
        probability cutoff.
    """

    DOCS_URL = docs_url("spinna.html#spinna-mask-generation-tab")

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.setAutoFillBackground(True)
        layout = QtWidgets.QHBoxLayout(self)
        self.setLayout(layout)
        self.preview = MaskPreview(self)
        self.window = window

        self.locs_path = ""
        self.locs = None
        self.mask = None
        self.mask_generator = None
        self.fig = None

        # PREVIEW
        preview_box = QtWidgets.QGroupBox("Preview")
        layout.addWidget(preview_box, 1)
        preview_layout = QtWidgets.QVBoxLayout(preview_box)
        preview_layout.addWidget(self.preview, 1)

        preview_bar = QtWidgets.QHBoxLayout()
        preview_layout.addLayout(preview_bar)
        self.cursor_info = QtWidgets.QLabel("")
        self.cursor_info.setToolTip(
            "Position and probability of the mask pixel under the cursor\n"
            "(for a 3D mask without z-slicing: summed over z)."
        )
        preview_bar.addWidget(self.cursor_info, 1)
        hint = QtWidgets.QLabel(
            "Scroll to zoom · drag to pan · double-click to fit"
        )
        hint.setEnabled(False)  # dimmed
        hint.setToolTip(
            "With the preview focused (click it): arrow keys pan,\n"
            "+/- zoom and 0 fits the whole mask."
        )
        preview_bar.addWidget(hint)

        self.fit_view_button = QtWidgets.QToolButton()
        self.fit_view_button.setText("Fit")
        _icon_only(
            self.fit_view_button,
            "fit-view",
            "Show the whole mask (double-click the preview).",
        )
        self.fit_view_button.clicked.connect(self.preview.fit_view)
        preview_bar.addWidget(self.fit_view_button)
        self.save_view_button = QtWidgets.QToolButton()
        self.save_view_button.setText("Save view")
        _icon_only(
            self.save_view_button,
            "export-view",
            "Save the current view as an image (.png or .tif).",
        )
        self.save_view_button.clicked.connect(self.preview.save_current_view)
        preview_bar.addWidget(self.save_view_button)
        for button in (self.fit_view_button, self.save_view_button):
            button.setEnabled(False)
        preview_bar.addWidget(lib.HelpButton(self.DOCS_URL))

        controls = QtWidgets.QVBoxLayout()
        layout.addLayout(controls, 0)

        # MASK PARAMETERS AND LOADING
        mask_box = QtWidgets.QGroupBox("Parameters")
        controls.addWidget(mask_box)
        mask_layout = QtWidgets.QGridLayout(mask_box)

        # load molecules
        self.load_locs_button = QtWidgets.QPushButton("Load molecules")
        self.load_locs_button.setIcon(theme.icon("open"))
        self.load_locs_button.setToolTip(
            "Load localizations/molecules for mask generation."
        )
        self.load_locs_button.released.connect(self.load_locs)
        mask_layout.addWidget(self.load_locs_button, 0, 0, 1, 3)

        # isotropic mask
        self.isotropic_mask_check = QtWidgets.QCheckBox("Isotropic mask")
        self.isotropic_mask_check.setToolTip(
            "Keep mask pixel/voxel size and blur isotropic?"
        )
        self.isotropic_mask_check.setChecked(True)
        self.isotropic_mask_check.stateChanged.connect(
            self.on_isotropic_mask_changed
        )
        mask_layout.addWidget(self.isotropic_mask_check, 1, 0)

        # anisotropic mask labels
        self.xy_label = QtWidgets.QLabel("xy")
        self.xy_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        mask_layout.addWidget(self.xy_label, 1, 1)
        self.z_label = QtWidgets.QLabel("z")
        self.z_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        mask_layout.addWidget(self.z_label, 1, 2)

        # mask pixel / voxel size
        pixel_label = QtWidgets.QLabel("Pixel/voxel size (nm):")
        pixel_label.setToolTip(
            "Size of the mask pixel/voxel in nm.\n"
            "Can be controlled in z axis separately for a 3D mask,\n"
            "see the anisotropic mask option above."
        )
        mask_layout.addWidget(pixel_label, 2, 0)
        self.mask_binsize_xy = QtWidgets.QSpinBox()
        self.mask_binsize_xy.setRange(1, 10_000)
        self.mask_binsize_xy.setSingleStep(1)
        self.mask_binsize_xy.setValue(50)
        self.mask_binsize_xy.valueChanged.connect(self.on_mask_binsize_changed)
        mask_layout.addWidget(self.mask_binsize_xy, 2, 1)
        self.mask_binsize_z = QtWidgets.QSpinBox()
        self.mask_binsize_z.setRange(1, 10_000)
        self.mask_binsize_z.setSingleStep(1)
        self.mask_binsize_z.setValue(50)
        self.mask_binsize_z.valueChanged.connect(self.on_mask_binsize_changed)
        mask_layout.addWidget(self.mask_binsize_z, 2, 2)

        # mask blur
        blur_label = QtWidgets.QLabel("Gaussian blur (nm):")
        blur_label.setToolTip(
            "Size of the Gaussian blur in nm.\n"
            "Can be controlled in z axis separately for a 3D mask,\n"
            "see the anisotropic mask option above."
        )
        mask_layout.addWidget(blur_label, 3, 0)
        self.mask_blur_xy = QtWidgets.QSpinBox()
        self.mask_blur_xy.setRange(0, 10_000)
        self.mask_blur_xy.setSingleStep(1)
        self.mask_blur_xy.setValue(500)
        self.mask_blur_xy.valueChanged.connect(self.on_mask_blur_changed)
        mask_layout.addWidget(self.mask_blur_xy, 3, 1)
        self.mask_blur_z = QtWidgets.QSpinBox()
        self.mask_blur_z.setRange(0, 10_000)
        self.mask_blur_z.setSingleStep(1)
        self.mask_blur_z.setValue(500)
        self.mask_blur_z.valueChanged.connect(self.on_mask_blur_changed)
        mask_layout.addWidget(self.mask_blur_z, 3, 2)

        # default to 2D: hide anisotropic widgets
        for widget in (
            self.isotropic_mask_check,
            self.xy_label,
            self.z_label,
            self.mask_binsize_z,
            self.mask_blur_z,
        ):
            widget.setVisible(False)

        # ndimensions:
        ndim_label = QtWidgets.QLabel("Dimensionality:")
        ndim_label.setToolTip(
            "Choose between a 2D or 3D mask.\n"
            "Only available if 3D data is loaded."
        )
        mask_layout.addWidget(ndim_label, 4, 0)
        self.mask_ndim = QtWidgets.QComboBox()
        self.mask_ndim.addItems(["2D", "3D"])
        self.mask_ndim.currentIndexChanged.connect(self.on_mask_ndim_changed)
        mask_layout.addWidget(self.mask_ndim, 4, 1, 1, 2)

        # mask type (binary, loc density)
        label = QtWidgets.QLabel("Mask type:")
        label.setToolTip(
            "Choose between a density (heterogeneous) mask or a binary mask."
        )
        mask_layout.addWidget(label, 5, 0)

        self.mask_type = QtWidgets.QComboBox()
        self.mask_type.addItems(["Density map", "Binary"])
        mask_layout.addWidget(self.mask_type, 5, 1, 1, 2)

        # generate mask
        self.generate_mask_button = QtWidgets.QPushButton("Generate mask")
        self.generate_mask_button.setIcon(theme.icon("mask"))
        self.generate_mask_button.setToolTip(
            "Generate mask based on loaded molecules and parameters."
        )
        self.generate_mask_button.released.connect(self.generate_mask)
        self.generate_mask_button.setEnabled(False)
        mask_layout.addWidget(self.generate_mask_button, 6, 0, 1, 3)

        # threshold
        self.thresholding_check = QtWidgets.QCheckBox("Apply threshold")
        self.thresholding_check.setToolTip(
            "Set minimum probability cutoff in the mask?"
        )
        self.thresholding_check.setChecked(False)
        self.thresholding_check.stateChanged.connect(self.apply_threshold)
        mask_layout.addWidget(self.thresholding_check, 7, 0)
        self.thresholding_value = QtWidgets.QDoubleSpinBox()
        self.thresholding_value.setRange(0, 1)
        self.thresholding_value.setSingleStep(1e-8)
        self.thresholding_value.setDecimals(8)
        mask_layout.addWidget(self.thresholding_value, 7, 1, 1, 2)

        # save mask
        self.save_mask_button = QtWidgets.QPushButton("Save mask")
        self.save_mask_button.setIcon(theme.icon("save"))
        self.save_mask_button.released.connect(self.save_mask)
        self.save_mask_button.setEnabled(False)
        mask_layout.addWidget(self.save_mask_button, 8, 0, 1, 3)

        # DISPLAY
        display_box = QtWidgets.QGroupBox("Display")
        controls.addWidget(display_box)
        display_layout = QtWidgets.QGridLayout(display_box)

        # z slicing of a 3D mask
        self.zslice_check = QtWidgets.QCheckBox("Show z-slice")
        self.zslice_check.setToolTip("Display a z-slice of the 3D mask?")
        self.zslice_check.setChecked(False)
        self.zslice_check.stateChanged.connect(self.apply_zslice)
        self.zslice_check.setVisible(False)
        display_layout.addWidget(self.zslice_check, 0, 0)

        self.zslice_slider = QtWidgets.QSlider(
            QtCore.Qt.Orientation.Horizontal
        )
        self.zslice_slider.setToolTip("Choose the z-slice to be displayed.")
        self.zslice_slider.setRange(0, 10)
        self.zslice_slider.setValue(0)
        self.zslice_slider.valueChanged.connect(self.apply_zslice)
        self.zslice_slider.setVisible(False)
        display_layout.addWidget(self.zslice_slider, 0, 1)

        # scalebar, its look shared with Localize
        self.scalebar_options = ScaleBarOptions(
            "SPINNA", "Print scale bar length (mask)", True, parent=self
        )
        self.scalebar_options.changed.connect(self.preview.update)
        self.scalebar_check = QtWidgets.QCheckBox("Scale bar (nm):")
        self.scalebar_check.setChecked(False)
        self.scalebar_check.setEnabled(False)
        self.scalebar_check.stateChanged.connect(
            lambda _: self.preview.update()
        )
        display_layout.addWidget(self.scalebar_check, 1, 0)
        self.scalebar_length = QtWidgets.QSpinBox()
        self.scalebar_length.setEnabled(False)
        self.scalebar_length.setRange(1, 20_000)
        self.scalebar_length.setValue(1_000)
        self.scalebar_length.valueChanged.connect(
            lambda _: self.preview.update()
        )
        scalebar_row = QtWidgets.QHBoxLayout()
        scalebar_row.addWidget(self.scalebar_length, 1)
        scalebar_row.addWidget(self.scalebar_options.settings_button(self))
        display_layout.addLayout(scalebar_row, 1, 1)

        self.fig = plt.Figure(
            figsize=MASK_LEGEND_FIGSIZE,
            dpi=MASK_LEGEND_DPI,
            constrained_layout=True,
        )
        self.fig.patch.set_alpha(0)  # set transparent background
        self.ax_mask_legend = self.fig.add_subplot(111)
        self.legend = FigureCanvas(self.fig)
        self.legend.setMinimumSize(
            QtCore.QSize(
                int(MASK_LEGEND_FIGSIZE[0] * MASK_LEGEND_DPI),
                int(MASK_LEGEND_FIGSIZE[1] * MASK_LEGEND_DPI),
            )
        )
        self.legend.setToolTip("Displays probabilities per mask pixel/voxel.")
        display_layout.addWidget(self.legend, 2, 0, 1, 2)

        # MASK INFORMATION
        mask_info_box = QtWidgets.QGroupBox("Mask information")
        mask_info_box.setToolTip(
            "Mask area/volume above Otsu threshold;\n"
            "Number of pixels/voxels per dimension"
        )
        controls.addWidget(mask_info_box)
        mask_info_layout = QtWidgets.QFormLayout(mask_info_box)
        self.mask_area_label = QtWidgets.QLabel("Area (μm²):")
        self.mask_area_value = QtWidgets.QLabel("-")
        mask_info_layout.addRow(self.mask_area_label, self.mask_area_value)
        self.mask_dims_value = QtWidgets.QLabel("-")
        mask_info_layout.addRow("Dimensions:", self.mask_dims_value)

        controls.addStretch(1)

    def load_locs(self) -> None:
        """Load localizations / molecules for mask generation."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load molecules for mask generation",
            directory=self.window.pwd,
            filter="*.hdf5",
        )
        if not path:  # canceled: keep the loaded molecules
            return

        self.window.pwd = os.path.dirname(path)
        self.locs_path = path
        try:
            # molecules localized before Picasso 1.0 are in camera pixels
            # and may not record the pixel size that converts them to nm
            mask_generator = lib_qt.load_or_ask_pixelsize(
                self, spinna.MaskGenerator, path
            )
        except lib.FILE_LOAD_ERRORS as error:
            lib.show_load_error(self, path, error)
            return
        if mask_generator is None:  # the pixel size prompt was canceled
            return
        self.mask_generator = mask_generator
        self.clear_mask()
        self.mask_ndim.clear()
        if "z" in self.mask_generator.locs.columns:
            self.mask_ndim.addItems(["2D", "3D"])
        else:
            self.mask_ndim.addItems(["2D"])
        self.generate_mask_button.setEnabled(True)
        theme.set_button_state(self.load_locs_button, "ok")
        self.load_locs_button.setToolTip(
            f"Loaded: {path}\nClick to load other molecules."
        )

    def clear_mask(self) -> None:
        """Discard the generated mask, e.g., when other molecules are
        loaded."""
        self.mask = None
        self.thresholding_check.setChecked(False)
        self.preview.clear()
        self.ax_mask_legend.cla()
        self.legend.draw()
        self.mask_area_value.setText("-")
        self.mask_dims_value.setText("-")
        for widget in (
            self.save_mask_button,
            self.fit_view_button,
            self.save_view_button,
            self.scalebar_check,
            self.scalebar_length,
        ):
            widget.setEnabled(False)

    def generate_mask(self) -> None:
        """Generate a mask with the currently loaded settings."""
        binsize_xy = self.mask_binsize_xy.value()
        binsize_z = self.mask_binsize_z.value()
        sigma_xy = self.mask_blur_xy.value()
        sigma_z = self.mask_blur_z.value()
        ndim = int(self.mask_ndim.currentText()[0])
        if self.mask_generator is not None:
            self.mask_generator.ndim = ndim
            if ndim == 2:
                self.mask_generator.set_binsize(binsize_xy)
                self.mask_generator.set_sigma(sigma_xy)
            else:
                self.mask_generator.set_binsize((binsize_xy, binsize_z))
                self.mask_generator.set_sigma((sigma_xy, sigma_z))
            self.mask_generator.ndim = ndim
            mode = ["loc_den", "binary"][self.mask_type.currentIndex()]
            mask_generator = self.mask_generator
            lib.run_with_status(
                lambda: mask_generator.generate_mask(
                    apply_thresh=False, mode=mode
                ),
                "Generating mask...",
                self.preview,
            )
            self.mask = deepcopy(self.mask_generator.mask)
            # if 3D mask, set z-slice slider range
            if self.mask.ndim == 3:
                self.zslice_slider.setRange(0, self.mask.shape[2] - 1)
                self.zslice_slider.setValue(self.mask.shape[2] // 2)
            # show the mask
            self.preview.on_mask_generated()
            self.update_mask_info()
            # cap the threshold below the densest pixel/voxel, so that a
            # thresholded mask is never empty; 8 decimals are shown
            peak = float(self.mask_generator.image.max())
            cap = np.floor(peak * 1e8) / 1e8
            if cap >= peak:
                cap -= 1e-8
            self.thresholding_value.setMaximum(max(cap, 0.0))
            # set threshold to otsu threshold
            self.thresholding_check.setChecked(False)
            self.thresholding_value.setValue(self.mask_generator.thresh)
            for widget in (
                self.save_mask_button,
                self.fit_view_button,
                self.save_view_button,
                self.scalebar_check,
                self.scalebar_length,
            ):
                widget.setEnabled(True)

    def apply_threshold(self, state: int) -> None:
        """Apply the threshold to the density map."""
        if self.mask is None:
            return

        thresh = self.thresholding_value.value()
        if state == 0:  # unchecked
            self.mask = deepcopy(self.mask_generator.mask)
        elif state == 2:  # checked
            if self.mask_type.currentIndex() == 0:  # density map
                self.mask[self.mask < thresh] = 0
            else:
                self.mask = np.zeros_like(self.mask_generator.image)
                self.mask[self.mask_generator.image > thresh] = 1
            self.mask = self.mask / self.mask.sum()
        self.preview.on_mask_generated(full_fov=False)
        self.update_mask_info()

    def apply_zslice(self) -> None:
        """Apply z-slicing to the 3D mask."""
        if self.mask is None or self.mask.ndim != 3:
            return

        self.preview.on_mask_generated(full_fov=False)

    def save_mask(self) -> None:
        """Save the generated mask."""
        if self.mask is not None:
            path, _ = lib.get_save_filename_ext_dialog(
                self,
                "Save mask",
                os.path.splitext(self.locs_path)[0] + "_mask.npy",
                filter="*.npy",
                check_ext=".yaml",
            )
            if path:
                # if threshold was applied, save the thresholded mask
                if self.thresholding_check.isChecked():
                    self.mask_generator.mask = deepcopy(self.mask)
                    self.mask_generator.thresh = (
                        self.thresholding_value.value()
                    )
                self.mask_generator.save_mask(path)
                if self.zslice_check.isChecked():
                    question = "Save all z-slices of the mask?"
                    reply = QtWidgets.QMessageBox.question(
                        self,
                        "Save images of all z-slices?",
                        question,
                        QtWidgets.QMessageBox.StandardButton.Yes
                        | QtWidgets.QMessageBox.StandardButton.No,
                    )
                    if reply == QtWidgets.QMessageBox.StandardButton.Yes:
                        for z in range(self.mask.shape[2]):
                            # a copy: the slice is a view of the mask;
                            # empty slices stay black
                            image = self.mask[:, :, z]
                            image = image / (image.max() or 1)
                            Image.fromarray(
                                np.round(255 * image).astype("uint8")
                            ).save(os.path.splitext(path)[0] + f"_z{z}.png")

    def update_mask_info(self) -> None:
        """Update the mask info (area, dimensions, size)."""
        if self.mask is None:
            return

        area_str, area = self.get_mask_area()
        dimensions = self.get_mask_dimensions()

        self.mask_area_label.setText(area_str)
        self.mask_area_value.setText(str(area))
        self.mask_dims_value.setText(dimensions)

    def get_mask_area(self) -> tuple[str, float]:
        """Find the string with mask area/volume."""
        if self.mask is None:
            area_str = "Area (\u03bcm\u00b2):"
            area = "-"
        else:
            if self.mask.ndim == 2:
                area_str = "Area (\u03bcm\u00b2):"
                area = self.mask_generator.area
            else:
                area_str = "Volume (\u03bcm\u00b3):"
                area = self.mask_generator.volume
        return area_str, np.round(area, 2)

    def get_mask_dimensions(self) -> str:
        """Return the dimensions (pixels/voxels) of the mask."""
        if self.mask is None:
            dimensions = "-"
        else:
            dims = self.mask.shape
            if self.mask.ndim == 2:
                dimensions = f"{dims[0]}x{dims[1]}"
            else:
                dimensions = f"{dims[0]}x{dims[1]}x{dims[2]}"
        return dimensions

    def on_isotropic_mask_changed(self, state: int) -> None:
        """If checked, set the z bin size and blur to the same value as
        xy."""
        if state == 2:  # checked
            self.mask_binsize_z.blockSignals(True)
            self.mask_binsize_z.setValue(self.mask_binsize_xy.value())
            self.mask_binsize_z.blockSignals(False)
            self.mask_blur_z.blockSignals(True)
            self.mask_blur_z.setValue(self.mask_blur_xy.value())
            self.mask_blur_z.blockSignals(False)

    def on_mask_ndim_changed(self, index: int) -> None:
        """Show/hide the anisotropic mask and z-slicing widgets
        depending on whether a 2D or 3D mask is selected."""
        is_3d = index == 1
        for widget in (
            self.isotropic_mask_check,
            self.xy_label,
            self.z_label,
            self.mask_binsize_z,
            self.mask_blur_z,
            self.zslice_check,
            self.zslice_slider,
        ):
            widget.setVisible(is_3d)
        if not is_3d:
            self.zslice_check.setChecked(False)
            self.zslice_slider.setValue(0)

    def on_mask_binsize_changed(self, value: int) -> None:
        """If isotropic mask is checked, set the same value for all
        dimensions."""
        if self.isotropic_mask_check.isChecked():
            for binsize in (
                self.mask_binsize_xy,
                self.mask_binsize_z,
            ):
                binsize.blockSignals(True)
                binsize.setValue(value)
                binsize.blockSignals(False)

    def on_mask_blur_changed(self, value: int) -> None:
        """If isotropic mask is checked, set the same value for all
        dimensions."""
        if self.isotropic_mask_check.isChecked():
            for blur in (
                self.mask_blur_xy,
                self.mask_blur_z,
            ):
                blur.blockSignals(True)
                blur.setValue(value)
                blur.blockSignals(False)

    def on_preview_updated(self, image: lib.FloatArray2D) -> None:
        """Update the legend according to the displayed mask.

        Parameters
        ----------
        image : lib.FloatArray2D
            Currently shown image of the mask. Values give the
            probability mass function for finding a molecule in the
            pixel/voxel.
        """
        max_value = image.max()
        gradient = np.linspace(0, 1, 16)
        gradient = np.vstack((gradient, gradient))
        self.ax_mask_legend.cla()
        self.ax_mask_legend.imshow(gradient, cmap="magma")
        self.ax_mask_legend.set_yticks([])
        self.ax_mask_legend.set_xticks(np.linspace(0, 15, 3))
        self.ax_mask_legend.set_xticklabels(
            ["0"]
            + [
                f"{Decimal(str(_)):.2E}"
                for _ in np.linspace(0, max_value, 3)[1:]
            ]
        )
        self.legend.draw()


class StructurePreview(QtWidgets.QLabel):
    """Display of the designed structures.

    ...

    Attributes
    ----------
    angx, angy, angz : float
        Rotation angles in radians.
    coords : list of lib.FloatArray2D
        Each element contains the coordinates (in pixels) of each
        molecular target species loaded.
    factor : float
        Scaling factor used at drawing the scalebar and spreading
        the molecular targets.
    structure : spinna.Structure
        Currently loaded structure.
    structure_tab : StructureTab
        Parent tab, used for loading structures.
    ORIGIN : lib.IntArray1D
        Origin of the coordinate system displaying the molecular
        targets.
    qimage : QtGui.QImage
        Currently shown image of the structure.
    rotating : bool
        Is the displayed structure is being rotated.
    rotation : list
        List of rotation angles. Resets whenever the structure is
        no longer being rotated.
    """

    def __init__(self, structure_tab: StructuresTab) -> None:
        super().__init__(structure_tab)
        self.structure_tab = structure_tab
        self.setFixedWidth(STRUCTURE_PREVIEW_SIZE)
        self.setFixedHeight(STRUCTURE_PREVIEW_SIZE)

        self.structure = None
        self.coords = None
        self.angx = 0  # rotation angles in radians
        self.angy = 0
        self.angz = 0
        self.ORIGIN = np.int32(
            (
                int(STRUCTURE_PREVIEW_SIZE / 2),
                int(STRUCTURE_PREVIEW_SIZE / 2),
                0,
            )
        )
        self.factor = 1  # scaling factor used at drawing the scalebar and
        # spreading the molecular targets
        self.rotating = False  # is the displayed structure is being rotated
        self._rotation = []
        self.render()

    def update_scene(self) -> None:
        """Render currently loaded structure."""
        if self.structure is not None and self.structure.targets:
            coords = self.extract_coordinates()
            coords = self.rotate(coords)
            coords = self.scale(coords)
            coords = self.shift(coords)
            self.coords = coords
        else:
            self.coords = None

        self.render()

    def extract_coordinates(self) -> list[lib.FloatArray2D]:
        """Extract x, y and z coordinates of the loaded structure (no
        rotation). Also finds the scaling factor (from nm to pixels).

        Returns
        -------
        coords : list of lib.FloatArray2D
            Each element contains the x,y,z coordinates of each
            molecular target species in self.structure.
        """
        coords = []
        for target in self.structure.targets:
            x = self.structure.x[target]
            y = self.structure.y[target]
            z = self.structure.z[target]
            coords.append(np.stack((x, y, z)).T)

        # get the approximate max distances between two points
        # (this is not accurate)
        coords_ = np.vstack(coords)  # merge the points from all species
        min_ = coords_.min()
        max_ = coords_.max()
        max_dif = max_ - min_
        factor = STRUCTURE_PREVIEW_SIZE / 2 / STRUCTURE_PREVIEW_SCALING
        if max_dif:  # if non zero
            factor /= max_dif
        self.factor = factor
        return coords

    def rotation(self) -> Rotation:
        """Rotation of the displayed structure."""
        return Rotation.from_euler("zyx", (self.angz, self.angy, self.angx))

    def rotate(self, coords: list[lib.FloatArray2D]) -> list[lib.FloatArray2D]:
        """Rotate coordinates of each molecular target species.

        Parameters
        ----------
        coords : list of lib.FloatArray2D
            Each element contains the coordinates each molecular target
            species loaded.

        Returns
        -------
        coords_rot : list of lib.FloatArray2D
            Rotated coordinates.
        """
        rot = self.rotation()
        coords_rot = [rot.apply(_) for _ in coords]
        return coords_rot

    def scale(self, coords: list[lib.FloatArray2D]) -> list[lib.FloatArray2D]:
        """Scale molecular targets' coordinates from nm to display
        pixels.

        Parameters
        ----------
        coords : list of lib.FloatArray2D
            Each element contains the x,y,z coordinates (in nm) of each
            molecular target species in self.structure.

        Returns
        -------
        coords_scaled : list of lib.FloatArray2D
            Scaled coordinates (in pixels).
        """
        coords_scaled = []
        for coord in coords:
            coord[:, 1] = coord[:, 1] * -1
            coords_scaled.append(coord * self.factor)
        return coords_scaled

    def shift(self, coords: list[lib.FloatArray2D]) -> list[lib.IntArray2D]:
        """Shift x and y coordinates towards self.ORIGIN.

        Parameters
        ----------
        coords : list of lib.FloatArray2D
            Each element contains the coordinates (in pixels) of each
            molecular target species loaded.

        Returns
        -------
        coords_shifted : list of lib.IntArray2D
            Shifted coordinates converted to integers.
        """
        coords_shifted = [_ + self.ORIGIN for _ in coords]
        return [_.astype(int) for _ in coords_shifted]

    def render(self) -> None:
        """Render image into self. By default, a black square is
        rendered if no structure is loaded."""
        image = self.generate_background()
        qimage = QtGui.QImage(
            image.data,
            STRUCTURE_PREVIEW_SIZE,
            STRUCTURE_PREVIEW_SIZE,
            QtGui.QImage.Format.Format_RGB32,
        )
        qimage = self.draw_molecular_targets(qimage)
        qimage = self.draw_title(qimage)
        qimage = self.draw_legend(qimage)
        qimage = self.draw_scalebar(qimage)
        self.qimage = self.draw_rotation(qimage)
        self.setPixmap(QtGui.QPixmap.fromImage(self.qimage))

    def generate_background(self) -> lib.IntArray3D:
        """Generate black background for display."""
        image = np.zeros(
            (STRUCTURE_PREVIEW_SIZE, STRUCTURE_PREVIEW_SIZE, 4), dtype=np.uint8
        )
        image[:, :, 3].fill(255)
        return image

    def draw_molecular_targets(self, image: QtGui.QImage) -> QtGui.QImage:
        """Draw molecular targets (from self.coords) onto image."""
        if self.coords is None:
            return image

        # image = image.copy()
        colors = self.get_colors()
        painter = QtGui.QPainter(image)
        # iterate over all molecular target species
        for coords, target in zip(self.coords, self.structure.targets):
            color = colors[target]
            painter.setBrush(QtGui.QBrush(QtGui.QColor.fromRgb(*color)))
            # iterate over each molecular target
            for x, y, z in coords:
                painter.drawEllipse(
                    QtCore.QPoint(x, y),
                    STRUCTURE_PREVIEW_MOL_SIZE,
                    STRUCTURE_PREVIEW_MOL_SIZE,
                )
        painter.end()
        return image

    def draw_title(self, image: QtGui.QImage) -> QtGui.QImage:
        """Draw title of the loaded structure onto image."""
        if self.structure is None:
            title = "Please load a structure."
        else:
            title = f"Loaded: {self.structure.title}"

        painter = QtGui.QPainter(image)
        painter.setPen(QtGui.QColor("white"))
        font = painter.font()
        font.setPixelSize(18)
        painter.setFont(font)
        painter.drawText(QtCore.QPoint(20, 38), title)
        painter.end()
        return image

    def draw_legend(self, image: QtGui.QImage) -> QtGui.QImage:
        """Draw legend onto image."""
        # make sure that a non-empty structure is loaded
        if (
            self.coords is None
            or not self.structure_tab.show_legend_check.isChecked()
        ):
            return image

        painter = QtGui.QPainter(image)
        font = painter.font()
        font.setPixelSize(18)
        painter.setFont(font)
        x = 20
        dy = 28
        y = STRUCTURE_PREVIEW_SIZE - dy * len(self.structure.targets) + 8
        colors = self.get_colors()
        for target in self.structure.targets:
            color = colors[target]
            painter.setPen(QtGui.QPen(QtGui.QColor.fromRgb(*color)))
            painter.drawText(QtCore.QPoint(x, y), target)
            y += dy
        painter.end()
        return image

    def draw_scalebar(self, image: QtGui.QImage) -> QtGui.QImage | None:
        """Draw scalebar onto image."""
        if (
            self.coords is None
            or not self.structure_tab.show_scalebar_check.isChecked()
            or self.structure.get_all_targets_count() <= 1
        ):
            return image

        # the preview shows STRUCTURE_PREVIEW_SIZE / factor nm
        size_nm = STRUCTURE_PREVIEW_SIZE / self.factor
        return render.draw_scalebar(
            image=image,
            viewport=((0, 0), (size_nm, size_nm)),
            scalebar_length_nm=self.structure_tab.scalebar_length.value(),
            **self.structure_tab.scalebar_options.draw_kwargs(),
        )

    def draw_rotation(self, image: QtGui.QImage) -> QtGui.QImage:
        """Draw a small 3 axes icon that rotates with the molecular,
        targets displayed in the bottom left corner."""
        # the icon shows the rotation of the structure, which is drawn
        # with the y axis pointing up
        return render.draw_rotation(
            image=image,
            ang=self.rotation(),
            axis_center=(-60, 50),
            y_up=True,
        )

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Define the action when mouse is clicked. If left button is
        clicked, the structure starts to be rotated."""
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.rotating = True
            self._rotation.append([event.pos().x(), event.pos().y()])

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """Define the action when mouse is moved. If self.rotating,
        the rotation angles are updated."""
        if self.rotating:
            self._rotation.append([event.pos().x(), event.pos().y()])
            rel_pos_x = self._rotation[-1][0] - self._rotation[-2][0]
            rel_pos_y = self._rotation[-1][1] - self._rotation[-2][1]
            modifiers = QtWidgets.QApplication.keyboardModifiers()
            if modifiers == QtCore.Qt.KeyboardModifier.ControlModifier:
                self.angz += 2 * np.pi * rel_pos_y / STRUCTURE_PREVIEW_SIZE
                self.angy += 2 * np.pi * rel_pos_x / STRUCTURE_PREVIEW_SIZE
            else:
                self.angy += 2 * np.pi * rel_pos_x / STRUCTURE_PREVIEW_SIZE
                self.angx += 2 * np.pi * rel_pos_y / STRUCTURE_PREVIEW_SIZE
            self.update_scene()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """Define the action when mouse is released. If left button is
        released, the rotation stops. If right button is released, a
        new molecular target is added."""
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.rotating = False
            self._rotation = []
            # event.accept()
        elif event.button() == QtCore.Qt.MouseButton.RightButton:
            self.add_molecular_target_mouse(event.pos().x(), event.pos().y())

    def add_molecular_target_mouse(self, x: float, y: float) -> None:
        """Add a new molecular target at a right mouse button click.

        Parameters
        ----------
        x, y : floats
            Display coordinates where the molecular target is added.
        """
        if (
            self.structure is None
            or self.structure_tab.mol_tar_box.content_layout.count() < 15
        ):  # the function will not work if less than two molecular targets
            # have been loaded
            return

        # extract x and y coordinates and shift towards ORIGIN
        x -= self.ORIGIN[0]
        y -= self.ORIGIN[1]
        # scale the values from pixels to nm
        x /= self.factor
        y /= -self.factor

        rot = self.rotation()
        x, y, z = np.around(rot.apply([x, y, 0], inverse=True), 4)

        # add the widgets
        self.structure_tab.add_molecular_target()
        # set the values of x, y, z coordinates
        widgets = [
            self.structure_tab.mol_tar_box.content_layout.itemAt(i).widget()
            for i in range(
                self.structure_tab.mol_tar_box.content_layout.count()
            )
        ]
        for widget in widgets:
            name = widget.objectName()
            if name == f"x{self.structure_tab.n_mol_tar - 1}":
                widget.setValue(x)
            elif name == f"y{self.structure_tab.n_mol_tar - 1}":
                widget.setValue(y)
            elif name == f"z{self.structure_tab.n_mol_tar - 1}":
                widget.setValue(z)
        self.update_scene()

    def get_colors(self) -> dict:
        """Find colors for each molecular target species."""
        if self.structure is None:
            return {}

        # find unique molecular targets
        all_targets = []
        for structure in self.structure_tab.structures:
            for target in structure.targets:
                if target not in all_targets:
                    all_targets.append(target)

        n = len(all_targets)
        n_ = len(STRUCTURE_PREVIEW_COLORS)
        if n > n_:
            colors_rgb = STRUCTURE_PREVIEW_COLORS * (n // n_ + 1)
        else:
            colors_rgb = STRUCTURE_PREVIEW_COLORS

        colors = {target: rgb for target, rgb in zip(all_targets, colors_rgb)}
        return colors


class StructuresTab(lib.Dialog):
    """Tab for creating structures.

    ...

    Attributes
    ----------
    current_structure : str
        Currently chosen structure's title.
    structures : list of spinna.Structure
        List of all structures.
    structures_box : ScrollableGroupBox
        Box with a summary of all structures.
    n_mol_tar : int
        Number of molecular targets in the molecular targets box.
    preview : StructurePreview
        Preview of the currently chosen structure.
    scalebar_length : QtWidgets.QDoubleSpinBox
        Length of the scalebar (nm).
    show_legend_check : QtWidgets.QCheckBox
        Checkbox for showing/hiding legend.
    show_scalebar_check : QtWidgets.QCheckBox
        Checkbox for showing/hiding scalebar.
    """

    DOCS_URL = docs_url("spinna.html#spinna-structures-tab")

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.setAutoFillBackground(True)
        layout = QtWidgets.QGridLayout(self)
        self.setLayout(layout)
        self.window = window

        self.structures = []
        self.current_structure = None
        self.n_mol_tar = 0
        # set while update_mol_tar_box is tearing down/building widgets,
        # so signals fired by setValue/destruction can't re-enter
        # update_current_structure and wipe the structure being built
        self._rebuilding_mol_tar = False

        # PREVIEW
        # the preview box hugs the fixed-size canvas; the spare width
        # goes to the structure/target boxes on the right
        preview_box = QtWidgets.QGroupBox("Preview")
        preview_box.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Maximum,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        layout.addWidget(preview_box, 0, 0, 2, 1)
        preview_layout = QtWidgets.QVBoxLayout(preview_box)
        self.preview = StructurePreview(self)
        preview_layout.addWidget(self.preview)

        # show legend and scalebar
        self.show_legend_check = QtWidgets.QCheckBox("Show legend")
        self.show_legend_check.setToolTip("Show molecular targets' names?")
        self.show_legend_check.setChecked(True)
        self.show_legend_check.stateChanged.connect(self.update_preview)

        self.show_scalebar_check = QtWidgets.QCheckBox("Show scale bar")
        self.show_scalebar_check.setChecked(True)
        self.show_scalebar_check.stateChanged.connect(self.update_preview)
        # the look of the scale bar is shared with Localize
        self.scalebar_options = ScaleBarOptions(
            "SPINNA", "Print scale bar length (structures)", False, parent=self
        )
        self.scalebar_options.changed.connect(self.update_preview)

        length_label = QtWidgets.QLabel("Length (nm):")
        length_label.setToolTip("Scale bar length.")
        self.scalebar_length = QtWidgets.QDoubleSpinBox()
        self.scalebar_length.setDecimals(1)
        self.scalebar_length.setValue(1.0)
        self.scalebar_length.setRange(0.1, 100)
        self.scalebar_length.setSingleStep(0.1)
        self.scalebar_length.valueChanged.connect(self.update_preview)

        display_row = QtWidgets.QHBoxLayout()
        display_row.addWidget(self.show_legend_check)
        display_row.addSpacing(12)
        display_row.addWidget(self.show_scalebar_check)
        display_row.addWidget(self.scalebar_options.settings_button(self))
        display_row.addStretch()
        display_row.addWidget(length_label)
        display_row.addWidget(self.scalebar_length)
        preview_layout.addLayout(display_row)

        reset_rot_button = QtWidgets.QPushButton("Reset rotation")
        reset_rot_button.setIcon(theme.icon("reload"))
        reset_rot_button.setToolTip("Reset rotation angles to 0.")
        reset_rot_button.released.connect(partial(self.update_preview, True))

        save_view_button = QtWidgets.QPushButton("Save view")
        save_view_button.setIcon(theme.icon("export-view"))
        save_view_button.setToolTip("Save current view as an image.")
        save_view_button.released.connect(self.save_preview)

        button_row = QtWidgets.QHBoxLayout()
        button_row.addWidget(lib.HelpButton(self.DOCS_URL))
        button_row.addWidget(reset_rot_button, 1)
        button_row.addWidget(save_view_button, 1)
        preview_layout.addLayout(button_row)
        preview_layout.addStretch()

        # STRUCTURES SUMMARY
        self.structures_box = lib.ScrollableGroupBox("Structures summary")
        layout.addWidget(self.structures_box, 0, 1)

        add_structure_button = QtWidgets.QPushButton("Add a new structure")
        add_structure_button.setIcon(theme.icon("add"))
        add_structure_button.setToolTip("Create a new structure.")
        add_structure_button.released.connect(self.add_structure)
        self.structures_box.layout().addWidget(
            add_structure_button,
            1,
            0,
            1,
            2,
        )

        save_structures_button = QtWidgets.QPushButton("Save all structures")
        save_structures_button.setIcon(theme.icon("save"))
        save_structures_button.setToolTip(
            "Save all designed structures in a .yaml format."
        )
        save_structures_button.released.connect(self.save_structures)
        self.structures_box.layout().addWidget(save_structures_button, 2, 0)

        load_structures_button = QtWidgets.QPushButton("Load structures")
        load_structures_button.setIcon(theme.icon("open"))
        load_structures_button.setToolTip(
            "Load existing structures from a .yaml file."
        )
        load_structures_button.released.connect(self.load_structures)
        self.structures_box.layout().addWidget(load_structures_button, 2, 1)

        # MOLECULAR TARGETS IN THE CURRENT STRCTURE
        self.mol_tar_box = lib.ScrollableGroupBox("Molecular targets")
        layout.addWidget(self.mol_tar_box, 1, 1)
        layout.setColumnStretch(1, 1)
        layout.setRowStretch(0, 1)
        layout.setRowStretch(1, 2)

        label1 = QtWidgets.QLabel("Mol. target")
        label1.setToolTip("Name of each of the molecular target added.")
        self.mol_tar_box.add_widget(label1, 0, 0)
        label2 = QtWidgets.QLabel("x [nm]")
        label2.setToolTip("x coordinate of each molecular target (nm).")
        self.mol_tar_box.add_widget(label2, 0, 1)
        label3 = QtWidgets.QLabel("y [nm]")
        label3.setToolTip("y coordinate of each molecular target (nm).")
        self.mol_tar_box.add_widget(label3, 0, 2)
        label4 = QtWidgets.QLabel("z [nm]")
        label4.setToolTip("z coordinate of each molecular target (nm).")
        self.mol_tar_box.add_widget(label4, 0, 3)
        label5 = QtWidgets.QLabel("Delete")
        label5.setToolTip("Delete the molecular target.")
        self.mol_tar_box.add_widget(label5, 0, 4)

        add_mol_tar_button = QtWidgets.QPushButton("Add a molecular target")
        add_mol_tar_button.setIcon(theme.icon("add"))
        add_mol_tar_button.setToolTip(
            "Add a new molecular target to the current structure."
        )
        add_mol_tar_button.released.connect(self.add_molecular_target)
        self.mol_tar_box.layout().addWidget(add_mol_tar_button, 1, 0, 1, 2)

    def update_preview(self, reset_angles: bool = False) -> None:
        """Update information for rendering in self.preview."""
        self.update_current_structure()
        self.preview.structure = self.find_structure_by_title(
            self.current_structure
        )
        if isinstance(reset_angles, bool) and reset_angles:
            self.preview.angx = 0
            self.preview.angy = 0
            self.preview.angz = 0
        self.preview.update_scene()

    def add_structure(self) -> None:
        """Add a new structure as the attribute and the corresponding
        widgets."""
        structure_title, ok = QtWidgets.QInputDialog.getText(
            self,
            "",
            "Enter structure's title:",
            QtWidgets.QLineEdit.EchoMode.Normal,
            f"structure_{len(self.structures) + 1}",
        )
        if ok:
            if any([structure_title == _.title for _ in self.structures]):
                QtWidgets.QMessageBox.warning(
                    self, "Warning", "Structure title already taken."
                )
                return

            # if the title is correct, save the current and add the new
            # structure
            self.update_current_structure()
            structure = spinna.Structure(title=structure_title)
            self.structures.append(structure)
            self.update_structure_box()
            self.current_structure = structure_title
            self.update_mol_tar_box()
            self.update_preview(reset_angles=True)

    def update_structure_box(self) -> None:
        """Remove all widgets from the structures' box and adds the
        currently loaded structures (from self.structures)."""
        self.structures_box.remove_all_widgets()
        for i in range(len(self.structures)):
            row_count = self.structures_box.content_layout.rowCount()
            title = self.structures[i].title
            structure_button = QtWidgets.QPushButton(title)
            structure_button.released.connect(
                partial(self.on_structure_clicked, title)
            )
            self.structures_box.add_widget(structure_button, row_count, 0)

            delete_button = QtWidgets.QPushButton("Delete")
            delete_button.setIcon(theme.icon("delete"))
            delete_button.released.connect(
                partial(self.on_structure_deleted, title)
            )
            self.structures_box.add_widget(delete_button, row_count, 1)

    def update_current_structure(self) -> None:
        """Save info about the current structure."""
        if not self.structures or self._rebuilding_mol_tar:
            return

        structure = self.find_structure_by_title(self.current_structure)
        structure.restart()

        # iterate over all widgets with molecular targets info
        widgets = [
            self.mol_tar_box.content_layout.itemAt(i).widget()
            for i in range(self.mol_tar_box.content_layout.count())
        ]
        targets = []
        xs = []
        ys = []
        zs = []
        for widget in widgets:
            if isinstance(widget, QtWidgets.QLabel):
                continue

            if "target" in widget.objectName():
                targets.append(widget.text())
            elif "x" in widget.objectName():
                xs.append(widget.value())
            elif "y" in widget.objectName():
                ys.append(widget.value())
            elif "z" in widget.objectName():
                zs.append(widget.value())

        for target, x, y, z in zip(targets, xs, ys, zs):
            structure.define_coordinates(target, [x], [y], [z])

    def on_structure_clicked(self, title: str) -> None:
        """Change focus onto the clicked structure."""
        # save the changes to the current structure
        self.update_current_structure()
        # change to the new structure
        self.current_structure = title
        self.update_mol_tar_box()
        self.update_preview(reset_angles=True)

    def on_structure_deleted(self, title: str) -> None:
        """Delete the given structure."""
        structure = self.find_structure_by_title(title)
        self.structures.remove(structure)
        self.update_structure_box()
        if title == self.current_structure:
            if self.structures:
                self.current_structure = self.structures[0].title
            else:
                self.current_structure = None
        self.update_mol_tar_box()
        self.update_preview(reset_angles=True)

    def save_structures(self) -> None:
        """Save current structures as a .yaml file."""
        self.update_current_structure()  # in case it was not saved yet
        path, _ = lib.get_save_filename_ext_dialog(
            self,
            "Save structures",
            directory=self.window.pwd,
            filter="*.yaml",
        )
        if path:
            self.window.pwd = os.path.dirname(path)
            info = []
            for structure in self.structures:
                info.append(structure.get_info())
            io.save_info(path, info)

    def load_structures(self) -> None:
        """Load structures from in a .yaml file."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load structures",
            directory=self.window.pwd,
            filter="*.yaml",
        )
        if path:
            self.window.pwd = os.path.dirname(path)
            try:
                structures, _ = io.load_structures(path)
            except SPINNA_LOAD_ERRORS as error:
                lib.show_load_error(self, path, error)
                return
            titles = [structure.title for structure in self.structures]
            self.structures.extend(structures)
            # structures are selected and deleted by their titles, so
            # only the first of several with one title can be edited
            duplicates = []
            for structure in structures:
                if structure.title in titles:
                    if structure.title not in duplicates:
                        duplicates.append(structure.title)
                titles.append(structure.title)
            if duplicates:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Duplicate structure titles",
                    "More than one structure is titled "
                    f"{', '.join(duplicates)}. Only the first one of each "
                    "title can be selected, edited or deleted; rename the "
                    "others in the file to tell them apart.",
                )

            self.current_structure = self.structures[0].title
            self.update_structure_box()
            self.update_mol_tar_box()
            self.update_preview(reset_angles=True)

    def find_structure_by_title(self, title: str) -> spinna.Structure | None:
        """Return the structure with the given title."""
        if title is None:
            return None
        for structure in self.structures:
            if title == structure.title:
                return structure

    def add_molecular_target(self) -> None:
        """Add a new molecular target to the current structure."""
        if self.current_structure is None:
            text = (
                "No structure has been selected. Please click on one of the"
                " structures above or add a new structure."
            )
            QtWidgets.QMessageBox.information(self, "Warning", text)
            return

        # extract the name of the last added molecular target
        count = self.mol_tar_box.content_layout.count()
        if count == 5:
            name = "target"
        else:
            name = (
                self.mol_tar_box.content_layout.itemAt(count - 5)
                .widget()
                .text()
            )

        name_widget = QtWidgets.QLineEdit(objectName=f"target{self.n_mol_tar}")
        name_widget.setText(name)
        name_widget.editingFinished.connect(self.update_preview)
        x_widget = QtWidgets.QDoubleSpinBox(objectName=f"x{self.n_mol_tar}")
        y_widget = QtWidgets.QDoubleSpinBox(objectName=f"y{self.n_mol_tar}")
        z_widget = QtWidgets.QDoubleSpinBox(objectName=f"z{self.n_mol_tar}")
        for spinbox in (x_widget, y_widget, z_widget):
            spinbox.setRange(-1000, 1000)
            spinbox.setDecimals(2)
            spinbox.setSingleStep(0.1)
            spinbox.setKeyboardTracking(True)
            spinbox.setValue(0)
            spinbox.valueChanged.connect(self.update_preview)
        delete_button = QtWidgets.QPushButton(
            "x", objectName=f"del{self.n_mol_tar}"
        )
        _icon_only(delete_button, "delete", "Delete")
        delete_button.released.connect(
            partial(self.delete_molecular_target, delete_button.objectName())
        )

        # add the widgets
        rowcount = self.mol_tar_box.content_layout.rowCount()
        self.mol_tar_box.add_widget(name_widget, rowcount, 0)
        self.mol_tar_box.add_widget(x_widget, rowcount, 1)
        self.mol_tar_box.add_widget(y_widget, rowcount, 2)
        self.mol_tar_box.add_widget(z_widget, rowcount, 3)
        self.mol_tar_box.add_widget(delete_button, rowcount, 4)

        self.n_mol_tar += 1
        self.update_preview()

    def delete_molecular_target(self, name: str) -> None:
        """Delete the widgets in the molecular targets box corresponding
        to the chosen molecular target."""
        name = name[3:]  # extract the number after 'del'
        widgets = [
            self.mol_tar_box.content_layout.itemAt(i).widget()
            for i in range(self.mol_tar_box.content_layout.count())
        ]
        row = int(name)
        for widget in widgets:
            if widget.objectName():  # skip labels
                base, num = split_name(widget.objectName())
                if num == row:  # delete the widget if the same row
                    # removing it from the layout alone leaves it drawn
                    # in the box
                    self.mol_tar_box.content_layout.removeWidget(widget)
                    widget.setParent(None)
                    widget.deleteLater()
                elif num > row:  # if the widget below, lower the object name
                    widget.setObjectName(f"{base}{num - 1}")
                    # if this is delete button, connect it to a new function
                    if base == "del":
                        widget.released.disconnect()
                        widget.released.connect(
                            partial(
                                self.delete_molecular_target,
                                f"del{num - 1}",
                            )
                        )
        self.n_mol_tar -= 1
        self.update_preview()

    def update_mol_tar_box(self) -> None:
        """Delete widgets from the molecular targets box and load the
        widgets corresponding to the currently loaded structure."""
        self._rebuilding_mol_tar = True
        try:
            if self.mol_tar_box.content_layout.count() > 5:
                self.mol_tar_box.remove_all_widgets(keep_labels=True)
                self.n_mol_tar = 0

            if not self.structures:
                return

            structure = deepcopy(
                self.find_structure_by_title(self.current_structure)
            )
            for target in structure.targets:
                for x, y, z in zip(
                    structure.x[target],
                    structure.y[target],
                    structure.z[target],
                ):
                    row = self.mol_tar_box.content_layout.rowCount()
                    name_widget = QtWidgets.QLineEdit(
                        objectName=f"target{self.n_mol_tar}"
                    )
                    name_widget.setText(target)
                    name_widget.editingFinished.connect(self.update_preview)
                    x_widget = QtWidgets.QDoubleSpinBox(
                        objectName=f"x{self.n_mol_tar}"
                    )
                    y_widget = QtWidgets.QDoubleSpinBox(
                        objectName=f"y{self.n_mol_tar}"
                    )
                    z_widget = QtWidgets.QDoubleSpinBox(
                        objectName=f"z{self.n_mol_tar}"
                    )
                    for spinbox in (x_widget, y_widget, z_widget):
                        spinbox.setRange(-1000, 1000)
                        spinbox.setDecimals(2)
                        spinbox.setSingleStep(0.1)
                        spinbox.setKeyboardTracking(True)
                        spinbox.valueChanged.connect(self.update_preview)
                    # set value now when negative values are allowed
                    x_widget.setValue(x)
                    y_widget.setValue(y)
                    z_widget.setValue(z)
                    delete_button = QtWidgets.QPushButton(
                        "x", objectName=f"del{self.n_mol_tar}"
                    )
                    _icon_only(delete_button, "delete", "Delete")
                    delete_button.released.connect(
                        partial(
                            self.delete_molecular_target,
                            delete_button.objectName(),
                        )
                    )

                    self.mol_tar_box.add_widget(name_widget, row, 0)
                    self.mol_tar_box.add_widget(x_widget, row, 1)
                    self.mol_tar_box.add_widget(y_widget, row, 2)
                    self.mol_tar_box.add_widget(z_widget, row, 3)
                    self.mol_tar_box.add_widget(delete_button, row, 4)

                    self.n_mol_tar += 1
        finally:
            self._rebuilding_mol_tar = False

    def save_preview(self) -> None:
        """Save current preview."""
        path, _ = lib.get_save_filename_ext_dialog(
            self,
            "Save current view",
            directory=self.window.pwd,
            filter="*.png;;*.tif",
        )
        if path:
            self.window.pwd = os.path.dirname(path)
            # with the text sizes exports always had
            with theme.unscaled_text():
                self.preview.render()
                self.preview.qimage.save(path)
            self.preview.render()


class GenerateSearchSpaceDialog(lib.Dialog):
    """Input dialog to get the parameters for generating numbers of
    structures (stoichiometries) for SPINNA fitting.

    ...

    Attributes
    ----------
    buttons : QtWidgets.QDialogButtonBox
        Buttons for accepting or rejecting the input.
    n_sim_spin : QtWidgets.QSpinBox
        Number of simulation repeats.
    granularity_spin : QtWidgets.QSpinBox
        Granularity. Controls how many proportions combinations of
        structures are tested.
    save_check : QtWidgets.QCheckBox
        Checkbox for saving the results as a .csv file.
    """

    def __init__(self, sim_tab: QtWidgets.QWidget) -> None:
        super().__init__(sim_tab)
        self.setWindowTitle("Enter parameters")
        vbox = QtWidgets.QVBoxLayout(self)
        layout = QtWidgets.QFormLayout()
        vbox.addLayout(layout)

        self.n_sim_spin = QtWidgets.QSpinBox()
        self.n_sim_spin.setRange(1, 999_999)
        if sim_tab.n_sim_fit is None:
            self.n_sim_spin.setValue(10)
        else:
            self.n_sim_spin.setValue(sim_tab.n_sim_fit)
        n_sim_label = QtWidgets.QLabel("# simulations:")
        n_sim_label.setToolTip("Number of simulations per stoichiometry.")
        layout.addRow(n_sim_label, self.n_sim_spin)

        self.granularity_spin = QtWidgets.QSpinBox()
        self.granularity_spin.setRange(0, 50_000)
        if sim_tab.granularity is None:
            self.granularity_spin.setValue(21)
        else:
            self.granularity_spin.setValue(sim_tab.granularity)
        granularity_label = QtWidgets.QLabel("Granularity:")
        granularity_label.setToolTip(
            "Controls how many proportions combinations of structures are "
            "tested. The higher the number the more combinations are tested."
        )
        layout.addRow(granularity_label, self.granularity_spin)
        self.save_check = QtWidgets.QCheckBox("Save as .csv")
        self.save_check.setToolTip(
            "Save the resulting search space as a .csv file?"
        )
        self.save_check.setChecked(False)
        layout.addRow(self.save_check, QtWidgets.QLabel(" "))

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
    def getParams(parent: QtWidgets.QWidget) -> list:
        """Create the dialog and returns the number of simulations,
        granularity and check if the results are to be saved."""
        dialog = GenerateSearchSpaceDialog(parent)
        result = dialog.exec()
        return [
            int(dialog.n_sim_spin.value()),
            int(dialog.granularity_spin.value()),
            dialog.save_check.isChecked(),
            result == QtWidgets.QDialog.DialogCode.Accepted,
        ]


class CompareModelsDialog(lib.Dialog):
    """Dialog for comparing different models (lists of structures)
    and label uncertainties. Useful for fine-tuning and exploring the
    model structures.

    ...

    Attributes
    ----------
    buttons : QtWidgets.QDialogButtonBox
        Buttons for accepting or rejecting the input.
    label_unc_checkbox : QtWidgets.QCheckBox
        Checkbox for enabling/disabling label uncertainties.
    label_unc_from_spins : dict
        Spin boxes for setting the lower bounds of label uncertainties.
    label_unc_to_spins : dict
        Spin boxes for setting the upper bounds of label uncertainties.
    label_unc_step_spins : dict
        Spin boxes for setting the step of label uncertainties.
    models : list of spinna.Structure
        List of all models.
    models_box : ScrollableGroupBox
        Box with a summary of all models.
    model_buttons : list of QtWidgets.QPushButton
        Buttons for removing the models.
    model_paths : list of str
        Paths to the models.
    save_fit_scores : QtWidgets.QCheckBox
        Checkbox for saving the fit scores.
    sim_tab : SimulationsTab
        Simulation tab, parent widget.
    targets : list of str
        Names of the molecular targets in the models.
    """

    def __init__(self, sim_tab: SimulationsTab, targets: list[str]) -> None:
        super().__init__(sim_tab)
        self.setWindowTitle("Compare models")
        self.setModal(True)
        self.sim_tab = sim_tab
        self.targets = targets
        self.models = []
        self.model_buttons = []
        self.model_paths = []
        layout = QtWidgets.QVBoxLayout(self)
        self.setLayout(layout)

        # LABEL UNCERTAINTIES
        label_unc_layout = QtWidgets.QGridLayout()
        layout.addLayout(label_unc_layout)
        self.label_unc_checkbox = QtWidgets.QCheckBox("Label uncertainties")
        self.label_unc_checkbox.setToolTip(
            "Find best fitting label uncertainties?"
        )
        self.label_unc_checkbox.setChecked(False)
        self.label_unc_checkbox.toggled.connect(self.on_label_unc_toggled)
        label_unc_layout.addWidget(self.label_unc_checkbox, 0, 0, 1, 6)
        # from, to, step
        t_label = QtWidgets.QLabel("Target")
        t_label.setToolTip("Name of the molecular target.")
        label_unc_layout.addWidget(t_label, 1, 0)
        f_label = QtWidgets.QLabel("From")
        f_label.setToolTip("Lower bound of label uncertainty (nm).")
        label_unc_layout.addWidget(f_label, 1, 1)
        to_label = QtWidgets.QLabel("To")
        to_label.setToolTip("Upper bound of label uncertainty (nm).")
        label_unc_layout.addWidget(to_label, 1, 2)
        s_label = QtWidgets.QLabel("Step")
        s_label.setToolTip("Iteration step of label uncertainty (nm).")
        label_unc_layout.addWidget(s_label, 1, 3)
        self.label_unc_from_spins = {}
        self.label_unc_to_spins = {}
        self.label_unc_step_spins = {}
        for target in targets:
            label_unc_from_spin = QtWidgets.QDoubleSpinBox()
            label_unc_from_spin.setRange(0, 20)
            label_unc_from_spin.setDecimals(2)
            label_unc_from_spin.setSingleStep(0.1)
            label_unc_from_spin.setValue(3)
            label_unc_to_spin = QtWidgets.QDoubleSpinBox()
            label_unc_to_spin.setRange(0, 20)
            label_unc_to_spin.setDecimals(2)
            label_unc_to_spin.setSingleStep(0.1)
            label_unc_to_spin.setValue(8)
            label_unc_step_spin = QtWidgets.QDoubleSpinBox()
            label_unc_step_spin.setRange(0.1, 10)
            label_unc_step_spin.setDecimals(2)
            label_unc_step_spin.setSingleStep(0.1)
            label_unc_step_spin.setValue(1.0)
            label_unc_from_spin.setEnabled(False)
            label_unc_to_spin.setEnabled(False)
            label_unc_step_spin.setEnabled(False)
            self.label_unc_from_spins[target] = label_unc_from_spin
            self.label_unc_to_spins[target] = label_unc_to_spin
            self.label_unc_step_spins[target] = label_unc_step_spin
            label_unc_layout.addWidget(
                QtWidgets.QLabel(target), 2 + targets.index(target), 0
            )
            label_unc_layout.addWidget(
                label_unc_from_spin, 2 + targets.index(target), 1
            )
            label_unc_layout.addWidget(
                label_unc_to_spin, 2 + targets.index(target), 2
            )
            label_unc_layout.addWidget(
                label_unc_step_spin, 2 + targets.index(target), 3
            )

        # models
        self.models_box = lib.ScrollableGroupBox("Models (click to remove)")
        self.models_box.setMinimumHeight(250)
        layout.addWidget(self.models_box)
        add_model_button = QtWidgets.QPushButton("Add a model")
        add_model_button.setIcon(theme.icon("add"))
        add_model_button.setToolTip("Add a new model (list of structures).")
        add_model_button.setStyleSheet("font-weight : bold")
        add_model_button.released.connect(self.on_add_model)
        self.models_box.add_widget(add_model_button, 0, 0)

        # save fit scores
        self.save_fit_scores = QtWidgets.QCheckBox("Save fit scores")
        self.save_fit_scores.setToolTip("Save the fit scores for each model?")
        self.save_fit_scores.setChecked(False)
        layout.addWidget(self.save_fit_scores)

        # cancel/accept buttons
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )
        layout.addWidget(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    @staticmethod
    def getParams(
        parent: QtWidgets.QWidget,
        targets: list[str],
    ) -> tuple[list[dict], list[str], dict[str, lib.FloatArray1D], bool, bool]:
        dialog = CompareModelsDialog(parent, targets)
        result = dialog.exec()
        label_unc = {}
        if dialog.label_unc_checkbox.isChecked():
            for target in targets:
                label_unc[target] = np.arange(
                    dialog.label_unc_from_spins[target].value(),
                    dialog.label_unc_to_spins[target].value() + 0.01,
                    dialog.label_unc_step_spins[target].value(),
                )
        else:
            for target, spin in zip(targets, parent.label_unc_spins):
                label_unc[target] = [spin.value()]
        return (
            dialog.models,
            [os.path.basename(path) for path in dialog.model_paths],
            label_unc,
            dialog.save_fit_scores.isChecked(),
            result == QtWidgets.QDialog.DialogCode.Accepted,
        )

    def on_label_unc_toggled(self, state: bool) -> None:
        """Enable/disable the label uncertainties spin boxes."""
        for target in self.targets:
            self.label_unc_from_spins[target].setEnabled(state)
            self.label_unc_to_spins[target].setEnabled(state)
            self.label_unc_step_spins[target].setEnabled(state)

    def on_add_model(self) -> None:
        """Add a new model (list of structures) to the dialog."""
        paths, ext = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Choose model(s)",
            directory=self.sim_tab.window.pwd,
            filter="*.yaml",
        )
        if not paths:
            return
        self.sim_tab.window.pwd = os.path.dirname(paths[0])
        for path in paths:
            try:
                structures, targets = io.load_structures(path)
            except SPINNA_LOAD_ERRORS as error:
                lib.show_load_error(self, path, error)
                return
            # check that the loaded targets match the exp. data's targets
            if not set(targets) == set(self.sim_tab.targets):
                QtWidgets.QMessageBox.warning(
                    self,
                    "Warning",
                    (
                        f"Loaded model {path} does not contain all molecular"
                        " targets as specified before."
                    ),
                )
                return

            # add to the models box
            model_button = QtWidgets.QPushButton(
                os.path.splitext(os.path.basename(path))[0]
            )
            model_button.setToolTip(f"{path}\nClick to remove this model.")
            model_button.released.connect(partial(self.on_model_clicked, path))
            self.models_box.add_widget(
                model_button, self.models_box.content_layout.rowCount(), 0
            )

            # add attributes
            self.models.append(structures)
            self.model_paths.append(path)
            self.model_buttons.append(model_button)

    def on_model_clicked(self, path: str) -> None:
        """Remove the model from the dialog (model box) and the
        dialog's attributes."""
        index = self.model_paths.index(path)
        self.models_box.content_layout.removeWidget(self.model_buttons[index])
        self.model_buttons[index].setParent(None)
        del self.models[index]
        del self.model_paths[index]
        del self.model_buttons[index]


class FitLEDialog(lib.Dialog):
    """Dialog to set up a labeling-efficiency (LE) fit.

    Lets the user optionally fit the per-target label uncertainty and the
    heterodimer distance. Both knobs default to a single fixed value (the
    user's current spin-box value for label uncertainty, a manual entry
    for distance); ticking the corresponding checkbox switches the input
    to a From / To / Step grid.
    """

    def __init__(self, sim_tab: SimulationsTab) -> None:
        super().__init__(sim_tab)
        self.setWindowTitle("Fit labeling efficiency")
        self.setModal(True)
        self.sim_tab = sim_tab
        self.targets = list(sim_tab.targets)
        layout = QtWidgets.QVBoxLayout(self)
        self.setLayout(layout)

        # LABEL UNCERTAINTY
        label_unc_layout = QtWidgets.QGridLayout()
        layout.addLayout(label_unc_layout)
        self.label_unc_checkbox = QtWidgets.QCheckBox("Fit label uncertainty")
        self.label_unc_checkbox.setToolTip(
            "Search for the best fitting label uncertainty per target?\n"
            "When unchecked, the current values from the Simulations tab"
            " are used."
        )
        self.label_unc_checkbox.setChecked(False)
        self.label_unc_checkbox.toggled.connect(self.on_label_unc_toggled)
        label_unc_layout.addWidget(self.label_unc_checkbox, 0, 0, 1, 4)
        t_label = QtWidgets.QLabel("Target")
        t_label.setToolTip("Name of the molecular target.")
        label_unc_layout.addWidget(t_label, 1, 0)
        f_label = QtWidgets.QLabel("From")
        f_label.setToolTip("Lower bound of label uncertainty (nm).")
        label_unc_layout.addWidget(f_label, 1, 1)
        to_label = QtWidgets.QLabel("To")
        to_label.setToolTip("Upper bound of label uncertainty (nm).")
        label_unc_layout.addWidget(to_label, 1, 2)
        s_label = QtWidgets.QLabel("Step")
        s_label.setToolTip("Iteration step of label uncertainty (nm).")
        label_unc_layout.addWidget(s_label, 1, 3)
        self.label_unc_from_spins = {}
        self.label_unc_to_spins = {}
        self.label_unc_step_spins = {}
        for i, target in enumerate(self.targets):
            from_spin = QtWidgets.QDoubleSpinBox()
            from_spin.setRange(0, 20)
            from_spin.setDecimals(2)
            from_spin.setSingleStep(0.1)
            from_spin.setValue(3)
            to_spin = QtWidgets.QDoubleSpinBox()
            to_spin.setRange(0, 20)
            to_spin.setDecimals(2)
            to_spin.setSingleStep(0.1)
            to_spin.setValue(8)
            step_spin = QtWidgets.QDoubleSpinBox()
            step_spin.setRange(0.1, 10)
            step_spin.setDecimals(2)
            step_spin.setSingleStep(0.1)
            step_spin.setValue(1.0)
            for spin in (from_spin, to_spin, step_spin):
                spin.setEnabled(False)
                spin.valueChanged.connect(self._update_rounds_preview)
            self.label_unc_from_spins[target] = from_spin
            self.label_unc_to_spins[target] = to_spin
            self.label_unc_step_spins[target] = step_spin
            label_unc_layout.addWidget(QtWidgets.QLabel(target), 2 + i, 0)
            label_unc_layout.addWidget(from_spin, 2 + i, 1)
            label_unc_layout.addWidget(to_spin, 2 + i, 2)
            label_unc_layout.addWidget(step_spin, 2 + i, 3)

        # HETERODIMER DISTANCE
        distance_layout = QtWidgets.QGridLayout()
        layout.addLayout(distance_layout)
        self.distance_checkbox = QtWidgets.QCheckBox(
            "Fit heterodimer distance"
        )
        self.distance_checkbox.setToolTip(
            "Search for the best fitting heterodimer distance?\n"
            "When unchecked, a single fixed distance is used."
        )
        self.distance_checkbox.setChecked(False)
        self.distance_checkbox.toggled.connect(self.on_distance_toggled)
        distance_layout.addWidget(self.distance_checkbox, 0, 0, 1, 4)

        # single fixed-distance spin (active when checkbox is unchecked)
        fixed_label = QtWidgets.QLabel("Distance (nm):")
        fixed_label.setToolTip("Fixed heterodimer distance (nm).")
        distance_layout.addWidget(fixed_label, 1, 0)
        self.distance_fixed_spin = QtWidgets.QDoubleSpinBox()
        self.distance_fixed_spin.setRange(0.1, 200)
        self.distance_fixed_spin.setDecimals(2)
        self.distance_fixed_spin.setSingleStep(0.5)
        self.distance_fixed_spin.setValue(sim_tab.get_heterodimer_distance())
        distance_layout.addWidget(self.distance_fixed_spin, 1, 1, 1, 3)

        # from / to / step (active when checkbox is checked)
        distance_layout.addWidget(QtWidgets.QLabel("From"), 2, 1)
        distance_layout.addWidget(QtWidgets.QLabel("To"), 2, 2)
        distance_layout.addWidget(QtWidgets.QLabel("Step"), 2, 3)
        distance_layout.addWidget(QtWidgets.QLabel("Range (nm):"), 3, 0)
        self.distance_from_spin = QtWidgets.QDoubleSpinBox()
        self.distance_from_spin.setRange(0.1, 200)
        self.distance_from_spin.setDecimals(2)
        self.distance_from_spin.setSingleStep(0.5)
        self.distance_from_spin.setValue(5.0)
        self.distance_to_spin = QtWidgets.QDoubleSpinBox()
        self.distance_to_spin.setRange(0.1, 200)
        self.distance_to_spin.setDecimals(2)
        self.distance_to_spin.setSingleStep(0.5)
        self.distance_to_spin.setValue(25.0)
        self.distance_step_spin = QtWidgets.QDoubleSpinBox()
        self.distance_step_spin.setRange(0.1, 50)
        self.distance_step_spin.setDecimals(2)
        self.distance_step_spin.setSingleStep(0.5)
        self.distance_step_spin.setValue(5.0)
        for spin in (
            self.distance_from_spin,
            self.distance_to_spin,
            self.distance_step_spin,
        ):
            spin.setEnabled(False)
            spin.valueChanged.connect(self._update_rounds_preview)
        distance_layout.addWidget(self.distance_from_spin, 3, 1)
        distance_layout.addWidget(self.distance_to_spin, 3, 2)
        distance_layout.addWidget(self.distance_step_spin, 3, 3)

        # SAVE FIT SCORES
        self.save_fit_scores = QtWidgets.QCheckBox("Save fit scores")
        self.save_fit_scores.setToolTip("Save the fit scores per model?")
        self.save_fit_scores.setChecked(False)
        layout.addWidget(self.save_fit_scores)

        # ROUNDS PREVIEW
        self.rounds_label = QtWidgets.QLabel()
        self.rounds_label.setToolTip(
            "Number of SPINNA fitting rounds that will be executed, "
            "roughly one per label uncertainty/dimer distance."
        )
        layout.addWidget(self.rounds_label)
        self._update_rounds_preview()

        # OK / CANCEL
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )
        layout.addWidget(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    def on_label_unc_toggled(self, state: bool) -> None:
        for target in self.targets:
            self.label_unc_from_spins[target].setEnabled(state)
            self.label_unc_to_spins[target].setEnabled(state)
            self.label_unc_step_spins[target].setEnabled(state)
        self._update_rounds_preview()

    def on_distance_toggled(self, state: bool) -> None:
        self.distance_fixed_spin.setEnabled(not state)
        self.distance_from_spin.setEnabled(state)
        self.distance_to_spin.setEnabled(state)
        self.distance_step_spin.setEnabled(state)
        self._update_rounds_preview()

    def _compute_distances(self) -> lib.FloatArray1D:
        if self.distance_checkbox.isChecked():
            return np.arange(
                self.distance_from_spin.value(),
                self.distance_to_spin.value() + 0.01,
                self.distance_step_spin.value(),
            )
        return np.array([self.distance_fixed_spin.value()])

    def _compute_label_unc(self) -> dict:
        label_unc = {}
        if self.label_unc_checkbox.isChecked():
            for target in self.targets:
                label_unc[target] = np.arange(
                    self.label_unc_from_spins[target].value(),
                    self.label_unc_to_spins[target].value() + 0.01,
                    self.label_unc_step_spins[target].value(),
                )
        else:
            for target, spin in zip(
                self.targets, self.sim_tab.label_unc_spins
            ):
                label_unc[target] = [spin.value()]
        return label_unc

    def _update_rounds_preview(self) -> None:
        try:
            distances = self._compute_distances()
            label_unc = self._compute_label_unc()
        except Exception:
            self.rounds_label.setText("Estimated SPINNA rounds: ?")
            return
        n_models = len(distances)
        total = n_models  # final comparison
        for target in self.targets:
            if len(label_unc[target]) > 1:
                total += len(label_unc[target]) * n_models
        self.rounds_label.setText(f"Estimated SPINNA rounds: {total}")

    @staticmethod
    def getParams(
        parent: QtWidgets.QWidget,
        sim_tab: SimulationsTab,
    ) -> tuple[lib.FloatArray1D, dict, str, bool]:
        dialog = FitLEDialog(sim_tab)
        result = dialog.exec()
        accepted = result == QtWidgets.QDialog.DialogCode.Accepted
        distances = dialog._compute_distances()
        label_unc = dialog._compute_label_unc()
        savedir = ""
        if accepted and dialog.save_fit_scores.isChecked():
            savedir = QtWidgets.QFileDialog.getExistingDirectory(
                parent,
                "Choose folder to save scores",
                os.path.dirname(sim_tab.structures_path or ""),
            )
            # no folder, no fit, as in Compare models
            if not savedir:
                accepted = False
        return distances, label_unc, savedir, accepted


def _batch_column_reference() -> list[tuple[str, list[tuple[str, str]]]]:
    """Columns of a batch analysis parameters file, parsed from the
    docstring of ``picasso.spinna.batch_analysis`` so that the GUI shows
    the same reference as ``picasso spinna --columns``.

    Returns
    -------
    groups : list of (str, list of (str, str))
        Title of each group of columns and its ``(column, description)``
        pairs.
    """
    groups: list[tuple[str, list[tuple[str, str]]]] = [("Required", [])]
    titles = {
        "For a homogeneous": "Homogeneous distribution (no masks)",
        "For a heterogeneous": "Heterogeneous distribution (masks)",
        "Optional columns": "Optional",
    }
    doc = inspect.getdoc(spinna.batch_analysis)
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped.startswith("The result files") or stripped == "Parameters":
            break
        title = next(
            (t for k, t in titles.items() if line.startswith(k)), None
        )
        if title is not None:
            groups.append((title, []))
        elif line.startswith("- ") and " : " in line:
            name, description = line[2:].split(" : ", 1)
            name = name.replace('"', "").strip()
            groups[-1][1].append((name, description.strip()))
        elif line.startswith("    ") and groups[-1][1] and stripped:
            name, description = groups[-1][1][-1]
            groups[-1][1][-1] = (name, f"{description} {stripped}")
        elif not stripped and groups[-1][1]:
            # a blank line ends the description of the last column
            groups[-1][1].append(("", ""))
    return [(t, [c for c in cols if c[0]]) for t, cols in groups if cols]


class BatchAnalysisDialog(lib.Dialog):
    """Help with SPINNA batch analysis: the columns of the parameters
    file, a template from the current settings and running the file.

    ...

    Attributes
    ----------
    reference : QtWidgets.QTextBrowser
        Column reference of the parameters file.
    run_requested : bool
        True if the user clicked *Run...*.
    """

    def __init__(self, sim_tab: SimulationsTab) -> None:
        super().__init__(sim_tab)
        self.sim_tab = sim_tab
        self.run_requested = False
        self.setWindowTitle("Batch analysis")
        self.resize(720, 560)
        layout = QtWidgets.QVBoxLayout(self)

        intro = QtWidgets.QLabel(
            "Each row of the parameters file (.csv) is one SPINNA run."
            " Save a template from the current settings, then add or"
            " edit rows, for example, in a spreadsheet editor. The"
            " results are saved in a new folder next to the file. Bootstrap"
            " and multiprocessing are taken from the Simulate tab."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.reference = QtWidgets.QTextBrowser()
        self.reference.setOpenLinks(False)
        self.reference.setHtml(self.reference_html(sim_tab.targets))
        layout.addWidget(self.reference)

        buttons = QtWidgets.QHBoxLayout()
        layout.addLayout(buttons)
        template_button = QtWidgets.QPushButton("Save template...")
        template_button.setIcon(theme.icon("save"))
        template_button.setToolTip(
            "Save a parameters file with one row from the current"
            " settings\nof the Simulate tab (structures, data, masks,"
            " search space\nand plot settings)."
        )
        template_button.released.connect(sim_tab.save_batch_template)
        buttons.addWidget(template_button)
        help_button = QtWidgets.QPushButton("Documentation")
        help_button.setIcon(theme.icon("help"))
        help_button.released.connect(
            lambda: QtGui.QDesktopServices.openUrl(
                QtCore.QUrl(docs_url("spinna.html#spinna-batch-columns"))
            )
        )
        buttons.addWidget(help_button)
        buttons.addStretch()
        run_button = QtWidgets.QPushButton("Run...")
        run_button.setIcon(theme.icon("fit"))
        run_button.setToolTip("Choose a parameters file (.csv) and run it.")
        run_button.released.connect(self.on_run)
        buttons.addWidget(run_button)
        close_button = QtWidgets.QPushButton("Close")
        close_button.released.connect(self.reject)
        buttons.addWidget(close_button)

    @staticmethod
    def reference_html(targets: list[str]) -> str:
        """Column reference as HTML; TARGET is explained with the names
        of the loaded ``targets``."""
        if targets:
            examples = ", ".join(f"<code>exp_data_{t}</code>" for t in targets)
            note = f"For the loaded structures: {examples}."
        else:
            note = "For example, <code>exp_data_EGFR</code>."
        parts = [
            "<p><code>TARGET</code> stands for the name of each molecular"
            f" target. {note} Paths can be relative to the folder of the"
            " .csv file.</p>"
        ]
        for title, columns in _batch_column_reference():
            parts.append(f"<h4>{html.escape(title)}</h4>")
            parts.append('<table cellspacing="0" cellpadding="3">')
            for name, description in columns:
                text = html.escape(description)
                text = re.sub(r"``(.+?)``", r"<code>\1</code>", text)
                parts.append(
                    '<tr><td valign="top" style="white-space:nowrap">'
                    f"<b>{html.escape(name)}</b></td><td>{text}</td></tr>"
                )
            parts.append("</table>")
        return "".join(parts)

    def on_run(self) -> None:
        """Close the dialog and run a parameters file."""
        self.run_requested = True
        self.accept()


class OptionalSettingsDialog(lib.Dialog):
    """Dialog for setting optional parameters in the Simulations Tab.

    ...

    Attributes
    ----------
    parallel_check : QtWidgets.QCheckBox
        Checkbox for fitting in a pool of worker processes.
    auto_nn_check : QtWidgets.QCheckBox
        Checkbox for auto setting the number of neighbors to consider
        at fitting.
    neighbors_layout : QtWidgets.QFormLayout
        Layout for setting the numbers of neighbors to consider at
        fitting.
    nn_counts : dict
        Numbers of neighbors to consider at fitting for each pair of
        molecular targets. Only used when self.auto_nn_check is
        unchecked.
    rot_dim_widget : QtWidgets.QComboBox
        Widget for choosing the rotations mode (2D, 3D, none).
    sim_tab : spinna.SimulationsTab
        The parent tab.
    """

    def __init__(self, sim_tab: spinna.SimulationsTab) -> None:
        super().__init__(sim_tab)
        self.sim_tab = sim_tab
        self.setWindowTitle("Optional settings")
        self.setModal(True)
        layout = QtWidgets.QVBoxLayout(self)
        self.nn_counts = {}

        # rotations mode
        self.rot_dim_widget = QtWidgets.QComboBox()
        self.rot_dim_widget.setToolTip(
            "Choose how to rotate simulated structures."
        )
        self.rot_dim_widget.addItems(
            ["random 2D rotations", "random 3D rotations", "No rotations"]
        )
        self.rot_dim_widget.setCurrentIndex(0)
        layout.addWidget(self.rot_dim_widget)

        # brute-force vs coarse to fine fitting
        self.fitting_mode = QtWidgets.QComboBox()
        self.fitting_mode.setToolTip(
            "Choose the fitting mode.\n"
            "Bayesian: use a Gaussian Process surrogate model to efficiently\n"
            " search the space with minimal evaluations.\n"
            r"Coarse to fine: first test 10% of selected search space, then"
            "\n rerun SPINNA around the best fitting proportions from the "
            "first round.\n"
            "Brute force: test all possible combinations of proportions of "
            "structures."
        )
        self.fitting_mode.addItems(
            ["Bayesian", "Coarse to fine", "Brute force"]
        )
        self.fitting_mode.setCurrentIndex(0)
        layout.addWidget(self.fitting_mode)

        # score the candidates in a pool of worker processes
        self.parallel_check = QtWidgets.QCheckBox("Use multiprocessing")
        self.parallel_check.setToolTip(
            "Run simulations in parallel using multiple CPU cores?\n"
            "Not used for Bayesian optimization (single-threaded only)."
        )
        self.parallel_check.setChecked(True)
        layout.addWidget(self.parallel_check)

        # numbers of neighbors to consider at fitting
        self.auto_nn_check = QtWidgets.QCheckBox(
            "Auto set # of NNs for fitting"
        )
        self.auto_nn_check.setToolTip(
            "Automatically set the numbers of nearest neighbors to"
            " consider at fitting?"
        )
        self.auto_nn_check.stateChanged.connect(self.on_auto_nn_checked)
        self.auto_nn_check.setChecked(True)
        layout.addWidget(self.auto_nn_check)

        self.neighbors_layout = QtWidgets.QFormLayout()
        layout.addLayout(self.neighbors_layout)

    def on_auto_nn_checked(self, state: int) -> None:
        """Adjust the number of neighbors to consider at fitting."""
        if state == 0:  # unchecked
            for spin in self.nn_counts.values():
                spin.setEnabled(True)
        elif state == 2:
            for spin in self.nn_counts.values():
                spin.setEnabled(False)
        else:
            raise KeyError("Incorrect state.")

        for spin in self.nn_counts.values():
            spin.setEnabled(not self.auto_nn_check.isChecked())

    def update_neighbors_widgets(self) -> None:
        """Delete the old widgets and add new ones for setting the
        numbers of neighbors to consider at fitting."""
        # delete old widgets
        for i in reversed(range(self.neighbors_layout.count())):
            self.neighbors_layout.itemAt(i).widget().setParent(None)
        self.nn_counts = {}

        # add new widgets
        for i, t1 in enumerate(self.sim_tab.targets):
            for t2 in self.sim_tab.targets[i:]:
                name = f"{t1}-{t2}"
                spin = QtWidgets.QSpinBox(objectName=name)
                spin.setRange(0, 10)
                spin.setValue(1)
                nn_label = QtWidgets.QLabel(f"NN {t1} \u2192 {t2}:")
                nn_label.setToolTip(
                    "Number of nearest neighbors considered between a pair of"
                    " molecular targets at fitting."
                )
                self.neighbors_layout.addRow(nn_label, spin)
                self.nn_counts[name] = spin
                if self.auto_nn_check.isChecked():
                    spin.setEnabled(False)


class NNDPlotSettingsDialog(lib.Dialog):
    """Dialog for adjusting settings for plotting nearest neighbors
    distances.

    ...

    Attributes
    ----------
    alpha : QtWidgets.QDoubleSpinBox
        Transparency of the bins in the histograms.
    binsize_exp : QtWidgets.QDoubleSpinBox
        Bin size for plotting the experimental data.
    binsize_sim : QtWidgets.QDoubleSpinBox
        Bin size for plotting the simulated data.
    colors : list of QtWidgets.QLineEdit
        Colors for the histograms.
    font_title, font_labels, font_ticks : QtWidgets.QComboBox
        Font family selectors for the title, axis labels and tick
        labels, respectively. Populated only with fonts matplotlib can
        render, so a selection never triggers a findfont fallback.
    fontsize_title, fontsize_labels, fontsize_ticks : QtWidgets.QSpinBox
        Font size selectors for the title, axis labels and tick labels,
        respectively. The font family/size selections are persisted to
        and restored from the user settings file (see
        ``save_font_settings`` / ``load_font_settings``).
    min_dist : QtWidgets.QSpinBox
        Minimum distance to plot.
    max_dist : QtWidgets.QSpinBox
        Maximum distance to plot.
    neighbors_layout : QtWidgets.QFormLayout
        Layout for setting the numbers of neighbors to plot.
    nn_counts : dict
        Numbers of neighbors to plot for each pair of molecular targets.
    nnd_legend_check : QtWidgets.QCheckBox
        Checkbox for showing/hiding the legend.
    rehist_exp : bool
        Whether to rehistogram the experimental data when update plot(s) is
        clicked.
    rehist_sim : bool
        Whether to rehistogram the simulated data when update plot(s) is
        clicked.
    sim_tab : spinna.SimulationsTab
        The parent tab.
    title : QtWidgets.QLineEdit
        Title of the plot.
    xlabel : QtWidgets.QLineEdit
        X-axis label.
    ylabel : QtWidgets.QLineEdit
        Y-axis label.
    """

    def __init__(self, sim_tab: spinna.SimulationsTab) -> None:
        super().__init__(sim_tab)
        self.sim_tab = sim_tab
        self.setWindowTitle("Nearest neighbors plots")
        self.setModal(False)
        self.nn_counts = {}
        self.rehist_exp = False
        self.rehist_sim = False
        main_layout = QtWidgets.QVBoxLayout(self)
        const_layout = QtWidgets.QFormLayout()
        main_layout.addLayout(const_layout)

        # update (run a simulation)
        update_button = QtWidgets.QPushButton("Update plot(s)")
        update_button.setIcon(theme.icon("reload"))
        update_button.setToolTip(
            "Update the nearest neighbors distance plot(s)."
        )
        update_button.released.connect(self.update_plots)

        # legend
        self.nnd_legend_check = QtWidgets.QCheckBox("Show legend")
        self.nnd_legend_check.setToolTip("Show legend in the plots?")
        self.nnd_legend_check.setChecked(False)
        self.nnd_legend_check.stateChanged.connect(
            self.sim_tab.display_current_nnd_plot
        )
        const_layout.addRow(self.nnd_legend_check, update_button)

        # bin sizes (exp and sim)
        self.binsize_sim = QtWidgets.QDoubleSpinBox()
        self.binsize_sim.setRange(0.1, 100)
        self.binsize_sim.setValue(4.0)
        self.binsize_sim.setDecimals(1)
        self.binsize_sim.setSingleStep(0.1)
        self.binsize_sim.valueChanged.connect(self.tick_rehist_sim)
        binsize_sim_label = QtWidgets.QLabel("Bin size sim (nm):")
        binsize_sim_label.setToolTip(
            "Histogram bin size for plotting the simulated nearest neighbors"
            "distances."
        )
        const_layout.addRow(binsize_sim_label, self.binsize_sim)

        self.binsize_exp = QtWidgets.QDoubleSpinBox()
        self.binsize_exp.setRange(0.1, 100)
        self.binsize_exp.setValue(4.0)
        self.binsize_exp.setDecimals(1)
        self.binsize_exp.setSingleStep(0.1)
        self.binsize_exp.valueChanged.connect(self.tick_rehist_exp)
        binsize_exp_label = QtWidgets.QLabel("Bin size exp (nm):")
        binsize_exp_label.setToolTip(
            "Histogram bin size for plotting the experimental nearest"
            " neighbors distances."
        )
        const_layout.addRow(binsize_exp_label, self.binsize_exp)

        # distance limits
        self.min_dist = QtWidgets.QSpinBox()
        self.min_dist.setRange(0, 99999)
        self.min_dist.setValue(0)
        mindist_label = QtWidgets.QLabel("Min dist (nm):")
        mindist_label.setToolTip("Minimum distance to plot (nm).")
        const_layout.addRow(mindist_label, self.min_dist)

        self.max_dist = QtWidgets.QSpinBox()
        self.max_dist.setRange(0, 99999)
        self.max_dist.setValue(200)
        maxdist_label = QtWidgets.QLabel("Max dist (nm):")
        maxdist_label.setToolTip("Maximum distance to plot (nm).")
        const_layout.addRow(maxdist_label, self.max_dist)

        # y limit
        self.ylimmax = QtWidgets.QDoubleSpinBox()
        self.ylimmax.setRange(0.0, 1.0)
        self.ylimmax.setValue(0.0)
        self.ylimmax.setDecimals(4)
        self.ylimmax.setSingleStep(0.001)
        ylimmax_label = QtWidgets.QLabel("Y-axis max.:")
        ylimmax_label.setToolTip(
            "Maximum value in the y-axis. If 0, the maximum is set\n"
            "automatically based on the data."
        )
        const_layout.addRow(ylimmax_label, self.ylimmax)

        # title
        self.title = QtWidgets.QLineEdit()
        self.title.setText("NNDs:")
        title_label = QtWidgets.QLabel("Title:")
        title_label.setToolTip("Title of the plot.")
        const_layout.addRow(title_label, self.title)

        # labels
        self.xlabel = QtWidgets.QLineEdit()
        self.xlabel.setText("Distance (nm)")
        xlabel_label = QtWidgets.QLabel("X-axis label:")
        xlabel_label.setToolTip("Label for the X-axis.")
        const_layout.addRow(xlabel_label, self.xlabel)
        self.ylabel = QtWidgets.QLineEdit()
        self.ylabel.setText("Norm. frequency")
        ylabel_label = QtWidgets.QLabel("Y-axis label:")
        ylabel_label.setToolTip("Label for the Y-axis.")
        const_layout.addRow(ylabel_label, self.ylabel)

        # fonts (family + size) for title, axis labels and ticks. Each
        # element is placed on one row: [family selector | size]. The
        # size spin box is given a fixed width and the family selector is
        # allowed to shrink so the row fits within the form column. The
        # defaults follow matplotlib's own resolved font so the plots
        # look unchanged out of the box; persisted values (if any) are
        # applied below in load_font_settings().
        def _make_font_row(label_text, tooltip, default_size):
            combo = QtWidgets.QComboBox()
            combo.addItems(MATPLOTLIB_FONTS)
            # preview each entry in its own font, like QFontComboBox does
            for i, family in enumerate(MATPLOTLIB_FONTS):
                combo.setItemData(
                    i,
                    QtGui.QFont(family),
                    QtCore.Qt.ItemDataRole.FontRole,
                )
            combo.setCurrentText(DEFAULT_PLOT_FONT)
            combo.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Expanding,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )
            combo.setMinimumWidth(80)
            size = QtWidgets.QSpinBox()
            size.setRange(1, 100)
            size.setValue(default_size)
            size.setFixedWidth(50)
            row = QtWidgets.QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(combo)
            row.addWidget(size)
            label = QtWidgets.QLabel(label_text)
            label.setToolTip(tooltip)
            const_layout.addRow(label, row)
            return combo, size

        self.font_title, self.fontsize_title = _make_font_row(
            "Title font/size:",
            "Font family and size of the title.",
            DEFAULT_NND_FONTSIZES["title"],
        )
        self.font_labels, self.fontsize_labels = _make_font_row(
            "Axis label font/size:",
            "Font family and size of the x- and y-axis labels.",
            DEFAULT_NND_FONTSIZES["labels"],
        )
        self.font_ticks, self.fontsize_ticks = _make_font_row(
            "Tick/legend font/size:",
            "Font family and size of the tick labels and legend.",
            DEFAULT_NND_FONTSIZES["ticks"],
        )

        # apply persisted font settings (if any) before wiring signals so
        # loading does not trigger a redraw/save on every widget.
        self.load_font_settings()

        # redraw and persist when any font setting changes
        for widget in (self.font_title, self.font_labels, self.font_ticks):
            widget.currentTextChanged.connect(
                self.sim_tab.display_current_nnd_plot
            )
            widget.currentTextChanged.connect(self.save_font_settings)
        for widget in (
            self.fontsize_title,
            self.fontsize_labels,
            self.fontsize_ticks,
        ):
            widget.valueChanged.connect(self.sim_tab.display_current_nnd_plot)
            widget.valueChanged.connect(self.save_font_settings)

        # alpha (for histograms only)
        self.alpha = QtWidgets.QDoubleSpinBox()
        self.alpha.setRange(0, 1)
        self.alpha.setValue(0.6)
        self.alpha.setDecimals(2)
        self.alpha.setSingleStep(0.01)
        alpha_label = QtWidgets.QLabel("Transparency (bins):")
        alpha_label.setToolTip("Transparency of the histogram bins.")
        const_layout.addRow(alpha_label, self.alpha)

        # colors
        colors_label = QtWidgets.QLabel("Colors:")
        colors_label.setToolTip(
            "Colors for the nearest neighbors distance histograms. "
            "Specify colors as named colors, hex strings, or RGB/RGBA "
            "tuples."
        )
        const_layout.addRow(colors_label, QtWidgets.QLabel(" "))
        self.colors = []
        for prefix, i in zip(["1st", "2nd", "3rd", "4th"], range(4)):
            color = QtWidgets.QLineEdit()
            color.setText(spinna.NN_COLORS[i])
            color.editingFinished.connect(self.check_color_labels)
            n_label = QtWidgets.QLabel(f"{prefix} NN:")
            n_label.setToolTip(
                f"Color for the {prefix.lower()} nearest neighbors "
                "distance histogram."
            )
            const_layout.addRow(n_label, color)
            self.colors.append(color)
        for i in range(5, 11):
            color = QtWidgets.QLineEdit()
            color.setText("None")
            color.editingFinished.connect(self.check_color_labels)
            n_label = QtWidgets.QLabel(f"{i}th NN:")
            n_label.setToolTip(
                f"Color for the {i}th nearest neighbors distance histogram."
            )
            const_layout.addRow(n_label, color)
            self.colors.append(color)

        # numbers of neighbors (similar to OptionalSettingsDialog)
        self.neighbors_layout = QtWidgets.QFormLayout()
        main_layout.addLayout(self.neighbors_layout)

    def update_neighbors_widgets(self) -> None:
        """Delete the old widgets and add new ones for setting the
        numbers of neighbors to plot."""
        # delete old widgets
        for i in reversed(range(self.neighbors_layout.count())):
            self.neighbors_layout.itemAt(i).widget().setParent(None)
        self.nn_counts = {}

        # add new widgets
        for i, t1 in enumerate(self.sim_tab.targets):
            for t2 in self.sim_tab.targets[i:]:
                name = f"{t1}-{t2}"
                spin = QtWidgets.QSpinBox(objectName=name)
                spin.setRange(0, 10)
                spin.setValue(2)
                spin.valueChanged.connect(self.tick_rehist_exp)
                spin.valueChanged.connect(self.tick_rehist_sim)
                self.neighbors_layout.addRow(
                    QtWidgets.QLabel(f"NN {t1} \u2192 {t2}:"), spin
                )
                self.nn_counts[name] = spin

                # and reverse
                if t1 != t2:
                    name = f"{t2}-{t1}"
                    spin = QtWidgets.QSpinBox(objectName=name)
                    spin.setRange(0, 10)
                    spin.setValue(2)
                    spin.valueChanged.connect(self.tick_rehist_exp)
                    spin.valueChanged.connect(self.tick_rehist_sim)
                    self.neighbors_layout.addRow(
                        QtWidgets.QLabel(f"NN {t2} \u2192 {t1}:"), spin
                    )
                    self.nn_counts[name] = spin

    def check_color_labels(self) -> None:
        """Check if colors are valid, see:
        https://matplotlib.org/stable/tutorials/colors/colors.html."""
        for color in self.colors:
            if color.text().lower() == "none" or color.text() == "":
                continue
            try:
                matplotlib.colors.to_rgba(color.text())
            except ValueError:
                message = (
                    "Incorrect color. Please choose a color specified by: "
                    "https://matplotlib.org/stable/tutorials/colors/colors."
                    "html. If the color is not needed, leave the space blank "
                    "or type 'None'."
                )
                QtWidgets.QMessageBox.warning(self, "Warning", message)
                return
        self.sim_tab.display_current_nnd_plot()

    def update_plots(self) -> None:
        """Run a single simulation (if data loaded) or update the plots
        of the experimental NNDs only."""
        # keep the requested rehistogramming for after the settings
        # are corrected
        if not self.extract_params():  # a warning was shown
            return
        plot = not (self.rehist_exp or self.rehist_sim)
        if self.rehist_exp:
            self.sim_tab.hist_and_plot_exp_nnds()
        if self.rehist_sim:
            self.sim_tab.run_single_sim()
        if plot:  # just plot without re-histogramming
            self.sim_tab.display_current_nnd_plot()
        self.rehist_exp = False
        self.rehist_sim = False

    def extract_params(self) -> dict:
        """Extract the parameters from the dialog.

        Returns
        -------
        params : dict
            Parameters for plotting the nearest neighbors plots.
        """
        mindist = self.min_dist.value()
        maxdist = self.max_dist.value()
        if mindist > maxdist:
            QtWidgets.QMessageBox.warning(
                self, "Warning", "Max. distance is lower than min. distance."
            )
            return {}
        if self.ylimmax.value() == 0:
            ylim = None
        else:
            ylim = (0, self.ylimmax.value())

        binsize_sim = self.binsize_sim.value()
        binsize_exp = self.binsize_exp.value()
        if max(binsize_sim, binsize_exp) > maxdist - mindist:
            QtWidgets.QMessageBox.warning(
                self, "Warning", "Bin size is larger than the distance range."
            )
            return {}

        title = self.title.text()
        if not title.endswith(" "):
            title += " "

        colors = []
        for color in self.colors:
            if color.text().lower() == "none" or color.text() == "":
                break
            colors.append(color.text())

        params = {
            "binsize_sim": binsize_sim,
            "binsize_exp": binsize_exp,
            "min_dist": mindist,
            "max_dist": maxdist,
            "ylim": ylim,
            "title": title,
            "xlabel": self.xlabel.text(),
            "ylabel": self.ylabel.text(),
            "alpha": self.alpha.value(),
            "colors": colors,
            "nn_counts": self.nn_counts,
            "fontsize_title": self.fontsize_title.value(),
            "fontsize_labels": self.fontsize_labels.value(),
            "fontsize_ticks": self.fontsize_ticks.value(),
            "fontname_title": self.font_title.currentText(),
            "fontname_labels": self.font_labels.currentText(),
            "fontname_ticks": self.font_ticks.currentText(),
        }
        return params

    def load_font_settings(self) -> None:
        """Restore the NND plot font family/size selectors from the user
        settings file. Missing entries keep the widget defaults (the
        matplotlib default font and the sizes tuned for the embedded
        canvas)."""
        fonts = io.load_user_settings()["SPINNA"].get("NND fonts")
        if not fonts:  # missing on first run
            return
        combos = {
            "title": self.font_title,
            "labels": self.font_labels,
            "ticks": self.font_ticks,
        }
        sizes = {
            "title": self.fontsize_title,
            "labels": self.fontsize_labels,
            "ticks": self.fontsize_ticks,
        }
        for key, combo in combos.items():
            family = fonts.get(f"{key} family")
            # only restore fonts matplotlib can still render (the saved
            # font may be gone if settings moved to another machine).
            if family and combo.findText(family) >= 0:
                combo.setCurrentText(family)
        for key, spin in sizes.items():
            size = fonts.get(f"{key} size")
            if size:
                spin.setValue(int(size))

    def save_font_settings(self) -> None:
        """Persist the NND plot font family/size selectors to the user
        settings file."""
        settings = io.load_user_settings()
        settings["SPINNA"]["NND fonts"] = {
            "title family": self.font_title.currentText(),
            "labels family": self.font_labels.currentText(),
            "ticks family": self.font_ticks.currentText(),
            "title size": self.fontsize_title.value(),
            "labels size": self.fontsize_labels.value(),
            "ticks size": self.fontsize_ticks.value(),
        }
        io.save_user_settings(settings)

    def tick_rehist_exp(self) -> None:
        """Tick that experimental data needs to be rehistogrammed."""
        self.rehist_exp = True

    def tick_rehist_sim(self) -> None:
        """Tick that simulated data needs to be rehistogrammed."""
        self.rehist_sim = True


def _mark_loaded(
    buttons: list[QtWidgets.QPushButton], name: str, target: str, path: str
) -> None:
    """Show on the button called ``name`` among ``buttons`` that the data
    of ``target`` (molecules or a mask) are loaded from ``path``."""
    for button in buttons:
        if button.objectName() == name:
            theme.set_button_state(button, "ok")
            button.setText(f"{target} loaded")
            _show_loaded_path(button, path)
            break


def _show_loaded_path(button: QtWidgets.QPushButton, path: str) -> None:
    """Show the loaded file ``path`` in the tooltip of ``button``."""
    button.setToolTip(f"Loaded: {path}\nClick to load another file.")


class SimulationsTab(lib.Dialog):
    """Tab for running simulations and finding the proportions of
    structure in the experimental data.

    ...

    Attributes
    ----------
    best_score : float or tuple(float, float)
        Best score of the fitting (KS test statistic), optionally with
        the bootstrap-based uncertainty.
    binsize_exp_spin : QtWidgets.QDoubleSpinBox
        Spin box for setting the bin size for the NND plot for the
        experimental data (nm).
    binsize_sim_spin : QtWidgets.QDoubleSpinBox
        Spin box for setting the bin size for the NND plot for the
        simulated data (nm).
    current_nnd_idx : int
        Index of the currently displayed NND plot.
    current_score : float
        Current score of the fitting (KS 2-sample test statistic).
    densities_spins : list of QtWidgets.QDoubleSpinBox
        Spin boxes for setting densities of observed molecular targets
        (um^-2(or -3)) for each target.
    depth : float
        Depth of the simulation (used for homogenous distribution in 3D
        only).
    depth_stack : QtWidgets.QStackedWidget
        Stack of widgets for setting the depth of the simulation.
        Index == 0 -> disabled (2D), index == 1 -> enabled (3D).
    dim_widget : QtWidgets.QComboBox
        Combo box for setting the dimension of the simulation (2D/3D).
    exp_data : dict
        Experimental data for each target.
    fit_button : QtWidgets.QPushButton
        Button for starting the fitting.
    fit_le_button : QtWidgets.QPushButton
        Button opening the dedicated Fit LE dialog. Visible only when
        exactly two molecular targets are loaded.
    fit_results_display : QtWidgets.QLabel
        Label for displaying the results of fitting - the proportions
        of best-fit numbers of structures.
    label_unc_box : ScrollableGroupBox
        Box with spin boxes for setting label uncertainty (nm).
    label_unc_spins : list of QtWidgets.QDoubleSpinBox
        Spin boxes for setting label uncertainty (nm) for each target.
    le_box : ScrollableGroupBox
        Box with spin boxes for setting labeling efficiency (%) for
        each target.
    le_spins : list of QtWidgets.QDoubleSpinBox
        Spin boxes for setting labeling efficiency (%) for each target.
    load_exp_data_box : ScrollableGroupBox
        Box with buttons for loading experimental data.
    load_exp_data_buttons : list of QtWidgets.QPushButton
        Buttons for loading experimental data for each target.
    load_mask_buttons : list of QtWidgets.QPushButton
        Buttons for loading masks for each target.
    load_search_space_button : QtWidgets.QPushButton
        Button for loading the search space; its tooltip shows the
        loaded file.
    load_structures_button : QtWidgets.QPushButton
        Button for loading structures.
    mask_button : QtWidgets.QPushButton
        Button for loading masks, switches self.mask_den_stack to the
        mask stack.
    mask_den_stack : QtWidgets.QStackedWidget
        Stack of widgets for setting the mask/density of the simulation.
        Index == 0 -> masks, index == 1 -> homogenous distribution.
    mask_infos : dict
        Information about the masks for each target.
    masks : dict
        Masks for each target.
    structures : list of spinna.Structure's
        List of loaded structures.
    structures_path : str
        Path to loaded structures.
    N_structures_fit : dict
        Number of structures to be simulated for each target when
        fitting.
    nnd_ax : matplotlib.axes.Axes
        Axes displaying the nearest neighbors distances histograms.
    nnd_fig : matplotlib.figure.Figure
        Figure holding ``nnd_ax``.
    nnd_canvas : FigureCanvas
        Canvas displaying ``nnd_fig``.
    nnd_hist_data_exp, nnd_hist_data_sim : list of dicts
        Histogram data for the nearest neighbors distances plots, one
        element per target pair for experimental/simulated data. Each
        dict contains keys 'bins' and 'counts'.
    nnd_plots_settings_dialog : NNPlotSettingsDialog
        Dialog for adjusting settings of the nearest neighbors plots.
    n_sim_fit : int
        Number of simulations per each combination of numbers of
        structures for fitting.
    n_sim_plot_spin : QtWidgets.QSpinBox
        Spin box for setting the number of simulations to be plotted
        in the NND plot.
    n_total : dict
        Total number of molecules to be simulated for each molecular
        target, i.e., number of observed molecules divided by the
        corresponding labeling efficiency.
    prop_str_input : ScrollableGroupBox
        Box for setting the number of structures to be simulated in a
        single simulation.
    prop_str_input_spins : list of QtWidgets.QDoubleSpinBox
        Spin boxes for setting proportions of structures to be
        simulated in a single simulation.
    rect_roi_button : QtWidgets.QPushButton
        Button for simulating homogenours ROIs, switches
        self.mask_den_stack to the density stack.
    granularity : int
        Granularity used in generating the search space for
        fitting.
    rot_dim_widget : QtWidgets.QComboBox
        Combo box for setting the dimension of the random rotations
        of simulated structures (2D/3D).
    run_single_sim_button : QtWidgets.QPushButton
        Button for running a single simulation.
    save_fit_results_check : QtWidgets.QCheckBox
        Checkbox for saving the results of fitting (parameter search
        space and the corresponding fitting scores (KS)).
    save_sim_result_check : QtWidgets.QCheckBox
        Checkbox for saving the molecules resulting from a single
        simulation.
    settings_dialog : OptionalSettingsDialog
        Dialog for setting optional parameters (rotations, numbers of
        neighbors to consider at fitting).
    targets : list of str
        Names of all unique molecular targets in the loaded structures.
    window : QtWidgets.QMainWindow
        Main window.
    """

    DOCS_URL = docs_url("spinna.html#spinna-simulate-tab")

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.setAutoFillBackground(True)
        layout = QtWidgets.QGridLayout(self)
        left_column = QtWidgets.QGridLayout()
        right_column = QtWidgets.QGridLayout()
        layout.addLayout(left_column, 0, 0)
        layout.addLayout(right_column, 0, 1)

        self.structures = []
        self.targets = []
        self.exp_data = {}
        self.exp_data_paths = {}
        self.masks = {}
        self.mask_infos = {}
        self.mask_paths = {}
        self.N_structures_fit = {}
        self.n_total = {}
        self.nnd_hist_data_exp = []
        self.nnd_hist_data_sim = []
        # camera pixel size for saving simulated molecules without masks
        self._sim_pixelsize = None

        self.load_mask_buttons = []
        self.load_exp_data_buttons = []
        self.densities_spins = []
        self.label_unc_spins = []
        self.le_spins = []
        self.prop_str_input_spins = []

        self.current_nnd_idx = 0
        self.depth = None
        self.granularity = None
        self.n_sim_fit = None
        self.mixer = None
        self.current_score = 0.0
        self.structures_path = ""
        self.settings_dialog = OptionalSettingsDialog(self)
        self.nn_plot_settings_dialog = NNDPlotSettingsDialog(self)

        # restore last used fitting method from user settings
        last_fitting_mode = io.load_user_settings()["SPINNA"].get(
            "Fitting mode"
        )
        if last_fitting_mode is not None:
            idx = self.settings_dialog.fitting_mode.findText(last_fitting_mode)
            if idx >= 0:
                self.settings_dialog.fitting_mode.setCurrentIndex(idx)
        self.settings_dialog.fitting_mode.currentTextChanged.connect(
            self._save_fitting_mode
        )

        # LOAD DATA
        load_data_box = QtWidgets.QGroupBox("Load data")
        load_data_box.setFixedHeight(470)
        left_column.addWidget(load_data_box, 0, 0)
        load_data_layout = QtWidgets.QGridLayout(load_data_box)

        basic_buttons_layout = QtWidgets.QVBoxLayout()
        first_row = QtWidgets.QHBoxLayout()
        basic_buttons_layout.addLayout(first_row)
        first_row.addWidget(lib.HelpButton(self.DOCS_URL))
        load_data_layout.addLayout(basic_buttons_layout, 0, 0)
        self.load_structures_button = QtWidgets.QPushButton("Load structures")
        self.load_structures_button.setIcon(theme.icon("open"))
        self.load_structures_button.setToolTip(
            "Load structure files from a .yaml file (see Structures)."
        )
        self.load_structures_button.released.connect(self.load_structures)
        first_row.addWidget(self.load_structures_button)

        self.dim_widget = QtWidgets.QComboBox()
        self.dim_widget.setToolTip("Choose between 2D and 3D simulations.")
        self.dim_widget.addItems(["2D simulation", "3D simulation"])
        self.dim_widget.setCurrentIndex(0)
        self.dim_widget.currentIndexChanged.connect(self.on_dim_changed)
        basic_buttons_layout.addWidget(self.dim_widget)

        optional_settings_button = QtWidgets.QPushButton("Optional settings")
        optional_settings_button.setIcon(theme.icon("parameters"))
        optional_settings_button.released.connect(self.settings_dialog.show)
        basic_buttons_layout.addWidget(optional_settings_button)

        self.depth_stack = QtWidgets.QStackedWidget()
        basic_buttons_layout.addWidget(self.depth_stack)
        self.depth_stack.addWidget(QtWidgets.QLabel("     "))
        self.depth_button = QtWidgets.QPushButton("Z range (nm)")
        self.depth_button.setToolTip(
            "Set the depth (nm) of the simulated volume."
        )
        self.depth_button.released.connect(self.on_depth_button_clicked)
        self.depth_stack.addWidget(self.depth_button)
        self.depth_stack.setCurrentIndex(0)

        self.load_exp_data_box = lib.ScrollableGroupBox("Experimental data")
        load_data_layout.addWidget(self.load_exp_data_box, 0, 1)

        self.label_unc_box = lib.ScrollableGroupBox(
            "Label uncertainty (nm)", layout="form"
        )
        load_data_layout.addWidget(self.label_unc_box, 1, 0)

        self.le_box = lib.ScrollableGroupBox(
            "Labeling efficiency (%)", layout="form"
        )
        load_data_layout.addWidget(self.le_box, 1, 1)

        mask_den_layout = QtWidgets.QVBoxLayout()
        load_data_layout.addLayout(mask_den_layout, 2, 0)
        # one of the two is checked, i.e., selected
        self.mask_button = QtWidgets.QPushButton("Masks")
        self.mask_button.setCheckable(True)
        self.mask_button.released.connect(
            partial(self.set_mask_den_stack, self.mask_button.text())
        )
        mask_den_layout.addWidget(self.mask_button)
        self.rect_roi_button = QtWidgets.QPushButton(
            "Homogeneous\ndistribution"
        )
        self.rect_roi_button.setCheckable(True)
        self.rect_roi_button.setChecked(True)
        self.rect_roi_button.released.connect(
            partial(self.set_mask_den_stack, self.rect_roi_button.text())
        )
        mask_den_layout.addWidget(self.rect_roi_button)
        self.mask_den_group = QtWidgets.QButtonGroup(self)
        self.mask_den_group.setExclusive(True)
        self.mask_den_group.addButton(self.mask_button)
        self.mask_den_group.addButton(self.rect_roi_button)

        self.mask_den_stack = QtWidgets.QStackedWidget()
        load_data_layout.addWidget(self.mask_den_stack, 2, 1)
        self.load_mask_box = lib.ScrollableGroupBox("Masks")
        self.mask_den_stack.addWidget(self.load_mask_box)
        self.densities_box = lib.ScrollableGroupBox(
            "Observed densities (\u03bcm\u207b\u00b2)", layout="form"
        )
        self.mask_den_stack.addWidget(self.densities_box)
        self.mask_den_stack.setCurrentIndex(1)

        # NND PLOT
        nnd_plot_box = QtWidgets.QGroupBox("Plotting")
        nnd_plot_box.setFixedHeight(500)
        right_column.addWidget(nnd_plot_box, 0, 0)
        nnd_plot_layout = QtWidgets.QVBoxLayout(nnd_plot_box)
        nnd_plot_layout.setSpacing(8)

        self.nnd_fig = Figure(
            figsize=NND_FIGSIZE, dpi=NND_DPI, constrained_layout=True
        )
        self.nnd_ax = self.nnd_fig.add_subplot(111)
        self.nnd_ax.set_title("Nearest Neighbors Distances", fontsize=8)
        self.nnd_ax.set_xlabel("Distance (nm)", fontsize=8)
        self.nnd_ax.tick_params(axis="both", which="major", labelsize=6)
        self.nnd_ax.set_xlim(0, 200)
        self.nnd_canvas = FigureCanvas(self.nnd_fig)
        self.nnd_canvas.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self.nnd_canvas.setMinimumSize(
            QtCore.QSize(
                int(NND_FIGSIZE[0] * NND_DPI), int(NND_FIGSIZE[1] * NND_DPI)
            )
        )
        self.nnd_canvas.setToolTip(
            "Displays nearest neighbors distance plots."
        )
        nnd_plot_layout.addWidget(self.nnd_canvas)

        nnd_buttons_layout = QtWidgets.QGridLayout()
        nnd_plot_layout.addLayout(nnd_buttons_layout)

        left_nnd_button = QtWidgets.QPushButton("\u2190")
        left_nnd_button.setToolTip(
            "Show previous NND plot (applies only if multiple molecular "
            "targets are present in the loaded structures)."
        )
        left_nnd_button
        left_nnd_button.released.connect(self.on_left_nnd_clicked)
        nnd_buttons_layout.addWidget(left_nnd_button, 0, 0, 1, 2)

        right_nnd_button = QtWidgets.QPushButton("\u2192")
        right_nnd_button.setToolTip(
            "Show next NND plot (applies only if multiple molecular targets "
            "are present in the loaded structures)."
        )
        right_nnd_button.released.connect(self.on_right_nnd_clicked)
        nnd_buttons_layout.addWidget(right_nnd_button, 0, 2, 1, 2)

        save_nnd_png_button = QtWidgets.QPushButton("Save plots")
        save_nnd_png_button.setIcon(theme.icon("export-view"))
        save_nnd_png_button.setToolTip(
            "Save the currently displayed NND plot(s) as .png/.svg file(s)."
        )
        save_nnd_png_button.released.connect(self.save_nnd_plots)
        nnd_buttons_layout.addWidget(save_nnd_png_button, 1, 0, 1, 2)

        save_nnd_csv_button = QtWidgets.QPushButton("Save values")
        save_nnd_csv_button.setIcon(theme.icon("export-csv"))
        save_nnd_csv_button.setToolTip(
            "Save the currently displayed NND values as .csv file(s)."
        )
        save_nnd_csv_button.released.connect(self.save_nnd_values)
        nnd_buttons_layout.addWidget(save_nnd_csv_button, 1, 2, 1, 2)

        n_sim_label = QtWidgets.QLabel("# simulations:")
        n_sim_label.setToolTip(
            "Number of simulations to run for plotting the NNDs."
        )
        nnd_buttons_layout.addWidget(n_sim_label, 2, 0, 1, 1)

        self.n_sim_plot_spin = QtWidgets.QSpinBox()
        self.n_sim_plot_spin.setValue(1)
        self.n_sim_plot_spin.setRange(1, 1000)
        self.n_sim_plot_spin.setSingleStep(1)
        self.n_sim_plot_spin.valueChanged.connect(
            self.nn_plot_settings_dialog.tick_rehist_sim
        )
        nnd_buttons_layout.addWidget(self.n_sim_plot_spin, 2, 1, 1, 1)

        plot_settings_button = QtWidgets.QPushButton("Plot settings")
        plot_settings_button.setIcon(theme.icon("plot-settings"))
        plot_settings_button.setToolTip(
            "Adjust settings for plotting the nearest neighbors distances."
        )
        plot_settings_button.released.connect(
            self.nn_plot_settings_dialog.show
        )
        nnd_buttons_layout.addWidget(plot_settings_button, 2, 2, 1, 2)

        # FITTING
        fitting_box = QtWidgets.QGroupBox("Fitting")
        fitting_box.setFixedHeight(230)
        left_column.addWidget(fitting_box, 1, 0)
        fitting_layout = QtWidgets.QGridLayout(fitting_box)

        generate_search_space_button = QtWidgets.QPushButton(
            "Generate parameter\nsearch space"
        )
        generate_search_space_button.setIcon(theme.icon("generate"))
        generate_search_space_button.setToolTip(
            "Generate the tested stoichiometries of the model structures."
        )
        generate_search_space_button.setFixedHeight(60)
        generate_search_space_button.released.connect(
            self.generate_search_space
        )
        fitting_layout.addWidget(generate_search_space_button, 0, 0)

        self.load_search_space_button = QtWidgets.QPushButton(
            "Load parameter\nsearch space"
        )
        self.load_search_space_button.setIcon(theme.icon("open"))
        self._show_search_space_path(None)
        self.load_search_space_button.setFixedHeight(60)
        self.load_search_space_button.released.connect(self.load_search_space)
        fitting_layout.addWidget(self.load_search_space_button, 0, 1)

        compare_models_button = QtWidgets.QPushButton("Compare models")
        compare_models_button.setIcon(theme.icon("compare"))
        compare_models_button.setToolTip(
            "Choose from multiple models based on their best fitting scores."
        )
        compare_models_button.setFixedHeight(60)
        compare_models_button.released.connect(self.compare_models)
        fitting_layout.addWidget(compare_models_button, 0, 2)

        self.save_fit_results_check = QtWidgets.QCheckBox(
            "Save fitting scores"
        )
        self.save_fit_results_check.setToolTip(
            "Save the fitting scores (KS test statistics) for all tested"
            " stoichiometries in .csv format?"
        )
        self.save_fit_results_check.setChecked(False)
        fitting_layout.addWidget(self.save_fit_results_check, 1, 0)

        self.bootstrap_check = QtWidgets.QCheckBox("Bootstrap")
        self.bootstrap_check.setToolTip(
            "Perform bootstrap analysis during fitting? With Fit labeling"
            "\nefficiency, it gives the uncertainty of the labeling"
            "\nefficiencies."
        )
        self.bootstrap_check.setChecked(False)
        fitting_layout.addWidget(self.bootstrap_check, 1, 1)

        self.fit_le_button = QtWidgets.QPushButton("Fit labeling efficiency")
        self.fit_le_button.setIcon(theme.icon("fit"))
        self.fit_le_button.setToolTip(
            "Open the Fit LE dialog. Visible only when exactly two"
            " molecular targets are loaded.\n"
            "Assumes experimental data was acquired as per Hellmeier, "
            "Strauss, et al, Nature Methods, 2024."
        )
        self.fit_le_button.setVisible(False)
        self.fit_le_button.released.connect(self.fit_le)
        fitting_layout.addWidget(self.fit_le_button, 1, 2)

        self.fit_button = QtWidgets.QPushButton(
            "Find best fitting stoichiometry"
        )
        self.fit_button.setIcon(theme.icon("fit"))
        self.fit_button.setToolTip("Run SPINNA")
        self.fit_button.released.connect(self.fit_n_str)
        fitting_layout.addWidget(self.fit_button, 2, 0, 1, 2)

        batch_button = QtWidgets.QPushButton("Batch analysis...")
        batch_button.setIcon(theme.icon("open"))
        batch_button.setToolTip(
            "Run SPINNA on every row of a parameters file (.csv), as"
            " `picasso spinna -p`.\nShows the columns of the file and"
            " saves a template from the current settings."
        )
        batch_button.released.connect(self.batch_analysis)
        fitting_layout.addWidget(batch_button, 2, 2)

        self.fit_results_display = QtWidgets.QLabel("  ")
        self.fit_results_display.setToolTip(
            "SPINNA results (displayed only after fitting)."
        )
        self.fit_results_display.setWordWrap(True)
        fitting_layout.addWidget(self.fit_results_display, 3, 0, 1, 3)

        # SINGLE SIMULATION
        single_sim_box = QtWidgets.QGroupBox("Single simulation")
        single_sim_box.setFixedHeight(200)
        right_column.addWidget(single_sim_box, 1, 0)
        single_sim_layout = QtWidgets.QGridLayout(single_sim_box)

        self.prop_str_input = lib.ScrollableGroupBox(
            "Input proportions of structures (%)", layout="grid"
        )
        self.prop_str_input.setToolTip(
            "Set the proportions of structures to be simulated in a"
            " single simulation."
        )
        single_sim_layout.addWidget(self.prop_str_input, 0, 0, 1, 3)

        self.save_sim_result_check = QtWidgets.QCheckBox(
            "Save positions of\nsimulated molecules"
        )
        self.save_sim_result_check.setToolTip(
            "Save the positions of the molecules resulting from a"
            " single simulation in .hdf5 format?\n"
            "Such data can be opened in Picasso: Render."
        )
        self.save_sim_result_check.setChecked(False)
        single_sim_layout.addWidget(self.save_sim_result_check, 1, 0)

        self.run_single_sim_button = QtWidgets.QPushButton(
            "Run single simulation"
        )
        self.run_single_sim_button.setIcon(theme.icon("simulate"))
        self.run_single_sim_button.setToolTip(
            "Run a single simulation with the specified parameters."
        )
        self.run_single_sim_button.released.connect(self.run_single_sim)
        single_sim_layout.addWidget(self.run_single_sim_button, 1, 2)

    def _save_fitting_mode(self, mode: str) -> None:
        """Persist the last used fitting method to user settings."""
        settings = io.load_user_settings()
        settings["SPINNA"]["Fitting mode"] = mode
        io.save_user_settings(settings)

    def load_structures(self) -> None:
        """Load structures from .yaml file."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load structures",
            directory=self.window.pwd,
            filter="*.yaml",
        )
        if path:
            self.window.pwd = os.path.dirname(path)
            try:
                structures, targets = io.load_structures(path)
            except SPINNA_LOAD_ERRORS as error:
                lib.show_load_error(self, path, error)
                return
            self.structures = structures
            # reset exp data-related widgets if new/different targets
            # are present
            if set(targets) != set(self.targets):
                self.targets = targets
                self.exp_data = {}
                self.exp_data_paths = {}
                self.masks = {}
                self.mask_infos = {}
                self.mask_paths = {}
                self.nnd_hist_data_exp = []
                self.load_densities_widgets()
                self.load_label_unc_widgets()
                self.load_le_widgets()
                self.load_exp_data_widgets()
                self.load_masks_widgets()
                self.nn_plot_settings_dialog.update_neighbors_widgets()

            self.structures_path = path
            self.N_structures_fit = {}
            self.n_total = {}
            self.nnd_hist_data_sim = []
            self.granularity = None
            self.n_sim_fit = None
            self.mixer = None

            self.load_single_sim_n_str_widgets()
            self.settings_dialog.update_neighbors_widgets()
            theme.set_button_state(self.load_structures_button, "ok")
            _show_loaded_path(self.load_structures_button, path)
            self._show_search_space_path(None)
            self.fit_results_display.setText("  ")
            self.fit_le_button.setVisible(len(self.targets) == 2)

    def get_heterodimer_distance(self, default: float = 10.0) -> float:
        """Return the molecule-to-molecule distance (nm) of the first
        heterodimer found in ``self.structures``. A heterodimer is a
        structure with exactly two distinct targets, one molecule each.
        Returns ``default`` if none is found."""
        if len(self.targets) != 2:
            return default
        target_a, target_b = self.targets[0], self.targets[1]
        for s in self.structures:
            if (
                len(s.targets) == 2
                and target_a in s.targets
                and target_b in s.targets
                and len(s.x[target_a]) == 1
                and len(s.x[target_b]) == 1
            ):
                dx = s.x[target_a][0] - s.x[target_b][0]
                dy = s.y[target_a][0] - s.y[target_b][0]
                dz = s.z[target_a][0] - s.z[target_b][0]
                return float(np.sqrt(dx * dx + dy * dy + dz * dz))
        return default

    def load_target_names(self) -> None:
        """Load all unique names of molecular targets in
        self.structures to attribute self.targets."""
        self.targets = []
        for structure in self.structures:
            for target in structure.targets:
                if target not in self.targets:
                    self.targets.append(target)

    def load_exp_data(self, name: str) -> None:
        """Load experimental data for the specified molecular target
        species."""
        target = name[3:]
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            f"Load molecules for {target}",
            directory=self.window.pwd,
            filter="*.hdf5",
        )
        if path:
            self.window.pwd = os.path.dirname(path)
            # load the data (nm)
            try:
                loaded = lib_qt.load_or_ask_pixelsize(self, io.load_locs, path)
            except lib.FILE_LOAD_ERRORS as error:
                lib.show_load_error(self, path, error)
                return
            if loaded is None:  # the pixel size prompt was canceled
                return
            locs, info = loaded
            self._set_observed_density(target, len(locs), info)

            if "z" in locs.columns:
                coords = locs[["x", "y", "z"]].to_numpy()
            else:
                coords = locs[["x", "y"]].to_numpy()

            self.exp_data[target] = coords
            self.exp_data_paths[target] = path
            # the histograms of the previous data are outdated
            self.nnd_hist_data_sim = []
            self.nnd_hist_data_exp = []
            _mark_loaded(self.load_exp_data_buttons, name, target, path)

            # check if all channels have been loaded, if yes, plot NNDs
            # for experimental data only
            if self.check_exp_loaded():
                self.hist_and_plot_exp_nnds()

            # reset search space
            self.granularity = None
            self.n_sim_fit = None

    def _set_observed_density(
        self, target: str, n_molecules: int, info: list[dict]
    ) -> None:
        """Set the observed density of ``target`` from its
        ``n_molecules`` and the pick area in their metadata ``info`` (in
        3D with a depth, the pick volume), if recorded."""
        pick_area = lib.get_from_metadata(info, "Area (um^2)")
        if pick_area is None:
            return
        idx = self.targets.index(target)
        # if 3D, take z range into account for density calculation
        if self.dim_widget.currentIndex() == 1:
            if self.depth is not None:
                # this is clearly pick volume, not area
                pick_area *= self.depth / 1000  # convert nm to um
        self.densities_spins[idx].setValue(n_molecules / pick_area)

    def load_mask(self, name: str) -> None:
        """Load mask for the given molecular target species."""
        target = name[4:]
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            f"Load mask for {target}",
            directory=self.window.pwd,
            filter="*.npy",
        )
        if path:
            self.window.pwd = os.path.dirname(path)
            # load the data
            try:
                mask, info = io.load_mask(path)
            except SPINNA_LOAD_ERRORS as error:
                lib.show_load_error(self, path, error)
                return
            self.masks[target] = mask
            self.mask_infos[target] = info
            self.mask_paths[target] = path
            _mark_loaded(self.load_mask_buttons, name, target, path)

            # reset search space
            self.granularity = None
            self.n_sim_fit = None

    def on_dim_changed(self, index: int) -> None:
        """Update widgets for 2D/3D simulation."""
        if index == 0:  # 2D
            self.densities_box.setTitle(
                "Observed densities (\u03bcm\u207b\u00b2)"
            )
            self.depth_stack.setCurrentIndex(0)
            # adjust the observed densities if data is already available
            # and depth was specified previously
            if self.check_exp_loaded() and self.depth is not None:
                for idx, target in enumerate(self.targets):
                    old_density = self.densities_spins[idx].value()
                    new_density = old_density * (self.depth / 1000)
                    self.densities_spins[idx].setValue(new_density)
        elif index == 1:  # 3D
            if self.mask_den_stack.currentIndex() == 1:
                self.depth_stack.setCurrentIndex(1)
            self.densities_box.setTitle(
                "Observed densities (\u03bcm\u207b\u00b3)"
            )
            # adjust the observed densities if data is already available
            # and depth was specified previously
            if self.check_exp_loaded() and self.depth is not None:
                for idx, target in enumerate(self.targets):
                    old_density = self.densities_spins[idx].value()
                    new_density = old_density / (self.depth / 1000)
                    self.densities_spins[idx].setValue(new_density)
        # replot exp data if loaded (distances dimensionality might have
        # changed)
        if len(self.nnd_hist_data_exp):
            self.hist_and_plot_exp_nnds()

    def on_depth_button_clicked(self) -> None:
        """Ask the user to input the depth (nm) for a homogenous
        distribution simulation."""
        if self.mask_den_stack.currentIndex() == 0:
            return
        old_depth = self.depth
        depth, ok = QtWidgets.QInputDialog.getInt(
            self,
            "",
            "Input z range for simulation (nm)",
            value=100,
            min=1,
            max=100_000,
            step=10,
        )
        if ok:
            self.depth = depth
            self.depth_button.setText(f"Z range: {depth} nm")
            # if data is already available, adjust the observed densities,
            # assuming that only z range changes, not the xy area
            if self.check_exp_loaded() and self.dim_widget.currentIndex() == 1:
                for idx, target in enumerate(self.targets):
                    old_density = self.densities_spins[idx].value()
                    if old_depth is None:  # previously was 2D, now 3D
                        new_density = old_density / (self.depth / 1000)
                    else:  # previously was 3D, now 3D with different depth
                        new_density = (
                            old_density
                            / (self.depth / 1000)
                            * (old_depth / 1000)
                        )
                    self.densities_spins[idx].setValue(new_density)

    def load_densities_widgets(self) -> None:
        """Load the widgets for inputting observed densities of each
        target."""
        if not self.structures or not self.targets:
            return

        self.densities_box.remove_all_widgets()
        self.densities_spins = []
        for target in self.targets:
            target_spin = QtWidgets.QDoubleSpinBox(objectName=f"den{target}")
            target_spin.setRange(0.00, 10_000.00)
            target_spin.setDecimals(2)
            target_spin.setSingleStep(0.5)
            target_spin.setValue(100.00)
            target_spin.valueChanged.connect(self.on_density_changed)
            label = QtWidgets.QLabel(f"{target}:")
            label.setToolTip("Observed density of the given molecular target")
            self.densities_box.content_layout.addRow(
                QtWidgets.QLabel(f"{target}:"), target_spin
            )
            self.densities_spins.append(target_spin)

    def on_density_changed(self, *args, **kwargs):
        """Helper function to reset search space when densities
        change."""
        self.granularity = None
        self.n_sim_fit = None

    def load_exp_data_widgets(self) -> None:
        """Load the widgets to the load experimental data box."""
        if not self.structures or not self.targets:
            return

        self.load_exp_data_box.remove_all_widgets()
        self.load_exp_data_buttons = []
        for target in self.targets:
            target_button = QtWidgets.QPushButton(
                f"Load {target}", objectName=f"exp{target}"
            )
            target_button.setIcon(theme.icon("open"))
            target_button.setToolTip(
                f"Load experimental molecular map for {target} (.hdf5 file)."
            )
            target_button.released.connect(
                partial(self.load_exp_data, target_button.objectName())
            )
            self.load_exp_data_box.add_widget(
                target_button,
                self.load_exp_data_box.content_layout.rowCount(),
                0,
            )
            self.load_exp_data_buttons.append(target_button)

    def load_masks_widgets(self) -> None:
        """Load the widgets to the load masks box."""
        if not self.structures or not self.targets:
            return

        self.load_mask_box.remove_all_widgets()
        self.load_mask_buttons = []
        for target in self.targets:
            row = self.load_mask_box.content_layout.rowCount()
            target_button = QtWidgets.QPushButton(
                f"Load {target}", objectName=f"mask{target}"
            )
            target_button.setIcon(theme.icon("open"))
            target_button.setToolTip(f"Load mask for {target} (.npy file).")
            target_button.released.connect(
                partial(self.load_mask, target_button.objectName())
            )
            self.load_mask_box.add_widget(target_button, row, 0)
            self.load_mask_buttons.append(target_button)

    def load_label_unc_widgets(self) -> None:
        """Load the widgets to the load label uncertainty box."""
        if not self.structures or not self.targets:
            return

        self.label_unc_box.remove_all_widgets()
        self.label_unc_spins = []
        for target in self.targets:
            target_spin = QtWidgets.QDoubleSpinBox(objectName=f"lunc{target}")
            target_spin.setRange(0.01, 100.00)
            target_spin.setDecimals(2)
            target_spin.setSingleStep(0.5)
            target_spin.setValue(5.00)
            label = QtWidgets.QLabel(f"{target}:")
            label.setToolTip(
                "St. dev. of the Gaussian used to perturb molecule positions "
                "to simulate label uncertainty (nm)."
            )
            self.label_unc_box.content_layout.addRow(label, target_spin)
            self.label_unc_spins.append(target_spin)

    def load_le_widgets(self) -> None:
        """Load the widgets to the load labeling efficiency box."""
        if not self.structures or not self.targets:
            return

        self.le_box.remove_all_widgets()
        self.le_spins = []
        for target in self.targets:
            target_spin = QtWidgets.QDoubleSpinBox(objectName=f"le{target}")
            target_spin.setRange(0.00, 100.00)
            target_spin.setDecimals(2)
            target_spin.setSingleStep(0.5)
            target_spin.setValue(50.00)
            label = QtWidgets.QLabel(f"{target}:")
            label.setToolTip(
                "Labeling efficiency (%) for the given molecular target."
            )
            self.le_box.content_layout.addRow(label, target_spin)
            self.le_spins.append(target_spin)

    @check_structures_loaded
    def load_single_sim_n_str_widgets(self) -> None:
        """Load the widgets to the input numbers of structures for a
        single simulation box."""
        self.prop_str_input.remove_all_widgets()
        self.prop_str_input_spins = []
        for structure in self.structures:
            title = structure.title
            title_spin = QtWidgets.QDoubleSpinBox(objectName=f"pstr{title}")
            title_spin.setRange(0, 100)
            title_spin.setDecimals(2)
            title_spin.setSingleStep(1)
            title_spin.setValue(0)
            title_spin.valueChanged.connect(
                partial(self.check_prop_str_sum, name=title)
            )

            label = QtWidgets.QLabel(f"{title}:")
            column = 2 if len(self.prop_str_input_spins) % 2 else 0
            rowcount = self.prop_str_input.content_layout.rowCount()
            row = rowcount - 1 if column else rowcount

            self.prop_str_input.add_widget(label, row, column)
            self.prop_str_input.add_widget(title_spin, row, column + 1)
            self.prop_str_input_spins.append(title_spin)
        self.prop_str_input_spins[0].setValue(100)  # set the last value to 100

    def set_mask_den_stack(self, name: str):
        """Switches self.mask_den_stack to the mask stack or the
        homogenous distribution stack (observed densities)."""
        if name == "Masks":
            self.mask_den_stack.setCurrentIndex(0)
            self.mask_button.setChecked(True)
            self.depth_stack.setCurrentIndex(0)
        else:
            self.mask_den_stack.setCurrentIndex(1)
            self.rect_roi_button.setChecked(True)
            t = f"Z range: {self.depth} nm" if self.depth else "Z range (nm):"
            self.depth_button.setText(t)
            if self.dim_widget.currentIndex() == 0:
                self.depth_stack.setCurrentIndex(0)
            else:
                self.depth_stack.setCurrentIndex(1)

    @check_structures_loaded
    @check_exp_data_loaded
    def generate_search_space(self) -> None:
        """Generate combinations numbers of structures for fitting."""
        n_sim_fit, granularity, save, ok = GenerateSearchSpaceDialog.getParams(
            self
        )
        if not ok:
            return
        if save:  # get save path for saving search space
            out_path = (
                os.path.splitext(self.structures_path)[0] + "_search_space.csv"
            )
            save, ext = lib.get_save_filename_ext_dialog(
                self, "Save numbers of structures", out_path, filter="*.csv"
            )
            if not save:
                return
            self.window.pwd = os.path.dirname(save)
        self.n_sim_fit = n_sim_fit
        self.granularity = granularity
        self._show_search_space_path(None)
        self.n_sim_plot_spin.setValue(n_sim_fit)  # save in  NND plot settings

        # extract total number of molecules to simulate per target
        n_total = {}
        for target, le_spin in zip(self.targets, self.le_spins):
            n = len(self.exp_data[target])
            n_total[target] = int(n / (le_spin.value() / 100))
        self.n_total = deepcopy(n_total)

        # generate n structures (stoichiometry) search space
        self.N_structures_fit = spinna.generate_N_structures(
            deepcopy(self.structures), n_total, granularity, save=save
        )

        n = len(self.N_structures_fit[self.structures[0].title])
        estimated_time = self.estimate_fit_time(n)
        self.fit_button.setText(
            f"Find best fitting combination (# tested combinations: {n})"
            f"\nEstimated time: {estimated_time}"
        )

    def estimate_fit_time(self, n: int) -> str:
        """Estimate the time it takes to fit ``n`` combinations of
        numbers of structures, accounting for the currently selected
        fitting mode (brute-force / coarse-to-fine / Bayesian) and
        multiprocessing setting. Assumes that StructureMixer and other
        necessary parameters are set.

        Parameters
        ----------
        n : int
            Size of the search space (number of combinations).

        Returns
        -------
        estimated_time : str
            Human-readable estimate (e.g. ``"1h 23m 45s"``).
        """
        if n < 1:
            return "—"

        # prepare n structures for a single fit
        N_structures = np.zeros((1, len(self.structures)), dtype=np.int32)
        for i, structure in enumerate(self.structures):
            N_structures[0, i] = self.N_structures_fit[structure.title][0]

        # set up the mixer
        mixer = self.setup_mixer(mode="fit")
        if mixer is None:
            return "—"

        # measure the time of a single evaluation
        t0 = time.time()
        spinner = spinna.SPINNA(
            mixer=mixer,
            gt_coords=self.exp_data,
            N_sim=self.n_sim_fit,
        )
        _ = spinner.NN_scorer(N_structures)
        dt_single = time.time() - t0

        # number of evaluations and parallelism per fitting mode
        mode = self.settings_dialog.fitting_mode.currentText()
        use_parallel = self.settings_dialog.parallel_check.isChecked()
        if mode == "Coarse to fine":
            # coarse pass = 10% of the search space; the fine pass is
            # data-dependent — approximate it with the same count as
            # the coarse pass for a rough total
            n_coarse = max(2, int(n * 0.1))
            n_evals = 2 * n_coarse
            parallel = use_parallel
        elif mode == "Bayesian":
            # 20 initial + up to 80 GP-guided iterations (capped by n),
            # see spinna.SPINNA.fit_bayesian; single-threaded only
            n_evals = min(20 + 80, n)
            parallel = False
        else:  # "Brute force" (and fallback)
            n_evals = n
            parallel = use_parallel

        # 0.8 is a rough correction for the overhead of the worker
        # processes
        if parallel:
            total_dt = dt_single * n_evals / (lib.n_workers() * 0.8)
        else:
            total_dt = dt_single * n_evals

        return self._format_duration(total_dt)

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Format ``seconds`` as a compact string (e.g. ``"1h 23m 45s"``,
        ``"2m 15s"``, ``"45s"``)."""
        if seconds < 1:
            return "<1s"
        total = int(round(seconds))
        h, rem = divmod(total, 3600)
        m, s = divmod(rem, 60)
        if h:
            return f"{h}h {m:02d}m {s:02d}s"
        if m:
            return f"{m}m {s:02d}s"
        return f"{s}s"

    def _show_search_space_path(self, path: str | None) -> None:
        """Show the file the search space was loaded from (``path``) in
        the tooltip of the load button, or the default tooltip if the
        search space was not loaded from a file (``None``)."""
        if path is None:
            self.load_search_space_button.setToolTip(
                "Load a previously generated search space from a .csv file."
            )
        else:
            _show_loaded_path(self.load_search_space_button, path)

    @check_structures_loaded
    def load_search_space(self) -> None:
        """Load combinations of numbers of structures for fitting."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load numbers of structures",
            directory=self.window.pwd,
            filter="*.csv",
        )
        if path:
            self.window.pwd = os.path.dirname(path)
            try:
                df = pd.read_csv(path)
            except lib.FILE_LOAD_ERRORS as error:
                lib.show_load_error(self, path, error)
                return
            # check if the structure titles are the same as the ones loaded
            loaded = df.columns
            titles = [_.title for _ in self.structures]
            if len(loaded) == len(titles) * 2 and all(
                [f"N_{t}" in loaded for t in titles]
            ):  # check that all titles are present
                n_sim_fit, ok = QtWidgets.QInputDialog.getInt(
                    self,
                    "",
                    "Input number of simulations",
                    value=10,
                    min=1,
                    max=100000,
                    step=1,
                )
                if not ok:  # canceled: keep the current search space
                    return

                self.N_structures_fit = {
                    structure_name: np.int32(df[f"N_{structure_name}"])
                    for structure_name in titles
                }
                self.n_sim_fit = n_sim_fit
                self.granularity = "loaded from file"
                self._show_search_space_path(path)
                # update the generate n structures button
                n = len(self.N_structures_fit[self.structures[0].title])
                estimated_time = self.estimate_fit_time(n)
                self.fit_button.setText(
                    "Find best fitting combination (# tested combinations:"
                    f" {n})\nEstimated time: {estimated_time}"
                )
            else:  # display a warning
                message = (
                    "The titles of the previously loaded structures do not"
                    " correspond to the titles of the structures in the file."
                )
                QtWidgets.QMessageBox.warning(self, "Warning", message)
                return

    @check_structures_loaded
    @check_exp_data_loaded
    @check_search_space_loaded
    def fit_n_str(self) -> None:
        """Find the best fitting combination of numbers of structures to
        the experimental data."""
        self.mixer = self.setup_mixer(mode="fit")
        if self.mixer is None:
            return

        save = ""
        if self.save_fit_results_check.isChecked():
            out_path = (
                os.path.splitext(self.structures_path)[0] + "_fit_scores.csv"
            )
            save, ext = lib.get_save_filename_ext_dialog(
                self, "Save fitting scores", out_path, filter="*.csv"
            )
            if not save:
                return
            self.window.pwd = os.path.dirname(save)
        spinner = spinna.SPINNA(
            mixer=self.mixer,
            gt_coords=self.exp_data,
            N_sim=self.n_sim_fit,
        )
        progress = lib.ProgressDialog(
            "Preparing fit, please wait...", 0, 0, self
        )
        progress.set_value(0)
        progress.show()
        fitting_mode = {
            "Coarse to fine": "coarse-to-fine",
            "Bayesian": "bayesian",
            "Brute force": "brute-force",
        }[self.settings_dialog.fitting_mode.currentText()]
        try:
            self.opt_props, self.current_score = spinner.fit(
                self.N_structures_fit,
                fitting_mode=fitting_mode,
                save=save,
                parallel=self.settings_dialog.parallel_check.isChecked(),
                bootstrap=self.bootstrap_check.isChecked(),
                progress=progress,
            )
        finally:
            progress.close()
        self.best_score = self.current_score

        # update widgets and plot the best fitting stoichiometry
        self.update_prop_str_input_spins(self.opt_props)
        self.display_proportions(self.opt_props)
        self.save_fit_results()
        self.mixer = self.setup_mixer(mode="single_sim")
        self.sim_and_plot_NND()

    def batch_analysis(self) -> None:
        """Open the batch analysis dialog (column reference, template)
        and run a parameters file if requested."""
        dialog = BatchAnalysisDialog(self)
        dialog.exec()
        if dialog.run_requested:
            self.run_batch_analysis()

    def batch_template_row(self) -> dict:
        """One row of a batch analysis parameters file from the current
        settings; cells that cannot be filled are empty strings."""
        targets = self.targets or ["TARGET"]
        row: dict = {"structures_filename": self.structures_path}
        for target in targets:
            row[f"exp_data_{target}"] = self.exp_data_paths.get(target, "")
        masks = self.mask_den_stack.currentIndex() == 0
        if masks:
            for target in targets:
                row[f"mask_filename_{target}"] = self.mask_paths.get(
                    target, ""
                )
        for i, target in enumerate(targets):
            if i < len(self.le_spins):
                row[f"le_{target}"] = self.le_spins[i].value()
                row[f"label_unc_{target}"] = self.label_unc_spins[i].value()
            else:
                row[f"le_{target}"] = ""
                row[f"label_unc_{target}"] = ""
        if not masks:
            row.update(self._batch_template_roi())
        plot = self.nn_plot_settings_dialog
        nn_plotted = [spin.value() for spin in plot.nn_counts.values()]
        row.update(
            {
                "granularity": (
                    self.granularity
                    if isinstance(self.granularity, int)
                    else 21
                ),
                "sim_repeats": self.n_sim_fit or 10,
                "save_filename": "run_1",
                "NND_bin": plot.binsize_exp.value(),
                "NND_maxdist": plot.max_dist.value(),
                "nn_plotted": max(nn_plotted) if nn_plotted else 4,
                "rotation_mode": ["2D", "3D", "None"][
                    self.settings_dialog.rot_dim_widget.currentIndex()
                ],
                "fitting_mode": {
                    "Coarse to fine": "coarse-to-fine",
                    "Bayesian": "bayesian",
                    "Brute force": "brute-force",
                }[self.settings_dialog.fitting_mode.currentText()],
                "le_fitting": 0,
            }
        )
        return row

    def _batch_template_roi(self) -> dict:
        """``area`` (2D) or ``volume`` and ``z_range`` (3D) of the
        homogeneous distribution, empty if they are not known yet. In
        2D, an empty area is read from the data by the batch analysis
        if Render saved it."""
        is_3d = self.dim_widget.currentIndex() == 1
        empty = {"volume": "", "z_range": ""} if is_3d else {"area": ""}
        if not self.targets or not self.densities_spins:
            return empty
        target = self.targets[0]
        density = self.densities_spins[0].value()
        if density == 0 or target not in self.exp_data:
            return empty
        # observed density (um^-2 in 2D, um^-3 in 3D) of the loaded
        # molecules
        size = len(self.exp_data[target]) / density
        if is_3d:
            if self.depth is None:
                return empty
            return {"volume": round(size, 4), "z_range": self.depth}
        return {"area": round(size, 4)}

    def save_batch_template(self) -> None:
        """Save a batch analysis parameters file with one row from the
        current settings."""
        path, ext = lib.get_save_filename_ext_dialog(
            self,
            "Save batch analysis template",
            os.path.join(self.window.pwd, "spinna_batch.csv"),
            filter="*.csv",
        )
        if not path:
            return
        self.window.pwd = os.path.dirname(path)
        row = self.batch_template_row()
        # "None" must stay a string, see spinna._spinna_validate_parameters
        pd.DataFrame([row]).to_csv(path, index=False)
        empty = [k for k, v in row.items() if v == "" and k != "area"]
        message = (
            f"Saved the template to:\n{path}\n\nEach row is one run;"
            " copy the row to add runs and give each one its own"
            " save_filename."
        )
        if empty:
            message += "\n\nFill in the empty cells: " + ", ".join(empty) + "."
        if not self.targets:
            message += (
                "\n\nNo structures are loaded: replace TARGET in the"
                " column names with the names of the molecular targets."
            )
        QtWidgets.QMessageBox.information(self, "Batch analysis", message)

    def run_batch_analysis(self) -> None:
        """Run SPINNA batch analysis on a parameters file (.csv), see
        ``picasso.spinna.batch_analysis``."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load batch analysis parameters",
            directory=self.window.pwd,
            filter="*.csv",
        )
        if not path:
            return
        self.window.pwd = os.path.dirname(path)
        parallel = self.settings_dialog.parallel_check.isChecked()
        bootstrap = self.bootstrap_check.isChecked()

        def compute(progress):
            return spinna.batch_analysis(
                path,
                parallel=parallel,
                bootstrap=bootstrap,
                progress=progress,
            )

        def finished(result):
            result_dir, summary = result
            box = QtWidgets.QMessageBox(self)
            box.setWindowTitle("Batch analysis")
            box.setIcon(QtWidgets.QMessageBox.Icon.Information)
            box.setText(
                f"Batch analysis of {len(summary)} row(s) finished. The"
                f" results are saved in:\n{result_dir}"
            )
            open_button = box.addButton(
                "Open folder", QtWidgets.QMessageBox.ButtonRole.ActionRole
            )
            box.addButton(QtWidgets.QMessageBox.StandardButton.Ok)
            lib_qt.fit_button_labels(box)
            box.exec()
            if box.clickedButton() is open_button:
                QtGui.QDesktopServices.openUrl(
                    QtCore.QUrl.fromLocalFile(result_dir)
                )

        lib_qt.run_task(
            compute,
            "SPINNA batch analysis",
            self,
            finished,
            title="Batch analysis",
        )

    def update_prop_str_input_spins(
        self, prop_str: lib.FloatArray1D | lib.FloatArray2D
    ) -> None:
        """Update the values of the input proportions of structures
        for a single simulation and adds a button to retrieve these
        results."""
        # extract the mean values if bootstrap was used (then a tuple
        # with mean and std is given)
        if len(np.asarray(prop_str).shape) == 2:
            prop_str = prop_str[0]

        # update spin boxes
        for i, ps in enumerate(prop_str):
            spin = self.prop_str_input_spins[i]
            spin.blockSignals(True)
            spin.setValue(ps)
            spin.blockSignals(False)

        # delete the restart button in the box if there is any
        button = [
            self.prop_str_input.content_layout.itemAt(i).widget()
            for i in range(self.prop_str_input.content_layout.count())
            if isinstance(
                self.prop_str_input.content_layout.itemAt(i).widget(),
                QtWidgets.QPushButton,
            )
        ]
        if button:
            button[0].setParent(None)

        # add a push button to retrieve the results
        button = QtWidgets.QPushButton("Best fitting combination")

        def retrieve_results():
            for i, ps in enumerate(prop_str):
                spin = self.prop_str_input_spins[i]
                spin.blockSignals(True)
                spin.setValue(ps)
                spin.blockSignals(False)

        button.released.connect(retrieve_results)
        self.prop_str_input.add_widget(
            button, self.prop_str_input.content_layout.rowCount(), 0, 1, 2
        )

    def display_proportions(
        self, prop_str: lib.FloatArray1D | lib.FloatArray2D
    ) -> None:
        """Display the proportions of the best fitting numbers of
        structures."""
        # different display if bootstrap results are to be displayed
        # or not
        text = ""
        if len(np.asarray(prop_str).shape) == 2:  # bootstrap
            for structure, mean, std in zip(self.structures, *prop_str):
                text += f"{structure.title} - {mean:.2f}% +/- {std:.2f}%, "
        else:  # single fit, no bootstraping
            for structure, prop in zip(self.structures, prop_str):
                text += f"{structure.title} - {prop:.2f}%, "
        text = text[:-2]  # remove last comma and space
        self.fit_results_display.setText(text)

    def save_fit_results(self) -> None:
        """Save fit results in .txt with all parameters used."""
        metadata = self.summarize_fit_results()
        out_path = (
            os.path.splitext(self.structures_path)[0] + "_fit_summary.txt"
        )
        path, _ = lib.get_save_filename_ext_dialog(
            self, "Save fitting summary", out_path, filter="*.txt"
        )
        if path:
            self.window.pwd = os.path.dirname(path)
            with open(path, "w") as f:
                for key, value in metadata.items():
                    f.write(f"{key}: {value}\n")

    def _extract_relative_props_for_target(self, metadata: dict) -> dict:
        """Extract the relative proportions of structures for a given
        target and format them in a string for display and saving in
        the summary file."""
        if len(self.targets) > 1:
            for target in self.targets:
                if isinstance(self.opt_props, tuple):
                    rel_props = self.mixer.convert_props_for_target(
                        self.opt_props[0],
                        target,
                        self.n_total,
                    )
                    rel_props_sd = self.mixer.convert_props_for_target(
                        self.opt_props[1],
                        target,
                        self.n_total,
                    )
                else:
                    rel_props = self.mixer.convert_props_for_target(
                        self.opt_props,
                        target,
                        self.n_total,
                    )
                idx_valid = np.where(rel_props != np.inf)[0]
                if isinstance(self.opt_props, tuple):
                    value = ", ".join(
                        [
                            f"{self.structures[i].title}: {rel_props[i]:.2f}% "
                            f"+/- {rel_props_sd[i]:.2f}%"
                            for i in idx_valid
                        ]
                    )
                else:
                    value = ", ".join(
                        [
                            f"{self.structures[i].title}: {rel_props[i]:.2f}%"
                            for i in idx_valid
                        ]
                    )
                metadata[f"Relative proportions of {target} in"] = value
        return metadata

    def _nn_counts_summary(self, metadata: dict) -> dict:
        """Extract number of neighbors considered at fitting."""
        for i, t1 in enumerate(self.mixer.targets):
            for t2 in self.mixer.targets[i:]:
                key = f"{t1}-{t2}"
                metadata[f"Number of neighbors considered ({key})"] = (
                    self.mixer.get_neighbor_counts(t1, t2)
                )
        return metadata

    def summarize_fit_results(self) -> None:
        """Summarize fit results and parameters in a dictionary.

        Returns
        -------
        metadata : dict
            Dictionary with all parameters used and fit results.
        """
        metadata = {}
        metadata["Date"] = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        metadata["File location of structures"] = self.structures_path
        metadata["Molecular targets"] = ", ".join(self.targets)
        metadata["Number of simulations"] = self.n_sim_fit
        metadata["Parameter search space granularity"] = self.granularity
        metadata["Dimensionality"] = self.dim_widget.currentText()
        metadata["Rotations mode"] = (
            self.settings_dialog.rot_dim_widget.currentText()
        )
        for t_idx, target in enumerate(self.targets):
            metadata[f"File location of experimental data ({target})"] = (
                self.exp_data_paths[target]
            )
            metadata[f"Label uncertainties (nm) ({target})"] = (
                self.label_unc_spins[t_idx].value()
            )
            metadata[f"Labeling efficiencies (%) ({target})"] = self.le_spins[
                t_idx
            ].value()
        # masked used / observed density
        if self.mask_den_stack.currentIndex() == 0:  # mask
            for target in self.targets:
                metadata[f"Mask ({target})"] = self.mask_paths[target]
        else:
            for target, den_spin in zip(self.targets, self.densities_spins):
                if self.dim_widget.currentIndex() == 0:  # 2D
                    label = f"Observed density (um^-2) ({target})"
                if self.dim_widget.currentIndex() == 1:  # 3D
                    label = f"Observed density (um^-3) ({target})"
                metadata[label] = den_spin.value()
            metadata["Simulated FOV (um)"] = " x ".join(
                [str(_ / 1e3) for _ in self.mixer.roi if _ is not None]
            )
        # fit results
        metadata["Best fitting proportions (%)"] = (
            self.fit_results_display.text().replace("\n", "")
        )
        metadata[
            "Best fitting score (Kolmogorov-Smirnov 2 sample test statistic)"
        ] = self.best_score
        metadata = self._extract_relative_props_for_target(metadata)
        metadata = self._nn_counts_summary(metadata)
        return metadata

    @check_structures_loaded
    @check_exp_data_loaded
    @check_search_space_loaded
    def compare_models(self) -> None:
        """Open the dialog to compare the goodness of fit for
        different models of structures and runs the test."""
        if not isinstance(self.granularity, int):
            message = (
                "Please generate the search space first.\n"
                "Loading a search space is not allowed to compare models."
            )
            QtWidgets.QMessageBox.warning(self, "Warning", message)
            return
        (models, model_names, label_unc, save_scores, ok) = (
            CompareModelsDialog.getParams(self, self.targets)
        )
        if not ok or not models:
            return

        # check if the molecules are to be saved
        savedir = ""
        if save_scores:
            savedir = QtWidgets.QFileDialog.getExistingDirectory(
                self,
                "Choose folder to save scores",
                os.path.dirname(self.structures_path),
            )
            if not savedir:
                return

        # set up the mixer so that it's easier to extract parameters
        # for model comparison
        base_mixer = self.setup_mixer(mode="fit")
        if base_mixer is None:  # if there's an error, return
            return

        progress = lib.ProgressDialog(
            "Comparing models, please wait...", 0, 1, self
        )
        fitting_mode = {
            "Coarse to fine": "coarse-to-fine",
            "Bayesian": "bayesian",
            "Brute force": "brute-force",
        }[self.settings_dialog.fitting_mode.currentText()]
        try:
            _, idx, best_label_unc, best_mixer, opt_props = (
                spinna.compare_models(
                    models=models,
                    exp_data=self.exp_data,
                    granularity=self.granularity,
                    label_unc=label_unc,
                    le=base_mixer.le,
                    N_sim=self.n_sim_fit,
                    mask_dict=base_mixer.mask_dict,
                    width=base_mixer.roi[0],
                    height=base_mixer.roi[1],
                    depth=base_mixer.roi[2],
                    random_rot_mode=base_mixer.random_rot_mode,
                    parallel=self.settings_dialog.parallel_check.isChecked(),
                    savedir=savedir,
                    progress=progress,
                    fitting_mode=fitting_mode,
                )
            )
        finally:
            progress.close()

        # load the structures and label_unc and display in the NN plot
        # without overwriting other attributes
        for spin, l_unc in zip(self.label_unc_spins, best_label_unc.values()):
            spin.setValue(l_unc)
        self.structures = best_mixer.structures
        self.mixer = best_mixer
        self.mixer.nn_counts = {
            name: self.nn_plot_settings_dialog.nn_counts[name].value()
            for name in self.nn_plot_settings_dialog.nn_counts.keys()
        }
        self.load_single_sim_n_str_widgets()
        self.settings_dialog.update_neighbors_widgets()
        self.nn_plot_settings_dialog.update_neighbors_widgets()

        # display the results
        self.update_prop_str_input_spins(opt_props)
        self.sim_and_plot_NND()
        text = f"Best fitting model: {model_names[idx]}, already loaded."
        self.fit_results_display.setText(text)

    @check_structures_loaded
    @check_exp_data_loaded
    @check_search_space_loaded
    def fit_le(self) -> None:
        """Open the Fit LE dialog and run the LE fit."""
        if len(self.targets) != 2:
            QtWidgets.QMessageBox.warning(
                self,
                "Warning",
                "Fit LE requires exactly two molecular targets.",
            )
            return
        if not isinstance(self.granularity, int):
            QtWidgets.QMessageBox.warning(
                self,
                "Warning",
                "Please generate the search space first.",
            )
            return

        distances, label_unc, savedir, ok = FitLEDialog.getParams(self, self)
        if not ok:
            return
        if len(distances) == 0:
            QtWidgets.QMessageBox.warning(
                self, "Warning", "No heterodimer distances specified."
            )
            return

        # snapshot the search-space inputs — compare_models mutates the
        # label_unc dict in place, so we keep a copy for the summary
        label_unc_input = {t: list(v) for t, v in label_unc.items()}
        distances_input = list(distances)

        base_mixer = self.setup_mixer(mode="fit")
        if base_mixer is None:
            return

        progress = lib.ProgressDialog("Fitting LE, please wait...", 0, 1, self)
        fitting_mode = {
            "Coarse to fine": "coarse-to-fine",
            "Bayesian": "bayesian",
            "Brute force": "brute-force",
        }[self.settings_dialog.fitting_mode.currentText()]

        bootstrap = self.bootstrap_check.isChecked()
        try:
            fitted = spinna.fit_le(
                target_a=self.targets[0],
                target_b=self.targets[1],
                exp_data=self.exp_data,
                granularity=self.granularity,
                label_unc=label_unc,
                distances=distances,
                N_sim=self.n_sim_fit,
                mask_dict=base_mixer.mask_dict,
                width=base_mixer.roi[0],
                height=base_mixer.roi[1],
                depth=base_mixer.roi[2],
                random_rot_mode=base_mixer.random_rot_mode,
                parallel=self.settings_dialog.parallel_check.isChecked(),
                savedir=savedir,
                progress=progress,
                fitting_mode=fitting_mode,
                bootstrap=bootstrap,
            )
        finally:
            progress.close()
        le_values, best_lunc, best_d, score, props, best_mixer = fitted[:6]
        le_std = fitted[6] if bootstrap else None

        # push fitted label_unc back into the simulations-tab spin boxes
        for spin, l in zip(self.label_unc_spins, best_lunc.values()):
            spin.setValue(l)

        # adopt the best fitting structures so subsequent simulations
        # use them (mirrors what compare_models does); preserve the
        # original structure titles by matching role (monomer A,
        # monomer B, heterodimer)
        self._restore_le_structure_titles(best_mixer.structures)
        self.structures = best_mixer.structures
        self.mixer = best_mixer
        self.mixer.nn_counts = {
            name: self.nn_plot_settings_dialog.nn_counts[name].value()
            for name in self.nn_plot_settings_dialog.nn_counts.keys()
        }
        self.load_single_sim_n_str_widgets()
        self.settings_dialog.update_neighbors_widgets()
        self.nn_plot_settings_dialog.update_neighbors_widgets()

        # populate the results readout and the proportion spin boxes
        self.opt_props = props
        self.best_score = score
        self.update_prop_str_input_spins(props)
        lunc_text = ", ".join(
            f"{t}={float(v):.2f} nm" for t, v in best_lunc.items()
        )
        le_text = ", ".join(
            f"LE {t}: {le_values[t]:.1f}%"
            + (f" +/- {le_std[t]:.1f}%" if le_std is not None else "")
            for t in self.targets
        )
        text = f"{le_text}, distance: {best_d:.2f} nm, label_unc: {lunc_text}"
        self.fit_results_display.setText(text)

        # save a .txt summary of the fit
        self._save_le_fit_summary(
            le_values=le_values,
            le_std=le_std,
            best_lunc=best_lunc,
            best_d=best_d,
            score=score,
            props=props,
            label_unc_input=label_unc_input,
            distances_input=distances_input,
        )

        # run a single simulation and display the simulated/experimental
        # NNDs
        for spin in self.le_spins:
            spin.setValue(100)
        n_total = {
            target: int(len(self.exp_data[target]) / (le_spin.value() / 100))
            for target, le_spin in zip(self.targets, self.le_spins)
        }
        self.n_total = deepcopy(n_total)
        self.N_structures_fit = spinna.generate_N_structures(
            deepcopy(self.structures), n_total, self.granularity
        )
        self.mixer = self.setup_mixer(mode="single_sim")
        self.sim_and_plot_NND()

    def _restore_le_structure_titles(self, new_structures: list) -> None:
        """Rename ``new_structures`` in place so each one inherits the
        title of the original Fit LE structure with the same role
        (monomer A, monomer B, or heterodimer)."""
        target_a, target_b = self.targets[0], self.targets[1]
        original_titles = {}
        for s in self.structures:
            if len(s.targets) == 1 and s.targets[0] == target_a:
                original_titles["A"] = s.title
            elif len(s.targets) == 1 and s.targets[0] == target_b:
                original_titles["B"] = s.title
            elif len(s.targets) == 2:
                original_titles["AB"] = s.title
        for s in new_structures:
            if len(s.targets) == 1 and s.targets[0] == target_a:
                s.title = original_titles.get("A", s.title)
            elif len(s.targets) == 1 and s.targets[0] == target_b:
                s.title = original_titles.get("B", s.title)
            elif len(s.targets) == 2:
                s.title = original_titles.get("AB", s.title)

    def _save_le_fit_summary(
        self,
        *,
        le_values: dict,
        le_std: dict | None,
        best_lunc: dict,
        best_d: float,
        score: float,
        props,
        label_unc_input: dict,
        distances_input,
    ) -> None:
        """Write a .txt summary of the Fit LE results, mirroring the
        format produced by ``save_fit_results`` for the stoichiometry
        fit; with bootstrapping (``le_std``), each LE is given as
        "mean +/- s.d."."""
        metadata = {
            "Date": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
            "Molecular targets": ", ".join(self.targets),
            "Number of simulations": self.n_sim_fit,
            "Parameter search space granularity": self.granularity,
            "Dimensionality": self.dim_widget.currentText(),
            "Rotations mode": (
                self.settings_dialog.rot_dim_widget.currentText()
            ),
            "Fitting mode": (self.settings_dialog.fitting_mode.currentText()),
        }
        for target in self.targets:
            metadata[f"File location of experimental data ({target})"] = (
                self.exp_data_paths[target]
            )
        for target in self.targets:
            metadata[f"Label-uncertainty search space (nm) ({target})"] = (
                ", ".join(f"{float(v):.2f}" for v in label_unc_input[target])
            )
            metadata[f"Fitted label uncertainty (nm) ({target})"] = (
                f"{float(best_lunc[target]):.4f}"
            )
        metadata["Heterodimer distance search space (nm)"] = ", ".join(
            f"{float(v):.2f}" for v in distances_input
        )
        metadata["Fitted heterodimer distance (nm)"] = f"{best_d:.4f}"
        for target in self.targets:
            le_text = f"{float(le_values[target]):.2f}"
            if le_std is not None:
                le_text += f" +/- {float(le_std[target]):.2f}"
            metadata[f"Fitted labeling efficiency (%) ({target})"] = le_text
        metadata["Best fitting structure proportions (%)"] = ", ".join(
            f"{structure.title}: {float(p):.2f}"
            for structure, p in zip(self.structures, props)
        )
        metadata[
            "Best fitting score (Kolmogorov-Smirnov 2 sample test statistic)"
        ] = score

        suggested = os.path.join(
            self.window.pwd or os.getcwd(), "fit_le_summary.txt"
        )
        path, _ = lib.get_save_filename_ext_dialog(
            self, "Save Fit LE summary", suggested, filter="*.txt"
        )
        if path:
            self.window.pwd = os.path.dirname(path)
            with open(path, "w") as f:
                for key, value in metadata.items():
                    f.write(f"{key}: {value}\n")

    @check_structures_loaded
    def single_sim_n_total(self) -> int:
        """Find the total number of molecules for a single simulation.
        Either take the number of molecules from experimental data
        (masked) or from input observed densities and the
        area / volume. Note that the total number of molecules is
        adjusted for labeling efficiency, i.e., it is the number of
        observed molecules divided by the LE.

        Returns
        -------
        n_total : int
            Total number of molecules to simulate.
        """
        if self.check_exp_loaded():
            n_total = int(
                sum(
                    [
                        len(self.exp_data[t]) / self.le_spins[i].value() * 100
                        for i, t in enumerate(self.targets)
                    ]
                )
            )
        else:  # observed densities over the simulated ROI
            width, height, depth = self.mixer.roi
            if depth is None:
                roi_size = width * height * 1e-6  # um^2
            else:
                roi_size = width * height * depth * 1e-9  # um^3
            n_total = int(
                sum(
                    [
                        den_spin.value() * roi_size / le_spin.value() * 100
                        for den_spin, le_spin in zip(
                            self.densities_spins, self.le_spins
                        )
                    ]
                )
            )
        return n_total

    @check_structures_loaded
    def run_single_sim(self) -> None:
        """Run a single simulation and plot NNDs."""
        # check input proportions sum to 100%
        ok, sum_ = self.check_input_props()
        if not ok:
            message = (
                "The input proportions do not sum to 100%.\n"
                f"Sum of proportions: {sum_}%"
            )
            QtWidgets.QMessageBox.warning(self, "Warning", message)
            return

        # without experimental data, the numbers of molecules come from
        # the observed densities, which are not used with masks
        if (
            self.mask_den_stack.currentIndex() == 0
            and not self.check_exp_loaded()
        ):
            message = (
                "Simulating in masks requires experimental data to find the"
                " numbers of molecules. Please load experimental data or"
                " simulate a homogeneous distribution."
            )
            QtWidgets.QMessageBox.information(self, "Warning", message)
            return

        # create the mixer instance (refuses e.g. missing masks)
        mixer = self.setup_mixer(mode="single_sim")
        if mixer is None:
            return

        # check if the molecules are to be saved; asked only once the
        # simulation can run
        path = ""
        if self.save_sim_result_check.isChecked():
            out_path = os.path.splitext(self.structures_path)[0] + "_sim.hdf5"
            path, _ = lib.get_save_filename_ext_dialog(
                self,
                "Save positions of simulated molecules",
                out_path,
                filter=".hdf5",
            )
            if not path:
                return
            self.window.pwd = os.path.dirname(path)
        self.mixer = mixer

        # run the simulation
        self.sim_and_plot_NND()
        if path:  # run a single simulation and save the molecules
            props = np.array([_.value() for _ in self.prop_str_input_spins])
            n_total = self.single_sim_n_total()
            n_str = self.mixer.convert_props_to_counts(props, n_total)
            pixelsize = self._save_pixelsize()
            if pixelsize is None:  # the pixel size prompt was canceled
                return
            all_locs = self.mixer.run_simulation(N_structures=n_str)
            self.mixer.save(path, all_locs, pixelsize=pixelsize)

    def _save_pixelsize(self) -> float | None:
        """The camera pixel size (nm) written to the metadata of saved
        simulated molecules: the one of the masks when the simulation
        uses them, else the one asked for once per session. None if the
        question was canceled."""
        if self.mask_den_stack.currentIndex() == 0 and self.mask_infos:
            info = next(iter(self.mask_infos.values()))
            pixelsize = info.get("Camera pixelsize (nm)")
            if pixelsize is not None:
                return float(pixelsize)
        if self._sim_pixelsize is None:
            value, ok = QtWidgets.QInputDialog.getDouble(
                self,
                "Camera pixel size",
                "Camera pixel size (nm) recorded in the metadata of the "
                "saved molecules\n(Picasso: Render needs it to display "
                "them):",
                130.0,
                0.01,
                1e6,
                2,
            )
            if not ok:
                return None
            self._sim_pixelsize = float(value)
        return self._sim_pixelsize

    @check_structures_loaded
    def sim_and_plot_NND(self) -> None:
        """Simulate and plot nearest neighbor distances of simulated
        molecules.

        Takes the numbers of structures from the single simulation box.
        Number of simulations and plotting parameters are taken from
        the NND plotting box."""
        n_sim = self.n_sim_plot_spin.value()
        prop_str = np.array([_.value() for _ in self.prop_str_input_spins])
        n_total = self.single_sim_n_total()
        n_str = self.mixer.convert_props_to_counts(prop_str, n_total)
        plot_params = self.nn_plot_settings_dialog.extract_params()
        if not plot_params:  # invalid plot settings, a warning was shown
            return
        show_exp = self.check_exp_loaded()

        # extract NNDs from simulated data
        dist_sim = spinna.get_NN_dist_simulated(
            n_str,
            n_sim,
            self.mixer,
            duplicate=True,
        )
        if show_exp:  # get the simulation's fitting score:
            exp_data = self.exp_data
            # a 2D homogeneous simulation of 3D data is compared in xy,
            # as in spinna.SPINNA
            if self.mixer.roi[0] is not None and self.mixer.roi[2] is None:
                exp_data = {t: c[:, :2] for t, c in exp_data.items()}
            dist_exp = spinna.get_NN_dist_experimental(
                exp_data, mixer=self.mixer, duplicate=True
            )
            self.current_score = spinna.NND_score(dist_exp, dist_sim)
            if self.nn_plot_settings_dialog.rehist_exp:
                self.hist_and_plot_exp_nnds()

        # histogram simulated distances
        self.nnd_hist_data_sim = []
        for i, (t1, t2, _) in enumerate(
            self.mixer.get_neighbor_idx(duplicate=True)
        ):
            current_hist_data = {"bins": [], "counts": []}
            n_neighbors = dist_sim[i].shape[1]
            for n in range(n_neighbors):
                data = dist_sim[i][:, n]
                counts, bins = np.histogram(
                    data,
                    bins=np.arange(0, 1000, plot_params["binsize_sim"]),
                    density=data.size > 0,  # avoid division by zero
                )
                current_hist_data["bins"].append(bins)
                current_hist_data["counts"].append(counts)
            self.nnd_hist_data_sim.append(current_hist_data)

        # display the first plot
        self.display_current_nnd_plot()

    @check_exp_data_loaded
    def hist_and_plot_exp_nnds(self) -> None:
        """Histogram NNDs of experimental data only, according to the
        chosen plot settings and display the current NND plot."""
        plot_params = self.nn_plot_settings_dialog.extract_params()
        if not plot_params:  # invalid plot settings, a warning was shown
            return
        self.nnd_hist_data_exp = []
        for i, t1 in enumerate(self.targets):
            for t2 in self.targets[i:]:
                hist_data_t1t2 = self.hist_exp_nnds(t1, t2, plot_params)
                self.nnd_hist_data_exp.append(hist_data_t1t2)
                if t1 != t2:  # also do t2 -> t1
                    hist_data_t2t1 = self.hist_exp_nnds(t2, t1, plot_params)
                    self.nnd_hist_data_exp.append(hist_data_t2t1)
        self.display_current_nnd_plot()

    def hist_exp_nnds(self, t1: str, t2: str, plot_params: dict) -> dict:
        """Histogram experimental NNDs for a given target pair."""
        current_hist_data = {"bins": [], "counts": []}
        exp1 = self.exp_data[t1]
        exp2 = self.exp_data[t2]
        if self.dim_widget.currentIndex() == 0 and exp1.shape[1] == 3:
            exp1 = exp1[:, :2]
        if self.dim_widget.currentIndex() == 0 and exp2.shape[1] == 3:
            exp2 = exp2[:, :2]
        n_neighbors = plot_params["nn_counts"][f"{t1}-{t2}"].value()
        dist = spinna.get_NN_dist(
            exp1, exp2, n_neighbors, exclude_self=t1 == t2
        )
        for n in range(n_neighbors):
            data = dist[:, n]
            counts, bins = np.histogram(
                data,
                bins=np.arange(0, 1000, plot_params["binsize_exp"]),
                density=data.size > 0,  # avoid division by zero
            )
            current_hist_data["bins"].append(bins)
            current_hist_data["counts"].append(counts)
        return current_hist_data

    def _setup_rot_mode_and_nn_counts(
        self, mode: Literal["fit", "single_sim"]
    ) -> tuple[Literal["2D", "3D", None], dict | str]:
        rot_mode = ["2D", "3D", None][
            self.settings_dialog.rot_dim_widget.currentIndex()
        ]
        if mode == "fit":
            if self.settings_dialog.auto_nn_check.isChecked():
                nn_counts = "auto"
            else:
                nn_counts = {
                    name: self.settings_dialog.nn_counts[name].value()
                    for name in self.settings_dialog.nn_counts.keys()
                }
        elif mode == "single_sim":
            nn_counts = {
                name: self.nn_plot_settings_dialog.nn_counts[name].value()
                for name in self.nn_plot_settings_dialog.nn_counts.keys()
            }
        return rot_mode, nn_counts

    def _setup_label_unc_and_le(self) -> tuple[dict, dict]:
        label_unc = {}
        le = {}
        for target, label_spin, le_spin in zip(
            self.targets,
            self.label_unc_spins,
            self.le_spins,
        ):
            label_unc[target] = label_spin.value()
            le[target] = le_spin.value() / 100
        return label_unc, le

    def _setup_roi(
        self,
    ) -> tuple[float | None, float | None, float | None, dict | None]:
        fail_return = (None, None, None, None)
        if self.mask_den_stack.currentIndex() == 0:  # masks
            width, height, depth = [None, None, None]
            # check that all masks are loaded
            ok = self.check_masks_loaded()
            if ok:
                mask_dict = {"mask": self.masks, "info": self.mask_infos}
            else:
                message = "Please load all masks."
                QtWidgets.QMessageBox.information(self, "Warning", message)
                return fail_return

        elif self.mask_den_stack.currentIndex() == 1:  # densities
            if self.dim_widget.currentIndex() == 1 and self.depth is None:
                message = (
                    "Please enter depth for the homogeneously distributed"
                    " simulation. To do this, please click the"
                    ' "Z range (nm)" button above.'
                )
                QtWidgets.QMessageBox.information(self, "Warning", message)
                return fail_return
            mask_dict = None
            width, height, depth = self.find_roi()
            if width is None:
                return fail_return
        return width, height, depth, mask_dict

    @check_structures_loaded
    def setup_mixer(
        self, mode: Literal["fit", "single_sim", "dummy"] = "fit"
    ) -> None:
        """Initialize the class used for simulations.

        Parameters
        ----------
        mode : {'fit', 'single_sim', 'dummy'}
            Specifies how to find the numbers of structures to be
            considered. If 'dummy', no numbers of structures are
            considered and the mixer is only initialized for basic
            operations.

        Returns
        -------
        mixer : spinna.StructureMixer or None
            The initialized mixer, or None when the ROI is undefined or the
            dimensionality check failed (a warning is shown in that case).
        """
        assert mode in [
            "fit",
            "single_sim",
            "dummy",
        ], "mode must be 'fit', 'single_sim' or 'dummy'."
        if mode == "dummy":
            return spinna.StructureMixer(
                structures=self.structures,
                label_unc={"ALL": 0},
                le={"ALL": 1.0},
                width=10,
                height=10,
                depth=10,
            )

        label_unc, le = self._setup_label_unc_and_le()
        width, height, depth, mask_dict = self._setup_roi()
        if width is None and mask_dict is None:
            return

        # check dimensionalities, rotations, and optionally # of NNs
        ok, message = self.check_dimensionalities()
        if not ok:
            QtWidgets.QMessageBox.information(self, "Warning", message)
            return
        rot_mode, nn_counts = self._setup_rot_mode_and_nn_counts(mode=mode)

        mixer = spinna.StructureMixer(
            structures=self.structures,
            label_unc=label_unc,
            le=le,
            mask_dict=mask_dict,
            width=width,
            height=height,
            depth=depth,
            random_rot_mode=rot_mode,
            nn_counts=nn_counts,
        )
        return mixer

    def check_masks_loaded(self) -> bool:
        """Verify if all masks have been loaded."""
        if self.targets is None:
            return False
        for target in self.targets:
            if target not in self.masks.keys():
                return False
        return True

    def check_exp_loaded(self) -> bool:
        """Verify if all exp data have been loaded."""
        if self.targets is None:
            return False
        for target in self.targets:
            if target not in self.exp_data.keys():
                return False
        return True

    def check_dimensionalities(self) -> tuple[bool, str]:
        """Check if masks, loaded experimental data and the requested
        dimensionality of the simulation(s) are consistent.

        Returns
        -------
        ok : bool
            If True, the check was passed and the simulation(s) can be
            conducted.
        message : str
            If ok is False, message will show the warning message to
            the user.
        """
        ok = True
        message = ""

        # number of dimensions chosen by the user
        dim = 2 if self.dim_widget.currentIndex() == 0 else 3

        # check if exp data and/or masks are loaded
        exp_loaded = self.check_exp_loaded()
        masks_loaded = (
            self.check_masks_loaded()
            and self.mask_den_stack.currentIndex() == 0
        )

        # check each loaded target
        for target in self.targets:
            if exp_loaded:
                # only throw an error if 2D data is loaded but 3D
                # simulation is requested
                if dim == 3 and self.exp_data[target].shape[1] == 2:
                    ok = False
                    message = (
                        "3D simulation was requested but a 2D experimental"
                        f" data was loaded for {target}."
                    )
                    return ok, message
            if masks_loaded:
                if self.masks[target].ndim != dim:
                    ok = False
                    message = (
                        f"{dim}D simulation was requested but a "
                        f"{2 if dim == 3 else 3}D mask was loaded for "
                        f"{target}."
                    )
                    return ok, message

        return ok, message

    def check_input_props(self) -> tuple[bool, float]:
        """Check if the input proportions of structures sum to 100%.

        Returns
        -------
        ok : bool
            If True, the proportions sum to 100%.
        sum_ : float
            Sum of the input proportions.
        """
        sum_ = sum([_.value() for _ in self.prop_str_input_spins])
        ok = True if isclose(sum_, 100, abs_tol=1e-3) else False
        return ok, sum_

    def check_prop_str_sum(self, value: float, name: str) -> None:
        """Stop the user from increasing the proportions to exceed
        100%."""
        sum_ = sum([_.value() for _ in self.prop_str_input_spins])
        if sum_ <= 100:
            return
        all_names = [_.title for _ in self.structures]
        idx = all_names.index(name)
        self.prop_str_input_spins[idx].setValue(
            self.prop_str_input_spins[idx].value() - (sum_ - 100)
        )

    def find_roi(self) -> tuple[float | None, float | None, float | None]:
        """Find width, height, depth to conduct simulation(s) with
        homogeneous distribution.

        Without experimental data, the ROI holds ``SINGLE_SIM_N_MOL``
        molecules of the first target.

        Returns
        -------
        result : tuple
            Width, height, depth (all nm), or Nones when the density of
            the first target is zero (a warning is shown in that case).
        """
        target = self.targets[0]
        density = self.densities_spins[0].value()
        # convert density from um^-2 to nm^-2
        density /= 1e6
        if self.dim_widget.currentIndex() == 1:  # 3D data
            density /= 1e3
        # density of the molecule before LE
        le = self.le_spins[0].value() / 100
        tot_density = density / le
        if tot_density == 0:
            message = f"Please enter a non-zero observed density of {target}."
            QtWidgets.QMessageBox.information(self, "Warning", message)
            return None, None, None
        if self.check_exp_loaded():
            n_mol = self.find_n_mol_from_target(target)
        else:
            n_mol = SINGLE_SIM_N_MOL

        # get depth (only 3D)
        depth = None if self.dim_widget.currentIndex() == 0 else self.depth

        # find width and height - ROI is a square
        if depth is None:
            width = height = np.sqrt(n_mol / tot_density)
        else:
            width = height = np.sqrt(n_mol / tot_density / depth)
        return width, height, depth

    def find_n_mol_from_target(self, target: str) -> int:
        """Find number of molecules of the given molecular target that
        are to be simulated in fitting.

        Parameters
        ----------
        target : str
            Name of the molecular target.

        Returns
        -------
        n_tar : int
            Number of molecules to be simulated.
        """
        idx = self.targets.index(target)
        if self.N_structures_fit:
            # find targets counts per structure:
            t_counts = spinna._find_target_counts(
                self.targets, self.structures
            )
            # extract the row from t_counts that specifies number of the
            # target in question across structures
            t_counts = t_counts[idx]
            # find the number of structures to be simulated; note that
            # the number of targets is kept constant across all
            # simulations in the fitting, so we can just extract the
            # values from one such simulation
            N_str = [
                self.N_structures_fit[_.title][0] for _ in self.structures
            ]
            n_tar = (t_counts * N_str).sum()
        else:
            # no fitting search space has been generated yet (e.g. when
            # running a single simulation before fitting), so
            # N_structures_fit is empty. Derive the number of molecules
            # directly from the loaded experimental data and labeling
            # efficiency - this matches the invariant used to build
            # N_structures_fit (see generate_search_space).
            le = self.le_spins[idx].value() / 100
            n_tar = int(len(self.exp_data[target]) / le)
        return n_tar

    def display_current_nnd_plot(self) -> None:
        """Display currently indexed NND plot."""
        if not (len(self.nnd_hist_data_exp) or len(self.nnd_hist_data_sim)):
            return

        plot_params = self.nn_plot_settings_dialog.extract_params()
        if not plot_params:  # invalid plot settings, a warning was shown
            return
        self.nnd_ax.cla()
        if self.nn_plot_settings_dialog.nnd_legend_check.isChecked():
            show_legend = True
        else:
            show_legend = False

        mixer = (
            self.setup_mixer(mode="dummy")
            if self.mixer is None
            else self.mixer
        )
        neighbor_idx = mixer.get_neighbor_idx(duplicate=True)
        # clamp index — after a fit the mixer may have fewer pairs than
        # the previously-shown index
        N = min(
            len(neighbor_idx),
            max(len(self.nnd_hist_data_exp), len(self.nnd_hist_data_sim)),
        )
        if N == 0:
            return
        if self.current_nnd_idx >= N:
            self.current_nnd_idx = 0
        t1, t2, _ = neighbor_idx[self.current_nnd_idx]

        # set the title (with ks2 score if available)
        title = f"{plot_params['title']}{t1} \u2192 {t2}"
        if self.current_score:
            title = f"{title}\nKS2: {self.current_score:.6f}"

        if len(self.nnd_hist_data_exp):
            spinna.plot_NN(
                hist_data=self.nnd_hist_data_exp[self.current_nnd_idx],
                mode="hist",
                show_legend=show_legend,
                fig=self.nnd_fig,
                ax=self.nnd_ax,
                xlim=(plot_params["min_dist"], plot_params["max_dist"]),
                ylim=plot_params["ylim"],
                fontsize_labels=plot_params["fontsize_labels"],
                fontsize_ticks=plot_params["fontsize_ticks"],
                fontsize_title=plot_params["fontsize_title"],
                fontname_labels=plot_params["fontname_labels"],
                fontname_ticks=plot_params["fontname_ticks"],
                fontname_title=plot_params["fontname_title"],
                title=title,
                xlabel=plot_params["xlabel"],
                ylabel=plot_params["ylabel"],
                alpha=plot_params["alpha"],
                colors=plot_params["colors"],
            )

        if len(self.nnd_hist_data_sim):
            spinna.plot_NN(
                hist_data=self.nnd_hist_data_sim[self.current_nnd_idx],
                mode="plot",
                show_legend=show_legend,
                fig=self.nnd_fig,
                ax=self.nnd_ax,
                xlim=(plot_params["min_dist"], plot_params["max_dist"]),
                ylim=plot_params["ylim"],
                fontsize_labels=plot_params["fontsize_labels"],
                fontsize_ticks=plot_params["fontsize_ticks"],
                fontsize_title=plot_params["fontsize_title"],
                fontname_labels=plot_params["fontname_labels"],
                fontname_ticks=plot_params["fontname_ticks"],
                fontname_title=plot_params["fontname_title"],
                alpha=1.0,
                title=title,
                xlabel=plot_params["xlabel"],
                ylabel=plot_params["ylabel"],
                colors=plot_params["colors"],
            )

        self.nnd_canvas.draw()

    def on_left_nnd_clicked(self) -> None:
        """Display the previous NND plot."""
        N = max(len(self.nnd_hist_data_exp), len(self.nnd_hist_data_sim))
        if N == 1:
            self.display_current_nnd_plot()
            return

        if self.current_nnd_idx == 0:
            self.current_nnd_idx = N - 1
        else:
            self.current_nnd_idx -= 1
        self.display_current_nnd_plot()

    def on_right_nnd_clicked(self) -> None:
        """Display the next NND plot."""
        N = max(len(self.nnd_hist_data_exp), len(self.nnd_hist_data_sim))
        if N == 1:
            self.display_current_nnd_plot()
            return

        if self.current_nnd_idx == N - 1:
            self.current_nnd_idx = 0
        else:
            self.current_nnd_idx += 1
        self.display_current_nnd_plot()

    def save_nnd_plots(self) -> None:
        """Save the NNDs across all targets as .png/.svg files."""
        if not (len(self.nnd_hist_data_exp) or len(self.nnd_hist_data_sim)):
            return

        out_path = os.path.splitext(self.structures_path)[0] + "_NND"
        path, ext = lib.get_save_filename_ext_dialog(
            self, "Save NND plots", out_path, filter="*.png;;*.svg"
        )
        if not path:
            return
        self.window.pwd = os.path.dirname(path)

        plot_params = self.nn_plot_settings_dialog.extract_params()
        if not plot_params:  # invalid plot settings, a warning was shown
            return
        mixer = (
            self.setup_mixer(mode="dummy")
            if self.mixer is None
            else self.mixer
        )

        for i, (t1, t2, _) in enumerate(
            mixer.get_neighbor_idx(duplicate=True)
        ):
            fig, ax = plt.subplots(
                figsize=NND_FIGSIZE, dpi=NND_DPI, constrained_layout=True
            )
            title = f"{plot_params['title']}{t1} \u2192 {t2}"
            if self.current_score:
                title = f"{title}\nKS2: {self.current_score:.6f}"
            if len(self.nnd_hist_data_exp):
                spinna.plot_NN(
                    hist_data=self.nnd_hist_data_exp[i],
                    mode="hist",
                    show_legend=False,
                    fig=fig,
                    ax=ax,
                    xlim=(plot_params["min_dist"], plot_params["max_dist"]),
                    ylim=plot_params["ylim"],
                    fontsize_labels=plot_params["fontsize_labels"],
                    fontsize_ticks=plot_params["fontsize_ticks"],
                    fontsize_title=plot_params["fontsize_title"],
                    fontname_labels=plot_params["fontname_labels"],
                    fontname_ticks=plot_params["fontname_ticks"],
                    fontname_title=plot_params["fontname_title"],
                    title=title,
                    xlabel=plot_params["xlabel"],
                    ylabel=plot_params["ylabel"],
                    alpha=plot_params["alpha"],
                    colors=plot_params["colors"],
                )
            if len(self.nnd_hist_data_sim):
                spinna.plot_NN(
                    hist_data=self.nnd_hist_data_sim[i],
                    mode="plot",
                    show_legend=False,
                    fig=fig,
                    ax=ax,
                    xlim=(plot_params["min_dist"], plot_params["max_dist"]),
                    ylim=plot_params["ylim"],
                    fontsize_labels=plot_params["fontsize_labels"],
                    fontsize_ticks=plot_params["fontsize_ticks"],
                    fontsize_title=plot_params["fontsize_title"],
                    fontname_labels=plot_params["fontname_labels"],
                    fontname_ticks=plot_params["fontname_ticks"],
                    fontname_title=plot_params["fontname_title"],
                    alpha=1.0,
                    title=title,
                    xlabel=plot_params["xlabel"],
                    ylabel=plot_params["ylabel"],
                    colors=plot_params["colors"],
                )
            outpath = (
                f"{os.path.splitext(path)[0]}_{t1}_{t2}{ext.replace('*', '')}"
            )
            fig.savefig(outpath)
            plt.close(fig)

    def save_nnd_values(self) -> None:
        """Save all NND values (bin centers and bin heights) as .csv
        files."""
        if not (len(self.nnd_hist_data_exp) or len(self.nnd_hist_data_sim)):
            return

        out_path = os.path.splitext(self.structures_path)[0] + "_NND_values"
        path, ext = lib.get_save_filename_ext_dialog(
            self,
            "Save NND values",
            out_path,
            filter="*.csv",
        )
        if not path:
            return
        self.window.pwd = os.path.dirname(path)

        # set up a dummy mixer to get neighbor idx
        mixer = (
            self.setup_mixer(mode="dummy")
            if self.mixer is None
            else self.mixer
        )

        for i, (t1, t2, _) in enumerate(
            mixer.get_neighbor_idx(duplicate=True)
        ):
            # extract simulated data (if available); the number of
            # neighbors histogrammed is set in the plot settings, not
            # by the mixer, and may be zero
            if len(self.nnd_hist_data_sim) and len(
                self.nnd_hist_data_sim[i]["counts"]
            ):
                data_sim = {}
                bins = self.nnd_hist_data_sim[i]["bins"][0]
                bin_centers = (bins[1:] + bins[:-1]) / 2.0
                data_sim["bins_sim"] = bin_centers
                n_neighbros = len(self.nnd_hist_data_sim[i]["counts"])
                for nn in range(n_neighbros):
                    data_sim[f"NN{nn + 1}_values_sim"] = (
                        self.nnd_hist_data_sim[i]["counts"][nn]
                    )
                # save simulation data
                outpath_sim = os.path.splitext(path)[0] + f"_{t1}_{t2}_sim.csv"
                df = pd.DataFrame(data_sim)
                df.to_csv(outpath_sim, index=False)

            # extract experimental data (if available)
            if len(self.nnd_hist_data_exp) and len(
                self.nnd_hist_data_exp[i]["counts"]
            ):
                data_exp = {}
                bins = self.nnd_hist_data_exp[i]["bins"][0]
                bin_centers = (bins[1:] + bins[:-1]) / 2.0
                data_exp["bins_exp"] = bin_centers
                n_neighbros = len(self.nnd_hist_data_exp[i]["counts"])
                for nn in range(n_neighbros):
                    data_exp[f"NN{nn + 1}_values_exp"] = (
                        self.nnd_hist_data_exp[i]["counts"][nn]
                    )
                # save experimental data
                outpath_exp = os.path.splitext(path)[0] + f"_{t1}_{t2}_exp.csv"
                df = pd.DataFrame(data_exp)
                df.to_csv(outpath_exp, index=False)


class Window(QtWidgets.QMainWindow):
    """The main window. Constists of three tabs: mask generation,
    heterostructures design and simulations."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"Picasso v{__version__}: SPINNA")
        this_directory = os.path.dirname(os.path.realpath(__file__))
        icon_path = os.path.join(this_directory, "icons", "spinna.ico")
        icon = QtGui.QIcon(icon_path)
        self.icon = icon
        self.setWindowIcon(icon)
        self.resize(1024, 768)
        self.setMinimumSize(1024, 768)
        self.setMaximumSize(1024, 768)
        settings = io.load_user_settings()
        spinna_settings = settings.get("SPINNA", {})
        self.pwd = spinna_settings.get("PWD", os.getcwd())
        self.user_settings_dialog = lib.UserSettingsDialog(self)

        # TABS
        self.tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(self.tabs)

        self.structures_tab = StructuresTab(self)
        self.structures_tab.keyPressEvent = ignore_escape_key
        self.tabs.addTab(
            self.structures_tab, theme.icon("structures"), "Structures"
        )

        self.simulations_tab = SimulationsTab(self)
        self.simulations_tab.keyPressEvent = ignore_escape_key
        self.tabs.addTab(
            self.simulations_tab, theme.icon("simulate"), "Simulate"
        )

        self.mask_generator_tab = MaskGeneratorTab(self)
        self.mask_generator_tab.keyPressEvent = ignore_escape_key
        self.tabs.addTab(
            self.mask_generator_tab, theme.icon("mask"), "Mask generation"
        )

        self.tabs.setCurrentIndex(0)

        # menu bar
        file_menu = self.menuBar().addMenu("File")
        lib.add_sound_notifications_menu(file_menu)
        picasso_settings_action = file_menu.addAction("Picasso settings...")
        picasso_settings_action.setIcon(theme.icon("picasso-settings"))
        picasso_settings_action.triggered.connect(
            self.user_settings_dialog.show
        )
        theme.add_menu_action(file_menu)
        shortcuts.add_menu_action(file_menu)
        help_action = file_menu.addAction("Help")
        help_action.setIcon(theme.icon("help"))
        help_action.triggered.connect(
            lambda: QtGui.QDesktopServices.openUrl(
                QtCore.QUrl(docs_url("spinna.html"))
            )
        )

        self.plugin_menu = self.menuBar().addMenu("Plugins")  # do not delete
        shortcuts.install(self, "SPINNA")

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Save the most recent directory in the user settings on
        close."""
        settings = io.load_user_settings()
        settings["SPINNA"]["PWD"] = self.pwd
        io.save_user_settings(settings)
        QtWidgets.QApplication.instance().closeAllWindows()


def main() -> None:
    """Start Picasso: SPINNA - see ``picasso.gui.app.run_gui``."""
    sys.exit(run_gui(Window, "spinna"))


if __name__ == "__main__":
    main()
