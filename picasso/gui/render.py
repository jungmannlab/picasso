"""
picasso.gui.render
~~~~~~~~~~~~~~~~~~

Graphical user interface for rendering localization images.

:authors: Joerg Schnitzbauer, Maximilian Thomas Strauss,
    Rafal Kowalewski
:copyright: Copyright (c) 2017-2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import os
import sys
import copy
import contextlib
import logging
import threading
import time
import warnings
import os.path
from math import ceil
from collections import Counter
from functools import partial, wraps
from typing import Callable, Generator, Literal
from PIL import Image

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PyQt6 import QtCore, QtGui, QtWidgets, sip

# must come after the PyQt6 import so that matplotlib's qt_compat
# selects the PyQt6 binding (picasso core no longer imports PyQt6)
from matplotlib.backend_bases import MouseButton
from matplotlib.backends.backend_qt5agg import FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector
from scipy.ndimage import gaussian_filter
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.cluster import KMeans

from .. import (
    aim,
    clusterer,
    g5m,
    imageprocess,
    io,
    legacy,
    lib,
    lib_qt,
    masking,
    postprocess,
    render,
    spatial_index,
    stitch,
    __version__,
    docs_url,
)
from ..lib import (
    FloatArray1D,
    FloatArray2D,
)
from .render_worker import (  # noqa: F401
    RenderWorker,
    global_precision_of,
    global_precisions_for,
    subsample_request,
)
from . import idle
from . import render_link
from . import render_spt
from . import render_undo
from .convert_units import ConvertUnitsDialog
from .grid_settings import GridGroupBox
from .scalebar_settings import ScaleBarGroupBox
from .overlay_style import OverlayStyleWidget
from .rotation import (
    COLORMAP_UNUSED,
    RotationWindow,
    set_colormap_unused,
    source_key,
)
from .app import run_gui
from . import theme
from . import shortcuts, toolbars

# Optional modules with external/hardware dependencies live in ext
from ..ext.bitplane import (  # PyImarisWrite works on Windows only
    IMSWRITER,
    image_extents,
)

if IMSWRITER:
    from ..ext.bitplane import numpy_to_imaris

    # from PyImarisWriter.ImarisWriterCtypes import *
    from PyImarisWriter import PyImarisWriter as PW

if sys.platform == "darwin":  # plots do not work on mac os
    matplotlib.use("Qt5Agg")
matplotlib.rcParams.update({"axes.titlesize": "large"})

_log = logging.getLogger(__name__)

DEFAULT_DISP_PX_SIZE = 130.0  # initial display (render) pixel size, nm
#: margin around the picked localizations shown in the Test Clusterer
#: window, as a fraction of their extent
TEST_CLUSTERER_MARGIN = 0.05
#: first line of the FOV .txt files saved by ``ChangeFOV`` (nm); files
#: without it were written before Picasso 1.0, in camera pixels
FOV_FILE_HEADER = f"picasso_format {io.FORMAT_VERSION} (nm)"
#: keys of the .yaml saved with exported images (see
#: ``Window.export_current_info``); the legacy FOV key holds camera
#: pixels in files without ``picasso_format``. The zoom is the nm
#: covered by one screen pixel; files written before Picasso 1.0 store
#: it as screen pixels per camera pixel (``LEGACY_ZOOM_KEY``)
FOV_KEY = "FOV (X, Y, Width, Height; nm)"
LEGACY_FOV_KEY = "FOV (X, Y, Width, Height)"
ZOOM_KEY = "Zoom (nm per screen pixel)"
LEGACY_ZOOM_KEY = "Zoom"
INITIAL_REL_MAXIMUM = 0.5
ZOOM = 9 / 7
WHEEL_ZOOM = 1.2  # zoom factor per mouse wheel notch
N_GROUP_COLORS = render.N_GROUP_COLORS  # 8
# per-channel contrast (Files dialog), in percent of the global contrast
# window: the largest allowed value and the top of the slider track
CHANNEL_CONTRAST_MAX = 1000.0
CHANNEL_CONTRAST_TRACK = 200.0
# key of the per-channel contrast in the .yaml saved with exported images
CHANNEL_CONTRAST_KEY = "Channel contrast (% of global)"
# columns of the channel table in the Files dialog: (header, tooltip)
DATASET_COLUMNS = [
    ("File", "Names of the loaded datasets."),
    ("Title", "Change the displayed name of each dataset."),
    ("Color", "Select the color for each dataset."),
    ("", "Gradient preview and color picker of each dataset."),
    (
        "Contrast (% of global)",
        "Contrast of each dataset relative to the minimum and\n"
        "maximum density set in Display settings (Ctrl+D): 0% is\n"
        "the minimum and 100% the maximum density. Lower the\n"
        "maximum to brighten a dataset, raise it to dim it.\n"
        "The 3D window applies the same values to its own\n"
        "minimum and maximum density.",
    ),
    ("", "Close each dataset."),
]
DATASET_COLUMN_FILE = 0
DATASET_COLUMN_CONTRAST = 4
# width (pixels) of the per-channel gradient preview in the Files dialog
CHANNEL_PREVIEW_WIDTH = 48
# the per-channel color combobox of the Files dialog fits the solid
# color names of up to this many characters and hexadecimal codes;
# longer names (e.g., "forestgreen_gradient") show in full in the popup
CHANNEL_COLOR_CHARS = 9
# key (in the Render section of the user settings) of the colors given
# to newly loaded channels, in order
CHANNEL_COLORS_KEY = "Channel colors"
# key (in the Render section of the user settings) of whether newly
# loaded channels get the colorblind-safe colors instead
COLORBLIND_SAFE_KEY = "Colorblind-safe colors"
# colormap of z in the scatter plots of picks (Select picks), on black;
# perceptually uniform and readable with color blindness, and unlike
# viridis, its low end stays visible on black
Z_SCATTER_CMAP = "plasma"
# the View > Color vision preview options: deficiency (a key of
# render.COLOR_VISION_DEFICIENCIES, None for normal vision) and label
COLOR_VISION_OPTIONS = (
    (None, "Normal vision"),
    ("deuteranopia", "Deuteranopia (red-green)"),
    ("protanopia", "Protanopia (red-green)"),
    ("tritanopia", "Tritanopia (blue-yellow)"),
)
# key (in the Render section of the user settings) of whether Align
# channels keeps the localizations outside the overlap of the channels
KEEP_NON_OVERLAPPING_KEY = "Keep non-overlapping after alignment"
# key (in the Render section of the user settings) of whether File >
# Remove all localizations asks for confirmation first
CONFIRM_REMOVE_LOCS_KEY = "Confirm removing all localizations"
CTRL_Z_NOTICE_KEY = "Show Ctrl+Z notice"
# key (in the Render section of the user settings) of the percentage of
# a file's localizations that must be dropped while loading it for
# Render to warn about it, and its default
DROPPED_LOCS_WARNING_KEY = "Dropped localizations warning (%)"
DROPPED_LOCS_WARNING_DEFAULT = 5.0
POLYGON_POINTER_SIZE = 16  # must be even
# shortest drag (display pixels, in x and y) that still yields a box
# pick, so that a stray click does not create one of zero area
MIN_BOX_PICK_DRAG = 3
# shortest rectangular pick (display pixels, start to end point), so
# that a stray click does not create one of zero length
MIN_RECTANGLE_PICK_LENGTH = 5
# how far (display pixels) the cursor must travel before another point
# is appended to the brush stroke being painted
MIN_BRUSH_POINT_SPACING = 2
# empty space kept around a pick by "Move to pick", as a fraction of the
# pick's extent on each side
MOVE_TO_PICK_MARGIN = 0.2
# steps of the loading progress bar per file, such that it also
# advances within a file, see ``LocsLoadWorker``
LOAD_PROGRESS_RESOLUTION = 1000


# G5M default params
MIN_LOCS_G5M = 10
MAX_ROUNDS_WITHOUT_BEST_BIC_G5M = 3
MIN_SIGMA_FACTOR_G5M = 0.8
MAX_SIGMA_FACTOR_G5M = 1.5


# Per-channel colormap support for multichannel rendering. Each channel
# resolves to a (256, 3) float32 LUT, which the renderer indexes by the
# scaled intensity. Solid colors become black->color ramps so that the
# legacy "intensity * rgb" math is preserved bit-for-bit. Built-in
# colormaps share the names of the 14 default solid colors with the
# suffix BUILTIN_CMAP_SUFFIX, and are 3-stop black -> color -> white
# gradients.
BUILTIN_CMAP_SUFFIX = "_gradient"
# Index into a 256-row LUT used to pick a representative RGB for legends,
# histograms, and similar single-color UI elements. Avoids the near-white
# peaks of gradients that pass through white at intensity 1.
LEGEND_SAMPLE_IDX = 200

# Units of the localization properties that can be color-coded, used to
# label the color bar exported next to an image rendered by property.
# Properties that are not listed are labeled with their name alone.
PROPERTY_UNITS = {"z": "nm", "lpz": "nm"}
# Suffix of the color bar saved next to an image exported while
# rendering by property
COLORBAR_SUFFIX = "_colorbar"


def _show_text_start(combobox: QtWidgets.QComboBox, *args) -> None:
    """Scroll an editable combobox narrower than its text to the start
    of the text (the line edit otherwise shows the end)."""
    combobox.lineEdit().setCursorPosition(0)


def _gradient_pixmap(
    lut: lib.FloatArray2D, width: int = 80, height: int = 14
) -> QtGui.QPixmap:
    """Build a horizontal gradient QPixmap that visualizes a (256, 3)
    LUT. Used as the per-channel color preview."""
    samples = np.linspace(0, 255, width).astype(np.int32)
    row = (lut[samples] * 255).clip(0, 255).astype(np.uint8)
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[..., :3] = row[None, :, :]
    rgba[..., 3] = 255
    image = QtGui.QImage(
        rgba.data,
        width,
        height,
        4 * width,
        QtGui.QImage.Format.Format_RGBA8888,
    )
    return QtGui.QPixmap.fromImage(image.copy())


def _render_bool_setting(key: str, default: bool) -> bool:
    """Read a boolean from the ``Render`` section of the user settings.

    A missing key is written with ``default``, so that it is visible in
    the file, unless the file on disk could not be read. Values that
    are not booleans are left in the file and ``default`` is returned.

    Parameters
    ----------
    key : str
        Key in the ``Render`` section.
    default : bool
        Value used when the key is missing or invalid.

    Returns
    -------
    value : bool
        The stored value, or ``default``.
    """
    settings = io.load_user_settings()
    render_settings = settings["Render"]
    if not isinstance(render_settings, dict):
        return default
    value = render_settings.get(key)
    if isinstance(value, bool):
        return value
    if value is None and not io.settings_file_is_broken():
        render_settings[key] = default
        io.save_user_settings(settings)
    return default


def dropped_locs_warning_setting() -> float:
    """The percentage of a file's localizations that must be dropped
    while loading it (missing or infinite values, outside the field of
    view, negative values) for Render to warn about it.

    Reads ``Dropped localizations warning (%)`` from the ``Render``
    section of the user settings; a missing key is written with the
    default (5), so that it is visible in the file, unless the file on
    disk could not be read. A value that is not a non-negative number
    is left in the file and the default is used. 0 warns whenever a
    localization is dropped.

    Returns
    -------
    percent : float
        Render warns if more than this percentage is dropped.
    """
    settings = io.load_user_settings()
    render_settings = settings["Render"]
    if not isinstance(render_settings, dict):
        return DROPPED_LOCS_WARNING_DEFAULT
    value = render_settings.get(DROPPED_LOCS_WARNING_KEY)
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and np.isfinite(value)
        and value >= 0
    ):
        return float(value)
    if value is None and not io.settings_file_is_broken():
        render_settings[DROPPED_LOCS_WARNING_KEY] = (
            DROPPED_LOCS_WARNING_DEFAULT
        )
        io.save_user_settings(settings)
    return DROPPED_LOCS_WARNING_DEFAULT


def keep_non_overlapping_setting() -> bool:
    """Whether Align channels keeps the localizations that lie outside
    the region where all aligned channels overlap.

    Reads ``Keep non-overlapping after alignment`` from the ``Render``
    section of the user settings; a missing key is written with the
    default (True, all localizations are kept), so that it is visible
    in the file, unless the file on disk could not be read.

    Returns
    -------
    keep : bool
        True if all localizations are kept after alignment.
    """
    return _render_bool_setting(KEEP_NON_OVERLAPPING_KEY, True)


def confirm_remove_locs_setting() -> bool:
    """Whether File > Remove all localizations asks for confirmation.

    Reads ``Confirm removing all localizations`` from the ``Render``
    section of the user settings; a missing key is written with the
    default (False, remove right away), so that it is visible in the
    file, unless the file on disk could not be read.

    Returns
    -------
    confirm : bool
        True if the user is asked before all localizations are removed.
    """
    return _render_bool_setting(CONFIRM_REMOVE_LOCS_KEY, False)


def ctrl_z_notice_setting() -> bool:
    """Whether pressing Ctrl+Z tells that it undoes rather than
    selecting the Zoom tool, as before Picasso 1.0 (see
    ``Window.explain_ctrl_z``).

    Reads ``Show Ctrl+Z notice`` from the ``Render`` section of the
    user settings; a missing key is written with the default (True).

    Returns
    -------
    show : bool
        True if the notice is shown.
    """
    return _render_bool_setting(CTRL_Z_NOTICE_KEY, True)


def check_pick(f: Callable) -> Callable:
    """Decorator verifying if there is at least one pick."""

    def wrapper(*args):
        if len(args[0]._picks) == 0:
            QtWidgets.QMessageBox.information(
                args[0],
                "Pick Error",
                ("No localizations picked. Please pick first."),
            )
        else:
            return f(args[0])

    return wrapper


def check_picks(f: Callable) -> Callable:
    """Decorator verifying if there are at least two picks."""

    def wrapper(*args):
        if len(args[0]._picks) < 2:
            QtWidgets.QMessageBox.information(
                args[0],
                "Pick Error",
                "Please pick at least twice.",
            )
        else:
            return f(args[0])

    return wrapper


def check_pick_shapes(*shapes: str) -> Callable:
    """Decorator factory verifying that every pick has one of
    ``shapes``."""

    def decorator(f: Callable) -> Callable:
        def wrapper(*args):
            if any(shape not in shapes for shape in args[0]._pick_shapes):
                QtWidgets.QMessageBox.warning(
                    args[0],
                    "Pick Error",
                    "This operation is only implemented for these pick "
                    "shapes: {}.".format(", ".join(shapes)),
                )
            else:
                return f(args[0])

        return wrapper

    return decorator


#: Decorator verifying if the picks are circular.
check_circular_picks = check_pick_shapes("Circle")


def records_undo_step(label: str, **overlays: bool) -> Callable:
    """Decorator factory recording a ``View`` method as one step to
    undo, see ``View.undo_step``, which takes ``label`` and
    ``overlays``."""

    def decorator(f: Callable) -> Callable:
        @wraps(f)
        def wrapper(self, *args, **kwargs):
            with self.undo_step(label, **overlays):
                return f(self, *args, **kwargs)

        return wrapper

    return decorator


def _describe_pick_shapes(shape: str | list[str]) -> str:
    """Name the shape of picks in a message, e.g., "rectangular picks"
    or "picks of different shapes"; ``shape`` is one shape or one per
    pick, see ``io.load_picks``."""
    if isinstance(shape, str):
        return f"{shape.lower()} picks"
    shapes = sorted(set(shape))
    if len(shapes) == 1:
        return f"{shapes[0].lower()} picks"
    return "picks of different shapes (" + ", ".join(shapes).lower() + ")"


class FloatEdit(QtWidgets.QLineEdit):
    """Class used for adjusting the influx rate in the info dialog.

    It's a QLineEdit, i.e., an input cell, but only floats are
    accepted."""

    valueChanged = QtCore.pyqtSignal(float)

    def __init__(self) -> None:
        super().__init__()
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        self.editingFinished.connect(self.onEditingFinished)

    def onEditingFinished(self) -> None:
        value = self.value()
        self.valueChanged.emit(value)

    def setValue(self, value: float) -> None:
        text = "{:.10e}".format(value)
        self.setText(text)

    def value(self) -> float:
        text = self.text()
        value = float(text)
        return value


class PickHistWindow(lib.GenericPlotWindow):
    """Class to display binding kinetics plots."""

    def __init__(self) -> None:
        super().__init__("Pick Histograms", "render")
        self.plotted = False
        self._plot_args = None
        self.redraw = self._draw

    def plot(
        self,
        pooled_locs: pd.DataFrame,
        fit_result_len: dict,
        fit_result_dark: dict,
        damage: dict | None = None,
        picked: tuple[pd.DataFrame, list[dict]] | None = None,
    ) -> None:
        """Plot two histograms for experimental data and exponential
        fits and, if given, the docking site damage and the picked
        localizations over time.

        Parameters
        ----------
        pooled_locs : pd.DataFrame
            All picked localizations.
        fit_result_len : dict
            Cumulative exponential fit results for bright times, see
            ``fit_cum_exp``.
        fit_result_dark : dict
            Cumulative exponential fit results for dark times, see
            ``fit_cum_exp``.
        damage : dict or None, optional
            Result of ``postprocess.docking_site_damage``. Default is
            None.
        picked : tuple or None, optional
            The picked localizations and their metadata, shown over
            time (``postprocess.plot_localization_rate``). Default is
            None.
        """
        self._plot_args = (
            pooled_locs,
            fit_result_len,
            fit_result_dark,
            damage,
            picked,
        )
        if (damage is not None or picked is not None) and self.height() < 800:
            self.resize(self.width(), 900)  # two rows of plots
        self._draw()
        self.canvas.draw()
        self.plotted = True

    def _draw(self) -> None:
        """Draw the last plotted data with the current plot style."""
        if self._plot_args is None:
            return
        (pooled_locs, fit_result_len, fit_result_dark, damage, picked) = (
            self._plot_args
        )
        extra = damage is not None or picked is not None
        with self.plot_context():
            self.figure.clear()
            rows = 2 if extra else 1
            self.axes1 = self.figure.add_subplot(rows, 2, 1)
            self.axes2 = self.figure.add_subplot(rows, 2, 2)
            self._draw_axes(pooled_locs, fit_result_len, fit_result_dark)
            if damage is not None:
                postprocess.plot_docking_site_damage(
                    damage, ax=self.figure.add_subplot(2, 2, 3)
                )
            if picked is not None:
                with contextlib.suppress(KeyError):  # no number of frames
                    postprocess.plot_localization_rate(
                        *picked, ax=self.figure.add_subplot(2, 2, 4)
                    )

    def _draw_axes(
        self,
        pooled_locs: pd.DataFrame,
        fit_result_len: dict,
        fit_result_dark: dict,
    ) -> None:
        # Bright
        self.figure = lib.plot_cumulative_exponential_fit(
            pooled_locs["len"].copy(),
            fit_result_len,
            self.figure,
            self.axes1,
        )
        self.axes1.set_title(
            "Bright times\n"
            r"$Fit: {:.2f}\cdot(1-exp(-t/{:.2f}))+{:.2f}$".format(
                fit_result_len["best_values"]["a"],
                fit_result_len["best_values"]["t"],
                fit_result_len["best_values"]["c"],
            )
        )
        # Dark
        self.figure = lib.plot_cumulative_exponential_fit(
            pooled_locs["dark"].copy(),
            fit_result_dark,
            self.figure,
            self.axes2,
        )
        self.axes2.set_title(
            "Dark times\n"
            r"$Fit: {:.2f}\cdot(1-exp(-t/{:.2f}))+{:.2f}$".format(
                fit_result_dark["best_values"]["a"],
                fit_result_dark["best_values"]["t"],
                fit_result_dark["best_values"]["c"],
            )
        )
        self.figure.suptitle("Binding kinetics per pick")


class PickCandidatesWindow(lib.GenericPlotWindow):
    """Pick circular structures by their number of localizations and
    RMSD, without seed picks.

    The candidate picks (``postprocess.pick_similar_candidates``) of one
    channel are shown in a 2D histogram of their number of localizations
    and RMSD. The ranges of the two - drawn as a rectangle on the
    histogram, typed in, or those of a class of
    ``postprocess.structure_classes`` - select the candidates that
    ``Add picks`` adds to the picks of the view.

    Parameters
    ----------
    view : picasso.gui.render.View
        The view whose localizations are scanned and which receives the
        picks.
    channel : int
        Index of the channel.

    Attributes
    ----------
    candidates : pd.DataFrame or None
        The candidates found last, see
        ``postprocess.pick_similar_candidates``.
    diameter : float or None
        Pick diameter (nm) the candidates were found with, which the
        added picks take.
    classes : pd.DataFrame or None
        The classes found last, see ``postprocess.structure_classes``.
    """

    TITLE = "Pick by localizations and RMSD"
    HELP_URL = docs_url("render/menu-tools.html#render-pick-by-n-locs-rmsd")
    #: Default minimum number of localizations of a candidate, as a
    #: fraction of the frames: above the background, whose candidates
    #: would otherwise outnumber the structures (see
    #: ``postprocess.structure_classes``).
    MIN_N_LOCS_FRACTION = 0.01
    #: Upper limit of the bins of each axis of the 2D histogram.
    MAX_BINS = 100

    def __init__(self, view: QtWidgets.QWidget, channel: int) -> None:
        name = os.path.basename(view.locs_paths[channel])
        super().__init__(f"{self.TITLE}: {name}", "render")
        self.view = view
        self.channel = channel
        self.candidates = None
        self.diameter = None
        self.classes = None
        self.selector = None
        self.range_patch = None
        self.redraw = self.plot
        self.resize(900, 750)

        controls = QtWidgets.QWidget()
        rows = QtWidgets.QVBoxLayout(controls)
        rows.setContentsMargins(0, 0, 0, 0)
        self.layout().insertWidget(0, controls)
        # the plot takes the height the controls do not need
        self.layout().setStretchFactor(self.canvas, 1)
        candidates_row = QtWidgets.QHBoxLayout()
        ranges_row = QtWidgets.QHBoxLayout()
        picks_row = QtWidgets.QHBoxLayout()
        for row in (candidates_row, ranges_row, picks_row):
            rows.addLayout(row)

        # the candidates
        candidates_row.addWidget(lib.HelpButton(self.HELP_URL))
        min_label = QtWidgets.QLabel("Min. localizations:")
        min_tip = (
            "Minimum number of localizations of a candidate pick. The\n"
            "background forms many candidates of a few localizations,\n"
            "which can outnumber the structures. The default is 1% of\n"
            "the frames."
        )
        min_label.setToolTip(min_tip)
        candidates_row.addWidget(min_label)
        self.min_n_locs = QtWidgets.QSpinBox()
        self.min_n_locs.setRange(2, int(1e9))
        self.min_n_locs.setToolTip(min_tip)
        n_frames = lib.get_from_metadata(view.infos[channel], "Frames")
        self.min_n_locs.setValue(
            max(2, int(self.MIN_N_LOCS_FRACTION * (n_frames or 0)))
        )
        candidates_row.addWidget(self.min_n_locs)
        self.find_button = QtWidgets.QPushButton("Find candidates")
        self.find_button.setToolTip(
            "Scan the field of view with circular picks of the pick\n"
            "diameter of the Tools settings (Ctrl+T), each moved to the\n"
            "center of mass of its localizations, as Pick similar does."
        )
        self.find_button.clicked.connect(self.find_candidates)
        candidates_row.addWidget(self.find_button)
        self.diameter_label = QtWidgets.QLabel()
        candidates_row.addWidget(self.diameter_label)
        candidates_row.addStretch(1)

        # the ranges
        ranges_row.addWidget(QtWidgets.QLabel("Localizations:"))
        self.n_locs_min = QtWidgets.QSpinBox()
        self.n_locs_max = QtWidgets.QSpinBox()
        for spinbox in (self.n_locs_min, self.n_locs_max):
            spinbox.setRange(0, int(1e9))
            spinbox.setKeyboardTracking(False)
        ranges_row.addWidget(self.n_locs_min)
        ranges_row.addWidget(QtWidgets.QLabel("to"))
        ranges_row.addWidget(self.n_locs_max)
        ranges_row.addSpacing(16)
        ranges_row.addWidget(QtWidgets.QLabel("RMSD (nm):"))
        self.rmsd_min = QtWidgets.QDoubleSpinBox()
        self.rmsd_max = QtWidgets.QDoubleSpinBox()
        for spinbox in (self.rmsd_min, self.rmsd_max):
            spinbox.setRange(0, 1e6)
            spinbox.setDecimals(1)
            spinbox.setKeyboardTracking(False)
        ranges_row.addWidget(self.rmsd_min)
        ranges_row.addWidget(QtWidgets.QLabel("to"))
        ranges_row.addWidget(self.rmsd_max)
        ranges_row.addStretch(1)
        for spinbox in self._range_spinboxes():
            spinbox.setToolTip(
                "Range (inclusive) of the candidates to pick. Draw a\n"
                "rectangle on the histogram to set both."
            )
            spinbox.valueChanged.connect(self.on_range_changed)

        # the classes and the picks
        self.classes_button = QtWidgets.QPushButton("Find classes")
        self.classes_button.setToolTip(
            "Cluster the candidates by their number of localizations and\n"
            "RMSD (OPTICS) and give each class the ranges of its median\n"
            "+/- one standard deviation."
        )
        self.classes_button.clicked.connect(self.find_classes)
        picks_row.addWidget(self.classes_button)
        self.class_combo = QtWidgets.QComboBox()
        self.class_combo.setToolTip("Set the ranges to those of a class.")
        self.class_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.class_combo.activated.connect(self.on_class_selected)
        picks_row.addWidget(self.class_combo)
        picks_row.addStretch(1)
        self.status_label = QtWidgets.QLabel()
        picks_row.addWidget(self.status_label)
        self.add_button = QtWidgets.QPushButton("Add picks")
        self.add_button.setToolTip(
            "Add the candidates within the ranges to the picks, as\n"
            "circles of the diameter they were found with."
        )
        self.add_button.clicked.connect(self.add_picks)
        picks_row.addWidget(self.add_button)

        # in the window, as the canvas does not take the keyboard focus
        cancel = QtGui.QShortcut(
            QtGui.QKeySequence(QtCore.Qt.Key.Key_Escape), self
        )
        cancel.activated.connect(self.cancel_selection)
        self._update_widgets()
        self.plot()

    # ------------------------------------------------------------------
    # candidates and classes
    # ------------------------------------------------------------------

    def find_candidates(self) -> None:
        """Find the candidate picks of the channel with the pick diameter
        of the Tools settings, on a worker thread."""
        view = self.view
        locs = view.locs[self.channel]
        info = view.infos[self.channel]
        tools = view.window.tools_settings_dialog
        diameter = float(tools.pick_diameter.value())
        min_n_locs = self.min_n_locs.value()

        def compute(progress: lib.TaskProgress) -> pd.DataFrame:
            return postprocess.pick_similar_candidates(
                locs,
                info,
                pick_size=diameter,
                min_n_locs=min_n_locs,
                progress=progress,
            )

        def apply(candidates: pd.DataFrame) -> None:
            self.set_candidates(candidates, diameter)

        lib.run_task(compute, "Finding candidate picks", self, apply)

    def set_candidates(
        self, candidates: pd.DataFrame, diameter: float
    ) -> None:
        """Show ``candidates`` found with picks of ``diameter`` (nm), with
        ranges that span all of them."""
        self.candidates = candidates
        self.diameter = diameter
        self.classes = None
        if len(candidates):
            self.set_ranges(
                (candidates["n_locs"].min(), candidates["n_locs"].max()),
                (candidates["rmsd"].min(), candidates["rmsd"].max()),
            )
        self._update_widgets()
        self.plot()

    def find_classes(self) -> None:
        """Find the classes of the candidates and select the first."""
        if self.candidates is None or len(self.candidates) < 2:
            self.status_label.setText("Too few candidates for classes.")
            return
        candidates = self.candidates
        _, classes = lib.run_with_status(
            lambda: postprocess.structure_classes(candidates),
            "Finding classes...",
            self,
        )
        self.classes = classes
        self._update_widgets()
        if len(classes):
            self.select_class(0)
        else:
            self.status_label.setText("No classes found.")
        self.plot()

    def select_class(self, index: int) -> None:
        """Set the ranges to those of class ``index``."""
        row = self.classes.iloc[index]
        self.set_ranges(
            (row["n_locs_min"], row["n_locs_max"]),
            (row["rmsd_min"], row["rmsd_max"]),
        )
        self.class_combo.setCurrentIndex(index)

    def on_class_selected(self, index: int) -> None:
        if self.classes is not None and 0 <= index < len(self.classes):
            self.select_class(index)

    # ------------------------------------------------------------------
    # ranges
    # ------------------------------------------------------------------

    def _range_spinboxes(self) -> tuple[QtWidgets.QAbstractSpinBox, ...]:
        return (self.n_locs_min, self.n_locs_max, self.rmsd_min, self.rmsd_max)

    def ranges(self) -> tuple[tuple[int, int], tuple[float, float]]:
        """The ranges of the number of localizations and of the RMSD
        (nm), inclusive."""
        return (
            (self.n_locs_min.value(), self.n_locs_max.value()),
            (self.rmsd_min.value(), self.rmsd_max.value()),
        )

    def set_ranges(
        self,
        n_locs_range: tuple[float, float],
        rmsd_range: tuple[float, float],
    ) -> None:
        """Set the ranges: the integers within ``n_locs_range`` and
        ``rmsd_range`` (nm) widened to the decimals shown, so that the
        candidates within them stay within."""
        values = (
            int(np.ceil(n_locs_range[0])),
            int(np.floor(n_locs_range[1])),
            np.floor(rmsd_range[0] * 10) / 10,
            np.ceil(rmsd_range[1] * 10) / 10,
        )
        for spinbox, value in zip(self._range_spinboxes(), values):
            spinbox.blockSignals(True)
            spinbox.setValue(value)
            spinbox.blockSignals(False)
        self.on_range_changed()

    def on_range_changed(self) -> None:
        self._update_status()
        self._draw_range()

    def selected(self) -> pd.DataFrame:
        """The candidates within the ranges."""
        if self.candidates is None:
            return pd.DataFrame(columns=["x", "y", "n_locs", "rmsd"])
        (n_low, n_high), (r_low, r_high) = self.ranges()
        c = self.candidates
        keep = c["n_locs"].between(n_low, n_high) & c["rmsd"].between(
            r_low, r_high
        )
        return c[keep]

    def on_rect_select(self, press, release) -> None:
        """Set the ranges to the rectangle drawn on the histogram."""
        x0, x1 = sorted((press.xdata, release.xdata))
        y0, y1 = sorted((press.ydata, release.ydata))
        self.set_ranges((x0, x1), (max(y0, 0.0), y1))

    # ------------------------------------------------------------------
    # picks
    # ------------------------------------------------------------------

    def add_picks(self) -> None:
        """Add the candidates within the ranges as circular picks."""
        selected = self.selected()
        if not len(selected):
            self.status_label.setText("No candidates within the ranges.")
            return
        positions = list(zip(selected["x"], selected["y"]))
        view = self.view
        with view.undo_step(self.TITLE, picks=True):
            view.add_picks(positions, "Circle", self.diameter)
        view.update_pick_info_short()
        self.status_label.setText(f"Added {len(positions):,} picks.")

    # ------------------------------------------------------------------
    # display
    # ------------------------------------------------------------------

    def _update_widgets(self) -> None:
        found = self.candidates is not None and len(self.candidates) > 0
        for widget in (*self._range_spinboxes(), self.add_button):
            widget.setEnabled(found)
        self.classes_button.setEnabled(found)
        self.class_combo.clear()
        if self.classes is not None:
            for index, row in self.classes.iterrows():
                self.class_combo.addItem(
                    f"Class {index + 1}: {int(row['n_candidates']):,} "
                    f"candidates, {row['n_locs']:,.0f} localizations, "
                    f"{row['rmsd']:.1f} nm"
                )
        self.class_combo.setEnabled(self.class_combo.count() > 0)
        if self.diameter is None:
            self.diameter_label.setText("")
        else:
            self.diameter_label.setText(
                f"Pick diameter: {self.diameter:g} nm (Tools settings)"
            )
        self._update_status()

    def _update_status(self) -> None:
        if self.candidates is None:
            self.status_label.setText("")
            return
        self.status_label.setText(
            f"{len(self.selected()):,} of {len(self.candidates):,} "
            "candidates in range"
        )

    def plot(self) -> None:
        """Draw the 2D histogram of the candidates, the ranges and the
        classes."""
        self.figure.clear()
        self.range_patch = None
        with self.plot_context():
            axes = self.figure.add_subplot(111)
            style = self.plot_style
            style.style_axes(axes)
            style.label(axes, "Number of localizations", "RMSD (nm)")
            candidates = self.candidates
            if candidates is None or not len(candidates):
                text = (
                    "No candidates found."
                    if candidates is not None
                    else "Finding candidates..."
                )
                axes.text(
                    0.5,
                    0.5,
                    text,
                    ha="center",
                    va="center",
                    transform=axes.transAxes,
                )
                self.canvas.draw_idle()
                return
            n_locs = candidates["n_locs"].to_numpy(np.float64)
            rmsd = candidates["rmsd"].to_numpy(np.float64)
            bins_x = lib.calculate_optimal_bins(n_locs, self.MAX_BINS)
            bins_y = lib.calculate_optimal_bins(rmsd, self.MAX_BINS)
            counts, _, _ = np.histogram2d(n_locs, rmsd, bins=(bins_x, bins_y))
            image = axes.pcolormesh(
                bins_x,
                bins_y,
                np.ma.masked_equal(counts.T, 0),
                norm=style.norm(),
                cmap=style.cmap,
                shading="flat",
                rasterized=True,
            )
            if style.show_colorbar:
                style.style_colorbar(
                    self.figure.colorbar(image, ax=axes),
                    label="Candidates per bin",
                )
            style.title(
                self.figure,
                f"{len(candidates):,} candidate picks of {self.diameter:g} nm",
            )
            self._draw_classes(axes)
        self.selector = RectangleSelector(
            axes,
            self.on_rect_select,
            useblit=True,
            props=dict(fill=True, **style.selection),
        )
        self.selectors = [self.selector]
        self._draw_range()

    def _draw_classes(self, axes) -> None:
        """Outline the ranges of the classes, numbered."""
        if self.classes is None:
            return
        color = self.plot_style.theme_colors["text"]
        for index, row in self.classes.iterrows():
            x0, x1 = row["n_locs_min"], row["n_locs_max"]
            y0, y1 = row["rmsd_min"], row["rmsd_max"]
            axes.add_patch(
                Rectangle(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    fill=False,
                    edgecolor=color,
                    linestyle="--",
                    linewidth=self.plot_style.line_width,
                )
            )
            axes.annotate(
                str(index + 1),
                (x1, y1),
                color=color,
                ha="left",
                va="bottom",
            )

    def _draw_range(self) -> None:
        """Show the ranges as a rectangle on the histogram."""
        if not self.figure.axes or self.candidates is None:
            return
        axes = self.figure.axes[0]
        if self.range_patch is not None:
            self.range_patch.remove()
        (x0, x1), (y0, y1) = self.ranges()
        self.range_patch = axes.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=True,
                **self.plot_style.selection,
            )
        )
        self.canvas.draw_idle()

    def cancel_selection(self) -> None:
        """Stop drawing the rectangle, without setting the ranges
        (Esc), as in Filter's histograms."""
        selector = self.selector
        if selector is None or selector._eventpress is None:
            return
        selector._eventpress = None
        selector.clear()


class ApplyDialog(lib.Dialog):
    """Apply expressions to manipulate localizations display.

    ...

    Attributes
    ----------
    channel : QComboBox
        Points to the index of the channel to be manipulated.
    cmd : QLineEdit
        Enter the expression here.
    label : QLabel
        Displays which locs properties can be manipulated.

    Examples
    --------
    The examples below are to be input in self.cmd (Expression):

    ``x += 100``
        Move x coordinate 100 nm to the right.
    ``y -= 30``
        Move y coordinate 30 nm upwards.
    ``flip x z``
        Exchange x- and z-axes.
    ``spiral 200 3``
        Plot each localization over time in a spiral with radius 200
        nm and 3 turns.

    File > Undo takes an expression back, see ``View.undo``.
    """

    DOCS_URL = docs_url(
        "render/menu-postprocess.html#render-apply-expressions"
    )

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Apply expression")
        vbox = QtWidgets.QVBoxLayout(self)
        layout = QtWidgets.QGridLayout()
        vbox.addLayout(layout)
        layout.addWidget(lib.HelpButton(self.DOCS_URL), 0, 0)
        channel_label = QtWidgets.QLabel("Channel:")
        channel_label.setToolTip(
            "Select the channel to which an expression will be applied."
        )
        layout.addWidget(channel_label, 0, 1)
        self.channel = QtWidgets.QComboBox()
        self.channel.addItems(self.window.view.locs_paths)
        if len(self.window.view.locs_paths) > 1:
            self.channel.addItem("Apply to all sequentially")
        layout.addWidget(self.channel, 0, 2)
        self.channel.currentIndexChanged.connect(self.update_vars)
        vars_label = QtWidgets.QLabel("Variables:")
        vars_label.setToolTip(
            "List of columns that can be manipulated using expressions."
        )
        layout.addWidget(vars_label, 1, 1)
        self.label = QtWidgets.QLabel()
        self.label.setWordWrap(True)
        layout.addWidget(self.label, 1, 2)
        self.update_vars(0)
        exp_label = QtWidgets.QLabel("Expression:")
        exp_label.setToolTip(
            "Enter the expression here.\n"
            "For example, 'x += 100' to move x coordinates of the\n"
            "localizations in the selected channel 100 nm to the right.\n"
            "Additionally, the following commands are supported:\n"
            "- 'flip x z' to exchange x- and z-axes.\n"
            "- 'spiral R N' to plot each localization over time in a spiral\n"
            "  with radius R nm and N turns.\n"
            "File > Undo takes an expression back."
        )
        layout.addWidget(exp_label, 2, 1)
        self.cmd = QtWidgets.QLineEdit()
        layout.addWidget(self.cmd, 2, 2)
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
    def getCmd(
        parent: QtWidgets.QWidget | None = None,
    ) -> tuple[str, int, bool]:
        """Obtain the expression as a string and the channel to be
        manipulated. The channel index equals the number of loaded
        channels if the expression is to be applied to all channels
        sequentially."""
        dialog = ApplyDialog(parent)
        result = dialog.exec()
        cmd = dialog.cmd.text()
        channel = dialog.channel.currentIndex()
        return (
            cmd,
            channel,
            result == QtWidgets.QDialog.DialogCode.Accepted,
        )

    def update_vars(self, index: int) -> None:
        """Update the variables that can be manipulated and show them in
        self.label."""
        if index >= len(self.window.view.locs):  # apply to all sequentially
            index = 0
        vars = self.window.view.locs[index].columns.to_list()
        self.label.setText(str(vars))


class DatasetDialog(lib.Dialog):
    """Show legend, show white background, tick and untick, change title
    of, set color, set contrast and close each channel.

    ...

    Attributes
    ----------
    auto_display : QCheckBox
        Tick to automatically adjust the rendered localizations. Untick
        to not change the rendering of localizations.
    auto_colors : QCheckBox
        Tick to automatically color each channel. Untick to manually
        change colors.
    checks : list
        List with QPushButtons for ticking/unticking each channel.
    closebuttons : list
        List of QPushButtons to close each channel
    colorblind_safe : QCheckBox
        Tick to color the channels with ``colorblind_safe_colors``
        instead of the default colors.
    colorblind_safe_colors : list
        The 14 default colors ordered for colorblind viewers.
    colordisp_all : list
        List of QLabels showing the color selected for each channel.
    colorpickers : list
        List of QPushButtons opening a color dialog for each channel.
    colorpreviews : list
        List of QWidgets holding the gradient preview and the color
        picker button of each channel.
    colorselection : list
        List of QComboBoxes specifying the color displayed for each
        channel.
    contrast_high : list
        List of QDoubleSpinBoxes with the upper contrast limit of each
        channel, in percent of the global contrast window (Display
        settings).
    contrast_low : list
        List of QDoubleSpinBoxes with the lower contrast limit of each
        channel, in percent of the global contrast window.
    contrast_sliders : list
        List of SpinBoxRangeSliders bound to ``contrast_low`` and
        ``contrast_high``.
    contrast_widgets : list
        List of QWidgets holding the contrast spin boxes and slider of
        each channel.
    default_colors : list
        List of strings specifying the default 14 colors.
    legend : QCheckBox
        Used to show/hide legend.
    reset_contrast_button : QPushButton
        Resets the contrast of all channels to the global contrast.
    rgb : list
        List of lists of 3 elements specifying the corresponding colors
        as RGB channels.
    table : QTableWidget
        Table with one row per channel; the row header shows the
        channel index.
    title : list
        List of QPushButtons to change the title of each channel.
    warning : bool
        Used to memorize if the warning about multiple channels is to
        be displayed.
    wbackground : QCheckBox
        Used to (de)activate white background for multichannel or
        to invert colors for single channel.
    window : QtWidgets.QMainWindow
        Main window instance.
    """

    DOCS_URL = docs_url("render/menu-view.html#render-files")

    # emitted when the per-channel contrast changes (linked windows)
    channel_contrast_changed = QtCore.pyqtSignal()

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Datasets")
        self.setModal(False)
        self.checks = []
        self.title = []
        self.closebuttons = []
        self.colorselection = []
        self.colordisp_all = []
        self.colorpickers = []
        self.colorpreviews = []
        self.contrast_low = []
        self.contrast_high = []
        self.contrast_sliders = []
        self.contrast_widgets = []
        self._next_channel_id = 0
        # Per-channel resolved LUTs (each shape (256, 3) float32) and
        # caches for the built-in and user-defined cmap LUTs.
        self._channel_luts = []
        self._builtin_cmap_lut_cache = {}
        self._user_cmap_lut_cache = {}
        # Built-in colormap stops are filled in once default_colors /
        # rgb are defined further below; see _init_builtin_cmaps.
        self.builtin_cmap_stops = {}
        layout = QtWidgets.QGridLayout()
        self.setLayout(layout)

        # add non-scrollable elements - left side
        self.legend = QtWidgets.QCheckBox("Show legend")
        self.legend.setToolTip("Display the legend in the main window?")
        self.legend.stateChanged.connect(self.update_viewport)
        layout.addWidget(self.legend, 0, 0)
        self.auto_display = QtWidgets.QCheckBox("Automatic display update")
        self.auto_display.setToolTip(
            "Automatically update the display after each change below?"
        )
        self.auto_display.setChecked(True)
        self.auto_display.stateChanged.connect(self.update_viewport)
        layout.addWidget(self.auto_display, 1, 0)
        self.wbackground = QtWidgets.QCheckBox(
            "Invert colors / white background"
        )
        self.wbackground.setToolTip(
            "Invert the colormap (single channel loaded)\n"
            "or set white background (multiple channels loaded)?"
        )
        self.wbackground.stateChanged.connect(self.update_viewport)
        layout.addWidget(self.wbackground, 2, 0)
        # background color for multichannel rendering (default black)
        self.background_color = (0.0, 0.0, 0.0)
        bg_layout = QtWidgets.QHBoxLayout()
        self.background_button = QtWidgets.QPushButton("Background color")
        self.background_button.setToolTip(
            "Background color for multichannel rendering.\n"
            "The background shows through where there are few or no\n"
            "localizations. Default is black."
        )
        self.background_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.background_button.clicked.connect(self.select_background_color)
        bg_layout.addWidget(self.background_button)
        self.background_swatch = QtWidgets.QLabel()
        self.background_swatch.setFixedSize(40, 14)
        self.background_swatch.setFrameShape(QtWidgets.QFrame.Shape.Box)
        self._update_background_swatch()
        bg_layout.addWidget(self.background_swatch)
        bg_layout.addStretch()
        layout.addLayout(bg_layout, 2, 1)
        self.auto_colors = QtWidgets.QCheckBox("Automatic coloring")
        self.auto_colors.setToolTip(
            "Automatically assign colors to each channel (using hsv colormap)?"
        )
        self.auto_colors.stateChanged.connect(self.update_colors)
        self.auto_colors.stateChanged.connect(self._update_color_selection)
        layout.addWidget(self.auto_colors, 3, 0)
        self.colorblind_safe = QtWidgets.QCheckBox("Colorblind-safe colors")
        self.colorblind_safe.setToolTip(
            "Color the channels in an order that people with red-green\n"
            "color blindness can tell apart (magenta, green, cyan, blue,\n"
            "...)? Recolors the loaded channels and applies to the\n"
            "channels loaded next. Beyond four channels, some colors\n"
            "look alike to colorblind viewers."
        )
        render_settings = io.load_user_settings()["Render"]
        self.colorblind_safe.setChecked(
            isinstance(render_settings, dict)
            and render_settings.get(COLORBLIND_SAFE_KEY) is True
        )
        self.colorblind_safe.toggled.connect(self.set_colorblind_safe)
        layout.addWidget(self.colorblind_safe, 0, 1)

        # add buttons to save/load colors - right side
        save_button = QtWidgets.QPushButton("Save colors")
        save_button.setToolTip(
            "Save the current list of colors to a .txt file."
        )
        layout.addWidget(save_button, 0, 2)
        save_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        save_button.clicked.connect(self.save_colors)
        load_button = QtWidgets.QPushButton("Load colors")
        load_button.setToolTip("Load a list of colors from a .txt file.")
        layout.addWidget(load_button, 1, 2)
        load_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        load_button.clicked.connect(self.load_colors)
        edit_cmaps_button = QtWidgets.QPushButton("Edit custom colormaps")
        edit_cmaps_button.setToolTip(
            "Create, edit, rename or delete custom colormaps.\n"
            "Custom colormaps appear in the per-channel selector."
        )
        layout.addWidget(edit_cmaps_button, 2, 2)
        edit_cmaps_button.clicked.connect(self.open_custom_cmap_editor)
        default_colors_button = QtWidgets.QPushButton("Default colors")
        default_colors_button.setToolTip(
            "The colors given to newly loaded channels, in order\n"
            "(saved in the user settings)."
        )
        default_colors_menu = QtWidgets.QMenu(default_colors_button)
        default_colors_menu.addAction(
            "Save current colors as default", self.save_default_colors
        )
        default_colors_menu.addAction(
            "Restore built-in default colors", self.restore_default_colors
        )
        default_colors_button.setMenu(default_colors_menu)
        help_layout = QtWidgets.QHBoxLayout()
        help_layout.addWidget(default_colors_button)
        help_layout.addStretch()
        help_layout.addWidget(lib.HelpButton(self.DOCS_URL))
        layout.addLayout(help_layout, 3, 2)

        # add the table listing all channels, one row per channel, below
        # the non-scrollable elements; the row header shows the channel
        # index
        self.table = QtWidgets.QTableWidget(0, len(DATASET_COLUMNS), self)
        self.table.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.NoSelection
        )
        self.table.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        for column, (name, tooltip) in enumerate(DATASET_COLUMNS):
            item = QtWidgets.QTableWidgetItem(name)
            item.setToolTip(tooltip)
            self.table.setHorizontalHeaderItem(column, item)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        # the file names take the spare width and are elided (see
        # lib_qt.ElidedCheckBox) when the dialog is narrower than them
        header.setSectionResizeMode(
            DATASET_COLUMN_FILE, QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        header.setDefaultAlignment(
            QtCore.Qt.AlignmentFlag.AlignLeft
            | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        header.setHighlightSections(False)
        row_header = self.table.verticalHeader()
        row_header.setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        row_header.setDefaultAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        row_header.setMinimumWidth(24)
        row_header.setHighlightSections(False)
        row_header.setToolTip(
            "Channel index (1 is the first loaded dataset).\n"
            "Drag an index to reorder the datasets, or right click\n"
            "it to move its dataset up or down."
        )
        # dragging a section reorders the channels (see
        # _on_row_header_moved)
        row_header.setSectionsMovable(True)
        row_header.sectionMoved.connect(self._on_row_header_moved)
        row_header.setContextMenuPolicy(
            QtCore.Qt.ContextMenuPolicy.CustomContextMenu
        )
        row_header.customContextMenuRequested.connect(
            self._show_row_header_menu
        )
        layout.addWidget(self.table, 4, 0, 1, 3)

        # explains the grayed-out widgets when a single channel is
        # loaded (see set_single_channel_mode)
        self._single_channel_mode = None
        self.single_channel_note = QtWidgets.QLabel()
        self.single_channel_note.setWordWrap(True)
        self.single_channel_note.setVisible(False)
        layout.addWidget(self.single_channel_note, 5, 0, 1, 3)

        self.reset_contrast_button = QtWidgets.QPushButton("Reset contrast")
        self.reset_contrast_button.setToolTip(
            "Reset the contrast of all datasets to 0-100%,\n"
            "i.e., to the global contrast."
        )
        self.reset_contrast_button.setFocusPolicy(
            QtCore.Qt.FocusPolicy.NoFocus
        )
        self.reset_contrast_button.clicked.connect(self.reset_channel_contrast)
        layout.addWidget(
            self.reset_contrast_button,
            3,
            1,
            alignment=QtCore.Qt.AlignmentFlag.AlignLeft,
        )

        self.default_colors = [
            "red",
            "cyan",
            "green",
            "yellow",
            "blue",
            "magenta",
            "orange",
            "amethyst",
            "forestgreen",
            "carmine",
            "purple",
            "sage",
            "jade",
            "azure",
        ]
        # the default colors ordered so that the first ones stay apart
        # for protanopes and deuteranopes (simulated after Machado et
        # al., IEEE TVCG 2009): magenta/green is the usual colorblind-
        # safe pair, and blue tells the fourth channel from the others
        # better than yellow does; the rest follow greedily by the
        # largest smallest color difference to the colors before them
        self.colorblind_safe_colors = [
            "magenta",
            "green",
            "cyan",
            "blue",
            "carmine",
            "jade",
            "red",
            "orange",
            "amethyst",
            "sage",
            "yellow",
            "purple",
            "azure",
            "forestgreen",
        ]
        self.rgb = [
            [1, 0, 0],
            [0, 1, 1],
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 0.5, 0],
            [0.5, 0.5, 1],
            [0, 0.5, 0],
            [0.5, 0, 0],
            [0.5, 0, 1],
            [0.5, 0.5, 0],
            [0, 0.5, 0.5],
            [0, 0.5, 1],
        ]
        # Built-in colormaps: one 3-stop (black -> color -> white)
        # gradient per default solid color, named "<color>_gradient".
        self.builtin_cmap_stops = {
            f"{name}{BUILTIN_CMAP_SUFFIX}": [
                [0.0, 0.0, 0.0, 0.0],
                [0.5, float(rgb[0]), float(rgb[1]), float(rgb[2])],
                [1.0, 1.0, 1.0, 1.0],
            ]
            for name, rgb in zip(self.default_colors, self.rgb)
        }

    def add_entry(self, path: str) -> None:
        """Add the new channel for the given path."""
        # Display only the characters after the last '/' for a long path
        if len(path) > 40:
            path = os.path.basename(path)
            path, ext = os.path.splitext(path)

        # Create 3 buttons for checking, naming and closing the channel
        c = lib_qt.ElidedCheckBox(path)
        c.setToolTip(
            "Left click to tick/untick to show/hide the dataset\n"
            "(only works if multiple datasets are loaded).\n"
            "Right click to display this dataset only\n"
            "(all other datasets are hidden)."
        )
        c.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        c.customContextMenuRequested.connect(
            partial(self.show_only_channel, c)
        )
        # unique (never reused) identifier for this channel; used by the
        # signal handlers to find the channel again, so it must not
        # change when channels are closed and the rows shift up
        channel_id = str(self._next_channel_id)
        self._next_channel_id += 1
        t = QtWidgets.QPushButton()
        t.setIcon(theme.icon("rename"))
        theme.set_button_compact(t)
        t.setToolTip("Change the displayed name of this dataset.")
        t.setObjectName(channel_id)
        p = QtWidgets.QPushButton()
        p.setIcon(theme.icon("delete"))
        theme.set_button_compact(p)
        p.setToolTip("Close this dataset.")
        p.setObjectName(channel_id)

        # Append and setup the buttons
        self.checks.append(c)
        self.checks[-1].setChecked(True)
        self.checks[-1].stateChanged.connect(self.update_viewport)
        self.checks[-1].stateChanged.connect(self.update_rotation_window)

        self.title.append(t)
        self.title[-1].setAutoDefault(False)
        self.title[-1].clicked.connect(
            partial(self.change_title, t.objectName())
        )

        self.closebuttons.append(p)
        self.closebuttons[-1].setAutoDefault(False)
        self.closebuttons[-1].clicked.connect(
            partial(self.close_file, p.objectName(), True)
        )

        # create the self.colorselection widget
        colordrop = QtWidgets.QComboBox(self)
        colordrop.setToolTip(
            "Choose the color or colormap for this dataset.\n"
            "Solid colors are rendered as a black→color gradient.\n"
            "Colormaps map intensity 0 (left of the preview) to\n"
            "intensity 1 (right of the preview).\n"
            "You can also enter a hexadecimal color code "
            "(e.g., #FF5733)."
        )
        colordrop.setEditable(True)
        colordrop.lineEdit().setMaxLength(40)
        self._populate_color_combo(colordrop)
        colordrop.setFixedWidth(self._color_combo_width(colordrop))
        default_color = self.default_channel_color(len(self.checks) - 1)
        colordrop.setCurrentText(default_color)
        _show_text_start(colordrop)
        colordrop.currentIndexChanged.connect(
            partial(_show_text_start, colordrop)
        )
        colordrop.lineEdit().editingFinished.connect(
            partial(_show_text_start, colordrop)
        )
        colordrop.activated.connect(self.update_colors)
        self.colorselection.append(colordrop)
        self.colorselection[-1].currentIndexChanged.connect(
            partial(self.set_color, t.objectName())
        )

        # resolve the initial LUT for this channel
        if self.auto_colors.isChecked():
            colors = lib.get_colors(len(self.checks) + 1)
            initial_lut = render.solid_to_lut(colors[-1])
        else:
            initial_lut = self.resolve_color_identifier(default_color)
        self._channel_luts.append(initial_lut)

        # create the gradient preview widget
        colordisp = QtWidgets.QLabel()
        colordisp.setToolTip(
            "Gradient preview: intensity 0 (left) → intensity 1 (right)."
        )
        colordisp.setFixedSize(CHANNEL_PREVIEW_WIDTH, 14)
        colordisp.setFrameShape(QtWidgets.QFrame.Shape.Box)
        colordisp.setPixmap(
            _gradient_pixmap(initial_lut, width=CHANNEL_PREVIEW_WIDTH)
        )
        self.colordisp_all.append(colordisp)

        # create the color picker button (writes a hex code into the
        # combobox above), shown next to the gradient preview
        picker = QtWidgets.QPushButton("...")
        theme.set_button_compact(picker)
        picker.setAutoDefault(False)
        picker.setToolTip(
            "Pick a solid color for this dataset from a color dialog.\n"
            "The chosen color is entered as a hexadecimal code."
        )
        picker.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        picker.setObjectName(channel_id)
        picker.clicked.connect(
            partial(self.select_channel_color, t.objectName())
        )
        self.colorpickers.append(picker)

        # container holding the gradient preview and the picker button
        preview_widget = QtWidgets.QWidget()
        preview_layout = QtWidgets.QHBoxLayout(preview_widget)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.addWidget(colordisp)
        preview_layout.addWidget(picker)
        self.colorpreviews.append(preview_widget)

        # create the contrast widgets: lower and upper limit in percent
        # of the global contrast window, and a slider bound to them
        contrast_low = QtWidgets.QDoubleSpinBox()
        contrast_low.setToolTip(
            "Lower contrast limit of this dataset, in percent of the\n"
            "global contrast window (0% is the minimum density in\n"
            "Display settings)."
        )
        contrast_high = QtWidgets.QDoubleSpinBox()
        contrast_high.setToolTip(
            "Upper contrast limit of this dataset, in percent of the\n"
            "global contrast window (100% is the maximum density in\n"
            "Display settings). Lower it to brighten the dataset,\n"
            "raise it to dim it."
        )
        for box in (contrast_low, contrast_high):
            box.setKeyboardTracking(False)
            box.setDecimals(1)
            box.setSuffix(" %")
            box.setRange(0.0, CHANNEL_CONTRAST_MAX)
            self._fit_contrast_box_width(box)
        contrast_high.setValue(100.0)
        self._apply_contrast_bounds(contrast_low, contrast_high)
        contrast_slider = lib.SpinBoxRangeSlider(
            contrast_low,
            contrast_high,
            upper=lambda: CHANNEL_CONTRAST_TRACK,
        )
        contrast_slider.setValueLabels(
            "Min. (% of global)", "Max. (% of global)"
        )
        contrast_slider.setMinimumWidth(120)
        for box in (contrast_low, contrast_high):
            box.valueChanged.connect(
                partial(
                    self._apply_contrast_bounds, contrast_low, contrast_high
                )
            )
            box.valueChanged.connect(self.update_channel_contrast)
        contrast_widget = QtWidgets.QWidget()
        contrast_layout = QtWidgets.QHBoxLayout(contrast_widget)
        contrast_layout.setContentsMargins(0, 0, 0, 0)
        contrast_layout.addWidget(contrast_low)
        contrast_layout.addWidget(contrast_slider)
        contrast_layout.addWidget(contrast_high)
        self.contrast_low.append(contrast_low)
        self.contrast_high.append(contrast_high)
        self.contrast_sliders.append(contrast_slider)
        self.contrast_widgets.append(contrast_widget)

        # add all the widgets to a new row of the channel table
        row = self.table.rowCount()
        self.table.insertRow(row)
        self._set_table_row(row)
        self._update_color_selection()

        self._fit_scroll_width()

    def _set_table_row(self, i: int) -> None:
        """Put the widgets of channel ``i`` into row ``i`` of the
        channel table, each wrapped with a small margin so that the
        rows do not touch. Replaces the cells of the row, if any (the
        table deletes them, but not the widgets moved out of them)."""
        widgets = [
            self.checks[i],
            self.title[i],
            self.colorselection[i],
            self.colorpreviews[i],
            self.contrast_widgets[i],
            self.closebuttons[i],
        ]
        for column, widget in enumerate(widgets):
            cell = QtWidgets.QWidget()
            cell_layout = QtWidgets.QHBoxLayout(cell)
            cell_layout.setContentsMargins(4, 2, 4, 2)
            cell_layout.addWidget(widget)
            self.table.setCellWidget(i, column, cell)

    def _on_row_header_moved(
        self, logical: int, old_visual: int, new_visual: int
    ) -> None:
        """Reorder the channels after a row was dragged by its index.

        The header only moves the row on screen; it is moved back and
        the channels are reordered instead, so that the rows and the
        channel indices always agree."""
        header = self.table.verticalHeader()
        header.blockSignals(True)
        header.moveSection(new_visual, old_visual)
        header.blockSignals(False)
        self.move_channel(old_visual, new_visual)

    def _show_row_header_menu(self, position: QtCore.QPoint) -> None:
        """Right click menu of the channel index: move the channel up,
        down, to the top or to the bottom."""
        header = self.table.verticalHeader()
        i = header.logicalIndexAt(position)
        n_channels = len(self.checks)
        if i < 0 or n_channels < 2:
            return
        menu = QtWidgets.QMenu(self)
        for text, j in (
            ("Move to top", 0),
            ("Move up", i - 1),
            ("Move down", i + 1),
            ("Move to bottom", n_channels - 1),
        ):
            action = menu.addAction(text, partial(self.move_channel, i, j))
            action.setEnabled(0 <= j < n_channels and j != i)
        menu.exec(header.viewport().mapToGlobal(position))

    def move_channel(self, i: int, j: int) -> None:
        """Move channel ``i`` to index ``j``; the channels in between
        move by one.

        Parameters
        ----------
        i : int
            Index of the channel to be moved.
        j : int
            Its new index.
        """
        order = list(range(len(self.checks)))
        order.insert(j, order.pop(i))
        self.reorder_channels(order)

    def reorder_channels(self, order: list[int]) -> None:
        """Reorder the loaded channels: the rows of the channel table
        and everything in Render that refers to the channels by their
        index (see ``View.reorder_channels``).

        Parameters
        ----------
        order : list of ints
            The channel indices in the new order, i.e., the channel at
            index ``order[k]`` moves to index ``k``.
        """
        order = [int(i) for i in order]
        if sorted(order) != list(range(len(self.checks))):
            raise ValueError(
                f"{order} is not a reordering of the {len(self.checks)} "
                "loaded channels."
            )
        if order == sorted(order):
            return
        view = self.window.view
        if view._move_channels:
            return  # the Move tool is dragging channels
        resi_dialogs = [
            dialog
            for dialog in self.window.dialogs
            if isinstance(dialog, RESIDialog) and dialog.isVisible()
        ]
        if resi_dialogs:
            QtWidgets.QMessageBox.information(
                self,
                "Reorder channels",
                "Close the RESI dialog before reordering the channels.",
            )
            return
        for items in (
            self.checks,
            self.title,
            self.closebuttons,
            self.colorselection,
            self.colordisp_all,
            self.colorpickers,
            self.colorpreviews,
            self.contrast_low,
            self.contrast_high,
            self.contrast_sliders,
            self.contrast_widgets,
            self._channel_luts,
        ):
            items[:] = [items[old] for old in order]
        for i in range(len(self.checks)):
            self._set_table_row(i)
        view.reorder_channels(order)
        # automatic coloring colors the channels by their index
        if self.auto_colors.isChecked():
            for i in range(len(self.checks)):
                self.set_color(i)
        self.window.setWindowTitle(
            f"Picasso v{__version__}: Render. File: "
            f"{os.path.basename(view.locs_paths[-1])}"
        )
        self.channel_contrast_changed.emit()
        self.update_viewport()
        self.update_rotation_window()

    def set_single_channel_mode(self, mode: str | None) -> None:
        """Gray out the widgets that the rendering of a single loaded
        channel ignores and show a note saying why; enable them again
        when several channels are loaded.

        A single channel never uses the per-channel color, contrast or
        automatic coloring. Without groups or rendering
        by property it is drawn with the Display settings colormap, so
        the background color is ignored as well.

        Parameters
        ----------
        mode : {"colormap", "group", "property"} or None
            How the single channel is rendered: with the colormap,
            split by its ``group`` column or by a property. None if
            several channels are loaded.
        """
        if mode == self._single_channel_mode:
            return
        self._single_channel_mode = mode
        unused = " Color, contrast and automatic coloring "
        notes = {
            "colormap": (
                "A single channel is rendered with the colormap from "
                "Display settings (Ctrl+D)." + unused + "and the "
                "background color apply only to several channels; "
                "'Invert colors' inverts the colormap."
            ),
            "group": (
                "The groups of this channel are colored automatically, "
                "all with the same intensity." + unused + "apply only "
                "to several channels."
            ),
            "property": (
                "Rendering by property colors the localizations with the "
                "property colormap from Display settings (Ctrl+D)."
                + unused
                + "apply only to several channels."
            ),
        }
        multichannel = mode is None
        for widget in [
            self.auto_colors,
            *self.colorpreviews,
            *self.contrast_widgets,
            self.reset_contrast_button,
        ]:
            widget.setEnabled(multichannel)
        self._update_color_selection()
        for widget in [self.background_button, self.background_swatch]:
            widget.setEnabled(mode != "colormap")
        self.single_channel_note.setText(notes.get(mode, ""))
        self.single_channel_note.setVisible(not multichannel)

    def _update_color_selection(self) -> None:
        """Gray out the color selection of the channels (combobox and
        color picker) while automatic coloring overrides it or a single
        channel is loaded."""
        manual = (
            self._single_channel_mode is None
            and not self.auto_colors.isChecked()
        )
        for widget in [*self.colorselection, *self.colorpickers]:
            widget.setEnabled(manual)

    def _fit_scroll_width(self) -> None:
        """Set the minimum width of the channel table so that it fits
        horizontally without a scrollbar, with the file names shrunk to
        their minimum (they are elided, see ``lib_qt.ElidedCheckBox``).
        Long file names therefore do not widen the dialog, and closing
        or renaming a channel lets it shrink again."""
        table = self.table
        header = table.horizontalHeader()
        needed = table.verticalHeader().sizeHint().width()
        for column in range(table.columnCount()):
            if column == DATASET_COLUMN_FILE:
                content = max(
                    (
                        table.cellWidget(row, column).minimumSizeHint().width()
                        for row in range(table.rowCount())
                        if table.cellWidget(row, column) is not None
                    ),
                    default=0,
                )
            else:
                content = table.sizeHintForColumn(column)
            needed += max(content, header.sectionSizeHint(column))
        needed += 2 * table.frameWidth()
        needed += table.style().pixelMetric(
            QtWidgets.QStyle.PixelMetric.PM_ScrollBarExtent
        )
        table.setMinimumWidth(needed)

    def update_colors(self) -> None:
        """Change colors in self.colordisp_all and updates the scene in
        the main window."""
        n_channels = len(self.checks)
        for i in range(n_channels):
            self.set_color(i)
        self.update_viewport()

    def change_title(self, button_name: str) -> None:
        """Open QInputDialog to enter the new title for a given
        channel and set the new title."""
        for i in range(len(self.title)):
            if button_name == self.title[i].objectName():
                new_title, ok = QtWidgets.QInputDialog.getText(
                    self,
                    "Set the new title",
                    'Type "reset" to get the original title.',
                )
                if ok:
                    if new_title == "Reset" or new_title == "reset":
                        # the original title, see ``add_entry``
                        path = self.window.view.locs_paths[i]
                        if len(path) > 40:
                            path = os.path.basename(path)
                            path, ext = os.path.splitext(path)
                        self.checks[i].setText(path)
                    else:
                        self.checks[i].setText(new_title)
                    self.update_viewport()
                    self._fit_scroll_width()
                break

    def _remove_channel_widgets(self, i: int) -> None:
        """Remove and delete the Dataset Dialog widgets of channel
        ``i``, and drop them from the per-channel widget lists."""
        # the table deletes the cell widgets of the removed row and
        # moves the rows below up
        self.table.removeRow(i)

        del self.checks[i]
        del self.title[i]
        del self.colorselection[i]
        del self.colordisp_all[i]
        del self.colorpickers[i]
        del self.colorpreviews[i]
        del self.contrast_low[i]
        del self.contrast_high[i]
        del self.contrast_sliders[i]
        del self.contrast_widgets[i]
        del self.closebuttons[i]
        del self._channel_luts[i]
        self._fit_scroll_width()

    def _update_after_channel_deleted(self, i: int) -> None:
        """Update the state that depends on the remaining channels
        once channel ``i``'s View-side attributes have been deleted."""
        # hide the 3D-only actions if no remaining channel has z data
        if not any("z" in locs.columns for locs in self.window.view.locs):
            for action in self.window.actions_3d:
                action.setVisible(False)

        if len(self.window.view.locs) == 1:
            if "group" in self.window.view.locs[0].columns:
                self.window.view.group_color = render.get_group_color(
                    self.window.view.locs[0]
                )

    def _delete_channel_drift_data(self, i: int) -> None:
        """Delete the drift-correction data of channel ``i``, if
        any was provided."""
        view = self.window.view
        for items in (view._drift, view._driftfiles):
            if i < len(items):
                del items[i]

    def _update_render_by_property_dialog(self) -> None:
        """Enable render-by-property only when a single channel is
        left, and refresh its parameter list for that channel."""
        disp_sett_dlg = self.window.display_settings_dlg
        disp_sett_dlg.render_check.setChecked(False)
        if len(self.checks) == 1:
            disp_sett_dlg.render_groupbox.content.setEnabled(True)
            disp_sett_dlg.parameter.clear()
            disp_sett_dlg.parameter.addItems(
                self.window.view.locs[0].columns.to_list()
            )
        else:
            disp_sett_dlg.render_groupbox.content.setEnabled(False)

    def _close_one_channel(self, i: int, render_=True) -> None:
        """Close the channel with the given index and delete all
        corresponding attributes."""
        self._remove_channel_widgets(i)

        # delete all the View attributes
        del self.window.view.locs[i]
        del self.window.view.locs_paths[i]
        del self.window.view.infos[i]
        del self.window.view.index_blocks[i]
        del self.window.view.render_index[i]
        render.backend.release_uploads()  # GPU memory of the dataset
        self._update_after_channel_deleted(i)

        self._delete_channel_drift_data(i)

        # update the window and adjust the size of the
        # Dataset Dialog
        if render_:
            self.update_viewport()

        # update the window title
        self.window.setWindowTitle(
            f"Picasso v{__version__}: Render. File: "
            f"{os.path.basename(self.window.view.locs_paths[-1])}"
        )

        # if only one channel left, allow render by property
        self._update_render_by_property_dialog()

        # remove the channel from test clustering dialog
        self.window.test_clusterer_dialog.channels.removeItem(i)
        self.window.tools_settings_dialog.remove_move_channel(i)
        # the steps to undo refer to the channels by their index
        self.window.view.clear_undo_history()

    def close_file(self, i: int | str, render=True) -> None:
        """Close a given channel (defined by its index of name) and
        delete all corresponding attributes."""
        if isinstance(i, str):
            for j in range(len(self.closebuttons)):
                if i == self.closebuttons[j].objectName():
                    i = j

        # restart the main window if the last channel is closed
        if len(self.closebuttons) == 1:
            self.window.remove_locs()
        else:
            self._close_one_channel(i, render)

    def show_only_channel(
        self, check: QtWidgets.QCheckBox, position=None
    ) -> None:
        """Tick the given channel's checkbox and untick all others, so
        that only one channel is displayed.

        Called when right-clicking a channel's checkbox.

        Parameters
        ----------
        check : QCheckBox
            Checkbox of the channel to be displayed.
        position : QPoint, optional
            Position of the right click, ignored.
        """
        # block signals to update the scene only once
        for c in self.checks:
            c.blockSignals(True)
            c.setChecked(c is check)
            c.blockSignals(False)
        self.update_viewport()
        self.update_rotation_window()

    def update_viewport(self) -> None:
        """Update the scene in the main window."""
        if self.auto_display.isChecked():
            if self.window.view.viewport:
                self.window.view.update_scene()

    def update_rotation_window(self) -> None:
        """Update the scene in the rotation window, if it is open, so
        that (un)ticking channels here is reflected there too."""
        if not self.auto_display.isChecked():
            return
        window_rot = getattr(self.window, "window_rot", None)
        if window_rot is None or not window_rot.isVisible():
            return
        view_rot = window_rot.view_rot
        if view_rot.locs and getattr(view_rot, "viewport", None):
            # the rotation window keeps its own copy of the picked locs,
            # while the colors it renders with come from the main view;
            # reload if files were added/removed since the last load so
            # that both agree on the number of channels
            if len(view_rot.locs) != len(self.window.view.locs):
                if not self.window.view._picks:
                    return  # nothing to reload from
                view_rot.load_locs(update_window=True)
            view_rot.update_scene()

    @staticmethod
    def _fit_contrast_box_width(box: QtWidgets.QDoubleSpinBox) -> None:
        """Fix the width of a contrast spin box to its widest value.

        The size hint follows the range, which
        ``_apply_contrast_bounds`` narrows on every change, so the box
        would change its width while the slider is dragged. Qt's hint
        also reserves room for an extra space; the fixed width fits
        the widest value exactly, plus the frame and the arrows.

        Parameters
        ----------
        box : QDoubleSpinBox
            The spin box, with its full range set.
        """
        option = QtWidgets.QStyleOptionSpinBox()
        box.initStyleOption(option)
        option.rect = QtCore.QRect(QtCore.QPoint(0, 0), box.sizeHint())
        edit_field = box.style().subControlRect(
            QtWidgets.QStyle.ComplexControl.CC_SpinBox,
            option,
            QtWidgets.QStyle.SubControl.SC_SpinBoxEditField,
            box,
        )
        overhead = option.rect.width() - edit_field.width()
        text = box.textFromValue(box.maximum()) + box.suffix()
        text_width = box.fontMetrics().horizontalAdvance(text)
        box.setFixedWidth(overhead + text_width + 4)  # 4: cursor, margin

    @staticmethod
    def _apply_contrast_bounds(
        low_box: QtWidgets.QDoubleSpinBox,
        high_box: QtWidgets.QDoubleSpinBox,
        *args,
    ) -> None:
        """Keep a channel's lower contrast limit below its upper one by
        bounding each spin box with the other's value.

        Parameters
        ----------
        low_box, high_box : QDoubleSpinBox
            The lower and upper contrast limit of the channel.
        *args
            Ignored; lets the method be connected to value signals.
        """
        step = 10 ** -high_box.decimals()
        low_box.setMaximum(high_box.value() - step)
        high_box.setMinimum(low_box.value() + step)

    def update_channel_contrast(self) -> None:
        """Re-color the main and the 3D window with the new per-channel
        contrast. Only the compositing changes, so the cached renders
        are reused."""
        self.channel_contrast_changed.emit()
        if not self.auto_display.isChecked():
            return
        if self.window.view.viewport:
            self.window.view.update_scene(use_cache=True)
        window_rot = getattr(self.window, "window_rot", None)
        if window_rot is None or not window_rot.isVisible():
            return
        view_rot = window_rot.view_rot
        if (
            view_rot.locs
            and getattr(view_rot, "viewport", None)
            # with a different number of channels the 3D window has to
            # reload first, see update_rotation_window
            and len(view_rot.locs) == len(self.window.view.locs)
        ):
            view_rot.update_scene(use_cache=True)

    def set_channel_contrast(
        self, i: int, low: float, high: float, update: bool = True
    ) -> None:
        """Set the contrast of channel ``i``.

        Parameters
        ----------
        i : int
            Index of the channel.
        low, high : float
            Lower and upper contrast limit in percent of the global
            contrast window, ``0 <= low < high``.
        update : bool, optional
            If True, the main and the 3D window are re-colored. Default
            is True.
        """
        low_box = self.contrast_low[i]
        high_box = self.contrast_high[i]
        low = min(max(float(low), 0.0), CHANNEL_CONTRAST_MAX)
        high = min(max(float(high), 0.0), CHANNEL_CONTRAST_MAX)
        if not low < high:
            return
        for box in (low_box, high_box):
            box.blockSignals(True)
        try:
            low_box.setRange(0.0, CHANNEL_CONTRAST_MAX)
            high_box.setRange(0.0, CHANNEL_CONTRAST_MAX)
            low_box.setValue(low)
            high_box.setValue(high)
            self._apply_contrast_bounds(low_box, high_box)
        finally:
            for box in (low_box, high_box):
                box.blockSignals(False)
        self.contrast_sliders[i].sync()
        if update:
            self.update_channel_contrast()

    def export_channel_contrast(self) -> dict:
        """The contrast of every channel, ticked or not, as saved in the
        .yaml file with exported images (see ``View.load_screenshot``).

        Returns
        -------
        info : dict
            Maps ``CHANNEL_CONTRAST_KEY`` to the ``[low, high]``
            contrast limits of each channel in percent of the global
            contrast window.
        """
        return {
            CHANNEL_CONTRAST_KEY: [
                [low.value(), high.value()]
                for low, high in zip(self.contrast_low, self.contrast_high)
            ]
        }

    def reset_channel_contrast(self) -> None:
        """Reset the contrast of all channels to the global contrast
        (0-100%)."""
        for i in range(len(self.contrast_low)):
            self.set_channel_contrast(i, 0.0, 100.0, update=False)
        self.update_channel_contrast()

    def select_background_color(self) -> None:
        """Open a color picker to choose the multichannel background
        color and refresh the scene."""
        initial = QtGui.QColor.fromRgbF(*self.background_color, 1.0)
        chosen = QtWidgets.QColorDialog.getColor(
            initial, self, "Pick background color"
        )
        if not chosen.isValid():
            return
        self.background_color = (
            chosen.redF(),
            chosen.greenF(),
            chosen.blueF(),
        )
        self._update_background_swatch()
        self.update_viewport()
        self.window.link_notify("background_legend")

    def select_channel_color(self, button_name: str) -> None:
        """Open a color picker for one channel and write the chosen
        color into its combobox as a hexadecimal code."""
        n = None
        for j in range(len(self.title)):
            if button_name == self.title[j].objectName():
                n = j
                break
        if n is None:
            return

        if self.auto_colors.isChecked():
            QtWidgets.QMessageBox.information(
                self,
                "Automatic coloring",
                "Untick 'Automatic coloring' to set colors manually.",
            )
            return

        initial = QtGui.QColor.fromRgbF(*self.legend_color(n), 1.0)
        chosen = QtWidgets.QColorDialog.getColor(
            initial, self, f"Pick color for {self.checks[n].text()}"
        )
        if not chosen.isValid():
            return

        hexcode = f"#{chosen.red():02X}{chosen.green():02X}{chosen.blue():02X}"
        combo = self.colorselection[n]
        combo.blockSignals(True)
        combo.setCurrentText(hexcode)
        combo.blockSignals(False)
        self.set_color(n)
        self.update_viewport()

    def _update_background_swatch(self) -> None:
        """Refresh the small swatch showing the current background
        color."""
        r, g, b = (int(round(255 * c)) for c in self.background_color)
        self.background_swatch.setStyleSheet(
            f"background-color: rgb({r}, {g}, {b}); border: 1px solid gray;"
        )

    def set_color(self, n: int | str) -> None:
        """Resolve the current channel selection to a (256, 3) LUT,
        cache it, and refresh the gradient preview."""
        if isinstance(n, str):
            for j in range(len(self.title)):
                if n == self.title[j].objectName():
                    n = j
        if n is None or n >= len(self.colordisp_all):
            return  # widget already torn down (closing a channel)

        if self.auto_colors.isChecked():
            n_channels = len(self.checks)
            rgb = lib.get_colors(n_channels)[n]
            lut = render.solid_to_lut(rgb)
        else:
            color = self.colorselection[n].currentText()
            try:
                lut = self.resolve_color_identifier(color)
            except ValueError:
                # Keep the previous LUT so the preview doesn't flicker;
                # read_colors will raise the user-facing warning.
                lut = self._channel_luts[n]
        self._channel_luts[n] = lut
        self.colordisp_all[n].setPixmap(
            _gradient_pixmap(lut, width=CHANNEL_PREVIEW_WIDTH)
        )

    def resolve_color_identifier(self, name: str) -> lib.FloatArray2D:
        """Resolve a free-text identifier from a channel combobox into
        a (256, 3) float32 LUT. Raises ``ValueError`` for unknown
        identifiers.

        Resolution order: default_colors → hex code → built-in
        gradient colormap → user-defined custom colormap.
        """
        if name in self.default_colors:
            rgb = self.rgb[self.default_colors.index(name)]
            return render.solid_to_lut(rgb)
        if lib.is_hexadecimal(name):
            hexstr = name.lstrip("#")
            rgb = tuple(int(hexstr[i : i + 2], 16) / 255 for i in (0, 2, 4))
            return render.solid_to_lut(rgb)
        if name in self.builtin_cmap_stops:
            cached = self._builtin_cmap_lut_cache.get(name)
            if cached is None:
                cached = render.stops_to_lut(self.builtin_cmap_stops[name])
                self._builtin_cmap_lut_cache[name] = cached
            return cached
        user_cmaps = getattr(self.window, "custom_colormaps_stops", {})
        if name in user_cmaps:
            cached = self._user_cmap_lut_cache.get(name)
            if cached is None:
                cached = render.stops_to_lut(user_cmaps[name])
                self._user_cmap_lut_cache[name] = cached
            return cached
        raise ValueError(f"Unknown color identifier: '{name}'")

    def _color_combo_width(self, combobox: QtWidgets.QComboBox) -> int:
        """Width of a per-channel color combobox that fits the solid
        color names of up to ``CHANNEL_COLOR_CHARS`` characters and
        hexadecimal codes, including the frame and the arrow."""
        texts = [
            name
            for name in self.default_colors
            if len(name) <= CHANNEL_COLOR_CHARS
        ] + ["#FF5733"]
        metrics = combobox.fontMetrics()
        contents = QtCore.QSize(
            max(metrics.horizontalAdvance(text) for text in texts),
            metrics.height(),
        )
        option = QtWidgets.QStyleOptionComboBox()
        combobox.initStyleOption(option)
        size = combobox.style().sizeFromContents(
            QtWidgets.QStyle.ContentsType.CT_ComboBox,
            option,
            contents,
            combobox,
        )
        return size.width()

    def _populate_color_combo(self, combobox: QtWidgets.QComboBox) -> None:
        """Fill a per-channel combobox with solid colors, curated
        matplotlib colormaps, and any user-defined custom colormaps."""
        model = QtGui.QStandardItemModel(combobox)

        def add_header(text: str) -> None:
            item = QtGui.QStandardItem(text)
            item.setFlags(QtCore.Qt.ItemFlag.NoItemFlags)
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            model.appendRow(item)

        def add_item(text: str) -> None:
            model.appendRow(QtGui.QStandardItem(text))

        add_header("— Solid colors —")
        for c in self.default_colors:
            add_item(c)
        add_header("— Built-in colormaps —")
        for c in self.builtin_cmap_stops:
            add_item(c)
        user_cmaps = getattr(self.window, "custom_colormaps_stops", {})
        if user_cmaps:
            add_header("— Custom —")
            for c in sorted(user_cmaps.keys()):
                add_item(c)
        combobox.setModel(model)
        # the combobox is narrower than the longest names, so widen the
        # popup list to show them in full
        view = combobox.view()
        view.setMinimumWidth(
            view.sizeHintForColumn(0)
            + view.verticalScrollBar().sizeHint().width()
        )

    def refresh_color_lists(self) -> None:
        """Rebuild every channel combobox to reflect changes in the
        custom-colormap registry. Preserves each channel's current
        selection where possible."""
        # invalidate any stale cached user-cmap LUTs first
        user_cmaps = getattr(self.window, "custom_colormaps_stops", {})
        self._user_cmap_lut_cache = {
            k: v
            for k, v in self._user_cmap_lut_cache.items()
            if k in user_cmaps
        }
        for i, combo in enumerate(self.colorselection):
            previous = combo.currentText()
            combo.blockSignals(True)
            self._populate_color_combo(combo)
            try:
                self.resolve_color_identifier(previous)
                combo.setCurrentText(previous)
            except ValueError:
                combo.setCurrentText(self.default_channel_color(i))
            combo.blockSignals(False)
            _show_text_start(combo)
            self.set_color(i)

    def open_custom_cmap_editor(self) -> None:
        """Open the modal dialog for editing user-defined colormaps."""
        dialog = CustomColormapDialog(self.window)
        dialog.exec()

    def legend_color(self, n: int) -> tuple[float, float, float]:
        """Return a representative ``(r, g, b)`` in [0, 1] for channel
        ``n``, sampled from its LUT at :data:`LEGEND_SAMPLE_IDX`.

        Used by legend / histogram / profile drawing code that needs
        a single color per channel.
        """
        lut = self._channel_luts[n]
        return tuple(float(v) for v in lut[LEGEND_SAMPLE_IDX])

    def legend_color_8bit(self, n: int) -> tuple[int, int, int]:
        """8-bit variant of :meth:`legend_color` (each component 0–255)."""
        return tuple(int(round(v * 255)) for v in self.legend_color(n))

    def default_channel_colors(self) -> list[str]:
        """The colors given to newly loaded channels, in order.

        ``colorblind_safe_colors`` while ``colorblind_safe`` is ticked.
        Otherwise read from ``CHANNEL_COLORS_KEY`` in the Render
        section of the user settings, followed by the built-in default
        colors that it does not name; entries that are not valid colors
        are skipped. A missing key is written with the built-in default
        colors (so that it is visible in the file), unless the file on
        disk could not be read.

        Returns
        -------
        colors : list of str
            Color identifiers (names, hexadecimal codes or colormaps).
        """
        if self.colorblind_safe.isChecked():
            return list(self.colorblind_safe_colors)
        settings = io.load_user_settings()
        render_settings = settings["Render"]
        stored = None
        if isinstance(render_settings, dict):
            stored = render_settings.get(CHANNEL_COLORS_KEY)
            if stored is None and not io.settings_file_is_broken():
                render_settings[CHANNEL_COLORS_KEY] = list(self.default_colors)
                io.save_user_settings(settings)
        colors = []
        if isinstance(stored, list):
            for color in stored:
                try:
                    self.resolve_color_identifier(str(color))
                except ValueError:
                    continue
                colors.append(str(color))
        colors += [c for c in self.default_colors if c not in colors]
        return colors

    def default_channel_color(self, i: int) -> str:
        """The color given to the ``i``-th loaded channel (0-based);
        channels beyond the list of default colors get the last one."""
        colors = self.default_channel_colors()
        return colors[min(i, len(colors) - 1)]

    def save_default_colors(self) -> None:
        """Save the colors of the loaded channels as the colors given
        to newly loaded channels, followed by the built-in default
        colors that they do not use."""
        colors = []
        for i, combo in enumerate(self.colorselection):
            color = combo.currentText()
            try:
                self.resolve_color_identifier(color)
            except ValueError:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Default colors",
                    f"The color '{color}' of channel {i + 1} is not valid.",
                )
                return
            colors.append(color)
        if not colors:
            QtWidgets.QMessageBox.information(
                self,
                "Default colors",
                "Load channels and set their colors first.",
            )
            return
        colors += [c for c in self.default_colors if c not in colors]
        self._write_default_colors(colors)

    def restore_default_colors(self) -> None:
        """Give newly loaded channels the built-in default colors."""
        self._write_default_colors(list(self.default_colors))

    def _write_default_colors(self, colors: list[str]) -> None:
        """Write the colors given to newly loaded channels to the user
        settings and untick ``colorblind_safe`` (which would otherwise
        replace them), leaving the loaded channels as they are."""
        settings = io.load_user_settings()
        if not isinstance(settings["Render"], dict):
            settings["Render"] = {}
        settings["Render"][CHANNEL_COLORS_KEY] = colors
        settings["Render"][COLORBLIND_SAFE_KEY] = False
        io.save_user_settings(settings)
        self.colorblind_safe.blockSignals(True)
        self.colorblind_safe.setChecked(False)
        self.colorblind_safe.blockSignals(False)

    def set_colorblind_safe(self, checked: bool) -> None:
        """Save whether the channels get the colorblind-safe colors and
        recolor the loaded channels with the colors that newly loaded
        channels get (unticking ``auto_colors``, which would hide
        them)."""
        settings = io.load_user_settings()
        if not isinstance(settings["Render"], dict):
            settings["Render"] = {}
        settings["Render"][COLORBLIND_SAFE_KEY] = checked
        io.save_user_settings(settings)
        for i, combo in enumerate(self.colorselection):
            combo.blockSignals(True)
            combo.setCurrentText(self.default_channel_color(i))
            combo.blockSignals(False)
            _show_text_start(combo)
        if self.auto_colors.isChecked():
            # its stateChanged handlers update the colors
            self.auto_colors.setChecked(False)
        else:
            self.update_colors()

    def save_colors(self) -> None:
        """Save the list of colors as a .txt file."""
        colornames = [_.currentText() for _ in self.colorselection]
        out_path = (
            os.path.splitext(self.window.view.locs_paths[0])[0] + "_colors.txt"
        )
        path, ext = lib.get_save_filename_ext_dialog(
            self, "Save colors to", out_path, filter="*.txt"
        )
        if path:
            with open(path, "w") as file:
                for color in colornames:
                    file.write(color + "\n")

    def load_colors(self) -> None:
        """Load a list of colors / colormap identifiers from a .txt
        file (one identifier per line)."""
        path, ext = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load colors from .txt",
            directory=self.window.pwd,
            filter="*.txt",
        )
        if path:
            with open(path, "r") as file:
                colors = file.readlines()
                colornames = [color.rstrip() for color in colors]

            # the names are given to the channels in order; extra names
            # are ignored and extra channels keep their colors
            colornames = [name for name in colornames if name]
            # check that all the names resolve through the same lookup
            # used by the renderer (default colors, hex codes, curated
            # matplotlib cmaps, or known user-defined custom cmaps).
            for i, color in enumerate(colornames):
                try:
                    self.resolve_color_identifier(color)
                except ValueError as e:
                    raise ValueError(
                        f"'{color}' at position {i + 1} is invalid."
                    ) from e

            # add the names to the 'Color' column (self.colorselection)
            for color_, name in zip(self.colorselection, colornames):
                color_.setCurrentText(name)
            self.update_colors()

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(700, 500)


class CustomColormapDialog(lib.Dialog):
    """Modal editor for user-defined colormaps.

    Each colormap is a named list of 2-5 color stops; each stop is
    ``(position, R, G, B)`` with ``position`` in [0, 1], strictly
    increasing, first stop at 0.0 and last at 1.0. Stops are linearly
    interpolated into a (256, 3) LUT when applied.

    Custom colormaps are stored on the main window as
    ``custom_colormaps_stops`` and persisted in ``~/.picasso/settings.yaml``.

    Every mutation (new / duplicate / rename / delete / stop edit) is
    committed immediately to the window state and to settings.yaml —
    there is no "save vs. cancel" working-copy.
    """

    _MAX_STOPS = 5
    _MIN_STOPS = 2

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Custom colormaps")
        self.setModal(True)
        self.resize(640, 360)

        # The source of truth is ``window.custom_colormaps_stops``; the
        # dialog mutates it in place and persists on each change.
        if not hasattr(window, "custom_colormaps_stops"):
            window.custom_colormaps_stops = {}
        self._current_name: str | None = None
        self._suppress_signals = False

        layout = QtWidgets.QHBoxLayout(self)

        # ---- left pane: list + new/duplicate/rename/delete buttons
        left = QtWidgets.QVBoxLayout()
        self.name_list = QtWidgets.QListWidget()
        self.name_list.currentItemChanged.connect(self._on_name_selected)
        left.addWidget(self.name_list)

        btn_row = QtWidgets.QHBoxLayout()
        self.new_btn = QtWidgets.QPushButton("New")
        self.new_btn.clicked.connect(self._on_new)
        btn_row.addWidget(self.new_btn)
        self.dup_btn = QtWidgets.QPushButton("Duplicate")
        self.dup_btn.clicked.connect(self._on_duplicate)
        btn_row.addWidget(self.dup_btn)
        left.addLayout(btn_row)
        btn_row2 = QtWidgets.QHBoxLayout()
        self.rename_btn = QtWidgets.QPushButton("Rename")
        self.rename_btn.clicked.connect(self._on_rename)
        btn_row2.addWidget(self.rename_btn)
        self.delete_btn = QtWidgets.QPushButton("Delete")
        self.delete_btn.clicked.connect(self._on_delete)
        btn_row2.addWidget(self.delete_btn)
        left.addLayout(btn_row2)
        layout.addLayout(left, 1)

        # ---- right pane: editor for the currently-selected colormap
        right = QtWidgets.QVBoxLayout()
        right.addWidget(QtWidgets.QLabel("Stops (position 0 → 1):"))
        self.stops_table = QtWidgets.QTableWidget(0, 4)
        self.stops_table.setHorizontalHeaderLabels(["Position", "R", "G", "B"])
        self.stops_table.horizontalHeader().setStretchLastSection(True)
        self.stops_table.cellChanged.connect(self._on_cell_changed)
        self.stops_table.cellDoubleClicked.connect(
            self._on_cell_double_clicked
        )
        right.addWidget(self.stops_table)

        stop_btn_row = QtWidgets.QHBoxLayout()
        self.add_stop_btn = QtWidgets.QPushButton("Add stop")
        self.add_stop_btn.clicked.connect(self._on_add_stop)
        stop_btn_row.addWidget(self.add_stop_btn)
        self.remove_stop_btn = QtWidgets.QPushButton("Remove stop")
        self.remove_stop_btn.clicked.connect(self._on_remove_stop)
        stop_btn_row.addWidget(self.remove_stop_btn)
        right.addLayout(stop_btn_row)

        right.addWidget(QtWidgets.QLabel("Preview:"))
        self.preview_label = QtWidgets.QLabel()
        self.preview_label.setFixedHeight(20)
        self.preview_label.setFrameShape(QtWidgets.QFrame.Shape.Box)
        right.addWidget(self.preview_label)
        right.addStretch(1)

        action_row = QtWidgets.QHBoxLayout()
        self.close_btn = QtWidgets.QPushButton("Close")
        self.close_btn.setDefault(True)
        self.close_btn.clicked.connect(self.accept)
        self._focus_buttons.append("Close")
        action_row.addStretch(1)
        action_row.addWidget(self.close_btn)
        right.addLayout(action_row)

        layout.addLayout(right, 2)

        self._refresh_name_list()
        if self.name_list.count():
            self.name_list.setCurrentRow(0)
        else:
            self._set_editor_enabled(False)

    @property
    def _stops(self) -> dict[str, list[list[float]]]:
        """Live reference to the window-level cmap registry. All
        mutations to the registry should be written through this
        property so that ``_commit`` picks them up."""
        return self.window.custom_colormaps_stops

    def _commit(self) -> None:
        """Persist the current cmap registry to settings.yaml, drop
        cached LUTs, and refresh every channel combobox. Called after
        every mutation so the editor has no working-copy state."""
        # invalidate any cached LUTs that no longer match current stops
        cache = self.window.dataset_dialog._user_cmap_lut_cache
        for name in list(cache.keys()):
            if name not in self._stops:
                del cache[name]
            elif cache[name] is not None:
                # stops may have changed for this name; force re-resolve
                del cache[name]
        # persist to ~/.picasso/settings.yaml
        try:
            settings = io.load_user_settings()
            settings["Render"]["CustomColormaps"] = {
                name: [list(stop) for stop in stops]
                for name, stops in self._stops.items()
            }
            io.save_user_settings(settings)
        except Exception as exc:
            # Surface the failure rather than silently dropping it so
            # the user knows their change didn't reach disk.
            QtWidgets.QMessageBox.warning(
                self,
                "Could not save settings",
                f"Failed to persist custom colormaps to disk:\n{exc}",
            )
        self.window.dataset_dialog.refresh_color_lists()

    # ---------------- list management ----------------

    def _refresh_name_list(self) -> None:
        self.name_list.blockSignals(True)
        self.name_list.clear()
        for name in sorted(self._stops.keys()):
            self.name_list.addItem(name)
        self.name_list.blockSignals(False)

    def _on_name_selected(
        self,
        current: QtWidgets.QListWidgetItem | None,
        _previous: QtWidgets.QListWidgetItem | None,
    ) -> None:
        if current is None:
            self._current_name = None
            self._set_editor_enabled(False)
            self.stops_table.setRowCount(0)
            self.preview_label.clear()
            return
        self._current_name = current.text()
        self._set_editor_enabled(True)
        self._load_stops_into_table(self._stops[self._current_name])

    def _set_editor_enabled(self, enabled: bool) -> None:
        for w in (
            self.stops_table,
            self.add_stop_btn,
            self.remove_stop_btn,
            self.rename_btn,
            self.delete_btn,
            self.dup_btn,
        ):
            w.setEnabled(enabled)

    def _on_new(self) -> None:
        name = self._prompt_new_name(default="Custom1")
        if not name:
            return
        self._stops[name] = [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
        self._commit()
        self._refresh_name_list()
        items = self.name_list.findItems(
            name, QtCore.Qt.MatchFlag.MatchExactly
        )
        if items:
            self.name_list.setCurrentItem(items[0])

    def _on_duplicate(self) -> None:
        if self._current_name is None:
            return
        name = self._prompt_new_name(default=f"{self._current_name}_copy")
        if not name:
            return
        self._stops[name] = [
            list(stop) for stop in self._stops[self._current_name]
        ]
        self._commit()
        self._refresh_name_list()
        items = self.name_list.findItems(
            name, QtCore.Qt.MatchFlag.MatchExactly
        )
        if items:
            self.name_list.setCurrentItem(items[0])

    def _on_rename(self) -> None:
        if self._current_name is None:
            return
        name = self._prompt_new_name(default=self._current_name, renaming=True)
        if not name or name == self._current_name:
            return
        self._stops[name] = self._stops.pop(self._current_name)
        self._current_name = name
        self._commit()
        self._refresh_name_list()
        items = self.name_list.findItems(
            name, QtCore.Qt.MatchFlag.MatchExactly
        )
        if items:
            self.name_list.setCurrentItem(items[0])

    def _on_delete(self) -> None:
        if self._current_name is None:
            return
        confirm = QtWidgets.QMessageBox.question(
            self,
            "Delete colormap",
            f"Delete custom colormap '{self._current_name}'?",
        )
        if confirm != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        del self._stops[self._current_name]
        self._current_name = None
        self._commit()
        self._refresh_name_list()
        if self.name_list.count():
            self.name_list.setCurrentRow(0)
        else:
            self._set_editor_enabled(False)
            self.stops_table.setRowCount(0)
            self.preview_label.clear()

    def _prompt_new_name(
        self, default: str = "", renaming: bool = False
    ) -> str | None:
        # ensure default is unique; a renamed colormap may keep its name
        candidate = default
        i = 1
        while candidate in self._stops and not renaming:
            i += 1
            candidate = f"{default}_{i}"
        while True:
            name, ok = QtWidgets.QInputDialog.getText(
                self,
                "Colormap name",
                "Enter a unique name for the colormap:",
                text=candidate,
            )
            if not ok:
                return None
            name = name.strip()
            error = self._validate_name(name, renaming)
            if error is None:
                return name
            QtWidgets.QMessageBox.warning(self, "Invalid name", error)
            candidate = name

    def _validate_name(self, name: str, renaming: bool = False) -> str | None:
        if not name:
            return "Name must not be empty."
        dlg = self.window.dataset_dialog
        if name in dlg.default_colors:
            return f"'{name}' collides with a built-in solid color."
        if name in dlg.builtin_cmap_stops:
            return f"'{name}' collides with a built-in colormap."
        # only a rename may keep the name of the current colormap; a
        # new one would overwrite it
        if name in self._stops and not (
            renaming and name == self._current_name
        ):
            return f"A custom colormap named '{name}' already exists."
        return None

    # ---------------- stop editor ----------------

    def _load_stops_into_table(self, stops: list[list[float]]) -> None:
        self._suppress_signals = True
        self.stops_table.setRowCount(len(stops))
        for r, stop in enumerate(stops):
            for c, value in enumerate(stop):
                item = QtWidgets.QTableWidgetItem(f"{value:.3f}")
                self.stops_table.setItem(r, c, item)
            self._refresh_color_swatches(r)
        self._suppress_signals = False
        self._update_preview()

    def _read_table(self) -> list[list[float]]:
        rows = self.stops_table.rowCount()
        stops: list[list[float]] = []
        for r in range(rows):
            stop: list[float] = []
            for c in range(4):
                item = self.stops_table.item(r, c)
                stop.append(float(item.text()) if item else 0.0)
            stops.append(stop)
        return stops

    def _refresh_color_swatches(self, row: int) -> None:
        rgb: list[float] = []
        for c in (1, 2, 3):
            item = self.stops_table.item(row, c)
            try:
                rgb.append(max(0.0, min(1.0, float(item.text()))))
            except (AttributeError, ValueError):
                rgb.append(0.0)
        color = QtGui.QColor.fromRgbF(*rgb, 1.0)
        text_color = (
            QtCore.Qt.GlobalColor.white
            if sum(rgb) / 3 < 0.5
            else QtCore.Qt.GlobalColor.black
        )
        for c in (1, 2, 3):
            item = self.stops_table.item(row, c)
            if item is None:
                continue
            item.setBackground(QtGui.QBrush(color))
            item.setForeground(QtGui.QBrush(QtGui.QColor(text_color)))

    def _on_cell_changed(self, row: int, col: int) -> None:
        if self._suppress_signals or self._current_name is None:
            return
        item = self.stops_table.item(row, col)
        try:
            value = float(item.text())
        except ValueError:
            value = 0.0
        value = max(0.0, min(1.0, value))
        self._suppress_signals = True
        item.setText(f"{value:.3f}")
        self._suppress_signals = False
        self._refresh_color_swatches(row)
        self._stops[self._current_name] = self._read_table()
        self._update_preview()
        self._commit()

    def _on_cell_double_clicked(self, row: int, col: int) -> None:
        if col not in (1, 2, 3):
            return
        item = self.stops_table.item(row, 1)
        r = float(item.text()) if item else 0.0
        item = self.stops_table.item(row, 2)
        g = float(item.text()) if item else 0.0
        item = self.stops_table.item(row, 3)
        b = float(item.text()) if item else 0.0
        initial = QtGui.QColor.fromRgbF(
            max(0.0, min(1.0, r)),
            max(0.0, min(1.0, g)),
            max(0.0, min(1.0, b)),
            1.0,
        )
        chosen = QtWidgets.QColorDialog.getColor(
            initial, self, "Pick stop color"
        )
        if not chosen.isValid():
            return
        self._suppress_signals = True
        self.stops_table.item(row, 1).setText(f"{chosen.redF():.3f}")
        self.stops_table.item(row, 2).setText(f"{chosen.greenF():.3f}")
        self.stops_table.item(row, 3).setText(f"{chosen.blueF():.3f}")
        self._suppress_signals = False
        self._refresh_color_swatches(row)
        if self._current_name is not None:
            self._stops[self._current_name] = self._read_table()
        self._update_preview()
        self._commit()

    def _on_add_stop(self) -> None:
        if self._current_name is None:
            return
        if self.stops_table.rowCount() >= self._MAX_STOPS:
            QtWidgets.QMessageBox.information(
                self,
                "Stop limit",
                f"At most {self._MAX_STOPS} stops are supported.",
            )
            return
        stops = self._read_table()
        # insert before the last stop at the midpoint
        last_pos = stops[-1][0]
        prev_pos = stops[-2][0] if len(stops) >= 2 else 0.0
        mid_pos = (last_pos + prev_pos) / 2
        new_stop = [mid_pos, 0.5, 0.5, 0.5]
        stops.insert(len(stops) - 1, new_stop)
        self._stops[self._current_name] = stops
        self._load_stops_into_table(stops)
        self._commit()

    def _on_remove_stop(self) -> None:
        if self._current_name is None:
            return
        if self.stops_table.rowCount() <= self._MIN_STOPS:
            QtWidgets.QMessageBox.information(
                self,
                "Stop limit",
                f"At least {self._MIN_STOPS} stops are required.",
            )
            return
        row = self.stops_table.currentRow()
        if row in (-1, 0, self.stops_table.rowCount() - 1):
            QtWidgets.QMessageBox.information(
                self,
                "Cannot remove",
                "The first and last stops are required.",
            )
            return
        stops = self._read_table()
        del stops[row]
        self._stops[self._current_name] = stops
        self._load_stops_into_table(stops)
        self._commit()

    def _update_preview(self) -> None:
        if self._current_name is None:
            self.preview_label.clear()
            return
        try:
            stops = self._stops[self._current_name]
            self._sanity_check_stops(stops)
            lut = render.stops_to_lut(stops)
        except (ValueError, IndexError):
            self.preview_label.clear()
            return
        width = max(40, self.preview_label.width())
        self.preview_label.setPixmap(
            _gradient_pixmap(lut, width=width, height=18)
        )

    def _sanity_check_stops(self, stops: list[list[float]]) -> None:
        """Light-touch validation used by the preview. Full validation
        is run again on save."""
        if len(stops) < self._MIN_STOPS:
            raise ValueError("not enough stops")
        positions = [s[0] for s in stops]
        if positions[0] != 0.0 or positions[-1] != 1.0:
            raise ValueError("positions must start at 0 and end at 1")
        for a, b in zip(positions, positions[1:]):
            if b <= a:
                raise ValueError("positions must be strictly increasing")


class PlotDialog(lib.Dialog):
    """Plot a 3D scatter of picked localizations. Allows the user to
    keep the selected picks or remove them."""

    def __init__(self, window: QtWidgets.QtWidget | None) -> None:
        super().__init__(window)
        # closed without a button (Escape, the close button): stop, as
        # with Cancel, instead of rejecting the pick
        self.result = 2
        self.window = window
        self.setWindowTitle("Structure")
        layout_grid = QtWidgets.QGridLayout(self)

        self.figure = plt.figure(constrained_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.label = QtWidgets.QLabel()

        layout_grid.addWidget(self.label, 0, 0, 1, 3)
        layout_grid.addWidget(self.canvas, 1, 0, 1, 3)

        # OK and Cancel buttons
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Yes
            | QtWidgets.QDialogButtonBox.StandardButton.No
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )
        layout_grid.addWidget(self.buttons)
        self.buttons.button(
            QtWidgets.QDialogButtonBox.StandardButton.Yes
        ).clicked.connect(self.on_accept)
        self.buttons.button(
            QtWidgets.QDialogButtonBox.StandardButton.No
        ).clicked.connect(self.on_reject)
        self.buttons.button(
            QtWidgets.QDialogButtonBox.StandardButton.Cancel
        ).clicked.connect(self.on_cancel)

    def on_accept(self) -> None:
        self.setResult(1)
        self.result = 1
        self.close()

    def on_reject(self) -> None:
        self.setResult(0)
        self.result = 0
        self.close()

    def on_cancel(self) -> None:
        self.setResult(2)
        self.result = 2
        self.close()

    @staticmethod
    def getParams(
        all_picked_locs: list[pd.DataFrame] | list[list[pd.DataFrame]],
        current: int,
        length: int,
        mode: int,
        color_sys: list,
    ) -> int:
        """Plot the 3D scatter of picked localizations of the given pick
        and return the clicked button index: 0 for rejection, 1 for
        acceptance and 2 for cancellation.

        ``mode == 0`` means that the locs in picks are combined.
        ``mode == 1`` means that locs from a given channel are
        plotted."""
        dialog = PlotDialog(None)
        fig = dialog.figure
        ax = fig.add_subplot(111, projection="3d")
        dialog.label.setText(
            "3D Scatterplot of pick {} of {}.".format(current + 1, length)
        )

        if mode == 1:
            locs = all_picked_locs[current]
            colors = locs["z"].copy()
            colors[colors > locs["z"].mean() + 3 * locs["z"].std()] = (
                locs["z"].mean() + 3 * locs["z"].std()
            )
            colors[colors < locs["z"].mean() - 3 * locs["z"].std()] = (
                locs["z"].mean() - 3 * locs["z"].std()
            )
            ax.scatter(
                locs["x"],
                locs["y"],
                locs["z"],
                c=colors,
                cmap=Z_SCATTER_CMAP,
                s=2,
            )
            ax.set_xlabel("X [nm]")
            ax.set_ylabel("Y [nm]")
            ax.set_zlabel("Z [nm]")
            ax.set_xlim(
                np.mean(locs["x"]) - 3 * np.std(locs["x"]),
                np.mean(locs["x"]) + 3 * np.std(locs["x"]),
            )
            ax.set_ylim(
                np.mean(locs["y"]) - 3 * np.std(locs["y"]),
                np.mean(locs["y"]) + 3 * np.std(locs["y"]),
            )
            ax.set_zlim(
                np.mean(locs["z"]) - 3 * np.std(locs["z"]),
                np.mean(locs["z"]) + 3 * np.std(locs["z"]),
            )
            plt.gca().patch.set_facecolor("black")
            ax.xaxis.pane.set_facecolor((0, 0, 0, 1.0))
            ax.yaxis.pane.set_facecolor((0, 0, 0, 1.0))
            ax.zaxis.pane.set_facecolor((0, 0, 0, 1.0))
        else:
            colors = color_sys
            for ll in range(len(all_picked_locs)):
                locs = all_picked_locs[ll][current]
                ax.scatter(
                    locs["x"], locs["y"], locs["z"], color=colors[ll], s=2
                )

            ax.set_xlim(
                np.mean(locs["x"]) - 3 * np.std(locs["x"]),
                np.mean(locs["x"]) + 3 * np.std(locs["x"]),
            )
            ax.set_ylim(
                np.mean(locs["y"]) - 3 * np.std(locs["y"]),
                np.mean(locs["y"]) + 3 * np.std(locs["y"]),
            )
            ax.set_zlim(
                np.mean(locs["z"]) - 3 * np.std(locs["z"]),
                np.mean(locs["z"]) + 3 * np.std(locs["z"]),
            )

            ax.set_xlabel("X [nm]")
            ax.set_ylabel("Y [nm]")
            ax.set_zlabel("Z [nm]")

            plt.gca().patch.set_facecolor("black")
            ax.xaxis.pane.set_facecolor((0, 0, 0, 1.0))
            ax.yaxis.pane.set_facecolor((0, 0, 0, 1.0))
            ax.zaxis.pane.set_facecolor((0, 0, 0, 1.0))

        dialog.exec()
        # pyplot keeps every figure it made until it is closed
        plt.close(dialog.figure)
        return dialog.result


class PlotDialogIso(lib.Dialog):
    """Plot 4 scatter plots: XY, XZ and YZ projections and a 3D plot.
    Allows the user to keep the given picks of remove them.
    Everything but the getParams method is identical to PlotDialog.
    """

    def __init__(self, window: QtWidgets.QWidget | None) -> None:
        super().__init__(window)
        # closed without a button (Escape, the close button): stop, as
        # with Cancel, instead of rejecting the pick
        self.result = 2
        self.window = window
        self.setWindowTitle("Structure")
        layout_grid = QtWidgets.QGridLayout(self)

        self.figure = plt.figure(constrained_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.label = QtWidgets.QLabel()

        layout_grid.addWidget(self.label, 0, 0, 1, 3)
        layout_grid.addWidget(self.canvas, 1, 0, 1, 3)

        # OK and Cancel buttons
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Yes
            | QtWidgets.QDialogButtonBox.StandardButton.No
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )
        layout_grid.addWidget(self.buttons)
        self.buttons.button(
            QtWidgets.QDialogButtonBox.StandardButton.Yes
        ).clicked.connect(self.on_accept)
        self.buttons.button(
            QtWidgets.QDialogButtonBox.StandardButton.No
        ).clicked.connect(self.on_reject)
        self.buttons.button(
            QtWidgets.QDialogButtonBox.StandardButton.Cancel
        ).clicked.connect(self.on_cancel)

    def on_accept(self) -> None:
        self.setResult(1)
        self.result = 1
        self.close()

    def on_reject(self) -> None:
        self.setResult(0)
        self.result = 0
        self.close()

    def on_cancel(self) -> None:
        self.setResult(2)
        self.result = 2
        self.close()

    @staticmethod
    def getParams(
        all_picked_locs: list[pd.DataFrame] | list[list[pd.DataFrame]],
        current: int,
        length: int,
        mode: int,
        color_sys: list,
    ) -> int:
        """Plot the 3D scatter and 3 projections of picked localizations
        of the given pick and return the clicked button index: 0 for
        rejection, 1 for acceptance and 2 for cancellation.

        ``mode == 0`` means that the locs in picks are combined.
        ``mode == 1`` means that locs from a given channel are
        plotted."""
        dialog = PlotDialogIso(None)
        fig = dialog.figure
        ax = fig.add_subplot(221, projection="3d")
        dialog.label.setText(
            "3D Scatterplot of pick {} of {}.".format(current + 1, length)
        )
        ax2 = fig.add_subplot(222)
        ax3 = fig.add_subplot(223)
        ax4 = fig.add_subplot(224)

        if mode == 1:
            locs = all_picked_locs[current]

            colors = locs["z"].copy()
            colors[colors > locs["z"].mean() + 3 * locs["z"].std()] = (
                locs["z"].mean() + 3 * locs["z"].std()
            )
            colors[colors < locs["z"].mean() - 3 * locs["z"].std()] = (
                locs["z"].mean() - 3 * locs["z"].std()
            )

            ax.scatter(
                locs["x"],
                locs["y"],
                locs["z"],
                c=colors,
                cmap=Z_SCATTER_CMAP,
                s=2,
            )
            ax.set_xlabel("X [nm]")
            ax.set_ylabel("Y [nm]")
            ax.set_zlabel("Z [nm]")
            ax.set_xlim(
                np.mean(locs["x"]) - 3 * np.std(locs["x"]),
                np.mean(locs["x"]) + 3 * np.std(locs["x"]),
            )
            ax.set_ylim(
                np.mean(locs["y"]) - 3 * np.std(locs["y"]),
                np.mean(locs["y"]) + 3 * np.std(locs["y"]),
            )
            ax.set_zlim(
                np.mean(locs["z"]) - 3 * np.std(locs["z"]),
                np.mean(locs["z"]) + 3 * np.std(locs["z"]),
            )
            ax.set_title("3D")
            # plt.gca().patch.set_facecolor('black')
            ax.xaxis.pane.set_facecolor((0, 0, 0, 1.0))
            ax.yaxis.pane.set_facecolor((0, 0, 0, 1.0))
            ax.zaxis.pane.set_facecolor((0, 0, 0, 1.0))

            # AXES 2
            ax2.scatter(
                locs["x"], locs["y"], c=colors, cmap=Z_SCATTER_CMAP, s=2
            )
            ax2.set_xlabel("X [nm]")
            ax2.set_ylabel("Y [nm]")
            ax2.set_xlim(
                locs["x"].mean() - 3 * locs["x"].std(),
                locs["x"].mean() + 3 * locs["x"].std(),
            )
            ax2.set_ylim(
                locs["y"].mean() - 3 * locs["y"].std(),
                locs["y"].mean() + 3 * locs["y"].std(),
            )
            ax2.set_title("XY")
            ax2.set_facecolor("black")

            # AXES 3
            ax3.scatter(
                locs["x"], locs["z"], c=colors, cmap=Z_SCATTER_CMAP, s=2
            )
            ax3.set_xlabel("X [nm]")
            ax3.set_ylabel("Z [nm]")
            ax3.set_xlim(
                locs["x"].mean() - 3 * locs["x"].std(),
                locs["x"].mean() + 3 * locs["x"].std(),
            )
            ax3.set_ylim(
                np.mean(locs["z"]) - 3 * np.std(locs["z"]),
                np.mean(locs["z"]) + 3 * np.std(locs["z"]),
            )
            ax3.set_title("XZ")
            ax3.set_facecolor("black")

            # AXES 4
            ax4.scatter(
                locs["y"], locs["z"], c=colors, cmap=Z_SCATTER_CMAP, s=2
            )
            ax4.set_xlabel("Y [nm]")
            ax4.set_ylabel("Z [nm]")
            ax4.set_xlim(
                np.mean(locs["y"]) - 3 * np.std(locs["y"]),
                np.mean(locs["y"]) + 3 * np.std(locs["y"]),
            )
            ax4.set_ylim(
                np.mean(locs["z"]) - 3 * np.std(locs["z"]),
                np.mean(locs["z"]) + 3 * np.std(locs["z"]),
            )
            ax4.set_title("YZ")
            ax4.set_facecolor("black")

        else:
            colors = color_sys
            for ll in range(len(all_picked_locs)):
                locs = all_picked_locs[ll][current]
                ax.scatter(
                    locs["x"], locs["y"], locs["z"], color=colors[ll], s=2
                )
                ax2.scatter(locs["x"], locs["y"], color=colors[ll], s=2)
                ax3.scatter(locs["x"], locs["z"], color=colors[ll], s=2)
                ax4.scatter(locs["y"], locs["z"], color=colors[ll], s=2)

            ax.set_xlim(
                locs["x"].mean() - 3 * locs["x"].std(),
                locs["x"].mean() + 3 * locs["x"].std(),
            )
            ax.set_ylim(
                locs["y"].mean() - 3 * locs["y"].std(),
                locs["y"].mean() + 3 * locs["y"].std(),
            )
            ax.set_zlim(
                locs["z"].mean() - 3 * locs["z"].std(),
                locs["z"].mean() + 3 * locs["z"].std(),
            )

            ax.set_xlabel("X [nm]")
            ax.set_ylabel("Y [nm]")
            ax.set_zlabel("Z [nm]")

            ax.xaxis.pane.set_facecolor((0, 0, 0, 1.0))
            ax.yaxis.pane.set_facecolor((0, 0, 0, 1.0))
            ax.zaxis.pane.set_facecolor((0, 0, 0, 1.0))

            # AXES 2
            ax2.set_xlabel("X [nm]")
            ax2.set_ylabel("Y [nm]")
            ax2.set_xlim(
                locs["x"].mean() - 3 * locs["x"].std(),
                locs["x"].mean() + 3 * locs["x"].std(),
            )
            ax2.set_ylim(
                locs["y"].mean() - 3 * locs["y"].std(),
                locs["y"].mean() + 3 * locs["y"].std(),
            )
            ax2.set_title("XY")
            ax2.set_facecolor("black")

            # AXES 3
            ax3.set_xlabel("X [nm]")
            ax3.set_ylabel("Z [nm]")
            ax3.set_xlim(
                locs["x"].mean() - 3 * locs["x"].std(),
                locs["x"].mean() + 3 * locs["x"].std(),
            )
            ax3.set_ylim(
                locs["z"].mean() - 3 * locs["z"].std(),
                locs["z"].mean() + 3 * locs["z"].std(),
            )
            ax3.set_title("XZ")
            ax3.set_facecolor("black")

            # AXES 4
            ax4.set_xlabel("Y [nm]")
            ax4.set_ylabel("Z [nm]")
            ax4.set_xlim(
                locs["y"].mean() - 3 * locs["y"].std(),
                locs["y"].mean() + 3 * locs["y"].std(),
            )
            ax4.set_ylim(
                locs["z"].mean() - 3 * locs["z"].std(),
                locs["z"].mean() + 3 * locs["z"].std(),
            )
            ax4.set_title("YZ")
            ax4.set_facecolor("black")

        dialog.exec()
        # pyplot keeps every figure it made until it is closed
        plt.close(dialog.figure)
        return dialog.result


class ClsDlg3D(lib.Dialog):
    """Cluster picked locs with k-means in 3D."""

    def __init__(self, window: QtWidgets.QWidget | None) -> None:
        super().__init__(window)
        # closed without a button (Escape, the close button): stop, as
        # with Cancel, instead of rejecting the pick
        self.result = 2
        self.window = window
        self.setWindowTitle("Structure")
        self.showMaximized()
        self.layout_grid = QtWidgets.QGridLayout(self)

        self.figure = plt.figure(constrained_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.label = QtWidgets.QLabel()

        self.layout_grid.addWidget(self.label, 0, 0, 1, 5)
        self.layout_grid.addWidget(self.canvas, 1, 0, 8, 5)

        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Yes
            | QtWidgets.QDialogButtonBox.StandardButton.No
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )
        self.layout_grid.addWidget(self.buttons, 10, 0, 1, 3)
        self.layout_grid.addWidget(
            QtWidgets.QLabel("No clusters:"), 10, 3, 1, 1
        )

        self.n_clusters_spin = QtWidgets.QSpinBox()

        self.layout_grid.addWidget(self.n_clusters_spin, 10, 4, 1, 1)

        self.buttons.button(
            QtWidgets.QDialogButtonBox.StandardButton.Yes
        ).clicked.connect(self.on_accept)
        self.buttons.button(
            QtWidgets.QDialogButtonBox.StandardButton.No
        ).clicked.connect(self.on_reject)
        self.buttons.button(
            QtWidgets.QDialogButtonBox.StandardButton.Cancel
        ).clicked.connect(self.on_cancel)

        self.start_clusters = 0
        self.n_clusters_spin.valueChanged.connect(self.on_cluster)
        self.n_lines = 12
        self.layout_grid.addWidget(QtWidgets.QLabel("Select"), 11, 4, 1, 1)
        self.layout_grid.addWidget(QtWidgets.QLabel("X-Center"), 11, 0, 1, 1)
        self.layout_grid.addWidget(QtWidgets.QLabel("Y-Center"), 11, 1, 1, 1)
        self.layout_grid.addWidget(QtWidgets.QLabel("Z-Center"), 11, 2, 1, 1)
        self.layout_grid.addWidget(QtWidgets.QLabel("Counts"), 11, 3, 1, 1)
        self.checks = []

    def add_clusters(
        self,
        element: tuple[int, int],
        x_mean: float,
        y_mean: float,
        z_mean: float,
    ) -> None:
        """Add a cluster to the dialog."""
        c = QtWidgets.QCheckBox(str(element[0] + 1))

        self.layout_grid.addWidget(c, self.n_lines, 4, 1, 1)
        self.layout_grid.addWidget(
            QtWidgets.QLabel(str(x_mean)), self.n_lines, 0, 1, 1
        )
        self.layout_grid.addWidget(
            QtWidgets.QLabel(str(y_mean)), self.n_lines, 1, 1, 1
        )
        self.layout_grid.addWidget(
            QtWidgets.QLabel(str(z_mean)), self.n_lines, 2, 1, 1
        )
        self.layout_grid.addWidget(
            QtWidgets.QLabel(str(element[1])), self.n_lines, 3, 1, 1
        )
        self.n_lines += 1
        self.checks.append(c)
        self.checks[-1].setChecked(True)

    def on_accept(self) -> None:
        self.setResult(1)
        self.result = 1
        self.close()

    def on_reject(self) -> None:
        self.setResult(0)
        self.result = 0
        self.close()

    def on_cancel(self) -> None:
        self.setResult(2)
        self.result = 2
        self.close()

    def on_cluster(self) -> None:
        if (
            self.n_clusters_spin.value() != self.start_clusters
        ):  # only execute once the cluster number is changed
            self.setResult(3)
            self.result = 3
            self.close()

    @staticmethod
    def getParams(
        all_picked_locs: list[pd.DataFrame],
        current: int,
        length: int,
        n_clusters: int,
    ) -> tuple[int, int, pd.DataFrame, list[pd.DataFrame]]:
        """Cluster the picked locs of the given pick with k-means in
        3D (x, y and z in nm)."""
        dialog = ClsDlg3D(None)

        dialog.start_clusters = n_clusters
        dialog.n_clusters_spin.setValue(n_clusters)

        fig = dialog.figure
        ax1 = fig.add_subplot(121, projection="3d")
        ax2 = fig.add_subplot(122, projection="3d")
        dialog.label.setText(
            "3D Scatterplot of Pick "
            + str(current + 1)
            + "  of: "
            + str(length)
            + "."
        )

        locs = all_picked_locs[current]

        est = KMeans(n_clusters=n_clusters, n_init="auto")
        est.fit(locs[["x", "y", "z"]])
        labels = est.labels_
        counts = list(Counter(labels).items())

        ax1.scatter(
            locs["x"], locs["y"], locs["z"], c=labels.astype(float), s=2
        )

        ax1.set_xlabel("X")
        ax1.set_ylabel("Y")
        ax1.set_zlabel("Z")

        counts = list(Counter(labels).items())
        cent = est.cluster_centers_

        ax2.scatter(cent[:, 0], cent[:, 1], cent[:, 2], s=2)
        for element in counts:
            x_mean = cent[element[0], 0]
            y_mean = cent[element[0], 1]
            z_mean = cent[element[0], 2]
            dialog.add_clusters(element, x_mean, y_mean, z_mean)
            ax2.text(x_mean, y_mean, z_mean, element[1], fontsize=12)

        ax1.set_xlabel("X [nm]")
        ax1.set_ylabel("Y [nm]")
        ax1.set_zlabel("Z [nm]")

        ax2.set_xlabel("X [nm]")
        ax2.set_ylabel("Y [nm]")
        ax2.set_zlabel("Z [nm]")

        ax1.xaxis.pane.set_facecolor((0, 0, 0, 1.0))
        ax1.yaxis.pane.set_facecolor((0, 0, 0, 1.0))
        ax1.zaxis.pane.set_facecolor((0, 0, 0, 1.0))
        plt.gca().patch.set_facecolor("black")

        dialog.exec()
        # pyplot keeps every figure it made until it is closed
        plt.close(dialog.figure)

        checks = [not _.isChecked() for _ in dialog.checks]
        checks = np.asarray(np.where(checks)) + 1
        checks = checks[0]

        labels += 1
        labels = [0 if x in checks else x for x in labels]
        labels = np.asarray(labels)

        l_locs = locs.copy()
        l_locs["cluster"] = labels
        l_locs_new_group = l_locs.copy()
        power = int(np.round(n_clusters / 10)) + 1
        l_locs_new_group["group"] = (
            l_locs_new_group["group"] * 10**power + l_locs_new_group["cluster"]
        )

        # Combine clustered locs
        clustered_locs = []
        for element in np.unique(labels):
            if element != 0:
                clustered_locs.append(
                    l_locs_new_group[l_locs["cluster"] == element]
                )

        return (
            dialog.result,
            dialog.n_clusters_spin.value(),
            l_locs,
            clustered_locs,
        )


class ClsDlg2D(lib.Dialog):
    """Same as ``ClsDlg3D`` but in 2D."""

    def __init__(self, window: QtWidgets.QWidget | None) -> None:
        super().__init__(window)
        # closed without a button (Escape, the close button): stop, as
        # with Cancel, instead of rejecting the pick
        self.result = 2
        self.window = window
        self.setWindowTitle("Structure")
        self.layout_grid = QtWidgets.QGridLayout(self)

        self.figure = plt.figure(constrained_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.label = QtWidgets.QLabel()

        self.layout_grid.addWidget(self.label, 0, 0, 1, 5)
        self.layout_grid.addWidget(self.canvas, 1, 0, 1, 5)

        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Yes
            | QtWidgets.QDialogButtonBox.StandardButton.No
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )
        self.layout_grid.addWidget(self.buttons, 2, 0, 1, 3)
        self.layout_grid.addWidget(
            QtWidgets.QLabel("No clusters:"),
            2,
            3,
            1,
            1,
        )

        self.n_clusters_spin = QtWidgets.QSpinBox()

        self.layout_grid.addWidget(self.n_clusters_spin, 2, 4, 1, 1)

        self.buttons.button(
            QtWidgets.QDialogButtonBox.StandardButton.Yes
        ).clicked.connect(self.on_accept)
        self.buttons.button(
            QtWidgets.QDialogButtonBox.StandardButton.No
        ).clicked.connect(self.on_reject)
        self.buttons.button(
            QtWidgets.QDialogButtonBox.StandardButton.Cancel
        ).clicked.connect(self.on_cancel)

        self.start_clusters = 0
        self.n_clusters_spin.valueChanged.connect(self.on_cluster)
        self.n_lines = 4
        self.layout_grid.addWidget(QtWidgets.QLabel("Select"), 3, 3, 1, 1)
        self.layout_grid.addWidget(QtWidgets.QLabel("X-Center"), 3, 0, 1, 1)
        self.layout_grid.addWidget(QtWidgets.QLabel("Y-Center"), 3, 1, 1, 1)
        self.layout_grid.addWidget(QtWidgets.QLabel("Counts"), 3, 2, 1, 1)
        self.checks = []

    def add_clusters(
        self,
        element: tuple[int, int],
        x_mean: float,
        y_mean: float,
    ) -> None:
        c = QtWidgets.QCheckBox(str(element[0] + 1))

        self.layout_grid.addWidget(c, self.n_lines, 3, 1, 1)
        self.layout_grid.addWidget(
            QtWidgets.QLabel(str(x_mean)), self.n_lines, 0, 1, 1
        )
        self.layout_grid.addWidget(
            QtWidgets.QLabel(str(y_mean)), self.n_lines, 1, 1, 1
        )
        self.layout_grid.addWidget(
            QtWidgets.QLabel(str(element[1])), self.n_lines, 2, 1, 1
        )
        self.n_lines += 1
        self.checks.append(c)
        self.checks[-1].setChecked(True)

    def on_accept(self) -> None:
        self.setResult(1)
        self.result = 1
        self.close()

    def on_reject(self) -> None:
        self.setResult(0)
        self.result = 0
        self.close()

    def on_cancel(self) -> None:
        self.setResult(2)
        self.result = 2
        self.close()

    def on_cluster(self) -> None:
        if (
            self.n_clusters_spin.value() != self.start_clusters
        ):  # only execute once the cluster number is changed
            self.setResult(3)
            self.result = 3
            self.close()

    @staticmethod
    def getParams(
        all_picked_locs: list[pd.DataFrame],
        current: int,
        length: int,
        n_clusters: int,
    ) -> tuple[int, int, pd.DataFrame, list[pd.DataFrame]]:
        """Get parameters for clustering and run it."""
        dialog = ClsDlg2D(None)

        dialog.start_clusters = n_clusters
        dialog.n_clusters_spin.setValue(n_clusters)

        fig = dialog.figure
        ax1 = fig.add_subplot(121)
        ax2 = fig.add_subplot(122)
        dialog.label.setText(
            "2D Scatterplot of Pick "
            + str(current + 1)
            + "  of: "
            + str(length)
            + "."
        )

        locs = all_picked_locs[current]

        est = KMeans(n_clusters=n_clusters, n_init="auto")
        est.fit(locs[["x", "y"]])
        labels = est.labels_
        counts = list(Counter(labels).items())

        ax1.scatter(locs["x"], locs["y"], c=labels.astype(float), s=2)
        ax1.set_xlabel("X")
        ax1.set_ylabel("Y")

        counts = list(Counter(labels).items())
        cent = est.cluster_centers_

        ax2.scatter(cent[:, 0], cent[:, 1], s=2)
        for element in counts:
            x_mean = cent[element[0], 0]
            y_mean = cent[element[0], 1]
            dialog.add_clusters(element, x_mean, y_mean)
            ax2.text(x_mean, y_mean, element[1], fontsize=12)

        ax1.set_xlabel("X [nm]")
        ax1.set_ylabel("Y [nm]")

        ax2.set_xlabel("X [nm]")
        ax2.set_ylabel("Y [nm]")

        dialog.exec()
        # pyplot keeps every figure it made until it is closed
        plt.close(dialog.figure)

        checks = [not _.isChecked() for _ in dialog.checks]
        checks = np.asarray(np.where(checks)) + 1
        checks = checks[0]

        labels += 1
        labels = [0 if x in checks else x for x in labels]
        labels = np.asarray(labels)

        l_locs = locs.copy()
        l_locs["cluster"] = labels
        l_locs_new_group = l_locs.copy()
        power = int(np.round(n_clusters / 10)) + 1
        l_locs_new_group["group"] = (
            l_locs_new_group["group"] * 10**power + l_locs_new_group["cluster"]
        )

        # Combine clustered locs
        clustered_locs = []
        for element in np.unique(labels):
            if element != 0:
                clustered_locs.append(
                    l_locs_new_group[l_locs["cluster"] == element]
                )

        return (
            dialog.result,
            dialog.n_clusters_spin.value(),
            l_locs,
            clustered_locs,
        )


class AIMDialog(lib.Dialog):
    """Choose parameters for AIM undrifting.

    ...

    Attributes
    ----------
    intersect_d : QDoubleSpinBox
        Contains the intersection distance in nm.
    max_drift : QDoubleSpinBox
        Contains the maximum drift within segmentation in nm.
    segmentation : QSpinBox
        Contains the length of temporal segments in units of frames.
    """

    DOCS_URL = docs_url("render/drift.html#render-aim")

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("AIM undrifting")
        vbox = QtWidgets.QVBoxLayout(self)
        grid = QtWidgets.QGridLayout()
        grid.addWidget(lib.HelpButton(self.DOCS_URL), 0, 0)
        seg_label = QtWidgets.QLabel("Segmentation:")
        seg_label.setToolTip("Length of temporal segments in frames.")
        grid.addWidget(
            seg_label, 0, 1, alignment=QtCore.Qt.AlignmentFlag.AlignRight
        )
        self.segmentation = QtWidgets.QSpinBox()
        self.segmentation.setRange(1, int(1e5))
        self.segmentation.setValue(100)
        grid.addWidget(self.segmentation, 0, 2)
        intersect_label = QtWidgets.QLabel("Intersection distance (nm):")
        intersect_label.setToolTip(
            "Distance between localizations in the consecutive segments "
            "to be considered as overlapping."
        )
        grid.addWidget(intersect_label, 1, 0, 1, 2)
        self.intersect_d = QtWidgets.QDoubleSpinBox()
        self.intersect_d.setRange(0.1, 1e6)
        self.intersect_d.setValue(20.0)
        self.intersect_d.setDecimals(1)
        self.intersect_d.setSingleStep(1)
        grid.addWidget(self.intersect_d, 1, 2)
        maxdrift_label = QtWidgets.QLabel("Max. drift in segment (nm):")
        maxdrift_label.setToolTip(
            "Maximum drift inspected between consecutive segments."
        )
        grid.addWidget(maxdrift_label, 2, 0, 1, 2)
        self.max_drift = QtWidgets.QDoubleSpinBox()
        self.max_drift.setRange(0.1, 1e6)
        self.max_drift.setValue(60.0)
        self.max_drift.setDecimals(1)
        self.max_drift.setSingleStep(1)
        grid.addWidget(self.max_drift, 2, 2)
        vbox.addLayout(grid)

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
        parent: QtWidgets.QMainWindow | None = None,
    ) -> tuple[dict, bool]:
        """Create the dialog and converts and return the requested
        values for AIM."""
        dialog = AIMDialog(parent)
        result = dialog.exec()
        # convert intersect_d and max_drift to pixels
        params = {
            "segmentation": dialog.segmentation.value(),
            "intersect_d": dialog.intersect_d.value(),
            "roi_r": dialog.max_drift.value(),
        }
        return params, result == QtWidgets.QDialog.DialogCode.Accepted


class DbscanDialog(lib.Dialog):
    """Choose parameters for DBSCAN. See scikit-learn for details.

    ...

    Attributes
    ----------
    density : QSpinBox
        Contains min_samples for DBSCAN (see scikit-learn).
    min_locs : QSpinBox
        Contains the minimum number of locs in a cluster.
    radius : QDoubleSpinBox
        Contains epsilon (nm) for DBSCAN (see scikit-learn).
    radius_z : QDoubleSpinBox
        Contains epsilon in the z direction (nm) for anisotropic 3D
        DBSCAN. Shown only if 3D data is present.
    save_areas : QCheckBox
        Whether to save cluster areas as .csv file.
    save_centers : QCheckBox
        Whether to save cluster centers.
    """

    def __init__(
        self,
        window: QtWidgets.QMainWindow,
        flag_3D: bool = False,
    ) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle(f"Enter parameters ({'3D' if flag_3D else '2D'})")
        vbox = QtWidgets.QVBoxLayout(self)
        grid = QtWidgets.QGridLayout()
        radius_label = QtWidgets.QLabel("Radius (nm):")
        radius_label.setToolTip(
            "DBSCAN epsilon; max. distance between two samples for one to be\n"
            "considered as in the same neighborhood."
        )
        grid.addWidget(radius_label, 0, 0)
        self.radius = QtWidgets.QDoubleSpinBox()
        self.radius.setRange(0.01, 1e6)
        self.radius.setValue(10)
        self.radius.setDecimals(2)
        self.radius.setSingleStep(0.1)
        grid.addWidget(self.radius, 0, 1)
        self.radius_z = QtWidgets.QDoubleSpinBox()
        self.radius_z.setRange(0.01, 1e6)
        self.radius_z.setValue(25)
        self.radius_z.setDecimals(2)
        self.radius_z.setSingleStep(0.1)
        if flag_3D:
            radius_z_label = QtWidgets.QLabel("Radius z (nm):")
            radius_z_label.setToolTip(
                "DBSCAN epsilon in the z direction. Scales z coordinates\n"
                "so the neighborhood is an ellipsoid with semi-axes\n"
                "(radius, radius, radius z).\n"
                "Anisotropic DBSCAN approach inspired by Lörzing, Schake,\n"
                "and Schlierf, Journal of Phys Chem B, 2024."
            )
            grid.addWidget(radius_z_label, 1, 0)
            grid.addWidget(self.radius_z, 1, 1)
        min_samples_label = QtWidgets.QLabel("Min. samples:")
        min_samples_label.setToolTip(
            "Minimum number of samples in a neighborhood for a point to be\n"
            "considered a core point."
        )
        grid.addWidget(min_samples_label, 2, 0)
        self.density = QtWidgets.QSpinBox()
        self.density.setRange(1, int(1e6))
        self.density.setValue(4)
        grid.addWidget(self.density, 2, 1)
        minlocs_label = QtWidgets.QLabel("Min. no. of locs:")
        minlocs_label.setToolTip(
            "Minimum number of localizations required to consider a\n"
            "cluster valid."
        )
        grid.addWidget(minlocs_label, 3, 0)
        self.min_locs = QtWidgets.QSpinBox()
        self.min_locs.setRange(0, int(1e6))
        self.min_locs.setValue(0)
        grid.addWidget(self.min_locs, 3, 1)
        vbox.addLayout(grid)
        hbox = QtWidgets.QHBoxLayout()
        vbox.addLayout(hbox)
        # save cluster centers
        self.save_centers = QtWidgets.QCheckBox("Save cluster centers")
        self.save_centers.setToolTip(
            "Save an extra .hdf5 file containing the cluster centers?"
        )
        self.save_centers.setChecked(False)
        grid.addWidget(self.save_centers, 4, 0, 1, 2)
        # save cluster areas
        self.save_areas = QtWidgets.QCheckBox("Save cluster areas (.csv)")
        self.save_areas.setToolTip(
            "Save an extra .csv file containing the cluster areas?"
        )
        self.save_areas.setChecked(False)
        grid.addWidget(self.save_areas, 5, 0, 1, 2)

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
        parent: QtWidgets.QMainWindow | None = None,
        flag_3D: bool = False,
    ) -> tuple[dict, bool]:
        """Create the dialog and return the requested values for
        DBSCAN."""
        dialog = DbscanDialog(parent, flag_3D=flag_3D)
        result = dialog.exec()
        return {
            "radius": dialog.radius.value(),
            "radius_z": dialog.radius_z.value(),
            "min_density": dialog.density.value(),
            "min_locs": dialog.min_locs.value(),
            "save_centers": dialog.save_centers.isChecked(),
            "save_areas": dialog.save_areas.isChecked(),
        }, result == QtWidgets.QDialog.DialogCode.Accepted


class ExportKwargsDialog(lib.Dialog):
    """Choose parameters for exporting an image.

    ...

    Attributes
    ----------
    blur_method : QtWidgets.QComboBox
        Blur method.
    disp_px_size : QtWidgets.QDoubleSpinBox
        Display pixel size in nm.
    min_blur_width : QtWidgets.QDoubleSpinBox
        Minimum blur width in nm.
    width, height : QtWidgets.QDoubleSpinBox
        Width and height of the exported field of view in nm.
    x, y : QtWidgets.QDoubleSpinBox
        X and Y coordinates of the top left corner of the exported field
        of view in nm.
    """

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Image parameters")
        layout = QtWidgets.QFormLayout(self)
        # helper variables
        viewport = window.view.viewport  # ((ymin, xmin), (ymax, xmax))
        disp_settings = window.display_settings_dlg

        self.x = QtWidgets.QDoubleSpinBox()
        self.x.setRange(-1e7, 1e7)
        self.x.setDecimals(2)
        self.x.setSingleStep(100)
        self.x.setValue(viewport[0][1])
        layout.addRow("X, top left corner (nm)", self.x)
        self.y = QtWidgets.QDoubleSpinBox()
        self.y.setRange(-1e7, 1e7)
        self.y.setDecimals(2)
        self.y.setSingleStep(100)
        self.y.setValue(viewport[0][0])
        layout.addRow("Y, top left corner (nm)", self.y)
        self.width = QtWidgets.QDoubleSpinBox()
        self.width.setRange(1, 1e7)
        self.width.setDecimals(2)
        self.width.setSingleStep(100)
        self.width.setValue(viewport[1][1] - viewport[0][1])
        layout.addRow("Width (nm)", self.width)
        self.height = QtWidgets.QDoubleSpinBox()
        self.height.setRange(1, 1e7)
        self.height.setDecimals(2)
        self.height.setSingleStep(100)
        self.height.setValue(viewport[1][0] - viewport[0][0])
        layout.addRow("Height (nm)", self.height)
        self.disp_px_size = QtWidgets.QDoubleSpinBox()
        self.disp_px_size.setRange(0.1, 1e6)
        self.disp_px_size.setSingleStep(1.0)
        self.disp_px_size.setDecimals(5)
        self.disp_px_size.setValue(disp_settings.disp_px_size.value())
        layout.addRow("Display pixel size (nm)", self.disp_px_size)
        self.min_blur_width = QtWidgets.QDoubleSpinBox()
        self.min_blur_width.setRange(0, 1e6)
        self.min_blur_width.setDecimals(1)
        self.min_blur_width.setSingleStep(0.1)
        self.min_blur_width.setValue(disp_settings.min_blur_width.value())
        layout.addRow("Minimum blur width (nm)", self.min_blur_width)
        self.blur_method = QtWidgets.QComboBox()
        self.blur_method.addItems(
            [
                "None",
                "One-pixel",
                "Global loc. prec.",
                "Individual loc. prec.",
                "Individual loc. prec., iso",
                "Adaptive hist. (quad-tree)",
                "Jittered triangulation",
            ]
        )
        current_button = disp_settings.blur_methods[
            disp_settings.blur_buttongroup.checkedButton()
        ]
        self.blur_method.setCurrentIndex(
            [
                "None",
                "smooth",
                "convolve",
                "gaussian",
                "gaussian_iso",
                "quadtree",
                "triangulation",
            ].index(current_button)
        )
        layout.addRow("Blur method", self.blur_method)

        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )
        layout.addRow(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    @staticmethod
    def getParams(
        parent: QtWidgets.QMainWindow | None = None,
    ) -> tuple[dict, bool]:
        """Create the dialog and return the requested values for
        exporting an image."""
        dialog = ExportKwargsDialog(parent)
        result = dialog.exec()
        # convert from X, Y, W, H to the viewport format
        xmin = dialog.x.value()
        xmax = dialog.x.value() + dialog.width.value()
        ymin = dialog.y.value()
        ymax = dialog.y.value() + dialog.height.value()
        viewport = ((ymin, xmin), (ymax, xmax))
        return (
            {
                "viewport": viewport,
                "disp_px_size": dialog.disp_px_size.value(),
                "min_blur_width": dialog.min_blur_width.value(),
                "blur_method": dialog.blur_method.currentText(),
            },
            result == QtWidgets.QDialog.DialogCode.Accepted,
        )


class HdbscanDialog(lib.Dialog):
    """Choose parameters for HDBSCAN. See scikit-learn for details.

    ...

    Attributes
    ----------
    cluster_eps : QDoubleSpinBox
        Contains cluster_selection_epsilon (nm).
    min_cluster : QSpinBox
        Contains the minimum number of locs in a cluster.
    min_samples : QSpinBox
        Contains the number of locs in a neighborhood for a loc to be
        considered a core point.
    save_areas : QCheckBox
        Whether to save cluster areas as .csv file.
    save_centers : QCheckBox
        Whether to save cluster centers.
    """

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Enter parameters")
        vbox = QtWidgets.QVBoxLayout(self)
        grid = QtWidgets.QGridLayout()
        min_cluster_label = QtWidgets.QLabel("Min. cluster size:")
        min_cluster_label.setToolTip(
            "Minimum number of localizations required to consider a\n"
            "cluster valid."
        )
        grid.addWidget(min_cluster_label, 0, 0)
        self.min_cluster = QtWidgets.QSpinBox()
        self.min_cluster.setRange(1, int(1e6))
        self.min_cluster.setValue(10)
        grid.addWidget(self.min_cluster, 0, 1)
        minsamples_label = QtWidgets.QLabel("Min. samples:")
        minsamples_label.setToolTip(
            "The number of samples in a neighborhood for a point to be\n"
            "considered a core point."
        )
        grid.addWidget(minsamples_label, 1, 0)
        self.min_samples = QtWidgets.QSpinBox()
        self.min_samples.setRange(1, int(1e6))
        self.min_samples.setValue(10)
        grid.addWidget(self.min_samples, 1, 1)
        dist_label = QtWidgets.QLabel("Intercluster max. distance (nm):")
        dist_label.setToolTip(
            "The distance between clusters to be considered as separate\n"
            "clusters."
        )
        grid.addWidget(dist_label, 2, 0)
        self.cluster_eps = QtWidgets.QDoubleSpinBox()
        self.cluster_eps.setRange(0, 1e6)
        self.cluster_eps.setValue(0.0)
        self.cluster_eps.setDecimals(1)
        self.cluster_eps.setSingleStep(0.1)
        grid.addWidget(self.cluster_eps, 2, 1)
        vbox.addLayout(grid)
        hbox = QtWidgets.QHBoxLayout()
        vbox.addLayout(hbox)
        # save cluster centers
        self.save_centers = QtWidgets.QCheckBox("Save cluster centers")
        self.save_centers.setToolTip(
            "Save an extra .hdf5 file containing the cluster centers?"
        )
        self.save_centers.setChecked(False)
        grid.addWidget(self.save_centers, 3, 0, 1, 2)
        # save cluster areas
        self.save_areas = QtWidgets.QCheckBox("Save cluster areas (.csv)")
        self.save_areas.setToolTip(
            "Save an extra .csv file containing the cluster areas?"
        )
        self.save_areas.setChecked(False)
        grid.addWidget(self.save_areas, 4, 0, 1, 2)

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
        parent: QtWidgets.QMainWindow | None = None,
    ) -> tuple[dict, bool]:
        """Create the dialog and return the requested values for
        HDBSCAN."""
        dialog = HdbscanDialog(parent)
        result = dialog.exec()
        return (
            {
                "min_cluster": dialog.min_cluster.value(),
                "min_samples": dialog.min_samples.value(),
                "cluster_eps": dialog.cluster_eps.value(),
                "save_centers": dialog.save_centers.isChecked(),
                "save_areas": dialog.save_areas.isChecked(),
            },
            result == QtWidgets.QDialog.DialogCode.Accepted,
        )


class LinkDialog(lib.Dialog):
    """Choose parameters for linking localizations, i.e., merging
    localizations likely to occur from a single binding event.

    ...

    Attributes
    ----------
    max_dark_time : QDoubleSpinBox
        Contains the maximum gap between localizations (frames) to be
        considered as belonging to the same group of linked locs. The
        suggested value is set by the caller, see ``getParams``.
    max_distance : QDoubleSpinBox
        Contains the maximum distance (nm) between locs to be
        considered as belonging to the same group of linked locs.
    """

    SELECT_CENTRAL_DOCS_URL = docs_url(
        "render/menu-postprocess.html#render-select-central-frames"
    )

    def __init__(
        self,
        window: QtWidgets.QMainWindow,
        max_dark_time: int = 3,
        help_url: str | None = None,
    ) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Enter parameters")
        vbox = QtWidgets.QVBoxLayout(self)
        grid = QtWidgets.QGridLayout()
        dist_label = QtWidgets.QLabel("Max. distance (nm):")
        dist_label.setToolTip(
            "Maximum distance between localizations to be considered\n"
            "as belonging to the same binding event."
        )
        grid.addWidget(dist_label, 0, 0)
        self.max_distance = QtWidgets.QDoubleSpinBox()
        self.max_distance.setRange(0, 1e6)
        self.max_distance.setValue(10)
        grid.addWidget(self.max_distance, 0, 1)
        dark_label = QtWidgets.QLabel("Max. transient dark frames:")
        dark_label.setToolTip(
            "Maximum number of frames between localizations to be\n"
            "considered as belonging to the same binding event."
        )
        grid.addWidget(dark_label, 1, 0)
        self.max_dark_time = QtWidgets.QSpinBox()
        self.max_dark_time.setRange(0, int(1e9))
        self.max_dark_time.setValue(max_dark_time)
        grid.addWidget(self.max_dark_time, 1, 1)
        vbox.addLayout(grid)
        hbox = QtWidgets.QHBoxLayout()
        vbox.addLayout(hbox)
        if help_url is not None:
            hbox.addWidget(lib.HelpButton(help_url))
        # OK and Cancel buttons
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )
        hbox.addWidget(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    @staticmethod
    def getParams(
        parent: QtWidgets.QMainWindow | None = None,
        max_dark_time: int = 3,
        help_url: str | None = None,
    ) -> tuple[dict, bool]:
        """Create the dialog and return the requested values for
        linking. ``max_dark_time`` sets the value suggested in the
        dialog; ``help_url`` adds a help button opening that page."""
        dialog = LinkDialog(
            parent, max_dark_time=max_dark_time, help_url=help_url
        )
        result = dialog.exec()
        return (
            dialog.max_distance.value(),
            dialog.max_dark_time.value(),
            result == QtWidgets.QDialog.DialogCode.Accepted,
        )


class AlignChannelsDialog(lib.Dialog):
    """Choose how ``View.align`` finds the shifts between the channels,
    see ``postprocess.align``.

    Attributes
    ----------
    method : QComboBox
        The method, by its name in ``METHODS``. Picked structures can be
        chosen only if there are picks.
    max_shift : QDoubleSpinBox
        Largest shift (nm) between two channels searched for by the
        displacements between localizations; shown only for that
        method.
    """

    #: Names of the methods of ``postprocess.align`` in the dialog
    METHODS = {
        "Cross-correlation of images (RCC)": "rcc",
        "Picked structures": "picked",
        "Displacements between localizations": "points",
    }
    #: Method and largest shift chosen last in this session (the picked
    #: structures are preselected whenever there are picks)
    last_method = "rcc"
    last_max_shift = 500.0

    def __init__(self, window: QtWidgets.QMainWindow, has_picks: bool) -> None:
        super().__init__(window)
        self.setWindowTitle("Align channels")
        vbox = QtWidgets.QVBoxLayout(self)
        grid = QtWidgets.QGridLayout()
        method_label = QtWidgets.QLabel("Method:")
        grid.addWidget(method_label, 0, 0)
        self.method = QtWidgets.QComboBox()
        tooltips = (
            "Cross-correlation of the rendered images of the channels\n"
            "(redundant cross-correlation, 2D).",
            "Centers of mass of the localizations of each channel in the\n"
            "picks, e.g., of gold particles or DNA origami (2D or 3D).",
            "Peak of the displacements between the localizations of each\n"
            "pair of channels, fitted with an uncertainty, which is saved\n"
            "in the metadata (2D). The channels must share structures.",
        )
        for k, (name, tooltip) in enumerate(zip(self.METHODS, tooltips)):
            self.method.addItem(name)
            self.method.setItemData(
                k, tooltip, QtCore.Qt.ItemDataRole.ToolTipRole
            )
        if not has_picks:  # picked structures need picks
            self.method.model().item(1).setEnabled(False)
        grid.addWidget(self.method, 0, 1)
        self.max_shift_label = QtWidgets.QLabel("Max. shift (nm):")
        self.max_shift_label.setToolTip(
            "Largest shift between two channels that is searched for.\n"
            "Larger values find larger shifts but are slower."
        )
        grid.addWidget(self.max_shift_label, 1, 0)
        self.max_shift = QtWidgets.QDoubleSpinBox()
        self.max_shift.setRange(1, 1e5)
        self.max_shift.setDecimals(0)
        self.max_shift.setSingleStep(100)
        self.max_shift.setValue(self.last_max_shift)
        grid.addWidget(self.max_shift, 1, 1)
        vbox.addLayout(grid)
        self.method.currentTextChanged.connect(self._show_method_widgets)
        default = "picked" if has_picks else self.last_method
        self.method.setCurrentIndex(list(self.METHODS.values()).index(default))
        self._show_method_widgets()
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )
        vbox.addWidget(buttons)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

    def _show_method_widgets(self) -> None:
        """Show the largest shift only for the displacements between
        localizations."""
        points = self.METHODS[self.method.currentText()] == "points"
        self.max_shift_label.setVisible(points)
        self.max_shift.setVisible(points)

    @staticmethod
    def getParams(
        parent: QtWidgets.QWidget, has_picks: bool
    ) -> tuple[str, float, bool]:
        """Create the dialog and return the method of
        ``postprocess.align``, the largest shift (nm) and whether it was
        accepted."""
        dialog = AlignChannelsDialog(parent, has_picks)
        accepted = dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted
        method = AlignChannelsDialog.METHODS[dialog.method.currentText()]
        max_shift = dialog.max_shift.value()
        if accepted:
            if method != "picked":
                AlignChannelsDialog.last_method = method
            AlignChannelsDialog.last_max_shift = max_shift
        return method, max_shift, accepted


class SMLMDialog(lib.Dialog):
    """Choose inputs for SMLM clusterer.

    ...

    Attributes
    ----------
    radius_xy : QDoubleSpinBox
        Contains clustering radius in x and y directions.
    radius_z : QDoubleSpinBox
        Contains clustering radius in z direction. Shown only if 3D data
        is present.
    min_locs : QSpinBox
        Contains minimum number of locs in cluster.
    save_areas : QCheckBox
        Controls whether cluster areas are saved.
    save_centers : QCheckBox
        Controls whether cluster centers are saved.
    frame_analysis : QCheckBox
        Controls whether basic frame analysis is performed.
    """

    DOCS_URL = docs_url("render/analysis.html#render-smlm-clusterer")

    def __init__(
        self,
        window: QtWidgets.QMainWindow,
        flag_3D: bool = False,
    ) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle(f"Enter parameters ({'3D' if flag_3D else '2D'})")
        vbox = QtWidgets.QVBoxLayout(self)
        grid = QtWidgets.QGridLayout()
        grid.addWidget(lib.HelpButton(self.DOCS_URL), 0, 0)
        # clustering radius
        if not flag_3D:
            local_radius = "Cluster radius (nm):"
        else:
            local_radius = "Cluster radius xy (nm):"
        local_radius_label = QtWidgets.QLabel(local_radius)
        local_radius_label.setToolTip(
            "Radius in which localizations are considered part of the\n"
            "same cluster."
        )
        grid.addWidget(local_radius_label, grid.rowCount() - 1, 1)
        self.radius_xy = QtWidgets.QDoubleSpinBox()
        self.radius_xy.setRange(0.01, 1e6)
        self.radius_xy.setDecimals(2)
        self.radius_xy.setSingleStep(0.1)
        self.radius_xy.setValue(10)
        grid.addWidget(self.radius_xy, grid.rowCount() - 1, 2)
        self.radius_z = QtWidgets.QDoubleSpinBox()
        self.radius_z.setRange(0.01, 1e6)
        self.radius_z.setDecimals(2)
        self.radius_z.setSingleStep(0.1)
        self.radius_z.setValue(25)
        if flag_3D:
            radius_z_label = QtWidgets.QLabel("Cluster radius z (nm):")
            radius_z_label.setToolTip(
                "Radius in z direction in which localizations are\n"
                "considered part of the same cluster."
            )
            grid.addWidget(
                radius_z_label,
                grid.rowCount(),
                0,
                1,
                2,
                alignment=QtCore.Qt.AlignmentFlag.AlignRight,
            )
            grid.addWidget(self.radius_z, grid.rowCount() - 1, 2)

        # min no. locs
        min_locs_label = QtWidgets.QLabel("Min. no. of locs:")
        min_locs_label.setToolTip(
            "Minimum number of localizations required to consider a\n"
            "cluster valid."
        )
        grid.addWidget(
            min_locs_label,
            grid.rowCount(),
            0,
            1,
            2,
            alignment=QtCore.Qt.AlignmentFlag.AlignRight,
        )
        self.min_locs = QtWidgets.QSpinBox()
        self.min_locs.setRange(1, int(1e6))
        self.min_locs.setValue(10)
        grid.addWidget(self.min_locs, grid.rowCount() - 1, 2)
        # perform basic frame analysis
        self.frame_analysis = QtWidgets.QCheckBox(
            "Perform basic frame analysis"
        )
        self.frame_analysis.setToolTip(
            "Run a simple test to discard sticking events?"
        )
        self.frame_analysis.setChecked(True)
        grid.addWidget(self.frame_analysis, grid.rowCount(), 0, 1, 3)
        # save cluster centers
        self.save_centers = QtWidgets.QCheckBox("Save cluster centers")
        self.save_centers.setToolTip(
            "Save an extra .hdf5 file containing the cluster centers?"
        )
        self.save_centers.setChecked(False)
        grid.addWidget(self.save_centers, grid.rowCount(), 0, 1, 3)
        # save cluster areas
        self.save_areas = QtWidgets.QCheckBox("Save cluster areas (.csv)")
        self.save_areas.setToolTip(
            "Save an extra .csv file containing the cluster areas?"
        )
        self.save_areas.setChecked(False)
        grid.addWidget(self.save_areas, grid.rowCount(), 0, 1, 3)

        vbox.addLayout(grid)
        hbox = QtWidgets.QHBoxLayout()
        vbox.addLayout(hbox)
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
        parent: QtWidgets.QMainWindow | None = None,
        flag_3D: bool = False,
    ) -> tuple[dict, bool]:
        """Create the dialog and return the requested values for
        SMLM clusterer."""
        dialog = SMLMDialog(parent, flag_3D=flag_3D)
        result = dialog.exec()
        return (
            {
                "radius_xy": dialog.radius_xy.value(),
                "radius_z": dialog.radius_z.value(),
                "min_locs": dialog.min_locs.value(),
                "frame_analysis": dialog.frame_analysis.isChecked(),
                "save_centers": dialog.save_centers.isChecked(),
                "save_areas": dialog.save_areas.isChecked(),
            },
            result == QtWidgets.QDialog.DialogCode.Accepted,
        )


def _build_render_index_in_task(
    locs: pd.DataFrame, info: list[dict], progress: lib.TaskProgress
):
    """Build the spatial index of ``locs`` inside a cancelable task.
    Returns None if it cannot be built (picking then indexes itself)."""
    lib.start_phase(progress, "Indexing localizations", 0)
    try:
        index = spatial_index.build_render_index(locs, info)
    except Exception:  # noqa: BLE001 - picking indexes itself
        index = None
    return index


def locs_are_spline(infos: list[dict]) -> bool:
    """Return True if the localizations described by ``infos`` were fit
    with a cubic-spline PSF (based on the localization metadata)."""
    fit_method = lib.get_from_metadata(infos, "Fit method")
    if fit_method is not None and "spline" in str(fit_method).lower():
        return True
    for key in ("Spline calibration model", "Spline Calibration Model"):
        if lib.get_from_metadata(infos, key) is not None:
            return True
    return False


def _camera_size(info: list[dict], axis: int) -> float:
    """Width (``axis`` 0) or height (1) of the camera image of a channel
    in camera pixels: the size ``lib.fit_canvas`` stored once the canvas
    differed from it, else ``Width`` or ``Height`` (e.g., of a split-FOV
    region, recorded after the movie's)."""
    size = lib.get_from_metadata(info, lib.CAMERA_SIZE_KEYS[axis])
    if size is None:
        size = lib.get_from_metadata(info, ("Width", "Height")[axis])
    return size


def z_calibration_path(infos: list[dict]) -> str | None:
    """Return the path of the 3D calibration that the localizations
    described by ``infos`` were fitted with: the ``Calibration path`` of
    their z fit (see ``zfit.zfit``) or the ``Z Calibration Path`` that the
    command line (and Picasso: Localize before 1.0) record. None if
    neither is known."""
    for entry in reversed(infos):
        if isinstance(entry, dict) and entry.get("Step") == "Fit 3D":
            path = entry.get("Calibration path")
            if path and path != "N/A":
                return path
    return lib.get_from_metadata(infos, "Z Calibration Path")


class G5MDialog(lib.Dialog):
    """Extract parameters for G5M: ``min_locs``, ``min_sigma``,
    ``max_sigma``. For 3D, calibration is requested. The user can also
    choose whether or not to use bootstrapping for finding
    uncertainties, use multiprocessing, postprocess or save clustered
    localizations."""

    DOCS_URL = docs_url("render/analysis.html#render-g5m")

    def __init__(self, window, channel):
        super().__init__(window)
        self.window = window
        self.nena = None
        self.channel = channel
        self.flag_3D = "z" in self.window.view.locs[0].columns
        self.setWindowTitle("Molecular mapping (G5M) parameters")

        vbox = QtWidgets.QVBoxLayout(self)
        grid = QtWidgets.QGridLayout()
        first_row = QtWidgets.QHBoxLayout()
        grid.addLayout(first_row, 0, 0, 1, 2)
        self.calibration = None
        self.spline_mode = False

        first_row.addWidget(lib.HelpButton(self.DOCS_URL))
        # min locs per molecule
        minlocs_label = QtWidgets.QLabel("Min. locs:")
        minlocs_label.setToolTip(
            "Minimum number of localizations per molecule to be"
            " considered valid."
        )
        first_row.addWidget(minlocs_label)
        self.min_locs = QtWidgets.QSpinBox()
        self.min_locs.setSingleStep(1)
        self.min_locs.setRange(2, 99999)
        self.min_locs.setValue(MIN_LOCS_G5M)
        first_row.addWidget(self.min_locs)

        # column used to group localizations into clusters; "group_input"
        # is offered when present (e.g. when "group" was overwritten)
        self.group_column = QtWidgets.QComboBox()
        self.group_column.setToolTip(
            "Column used to group localizations into clusters.\n"
            "Choose 'group_input' if the 'group' column was overwritten\n"
            "but the original cluster ids are kept in 'group_input'."
        )
        self.group_column.addItem("group")
        if all(
            "group_input" in locs.columns for locs in self.window.view.locs
        ):
            self.group_column.addItem("group_input")
        group_column_label = QtWidgets.QLabel("Group column:")
        grid.addWidget(group_column_label, grid.rowCount(), 0)
        grid.addWidget(self.group_column, grid.rowCount() - 1, 1)

        # loc precision handling - local values or absolute sigma bounds
        self.loc_prec_handling = QtWidgets.QComboBox()
        self.loc_prec_handling.setToolTip(
            "Choose whether to constrain Gaussian \u03c3 based on loc.\n"
            "precision values (local) or to use absolute \u03c3 bounds."
        )
        self.loc_prec_handling.addItems(
            ["Local loc. precision", "Custom \u03c3 bounds"]
        )
        self.loc_prec_handling.setCurrentIndex(0)
        self.loc_prec_handling.currentIndexChanged.connect(
            self.handle_loc_prec
        )
        grid.addWidget(self.loc_prec_handling, grid.rowCount(), 0, 1, 2)
        # two associated input boxes - min and max values
        self.min_sigma_label = QtWidgets.QLabel("Min. \u03c3 factor:")
        self.min_sigma_label.setToolTip(
            "Minimum \u03c3 factor relative to localization precision\n"
            "values (local) or absolute min. \u03c3."
        )
        grid.addWidget(self.min_sigma_label, grid.rowCount(), 0)
        self.min_sigma = QtWidgets.QDoubleSpinBox()
        self.min_sigma.setDecimals(2)
        self.min_sigma.setSingleStep(0.01)
        self.min_sigma.setValue(MIN_SIGMA_FACTOR_G5M)
        self.min_sigma.setRange(0.00, 100.00)
        grid.addWidget(self.min_sigma, grid.rowCount() - 1, 1)
        self.max_sigma_label = QtWidgets.QLabel("Max. \u03c3 factor:")
        self.max_sigma_label.setToolTip(
            "Maximum \u03c3 factor relative to localization precision\n"
            "values (local) or absolute max. \u03c3."
        )
        grid.addWidget(self.max_sigma_label, grid.rowCount(), 0)
        self.max_sigma = QtWidgets.QDoubleSpinBox()
        self.max_sigma.setDecimals(2)
        self.max_sigma.setSingleStep(0.01)
        self.max_sigma.setValue(MAX_SIGMA_FACTOR_G5M)
        self.max_sigma.setRange(0.0, 100.00)
        grid.addWidget(self.max_sigma, grid.rowCount() - 1, 1)

        # bootstrap for SEM?
        self.bootstrap_check = QtWidgets.QCheckBox("Bootstrap SEM")
        self.bootstrap_check.setToolTip(
            "Bootstrap to estimate the molecule's position uncertainty?\n"
            "Note it will take longer to run."
        )
        self.bootstrap_check.setChecked(False)
        grid.addWidget(self.bootstrap_check, grid.rowCount(), 0, 1, 2)

        # apply multiprocessing?
        self.multiprocessing_check = QtWidgets.QCheckBox("Use multiprocessing")
        self.multiprocessing_check.setToolTip(
            "Use multiprocessing to speed up the analysis?"
        )
        self.multiprocessing_check.setChecked(True)
        grid.addWidget(self.multiprocessing_check, grid.rowCount(), 0, 1, 2)

        # save clustered localizations?
        self.clustered_check = QtWidgets.QCheckBox(
            "Save clustered localizations"
        )
        self.clustered_check.setToolTip(
            "Save an extra .hdf5 file containing the clustered localizations?"
        )
        self.clustered_check.setChecked(False)
        grid.addWidget(self.clustered_check, grid.rowCount(), 0, 1, 2)

        # postprocess for sticky events?
        self.postprocess_check = QtWidgets.QCheckBox(
            "Filter invalid molecules\nand frame analysis"
        )
        self.postprocess_check.setToolTip(
            "Perform postprocessing to filter out sticking events\n"
            "and low-quality fits.\n"
            "The applied filters are:\n"
            "- std_frame: < 10% of the acquisition time\n"
            "- n_events > 3\n"
            "- p_val < 0.015"
        )
        # self.postprocess_check.setChecked(True)
        grid.addWidget(self.postprocess_check, grid.rowCount(), 0, 1, 2)

        # check for cluster areas/volumes?
        self.cluster_size_button = QtWidgets.QPushButton("Check cluster sizes")
        self.cluster_size_button.setToolTip(
            "Roughly estimate the number of molecules per DBSCAN cluster\n"
            "based on the area of the clusters. This is to avoid fitting\n"
            "G5M to clusters with many molecules (which could lower accuracy\n"
            "and slow down the analysis)."
        )
        self.cluster_size_button.clicked.connect(self.check_cluster_sizes)
        grid.addWidget(self.cluster_size_button, grid.rowCount(), 0, 1, 2)
        self.cluster_size_label = QtWidgets.QLabel("")
        grid.addWidget(self.cluster_size_label, grid.rowCount(), 0, 1, 2)

        vbox.addLayout(grid)
        # OK and Cancel buttons
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )
        if self.flag_3D:  # 3d data - astigmatism or spline
            # the mode is detected from the localization metadata, not
            # chosen by the user: astigmatism needs a 3D calibration,
            # spline recovers z (and lpz) directly and needs none
            self.spline_mode = self._locs_are_spline()
            z_mode_label = QtWidgets.QLabel("3D fit mode:")
            self.z_mode_label = QtWidgets.QLabel(
                "Spline PSF" if self.spline_mode else "Astigmatism (Gaussian)"
            )
            self.z_mode_label.setToolTip(
                "Fitting mode of the input 3D localizations, detected\n"
                "automatically from the localization metadata.\n"
                "'Astigmatism (Gaussian)' couples the x/y widths via the\n"
                "3D calibration; 'Spline PSF' uses a plain diagonal 3D\n"
                "model and reads z/lpz directly from the localizations."
            )
            grid.addWidget(z_mode_label, grid.rowCount(), 0)
            grid.addWidget(self.z_mode_label, grid.rowCount() - 1, 1)

            self.load_calib_button = QtWidgets.QPushButton(
                "Load 3D calibration"
            )
            self.load_calib_button.setToolTip(
                "Load the 3D calibration .yaml file used in Localize.\n"
                "If the file was found in the metadata, it will be"
                " loaded automatically."
            )
            self.load_calib_button.clicked.connect(self.load_calibration)
            grid.addWidget(self.load_calib_button, grid.rowCount(), 0, 1, 2)

            if self.spline_mode:  # no calibration required
                self.load_calib_button.setVisible(False)
            else:  # astigmatism - OK stays disabled until a calibration
                self.buttons.buttons()[0].setEnabled(False)
                self.automatic_load_calibration()

        vbox.addWidget(self.buttons)  # these must be added at the end
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    @staticmethod
    def getParams(
        parent: QtWidgets.QWidget | None = None,
        channel: int = 0,
    ) -> tuple[dict, bool]:
        """Get the parameters for G5M."""
        dialog = G5MDialog(parent, channel)
        result = dialog.exec()
        if result != QtWidgets.QDialog.DialogCode.Accepted:
            # canceled, possibly before any 3D calibration was loaded
            return None, False
        if dialog.loc_prec_handling.currentIndex() == 0:  # local sigma
            loc_prec_handle = "local"
        else:  # custom bounds (nm)
            loc_prec_handle = "abs"
        sigma_bounds = (dialog.min_sigma.value(), dialog.max_sigma.value())
        params = {
            "min_locs": dialog.min_locs.value(),
            "group_column": dialog.group_column.currentText(),
            "loc_prec_handle": loc_prec_handle,
            "sigma_bounds": sigma_bounds,
            "bootstrap_check": dialog.bootstrap_check.isChecked(),
            "multiprocessing_check": dialog.multiprocessing_check.isChecked(),
            "clustered_locs": dialog.clustered_check.isChecked(),
            "postprocess_check": dialog.postprocess_check.isChecked(),
        }
        if dialog.flag_3D:
            mode = "spline" if dialog.spline_mode else "astigmatism"
            params["mode"] = mode
            if mode == "astigmatism":
                params["calibration"] = dialog.calibration
                if "Magnification factor" not in dialog.calibration.keys():
                    mag_factor, ok = QtWidgets.QInputDialog.getDouble(
                        parent,
                        "Input Dialog",
                        "Enter magnification factor",
                        0.79,
                        0.1,
                        10,
                        2,
                    )
                    if not ok:
                        return None, False
                    params["calibration"]["Magnification factor"] = mag_factor
            else:  # spline - no calibration needed
                params["calibration"] = None
        return (
            params,
            result == QtWidgets.QDialog.DialogCode.Accepted,
        )

    def handle_loc_prec(self, idx: int) -> None:
        if idx == 0:  # local loc precision
            self.min_sigma_label.setText("Min. \u03c3 factor:")
            self.max_sigma_label.setText("Max. \u03c3 factor:")
            self.min_sigma.setValue(MIN_SIGMA_FACTOR_G5M)
            self.max_sigma.setValue(MAX_SIGMA_FACTOR_G5M)
        elif idx == 1:  # custom sigma bounds
            self.min_sigma_label.setText("Min. \u03c3 (nm):")
            self.max_sigma_label.setText("Max. \u03c3 (nm):")
            self.min_sigma.setValue(5.0)
            self.max_sigma.setValue(20.0)

    def _locs_are_spline(self) -> bool:
        """Return True if the loaded localizations were fit with a
        spline PSF (based on the localization metadata)."""
        ch = self.channel if self.channel != len(self.window.view.locs) else 0
        return locs_are_spline(self.window.view.infos[ch])

    def load_calibration(self) -> None:
        """Load the calibration file selected by the user."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open 3D calibration file", "", filter="*.yaml"
        )
        if not path:
            return
        try:
            self.load_calibration_(path)
        except lib.FILE_LOAD_ERRORS as error:
            lib.show_load_error(self, path, error)

    def load_calibration_(self, path: str) -> None:
        """Load calibration from the given path."""
        ch = self.channel if self.channel != len(self.window.view.locs) else 0
        # a calibration from before Picasso 1.0 (spot widths in camera
        # pixels) is converted with the camera pixel size
        calib = io.load_calibration(
            path,
            pixelsize=lib.get_from_metadata(
                self.window.view.infos[ch], "Pixelsize"
            ),
        )

        if "X Coefficients" not in calib.keys():
            message = (
                "Please load a 3D calibration .yaml file produced by"
                " Picasso: Localize."
            )
            QtWidgets.QMessageBox.information(self.window, "Warning", message)
            return

        self.calibration = calib
        self.buttons.buttons()[0].setEnabled(True)
        self.load_calib_button.setText("3D calibration loaded")

    def automatic_load_calibration(self) -> None:
        """Load the calibration file automatically when the dialog is
        opened."""
        ch = self.channel if self.channel != len(self.window.view.locs) else 0
        infos = self.window.view.infos[ch]
        calib_path = z_calibration_path(infos)
        if calib_path is not None:
            try:
                self.load_calibration_(calib_path)
                return
            except Exception:
                pass

    def check_cluster_sizes(self) -> None:
        """Check and display the fraction of clusters with their area/
        volume suggesting they contain more than 12 molecules."""
        if self.channel == len(self.window.view.locs):
            warning = "Please select a single channel to check cluster sizes."
            QtWidgets.QMessageBox.information(self.window, "Warning", warning)
            return

        # get the path to the cluster areas file
        path, ok = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open cluster areas/volumes file",
            "",
            filter="*.csv",
        )
        if not ok:
            return
        try:
            cluster_sizes = pd.read_csv(path)
            if "z" in self.window.view.locs[self.channel].columns:  # 3D
                column = "Volume (LP^3)"
                thresh = 12 * 4 / 3 * np.pi * 2.98**2 * (2.98 * 2.5)
            else:  # 2D
                column = "Area (LP^2)"
                thresh = 12 * np.pi * 2.98**2
            sizes = cluster_sizes[column]
        except Exception:
            warning = "Could not read the cluster areas/volumes file."
            QtWidgets.QMessageBox.information(self.window, "Warning", warning)
            return
        frac_large = np.round(100 * np.sum(sizes > thresh) / len(sizes), 1)
        self.cluster_size_label.setText(
            f"Fraction of large clusters: {frac_large}%"
        )


class TestClustererDialog(lib.Dialog):
    """Test clustering parameters on a region of interest, i.e., a
    single pick.

    The user needs to pick a single region of interest using the Pick
    tool. Use Alt + {W, A, S, D, -, =} to change field of view.

    ...

    Attributes
    ----------
    channel : int
        Channel index for localizations that are tested.
    clusterer_name : QComboBox
        Contains all clusterer types available in Picasso: Render.
    contrast_slider : RangeSlider
        Log-scale two-handle slider holding the minimum and maximum
        density of the rendered view. Seeded with the automatic contrast
        limits of the first rendering.
    display_all_locs : QCheckBox
        If ticked, unclustered locs are displayed in separate channel.
    pick : list
        Coordinates of the last pick (region of interest) that was
        displayed.
    pick_size : float
        Width (if rectangular) or diameter (if circular) of the pick.
    test_dbscan_params : QWidget
        Contains widgets with parameters for DBSCAN.
    test_hdbscan_params : QWidget
        Contains widgets with parameters for HDBSCAN.
    test_smlm_params : QWidget
        Contains widgets with parameters for SMLM clusterer.
    view : QLabel
        Widget for displaying rendered clustered localizations.
    window : QMainWindow
        Instance of the main Picasso: Render window.
    """

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__()
        self.setWindowTitle("Test Clustering")
        this_directory = os.path.dirname(os.path.realpath(__file__))
        icon_path = os.path.join(this_directory, "icons", "render.ico")
        icon = QtGui.QIcon(icon_path)
        self.setWindowIcon(icon)
        self.pick = None
        self.pick_size = None
        self.window = window
        self.view = TestClustererView(self)
        self.view.setToolTip(
            "Rendering of the clustered localizations based on the"
            " chosen parameters.\n"
            "Check boxes impact the colors of channels:\n"
            " - No check boxes: clusters are colored according to their\n"
            "   cluster ID, unclustered localizations are not shown.\n"
            " - Display unclustered localizations only: white clusters,\n"
            "   red unclustered localizations.\n"
            " - Display cluster centers only: white cluster centers,\n"
            "   red clustered localizations.\n"
            " - Display unclustered localizations and cluster centers:\n"
            "   blue cluster centers, yellow clustered localizations,\n"
            "   red unclustered localizations."
        )
        layout = QtWidgets.QGridLayout(self)
        self.setLayout(layout)

        # explanation
        message = (
            "Pick a region of interest and test different clustering\n"
            "algorithms and parameters.\n\n"
            "Use shortcuts Alt + {W, A, S, D, -, =} to change FOV.\n"
        )
        layout.addWidget(QtWidgets.QLabel(message), 0, 0)

        # parameters
        parameters_box = QtWidgets.QGroupBox("Parameters")
        layout.addWidget(parameters_box, 1, 0)
        parameters_grid = QtWidgets.QGridLayout(parameters_box)

        # parameters - channel
        self.channels = QtWidgets.QComboBox()
        self.channels.setToolTip("Select the channel to test clustering on.")
        self.channels.currentIndexChanged.connect(self._update_3d_visibility)
        parameters_grid.addWidget(self.channels, 0, 0, 1, 2)

        # parameters - choose clusterer
        self.clusterer_name = QtWidgets.QComboBox()
        self.clusterer_name.setToolTip(
            "Choose the clustering algorithm to test."
        )
        for name in ["DBSCAN", "HDBSCAN", "SMLM", "G5M"]:
            self.clusterer_name.addItem(name)
        parameters_grid.addWidget(self.clusterer_name, 1, 0)

        # parameters - clusterer parameters
        parameters_stack = QtWidgets.QStackedWidget()
        parameters_grid.addWidget(parameters_stack, 2, 0, 1, 2)
        self.clusterer_name.currentIndexChanged.connect(
            parameters_stack.setCurrentIndex
        )
        self.test_dbscan_params = TestDBSCANParams(self)
        parameters_stack.addWidget(self.test_dbscan_params)
        self.test_hdbscan_params = TestHDBSCANParams(self)
        parameters_stack.addWidget(self.test_hdbscan_params)
        self.test_smlm_params = TestSMLMParams(self)
        parameters_stack.addWidget(self.test_smlm_params)
        self.test_g5m_params = TestG5MParams(self)
        parameters_stack.addWidget(self.test_g5m_params)

        # parameters - display modes
        self.one_pixel_blur = QtWidgets.QCheckBox("One pixel blur")
        self.one_pixel_blur.setToolTip("Render with one pixel blur?")
        self.one_pixel_blur.setChecked(False)
        self.one_pixel_blur.stateChanged.connect(self.view.update_scene)
        parameters_grid.addWidget(self.one_pixel_blur, 3, 0, 1, 2)

        self.display_all_locs = QtWidgets.QCheckBox(
            "Display non-clustered localizations"
        )
        self.display_all_locs.setToolTip(
            "Display localizations that were not assigned to a cluster?"
        )
        self.display_all_locs.setChecked(False)
        self.display_all_locs.stateChanged.connect(self.view.update_scene)
        parameters_grid.addWidget(self.display_all_locs, 4, 0, 1, 2)

        self.display_centers = QtWidgets.QCheckBox("Display cluster centers")
        self.display_centers.setToolTip(
            "Display the centers of mass of clusters?"
        )
        self.display_centers.setChecked(False)
        self.display_centers.stateChanged.connect(self.view.update_scene)
        parameters_grid.addWidget(self.display_centers, 5, 0, 1, 2)

        # display settings - contrast
        contrast_layout = QtWidgets.QHBoxLayout()
        contrast_label = QtWidgets.QLabel("Contrast:")
        contrast_label.setToolTip("Adjust the brightness of the rendering.")
        contrast_layout.addWidget(contrast_label)
        # log-scale track, like in the Display Settings dialog: the
        # rendered densities are strongly skewed, so a linear one would
        # squeeze the useful range into a few pixels
        self.contrast_slider = lib.RangeSlider()
        self.contrast_slider.setToolTip(
            "Adjust the minimum and maximum rendered density."
        )
        self.contrast_slider.setLogScale(True)
        self.contrast_slider.setValueLabels("Min. density", "Max. density")
        self.contrast_slider.valuesChanged.connect(self.view._apply_contrast)
        contrast_layout.addWidget(self.contrast_slider)
        parameters_grid.addLayout(contrast_layout, 6, 0, 1, 2)

        # test
        test_button = QtWidgets.QPushButton("Test")
        test_button.setToolTip(
            "Apply the chosen parameters to the picked ROI."
        )
        test_button.clicked.connect(self.test_clusterer)
        test_button.setDefault(True)
        parameters_grid.addWidget(test_button, 7, 0, 1, 2)

        projections_layout = QtWidgets.QHBoxLayout()
        parameters_grid.addLayout(projections_layout, 8, 0, 1, 2)

        # display settings - xy, xz, yz projections
        xy_proj = QtWidgets.QPushButton("XY projection")
        xy_proj.setToolTip("View the XY projection of the data.")
        xy_proj.clicked.connect(self.on_xy_proj)
        projections_layout.addWidget(xy_proj)

        xz_proj = QtWidgets.QPushButton("XZ projection")
        xz_proj.setToolTip("View the XZ projection of the data.")
        xz_proj.clicked.connect(self.on_xz_proj)
        projections_layout.addWidget(xz_proj)

        yz_proj = QtWidgets.QPushButton("YZ projection")
        yz_proj.setToolTip("View the YZ projection of the data.")
        yz_proj.clicked.connect(self.on_yz_proj)
        projections_layout.addWidget(yz_proj)

        # display settings - return to full FOV
        full_fov = QtWidgets.QPushButton("Full FOV")
        full_fov.setToolTip("Reset to the full field of view.")
        full_fov.clicked.connect(self.get_full_fov)
        parameters_grid.addWidget(full_fov, 9, 0)

        # apply to all
        apply_to_all_button = QtWidgets.QPushButton("Cluster entire dataset")
        apply_to_all_button.setToolTip(
            "Apply the chosen parameters to all localizations."
        )
        apply_to_all_button.clicked.connect(self.apply_to_all)
        parameters_grid.addWidget(apply_to_all_button, 9, 1)

        # view
        view_box = QtWidgets.QGroupBox("View")
        layout.addWidget(view_box, 0, 1, 3, 1)
        view_grid = QtWidgets.QGridLayout(view_box)
        view_grid.addWidget(self.view)

        # shortcuts for navigating in View
        # arrows
        left_action = QtGui.QAction(self)
        left_action.setShortcut("Alt+A")
        left_action.triggered.connect(self.view.to_left)
        self.addAction(left_action)

        right_action = QtGui.QAction(self)
        right_action.setShortcut("Alt+D")
        right_action.triggered.connect(self.view.to_right)
        self.addAction(right_action)

        up_action = QtGui.QAction(self)
        up_action.setShortcut("Alt+W")
        up_action.triggered.connect(self.view.to_up)
        self.addAction(up_action)

        down_action = QtGui.QAction(self)
        down_action.setShortcut("Alt+S")
        down_action.triggered.connect(self.view.to_down)
        self.addAction(down_action)

        # zooming
        zoomin_action = QtGui.QAction(self)
        zoomin_action.setShortcut("Alt+=")
        zoomin_action.triggered.connect(self.view.zoom_in)
        self.addAction(zoomin_action)

        zoomout_action = QtGui.QAction(self)
        zoomout_action.setShortcut("Alt+-")
        zoomout_action.triggered.connect(self.view.zoom_out)
        self.addAction(zoomout_action)

    def _update_3d_visibility(self) -> None:
        """Show or hide Z-specific widgets based on whether the selected
        channel has a `z` column."""
        idx = self.channels.currentIndex()
        if idx < 0 or idx >= len(self.window.view.locs):
            is_3d = False
            is_spline = False
        else:
            is_3d = "z" in self.window.view.locs[idx].columns
            is_spline = locs_are_spline(self.window.view.infos[idx])
        self.test_dbscan_params.set_3d(is_3d)
        self.test_smlm_params.set_3d(is_3d)
        self.test_g5m_params.set_3d(is_3d, is_spline)

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        self._update_3d_visibility()
        super().showEvent(event)

    def on_xy_proj(self) -> None:
        self.view.ang = None
        self.view.update_scene()

    def on_xz_proj(self) -> None:
        if self.view.locs is not None and "z" in self.view.locs.columns:
            self.view.ang = [1.5708, 0, 0]  # 90 deg rotation
        else:
            self.view.ang = None
        self.view.update_scene()

    def on_yz_proj(self) -> None:
        if self.view.locs is not None and "z" in self.view.locs.columns:
            self.view.ang = [0, 1.5708, 0]  # 90 deg rotation
        else:
            self.view.ang = None
        self.view.update_scene()

    def cluster(self, locs: pd.DataFrame, params: dict) -> pd.DataFrame:
        """Cluster localizations using the chosen method.

        Parameters
        ----------
        locs : pd.DataFrame
            Contains all picked localizations from a given channel.
        params : dict
            Contains clustering parameters for a given clusterer.

        Returns
        -------
        locs : pd.DataFrame
            Clustered localizations. Cluster label is saved in 'group'
            field.
        centers : pd.DataFrame
            The cluster centers.
        """
        clusterer_name = self.clusterer_name.currentText()
        if clusterer_name == "DBSCAN":
            locs, _ = clusterer.dbscan(locs, **params)
        elif clusterer_name == "HDBSCAN":
            locs, _ = clusterer.hdbscan(locs, **params)
        elif clusterer_name == "SMLM":
            locs, _ = clusterer.cluster(locs, **params)
        elif clusterer_name == "G5M":
            locs, _ = clusterer.dbscan(locs, **params["DBSCAN"])
            info = self.window.view.infos[self.channels.currentIndex()]
            centers, _, locs = g5m.g5m(locs, info, **params["G5M"])

        if len(locs):
            self.view.group_color = render.get_group_color(locs)

        # calculate cluster centers
        if clusterer_name != "G5M":  # G5M found centers already
            centers, _ = clusterer.find_cluster_centers(locs)
        return locs, centers

    def get_cluster_params(self) -> dict:
        """Extract clustering parameters for a given clustering method
        into a dictionary."""
        params = {}
        clusterer_name = self.clusterer_name.currentText()
        if clusterer_name == "DBSCAN":
            params["radius"] = self.test_dbscan_params.radius.value()
            params["radius_z"] = self.test_dbscan_params.radius_z.value()
            params["min_samples"] = self.test_dbscan_params.min_samples.value()
            params["min_locs"] = self.test_dbscan_params.min_locs.value()
        elif clusterer_name == "HDBSCAN":
            params["min_cluster_size"] = (
                self.test_hdbscan_params.min_cluster_size.value()
            )
            params["min_samples"] = (
                self.test_hdbscan_params.min_samples.value()
            )
            params["cluster_eps"] = (
                self.test_hdbscan_params.cluster_eps.value()
            )
        elif clusterer_name == "SMLM":
            params["radius_xy"] = self.test_smlm_params.radius_xy.value()
            params["radius_z"] = self.test_smlm_params.radius_z.value()
            params["min_locs"] = self.test_smlm_params.min_locs.value()
            params["frame_analysis"] = self.test_smlm_params.fa.isChecked()
        elif clusterer_name == "G5M":
            params["DBSCAN"] = {}
            params["DBSCAN"]["radius"] = (
                self.test_g5m_params.dbscan_radius.value()
            )
            params["DBSCAN"]["min_samples"] = (
                self.test_g5m_params.dbscan_min_samples.value()
            )
            params["G5M"] = {}
            params["G5M"]["min_locs"] = self.test_g5m_params.min_locs.value()
            handle = self.test_g5m_params.loc_prec_handling.currentText()
            if handle == "Local loc. precision":
                params["G5M"]["loc_prec_handle"] = "local"
            else:
                params["G5M"]["loc_prec_handle"] = "abs"
            params["G5M"]["sigma_bounds"] = (
                self.test_g5m_params.min_sigma.value(),
                self.test_g5m_params.max_sigma.value(),
            )
            params["G5M"]["postprocess"] = (
                self.test_g5m_params.postprocess_check.isChecked()
            )
            if self.test_g5m_params.spline_mode:  # spline
                params["G5M"]["mode"] = "spline"
                params["G5M"]["calibration"] = None
            else:  # astigmatism
                params["G5M"]["mode"] = "astigmatism"
                params["G5M"]["calibration"] = self.test_g5m_params.calibration
            params["G5M"]["parallel"] = False

        return params

    def get_full_fov(self) -> None:
        """Update viewport in self.view."""
        if self.view.locs is not None:
            self.view.viewport = self.view.get_full_fov()
            self.view.update_scene()

    def test_clusterer(self) -> None:
        """Prepare clustering parameters, perform clustering and render
        localizations."""
        # make sure one pick is present
        if len(self.window.view._picks) != 1:
            # display qt warning
            message = "Choose only one pick region"
            QtWidgets.QMessageBox.information(self, "No pick", message)
            return
        # get clustering parameters
        params = self.get_cluster_params()
        # extract picked locs
        self.channel = self.channels.currentIndex()
        locs = self.window.view.picked_locs(self.channel)[0]
        # cluster picked locs
        self.view.locs, self.view.centers = self.cluster(locs, params)
        # update viewport if pick has changed
        if self.pick_changed():
            self.view.viewport = self.view.get_full_fov()
        # render clustered locs
        self.view.update_scene()

    def pick_changed(self) -> bool:
        """Check if region of interest has changed since the last
        rendering."""
        pick = self.window.view._picks[0]
        pick_size = self.window.view._pick_sizes[0]
        if pick != self.pick or pick_size != self.pick_size:
            self.pick = pick
            self.pick_size = pick_size
            return True
        else:
            return False

    def apply_to_all(self) -> None:
        """Uses the currently selected clusterer and parameters and
        applies it to the entire dataset."""
        channels = self.window.view.get_channel_all_seq()
        if channels is None:
            return

        if channels == len(self.channels):
            # get suffix to save files
            suffix, ok = QtWidgets.QInputDialog.getText(
                self,
                "Save clustered localizations",
                (
                    "Enter suffix for clustered localization files (e.g., "
                    "'DBSCAN_clustered'):"
                ),
            )
            if not ok or not suffix:
                return
            channels = list(range(channels))
            paths = [
                os.path.splitext(self.window.view.locs_paths[ch])[0]
                + f"_{suffix}.hdf5"
                for ch in channels
            ]
        else:
            channels = [channels]
            # get path to save
            path, ext = lib.get_save_filename_ext_dialog(
                self,
                "Save clustered localizations",
                os.path.splitext(self.window.view.locs_paths[channels[0]])[0]
                + "_clustered.hdf5",
                filter="*.hdf5",
                check_ext=[".yaml"],
            )
            if not path:
                return
            paths = [path]

        jobs = [
            self._apply_to_all_job(channel, path)
            for channel, path in zip(channels, paths)
        ]
        self.window.view.run_jobs(
            jobs,
            f"Applying {self.clusterer_name.currentText()}...",
            "Apply clusterer to all",
        )

    def _apply_to_all_job(self, channel: int, path: str) -> Callable:
        """Worker job applying the currently selected clusterer and
        parameters to the entire dataset for a given channel, see
        ``View.run_jobs``."""
        params = self.get_cluster_params()
        locs = self.window.view.locs[channel]
        info = self.window.view.infos[channel]
        save_centers = self.display_centers.isChecked()
        if self.clusterer_name.currentText() == "DBSCAN":
            return self.window.view._dbscan_job(
                channel=channel,
                path=path,
                radius=params["radius"],
                min_density=params["min_samples"],
                min_locs=params["min_locs"],
                radius_z=params["radius_z"],
                save_centers=save_centers,
            )
        elif self.clusterer_name.currentText() == "HDBSCAN":
            return self.window.view._hdbscan_job(
                channel=channel,
                path=path,
                min_cluster=params["min_cluster_size"],
                min_samples=params["min_samples"],
                cluster_eps=params["cluster_eps"],
                save_centers=save_centers,
            )
        elif self.clusterer_name.currentText() == "SMLM":
            return self.window.view._smlm_clusterer_job(
                channel=channel,
                path=path,
                radius_xy=params["radius_xy"],
                radius_z=params["radius_z"],
                min_locs=params["min_locs"],
                frame_analysis=params["frame_analysis"],
                save_centers=save_centers,
            )
        elif self.clusterer_name.currentText() == "G5M":
            params["G5M"]["parallel"] = True

            def job(progress: lib.TaskProgress) -> None:
                lib.start_phase(progress, "Applying DBSCAN...", 0)
                clustered, clustered_info = clusterer.dbscan(
                    locs, info, **params["DBSCAN"]
                )
                centers, new_info, clustered_locs = g5m.g5m(
                    clustered,
                    clustered_info,
                    **params["G5M"],
                    progress=progress,
                )
                progress.check_canceled()
                # save clustered locs and centers
                io.save_locs(path, clustered_locs, info=new_info)
                centers_path = os.path.splitext(path)[0] + "_centers.hdf5"
                io.save_locs(centers_path, centers, info=new_info)

            return job


class TestDBSCANParams(QtWidgets.QWidget):
    """Choose parameters for DBSCAN testing."""

    def __init__(self, dialog):
        super().__init__()
        self.dialog = dialog
        grid = QtWidgets.QGridLayout(self)
        radius_label = QtWidgets.QLabel("Radius xy (nm):")
        radius_label.setToolTip(
            "DBSCAN epsilon; max. distance between two samples for one to be\n"
            "considered as in the same neighborhood."
        )
        grid.addWidget(radius_label, 0, 0)
        self.radius = QtWidgets.QDoubleSpinBox()
        self.radius.setRange(0.01, 1e6)
        self.radius.setValue(10)
        self.radius.setDecimals(2)
        self.radius.setSingleStep(0.1)
        grid.addWidget(self.radius, 0, 1)

        self.radius_z_label = QtWidgets.QLabel("Radius z (nm):")
        self.radius_z_label.setToolTip(
            "DBSCAN epsilon in the z direction. Scales z coordinates so\n"
            "the neighborhood is an ellipsoid with semi-axes\n"
            "(radius xy, radius xy, radius z)."
        )
        grid.addWidget(self.radius_z_label, 1, 0)
        self.radius_z = QtWidgets.QDoubleSpinBox()
        self.radius_z.setRange(0.01, 1e6)
        self.radius_z.setValue(25)
        self.radius_z.setDecimals(2)
        self.radius_z.setSingleStep(0.1)
        grid.addWidget(self.radius_z, 1, 1)
        self.radius_z_label.setVisible(False)
        self.radius_z.setVisible(False)

        min_samples_label = QtWidgets.QLabel("Min. samples:")
        min_samples_label.setToolTip(
            "Minimum number of samples in a neighborhood for a point to be\n"
            "considered a core point."
        )
        grid.addWidget(min_samples_label, 2, 0)
        self.min_samples = QtWidgets.QSpinBox()
        self.min_samples.setValue(4)
        self.min_samples.setRange(1, int(1e6))
        self.min_samples.setSingleStep(1)
        grid.addWidget(self.min_samples, 2, 1)

        minlocs_label = QtWidgets.QLabel("Min. no. of locs:")
        minlocs_label.setToolTip(
            "Minimum number of localizations required to consider a\n"
            "cluster valid."
        )
        grid.addWidget(minlocs_label, 3, 0)
        self.min_locs = QtWidgets.QSpinBox()
        self.min_locs.setValue(0)
        self.min_locs.setRange(0, int(1e6))
        self.min_locs.setSingleStep(1)
        grid.addWidget(self.min_locs, 3, 1)
        grid.setRowStretch(4, 1)

    def set_3d(self, is_3d: bool) -> None:
        """Show or hide the Z radius widget."""
        self.radius_z_label.setVisible(is_3d)
        self.radius_z.setVisible(is_3d)


class TestHDBSCANParams(QtWidgets.QWidget):
    """Choose parameters for HDBSCAN testing."""

    def __init__(self, dialog):
        super().__init__()
        self.dialog = dialog
        grid = QtWidgets.QGridLayout(self)

        min_cluster_label = QtWidgets.QLabel("Min. cluster size:")
        min_cluster_label.setToolTip(
            "Minimum number of localizations required to consider a\n"
            "cluster valid."
        )
        grid.addWidget(min_cluster_label, 0, 0)
        self.min_cluster_size = QtWidgets.QSpinBox()
        self.min_cluster_size.setValue(10)
        self.min_cluster_size.setRange(1, int(1e6))
        self.min_cluster_size.setSingleStep(1)
        grid.addWidget(self.min_cluster_size, 0, 1)

        minsamples_label = QtWidgets.QLabel("Min. samples:")
        minsamples_label.setToolTip(
            "The number of samples in a neighborhood for a point to be\n"
            "considered a core point."
        )
        grid.addWidget(minsamples_label, 1, 0)
        self.min_samples = QtWidgets.QSpinBox()
        self.min_samples.setValue(10)
        self.min_samples.setRange(1, int(1e6))
        self.min_samples.setSingleStep(1)
        grid.addWidget(self.min_samples, 1, 1)

        dist_label = QtWidgets.QLabel("Intercluster max. distance (nm):")
        dist_label.setToolTip(
            "The distance between clusters to be considered as separate\n"
            "clusters."
        )
        grid.addWidget(dist_label, 2, 0)
        self.cluster_eps = QtWidgets.QDoubleSpinBox()
        self.cluster_eps.setRange(0, 1e6)
        self.cluster_eps.setValue(0.0)
        self.cluster_eps.setDecimals(1)
        self.cluster_eps.setSingleStep(0.1)
        grid.addWidget(self.cluster_eps, 2, 1)
        grid.setRowStretch(3, 1)


class TestSMLMParams(QtWidgets.QWidget):
    """Choose parameters for SMLM clusterer testing."""

    def __init__(self, dialog):
        super().__init__()
        self.dialog = dialog
        grid = QtWidgets.QGridLayout(self)
        radius_label = QtWidgets.QLabel("Radius xy (nm):")
        radius_label.setToolTip(
            "Radius in which localizations are considered part of the\n"
            "same cluster. Applied in xy plane."
        )
        grid.addWidget(radius_label, 0, 0)
        self.radius_xy = QtWidgets.QDoubleSpinBox()
        self.radius_xy.setValue(10)
        self.radius_xy.setRange(0.01, 1e6)
        self.radius_xy.setSingleStep(0.1)
        self.radius_xy.setDecimals(2)
        grid.addWidget(self.radius_xy, 0, 1)

        self.radius_z_label = QtWidgets.QLabel("Radius z (nm):")
        self.radius_z_label.setToolTip(
            "Radius in which localizations are considered part of the\n"
            "same cluster. Applied in z direction."
        )
        grid.addWidget(self.radius_z_label, 1, 0)
        self.radius_z = QtWidgets.QDoubleSpinBox()
        self.radius_z.setValue(25)
        self.radius_z.setRange(0.01, 1e6)
        self.radius_z.setSingleStep(0.1)
        self.radius_z.setDecimals(2)
        grid.addWidget(self.radius_z, 1, 1)
        self.radius_z_label.setVisible(False)
        self.radius_z.setVisible(False)

        min_locs_label = QtWidgets.QLabel("Min. no. of locs")
        min_locs_label.setToolTip(
            "Minimum number of localizations required to consider a\n"
            "cluster valid."
        )
        grid.addWidget(min_locs_label, 2, 0)
        self.min_locs = QtWidgets.QSpinBox()
        self.min_locs.setValue(10)
        self.min_locs.setRange(1, int(1e6))
        self.min_locs.setSingleStep(1)
        grid.addWidget(self.min_locs, 2, 1)

        self.fa = QtWidgets.QCheckBox("Frame analysis")
        self.fa.setToolTip("Run a simple test to discard sticking events?")
        self.fa.setChecked(True)
        grid.addWidget(self.fa, 3, 0, 1, 2)
        grid.setRowStretch(4, 1)

    def set_3d(self, is_3d: bool) -> None:
        """Show or hide the Z radius widget."""
        self.radius_z_label.setVisible(is_3d)
        self.radius_z.setVisible(is_3d)


class TestG5MParams(QtWidgets.QWidget):
    """Choose parameters for G5M testing."""

    def __init__(self, dialog):
        super().__init__()
        self.dialog = dialog
        self.calibration = None
        grid = QtWidgets.QGridLayout(self)
        dbscan_radius_label = QtWidgets.QLabel("DBSCAN radius (nm):")
        dbscan_radius_label.setToolTip(
            "DBSCAN epsilon; max. distance between two samples for one to be\n"
            "considered as in the same neighborhood."
        )
        grid.addWidget(dbscan_radius_label, grid.rowCount(), 0)
        self.dbscan_radius = QtWidgets.QDoubleSpinBox()
        self.dbscan_radius.setRange(0.01, 1e6)
        self.dbscan_radius.setValue(10)
        self.dbscan_radius.setDecimals(2)
        self.dbscan_radius.setSingleStep(0.1)
        grid.addWidget(self.dbscan_radius, grid.rowCount() - 1, 1)

        dbscan_minsamples_label = QtWidgets.QLabel("DBSCAN min. samples:")
        dbscan_minsamples_label.setToolTip(
            "Minimum number of samples in a neighborhood for a point to be\n"
            "considered a core point."
        )
        grid.addWidget(dbscan_minsamples_label, grid.rowCount(), 0)
        self.dbscan_min_samples = QtWidgets.QSpinBox()
        self.dbscan_min_samples.setValue(4)
        self.dbscan_min_samples.setRange(1, int(1e6))
        self.dbscan_min_samples.setSingleStep(1)
        grid.addWidget(self.dbscan_min_samples, grid.rowCount() - 1, 1)

        min_locs_label = QtWidgets.QLabel("Min. locs:")
        min_locs_label.setToolTip(
            "Minimum number of localizations required to consider a\n"
            "cluster valid."
        )
        grid.addWidget(min_locs_label, grid.rowCount(), 0)
        self.min_locs = QtWidgets.QSpinBox()
        self.min_locs.setValue(MIN_LOCS_G5M)
        self.min_locs.setRange(2, 99999)
        self.min_locs.setSingleStep(1)
        grid.addWidget(self.min_locs, grid.rowCount() - 1, 1)

        self.loc_prec_handling = QtWidgets.QComboBox()
        self.loc_prec_handling.setToolTip(
            "Choose whether to constrain Gaussian \u03c3 based on loc.\n"
            "precision values (local) or to use absolute \u03c3 bounds."
        )
        self.loc_prec_handling.addItems(
            ["Local loc. precision", "Custom \u03c3 bounds"]
        )
        self.loc_prec_handling.setCurrentIndex(0)
        grid.addWidget(self.loc_prec_handling, grid.rowCount(), 0, 1, 2)

        min_sigma_label = QtWidgets.QLabel("Min. \u03c3 factor:")
        min_sigma_label.setToolTip(
            "Minimum \u03c3 factor relative to localization precision\n"
            "values (local) or absolute min. \u03c3."
        )
        grid.addWidget(min_sigma_label, grid.rowCount(), 0)
        self.min_sigma = QtWidgets.QDoubleSpinBox()
        self.min_sigma.setDecimals(2)
        self.min_sigma.setSingleStep(0.01)
        self.min_sigma.setValue(MIN_SIGMA_FACTOR_G5M)
        self.min_sigma.setRange(0.00, 100.00)
        grid.addWidget(self.min_sigma, grid.rowCount() - 1, 1)

        max_sigma_label = QtWidgets.QLabel("Max. \u03c3 factor:")
        max_sigma_label.setToolTip(
            "Maximum \u03c3 factor relative to localization precision\n"
            "values (local) or absolute max. \u03c3."
        )
        grid.addWidget(max_sigma_label, grid.rowCount(), 0)
        self.max_sigma = QtWidgets.QDoubleSpinBox()
        self.max_sigma.setDecimals(2)
        self.max_sigma.setSingleStep(0.01)
        self.max_sigma.setValue(MAX_SIGMA_FACTOR_G5M)
        self.max_sigma.setRange(0.00, 100.00)
        grid.addWidget(self.max_sigma, grid.rowCount() - 1, 1)

        self.postprocess_check = QtWidgets.QCheckBox(
            "Filter invalid molecules\nand frame analysis"
        )
        self.postprocess_check.setToolTip(
            "Perform postprocessing to filter out sticking events\n"
            "and low-quality fits.\n"
            "The applied filters are:\n"
            "- std_frame: < 10% of the acquisition time\n"
            "- n_events > 3\n"
            "- p_val < 0.015"
        )

        # 3D fit mode (only consulted for 3D data), detected from the
        # localization metadata rather than chosen by the user:
        # astigmatism needs a calibration, spline recovers z/lpz directly
        self.spline_mode = False
        self.z_mode_title = QtWidgets.QLabel("3D fit mode:")
        self.z_mode_label = QtWidgets.QLabel("Astigmatism (Gaussian)")
        self.z_mode_label.setToolTip(
            "Fitting mode of the input 3D localizations, detected\n"
            "automatically from the localization metadata.\n"
            "'Astigmatism (Gaussian)' couples the x/y widths via the 3D\n"
            "calibration; 'Spline PSF' uses a plain diagonal 3D model and\n"
            "reads z/lpz directly from the localizations (no calibration)."
        )
        grid.addWidget(self.z_mode_title, grid.rowCount(), 0)
        grid.addWidget(self.z_mode_label, grid.rowCount() - 1, 1)

        self.load_calib_button = QtWidgets.QPushButton("Load 3D calibration")
        self.load_calib_button.clicked.connect(self.load_calibration)
        grid.addWidget(self.load_calib_button, grid.rowCount(), 0, 1, 2)
        self.set_3d(False)

    def set_3d(self, is_3d: bool, is_spline: bool = False) -> None:
        """Show the detected 3D fit mode and only offer the calibration
        button when it is actually needed (3D astigmatism data)."""
        self.spline_mode = is_3d and is_spline
        self.z_mode_label.setText(
            "Spline PSF" if self.spline_mode else "Astigmatism (Gaussian)"
        )
        self.z_mode_title.setVisible(is_3d)
        self.z_mode_label.setVisible(is_3d)
        self.load_calib_button.setVisible(is_3d and not self.spline_mode)

    def load_calibration(self) -> None:
        """Load the 3D calibration .yaml file."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open 3D calibration file", "", filter="*.yaml"
        )
        if not path:
            return
        try:
            calib = io.load_calibration(path)
        except lib.FILE_LOAD_ERRORS as error:
            lib.show_load_error(self, path, error)
            return
        self.calibration = calib


class TestClustererView(QtWidgets.QLabel):
    """Render and display clustered localizations in the cluster
    testing window.

    Some functions are borrowed from View.

    ...

    Attributes
    ----------
    dialog : QDialog
        Instance of the Test Clusterer dialog.
    locs : pd.DataFrame
        Clustered localizations.
    _size : int
        Specifies size of this widget (display pixels).
    view : QLabel
        Instance of View class. Used for calling functions.
    viewport : tuple
        Contains two elements specifying min and max values of x and y
        to be displayed ``((y_min, x_min), (y_max, x_max))``.
    """

    def __init__(self, dialog: lib.Dialog) -> None:
        super().__init__()
        self.dialog = dialog
        self.view = dialog.window.view
        self.viewport = None
        self.locs = None
        self.ang = None
        # cache of the last rendered raw (grayscale) image and its
        # auto-contrast limits, so the contrast slider can rescale
        # without re-rendering the localizations
        self._raw_image = None
        self._auto_contrast = None
        # whether the contrast slider has been given its initial values;
        # afterwards the user's limits are kept across re-renderings
        self._contrast_seeded = False
        self._render_locs = None
        self._render_info = None
        self._render_colors = None
        self._size = 500
        self.setMinimumSize(self._size, self._size)
        self.setMaximumSize(self._size, self._size)

    def to_down(self) -> None:
        """Shift viewport downwards."""
        if self.viewport is not None:
            h = render.viewport_height(self.viewport)
            dy = 0.3 * h
            self.shift_viewport(0, dy)

    def to_left(self) -> None:
        """Shift viewport to the left."""
        if self.viewport is not None:
            w = render.viewport_width(self.viewport)
            dx = -0.3 * w
            self.shift_viewport(dx, 0)

    def to_right(self) -> None:
        """Shift viewport to the right."""
        if self.viewport is not None:
            w = render.viewport_width(self.viewport)
            dx = 0.3 * w
            self.shift_viewport(dx, 0)

    def to_up(self) -> None:
        """Shift viewport upwards."""
        if self.viewport is not None:
            h = render.viewport_height(self.viewport)
            dy = -0.3 * h
            self.shift_viewport(0, dy)

    def zoom_in(self) -> None:
        if self.viewport is not None:
            self.zoom(1 / ZOOM)

    def zoom_out(self) -> None:
        if self.viewport is not None:
            self.zoom(ZOOM)

    def zoom(self, factor: float) -> None:
        """Change size of viewport."""
        self.viewport = render.zoom_viewport(self.viewport, factor)
        self.update_scene()

    def shift_viewport(self, dx: float, dy: float) -> None:
        """Move viewport by a specified amount."""
        self.viewport = render.shift_viewport(self.viewport, dx, dy)
        self.update_scene()

    def update_scene(self) -> None:
        """Render localizations."""
        if self.locs is None:  # nothing tested yet
            return
        if not len(self.locs):
            self._raw_image = None
            self.setText("No clusters found with the current settings.")
            return

        if self.viewport is None:
            self.viewport = self.get_full_fov()

        # split locs according to their group colors
        locs = self.split_locs()

        # render
        blur_method = (
            "smooth" if self.dialog.one_pixel_blur.isChecked() else "convolve"
        )
        disp_px_size = 1 / self.get_optimal_oversampling()
        colors = lib.get_colors(len(locs))
        info = [self.view.infos[self.dialog.channels.currentIndex()]] * len(
            locs
        )
        # render the raw (grayscale) image once and cache it together
        # with its auto-contrast limits; the contrast slider then
        # rescales the cached image without re-rendering the locs
        _, _, self._auto_contrast, self._raw_image = render.render_scene(
            locs=locs,
            info=info,
            disp_px_size=disp_px_size,
            viewport=self.viewport,
            blur_method=blur_method,
            ang=self.ang,
            colors=colors,
            return_contrast_limits=True,
            return_raw_image=True,
        )
        self._render_locs = locs
        self._render_info = info
        self._render_colors = colors
        self._sync_contrast_slider()
        self._apply_contrast()

    def _sync_contrast_slider(self) -> None:
        """Fit the contrast slider's track to the image just rendered,
        seeding its handles with the auto-contrast limits the first time.

        Later renderings keep whatever limits the user has dragged, so
        that two clustering settings can be compared at one contrast.
        """
        slider = self.dialog.contrast_slider
        vmin, vmax = self._auto_contrast
        upper = float(self._raw_image.max()) if self._raw_image.size else 0.0
        # never cut off the auto-contrast limits, nor the handles the
        # user has set (before seeding they are still the widget's
        # defaults and say nothing about the data)
        low, high = slider.values()
        upper = max(upper, vmax, high if self._contrast_seeded else 0.0, 1e-6)
        slider.blockSignals(True)
        try:
            # the handles must not be able to collapse onto each other,
            # or the rendering would divide by a zero contrast range
            slider.setMinimumGap(upper / 1e4)
            slider.setRange(0.0, upper)
            if self._contrast_seeded:
                slider.setValues(low, high)
            else:
                slider.setValues(vmin, vmax)
                self._contrast_seeded = True
        finally:
            slider.blockSignals(False)
        slider.update()

    def _apply_contrast(self, *args) -> None:
        """Rescale the cached raw image with the contrast slider's limits
        and display it. Cheap compared to ``update_scene`` as it reuses
        the cached raw image instead of re-rendering localizations."""
        if self._raw_image is None:
            return
        contrast = self.dialog.contrast_slider.values()
        qimage = render.render_scene(
            locs=self._render_locs,
            info=self._render_info,
            colors=self._render_colors,
            contrast=contrast,
            raw_image_cache=self._raw_image,
        )[0]
        qimage = qimage.scaled(
            self._size,
            self._size,
            QtCore.Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        )
        self.setPixmap(QtGui.QPixmap.fromImage(qimage))

    def split_locs(self) -> list[pd.DataFrame]:
        """Split self.locs into a list that specifies either separate
        channels (all localizations, clusters and cluster centers) or
        it separates clustered localizations by color (based on the
        'group' field)."""
        if (
            self.dialog.display_all_locs.isChecked()
            and not self.dialog.display_centers.isChecked()
        ):  # two channels, all locs and clustered locs
            channel = self.dialog.channel
            all_locs = self.dialog.window.view.picked_locs(channel)[0]
            locs = [
                all_locs,
                self.locs,
            ]
        elif (
            not self.dialog.display_all_locs.isChecked()
            and self.dialog.display_centers.isChecked()
        ):  # two channels, clustered locs and cluster centers
            locs = [
                self.locs,
                self.centers,
            ]
        elif (
            self.dialog.display_all_locs.isChecked()
            and self.dialog.display_centers.isChecked()
        ):  # three channels, all locs, clustered locs and cluster centers
            channel = self.dialog.channel
            all_locs = self.dialog.window.view.picked_locs(channel)[0]
            locs = [
                all_locs,
                self.locs,
                self.centers,
            ]
        else:
            # multiple channels, each for one group color
            locs = [
                self.locs[self.group_color == _] for _ in range(N_GROUP_COLORS)
            ]
        return locs

    def get_optimal_oversampling(self) -> float:
        """Screen pixels per nm at which the viewport fills the view."""
        height, width = render.viewport_size(self.viewport)
        return (self._size / min(height, width)) / 1.05

    def get_full_fov(self) -> list[tuple[float, float]] | None:
        """Get viewport that contains all localizations as defined
        by the pick, with a margin of 5% of their extent."""
        if not len(self.locs):
            return
        # all picked locs
        locs = self.view.picked_locs(self.dialog.channel)[0]
        x_min, x_max = locs["x"].min(), locs["x"].max()
        y_min, y_max = locs["y"].min(), locs["y"].max()
        margin = TEST_CLUSTERER_MARGIN * max(x_max - x_min, y_max - y_min)
        return (
            [y_min - margin, x_min - margin],
            [y_max + margin, x_max + margin],
        )


class DriftPlotWindow(lib.GenericPlotWindow):
    """Display 2D/3D drift."""

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__("Drift Plot", "render")
        self.parent = parent

    def plot(self, drift: pd.DataFrame) -> None:
        """Plot drift in 2D or 3D depending on the columns of the input
        DataFrame."""

        def draw() -> None:
            with self.plot_context():
                postprocess.plot_drift(drift, self.figure)

        draw()
        self.redraw = draw
        self.canvas.draw()


class ChangeFOV(lib.Dialog):
    """Manually change field of view.

    ...

    Attributes
    ----------
    h_box : QDoubleSpinBox
        Contains the height of the viewport (nm).
    w_box : QDoubleSpinBox
        Contains the width of the viewport (nm).
    x_box : QDoubleSpinBox
        Contains the minimum x coordinate (nm) to be displayed.
    y_box : QDoubleSpinBox
        Contains the minimum y coordinate (nm) to be displayed.
    """

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Change FOV")
        self.setModal(False)
        self.layout = QtWidgets.QGridLayout()
        self.setLayout(self.layout)
        xlabel = QtWidgets.QLabel("X (nm):")
        xlabel.setToolTip("X coordinate of the top-left corner (nm).")
        self.layout.addWidget(xlabel, 0, 0)
        self.x_box = QtWidgets.QDoubleSpinBox()
        self.x_box.setKeyboardTracking(False)
        self.x_box.setRange(-1e8, 1e8)
        self.x_box.setSingleStep(100)
        self.layout.addWidget(self.x_box, 0, 1)
        ylabel = QtWidgets.QLabel("Y (nm):")
        ylabel.setToolTip("Y coordinate of the top-left corner (nm).")
        self.layout.addWidget(ylabel, 1, 0)
        self.y_box = QtWidgets.QDoubleSpinBox()
        self.y_box.setKeyboardTracking(False)
        self.y_box.setRange(-1e8, 1e8)
        self.y_box.setSingleStep(100)
        self.layout.addWidget(self.y_box, 1, 1)
        w_label = QtWidgets.QLabel("Width (nm):")
        w_label.setToolTip("Width of the FOV (nm).")
        self.layout.addWidget(w_label, 2, 0)
        self.w_box = QtWidgets.QDoubleSpinBox()
        self.w_box.setKeyboardTracking(False)
        self.w_box.setRange(0, 1e8)
        self.w_box.setSingleStep(100)
        self.layout.addWidget(self.w_box, 2, 1)
        h_label = QtWidgets.QLabel("Height (nm):")
        h_label.setToolTip("Height of the FOV (nm).")
        self.layout.addWidget(h_label, 3, 0)
        self.h_box = QtWidgets.QDoubleSpinBox()
        self.h_box.setKeyboardTracking(False)
        self.h_box.setRange(0, 1e8)
        self.h_box.setSingleStep(100)
        self.layout.addWidget(self.h_box, 3, 1)
        self.apply = QtWidgets.QPushButton("Apply")
        self.apply.setToolTip("Apply new FOV.")
        self.layout.addWidget(self.apply, 4, 0)
        self.apply.clicked.connect(self.update_scene)
        self.savefov = QtWidgets.QPushButton("Save FOV")
        self.savefov.setToolTip("Save current FOV as a .txt file (nm).")
        self.layout.addWidget(self.savefov, 5, 0)
        self.savefov.clicked.connect(self.save_fov)
        self.loadfov = QtWidgets.QPushButton("Load FOV")
        self.loadfov.setToolTip(
            "Load FOV from a .txt file.\n"
            "Also available by dropping a .txt file on the main window."
        )
        self.layout.addWidget(self.loadfov, 6, 0)
        self.loadfov.clicked.connect(self.load_fov)

    def save_fov(self) -> None:
        """Save the current FOV as a .txt file."""
        path = self.window.view.locs_paths[0]
        base, ext = os.path.splitext(path)
        out_path = base + "_fov.txt"
        path, ext = lib.get_save_filename_ext_dialog(
            self,
            "Save FOV to",
            out_path,
            filter="*.txt",
        )
        if not path:
            return
        fov = np.array(
            [
                self.x_box.value(),
                self.y_box.value(),
                self.w_box.value(),
                self.h_box.value(),
            ]
        )
        save_fov_file(path, fov)

    def load_fov(self) -> None:
        """Load a FOV from a .txt file (nm; see ``View.read_fov_file``
        for files written before Picasso 1.0)."""
        path, ext = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load FOV from", filter="*.txt"
        )
        if not path:
            return
        fov = self.window.view.read_fov_file(path)
        if fov is None:  # canceled
            return
        [x, y, w, h] = fov
        self.x_box.setValue(x)
        self.y_box.setValue(y)
        self.w_box.setValue(w)
        self.h_box.setValue(h)
        self.update_scene()

    def update_scene(self) -> None:
        """Update the scene in the main window and a section in the
        InfoDialog."""
        x_min = self.x_box.value()
        y_min = self.y_box.value()
        w = self.w_box.value()
        h = self.h_box.value()
        x_max = x_min + w
        y_max = y_min + h
        viewport = [(y_min, x_min), (y_max, x_max)]
        # resize the main window such that the view has the same aspect
        # ratio as the requested FOV
        self.window.resize_view_to_fov(w, h)
        self.window.view.update_scene(viewport=viewport)
        self.window.info_dialog.xy_label.setText(
            f"{x_min:.1f} / {y_min:.1f} nm"
        )
        self.window.info_dialog.wh_label.setText(f"{w:.1f} / {h:.1f} nm")


def save_fov_file(path: str, fov: FloatArray1D) -> None:
    """Save a field of view ``(x, y, width, height)`` in nm as a .txt
    file with the ``FOV_FILE_HEADER`` comment line."""
    np.savetxt(path, np.asarray(fov, dtype=float), header=FOV_FILE_HEADER)


def load_fov_file(path: str, pixelsize: float | None = None) -> FloatArray1D:
    """Load a field of view ``(x, y, width, height)`` in nm from a .txt
    file. Files without the ``FOV_FILE_HEADER`` comment line were
    written before Picasso 1.0, in camera pixels, and are converted
    with ``pixelsize`` (nm); ``io.MissingPixelsizeError`` if it is not
    given for such a file. ``io.FileFormatError`` for a newer major
    format version (see ``io.check_format_version``)."""
    with open(path) as f:
        first = f.readline()
    fov = np.loadtxt(path, dtype=float)
    if fov.shape != (4,):
        raise ValueError(f"{path} does not hold a field of view.")
    header = first.lstrip("# ").split()
    if header and header[0] == io.FORMAT_VERSION_ATTR:
        io.check_format_version(
            header[1] if len(header) > 1 else "",
            path,
            kind="field of view file",
        )
    else:
        if pixelsize is None:
            raise io.MissingPixelsizeError(
                f"{path} was written before Picasso 1.0, with the field of "
                "view in camera pixels. Pass pixelsize (nm) to convert it."
            )
        fov = fov * pixelsize
    return fov


class InfoDialog(lib.Dialog):
    """Show information about the current display, fit precision, number
    of locs and picks and qPAINT data.

    ...

    Attributes
    ----------
    change_display : QPushButton
        Opens self.change_fov.
    change_fov : ChangeFOV(QDialog)
        Dialog for changing field of view.
    height_label : QLabel
        Contains the height of the window (screen pixels).
    dark_mean : QLabel
        Shows the mean dark time (frames) in all picks.
    dark_std : QLabel
        Shows the std dark time (frames) in all picks.
    decorrelation_pixel_size : QDoubleSpinBox
        Pixel size (nm) of the decorrelation analysis; 0 scans pixel
        sizes from 2 to 64 nm.
    destroyed_sites : QLabel
        Shows the estimated percentage of destroyed docking sites, see
        ``postprocess.docking_site_damage``.
    decorrelation_resolution : QLabel
        Shows the decorrelation resolution (nm) of the selected channel.
    decorrelation_used_pixel : QLabel
        Shows the pixel size (nm) of the decorrelation resolution.
    decorrelation_result : dict
        Result of ``postprocess.decorrelation`` of the selected channel,
        empty if not calculated yet.
    fit_precision : QLabel
        Shows median localization precision (nm) of the selected
        channel.
    frc_plot_window : FRCPlotWindow(QDialog)
        Window displaying the FRC curve.
    frc_result : dict
        Summary of the FRC calculation of the selected channel (FRC
        curve, frequencies and resolution), empty if not calculated yet.
    influx_rate : FloatEdit(QLineEdit)
        Contains the calculated or input influx rate (1/frames).
    loc_drop : QLabel
        Shows the decrease (%) of the number of picked localizations
        over the measurement, see ``postprocess.localization_rate_drop``.
    locs_label : QLabel
        Shows the number of locs in the current FOV.
    lp : float
        NeNA localization precision (nm) of the selected channel. None,
        if not calculated yet.
    max_dark_time : QSpinBox
        Contains the maximum gap between localizations (frames) to be
        considered as belonging to the same group of linked locs.
    precision_channel : QComboBox
        Chooses the channel whose precisions and resolutions are shown
        and calculated; hidden with a single channel.
    precision_grid : QGridLayout
        Contains the precisions and resolutions.
    nena_button : QPushButton
        Calculates nearest neighbor based analysis fit precision.
    nena_label : QLabel
        Shows self.lp.
    nena_result : dict
        Summary of the NeNA calculation of the selected channel. Empty,
        if not calculated yet.
    n_localization_mean : QLabel
        Shows the mean number of locs in all picks.
    n_localization_std : QLabel
        Shows the std number of locs in all picks.
    n_picks : QLabel
        Shows the number of picks.
    n_units_mean : QLabel
        Shows the calculated mean number of binding sites in all picks.
    n_units_std : QLabel
        Shows the calculated std number of binding sites in all picks.
    picks_grid : QGridLayout
        Contains all the info about the picks.
    pick_info : dict
        Summary of pick information (see self.update_pick_info_long).
        Contains keys: "pooled dark" (mean dark time), "length" (list
        of bright times per pick), and "dark" (list of dark times per
        pick).
    rmsd_mean : QLabel
        Shows the mean root mean square displacement in all picks in
        x and y axes.
    rmsd_std : QLabel
        Shows the std root mean square displacement in all picks in
        x and y axes.
    rmsd_z_mean : QLabel
        Shows the mean root mean square displacement in all picks in
        z axis.
    rmsd_z_std : QLabel
        Shows the std root mean square displacement in all picks in
        z axis.
    sbr_mean : QLabel
        Shows the mean signal-to-background ratio of the picked
        localizations in the centers of binding events.
    sbr_std : QLabel
        Shows the std of the signal-to-background ratio.
    units_per_pick : QSpinBox
        Contains the number of binding sites per pick.
    wh_label : QLabel
        Displays the width and height of FOV (nm).
    window : Window(QMainWindow)
        Main window instance.
    width_label : QLabel
        Contains the width of the window (screen pixels).
    xy_label : QLabel
        Shows the minimum x and y coordinates in FOV (nm).
    """

    GPU_DOCS_URL = docs_url("render/performance.html#render-gpu-rendering")

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Info")
        self.setModal(False)
        self.lp = None
        self.nena_result = {}
        self.frc_result = {}
        self.frc_rois_window = None
        self.decorrelation_result = {}
        self.change_fov = ChangeFOV(self.window)

        # Scroll area
        self.scroll_area = QtWidgets.QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.container = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(self.container)
        self.scroll_area.setWidget(self.container)
        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(self.scroll_area)

        # Display
        display_groupbox = lib.CollapsibleGroupBox("Display")
        vbox.addWidget(display_groupbox)
        display_grid = QtWidgets.QGridLayout(display_groupbox.content)
        width_label = QtWidgets.QLabel("Image width:")
        width_label.setToolTip("Width of the view on screen (pixels).")
        display_grid.addWidget(width_label, 0, 0)
        self.width_label = QtWidgets.QLabel()
        display_grid.addWidget(self.width_label, 0, 1)
        height_label = QtWidgets.QLabel("Image height:")
        height_label.setToolTip("Height of the view on screen (pixels).")
        display_grid.addWidget(height_label, 1, 0)
        self.height_label = QtWidgets.QLabel()
        display_grid.addWidget(self.height_label, 1, 1)

        view_xy_label = QtWidgets.QLabel("View X / Y:")
        view_xy_label.setToolTip(
            "X and Y coordinates of the current FOV's top-left corner (nm)."
        )
        display_grid.addWidget(view_xy_label, 2, 0)
        self.xy_label = QtWidgets.QLabel()
        display_grid.addWidget(self.xy_label, 2, 1)

        view_wh_label = QtWidgets.QLabel("View width / height:")
        view_wh_label.setToolTip("Width and height of the current FOV (nm).")
        display_grid.addWidget(view_wh_label, 3, 0)
        self.wh_label = QtWidgets.QLabel()
        display_grid.addWidget(self.wh_label, 3, 1)

        renderer_label = QtWidgets.QLabel("Renderer:")
        renderer_label.setToolTip(
            "Where localizations are rendered: on the GPU (settings file,\n"
            "Render > gpu) or by CPU worker threads (Render > "
            "cpu_utilization)."
        )
        display_grid.addWidget(renderer_label, 4, 0)
        renderer_row = QtWidgets.QHBoxLayout()
        self.renderer_label = QtWidgets.QLabel()
        # long GPU names wrap inside the width the other rows define
        # instead of widening the dialog: a wrapping label still asks
        # for its single-line width unless its policy ignores it
        self.renderer_label.setWordWrap(True)
        self.renderer_label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        self.renderer_label.setMinimumWidth(0)
        renderer_row.addWidget(self.renderer_label, 1)
        self.renderer_help = lib.HelpButton(self.GPU_DOCS_URL)
        self.renderer_help.setToolTip(
            "Open the documentation on GPU rendering: requirements, "
            "settings and what to do when the CPU is used instead"
        )
        renderer_row.addWidget(
            self.renderer_help, 0, QtCore.Qt.AlignmentFlag.AlignTop
        )
        display_grid.addLayout(renderer_row, 4, 1)

        fov_buttons_layout = QtWidgets.QHBoxLayout()
        display_grid.addLayout(fov_buttons_layout, 5, 0, 1, 2)

        self.change_display = QtWidgets.QPushButton("Change field of view")
        self.change_display.setToolTip(
            "Manually change the field of view by specifying\n"
            "the top-left corner coordinates and the width and height."
        )
        fov_buttons_layout.addWidget(self.change_display)
        self.change_display.clicked.connect(self.change_fov.show)

        self.save_fov_button = QtWidgets.QPushButton("Save FOV")
        self.save_fov_button.setToolTip("Save current FOV as a .txt file.")
        fov_buttons_layout.addWidget(self.save_fov_button)
        self.save_fov_button.clicked.connect(self.change_fov.save_fov)

        self.load_fov_button = QtWidgets.QPushButton("Load FOV")
        self.load_fov_button.setToolTip(
            "Load FOV from a .txt file.\n"
            "Also available by dropping a .txt file on the main window."
        )
        fov_buttons_layout.addWidget(self.load_fov_button)
        self.load_fov_button.clicked.connect(self.change_fov.load_fov)

        # Precision and resolution: one channel selector for all values
        precision_groupbox = lib.CollapsibleGroupBox(
            "Precision and resolution"
        )
        vbox.addWidget(precision_groupbox)
        self.precision_grid = QtWidgets.QGridLayout(precision_groupbox.content)
        grid = self.precision_grid
        self.precision_channel_label = QtWidgets.QLabel("Channel:")
        grid.addWidget(self.precision_channel_label, 0, 0)
        # the channel selector is shown only with several channels
        # long file names must not widen the dialog: the box shows their
        # end, the popup list the full names
        self.precision_channel = lib_qt.TailElidedComboBox(max_chars=20)
        self.precision_channel.setToolTip(
            "Channel whose precision and resolution are shown and calculated."
        )
        self.precision_channel.currentIndexChanged.connect(
            self.update_fit_precision
        )
        grid.addWidget(self.precision_channel, 0, 1, 1, 3)
        self.precision_channel_label.setVisible(False)
        self.precision_channel.setVisible(False)
        # per-channel results, keyed by (id(locs), len(locs)): the
        # median precision, (NeNA result, precision), FRC and
        # decorrelation results
        self._fit_precision_cache = {}
        self._nena_cache = {}
        self._frc_cache = {}
        self._decorrelation_cache = {}

        med_lp_label = QtWidgets.QLabel("Median loc. precision:")
        med_lp_label.setToolTip(
            "Median localization precision: mean of the medians of lpx\n"
            "and lpy of all localizations of the channel."
        )
        grid.addWidget(med_lp_label, 1, 0)
        self.fit_precision = QtWidgets.QLabel("-")
        grid.addWidget(self.fit_precision, 1, 1)

        nena_label = QtWidgets.QLabel("NeNA precision:")
        nena_label.setToolTip(
            "Experimental estimate of the average localization precision\n"
            "from all localizations of the channel.\n"
            "See Endesfelder et al. Histochemistry and cell biology, 2014."
        )
        grid.addWidget(nena_label, 2, 0)
        self.nena_label = QtWidgets.QLabel("-")
        grid.addWidget(self.nena_label, 2, 1)
        self.nena_button = QtWidgets.QPushButton("Calculate")
        self.nena_button.setToolTip("Calculate the NeNA precision.")
        # clicked passes its checked state, which is not an on_done
        self.nena_button.clicked.connect(lambda: self.calculate_nena_lp())
        grid.addWidget(self.nena_button, 2, 2)
        show_nena_plot_button = QtWidgets.QPushButton("Plot")
        show_nena_plot_button.setToolTip("Display the NeNA fit.")
        show_nena_plot_button.clicked.connect(self.show_nena_plot)
        grid.addWidget(show_nena_plot_button, 2, 3)

        frc_label = QtWidgets.QLabel("FRC resolution (FOV):")
        frc_label.setToolTip(
            "Experimental resolution estimate using Fourier Ring\n"
            "Correlation of the localizations in the current field of\n"
            "view.\n"
            "See Nieuwenhuizen et al. Nature Methods, 2013."
        )
        grid.addWidget(frc_label, 3, 0)
        self.frc_resolution = QtWidgets.QLabel("-")
        grid.addWidget(self.frc_resolution, 3, 1)
        calculate_frc_button = QtWidgets.QPushButton("Calculate")
        calculate_frc_button.setToolTip(
            "Calculate the FRC resolution in the current field of view."
        )
        calculate_frc_button.clicked.connect(
            lambda: self.calculate_frc_resolution()
        )
        grid.addWidget(calculate_frc_button, 3, 2)
        show_frc_button = QtWidgets.QPushButton("Plot")
        show_frc_button.setToolTip("Display the FRC curve.")
        show_frc_button.clicked.connect(self.show_frc_plot)
        grid.addWidget(show_frc_button, 3, 3)
        frc_bin_label = QtWidgets.QLabel("Bin size (nm):")
        frc_bin_label.setToolTip(
            "Pixel size at which the localizations are rendered for the\n"
            "FRC (FOV and ROIs). 'Auto' uses half the NeNA or, for\n"
            "linked localizations or if the NeNA fit fails, half the\n"
            "median localization precision."
        )
        frc_bin_label.setIndent(20)
        grid.addWidget(frc_bin_label, 4, 0)
        self.frc_bin_size = QtWidgets.QDoubleSpinBox()
        self.frc_bin_size.setRange(0.0, 1000.0)
        self.frc_bin_size.setDecimals(2)
        self.frc_bin_size.setSingleStep(0.5)
        self.frc_bin_size.setSpecialValueText("Auto")
        self.frc_bin_size.setValue(0.0)
        frc_bin_label.setBuddy(self.frc_bin_size)
        grid.addWidget(self.frc_bin_size, 4, 1)
        self.save_images_check = QtWidgets.QCheckBox("Save FRC images")
        self.save_images_check.setToolTip(
            "Save the 2 images rendered for the FRC as .tif files."
        )
        grid.addWidget(self.save_images_check, 4, 2, 1, 2)

        decorrelation_label = QtWidgets.QLabel("Decorrelation (FOV):")
        decorrelation_label.setToolTip(
            "Resolution estimated from all localizations in the current\n"
            "field of view at once by decorrelation analysis, at the\n"
            "pixel size that gives the smallest value.\n"
            "See Descloux et al. Nature Methods, 2019."
        )
        grid.addWidget(decorrelation_label, 5, 0)
        self.decorrelation_resolution = QtWidgets.QLabel("-")
        grid.addWidget(self.decorrelation_resolution, 5, 1)
        calculate_decorrelation_button = QtWidgets.QPushButton("Calculate")
        calculate_decorrelation_button.setToolTip(
            "Calculate the decorrelation resolution in the current field"
            " of view."
        )
        calculate_decorrelation_button.clicked.connect(
            lambda: self.calculate_decorrelation()
        )
        grid.addWidget(calculate_decorrelation_button, 5, 2)
        show_decorrelation_button = QtWidgets.QPushButton("Plot")
        show_decorrelation_button.setToolTip(
            "Display the decorrelation functions and the resolution at each"
            " pixel size."
        )
        show_decorrelation_button.clicked.connect(self.show_decorrelation_plot)
        grid.addWidget(show_decorrelation_button, 5, 3)
        decorrelation_pixel_label = QtWidgets.QLabel("Pixel size (nm):")
        decorrelation_pixel_label.setToolTip(
            "Pixel size at which the localizations are rendered for the\n"
            "decorrelation. 'Scan' renders them at pixel sizes from 2 to\n"
            "64 nm and reports the smallest resolution, as advised by\n"
            "Descloux et al., 2021: large pixels limit the resolution to\n"
            "about twice the pixel size, small pixels leave gaps between\n"
            "sparse localizations."
        )
        decorrelation_pixel_label.setIndent(20)
        grid.addWidget(decorrelation_pixel_label, 6, 0)
        self.decorrelation_pixel_size = QtWidgets.QDoubleSpinBox()
        self.decorrelation_pixel_size.setRange(0.0, 1000.0)
        self.decorrelation_pixel_size.setDecimals(1)
        self.decorrelation_pixel_size.setSingleStep(1.0)
        self.decorrelation_pixel_size.setSpecialValueText("Scan")
        self.decorrelation_pixel_size.setValue(0.0)
        grid.addWidget(self.decorrelation_pixel_size, 6, 1)
        # pixel size of the resolution shown, which a scan chooses
        self.decorrelation_used_pixel = QtWidgets.QLabel()
        self.decorrelation_used_pixel.setToolTip(
            "Pixel size (nm) at which the decorrelation resolution shown"
            " was found."
        )
        grid.addWidget(self.decorrelation_used_pixel, 6, 2, 1, 2)

        # FRC in several random ROIs, for the uncertainty; collapsed by
        # default to keep the dialog compact
        self.frc_rois_groupbox = lib.CollapsibleGroupBox(
            "FRC in several ROIs",
            expanded=False,
            summary="Resolution uncertainty",
        )
        grid.addWidget(self.frc_rois_groupbox, 7, 0, 1, 4)
        rois_grid = QtWidgets.QGridLayout(self.frc_rois_groupbox.content)
        rois_grid.setContentsMargins(0, 0, 0, 0)
        frc_rois_label = QtWidgets.QLabel("FRC resolution, ROIs (nm):")
        frc_rois_label.setToolTip(
            "Mean ± standard deviation of the FRC resolution in several\n"
            " random, non-overlapping square ROIs placed across the whole"
            " image, not only the current FOV."
        )
        rois_grid.addWidget(frc_rois_label, 0, 0)
        self.frc_rois_resolution = QtWidgets.QLabel("-")
        rois_grid.addWidget(self.frc_rois_resolution, 0, 1)
        rois_grid.addWidget(QtWidgets.QLabel("Number of ROIs:"), 1, 0)
        self.frc_n_rois = QtWidgets.QSpinBox()
        self.frc_n_rois.setRange(1, 10_000)
        self.frc_n_rois.setValue(30)
        self.frc_n_rois.setToolTip(
            "Maximum number of ROIs; fewer are used if the image does not\n"
            " fit enough ROIs with enough localizations."
        )
        rois_grid.addWidget(self.frc_n_rois, 1, 1)
        rois_grid.addWidget(QtWidgets.QLabel("ROI side length (µm):"), 2, 0)
        self.frc_roi_size = QtWidgets.QDoubleSpinBox()
        self.frc_roi_size.setRange(0.5, 1000)
        self.frc_roi_size.setSingleStep(0.5)
        self.frc_roi_size.setDecimals(1)
        self.frc_roi_size.setValue(5)
        rois_grid.addWidget(self.frc_roi_size, 2, 1)
        rois_grid.addWidget(
            QtWidgets.QLabel("Min. localizations per ROI:"), 3, 0
        )
        self.frc_min_locs = QtWidgets.QSpinBox()
        self.frc_min_locs.setRange(10, 10_000_000)
        self.frc_min_locs.setSingleStep(100)
        self.frc_min_locs.setValue(1000)
        self.frc_min_locs.setToolTip(
            "ROIs with fewer localizations are not used."
        )
        rois_grid.addWidget(self.frc_min_locs, 3, 1)
        calculate_frc_rois_button = QtWidgets.QPushButton(
            "Calculate FRC in ROIs"
        )
        calculate_frc_rois_button.setToolTip(
            "Calculate the FRC resolution in random ROIs and review them."
        )
        calculate_frc_rois_button.clicked.connect(self.calculate_frc_rois)
        rois_grid.addWidget(calculate_frc_rois_button, 4, 0)
        review_frc_rois_button = QtWidgets.QPushButton("Review ROIs")
        review_frc_rois_button.setToolTip(
            "Show the ROIs and their FRC resolutions; exclude bad ROIs."
        )
        review_frc_rois_button.clicked.connect(self.show_frc_rois)
        rois_grid.addWidget(review_frc_rois_button, 4, 1)

        # FOV
        fov_groupbox = lib.CollapsibleGroupBox("Field of view")
        vbox.addWidget(fov_groupbox)
        fov_grid = QtWidgets.QGridLayout(fov_groupbox.content)
        nlocs_label = QtWidgets.QLabel("No. of localizations in FOV:")
        nlocs_label.setToolTip(
            "Number of localizations currently displayed\n"
            "in the field of view."
        )
        fov_grid.addWidget(nlocs_label, 0, 0)
        self.locs_label = QtWidgets.QLabel()
        fov_grid.addWidget(self.locs_label, 0, 1)

        # Picks
        picks_groupbox = lib.CollapsibleGroupBox("Picks, kinetics and qPAINT")
        vbox.addWidget(picks_groupbox)
        self.picks_grid = QtWidgets.QGridLayout(picks_groupbox.content)
        npicks_label = QtWidgets.QLabel("Number of picks:")
        npicks_label.setToolTip("Number of picks loaded.")
        self.picks_grid.addWidget(npicks_label, 0, 0)
        self.n_picks = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.n_picks, 0, 1)
        compute_pick_info_button = QtWidgets.QPushButton(
            "Calculate info below"
        )
        compute_pick_info_button.setToolTip(
            "Calculate pick statistics, see the properties below."
        )
        compute_pick_info_button.clicked.connect(
            self.window.view.update_pick_info_long
        )
        self.picks_grid.addWidget(compute_pick_info_button, 1, 0, 1, 3)
        self.picks_grid.addWidget(QtWidgets.QLabel("<b>Mean</b"), 2, 1)
        self.picks_grid.addWidget(QtWidgets.QLabel("<b>Std</b>"), 2, 2)

        # n locs
        row = self.picks_grid.rowCount()
        nlocspick_label = QtWidgets.QLabel("No. of localizations:")
        nlocspick_label.setToolTip(
            "Number of localizations per pick (mean and std)."
        )
        self.picks_grid.addWidget(nlocspick_label, row, 0)
        self.n_localizations_mean = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.n_localizations_mean, row, 1)
        self.n_localizations_std = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.n_localizations_std, row, 2)

        # n events
        row = self.picks_grid.rowCount()
        neventspick_label = QtWidgets.QLabel("No. of events:")
        neventspick_label.setToolTip(
            "Number of binding events per pick (mean and std)."
        )
        self.picks_grid.addWidget(neventspick_label, row, 0)
        self.n_events_mean = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.n_events_mean, row, 1)
        self.n_events_std = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.n_events_std, row, 2)

        # rmsd
        row = self.picks_grid.rowCount()
        rmsd_label = QtWidgets.QLabel("RMSD to COM (nm):")
        rmsd_label.setToolTip(
            "Root mean square displacement to the center of mass "
            "per pick (mean and std)."
        )
        self.picks_grid.addWidget(rmsd_label, row, 0)
        self.rmsd_mean = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.rmsd_mean, row, 1)
        self.rmsd_std = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.rmsd_std, row, 2)
        row = self.picks_grid.rowCount()
        rmsdz_label = QtWidgets.QLabel("RMSD in z (nm):")
        rmsdz_label.setToolTip(
            "Root mean square displacement in the z direction "
            "per pick (mean and std)."
        )
        self.picks_grid.addWidget(rmsdz_label, row, 0)
        self.rmsd_z_mean = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.rmsd_z_mean, row, 1)
        self.rmsd_z_std = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.rmsd_z_std, row, 2)

        # qpaint
        row = self.picks_grid.rowCount()
        ignore_dark_label = QtWidgets.QLabel("Ignore dark times <=")
        ignore_dark_label.setToolTip(
            "Maximum dark time (frames) between localizations to be\n"
            "considered as belonging to the same group of linked "
            "localizations.\nUsed in all qPAINT calculations\n"
            "(below and pick/group properties in the File menu)."
        )
        self.picks_grid.addWidget(ignore_dark_label, row, 0)
        self.max_dark_time = QtWidgets.QSpinBox()
        self.max_dark_time.setRange(0, int(1e9))
        self.max_dark_time.setValue(3)
        self.picks_grid.addWidget(self.max_dark_time, row, 1, 1, 2)
        row = self.picks_grid.rowCount()
        length_label = QtWidgets.QLabel("Bright time (frames):")
        length_label.setToolTip(
            "Bright time (frames) per pick (arithmetic mean and std)."
        )
        self.picks_grid.addWidget(length_label, row, 0)
        self.length_mean = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.length_mean, row, 1)
        self.length_std = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.length_std, row, 2)
        row = self.picks_grid.rowCount()
        dark_label = QtWidgets.QLabel("Dark time (frames):")
        dark_label.setToolTip(
            "Dark time (frames) per pick (arithmetic mean and std)."
        )
        self.picks_grid.addWidget(dark_label, row, 0)
        self.dark_mean = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.dark_mean, row, 1)
        self.dark_std = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.dark_std, row, 2)
        # dye performance of picked docking sites (Steen et al., 2024)
        row = self.picks_grid.rowCount()
        sbr_label = QtWidgets.QLabel("SBR:")
        sbr_label.setToolTip(
            "Signal-to-background ratio of the localizations in the\n"
            "centers of binding events of at least three frames: the\n"
            "photons within one camera pixel around the localization\n"
            "over the background (Steen et al., 2024). Mean and std over\n"
            "the localizations."
        )
        self.picks_grid.addWidget(sbr_label, row, 0)
        self.sbr_mean = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.sbr_mean, row, 1)
        self.sbr_std = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.sbr_std, row, 2)
        row = self.picks_grid.rowCount()
        loc_drop_label = QtWidgets.QLabel("Localization drop (%):")
        loc_drop_label.setToolTip(
            "Decrease of the number of picked localizations from the\n"
            "first to the last 20% of the frames (Steen et al., 2024)."
        )
        self.picks_grid.addWidget(loc_drop_label, row, 0)
        self.loc_drop = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.loc_drop, row, 1)
        row = self.picks_grid.rowCount()
        destroyed_label = QtWidgets.QLabel("Destroyed sites (%):")
        destroyed_label.setToolTip(
            "Estimated percentage of docking sites destroyed during the\n"
            "measurement, from the time after the last binding event of\n"
            "each pick relative to its mean dark time (Steen et al.,\n"
            "2024). Assumes one docking site per pick; see Show fitted\n"
            "binding kinetics."
        )
        self.picks_grid.addWidget(destroyed_label, row, 0)
        self.destroyed_sites = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.destroyed_sites, row, 1)
        row = self.picks_grid.rowCount()
        nunits_label = QtWidgets.QLabel("No. of units per pick:")
        nunits_label.setToolTip("Input the number of binding sites per pick.")
        self.picks_grid.addWidget(nunits_label, row, 0)
        self.units_per_pick = QtWidgets.QSpinBox()
        self.units_per_pick.setRange(1, int(1e6))
        self.units_per_pick.setValue(1)
        self.picks_grid.addWidget(self.units_per_pick, row, 1, 1, 2)
        calculate_influx_button = QtWidgets.QPushButton("Calibrate influx")
        calculate_influx_button.setToolTip(
            "Calculate influx rate (qPAINT index of a single binding site)\n"
            "in units of (1/frames), based on the number of binding sites\n"
            "per pick (Number of units per pick above) and the mean dark time."
        )
        calculate_influx_button.clicked.connect(self.calibrate_influx)
        self.picks_grid.addWidget(
            calculate_influx_button, self.picks_grid.rowCount(), 0, 1, 3
        )
        row = self.picks_grid.rowCount()
        influx_label = QtWidgets.QLabel("Influx rate (1/frames):")
        influx_label.setToolTip(
            "Calculated or input influx rate (qPAINT index of a single\n"
            "binding site) in units of (1/frames)."
        )
        self.picks_grid.addWidget(influx_label, row, 0)
        self.influx_rate = FloatEdit()
        self.influx_rate.setValue(0.03)
        self.influx_rate.valueChanged.connect(self.update_n_units)
        self.picks_grid.addWidget(self.influx_rate, row, 1, 1, 2)
        row = self.picks_grid.rowCount()
        qpaint_label = QtWidgets.QLabel("Number of units:")
        qpaint_label.setToolTip(
            "Calculated number of binding sites per pick using qPAINT "
            "(mean and std)."
        )
        self.picks_grid.addWidget(qpaint_label, row, 0)
        self.n_units_mean = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.n_units_mean, row, 1)
        self.n_units_std = QtWidgets.QLabel()
        self.picks_grid.addWidget(self.n_units_std, row, 2)
        self.pick_hist_window = PickHistWindow()
        pick_hists = QtWidgets.QPushButton("Show fitted binding kinetics")
        pick_hists.setToolTip(
            "Show histograms with fitted mean bright and dark times per\n"
            "pick, the ratios used for the destroyed docking sites and the\n"
            "localizations over time."
        )
        pick_hists.clicked.connect(self.open_pick_hist)
        self.picks_grid.addWidget(
            pick_hists, self.picks_grid.rowCount(), 0, 1, 3
        )
        # collapsed sections stay at the top
        vbox.addStretch(1)

        lib.remember_expanded_sections(self, "Render", "Info")
        lib.resize_with_sections(self, self.scroll_area)

        # adjust the size of the dialog to fit its contents
        hint = self.container.sizeHint()
        lib.adjust_widget_size(self, hint)

    def _sync_channels(self) -> None:
        """Sync self.precision_channel with the loaded channels, keeping
        the selected channel across reordering and closing."""
        view = self.window.view
        checks = self.window.dataset_dialog.checks
        names = [
            checks[i].text() if i < len(checks) else os.path.basename(path)
            for i, path in enumerate(view.locs_paths)
        ]
        combo = self.precision_channel
        current_names = [combo.itemText(i) for i in range(combo.count())]
        if names != current_names:
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            if current in names:
                combo.setCurrentIndex(names.index(current))
            combo.blockSignals(False)
        combo.setVisible(len(names) > 1)
        self.precision_channel_label.setVisible(len(names) > 1)

    def selected_channel(self) -> int | None:
        """Index of the channel chosen in self.precision_channel, None
        if no localizations are loaded."""
        self._sync_channels()
        channel = self.precision_channel.currentIndex()
        if channel < 0 or channel >= len(self.window.view.locs):
            return None
        return channel

    def calculate_frc_resolution(
        self,
        on_done: Callable[[], None] | None = None,
        max_image_size: int | None = postprocess.FRC_MAX_IMAGE_SIZE,
        path: str | None = None,
    ) -> None:
        """Calculate FRC resolution of the selected channel in the
        current field of view on a worker thread, see
        ``postprocess.frc``. NeNA, which sets the bin size, is reused if
        known (see ``known_nena``).

        Parameters
        ----------
        on_done : callable, optional
            Called once the result is shown, since the calculation runs
            on a worker thread. Default None.
        max_image_size : int or None, optional
            Passed to ``postprocess.frc``. If the images would be
            larger, the user is asked whether to go ahead without a
            limit. Default is ``postprocess.FRC_MAX_IMAGE_SIZE``.
        path : str or None, optional
            Where to save the images (``_1`` and ``_2`` are appended),
            asked for if ``Save FRC images`` is checked and None.
            Default None.
        """
        title = "FRC resolution"
        channel = self.selected_channel()
        if channel is None:
            return
        locs = self.window.view.locs[channel]
        info = self.window.view.infos[channel]
        viewport = self.window.view.viewport
        bin_size = self.frc_bin_size.value() or None
        lp = None if bin_size else self.known_nena(channel)

        # get the name prefix for saving images
        if path is None and self.save_images_check.isChecked():
            path, ext = lib.get_save_filename_ext_dialog(
                self,
                "Save images",
                os.path.splitext(self.window.view.locs_paths[channel])[0]
                + "_frc_im.tif",
                filter="*.tif",
                check_ext=["_1.tif", "_2.tif"],
            )
            if not path:
                return

        def compute(progress: lib.TaskProgress) -> dict:
            return postprocess.frc(
                locs,
                info,
                viewport=viewport,
                lp=lp,
                bin_size=bin_size,
                max_image_size=max_image_size,
                progress=progress,
            )

        def apply(result: dict) -> None:
            if result["nena"] is not None:
                # not recorded if the NeNA fit failed and the median
                # precision was used
                self._record_nena(locs, info, {}, result["nena"])
            if path:  # save images
                base, ext = os.path.splitext(path)
                for i, image in enumerate(result["images"], start=1):
                    Image.fromarray(image).save(f"{base}_{i}{ext}")
            self._frc_cache[(id(locs), len(locs))] = result
            self.update_fit_precision()
            if result["resolution"] is None:
                # The FRC curve never crosses the 1/7 threshold, e.g. when
                # the viewport holds too few localizations to resolve
                # anything.
                QtWidgets.QMessageBox.information(
                    self,
                    title,
                    "The FRC curve does not cross the 1/7 threshold, so no "
                    "resolution can be given. Try a larger viewport or "
                    "more localizations. Check that the bin size "
                    f"({result['bin_size']:.2f} nm) seems reasonable: by "
                    "default, it is half the NeNA.",
                )
            if on_done is not None:
                on_done()

        def failed(error: Exception) -> None:
            if isinstance(error, postprocess.FRCImageTooLargeError):
                # refused before any work: ask, then start again
                reply = QtWidgets.QMessageBox.question(
                    self,
                    "Field of view too large",
                    "The FRC images of the current field of view would be "
                    f"{error.image_size:,.0f} x {error.image_size:,.0f} "
                    f"pixels (bin size {error.bin_size:.2f} nm), more than "
                    f"{error.max_image_size:,} pixels on a side. This may "
                    "take long and not fit into memory.\n\n"
                    "Consider zooming in or using FRC in several ROIs "
                    "instead.\n\nDo you want to proceed?",
                    QtWidgets.QMessageBox.StandardButton.Yes
                    | QtWidgets.QMessageBox.StandardButton.No,
                    QtWidgets.QMessageBox.StandardButton.No,
                )
                if reply == QtWidgets.QMessageBox.StandardButton.Yes:
                    self.calculate_frc_resolution(
                        on_done=on_done, max_image_size=None, path=path or ""
                    )
            elif isinstance(error, (ValueError, RuntimeError)):
                QtWidgets.QMessageBox.warning(self, title, str(error))
            else:  # unexpected, report as usual
                sys.excepthook(type(error), error, error.__traceback__)

        lib.run_task(
            compute,
            "Calculating FRC resolution",
            self,
            apply,
            on_failed=failed,
            title=title,
        )

    def calculate_frc_rois(self) -> None:
        """Calculate FRC resolution in random ROIs of the whole image
        of the selected channel and open the review window."""
        channel = self.selected_channel()
        if channel is None:
            return
        locs = self.window.view.locs[channel]
        info = self.window.view.infos[channel]
        # ROIs are placed across all localizations, not only the FOV
        fov_width, fov_height = lib.field_of_view(info)
        viewport = ((0, 0), (fov_height, fov_width))
        n_rois = self.frc_n_rois.value()
        # close the previous review window, so that it is not mistaken
        # for the new results while they are computed
        if self.frc_rois_window is not None:
            self.frc_rois_window.close()
            self.frc_rois_window = None
        roi_size = 1000 * self.frc_roi_size.value()
        min_locs = self.frc_min_locs.value()
        bin_size = self.frc_bin_size.value() or None
        lp = None if bin_size else self.known_nena(channel)

        def compute(progress: lib.TaskProgress) -> dict:
            return postprocess.frc_rois(
                locs,
                info,
                viewport=viewport,
                n_rois=n_rois,
                roi_size=roi_size,
                min_locs=min_locs,
                lp=lp,
                bin_size=bin_size,
                progress=progress,
            )

        def apply(result: dict) -> None:
            if result["nena"] is not None:
                # NeNA was calculated during FRC ROI processing; not
                # recorded if it failed and the median precision was used
                self._record_nena(locs, info, {}, result["nena"])
            self._show_frc_rois_result(locs, info, viewport, n_rois, result)

        def failed(error: Exception) -> None:
            if isinstance(error, postprocess.FRCImageTooLargeError):
                QtWidgets.QMessageBox.warning(
                    self,
                    "FRC in ROIs",
                    "The FRC images of each ROI would be "
                    f"{error.image_size:,.0f} x {error.image_size:,.0f} "
                    f"pixels (bin size {error.bin_size:.2f} nm), more than "
                    f"{error.max_image_size:,} pixels on a side, and may "
                    "not fit into memory.\n\nPlease reduce the ROI side "
                    "length to at most "
                    f"{error.max_image_size * error.bin_size / 1000:.1f} µm.",
                )
            elif isinstance(error, (ValueError, RuntimeError)):
                QtWidgets.QMessageBox.warning(self, "FRC in ROIs", str(error))
            else:  # unexpected, report as usual
                sys.excepthook(type(error), error, error.__traceback__)

        lib.run_task(
            compute,
            "Calculating FRC in ROIs",
            self,
            apply,
            on_failed=failed,
        )

    def _show_frc_rois_result(
        self,
        locs: pd.DataFrame,
        info: list[dict],
        viewport: tuple,
        n_rois: int,
        result: dict,
    ) -> None:
        """Open the review window of computed FRC ROIs."""
        n_found = len(result["rois"])
        if n_found == 0:
            QtWidgets.QMessageBox.information(
                self,
                "FRC in ROIs",
                "No ROI with enough localizations fits in the image."
                " Reduce the ROI side length or the minimum number of"
                " localizations per ROI.",
            )
            return
        self.frc_rois_window = FRCRoisWindow(self, locs, viewport, result)
        self.frc_rois_window.show()
        # after showing the window, so the note refers to what is shown
        if n_found < n_rois:
            QtWidgets.QMessageBox.information(
                self.frc_rois_window,
                "FRC in ROIs",
                f"Only {n_found} of {n_rois} requested non-overlapping ROIs"
                " with enough localizations fit in the image, so the"
                " uncertainty estimate is less reliable.",
            )

    def _frc_rois_shown(self) -> bool:
        """Whether the FRC ROIs review window holds the localizations of
        the selected channel."""
        channel = self.selected_channel()
        return (
            channel is not None
            and self.frc_rois_window is not None
            and self.frc_rois_window.locs is self.window.view.locs[channel]
        )

    def show_frc_rois(self) -> None:
        """Show the review window of the FRC ROIs of the selected
        channel, calculating them first if needed."""
        if not self._frc_rois_shown():
            self.calculate_frc_rois()
        else:
            self.frc_rois_window.show()
            self.frc_rois_window.raise_()

    def update_fit_precision(self) -> None:
        """Sync the channel selector with the loaded channels and show
        the precisions and resolutions of the selected channel.

        Medians are cached per localizations object, so redraws do not
        recompute them. NeNA is shown if it was calculated for the
        current localizations of the channel, or if it is the last step
        in their metadata. FRC and decorrelation resolutions are shown
        if they were calculated for the current localizations of the
        channel, in the field of view of their calculation.
        """
        view = self.window.view
        self._sync_channels()
        if view.has_spilled_locs:
            return  # moved to disk while idle: unchanged since shown
        channel = self.selected_channel()
        if channel is None:
            self.fit_precision.setText("-")
            self._show_nena({}, None)
            self._show_frc({})
            self._show_decorrelation({})
            self.frc_rois_resolution.setText("-")
            return
        locs = view.locs[channel]
        key = (id(locs), len(locs))
        # drop entries of channels that are gone or were replaced
        alive = {(id(locs_), len(locs_)) for locs_ in view.locs}
        for name in (
            "_fit_precision_cache",
            "_nena_cache",
            "_frc_cache",
            "_decorrelation_cache",
        ):
            cache = getattr(self, name)
            setattr(self, name, {k: v for k, v in cache.items() if k in alive})
        self._show_nena(
            self._nena_cache.get(key, ({}, None))[0],
            self.known_nena(channel),
        )
        self._show_frc(self._frc_cache.get(key, {}))
        self._show_decorrelation(self._decorrelation_cache.get(key, {}))
        if self._frc_rois_shown():
            self.frc_rois_window.update_summary()
        else:
            self.frc_rois_resolution.setText("-")
        if key not in self._fit_precision_cache:
            if len(locs) and {"lpx", "lpy"} <= set(locs.columns):
                lp = np.mean([np.median(locs["lpx"]), np.median(locs["lpy"])])
            else:
                lp = np.nan
            self._fit_precision_cache[key] = lp
        lp = self._fit_precision_cache[key]
        if np.isfinite(lp):
            self.fit_precision.setText(f"{lp:.2f} nm")
        else:
            self.fit_precision.setText("-")

    def _show_nena(self, nena_result: dict, lp: float | None) -> None:
        """Set the NeNA result and precision (nm) of the selected
        channel and display the latter."""
        self.nena_result = nena_result
        self.lp = lp
        self.nena_label.setText("-" if lp is None else f"{lp:.3} nm")

    def _show_frc(self, frc_result: dict) -> None:
        """Set the FRC result of the selected channel and display its
        resolution."""
        self.frc_result = frc_result
        if not frc_result:
            text = "-"
        elif frc_result["resolution"] is None:
            text = "n/a"
        else:
            text = f"{frc_result['resolution']:.2f} nm"
        self.frc_resolution.setText(text)

    def _show_decorrelation(self, result: dict) -> None:
        """Set the decorrelation result of the selected channel and
        display its resolution."""
        self.decorrelation_result = result
        pixel_text = ""
        if not result:
            text = "-"
        elif np.isfinite(result["resolution"]):
            text = f"{result['resolution']:.2f} nm"
            pixel_text = f"used: {result['pixel_size']:.3g} nm"
        else:
            text = "n/a"
        self.decorrelation_resolution.setText(text)
        self.decorrelation_used_pixel.setText(pixel_text)

    def known_nena(self, channel: int) -> float | None:
        """NeNA precision (nm) of a channel if it is known for its
        current localizations: calculated in this dialog, or the last
        step in their metadata.

        Parameters
        ----------
        channel : int
            Index of the channel.

        Returns
        -------
        lp : float or None
            NeNA precision (nm), None if not known.
        """
        locs = self.window.view.locs[channel]
        cached = self._nena_cache.get((id(locs), len(locs)))
        if cached is not None:
            return cached[1]
        info = self.window.view.infos[channel]
        if info and "NeNA (nm)" in info[-1]:
            return float(info[-1]["NeNA (nm)"])
        return None

    def _record_nena(
        self,
        locs: pd.DataFrame,
        info: list[dict],
        nena_result: dict,
        lp: float,
    ) -> None:
        """Keep a calculated NeNA for later use, save it to metadata and
        show it if its channel is selected.

        Parameters
        ----------
        locs : pd.DataFrame
            Localizations NeNA was calculated for.
        info : list of dicts
            Their metadata, changed in place.
        nena_result : dict
            Summary of the NeNA calculation, empty if not available.
        lp : float
            NeNA precision (nm).
        """
        self._nena_cache[(id(locs), len(locs))] = (nena_result, lp)
        if not any(locs_ is locs for locs_ in self.window.view.locs):
            return  # replaced meanwhile: the metadata is of new locs
        # a repeated calculation with no other step in between replaces
        # the previous entry
        nena_info = {
            **lib.step_info("Render : NeNA"),
            "NeNA (nm)": float(lp),
        }
        if info and "NeNA (nm)" in info[-1]:
            info[-1] = nena_info
        else:
            info.append(nena_info)
        self.update_fit_precision()

    def calculate_nena_lp(
        self, on_done: Callable[[], None] | None = None
    ) -> None:
        """Calculate NeNA precision of the selected channel.

        Parameters
        ----------
        on_done : callable, optional
            Called once the result is shown, since the calculation runs
            on a worker thread. Default None.
        """
        channel = self.selected_channel()
        if channel is None:
            return
        locs = self.window.view.locs[channel]
        info = self.window.view.infos[channel]

        def compute(progress: lib.TaskProgress) -> tuple:
            return postprocess.nena(locs, info, progress=progress)

        def apply(result: tuple) -> None:
            self._record_nena(locs, info, *result)  # nm
            if on_done is not None:
                on_done()

        lib.run_task(compute, "Calculating NeNA precision", self, apply)

    def calibrate_influx(self) -> None:
        """Calculate influx rate (1/frames)."""
        influx = (
            1 / self.pick_info["pooled dark"] / self.units_per_pick.value()
        )
        self.influx_rate.setValue(influx)
        self.update_n_units()

    def calculate_n_units(self, dark: float) -> float:
        """Calculate number of units in each pick."""
        influx = self.influx_rate.value()
        return 1 / (influx * dark)

    def calculate_decorrelation(
        self, on_done: Callable[[], None] | None = None
    ) -> None:
        """Calculate the decorrelation resolution of the localizations
        of the selected channel in the current field of view on a worker
        thread, see ``postprocess.decorrelation``.

        Parameters
        ----------
        on_done : callable, optional
            Called once the result is shown, since the calculation runs
            on a worker thread. Default None.
        """
        title = "Decorrelation resolution"
        channel = self.selected_channel()
        if channel is None:
            return
        locs = self.window.view.locs[channel]
        info = self.window.view.infos[channel]
        viewport = self.window.view.viewport
        pixel_size = self.decorrelation_pixel_size.value() or None

        def compute(progress: lib.TaskProgress) -> dict:
            return postprocess.decorrelation(
                locs,
                info,
                viewport=viewport,
                pixel_size=pixel_size,
                progress=progress,
            )

        def apply(result: dict) -> None:
            self._decorrelation_cache[(id(locs), len(locs))] = result
            self.update_fit_precision()
            if np.isfinite(result["resolution"]):
                if result["pixel_size_limited"]:
                    QtWidgets.QMessageBox.information(
                        self,
                        title,
                        "The resolution is close to twice the smallest pixel"
                        f" size rendered ({result['pixel_size']:.3g} nm), so"
                        " it may be limited by the pixel size. Zoom in to"
                        " render smaller pixels (images are at most 8,192"
                        " pixels on a side) or set a smaller pixel size.",
                    )
            else:
                QtWidgets.QMessageBox.information(
                    self,
                    title,
                    "No decorrelation function has a peak, so no resolution"
                    " can be given, e.g., because the pixels are too large"
                    " for the resolution or the field of view holds too few"
                    " localizations. Try other pixel sizes, a larger field"
                    " of view or more localizations.",
                )
            if on_done is not None:
                on_done()

        def failed(error: Exception) -> None:
            if isinstance(error, ValueError):  # e.g., the FOV is too small
                QtWidgets.QMessageBox.warning(self, title, str(error))
            else:  # unexpected, report as usual
                sys.excepthook(type(error), error, error.__traceback__)

        lib.run_task(
            compute,
            "Calculating decorrelation resolution",
            self,
            apply,
            on_failed=failed,
            title=title,
        )

    def show_decorrelation_plot(self) -> None:
        """Show the decorrelation plot window, calculating the
        resolution first if needed."""
        if not self.decorrelation_result:
            self.calculate_decorrelation(
                on_done=self._show_decorrelation_window
            )
        else:
            self._show_decorrelation_window()

    def _show_decorrelation_window(self) -> None:
        """Plot the decorrelation result in a new window."""
        # keep a reference to the window to prevent garbage collection
        self.decorrelation_window = DecorrelationPlotWindow(self)
        self.decorrelation_window.plot(self.decorrelation_result)
        self.decorrelation_window.show()

    def show_frc_plot(self) -> None:
        """Show FRC plot window."""
        if not self.frc_result:
            self.calculate_frc_resolution(on_done=self._show_frc_window)
        else:
            self._show_frc_window()

    def _show_frc_window(self) -> None:
        """Plot the FRC result in a new window."""
        if not self.frc_result:  # another channel selected meanwhile
            return
        # keep a reference to the window to prevent garbage collection
        self.frc_window = FRCPlotWindow(self)
        self.frc_window.plot(self.frc_result)
        self.frc_window.show()

    def show_nena_plot(self) -> None:
        """Show NeNA plot window."""
        if not self.nena_result:
            self.calculate_nena_lp(on_done=self._show_nena_window)
        else:
            self._show_nena_window()

    def _show_nena_window(self) -> None:
        """Plot the NeNA result in a new window."""
        if not self.nena_result:  # another channel selected meanwhile
            return
        # keep a reference to the window to prevent garbage collection
        self.nena_window = NenaPlotWindow(self)
        self.nena_window.plot(self.nena_result)
        self.nena_window.show()

    def update_n_units(self) -> None:
        """Display the mean and std number of units in the Dialog."""
        n_units = self.calculate_n_units(self.pick_info["dark"])
        self.n_units_mean.setText("{:,.2f}".format(np.mean(n_units)))
        self.n_units_std.setText("{:,.2f}".format(np.std(n_units)))

    def open_pick_hist(self) -> None:
        """Open pick histograms window with binding kinetics histograms
        and fits."""
        if self.pick_hist_window.plotted:
            self.pick_hist_window.show()
        else:
            message = (
                "Pick info not calculated.\n"
                "Please select circular picks and run 'Calculate info below' "
                "first."
            )
            QtWidgets.QMessageBox.warning(self, "No pick info", message)
            return


class NenaPlotWindow(lib.GenericPlotWindow):
    """Plot NeNA precision."""

    def __init__(self, info_dialog: InfoDialog) -> None:
        super().__init__("Nena Plot", "render")
        self.info_dialog = info_dialog

    def plot(self, nena_result: dict) -> None:
        def draw() -> None:
            style = self.plot_style
            with self.plot_context():
                postprocess.plot_nena(
                    nena_result,
                    self.figure,
                    fill=style.hist_fill,
                    outline=style.hist_outline,
                )

        draw()
        self.redraw = draw
        self.canvas.draw()


class FRCPlotWindow(lib.GenericPlotWindow):
    """Plot FRC resolution."""

    def __init__(self, info_dialog: InfoDialog) -> None:
        super().__init__("FRC Plot", "render")
        self.info_dialog = info_dialog

    def plot(self, frc_result: dict) -> None:
        def draw() -> None:
            with self.plot_context():
                postprocess.plot_frc(frc_result, self.figure)

        draw()
        self.redraw = draw
        self.canvas.draw()


class DecorrelationPlotWindow(lib.GenericPlotWindow):
    """Plot the decorrelation resolution, see
    ``postprocess.plot_decorrelation``."""

    def __init__(self, info_dialog: InfoDialog) -> None:
        super().__init__("Decorrelation Plot", "render")
        self.info_dialog = info_dialog
        self.resize(1000, 500)

    def plot(self, decorrelation_result: dict) -> None:
        def draw() -> None:
            with self.plot_context():
                postprocess.plot_decorrelation(
                    decorrelation_result, self.figure
                )

        draw()
        self.redraw = draw
        self.canvas.draw()


class FRCRoisWindow(QtWidgets.QWidget):
    """Review the FRC resolutions calculated in several ROIs.

    Lists the ROIs with their resolutions; unticking an ROI excludes it
    from the mean and standard deviation. The overview shows where the
    ROIs lie in the image (used: green, excluded: gray, selected: red)
    and the lower plot shows the FRC curve of the selected ROI.
    Left-clicking an ROI in the overview selects it; right-clicking it
    ticks or unticks it without changing the selection.
    """

    COLUMNS = ["Use", "ROI", "x (µm)", "y (µm)", "Locs", "FRC (nm)"]

    def __init__(
        self,
        info_dialog: InfoDialog,
        locs: pd.DataFrame,
        viewport: tuple[tuple[float, float], tuple[float, float]],
        result: dict,
    ) -> None:
        super().__init__()
        self.info_dialog = info_dialog
        self.locs = locs
        self.result = result
        self.setWindowTitle("FRC in ROIs")
        this_directory = os.path.dirname(os.path.realpath(__file__))
        icon_path = os.path.join(this_directory, "icons", "render.ico")
        self.setWindowIcon(QtGui.QIcon(icon_path))
        self.resize(1100, 700)
        resolutions = result["resolutions"]
        # ROIs without a 1/7 crossing cannot enter the statistics
        self.used = np.isfinite(resolutions)

        layout = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        layout.addLayout(left, 2)
        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        left.addWidget(self.summary)
        self.table = QtWidgets.QTableWidget(
            len(resolutions), len(self.COLUMNS)
        )
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        to_um = 1e-3  # nm to um
        for row, (((y0, x0), (y1, x1)), n, res) in enumerate(
            zip(result["rois"], result["n_locs"], resolutions)
        ):
            use = QtWidgets.QTableWidgetItem()
            if np.isfinite(res):
                use.setFlags(
                    QtCore.Qt.ItemFlag.ItemIsUserCheckable
                    | QtCore.Qt.ItemFlag.ItemIsEnabled
                    | QtCore.Qt.ItemFlag.ItemIsSelectable
                )
                use.setCheckState(QtCore.Qt.CheckState.Checked)
            else:
                use.setFlags(QtCore.Qt.ItemFlag.ItemIsSelectable)
                use.setToolTip("No 1/7 crossing, cannot be used.")
            self.table.setItem(row, 0, use)
            values = [
                f"{row + 1}",
                f"{0.5 * (x0 + x1) * to_um:.1f}",
                f"{0.5 * (y0 + y1) * to_um:.1f}",
                f"{n:,}",
                f"{res:.2f}" if np.isfinite(res) else "n/a",
            ]
            for col, value in enumerate(values, start=1):
                item = QtWidgets.QTableWidgetItem(value)
                item.setTextAlignment(
                    QtCore.Qt.AlignmentFlag.AlignRight
                    | QtCore.Qt.AlignmentFlag.AlignVCenter
                )
                self.table.setItem(row, col, item)
        self.table.resizeColumnsToContents()
        self.table.itemChanged.connect(self.on_item_changed)
        self.table.itemSelectionChanged.connect(self.update_plots)
        left.addWidget(self.table)
        export_button = QtWidgets.QPushButton("Export table")
        export_button.setToolTip("Save the per-ROI results as .csv.")
        export_button.clicked.connect(self.export)
        left.addWidget(export_button)

        right = QtWidgets.QVBoxLayout()
        layout.addLayout(right, 3)
        self.figure = plt.Figure(constrained_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.mpl_connect("button_press_event", self.on_click)
        right.addWidget(self.canvas)
        right.addWidget(NavigationToolbar2QT(self.canvas, self))

        # overview image of the whole image, rendered once
        (y_min, x_min), (y_max, x_max) = viewport
        x = locs["x"].to_numpy()
        y = locs["y"].to_numpy()
        in_view = (x > x_min) & (x < x_max) & (y > y_min) & (y < y_max)
        n_bins = 500
        aspect = (y_max - y_min) / (x_max - x_min)
        bins = (
            max(int(n_bins * min(aspect, 1)), 1),
            max(int(n_bins / max(aspect, 1)), 1),
        )
        self.overview, _, _ = np.histogram2d(
            y[in_view],
            x[in_view],
            bins=bins,
            range=((y_min, y_max), (x_min, x_max)),
        )
        # axes in um, origin top-left as in the Render window
        self.extent = (
            x_min * to_um,
            x_max * to_um,
            y_max * to_um,
            y_min * to_um,
        )
        self.update_summary()
        self.table.selectRow(0)
        self.update_plots()

    def on_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if item.column() != 0:
            return
        self.used[item.row()] = (
            item.checkState() == QtCore.Qt.CheckState.Checked
        )
        self.update_summary()
        self.update_plots()

    def selected_row(self) -> int | None:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else None

    def update_summary(self) -> None:
        """Update the mean and standard deviation of the used ROIs."""
        resolutions = self.result["resolutions"][self.used]
        n_total = len(self.result["resolutions"])
        if len(resolutions) == 0:
            text = "-"
            self.summary.setText(
                f"No ROI used (0 of {n_total}). Tick ROIs in the table."
            )
        else:
            mean = np.mean(resolutions)
            # sample standard deviation; undefined for a single ROI
            std = np.std(resolutions, ddof=1) if len(resolutions) > 1 else 0
            text = f"{mean:.2f} ± {std:.2f} nm"
            self.summary.setText(
                f"<b>FRC resolution: {text}</b> (mean ± std)<br>"
                f"median {np.median(resolutions):.2f} nm, "
                f"{len(resolutions)} of {n_total} ROIs used, "
                "bin size "
                f"{self.result['bin_size']:.2f} nm"
            )
        # the Info dialog shows the ROIs of the selected channel only
        dialog = self.info_dialog
        channel = dialog.selected_channel()
        view_locs = dialog.window.view.locs
        if channel is not None and view_locs[channel] is self.locs:
            dialog.frc_rois_resolution.setText(text)

    def update_plots(self) -> None:
        """Redraw the ROI overview and the selected ROI's FRC curve."""
        # keep the zoom of the overview, e.g., while ticking ROIs
        limits = None
        if self.figure.axes:
            old_map = self.figure.axes[0]
            limits = old_map.get_xlim(), old_map.get_ylim()
        self.figure.clear()
        ax_map, ax_frc = self.figure.subplots(2, 1, height_ratios=[3, 2])
        ax_map.imshow(
            np.log1p(self.overview),
            cmap="gray",
            extent=self.extent,
            interpolation="nearest",
        )
        selected = self.selected_row()
        to_um = 1e-3  # nm to um
        for k, ((y0, x0), (y1, x1)) in enumerate(self.result["rois"]):
            if k == selected:
                color, width = "red", 2.0
            elif self.used[k]:
                color, width = "lime", 1.0
            else:
                color, width = "gray", 1.0
            ax_map.add_patch(
                Rectangle(
                    (x0 * to_um, y0 * to_um),
                    (x1 - x0) * to_um,
                    (y1 - y0) * to_um,
                    fill=False,
                    edgecolor=color,
                    linewidth=width,
                )
            )
        ax_map.set_xlabel("x (µm)")
        ax_map.set_ylabel("y (µm)")
        ax_map.set_title("ROIs (left-click: select, right-click: use)")
        ax_map.grid(False)
        if limits is not None:
            ax_map.set_xlim(limits[0])
            ax_map.set_ylim(limits[1])

        if selected is not None:
            frc_result = self.result["frc_results"][selected]
            q = frc_result["frequencies"]
            ax_frc.plot(
                q,
                frc_result["frc_curve"],
                color="gray",
                alpha=0.5,
                label="FRC curve",
            )
            ax_frc.plot(q, frc_result["frc_curve_smooth"], label="Smoothed")
            ax_frc.axhline(
                1 / 7,
                color="black",
                linewidth=1.0,
                linestyle="--",
                label="1/7 threshold",
            )
            res = frc_result["resolution"]
            res_text = "n/a" if res is None else f"{res:.2f} nm"
            ax_frc.set_title(f"ROI {selected + 1}: {res_text}")
            ax_frc.legend()
        ax_frc.set_xlabel("Spatial frequency (nm⁻¹)")
        ax_frc.set_ylabel("FRC")
        self.canvas.draw()

    def on_click(self, event) -> None:
        """Select (left-click) or tick/untick (right-click) the ROI
        under a click in the overview."""
        if event.inaxes is None or event.inaxes is not self.figure.axes[0]:
            return
        if self.canvas.toolbar is not None and self.canvas.toolbar.mode:
            return  # zooming or panning
        to_nm = 1000  # um to nm
        x, y = event.xdata * to_nm, event.ydata * to_nm
        for k, ((y0, x0), (y1, x1)) in enumerate(self.result["rois"]):
            if x0 <= x < x1 and y0 <= y < y1:
                if event.button == MouseButton.RIGHT:
                    self.toggle_used(k)
                else:
                    self.table.selectRow(k)
                return

    def toggle_used(self, row: int) -> None:
        """Tick or untick an ROI; the selection stays as it is.

        ROIs without a 1/7 crossing cannot be ticked.
        """
        item = self.table.item(row, 0)
        if not item.flags() & QtCore.Qt.ItemFlag.ItemIsUserCheckable:
            return
        checked = item.checkState() == QtCore.Qt.CheckState.Checked
        # on_item_changed updates the summary and the plots
        item.setCheckState(
            QtCore.Qt.CheckState.Unchecked
            if checked
            else QtCore.Qt.CheckState.Checked
        )

    def export(self) -> None:
        """Save the per-ROI results as .csv."""
        path, ext = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export FRC ROIs", "frc_rois.csv", filter="*.csv"
        )
        if not path:
            return
        to_um = 1e-3  # nm to um
        rois = np.array(self.result["rois"])  # (n, 2, 2): (min, max) x (y, x)
        pd.DataFrame(
            {
                "roi": np.arange(1, len(rois) + 1),
                "x_min_um": rois[:, 0, 1] * to_um,
                "y_min_um": rois[:, 0, 0] * to_um,
                "x_max_um": rois[:, 1, 1] * to_um,
                "y_max_um": rois[:, 1, 0] * to_um,
                "n_locs": self.result["n_locs"],
                "resolution_nm": self.result["resolutions"],
                "used": self.used,
            }
        ).to_csv(path, index=False)


class ZoomableLabel(QtWidgets.QLabel):
    """QLabel that supports zooming via mouse wheel and panning via
    mouse drag. The widget size stays fixed; zooming reveals more
    detail by cropping into the full-resolution source pixmap.

    Labels can be linked so that zoom/pan manipulations on one are
    applied to all linked labels simultaneously."""

    def __init__(self, display_size: int = 300) -> None:
        super().__init__()
        self._display_size = display_size
        self._source_pixmap = None
        self._title = ""
        self._interactive = True
        self._zoom = 1.0
        self._center_x = 0.5  # normalized 0..1
        self._center_y = 0.5
        self._drag_start = None
        self._linked: list[ZoomableLabel] = []
        self.setFixedSize(display_size, display_size)
        self.setMouseTracking(False)

    def link(self, other: "ZoomableLabel") -> None:
        """Link two labels so they share zoom/pan state."""
        if other not in self._linked:
            self._linked.append(other)
        if self not in other._linked:
            other._linked.append(self)

    def setPixmap(self, pixmap: QtGui.QPixmap, title: str = "") -> None:
        self._source_pixmap = pixmap
        self._title = title
        # adopt current view from linked siblings if any are zoomed
        for sibling in self._linked:
            if sibling._source_pixmap is not None:
                self._zoom = sibling._zoom
                self._center_x = sibling._center_x
                self._center_y = sibling._center_y
                break
        else:
            self._zoom = 1.0
            self._center_x = 0.5
            self._center_y = 0.5
        self._update_display()

    def _sync_linked(self) -> None:
        """Propagate current zoom/pan state to all linked labels."""
        for sibling in self._linked:
            if sibling._source_pixmap is not None:
                sibling._zoom = self._zoom
                sibling._center_x = self._center_x
                sibling._center_y = self._center_y
                sibling._update_display()

    def _update_display(self) -> None:
        if self._source_pixmap is None:
            return
        pw = self._source_pixmap.width()
        ph = self._source_pixmap.height()
        # visible fraction of the source
        vw = pw / self._zoom
        vh = ph / self._zoom
        # top-left corner, clamped
        x0 = self._center_x * pw - vw / 2
        y0 = self._center_y * ph - vh / 2
        x0 = max(0, min(x0, pw - vw))
        y0 = max(0, min(y0, ph - vh))
        crop = self._source_pixmap.copy(int(x0), int(y0), int(vw), int(vh))
        scaled = crop.scaled(
            self._display_size,
            self._display_size,
            QtCore.Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            QtCore.Qt.TransformationMode.SmoothTransformation,
        )
        if self._title:
            painter = QtGui.QPainter(scaled)
            painter.setPen(QtGui.QPen(QtCore.Qt.GlobalColor.white))
            painter.setFont(QtGui.QFont("Arial", 15))
            painter.drawText(10, 20, self._title)
            painter.end()
        super().setPixmap(scaled)

    def wheelEvent(self, event) -> None:
        if self._source_pixmap is None or not self._interactive:
            return
        modifiers = QtWidgets.QApplication.keyboardModifiers()
        if modifiers != QtCore.Qt.KeyboardModifier.ControlModifier:
            return
        delta = event.angleDelta().y()
        factor = 1.15 if delta > 0 else 1 / 1.15
        new_zoom = self._zoom * factor
        new_zoom = max(1.0, min(new_zoom, 20.0))
        # zoom towards cursor position
        pos = event.position()
        rel_x = pos.x() / self._display_size
        rel_y = pos.y() / self._display_size
        # shift center towards cursor
        self._center_x += (rel_x - 0.5) * (1 / self._zoom - 1 / new_zoom)
        self._center_y += (rel_y - 0.5) * (1 / self._zoom - 1 / new_zoom)
        self._center_x = max(0.0, min(1.0, self._center_x))
        self._center_y = max(0.0, min(1.0, self._center_y))
        self._zoom = new_zoom
        self._update_display()
        self._sync_linked()

    def mousePressEvent(self, event) -> None:
        if not self._interactive:
            return
        # pan with the right button, or Ctrl (Cmd on macOS) + left
        if event.button() == QtCore.Qt.MouseButton.RightButton or (
            event.button() == QtCore.Qt.MouseButton.LeftButton
            and event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier
        ):
            self._drag_start = event.position()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_start is not None and self._source_pixmap is not None:
            pos = event.position()
            dx = (self._drag_start.x() - pos.x()) / self._display_size
            dy = (self._drag_start.y() - pos.y()) / self._display_size
            self._center_x += dx / self._zoom
            self._center_y += dy / self._zoom
            self._center_x = max(0.0, min(1.0, self._center_x))
            self._center_y = max(0.0, min(1.0, self._center_y))
            self._drag_start = pos
            self._update_display()
            self._sync_linked()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() in (
            QtCore.Qt.MouseButton.RightButton,
            QtCore.Qt.MouseButton.LeftButton,
        ):
            self._drag_start = None

    def mouseDoubleClickEvent(self, event) -> None:
        """Reset zoom on double click."""
        if not self._interactive:
            return
        self._zoom = 1.0
        self._center_x = 0.5
        self._center_y = 0.5
        self._update_display()
        self._sync_linked()


class MaskSettingsDialog(lib.Dialog):
    """Mask localizations based on local density.

    ...

    Attributes
    ----------
    cached_blur : int
        0 if image is to be blurred, 1 otherwise.
    cached_oversampling : int
        0 if image is to be redrawn, 1 otherwise.
    cached_thresh : int
        0 if mask is to be calculated, 1 otherwise.
    channel : int
        Channel of localizations that are plotted in the canvas.
    cmap : str
        Colormap used in displaying images, same as in the main window.
    container : QWidget
        Container for all widgets in the scroll area.
    disp_px_size : QSpinBox
        Contains the display pixel size in nm.
    fill_holes : QCheckBox
        If checked, the holes of the computed mask are filled.
    grow : QDoubleSpinBox
        Distance in nm by which the computed mask grows (negative:
        shrinks).
    index_infos : list
        Metadata of ``index_locs``, as ``masking.mask_locs`` returned
        it.
    index_infos_out : list
        Metadata of ``index_locs_out``.
    index_locs : list
        Localizations that were masked; may contain a single or all
        channels.
    index_locs_out : list
        Localizations that were not masked; may contain a single or
        all channels.
    infos : list
        Contains .yaml metadata files for all locs channels loaded when
        starting the dialog.
    H : np.array
        Histogram displaying all localizations loaded; displayed in ax1.
    H_blur : np.array
        Histogram displaying blurred localizations; displayed in ax2.
    H_new : np.array
        Histogram displaying masked localizations; displayed in ax4.
    locs : list
        Contains all localizations loaded when starting the dialog.
    mask : np.array
        Histogram displaying binary mask; displayed in ax3.
    mask_blur : QDoubleSpinBox
        Contains the blur value in nm.
    mask_thresh : QDoubleSpinBox
        Contains the threshold value for masking.
    min_area : QDoubleSpinBox
        Smallest area (um^2) of a region of the computed mask that is
        kept.
    n_largest : QSpinBox
        Number of the largest regions of the computed mask kept; 0
        keeps all.
    paths : list
        Contains paths to all localizations loaded when starting the
        dialog.
    picks_button : QPushButton
        Used for adding the regions of the current mask as polygon
        picks.
    plots : list of QLabel
        Used for displaying the 4 plots (histogram, blurred, mask,
        masked).
    save_all : QCheckBox
        If checked, all channels loaded are masked; otherwise only
        one channel.
    save_button : QPushButton
        Used for saving masked localizations.
    save_mask_button : QPushButton
        Used for saving the current mask as a .npy file.
    window : QMainWindow
        Instance of the main window.
    x_max : float
        Width of the loaded localizations.
    y_max : float
        Height of the loaded localizations.
    """

    DOCS_URL = docs_url("render/menu-tools.html#render-mask-image")

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Generate Mask")
        self.setModal(False)
        self.channel = 0
        self.index_locs = []
        self.index_infos = []
        self.index_locs_out = []
        self.index_infos_out = []

        self.scroll_area = QtWidgets.QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.container = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(self.container)
        self.scroll_area.setWidget(self.container)
        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(self.scroll_area)

        settings_groupbox = QtWidgets.QGroupBox("Settings")
        vbox.addWidget(settings_groupbox)
        settings_grid = QtWidgets.QGridLayout(settings_groupbox)

        disp_label = QtWidgets.QLabel("Display pixel size (nm):")
        disp_label.setToolTip("Mask pixel size in nm.")
        settings_grid.addWidget(disp_label, 0, 0)
        self.disp_px_size = QtWidgets.QDoubleSpinBox()
        self.disp_px_size.setRange(1, 99999)
        self.disp_px_size.setDecimals(1)
        self.disp_px_size.setValue(300)
        self.disp_px_size.setSingleStep(10)
        self.disp_px_size.setKeyboardTracking(False)
        self.disp_px_size.valueChanged.connect(self.update_plots)
        settings_grid.addWidget(self.disp_px_size, 0, 1)

        blur_label = QtWidgets.QLabel("Blur (nm):")
        blur_label.setToolTip("Gaussian \u03c3 for blurring the image.")
        settings_grid.addWidget(blur_label, 0, 2)
        self.mask_blur = QtWidgets.QSpinBox()
        self.mask_blur.setRange(1, 999999)
        self.mask_blur.setValue(500)
        self.mask_blur.setSingleStep(10)
        self.mask_blur.setKeyboardTracking(False)
        self.mask_blur.valueChanged.connect(self.update_plots)
        settings_grid.addWidget(self.mask_blur, 0, 3)

        threshold_layout = QtWidgets.QHBoxLayout()
        settings_grid.addLayout(threshold_layout, 1, 0, 1, 4)
        thresh_label = QtWidgets.QLabel("Threshold:")
        thresh_label.setToolTip(
            "Select threshold for the binary mask.\n'Custom' uses the "
            "manually specified value; other methods are automatic.\n"
            "Threshold ranges from 0 to 1 and is based on the blurred "
            "image."
        )
        threshold_layout.addWidget(thresh_label)
        self.mask_thresh = QtWidgets.QDoubleSpinBox()
        self.mask_thresh.setRange(0, 1)
        self.mask_thresh.setValue(0.5)
        self.mask_thresh.setSingleStep(0.01)
        self.mask_thresh.setDecimals(5)
        self.mask_thresh.setKeyboardTracking(False)
        self.mask_thresh.valueChanged.connect(self.update_plots)
        threshold_layout.addWidget(self.mask_thresh)
        self.thresh_method = QtWidgets.QComboBox()
        self.thresh_method.addItems(
            [
                "Custom",
                "Isodata",
                "Li",
                "Mean",
                "Minimum",
                "Otsu",
                "Triangle",
                "Yen",
                "Local Gaussian",
                "Local mean",
                "Local median",
            ]
        )
        self.thresh_method.activated.connect(self.update_plots)
        threshold_layout.addWidget(self.thresh_method)
        show_hist_button = QtWidgets.QPushButton("Show histogram")
        show_hist_button.setToolTip(
            "Show histogram of the pixel values in the blurred image"
        )
        show_hist_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        show_hist_button.clicked.connect(self.show_hist)
        threshold_layout.addWidget(show_hist_button)
        threshold_layout.addWidget(lib.HelpButton(self.DOCS_URL))

        # refine the thresholded mask, in this order
        self.fill_holes = QtWidgets.QCheckBox("Fill holes")
        self.fill_holes.setToolTip(
            "Fill the holes of the mask, i.e., the areas it encloses."
        )
        self.fill_holes.toggled.connect(self.mask_image)
        settings_grid.addWidget(self.fill_holes, 2, 0, 1, 2)
        min_area_label = QtWidgets.QLabel("Min. area (\u00b5m\u00b2):")
        min_area_label.setToolTip(
            "Remove the regions of the mask smaller than this, e.g.,\n"
            "specks of background. Regions touching at an edge or a\n"
            "corner are one region."
        )
        settings_grid.addWidget(min_area_label, 2, 2)
        self.min_area = QtWidgets.QDoubleSpinBox()
        self.min_area.setRange(0, 1e6)
        self.min_area.setDecimals(2)
        self.min_area.setSingleStep(1)
        self.min_area.setKeyboardTracking(False)
        self.min_area.valueChanged.connect(self.mask_image)
        settings_grid.addWidget(self.min_area, 2, 3)
        n_largest_label = QtWidgets.QLabel("Keep largest regions:")
        n_largest_label.setToolTip(
            "Keep only this number of the largest regions of the mask,\n"
            "e.g., 1 for the largest cell. 'All' keeps all regions."
        )
        settings_grid.addWidget(n_largest_label, 3, 0)
        self.n_largest = QtWidgets.QSpinBox()
        self.n_largest.setRange(0, 9999)
        self.n_largest.setSpecialValueText("All")
        self.n_largest.setKeyboardTracking(False)
        self.n_largest.valueChanged.connect(self.mask_image)
        settings_grid.addWidget(self.n_largest, 3, 1)
        grow_label = QtWidgets.QLabel("Grow / shrink (nm):")
        grow_label.setToolTip(
            "Grow the mask by this distance in all directions, or\n"
            "shrink it for a negative value, e.g., to stay away from the\n"
            "edges of the cells. The image border is not an edge.\n"
            "Applied after the options to the left and above."
        )
        settings_grid.addWidget(grow_label, 3, 2)
        self.grow = QtWidgets.QDoubleSpinBox()
        self.grow.setRange(-1e5, 1e5)
        self.grow.setDecimals(0)
        self.grow.setSingleStep(100)
        self.grow.setKeyboardTracking(False)
        self.grow.valueChanged.connect(self.mask_image)
        settings_grid.addWidget(self.grow, 3, 3)

        display_groupbox = QtWidgets.QGroupBox("Display")
        display_groupbox.setToolTip(
            "The images can be zoomed in/out (Ctrl/Cmd + scrolling)\n"
            "and panned (mouse right click).\n"
            "Double clicking resets the zoom."
        )
        vbox.addWidget(display_groupbox)
        self.display_layout = QtWidgets.QGridLayout(display_groupbox)
        self.plots = [ZoomableLabel(300) for _ in range(3)]
        for plot in self.plots:
            plot.setToolTip(
                "The images can be zoomed in/out (Ctrl/Cmd + scrolling)\n"
                "and panned (mouse right click).\n"
                "Double clicking resets the zoom."
            )
        self.display_layout.addWidget(self.plots[0], 0, 0)
        self.display_layout.addWidget(self.plots[1], 0, 1)
        self.display_layout.addWidget(self.plots[2], 1, 0)
        # link all plots so zoom/pan is synchronized
        self.plots[0].link(self.plots[1])
        self.plots[0].link(self.plots[2])
        self.plots[1].link(self.plots[2])

        mask_groupbox = QtWidgets.QGroupBox("Mask")
        vbox.addWidget(mask_groupbox)
        mask_grid = QtWidgets.QGridLayout(mask_groupbox)
        self.save_all = QtWidgets.QCheckBox("Mask all channels")
        self.save_all.setToolTip("Mask all loaded channels?")
        self.save_all.setChecked(False)
        mask_grid.addWidget(self.save_all, 0, 0)

        load_mask_button = QtWidgets.QPushButton("Load Mask")
        load_mask_button.setToolTip(
            "Load a previously saved mask (.npy file)."
        )
        load_mask_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        load_mask_button.clicked.connect(self.load_mask)
        mask_grid.addWidget(load_mask_button, 1, 0)

        self.save_mask_button = QtWidgets.QPushButton("Save Mask")
        self.save_mask_button.setToolTip(
            "Save the current mask as a .npy file.\n"
            "Additionally an image file is saved as .png."
        )
        self.save_mask_button.setEnabled(False)
        self.save_mask_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.save_mask_button.clicked.connect(self.save_mask)
        mask_grid.addWidget(self.save_mask_button, 1, 1)

        self.save_blur_button = QtWidgets.QPushButton("Save Blurred")
        self.save_blur_button.setToolTip(
            "Save the blurred image as a .png file."
        )
        self.save_blur_button.setEnabled(False)
        self.save_blur_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.save_blur_button.clicked.connect(self.save_blur)
        mask_grid.addWidget(self.save_blur_button, 1, 2)

        mask_button = QtWidgets.QPushButton("Mask")
        mask_button.setToolTip("Apply the mask to the localizations.")
        mask_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        mask_button.clicked.connect(self.mask_locs)
        mask_grid.addWidget(mask_button, 2, 0)

        self.save_button = QtWidgets.QPushButton("Save localizations")
        self.save_button.setToolTip(
            "Save localization inside and outside the mask."
        )
        self.save_button.setEnabled(False)
        self.save_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.save_button.clicked.connect(self.save_locs)
        mask_grid.addWidget(self.save_button, 2, 1)

        self.picks_button = QtWidgets.QPushButton("Add as polygon picks")
        self.picks_button.setToolTip(
            "Add each region of the mask as a polygon pick, e.g., to\n"
            "analyze each cell separately. The outline is smoothed by\n"
            "up to one pixel of the mask; a hole is joined to the\n"
            "outline by a cut, which adds no area."
        )
        self.picks_button.setEnabled(False)
        self.picks_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.picks_button.clicked.connect(self.add_mask_picks)
        mask_grid.addWidget(self.picks_button, 2, 2)

        self.cached_oversampling = 0
        self.cached_blur = 0
        self.cached_thresh = 0

    @property
    def locs(self) -> list[pd.DataFrame]:
        """The localizations of the main window's channels (always the
        current ones, also after they were moved to disk while idle)."""
        return self.window.view.locs

    def init_dialog(self) -> None:
        """Initialize dialog when called from the main window. Load
        localizations and metadata, updates plots."""
        self.paths = self.window.view.locs_paths
        self.infos = self.window.view.infos
        # which channel to plot
        channel = self.window.view.get_channel("Mask image")
        if channel is None:  # canceled
            return
        self.channel = channel
        self.cmap = self.window.display_settings_dlg.colormap.currentText()
        # the field of view of the channel, in nm
        self.x_max, self.y_max = lib.field_of_view(self.infos[self.channel])
        self.update_plots()

        # adjust the size of the dialog to fit its contents
        hint = self.container.sizeHint()
        lib.adjust_widget_size(self, hint)
        self.show()

    def generate_image(self) -> None:
        """Histogram loaded localizations from a given channel."""
        locs = self.locs[self.channel]
        viewport = ((0, 0), (self.y_max, self.x_max))
        _, H = render.render(
            locs,
            self.infos[self.channel],
            disp_px_size=self.disp_px_size.value(),
            viewport=viewport,
            blur_method=None,
        )
        self.H = H / H.max()
        self.plots[0].setPixmap(
            self.render_to_pixmap(self.H),
            title="Histogrammed localizations",
        )

    def blur_image(self) -> None:
        """Blur localizations using a Gaussian filter."""
        blur_px = self.mask_blur.value() / self.disp_px_size.value()
        H_blur = gaussian_filter(self.H, sigma=blur_px)
        self.H_blur = H_blur / np.max(H_blur)
        self.save_blur_button.setEnabled(True)
        self.plots[1].setPixmap(
            self.render_to_pixmap(self.H_blur),
            title="Blur",
        )

    def last_used_directory(self) -> str:
        """Return the last used directory, i.e., the one stored in the
        user settings (window's pwd attribute). Falls back to the
        directory of the loaded localizations."""
        pwd = getattr(self.window, "pwd", [])
        if pwd:
            return pwd if os.path.isdir(pwd) else os.path.dirname(pwd)
        return os.path.dirname(self.paths[0])

    def save_mask(self) -> None:
        """Save binary mask to .npy and .png formats."""
        file_name = os.path.basename(self.paths[0])
        base, ext = os.path.splitext(file_name)
        name_mask = os.path.join(self.last_used_directory(), base + "_mask")
        path, ext = lib.get_save_filename_ext_dialog(
            self, "Save mask to", name_mask, filter="*.npy", check_ext=".png"
        )
        if path:
            np.save(path, self.mask)
            png_path = os.path.splitext(path)[0] + ".png"
            pixmap = self.plots[2]._source_pixmap
            if pixmap:
                pixmap.save(png_path)

    def save_blur(self) -> None:
        """Save blurred image to a .png format."""
        file_name = os.path.basename(self.paths[0])
        base, ext = os.path.splitext(file_name)
        name_blur = os.path.join(self.last_used_directory(), base + "_blur")
        path, ext = lib.get_save_filename_ext_dialog(
            self, "Save blur to", name_blur, filter="*.png"
        )
        if path:
            pixmap = self.plots[1]._source_pixmap
            if pixmap:
                pixmap.save(path)

    def load_mask(self) -> None:
        """Load binary mask from .npy format."""
        # choose which file to load
        path, ext = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load mask",
            directory=self.last_used_directory(),
            filter="*.npy",
        )
        if path:
            self.mask = np.load(path)
            self.plots[2].setPixmap(
                self.render_to_pixmap(self.mask, cmap="Greys_r"),
                title="Mask",
            )
            self.save_button.setEnabled(True)
            self.picks_button.setEnabled(True)

    def add_mask_picks(self) -> None:
        """Add each region of the mask as a polygon pick in the main
        window, see ``masking.mask_to_polygons``."""
        polygons = masking.mask_to_polygons(
            self.mask, field_of_view=(self.x_max, self.y_max)
        )
        if not polygons:
            QtWidgets.QMessageBox.warning(
                self, "Empty mask", "The mask has no regions to pick."
            )
            return
        view = self.window.view
        with view.undo_step("Add mask as picks", picks=True):
            view.add_picks(polygons, "Polygon")
        view.update_pick_info_short()

    def mask_image(self) -> None:
        """Calculate binary mask based on threshold."""
        method = self.thresh_method.currentText()
        if method == "Custom":
            self.mask_thresh.setEnabled(True)
            mask, thresh = masking.mask_image(
                self.H_blur, self.mask_thresh.value()
            )
        else:
            self.mask_thresh.setEnabled(False)
            method_mod = method.lower().replace(" ", "_")
            mask, thresh = masking.mask_image(self.H_blur, method_mod)
            mask = mask.astype(np.int8)
            if not isinstance(thresh, np.ndarray):
                self.mask_thresh.setValue(thresh)
            else:
                self.mask_thresh.setValue(0)
        self.mask = self.refine_mask(mask)
        self.save_mask_button.setEnabled(True)
        self.save_button.setEnabled(True)
        self.picks_button.setEnabled(True)
        n_regions = len(masking.label_components(self.mask)[1])
        self.plots[2].setPixmap(
            self.render_to_pixmap(self.mask, cmap="Greys_r"),
            title=f"Mask ({n_regions} region{'s' * (n_regions != 1)})",
        )

    def refine_mask(self, mask: np.ndarray) -> np.ndarray:
        """Refine a thresholded mask as set: fill its holes, remove the
        small regions, keep the largest ones and grow or shrink it, in
        this order (see ``masking``). Returns the mask in its dtype."""
        dtype = mask.dtype
        pixel_size = self.disp_px_size.value()  # nm
        if self.fill_holes.isChecked():
            mask = masking.fill_holes(mask)
        if self.min_area.value() or self.n_largest.value():
            mask = masking.keep_components(
                mask,
                min_area=self.min_area.value() * 1e6,  # nm^2
                n_largest=self.n_largest.value() or None,
                pixel_size=pixel_size,
            )
        grow = self.grow.value()
        if grow > 0:
            mask = masking.dilate(mask, grow, pixel_size=pixel_size)
        elif grow < 0:
            mask = masking.erode(mask, -grow, pixel_size=pixel_size)
        return mask.astype(dtype, copy=False)

    def update_plots(self) -> None:
        """Plot in all 4 axes: 2D histogram, blurred image, mask and
        masked localizations."""
        if self.cached_oversampling:
            self.cached_oversampling = 0

        if self.cached_blur:
            self.cached_blur = 0

        if self.cached_thresh:
            self.cached_thresh = 0

        if not self.cached_oversampling:
            self.generate_image()
            self.blur_image()
            self.mask_image()
            self.cached_oversampling = 1
            self.cached_blur = 1
            self.cached_thresh = 1

        if not self.cached_blur:
            self.blur_image()
            self.mask_image()
            self.cached_blur = 1
            self.cached_thresh = 1

        if not self.cached_thresh:
            self.mask_image()
            self.cached_thresh = 1

    def mask_locs(self) -> None:
        """Mask localizations from a single or all channels."""
        self.index_locs = []  # locs in the mask
        self.index_infos = []  # and their metadata
        self.index_locs_out = []  # locs outside the mask
        self.index_infos_out = []
        if self.save_all.isChecked():  # all channels
            for channel in range(len(self.locs)):
                self._mask_locs(channel)
        else:  # only the current channel
            self._mask_locs(self.channel)

    def _mask_locs(self, channel: int) -> None:
        """Mask localizations of a channel given a mask."""
        locs_in, info_in, locs_out, info_out = masking.mask_locs(
            self.locs[channel],
            self.infos[channel],
            mask=self.mask,
            # the mask spans the channel it was made from
            field_of_view=(self.x_max, self.y_max),
            mask_info={
                "Display pixel size (nm)": self.disp_px_size.value(),
                "Blur (nm)": self.mask_blur.value(),
                "Threshold": self.mask_thresh.value(),
                "Threshold method": self.thresh_method.currentText(),
                "Fill holes": self.fill_holes.isChecked(),
                "Min. area (um^2)": self.min_area.value(),
                "Largest regions kept": self.n_largest.value() or "all",
                "Grow (nm)": self.grow.value(),
            },
        )
        self.index_locs.append(locs_in)  # locs in the mask
        self.index_infos.append(info_in)
        self.index_locs_out.append(locs_out)  # locs outside the mask
        self.index_infos_out.append(info_out)

        # update masked locs plot if the current channel is masked
        if (
            self.save_all.isChecked()
            and len(self.index_locs) == self.channel + 1
        ) or not self.save_all.isChecked():
            _, self.H_new = render.render(
                self.index_locs[-1],
                self.infos[self.channel],
                disp_px_size=self.disp_px_size.value(),
                viewport=((0, 0), (self.y_max, self.x_max)),
                blur_method=None,
            )
            if len(self.plots) < 4:
                self.plots.append(ZoomableLabel(300))
                self.display_layout.addWidget(self.plots[3], 1, 1)
                for p in self.plots[:3]:
                    p.link(self.plots[3])
            self.plots[3].setPixmap(
                self.render_to_pixmap(self.H_new),
                title="Masked",
            )

    def save_locs(self) -> None:
        """Save masked localizations."""
        if not self.index_locs or not self.index_locs_out:
            QtWidgets.QMessageBox.warning(
                self,
                "No masked localizations",
                "Please apply the mask to the localizations first by clicking "
                "'Mask' before saving.",
            )
            return
        if self.save_all.isChecked():  # save all channels
            suffix_in, ok1 = QtWidgets.QInputDialog.getText(
                self,
                "",
                "Enter suffix for localizations inside the mask",
                QtWidgets.QLineEdit.EchoMode.Normal,
                "_mask_in",
            )
            if ok1:
                suffix_out, ok2 = QtWidgets.QInputDialog.getText(
                    self,
                    "",
                    "Enter suffix for localizations outside the mask",
                    QtWidgets.QLineEdit.EchoMode.Normal,
                    "_mask_out",
                )
                if ok2:
                    for channel in range(len(self.index_locs)):
                        path_in = (
                            os.path.splitext(self.paths[channel])[0]
                            + f"{suffix_in}.hdf5"
                        )
                        path_out = (
                            os.path.splitext(self.paths[channel])[0]
                            + f"{suffix_out}.hdf5"
                        )
                        self._save_locs(channel, path_in, path_out)

        else:  # save only the current channel
            path_in = (
                os.path.splitext(self.paths[self.channel])[0] + "_mask_in.hdf5"
            )
            path_in, ext = lib.get_save_filename_ext_dialog(
                self,
                "Save localizations within mask",
                path_in,
                filter="*.hdf5",
                check_ext=".yaml",
            )
            if path_in:
                path_out = (
                    os.path.splitext(self.paths[self.channel])[0]
                    + "_mask_out.hdf5"
                )
                path_out, ext = lib.get_save_filename_ext_dialog(
                    self,
                    "Save localizations outside of mask",
                    path_out,
                    filter="*.hdf5",
                    check_ext=".yaml",
                )
                if path_out:
                    # only this channel may have been masked
                    index = 0 if len(self.index_locs) == 1 else self.channel
                    self._save_locs(self.channel, path_in, path_out, index)

    def _save_locs(
        self,
        channel: int,
        path_in: str,
        path_out: str,
        index: int | None = None,
    ) -> None:
        """Save masked localizations for a single channel. ``index`` is
        the position of the channel in the masked localizations;
        ``channel`` if None, i.e., when all channels were masked."""
        index = channel if index is None else index
        io.save_locs(path_in, self.index_locs[index], self.index_infos[index])
        io.save_locs(
            path_out, self.index_locs_out[index], self.index_infos_out[index]
        )

    def show_hist(self) -> None:
        """Show histogram of values of the blurred image."""
        self.hist_window = lib.GenericPlotWindow(
            "Blurred image values",
            "render",
        )
        vals = self.H_blur.ravel()
        vals = vals[vals > 0]  # exclude zeroes that skew the image
        threshold = self.mask_thresh.value()

        def draw() -> None:
            window = self.hist_window
            with window.plot_context():
                window.figure.clear()
                ax = window.figure.add_subplot(111)
                ax.set_title("Density of blurred image values")
                bins = lib.calculate_optimal_bins(vals, max_n_bins=1000)
                hist, bins, _ = ax.hist(
                    vals,
                    bins=bins,
                    label="Data",
                    density=True,
                    histtype="stepfilled",
                    **window.plot_style.hist_kwargs(),
                )
                ax.axvline(
                    threshold,
                    0,
                    max(hist),
                    color="r",
                    label="Threshold",
                    linestyle="--",
                )
                ax.set_xlabel("Pixel value (a.u.)")
                ax.set_ylabel("Density")
                ax.legend(loc="best")

        draw()
        self.hist_window.redraw = draw
        self.hist_window.canvas.draw()
        self.hist_window.show()

    def render_to_pixmap(
        self,
        image: FloatArray2D,
        cmap: str = None,
        title: str = "",
    ) -> QtGui.QPixmap:
        """Convert a 2D numpy array to QPixmap for displaying in a
        QLabel.

        Parameters
        ----------
        image : FloatArray2D
            2D array to be converted.
        cmap : str or None, optional
            Colormap to be used. If None, self.cmap is used. Default is
            None.
        title : str, optional
            Title of the image, displayed in the top left corner.
            Default is "".

        Returns
        -------
        pixmap : QtGui.QPixmap
            Converted pixmap.
        """
        image = np.float32(image)
        # adjust contrast and convert to 8 bits
        image -= image.min()
        if image.max() > 0:  # e.g., an empty mask stays black
            image /= image.max()
        image = render.to_8bit(image.astype(np.float32))
        # get colormap and paint the image
        cmap = self.cmap if cmap is None else cmap
        image = render.apply_colormap(image, cmap)
        # create a 4 channel (rgb, alpha) array
        qimage = render.rgb_to_qimage(image)
        pixmap = QtGui.QPixmap.fromImage(qimage)
        return pixmap


class PickToolCircleSettings(QtWidgets.QWidget):
    """Choose parameters for circular picks."""

    def __init__(
        self,
        window: QtWidgets.QMainWindow,
        tools_settings_dialog: ToolsSettingsDialog,
    ) -> None:
        super().__init__()
        self.grid = QtWidgets.QGridLayout(self)
        self.window = window
        diameter_label = QtWidgets.QLabel("Diameter (nm):")
        diameter_label.setToolTip(
            "Diameter of new circular picks. Every pick keeps the\n"
            "diameter it was drawn with."
        )
        self.grid.addWidget(diameter_label, 0, 0)
        self.pick_diameter = QtWidgets.QDoubleSpinBox()
        self.pick_diameter.setRange(0.1, 99999999)
        self.pick_diameter.setValue(100.0)
        self.pick_diameter.setSingleStep(5.0)
        self.pick_diameter.setDecimals(1)
        self.pick_diameter.setKeyboardTracking(False)
        self.pick_diameter.valueChanged.connect(
            tools_settings_dialog.on_pick_dimension_changed
        )
        self.grid.addWidget(self.pick_diameter, 0, 1)
        self.apply_to_all = QtWidgets.QPushButton("Apply to all")
        self.apply_to_all.setToolTip("Give all circular picks this diameter.")
        self.apply_to_all.clicked.connect(
            lambda: window.view.resize_picks("Circle")
        )
        self.grid.addWidget(self.apply_to_all, 0, 2)
        self.grid.setRowStretch(1, 1)


class PickToolRectangleSettings(QtWidgets.QWidget):
    """Choose parameters for rectangular picks."""

    def __init__(
        self,
        window: QtWidgets.QMainWindow,
        tools_settings_dialog: ToolsSettingsDialog,
    ) -> None:
        super().__init__()
        self.window = window
        self.grid = QtWidgets.QGridLayout(self)
        width_label = QtWidgets.QLabel("Width (nm):")
        width_label.setToolTip(
            "Width of new rectangular picks. Every pick keeps the\n"
            "width it was drawn with."
        )
        self.grid.addWidget(width_label, 0, 0)
        self.pick_width = QtWidgets.QDoubleSpinBox()
        self.pick_width.setRange(0.1, 99999999.0)
        self.pick_width.setValue(100.0)
        self.pick_width.setSingleStep(5.0)
        self.pick_width.setDecimals(1)
        self.pick_width.setKeyboardTracking(False)
        self.pick_width.valueChanged.connect(
            tools_settings_dialog.on_pick_dimension_changed
        )
        self.grid.addWidget(self.pick_width, 0, 1)
        self.apply_to_all = QtWidgets.QPushButton("Apply to all")
        self.apply_to_all.setToolTip("Give all rectangular picks this width.")
        self.apply_to_all.clicked.connect(
            lambda: window.view.resize_picks("Rectangle")
        )
        self.grid.addWidget(self.apply_to_all, 0, 2)
        self.grid.setRowStretch(1, 1)


class PickToolSquareSettings(QtWidgets.QWidget):
    """Choose parameters for square picks."""

    def __init__(
        self,
        window: QtWidgets.QMainWindow,
        tools_settings_dialog: ToolsSettingsDialog,
    ) -> None:
        super().__init__()
        self.window = window
        self.grid = QtWidgets.QGridLayout(self)
        side_label = QtWidgets.QLabel("Side length (nm):")
        side_label.setToolTip(
            "Side length of new square picks. Every pick keeps the\n"
            "side length it was drawn with."
        )
        self.grid.addWidget(side_label, 0, 0)
        self.pick_side_length = QtWidgets.QDoubleSpinBox()
        self.pick_side_length.setRange(0.1, 99999999.0)
        self.pick_side_length.setValue(100.0)
        self.pick_side_length.setSingleStep(5.0)
        self.pick_side_length.setDecimals(1)
        self.pick_side_length.setKeyboardTracking(False)
        self.pick_side_length.valueChanged.connect(
            tools_settings_dialog.on_pick_dimension_changed
        )
        self.grid.addWidget(self.pick_side_length, 0, 1)
        self.apply_to_all = QtWidgets.QPushButton("Apply to all")
        self.apply_to_all.setToolTip("Give all square picks this side length.")
        self.apply_to_all.clicked.connect(
            lambda: window.view.resize_picks("Square")
        )
        self.grid.addWidget(self.apply_to_all, 0, 2)
        self.grid.setRowStretch(1, 1)


class PickToolBrushSettings(QtWidgets.QWidget):
    """Choose parameters for brush picks."""

    def __init__(
        self,
        window: QtWidgets.QMainWindow,
        tools_settings_dialog: ToolsSettingsDialog,
    ) -> None:
        super().__init__()
        self.window = window
        self.grid = QtWidgets.QGridLayout(self)
        width_label = QtWidgets.QLabel("Stroke width (nm):")
        width_label.setToolTip(
            "Width of the next brush stroke.\n\n"
            "Every stroke keeps the width it was painted with, so\n"
            "changing this does not reshape the picks already drawn."
        )
        self.grid.addWidget(width_label, 0, 0)
        self.brush_width = QtWidgets.QDoubleSpinBox()
        self.brush_width.setRange(0.1, 99999999.0)
        self.brush_width.setValue(100.0)
        self.brush_width.setSingleStep(5.0)
        self.brush_width.setDecimals(1)
        self.brush_width.setKeyboardTracking(False)
        # only the cursor depends on it; the drawn strokes do not
        self.brush_width.valueChanged.connect(
            tools_settings_dialog.on_brush_width_changed
        )
        self.grid.addWidget(self.brush_width, 0, 1)
        self.grid.setRowStretch(1, 1)


class MoveChannelsDialog(lib.Dialog):
    """Select the channels dragged together by the Move tool.

    ...

    Attributes
    ----------
    checks : list of QCheckBox
        One checkbox per loaded channel, ticked if the channel is
        dragged.
    """

    DOCS_URL = docs_url("render/tools.html#render-move")

    def __init__(
        self,
        parent: QtWidgets.QWidget | None,
        names: list[str],
        selected: tuple[int, ...],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Channels to move")
        vbox = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        vbox.addLayout(top)
        top.addWidget(lib.HelpButton(self.DOCS_URL))
        top.addWidget(QtWidgets.QLabel("Channels dragged by the Move tool:"))
        top.addStretch()

        # scrollable, as many channels may be loaded (e.g., Exchange-PAINT)
        checks_widget = QtWidgets.QWidget()
        checks_layout = QtWidgets.QVBoxLayout(checks_widget)
        self.checks = []
        for i, name in enumerate(names):
            check = QtWidgets.QCheckBox(name)
            check.setChecked(i in selected)
            check.stateChanged.connect(self._update_ok)
            checks_layout.addWidget(check)
            self.checks.append(check)
        checks_layout.addStretch()
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(checks_widget)
        vbox.addWidget(scroll)

        select_row = QtWidgets.QHBoxLayout()
        vbox.addLayout(select_row)
        all_button = QtWidgets.QPushButton("Select all")
        all_button.clicked.connect(lambda: self._set_all(True))
        select_row.addWidget(all_button)
        none_button = QtWidgets.QPushButton("Deselect all")
        none_button.clicked.connect(lambda: self._set_all(False))
        select_row.addWidget(none_button)

        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )
        vbox.addWidget(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self._update_ok()

    def _set_all(self, checked: bool) -> None:
        """Tick or untick every channel."""
        for check in self.checks:
            check.setChecked(checked)

    def _update_ok(self, *args) -> None:
        """Allow OK only if at least one channel is ticked."""
        ok = self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        ok.setEnabled(bool(self.selected()))

    def selected(self) -> tuple[int, ...]:
        """Indices of the ticked channels."""
        return tuple(i for i, c in enumerate(self.checks) if c.isChecked())

    @staticmethod
    def getChannels(
        parent: QtWidgets.QWidget | None,
        names: list[str],
        selected: tuple[int, ...],
    ) -> tuple[tuple[int, ...], bool]:
        """Open the dialog and return the ticked channels and whether
        the dialog was accepted."""
        dialog = MoveChannelsDialog(parent, names, selected)
        result = dialog.exec()
        return (
            dialog.selected(),
            result == QtWidgets.QDialog.DialogCode.Accepted,
        )


class ToolsSettingsDialog(lib.Dialog):
    """Customize the tools - pick shape and size, annotate, change std
    for picking similar, the channels of the Move tool and how the
    picks, measured points and the Move tool's label are drawn.

    ...

    Attributes
    ----------
    brush_width : QDoubleSpinBox
        Contains the width of the next brush stroke (nm).
    appearance_groupbox : CollapsibleGroupBox
        Holds ``appearance_tabs``, collapsed by default.
    appearance_tabs : QTabWidget
        One tab with the appearance of each tool: ``pick_style``,
        ``measure_style`` and ``move_style``.
    measure_style : OverlayStyleWidget
        Appearance of the points and distances of the Measure tool.
    move_style : OverlayStyleWidget
        Appearance of the Move tool's shift label.
    pick_annotation : QCheckBox
        Tick to display picks' indeces.
    pick_diameter : QDoubleSpinBox
        Contains the diameter of new circular picks (nm).
    pick_shape : QComboBox
        Contains the str with the shape of new picks (circle,
        rectangle, polygon, square, box or brush).
    pick_side_length : QDoubleSpinBox
        Contains the side length of new square picks (nm).
    pick_similar_range : QDoubleSpinBox
        Contains the standard deviation range used by Pick similar.
    pick_style : OverlayStyleWidget
        Appearance of the picks, including the color of a pick being
        drawn.
    pick_width : QDoubleSpinBox
        Contains the width of new rectangular picks (nm).
    point_picks : QCheckBox
        Tick to display circular picks as 3-pixels-wide points.
    """

    DOCS_URL = docs_url("render/picking.html#render-picking")

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Tools Settings")
        self.setModal(False)
        # the sections collapse and the contents scroll, so that the
        # dialog fits on small screens
        self.scroll_area = QtWidgets.QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        container = QtWidgets.QWidget()
        self.vbox = QtWidgets.QVBoxLayout(container)
        self.scroll_area.setWidget(container)
        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(self.scroll_area)
        self._fitted = False  # sized to the contents on the first show

        self.pick_groupbox = lib.CollapsibleGroupBox("Pick")
        self.vbox.addWidget(self.pick_groupbox)
        pick_grid = QtWidgets.QGridLayout(self.pick_groupbox.content)

        first_row = QtWidgets.QHBoxLayout()
        pick_grid.addLayout(first_row, 0, 0, 1, 2)
        first_row.addWidget(lib.HelpButton(self.DOCS_URL))
        shape_label = QtWidgets.QLabel("Shape:")
        shape_label.setToolTip("Select the shape of the pick tool.")
        first_row.addWidget(shape_label)
        self.pick_shape = QtWidgets.QComboBox()
        self.pick_shape.addItems(list(lib.PICK_SHAPES))
        first_row.addWidget(self.pick_shape)
        pick_stack = QtWidgets.QStackedWidget()
        pick_grid.addWidget(pick_stack, 1, 0, 1, 2)
        self.pick_shape.currentIndexChanged.connect(pick_stack.setCurrentIndex)

        # Circle
        self.pick_circle_settings = PickToolCircleSettings(window, self)
        pick_stack.addWidget(self.pick_circle_settings)
        self.pick_diameter = self.pick_circle_settings.pick_diameter

        # Rectangle
        self.pick_rectangle_settings = PickToolRectangleSettings(window, self)
        pick_stack.addWidget(self.pick_rectangle_settings)
        self.pick_width = self.pick_rectangle_settings.pick_width

        # Polygon
        self.pick_polygon_settings = QtWidgets.QWidget()
        pick_stack.addWidget(self.pick_polygon_settings)

        # Square
        self.pick_square_settings = PickToolSquareSettings(window, self)
        pick_stack.addWidget(self.pick_square_settings)
        self.pick_side_length = self.pick_square_settings.pick_side_length

        # Box - drawn by dragging, so each pick carries its own size
        self.pick_box_settings = QtWidgets.QWidget()
        pick_stack.addWidget(self.pick_box_settings)

        # Brush - each stroke keeps the width it was painted with
        self.pick_brush_settings = PickToolBrushSettings(window, self)
        pick_stack.addWidget(self.pick_brush_settings)
        self.brush_width = self.pick_brush_settings.brush_width

        # Pick similar works for all shapes but polygons, so its
        # settings live below the shape-specific pages
        range_label = QtWidgets.QLabel("Pick similar +/- range (std):")
        range_label.setToolTip(
            "Range for picking similar picks in standard deviations.\n\n"
            "Pick similar uses the mean and standard deviation of the\n"
            "number of localizations and their RMSD per pick to select\n"
            "similar picks. For rectangular picks, the RMSD along and\n"
            "across the pick's center axis are used separately."
        )
        pick_grid.addWidget(range_label, 2, 0)
        self.pick_similar_range = QtWidgets.QDoubleSpinBox()
        self.pick_similar_range.setRange(0, 100000)
        self.pick_similar_range.setValue(2)
        self.pick_similar_range.setSingleStep(0.1)
        self.pick_similar_range.setDecimals(2)
        pick_grid.addWidget(self.pick_similar_range, 2, 1)
        self.pick_shape.currentTextChanged.connect(
            lambda shape: self.pick_similar_range.setEnabled(
                shape not in ("Polygon", "Brush")
            )
        )
        self.pick_shape.setToolTip(
            "Shape of new picks; picks of different shapes and sizes\n"
            "can be mixed. Circle and Square are placed with a single\n"
            "click; Rectangle is a band of a fixed width drawn along\n"
            "its center axis; Polygon is drawn vertex by vertex; Box is\n"
            "dragged out to any size; Brush is painted freehand, and\n"
            "overlapping strokes merge into one pick."
        )

        self.pick_annotation = QtWidgets.QCheckBox("Annotate picks")
        self.pick_annotation.setToolTip(
            "Display pick indices in the main window?"
        )
        self.pick_annotation.stateChanged.connect(self.update_scene_with_cache)
        pick_grid.addWidget(self.pick_annotation, 3, 0)

        self.point_picks = QtWidgets.QCheckBox(
            "Display circular picks as points"
        )
        self.point_picks.setToolTip("Display circular picks as points?")
        self.point_picks.stateChanged.connect(self.update_scene_with_cache)
        pick_grid.addWidget(self.point_picks, 4, 0)

        # Move tool - drags the localizations of one or all channels
        self.move_groupbox = lib.CollapsibleGroupBox("Move")
        self.vbox.addWidget(self.move_groupbox)
        move_grid = QtWidgets.QGridLayout(self.move_groupbox.content)
        move_label = QtWidgets.QLabel("Channels:")
        move_label.setToolTip(
            "Channels whose localizations are dragged with the Move tool."
        )
        move_grid.addWidget(move_label, 0, 0)
        # whether each loaded channel is dragged, see move_channels
        self._move_selection = []
        self.move_channels_label = lib.WrappingLabel(max_chars=30)
        move_grid.addWidget(
            self.move_channels_label,
            0,
            1,
            alignment=QtCore.Qt.AlignmentFlag.AlignLeft,
        )
        move_grid.setColumnStretch(1, 1)
        self.move_channels_button = QtWidgets.QPushButton("Select...")
        self.move_channels_button.clicked.connect(self.select_move_channels)
        move_grid.addWidget(self.move_channels_button, 0, 2)
        self.move_channels_button.setToolTip(
            "Select the channels whose localizations are dragged together\n"
            "with the Move tool.\n"
            "Choose Ctrl+G to select the Move tool.\n\n"
            "Dragging changes the x and y coordinates. The canvas (Width\n"
            "and Height in the metadata) is fitted to the localizations\n"
            "so that none is removed when saving, and it is never\n"
            "smaller than the camera image. Dragging beyond the top or\n"
            "left edge translates all channels, picks and measured\n"
            "points by a whole number of camera pixels (in nm); the\n"
            "translation is saved in the metadata."
        )
        self._update_move_channels_label()

        # how the tools are drawn, one tab per tool; collapsed by
        # default to keep the dialog compact
        self.appearance_groupbox = lib.CollapsibleGroupBox(
            "Appearance", expanded=False, summary="Pick · Measure · Move"
        )
        self.vbox.addWidget(self.appearance_groupbox)
        appearance_layout = QtWidgets.QVBoxLayout(
            self.appearance_groupbox.content
        )
        appearance_layout.setContentsMargins(0, 0, 0, 0)
        self.appearance_tabs = QtWidgets.QTabWidget()
        appearance_layout.addWidget(self.appearance_tabs)

        self.pick_style = OverlayStyleWidget(
            (
                "color",
                "line_style",
                "line_width",
                "opacity",
                "fill_opacity",
                "font_size",
                "drawing_color",
                "center_line",
            )
        )
        self.pick_style.changed.connect(self.update_scene_with_cache)
        self.measure_style = OverlayStyleWidget(
            (
                "color",
                "line_style",
                "line_width",
                "opacity",
                "font_size",
                "marker_size",
            ),
            defaults={"font_size": 20},
        )
        self.measure_style.changed.connect(self.on_measure_style_changed)
        # the label showing the shift while dragging
        self.move_style = OverlayStyleWidget(
            ("color", "opacity", "font_size"),
        )
        for name, widget, tooltip in (
            ("Pick", self.pick_style, "Appearance of the picks."),
            (
                "Measure",
                self.measure_style,
                "Appearance of the points and distances of the Measure\n"
                "tool, also in the 3D window.",
            ),
            (
                "Move",
                self.move_style,
                "Appearance of the label showing the shift while dragging\n"
                "with the Move tool.",
            ),
        ):
            page = QtWidgets.QWidget()
            page_layout = QtWidgets.QVBoxLayout(page)
            page_layout.addWidget(widget)
            page_layout.addStretch()
            index = self.appearance_tabs.addTab(page, name)
            self.appearance_tabs.setTabToolTip(index, tooltip)

        # collapsed sections stay at the top
        self.vbox.addStretch()
        lib.remember_expanded_sections(self, "Render", "Tools Settings")
        # resize once the layout has taken the change into account
        for groupbox in (
            self.pick_groupbox,
            self.move_groupbox,
            self.appearance_groupbox,
        ):
            groupbox.expandedChanged.connect(
                lambda _: QtCore.QTimer.singleShot(0, self.fit_to_contents)
            )

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        if not self._fitted:
            self._fitted = True
            self.fit_to_contents()

    def fit_to_contents(self, *args) -> None:
        """Resize the dialog to its contents after a section is expanded
        or collapsed, at most to 85% of the screen height; beyond that,
        the contents scroll."""
        container = self.scroll_area.widget()
        container.adjustSize()
        hint = container.sizeHint()
        # never narrower than the contents, as they do not scroll
        # horizontally; room is kept for the vertical scroll bar (the
        # style's scroll bar extent can be narrower than the bar)
        scrollbar = self.scroll_area.verticalScrollBar().sizeHint().width()
        width = (
            max(hint.width(), container.minimumSizeHint().width())
            + scrollbar
            + 2 * self.scroll_area.frameWidth()
        )
        self.scroll_area.setMinimumWidth(
            max(self.scroll_area.minimumWidth(), width)
        )
        height = hint.height()
        screen = self.screen()
        if screen is not None:
            max_height = int(0.85 * screen.availableGeometry().height())
            height = min(height, max_height)
        self.resize(max(self.width(), width), height)

    def add_move_channel(self) -> None:
        """Add a loaded channel to the Move tool's selection. Only the
        first channel is selected by default."""
        self._move_selection.append(not self._move_selection)
        self._update_move_channels_label()

    def remove_move_channel(self, i: int) -> None:
        """Remove a closed channel from the Move tool's selection; the
        first channel is selected if no other remains selected."""
        del self._move_selection[i]
        if self._move_selection and not any(self._move_selection):
            self._move_selection[0] = True
        self._update_move_channels_label()

    def move_channels(self) -> tuple[int, ...]:
        """The channels dragged by the Move tool."""
        return tuple(i for i, s in enumerate(self._move_selection) if s)

    def set_move_channels(self, channels: tuple[int, ...]) -> None:
        """Select the channels dragged by the Move tool.

        Parameters
        ----------
        channels : tuple of ints
            Indices of the channels to be dragged.
        """
        self._move_selection = [
            i in channels for i in range(len(self._move_selection))
        ]
        self._update_move_channels_label()

    def select_move_channels(self) -> None:
        """Open a dialog for selecting the channels dragged by the Move
        tool."""
        if not self._move_selection:
            return
        names = [os.path.basename(p) for p in self.window.view.locs_paths]
        channels, ok = MoveChannelsDialog.getChannels(
            self, names, self.move_channels()
        )
        if ok:
            self.set_move_channels(channels)

    def _update_move_channels_label(self) -> None:
        """Summarize the Move tool's selection next to its button, with
        the full paths of the selected channels in the tooltip."""
        channels = self.move_channels()
        paths = self.window.view.locs_paths
        names = [os.path.basename(p) for p in paths]
        n_channels = len(self._move_selection)
        if not n_channels:
            text = "No channels loaded"
        elif len(channels) == 1:
            text = names[channels[0]] if channels[0] < len(names) else ""
        elif len(channels) == n_channels:
            text = f"All {n_channels} channels"
        else:
            text = f"{len(channels)} of {n_channels} channels"
        self.move_channels_label.setText(text)
        self.move_channels_label.setToolTip(
            "\n".join(paths[i] for i in channels if i < len(paths))
        )

    def auto_overlay_color(self) -> QtGui.QColor:
        """Automatic color of the tool overlays: yellow on a dark and
        red on a white background."""
        if self.window.dataset_dialog.wbackground.isChecked():
            return QtGui.QColor("red")
        return QtGui.QColor("yellow")

    def pick_overlay_style(self, drawing: bool = False) -> render.OverlayStyle:
        """Appearance of the picks.

        Parameters
        ----------
        drawing : bool, optional
            If True, the appearance of a pick still being drawn (in the
            color chosen for drawing). Default False.

        Returns
        -------
        style : render.OverlayStyle
            The appearance.
        """
        auto_color = self.auto_overlay_color()
        if drawing:
            return self.pick_style.drawing_style(auto_color)
        return self.pick_style.style(auto_color)

    def measure_overlay_style(self) -> render.OverlayStyle:
        """Appearance of the points and distances of the Measure
        tool."""
        return self.measure_style.style(self.auto_overlay_color())

    def move_overlay_style(self) -> render.OverlayStyle:
        """Appearance of the Move tool's shift label."""
        return self.move_style.style(self.auto_overlay_color())

    def overlay_style_settings(self) -> dict:
        """Appearance of the tools, as saved in the user settings."""
        return {
            "Pick": self.pick_style.settings(),
            "Measure": self.measure_style.settings(),
            "Move": self.move_style.settings(),
        }

    def load_overlay_style_settings(self, settings: dict) -> None:
        """Set the appearance of the tools from the user settings, see
        ``overlay_style_settings``; missing or invalid entries keep the
        current appearance."""
        if not isinstance(settings, dict):
            return
        self.pick_style.load_settings(settings.get("Pick"))
        self.measure_style.load_settings(settings.get("Measure"))
        self.move_style.load_settings(settings.get("Move"))

    def on_measure_style_changed(self, *args) -> None:
        """Redraw the measured points in the main and 3D windows."""
        self.update_scene_with_cache()
        window_rot = getattr(self.window, "window_rot", None)
        if window_rot is None or not window_rot.isVisible():
            return
        view_rot = window_rot.view_rot
        if view_rot.locs and getattr(view_rot, "viewport", None):
            view_rot.update_scene(use_cache=True)

    def on_brush_width_changed(self, *args) -> None:
        """Update the cursor to the new brush width.

        Unlike the other pick sizes this does not touch the scene or the
        spatial index: every brush stroke keeps the width it was painted
        with, so the picks already drawn are unaffected.
        """
        self.window.view.update_cursor()

    def on_pick_dimension_changed(self, *args) -> None:
        """Update the cursor to the new size of new picks.

        Like the brush width, this does not touch the picks already
        drawn, each of which keeps its size; see ``View.resize_picks``
        for applying the size to all of them."""
        self.window.view.update_cursor()

    def update_scene_with_cache(self, *args) -> None:
        """Quick (cached) update of the current view when picks
        change."""
        self.window.view.update_scene(use_cache=True)


class CBCDialog(lib.Dialog):
    """Choose the channels and parameters for coordinate-based
    colocalization (CBC, Malkusch et al., 2012).

    The CBC is not symmetric, so the channel whose localizations are
    scored and the partner channel are chosen separately, or all pairs
    of channels are computed in both directions.

    ...

    Attributes
    ----------
    all_pairs : QCheckBox
        If checked, every channel is scored against every other
        channel.
    names : list of QLineEdits
        Short name of each channel, used for the CBC column names
        (``cbc_<name>``).
    partner : QComboBox
        Channel that the localizations are scored against.
    r_max : QDoubleSpinBox
        Maximum radius in nm.
    scored : QComboBox
        Channel whose localizations get the CBC values.
    steps : QSpinBox
        Number of radii up to the maximum radius.
    remove_undefined : QCheckBox
        If checked, localizations without neighbors within the maximum
        radius are removed.
    undefined : QDoubleSpinBox
        CBC given to localizations without neighbors within the maximum
        radius, between -1 and 1.
    use_z : QCheckBox
        If checked, the CBC is computed in 3D. Only enabled if all
        channels involved contain z.

    References
    ----------
    Malkusch, S., Endesfelder, U., Mondry, J. et al. Coordinate-based
    colocalization analysis of single-molecule localization microscopy
    data. Histochem Cell Biol 137, 1-10 (2012).
    https://doi.org/10.1007/s00418-011-0880-5
    """

    DOCS_URL = docs_url("render/analysis.html#render-cbc")

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Coordinate-based colocalization (CBC)")
        view = window.view
        self._has_z = ["z" in locs_.columns for locs_ in view.locs]
        titles = [check.text() for check in window.dataset_dialog.checks]
        vbox = QtWidgets.QVBoxLayout(self)
        grid = QtWidgets.QGridLayout()
        grid.addWidget(lib.HelpButton(self.DOCS_URL), 0, 0)

        # short channel names for the column names
        names_box = QtWidgets.QGroupBox("Channel names")
        names_box.setToolTip(
            "Short name of each channel. The CBC values against a\n"
            "channel are saved in the column cbc_<name>."
        )
        names_grid = QtWidgets.QGridLayout(names_box)
        self.names = []
        for i, (title, path) in enumerate(zip(titles, view.locs_paths)):
            label = QtWidgets.QLabel(title)
            label.setToolTip(path)
            names_grid.addWidget(label, i, 0)
            name = QtWidgets.QLineEdit(view._cbc_names.get(path, ""))
            if not name.text():
                name.setText(os.path.splitext(os.path.basename(title))[0])
            names_grid.addWidget(name, i, 1)
            self.names.append(name)
        grid.addWidget(names_box, 1, 0, 1, 2)

        scored_label = QtWidgets.QLabel("Scored channel:")
        scored_label.setToolTip(
            "Channel whose localizations get the CBC values."
        )
        grid.addWidget(scored_label, 2, 0)
        self.scored = QtWidgets.QComboBox()
        self.scored.addItems(titles)
        grid.addWidget(self.scored, 2, 1)
        partner_label = QtWidgets.QLabel("Partner channel:")
        partner_label.setToolTip(
            "Channel that the localizations are scored against.\n"
            "The CBC is not symmetric: swapping the channels gives\n"
            "different values."
        )
        grid.addWidget(partner_label, 3, 0)
        self.partner = QtWidgets.QComboBox()
        self.partner.addItems(titles)
        self.partner.setCurrentIndex(1)
        grid.addWidget(self.partner, 3, 1)

        self.all_pairs = QtWidgets.QCheckBox(
            "All pairs of channels (both directions)"
        )
        self.all_pairs.setToolTip(
            "Score every channel against every other channel, i.e.,\n"
            "both directions of each pair. Each channel is saved with\n"
            "one CBC column per partner."
        )
        grid.addWidget(self.all_pairs, 4, 0, 1, 2)

        r_label = QtWidgets.QLabel("Max. radius (nm):")
        r_label.setToolTip(
            "Largest radius of the neighbor counts compared and the\n"
            "length scale of the nearest neighbor weighting."
        )
        grid.addWidget(r_label, 5, 0)
        self.r_max = QtWidgets.QDoubleSpinBox()
        self.r_max.setRange(0.1, 1e6)
        self.r_max.setDecimals(1)
        self.r_max.setValue(200.0)
        self.r_max.setSingleStep(10)
        grid.addWidget(self.r_max, 5, 1)
        steps_label = QtWidgets.QLabel("Radius steps:")
        steps_label.setToolTip("Number of radii up to the max. radius.")
        grid.addWidget(steps_label, 6, 0)
        self.steps = QtWidgets.QSpinBox()
        self.steps.setRange(2, 10_000)
        self.steps.setValue(100)
        grid.addWidget(self.steps, 6, 1)
        undefined_label = QtWidgets.QLabel("CBC without neighbors:")
        undefined_label.setToolTip(
            "CBC given to localizations without any partner\n"
            "localization, or without another localization of their\n"
            "own channel, within the max. radius, where the CBC is\n"
            "not defined."
        )
        grid.addWidget(undefined_label, 7, 0)
        self.undefined = QtWidgets.QDoubleSpinBox()
        self.undefined.setRange(-1.0, 1.0)
        self.undefined.setDecimals(2)
        self.undefined.setValue(0.0)
        self.undefined.setSingleStep(0.1)
        grid.addWidget(self.undefined, 7, 1)
        self.remove_undefined = QtWidgets.QCheckBox(
            "Remove localizations without neighbors"
        )
        self.remove_undefined.setToolTip(
            "Remove the localizations where the CBC is not defined\n"
            "(against at least one partner) instead of giving them\n"
            "the value above."
        )
        self.remove_undefined.toggled.connect(
            lambda checked: self.undefined.setEnabled(not checked)
        )
        grid.addWidget(self.remove_undefined, 8, 0, 1, 2)
        self.use_z = QtWidgets.QCheckBox("3D (x, y and z)")
        self.use_z.setToolTip(
            "Compute the CBC in 3D. Requires z in all channels involved."
        )
        self.use_z.setChecked(True)
        grid.addWidget(self.use_z, 9, 0, 1, 2)
        vbox.addLayout(grid)

        self.scored.currentIndexChanged.connect(self.update_widgets)
        self.partner.currentIndexChanged.connect(self.update_widgets)
        self.all_pairs.toggled.connect(self.update_widgets)

        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )
        vbox.addWidget(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.update_widgets()

    def update_widgets(self) -> None:
        """Enable the channel selection and 3D option according to the
        current choice."""
        all_pairs = self.all_pairs.isChecked()
        self.scored.setEnabled(not all_pairs)
        self.partner.setEnabled(not all_pairs)
        has_z = all(self._has_z[i] for i in self.channels())
        self.use_z.setEnabled(has_z)
        if not has_z:
            self.use_z.setChecked(False)

    def channels(self) -> list[int]:
        """Indices of the channels used with the current choice."""
        if self.all_pairs.isChecked():
            return list(range(len(self.names)))
        return [self.scored.currentIndex(), self.partner.currentIndex()]

    def accept(self) -> None:
        if (
            not self.all_pairs.isChecked()
            and self.scored.currentIndex() == self.partner.currentIndex()
        ):
            QtWidgets.QMessageBox.information(
                self, "CBC", "Please choose two different channels."
            )
            return
        # the names that end up in columns must give distinct columns
        if self.all_pairs.isChecked():
            used = self.channels()
        else:
            used = [self.partner.currentIndex()]
        try:
            columns = [
                postprocess._cbc_column(self.names[i].text()) for i in used
            ]
        except ValueError:
            QtWidgets.QMessageBox.information(
                self,
                "CBC",
                "Please give every channel a name containing letters or "
                "digits.",
            )
            return
        if len(set(columns)) < len(columns):
            QtWidgets.QMessageBox.information(
                self,
                "CBC",
                "Please give the channels distinct names; these give the "
                "same column:\n" + ", ".join(sorted(columns)),
            )
            return
        view = self.window.view
        for path, name in zip(view.locs_paths, self.names):
            view._cbc_names[path] = name.text()
        super().accept()

    @staticmethod
    def getParams(
        parent: QtWidgets.QMainWindow,
    ) -> tuple[dict, bool]:
        """Create the dialog and return the requested CBC parameters.
        ``"pairs"`` is None for all pairs of channels, or the (scored
        channel, partner channel) indices."""
        dialog = CBCDialog(parent)
        result = dialog.exec()
        if dialog.all_pairs.isChecked():
            pair = None
        else:
            pair = (
                dialog.scored.currentIndex(),
                dialog.partner.currentIndex(),
            )
        params = {
            "pair": pair,
            "names": [name.text() for name in dialog.names],
            "r_max": dialog.r_max.value(),
            "steps": dialog.steps.value(),
            "undefined": dialog.undefined.value(),
            "remove_undefined": dialog.remove_undefined.isChecked(),
            "use_z": dialog.use_z.isEnabled() and dialog.use_z.isChecked(),
        }
        return params, result == QtWidgets.QDialog.DialogCode.Accepted


#: Statistics of ``Postprocess > Spatial statistics``, by key: the
#: window title, the functions of ``postprocess`` that compute, plot
#: and tabulate them, the documentation, the suffixes of the saved files
#: (the functions, and the summary next to them), the default maximum
#: radius and number of steps, whether the statistic takes several
#: channels at once ("multichannel"; otherwise one channel), whether it
#: offers a partner channel ("partner"), whether it takes the orders of
#: the neighbors and a shortest distance instead of the radii
#: ("neighbors") and, optionally, the size of the plot window ("size")
SPATIAL_STATISTICS = {
    "ripley_h": {
        "title": "Ripley's H function",
        "compute": postprocess.ripley_h,
        "plot": postprocess.plot_ripley_h,
        "tables": postprocess._ripley_h_tables,
        "docs": docs_url("render/analysis.html#render-ripley-h"),
        "suffix": "_ripley_h",
        "summary_suffix": "_regions",
        "r_max": 500.0,
        "steps": 100,
        "multichannel": False,
        "partner": True,
        "neighbors": False,
    },
    "rdf": {
        "title": "Radial distribution function",
        "compute": postprocess.rdf,
        "plot": postprocess.plot_rdf,
        "tables": postprocess._rdf_tables,
        "docs": docs_url("render/analysis.html#render-rdf"),
        "suffix": "_rdf",
        "summary_suffix": "_regions",
        "r_max": 500.0,
        "steps": 50,
        "multichannel": False,
        "partner": True,
        "neighbors": False,
    },
    "nnd": {
        "title": "Nearest neighbor distances",
        "compute": postprocess.nnd_distributions,
        "plot": postprocess.plot_nnd_distributions,
        "tables": postprocess._nnd_tables,
        "docs": docs_url("render/analysis.html#render-nnd-distributions"),
        "suffix": "_nnd",
        "summary_suffix": "_summary",
        "r_max": 200.0,
        "steps": 40,
        "multichannel": True,
        "partner": False,
        "neighbors": False,
    },
    "knn": {
        "title": "Density from k nearest neighbors",
        "compute": postprocess.knn_density,
        "plot": postprocess.plot_knn_density,
        "tables": postprocess._knn_density_tables,
        "docs": docs_url("render/analysis.html#render-knn-density"),
        "suffix": "_knn_density",
        "summary_suffix": "_densities",
        "r_max": None,  # the histograms extend over the distances
        "steps": 50,
        "multichannel": False,
        "partner": False,
        "neighbors": True,
        "size": (1000, 480),
    },
}


class SpatialStatisticDialog(lib.Dialog):
    """Choose the channel, regions and parameters of a spatial
    statistic of ``SPATIAL_STATISTICS``, e.g., Ripley's H function
    (``postprocess.ripley_h``), the radial distribution function
    (``postprocess.rdf``) or the density from the k nearest neighbors
    (``postprocess.knn_density``).

    ...

    Attributes
    ----------
    channel : QComboBox
        Channel whose localizations are analyzed.
    channels : QListWidget
        Checkable channels for a multichannel statistic (e.g., nearest
        neighbor distances), which replace the channel and partner.
    cross_null : QComboBox
        How the envelope is simulated with a partner channel: random
        shifts of the partner or random labels.
    edge_correction : QCheckBox
        If checked, Ripley's isotropic edge correction is applied (for
        the k nearest neighbors, distances beyond the region boundary
        are censored).
    k_max, k_min : QSpinBox
        Highest order of the neighbors, and the lowest order of the
        pooled density.
    partner : QComboBox
        Second channel for the cross function, or none (data None).
    r_max : QDoubleSpinBox
        Maximum radius in nm.
    r_min : QDoubleSpinBox
        Shortest distance to a neighbor used, in nm.
    region : QComboBox
        Regions in which the function is computed: the picks (if any),
        the current view or the whole field of view.
    simulated_z : QComboBox
        z of the simulated points in 3D: uniform over the z range or
        the observed z values, shuffled.
    simulations : QSpinBox
        Number of simulations for the envelope.
    steps : QSpinBox
        Number of radii up to the maximum radius.
    use_z : QCheckBox
        If checked, the function is computed in 3D. Only enabled if the
        channel (and the partner) contain z.
    z_limits : QComboBox
        Whether the regions extend over the z range of their
        localizations or over ``z_min`` to ``z_max`` in 3D.
    z_min, z_max : QDoubleSpinBox
        z range of the regions in nm in 3D, if set manually.
    """

    #: Region choices, in the order of the combo box (picks only when
    #: there are any)
    REGIONS = {
        "picks": "Picks",
        "view": "Current view",
        "fov": "Whole field of view",
    }

    def __init__(self, window: QtWidgets.QMainWindow, statistic: str) -> None:
        super().__init__(window)
        self.window = window
        self.statistic = SPATIAL_STATISTICS[statistic]
        self.setWindowTitle(self.statistic["title"])
        view = window.view
        vbox = QtWidgets.QVBoxLayout(self)
        grid = QtWidgets.QGridLayout()
        grid.addWidget(lib.HelpButton(self.statistic["docs"]), 0, 0)

        channel_label = QtWidgets.QLabel("Channel:")
        grid.addWidget(channel_label, 1, 0)
        self.channel = QtWidgets.QComboBox()
        self.channel.addItems(
            [check.text() for check in window.dataset_dialog.checks]
        )
        grid.addWidget(self.channel, 1, 1)
        partner_label = QtWidgets.QLabel("Partner channel:")
        partner_label.setToolTip(
            "Second channel for the cross function between two\n"
            "channels: positive H (g above 1) where the channels are\n"
            "found together. The channels must be aligned."
        )
        grid.addWidget(partner_label, 2, 0)
        self.partner = QtWidgets.QComboBox()
        self.partner.addItem("None (one channel)", None)
        for i, check in enumerate(window.dataset_dialog.checks):
            self.partner.addItem(check.text(), i)
        grid.addWidget(self.partner, 2, 1)
        self.multichannel = self.statistic["multichannel"]
        self.neighbors = self.statistic["neighbors"]
        channels_label = QtWidgets.QLabel("Channels:")
        channels_label.setToolTip(
            "Channels whose nearest neighbor distances are compared;\n"
            "every ordered pair of them is plotted."
        )
        grid.addWidget(channels_label, 1, 0, 2, 1)
        self.channels_list = QtWidgets.QListWidget()
        for check in window.dataset_dialog.checks:
            item = QtWidgets.QListWidgetItem(check.text())
            item.setFlags(
                item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable
            )
            item.setCheckState(QtCore.Qt.CheckState.Checked)
            self.channels_list.addItem(item)
        self.channels_list.setMaximumHeight(
            self.channels_list.sizeHintForRow(0) * min(len(view.locs_paths), 6)
            + 2 * self.channels_list.frameWidth()
        )
        grid.addWidget(self.channels_list, 1, 1, 2, 1)
        self._hide_unused_channel_widgets(
            channel_label, partner_label, channels_label
        )

        region_label = QtWidgets.QLabel("Regions:")
        region_label.setToolTip(
            "Regions of interest in which the neighbors are searched:\n"
            "the neighbors of each molecule in the same region. The\n"
            "distances of all regions are fitted together."
            if self.neighbors
            else "Regions of interest in which the function is computed.\n"
            "With picks, it is computed in each pick and averaged. The\n"
            "density is the number of localizations divided by the\n"
            "region's area, so the regions should lie within the sample\n"
            "(e.g., the cell): empty parts of a region appear as\n"
            "clustering."
        )
        grid.addWidget(region_label, 3, 0)
        self.region = QtWidgets.QComboBox()
        self._add_regions(len(view._picks))
        grid.addWidget(self.region, 3, 1)
        # random shifts work in rectangles and circles only
        self._picks_shiftable = bool(view._picks) and all(
            region is None
            or region.rectangle is not None
            or region.kind == postprocess._REGION_CIRCLE
            for region in (
                postprocess._pick_region(pick, shape, size)
                for pick, shape, size in zip(
                    view._picks, view._pick_shapes, view._pick_sizes
                )
            )
        )

        r_label = QtWidgets.QLabel(
            "Max. NND (nm):" if self.multichannel else "Max. radius (nm):"
        )
        r_label.setToolTip(
            "Largest nearest neighbor distance in the histograms; longer\n"
            "ones count only in the totals."
            if self.multichannel
            else "Largest radius. It should be well below the size of the\n"
            "regions."
        )
        grid.addWidget(r_label, 4, 0)
        self.r_max = QtWidgets.QDoubleSpinBox()
        self.r_max.setRange(0.1, 1e6)
        self.r_max.setDecimals(1)
        if self.statistic["r_max"] is not None:
            self.r_max.setValue(self.statistic["r_max"])
        self.r_max.setSingleStep(10)
        grid.addWidget(self.r_max, 4, 1)
        steps_label = QtWidgets.QLabel(
            "Bins:" if self.multichannel else "Radius steps:"
        )
        steps_label.setToolTip(
            "Number of histogram bins up to the max. NND."
            if self.multichannel
            else "Number of radius steps up to the max. radius (for the\n"
            "radial distribution function, the number of rings)."
        )
        grid.addWidget(steps_label, 5, 0)
        self.steps = QtWidgets.QSpinBox()
        self.steps.setRange(2, 10_000)
        self.steps.setValue(self.statistic["steps"])
        grid.addWidget(self.steps, 5, 1)
        # the k nearest neighbors replace the radii
        k_max_label = QtWidgets.QLabel("Neighbors (k):")
        k_max_label.setToolTip(
            "Highest order of the neighbors: the density is fitted to\n"
            "the distances to the 1st, 2nd, ..., k-th nearest neighbors."
        )
        grid.addWidget(k_max_label, 6, 0)
        self.k_max = QtWidgets.QSpinBox()
        self.k_max.setRange(1, 100)
        self.k_max.setValue(5)
        grid.addWidget(self.k_max, 6, 1)
        k_min_label = QtWidgets.QLabel("Pooled from k:")
        k_min_label.setToolTip(
            "Lowest order of the pooled density, which is fitted to the\n"
            "neighbors from this order to the highest; e.g., 2 leaves\n"
            "out the nearest neighbors, which are affected the most by\n"
            "molecules counted twice."
        )
        grid.addWidget(k_min_label, 7, 0)
        self.k_min = QtWidgets.QSpinBox()
        self.k_min.setRange(1, self.k_max.value())
        self.k_min.setValue(1)
        grid.addWidget(self.k_min, 7, 1)
        self.k_max.valueChanged.connect(self.k_min.setMaximum)
        r_min_label = QtWidgets.QLabel("Min. distance (nm):")
        r_min_label.setToolTip(
            "Shorter distances to the neighbors are left out and the\n"
            "distributions are fitted to the longer ones, e.g., to\n"
            "ignore molecules counted twice."
        )
        grid.addWidget(r_min_label, 8, 0)
        self.r_min = QtWidgets.QDoubleSpinBox()
        self.r_min.setRange(0.0, 1e5)
        self.r_min.setDecimals(1)
        self.r_min.setSingleStep(1)
        grid.addWidget(self.r_min, 8, 1)
        if self.neighbors:
            hidden = [r_label, self.r_max, steps_label, self.steps]
        else:
            hidden = [k_max_label, self.k_max, k_min_label, self.k_min]
            hidden += [r_min_label, self.r_min]
        for widget in hidden:
            widget.hide()
        simulations_label = QtWidgets.QLabel("Simulations:")
        simulations_label.setToolTip(
            "Number of simulations of uniformly random points in the\n"
            "same regions, as many as there are molecules (complete\n"
            "spatial randomness, CSR), for the p-values and the errors\n"
            "of the densities. The smallest p-value is\n"
            "1 / (simulations + 1). 0 skips the simulations."
            if self.neighbors
            else "Number of simulations for the envelope. For one channel,\n"
            "uniformly random points in the same regions, as many as\n"
            "there are localizations (complete spatial randomness,\n"
            "CSR); for two channels, see the envelope. A mean function\n"
            "outside the envelope is significant at the pointwise\n"
            "level 2 / (simulations + 1). 0 skips the simulations."
        )
        grid.addWidget(simulations_label, 9, 0)
        self.simulations = QtWidgets.QSpinBox()
        self.simulations.setRange(0, 9_999)
        self.simulations.setValue(99)
        grid.addWidget(self.simulations, 9, 1)
        self.cross_null_label = QtWidgets.QLabel("Envelope:")
        self.cross_null_label.setToolTip(
            "How the two channels are simulated. Random shifts: the\n"
            "partner is shifted at random, wrapping around the region\n"
            "(rotated in circles); each channel keeps its own\n"
            "arrangement, so the envelope shows independent channels.\n"
            "Needs rectangular or circular regions. Random labels: the\n"
            "channel of each localization is shuffled; the envelope\n"
            "shows two channels with the same distribution, so a\n"
            "channel clustered more strongly than the other also\n"
            "falls outside of it."
        )
        grid.addWidget(self.cross_null_label, 10, 0)
        self.cross_null = QtWidgets.QComboBox()
        self.cross_null.addItem("Random shifts (independence)", "shift")
        self.cross_null.addItem("Random labels (same distribution)", "labels")
        grid.addWidget(self.cross_null, 10, 1)
        self.edge_correction = QtWidgets.QCheckBox("Edge correction")
        self.edge_correction.setToolTip(
            "Neighbors outside the region are not seen: a distance\n"
            "longer than that to the region boundary is used only as\n"
            "lying beyond the boundary (censored)."
            if self.neighbors
            else "Ripley's isotropic edge correction: weight each pair by\n"
            "the inverse of the fraction of the circle around the\n"
            "localization that lies inside the region, since the\n"
            "neighbors outside of it are not seen."
        )
        self.edge_correction.setChecked(True)
        grid.addWidget(self.edge_correction, 11, 0, 1, 2)
        # NNDs are compared with simulations in the same regions instead
        self.edge_correction.setVisible(not self.multichannel)

        # 3D
        self.use_z = QtWidgets.QCheckBox("3D (x, y and z)")
        self.use_z.setToolTip(
            "Measure the distances in 3D. Requires z. The densities\n"
            "are then per volume."
            if self.neighbors
            else "Compute the function in 3D. Requires z. 3D samples are\n"
            "usually thin, so keep the max. radius below about a third\n"
            "of the z range: larger spheres mostly reach the top or\n"
            "bottom of the region and the function gets noisy."
        )
        grid.addWidget(self.use_z, 12, 0, 1, 2)
        self.z_limits_label = QtWidgets.QLabel("z range:")
        self.z_limits_label.setToolTip(
            "z range over which the regions extend. The volume, and\n"
            "thus the density, depends on it."
        )
        grid.addWidget(self.z_limits_label, 13, 0)
        self.z_limits = QtWidgets.QComboBox()
        self.z_limits.addItem("Localizations in each region", "data")
        self.z_limits.addItem("Manual", "manual")
        grid.addWidget(self.z_limits, 13, 1)
        self.z_min_label = QtWidgets.QLabel("z min / max (nm):")
        grid.addWidget(self.z_min_label, 14, 0)
        z_box = QtWidgets.QHBoxLayout()
        self.z_min = QtWidgets.QDoubleSpinBox()
        self.z_max = QtWidgets.QDoubleSpinBox()
        for spin in (self.z_min, self.z_max):
            spin.setRange(-1e5, 1e5)
            spin.setDecimals(0)
            spin.setSingleStep(50)
            z_box.addWidget(spin)
        self.z_min.setToolTip("Bottom of the regions; lower z is ignored.")
        self.z_max.setToolTip("Top of the regions; higher z is ignored.")
        grid.addLayout(z_box, 14, 1)
        self.simulated_z_label = QtWidgets.QLabel("Simulated z:")
        self.simulated_z_label.setToolTip(
            "z of the simulated points. Uniform: complete spatial\n"
            "randomness in 3D; an uneven z distribution of the\n"
            "localizations (e.g., detection falling off away from\n"
            "focus) appears as clustering. Observed: the z values of\n"
            "the localizations, shuffled; tests for clustering beyond\n"
            "the z distribution, but hides real clustering in z (e.g.,\n"
            "a layer of molecules)."
        )
        grid.addWidget(self.simulated_z_label, 15, 0)
        self.simulated_z = QtWidgets.QComboBox()
        self.simulated_z.addItem("Uniform over the z range", "uniform")
        self.simulated_z.addItem("Observed z values, shuffled", "observed")
        grid.addWidget(self.simulated_z, 15, 1)
        vbox.addLayout(grid)

        self.channel.currentIndexChanged.connect(self.on_channel_changed)
        self.partner.currentIndexChanged.connect(self.on_channel_changed)
        self.channels_list.itemChanged.connect(self.on_channel_changed)
        self.region.currentIndexChanged.connect(self.update_widgets)
        self.use_z.toggled.connect(self.update_widgets)
        self.z_limits.currentIndexChanged.connect(self.update_widgets)
        self.simulations.valueChanged.connect(self.update_widgets)
        self.on_channel_changed()

        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )
        vbox.addWidget(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    def _hide_unused_channel_widgets(
        self,
        channel_label: QtWidgets.QLabel,
        partner_label: QtWidgets.QLabel,
        channels_label: QtWidgets.QLabel,
    ) -> None:
        """Show either the checkable channels (multichannel statistics)
        or the channel and the partner, each only with several channels
        loaded; the partner only for statistics that take one."""
        several = len(self.window.view.locs_paths) >= 2
        if self.multichannel:
            hidden = [channel_label, self.channel, partner_label, self.partner]
            if not several:
                hidden += [channels_label, self.channels_list]
        else:
            hidden = [channels_label, self.channels_list]
            if not several:
                hidden += [channel_label, self.channel]
            if not several or not self.statistic["partner"]:
                hidden += [partner_label, self.partner]
        for widget in hidden:
            widget.hide()

    def _add_regions(self, n_picks: int) -> None:
        """Add the region choices of ``REGIONS``, the picks only if there
        are any (``n_picks``)."""
        for key, text in self.REGIONS.items():
            if key == "picks":
                if not n_picks:
                    continue
                text = f"{text} ({n_picks})"
            self.region.addItem(text, key)

    def channels(self) -> list[int]:
        """Indices of the checked channels (multichannel statistics) or
        of the channel and, if chosen, the partner."""
        if self.multichannel:
            return [
                i
                for i in range(self.channels_list.count())
                if self.channels_list.item(i).checkState()
                == QtCore.Qt.CheckState.Checked
            ]
        partner = self.partner.currentData()
        channel = self.channel.currentIndex()
        return [channel] if partner is None else [channel, partner]

    def on_channel_changed(self) -> None:
        """Allow 3D only for channels with z and set the manual z range
        to that of their localizations."""
        all_locs = [self.window.view.locs[i] for i in self.channels()]
        has_z = bool(all_locs) and all(
            "z" in locs.columns for locs in all_locs
        )
        self.use_z.setEnabled(has_z)
        if not has_z:
            self.use_z.setChecked(False)
        elif sum(len(locs) for locs in all_locs):
            z = np.concatenate([locs["z"].to_numpy() for locs in all_locs])
            self.z_min.setValue(np.floor(z.min()))
            self.z_max.setValue(np.ceil(z.max()))
        self.update_widgets()

    def update_widgets(self) -> None:
        """Show the 3D settings only in 3D, the manual z range only if
        chosen, the simulated z only with simulations of one channel and
        the envelope only with simulations of two channels; offer random
        shifts only in regions that can be shifted."""
        use_z = self.use_z.isChecked()
        manual = self.z_limits.currentData() == "manual"
        simulate = self.simulations.value() > 0
        if self.multichannel:
            cross = len(self.channels()) > 1
        else:
            cross = self.partner.currentData() is not None
        for widget in (self.z_limits_label, self.z_limits):
            widget.setVisible(use_z)
        for widget in (self.z_min_label, self.z_min, self.z_max):
            widget.setVisible(use_z and manual)
        # within a channel, multichannel statistics simulate z, too;
        # the k nearest neighbors are compared with uniform z only
        for widget in (self.simulated_z_label, self.simulated_z):
            widget.setVisible(
                use_z
                and simulate
                and not self.neighbors
                and (self.multichannel or not cross)
            )
        for widget in (self.cross_null_label, self.cross_null):
            widget.setVisible(cross and simulate)
        shiftable = (
            self.region.currentData() != "picks" or self._picks_shiftable
        )
        shift_item = self.cross_null.model().item(0)
        shift_item.setEnabled(shiftable)
        shift_item.setToolTip(
            ""
            if shiftable
            else "Random shifts need rectangular or circular picks."
        )
        if not shiftable:
            self.cross_null.setCurrentIndex(1)
        self.adjustSize()

    def accept(self) -> None:
        if self.multichannel and not self.channels():
            QtWidgets.QMessageBox.information(
                self,
                self.statistic["title"],
                "Please check at least one channel.",
            )
            return
        if (
            not self.multichannel
            and self.partner.currentData() == self.channel.currentIndex()
        ):
            QtWidgets.QMessageBox.information(
                self,
                self.statistic["title"],
                "Please choose a partner channel other than the channel.",
            )
            return
        if (
            self.use_z.isChecked()
            and self.z_limits.currentData() == "manual"
            and not self.z_min.value() < self.z_max.value()
        ):
            QtWidgets.QMessageBox.information(
                self,
                self.statistic["title"],
                "Please choose a z min below the z max.",
            )
            return
        super().accept()

    @staticmethod
    def getParams(
        parent: QtWidgets.QMainWindow,
        statistic: str,
    ) -> tuple[dict, bool]:
        """Create the dialog and return the requested parameters of the
        spatial statistic ``statistic`` (a key of
        ``SPATIAL_STATISTICS``). ``"region"`` is one of the keys of
        ``REGIONS``; ``"partner"`` is the index of the partner channel
        or None; ``"z_range"`` is None unless set manually in 3D."""
        dialog = SpatialStatisticDialog(parent, statistic)
        result = dialog.exec()
        params = {
            "channel": dialog.channel.currentIndex(),
            "region": dialog.region.currentData(),
            "r_max": dialog.r_max.value(),
            "steps": dialog.steps.value(),
            "n_simulations": dialog.simulations.value(),
            "edge_correction": dialog.edge_correction.isChecked(),
            "use_z": dialog.use_z.isChecked(),
            "z_range": None,
            "simulated_z": "uniform",
            "partner": dialog.partner.currentData(),
            "cross_null": dialog.cross_null.currentData(),
            "channels": dialog.channels(),
            "k_max": dialog.k_max.value(),
            "k_min": dialog.k_min.value(),
            "r_min": dialog.r_min.value(),
        }
        if dialog.multichannel or not dialog.statistic["partner"]:
            params["partner"] = None
        if params["use_z"]:
            if dialog.z_limits.currentData() == "manual":
                params["z_range"] = (
                    dialog.z_min.value(),
                    dialog.z_max.value(),
                )
            if params["partner"] is None and not dialog.neighbors:
                # within a channel
                params["simulated_z"] = dialog.simulated_z.currentData()
        return params, result == QtWidgets.QDialog.DialogCode.Accepted


class SpatialStatisticPlotWindow(lib.GenericPlotWindow):
    """Plot a spatial statistic of ``SPATIAL_STATISTICS`` and save it
    as .csv files."""

    def __init__(
        self, result: dict, locs_path: str, title: str, statistic: str
    ) -> None:
        self.statistic = SPATIAL_STATISTICS[statistic]
        super().__init__(f"{self.statistic['title']} - {title}", "render")
        self.result = result
        self.locs_path = locs_path
        if self.statistic["multichannel"]:  # a grid of channel pairs
            n_channels = len(result["names"])
            self.resize(
                min(400 + 300 * n_channels, 1600),
                min(250 + 250 * n_channels, 1200),
            )
        elif "size" in self.statistic:
            self.resize(*self.statistic["size"])
        self.toolbar.addSeparator()
        save_action = self.toolbar.addAction("Save data")
        save_action.setIcon(theme.icon("export-csv"))
        save_action.setToolTip(
            "Save the data and its summary (of each region, pair of\n"
            "channels or order of neighbors) as .csv files."
        )
        save_action.triggered.connect(self.save_data)
        theme.follow_toolbar_style(self.toolbar, save_action)

        def draw() -> None:
            with self.plot_context():
                self.statistic["plot"](self.result, self.figure)

        draw()
        self.redraw = draw
        self.canvas.draw()

    def save_data(self) -> None:
        """Ask for a path and save the data there and its summary next
        to it (e.g., ``_regions.csv``)."""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            f"Save {self.statistic['title']}",
            os.path.splitext(self.locs_path)[0]
            + self.statistic["suffix"]
            + (
                "_cross"
                if self.result.get("cross_null")
                and not self.statistic["multichannel"]
                else ""
            )
            + ".csv",
            filter="*.csv",
        )
        if path:
            self.write_data(path)

    def write_data(self, path: str) -> list[str]:
        """Save the data to ``path`` and its summary (of each region,
        pair of channels or order of neighbors) next to it, e.g.,
        ``<path stem>_regions.csv``; return both paths."""
        curves, summary = self.statistic["tables"](self.result)
        summary_path = (
            os.path.splitext(path)[0]
            + self.statistic["summary_suffix"]
            + ".csv"
        )
        curves.to_csv(path, index=False)
        summary.to_csv(summary_path, index=False)
        return [path, summary_path]


class StitchDialog(lib.Dialog):
    """Choose the tiles, targets and parameters for stitching the
    loaded channels, see ``picasso.stitch``.

    Each channel is one file. Files recorded at the same stage position
    form a tile; the files of a tile are different targets, and the
    tiles of each target are merged into one channel.

    ...

    Attributes
    ----------
    align : list of QCheckBoxes
        Whether each channel is used to match the overlaps.
    cut_seams : QCheckBox
        If checked, each overlap keeps the localizations of one tile.
    initial : QComboBox
        Where the initial tile positions come from: the stage positions
        in the metadata or the current positions of the channels.
    offset_frames : QCheckBox
        If checked, the frames of consecutive tiles are offset.
    orientation : QComboBox
        Orientation of the camera relative to the stage, or automatic.
    search_radius : QDoubleSpinBox
        Search radius in micrometers.
    targets : list of QSpinBoxes
        Target number of each channel.
    tiles : list of QSpinBoxes
        Tile number of each channel.
    use_z : QCheckBox
        If checked, the tiles' z offsets are corrected. Only enabled if
        all channels contain z.
    """

    DOCS_URL = docs_url("render/menu-postprocess.html#render-stitch-tiles")

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Stitch tiles")
        view = window.view
        titles = [check.text() for check in window.dataset_dialog.checks]
        n = len(titles)
        self.stage = stitch.stage_positions(view.infos)
        tiles = stitch.group_tiles(self.stage, n)
        vbox = QtWidgets.QVBoxLayout(self)
        grid = QtWidgets.QGridLayout()
        grid.addWidget(lib.HelpButton(self.DOCS_URL), 0, 0)

        table_box = QtWidgets.QGroupBox("Tiles")
        table_box.setToolTip(
            "Channels with the same tile number were recorded at the\n"
            "same stage position (e.g., several targets) and are\n"
            "aligned together. The tiles of each target are merged\n"
            "into one channel."
        )
        table_layout = QtWidgets.QVBoxLayout(table_box)
        self.table = QtWidgets.QTableWidget(n, 6)
        self.table.setHorizontalHeaderLabels(
            [
                "Channel",
                "Stage x (µm)",
                "Stage y (µm)",
                "Tile",
                "Target",
                "Align",
            ]
        )
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        for column in range(1, 6):
            header.setSectionResizeMode(
                column, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
            )
        stage_tip = (
            "Stage position in µm, by default from the Micro-Manager\n"
            "metadata of the file (XPositionUm and YPositionUm). If you\n"
            "know the positions, e.g., for data acquired with other\n"
            "software, you can enter or correct them here; all channels\n"
            "need one to use the stage positions.\n"
            "Without stage positions, leave these empty and instead\n"
            "move the tiles roughly to their places with the Move tool,\n"
            "then stitch from the current positions."
        )
        headers = {
            1: stage_tip,
            2: stage_tip,
            3: "Tile number; channels recorded at the same stage\n"
            "position share it.",
            4: "Target number; the tiles of each target are merged into\n"
            "one channel. Each tile contains a target at most once.",
            5: "Use the channel to match the overlaps of the tiles.",
        }
        for column, tip in headers.items():
            self.table.horizontalHeaderItem(column).setToolTip(tip)
        self.tiles = []
        self.targets = []
        self.align = []
        for i, (title, path) in enumerate(zip(titles, view.locs_paths)):
            item = QtWidgets.QTableWidgetItem(title)
            item.setToolTip(path)
            item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(i, 0, item)
            for column in (1, 2):
                value = (
                    ""
                    if self.stage is None
                    else f"{self.stage[i, column - 1]:.10g}"
                )
                item = QtWidgets.QTableWidgetItem(value)
                item.setToolTip(stage_tip)
                item.setTextAlignment(
                    QtCore.Qt.AlignmentFlag.AlignRight
                    | QtCore.Qt.AlignmentFlag.AlignVCenter
                )
                self.table.setItem(i, column, item)
            tile = QtWidgets.QSpinBox()
            tile.setRange(1, n)
            tile.setValue(int(tiles[i]) + 1)
            self.table.setCellWidget(i, 3, tile)
            self.tiles.append(tile)
            target = QtWidgets.QSpinBox()
            target.setRange(1, n)
            target.setValue(int(np.sum(tiles[:i] == tiles[i])) + 1)
            self.table.setCellWidget(i, 4, target)
            self.targets.append(target)
            align = QtWidgets.QCheckBox()
            align.setChecked(True)
            cell = QtWidgets.QWidget()
            cell_layout = QtWidgets.QHBoxLayout(cell)
            cell_layout.setContentsMargins(0, 0, 0, 0)
            cell_layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            cell_layout.addWidget(align)
            self.table.setCellWidget(i, 5, cell)
            self.align.append(align)
        self.table.setMinimumWidth(560)
        table_layout.addWidget(self.table)
        grid.addWidget(table_box, 1, 0, 1, 3)

        initial_label = QtWidgets.QLabel("Initial positions:")
        initial_label.setToolTip(
            "Stage positions: as in the table, by default from the\n"
            "Micro-Manager metadata of the files (XPositionUm and\n"
            "YPositionUm). Moves made with the Move tool are undone.\n"
            "Current positions: where the channels are now, e.g.,\n"
            "placed roughly with the Move tool."
        )
        grid.addWidget(initial_label, 2, 0)
        self.initial = QtWidgets.QComboBox()
        self.initial.addItems(["Stage positions", "Current positions"])
        grid.addWidget(self.initial, 2, 1)
        orientation_label = QtWidgets.QLabel("Stage orientation:")
        orientation_tip = (
            "How the stage axes run in the image, which depends on how\n"
            "the camera is mounted: in which direction of the image a\n"
            "tile lies whose stage X (or Y) position is larger. E.g.,\n"
            "'stage X → left, stage Y → up': a tile at a larger stage X\n"
            "lies to the left of its neighbor, one at a larger stage Y\n"
            "above it.\n"
            "Automatic tries all eight and takes the one whose overlaps\n"
            "match best; choose one only if it fails, e.g., when tiles\n"
            "overlap too little or contain too few localizations."
        )
        orientation_label.setToolTip(orientation_tip)
        grid.addWidget(orientation_label, 3, 0)
        self.orientation = QtWidgets.QComboBox()
        self.orientation.addItem("Automatic", "auto")
        for key in stitch.ORIENTATIONS:
            self.orientation.addItem(stitch.describe_orientation(key), key)
        self.orientation.setToolTip(orientation_tip)
        grid.addWidget(self.orientation, 3, 1)
        search_label = QtWidgets.QLabel("Search radius (µm):")
        search_label.setToolTip(
            "How far the true offset of two tiles may be from the one\n"
            "given by the initial positions."
        )
        grid.addWidget(search_label, 4, 0)
        self.search_radius = QtWidgets.QDoubleSpinBox()
        self.search_radius.setRange(0.1, 10_000)
        self.search_radius.setDecimals(1)
        self.search_radius.setValue(10.0)
        self.search_radius.setSingleStep(1.0)
        grid.addWidget(self.search_radius, 4, 1)
        self.use_z = QtWidgets.QCheckBox("Correct z offsets")
        self.use_z.setToolTip(
            "Shift each tile in z to match its neighbors in the\n"
            "overlaps. Requires z in all channels used for the\n"
            "alignment."
        )
        has_z = all("z" in locs_.columns for locs_ in view.locs)
        self.use_z.setChecked(has_z)
        self.use_z.setEnabled(has_z)
        grid.addWidget(self.use_z, 2, 2)
        self.cut_seams = QtWidgets.QCheckBox("Cut overlaps at the seams")
        self.cut_seams.setToolTip(
            "Keep the localizations of only one tile in each overlap\n"
            "(the tile whose center is closest), so that no molecule\n"
            "is counted twice. Otherwise, overlaps contain the\n"
            "localizations of all tiles."
        )
        self.cut_seams.setChecked(True)
        grid.addWidget(self.cut_seams, 3, 2)
        self.offset_frames = QtWidgets.QCheckBox("Offset frames per tile")
        self.offset_frames.setToolTip(
            "Offset the frames of each tile by the frames of the tiles\n"
            "acquired before it, so that frames stay unique."
        )
        self.offset_frames.setChecked(True)
        grid.addWidget(self.offset_frames, 4, 2)
        vbox.addLayout(grid)
        # without stage positions, they must be entered or the tiles
        # placed by hand before stitching, which the user must not miss
        self.no_stage_note = QtWidgets.QLabel(
            "<b>No stage positions found</b> (Micro-Manager metadata)."
            " Enter them in the table or first place the tiles roughly"
            " with the Move tool; see the help button for instructions."
        )
        self.no_stage_note.setWordWrap(True)
        vbox.addWidget(self.no_stage_note)
        # tiles moved by hand lose their moves with the stage positions,
        # which must not come as a surprise
        moved = any(
            lib.get_from_metadata(info, key, 0)
            for info in view.infos
            for key in MANUAL_SHIFT_KEYS
        )
        self.moves_note = QtWidgets.QLabel(
            "Moves made with the Move tool are undone: the stage positions"
            " place the tiles. Choose <i>Current positions</i> to start"
            " from the moved tiles."
        )
        self.moves_note.setWordWrap(True)
        self.moves_note.setVisible(False)
        self._moved = moved
        vbox.addWidget(self.moves_note)

        self.initial.currentIndexChanged.connect(self.update_widgets)
        self._has_stage = None
        self.update_stage()
        self.table.itemChanged.connect(self.update_stage)
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )
        vbox.addWidget(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.update_widgets()

    def stage_positions(self) -> np.ndarray | None:
        """Stage position ``(x, y)`` of each channel in µm as entered in
        the table, or None if any is missing or not a number."""
        positions = []
        for row in range(self.table.rowCount()):
            try:
                positions.append(
                    [float(self.table.item(row, c).text()) for c in (1, 2)]
                )
            except ValueError:
                return None
        return np.array(positions)

    def update_stage(self, *args) -> None:
        """Offer the stage positions only once every channel has one,
        and choose them once they are complete."""
        has_stage = self.stage_positions() is not None
        if has_stage == self._has_stage:
            return
        self._has_stage = has_stage
        self.initial.model().item(0).setEnabled(has_stage)
        self.initial.setCurrentIndex(0 if has_stage else 1)
        self.no_stage_note.setVisible(not has_stage)

    def update_widgets(self) -> None:
        """Enable the stage orientation only for stage positions, and
        say that these undo the moves of the Move tool."""
        stage = self.initial.currentIndex() == 0
        self.orientation.setEnabled(stage)
        self.moves_note.setVisible(stage and self._moved)

    def tile_indices(self) -> np.ndarray:
        """Tile of each channel, renumbered 0, 1, ... in the order of
        the tile numbers."""
        numbers = [tile.value() for tile in self.tiles]
        unique = sorted(set(numbers))
        return np.array([unique.index(number) for number in numbers])

    def accept(self) -> None:
        tiles = self.tile_indices()
        if tiles.max() < 1:
            QtWidgets.QMessageBox.information(
                self, "Stitch tiles", "Please assign at least two tiles."
            )
            return
        targets = [target.value() for target in self.targets]
        for t in range(tiles.max() + 1):
            labels = [targets[i] for i in np.flatnonzero(tiles == t)]
            if len(set(labels)) < len(labels):
                QtWidgets.QMessageBox.information(
                    self,
                    "Stitch tiles",
                    "Each tile may contain each target only once; tile "
                    f"{sorted(set(tile.value() for tile in self.tiles))[t]}"
                    " contains a target twice.",
                )
                return
        super().accept()

    @staticmethod
    def getParams(
        parent: QtWidgets.QMainWindow,
    ) -> tuple[dict, bool]:
        """Create the dialog and return the requested stitching
        parameters."""
        dialog = StitchDialog(parent)
        result = dialog.exec()
        params = {
            "tiles": dialog.tile_indices(),
            "tile_numbers": sorted({tile.value() for tile in dialog.tiles}),
            "targets": [target.value() for target in dialog.targets],
            "use_for_alignment": [align.isChecked() for align in dialog.align],
            "stage": dialog.initial.currentIndex() == 0,
            "stage_um": dialog.stage_positions(),
            "orientation": dialog.orientation.currentData(),
            "search_radius_um": dialog.search_radius.value(),
            "align_z": dialog.use_z.isEnabled() and dialog.use_z.isChecked(),
            "cut_seams": dialog.cut_seams.isChecked(),
            "offset_frames": dialog.offset_frames.isChecked(),
        }
        return params, result == QtWidgets.QDialog.DialogCode.Accepted


class RESIDialog(lib.Dialog):
    """Choose RESI parameters.

    Allows for clustering multiple channels with user-defined
    clustering parameters using the SMLM clusterer; saves cluster
    centers in a single .hdf5 file that contains an extra column with
    resi channel ids and a metadata .yaml file.

    ...

    Attributes
    ----------
    apply_fa : QCheckBox
        If checked, apply basic frame analysis (just like in the case
        of SMLM clustering).
    locs : list of pd.DataFrames
        List of localizations that are loaded in the main window when
        opening the RESI dialog.
    min_locs : list of QSpinBoxes
        List of widgets holding minimum number of localizations used in
        SMLM clusterer.
    n_dim : int
        Dimensionality of loaded localizations (2 or 3).
    n_channels : int
        Number of channels used in RESI analysis.
    paths : list of strings
        Paths to localization lists used for RESI analysis.
    radius_xy : list of QDoubleSpinBoxes
        List of widgets holding radius in x and y used in SMLM
        clusterer.
    radius_z : list of QDoubleSpinBoxes
        List of widgets holding radius in z used in SMLM clusterer.
        Only applied when 3D data is loaded. Otherwise is not used.
    save_cluster_centers : QCheckBox
        If checked, saves cluster centers for each loaded localization
        list while performing RESI analysis.
    save_clustered_locs : QCheckBox
        If checked, saves clustered localizations for each loaded
        localization list while performing RESI analysis.
    window : QMainWindow
        Instance of the main Picasso Render window.
    """

    DOCS_URL = docs_url("render/analysis.html#render-resi")

    @property
    def locs(self) -> list[pd.DataFrame]:
        """The localizations of the main window's channels (always the
        current ones, also after they were moved to disk while idle)."""
        return self.window.view.locs

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__()
        self.setWindowTitle("RESI")
        this_directory = os.path.dirname(os.path.realpath(__file__))
        icon_path = os.path.join(this_directory, "icons", "render.ico")
        icon = QtGui.QIcon(icon_path)
        self.setWindowIcon(icon)

        self.window = window
        self.n_channels = len(self.locs)
        self.paths = window.view.locs_paths
        self.ndim = 2
        if all(["z" in _.columns for _ in self.locs]):
            self.ndim = 3

        self.radius_xy = []
        self.radius_z = []
        self.min_locs = []

        # layout #
        params_grid = QtWidgets.QGridLayout(self)
        params_grid.addWidget(lib.HelpButton(self.DOCS_URL), 0, 0)

        same_params = QtWidgets.QPushButton(
            "Apply the same clustering parameters to all channels"
        )
        same_params.setAutoDefault(False)
        same_params.clicked.connect(self.on_same_params_clicked)
        params_grid.addWidget(same_params, 0, 1, 1, 3)

        # clustering parameters - labels
        params_grid.addWidget(QtWidgets.QLabel("RESI channel"), 2, 0)
        if self.ndim == 2:
            params_grid.addWidget(QtWidgets.QLabel("Radius\n[nm]"), 2, 1)
            params_grid.addWidget(
                QtWidgets.QLabel("Min # localizations"), 2, 2, 1, 2
            )
        else:
            params_grid.addWidget(QtWidgets.QLabel("Radius xy\n[nm]"), 2, 1)
            params_grid.addWidget(QtWidgets.QLabel("Radius z\n[nm]"), 2, 2)
            params_grid.addWidget(
                QtWidgets.QLabel("Min # localizations"), 2, 3
            )

        # clustering parameters - values
        for i in range(self.n_channels):
            channel_name = self.window.dataset_dialog.checks[i].text()
            count = params_grid.rowCount()

            r_xy = QtWidgets.QDoubleSpinBox()
            r_xy.setRange(0.01, 1e6)
            r_xy.setDecimals(2)
            r_xy.setValue(10)
            r_xy.setSingleStep(0.1)
            self.radius_xy.append(r_xy)

            r_z = QtWidgets.QDoubleSpinBox()
            r_z.setRange(0.01, 1e6)
            r_z.setDecimals(2)
            r_z.setValue(25)
            r_z.setSingleStep(0.1)
            self.radius_z.append(r_z)

            min_locs = QtWidgets.QSpinBox()
            min_locs.setRange(1, int(1e6))
            min_locs.setValue(10)
            min_locs.setSingleStep(1)
            self.min_locs.append(min_locs)

            params_grid.addWidget(QtWidgets.QLabel(channel_name), count, 0)
            params_grid.addWidget(r_xy, count, 1)
            if self.ndim == 3:
                params_grid.addWidget(r_z, count, 2)
                params_grid.addWidget(min_locs, count, 3)
            else:
                params_grid.addWidget(min_locs, count, 2, 1, 2)

        # perform clustering
        # what to save
        self.save_clustered_locs = QtWidgets.QCheckBox(
            "Save clustered localizations\nof individual channels"
        )
        self.save_clustered_locs.setChecked(False)
        params_grid.addWidget(
            self.save_clustered_locs, params_grid.rowCount(), 0, 1, 2
        )
        # individual cluster centers
        self.save_cluster_centers = QtWidgets.QCheckBox(
            "Save cluster centers\nof individual channels"
        )
        self.save_cluster_centers.setChecked(False)
        params_grid.addWidget(
            self.save_cluster_centers, params_grid.rowCount() - 1, 2, 1, 2
        )
        # apply basic frame analysis
        self.apply_fa = QtWidgets.QCheckBox(
            "Apply frame analysis\nto clustered localizations"
        )
        self.apply_fa.setChecked(True)
        params_grid.addWidget(self.apply_fa, params_grid.rowCount(), 0, 1, 2)

        # perform resi button
        resi_button = QtWidgets.QPushButton("Perform RESI")
        resi_button.clicked.connect(self.perform_resi)
        params_grid.addWidget(resi_button, params_grid.rowCount() - 1, 2, 1, 2)

    def on_same_params_clicked(self) -> None:
        """Set all clustering parameters to have the same value as in
        the first row."""
        for r_xy, r_z, m in zip(self.radius_xy, self.radius_z, self.min_locs):
            r_xy.setValue(self.radius_xy[0].value())
            r_z.setValue(self.radius_z[0].value())
            m.setValue(self.min_locs[0].value())

    def perform_resi(self) -> None:
        """Perform RESI  on loaded localizations, using user-defined
        clustering parameters."""
        # Sanity check if more than one channel is present
        if self.n_channels < 2:
            message = (
                "RESI relies on sequential imaging to assure sufficient"
                " sparsity of the binding sites. Thus, it requires at least"
                " two localization lists to be loaded.\n"
                "If you wish to extract cluster centers, please use\n"
                "Postprocess > Clustering > SMLM Clusterer"
            )
            QtWidgets.QMessageBox.information(self, "Warning", message)
            return

        # extract clustering parameters (nm)
        r_xy = [_.value() for _ in self.radius_xy]
        r_z = [_.value() for _ in self.radius_z]
        min_locs = [_.value() for _ in self.min_locs]

        # saving: path and info for the resi file, suffices for saving
        # clustered localizations and cluster centers if requested
        suffix_locs = None  # suffix added to clustered locs
        suffix_centers = None  # suffix added to cluster centers
        apply_fa = self.apply_fa.isChecked()  # apply basic frame analysis?

        resi_path, ext = lib.get_save_filename_ext_dialog(
            self.window,
            "Save RESI cluster centers",
            os.path.splitext(self.paths[0])[0] + "_resi.hdf5",
            filter="*.hdf5",
            check_ext=".yaml",
        )
        if not resi_path:
            return

        if self.save_clustered_locs.isChecked():
            suffix_locs, ok1 = QtWidgets.QInputDialog.getText(
                self,
                "",
                "Enter suffix for saving clustered localizations",
                QtWidgets.QLineEdit.EchoMode.Normal,
                "_clustered",
            )
            if not ok1:
                return
        if self.save_cluster_centers.isChecked():
            suffix_centers, ok2 = QtWidgets.QInputDialog.getText(
                self,
                "",
                "Enter suffix for saving cluster centers",
                QtWidgets.QLineEdit.EchoMode.Normal,
                "_cluster_centers",
            )
            if not ok2:
                return

        # Perform RESI
        locs = list(self.window.view.locs)
        infos = list(self.window.view.infos)
        paths = list(self.paths)
        save_clustered_locs = self.save_clustered_locs.isChecked()
        save_cluster_centers = self.save_cluster_centers.isChecked()

        def compute(progress: lib.TaskProgress) -> None:
            all_resi, resi_info = postprocess.resi(
                locs=locs,
                infos=infos,
                radius_xy=r_xy,
                radius_z=r_z,
                min_locs=min_locs,
                apply_fa=apply_fa,
                paths=paths,
                save_clustered_locs=save_clustered_locs,
                save_cluster_centers=save_cluster_centers,
                suffix_locs=suffix_locs,
                output_paths=paths,
                suffix_centers=suffix_centers,
                progress=progress,
            )
            progress.check_canceled()
            io.save_locs(resi_path, all_resi, resi_info)

        lib.run_task(
            compute,
            "Performing RESI analysis...",
            self.window,
            title="RESI",
        )


class ColumnsHelpDialog(lib.Dialog):
    """Explain the columns of the localizations that can be rendered
    by property, see ``lib.column_descriptions``.

    Parameters
    ----------
    columns : list of str
        Names of the columns, in the order shown.
    parent : QWidget
        Parent widget.
    """

    DOCS_URL = docs_url("files.html#files-localization-columns")

    def __init__(self, columns: list[str], parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Columns")
        self.setModal(False)
        layout = QtWidgets.QVBoxLayout(self)
        header = QtWidgets.QHBoxLayout()
        header.addWidget(
            lib.WrappingLabel(
                "The columns of the localizations and what they hold. "
                "Lengths are in nm."
            ),
            1,
        )
        header.addWidget(lib.HelpButton(self.DOCS_URL))
        layout.addLayout(header)

        descriptions = lib.column_descriptions(columns)
        table = QtWidgets.QTableWidget(len(columns), 2)
        table.setHorizontalHeaderLabels(["Column", "Description"])
        table.verticalHeader().hide()
        table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        table.setWordWrap(True)
        for row, (column, description) in enumerate(descriptions.items()):
            table.setItem(row, 0, QtWidgets.QTableWidgetItem(column))
            item = QtWidgets.QTableWidgetItem(
                description
                or "Not a standard Picasso column, e.g., added by another "
                "program."
            )
            if description is None:
                item.setForeground(
                    self.palette().brush(
                        QtGui.QPalette.ColorGroup.Disabled,
                        QtGui.QPalette.ColorRole.Text,
                    )
                )
            table.setItem(row, 1, item)
        header_view = table.horizontalHeader()
        header_view.setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        header_view.setSectionResizeMode(
            1, QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        # rows grow with the wrapped descriptions when the width changes
        header_view.sectionResized.connect(table.resizeRowsToContents)
        layout.addWidget(table)
        self.resize(650, 500)
        table.resizeRowsToContents()


class DisplaySettingsDialog(lib.Dialog):
    """Change display settings, for example: zoom, display pixel size,
    contrast and blur.

    ...

    Attributes
    ----------
    blur_buttongroup : QButtonGroup
        Contains available localization blur methods.
    colormap : QComboBox
        Contains strings with available colormaps (single channel only).
    colormap_prop : QComboBox
        Contains strings with available colormap for rendering
        properties.
    color_step : QSpinBox
        Defines how many colors are to be rendered.
    contrast_slider : DensityContrastSlider(RangeSlider)
        Log-scale two-handle slider mirroring the minimum and maximum
        density spin boxes.
    disp_px_size : QDoubleSpinBox
        Contains the size of super-resolution pixels in nm.
    display_width : LogDoubleSpinBox
        Width of the region shown in the window (um); smaller values
        zoom in. Each step zooms by the same factor as the zoom in/out
        actions.
    dynamic_disp_px : QCheckBox
        Tick to automatically adjust to current window size when
        zooming.
    grid_box : GridGroupBox
        Grid fixed to the data, tick to display.
    maximum : QDoubleSpinBox
        Defines at which number of localizations per super-resolution
        pixel the maximum color of the colormap should be applied.
    maximum_render : QDoubleSpinBox
        Contains the maximum value of the parameter to be rendered.
    min_blur_width : QDoubleSpinBox
        Contains the minimum blur for each localization (nm).
    minimap : QCheckBox
        Tick to display minimap showing current FOV.
    minimum : QDoubleSpinBox
        Defines at which number of localizations per super-resolution
        pixel the minimum color of the colormap should be applied.
    minimum_render : QDoubleSpinBox
        Contains the minimum value of the parameter to be rendered.
    parameter : QComboBox
        Defines what property should be rendered, e.g.: z, photons.
    render_check : QCheckBox
        Tick to activate parameter rendering.
    scalebar : QSpinBox
        Contains the scale bar's length (nm), ``scalebar_groupbox.length``.
    scalebar_groupbox : ScaleBarGroupBox
        Group with options for customizing scale bar, tick to display.
    scalebar_text : QCheckBox
        Tick to display scale bar's length (nm),
        ``scalebar_groupbox.print_length``.
    _silent_disp_px_update : bool
        True if update display pixel size in background.
    """

    DOCS_URL = docs_url("render/display-settings.html#render-display-settings")

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Display Settings")
        self.setModal(False)
        self._silent_disp_px_update = False

        self.scroll_area = QtWidgets.QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        container = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(container)
        self.scroll_area.setWidget(container)
        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(self.scroll_area)

        # General
        general_groupbox = lib.CollapsibleGroupBox("General")
        vbox.addWidget(general_groupbox)
        general_grid = QtWidgets.QGridLayout(general_groupbox.content)
        general_grid.addWidget(lib.HelpButton(self.DOCS_URL), 0, 0)
        display_width_label = QtWidgets.QLabel("Display width (\u00b5m):")
        display_width_label.setToolTip(
            "Width of the region shown in the window, i.e., the zoom:\n"
            "smaller values zoom in."
        )
        general_grid.addWidget(display_width_label, 0, 1)
        # step by the zoom in/out factor so that scrolling and the
        # arrows zoom evenly at any scale
        self.display_width = lib.LogDoubleSpinBox(factor=ZOOM)
        self.display_width.setKeyboardTracking(False)
        self.display_width.setDecimals(4)
        self.display_width.setRange(1e-4, 1e7)
        self.display_width.valueChanged.connect(self.on_display_width_changed)
        general_grid.addWidget(self.display_width, 0, 2)
        disp_px_label = QtWidgets.QLabel("Display pixel size (nm):")
        disp_px_tooltip = (
            "Size of the pixels in the rendered image. With 'dynamic', it\n"
            "follows the zoom: one rendered pixel per screen pixel.\n"
            "It cannot be smaller than one screen pixel at the current\n"
            "zoom; smaller values are raised to that minimum. To render\n"
            "finer pixels, zoom in first."
        )
        disp_px_label.setToolTip(disp_px_tooltip)
        general_grid.addWidget(disp_px_label, 1, 1)
        self._disp_px_size = DEFAULT_DISP_PX_SIZE
        self.disp_px_size = QtWidgets.QDoubleSpinBox()
        self.disp_px_size.setRange(0.00001, 100000)
        self.disp_px_size.setSingleStep(1)
        self.disp_px_size.setDecimals(5)
        self.disp_px_size.setValue(self._disp_px_size)
        self.disp_px_size.setKeyboardTracking(False)
        self.disp_px_size.setToolTip(disp_px_tooltip)
        # a typed value below the minimum becomes the minimum
        self.disp_px_size.setCorrectionMode(
            QtWidgets.QAbstractSpinBox.CorrectionMode.CorrectToNearestValue
        )
        self.disp_px_size.valueChanged.connect(self.on_disp_px_changed)
        general_grid.addWidget(self.disp_px_size, 1, 2)
        self.dynamic_disp_px = QtWidgets.QCheckBox("dynamic")
        self.dynamic_disp_px.setChecked(True)
        self.dynamic_disp_px.toggled.connect(self.set_dynamic_disp_px)
        general_grid.addWidget(self.dynamic_disp_px, 2, 2)
        self.minimap = QtWidgets.QCheckBox("show minimap")
        general_grid.addWidget(self.minimap, 3, 2)
        self.minimap.stateChanged.connect(self.update_scene)

        # Contrast
        contrast_groupbox = lib.CollapsibleGroupBox("Contrast")
        vbox.addWidget(contrast_groupbox)
        contrast_grid = QtWidgets.QGridLayout(contrast_groupbox.content)
        minimum_label = QtWidgets.QLabel("Min. Density:")
        minimum_label.setToolTip(
            "Minimum density (localizations per super-resolution pixel)"
            " rendered."
        )
        contrast_grid.addWidget(minimum_label, 0, 0)
        self.minimum = lib.LogDoubleSpinBox()
        self.minimum.setRange(0, 999999)
        self.minimum.setValue(0)
        self.minimum.setDecimals(6)
        self.minimum.setKeyboardTracking(False)
        self.minimum.valueChanged.connect(self.update_scene)
        contrast_grid.addWidget(self.minimum, 0, 1)
        maximum_label = QtWidgets.QLabel("Max. Density:")
        maximum_label.setToolTip(
            "Maximum density (localizations per super-resolution pixel)"
            " rendered."
        )
        contrast_grid.addWidget(maximum_label, 1, 0)
        self.maximum = lib.LogDoubleSpinBox()
        self.maximum.setRange(0, 999999)
        self.maximum.setValue(100)
        self.maximum.setDecimals(6)
        self.maximum.setKeyboardTracking(False)
        self.maximum.valueChanged.connect(self.update_scene)
        contrast_grid.addWidget(self.maximum, 1, 1)
        # log-scale slider mirroring the two spin boxes, for dragging the
        # contrast instead of typing it
        self.contrast_slider = lib.DensityContrastSlider(
            self.minimum,
            self.maximum,
            image=lambda: getattr(
                getattr(self.window, "view", None), "image", None
            ),
        )
        contrast_grid.addWidget(self.contrast_slider, 2, 0, 1, 2)
        self.colormap_label = QtWidgets.QLabel("Colormap:")
        contrast_grid.addWidget(self.colormap_label, 3, 0)
        self.colormap = QtWidgets.QComboBox()
        self.colormap.addItems(plt.colormaps())
        self.colormap.addItem("Custom")
        contrast_grid.addWidget(self.colormap, 3, 1)
        self.colormap.currentIndexChanged.connect(self.on_cmap_changed)
        set_colormap_unused(self.colormap_label, self.colormap, None)

        # Blur
        blur_groupbox = lib.CollapsibleGroupBox("Render method")
        blur_grid = QtWidgets.QGridLayout(blur_groupbox.content)
        self.blur_buttongroup = QtWidgets.QButtonGroup()
        points_button = QtWidgets.QRadioButton("None")
        points_button.setToolTip(
            "No blur applied; each localization is rendered as a point."
        )
        self.blur_buttongroup.addButton(points_button)
        smooth_button = QtWidgets.QRadioButton("One-Pixel-Blur")
        smooth_button.setToolTip(
            "Each localization is Gaussian blurred with a \u03c3 of one "
            "rendered pixel."
        )
        self.blur_buttongroup.addButton(smooth_button)
        convolve_button = QtWidgets.QRadioButton(
            "Global Localization Precision"
        )
        convolve_button.setToolTip(
            "Each localization is Gaussian blurred with a \u03c3 equal to\n"
            "the median localization precision of the dataset."
        )
        self.blur_buttongroup.addButton(convolve_button)
        gaussian_button = QtWidgets.QRadioButton(
            "Individual Localization Precision"
        )
        gaussian_button.setToolTip(
            "Each localization is Gaussian blurred with a \u03c3 equal to\n"
            "its individual localization precision."
        )
        self.blur_buttongroup.addButton(gaussian_button)
        gaussian_iso_button = QtWidgets.QRadioButton(
            "Individual Localization Precision, iso"
        )
        gaussian_iso_button.setToolTip(
            "Each localization is Gaussian blurred with a \u03c3 equal to\n"
            "its individual localization precision, isotropic in xy."
        )
        self.blur_buttongroup.addButton(gaussian_iso_button)
        quadtree_button = QtWidgets.QRadioButton(
            "Adaptive Histogram (Quad-Tree)"
        )
        quadtree_button.setToolTip(
            "Histogram whose bins split while they hold more than the\n"
            "leaf capacity, so every bin has about the same signal-to-noise\n"
            "ratio and the bin size shows the local sampling\n"
            "(Baddeley, Cannell & Soeller, 2010). No blur is added."
        )
        self.blur_buttongroup.addButton(quadtree_button)
        triangulation_button = QtWidgets.QRadioButton("Jittered Triangulation")
        triangulation_button.setToolTip(
            "Delaunay triangles drawn with an intensity inverse to their\n"
            "area, averaged over triangulations of the localizations\n"
            "jittered by their mean distance to their neighbors, so the\n"
            "blur follows the local sampling (Baddeley, Cannell & Soeller,\n"
            "2010). Costly: rendered up to a number of localizations in\n"
            "view, the histogram is shown above this number instead."
        )
        self.blur_buttongroup.addButton(triangulation_button)

        blur_grid.addWidget(points_button, 0, 0, 1, 2)
        blur_grid.addWidget(smooth_button, 1, 0, 1, 2)
        blur_grid.addWidget(convolve_button, 2, 0, 1, 2)
        blur_grid.addWidget(gaussian_button, 3, 0, 1, 2)
        blur_grid.addWidget(gaussian_iso_button, 4, 0, 1, 2)
        blur_grid.addWidget(quadtree_button, 5, 0, 1, 2)
        blur_grid.addWidget(triangulation_button, 6, 0, 1, 2)
        convolve_button.setChecked(True)
        self.blur_buttongroup.buttonReleased.connect(self.render_scene)
        # the minimum blur, shown only for the Gaussian methods that
        # use it (a container, so the grid keeps no empty row otherwise)
        self.min_blur_widgets = QtWidgets.QWidget()
        min_blur_grid = QtWidgets.QGridLayout(self.min_blur_widgets)
        min_blur_grid.setContentsMargins(0, 0, 0, 0)
        min_blur_label = QtWidgets.QLabel("Min. blur (nm):")
        min_blur_label.setToolTip(
            "Minimum blur applied to each localization (in nm)."
        )
        min_blur_grid.addWidget(min_blur_label, 0, 0, 1, 1)
        self.min_blur_width = QtWidgets.QDoubleSpinBox()
        self.min_blur_width.setRange(0, 999999)
        self.min_blur_width.setSingleStep(0.1)
        self.min_blur_width.setValue(0)
        self.min_blur_width.setDecimals(1)
        self.min_blur_width.setKeyboardTracking(False)
        self.min_blur_width.valueChanged.connect(self.render_scene)
        min_blur_grid.addWidget(self.min_blur_width, 0, 1, 1, 1)
        blur_grid.addWidget(self.min_blur_widgets, 7, 0, 1, 2)
        # the quad-tree's settings
        self.quadtree_widgets = QtWidgets.QWidget()
        quadtree_grid = QtWidgets.QGridLayout(self.quadtree_widgets)
        quadtree_grid.setContentsMargins(0, 0, 0, 0)
        capacity_label = QtWidgets.QLabel("Leaf capacity:")
        capacity_label.setToolTip(
            "Largest number of localizations a bin of the adaptive\n"
            "histogram may hold before it is split into four. Bins then\n"
            "hold between about a quarter of the capacity and the\n"
            "capacity, so their Poisson counting noise gives every bin\n"
            "about the same signal-to-noise ratio, sqrt(capacity / 2) on\n"
            "average (Baddeley et al. 2010); structures with fewer\n"
            "localizations than about half the capacity are merged into\n"
            "larger bins."
        )
        quadtree_grid.addWidget(capacity_label, 0, 0, 1, 1)
        self.quadtree_capacity = QtWidgets.QSpinBox()
        self.quadtree_capacity.setRange(1, 100000)
        self.quadtree_capacity.setValue(lib.RENDER_QUADTREE_CAPACITY_DEFAULT)
        self.quadtree_capacity.setKeyboardTracking(False)
        self.quadtree_capacity.setToolTip(capacity_label.toolTip())
        quadtree_grid.addWidget(self.quadtree_capacity, 0, 1, 1, 1)
        self.quadtree_snr = QtWidgets.QLabel()
        self.quadtree_snr.setToolTip(capacity_label.toolTip())
        quadtree_grid.addWidget(self.quadtree_snr, 1, 0, 1, 2)
        blur_grid.addWidget(self.quadtree_widgets, 8, 0, 1, 2)
        # the triangulation's settings, shown only while it is selected
        self.triangulation_widgets = QtWidgets.QWidget()
        triangulation_grid = QtWidgets.QGridLayout(self.triangulation_widgets)
        triangulation_grid.setContentsMargins(0, 0, 0, 0)
        passes_label = QtWidgets.QLabel("Passes:")
        passes_label.setToolTip(
            "Jittered triangulations averaged (the original paper uses 25\n"
            "to 50); 1 shows a single jittered triangulation, more take"
            " longer."
        )
        triangulation_grid.addWidget(passes_label, 0, 0, 1, 1)
        self.triangulation_passes = QtWidgets.QSpinBox()
        self.triangulation_passes.setRange(1, 500)
        self.triangulation_passes.setValue(
            lib.RENDER_TRIANGULATION_PASSES_DEFAULT
        )
        self.triangulation_passes.setKeyboardTracking(False)
        self.triangulation_passes.setToolTip(passes_label.toolTip())
        triangulation_grid.addWidget(self.triangulation_passes, 0, 1, 1, 1)
        jitter_label = QtWidgets.QLabel("Jitter:")
        jitter_label.setToolTip(
            "Width of the random displacement of every localization in\n"
            "units of its mean distance to its neighbors: 1 (the paper's\n"
            "choice) blurs to the local sampling limit, 0.5 keeps more\n"
            "detail for known periodic structures."
        )
        triangulation_grid.addWidget(jitter_label, 1, 0, 1, 1)
        self.triangulation_jitter = QtWidgets.QDoubleSpinBox()
        self.triangulation_jitter.setRange(0.0, 10.0)
        self.triangulation_jitter.setSingleStep(0.1)
        self.triangulation_jitter.setDecimals(2)
        self.triangulation_jitter.setValue(
            lib.RENDER_TRIANGULATION_JITTER_DEFAULT
        )
        self.triangulation_jitter.setKeyboardTracking(False)
        self.triangulation_jitter.setToolTip(jitter_label.toolTip())
        triangulation_grid.addWidget(self.triangulation_jitter, 1, 1, 1, 1)
        max_locs_label = QtWidgets.QLabel("Max. localizations in view:")
        max_locs_label.setToolTip(
            "Triangulating is computationally expensive.\n"
            "With more localizations in view than this the\n"
            "histogram is rendered instead."
        )
        triangulation_grid.addWidget(max_locs_label, 2, 0, 1, 1)
        self.triangulation_max_locs = QtWidgets.QSpinBox()
        self.triangulation_max_locs.setRange(1000, 100_000_000)
        self.triangulation_max_locs.setSingleStep(10000)
        self.triangulation_max_locs.setValue(
            lib.RENDER_TRIANGULATION_MAX_LOCS_DEFAULT
        )
        self.triangulation_max_locs.setKeyboardTracking(False)
        self.triangulation_max_locs.setToolTip(max_locs_label.toolTip())
        triangulation_grid.addWidget(self.triangulation_max_locs, 2, 1, 1, 1)
        self.triangulation_note = QtWidgets.QLabel()
        self.triangulation_note.setWordWrap(True)
        self.triangulation_note.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        triangulation_grid.addWidget(self.triangulation_note, 3, 0, 1, 2)
        blur_grid.addWidget(self.triangulation_widgets, 9, 0, 1, 2)
        for widget in (
            self.triangulation_passes,
            self.triangulation_jitter,
            self.triangulation_max_locs,
        ):
            widget.valueChanged.connect(self.render_scene)
        self.triangulation_widgets.setVisible(False)
        self.quadtree_capacity.valueChanged.connect(self._update_quadtree_snr)
        self.quadtree_capacity.valueChanged.connect(self.render_scene)
        self._update_quadtree_snr()
        self.blur_buttongroup.buttonToggled.connect(self._toggle_blur_widgets)
        self.quadtree_widgets.setVisible(False)

        vbox.addWidget(blur_groupbox)
        self.blur_methods = {
            points_button: None,
            smooth_button: "smooth",
            convolve_button: "convolve",
            gaussian_button: "gaussian",
            gaussian_iso_button: "gaussian_iso",
            quadtree_button: "quadtree",
            triangulation_button: "triangulation",
        }

        # Scalebar
        self.scalebar_groupbox = ScaleBarGroupBox(
            optimal_length=self.window.view.optimal_scalebar_length
        )
        self.scalebar_groupbox.changed.connect(self.update_scene)
        vbox.addWidget(self.scalebar_groupbox)
        self.scalebar = self.scalebar_groupbox.length
        self.scalebar_text = self.scalebar_groupbox.print_length
        self.optimal_scalebar_check = self.scalebar_groupbox.auto_length

        # Grid
        self.grid_box = GridGroupBox(
            optimal_spacing=self.window.view.optimal_grid_spacing
        )
        self.grid_box.changed.connect(self.update_scene)
        vbox.addWidget(self.grid_box)

        # Tracks of single-particle tracking
        self.tracks_box = render_spt.TracksGroupBox()
        self.tracks_box.changed.connect(self.update_scene)
        vbox.addWidget(self.tracks_box)

        # Render
        self.render_groupbox = lib.CollapsibleGroupBox(
            "Render properties (only single-channel data)"
        )

        vbox.addWidget(self.render_groupbox)
        render_grid = QtWidgets.QGridLayout(self.render_groupbox.content)
        param_label = QtWidgets.QLabel("Parameter:")
        param_label.setToolTip(
            "Color-coded property, e.g. localization precision."
        )
        render_grid.addWidget(param_label, 0, 0)
        self.parameter = QtWidgets.QComboBox()
        self.parameter.activated.connect(self.window.view.set_property)
        parameter_row = QtWidgets.QHBoxLayout()
        parameter_row.addWidget(self.parameter, 1)
        parameter_row.addWidget(
            lib.HelpButton(
                self.show_columns_help, tooltip="Explain the columns"
            )
        )
        render_grid.addLayout(parameter_row, 0, 1)

        minimum_label_render = QtWidgets.QLabel("Min.:")
        minimum_label_render.setToolTip(
            "Minimum value of the rendered property."
        )
        render_grid.addWidget(minimum_label_render, 1, 0)
        self.minimum_render = QtWidgets.QDoubleSpinBox()
        self.minimum_render.setRange(-999999, 999999)
        self.minimum_render.setSingleStep(5)
        self.minimum_render.setValue(0)
        self.minimum_render.setDecimals(5)
        self.minimum_render.setKeyboardTracking(False)
        self.minimum_render.setEnabled(False)
        self.minimum_render.valueChanged.connect(
            self.window.view.activate_render_property
        )
        render_grid.addWidget(self.minimum_render, 1, 1)
        maximum_label_render = QtWidgets.QLabel("Max.:")
        maximum_label_render.setToolTip(
            "Maximum value of the rendered property."
        )
        render_grid.addWidget(maximum_label_render, 2, 0)
        self.maximum_render = QtWidgets.QDoubleSpinBox()
        self.maximum_render.setRange(-999999, 999999)
        self.maximum_render.setSingleStep(5)
        self.maximum_render.setValue(100)
        self.maximum_render.setDecimals(5)
        self.maximum_render.setKeyboardTracking(False)
        self.maximum_render.setEnabled(False)
        self.maximum_render.valueChanged.connect(
            self.window.view.activate_render_property
        )
        render_grid.addWidget(self.maximum_render, 2, 1)
        color_step_label = QtWidgets.QLabel("Colors:")
        color_step_label.setToolTip("Number of colors used in the colormap.")
        render_grid.addWidget(color_step_label, 3, 0)
        self.color_step = QtWidgets.QSpinBox()
        self.color_step.setRange(1, 256)
        self.color_step.setSingleStep(16)
        self.color_step.setValue(32)
        self.color_step.setKeyboardTracking(False)
        self.color_step.setEnabled(False)
        self.color_step.valueChanged.connect(
            self.window.view.activate_render_property
        )
        render_grid.addWidget(self.color_step, 3, 1)

        self.colormap_prop = QtWidgets.QComboBox()
        self.colormap_prop.addItems(plt.colormaps())
        self.colormap_prop.setCurrentText("gist_rainbow")
        self.colormap_prop.setEnabled(False)
        self.colormap_prop.activated.connect(
            self.window.view.activate_render_property
        )
        cmap_label = QtWidgets.QLabel("Colormap:")
        cmap_label.setToolTip("Colormap used for rendering the property.")
        render_grid.addWidget(cmap_label, 4, 0)
        render_grid.addWidget(self.colormap_prop, 4, 1)

        self.render_check = QtWidgets.QCheckBox("Render")
        self.render_check.setToolTip(
            "Activate rendering of the selected property?"
        )
        self.render_check.stateChanged.connect(
            self.window.view.activate_render_property
        )
        self.render_check.setEnabled(False)
        render_grid.addWidget(self.render_check, 5, 0)

        fw, fh, dpi = (2, 1, 150)
        self.figure_prop = Figure(
            figsize=(fw, fh), dpi=dpi, constrained_layout=True
        )
        self.ax_prop = self.figure_prop.add_subplot(111)
        # adjust the size of ticks and labels
        self.ax_prop.tick_params(
            axis="both", which="both", labelsize=4, length=2, width=0.5, pad=1
        )

        self.canvas_prop = FigureCanvas(self.figure_prop)
        self.canvas_prop.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self.canvas_prop.setMinimumSize(QtCore.QSize(fw * dpi, fh * dpi))
        render_grid.addWidget(self.canvas_prop, 6, 0, 6, 2)

        # the header stays enabled, so that the section can be collapsed
        self.render_groupbox.content.setEnabled(False)
        # collapsed sections stay at the top
        vbox.addStretch(1)

        lib.remember_expanded_sections(self, "Render", "Display Settings")
        lib.resize_with_sections(self, self.scroll_area)

        # adjust the size of the dialog to fit its contents
        hint = container.sizeHint()
        lib.adjust_widget_size(self, hint)

    def show_columns_help(self) -> None:
        """Explain the columns listed under Parameter, i.e., those of
        the loaded localizations."""
        columns = [
            self.parameter.itemText(i) for i in range(self.parameter.count())
        ]
        if not columns:
            QtWidgets.QMessageBox.information(
                self,
                "Columns",
                "Load localizations to see what their columns hold.",
            )
            return
        dialog = ColumnsHelpDialog(columns, self)
        dialog.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()

    def on_cmap_changed(self) -> None:
        """Load custom colormap if requested."""
        if self.colormap.currentText() == "Custom":
            path, ext = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load custom colormap", filter="*.npy"
            )
            error = None
            if path:
                try:
                    cmap = np.load(path)
                except (OSError, ValueError) as e:
                    error = f"Could not load {path}:\n{e}"
                else:
                    if cmap.shape != (256, 4):
                        error = (
                            "Colormap must be of shape (256, 4)\n"
                            f"The loaded colormap has shape {cmap.shape}"
                        )
                    elif not np.all((cmap >= 0) & (cmap <= 1)):
                        error = (
                            "All elements of the colormap must be between\n"
                            "0 and 1"
                        )
                    else:
                        self.window.view.custom_cmap = cmap
            if error is not None:
                QtWidgets.QMessageBox.warning(self, "Custom colormap", error)
            if not path or error is not None:
                self.colormap.setCurrentText("magma")
        self.update_scene()

    def on_disp_px_changed(self, value: int) -> None:
        """Set new display pixel size, update contrast and update scene
        in the main window."""
        contrast_factor = (value / self._disp_px_size) ** 2
        self._disp_px_size = value
        self.silent_minimum_update(contrast_factor * self.minimum.value())
        self.silent_maximum_update(contrast_factor * self.maximum.value())
        if not self._silent_disp_px_update:
            self.dynamic_disp_px.setChecked(False)
            self.window.view.update_scene()

    def on_display_width_changed(self, value: float) -> None:
        """Zoom the image in the main window to show a region ``value``
        um wide."""
        self.window.view.set_display_width(1e3 * value)

    def _update_quadtree_snr(self, *args) -> None:
        """Show the signal-to-noise ratio the leaf capacity implies:
        bins hold about half the capacity on average and their counts
        are Poisson distributed (Baddeley et al. 2010, sqrt(N / 2)).

        References
        ----------
        Baddeley, D., Cannell, M. B. & Soeller, C. Visualization of
        localization microscopy data. Microsc Microanal 16, 64-72
        (2010).
        https://doi.org/10.1017/S143192760999122X
        """
        snr = np.sqrt(self.quadtree_capacity.value() / 2.0)
        self.quadtree_snr.setText(f"Mean SNR per bin \u2248 {snr:.1f}")

    def set_triangulation_note(self, n_in_view: int | None) -> None:
        """Say why the histogram was rendered instead of the
        triangulation (too many localizations in view), or clear the
        note (None)."""
        if n_in_view is None:
            self.triangulation_note.setText("")
        else:
            self.triangulation_note.setText(
                f"{n_in_view:,} localizations in view exceed the limit; "
                "the histogram is shown. Zoom in or raise the limit."
            )

    def _toggle_blur_widgets(self, *args) -> None:
        """Show only the settings the selected blur method uses: the
        minimum blur for the Gaussian methods, the leaf capacity for
        the quad-tree. The dialog then grows or shrinks by exactly the
        change of its content (``_follow_content_height``), so it keeps
        the size the user gave it and shows no empty space."""
        method = self.blur_methods[self.blur_buttongroup.checkedButton()]
        content = self.scroll_area.widget()
        if getattr(self, "_content_height", None) is None:
            self._content_height = content.sizeHint().height()
        self.min_blur_widgets.setVisible(
            method in ("gaussian", "gaussian_iso", "convolve")
        )
        self.quadtree_widgets.setVisible(method == "quadtree")
        self.triangulation_widgets.setVisible(method == "triangulation")
        # the layouts settle in the event loop; measure afterwards
        QtCore.QTimer.singleShot(0, self._follow_content_height)

    def _follow_content_height(self) -> None:
        """Resize the dialog by the change of its content's height since
        the last measurement (see ``_toggle_blur_widgets``)."""
        content = self.scroll_area.widget()
        height = content.sizeHint().height()
        previous = self._content_height
        self._content_height = height
        if self.isVisible() and height != previous:
            self.resize(
                self.width(), max(self.height() + height - previous, 1)
            )

    def set_disp_px_silently(self, disp_px_size: int) -> None:
        """Change the value of self.disp_px_size in the background."""
        self._silent_disp_px_update = True
        self.disp_px_size.setValue(disp_px_size)
        self._silent_disp_px_update = False

    def set_min_disp_px_silently(self, min_disp_px_size: float) -> None:
        """Set the smallest allowed display pixel size (one screen
        pixel at the current zoom) in the background. A smaller value
        is raised to it, rescaling the contrast like any other change.

        Parameters
        ----------
        min_disp_px_size : float
            Minimum display pixel size (nm).
        """
        self._silent_disp_px_update = True
        self.disp_px_size.setMinimum(min_disp_px_size)
        self._silent_disp_px_update = False

    def set_display_width_silently(self, value: float) -> None:
        """Change the display width (um) in the background."""
        self.display_width.blockSignals(True)
        self.display_width.setValue(value)
        self.display_width.blockSignals(False)

    def silent_minimum_update(self, value: float) -> None:
        """Change the value of self.minimum in the background."""
        self.minimum.blockSignals(True)
        self.minimum.setValue(value)
        self.minimum.blockSignals(False)
        # the spin box' signals are blocked, so the sliders are moved here
        self.sync_contrast_sliders()

    def silent_maximum_update(self, value: float) -> None:
        """Change the value of self.maximum in the background."""
        self.maximum.blockSignals(True)
        self.maximum.setValue(value)
        self.maximum.blockSignals(False)
        self.sync_contrast_sliders()

    def sync_contrast_sliders(self) -> None:
        """Move the contrast sliders of the dialog and of the main
        window onto the spin box values."""
        self.contrast_slider.sync()
        # built after this dialog, see ``Window._build_contrast_bar``
        window_slider = getattr(self.window, "contrast_slider", None)
        if window_slider is not None:
            window_slider.sync()

    def render_scene(self, *args, **kwargs) -> None:
        """Update scene in the main window."""
        self.window.view.update_scene()

    def set_dynamic_disp_px(self, state: bool) -> None:
        """Update scene if dynamic display pixel size is checked."""
        if state:
            self.window.view.update_scene()

    def update_histogram(self) -> None:
        """Update histogram of the rendered property based on the
        current min/max values and colors."""
        self.ax_prop.cla()

        # array of values for the rendered property
        data = self.window.view.locs[0][self.parameter.currentText()]
        # other parameters
        min_val = self.minimum_render.value()
        max_val = self.maximum_render.value()
        if max_val == min_val:
            max_val += 1e-6  # avoid zero division
        data = data[(data >= min_val) & (data <= max_val)]
        n_colors = self.color_step.value()
        colors = render.get_colors_from_colormap(
            n_colors, self.colormap_prop.currentText()
        )

        # plot
        bins = lib.calculate_optimal_bins(data, max_n_bins=1000)
        counts, bins, patches = self.ax_prop.hist(data, bins=bins)
        for patch, bin_left in zip(patches, bins):
            color_idx = int(
                n_colors * (bin_left - min_val) / (max_val - min_val)
            )
            color_idx = np.clip(color_idx, 0, n_colors - 1)
            patch.set_facecolor(colors[color_idx])
        self.ax_prop.set_xlim(min_val, max_val)
        self.ax_prop.set_xlabel("")
        self.ax_prop.set_ylabel("")
        self.ax_prop.set_yticks([])
        self.ax_prop.xaxis.offsetText.set_fontsize(4)  # scientific notation
        self.canvas_prop.draw()

    def update_scene(self, *args, **kwargs) -> None:
        """Update scene with cache."""
        self.window.view.update_scene(use_cache=True)


class ImageOverlayDialog(lib.Dialog):
    """Overlay an image (PNG or TIFF, grayscale or RGB) on the rendered
    localizations, e.g., a widefield or brightfield image of the same
    field of view. A page of a multi-page TIFF (e.g., a frame of a
    movie) can be chosen.

    The image is placed on the camera chip given by the localizations'
    metadata (``"Width"`` and ``"Height"``), see
    ``picasso.render.image_overlay``. The dialog shows both sizes and
    how the image is scaled, also when the sizes match.

    ...

    Attributes
    ----------
    alpha : np.ndarray or None
        Alpha channel of the loaded image, None if it is opaque.
    blend : QComboBox
        How the overlay is composited with the localizations.
    color : QComboBox
        Color that a grayscale image is displayed in.
    data : np.ndarray or None
        The loaded image, grayscale ``(height, width)`` or RGB
        ``(height, width, 3)``. None if no image is loaded.
    maximum, minimum : QDoubleSpinBox
        Contrast limits of a grayscale image.
    n_pages : int
        Number of pages of the loaded image (TIFF), 1 for PNG.
    opacity : QSpinBox
        Opacity of the overlay in percent.
    page : QSpinBox
        Page (1-based) of a multi-page TIFF that is shown.
    path : str or None
        Path of the loaded image.
    pixel_size : QDoubleSpinBox
        Image pixel size in nm, used by the ``"Image pixel size"``
        scaling.
    scaling : QComboBox
        How the image is scaled onto the camera chip.
    show_check : QCheckBox
        Shows or hides the overlay without unloading it.
    shift_x, shift_y : QDoubleSpinBox
        Shift of the image in nm.
    window : QMainWindow
        Instance of the main window.
    """

    DOCS_URL = docs_url("render/menu-view.html#render-overlay-image")

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Overlay image")
        self.setModal(False)
        self.data = None
        self.alpha = None
        self.path = None
        self.n_pages = 1
        self._qimage = None  # overlay converted for drawing, see _refresh

        vbox = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        vbox.addLayout(top)
        top.addWidget(lib.HelpButton(self.DOCS_URL))
        load_button = QtWidgets.QPushButton("Load image...")
        load_button.clicked.connect(self.open_image_dialog)
        top.addWidget(load_button)
        self.remove_button = QtWidgets.QPushButton("Remove")
        self.remove_button.clicked.connect(self.remove_image)
        top.addWidget(self.remove_button)
        top.addStretch()
        self.path_label = QtWidgets.QLabel("No image loaded.")
        vbox.addWidget(self.path_label)
        page_row = QtWidgets.QHBoxLayout()
        vbox.addLayout(page_row)
        self.page_label = QtWidgets.QLabel("Page:")
        page_row.addWidget(self.page_label)
        self.page = QtWidgets.QSpinBox()
        self.page.setMinimum(1)
        self.page.setToolTip("Page of the TIFF, e.g., a frame of a movie")
        self.page.valueChanged.connect(self._on_page_changed)
        page_row.addWidget(self.page)
        page_row.addStretch()

        # sizes and scaling
        self.scaling_box = QtWidgets.QGroupBox("Scaling")
        vbox.addWidget(self.scaling_box)
        scaling_vbox = QtWidgets.QVBoxLayout(self.scaling_box)
        self.sizes_label = QtWidgets.QLabel()
        scaling_vbox.addWidget(self.sizes_label)
        grid = QtWidgets.QGridLayout()
        scaling_vbox.addLayout(grid)
        grid.addWidget(QtWidgets.QLabel("Scale image:"), 1, 0)
        self.scaling = QtWidgets.QComboBox()
        self.scaling.addItems(render.OVERLAY_SCALING_MODES)
        self.scaling.setToolTip(
            "Fit to camera: largest uniform scaling that fits the image on\n"
            "the camera chip, centered.\n"
            "Stretch to camera: scales width and height independently so\n"
            "that the image covers the chip; distorts the image if the\n"
            "aspect ratios differ.\n"
            "Image pixel size: each image pixel covers its pixel size;\n"
            "the top left corners of the image and the chip coincide."
        )
        self.scaling.currentIndexChanged.connect(self._on_scaling_changed)
        grid.addWidget(self.scaling, 1, 1)
        self.pixel_size_label = QtWidgets.QLabel("Image pixel size (nm):")
        grid.addWidget(self.pixel_size_label, 2, 0)
        self.pixel_size = QtWidgets.QDoubleSpinBox()
        self.pixel_size.setRange(0.01, 1e6)
        self.pixel_size.setDecimals(2)
        self.pixel_size.setValue(130)
        self.pixel_size.valueChanged.connect(self._on_geometry_changed)
        grid.addWidget(self.pixel_size, 2, 1)
        grid.addWidget(QtWidgets.QLabel("Shift x (nm):"), 3, 0)
        self.shift_x = QtWidgets.QDoubleSpinBox()
        self.shift_y = QtWidgets.QDoubleSpinBox()
        for spin in (self.shift_x, self.shift_y):
            spin.setRange(-1e8, 1e8)
            spin.setDecimals(1)
            spin.setSingleStep(10)
            spin.valueChanged.connect(self._on_geometry_changed)
        grid.addWidget(self.shift_x, 3, 1)
        grid.addWidget(QtWidgets.QLabel("Shift y (nm):"), 4, 0)
        grid.addWidget(self.shift_y, 4, 1)
        self.result_label = QtWidgets.QLabel()
        scaling_vbox.addWidget(self.result_label)

        # display
        self.display_box = QtWidgets.QGroupBox("Display")
        vbox.addWidget(self.display_box)
        grid = QtWidgets.QGridLayout(self.display_box)
        self.show_check = QtWidgets.QCheckBox("Show overlay")
        self.show_check.setChecked(True)
        self.show_check.stateChanged.connect(self._update_scene)
        grid.addWidget(self.show_check, 0, 0, 1, 2)
        grid.addWidget(QtWidgets.QLabel("Opacity (%):"), 1, 0)
        self.opacity = QtWidgets.QSpinBox()
        self.opacity.setRange(0, 100)
        self.opacity.setValue(50)
        self.opacity.valueChanged.connect(self._update_scene)
        grid.addWidget(self.opacity, 1, 1)
        grid.addWidget(QtWidgets.QLabel("Blending:"), 2, 0)
        self.blend = QtWidgets.QComboBox()
        self.blend.addItems(render.OVERLAY_BLEND_MODES)
        self.blend.setToolTip(
            "Additive: image and localizations are summed.\n"
            "Over localizations: the image is painted over the"
            " localizations.\n"
            "Behind localizations: the localizations are painted over"
            " the image; the dimmer they are, the more the image shows"
            " through.\n"
            "Multiply: image and localizations are multiplied."
        )
        self.blend.currentIndexChanged.connect(self._update_scene)
        grid.addWidget(self.blend, 2, 1)
        # grayscale only
        self.color_label = QtWidgets.QLabel("Color:")
        grid.addWidget(self.color_label, 3, 0)
        self.color = QtWidgets.QComboBox()
        self.color.addItems(render.OVERLAY_GRAYSCALE_COLORS)
        self.color.currentIndexChanged.connect(self._refresh)
        grid.addWidget(self.color, 3, 1)
        self.minimum_label = QtWidgets.QLabel("Min. intensity:")
        grid.addWidget(self.minimum_label, 4, 0)
        self.minimum = QtWidgets.QDoubleSpinBox()
        self.maximum_label = QtWidgets.QLabel("Max. intensity:")
        grid.addWidget(self.maximum_label, 5, 0)
        self.maximum = QtWidgets.QDoubleSpinBox()
        for spin in (self.minimum, self.maximum):
            spin.setDecimals(0)
            spin.valueChanged.connect(self._refresh)
        grid.addWidget(self.minimum, 4, 1)
        grid.addWidget(self.maximum, 5, 1)
        self.reset_contrast_button = QtWidgets.QPushButton("Reset contrast")
        self.reset_contrast_button.clicked.connect(self.reset_contrast)
        grid.addWidget(self.reset_contrast_button, 6, 1)

        vbox.addStretch()
        self._update_widgets()

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self._update_labels()  # the loaded localizations may have changed

    @property
    def is_grayscale(self) -> bool:
        """True if the loaded image is grayscale."""
        return self.data is not None and self.data.ndim == 2

    @property
    def active(self) -> bool:
        """True if an image is loaded and shown."""
        return self.data is not None and self.show_check.isChecked()

    def open_image_dialog(self) -> None:
        """Ask for a PNG or TIFF image and load it."""
        directory = (
            os.path.dirname(self.window.view.locs_paths[0])
            if self.window.view.locs_paths
            else ""
        )
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load image to overlay",
            directory,
            filter="Images (*.png *.tif *.tiff)",
        )
        if path:
            self.load_image(path)

    def load_image(self, path: str) -> None:
        """Load an image (the first page of a multi-page TIFF), reset
        its contrast and show the dialog, so that the image and camera
        sizes and the scaling are seen.

        Parameters
        ----------
        path : str
            Path to a PNG or TIFF image.
        """
        try:
            n_pages = render.count_image_pages(path)
            data, alpha = render.load_overlay_image(path)
        except Exception as e:
            QtWidgets.QMessageBox.warning(
                self, "Overlay image", f"Could not load {path}:\n{e}"
            )
            return
        self.data, self.alpha, self.path = data, alpha, path
        self.n_pages = n_pages
        self.page.blockSignals(True)
        self.page.setMaximum(n_pages)
        self.page.setValue(1)
        self.page.setSuffix(f" of {n_pages}")
        self.page.blockSignals(False)
        self.path_label.setText(os.path.basename(path))
        self.path_label.setToolTip(path)
        pixelsizes = self.window.view.pixelsizes
        if pixelsizes and pixelsizes[0] is not None:  # the camera's
            self.pixel_size.blockSignals(True)
            self.pixel_size.setValue(pixelsizes[0])
            self.pixel_size.blockSignals(False)
        self.show_check.blockSignals(True)
        self.show_check.setChecked(True)
        self.show_check.blockSignals(False)
        self._update_widgets()
        self.reset_contrast()  # also redraws
        self.show()
        self.raise_()

    def _on_page_changed(self, page: int) -> None:
        """Show another page of the TIFF, keeping the contrast so that
        frames of a movie can be compared."""
        try:
            data, alpha = render.load_overlay_image(self.path, page - 1)
        except Exception as e:
            QtWidgets.QMessageBox.warning(
                self, "Overlay image", f"Could not load page {page}:\n{e}"
            )
            return
        kept = self.data is not None and (
            data.shape == self.data.shape and data.dtype == self.data.dtype
        )
        self.data, self.alpha = data, alpha
        self._update_widgets()
        if kept:
            self._refresh()
        else:
            self.reset_contrast()

    def remove_image(self) -> None:
        """Unload the image."""
        self.data = self.alpha = self.path = self._qimage = None
        self.n_pages = 1
        self.path_label.setText("No image loaded.")
        self.path_label.setToolTip("")
        self._update_widgets()
        self._update_scene()

    def reset_contrast(self) -> None:
        """Set the contrast of a grayscale image to its full range."""
        if self.is_grayscale:
            finite = self.data[np.isfinite(self.data)]
            lo = float(finite.min()) if finite.size else 0.0
            hi = float(finite.max()) if finite.size else 1.0
            if np.issubdtype(self.data.dtype, np.integer):
                limits = np.iinfo(self.data.dtype)
                bottom, top, decimals = limits.min, limits.max, 0
            else:  # floats: enough decimals to resolve the range
                span = max(hi - lo, 1e-12)
                bottom, top = -1e12, 1e12
                decimals = int(np.clip(3 - np.floor(np.log10(span)), 0, 12))
            for spin, value in ((self.minimum, lo), (self.maximum, hi)):
                spin.blockSignals(True)
                spin.setDecimals(decimals)
                spin.setRange(float(bottom), float(top))
                spin.setSingleStep(10.0**-decimals if decimals else 1.0)
                spin.setValue(value)
                spin.blockSignals(False)
        self._refresh()

    def _update_widgets(self) -> None:
        """Show only the widgets that apply to the loaded image and the
        selected scaling."""
        loaded = self.data is not None
        self.remove_button.setEnabled(loaded)
        self.scaling_box.setEnabled(loaded)
        self.display_box.setEnabled(loaded)
        multi_page = loaded and self.n_pages > 1
        self.page_label.setVisible(multi_page)
        self.page.setVisible(multi_page)
        pixel_mode = self.scaling.currentText() == "Image pixel size"
        self.pixel_size_label.setVisible(pixel_mode)
        self.pixel_size.setVisible(pixel_mode)
        for widget in (
            self.color_label,
            self.color,
            self.minimum_label,
            self.minimum,
            self.maximum_label,
            self.maximum,
            self.reset_contrast_button,
        ):
            widget.setVisible(self.is_grayscale)
        self._update_labels()

    def _movie_size(self) -> tuple[float, float] | None:
        """Height and width of the field of view (nm), None if no
        localizations are loaded."""
        if not self.window.view.infos:
            return None
        return self.window.view.movie_size()

    def _update_labels(self) -> None:
        """Describe the image and camera sizes and the scaling."""
        if self.data is None:
            self.sizes_label.setText("")
            self.result_label.setText("")
            return
        image_height, image_width = self.data.shape[:2]
        kind = "grayscale" if self.is_grayscale else "RGB"
        if self.is_grayscale:
            dtype = self.data.dtype
            kind += f", {dtype.itemsize * 8}-bit"
            if np.issubdtype(dtype, np.floating):
                kind += " float"
            elif np.issubdtype(dtype, np.signedinteger):
                kind += " signed"
        text = f"Image: {image_width} x {image_height} px ({kind})."
        movie_size = self._movie_size()
        if movie_size is None:
            self.sizes_label.setText(
                text + "\nLoad localizations to place the image."
            )
            self.result_label.setText("")
            return
        movie_height, movie_width = movie_size
        infos = self.window.view.infos
        camera_width = max(_camera_size(info, 0) for info in infos)
        camera_height = max(_camera_size(info, 1) for info in infos)
        text += (
            f"\nCamera (localizations' metadata): {camera_width:g} x "
            f"{camera_height:g} px ({movie_width:g} x {movie_height:g} nm)."
        )
        if (image_width, image_height) == (camera_width, camera_height):
            text += "\nThe sizes match."
        else:
            text += "\nThe sizes differ; choose how to scale the image."
        self.sizes_label.setText(text)
        x, y, width, height = self.extent()
        sx = width / image_width
        sy = height / image_height
        half_px = self.window.view.pixelsizes[0] / 2
        self.result_label.setText(
            f"One image pixel = {sx:.4g} x {sy:.4g} nm.\n"
            f"Top left corner at x = {x:.4g}, y = {y:.4g} nm\n"
            f"(the chip's corner is at {-half_px:.4g}, {-half_px:.4g})."
        )
        self.result_label.setToolTip(
            "A localization at x = 0 lies at the center of the first "
            "camera pixel, so the camera chip starts half a camera pixel "
            "before 0."
        )

    def extent(self) -> tuple[float, float, float, float] | None:
        """``(x, y, width, height)`` of the image in nm, None if no image
        or no localizations are loaded."""
        movie_size = self._movie_size()
        if self.data is None or movie_size is None:
            return None
        # the chip of the first channel, whose frame is displayed
        return render.overlay_extent(
            self.data.shape,
            self.window.view.infos[0],
            self.scaling.currentText(),
            scale=self.pixel_size.value(),
            shift=(self.shift_x.value(), self.shift_y.value()),
        )

    def _on_scaling_changed(self, *args) -> None:
        self._update_widgets()
        self._update_scene()

    def _on_geometry_changed(self, *args) -> None:
        self._update_labels()
        self._update_scene()

    def _refresh(self, *args) -> None:
        """Convert the image for drawing (after a contrast or color
        change) and redraw."""
        if self.data is None:
            self._qimage = None
        else:
            contrast = None
            color = (1.0, 1.0, 1.0)
            if self.is_grayscale:
                contrast = (self.minimum.value(), self.maximum.value())
                color = render.OVERLAY_GRAYSCALE_COLORS[
                    self.color.currentText()
                ]
            self._qimage = render.overlay_to_qimage(
                self.data, self.alpha, contrast=contrast, color=color
            )
        self._update_scene()

    def _update_scene(self, *args) -> None:
        self.window.view.update_scene(use_cache=True)

    def draw(
        self,
        image: QtGui.QImage,
        viewport: tuple[tuple[float, float], tuple[float, float]],
    ) -> QtGui.QImage:
        """Draw the overlay onto rendered localizations if it is shown.

        Parameters
        ----------
        image : QImage
            Image containing rendered localizations.
        viewport : tuple
            Field of view shown in ``image``, ``((y_min, x_min),
            (y_max, x_max))``.

        Returns
        -------
        image : QImage
            Image with the drawn overlay.
        """
        extent = self.extent()
        if not self.active or self._qimage is None or extent is None:
            return image
        return render.draw_image_overlay(
            image,
            viewport,
            self._qimage,
            extent,
            opacity=self.opacity.value() / 100,
            blend=self.blend.currentText(),
            color_range=self.window.view._color_range,
        )

    def export_info(self) -> dict:
        """Settings of the shown overlay for the metadata of an exported
        image; empty if no overlay is shown."""
        extent = self.extent()
        if not self.active or extent is None:
            return {}
        mode = self.scaling.currentText()
        info = {
            "Overlay image": self.path,
        }
        if self.n_pages > 1:
            info["Overlay image page"] = self.page.value()
        info["Overlay scaling"] = mode
        if mode == "Image pixel size":
            info["Overlay image pixel size (nm)"] = self.pixel_size.value()
        info["Overlay shift (x, y; nm)"] = [
            self.shift_x.value(),
            self.shift_y.value(),
        ]
        info["Overlay extent (X, Y, Width, Height; nm)"] = [
            float(_) for _ in extent
        ]
        info["Overlay opacity (%)"] = self.opacity.value()
        info["Overlay blending"] = self.blend.currentText()
        if self.is_grayscale:
            info["Overlay color"] = self.color.currentText()
            info["Overlay min. intensity"] = self.minimum.value()
            info["Overlay max. intensity"] = self.maximum.value()
        return info


class SlicerDialog(lib.Dialog):
    """Customize slicing 3D data in z axis.

    ...

    Attributes
    ----------
    bins : np.array
        Contains bins used in plotting the histogram.
    canvas : FigureCanvas
        Contains the histogram of number of locs in slices.
    colors : list
        Contains rgb channels for each localization channel.
    export_button : QPushButton
        Click to export slices into .tif files.
    full_check : QCheckBox
        Tick to save the whole FOV, untick to save only the current
        viewport.
    patches : list
        Contains plt.artists used in creating histograms.
    pick_slice : QDoubleSpinBox
        Contains slice thickness (nm).
    separate_check : QCheckBox
        Tick to save channels separately when exporting slice.
    sl : QSlider
        Points to the slice to be displayed.
    slicer_cache : dict
        Contains QPixmaps that have been drawn for each slice.
    slicermax : float
        Upper z bound of the displayed slice (nm).
    slicermin : float
        Lower z bound of the displayed slice (nm).
    slicerposition : int or None
        Current position of self.sl, None before the histogram is
        calculated.
    slicer_radio_button : QCheckBox
        Tick to slice locs.
    window : QMainWindow
        Instance of the main window.
    zcoord : list
        z coordinates of each channel of localization (nm). Added when
        loading each channel (see View.add).
    """

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window)
        self.window = window
        self.setWindowTitle("3D Slicer")
        self.setModal(False)
        self.setMinimumSize(550, 690)  # to display the histogram
        vbox = QtWidgets.QVBoxLayout(self)
        slicer_groupbox = QtWidgets.QGroupBox("Slicer Settings")

        vbox.addWidget(slicer_groupbox)
        slicer_grid = QtWidgets.QGridLayout(slicer_groupbox)
        thickness_label = QtWidgets.QLabel("Slice thickness (nm):")
        thickness_label.setToolTip(
            "Select the thickness of each z slice in nm."
        )
        slicer_grid.addWidget(thickness_label, 0, 0)
        self.pick_slice = QtWidgets.QDoubleSpinBox()
        self.pick_slice.setRange(0.01, 99999)
        self.pick_slice.setValue(50)
        self.pick_slice.setSingleStep(1)
        self.pick_slice.setDecimals(2)
        self.pick_slice.setKeyboardTracking(False)
        self.pick_slice.valueChanged.connect(self.on_pick_slice_changed)
        slicer_grid.addWidget(self.pick_slice, 0, 1)

        self.sl = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.sl.setToolTip("Select the z slice to be displayed.")
        self.sl.setMinimum(0)
        self.sl.setMaximum(50)
        self.sl.setValue(25)
        self.sl.setTickPosition(QtWidgets.QSlider.TickPosition.TicksBelow)
        self.sl.setTickInterval(1)
        self.sl.valueChanged.connect(self.on_slice_position_changed)
        slicer_grid.addWidget(self.sl, 1, 0, 1, 2)

        self.figure = Figure(figsize=(3, 3), constrained_layout=True)
        self.ax = self.figure.subplots()
        self.canvas = FigureCanvas(self.figure)
        slicer_grid.addWidget(self.canvas, 2, 0, 1, 2)

        self.slicer_radio_button = QtWidgets.QCheckBox("Slice Dataset")
        self.slicer_radio_button.setToolTip(
            "Render the selected z slice in the main window?"
        )
        self.slicer_radio_button.stateChanged.connect(self.toggle_slicer)
        slicer_grid.addWidget(self.slicer_radio_button, 3, 0)

        self.separate_check = QtWidgets.QCheckBox("Export channels separate")
        self.separate_check.setToolTip(
            "Save each channel separately when exporting slices?"
        )
        slicer_grid.addWidget(self.separate_check, 4, 0)
        self.full_check = QtWidgets.QCheckBox("Export full image")
        self.full_check.setToolTip(
            "Save the full field of view when exporting slices,\n"
            "otherwise only the current viewport is saved."
        )
        slicer_grid.addWidget(self.full_check, 5, 0)
        self.export_button = QtWidgets.QPushButton("Export Slices")
        self.export_button.setToolTip(
            "Save all z slices as .tif files in the selected folder."
        )
        self.export_button.setAutoDefault(False)
        self.export_button.clicked.connect(self.export_stack)
        slicer_grid.addWidget(self.export_button, 6, 0)

        # slice bounds are set in on_slice_position_changed; until then
        # slicing keeps all localizations
        self.bins = np.array([])
        self.patches = []
        self.slicer_cache = {}
        self.slicermin = -np.inf
        self.slicermax = np.inf
        self.slicerposition = None

    @property
    def zcoord(self) -> list:
        """z coordinates of each channel of the main window (an empty
        list for a channel without z)."""
        return [
            locs["z"] if "z" in locs.columns else []
            for locs in self.window.view.locs
        ]

    def initialize(self) -> None:
        """Called when the dialog is open, calculate the histograms and
        show the dialog."""
        self.calculate_histogram()
        self.slicer_radio_button.setChecked(True)
        self.show()

    def calculate_histogram(self) -> None:
        """Calculate the histograms of z coordinates of each channel."""
        slice_thickness = self.pick_slice.value()
        self.ax.clear()

        # get colors for each channel (from dataset dialog)
        self.colors = [
            list(self.window.dataset_dialog.legend_color(i))
            for i in range(len(self.window.dataset_dialog.colordisp_all))
        ]

        # get bins, starting with minimum z and ending above maximum z,
        # so that there is always at least one slice and every loc
        # falls into a slice [bins[i], bins[i + 1])
        z_all = np.hstack(self.zcoord)
        z_min = np.amin(z_all)
        n_slices = int((np.amax(z_all) - z_min) // slice_thickness) + 1
        self.bins = z_min + slice_thickness * np.arange(n_slices + 1)

        # plot histograms
        self.patches = []
        for i in range(len(self.zcoord)):
            _, _, patches = self.ax.hist(
                self.zcoord[i],
                self.bins,
                density=True,
                facecolor=self.colors[i],
                alpha=0.5,
            )
            self.patches.append(patches)

        self.ax.set_xlabel("Z position (nm)")
        self.ax.set_ylabel("Rel. frequency")
        self.ax.set_title("No. of localizations per z slice")
        # reset cache
        self.slicer_cache = {}

        # valueChanged is not emitted if the slider value does not
        # change, so block it and update the slice bounds explicitly
        self.sl.blockSignals(True)
        self.sl.setMaximum(len(self.bins) - 2)
        self.sl.setValue((len(self.bins) - 1) // 2)
        self.sl.blockSignals(False)
        self.on_slice_position_changed(self.sl.value())

    def on_pick_slice_changed(self) -> None:
        """Modify histograms when slice thickness changes."""
        # reset cache
        self.calculate_histogram()

    def toggle_slicer(self) -> None:
        """Update scene in the main window when slicing is called."""
        self.window.view.update_scene()

    def on_slice_position_changed(self, position: int) -> None:
        """Change properties and update scene in the main window."""
        for i in range(len(self.zcoord)):
            for patch in self.patches[i]:
                patch.set_facecolor(self.colors[i])
            self.patches[i][position].set_facecolor("black")
        self.slicerposition = position
        self.canvas.draw()
        self.slicermin = self.bins[position]
        self.slicermax = self.bins[position + 1]
        self.window.view.update_scene_slicer()

    def _export_stack_individually(self, base: str) -> None:
        checks = self.window.dataset_dialog.checks
        shown = [check.isChecked() for check in checks]
        # Uncheck all
        for check in checks:
            check.setChecked(False)

        for j in range(len(self.window.view.locs)):
            # load a single channel
            self.window.dataset_dialog.checks[j].setChecked(True)
            progress = lib.ProgressDialog(
                "Exporting slices..", 0, self.sl.maximum(), self
            )
            progress.set_value(0)
            progress.show()

            # save each channel one by one
            for i in range(self.sl.maximum() + 1):
                self.sl.setValue(i)
                out_path = f"{base}_Z{i:03d}_CH{j + 1:03d}.tif"
                if self.full_check.isChecked():  # full FOV
                    viewport = self.window.view.full_fov_viewport()
                    qimage = self.window.view.render_scene(
                        cache=False, viewport=viewport
                    )
                    gray = qimage.convertToFormat(
                        QtGui.QImage.Format.Format_RGB16
                    )
                else:  # current FOV
                    gray = self.window.view.qimage.convertToFormat(
                        QtGui.QImage.Format.Format_RGB16
                    )
                gray.save(out_path)
                progress.set_value(i)
            progress.close()
            self.window.dataset_dialog.checks[j].setChecked(False)
        # show the channels that were shown before
        for check, was_shown in zip(checks, shown):
            check.setChecked(was_shown)

    def _export_stacks_together(self, base: str) -> None:
        progress = lib.ProgressDialog(
            "Exporting slices..", 0, self.sl.maximum(), self
        )
        progress.set_value(0)
        progress.show()
        for i in range(self.sl.maximum() + 1):
            self.sl.setValue(i)
            out_path = f"{base}_Z{i:03d}_CH001.tif"
            if self.full_check.isChecked():  # full FOV
                viewport = self.window.view.full_fov_viewport()
                qimage = self.window.view.render_scene(
                    cache=False, viewport=viewport
                )
                qimage.save(out_path)
            else:  # current FOV
                self.window.view.qimage.save(out_path)
            progress.set_value(i)
        progress.close()

    def export_stack(self) -> None:
        """Save all slices as .tif files."""
        # get filename for saving
        try:
            base, ext = os.path.splitext(self.window.view.locs_paths[0])
        except AttributeError:
            return
        out_path = f"{base}.tif"
        path, ext = lib.get_save_filename_ext_dialog(
            self, "Save z slices", out_path, filter="*.tif"
        )
        if path:
            base, ext = os.path.splitext(path)
            # the slices are exported with the text sizes they always
            # had, not those of the windows; the cache holds slices
            # drawn for the screen
            self.slicer_cache = {}
            with theme.unscaled_text():
                if self.separate_check.isChecked():  # each channel alone
                    self._export_stack_individually(base)
                else:  # all channels at once
                    self._export_stacks_together(base)
            self.slicer_cache = {}
            self.window.view.update_scene()

    def closeEvent(self, event: QtCore.QCloseEvent):
        """Unslice data."""
        self.slicer_radio_button.setChecked(False)
        event.accept()

    def reject(self, *args, **kwargs):
        """Unslice data if the dialog is closed with the escape key."""
        self.close()


class _LoadCanceledError(Exception):
    """Raised inside the loading worker to abort the current file.

    Not a ``RuntimeError``, which ``picasso.io`` catches while it scans
    a file."""


class _LoadProgress(lib.MockProgress):
    """Progress tracker of ``LocsLoadWorker``: forwards the read progress
    within the current file as ``(done, total)`` and doubles as the
    mid-file cancellation point.

    Parameters
    ----------
    worker : LocsLoadWorker
        The worker whose ``subprogress`` signal is emitted and whose
        cancel flag is checked.
    """

    def __init__(self, worker: "LocsLoadWorker") -> None:
        super().__init__()
        self.worker = worker

    def set_value(self, value, *args, **kwargs) -> None:
        """Emit ``(value, maximum)``, or abort the read if the worker
        was canceled.

        Raises
        ------
        _LoadCanceledError
            If the worker was canceled.
        """
        if self.worker._canceled:
            raise _LoadCanceledError
        self.worker.subprogress.emit(int(value), int(self.maximum()))


def _read_locs_file(
    path: str,
    pixelsize: float | None = None,
    progress: lib.Progress | Literal["console"] | None = None,
    *,
    average_traces: bool = False,
) -> tuple[pd.DataFrame, list[dict]]:
    """Read localizations and metadata from a given path, either Picasso
    (.hdf5), ThunderSTORM (.csv), SMAP (_sml.mat), PyME (.h5r, .hdf) or
    MINFLUX (pyMINFLUX .pmx, MINFLUX .csv) format.

    Contains no GUI code, so it can run on a background thread, see
    ``LocsLoadWorker``.

    Parameters
    ----------
    path : str
        Path to the localization file.
    pixelsize : float or None, optional
        Camera pixel size (nm), required for the .csv and _sml.mat
        formats, which do not store it, for PyME files that do not
        store it, and for .hdf5 files written before Picasso 1.0 (in
        camera pixels) whose metadata has no ``Pixelsize``; see
        ``io.load_locs``.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``, that reports the
        localizations read (.hdf5 only, which is read in blocks, see
        ``io.load_locs``); raising inside its ``set_value`` aborts the
        read. Default is None.
    average_traces : bool, optional
        Whether to read one localization per MINFLUX trace (pyMINFLUX
        files only, see ``io.import_minflux``). Default is False.

    Returns
    -------
    locs : pd.DataFrame
        Loaded localizations.
    info : list of dict
        Loaded metadata.
    """
    if path.endswith(".hdf5"):  # standard Picasso localization file
        return io.load_locs(path, pixelsize=pixelsize, progress=progress)
    elif io.is_minflux_file(path):  # pyMINFLUX .pmx or MINFLUX .csv
        return io.import_minflux(path, average_traces=average_traces)
    elif path.endswith(".csv"):  # ThunderSTORM localization file
        return io.import_ts(path, pixelsize)
    elif path.endswith(".mat"):  # SMAP localization file
        return io.import_smap(path, pixelsize)
    elif io.is_pyme_file(path):  # PyME localization file
        return io.import_pyme(path, pixelsize)
    raise ValueError(
        "Unsupported file format. Please load a .hdf5 (Picasso), "
        ".csv (ThunderSTORM), _sml.mat (SMAP), .h5r/.hdf (PyME) or "
        ".pmx/.csv (MINFLUX) file."
    )


def _legacy_locs_without_pixelsize(path: str) -> bool:
    """Whether ``path`` is a localization .hdf5 file written before
    Picasso 1.0 (in camera pixels) whose metadata has no ``Pixelsize``,
    so that converting it to nm needs the user's input (see
    ``io.load_locs``)."""
    if not path.endswith(".hdf5"):
        return False
    try:
        if not legacy.needs_conversion(path):
            return False
        info = io.load_info(path)
    except Exception:  # unreadable: reported when the file is read
        return False
    return lib.get_from_metadata(info, "Pixelsize") is None


def _read_locs_channels(
    path: str,
    pixelsize: float | None = None,
    progress: lib.Progress | Literal["console"] | None = None,
    *,
    average_traces: bool = False,
) -> list[tuple[str, pd.DataFrame, list[dict]]]:
    """Read the channel(s) stored in a localization file, see
    ``_read_locs_file``. A PyME file holds one channel per ``probe``
    value (see ``io.split_pyme_channels``), a pyMINFLUX file one per
    fluorophore (see ``io.split_minflux_channels``), any other file one
    channel.

    Returns
    -------
    channels : list of tuples
        ``(path, locs, info)`` per channel; the path of a channel split
        from a PyME file is ``<base>_probe<k><ext>``, from a pyMINFLUX
        file ``<base>_<fluorophore><ext>``.
    """
    locs, info = _read_locs_file(
        path, pixelsize, progress=progress, average_traces=average_traces
    )
    if io.is_pyme_file(path):
        return io.split_pyme_channels(path, locs, info)
    if io.is_minflux_file(path):
        return io.split_minflux_channels(path, locs, info)
    return [(path, locs, info)]


class _ThreadLogRecords(logging.Handler):
    """Collect the warnings logged on the current thread, e.g., those of
    ``picasso.io`` about the localizations dropped while a file is read,
    so the GUI can show them (see ``LocsLoadWorker``).

    Records of other threads are passed on to ``logging.lastResort``
    when no other handler would take them, as without this handler.

    Parameters
    ----------
    dropped_percent : float, optional
        The warning about dropped localizations is collected only if
        more than this percentage of the file's localizations was
        dropped. Default is 0, i.e., always.
    """

    def __init__(self, dropped_percent: float = 0.0) -> None:
        super().__init__(logging.WARNING)
        self.thread = threading.get_ident()
        self.dropped_percent = dropped_percent
        self.messages = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread == self.thread:
            fraction = getattr(record, io._DROPPED_FRACTION_ATTR, None)
            if fraction is not None and 100 * fraction <= self.dropped_percent:
                return
            self.messages.append(record.getMessage())
        elif not logging.getLogger().handlers and logging.lastResort:
            logging.lastResort.handle(record)


class LocsLoadWorker(QtCore.QObject):
    """Read localization files off the GUI thread, one file per channel.

    Reading a localization file and building its spatial index take many
    seconds for large datasets. Doing so on the main thread blocks Qt's
    event loop, i.e. Picasso Render (including its file dialogs) freezes
    until the last file is in. This worker does both on a background
    thread instead and hands each finished file to the GUI thread via
    ``loaded``.

    The worker shows no dialogs: the camera pixel size is asked for on
    the GUI thread *before* the worker starts (see
    ``View._prompt_pixelsize``), errors are reported via ``failed`` and
    the warnings logged while a file is read (e.g., about localizations
    that were dropped, if more than ``Dropped localizations warning
    (%)`` of the user settings were) via ``warned``, such that the GUI
    thread displays the message box.

    Parameters
    ----------
    jobs : list of tuple
        One ``(path, pixelsize)`` tuple per file to load; ``pixelsize``
        is None for files that store it themselves (.hdf5 with a
        ``Pixelsize`` in the metadata, most PyME files) and for
        pyMINFLUX files. A PyME or pyMINFLUX file may hold several
        channels, each emitted via ``loaded``.
    average_traces : bool, optional
        Whether to load one localization per MINFLUX trace from
        pyMINFLUX files (see ``io.import_minflux``). Default is False.
    """

    progress = QtCore.pyqtSignal(int, str)  # index, filename
    # progress within the current file: (done, total) localizations
    subprogress = QtCore.pyqtSignal(int, int)
    # the current file has been read and its spatial index is being
    # built (no saved one to reuse); the build reports no progress
    indexing = QtCore.pyqtSignal(str)  # filename
    # path, locs, info, render index
    loaded = QtCore.pyqtSignal(str, object, object, object)
    failed = QtCore.pyqtSignal(str, str)  # path, error message
    warned = QtCore.pyqtSignal(str, str)  # path, warning message(s)
    finished = QtCore.pyqtSignal()

    def __init__(
        self,
        jobs: list[tuple[str, float | None]],
        *,
        average_traces: bool = False,
    ) -> None:
        super().__init__()
        self.jobs = jobs
        self.average_traces = average_traces
        self._canceled = False
        # read here, on the GUI thread, as it may write the settings
        self.dropped_percent = dropped_locs_warning_setting()

    def cancel(self) -> None:
        """Request cancellation; takes effect at the next block of
        localizations read, i.e. also within a file."""
        self._canceled = True

    def _try_load_file(self, path: str, pixelsize):
        """Load one file's channel(s), see ``_read_locs_channels``.

        Returns
        -------
        list of tuples or None
            ``(path, locs, info)`` per channel, or None if a handled
            error was emitted to ``self.failed`` and the caller should
            skip this file.

        Raises
        ------
        _LoadCanceledError
            Propagated so the caller can stop the whole run.
        """
        records = _ThreadLogRecords(self.dropped_percent)
        io_log = logging.getLogger(io.__name__)
        io_log.addHandler(records)
        try:
            return _read_locs_channels(
                path,
                pixelsize,
                progress=_LoadProgress(self),
                average_traces=self.average_traces,
            )
        except _LoadCanceledError:
            raise
        except io.NoMetadataFileError:
            self.failed.emit(
                path,
                "Could not find metadata. Neither the .yaml metadata "
                "file nor metadata embedded in the file itself could "
                "be read.",
            )
            return None
        except KeyError:
            self.failed.emit(path, "File does not contain localizations.")
            return None
        except Exception as e:  # noqa: BLE001 - reported to the GUI
            self.failed.emit(path, str(e))
            return None
        finally:
            io_log.removeHandler(records)
            if records.messages:
                self.warned.emit(path, "\n\n".join(records.messages))

    def _load_render_index(self, path: str, locs, info):
        """Render index for ``locs``, loaded from ``path`` if it
        still describes them, else built from scratch; None on any
        failure to load or build one."""
        try:
            render_index = spatial_index.load_render_index(path, locs, info)
            if render_index is None:
                self.indexing.emit(os.path.basename(path))
                render_index = spatial_index.build_render_index(locs, info)
        except Exception:
            render_index = None
        return render_index

    def run(self) -> None:
        """Load each file in turn, emitting ``loaded`` for each one."""
        for i, (path, pixelsize) in enumerate(self.jobs):
            if self._canceled:
                break
            self.progress.emit(i, os.path.basename(path))
            try:
                result = self._try_load_file(path, pixelsize)
            except _LoadCanceledError:
                break
            if result is None:
                continue
            for channel_path, locs, info in result:
                if self._canceled:
                    break
                render_index = self._load_render_index(
                    channel_path, locs, info
                )
                if self._canceled:
                    break
                self.loaded.emit(channel_path, locs, info, render_index)
        self.finished.emit()


#: ``auto`` interactive previews render at least this many
#: localizations of the visible population...
INTERACTION_SUBSAMPLE_AUTO = 500_000
#: ...and at least this fraction of it, so faint structures of large
#: datasets stay visible while panning (the ``interaction_subsample``
#: key in ``settings["Render"]`` overrides both with a fixed count)
INTERACTION_SUBSAMPLE_FRACTION = 0.1

#: fraction per side rendered beyond the visible viewport, so pans and
#: zoom-outs within the margin reveal already-rendered pixels instantly
#: (asynchronous GUI renders only — exports stay exact-viewport)
VIEWPORT_MARGIN = 0.15

#: metadata keys accumulating the shift of a channel done with the
#: Move tool (nm), not including ``lib.CANVAS_OFFSET_KEYS``
MANUAL_SHIFT_KEYS = ("Manual shift x (nm)", "Manual shift y (nm)")


def _expand_viewport(
    viewport: tuple, margin: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    """``viewport`` grown symmetrically by ``margin`` per side."""
    (y_min, x_min), (y_max, x_max) = viewport
    dy = (y_max - y_min) * margin
    dx = (x_max - x_min) * margin
    return ((y_min - dy, x_min - dx), (y_max + dy, x_max + dx))


def _statistic_channels(spec: dict, params: dict) -> list[int]:
    """The channels a spatial statistic (``spec``, see
    ``SPATIAL_STATISTICS``) is computed of, from the parameters of
    ``SpatialStatisticDialog``: the checked channels of a multichannel
    statistic, else the channel and, if chosen, the partner."""
    if spec["multichannel"]:
        return params["channels"]
    if params["partner"] is None:
        return [params["channel"]]
    return [params["channel"], params["partner"]]


def _join_names(names: list[str]) -> str:
    """``names`` as in a sentence: "a", "a and b" or "a, b and c"."""
    if len(names) > 2:
        return ", ".join(names[:-1]) + " and " + names[-1]
    return " and ".join(names)


def _permute_channels(items: list, order: list[int]) -> None:
    """Reorder the per-channel list ``items`` in place, the item at
    index ``order[k]`` moving to index ``k`` (see
    ``View.reorder_channels``); a list of another length is left
    alone."""
    if len(items) == len(order):
        items[:] = [items[old] for old in order]


class View(QtWidgets.QLabel, idle.SpillableChannels):
    """Display localization datasets. Render localizations and draw
    objects on top, such as scale bar, legend, etc.

    ...

    Attributes
    ----------
    custom_cmap : np.array
        Custom colormap loaded from .npy, see ``DisplaySettingsDialog``.
    _drift : list
        Contains pd.DataFrames with drift info for each channel, None if
        no drift found/calculated.
    _driftfiles : list
        Contains paths to drift .txt files for each channel.
    group_color : np.array
        Important for single channel data with group info (picked or
        clustered locs); contains an integer index for each loc
        defining its color.
    history : render_undo.History
        The steps that changed the localizations, for File > Undo and
        Redo, see ``undo_step``.
    image : np.array
        Unprocessed image of rendered localizations
    index_blocks : list
        Contains tuples with info about indexed locs for each channel,
        None if not calculated yet.
    infos : list of dicts
        Contains a dictionary with metadata for each channel.
    locs : list of pd.DataFrames
        Contains a pd.DataFrame with localizations for each channel.
    locs_paths : list
        Contains a str defining the path for each channel.
    median_lp : float
        Median theoretical lateral localization precision of the first
        locs file (nm).
    _mode : {'Zoom', 'Pick', 'Measure', 'Move'}
        Defines current mode (zoom, pick, measure or move), use in
        mouseEvents.
    n_locs : int
        Number of localizations loaded; if multichannel, the sum is
        given.
    _pan : bool
        Indicates if image is currently panned.
    pan_start_x, pan_start_y : float
        x and y coordinates of panning's starting position.
    _picks : list
        (Property) Contains the coordinates of current picks (nm).
        Assigned directly, the picks take the shape and size of the pick
        tool; ``_set_picks`` sets their own. Each pick is
        ``(x, y)`` for circles and squares, ``((x_start, y_start),
        (x_end, y_end))`` center-axis points for rectangles, a list of
        vertices for polygons, the two opposite corners
        ``((x0, y0), (x1, y1))`` for boxes, and a list of
        ``(width, path)`` strokes for brush picks.
    _pick_shape : {"Circle", "Rectangle", "Polygon", "Square", "Box", "Brush"}
        Shape of the pick tool, i.e., of new picks.
    _pick_shapes : list of str
        Shape of each pick in ``_picks``.
    _pick_size : float or None
        (Property) Size of new picks in nm, from ``ToolsSettingsDialog``;
        None for polygonal, box and brush picks, which carry their own
        extent. Diameter for circular picks, side length for square
        picks and width for rectangular picks.
    _pick_sizes : list of float or None
        Size of each pick in ``_picks`` (nm), see ``_pick_size``.
    pixelsizes : list of floats
        (Property) Camera pixel size (nm) of each channel, from its
        metadata (``Pixelsize``).
    _pixmap : QPixMap
        Pixmap currently displayed.
    _points : list
        Coordinates of the points of the measurement set currently
        being drawn (connected by lines with live distances).
    _point_sets : list
        Finalized measurement sets, each a list of point coordinates.
        Kept separate so lines and distances are only drawn within a
        set, not across sets.
    _measure_following : bool
        True while the cursor is followed live and left clicks extend
        the current set. Set to False (frozen) by the first right click
        so a new set can be started; a further right click then deletes
        the last finalized set.
    qimage : QImage
        Current image of rendered locs, picks and other drawings.
    qimage_no_picks : QImage
        Current image of rendered locs without picks and measuring
        points.
    rectangle_pick_current_x, rectangle_pick_current_y : float
        x and y coordinate of the leading edge of the drawn rectangular
        pick.
    _rectangle_pick_ongoing : bool
        Indicates if a rectangular pick is currently drawn.
    rectangle_pick_start : tuple
        (``self.rectangle_pick_start_x``, ``self.rectangle_pick_start_y``).
    rectangle_pick_start_x, rectangle_pick_start_y : float
        x and y coordinates of the starting edge of the drawn
        rectangular pick.
    render_index : list of spatial_index.RenderIndexPyramids
        For each loaded localization's channel, stores the z-order
        (Morton code) indices of localizations for efficient indexing
        of zoomed-in FOVs.
    _size_hint : tuple
        Used for size adjustment.
    _link_crosshair : tuple or None
        Cursor position (nm) of a linked window, drawn as a crosshair;
        None if not shown.
    _link_interactive : bool
        Whether the last viewport change was an interactive preview;
        passed on to linked windows.
    window : QMainWindow
        Instance of the main window.
    zoom_rectangle : lib_qt.ZoomRectangle
        The zoom-in rectangle dragged with the left button (Zoom tool)
        or Shift + left button (every tool).
    x_locs : list of pd.DataFrames or None
        Contains pd.DataFrames with locs to be rendered by property; one
        per color. None when the localizations changed since the split,
        see ``property_locs``.
    x_render_state : bool
        Indicates if rendering by property is used.
    """

    #: full renders run on a worker thread (see ``RenderWorker``); the
    #: synchronous-rendering tests disable this class-wide
    async_rendering = True

    #: signals for linked windows (``picasso.gui.render_link``): the
    #: viewport changed (argument: interactive preview), picks and
    #: overlays were redrawn, the cursor moved (nm, or None when it
    #: left the view), a redraw was requested (before it runs)
    viewport_changed = QtCore.pyqtSignal(bool)
    picks_drawn = QtCore.pyqtSignal()
    cursor_moved = QtCore.pyqtSignal(object)
    scene_requested = QtCore.pyqtSignal()

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self.zoom_rectangle = lib_qt.ZoomRectangle(self)
        self._triple_click = lib_qt.TripleClick()
        self.window = window
        self._pixmap = None
        self.locs = []
        self.infos = []
        self.locs_paths = []
        self.group_color = np.zeros(0, dtype=np.int64)
        self._mode = "Zoom"
        self._pan = False
        self._pan_button = None  # the button whose release ends a pan
        self._rectangle_pick_ongoing = False
        self._box_pick_ongoing = False
        self._brush_stroke_ongoing = False
        self._brush_stroke = []  # path being painted, in nm
        self._brush_last_pos = None  # last point added, in display px
        self._size_hint = (768, 768)
        self.n_locs = 0
        self._pick_list = []  # see ``_picks``
        self._pick_shapes = []  # shape of each pick
        self._pick_sizes = []  # size (nm) of each pick, None if sizeless
        self._points = []
        self._point_sets = []  # finalized measurement sets
        self._measure_following = True  # cursor followed live while True
        self._measure_cursor = None  # live cursor position in Measure mode
        # CBC channel names typed in this session, by channel path
        self._cbc_names: dict[str, str] = {}
        # the last plot of each spatial statistic, kept from garbage
        # collection
        self.spatial_statistic_windows: dict[str, QtWidgets.QWidget] = {}
        # Move tool: the channels being dragged, the press position and
        # the coordinates at the press (nm) and the current shift
        self._move_channels = ()
        self._move_start = None
        self._move_origin = None
        self._move_shift = (0.0, 0.0)
        self._move_cursor = None  # display position of the shift label
        self.history = render_undo.History()
        # track the cursor without a pressed button for live measuring
        self.setMouseTracking(True)
        self.index_blocks = []
        self.render_index = []
        self._drift = []
        self._driftfiles = []
        self.x_render_state = False
        self.x_locs = None
        # the currently rendered viewport; set lazily on the first
        # ``draw_scene``. Initialised here so a read before the first
        # draw (e.g. an early ``resizeEvent`` while locs load on a
        # background thread) never raises ``AttributeError``.
        self.viewport = None
        # background loading (see ``LocsLoadWorker``)
        self._load_thread = None
        self._load_worker = None
        self._load_progress = None
        # (jobs, on_finished, average_traces) requested while busy
        self._load_queue = []
        self._load_callback = None
        self._load_fit_in_view = True
        self._load_index = 0  # file currently being read
        self._load_n_steps = 0  # range of the loading progress bar
        # asynchronous rendering (see ``RenderWorker``): completed
        # renders are matched against the newest request id, so stale
        # results from superseded requests are dropped
        self._render_request_id = 0
        self._render_worker = RenderWorker()
        # deliberately unparented: a parented QThread would be destroyed
        # by Qt while still running whenever the View is torn down
        # outside closeEvent (e.g. "Remove all localizations" rebuilds
        # the view), which is a hard abort. The Python reference owns
        # it; stop_render_worker() ends it.
        self._render_thread = QtCore.QThread()
        self._render_worker.moveToThread(self._render_thread)
        self._render_worker.finished.connect(self._on_render_finished)
        self._render_thread.start()
        # interactive previews (live pan/zoom) render a subsample; the
        # refine timer follows up with a full-quality render on idle
        self._displayed_viewport = None  # viewport of the shown frame
        # the last rendered frame (covering a margin beyond the view)
        # and its viewport: every displayed frame is composed from it
        self._blit_image = None
        self._blit_viewport = None
        # colors of pixels without localizations and at the maximum
        # contrast in the last requested render, see
        # _remember_color_range
        self._color_range = (
            np.zeros(3, dtype=np.uint8),
            np.full(3, 255, dtype=np.uint8),
        )
        self._image_viewport = None  # viewport of the raw-image cache
        self._current_request_interactive = False
        self._refine_timer = QtCore.QTimer(self)
        self._refine_timer.setSingleShot(True)
        self._refine_timer.setInterval(150)
        self._refine_timer.timeout.connect(self._refine_render)
        # linked windows
        self._link_crosshair = None
        self._link_interactive = False
        # single-particle tracking: tracking, analysis and drawn tracks
        self.spt = render_spt.SPTController(self)
        # Tools > Pick by localizations and RMSD..., while open
        self.pick_candidates_window = None

    def _load_drift(self, info: list[dict]) -> pd.DataFrame | None:
        drift = None
        driftpath = lib.get_from_metadata(info, "Last driftfile")
        if driftpath is not None:
            try:
                # a drift file written before Picasso 1.0 (camera
                # pixels) belongs to the camera pixel size of the file
                drift = io.load_drift(
                    driftpath,
                    pixelsize=lib.get_from_metadata(info, "Pixelsize"),
                )
            except Exception:
                # drift already initialized before
                pass
        return drift

    def _prompt_pixelsize(self, path: str) -> float | None:
        """Ask for the camera pixel size of a file that does not store
        it (ThunderSTORM .csv, SMAP _sml.mat, PyME files without
        ``voxelsize``, files saved by Picasso before 1.0 in camera
        pixels without a ``Pixelsize`` in the metadata). None if
        canceled."""
        pixelsize, ok = QtWidgets.QInputDialog.getDouble(
            self,
            "Camera pixel size",
            f"Enter camera pixel size in nm for {os.path.basename(path)}:",
            value=self.default_pixelsize(),
            min=0.01,
            max=10000,
            decimals=2,
        )
        return pixelsize if ok else None

    def _prompt_minflux_traces(self, paths: list[str]) -> bool | None:
        """Ask whether pyMINFLUX files are loaded with every MINFLUX
        localization or one localization per trace (see
        ``io.import_minflux``). True for one per trace, None if
        canceled."""
        items = [
            "Every localization",
            "One per trace (photon-weighted mean)",
        ]
        names = ", ".join(os.path.basename(path) for path in paths)
        item, ok = QtWidgets.QInputDialog.getItem(
            self,
            "MINFLUX localizations",
            f"Load the MINFLUX localizations of {names} as:",
            items,
            0,
            False,
        )
        if not ok:
            return None
        return item == items[1]

    def _reconcile_pixelsizes(self) -> None:
        """Warn once if the loaded channels disagree on the camera pixel
        size.

        Localization coordinates are in nm, so channels of different
        camera pixel sizes render together correctly; the pixel size only
        sets the extent of the field of view of each channel (see
        ``lib.field_of_view``) and the default for converting files
        written before Picasso 1.0. A mismatch is therefore usually a
        typo in one file's metadata, which the user is told about; the
        data is not changed.

        Called once per load, after every file is in (see
        ``_on_load_finished``), and never while files are still being
        read: a modal dialog runs a nested event loop, which would
        deliver the next file's ``loaded`` signal in the middle of
        ``add`` and so append the channels out of order.
        """
        loaded = [
            (path, lib.get_from_metadata(info, "Pixelsize"))
            for path, info in zip(self.locs_paths, self.infos)
        ]
        loaded = [(p, s) for p, s in loaded if s is not None]
        if len(loaded) < 2:
            return
        sizes = [s for _, s in loaded]
        current = sizes[0]
        if all(np.isclose(s, current) for s in sizes):
            return

        listing = "\n".join(
            f"    {os.path.basename(p)}: {s:g} nm" for p, s in loaded
        )
        QtWidgets.QMessageBox.warning(
            self,
            "Camera pixel size mismatch",
            "The loaded channels have different camera pixel sizes:\n"
            f"{listing}\n\nLocalization coordinates are in nm, so the "
            "channels are rendered together correctly; the camera pixel "
            "size only sets the extent of each channel's field of view. "
            "Check the metadata if the files come from the same camera.",
        )

    def add(
        self,
        path: str,
        locs: pd.DataFrame,
        info: list[dict],
        render_index=None,
        render_: bool = True,
        fit_canvas_: bool = True,
    ) -> None:
        """Add localizations that have been read from disk (by
        ``LocsLoadWorker``) as a new channel.

        Runs on the GUI thread, i.e. it only touches data and widgets,
        it does not read any file.

        New in v0.10.0: Can read a ThunderSTORM .csv file.
        New in v0.11.0: Can read a SMAP _sml.mat file.
        New in v0.11.0: Files are read on a background thread, see
        ``LocsLoadWorker``.
        New in v1.0.0: Can read a PyME .h5r/.hdf file, one channel per
        ``probe`` value.
        New in v1.0.0: Can read a MINFLUX .pmx/.csv file, one channel
        per fluorophore.

        Parameters
        ----------
        path : str
            String specifying the path to the localization file.
        locs : pd.DataFrame
            Loaded localizations.
        info : list of dict
            Loaded metadata.
        render_index : optional
            Spatial index used for rendering, None if it could not be
            built.
        render_ : bool, optional
            Specifies if the loaded files should be rendered
            (default True).
        fit_canvas_ : bool, optional
            If True (default), the canvas of the channels is fitted when
            any channel's canvas was translated (see ``fit_canvas``).
            False for channels that replace the loaded ones, which are
            in a frame of their own (e.g., stitched tiles).
        """
        # the field of view needs the pixel size (credits to Boyd
        # Peters #602)
        self._metadata_pixelsize(path, info)

        # the cached raw image holds one plane per channel loaded so far,
        # so it must not be reused once a channel is added
        self.image = None

        # append loaded data
        self.locs.append(locs)
        self.infos.append(info)
        self.locs_paths.append(path)
        self.index_blocks.append(None)
        self.render_index.append(render_index)
        # a channel whose canvas was translated (e.g., by moving it
        # beyond the top left edge and saving) is brought into the same
        # frame as the loaded channels (see lib.fit_canvas)
        if fit_canvas_ and any(
            lib.get_from_metadata(inf, key) is not None
            for inf in self.infos
            for key in lib.CANVAS_OFFSET_KEYS
        ):
            self.fit_canvas()

        # try to load a drift .txt file:
        drift = self._load_drift(info[-1])
        self._drift.append(drift)
        self._driftfiles.append(None)

        self._prepare_render_by_property(locs)

        # render the loaded file
        if render_:
            self.fit_in_view(autoscale=True)
            self.update_scene()

        if "z" in locs.columns:
            # unlock 3D settings
            for action in self.window.actions_3d:
                action.setVisible(True)

        # allow using View, Tools and Postprocess menus
        for menu in self.window.menus:
            menu.setDisabled(False)
        for action in self.window.data_actions:
            action.setEnabled(True)

        # add the locs to the dataset dialog
        self.window.dataset_dialog.add_entry(path)

        self.window.setWindowTitle(
            f"Picasso v{__version__}: Render. File: {os.path.basename(path)}"
        )

        # add channel to test clustering dialog
        self.window.test_clusterer_dialog.channels.addItem(
            os.path.basename(path)
        )
        self.window.tools_settings_dialog.add_move_channel()
        # the steps to undo cover the channels loaded when they were
        # made, and fitting the canvas may have moved those
        self.clear_undo_history()

    def _metadata_pixelsize(self, path: str, info: list[dict]) -> float:
        """Camera pixel size (nm) stored in ``info``. Files written
        before Picasso 1.0 are converted to nm when read, which records
        the pixel size (see ``io.load_locs``); should it still be
        missing (e.g., an importer without one), the user is asked for
        it and it is added to ``info``, such that the field of view is
        defined."""
        pixelsize = lib.get_from_metadata(info, "Pixelsize")
        if pixelsize is not None:
            return pixelsize
        pixelsize = self._prompt_pixelsize(path)
        if pixelsize is None:  # canceled by the user
            pixelsize = self.default_pixelsize()
        info.append(
            {
                **lib.step_info("Render"),
                "Pixelsize": pixelsize,
            }
        )
        return pixelsize

    def _prepare_render_by_property(self, locs: pd.DataFrame) -> None:
        """If ``locs`` is the first loaded channel, find the median
        localization precision, set group colors and prepare render by
        property; otherwise disable render by property."""
        disp_sett_dlg = self.window.display_settings_dlg
        disp_sett_dlg.render_check.blockSignals(True)
        disp_sett_dlg.render_check.setChecked(False)
        disp_sett_dlg.render_check.blockSignals(False)
        if len(self.locs) == 1:
            self.median_lp = np.mean(
                [np.median(locs["lpx"]), np.median(locs["lpy"])]
            )
            if "group" in locs.columns:
                # also for a file without localizations, whose group
                # colors must be an (empty) array as well
                self.group_color = render.get_group_color(self.locs[0])
            disp_sett_dlg.parameter.clear()
            disp_sett_dlg.parameter.addItems(locs.columns.to_list())
            disp_sett_dlg.render_groupbox.content.setEnabled(True)
        else:
            disp_sett_dlg.render_groupbox.content.setEnabled(False)
            self.x_render_state = False

    def add_multiple(
        self,
        paths: list[str],
        on_finished: Callable | None = None,
    ) -> None:
        """Load several localization files, see ``self.add``.

        The files are read on a background thread, such that Picasso
        Render (and the file dialogs) stay responsive while loading.
        The function therefore returns immediately, i.e. before the
        files are loaded; use ``on_finished`` to run code that requires
        the loaded data.

        Parameters
        ----------
        paths : list of strs
            Contains the paths to the files to be loaded.
        on_finished : callable or None, optional
            Called (with no arguments) on the GUI thread once all files
            have been loaded.
        """
        if not len(paths):
            return
        paths = sorted(paths)
        # ask how to load pyMINFLUX files (no pixel size needed) and for
        # the camera pixel size of files that do not store it before
        # loading starts, i.e. while still on the GUI thread
        minflux = {path for path in paths if io.is_minflux_file(path)}
        average_traces = False
        if minflux:
            average_traces = self._prompt_minflux_traces(sorted(minflux))
            if average_traces is None:  # canceled by the user
                paths = [path for path in paths if path not in minflux]
                average_traces = False
        jobs = []
        for path in paths:
            if path in minflux:
                pixelsize = None
            elif (
                path.endswith((".csv", ".mat"))
                or (io.is_pyme_file(path) and io.pyme_pixelsize(path) is None)
                or _legacy_locs_without_pixelsize(path)
            ):
                pixelsize = self._prompt_pixelsize(path)
                if pixelsize is None:  # canceled by the user
                    continue
            else:
                pixelsize = None
            jobs.append((path, pixelsize))
        if not jobs:
            return
        if self._load_thread is not None:
            # a load is running; start this one when that one is done
            self._load_queue.append((jobs, on_finished, average_traces))
            return
        self._start_load(jobs, on_finished, average_traces)

    def _start_load(
        self,
        jobs: list[tuple[str, float | None]],
        on_finished: Callable | None,
        average_traces: bool = False,
    ) -> None:
        """Read the given ``(path, pixelsize)`` jobs on a background
        thread, see ``LocsLoadWorker`` (also for ``average_traces``)."""
        self._load_fit_in_view = len(self.locs) == 0
        self._load_callback = on_finished
        self._load_index = 0
        self._load_n_steps = len(jobs) * LOAD_PROGRESS_RESOLUTION

        # each file spans LOAD_PROGRESS_RESOLUTION steps, such that the
        # bar also advances *within* a file, from the worker's reports
        progress = QtWidgets.QProgressDialog(
            "Loading localizations...",
            "Cancel",
            0,
            self._load_n_steps,
            self,
        )
        progress.setWindowTitle("Loading channels")
        # non-modal, so that the rest of Picasso Render (in particular
        # the file dialogs) can be used while the files are read
        progress.setWindowModality(QtCore.Qt.WindowModality.NonModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        self._load_progress = progress

        thread = QtCore.QThread(self)
        worker = LocsLoadWorker(jobs, average_traces=average_traces)
        worker.moveToThread(thread)
        self._load_thread = thread
        self._load_worker = worker

        thread.started.connect(worker.run)
        worker.progress.connect(self._on_load_progress)
        worker.subprogress.connect(self._on_load_subprogress)
        worker.indexing.connect(self._on_load_indexing)
        worker.loaded.connect(self._on_locs_loaded)
        worker.failed.connect(self._on_load_failed)
        worker.warned.connect(self._on_load_warned)
        worker.finished.connect(self._on_load_finished)
        # direct connection so that the flag is set immediately; the
        # worker thread is busy in run() and would not service a queued
        # slot until the current file has been read
        progress.canceled.connect(
            worker.cancel, QtCore.Qt.ConnectionType.DirectConnection
        )
        progress.canceled.connect(self._on_load_canceled)
        thread.start()

    def _on_load_canceled(self) -> None:
        """Discard the progress dialog as soon as the user cancels: the
        worker may still emit progress that was queued before it saw the
        cancellation, and ``setValue`` re-shows a canceled dialog."""
        if self._load_progress is not None:
            self._load_progress.close()
            self._load_progress = None

    def _on_load_progress(self, index: int, filename: str) -> None:
        """Update the progress dialog as each file starts loading."""
        self._load_index = index
        if self._load_progress is not None:
            self._load_progress.setLabelText(f"Loading {filename}...")
            # leave the busy state of a previous file's indexing
            self._load_progress.setRange(0, self._load_n_steps)
            self._load_progress.setValue(index * LOAD_PROGRESS_RESOLUTION)

    def _on_load_indexing(self, filename: str) -> None:
        """Show that the current file is being indexed. The build
        reports no progress, so the bar turns into a busy indicator
        until the next file starts."""
        if self._load_progress is not None:
            self._load_progress.setLabelText(
                f"Building spatial index for {filename}..."
            )
            self._load_progress.setRange(0, 0)

    def _on_load_subprogress(self, done: int, total: int) -> None:
        """Advance the bar within the current file, from the worker's
        reports (see ``LocsLoadWorker.subprogress``)."""
        if self._load_progress is not None and total > 0:
            fraction = min(done / total, 1.0)
            self._load_progress.setValue(
                int((self._load_index + fraction) * LOAD_PROGRESS_RESOLUTION)
            )

    def _on_locs_loaded(
        self,
        path: str,
        locs: pd.DataFrame,
        info: list[dict],
        render_index,
    ) -> None:
        """Add a file that the worker has finished reading."""
        try:
            self.add(
                path, locs, info, render_index=render_index, render_=False
            )
        except Exception as e:
            self._on_load_failed(path, str(e))

    def _on_load_failed(self, path: str, message: str) -> None:
        """Report a file that could not be read; the remaining files
        keep loading."""
        QtWidgets.QMessageBox.warning(
            self,
            "Error",
            (
                "An error occurred while loading "
                f"{os.path.basename(path)}:\n{message}"
            ),
        )

    def _on_load_warned(self, path: str, message: str) -> None:
        """Report what was noticed while reading a file, e.g., that
        localizations were dropped; the file is loaded nonetheless."""
        QtWidgets.QMessageBox.warning(
            self,
            "Warning",
            f"While loading {os.path.basename(path)}:\n{message}",
        )

    def _on_load_finished(self) -> None:
        """Render the loaded files and tear the worker thread down."""
        n_loaded = len(self.locs)
        self._finish_load()
        if n_loaded:  # if loading was successful
            self._show_added_channels(self._load_fit_in_view)
        callback = self._load_callback
        self._load_callback = None
        if callback is not None and n_loaded:
            callback()
        if self._load_queue:  # files requested while this load ran
            jobs, on_finished, average_traces = self._load_queue.pop(0)
            self._start_load(jobs, on_finished, average_traces)

    def _show_added_channels(self, first: bool) -> None:
        """Render newly added channels.

        Parameters
        ----------
        first : bool
            True if the view was empty before, i.e. the field of view
            is set up anew: the linked windows' one if the window is
            linked, otherwise the whole field of view.
        """
        self._reconcile_pixelsizes()
        if first:
            if self.window.link_group is not None:
                self.window.link_group.adopt(self.window)
            else:
                self.fit_in_view(autoscale=True)
        else:
            self.update_scene()

    def add_channels_from(
        self, source: View, channels: list[int], share: bool = False
    ) -> None:
        """Add channels loaded in another view as they are, including
        any unsaved changes (e.g. filtering, drift correction).

        Parameters
        ----------
        source : View
            View (of another window) holding the channels.
        channels : list of int
            Indices of the channels in ``source``.
        share : bool, optional
            If True, both views hold the same localizations, metadata
            and drift (linked windows keep them in sync, see
            ``render_link``); otherwise they are copied, such that later
            edits in either view do not affect the other. The render
            index only stores row positions, so it is shared either
            way. Default is False.
        """
        first = len(self.locs) == 0
        for i in channels:
            locs, info = source.locs[i], source.infos[i]
            self.add(
                source.locs_paths[i],
                locs if share else locs.copy(),
                info if share else copy.deepcopy(info),
                render_index=source.render_index[i],
                render_=False,
            )
            # the drift state as it is in the source, not as on disk
            self._drift[-1] = source._drift[i]
            self._driftfiles[-1] = source._driftfiles[i]
            if not share:
                self._copy_drift(len(self.locs) - 1)
        if channels:
            self._show_added_channels(first)

    def _copy_drift(self, channel: int) -> None:
        """Replace the drift state of ``channel`` with copies."""
        drift = self._drift[channel]
        self._drift[channel] = None if drift is None else drift.copy()

    def adopt_shared_channels(
        self, source: View, pairs: list[tuple[int, int]]
    ) -> None:
        """Take over channels that a linked window changed (replaced or
        modified in place) and drop everything derived from them.

        The steps to undo no longer match the channels then, so they are
        forgotten, unless this view is making or undoing a step, of
        which the change is part.

        Parameters
        ----------
        source : View
            View of the window in which the channels changed.
        pairs : list of tuples
            ``(j, i)``: channel ``j`` of this view is channel ``i`` of
            ``source``.
        """
        if not self.history.busy:
            self.clear_undo_history()
        for j, i in pairs:
            locs = source.locs[i]
            self.locs[j] = locs
            self.infos[j] = source.infos[i]
            self._drift[j] = source._drift[i]
            self._driftfiles[j] = source._driftfiles[i]
            # set directly: ``invalidate_locs_index`` would report the
            # change back to the linked windows
            self.index_blocks[j] = None
            self.render_index[j] = source.render_index[i]
        if (
            len(self.locs) == 1
            and "group" in self.locs[0].columns
            and len(self.locs[0])
        ):
            self.group_color = render.get_group_color(self.locs[0])
        # the other window may have moved the channels' canvas
        self.fit_canvas()
        self.image = None
        if self.viewport is None:  # no draw yet, nothing to refresh
            return
        if self.x_render_state:
            self.activate_render_property()  # redraws
        else:
            self.update_scene()

    def detach_channel(self, channel: int) -> None:
        """Replace a channel shared with linked windows by a copy, such
        that edits no longer affect the others."""
        self.locs[channel] = self.locs[channel].copy()
        self.infos[channel] = copy.deepcopy(self.infos[channel])
        self._copy_drift(channel)

    def reorder_channels(self, order: list[int]) -> None:
        """Reorder the loaded channels, together with everything that
        refers to them by their index. The widgets of the Files dialog
        are reordered by ``DatasetDialog.reorder_channels``, which calls
        this method.

        The lists are permuted in place, since several dialogs keep
        references to them.

        Parameters
        ----------
        order : list of ints
            The channel indices in the new order, i.e., the channel at
            index ``order[k]`` moves to index ``k``.
        """
        new_index = {old: new for new, old in enumerate(order)}
        for items in (
            self.locs,
            self.infos,
            self.locs_paths,
            self.index_blocks,
            self.render_index,
            self._drift,
            self._driftfiles,
        ):
            _permute_channels(items, order)
        # the cached image holds one plane per channel; render again
        self.image = None
        self.median_lp = np.mean(
            [np.median(self.locs[0]["lpx"]), np.median(self.locs[0]["lpy"])]
        )
        self.history.reorder(order)
        if getattr(self, "profile_channels", None) is not None:
            self.profile_channels = [
                new_index[i] for i in self.profile_channels
            ]
        if isinstance(getattr(self, "channel", None), int):
            self.channel = new_index.get(self.channel, self.channel)
        self._reorder_window_channels(order, new_index)

    def _reorder_window_channels(
        self, order: list[int], new_index: dict[int, int]
    ) -> None:
        """Reorder the channels in the dialogs and windows of the Render
        window, see ``reorder_channels``; ``new_index`` maps the old
        channel indices to the new ones."""
        window = self.window
        if window.slicer_dialog.isVisible():
            window.slicer_dialog.calculate_histogram()
        tools_dialog = window.tools_settings_dialog
        _permute_channels(tools_dialog._move_selection, order)
        tools_dialog._update_move_channels_label()
        clusterer = window.test_clusterer_dialog
        current = clusterer.channels.currentIndex()
        clusterer.channels.blockSignals(True)
        clusterer.channels.clear()
        clusterer.channels.addItems(
            [os.path.basename(path) for path in self.locs_paths]
        )
        if current >= 0:
            clusterer.channels.setCurrentIndex(new_index[current])
        clusterer.channels.blockSignals(False)
        if isinstance(getattr(clusterer, "channel", None), int):
            clusterer.channel = new_index.get(
                clusterer.channel, clusterer.channel
            )
        mask_dialog = window.mask_settings_dialog
        if isinstance(mask_dialog.channel, int):
            mask_dialog.channel = new_index.get(
                mask_dialog.channel, mask_dialog.channel
            )
        if mask_dialog.save_all.isChecked():
            _permute_channels(mask_dialog.index_locs, order)
            _permute_channels(mask_dialog.index_locs_out, order)
        if window.metadata_dialog.isVisible():
            window.show_metadata()
        # linked windows compare the channels position by position to
        # find replaced ones; a reorder replaces none
        if window.link_group is not None:
            window.link_group.channels_reordered(window)
        # the 3D window keeps its own copies of the channels, in order
        window_rot = getattr(window, "window_rot", None)
        if window_rot is not None:
            view_rot = window_rot.view_rot
            _permute_channels(view_rot.locs, order)
            _permute_channels(view_rot.infos, order)
            view_rot.image = None

    def _finish_load(self) -> None:
        """Tear down the worker thread and the progress dialog."""
        if self._load_progress is not None:
            # disconnect first: closing a QProgressDialog cancels it
            try:
                self._load_progress.canceled.disconnect()
            except TypeError:  # nothing connected
                pass
            self._load_progress.close()
            self._load_progress = None
        if self._load_thread is not None:
            self._load_thread.quit()
            self._load_thread.wait()
            self._load_thread.deleteLater()
            self._load_thread = None
        if self._load_worker is not None:
            self._load_worker.deleteLater()
            self._load_worker = None

    def stop_load(self) -> None:
        """Cancel any load in progress and block until the worker thread
        has stopped. Called before the window is destroyed, because
        destroying a running QThread aborts the process."""
        self._load_queue = []
        if self._load_worker is not None:
            self._load_worker.cancel()
        if self._load_thread is not None:
            self._load_thread.quit()
            self._load_thread.wait()

    @property
    def _picks(self) -> list:
        """The coordinates of the picks (nm), see ``_pick_shapes`` and
        ``_pick_sizes`` for their shapes and sizes."""
        return self._pick_list

    @_picks.setter
    def _picks(self, picks: list) -> None:
        # assigned directly, the picks take the shape and size of the
        # pick tool; ``_set_picks`` gives them their own
        self._set_picks(picks)

    def add_pick(
        self,
        position: tuple[float, float],
        update_scene: bool = True,
        shape: str | None = None,
        size: float | None = None,
    ) -> None:
        """Add a pick at a given position.

        Parameters
        ----------
        position : tuple
            Coordinates of the pick (nm) in the format of its shape.
        update_scene : bool, optional
            Whether to draw the new pick. Default is True.
        shape : str, optional
            Shape of the pick. Default is None, i.e., the shape of the
            pick tool (``_pick_shape``).
        size : float, optional
            Size of the pick in nm, ignored for shapes without a size.
            Default is None, i.e., the size set for new picks of that
            shape in ``ToolsSettingsDialog``.
        """
        if shape is None:
            shape = self._pick_shape
        if shape in lib.PICK_SHAPES_WITHOUT_SIZE:
            size = None
        elif size is None:
            size = self._tool_pick_size(shape)
        with self.undo_step("Add pick", picks=True):
            self._picks.append(position)
            self._pick_shapes.append(shape)
            self._pick_sizes.append(size)
        self.update_pick_info_short()
        if update_scene:
            self.update_scene(picks_only=True)

    def add_picks(
        self,
        positions: list[tuple[float, float]],
        shape: str | None = None,
        size: float | list[float] | None = None,
    ) -> None:
        """Add several picks of one shape, see ``add_pick``; ``size``
        may hold the size of each pick."""
        sizes = size if np.ndim(size) else [size] * len(positions)
        with self.undo_step("Add picks", picks=True):
            for position, size_ in zip(positions, sizes):
                self.add_pick(position, False, shape, size_)
        self.update_scene(picks_only=True)

    def _set_picks(
        self,
        picks: list,
        shape: str | list[str] | None = None,
        size: float | list[float | None] | None = None,
    ) -> None:
        """Replace all picks.

        Parameters
        ----------
        picks : list
            New picks (nm).
        shape : str or list of str, optional
            Shape of the picks, or of each pick. Default is None, i.e.,
            the shape of the pick tool.
        size : float or list, optional
            Size of the picks (nm), or of each pick, see
            ``lib.pick_shapes_and_sizes``. Default is None, i.e., the
            size set for new picks.
        """
        if shape is None:
            shape = self._pick_shape
        if size is None and isinstance(shape, str):
            size = self._tool_pick_size(shape)
        shapes, sizes = lib.pick_shapes_and_sizes(picks, shape, size)
        self._pick_list = list(picks)
        self._pick_shapes = shapes
        self._pick_sizes = sizes

    def _keep_picks(self, indices: list[int]) -> None:
        """Keep only the picks at ``indices``, in this order."""
        self._pick_list = [self._pick_list[i] for i in indices]
        self._pick_shapes = [self._pick_shapes[i] for i in indices]
        self._pick_sizes = [self._pick_sizes[i] for i in indices]

    def _remove_picks_at(self, indices: list[int]) -> None:
        """Remove the picks at ``indices``."""
        removed = set(indices)
        self._keep_picks(
            [i for i in range(len(self._picks)) if i not in removed]
        )

    def _pick_args(self, indices: list[int] | None = None) -> dict:
        """Picks with their shapes and sizes, as the arguments
        ``picks``, ``pick_shape`` and ``pick_size`` of the functions
        that take picks (e.g., ``postprocess.picked_locs``): one shape
        (size) if all picks share it, else one per pick.

        Parameters
        ----------
        indices : list of int, optional
            Picks to describe. Default is None, i.e., all picks.

        Returns
        -------
        args : dict
            ``picks`` (a new list), ``pick_shape`` and ``pick_size``.
            Without picks, the shape and size of the pick tool.
        """
        if indices is None:
            indices = range(len(self._picks))
        picks = [self._picks[i] for i in indices]
        shape, size = lib._compact_pick_shapes_and_sizes(
            [self._pick_shapes[i] for i in indices],
            [self._pick_sizes[i] for i in indices],
        )
        if shape is None:  # no picks
            shape, size = self._pick_shape, self._pick_size
        return dict(picks=picks, pick_shape=shape, pick_size=size)

    def _picks_have_shapes(self, *shapes: str) -> bool:
        """Whether there are picks and all have one of ``shapes``."""
        return bool(self._picks) and all(
            shape in shapes for shape in self._pick_shapes
        )

    def _circle_pick_index(
        self, channel: int
    ) -> spatial_index.RenderIndexPyramid | tuple | None:
        """The spatial index for the circular picks in ``channel`` (see
        ``_pick_index``), None without circular picks."""
        if "Circle" in self._pick_shapes:
            return self._pick_index(channel)
        return None

    def resize_picks(self, shape: str) -> None:
        """Give all picks of ``shape`` the size set for new picks in
        ``ToolsSettingsDialog``.

        Parameters
        ----------
        shape : {"Circle", "Rectangle", "Square"}
            Shape of the picks to resize.
        """
        size = self._tool_pick_size(shape)
        with self.undo_step("Resize picks", picks=True):
            self._pick_sizes = [
                size if shape_ == shape else size_
                for shape_, size_ in zip(self._pick_shapes, self._pick_sizes)
            ]
        self.update_scene(picks_only=True)

    def add_box_pick(self, end_position: QtCore.QPoint) -> None:
        """Finish a dragged box pick and add it.

        A press and release without a drag would create a pick of zero
        area, so drags shorter than ``MIN_BOX_PICK_DRAG`` display pixels
        in either direction are discarded.

        Parameters
        ----------
        end_position : QPoint
            Position of the cursor when the mouse button was released.
        """
        if (
            abs(end_position.x() - self.box_pick_start_x) < MIN_BOX_PICK_DRAG
            or abs(end_position.y() - self.box_pick_start_y)
            < MIN_BOX_PICK_DRAG
        ):
            self.update_scene(picks_only=True)  # clear the drag overlay
            return
        x_start, y_start = self.box_pick_start
        x_end, y_end = self.map_to_movie(end_position)
        # store the corners ordered, so that every consumer can rely on
        # the first corner being the top left one
        self.add_pick(
            (
                (min(x_start, x_end), min(y_start, y_end)),
                (max(x_start, x_end), max(y_start, y_end)),
            )
        )

    def extend_brush_stroke(self, position: QtCore.QPoint) -> None:
        """Append a point to the brush stroke being painted.

        Points are only added once the cursor has travelled
        ``MIN_BRUSH_POINT_SPACING`` display pixels, which keeps a slow
        drag from filling the stroke - and the saved file - with
        near-identical points. They are stored in camera pixels, so the
        stroke is independent of the zoom it was painted at.

        Parameters
        ----------
        position : QPoint
            Current cursor position.
        """
        moved = abs(position.x() - self._brush_last_pos.x()) + abs(
            position.y() - self._brush_last_pos.y()
        )
        if moved < MIN_BRUSH_POINT_SPACING:
            return
        self._brush_last_pos = position
        self._brush_stroke.append(self.map_to_movie(position))
        self.update_scene(picks_only=True)

    def add_brush_stroke(self, end_position: QtCore.QPoint) -> None:
        """Finish the brush stroke being painted and merge it into the
        picks.

        The strokes of every brush pick the new one touches are pulled
        into a single pick, which is appended last. A press and release
        without a drag paints a dot.

        Parameters
        ----------
        end_position : QPoint
            Position of the cursor when the mouse button was released.
        """
        self._brush_stroke_ongoing = False
        if not self._brush_stroke:
            return
        end = self.map_to_movie(end_position)
        if end != self._brush_stroke[-1]:
            self._brush_stroke.append(end)
        stroke = (self._brush_width, self._brush_stroke)
        self._brush_stroke = []

        width, X, Y = lib.brush_stroke_arrays(stroke)
        merged = []
        kept = []
        for i, (pick, shape) in enumerate(zip(self._picks, self._pick_shapes)):
            overlaps = shape == "Brush" and any(
                lib.brush_strokes_overlap(X, Y, X_, Y_, (width + width_) / 2)
                for width_, X_, Y_ in map(lib.brush_stroke_arrays, pick)
            )
            if overlaps:
                merged.extend(pick)
            else:
                kept.append(i)
        merged.append(stroke)
        with self.undo_step("Paint brush stroke", picks=True):
            self._keep_picks(kept)
            self.add_pick(merged, update_scene=False, shape="Brush")

        self.update_pick_info_short()
        self.update_scene(picks_only=True)

    def add_point(
        self,
        position: tuple[float, float],
        update_scene: bool = True,
    ) -> None:
        """Add a point at a given position for measuring distances."""
        with self.undo_step("Add measure point", points=True):
            self._points.append(position)
        if update_scene:
            self.update_scene()

    @records_undo_step("Add polygon vertex", picks=True)
    def add_polygon_point(
        self,
        point_movie: QtCore.QPoint,
        point_screen: QtCore.QPoint,
    ) -> None:
        """Add a new point to the polygon or closes the current
        polygon."""
        if not len(self._picks) or self._pick_shapes[-1] != "Polygon":
            self.add_pick([point_movie], update_scene=False, shape="Polygon")
        else:
            # check if the polygon is to be closed or if a new point is
            # to be added
            if len(self._picks[-1]) < 3:  # cannot close polygon yet
                self._picks[-1].append(point_movie)
            # if the last polygon has been closed, start a new pick
            elif self._picks[-1][0] == self._picks[-1][-1]:
                self.add_pick(
                    [point_movie], update_scene=False, shape="Polygon"
                )
            else:
                # check the distance between the current point and the
                # starting point of the currently drawn polygon
                start_point = render.map_to_view(
                    *self._picks[-1][0], self.size(), self.viewport
                )
                distance2 = (point_screen.x() - start_point[0]) ** 2 + (
                    point_screen.y() - start_point[1]
                ) ** 2
                # close the polygon
                if distance2 < POLYGON_POINTER_SIZE**2:
                    self._picks[-1].append(self._picks[-1][0])
                else:  # add a new point to the existing pick
                    self._picks[-1].append(point_movie)
        self.update_pick_info_short()
        self.update_scene(picks_only=True)

    def adjust_viewport_to_view(
        self,
        viewport: tuple[tuple[float, float], tuple[float, float]],
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Add space to a desired viewport, such that it matches the
        window aspect ratio. Return the modified viewport."""
        viewport_height, viewport_width = render.viewport_size(viewport)
        view_height = self.height()
        view_width = self.width()
        viewport_aspect = viewport_width / viewport_height
        view_aspect = view_width / view_height
        if view_aspect >= viewport_aspect:
            y_min = viewport[0][0]
            y_max = viewport[1][0]
            x_range = viewport_height * view_aspect
            x_margin = (x_range - viewport_width) / 2
            x_min = viewport[0][1] - x_margin
            x_max = viewport[1][1] + x_margin
        else:
            x_min = viewport[0][1]
            x_max = viewport[1][1]
            y_range = viewport_width / view_aspect
            y_margin = (y_range - viewport_height) / 2
            y_min = viewport[0][0] - y_margin
            y_max = viewport[1][0] + y_margin
        return [(y_min, x_min), (y_max, x_max)]

    def align_channels(self) -> None:
        """Choose how to align the channels (``AlignChannelsDialog``)
        and align them, see ``align``."""
        method, max_shift, ok = AlignChannelsDialog.getParams(
            self, has_picks=len(self._picks) > 0
        )
        if ok:
            self.align(method, max_shift)

    def align(
        self,
        method: Literal["rcc", "picked", "points"] | None = None,
        max_shift: float = 500.0,
    ) -> None:
        """Align channels by RCC, from picked localizations or from the
        displacements between the localizations (see
        ``postprocess.align``; ``max_shift`` in nm for the latter). If
        ``method`` is None, from the picks if there are any, else by
        RCC. The localizations outside the region where all aligned
        channels overlap are removed unless the user settings keep them
        (see ``keep_non_overlapping_setting``), or if the channels do
        not overlap."""
        locs, infos = self.locs, self.infos
        kwargs = self._align_kwargs(method, max_shift)
        keep = keep_non_overlapping_setting()

        def align():
            try:
                result = postprocess.align(
                    locs, infos, keep_non_overlapping=keep, **kwargs
                )
            except ValueError:
                if keep:
                    raise
                # the aligned channels do not overlap: keep them all
                result = postprocess.align(
                    locs, infos, keep_non_overlapping=True, **kwargs
                )
                return *result, True
            return *result, False

        try:
            aligned, infos, all_kept = lib.run_with_status(
                align, "Aligning channels...", self
            )
        except ValueError as error:  # e.g., no shift between the channels
            QtWidgets.QMessageBox.warning(self, "Align channels", str(error))
            return
        with self.undo_step("Align channels"):
            self.locs = aligned
            for channel, info in enumerate(infos):
                # a new list, the old one may be shared with linked windows
                self.infos[channel] = info
            self.update_scene(resample_locs=True)
        if all_kept:
            QtWidgets.QMessageBox.warning(
                self,
                "Align channels",
                "The aligned channels do not overlap, so all"
                " localizations were kept.",
            )

    def _align_kwargs(
        self,
        method: Literal["rcc", "picked", "points"] | None,
        max_shift: float,
    ) -> dict:
        """The arguments of ``postprocess.align`` besides the
        localizations for ``align``: the method (from the picks if there
        are any, else by RCC, if ``method`` is None) and what it needs."""
        if method is None:
            method = "picked" if len(self._picks) > 0 else "rcc"
        kwargs = {"paths": list(self.locs_paths), "method": method}
        if method == "picked":  # shift from picked
            kwargs |= {
                **self._pick_args(),
                "index_blocks": [
                    self._circle_pick_index(c) for c in range(len(self.locs))
                ],
            }
        elif method == "points":
            kwargs["max_shift"] = max_shift
        return kwargs

    @check_pick
    def combine(self) -> None:
        """Combine localizations in picks.

        Link all localizations in each pick region, leading to only
        one loc per pick.

        See ``self.link`` for more info."""
        channel = self.get_channel()
        index_blocks = self._circle_pick_index(channel)
        progress = lib.ProgressDialog(
            "Combining localizations in picks", 0, 0, self
        )
        try:
            locs, info = postprocess.combine_locs_in_picks(
                self.locs[channel],
                self.infos[channel],
                **self._pick_args(),
                index_blocks=index_blocks,
                progress=progress,
            )
        finally:
            progress.close()

        with self.undo_step("Combine localizations in picks"):
            self.locs[channel], self.infos[channel] = locs, info
            if "group" in self.locs[channel].columns:
                self.group_color = render.get_group_color(
                    self.locs[channel], shuffle=True
                )
            self.update_scene(resample_locs=True)

    def link(self) -> None:
        """Link localizations, i.e., combine localizations likely
        originating from the same binding events.

        See ``picasso.postprocess.link`` for more details. When applied
        to all channels, the already linked ones are skipped."""
        channel = self.get_channel_all_seq("Link localizations")
        if channel is None:
            return
        if channel == len(self.locs_paths):  # apply to all channels
            channels = list(range(len(self.locs_paths)))
        else:
            channels = [channel]
        skipped = [c for c in channels if "len" in self.locs[c].columns]
        channels = [c for c in channels if c not in skipped]
        if not channels:
            QtWidgets.QMessageBox.information(
                self, "Link", "Localizations are already linked. Aborting."
            )
            return

        r_max, max_dark, ok = LinkDialog.getParams()  # nm
        if not ok:
            return
        jobs = [(c, self.locs[c], self.infos[c]) for c in channels]

        def compute(progress: lib.TaskProgress) -> list[tuple]:
            results = []
            for i, (c, locs, info) in enumerate(jobs):
                description = "Linking localizations..."
                if len(jobs) > 1:
                    description = (
                        f"Linking localizations (channel {i + 1}/"
                        f"{len(jobs)})..."
                    )
                # cancellation point
                lib.start_phase(progress, description, 0)
                linked_locs, linked_info = postprocess.link(
                    locs, info, r_max=r_max, max_dark_time=max_dark
                )
                results.append((c, linked_locs, linked_info))
            return results

        lib.run_task(
            compute,
            "Linking localizations...",
            self,
            partial(self._apply_link_results, skipped=skipped),
            title="Link localizations",
        )

    def _apply_link_results(
        self, results: list[tuple], skipped: list[int]
    ) -> None:
        """Put the linked localizations of ``link`` (channel,
        localizations, metadata) in place as one undo step and name the
        ``skipped`` channels, which were linked already."""
        with self.undo_step("Link localizations"):
            for c, linked_locs, linked_info in results:
                self.locs[c] = linked_locs
                # a new list, the old one may be shared with linked
                # windows
                self.infos[c] = linked_info
            grouped = [
                locs for _, locs, _ in results if "group" in locs.columns
            ]
            if grouped:
                self.group_color = render.get_group_color(
                    grouped[-1], shuffle=True
                )
            self.update_scene(resample_locs=True)
        if skipped:
            names = "\n".join(
                os.path.basename(self.locs_paths[c]) for c in skipped
            )
            QtWidgets.QMessageBox.information(
                self,
                "Link",
                f"Skipped the already linked channels:\n{names}",
            )

    def select_binding_event_cores(self) -> None:
        """Keep only the localizations that are not at the borders of
        their binding events and group them by binding event.

        See ``picasso.postprocess.select_binding_event_cores`` for more
        details."""
        channel = self.get_channel("Select binding event cores")
        if channel is None:
            return
        if "len" in self.locs[channel].columns:
            QtWidgets.QMessageBox.information(
                self,
                "Select binding event cores",
                "Localizations are already linked. Aborting.",
            )
            return
        # by default, do not allow transient dark frames, so that only
        # localizations in strictly consecutive frames form an event
        r_max, max_dark, ok = LinkDialog.getParams(  # nm
            max_dark_time=0, help_url=LinkDialog.SELECT_CENTRAL_DOCS_URL
        )
        if not ok:
            return
        locs, info = self.locs[channel], self.infos[channel]
        locs, info = lib.run_with_status(
            lambda: postprocess.select_binding_event_cores(
                locs, info, r_max=r_max, max_dark_time=max_dark
            ),
            "Selecting binding event cores...",
            self,
        )
        if len(locs) == 0:
            QtWidgets.QMessageBox.information(
                self,
                "Select binding event cores",
                (
                    "No localizations left. Consider increasing the maximum"
                    " distance and/or the maximum number of transient dark"
                    " frames."
                ),
            )
            return
        with self.undo_step("Select central frames"):
            self.locs[channel] = locs
            # a new list, the old one may be shared with linked windows
            self.infos[channel] = info
            self.group_color = render.get_group_color(locs, shuffle=True)
            self.update_scene(resample_locs=True)

    def dbscan(self) -> None:
        """Get a channel, parameters and path for DBSCAN."""
        channel = self.get_channel_all_seq("DBSCAN")

        # get DBSCAN parameters
        if channel is None or channel == len(self.locs_paths):
            # no channel selected or "apply to all"
            flag_3D = any("z" in _.columns for _ in self.locs)
        else:
            flag_3D = "z" in self.locs[channel].columns
        params, ok = DbscanDialog.getParams(flag_3D=flag_3D)
        if ok:
            if channel == len(self.locs_paths):  # apply to all channels
                # get saving name suffix
                suffix, ok = QtWidgets.QInputDialog.getText(
                    self,
                    "Input Dialog",
                    "Enter suffix",
                    QtWidgets.QLineEdit.EchoMode.Normal,
                    "_dbscan",
                )
                if ok:
                    jobs = [
                        self._dbscan_job(
                            channel,
                            os.path.splitext(self.locs_paths[channel])[0]
                            + f"{suffix}.hdf5",
                            **params,
                        )
                        for channel in range(len(self.locs_paths))
                    ]
                    self.run_jobs(jobs, "DBSCAN", "DBSCAN")
            else:
                # get the path to save
                check_ext = [".yaml"]
                if params["save_centers"]:
                    check_ext.append("_centers.hdf5")
                    check_ext.append("_centers.yaml")
                if params["save_areas"]:
                    check_ext.append("_areas.csv")
                path, ext = lib.get_save_filename_ext_dialog(
                    self,
                    "Save clustered locs",
                    os.path.splitext(self.locs_paths[channel])[0]
                    + "_dbscan.hdf5",
                    filter="*.hdf5",
                    check_ext=check_ext,
                )
                if path:
                    self._dbscan(channel, path, **params)

    def _dbscan(self, channel: int, path: str, **params) -> None:
        """Perform DBSCAN in a given channel with user-defined
        parameters and save the result, in a cancelable task. See
        ``_dbscan_job`` for the parameters."""
        self.run_jobs(
            [self._dbscan_job(channel, path, **params)], "DBSCAN", "DBSCAN"
        )

    def _dbscan_job(
        self,
        channel: int,
        path: str,
        radius: float,
        min_density: int,
        min_locs: int,
        radius_z: float | None = None,
        save_centers: bool = False,
        save_areas: bool = False,
    ) -> Callable:
        """Perform DBSCAN in a given channel with user-defined
        parameters and save the result: the worker job, see
        ``run_jobs``.

        Parameters
        ----------
        channel : int
            Index of the channel were clustering is performed.
        path : str
            Path to save clustered localizations.
        radius : float
            Radius for DBSCAN clustering in nm.
        min_density : int
            Minimum local density for DBSCAN clustering.
        min_locs : int
            Minimum number of localizations in a cluster.
        radius_z : float, optional
            Radius in z for anisotropic 3D DBSCAN, in nm. Ignored for
            2D data.
        save_centers : bool, optional
            Specifies if cluster centers should be saved. Default is
            False.
        save_areas : bool, optional
            Specifies if cluster areas should be saved. Default is
            False.

        Returns
        -------
        job : callable
            Takes the task's ``lib.TaskProgress``.
        """
        locs = self.locs[channel]
        info = self.infos[channel]

        # only pass radius_z for 3D data
        if not ("z" in locs.columns and radius_z is not None):
            radius_z = None

        def job(progress: lib.TaskProgress) -> None:
            lib.start_phase(
                progress, "Applying DBSCAN. This may take a while.", 0
            )
            clustered_locs, clustered_info = clusterer.dbscan(
                locs,
                info,
                radius=radius,
                min_samples=min_density,
                min_locs=min_locs,
                radius_z=radius_z,
            )
            self._save_clusters(
                progress,
                path,
                clustered_locs,
                clustered_info,
                save_centers,
                save_areas,
            )

        return job

    def hdbscan(self) -> None:
        """Get a channel, parameters and path for HDBSCAN."""
        channel = self.get_channel_all_seq("HDBSCAN")

        # get HDBSCAN parameters
        params, ok = HdbscanDialog.getParams()
        if ok:
            if channel == len(self.locs_paths):  # apply to all channels
                # get saving name suffix
                suffix, ok = QtWidgets.QInputDialog.getText(
                    self,
                    "Input Dialog",
                    "Enter suffix",
                    QtWidgets.QLineEdit.EchoMode.Normal,
                    "_hdbscan",
                )
                if ok:
                    jobs = [
                        self._hdbscan_job(
                            channel,
                            os.path.splitext(self.locs_paths[channel])[0]
                            + f"{suffix}.hdf5",
                            **params,
                        )
                        for channel in range(len(self.locs_paths))
                    ]
                    self.run_jobs(jobs, "HDBSCAN", "HDBSCAN")
            else:
                # get the path to save
                check_ext = [".yaml"]
                if params["save_centers"]:
                    check_ext.append("_centers.hdf5")
                    check_ext.append("_centers.yaml")
                if params["save_areas"]:
                    check_ext.append("_areas.csv")
                path, ext = lib.get_save_filename_ext_dialog(
                    self,
                    "Save clustered locs",
                    os.path.splitext(self.locs_paths[channel])[0]
                    + "_hdbscan.hdf5",
                    filter="*.hdf5",
                    check_ext=check_ext,
                )
                if path:
                    self._hdbscan(channel, path, **params)

    def _hdbscan(self, channel: int, path: str, **params) -> None:
        """Perform HDBSCAN in a given channel with user-defined
        parameters and save the result, in a cancelable task. See
        ``_hdbscan_job`` for the parameters."""
        self.run_jobs(
            [self._hdbscan_job(channel, path, **params)], "HDBSCAN", "HDBSCAN"
        )

    def _hdbscan_job(
        self,
        channel: int,
        path: str,
        min_cluster: int,
        min_samples: int,
        cluster_eps: float,
        save_centers: bool = False,
        save_areas: bool = False,
    ) -> Callable:
        """Perform HDBSCAN in a given channel with user-defined
        parameters and save the result: the worker job, see
        ``run_jobs``.

        Parameters
        ----------
        channel : int
            Index of the channel were clustering is performed.
        path : str
            Path to save clustered localizations.
        min_cluster : int
            Minimum number of localizations in a cluster.
        min_samples : int
            Number of localizations within radius to consider a given
            point a core sample.
        cluster_eps : float
            Distance threshold. Clusters below this value will be
            merged.
        save_centers : bool, optional
            Specifies if cluster centers should be saved. Default is
            False.
        save_areas : bool, optional
            Specifies if cluster areas should be saved. Default is
            False.

        Returns
        -------
        job : callable
            Takes the task's ``lib.TaskProgress``.
        """
        locs = self.locs[channel]
        info = self.infos[channel]

        def job(progress: lib.TaskProgress) -> None:
            lib.start_phase(
                progress, "Applying HDBSCAN. This may take a while.", 0
            )
            clustered_locs, clustered_info = clusterer.hdbscan(
                locs,
                info,
                min_cluster_size=min_cluster,
                min_samples=min_samples,
                cluster_eps=cluster_eps,
            )
            self._save_clusters(
                progress,
                path,
                clustered_locs,
                clustered_info,
                save_centers,
                save_areas,
            )

        return job

    def smlm_clusterer(self) -> None:
        """Get a channel, parameters and path for SMLM clustering."""
        channel = self.get_channel_all_seq("SMLM clusterer")

        # get clustering parameters (nm)
        if channel is None or channel == len(self.locs_paths):
            # no channel selected or "apply to all"
            flag_3D = any("z" in _.columns for _ in self.locs)
        else:
            flag_3D = "z" in self.locs[channel].columns
        params, ok = SMLMDialog.getParams(flag_3D=flag_3D)

        if ok:
            if channel == len(self.locs_paths):  # apply to all
                # get saving name suffix
                suffix, ok = QtWidgets.QInputDialog.getText(
                    self,
                    "Input Dialog",
                    "Enter suffix",
                    QtWidgets.QLineEdit.EchoMode.Normal,
                    "_clustered",
                )
                if ok:
                    jobs = [
                        self._smlm_clusterer_job(
                            channel,
                            os.path.splitext(self.locs_paths[channel])[0]
                            + f"{suffix}.hdf5",
                            **params,
                        )
                        for channel in range(len(self.locs_paths))
                    ]
                    self.run_jobs(jobs, "SMLM clusterer", "SMLM clusterer")
            else:
                # get the path to save
                check_ext = [".yaml"]
                if params["save_centers"]:
                    check_ext.append("_centers.hdf5")
                    check_ext.append("_centers.yaml")
                if params["save_areas"]:
                    check_ext.append("_areas.csv")
                path, ext = lib.get_save_filename_ext_dialog(
                    self,
                    "Save clustered locs",
                    os.path.splitext(self.locs_paths[channel])[0]
                    + "_clustered.hdf5",
                    filter="*.hdf5",
                    check_ext=check_ext,
                )
                if path:
                    self._smlm_clusterer(channel, path, **params)

    def _smlm_clusterer(self, channel: int, path: str, **params) -> None:
        """Perform SMLM clustering in a given channel with user-defined
        parameters and save the result, in a cancelable task. See
        ``_smlm_clusterer_job`` for the parameters."""
        self.run_jobs(
            [self._smlm_clusterer_job(channel, path, **params)],
            "SMLM clusterer",
            "SMLM clusterer",
        )

    def _smlm_clusterer_job(
        self,
        channel: int,
        path: str,
        radius_xy: float,
        radius_z: float,
        min_locs: int,
        frame_analysis: bool,
        save_centers: bool = False,
        save_areas: bool = False,
    ) -> Callable:
        """Perform SMLM clustering in a given channel with user-defined
        parameters and save the result: the worker job, see
        ``run_jobs``.

        Parameters
        ----------
        channel : int
            Index of the channel were clustering is performed.
        path : str
            Path to save clustered localizations.
        radius_xy : float
            Clustering radius in xy plane (nm).
        radius_z : float
            Clustering radius in z plane (nm). Only used for 3D data.
        min_locs : int
            Minimum number of localizations in a cluster.
        frame_analysis : bool
            If True, performs basic frame analysis.
        save_centers : bool, optional
            If True, saves cluster centers. Default is False.
        save_areas : bool, optional
            If True, saves cluster areas. Default is False.

        Returns
        -------
        job : callable
            Takes the task's ``lib.TaskProgress``.
        """
        locs = self.locs[channel]
        info = self.infos[channel]

        def job(progress: lib.TaskProgress) -> None:
            clustered_locs, clustered_info = clusterer.cluster(
                locs,
                info,
                radius_xy=radius_xy,
                min_locs=min_locs,
                frame_analysis=frame_analysis,
                radius_z=radius_z,
                progress=progress,
            )
            self._save_clusters(
                progress,
                path,
                clustered_locs,
                clustered_info,
                save_centers,
                save_areas,
            )

        return job

    @staticmethod
    def _save_clusters(
        progress: lib.TaskProgress,
        path: str,
        clustered_locs: pd.DataFrame,
        info: list[dict],
        save_centers: bool,
        save_areas: bool,
    ) -> None:
        """Save clustered localizations and, if requested, cluster
        centers (``*_centers.hdf5``) and areas (``*_areas.csv``) next to
        them. Runs on the worker thread of a clustering task.

        Parameters
        ----------
        progress : lib.TaskProgress
            Progress of the task.
        path : str
            Path of the clustered localizations.
        clustered_locs : pd.DataFrame
            Clustered localizations.
        info : list of dicts
            Metadata of the clustered localizations.
        save_centers, save_areas : bool
            Whether to calculate and save cluster centers and areas.
        """
        # nothing is saved once the user canceled
        progress.check_canceled()
        io.save_locs(path, clustered_locs, info)
        base = os.path.splitext(path)[0]
        if save_centers:
            centers, centers_info = clusterer.find_cluster_centers(
                clustered_locs, info, progress=progress
            )
            progress.check_canceled()
            io.save_locs(base + "_centers.hdf5", centers, centers_info)
        if save_areas:
            areas = clusterer.cluster_areas(
                clustered_locs, info, progress=progress
            )
            progress.check_canceled()
            areas.to_csv(base + "_areas.csv", index=False)

    def run_jobs(
        self, jobs: list[Callable | None], description: str, title: str
    ) -> None:
        """Run worker jobs one after the other in one cancelable task.

        Parameters
        ----------
        jobs : list of callable or None
            Each takes the task's ``lib.TaskProgress`` and runs on the
            worker thread. A job may return a callable without arguments,
            which is called on the GUI thread once all jobs are done
            (e.g. to plot with pyplot). None entries are skipped.
        description : str
            Initial label of the progress dialog.
        title : str
            Window title of the progress dialog.
        """
        jobs = [job for job in jobs if job is not None]

        def compute(progress: lib.TaskProgress) -> list[Callable]:
            follow_ups = [job(progress) for job in jobs]
            return [_ for _ in follow_ups if _ is not None]

        def finish(follow_ups: list[Callable]) -> None:
            for follow_up in follow_ups:
                follow_up()

        lib.run_task(compute, description, self, finish, title=title)

    def _g5m_get_suffixes(self, params) -> tuple[str, str, bool]:
        """Get suffixes for G5M molecules and clustered locs when
        applying G5M to all channels."""
        suffix_molecules, suffix_clusters = "", ""  # default
        suffix_molecules, ok1 = QtWidgets.QInputDialog.getText(
            self.window,
            "Input Dialog",
            "Enter suffix for saving molecules",
            QtWidgets.QLineEdit.EchoMode.Normal,
            "_molmap",
        )
        if not ok1:
            return "", "", False
        if params["clustered_locs"]:
            suffix_clusters, ok2 = QtWidgets.QInputDialog.getText(
                self.window,
                "Input Dialog",
                "Enter suffix for saving clusters",
                QtWidgets.QLineEdit.EchoMode.Normal,
                "_molmap_clustered",
            )
            if not ok2:
                return "", "", False
        return suffix_molecules, suffix_clusters, True

    def g5m(self) -> None:  # noqa: C901
        """Get the channel for G5M and ensures that the data has been
        clustered."""
        channel = self.get_channel_all_seq(
            "G5M; make sure the data has been DBSCANed (or similar)."
        )
        if channel is None:
            return

        # get parameters
        params, ok = G5MDialog.getParams(self.window, channel)
        if not ok:
            return

        channels = (
            range(len(self.locs)) if channel == len(self.locs) else [channel]
        )
        max_locs_per_channel = self._g5m_max_locs_per_channel(
            channels, params["group_column"]
        )
        if max_locs_per_channel is None:  # a channel is not clustered
            return
        params["max_locs_per_cluster"] = max_locs_per_channel

        # for subcluster check plots
        if channel == len(self.locs):  # apply to all
            suffix_molecules, suffix_clusters, ok = self._g5m_get_suffixes(
                params
            )
            if not ok:
                return

            jobs = []
            for i in range(len(self.locs)):
                path_mols = (
                    os.path.splitext(self.locs_paths[i])[0]
                    + f"{suffix_molecules}.hdf5"
                )
                path_clusters = (
                    os.path.splitext(self.locs_paths[i])[0]
                    + f"{suffix_clusters}.hdf5"
                    if params["clustered_locs"]
                    else ""
                )
                jobs.append(
                    self._g5m_in_channel_job(
                        i, params, path_mols, path_clusters
                    )
                )
            self.run_jobs(jobs, "Running G5M...", "G5M")
        else:  # single channel
            base, _ = os.path.splitext(self.locs_paths[channel])
            out_path = base + "_molmap.hdf5"
            path_molecules, _ = lib.get_save_filename_ext_dialog(
                self.window,
                "Save molecules",
                out_path,
                filter="*.hdf5",
                check_ext=".yaml",
            )
            if not path_molecules:
                return

            if params["clustered_locs"]:
                out_path = base + "_molmap_clustered.hdf5"
                path_clusters, _ = lib.get_save_filename_ext_dialog(
                    self.window,
                    "Save clustered localizations",
                    out_path,
                    filter="*.hdf5",
                    check_ext=".yaml",
                )
                if not path_clusters:
                    return
            else:
                path_clusters = ""
            job = self._g5m_in_channel_job(
                channel, params, path_molecules, path_clusters
            )
            self.run_jobs([job], "Running G5M...", "G5M")

    def _g5m_in_channel_job(
        self,
        channel: int,
        params: dict,
        path_molecules: str,
        path_clusters: str,
    ) -> Callable:
        """Worker job running G5M in a given channel and saving the
        result, see ``run_jobs``. Returns the plotting of the checks,
        which uses pyplot and hence runs on the GUI thread."""
        clustering_dist, sparse_dist = 25, 80  # nm
        locs = self.locs[channel]
        info = self.infos[channel]

        def job(progress: lib.TaskProgress) -> Callable | None:
            g5m_centers, new_info, clustered_locs = g5m.g5m(
                locs=locs,
                info=info,
                min_locs=params["min_locs"],
                loc_prec_handle=params["loc_prec_handle"],
                sigma_bounds=params["sigma_bounds"],
                bootstrap_check=params["bootstrap_check"],
                calibration=params.get("calibration", None),
                mode=params.get("mode", "astigmatism"),
                covariance_type=params.get("covariance_type", "auto"),
                postprocess=params["postprocess_check"],
                max_locs_per_cluster=params["max_locs_per_cluster"][channel],
                parallel=params["multiprocessing_check"],
                group_column=params["group_column"],
                progress=progress,
            )
            if g5m_centers is None:
                return None
            progress.check_canceled()
            io.save_locs(path_molecules, g5m_centers, new_info)
            if params["clustered_locs"] and clustered_locs is not None:
                io.save_locs(path_clusters, clustered_locs, new_info)
            clust_events, sparse_events = clusterer.test_subclustering(
                g5m_centers,
                new_info,
                clustering_dist=clustering_dist,
                sparse_dist=sparse_dist,
            )

            def plot_checks() -> None:
                # automatically save the subclustering check
                base = os.path.splitext(path_molecules)[0]
                lib.plot_subclustering_check(
                    clust_events,
                    sparse_events,
                    base + "_subcluster_check.png",
                    clustering_dist=clustering_dist,
                    sparse_dist=sparse_dist,
                )
                # automatically save rel_sigma plot
                lib.plot_rel_sigma_check(
                    g5m_centers, new_info, path=base + "_relsigma_check.png"
                )

            return plot_checks

        return job

    def _g5m_max_locs_per_channel(
        self, channels, group_column: str = "group"
    ) -> dict[int, float] | None:
        """Max. locs per cluster for each channel to be processed.

        Keyed by the *absolute* channel index, because ``View._g5m``
        looks the value up by channel. A list would only be correct when
        every channel is processed; running a single channel of
        multichannel data would index out of range.

        Returns None if any channel is not clustered, meaning G5M should
        not run.
        """
        max_locs_per_channel = {}
        for i in channels:
            if not self.check_group(i, group_column):
                return None
            max_locs_per_channel[i] = self.check_max_locs(i, group_column)
        return max_locs_per_channel

    def check_group(self, channel: int, group_column: str = "group") -> bool:
        """Check whether the data has been grouped (clustered) in
        channel i using the given group column."""
        locs = self.locs[channel]
        if group_column in locs.columns:
            return True
        else:
            message = (
                f"Channel #{channel + 1} ("
                f"{self.window.dataset_dialog.checks[channel].text()})"
                f" does not contain the '{group_column}' column. Please run"
                " DBSCAN (or similar) to group the localizations first."
            )
            QtWidgets.QMessageBox.information(self.window, "Warning", message)
            return False

    def check_max_locs(self, channel: int, group_column: str = "group") -> int:
        """Check whether the data contains clusters with more localizations
        than the maximum allowed for G5M."""
        locs = self.locs[channel]
        info = self.infos[channel]
        channel_name = self.window.dataset_dialog.checks[channel].text()
        n_frames = lib.get_from_metadata(info, "Frames", raise_error=True)
        max_locs = int(0.4 * n_frames)
        _, n_locs = np.unique(locs[group_column], return_counts=True)
        if any(n_locs > max_locs):
            qm = QtWidgets.QMessageBox()
            message = (
                f"Channel #{channel + 1} ({channel_name})"
                " contains clusters which can be fiducial markers."
                " These will likely extend the computation"
                " time and possibly crash the process.\n\n"
                "Would you like to remove such clusters?"
            )
            ret = qm.question(
                self.window,
                "Warning",
                message,
                qm.StandardButton.Yes | qm.StandardButton.No,
            )
            if ret == qm.StandardButton.Yes:
                return max_locs
        return np.inf

    @check_pick
    def clear_picks(self) -> None:
        """Delete all picks."""
        with self.undo_step("Clear picks", picks=True):
            self._set_picks([], [])
        self.window.info_dialog.n_picks.setText(str(len(self._picks)))
        self.update_scene(picks_only=True)

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def draw_picks(self, image: QtGui.QImage) -> QtGui.QImage:
        """Draw all selected picks onto the image of rendered
        localizations.

        Parameters
        ----------
        image : QImage
            Image containing rendered localizations.

        Returns
        -------
        image : QImage
            Image with the drawn picks.
        """
        t_dialog = self.window.tools_settings_dialog
        return render.draw_picks(
            image=image,
            viewport=self.viewport,
            picks=self._picks,
            pick_shape=self._pick_shapes,
            pick_size=self._pick_sizes,
            point_picks=t_dialog.point_picks.isChecked(),
            annotate_picks=t_dialog.pick_annotation.isChecked(),
            style=t_dialog.pick_overlay_style(),
        )

    def draw_rectangle_pick_ongoing(self, image: QtGui.QImage) -> QtGui.QImage:
        """Draw an ongoing rectangular pick onto image.

        Parameters
        ----------
        image : QImage
            Image containing rendered localizations.

        Returns
        -------
        image : QImage
            Image with the drawn pick.
        """
        style = self.window.tools_settings_dialog.pick_overlay_style(
            drawing=True
        )
        painter = style.painter(image)
        fill = style.fill()
        if fill is not None:
            painter.setBrush(fill)

        # convert from camera units to display units
        w = (
            self._pick_size
            * self.width()
            / render.viewport_width(self.viewport)
        )

        polygon = render.get_rectangle_pick_polygon(
            self.rectangle_pick_start_x,
            self.rectangle_pick_start_y,
            self.rectangle_pick_current_x,
            self.rectangle_pick_current_y,
            w,
        )

        # draw a rectangle
        painter.drawPolygon(polygon)

        if style.center_line:
            # draw a line across the pick, over the fill
            painter.drawLine(
                self.rectangle_pick_start_x,
                self.rectangle_pick_start_y,
                self.rectangle_pick_current_x,
                self.rectangle_pick_current_y,
            )
        painter.end()
        return image

    def draw_box_pick_ongoing(self, image: QtGui.QImage) -> QtGui.QImage:
        """Draw an ongoing box pick onto image.

        Parameters
        ----------
        image : QImage
            Image containing rendered localizations.

        Returns
        -------
        image : QImage
            Image with the drawn pick.
        """
        style = self.window.tools_settings_dialog.pick_overlay_style(
            drawing=True
        )
        painter = style.painter(image)
        fill = style.fill()
        if fill is not None:
            painter.setBrush(fill)
        # the drag anchors are already in display pixels, so unlike the
        # rectangular pick no size conversion is needed
        painter.drawRect(
            QtCore.QRect(
                QtCore.QPoint(self.box_pick_start_x, self.box_pick_start_y),
                QtCore.QPoint(
                    self.box_pick_current_x, self.box_pick_current_y
                ),
            ).normalized()
        )
        painter.end()
        return image

    def draw_brush_stroke_ongoing(self, image: QtGui.QImage) -> QtGui.QImage:
        """Draw the brush stroke being painted onto image.

        Parameters
        ----------
        image : QImage
            Image containing rendered localizations.

        Returns
        -------
        image : QImage
            Image with the drawn stroke.
        """
        if not self._brush_stroke:
            return image
        stroke = (self._brush_width, self._brush_stroke)
        region = render.brush_pick_path([stroke], image.size(), self.viewport)
        style = self.window.tools_settings_dialog.pick_overlay_style(
            drawing=True
        )
        fill = style.fill(default_opacity=render.BRUSH_FILL_ALPHA / 255)
        painter = style.painter(image)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        if fill is not None:
            painter.fillPath(region, fill)
        painter.drawPath(region)
        painter.end()
        return image

    def draw_points(self, image: QtGui.QImage) -> QtGui.QImage:
        """Draw points, lines and distances between them onto image.

        Parameters
        ----------
        image : QImage
            Image containing rendered localizations.

        Returns
        -------
        image : QImage
            Image with the drawn points.
        """
        style_widget = self.window.tools_settings_dialog.measure_style
        style = self.window.tools_settings_dialog.measure_overlay_style()
        mark_width = style_widget.value("marker_size")
        # draw all finalized measurement sets (static, no live cursor)
        for point_set in self._point_sets:
            image = render.draw_points(
                image=image,
                viewport=self.viewport,
                points=point_set,
                mark_width=mark_width,
                style=style,
            )
        # draw the active set; show the live cursor cross and running
        # distance only in Measure mode while the cursor is followed
        cursor = (
            self._measure_cursor
            if self._mode == "Measure" and self._measure_following
            else None
        )
        return render.draw_points(
            image=image,
            viewport=self.viewport,
            points=self._points,
            mark_width=mark_width,
            cursor=cursor,
            style=style,
        )

    def draw_scalebar(
        self, image: QtGui.QImage, force: bool = False
    ) -> QtGui.QImage:
        """Draw the scale bar set in the Display Settings, if shown.

        Parameters
        ----------
        image : QImage
            Image containing rendered localizations.
        force : bool, optional
            If True, draw the scale bar also while it is hidden.
            Default False.

        Returns
        -------
        image : QImage
            Image with the drawn scalebar.
        """
        # the text is as large as the windows' text on screen, see
        # theme.unscaled_text for exports
        scalebar_box = self.window.display_settings_dlg.scalebar_groupbox
        return scalebar_box.draw(
            image,
            self.viewport,
            self.window.dataset_dialog.wbackground.isChecked(),
            force=force,
        )

    def draw_grid(
        self,
        image: QtGui.QImage,
        viewport: tuple | None = None,
    ) -> QtGui.QImage:
        """Draw the grid set in the Display Settings, if shown.

        Parameters
        ----------
        image : QImage
            Image containing rendered localizations.
        viewport : tuple, optional
            Field of view shown in ``image``. Default is the current
            viewport.

        Returns
        -------
        image : QImage
            Image with the drawn grid.
        """
        grid = self.window.display_settings_dlg.grid_box.grid()
        if grid is None:
            return image
        return render.draw_grid(
            image,
            self.viewport if viewport is None else viewport,
            grid,
            color_range=self._color_range,
        )

    def optimal_grid_spacing(self) -> int | None:
        """Automatic grid spacing (nm): approx. 1/10 of the current
        viewport's width, rounded like the scale bar; None without a
        view."""
        if getattr(self, "viewport", None) is None:
            return None
        width = render.viewport_width(self.viewport)
        spacing = render.optimal_scalebar_length(
            width, fraction=render.AUTO_GRID_FRACTION
        )
        return spacing if spacing > 0 else None

    def set_optimal_grid_spacing(self) -> None:
        """Set the grid spacing to ``optimal_grid_spacing`` if the
        spacing is automatic."""
        spacing = self.optimal_grid_spacing()
        if spacing is not None:
            self.window.display_settings_dlg.grid_box.set_auto_spacing(spacing)

    def draw_legend(self, image: QtGui.QImage) -> QtGui.QImage:
        """
        Draw a legend for multichannel data in the top left corner.

        Parameters
        ----------
        image : QImage
            Image containing rendered localizations.

        Returns
        -------
        image : QImage
            Image with the drawn legend.
        """
        # extract colors that are to be displayed, keys are channel
        # names and values are colors
        channel_names = []
        channel_colors = []
        for i in range(len(self.locs_paths)):
            if self.window.dataset_dialog.checks[i].isChecked():
                channel_name = self.window.dataset_dialog.checks[i].text()
                channel_names.append(channel_name)
                channel_colors.append(
                    self.window.dataset_dialog.legend_color_8bit(i)
                )
        if self.window.dataset_dialog.legend.isChecked():
            image = render.draw_legend(
                image=image,
                channel_names=channel_names,
                channel_colors=channel_colors,
                text_fontsize=theme.scaled_text_size(render.LEGEND_FONT_SIZE),
            )
        return image

    def property_colorbar_kwargs(self) -> dict | None:
        """Describe the color bar (LUT) of the currently rendered
        property, to be drawn next to an exported image.

        Returns
        -------
        kwargs : dict or None
            Arguments for ``render.colorbar_image`` /
            ``render.save_colorbar``, holding the colors and values that
            localizations are currently rendered with. None if rendering
            by property is inactive.
        """
        d_dialog = self.window.display_settings_dlg
        if not d_dialog.render_check.isChecked():
            return None
        colors = render.get_colors_from_colormap(
            d_dialog.color_step.value(),
            d_dialog.colormap_prop.currentText(),
        )
        # the rendered image is inverted with white background, so the
        # color bar is inverted too and thus shows the colors seen in
        # the image
        if self.window.dataset_dialog.wbackground.isChecked():
            colors = 1 - np.asarray(colors)
            color = QtGui.QColor("black")
            background = QtGui.QColor("white")
        else:
            color = QtGui.QColor("white")
            background = QtGui.QColor("black")
        parameter = d_dialog.parameter.currentText()
        unit = PROPERTY_UNITS.get(parameter)
        return {
            "colors": colors,
            "min_value": d_dialog.minimum_render.value(),
            "max_value": d_dialog.maximum_render.value(),
            "label": f"{parameter} ({unit})" if unit else parameter,
            "color": color,
            "background": background,
        }

    def property_colorbar(self) -> QtGui.QImage | None:
        """Build a color bar (LUT) image of the currently rendered
        property, or None if rendering by property is inactive."""
        kwargs = self.property_colorbar_kwargs()
        if kwargs is None:
            return None
        return render.colorbar_image(**kwargs)

    def save_property_colorbar(self, path: str) -> None:
        """Save the color bar (LUT) of the rendered property next to an
        exported image, as ``*_colorbar.*``.

        The format (``.png`` or ``.svg``) comes from the user settings,
        see ``io.colorbar_export_format``. Does nothing if rendering by
        property is inactive.

        Parameters
        ----------
        path : str
            Path that the image itself was saved to. The color bar is
            saved next to it.
        """
        kwargs = self.property_colorbar_kwargs()
        if kwargs is None:
            return
        base = os.path.splitext(path)[0]
        render.save_colorbar(
            base + COLORBAR_SUFFIX + io.colorbar_export_format(), **kwargs
        )

    def draw_minimap(self, image: QtGui.QImage) -> QtGui.QImage:
        """Draw a minimap showing the position of current viewport.

        Parameters
        ----------
        image : QImage
            Image containing rendered localizations.

        Returns
        -------
        image : QImage
            Image with the drawn minimap.
        """
        if self.window.display_settings_dlg.minimap.isChecked():
            color_main = (
                QtGui.QColor("yellow")
                if not self.window.dataset_dialog.wbackground.isChecked()
                else QtGui.QColor("red")
            )
            color_frame = (
                QtGui.QColor("white")
                if not self.window.dataset_dialog.wbackground.isChecked()
                else QtGui.QColor("black")
            )
            image = render.draw_minimap(
                image=image,
                viewport=self.viewport,
                max_viewport_size=self.movie_size(),
                color_main=color_main,
                color_frame=color_frame,
            )
        return image

    def draw_scene(
        self,
        viewport: tuple[tuple[float, float], tuple[float, float]],
        autoscale: bool = False,
        use_cache: bool = False,
        picks_only: bool = False,
        interactive: bool = False,
    ) -> None:
        """Render localizations in the given viewport and draws picks,
        legend, etc.

        Parameters
        ----------
        viewport : tuple
            Viewport defining the rendered FOV ``((y_min, x_min),
            (y_max, x_max))``.
        autoscale : bool, optional
            True if contrast should be optimally adjusted. Default is
            False.
        use_cache : bool, optional
            True if saved QImage of rendered locs is to be used. Default
            is False.
        picks_only : bool, optional
            True if only picks and points are to be rendered. Default is
            False.
        interactive : bool, optional
            True if the render is a live pan/zoom preview: a strided
            subsample is rendered asynchronously and followed by a
            full-quality render once the gesture pauses. Default is
            False.
        """
        if picks_only and getattr(self, "qimage_no_picks", None) is None:
            picks_only = False  # nothing rendered yet to draw picks over
        if not picks_only:
            # make sure viewport has the same shape as the main window
            self.viewport = self.adjust_viewport_to_view(viewport)
            if not use_cache:
                self.set_optimal_scalebar(silent=True)
                self.set_optimal_grid_spacing()
            if use_cache or not self.async_rendering:
                # cache redraws (contrast/colormap tweaks) are ~40 ms
                # since the fused post-processing and stay synchronous
                # for instant feedback
                qimage = self.render_scene(
                    autoscale=autoscale, use_cache=use_cache
                )
                if not use_cache:
                    # synchronous renders cover the tight viewport
                    self._image_viewport = self._viewport_key()
                self._complete_scene(
                    qimage, self._image_viewport or self._viewport_key()
                )
            else:
                # full renders run on the worker thread; meanwhile the
                # last frame is blitted to its position in the new
                # viewport, so pans and zooms track the mouse instantly
                self._show_viewport_preview()
                self._submit_async_render(
                    autoscale=autoscale, interactive=interactive
                )
            self._link_interactive = interactive
            self.viewport_changed.emit(interactive)
        else:
            self._draw_picks_and_show()

    def _viewport_key(self) -> tuple:
        """The current viewport as a hashable, comparable tuple."""
        return (
            (self.viewport[0][0], self.viewport[0][1]),
            (self.viewport[1][0], self.viewport[1][1]),
        )

    def _set_blit_source(
        self, qimage: QtGui.QImage, rendered_viewport: tuple
    ) -> None:
        """Adopt a rendered frame (covering ``rendered_viewport``, which
        may extend beyond the visible view by the render margin) as the
        source every displayed frame is composed from."""
        (_, t_x_min), (_, t_x_max) = self._viewport_key()
        (y_min, x_min), (y_max, x_max) = rendered_viewport
        tight_width = t_x_max - t_x_min
        ratio = (x_max - x_min) / tight_width if tight_width > 0 else 1.0
        self._blit_image = qimage.scaled(
            max(1, round(self.width() * ratio)),
            max(1, round(self.height() * ratio)),
            QtCore.Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        )
        self._blit_viewport = ((y_min, x_min), (y_max, x_max))

    def _compose_visible(self) -> None:
        """Compose the window view from the last rendered frame: crop
        and position it for the current viewport — margin content is
        revealed instantly on pans and zoom-outs — then draw overlays
        and picks. Regions the render never covered keep the background
        color until the next render lands."""
        source = self._blit_image
        if source is None:
            return
        (o_y_min, o_x_min), (o_y_max, o_x_max) = self._blit_viewport
        (n_y_min, n_x_min), (n_y_max, n_x_max) = self._viewport_key()
        new_width = n_x_max - n_x_min
        new_height = n_y_max - n_y_min
        if new_width <= 0 or new_height <= 0:
            return
        target = QtGui.QImage(
            max(1, self.width()), max(1, self.height()), source.format()
        )
        if self.window.dataset_dialog.wbackground.isChecked():
            target.fill(QtGui.QColor(255, 255, 255))
        else:
            target.fill(QtGui.QColor(0, 0, 0))
        px_per_cam_x = target.width() / new_width
        px_per_cam_y = target.height() / new_height
        dest = QtCore.QRectF(
            (o_x_min - n_x_min) * px_per_cam_x,
            (o_y_min - n_y_min) * px_per_cam_y,
            (o_x_max - o_x_min) * px_per_cam_x,
            (o_y_max - o_y_min) * px_per_cam_y,
        )
        painter = QtGui.QPainter(target)
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(dest, source)
        painter.end()
        target = self.window.image_overlay_dialog.draw(
            target, self._viewport_key()
        )
        target = self.draw_grid(target)
        target = self.spt.draw_tracks(target)
        # overlays go on the visible crop, so they keep their corner
        # positions regardless of the render margin
        target = self.draw_scalebar(target)
        target = self.draw_minimap(target)
        self.qimage_no_picks = self.draw_legend(target)
        self._displayed_viewport = self._viewport_key()
        self._draw_picks_and_show()

    def _show_viewport_preview(self) -> None:
        """Instant geometric feedback during pans/zooms: recompose the
        window view from the last rendered frame. Margin content
        appears immediately; the worker's render replaces it shortly."""
        self._compose_visible()

    def _complete_scene(
        self, qimage: QtGui.QImage, rendered_viewport: tuple
    ) -> None:
        """Second half of ``draw_scene``: adopt the rendered frame as
        the blit source and compose the visible view. Runs on the GUI
        thread, directly for synchronous renders or from
        ``_on_render_finished``."""
        self._set_blit_source(qimage, rendered_viewport)
        # the contrast bar below continues the image's background
        style_contrast_bar = getattr(self.window, "style_contrast_bar", None)
        if style_contrast_bar is not None:
            style_contrast_bar(self._color_range[0])
        # show the zoom in the Display Settings Dialog
        self.window.display_settings_dlg.set_display_width_silently(
            1e-3 * self.display_width()
        )
        self._compose_visible()
        self._update_renderer_label()

    def _update_renderer_label(self) -> None:
        """Show in the info dialog where renders run (GPU or CPU)."""
        try:
            text = render.backend.describe_active()
        except Exception:  # never let the info dialog break a render
            text = "unknown"
        self.window.info_dialog.renderer_label.setText(text)

    def _draw_picks_and_show(self) -> None:
        """Draw picks and points over the rendered image and display."""
        self.qimage = self.draw_picks(self.qimage_no_picks)
        self.qimage = self.draw_points(self.qimage)
        if self._rectangle_pick_ongoing:
            self.qimage = self.draw_rectangle_pick_ongoing(self.qimage)
        if self._box_pick_ongoing:
            self.qimage = self.draw_box_pick_ongoing(self.qimage)
        if self._brush_stroke_ongoing:
            self.qimage = self.draw_brush_stroke_ongoing(self.qimage)
        self.qimage = self.draw_move_shift(self.qimage)
        self.qimage = self.draw_link_crosshair(self.qimage)

        # convert to pixmap, as people with color blindness see it if
        # View > Color vision preview is on (self.qimage, which saving
        # and exporting use, keeps its colors)
        self.pixmap = QtGui.QPixmap.fromImage(
            self.window.color_vision_image(self.qimage)
        )
        self.setPixmap(self.pixmap)
        self.window.update_info()
        self.picks_drawn.emit()

    def _build_render_request(
        self, autoscale: bool = False
    ) -> tuple[dict, tuple]:
        """Snapshot everything ``render.render_scene`` needs, on the GUI
        thread (dialog reads and locs preparation are not thread safe).
        Mirrors ``render_scene``'s no-cache path, with the viewport
        inflated by ``VIEWPORT_MARGIN`` so pans and zoom-outs reveal
        already-rendered content. Returns the request and the inflated
        viewport it covers."""
        kwargs = self.get_render_kwargs()
        rendered_viewport = _expand_viewport(
            kwargs["viewport"], VIEWPORT_MARGIN
        )
        kwargs["viewport"] = rendered_viewport
        # the adaptive histogram renders whole channels from their
        # spatial index (it culls to the viewport itself)
        quadtree = kwargs["blur_method"] == "quadtree"
        locs, infos = self._prepare_locs_for_rendering(
            viewport=None if quadtree else rendered_viewport
        )
        # a backend with resident uploads gets whole channels plus the
        # pyramid's row selection (the CPU path slices the channels)
        indices = None
        if self._persistent_uploads() and not quadtree:
            indices = self._render_indices(rendered_viewport)
        render_index = self._render_pyramids(locs) if quadtree else None
        self._apply_triangulation_limit(kwargs, locs, indices)
        cmap = self.window.display_settings_dlg.colormap.currentText()
        if cmap == "Custom":
            cmap = np.uint8(np.round(255 * self.custom_cmap))
        vmin = self.window.display_settings_dlg.minimum.value()
        vmax = self.window.display_settings_dlg.maximum.value()
        contrast = None if autoscale else (vmin, vmax)
        colors = self.read_colors()
        channel_contrast = self.read_channel_contrast()
        self._remember_color_range(locs, colors, channel_contrast, cmap)
        return (
            dict(
                locs=locs,
                info=infos,
                indices=indices,
                render_index=render_index,
                global_precision=self._global_precisions(
                    locs, kwargs["blur_method"]
                ),
                **kwargs,
                contrast=contrast,
                invert_colors=(
                    self.window.dataset_dialog.wbackground.isChecked()
                ),
                background_color=self.window.dataset_dialog.background_color,
                single_channel_colormap=cmap,
                colors=colors,
                channel_contrast=channel_contrast,
                return_contrast_limits=True,
                return_raw_image=True,
            ),
            rendered_viewport,
        )

    def _remember_color_range(
        self,
        locs: pd.DataFrame | list[pd.DataFrame],
        colors: list,
        channel_contrast: list[tuple[float, float]],
        cmap: str | np.ndarray,
    ) -> None:
        """Store the colors of pixels without localizations and at the
        maximum contrast in the render about to be made, from the same
        inputs; the image overlay needs them to draw behind the
        localizations."""
        dataset_dialog = self.window.dataset_dialog
        self._color_range = render.color_range(
            None if isinstance(locs, pd.DataFrame) else len(locs),
            colors=colors,
            invert_colors=dataset_dialog.wbackground.isChecked(),
            background_color=dataset_dialog.background_color,
            single_channel_colormap=cmap,
            channel_contrast=channel_contrast,
        )

    def _user_settings(self) -> dict:
        """The user settings, re-read only when the settings file
        changed: a YAML parse costs about a millisecond, too much for
        the GUI thread on every render request. Keyed on the loader
        as well, so a patched ``io.load_user_settings`` takes effect
        immediately."""
        loader = io.load_user_settings
        try:
            mtime = os.path.getmtime(io._user_settings_filename())
        except OSError:
            mtime = None
        cached = getattr(self, "_settings_cache", None)
        if cached is not None and cached[0] == mtime and cached[1] is loader:
            return cached[2]
        try:
            settings = loader()
        except Exception:
            settings = {}
        self._settings_cache = (mtime, loader, settings)
        return settings

    def _persistent_uploads(self) -> bool:
        """Whether the active splat backend keeps localization uploads
        resident across renders (see ``render.backend.SplatBackend``)."""
        return render.backend._get_backend().persistent_uploads

    def _global_precision(self, channel: int) -> tuple[float, float] | None:
        """The blur of *Global loc. prec.* for ``channel``: the median
        ``lpx`` and ``lpy`` (nm) of all its localizations,
        computed once per loaded DataFrame and remembered, so the blur
        is the same at every zoom level and rotation and no render
        recomputes it. None when the channel has no precision columns."""
        return global_precision_of(self.locs[channel], self._precision_cache)

    def _global_precisions(self, locs, blur_method: str | None):
        """``render_scene``'s ``global_precision`` for the prepared
        ``locs`` (see ``_prepare_locs_for_rendering``): per rendered
        frame, its source channel's global precision; None unless the
        blur method is 'convolve'."""
        if blur_method != "convolve":
            return None
        return global_precisions_for(
            locs,
            self.locs,
            self._precision_cache,
            checked=lambda i: (
                len(self.locs) == 1
                or self.window.dataset_dialog.checks[i].isChecked()
            ),
        )

    @property
    def _precision_cache(self) -> dict:
        cache = getattr(self, "_precision_cache_", None)
        if cache is None:
            cache = self._precision_cache_ = {}
        return cache

    def _interaction_subsample_target(self, population: int = 0) -> int:
        """Target count of in-view locs for interactive preview renders,
        from ``settings["Render"]["interaction_subsample"]`` (read per
        gesture, so edits apply live): a non-negative int sets the
        target; 0 or ``"off"`` disables subsampling; missing, invalid
        or ``auto`` means the larger of ``INTERACTION_SUBSAMPLE_AUTO``
        and ``INTERACTION_SUBSAMPLE_FRACTION`` of the visible
        ``population``."""
        try:
            value = self._user_settings()["Render"]["interaction_subsample"]
        except Exception:
            value = None
        if (
            isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 0
        ):
            return value
        if isinstance(value, str) and value.strip().lower() == "off":
            return 0
        return max(
            INTERACTION_SUBSAMPLE_AUTO,
            int(INTERACTION_SUBSAMPLE_FRACTION * population),
        )

    def _render_pyramids(self, locs):
        """Per channel of ``locs`` (whole channels, as prepared without
        a viewport), the render pyramid the quad-tree adaptive
        histogram renders from: a single pyramid for a bare DataFrame,
        a list for a list of channels. None for the paths that rebuild
        channels per render (render by property, group splitting, the
        z slicer): the renderer then builds an index on the fly."""
        if self.window.display_settings_dlg.render_check.isChecked():
            return None
        if self.window.slicer_dialog.slicer_radio_button.isChecked():
            return None
        if len(self.locs) == 1 and "group" in self.locs[0].columns:
            return None
        if self._move_channels:
            # the dragged channels' pyramids index the coordinates at
            # the press, the renderer builds its index on the fly
            return None
        pyramids = []
        for i in range(len(self.locs)):
            if len(self.locs) > 1 and not (
                self.window.dataset_dialog.checks[i].isChecked()
            ):
                continue
            pyramids.append(self._ensure_render_index(i))
        if isinstance(locs, pd.DataFrame):
            return pyramids[0] if pyramids else None
        return pyramids

    def _render_indices(self, viewport: tuple) -> list | None:
        """Per channel, in the order ``_prepare_locs_for_rendering``
        returns them, the rows to render for a backend with resident
        uploads: the viewport pyramid's selection, or None for a
        channel where the pyramid is bypassed (the viewport covers a
        large part of the FOV, ``spatial_index._BYPASS_COVERAGE_RATIO``)
        or unavailable — the backend then culls the whole channel
        itself. None altogether for the paths that rebuild channels per
        render (render by property, group splitting, the z slicer),
        which render whole."""
        if self.window.display_settings_dlg.render_check.isChecked():
            return None
        if self.window.slicer_dialog.slicer_radio_button.isChecked():
            return None
        if len(self.locs) == 1 and "group" in self.locs[0].columns:
            return None
        indices = []
        for i in range(len(self.locs)):
            if len(self.locs) > 1 and not (
                self.window.dataset_dialog.checks[i].isChecked()
            ):
                continue
            indices.append(self._viewport_indices(i, viewport))
        return indices

    def _subsample_request(self, request: dict) -> bool:
        """Reduce a render request to a strided subsample for an
        interactive preview. Contrast limits are scaled by the sampled
        fraction so the preview keeps the full render's brightness.
        Returns False when subsampling is disabled or not needed. A
        channel carrying a row selection (``indices``, see
        ``_render_indices``) is subsampled through it, so the preview
        targets the visible population; the others through a strided
        view of the DataFrame, which a backend with resident uploads
        renders straight from its buffers.

        Whole channels without a row selection (render by property,
        and group splitting or the z slicer on a backend with resident
        uploads) count every row as population; the target is then
        rescaled by the in-view fraction, so a zoomed-in preview keeps
        its visible density."""
        target_for = self._interaction_subsample_target
        fraction = self._whole_channel_view_fraction(request)
        if fraction < 1.0:
            visible_target = target_for

            def target_for(population: int) -> int:
                target = visible_target(int(fraction * population))
                if target <= 0 or fraction <= 0.0:
                    return target
                return ceil(target / fraction)

        return subsample_request(request, target_for)

    def _whole_channel_view_fraction(self, request: dict) -> float:
        """Fraction of the rows of a request's whole (not viewport
        restricted) channels that fall inside its viewport, from the
        render-index pyramids; 1 when the channels are already
        restricted, carry a row selection, are rotated, or the pyramid
        is unavailable or bypassed (the viewport covers a large part of
        the FOV)."""
        viewport = request.get("viewport")
        if (
            viewport is None
            or request.get("indices") is not None
            or request.get("ang") is not None
        ):
            return 1.0
        if self.window.display_settings_dlg.render_check.isChecked():
            channels = [0]  # x_locs is split from the first channel
        elif self._persistent_uploads():
            channels = [
                i
                for i in range(len(self.locs))
                if len(self.locs) == 1
                or self.window.dataset_dialog.checks[i].isChecked()
            ]
        else:
            return 1.0  # the CPU path restricts channels to the viewport
        total = visible = 0
        for i in channels:
            n = len(self.locs[i])
            idx = self._viewport_indices(i, viewport)
            total += n
            visible += n if idx is None else len(idx)
        return visible / total if total else 1.0

    def _submit_async_render(
        self, autoscale: bool = False, interactive: bool = False
    ) -> None:
        """Post the newest render request to the worker (latest wins).

        Interactive requests (live pan/zoom) render a strided subsample
        with compensated contrast and arm the refine timer, which
        follows up with a full-quality render once the gesture pauses.
        """
        request, rendered_viewport = self._build_render_request(autoscale)
        if interactive:
            interactive = self._subsample_request(request)
        self._render_request_id += 1
        self._current_request_interactive = interactive
        self._render_worker.submit(
            self._render_request_id, request, rendered_viewport
        )
        if interactive:
            self._refine_timer.start()
        else:
            self._refine_timer.stop()

    def _refine_render(self) -> None:
        """Follow the last interactive preview with a full render."""
        if len(self.locs) and self.async_rendering:
            self._submit_async_render()

    def _on_render_finished(
        self,
        request_id: int,
        viewport: tuple,
        qimage: QtGui.QImage,
        n_locs: int,
        contrast_limits: tuple[float, float],
        raw_image: np.ndarray,
    ) -> None:
        """Apply a completed worker render on the GUI thread.

        The newest request's result is applied fully. A superseded
        (stale) result is still fresher than whatever is on screen, so
        rather than dropping it, it becomes the new blit source and is
        repositioned for the current viewport — during a continuous
        drag this keeps previews streaming in even though each lands
        slightly outdated. Stale results never touch the raw-image
        cache or the contrast spinboxes.
        """
        if self._render_thread is None:
            # the worker was stopped (a closed window, or a view
            # replaced by "Remove all localizations"), but a render it
            # finished before was still queued for this view
            return
        if request_id != self._render_request_id:
            # superseded: still fresher than what is on screen — adopt
            # as the blit source, repositioned for the current viewport
            self._set_blit_source(qimage, viewport)
            self._compose_visible()
            return
        if not self._current_request_interactive:
            # previews must not poison the raw-image cache (a subsampled
            # cache would corrupt later contrast redraws) nor write
            # their compensated limits into the contrast spinboxes
            self.n_locs = self._visible_n_locs(n_locs)
            self.image = raw_image
            self._image_viewport = (
                (viewport[0][0], viewport[0][1]),
                (viewport[1][0], viewport[1][1]),
            )
            vmin, vmax = contrast_limits
            self.window.display_settings_dlg.silent_minimum_update(vmin)
            self.window.display_settings_dlg.silent_maximum_update(vmax)
            self.window.link_notify("contrast")  # e.g. autoscaled
        self._complete_scene(qimage, viewport)

    def _visible_n_locs(self, rendered_n: int) -> int:
        """Localization count for the visible viewport. The render
        covers a margin beyond the view, so the count is corrected via
        the per-channel viewport pyramid where available; when a
        channel has no pyramid, or the slicer is active, the rendered
        count (which then includes the margin ring) is reported
        instead."""
        if self.window.slicer_dialog.slicer_radio_button.isChecked():
            return rendered_n
        total = 0
        for i in range(len(self.locs)):
            if len(self.locs) > 1 and not (
                self.window.dataset_dialog.checks[i].isChecked()
            ):
                continue
            pyramid = self._ensure_render_index(i)
            if pyramid is None:
                return rendered_n
            viewport = self.viewport
            if i in self._move_channels:
                # while dragged with the Move tool, the pyramid indexes
                # the coordinates at the press, before the current shift
                dx, dy = self._move_shift
                viewport = render.shift_viewport(viewport, -dx, -dy)
                x, y = self._move_origin[self._move_channels.index(i)]
            else:
                x = self.locs[i]["x"].to_numpy()
                y = self.locs[i]["y"].to_numpy()
            total += spatial_index.count_rect(pyramid, x, y, viewport)
        return total

    def stop_render_worker(self) -> None:
        """Stop the render worker thread. A render in flight is allowed
        to finish first — destroying a live QThread aborts the
        process."""
        if self._render_thread is not None:
            self._render_thread.quit()
            self._render_thread.wait()
            self._render_thread = None

    def draw_scene_slicer(
        self,
        viewport: tuple[tuple[float, float], tuple[float, float]],
        autoscale: bool = False,
        use_cache: bool = False,
        picks_only: bool = False,
    ) -> None:
        """Render z-sliced localizations in the given viewport and draw
        picks, legend, etc.

        Parameters
        ----------
        viewport : tuple
            Viewport defining the current FOV ``((y_min, x_min),
            (y_max, x_max))``.
        autoscale : bool, optional
            True if contrast should be optimally adjusted. Default is
            False.
        use_cache : bool, optional
            True if saved QImage of rendered locs is to be used. Default
            is False.
        picks_only : bool, optional
            True if only picks and points are to be rendered. Default is
            False.
        """
        # try to get a saved pixmap
        slicerposition = self.window.slicer_dialog.slicerposition
        pixmap = self.window.slicer_dialog.slicer_cache.get(slicerposition)

        if pixmap is None:  # if no pixmap found
            self.draw_scene(
                viewport,
                autoscale=autoscale,
                use_cache=use_cache,
                picks_only=picks_only,
            )
            self.window.slicer_dialog.slicer_cache[slicerposition] = (
                self.pixmap
            )
        else:
            self.setPixmap(pixmap)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        """When a file is dropped onto the window, if the file ends with
        ``.hdf5`` (or is a PyME ``.h5r``/``.hdf`` or pyMINFLUX ``.pmx``
        file), try loading localizations. If it ends with ``.txt``, try
        loading a fov file. If it ends with ``.yaml``, try loading pick
        regions. If it is a single ``.png`` or ``.tif`` image, overlay it
        (see ``ImageOverlayDialog``)."""
        urls = event.mimeData().urls()
        paths = [_.toLocalFile() for _ in urls]
        extensions = [os.path.splitext(_)[1].lower() for _ in paths]
        if extensions == [".txt"]:  # just one txt dropped
            self.load_single_txt(paths[0])
        # just one image dropped, overlay it
        image_ext = render.OVERLAY_IMAGE_EXTENSIONS
        if len(paths) == 1 and extensions[0] in image_ext:
            self.window.image_overlay_dialog.load_image(paths[0])
            return
        if extensions == [".yaml"]:  # just one yaml dropped
            file = io.load_yaml(paths[0])
            if not isinstance(file, dict):
                return
            # try loading a screenshot
            if "Max. density" in file:
                self.load_screenshot(file, paths[0])
            # load pick regions
            loaded_shape = file.get("Shape", None)
            if loaded_shape in lib.PICK_SHAPES + (io._MIXED_PICKS_SHAPE,):
                self.load_picks(paths[0])
        if extensions == [".csv"]:  # one csv: ThunderSTORM or MINFLUX
            self.add_multiple(paths)
        elif extensions == [".mat"]:  # just one mat dropped, SMAP
            self.add_multiple(paths)
        else:
            paths = [
                path
                for path, ext in zip(paths, extensions)
                if ext == ".hdf5"
                or ext in io.PYME_EXTENSIONS
                or ext in io.MINFLUX_EXTENSIONS
            ]
            self.add_multiple(paths)

    def full_fov_viewport(self) -> list[tuple[float, float]]:
        """The viewport covering the whole field of view of every
        loaded channel, ``[(0, 0), (height, width)]`` in nm (see
        ``movie_size``)."""
        movie_height, movie_width = self.movie_size()
        return [(0, 0), (movie_height, movie_width)]

    def fit_in_view(self, autoscale: bool = False) -> None:
        """Update scene with all localizations shown."""
        self.update_scene(
            viewport=self.full_fov_viewport(), autoscale=autoscale
        )

    @check_pick
    def move_to_pick(self) -> None:
        """Adjust viewport to show a pick identified by its id."""
        # get pick id
        pick_no, ok = QtWidgets.QInputDialog.getInt(
            self, "", "Input pick number: ", 0, 0, len(self._picks) - 1
        )
        if ok:
            # raise error when pick id too high
            if pick_no >= len(self._picks):
                raise ValueError("Pick number provided too high")
            else:  # calculate new viewport
                x_min, x_max, y_min, y_max = lib.pick_bounds(
                    self._picks[pick_no],
                    self._pick_shapes[pick_no],
                    self._pick_sizes[pick_no],
                )
                margin_x = MOVE_TO_PICK_MARGIN * (x_max - x_min)
                margin_y = MOVE_TO_PICK_MARGIN * (y_max - y_min)
                viewport = [
                    (y_min - margin_y, x_min - margin_x),
                    (y_max + margin_y, x_max + margin_x),
                ]
                self.update_scene(viewport=viewport)

    def export_grayscale(self, suffix: str, dpi: int = 96) -> None:
        """Export grayscale rendering of the current viewport for each
        channel separately."""
        # exported with the text sizes they always had, not those of
        # the windows
        with theme.unscaled_text():
            kwargs = self.get_render_kwargs()
            dataset_dialog = self.window.dataset_dialog
            for i in range(len(self.locs)):
                locs = self._display_locs(i)
                path = os.path.splitext(self.locs_paths[i])[0] + suffix
                # render like in self.render_scene, with the channel's own
                # contrast window (in percent of the global one)
                vmin = self.window.display_settings_dlg.minimum.value()
                vmax = self.window.display_settings_dlg.maximum.value()
                if len(self.locs) > 1:
                    span = vmax - vmin
                    low = dataset_dialog.contrast_low[i].value() / 100
                    high = dataset_dialog.contrast_high[i].value() / 100
                    vmin, vmax = vmin + low * span, vmin + high * span
                locs_ = (
                    locs.drop(columns="group")
                    if "group" in locs.columns
                    else locs
                )
                invert_colors = dataset_dialog.wbackground.isChecked()
                qimage = render.render_scene(
                    locs_,
                    self.infos[i],
                    **kwargs,
                    contrast=(vmin, vmax),
                    invert_colors=invert_colors,
                    single_channel_colormap="gray",
                )[0]
                # modify qimage like in self.draw_scene
                qimage = qimage.scaled(
                    self.width(),
                    self.height(),
                    QtCore.Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                )
                qimage = self.draw_grid(qimage)
                qimage = self.spt.draw_tracks(qimage, channels=[i])
                qimage = self.draw_scalebar(qimage)
                qimage = self.draw_minimap(qimage)
                qimage = self.draw_legend(qimage)
                qimage = self.draw_picks(qimage)
                qimage = self.draw_points(qimage)
                # save image
                if path.endswith(".pdf"):
                    render.export_qimage_to_pdf(qimage, path)
                elif path.endswith(".svg"):
                    render.export_qimage_to_svg(qimage, path)
                else:
                    qimage.save(path)

                # save metadata
                info = self.window.export_current_info(path=None)
                info["Colormap"] = "gray"
                io.save_info(os.path.splitext(path)[0] + ".yaml", [info])

                # save a copy with scale bar if not present
                display_settings = self.window.display_settings_dlg
                scalebar_box = display_settings.scalebar_groupbox
                scalebar = scalebar_box.isChecked()
                if not scalebar:
                    spath = os.path.splitext(path)[0] + "_scalebar.png"
                    self.set_optimal_scalebar(force=True, silent=True)
                    qimage_scale = self.draw_scalebar(qimage, force=True)
                    qimage_scale.save(spath)

    def _ask_channel(self, title: str, extra_items: list[str]) -> int | None:
        """Ask for a channel in an input dialog listing the paths of the
        loaded channels followed by ``extra_items``. Return the index of
        the chosen item, or None if canceled.

        The closed box shows only the end of a long path so that the
        dialog does not grow with it; the popup list shows full paths.
        """
        items = list(self.locs_paths) + extra_items
        item, ok = lib_qt.get_path_item(self, title, "Channel:", items)
        if ok and item in items:
            return items.index(item)
        return None

    def get_channel(self, title: str = "Choose a channel") -> int | None:
        """Open an input dialog to ask for a channel. Return the channel
        index or None if no locs loaded.

        Returns
        -------
        index : int or None
            Index of the chosen channel. None if no channel is selected.
        """
        n_channels = len(self.locs_paths)
        if n_channels == 0:
            return None
        elif n_channels == 1:
            return 0
        return self._ask_channel(title, [])

    def get_channel_save_locs(
        self,
        title: str = "Choose a channel to save localizations",
    ) -> int | None:
        """Open an input dialog to ask which channel to save. There is
        an option to save all channels separately or merge them
        together.

        Returns
        -------
        index : int or None
            Index of the chosen channel. None if no channel is selected.
        """
        n_channels = len(self.locs_paths)
        if n_channels == 0:
            return None
        elif n_channels == 1:
            return 0
        return self._ask_channel(
            title, ["Apply to all sequentially", "Combine all channels"]
        )

    def get_channel_all_seq(
        self,
        title: str = "Choose a channel",
    ) -> int | None:
        """Open an input dialog to ask for a channel. Return a channel
        index or None if no locs loaded. If apply to all at once is
        chosen, the index is equal to the number of channels loaded.

        Returns
        -------
        index : int or None
            Index of the chosen channel. None if no channel is selected.
        """
        n_channels = len(self.locs_paths)
        if n_channels == 0:
            return None
        elif n_channels == 1:
            return 0
        return self._ask_channel(title, ["Apply to all sequentially"])

    def get_channel3d(self, title: str = "Select channel") -> int | None:
        """Similar to ``self.get_channel``, used in selecting 3D picks.
        Add an option to show all channels simultaneously."""
        n_channels = len(self.locs_paths)
        if n_channels == 0:
            return None
        elif n_channels == 1:
            return 0
        return self._ask_channel(title, ["Show all channels"])

    def get_render_kwargs(
        self,
        viewport: (
            tuple[tuple[float, float], tuple[float, float]] | None
        ) = None,
        disp_px_size: float | None = None,
        min_blur_width: float | None = None,
        blur_method: str | None = None,
    ) -> dict:
        """Return a dictionary to be used for the keyword arguments of
        ``picasso.render.render``.

        Parameters
        ----------
        viewport : tuple, optional
            Specifies the FOV to be rendered ``((y_min, x_min),
            (y_max, x_max))``. If None, the current viewport is taken.
            Default is None.
        disp_px_size : float, optional
            Display pixel size in nm. If None, the value from Display
            Settings Dialog is taken. Default is None.
        min_blur_width : float, optional
            Minimum blur width in nm. If None, the value from Display
            Settings Dialog is taken. Default is None.
        blur_method : str, optional
            Blur method to be used. If None, the method selected in
            Display Settings Dialog is taken. Default is None.

        Returns
        -------
        kwargs : dict
            Contains blur method, display pixel size, viewport and min
            blur width.
        """
        # blur method
        disp_dlg = self.window.display_settings_dlg
        # if self._pan:  # no blur when panning
        #     blur_method = None
        # else:  # selected method
        if blur_method is None:
            blur_method = disp_dlg.blur_methods[
                disp_dlg.blur_buttongroup.checkedButton()
            ]
        else:
            blur_method = {
                "None": None,
                "One-pixel": "smooth",
                "Global loc. prec.": "convolve",
                "Individual loc. prec.": "gaussian",
                "Individual loc. prec., iso": "gaussian_iso",
                "Adaptive hist. (quad-tree)": "quadtree",
                "Jittered triangulation": "triangulation",
            }[blur_method]  # convert from display name to render name

        # the display pixel size at which one rendered pixel is one
        # screen pixel
        optimal_disp_px_size = 1 / self.display_pixels_per_viewport_pixels()
        if disp_px_size is None:
            # a rendered pixel cannot be smaller than a screen pixel
            disp_dlg.set_min_disp_px_silently(optimal_disp_px_size)
            if disp_dlg.dynamic_disp_px.isChecked():
                disp_dlg.set_disp_px_silently(optimal_disp_px_size)
                # exact, the spin box rounds to its decimals
                disp_px_size = optimal_disp_px_size
            else:
                disp_px_size = disp_dlg.disp_px_size.value()

        # viewport and min blur
        viewport = self.viewport if viewport is None else viewport

        min_blur_width = float(
            disp_dlg.min_blur_width.value()
            if min_blur_width is None
            else min_blur_width
        )
        max_blur_width = self._max_blur_width()
        if max_blur_width is not None:
            max_blur_width = float(max_blur_width)

        kwargs = {
            "disp_px_size": disp_px_size,
            "viewport": viewport,
            "blur_method": blur_method,
            "min_blur_width": min_blur_width,
            "max_blur_width": max_blur_width,
            "quadtree_capacity": disp_dlg.quadtree_capacity.value(),
            "triangulation_passes": disp_dlg.triangulation_passes.value(),
            "triangulation_jitter": disp_dlg.triangulation_jitter.value(),
        }
        return kwargs

    def _apply_triangulation_limit(self, kwargs: dict, locs, indices) -> None:
        """Render the histogram instead of the jittered triangulation
        when more localizations than the display settings' limit are
        in view (Qhull costs about 0.3 s per pass per 200k rows), and
        say so in the display settings; ``kwargs`` is updated in
        place. ``locs`` and ``indices`` are the prepared channels and
        their row selections (None entries render every row)."""
        dialog = self.window.display_settings_dlg
        if kwargs.get("blur_method") != "triangulation":
            dialog.set_triangulation_note(None)
            return
        channels = [locs] if isinstance(locs, pd.DataFrame) else locs
        if indices is None:
            indices = [None] * len(channels)
        n = sum(
            len(channel) if idx is None else len(idx)
            for channel, idx in zip(channels, indices)
        )
        if n > dialog.triangulation_max_locs.value():
            kwargs["blur_method"] = None
            dialog.set_triangulation_note(n)
        else:
            dialog.set_triangulation_note(None)

    def _max_blur_width(self) -> float | None:
        """Maximum localization precision rendered by the individual
        blur methods, in nm, from ``settings["Render"]["max_blur_width"]``
        (read per render, so edits apply live): a positive number sets
        the limit, ``0`` or ``"off"`` disables it (everything renders),
        and a missing or invalid value means
        ``lib.RENDER_MAX_BLUR_WIDTH_DEFAULT``."""
        try:
            value = self._user_settings()["Render"]["max_blur_width"]
        except Exception:
            return lib.RENDER_MAX_BLUR_WIDTH_DEFAULT
        if isinstance(value, str) and value.strip().lower() == "off":
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return lib.RENDER_MAX_BLUR_WIDTH_DEFAULT
        if value <= 0:
            return None
        return float(value)

    def load_single_txt(self, path: str) -> None:
        """Tries to load a single .txt file that contains either FOV
        coordinates or is a drift correction file (both in nm; files
        written before Picasso 1.0 are in camera pixels and converted
        with the camera pixel size of the channels' metadata)."""
        try:
            data = np.loadtxt(path)
        except ValueError:
            return
        if data.shape == (4,):  # try loading FOV
            fov = self.read_fov_file(path)
            if fov is not None:
                self.load_fov_drop(fov)
        elif data.ndim == 2 and data.shape[1] in [2, 3]:  # try loading drift
            channel = self.get_channel_all_seq(
                "Select channel for drift correction"
            )
            if channel is None:
                return
            drift = self._read_drift_file(path, channel)
            if drift is not None:
                self.load_drift_drop(channel, drift)

    def _load_or_report(self, loader, path: str, **kwargs):
        """Load ``path`` with ``loader`` (see
        ``lib_qt.load_or_ask_pixelsize``), telling the user why the file
        could not be opened, e.g., a newer format version. None if
        canceled or not loaded."""
        try:
            return lib_qt.load_or_ask_pixelsize(self, loader, path, **kwargs)
        except lib.FILE_LOAD_ERRORS as error:
            lib.show_load_error(self, path, error)
            return None

    def _read_drift_file(
        self, path: str, channel: int = 0
    ) -> pd.DataFrame | None:
        """Read a drift .txt file in nm (see ``io.load_drift``); a file
        written before Picasso 1.0 (x, y in camera pixels) is converted
        with the camera pixel size of ``channel`` (its metadata), which
        the user is asked for if no channel is loaded. None if
        canceled or not loaded."""
        pixelsizes = self.pixelsizes
        if channel >= len(pixelsizes):  # all channels: the first one's
            channel = 0
        return self._load_or_report(
            io.load_drift,
            path,
            pixelsize=pixelsizes[channel] if pixelsizes else None,
        )

    def read_fov_file(self, path: str) -> FloatArray1D | None:
        """Read a FOV .txt file in nm (see ``load_fov_file``); a file
        written before Picasso 1.0 (camera pixels) is converted with the
        camera pixel size of the first channel (its metadata), which the
        user is asked for if no channel is loaded. None if canceled."""
        pixelsizes = self.pixelsizes
        return self._load_or_report(
            load_fov_file,
            path,
            pixelsize=pixelsizes[0] if pixelsizes else None,
        )

    def load_fov_drop(self, fov: FloatArray1D) -> None:
        """Show the FOV ``(x, y, width, height)`` (nm) of a dropped FOV
        .txt file."""
        (x, y, w, h) = fov
        if w > 0 and h > 0:
            self.window.resize_view_to_fov(w, h)
            viewport = [(y, x), (y + h, x + w)]
            self.update_scene(viewport=viewport)
            self.window.info_dialog.xy_label.setText(f"{x:.1f} / {y:.1f} nm")
            self.window.info_dialog.wh_label.setText(f"{w:.1f} / {h:.1f} nm")

    def load_drift_drop(self, channel: int, drift: pd.DataFrame) -> None:
        """Apply the drift of a dropped .txt file (2 or 3 columns, see
        ``io.load_drift``) to localizations. If ``channel`` equals the
        number of loaded channels, the drift is applied to all channels
        sequentially (only if every localization channel and the drift
        file share the same number of frames)."""
        if channel == len(self.locs_paths):  # apply to all sequentially
            n_frames_all = [
                lib.get_from_metadata(info, "Frames") for info in self.infos
            ]
            # all channels and the drift file must have the same
            # number of frames before applying to all channels
            if len(set(n_frames_all)) > 1 or drift.shape[0] != n_frames_all[0]:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Drift file mismatch",
                    (
                        "Cannot apply the drift file to all channels "
                        "because the localization channels and the drift "
                        "file do not all have the same number of frames. "
                        f"The channels have {n_frames_all} frames and the "
                        f"drift file has {drift.shape[0]} frames."
                    ),
                )
                return
            with self.undo_step("Apply drift"):  # one step to undo
                for ch in range(len(self.locs_paths)):
                    self._load_drift_drop(ch, drift)
        else:
            self._load_drift_drop(channel, drift)

    def _load_drift_drop(self, channel: int, drift: pd.DataFrame) -> None:
        """Apply a loaded drift .txt file (2 or 3 columns, see
        ``io.load_drift``) to a single channel after checking its number
        of frames and dimensions."""
        n_frames = lib.get_from_metadata(self.infos[channel], "Frames")
        n_dim = 3 if hasattr(self.locs[channel], "z") else 2
        if drift.shape[0] != n_frames or drift.shape[1] != n_dim:
            QtWidgets.QMessageBox.warning(
                self,
                "Drift file mismatch",
                (
                    f"Drift file has {drift.shape[0]} frames and "
                    f"{drift.shape[1]} dimensions, but channel "
                    f"{channel} has {n_frames} frames and {n_dim} "
                    "dimensions. Please provide a drift file with the "
                    "correct number of frames and dimensions."
                ),
            )
            return
        # as in apply_drift; the metadata record the file (drift.attrs)
        with self.undo_step("Apply drift"):
            self._apply_drift(channel, drift)
            self._driftfiles[channel] = drift.attrs.get("Path")

    def _read_picks_file(self, path: str) -> tuple | None:
        """Read a picks .yaml file in nm (see ``io.load_picks``); a file
        written before Picasso 1.0 (camera pixels) is converted with
        the camera pixel size of the first channel (its metadata), which
        the user is asked for if no channel is loaded. None if
        canceled."""
        pixelsizes = self.pixelsizes
        return self._load_or_report(
            io.load_picks,
            path,
            pixelsize=pixelsizes[0] if pixelsizes else None,
        )

    def load_picks(self, path: str) -> None:
        """Load picks from .yaml file (nm; see ``_read_picks_file`` for
        files written before Picasso 1.0).

        Raises
        ------
        ValueError
            If .yaml file is not recognized.
        """
        loaded = self._read_picks_file(path)
        if loaded is None:  # canceled
            return
        tools_dlg = self.window.tools_settings_dialog
        picks, shape, size = loaded
        with self.undo_step("Load pick regions", picks=True):
            self._set_picks(picks, shape, size)
        # every pick keeps its shape and size; with one shape, the pick
        # tool takes it, and the size if shared, so new picks match
        if isinstance(shape, str):
            tools_dlg.pick_shape.setCurrentText(shape)
            if np.ndim(size) == 0 and size is not None:
                self._size_spin_box(shape).setValue(size)
        brushes = [
            pick
            for pick, shape_ in zip(self._picks, self._pick_shapes)
            if shape_ == "Brush"
        ]
        if brushes:
            # brush strokes keep their own widths; seed the spin box
            # with the widest one so the next stroke matches the picks
            widest = max(stroke[0] for pick in brushes for stroke in pick)
            tools_dlg.brush_width.setValue(widest)

        # update Info Dialog
        self.update_pick_info_short()
        self.update_scene(picks_only=True)

    def load_screenshot(  # noqa: C901
        self, file: dict, path: str = "The view settings file"
    ) -> None:
        """Load screenshot settings from a .yaml file (see
        ``Window.export_current_info``) read from ``path``. Files
        written before Picasso 1.0 (no ``picasso_format``) store the FOV
        in camera pixels and the zoom as screen pixels per camera pixel;
        both are converted with the camera pixel size of the first
        channel (its metadata), which the user is asked for if no
        channel is loaded. A file of a newer major format version is
        refused (see ``io.check_format_version``)."""
        try:
            io.check_format_version(
                file.get(io.FORMAT_VERSION_ATTR),
                path,
                kind="view settings file",
            )
        except io.FileFormatError as error:
            lib.show_load_error(self, path, error)
            return
        disp_dlg = self.window.display_settings_dlg
        legacy_file = io.FORMAT_VERSION_ATTR not in file
        pixelsizes = self.pixelsizes
        pixelsize = pixelsizes[0] if pixelsizes else None
        if pixelsize is None and (
            (legacy_file and FOV_KEY not in file)
            or (ZOOM_KEY not in file and file.get(LEGACY_ZOOM_KEY))
            or "Min. blur (cam. px)" in file
        ):
            pixelsize = lib_qt.ask_pixelsize(self, path)
            if pixelsize is None:  # canceled
                return
        if FOV_KEY in file:
            x, y, w, h = file[FOV_KEY]
        else:
            x, y, w, h = file[LEGACY_FOV_KEY]
            if legacy_file:
                x, y, w, h = (_ * pixelsize for _ in (x, y, w, h))
        # nm per screen pixel
        zoom = file.get(ZOOM_KEY)
        if zoom is None and file.get(LEGACY_ZOOM_KEY):
            # screen pixels per camera pixel
            zoom = pixelsize / file[LEGACY_ZOOM_KEY]
        if zoom:
            # the view shows the FOV at the saved zoom
            self.window.resize_view(w / zoom, h / zoom)
        viewport = [(y, x), (y + h, x + w)]
        self.update_scene(viewport=viewport)
        if "Max. density" in file:
            disp_dlg.maximum.setValue(file["Max. density"])
        if "Min. density" in file:
            disp_dlg.minimum.setValue(file["Min. density"])
        if "Colormap" in file:
            disp_dlg.colormap.setCurrentText(file["Colormap"])
        if "Blur method" in file:
            for button in disp_dlg.blur_buttongroup.buttons():
                if button.text() == file["Blur method"]:
                    button.setChecked(True)
                    break
        if "Min. blur (cam. px)" in file:
            disp_dlg.min_blur_width.setValue(
                file["Min. blur (cam. px)"] * pixelsize
            )
        elif "Min. blur (nm)" in file:
            disp_dlg.min_blur_width.setValue(file["Min. blur (nm)"])
        if (
            "Display pixel size (nm)" in file
            and not disp_dlg.dynamic_disp_px.isChecked()
        ):
            disp_dlg.disp_px_size.setValue(file["Display pixel size (nm)"])
        if "Colors" in file and len(file["Colors"]) == len(self.locs):
            dataset_dialog = self.window.dataset_dialog
            missing: list[str] = []
            for i, color in enumerate(file["Colors"]):
                try:
                    dataset_dialog.resolve_color_identifier(color)
                except ValueError:
                    missing.append(color)
                    fallback = dataset_dialog.default_channel_color(i)
                    dataset_dialog.colorselection[i].setCurrentText(fallback)
                    continue
                dataset_dialog.colorselection[i].setCurrentText(color)
            if missing:
                QtWidgets.QMessageBox.information(
                    self,
                    "Unknown colors",
                    "Some saved color identifiers were not found and "
                    "have been replaced with defaults: "
                    + ", ".join(sorted(set(missing))),
                )
        if "Scalebar length (nm)" in file:
            disp_dlg.scalebar.setValue(file["Scalebar length (nm)"])
        elif "Scale bar length (nm)" in file:
            disp_dlg.scalebar.setValue(file["Scale bar length (nm)"])
        channel_contrast = file.get(CHANNEL_CONTRAST_KEY)
        if channel_contrast is not None and len(channel_contrast) == len(
            self.locs
        ):
            dataset_dialog = self.window.dataset_dialog
            for i, (low, high) in enumerate(channel_contrast):
                dataset_dialog.set_channel_contrast(i, low, high, update=False)
            dataset_dialog.update_channel_contrast()

    def subtract_picks(self, path: str) -> None:
        """Clear selected picks whose centers lie in the picks loaded
        from path. Only circular picks can be subtracted; for other
        shapes, a warning is shown.

        Parameters
        ----------
        path : str
            Path specifying .yaml file with picks.
        """
        # not with the check_circular_picks decorator, which would drop
        # the path
        if not self._picks_have_shapes("Circle"):
            QtWidgets.QMessageBox.warning(
                self,
                "Pick Error",
                "This operation is only implemented for these pick "
                "shapes: Circle.",
            )
            return
        loaded = self._read_picks_file(path)
        if loaded is None:  # canceled
            return
        picks, shape, diameters = loaded
        if shape != "Circle":
            QtWidgets.QMessageBox.warning(
                self,
                "Pick Error",
                "Only circular picks can be subtracted; the file holds "
                f"{_describe_pick_shapes(shape)}.",
            )
            return
        if not len(picks):
            return
        # each loaded pick covers the centers within its own radius
        radii = np.broadcast_to(np.asarray(diameters) / 2, (len(picks),))
        covered = np.any(
            euclidean_distances(self._picks, picks) < radii[np.newaxis, :],
            axis=1,
        )
        with self.undo_step("Subtract pick regions", picks=True):
            self._keep_picks(np.flatnonzero(~covered).tolist())

        self.update_pick_info_short()
        self.update_scene(picks_only=True)

    def map_to_movie(self, position: QtCore.QPoint) -> QtCore.QPoint:
        """Convert coordinates from screen pixels to nm."""
        v_height, v_width = render.viewport_size(self.viewport)
        x_rel = position.x() / self.width()
        x_movie = x_rel * v_width + self.viewport[0][1]
        y_rel = position.y() / self.height()
        y_movie = y_rel * v_height + self.viewport[0][0]
        return x_movie, y_movie

    def max_movie_height(self) -> float:
        """Return maximum height (nm) of the fields of view of all
        loaded channels, see ``lib.field_of_view``."""
        return max(lib.field_of_view(info)[1] for info in self.infos)

    def max_movie_width(self) -> float:
        """Return maximum width (nm) of the fields of view of all loaded
        channels, see ``lib.field_of_view``."""
        return max(lib.field_of_view(info)[0] for info in self.infos)

    def _mouse_move_pick(self, event: QtCore.QEvent) -> None:
        """Update the in-progress rectangular, box or brush pick
        shape while the mouse is dragged."""
        if self._pick_shape == "Rectangle":
            if self._rectangle_pick_ongoing:
                self.rectangle_pick_current_x = event.pos().x()
                self.rectangle_pick_current_y = event.pos().y()
                self.update_scene(picks_only=True)
        elif self._pick_shape == "Box":
            if self._box_pick_ongoing:
                self.box_pick_current_x = event.pos().x()
                self.box_pick_current_y = event.pos().y()
                self.update_scene(picks_only=True)
        elif self._pick_shape == "Brush":
            if self._brush_stroke_ongoing:
                self.extend_brush_stroke(event.pos())

    def mouseMoveEvent(self, event: QtCore.QEvent) -> None:
        """Drawing zoom-in rectangle, panning or drawing a rectangular
        pick."""
        if not self.n_channels:  # not locs: hovering reads nothing back
            return
        if self.window.link_group is not None:
            self.cursor_moved.emit(self.map_to_movie(event.pos()))
        self._drop_stale_drags(event.buttons())

        # panning (right button, or Ctrl + left button in any tool)
        if self._pan:
            rel_x_move = (event.pos().x() - self.pan_start_x) / self.width()
            rel_y_move = (event.pos().y() - self.pan_start_y) / self.height()
            self.pan_relative(rel_y_move, rel_x_move)
            self.pan_start_x = event.pos().x()
            self.pan_start_y = event.pos().y()
            return

        # dragging the zoom-in rectangle (Zoom tool, or Shift + left in
        # every tool), in any direction
        if self.zoom_rectangle.active:
            self.zoom_rectangle.move(event.pos())
            return

        # if drawing a rectangular or box pick
        if self._mode == "Pick":
            self._mouse_move_pick(event)
        elif self._mode == "Move":
            self._mouse_move_move(event)
        # live update of the measuring cross and distance
        elif self._mode == "Measure" and self._measure_following:
            self._measure_cursor = self.map_to_movie(event.pos())
            self.update_scene(picks_only=True)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        """Hide the live measuring cross and the linked windows'
        crosshairs when the cursor leaves the canvas."""
        if self._mode == "Measure" and self._measure_cursor is not None:
            self._measure_cursor = None
            if self.n_channels:
                self.update_scene(picks_only=True)
        if self.window.link_group is not None:
            self.cursor_moved.emit(None)
        super().leaveEvent(event)

    def _drop_stale_drags(self, buttons) -> None:
        """End a pan or a zoom-in rectangle whose button is no longer
        held.

        The release that ends a drag can be lost (e.g., a dialog or
        another app takes the mouse mid-drag); without this, a stuck
        pan swallows every later drag, so no zoom-in rectangle is
        drawn.
        """
        if self._pan and not buttons & self._pan_button:
            self._stop_pan()
        if self.zoom_rectangle.active and not (
            buttons & QtCore.Qt.MouseButton.LeftButton
        ):
            self.zoom_rectangle.drop()

    def _start_pan(self, event: QtCore.QEvent) -> None:
        """Begin dragging the view; ``_pan_button`` remembers which
        button (right, or left with Ctrl) has to be released to end it."""
        self._pan = True
        self._pan_button = event.button()
        self.pan_start_x = event.pos().x()
        self.pan_start_y = event.pos().y()
        self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
        event.accept()

    def _stop_pan(self) -> None:
        """End dragging the view and restore the active tool's cursor."""
        self._pan = False
        self._pan_button = None
        self.update_cursor()
        self.update_scene()

    @staticmethod
    def _is_pan_shortcut(button, left: bool, modifiers) -> bool:
        """True for the middle button, or left + Ctrl (Cmd on macOS)
        or Alt (Option), the pan shortcuts available in every tool
        (the same bindings as the 3D window)."""
        return button == QtCore.Qt.MouseButton.MiddleButton or (
            left
            and modifiers
            & (
                QtCore.Qt.KeyboardModifier.ControlModifier
                | QtCore.Qt.KeyboardModifier.AltModifier
            )
        )

    @staticmethod
    def _is_zoom_rectangle_shortcut(left: bool, modifiers) -> bool:
        """True for left + Shift, the zoom-rectangle shortcut
        available in every tool."""
        shift = QtCore.Qt.KeyboardModifier.ShiftModifier
        return bool(left and modifiers & shift)

    def _mouse_press_zoom(self, event: QtCore.QEvent, left: bool) -> None:
        """Start a zoom-in rectangle (left click) or panning (right
        click) in the Zoom tool."""
        if left:
            self._start_zoom_rectangle(event)
        elif event.button() == QtCore.Qt.MouseButton.RightButton:
            self._start_pan(event)
        else:
            event.ignore()

    def _mouse_press_pick(self, event: QtCore.QEvent) -> None:
        """Start drawing a rectangular, box or brush pick shape on
        left click."""
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            if self._pick_shape == "Rectangle":
                self._rectangle_pick_ongoing = True
                self.rectangle_pick_start_x = event.pos().x()
                self.rectangle_pick_start_y = event.pos().y()
                self.rectangle_pick_start = self.map_to_movie(event.pos())
            elif self._pick_shape == "Box":
                self._box_pick_ongoing = True
                self.box_pick_start_x = event.pos().x()
                self.box_pick_start_y = event.pos().y()
                self.box_pick_current_x = event.pos().x()
                self.box_pick_current_y = event.pos().y()
                self.box_pick_start = self.map_to_movie(event.pos())
            elif self._pick_shape == "Brush":
                self._brush_stroke_ongoing = True
                self._brush_stroke = [self.map_to_movie(event.pos())]
                self._brush_last_pos = event.pos()

    def _move_tool_channels(self) -> tuple[int, ...]:
        """The channels dragged by the Move tool, as selected in the
        Tools settings: one channel or all of them."""
        return self.window.tools_settings_dialog.move_channels()

    def _mouse_press_move(self, event: QtCore.QEvent) -> None:
        """Start dragging the channel(s) selected for the Move tool on
        left click."""
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            event.ignore()
            return
        channels = tuple(
            i for i in self._move_tool_channels() if len(self.locs[i])
        )
        if not channels:
            return
        # one step to undo, recorded on the release
        self.begin_undo_step("Move")
        self._move_channels = channels
        self._move_start = self.map_to_movie(event.pos())
        # the columns are replaced, never modified, while dragging, so
        # these keep the coordinates at the press; every preview is
        # computed from them, which avoids accumulating rounding errors
        self._move_origin = [
            (self.locs[i]["x"].to_numpy(), self.locs[i]["y"].to_numpy())
            for i in channels
        ]
        self._move_shift = (0.0, 0.0)
        self._move_cursor = event.pos()
        for i in channels:
            self.index_blocks[i] = None
        self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
        event.accept()

    def _mouse_move_move(self, event: QtCore.QEvent) -> None:
        """Translate the dragged channel(s) with the cursor and render
        an interactive preview."""
        if not self._move_channels:
            return
        x, y = self.map_to_movie(event.pos())
        dx = x - self._move_start[0]
        dy = y - self._move_start[1]
        self._move_shift = (dx, dy)
        self._move_cursor = event.pos()
        for i, (x0, y0) in zip(self._move_channels, self._move_origin):
            self._set_channel_xy(i, x0 + np.float32(dx), y0 + np.float32(dy))
        # a gesture that repeats rapidly: preview now, refine on idle
        self.update_scene(interactive=True)

    def _mouse_release_move(self, event: QtCore.QEvent) -> None:
        """Finish dragging: fit the canvas and record the move as a
        step to undo."""
        if not self._move_channels:
            return
        channels = self._move_channels
        dx, dy = self._move_shift
        self._move_channels = ()
        self._move_start = None
        self._move_origin = None
        self._move_shift = (0.0, 0.0)
        self._move_cursor = None
        event.accept()
        try:
            if dx == 0 and dy == 0:  # nothing moved: no step is recorded
                self.update_cursor()
                return
            for i in channels:
                self._record_manual_shift(i, dx, dy)
            self.locs_moved(channels)
        finally:
            self.end_undo_step()

    def _set_channel_xy(
        self, channel: int, x: lib.FloatArray1D, y: lib.FloatArray1D
    ) -> None:
        """Replace the x and y columns of ``channel``.

        New arrays are assigned rather than written into the existing
        ones: the GPU backend keys its resident uploads on the array
        memory, so an in-place change would render the old positions.
        """
        locs = self.locs[channel]
        locs["x"] = x
        locs["y"] = y

    def _record_manual_shift(self, channel: int, dx: float, dy: float) -> None:
        """Accumulate the shift of ``channel`` done with the Move tool
        (nm) in its metadata."""
        info = self.infos[channel]
        for key, shift in zip(MANUAL_SHIFT_KEYS, (dx, dy)):
            info[-1][key] = float(
                lib.get_from_metadata(info, key, 0.0) + shift
            )

    # --- Undo and Redo, see render_undo --- #

    @contextlib.contextmanager
    def undo_step(
        self, label: str, *, picks: bool = False, points: bool = False
    ) -> Generator[None, None, None]:
        """Record the changes of the localizations made inside as one
        step that File > Undo takes back (see ``picasso.gui.render_undo``).

        Steps inside another step belong to it, e.g., each channel of an
        action applied to all of them. Nothing is recorded if nothing
        changed.

        Parameters
        ----------
        label : str
            Name of the action, shown in the tooltips of Undo and Redo.
        picks : bool, optional
            If True, the picks are put back as well, for an action that
            changes them. Default is False: undoing a step leaves the
            picks as they are, apart from following a translated canvas.
        points : bool, optional
            If True, the measured points are put back as well, for an
            action that changes them. Default is False.
        """
        self.begin_undo_step(label, picks=picks, points=points)
        try:
            yield
        finally:
            self.end_undo_step()

    def begin_undo_step(
        self, label: str, *, picks: bool = False, points: bool = False
    ) -> None:
        """Begin a step to undo, which ``end_undo_step`` records, e.g.,
        on the press and on the release of the mouse; see
        ``undo_step``."""
        if self.history.begin(label):
            names = [
                name
                for name, taken in (("picks", picks), ("points", points))
                if taken
            ]
            self.history.take(
                self._history_channels(),
                self.group_color,
                self._overlay_state(names),
            )

    def end_undo_step(self) -> None:
        """End a step begun with ``begin_undo_step`` and, for the
        outermost one, record it."""
        if self.history.end():
            self.history.record(
                self._history_channels(),
                self.group_color,
                self._overlay_state(self.history.overlays_taken),
            )
            self.window.update_undo_actions()

    def _history_channels(self) -> render_undo.Channels:
        return render_undo.Channels(
            self.locs, self.infos, self._drift, self._driftfiles
        )

    def _overlay_state(
        self, names: tuple[str, ...] | list[str] = ("picks", "points")
    ) -> dict[str, tuple]:
        """Copies of the overlays ``names`` that steps put back (see
        ``render_undo.Step.overlays``): ``"picks"``, the picks, their
        shapes and sizes, and ``"points"``, the measured points being
        drawn and the finished sets. Polygons are copied, as drawing
        them adds to them in place."""
        state = {}
        if "picks" in names:
            state["picks"] = (
                render_link.copy_picks(self._pick_list),
                list(self._pick_shapes),
                list(self._pick_sizes),
            )
        if "points" in names:
            state["points"] = (
                list(self._points),
                [list(points) for points in self._point_sets],
            )
        return state

    def undo(self) -> bool:
        """Undo the last step that changed the localizations, the picks
        or the measured points (File > Undo).

        Returns
        -------
        undone : bool
            Whether a step was undone.
        """
        return self._undo_or_redo(redo=False)

    def redo(self) -> bool:
        """Redo the last step undone (File > Redo); returns whether a
        step was redone."""
        return self._undo_or_redo(redo=True)

    def _undo_or_redo(self, redo: bool) -> bool:
        # not while a step is made, e.g., channels are dragged
        if self._move_channels or lib_qt.gui_busy():
            return False
        change = self.history.redo if redo else self.history.undo
        title = "Redo" if redo else "Undo"
        changed = False
        try:
            changed = change(
                self._history_channels(),
                self.group_color,
                self._overlay_state(),
                self._apply_history_step,
            )
        except render_undo.StaleHistoryError:
            QtWidgets.QMessageBox.information(
                self,
                title,
                "The localizations were changed in a way that cannot be"
                " undone (e.g., by a plugin), so the steps to undo and"
                " redo were forgotten.",
            )
        except io.SpillError as error:
            QtWidgets.QMessageBox.warning(
                self,
                title,
                f"The step could not be read back from the disk ({error}),"
                " so the steps to undo and redo were forgotten.",
            )
        self.window.update_undo_actions()
        return changed

    # the locs are put back here, next to the index invalidation, as
    # the undo and index guards of the tests require
    def _apply_history_step(  # noqa: C901
        self, step: render_undo.Step
    ) -> None:
        """Put back what ``step`` holds (see ``undo``) and redraw.

        Picks, measured points and the viewport follow the canvas if the
        step translated it (see ``fit_canvas``).
        """
        offset = self._canvas_offset()
        for channel, record in step.records.items():
            if record.table is not None:
                table = record.table.load()
                if record.full:
                    self.locs[channel] = table
                else:
                    # new arrays, as for the Move tool
                    locs = self.locs[channel]
                    for name in table.columns:
                        locs[name] = table[name].to_numpy()
            if record.info is not None:
                self.infos[channel] = record.info
            if record.drift is not None:
                self._drift[channel], self._driftfiles[channel] = record.drift
        if step.group_color is not render_undo.UNCHANGED:
            self.group_color = step.group_color
        if "picks" in step.overlays:
            picks, shapes, sizes = step.overlays["picks"]
            self._set_picks(render_link.copy_picks(picks), shapes, sizes)
            self.update_pick_info_short()
        if "points" in step.overlays:
            points, point_sets = step.overlays["points"]
            self._points = list(points)
            self._point_sets = [list(p) for p in point_sets]
        dx, dy = np.subtract(self._canvas_offset(), offset)
        if dx or dy:
            self._shift_canvas_overlays(float(dx), float(dy))
        if not step.changes_locs:
            self.update_scene(picks_only=True)
            return
        for channel in step.records:
            self.invalidate_locs_index(channel)
        self.image = None
        self.update_scene(resample_locs=True)

    def clear_undo_history(self) -> None:
        """Forget the steps to undo and redo, e.g., when channels are
        added or closed."""
        self.history.clear()
        self.window.update_undo_actions()

    def _canvas_offset(self) -> tuple[float, float]:
        """The canvas offset (nm) of the first channel, whose frame
        picks and measured points are in, see ``lib.fit_canvas``."""
        if not self.infos:
            return (0.0, 0.0)
        return tuple(
            float(lib.get_from_metadata(self.infos[0], key, 0))
            for key in lib.CANVAS_OFFSET_KEYS
        )

    def fit_canvas(self) -> list[int]:
        """Fit the canvas of all channels to their localizations (see
        ``lib.fit_canvas``). If the channels are translated (the
        canvas offset changed), picks, measured points and the viewport
        follow, so the display does not jump.

        Returns
        -------
        translated : list of ints
            Channels whose localizations were translated.
        """
        _, _, shifts = lib.fit_canvas(self.locs, self.infos)
        translated = [i for i, shift in enumerate(shifts) if any(shift)]
        if translated:
            # the displayed frame, which picks and points are in, is
            # that of the first channel
            dx, dy = shifts[0]
            if dx or dy:
                self._shift_canvas_overlays(dx, dy)
            for i in translated:
                self.invalidate_locs_index(i)
        return translated

    def _shift_canvas_overlays(self, dx: float, dy: float) -> None:
        """Move picks, measured points and the viewport by ``(dx, dy)``
        nm along with the localizations of a translated canvas."""
        self._translate_overlays(dx, dy)
        # no viewport yet while the first file is being added
        if getattr(self, "viewport", None):
            self.viewport = render.shift_viewport(self.viewport, dx, dy)

    def locs_moved(
        self, channels: int | list[int] | tuple[int, ...], sanitize=False
    ) -> None:
        """Update everything that depends on the coordinates after the
        x and/or y of ``channels`` changed, and redraw.

        The canvas (``Width`` and ``Height``) is fitted to the
        localizations, so that none is removed when saving (see
        ``fit_canvas``).

        Parameters
        ----------
        channels : int or list/tuple of ints
            Channel(s) whose coordinates changed.
        sanitize : bool, optional
            If True, the invalid localizations of ``channels`` (NaN,
            negative precision, etc., see ``lib.ensure_sanity``) are
            removed after fitting the canvas, and all their columns are
            replaced with copies, e.g., after an expression that may
            have changed any column in place. Default is False.
        """
        if isinstance(channels, (int, np.integer)):
            channels = [channels]
        self.fit_canvas()
        for channel in channels:
            if sanitize:
                n_locs = len(self.locs[channel])
                self.locs[channel] = lib.ensure_sanity(
                    self.locs[channel], self.infos[channel]
                )
                if (
                    len(self.locs[channel]) != n_locs
                    and len(self.locs) == 1
                    and "group" in self.locs[0].columns
                ):
                    self.group_color = render.get_group_color(self.locs[0])
            self.invalidate_locs_index(channel)
        self.image = None
        self.update_scene()

    def _translate_overlays(self, dx: float, dy: float) -> None:
        """Move picks and measured points by ``(dx, dy)`` nm along with
        the localizations."""
        self._set_picks(
            lib.translate_picks(self._picks, self._pick_shapes, dx, dy),
            self._pick_shapes,
            self._pick_sizes,
        )
        self._points = [(x + dx, y + dy) for x, y in self._points]
        self._point_sets = [
            [(x + dx, y + dy) for x, y in point_set]
            for point_set in self._point_sets
        ]

    def draw_move_shift(self, image: QtGui.QImage) -> QtGui.QImage:
        """Draw the shift of the channel(s) being dragged with the Move
        tool next to the cursor.

        Parameters
        ----------
        image : QImage
            Image containing rendered localizations.

        Returns
        -------
        image : QImage
            Image with the drawn label.
        """
        if not self._move_channels or self._move_cursor is None:
            return image
        dx, dy = self._move_shift
        text = f"Δx = {dx:.1f} nm\nΔy = {dy:.1f} nm"
        style = self.window.tools_settings_dialog.move_overlay_style()
        painter = style.painter(image)
        # the label grows with its font
        rect = painter.fontMetrics().boundingRect(
            QtCore.QRect(0, 0, 10000, 10000),
            QtCore.Qt.AlignmentFlag.AlignLeft,
            text,
        )
        rect.moveTo(self._move_cursor.x() + 16, self._move_cursor.y() + 16)
        painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignLeft, text)
        painter.end()
        return image

    def draw_link_crosshair(self, image: QtGui.QImage) -> QtGui.QImage:
        """Draw the cursor position of a linked window as a crosshair.

        Parameters
        ----------
        image : QImage
            Image containing rendered localizations.

        Returns
        -------
        image : QImage
            Image with the drawn crosshair.
        """
        if self._link_crosshair is None:
            return image
        x, y = render.map_to_view(
            *self._link_crosshair, image.size(), self.viewport
        )
        arm = 14  # length of each arm, in display pixels
        gap = 4  # free space around the center
        segments = [
            QtCore.QLineF(x - gap - arm, y, x - gap, y),
            QtCore.QLineF(x + gap, y, x + gap + arm, y),
            QtCore.QLineF(x, y - gap - arm, x, y - gap),
            QtCore.QLineF(x, y + gap, x, y + gap + arm),
        ]
        painter = QtGui.QPainter(image)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        # a dark outline keeps the light core visible on any content
        for color, width in (("black", 3), ("cyan", 1)):
            painter.setPen(QtGui.QPen(QtGui.QColor(color), width))
            painter.drawLines(segments)
        painter.end()
        return image

    def set_link_crosshair(self, position: tuple | None) -> None:
        """Show (or hide, if None) the cursor position of a linked
        window; redraws the overlays only.

        Parameters
        ----------
        position : tuple or None
            (x, y) in nm, or None to hide the crosshair.
        """
        if position == self._link_crosshair:
            return
        self._link_crosshair = position
        if len(self.locs) and hasattr(self, "qimage_no_picks"):
            self._draw_picks_and_show()

    def apply_link_viewport(
        self,
        center: tuple[float, float],
        scale: float,
        use_center: bool,
        use_scale: bool,
        interactive: bool = False,
        autoscale: bool = False,
    ) -> None:
        """Show a linked window's viewport center and/or scale, sized
        to this view (windows of different sizes show the same center
        at the same scale).

        Parameters
        ----------
        center : tuple
            Viewport center (y, x) of the linked window, in nm.
        scale : float
            Camera pixels per display pixel of the linked window.
        use_center, use_scale : bool
            Adopt the center / scale; otherwise keep this view's own.
        interactive : bool, optional
            Render an interactive preview, see ``update_scene``. Default
            is False.
        autoscale : bool, optional
            Adjust the contrast automatically. Default is False.
        """
        if self.viewport is not None:
            own_center = render.viewport_center(self.viewport)
            own_scale = render.viewport_height(self.viewport) / max(
                self.height(), 1
            )
        else:
            own_center, own_scale = center, scale
        y_c, x_c = center if use_center else own_center
        scale = scale if use_scale else own_scale
        half_h = max(self.height(), 1) * scale / 2
        half_w = max(self.width(), 1) * scale / 2
        viewport = [(y_c - half_h, x_c - half_w), (y_c + half_h, x_c + half_w)]
        self.update_scene(
            viewport=viewport, autoscale=autoscale, interactive=interactive
        )

    def mousePressEvent(self, event: QtCore.QEvent) -> None:
        """Start panning, drawing a zoom-in rectangle or drawing a pick
        shape."""
        if not len(self.locs):
            return

        button = event.button()
        modifiers = event.modifiers()
        left = button == QtCore.Qt.MouseButton.LeftButton
        # the pressed button is not held yet in a stale drag's state
        self._drop_stale_drags(event.buttons() & ~button)
        # the right (or any other) button cancels a zoom-in rectangle
        # being dragged
        if self.zoom_rectangle.press(button):
            event.accept()
            return
        # a triple click with the Zoom tool fits the image to the window
        # (like Ctrl + W); Pick and Measure keep their clicks
        if self._triple_click.is_third(event) and self._mode == "Zoom":
            self.zoom_rectangle.drop()  # the double click's press started one
            self.fit_in_view()
            event.accept()
            return
        # the middle button, Ctrl (Cmd on macOS) + left and Alt (Option)
        # + left pan in every tool, so the view can be moved without
        # leaving Pick or Measure (the same bindings as the 3D window)
        if self._is_pan_shortcut(button, left, modifiers):
            self._start_pan(event)
            return
        # Shift + left drags a zoom-in rectangle in every tool
        if self._is_zoom_rectangle_shortcut(left, modifiers):
            self._start_zoom_rectangle(event)
            return

        if self._mode == "Zoom":
            self._mouse_press_zoom(event, left)
        # start drawing rectangular or box pick
        elif self._mode == "Pick":
            self._mouse_press_pick(event)
        elif self._mode == "Move":
            self._mouse_press_move(event)

    def _start_zoom_rectangle(self, event: QtCore.QEvent) -> None:
        """Begin dragging the zoom-in rectangle (rubber band) from the
        cursor; the release zooms to it (see ``_mouse_release_zoom``)."""
        self.zoom_rectangle.start(event.pos())
        event.accept()

    def _mouse_release_zoom(self, event: QtCore.QEvent) -> None:
        """Zooms in (left click) if the zoom-in rectangle is visible
        (panning ends in ``mouseReleaseEvent``, for every tool)."""
        if (
            event.button() == QtCore.Qt.MouseButton.LeftButton
            and self.zoom_rectangle.active
        ):  # zoom in if the zoom-in rectangle is visible
            rect = self.zoom_rectangle.finish(event.pos())
            if rect is not None:
                x_min_rel = rect.left() / self.width()
                x_max_rel = rect.right() / self.width()
                y_min_rel = rect.top() / self.height()
                y_max_rel = rect.bottom() / self.height()
                viewport_height, viewport_width = render.viewport_size(
                    self.viewport
                )
                x_min = self.viewport[0][1] + x_min_rel * viewport_width
                x_max = self.viewport[0][1] + x_max_rel * viewport_width
                y_min = self.viewport[0][0] + y_min_rel * viewport_height
                y_max = self.viewport[0][0] + y_max_rel * viewport_height
                viewport = [(y_min, x_min), (y_max, x_max)]
                self.update_scene(viewport)
        else:
            event.ignore()

    def _mouse_release_pick_circle_square(self, event: QtCore.QEvent) -> None:
        """Add (left click) or remove (right click) a circle or
        square pick."""
        # add pick
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            x, y = self.map_to_movie(event.pos())
            self.add_pick((x, y))
            event.accept()
        # remove pick
        elif event.button() == QtCore.Qt.MouseButton.RightButton:
            x, y = self.map_to_movie(event.pos())
            self.remove_picks((x, y))
            event.accept()
        else:
            event.ignore()

    def _mouse_release_pick_rectangle(self, event: QtCore.QEvent) -> None:
        """Finish and add a rectangular pick (left click), or remove a
        pick (right click).

        Picks shorter than ``MIN_RECTANGLE_PICK_LENGTH`` display pixels
        are discarded, as they come from a stray click rather than a
        drag."""
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            # finish drawing rectangular pick and add it, unless it is
            # too short to be intended
            self._rectangle_pick_ongoing = False
            length = np.hypot(
                event.pos().x() - self.rectangle_pick_start_x,
                event.pos().y() - self.rectangle_pick_start_y,
            )
            if length < MIN_RECTANGLE_PICK_LENGTH:
                self.update_scene(picks_only=True)  # clear the overlay
            else:
                rectangle_pick_end = self.map_to_movie(event.pos())
                self.add_pick((self.rectangle_pick_start, rectangle_pick_end))
            event.accept()
        elif event.button() == QtCore.Qt.MouseButton.RightButton:
            # remove pick
            x, y = self.map_to_movie(event.pos())
            self.remove_picks((x, y))
            event.accept()
        else:
            event.ignore()

    def _mouse_release_pick_polygon(self, event: QtCore.QEvent) -> None:
        """Add (left click) or remove the last vertex of (right
        click) the in-progress polygon pick."""
        # add a point to the polygon
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            point_movie = self.map_to_movie(event.pos())
            self.add_polygon_point(point_movie, event.pos())
        # remove the last point from the polygon
        elif event.button() == QtCore.Qt.MouseButton.RightButton:
            self.remove_polygon_point()

    def _mouse_release_pick_box(self, event: QtCore.QEvent) -> None:
        """Finish and add a box pick (left click), or remove a pick
        (right click)."""
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            # finish dragging the box and add it
            self._box_pick_ongoing = False
            self.add_box_pick(event.pos())
            event.accept()
        elif event.button() == QtCore.Qt.MouseButton.RightButton:
            # remove pick
            x, y = self.map_to_movie(event.pos())
            self.remove_picks((x, y))
            event.accept()
        else:
            event.ignore()

    def _mouse_release_pick_brush(self, event: QtCore.QEvent) -> None:
        """Finish and merge the in-progress brush stroke (left
        click), or remove the pick under the cursor (right click)."""
        # finish painting the stroke and merge it into the picks
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.add_brush_stroke(event.pos())
            event.accept()
        # remove pick
        elif event.button() == QtCore.Qt.MouseButton.RightButton:
            x, y = self.map_to_movie(event.pos())
            self.remove_picks((x, y))
            event.accept()
        else:
            event.ignore()

    def _mouse_release_pick(self, event: QtCore.QEvent) -> None:
        """Adds and removes picks on left and right click, respectively."""
        if self._pick_shape in ["Circle", "Square"]:
            self._mouse_release_pick_circle_square(event)
        elif self._pick_shape == "Rectangle":
            self._mouse_release_pick_rectangle(event)
        elif self._pick_shape == "Polygon":
            self._mouse_release_pick_polygon(event)
        elif self._pick_shape == "Box":
            self._mouse_release_pick_box(event)
        elif self._pick_shape == "Brush":
            self._mouse_release_pick_brush(event)

    def _mouse_release_measure(self, event: QtCore.QEvent) -> None:
        """Add a measure point on left click. The first right click
        freezes the current set so a new one can be started; a further
        right click then deletes the last finalized set."""
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            # start a new set if the previous one was frozen
            if not self._measure_following:
                self._measure_following = True
                self.update_cursor()
            # add measure point
            x, y = self.map_to_movie(event.pos())
            self.add_point((x, y))
            event.accept()
        elif event.button() == QtCore.Qt.MouseButton.RightButton:
            if self._measure_following:
                # freeze the current selection (stop following)
                self.finalize_measure_set()
            else:
                # delete the last finalized set of measurements
                self.remove_last_measure_set()
            event.accept()
        else:
            event.ignore()

    def mouseReleaseEvent(self, event: QtCore.QEvent) -> None:
        """Zoom in, stop panning, add and remove picks, add and remove
        measure points."""
        if not len(self.locs):
            return

        # releasing the button that started a pan ends it, whatever the
        # tool; the release is consumed so it adds no pick or point
        if self._pan and event.button() == self._pan_button:
            self._stop_pan()
            event.accept()
            return

        # the releases ending a canceled zoom-in rectangle add no pick
        # or measure point
        if self.zoom_rectangle.swallows_release(event.button()):
            event.accept()
            return

        # releasing a dragged zoom-in rectangle zooms in whatever the
        # tool (Shift + left starts one in every tool); the release is
        # consumed so it adds no pick or measure point
        if self.zoom_rectangle.active:
            self._mouse_release_zoom(event)
            event.accept()
            return

        if self._mode == "Zoom":
            self._mouse_release_zoom(event)
        elif self._mode == "Pick":
            self._mouse_release_pick(event)
        elif self._mode == "Measure":
            self._mouse_release_measure(event)
        elif self._mode == "Move":
            self._mouse_release_move(event)

    def mouseDoubleClickEvent(self, event: QtCore.QEvent) -> None:
        """Treat the double click as a press, which is what QWidget does
        by default, then remember it: a third click completes a triple
        click (see ``mousePressEvent``)."""
        self.mousePressEvent(event)
        self._triple_click.double_clicked(event)

    def movie_size(self) -> tuple[float, float]:
        """Return tuple with the height and width (nm) of the field of
        view covering all loaded channels."""
        movie_height = self.max_movie_height()
        movie_width = self.max_movie_width()
        return (movie_height, movie_width)

    def nearest_neighbor(self) -> tuple[int, int]:
        """Gets channels for nearest neighbor analysis."""
        # get the two channels
        channel1 = self.get_channel("NND from channel:")
        if channel1 is None:
            return
        channel2 = self.get_channel("NND to channel:")
        if channel2 is None:
            return
        # ask how many nearest neighbors
        nn_count, ok = QtWidgets.QInputDialog.getInt(
            self, "Input Dialog", "Number of nearest neighbors: ", 0, 1, 100
        )
        if not ok:
            return
        # get saved file name
        path, ext = lib.get_save_filename_ext_dialog(
            self,
            "Save nearest neighbor distances",
            os.path.splitext(self.locs_paths[channel1])[0] + "_nn.hdf5",
            filter="*.hdf5",
            check_ext=".yaml",
        )
        if not path:
            return
        lib.run_with_status(
            lambda: self._nearest_neighbor(path, channel1, channel2, nn_count),
            "Calculating nearest neighbor distances...",
            self,
        )

    def _nearest_neighbor(
        self, path: str, channel1: int, channel2: int, nn_count: int
    ) -> None:
        """Calculate and save distances of the nearest neighbors between
        localizations in channels 1 and 2. Save as localizations .hdf5
        file of channel 1. Runs on a worker thread, so it only reads the
        view's state."""
        # extract x, y and z (nm) from both channels; z only if both
        # channels have it
        columns = ["x", "y"]
        if all(
            "z" in self.locs[channel].columns
            for channel in (channel1, channel2)
        ):
            columns.append("z")
        X1 = self.locs[channel1][columns].to_numpy()
        X2 = self.locs[channel2][columns].to_numpy()

        # get nnd and append to locs to save
        nn = postprocess.nn_analysis(X1, X2, nn_count)
        new_locs = self.locs[channel1].copy()
        for i in range(nn_count):
            new_locs[f"nnd_{i + 1}"] = nn[:, i]

        # save new locs
        new_info = {
            **lib.step_info("Render : Nearest neighbor analysis"),
            "Nearest neighbors": nn_count,
            "Channel 1": self.locs_paths[channel1],
            "Channel 2": self.locs_paths[channel2],
        }
        io.save_locs(path, new_locs, self.infos[channel1] + [new_info])

    def cbc(self) -> None:
        """Ask for the channels and parameters of coordinate-based
        colocalization (CBC), compute it on a worker thread and save
        the scored channels with the new CBC column(s), see
        ``postprocess.cbc`` and ``postprocess.cbc_all_pairs``."""
        n_channels = len(self.locs_paths)
        if n_channels < 2:
            QtWidgets.QMessageBox.information(
                self,
                "CBC",
                "Coordinate-based colocalization requires at least two "
                "channels.",
            )
            return
        params, ok = CBCDialog.getParams(self.window)
        if not ok:
            return
        pair = params["pair"]
        names = params["names"]
        used = list(range(n_channels)) if pair is None else list(pair)

        # unlinked localizations count each binding event several times
        unlinked = [i for i in used if "len" not in self.locs[i].columns]
        if unlinked:
            reply = QtWidgets.QMessageBox.warning(
                self,
                "CBC",
                "These channels are not linked (no 'len' column), so each "
                "binding event is counted several times in the CBC:\n\n"
                + "\n".join(
                    self.window.dataset_dialog.checks[i].text()
                    for i in unlinked
                )
                + "\n\nConsider linking them first (Postprocess > Link "
                "localizations).\n\nContinue anyway?",
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No,
            )
            if reply != QtWidgets.QMessageBox.StandardButton.Yes:
                return

        out_paths = self._cbc_out_paths(pair)
        if out_paths is None:
            return

        # snapshot the inputs for the worker thread
        locs = [self.locs[i] for i in used]
        infos = [self.infos[i] for i in used]
        kwargs = dict(
            r_max=params["r_max"],
            steps=params["steps"],
            use_z=params["use_z"],
            undefined=params["undefined"],
            remove_undefined=params["remove_undefined"],
        )

        def compute(progress: lib.TaskProgress) -> None:
            with warnings.catch_warnings():  # the user was asked
                warnings.filterwarnings("ignore", message=".*not linked")
                if pair is None:
                    all_locs, all_infos = postprocess.cbc_all_pairs(
                        locs,
                        infos,
                        names=names,
                        progress=progress,
                        **kwargs,
                    )
                else:
                    new_locs, new_info = postprocess.cbc(
                        locs[0],
                        infos[0],
                        partner_locs=locs[1],
                        partner_names=names[pair[1]],
                        progress=progress,
                        **kwargs,
                    )
                    all_locs, all_infos = [new_locs], [new_info]
            progress.check_canceled()
            for i, (new_locs, new_info) in enumerate(zip(all_locs, all_infos)):
                if i >= len(out_paths):
                    break  # single pair: only the scored channel
                io.save_locs(out_paths[i], new_locs, new_info)

        lib.run_task(
            compute,
            "Calculating CBC...",
            self.window,
            title="CBC",
        )

    def _cbc_out_paths(self, pair: tuple[int, int] | None) -> list | None:
        """Ask where ``cbc`` saves the scored channels: a file for the
        first channel of ``pair``, or a folder for all channels (None),
        confirming that existing files are overwritten. Returns None if
        canceled."""
        if pair is not None:
            path, ext = lib.get_save_filename_ext_dialog(
                self,
                "Save localizations with CBC",
                os.path.splitext(self.locs_paths[pair[0]])[0] + "_cbc.hdf5",
                filter="*.hdf5",
                check_ext=".yaml",
            )
            if not path:
                return None
            return [path]
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Folder to save the localizations with CBC",
            os.path.dirname(self.locs_paths[0]),
        )
        if not folder:
            return None
        out_paths = [
            os.path.join(
                folder,
                os.path.splitext(os.path.basename(path))[0] + "_cbc.hdf5",
            )
            for path in self.locs_paths
        ]
        existing = [p for p in out_paths if os.path.exists(p)]
        if existing:
            reply = QtWidgets.QMessageBox.question(
                self,
                "CBC",
                "These files exist already and will be overwritten:\n"
                + "\n".join(os.path.basename(p) for p in existing),
            )
            if reply != QtWidgets.QMessageBox.StandardButton.Yes:
                return None
        return out_paths

    def spatial_statistic(self, statistic: str) -> None:
        """Ask for the channel, regions and parameters of a spatial
        statistic (a key of ``SPATIAL_STATISTICS``, e.g., Ripley's H
        function or the radial distribution function), compute it on a
        worker thread and plot it, see ``postprocess.ripley_h``,
        ``postprocess.rdf``, ``postprocess.nnd_distributions`` and
        ``postprocess.knn_density``."""
        if not self.locs_paths:
            return
        params, ok = SpatialStatisticDialog.getParams(self.window, statistic)
        if not ok:
            return
        spec = SPATIAL_STATISTICS[statistic]
        name = spec["title"]
        used = _statistic_channels(spec, params)
        channel = used[0]
        titles = [self.window.dataset_dialog.checks[i].text() for i in used]
        title = _join_names(titles)
        if not self._confirm_molecules(name, used, titles):
            return

        # snapshot the inputs for the worker thread
        info = self.infos[channel]
        picks, pick_shape, pick_size = self._statistic_regions(
            params["region"]
        )
        locs, kwargs = self._spatial_statistic_inputs(
            spec, params, used, titles
        )

        def compute(progress: lib.TaskProgress) -> tuple[dict, list[str]]:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = spec["compute"](
                    locs,
                    info,
                    picks=picks,
                    pick_shape=pick_shape,
                    pick_size=pick_size,
                    progress=progress,
                    **kwargs,
                )
            # the user was asked about the molecules already
            messages = [
                str(w.message)
                for w in caught
                if "not molecules" not in str(w.message)
            ]
            return result, messages

        def show(output: tuple[dict, list[str]]) -> None:
            result, messages = output
            # keep a reference to the window to prevent garbage collection
            window = SpatialStatisticPlotWindow(
                result, self.locs_paths[channel], title, statistic
            )
            self.spatial_statistic_windows[statistic] = window
            window.show()
            if messages:  # e.g., a max. radius too large for the z range
                QtWidgets.QMessageBox.warning(
                    window,
                    name,
                    "\n\n".join(messages),
                )

        def failed(error: Exception) -> None:
            if isinstance(error, ValueError):  # e.g., empty picks
                QtWidgets.QMessageBox.warning(self, name, str(error))
            else:  # unexpected, report as usual
                sys.excepthook(type(error), error, error.__traceback__)

        lib.run_task(
            compute,
            f"Calculating {name}...",
            self.window,
            show,
            on_failed=failed,
            title=name,
        )

    def _confirm_molecules(
        self, name: str, used: list[int], titles: list[str]
    ) -> bool:
        """Whether to compute the spatial statistic ``name`` of the
        channels ``used`` (named ``titles``): asks the user if some do
        not contain molecules, since each molecule of localizations
        counts as many times as it was localized, which looks like
        clustering."""
        not_molecules = [
            t
            for i, t in zip(used, titles)
            if not postprocess._are_molecules(self.locs[i])
        ]
        if not not_molecules:
            return True
        reply = QtWidgets.QMessageBox.warning(
            self,
            name,
            f"{' and '.join(not_molecules)} "
            f"{'do' if len(not_molecules) > 1 else 'does'} not contain "
            "molecules (no 'n_events' or 'std_frame' column), so each "
            "molecule is counted as many times as it was localized, "
            "which appears as clustering at short distances.\n\n"
            "Consider finding the molecules first, e.g., with "
            "Postprocess > Molecular mapping (G5M) or by clustering "
            "with 'Save cluster centers'.\n\nContinue anyway?",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        return reply == QtWidgets.QMessageBox.StandardButton.Yes

    def _statistic_regions(self, region: str) -> tuple:
        """The picks, their shape and size in which a spatial statistic
        is computed: those of the picks, the current view as a box or
        None for the whole field of view (``region`` of
        ``SpatialStatisticDialog.REGIONS``)."""
        if region == "picks":
            pick_args = self._pick_args()
            return (
                pick_args["picks"],
                pick_args["pick_shape"],
                pick_args["pick_size"],
            )
        if region == "view":
            (y_min, x_min), (y_max, x_max) = self.viewport
            return [((x_min, y_min), (x_max, y_max))], "Box", None
        return None, None, None

    def _spatial_statistic_inputs(
        self, spec: dict, params: dict, used: list[int], titles: list[str]
    ) -> tuple:
        """The localizations (of the first channel ``used``, or of all of
        them for a multichannel statistic) and the keyword arguments of
        the function of a spatial statistic (``spec``, see
        ``SPATIAL_STATISTICS``) from the dialog's ``params``."""
        locs = self.locs[used[0]]
        partner = params["partner"]
        kwargs = dict(
            n_simulations=params["n_simulations"],
            use_z=params["use_z"],
            z_range=params["z_range"],
        )
        if spec["neighbors"]:
            kwargs.update(
                k_max=params["k_max"],
                k_min=params["k_min"],
                r_min=params["r_min"],
                edge_correction=params["edge_correction"],
            )
        else:
            kwargs.update(
                r_max=params["r_max"],
                steps=params["steps"],
                simulated_z=params["simulated_z"],
                cross_null=params["cross_null"],
            )
        if spec["multichannel"]:
            locs = [self.locs[i] for i in used]
            kwargs["names"] = titles
        elif spec["partner"]:
            kwargs["edge_correction"] = params["edge_correction"]
            kwargs["partner_locs"] = (
                None if partner is None else self.locs[partner]
            )
        return locs, kwargs

    def _camera_origin(self, channel: int) -> tuple[float, float]:
        """Where the camera frame of ``channel`` starts in the displayed
        coordinates (nm): the canvas offset (see ``lib.fit_canvas``)
        plus the shifts done with the Move tool."""
        info = self.infos[channel]
        return tuple(
            float(lib.get_from_metadata(info, offset_key, 0))
            + float(lib.get_from_metadata(info, shift_key, 0.0))
            for offset_key, shift_key in zip(
                lib.CANVAS_OFFSET_KEYS, MANUAL_SHIFT_KEYS
            )
        )

    def stitch(self) -> None:
        """Ask for the tiles and parameters, stitch the channels on a
        worker thread and replace them with one stitched channel per
        target, see ``picasso.stitch``."""
        if len(self.locs_paths) < 2:
            QtWidgets.QMessageBox.information(
                self,
                "Stitch tiles",
                "Stitching requires at least two channels (tiles).",
            )
            return
        params, ok = StitchDialog.getParams(self.window)
        if not ok:
            return
        tiles = params["tiles"]
        tile_numbers = params["tile_numbers"]

        # snapshot the inputs for the worker thread: the localizations
        # in their camera frame, i.e., without the canvas offset and the
        # shifts of the Move tool
        origins = [self._camera_origin(i) for i in range(len(self.locs))]
        locs = []
        for locs_, (x0, y0) in zip(self.locs, origins):
            camera = locs_.copy()
            camera["x"] = camera["x"] - np.float32(x0)
            camera["y"] = camera["y"] - np.float32(y0)
            locs.append(camera)
        infos = list(self.infos)
        paths = list(self.locs_paths)
        positions = None
        # as shown (and possibly entered) in the dialog
        stage_um = params["stage_um"] if params["stage"] else None
        if not params["stage"]:
            positions = np.array(
                [
                    origins[np.flatnonzero(tiles == t)[0]]
                    for t in range(tiles.max() + 1)
                ]
            )
        kwargs = {
            key: params[key]
            for key in (
                "targets",
                "use_for_alignment",
                "orientation",
                "search_radius_um",
                "align_z",
                "cut_seams",
                "offset_frames",
            )
        }

        def compute(progress: lib.TaskProgress) -> tuple:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = stitch.stitch(
                    locs,
                    infos,
                    tiles=tiles,
                    positions=positions,
                    stage_um=stage_um,
                    paths=paths,
                    progress=progress,
                    **kwargs,
                )
            return result, [str(warning.message) for warning in caught]

        def apply(output: tuple) -> None:
            (new_locs, new_infos, report), messages = output
            n_old = len(self.locs)
            for label, locs_, info in zip(
                report["targets"], new_locs, new_infos
            ):
                first = next(
                    i
                    for i, target in enumerate(params["targets"])
                    if target == label
                )
                path = os.path.splitext(paths[first])[0] + "_stitched.hdf5"
                # not in the (moved) frame of the tiles, which go below
                self.add(path, locs_, info, render_=False, fit_canvas_=False)
            # the tiles go once the stitched channels are in, so the
            # window is never empty
            for i in reversed(range(n_old)):
                self.window.dataset_dialog._close_one_channel(i, False)
            self._reconcile_pixelsizes()
            self.fit_in_view(autoscale=True)
            self._show_stitch_report(report, tile_numbers, messages)

        lib.run_task(
            compute,
            "Stitching tiles...",
            self.window,
            apply,
            title="Stitch tiles",
        )

    def _show_stitch_report(
        self, report: dict, tile_numbers: list[int], messages: list[str]
    ) -> None:
        """Summarize the result of ``stitch`` in a message box.

        Parameters
        ----------
        report : dict
            Report returned by ``stitch.stitch``.
        tile_numbers : list of ints
            Tile number shown in the dialog for each tile index.
        messages : list of str
            Warnings raised while stitching.
        """
        status = {
            "empty": "no localizations in the overlap",
            "weak": "overlaps did not match",
            "inconsistent": "dropped, disagrees with the other overlaps",
        }
        lines = [
            f"Stitched {len(tile_numbers)} tiles into "
            f"{len(report['targets'])} channel(s)."
        ]
        if report["orientation"] is not None:
            lines.append(
                "Stage orientation: "
                + stitch.describe_orientation(report["orientation"])
            )
        lines += ["", "Overlaps:"]
        for pair in report["pairs"]:
            a, b = (tile_numbers[t] for t in pair["tiles"])
            if pair["used"]:
                text = (
                    f"{100 * pair['fraction']:.0f}% matched, residual "
                    f"{pair['residual']:.1f} nm"
                )
            else:
                text = status[pair["status"]]
            lines.append(f"  Tiles {a} and {b}: {text}")
        lines += [""] + messages
        lines.append(
            "Save the stitched channels with File > Save localizations."
        )
        QtWidgets.QMessageBox.information(
            self, "Stitch tiles", "\n".join(lines)
        )

    def display_pixels_per_viewport_pixels(self) -> float:
        """Return the number of screen pixels per nm of the viewport,
        i.e., the inverse of the screen pixel size."""
        v_height, v_width = render.viewport_size(self.viewport)
        os_horizontal = self.width() / v_width
        os_vertical = self.height() / v_height
        # The values are almost the same and we choose max
        return max(os_horizontal, os_vertical)

    def pan_relative(self, dy: float, dx: float) -> None:
        """Move viewport by a given relative distance.

        Parameters
        ----------
        dy, dx : float
            Relative displacement of the viewport in y/x axis.
        """
        viewport_height, viewport_width = render.viewport_size(self.viewport)
        x_move = dx * viewport_width
        y_move = dy * viewport_height
        viewport = render.shift_viewport(self.viewport, -x_move, -y_move)
        # a gesture that may repeat rapidly: preview now, refine on idle
        self.update_scene(viewport, interactive=True)

    @check_pick
    def show_trace(self) -> None:
        """Plot x and y coordinates of picked localizations in time.
        Additionally, show the time trace without spatial
        coordinates."""
        self.current_trace_x = 0  # used for exporting
        self.current_trace_y = 0

        channel = self.get_channel("Show trace")
        if channel is not None:
            locs = self.picked_locs(channel)
            locs = pd.concat(locs, ignore_index=True)

            self.canvas = lib.GenericPlotWindow("Trace", "render")
            self.canvas.resize(1000, 750)
            canvas = self.canvas
            info = self.infos[channel]

            def draw() -> tuple:
                with canvas.plot_context():
                    _, trace = lib.plot_trace(
                        locs=locs,
                        info=info,
                        fig=canvas.figure,
                        return_trace=True,
                    )
                return trace

            xvec, yvec, yvec_ph = draw()
            self.canvas.redraw = draw
            self.current_trace_x = xvec
            self.current_trace_y = yvec
            self.current_trace_y_ph = yvec_ph
            self.channel = channel

            self.export_trace_button = QtWidgets.QPushButton("Export (*.csv)")
            self.canvas.toolbar.addWidget(self.export_trace_button)
            self.export_trace_button.clicked.connect(self.export_trace)

            self.canvas.canvas.draw()
            self.canvas.show()

    def export_trace(self) -> None:
        """Save time trace as a .csv."""
        trace = np.array(
            [
                self.current_trace_x,
                self.current_trace_y,
                self.current_trace_y_ph,
            ]
        ).T
        base, ext = os.path.splitext(self.locs_paths[self.channel])
        out_path = base + ".trace.csv"

        # get the name for saving
        path, ext = lib.get_save_filename_ext_dialog(
            self, "Save trace as csv", out_path, filter="*.csv"
        )
        if path:
            np.savetxt(path, trace, fmt="%i", delimiter=",")

    def pick_message_box(self, params: dict) -> QtWidgets.QMessageBox:
        """Get a message box for selecting picks.

        The box displays number of picks selected, removed, the ratio
        and time elapsed. Contains 4 buttons for manipulating picks.

        Parameters
        ----------
        params : dict
            Stores info about picks selected.

        Returns
        -------
        msgBox : QMessageBox
            The message box for selecting picks.
        """
        msgBox = QtWidgets.QMessageBox(self)
        msgBox.setWindowTitle("Select picks")
        msgBox.setWindowIcon(self.window.icon)

        if params["i"] == 0:
            keep_ratio = 0
        else:
            keep_ratio = params["n_kept"] / (params["i"])

        dt = time.time() - params["t0"]

        msgBox.setText(
            (
                "Keep pick No: {} of {} ?\n"
                "Picks removed: {} Picks kept: {} Keep Ratio: {:.2f} % \n"
                "Time elapsed: {:.2f} Minutes, "
                " Picks per Minute: {:.2f}"
            ).format(
                params["i"] + 1,
                params["n_total"],
                params["n_removed"],
                params["n_kept"],
                keep_ratio * 100,
                dt / 60,
                params["i"] / dt * 60,
            )
        )

        msgBox.addButton(
            QtWidgets.QPushButton("Accept"),
            QtWidgets.QMessageBox.ButtonRole.YesRole,
        )  # keep the pick
        msgBox.addButton(
            QtWidgets.QPushButton("Reject"),
            QtWidgets.QMessageBox.ButtonRole.NoRole,
        )  # remove the pick
        msgBox.addButton(
            QtWidgets.QPushButton("Back"),
            QtWidgets.QMessageBox.ButtonRole.ResetRole,
        )  # go one pick back
        msgBox.addButton(
            QtWidgets.QPushButton("Cancel"),
            QtWidgets.QMessageBox.ButtonRole.RejectRole,
        )  # leave selecting picks

        qr = self.frameGeometry()
        screen = QtGui.QGuiApplication.primaryScreen()
        cp = screen.availableGeometry().center()
        qr.moveCenter(cp)
        msgBox.move(qr.topLeft())

        return msgBox

    @check_pick
    def select_traces(self) -> None:
        """Let the user select picks based on their time traces. Open
        ``self.pick_message_box`` to display information."""
        channel = self.get_channel("Select traces")
        removelist = []  # picks to be removed

        if channel is not None and len(self._picks):
            params = {}  # stores info about selecting picks
            params["t0"] = time.time()
            all_picked_locs = self.picked_locs(channel)
            i = 0  # index of the currently shown pick
            while i < len(self._picks):
                locs_ = all_picked_locs[i]
                fig, (xvec, yvec, yvec_ph) = lib.plot_trace(
                    locs=locs_,
                    info=self.infos[channel],
                    return_trace=True,
                )
                # modify the plot slighly
                fig.canvas.manager.set_window_title("Trace")
                fig.axes[0].set_title(
                    "Scatterplot of Pick "
                    + str(i + 1)
                    + "  of: "
                    + str(len(self._picks))
                    + "."
                )
                if locs_.size:
                    for ax, col in zip(fig.axes[:2], ("x", "y")):
                        lo, hi = locs_[col].min(), locs_[col].max()
                        if lo != hi:
                            ax.set_ylim(lo, hi)
                plt.setp(fig.axes[0].get_xticklabels(), visible=False)
                plt.setp(fig.axes[1].get_xticklabels(), visible=False)

                fig.canvas.draw()
                width, height = fig.canvas.get_width_height()

                # View will display traces instead of rendered locs
                im = QtGui.QImage(
                    fig.canvas.buffer_rgba(),
                    width,
                    height,
                    QtGui.QImage.Format.Format_ARGB32,
                )

                self.setPixmap((QtGui.QPixmap(im)))
                self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

                # update info
                params["n_removed"] = len(removelist)
                params["n_kept"] = i - params["n_removed"]
                params["n_total"] = len(self._picks)
                params["i"] = i

                # message box with buttons
                msgBox = self.pick_message_box(params)
                msgBox.exec()
                reply = msgBox.clickedButton().text()
                removelist, i = self._handle_pick_selection_reply(
                    reply, i, removelist, i
                )
                plt.close(fig)
                if i is None:  # cancel
                    break
                i += 1

        # remove picks
        with self.undo_step("Select picks", picks=True):
            self._remove_picks_at(removelist)

        self.n_picks = len(self._picks)

        self.update_pick_info_short()
        self.update_scene()

    def _handle_pick_selection_reply(self, reply, pick, removelist, i):
        """Handle the reply from the pick selection message box; ``pick``
        identifies the shown pick in ``removelist``, e.g., its index."""
        if reply == "Accept":
            if pick in removelist:
                removelist.remove(pick)
        elif reply == "Reject":
            # a pick rejected again after going back is removed once
            if pick not in removelist:
                removelist.append(pick)
        elif reply == "Back":
            if i >= 2:
                i -= 2
            else:
                i = -1
        else:  # cancel
            i = None
        return removelist, i

    @property
    def _pick_size(self) -> float | None:
        """Return the size of new picks of the pick tool's shape in nm,
        see ``_tool_pick_size``. Every pick keeps its own size, see
        ``_pick_sizes``."""
        return self._tool_pick_size(self._pick_shape)

    def _tool_pick_size(self, shape: str) -> float | None:
        """Return the size of new picks of ``shape`` in nm, as set in
        ``ToolsSettingsDialog``. For circle this is the diameter. For
        square this is the side length. For rectangle this is the width
        (perpendicular to the drawing direction). For polygon, box and
        brush this is None: they carry their own extent. For the width
        of the next brush stroke, see ``_brush_width``."""
        spin_box = self._size_spin_box(shape)
        return None if spin_box is None else spin_box.value()

    def _size_spin_box(self, shape: str) -> QtWidgets.QDoubleSpinBox | None:
        """The spin box in ``ToolsSettingsDialog`` with the size of new
        picks of ``shape``, None for shapes without a size."""
        tools_dialog = self.window.tools_settings_dialog
        return {
            "Circle": tools_dialog.pick_diameter,
            "Rectangle": tools_dialog.pick_width,
            "Square": tools_dialog.pick_side_length,
        }.get(shape)

    @property
    def _brush_width(self) -> float:
        """Return the width of the next brush stroke in nm.

        Only new strokes use it: every stroke already painted keeps the
        width it was drawn with, so this is not the size of any existing
        pick (see ``_pick_size``, which is None for brush picks)."""
        return self.window.tools_settings_dialog.brush_width.value()

    def _draw_pick_scatter(
        self,
        ax,
        all_picked_locs: list,
        i: int,
        colors: list,
        channel: int,
        is_multi: bool,
    ) -> None:
        """Plot scatter of localizations for a single pick onto ax."""
        if is_multi:
            for ll in range(len(self.locs_paths)):
                locs = all_picked_locs[ll][i]
                ax.scatter(locs["x"], locs["y"], color=colors[ll], s=2)
        else:
            locs = all_picked_locs[i]
            ax.scatter(locs["x"], locs["y"], color=colors[channel], s=2)

    @check_pick
    def show_pick(self) -> None:
        """Let the user select picks based on their 2D scatter. Open
        ``self.pick_message_box`` to display information."""
        channel = self.get_channel3d("Select Channel")
        removelist = []  # picks to be removed
        if channel is not None:
            n_channels = len(self.locs_paths)
            colors = lib.get_colors(n_channels)
            is_multi = channel is len(self.locs_paths)
            if is_multi:
                all_picked_locs = [
                    self.picked_locs(k) for k in range(len(self.locs_paths))
                ]
            else:
                all_picked_locs = self.picked_locs(channel)
            if self._picks:
                params = {"t0": time.time()}
                i = 0
                while i < len(self._picks):
                    fig = plt.figure(figsize=(5, 5), constrained_layout=True)
                    fig.canvas.manager.set_window_title("Scatterplot of Pick")
                    ax = fig.add_subplot(111)
                    ax.set_title(
                        "Scatterplot of Pick "
                        + str(i + 1)
                        + "  of: "
                        + str(len(self._picks))
                        + "."
                    )
                    self._draw_pick_scatter(
                        ax, all_picked_locs, i, colors, channel, is_multi
                    )
                    x_min, x_max, y_min, y_max = lib.pick_bounds(
                        self._picks[i],
                        self._pick_shapes[i],
                        self._pick_sizes[i],
                    )
                    ax.set_xlabel("X [nm]")
                    ax.set_ylabel("Y [nm]")
                    ax.set_xlim([x_min, x_max])
                    ax.set_ylim([y_min, y_max])
                    plt.axis("equal")
                    fig.canvas.draw()
                    width, height = fig.canvas.get_width_height()
                    im = QtGui.QImage(
                        fig.canvas.buffer_rgba(),
                        width,
                        height,
                        QtGui.QImage.Format.Format_ARGB32,
                    )
                    self.setPixmap((QtGui.QPixmap(im)))
                    self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                    params["n_removed"] = len(removelist)
                    params["n_kept"] = i - params["n_removed"]
                    params["n_total"] = len(self._picks)
                    params["i"] = i
                    msgBox = self.pick_message_box(params)
                    msgBox.exec()
                    reply = msgBox.clickedButton().text()
                    removelist, i = self._handle_pick_selection_reply(
                        reply, i, removelist, i
                    )
                    plt.close(fig)
                    if i is None:  # cancel
                        break
                    i += 1
        with self.undo_step("Select picks", picks=True):
            self._remove_picks_at(removelist)
        self.n_picks = len(self._picks)
        self.update_pick_info_short()
        self.update_scene()

    def _iterate_plot_dialog_picks(
        self,
        all_picked_locs: list,
        is_multi: bool,
        colors: list,
        DialogClass,
    ) -> list:
        """Iterate over picks, show DialogClass for each, return the
        indices of the picks to remove."""
        removelist = []
        flag = 0 if is_multi else 1
        color_arg = colors if is_multi else 1
        for i in range(len(self._picks)):
            reply = DialogClass.getParams(
                all_picked_locs, i, len(self._picks), flag, color_arg
            )
            if reply == 1:
                pass  # accepted
            elif reply == 2:
                break
            else:
                removelist.append(i)
        return removelist

    @check_pick
    def show_pick_3d(self) -> None:
        """Let the user select picks based on their 3D scatter. Use
        ``PlotDialog`` for displaying the scatter."""
        channel = self.get_channel3d("Show Pick 3D")
        removelist = []
        if channel is not None:
            n_channels = len(self.locs_paths)
            colors = lib.get_colors(n_channels)
            is_multi = channel is len(self.locs_paths)
            if is_multi:
                all_picked_locs = [
                    self.picked_locs(k) for k in range(len(self.locs_paths))
                ]
            else:
                all_picked_locs = self.picked_locs(channel)
            if self._picks:
                removelist = self._iterate_plot_dialog_picks(
                    all_picked_locs, is_multi, colors, PlotDialog
                )
        with self.undo_step("Select picks", picks=True):
            self._remove_picks_at(removelist)
        self.n_picks = len(self._picks)
        self.update_pick_info_short()
        self.update_scene()

    @check_pick
    def show_pick_3d_iso(self):
        """
        Lets user select picks based on their 3D scatter and
        projections.
        Uses PlotDialogIso for displaying picks.
        """
        channel = self.get_channel3d("Show Pick 3D")
        removelist = []
        if channel is not None:
            n_channels = len(self.locs_paths)
            colors = lib.get_colors(n_channels)
            is_multi = channel is len(self.locs_paths)
            if is_multi:
                all_picked_locs = [
                    self.picked_locs(k) for k in range(len(self.locs_paths))
                ]
            else:
                all_picked_locs = self.picked_locs(channel)
            if self._picks:
                removelist = self._iterate_plot_dialog_picks(
                    all_picked_locs, is_multi, colors, PlotDialogIso
                )
        with self.undo_step("Select picks", picks=True):
            self._remove_picks_at(removelist)
        self.n_picks = len(self._picks)
        self.update_pick_info_short()
        self.update_scene()

    def _analyze_cluster_single(self, all_picked_locs: list) -> tuple:
        """Iterate over picks for single-channel k-means clustering.
        Return (removelist, saved_locs, clustered_locs)."""
        removelist = []
        saved_locs = []
        clustered_locs = []
        n_clusters, ok = QtWidgets.QInputDialog.getInt(
            self,
            "Input Dialog",
            "Enter initial number of clusters:",
            10,
            1,
        )
        if not ok:
            return removelist, saved_locs, clustered_locs
        for i in range(len(self._picks)):
            reply = 3
            while reply == 3:
                if "z" in all_picked_locs[0].columns:
                    reply, nc, l_locs, c_locs = ClsDlg3D.getParams(
                        all_picked_locs,
                        i,
                        len(self._picks),
                        n_clusters,
                    )
                else:
                    reply, nc, l_locs, c_locs = ClsDlg2D.getParams(
                        all_picked_locs,
                        i,
                        len(self._picks),
                        n_clusters,
                    )
                n_clusters = nc
            if reply == 1:
                saved_locs.append(l_locs)
                clustered_locs.extend(c_locs)
            elif reply == 2:
                break
            else:
                removelist.append(i)
        return removelist, saved_locs, clustered_locs

    def _save_cluster_results(
        self,
        saved_locs: list,
        clustered_locs: list,
        channel: int,
    ) -> None:
        """Save accepted cluster localizations and their properties."""
        base, ext = os.path.splitext(self.locs_paths[channel])
        out_path = base + "_cluster.hdf5"
        path, ext = lib.get_save_filename_ext_dialog(
            self,
            "Save picked localizations",
            out_path,
            filter="*.hdf5",
            check_ext=".yaml",
        )
        if not path:
            return
        saved_locs = pd.concat(saved_locs, ignore_index=True)
        pick_info = {
            **lib.step_info("Render"),
            "Pick Shape": self._pick_shape_info(),
        }
        # writes the size entry the current shape actually has, in nm;
        # polygons and boxes carry their own extent
        self._add_shape_specific_info(pick_info)
        io.save_locs(path, saved_locs, self.infos[channel] + [pick_info])
        # save pick properties
        base, ext = os.path.splitext(path)
        out_path = base + "_properties.hdf5"
        r_max = 2 * max(lib.field_of_view(self.infos[channel]))  # nm
        max_dark, ok = QtWidgets.QInputDialog.getInt(
            self, "Input Dialog", "Enter gap size:", 3, 0
        )
        if not ok:
            return
        out_locs = []
        progress = lib.ProgressDialog(
            "Calculating kinetics", 0, len(clustered_locs), self
        )
        progress.set_value(0)
        dark = np.empty(len(clustered_locs))
        # the same for every pick: the steps applied to all of them
        kinetics_info = self.infos[channel]
        for i, pick_locs in enumerate(clustered_locs):
            pick_info = self.infos[channel]
            if "len" not in pick_locs.columns:
                pick_locs, pick_info = postprocess.link(
                    pick_locs,
                    pick_info,
                    r_max=r_max,
                    max_dark_time=max_dark,
                )
            pick_locs, kinetics_info = postprocess.compute_dark_times(
                pick_locs, pick_info
            )
            dark[i] = lib.estimate_kinetic_rate(pick_locs["dark"].to_numpy())
            out_locs.append(pick_locs)
            progress.set_value(i + 1)
        progress.close()
        out_locs = pd.concat(out_locs, ignore_index=True)
        progress = lib.ProgressDialog(
            "Calculating pick properties", 0, 0, self
        )
        try:
            pick_props = postprocess.groupprops(out_locs, progress=progress)
        finally:
            progress.close()
        n_units = self.window.info_dialog.calculate_n_units(dark)
        pick_props["n_units"] = n_units
        influx = self.window.info_dialog.influx_rate.value()
        info = kinetics_info + [
            {
                **lib.step_info("Render"),
                "Influx rate": influx,
            }
        ]
        io.save_datasets(out_path, info, groups=pick_props)

    @check_pick
    def analyze_cluster(self) -> None:
        """Clusters picked localizations using k-means clustering."""
        channel = self.get_channel("Cluster in pick")
        removelist = []
        saved_locs = []
        clustered_locs = []
        if channel is not None and self._picks:
            all_picked_locs = self.picked_locs(channel)
            removelist, saved_locs, clustered_locs = (
                self._analyze_cluster_single(all_picked_locs)
            )
        if saved_locs:
            self._save_cluster_results(saved_locs, clustered_locs, channel)
        with self.undo_step("Cluster in pick", picks=True):
            self._remove_picks_at(removelist)
        self.n_picks = len(self._picks)
        self.update_pick_info_short()
        self.update_scene()

    def _display_pick_count_histogram(self, loccount, channels: list) -> None:
        """Render and display a histogram of localization counts per pick."""
        fig = plt.figure(constrained_layout=True)
        fig.canvas.manager.set_window_title("Localizations in Picks")
        ax = fig.add_subplot(111)
        ax.set_title("Localizations in Picks ")
        colors = [
            list(self.window.dataset_dialog.legend_color(i))
            for i in range(len(self.window.dataset_dialog.colordisp_all))
        ]
        bins = lib.calculate_optimal_bins(loccount.flatten(), max_n_bins=1000)
        for i, channel in enumerate(channels):
            ax.hist(
                loccount[i],
                bins=bins,
                density=False,
                facecolor=colors[channel],
                alpha=0.5,
            )
        ax.set_xlabel("Number of localizations")
        ax.set_ylabel("Counts")
        fig.canvas.draw()
        width, height = fig.canvas.get_width_height()
        im = QtGui.QImage(
            fig.canvas.buffer_rgba(),
            width,
            height,
            QtGui.QImage.Format.Format_RGBA8888,
        )
        self.setPixmap((QtGui.QPixmap(im)))
        # shown in the view; pyplot keeps every figure until closed
        plt.close(fig)
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

    def _find_picks_outside_range(
        self, loccount, channels: list, minlocs: int, maxlocs: int
    ) -> list:
        """Return the indices of picks whose localization count falls
        outside [minlocs, maxlocs] in any channel."""
        progress = lib.ProgressDialog(
            "Removing picks..", 0, len(self._picks) - 1, self
        )
        progress.set_value(0)
        progress.show()
        removelist = []
        for i in range(len(self._picks)):
            for channel_idx, channel in enumerate(channels):
                n_locs = loccount[channel_idx, i]
                if n_locs > maxlocs or n_locs < minlocs:
                    removelist.append(i)
                    break
            progress.set_value(i)
        progress.close()
        return removelist

    @check_picks
    def filter_picks(self) -> None:
        """Filters picks by number of localizations."""
        channel = self.get_channel_all_seq("Filter picks by count")
        if channel is None:
            return

        if channel is len(self.locs_paths):  # all channels
            channels = list(range(len(self.locs_paths)))
        else:
            channels = [channel]
        # number of locs in each pick
        loccount = np.zeros((len(channels), len(self._picks)), dtype=int)
        for i, channel_ in enumerate(channels):
            loccount[i] = self._count_locs_in_picks(channel_)
        loccount = np.array(loccount)  # shape (n_channels, n_picks)

        self._display_pick_count_histogram(loccount, channels)

        minlocs, ok = QtWidgets.QInputDialog.getInt(
            self,
            "Input Dialog",
            "Enter minimum number of localizations:",
            value=loccount.min(),
            min=0,
            max=loccount.max(),
        )
        if ok:
            maxlocs, ok2 = QtWidgets.QInputDialog.getInt(
                self,
                "Input Dialog",
                "Enter maximum number of localizations:",
                value=loccount.max(),
                min=minlocs,
                max=loccount.max(),
            )
            if ok2:
                removelist = self._find_picks_outside_range(
                    loccount, channels, minlocs, maxlocs
                )
                with self.undo_step("Filter picks by count", picks=True):
                    self._remove_picks_at(removelist)
                self.n_picks = len(self._picks)
                self.update_pick_info_short()
        self.update_scene()

    def _count_locs_in_picks(self, channel: int) -> list[int]:
        """Count number of localizations for each pick in a given
        channel.

        Circular picks take the indexed numba path, which only needs the
        3x3 block neighborhood around each pick; every other shape is
        counted through ``picked_locs``.
        """
        loccount = np.zeros(len(self._picks), dtype=int)
        circles = [
            i for i, shape in enumerate(self._pick_shapes) if shape == "Circle"
        ]
        others = [
            i for i, shape in enumerate(self._pick_shapes) if shape != "Circle"
        ]
        if others:
            progress = lib.ProgressDialog(
                "Creating localization list", 0, 0, self
            )
            try:
                picked_locs = postprocess.picked_locs(
                    self.locs[channel],
                    self.infos[channel],
                    **self._pick_args(others),
                    add_group=False,
                    progress=progress,
                )
            finally:
                progress.close()
            # ``picked_locs`` skips polygons that are not closed yet;
            # those hold no localizations
            counted = [
                i
                for i in others
                if self._pick_shapes[i] != "Polygon"
                or lib.get_pick_polygon_corners(self._picks[i])[0] is not None
            ]
            loccount[counted] = [len(_) for _ in picked_locs]
        if not circles:
            return loccount

        progress = lib.ProgressDialog(
            "Counting in picks..", 0, len(circles) - 1, self
        )
        progress.set_value(0)
        progress.show()
        index = self._pick_index(channel)
        if isinstance(index, spatial_index.RenderIndexPyramid):
            xs = self.locs[channel]["x"].to_numpy()
            ys = self.locs[channel]["y"].to_numpy()
            for k, i in enumerate(circles):
                x, y = self._picks[i]
                r = self._pick_sizes[i] / 2
                loccount[i] = len(
                    spatial_index.query_circle(index, xs, ys, x, y, r)
                )
                progress.set_value(k)
            progress.close()
            return loccount
        # no pyramid for the channel: pick-size specific index blocks
        index_blocks = index
        block_size = index_blocks[1]
        locs_xy = index_blocks[0][["x", "y"]].to_numpy().T
        for k, i in enumerate(circles):
            x, y = self._picks[i]
            r = self._pick_sizes[i] / 2
            # extract locs at a given region - numba version
            block_locs_xy = postprocess.get_block_locs_at(
                int(x / block_size),
                int(y / block_size),
                locs_xy,
                index_blocks[4],
                index_blocks[5],
                index_blocks[6],
                index_blocks[7],
            )
            pick_locs_xy = lib.locs_in_circle(x, y, block_locs_xy, r)
            loccount[i] = pick_locs_xy.shape[1]
            progress.set_value(k)
        progress.close()
        return loccount

    def _index_block_size(self) -> float | None:
        """The block size of the index for picking: half the size of the
        largest circular or square pick (of the pick tool without such
        picks), None if neither the picks nor the tool need one."""
        halves = [
            size / 2
            for shape, size in zip(self._pick_shapes, self._pick_sizes)
            if shape in ("Circle", "Square")
        ]
        if not halves and self._pick_shape in ("Circle", "Square"):
            halves = [self._pick_size / 2]
        return max(halves) if halves else None

    def index_locs(self, channel: int) -> None:
        """Indexes localizations from a given channel in a grid with
        grid size equal to half the size of the largest pick, see
        ``_index_block_size``.

        Only circular and square picks are indexed: both reach at most
        half their size in x and y, so the 3x3 block neighborhood around
        a pick's center is guaranteed to contain all its localizations.

        This is the fallback of ``_pick_index``: channels with a render
        pyramid are picked through it and never indexed here.
        """
        size = self._index_block_size()
        if size is None:
            return None
        locs = self.locs[channel]
        info = self.infos[channel]
        index_blocks = lib.run_with_status(
            lambda: postprocess.get_index_blocks(locs, info, size),
            "Indexing localizations...",
            self.window,
        )
        self.index_blocks[channel] = index_blocks

    def get_index_blocks(self, channel: int) -> tuple:
        """Call ``self.index_locs`` if not calculated earlier or if the
        blocks are smaller than the picks need. Return indexed
        localizations from a given channel."""
        index_blocks = self.index_blocks[channel]
        size = self._index_block_size()
        if index_blocks is None or (
            size is not None and index_blocks[1] < size
        ):
            self.index_locs(channel)
        return self.index_blocks[channel]

    def _pick_index(
        self, channel: int
    ) -> spatial_index.RenderIndexPyramid | tuple | None:
        """The spatial index for circular picks in ``channel``.

        The render pyramid built when the channel was loaded serves any
        pick size, so no indexing is needed before picking; only where
        no pyramid could be built (missing FOV metadata) are the
        pick-size specific index blocks computed (``get_index_blocks``,
        which sorts and copies the whole channel).
        """
        pyramid = self._ensure_render_index(channel)
        if pyramid is not None:
            return pyramid
        return self.get_index_blocks(channel)

    def invalidate_locs_index(self, channel: int | None = None) -> None:
        """Drop the cached spatial indices of one or all channels.

        Both ``index_blocks`` (pick lookups, see ``self.index_locs``)
        and ``render_index`` (the viewport pyramid used when zoomed in,
        see ``self._ensure_render_index``) store positions into
        ``self.locs[channel]``, so both are invalidated by any change to
        a channel's localizations -- moved coordinates as well as added,
        removed or reordered rows. Call this whenever ``self.locs`` is
        mutated; ``update_scene(resample_locs=True)`` does it for every
        channel already.

        Parameters
        ----------
        channel : int, optional
            Channel to invalidate. If None, all channels are
            invalidated. Default is None.
        """
        if channel is None:
            self.index_blocks = [None] * len(self.locs)
            self.render_index = [None] * len(self.locs)
            channels = range(len(self.locs))
        else:
            self.index_blocks[channel] = None
            self.render_index[channel] = None
            channels = [channel]
        if 0 in channels:  # render by property splits the first channel
            self.x_locs = None
        self.spt.invalidate(channel)
        # linked windows sharing a changed channel update theirs
        self.window.link_channels_changed(
            [(self.locs[i], i) for i in channels]
        )

    def idle_busy(self) -> bool:
        """Whether localizations load, channels are moved or a render
        is due, when nothing is to be released (``picasso.gui.idle``)."""
        return (
            self._load_thread is not None
            or bool(self._move_channels)
            or self._refine_timer.isActive()
        )

    def release_idle_memory(self) -> bool:
        """Drop the caches that are rebuilt on demand, while the GUI is
        idle (see ``picasso.gui.idle``): the raw image of the last
        render (the next contrast change renders anew), the first
        channel split by property and the pick index blocks of channels
        without a render index. The shown frame and the render index
        stay. Returns False, releasing nothing, while busy."""
        if self.idle_busy():
            return False
        self.image = None
        # the next cache redraw renders the tight viewport, not the
        # margin of the dropped asynchronous render
        self._image_viewport = None
        self.x_locs = None
        # not invalidate_locs_index: linked windows would take that for
        # changed localizations. n_channels, not locs: a linked window
        # may have moved them to disk in this release already, and
        # reading them back here would write them out a second time,
        # leaving the windows with separate copies of shared channels
        self.index_blocks = [None] * self.n_channels
        self.spt.invalidate()  # the track segments, rebuilt when drawn
        return True

    @check_pick
    def pick_areas(self) -> FloatArray1D:
        """Find areas of all selected picks in um^2.

        Returns
        -------
        areas : FloatArray1D
            Areas of all picks, without polygons that are not closed.
        """
        areas = lib.pick_areas(
            self._picks, self._pick_shapes, self._pick_sizes
        )
        return areas * 1e-6  # nm^2 to um^2

    def pick_fiducials(self) -> None:
        """Find the circular picks centered around the fiducials and
        load them to the current picks."""
        channel = self.get_channel("Pick fiducials")
        if channel is None:
            return

        if len(self._picks):
            message = "Please remove all picks before picking fiducials."
            QtWidgets.QMessageBox.warning(self, "Warning", message)
            return

        locs = self.locs[channel]
        info = self.infos[channel]
        picks, box = lib.run_with_status(
            lambda: imageprocess.find_fiducials(locs, info),
            "Finding fiducials...",
            self.window,
        )

        if len(picks) == 0:
            message = "No fiducials found, manual picking is required."
            QtWidgets.QMessageBox.warning(self, "Warning", message)
            return

        # the box (nm) found around the fiducials becomes the diameter,
        # also of the next circular picks
        self.window.tools_settings_dialog.pick_shape.setCurrentText("Circle")
        self.window.tools_settings_dialog.pick_diameter.setValue(box)
        with self.undo_step("Pick fiducials", picks=True):
            self.add_picks(picks, shape="Circle", size=box)

    def plot_profile(self) -> None:
        """Plot the profile of the current rectangular pick."""
        if len(self._picks) != 1 or self._pick_shapes[0] != "Rectangle":
            message = "Please select one rectangular pick to plot the profile."
            QtWidgets.QMessageBox.warning(self, "Warning", message)
            return
        channel = self.get_channel_all_seq("Plot profile")
        if channel is None:
            return
        if channel == len(self.locs_paths):
            channels = list(range(len(self.locs_paths)))
        else:
            channels = [channel]
        self._plot_profile(channels)

    def _plot_profile(self, channels: list[int]) -> None:
        """Plot the profile of the current rectangular pick for the
        specified channels. Assumes that only one rectangular pick is
        selected."""
        self.profiles = []
        self.profile_channels = channels
        for channel in channels:
            picked_locs = postprocess.picked_locs(
                self.locs[channel],
                self.infos[channel],
                **self._pick_args(),
            )[0]
            self.profiles.append(picked_locs["y_pick_rot"].to_numpy())

        # plot profiles
        self.canvas = lib.GenericPlotWindow("Pick profile", "render")
        self.canvas.resize(800, 500)
        canvas = self.canvas
        colors = [
            list(self.window.dataset_dialog.legend_color(i))
            for i in range(len(self.window.dataset_dialog.colordisp_all))
        ]
        concat = np.concatenate(self.profiles)
        bin_edges = lib.calculate_optimal_bins(concat, max_n_bins=1000)
        initial_bin_width = float(bin_edges[1] - bin_edges[0])
        data_lo, data_hi = float(concat.min()), float(concat.max())

        def redraw(bin_width_nm: float) -> None:
            edges = np.arange(data_lo, data_hi + bin_width_nm, bin_width_nm)
            if edges.size < 2:
                return
            with canvas.plot_context():
                canvas.figure.clear()
                ax = canvas.figure.add_subplot(111)
                # channel colors as in the image, or the plot colors
                plot_colors = canvas.plot_style.channel_colors(
                    [colors[channel] for channel in channels]
                )
                # half-transparent fill: the channels overlap
                for i, channel in enumerate(channels):
                    ax.hist(
                        self.profiles[i],
                        bins=edges,
                        density=False,
                        histtype="stepfilled",
                        **canvas.plot_style.hist_kwargs(
                            plot_colors[i], fill_alpha=0.5
                        ),
                    )
                ax.set_xlabel("Position along pick (nm)")
                ax.set_ylabel("Counts")
            canvas.canvas.draw_idle()

        redraw(initial_bin_width)

        # bin width ranges from a cap of 10,000 bins (keeps redrawing
        # responsive) up to a single bin spanning the whole profile
        span = data_hi - data_lo
        min_bin_width = max(0.01, span / 10_000)
        bin_spin = QtWidgets.QDoubleSpinBox()
        bin_spin.setDecimals(2)
        bin_spin.setRange(min_bin_width, max(span, min_bin_width))
        bin_spin.setStepType(
            QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType
        )
        bin_spin.setValue(initial_bin_width)
        bin_spin.setSuffix(" nm")
        bin_spin.setKeyboardTracking(False)
        self.canvas.toolbar.addWidget(QtWidgets.QLabel("Bin width:"))
        self.canvas.toolbar.addWidget(bin_spin)
        bin_spin.valueChanged.connect(redraw)
        self.canvas.redraw = lambda: redraw(bin_spin.value())

        export_profile = QtWidgets.QPushButton("Export (*.csv)")
        self.canvas.toolbar.addWidget(export_profile)
        export_profile.clicked.connect(self.export_profile)
        self.canvas.canvas.draw()
        self.canvas.show()

    def export_profile(self) -> None:
        """Export the profile of the current rectangular pick as a .csv
        file."""
        if not hasattr(self, "profiles") or len(self.profiles) == 0:
            message = "No profile to export."
            QtWidgets.QMessageBox.warning(self, "Warning", message)
            return
        path, _ = lib.get_save_filename_ext_dialog(
            self,
            "Save profile(s)",
            "pick_profile.csv",
            filter="*.csv",
        )
        if path:
            # one column per channel; channels with fewer localizations
            # are padded with empty cells
            columns = [
                pd.Series(
                    profile,
                    name=(
                        os.path.basename(self.locs_paths[channel]) + " (nm)"
                    ),
                )
                for profile, channel in zip(
                    self.profiles, self.profile_channels
                )
            ]
            df = pd.concat(columns, axis=1)
            df.to_csv(path, index=False)

    @check_picks
    @check_pick_shapes("Circle", "Square", "Rectangle", "Box")
    def pick_similar(self) -> None:
        """Search picks similar to the current picks.

        Focuses on the number of locs and their root mean square
        displacement from center of mass. Rectangular picks are
        additionally rotated onto the principal axis of the
        localizations they contain and all take the median length of the
        current picks; their similarity is judged by the RMSD along and
        across that axis. Box picks all take the median width and height
        of the current picks. Circular, square and rectangular picks of
        different sizes are searched for with their median size, which
        the new picks take. Std is defined in ``ToolsSettingsDialog``.
        """
        if len(set(self._pick_shapes)) > 1:
            QtWidgets.QMessageBox.warning(
                self,
                "Pick Error",
                "Pick similar needs picks of one shape.",
            )
            return
        channel = self.get_channel("Pick similar")
        if channel is not None:
            std_range = (
                self.window.tools_settings_dialog.pick_similar_range.value()
            )
            pick_shape = self._pick_shapes[0]
            # rectangular and box picks need index blocks of a size
            # that depends on the pick extent, so they are built in
            # pick_similar
            index_blocks = (
                None
                if pick_shape in ("Rectangle", "Box")
                else self._pick_index(channel)
            )
            locs, info = self.locs[channel], self.infos[channel]
            pick_args = self._pick_args()
            try:
                new_picks = lib.run_with_status(
                    lambda: postprocess.pick_similar(
                        locs=locs,
                        info=info,
                        **pick_args,
                        std_range=std_range,
                        index_blocks=index_blocks,
                    ),
                    "Picking similar...",
                    self.window,
                )
            except ValueError as e:
                QtWidgets.QMessageBox.warning(self, "Pick Error", str(e))
                return
            # the current picks come first and keep their sizes, the new
            # ones take the median size
            n_picks = len(self._picks)
            sizes = list(self._pick_sizes)
            if pick_shape not in lib.PICK_SHAPES_WITHOUT_SIZE:
                median = float(np.median(sizes))
                sizes += [median] * (len(new_picks) - n_picks)
            else:
                sizes += [None] * (len(new_picks) - n_picks)
            with self.undo_step("Pick similar", picks=True):
                self._set_picks(new_picks, pick_shape, sizes)
            self.update_pick_info_short()
            self.update_scene(picks_only=True)

    def pick_by_n_locs_rmsd(self) -> None:
        """Open the window that picks structures by their number of
        localizations and RMSD, without seed picks, and find the
        candidate picks of the chosen channel (see
        ``PickCandidatesWindow``)."""
        channel = self.get_channel(PickCandidatesWindow.TITLE)
        if channel is None:
            return
        old = self.pick_candidates_window
        if old is not None and not sip.isdeleted(old):
            old.close()
        window = PickCandidatesWindow(self, channel)
        self.pick_candidates_window = window
        window.show()
        window.find_candidates()

    def _display_indices(
        self,
        channel: int,
        viewport: (
            tuple[tuple[float, float], tuple[float, float]] | None
        ) = None,
    ) -> lib.IntArray1D | None:
        """Positional indices into ``self.locs[channel]`` selected for
        display, or ``None`` when the full set is used: the viewport
        pyramid's selection when a viewport is given and a pyramid is
        available.
        """
        if viewport is None:
            return None
        return self._viewport_indices(channel, viewport)

    def _display_locs(
        self,
        channel: int,
        viewport: (
            tuple[tuple[float, float], tuple[float, float]] | None
        ) = None,
    ) -> pd.DataFrame:
        """Return the localizations currently selected for display in
        ``channel``: the full set, or, if ``viewport`` is given and a
        render-index pyramid is available for the channel, the rows
        spatially restricted to that viewport. Always returns a
        ``pd.DataFrame``."""
        idx = self._display_indices(channel, viewport)
        if idx is None:
            return self.locs[channel]
        return self.locs[channel].iloc[idx]

    def _viewport_indices(
        self,
        channel: int,
        viewport: tuple[tuple[float, float], tuple[float, float]],
    ) -> lib.IntArray1D | None:
        """Indices of locs in ``channel`` that fall inside ``viewport``.

        Returns ``None`` if the pyramid is unavailable -- the caller
        then falls back to the renderer's own brute-force in-view
        filter, which is the previous behavior.
        """
        pyramid = self._ensure_render_index(channel)
        if pyramid is None:
            return None
        if channel in self._move_channels:
            # while dragged with the Move tool, the pyramid indexes the
            # coordinates at the press, i.e., before the current shift
            dx, dy = self._move_shift
            viewport = render.shift_viewport(viewport, -dx, -dy)
        return spatial_index.query_viewport(pyramid, viewport)

    def _ensure_render_index(
        self, channel: int
    ) -> spatial_index.RenderIndexPyramid | None:
        """Lazily (re)build the per-channel render-index pyramid.

        Returns ``None`` if the pyramid cannot be built (e.g., missing
        FOV metadata) -- the rendering path then falls back to the
        original brute-force viewport scan.
        """
        pyramid = self.render_index[channel]
        if pyramid is not None:
            return pyramid
        # a linked window sharing the channel may have built it already
        pyramid = self.window.link_render_index(self.locs[channel])
        if pyramid is not None:
            self.render_index[channel] = pyramid
            return pyramid
        try:
            pyramid = spatial_index.build_render_index(
                self.locs[channel], self.infos[channel]
            )
        except Exception:
            pyramid = None
        self.render_index[channel] = pyramid
        return pyramid

    def picked_locs(
        self,
        channel: int,
        add_group: bool = True,
    ) -> list[pd.DataFrame]:
        """Get picked localizations in the specified channel.

        Parameters
        ----------
        channel : int
            Channel of localizations to be processed.
        add_group : bool, optional
            True if group id should be added to locs. Each pick will be
            assigned a different id. Default is True.

        Returns
        -------
        picked_locs : list of pd.DataFrame
            List of DataFrames, each containing localizations from one
            pick.
        """
        if len(self._picks):
            kwargs = self._picked_locs_kwargs(channel, add_group)
            progress = lib.ProgressDialog(
                "Creating localization list", 0, 0, self
            )
            try:
                return postprocess.picked_locs(**kwargs, progress=progress)
            finally:
                progress.close()

    def _picked_locs_kwargs(
        self, channel: int, add_group: bool = True
    ) -> dict:
        """Arguments of ``postprocess.picked_locs`` for the current picks
        in ``channel``, without the progress tracker.

        Resolving the spatial index may build it (and show a dialog), so
        this runs on the GUI thread; the picking itself can then run on
        a worker thread, see ``lib.run_task``.
        """
        return dict(
            locs=self.locs[channel],
            info=self.infos[channel],
            **self._pick_args(),
            add_group=add_group,
            index_blocks=self._circle_pick_index(channel),
        )

    def remove_picks(self, position: tuple[float, float]) -> None:
        """Delete picks found at a given position.

        Parameters
        ----------
        position : tuple
            Specifies x and y coordinates.
        """
        x, y = position
        hit = []
        for i, (pick, shape, size) in enumerate(
            zip(self._picks, self._pick_shapes, self._pick_sizes)
        ):
            if shape == "Circle":
                # circles are removed when clicked within one diameter of
                # their center rather than strictly inside them, which
                # keeps small picks clickable when zoomed out
                if (x - pick[0]) ** 2 + (y - pick[1]) ** 2 <= size**2:
                    hit.append(i)
            elif lib.point_in_pick(x, y, pick, shape, size):
                hit.append(i)
        with self.undo_step("Remove pick", picks=True):
            self._remove_picks_at(hit)
        self.update_pick_info_short()
        self.update_scene(picks_only=True)

    @check_pick
    def remove_picked_locs(self) -> None:
        """Get channel for removing picked localizations."""
        channel = self.get_channel_all_seq("Remove picked localizations")
        if channel is len(self.locs_paths):  # apply to all channels
            with self.undo_step("Remove localizations in picks"):
                for channel in range(len(self.locs)):
                    self._remove_picked_locs(channel)
        elif channel is not None:  # apply to a single channel
            self._remove_picked_locs(channel)

    def _remove_picked_locs(self, channel: int) -> None:
        """Delete localizations in picks in channel.

        Temporarily adds index to localizations to compare which
        localizations were picked.

        Parameters
        ----------
        channel : int
            Index of the channel were localizations are removed.
        """
        with self.undo_step("Remove localizations in picks"):
            # a new list, the old one may be shared with linked windows
            self.locs[channel], self.infos[channel] = (
                postprocess.remove_locs_in_picks(
                    self.locs[channel],
                    self.infos[channel],
                    **self._pick_args(),
                    index_blocks=self._circle_pick_index(channel),
                )
            )
            self.update_scene(resample_locs=True)

    @records_undo_step("Remove polygon vertex", picks=True)
    def remove_polygon_point(self) -> None:
        """Remove the last point from the last polygon. If there is
        only one point in the polygon, the whole polygon is removed.
        Nothing happens if the last pick is not a polygon."""
        if not len(self._picks) or self._pick_shapes[-1] != "Polygon":
            return
        else:  # if a polygon is present
            last = len(self._picks) - 1
            # if no point are present in the last polygon, remove the
            # point from the last polygon
            if len(self._picks[-1]) == 0:
                self._remove_picks_at([last])  # remove the last polygon
                # remove the last point of the previous polygon:
                if len(self._picks) and self._pick_shapes[-1] == "Polygon":
                    self._picks[-1].pop()
            # if there is only one point, remove the polygon
            elif len(self._picks[-1]) == 1:
                self._remove_picks_at([last])
            else:  # remove the last point only
                self._picks[-1].pop()
            self.update_pick_info_short()
            self.update_scene(picks_only=True)

    def remove_points(self) -> None:
        """Remove all distance measurement points and sets."""
        with self.undo_step("Clear measurements", points=True):
            self._points = []
            self._point_sets = []
        self._measure_following = True
        self._measure_cursor = None
        self.update_cursor()
        self.update_scene()

    def finalize_measure_set(self) -> None:
        """Freeze the current measurement set so a new one can be
        started. The cursor is no longer followed until the next left
        click."""
        if self._points:
            self._point_sets.append(self._points)
            self._points = []
        self._measure_following = False
        self._measure_cursor = None
        self.update_cursor()
        self.update_scene()

    def remove_last_measure_set(self) -> None:
        """Delete the most recently finalized measurement set."""
        if self._point_sets:
            with self.undo_step("Remove measurement", points=True):
                self._point_sets.pop()
            self.update_scene()

    def render_scene(
        self,
        autoscale: bool = False,
        use_cache: bool = False,
        cache: bool = True,
        viewport: (
            tuple[tuple[float, float], tuple[float, float]] | None
        ) = None,
        disp_px_size: float | None = None,
        min_blur_width: float | None = None,
        blur_method: str | None = None,
    ) -> QtGui.QImage:
        """Get QImage with rendered localizations.

        Parameters
        ----------
        autoscale : bool, optional
            True if optimally adjust contrast. Default is False.
        use_cache : bool, optional
            True if use stored image. Default is False.
        cache : bool, optional
            True if save image in cache. Default is True.
        viewport : tuple, optional
            Viewport to be rendered ``((y_min, x_min), (y_max, x_max))``.
            If None, takes current viewport. Default is None.
        disp_px_size : float, optional
            Display pixel size in nm. If None, the value from Display
            Settings Dialog is taken. Default is None.
        min_blur_width : float, optional
            Minimum blur width in nm. If None, the value from Display
            Settings Dialog is taken. Default is None.
        blur_method : str, optional
            Blur method to be used. If None, the method selected in
            Display Settings Dialog is taken. Default is None.

        Returns
        -------
        QImage
            Shows rendered locs; 8 bit.
        """
        # get oversampling, blur method, etc
        kwargs = self.get_render_kwargs(
            viewport=viewport,
            disp_px_size=disp_px_size,
            min_blur_width=min_blur_width,
            blur_method=blur_method,
        )
        # apply z splicing if enabled + render property; spatially
        # restrict each channel to the active viewport via the
        # render-index pyramid so the renderer doesn't have to do a
        # full-N viewport scan on every redraw
        quadtree = kwargs["blur_method"] == "quadtree"
        locs, infos = self._prepare_locs_for_rendering(
            viewport=None if quadtree else kwargs["viewport"]
        )
        render_index = self._render_pyramids(locs) if quadtree else None
        self._apply_triangulation_limit(kwargs, locs, None)

        # prepare other keywords for rendering
        cmap = self.window.display_settings_dlg.colormap.currentText()
        if cmap == "Custom":
            cmap = np.uint8(np.round(255 * self.custom_cmap))
        vmin = self.window.display_settings_dlg.minimum.value()
        vmax = self.window.display_settings_dlg.maximum.value()
        contrast = None if autoscale else (vmin, vmax)
        raw_image = self.image if use_cache else None
        colors = self.read_colors()
        channel_contrast = self.read_channel_contrast()
        self._remember_color_range(locs, colors, channel_contrast, cmap)

        qimage, n_locs, (vmin, vmax), raw_image = render.render_scene(
            locs=locs,
            info=infos,
            render_index=render_index,
            global_precision=self._global_precisions(
                locs, kwargs["blur_method"]
            ),
            **kwargs,
            contrast=contrast,
            invert_colors=self.window.dataset_dialog.wbackground.isChecked(),
            background_color=self.window.dataset_dialog.background_color,
            single_channel_colormap=cmap,
            colors=colors,
            channel_contrast=channel_contrast,
            raw_image_cache=raw_image,
            return_contrast_limits=True,
            return_raw_image=True,
        )
        if use_cache:
            n_locs = self.n_locs
        if cache:
            self.n_locs = n_locs
            self.image = raw_image
        self.window.display_settings_dlg.silent_minimum_update(vmin)
        self.window.display_settings_dlg.silent_maximum_update(vmax)
        self.window.link_notify("contrast")  # e.g. autoscaled

        return qimage

    def read_colors(
        self, n_channels: int | None = None
    ) -> list[lib.FloatArray2D]:
        """Find currently selected colors/colormaps for multicolor
        rendering.

        Each returned entry is a ``(256, 3)`` float32 LUT. Solid colors
        become black→color linear ramps. Matplotlib colormaps and
        user-defined custom colormaps are also LUTs.

        If multiple channels are loaded, ensure that only the ones
        which are checked in the Dataset Dialog are rendered in their
        selected colors.

        Parameters
        ----------
        n_channels : int
            Number of channels to be rendered. If None, it is taken
            automatically as the number of locs files loaded.

        Returns
        -------
        colors : list of 2D arrays
            One ``(256, 3)`` float32 LUT per channel.
        """
        if n_channels is None:
            n_channels = len(self.locs)
        dataset_dialog = self.window.dataset_dialog
        # automatic colors: HSV-spaced solid colors → black→color LUTs
        colors = [
            render.solid_to_lut(rgb) for rgb in lib.get_colors(n_channels)
        ]
        # color each channel one by one
        for i in range(len(self.locs)):
            # change colors if not automatic coloring
            if not dataset_dialog.auto_colors.isChecked():
                color_name = dataset_dialog.colorselection[i].currentText()
                try:
                    colors[i] = dataset_dialog.resolve_color_identifier(
                        color_name
                    )
                except ValueError:
                    warning = (
                        "The color selection not recognized in the "
                        f"channel {dataset_dialog.checks[i].text()}. "
                        "Please choose one of the options provided, "
                        "type a hexadecimal code (e.g. '#ffcdff'), or "
                        "define a custom colormap."
                    )
                    QtWidgets.QMessageBox.information(self, "Warning", warning)
                    break

        # use only the checked channels
        if len(self.locs) > 1:
            colors = [
                colors[i]
                for i in range(len(self.locs))
                if dataset_dialog.checks[i].isChecked()
            ]
        elif len(self.locs) == 1 and "group" in self.locs[0].columns:
            # automatic colors for groups
            colors = [
                render.solid_to_lut(rgb)
                for rgb in lib.get_colors(N_GROUP_COLORS)
            ]

        # render properties
        if self.x_render_state:
            prop_rgbs = render.get_colors_from_colormap(
                len(self.property_locs()),
                self.window.display_settings_dlg.colormap_prop.currentText(),
            )
            colors = [render.solid_to_lut(rgb) for rgb in prop_rgbs]

        return colors

    def read_channel_contrast(self) -> list[tuple[float, float]]:
        """Find the currently selected per-channel contrast for
        multicolor rendering.

        Only the channels which are checked in the Dataset Dialog are
        included, each as a ``(low, high)`` fraction of the global
        contrast window (see ``render.render_scene``).

        If render by property is selected or a single channel is split
        by its groups, every 'channel', i.e., color, uses the global
        contrast.

        Returns
        -------
        channel_contrast : list of tuple of float
            ``(low, high)`` contrast window of each rendered channel.
        """
        dataset_dialog = self.window.dataset_dialog
        channel_contrast = [
            (
                dataset_dialog.contrast_low[i].value() / 100,
                dataset_dialog.contrast_high[i].value() / 100,
            )
            for i in range(len(self.locs))
            if dataset_dialog.checks[i].isChecked()
        ]
        if self.x_render_state:
            channel_contrast = [(0.0, 1.0)] * len(self.property_locs())
        elif len(self.locs) == 1 and "group" in self.locs[0].columns:
            channel_contrast = [(0.0, 1.0)] * N_GROUP_COLORS
        return channel_contrast

    def _render_by_property_locs(
        self,
    ) -> tuple[list[pd.DataFrame], list[dict]]:
        """locs/infos for the render-by-property branch.

        x_locs is split once (see ``property_locs``) and reused as-is
        until the localizations change. It is precomputed and shares an
        index that depends on the property binning; the renderer's own
        brute-force in-view filter handles this case, since the pyramid
        pre-filter is only applied to the multichannel path below, the
        common redraw cost driver.
        """
        locs = self.property_locs().copy()
        infos = [self.infos[0]] * len(locs)
        return locs, infos

    def _grouped_or_multichannel_locs(
        self, viewport
    ) -> tuple[list[pd.DataFrame], list[dict]]:
        """locs/infos for the ordinary (non render-by-property) path:
        the fast-render subset (or full set when no subsampling) of
        each channel, restricted to ``viewport`` if given, split by
        group when a single grouped channel is loaded."""
        locs = [
            self._display_locs(i, viewport=viewport)
            for i in range(len(self.locs))
        ]
        infos = self.infos
        if "group" in locs[0].columns and len(locs) == 1:
            idx = self._display_indices(0, viewport)
            group_color = (
                self.group_color if idx is None else self.group_color[idx]
            )
            locs = render.split_locs_by_group(locs[0], group_color=group_color)
            infos = [self.infos[0]] * len(locs)
        return locs, infos

    def _clip_locs_to_z_slice(self, locs: list[pd.DataFrame]) -> None:
        """Clip each channel's locs to the active z-slice range, in
        place, if the slicer is enabled."""
        slicer = self.window.slicer_dialog.slicer_radio_button
        for i in range(len(locs)):
            if "z" in locs[i].columns:
                if slicer.isChecked():
                    z_min = self.window.slicer_dialog.slicermin
                    z_max = self.window.slicer_dialog.slicermax
                    in_view = (locs[i]["z"] >= z_min) & (locs[i]["z"] < z_max)
                    locs[i] = locs[i][in_view]

    def _filter_checked_channels(self, locs, infos):
        """Restrict multichannel locs to channels checked in the
        Dataset Dialog; collapse to a single DataFrame/info when
        there is exactly one plain (non render-by-property, ungrouped)
        channel."""
        if len(self.locs) > 1:
            locs_ = []
            info_ = []
            for i in range(len(locs)):
                if self.window.dataset_dialog.checks[i].isChecked():
                    locs_.append(locs[i])
                    info_.append(infos[i])
            locs = locs_
            infos = info_
        elif (
            len(self.locs) == 1
            and "group" not in self.locs[0].columns
            and not self.window.display_settings_dlg.render_check.isChecked()
        ):
            locs = locs[0]
            infos = infos[0]
        return locs, infos

    def _single_channel_mode(self) -> str | None:
        """How a single loaded channel is rendered: "property" (render
        by property), "group" (split by its group column) or
        "colormap" (the Display settings colormap); None if several
        channels are loaded."""
        if len(self.locs) != 1:
            return None
        if self.window.display_settings_dlg.render_check.isChecked():
            return "property"
        if "group" in self.locs[0].columns:
            return "group"
        return "colormap"

    def _colormap_unused_reason(self) -> str | None:
        """Why the Display settings colormap does not apply to the
        loaded channels (see ``set_colormap_unused``), None if it
        does or nothing is loaded."""
        mode = self._single_channel_mode()
        if mode is None and len(self.locs) > 1:
            return COLORMAP_UNUSED["multichannel"]
        return COLORMAP_UNUSED.get(mode)

    def _prepare_locs_for_rendering(
        self,
        viewport: (
            tuple[tuple[float, float], tuple[float, float]] | None
        ) = None,
    ) -> tuple[list[pd.DataFrame], list[list[dict]]]:
        """Prepare localizations and metadata for rendering with active
        filters.

        Applies the following filtering and preparation steps:
        - Render-by-property coloring if enabled (splits into x_locs);
        - Group-based splitting if group column exists;
        - Z-slice clipping if slicer is enabled;
        - Channel filtering to only include checked channels.

        When ``viewport`` is provided, each per-channel locs DataFrame
        is additionally restricted to the viewport via the render-index
        pyramid for efficient rendering of zoomed-in FOVs.
        """
        # a backend with resident uploads (GPU) gets whole channels so
        # its buffers are reused; it culls to the viewport itself
        if viewport is not None and self._persistent_uploads():
            viewport = None
        # render by property - use x_locs like multichannel rendering
        if self.window.display_settings_dlg.render_check.isChecked():
            locs, infos = self._render_by_property_locs()
        # if group column is present, split locs by group for rendering
        else:
            locs, infos = self._grouped_or_multichannel_locs(viewport)

        self._clip_locs_to_z_slice(locs)

        # if multiple channels are loaded, selected only the ones which
        # are checked in the Dataset Dialog
        locs, infos = self._filter_checked_channels(locs, infos)
        self.window.dataset_dialog.set_single_channel_mode(
            self._single_channel_mode()
        )
        dialog = self.window.display_settings_dlg
        set_colormap_unused(
            dialog.colormap_label,
            dialog.colormap,
            self._colormap_unused_reason(),
        )
        return locs, infos

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Defines what happens when window is resized."""
        self.update_scene()

    def _pick_shape_info(
        self, indices: list[int] | None = None
    ) -> str | list[str]:
        """The shape of the picks (all, or those at ``indices``) for the
        metadata: one shape if they share it, else one per pick."""
        return self._pick_args(indices)["pick_shape"]

    def _add_shape_specific_info(
        self, pick_info: dict, indices: list[int] | None = None
    ) -> None:
        """Add shape-specific information to pick_info dictionary: the
        size of the picks, one value if they share it, else one per
        pick (the size of picks of different shapes is "Pick Size
        (nm)").

        Parameters
        ----------
        pick_info : dict
            Dictionary to update with shape-specific info.
        indices : list of int, optional
            Picks described. Default is None, i.e., all picks.
        """
        args = self._pick_args(indices)
        shape, size = args["pick_shape"], args["pick_size"]
        if shape == "Circle":
            pick_info["Pick Diameter (nm)"] = size
        elif shape == "Rectangle":
            pick_info["Pick Width (nm)"] = size
        elif shape == "Square":
            pick_info["Pick Side Length (nm)"] = size
        elif not isinstance(shape, str) and size is not None:
            pick_info["Pick Size (nm)"] = size
        # if polygon pick and the last not closed, ignore the last pick
        if (
            "Number of picks" in pick_info
            and len(self._picks)
            and self._pick_shapes[-1] == "Polygon"
            and self._picks[-1][0] != self._picks[-1][-1]
        ):
            pick_info["Number of picks"] -= 1

    def _picks_dict(self, indices: list[int] | None = None) -> dict:
        """The dictionary describing pick regions (nm), in the format of
        the picks .yaml files, see ``io.picks_dict``.

        Parameters
        ----------
        indices : list of int, optional
            Picks to describe. Default is None, i.e., all current picks.

        Returns
        -------
        regions : dict
            Pick shape, size (in nm) and positions.
        """
        args = self._pick_args(indices)
        return io.picks_dict(
            args["picks"], args["pick_shape"], args["pick_size"]
        )

    def _add_picks_to_info(
        self, pick_info: dict, indices: list[int] | None = None
    ) -> None:
        """Add the pick regions to ``pick_info`` if the user settings ask
        for it (``Save picks in metadata``, disabled by default).

        Parameters
        ----------
        pick_info : dict
            Dictionary to update with the pick regions.
        indices : list of int, optional
            Picks to save. Default is None, i.e., all current picks.
        """
        if not io._save_picks_in_metadata():
            return
        pick_info["Picks"] = self._picks_dict(indices)

    def _build_base_pick_info(
        self, channels_combined: list | None = None
    ) -> dict:
        """Build base pick_info dictionary with common fields.

        Parameters
        ----------
        channels_combined : list, optional
            If provided, adds this list to pick_info as "Channels combined".

        Returns
        -------
        dict
            Base pick_info dictionary.
        """
        areas = self.pick_areas()
        args = self._pick_args()
        if (
            args["pick_shape"] in ("Circle", "Square")
            and np.ndim(args["pick_size"]) == 0
        ):
            areas_ = [areas[0]]  # save only one value (repeated)
        else:
            areas_ = areas
        pick_info = {
            **lib.step_info("Render : Pick"),
            "Pick Shape": args["pick_shape"],
            "Pick Areas (um^2)": [float(_) for _ in areas_],
            "Area (um^2)": float(np.sum(areas)),
            "Number of picks": len(self._picks),
        }
        if channels_combined is not None:
            pick_info["Channels combined"] = channels_combined
        return pick_info

    def save_picked_locs(self, path: str, channel: int) -> None:
        """Save picked localizations from a given channel to the path as
        an .hdf5 file.

        Parameters
        ----------
        path : str
            Path for saving picked localizations.
        channel : int
            Channel of localizations to be saved.
        """
        # extract picked localizations and stack them
        locs = self.picked_locs(channel, add_group=True)
        locs = pd.concat(locs, ignore_index=True)

        # save picked locs with .yaml
        if locs is not None:
            pick_info = self._build_base_pick_info()
            self._add_shape_specific_info(pick_info)
            self._add_picks_to_info(pick_info)
            io.save_locs(path, locs, self.infos[channel] + [pick_info])

    def save_picked_locs_sep(self, path: str, channel: int) -> None:
        """Save picked localizations from a given channel to path as an
        .hdf5 file, separately for each pick.

        Parameters
        ----------
        path : str
            Path for saving picked localizations.
        channel : int
            Channel of localizations to be saved.
        """
        # extract picked localizations and stack them
        locs = self.picked_locs(channel, add_group=True)

        # save picked locs with .yaml
        if locs is not None:
            areas = self.pick_areas()
            for i, pick_locs in enumerate(locs):
                pick_info = {
                    **lib.step_info("Render : Pick"),
                    "Pick Shape": self._pick_shape_info([i]),
                    "Area (um^2)": float(areas[i]),
                }
                self._add_shape_specific_info(pick_info, [i])
                self._add_picks_to_info(pick_info, [i])
                io.save_locs(
                    os.path.splitext(path)[0] + f"_{i}.hdf5",
                    pick_locs,
                    self.infos[channel] + [pick_info],
                )

    def save_picked_locs_multi(self, path: str) -> None:
        """Save picked locs combined from all channels to path.

        Parameters
        ----------
        path : str
            Path for saving localizations.
        """
        # for each channel stack locs from all picks and combine them; the
        # channels need not all have the same columns
        channel_locs = [
            pd.concat(self.picked_locs(channel), ignore_index=True)
            for channel in range(len(self.locs_paths))
        ]
        locs = lib.concat_locs(channel_locs) if channel_locs else None

        # save
        if locs is not None:
            pick_info = self._build_base_pick_info(self.locs_paths)
            self._add_shape_specific_info(pick_info)
            self._add_picks_to_info(pick_info)
            io.save_locs(path, locs, self.infos[0] + [pick_info])

    def save_picked_locs_multi_sep(self, path: str) -> None:
        """Save picked locs from all channels combined to path as a
        .hdf5 file, separately for each pick.

        Parameters
        ----------
        path : str
            Path for saving localizations.
        """
        # extract picked localizations from all channels
        locs = []
        for channel in range(len(self.locs_paths)):
            locs.append(self.picked_locs(channel, add_group=False))

        # 'transpose' the list so that each element is a list of locs
        # from all channels within one pick
        locs = list(zip(*locs))

        # stack arrays from all channels in each pick; the channels need
        # not all have the same columns
        for i in range(len(locs)):
            locs[i] = lib.concat_locs(locs[i])

        if locs is not None:
            areas = self.pick_areas()
            for i, pick_locs in enumerate(locs):
                pick_info = {
                    **lib.step_info("Render : Pick"),
                    "Pick Shape": self._pick_shape_info([i]),
                    "Area (um^2)": float(areas[i]),
                    "Channels combined": self.locs_paths,
                }
                self._add_shape_specific_info(pick_info, [i])
                self._add_picks_to_info(pick_info, [i])
                # the first channel's, as in save_picked_locs_multi
                io.save_locs(
                    os.path.splitext(path)[0] + f"_{i}.hdf5",
                    pick_locs,
                    self.infos[0] + [pick_info],
                )

    def save_pick_properties(self, path: str, channel: int) -> None:
        """Save picks' (or groups) properties in a given channel to
        path.

        Properties include number of localizations, mean and std of all
        localizations dtypes (x, y, photons, etc) and others.

        Parameters
        ----------
        path : str
            Path for saving picks' properties.
        channel : int
            Channel of locs to be saved.
        """
        self.save_pick_properties_many([(path, channel)])

    def save_pick_properties_many(self, jobs: list[tuple[str, int]]) -> None:
        """Save picks' (or groups) properties of several channels, in
        one cancelable task. See ``save_pick_properties``.

        Parameters
        ----------
        jobs : list of tuple
            ``(path, channel)`` for each channel to be saved.
        """
        # allow running even if no picks are present but group info is
        if len(self._picks) == 0:
            for _, channel in jobs:
                if "group" not in self.locs[channel].columns:
                    message = (
                        "No picks found. Please create picks or assign "
                        "group identity to localizations before "
                        "calculating pick properties."
                    )
                    QtWidgets.QMessageBox.warning(self, "Warning", message)
                    return
            pick_areas = None
        else:
            pick_areas = self.pick_areas()
        n_picks = len(self._picks)
        influx = self.window.info_dialog.influx_rate.value()
        max_dark_time = self.window.info_dialog.max_dark_time.value()
        step = "Render : Pick properties"
        inputs = []  # (path, info, locs or picking arguments)
        for path, channel in jobs:
            if n_picks:
                source = self._picked_locs_kwargs(channel)
            else:
                source = self.locs[channel]
            inputs.append((path, self.infos[channel], source))

        def compute(progress: lib.TaskProgress) -> None:
            for path, info, source in inputs:
                if n_picks:
                    picked_locs = postprocess.picked_locs(
                        **source, progress=progress
                    )
                else:
                    lib.start_phase(progress, "Grouping localizations", 0)
                    picked_locs = [
                        source[source["group"] == i]
                        for i in np.unique(source["group"])
                    ]
                pick_props = postprocess.pick_properties(
                    picked_locs=picked_locs,
                    info=info,
                    max_dark_time=max_dark_time,
                    influx_rate=influx,
                    pick_areas=pick_areas,
                    progress=progress,
                )
                progress.check_canceled()
                new_info = info + [
                    lib.step_info(step, **{"Influx rate": influx})
                ]
                io.save_datasets(path, new_info, groups=pick_props)

        lib.run_task(
            compute,
            "Calculating pick properties",
            self,
            title="Save pick properties",
        )

    def save_picks(self, path: str) -> None:
        """Save picked regions in .yaml format to path.

        Parameters
        ----------
        path : str
            Path for saving pick regions.
        """
        if len(self._picks) == 0:
            return
        args = self._pick_args()
        io.save_picks(
            path, args["picks"], args["pick_shape"], args["pick_size"]
        )

    def activate_render_property(self) -> None:
        """Assign localizations by color to render a chosen property."""
        self.deactivate_property_menu()  # blocks changing render parameters
        if self.window.display_settings_dlg.render_check.isChecked():
            self.x_render_state = True
            self.x_locs = None  # split on the next redraw
        else:
            self.x_render_state = False
        self.update_scene()
        self.activate_property_menu()  # allows changing render parameters
        self.window.display_settings_dlg.update_histogram()

    def property_locs(self) -> list[pd.DataFrame]:
        """The localizations of the first channel split by the chosen
        property, one ``pd.DataFrame`` per color. The split is redone
        if the localizations changed since (e.g., undrifting), see
        ``invalidate_locs_index``."""
        if self.x_locs is None:
            dlg = self.window.display_settings_dlg
            self.x_locs = render.split_locs_by_property(
                locs=self._display_locs(0),
                property_name=dlg.parameter.currentText(),
                n_colors=dlg.color_step.value(),
                min_value=dlg.minimum_render.value(),
                max_value=dlg.maximum_render.value(),
            )
        return self.x_locs

    def activate_property_menu(self) -> None:
        """Allow changing render parameters."""
        self.window.display_settings_dlg.minimum_render.setEnabled(True)
        self.window.display_settings_dlg.maximum_render.setEnabled(True)
        self.window.display_settings_dlg.color_step.setEnabled(True)
        self.window.display_settings_dlg.colormap_prop.setEnabled(True)

    def deactivate_property_menu(self) -> None:
        """Block changing render parameters."""
        self.window.display_settings_dlg.minimum_render.setEnabled(False)
        self.window.display_settings_dlg.maximum_render.setEnabled(False)
        self.window.display_settings_dlg.color_step.setEnabled(False)
        self.window.display_settings_dlg.colormap_prop.setEnabled(False)

    def set_property(self) -> None:
        """Activate rendering by property."""
        self.window.display_settings_dlg.render_check.setEnabled(False)
        parameter = self.window.display_settings_dlg.parameter.currentText()

        min_val = np.min(self.locs[0][parameter])
        max_val = np.max(self.locs[0][parameter])

        if min_val >= 0:
            lower = 0
        else:
            lower = min_val * 100

        if max_val >= 0:
            upper = max_val * 100
        else:
            upper = -min_val * 100

        self.window.display_settings_dlg.maximum_render.blockSignals(True)
        self.window.display_settings_dlg.minimum_render.blockSignals(True)
        self.window.display_settings_dlg.maximum_render.setRange(lower, upper)
        self.window.display_settings_dlg.maximum_render.setValue(max_val)
        self.window.display_settings_dlg.minimum_render.setValue(min_val)
        self.window.display_settings_dlg.maximum_render.blockSignals(False)
        self.window.display_settings_dlg.minimum_render.blockSignals(False)
        self.activate_property_menu()
        self.window.display_settings_dlg.render_check.setEnabled(True)
        self.window.display_settings_dlg.render_check.setChecked(False)
        self.activate_render_property()

    def set_mode(self, action: QtGui.QAction) -> None:
        """Set ``self._mode`` for QMouseEvents.

        Activated when ``Zoom``, ``Pick``, ``Measure`` or ``Move`` is
        chosen from Tools menu in the main window.

        Parameters
        ----------
        action : QtGui.QAction
            Action defined in Window.__init__: ("Zoom", "Pick",
            "Measure" or "Move")
        """
        self._mode = action.text()
        self.update_cursor()

    def on_pick_shape_changed(self) -> None:
        """Switch the pick tool to the shape chosen in
        ``ToolsSettingsDialog``. The picks drawn so far stay, as picks of
        different shapes can be mixed; only a polygon that is not closed
        yet is dropped."""
        t_dialog = self.window.tools_settings_dialog
        current_text = t_dialog.pick_shape.currentText()
        if current_text == self._pick_shape:
            return
        self._pick_shape = current_text
        if (
            len(self._picks)
            and self._pick_shapes[-1] == "Polygon"
            and lib.get_pick_polygon_corners(self._picks[-1])[0] is None
        ):
            self._remove_picks_at([len(self._picks) - 1])
        # a pick half-drawn with the old shape must not survive
        self._brush_stroke_ongoing = False
        self._brush_stroke = []
        self._rectangle_pick_ongoing = False
        self._box_pick_ongoing = False
        self.update_cursor()
        self.update_scene(picks_only=True)
        self.update_pick_info_short()

    def display_width(self) -> float:
        """Return the width (nm) of the region shown in the window."""
        return self.width() / self.display_pixels_per_viewport_pixels()

    def set_display_width(self, width: float) -> None:
        """Zoom so that the window shows a region ``width`` nm wide.

        Parameters
        ----------
        width : float
            Width of the region shown in the window (nm).
        """
        self.zoom(width / self.display_width())

    def optimal_scalebar_length(self) -> int | None:
        """Automatic scale bar length (nm): approx. 1/8 of the current
        viewport's width, rounded; None without a view."""
        if getattr(self, "viewport", None) is None:
            return None
        return render.optimal_scalebar_length(
            render.viewport_width(self.viewport)
        )

    def set_optimal_scalebar(
        self, force: bool = False, silent: bool = False
    ) -> None:
        """Set scalebar to approx. 1/8 of the current viewport's width."""
        scalebar_box = self.window.display_settings_dlg.scalebar_groupbox
        if force or scalebar_box.auto_length.isChecked():
            length = self.optimal_scalebar_length()
            if length is None:
                return
            scalebar_box.length.blockSignals(True)
            scalebar_box.length.setValue(length)
            scalebar_box.length.blockSignals(False)
            if not silent:
                self.update_scene()

    def sizeHint(self) -> QtCore.QSize:
        """Return recommended window size."""
        return QtCore.QSize(*self._size_hint)

    def to_left(self) -> None:
        """Called on pressing left arrow; move FOV."""
        self.pan_relative(0, 0.8)

    def to_right(self) -> None:
        """Called on pressing right arrow; move FOV."""
        self.pan_relative(0, -0.8)

    def to_up(self) -> None:
        """Called on pressing up arrow; move FOV."""
        self.pan_relative(0.8, 0)

    def to_down(self) -> None:
        """Called on pressing down arrow; move FOV."""
        self.pan_relative(-0.8, 0)

    def show_drift(self) -> None:
        """Plot current drift."""
        channel = self.get_channel("Show drift")
        if channel is not None:
            drift = self._drift[channel]
            if drift is None:
                message = (
                    "No driftfile found."
                    "  Nothing to display."
                    "  Please perform drift correction first"
                    " or load a .txt drift file."
                )
                QtWidgets.QMessageBox.information(
                    self, "Drift file error", message
                )
            else:
                self.plot_window = DriftPlotWindow(self)
                self.plot_window.plot(drift)
                self.plot_window.show()

    def undrift_aim(self) -> None:
        """Undrift with Adaptive Intersection Maximization (AIM).

        See Ma H., et al. Science Advances. 2024.

        References
        ----------
        Ma, H., Chen, M., Nguyen, P. & Liu, Y. Toward drift-free
        high-throughput nanoscopy through adaptive intersection
        maximization. Sci Adv 10, eadm7765 (2024).
        https://doi.org/10.1126/sciadv.adm7765
        """
        channel = self.get_channel_all_seq("Undrift by AIM")
        if channel is None:
            return

        # get parameters for AIM
        params, ok = AIMDialog.getParams(self.window)  # nm
        if not ok:
            return

        if channel == len(self.locs_paths):  # apply to all channels
            channels = list(range(len(self.locs_paths)))
        else:
            channels = [channel]
        jobs = [(c, self.locs[c], self.infos[c]) for c in channels]

        def compute(progress: lib.TaskProgress) -> list[tuple]:
            results = []
            for c, locs, info in jobs:
                new_locs, new_info, drift = aim.aim(
                    locs, info, **params, progress=progress
                )
                new_locs = lib.ensure_sanity(new_locs, info)
                results.append((c, new_locs, new_info, drift))
            return results

        def apply(results: list[tuple]) -> None:
            with self.undo_step("Undrift by AIM"):
                for c, locs, new_info, drift in results:
                    self.locs[c] = locs
                    self.infos[c] = new_info
                    self.invalidate_locs_index(c)
                    self.add_drift(c, drift)
                self.update_scene(resample_locs=True)
            if len(channels) == 1:
                self.show_drift()

        lib.run_task(
            compute,
            "Undrifting by AIM",
            self.window,
            apply,
            title="Undrift by AIM",
        )

    def undrift_rcc(self) -> None:
        """Undrift with RCC.

        See Wang Y., et al. Optics Express. 2014.

        References
        ----------
        Wang, Y. et al. Localization events-based sample drift
        correction for localization microscopy with redundant
        cross-correlation algorithm. Opt Express 22, 15982 (2014).
        https://doi.org/10.1364/OE.22.015982
        """
        channel = self.get_channel_all_seq("Undrift by RCC")
        if channel is None:
            return

        segmentation = self._prompt_rcc_segmentation(channel)
        if segmentation is None:
            return

        if channel == len(self.locs_paths):  # apply to all channels
            channels = list(range(len(self.locs_paths)))
        else:
            channels = [channel]
        jobs = [(c, self.locs[c], self.infos[c]) for c in channels]

        def compute(progress: lib.TaskProgress) -> list[tuple]:
            results = []
            for c, locs, info in jobs:
                new_locs, new_info, drift = postprocess.undrift(
                    locs,
                    info,
                    segmentation=segmentation,
                    display=False,
                    progress=progress,
                )
                results.append((c, new_locs, new_info, drift))
            return results

        def apply(results: list[tuple]) -> None:
            with self.undo_step("Undrift by RCC"):
                for c, locs, new_info, drift in results:
                    self.locs[c] = locs
                    # a new list, the old one may be shared with linked
                    # windows
                    self.infos[c] = new_info
                    self.invalidate_locs_index(c)
                    self.add_drift(c, drift)
                    self._drift[c] = drift
                self.update_scene(resample_locs=True)
            if len(channels) == 1:
                self.show_drift()

        def failed(error: Exception) -> None:
            QtWidgets.QMessageBox.information(
                self,
                "RCC Error",
                (
                    "RCC failed. \nConsider changing segmentation "
                    "and make sure there are enough locs per frame.\n"
                    f"The following exception occurred:\n\n {error}."
                ),
            )

        lib.run_task(
            compute,
            "Generating segments",
            self,
            apply,
            on_failed=failed,
            title="Undrift by RCC",
        )

    def _prompt_rcc_segmentation(self, channel: int) -> int | None:
        """Ask for the RCC segmentation (number of frames that are
        considered in RCC at once), suggesting a default from the number
        of frames. When applying to all channels, the first channel is
        used as a reference. Returns None if canceled."""
        ref_channel = 0 if channel == len(self.locs_paths) else channel
        n_frames = self.infos[ref_channel][0]["Frames"]
        # at most a quarter of the movie: RCC needs at least 4 segments
        default_segmentation = min(1000, int(n_frames) // 4)
        segmentation, ok = QtWidgets.QInputDialog.getInt(
            self,
            "Undrift by RCC",
            "Segmentation:",
            max(1, default_segmentation),
            1,
            max(1, int(n_frames)),
        )
        return segmentation if ok else None

    @check_picks
    def undrift_from_picked(self) -> None:
        """Undrift based on picked localizations in a given channel."""
        channel = self.get_channel_all_seq("Undrift from picked")
        if channel is None:
            return
        if channel == len(self.locs_paths):  # apply to all channels
            self._undrift_from_picked(
                list(range(len(self.locs_paths))), undrift_z=True
            )
        else:
            self._undrift_from_picked([channel], undrift_z=True)

    @check_picks
    def undrift_from_picked2d(self) -> None:
        """Undrift in x and y based on picked localizations in a given
        channel. Available when 3D data is loaded."""
        channel = self.get_channel_all_seq("Undrift from picked")
        if channel is None:
            return
        if channel == len(self.locs_paths):  # apply to all channels
            self._undrift_from_picked(
                list(range(len(self.locs_paths))), undrift_z=False
            )
        else:
            self._undrift_from_picked([channel], undrift_z=False)

    def _undrift_from_picked(
        self, channels: list[int], undrift_z: bool
    ) -> None:
        """Undrift channels based on picked localizations, in one
        cancelable task.

        A circular pick needs the channel's spatial index. When it is not
        cached (any change of the localizations drops it), the worker
        builds it; it is kept if the task is canceled or fails, since
        the localizations are unchanged then.

        Parameters
        ----------
        channels : list of int
            Indices of the channels to undrift.
        undrift_z : bool
            Whether to also undrift in z (ignored for 2D data).
        """
        pick_args = self._pick_args()
        has_circles = "Circle" in self._pick_shapes
        jobs = [  # channel, locs, info, index
            (
                channel,
                self.locs[channel],
                self.infos[channel],
                self._cached_render_index(channel) if has_circles else None,
            )
            for channel in channels
        ]
        built = []  # (channel, locs, index) built by the worker

        def compute(progress: lib.TaskProgress) -> list[tuple]:
            results = []
            for channel, locs, info, index in jobs:
                if has_circles and index is None:
                    index = _build_render_index_in_task(locs, info, progress)
                    built.append((channel, locs, index))
                    progress.check_canceled()
                undrifted_locs, new_info, drift = (
                    postprocess.undrift_from_fiducials(
                        locs=locs,
                        info=info,
                        **pick_args,
                        undrift_z=undrift_z,
                        index_blocks=index,
                        progress=progress,
                    )
                )
                results.append((channel, undrifted_locs, new_info, drift))
            return results

        def apply(results: list[tuple]) -> None:
            with self.undo_step("Undrift from picked"):
                for channel, locs, new_info, drift in results:
                    self.locs[channel] = locs
                    self.infos[channel] = new_info
                    self.invalidate_locs_index(channel)
                    self.add_drift(channel, drift)
                self.update_scene(resample_locs=True)

        def keep_indices() -> None:
            for channel, locs, index in built:
                if index is not None and self.locs[channel] is locs:
                    self.render_index[channel] = index

        def failed(error: Exception) -> None:
            keep_indices()
            sys.excepthook(type(error), error, error.__traceback__)

        lib.run_task(
            compute,
            "Calculating drift...",
            self,
            apply,
            on_failed=failed,
            on_canceled=keep_indices,
            title="Undrift from picked",
        )

    def _cached_render_index(self, channel: int):
        """The channel's spatial index if it is cached here or in a
        linked window, else None."""
        index = self.render_index[channel]
        if index is None:  # a linked window may have built it
            index = self.window.link_render_index(self.locs[channel])
        return index

    def add_drift(self, channel: int, drift: pd.DataFrame) -> None:
        """Assign attributes and save .txt drift file.

        Parameters
        ----------
        channel : int
            Channel where drift is to be added.
        drift : pd.DataFrame
            Contains drift in each coordinate.
        """
        timestr = time.strftime("%Y%m%d_%H%M%S")[2:]
        base, ext = os.path.splitext(self.locs_paths[channel])
        driftfile = base + "_" + timestr + "_drift.txt"
        self._driftfiles[channel] = driftfile

        if self._drift[channel] is None:
            self._drift[channel] = drift
        else:
            self._drift[channel]["x"] += drift["x"]
            self._drift[channel]["y"] += drift["y"]

            if "z" in drift.columns:
                if "z" in self._drift[channel].columns:
                    self._drift[channel]["z"] += drift["z"]
                else:
                    self._drift[channel]["z"] = drift["z"]

        io.save_drift(driftfile, self._drift[channel])

    def apply_drift(self) -> None:
        """Apply drift to localizations from a .txt file. Assign
        attributes and shift ``self.locs``."""
        channel = self.get_channel("Apply drift")
        if channel is not None:
            path, exe = QtWidgets.QFileDialog.getOpenFileName(
                self,
                "Load drift file",
                filter="*.txt",
                directory=self.locs_paths[channel],
            )
            if path:
                drift = self._read_drift_file(path, channel)
                if drift is None:  # canceled
                    return
                with self.undo_step("Apply drift"):
                    self._apply_drift(channel, drift)
                    self._driftfiles[channel] = path

    def _apply_drift(self, channel: int, drift: pd.DataFrame) -> None:
        """Shift localizations in a given channel based on drift from a
        .txt file. The drift is recorded in the metadata on saving
        (``Last driftfile``)."""
        with self.undo_step("Apply drift"):
            # a new list, the old one may be shared with linked windows
            self.locs[channel], self.infos[channel] = postprocess.apply_drift(
                self.locs[channel], self.infos[channel], drift=drift
            )
            self._drift[channel] = drift
            self.invalidate_locs_index(channel)
            self.update_scene(resample_locs=True)

    def sync_groups(self) -> None:
        """Remove localizations whose group field is not found in all
        channels."""
        if len(self.locs_paths) < 2:
            return
        with self.undo_step("Synchronize groups"):
            self.locs = lib.sync_groups(self.locs)
            self.update_scene(resample_locs=True)

    def unfold_groups_square(self) -> None:
        """Shifts grouped localizations onto a square grid with a chosen
        number of columns and spacing. Localizations can be grouped, for
        example, by picking (saving picked localizations is not
        necessary) or clustering."""
        if len(self.locs) > 1:
            QtWidgets.QMessageBox.information(
                self,
                "Unfold error",
                "Please load only one channel.",
            )
            return

        # automatically assign the group if picks are present; the
        # localizations change only once the user confirmed
        if "group" not in self.locs[0].columns and len(self._picks):
            locs = self.picked_locs(0, add_group=True)
            locs = pd.concat(locs, ignore_index=True)
            remove_group = True
        elif "group" in self.locs[0].columns:
            locs = self.locs[0]
            remove_group = False
        else:
            QtWidgets.QMessageBox.information(
                self,
                "Unfold error",
                (
                    "Localizations need to be grouped before unfolding."
                    " Alternatively, select circular picks to auto-assign"
                    " groups based on picks."
                ),
            )
            return

        n_square, ok = QtWidgets.QInputDialog.getInt(
            self,
            "Input Dialog",
            "Set number of elements per column:",
            int(np.ceil(np.sqrt(len(np.unique(locs["group"]))))),
            max=len(np.unique(locs["group"])),
        )
        if not ok:
            return
        spacing, ok = QtWidgets.QInputDialog.getInt(
            self,
            "Input Dialog",
            "Set distance between elements (nm):",
            250,
        )
        if not ok:
            return

        # the picks are used up, so they come back with Undo
        with self.undo_step("Unfold groups", picks=True):
            self.locs[0], self.infos[0] = lib.unfold_localizations_square(
                locs,
                self.infos[0],
                n_square=n_square,
                spacing=spacing,
            )
            if remove_group:  # discard groups and reset picks
                self.locs[0].drop(columns="group", inplace=True)
                self._set_picks([], [])
            self.update_scene(resample_locs=True)
        self.fit_in_view()

    def _update_cursor_circle(self, size: float) -> None:
        """Set a circular cursor of the given size.

        Parameters
        ----------
        size : float
            Diameter of the cursor in nm: the pick diameter for circular
            picks, the stroke width for brush picks.
        """
        diameter = int(
            self.width() * size / render.viewport_width(self.viewport)
        )
        # remote desktop crashes sometimes for high diameter
        if diameter < 100:
            pixmap_size = ceil(diameter) + 1
            pixmap = QtGui.QPixmap(pixmap_size, pixmap_size)
            pixmap.fill(QtCore.Qt.GlobalColor.transparent)
            painter = QtGui.QPainter(pixmap)
            painter.setPen(QtGui.QColor("white"))
            if self.window.dataset_dialog.wbackground.isChecked():
                painter.setPen(QtGui.QColor("black"))
            offset = int((pixmap_size - diameter) / 2)
            painter.drawEllipse(offset, offset, diameter, diameter)
            painter.end()
            cursor = QtGui.QCursor(pixmap)
            self.setCursor(cursor)
        else:
            self.unsetCursor()

    def _update_cursor_polygon(self) -> None:
        """Set polygon cursor with a circle for selecting vertices."""
        diameter = POLYGON_POINTER_SIZE
        pixmap_size = ceil(diameter) + 1
        pixmap = QtGui.QPixmap(pixmap_size, pixmap_size)
        pixmap.fill(QtCore.Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(pixmap)
        painter.setPen(QtGui.QColor("white"))
        if self.window.dataset_dialog.wbackground.isChecked():
            painter.setPen(QtGui.QColor("black"))
        offset = int((pixmap_size - diameter) / 2)
        painter.drawEllipse(offset, offset, diameter, diameter)
        painter.end()
        cursor = QtGui.QCursor(pixmap)
        self.setCursor(cursor)

    def _update_cursor_square(self) -> None:
        """Set square cursor according to the side length defined in
        ``ToolsSettingsDialog``."""
        side_length = int(
            self.width()
            * self._pick_size
            / render.viewport_width(self.viewport)
        )
        if side_length < 100:
            pixmap_size = ceil(side_length) + 1
            pixmap = QtGui.QPixmap(pixmap_size, pixmap_size)
            pixmap.fill(QtCore.Qt.GlobalColor.transparent)
            painter = QtGui.QPainter(pixmap)
            painter.setPen(QtGui.QColor("white"))
            if self.window.dataset_dialog.wbackground.isChecked():
                painter.setPen(QtGui.QColor("black"))
            offset = int((pixmap_size - side_length) / 2)
            painter.drawRect(offset, offset, side_length, side_length)
            painter.end()
            cursor = QtGui.QCursor(pixmap)
            self.setCursor(cursor)
        else:
            self.unsetCursor()

    def _update_cursor_pick(self) -> None:
        """Set the cursor for the currently active pick shape."""
        if self._pick_shape == "Circle":  # circle
            self._update_cursor_circle(self._pick_size)
        elif self._pick_shape == "Rectangle":
            self.unsetCursor()
        elif self._pick_shape == "Polygon":
            self._update_cursor_polygon()
        elif self._pick_shape == "Square":
            self._update_cursor_square()
        elif self._pick_shape == "Box":
            # the box has no size until it is dragged out, so the
            # cursor marks the corner rather than the pick
            self.setCursor(QtCore.Qt.CursorShape.CrossCursor)
        elif self._pick_shape == "Brush":
            # the cursor is the brush tip, i.e., the width the next
            # stroke will be painted with
            self._update_cursor_circle(self._brush_width)
        else:
            self.unsetCursor()

    def update_cursor(self) -> None:
        """Change cursor according to self._mode."""
        if self._mode == "Zoom":
            self.unsetCursor()  # normal cursor
        elif self._mode == "Measure":
            if self._measure_following:
                # hide the OS cursor; the drawn cross marks the position
                self.setCursor(QtCore.Qt.CursorShape.BlankCursor)
            else:
                # selection frozen, show the normal cursor again
                self.unsetCursor()
        elif self._mode == "Pick":
            self._update_cursor_pick()
        elif self._mode == "Move":
            if not self._move_channels:
                self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
            else:
                self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)

    @check_pick
    def update_pick_info_long(self) -> None:
        """Evaluate pick statistics in ``InfoDialog``."""
        channel = self.get_channel("Calculate pick info")
        if channel is None:
            return
        pick_kwargs = self._picked_locs_kwargs(channel)
        info = self.infos[channel]
        max_dark_time = self.window.info_dialog.max_dark_time.value()
        is_3d = "z" in self.locs[channel].columns

        def compute(progress: lib.TaskProgress) -> tuple:
            picked_locs = postprocess.picked_locs(
                **pick_kwargs, progress=progress
            )
            stats = postprocess.evaluate_picks(
                picked_locs=picked_locs,
                info=info,
                max_dark_time=max_dark_time,
                progress=progress,
            )
            new_locs = stats[-1]
            lib.start_phase(progress, "Fitting kinetics", 0)
            fit_result_len = lib.fit_cum_exp(new_locs["len"].to_numpy())
            fit_result_dark = lib.fit_cum_exp(new_locs["dark"].to_numpy())
            dye = postprocess.dye_performance(
                picked_locs,
                info,
                max_dark_time=max_dark_time,
                progress=progress,
            )
            return stats, fit_result_len, fit_result_dark, dye

        lib.run_task(
            compute,
            "Creating localization list",
            self,
            lambda result: self._show_pick_info_long(is_3d, info, *result),
        )

    def _show_pick_info_long(
        self,
        is_3d: bool,
        info: list[dict],
        stats: tuple,
        fit_result_len: dict,
        fit_result_dark: dict,
        dye: dict,
    ) -> None:
        """Display pick statistics computed by
        ``update_pick_info_long`` for localizations with the metadata
        ``info``; ``dye`` is the result of
        ``postprocess.dye_performance``."""
        N, n_events, rmsd, rmsd_z, length, dark, new_locs = stats
        info_dialog = self.window.info_dialog
        # mean and std number of locs per pick
        info_dialog.n_localizations_mean.setText(f"{np.nanmean(N):.2f}")
        info_dialog.n_localizations_std.setText(f"{np.nanstd(N):.2f}")
        # mean and std number of events per pick
        info_dialog.n_events_mean.setText(f"{np.nanmean(n_events):.2f}")
        info_dialog.n_events_std.setText(f"{np.nanstd(n_events):.2f}")
        # mean and std rmsd per pick
        info_dialog.rmsd_mean.setText(f"{np.nanmean(rmsd):.2}")
        info_dialog.rmsd_std.setText(f"{np.nanstd(rmsd):.2}")
        if is_3d:  # mean and std rmsd in z per pick
            info_dialog.rmsd_z_mean.setText(f"{np.nanmean(rmsd_z):.2f}")
            info_dialog.rmsd_z_std.setText(f"{np.nanstd(rmsd_z):.2f}")
        # mean and std bright time
        info_dialog.length_mean.setText(f"{np.nanmean(length):.2f}")
        info_dialog.length_std.setText(f"{np.nanstd(length):.2f}")
        # mean and std dark time
        info_dialog.dark_mean.setText(f"{np.nanmean(dark):.2f}")
        info_dialog.dark_std.setText(f"{np.nanstd(dark):.2f}")
        # dye performance, "-" where it could not be computed
        sbr, damage = dye["sbr"], dye["damage"]
        drop = dye["localization_drop"]
        has_sbr = sbr is not None and np.isfinite(sbr).any()
        info_dialog.sbr_mean.setText(
            f"{np.nanmean(sbr):.2f}" if has_sbr else "-"
        )
        info_dialog.sbr_std.setText(f"{np.nanstd(sbr):.2f}" if has_sbr else "")
        info_dialog.loc_drop.setText(
            "-" if drop is None else f"{100 * drop:.1f}"
        )
        info_dialog.destroyed_sites.setText(
            "-"
            if damage is None
            else f"{100 * damage['fraction_destroyed']:.1f}"
        )
        info_dialog.pick_info = {
            "pooled dark": lib.estimate_kinetic_rate(
                new_locs["dark"].to_numpy()
            ),
            "length": length,
            "dark": dark,
        }
        info_dialog.update_n_units()
        info_dialog.pick_hist_window.plot(
            new_locs,
            fit_result_len,
            fit_result_dark,
            damage=damage,
            picked=None if dye["locs"] is None else (dye["locs"], info),
        )

    def update_pick_info_short(self) -> None:
        """Updates number of picks in Info Dialog."""
        self.window.info_dialog.n_picks.setText(str(len(self._picks)))

    def update_scene(
        self,
        viewport: (
            tuple[tuple[float, float], tuple[float, float]] | None
        ) = None,
        autoscale: bool = False,
        use_cache: bool = False,
        picks_only: bool = False,
        resample_locs: bool = False,
        interactive: bool = False,
    ) -> None:
        """Update the view of rendered localizations as well as cursor.

        Parameters
        ----------
        viewport : tuple, optional
            Viewport to be rendered ``((y_min, x_min), (y_max, x_max))``.
            If None, takes current viewport. Default is None.
        autoscale : bool, optional
            True if optimally adjust contrast. Default is False.
        use_cache : bool, optional
            True if use stored image. Default is False.
        picks_only : bool, optional
            True if only picks and points are to be rendered. Default is
            False.
        resample_locs : bool, optional
            True if ``self.locs`` changed: the cached spatial indices of
            every channel are dropped (see
            ``self.invalidate_locs_index``) before redrawing. Use after
            operations that mutate ``self.locs`` (link, undrift, remove
            pick, etc.). Default is False.
        interactive : bool, optional
            True if the render is a live pan/zoom preview, see
            ``draw_scene``. Default is False.
        """
        # linked windows pass on channels replaced since the last redraw
        self.scene_requested.emit()
        # Clear slicer cache
        self.window.slicer_dialog.slicer_cache = {}
        if self.n_channels:  # a redraw of the picks reads nothing back
            if resample_locs:
                self.invalidate_locs_index()
            # ``self.viewport`` is None until the first draw sets it; fall
            # back to the full FOV so an early resize (locs loaded on a
            # background thread, before the first draw) never passes None
            # to ``draw_scene`` -> ``adjust_viewport_to_view``.
            viewport = viewport or self.viewport or self.full_fov_viewport()
            self.draw_scene(
                viewport,
                autoscale=autoscale,
                use_cache=use_cache,
                picks_only=picks_only,
                interactive=interactive,
            )
            self.update_cursor()

    def update_scene_slicer(
        self,
        viewport: (
            tuple[tuple[float, float], tuple[float, float]] | None
        ) = None,
        autoscale: bool = False,
        use_cache: bool = False,
        picks_only: bool = False,
    ) -> None:
        """Update the view of rendered localizations when they are
        sliced.

        Parameters
        ----------
        viewport : tuple, optional
            Viewport to be rendered ``((y_min, x_min), (y_max, x_max))``.
            If None ``self.viewport`` is taken. Default is None
        autoscale : bool, optional
            True if optimally adjust contrast. Default is False.
        use_cache : bool, optional
            True if use stored image. Default is False.
        picks_only : bool, optional
            True if only picks and points are to be rendered. Default is
            False.
        """
        n_channels = len(self.locs)
        if n_channels:
            # see ``update_scene``: ``self.viewport`` may still be None
            # before the first draw, so fall back to the full FOV.
            viewport = viewport or self.viewport or self.full_fov_viewport()
            self.draw_scene_slicer(
                viewport,
                autoscale=autoscale,
                use_cache=use_cache,
                picks_only=picks_only,
            )
            self.update_cursor()

    def zoom(
        self,
        factor: float,
        cursor_position: tuple[float, float] | None = None,
    ) -> None:
        """Change zoom relatively to factor. If zooms via wheelEvent,
        zooming is centered around cursor's position.

        Parameters
        ----------
        factor : float
            Relative zoom magnitude.
        cursor_position : tuple, optional
            Cursor's position on the screen. If None, zooming is
            centered around viewport's center. Default is None.
        """
        new_viewport = render.zoom_viewport(
            self.viewport, factor, cursor_position
        )
        # wheel ticks repeat rapidly: preview now, refine on idle
        self.update_scene(new_viewport, interactive=True)

    def zoom_in(self) -> None:
        """Zoom in by a constant factor."""
        self.zoom(1 / ZOOM)

    def zoom_out(self) -> None:
        """Zoom out by a constant factor."""
        self.zoom(ZOOM)

    def event(self, event: QtCore.QEvent) -> bool:
        """Pinch-to-zoom on trackpads (macOS native gesture), about the
        fingers' position, like Ctrl + wheel."""
        if event.type() == QtCore.QEvent.Type.NativeGesture and (
            event.gestureType()
            == QtCore.Qt.NativeGestureType.ZoomNativeGesture
        ):
            if len(self.locs):
                scale = 1.0 / (1.0 + event.value())
                position = self.map_to_movie(event.position())
                self.zoom(scale, cursor_position=position)
            return True
        return super().event(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Define what happens when mouse wheel is used.

        Press Ctrl/Command to zoom in/out, by ``WHEEL_ZOOM`` per wheel
        notch (120 eighths of a degree); trackpads report fractions of
        a notch and zoom smoothly.
        """
        modifiers = QtWidgets.QApplication.keyboardModifiers()
        if modifiers == QtCore.Qt.KeyboardModifier.ControlModifier:
            scale = WHEEL_ZOOM ** (-event.angleDelta().y() / 120)
            position = self.map_to_movie(event.position())
            self.zoom(scale, cursor_position=position)

    @property
    def pixelsizes(self) -> list[float]:
        """Camera pixel size (nm) of each channel, from its metadata
        (``Pixelsize``). Coordinates are in nm; the pixel size
        defines the camera grid (field of view, identifications) and
        converts files written before Picasso 1.0."""
        pixelsizes = []
        for info in self.infos:
            pixelsize = lib.get_from_metadata(info, "Pixelsize")
            pixelsizes.append(None if pixelsize is None else float(pixelsize))
        return pixelsizes

    def default_pixelsize(self) -> float:
        """Camera pixel size (nm) offered when a file does not record
        it: the last loaded channel's, else 130 nm."""
        pixelsizes = [_ for _ in self.pixelsizes if _ is not None]
        return pixelsizes[-1] if pixelsizes else 130.0


class Window(QtWidgets.QMainWindow):
    """Main window.

    ...

    Attributes
    ----------
    actions_3d : list
        Specifies actions that are displayed for 3D data only.
    color_vision : str or None
        Color vision deficiency simulated on screen (main and 3D
        window), see ``set_color_vision``; None for normal vision.
    contrast_bar : QWidget
        Holds ``contrast_slider`` and its Auto button below the view;
        shown if ``contrast_slider`` is on in the user settings.
    contrast_slider : DensityContrastSlider
        Slider for the minimum and maximum density, bound to the spin
        boxes of ``display_settings_dlg``.
    data_actions : list of QAction
        Actions of the View, Tools and Postprocess menus, which the
        toolbar may show, enabled once a file is loaded.
    dataset_dialog : DatasetDialog
        Instance of the dialog for multichannel display.
    dialogs : list
        Contains all dialogs that are closed when reseting Render.
    display_settings_dlg : DisplaySettingsDialog
        Instance of the dialog for display settings.
    info_dialog : InfoDialog
        Instance of the dialog storing information about data and picks.
    link_group : render_link.LinkGroup or None
        Group of linked windows this window belongs to, see
        ``picasso.gui.render_link``; None if not linked.
    mask_settings_dialog : MaskSettingsDialog
        Instance of the dialog for masking image.
    menu_bar : QMenuBar
        Menu bar with menus: File, View, Tools, Postprocess.
    menus : list
        Contains View, Tools and Postprocess menus.
    plugins : list
        Contains plugins loaded from picasso/gui/plugins.
    slicer_dialog : SlicerDialog
        Instance of the dialog for slicing 3D data in z axis.
    toolbar : QToolBar
        The most used actions of the menus, see ``toolbars.add_toolbar``.
    tools_actiongroup : QActionGroup
        Tools menu actions (Zoom, Pick, Measure, Move).
    tools_settings_dialog : ToolsSettingsDialog
        Instance of the dialog for customizing picks.
    view : View
        Instance of the class for displaying rendered localizations.
    window_rot : RotationWindow
        Instance of the class for displaying 3D data with rotation.
    """

    DOCS_URL = docs_url("render.html")

    #: linked windows opened from another window; referenced here so
    #: they stay alive while open, also after being unlinked
    _secondary_windows = []

    #: the shortcut triggering File > Undo, None for a click
    _undo_shortcut = None

    def __init__(
        self,
        plugins_loaded: bool = False,
        link_group: render_link.LinkGroup | None = None,
    ) -> None:
        super().__init__()
        self._base_title = ""
        # windows opened as linked windows never close the application
        self._is_secondary = link_group is not None
        self.link_group = None
        self.color_vision = None
        self.initUI(plugins_loaded)
        if link_group is not None:
            link_group.add(self)

    def _build_contrast_bar(self) -> QtWidgets.QWidget:
        """Build the contrast slider shown below the view (if the user
        settings ask for it, see ``apply_contrast_slider_setting``).

        The slider is a second view onto the minimum and maximum density
        of the display settings dialog, like the slider in the dialog;
        the Auto button next to it autoscales the contrast once. Its
        colors follow the image's background, see
        ``style_contrast_bar``.

        Returns
        -------
        contrast_bar : QWidget
            The slider and the Auto button, hidden until
            ``apply_contrast_slider_setting`` runs.
        """
        dialog = self.display_settings_dlg
        self.contrast_slider = lib.DensityContrastSlider(
            dialog.minimum,
            dialog.maximum,
            image=lambda: getattr(self.view, "image", None),
        )
        self.contrast_slider.setToolTip(
            "Drag the minimum and maximum density rendered (localizations"
            " per display pixel)."
        )
        self._contrast_auto_button = QtWidgets.QToolButton()
        auto_button = self._contrast_auto_button
        auto_button.setText("Auto")
        auto_button.setToolTip("Set the contrast automatically.")
        font = auto_button.font()
        font.setPointSizeF(font.pointSizeF() * 0.8)
        auto_button.setFont(font)
        auto_button.setFixedHeight(
            max(15, auto_button.fontMetrics().height() + 2)
        )
        auto_button.clicked.connect(self._autoscale_contrast)
        contrast_bar = QtWidgets.QWidget()
        contrast_bar.setObjectName("contrastBar")
        # paints the background of its style sheet (a plain QWidget
        # does not), see ``style_contrast_bar``
        contrast_bar.setAttribute(
            QtCore.Qt.WidgetAttribute.WA_StyledBackground, True
        )
        layout = QtWidgets.QHBoxLayout(contrast_bar)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(4)
        layout.addWidget(self.contrast_slider)
        layout.addWidget(auto_button)
        contrast_bar.setVisible(False)
        return contrast_bar

    def style_contrast_bar(self, background: np.ndarray | None) -> None:
        """Color the contrast bar like the background of the rendered
        image, so that it continues the image instead of the window.

        The groove, the outline and the text of the Auto button are
        light on a dark background and dark on a light one; the handles
        keep the accent color.

        Parameters
        ----------
        background : np.ndarray or None
            RGB color (uint8) of shape ``(3,)`` of pixels without
            localizations, see ``render.color_range``. None restores the
            colors of the theme, e.g., while nothing is rendered.
        """
        if background is None:
            self._contrast_bar_color = None
            self.contrast_bar.setStyleSheet("")
            self.contrast_slider.setPalette(QtGui.QPalette())
            self._contrast_auto_button.setStyleSheet(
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
        if getattr(self, "_contrast_bar_color", None) == (r, g, b):
            return
        self._contrast_bar_color = (r, g, b)
        # perceived lightness (Rec. 709 luma) decides light or dark text
        light = 0.2126 * r + 0.7152 * g + 0.0722 * b > 127.5
        fg = (0, 0, 0) if light else (255, 255, 255)
        # the groove and the outline: the text color, blended into the
        # background
        mid = tuple(round(0.65 * c + 0.35 * f) for c, f in zip((r, g, b), fg))
        dim = tuple(round(0.8 * c + 0.2 * f) for c, f in zip((r, g, b), fg))
        bg_css = f"rgb({r}, {g}, {b})"
        fg_css = "rgb({}, {}, {})".format(*fg)
        mid_css = "rgb({}, {}, {})".format(*mid)
        self.contrast_bar.setStyleSheet(
            f"#contrastBar {{ background: {bg_css}; }}"
        )
        palette = self.contrast_slider.palette()
        palette.setColor(QtGui.QPalette.ColorRole.Mid, QtGui.QColor(*mid))
        palette.setColor(
            QtGui.QPalette.ColorGroup.Disabled,
            QtGui.QPalette.ColorRole.Midlight,
            QtGui.QColor(*dim),
        )
        self.contrast_slider.setPalette(palette)
        self._contrast_auto_button.setStyleSheet(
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

    def _autoscale_contrast(self) -> None:
        """Re-render with the contrast set automatically."""
        if self.view.locs:
            self.view.update_scene(autoscale=True)

    def apply_contrast_slider_setting(self) -> None:
        """Show or hide the contrast slider below the view, as set by
        ``contrast_slider`` in the user settings (hidden by default)."""
        self.contrast_bar.setVisible(
            lib.contrast_slider_setting("Render", False)
        )

    def setWindowTitle(self, title: str) -> None:
        """Set the window title; linked windows are numbered.

        Parameters
        ----------
        title : str
            Window title without the linked window number.
        """
        self._base_title = title
        if self.link_group is not None:
            title += self.link_group.title_suffix(self)
        super().setWindowTitle(title)

    def initUI(self, plugins_loaded: bool) -> None:
        """Initialize the main window. Build dialogs and menu bar.

        Parameters
        ----------
        plugins_loaded : bool
            If True, plugins have been loaded before.
        """
        # general
        self.setWindowTitle(f"Picasso v{__version__}: Render")
        this_directory = os.path.dirname(os.path.realpath(__file__))
        icon_path = os.path.join(this_directory, "icons", "render.ico")
        icon = QtGui.QIcon(icon_path)
        self.icon = icon
        self.setWindowIcon(icon)
        self.view = View(self)  # displays rendered locs
        self.view.setMinimumSize(1, 1)
        # the contrast slider is added below the view once the display
        # settings dialog, whose spin boxes it is bound to, exists
        central_widget = QtWidgets.QWidget()
        central_layout = QtWidgets.QVBoxLayout(central_widget)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self.view)
        self.setCentralWidget(central_widget)

        # User-defined colormaps, keyed by name, each a list of
        # [position, R, G, B] stops in [0, 1]. Populated from
        # ~/.picasso/settings.yaml in load_user_settings.
        self.custom_colormaps_stops: dict[str, list[list[float]]] = {}

        # set up dialogs
        self.display_settings_dlg = DisplaySettingsDialog(self)
        self.contrast_bar = self._build_contrast_bar()
        # in the colors of the theme until the first render
        self._contrast_bar_color = None
        self.style_contrast_bar(None)
        central_layout.addWidget(self.contrast_bar)
        self.tools_settings_dialog = ToolsSettingsDialog(self)
        self.view._pick_shape = (
            self.tools_settings_dialog.pick_shape.currentText()
        )
        self.tools_settings_dialog.pick_shape.currentIndexChanged.connect(
            self.view.on_pick_shape_changed
        )
        self.mask_settings_dialog = MaskSettingsDialog(self)
        self.slicer_dialog = SlicerDialog(self)
        self.info_dialog = InfoDialog(self)
        self.metadata_dialog = lib.MetadataDialog(self)
        self.dataset_dialog = DatasetDialog(self)
        self.image_overlay_dialog = ImageOverlayDialog(self)
        self.window_rot = RotationWindow(self)
        self.test_clusterer_dialog = TestClustererDialog(self)
        self.user_settings_dialog = lib.UserSettingsDialog(self)
        self.user_settings_dialog.saved.connect(
            self.apply_contrast_slider_setting
        )

        self.dialogs = [
            self.display_settings_dlg,
            self.dataset_dialog,
            self.image_overlay_dialog,
            self.info_dialog,
            self.info_dialog.change_fov,
            self.metadata_dialog,
            self.mask_settings_dialog,
            self.tools_settings_dialog,
            self.slicer_dialog,
            self.window_rot,
            self.test_clusterer_dialog,
            self.user_settings_dialog,
        ]

        # setMenuBar deletes any previously installed bar, so re-running
        # initUI (e.g. on "Remove all localizations") replaces it
        # cleanly instead of appending duplicate menus.
        self.menu_bar = QtWidgets.QMenuBar()
        self.setMenuBar(self.menu_bar)

        # menu bar - File
        file_menu = self.menu_bar.addMenu("File")
        open_action = file_menu.addAction("Open...")
        open_action.setShortcut(QtGui.QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.open_file_dialog)
        open_rot_action = file_menu.addAction("Open rotated localizations...")
        open_rot_action.setShortcut("Ctrl+Shift+O")
        open_rot_action.triggered.connect(self.open_rotated_locs)
        save_action = file_menu.addAction("Save localizations...")
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self.save_locs)
        save_picked_action = file_menu.addAction(
            "Save picked localizations..."
        )
        save_picked_action.setShortcut("Ctrl+Shift+S")
        save_picked_action.triggered.connect(self.save_picked_locs)
        save_picked_sep_action = file_menu.addAction(
            "Save picked localizations separately..."
        )
        save_picked_sep_action.triggered.connect(
            self.save_picked_locs_separately
        )
        save_pick_properties_action = file_menu.addAction(
            "Save pick/group properties..."
        )
        save_pick_properties_action.triggered.connect(
            self.save_pick_properties
        )
        save_picks_action = file_menu.addAction("Save pick regions...")
        save_picks_action.triggered.connect(self.save_picks)
        load_picks_action = file_menu.addAction("Load pick regions...")
        load_picks_action.triggered.connect(self.load_picks)

        # enabled while there is a step to undo/redo
        file_menu.addSeparator()
        self.undo_action = file_menu.addAction("Undo")
        self.undo_action.setShortcut(QtGui.QKeySequence.StandardKey.Undo)
        self.undo_action.triggered.connect(self._undo)
        # Ctrl+Z selected the Zoom tool before Picasso 1.0, so pressing it
        # explains the change (explain_ctrl_z) until turned off, also with
        # nothing to undo: then the hidden action below takes the
        # shortcut, which a disabled action leaves free
        self.undo_action.installEventFilter(self)
        if getattr(self, "_ctrl_z_notice_action", None) is not None:
            self.removeAction(self._ctrl_z_notice_action)  # rebuilt UI
            self._ctrl_z_notice_action.deleteLater()
        self._ctrl_z_notice_action = QtGui.QAction("Undo", self)
        self._ctrl_z_notice_action.setShortcut(
            QtGui.QKeySequence.StandardKey.Undo
        )
        self._ctrl_z_notice_action.triggered.connect(
            lambda: self.explain_ctrl_z(None)
        )
        self.addAction(self._ctrl_z_notice_action)
        self.redo_action = file_menu.addAction("Redo")
        self.redo_action.setShortcut(QtGui.QKeySequence.StandardKey.Redo)
        self.redo_action.triggered.connect(self.view.redo)

        file_menu.addSeparator()
        export_current_action = file_menu.addAction("Export current view...")
        export_current_action.setShortcut("Ctrl+E")
        export_current_action.triggered.connect(self.export_current)
        export_complete_action = file_menu.addAction(
            "Export complete image..."
        )
        export_complete_action.setShortcut("Ctrl+Shift+E")
        export_complete_action.triggered.connect(self.export_complete)
        export_kwargs_action = file_menu.addAction("Export view manually...")
        export_kwargs_action.triggered.connect(self.export_kwargs)
        export_grayscale_action = file_menu.addAction(
            "Export channels in grayscale..."
        )
        export_grayscale_action.triggered.connect(self.export_grayscale)

        file_menu.addSeparator()
        export_multi_action = file_menu.addAction("Export localizations...")
        export_multi_action.setIcon(theme.icon("export-csv"))
        export_multi_action.triggered.connect(self.export_multi)
        if IMSWRITER:
            export_ims_action = file_menu.addAction("Export ROI for Imaris...")
            export_ims_action.triggered.connect(self.export_fov_ims)
        file_menu.addSeparator()
        # Ctrl+M is taken by the measure tool
        metadata_action = file_menu.addAction("Show metadata...")
        metadata_action.setIcon(theme.icon("metadata"))
        metadata_action.setShortcut("Ctrl+Shift+M")
        metadata_action.triggered.connect(self.show_metadata)
        convert_units_action = file_menu.addAction("Convert files to nm...")
        convert_units_action.setToolTip(
            "Convert files written before Picasso 1.0 (camera pixels) to nm."
        )
        convert_units_action.triggered.connect(self.convert_units)

        # sound notification submenu
        file_menu.addSeparator()
        lib.add_sound_notifications_menu(file_menu)

        # remove all locs
        file_menu.addSeparator()
        delete_action = file_menu.addAction("Remove all localizations")
        delete_action.setIcon(theme.icon("delete"))
        delete_action.setShortcuts(
            ["Ctrl+Shift+Backspace", "Ctrl+Shift+Delete"]
        )
        delete_action.triggered.connect(self.ask_remove_locs)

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
            lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl(self.DOCS_URL))
        )

        # menu bar - View
        view_menu = self.menu_bar.addMenu("View")
        display_settings_action = view_menu.addAction("Display settings...")
        display_settings_action.setShortcut("Ctrl+D")
        display_settings_action.triggered.connect(
            self.display_settings_dlg.show
        )
        view_menu.addAction(display_settings_action)
        dataset_action = view_menu.addAction("Files...")
        dataset_action.setShortcut("Ctrl+F")
        dataset_action.triggered.connect(self.dataset_dialog.show)
        overlay_action = view_menu.addAction("Overlay image...")
        overlay_action.triggered.connect(self.open_image_overlay)
        self.add_color_vision_menu(view_menu)

        self._add_navigation_actions()

        view_menu.addSeparator()
        fit_in_view_action = view_menu.addAction("Fit image to window")
        fit_in_view_action.setShortcuts(["Ctrl+W", "Home"])
        fit_in_view_action.triggered.connect(self.view.fit_in_view)
        view_menu.addAction(fit_in_view_action)
        save_fov_action = view_menu.addAction("Save FOV...")
        save_fov_action.setShortcut("Ctrl+Shift+B")
        save_fov_action.setToolTip(
            "Save the current field of view as a .txt file (nm)"
        )
        save_fov_action.triggered.connect(self.save_fov)
        load_fov_action = view_menu.addAction("Load FOV...")
        load_fov_action.setShortcut("Ctrl+B")
        load_fov_action.setToolTip("Load a field of view from a .txt file")
        load_fov_action.triggered.connect(self.info_dialog.change_fov.load_fov)

        view_menu.addSeparator()
        info_action = view_menu.addAction("Show info...")
        info_action.setShortcut("Ctrl+I")
        info_action.triggered.connect(self.info_dialog.show)
        view_menu.addAction(info_action)
        slicer_action = view_menu.addAction("Slice...")
        slicer_action.setIcon(theme.icon("slice"))
        slicer_action.triggered.connect(self.slicer_dialog.initialize)
        rot_win_action = view_menu.addAction("3D view")
        rot_win_action.setShortcut("Ctrl+Shift+R")
        rot_win_action.setToolTip(
            "Open the 3D view of the single selected pick, or of the "
            "current field of view when no pick is selected"
        )
        rot_win_action.triggered.connect(self.open_3d_view)
        view_menu.addSeparator()
        linked_window_action = view_menu.addAction("New linked window...")
        linked_window_action.setIcon(theme.icon("link"))
        linked_window_action.setToolTip(
            "Open another Render window with its own channels that zooms,\n"
            "pans, etc. together with this one (see Link settings)"
        )
        linked_window_action.triggered.connect(self.open_linked_window)
        link_settings_action = view_menu.addAction("Link settings...")
        link_settings_action.setToolTip(
            "Choose the attributes shared by the linked windows"
        )
        link_settings_action.triggered.connect(self.show_link_settings)

        # menu bar - Tools
        tools_menu = self.menu_bar.addMenu("Tools")
        tools_actiongroup = QtGui.QActionGroup(self.menu_bar)
        zoom_tool_action = tools_actiongroup.addAction(
            QtGui.QAction("Zoom", tools_menu, checkable=True)
        )
        # the tools have plain keys, like W/A/S/D for moving (Ctrl+Z is
        # File > Undo); the others keep their older Ctrl shortcuts
        zoom_tool_action.setShortcut("Z")
        tools_menu.addAction(zoom_tool_action)
        zoom_tool_action.setChecked(True)
        pick_tool_action = tools_actiongroup.addAction(
            QtGui.QAction("Pick", tools_menu, checkable=True)
        )
        pick_tool_action.setShortcuts(["P", "Ctrl+P"])
        tools_menu.addAction(pick_tool_action)
        measure_tool_action = tools_actiongroup.addAction(
            QtGui.QAction("Measure", tools_menu, checkable=True)
        )
        measure_tool_action.setShortcuts(["M", "Ctrl+M"])
        tools_menu.addAction(measure_tool_action)
        move_tool_action = tools_actiongroup.addAction(
            QtGui.QAction("Move", tools_menu, checkable=True)
        )
        move_tool_action.setShortcuts(["G", "Ctrl+G"])
        move_tool_action.setToolTip(
            "Drag the localizations of the channel selected in the Tools\n"
            "settings (Ctrl+T) to change their x and y coordinates."
        )
        tools_menu.addAction(move_tool_action)
        tools_actiongroup.triggered.connect(self.view.set_mode)
        self.tools_actiongroup = tools_actiongroup

        tools_menu.addSeparator()
        tools_settings_action = tools_menu.addAction("Tools settings...")
        tools_settings_action.setShortcut("Ctrl+T")
        tools_settings_action.triggered.connect(
            self.tools_settings_dialog.show
        )

        pick_similar_action = tools_menu.addAction("Pick similar")
        pick_similar_action.setIcon(theme.icon("pick-similar"))
        pick_similar_action.setShortcut("Ctrl+Shift+P")
        pick_similar_action.triggered.connect(self.view.pick_similar)

        pick_candidates_action = tools_menu.addAction(
            f"{PickCandidatesWindow.TITLE}..."
        )
        pick_candidates_action.setToolTip(
            "Pick similar structures without seed picks: by ranges of the\n"
            "number of localizations and RMSD of the candidate picks."
        )
        pick_candidates_action.triggered.connect(self.view.pick_by_n_locs_rmsd)

        clear_picks_action = tools_menu.addAction("Clear picks")
        clear_picks_action.triggered.connect(self.view.clear_picks)
        clear_picks_action.setShortcut("Ctrl+C")

        clear_measure_action = tools_menu.addAction("Clear measurements")
        clear_measure_action.triggered.connect(self.view.remove_points)
        clear_measure_action.setShortcut("Ctrl+Shift+C")

        remove_locs_picks_action = tools_menu.addAction(
            "Remove localizations in picks"
        )
        remove_locs_picks_action.triggered.connect(
            self.view.remove_picked_locs
        )

        move_to_pick_action = tools_menu.addAction("Move to pick...")
        move_to_pick_action.triggered.connect(self.view.move_to_pick)

        pick_fiducials_action = tools_menu.addAction("Pick fiducials")
        pick_fiducials_action.setIcon(theme.icon("fiducials"))
        pick_fiducials_action.triggered.connect(self.view.pick_fiducials)

        profile_action = tools_menu.addAction("Plot pick profile")
        profile_action.setIcon(theme.icon("profile"))
        profile_action.triggered.connect(self.view.plot_profile)

        tools_menu.addSeparator()
        show_trace_action = tools_menu.addAction("Show trace")
        show_trace_action.setIcon(theme.icon("trace"))
        show_trace_action.setShortcut("Ctrl+R")
        show_trace_action.triggered.connect(self.view.show_trace)

        tools_menu.addSeparator()
        select_traces_action = tools_menu.addAction("Select picks (trace)...")
        select_traces_action.triggered.connect(self.view.select_traces)

        plotpick_action = tools_menu.addAction("Select picks (XY scatter)...")
        plotpick_action.triggered.connect(self.view.show_pick)
        plotpick3d_action = tools_menu.addAction(
            "Select picks (XYZ scatter)..."
        )
        plotpick3d_action.triggered.connect(self.view.show_pick_3d)
        plotpick3d_iso_action = tools_menu.addAction(
            "Select picks (XYZ scatter, 4 panels)..."
        )
        plotpick3d_iso_action.triggered.connect(self.view.show_pick_3d_iso)

        filter_picks_action = tools_menu.addAction("Filter picks by count...")
        filter_picks_action.setIcon(theme.icon("filter"))
        filter_picks_action.setToolTip(
            "Keep the picks whose number of localizations is in a range."
        )
        filter_picks_action.triggered.connect(self.view.filter_picks)

        pickadd_action = tools_menu.addAction("Subtract pick regions...")
        pickadd_action.triggered.connect(self.subtract_picks)

        tools_menu.addSeparator()
        cluster_action = tools_menu.addAction("Cluster in pick (k-means)...")
        cluster_action.triggered.connect(self.view.analyze_cluster)

        tools_menu.addSeparator()
        mask_action = tools_menu.addAction("Mask image...")
        mask_action.setIcon(theme.icon("mask"))
        mask_action.triggered.connect(self.mask_settings_dialog.init_dialog)

        # menu bar - Postprocess
        postprocess_menu = self.menu_bar.addMenu("Postprocess")

        undrift_aim_action = postprocess_menu.addAction("Undrift by AIM...")
        undrift_aim_action.setIcon(theme.icon("undrift"))
        undrift_aim_action.setShortcut("Ctrl+U")
        undrift_aim_action.triggered.connect(self.view.undrift_aim)
        undrift_from_picked_action = postprocess_menu.addAction(
            "Undrift from picked"
        )
        undrift_from_picked_action.setShortcut("Ctrl+Shift+U")
        undrift_from_picked_action.triggered.connect(
            self.view.undrift_from_picked
        )
        undrift_from_picked2d_action = postprocess_menu.addAction(
            "Undrift from picked (2D)"
        )
        undrift_from_picked2d_action.triggered.connect(
            self.view.undrift_from_picked2d
        )
        undrift_action = postprocess_menu.addAction("Undrift by RCC...")
        undrift_action.triggered.connect(self.view.undrift_rcc)
        show_drift_action = postprocess_menu.addAction("Show drift")
        show_drift_action.setIcon(theme.icon("profile"))
        show_drift_action.triggered.connect(self.view.show_drift)
        apply_drift_action = postprocess_menu.addAction(
            "Apply drift from an external file..."
        )
        apply_drift_action.setIcon(theme.icon("undrift"))
        apply_drift_action.triggered.connect(self.view.apply_drift)

        postprocess_menu.addSeparator()
        columns_action = postprocess_menu.addAction("Remove columns...")
        columns_action.triggered.connect(self.remove_columns)
        sync_group_action = postprocess_menu.addAction(
            "Synchronize groups across channels"
        )
        sync_group_action.triggered.connect(self.view.sync_groups)
        unfold_action_square = postprocess_menu.addAction(
            "Unfold groups/picks (square grid)..."
        )
        unfold_action_square.triggered.connect(self.view.unfold_groups_square)

        postprocess_menu.addSeparator()
        link_action = postprocess_menu.addAction(
            "Link localizations (binding events)..."
        )
        link_action.setIcon(theme.icon("merge"))
        link_action.triggered.connect(self.view.link)
        event_cores_action = postprocess_menu.addAction(
            "Select central frames localizations..."
        )
        event_cores_action.triggered.connect(
            self.view.select_binding_event_cores
        )
        align_action = postprocess_menu.addAction("Align channels...")
        align_action.setIcon(theme.icon("align"))
        align_action.triggered.connect(self.view.align_channels)
        stitch_action = postprocess_menu.addAction("Stitch tiles...")
        stitch_action.triggered.connect(self.view.stitch)
        combine_action = postprocess_menu.addAction(
            "Combine localizations in picks"
        )
        combine_action.triggered.connect(self.view.combine)

        postprocess_menu.addSeparator()
        apply_action = postprocess_menu.addAction(
            "Apply expression to localizations..."
        )
        apply_action.setShortcut("Ctrl+A")
        apply_action.triggered.connect(self.open_apply_dialog)

        postprocess_menu.addSeparator()
        clustering_menu = postprocess_menu.addMenu("Clustering")
        clustering_menu.setIcon(theme.icon("clustering"))
        dbscan_action = clustering_menu.addAction("DBSCAN...")
        dbscan_action.triggered.connect(self.view.dbscan)
        hdbscan_action = clustering_menu.addAction("HDBSCAN...")
        hdbscan_action.triggered.connect(self.view.hdbscan)
        clusterer_action = clustering_menu.addAction("SMLM clusterer...")
        clusterer_action.triggered.connect(self.view.smlm_clusterer)
        test_cluster_action = clustering_menu.addAction("Test clustering...")
        test_cluster_action.triggered.connect(self.test_clusterer_dialog.show)
        spt_menu = postprocess_menu.addMenu("Single-particle tracking")
        track_action = spt_menu.addAction("Track particles...")
        track_action.triggered.connect(lambda: self.view.spt.track())
        analyze_tracks_action = spt_menu.addAction(
            "Analyze tracks (MSD, jump distances)..."
        )
        analyze_tracks_action.triggered.connect(
            lambda: self.view.spt.analyze()
        )

        postprocess_menu.addSeparator()
        nn_action = postprocess_menu.addAction(
            "Calculate nearest neighbor distances..."
        )
        nn_action.triggered.connect(self.view.nearest_neighbor)
        cbc_action = postprocess_menu.addAction(
            "Coordinate-based colocalization (CBC)..."
        )
        cbc_action.triggered.connect(self.view.cbc)

        postprocess_menu.addSeparator()
        resi_action = postprocess_menu.addAction("RESI...")
        resi_action.triggered.connect(self.open_resi_dialog)
        g5m_action = postprocess_menu.addAction("Molecular mapping (G5M)...")
        g5m_action.triggered.connect(self.view.g5m)
        spatial_menu = postprocess_menu.addMenu("Spatial statistics")
        ripley_h_action = spatial_menu.addAction("Ripley's H function...")
        ripley_h_action.setToolTip(
            "Whether the localizations are clustered, randomly"
            " distributed or dispersed, and on which length scales."
        )
        ripley_h_action.triggered.connect(
            lambda: self.view.spatial_statistic("ripley_h")
        )
        rdf_action = spatial_menu.addAction(
            "Radial distribution function (RDF)..."
        )
        rdf_action.setToolTip(
            "Density of neighbors at each distance from a localization,"
            " relative to the mean density."
        )
        rdf_action.triggered.connect(
            lambda: self.view.spatial_statistic("rdf")
        )
        nnd_action = spatial_menu.addAction(
            "Nearest neighbor distances (all channels)..."
        )
        nnd_action.setToolTip(
            "Distributions of the 1st nearest neighbor distances within"
            " and between channels, compared with random simulations."
        )
        nnd_action.triggered.connect(
            lambda: self.view.spatial_statistic("nnd")
        )
        knn_action = spatial_menu.addAction(
            "Density from k nearest neighbors..."
        )
        knn_action.setToolTip(
            "Density fitted to the distances to the k nearest neighbors,"
            " and whether the molecules are randomly distributed."
        )
        knn_action.triggered.connect(
            lambda: self.view.spatial_statistic("knn")
        )

        self.load_user_settings()
        # the Render keys the settings file does not name yet are
        # written with their defaults (as the other Picasso settings
        # are), and an unreadable settings file is reported once
        render.backend.persist_render_defaults()
        lib_qt.notify_settings_load_error(self)

        # Define 3D entries
        self.actions_3d = [
            plotpick3d_action,
            plotpick3d_iso_action,
            slicer_action,
            undrift_from_picked2d_action,
            rot_win_action,
        ]

        # set them invisible; if 3D is loaded later, they can be used
        for action in self.actions_3d:
            action.setVisible(False)

        # Plugins menu. On the first initialization (plugins_loaded=False)
        # it is left empty here and populated by __main__, which discovers
        # and loads the plugins. When the menu bar is rebuilt later
        # (plugins_loaded=True, e.g. "Remove all localizations"), the
        # already-loaded plugins and the standard plugin actions are
        # restored so the menu matches startup.
        self.plugin_menu = self.menu_bar.addMenu("Plugins")
        if plugins_loaded:
            from .plugins_loader import (
                add_plugins_menu_actions,
                execute_plugins,
            )

            execute_plugins(self)
            add_plugins_menu_actions(self, "render")

        # toolbar of the most used actions, shared with the menus
        if getattr(self, "toolbar", None) is not None:  # rebuilt UI
            self.removeToolBar(self.toolbar)
            self.toolbar.deleteLater()
        self.toolbar = toolbars.add_toolbar(
            self,
            "Render toolbar",
            [
                (open_action, "open", "Open"),
                (save_action, "save", "Save"),
                (save_picked_action, "save-picked", "Save picked"),
                (export_current_action, "export-view", "Export view"),
                None,
                (self.undo_action, "undo"),
                (self.redo_action, "redo"),
                None,
                (zoom_tool_action, "tool-zoom"),
                (pick_tool_action, "tool-pick"),
                (measure_tool_action, "tool-measure"),
                (move_tool_action, "tool-move"),
                (tools_settings_action, "tools-settings", "Tools settings"),
                None,
                (fit_in_view_action, "fit-view", "Fit view"),
                (display_settings_action, "display-settings", "Display"),
                (dataset_action, "files", "Files"),
                (info_action, "info", "Info"),
                (rot_win_action, "view-3d", "3D view"),
            ],
        )
        # actions of the View, Tools and Postprocess menus, which the
        # toolbar may show; disabled with their menus until a file is
        # loaded (a disabled menu does not disable its actions)
        self.data_actions = [
            action
            for menu in (view_menu, tools_menu, postprocess_menu)
            for action in toolbars.leaf_actions(menu)
        ]

        # De-select all menus until file is loaded
        self.menus = [
            file_menu,
            view_menu,
            tools_menu,
            postprocess_menu,
            self.plugin_menu,
        ]
        for menu in self.menus[1:]:
            menu.setDisabled(True)
        for action in self.data_actions:
            action.setEnabled(False)
        # the user's shortcuts, also of a rebuilt UI; updates the undo
        # actions, see shortcuts_applied
        shortcuts.install(self, "Render")

        self._plugins_loaded = plugins_loaded
        # reconnect the rebuilt view and dialogs (``remove_locs``)
        if self.link_group is not None:
            self.link_group.attach(self)

    def _add_navigation_actions(self) -> None:
        """Add the shortcuts of moving and zooming, which are not in the
        menu (the mouse does them) but work in the whole window. A
        rebuilt UI replaces them, as two actions with one shortcut block
        each other."""
        for action in getattr(self, "_navigation_actions", []):
            self.removeAction(action)
            action.deleteLater()
        self._navigation_actions = []
        for text, keys, slot in (
            ("Move left", ["Left", "A"], self.view.to_left),
            ("Move right", ["Right", "D"], self.view.to_right),
            ("Move up", ["Up", "W"], self.view.to_up),
            ("Move down", ["Down", "S"], self.view.to_down),
            ("Zoom in", ["Ctrl++", "Ctrl+="], self.view.zoom_in),
            ("Zoom out", ["Ctrl+-"], self.view.zoom_out),
        ):
            action = QtGui.QAction(text, self)
            action.setShortcuts(keys)
            action.triggered.connect(slot)
            self.addAction(shortcuts.register(action, text))
            self._navigation_actions.append(action)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Update user settings and close all dialogs. A linked window
        opened from another window closes only itself."""
        # destroying a running QThread aborts the process
        self.view.stop_load()
        self.view.stop_render_worker()
        self.window_rot.view_rot.stop_render_worker()
        if self._is_secondary:
            for dialog in self.dialogs:
                dialog.close()
            self.window_rot.close()
            if self.link_group is not None:
                self.link_group.remove(self, detach_data=False)
            if self in Window._secondary_windows:
                Window._secondary_windows.remove(self)
            toolbars.clear_toolbars(self)
            self.deleteLater()
            event.accept()
            return
        settings = io.load_user_settings()
        current_colormap = self.display_settings_dlg.colormap.currentText()
        if current_colormap == "Custom":
            try:  # change colormap to the one saved the last time
                current_colormap = settings["Render"]["Colormap"]
            except Exception:  # otherwise, save magma
                current_colormap = "magma"
        settings["Render"]["Colormap"] = current_colormap
        settings["Render"]["Colormap Property"] = (
            self.display_settings_dlg.colormap_prop.currentText()
        )
        if self.view.locs_paths != []:
            settings["Render"]["PWD"] = os.path.dirname(
                self.view.locs_paths[0]
            )
        settings["Render"]["CustomColormaps"] = {
            name: [list(stop) for stop in stops]
            for name, stops in self.custom_colormaps_stops.items()
        }
        settings["Render"]["ToolStyles"] = (
            self.tools_settings_dialog.overlay_style_settings()
        )
        settings["Render"]["Grid"] = (
            self.display_settings_dlg.grid_box.settings()
        )
        settings["Render"]["Grid3D"] = (
            self.window_rot.display_settings_dlg.grid_box.settings()
        )
        settings["Render"]["ScaleBar"] = (
            self.display_settings_dlg.scalebar_groupbox.settings(
                include_length=False
            )
        )
        settings["Render"]["ScaleBar3D"] = (
            self.window_rot.display_settings_dlg.scalebar_groupbox.settings(
                include_length=False
            )
        )
        settings["Render"]["Tracks"] = (
            self.display_settings_dlg.tracks_box.settings()
        )
        io.save_user_settings(settings)
        QtWidgets.QApplication.instance().closeAllWindows()

    def export_current(self) -> None:
        """Export current view image."""
        if self.no_locs_warning("Export current view"):
            return
        try:
            # get the index of the first checked (displayed) channel
            checked_channels = [
                _.isChecked() for _ in self.dataset_dialog.checks
            ]
            # the first channel if none is shown
            idx = checked_channels.index(True) if any(checked_channels) else 0
            base, ext = os.path.splitext(self.view.locs_paths[idx])
        except AttributeError:
            return
        scalebar = self.display_settings_dlg.scalebar_groupbox.isChecked()
        out_path = base + "_view.png"
        check_ext = [".yaml"]
        if not scalebar:
            check_ext.append("_scalebar.png")
        if self.display_settings_dlg.render_check.isChecked():
            check_ext.append(COLORBAR_SUFFIX + io.colorbar_export_format())
        path, ext = lib.get_save_filename_ext_dialog(
            self,
            "Save image",
            out_path,
            filter="*.png;;*.tif;;*.pdf;;*.svg",
            check_ext=check_ext,
        )
        if path:
            dpi = None
            if path.endswith(".pdf"):
                dpi, ok = QtWidgets.QInputDialog.getInt(
                    self,
                    "DPI for PDF export",
                    "Enter DPI for PDF export",
                    value=96,
                    min=1,
                )
                if not ok:
                    return
            if getattr(self.view, "qimage", None) is None:
                self.view.update_scene()  # nothing drawn yet
            # exported with the text sizes they always had, not those of
            # the windows: compose the view again for the export
            with theme.unscaled_text():
                self.view._compose_visible()
                self._export_current_images(path, scalebar, dpi)
            self.view._compose_visible()
            self.view.save_property_colorbar(path)
            self.export_current_info(path)
        self.view.setMinimumSize(1, 1)

    def _export_current_images(
        self, path: str, scalebar: bool, dpi: int | None
    ) -> None:
        """Save the current view to ``path`` and, without a scale bar
        shown, a copy with a scale bar (see ``export_current``)."""
        if not scalebar:
            self.view.set_optimal_scalebar(force=True, silent=True)
            # a copy: the view's image stays without the scale bar
            qimage_scale = self.view.draw_scalebar(
                self.view.qimage.copy(), force=True
            )
            new_path, ext = os.path.splitext(path)
            new_path = new_path + "_scalebar" + ext
            if path.endswith(".pdf"):
                render.export_qimage_to_pdf(qimage_scale, new_path, dpi=dpi)
            else:
                qimage_scale.save(new_path)
        self.save_qimage_to_path(path, self.view.qimage, dpi=dpi)

    def save_qimage_to_path(
        self,
        path: str,
        qimage: QtGui.QImage,
        dpi: int | None = None,
    ) -> None:
        if path.endswith(".pdf"):
            render.export_qimage_to_pdf(qimage, path, dpi=dpi)
        elif path.endswith(".svg"):
            render.export_qimage_to_svg(qimage, path)
        else:
            qimage.save(path)

    def export_current_info(
        self,
        path: str,
        viewport: (
            tuple[tuple[float, float], tuple[float, float]] | None
        ) = None,
        disp_px_size: float | None = None,
        min_blur_width: float | None = None,
        blur_method: str | None = None,
    ) -> None:
        """Export information about the current file in .yaml format.
        See ``self.export_current`` and ``self.export_kwargs``.

        Parameters
        ----------
        path : str
            Path for saving the original image with .png or .tif
            extension. If None, info is returned and is not saved.
        viewport : tuple, optional
            Viewport to be rendered ``((y_min, x_min),
            (y_max, x_max))``. If None, takes current viewport. Default
            is None.
        disp_px_size : float, optional
            Display pixel size in nm. If None, the value from Display
            Settings Dialog is taken. Default is None.
        min_blur_width : float, optional
            Minimum blur width in nm. If None, the value from Display
            Settings Dialog is taken. Default is None.
        blur_method : str, optional
            Blur method to be used. If None, the method selected in
            Display Settings Dialog is taken. Default is None.

        Returns
        -------
        info : list of dicts or None
            The metadata that would be written; returned instead of saved
            when ``path`` is None.
        """
        if viewport is None:
            fov_info = [
                self.info_dialog.change_fov.x_box.value(),
                self.info_dialog.change_fov.y_box.value(),
                self.info_dialog.change_fov.w_box.value(),
                self.info_dialog.change_fov.h_box.value(),
            ]
        else:
            fov_info = [
                viewport[0][1],
                viewport[0][0],
                viewport[1][1] - viewport[0][1],
                viewport[1][0] - viewport[0][0],
            ]
        d = self.display_settings_dlg
        colors = [_.currentText() for _ in self.dataset_dialog.colorselection]
        info = {
            io.FORMAT_VERSION_ATTR: io.FORMAT_VERSION,
            FOV_KEY: [float(_) for _ in fov_info],
            ZOOM_KEY: (1 / self.view.display_pixels_per_viewport_pixels()),
            "Display pixel size (nm)": (
                d.disp_px_size.value()
                if disp_px_size is None
                else disp_px_size
            ),
            "Min. density": d.minimum.value(),
            "Max. density": d.maximum.value(),
            "Colormap": d.colormap.currentText(),
            "Blur method": (
                d.blur_methods[d.blur_buttongroup.checkedButton()]
                if blur_method is None
                else blur_method
            ),
            "Scale bar length (nm)": d.scalebar.value(),
            "Localizations loaded": self.view.locs_paths,
            "Colors": colors,
            **self.dataset_dialog.export_channel_contrast(),
            "Min. blur (nm)": (
                d.min_blur_width.value()
                if min_blur_width is None
                else min_blur_width
            ),
        }
        if d.render_check.isChecked():  # rendering by property
            info["Render property"] = d.parameter.currentText()
            info["Render property min."] = d.minimum_render.value()
            info["Render property max."] = d.maximum_render.value()
            info["Render property colors"] = d.color_step.value()
            info["Colormap property"] = d.colormap_prop.currentText()
        info.update(self.image_overlay_dialog.export_info())
        info.update(self.display_settings_dlg.grid_box.export_info())
        if path is not None:
            path, ext = os.path.splitext(path)
            path = path + ".yaml"
            io.save_info(path, [info])
        else:
            return info

    def export_complete(self) -> None:
        """Export the whole field of view as an image."""
        if self.no_locs_warning("Export complete image"):
            return
        try:
            base, ext = os.path.splitext(self.view.locs_paths[0])
        except AttributeError:
            return
        out_path = base + ".png"
        check_ext = [".yaml"]
        if self.display_settings_dlg.render_check.isChecked():
            check_ext.append(COLORBAR_SUFFIX + io.colorbar_export_format())
        path, ext = lib.get_save_filename_ext_dialog(
            self,
            "Save image",
            out_path,
            filter="*.png;;*.tif;;*.pdf",
            check_ext=check_ext,
        )
        if path:
            movie_height, movie_width = self.view.movie_size()
            viewport = [(0, 0), (movie_height, movie_width)]
            qimage = self.view.render_scene(cache=False, viewport=viewport)
            qimage = self.image_overlay_dialog.draw(qimage, viewport)
            qimage = self.view.draw_grid(qimage, viewport)
            qimage = self.view.spt.draw_tracks(qimage, viewport)
            dpi = None
            if path.endswith(".pdf"):
                dpi, ok = QtWidgets.QInputDialog.getInt(
                    self,
                    "DPI for PDF export",
                    "Enter DPI for PDF export",
                    value=96,
                    min=1,
                )
                if not ok:
                    return
            self.save_qimage_to_path(path, qimage, dpi=dpi)
            self.view.save_property_colorbar(path)
            self.export_current_info(path)

    def export_kwargs(self) -> None:
        """Exports a FOV given GUI-independent kwargs."""
        if self.no_locs_warning("Export view manually"):
            return
        kwargs, ok = ExportKwargsDialog.getParams(self)
        if not ok:
            return

        try:
            base, ext = os.path.splitext(self.view.locs_paths[0])
        except AttributeError:
            return
        out_path = base + "_view.png"
        check_ext = [".yaml"]
        if self.display_settings_dlg.render_check.isChecked():
            check_ext.append(COLORBAR_SUFFIX + io.colorbar_export_format())
        path, ext = lib.get_save_filename_ext_dialog(
            self,
            "Save image",
            out_path,
            filter="*.png;;*.tif;;*.pdf;;*.svg",
            check_ext=check_ext,
        )
        if not path:
            return

        # adjust constast temporarily
        min_spin = self.display_settings_dlg.minimum
        max_spin = self.display_settings_dlg.maximum
        old_min = min_spin.value()
        old_max = max_spin.value()
        old_disp_px_size = self.display_settings_dlg.disp_px_size.value()
        new_min = old_min * (kwargs["disp_px_size"] / old_disp_px_size) ** 2
        new_max = old_max * (kwargs["disp_px_size"] / old_disp_px_size) ** 2
        min_spin.blockSignals(True)
        max_spin.blockSignals(True)
        try:
            min_spin.setValue(new_min)
            max_spin.setValue(new_max)
            self._export_view(path, kwargs)
        finally:  # restore contrast, also when canceled
            min_spin.setValue(old_min)
            max_spin.setValue(old_max)
            min_spin.blockSignals(False)
            max_spin.blockSignals(False)

    def _export_view(self, path: str, kwargs: dict) -> None:
        """Render and save the view described by ``kwargs`` (see
        ``ExportKwargsDialog``) to ``path``, with its metadata and, if
        the scale bar is not shown, a copy with a scale bar."""
        qimage = self.view.render_scene(cache=False, **kwargs)
        qimage = self.image_overlay_dialog.draw(qimage, kwargs["viewport"])
        qimage = self.view.draw_grid(qimage, kwargs["viewport"])
        qimage = self.view.spt.draw_tracks(qimage, kwargs["viewport"])
        dpi = None
        if path.endswith(".pdf"):
            dpi, ok = QtWidgets.QInputDialog.getInt(
                self,
                "DPI for PDF export",
                "Enter DPI for PDF export",
                value=96,
                min=1,
            )
            if not ok:
                return
        self.save_qimage_to_path(path, qimage, dpi=dpi)
        self.view.save_property_colorbar(path)
        self.export_current_info(path, **kwargs)

        # export an extra image with scalebar if necessary
        scalebar_box = self.display_settings_dlg.scalebar_groupbox
        if not scalebar_box.isChecked():
            with theme.unscaled_text():
                qimage_scale = scalebar_box.draw(
                    qimage,
                    kwargs["viewport"],
                    self.dataset_dialog.wbackground.isChecked(),
                    force=True,
                )
            new_path, ext = os.path.splitext(path)
            new_path = new_path + "_scalebar" + ext
            self.save_qimage_to_path(new_path, qimage_scale, dpi=dpi)

    def export_grayscale(self) -> None:
        """Export each channel in grayscale."""
        if self.no_locs_warning("Export channels in grayscale"):
            return
        suffix, ok = QtWidgets.QInputDialog.getText(
            self,
            "Save each channel in grayscale",
            "Enter suffix with extension (.png, .tif, .pdf or .svg)",
            QtWidgets.QLineEdit.EchoMode.Normal,
            "_grayscale.png",
        )
        if ok:
            if not suffix.endswith((".png", ".tif", ".pdf", ".svg")):
                QtWidgets.QMessageBox.warning(
                    self,
                    "Save each channel in grayscale",
                    f"The suffix {suffix!r} does not end with .png, .tif,"
                    " .pdf or .svg.",
                )
                return
            if suffix.endswith(".pdf"):
                dpi, ok = QtWidgets.QInputDialog.getInt(
                    self,
                    "DPI for PDF export",
                    "Enter DPI for PDF export",
                    value=96,
                    min=1,
                )
                if not ok:
                    return
            else:
                dpi = None
            self.view.export_grayscale(suffix, dpi=dpi)

    def export_multi(self):
        """Ask the user to choose a type of export."""
        if self.no_locs_warning("Export localizations"):
            return
        # get channel
        channel = self.view.get_channel_all_seq("Select channel to export")
        if channel is None:
            return

        # get export type
        items = [
            ".txt for ImageJ",
            ".txt for NIS",
            ".xyz for Chimera",
            ".3d for ViSP",
            ".csv for ThunderSTORM",
            ".mat for SMAP",
            ".hdf for PyME",
        ]
        item, ok = QtWidgets.QInputDialog.getItem(
            self, "Select Export", "Formats", items, 0, False
        )
        if not ok or not item:
            return
        # extract extension from item
        ext = item.split()[0]

        # get save file name
        if channel == len(self.view.locs_paths) and item == ".hdf for PyME":
            # PyME stores all channels in one file (probe column)
            self.export_pyme_all_channels()
        elif channel == len(self.view.locs_paths):  # all channels
            base, _ = os.path.splitext(self.view.locs_paths[0])
            suffix, ok = QtWidgets.QInputDialog.getText(
                self,
                "Export all channels",
                "Enter suffix",
                QtWidgets.QLineEdit.EchoMode.Normal,
                f"_export{ext}",
            )
            if not ok or not suffix.endswith(ext):
                return
            for channel in range(len(self.view.locs_paths)):
                base, _ = os.path.splitext(self.view.locs_paths[channel])
                path = base + suffix
                self.export_multi_channel(channel, item, path)
        else:  # single channel
            base, _ = os.path.splitext(self.view.locs_paths[channel])
            path, _ = lib.get_save_filename_ext_dialog(
                self,
                "Export localizations",
                base + f"_export{ext}",
                filter=f"*{ext}",
            )
            if path:
                self.export_multi_channel(channel, item, path)

    def export_multi_channel(self, channel: int, item: str, path: str) -> None:
        """Export localizations for a single channel."""
        locs = self.view.locs[channel]
        info = self.view.infos[channel]
        if item == ".txt for ImageJ":
            io.export_txt_imagej(path, locs, info)
        elif item == ".txt for NIS":
            io.export_txt_nis(path, locs, info)
        elif item == ".xyz for Chimera":
            io.export_xyz_chimera(path, locs, info)
        elif item == ".3d for ViSP":
            io.export_3d_visp(path, locs, info)
        elif item == ".csv for ThunderSTORM":
            io.export_thunderstorm(path, locs, info)
        elif item == ".mat for SMAP":
            io.export_smap(path, locs, info)
        elif item == ".hdf for PyME":
            io.export_pyme(path, locs, info)

    def export_pyme_all_channels(self) -> None:
        """Export all channels as one PyME .hdf file, in which the
        channels are told apart by the ``probe`` column."""
        base, _ = os.path.splitext(self.view.locs_paths[0])
        path, _ = lib.get_save_filename_ext_dialog(
            self,
            "Export localizations",
            base + "_export.hdf",
            filter="*.hdf",
        )
        if not path:
            return
        try:
            io.export_pyme_multi(
                path,
                self.view.locs,
                self.view.infos,
                channel_names=[
                    os.path.basename(p) for p in self.view.locs_paths
                ],
            )
        except ValueError as e:  # e.g., different pixel sizes
            QtWidgets.QMessageBox.warning(self, "Export localizations", str(e))

    def export_fov_ims(self) -> None:  # noqa: C901
        """Export current FOV to .ims."""
        if self.no_locs_warning("Export ROI for Imaris"):
            return
        n_channels = len(self.view.locs_paths)
        checked = [
            self.dataset_dialog.checks[channel].isChecked()
            for channel in range(n_channels)
        ]
        # refuse before the file is asked for (and an old one removed)
        has_zs = {
            "z" in self.view.locs[channel].columns
            for channel in range(n_channels)
            if checked[channel]
        }
        if not has_zs:
            QtWidgets.QMessageBox.information(
                self,
                "Export ROI for Imaris",
                "Show at least one channel to export.",
            )
            return
        if len(has_zs) > 1:
            QtWidgets.QMessageBox.warning(
                self,
                "Export ROI for Imaris",
                "Cannot export localizations with and without z together.",
            )
            return
        base, ext = os.path.splitext(self.view.locs_paths[0])
        out_path = base + ".ims"

        path, ext = lib.get_save_filename_ext_dialog(
            self, "Export FOV as ims", out_path, filter="*.ims"
        )

        channel_base, ext_ = os.path.splitext(path)

        if os.path.isfile(path):
            os.remove(path)

        if path:
            viewport = self.view.viewport  # nm
            disp_px_size = self.display_settings_dlg.disp_px_size.value()
            oversampling = 1 / disp_px_size  # rendered pixels per nm
            maximum = self.display_settings_dlg.maximum.value()
            colors = self.view.read_colors()

            def export():  # noqa: C901
                (y_min, x_min), (y_max, x_max) = viewport

                z_mins = []
                z_maxs = []
                to_render = []

                has_z = True

                for channel in range(n_channels):
                    if checked[channel]:
                        locs = self.view.locs[channel]

                        in_view = (
                            (locs["x"] > x_min)
                            & (locs["x"] <= x_max)
                            & (locs["y"] > y_min)
                            & (locs["y"] <= y_max)
                        )

                        add_dict = {}
                        add_dict.update(lib.step_info("Render (IMS Export)"))

                        # the extents of the .ims movie the localizations
                        # come from (defaults for other movies), so that
                        # the exported files overlay it in Imaris
                        add_dict.update(
                            image_extents(self.view.infos[channel])
                        )

                        info = self.view.infos[channel] + [add_dict]
                        if not to_render:
                            ims_info = info
                        io.save_locs(
                            f"{channel_base}_ch_{channel}.hdf5",
                            locs[in_view],
                            info,
                        )

                        if "z" in locs.columns:
                            z_min = locs["z"][in_view].min()
                            z_max = locs["z"][in_view].max()
                            z_mins.append(z_min)
                            z_maxs.append(z_max)
                        else:
                            has_z = False

                        to_render.append(channel)

                if has_z:
                    z_min = min(z_mins)
                    z_max = max(z_maxs)
                else:
                    z_min, z_max = 0, 0

                all_img = []
                for idx, channel in enumerate(to_render):
                    locs = self.view.locs[channel]
                    if has_z:
                        n, image = render.render_hist3d(
                            locs["x"].to_numpy(),
                            locs["y"].to_numpy(),
                            locs["z"].to_numpy(),
                            oversampling,
                            y_min,
                            x_min,
                            y_max,
                            x_max,
                            z_min,
                            z_max,
                        )
                    else:
                        n, image = render._render_hist(
                            locs,
                            oversampling,
                            y_min,
                            x_min,
                            y_max,
                            x_max,
                        )

                    # brighter than the contrast maximum saturates
                    # instead of wrapping around in 16 bits
                    image = np.clip(image / maximum * 65535, 0, 65535)
                    data = image.astype("uint16")
                    data = np.rot90(np.fliplr(data))
                    all_img.append(data)

                s_image = np.stack(all_img, axis=-1).T.copy()

                # Imaris expects a single RGB per channel. Sample each
                # channel's LUT at LEGEND_SAMPLE_IDX to get a
                # representative color (this matches the
                # legend/histogram convention and avoids near-white
                # peaks of reversed single-hue cmaps).
                colors_ims = [
                    PW.Color(
                        *[float(v) for v in colors[_][LEGEND_SAMPLE_IDX]], 1
                    )
                    for _ in to_render
                ]

                numpy_to_imaris(
                    s_image,
                    path,
                    colors_ims,
                    disp_px_size,
                    viewport,
                    ims_info,
                    z_min,
                    z_max,
                )

            lib.run_with_status(export, "Exporting ROIs...", self)

    def load_picks(self) -> None:
        """Load pick regions from a .yaml file."""
        if self.no_locs_warning("Load pick regions"):
            return
        path, ext = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load pick regions", filter="*.yaml"
        )
        if path:
            self.view.load_picks(path)

    def subtract_picks(self) -> None:
        """Subtract picks from a .yaml file. See
        ``View.subtract_picks``."""
        if self.view._picks:
            path, ext = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load pick regions", filter="*.yaml"
            )
            if path:
                self.view.subtract_picks(path)
        else:
            warning = "No picks found. Please pick first."
            QtWidgets.QMessageBox.information(self, "Warning", warning)

    def load_user_settings(self) -> None:  # noqa: C901
        """Load user settings (colormaps, current directory, the
        appearance of the tools and whether the contrast slider is
        shown)."""
        settings = io.load_user_settings()
        # the section may be absent, or present without these keys (the
        # file names only what the user or a persisted default set)
        render_settings = settings.get("Render")
        if not isinstance(render_settings, dict):
            render_settings = {}
        colormap = render_settings.get("Colormap") or "magma"
        for index in range(self.display_settings_dlg.colormap.count()):
            if self.display_settings_dlg.colormap.itemText(index) == colormap:
                self.display_settings_dlg.colormap.setCurrentIndex(index)
                break
        colormap_prop = (
            render_settings.get("Colormap Property") or "gist_rainbow"
        )
        for index in range(self.display_settings_dlg.colormap_prop.count()):
            if (
                self.display_settings_dlg.colormap_prop.itemText(index)
                == colormap_prop
            ):
                self.display_settings_dlg.colormap_prop.setCurrentIndex(index)
                break
        self.pwd = render_settings.get("PWD") or []

        # User-defined colormaps for per-channel rendering
        try:
            stored = settings["Render"]["CustomColormaps"]
        except (KeyError, TypeError):
            stored = {}
        parsed: dict[str, list[list[float]]] = {}
        for name, stops in (stored or {}).items():
            try:
                parsed[name] = [
                    [
                        float(stop[0]),
                        float(stop[1]),
                        float(stop[2]),
                        float(stop[3]),
                    ]
                    for stop in stops
                ]
            except (TypeError, ValueError, IndexError):
                continue
        self.custom_colormaps_stops = parsed
        if hasattr(self, "dataset_dialog"):
            self.dataset_dialog.refresh_color_lists()

        # appearance of picks, measured points and the Move tool
        self.tools_settings_dialog.load_overlay_style_settings(
            render_settings.get("ToolStyles")
        )
        # the grids of the 2D and 3D windows
        self.display_settings_dlg.grid_box.load_settings(
            render_settings.get("Grid")
        )
        self.window_rot.display_settings_dlg.grid_box.load_settings(
            render_settings.get("Grid3D")
        )
        # the look of the scale bars of the 2D and 3D windows; each
        # session starts with the automatic length
        self.display_settings_dlg.scalebar_groupbox.load_settings(
            render_settings.get("ScaleBar"), include_length=False
        )
        self.window_rot.display_settings_dlg.scalebar_groupbox.load_settings(
            render_settings.get("ScaleBar3D"), include_length=False
        )
        # the look of the tracks of single-particle tracking
        self.display_settings_dlg.tracks_box.load_settings(
            render_settings.get("Tracks")
        )
        self.apply_contrast_slider_setting()
        # written to the file with their defaults if missing
        keep_non_overlapping_setting()
        confirm_remove_locs_setting()

    def open_apply_dialog(self) -> None:
        """Load expression and apply it to locs."""
        cmd, channel, ok = ApplyDialog.getCmd(self)
        if ok:
            if channel == len(self.view.locs_paths):  # all sequentially
                channels = range(len(self.view.locs_paths))
            else:
                channels = [channel]
            # one step to undo for all channels
            with self.view.undo_step(f"Apply expression: {cmd.strip()}"):
                for channel in channels:
                    self._apply_cmd(cmd, channel)

    def _apply_cmd(self, cmd: str, channel: int) -> None:
        """Apply the expression ``cmd`` to the given ``channel``."""
        with self.view.undo_step(f"Apply expression: {cmd.strip()}"):
            self._apply_cmd_unrecorded(cmd, channel)

    def _apply_cmd_unrecorded(self, cmd: str, channel: int) -> None:
        """Apply the expression ``cmd`` to the given ``channel``, as
        part of the step to undo of ``_apply_cmd``."""
        input = cmd.split()
        if input[0] == "flip" and len(input) == 3:
            # Distinguish flipping in xy and z
            if "z" in input:
                var_1 = input[1]
                var_2 = input[2]
                if var_1 == "z":
                    var_2 = "z"
                    var_1 = input[2]
                templocs = self.view.locs[channel][var_1].copy()
                movie_height, movie_width = self.view.movie_size()  # nm
                if var_1 == "x":
                    dist = movie_width
                else:
                    dist = movie_height

                # z is centered on the field of view (all in nm)
                self.view.locs[channel][var_1] = (
                    self.view.locs[channel][var_2] + dist / 2
                )  # exchange w. info
                self.view.locs[channel][var_2] = templocs
            else:
                var_1 = input[1]
                var_2 = input[2]
                templocs = self.view.locs[channel][var_1].copy()
                self.view.locs[channel][var_1] = self.view.locs[channel][var_2]
                self.view.locs[channel][var_2] = templocs

        elif input[0] == "spiral" and len(input) == 3:
            # spiral uses radius (nm) and turns
            radius = float(input[1])
            turns = int(input[2])
            maxframe = self.view.infos[channel][0]["Frames"]

            scale_time = maxframe / (turns * 2 * np.pi)
            scale_x = turns * 2 * np.pi

            x = self.view.locs[channel]["frame"] / scale_time
            dx = (x * np.cos(x) / scale_x * radius).to_numpy()
            dy = (x * np.sin(x) / scale_x * radius).to_numpy()

            self.view.locs[channel]["x"] = self.view.locs[channel]["x"] + dx
            self.view.locs[channel]["y"] = self.view.locs[channel]["y"] + dy

        else:
            locs = self.view.locs[channel]
            code = compile(cmd, "<expression>", "exec")
            # copies of the columns the expression names: one changed in
            # place (e.g., "x += 100") must not change the arrays that
            # the step to undo keeps (pandas 2 writes into them)
            names = set(code.co_names).intersection(locs.columns)
            copies = {name: locs[name].copy() for name in names}
            columns = {name: locs[name] for name in locs.columns}
            columns.update(copies)
            exec(code, columns)
            # write back the named columns that changed, in place or
            # rebound (e.g., "x = x * 2")
            for name in names:
                value = columns[name]
                if value is not copies[name] or not value.equals(locs[name]):
                    locs[name] = value
        # localizations moved beyond the canvas grow it instead of
        # being removed when saving; the columns are replaced with
        # copies since the expression may have changed them in place
        self.view.locs_moved(channel, sanitize=True)

    def convert_units(self) -> ConvertUnitsDialog:
        """Show the dialog converting files written before Picasso 1.0
        (camera pixels) to nm, see ``picasso.gui.convert_units``."""
        dialog = getattr(self, "convert_units_dialog", None)
        if dialog is None:
            dialog = self.convert_units_dialog = ConvertUnitsDialog(self)
        dialog.show()
        dialog.raise_()
        return dialog

    def open_file_dialog(self) -> None:
        """Open localizations file(s): Picasso (.hdf5), ThunderSTORM
        (.csv), SMAP (_sml.mat), PyME (.h5r, .hdf) or MINFLUX (.pmx,
        .csv)."""
        file_filter = "Localizations (*.hdf5 *.csv *.mat *.h5r *.hdf *.pmx)"
        if self.pwd == []:
            paths, ext = QtWidgets.QFileDialog.getOpenFileNames(
                self, "Add localizations", filter=file_filter
            )
        else:
            paths, ext = QtWidgets.QFileDialog.getOpenFileNames(
                self,
                "Add localizations",
                directory=self.pwd,
                filter=file_filter,
            )
        if paths:
            self.pwd = paths[0]
            self.view.add_multiple(paths)

    def open_rotated_locs(self) -> None:
        """Open rotated localizations .hdf5 file(s). In addition to
        normal file opening, it also requires to load info about the
        pick and rotation."""
        if self.pwd == []:
            path, ext = QtWidgets.QFileDialog.getOpenFileNames(
                self, "Add localizations", filter="*.hdf5"
            )
        else:
            path, ext = QtWidgets.QFileDialog.getOpenFileNames(
                self, "Add localizations", directory=self.pwd, filter="*.hdf5"
            )
        if path:
            self.pwd = path[0]
            # loading runs on a background thread, so the rotation info
            # can only be applied once the files are in
            self.view.add_multiple(
                path, on_finished=self._apply_saved_rotation
            )

    def _apply_saved_rotation(self) -> None:
        """Apply the pick and rotation saved in the metadata of the
        first channel, see ``self.open_rotated_locs``."""
        info = self.view.infos[0][-1]
        pick_shape = info.get("Pick shape")
        if info.get("Pick") is None or pick_shape in (None, "Field of view"):
            # no pick saved: the 3D view showed the field of view,
            # whose bounds are stored like a box pick
            # not ``clear_picks``, which warns when there are none
            self.view._set_picks([], [])
            self.info_dialog.n_picks.setText("0")
            bounds = info.get("Pick")
            if pick_shape == "Field of view" and bounds is not None:
                (x0, y0), (x1, y1) = bounds
                self.view.update_scene(viewport=((y0, x0), (y1, x1)))
            self.window_rot.view_rot.load_saved_rotation(info)
            self.rot_win()
            return
        if pick_shape == "Brush":
            # stored as stroke dicts with widths in nm, see
            # ``RotationWindow.save_locs_rotated``
            pick = [
                (stroke["Width (nm)"], stroke["Path"])
                for stroke in info["Pick"]
            ]
        else:
            pick = info["Pick"]
        size = info.get("Pick size (nm)")
        self.view._set_picks([pick], pick_shape, size)
        # the pick tool follows, with the pick's size for new picks
        self.tools_settings_dialog.pick_shape.setCurrentText(pick_shape)
        spin_box = self.view._size_spin_box(pick_shape)
        if spin_box is not None:
            spin_box.setValue(size)
        self.window_rot.view_rot.load_saved_rotation(info)
        self.rot_win()

    def save_fov(self) -> None:
        """Save the current FOV as a .txt file (see
        ``ChangeFOV.save_fov``)."""
        # the dialog's boxes follow the view once it is displayed; sync
        # them in case a render is still pending
        self.update_info()
        self.info_dialog.change_fov.save_fov()

    def resize_view_to_fov(self, w: float, h: float) -> None:
        """Resize the main window so that ``view`` has aspect ratio w/h.

        Only triggers a resize when the current view aspect differs from
        the target. The longer of the current view dimensions is
        preserved; the other is recomputed from the target aspect, then
        both are clipped to the available screen geometry.
        """
        if w <= 0 or h <= 0:
            return
        view_w = self.view.width()
        view_h = self.view.height()
        if view_w <= 0 or view_h <= 0:
            return
        target_aspect = w / h
        current_aspect = view_w / view_h
        if abs(current_aspect - target_aspect) < 1e-3:
            return

        if target_aspect >= 1.0:
            new_view_w = max(view_w, view_h)
            new_view_h = new_view_w / target_aspect
        else:
            new_view_h = max(view_w, view_h)
            new_view_w = new_view_h * target_aspect
        self.resize_view(new_view_w, new_view_h)

    def resize_view(self, view_w: float, view_h: float) -> None:
        """Resize the main window so that ``view`` is ``view_w`` x
        ``view_h`` screen pixels, or as large as fits on the screen
        with the same aspect ratio."""
        if view_w <= 0 or view_h <= 0:
            return
        screen = self.screen() or QtWidgets.QApplication.primaryScreen()
        avail = screen.availableGeometry()
        chrome_w = self.width() - self.view.width()
        chrome_h = self.height() - self.view.height()
        max_view_w = max(1, avail.width() - chrome_w)
        max_view_h = max(1, avail.height() - chrome_h)
        scale = min(1.0, max_view_w / view_w, max_view_h / view_h)
        view_w *= scale
        view_h *= scale

        self.resize(
            int(round(view_w + chrome_w)),
            int(round(view_h + chrome_h)),
        )

    def resizeEvent(self, even: QtGui.QResizeEvent) -> None:
        """Update window size."""
        self.update_info()

    def remove_columns(self) -> None:
        """Remove user-selected columns from localizations."""
        channel = self.view.get_channel("Remove columns")
        if channel is not None:
            columns = self.view.locs[channel].columns.to_list()
            to_remove, ok = lib.RemoveColumnsDialog.getParams(self, columns)
            if not ok or len(to_remove) == 0:
                return
            locs = self.view.locs[channel].copy()
            info = self.view.infos[channel]
            new_info = {
                **lib.step_info("Remove columns"),
                "Removed columns": to_remove,
            }
            locs.drop(columns=to_remove, inplace=True)

            with self.view.undo_step("Remove columns"):
                self.view.locs[channel] = locs
                self.view.infos[channel] = info + [new_info]
                self.view.update_scene(resample_locs=True)

    def save_pick_properties(self) -> None:
        """Save pick properties in a given channel (or channels)."""
        if self.no_locs_warning("Save pick properties"):
            return
        channel = self.view.get_channel_all_seq("Save pick properties")
        if channel is not None:
            if channel == len(self.view.locs_paths):
                suffix, ok = QtWidgets.QInputDialog.getText(
                    self,
                    "Input Dialog",
                    "Enter suffix",
                    QtWidgets.QLineEdit.EchoMode.Normal,
                    "_properties",
                )
                if ok:
                    jobs = []
                    for channel in range(len(self.view.locs_paths)):
                        base, ext = os.path.splitext(
                            self.view.locs_paths[channel]
                        )
                        jobs.append((base + suffix + ".hdf5", channel))
                    self.view.save_pick_properties_many(jobs)
            else:
                base, ext = os.path.splitext(self.view.locs_paths[channel])
                out_path = base + "_properties.hdf5"
                path, ext = lib.get_save_filename_ext_dialog(
                    self,
                    "Save pick properties",
                    out_path,
                    filter="*.hdf5",
                    check_ext=".yaml",
                )
                if path:
                    self.view.save_pick_properties(path, channel)

    def save_locs(self) -> None:
        """Save localizations in a given channel (or all channels)."""
        if self.no_locs_warning("Save localizations"):
            return
        channel = self.view.get_channel_save_locs("Save localizations")
        if channel is not None:
            # combine all channels
            if channel is (len(self.view.locs_paths) + 1):
                base, ext = os.path.splitext(self.view.locs_paths[0])
                out_path = base + "_multi.hdf5"
                path, ext = lib.get_save_filename_ext_dialog(
                    self,
                    "Save localizations",
                    out_path,
                    filter="*.hdf5",
                    check_ext=".yaml",
                )
                if path:
                    # combine locs from all channels, keeping the columns
                    # they all have
                    all_locs = lib.concat_locs(self.view.locs)
                    all_locs.sort_values(
                        kind="quicksort",
                        by="frame",
                        inplace=True,
                    )
                    info = self.view.infos[0] + [
                        {
                            **lib.step_info("Combine"),
                            "Paths to combined files": self.view.locs_paths,
                        }
                    ]
                    io.save_locs(path, all_locs, info)

            # save all channels one by one
            elif channel is (len(self.view.locs_paths)):
                suffix, ok = QtWidgets.QInputDialog.getText(
                    self,
                    "Input Dialog",
                    "Enter suffix",
                    QtWidgets.QLineEdit.EchoMode.Normal,
                    "_arender",
                )
                if ok:
                    for channel in range(len(self.view.locs_paths)):
                        base, ext = os.path.splitext(
                            self.view.locs_paths[channel]
                        )
                        out_path = base + suffix + ".hdf5"
                        io.save_locs(
                            out_path,
                            self.view.locs[channel],
                            self._info_to_save(channel),
                        )
            # save one channel only
            else:
                base, ext = os.path.splitext(self.view.locs_paths[channel])
                out_path = base + "_render.hdf5"
                path, ext = lib.get_save_filename_ext_dialog(
                    self,
                    "Save localizations",
                    out_path,
                    filter="*.hdf5",
                    check_ext=".yaml",
                )
                if path:
                    io.save_locs(
                        path,
                        self.view.locs[channel],
                        self._info_to_save(channel),
                    )

    def _info_to_save(self, channel: int) -> list[dict]:
        """Metadata of a channel to save: as its steps returned it,
        followed by the drift file Render wrote or applied last, if
        any, which is read back when the file is loaded (``Last
        driftfile``, see ``View._load_drift``)."""
        info = self.view.infos[channel]
        driftfile = self.view._driftfiles[channel]
        if driftfile is None:
            return info
        return info + [
            {**lib.step_info("Render"), "Last driftfile": driftfile}
        ]

    def save_picked_locs(self) -> None:
        """Save picked localizations in a given channel (or all
        channels)."""
        if self.no_locs_warning("Save picked localizations"):
            return
        if self.no_picks_warning():
            return
        channel = self.view.get_channel_save_locs("Save picked localizations")
        if channel is not None:
            # combine channels to one .hdf5
            if channel is (len(self.view.locs_paths) + 1):
                base, ext = os.path.splitext(self.view.locs_paths[0])
                out_path = base + "_picked_multi.hdf5"
                path, ext = lib.get_save_filename_ext_dialog(
                    self,
                    "Save picked localizations",
                    out_path,
                    filter="*.hdf5",
                    check_ext=".yaml",
                )
                if path:
                    self.view.save_picked_locs_multi(path)
            # save channels one by one
            elif channel is (len(self.view.locs_paths)):
                suffix, ok = QtWidgets.QInputDialog.getText(
                    self,
                    "Input Dialog",
                    "Enter suffix",
                    QtWidgets.QLineEdit.EchoMode.Normal,
                    "_apicked",
                )
                if ok:
                    for channel in range(len(self.view.locs_paths)):
                        base, ext = os.path.splitext(
                            self.view.locs_paths[channel]
                        )
                        out_path = base + suffix + ".hdf5"
                        self.view.save_picked_locs(out_path, channel)
            # save one channel only
            else:
                base, ext = os.path.splitext(self.view.locs_paths[channel])
                out_path = base + "_picked.hdf5"
                path, ext = lib.get_save_filename_ext_dialog(
                    self,
                    "Save picked localizations",
                    out_path,
                    filter="*.hdf5",
                    check_ext=".yaml",
                )
                if path:
                    self.view.save_picked_locs(path, channel)

    def save_picked_locs_separately(self) -> None:
        """Save picked localizations for each pick separately."""
        if self.no_locs_warning("Save picked localizations separately"):
            return
        if self.no_picks_warning():
            return
        channel = self.view.get_channel_save_locs(
            "Save picked localizations separately"
        )
        if channel is None:
            return
        # if more than 10 picks are present, make sure that the user
        # knows that the picks will be saved separately
        if len(self.view._picks) > 10 and not self._confirm_many_picks():
            return

        # combine channels to one .hdf5
        if channel is (len(self.view.locs_paths) + 1):
            base, ext = os.path.splitext(self.view.locs_paths[0])
            out_path = base + "_multi_pick.hdf5"
            path, ext = lib.get_save_filename_ext_dialog(
                self,
                "Save picked localizations",
                out_path,
                filter="*.hdf5",
                check_ext=self._separate_picks_check_ext(),
            )
            if path:
                self.view.save_picked_locs_multi_sep(path)
        # save channels one by one
        elif channel is (len(self.view.locs_paths)):
            self._save_picked_locs_each_channel_sep()
        # save one channel only
        else:
            base, ext = os.path.splitext(self.view.locs_paths[channel])
            out_path = base + "_pick.hdf5"
            path, ext = lib.get_save_filename_ext_dialog(
                self,
                "Save picked localizations (separate picks)",
                out_path,
                filter="*.hdf5",
                check_ext=self._separate_picks_check_ext(),
            )
            if path:
                self.view.save_picked_locs_sep(path, channel)

    def _confirm_many_picks(self) -> bool:
        """Whether to save each of the (more than 10) picks separately,
        asking the user."""
        warning = (
            f"{len(self.view._picks)} picks were selected. Proceeding "
            "will save each pick separately. Are you sure to continue?"
        )
        reply = QtWidgets.QMessageBox.question(
            self,
            "Warning",
            warning,
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
        )
        return reply != QtWidgets.QMessageBox.StandardButton.No

    def _separate_picks_check_ext(self) -> list[str]:
        """Endings of the files saved for each pick (see
        ``save_picked_locs_separately``), checked for existing files."""
        n_picks = len(self.view._picks)
        check_ext = [f"_{i}.hdf5" for i in range(n_picks)]
        check_ext.extend([f"_{i}.yaml" for i in range(n_picks)])
        return check_ext

    def _save_picked_locs_each_channel_sep(self) -> None:
        """Save the picked localizations of each channel, each pick
        separately, to files named after the channel with a suffix that
        the user enters."""
        suffix, ok = QtWidgets.QInputDialog.getText(
            self,
            "Input Dialog",
            "Enter suffix",
            QtWidgets.QLineEdit.EchoMode.Normal,
            "_pick",
        )
        if ok:
            for channel in range(len(self.view.locs_paths)):
                base, ext = os.path.splitext(self.view.locs_paths[channel])
                out_path = base + suffix + ".hdf5"
                self.view.save_picked_locs_sep(out_path, channel)

    def save_picks(self) -> None:
        """Save pick regions as .yaml."""
        if self.no_locs_warning("Save pick regions"):
            return
        base, ext = os.path.splitext(self.view.locs_paths[0])
        out_path = base + "_picks.yaml"
        path, ext = lib.get_save_filename_ext_dialog(
            self, "Save pick regions", out_path, filter="*.yaml"
        )
        if path:
            self.view.save_picks(path)

    def link_notify(self, key: str) -> None:
        """Mirror an attribute to the linked windows, if linked; see
        ``render_link.LinkGroup.notify``.

        Parameters
        ----------
        key : str
            Attribute (category) key, see ``render_link.CATEGORIES``.
        """
        if self.link_group is not None:
            self.link_group.notify(self, key)

    def update_undo_actions(self) -> None:
        """Enable File > Undo and Redo if there is a step to undo or
        redo, named in their tooltips."""
        history = self.view.history
        for action, label, text in (
            (self.undo_action, history.undo_label, "Undo"),
            (self.redo_action, history.redo_label, "Redo"),
        ):
            action.setEnabled(label is not None)
            if label:
                text = f"{text}: {label}"
            shortcut = toolbars.shortcut_text(action)
            action.setToolTip(f"{text} ({shortcut})" if shortcut else text)
        self._ctrl_z_notice_action.setEnabled(not self.undo_action.isEnabled())

    def shortcuts_applied(self) -> None:
        """The user's shortcuts were applied (``shortcuts.apply``): the
        hidden action explaining Ctrl+Z (see ``explain_ctrl_z``) keeps
        Ctrl+Z only while File > Undo has it, and the tooltips of Undo
        and Redo show their shortcuts."""
        ctrl_z = QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Undo)
        has_ctrl_z = ctrl_z in self.undo_action.shortcuts()
        self._ctrl_z_notice_action.setShortcuts([ctrl_z] if has_ctrl_z else [])
        self.update_undo_actions()

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        # File > Undo is triggered by one of its shortcuts, see _undo
        if (
            obj is getattr(self, "undo_action", None)
            and event.type() == QtCore.QEvent.Type.Shortcut
        ):
            self._undo_shortcut = QtGui.QKeySequence(event.key())
        return super().eventFilter(obj, event)

    def _undo(self) -> None:
        """File > Undo; pressed as Ctrl+Z, see ``explain_ctrl_z``."""
        ctrl_z = QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Undo)
        if self._undo_shortcut is not None:
            by_ctrl_z = self._undo_shortcut == ctrl_z
        else:
            # the native menu bar of macOS triggers the action itself,
            # without a shortcut event; only Ctrl (Cmd) is held then for
            # Cmd+Z, nothing for a click
            held = QtGui.QGuiApplication.queryKeyboardModifiers()
            by_ctrl_z = held == QtCore.Qt.KeyboardModifier.ControlModifier
        self._undo_shortcut = None
        if by_ctrl_z and not self.explain_ctrl_z(self.view.history.undo_label):
            return
        self.view.undo()

    def explain_ctrl_z(self, label: str | None) -> bool:
        """Tell, when Ctrl+Z is pressed, that it undoes the last step
        rather than selecting the Zoom tool, as before Picasso 1.0, which
        is now Z, and ask whether to undo the step or select the Zoom
        tool. Not shown if ``Show Ctrl+Z notice`` is False in the user
        settings; ticking "Don't show again" sets it to False. Not shown
        either once the user took Ctrl+Z from File > Undo (File >
        Keyboard shortcuts...), e.g., to give it back to the Zoom tool.

        Parameters
        ----------
        label : str or None
            Name of the step to undo, None if there is nothing to undo.

        Returns
        -------
        undo : bool
            Whether to undo the step: True if the notice is not shown
            or "Undo" was chosen.
        """
        standard = QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.Undo)
        if not ctrl_z_notice_setting() or (
            standard not in self.undo_action.shortcuts()
        ):
            # nothing to explain once the user changed Undo's shortcut
            return True
        native = QtGui.QKeySequence.SequenceFormat.NativeText
        undo_key = standard.toString(native)
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Icon.Information)
        box.setWindowTitle("Undo")
        if label is None:
            question = "There is nothing to undo."
        else:
            question = f'Undo "{label}"?'
        box.setText(
            f"{undo_key} undoes the last step that changed the"
            f" localizations, the picks or the measurements (File > Undo)."
            f" {question}\n\nThe Zoom tool, which {undo_key} selected"
            " before Picasso 1.0, is now selected with Z. To have"
            f" {undo_key} select it again, give it to the Zoom tool in"
            " File > Keyboard shortcuts..."
        )
        undo_button = None
        if label is None:
            box.addButton(QtWidgets.QMessageBox.StandardButton.Ok)
        else:
            undo_button = box.addButton(
                "Undo", QtWidgets.QMessageBox.ButtonRole.AcceptRole
            )
        zoom_button = box.addButton(
            "Select Zoom tool", QtWidgets.QMessageBox.ButtonRole.ActionRole
        )
        if undo_button is not None:
            box.setDefaultButton(undo_button)
        dont_show = QtWidgets.QCheckBox("Don't show again")
        box.setCheckBox(dont_show)
        box.exec()
        if dont_show.isChecked():
            settings = io.load_user_settings()
            if isinstance(settings["Render"], dict):
                settings["Render"][CTRL_Z_NOTICE_KEY] = False
                io.save_user_settings(settings)
        if box.clickedButton() is zoom_button:
            tools = self.tools_actiongroup.actions()
            next(a for a in tools if a.text() == "Zoom").trigger()
        return undo_button is not None and box.clickedButton() is undo_button

    def link_channels_changed(self, changes: list[tuple]) -> None:
        """Pass changed channels on to the linked windows sharing them;
        see ``render_link.LinkGroup.channels_changed``.

        Parameters
        ----------
        changes : list of tuples
            ``(held, i)``: the DataFrame the linked windows hold for
            channel ``i`` of this window.
        """
        if self.link_group is not None:
            self.link_group.channels_changed(self, changes)

    def link_render_index(self, locs: pd.DataFrame):
        """Render index a linked window built for ``locs``, or None;
        see ``render_link.LinkGroup.shared_render_index``."""
        if self.link_group is None:
            return None
        return self.link_group.shared_render_index(locs)

    def open_linked_window(self) -> None:
        """Open another Render window linked to this one, showing the
        channels chosen in a dialog (shared with this window, or copies
        if shared localizations are not linked)."""
        dialog = render_link.NewLinkedWindowDialog(self.view.locs_paths, self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        if self.link_group is None:
            render_link.LinkGroup(self)
        window = Window(
            plugins_loaded=self._plugins_loaded, link_group=self.link_group
        )
        Window._secondary_windows.append(window)
        window.resize(self.size())
        window.show()
        window.view.add_channels_from(
            self.view,
            dialog.selected_channels(),
            share="localizations" in self.link_group.enabled,
        )

    def show_link_settings(self) -> None:
        """Open the dialog choosing the attributes linked between
        windows."""
        if self.link_group is None:
            QtWidgets.QMessageBox.information(
                self,
                "Link settings",
                "This window is not linked. Open a linked window with\n"
                "View > New linked window...",
            )
            return
        self.link_group.show_settings(self)

    def ask_remove_locs(self) -> None:
        """Remove all localizations (``remove_locs``) after asking for
        confirmation if ``Confirm removing all localizations`` is True
        in the user settings (False by default) and something is
        loaded. Ticking
        "Don't ask again" in the question turns the setting off."""
        if self.view.locs_paths and confirm_remove_locs_setting():
            box = QtWidgets.QMessageBox(self)
            box.setIcon(QtWidgets.QMessageBox.Icon.Question)
            box.setWindowTitle("Remove all localizations")
            box.setText(
                "Remove all loaded localizations? Unsaved changes are lost."
            )
            box.setStandardButtons(
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.Cancel
            )
            box.setDefaultButton(QtWidgets.QMessageBox.StandardButton.Yes)
            dont_ask = QtWidgets.QCheckBox("Don't ask again")
            box.setCheckBox(dont_ask)
            answer = box.exec()
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return
            if dont_ask.isChecked():
                settings = io.load_user_settings()
                if isinstance(settings["Render"], dict):
                    settings["Render"][CONFIRM_REMOVE_LOCS_KEY] = False
                    io.save_user_settings(settings)
        self.remove_locs()

    def remove_locs(self) -> None:
        """Remove all localizations and reset the window to its initial
        state by rebuilding the view, dialogs and menu bar."""
        # the rebuilt UI replaces the views; their worker threads must
        # stop first, or their eventual destruction aborts the process
        self.view.stop_render_worker()
        self.window_rot.view_rot.stop_render_worker()
        render.backend.release_uploads()  # GPU memory of the datasets
        self.view.history.clear()  # its steps hold localizations
        old_dialogs = list(self.dialogs)
        for dialog in old_dialogs:
            dialog.close()
        self.initUI(plugins_loaded=True)
        # the replaced dialogs are children of this window, which
        # close() only hides: unless deleted, they keep the old view,
        # and with it every localization loaded so far, alive until the
        # window closes
        for dialog in old_dialogs:
            dialog.deleteLater()

    def release_idle_memory(self) -> bool:
        """Drop the memory that is rebuilt on demand, while the GUI is
        idle (see ``picasso.gui.idle``): the caches of the view and of
        the 3D view (see their ``release_idle_memory``), the frames
        cached by the slicer, and the GPU device with the localizations
        uploaded to it, which the next render starts again. Then the
        localizations of all windows are moved to disk, to be read back
        on the next action that needs them (``spill_idle_channels``).
        The picks and everything on screen stay. Linked windows release
        their own caches. Returns False while busy, to be asked again
        later."""
        if not self.view.release_idle_memory():
            return False
        if not self.window_rot.view_rot.release_idle_memory():
            return False
        contrast_bar_slider = getattr(self, "contrast_slider", None)
        if contrast_bar_slider is not None:
            contrast_bar_slider.release_image()
        self.display_settings_dlg.contrast_slider.release_image()
        self.slicer_dialog.slicer_cache = {}
        # before the localizations: the GPU holds uploaded columns
        if not render.backend.close(wait=False):
            return False
        return spill_idle_channels(self)

    def open_image_overlay(self) -> None:
        """Open the image overlay dialog; ask for an image right away if
        none is loaded."""
        self.image_overlay_dialog.show()
        self.image_overlay_dialog.raise_()
        if self.image_overlay_dialog.data is None:
            self.image_overlay_dialog.open_image_dialog()

    def add_color_vision_menu(self, menu: QtWidgets.QMenu) -> QtWidgets.QMenu:
        """Add the Color vision preview submenu to ``menu`` (View menu
        of this window or of its 3D window); its ticks follow
        ``color_vision`` whenever it opens.

        Parameters
        ----------
        menu : QMenu
            Menu to add the submenu to.

        Returns
        -------
        submenu : QMenu
            The submenu, one exclusive action per option of
            ``COLOR_VISION_OPTIONS``.
        """
        submenu = menu.addMenu("Color vision preview")
        submenu.setToolTipsVisible(True)
        submenu.menuAction().setToolTip(
            "Show the image as people with color blindness see it.\n"
            "Saved and exported images keep their colors."
        )
        group = QtGui.QActionGroup(submenu)
        for deficiency, label in COLOR_VISION_OPTIONS:
            action = submenu.addAction(label)
            action.setCheckable(True)
            action.setData(deficiency)
            action.triggered.connect(
                lambda _=False, d=deficiency: self.set_color_vision(d)
            )
            group.addAction(action)

        def tick_current() -> None:
            for action in group.actions():
                action.setChecked(action.data() == self.color_vision)

        submenu.aboutToShow.connect(tick_current)
        tick_current()
        return submenu

    def set_color_vision(self, deficiency: str | None) -> None:
        """Simulate a color vision deficiency on screen in this window
        and its 3D window (only the display; saved and exported images
        keep their colors).

        Parameters
        ----------
        deficiency : str or None
            Key of ``render.COLOR_VISION_DEFICIENCIES``, or None for
            normal vision.
        """
        if deficiency not in dict(COLOR_VISION_OPTIONS):
            raise ValueError(
                f"Unknown color vision deficiency '{deficiency}'."
            )
        if deficiency == self.color_vision:
            return
        self.color_vision = deficiency
        # the slicer caches the displayed pixmaps
        self.slicer_dialog.slicer_cache = {}
        if getattr(self.view, "qimage_no_picks", None) is not None:
            self.view._draw_picks_and_show()
        self.window_rot.view_rot.show_qimage()

    def color_vision_image(self, image: QtGui.QImage) -> QtGui.QImage:
        """The image to display for ``image``: as is for normal vision,
        else simulated for ``color_vision`` and labeled at the top.

        Parameters
        ----------
        image : QImage
            Image with the rendered localizations and overlays.

        Returns
        -------
        image : QImage
            ``image`` itself or its simulated copy.
        """
        if self.color_vision is None:
            return image
        image = render.simulate_color_vision_qimage(image, self.color_vision)
        label = dict(COLOR_VISION_OPTIONS)[self.color_vision]
        text = f"{label.split(' (')[0]} preview"
        painter = QtGui.QPainter(image)
        metrics = painter.fontMetrics()
        pad = 4
        width = metrics.horizontalAdvance(text) + 2 * pad
        height = metrics.height() + 2 * pad
        width_logical = image.width() / image.devicePixelRatio()
        rect = QtCore.QRectF((width_logical - width) / 2, 6, width, height)
        painter.fillRect(rect, QtGui.QColor(0, 0, 0, 160))
        painter.setPen(QtGui.QColor(255, 255, 255))
        painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, text)
        painter.end()
        return image

    def no_locs_warning(self, title: str) -> bool:
        """Tell the user that no localizations are loaded, if so.

        Parameters
        ----------
        title : str
            Title of the message box, i.e., the name of the action that
            needs localizations.

        Returns
        -------
        missing : bool
            True if no localizations are loaded (the action should
            stop), False otherwise.
        """
        if self.view.locs:
            return False
        QtWidgets.QMessageBox.information(self, title, "No files loaded.")
        return True

    def no_picks_warning(self) -> bool:
        """Tell the user that there are no picks, if so (see
        ``check_pick``).

        Returns
        -------
        missing : bool
            True if there are no picks (the action should stop), False
            otherwise.
        """
        if self.view._picks:
            return False
        QtWidgets.QMessageBox.information(
            self, "Pick Error", "No localizations picked. Please pick first."
        )
        return True

    def show_metadata(self) -> None:
        """Open the metadata dialog with current infos."""
        if not self.view.infos:
            QtWidgets.QMessageBox.information(
                self, "Metadata", "No files loaded."
            )
            return
        labels = [os.path.basename(p) for p in self.view.locs_paths]
        self.metadata_dialog.set_infos(self.view.infos, labels)
        self.metadata_dialog.show()
        self.metadata_dialog.raise_()

    def open_3d_view(self) -> None:
        """Open the 3D view (``RotationWindow``): of the single selected
        pick, or of the current field of view when no pick is selected
        (several picks count as none). With the window already open on
        the same content, only raise it, keeping its rotation."""
        if not self.view.locs:
            return
        if not all("z" in locs.columns for locs in self.view.locs):
            QtWidgets.QMessageBox.information(
                self,
                "3D view",
                "The 3D view needs z coordinates: the loaded localizations "
                "have no z column.",
            )
            return
        if len(self.view._picks) == 1:
            if self.view._pick_shapes[0] == "Polygon":
                if self.view._picks[0][0] != self.view._picks[0][-1]:
                    raise ValueError("Polygon pick not finished.")
            source = "pick"
        else:
            source = "fov"
        view_rot = self.window_rot.view_rot
        if (
            self.window_rot.isVisible()
            and view_rot.locs
            and view_rot._source_key == source_key(self.view, source)
        ):
            self.window_rot.raise_()
            self.window_rot.activateWindow()
            return
        view_rot.load_locs(update_window=True, source=source)
        self.window_rot.show()
        view_rot.update_scene(autoscale=True)

    def rot_win(self) -> None:
        """Open/update ``RotationWindow`` (kept for plugins; see
        ``open_3d_view``)."""
        self.open_3d_view()

    def update_info(self) -> None:
        """Update Window's size and median localization precision in
        ``InfoDialog``."""
        self.info_dialog.width_label.setText(f"{self.view.width()} pixels")
        self.info_dialog.height_label.setText(f"{self.view.height()} pixels")
        self.info_dialog.locs_label.setText("{:,}".format(self.view.n_locs))
        try:
            self.info_dialog.xy_label.setText(
                "{:.1f} / {:.1f} nm".format(
                    self.view.viewport[0][1], self.view.viewport[0][0]
                )
            )
            self.info_dialog.wh_label.setText(
                f"{render.viewport_width(self.view.viewport):.1f} / "
                f"{render.viewport_height(self.view.viewport):.1f} nm"
            )
        except (AttributeError, TypeError):  # no viewport set yet
            pass
        try:
            self.info_dialog.change_fov.x_box.setValue(
                self.view.viewport[0][1]
            )
            self.info_dialog.change_fov.y_box.setValue(
                self.view.viewport[0][0]
            )
            self.info_dialog.change_fov.w_box.setValue(
                render.viewport_width(self.view.viewport)
            )
            self.info_dialog.change_fov.h_box.setValue(
                render.viewport_height(self.view.viewport)
            )
        except (AttributeError, TypeError):  # no viewport set yet
            pass
        self.info_dialog.update_fit_precision()

    def open_resi_dialog(self) -> None:
        """Open the RESI dialog for the loaded channels. It is deleted
        once closed (its rows are the channels loaded when it opened),
        so that each opening does not leave one behind."""
        resi_dialog = RESIDialog(self)
        resi_dialog.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self.dialogs.append(resi_dialog)

        def forget() -> None:
            # absent if "Remove all localizations" rebuilt the list
            if resi_dialog in self.dialogs:
                self.dialogs.remove(resi_dialog)

        resi_dialog.destroyed.connect(forget)
        resi_dialog.show()


def spill_idle_channels(window: Window) -> bool:
    """Move the localizations of ``window`` and of all windows linked
    to it to disk while the GUI is idle, together with those of their
    open 3D views, see ``picasso.gui.idle.spill_channels``.

    All windows at once: linked windows share channels, which are only
    freed if no window holds them any more. The channels are read back
    by each window on its next access to ``View.locs``.

    Parameters
    ----------
    window : Window
        The window that releases its memory; it and the windows opened
        with ``View > New linked window`` are moved to disk.

    Returns
    -------
    spilled : bool
        False, nothing moved, while a window is busy.
    """
    windows = [window, *Window._secondary_windows]
    if window.link_group is not None:
        windows += window.link_group.windows
    windows = list(
        {id(w): w for w in windows if not sip.isdeleted(w)}.values()
    )
    views = [window.view for window in windows]
    views += [window.window_rot.view_rot for window in windows]
    if any(view.idle_busy() for view in views):
        return False
    groups = {
        id(window.link_group): window.link_group
        for window in windows
        if window.link_group is not None
    }
    # the channels each linked window saw last, compared at its next
    # redraw (render_link.LinkGroup._on_scene_requested)
    seen = [
        channels
        for group in groups.values()
        for channels in group._seen_locs.values()
    ]
    nbytes = idle.spill_channels(views, seen)
    if nbytes:
        _log.info("Moved %.0f MB of localizations to disk", nbytes / 1e6)
    return True


def main() -> None:
    """Start Picasso: Render - see ``picasso.gui.app.run_gui``."""
    try:
        exit_code = run_gui(Window, "render")
    finally:
        # release the GPU device here, with the event loop over but the
        # interpreter still intact, rather than at shutdown
        render.backend.close()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
