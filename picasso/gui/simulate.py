"""
picasso.gui.simulate
~~~~~~~~~~~~~~~~~~~~

GUI for simulating single molecule fluorescence data.

:authors: Maximilian Thomas Strauss
:copyright: Copyright (c) 2016-2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import csv
import glob as _glob
import os
import sys
import time
from typing import Literal

import numpy as np
import pandas as pd
import matplotlib.patches as patches
from PyQt6 import QtCore, QtGui, QtWidgets

# must come after the PyQt6 import so that matplotlib's qt_compat
# selects the PyQt6 binding (picasso core no longer imports PyQt6)
from matplotlib.backends.backend_qt5agg import FigureCanvas
from matplotlib.figure import Figure
from scipy.optimize import curve_fit
from scipy.stats import norm

from .. import (
    io,
    lib,
    lib_qt,
    notifications,
    simulate,
    __version__,
    docs_url,
)
from .app import run_gui
from . import plot_style, shortcuts, theme


def fitFuncBg(x: lib.FloatArray2D, a: float, b: float) -> lib.FloatArray1D:
    """Background fitting function."""
    return (a + b * x[0]) * x[1] * x[2]


def fitFuncStd(
    x: lib.FloatArray2D, a: float, b: float, c: float
) -> lib.FloatArray1D:
    """Standard fitting function."""
    return a * x[0] * x[1] + b * x[2] + c


"DEFAULT PARAMETERS"
CURRENTROUND = 0

ADVANCEDMODE = 0  # 1 is with calibration of noise model
# The simulated emitters are saved next to each movie under its name with
# this suffix, see ``simulate.ground_truth_locs``.
GROUND_TRUTH_SUFFIX = "_ground_truth.hdf5"
# CAMERA
IMAGESIZE_DEFAULT = 32
ITIME_DEFAULT = 100
FRAMES_DEFAULT = 5000
PIXELSIZE_DEFAULT = 130
# PAINT
KON_DEFAULT = 37000000  # 5xR1 at 500 pM
IMAGERCONCENTRATION_DEFAULT = 0.5
MEANBRIGHT_DEFAULT = 280
# IMAGER
LASERPOWER_DEFAULT = 0.175  # POWER DENSITY
POWERDENSITY_CONVERSION = 20
STDFACTOR = 1.82
if ADVANCEDMODE:
    LASERPOWER_DEFAULT = 30
PSF_DEFAULT = 0.82
PHOTONRATE_DEFAULT = 53
PHOTONRATESTD_DEFAULT = 29
PHOTONBUDGET_DEFAULT = 1500000
PHOTONSLOPE_DEFAULT = 1300
PHOTONSLOPESTD_DEFAULT = 19
if ADVANCEDMODE:
    PHOTONSLOPE_DEFAULT = 1.77
    PHOTONSLOPESTD_DEFAULT = 0.97
# NOISE MODEL
LASERC_DEFAULT = 0.012063
IMAGERC_DEFAULT = 0.003195
EQA_DEFAULT = -0.002866
EQB_DEFAULT = 0.259038
EQC_DEFAULT = 13.085473
BGOFFSET_DEFAULT = 0
BGSTDOFFSET_DEFAULT = 0
# STRUCTURE
STRUCTURE1_DEFAULT = 3
STRUCTURE2_DEFAULT = 4
STRUCTURE3_DEFAULT = "20,20"
STRUCTUREYY_DEFAULT = "0,20,40,60,0,20,40,60,0,20,40,60"
STRUCTUREXX_DEFAULT = "0,20,40,0,20,40,0,20,40,0,20,40"
STRUCTUREEX_DEFAULT = "1,1,1,1,1,1,1,1,1,1,1,1"
STRUCTURE3D_DEFAULT = "0,0,0,0,0,0,0,0,0,0,0,0"
STRUCTURENO_DEFAULT = 9
STRUCTUREFRAME_DEFAULT = 6
INCORPORATION_DEFAULT = 85
# Default 3D calibration: spot widths as polynomials in z (nm). The
# coefficients were recorded in camera pixels of PIXELSIZE_DEFAULT nm and
# are converted to nm below, as in the calibration files of Picasso 1.0.
_CX_DEFAULT_PX = [
    3.1638306844743706e-17,
    -2.2103661248660896e-14,
    -9.775815406044296e-12,
    8.2178622893072e-09,
    4.91181990105529e-06,
    -0.0028759382006135654,
    1.1756537760039398,
]
_CY_DEFAULT_PX = [
    1.710907877866197e-17,
    -2.4986657766862576e-15,
    -8.405284979510355e-12,
    1.1548322314075128e-11,
    5.4270591055277476e-06,
    0.0018155881468011011,
    1.011468185618154,
]
CX_DEFAULT = [c * PIXELSIZE_DEFAULT for c in _CX_DEFAULT_PX]
CY_DEFAULT = [c * PIXELSIZE_DEFAULT for c in _CY_DEFAULT_PX]


def _mark_derived(*widgets: QtWidgets.QWidget) -> None:
    """Show values that Simulate calculates from the settings (and their
    labels) in the muted text color, apart from the settings."""
    for widget in widgets:
        widget.setForegroundRole(QtGui.QPalette.ColorRole.PlaceholderText)
        widget.setToolTip(
            (widget.toolTip() + "\n" if widget.toolTip() else "")
            + "Calculated from the settings."
        )


class Window(QtWidgets.QMainWindow):
    """Main window for the simulation GUI.

    ADVANCED_MODE set to 1 allows for more intricate noise modeling,
    based on experimental data. For more details, see the
    ``changeNoise`` method.

    ...

    Attributes
    ----------
    backgroundlevelEdit : QtWidgets.QSpinBox
        Spin box for the background level. See ``changeNoise`` for
        details on how this is translated to the number of background
        photons per frame.
    BgoffsetEdit : QtWidgets.QDoubleSpinBox
        Spin box for the background offset (photons) used for advanced
        noise modeling. See ``changeNoise`` for more details.
    BgStdoffsetEdit : QtWidgets.QDoubleSpinBox
        Spin box for the background standard deviation offset (photons)
        used for advanced noise modeling. See ``changeNoise`` for more
        details.
    camerasizeEdit : QtWidgets.QSpinBox
        Spin box for the camera size (pixels).
    canvas1, canvas2 : matplotlib.backends.backend_qt5agg.FigureCanvas
        Canvases for figure1 and figure2.
    concatExchangeEdit : QtWidgets.QCheckbox
        Check box for concatenating exchange rounds.
    currentround : int
        Current round of the simulation (Exchange-PAINT).
    cx, cy : list of floats
        Calibration coefficients.
    EquationAEdit, EquationBEdit, EquationCEdit : QtWidgets.QDoubleSpinBox
        Spin boxes for the coefficients of the background equation used
        for advanced noise modeling. See ``changeNoise`` for more
        details.
    exchangeroundsEdit : QtWidgets.QLineEdit
        Line edit for controlling the number of exchange rounds to be
        simulated.
    exportkinetics : QtWidgets.QCheckBox
        Save binding kinetics information to a .yaml file.
    figure1, figure2 : matplotlib.figure.Figure
        Figures for displaying the simulated ROI and designed structure,
        respectively.
    framesEdit : QtWidgets.QSpinBox
        Spin box for the number of frames.
    grid : QtWidgets.QGridLayout
        Grid layout for the main window.
    imagercEdit : QtWidgets.QDoubleSpinBox
        Spin box for the imager coefficient used for advanced noise
        modeling. See ``changeNoise`` for more details.
    imagerconcentrationEdit : QtWidgets.QSpinBox
        Spin box for the imager concentration (nM).
    integrationtimeEdit : QtWidgets.QSpinBox
        Spin box for the integration (exposure) time (ms).
    konEdit : QtWidgets.QSpinBox
        Spin box for k_on (M^-1 s^-1).
    lasercEdit : QtWidgets.QDoubleSpinBox
        Spin box for the laser coefficient used for advanced noise
        modeling. See ``changeNoise`` for more details.
    laserpowerEdit : QtWidgets.QDoubleSpinBox
        Spin box for the laser power density (kW cm^-2) if
        ADVANCED_MODE is set to 0, or laser power (mW) if ADVANCED_MODE
        is set to 1.
    mode3DEdit : QtWidgets.QCheckBox
        Check box for enabling 3D mode.
    photonbudgetEdit : QtWidgets.QDoubleSpinBox
        Spin box for the photon budget (photons), i.e., the number of
        photons an emitter is able to emit.
    photonsframeEdit : QtWidgets.QLabel
        Label displaying mean number of photons emitted per frame per
        molecule.
    photonrateEdit : QtWidgets.QDoubleSpinBox
        Spin box for the photon rate (photons/s). Only used if
        ADVANCED_MODE is set to 1.
    photonratestdEdit : QtWidgets.QDoubleSpinBox
        Spin box for the standard deviation of the photon rate
        (photons/s). Only used if ADVANCED_MODE is set to 1.
    photonslopeEdit : QtWidgets.QDoubleSpinBox
        Spin box for the photon detection rate
        (photons ms^-1 kW^-1 cm^2).
    photonslopemodeEdit : QtWidgets.QCheckBox
        Check box for constant photon detection rate.
    photonslopeStdEdit : QtWidgets.QDoubleSpinBox
        Spin box for the standard deviation of the photon detection rate
        (photons ms^-1 kW^-1 cm^2). Only used if ADVANCED_MODE is set to
        1.
    photonstdframeEdit : QtWidgets.QLabel
        Label displaying the standard deviation of photons per emitter
        per frame.
    pixelsizeEdit : QtWidgets.QDoubleSpinBox
        Spin box for the pixel size (nm).
    psfEdit : QtWidgets.QDoubleSpinBox
        Spin box for the point spread function (PSD) width (pixels).
    psf_fwhmEdit : QtWidgets.QLabel
        Label displaying the full width at half maximum (FWHM) of the
        point spread function (PSF) in nm.
    structure1, structure2, structure3 : QtWidgets.QLabel
        Labels for structure definitions. For example, for a grid
        structure, they display 'Columns', 'Rows' and 'Spacing X, Y',
        respectively.
    structure1Edit, structure2Edit, structure3Edit : QtWidgets.QSpinBox
        Spin boxes for determining the values of structure1, structure2
        and structure3.
    structure3Label : QtWidgets.QLabel
        Label displaying the units of structure3.
    structurecombo : QtWidgets.QComboBox()
        Combo box for selecting the type of structure simulated.
    structurenoEdit : QtWidgets.QSpinBox
        Spin box for the number of structures to simulate.
    structureMode : bool
        Whether the structure mode is active, i.e., False if handles
        are imported, True otherwise.
    structureframeEdit : QtWidgets.QSpinBox
        Spin box for the frame size to leave around the edges of the
        image.
    structureIncorporationEdit : QtWidgets.QDoubleSpinBox
        Spin box for the probability that dockings strands are
        incorporated (%).
    structurexxEdit : QtWidgets.QLineEdit
        Input window for the docking strand x positions in the
        structure (nm).
    structureyyEdit : QtWidgets.QLineEdit
        Input window for the docking strand y positions in the
        structure (nm).
    structure3DEdit : QtWidgets.QLineEdit
        Input window for the docking strand z positions in the
        structure (nm).
    structureexEdit : QtWidgets.QLineEdit
        Input window for the exchange round id of each docking strand.
    structurerandomEdit : QtWidgets.QCheckBox
        Check box for random arrangement of the structures in the
        simulated ROI.
    structurerandomOrientationEdit : QtWidgets.QCheckBox
        Check box for random orientation of docking strands.
    taubEdit : QtWidgets.QSpinBox
        Spin box for the mean bright time (ms).
    taudEdit : QtWidgets.QLabel
        Label displaying the resulting mean dark time (ms).
    totaltimeEdit : QtWidgets.QLabel
        Label for the total acquisition time.
    """

    DOCS_URL = docs_url("simulate.html")

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Picasso v{__version__}: Simulate")
        # long messages end with "..." instead of being cut off
        lib_qt.use_elided_status_bar(self)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        this_directory = os.path.dirname(os.path.realpath(__file__))
        icon_path = os.path.join(this_directory, "icons", "simulate.ico")
        icon = QtGui.QIcon(icon_path)
        self.setWindowIcon(icon)

        # the File and Simulation menus come first; initUI adds the
        # Plugins menu
        self.user_settings_dialog = lib.UserSettingsDialog(self)
        file_menu = self.menuBar().addMenu("File")
        load_action = file_menu.addAction(
            "Load settings from previous simulation..."
        )
        load_action.setShortcut(QtGui.QKeySequence.StandardKey.Open)
        load_action.triggered.connect(self.loadSettings)
        import_design_action = file_menu.addAction(
            "Import structure from Picasso: Design..."
        )
        import_design_action.setToolTip(
            "Load the .yaml file with the Picasso: Design structure."
        )
        import_design_action.triggered.connect(self.importDesign)
        import_handles_action = file_menu.addAction("Import handles...")
        import_handles_action.setToolTip(
            "Use the docking strand positions of a .yaml or .hdf5 file as "
            "the structure."
        )
        import_handles_action.triggered.connect(self.importHandles)
        load_3d_action = file_menu.addAction("Load 3D calibration...")
        load_3d_action.setToolTip(
            "Load 3D calibration coefficients from a .yaml file."
        )
        load_3d_action.triggered.connect(self.load3dCalibration)
        file_menu.addSeparator()
        picasso_settings_action = file_menu.addAction("Picasso settings...")
        picasso_settings_action.setIcon(theme.icon("picasso-settings"))
        picasso_settings_action.triggered.connect(
            self.user_settings_dialog.show
        )
        theme.add_menu_action(file_menu)
        shortcuts.add_menu_action(file_menu)
        lib.add_sound_notifications_menu(file_menu)
        plot_settings_action = file_menu.addAction("Plot settings...")
        plot_settings_action.setIcon(theme.icon("plot-settings"))
        plot_settings_action.setToolTip("Appearance of all chart windows")
        plot_settings_action.triggered.connect(
            lambda: plot_style.show_dialog()
        )
        help_action = file_menu.addAction("Help")
        help_action.setIcon(theme.icon("help"))
        help_action.triggered.connect(
            lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl(self.DOCS_URL))
        )

        simulation_menu = self.menuBar().addMenu("Simulation")
        generate_action = simulation_menu.addAction("Generate positions")
        generate_action.setShortcut("Ctrl+G")
        generate_action.setToolTip(
            "Generate the structures and their orientations again."
        )
        generate_action.triggered.connect(self.generatePositions)
        simulate_action = simulation_menu.addAction("Simulate data...")
        simulate_action.setShortcut("Ctrl+R")
        simulate_action.triggered.connect(self.simulate)
        for action, name in (
            (load_action, "open"),
            (import_design_action, "design"),
            (import_handles_action, "import-handles"),
            (load_3d_action, "view-3d"),
            (generate_action, "generate"),
            (simulate_action, "simulate"),
        ):
            action.setIcon(theme.icon(name))

        self.initUI()
        self._fit_to_contents()

    def initUI(self):  # noqa: C901
        self.currentround = CURRENTROUND
        self.structureMode = True

        containerWidget = QtWidgets.QWidget()
        scroll_box = QtWidgets.QVBoxLayout(containerWidget)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setWidget(containerWidget)
        self.setCentralWidget(scroll)
        self._container = containerWidget

        # CAMERA PARAMETERS
        camera_groupbox = QtWidgets.QGroupBox("Camera parameters")
        cgrid = QtWidgets.QGridLayout(camera_groupbox)

        camerasize = QtWidgets.QLabel("Image size")
        camerasize.setToolTip("Simulated ROI size in camera pixels.")
        integrationtime = QtWidgets.QLabel("Integration time")
        integrationtime.setToolTip("Camera exposure time per frame (ms).")
        totaltime = QtWidgets.QLabel("Total acquisition time")
        totaltime.setToolTip("Resulting total acquisition time (min).")
        frames = QtWidgets.QLabel("Frames")
        frames.setToolTip("Number of frames to simulate.")
        pixelsize = QtWidgets.QLabel("Camera pixel size")
        pixelsize.setToolTip("Size of camera pixels in nm.")

        self.camerasizeEdit = QtWidgets.QSpinBox()
        self.camerasizeEdit.setRange(1, 512)
        self.integrationtimeEdit = QtWidgets.QSpinBox()
        self.integrationtimeEdit.setRange(1, 10000)  # 1-10.000ms
        self.framesEdit = QtWidgets.QSpinBox()
        self.framesEdit.setRange(10, 100000000)  # 10-100.000.000 frames
        self.framesEdit.setSingleStep(1000)
        self.pixelsizeEdit = QtWidgets.QDoubleSpinBox()
        self.pixelsizeEdit.setRange(0.01, 10000)  # nm
        self.pixelsizeEdit.setDecimals(2)
        self.totaltimeEdit = QtWidgets.QLabel()

        # Deactivate keyboard tracking

        self.camerasizeEdit.setKeyboardTracking(False)
        self.pixelsizeEdit.setKeyboardTracking(False)

        self.camerasizeEdit.setValue(IMAGESIZE_DEFAULT)
        self.integrationtimeEdit.setValue(ITIME_DEFAULT)
        self.framesEdit.setValue(FRAMES_DEFAULT)
        self.pixelsizeEdit.setValue(PIXELSIZE_DEFAULT)

        self.integrationtimeEdit.valueChanged.connect(self.changeTime)
        self.framesEdit.valueChanged.connect(self.changeTime)
        self.camerasizeEdit.valueChanged.connect(self.generatePositions)

        self.pixelsizeEdit.valueChanged.connect(self.changeStructDefinition)
        self.pixelsizeEdit.valueChanged.connect(self.changePSF)

        cgrid.addWidget(camerasize, 1, 0)
        cgrid.addWidget(self.camerasizeEdit, 1, 1)
        cgrid.addWidget(QtWidgets.QLabel("px"), 1, 2)
        cgrid.addWidget(integrationtime, 2, 0)
        cgrid.addWidget(self.integrationtimeEdit, 2, 1)
        cgrid.addWidget(QtWidgets.QLabel("ms"), 2, 2)
        cgrid.addWidget(frames, 3, 0)
        cgrid.addWidget(self.framesEdit, 3, 1)
        totaltime_unit = QtWidgets.QLabel("min")
        cgrid.addWidget(totaltime, 4, 0)
        cgrid.addWidget(self.totaltimeEdit, 4, 1)
        cgrid.addWidget(totaltime_unit, 4, 2)
        _mark_derived(totaltime, self.totaltimeEdit, totaltime_unit)
        cgrid.addWidget(pixelsize, 5, 0)
        cgrid.addWidget(self.pixelsizeEdit, 5, 1)
        cgrid.addWidget(QtWidgets.QLabel("nm"), 5, 2)

        # PAINT PARAMETERS
        paint_groupbox = QtWidgets.QGroupBox("PAINT parameters")
        pgrid = QtWidgets.QGridLayout(paint_groupbox)

        kon = QtWidgets.QLabel("k<sub>On</sub>")
        kon.setToolTip(
            "Imager-docking strand hybridization rate constant "
            "(M<sup>−1</sup>s<sup>−1</sup>)."
        )
        imagerconcentration = QtWidgets.QLabel("Imager concentration")
        imagerconcentration.setToolTip("Concentration of imager strands (nM).")
        taud = QtWidgets.QLabel("Dark time")
        taud.setToolTip("Resulting mean dark time (ms).")
        taub = QtWidgets.QLabel("Bright time")
        taub.setToolTip("Mean bright time (ms).")

        self.konEdit = QtWidgets.QDoubleSpinBox()
        self.konEdit.setRange(1, 10000000000)
        self.konEdit.setDecimals(0)
        self.konEdit.setSingleStep(100000)
        self.imagerconcentrationEdit = QtWidgets.QDoubleSpinBox()
        self.imagerconcentrationEdit.setDecimals(4)
        self.imagerconcentrationEdit.setRange(0.0001, 1000)
        self.taudEdit = QtWidgets.QLabel()
        self.taubEdit = QtWidgets.QDoubleSpinBox()
        self.taubEdit.setRange(1, 10000)
        self.taubEdit.setDecimals(0)
        self.taubEdit.setSingleStep(10)

        self.konEdit.setValue(KON_DEFAULT)
        self.imagerconcentrationEdit.setValue(IMAGERCONCENTRATION_DEFAULT)
        self.taubEdit.setValue(MEANBRIGHT_DEFAULT)

        self.imagerconcentrationEdit.valueChanged.connect(self.changePaint)
        self.konEdit.valueChanged.connect(self.changePaint)

        pgrid.addWidget(kon, 1, 0)
        pgrid.addWidget(self.konEdit, 1, 1)
        pgrid.addWidget(QtWidgets.QLabel("M<sup>−1</sup>s<sup>−1</sup>"), 1, 2)
        pgrid.addWidget(imagerconcentration, 2, 0)
        pgrid.addWidget(self.imagerconcentrationEdit, 2, 1)
        pgrid.addWidget(QtWidgets.QLabel("nM"), 2, 2)
        taud_unit = QtWidgets.QLabel("ms")
        pgrid.addWidget(taud, 3, 0)
        pgrid.addWidget(self.taudEdit, 3, 1)
        pgrid.addWidget(taud_unit, 3, 2)
        _mark_derived(taud, self.taudEdit, taud_unit)
        pgrid.addWidget(taub, 4, 0)
        pgrid.addWidget(self.taubEdit, 4, 1)
        pgrid.addWidget(QtWidgets.QLabel("ms"), 4, 2)

        # IMAGER Parameters
        imager_groupbox = QtWidgets.QGroupBox("Imager parameters")
        igrid = QtWidgets.QGridLayout(imager_groupbox)

        laserpower = QtWidgets.QLabel("Power density")
        laserpower.setToolTip("Laser power density at the objective (kW/cm²).")
        if ADVANCEDMODE:
            laserpower = QtWidgets.QLabel("Laser power")
        psf = QtWidgets.QLabel("PSF")
        psf.setToolTip(
            "Point Spread Function (PSF) \u03c3 (standard deviation of the "
            "Gaussian) in camera pixels."
        )
        psf_fwhm = QtWidgets.QLabel("PSF (FWHM)")
        psf_fwhm.setToolTip(
            "Full Width at Half Maximum (FWHM) of the PSF in nm."
        )
        photonrate = QtWidgets.QLabel("Photon rate")
        photonsframe = QtWidgets.QLabel("Photons (frame)")
        photonsframe.setToolTip(
            "Resulting mean number of photons per emitter per frame."
        )
        photonratestd = QtWidgets.QLabel("Photon rate std")
        photonratestd.setToolTip(
            "Resulting standard deviation of photons per emitter per frame."
        )
        photonstdframe = QtWidgets.QLabel("Photons std (frame)")
        photonbudget = QtWidgets.QLabel("Photon budget")
        photonbudget.setToolTip(
            "Number of photons a molecule can emit before bleaching."
        )
        photonslope = QtWidgets.QLabel("Photon detection rate")
        photonslopeStd = QtWidgets.QLabel("Photon detection rate std")

        self.laserpowerEdit = QtWidgets.QDoubleSpinBox()
        self.laserpowerEdit.setDecimals(3)
        self.laserpowerEdit.setRange(0, 10)
        self.laserpowerEdit.setSingleStep(0.1)
        self.psfEdit = QtWidgets.QDoubleSpinBox()
        self.psfEdit.setRange(0, 3)
        self.psfEdit.setSingleStep(0.01)
        self.psf_fwhmEdit = QtWidgets.QLabel()
        # The photon rate and its std follow from the power density and
        # the photon detection rate (changeImager); their ranges and
        # decimals hold any product so that the simulation uses the
        # photons per frame shown.
        self.photonrateEdit = QtWidgets.QDoubleSpinBox()
        self.photonrateEdit.setRange(0, 1e6)
        self.photonrateEdit.setDecimals(2)
        self.photonsframeEdit = QtWidgets.QLabel()
        self.photonratestdEdit = QtWidgets.QDoubleSpinBox()
        self.photonratestdEdit.setRange(0, 1e6)
        self.photonratestdEdit.setDecimals(2)
        self.photonstdframeEdit = QtWidgets.QLabel()
        self.photonbudgetEdit = QtWidgets.QDoubleSpinBox()
        self.photonbudgetEdit.setRange(0, 100000000)
        self.photonbudgetEdit.setSingleStep(100000)
        self.photonbudgetEdit.setDecimals(0)

        self.photonslopeEdit = QtWidgets.QDoubleSpinBox()
        self.photonslopeEdit.setRange(0, 10000)
        self.photonslopeStdEdit = QtWidgets.QDoubleSpinBox()
        self.photonslopeStdEdit.setRange(0, 10000)

        self.laserpowerEdit.setValue(LASERPOWER_DEFAULT)
        self.psfEdit.setValue(PSF_DEFAULT)
        self.photonrateEdit.setValue(PHOTONRATE_DEFAULT)
        self.photonratestdEdit.setValue(PHOTONRATESTD_DEFAULT)
        self.photonbudgetEdit.setValue(PHOTONBUDGET_DEFAULT)

        self.photonslopeEdit.setValue(PHOTONSLOPE_DEFAULT)
        self.photonslopeStdEdit.setValue(PHOTONSLOPESTD_DEFAULT)

        self.psfEdit.valueChanged.connect(self.changePSF)
        self.photonrateEdit.valueChanged.connect(self.changeImager)
        self.photonratestdEdit.valueChanged.connect(self.changeImager)
        self.laserpowerEdit.valueChanged.connect(self.changeImager)
        self.photonslopeEdit.valueChanged.connect(self.changeImager)
        self.photonslopeStdEdit.valueChanged.connect(self.changeImager)

        self.cx = CX_DEFAULT
        self.cy = CY_DEFAULT

        self.photonslopemodeEdit = QtWidgets.QCheckBox(
            "Constant detection rate"
        )

        igrid.addWidget(psf, 0, 0)
        igrid.addWidget(self.psfEdit, 0, 1)
        igrid.addWidget(QtWidgets.QLabel("px"), 0, 2)
        psf_fwhm_unit = QtWidgets.QLabel("nm")
        igrid.addWidget(psf_fwhm, 1, 0)
        igrid.addWidget(self.psf_fwhmEdit, 1, 1)
        igrid.addWidget(psf_fwhm_unit, 1, 2)
        _mark_derived(psf_fwhm, self.psf_fwhmEdit, psf_fwhm_unit)

        igrid.addWidget(laserpower, 2, 0)
        igrid.addWidget(self.laserpowerEdit, 2, 1)
        if ADVANCEDMODE:
            igrid.addWidget(QtWidgets.QLabel("mW"), 2, 2)
        else:
            igrid.addWidget(QtWidgets.QLabel("kW cm<sup>-2</sup>"), 2, 2)

        igridindex = 1
        if ADVANCEDMODE:
            igrid.addWidget(photonrate, 3, 0)
            igrid.addWidget(self.photonrateEdit, 3, 1)
            igrid.addWidget(QtWidgets.QLabel("Photons ms<sup>-1</sup>"), 3, 2)

            igridindex = 0

        photonsframe_unit = QtWidgets.QLabel("Photons")
        igrid.addWidget(photonsframe, 4 - igridindex, 0)
        igrid.addWidget(self.photonsframeEdit, 4 - igridindex, 1)
        igrid.addWidget(photonsframe_unit, 4 - igridindex, 2)
        _mark_derived(photonsframe, self.photonsframeEdit, photonsframe_unit)
        igridindex = 2

        if ADVANCEDMODE:
            igrid.addWidget(photonratestd, 5, 0)
            igrid.addWidget(self.photonratestdEdit, 5, 1)
            igrid.addWidget(QtWidgets.QLabel("Photons ms<sup>-1</sup>"), 5, 2)
            igridindex = 0

        photonstdframe_unit = QtWidgets.QLabel("Photons")
        igrid.addWidget(photonstdframe, 6 - igridindex, 0)
        igrid.addWidget(self.photonstdframeEdit, 6 - igridindex, 1)
        igrid.addWidget(photonstdframe_unit, 6 - igridindex, 2)
        _mark_derived(
            photonstdframe, self.photonstdframeEdit, photonstdframe_unit
        )
        igrid.addWidget(photonbudget, 7 - igridindex, 0)
        igrid.addWidget(self.photonbudgetEdit, 7 - igridindex, 1)
        igrid.addWidget(QtWidgets.QLabel("Photons"), 7 - igridindex, 2)
        igrid.addWidget(photonslope, 8 - igridindex, 0)
        igrid.addWidget(self.photonslopeEdit, 8 - igridindex, 1)

        photonslopeUnit = QtWidgets.QLabel(
            "Photons ms<sup>-1</sup> kW<sup>-1</sup> cm<sup>2</sup>"
        )
        photonslopeUnit.setWordWrap(True)
        igrid.addWidget(photonslopeUnit, 8 - igridindex, 2)

        igrid.addWidget(self.photonslopemodeEdit, 9 - igridindex, 0, 1, 2)

        if ADVANCEDMODE:
            igrid.addWidget(photonslopeStd, 10 - igridindex, 0)
            igrid.addWidget(self.photonslopeStdEdit, 10 - igridindex, 1)
            igrid.addWidget(
                QtWidgets.QLabel(
                    "Photons ms<sup>-1</sup> kW<sup>-1</sup> cm<sup>2</sup>"
                ),
                10 - igridindex,
                2,
            )

        if not ADVANCEDMODE:
            backgroundframesimple = QtWidgets.QLabel("Background (frame)")
            self.backgroundframesimpleEdit = QtWidgets.QLabel()
            igrid.addWidget(backgroundframesimple, 12 - igridindex, 0)
            igrid.addWidget(self.backgroundframesimpleEdit, 12 - igridindex, 1)
            _mark_derived(
                backgroundframesimple, self.backgroundframesimpleEdit
            )

        # Make a spinbox for adjusting the background level
        backgroundlevel = QtWidgets.QLabel("Background level")
        backgroundlevel.setToolTip(
            "Amount of background photons per pixel per frame (arb. units)."
        )

        self.backgroundlevelEdit = QtWidgets.QSpinBox()
        self.backgroundlevelEdit.setRange(1, 100)

        igrid.addWidget(backgroundlevel, 11 - igridindex, 0)
        igrid.addWidget(self.backgroundlevelEdit, 11 - igridindex, 1)
        self.backgroundlevelEdit.valueChanged.connect(self.changeNoise)

        # NOISE MODEL
        noise_groupbox = QtWidgets.QGroupBox("Noise model")
        ngrid = QtWidgets.QGridLayout(noise_groupbox)

        laserc = QtWidgets.QLabel("Laser coefficient")
        imagerc = QtWidgets.QLabel("Imager coefficient")

        EquationA = QtWidgets.QLabel("Equation A")
        EquationB = QtWidgets.QLabel("Equation B")
        EquationC = QtWidgets.QLabel("Equation C")

        Bgoffset = QtWidgets.QLabel("Background offset")
        BgStdoffset = QtWidgets.QLabel("Background std offset")

        backgroundframe = QtWidgets.QLabel("Background (frame)")
        backgroundframe.setToolTip(
            "Resulting mean number of background photons per frame per pixel."
        )
        noiseLabel = QtWidgets.QLabel("Noise (frame)")

        self.lasercEdit = QtWidgets.QDoubleSpinBox()
        self.lasercEdit.setRange(0, 100000)
        self.lasercEdit.setDecimals(6)

        self.imagercEdit = QtWidgets.QDoubleSpinBox()
        self.imagercEdit.setRange(0, 100000)
        self.imagercEdit.setDecimals(6)

        self.EquationBEdit = QtWidgets.QDoubleSpinBox()
        self.EquationBEdit.setRange(-100000, 100000)
        self.EquationBEdit.setDecimals(6)

        self.EquationAEdit = QtWidgets.QDoubleSpinBox()
        self.EquationAEdit.setRange(-100000, 100000)
        self.EquationAEdit.setDecimals(6)

        self.EquationCEdit = QtWidgets.QDoubleSpinBox()
        self.EquationCEdit.setRange(-100000, 100000)
        self.EquationCEdit.setDecimals(6)

        self.lasercEdit.setValue(LASERC_DEFAULT)
        self.imagercEdit.setValue(IMAGERC_DEFAULT)

        self.EquationAEdit.setValue(EQA_DEFAULT)
        self.EquationBEdit.setValue(EQB_DEFAULT)
        self.EquationCEdit.setValue(EQC_DEFAULT)

        self.BgoffsetEdit = QtWidgets.QDoubleSpinBox()
        self.BgoffsetEdit.setRange(-100000, 100000)
        self.BgoffsetEdit.setDecimals(6)

        self.BgStdoffsetEdit = QtWidgets.QDoubleSpinBox()
        self.BgStdoffsetEdit.setRange(-100000, 100000)
        self.BgStdoffsetEdit.setDecimals(6)

        for button in [
            self.lasercEdit,
            self.imagercEdit,
            self.EquationAEdit,
            self.EquationBEdit,
            self.EquationCEdit,
        ]:
            button.valueChanged.connect(self.changeNoise)

        backgroundframe = QtWidgets.QLabel("Background (frame)")
        noiseLabel = QtWidgets.QLabel("Noise (frame)")

        self.backgroundframeEdit = QtWidgets.QLabel()
        self.noiseEdit = QtWidgets.QLabel()

        tags = [
            laserc,
            imagerc,
            EquationA,
            EquationB,
            EquationC,
            Bgoffset,
            BgStdoffset,
            backgroundframe,
            noiseLabel,
        ]
        buttons = [
            self.lasercEdit,
            self.imagercEdit,
            self.EquationAEdit,
            self.EquationBEdit,
            self.EquationCEdit,
            self.BgoffsetEdit,
            self.BgStdoffsetEdit,
            self.backgroundframeEdit,
            self.noiseEdit,
        ]

        for i, tag in enumerate(tags):
            ngrid.addWidget(tag, i, 0)
            ngrid.addWidget(buttons[i], i, 1)
        _mark_derived(
            backgroundframe,
            self.backgroundframeEdit,
            noiseLabel,
            self.noiseEdit,
        )

        calibrateNoiseButton = QtWidgets.QPushButton("Calibrate noise model")
        calibrateNoiseButton.clicked.connect(self.calibrateNoise)
        importButton = QtWidgets.QPushButton("Import from experiment (.hdf5)")
        importButton.clicked.connect(self.importhdf5)

        ngrid.addWidget(calibrateNoiseButton, 10, 0, 1, 3)
        ngrid.addWidget(importButton, 11, 0, 1, 3)

        # HANDLE DEFINTIIONS
        structureIncorporation = QtWidgets.QLabel("Incorporation")
        structureIncorporation.setToolTip(
            "Probability that docking strands are incorporated (%)"
        )
        self.structureIncorporationEdit = QtWidgets.QDoubleSpinBox()
        self.structureIncorporationEdit.setKeyboardTracking(False)
        self.structureIncorporationEdit.setRange(1, 100)
        self.structureIncorporationEdit.setDecimals(0)
        self.structureIncorporationEdit.setValue(INCORPORATION_DEFAULT)

        handles_groupbox = QtWidgets.QGroupBox("Handles")
        hgrid = QtWidgets.QGridLayout(handles_groupbox)

        hgrid.addWidget(structureIncorporation, 0, 0)
        hgrid.addWidget(self.structureIncorporationEdit, 0, 1)
        hgrid.addWidget(QtWidgets.QLabel("%"), 0, 2)

        # 3D Settings
        self.mode3DEdit = QtWidgets.QCheckBox("Simulate 3D")
        self.mode3DEdit.setToolTip(
            "Simulate 3D data with the 3D calibration\n"
            "(File > Load 3D calibration...)."
        )
        threed_groupbox = QtWidgets.QGroupBox("3D")
        tgrid = QtWidgets.QGridLayout(threed_groupbox)
        tgrid.addWidget(self.mode3DEdit, 0, 0)

        # STRUCTURE DEFINITIONS
        structure_groupbox = QtWidgets.QGroupBox("Structure")
        sgrid = QtWidgets.QGridLayout(structure_groupbox)

        structureno = QtWidgets.QLabel("Number of structures")
        structureno.setToolTip("Number of structures to simulate in the ROI.")
        structureframe = QtWidgets.QLabel("Frame")
        structureframe.setToolTip(
            "Frame size to leave around the edges of the ROI (pixels)."
        )

        self.structure1 = QtWidgets.QLabel("Columns")
        self.structure2 = QtWidgets.QLabel("Rows")
        self.structure3 = QtWidgets.QLabel("Spacing X, Y")
        self.structure3Label = QtWidgets.QLabel("nm")

        structurexx = QtWidgets.QLabel("Structure X")
        structurexx.setToolTip(
            "X positions of docking strands in the structure in nm."
        )
        structureyy = QtWidgets.QLabel("Structure Y")
        structureyy.setToolTip(
            "Y positions of docking strands in the structure in nm."
        )
        structure3d = QtWidgets.QLabel("Structure Z")
        structure3d.setToolTip(
            "Z positions of docking strands in the structure in nm."
        )
        structureex = QtWidgets.QLabel("Exchange labels")
        structureex.setToolTip("Exchange round IDs for docking strands.")

        structurecomboLabel = QtWidgets.QLabel("Type")
        structurecomboLabel.setToolTip("Type of structure to simulate.")

        self.structurenoEdit = QtWidgets.QSpinBox()
        self.structurenoEdit.setRange(1, 1000)
        self.structureframeEdit = QtWidgets.QSpinBox()
        self.structureframeEdit.setRange(4, 16)
        self.structurexxEdit = QtWidgets.QLineEdit(STRUCTUREXX_DEFAULT)
        self.structureyyEdit = QtWidgets.QLineEdit(STRUCTUREYY_DEFAULT)
        self.structureexEdit = QtWidgets.QLineEdit(STRUCTUREEX_DEFAULT)
        self.structure3DEdit = QtWidgets.QLineEdit(STRUCTURE3D_DEFAULT)

        self.structurecombo = QtWidgets.QComboBox()
        for entry in ["Grid", "Circle", "Custom"]:
            self.structurecombo.addItem(entry)

        self.structure1Edit = QtWidgets.QSpinBox()
        self.structure1Edit.setKeyboardTracking(False)
        self.structure1Edit.setRange(1, 1000)
        self.structure1Edit.setValue(STRUCTURE1_DEFAULT)
        self.structure2Edit = QtWidgets.QSpinBox()
        self.structure2Edit.setKeyboardTracking(False)
        self.structure2Edit.setRange(1, 1000)
        self.structure2Edit.setValue(STRUCTURE2_DEFAULT)
        self.structure3Edit = QtWidgets.QLineEdit(STRUCTURE3_DEFAULT)

        self.structure1Edit.valueChanged.connect(self.changeStructDefinition)
        self.structure2Edit.valueChanged.connect(self.changeStructDefinition)
        self.structure3Edit.returnPressed.connect(self.changeStructDefinition)

        self.structurenoEdit.setValue(STRUCTURENO_DEFAULT)
        self.structureframeEdit.setValue(STRUCTUREFRAME_DEFAULT)

        self.structurenoEdit.setKeyboardTracking(False)
        self.structureframeEdit.setKeyboardTracking(False)

        self.structurexxEdit.returnPressed.connect(self.generatePositions)
        self.structureyyEdit.returnPressed.connect(self.generatePositions)
        self.structureexEdit.returnPressed.connect(self.generatePositions)
        self.structure3DEdit.returnPressed.connect(self.generatePositions)

        self.structurenoEdit.valueChanged.connect(self.generatePositions)
        self.structureframeEdit.valueChanged.connect(self.generatePositions)

        self.structurerandomOrientationEdit = QtWidgets.QCheckBox(
            "Random orientation"
        )
        self.structurerandomOrientationEdit.setToolTip(
            "Randomly rotate the simulated structures?"
        )
        self.structurerandomEdit = QtWidgets.QCheckBox("Random arrangement")
        self.structurerandomEdit.setToolTip(
            "Randomly arrange the structures in the simulated ROI?"
        )

        self.structurerandomEdit.stateChanged.connect(self.generatePositions)
        self.structurerandomOrientationEdit.stateChanged.connect(
            self.generatePositions
        )
        self.structureIncorporationEdit.valueChanged.connect(
            self.generatePositions
        )

        self.structurecombo.currentIndexChanged.connect(
            self.changeStructureType
        )

        sgrid.addWidget(structureno, 1, 0)
        sgrid.addWidget(self.structurenoEdit, 1, 1)
        sgrid.addWidget(structureframe, 2, 0)
        sgrid.addWidget(self.structureframeEdit, 2, 1)
        sgrid.addWidget(QtWidgets.QLabel("px"), 2, 2)
        sgrid.addWidget(structurecomboLabel)
        sgrid.addWidget(self.structurecombo, 3, 1)

        sgrid.addWidget(self.structure1, 4, 0)
        sgrid.addWidget(self.structure1Edit, 4, 1)
        sgrid.addWidget(self.structure2, 5, 0)
        sgrid.addWidget(self.structure2Edit, 5, 1)
        sgrid.addWidget(self.structure3, 6, 0)
        sgrid.addWidget(self.structure3Edit, 6, 1)
        sgrid.addWidget(self.structure3Label, 6, 2)

        sgrid.addWidget(structurexx, 7, 0)
        sgrid.addWidget(self.structurexxEdit, 7, 1)
        sgrid.addWidget(QtWidgets.QLabel("nm"), 7, 2)
        sgrid.addWidget(structureyy, 8, 0)
        sgrid.addWidget(self.structureyyEdit, 8, 1)
        sgrid.addWidget(QtWidgets.QLabel("nm"), 8, 2)
        sindex = 0

        sgrid.addWidget(structure3d, 9, 0)
        sgrid.addWidget(self.structure3DEdit, 9, 1)
        sindex = 1

        sgrid.addWidget(structureex, 9 + sindex, 0)
        sgrid.addWidget(self.structureexEdit, 9 + sindex, 1)

        sindex += -1
        sgrid.addWidget(self.structurerandomEdit, 11 + sindex, 0, 1, 2)
        sgrid.addWidget(
            self.structurerandomOrientationEdit, 12 + sindex, 0, 1, 2
        )

        sindex += -2

        editStructureButton = QtWidgets.QPushButton("Edit structure...")
        editStructureButton.setToolTip(
            "Edit the positions and exchange labels of the docking "
            "strands in a table."
        )
        editStructureButton.clicked.connect(self.editStructure)
        sgrid.addWidget(editStructureButton, 15 + sindex, 0, 1, 3)

        generateButton = QtWidgets.QPushButton("Generate positions")
        generateButton.setIcon(theme.icon("generate"))
        generateButton.setToolTip(
            "Generate the structures and their orientations again."
        )
        generateButton.clicked.connect(self.generatePositions)
        sgrid.addWidget(generateButton, 17 + sindex, 0, 1, 3)

        # SIMULATION SETTINGS
        simulation_groupbox = QtWidgets.QGroupBox("Simulation")
        simgrid = QtWidgets.QGridLayout(simulation_groupbox)
        self.exchangeroundsEdit = QtWidgets.QLineEdit("1")
        self.exchangeroundsEdit.setToolTip(
            "Exchange rounds to simulate, separated by commas, e.g., 1,2."
        )
        self.conroundsEdit = QtWidgets.QSpinBox()
        self.conroundsEdit.setRange(1, 1000)
        self.conroundsEdit.setToolTip(
            "Number of rounds to concatenate into one movie."
        )
        self.concatExchangeEdit = QtWidgets.QCheckBox(
            "Concatenate exchange rounds"
        )
        self.exportkinetics = QtWidgets.QCheckBox("Export kinetic data")
        self.exportkinetics.setToolTip(
            "Save the simulated binding kinetics next to the movie."
        )
        simgrid.addWidget(QtWidgets.QLabel("Exchange rounds"), 0, 0)
        simgrid.addWidget(self.exchangeroundsEdit, 0, 1)
        simgrid.addWidget(QtWidgets.QLabel("Concatenated rounds"), 1, 0)
        simgrid.addWidget(self.conroundsEdit, 1, 1)
        simgrid.addWidget(self.concatExchangeEdit, 2, 0, 1, 2)
        simgrid.addWidget(self.exportkinetics, 3, 0, 1, 2)

        self.changeTime()
        self.changeImager()  # the photon rate of the defaults
        self.changePSF()
        self.changeNoise()
        self.changePaint()

        pos_groupbox = QtWidgets.QGroupBox("Positions")
        pos_groupbox.setToolTip("Positions of docking strands across the ROI.")
        str_groupbox = QtWidgets.QGroupBox("Structure preview")
        str_groupbox.setToolTip("Example structure preview.")

        posgrid = QtWidgets.QGridLayout(pos_groupbox)
        strgrid = QtWidgets.QGridLayout(str_groupbox)

        self.figure1 = Figure(figsize=(2, 2), constrained_layout=True)
        self.ax1 = self.figure1.add_subplot(111)
        self.figure2 = Figure(figsize=(2, 2), constrained_layout=True)
        self.ax2 = self.figure2.add_subplot(111)
        self.canvas1 = FigureCanvas(self.figure1)
        csize = 180
        self.canvas1.setMinimumSize(csize, csize)

        self.canvas2 = FigureCanvas(self.figure2)
        self.canvas2.setMinimumSize(csize, csize)
        # the previews take the shared chart style and are redrawn from
        # the last drawn data when it changes
        self.plot_style = plot_style.current()
        self._positions_preview = None
        self._structure_preview = None
        self._noise_model_window = None
        self._experiment_window = None
        plot_style.hub().changed.connect(self._on_plot_style_changed)

        posgrid.addWidget(self.canvas1)
        strgrid.addWidget(self.canvas2)

        # two columns of settings that are laid out independently, so
        # that neither leaves gaps next to the other
        columns = QtWidgets.QHBoxLayout()
        scroll_box.addLayout(columns)
        if ADVANCEDMODE:
            boxes = (
                (
                    pos_groupbox,
                    structure_groupbox,
                    handles_groupbox,
                    threed_groupbox,
                ),
                (str_groupbox, imager_groupbox, paint_groupbox),
                (camera_groupbox, noise_groupbox, simulation_groupbox),
            )
        else:
            boxes = (
                (
                    pos_groupbox,
                    structure_groupbox,
                    handles_groupbox,
                    threed_groupbox,
                    camera_groupbox,
                ),
                (
                    str_groupbox,
                    imager_groupbox,
                    paint_groupbox,
                    simulation_groupbox,
                ),
            )
        for column_boxes in boxes:
            column = QtWidgets.QVBoxLayout()
            for box in column_boxes:
                column.addWidget(box)
            column.addStretch(1)
            columns.addLayout(column, 1)

        # help, progress and the main action
        bottom = QtWidgets.QHBoxLayout()
        bottom.addWidget(lib.HelpButton(self.DOCS_URL))
        self.mainpbar = QtWidgets.QProgressBar(self)
        # shown while a simulation runs
        self.mainpbar.hide()
        bottom.addWidget(self.mainpbar, 1)
        # keeps the button on the right while there is no progress bar
        bottom.addStretch(1)
        self._bottom = bottom
        simulateButton = QtWidgets.QPushButton("Simulate data")
        simulateButton.setIcon(theme.icon("simulate"))
        simulateButton.setToolTip("Simulate the movie and save it.")
        simulateButton.setDefault(True)
        simulateButton.setAutoDefault(False)
        simulateButton.clicked.connect(self.simulate)
        bottom.addWidget(simulateButton)
        scroll_box.addLayout(bottom)

        # CALL FUNCTIONS
        self.generatePositions()
        self.mainpbar.setValue(0)
        self.statusBar().showMessage("Simulate ready.")

        menu_bar = self.menuBar()
        self.plugin_menu = menu_bar.addMenu("Plugins")  # do not delete
        shortcuts.install(self, "Simulate")

    def editStructure(self) -> None:
        """Edit the docking strands of the structure in a table. The
        structure type becomes "Custom", so that the edits are kept."""
        xx, yy, ex, zz = self.readStructure()
        dialog = StructureEditDialog(xx, yy, zz, ex, parent=self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        xx, yy, zz, ex = dialog.values()
        self.structurecombo.setCurrentIndex(2)  # Custom
        for edit, values in (
            (self.structurexxEdit, xx),
            (self.structureyyEdit, yy),
            (self.structure3DEdit, zz),
            (self.structureexEdit, ex),
        ):
            edit.setText(",".join(f"{v:g}" for v in values))
        self.generatePositions()

    #: Default height of the window (px); the contents scroll if they
    #: need more.
    DEFAULT_HEIGHT = 900

    def _fit_to_contents(self) -> None:
        """Size the window to the width of its contents and to
        ``DEFAULT_HEIGHT``, at most to the screen."""
        hint = self._container.sizeHint()
        style = self.style()
        width = hint.width() + style.pixelMetric(
            QtWidgets.QStyle.PixelMetric.PM_ScrollBarExtent
        )
        # menu bar and status bar
        height = min(hint.height() + 60, self.DEFAULT_HEIGHT)
        screen = QtWidgets.QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            width = min(width, available.width() - 50)
            height = min(height, available.height() - 50)
        self.resize(width, height)

    def load3dCalibration(self) -> None:
        """Load 3D calibration data from a YAML file."""
        dir = None
        path, ext = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load 3d calibration", directory=dir, filter="*.yaml"
        )
        if path:
            try:
                # spot widths in nm; a calibration from before Picasso 1.0
                # (camera pixels) is converted with the camera pixel size
                z_calibration = io.load_calibration(
                    path, pixelsize=self.pixelsizeEdit.value()
                )
            except lib.FILE_LOAD_ERRORS as error:
                lib.show_load_error(self, path, error)
                return
            self.cx = [_ for _ in z_calibration["X Coefficients"]]
            self.cy = [_ for _ in z_calibration["Y Coefficients"]]
            self.statusBar().showMessage("Calibration loaded from: " + path)

    def changeTime(self) -> None:
        """Update the total acquisition time based on the current
        settings."""
        laserpower = self.laserpowerEdit.value()
        itime = self.integrationtimeEdit.value()
        frames = self.framesEdit.value()
        totaltime = itime * frames / 1000 / 60
        totaltime = round(totaltime * 100) / 100
        self.totaltimeEdit.setText(str(totaltime))

        photonslope = self.photonslopeEdit.value()
        photonslopestd = photonslope / STDFACTOR
        if ADVANCEDMODE:
            photonslopestd = self.photonslopeStdEdit.value()
        photonrate = photonslope * laserpower
        photonratestd = photonslopestd * laserpower

        photonsframe = round(photonrate * itime)
        photonsframestd = round(photonratestd * itime)

        self.photonsframeEdit.setText(str(photonsframe))
        self.photonstdframeEdit.setText(str(photonsframestd))

        self.changeNoise()

    def changePaint(self) -> None:
        """Calculate the mean dark time given the current settings and
        updates noise/background."""
        kon = self.konEdit.value()
        imagerconcentration = self.imagerconcentrationEdit.value()
        taud = round(1 / (kon * imagerconcentration * 1 / 10**9) * 1000)
        self.taudEdit.setText(str(taud))
        self.changeNoise()

    def changePSF(self) -> None:
        """Update the PSF (Point Spread Function) based on the current
        settings."""
        psf = self.psfEdit.value()
        pixelsize = self.pixelsizeEdit.value()
        psf_fwhm = round(psf * pixelsize * 2.355)
        self.psf_fwhmEdit.setText(str(psf_fwhm))

    def changeImager(self) -> None:
        """Update photon rate and noise given the current settings."""
        laserpower = self.laserpowerEdit.value()

        itime = self.integrationtimeEdit.value()
        photonslope = self.photonslopeEdit.value()
        photonslopestd = photonslope / STDFACTOR
        if ADVANCEDMODE:
            photonslopestd = self.photonslopeStdEdit.value()
        photonrate = photonslope * laserpower
        photonratestd = photonslopestd * laserpower

        photonsframe = round(photonrate * itime)
        photonsframestd = round(photonratestd * itime)

        self.photonsframeEdit.setText(str(photonsframe))
        self.photonstdframeEdit.setText(str(photonsframestd))

        self.photonrateEdit.setValue((photonrate))
        self.photonratestdEdit.setValue((photonratestd))
        self.changeNoise()

    def changeNoise(self) -> None:
        """Update the noise and background level based on the current
        settings."""
        itime = self.integrationtimeEdit.value()
        imagerconcentration = self.imagerconcentrationEdit.value()
        laserpower = self.laserpowerEdit.value() * POWERDENSITY_CONVERSION
        bglevel = self.backgroundlevelEdit.value()
        if ADVANCEDMODE:
            # NEW NOISE MODEL
            laserc = self.lasercEdit.value()
            imagerc = self.imagercEdit.value()
            bgoffset = self.BgoffsetEdit.value()
            bgmodel = (
                laserc + imagerc * imagerconcentration
            ) * laserpower * itime + bgoffset
            equationA = self.EquationAEdit.value()
            equationB = self.EquationBEdit.value()
            equationC = self.EquationCEdit.value()
            bgstdoffset = self.BgStdoffsetEdit.value()
            bgmodelstd = (
                equationA * laserpower * itime
                + equationB * bgmodel
                + equationC
                + bgstdoffset * bglevel
            )
            self.backgroundframeEdit.setText(str(int(bgmodel)))
            self.noiseEdit.setText(str(int(bgmodelstd)))
        else:
            bgmodel = (
                (LASERC_DEFAULT + IMAGERC_DEFAULT * imagerconcentration)
                * laserpower
                * itime
                * bglevel
            )
            self.backgroundframesimpleEdit.setText(str(int(bgmodel)))

    def changeStructureType(self) -> None:
        """Update the structure input and parameters based on the
        current settings."""
        typeindex = self.structurecombo.currentIndex()
        # TYPEINDEX: 0 = GRID, 1 = CIRCLE, 2 = CUSTOM, 3 = Handles

        if typeindex == 0:
            self.structure1.show()
            self.structure2.show()
            self.structure3.show()
            self.structure1Edit.show()
            self.structure2Edit.show()
            self.structure3Edit.show()
            self.structure3Label.show()
            self.structure1.setText("Columns")
            self.structure2.setText("Rows")
            self.structure3.setText("Spacing X, Y")
            self.structure1Edit.setValue(3)
            self.structure2Edit.setValue(4)
            self.structure3Edit.setText("20,20")
        elif typeindex == 1:
            self.structure1.show()
            self.structure2.show()
            self.structure3.show()
            self.structure1Edit.show()
            self.structure2Edit.show()
            self.structure3Edit.show()
            self.structure3Label.show()
            self.structure1.hide()
            self.structure2.setText("Number of labels")
            self.structure3.setText("Diameter")
            self.structure1Edit.hide()
            self.structure2Edit.setValue(12)
            self.structure3Edit.setText("100")
        elif typeindex == 2:
            self.structure1.hide()
            self.structure2.hide()
            self.structure3.hide()
            self.structure1Edit.hide()
            self.structure2Edit.hide()
            self.structure3Edit.hide()
            self.structure3Label.hide()
        elif typeindex == 3:
            self.structure1.hide()
            self.structure2.hide()
            self.structure3.hide()
            self.structure1Edit.hide()
            self.structure2Edit.hide()
            self.structure3Edit.hide()
            self.structure3Label.hide()
            self.structure3Label.hide()

        self.changeStructDefinition()

    def _changeStructDefinitionGrid(self) -> None:
        rows = self.structure1Edit.value()
        cols = self.structure2Edit.value()

        spacingtxt = np.asarray((self.structure3Edit.text()).split(","))
        try:
            spacingx = float(spacingtxt[0])
        except ValueError:
            spacingx = 1
        if spacingtxt.size > 1:
            try:
                spacingy = float(spacingtxt[1])
            except ValueError:
                spacingy = 1
        else:
            spacingy = 1

        structurexx = ""
        structureyy = ""
        structureex = ""
        structure3d = ""

        for i in range(0, rows):
            for j in range(0, cols):
                structurexx = structurexx + str(i * spacingx) + ","
                structureyy = structureyy + str(j * spacingy) + ","
                structureex = structureex + "1,"
                structure3d = structure3d + "0,"

        structurexx = structurexx[:-1]
        structureyy = structureyy[:-1]
        structureex = structureex[:-1]
        structure3d = structure3d[:-1]

        self.structurexxEdit.setText(structurexx)
        self.structureyyEdit.setText(structureyy)
        self.structureexEdit.setText(structureex)
        self.structure3DEdit.setText(structure3d)
        self.generatePositions()

    def _changeStructDefinitionCircle(self) -> None:
        labels = self.structure2Edit.value()
        diametertxt = np.asarray((self.structure3Edit.text()).split(","))
        try:
            diameter = float(diametertxt[0])
        except ValueError:
            diameter = 100

        twopi = 2 * 3.1415926535

        # not np.arange, whose rounding may add a label at 2 pi
        circdata = np.linspace(0, twopi, labels, endpoint=False)

        xxval = np.round(np.cos(circdata) * diameter / 2 * 100) / 100
        yyval = np.round(np.sin(circdata) * diameter / 2 * 100) / 100

        structurexx = ""
        structureyy = ""
        structureex = ""
        structure3d = ""

        for i in range(0, xxval.size):
            structurexx = structurexx + str(xxval[i]) + ","
            structureyy = structureyy + str(yyval[i]) + ","
            structureex = structureex + "1,"
            structure3d = structure3d + "0,"

        structurexx = structurexx[:-1]
        structureyy = structureyy[:-1]
        structureex = structureex[:-1]
        structure3d = structure3d[:-1]

        self.structurexxEdit.setText(structurexx)
        self.structureyyEdit.setText(structureyy)
        self.structureexEdit.setText(structureex)
        self.structure3DEdit.setText(structure3d)
        self.generatePositions()

    def changeStructDefinition(self) -> None:
        """Update the structure definition based on the current
        settings."""
        typeindex = self.structurecombo.currentIndex()

        if typeindex == 0:  # grid
            self._changeStructDefinitionGrid()
        elif typeindex == 1:  # CIRCLE
            self._changeStructDefinitionCircle()

        elif typeindex == 2:  # Custom
            self.generatePositions()

        elif typeindex == 3:  # Handles
            print("Handles will be displayed..")

    def keyPressEvent(self, e: QtGui.QKeyEvent) -> None:
        if e.key() == QtCore.Qt.Key.Key_Escape:
            self.close()

    def vectorToString(self, x: lib.FloatArray1D) -> str:
        """Convert a numpy array to a comma-separated string."""
        x_arrstr = np.char.mod("%f", x)
        x_str = ",".join(x_arrstr)
        return x_str

    def _read_simulate_params(self) -> dict:
        """Read all simulation parameters from the UI widgets."""
        structureNo = self.structurenoEdit.value()
        structureFrame = self.structureframeEdit.value()
        structureIncorporation = self.structureIncorporationEdit.value()
        structureArrangement = int(self.structurerandomEdit.isChecked())
        structureOrientation = int(
            self.structurerandomOrientationEdit.isChecked()
        )
        structurex = self.structurexxEdit.text()
        structurey = self.structureyyEdit.text()
        structureextxt = self.structureexEdit.text()
        structure3dtxt = self.structure3DEdit.text()

        kon = self.konEdit.value()
        imagerconcentration = self.imagerconcentrationEdit.value()
        taub = self.taubEdit.value()
        taud = int(self.taudEdit.text())

        psf = self.psfEdit.value()
        photonrate = self.photonrateEdit.value()
        photonratestd = self.photonratestdEdit.value()
        photonbudget = self.photonbudgetEdit.value()
        laserpower = self.laserpowerEdit.value()
        photonslope = self.photonslopeEdit.value()
        photonslopeStd = photonslope / STDFACTOR
        if ADVANCEDMODE:
            photonslopeStd = self.photonslopeStdEdit.value()
        if self.photonslopemodeEdit.isChecked():
            photonratestd = 0

        imagesize = self.camerasizeEdit.value()
        itime = self.integrationtimeEdit.value()
        frames = self.framesEdit.value()
        pixelsize = self.pixelsizeEdit.value()

        if ADVANCEDMODE:
            background = int(self.backgroundframeEdit.text())
            noise = int(self.noiseEdit.text())
            laserc = self.lasercEdit.value()
            imagerc = self.imagercEdit.value()
            bgoffset = self.BgoffsetEdit.value()
            equationA = self.EquationAEdit.value()
            equationB = self.EquationBEdit.value()
            equationC = self.EquationCEdit.value()
            bgstdoffset = self.BgStdoffsetEdit.value()
        else:
            background = int(self.backgroundframesimpleEdit.text())
            noise = np.sqrt(background)
            laserc = LASERC_DEFAULT
            imagerc = IMAGERC_DEFAULT
            bgoffset = BGOFFSET_DEFAULT
            equationA = EQA_DEFAULT
            equationB = EQB_DEFAULT
            equationC = EQC_DEFAULT
            bgstdoffset = BGSTDOFFSET_DEFAULT

        return {
            "structureNo": structureNo,
            "structureFrame": structureFrame,
            "structureIncorporation": structureIncorporation,
            "structureArrangement": structureArrangement,
            "structureOrientation": structureOrientation,
            "structurex": structurex,
            "structurey": structurey,
            "structureextxt": structureextxt,
            "structure3dtxt": structure3dtxt,
            "kon": kon,
            "imagerconcentration": imagerconcentration,
            "taub": taub,
            "taud": taud,
            "psf": psf,
            "photonrate": photonrate,
            "photonratestd": photonratestd,
            "photonbudget": photonbudget,
            "laserpower": laserpower,
            "photonslope": photonslope,
            "photonslopeStd": photonslopeStd,
            "imagesize": imagesize,
            "itime": itime,
            "frames": frames,
            "pixelsize": pixelsize,
            "background": background,
            "noise": noise,
            "laserc": laserc,
            "imagerc": imagerc,
            "bgoffset": bgoffset,
            "equationA": equationA,
            "equationB": equationB,
            "equationC": equationC,
            "bgstdoffset": bgstdoffset,
        }

    def _distribute_photons(
        self, partstruct: np.ndarray, params: dict
    ) -> tuple:
        """Distribute photons across binding sites."""
        frames = params["frames"]
        itime = params["itime"]
        taud = params["taud"]
        taub = params["taub"]
        photonrate = params["photonrate"]
        photonratestd = params["photonratestd"]
        photonbudget = params["photonbudget"]

        nsites = partstruct.shape[1]
        photondist = np.zeros((nsites, frames), dtype=int)
        spotkinetics = np.zeros((nsites, 4), dtype=float)
        timetrace = {}

        for i in range(nsites):
            p_temp, t_temp, k_temp = simulate.distribute_photons(
                partstruct,
                itime,
                frames,
                taud,
                taub,
                photonrate,
                photonratestd,
                photonbudget,
            )
            photondist[i, :] = p_temp
            spotkinetics[i, :] = k_temp
            timetrace[i] = self.vectorToString(t_temp)
            outputmsg = (
                "Distributing photons ... "
                + str(np.round(i / nsites * 1000) / 10)
                + " %"
            )
            self.statusBar().showMessage(outputmsg)
            self.mainpbar.setValue(int(np.round(i / nsites * 1000) / 10))

        return photondist, spotkinetics, timetrace

    def _render_movie_frames(
        self,
        photondist: np.ndarray,
        partstruct: np.ndarray,
        params: dict,
        mode3Dstate: int,
    ) -> np.ndarray:
        """Render all movie frames with progress updates."""
        frames = params["frames"]
        imagesize = params["imagesize"]
        psf = params["psf"]
        photonrate = params["photonrate"]
        background = params["background"]
        noise = params["noise"]

        movie = np.zeros(shape=(frames, imagesize, imagesize))
        app = QtCore.QCoreApplication.instance()
        for runner in range(frames):
            movie[runner, :, :] = simulate.convert_movie(
                runner,
                photondist,
                partstruct,
                imagesize,
                frames,
                psf,
                photonrate,
                background,
                noise,
                mode3Dstate,
                self.cx,  # spot widths in nm
                self.cy,
                pixelsize=params["pixelsize"],
            )
            outputmsg = (
                "Converting to Image ... "
                + str(np.round(runner / frames * 1000) / 10)
                + " %"
            )
            self.statusBar().showMessage(outputmsg)
            self.mainpbar.setValue(int(np.round(runner / frames * 1000) / 10))
            app.processEvents()

        return movie

    def _save_ground_truth(
        self, fileName: str, ground_truth: pd.DataFrame, info: dict
    ) -> None:
        """Save the simulated emitters next to the movie, as a
        localization file (see ``simulate.ground_truth_locs``)."""
        path = os.path.splitext(fileName)[0] + GROUND_TRUTH_SUFFIX
        entry = lib.step_info(
            "Simulate ground truth", Movie=os.path.basename(fileName)
        )
        io.save_locs(path, ground_truth, lib.append_metadata(info, entry))

    def _process_multiround_movie(
        self,
        movie: np.ndarray,
        fileName: str,
        info: dict,
        timetrace: dict,
        conrounds: int,
        t0: float,
        params: dict,
        ground_truth: pd.DataFrame,
    ) -> None:
        """Handle movie accumulation and saving in multi-round mode."""
        if self.currentround == 1:
            self.movie = movie
            self.ground_truth = ground_truth
        else:
            movie = movie + self.movie
            self.movie = movie
            # the rounds add up to one movie, so their emitters do too
            ground_truth = pd.concat(
                [self.ground_truth, ground_truth], ignore_index=True
            ).sort_values("frame", kind="stable", ignore_index=True)
            self.ground_truth = ground_truth

        self.statusBar().showMessage(
            "Converting to image ... complete. Current round: "
            + str(self.currentround)
            + " of "
            + str(conrounds)
            + ". Please set and start next round."
        )
        if self.currentround == conrounds:
            self.statusBar().showMessage("Adding noise to movie ...")
            movie = simulate.noisy_p(movie, params["background"])
            movie = simulate.check_type(movie)
            self.statusBar().showMessage("Saving movie ...")
            simulate.save_movie(fileName, movie, info)
            self._save_ground_truth(fileName, ground_truth, info)
            if self.exportkinetics.isChecked():
                kinfo_path = (
                    os.path.splitext(fileName)[0]
                    + "_"
                    + str(self.currentround)
                    + "_kinetics.yaml"
                )
                io.save_info(kinfo_path, [timetrace])
            self.statusBar().showMessage("Movie saved to: " + fileName)
            dt = time.time() - t0
            self.statusBar().showMessage(
                "All computations finished. Last file saved to: "
                + fileName
                + ". Time elapsed: {:.2f} Seconds.".format(dt)
            )
            self.currentround = 0
        else:  # just save info file
            info_path = (
                os.path.splitext(fileName)[0]
                + "_"
                + str(self.currentround)
                + ".yaml"
            )
            io.save_info(info_path, [info])
            if self.exportkinetics.isChecked():
                kinfo_path = (
                    os.path.splitext(fileName)[0]
                    + "_"
                    + str(self.currentround)
                    + "_kinetics.yaml"
                )
                io.save_info(kinfo_path, [timetrace])

    def _process_singleround_movie(
        self,
        movie: np.ndarray,
        fileName: str,
        info: dict,
        timetrace: dict,
        t0: float,
        params: dict,
        ground_truth: pd.DataFrame,
    ) -> None:
        """Handle movie finalization and saving in single-round mode."""
        movie = simulate.noisy_p(movie, params["background"])
        movie = simulate.check_type(movie)
        self.mainpbar.setValue(100)
        self.statusBar().showMessage("Converting to image ... complete.")
        self.statusBar().showMessage("Saving movie ...")
        simulate.save_movie(fileName, movie, info)
        self._save_ground_truth(fileName, ground_truth, info)
        if self.exportkinetics.isChecked():
            kinfo_path = os.path.splitext(fileName)[0] + "_kinetics.yaml"
            io.save_info(kinfo_path, [timetrace])
        self.statusBar().showMessage("Movie saved to: " + fileName)
        dt = time.time() - t0
        self.statusBar().showMessage(
            "All computations finished. Last file saved to: "
            + fileName
            + ". Time elapsed: {:.2f} Seconds.".format(dt)
        )
        self.currentround = 0

    def simulate(self) -> None:
        """Run the simulation with the current parameters, showing its
        progress while it runs."""
        self.mainpbar.setValue(0)
        self.mainpbar.show()
        self._bottom.setStretch(2, 0)
        try:
            self._simulate()
        finally:
            self.mainpbar.hide()
            self._bottom.setStretch(2, 1)

    def _simulate(self) -> None:
        """Run the simulation with the current parameters."""
        exchangeroundstoSim = np.asarray(
            (self.exchangeroundsEdit.text()).split(",")
        ).astype(int)

        noexchangecolors = len(set(exchangeroundstoSim))
        exchangecolors = list(set(exchangeroundstoSim))

        if self.concatExchangeEdit.isChecked():
            conrounds = noexchangecolors
        else:
            conrounds = self.conroundsEdit.value()

        self.currentround += 1

        if self.currentround == 1:
            fileNameOld, exe = lib.get_save_filename_ext_dialog(
                self, "Save movie to..", filter="*.raw"
            )
            if fileNameOld:
                self.fileName = fileNameOld
            else:
                self.currentround -= 1
        else:
            fileNameOld = self.fileName

        if not fileNameOld:
            return

        self.statusBar().showMessage(
            "Set round " + str(self.currentround) + " of " + str(conrounds)
        )
        params = self._read_simulate_params()

        self.readStructure()
        self.statusBar().showMessage("Simulation started")
        struct = self.newstruct

        handlex = self.vectorToString(struct[0, :])
        handley = self.vectorToString(struct[1, :])
        handleex = self.vectorToString(struct[2, :])
        handless = self.vectorToString(struct[3, :])
        handle3d = self.vectorToString(struct[4, :])

        mode3Dstate = int(self.mode3DEdit.isChecked())
        t0 = time.time()

        if self.concatExchangeEdit.isChecked():
            # Overwrite the number to not trigger the for loop
            noexchangecolors = 1

        for i in range(noexchangecolors):
            if noexchangecolors > 1:
                base, ext = os.path.splitext(fileNameOld)
                fileName = f"{base}_{exchangecolors[i]}{ext}"
                partstruct = struct[:, struct[2, :] == exchangecolors[i]]
            elif self.concatExchangeEdit.isChecked():
                fileName = fileNameOld
                partstruct = struct[
                    :,
                    struct[2, :] == exchangecolors[self.currentround - 1],
                ]
            else:
                fileName = fileNameOld
                partstruct = struct[:, struct[2, :] == exchangecolors[0]]

            self.statusBar().showMessage("Distributing photons ...")
            photondist, spotkinetics, timetrace = self._distribute_photons(
                partstruct, params
            )

            self.statusBar().showMessage("Converting to image ... ")
            onevents = self.vectorToString(spotkinetics[:, 0])
            localizations = self.vectorToString(spotkinetics[:, 1])
            meandarksim = self.vectorToString(spotkinetics[:, 2])
            meanbrightsim = self.vectorToString(spotkinetics[:, 3])

            info = {
                **lib.step_info("Simulate"),
                "Byte Order": "<",
                "Camera": "Simulation",
                "Data Type": "uint16",
                "Frames": params["frames"],
                "Structure.Frame": params["structureFrame"],
                "Structure.Number": params["structureNo"],
                "Structure.StructureX": params["structurex"],
                "Structure.StructureY": params["structurey"],
                "Structure.StructureEx": params["structureextxt"],
                "Structure.Structure3D": params["structure3dtxt"],
                "Structure.HandleX": handlex,
                "Structure.HandleY": handley,
                "Structure.HandleEx": handleex,
                "Structure.Handle3d": handle3d,
                "Structure.HandleStruct": handless,
                "Structure.Incorporation": params["structureIncorporation"],
                "Structure.Arrangement": params["structureArrangement"],
                "Structure.Orientation": params["structureOrientation"],
                "Structure.3D": mode3Dstate,
                "Structure.CX (nm)": self.cx,
                "Structure.CY (nm)": self.cy,
                "PAINT.k_on": params["kon"],
                "PAINT.imager": params["imagerconcentration"],
                "PAINT.taub": params["taub"],
                "Imager.PSF": params["psf"],
                "Imager.Photonrate": params["photonrate"],
                "Imager.Photonrate Std": params["photonratestd"],
                "Imager.Constant Photonrate Std": int(
                    self.photonslopemodeEdit.isChecked()
                ),
                "Imager.Photonbudget": params["photonbudget"],
                "Imager.Laserpower": params["laserpower"],
                "Imager.Photonslope": params["photonslope"],
                "Imager.PhotonslopeStd": params["photonslopeStd"],
                "Imager.BackgroundLevel": self.backgroundlevelEdit.value(),
                "Camera.Image Size": params["imagesize"],
                "Camera.Integration Time": params["itime"],
                "Camera.Frames": params["frames"],
                "Camera.Pixelsize": params["pixelsize"],
                "Pixelsize": params["pixelsize"],
                "Noise.Lasercoefficient": params["laserc"],
                "Noise.Imagercoefficient": params["imagerc"],
                "Noise.EquationA": params["equationA"],
                "Noise.EquationB": params["equationB"],
                "Noise.EquationC": params["equationC"],
                "Noise.BackgroundOff": params["bgoffset"],
                "Noise.BackgroundStdOff": params["bgstdoffset"],
                "Spotkinetics.ON_Events": onevents,
                "Spotkinetics.Localizations": localizations,
                "Spotkinetics.MEAN_DARK": meandarksim,
                "Spotkinetics.MEAN_BRIGHT": meanbrightsim,
                "Height": params["imagesize"],
                "Width": params["imagesize"],
            }

            movie = self._render_movie_frames(
                photondist, partstruct, params, mode3Dstate
            )
            ground_truth = simulate.ground_truth_locs(
                partstruct,
                photondist,
                height=params["imagesize"],
                pixelsize=params["pixelsize"],
                is_3d=bool(mode3Dstate),
            )

            if conrounds != 1:
                self._process_multiround_movie(
                    movie,
                    fileName,
                    info,
                    timetrace,
                    conrounds,
                    t0,
                    params,
                    ground_truth,
                )
            else:
                self._process_singleround_movie(
                    movie, fileName, info, timetrace, t0, params, ground_truth
                )
        notifications.notify_finished(time.time() - t0)

    def loadSettings(self) -> None:
        """Load the settings of a simulation from its .yaml file,
        including the simulated docking strand positions.

        A file without the settings is reported and changes nothing. The
        3D, constant photon rate std, background and noise model settings
        are applied only if the file has them.
        """
        path, exe = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open yaml", filter="*.yaml"
        )
        if not path:
            return
        title = "Load settings"
        try:
            documents = io.load_info(path)
        except Exception as error:  # e.g., not valid YAML
            QtWidgets.QMessageBox.warning(
                self, title, f"Could not read {path}:\n{error}"
            )
            return
        info = documents[0] if documents else None
        if not isinstance(info, dict):
            info = {}
        required, optional = self._settings_setters()
        # the simulated positions, in the rows of ``self.newstruct``
        handle_keys = [
            "Structure.HandleX",
            "Structure.HandleY",
            "Structure.HandleEx",
            "Structure.HandleStruct",
            "Structure.Handle3d",
        ]

        missing = [key for key in [*required, *handle_keys] if key not in info]
        if missing:
            listed = ", ".join(missing[:5])
            if len(missing) > 5:
                listed += f" and {len(missing) - 5} more"
            QtWidgets.QMessageBox.warning(
                self,
                title,
                f"{path} does not contain the settings of a Picasso: "
                f"Simulate simulation.\nMissing: {listed}.",
            )
            return
        try:
            handles = np.array(
                [
                    np.asarray(str(info[key]).split(","), dtype=float)
                    for key in handle_keys
                ]
            )
        except ValueError as error:
            QtWidgets.QMessageBox.warning(
                self,
                title,
                f"Could not read the docking strand positions in {path}:"
                f"\n{error}",
            )
            return

        self._apply_settings(info, required, optional)
        self.newstruct = handles
        self.plotPositions()
        self.statusBar().showMessage("Settings loaded from: " + path)

    def _settings_setters(self) -> tuple[dict, dict]:
        """The functions that set the widgets of the settings of a
        simulation (see ``loadSettings``), by their keys in its .yaml
        file: those every simulation has, and those of newer versions
        and of the noise model (``ADVANCEDMODE``)."""

        def check(widget):
            return lambda value: widget.setChecked(bool(value))

        required = {
            "Structure.Frame": self.structureframeEdit.setValue,
            "Structure.Number": self.structurenoEdit.setValue,
            "Structure.StructureX": self.structurexxEdit.setText,
            "Structure.StructureY": self.structureyyEdit.setText,
            "Structure.StructureEx": self.structureexEdit.setText,
            "Structure.Incorporation": (
                self.structureIncorporationEdit.setValue
            ),
            "Structure.Arrangement": check(self.structurerandomEdit),
            "Structure.Orientation": check(
                self.structurerandomOrientationEdit
            ),
            "PAINT.k_on": self.konEdit.setValue,
            "PAINT.imager": self.imagerconcentrationEdit.setValue,
            "PAINT.taub": self.taubEdit.setValue,
            "Imager.PSF": self.psfEdit.setValue,
            "Imager.Photonrate": self.photonrateEdit.setValue,
            "Imager.Photonrate Std": self.photonratestdEdit.setValue,
            "Imager.Photonbudget": self.photonbudgetEdit.setValue,
            "Imager.Laserpower": self.laserpowerEdit.setValue,
            "Imager.Photonslope": self.photonslopeEdit.setValue,
            "Imager.PhotonslopeStd": self.photonslopeStdEdit.setValue,
            "Camera.Image Size": self.camerasizeEdit.setValue,
            "Camera.Integration Time": self.integrationtimeEdit.setValue,
            "Camera.Frames": self.framesEdit.setValue,
            "Camera.Pixelsize": self.pixelsizeEdit.setValue,
        }
        optional = {
            "Structure.Structure3D": self.structure3DEdit.setText,
            "Structure.3D": check(self.mode3DEdit),
            "Imager.Constant Photonrate Std": check(self.photonslopemodeEdit),
            "Imager.BackgroundLevel": self.backgroundlevelEdit.setValue,
        }
        if ADVANCEDMODE:
            optional.update(
                {
                    "Noise.Lasercoefficient": self.lasercEdit.setValue,
                    "Noise.Imagercoefficient": self.imagercEdit.setValue,
                    "Noise.BackgroundOff": self.BgoffsetEdit.setValue,
                    "Noise.EquationA": self.EquationAEdit.setValue,
                    "Noise.EquationB": self.EquationBEdit.setValue,
                    "Noise.EquationC": self.EquationCEdit.setValue,
                    "Noise.BackgroundStdOff": self.BgStdoffsetEdit.setValue,
                }
            )
        return required, optional

    def _apply_settings(
        self, info: dict, required: dict, optional: dict
    ) -> None:
        """Set the widgets to the settings in ``info`` with the setters
        of ``_settings_setters``, and the spot widths of the noise
        model."""
        for key, apply in required.items():
            apply(info[key])
        for key, apply in optional.items():
            if key in info:
                apply(info[key])
        if "Structure.CX (nm)" in info and "Structure.CY (nm)" in info:
            self.cx = list(info["Structure.CX (nm)"])
            self.cy = list(info["Structure.CY (nm)"])
        elif "Structure.CX" in info and "Structure.CY" in info:
            # before Picasso 1.0: spot widths in camera pixels
            pixelsize = float(info["Camera.Pixelsize"])
            self.cx = [c * pixelsize for c in info["Structure.CX"]]
            self.cy = [c * pixelsize for c in info["Structure.CY"]]
        self.structurecombo.setCurrentIndex(2)  # Custom

    def importDesign(self) -> None:
        """Import DNA origami design generated by Picasso: Design."""
        path, exe = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open yaml", filter="*.yaml"
        )
        if path:
            info = io.load_info(path)
            self.structurexxEdit.setText(info[0]["Structure.StructureX"])
            self.structureyyEdit.setText(info[0]["Structure.StructureY"])
            self.structureexEdit.setText(info[0]["Structure.StructureEx"])
            structure3d = ""
            for i in range(0, len(self.structurexxEdit.text())):
                structure3d = structure3d + "0,"

            self.structure3DEdit.setText(structure3d)
            self.structurecombo.setCurrentIndex(2)

    def readLine(
        self,
        linetxt: str,
        type: Literal["float", "int"] = "float",
        textmode: bool = True,
    ) -> list[float] | list[int]:
        """Convert line text to a numpy array."""
        if textmode:
            line = np.asarray((linetxt.text()).split(","))
        else:
            line = np.asarray((linetxt.split(",")))

        values = []
        for element in line:
            try:
                if type == "int":
                    values.append(int(element))
                elif type == "float":
                    values.append(float(element))

            except ValueError:
                pass
        return values

    def importHandles(self) -> None:
        """Import structure handles."""
        self.handles = {}
        path, exe = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open yaml", filter="*.yaml *.hdf5"
        )
        if path:
            splitpath = os.path.splitext(path)
            if splitpath[-1] == ".yaml":
                handles = self._handles_from_yaml(path)
            else:
                handles = self._handles_from_locs(path)
                if handles is None:
                    return
            x, y, ex, z, minlen = handles

            self.handles["x"] = x
            self.handles["y"] = y
            self.handles["z"] = z
            self.handles["ex"] = ex

            exchangecolors = list(set(self.handles["ex"]))
            exchangecolorsList = ",".join(map(str, exchangecolors))
            # UPDATE THE EXCHANGE COLORS IN BUTTON TO BE simulated
            self.exchangeroundsEdit.setText(str(exchangecolorsList))

            self.structurenoEdit.setValue(1)
            self.structureMode = False
            self.generatePositions()

            self.statusBar().showMessage(f"A total of {minlen} points loaded.")

    def _handles_from_yaml(self, path: str) -> tuple:
        """The handles of a structure saved by Picasso: Design or
        Simulate (.yaml), centered in the window (see ``importHandles``):
        x, y, exchange rounds, z and their number."""
        info = io.load_info(path)

        x = self.readLine(
            info[0]["Structure.StructureX"],
            textmode=False,
        )
        y = self.readLine(
            info[0]["Structure.StructureY"],
            textmode=False,
        )
        try:
            ex = self.readLine(
                info[0]["Structure.StructureEx"],
                type="int",
                textmode=False,
            )
        except Exception as e:
            print(e)
            ex = np.ones_like(x)

        try:
            z = self.readLine(
                info[0]["Structure.Structure3D"],
                textmode=False,
            )
        except Exception as e:
            print(e)
            z = np.zeros_like(x)

        minlen = min(len(x), len(y), len(ex), len(z))

        x = np.asarray(x[0:minlen])
        y = np.asarray(y[0:minlen])
        ex = ex[0:minlen]
        z = z[0:minlen]

        # The structure is stored relative to its own origin (nm, y up as
        # in Simulate); align it in the center of window.
        center = self.camerasizeEdit.value() / 2
        center *= self.pixelsizeEdit.value()
        x = x - np.mean(x) + center
        y = y - np.mean(y) + center
        return x, y, ex, z, minlen

    def _handles_from_locs(self, path: str) -> tuple | None:
        """The handles of a structure from localizations, e.g., cluster
        centers (.hdf5), centered in the window (see ``importHandles``):
        x, y, exchange rounds, z and their number. None if they could
        not be loaded or the pixel size prompt was canceled."""
        try:
            loaded = lib_qt.load_or_ask_pixelsize(self, io.load_locs, path)
        except lib.FILE_LOAD_ERRORS as error:
            lib.show_load_error(self, path, error)
            return None
        if loaded is None:  # the pixel size prompt was canceled
            return None
        clusters, _ = loaded

        # The cluster centers are in nm; align them in the center of the
        # window (nm). Simulate's coordinates point y up
        # (simulate.convert_movie flips the frame), the clusters' y points
        # down as in Render, so y is negated to keep the structure's
        # orientation in the simulated movie.
        center = self.camerasizeEdit.value() / 2
        center *= self.pixelsizeEdit.value()
        x = clusters["x"].to_numpy(dtype=np.float64)
        y = clusters["y"].to_numpy(dtype=np.float64)
        x = x - np.mean(x) + center
        y = -(y - np.mean(y)) + center

        try:
            z = clusters["z"]
        except Exception as e:
            print(e)
            z = np.zeros_like(x)

        ex = np.ones_like(x)
        return x, y, ex, z, len(x)

    def readStructure(
        self,
    ) -> tuple[list[float], list[float], list[int], list[float]]:
        """Extract x,y,z coordinates and exchange round information from
        the GUI."""
        structurexx = self.readLine(self.structurexxEdit)
        structureyy = self.readLine(self.structureyyEdit)
        structureex = self.readLine(self.structureexEdit, "int")
        structure3d = self.readLine(self.structure3DEdit)

        minlen = min(
            len(structureex),
            len(structurexx),
            len(structureyy),
            len(structure3d),
        )

        structurexx = structurexx[0:minlen]
        structureyy = structureyy[0:minlen]
        structureex = structureex[0:minlen]
        structure3d = structure3d[0:minlen]

        return structurexx, structureyy, structureex, structure3d

    def plotStructure(self) -> None:
        """Plot the structure and display it."""
        structurexx, structureyy, structureex, _ = self.readStructure()
        exchangecolors = list(set(structureex))
        self._structure_preview = (structurexx, structureyy, structureex)
        self._draw_previews()

        exchangecolorsList = ",".join(map(str, exchangecolors))
        # UPDATE THE EXCHANGE COLORS IN BUTTON TO BE simulated
        self.exchangeroundsEdit.setText(str(exchangecolorsList))

    def generatePositions(self) -> None:
        """Generate the positions across the ROI to simulate
        structures."""
        self.plotStructure()
        pixelsize = self.pixelsizeEdit.value()
        if self.structureMode:
            (structurexx, structureyy, structureex, structure3d) = (
                self.readStructure()
            )
            structure = simulate.define_structure(
                structurexx, structureyy, structureex, structure3d, pixelsize
            )
        else:
            structurexx = self.handles["x"]
            structureyy = self.handles["y"]
            structureex = self.handles["ex"]
            structure3d = self.handles["z"]
            structure = simulate.define_structure(
                structurexx,
                structureyy,
                structureex,
                structure3d,
                pixelsize,
                mean=False,
            )

        number = self.structurenoEdit.value()
        imageSize = self.camerasizeEdit.value()
        frame = self.structureframeEdit.value()
        arrangement = int(self.structurerandomEdit.isChecked())
        gridpos = simulate.generate_positions(
            number, imageSize, frame, arrangement
        )

        orientation = int(self.structurerandomOrientationEdit.isChecked())
        incorporation = self.structureIncorporationEdit.value() / 100
        exchange = 0

        if self.structureMode:
            self.newstruct = simulate.prepare_structures(
                structure,
                gridpos,
                orientation,
                number,
                incorporation,
                exchange,
            )
        else:
            self.newstruct = simulate.prepare_structures(
                structure,
                np.array([[0, 0]]),
                orientation,
                number,
                incorporation,
                exchange,
            )

            in_x = np.logical_and(
                self.newstruct[0, :] < (imageSize - frame),
                self.newstruct[0, :] > frame,
            )
            in_y = np.logical_and(
                self.newstruct[1, :] < (imageSize - frame),
                self.newstruct[1, :] > frame,
            )
            in_frame = np.logical_and(in_x, in_y)
            self.newstruct = self.newstruct[:, in_frame]

        self._preview_positions(pixelsize, frame, imageSize)

    def plotPositions(self) -> None:
        """Plot the generated positions."""
        pixelsize = self.pixelsizeEdit.value()
        imageSize = self.camerasizeEdit.value()
        frame = self.structureframeEdit.value()

        self._preview_positions(pixelsize, frame, imageSize)

    def _preview_positions(
        self, pixelsize: float, frame: int, image_size: int
    ) -> None:
        """Preview the generated positions (``newstruct``, in camera
        pixels) inside the frame, and the first structure (in nm)."""
        self._positions_preview = (
            self.newstruct[0, :],
            self.newstruct[1, :],
            frame,
            image_size,
        )
        struct1 = self.newstruct[:, self.newstruct[3, :] == 0]
        self.noexchangecolors = list(set(struct1[2, :]))
        structurexx = struct1[0, :]
        structureyy = struct1[1, :]
        # none if no docking strand of it was incorporated
        if struct1.shape[1]:
            structurexx = structurexx - min(structurexx)
            structureyy = structureyy - min(structureyy)
        self._structure_preview = (
            np.multiply(structurexx, pixelsize),
            np.multiply(structureyy, pixelsize),
            struct1[2, :],
        )
        self._draw_previews()

    def _draw_previews(self) -> None:
        """Draw the positions and the structure previews from the data
        drawn last, in the current plot style."""
        style = self.plot_style
        for figure in (self.figure1, self.figure2):
            style.style_figure(figure)
        with style.context():
            if self._positions_preview is not None:
                xx, yy, frame, image_size = self._positions_preview
                self.ax1.clear()
                self.ax1.axis("equal")
                self.ax1.set_xlabel("x (px)")
                self.ax1.set_ylabel("y (px)")
                self.ax1.plot(xx, yy, "+")
                # the frame structures are kept out of
                self.ax1.add_patch(
                    patches.Rectangle(
                        (frame, frame),
                        image_size - 2 * frame,
                        image_size - 2 * frame,
                        linestyle="dashed",
                        edgecolor=style.theme_colors["text_muted"],
                        fill=False,
                    )
                )
            if self._structure_preview is not None:
                xx, yy, exchange = self._structure_preview
                xx, yy = np.asarray(xx), np.asarray(yy)
                exchange = np.asarray(exchange)
                self.ax2.clear()
                self.ax2.axis("equal")
                self.ax2.set_xlabel("x (nm)")
                self.ax2.set_ylabel("y (nm)")
                # one color per exchange round
                for color in list(set(exchange)):
                    in_round = exchange == color
                    self.ax2.plot(xx[in_round], yy[in_round], "o")
        for figure in (self.figure1, self.figure2):
            style.apply(figure)
        self.canvas1.draw()
        self.canvas2.draw()

    def _on_plot_style_changed(self, style: plot_style.PlotStyle) -> None:
        self.plot_style = style
        self._draw_previews()

    def openDialog(self) -> None:
        """Open a dialog to select a design file."""
        path, exe = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open design", filter="*.yaml"
        )
        if path:
            self.mainscene.loadCanvas(path)
            self.statusBar().showMessage("File loaded from: " + path)

    def importhdf5(self) -> None:
        """Open a dialog to load HDF5 localizations."""
        path, exe = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open localizations", filter="*.hdf5"
        )
        if path:
            self.readhdf5(path)

    def calibrateNoise(self) -> None:
        """Calibrate noise model coefficients given experimental data.
        Only available when ADVANCED_MODE is set to 1."""
        bg, bgstd, las, time, conc, ok = CalibrationDialog.setExt(self)
        if not ok:
            return

        np.asarray(bg)
        np.asarray(bgstd)
        np.asarray(las)
        np.asarray(time)
        np.asarray(conc)

        x_3d = np.array([conc, las, time])
        p0 = [1, 1]
        fitParamsBg, _ = curve_fit(fitFuncBg, x_3d, bg, p0)
        print(" fit coefficients :\n", fitParamsBg)

        # SET VALUES TO PARAMETER
        self.lasercEdit.setValue(fitParamsBg[0])
        self.imagercEdit.setValue(fitParamsBg[1])

        x_3dStd = np.array([las, time, bg])
        p0S = [1, 1, 1]
        fitParamsStd, _ = curve_fit(fitFuncStd, x_3dStd, bgstd, p0S)

        print(" fit coefficients2:\n", fitParamsStd)

        self.EquationAEdit.setValue(fitParamsStd[0])
        self.EquationBEdit.setValue(fitParamsStd[1])
        self.EquationCEdit.setValue(fitParamsStd[2])

        # Noise model working point
        bgmodel = fitFuncBg(x_3d, fitParamsBg[0], fitParamsBg[1])
        bgmodelstd = fitFuncStd(
            x_3dStd, fitParamsStd[0], fitParamsStd[1], fitParamsStd[2]
        )
        window = lib.GenericPlotWindow("Noise model", "simulate")

        def draw() -> None:
            window.figure.clear()
            with window.plot_context():
                for i, (data, model, title) in enumerate(
                    (
                        (bg, bgmodel, "Background Model:"),
                        (bgstd, bgmodelstd, "Background Model Std:"),
                    )
                ):
                    axes = window.figure.add_subplot(1, 2, i + 1)
                    axes.plot(data, model, "o")
                    x = np.linspace(*axes.get_xlim())
                    axes.plot(x, x)
                    axes.set_title(title)
            window.canvas.draw_idle()

        window.redraw = draw
        draw()
        # kept so that the window is not garbage collected
        self._noise_model_window = window
        window.show()

    def sigmafilter(
        self, data: lib.FloatArray1D, sigmas: float
    ) -> lib.FloatArray1D:
        """Filter data to be within +- sigma."""
        sigma = np.std(data)
        mean = np.mean(data)

        datanew = data[data < (mean + sigmas * sigma)]
        datanew = datanew[datanew > (mean - sigmas * sigma)]
        return datanew

    def readhdf5(self, path: str) -> None:
        """Read HDF5 localizations from a file."""
        try:
            locs, self.info = io.load_locs(path)
        except lib.FILE_LOAD_ERRORS as error:
            lib.show_load_error(self, path, error)
            return
        integrationtime, ok1 = QtWidgets.QInputDialog.getText(
            self, "Input Dialog", "Enter integration time in ms:"
        )
        if ok1:
            integrationtime = int(integrationtime)
            imagerconcentration, ok2 = QtWidgets.QInputDialog.getText(
                self, "Input Dialog", "Enter imager concentration in nM:"
            )

            if ok2:
                imagerconcentration = float(imagerconcentration)
                laserpower, ok3 = QtWidgets.QInputDialog.getText(
                    self, "Input Dialog", "Enter Laserpower in mW:"
                )
                if ok3:
                    laserpower = float(laserpower)
                    cbaseline, ok4 = QtWidgets.QInputDialog.getText(
                        self, "Input Dialog", "Enter camera baseline"
                    )
                    if not ok4:
                        return
                    cbaseline = float(cbaseline)
                    # self.le.setText(str(text))

                    photons = locs["photons"]
                    # spot widths (nm) in camera pixels of the simulation
                    pixelsize = self.pixelsizeEdit.value()
                    sigmax = locs["sx"] / pixelsize
                    sigmay = locs["sy"] / pixelsize
                    bg = locs["bg"]
                    bg = bg - cbaseline

                    nosigmas = 3
                    photons = self.sigmafilter(photons, nosigmas)
                    sigmax = self.sigmafilter(sigmax, nosigmas)
                    sigmay = self.sigmafilter(sigmay, nosigmas)
                    bg = self.sigmafilter(bg, nosigmas)

                    # Photons, PSF (sigma x and y) and background
                    sigma = np.concatenate((sigmax, sigmay), axis=0)
                    photonsmu, photonsstd = norm.fit(photons)
                    sigmamu, sigmastd = norm.fit(sigma)
                    bgmu, bgstd = norm.fit(bg)
                    fits = (
                        ("Photons", photons, photonsmu, photonsstd),
                        ("PSF", sigma, sigmamu, sigmastd),
                        ("Background", bg, bgmu, bgstd),
                    )
                    window = lib.GenericPlotWindow(
                        "Experiment statistics", "simulate"
                    )

                    def draw() -> None:
                        window.figure.clear()
                        style = window.plot_style
                        with window.plot_context():
                            for i, (name, data, mu, std) in enumerate(fits):
                                axes = window.figure.add_subplot(1, 3, i + 1)
                                axes.hist(
                                    data,
                                    bins=25,
                                    density=True,
                                    **style.hist_kwargs(),
                                )
                                x = np.linspace(*axes.get_xlim(), 100)
                                axes.plot(
                                    x,
                                    norm.pdf(x, mu, std),
                                    color=style.series_colors[1],
                                )
                                axes.set_title(
                                    f"{name}:\n mu = {mu:.2f}\n"
                                    f"  std = {std:.2f}"
                                )
                        window.canvas.draw_idle()

                    window.redraw = draw
                    draw()
                    # kept so that the window is not garbage collected
                    self._experiment_window = window
                    window.show()

                    # Calculate Rates
                    # Photonrate, Photonrate Std, PSF

                    photonrate = int(photonsmu / integrationtime)
                    photonratestd = int(photonsstd / integrationtime)
                    psf = int(sigmamu * 100) / 100
                    photonrate = int(photonsmu / integrationtime)

                    # CALCULATE BG AND BG_STD FROM MODEL AND ADJUST OFFSET
                    laserc = self.lasercEdit.value()
                    imagerc = self.imagercEdit.value()

                    bgmodel = (
                        (laserc + imagerc * imagerconcentration)
                        * laserpower
                        * integrationtime
                    )

                    equationA = self.EquationAEdit.value()
                    equationB = self.EquationBEdit.value()
                    equationC = self.EquationCEdit.value()

                    bgmodelstd = (
                        equationA * laserpower * integrationtime
                        + equationB * bgmu
                        + equationC
                    )

                    # SET VALUES TO FIELDS AND CALL DEPENDENCIES
                    self.psfEdit.setValue(psf)

                    self.integrationtimeEdit.setValue(integrationtime)
                    self.photonrateEdit.setValue(photonrate)
                    self.photonratestdEdit.setValue(photonratestd)
                    self.photonslopeEdit.setValue(photonrate / laserpower)
                    self.photonslopeStdEdit.setValue(
                        photonratestd / laserpower
                    )

                    # SET NOISE AND FRAME
                    self.BgoffsetEdit.setValue(bgmu - bgmodel)
                    self.BgStdoffsetEdit.setValue(bgstd - bgmodelstd)

                    self.imagerconcentrationEdit.setValue(imagerconcentration)
                    self.laserpowerEdit.setValue(laserpower)


class StructureEditDialog(lib.Dialog):
    """Edit the docking strands of a structure in a table: x, y and z
    positions (nm) and the exchange round of each.

    Parameters
    ----------
    xx, yy, zz : list of float
        Positions of the docking strands (nm).
    exchange : list of int
        Exchange round of each docking strand.
    parent : QWidget or None, optional
        Parent widget. Default None.
    """

    COLUMNS = ("x (nm)", "y (nm)", "z (nm)", "Exchange round")

    def __init__(
        self,
        xx: list[float],
        yy: list[float],
        zz: list[float],
        exchange: list[int],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit structure")
        layout = QtWidgets.QVBoxLayout(self)
        self.table = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        for row in zip(xx, yy, zz, exchange):
            self._add_row(row)
        layout.addWidget(self.table)

        row_buttons = QtWidgets.QHBoxLayout()
        add_button = QtWidgets.QPushButton("Add docking strand")
        add_button.clicked.connect(lambda: self._add_row((0, 0, 0, 1)))
        remove_button = QtWidgets.QPushButton("Remove selected")
        remove_button.clicked.connect(self._remove_selected)
        row_buttons.addWidget(add_button)
        row_buttons.addWidget(remove_button)
        row_buttons.addStretch(1)
        layout.addLayout(row_buttons)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(480, 420)

    def _add_row(self, values) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        for column, value in enumerate(values):
            self.table.setItem(
                row, column, QtWidgets.QTableWidgetItem(f"{value:g}")
            )

    def _remove_selected(self) -> None:
        rows = sorted(
            {index.row() for index in self.table.selectedIndexes()},
            reverse=True,
        )
        for row in rows:
            self.table.removeRow(row)

    def values(self) -> tuple[list[float], list[float], list[float], list]:
        """The positions (nm) and exchange rounds in the table.

        Raises
        ------
        ValueError
            If a cell is empty or not a number, or an exchange round is
            not a positive integer.
        """
        columns = ([], [], [], [])
        for row in range(self.table.rowCount()):
            for column in range(len(self.COLUMNS)):
                item = self.table.item(row, column)
                text = item.text().strip() if item is not None else ""
                try:
                    value = float(text)
                except ValueError:
                    raise ValueError(
                        f"Row {row + 1}, {self.COLUMNS[column]}: "
                        f"{text!r} is not a number."
                    ) from None
                if column == 3:
                    if value != int(value) or value < 1:
                        raise ValueError(
                            f"Row {row + 1}: the exchange round must be a "
                            "positive integer."
                        )
                    value = int(value)
                columns[column].append(value)
        return columns

    def accept(self) -> None:
        try:
            values = self.values()
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self, "Edit structure", str(error))
            return
        if not values[0]:
            QtWidgets.QMessageBox.warning(
                self, "Edit structure", "Add at least one docking strand."
            )
            return
        super().accept()


class CalibrationDialog(lib.Dialog):
    """Dialog for inputting calibration parameters and data (.tif files)
    for noise modeling.

    ...

    Attributes
    ----------
    buttons : QtWidgets.QDialogButtonBox
        The button box for the dialog: OK and cancel.
    evalTifButton : QtWidgets.QPushButton
        The button for evaluating .tif files.
    loadTifButton : QtWidgets.QPushButton
        The button for loading .tif files.
    pbar : QtWidgets.QProgressBar
        The progress bar for displaying loading progress.
    table : QtWidgets.QTableWidget
        The table widget for displaying calibration data.
    tifCounter : int
        Number of .tif files loaded.
    tifFiles : list of str
        Paths of the .tif files loaded.
    """

    def __init__(self, parent=None):
        super(CalibrationDialog, self).__init__(parent)
        self.tifCounter = 0
        self.tifFiles = []

        layout = QtWidgets.QVBoxLayout(self)

        self.table = QtWidgets.QTableWidget()
        self.table.setWindowTitle("Noise Model Calibration")
        self.setWindowTitle("Noise Model Calibration")
        # self.resize(800, 400)

        layout.addWidget(self.table)

        # ADD BUTTONS:
        self.loadTifButton = QtWidgets.QPushButton("Load Tifs")
        layout.addWidget(self.loadTifButton)

        self.evalTifButton = QtWidgets.QPushButton("Evaluate Tifs")
        layout.addWidget(self.evalTifButton)

        self.pbar = QtWidgets.QProgressBar(self)
        layout.addWidget(self.pbar)

        self.loadTifButton.clicked.connect(self.loadTif)
        self.evalTifButton.clicked.connect(self.evalTif)

        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            self,
        )

        layout.addWidget(self.buttons)

        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    def exportTable(self) -> None:
        """Export the calibration table to a CSV file."""
        table = dict()
        tablecontent = []
        tablecontent.append(
            [
                "FileName",
                "Imager concentration[nM]",
                "Integration time [ms]",
                "Laserpower",
                "Mean [Photons]",
                "Std [Photons]",
            ]
        )
        for row in range(self.table.rowCount()):
            rowdata = []
            for column in range(self.table.columnCount()):
                item = self.table.item(row, column)
                if item is not None:
                    rowdata.append(item.text())
                else:
                    rowdata.append("")
            tablecontent.append(rowdata)

        table[0] = tablecontent
        path, ext = lib.get_save_filename_ext_dialog(
            self, "Export calibration table to.", filter="*.csv"
        )
        if path:
            self.savePlate(path, table)

    def savePlate(self, filename: str, data: dict) -> None:
        """Save the calibration table to a CSV file."""
        with open(filename, "w", newline="") as csvfile:
            Writer = csv.writer(
                csvfile,
                delimiter=",",
                quotechar="|",
                quoting=csv.QUOTE_MINIMAL,
            )
            for j in range(0, len(data)):
                exportdata = data[j]
                for i in range(0, len(exportdata)):
                    Writer.writerow(exportdata[i])

    def evalTif(self) -> None:
        """Extract calibration parameters from .tif files."""
        baseline, ok1 = QtWidgets.QInputDialog.getText(
            self, "Input Dialog", "Enter Camera Baseline:"
        )
        try:
            if ok1:
                baseline = int(baseline)
            else:
                baseline = 200  # default

            sensitvity, ok2 = QtWidgets.QInputDialog.getText(
                self, "Input Dialog", "Enter Camera Sensitivity:"
            )
            if ok2:
                sensitvity = float(sensitvity)
            else:
                sensitvity = 1.47
        except ValueError as error:
            QtWidgets.QMessageBox.warning(
                self, "Noise Model Calibration", str(error)
            )
            return

        counter = 0
        for element in self.tifFiles:
            counter += 1
            self.pbar.setValue(int((counter - 1) / self.tifCounter * 100))
            print(f"Current Dataset: {counter} of {self.tifCounter}")
            QtWidgets.QApplication.instance().processEvents()
            movie, info = io.load_movie(element)

            # float, so that pixels below the baseline do not wrap around
            movie = movie[0:100, :, :].astype(float)

            movie = (movie - baseline) * sensitvity
            self.table.setItem(
                counter - 1,
                4,
                QtWidgets.QTableWidgetItem(str((np.mean(movie)))),
            )
            self.table.setItem(
                counter - 1,
                5,
                QtWidgets.QTableWidgetItem(str((np.std(movie)))),
            )

            # left blank (to be filled in) if the name does not say
            for column, unit in ((1, "nM_"), (2, "ms_"), (3, "mW_")):
                value = self.ValueFind(element, unit)
                if value is not None:
                    self.table.setItem(
                        counter - 1,
                        column,
                        QtWidgets.QTableWidgetItem(str(value)),
                    )

        self.pbar.setValue(100)

    def ValueFind(self, filename: str, unit: str) -> int | None:
        """Find the value of a specific unit in the filename, None if
        the filename does not contain the unit."""
        if unit not in filename:
            return None
        index = filename.index(unit)

        value = 0

        for i in range(4):
            try:
                value += int(filename[index - 1 - i]) * (10**i)
            except ValueError:
                pass

        return value

    def loadTif(self) -> None:
        """Load .tif files from a directory."""
        self.path = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Directory",
        )
        if self.path:
            self.tifFiles = _glob.glob(os.path.join(self.path, "*.tif"))
            self.tifCounter = len(self.tifFiles)

            self.table.setRowCount(int(self.tifCounter))
            self.table.setColumnCount(6)
            self.table.setHorizontalHeaderLabels(
                [
                    "FileName",
                    "Imager concentration[nM]",
                    "Integration time [ms]",
                    "Laserpower",
                    "Mean [Photons]",
                    "Std [Photons]",
                ]
            )

            for i in range(0, self.tifCounter):
                self.table.setItem(
                    i,
                    0,
                    QtWidgets.QTableWidgetItem(self.tifFiles[i]),
                )

    def changeComb(self, indexval: int) -> None:
        """Update the table based on the selected combobox value."""
        sender = self.sender()
        comboval = sender.currentIndex()
        if comboval == 0:
            self.table.setItem(indexval, 2, QtWidgets.QTableWidgetItem(""))
            self.table.setItem(indexval, 3, QtWidgets.QTableWidgetItem(""))
        else:
            self.table.setItem(
                indexval,
                2,
                QtWidgets.QTableWidgetItem(self.ImagersShort[comboval]),
            )
            self.table.setItem(
                indexval,
                3,
                QtWidgets.QTableWidgetItem(self.ImagersLong[comboval]),
            )

    def readoutTable(self) -> tuple[dict, dict]:
        """Read out the values from the table."""
        tableshort = dict()
        tablelong = dict()
        maxcolor = 15
        for i in range(0, maxcolor - 1):
            try:
                tableshort[i] = self.table.item(i, 2).text()
                if tableshort[i] == "":
                    tableshort[i] = "None"
            except AttributeError:
                tableshort[i] = "None"

            try:
                tablelong[i] = self.table.item(i, 3).text()
                if tablelong[i] == "":
                    tablelong[i] = "None"
            except AttributeError:
                tablelong[i] = "None"
        return tablelong, tableshort

    def evalTable(self) -> tuple[list, list, list, list, list]:
        """Get current date and time from the dialog."""
        conc = []
        time = []
        las = []
        bg = []
        bgstd = []
        for i in range(0, self.tifCounter):
            conc.append(float(self.table.item(i, 1).text()))
            time.append(float(self.table.item(i, 2).text()))
            las.append(float(self.table.item(i, 3).text()))
            bg.append(float(self.table.item(i, 4).text()))
            bgstd.append(float(self.table.item(i, 5).text()))

        # self.exportTable()
        return bg, bgstd, las, time, conc

    def accept(self) -> None:
        """Accept the dialog if the table has the values of at least
        three .tif files, the fewest the noise model can be fitted
        to."""
        try:
            values = self.evalTable()
        except (AttributeError, ValueError):  # a cell empty or no number
            QtWidgets.QMessageBox.warning(
                self,
                "Noise Model Calibration",
                "Evaluate the .tif files and fill in the empty cells.",
            )
            return
        if len(values[0]) < 3:
            QtWidgets.QMessageBox.warning(
                self,
                "Noise Model Calibration",
                "Load at least three .tif files.",
            )
            return
        super().accept()

    @staticmethod
    def setExt(
        parent: QtWidgets.QWidget | None = None,
    ) -> tuple[list, list, list, list, list, bool]:
        """Create the dialog and return the values of its table (empty
        if it was canceled) and whether it was accepted."""
        dialog = CalibrationDialog(parent)
        result = dialog.exec()
        if result != QtWidgets.QDialog.DialogCode.Accepted:
            return [], [], [], [], [], False
        bg, bgstd, las, time, conc = dialog.evalTable()
        return (
            bg,
            bgstd,
            las,
            time,
            conc,
            result == QtWidgets.QDialog.DialogCode.Accepted,
        )


def main() -> None:
    """Start Picasso: Simulate - see ``picasso.gui.app.run_gui``."""
    sys.exit(run_gui(Window, "simulate"))


if __name__ == "__main__":
    main()
