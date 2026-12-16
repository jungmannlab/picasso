"""
picasso.gui.design
~~~~~~~~~~~~~~~~~~

GUI for designing rectangular rothemund origami.

:authors: Maximilian Thomas Strauss
:copyright: Copyright (c) 2016-2026 Jungmann Lab, MPI of Biochemistry
"""

import glob
import os
import sys
from math import sqrt
from copy import deepcopy

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as _np
from matplotlib.backends.backend_pdf import PdfPages
from PyQt6 import QtCore, QtGui, QtWidgets, QtPrintSupport

from .. import io as _io
from .. import design, design_sequences
from .. import lib, __version__, docs_url
from .app import run_gui
from . import shortcuts, theme

BASE_SEQUENCES = design_sequences.base_sequences
PAINT_SEQUENCES = design_sequences.paint_sequences


def plotPlate(
    selection: list[str],
    selectioncolors: list[list[float]],
    platename: str,
) -> plt.Figure:
    """Plot a 96-well plate with docking strands color-coded.

    Parameters
    ----------
    selection : list of strs
        Names of wells, e.g., 'A1', 'G10'.
    selectioncolors : list of floats
        Color codes  (RGB, from 0 to 1) for the corresponding wells.
    platename : str
        Figure title base, set to 'Custom_1' or 'Custom_2'.

    Returns
    -------
    fig : plt.Figure
        The figure object containing the plotted 96-well plate.
    """

    inch = 25.4
    radius = 4.5 / inch  # diameter of 96 well plates is 9mm
    radiusc = 4 / inch
    rows = 8
    cols = 12
    colsStr = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"]
    rowsStr = ["A", "B", "C", "D", "E", "F", "G", "H"]
    rowsStr = rowsStr[::-1]

    fig = plt.figure(frameon=False)
    fig.set_size_inches(5, 8)
    ax = plt.Axes(fig, [0.0, 0.0, 1.0, 1.0])
    ax.set_axis_off()
    fig.add_axes(ax)

    ax.cla()
    plt.axis("equal")
    for xcord in range(0, cols):
        for ycord in range(0, rows):
            string = rowsStr[ycord] + colsStr[xcord]
            xpos = xcord * radius * 2 + radius
            ypos = ycord * radius * 2 + radius
            if string in selection:
                circle = plt.Circle(
                    (xpos, ypos),
                    radiusc,
                    facecolor=selectioncolors[selection.index(string)],
                    edgecolor="black",
                )
                ax.text(
                    xpos,
                    ypos,
                    string,
                    fontsize=10,
                    color="white",
                    horizontalalignment="center",
                    verticalalignment="center",
                )
            else:
                circle = plt.Circle(
                    (xpos, ypos), radiusc, facecolor="white", edgecolor="black"
                )
            ax.add_artist(circle)
    # inner rectangle
    ax.add_patch(
        patches.Rectangle(
            (0, 0),
            cols * 2 * radius,
            rows * 2 * radius,
            fill=False,
        )
    )
    # outer Rectangle
    ax.add_patch(
        patches.Rectangle(
            (0 - 2 * radius, 0),
            (cols + 1) * 2 * radius,
            (rows + 1) * 2 * radius,
            fill=False,
        )
    )

    # add rows and columns
    for xcord in range(0, cols):
        ax.text(
            xcord * 2 * radius + radius,
            rows * 2 * radius + radius,
            colsStr[xcord],
            fontsize=10,
            color="black",
            horizontalalignment="center",
            verticalalignment="center",
        )
    for ycord in range(0, rows):
        ax.text(
            -radius,
            ycord * 2 * radius + radius,
            rowsStr[ycord],
            fontsize=10,
            color="black",
            horizontalalignment="center",
            verticalalignment="center",
        )

    ax.set_xlim([-2 * radius, cols * 2 * radius])
    ax.set_ylim([0, (rows + 1) * 2 * radius])
    plt.title(platename + " - " + str(len(selection)) + " Staples")
    ax.set_xticks([])
    ax.set_yticks([])
    xsize = 13 * 2 * radius
    ysize = 9 * 2 * radius
    fig.set_size_inches(xsize, ysize)

    return fig


BasePlate = deepcopy(BASE_SEQUENCES)
PaintHandles = deepcopy(PAINT_SEQUENCES)

# list of standard paint sequences
allSeqShort = "None"
allSeqLong = " "

for i in range(1, len(PaintHandles)):
    allSeqShort = allSeqShort + ", " + PaintHandles[i][0]
    allSeqLong = allSeqLong + ", " + PaintHandles[i][1]


HEX_SIDE_HALF = 20
HEX_SCALE = 1
HEX_PEN = QtGui.QPen(QtGui.QBrush(QtGui.QColor("black")), 2)

LINE_PEN = QtGui.QPen(QtGui.QBrush(QtGui.QColor(205, 205, 205, 255)), 2)

# origami definition
rows = 12
rowIndex = [
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
]
columns = 16
columnIndex = range(1, columns + 1)
ORIGAMI_SITES = [(x, y) for x in range(rows) for y in range(columns)]

ind2remove = [
    (1, 2),
    (2, 2),
    (8, 2),
    (9, 2),
    (1, 6),
    (2, 6),
    (8, 6),
    (9, 6),
    (1, 10),
    (2, 10),
    (8, 10),
    (9, 10),
    (1, 14),
    (2, 14),
    (8, 14),
    (9, 14),
]
for element1 in ind2remove:
    for element2 in ORIGAMI_SITES:
        if element1 == element2:
            ORIGAMI_SITES.remove(element2)

# add color palette
maxbinding = max(ORIGAMI_SITES)
COLOR_SITES = [
    (0, maxbinding[1] + 3),
    (2, maxbinding[1] + 3),
    (3, maxbinding[1] + 3),
    (4, maxbinding[1] + 3),
    (5, maxbinding[1] + 3),
    (6, maxbinding[1] + 3),
    (7, maxbinding[1] + 3),
    (8, maxbinding[1] + 3),
    (10, maxbinding[1] + 3),
]

BINDING_SITES = ORIGAMI_SITES + COLOR_SITES

colorscheme = 0


rgbcolors = dict()
allcolors = dict()
if colorscheme:
    rgbcolors[0] = [205, 205, 205]
    rgbcolors[1] = [166, 206, 227]
    rgbcolors[2] = [31, 120, 180]
    rgbcolors[3] = [178, 223, 138]
    rgbcolors[4] = [51, 160, 44]
    rgbcolors[5] = [251, 154, 153]
    rgbcolors[6] = [227, 26, 28]
    rgbcolors[7] = [255, 255, 255]
    rgbcolors[8] = [205, 205, 205]
    allcolors[0] = QtGui.QColor(205, 205, 205, 255)  # DEFAULT,  GRAY
    allcolors[1] = QtGui.QColor(166, 206, 227, 255)
    allcolors[2] = QtGui.QColor(31, 120, 180, 255)
    allcolors[3] = QtGui.QColor(178, 223, 138, 255)
    allcolors[4] = QtGui.QColor(51, 160, 44, 255)
    allcolors[5] = QtGui.QColor(251, 154, 153, 255)
    allcolors[6] = QtGui.QColor(227, 26, 28, 255)
    allcolors[7] = QtGui.QColor(0, 0, 0, 255)  # BLACK
    allcolors[8] = QtGui.QColor(255, 255, 255, 255)  # WHITE

else:
    rgbcolors[0] = [0, 0, 0]  # is black to increase visibility
    rgbcolors[1] = [166, 206, 227]
    rgbcolors[2] = [31, 120, 180]
    rgbcolors[3] = [178, 223, 138]
    rgbcolors[4] = [51, 160, 44]
    rgbcolors[5] = [251, 154, 153]
    rgbcolors[6] = [227, 26, 28]
    rgbcolors[7] = [253, 191, 111]
    rgbcolors[8] = [205, 205, 205]
    allcolors[0] = QtGui.QColor(205, 205, 205, 255)  # DEFAULT,  GRAY
    allcolors[1] = QtGui.QColor(166, 206, 227, 255)
    allcolors[2] = QtGui.QColor(31, 120, 180, 255)
    allcolors[3] = QtGui.QColor(178, 223, 138, 255)
    allcolors[4] = QtGui.QColor(51, 160, 44, 255)
    allcolors[5] = QtGui.QColor(251, 154, 153, 255)
    allcolors[6] = QtGui.QColor(227, 26, 28, 255)
    allcolors[7] = QtGui.QColor(253, 191, 111, 255)  # B
    allcolors[8] = QtGui.QColor(255, 255, 255, 255)  # WHITE

for element in rgbcolors:
    rgbcolors[element][:] = [x / 255 for x in rgbcolors[element]]


defaultcolor = allcolors[0]
maxcolor = 8


def set_item_color(
    item: QtWidgets.QTableWidgetItem, color: QtGui.QColor
) -> None:
    """Fill a table cell with ``color`` and write it in black or white,
    whichever reads better, also in a dark theme."""
    item.setBackground(color)
    text = "black" if QtGui.QColor(color).lightnessF() > 0.5 else "white"
    item.setForeground(QtGui.QColor(text))


def indextoHex(y: int, x: int) -> tuple[float, float]:
    """Convert 2D index (row, col) to hexagonal coordinates."""
    hex_center_x = x * 1.5 * HEX_SIDE_HALF
    if _np.mod(x, 2) == 0:
        hex_center_y = -y * sqrt(3) / 2 * HEX_SIDE_HALF * 2
    else:
        hex_center_y = -(y + 0.5) * sqrt(3) / 2 * HEX_SIDE_HALF * 2
    return hex_center_x, hex_center_y


def indextoStr(x: int, y: int) -> tuple[str, int]:
    """Convert 2D index (col, row) to string representation."""
    rowStr = rowIndex[y]
    colStr = columnIndex[x]
    strIndex = (rowStr, colStr)
    return strIndex


class PipettingDialog(lib.Dialog):
    """Dialog for selecting the folder to create the .pdf file with
    displayed 96-well plated based on the .csv file with sequence
    information.

    ...

    Attributes
    ----------
    buttons : QtWidgets.QDialogButtonBox
        Button box containing the OK and Cancel buttons.
    csvCounter : QtWidgets.QLabel
        Label displaying the number of detected .csv files.
    folderEdit : QtWidgets.QLabel
        String displaying the selected folder.
    fulllist : list
        List containing the full data from the .csv files.
    loadButton : QtWidgets.QPushButton
        Button for selecting the folder.
    plateCounter : QtWidgets.QLabel
        Label displaying the number of detected plates.
    uniqueCounter : QtWidgets.QLabel
        Label displaying the number of detected unique sequences.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super(PipettingDialog, self).__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        self.setWindowTitle("Pipetting dialog")

        self.loadButton = QtWidgets.QPushButton("Select folder")
        self.folderEdit = QtWidgets.QLabel("")
        self.csvCounter = QtWidgets.QLabel("")
        self.plateCounter = QtWidgets.QLabel("")
        self.uniqueCounter = QtWidgets.QLabel("")

        self.fulllist = []

        self.loadButton.clicked.connect(self.loadFolder)

        layout.addWidget(self.loadButton)
        layout.addWidget(self.folderEdit)
        layout.addWidget(self.csvCounter)
        layout.addWidget(self.plateCounter)
        layout.addWidget(self.uniqueCounter)

        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )

        layout.addWidget(self.buttons)

        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    def loadFolder(self) -> None:
        """Load the selected folder and update the UI with the detected
        .csv files."""
        if hasattr(self, "pwd"):
            path = QtWidgets.QFileDialog.getExistingDirectory(
                self, "Select Directory", self.pwd
            )
        else:
            path = QtWidgets.QFileDialog.getExistingDirectory(
                self,
                "Select Directory",
            )
        if path:
            self.folderEdit.setText(path)
            self.fulllist = []  # the sequences of this folder only
            csvFiles = glob.glob(os.path.join(path, "*.csv"))
            csvCounter = len(csvFiles)
            self.csvCounter.setText(
                "A total of " + str(csvCounter) + " *.csv files detected."
            )
            platelist = []
            sequencelist = []
            for element in csvFiles:
                data = design.read_plate(element)
                for i in range(0, len(data)):
                    platelist.append(data[i][0])
                    sequencelist.append(data[i][3])
                    self.fulllist.append(data[i][0:4])

            self.plateCounter.setText(
                "A total of "
                + str(len(set(platelist)) - 1)
                + "  plates detected."
            )
            self.uniqueCounter.setText(
                "A total of "
                + str(len(set(sequencelist)) - 2)
                + "  unique sequences detected."
            )

    def getfulllist(self) -> list:
        """Return the fulllist attribute."""
        fulllist = self.fulllist
        return fulllist

    @staticmethod
    def getSchemes(
        parent: QtWidgets.QWidget | None = None,
        pwd: str | None = None,
    ) -> tuple[list, bool]:
        """Open the dialog and returns the results."""
        dialog = PipettingDialog(parent)
        if pwd:
            dialog.pwd = pwd
        result = dialog.exec()
        fulllist = dialog.getfulllist()

        return (fulllist, result == QtWidgets.QDialog.DialogCode.Accepted)


class SeqDialog(lib.Dialog):
    """Dialog for setting extensions based on the UI selection.

    ...

    Attributes
    ----------
    buttons : QtWidgets.QDialogButtonBox
        The button box containing the OK and Cancel buttons.
    ImagersLong : list of str
        The list of long names for the docking sequences (i.e., the
        sequences).
    ImagersShort : list of str
        The list of short names of the docking sequences (e.g., 5xR1).
    table : QtWidgets.QTableWidget
        The table widget displaying the extension information.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super(SeqDialog, self).__init__(parent)

        layout = QtWidgets.QVBoxLayout(self)

        self.table = QtWidgets.QTableWidget()
        self.table.setWindowTitle("Extension table")
        self.setWindowTitle("Extension table")
        self.resize(500, 285)
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(
            ("Pos, Color, Preselection, Shortname, Sequence").split(", ")
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.resizeColumnsToContents()

        layout.addWidget(self.table)

        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )

        layout.addWidget(self.buttons)

        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    def initTable(
        self,
        colorcounts: list[int],
        tableshort: list[str],
        tablelong: list[str],
    ) -> None:
        """Start the table given the selected colors.

        Parameters
        ----------
        colorcounts : list of int
            Number of times each color was selected in the UI.
        tableshort : list of str
            Short names for the docking sequences (e.g., 5xR1)
        tablelong : list of str
            Long names for the docking sequences (i.e., the DNA
            sequences).
        """
        # one row per color used; the last count is of uncolored sites
        noseq = _np.count_nonzero(colorcounts[:-1])
        # table definition
        self.table.setRowCount(noseq)
        rowRunner = 0
        for i in range(len(colorcounts) - 1):
            if colorcounts[i] > 0:
                self.table.setItem(
                    rowRunner,
                    0,
                    QtWidgets.QTableWidgetItem(str(i + 1)),
                )
                self.table.setItem(
                    rowRunner, 1, QtWidgets.QTableWidgetItem(f"Ext {i + 1}")
                )
                set_item_color(self.table.item(rowRunner, 1), allcolors[i + 1])
                self.table.setItem(
                    rowRunner, 3, QtWidgets.QTableWidgetItem(tableshort[i])
                )
                self.table.setItem(
                    rowRunner, 4, QtWidgets.QTableWidgetItem(tablelong[i])
                )
                rowRunner += 1

        self.ImagersShort = allSeqShort.split(", ")
        self.ImagersLong = allSeqLong.split(", ")

        comb = dict()

        for i in range(self.table.rowCount()):
            comb[i] = QtWidgets.QComboBox()

        for element in self.ImagersShort:
            for i in range(self.table.rowCount()):
                comb[i].addItem(element)

        for i in range(self.table.rowCount()):
            self.table.setCellWidget(i, 2, comb[i])
            comb[i].currentIndexChanged.connect(
                lambda state, indexval=i: self.changeComb(indexval)
            )

    def changeComb(self, indexval: int) -> None:
        """Update the table based on the selected combination."""
        sender = self.sender()
        comboval = sender.currentIndex()
        if comboval == 0:
            self.table.setItem(indexval, 3, QtWidgets.QTableWidgetItem("None"))
            self.table.setItem(indexval, 4, QtWidgets.QTableWidgetItem("None"))
        else:
            self.table.setItem(
                indexval,
                3,
                QtWidgets.QTableWidgetItem(self.ImagersShort[comboval]),
            )
            self.table.setItem(
                indexval,
                4,
                QtWidgets.QTableWidgetItem(self.ImagersLong[comboval]),
            )

    def readoutTable(self) -> tuple[list[str], list[str]]:
        """Read the docking sequences (short and long names) based on
        the state of the dialog.

        Returns
        -------
        tablelong : list of str
            Long names for the docking sequences (i.e., the DNA sequences).
        tableshort : list of str
            Short names for the docking sequences (e.g., 5xR1)
        """
        tableshort = ["None", "None", "None", "None", "None", "None", "None"]
        tablelong = ["None", "None", "None", "None", "None", "None", "None"]

        for i in range(self.table.rowCount()):
            # the row of color ``ext``; an empty cell sets no extension
            ext = int(self.table.item(i, 0).text()) - 1
            for column, table in ((3, tableshort), (4, tablelong)):
                item = self.table.item(i, column)
                if item is not None and item.text() != "":
                    table[ext] = item.text()
        return tablelong, tableshort


class FoldingDialog(lib.Dialog):
    """Dialog for calculating the volumes of reagents for preparing the
    given DNA origami.

    ...

    Attributes
    ----------
    clcButton : QPushButton
        The button to trigger recalculation of the folding information.
    exportButton : QPushButton
        The button to trigger export of the folding information.
    table : QTableWidget
        The table widget displaying the folding information.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super(FoldingDialog, self).__init__(parent)

        layout = QtWidgets.QVBoxLayout(self)
        self.table = QtWidgets.QTableWidget()
        self.table.setWindowTitle("Folding table")
        self.setWindowTitle("Folding table")
        self.resize(800, 285)
        self.table.horizontalHeader().setStretchLastSection(True)

        self.table.setRowCount(maxcolor - 1)
        self.table.setColumnCount(8)
        # PRE-SET LABELS
        self.table.setHorizontalHeaderLabels(
            [
                "Component",
                "Initial concentration[uM]",
                "Parts",
                "Pool-concentration[nM]",
                "Target concentration[nM]",
                "Volume[ul]",
                "Excess",
                "Colorcode",
            ]
        )
        self.clcButton = QtWidgets.QPushButton("Recalculate")
        self.clcButton.clicked.connect(self.clcExcess)
        self.exportButton = QtWidgets.QPushButton("Export")
        self.exportButton.clicked.connect(self.exportTable)
        layout.addWidget(self.table)
        layout.addWidget(self.clcButton)
        layout.addWidget(self.exportButton)
        self.table.resizeColumnsToContents()

    def exportTable(self) -> None:
        """Export the current table content to a .csv file."""
        table = dict()
        tablecontent = []
        tablecontent.append(
            [
                "Component",
                "Initial Concentration[uM]",
                "Parts",
                "Pool-Concentration[nM]",
                "Target Concentration[nM]",
                "Volume[ul]",
                "Excess",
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
            tablecontent.append(rowdata[:-1])  # do not save colorcode

        table[0] = tablecontent
        if hasattr(self, "pwd"):
            path, ext = lib.get_save_filename_ext_dialog(
                self, "Export folding table to.", self.pwd, filter="*.csv"
            )
        else:
            path, ext = lib.get_save_filename_ext_dialog(
                self, "Export folding table to.", filter="*.csv"
            )
        if path:
            design.save_plate(path, table)

    def clcExcess(self) -> None:
        """Calculate and update volumes to match desired
        concentrations, warning about values that are not numbers."""
        try:
            self._calculate_volumes()
        except (ValueError, ZeroDivisionError):
            QtWidgets.QMessageBox.warning(
                self,
                "Folding table",
                "The volumes cannot be calculated. Please enter non-zero"
                " numbers for the concentrations and the total volume and"
                " whole numbers for the parts and the excess.",
            )

    def _calculate_volumes(self) -> None:
        """Calculate and update volumes to match desired
        concentrations."""
        rowCount = self.table.rowCount()
        self.resize(800, 285 + (rowCount - 6) * 30)

        # Calculate pool concentration for all except the last 3 ()
        totalvolume = float(self.table.item(rowCount - 1, 5).text())

        # Calculate the Target concentration based on the excess
        for i in range(1, rowCount - 3):
            target = float(self.table.item(0, 4).text())
            excess = int(self.table.item(i, 6).text())
            self.writeTable(i, 4, str(target * excess))

        # Calculate the pool concentration
        for i in range(rowCount - 3):
            iconc = float(self.table.item(i, 1).text())
            parts = int(self.table.item(i, 2).text())
            # a mix without staples, e.g., the core mix of a design with
            # every site colored, is not added
            if parts == 0:
                content = 0
            else:
                content = _np.round((iconc / parts * 1000), decimals=3)
            self.writeTable(i, 3, str(content))

        # Calculate Volume based on pool and final concentration
        volume = _np.zeros(rowCount - 3)
        for i in range(rowCount - 3):
            target = float(self.table.item(i, 4).text())
            pool = float(self.table.item(i, 3).text())
            parts = int(self.table.item(i, 2).text())
            volume[i] = 0 if parts == 0 else target / pool * totalvolume
            self.writeTable(i, 5, str(_np.round(volume[i], decimals=3)))
        foldingbuffer = totalvolume / 10

        # Calculate Folding Buffer
        self.writeTable(rowCount - 2, 5, str(foldingbuffer))

        # Calculate remainging H20
        water = totalvolume - foldingbuffer - _np.sum(volume)

        self.writeTable(rowCount - 3, 5, str(_np.round(water, decimals=3)))
        # mark a negative volume; otherwise the table's own colors
        item = self.table.item(rowCount - 3, 5)
        if water < 0:
            set_item_color(item, QtGui.QColor("red"))
        else:
            item.setBackground(QtGui.QBrush())
            item.setForeground(QtGui.QBrush())

    def writeTable(self, row: int, col: int, content: str) -> None:
        self.table.setItem(row, col, QtWidgets.QTableWidgetItem(content))

    def colorTable(self, row: int, col: int, color: QtGui.QColor) -> None:
        set_item_color(self.table.item(row, col), color)


class PlateDialog(lib.Dialog):
    """Dialog for selecting plate export options.

    The user can choose either to export only the sequences needed for
    this design or to export full 2 full plates for all sequences used.
    Usually, the first option is preferred.

    Attributes
    ----------
    buttons : QtWidgets.QDialogButtonBox
        Button box with OK and Cancel buttons.
    info : QtWidgets.QLabel
        'Please make selection: '
    radio1 : QtWidgets.QRadioButton
        Button for selecting only the sequences needed for this design.
    radio2 : QtWidgets.QRadioButton
        Button for selecting full 2 full plates for all sequences used.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super(PlateDialog, self).__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        self.info = QtWidgets.QLabel("Please make selection:  ")
        self.radio1 = QtWidgets.QRadioButton(
            (
                "Export only the sequences needed for this design."
                " (176 staples in 2 plates)"
            )
        )
        self.radio2 = QtWidgets.QRadioButton(
            (
                "Export full 2 full plates for all sequences used"
                " (176 staples * number of unique sequences)"
            )
        )

        self.setWindowTitle("Plate export")
        layout.addWidget(self.info)
        layout.addWidget(self.radio1)
        layout.addWidget(self.radio2)

        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            QtCore.Qt.Orientation.Horizontal,
            self,
        )

        layout.addWidget(self.buttons)

        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    def evalSelection(self) -> int:
        """Evaluate the selected export option.

        Returns 0 for Cancel, 1 for Design and 2 for Full Plates.
        """
        if self.radio1.isChecked():
            selection = 1
        elif self.radio2.isChecked():
            selection = 2
        else:
            selection = 0
        return selection

    @staticmethod
    def getSelection(
        parent: QtWidgets.QWidget | None = None,
    ) -> tuple[int, bool]:
        dialog = PlateDialog(parent)
        result = dialog.exec()
        selection = dialog.evalSelection()
        return (selection, result == QtWidgets.QDialog.DialogCode.Accepted)


class BindingSiteItem(QtWidgets.QGraphicsPolygonItem):
    """Convenience class for creating the hexagonal polygon object.

    ...

    Parameters
    ----------
    y, x : int
        The row and column indices of the binding site.
    """

    def __init__(self, y: int, x: int) -> None:
        hex_center_x, hex_center_y = indextoHex(y, x)
        center = QtCore.QPointF(hex_center_x, hex_center_y)
        point1 = HEX_SCALE * HEX_SIDE_HALF * QtCore.QPointF(-1, 0) + center
        point2 = (
            HEX_SCALE * HEX_SIDE_HALF * QtCore.QPointF(-0.5, sqrt(3) / 2)
            + center
        )
        point3 = (
            HEX_SCALE * HEX_SIDE_HALF * QtCore.QPointF(0.5, sqrt(3) / 2)
            + center
        )
        point4 = HEX_SCALE * HEX_SIDE_HALF * QtCore.QPointF(1, 0) + center
        point5 = (
            HEX_SCALE * HEX_SIDE_HALF * QtCore.QPointF(0.5, -sqrt(3) / 2)
            + center
        )
        point6 = (
            HEX_SCALE * HEX_SIDE_HALF * QtCore.QPointF(-0.5, -sqrt(3) / 2)
            + center
        )
        points = [point1, point2, point3, point4, point5, point6]

        hexagonPointsF = QtGui.QPolygonF(points)
        super().__init__(hexagonPointsF)
        self.setPen(HEX_PEN)
        self.setBrush(defaultcolor)  # initialize all as gray


class Scene(QtWidgets.QGraphicsScene):
    """Display of the design consisting of hexagonal binding sites. Lets
    the user interact with the design by adding and removing docking
    strands.

    ...

    Attributes
    ----------
    allcords : list of tuples
        The coordinates of all binding sites.
    alllbl : dict
        The labels for all binding sites. These are the hexagons on the
        right side of the GUI showing the binding site names.
    alllblseq : dict
        The labels for all binding sites (sequences).
    cclabel : QtWidgets.QGraphicsTextItem
        Display of the currently selected color (found in the top right
        corner of the GUI).
    indices : list of int
        The indices of all binding sites.
    origamicoords : list of tuples
        The coordinates of all origami sites in hexagonal layout.
    origamiindices : list of int
        The indices of all origami sites as strings.
    tablelong : list of str
        Long names of docking sequences, i.e., the DNA sequences (if
        selected).
    tableshort : list of str
        Short names of docking sequences, e.g., 5xR1.
    window : QtWidgets.QMainWindow
        The main window of the application.
    """

    def addItem(self, item: QtWidgets.QGraphicsItem) -> None:
        """Add ``item`` to the scene; text in the windows' text color,
        see ``apply_theme``."""
        if isinstance(item, QtWidgets.QGraphicsTextItem):
            item.setDefaultTextColor(
                QtWidgets.QApplication.palette().color(
                    QtGui.QPalette.ColorRole.Text
                )
            )
        super().addItem(item)

    def apply_theme(self) -> None:
        """Draw the background and the text of the design in the colors
        of the windows (light or dark, see ``picasso.gui.theme``)."""
        palette = QtWidgets.QApplication.palette()
        self.setBackgroundBrush(palette.color(QtGui.QPalette.ColorRole.Base))
        text = palette.color(QtGui.QPalette.ColorRole.Text)
        for item in self.items():
            if isinstance(item, QtWidgets.QGraphicsTextItem):
                item.setDefaultTextColor(text)

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__()
        self.window = window
        for coords in BINDING_SITES:
            self.addItem(BindingSiteItem(*coords))
        self.allcords = []
        self.indices = []

        self.tableshort = [
            "None",
            "None",
            "None",
            "None",
            "None",
            "None",
            "None",
        ]
        self.tablelong = [
            "None",
            "None",
            "None",
            "None",
            "None",
            "None",
            "None",
        ]

        for coords in BINDING_SITES:
            y = coords[0]
            x = coords[1]
            hex_center_x, hex_center_y = indextoHex(y, x)
            self.allcords.append(
                (
                    hex_center_x * 0.125 * 4 / 3,
                    2.5 - hex_center_y * 0.125 * 2 / sqrt(3),
                )
            )  # 5nm spacing

        # Prepare file format for origami definition
        self.origamicoords = []
        self.origamiindices = []
        for coords in ORIGAMI_SITES:
            y = coords[0]
            x = coords[1]

            self.origamiindices.append((indextoStr(y, x)))
            hex_center_x, hex_center_y = indextoHex(y, x)
            self.origamicoords.append(
                (hex_center_x * 0.125, hex_center_y * 0.125)
            )

        # color palette
        allitems = self.items()
        lenitems = len(allitems)
        bindingitems = len(BINDING_SITES)
        paletteindex = lenitems - bindingitems

        allitems[paletteindex].setBrush(allcolors[1])
        allitems[paletteindex + maxcolor].setBrush(allcolors[0])
        for i in range(1, maxcolor):
            allitems[paletteindex + i].setBrush(allcolors[i])

        self.alllbl = dict()  # LABELS FOR COUNTING
        self.alllblseq = dict()  # LABELS FOR EXTENSIONS

        labelspacer = 0.5
        yoff = 0.2
        xoff = 0.2
        xofflbl = 1

        for i in range(0, maxcolor):
            self.alllbl[i] = QtWidgets.QGraphicsTextItem("   ")
            self.alllbl[i].setPos(
                *(
                    1.5
                    * HEX_SIDE_HALF
                    * (
                        labelspacer
                        + COLOR_SITES[7 - paletteindex - i][1]
                        + xoff
                    ),
                    -labelspacer
                    - sqrt(3)
                    * HEX_SIDE_HALF
                    * (COLOR_SITES[7 - paletteindex - i][0] + yoff),
                )
            )
            self.addItem(self.alllbl[i])

            self.alllblseq[i] = QtWidgets.QGraphicsTextItem("   ")
            self.alllblseq[i].setPos(
                *(
                    1.5
                    * HEX_SIDE_HALF
                    * (
                        labelspacer
                        + COLOR_SITES[7 - paletteindex - i][1]
                        + xofflbl
                    ),
                    -labelspacer
                    - sqrt(3)
                    * HEX_SIDE_HALF
                    * (COLOR_SITES[7 - paletteindex - i][0] + yoff),
                )
            )
            self.addItem(self.alllblseq[i])

        # MAKE A LABEL FOR THE CURRENTCOLOR
        self.cclabel = QtWidgets.QGraphicsTextItem("Selected color")
        self.cclabel.setPos(
            *(
                1.5
                * HEX_SIDE_HALF
                * (labelspacer + COLOR_SITES[8 - paletteindex][1] + xofflbl),
                -labelspacer
                - sqrt(3)
                * HEX_SIDE_HALF
                * (COLOR_SITES[8 - paletteindex][0] + yoff),
            )
        )
        self.addItem(self.cclabel)

        # MAKE A LABEL FOR THE HEXAGONS POINTING DOWNWARDS Ideally: Gray V
        # isolated ones:
        index1 = [3, 3, 3, 3, 10, 10, 10, 10]
        index2 = [2, 6, 10, 14, 2, 6, 10, 14]
        line1 = dict()
        line2 = dict()

        for i in range(len(index1)):
            hex_center_x, hex_center_y = indextoHex(index1[i], index2[i])

            startpoint = QtCore.QPointF(
                hex_center_x - 0.5 * HEX_SIDE_HALF,
                hex_center_y - 0.5 * HEX_SIDE_HALF + 2,
            )
            midpoint = QtCore.QPointF(
                hex_center_x, hex_center_y + 0.5 * HEX_SIDE_HALF
            )
            endpoint = QtCore.QPointF(
                hex_center_x + 0.5 * HEX_SIDE_HALF,
                hex_center_y - 0.5 * HEX_SIDE_HALF + 2,
            )

            line1[i] = QtWidgets.QGraphicsLineItem(
                QtCore.QLineF(startpoint, midpoint)
            )
            line2[i] = QtWidgets.QGraphicsLineItem(
                QtCore.QLineF(midpoint, endpoint)
            )

            line1[i].setPen(LINE_PEN)
            line2[i].setPen(LINE_PEN)

            self.addItem(line1[i])
            self.addItem(line2[i])

        self.evaluateCanvas()

    def mousePressEvent(self, event: QtCore.QEvent) -> None:
        """Handle mouse press events on the canvas. Colors the selected
        origami binding site or changes selected color."""
        clicked_item = self.itemAt(
            event.scenePos(), self.window.view.transform()
        )
        if clicked_item:
            if clicked_item.type() == 5:
                allitems = self.items()
                lenitems = len(allitems)
                bindingitems = len(BINDING_SITES)
                paletteindex = lenitems - bindingitems
                selectedcolor = allitems[paletteindex].brush().color()

                palette_map = {
                    allitems[paletteindex + i]: allcolors[i]
                    for i in range(1, maxcolor + 1)
                }
                # index 8 (last) resets to default gray
                palette_map[allitems[paletteindex + maxcolor]] = defaultcolor

                if clicked_item == allitems[paletteindex]:
                    pass  # clicked the "current color" swatch — do nothing
                elif clicked_item in palette_map:
                    new_color = palette_map[clicked_item]
                    allitems[paletteindex].setBrush(QtGui.QBrush(new_color))
                else:
                    currentcolor = clicked_item.brush().color()
                    if currentcolor == selectedcolor:
                        clicked_item.setBrush(defaultcolor)
                    else:
                        clicked_item.setBrush(QtGui.QBrush(selectedcolor))
                self.evaluateCanvas()

    def evaluateCanvas(self) -> list[int]:
        """Read out color values and make a list with corresponding
        colors."""
        allitems = self.items()
        lenitems = len(allitems)
        bindingitems = len(BINDING_SITES)
        origamiitems = len(ORIGAMI_SITES)
        paletteindex = lenitems - bindingitems + 9
        canvascolors = []
        self.colorcounts = []
        for i in range(0, origamiitems):
            currentcolor = allitems[paletteindex + i].brush().color()
            for j in range(0, maxcolor):
                if currentcolor == allcolors[j]:
                    canvascolors.append(j)
        for i in range(0, maxcolor):
            tocount = i + 1
            if i == maxcolor - 1:
                tocount = 0
            count = canvascolors.count(tocount)
            if count == 0:
                self.alllbl[i].setPlainText("   ")
            else:
                self.alllbl[i].setPlainText(str(canvascolors.count(tocount)))
            self.colorcounts.append(count)
        return canvascolors

    def updateExtensions(self, tableshort: list[str]) -> None:
        """Take a list of short extension names (e.g., 5xR1) and update
        the display."""
        for i in range(0, maxcolor - 1):
            if tableshort[i] == "None":
                self.alllblseq[i].setPlainText("   ")
            else:
                self.alllblseq[i].setPlainText(tableshort[i])
                #

    def saveExtensions(
        self,
        tableshort: list[str],
        tablelong: list[str],
    ) -> None:
        """Change the attributes to store docking sequences."""
        self.tableshort = tableshort
        self.tablelong = tablelong

    def clearCanvas(self) -> None:
        """Reset to the initial state (no docking strands)."""
        allitems = self.items()
        lenitems = len(allitems)
        bindingitems = len(BINDING_SITES)
        origamiitems = len(ORIGAMI_SITES)
        paletteindex = lenitems - bindingitems + 9

        for i in range(0, origamiitems):
            allitems[paletteindex + i].setBrush(QtGui.QBrush(defaultcolor))

        self.saveExtensions(
            ["None", "None", "None", "None", "None", "None", "None"],
            ["None", "None", "None", "None", "None", "None", "None"],
        )
        self.updateExtensions(
            ["None", "None", "None", "None", "None", "None", "None"]
        )
        self.evaluateCanvas()

    def vectorToString(self, x: lib.FloatArray1D) -> str:
        """Convert a numpy vector to a string representation."""
        x_arrstr = _np.char.mod("%f", x)
        x_str = ", ".join(x_arrstr)
        return x_str

    def vectorToStringInt(self, x: lib.IntArray1D) -> str:
        """Convert a numpy vector of integers to a string
        representation."""
        x_arrstr = _np.char.mod("%i", x)
        x_str = ", ".join(x_arrstr)
        return x_str

    def saveCanvas(self, path: str) -> None:
        """Save the current origami to the given path."""
        canvascolors = self.evaluateCanvas()[::-1]
        structurec = []
        structureInd = []
        for x in range(0, len(canvascolors)):
            structurec.append(
                (self.allcords[x][0], self.allcords[x][1], canvascolors[x])
            )

        for x in range(0, len(canvascolors)):
            structureInd.append(
                [
                    self.origamiindices[x][0],
                    self.origamiindices[x][1],
                    canvascolors[x],
                ]
            )

        # Coordinates for picasso simulate
        structurex = []
        structurey = []
        structureex = []
        for element in structurec:
            if element[2] != 0:
                structurex.append(element[0])
                structurey.append(element[1])
                structureex.append(element[2])
        structurex = self.vectorToString(structurex)
        structurey = self.vectorToString(structurey)
        structureex = self.vectorToStringInt(structureex)

        info = {
            **lib.step_info("Design"),
            "Structure": structureInd,
            "Extensions Short": self.tableshort,
            "Extensions Long": self.tablelong,
            "Structure.StructureX": structurex,
            "Structure.StructureY": structurey,
            "Structure.StructureEx": structureex,
        }
        design.save_info(path, info)

    def loadCanvas(self, path: str) -> bool:
        """Load the origami design from the given path.

        Returns
        -------
        loaded : bool
            False if the file holds no design; the canvas is unchanged.
        """
        info = _io.load_info(path)
        try:
            structure = info[0]["Structure"]
            tableshort = info[0]["Extensions Short"]
            tablelong = info[0]["Extensions Long"]
        except (KeyError, IndexError, TypeError):
            self.window.statusBar().showMessage(
                "Error. Filetype not recognized"
            )
            return False
        structure = structure[::-1]
        allitems = self.items()
        lenitems = len(allitems)
        bindingitems = len(BINDING_SITES)
        origamiitems = len(ORIGAMI_SITES)
        paletteindex = lenitems - bindingitems + 9

        for i in range(0, origamiitems):
            colorindex = structure[i][2]
            allitems[paletteindex + i].setBrush(
                QtGui.QBrush(allcolors[colorindex])
            )

        self.evaluateCanvas()
        self.tableshort = tableshort
        self.tablelong = tablelong
        self.updateExtensions(self.tableshort)
        return True

    def readCanvas(self) -> dict:
        """Load the designed origami into plates containing the plate
        name, position, docking sequences and their names and colors."""
        allplates = dict()
        canvascolors = self.evaluateCanvas()[::-1]
        ExportPlate = deepcopy(BASE_SEQUENCES)

        ExportPlate[0] = ["Position", "Name", "Sequence", "Color"]
        for i in range(0, len(canvascolors)):
            if canvascolors[i] == 0:
                ExportPlate[1 + i] = [
                    ExportPlate[1 + i][0],
                    ExportPlate[1 + i][1],
                    ExportPlate[1 + i][2],
                    canvascolors[i],
                ]
                pass
            else:
                ExportPlate[1 + i][2] = (
                    ExportPlate[1 + i][2]
                    + " "
                    + self.tablelong[canvascolors[i] - 1]
                )
                ExportPlate[1 + i][1] = (
                    ExportPlate[1 + i][1][:-3]
                    + self.tableshort[canvascolors[i] - 1]
                )
                ExportPlate[1 + i] = [
                    ExportPlate[1 + i][0],
                    ExportPlate[1 + i][1],
                    ExportPlate[1 + i][2],
                    canvascolors[i],
                ]

        allplates[0] = design.convert_plate_index_color(ExportPlate, "CUSTOM")
        return allplates

    def preparePlate(self, mode: int) -> dict:
        """Read out the canvas and prepare plates for either only the
        chosen docking strands modifications or for all sequences."""

        # reads out the canvas, modifies BasePlate
        canvascolors = self.evaluateCanvas()[::-1]

        colors = list(set(canvascolors))
        allplates = dict()

        if mode == 2:  # generate a full plate for each used extension
            # get number of plates
            noplates = len(set(canvascolors))
            for j in range(0, noplates):
                if colors[j] == 0:
                    allplates[j] = design.convert_plate_index(
                        deepcopy(BASE_SEQUENCES), "BLK"
                    )
                else:
                    ExportPlate = deepcopy(BASE_SEQUENCES)
                    for i in range(0, len(canvascolors)):
                        ExportPlate[1 + i][2] = (
                            ExportPlate[1 + i][2]
                            + " "
                            + self.tablelong[colors[j] - 1]
                        )
                        ExportPlate[1 + i][1] = (
                            ExportPlate[1 + i][1][:-3]
                            + self.tableshort[colors[j] - 1]
                        )
                    allplates[j] = design.convert_plate_index(
                        ExportPlate, self.tableshort[colors[j] - 1]
                    )

        elif mode == 1:  # only one plate with the modifications
            ExportPlate = deepcopy(BASE_SEQUENCES)
            for i in range(0, len(canvascolors)):
                if canvascolors[i] == 0:
                    pass
                else:
                    ExportPlate[1 + i][2] = (
                        ExportPlate[1 + i][2]
                        + " "
                        + self.tablelong[canvascolors[i] - 1]
                    )
                    ExportPlate[1 + i][1] = (
                        ExportPlate[1 + i][1][:-3]
                        + self.tableshort[canvascolors[i] - 1]
                    )

            allplates[0] = design.convert_plate_index(ExportPlate, "CUSTOM")

        return allplates


def _match_pipett_sequences(
    structureData: list,
    fulllist: list,
) -> tuple[list, list, list]:
    """Match structure sequences against the reference plate list.

    Returns
    -------
    tuple[list, list, list]
        ``(fullpipettlist, pipettlist, platelist)``
    """
    fullpipettlist = [
        ["PLATE NAME", "PLATE POSITION", "OLIGO NAME", "SEQUENCE", "COLOR"]
    ]
    pipettlist: list = []
    platelist: list = []

    for i in range(1, len(structureData)):
        sequencerow = structureData[i]
        sequence = sequencerow[3]
        fullpipettlist.append(sequencerow)
        fullpipettlist[i][0] = "NOT FOUND"
        if fullpipettlist[i][2] == " ":
            fullpipettlist[i][0] = "BIOTIN PLACEHOLDER"
        if sequence != " ":
            for fulllistrow in fulllist:
                if sequence == fulllistrow[3]:
                    pipettlist.append(
                        [
                            fulllistrow[0],
                            fulllistrow[1],
                            fulllistrow[2],
                            fulllistrow[3],
                            rgbcolors[sequencerow[4]],
                        ]
                    )
                    platelist.append(fulllistrow[0])
                    del fullpipettlist[-1]
                    fullpipettlist.append(fulllistrow)
                    break  # first found will be taken

    return fullpipettlist, pipettlist, platelist


def _build_plate_figures(
    pipettlist: list,
    platelist: list,
) -> tuple[dict, list]:
    """Build per-plate figures for the pipetting scheme.

    Returns
    -------
    tuple[dict, list]
        ``(allfig, platenames)``
    """
    platenames = sorted(set(platelist))
    allfig: dict = {}

    for x, platename in enumerate(platenames):
        selection = [e[1] for e in pipettlist if e[0] == platename]
        selectioncolors = [e[4] for e in pipettlist if e[0] == platename]
        allfig[x] = plotPlate(selection, selectioncolors, platename)

    return allfig, platenames


class Window(QtWidgets.QMainWindow):
    """Main window displaying the origami and providing the interface.

    ...

    Attributes
    ----------
    mainscene : Scene
        The main scene displaying the origami design.
    pwd : str
        The current working directory.
    view : QtWidgets.QGraphicsView
        The main view displaying the origami design.
    """

    def __init__(self) -> None:
        super().__init__()
        # long messages end with "..." instead of being cut off
        lib.use_elided_status_bar(self)
        self.mainscene = Scene(self)
        # the design follows the light or dark theme of the windows
        self.mainscene.apply_theme()
        theme.hub().changed.connect(self._on_theme_changed)
        self.view = QtWidgets.QGraphicsView(self.mainscene)
        self.view.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        self.setCentralWidget(self.view)
        self.statusBar().showMessage(
            "Ready."
        )  # . . Sequences loaded from " + BaseSequencesFile + ".")
        self.user_settings_dialog = lib.UserSettingsDialog(self)

    def openDialog(self) -> None:
        """Open a dialog to select a design file."""
        if hasattr(self, "pwd"):
            path, ext = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open design", self.pwd, filter="*.yaml"
            )
        else:
            path, ext = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open design", filter="*.yaml"
            )
        if path:
            if self.mainscene.loadCanvas(path):
                self.statusBar().showMessage("File loaded from: " + path)
                self.pwd = os.path.dirname(path)
        else:
            self.statusBar().showMessage(
                "Filename not specified. File not loaded."
            )

    def saveDialog(self) -> None:
        """Open a dialog to save the design file."""
        if hasattr(self, "pwd"):
            path, ext = lib.get_save_filename_ext_dialog(
                self, "Save design to..", self.pwd, filter="*.yaml"
            )
        else:
            path, ext = lib.get_save_filename_ext_dialog(
                self, "Save design to..", filter="*.yaml"
            )
        if path:
            base, ext = os.path.splitext(path)
            if ext == ".yml":
                path = base + ".yaml"
            self.mainscene.saveCanvas(path)
            self.statusBar().showMessage("File saved as: " + path)
            self.pwd = os.path.dirname(path)
        else:
            self.statusBar().showMessage(
                "Filename not specified. Design not saved."
            )

    def clearDialog(self) -> None:
        """Reset the origami design, asking first."""
        reply = QtWidgets.QMessageBox.question(
            self,
            "Clear design",
            "This clears the current design; unsaved changes are lost.\n"
            "Do you want to continue?",
            QtWidgets.QMessageBox.StandardButton.Discard
            | QtWidgets.QMessageBox.StandardButton.Cancel,
            QtWidgets.QMessageBox.StandardButton.Cancel,
        )
        if reply != QtWidgets.QMessageBox.StandardButton.Discard:
            return
        self.mainscene.clearCanvas()
        self.statusBar().showMessage("Cleared.")

    def _on_theme_changed(self, _appearance) -> None:
        self.mainscene.apply_theme()

    def takeScreenshot(self) -> None:
        """Screenshot the current view."""
        filetypes = "*.png;;*.pdf"
        if hasattr(self, "pwd"):
            path, filter = lib.get_save_filename_ext_dialog(
                self, "Save Screenshot to..", self.pwd, filter=filetypes
            )
        else:
            path, filter = lib.get_save_filename_ext_dialog(
                self, "Save Screenshot to..", filter=filetypes
            )
        if path:
            if filter == "*.png":
                # p = QtGui.QPixmap.grab(self.view)
                p = self.view.grab()
                p.save(path, filter[2:])
            else:
                pdf_printer = QtPrintSupport.QPrinter()
                pdf_printer.setOutputFormat(
                    QtPrintSupport.QPrinter.OutputFormat.PdfFormat
                )
                pdf_printer.setOutputFileName(path)
                pdf_painter = QtGui.QPainter()
                pdf_painter.begin(pdf_printer)
                self.view.render(pdf_painter)
                pdf_painter.end()

            self.statusBar().showMessage("Screenshot saved to {}".format(path))
        else:
            self.statusBar().showMessage(
                "Filename not specified. Screenshot not saved."
            )

    def setSeq(self) -> None:
        """Set the sequence of the origami design, i.e., choose the
        dockings sequences."""
        colorcounts = self.mainscene.colorcounts
        if sum(colorcounts[0:-1]) > 0:
            sdialog = SeqDialog()
            sdialog.initTable(
                colorcounts,
                self.mainscene.tableshort,
                self.mainscene.tablelong,
            )
            ok = sdialog.exec()
            tablelong, tableshort = sdialog.readoutTable()
            if ok:
                self.mainscene.updateExtensions(tableshort)
                self.mainscene.saveExtensions(tableshort, tablelong)
                self.statusBar().showMessage("Extensions set.")
        else:
            self.statusBar().showMessage(
                "No hexagons marked. Please select first."
            )

    def checkSeq(self) -> int:
        """Check the sequence of the origami design.

        Returns the number of errors founds which happen when the
        docking strands are not named but the DNA sequence is specified
        or vice versa."""
        colorcounts = self.mainscene.colorcounts
        tableshort = self.mainscene.tableshort
        tablelong = self.mainscene.tablelong
        errors = 0
        for i in range(len(colorcounts) - 1):
            if colorcounts[i] != 0 and "None" in (tableshort[i], tablelong[i]):
                errors += 1

        return errors

    def generatePlates(self) -> None:
        """Generate the plates for ordering DNA sequences for the
        specific origami design, saved in a .csv format."""
        seqcheck = self.checkSeq()
        if self.mainscene.tableshort == [
            "None",
            "None",
            "None",
            "None",
            "None",
            "None",
            "None",
        ]:
            self.statusBar().showMessage(
                "Error: No extensions have been set."
                " Please set extensions first."
            )
        elif seqcheck >= 1:
            self.statusBar().showMessage(
                "Error: "
                + str(seqcheck)
                + " color(s) do not have extensions. Please set first."
            )
        else:
            selection, ok = PlateDialog.getSelection()
            if ok:
                if selection == 0:
                    pass
                else:
                    allplates = self.mainscene.preparePlate(selection)
                    self.statusBar().showMessage(
                        "A total of "
                        + str(len(allplates) * 2)
                        + " Plates generated."
                    )
                    if hasattr(self, "pwd"):
                        path, ext = lib.get_save_filename_ext_dialog(
                            self,
                            "Save csv files to.",
                            self.pwd,
                            filter="*.csv",
                        )
                    else:
                        path, ext = lib.get_save_filename_ext_dialog(
                            self, "Save csv files to.", filter="*.csv"
                        )
                    if path:
                        design.save_plate(path, allplates)
                        self.statusBar().showMessage(
                            "Plates saved to : " + path
                        )
                        self.pwd = os.path.dirname(path)
                    else:
                        self.statusBar().showMessage(
                            "Filename not specified. Plates not saved."
                        )

    def _save_pipett_pdf(self, allfig: dict, platenames: list) -> str:
        """Open a save dialog and export all plate figures to a PDF.

        Returns
        -------
        path : str
            The saved PDF, or an empty string if saving was canceled.
        """
        if hasattr(self, "pwd"):
            path, ext = lib.get_save_filename_ext_dialog(
                self,
                "Save pipetting schemes to.",
                self.pwd,
                filter="*.pdf",
            )
        else:
            path, ext = lib.get_save_filename_ext_dialog(
                self, "Save pipetting schemes to.", filter="*.pdf"
            )
        if path:
            progress = lib.ProgressDialog(
                "Exporting PDFs", 0, len(platenames), self
            )
            progress.set_value(0)
            progress.show()
            with PdfPages(path) as pdf:
                for x in range(len(platenames)):
                    progress.set_value(x)
                    pdf.savefig(
                        allfig[x],
                        bbox_inches="tight",
                        pad_inches=0.2,
                        dpi=200,
                    )
            progress.close()
            self.statusBar().showMessage("Pipetting scheme saved to: " + path)
            self.pwd = os.path.dirname(path)
        return path

    def pipettingScheme(self) -> None:
        """Creates the pipetting scheme (i.e., the .pdf file showing
        which wells in the 96-well plates should be used)."""
        seqcheck = self.checkSeq()
        no_ext_set = all(s == "None" for s in self.mainscene.tableshort)
        if no_ext_set:
            self.statusBar().showMessage(
                "Error: No extensions have been set."
                " Please set extensions first."
            )
            return
        if seqcheck >= 1:
            self.statusBar().showMessage(
                f"Error: {seqcheck} Color(s) do not have extensions."
                " Please set first."
            )
            return

        structureData = self.mainscene.readCanvas()[0]
        pwd = getattr(self, "pwd", [])
        fulllist, ok = PipettingDialog.getSchemes(pwd=pwd)
        if not ok:
            self.statusBar().showMessage("Canceled. Scheme not created.")
            return
        if not fulllist:
            self.statusBar().showMessage("No *.csv found. Scheme not created.")
            return

        _, pipettlist, platelist = _match_pipett_sequences(
            structureData, fulllist
        )
        noplates = len(set(platelist))
        n_needed = len(structureData) - 1 - 16
        n_missing = n_needed - len(pipettlist)
        if n_missing == 0:
            self.statusBar().showMessage(
                f"All sequences found in {noplates} Plates."
                " Pipetting scheme complete."
            )
        else:
            # said before saving, and not only in the status bar, which
            # the saved message would replace
            missing = (
                f"{n_missing} of the {n_needed} sequences of the design "
                "were not found in the .csv files of the chosen folder."
            )
            self.statusBar().showMessage("Error: " + missing)
            QtWidgets.QMessageBox.warning(
                self,
                "Sequences missing",
                missing + " The pipetting scheme shows only the sequences"
                " that were found. Please check the .csv files.",
            )

        allfig, platenames = _build_plate_figures(pipettlist, platelist)
        try:
            path = self._save_pipett_pdf(allfig, platenames)
        finally:
            for fig in allfig.values():
                plt.close(fig)
        if path and n_missing:
            self.statusBar().showMessage(
                f"Pipetting scheme saved to: {path} ({n_missing} sequences "
                "missing)."
            )

    def foldingScheme(self) -> None:
        """Run the folding dialog to get volumes to mix."""
        fdialog = FoldingDialog()  # Initialize FoldingDialog Class
        # Fill with Data
        colorcounts = self.mainscene.colorcounts
        # one mix per color used; the last count is of uncolored sites
        noseq = _np.count_nonzero(colorcounts[:-1])

        if hasattr(self, "pwd"):
            fdialog.pwd = self.pwd

        fdialog.table.setRowCount(noseq + 6)

        fdialog.writeTable(0, 0, "Scaffold")
        fdialog.writeTable(0, 1, str(0.1))
        fdialog.writeTable(0, 2, str(1))
        fdialog.writeTable(0, 4, str(10))
        fdialog.writeTable(0, 6, str(1))

        # BLK STAPLES: 10 x
        fdialog.writeTable(1, 0, "Core Mix")
        fdialog.writeTable(1, 1, str(100))
        fdialog.writeTable(1, 2, str(colorcounts[len(colorcounts) - 1]))
        fdialog.writeTable(1, 6, str(10))
        fdialog.writeTable(1, 7, "")
        fdialog.colorTable(1, 7, allcolors[0])

        mixno = 0
        # MODIFIED STAPLES: 100x

        for i in range(len(colorcounts) - 1):
            if colorcounts[i] != 0:
                fdialog.writeTable(
                    mixno + 2,
                    0,
                    self.mainscene.tableshort[i] + " Mix",
                )
                fdialog.writeTable(mixno + 2, 2, str(colorcounts[i]))
                fdialog.writeTable(mixno + 2, 1, str(100))
                fdialog.writeTable(mixno + 2, 6, str(100))
                fdialog.writeTable(mixno + 2, 7, "")
                index = i + 1
                fdialog.colorTable(mixno + 2, 7, allcolors[index])

                mixno = mixno + 1

        fdialog.writeTable(mixno + 2, 0, "Biotin 1:10")
        fdialog.writeTable(mixno + 2, 1, str(100))
        fdialog.writeTable(mixno + 2, 2, str(80))
        fdialog.writeTable(mixno + 2, 6, str(25))

        fdialog.writeTable(mixno + 3, 0, "H2O")

        fdialog.writeTable(mixno + 4, 0, "10x Folding Buffer")

        fdialog.writeTable(mixno + 5, 0, "Total Volume")
        fdialog.writeTable(mixno + 5, 5, str(40))

        fdialog.clcExcess()

        # MAKE TABLE INTERACTIVE
        fdialog.exec()


class MainWindow(QtWidgets.QWidget):
    """Main window for the Picasso application."""

    DOCS_URL = docs_url("design.html")

    def __init__(self):
        super(MainWindow, self).__init__()
        self.setWindowTitle(f"Picasso v{__version__}: Design")
        this_directory = os.path.dirname(os.path.realpath(__file__))
        icon_path = os.path.join(this_directory, "icons", "design.ico")
        icon = QtGui.QIcon(icon_path)
        self.setWindowIcon(icon)
        self.resize(800, 600)
        self.initUI()

    def initUI(self):

        # create window with canvas
        self.window = Window()

        # define buttons
        loadbtn = QtWidgets.QPushButton("Load")
        loadbtn.setToolTip("Load a design from a .yaml file.")
        savebtn = QtWidgets.QPushButton("Save")
        savebtn.setToolTip("Save the design to a .yaml file.")
        clearbtn = QtWidgets.QPushButton("Clear")
        clearbtn.setToolTip("Clear the current design.")
        sshotbtn = QtWidgets.QPushButton("Screenshot")
        sshotbtn.setToolTip("Take a screenshot of the current design.")
        seqbtn = QtWidgets.QPushButton("Extensions")
        seqbtn.setToolTip("Set the docking strand extensions per color.")
        platebtn = QtWidgets.QPushButton("Get plates")
        platebtn.setToolTip("Generate .csv files for ordering the DNA.")
        pipettbtn = QtWidgets.QPushButton("Pipetting scheme")
        pipettbtn.setToolTip("Generate a pipetting scheme (.pdf) for mixing.")
        foldbtn = QtWidgets.QPushButton("Folding scheme")
        foldbtn.setToolTip("Calculate concentrations and volumes for folding.")
        for button, name in (
            (loadbtn, "open"),
            (savebtn, "save"),
            (clearbtn, "clear"),
            (sshotbtn, "export-view"),
            (seqbtn, "extensions"),
            (platebtn, "plates"),
            (pipettbtn, "pipetting"),
            (foldbtn, "folding"),
        ):
            button.setIcon(theme.icon(name))

        loadbtn.clicked.connect(self.window.openDialog)
        savebtn.clicked.connect(self.window.saveDialog)
        clearbtn.clicked.connect(self.window.clearDialog)
        sshotbtn.clicked.connect(self.window.takeScreenshot)
        seqbtn.clicked.connect(self.window.setSeq)
        platebtn.clicked.connect(self.window.generatePlates)
        pipettbtn.clicked.connect(self.window.pipettingScheme)
        foldbtn.clicked.connect(self.window.foldingScheme)

        hbox = QtWidgets.QHBoxLayout()
        hbox.addWidget(lib.HelpButton(self.DOCS_URL))
        hbox.addWidget(loadbtn)
        hbox.addWidget(savebtn)
        hbox.addWidget(clearbtn)
        hbox.addWidget(sshotbtn)
        hbox.addWidget(seqbtn)
        hbox.addWidget(platebtn)
        hbox.addWidget(pipettbtn)
        hbox.addWidget(foldbtn)

        # set layout
        vbox = QtWidgets.QVBoxLayout()
        vbox.addWidget(self.window)
        vbox.addLayout(hbox)
        self.setLayout(vbox)

        menu_bar = QtWidgets.QMenuBar(self)
        file_menu = menu_bar.addMenu("File")
        picasso_settings_action = file_menu.addAction("Picasso settings...")
        picasso_settings_action.setIcon(theme.icon("picasso-settings"))
        picasso_settings_action.triggered.connect(
            self.window.user_settings_dialog.show
        )
        theme.add_menu_action(file_menu)
        shortcuts.add_menu_action(file_menu)
        self.plugin_menu = menu_bar.addMenu("Plugins")  # do not delete
        shortcuts.install(self, "Design")


def main() -> None:
    """Start Picasso: Design - see ``picasso.gui.app.run_gui``."""
    sys.exit(run_gui(MainWindow, "design"))


if __name__ == "__main__":
    main()
