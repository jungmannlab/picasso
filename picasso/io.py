"""
picasso.io
~~~~~~~~~~

General purpose library for handling input and output of files.

:authors: Joerg Schnitzbauer, Maximilian Thomas Strauss,
    Rafal Kowalewski
:copyright: Copyright (c) 2016-2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import abc
import copy
import datetime
import functools
import glob
import logging
import re
import json
import os
import shutil
import tempfile
import threading
import time
import warnings
import weakref
from collections.abc import Sequence
from typing import Callable, Literal, TYPE_CHECKING

import tifffile
import yaml
import h5py
import nd2
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from . import spinna

from . import lib, __version__, docs_url

from .ext.bitplane import IMSFile

# Optional vendor readers for Zeiss .czi and Leica .lif movies and
# PicoQuant .ptu confocal scans. All are Christoph Gohlke's BSD-licensed
# libraries (same author as tifffile) and require Python >= 3.12, so
# they are optional dependencies (extras ``czi`` / ``lif`` / ``ptu``).
# When absent, the corresponding extensions are simply not advertised
# and the loaders raise a helpful ImportError.
try:
    import czifile
except ImportError:
    czifile = None
try:
    import liffile
except ImportError:
    liffile = None
try:
    import ptufile
except ImportError:
    ptufile = None

__all__ = [
    # localizations
    "load_locs",
    "save_locs",
    "validate_locs",
    "get_format_version",
    "check_format_version",
    "FORMAT_VERSION",
    "LOCS_FORMAT_VERSION",
    "MINIMUM_COLUMNS",
    "MINIMUM_METADATA_KEYS",
    "load_info",
    "save_info",
    "save_datasets",
    # movies
    "load_movie",
    "load_movie_all",
    "load_tif_concatenated",
    "find_tif_movies",
    "find_movies",
    "save_raw",
    "AbstractPicassoMovie",
    "ConcatenatedTiffMovie",
    # calibrations
    "load_any_calibration",
    "save_any_calibration",
    "load_calibration",
    "save_calibration",
    "load_spline_calibration",
    "save_spline_calibration",
    "load_camera_calibration",
    "save_camera_calibration",
    # identifications, picks, drift, masks and structures
    "load_identifications",
    "save_identifications",
    "load_picks",
    "save_picks",
    "picks_dict",
    "recorded_picks",
    "picks_from_metadata",
    "load_drift",
    "save_drift",
    "load_mask",
    "load_structures",
    # other software
    "import_ts",
    "export_thunderstorm",
    "import_text",
    "read_text_table",
    "guess_text_columns",
    "import_vutara",
    "split_vutara_channels",
    "import_abbelight",
    "import_smap",
    "export_smap",
    "import_pyme",
    "split_pyme_channels",
    "export_pyme",
    "export_pyme_multi",
    "import_minflux",
    "split_minflux_channels",
    "export_txt_imagej",
    "export_txt_nis",
    "export_xyz_chimera",
    "export_3d_visp",
    # errors
    "NoMetadataFileError",
    "FileFormatError",
    "MissingPixelsizeError",
    "MissingPrecisionError",
    "PathTooLongError",
]


# MicroManager OME-TIFF files make tifffile log a couple of benign
# messages that are unused by Picasso (frames and the metadata we read
# are unaffected):
#   * continuation files store a non-ASCII ImageDescription (tag 270),
#     triggering a "coercing invalid ASCII to bytes" warning;
#   * the MicroManagerMetadata tag (50839) can carry a zero value
#     offset, which tifffile reports at ERROR level as
#     "<TiffTag.fromfile> raised TiffFileError(... invalid value
#     offset 0)" while still recovering and reading the file.
# Silence tifffile's logger below CRITICAL so these don't reach the
# console; genuine read failures still raise exceptions in load_tif.
logging.getLogger("tifffile").setLevel(logging.CRITICAL)


# Movie file extensions Picasso can open. TIFF_EXTENSIONS are routed to
# the tifffile-backed reader (load_tif); the others have dedicated
# loaders. ".ome.tif" is covered by ".tif" (os.path.splitext yields
# ".tif").
TIFF_EXTENSIONS = (".tif", ".tiff", ".btf", ".tf8", ".tf2", ".lsm")
# .czi (Zeiss) and .lif (Leica) are only advertised when their optional
# reader libraries are importable (see the guarded imports above).
CZI_EXTENSIONS = (".czi",) if czifile is not None else ()
LIF_EXTENSIONS = (".lif",) if liffile is not None else ()
# PicoQuant .ptu (TCSPC photon data of confocal image scans) is advertised
# only when ptufile is importable, like .czi and .lif.
PTU_EXTENSIONS = (".ptu",) if ptufile is not None else ()
MOVIE_EXTENSIONS = (
    (".raw", ".ims", ".nd2", ".stk")
    + TIFF_EXTENSIONS
    + CZI_EXTENSIONS
    + LIF_EXTENSIONS
    + PTU_EXTENSIONS
)
# Localizations per block when reading an .hdf5 file, see
# ``_read_locs_dataset``. Blocks make long reads reportable and
# abortable; smaller blocks report more often but read more slowly.
LOCS_BLOCK_SIZE = 1_000_000

#: Version of the file format Picasso writes, as ``"MAJOR.MINOR"``. The
#: minor version grows with additions that older readers can ignore
#: (e.g., a new optional column, group or attribute), the major version
#: when the meaning of existing content changes, so ``load_locs``
#: refuses files of a newer major version. Format 1.0 stores every
#: length in nm. Files without a version were written before Picasso
#: 1.0, with lengths in camera pixels; Picasso converts them when they
#: are loaded (see ``picasso.legacy``). See ``docs/files.rst``.
FORMAT_VERSION = "1.0"
#: The format version of localization files; the same as
#: ``FORMAT_VERSION``, kept under its earlier name.
LOCS_FORMAT_VERSION = FORMAT_VERSION
#: Name of the format marker: the root attribute of an .hdf5 file, the
#: key of a .yaml file and the header line of a drift .txt file that
#: hold the format version; ``PICASSO_VERSION_ATTR`` holds the version
#: of Picasso that wrote the file.
FORMAT_VERSION_ATTR = "picasso_format"
PICASSO_VERSION_ATTR = "picasso_version"
#: Columns and metadata keys every localization file needs, see
#: ``validate_locs``. ``Pixelsize`` (nm) is needed because the field of
#: view is given by ``Width`` and ``Height`` in camera pixels.
MINIMUM_COLUMNS = ("frame", "x", "y", "lpx", "lpy")
MINIMUM_METADATA_KEYS = ("Width", "Height", "Frames", "Pixelsize")

_log = logging.getLogger(__name__)


class NoMetadataFileError(FileNotFoundError):
    """Raised when a movie or localizations file has no metadata sidecar."""


class FileFormatError(ValueError):
    """Raised when a file does not follow the Picasso format: a
    localization file that lacks required columns or metadata keys or
    holds invalid values, or any file Picasso writes (localizations,
    picks, drift, calibrations, ...) in a newer, incompatible format
    version (see ``check_format_version``)."""


class MissingPixelsizeError(FileFormatError):
    """Raised when a file written before Picasso 1.0 (lengths in camera
    pixels) is loaded or converted without the camera pixel size that
    converts it to nm: the file does not record it and none was passed.
    GUIs catch it to ask the user for the pixel size."""


class MissingPrecisionError(FileFormatError):
    """Raised when localizations are imported from a file of other
    software that stores no localization precision (e.g., a SMAP or
    PyME file without one) and no precision was passed: Picasso needs a
    positive ``lpx`` and ``lpy``. GUIs catch it to ask the user for one
    value for all localizations."""


class PathTooLongError(OSError):
    """Raised on Windows when a file is loaded from a path that Windows
    cannot open because it is too long: a full path longer than 259
    characters (without long paths enabled) or a folder or file name
    longer than 255 characters. Without this check, such a file is
    reported as missing or unreadable."""


# Windows' MAX_PATH counts the terminating null character
_WINDOWS_MAX_PATH = 259
_MAX_NAME_LENGTH = 255
_LONG_PATHS_URL = (
    "https://learn.microsoft.com/en-us/windows/win32/fileio/"
    "maximum-file-path-limitation"
)


@functools.cache
def _windows_long_paths_enabled() -> bool:
    """Whether Windows allows paths longer than ``_WINDOWS_MAX_PATH``
    (the registry value ``LongPathsEnabled``, which Windows reads once
    per process, hence the cache)."""
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\FileSystem",
        ) as key:
            value, _ = winreg.QueryValueEx(key, "LongPathsEnabled")
    except OSError:
        return False
    return value == 1


def _check_path_length(path: str) -> None:
    """Raise a readable error if ``path`` is too long to be opened on
    Windows; does nothing on other systems.

    On Windows, the full path may have at most 259 characters, unless
    long paths are enabled in Windows (or the path starts with
    ``\\\\?\\``), and a folder or file name at most 255 characters.
    Files whose path breaks either limit cannot be opened, which Windows
    and the file readers report as a missing file or a cryptic error.

    Parameters
    ----------
    path : str
        The path to check.

    Raises
    ------
    PathTooLongError
        If ``path`` is too long to be opened.
    """
    if os.name != "nt":
        return
    path = os.fspath(path)
    absolute = os.path.abspath(path)
    for name in re.split(r"[\\/]", absolute):
        # Windows counts UTF-16 code units
        length = len(name.encode("utf-16-le")) // 2
        if length > _MAX_NAME_LENGTH:
            raise PathTooLongError(
                f"The name '{name}' is too long: it has {length} "
                f"characters, more than the {_MAX_NAME_LENGTH} Windows "
                f"allows, so {path} cannot be opened. Rename it to a "
                "shorter name."
            )
    if (
        len(absolute) > _WINDOWS_MAX_PATH
        and not absolute.startswith("\\\\?\\")
        and not _windows_long_paths_enabled()
    ):
        raise PathTooLongError(
            f"The path is too long: it has {len(absolute)} characters, "
            f"more than the {_WINDOWS_MAX_PATH} Windows allows, so "
            f"{absolute} cannot be opened. Move the file to a folder "
            "closer to the drive (e.g., C:\\data) or shorten the folder "
            "and file names. Alternatively, enable long paths in Windows "
            f"(administrator rights needed): {_LONG_PATHS_URL}"
        )


def _legacy_pixelsize(pixelsize, info, path: str) -> float:
    """The camera pixel size that converts a file written before Picasso
    1.0 to nm: ``pixelsize`` if given, else ``Pixelsize`` of ``info``.

    Raises
    ------
    MissingPixelsizeError
        If neither is available.
    """
    if pixelsize is None:
        pixelsize = lib.get_from_metadata(info, "Pixelsize")
    if pixelsize is None:
        raise MissingPixelsizeError(
            f"{path} was written before Picasso 1.0, with lengths in camera "
            "pixels, and its metadata does not record the camera pixel size "
            "(Pixelsize). Pass pixelsize (nm) to convert it to nm, or "
            "convert the file once with picasso convert-units. See "
            f"{docs_url('files.html#files-legacy')}"
        )
    return float(pixelsize)


def _user_settings_filename() -> str:
    """Return the path to the user settings file."""
    home = os.path.expanduser("~")
    return os.path.join(home, ".picasso", "settings.yaml")


def plugins_directory() -> str:
    """Return the user plugins directory (``~/.picasso/plugins``).

    The directory is created if it does not yet exist. It sits next to
    ``~/.picasso/settings.yaml`` so that every install type (one-click
    installer, PyPI, source) shares one stable, user-writable location
    that survives uninstalling Picasso.

    Returns
    -------
    directory : str
        ``~/.picasso/plugins``.
    """
    home = os.path.expanduser("~")
    directory = os.path.join(home, ".picasso", "plugins")
    os.makedirs(directory, exist_ok=True)
    return directory


def user_icons_directory() -> str:
    """Return the folder of the user's own icons
    (``~/.picasso/icons``), e.g., for the toolbar buttons.

    The directory is created if it does not yet exist, next to
    ``~/.picasso/settings.yaml`` like ``plugins_directory``.

    Returns
    -------
    directory : str
        ``~/.picasso/icons``.
    """
    home = os.path.expanduser("~")
    directory = os.path.join(home, ".picasso", "icons")
    os.makedirs(directory, exist_ok=True)
    return directory


def notification_sounds_directory() -> str:
    """Return the user notification sounds directory
    (``~/.picasso/notification_sounds``).

    The directory is created (empty) if it does not yet exist. It sits
    next to ``~/.picasso/settings.yaml`` and ``~/.picasso/plugins`` so
    that every install type (one-click installer, PyPI, source) shares
    one stable, user-writable location that survives uninstalling
    Picasso. Users add their own ``.mp3`` or ``.wav`` files here.

    Returns
    -------
    directory : str
        ``~/.picasso/notification_sounds``.
    """
    home = os.path.expanduser("~")
    directory = os.path.join(home, ".picasso", "notification_sounds")
    os.makedirs(directory, exist_ok=True)
    return directory


class SpillError(OSError):
    """Raised when a table cannot be moved to disk or read back, see
    ``SpilledFrame``."""


def _spill_root() -> str:
    return os.path.join(os.path.expanduser("~"), ".picasso", "spill")


def spill_directory() -> str:
    """Return the folder of the tables moved to disk while a GUI is idle
    (``~/.picasso/spill``), see ``SpilledFrame``.

    The directory is created if it does not yet exist. It sits next to
    ``~/.picasso/settings.yaml`` rather than in the system's temporary
    folder, which the operating system may clean up (e.g., Windows
    Storage Sense) while the data is still needed.

    Returns
    -------
    directory : str
        ``~/.picasso/spill``.
    """
    directory = _spill_root()
    os.makedirs(directory, exist_ok=True)
    return directory


def remove_stale_spills(directory: str | None = None) -> None:
    """Remove the folders of ``SpilledFrame`` left behind by processes
    that no longer run, e.g., after a crash.

    Parameters
    ----------
    directory : str, optional
        Folder to clean up. Default is ``~/.picasso/spill``.
    """
    import psutil

    directory = _spill_root() if directory is None else directory
    if not os.path.isdir(directory):
        return
    for name in os.listdir(directory):
        pid = name.split("-", 1)[0]
        if pid.isdigit() and not psutil.pid_exists(int(pid)):
            shutil.rmtree(os.path.join(directory, name), ignore_errors=True)


class SpilledFrame:
    """A ``pd.DataFrame`` moved to disk to free its memory, to be read
    back with ``load``.

    Each column is written to its own ``.npy`` file in a new, private
    folder of ``spill_directory()``, straight from the column's memory,
    i.e., without a second copy of the table at a time when memory is
    short. What was written is checked before the constructor returns,
    so the caller can then drop the table. The column names, ``attrs``
    and the index's name stay in memory. The folder is removed by
    ``discard``, or once nothing references this object any more, or
    when the interpreter exits; its name starts with the process ID,
    so that a crashed process' folders are removed later
    (``remove_stale_spills``).

    Only numeric and boolean columns (and indices) can be moved.

    Parameters
    ----------
    frame : pd.DataFrame
        The table to move to disk.
    directory : str, optional
        Folder to create the table's folder in. Default is
        ``spill_directory()``.

    Attributes
    ----------
    path : str
        The table's folder.
    n_rows : int
        Number of rows of the table.
    nbytes : int
        Size of the table's columns in bytes.

    Raises
    ------
    SpillError
        If the table cannot be moved: a column that is not numeric
        (e.g., text), too little free disk space (``nbytes`` plus
        ``SPILL_DISK_RESERVE``) or a failed write. Nothing is left on
        disk then.
    """

    #: Free disk space (bytes) left over after a table was moved to
    #: disk, so that moving it never fills the disk.
    SPILL_DISK_RESERVE = 2**30

    def __init__(
        self, frame: pd.DataFrame, directory: str | None = None
    ) -> None:
        index = frame.index
        self._default_index = (
            isinstance(index, pd.RangeIndex)
            and index.start == 0
            and index.step == 1
        )
        dtypes = list(frame.dtypes)
        if not self._default_index:
            dtypes.append(index.dtype)
        for dtype in dtypes:
            if not isinstance(dtype, np.dtype) or dtype.kind not in "biufcmM":
                raise SpillError(f"{dtype} data cannot be moved to disk")
        self.columns = frame.columns
        self.attrs = dict(frame.attrs)
        self._index_name = index.name
        self.n_rows = len(frame)
        arrays = [frame.iloc[:, i].to_numpy() for i in range(frame.shape[1])]
        if not self._default_index:
            arrays.append(index.to_numpy())
        self.nbytes = sum(array.nbytes for array in arrays)
        if directory is None:
            directory = spill_directory()
        free = shutil.disk_usage(directory).free
        if free < self.nbytes + self.SPILL_DISK_RESERVE:
            raise SpillError(
                f"{self.nbytes / 1e6:.0f} MB do not fit on the disk of"
                f" {directory} ({free / 1e6:.0f} MB free)"
            )
        # private to the user (mode 0700)
        self.path = tempfile.mkdtemp(prefix=f"{os.getpid()}-", dir=directory)
        self._write_arrays(arrays)
        self._remove = weakref.finalize(
            self, shutil.rmtree, self.path, ignore_errors=True
        )
        self._loaded = None  # weak reference to the table read back

    def _write_arrays(self, arrays: list[np.ndarray]) -> None:
        """Write ``arrays`` to the table's folder and check that they
        were written completely; on failure, remove the folder and raise
        a ``SpillError``."""
        try:
            for i, array in enumerate(arrays):
                np.save(self._file(i), array, allow_pickle=False)
            for i, array in enumerate(arrays):
                written = np.load(self._file(i), mmap_mode="r")
                complete = (
                    written.shape == array.shape
                    and written.dtype == array.dtype
                )
                # closes the file, also before raising, as Windows cannot
                # remove an open one
                del written
                if not complete:
                    raise SpillError(f"{self._file(i)} was not written")
        except Exception as error:
            shutil.rmtree(self.path, ignore_errors=True)
            if isinstance(error, SpillError):
                raise
            raise SpillError(f"writing to {self.path} failed: {error}") from (
                error
            )

    def _file(self, i: int) -> str:
        return os.path.join(self.path, f"{i}.npy")

    def load(self) -> pd.DataFrame:
        """Read the table back. The folder stays, see ``discard``.

        While the table read back is in use, loading again returns that
        same table (see ``loaded``), so that holders of a shared table
        that read it back one after the other share it again.

        Returns
        -------
        frame : pd.DataFrame
            The table as it was moved to disk.

        Raises
        ------
        SpillError
            If the table cannot be read back, e.g., because its folder
            was deleted.
        """
        frame = self.loaded()
        if frame is not None:
            return frame
        n_arrays = len(self.columns) + (not self._default_index)
        try:
            arrays = [
                np.load(self._file(i), allow_pickle=False)
                for i in range(n_arrays)
            ]
        except Exception as error:
            raise SpillError(
                f"reading the table moved to {self.path} failed: {error}"
            ) from error
        if any(len(array) != self.n_rows for array in arrays):
            raise SpillError(f"the table moved to {self.path} is incomplete")
        if self._default_index:
            index = pd.RangeIndex(self.n_rows)
        else:
            index = pd.Index(arrays.pop(), name=self._index_name)
        # by position, as column names may repeat; no copies
        frame = pd.DataFrame(dict(enumerate(arrays)), index=index, copy=False)
        frame.columns = self.columns
        frame.attrs = self.attrs
        self._loaded = weakref.ref(frame)
        return frame

    def loaded(self) -> pd.DataFrame | None:
        """The table read back by ``load``, while it is in use, else
        None."""
        return None if self._loaded is None else self._loaded()

    def discard(self) -> None:
        """Remove the table's folder from the disk."""
        self._remove()


def load_raw(
    path: str,
    prompt_info: Callable[[None], tuple[dict, bool]] | None = None,
) -> tuple[np.memmap, list[dict]]:
    """Load a raw movie file and its metadata.

    Parameters
    ----------
    path : str
        The path to the raw movie file.
    prompt_info : Callable, optional
        A function to call for additional information if needed.

    Returns
    -------
    movie : np.memmap
        A memory-mapped numpy array representing the movie, i.e., an
        array that's only partially loaded into memory.
    info : list of dicts
        A list containing a dictionary with metadata about the movie.
    """
    _check_path_length(path)
    try:
        info = load_info(path)
    except FileNotFoundError as error:
        if prompt_info is None:
            raise error
        else:
            result = prompt_info()
            if result is None:
                return
            else:
                info, save = result
                info = [info]
                if save:
                    base, ext = os.path.splitext(path)
                    info_path = base + ".yaml"
                    save_info(info_path, info)
    dtype = np.dtype(info[0]["Data Type"])
    shape = (info[0]["Frames"], info[0]["Height"], info[0]["Width"])
    movie = np.memmap(path, dtype, "r", shape=shape)
    if info[0]["Byte Order"] != "<":
        movie = movie.byteswap()
        info[0]["Byte Order"] = "<"
    return movie, info


def load_ims(
    path: str,
    prompt_info: Callable[[list[str]], str] | None = None,
) -> tuple[AbstractPicassoMovie, list[dict]]:
    """Load a Bitplane IMS movie file and its metadata.

    Parameters
    ----------
    path : str
        The path to the IMS movie file.
    prompt_info : Callable, optional
        Called with the channel names of a multi-channel file; returns
        the channel to load. Without it (e.g. command-line batch
        processing), or if it returns None (canceled), the first channel
        is loaded.

    Returns
    -------
    movie : bitplane.MovieMapperStack or bitplane.MovieMapper
        Custom wrapper around IMS file(s).
    info : list of dicts
        A list containing a dictionary with metadata about the movie.

    Raises
    ------
    ValueError
        If ``prompt_info`` returns a channel the file does not have.
    """
    _check_path_length(path)
    file = IMSFile(path)

    channel = file.channels[0]
    if len(file.channels) > 1 and prompt_info is not None:
        choice = prompt_info(file.channels)
        # Canceling the prompt keeps the first channel, as for .czi/.lif.
        if choice is not None:
            file.set_channel(choice)
            channel = choice

    file.read_movie()

    info = {}

    info["Frames"] = file.n_frames
    info["Height"] = file.y
    info["Width"] = file.x
    info["Channel"] = channel

    if file.pixelsize is not None:
        info["Pixelsize"] = file.pixelsize

    info["GlobalExtMin0"] = file.ext_min0
    info["GlobalExtMin1"] = file.ext_min1
    info["GlobalExtMin2"] = file.ext_min2

    info["GlobalExtMax0"] = file.ext_max0
    info["GlobalExtMax1"] = file.ext_max1
    info["GlobalExtMax2"] = file.ext_max2

    info["Generated by"] = "IMS Metadata"

    info = [info]

    return file.movie, info


def load_ims_all(path: str) -> tuple[list[np.memmap], list[list[dict]]]:
    """Load all channels of a Bitplane IMS movie file and their
    metadata.

    Parameters
    ----------
    path : str
        The path to the IMS movie file.

    Returns
    -------
    movies : list of np.memmaps
        A list of memory-mapped numpy arrays representing the movie
        channels.
    infos : list of lists of dicts
        A list of lists containing dictionaries with metadata about each
        movie channel.
    """
    _check_path_length(path)
    file = IMSFile(path)

    movies = []
    infos = []

    for channel in file.channels:
        file.set_channel(channel)

        file.read_movie()

        info = {}
        info["Frames"] = file.n_frames
        info["Height"] = file.y
        info["Width"] = file.x
        info["Channel"] = channel

        if file.pixelsize is not None:
            info["Pixelsize"] = file.pixelsize

        info["ExtMin0"] = file.ext_min0
        info["ExtMin1"] = file.ext_min1
        info["ExtMin2"] = file.ext_min2

        info["ExtMax0"] = file.ext_max0
        info["ExtMax1"] = file.ext_max1
        info["ExtMax2"] = file.ext_max2

        info["Generated by"] = "IMS Metadata"

        info = [info]

        movies.append(file.movie)
        infos.append(info)

    return movies, infos


def save_config(CONFIG: dict) -> None:
    """Save the camera configuration dictionary to the user config file
    (``~/.picasso/config.yaml``). See https://picassosr.readthedocs.io/
    en/latest/localize/camera.html#localize-camera-config.

    Parameters
    ----------
    CONFIG : dict
        The camera configuration dictionary to save.
    """
    from . import config_filename, user_config_dir

    os.makedirs(user_config_dir(), exist_ok=True)
    with open(config_filename(), "w") as config_file:
        _dump_yaml(CONFIG, config_file, width=1000)


def save_raw(path: str, movie: lib.IntArray3D, info: dict) -> None:
    """Save a raw movie file and its metadata.

    Parameters
    ----------
    path : str
        The path to the raw movie file.
    movie : lib.IntArray3D
        The raw movie data to save.
    info : dict
        The metadata information to save.
    """
    movie.tofile(path)
    info_path = os.path.splitext(path)[0] + ".yaml"
    save_info(info_path, info)


def save_calibration(path: str, calibration: dict) -> None:
    """Save a calibration (astigmatism or lateral) to a .yaml path.

    The file carries the format marker (``FORMAT_VERSION_ATTR``), since
    its lengths (spot widths, lateral corrections) are in nm.

    Parameters
    ----------
    path : str
        Where to write the YAML.
    calibration : dict
        The calibration to save.
    """
    calibration = {**calibration, FORMAT_VERSION_ATTR: FORMAT_VERSION}
    with open(path, "w") as f:
        _dump_yaml(calibration, f, default_flow_style=False)


def _legacy_calibration_to_nm(
    calibration: dict, pixelsize, path: str, kind: str = "calibration"
) -> dict:
    """``calibration`` in nm: converted with ``pixelsize`` if the file
    (``path``) was written before Picasso 1.0, i.e., lacks the format
    marker, else unchanged, refusing a newer major format version (see
    ``check_format_version``; ``kind`` names the file in the error). See
    ``picasso.legacy.calibration_to_nm``."""
    if FORMAT_VERSION_ATTR in calibration:
        check_format_version(calibration[FORMAT_VERSION_ATTR], path, kind=kind)
        return calibration
    from . import legacy

    if pixelsize is None:
        raise MissingPixelsizeError(
            f"{path} was written before Picasso 1.0, with spot widths and "
            "lateral corrections in camera pixels. Pass pixelsize (nm) to "
            "convert it to nm, or convert the file once with picasso "
            f"convert-units. See {docs_url('files.html#files-legacy')}"
        )
    _log.info(
        "%s was written before Picasso 1.0; converting it to nm with a "
        "camera pixel size of %g nm.",
        path,
        pixelsize,
    )
    return legacy.calibration_to_nm(calibration, pixelsize)


def load_calibration(path: str, pixelsize: float | None = None) -> dict:
    """Load 3D astigmatic calibration data from a YAML file.

    Either kind: a Gaussian calibration (``picasso.zfit.calibrate_z``,
    with "X Coefficients") or a phasor one
    (``picasso.zfit.calibrate_z_phasor``, with "Phasor X coefficients").
    Calibrations written before Picasso 1.0 store the spot widths of
    their polynomials in camera pixels; they are converted to nm with
    ``pixelsize`` (see ``picasso.legacy``).

    Parameters
    ----------
    path : str
        The path to the calibration YAML file.
    pixelsize : float, optional
        Camera pixel size in nm of the calibration movie, used only for
        files written before Picasso 1.0. Default is None.

    Returns
    -------
    calibration : dict
        A dictionary containing the 3D astigmatic calibration data and
        ``path`` under ``"Path"``, which the metadata of the
        localizations fitted with it record (see ``zfit.zfit``).

    Raises
    ------
    ValueError
        If the file is not a 3D calibration.
    MissingPixelsizeError
        If the file was written before Picasso 1.0 and ``pixelsize`` is
        None.
    FileFormatError
        If the file is in a newer major format version, see
        ``check_format_version``.
    """
    _check_path_length(path)
    with open(path, "r") as calibration_file:
        try:
            calibration = _parse_yaml(calibration_file)
        except yaml.composer.ComposerError:
            raise ValueError(
                "Invalid calibration file: expected a single-document YAML "
                "file. This does not look like a 3D calibration file."
            )

    # "Phasor X coefficients": an astigmatic phasor calibration, see
    # zfit.calibrate_z_phasor (new in 1.0, so always with the format
    # marker)
    key = (
        "Phasor X coefficients"
        if isinstance(calibration, dict)
        and "Phasor X coefficients" in calibration
        else "X Coefficients"
    )
    if not isinstance(calibration, dict) or (
        key not in calibration or not isinstance(calibration[key], list)
    ):
        raise ValueError(
            "Invalid calibration file: 'X Coefficients' (or, for a phasor "
            "calibration, 'Phasor X coefficients') must be present and be "
            "a list."
        )

    calibration = _legacy_calibration_to_nm(
        calibration, pixelsize, path, kind="3D calibration"
    )
    calibration["Path"] = path
    return calibration


def _json_default(obj):
    """Coerce values that JSON cannot represent into JSON-serializable
    Python objects."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (datetime.datetime, datetime.date, datetime.time)):
        return obj.isoformat()
    if isinstance(obj, (set, frozenset)):
        return list(obj)
    raise TypeError(
        f"Object of type {type(obj).__name__} is not JSON serializable"
    )


def save_spline_calibration(path: str, calibration: dict) -> None:
    """Save a cubic-spline PSF calibration to an HDF5 file.

    Unlike the astigmatism calibration (a handful of polynomial coefficients
    stored as YAML via ``zfit.calibrate_z``), a spline PSF calibration holds a
    large coefficient table (64 coefficients per interval for a 3D tricubic
    spline, times the number of intervals), so it is stored in HDF5. The
    coefficient array goes into the ``coefficients`` dataset; all remaining
    (scalar / list) metadata is stored as a JSON string in the file attribute
    ``metadata``.

    Parameters
    ----------
    path : str
        Destination HDF5 path (conventionally ``*_spline_calib.hdf5``).
    calibration : dict
        Calibration dictionary. Must contain a numpy array under the key
        ``"coefficients"``; every other key must be JSON-serializable (numpy
        scalars/arrays are coerced automatically).
    """
    if "coefficients" not in calibration:
        raise ValueError(
            "Invalid spline calibration: missing 'coefficients' array."
        )
    coefficients = np.ascontiguousarray(
        calibration["coefficients"], dtype=np.float32
    )
    metadata = {
        key: value
        for key, value in calibration.items()
        if key != "coefficients"
    }
    metadata[FORMAT_VERSION_ATTR] = FORMAT_VERSION
    with h5py.File(path, "w") as f:
        f.create_dataset("coefficients", data=coefficients)
        f.attrs["metadata"] = json.dumps(metadata, default=_json_default)


def load_spline_calibration(path: str, pixelsize: float | None = None) -> dict:
    """Load a cubic-spline PSF calibration saved by
    ``save_spline_calibration``.

    The lateral corrections of a calibration written before Picasso 1.0
    are in camera pixels; they are converted to nm with ``pixelsize``,
    or else with the ``pixelsize`` the calibration records (see
    ``picasso.legacy``). The spline knots stay on the camera pixel grid,
    where the fit takes place.

    Parameters
    ----------
    path : str
        Path to the spline calibration HDF5 file.
    pixelsize : float, optional
        Camera pixel size in nm, used only for files written before
        Picasso 1.0. Default is None, i.e., the calibration's own entry.

    Returns
    -------
    calibration : dict
        The calibration dictionary, with the coefficient table restored under
        the ``"coefficients"`` key (float32 numpy array), all metadata
        keys alongside it and ``path`` under ``"Path"``, which the
        metadata of the localizations fitted with it record (see
        ``localize.fit``).

    Raises
    ------
    FileFormatError
        If the file is in a newer major format version, see
        ``check_format_version``.
    """
    _check_path_length(path)
    calibration = _read_spline_calibration(path)
    if FORMAT_VERSION_ATTR not in calibration and pixelsize is None:
        pixelsize = calibration.get("pixelsize")
    calibration = _legacy_calibration_to_nm(
        calibration, pixelsize, path, kind="spline calibration"
    )
    calibration["Path"] = path
    return calibration


def _read_spline_calibration(path: str) -> dict:
    """The spline calibration stored in ``path`` as written, i.e.,
    without converting a file written before Picasso 1.0 (see
    ``load_spline_calibration``)."""
    with h5py.File(path, "r") as f:
        if "coefficients" not in f or "metadata" not in f.attrs:
            raise ValueError(
                "Invalid spline calibration file: expected a 'coefficients' "
                "dataset and a 'metadata' attribute. This does not look like "
                "a Picasso spline PSF calibration."
            )
        calibration = json.loads(f.attrs["metadata"])
        calibration["coefficients"] = f["coefficients"][:].astype(np.float32)
    return calibration


def _is_hdf5_calibration(path: str) -> bool:
    """Whether ``path`` names an HDF5 (spline PSF) calibration rather than
    a YAML one, by extension."""
    return os.path.splitext(path)[1].lower() in (".hdf5", ".h5")


def load_any_calibration(path: str, pixelsize: float | None = None) -> dict:
    """Load a calibration of any kind: a cubic-spline PSF calibration
    (HDF5), a Gaussian or phasor astigmatism calibration or a standalone
    affine calibration (all YAML).

    Used wherever a calibration is only handled as a carrier of lateral
    corrections (see ``picasso.lib.lateral_transforms``), so no format is
    assumed. Unlike ``load_calibration`` this does not require the
    astigmatism polynomial coefficients to be present. Files written
    before Picasso 1.0 are converted to nm, see ``load_calibration``.

    Parameters
    ----------
    path : str
        Path to the calibration file.
    pixelsize : float, optional
        Camera pixel size in nm, used only for files written before
        Picasso 1.0. Default is None.

    Returns
    -------
    calibration : dict
        The calibration dictionary, with ``path`` under ``"Path"``.

    Raises
    ------
    MissingPixelsizeError
        If the file was written before Picasso 1.0 and ``pixelsize`` is
        None.
    FileFormatError
        If the file is in a newer major format version, see
        ``check_format_version``.
    """
    _check_path_length(path)
    if _is_hdf5_calibration(path):
        return load_spline_calibration(path, pixelsize)
    with open(path, "r") as calibration_file:
        try:
            calibration = _parse_yaml(calibration_file)
        except yaml.composer.ComposerError:
            raise ValueError(
                "Invalid calibration file: expected a single-document YAML "
                "file. This does not look like a Picasso calibration file."
            )
    if not isinstance(calibration, dict):
        raise ValueError(
            "Invalid calibration file: expected a YAML mapping. This does "
            "not look like a Picasso calibration file."
        )
    calibration = _legacy_calibration_to_nm(calibration, pixelsize, path)
    calibration["Path"] = path
    return calibration


def save_any_calibration(path: str, calibration: dict) -> None:
    """Save a calibration loaded by ``load_any_calibration`` back to its
    own format: HDF5 for a spline PSF calibration, YAML otherwise.

    Parameters
    ----------
    path : str
        Destination path; its extension selects the format.
    calibration : dict
        The calibration dictionary to write.
    """
    if _is_hdf5_calibration(path):
        save_spline_calibration(path, calibration)
    else:
        save_calibration(path, calibration)


# Map names of an sCMOS camera calibration. ``gain`` is optional: it needs a
# bright illumination series, while ``offset`` and ``variance`` come from the
# dark movie alone. See ``picasso.scmos``.
_CAMERA_CALIBRATION_MAPS = ("offset", "variance", "gain")


def save_camera_calibration(path: str, calibration: dict) -> None:
    """Save a per-pixel sCMOS camera calibration to an HDF5 file.

    Stored exactly like a spline PSF calibration - the large arrays as
    datasets, everything else as a JSON string in the ``metadata`` file
    attribute - because it has the same shape of problem: sensor-sized maps
    that do not belong in a YAML sidecar.

    Parameters
    ----------
    path : str
        Destination HDF5 path (conventionally ``*_scmos_calib.hdf5``).
    calibration : dict
        From ``picasso.scmos.calibrate_scmos``. Must contain the ``offset``
        (ADU) and ``variance`` (ADU squared) maps and may contain ``gain``
        (ADU per photoelectron); every other key must be JSON-serializable
        (numpy scalars/arrays are coerced automatically).
    """
    for name in ("offset", "variance"):
        if name not in calibration:
            raise ValueError(
                f"Invalid camera calibration: missing '{name}' map."
            )
    metadata = {
        key: value
        for key, value in calibration.items()
        if key not in _CAMERA_CALIBRATION_MAPS
    }
    with h5py.File(path, "w") as f:
        for name in _CAMERA_CALIBRATION_MAPS:
            if calibration.get(name) is not None:
                f.create_dataset(
                    name,
                    data=np.ascontiguousarray(
                        calibration[name], dtype=np.float32
                    ),
                )
        f.attrs["metadata"] = json.dumps(metadata, default=_json_default)


def load_camera_calibration(path: str) -> dict:
    """Load a per-pixel sCMOS camera calibration saved by
    :func:`save_camera_calibration`.

    Parameters
    ----------
    path : str
        Path to the camera calibration HDF5 file.

    Returns
    -------
    calibration : dict
        The calibration dictionary, with ``offset`` and ``variance`` (and
        ``gain``, if the file has one) restored as float32 numpy arrays
        alongside the metadata. ``Path`` is set to ``path``, so a calibration
        that has been moved still reports where it was actually loaded from.
    """
    _check_path_length(path)
    with h5py.File(path, "r") as f:
        if (
            "offset" not in f
            or "variance" not in f
            or "metadata" not in f.attrs
        ):
            raise ValueError(
                "Invalid camera calibration file: expected 'offset' and "
                "'variance' datasets and a 'metadata' attribute. This does "
                "not look like a Picasso sCMOS camera calibration."
            )
        calibration = json.loads(f.attrs["metadata"])
        for name in _CAMERA_CALIBRATION_MAPS:
            if name in f:
                calibration[name] = f[name][:].astype(np.float32)
    calibration["Path"] = path
    return calibration


def _readable_movie_dims(movie: AbstractPicassoMovie) -> dict:
    """Collect the movie dimensions that can be read straight from the
    file structure (frames, height, width), independent of the embedded
    metadata. Used to pre-fill the manual-metadata fallback dialog.

    Parameters
    ----------
    movie : AbstractPicassoMovie
        A movie object whose pixel data could be opened but whose
        metadata could not be parsed.

    Returns
    -------
    dims : dict
        Any of the keys ``Frames``, ``Height`` and ``Width`` that could
        be determined.
    """
    dims = {}
    try:
        dims["Frames"] = int(len(movie))
    except Exception as error:
        _log.debug("The number of frames is unknown: %s", error)
    height = getattr(movie, "height", None)
    width = getattr(movie, "width", None)
    if height is None or width is None:
        # ND2 movies keep their dimensions in a ``sizes`` mapping rather
        # than as plain attributes.
        sizes = getattr(movie, "sizes", None)
        if sizes is not None:
            height = sizes.get("Y", height)
            width = sizes.get("X", width)
    if height is not None:
        dims["Height"] = int(height)
    if width is not None:
        dims["Width"] = int(width)
    return dims


def _movie_metadata_fallback(
    movie: AbstractPicassoMovie,
    path: str,
    prompt_info: Callable[[dict], tuple[dict, bool]] | None,
    cause: BaseException | None = None,
) -> dict | None:
    """Build movie metadata when it could not be read from the file.

    First tries an accompanying ``.yaml`` metadata file (e.g. one saved
    during a previous fallback). If none is found and ``prompt_info`` is
    given, the user is asked to enter the required metadata manually,
    pre-filled with whatever dimensions could still be read. Without a
    prompt callback (e.g. when called programmatically rather than from
    the GUI), a ``NoMetadataFileError`` is raised instead.

    Parameters
    ----------
    movie : AbstractPicassoMovie
        The movie whose pixel data opened but whose metadata could not
        be parsed.
    path : str
        Path to the movie file.
    prompt_info : Callable or None
        Called with the readable dimensions; must return ``(info, save)``
        or None if the user cancels.
    cause : BaseException or None, optional
        The original error raised while reading the metadata, chained
        onto ``NoMetadataFileError`` for context.

    Returns
    -------
    info : dict or None
        The metadata dictionary, or None if the user canceled the
        prompt dialog.

    Raises
    ------
    NoMetadataFileError
        If the metadata could not be read, there is no sidecar ``.yaml``
        file, and no ``prompt_info`` callback was provided to obtain it
        interactively.
    """
    # A sidecar YAML file (possibly saved during an earlier fallback)
    # takes precedence over prompting the user again.
    try:
        return load_info(path)[0]
    except (FileNotFoundError, NoMetadataFileError):
        pass
    if prompt_info is None:
        # No way to obtain the metadata interactively (e.g. programmatic
        # use). Raise rather than silently returning None so the caller
        # gets an informative error instead of an unpack failure.
        raise NoMetadataFileError(
            f"Could not read metadata for movie:\n{path}\n"
            "No accompanying .yaml metadata file was found."
        ) from cause
    result = prompt_info(_readable_movie_dims(movie))
    if result is None:
        return None
    info, save = result
    if save:
        base, _ = os.path.splitext(path)
        save_info(base + ".yaml", [info])
    return info


def _movie_info_or_prompt(
    movie: AbstractPicassoMovie,
    path: str,
    prompt_info: Callable[[dict], tuple[dict, bool]] | None,
) -> dict | None:
    """Return the movie's metadata, falling back to manual entry if it
    cannot be read.

    Returns None only when the metadata could not be read and the user
    canceled the fallback dialog, in which case the caller should abort
    loading. When no ``prompt_info`` callback is available (e.g.
    programmatic use), a ``NoMetadataFileError`` is raised instead of
    returning None.
    """
    try:
        info = movie.info()
    except Exception as error:
        info = None
        cause = error
    else:
        cause = None
    if not info:
        return _movie_metadata_fallback(movie, path, prompt_info, cause)
    return info


def load_tif(
    path: str,
    prompt_info: Callable[[dict], tuple[dict, bool]] | None = None,
    progress: lib.Progress | Literal["console"] | None = None,
) -> tuple[TiffMultiMap, list[dict]] | None:
    """Load a TIFF movie file and its metadata.

    Parameters
    ----------
    path : str
        The path to the TIFF movie file.
    prompt_info : Callable, optional
        Called with the readable movie dimensions if the embedded
        metadata cannot be parsed, so the user can enter it manually.
        Must return ``(info, save)`` or None if canceled.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports two phases per TIFF file:
        "Indexing <file>" (a busy indicator while the pages are
        counted, ending at the number of pages) and "Reading <file>"
        over the pages. A file of a multi-file movie gets its position,
        e.g., "Reading <file> (2/3)". MicroManager "separate image
        files" report nothing. Default is None.

    Returns
    -------
    movie : TiffMultiMap
        A movie object providing array-like access to TIFF frames.
        Frames are loaded into memory on access.
    info : list[dict]
        A list containing a dictionary with metadata about the movie.

    Returns None if the metadata could not be read and the user
    canceled the manual-metadata fallback dialog.
    """
    _check_path_length(path)
    # MicroManager can save an acquisition as one single-page TIFF per
    # frame ("separate image files"). If ``path`` is one such frame,
    # assemble the whole folder into a single movie instead of opening a
    # one-frame file.
    separate_paths = _mm_separate_files(path)
    with lib.tracked_progress(progress, "Opening movie", "page") as progress:
        if separate_paths is not None:
            movie = MMSeparateTiffMovie(separate_paths)
        else:
            movie = TiffMultiMap(path, memmap_frames=False, progress=progress)
    info = _movie_info_or_prompt(movie, path, prompt_info)
    if info is None:
        return None
    return movie, [info]


def load_nd2(
    path: str,
    prompt_info: Callable[[dict], tuple[dict, bool]] | None = None,
) -> tuple[ND2Movie, list[dict]] | None:
    """Load a Nikon ND2 movie file and its metadata.

    Parameters
    ----------
    path : str
        The path to the ND2 movie file.
    prompt_info : Callable, optional
        Called with the readable movie dimensions if the embedded
        metadata cannot be parsed, so the user can enter it manually.
        Must return ``(info, save)`` or None if canceled.

    Returns
    -------
    movie : ND2Movie
        The loaded ND2 movie.
    info : list of dicts
        A list containing a dictionary with metadata about the movie.

    Returns None if the metadata could not be read and the user
    canceled the manual-metadata fallback dialog.
    """
    _check_path_length(path)
    movie = ND2Movie(path)
    info = _movie_info_or_prompt(movie, path, prompt_info)
    if info is None:
        return None
    return movie, [info]


def load_nd2_all(
    path: str,
    prompt_info: Callable[[dict], tuple[dict, bool]] | None = None,
) -> tuple[list[ND2Movie], list[list[dict]]] | None:
    """Load all channels of a Nikon ND2 movie file and their metadata.

    Each channel is returned as an independent ``ND2Movie`` so all
    channels can be read at the same time. Single-channel files yield a
    one-element list (identical to ``load_nd2``).

    Parameters
    ----------
    path : str
        The path to the ND2 movie file.
    prompt_info : Callable, optional
        Called with the readable movie dimensions if the embedded metadata
        cannot be parsed, so the user can enter it manually. Must return
        ``(info, save)`` or None if canceled.

    Returns
    -------
    movies : list of ND2Movie
        One movie object per channel.
    infos : list of lists of dicts
        Per-channel metadata, each carrying a ``"Channel"`` key.

    Returns None if the metadata could not be read and the user canceled
    the manual-metadata fallback dialog.
    """
    _check_path_length(path)
    probe = ND2Movie(path)
    n_channels = probe.n_channels
    probe.close()
    movies = []
    infos = []
    for i in range(n_channels):
        movie = ND2Movie(path, channel=i)
        info = _movie_info_or_prompt(movie, path, prompt_info)
        if info is None:
            return None
        movies.append(movie)
        infos.append([info])
    return movies, infos


def load_stk(
    path: str,
    prompt_info: Callable[[dict], tuple[dict, bool]] | None = None,
) -> tuple[STKMultiMovie, list[dict]] | None:
    """Load a MetaMorph STK movie file and its metadata.

    If the filename contains a numeric suffix (e.g. ``name_003.stk``),
    all files in the same directory with the same base name and an equal
    or higher suffix are loaded as a single contiguous movie.

    Parameters
    ----------
    path : str
        The path to the STK movie file.
    prompt_info : Callable, optional
        Called with the readable movie dimensions if the embedded
        metadata cannot be parsed, so the user can enter it manually.
        Must return ``(info, save)`` or None if canceled.

    Returns
    -------
    movie : STKMultiMovie
        A movie object providing array-like access to STK frames.
        Frames are loaded into memory on access.
    info : list[dict]
        A list containing a dictionary with metadata about the movie.

    Returns None if the metadata could not be read and the user
    canceled the manual-metadata fallback dialog.
    """
    _check_path_length(path)
    movie = STKMultiMovie(path)
    info = _movie_info_or_prompt(movie, path, prompt_info)
    if info is None:
        return None
    return movie, [info]


def load_czi(
    path: str,
    prompt_info: Callable[[list[str]], str] | None = None,
) -> tuple[CZIMovie, list[dict]]:
    """Load a Zeiss CZI movie file and its metadata.

    Multi-channel/Z files are reduced to a single-channel ``(T, Y, X)``
    movie; when more than one channel is present, ``prompt_info`` is
    called to choose one (defaulting to the first channel otherwise).

    Parameters
    ----------
    path : str
        The path to the CZI movie file.
    prompt_info : Callable, optional
        Called with the list of channel names to select one.

    Returns
    -------
    movie : CZIMovie
        A movie object providing array-like access to CZI frames.
    info : list[dict]
        A list containing a dictionary with metadata about the movie.
    """
    _check_path_length(path)
    if czifile is None:
        raise ImportError(
            "Reading .czi files requires the optional 'czifile' package "
            "(needs Python >= 3.12). Install it with: "
            "pip install picassosr[czi]"
        )
    movie = CZIMovie(path, prompt_info=prompt_info)
    return movie, [movie.info()]


def load_czi_all(path: str) -> tuple[list[CZIMovie], list[list[dict]]]:
    """Load all channels of a Zeiss CZI movie file and their metadata.

    Each channel is returned as an independent ``CZIMovie`` so all
    channels can be read at the same time (e.g. for across-channel
    fitting). The file is reopened once per channel; CZI readers are lazy,
    so this is cheap for the handful of channels typical in SMLM.

    Parameters
    ----------
    path : str
        The path to the CZI movie file.

    Returns
    -------
    movies : list of CZIMovie
        One movie object per channel.
    infos : list of lists of dicts
        Per-channel metadata, each carrying a ``"Channel"`` key.
    """
    _check_path_length(path)
    if czifile is None:
        raise ImportError(
            "Reading .czi files requires the optional 'czifile' package "
            "(needs Python >= 3.12). Install it with: "
            "pip install picassosr[czi]"
        )
    probe = CZIMovie(path)
    channels = list(probe.channels)
    probe.close()
    movies = []
    infos = []
    for i in range(len(channels)):
        movie = CZIMovie(path, channel=i)
        movies.append(movie)
        infos.append([movie.info()])
    return movies, infos


def load_lif(
    path: str,
    prompt_info: Callable[[list[str]], str] | None = None,
) -> tuple[LIFMovie, list[dict]]:
    """Load a Leica LIF movie file and its metadata.

    A LIF file may contain several image series; the one with the most
    time frames is used. Multi-channel files are reduced to a
    single-channel ``(T, Y, X)`` movie via ``prompt_info`` (defaulting to
    the first channel otherwise).

    Parameters
    ----------
    path : str
        The path to the LIF movie file.
    prompt_info : Callable, optional
        Called with the list of channel names to select one.

    Returns
    -------
    movie : LIFMovie
        A movie object providing array-like access to LIF frames.
    info : list[dict]
        A list containing a dictionary with metadata about the movie.
    """
    _check_path_length(path)
    if liffile is None:
        raise ImportError(
            "Reading .lif files requires the optional 'liffile' package "
            "(needs Python >= 3.12). Install it with: "
            "pip install picassosr[lif]"
        )
    movie = LIFMovie(path, prompt_info=prompt_info)
    return movie, [movie.info()]


def load_lif_all(path: str) -> tuple[list[LIFMovie], list[list[dict]]]:
    """Load all channels of a Leica LIF movie file and their metadata.

    Each channel is returned as an independent ``LIFMovie`` (the image
    series with the most time frames is used, as in ``load_lif``) so all
    channels can be read at the same time. The file is reopened once per
    channel; LIF readers are lazy, so this is cheap.

    Parameters
    ----------
    path : str
        The path to the LIF movie file.

    Returns
    -------
    movies : list of LIFMovie
        One movie object per channel.
    infos : list of lists of dicts
        Per-channel metadata, each carrying a ``"Channel"`` key.
    """
    _check_path_length(path)
    if liffile is None:
        raise ImportError(
            "Reading .lif files requires the optional 'liffile' package "
            "(needs Python >= 3.12). Install it with: "
            "pip install picassosr[lif]"
        )
    probe = LIFMovie(path)
    channels = list(probe.channels)
    probe.close()
    movies = []
    infos = []
    for i in range(len(channels)):
        movie = LIFMovie(path, channel=i)
        movies.append(movie)
        infos.append([movie.info()])
    return movies, infos


# Movie formats whose pixel values count detected photons. Only these
# frames can be summed (``frame_sum_window`` of ``load_movie``): a camera
# frame carries an offset (the baseline) in every frame, so a sum of raw
# camera counts is not a count of photons.
_PHOTON_COUNTING_EXTENSIONS = (".ptu",)


def _frame_sum_parameters(window: int, stride: int | None) -> tuple[int, int]:
    """Validate ``frame_sum_window`` / ``frame_sum_stride`` and return
    ``(window, stride)``; a stride of None is the window (consecutive sums
    that do not overlap)."""
    for name, value in (
        ("frame_sum_window", window),
        ("frame_sum_stride", stride),
    ):
        if value is None and name == "frame_sum_stride":
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(
                f"{name} must be a positive integer, got {value!r}."
            )
    window = int(window)
    stride = window if stride is None else int(stride)
    if stride > window:
        raise ValueError(
            f"frame_sum_stride ({stride}) must not exceed frame_sum_window "
            f"({window}): the scan frames between two sums would be "
            "skipped."
        )
    return window, stride


def _microtime_gate_parameters(
    gates: Sequence[tuple[float, float]] | None,
) -> list[tuple[float, float]]:
    """Validate ``microtime_gates`` and return them as a list of
    ``(start, end)`` floats in ns; None is an empty list (no gates)."""
    if gates is None:
        return []
    try:
        gates = [tuple(gate) for gate in gates]
    except TypeError:
        raise ValueError(
            "microtime_gates must be a sequence of (start, end) pairs in "
            f"ns, got {gates!r}."
        ) from None
    checked = []
    for gate in gates:
        if len(gate) != 2 or not all(
            isinstance(_, (int, float, np.integer, np.floating))
            and not isinstance(_, bool)
            and np.isfinite(_)
            for _ in gate
        ):
            raise ValueError(
                "Each microtime gate must be a (start, end) pair of numbers "
                f"in ns, got {gate!r}."
            )
        start, end = float(gate[0]), float(gate[1])
        if not 0 <= start < end:
            raise ValueError(
                f"A microtime gate must satisfy 0 <= start < end, got "
                f"({start:g}, {end:g}) ns."
            )
        checked.append((start, end))
    return checked


def _check_photon_options(
    path: str,
    window: int,
    stride: int | None,
    gates: Sequence[tuple[float, float]] | None,
) -> None:
    """Validate frame summing and microtime gates, and refuse both for
    movies whose pixels are not photon counts (see
    ``_PHOTON_COUNTING_EXTENSIONS``)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in _PHOTON_COUNTING_EXTENSIONS:
        _frame_sum_parameters(window, stride)
        _microtime_gate_parameters(gates)
        return
    if window != 1 or stride not in (None, 1):
        raise ValueError(
            "Frame summing (frame_sum_window, frame_sum_stride) is only "
            "available for photon-counting movies (.ptu), not for "
            f"{ext or 'this'} files: camera frames carry an offset "
            "(the baseline) in every frame, so a sum of their raw counts "
            "is not a count of photons."
        )
    if gates:
        raise ValueError(
            "Microtime gates (microtime_gates) are only available for "
            "photon-counting movies recorded with time-correlated single "
            f"photon counting (.ptu), not for {ext or 'this'} files."
        )


def _sanitize_filename(name: str) -> str:
    """Turn a channel name into a filename-safe suffix, e.g., of the
    files of one channel of a multichannel movie."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_") or "channel"


def _require_ptufile() -> None:
    """Raise a helpful ImportError when ptufile is not installed."""
    if ptufile is None:
        raise ImportError(
            "Reading .ptu files requires the optional 'ptufile' package "
            "(needs Python >= 3.12). Install it with: "
            "pip install picassosr[ptu]"
        )


def load_ptu(
    path: str,
    prompt_info: Callable[[list[str]], str] | None = None,
    *,
    frame_sum_window: int = 1,
    frame_sum_stride: int | None = None,
    microtime_gates: Sequence[tuple[float, float]] | None = None,
) -> tuple[PTUMovie, list[dict]]:
    """Load a PicoQuant PTU confocal image scan and its metadata.

    Each pixel counts the photons detected in it, integrated over the
    microtime or over a microtime gate (see ``PTUMovie``). A file with
    several channels (detectors, or detectors x microtime gates) is
    reduced to one of them via ``prompt_info`` (defaulting to the first
    channel otherwise).

    Parameters
    ----------
    path : str
        The path to the PTU file.
    prompt_info : Callable, optional
        Called with the list of detector names to select one.
    frame_sum_window : int, optional
        Number of consecutive scan frames summed into one frame. Default
        1 (every scan frame is a frame).
    frame_sum_stride : int, optional
        Number of scan frames between the starts of two consecutive
        sums, at most ``frame_sum_window``. None (default) uses
        ``frame_sum_window``, i.e., sums that do not overlap; 1 gives a
        sliding window.
    microtime_gates : sequence of (float, float), optional
        Microtime gates as ``(start, end)`` in ns after the sync pulse,
        e.g., one per laser of pulsed interleaved excitation (PIE). Each
        detector then gives one channel per gate, holding only the
        photons within it. None (default) uses all photons.

    Returns
    -------
    movie : PTUMovie
        A movie object providing array-like access to the frames.
    info : list[dict]
        A list containing a dictionary with metadata about the movie.
    """
    _check_path_length(path)
    _require_ptufile()
    movie = PTUMovie(
        path,
        prompt_info=prompt_info,
        frame_sum_window=frame_sum_window,
        frame_sum_stride=frame_sum_stride,
        microtime_gates=microtime_gates,
    )
    return movie, [movie.info()]


def load_ptu_all(
    path: str,
    *,
    frame_sum_window: int = 1,
    frame_sum_stride: int | None = None,
    microtime_gates: Sequence[tuple[float, float]] | None = None,
) -> tuple[list[PTUMovie], list[list[dict]]]:
    """Load every channel of a PicoQuant PTU image scan as its own movie:
    one per detector that recorded photons, or, with microtime gates, one
    per detector and gate.

    Parameters
    ----------
    path : str
        The path to the PTU file.
    frame_sum_window, frame_sum_stride : int, optional
        Frame summing, see ``load_ptu``.
    microtime_gates : sequence of (float, float), optional
        Microtime gates in ns, see ``load_ptu``.

    Returns
    -------
    movies : list of PTUMovie
        One movie object per channel, detector by detector and, within a
        detector, gate by gate.
    infos : list of lists of dicts
        Per-channel metadata, each carrying a ``"Channel"`` key.
    """
    _check_path_length(path)
    _require_ptufile()
    channels = PTUMovie.channel_names(path, microtime_gates)
    movies = []
    infos = []
    for i in range(len(channels)):
        movie = PTUMovie(
            path,
            channel=i,
            frame_sum_window=frame_sum_window,
            frame_sum_stride=frame_sum_stride,
            microtime_gates=microtime_gates,
        )
        movies.append(movie)
        infos.append([movie.info()])
    return movies, infos


def load_movie(
    path: str,
    prompt_info=None,
    progress: lib.Progress | Literal["console"] | None = None,
    *,
    frame_sum_window: int = 1,
    frame_sum_stride: int | None = None,
    microtime_gates: Sequence[tuple[float, float]] | None = None,
) -> tuple[AbstractPicassoMovie, list[dict]]:
    """Load a movie file based on its extension and returns the movie
    object and its metadata.

    Accepted formats are specified by ``MOVIE_EXTENSIONS``.

    Parameters
    ----------
    path : str
        The path to the movie file.
    prompt_info : Callable, optional
        Format-specific callback used to obtain missing metadata
        interactively (e.g. to select a channel for multi-channel files
        or to enter movie metadata manually when it cannot be read).
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. TIFF movies report the phases of
        ``load_tif``, "Indexing <file>" and "Reading <file>" over the
        pages of each file; the other formats open effectively
        instantly and report nothing. Default is None.
    frame_sum_window : int, optional
        Photon-counting movies (.ptu) only: number of consecutive scan
        frames summed into one frame of the returned movie, for scans
        too dim to localize frame by frame. Default 1 (no summing).
    frame_sum_stride : int, optional
        Photon-counting movies (.ptu) only: number of scan frames
        between the starts of two consecutive sums, at most
        ``frame_sum_window``. None (default) uses ``frame_sum_window``,
        so that the sums do not overlap and every photon is used once;
        1 gives a sliding window.
    microtime_gates : sequence of (float, float), optional
        Photon-counting movies (.ptu) only: microtime gates as
        ``(start, end)`` in ns after the sync pulse, e.g., one per laser
        of pulsed interleaved excitation (PIE). Each detector then gives
        one channel per gate, holding only the photons within it
        (``prompt_info`` selects the channel). None (default) uses all
        photons.

    Returns
    -------
    movie : AbstractPicassoMovie
        The loaded movie object.
    info : list[dict]
        A list containing a dictionary with metadata about the movie.

    Raises
    ------
    ValueError
        If the file extension is not a supported movie format, or if
        frames are to be summed or gated for a movie whose pixel values
        are not photon counts.
    """
    _check_path_length(path)
    base, ext = os.path.splitext(path)
    ext = ext.lower()
    # validated here, so that a bad argument fails for every format
    lib.normalize_progress(progress)
    _check_photon_options(
        path, frame_sum_window, frame_sum_stride, microtime_gates
    )
    if ext == ".raw":
        return load_raw(path, prompt_info=prompt_info)
    elif ext in TIFF_EXTENSIONS:
        return load_tif(path, prompt_info=prompt_info, progress=progress)
    elif ext == ".ims":
        return load_ims(path, prompt_info=prompt_info)
    elif ext == ".nd2":
        return load_nd2(path, prompt_info=prompt_info)
    elif ext == ".stk":
        return load_stk(path, prompt_info=prompt_info)
    elif ext == ".czi":
        return load_czi(path, prompt_info=prompt_info)
    elif ext == ".lif":
        return load_lif(path, prompt_info=prompt_info)
    elif ext == ".ptu":
        return load_ptu(
            path,
            prompt_info=prompt_info,
            frame_sum_window=frame_sum_window,
            frame_sum_stride=frame_sum_stride,
            microtime_gates=microtime_gates,
        )
    else:
        raise ValueError(
            f"Unsupported movie format: {ext}. Supported formats are"
            f" {MOVIE_EXTENSIONS}."
        )


def load_movie_all(
    path: str,
    prompt_info=None,
    progress: lib.Progress | Literal["console"] | None = None,
    *,
    frame_sum_window: int = 1,
    frame_sum_stride: int | None = None,
    microtime_gates: Sequence[tuple[float, float]] | None = None,
) -> tuple[list[AbstractPicassoMovie], list[list[dict]]] | None:
    """Load every channel of a movie file as independent movies.

    Mirrors ``load_movie`` but returns parallel lists - one entry per
    channel. Multi-channel formats (.ims, .czi, .lif, .nd2, and .ptu with
    one channel per detector, or per detector and microtime gate) expose
    all of their channels;
    single-channel formats return one-element lists. Each ``info[0]``
    carries a ``"Channel"`` key identifying the channel.

    Parameters
    ----------
    path : str
        The path to the movie file.
    prompt_info : Callable, optional
        Manual-metadata fallback callback, forwarded to the formats that
        may need it (.nd2 and the single-channel formats). Channel
        selection is never prompted here - all channels are loaded.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Forwarded to ``load_movie`` for the
        single-channel formats, i.e., TIFF movies report "Indexing
        <file>" and "Reading <file>" over the pages of each file; the
        multi-channel formats report nothing. Default is None.
    frame_sum_window, frame_sum_stride : int, optional
        Photon-counting movies (.ptu) only: frame summing, see
        ``load_movie``.
    microtime_gates : sequence of (float, float), optional
        Photon-counting movies (.ptu) only: microtime gates in ns, see
        ``load_movie``.

    Returns
    -------
    movies : list of AbstractPicassoMovie
        One movie object per channel.
    infos : list of lists of dicts
        Per-channel metadata.

    Returns None if metadata could not be read and the user canceled the
    manual-metadata fallback dialog.
    """
    _check_path_length(path)
    ext = os.path.splitext(path)[1].lower()
    lib.normalize_progress(progress)  # fails early on a bad argument
    _check_photon_options(
        path, frame_sum_window, frame_sum_stride, microtime_gates
    )
    if ext == ".ims":
        return load_ims_all(path)
    elif ext == ".czi":
        return load_czi_all(path)
    elif ext == ".lif":
        return load_lif_all(path)
    elif ext == ".nd2":
        return load_nd2_all(path, prompt_info=prompt_info)
    elif ext == ".ptu":
        return load_ptu_all(
            path,
            frame_sum_window=frame_sum_window,
            frame_sum_stride=frame_sum_stride,
            microtime_gates=microtime_gates,
        )
    else:
        # Single-channel formats: wrap load_movie into one-element lists.
        result = load_movie(path, prompt_info=prompt_info, progress=progress)
        if result is None:
            return None
        movie, info = result
        return [movie], [info]


_PYTHON_TAG = "tag:yaml.org,2002:python/"
#: Dict subclasses PyYAML's default dumper tagged in Picasso's .yaml
#: files; read back as plain dicts without a warning.
_YAML_DICT_TYPES = (
    "collections.OrderedDict",
    "collections.defaultdict",
    "picasso.lib.AutoDict",
)


class _MetadataLoader(yaml.SafeLoader):
    """YAML loader for Picasso's .yaml files (metadata, calibrations,
    picks, structures) that never runs code from the file.

    Reads what ``yaml.SafeLoader`` reads plus the Python-specific tags
    that PyYAML's default dumper wrote into Picasso's .yaml files before
    Picasso 1.0: numpy scalars, dtypes and arrays, tuples and dict
    subclasses. Their values are rebuilt from the data in the file; the
    Python callables a tag names are never imported or called. Any other
    Python object is read as its plain data (its arguments or state) and
    its tag is collected in ``unknown_tags``.
    """

    def __init__(self, stream) -> None:
        super().__init__(stream)
        self.unknown_tags = set()


def _yaml_args(loader: _MetadataLoader, node: yaml.Node) -> list:
    """Arguments of a ``!!python/object/apply`` node, which is either the
    sequence of arguments or a mapping with an ``args`` entry."""
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        args = loader.construct_mapping(node, deep=True).get("args")
        return list(args) if args else []
    return []


def _yaml_numpy_dtype(loader: _MetadataLoader, node: yaml.Node) -> np.dtype:
    """``!!python/object/apply:numpy.dtype``, e.g. ``args: [f8, ...]``
    with the byte order in the second entry of ``state``."""
    args = _yaml_args(loader, node)
    dtype = np.dtype(str(args[0]))
    if isinstance(node, yaml.MappingNode):
        state = loader.construct_mapping(node, deep=True).get("state")
        if isinstance(state, (list, tuple)) and len(state) > 1:
            if state[1] in ("<", ">"):
                dtype = dtype.newbyteorder(state[1])
    return dtype


def _yaml_numpy_scalar(loader: _MetadataLoader, node: yaml.Node):
    """``!!python/object/apply:numpy...multiarray.scalar``: a dtype and
    the raw bytes of the value, read back as a plain Python value."""
    args = _yaml_args(loader, node)
    if (
        len(args) == 2
        and isinstance(args[0], np.dtype)
        and not args[0].hasobject
        and isinstance(args[1], bytes)
    ):
        return np.frombuffer(args[1], dtype=args[0], count=1)[0].item()
    loader.unknown_tags.add(node.tag)
    return args


def _yaml_numpy_array(loader: _MetadataLoader, node: yaml.Node):
    """``!!python/object/apply:numpy...multiarray._reconstruct``: an
    array whose ``state`` holds its shape, dtype, memory order and raw
    bytes, read back as a (nested) list."""
    state = None
    if isinstance(node, yaml.MappingNode):
        state = loader.construct_mapping(node, deep=True).get("state")
    if isinstance(state, (list, tuple)) and len(state) == 5:
        _, shape, dtype, fortran, data = state
        if (
            isinstance(dtype, np.dtype)
            and not dtype.hasobject
            and isinstance(data, bytes)
        ):
            array = np.frombuffer(data, dtype=dtype).reshape(
                tuple(shape), order="F" if fortran else "C"
            )
            return array.tolist()
        if isinstance(data, list):  # object arrays list their items
            return data
    loader.unknown_tags.add(node.tag)
    return state


def _yaml_python_object(loader: _MetadataLoader, suffix: str, node):
    """Any other ``!!python/object...`` tag, read as its plain data: the
    items of dict and list subclasses, else the object's state, else its
    arguments. Nothing named in the tag is imported."""
    name = suffix.split(":", 1)[-1]
    if name not in _YAML_DICT_TYPES:
        loader.unknown_tags.add(node.tag)
    if isinstance(node, yaml.MappingNode):
        value = loader.construct_mapping(node, deep=True)
        if node.tag.startswith(_PYTHON_TAG + "object:"):
            return value  # the object's __dict__
        if "dictitems" in value:
            return dict(value["dictitems"])
        if "listitems" in value:
            return list(value["listitems"])
        if isinstance(value.get("state"), dict):
            return value["state"]
        args = value.get("args") or []
    elif isinstance(node, yaml.SequenceNode):
        args = loader.construct_sequence(node, deep=True)
    else:
        return loader.construct_scalar(node)
    if name in _YAML_DICT_TYPES:
        # OrderedDict([(key, value), ...]); defaultdict(factory)
        pairs = args[0] if args and isinstance(args[0], list) else []
        return {key: value for key, value in pairs}
    return list(args)


def _yaml_python_name(loader: _MetadataLoader, suffix: str, node) -> str:
    """``!!python/name:module.attribute``, read as the name itself."""
    return suffix


for _numpy in ("numpy.core", "numpy._core"):
    _MetadataLoader.add_constructor(
        f"{_PYTHON_TAG}object/apply:{_numpy}.multiarray.scalar",
        _yaml_numpy_scalar,
    )
    _MetadataLoader.add_constructor(
        f"{_PYTHON_TAG}object/apply:{_numpy}.multiarray._reconstruct",
        _yaml_numpy_array,
    )
_MetadataLoader.add_constructor(
    f"{_PYTHON_TAG}object/apply:numpy.dtype", _yaml_numpy_dtype
)
_MetadataLoader.add_constructor(
    f"{_PYTHON_TAG}tuple",
    lambda loader, node: tuple(loader.construct_sequence(node, deep=True)),
)
_MetadataLoader.add_constructor(
    f"{_PYTHON_TAG}list",
    lambda loader, node: loader.construct_sequence(node, deep=True),
)
_MetadataLoader.add_constructor(
    f"{_PYTHON_TAG}dict",
    lambda loader, node: loader.construct_mapping(node, deep=True),
)
for _name, _type in (
    ("str", str),
    ("unicode", str),
    ("int", int),
    ("long", int),
    ("float", float),
    ("complex", complex),
):
    _MetadataLoader.add_constructor(
        f"{_PYTHON_TAG}{_name}",
        lambda loader, node, _type=_type: _type(loader.construct_scalar(node)),
    )
_MetadataLoader.add_constructor(
    f"{_PYTHON_TAG}bool", yaml.SafeLoader.construct_yaml_bool
)
_MetadataLoader.add_constructor(
    f"{_PYTHON_TAG}none", yaml.SafeLoader.construct_yaml_null
)
_MetadataLoader.add_constructor(
    f"{_PYTHON_TAG}bytes", yaml.SafeLoader.construct_yaml_binary
)
_MetadataLoader.add_multi_constructor(f"{_PYTHON_TAG}name:", _yaml_python_name)
_MetadataLoader.add_multi_constructor(
    f"{_PYTHON_TAG}object", _yaml_python_object
)


def load_yaml(path: str, *, all_documents: bool = False):
    """Read a .yaml file written by Picasso, e.g., metadata, picks,
    calibrations or masks, safely.

    Unlike ``yaml.safe_load``, it also reads the values that Picasso
    before 1.0 wrote with Python-specific tags, e.g., numpy numbers, which
    are read as plain Python values. No code named in the file is run, so
    files from others can be opened.

    Parameters
    ----------
    path : str
        Path to the .yaml file.
    all_documents : bool, optional
        If True, return the list of all documents of a multi-document
        file, e.g., the metadata of localizations, with one document per
        processing step. Default is False, i.e., the file holds one
        document.

    Returns
    -------
    data : Any
        The document (usually a dict), or the list of documents if
        ``all_documents``.
    """
    _check_path_length(path)
    with open(path, "r") as file:
        return _parse_yaml(file, all_documents=all_documents)


def _parse_yaml(stream, *, all_documents: bool = False):
    """Parse Picasso YAML safely, see ``_MetadataLoader``.

    Parameters
    ----------
    stream : file-like or str
        The open file, or the YAML text.
    all_documents : bool, optional
        If True, return the list of all documents of a multi-document
        file (the metadata of localizations); else the single document.
        Default is False.

    Returns
    -------
    data : Any
        The document, or the list of documents.
    """
    loader = _MetadataLoader(stream)
    try:
        if all_documents:
            data = []
            while loader.check_data():
                data.append(loader.get_data())
        else:
            data = loader.get_single_data()
    finally:
        loader.dispose()
    if loader.unknown_tags:
        _log.warning(
            "%s holds values of Python types that Picasso does not read "
            "(%s); their data was kept as plain values.",
            getattr(stream, "name", "The YAML text"),
            ", ".join(sorted(loader.unknown_tags)),
        )
    return data


def _plain_yaml_value(value):
    """``value`` with numpy values, tuples, sets and dict subclasses
    replaced by the plain types ``yaml.safe_dump`` writes without
    Python-specific tags, as in the metadata embedded as JSON."""
    if isinstance(value, dict):
        return {
            _plain_yaml_value(key): _plain_yaml_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain_yaml_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain_yaml_value(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _dump_yaml(data, stream, *, all_documents: bool = False, **kwargs):
    """Write ``data`` as plain YAML that ``load_yaml`` and any other
    YAML reader read without Python-specific tags.

    Values of types plain YAML cannot hold (e.g., arbitrary objects) fall
    back to PyYAML's default dumper, as Picasso wrote them before 1.0,
    with a warning.

    Parameters
    ----------
    data : Any
        The document, or the list of documents if ``all_documents``.
    stream : file-like
        The file opened for writing.
    all_documents : bool, optional
        If True, ``data`` is a list of documents, written as a
        multi-document file. Default is False.
    **kwargs
        Passed on to ``yaml.safe_dump`` (or ``yaml.safe_dump_all``),
        e.g. ``default_flow_style``.
    """
    if all_documents:
        plain = [_plain_yaml_value(document) for document in data]
        safe_dump, dump = yaml.safe_dump_all, yaml.dump_all
    else:
        plain = _plain_yaml_value(data)
        safe_dump, dump = yaml.safe_dump, yaml.dump
    try:
        text = safe_dump(plain, **kwargs)
    except yaml.representer.RepresenterError as error:
        _log.warning(
            "%s: %s. Wrote it with Python-specific tags instead.",
            getattr(stream, "name", "YAML"),
            error,
        )
        text = dump(data, **kwargs)
    stream.write(text)


def load_info(path: str) -> list[dict]:
    """Load metadata from a YAML file associated with the movie file.

    The .yaml file next to ``path`` takes precedence; without one, the
    metadata embedded in the HDF5 file ``path`` is read. The .yaml file
    is read safely: values written with Python-specific tags (as Picasso
    did before 1.0, e.g., for numpy numbers) are rebuilt from their data
    and no code named in the file is run.

    Pick regions recorded in the metadata (see ``recorded_picks``) are
    stored in the HDF5 group ``/pick_regions`` of a localization file, which
    the metadata refers to; they are read from there.

    Parameters
    ----------
    path : str
        The path to the movie file, which is used to derive the metadata
        file name.

    Returns
    -------
    info : list of dict
        A list containing a dictionary with metadata about the movie.

    Raises
    ------
    NoMetadataFileError
        If there is neither a .yaml file nor embedded metadata.
    """
    _check_path_length(path)
    path_base, path_extension = os.path.splitext(path)
    filename = path_base + ".yaml"
    # The sidecar .yaml file comes first: it takes precedence over the
    # metadata embedded in the HDF5 file, so it can be edited by hand.
    try:
        with open(filename, "r") as info_file:
            info = _parse_yaml(info_file, all_documents=True)
        return _resolve_picks(path, info)
    except FileNotFoundError:
        pass
    # If absent, fall back to metadata embedded in the HDF5 file itself.
    info = _load_info_from_hdf5(path)
    if info is not None:
        return _resolve_picks(path, info)
    # Neither the sidecar file nor embedded metadata was found. Files
    # written before Picasso v0.11 carry no embedded metadata, so their
    # .yaml is the only copy.
    raise NoMetadataFileError(
        f"Could not find metadata for {path}: neither the metadata file "
        f"{filename} nor metadata embedded in the file itself could be "
        "read."
    )


def load_mask(path: str) -> tuple[lib.FloatArray2D, dict]:
    """Load a mask generated with ``spinna.MaskGenerator``.

    Parameters
    ----------
    path : str
        The path to the mask file.

    Returns
    -------
    mask : lib.FloatArray2D
        The loaded mask array.
    info : dict
        A dictionary containing metadata about the mask.

    Raises
    ------
    TypeError
        If the file is not a mask saved by SPINNA.
    FileFormatError
        If the mask is in a newer major format version, see
        ``check_format_version``.
    """
    _check_path_length(path)
    mask = np.float64(np.load(path))
    mask = mask / mask.sum()
    new_path = os.path.splitext(path)[0] + ".yaml"
    info = load_info(new_path)[0]
    try:
        value = info["Generated by"]
    except KeyError:
        raise TypeError("Incorrect file loaded.")
    if "SPINNA" not in value:
        raise TypeError("Please load a mask provided by Picasso SPINNA")
    check_format_version(info.get(FORMAT_VERSION_ATTR), new_path, kind="mask")
    return mask, info


def load_structures(path: str) -> tuple[list[spinna.Structure], list[str]]:
    """Load structures (``spinna.Structure``'s) saved in a .yaml file,
    e.g., with ``spinna.Structure.save`` or the SPINNA GUI.

    Parameters
    ----------
    path : str
        Path to the .yaml file with structures.

    Returns
    -------
    structures : list of spinna.Structure's
        List of structures loaded from the file.
    targets : list of strs
        List of all unique molecular targets in the structures.

    Raises
    ------
    TypeError
        If the file does not hold structures saved by Picasso SPINNA.
    """
    _check_path_length(path)
    # imported here as picasso.spinna imports this module
    from .spinna import Structure

    message = (
        "Incorrect file. Please choose a file that was created with Picasso"
        " SPINNA."
    )
    with open(path, "r") as file:
        try:
            info = _parse_yaml(file, all_documents=True)
        except TypeError:
            raise TypeError(message)
    if (
        not info
        or not isinstance(info[0], dict)
        or "Structure title" not in info[0]
    ):
        raise TypeError(message)
    structures = []
    targets = []
    for m_info in info:
        structure = Structure(m_info["Structure title"])
        for target in m_info["Molecular targets"]:
            x = m_info[f"{target}_x"]
            y = m_info[f"{target}_y"]
            z = m_info[f"{target}_z"]
            structure.define_coordinates(target, x, y, z)
            if target not in targets:
                targets.append(target)
        structures.append(structure)
    return structures, targets


# "Shape" of a picks file whose picks have different shapes; its
# "Picks" list then describes each pick on its own, see ``picks_dict``
_MIXED_PICKS_SHAPE = "Mixed"

# per shape: the key holding one pick's coordinates in a picks file
# with picks of different shapes, and the key of the pick size
_MIXED_PICK_KEYS = {
    "Circle": ("Center", "Diameter"),
    "Rectangle": ("Center-Axis-Points", "Width"),
    "Polygon": ("Vertices", None),
    "Square": ("Center", "Side Length"),
    "Box": ("Corners", None),
    "Brush": ("Strokes", None),
}


def load_picks(
    path: str, pixelsize: float | None = None, *, entry: int | None = None
) -> tuple[list, str | list[str], float | list[float | None] | None]:
    """Load pick regions saved by Picasso Render, from a picks .yaml file
    or from the metadata of a localization file.

    Positions and sizes are returned in nm. Files written before Picasso
    1.0 store the positions in camera pixels; they are converted with
    ``pixelsize`` (see ``picasso.legacy``).

    Picks of different shapes or sizes come with one shape or size per
    pick, which every function taking picks accepts (see
    ``lib.pick_shapes_and_sizes``).

    Every step of Picasso on picked localizations records its picks in
    the metadata of the files it produces (see ``picks_from_metadata``),
    so the picks can be recovered from such a file (.hdf5) even if they
    were never saved as a picks file.

    Parameters
    ----------
    path : str
        The path to the picks file (.yaml), or to a localization file
        (.hdf5) whose metadata records picks.
    pixelsize : float, optional
        Camera pixel size in nm, used only for picks written before
        Picasso 1.0. For a localization file, the ``Pixelsize`` of its
        metadata is used if not given. Default is None.
    entry : int, optional
        For a localization file: the index of the metadata entry (the
        step) whose picks are loaded, see ``recorded_picks``. Default is
        None, i.e., the last step that recorded picks. Not used for a
        picks file.

    Returns
    -------
    picks : list
        A list of picks (positions in nm), in the format of the Render
        window: centers for circles and squares, pairs of end points for
        rectangles, vertex lists for polygons, corner pairs for boxes and
        lists of ``(width, path)`` strokes for brush picks.
    shape : str or list of str
        The shape of the picks, one of ``lib.PICK_SHAPES``, or the shape
        of each pick if they differ.
    size : float, list or None
        The size of the picks in nm: the diameter of circles, the width
        of rectangles, the side length of squares; the size of each pick
        (None for those without a size) if they differ. None for
        polygonal, box and brush picks (size not defined).

    Raises
    ------
    ValueError
        If the file is not recognized as a picks file, if the pick
        shape is unknown, if a shape that needs a size does not carry a
        positive one, or if the metadata of a localization file records
        no picks (at ``entry``).
    MissingPixelsizeError
        If the picks were written before Picasso 1.0 and ``pixelsize``
        is None (and, for a localization file, its metadata has no
        ``Pixelsize``).
    FileFormatError
        If the file is in a newer major format version, see
        ``check_format_version``.

    Examples
    --------
    >>> from picasso import io
    >>> picks, shape, diameter = io.load_picks("movie_locs_picks.yaml")

    The picks used to save picked localizations:

    >>> picks, shape, diameter = io.load_picks("movie_locs_picked.hdf5")
    """
    _check_path_length(path)
    if not path.endswith(".yaml"):
        info = load_info(path)
        return picks_from_metadata(
            info, entry=entry, pixelsize=pixelsize, path=path
        )

    # load the file
    with open(path, "r") as f:
        regions = _parse_yaml(f)
    return _picks_from_regions_dict(regions, pixelsize, path)


def _picks_from_regions_dict(
    regions, pixelsize: float | None, path: str, kind: str = "picks file"
) -> tuple[list, str | list[str], float | list[float | None] | None]:
    """Picks (nm), shape and size from the contents of a picks file
    (``regions``, see ``picks_dict``), written in ``path`` (named in
    errors as ``kind``); see ``load_picks``."""
    if not isinstance(regions, dict):
        raise ValueError("Unrecognized picks file")

    # Backwards compatibility for old picked region files
    if "Shape" in regions:
        shape = regions["Shape"]
    elif "Centers" in regions and "Diameter" in regions:
        shape = "Circle"
    else:
        raise ValueError("Unrecognized picks file")

    check_format_version(regions.get(FORMAT_VERSION_ATTR), path, kind=kind)
    if FORMAT_VERSION_ATTR not in regions:
        from . import legacy

        if pixelsize is None:
            raise MissingPixelsizeError(
                f"{path} was written before Picasso 1.0, with positions in "
                "camera pixels. Pass pixelsize (nm) to convert it to nm, or "
                "convert the file once with picasso convert-units. See "
                f"{docs_url('files.html#files-legacy')}"
            )
        regions = legacy.picks_to_nm(regions, pixelsize)

    if shape == _MIXED_PICKS_SHAPE:
        picks, shape, size = _mixed_picks_from_regions(regions)
    else:
        picks, size = _picks_from_regions(regions, shape)
    lib.pick_shapes_and_sizes(picks, shape, size)  # e.g., a size of 0
    return picks, shape, size


#: Key of the pick regions in the metadata entry of a step on picks,
#: see ``recorded_picks``.
PICKS_KEY = "Picks"
#: HDF5 group of a localization file holding the pick regions of its
#: metadata, one JSON string dataset per metadata entry (named by the
#: index of the entry), see ``_split_picks``.
_PICKS_GROUP = "pick_regions"
#: What the metadata (``/metadata`` and the .yaml file) holds in place
#: of pick regions stored in ``_PICKS_GROUP``.
_PICKS_REFERENCE = "stored in the .hdf5 file (/" + _PICKS_GROUP + "/{name})"
_PICKS_REFERENCE_RE = re.compile(
    r"stored in the \.hdf5 file \(/" + _PICKS_GROUP + r"/(\d+)\)"
)


def _is_regions(value) -> bool:
    """Whether ``value`` is pick regions in the format of a picks file
    (see ``picks_dict``), as recorded in the metadata."""
    return isinstance(value, dict) and (
        "Shape" in value or ("Centers" in value and "Diameter" in value)
    )


def recorded_picks(info: list[dict]) -> list[int]:
    """Indices of the metadata entries that record pick regions.

    Every step of Picasso on picked localizations (saving picked
    localizations from Render, ``postprocess.remove_locs_in_picks``,
    ``postprocess.combine_locs_in_picks``, ...) records its picks under
    the key ``"Picks"`` (``PICKS_KEY``) of its metadata entry, in the
    format of a picks file (see ``picks_dict``). Localization files
    store them in the HDF5 group ``/pick_regions``, so they do not clutter the
    metadata; ``load_info`` and ``load_locs`` read them back.

    Parameters
    ----------
    info : list of dicts
        Metadata, e.g., from ``load_locs``.

    Returns
    -------
    entries : list of int
        Indices into ``info``, in order.

    Examples
    --------
    >>> from picasso import io
    >>> locs, info = io.load_locs("movie_locs_picked.hdf5")
    >>> [info[i]["Step"] for i in io.recorded_picks(info)]
    ['Render : Pick']
    """
    return [
        i
        for i, entry in enumerate(info)
        if isinstance(entry, dict) and _is_regions(entry.get(PICKS_KEY))
    ]


def picks_from_metadata(
    info: list[dict],
    *,
    entry: int | None = None,
    pixelsize: float | None = None,
    path: str = "The metadata",
) -> tuple[list, str | list[str], float | list[float | None] | None]:
    """Pick regions recorded in the metadata of localizations, see
    ``recorded_picks``.

    Parameters
    ----------
    info : list of dicts
        Metadata, e.g., from ``load_locs``.
    entry : int, optional
        Index of the metadata entry (the step) whose picks are returned.
        Default is None, i.e., the last step that recorded picks.
    pixelsize : float, optional
        Camera pixel size in nm, for picks recorded before Picasso 1.0
        (in camera pixels). Default is None, i.e., the ``Pixelsize`` of
        the metadata.
    path : str, optional
        The file the metadata comes from, named in errors. Default is
        "The metadata".

    Returns
    -------
    picks, shape, size
        As returned by ``load_picks``.

    Raises
    ------
    ValueError
        If the metadata records no picks (at ``entry``).
    MissingPixelsizeError
        If the picks were recorded before Picasso 1.0 and no pixel size
        is known.

    Examples
    --------
    >>> from picasso import io
    >>> locs, info = io.load_locs("movie_locs_picked.hdf5")
    >>> picks, shape, diameter = io.picks_from_metadata(info)
    """
    entries = recorded_picks(info)
    if entry is None:
        if not entries:
            raise ValueError(f"{path} records no pick regions.")
        entry = entries[-1]
    elif entry < 0:
        entry += len(info)
    if entry not in entries:
        raise ValueError(
            f"Entry {entry} of {path} records no pick regions; entries "
            f"that do: {entries}."
        )
    if pixelsize is None:
        pixelsize = lib.get_from_metadata(info, "Pixelsize")
    return _picks_from_regions_dict(
        info[entry][PICKS_KEY], pixelsize, path, kind="metadata"
    )


def _mixed_picks_from_regions(regions: dict) -> tuple[list, list, list]:
    """Picks (nm) of different shapes, from the "Picks" list of a picks
    file, with their shapes and sizes, compacted to one shape or size
    if all share it (see ``lib._compact_pick_shapes_and_sizes``)."""
    picks, shapes, sizes = [], [], []
    for entry in regions.get("Picks", []):
        pick, size = _pick_from_entry(entry)
        picks.append(pick)
        shapes.append(entry["Shape"])
        sizes.append(size)
    shape, size = lib._compact_pick_shapes_and_sizes(shapes, sizes)
    if shape is None:  # no picks: one shape per pick
        shape = []
    return picks, shape, size


def _picks_from_regions(
    regions: dict, shape: str
) -> tuple[list, float | list[float] | None]:
    """Picks (nm) of one ``shape`` from a picks file and their size;
    None for the shapes without a size."""
    if shape == "Circle":
        picks = regions["Centers"]
        return picks, _pick_size_from_regions(regions, "Diameter", len(picks))
    if shape == "Rectangle":
        picks = regions["Center-Axis-Points"]
        return picks, _pick_size_from_regions(regions, "Width", len(picks))
    if shape == "Polygon":
        return regions["Vertices"], None
    if shape == "Square":
        picks = regions["Centers"]
        return picks, _pick_size_from_regions(
            regions, "Side Length", len(picks)
        )
    if shape == "Box":
        # each box carries its own extent, so there is no size
        return regions["Corners"], None
    if shape == "Brush":
        # the file holds a flat, ordered list of strokes; which of them
        # form one pick follows from their geometry, so the grouping is
        # re-derived rather than stored
        strokes = [
            (stroke["Width (nm)"], stroke["Path"])
            for stroke in regions["Strokes"]
        ]
        return lib.merge_brush_strokes(strokes), None
    raise ValueError(f"Unrecognized pick shape: {shape}")


def _pick_from_entry(entry: dict) -> tuple[list, float | None]:
    """Return one pick (nm) and its size from an entry of the "Picks"
    list of a picks file with picks of different shapes."""
    shape = entry.get("Shape")
    if shape not in _MIXED_PICK_KEYS:
        raise ValueError(f"Unrecognized pick shape: {shape}")
    key, size_key = _MIXED_PICK_KEYS[shape]
    pick = entry[key]
    if shape == "Brush":
        pick = [(stroke["Width (nm)"], stroke["Path"]) for stroke in pick]
    size = None
    if size_key is not None:
        size = _pick_size_from_regions(entry, size_key)
    return pick, size


def _pick_size_from_regions(
    regions: dict, key: str, n_picks: int | None = None
) -> float | list[float]:
    """Return a pick size from a loaded picks file, in nm.

    Sizes are stored in nm under ``"<key> (nm)"`` (files written before
    Picasso 0.6 stored them in camera pixels under the bare ``key``,
    which ``legacy.picks_to_nm`` renames): one number for all picks, or
    a list with the size of each pick.

    Parameters
    ----------
    regions : dict
        Contents of the picks .yaml file, in nm.
    key : str
        Name of the size entry, e.g., "Diameter".
    n_picks : int, optional
        Number of picks in the file, which a list of sizes must match.
        Default is None (no list expected).

    Returns
    -------
    size : float or list of float
        Pick size in nm, or the size of each pick.

    Raises
    ------
    ValueError
        If the entry is not present, or a list of sizes does not hold
        one size per pick.
    """
    if f"{key} (nm)" not in regions:
        raise ValueError(
            f"Picks file is missing the pick size entry '{key} (nm)'."
        )
    size = regions[f"{key} (nm)"]
    if isinstance(size, list) and n_picks is not None:
        if len(size) != n_picks:
            raise ValueError(
                f"Picks file lists {len(size)} sizes ('{key} (nm)') for "
                f"{n_picks} picks."
            )
        return [float(_) for _ in size]
    return float(size)


def _pick_point(p) -> list[float]:
    """A point of a pick as a list of floats, for a picks file."""
    return [float(p[0]), float(p[1])]


def _pick_coordinates(pick, shape: str):
    """The positions of a pick of ``shape`` as stored in a picks file
    (see ``picks_dict``)."""
    if shape in ("Circle", "Square"):
        return _pick_point(pick)
    if shape in ("Rectangle", "Box"):
        return [_pick_point(pick[0]), _pick_point(pick[1])]
    if shape == "Polygon":
        return [_pick_point(v) for v in pick]
    return [  # brush strokes
        {
            "Width (nm)": float(stroke[0]),
            "Path": [_pick_point(_) for _ in stroke[1]],
        }
        for stroke in pick
    ]


def _mixed_pick_entries(
    picks: list, shapes: list[str], sizes: list[float | None]
) -> list[dict]:
    """The "Picks" list of a picks file with picks of different shapes
    (see ``picks_dict``): the shape, size and positions of each pick;
    polygons without vertices are left out."""
    entries = []
    for pick, shape, size in zip(picks, shapes, sizes):
        if shape == "Polygon" and not len(pick):
            continue
        key, size_key = _MIXED_PICK_KEYS[shape]
        entry = {"Shape": shape}
        if size_key is not None:
            entry[f"{size_key} (nm)"] = size
        entry[key] = _pick_coordinates(pick, shape)
        entries.append(entry)
    return entries


def picks_dict(
    picks: list,
    shape: str | list[str],
    size: float | list[float | None] | None = None,
) -> dict:
    """The dictionary describing pick regions, in the format of a picks
    .yaml file (see ``load_picks``).

    Picks of one shape are stored with one list of positions and their
    size: one number, or a list with the size of each pick if the sizes
    differ. Picks of different shapes are stored with ``"Shape":
    "Mixed"`` and a ``"Picks"`` list, where each pick has its own shape,
    position and size.

    Parameters
    ----------
    picks : list
        Picks in the format of the Render window (positions in nm), see
        ``load_picks``.
    shape : str or list of str
        The shape of the picks, one of ``lib.PICK_SHAPES``, or the shape
        of each pick.
    size : float, list or None, optional
        The size of the picks in nm, or the size of each pick: the
        diameter of circles, the width of rectangles, the side length of
        squares. Not needed (ignored) for polygons, boxes and brush
        picks. Default is None.

    Returns
    -------
    regions : dict
        Pick shape, size (nm), positions (nm) and the format marker.

    Raises
    ------
    ValueError
        If a shape is unknown or a shape that needs a size has none.
    """
    shapes, sizes = lib.pick_shapes_and_sizes(picks, shape, size)
    if isinstance(shape, str):
        # no picks: a size is still needed for the file to load
        if not len(picks) and shape not in lib.PICK_SHAPES_WITHOUT_SIZE:
            lib.pick_shapes_and_sizes([None], shape, size)
    else:
        shape, _ = lib._compact_pick_shapes_and_sizes(shapes, sizes)
        if shape is None:  # no picks
            shape = _MIXED_PICKS_SHAPE

    regions = {}
    if not isinstance(shape, str) or shape == _MIXED_PICKS_SHAPE:
        regions["Picks"] = _mixed_pick_entries(picks, shapes, sizes)
        shape = _MIXED_PICKS_SHAPE
    elif shape == "Brush":
        # a flat, ordered stroke list: which strokes form one pick
        # follows from their geometry and is re-derived on loading
        regions["Strokes"] = [
            stroke
            for pick in picks
            for stroke in _pick_coordinates(pick, shape)
        ]
    else:
        key, size_key = _MIXED_PICK_KEYS[shape]
        if size_key is not None:
            _, sizes_ = lib._compact_pick_shapes_and_sizes(shapes, sizes)
            regions[f"{size_key} (nm)"] = (
                float(size) if sizes_ is None else sizes_
            )
        key = "Centers" if shape in ("Circle", "Square") else key
        regions[key] = [
            _pick_coordinates(pick, shape)
            for pick in picks
            if shape != "Polygon" or len(pick)
        ]
    regions["Shape"] = shape
    regions[FORMAT_VERSION_ATTR] = FORMAT_VERSION
    return regions


def save_picks(
    path: str,
    picks: list,
    shape: str | list[str],
    size: float | list[float | None] | None = None,
) -> None:
    """Save pick regions to a .yaml file that ``load_picks`` reads.

    Parameters
    ----------
    path : str
        The path to the picks file (.yaml).
    picks : list
        Picks in the format of the Render window (positions in nm), see
        ``load_picks``.
    shape : str or list of str
        The shape of the picks, one of ``lib.PICK_SHAPES``, or the shape
        of each pick, see ``picks_dict``.
    size : float, list or None, optional
        The size of the picks in nm (diameter, width or side length), or
        the size of each pick; not needed for polygons, boxes and brush
        picks. Default is None.

    Examples
    --------
    >>> from picasso import io
    >>> io.save_picks("picks.yaml", [(1200.0, 850.5)], "Circle", size=100.0)

    Circles of different diameters and a box:

    >>> io.save_picks(
    ...     "picks.yaml",
    ...     [(1200.0, 850.5), (400.0, 230.0), ((0.0, 0.0), (90.0, 60.0))],
    ...     ["Circle", "Circle", "Box"],
    ...     size=[100.0, 140.0, None],
    ... )
    """
    save_yaml(path, picks_dict(picks, shape, size))


def save_yaml(path: str, data) -> None:
    """Write one document (usually a dict) as plain YAML that
    ``load_yaml`` and any other YAML reader read.

    Parameters
    ----------
    path : str
        Path to the .yaml file.
    data : Any
        The document.
    """
    with open(path, "w") as file:
        _dump_yaml(data, file, default_flow_style=False)


#: Header of a drift .txt file written since Picasso 1.0 (numbers in
#: nm); ``np.loadtxt`` skips it, so older readers still read the numbers.
_DRIFT_HEADER = "{attr} {version}\ncolumns: {columns} (nm per frame)"


def save_drift(path: str, drift: pd.DataFrame) -> None:
    """Save drift to a .txt file in the format used by Picasso.

    One row per frame with the columns ``x y`` or ``x y z`` in nm,
    separated by spaces, after two comment lines: the format marker
    (``picasso_format 1.0``) and the column names. Files written before
    Picasso 1.0 have no header, with ``x`` and ``y`` in camera pixels.

    Parameters
    ----------
    path : str
        The path to the drift file. Must end in .txt.
    drift : pd.DataFrame
        A DataFrame with 'x' and 'y' (and optionally 'z') columns and
        drift values in nm for each frame.
    """
    columns = ["x", "y"] + (["z"] if "z" in drift.columns else [])
    header = _DRIFT_HEADER.format(
        attr=FORMAT_VERSION_ATTR,
        version=FORMAT_VERSION,
        columns=" ".join(columns),
    )
    # Binary handle so the explicit "\r\n" is not itself newline-translated
    # (a text handle writes "\r\r\n" on Windows).
    with open(path, "wb") as f:
        np.savetxt(f, drift[columns].to_numpy(), newline="\r\n", header=header)


def _drift_file_version(path: str) -> tuple[int, int] | None:
    """Format version in the header of a drift .txt file, None if the
    file has none (written before Picasso 1.0)."""
    with open(path, "r") as f:
        for line in f:
            if not line.startswith("#"):
                break
            match = re.search(
                rf"{FORMAT_VERSION_ATTR}\s*:?\s*(\d+)\.(\d+)", line
            )
            if match is not None:
                return int(match.group(1)), int(match.group(2))
    return None


def load_drift(path: str, pixelsize: float | None = None) -> pd.DataFrame:
    """Load drift from a .txt file written by Picasso.

    Files written before Picasso 1.0 (no header) store ``x`` and ``y`` in
    camera pixels; they are converted to nm with ``pixelsize``.

    Parameters
    ----------
    path : str
        The path to the drift file. Must end in .txt.
    pixelsize : float, optional
        Camera pixel size in nm, used only for files written before
        Picasso 1.0. Default is None.

    Returns
    -------
    drift : pd.DataFrame
        A DataFrame containing the drift per frame in nm, with columns
        'x', 'y', and optionally 'z'. ``drift.attrs["Path"]`` holds
        ``path``, which ``postprocess.apply_drift`` records in the
        metadata.

    Raises
    ------
    ValueError
        If the path does not end with .txt.
    AssertionError
        If the loaded drift data does not have the expected format (2D
        array with 2 or 3 columns).
    MissingPixelsizeError
        If the file was written before Picasso 1.0 and ``pixelsize`` is
        None.
    FileFormatError
        If the file is in a newer major format version, see
        ``check_format_version``.
    """
    _check_path_length(path)
    if not path.endswith(".txt"):
        raise ValueError("Drift file must end with .txt")
    drift = np.loadtxt(path, ndmin=2)
    assert drift.ndim == 2 and drift.shape[1] in [2, 3], (
        "Drift must be a 2D array with 2 or 3 columns (x, y, (z)). "
        f"Loaded array has shape {drift.shape}."
    )
    drift_df = pd.DataFrame(drift[:, :2], columns=["x", "y"])
    if drift.shape[1] == 3:
        drift_df["z"] = drift[:, 2]
    version = _drift_file_version(path)
    if version is not None:
        _refuse_newer_format(version, path, "drift file")
    else:
        from . import legacy

        if pixelsize is None:
            raise MissingPixelsizeError(
                f"{path} was written before Picasso 1.0, with the drift in "
                "camera pixels. Pass pixelsize (nm) to convert it to nm, or "
                "convert the file once with picasso convert-units. See "
                f"{docs_url('files.html#files-legacy')}"
            )
        drift_df = legacy.drift_to_nm(drift_df, pixelsize)
    drift_df.attrs["Path"] = path
    return drift_df


_settings_log = logging.getLogger(__name__)
#: suffix of the copy kept of a settings file that could not be parsed
SETTINGS_BROKEN_SUFFIX = ".broken"
#: suffix of the copy kept of the previous settings file before a save
SETTINGS_BACKUP_SUFFIX = ".bak"
# (message, path of the kept copy or None, file signature) of the last
# settings file that could not be read; sticky for the process so a GUI
# can report it once (``dismiss_settings_load_error``)
_settings_load_error: tuple[str, str | None, tuple | None] | None = None
# whether that error was reported; the record itself is kept, so that
# the same file is neither reported again nor taken as readable
_settings_load_error_dismissed = False


def _file_signature(path: str) -> tuple | None:
    """Cheap identity of a file's contents (mtime, size), None if
    unreadable."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def _record_broken_settings(path: str, error: BaseException) -> None:
    """Keep a copy of an unparsable settings file and warn once about
    it. Every Picasso tool loads the settings, changes its own keys and
    writes the whole file back, so a file that cannot be read would
    otherwise be silently replaced by the next save, losing every other
    section."""
    global _settings_load_error, _settings_load_error_dismissed
    signature = _file_signature(path)
    if (
        _settings_load_error is not None
        and signature is not None
        and _settings_load_error[2] == signature
    ):
        return  # this very file was already recorded (maybe reported)
    kept: str | None = path + SETTINGS_BROKEN_SUFFIX
    try:
        shutil.copy2(path, kept)
    except OSError:
        kept = None
    _settings_log.warning(
        "The user settings file %s could not be read (%s); default "
        "settings are used%s.",
        path,
        error,
        f" and a copy of the file was kept as {kept}" if kept else "",
    )
    _settings_load_error = (str(error), kept, signature)
    _settings_load_error_dismissed = False


def settings_load_error() -> tuple[str, str | None] | None:
    """Return the settings load error recorded in this process, if any.

    An error is recorded when a settings file could not be read (see
    ``load_user_settings``) and returned until
    ``dismiss_settings_load_error`` is called; a file that is broken in
    another way is recorded (and returned) anew.

    Returns
    -------
    error : tuple or None
        ``(message, path of the kept copy or None)`` if an error is
        recorded and not dismissed, None otherwise.
    """
    if _settings_load_error is None or _settings_load_error_dismissed:
        return None
    return _settings_load_error[:2]


def dismiss_settings_load_error() -> None:
    """Mark the recorded settings load error as reported, so that
    ``settings_load_error`` no longer returns it. The broken file stays
    recorded: reading it again does not report it again, and
    ``settings_file_is_broken`` still tells it from a readable one."""
    global _settings_load_error_dismissed
    _settings_load_error_dismissed = True


def settings_file_is_broken() -> bool:
    """Check whether the settings file on disk could not be read.

    Returns
    -------
    bool
        True if the settings file on disk is (still) the one that could
        not be read, i.e., until it is rewritten or fixed.
    """
    return (
        _settings_load_error is not None
        and _settings_load_error[2] is not None
        and _settings_load_error[2]
        == _file_signature(_user_settings_filename())
    )


def load_user_settings() -> lib.AutoDict:
    """Load user settings from a YAML file containing information such
    as the default directory for loading/saving files, Render color map,
    Localize parameters, etc.

    A file that cannot be parsed yields default (empty) settings, as
    before, but is never lost: a copy is kept next to it as
    ``settings.yaml.broken``, a warning is logged and the error is
    reported through ``settings_load_error`` so a GUI can tell the user.

    Returns
    -------
    settings : lib.AutoDict
        The loaded user settings.
    """
    settings_filename = _user_settings_filename()
    settings = None
    try:
        settings_file = open(settings_filename, "r")
    except FileNotFoundError:
        return lib.AutoDict()
    try:
        with settings_file:
            settings = _parse_yaml(settings_file)
    except Exception as error:
        _record_broken_settings(settings_filename, error)
        return lib.AutoDict()
    if settings is not None and not isinstance(settings, dict):
        _record_broken_settings(
            settings_filename,
            TypeError("the settings file must be a YAML mapping (key: value)"),
        )
        return lib.AutoDict()
    if not settings:
        return lib.AutoDict()
    return lib.AutoDict(settings)


def _backup_user_settings(settings_filename: str) -> None:
    """Keep the previous settings file as ``settings.yaml.bak`` before
    it is overwritten, so the last good version is always at hand. A
    file recorded as unreadable is not backed up (its copy is
    ``settings.yaml.broken``), so the ``.bak`` keeps the last good one."""
    if not os.path.exists(settings_filename) or settings_file_is_broken():
        return
    try:
        shutil.copy2(
            settings_filename, settings_filename + SETTINGS_BACKUP_SUFFIX
        )
    except OSError as error:
        _settings_log.warning(
            "Could not back up the user settings file before saving: %s", error
        )


def save_info(
    path: str,
    info: list[dict],
    default_flow_style: bool = False,
) -> None:
    """Save metadata to a YAML file.

    Written as plain YAML, one document per dict: numpy values, tuples
    and sets are stored as plain numbers and lists, as in the metadata
    embedded in HDF5 files, so any YAML reader can read the file.

    Parameters
    ----------
    path : str
        The path to the YAML file where metadata will be saved.
    info : list of dict
        A list containing a dictionary with metadata about the movie.
    default_flow_style : bool, optional
        If True, the YAML will be written in flow style; otherwise, it
        will be written in block style.
    """
    with open(path, "w") as file:
        _dump_yaml(
            info,
            file,
            all_documents=True,
            default_flow_style=default_flow_style,
        )


def _to_dict_walk(node: dict) -> dict:
    """Convert mapping objects (subclassed from dict) to actual dict
    objects, including nested ones."""
    node = dict(node)
    for key, val in node.items():
        if isinstance(val, dict):
            node[key] = _to_dict_walk(val)
    return node


def save_user_settings(settings: dict) -> None:
    """Save user settings to ``~/.picasso/settings.yaml``.

    For example, the default directory for loading and saving files.

    The previous file is kept as ``settings.yaml.bak`` (see
    ``_backup_user_settings``) and the new one is written to a temporary
    file first and renamed into place, so an interrupted save cannot
    leave a half-written file behind.

    On Windows, the rename is refused while another process has the
    settings file open (another Picasso window reading it, a virus
    scanner, the search indexer, OneDrive). The rename is then retried
    briefly, and if the file stays locked, it is overwritten in place,
    which such readers allow.

    Parameters
    ----------
    settings : dict
        The settings to save; nested mappings are converted to plain dicts
        first so PyYAML does not tag them.

    Raises
    ------
    OSError
        If the settings file cannot be written at all, e.g., in a
        read-only home folder.
    """
    settings = _to_dict_walk(settings)
    settings_filename = _user_settings_filename()
    os.makedirs(os.path.dirname(settings_filename), exist_ok=True)
    _backup_user_settings(settings_filename)
    text = yaml.dump(dict(settings), default_flow_style=False)
    temporary = settings_filename + ".tmp"
    try:
        with open(temporary, "w") as settings_file:
            settings_file.write(text)
        _replace_with_retry(temporary, settings_filename)
    except PermissionError as error:
        _settings_log.info(
            "Could not replace the user settings file (%s); overwriting it"
            " in place instead.",
            error,
        )
        try:
            os.remove(temporary)
        except OSError:
            pass
        with open(settings_filename, "w") as settings_file:
            settings_file.write(text)


def _replace_with_retry(
    source: str,
    destination: str,
    attempts: int = 10,
    delay: float = 0.05,
) -> None:
    """``os.replace`` that retries while Windows reports the destination
    as in use (``PermissionError``), which another process holding it
    open briefly causes.

    Parameters
    ----------
    source, destination : str
        Paths passed on to ``os.replace``.
    attempts : int, optional
        How often to try. Default is 10.
    delay : float, optional
        Seconds to wait between attempts. Default is 0.05, so at most
        about half a second is spent waiting.

    Raises
    ------
    PermissionError
        If the last attempt fails as well.
    """
    for attempt in range(attempts):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)


def _save_metadata_in_yaml() -> bool:
    """Whether to also write the sidecar ``.yaml`` metadata file when
    saving localizations.

    Metadata is always embedded in the HDF5 file itself (see
    ``_write_metadata_dataset``); this setting only controls whether the
    convenience ``.yaml`` copy is written as well. Defaults to True.
    When the setting is absent, the default is persisted to the user
    settings file so it becomes visible and editable.

    Returns
    -------
    bool
        True if the ``.yaml`` metadata file should be written.
    """
    settings = load_user_settings()
    # cannot rely on truthiness: AutoDict auto-creates an empty (falsy)
    # dict for a missing key, so check membership explicitly.
    if "Save metadata in .yaml" not in settings:
        settings["Save metadata in .yaml"] = True
        save_user_settings(settings)
    return bool(settings["Save metadata in .yaml"])


#: File formats that the color bar (LUT) of a rendered property can be
#: saved in, see ``colorbar_export_format``. The first one is the
#: default.
COLORBAR_FORMATS = (".png", ".svg")


def colorbar_export_format() -> str:
    """Format of the color bar (LUT) that Render saves next to an image
    exported while rendering by property.

    ``.png`` (the default) saves it as an image, ``.svg`` as a vector
    graphic whose bands, ticks and text stay editable in figure
    software. Read from ``Colorbar format`` in the ``Render`` section of
    the user settings, next to the colormaps it belongs with; when the
    setting is absent, the default is persisted to the user settings
    file so it becomes visible and editable.

    Returns
    -------
    extension : str
        One of ``COLORBAR_FORMATS``.
    """
    settings = load_user_settings()
    # a "Render" section loaded from the file is a plain dict, so a
    # missing key raises instead of auto-creating; and truthiness cannot
    # be relied on, as AutoDict auto-creates an empty (falsy) dict for
    # the section itself
    render_settings = settings["Render"]
    if "Colorbar format" not in render_settings:
        render_settings["Colorbar format"] = COLORBAR_FORMATS[0]
        save_user_settings(settings)
    extension = str(render_settings["Colorbar format"]).strip().lower()
    if not extension.startswith("."):
        extension = "." + extension
    if extension not in COLORBAR_FORMATS:
        warnings.warn(
            f"Unknown color bar format '{extension}' in the user settings "
            f"(Render -> Colorbar format). Expected one of "
            f"{', '.join(COLORBAR_FORMATS)}; using "
            f"{COLORBAR_FORMATS[0]} instead."
        )
        return COLORBAR_FORMATS[0]
    return extension


#: Key holding the (often very large) block of MicroManager properties
#: read from a movie, see ``_mm_metadata_from_tifffile``.
_MM_METADATA_KEY = "Micro-Manager Metadata"


def _save_mm_metadata() -> bool:
    """Whether to carry the MicroManager metadata block over from a
    movie into the metadata of the localizations fitted from it.

    MicroManager movies carry a large block of microscope properties
    (``Micro-Manager Metadata``), which Picasso copies from the movie
    metadata into the localizations. It is needed to read the camera
    settings while localizing, but it makes the metadata of the saved
    localizations long and hard to read, so users can switch it off.
    Defaults to True, i.e., the block is kept as before. When the
    setting is absent, the default is persisted to the user settings
    file so it becomes visible and editable.

    Returns
    -------
    bool
        True if the MicroManager metadata should be kept.
    """
    settings = load_user_settings()
    # cannot rely on truthiness: AutoDict auto-creates an empty (falsy)
    # dict for a missing key, so check membership explicitly.
    if "Save Micro-Manager metadata" not in settings:
        settings["Save Micro-Manager metadata"] = True
        save_user_settings(settings)
    return bool(settings["Save Micro-Manager metadata"])


def strip_mm_metadata(info: list[dict]) -> list[dict]:
    """Remove the MicroManager metadata block from movie metadata if the
    user settings ask for it (``Save Micro-Manager metadata``).

    The input is not modified: the entries holding the block are copied
    without it, so the movie metadata kept in memory (used, e.g., to
    read the camera settings while localizing) is unaffected.

    Parameters
    ----------
    info : list of dict
        Movie metadata, about to be carried over into the metadata of
        the localizations.

    Returns
    -------
    info : list of dict
        The metadata without the ``Micro-Manager Metadata`` keys, or the
        input unchanged if the setting is on (the default).
    """
    if _save_mm_metadata():
        return info
    return [
        (
            {k: v for k, v in entry.items() if k != _MM_METADATA_KEY}
            if isinstance(entry, dict) and _MM_METADATA_KEY in entry
            else entry
        )
        for entry in info
    ]


def _split_picks(info: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """Metadata with the pick regions (see ``recorded_picks``) replaced
    by references to the datasets of the HDF5 group ``/pick_regions`` that
    store them, and the contents of these datasets (JSON strings) by
    name. The entries of ``info`` are not modified."""
    written, datasets = [], {}
    for i, entry in enumerate(info):
        if isinstance(entry, dict) and _is_regions(entry.get(PICKS_KEY)):
            try:
                payload = json.dumps(_plain_yaml_value(entry[PICKS_KEY]))
            except (TypeError, ValueError):
                payload = None  # kept in the metadata
            if payload is not None:
                name = str(i)
                datasets[name] = payload
                entry = {
                    **entry,
                    PICKS_KEY: _PICKS_REFERENCE.format(name=name),
                }
        written.append(entry)
    return written, datasets


def _embed_metadata(
    hdf_file: h5py.File, info: list[dict]
) -> tuple[list[dict], bool]:
    """Embed metadata in an open HDF5 file: the pick regions in the
    group ``/pick_regions`` (see ``_split_picks``) and the rest as the
    JSON string dataset ``/metadata``, see ``_write_metadata_dataset``.
    The pick regions stay in the metadata if the file already holds a
    dataset of that name.

    Returns
    -------
    written : list of dict
        The metadata to write in the .yaml file next to the HDF5 file:
        with references to ``/pick_regions``, or ``info`` itself if the
        metadata could not be embedded (then nothing is written to
        ``/pick_regions``).
    embedded : bool
        Whether the metadata was embedded.
    """
    if _PICKS_GROUP in hdf_file:
        written, picks = info, {}
    else:
        written, picks = _split_picks(info)
    if not _write_metadata_dataset(hdf_file, written):
        return info, False
    if picks:
        group = hdf_file.create_group(_PICKS_GROUP)
        for name, payload in picks.items():
            group.create_dataset(name, data=payload)
    return written, True


def _resolve_picks(path: str, info: list[dict]) -> list[dict]:
    """Metadata of the HDF5 file ``path`` with the references to the
    pick regions it stores in ``/pick_regions`` (see ``_split_picks``) replaced
    by the regions. A reference that cannot be resolved (e.g., the
    .yaml file was copied without its .hdf5 file) is kept, with a
    warning."""
    references = {}
    for i, entry in enumerate(info):
        value = entry.get(PICKS_KEY) if isinstance(entry, dict) else None
        if isinstance(value, str):
            match = _PICKS_REFERENCE_RE.search(value)
            if match is not None:
                references[i] = match.group(1)
    if not references:
        return info

    def read(**kwargs) -> dict:
        with h5py.File(path, "r", **kwargs) as hdf_file:
            group = hdf_file.get(_PICKS_GROUP)
            if not isinstance(group, h5py.Group):
                return {}
            return {
                name: group[name][()]
                for name in set(references.values())
                if name in group
            }

    try:
        try:
            stored = read()
        except OSError:
            # network storage, see _load_info_from_hdf5
            stored = read(locking=False)
    except OSError:
        stored = {}
    info = list(info)
    for i, name in references.items():
        raw = stored.get(name)
        try:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            regions = json.loads(raw) if raw is not None else None
        except (ValueError, TypeError):
            regions = None
        if not _is_regions(regions):
            warnings.warn(
                f"The pick regions of step {i} of the metadata of {path} "
                f"(/{_PICKS_GROUP}/{name}) could not be read."
            )
            continue
        info[i] = {**info[i], PICKS_KEY: regions}
    return info


def _write_metadata_dataset(hdf_file: h5py.File, info: list[dict]) -> bool:
    """Embed metadata in an open HDF5 file as a JSON string dataset at
    ``/metadata``.

    Parameters
    ----------
    hdf_file : h5py.File
        An HDF5 file opened in write mode.
    info : list of dict
        Metadata to embed.

    Returns
    -------
    bool
        True if the metadata was embedded. False if it could not be
        serialized to JSON, in which case the callers must fall back to
        writing the sidecar ``.yaml`` so that the file stays readable.
    """
    try:
        payload = json.dumps(list(info), default=_json_default)
    except (TypeError, ValueError) as e:
        warnings.warn(
            "Could not embed the metadata in the HDF5 file "
            f"({type(e).__name__}: {e}). Writing the .yaml metadata file "
            "instead; keep it next to the .hdf5 file.",
            stacklevel=3,
        )
        return False
    hdf_file.create_dataset("metadata", data=payload)
    return True


def _load_info_from_hdf5(path: str) -> list[dict] | None:
    """Load metadata embedded in the ``/metadata`` dataset of an HDF5
    file.

    Parameters
    ----------
    path : str
        The path to the HDF5 file.

    Returns
    -------
    info : list of dict or None
        The embedded metadata, or None if the file is not an HDF5 file or
        does not contain a ``/metadata`` dataset.
    """
    try:
        raw = _read_metadata_dataset(path)
    except OSError:
        # HDF5 files on network storage can fail to open with the default
        # file locking; the dataset itself is fine, so retry unlocked.
        try:
            raw = _read_metadata_dataset(path, locking=False)
        except (OSError, KeyError):
            return None
    except KeyError:
        return None
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        info = list(json.loads(raw))
    except (ValueError, TypeError) as e:
        warnings.warn(
            f"The metadata embedded in {path} could not be read "
            f"({type(e).__name__}: {e})."
        )
        return None
    return info


def _read_metadata_dataset(path: str, **kwargs) -> bytes | str | None:
    """Return the raw contents of the ``/metadata`` dataset of an HDF5
    file, or None if the file does not have one. ``kwargs`` are passed on
    to ``h5py.File``."""
    with h5py.File(path, "r", **kwargs) as hdf_file:
        if "metadata" not in hdf_file:
            return None
        return hdf_file["metadata"][()]


class AbstractPicassoMovie(abc.ABC):
    """An abstract class defining the minimal interfaces of a
    PicassoMovie used throughout Picasso."""

    @abc.abstractmethod
    def __init__(self):
        self.use_dask = False

    @abc.abstractmethod
    def __enter__(self):
        pass

    @abc.abstractmethod
    def __exit__(self, exc_type, exc_value, traceback):
        pass

    @abc.abstractmethod
    def info(self):
        """Read the movie's metadata.

        Returns
        -------
        info : list of dicts or dict
            Movie metadata, with at least "Byte Order", "Data Type",
            "Frames", "Height" and "Width".
        """
        pass

    @abc.abstractmethod
    def camera_parameters(self, config: dict) -> dict:
        """Get the camera specific parameters.

        These are the gain and the emission wavelength. They
        depend on camera settings (as described in metadata)
        but the values themselves are given in the config.yaml file.
        Each filetype (nd2, ome-tiff, ..) has their own structure of metadata,
        which needs to be matched in the config.yaml description, as detailed
        in the specific child classes.

        Parameters
        ----------
        config : dict
            Description of camera parameters (for all possible settings)
            comes from the config.yaml file.

        Returns
        -------
        parameters : dict
            Keys: gain, wavelength, cam_index, camera. Values are
            lists.
        """
        return {
            "gain": [1],
            "wavelength": [0],
            "cam_index": 0,
            "camera": "None",
        }

    @abc.abstractmethod
    def __getitem__(self, it):
        pass

    @abc.abstractmethod
    def __iter__(self):
        pass

    @abc.abstractmethod
    def __len__(self) -> int:
        return self.n_frames

    def close(self):
        """Release the file handle(s) the movie holds. A no-op by default."""
        pass

    @abc.abstractmethod
    def get_frame(self, index: int) -> lib.IntArray2D:
        """Load one frame of the movie.

        Parameters
        ----------
        index : int
            Frame index.

        Returns
        -------
        frame : lib.IntArray2D
            ``(height, width)`` raw camera counts.
        """
        pass

    @abc.abstractmethod
    def tofile(self, file_handle, byte_order=None):
        """Write the whole movie to an open file as raw binary.

        Parameters
        ----------
        file_handle : file object
            Destination, opened in binary write mode.
        byte_order : str, optional
            Byte order to write in (``"<"`` or ``">"``). None writes the
            frames as they are read, in the native byte order. Default
            None.
        """
        pass

    @property
    @abc.abstractmethod
    def dtype(self):
        """The dtype of the frames this movie yields."""
        return "u16"


class ND2Movie(AbstractPicassoMovie):
    """Subclass of the AbstractPicassoMovie to implement reading Nikon
    nd2 files.

    This class implements a version which uses only ``nd2``."""

    def __init__(self, path: str, verbose: bool = False, channel: int = 0):
        super().__init__()
        if verbose:
            print("Reading info from {}".format(path))
        self.path = os.path.abspath(path)
        self.nd2file = nd2.ND2File(path)
        self.dask = self.nd2file.to_dask()
        self.sizes = self.nd2file.sizes

        self._validate_nd2_dimensions()
        self._resolve_nd2_channels(channel)

        # Pixel access only needs the dimensions checked above; parsing
        # the (often vendor-specific) metadata may still fail. Keep that
        # failure recoverable so the movie can be loaded with manually
        # entered metadata (info() then returns None).
        try:
            self.meta = self.get_metadata(self.nd2file)
        except Exception as error:
            _log.warning(
                "The metadata of %s could not be read (%s); the movie can "
                "be loaded with metadata entered by hand.",
                path,
                error,
            )
            self.meta = None
        self._shape = (
            self.nd2file.sizes[self.frame_axis],
            self.nd2file.sizes["Y"],
            self.nd2file.sizes["X"],
        )

    def _validate_nd2_dimensions(self):
        """Check required dimensions and set self.frame_axis.

        Raises
        ------
        KeyError
            If a required dimension is missing or an unsupported extra
            dimension is present.
        """
        for dim in ["Y", "X"]:  # always required
            if dim not in self.nd2file.sizes.keys():
                raise KeyError(
                    "Required dimension {:s} not in file {:s}".format(
                        dim, self.path
                    )
                )
        # Movies are indexed along T. Files without a time axis (e.g. z
        # stacks) are read along Z instead, treating each slice as a
        # frame.
        if "T" in self.nd2file.sizes:
            self.frame_axis = "T"
        elif "Z" in self.nd2file.sizes:
            self.frame_axis = "Z"
        else:
            raise KeyError(
                "Neither dimension T nor Z in file {:s}".format(self.path)
            )
        # Allow an optional channel (C) axis; reject any other extra
        # dimension (e.g. the unused one of T/Z, or P), as before.
        allowed_dims = {self.frame_axis, "Y", "X", "C"}
        extra_dims = set(self.nd2file.sizes.keys()) - allowed_dims
        if extra_dims:
            raise KeyError(
                "File {:s} has unsupported dimensions {:s}; only T (or Z), "
                "Y, X and C are supported.".format(
                    self.path, str(sorted(extra_dims))
                )
            )

    def _resolve_nd2_channels(self, channel: int):
        """Set n_channels, the selected channel and channel names.

        Single-channel files default to channel 0, so their behavior
        is unchanged.
        """
        self.n_channels = int(self.nd2file.sizes.get("C", 1))
        self._channel = channel if 0 <= channel < self.n_channels else 0
        self.channels = [f"Channel {i}" for i in range(self.n_channels)]
        try:
            names = [c.channel.name for c in self.nd2file.metadata.channels]
            if len(names) == self.n_channels and all(names):
                self.channels = [str(n) for n in names]
        except Exception as error:
            _log.debug("Channel names of %s not read: %s", self.path, error)

    def info(self) -> dict:
        if self.meta is None:
            return None
        info = dict(self.meta)
        info["Channel"] = self.channels[self._channel]
        return info

    def get_metadata(self, nd2file: nd2.ND2File) -> dict:
        """Bring the file metadata in a readable form, and preprocesses
        it for easier downstream use.

        Parameters
        ----------
        nd2file : nd2.ND2File
            Object holding the image incl metadata.

        Returns
        -------
        info : dict
            Metadata.
        """
        info = {
            # "Byte Order": self._tif_byte_order,
            "File": self.path,
            "Height": nd2file.sizes["Y"],
            "Width": nd2file.sizes["X"],
            "Data Type": nd2file.dtype.name,
            "Frames": nd2file.sizes[self.frame_axis],
        }
        info["Acquisition Comments"] = ""

        mm_info = self.metadata_to_dict(nd2file)
        camera_name = str(
            mm_info.get("description", {})
            .get("Metadata", {})
            .get("Camera Name", "None")
        )
        info["Camera"] = camera_name

        # simulate micro manager camera data for loading config values
        # see picasso/gui/localize:680ff
        # put into camera config
        # 'Sensitivity Categories': ['PixelReadoutRate', 'ReadoutMode']
        # 'Sensitivity':
        #     '540 MHz':
        #         'Rolling Shutter at 16-bit': sensitivityvalue
        # 'Channel Device':
        #     'Name': 'Filter'
        #     'Emission Wavelengths':
        #         '2 (560)': 560
        readout_rate = str(
            mm_info.get("description", {})
            .get("Metadata", {})
            .get("Camera Settings", {})
            .get("Readout Rate", "None")
        )
        readout_mode = str(
            mm_info.get("description", {})
            .get("Metadata", {})
            .get("Camera Settings", {})
            .get("Readout Mode", "None")
        )
        conversion_gain = str(
            mm_info.get("description", {})
            .get("Metadata", {})
            .get("Camera Settings", {})
            .get("Conversion Gain", "None")
        )
        filter = str(
            mm_info.get("description", {})
            .get("Metadata", {})
            .get("Camera Settings", {})
            .get("Microscope Settings", {})
            .get("Nikon Ti2, FilterChanger(Turret-Lo)", "None")
        )

        sensitivity_category = "PixelReadoutRate"
        sensitivity_category2 = "Sensitivity/DynamicRange"
        info["Micro-Manager Metadata"] = {
            camera_name + "-" + sensitivity_category: readout_rate,
            camera_name + "-" + sensitivity_category2: (
                readout_mode + " " + conversion_gain
            ),
            "Filter": filter,
        }
        info["Picasso Metadata"] = {
            "Camera": camera_name,
            "PixelReadoutRate": readout_rate,
            "ReadoutMode": readout_mode,
            "ConversionGain": conversion_gain,
            "Filter": filter,
        }
        info["nd2 Metadata"] = mm_info

        return info

    def metadata_to_dict(self, nd2file: nd2.ND2File) -> dict:
        """Extract all types of metadata in the file and returns it in
        a dict.

        Parameters
        ----------
        nd2file : nd2.ND2File
            Object holding the image incl metadata.

        Returns
        -------
        mmmeta : dict
            Metadata.
        """
        mmmeta = {}

        text_info = nd2file.text_info
        try:
            mmmeta["capturing"] = self.nikontext_to_dict(
                text_info["capturing"]
            )
        except Exception as error:
            _log.debug("ND2 text info 'capturing' not read: %s", error)
        try:
            mmmeta["AcquisitionDate"] = text_info["date"]
        except Exception as error:
            _log.debug("ND2 text info 'date' not read: %s", error)
        try:
            mmmeta["description"] = self.nikontext_to_dict(
                text_info["description"]
            )
        except Exception as error:
            _log.debug("ND2 text info 'description' not read: %s", error)
        try:
            mmmeta["optics"] = self.nikontext_to_dict(text_info["optics"])
        except Exception as error:
            _log.debug("ND2 text info 'optics' not read: %s", error)

        mmmeta["custom_data"] = nd2file.custom_data
        mmmeta["attributes"] = nd2file.attributes._asdict()
        mmmeta["metadata"] = self.nd2metadata_to_dict(nd2file.metadata)

        return mmmeta

    @classmethod
    def nikontext_to_dict(cls, text: str) -> dict:
        """Some kinds of Nikon metadata are described with text, using
        newlines and colons. This function restructures the text into
        a dict.

        Parameters
        ----------
        text : str
            Nikon-style metadata description text.

        Returns
        -------
        out : dict
            Restructured text.
        """
        out = {}
        curr_keys = []
        for i, item in enumerate(text.split("\r\n")):
            itparts = item.split(":")
            itparts = [it.strip() for it in itparts if it.strip() != ""]
            if len(itparts) == 1:
                curr_keys.append(itparts[0])
                cls.set_nested_dict_entry(out, curr_keys, {})
            elif len(itparts) == 2:
                cls.set_nested_dict_entry(
                    out, curr_keys + [itparts[0]], itparts[1]
                )
            elif len(itparts) == 3:
                curr_keys.append(itparts[0])
                cls.set_nested_dict_entry(out, curr_keys, {})
                cls.set_nested_dict_entry(
                    out, curr_keys + [itparts[1]], itparts[2]
                )
            elif len(itparts) > 3:
                curr_keys.append(itparts[0])
                cls.set_nested_dict_entry(out, curr_keys, {})
                cls.set_nested_dict_entry(out, curr_keys + [itparts[1]], item)
                # raise KeyError(
                #     'Cannot parse three or more colons between newlines: ' +
                #     item)
        return out

    @classmethod
    def nd2metadata_to_dict(cls, meta: dict) -> dict:
        """Restructure the nd2 package's 'metadata' field into a dict.

        The dict can be used independently of the nd2 package, see
        https://github.com/tlambert03/nd2/blob/main/src/nd2/structures.py

        Parameters
        ----------
        meta : nd2 metadata structure
            The 'metadata' part of nd2 metadata.

        Returns
        -------
        out : dict
            The content as a dict.
        """
        out = {}
        out["contents"] = meta.contents.__dict__
        chans = [{}] * len(meta.channels)
        for i, chan in enumerate(meta.channels):
            chans[i] = chan.__dict__
            metachan = chan.__dict__["channel"].__dict__
            chans[i]["channel"] = {}
            for k, v in metachan.items():
                chans[i]["channel"][str(k)] = str(v)
            chans[i]["loops"] = chan.__dict__["loops"].__dict__
            chans[i]["microscope"] = chan.__dict__["microscope"].__dict__
            chans[i]["volume"] = chan.__dict__["volume"].__dict__
            axints = chans[i]["volume"]["axesInterpretation"]
            chans[i]["volume"]["axesInterpretation"] = [None] * len(axints)
            for j, axes_inter in enumerate(axints):
                chans[i]["volume"]["axesInterpretation"][j] = axes_inter
        out["channels"] = chans
        return out

    @classmethod
    def set_nested_dict_entry(cls, dict: dict, keys: list, val: any) -> None:
        """Set a value (deep) in a nested dict.

        Parameters
        ----------
        dict : dict
            The nested dict.
        keys : list
            The keys leading to the entry to set.
        val : anything
            The value to set.
        """
        currlvl = dict
        for i, key in enumerate(keys[:-1]):
            try:
                currlvl = currlvl[key]
            except KeyError:
                currlvl[key] = {}
                currlvl = currlvl[key]
        currlvl[keys[-1]] = val

    def __enter__(self) -> ND2Movie:
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __getitem__(self, it: int) -> lib.IntArray2D:
        return self.get_frame(it)

    def __iter__(self):
        for i in range(self.sizes[self.frame_axis]):
            yield self[i]

    def __len__(self):
        return self.sizes[self.frame_axis]

    @property
    def shape(self) -> tuple[int, int, int]:
        """``(n_frames, height, width)`` of the movie."""
        return self._shape

    def close(self):
        self.nd2file.close()

    def get_frame(self, index: int) -> lib.IntArray2D:
        """Load one frame of the movie at the selected channel.

        Parameters
        ----------
        index : int
            The frame index to retrieve.

        Returns
        -------
        frame : lib.IntArray2D
            2D array representing the image data of the frame
        """
        # Index the dask array along each axis in its native order. For a
        # plain (T, Y, X) file this reduces to ``self.dask[index]``.
        selection = []
        for dim in self.sizes:
            if dim == self.frame_axis:
                selection.append(index)
            elif dim == "C":
                selection.append(self._channel)
            else:  # Y, X
                selection.append(slice(None))
        return np.squeeze(self.dask[tuple(selection)].compute())

    def tofile(self, file_handle, byte_order=None):
        raise NotImplementedError("Cannot write .nd2 file.")

    def camera_parameters(self, config):  # noqa: C901
        """Get the camera specific parameters.

        These are the gain and the emission wavelength. They
        depend on camera settings (as described in metadata)
        but the values themselves are given in the config.yaml file.
        Each filetype (nd2, ome-tiff, ..) has their own structure of metadata,
        which needs to be matched in the config.yaml description, as detailed
        in the specific child classes.

        The config file for the corresponding camera should look like this::

          Zyla 4.2:
            Pixelsize: 130
            Baseline: 100
            Sensitivity Categories:
              - PixelReadoutRate
              - ReadoutMode
            Sensitivity:
              540 MHz:
                Rolling Shutter at 16-bit: 7.18
              200 MHz:
                Rolling Shutter at 16-bit: 0.45
            Filter Wavelengths:
                1-R640: 700
                2-G561: 595
                3-B489: 525

        Parameters
        ----------
        config : dict
            Description of camera parameters (for all possible
            settings).

        Returns
        -------
        parameters : dict
            Keys: gain, wavelength, cam_index, camera. Values are
            lists.
        """
        parameters = {}
        # None if the metadata could not be read (entered by hand)
        info = self.meta or {}

        if "Cameras" not in config or "Camera" not in info:
            raise KeyError("'camera' key not found in metadata or config.")

        cameras = config["Cameras"]
        camera = info["Camera"]

        if camera not in cameras:
            raise KeyError("camera from metadata not found in config.")

        index = sorted(list(cameras.keys())).index(camera)
        parameters["cam_index"] = index
        parameters["camera"] = camera

        if "Picasso Metadata" not in info:
            _log.warning(
                "The metadata of %s do not hold the camera settings that "
                "select the parameters of the camera %r in the camera "
                "configuration; gain 1 is used.",
                self.path,
                camera,
            )
            return {"gain": [1], "wavelength": [0], "cam_index": 0}

        pm_info = info["Picasso Metadata"]
        # mm_info = info["nd2 Metadata"]
        cam_config = config["Cameras"][camera]
        if "Gain Property Name" in cam_config:
            raise NotImplementedError(
                "Extracting Gain from nd2 files is not implemented yet."
            )
        if "gain" not in parameters.keys():
            parameters["gain"] = [1]

        parameters["Sensitivity"] = {}
        if "Sensitivity Categories" in cam_config:
            categories = cam_config["Sensitivity Categories"]
            for _, category in enumerate(categories):
                parameters["Sensitivity"][category] = pm_info[category]
        if "Filter Wavelengths" in cam_config:
            channel = pm_info.get("Filter")
            channels = cam_config["Filter Wavelengths"]
            if channel in channels:
                parameters["wavelength"] = [str(channels[channel])]
        if "wavelength" not in parameters.keys():
            parameters["wavelength"] = [0]
        return parameters

    @property
    def dtype(self):
        return np.dtype(self.meta["Data Type"])


class _MultiDimMovie(AbstractPicassoMovie):
    """Shared base for vendor formats (Zeiss .czi, Leica .lif, PicoQuant
    .ptu) that store a multi-dimensional image which Picasso reduces to a
    single-channel ``(T, Y, X)`` movie.

    Subclasses open the file in ``__init__``, populate ``n_frames``,
    ``height``, ``width`` and ``_dtype``, call :meth:`_select_channel` to
    pick the channel, and implement :meth:`_read_plane` (return the 2D
    image of one time point at the selected channel) and :meth:`info`.
    The array-like interface, channel selection and frame validation are
    provided here. Mirrors the channel-prompt behavior of ``load_ims``.
    """

    def __init__(self):
        super().__init__()
        self.path = None
        self.n_frames = 0
        self.height = 0
        self.width = 0
        self._dtype = np.dtype("uint16")
        self.channels = ["Channel 0"]
        self._channel = 0

    def _select_channel(
        self,
        channels: list[str],
        prompt_info: Callable[[list[str]], str] | None,
        channel: int | None = None,
    ) -> None:
        """Store the available channels and pick one.

        When ``channel`` is given (an index), it is pinned directly and no
        prompt is shown - used to load every channel as an independent
        movie (see ``load_czi_all`` / ``load_lif_all``). Otherwise defaults
        to the first channel when there is only one or when no prompt is
        supplied (e.g. command-line batch processing), matching
        ``load_ims``.
        """
        self.channels = list(channels) if channels else ["Channel 0"]
        if channel is not None:
            self._channel = channel if 0 <= channel < len(self.channels) else 0
        elif len(self.channels) > 1 and prompt_info is not None:
            choice = prompt_info(self.channels)
            if choice in self.channels:
                self._channel = self.channels.index(choice)
            else:
                self._channel = 0
        else:
            self._channel = 0

    def _read_plane(self, index: int) -> np.ndarray:
        """Return the raw 2D image of time point ``index`` at the selected
        channel. Implemented by subclasses."""
        raise NotImplementedError

    def get_frame(self, index: int) -> lib.IntArray2D:
        """Load one frame of the movie as a 2D array."""
        if index < 0:
            index += self.n_frames
        frame = np.squeeze(np.asarray(self._read_plane(index)))
        if frame.ndim != 2:
            raise ValueError(
                f"Expected a 2D frame from {self.path}, got shape "
                f"{frame.shape}. Multi-sample/RGB frames are not supported."
            )
        return frame

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __getitem__(self, it):
        if isinstance(it, slice):
            return np.stack(
                [self.get_frame(i) for i in range(*it.indices(self.n_frames))]
            )
        return self.get_frame(it)

    def __iter__(self):
        for i in range(self.n_frames):
            yield self.get_frame(i)

    def __len__(self) -> int:
        return self.n_frames

    @property
    def shape(self) -> tuple[int, int, int]:
        """``(n_frames, height, width)`` of the movie."""
        return (self.n_frames, self.height, self.width)

    @property
    def dtype(self):
        return np.dtype(self._dtype)

    def camera_parameters(self, config: dict) -> dict:
        """No camera-specific calibration is derived from .czi/.lif
        metadata yet; return neutral defaults so localization proceeds with
        the parameters set in the GUI."""
        return {
            "gain": [1],
            "wavelength": [0],
            "cam_index": 0,
            "camera": "None",
        }

    def tofile(self, file_handle, byte_order=None):
        raise NotImplementedError(
            f"Writing {type(self).__name__} data to a raw file is not "
            "supported."
        )

    def close(self):
        pass


class CZIMovie(_MultiDimMovie):
    """Read Zeiss CZI movies via the optional ``czifile`` library,
    presenting a single channel as a ``(T, Y, X)`` movie."""

    def __init__(
        self,
        path: str,
        prompt_info: Callable[[list[str]], str] | None = None,
        channel: int | None = None,
    ):
        super().__init__()
        self.path = os.path.abspath(path)
        self._czi = czifile.CziFile(path)
        # A scene is a dimension-aware CziImage. Single-scene files (the
        # SMLM norm) expose one; fall back to a view over all subblocks.
        scenes = self._czi.scenes
        if scenes:
            self._image = next(iter(scenes.values()))
        else:
            self._image = czifile.CziImage(
                self._czi, self._czi.subblock_directory
            )
        self.sizes = dict(self._image.sizes)
        if "Y" not in self.sizes or "X" not in self.sizes:
            self._czi.close()
            raise ValueError(
                f"CZI file {self.path} has no Y/X image axes; cannot read "
                "it as a movie."
            )
        self.height = int(self.sizes["Y"])
        self.width = int(self.sizes["X"])
        self.n_frames = int(self.sizes.get("T", 1))
        self._dtype = np.dtype(self._image.dtype)
        self._mpp = self._image.mpp  # (mpp-x, mpp-y) in micrometer or None

        n_channels = int(self.sizes.get("C", 1))
        channels = [f"Channel {i}" for i in range(n_channels)]
        try:
            names = list(self._image.channels.keys())
            if len(names) == n_channels:
                channels = [str(n) for n in names]
        except Exception as error:
            _log.debug("Channel names of %s not read: %s", path, error)
        self._select_channel(channels, prompt_info, channel)

    def _read_plane(self, index: int) -> np.ndarray:
        # Pin every non-spatial axis to a single coordinate so asarray
        # returns one Y/X plane.
        selection = {}
        for dim in self.sizes:
            if dim in ("Y", "X"):
                continue
            elif dim == "T":
                selection[dim] = index
            elif dim == "C":
                selection[dim] = self._channel
            else:
                selection[dim] = 0
        return self._image(**selection).asarray()

    def info(self) -> dict:
        info = {
            "File": self.path,
            "Height": self.height,
            "Width": self.width,
            "Frames": self.n_frames,
            "Data Type": self._dtype.name,
            "Channel": self.channels[self._channel],
            "Generated by": "Picasso Localize (CZI)",
        }
        if self._mpp and self._mpp[0]:
            info["Pixelsize"] = round(float(self._mpp[0]) * 1000, 3)
        try:
            info["CZI Metadata"] = _yaml_safe(self._image.attrs)
        except Exception as error:
            _log.warning(
                "The CZI metadata of %s could not be read (%s) and are "
                "left out of the metadata.",
                self.path,
                error,
            )
        return info

    def close(self):
        try:
            self._czi.close()
        except Exception:
            pass


class LIFMovie(_MultiDimMovie):
    """Read Leica LIF movies via the optional ``liffile`` library,
    presenting a single channel of one image series as a ``(T, Y, X)``
    movie."""

    def __init__(
        self,
        path: str,
        prompt_info: Callable[[list[str]], str] | None = None,
        channel: int | None = None,
    ):
        super().__init__()
        self.path = os.path.abspath(path)
        self._lif = liffile.LifFile(path)
        images = list(self._lif.images)
        if not images:
            self._lif.close()
            raise ValueError(f"LIF file {self.path} contains no images.")
        # A LIF file can hold several acquisitions; use the one with the
        # most time points (the actual movie).
        self._image = max(
            images, key=lambda im: (int(im.sizes.get("T", 1)), int(im.size))
        )
        self.image_name = self._image.name
        self.sizes = dict(self._image.sizes)
        if "Y" not in self.sizes or "X" not in self.sizes:
            self._lif.close()
            raise ValueError(
                f"LIF image '{self.image_name}' in {self.path} has no Y/X "
                "axes; cannot read it as a movie."
            )
        self.height = int(self.sizes["Y"])
        self.width = int(self.sizes["X"])
        self.n_frames = int(self.sizes.get("T", 1))
        self._dtype = np.dtype(self._image.dtype)
        # Outer (non-frame) dimensions to index when reading one plane. The
        # frame itself is the innermost Y/X (plus optional S for RGB), so those
        # are excluded here. Derive from ``sizes`` rather than ``frames.dims``
        # for compatibility with older ``liffile`` versions that lack the
        # ``frames`` accessor.
        self._outer_dims = tuple(
            d for d in self.sizes if d not in ("Y", "X", "S")
        )

        n_channels = int(self.sizes.get("C", 1))
        channels = [f"Channel {i}" for i in range(n_channels)]
        try:
            names = self._image.coords.get("C")
            if names is not None and len(names) == n_channels:
                channels = [str(n) for n in list(names)]
        except Exception as error:
            _log.debug("Channel names of %s not read: %s", path, error)
        self._select_channel(channels, prompt_info, channel)

    def _read_plane(self, index: int) -> np.ndarray:
        indices = {}
        for dim in self._outer_dims:
            if dim == "T":
                indices[dim] = index
            elif dim == "C":
                indices[dim] = self._channel
            else:
                indices[dim] = 0
        return self._image.frame(**indices)

    def info(self) -> dict:
        info = {
            "File": self.path,
            "Height": self.height,
            "Width": self.width,
            "Frames": self.n_frames,
            "Data Type": self._dtype.name,
            "Channel": self.channels[self._channel],
            "Image": self.image_name,
            "Generated by": "Picasso Localize (LIF)",
        }
        pixelsize = self._pixelsize_nm()
        if pixelsize is not None:
            info["Pixelsize"] = pixelsize
        try:
            info["LIF Metadata"] = _yaml_safe(self._image.attrs)
        except Exception as error:
            _log.warning(
                "The LIF metadata of %s could not be read (%s) and are "
                "left out of the metadata.",
                self.path,
                error,
            )
        return info

    def _pixelsize_nm(self) -> float | None:
        """Best-effort pixel size in nm from the X coordinate spacing.

        liffile stores physical coordinates in meters; only return a value
        when it is physically plausible to avoid auto-filling the GUI with
        garbage."""
        try:
            xs = self._image.coords.get("X")
            if xs is None or len(xs) < 2:
                return None
            spacing_nm = abs(float(xs[1]) - float(xs[0])) * 1e9
            if 1.0 <= spacing_nm <= 100000.0:
                return round(spacing_nm, 3)
        except Exception as error:
            _log.debug("Pixel size of %s not read: %s", self.path, error)
        return None

    def close(self):
        try:
            self._lif.close()
        except Exception:
            pass


# Header tags of a PTU file kept in the movie metadata ("PTU Metadata"):
# acquisition software, hardware, timing, scan geometry and optics. Long
# vendor blocks (e.g. Luminosa's XML device settings) are left out.
_PTU_METADATA_TAGS = (
    "File_GUID",
    "File_CreatingTime",
    "File_Comment",
    "CreatorSW_Name",
    "CreatorSW_Version",
    "HW_Type",
    "Measurement_Mode",
    "Measurement_SubMode",
    "TTResultFormat_TTTRRecType",
    "TTResult_SyncRate",
    "MeasDesc_Resolution",
    "MeasDesc_GlobalResolution",
    "MeasDesc_BinningFactor",
    "MeasDesc_AcquisitionTime",
    "ImgHdr_PixX",
    "ImgHdr_PixY",
    "ImgHdr_PixResol",
    "ImgHdr_TimePerPixel",
    "ImgHdr_BiDirect",
    "ImgHdr_ObjectiveName",
    "LaserName",
    "LaserWL",
    "Detector",
    "DetectorInUse",
    "Chromophore",
    "AnaChName",
)


class PTUMovie(_MultiDimMovie):
    """Read PicoQuant PTU confocal image scans via the optional
    ``ptufile`` library, presenting the photons of one detector as a
    ``(T, Y, X)`` movie.

    A PTU file stores every detected photon (time-correlated single
    photon counting, T3 mode) with its arrival time, its detector and
    its microtime, the delay after the excitation pulse. ``ptufile``
    assigns the photons of each scan line to pixels with the pixel dwell
    time of the file header, the convention of PicoQuant's software;
    photons detected during the scanner's retrace are left out, as are
    incomplete first and last scan frames. A pixel value is the number of
    photons detected in that pixel, integrated over the microtime, so the
    frames need no camera conversion: the metadata carry
    ``"Photon Counting": True`` (baseline 0, sensitivity 1, no EM gain).

    Confocal scan frames are often too dim to localize one by one, so
    ``frame_sum_window`` consecutive scan frames can be summed into one
    frame, a new sum starting every ``frame_sum_stride`` scan frames
    (default: the window, i.e., sums that do not overlap and use every
    photon once; a stride of 1 gives a sliding window). Frame ``k`` is the
    sum of scan frames ``k * stride`` to ``k * stride + window - 1``; scan
    frames at the end that do not fill a whole window are left out.

    Microtime gates (``microtime_gates``, ``(start, end)`` in ns after
    the sync pulse) select the photons by their microtime, e.g., one gate
    per laser of pulsed interleaved excitation (PIE); a gated frame counts
    only the photons within its gate.

    Only T3 image scans are supported (not point or line scans, z-stacks
    or T2 data). Each detector that recorded photons is one channel, or,
    with microtime gates, each detector and gate (detector by detector,
    named e.g. ``"Detector 1 gate 2"``).

    The microtimes stay available for fluorescence-lifetime analyses
    such as FL-PAINT through ``_microtime_histograms``, private until
    such an analysis is part of Picasso; Localize's lifetime display uses
    ``_delay_sums``.
    """

    # frames are decoded into arrays once, so reading them is thread-safe
    supports_concurrent_reads = True
    # Decoded frames are held in memory up to this fraction of the
    # available memory; larger movies go to a temporary memory-mapped file
    # (removed by ptufile once it is no longer used).
    MEMORY_FRACTION = 0.25

    def __init__(
        self,
        path: str,
        prompt_info: Callable[[list[str]], str] | None = None,
        channel: int | None = None,
        *,
        frame_sum_window: int = 1,
        frame_sum_stride: int | None = None,
        microtime_gates: Sequence[tuple[float, float]] | None = None,
    ):
        super().__init__()
        window, stride = _frame_sum_parameters(
            frame_sum_window, frame_sum_stride
        )
        gates = _microtime_gate_parameters(microtime_gates)
        self.path = os.path.abspath(path)
        self.frame_sum_window = window
        self.frame_sum_stride = stride
        # ptufile's file access is not thread-safe
        self._lock = threading.Lock()
        self._ptu = self._open(path)
        try:
            specs = self._channel_specs(self._ptu, path, gates)
            self._select_channel(
                [name for name, *_ in specs], prompt_info, channel
            )
            _, self._detector, self.microtime_gate = specs[self._channel]
            self._microtime_range = self._gate_bins(self.microtime_gate)
            n_scan, height, width = (int(_) for _ in self._ptu.shape[:3])
            if n_scan < window:
                raise ValueError(
                    f"{self.path} has {n_scan} complete scan frame(s), "
                    f"fewer than the {window} to be summed into one frame."
                )
            self.scan_frames = n_scan
            self.height = height
            self.width = width
            self.n_frames = (n_scan - window) // stride + 1
            if stride == window:
                # sums that do not overlap: ptufile bins the frames itself
                self._dtype = np.dtype(np.uint16 if window == 1 else np.uint32)
                self._frames = self._decode(
                    slice(0, self.n_frames * window, window), self._dtype
                )
                self._scan = None
            else:
                # overlapping sums are added up from the scan frames
                self._dtype = np.dtype(np.uint32)
                self._scan = self._decode(slice(None), np.dtype(np.uint16))
                self._frames = None
        except Exception:
            self._ptu.close()
            raise

    @staticmethod
    def _open(path: str) -> "ptufile.PtuFile":
        """Open ``path`` with ptufile and check that it is a T3 image
        scan. Channels are not trimmed, so a channel index is the
        detector's index; empty trailing microtime bins are."""
        ptu = ptufile.PtuFile(path, trimdims="TH")
        try:
            dims = tuple(ptu.dims)
            if not (ptu.is_t3 and ptu.is_image) or dims != (
                "T",
                "Y",
                "X",
                "C",
                "H",
            ):
                raise ValueError(
                    f"{os.path.abspath(path)} is not a PicoQuant T3 image "
                    f"scan (dimensions {dims}); Picasso reads .ptu files "
                    "of confocal image scans only, not point or line "
                    "scans, z-stacks or T2 data."
                )
        except Exception:
            ptu.close()
            raise
        return ptu

    @staticmethod
    def _active_detectors(ptu: "ptufile.PtuFile", path: str) -> tuple:
        """Indices of the detectors (TCSPC input channels) with photons."""
        detectors = tuple(int(_) for _ in ptu.active_channels)
        if not detectors:
            raise ValueError(f"{os.path.abspath(path)} contains no photons.")
        return detectors

    @classmethod
    def _channel_specs(
        cls,
        ptu: "ptufile.PtuFile",
        path: str,
        gates: list[tuple[float, float]],
    ) -> list[tuple[str, int, tuple[float, float] | None]]:
        """``(name, detector, gate)`` of every channel: one per detector
        with photons, or per detector and gate, detector by detector."""
        detectors = cls._active_detectors(ptu, path)
        if not gates:
            return [(f"Detector {d + 1}", d, None) for d in detectors]
        return [
            (f"Detector {d + 1} gate {g + 1}", d, gate)
            for d in detectors
            for g, gate in enumerate(gates)
        ]

    @classmethod
    def channel_names(
        cls,
        path: str,
        microtime_gates: Sequence[tuple[float, float]] | None = None,
    ) -> list[str]:
        """Names of the channels of a PTU file (detectors with photons,
        or detectors x microtime gates), without decoding its frames."""
        gates = _microtime_gate_parameters(microtime_gates)
        ptu = cls._open(path)
        try:
            return [name for name, *_ in cls._channel_specs(ptu, path, gates)]
        finally:
            ptu.close()

    def _gate_bins(self, gate: tuple[float, float] | None) -> tuple[int, int]:
        """The microtime bins ``[lo, hi)`` of ``gate`` (ns), or all bins
        without a gate. Bin edges are rounded to the nearest TCSPC bin."""
        n_bins = self._number_bins
        if gate is None:
            return 0, n_bins
        width_ns = self._tcspc_resolution * 1e9
        lo = max(0, int(round(gate[0] / width_ns)))
        hi = min(n_bins, int(round(gate[1] / width_ns)))
        if lo >= hi:
            raise ValueError(
                f"The microtime gate {gate[0]:g}-{gate[1]:g} ns holds no "
                f"photons of {self.path}: they arrive within 0-"
                f"{n_bins * width_ns:.3g} ns after the sync pulse."
            )
        return lo, hi

    def _decode(self, frames: slice, dtype: np.dtype) -> np.ndarray:
        """Decode the photon counts of the selected detector, integrated
        over the microtime, for the scan frames in ``frames`` (a slice
        whose step sums that many frames) into a read-only
        ``(T, Y, X)`` array."""
        first, last, step = frames.indices(self.scan_frames)
        n = -(-(last - first) // step)  # one frame per (started) step
        nbytes = n * self.height * self.width * np.dtype(dtype).itemsize
        out = None
        try:
            import psutil

            if (
                nbytes
                > self.MEMORY_FRACTION * psutil.virtual_memory().available
            ):
                out = "memmap"
        except Exception as error:  # noqa: BLE001 - keep in memory
            _log.debug("Available memory not read: %s", error)
        with self._lock:
            if self.microtime_gate is None:
                data = self._ptu.decode_image(
                    (frames, Ellipsis),
                    channel=self._detector,
                    dtime=-1,
                    dtype=dtype,
                    out=out,
                )
            else:
                # one microtime bin as wide as the gate holds its photons
                lo, hi = self._microtime_range
                data = self._ptu.decode_image(
                    (
                        frames,
                        slice(None),
                        slice(None),
                        self._detector,
                        slice(lo, hi, hi - lo),
                    ),
                    dtype=dtype,
                    out=out,
                )
        data = data[:, :, :, 0, 0]
        data.flags.writeable = False
        return data

    def _read_plane(self, index: int) -> np.ndarray:
        if not 0 <= index < self.n_frames:
            raise IndexError(
                f"Frame {index} is out of range for a movie with "
                f"{self.n_frames} frames."
            )
        if self._scan is None:
            return self._frames[index]
        start = index * self.frame_sum_stride
        return self._scan[start : start + self.frame_sum_window].sum(
            axis=0, dtype=np.uint32
        )

    def info(self) -> dict:
        tags = self._ptu.tags
        info = {
            "File": self.path,
            "Height": self.height,
            "Width": self.width,
            "Frames": self.n_frames,
            "Data Type": self._dtype.name,
            "Channel": self.channels[self._channel],
            "Generated by": "Picasso Localize (PTU)",
            "Photon Counting": True,
            "Frame Sum Window": self.frame_sum_window,
            "Frame Sum Stride": self.frame_sum_stride,
            "Scan Frames": self.scan_frames,
        }
        if self.microtime_gate is not None:
            info["Microtime Gate (ns)"] = list(self.microtime_gate)
        resolution = tags.get("ImgHdr_PixResol")  # micrometer
        if isinstance(resolution, (int, float)) and resolution > 0:
            info["Pixelsize"] = round(float(resolution) * 1000, 3)
        info["PTU Metadata"] = _yaml_safe(
            {key: tags[key] for key in _PTU_METADATA_TAGS if key in tags}
        )
        return info

    @property
    def _tcspc_resolution(self) -> float:
        """Width of one microtime (TCSPC) bin in seconds."""
        return float(self._ptu.tcspc_resolution)

    @property
    def _number_bins(self) -> int:
        """Number of microtime (TCSPC) bins, up to the last occupied one."""
        return int(self._ptu.shape[-1])

    def _microtime_histograms(
        self,
        start: int,
        stop: int,
        *,
        roi: tuple[tuple[int, int], tuple[int, int]] | None = None,
        dtime_bin: int = 1,
        dtime_range: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """Microtime histograms of the photons in frames ``start`` to
        ``stop - 1``, per pixel.

        The extension point for fluorescence-lifetime analyses such as
        FL-PAINT: the histograms of a localization's box give its
        lifetime. Summing a histogram over its last axis gives the
        photon count of the frame, i.e., the frames are the histograms
        integrated over the microtime.

        Decoding reads the file from its start up to the last scan frame
        requested, and the result holds one histogram per pixel, so
        callers should request a block of frames at a time and reduce it
        to the boxes they need.

        Parameters
        ----------
        start, stop : int
            Frames of this movie (sums of scan frames, see the class
            docstring).
        roi : tuple of two tuples, optional
            ``((y_start, x_start), (y_end, x_end))`` in pixels, as in
            ``localize.identify_in_frame``. None (default) is the whole
            frame.
        dtime_bin : int, optional
            Number of microtime bins (of ``_tcspc_resolution``) merged
            into one histogram bin. Default 1.
        dtime_range : tuple of two ints, optional
            First and last-plus-one microtime bin included, e.g., the
            tail of the decay. It is restricted to the movie's microtime
            gate (``_microtime_range``), so that the histograms always add
            up to the frames. None (default) is the movie's microtime
            gate, i.e., all bins without one.

        Returns
        -------
        histograms : np.ndarray
            ``(stop - start, Y, X, B)`` uint32 photon counts per pixel
            and microtime bin.
        """
        if not 0 <= start < stop <= self.n_frames:
            raise IndexError(
                f"Frames {start} to {stop} are out of range for a movie "
                f"with {self.n_frames} frames."
            )
        if (
            isinstance(dtime_bin, bool)
            or int(dtime_bin) != dtime_bin
            or dtime_bin < 1
        ):
            raise ValueError(
                f"dtime_bin must be a positive integer, got {dtime_bin!r}."
            )
        window, stride = self.frame_sum_window, self.frame_sum_stride
        first = start * stride
        last = (stop - 1) * stride + window
        gate_lo, gate_hi = self._microtime_range
        lo, hi = (gate_lo, gate_hi) if dtime_range is None else dtime_range
        lo, hi = max(gate_lo, int(lo)), min(gate_hi, int(hi))
        if lo >= hi:
            raise ValueError(
                f"Empty microtime range {dtime_range!r} within the movie's "
                f"microtime bins {gate_lo}-{gate_hi}."
            )
        if roi is None:
            rows, cols = slice(None), slice(None)
        else:
            (y0, x0), (y1, x1) = roi
            rows, cols = slice(int(y0), int(y1)), slice(int(x0), int(x1))
        n = stop - start
        # sums that do not overlap (or a single one): ptufile bins the
        # scan frames itself, without decoding them one by one
        binned = stride == window or n == 1
        with self._lock:
            hist = self._ptu.decode_image(
                (
                    slice(first, last, window if binned else 1),
                    rows,
                    cols,
                    self._detector,
                    slice(lo, hi, int(dtime_bin)),
                ),
                dtype=np.uint32,
            )[:, :, :, 0, :]
        if binned:
            return hist
        cumulative = np.zeros((hist.shape[0] + 1,) + hist.shape[1:], np.uint32)
        np.cumsum(hist, axis=0, out=cumulative[1:])
        starts = np.arange(n) * stride
        return cumulative[starts + window] - cumulative[starts]

    def _decay(
        self,
        first: int = 0,
        last: int | None = None,
        *,
        dtime_bin: int = 1,
    ) -> np.ndarray:
        """Decay (microtime) histogram of every photon of the movie's
        detector detected during scan frames ``first`` to ``last - 1``
        (scan frames, not the summed frames of this movie), within its
        microtime gate (``_microtime_range``). Unlike the frames, it also
        counts the photons detected while the scanner returns to the start
        of a line: the decay of all the photons a detector saw.

        Scan frame ``i`` spans the records from the ``i``-th frame marker
        (the start of the file for 0) to the ``i + 1``-th; only the
        records up to the last frame needed are decoded.

        Parameters
        ----------
        first, last : int, optional
            Scan frames; ``last`` None (default) is the last scan frame.
        dtime_bin : int, optional
            Number of microtime bins merged into one histogram bin, the
            first starting at the start of the gate. Default 1.

        Returns
        -------
        decay : np.ndarray
            Photons per microtime bin (uint64).
        """
        last = (
            self.scan_frames if last is None else min(last, self.scan_frames)
        )
        if not 0 <= first < last:
            raise IndexError(
                f"Scan frames {first} to {last} are out of range for a "
                f"movie with {self.scan_frames} scan frames."
            )
        lo, hi = self._microtime_range
        with self._lock:
            ptu = self._ptu
            records = ptu.read_records(copy=False)
            frame_mask = ptu.frame_change_mask
            size = min(len(records), 1 << 20)
            while True:
                decoded = ptu.decode_records(records[:size])
                markers = np.flatnonzero(
                    (decoded["channel"] < 0)
                    & (decoded["marker"] & frame_mask != 0)
                )
                if len(markers) >= last or size == len(records):
                    break
                size = min(len(records), size * 4)
        begin = 0 if first == 0 else int(markers[first - 1])
        end = int(markers[last - 1]) + 1 if len(markers) >= last else size
        decoded = decoded[begin:end]
        dtime = decoded["dtime"][decoded["channel"] == self._detector]
        dtime = dtime.astype(np.int64)
        dtime = dtime[(dtime >= lo) & (dtime < hi)]
        n_bins = -(-(hi - lo) // int(dtime_bin))
        return np.bincount(
            (dtime - lo) // int(dtime_bin), minlength=n_bins
        ).astype(np.uint64)

    # upper limit of the per-pixel histograms decoded by ``_delay_sums``
    _DELAY_HISTOGRAM_BYTES = 64 * 2**20

    def _delay_sums(
        self, index: int, dtime_range: tuple[int, int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Photons of every pixel of frame ``index`` within a range of
        microtimes, and the sum of their delays after the start of the
        range, e.g., for a lifetime image: a pixel's mean photon delay is
        its delay sum divided by its photons.

        A photon's delay is the center of its microtime bin minus the
        start of the range. Bins are merged when the per-pixel histograms
        would take more than ``_DELAY_HISTOGRAM_BYTES``, and the delay is
        then the center of the merged bin.

        Parameters
        ----------
        index : int
            Frame of this movie.
        dtime_range : tuple of two ints
            First and last-plus-one microtime bin, restricted to the
            movie's microtime gate (``_microtime_range``).

        Returns
        -------
        photons : np.ndarray
            ``(Y, X)`` photons within the range (float64).
        delays : np.ndarray
            ``(Y, X)`` sums of their delays in ns (float64).
        """
        gate_lo, gate_hi = self._microtime_range
        lo, hi = (
            max(gate_lo, int(dtime_range[0])),
            min(gate_hi, int(dtime_range[1])),
        )
        if lo >= hi:
            raise ValueError(
                f"Empty microtime range {dtime_range!r} within the movie's "
                f"microtime bins {gate_lo}-{gate_hi}."
            )
        nbytes = self.height * self.width * (hi - lo) * 4
        merge = max(1, -(-nbytes // self._DELAY_HISTOGRAM_BYTES))
        hist = self._microtime_histograms(
            index, index + 1, dtime_bin=merge, dtime_range=(lo, hi)
        )[0]
        edges = np.minimum(lo + merge * np.arange(hist.shape[-1] + 1), hi)
        centers = (edges[:-1] + edges[1:]) / 2 - lo
        delays_ns = centers * self._tcspc_resolution * 1e9
        photons = hist.sum(axis=-1, dtype=np.float64)
        delays = np.tensordot(hist, delays_ns, axes=([-1], [0]))
        return photons, delays

    def close(self):
        try:
            self._ptu.close()
        except Exception:
            pass


def _ptu_decay_histograms(path: str) -> dict:
    """Decay (microtime) histograms of every detector of a PTU file with
    photons, e.g., to place microtime gates.

    Returns
    -------
    histograms : dict
        ``"names"`` (list of ``"Detector N"``), ``"counts"`` (one row of
        photons per microtime bin per detector) and ``"bin_ns"`` (the
        width of a bin in ns).
    """
    _require_ptufile()
    ptu = PTUMovie._open(path)
    try:
        detectors = PTUMovie._active_detectors(ptu, path)
        counts = np.asarray(ptu.decode_histogram(dtype=np.uint32))
        return {
            "names": [f"Detector {d + 1}" for d in detectors],
            "counts": counts[list(detectors)],
            "bin_ns": float(ptu.tcspc_resolution) * 1e9,
        }
    finally:
        ptu.close()


def _yaml_safe(obj):
    """Coerce arbitrary metadata into YAML/JSON-serializable builtins so it
    can be stored in the movie info dict (which gets written to
    ``_locs.yaml``)."""
    try:
        return json.loads(json.dumps(obj, default=str))
    except Exception as error:
        _log.debug("Metadata kept as text: %s", error)
        return str(obj)


def _mm_metadata_from_tifffile(tif: "tifffile.TiffFile") -> dict:
    """Translate MicroManager metadata from a ``tifffile.TiffFile`` into
    the fields Picasso stores in its info dictionary.

    Returns a dict that may contain ``"Micro-Manager Metadata"``,
    ``"Camera"`` and ``"Micro-Manager Acquisition Comments"``. Missing
    keys simply mean the corresponding metadata was not present (e.g. for
    a non-MicroManager TIFF). All parsing is wrapped defensively so that a
    malformed or absent block never raises."""
    out = {}
    out.update(_mm_per_image_metadata_from_tifffile(tif))
    out.update(_mm_acquisition_comments_from_tifffile(tif))
    return out


def _mm_per_image_metadata_from_tifffile(tif: "tifffile.TiffFile") -> dict:
    """Extract the per-image MicroManager metadata of a TIFF file.

    Reads tag 51123 on the first IFD into ``"Micro-Manager Metadata"``
    and ``"Camera"``.

    Parameters
    ----------
    tif : tifffile.TiffFile
        The opened TIFF file.

    Returns
    -------
    dict
        Empty if the tag is absent or malformed.
    """
    out = {}
    try:
        raw = None
        tag = tif.pages[0].tags.get(51123)
        if tag is not None:
            raw = tag.value
        if isinstance(raw, (bytes, bytearray)):
            # Strip null bytes which MM 1.4.22 appends, then JSON-decode.
            raw = bytes(raw).strip(b"\0").decode(errors="replace")
        if isinstance(raw, str):
            raw = json.loads(raw)
        if isinstance(raw, dict):
            # Flatten to ensure compatibility with MM 2.0, where every
            # value is nested as {"PropName": ..., "PropVal": ...}.
            mm_info = {}
            for key, val in raw.items():
                if key == "scopeDataKeys":
                    continue
                if isinstance(val, dict):
                    mm_info[key] = val.get("PropVal")
                else:
                    mm_info[key] = val
            out["Micro-Manager Metadata"] = mm_info
            out["Camera"] = mm_info.get("Camera", "None")
    except Exception as error:
        _log.warning(
            "The Micro-Manager metadata of %s could not be read (%s) and "
            "are left out of the metadata, so its camera is not known.",
            getattr(tif, "filename", "the TIFF file"),
            error,
        )
    return out


def _mm_acquisition_comments_from_tifffile(tif: "tifffile.TiffFile") -> dict:
    """Extract the file-level MicroManager acquisition comments.

    The comments are stored under ``"Micro-Manager Acquisition
    Comments"``. They live in the Comments/Summary block, which tifffile
    parses into ``micromanager_metadata``.

    Parameters
    ----------
    tif : tifffile.TiffFile
        The opened TIFF file.

    Returns
    -------
    dict
        Empty if the block is absent, malformed or empty.
    """
    out = {}
    try:
        mm_file = tif.micromanager_metadata or {}
        comments_block = mm_file.get("Comments")
        if isinstance(comments_block, dict):
            summary = comments_block.get("Summary")
            # key is left out if the comments is empty
            if isinstance(summary, str) and summary.strip():
                out["Micro-Manager Acquisition Comments"] = summary.split("\n")
    except Exception as error:
        _log.warning(
            "The Micro-Manager acquisition comments of %s could not be read "
            "(%s) and are left out of the metadata.",
            getattr(tif, "filename", "the TIFF file"),
            error,
        )
    return out


class _PerThreadFileHandles:
    """Per-thread binary file handles for offset-based frame reading.

    A single shared handle forces every concurrent reader to serialize on
    one file position (seek + read is stateful), so on network storage the
    per-frame round-trips cannot overlap. Giving each thread its own handle
    lets the OS / network stack keep several reads in flight at once, which
    hides per-frame latency.

    Users must call :meth:`_init_handles` in ``__init__`` (after ``self.path``
    is set) and :meth:`_close_handles` in ``close``

    To put it simply, this architecture allows for reading the movie from
    the network storage even if the access to the latter is interupted.
    """

    def _init_handles(self) -> None:
        self._local = threading.local()
        self._open_handles = []
        self._handles_lock = threading.Lock()

    def _handle(self):
        """Return this thread's private binary file handle, opening one on
        first use."""
        handle = getattr(self._local, "file", None)
        if handle is None:
            handle = open(self.path, "rb")
            self._local.file = handle
            with self._handles_lock:
                self._open_handles.append(handle)
        return handle

    def _drop_handle(self) -> None:
        """Discard this thread's handle so the next read opens a fresh one."""
        handle = getattr(self._local, "file", None)
        if handle is None:
            return
        self._local.file = None
        with self._handles_lock:
            try:
                self._open_handles.remove(handle)
            except ValueError:
                pass
        try:
            handle.close()
        except OSError:
            pass

    def _read_into_at(self, offset: int, array: np.ndarray) -> None:
        """Fill ``array`` with the bytes at ``offset``, retrying once on a
        fresh handle.

        Handles are cached for the lifetime of the movie, so a handle can go
        stale long after it was opened - a network share that dropped its
        session, an external drive that reconnected. Windows reports those as
        a bare ``OSError: [Errno 22] Invalid argument`` (its CRT maps every
        Win32 error it has no entry for onto ``EINVAL``), and without a retry
        the stale handle would keep failing for the rest of the session.

        A handle closed underneath us (``ValueError: seek of closed file``)
        is retried the same way.

        A short read is an error too: ``readinto`` fills only part of a
        freshly allocated (uninitialized) array and returns quietly, which
        would hand uninitialized memory back as image data."""
        view = memoryview(array).cast("B")
        for attempt in (0, 1):
            try:
                handle = self._handle()
                handle.seek(offset)
                n_read = 0
                while n_read < len(view):
                    n = handle.readinto(view[n_read:])
                    if not n:  # end of file: the read is short
                        break
                    n_read += n
            except (OSError, ValueError):
                # Assume the handle went bad; retry once on a new one.
                self._drop_handle()
                if attempt:
                    raise
                continue
            if n_read < len(view):
                raise OSError(
                    f"Truncated read from {self.path}: expected "
                    f"{len(view)} bytes at offset {offset}, got {n_read}. "
                    "The file may be incomplete or still being written."
                )
            return

    def _close_handles(self) -> None:
        with self._handles_lock:
            for handle in self._open_handles:
                handle.close()
            self._open_handles = []
        self._local = threading.local()


def _tiff_phase_name(path: str, counter: str | None) -> str:
    """Name of a TIFF file in the progress phase labels, with its
    position in a multi-file movie (e.g. ``"2/3"``) if given."""
    name = os.path.basename(path)
    return f"{name} ({counter})" if counter else name


def _join_counters(outer: str | None, index: int, n: int) -> str | None:
    """Position label of the ``index``-th (0-based) of ``n`` files, within
    the position ``outer`` of an enclosing multi-file movie, e.g.
    ``"2/3, part 1/2"``; None for a single file without ``outer``."""
    inner = f"{index + 1}/{n}" if n > 1 else None
    if outer and inner:
        return f"{outer}, part {inner}"
    return outer or inner


def _index_pages(pages, progress: lib.Progress) -> int:
    """Return the number of IFDs in ``pages``, walking the IFD chain in
    chunks so that a long scan stays reportable and abortable.

    ``len(pages)`` walks the whole chain of a TIFF in one uninterrupt-
    ible call - minutes for a movie with many frames on network storage,
    where every IFD costs a round trip. Reading a page only extends the
    chain up to that index (see ``tifffile.TiffPages._seek``), so the
    walk is done here one chunk of pages at a time, reporting the pages
    counted so far with ``progress.set_value`` in between. The caller
    runs this in a phase of unknown maximum (0, a busy indicator),
    because the page count is precisely what is not known yet; a
    tracker that raises ``lib.OperationCanceled`` aborts the scan.
    """
    CHUNK = 2000  # IFDs walked per progress report
    if not isinstance(pages, tifffile.TiffPages):
        return len(pages)
    if getattr(pages, "_indexed", False):  # chain already walked
        return len(pages)
    done = 0
    while True:
        try:
            pages[done + CHUNK - 1]  # extends the chain up to this page
        except IndexError:  # the chain ended within the last chunk
            break
        done += CHUNK
        progress.set_value(done)
    return len(pages)


def _frames_tofile(movie, file_handle, byte_order: str | None) -> None:
    """Write the frames of ``movie``, which are read in the native byte
    order, to ``file_handle`` as raw binary in ``byte_order`` (``"<"``
    or ``">"``; None for the native one)."""
    for image in movie:
        if byte_order is not None:
            image = image.astype(image.dtype.newbyteorder(byte_order))
        image.tofile(file_handle)


class TiffMap(_PerThreadFileHandles):
    """Read a single TIFF file and provide array-like access to its frames.

    Backed by :mod:`tifffile`, which robustly parses classic TIFF,
    BigTIFF, OME-TIFF and MicroManager files and others - including
    compressed, tiled and multi-strip variants that were not available
    before v0.11.0.

    Frames are read lazily, one at a time, so resident memory stays at a
    single frame even for multi-gigabyte movies. For the common case of
    an uncompressed, contiguous, single-strip page the frame is read
    directly from its file offset with ``np.fromfile``. Compressed or
    tiled pages fall back to ``page.asarray()``.

    For speed, pages are parsed as lightweight ``tifffile`` frames
    (``useframes``). A few OME-TIFF / ImageJ files append a stray
    trailing IFD that disagrees with the first one (strip count or
    width), which makes tifffile raise ``"incompatible keyframe"``;
    ``__init__`` then falls back to full, independent per-page parsing
    (slower to open but reads the file) and drops the stray IFD so
    ``n_frames`` matches the real number of image planes."""

    def __init__(
        self,
        path: str,
        verbose: bool = False,
        progress: lib.Progress | Literal["console"] | None = None,
        *,
        _counter: str | None = None,
    ):
        """Open the TIFF file and extract its frame layout.

        The geometry, data type and per-page layout needed for lazy
        frame access are read with tifffile.

        Parameters
        ----------
        path : str
            Path to the TIFF file.
        verbose : bool, optional
            If True, print the path being read. Default is False.
        progress : lib.Progress, "console" or None, optional
            Progress tracker, see ``picasso.lib.Progress``: e.g. a
            ``lib.ProgressDialog``, "console" for a tqdm bar in the
            console, or None for no reporting. Reports "Indexing <file>"
            (a busy indicator while the pages are counted, ending at
            their number) and "Reading <file>" over the pages, reported
            at most ~200 times. If the lightweight page parsing fails
            (see the class docstring), both phases run again. Default
            is None.
        _counter : str, optional
            Position of the file in a multi-file movie (e.g. ``"2/3"``),
            appended to the phase labels. Default is None.
        """
        if verbose:
            print("Reading info from {}".format(path))
        self.path = os.path.abspath(path)
        self._tif = tifffile.TiffFile(self.path)
        try:
            with lib.tracked_progress(progress, unit="page") as progress:
                self._open(_tiff_phase_name(self.path, _counter), progress)
        except BaseException:  # e.g. canceled: do not leak the file
            self._tif.close()
            raise

    def _open(self, name: str, progress: lib.Progress) -> None:
        """Read the frame layout of the opened TIFF file, see
        ``__init__``; ``name`` labels the progress phases."""

        # Choose the per-frame list. Zeiss LSM interleaves a
        # reduced-size thumbnail IFD after every image, so tif.pages
        # would double-count; tifffile's LSM series excludes the
        # thumbnails and gives the true plane list. For every other
        # format use the IFDs physically present in this file
        # (TiffMultiMap assembles multi-file OME movies, and tif.series
        # can split compressed stacks into many series, so it is not
        # reliable in general). For tif.pages, parse the IFDs as
        # lightweight TiffFrames (only the essential offset tags per
        # page), which keeps opening a movie fast - important on network
        # storage where each extra per-page read is a round-trip.
        if self._tif.is_lsm:
            self._pages = self._tif.series[0].pages
        else:
            self._tif.pages.useframes = True
            self._pages = self._tif.pages

        page0 = self._pages[0]
        self.height = int(page0.imagelength)
        self.width = int(page0.imagewidth)
        bits = int(page0.bitspersample)
        # A genuine movie frame has the same array shape as page 0;
        # _build_offsets uses this to drop stray trailing IFDs.
        self._page_shape = tuple(page0.shape)

        # Picasso works internally with little-endian unsigned integers; the
        # file may be big-endian, so keep both the file dtype and the target.
        self._tif_byte_order = self._tif.byteorder  # "<" or ">"
        dtype_str = "u" + str(bits // 8)
        self.dtype = np.dtype(dtype_str)
        self._tif_dtype = np.dtype(self._tif_byte_order + dtype_str)

        self.frame_shape = (self.height, self.width)
        self.frame_size = self.height * self.width
        self._frame_nbytes = self.frame_size * self.dtype.itemsize

        # The fast np.fromfile path only applies to uncompressed data.
        self._uncompressed = int(page0.compression) == 1

        # ImageJ writes an uncompressed multi-plane stack as a single IFD
        # followed by every other plane's pixel data laid out
        # contiguously, recording the plane count in the ImageJ metadata
        # rather than as separate pages. tifffile then exposes only one
        # page, so without this the movie would be counted as a single
        # frame. When detected, _build_offsets derives every frame's
        # offset arithmetically from the first plane (see
        # _imagej_contiguous_count).
        self._imagej_planes = self._imagej_contiguous_count(page0)

        # Precompute every frame's byte offset and the true frame count
        # in a single pass over the IFDs. The offset table keeps
        # `get_frame` a pure seek + np.fromfile (one large sequential
        # read per frame) and avoids a per-frame IFD parse, which is
        # costly on network storage; it stays None for compressed /
        # tiled / multi-strip files, which fall back to tifffile's
        # decoder in get_frame.
        #
        # Building this touches pages 1..N as lightweight TiffFrames,
        # each validated against page 0 (the keyframe). Some OME-TIFF /
        # ImageJ files append a stray trailing IFD whose strip count or
        # width disagrees with page 0, which makes tifffile raise
        # "incompatible keyframe". In that case re-parse every IFD as a
        # full, independent TiffPage (no keyframe comparison) and drop
        # the stray IFD from the frame count - slower to open but reads
        # the file with the right number of frames, as the pre-tifffile
        # reader did.
        try:
            self._offsets, self.n_frames = self._build_offsets(name, progress)
        except RuntimeError:
            # Flipping useframes in place is cache-safe (Picasso never
            # enables tifffile's page cache, so no stale TiffFrames are
            # held) and keeps the already-discovered IFD offset list. The
            # LSM branch above uses full TiffPages and never raises here.
            # The retry starts its progress phases anew.
            self._tif.pages.useframes = False
            self._pages = self._tif.pages
            self._offsets, self.n_frames = self._build_offsets(name, progress)

        # Per-thread binary handles for the fast offset-based read path
        # (see _PerThreadFileHandles). The decode lock only guards the slow
        # tifffile-decode fallback used for compressed / tiled pages, which
        # is not reentrant.
        self._init_handles()
        self._decode_lock = threading.Lock()

    # Read frames concurrently without the shared identify lock; each
    # thread uses its own file handle (see ``_handle``).
    supports_concurrent_reads = True

    def _imagej_contiguous_count(self, page0) -> int | None:
        """Return the plane count of an ImageJ contiguous stack, else None.

        ImageJ stores an uncompressed multi-plane stack as one IFD whose
        pixel data is followed by every other plane's data back-to-back
        in the file, recording the plane count in the ImageJ metadata
        instead of as separate pages. tifffile then reports a single
        page, so the frames would otherwise be miscounted as 1. The true
        plane count comes from ``tif.series[0]`` (parsed from the small
        ImageJ ``ImageDescription``, not the potentially huge per-frame
        ``Labels`` block). Every non-YX axis (z / t / channel) is
        flattened into the frame axis, matching how a page-based reader
        would see the planes.

        Returns None - leaving the normal per-page logic in charge - for
        anything that is not an uncompressed, single-strip, single-page
        ImageJ stack, so genuine single-plane images and per-page stacks
        are unaffected.
        """
        if not getattr(self._tif, "is_imagej", False):
            return None
        if len(self._pages) != 1 or not self._uncompressed:
            return None
        # Fast contiguous reads need exactly one strip of the expected size.
        if (
            len(page0.dataoffsets) != 1
            or int(page0.databytecounts[0]) != self._frame_nbytes
        ):
            return None
        try:
            shape = tuple(int(d) for d in self._tif.series[0].shape)
        except Exception:
            return None
        if len(shape) < 3 or shape[-2:] != self._page_shape:
            return None
        n = 1
        for dim in shape[:-2]:
            n *= dim
        return n if n > 1 else None

    def _build_offsets(
        self, name: str, progress: lib.Progress
    ) -> tuple[list[int] | None, int]:
        """Return ``(offsets, n_frames)`` for the movie.

        ``n_frames`` is the number of genuine image planes: a stray
        trailing IFD whose array shape differs from page 0 (some
        MicroManager / ImageJ OME-TIFFs append one - the same mismatch
        that makes tifffile raise "incompatible keyframe") is dropped, so
        the count matches the data as the pre-tifffile reader did.

        ``offsets`` is each frame's byte offset for the fast np.fromfile
        path, or ``None`` when any frame is compressed / tiled /
        multi-strip (those are decoded by tifffile in get_frame).

        Iterating the pages creates a TiffFrame per page validated
        against the keyframe, so this is also where the "incompatible
        keyframe" RuntimeError surfaces; __init__ catches it and retries
        with full-page parsing, where the stray IFD has its real shape
        and is dropped below.

        Reports the phases "Indexing <name>" (unknown maximum while the
        pages are counted, then ending at their number) and "Reading
        <name>" over the pages, each ending at its maximum."""
        # Counting the pages walks the IFD chain, which is the whole cost
        # of opening a compressed movie (the branch below returns without
        # touching the pages again), so it is reported in chunks too.
        lib.start_phase(progress, f"Indexing {name}", 0, unit="page")
        n_pages = _index_pages(self._pages, progress)
        progress.setMaximum(n_pages)
        progress.set_value(n_pages)

        if self._imagej_planes is not None:
            n_planes = self._imagej_planes
            lib.start_phase(progress, f"Reading {name}", n_planes)
            result = self._build_offsets_imagej()
            progress.set_value(n_planes)
            return result

        # Throttle progress reports to at most ~200 per file so a
        # multi-thousand-frame movie does not flood the GUI event queue
        # with one cross-thread signal per page.
        step = max(1, n_pages // 200)

        def report(done: int) -> None:
            if done % step == 0:
                progress.set_value(done)

        lib.start_phase(progress, f"Reading {name}", n_pages)
        if not self._uncompressed:
            result = self._build_offsets_compressed(n_pages, report)
        else:
            result = self._build_offsets_uncompressed(report)
        # also when a stray trailing IFD ended the scan early
        progress.set_value(n_pages)
        return result

    def _build_offsets_imagej(self) -> tuple[list[int], int]:
        """Derive offsets for an ImageJ contiguous stack.

        ImageJ writes one IFD, then every plane's data laid out
        back-to-back from the first plane's offset, so each frame's
        offset is computed arithmetically instead of from (non-existent)
        per-page IFDs. Guards against a truncated file by keeping only
        the planes that physically fit.
        """
        base = int(self._pages[0].dataoffsets[0])
        n = self._imagej_planes
        try:
            file_size = os.path.getsize(self.path)
            fit = (file_size - base) // self._frame_nbytes
            if fit < n:
                n = max(fit, 0)
        except OSError:
            pass
        offsets = [base + i * self._frame_nbytes for i in range(n)]
        return offsets, n

    def _build_offsets_compressed(
        self, n_pages: int, report
    ) -> tuple[None, int]:
        """Return ``(None, n_frames)`` for a compressed / tiled movie.

        In the lightweight frame mode every frame reports page 0's shape,
        so a stray IFD cannot be told apart without reading every IFD
        (costly on network storage). Probe the first and last extra
        pages so an incompatible one triggers the full-page fallback;
        with full pages (after that fallback, or for LSM) the shapes
        are real, so drop trailing mismatched IFDs.
        """
        if (not self._tif.is_lsm) and self._tif.pages.useframes:
            if n_pages > 1:
                _ = self._pages[1].dataoffsets
                _ = self._pages[n_pages - 1].dataoffsets
            report(n_pages)
            return None, n_pages
        n_frames = 0
        for i, page in enumerate(self._pages):
            if tuple(page.shape) != self._page_shape:
                break
            n_frames += 1
            report(i + 1)
        return None, n_frames

    def _build_offsets_uncompressed(
        self, report
    ) -> tuple[list[int] | None, int]:
        """One pass collecting each frame's byte offset for an
        uncompressed movie.

        Stops at the first IFD whose shape differs from page 0.
        """
        offsets = []
        n_frames = 0
        fast = True
        for i, page in enumerate(self._pages):
            if tuple(page.shape) != self._page_shape:
                break
            n_frames += 1
            report(i + 1)
            if fast:
                data_offsets = page.dataoffsets
                byte_counts = page.databytecounts
                if (
                    len(data_offsets) == 1
                    and byte_counts[0] == self._frame_nbytes
                ):
                    offsets.append(int(data_offsets[0]))
                else:
                    # Valid frame, but not eligible for the fast path.
                    fast = False
        return (offsets if fast else None), n_frames

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __getitem__(self, it):  # noqa: C901
        # No shared lock here: get_frame is thread-safe on its own (each
        # thread reads through its private handle, and the compressed
        # fallback takes _decode_lock), so concurrent reads can overlap.
        if isinstance(it, tuple):
            if isinstance(it[0], (int, np.integer)):
                return self[it[0]][it[1:]]
            elif isinstance(it[0], slice):
                indices = range(*it[0].indices(self.n_frames))
                stack = np.array([self.get_frame(_) for _ in indices])
                if len(indices) == 0:
                    return stack
                else:
                    if len(it) == 2:
                        return stack[:, it[1]]
                    elif len(it) == 3:
                        return stack[:, it[1], it[2]]
                    else:
                        raise IndexError
            elif it[0] is Ellipsis:
                # as in NumPy, ``...`` stands for the leading axes
                return self[...][it]
        elif isinstance(it, slice):
            indices = range(*it.indices(self.n_frames))
            return np.array([self.get_frame(_) for _ in indices])
        elif it == Ellipsis:
            return np.array([self.get_frame(_) for _ in range(self.n_frames)])
        elif isinstance(it, int) or np.issubdtype(it, np.integer):
            return self.get_frame(it)
        raise TypeError

    def __iter__(self):
        for i in range(self.n_frames):
            yield self[i]

    def __len__(self):
        return self.n_frames

    def info(self) -> dict:
        """Extract metadata from the TIFF file.

        Returns
        -------
        info : dict
            Byte order, file path, height, width, data type, number of
            frames, and - for MicroManager files - the MicroManager metadata,
            camera name and acquisition comments.
        """
        info = {
            "Byte Order": self._tif_byte_order,
            "File": self.path,
            "Height": self.height,
            "Width": self.width,
            "Data Type": self.dtype.name,
            "Frames": self.n_frames,
        }
        mm = _mm_metadata_from_tifffile(self._tif)
        # only carried over if the acquisition actually has a comment
        comments = mm.get("Micro-Manager Acquisition Comments")
        if comments:
            info["Micro-Manager Acquisition Comments"] = comments
        if "Micro-Manager Metadata" in mm:
            info["Micro-Manager Metadata"] = mm["Micro-Manager Metadata"]
            info["Camera"] = mm["Camera"]
        return info

    def get_frame(self, index: int) -> lib.IntArray2D:
        """Lazily load one frame of the TIFF movie (one frame in
        memory).

        Uncompressed, contiguous, single-strip pages are read directly
        from their precomputed file offset with ``np.fromfile`` (one
        large sequential read, no decode overhead and no per-frame IFD
        parse); all other layouts fall back to ``tifffile``'s decoder.

        Parameters
        ----------
        index : int
            Frame index.

        Returns
        -------
        frame : lib.IntArray2D
            ``(height, width)`` raw camera counts.
        """
        if self._offsets is not None:
            # Fast path: pure seek + read on this thread's own handle, no
            # tifffile access and no shared lock, so reads from different
            # threads overlap instead of serializing.
            # ``np.fromfile`` rejects a Python file object on some
            # numpy/Windows builds ("expected str, bytes or os.PathLike
            # object, not BufferedReader"); read into a preallocated
            # array instead, which works with any binary handle.
            frame = np.empty(self.frame_size, dtype=self._tif_dtype)
            self._read_into_at(self._offsets[index], frame)
            frame = frame.reshape(self.frame_shape)
        else:
            # Compressed / tiled / multi-strip pages: let tifffile decode
            # this single page (still lazy - other frames stay on disk).
            # tifffile's reader is not reentrant, so serialize the decode.
            with self._decode_lock:
                frame = np.asarray(self._pages[index].asarray())
        # Downstream code expects little-endian unsigned integers; astype
        # is a no-op (no copy) when the data is already in that order.
        return frame.astype(self.dtype, copy=False)

    def close(self) -> None:
        self._close_handles()
        self._tif.close()

    def tofile(self, file_handle, byte_order=None):
        _frames_tofile(self, file_handle, byte_order)


class STKMovie(AbstractPicassoMovie, _PerThreadFileHandles):
    """Read MetaMorph STK files and provide array-like access to frames.

    STK files are TIFF-based with a single IFD; additional frames are
    stored contiguously after the first frame's pixel data.  The total
    frame count is encoded in the UIC2Tag (tag 33629).

    ``tifffile`` is used once during ``__init__`` to extract metadata
    and the binary offset of the first frame; subsequent frame reads
    bypass tifffile and go directly to the file via offset arithmetic,
    matching the pattern of ``TiffMap``.
    """

    def __init__(self, path: str):
        super().__init__()
        self.path = os.path.abspath(path)

        # Use tifffile to extract metadata from the STK file.
        with tifffile.TiffFile(self.path) as tif:
            if not tif.is_stk:
                raise ValueError(
                    f"File does not appear to be a MetaMorph STK file: {path}"
                )
            meta = tif.stk_metadata
            page = tif.pages[0]

            self.n_frames = int(meta["NumberPlanes"])
            self.height = int(page.shape[0])
            self.width = int(page.shape[1])
            bits = int(page.bitspersample)
            byte_order = tif.byteorder  # '<' or '>'

            # All data offsets for every plane (tifffile resolves these
            # for STK files even though there is only one IFD).
            offsets = page.dataoffsets
            self._first_data_offset = int(offsets[0])
            self._contiguous = len(offsets) == 1

            # Store per-frame offsets (tifffile may already expand them
            # for multi-strip or multi-frame cases).
            # For standard STK files every frame is a single strip, so
            # we compute offsets ourselves from the first one.
            self._frame_bytes = self.height * self.width * (bits // 8)

            self._stk_meta = meta
            self._byte_order = byte_order

        dtype_str = "u" + str(bits // 8)
        self._dtype = np.dtype(dtype_str)  # always little-endian for Picasso
        self._tif_dtype = np.dtype(self._byte_order + dtype_str)
        self.frame_shape = (self.height, self.width)
        self.shape = (self.n_frames, self.height, self.width)

        # Per-thread binary handles for lazy frame reading; see
        # _PerThreadFileHandles.
        self._init_handles()

    # Read frames concurrently without the shared identify lock; each
    # thread uses its own file handle (see ``_handle``).
    supports_concurrent_reads = True

    # ------------------------------------------------------------------
    # AbstractPicassoMovie interface
    # ------------------------------------------------------------------

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __getitem__(self, it):  # noqa: C901
        # No shared lock: get_frame reads through this thread's private
        # handle, so concurrent reads overlap instead of serializing.
        if isinstance(it, tuple):
            if isinstance(it[0], (int, np.integer)):
                return self[it[0]][it[1:]]
            elif isinstance(it[0], slice):
                indices = range(*it[0].indices(self.n_frames))
                stack = np.array([self.get_frame(_) for _ in indices])
                if len(indices) == 0:
                    return stack
                if len(it) == 2:
                    return stack[:, it[1]]
                elif len(it) == 3:
                    return stack[:, it[1], it[2]]
                else:
                    raise IndexError
            elif it[0] is Ellipsis:
                # as in NumPy, ``...`` stands for the leading axes
                return self[...][it]
        elif isinstance(it, slice):
            indices = range(*it.indices(self.n_frames))
            return np.array([self.get_frame(_) for _ in indices])
        elif it == Ellipsis:
            return np.array([self.get_frame(_) for _ in range(self.n_frames)])
        elif isinstance(it, int) or np.issubdtype(it, np.integer):
            return self.get_frame(it)
        raise TypeError

    def __iter__(self):
        for i in range(self.n_frames):
            yield self[i]

    def __len__(self) -> int:
        return self.n_frames

    def info(self) -> dict:
        """Read the STK file's metadata.

        Returns
        -------
        info : dict
            Byte order, file path, height, width, data type and number of
            frames, plus whatever the STK header carries.
        """
        info = {
            "Byte Order": "<",
            "File": self.path,
            "Height": self.height,
            "Width": self.width,
            "Data Type": self._dtype.name,
            "Frames": self.n_frames,
        }
        meta = self._stk_meta
        if meta.get("SpatialCalibration"):
            x_cal = meta.get("XCalibration")
            units = meta.get("CalibrationUnits", "")
            if x_cal is not None:
                # x_cal is a float (tifffile already divides the rational)
                cal_value = float(x_cal)
                # Convert to nm
                if isinstance(units, bytes):
                    units = units.decode(errors="replace")
                units_lower = units.strip().lower()
                if units_lower in ("um", "µm", "\u00b5m"):
                    cal_nm = cal_value * 1000.0
                elif units_lower == "nm":
                    cal_nm = cal_value
                else:
                    cal_nm = cal_value  # store as-is
                info["Pixelsize"] = cal_nm
        return info

    def camera_parameters(self, config: dict) -> dict:
        return {
            "gain": [1],
            "wavelength": [0],
            "cam_index": 0,
            "camera": "None",
        }

    def get_frame(self, index: int) -> lib.IntArray2D:
        """Load one frame from the STK file by binary offset.

        Parameters
        ----------
        index : int
            Frame index; negative values count from the end.

        Returns
        -------
        frame : lib.IntArray2D
            ``(height, width)`` raw camera counts.

        Raises
        ------
        IndexError
            If ``index`` is out of range.
        """
        if index < 0:
            index = self.n_frames + index
        if not (0 <= index < self.n_frames):
            raise IndexError(
                f"Frame index {index} out of range for movie with "
                f"{self.n_frames} frames."
            )
        offset = self._first_data_offset + index * self._frame_bytes
        # ``np.fromfile`` rejects a Python file object on some
        # numpy/Windows builds ("expected str, bytes or os.PathLike
        # object, not BufferedReader"); read into a preallocated array
        # instead, which works with any binary handle.
        frame = np.empty(self.height * self.width, dtype=self._tif_dtype)
        self._read_into_at(offset, frame)
        frame = frame.reshape(self.frame_shape)
        if self._byte_order == ">":
            frame = frame.byteswap().view(self._dtype)
        return frame

    def close(self) -> None:
        self._close_handles()

    def tofile(self, file_handle, byte_order=None):
        _frames_tofile(self, file_handle, byte_order)

    @property
    def dtype(self):
        return self._dtype


class STKMultiMovie(AbstractPicassoMovie):
    """Read consecutive MetaMorph STK files as a single movie.

    When an STK file with a numeric suffix is opened (e.g.
    ``name_003.stk``), this class automatically discovers all files in
    the same directory that share the same base name and have an equal
    or higher numeric suffix, and presents them as one contiguous movie.
    If the filename does not contain a numeric suffix, only the single
    file is used.
    """

    def __init__(self, path: str):
        super().__init__()
        self.path = os.path.abspath(path)
        self.dir = os.path.dirname(self.path)

        # Detect trailing numeric suffix in the filename stem, e.g.
        # "GluN1_ms_Pos-1_003.stk" → file_base="GluN1_ms_Pos-1", start_idx=3
        stem = os.path.splitext(os.path.basename(self.path))[0]
        m = re.match(r"^(.+)_(\d+)$", stem)
        if m:
            file_base = m.group(1)
            start_idx = int(m.group(2))
            escaped_base = re.escape(os.path.join(self.dir, file_base))
            pattern = re.compile(escaped_base + r"_(\d+)\.stk$", re.IGNORECASE)
            entries = [e.path for e in os.scandir(self.dir) if e.is_file()]
            suffix_path_pairs = [
                (int(pattern.match(e).group(1)), e)
                for e in entries
                if pattern.match(e)
            ]
            self.paths = [
                p for idx, p in sorted(suffix_path_pairs) if idx >= start_idx
            ]
        else:
            self.paths = [self.path]

        self.maps = [STKMovie(p) for p in self.paths]
        self.n_maps = len(self.maps)
        self.n_frames_per_map = [_.n_frames for _ in self.maps]
        self.n_frames = sum(self.n_frames_per_map)
        self.cum_n_frames = np.insert(np.cumsum(self.n_frames_per_map), 0, 0)
        self._dtype = self.maps[0]._dtype
        self.height = self.maps[0].height
        self.width = self.maps[0].width
        self.shape = (self.n_frames, self.height, self.width)

    # Reads dispatch to the underlying STKMovie maps, which each manage
    # their own per-thread handles, so concurrent reads are safe.
    supports_concurrent_reads = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __getitem__(self, it):  # noqa: C901
        if isinstance(it, tuple):
            if it[0] is Ellipsis:
                # as in NumPy, ``...`` stands for the leading axes
                return self[...][it]
            elif isinstance(it[0], slice):
                indices = range(*it[0].indices(self.n_frames))
                stack = np.array([self.get_frame(_) for _ in indices])
                if len(indices) == 0:
                    return stack
                else:
                    if len(it) == 2:
                        return stack[:, it[1]]
                    elif len(it) == 3:
                        return stack[:, it[1], it[2]]
                    else:
                        raise IndexError
            if isinstance(it[0], int) or np.issubdtype(it[0], np.integer):
                return self[it[0]][it[1:]]
        elif isinstance(it, slice):
            indices = range(*it.indices(self.n_frames))
            return np.array([self.get_frame(_) for _ in indices])
        elif it == Ellipsis:
            return np.array([self.get_frame(_) for _ in range(self.n_frames)])
        elif isinstance(it, int) or np.issubdtype(it, np.integer):
            return self.get_frame(it)
        raise TypeError

    def __iter__(self):
        for i in range(self.n_frames):
            yield self[i]

    def __len__(self):
        return self.n_frames

    def close(self):
        for map_ in self.maps:
            map_.close()

    @property
    def dtype(self):
        return self._dtype

    def get_frame(self, index: int) -> lib.IntArray2D:
        """Load one frame from the STK file that holds it.

        Parameters
        ----------
        index : int
            Frame index in the combined movie; negative values count
            from the end.

        Returns
        -------
        frame : lib.IntArray2D
            ``(height, width)`` raw camera counts.

        Raises
        ------
        IndexError
            If ``index`` is out of range.
        """
        if index < 0:
            index += self.n_frames
        for i in range(self.n_maps):
            if self.cum_n_frames[i] <= index < self.cum_n_frames[i + 1]:
                break
        else:
            raise IndexError(
                f"Frame {index} out of range for {self.n_frames} frames."
            )
        return self.maps[i][index - self.cum_n_frames[i]]

    def info(self) -> dict:
        info = self.maps[0].info()
        info["Frames"] = self.n_frames
        self.meta = info
        return info

    def camera_parameters(self, config: dict) -> dict:
        return {
            "gain": [1],
            "wavelength": [0],
            "cam_index": 0,
            "camera": "None",
        }

    def tofile(self, file_handle, byte_order=None):
        for map_ in self.maps:
            map_.tofile(file_handle, byte_order)


def _open_components(open_one, items: list, progress) -> list:
    """Open the components of a multi-file movie in turn with
    ``open_one(index, item, progress)``, closing those already opened if
    one fails (e.g. because the user canceled), so no file is leaked."""
    components = []
    try:
        for j, item in enumerate(items):
            components.append(open_one(j, item, progress))
    except BaseException:
        for component in components:
            try:
                component.close()
            except Exception:  # noqa: BLE001 - the first error matters
                pass
        raise
    return components


class TiffMultiMap(AbstractPicassoMovie):
    """Read ``.ome.tif`` files created by MicroManager. Single files are
    maxed out at 4GB, so this class orchestrates reading from single
    files, each accessed by ``TiffMap``.

    ``progress`` (a ``lib.Progress``, "console" or None, see
    ``picasso.lib.Progress``) reports the phases of ``TiffMap`` for each
    file, "Indexing <file> (j/n)" and "Reading <file> (j/n)" over its
    pages. ``_counter`` is the position of this movie in an enclosing
    multi-file movie (see ``ConcatenatedTiffMovie``), prepended to the
    file positions in the phase labels."""

    def __init__(
        self,
        path: str,
        memmap_frames: bool = False,
        verbose: bool = False,
        progress: lib.Progress | Literal["console"] | None = None,
        *,
        _counter: str | None = None,
    ):
        super().__init__()
        self.path = os.path.abspath(path)
        self.dir = os.path.dirname(self.path)

        # This matches the basename + an appendix of the file number
        filename = os.path.basename(self.path)
        if "NDTiffStack" in filename:
            # only one extension (.tif)
            base, ext = os.path.splitext(self.path)
            base = re.escape(base)
            pattern = re.compile(base + r"_(\d*).tif")
        else:
            # split two extensions as in .ome.tif
            base, ext = os.path.splitext(os.path.splitext(self.path)[0])
            base = re.escape(base)
            pattern = re.compile(base + r"_(\d*).ome.tif")
        entries = [_.path for _ in os.scandir(self.dir) if _.is_file()]
        matches = [re.match(pattern, _) for _ in entries]
        matches = [_ for _ in matches if _ is not None]
        paths_indices = [(int(_.group(1)), _.group(0)) for _ in matches]
        self.paths = [self.path] + [
            path for index, path in sorted(paths_indices)
        ]
        # A multi-file OME movie is opened as several TiffMaps, each
        # reporting its own phases, labeled with its position.
        n_maps = len(self.paths)

        def open_map(j: int, path: str, progress: lib.Progress) -> TiffMap:
            return TiffMap(
                path,
                verbose=verbose,
                progress=progress,
                _counter=_join_counters(_counter, j, n_maps),
            )

        with lib.tracked_progress(progress, unit="page") as progress:
            self.maps = _open_components(open_map, self.paths, progress)
        self.n_maps = len(self.maps)
        self.n_frames_per_map = [_.n_frames for _ in self.maps]
        self.n_frames = sum(self.n_frames_per_map)
        self.cum_n_frames = np.insert(np.cumsum(self.n_frames_per_map), 0, 0)
        self._dtype = self.maps[0].dtype
        self.height = self.maps[0].height
        self.width = self.maps[0].width
        self.shape = (self.n_frames, self.height, self.width)

    # Reads dispatch to the underlying TiffMap maps, which each manage
    # their own per-thread handles, so concurrent reads are safe.
    supports_concurrent_reads = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __getitem__(self, it):  # noqa: C901
        if isinstance(it, tuple):
            if it[0] is Ellipsis:
                # as in NumPy, ``...`` stands for the leading axes
                return self[...][it]
            elif isinstance(it[0], slice):
                indices = range(*it[0].indices(self.n_frames))
                stack = np.array([self.get_frame(_) for _ in indices])
                if len(indices) == 0:
                    return stack
                else:
                    if len(it) == 2:
                        return stack[:, it[1]]
                    elif len(it) == 3:
                        return stack[:, it[1], it[2]]
                    else:
                        raise IndexError
            if isinstance(it[0], int) or np.issubdtype(it[0], np.integer):
                return self[it[0]][it[1:]]
        elif isinstance(it, slice):
            indices = range(*it.indices(self.n_frames))
            return np.array([self.get_frame(_) for _ in indices])
        elif it == Ellipsis:
            return np.array([self.get_frame(_) for _ in range(self.n_frames)])
        elif isinstance(it, int) or np.issubdtype(it, np.integer):
            return self.get_frame(it)
        raise TypeError

    def __iter__(self):
        for i in range(self.n_frames):
            yield self[i]

    def __len__(self):
        return self.n_frames

    def close(self):
        for map in self.maps:
            map.close()

    @property
    def dtype(self):
        return self._dtype

    def get_frame(self, index: int) -> lib.IntArray2D:
        """Load one frame from the file that holds it.

        Parameters
        ----------
        index : int
            Frame index in the combined movie; negative values count
            from the end.

        Returns
        -------
        frame : lib.IntArray2D
            ``(height, width)`` raw camera counts.

        Raises
        ------
        IndexError
            If ``index`` is out of range.
        """
        if index < 0:
            index += self.n_frames
        for i in range(self.n_maps):
            if self.cum_n_frames[i] <= index < self.cum_n_frames[i + 1]:
                break
        else:
            raise IndexError(
                f"Frame {index} out of range for {self.n_frames} frames."
            )
        return self.maps[i][index - self.cum_n_frames[i]]

    def info(self):
        info = self.maps[0].info()
        info["Frames"] = self.n_frames
        self.meta = info
        return info

    def camera_parameters(self, config: dict) -> dict:  # noqa: C901
        """Get the camera specific parameters.

        These are the gain and the emission wavelength. They
        depend on camera settings (as described in metadata)
        but the values themselves are given in the config.yaml file.
        Each filetype (nd2, ome-tiff, ..) has their own structure of metadata,
        which needs to be matched in the config.yaml description, as detailed
        in the specific child classes.
        This code has been moved from localize to here, as it is file type
        specific (HG, April 2022).

        Parameters
        ----------
        config : dict
            Description of camera parameters (for all possible
            settings).

        Returns
        -------
        parameters : dict
            Keys: gain, wavelength, cam_index, camera. Values are
            lists.
        """
        parameters = {}
        # set by ``info``, which may not have been called yet
        info = getattr(self, "meta", None)
        if info is None:
            info = self.info()
        default = {"gain": [1], "wavelength": [0], "cam_index": 0}

        if "Cameras" not in config or "Camera" not in info:
            _log.debug(
                "No camera configuration or no camera in the metadata of %s.",
                self.path,
            )
            return default

        cameras = config["Cameras"]
        camera = info["Camera"]

        if camera not in cameras:
            _log.warning(
                "The camera %r of %s is not in the camera configuration "
                "(%s); gain 1 is used.",
                camera,
                self.path,
                ", ".join(map(repr, cameras)),
            )
            return default

        index = sorted(list(cameras.keys())).index(camera)
        parameters["cam_index"] = index
        parameters["camera"] = camera

        if "Micro-Manager Metadata" not in info:
            _log.warning(
                "The metadata of %s do not hold the Micro-Manager settings "
                "that select the parameters of the camera %r in the camera "
                "configuration; gain 1 is used.",
                self.path,
                camera,
            )
            return default

        mm_info = info["Micro-Manager Metadata"]
        cam_config = config["Cameras"][camera]
        # The properties named in the config need not be present in the
        # metadata, in which case the default values below are kept
        # instead of raising.
        if "Gain Property Name" in cam_config:
            gain_property_name = cam_config["Gain Property Name"]
            gain_property = camera + "-" + gain_property_name
            if gain_property in mm_info:
                gain = mm_info[gain_property]
                if "EM Switch Property" in cam_config:
                    switch_config = cam_config["EM Switch Property"]
                    switch_property = camera + "-" + switch_config["Name"]
                    if (
                        switch_property in mm_info
                        and mm_info[switch_property] == switch_config[True]
                    ):
                        parameters["gain"] = int(gain)
        if "gain" not in parameters.keys():
            parameters["gain"] = [1]
        parameters["Sensitivity"] = {}
        if "Sensitivity Categories" in cam_config:
            categories = cam_config["Sensitivity Categories"]
            for i, category in enumerate(categories):
                property_name = camera + "-" + category
                if property_name in mm_info:
                    exp_setting = mm_info[camera + "-" + category]
                    parameters["Sensitivity"][category] = exp_setting
        if "Channel Device" in cam_config:
            channel_device = cam_config["Channel Device"]
            channel_device_name = channel_device["Name"]
            channels = channel_device["Emission Wavelengths"]
            channel = mm_info.get(channel_device_name)
            if channel in channels:
                parameters["wavelength"] = [str(channels[channel])]
        if "wavelength" not in parameters.keys():
            parameters["wavelength"] = [0]
        return parameters

    def tofile(self, file_handle, byte_order=None):
        for map in self.maps:
            map.tofile(file_handle, byte_order)


# MicroManager can save an acquisition as one single-page TIFF per camera
# frame ("separate image files" / "Image files" mode) inside a folder,
# next to a ``metadata.txt``. The two naming schemes are:
#   * MM 2.0: img_channel000_position000_time000000000_z000.tif
#   * MM 1.4: img_000000000_Default_000.tif  (img_<frame>_<channel>_<z>)
# The frame axis is the time index (MM 2.0) or the leading index (MM
# 1.4). Channel, position and z are held fixed (they are part of the
# prefix/suffix below) so a single 2-D time series is assembled and
# multi-channel / multi-position sets are never interleaved into one
# movie.
_MM_SEPARATE_RES = (
    re.compile(
        r"^(?P<prefix>img_channel\d+_position\d+_time)\d+"
        r"(?P<suffix>_z\d+\.tif)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?P<prefix>img_)\d+(?P<suffix>_.+_\d+\.tif)$",
        re.IGNORECASE,
    ),
)


def _mm_separate_files(path: str) -> list[str] | None:
    """Return the ordered sibling frames of a MicroManager "separate
    image files" acquisition, or ``None`` if ``path`` is not part of one.

    Given one ``img_*.tif`` file, discover every sibling in the same
    folder that differs only in its frame (time) index - channel,
    position and z are held at the selected file's values - and return
    the paths sorted by that index. Returns ``None`` for a name that does
    not match the MicroManager separate-file convention, or when only a
    single matching file is present (a lone TIFF, opened as usual).
    """
    directory = os.path.dirname(os.path.abspath(path))
    name = os.path.basename(path)
    for regex in _MM_SEPARATE_RES:
        m = regex.match(name)
        if m is None:
            continue
        # Siblings share the fixed prefix + suffix and vary only in the
        # frame index captured between them.
        sibling_re = re.compile(
            re.escape(m.group("prefix"))
            + r"(\d+)"
            + re.escape(m.group("suffix")),
            re.IGNORECASE,
        )
        indexed = []
        for entry in os.scandir(directory):
            if not entry.is_file():
                continue
            sm = sibling_re.fullmatch(entry.name)
            if sm is not None:
                indexed.append((int(sm.group(1)), entry.path))
        if len(indexed) <= 1:
            # A lone file is not a series; open it as an ordinary TIFF.
            return None
        indexed.sort()
        return [p for _, p in indexed]
    return None


class MMSeparateTiffMovie(TiffMultiMap):
    """Read a MicroManager acquisition saved as *separate image files*.

    In this mode every camera frame is written to its own single-page
    TIFF inside one folder (see :func:`_mm_separate_files` for the naming
    schemes), so a long movie can be tens of thousands of files. Unlike
    ``TiffMultiMap`` - which opens a ``TiffMap`` per file up front - this
    class reads geometry, dtype and metadata from the first frame only
    and takes the frame count from the number of files, so opening the
    movie stays O(1) instead of O(frames). Every other frame's file is
    opened lazily when that frame is first read and closed again right
    away, so the movie holds at most one extra file handle open and never
    exhausts the OS descriptor limit. Frame reads are independent, so
    they are safe to run concurrently.

    Each file is assumed to hold one plane of identical shape and dtype
    (always true for this MicroManager mode); the frame count comes from
    the file list, not from re-parsing each file. The array-like access,
    iteration and ``camera_parameters`` are inherited from
    ``TiffMultiMap``.
    """

    def __init__(self, paths: list[str], verbose: bool = False):
        # Deliberately skip TiffMultiMap.__init__ (which would eagerly
        # open a TiffMap per file); build the composite geometry from the
        # first frame only.
        AbstractPicassoMovie.__init__(self)
        if not paths:
            raise ValueError("No TIFF files given for a separate-files movie.")
        self.paths = list(paths)
        self.path = os.path.abspath(self.paths[0])
        self.dir = os.path.dirname(self.path)
        self.n_frames = len(self.paths)
        # Read geometry, dtype and metadata from the first frame only.
        self._first = TiffMap(self.path, verbose=verbose)
        self._dtype = self._first.dtype
        self.height = self._first.height
        self.width = self._first.width
        self.frame_shape = (self.height, self.width)
        self.shape = (self.n_frames, self.height, self.width)

    # Each read opens its own file handle, so concurrent reads are safe.
    supports_concurrent_reads = True

    def get_frame(self, index: int) -> lib.IntArray2D:
        if index < 0:
            index += self.n_frames
        if not 0 <= index < self.n_frames:
            raise IndexError(
                f"Frame {index} out of range for {self.n_frames} frames."
            )
        if index == 0:
            # Frame 0's file stays open for metadata/geometry; reuse it.
            return self._first.get_frame(0)
        # Open every other file lazily and close it right away so the
        # movie never holds thousands of file handles at once.
        with TiffMap(self.paths[index]) as tif:
            return tif.get_frame(0)

    def info(self):
        info = self._first.info()
        info["Frames"] = self.n_frames
        self.meta = info
        return info

    def close(self):
        self._first.close()

    def tofile(self, file_handle, byte_order=None):
        self._first.tofile(file_handle, byte_order)
        for path in self.paths[1:]:
            with TiffMap(path) as tif:
                tif.tofile(file_handle, byte_order)


def find_mm_separate_first(directory: str) -> str | None:
    """Return the first-frame path of a MicroManager "separate image
    files" acquisition inside ``directory``.

    Passing the returned path to :func:`load_tif` (or :func:`load_movie`)
    assembles the whole folder into a single movie, because those loaders
    detect the separate-files layout via :func:`_mm_separate_files`.

    Parameters
    ----------
    directory : str
        Folder to inspect.

    Returns
    -------
    path : str or None
        The first frame's path, or ``None`` if the folder holds no such
        sequence (or cannot be listed).
    """
    try:
        names = sorted(
            entry.name for entry in os.scandir(directory) if entry.is_file()
        )
    except OSError:
        return None
    for name in names:
        if any(regex.match(name) for regex in _MM_SEPARATE_RES):
            candidate = os.path.join(directory, name)
            if _mm_separate_files(candidate) is not None:
                return candidate
    return None


def _open_tif_component(
    path: str,
    verbose: bool,
    progress: lib.Progress,
    counter: str | None,
):
    """Open one TIFF movie for concatenation, applying the same dispatch
    as :func:`load_tif`: a MicroManager "separate image files" frame
    opens its whole folder (reporting no progress), anything else opens
    as a (possibly multi-file) ``TiffMultiMap``, whose phase labels carry
    ``counter``, the position of the movie (e.g. ``"2/3"``)."""
    separate_paths = _mm_separate_files(path)
    if separate_paths is not None:
        return MMSeparateTiffMovie(separate_paths, verbose=verbose)
    return TiffMultiMap(
        path,
        memmap_frames=False,
        verbose=verbose,
        progress=progress,
        _counter=counter,
    )


class ConcatenatedTiffMovie(TiffMultiMap):
    """Concatenate several TIFF movies along the frame axis.

    One acquisition is sometimes saved as several TIFF files sitting in
    different folders. This opens them as a single movie whose frames run
    through the files in the given order, so it can be localized in one
    go.

    ``TiffMultiMap`` already dispatches frame reads through
    ``cum_n_frames`` into a list of components, so array-like access,
    iteration, ``camera_parameters``, ``tofile`` and ``close`` are all
    inherited. Only the components differ: they are supplied here instead
    of being discovered next to a single file, and each one is itself
    opened with ``TiffMultiMap`` so a component that is a multi-file OME
    set or an ImageJ stack still contributes all of its frames.

    Every component must share the first one's frame shape and dtype;
    otherwise a ``ValueError`` names the offending file. Metadata is
    taken from the first component, with ``Frames`` set to the total and
    the source paths recorded (see :meth:`info`).

    Parameters
    ----------
    paths : list of str
        The TIFF movies to concatenate, in the order their frames should
        appear.
    verbose : bool, optional
        If True, print each path being read. Default is False.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports two phases per file,
        "Indexing <file> (j/n)" (a busy indicator while the pages are
        counted, ending at their number) and "Reading <file> (j/n)"
        over its pages. Default is None.
    """

    def __init__(
        self,
        paths: list[str],
        verbose: bool = False,
        progress: lib.Progress | Literal["console"] | None = None,
    ):
        # Deliberately skip TiffMultiMap.__init__, which would discover
        # the components by name next to a single file; here they are
        # given (mirroring how MMSeparateTiffMovie builds its own state).
        AbstractPicassoMovie.__init__(self)
        if not paths:
            raise ValueError("No TIFF files given to concatenate.")
        self.paths = [os.path.abspath(_) for _ in paths]
        self.path = self.paths[0]
        self.dir = os.path.dirname(self.path)
        n_paths = len(self.paths)

        def open_component(j: int, path: str, progress: lib.Progress):
            counter = _join_counters(None, j, n_paths)
            return _open_tif_component(path, verbose, progress, counter)

        with lib.tracked_progress(progress, unit="page") as progress:
            self.maps = _open_components(open_component, self.paths, progress)
        self.n_maps = len(self.maps)
        self.n_frames_per_map = [_.n_frames for _ in self.maps]
        self.n_frames = sum(self.n_frames_per_map)
        self.cum_n_frames = np.insert(np.cumsum(self.n_frames_per_map), 0, 0)
        self._dtype = self.maps[0].dtype
        self.height = self.maps[0].height
        self.width = self.maps[0].width
        self.shape = (self.n_frames, self.height, self.width)
        self._check_compatible()

    def _check_compatible(self) -> None:
        """Raise if any component's geometry or dtype differs from the
        first one's - concatenating those would silently produce a movie
        whose frames do not all mean the same thing."""
        expected = (self.height, self.width, self._dtype)
        for map_, path in zip(self.maps[1:], self.paths[1:]):
            found = (map_.height, map_.width, map_.dtype)
            if found != expected:
                self.close()
                raise ValueError(
                    f"Cannot concatenate {path}: its frames are "
                    f"{found[0]}x{found[1]} of type {found[2]}, but "
                    f"{self.path} has {expected[0]}x{expected[1]} of type "
                    f"{expected[2]}."
                )

    def info(self):
        """Metadata of the first file, with the total frame count and a
        record of which files were concatenated.

        ``Concatenated Files`` and ``Frames per File`` end up in the
        saved localization metadata, so it stays reconstructable which
        folders went into the movie and which frame range came from
        which file - otherwise unrecoverable after the fact.

        Returns
        -------
        info : dict
            The first file's metadata, with ``Frames`` set to the total,
            plus ``Concatenated Files`` and ``Frames per File``.
        """
        info = self.maps[0].info()
        info["Frames"] = self.n_frames
        info["Concatenated Files"] = list(self.paths)
        info["Frames per File"] = list(self.n_frames_per_map)
        self.meta = info
        return info


def natural_key(text: str) -> list:
    """Sort key that orders embedded numbers numerically, so ``file_2``
    comes before ``file_10``.

    Parameters
    ----------
    text : str
        The string to build a key for.

    Returns
    -------
    key : list
        Alternating lower-cased text and integer parts.
    """
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", text)
    ]


def natural_path_key(path: str) -> tuple:
    """Sort key ordering paths by folder, then file name, with numbers
    compared numerically (see :func:`natural_key`).

    Parameters
    ----------
    path : str
        The path to build a key for.

    Returns
    -------
    key : tuple
        ``(key of the folder, key of the file name)``.
    """
    return (
        natural_key(os.path.dirname(path)),
        natural_key(os.path.basename(path)),
    )


# The continuation files of a multi-file OME set (``*_1.ome.tif``, ...).
# They are not movies in their own right: ``TiffMultiMap`` re-attaches
# them to their first file, so listing them as well repeats frames.
_OME_CONTINUATION_RE = re.compile(r"_\d+\.ome\.tif$", re.IGNORECASE)


def is_ome_continuation(path: str) -> bool:
    """Whether ``path`` is a continuation file of a multi-file OME set
    (``*_1.ome.tif``), i.e. part of another file's movie rather than a
    movie of its own.

    Parameters
    ----------
    path : str
        The path to test.

    Returns
    -------
    is_continuation : bool
    """
    return _OME_CONTINUATION_RE.search(os.path.basename(path)) is not None


def find_tif_movies(
    root: str,
    recursive: bool = True,
    key: Callable[[str], object] | None = None,
) -> list[str]:
    """Find the TIFF movies below ``root``, one path per movie.

    Intended to collect the files of an acquisition that was spread over
    several folders, so they can be concatenated (see
    :func:`load_tif_concatenated`).

    Files that are not movies in their own right are collapsed away, so
    each returned path opens exactly one whole movie:

    * The continuation files of a multi-file OME set (``*_1.ome.tif``,
      ``*_2.ome.tif``, ...) are dropped - ``TiffMultiMap`` re-attaches
      them to their first file, and keeping them would repeat frames.
    * A folder holding a MicroManager "separate image files" acquisition
      (thousands of one-frame ``img_*.tif``) contributes only the first
      frame's path, which opens the whole folder as one movie.

    Parameters
    ----------
    root : str
        Directory to search.
    recursive : bool, optional
        Search sub-folders as well. Default is True.
    key : Callable, optional
        Sort key applied to each path. Default is None, which sorts by
        folder and then file name with numbers compared numerically
        (``run_2`` before ``run_10``). Pass a custom key when the file
        names do not reflect acquisition order.

    Returns
    -------
    paths : list of str
        Absolute, sorted movie paths. Empty if nothing was found.
    """
    paths = []
    walker = os.walk(root) if recursive else [next(os.walk(root))]
    for directory, _, names in walker:
        separate_first = find_mm_separate_first(directory)
        if separate_first is not None:
            # The whole folder is one movie; its individual frame files
            # must not also be listed.
            paths.append(os.path.abspath(separate_first))
            continue
        for name in names:
            if not name.lower().endswith(TIFF_EXTENSIONS):
                continue
            if is_ome_continuation(name):
                continue
            paths.append(os.path.abspath(os.path.join(directory, name)))
    return sorted(paths, key=natural_path_key if key is None else key)


def _first_files_of_tif_series(directory: str) -> list[str]:
    """The .tif files in ``directory``, keeping only the first file of
    each consecutive ``.ome.tif`` or ``NDTiffStack`` series:
    ``load_movie`` re-attaches the others to it. E.g., of ``file.ome.tif``,
    ``file_1.ome.tif`` and ``file_2.ome.tif``, only ``file.ome.tif`` is
    returned."""
    files = glob.glob(directory + "/*.tif")
    newlist = [os.path.abspath(file) for file in files]
    for file in files:
        path = os.path.abspath(file)
        folder = os.path.dirname(path)
        if "NDTiffStack" in path:
            base, ext = os.path.splitext(path)
            base = re.escape(base)
            pattern = re.compile(base + r"_(\d*).tif")
        else:
            # split two extensions as in .ome.tif
            base, ext = os.path.splitext(os.path.splitext(path)[0])
            base = re.escape(base)
            # the basename and the number of the file
            pattern = re.compile(base + r"_(\d*).ome.tif")
        entries = [_.path for _ in os.scandir(folder) if _.is_file()]
        matches = [re.match(pattern, _) for _ in entries]
        datafiles = [_.group(0) for _ in matches if _ is not None]
        for element in datafiles:
            if element in newlist:
                newlist.remove(element)
    return newlist


def find_movies(directory: str) -> list[str]:
    """Find the movies in a folder (not its sub-folders), one path per
    movie, as ``picasso localize`` does for a folder.

    Every format Picasso opens is found (see ``MOVIE_EXTENSIONS``). Of a
    movie split over consecutive ``.ome.tif`` or ``NDTiffStack`` files,
    only the first file is returned, which opens the whole movie.

    Parameters
    ----------
    directory : str
        Folder to search.

    Returns
    -------
    paths : list of str
        The .tif movies first, then the other formats sorted by name.
    """
    tif_files = _first_files_of_tif_series(directory)
    others = sorted(
        path
        for path in glob.glob(os.path.join(directory, "*"))
        if os.path.splitext(path)[1].lower() in MOVIE_EXTENSIONS
        # .tif files are collected series by series above
        and os.path.splitext(path)[1] != ".tif"
    )
    return tif_files + others


def load_tif_concatenated(
    paths: list[str],
    prompt_info: Callable[[dict], tuple[dict, bool]] | None = None,
    progress: lib.Progress | Literal["console"] | None = None,
) -> tuple[ConcatenatedTiffMovie, list[dict]] | None:
    """Load several TIFF files as one movie, concatenated along frames.

    Mirrors :func:`load_tif`, but takes an ordered list of files (e.g.
    from :func:`find_tif_movies`) instead of a single path. The files are
    concatenated in the order given.

    Parameters
    ----------
    paths : list of str
        The TIFF movies to concatenate, in the order their frames should
        appear.
    prompt_info : Callable, optional
        Called with the readable movie dimensions if the first file's
        metadata cannot be parsed, so the user can enter it manually.
        Must return ``(info, save)`` or None if canceled.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports two phases per file,
        "Indexing <file> (j/n)" (a busy indicator while the pages are
        counted, ending at their number) and "Reading <file> (j/n)"
        over its pages. Default is None.

    Returns
    -------
    movie : ConcatenatedTiffMovie
        A movie object providing array-like access to all frames.
    info : list[dict]
        A list containing a dictionary with metadata about the movie.

    Returns None if the metadata could not be read and the user
    canceled the manual-metadata fallback dialog.
    """
    for path in paths:
        _check_path_length(path)
    with lib.tracked_progress(progress, "Opening movie", "page") as progress:
        movie = ConcatenatedTiffMovie(paths, progress=progress)
    info = _movie_info_or_prompt(movie, movie.path, prompt_info)
    if info is None:
        return None
    return movie, [info]


def save_datasets(path: str, info: dict, **kwargs) -> None:
    """Save multiple datasets to an HDF5 file at the specified path.

    Parameters
    ----------
    path : str
        The file path where the datasets will be saved.
    info : dict
        Metadata information to be saved alongside the datasets.
    **kwargs
        Arbitrary keyword arguments where each key is the name of a
        dataset and each value is a pandas DataFrame containing the data
        to be saved.
    """
    # cannot use df.to_hdf for backward compatibility with older Picasso
    with h5py.File(path, "w") as locs_file:
        _write_format_attrs(locs_file)
        for key, val in kwargs.items():
            rec_locs = val.to_records(index=False)
            locs_file.create_dataset(key, data=rec_locs)
        written, embedded = _embed_metadata(locs_file, info)
    _write_sidecar(path, written, embedded)


def save_locs(
    path: str,
    locs: pd.DataFrame,
    info: list[dict],
    *,
    render_index: bool | str | object = "auto",
) -> None:
    """Save localization data to an HDF5 file.

    The localizations are written with float32 floating-point columns
    and a uint32 ``frame`` (see ``lib.ensure_sanity``). The file records
    the format version (``LOCS_FORMAT_VERSION``) and the Picasso version
    in its root attributes, see ``get_format_version``. The metadata is
    embedded in the file and, depending on the user settings, also saved
    as a .yaml file next to it; an existing .yaml file there is always
    overwritten, since it takes precedence when loading (see
    ``load_info``).

    Parameters
    ----------
    path : str
        The path where the localization data will be saved.
    locs : pd.DataFrame
        The localization data to be saved.
    info : list of dict
        Metadata information to be saved alongside the localization
        data.
    render_index : {"auto", True, False} or spatial_index.RenderIndexPyramid
        Whether to store the spatial index (the render pyramid, see
        ``picasso.spatial_index``) in the file as the group
        ``/render_index``, so Render can skip building it when the file
        is opened. ``"auto"`` (default) stores it for files of at least
        ``spatial_index.PERSIST_MIN_LOCS`` localizations, ``True``
        always, ``False`` never; a pyramid of these very rows (in this
        order) is stored as given. Files carrying the group are read by
        older Picasso versions as before.
    """
    locs = lib.ensure_sanity(locs, info)
    pyramid = _render_index_to_save(locs, info, render_index)
    # locs.to_hdf(path, key="locs", mode="w", format="fixed")
    # cannot use to_hdf for backward compatibility with older Picasso
    rec_locs = locs.to_records(index=False)
    with h5py.File(path, "w") as locs_file:
        _write_format_attrs(locs_file)
        locs_file.create_dataset("locs", data=rec_locs)
        written, embedded = _embed_metadata(locs_file, info)
        if pyramid is not None:
            from . import spatial_index

            spatial_index.save_render_index(locs_file, pyramid)
    _write_sidecar(path, written, embedded)


def _write_sidecar(path: str, info: list[dict], embedded: bool) -> None:
    """Write the .yaml metadata file next to the HDF5 file ``path``.

    Written if the user settings ask for it (``Save metadata in .yaml``),
    if the metadata could not be embedded in the HDF5 file, or if a .yaml
    file is already there: it takes precedence over the embedded
    metadata when loading (see ``load_info``), so a stale one would hide
    the metadata just saved.
    """
    info_path = os.path.splitext(path)[0] + ".yaml"
    if _save_metadata_in_yaml() or not embedded or os.path.exists(info_path):
        save_info(info_path, info)


def _write_format_attrs(hdf_file: h5py.File) -> None:
    """Record the format version and the Picasso version in the root
    attributes of an open localization file, see
    ``get_format_version``."""
    hdf_file.attrs[FORMAT_VERSION_ATTR] = LOCS_FORMAT_VERSION
    hdf_file.attrs[PICASSO_VERSION_ATTR] = __version__


def _read_root_attrs(path: str, names: tuple[str, ...]) -> dict:
    """The root attributes ``names`` of an HDF5 file that has them; an
    empty dict if the file cannot be opened (the caller reports that
    when reading the localizations)."""

    def read(**kwargs) -> dict:
        with h5py.File(path, "r", **kwargs) as hdf_file:
            return {
                name: hdf_file.attrs[name]
                for name in names
                if name in hdf_file.attrs
            }

    try:
        return read()
    except OSError:
        # HDF5 files on network storage can fail to open with the default
        # file locking, see _load_info_from_hdf5
        try:
            return read(locking=False)
        except OSError:
            return {}


def _parse_format_version(value, path: str = "") -> tuple[int, int]:
    """``(major, minor)`` of a format version ``"MAJOR.MINOR"``."""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    match = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", str(value))
    if match is None:
        raise FileFormatError(
            f"{path or 'The file'} records the format version {value!r}, "
            "which is not of the form MAJOR.MINOR."
        )
    return int(match.group(1)), int(match.group(2))


def get_format_version(path: str) -> tuple[int, int] | None:
    """Version of the format of a localization file.

    The version is stored by ``save_locs`` as the root attribute
    ``picasso_format`` (``FORMAT_VERSION_ATTR``), next to
    ``picasso_version``, the version of Picasso that wrote the file. See
    ``LOCS_FORMAT_VERSION`` for what the major and minor versions mean.

    Parameters
    ----------
    path : str
        Path to the .hdf5 localization file.

    Returns
    -------
    version : tuple of int or None
        ``(major, minor)``, e.g. ``(1, 0)``. None for files that record
        no version: those written before Picasso 1.0 and by other
        software.

    Raises
    ------
    FileFormatError
        If the recorded version is not of the form ``"MAJOR.MINOR"``.

    Examples
    --------
    >>> from picasso import io
    >>> io.get_format_version("movie_locs.hdf5")
    (1, 0)
    """
    value = _read_root_attrs(path, (FORMAT_VERSION_ATTR,)).get(
        FORMAT_VERSION_ATTR
    )
    if value is None:
        return None
    return _parse_format_version(value, path)


def check_format_version(
    version, path: str = "", *, kind: str = "file"
) -> tuple[int, int] | None:
    """Check that Picasso can read a file of the given format version.

    Every file Picasso writes records the version of its format (see
    ``FORMAT_VERSION_ATTR``). A file of a newer major version was
    written by a newer Picasso that changed the meaning of its content,
    so reading it as the current format would give wrong results. The
    loaders of Picasso run this check; call it when reading such a file
    yourself, e.g., a .yaml file loaded with ``load_yaml``.

    Parameters
    ----------
    version : str, bytes or None
        The version recorded in the file, ``"MAJOR.MINOR"``, e.g., the
        value of the key ``picasso_format`` of a .yaml file. None for
        files without the marker (written before Picasso 1.0).
    path : str, optional
        The file, named in the error. Default is "", i.e., not named.
    kind : str, optional
        What the file is, named in the error, e.g., "picks file".
        Default is "file".

    Returns
    -------
    version : tuple of int or None
        ``(major, minor)``, e.g. ``(1, 0)``. None if ``version`` is
        None.

    Raises
    ------
    FileFormatError
        If the version is of a newer major version than
        ``FORMAT_VERSION``, or not of the form ``"MAJOR.MINOR"``.

    Examples
    --------
    >>> from picasso import io
    >>> picks = io.load_yaml("movie_locs_picks.yaml")
    >>> io.check_format_version(
    ...     picks.get(io.FORMAT_VERSION_ATTR),
    ...     "movie_locs_picks.yaml",
    ...     kind="picks file",
    ... )
    (1, 0)
    """
    if version is None:
        return None
    version = _parse_format_version(version, path)
    _refuse_newer_format(version, path, kind)
    return version


def _refuse_newer_format(
    version: tuple[int, int],
    path: str,
    kind: str,
    writer: str | None = None,
) -> None:
    """Raise ``FileFormatError`` if the format ``version`` of the
    ``kind`` file ``path`` (written by Picasso ``writer``, if known) is
    of a newer major version than ``FORMAT_VERSION``."""
    supported = _parse_format_version(FORMAT_VERSION)
    if version[0] <= supported[0]:
        return
    written_by = f", written by Picasso {writer}" if writer else ""
    raise FileFormatError(
        f"{path or 'The file'} is in the {kind} format "
        f"{version[0]}.{version[1]}{written_by}. This version of "
        f"Picasso ({__version__}) reads the formats up to "
        f"{supported[0]}.x. Please update Picasso to open the file. "
        f"See {docs_url('files.html#files-format-versions')}"
    )


def _check_format_version(path: str) -> tuple[int, int] | None:
    """Format version of the localization file ``path`` (None for files
    written before Picasso 1.0), refusing a newer major version.

    Raises
    ------
    FileFormatError
        If the file is in a format of a newer major version than
        ``LOCS_FORMAT_VERSION``, i.e., written by a newer Picasso that
        changed the meaning of its content.
    """
    attrs = _read_root_attrs(path, (FORMAT_VERSION_ATTR, PICASSO_VERSION_ATTR))
    if FORMAT_VERSION_ATTR not in attrs:
        return None
    version = _parse_format_version(attrs[FORMAT_VERSION_ATTR], path)
    writer = attrs.get(PICASSO_VERSION_ATTR)
    if isinstance(writer, bytes):
        writer = writer.decode("utf-8", errors="replace")
    _refuse_newer_format(version, path, "localization file", writer)
    return version


def _rename_legacy_columns(locs: pd.DataFrame) -> pd.DataFrame:
    """``locs`` with the column ``likelihood`` (the name of the
    log-likelihood column before Picasso 0.11) renamed ``log_likelihood``."""
    if "likelihood" in locs.columns and "log_likelihood" not in locs.columns:
        locs = locs.rename(columns={"likelihood": "log_likelihood"})
    return locs


def _upgrade_legacy_locs(
    locs: pd.DataFrame,
    info: list[dict],
    pixelsize: float | None,
    path: str,
) -> tuple[pd.DataFrame, list[dict]]:
    """A table (localizations, cluster centers, pick properties) and its
    metadata from a file written before Picasso 1.0 in the current
    format: lengths in camera pixels become nm (see
    ``picasso.legacy``) and the column ``likelihood`` becomes
    ``log_likelihood``. The conversion is logged.

    Raises
    ------
    MissingPixelsizeError
        If neither ``pixelsize`` nor the metadata give the pixel size.
    """
    from . import legacy

    locs = _rename_legacy_columns(locs)
    pixelsize = _legacy_pixelsize(pixelsize, info, path)
    _log.info(
        "%s was written before Picasso 1.0; its lengths are converted from "
        "camera pixels to nm with a camera pixel size of %g nm.",
        path,
        pixelsize,
    )
    locs = legacy.locs_to_nm(locs, pixelsize, copy=False)
    info = legacy.info_to_nm(
        info, pixelsize, columns=locs.columns, source=path
    )
    return locs, info


#: Picasso version since which a dark time counts the frames without
#: signal, one frame fewer than before (see ``postprocess.dark_times``)
_DARK_TIMES_CHANGED = (0, 11, 3)


def _version_tuple(text) -> tuple[int, int, int] | None:
    """``(major, minor, patch)`` of the first version number in ``text``,
    e.g. ``"Picasso v0.9.6 Dark"``; None if there is none."""
    match = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", str(text))
    if match is None:
        return None
    return tuple(int(part or 0) for part in match.groups())


def _dark_times_version(info: list[dict]) -> tuple[int, int, int] | None:
    """Picasso version of the newest metadata entry recording that dark
    times were computed (``picasso dark``), or None if there is none or
    it names no version."""
    for entry in reversed(info):
        if not isinstance(entry, dict):
            continue
        step = entry.get("Step")
        generated_by = str(entry.get("Generated by", ""))
        if step == "Dark" or (
            step is None and re.search(r"\bDark\b", generated_by)
        ):
            return _version_tuple(entry.get("Picasso version", generated_by))
    return None


def _check_dark_times(
    locs: pd.DataFrame,
    info: list[dict],
    format_version: tuple[int, int] | None,
    path: str,
) -> None:
    """Warn if the dark times of ``locs`` may follow the convention of
    Picasso before 0.11.3, when they were one frame longer: the metadata
    records them as computed by such a version, or the file was written
    before Picasso 1.0 and does not say."""
    if "dark" not in locs.columns:
        return
    version = _dark_times_version(info)
    if version is None and format_version is not None:
        return  # computed by other software, which Picasso cannot judge
    if version is None or version < _DARK_TIMES_CHANGED:
        _log.warning(
            "%s: the dark times (column 'dark') may have been computed "
            "before Picasso 0.11.3, when dark times were one frame longer "
            "than now. Compute them again (e.g., picasso dark) before "
            "comparing them with dark times computed now.",
            path,
        )


def validate_locs(
    locs: pd.DataFrame,
    info: list[dict] | dict,
    *,
    path: str | None = None,
) -> None:
    """Check that localizations and their metadata meet the minimum
    requirements of the Picasso format.

    The localizations need the columns ``MINIMUM_COLUMNS`` (``frame``,
    ``x``, ``y``, ``lpx`` and ``lpy``, lengths in nm) and the metadata
    the keys ``MINIMUM_METADATA_KEYS`` (``Width``, ``Height`` and
    ``Frames``, the size of the movie in camera pixels and frames, and
    ``Pixelsize``, the camera pixel size in nm); frames count from 0.
    Called by ``load_locs``, so files of other software can be checked
    before they are opened in Picasso.

    Parameters
    ----------
    locs : pd.DataFrame
        Localizations.
    info : list of dict or dict
        Their metadata.
    path : str or None, optional
        The file the localizations come from, named in the error
        message. Default is None.

    Raises
    ------
    FileFormatError
        If a column or a metadata key is missing, or if frames are
        negative. ``MissingPixelsizeError`` (a ``FileFormatError``) if
        ``Pixelsize`` is the only thing missing, so GUIs can ask for it.
    """
    source = path if path is not None else "The localizations"
    missing_columns = [c for c in MINIMUM_COLUMNS if c not in locs.columns]
    missing_keys = [
        key
        for key in MINIMUM_METADATA_KEYS
        if lib.get_from_metadata(info, key) is None
    ]
    problems = []
    if missing_columns:
        names = ", ".join(f"'{c}'" for c in missing_columns)
        noun = "column" if len(missing_columns) == 1 else "columns"
        problems.append(f"the {noun} {names}")
    if missing_keys:
        names = ", ".join(f"'{key}'" for key in missing_keys)
        noun = "key" if len(missing_keys) == 1 else "keys"
        problems.append(f"the metadata {noun} {names}")
    if missing_keys == ["Pixelsize"] and not missing_columns:
        # the one key a user can supply on the spot (GUIs ask for it)
        raise MissingPixelsizeError(
            f"{source} lacks the metadata key 'Pixelsize', the camera pixel "
            "size in nm. Pass pixelsize (nm) or add it to the metadata. See "
            f"{docs_url('files.html#files-minimum-requirements')}"
        )
    if problems:
        raise FileFormatError(
            f"{source} lacks {' and '.join(problems)}. Localization files "
            "need the columns frame, x, y, lpx and lpy (positions and "
            "precisions in nm) and the metadata keys Width, Height and "
            "Frames (camera pixels, frames) and Pixelsize (nm). See "
            f"{docs_url('files.html#files-minimum-requirements')}"
        )
    frame = locs["frame"].to_numpy()
    # unsigned frames, as Picasso writes them, need no check
    n_negative = 0 if frame.dtype.kind == "u" else np.count_nonzero(frame < 0)
    if n_negative:
        raise FileFormatError(
            f"{source} holds {n_negative:,} localizations with negative "
            "frame numbers; frames count from 0 for the first frame."
        )


# attribute of the ``logging.LogRecord`` of the warning about the
# localizations dropped while a file is loaded: the fraction dropped
_DROPPED_FRACTION_ATTR = "dropped_fraction"


def _report_dropped_locs(
    locs: pd.DataFrame,
    kept: pd.DataFrame,
    info: list[dict],
    path: str,
) -> None:
    """Warn if ``lib.ensure_sanity`` dropped localizations of the file
    ``path`` while loading it (``locs`` as read, ``kept`` as returned),
    hinting at a wrong pixel size or canvas if most lie beyond the field
    of view."""
    n_dropped = len(locs) - len(kept)
    if n_dropped == 0:
        return
    width, height = lib.field_of_view(info)
    message = (
        f"{n_dropped:,} of {len(locs):,} localizations in {path} were not "
        "loaded: they have missing or infinite values, lie outside the "
        f"field of view ({width:,.0f} x {height:,.0f} nm) "
        "or have negative values (e.g., coordinates or precisions)."
    )
    x = locs["x"].to_numpy()
    y = locs["y"].to_numpy()
    with np.errstate(invalid="ignore"):
        n_outside = int(np.count_nonzero((x >= width) | (y >= height)))
    if n_outside > len(locs) / 2:
        message += (
            f" Most of them lie beyond the field of view: x reaches "
            f"{np.nanmax(x):,.1f} and y {np.nanmax(y):,.1f} nm. Since "
            "Picasso 1.0, x and y are in nm, and a file without the "
            "picasso_format attribute is taken to be in camera pixels, "
            "i.e., multiplied by Pixelsize: a file written in nm by other "
            "software needs the attribute (see "
            f"{docs_url('files.html#files-legacy')}). Else Width, Height "
            "or Pixelsize in the metadata are too small."
        )
    # the fraction lets a GUI skip the warning for a few dropped
    # localizations (see Render's ``Dropped localizations warning (%)``)
    _log.warning(
        message, extra={_DROPPED_FRACTION_ATTR: n_dropped / len(locs)}
    )


def _render_index_to_save(locs: pd.DataFrame, info: list[dict], render_index):
    """The pyramid ``save_locs`` stores for ``locs`` (already sanitized,
    in file order), or None. See ``save_locs`` for the choices."""
    from . import spatial_index

    if render_index is False or render_index is None:
        return None
    if isinstance(render_index, spatial_index.RenderIndexPyramid):
        return render_index
    if render_index == "auto" and len(locs) < spatial_index.PERSIST_MIN_LOCS:
        return None
    if render_index is not True and render_index != "auto":
        raise ValueError(
            "render_index must be 'auto', True, False or a "
            f"RenderIndexPyramid, not {render_index!r}"
        )
    return spatial_index.build_render_index(locs, info)  # None w/o FOV size


def _raise_if_truncated(path: str, error: OSError) -> None:
    """Re-raise an HDF5 open error as a readable "file is incomplete".

    HDF5 refuses to open a file whose size on disk is smaller than the
    size recorded in its superblock and reports this as a ``truncated
    file: ... stored_eof = N`` message. Such a file is almost always
    still being downloaded, copied or written by another program, which
    the raw HDF5 message does not convey. Errors of any other kind, and
    files that are not in fact short, are left to the caller.

    Parameters
    ----------
    path : str
        The path to the HDF5 file that could not be opened.
    error : OSError
        The error raised by ``h5py`` when opening ``path``.

    Raises
    ------
    OSError
        If ``path`` is shorter than the size recorded in its superblock.
    """
    match = re.search(r"stored_eof\s*=\s*(\d+)", str(error))
    if match is None:
        return
    expected = int(match.group(1))
    actual = os.path.getsize(path)
    if actual >= expected:
        return
    raise OSError(
        f"File {path} is incomplete: {actual:,} bytes on disk, "
        f"{expected:,} bytes expected. It may still be downloading, "
        "copying, or being written by another program."
    ) from error


def _read_locs_dataset(path: str, progress: lib.Progress) -> pd.DataFrame:
    """Read the ``locs`` dataset of an .hdf5 file in row blocks.

    Picasso writes the localizations as a single h5py compound dataset
    (see ``save_locs``), which is read here one block of rows at a time
    so that ``progress`` can report - and, by raising
    ``lib.OperationCanceled``, abort - a long read. Files whose ``locs``
    node is not such a dataset (e.g. written by
    ``pandas.DataFrame.to_hdf``) fall back to ``pandas.read_hdf``, which
    reads them in one go.

    Parameters
    ----------
    path : str
        The path to the HDF5 file containing localization data.
    progress : lib.Progress
        Normalized progress tracker (see ``lib.normalize_progress``).
        Reports the phase "Loading localizations" over the
        localizations, after each block of rows (a busy indicator for
        the pandas fallback, ending at the number of localizations).

    Returns
    -------
    locs : pd.DataFrame
        The localization data read from the file.
    """
    BLOCK_SIZE = LOCS_BLOCK_SIZE
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File {path} does not exist.")
    try:
        locs_file = h5py.File(path, "r")
    except OSError as error:
        _raise_if_truncated(path, error)
        raise
    with locs_file:
        if "locs" not in locs_file:
            raise KeyError(f"File: {path} does not contain a 'locs' dataset.")
        dataset = locs_file["locs"]

        # Only Picasso compound datasets can be read block-wise with h5py.
        if isinstance(dataset, h5py.Dataset):
            names = getattr(dataset.dtype, "names", None)

            if names is not None:
                n_locs = len(dataset)
                lib.start_phase(
                    progress, "Loading localizations", n_locs, unit="loc"
                )
                # fill one contiguous array per column, such that no copy of
                # the whole dataset is needed to build the DataFrame
                columns = {
                    name: np.empty(n_locs, dtype=dataset.dtype[name])
                    for name in names
                }
                for start in range(0, max(n_locs, 1), BLOCK_SIZE):
                    stop = min(start + BLOCK_SIZE, n_locs)
                    block = dataset[start:stop]
                    for name in names:
                        columns[name][start:stop] = block[name]
                    progress.set_value(stop)
                return pd.DataFrame(columns, copy=False)

    # Non-compound HDF5 layouts are handled by PyTables/pandas.
    lib.start_phase(progress, "Loading localizations", 0, unit="loc")
    locs = pd.read_hdf(path, key="locs")
    progress.setMaximum(len(locs))
    progress.set_value(len(locs))
    return locs


def load_locs(
    path: str,
    *,
    pixelsize: float | None = None,
    progress: lib.Progress | Literal["console"] | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Load localization data from an HDF5 file.

    The file is checked against the Picasso format: a file of a newer,
    incompatible format version (see ``get_format_version``) and a file
    without the required columns or metadata keys (see
    ``validate_locs``) raise ``FileFormatError``. Files written before
    Picasso 1.0 are brought to the current format: their lengths,
    stored in camera pixels, are converted to nm with the ``Pixelsize``
    of the metadata or ``pixelsize`` (see ``picasso.legacy``), and the
    column ``likelihood`` becomes ``log_likelihood``. Localizations with
    missing or infinite values, outside the field of view or with
    negative values are dropped (see ``lib.ensure_sanity``) with a
    warning logged by the ``picasso.io`` logger.

    The metadata is read from the .yaml file next to the HDF5 file if
    there is one, else from the HDF5 file itself, see ``load_info``.

    Parameters
    ----------
    path : str
        The path to the HDF5 file containing localization data.
    pixelsize : float, optional
        Camera pixel size in nm, used only for files written before
        Picasso 1.0 whose metadata does not record it. Default is None.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports "Loading localizations" over
        the localizations, after each block of a million; a tracker
        that raises ``lib.OperationCanceled`` aborts the read. Default
        is None.

    Returns
    -------
    locs : pd.DataFrame
        The localization data loaded from the file.
    info : list[dict]
        Metadata information loaded from the file, typically a list of
        dictionaries containing various metadata fields.

    Raises
    ------
    ValueError
        If the file path ends with ".csv", indicating that it is a
        ThunderSTORM .csv file, which should be loaded using
        picasso.io.import_ts instead.
    KeyError
        If the "locs" dataset is not found in the HDF5 file, indicating
        that the file does not contain the expected localization data.
    FileFormatError
        If the file is of a newer major format version, lacks required
        columns or metadata keys, or holds negative frame numbers.
    MissingPixelsizeError
        If the file was written before Picasso 1.0 and neither its
        metadata nor ``pixelsize`` give the camera pixel size.

    Examples
    --------
    >>> from picasso import io
    >>> locs, info = io.load_locs("movie_locs.hdf5")
    >>> locs, info = io.load_locs("old_locs.hdf5", pixelsize=130)  # 0.x file
    """
    _check_path_length(path)
    if path.endswith(".csv"):
        raise ValueError(
            "If you wish to load a ThunderSTORM .csv file, use "
            "picasso.io.import_ts instead."
        )
    # checked first, so a file of a newer format is not read in full
    format_version = _check_format_version(path)
    with lib.tracked_progress(
        progress, "Loading localizations", unit="loc"
    ) as progress:
        locs = _read_locs_dataset(path, progress)
    info = load_info(path)
    # validated before the conversion, so that every missing column and
    # key is named at once; a pixel size given for a legacy file counts
    check_info = info
    if format_version is None and pixelsize is not None:
        check_info = info + [{"Pixelsize": float(pixelsize)}]
    validate_locs(locs, check_info, path=path)
    if format_version is None:
        locs, info = _upgrade_legacy_locs(locs, info, pixelsize, path)
    _check_dark_times(locs, info, format_version, path)
    kept = lib.ensure_sanity(locs, info)
    _report_dropped_locs(locs, kept, info, path)
    return kept, info


def save_identifications(
    path: str, identifications: pd.DataFrame, info: list[dict]
) -> None:
    """Save spot identifications to an HDF5 file.

    Parameters
    ----------
    path : str
        The path where the identifications will be saved.
    identifications : pd.DataFrame
        The identifications to be saved (typically with columns
        ``frame``, ``x``, ``y``, ``net_gradient``, ``n_id``; the
        wavelet identification has no ``net_gradient``).
    info : list of dict
        Metadata information to be saved alongside the identifications.
    """
    # cannot use df.to_hdf for backward compatibility with older Picasso
    rec_ids = identifications.to_records(index=False)
    with h5py.File(path, "w") as ids_file:
        _write_format_attrs(ids_file)
        ids_file.create_dataset("identifications", data=rec_ids)
        written, embedded = _embed_metadata(ids_file, info)
    _write_sidecar(path, written, embedded)


def load_identifications(path: str) -> tuple[pd.DataFrame, list[dict]]:
    """Load spot identifications from an HDF5 file.

    Parameters
    ----------
    path : str
        The path to the HDF5 file containing the identifications.

    Returns
    -------
    identifications : pd.DataFrame
        The identifications loaded from the file.
    info : list[dict]
        Metadata information loaded from the accompanying YAML file.

    Raises
    ------
    KeyError
        If the "identifications" dataset is not found in the HDF5 file.
    OSError
        If the file is not an HDF5 file.
    """
    _check_path_length(path)
    import tables

    try:
        identifications = pd.read_hdf(path, key="identifications")
    except KeyError as error:
        raise KeyError(
            f"File: {path} does not contain an 'identifications' dataset."
        ) from error
    except tables.HDF5ExtError as error:
        raise OSError(f"File: {path} is not an HDF5 file.") from error
    info = load_info(path)
    return identifications, info


def load_filter(
    path: str, pixelsize: float | None = None
) -> tuple[pd.DataFrame, list[dict]]:
    """Load localization data from an HDF5 file, checking for different
    possible keys for the localization data. This function is used to
    handle files that may contain localization data under the keys
    'locs' or 'groups'.

    Files of a newer, incompatible format version are refused and
    those written before Picasso 1.0 are brought to the current format
    (lengths in nm), as in ``load_locs``. Unlike there, the columns are
    not checked, so tables of any kind can be opened.

    Parameters
    ----------
    path : str
        The path to the HDF5 file containing localization data.
    pixelsize : float, optional
        Camera pixel size in nm, used only for files written before
        Picasso 1.0 whose metadata does not record it. Default is None.

    Returns
    -------
    locs : pd.DataFrame
        The localization data loaded from the file.
    info : list[dict]
        Metadata information loaded from the file, typically a list of
        dictionaries containing various metadata fields.

    Raises
    ------
    FileFormatError
        If the file is of a newer major format version.
    MissingPixelsizeError
        If the file was written before Picasso 1.0 and neither its
        metadata nor ``pixelsize`` give the camera pixel size.
    """
    _check_path_length(path)
    format_version = _check_format_version(path)
    try:
        locs = pd.read_hdf(path, key="locs")
        info = load_info(path)
    except KeyError:
        locs = pd.read_hdf(path, key="groups")
        info = load_info(path)
    if format_version is None:
        locs, info = _upgrade_legacy_locs(locs, info, pixelsize, path)
    return locs, info


def export_txt_imagej(
    path: str, locs: pd.DataFrame, info: list[dict] | None = None
) -> None:
    """Export localizations to a text file compatible with ImageJ: the
    columns ``frame``, ``x`` and ``y`` (nm) without a header.

    Parameters
    ----------
    path : str
        The path where the text file will be saved.
    locs : pd.DataFrame
        The localization data to be exported.
    info : list of dicts, optional
        Metadata dictionaries. Ignored but kept for compatibility with
        other export functions.
    """
    loctxt = locs[["frame", "x", "y"]]
    # Binary handle, as in the other .txt exporters: a text-mode handle would
    # translate the newline of the explicit "\r\n" as well, writing "\r\r\n".
    with open(path, "wb") as f:
        np.savetxt(
            f,
            loctxt.to_records(index=False),
            fmt=["%.1i", "%.5f", "%.5f"],
            newline="\r\n",
            delimiter="   ",
        )


def export_txt_nis(path: str, locs: pd.DataFrame, info: list[dict]) -> None:
    """Export localizations as .txt for NIS (lengths in nm).

    Parameters
    ----------
    path : str
        The path where the text file will be saved.
    locs : pd.DataFrame
        The localization data to be exported.
    info : list of dicts
        Metadata dictionaries. Ignored but kept for compatibility with
        other export functions.
    """
    z_header = b"X\tY\tZ\tChannel\tWidth\tBG\tLength\tArea\tFrame\r\n"
    fmt_z = [
        "%.2f",
        "%.2f",
        "%.2f",
        "%.i",
        "%.2f",
        "%.i",
        "%.i",
        "%.i",
        "%.i",
    ]
    header = b"X\tY\tChannel\tWidth\tBG\tLength\tArea\tFrame\r\n"
    fmt = [
        "%.2f",
        "%.2f",
        "%.i",
        "%.2f",
        "%.i",
        "%.i",
        "%.i",
        "%.i",
    ]
    columns_original = [
        "x",
        "y",
        "z",
        "sx",
        "bg",
        "photons",
        "frame",
    ]
    if "z" not in locs.columns:
        columns_original.remove("z")
    loctxt = locs[columns_original].copy()
    loctxt["frame"] += 1
    loctxt["Channel"] = 1
    loctxt["Length"] = 1
    loctxt["bg"] = loctxt["bg"].round().astype(int)
    loctxt["photons"] = loctxt["photons"].round().astype(int)
    if "z" in locs.columns:
        header = z_header
        fmt = fmt_z
    with open(path, "wb") as f:
        f.write(header)
        np.savetxt(
            f,
            loctxt.to_numpy(),
            fmt=fmt,
            newline="\r\n",
            delimiter="\t",
        )


def export_xyz_chimera(
    path: str, locs: pd.DataFrame, info: list[dict]
) -> None:
    """Export localizations as .xyz for CHIMERA. The file contains
    only x, y, z (nm). Raise a warning if no z coordinate found.

    Parameters
    ----------
    path : str
        The path where the xyz file will be saved.
    locs : pd.DataFrame
        The localization data to be exported.
    info : list of dicts
        Metadata dictionaries. Ignored but kept for compatibility with
        other export functions.
    """
    if "z" in locs.columns:
        loctxt = locs[["x", "y", "z"]].copy()
        loctxt["molecule"] = 1
        loctxt = loctxt[["molecule", "x", "y", "z"]]
        with open(path, "wb") as f:
            f.write(b"Molecule export\r\n")
            np.savetxt(
                f,
                loctxt.to_numpy(),
                fmt=["%i", "%.5f", "%.5f", "%.5f"],
                newline="\r\n",
                delimiter="\t",
            )
    else:
        warnings.warn(
            "No z coordinate found in localizations; cannot export"
            " to .xyz for CHIMERA."
        )


def export_3d_visp(path: str, locs: pd.DataFrame, info: list[dict]) -> None:
    """Export localizations as .3d for ViSP (lengths in nm). Show a
    warning if no z coordinate found.

    Parameters
    ----------
    path : str
        The path where the 3d file will be saved.
    locs : pd.DataFrame
        The localization data to be exported.
    info : list of dicts
        Metadata dictionaries. Ignored but kept for compatibility with
        other export functions.
    """
    if "z" in locs.columns:
        loctxt = locs[["x", "y", "z", "photons", "frame"]].copy()
        loctxt["frame"] = loctxt["frame"].astype(int)
        with open(path, "wb") as f:
            np.savetxt(
                f,
                loctxt.to_records(index=False),
                fmt=["%.1f", "%.1f", "%.1f", "%.1f", "%d"],
                newline="\r\n",
            )
    else:
        warnings.warn(
            "No z coordinate found in localizations; cannot export "
            "to .3d for ViSP."
        )


def export_thunderstorm(
    path: str, locs: pd.DataFrame, info: list[dict]
) -> None:
    """Export localizations as .csv for ThunderSTORM (lengths in nm, as
    in Picasso).

    Parameters
    ----------
    path : str
        The path where the csv file will be saved.
    locs : pd.DataFrame
        The localization data to be exported.
    info : list of dicts
        Metadata dictionaries. Ignored but kept for compatibility with
        other export functions.
    """
    columns_original = [
        "frame",
        "x",
        "y",
        "sx",
        "sy",
        "photons",
        "bg",
        "lpx",
        "lpy",
    ]
    if "z" in locs.columns:
        columns_original.append("z")
    if "len" in locs.columns:
        columns_original.append("len")
    loctxt = locs[columns_original].copy()

    # add the columns
    loctxt["photons"] = loctxt["photons"].astype(np.int32)
    loctxt["bg"] = loctxt["bg"].astype(np.int32)
    loctxt["id"] = np.arange(len(loctxt), dtype=np.int32)
    loctxt["bkgstd [photon]"] = 0
    loctxt["uncertainty_xy [nm]"] = (loctxt["lpx"] + loctxt["lpy"]) / 2
    column_mapper = {
        "x": "x [nm]",
        "y": "y [nm]",
        "sx": "sigma1 [nm]",
        "sy": "sigma2 [nm]",
        "photons": "intensity [photon]",
        "bg": "offset [photon]",
    }
    if "z" in loctxt.columns:
        column_mapper["z"] = "z [nm]"
    if "len" in loctxt.columns:
        loctxt.rename(columns={"len": "detections"}, inplace=True)
    loctxt.rename(columns=column_mapper, inplace=True)
    loctxt.drop(columns=["lpx", "lpy"], inplace=True)
    # change the order of columns
    columns_final = [
        "id",
        "frame",
        "x [nm]",
        "y [nm]",
        "z [nm]",
        "sigma1 [nm]",
        "sigma2 [nm]",
        "intensity [photon]",
        "offset [photon]",
        "bkgstd [photon]",
        "uncertainty_xy [nm]",
        "detections",
    ]
    if "z [nm]" not in loctxt.columns:
        columns_final.remove("z [nm]")
        columns_final.remove("sigma2 [nm]")
        columns_final[4] = "sigma [nm]"
        loctxt.rename(
            columns={"sigma1 [nm]": "sigma [nm]"},
            inplace=True,
        )
        loctxt.drop(columns=["sigma2 [nm]"], inplace=True)
    if "detections" not in loctxt.columns:
        columns_final.remove("detections")
    loctxt = loctxt[columns_final]
    # save
    loctxt.to_csv(path, index=False)


def _sanitize_column_name(name: str) -> str:
    """Convert an arbitrary column name to a valid identifier (e.g.,
    ``"uncertainty_z [nm]"`` -> ``"uncertainty_z_nm"``) so it survives
    saving as an HDF5 structured array and attribute-style access."""
    name = re.sub(r"\W+", "_", name.strip()).strip("_")
    if not name:
        name = "column"
    if name[0].isdigit():
        name = "_" + name
    return name


def _canvas_pixels(values, pixelsize: float) -> int:
    """The number of camera pixels that holds coordinates ``values``
    (nm): ``floor(max / pixelsize) + 1``, since ``lib.ensure_sanity``
    keeps coordinates strictly below the canvas size; at least 1."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return 1
    return max(1, int(np.floor(values.max() / float(pixelsize))) + 1)


#: Columns of a 2D ThunderSTORM .csv file that ``import_ts`` needs.
_TS_COLUMNS = (
    "frame",
    "x [nm]",
    "y [nm]",
    "intensity [photon]",
    "offset [photon]",
    "uncertainty_xy [nm]",
    "sigma [nm]",
)

#: Columns of a 3D ThunderSTORM .csv file that ``import_ts`` needs.
_TS_COLUMNS_3D = (
    "frame",
    "x [nm]",
    "y [nm]",
    "z [nm]",
    "intensity [photon]",
    "offset [photon]",
    "uncertainty_xy [nm]",
    "sigma1 [nm]",
    "sigma2 [nm]",
)


def import_ts(path: str, pixelsize: float) -> tuple[pd.DataFrame, list[dict]]:
    """Import localization data from a ThunderSTORM .csv file.

    Columns that do not map onto predefined Picasso fields are kept
    (numeric columns only), with their names sanitized to valid
    identifiers.

    Parameters
    ----------
    path : str
        The path to the ThunderSTORM .csv file.
    pixelsize : float
        Camera pixel size in nm, recorded in the metadata; the field of
        view (``Width`` and ``Height``, camera pixels) is derived from
        the coordinates with it.

    Returns
    -------
    locs : pd.DataFrame
        The localization data imported from the file (lengths in nm, as
        in ThunderSTORM).
    info : list of dicts
        Minimal metadata information.
    """
    _check_path_length(path)
    expected_columns = list(_TS_COLUMNS)
    expected_columns_z = list(_TS_COLUMNS_3D)
    data = pd.read_csv(path)
    if "z [nm]" in data.columns:
        if not all([col in data.columns for col in expected_columns_z]):
            raise ValueError(
                "Expected columns for 3D ThunderSTORM .csv: "
                f"{expected_columns_z}. Found: {list(data.columns)}."
            )
    else:
        if not all([col in data.columns for col in expected_columns]):
            raise ValueError(
                "Expected columns for 2D ThunderSTORM .csv: "
                f"{expected_columns}. Found: {list(data.columns)}."
            )
    frames = data["frame"].astype(int)
    # make sure frames start at zero:
    frames = frames - np.min(frames)
    x = data["x [nm]"]
    y = data["y [nm]"]
    photons = data["intensity [photon]"].astype(int)

    bg = data["offset [photon]"].astype(int)
    lpx = data["uncertainty_xy [nm]"]
    lpy = data["uncertainty_xy [nm]"]

    if "z [nm]" in data.columns:
        z = data["z [nm]"]
        sx = data["sigma1 [nm]"]
        sy = data["sigma2 [nm]"]
        locs = pd.DataFrame(
            {
                "frame": frames.astype(np.uint32),
                "x": x.astype(np.float32),
                "y": y.astype(np.float32),
                "z": z.astype(np.float32),
                "photons": photons.astype(np.float32),
                "sx": sx.astype(np.float32),
                "sy": sy.astype(np.float32),
                "bg": bg.astype(np.float32),
                "lpx": lpx.astype(np.float32),
                "lpy": lpy.astype(np.float32),
            }
        )
    else:
        sx = data["sigma [nm]"]
        sy = data["sigma [nm]"]
        locs = pd.DataFrame(
            {
                "frame": frames.astype(np.uint32),
                "x": x.astype(np.float32),
                "y": y.astype(np.float32),
                "photons": photons.astype(np.float32),
                "sx": sx.astype(np.float32),
                "sy": sy.astype(np.float32),
                "bg": bg.astype(np.float32),
                "lpx": lpx.astype(np.float32),
                "lpy": lpy.astype(np.float32),
            }
        )

    # Keep any additional (non-predefined) numeric columns from the
    # input file.
    used_columns = set(expected_columns) | set(expected_columns_z)
    for name in data.columns:
        if name in used_columns:
            continue
        values = data[name]
        if not pd.api.types.is_numeric_dtype(values):
            continue
        new_name = _sanitize_column_name(name)
        if new_name in locs.columns:
            continue
        if pd.api.types.is_float_dtype(values):
            values = values.astype(np.float32)
        locs[new_name] = values

    locs.sort_values(kind="quicksort", by="frame", inplace=True)

    img_info = lib.step_info("csv2hdf")
    img_info["File"] = path
    img_info["Frames"] = int(np.max(frames)) + 1
    img_info["Height"] = _canvas_pixels(y, pixelsize)
    img_info["Width"] = _canvas_pixels(x, pixelsize)
    img_info["Pixelsize"] = float(pixelsize)

    base, ext = os.path.splitext(path)
    out_path = base + "_locs.hdf5"
    save_locs(out_path, locs, [img_info])
    return locs, [img_info]


# Generic text tables (.csv, .tsv, .txt, ...) of localizations written
# by any software; ``import_text`` maps the columns of the table onto
# Picasso's columns, given by the user or guessed from the column names.

#: Picasso columns that ``import_text`` can take from a column of a text
#: table, in the order shown by Picasso Render's import dialog.
TEXT_IMPORT_FIELDS = (
    "frame",
    "x",
    "y",
    "z",
    "lpx",
    "lpy",
    "lpz",
    "photons",
    "bg",
    "sx",
    "sy",
    "group",
)

#: Picasso columns that ``import_text`` requires (``MINIMUM_COLUMNS``),
#: each from a column of the table or, for ``TEXT_VALUE_FIELDS``, one
#: value for every localization.
TEXT_REQUIRED_FIELDS = ("frame", "x", "y", "lpx", "lpy")

#: Required Picasso columns that a table may lack, given one value for
#: every localization instead (``values`` of ``import_text``).
TEXT_VALUE_FIELDS = ("frame", "lpx", "lpy")

#: Picasso columns of ``TEXT_IMPORT_FIELDS`` that are lengths, i.e., are
#: converted to nm from the unit of their column (``TEXT_LENGTH_UNITS``).
TEXT_LENGTH_FIELDS = ("x", "y", "z", "lpx", "lpy", "lpz", "sx", "sy")

#: Units of the length columns of a text table: nm, um or camera pixels
#: (converted with the camera pixel size).
TEXT_LENGTH_UNITS = ("nm", "um", "px")

#: Extensions of the text tables that Picasso Render opens with
#: ``import_text`` (``.csv`` files of ThunderSTORM and MINFLUX are read
#: by their own importers).
TEXT_EXTENSIONS = (".csv", ".tsv", ".txt", ".dat")

#: Delimiters tried when guessing that of a text table, in this order; a
#: table without any of them is split at whitespace.
_TEXT_DELIMITERS = (",", "\t", ";", "|")

#: Bytes read from the start of a text table to guess its layout.
_TEXT_SNIFF_BYTES = 1 << 16

#: Data rows used to guess the layout of a text table.
_TEXT_SNIFF_ROWS = 50

#: Normalized column names (see ``_text_column_key``) recognized for
#: each Picasso column. Names that hold both x and y (e.g., a single
# localization precision) appear for both.
_TEXT_COLUMN_ALIASES = {
    "frame": (
        "frame",
        "frames",
        "frameix",
        "frameindex",
        "frameid",
        "framenumber",
        "frameno",
        "framenr",
        "firstframe",
        "imagenumber",
        "imageid",
    ),
    "x": (
        "x",
        "xpos",
        "xposition",
        "positionx",
        "xcoord",
        "xcoordinate",
        "x0",
        "xc",
    ),
    "y": (
        "y",
        "ypos",
        "yposition",
        "positiony",
        "ycoord",
        "ycoordinate",
        "y0",
        "yc",
    ),
    "z": (
        "z",
        "zpos",
        "zposition",
        "positionz",
        "zcoord",
        "zcoordinate",
        "z0",
        "zc",
    ),
    "lpx": (
        "lpx",
        "locprecx",
        "precisionx",
        "uncertaintyx",
        "errorx",
        "crlbx",
        "uncertaintyxy",
        "precisionxy",
        "uncertainty",
        "precision",
        "locprec",
        "localizationprecision",
        "lateralprecision",
        "laterallocalizationaccuracy",
    ),
    "lpy": (
        "lpy",
        "locprecy",
        "precisiony",
        "uncertaintyy",
        "errory",
        "crlby",
        "uncertaintyxy",
        "precisionxy",
        "uncertainty",
        "precision",
        "locprec",
        "localizationprecision",
        "lateralprecision",
        "laterallocalizationaccuracy",
    ),
    "lpz": (
        "lpz",
        "locprecz",
        "precisionz",
        "uncertaintyz",
        "errorz",
        "crlbz",
        "axialprecision",
        "axiallocalizationaccuracy",
    ),
    "photons": (
        "photons",
        "photon",
        "nphotons",
        "numberphotons",
        "numberofphotons",
        "photoncount",
        "phot",
        "intensity",
    ),
    "bg": ("bg", "background", "bkg", "backgroundphotons", "offset"),
    "sx": (
        "sx",
        "sigmax",
        "sigx",
        "sigma1",
        "psfx",
        "psfsigmax",
        "psfwidthx",
        "sigma",
        "psfsigma",
        "psfwidth",
    ),
    "sy": (
        "sy",
        "sigmay",
        "sigy",
        "sigma2",
        "psfy",
        "psfsigmay",
        "psfwidthy",
        "sigma",
        "psfsigma",
        "psfwidth",
    ),
    "group": (
        "group",
        "groupid",
        "cluster",
        "clusterid",
        "clusterindex",
        "track",
        "trackid",
        "particle",
    ),
}

#: Unit names in column names (e.g., ``"x [nm]"``, ``"X (µm)"``,
#: ``"xnm"``) and the unit of ``TEXT_LENGTH_UNITS`` they mean. ``"�m"``
#: is a micro sign that was not UTF-8 encoded.
_TEXT_UNIT_NAMES = {
    "nm": "nm",
    "nanometer": "nm",
    "nanometers": "nm",
    "um": "um",
    "µm": "um",
    "μm": "um",
    "�m": "um",
    "micron": "um",
    "microns": "um",
    "micrometer": "um",
    "micrometers": "um",
    "px": "px",
    "pix": "px",
    "pixel": "px",
    "pixels": "px",
    "camerapixels": "px",
}

#: A unit in brackets or parentheses at the end of a column name.
_TEXT_BRACKET_UNIT = re.compile(r"[\[\(]\s*([^\]\)]*?)\s*[\]\)]\s*$")


def _text_column_key(name: str) -> tuple[str, str | None]:
    """The normalized name of a column of a text table, matched against
    ``_TEXT_COLUMN_ALIASES``, and the unit of length its name gives
    (``TEXT_LENGTH_UNITS``, None if none).

    The unit is read from brackets (``"x [nm]"``, ``"X (µm)"``) or a
    suffix (``"x_nm"``, ``"xnm"``, the latter only if the rest is a
    known name); the normalized name is lowercase without the unit and
    without anything but letters and digits (``"Position X [nm]"`` ->
    ``"positionx"``).
    """
    name = str(name).strip()
    unit = None
    bracket = _TEXT_BRACKET_UNIT.search(name)
    if bracket is not None:
        token = re.sub(r"[\s.]+", "", bracket.group(1).lower())
        unit = _TEXT_UNIT_NAMES.get(token)
        name = name[: bracket.start()]
    key = re.sub(r"[\W_]+", "", name.lower())
    if unit is None:
        known = {
            alias
            for aliases in _TEXT_COLUMN_ALIASES.values()
            for alias in aliases
        }
        for suffix, suffix_unit in _TEXT_UNIT_NAMES.items():
            stem = key[: -len(suffix)]
            if key.endswith(suffix) and stem in known:
                return stem, suffix_unit
    return key, unit


def guess_text_columns(
    names: Sequence[str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Guess which columns of a text table of localizations hold which
    Picasso columns, and their units, from the column names.

    Recognizes the names used by common localization software and
    scripts, e.g., ``x``, ``X (nm)``, ``x [nm]``, ``Position X [nm]``,
    ``xnm``, ``frame``, ``Frame``, ``frame_ix``, ``First Frame``,
    ``photons``, ``intensity [photon]``, ``uncertainty_xy [nm]``,
    ``sigma`` or ``bg``. Case, spaces and punctuation are ignored. A
    column that holds both x and y (e.g., ``uncertainty``, ``sigma``) is
    used for both, unless separate columns exist. Note that
    ``sigma``/``sigma_x`` are taken as the PSF width (``sx``), as in
    ThunderSTORM; files that store the localization precision under such
    a name need an explicit mapping.

    Parameters
    ----------
    names : sequence of str
        Column names of the table, e.g., ``read_text_table(path).columns``.

    Returns
    -------
    columns : dict
        Picasso column (``TEXT_IMPORT_FIELDS``) -> column name, for the
        columns recognized. Ready to be passed to ``import_text``.
    units : dict
        Picasso length column (``TEXT_LENGTH_FIELDS``) -> unit
        (``TEXT_LENGTH_UNITS``), for each length column in ``columns``:
        the unit in the column name (e.g., ``"x [um]"``), nm otherwise.
    """
    keys = {}  # normalized name -> (column name, unit), first one wins
    for name in names:
        key, unit = _text_column_key(name)
        keys.setdefault(key, (str(name), unit))
    columns = {}
    units = {}
    for field in TEXT_IMPORT_FIELDS:
        for alias in _TEXT_COLUMN_ALIASES[field]:
            if alias in keys:
                name, unit = keys[alias]
                columns[field] = name
                if field in TEXT_LENGTH_FIELDS:
                    units[field] = unit or "nm"
                break
    return columns, units


def _text_split(line: str, delimiter: str | None) -> list[str]:
    """Fields of one line of a text table; ``None`` splits at
    whitespace."""
    if delimiter is None:
        return line.split()
    return [field.strip().strip("\"'") for field in line.split(delimiter)]


def _text_is_number(field: str, decimal: str) -> bool:
    """Whether ``field`` of a text table is a number (or empty, or
    ``nan``/``inf``), with ``decimal`` as decimal separator."""
    field = field.strip()
    if not field:
        return True
    if decimal != ".":
        field = field.replace(decimal, ".")
    try:
        float(field)
    except ValueError:
        return False
    return True


def _text_guess_delimiter(lines: list[str], decimal: str) -> str | None:
    """The delimiter of the data ``lines`` of a text table: the
    candidate of ``_TEXT_DELIMITERS`` found the same number of times (at
    least once) in every line, the most frequent one if several are;
    None (whitespace) if none is. A comma is no candidate when it is
    the decimal separator."""
    best = None
    best_count = 0
    for candidate in _TEXT_DELIMITERS:
        if candidate == decimal:
            continue
        counts = {line.count(candidate) for line in lines}
        if len(counts) == 1:
            count = counts.pop()
            if count > best_count:
                best, best_count = candidate, count
    return best


_TEXT_COMMA_DECIMAL = re.compile(r"^[-+]?\d*,\d+(?:[eE][-+]?\d+)?$")


def _text_guess_decimal(lines: list[str]) -> str:
    """``","`` if the data ``lines`` of a text table use a decimal comma
    (e.g., ``1,5;2,25``, as written by spreadsheets in many locales),
    else ``"."``: the table must have a delimiter other than a comma
    (one of ``_TEXT_DELIMITERS`` or whitespace), some of its fields must
    look like ``1,5`` and none may contain a point."""
    delimiter = _text_guess_delimiter(lines, ",")
    if delimiter is None and not all(len(line.split()) > 1 for line in lines):
        return "."  # comma-separated, or a single column
    fields = [f for line in lines for f in _text_split(line, delimiter)]
    if any(_TEXT_COMMA_DECIMAL.match(f) for f in fields) and not any(
        "." in f for f in fields
    ):
        return ","
    return "."


def _text_layout(
    path: str,
    *,
    delimiter: str | None,
    header: bool | None,
    skip_rows: int,
    decimal: str | None,
    comment: str | None,
) -> dict:
    """How to read the text table ``path`` with ``pandas.read_csv``:
    guesses the encoding (UTF-8, else Latin-1) and, where None, the
    delimiter, the decimal separator and whether the first row holds
    the column names (see ``read_text_table``).

    Returns
    -------
    layout : dict
        ``encoding``, ``delimiter`` (None for whitespace), ``decimal``,
        ``header`` (whether the column names come from the file),
        ``names`` (column names given to pandas, None to read them from
        the header row), ``skiprows`` (lines before the header or the
        first data row) and ``comment``.
    """
    if skip_rows < 0:
        raise ValueError(f"skip_rows must be >= 0, not {skip_rows}.")
    if delimiter == "":
        raise ValueError("delimiter must not be empty; None guesses it.")
    with open(path, "rb") as f:
        sample = f.read(_TEXT_SNIFF_BYTES)
    truncated = len(sample) == _TEXT_SNIFF_BYTES
    encoding = "utf-8-sig"
    try:
        text = sample.decode(encoding)
    except UnicodeDecodeError as error:
        if truncated and error.start >= len(sample) - 3:
            # a multibyte character cut off at the end of the sample
            text = sample[: error.start].decode(encoding)
        else:
            encoding = "latin-1"
            text = sample.decode(encoding)
    lines = text.splitlines()
    if truncated and len(lines) > 1:
        lines = lines[:-1]  # possibly cut off
    lines = lines[skip_rows:]

    # blank and comment lines before the table
    lead = 0
    comment_names = None
    for line in lines:
        stripped = line.strip()
        if not stripped:
            lead += 1
        elif comment and stripped.startswith(comment):
            comment_names = stripped[len(comment) :].strip()
            lead += 1
        else:
            break
    data = [
        line
        for line in lines[lead:]
        if line.strip() and not (comment and line.strip().startswith(comment))
    ][:_TEXT_SNIFF_ROWS]
    if not data:
        raise FileFormatError(f"{path} contains no table.")

    rows = data[1:] if len(data) > 1 else data  # without a header row
    if decimal is None:
        decimal = _text_guess_decimal(rows)
    if delimiter is None:
        delimiter = _text_guess_delimiter(rows, decimal)
        if delimiter is None and len(data) > 1:
            # the header row alone may contain the delimiter (e.g., one
            # data column); otherwise whitespace
            delimiter = _text_guess_delimiter(data[:1], decimal)
    elif delimiter.isspace() and delimiter != "\t":
        delimiter = None  # any run of whitespace

    first = _text_split(data[0], delimiter)
    numeric_first = all(_text_is_number(f, decimal) for f in first)
    # names in the last comment line before the table, e.g., written by
    # numpy.savetxt(header=...)
    if comment_names is not None:
        comment_names = _text_split(comment_names, delimiter)
        if len(comment_names) != len(first):
            comment_names = None
    names = None
    if header is None:
        header = not numeric_first or comment_names is not None
    if header and numeric_first and comment_names is not None:
        names = comment_names
    elif not header:
        names = [f"column_{i + 1}" for i in range(len(first))]
    return {
        "encoding": encoding,
        "delimiter": delimiter,
        "decimal": decimal,
        "header": bool(header),
        "names": names,
        "skiprows": skip_rows + lead,
        "comment": comment or None,
    }


def _read_text(
    path: str, layout: dict, nrows: int | None = None
) -> pd.DataFrame:
    """Read the text table ``path`` as described by ``layout`` (see
    ``_text_layout``)."""
    delimiter = layout["delimiter"]
    kwargs = {}
    if delimiter is None:
        kwargs["sep"] = r"\s+"
    else:
        kwargs["sep"] = delimiter
        kwargs["skipinitialspace"] = True
    if layout["names"] is not None:
        kwargs["names"] = layout["names"]
        kwargs["header"] = None
    else:
        kwargs["header"] = 0
    try:
        table = pd.read_csv(
            path,
            skiprows=layout["skiprows"],
            comment=layout["comment"],
            decimal=layout["decimal"],
            encoding=layout["encoding"],
            nrows=nrows,
            index_col=False,
            **kwargs,
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise FileFormatError(
            f"Could not read the table in {path}: {error}"
        ) from error
    table.columns = [str(name).strip() for name in table.columns]
    # an empty column of a trailing delimiter
    unnamed = [
        name
        for name in table.columns
        if name.startswith("Unnamed: ") and table[name].isna().all()
    ]
    return table.drop(columns=unnamed)


def read_text_table(
    path: str,
    *,
    delimiter: str | None = None,
    header: bool | None = None,
    skip_rows: int = 0,
    decimal: str | None = None,
    comment: str | None = "#",
    nrows: int | None = None,
) -> pd.DataFrame:
    """Read a text table of localizations (``.csv``, ``.tsv``, ``.txt``,
    ...) as written by any software, see ``import_text``.

    Parameters
    ----------
    path : str
        The path to the text file.
    delimiter : str or None, optional
        The delimiter between the columns, e.g., ``","``, ``"\\t"`` or
        ``";"``; ``" "`` splits at any run of whitespace. None guesses
        it from the first rows: a comma, tab, semicolon or ``|`` found
        equally often in every row, otherwise whitespace. Default is
        None.
    header : bool or None, optional
        Whether the first row of the table holds the column names.
        Without them, the columns are named ``column_1``, ``column_2``,
        and so on. None guesses it: the first row holds names if any of
        its fields is not a number. Names in a comment line right before
        the table (e.g., ``# x y z``, written by ``numpy.savetxt``) are
        used if the first row holds numbers. Default is None.
    skip_rows : int, optional
        Number of lines at the start of the file to ignore, e.g., a
        title. Blank lines and comment lines before the table are
        ignored anyway. Default is 0.
    decimal : str or None, optional
        The decimal separator, ``"."`` or ``","``. None guesses it: a
        comma if numbers look like ``1,5`` and the table has another
        delimiter. Default is None.
    comment : str or None, optional
        Lines starting with this character are ignored. Default is
        ``"#"``.
    nrows : int or None, optional
        Number of rows to read, e.g., for a preview; None reads all.
        Default is None.

    Returns
    -------
    table : pd.DataFrame
        The table with its column names (stripped of surrounding
        whitespace).

    Raises
    ------
    FileFormatError
        If the file contains no table or the table cannot be read.
    """
    _check_path_length(path)
    layout = _text_layout(
        path,
        delimiter=delimiter,
        header=header,
        skip_rows=skip_rows,
        decimal=decimal,
        comment=comment,
    )
    return _read_text(path, layout, nrows=nrows)


def _text_numeric(table: pd.DataFrame, name: str, path: str) -> np.ndarray:
    """Column ``name`` of a text table as float64 values, or a
    FileFormatError naming the column if it holds anything but
    numbers."""
    values = table[name]
    if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(
        values
    ):
        try:
            values = pd.to_numeric(values)
        except (ValueError, TypeError) as error:
            raise FileFormatError(
                f"Column '{name}' of {path} does not hold numbers ({error})."
            ) from error
    return values.to_numpy(dtype=np.float64)


def _text_check_values(values: dict) -> dict[str, float]:
    """``values`` of ``import_text`` as floats, or a ValueError for a
    Picasso column that takes no value or a value it cannot have: a
    frame must be a whole number >= 0, a precision positive."""
    checked = {}
    for field, value in values.items():
        if field not in TEXT_VALUE_FIELDS:
            raise ValueError(
                f"One value for all localizations can be given for "
                f"{', '.join(TEXT_VALUE_FIELDS)}, not for {field!r}."
            )
        if isinstance(value, bool):
            raise ValueError(f"The value of {field!r} must be a number.")
        try:
            value = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"The value of {field!r} must be a number, not {value!r}."
            ) from error
        if field == "frame":
            if not (
                np.isfinite(value) and value >= 0 and value == round(value)
            ):
                raise ValueError(
                    f"The frame must be a whole number >= 0, not {value:g}."
                )
        elif not (np.isfinite(value) and value > 0):
            raise ValueError(
                f"The localization precision {field!r} must be positive, "
                f"not {value:g}."
            )
        checked[field] = value
    return checked


def _text_check_mapping(
    columns: dict[str, str],
    values: dict[str, float],
    units: dict[str, str],
    names: Sequence[str],
    path: str,
) -> None:
    """Raise a ValueError for a column mapping, values or units that
    ``import_text`` cannot use, a FileFormatError for columns the
    table does not have or required Picasso columns given neither a
    column nor a value."""
    unknown = [field for field in columns if field not in TEXT_IMPORT_FIELDS]
    if unknown:
        raise ValueError(
            f"Unknown Picasso column(s) {', '.join(map(repr, unknown))}; "
            f"columns can be mapped onto {', '.join(TEXT_IMPORT_FIELDS)}."
        )
    for field, unit in units.items():
        if field not in TEXT_LENGTH_FIELDS:
            raise ValueError(
                f"A unit was given for {field!r}, which is not a length; "
                f"units apply to {', '.join(TEXT_LENGTH_FIELDS)}."
            )
        if unit not in TEXT_LENGTH_UNITS:
            raise ValueError(
                f"Unknown unit {unit!r} of {field!r}; use one of "
                f"{', '.join(TEXT_LENGTH_UNITS)}."
            )
    missing = [
        field
        for field in TEXT_REQUIRED_FIELDS
        if field not in columns and field not in values
    ]
    if missing:
        can_take_value = [f for f in missing if f in TEXT_VALUE_FIELDS]
        hint = ""
        if can_take_value:
            hint = (
                f" If the file has no column for {', '.join(can_take_value)}, "
                "give one value for all localizations instead."
            )
        raise FileFormatError(
            f"No column of {path} was given (or recognized) for "
            f"{', '.join(missing)}, which Picasso requires.{hint} Columns of "
            f"the file: {', '.join(map(str, names))}."
        )
    absent = [name for name in columns.values() if name not in names]
    if absent:
        raise FileFormatError(
            f"{path} has no column(s) {', '.join(map(repr, absent))}. "
            f"Columns of the file: {', '.join(map(str, names))}."
        )


def import_text(
    path: str,
    *,
    pixelsize: float,
    columns: dict[str, str] | None = None,
    values: dict[str, float] | None = None,
    units: dict[str, str] | None = None,
    first_frame: int = 0,
    delimiter: str | None = None,
    header: bool | None = None,
    skip_rows: int = 0,
    decimal: str | None = None,
    comment: str | None = "#",
    keep_other_columns: bool = True,
) -> tuple[pd.DataFrame, list[dict]]:
    """Import localizations from a text table (``.csv``, ``.tsv``,
    ``.txt``, ...) written by any software, mapping its columns onto
    Picasso's.

    Each Picasso column of ``TEXT_IMPORT_FIELDS`` (``frame``, ``x``,
    ``y``, ``z``, ``lpx``, ``lpy``, ``lpz``, ``photons``, ``bg``,
    ``sx``, ``sy``, ``group``) can be taken from one column of the
    table. ``frame``, ``x``, ``y``, ``lpx`` and ``lpy``
    (``TEXT_REQUIRED_FIELDS``) are required; a table without a column for
    ``frame``, ``lpx`` or ``lpy`` takes one value for all localizations
    from ``values`` instead (e.g., the median precision of the data).
    Without ``columns``, the mapping is detected from the column names,
    see ``guess_text_columns``. Lengths (``TEXT_LENGTH_FIELDS``) are
    converted to nm from their unit: nm, um or camera pixels (``px``,
    multiplied by ``pixelsize``). The other columns are taken as they
    are, i.e., ``photons`` and ``bg`` should be in photons (``bg`` per
    camera pixel). Of the optional columns, ``sx`` takes ``sy`` and
    vice versa if only one is mapped; the others are omitted if not
    mapped.

    Localization precisions must be positive: rows whose ``lpx``,
    ``lpy`` or ``lpz`` is 0 or negative (e.g., failed fits) are dropped,
    as are rows with missing values in a mapped column; both are logged
    as a warning and counted in the metadata.

    With ``keep_other_columns``, the numeric columns of the table that
    are not mapped are kept as extra columns, with their names sanitized
    to valid identifiers (e.g., ``"uncertainty_z [nm]"`` ->
    ``uncertainty_z_nm``); columns with missing values are left out, so
    that no localization is lost for an unused column, as are columns
    named like a Picasso column (e.g., an unmapped ``z``), which would
    be taken for it. Rows with missing
    values in a mapped column are dropped (see above).
    Localizations at negative coordinates are kept, the field of view is
    extended instead (see ``lib.fit_canvas``). The localizations are
    sorted by frame.

    Parameters
    ----------
    path : str
        The path to the text file.
    pixelsize : float
        Camera pixel size in nm: recorded in the metadata, used to
        derive the field of view (``Width`` and ``Height``, camera
        pixels) from the coordinates and to convert columns in camera
        pixels.
    columns : dict or None, optional
        Picasso column -> column name of the table, e.g.,
        ``{"frame": "Frame", "x": "X (nm)", "y": "Y (nm)"}``. Tables
        without column names (see ``header``) have the columns
        ``column_1``, ``column_2``, ... The same column may be given for
        several Picasso columns, e.g., one precision for ``lpx`` and
        ``lpy``. None detects the mapping from the column names. Default
        is None.
    values : dict or None, optional
        One value for all localizations of a required Picasso column
        the table lacks (``TEXT_VALUE_FIELDS``), e.g.,
        ``{"frame": 0, "lpx": 10.0, "lpy": 10.0}``: ``frame`` a whole
        number >= 0 (Picasso's frame, ``first_frame`` does not apply),
        ``lpx``/``lpy`` positive, in their unit (``units``, nm by
        default). A value replaces a detected column; giving both a
        column (``columns``) and a value for the same Picasso column is
        an error. Default is None.
    units : dict or None, optional
        Picasso length column -> unit (``"nm"``, ``"um"`` or ``"px"``).
        Length columns not given here take the unit in their column name
        (e.g., ``"x [um]"``, ``"X (px)"``, ``"xnm"``), nm otherwise;
        values are in nm unless given here. Default is None.
    first_frame : int, optional
        The number of the first camera frame in the table, i.e., 0 if
        its frames count from 0 (Picasso, PyME, DECODE), 1 if from 1
        (ThunderSTORM, SMAP); it is subtracted from ``frame``. Default
        is 0.
    delimiter, header, skip_rows, decimal, comment
        How to read the table, see ``read_text_table``. By default, the
        delimiter, the decimal separator and whether the first row holds
        column names are detected.
    keep_other_columns : bool, optional
        Whether to keep the numeric columns that are not mapped. Default
        is True.

    Returns
    -------
    locs : pd.DataFrame
        The localizations, lengths in nm.
    info : list of dicts
        Minimal metadata, including the column mapping (``"Columns"``),
        the values given for all localizations (``"Values"``), the units
        of the length columns and values (``"Units"``) and the number of
        the first frame (``"First frame"``).

    Raises
    ------
    FileFormatError
        If the table cannot be read, has neither a column nor a value for
        a required Picasso column (none given or detected), lacks a given
        column, holds anything but numbers in a mapped column, has frames
        that are not whole numbers or lie before ``first_frame``, groups
        that are not whole numbers, or no localizations (e.g., no
        positive precision).
    ValueError
        If ``columns``, ``values`` or ``units`` name an unknown Picasso
        column or unit, ``values`` hold a frame that is no whole number
        >= 0 or a precision that is not positive, a Picasso column has
        both a column and a value, or ``pixelsize`` is not positive.
    """
    return _import_text(
        path,
        step="text2hdf",
        pixelsize=pixelsize,
        columns=columns,
        values=values,
        units=units,
        first_frame=first_frame,
        delimiter=delimiter,
        header=header,
        skip_rows=skip_rows,
        decimal=decimal,
        comment=comment,
        keep_other_columns=keep_other_columns,
    )


def _import_text(
    path: str,
    *,
    step: str,
    pixelsize: float,
    columns: dict[str, str] | None = None,
    values: dict[str, float] | None = None,
    units: dict[str, str] | None = None,
    first_frame: int = 0,
    delimiter: str | None = None,
    header: bool | None = None,
    skip_rows: int = 0,
    decimal: str | None = None,
    comment: str | None = "#",
    keep_other_columns: bool = True,
) -> tuple[pd.DataFrame, list[dict]]:
    """``import_text`` recording ``step`` as the metadata step (e.g.,
    ``"vutara2hdf"`` for ``import_vutara``)."""
    _check_path_length(path)
    pixelsize = float(pixelsize)
    if not np.isfinite(pixelsize) or pixelsize <= 0:
        raise ValueError(f"pixelsize must be positive, not {pixelsize}.")
    layout = _text_layout(
        path,
        delimiter=delimiter,
        header=header,
        skip_rows=skip_rows,
        decimal=decimal,
        comment=comment,
    )
    table = _read_text(path, layout)
    names = list(table.columns)

    constants = _text_check_values(dict(values or {}))
    if columns is None:
        columns, guessed_units = guess_text_columns(names)
        # a value replaces a detected column
        for field in constants:
            columns.pop(field, None)
            guessed_units.pop(field, None)
    else:
        columns = {field: str(name) for field, name in columns.items()}
        guessed_units = {}
        both = [field for field in constants if field in columns]
        if both:
            raise ValueError(
                f"Both a column and a value were given for "
                f"{', '.join(both)}; give one of them."
            )
    units = dict(units or {})
    units = {
        field: ("um" if unit in ("µm", "μm") else unit)
        for field, unit in units.items()
    }
    _text_check_mapping(columns, constants, units, names, path)
    for field, name in columns.items():
        if field in TEXT_LENGTH_FIELDS and field not in units:
            units[field] = (
                guessed_units.get(field) or _text_column_key(name)[1] or "nm"
            )
    for field in constants:
        if field in TEXT_LENGTH_FIELDS:
            units.setdefault(field, "nm")
    units = {
        f: units[f]
        for f in TEXT_LENGTH_FIELDS
        if f in columns or f in constants
    }

    n_rows = len(table)
    arrays = {
        field: _text_numeric(table, name, path)
        for field, name in columns.items()
    }
    for field, value in constants.items():
        arrays[field] = np.full(n_rows, value)
    # rows with missing values in a mapped column
    finite = np.ones(n_rows, dtype=bool)
    for array in arrays.values():
        finite &= np.isfinite(array)
    n_missing = int(n_rows - finite.sum())
    # rows with a precision of 0 or below, which Picasso cannot use
    positive = finite.copy()
    for field in ("lpx", "lpy", "lpz"):
        if field in arrays:
            with np.errstate(invalid="ignore"):
                positive &= arrays[field] > 0
    n_not_positive = int(finite.sum() - positive.sum())
    keep = positive
    if n_missing:
        _log.warning(
            "%d of %d rows of %s were not imported: they lack values in "
            "the column(s) used for Picasso's columns.",
            n_missing,
            n_rows,
            path,
        )
    if n_not_positive:
        _log.warning(
            "%d of %d rows of %s were not imported: their localization "
            "precision is 0 or negative.",
            n_not_positive,
            n_rows,
            path,
        )
    if n_missing or n_not_positive:
        arrays = {field: array[keep] for field, array in arrays.items()}
    n = int(keep.sum())
    if not n:
        reason = (
            " (no row has a positive localization precision)"
            if n_not_positive
            else ""
        )
        raise FileFormatError(f"{path} contains no localizations{reason}.")

    factors = {"nm": 1.0, "um": 1000.0, "px": pixelsize}
    data = {}
    if "frame" in constants:  # Picasso's frame
        data["frame"] = arrays["frame"].astype(np.uint32)
    else:
        frames = arrays["frame"] - first_frame
        if not np.array_equal(frames, np.round(frames)):
            raise FileFormatError(
                f"Column '{columns['frame']}' of {path} holds frames that "
                "are not whole numbers; is it a time rather than the "
                "frame number?"
            )
        if frames.min() < 0:
            raise FileFormatError(
                f"Column '{columns['frame']}' of {path} holds frame "
                f"{int(frames.min() + first_frame)}, before the first frame "
                f"({first_frame}). Do its frames count from "
                f"{int(frames.min() + first_frame)}?"
            )
        data["frame"] = frames.astype(np.uint32)
    for field in ("x", "y", "z", "lpx", "lpy", "lpz"):
        if field in arrays:
            data[field] = arrays[field] * factors[units[field]]
    # optional PSF widths: one for both if only one is mapped
    sigmas = [f for f in ("sx", "sy") if f in arrays]
    for field in ("sx", "sy") if sigmas else ():
        source = field if field in arrays else sigmas[0]
        data[field] = arrays[source] * factors[units[source]]
    for field in ("photons", "bg"):
        if field in arrays:
            data[field] = arrays[field]
    if "group" in arrays:
        groups = arrays["group"]
        if not np.array_equal(groups, np.round(groups)):
            raise FileFormatError(
                f"Column '{columns['group']}' of {path} holds groups that "
                "are not whole numbers."
            )
        data["group"] = groups.astype(np.int32)
    locs = pd.DataFrame(
        {
            name: (
                array
                if name in ("frame", "group")
                else array.astype(np.float32)
            )
            for name, array in data.items()
        }
    )

    skipped = []
    if keep_other_columns:
        used = set(columns.values())
        for name in names:
            if name in used:
                continue
            column = table[name]
            if not pd.api.types.is_numeric_dtype(column):
                continue
            if pd.api.types.is_bool_dtype(column):
                column = column.astype(np.uint8)
            column = column.to_numpy()[keep]
            if column.dtype.kind == "f" and not np.isfinite(column).all():
                skipped.append(name)
                continue
            new_name = _sanitize_column_name(name)
            # a column named like a Picasso column that was not mapped
            # onto it (e.g., "z" of 2D data) would be taken for it
            if new_name in locs.columns or new_name in TEXT_IMPORT_FIELDS:
                skipped.append(name)
                continue
            if column.dtype.kind == "f":
                column = column.astype(np.float32)
            locs[new_name] = column
    locs.sort_values(by="frame", kind="stable", inplace=True)
    locs.reset_index(drop=True, inplace=True)

    img_info = lib.step_info(step)
    img_info["File"] = path
    img_info["Frames"] = int(locs["frame"].max()) + 1
    img_info["Width"] = _canvas_pixels(locs["x"], pixelsize)
    img_info["Height"] = _canvas_pixels(locs["y"], pixelsize)
    img_info["Pixelsize"] = pixelsize
    img_info["Columns"] = dict(columns)
    if constants:
        img_info["Values"] = {
            field: (int(value) if field == "frame" else value)
            for field, value in constants.items()
        }
    img_info["Units"] = units
    img_info["First frame"] = int(first_frame)
    img_info["Delimiter"] = (
        "whitespace" if layout["delimiter"] is None else layout["delimiter"]
    )
    img_info["Decimal separator"] = layout["decimal"]
    if not layout["header"]:
        img_info["Header"] = False
    if skip_rows:
        img_info["Skipped rows"] = int(skip_rows)
    if n_missing:
        img_info["Rows without values"] = n_missing
    if n_not_positive:
        img_info["Localizations with precision <= 0"] = n_not_positive
    if skipped:
        img_info["Columns not imported"] = skipped
    info = [img_info]
    # localizations at negative coordinates are kept
    lib.fit_canvas([locs], [info])
    return locs, info


def is_thunderstorm_file(path: str) -> bool:
    """Whether ``path`` is a ThunderSTORM ``.csv`` file that
    ``import_ts`` reads, i.e., has all of its 2D or 3D columns (e.g.,
    ``x [nm]``, ``intensity [photon]``, ``uncertainty_xy [nm]``).

    Parameters
    ----------
    path : str
        Path to a file.

    Returns
    -------
    bool
        True for a ThunderSTORM ``.csv`` file with every column
        ``import_ts`` needs.
    """
    if not path.lower().endswith(".csv"):
        return False
    try:
        names = set(pd.read_csv(path, nrows=0).columns)
    except Exception:  # noqa: BLE001 - not a readable csv
        return False
    return set(_TS_COLUMNS) <= names or set(_TS_COLUMNS_3D) <= names


def _csv_columns(path: str) -> list[str] | None:
    """Column names in the first row of the comma-separated file
    ``path`` (stripped of whitespace and quotes), None if it cannot be
    read."""
    try:
        names = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns
    except Exception:  # noqa: BLE001 - not a readable csv
        return None
    return [str(name).strip() for name in names]


def _vendor_table_options() -> dict:
    """Keywords of ``_import_text`` for the comma-separated tables with a
    header row written by microscope software (Vutara SRX, Abbelight
    NEO)."""
    return {
        "delimiter": ",",
        "header": True,
        "skip_rows": 0,
        "decimal": ".",
        "comment": None,
        "keep_other_columns": True,
    }


def _vendor_precision(
    columns: dict, names: list[str], lpx: str, lpy: str, precision, path
) -> dict:
    """Map ``lpx``/``lpy`` onto the precision columns ``lpx`` and
    ``lpy`` of a vendor table (one for both if only one exists), or
    return them as one value for all localizations (``precision``);
    MissingPrecisionError without either."""
    found = [name for name in (lpx, lpy) if name in names]
    if found:
        columns["lpx"] = lpx if lpx in names else found[0]
        columns["lpy"] = lpy if lpy in names else found[0]
        return {}
    if precision is None:
        raise MissingPrecisionError(
            f"{path} stores no localization precision ({lpx}, {lpy}). "
            "Give one value for all localizations (nm)."
        )
    return {"lpx": precision, "lpy": precision}


# Bruker Vutara (SRX software) exports localizations ("particles") as a
# comma-separated table with one header row. The columns differ between
# SRX versions and export paths, so they are found by name. Lengths are
# in nm (without units in the names). ``frame`` restarts at every z-step
# and cycle; ``image-ID`` is the running camera frame (from 0). Several
# probes (dyes) share one file, told apart by ``probe`` (``vis-probe`` in
# newer exports), 0, 1, ... Background and amplitude are in camera
# counts (ADU), not photons.

#: Columns that identify a Vutara SRX particles ``.csv`` file.
_VUTARA_COLUMNS = ("image-ID", "x", "y", "photon-count")

#: Columns of a Vutara file that hold the probe (channel) index.
_VUTARA_PROBE_COLUMNS = ("probe", "vis-probe")


def _vutara_is_3d(path: str) -> bool:
    """Whether the ``z`` column of the Vutara file ``path`` holds any
    value but 0, i.e., the data is 3D (2D data gets neither ``z`` nor
    ``lpz``, as SRX writes 0 for both)."""
    z = pd.read_csv(path, usecols=["z"], encoding="utf-8-sig")["z"]
    z = pd.to_numeric(z, errors="coerce").to_numpy(dtype=np.float64)
    return bool(np.any(np.nan_to_num(z) != 0))


def is_vutara_file(path: str) -> bool:
    """Whether ``path`` is a localization (particles) ``.csv`` file
    exported by Bruker's Vutara SRX software, recognized by its columns
    ``image-ID``, ``x``, ``y`` and ``photon-count``.

    Parameters
    ----------
    path : str
        Path to a file.

    Returns
    -------
    bool
        True for a Vutara SRX ``.csv`` file.
    """
    if not path.lower().endswith(".csv"):
        return False
    names = _csv_columns(path)
    return names is not None and set(_VUTARA_COLUMNS) <= set(names)


def import_vutara(
    path: str, pixelsize: float, *, precision: float | None = None
) -> tuple[pd.DataFrame, list[dict]]:
    """Import localizations exported by Bruker's Vutara SRX software (a
    particles ``.csv`` file). Experimental, see Warnings.

    SRX writes one row per localization with lengths in nm. Its columns
    differ between SRX versions and are found by name:

    - ``frame``: ``image-ID``, the running camera frame (from 0). SRX's
      own ``frame`` column restarts at every z-step and cycle; it is not
      kept, as it would clash with Picasso's ``frame``.
    - ``x``, ``y``, ``z``: ``x``, ``y``, ``z`` (nm). ``z`` includes the
      position of the z-step; it is omitted (with ``lpz``) if all values
      are 0, i.e., for 2D data.
    - ``lpx``, ``lpy``, ``lpz``: ``precisionx``, ``precisiony``,
      ``precisionz`` (nm). A file without them needs ``precision``.
    - ``photons``: ``photon-count``.
    - Not set: ``bg`` (SRX's ``background11``, ... are in camera counts,
      not photons) and ``sx``, ``sy`` (SRX's ``psfx``, ``psfy``, ``psfz``
      are shifts of the calibration PSF, not widths).

    All other numeric columns are kept as extra columns with sanitized
    names, e.g., ``probe`` (``vis-probe`` of newer exports is renamed
    ``probe``), ``valid`` and ``fiducial`` (1 for fiducial markers),
    ``cluster_ID`` (0: not in a cluster), ``particle_ID`` (track, -1: not
    in one), ``z_step``, ``cycle``, ``photon_count11``, ``background11``
    and so on. Localizations whose precision is not positive are dropped
    (logged). Several probes in one file can be split with
    ``split_vutara_channels``.

    Parameters
    ----------
    path : str
        The path to the Vutara ``.csv`` file.
    pixelsize : float
        Camera pixel size in nm, recorded in the metadata; the field of
        view (``Width`` and ``Height``, camera pixels) is derived from
        the coordinates with it.
    precision : float or None, optional
        Localization precision in nm (positive) of every localization,
        used for ``lpx`` and ``lpy`` only if the file stores no
        precision. Default is None.

    Returns
    -------
    locs : pd.DataFrame
        The localizations (lengths in nm).
    info : list of dicts
        Minimal metadata, including the columns used (``"Columns"``).

    Raises
    ------
    FileFormatError
        If the file cannot be read or lacks ``image-ID``, ``x`` or
        ``y``.
    MissingPrecisionError
        If the file stores no localization precision and ``precision``
        is not given.
    ValueError
        If ``precision`` is not positive.

    Warnings
    --------
    Experimental. Bruker does not publish the file format; this importer
    is based on Bruker's description of the columns and a few public
    example files, not on files verified by the Picasso developers.
    Check the imported localizations and report problems at
    https://github.com/jungmannlab/picasso/issues.
    """
    _check_path_length(path)
    precision = _check_precision(precision)
    names = _csv_columns(path)
    if names is None:
        raise FileFormatError(f"Could not read the table in {path}.")
    missing = [n for n in ("image-ID", "x", "y") if n not in names]
    if missing:
        raise FileFormatError(
            f"Vutara file {path} lacks the column(s) {', '.join(missing)}."
        )
    columns = {"frame": "image-ID", "x": "x", "y": "y"}
    if "z" in names and _vutara_is_3d(path):
        columns["z"] = "z"
    values = _vendor_precision(
        columns, names, "precisionx", "precisiony", precision, path
    )
    if "z" in columns and "precisionz" in names:
        columns["lpz"] = "precisionz"
    if "photon-count" in names:
        columns["photons"] = "photon-count"
    units = {
        f: "nm" for f in TEXT_LENGTH_FIELDS if f in columns or f in values
    }
    locs, info = _import_text(
        path,
        step="vutara2hdf",
        pixelsize=pixelsize,
        columns=columns,
        values=values,
        units=units,
        **_vendor_table_options(),
    )
    if "vis_probe" in locs.columns and "probe" not in locs.columns:
        locs = locs.rename(columns={"vis_probe": "probe"})
    return locs, info


def split_vutara_channels(
    path: str, locs: pd.DataFrame, info: list[dict]
) -> list[tuple[str, pd.DataFrame, list[dict]]]:
    """Split localizations imported with ``import_vutara`` into one
    channel per probe (SRX's ``probe`` or ``vis-probe`` column).

    Parameters
    ----------
    path : str
        The path to the Vutara file the localizations were imported
        from.
    locs : pd.DataFrame
        Localizations returned by ``import_vutara``.
    info : list of dicts
        Metadata returned by ``import_vutara``.

    Returns
    -------
    channels : list of tuples
        ``(path, locs, info)`` per channel, sorted by probe. With a
        single probe, the input is returned (without a constant
        ``probe`` column). Otherwise, each channel's path is
        ``<base>_probe<k><ext>``, its localizations do not contain the
        ``probe`` column and its metadata is a copy of ``info`` with the
        probe added (``"Vutara probe"``).
    """
    if "probe" not in locs.columns:
        return [(path, locs, info)]
    parts = _split_by_column(locs, "probe")
    if len(parts) == 1:
        return [(path, parts[0][1], info)]
    base, ext = os.path.splitext(path)
    channels = []
    for value, channel_locs in parts:
        channel_info = copy.deepcopy(info)
        channel_info[-1]["Vutara probe"] = int(value)
        channels.append(
            (f"{base}_probe{value}{ext}", channel_locs, channel_info)
        )
    return channels


# Abbelight's NEO Analysis software exports localizations as a
# comma-separated table with a quoted header row, lengths in nm (units
# in the names, as ThunderSTORM's). Each color of a spectral demixing
# (SAFe 360) is a file of its own (``..._demixed_w1.csv``, ...); there is
# no channel column, only the photon ratio of the two cameras
# (``ratio_demixing``). 3D files add ``z [nm]`` (and, for DAISY, ``z_SAF
# [nm]``, ``z_Astigm [nm]``, ...).

#: Columns that only Abbelight NEO writes; one of them, together with
#: ``frame``, ``x [nm]`` and ``y [nm]``, identifies a NEO ``.csv`` file
#: (which otherwise uses ThunderSTORM's column names).
_ABBELIGHT_COLUMNS = (
    "amplitude [photon]",
    "ratio_demixing",
    "intDemixing [photon]",
    "ratio_SAF [photon]",
    "z_SAF [nm]",
    "z_Astigm [nm]",
)


def is_abbelight_file(path: str) -> bool:
    """Whether ``path`` is a localization ``.csv`` file exported by
    Abbelight's NEO Analysis software, recognized by the columns
    ``frame``, ``x [nm]``, ``y [nm]`` and one that only NEO writes
    (e.g., ``amplitude [photon]`` or ``ratio_demixing``).

    Parameters
    ----------
    path : str
        Path to a file.

    Returns
    -------
    bool
        True for an Abbelight NEO ``.csv`` file.
    """
    if not path.lower().endswith(".csv"):
        return False
    names = _csv_columns(path)
    if names is None or not {"frame", "x [nm]", "y [nm]"} <= set(names):
        return False
    return any(name in names for name in _ABBELIGHT_COLUMNS) or any(
        name.endswith("_AST [nm]") for name in names
    )


def import_abbelight(
    path: str, pixelsize: float, *, precision: float | None = None
) -> tuple[pd.DataFrame, list[dict]]:
    """Import localizations exported by Abbelight's NEO Analysis
    software (a ``.csv`` coordinate table, e.g., ``CoordTable2D.csv`` or
    a demixed color ``..._demixed_w1.csv``). Experimental, see Warnings.

    NEO writes lengths in nm, with ThunderSTORM's column names:

    - ``frame``: ``frame``, as it is (NEO counts frames from 0).
    - ``x``, ``y``, ``z``: ``x [nm]``, ``y [nm]``, ``z [nm]``.
    - ``lpx``, ``lpy``: ``uncertainty_xy [nm]`` (or ``uncertainty_x
      [nm]``/``uncertainty_y [nm]``); a file without it needs
      ``precision``. ``lpz``: ``uncertainty_z [nm]``, if present.
    - ``photons``: ``intensity [photon]``.
    - ``bg``: ``offset [photon]``.
    - ``sx``, ``sy``: ``sigma_x [nm]``/``sigma_y [nm]``, else ``sigma1
      [nm]``/``sigma2 [nm]``, else ``sigma [nm]`` for both.

    All other numeric columns are kept as extra columns with sanitized
    names, e.g., ``id``, ``amplitude_photon``, ``bkgstd_photon``,
    ``ratio_demixing`` (photon ratio of the two cameras of a spectral
    demixing), ``z_SAF_nm``. Each color of a spectral demixing is a file
    of its own. Unlike ``import_ts``, the frames and photons are kept as
    they are. Localizations whose precision is not positive are dropped
    (logged).

    Parameters
    ----------
    path : str
        The path to the NEO ``.csv`` file.
    pixelsize : float
        Camera pixel size in nm, recorded in the metadata; the field of
        view (``Width`` and ``Height``, camera pixels) is derived from
        the coordinates with it.
    precision : float or None, optional
        Localization precision in nm (positive) of every localization,
        used for ``lpx`` and ``lpy`` only if the file stores no
        precision. Default is None.

    Returns
    -------
    locs : pd.DataFrame
        The localizations (lengths in nm).
    info : list of dicts
        Minimal metadata, including the columns used (``"Columns"``).

    Raises
    ------
    FileFormatError
        If the file cannot be read or lacks ``frame``, ``x [nm]`` or
        ``y [nm]``.
    MissingPrecisionError
        If the file stores no localization precision and ``precision``
        is not given.
    ValueError
        If ``precision`` is not positive.

    Warnings
    --------
    Experimental. Abbelight does not publish the file format; this
    importer is based on a few public example files (2D only; the 3D
    column names come from third-party code), not on files verified by
    the Picasso developers. Check the imported localizations and report
    problems at https://github.com/jungmannlab/picasso/issues.
    """
    _check_path_length(path)
    precision = _check_precision(precision)
    names = _csv_columns(path)
    if names is None:
        raise FileFormatError(f"Could not read the table in {path}.")
    missing = [n for n in ("frame", "x [nm]", "y [nm]") if n not in names]
    if missing:
        raise FileFormatError(
            f"Abbelight NEO file {path} lacks the column(s) "
            f"{', '.join(missing)}."
        )
    columns = {"frame": "frame", "x": "x [nm]", "y": "y [nm]"}
    if "z [nm]" in names:
        columns["z"] = "z [nm]"
    if "uncertainty_xy [nm]" in names:
        values = _vendor_precision(
            columns,
            names,
            "uncertainty_xy [nm]",
            "uncertainty_xy [nm]",
            precision,
            path,
        )
    else:
        values = _vendor_precision(
            columns,
            names,
            "uncertainty_x [nm]",
            "uncertainty_y [nm]",
            precision,
            path,
        )
    if "z" in columns and "uncertainty_z [nm]" in names:
        columns["lpz"] = "uncertainty_z [nm]"
    if "intensity [photon]" in names:
        columns["photons"] = "intensity [photon]"
    if "offset [photon]" in names:
        columns["bg"] = "offset [photon]"
    for field, candidates in (
        ("sx", ("sigma_x [nm]", "sigma1 [nm]", "sigma [nm]")),
        ("sy", ("sigma_y [nm]", "sigma2 [nm]", "sigma [nm]")),
    ):
        for name in candidates:
            if name in names:
                columns[field] = name
                break
    units = {
        f: "nm" for f in TEXT_LENGTH_FIELDS if f in columns or f in values
    }
    return _import_text(
        path,
        step="abbelight2hdf",
        pixelsize=pixelsize,
        columns=columns,
        values=values,
        units=units,
        **_vendor_table_options(),
    )


def _check_precision(precision) -> float | None:
    """``precision`` (nm, one value for all localizations of an
    importer) as a float, or a ValueError if it is not positive; None
    stays None."""
    if precision is None:
        return None
    if isinstance(precision, bool):
        raise ValueError("precision must be a number.")
    try:
        value = float(precision)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"precision must be a number, not {precision!r}."
        ) from error
    if not (np.isfinite(value) and value > 0):
        raise ValueError(f"precision must be positive, not {value:g}.")
    return value


def _drop_non_positive_precision(
    locs: pd.DataFrame, path: str
) -> tuple[pd.DataFrame, int]:
    """``locs`` without the localizations whose ``lpx``, ``lpy`` or
    ``lpz`` is not positive (0, negative or missing), which Picasso
    cannot use, and their number; logged as a warning."""
    keep = np.ones(len(locs), dtype=bool)
    for name in ("lpx", "lpy", "lpz"):
        if name in locs.columns:
            with np.errstate(invalid="ignore"):
                keep &= locs[name].to_numpy() > 0
    n_dropped = int(len(locs) - keep.sum())
    if n_dropped:
        _log.warning(
            "%d of %d localizations of %s were not imported: their "
            "localization precision is not positive (0, negative or "
            "missing).",
            n_dropped,
            len(locs),
            path,
        )
        locs = locs[keep].reset_index(drop=True)
    return locs, n_dropped


# SMAP (https://github.com/jries/SMAP) stores localizations in a
# proprietary ``_sml.mat`` MATLAB file. The localization data lives in
# the ``saveloc.loc`` struct of column arrays (fields such as ``xnm``,
# ``ynm``, ``znm``, ``frame``, ``phot``, ``bg``, ``locprecnm``,
# ``locprecznm``, ``PSFxnm``). Coordinates and precisions are in nm and
# frames are 1-based. The unit mapping below mirrors SMAP's own
# Picasso exporter (``export_picasso_hdf5.m`` / ``savepicasso.m``).
_SMAP_SPLIT_MSG = (
    "This appears to be a SMAP split '_sml_p*.mat' file. Please re-save "
    "it in SMAP as a single file (not split into parts) and try again."
)


def _read_smap_loc_hdf5(path: str) -> dict:
    """Read the ``saveloc.loc`` struct from a MATLAB v7.3 (HDF5) SMAP
    file using h5py (scipy cannot read v7.3 files)."""
    with h5py.File(path, "r") as f:
        if any(key in f for key in ("lds", "partnames", "S")):
            raise ValueError(_SMAP_SPLIT_MSG)
        if "saveloc" in f and "loc" in f["saveloc"]:
            loc_group = f["saveloc"]["loc"]
        elif "loc" in f:
            loc_group = f["loc"]
        else:
            raise ValueError(
                f"Could not find SMAP localizations ('saveloc.loc') in "
                f"{path}. Is this a SMAP _sml.mat file?"
            )
        loc = {}
        for field in loc_group.keys():
            dataset = loc_group[field]
            if not isinstance(dataset, h5py.Dataset):
                continue
            value = np.atleast_1d(np.asarray(dataset).ravel())
            # Skip non-numeric fields (e.g. cell arrays stored as
            # HDF5 object references).
            if value.dtype.kind not in "fiu":
                continue
            loc[field] = value
    return loc


def _read_smap_loc(path: str) -> dict:
    """Read the localization struct (``saveloc.loc``) from a SMAP
    ``_sml.mat`` file as a dictionary mapping field names to 1-D numpy
    arrays.

    Supports both MATLAB v7/v5 (read with scipy) and v7.3/HDF5 (read
    with h5py) single-file saves. SMAP's split ``_sml_p*.mat`` parts
    format is detected and rejected with a clear message.

    Parameters
    ----------
    path : str
        Path to the SMAP ``_sml.mat`` file.

    Returns
    -------
    loc : dict
        Mapping of SMAP field name (e.g. ``"xnm"``) to a 1-D array.
    """
    from scipy.io import loadmat

    # MATLAB v7.3 files are HDF5-based (with an HDF5 user block) and must
    # be read with h5py; v7/v5 files are read with scipy.
    if h5py.is_hdf5(path):
        return _read_smap_loc_hdf5(path)

    mat = loadmat(path, struct_as_record=False, squeeze_me=True)
    if any(key in mat for key in ("lds", "partnames", "S")):
        raise ValueError(_SMAP_SPLIT_MSG)
    if "saveloc" in mat:
        loc_struct = getattr(mat["saveloc"], "loc", None)
    elif "loc" in mat:
        loc_struct = mat["loc"]
    else:
        loc_struct = None
    if loc_struct is None or not hasattr(loc_struct, "_fieldnames"):
        raise ValueError(
            f"Could not find SMAP localizations ('saveloc.loc') in "
            f"{path}. Is this a SMAP _sml.mat file?"
        )
    loc = {}
    for field in loc_struct._fieldnames:
        value = np.atleast_1d(np.asarray(getattr(loc_struct, field)).ravel())
        if value.dtype.kind not in "fiu":
            continue
        loc[field] = value
    return loc


def _smap_psf_widths(loc: dict, n: int, pixelsize: float):
    """Return ``(sx, sy)``, the PSF sigma in x and y in nm, as SMAP
    stores them.

    A neutral default of one camera pixel (``pixelsize`` nm) is used
    when the corresponding field is absent.
    """
    if "PSFxnm" in loc:
        sx = loc["PSFxnm"]
    else:
        sx = np.full(n, float(pixelsize))
    if "PSFynm" in loc:
        sy = loc["PSFynm"]
    elif "PSFxnm" in loc:
        sy = sx
    else:
        sy = np.full(n, float(pixelsize))
    return sx, sy


def _smap_locprec(loc: dict, n: int, precision: float | None, path: str):
    """Return ``(lpx, lpy)`` localization precision in nm.

    SMAP stores a single combined value (``locprecnm``); some files use
    separate ``locprecxnm``/``locprecynm`` instead. A file with neither
    takes ``precision`` for all localizations, or raises a
    MissingPrecisionError without it.
    """
    if "locprecnm" in loc:
        lpx = loc["locprecnm"]
        lpy = loc["locprecnm"]
    elif "locprecxnm" in loc:
        lpx = loc["locprecxnm"]
        lpy = loc.get("locprecynm", loc["locprecxnm"])
    elif precision is None:
        raise MissingPrecisionError(
            f"SMAP file {path} stores no localization precision "
            "(locprecnm). Give one value for all localizations (nm)."
        )
    else:
        lpx = lpy = np.full(n, precision)
    return lpx, lpy


def _add_smap_extra_columns(loc: dict, n: int, data: dict) -> None:
    """Add any additional (non-predefined) fields from the SMAP file to
    ``data`` in place, with their names sanitized to valid identifiers."""
    used_fields = {
        "frame",
        "xnm",
        "ynm",
        "znm",
        "phot",
        "PSFxnm",
        "PSFynm",
        "bg",
        "locprecnm",
        "locprecxnm",
        "locprecynm",
        "locprecznm",
    }
    for field, values in loc.items():
        if field in used_fields or len(values) != n:
            continue
        name = _sanitize_column_name(field)
        if name in data:
            continue
        if values.dtype.kind == "f":
            values = values.astype(np.float32)
        data[name] = values


def import_smap(
    path: str, pixelsize: float, *, precision: float | None = None
) -> tuple[pd.DataFrame, list[dict]]:
    """Import localization data from a SMAP ``_sml.mat`` file.

    Fields that do not map onto predefined Picasso columns (e.g.,
    ``channel``, ``numberInGroup``) are kept as extra columns, with
    their names sanitized to valid identifiers.

    ``lpx`` and ``lpy`` come from ``locprecnm`` (or ``locprecxnm`` and
    ``locprecynm``). A file without a localization precision needs
    ``precision``, one value for all localizations. Localizations whose
    precision is not positive (0, negative or missing) are dropped
    (logged as a warning), as Picasso cannot use them.

    Parameters
    ----------
    path : str
        The path to the SMAP ``_sml.mat`` file.
    pixelsize : float
        Camera pixel size in nm, recorded in the metadata; the field of
        view (``Width`` and ``Height``, camera pixels) is derived from
        the coordinates with it.
    precision : float or None, optional
        Localization precision in nm (positive) of every localization,
        used for ``lpx`` and ``lpy`` only if the file stores no
        precision; recorded in the metadata (``"Precision (nm)"``).
        Default is None.

    Returns
    -------
    locs : pd.DataFrame
        The localization data imported from the file (lengths in nm, as
        in SMAP).
    info : list of dicts
        Minimal metadata information.

    Raises
    ------
    MissingPrecisionError
        If the file stores no localization precision and ``precision``
        is not given.
    ValueError
        If the file lacks ``xnm``, ``ynm`` or ``frame``, or
        ``precision`` is not positive.
    """
    _check_path_length(path)
    precision = _check_precision(precision)
    loc = _read_smap_loc(path)
    missing = [c for c in ("xnm", "ynm", "frame") if c not in loc]
    if missing:
        raise ValueError(
            f"SMAP file {path} is missing required fields: {missing}. "
            f"Found fields: {list(loc.keys())}."
        )
    n = len(loc["xnm"])

    # SMAP frames are 1-based; make them start at zero (robust to any
    # offset, mirroring import_ts).
    frames = loc["frame"].astype(np.int64)
    frames = frames - np.min(frames)
    x = loc["xnm"]
    y = loc["ynm"]

    data = {
        "frame": frames.astype(np.uint32),
        "x": x.astype(np.float32),
        "y": y.astype(np.float32),
    }
    # z is stored in nm in both SMAP and Picasso.
    if "znm" in loc:
        data["z"] = loc["znm"].astype(np.float32)

    photons = loc["phot"] if "phot" in loc else np.ones(n)
    data["photons"] = np.broadcast_to(photons, (n,)).astype(np.float32)

    sx, sy = _smap_psf_widths(loc, n, pixelsize)
    data["sx"] = np.asarray(sx, dtype=np.float32)
    data["sy"] = np.asarray(sy, dtype=np.float32)

    bg = loc["bg"] if "bg" in loc else np.zeros(n)
    data["bg"] = np.broadcast_to(bg, (n,)).astype(np.float32)

    has_precision = any(name in loc for name in ("locprecnm", "locprecxnm"))
    lpx, lpy = _smap_locprec(loc, n, precision, path)
    data["lpx"] = np.asarray(lpx, dtype=np.float32)
    data["lpy"] = np.asarray(lpy, dtype=np.float32)

    if "znm" in loc and "locprecznm" in loc:
        data["lpz"] = loc["locprecznm"].astype(np.float32)

    _add_smap_extra_columns(loc, n, data)

    locs = pd.DataFrame(data)
    locs, n_dropped = _drop_non_positive_precision(locs, path)
    locs.sort_values(kind="quicksort", by="frame", inplace=True)

    img_info = lib.step_info("smap2hdf")
    img_info["File"] = path
    img_info["Frames"] = int(np.max(frames)) + 1
    img_info["Height"] = _canvas_pixels(y, pixelsize)
    img_info["Width"] = _canvas_pixels(x, pixelsize)
    img_info["Pixelsize"] = float(pixelsize)
    if not has_precision:
        img_info["Precision (nm)"] = precision
    if n_dropped:
        img_info["Localizations with precision <= 0"] = n_dropped

    return locs, [img_info]


def export_smap(path: str, locs: pd.DataFrame, info: list[dict]) -> None:
    """Export localizations as a SMAP ``_sml.mat`` file.

    The file is written as a MATLAB-5 (``-v7``-compatible) file that
    SMAP's loader reads natively: it contains the top-level ``saveloc``
    struct (with ``loc`` and ``info`` sub-structs) and a ``fileformat``
    struct. SMAP recognizes the file as localizations via the ``_sml``
    suffix, which is enforced here.

    Parameters
    ----------
    path : str
        The path where the .mat file will be saved. The ``_sml.mat``
        suffix is enforced.
    locs : pd.DataFrame
        The localization data to be exported.
    info : list of dicts
        Metadata dictionaries.
    """
    from scipy.io import savemat

    pixelsize = lib.get_from_metadata(info, "Pixelsize", raise_error=True)

    # SMAP recognizes a localization file by the '_sml' suffix.
    base, ext = os.path.splitext(path)
    if not base.endswith("_sml"):
        base = base + "_sml"
    path = base + ".mat"

    n = len(locs)

    def column(name: str, default: float = 0.0) -> np.ndarray:
        """Return a (N, 1) float64 column for a Picasso field, or a
        default-filled column if the field is absent."""
        if name in locs.columns:
            values = locs[name].to_numpy(dtype=np.float64)
        else:
            values = np.full(n, default, dtype=np.float64)
        return values.reshape(-1, 1)

    loc = {
        # SMAP frames are 1-based; lengths are in nm in both.
        "frame": column("frame") + 1,
        "xnm": column("x"),
        "ynm": column("y"),
        "phot": column("photons"),
        "bg": column("bg"),
        "locprecnm": (column("lpx") + column("lpy")) / 2,
        "PSFxnm": column("sx", pixelsize),
        "PSFynm": column("sy", pixelsize),
        "channel": np.zeros((n, 1)),
    }
    if "z" in locs.columns:
        loc["znm"] = column("z")  # already in nm
        if "lpz" in locs.columns:
            loc["locprecznm"] = column("lpz")  # already in nm

    # SMAP's field of view is in camera pixels
    width = lib.get_from_metadata(info, "Width")
    height = lib.get_from_metadata(info, "Height")
    if width is None:
        width = _canvas_pixels(locs["x"], pixelsize)
    if height is None:
        height = _canvas_pixels(locs["y"], pixelsize)
    px_um = float(pixelsize) / 1000.0
    smap_info = {
        "Width": float(width),
        "Height": float(height),
        "roi": np.array([[0.0, 0.0, float(width), float(height)]]),
        "cam_pixelsize_um": np.array([[px_um, px_um]]),
    }

    out = {
        "saveloc": {"loc": loc, "info": smap_info},
        "fileformat": {"name": "sml"},
    }
    savemat(path, out, do_compression=True)


# PyME (python-microscopy, PYMEVisualize) localization files

#: Extensions of PyME localization files: ``.h5r`` holds the raw fit
#: results of PyME's localization, ``.hdf`` the (processed) localizations
#: saved by PYMEVisualize. PyME recognizes HDF5 files only by these.
PYME_EXTENSIONS = (".h5r", ".hdf")

#: Nested fields of PyME's raw fit results that describe the fit itself
#: (ROI slices, starting parameters) rather than the localization.
_PYME_SKIPPED_PREFIXES = ("slicesUsed_", "startParams_")

#: Picasso columns that ``export_pyme_multi`` converts to PyME columns,
#: i.e., which are not copied as they are.
_PYME_EXPORTED_COLUMNS = (
    "frame",
    "x",
    "y",
    "z",
    "lpx",
    "lpy",
    "lpz",
    "sx",
    "sy",
    "photons",
    "bg",
)


def is_pyme_file(path: str) -> bool:
    """Whether ``path`` names a PyME localization file (``.h5r`` or
    ``.hdf``; a Picasso ``.hdf5`` file is not one).

    Parameters
    ----------
    path : str
        Path to a file.

    Returns
    -------
    bool
        True for the ``.h5r`` and ``.hdf`` extensions.
    """
    return os.path.splitext(path)[1].lower() in PYME_EXTENSIONS


def _pyme_flatten(records: np.ndarray) -> dict[str, np.ndarray]:
    """Flatten a (nested) structured array into columns named the way
    PyME does, i.e., ``fitResults.x0`` becomes ``fitResults_x0``.

    Fields that hold arrays rather than one value per localization are
    skipped.
    """
    columns = {}

    def visit(values: np.ndarray, prefix: str) -> None:
        names = values.dtype.names
        if names is None:
            if values.ndim == 1:
                columns[prefix] = values
            return
        for name in names:
            visit(values[name], f"{prefix}_{name}" if prefix else name)

    visit(records, "")
    return columns


def _pyme_table_columns(table) -> set[str]:
    """Flattened column names of a PyTables table."""
    return {name.replace("/", "_") for name in table.colpathnames}


def _pyme_find_table(h5file, path: str):
    """The table of a PyME file holding the localizations.

    Like PYMEVisualize, the first table with ``x`` and ``y`` columns is
    used, preferring ``FitResults`` in ``.h5r`` and ``Localizations``
    in ``.hdf`` files. The fiducials (``DriftResults``) are used only if
    there is no other table.
    """
    tables_ = h5file.list_nodes("/", classname="Table")
    is_h5r = path.lower().endswith(".h5r")
    preferred = "FitResults" if is_h5r else "Localizations"
    order = {preferred: 0, "DriftResults": 2}
    tables_ = sorted(tables_, key=lambda t: order.get(t._v_name, 1))
    for table in tables_:
        names = _pyme_table_columns(table)
        if {"x", "y"} <= names or {"fitResults_x0", "fitResults_y0"} <= names:
            return table
    raise ValueError(
        f"PyME file {path} does not contain a table of localizations "
        "(no table with x and y columns). Found tables: "
        f"{[t._v_name for t in tables_]}."
    )


def _pyme_metadata_value(value):
    """Convert a PyME metadata value into a JSON-serializable Python
    object, or None if it cannot be represented."""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    elif isinstance(value, np.generic):
        value = value.item()
    elif isinstance(value, np.ndarray):
        value = value.tolist()
    try:
        json.dumps(value, default=_json_default)
    except (TypeError, ValueError):
        return None
    return value


def _pyme_read_metadata(h5file) -> dict:
    """Read PyME metadata (attributes of the groups under ``/MetaData``)
    into a flat dictionary with keys such as ``"voxelsize.x"``."""
    metadata = {}
    if "/MetaData" not in h5file:
        return metadata
    for group in h5file.walk_groups("/MetaData"):
        prefix = group._v_pathname[len("/MetaData") :].strip("/")
        prefix = prefix.replace("/", ".")
        attrs = group._v_attrs
        for name in attrs._f_list("user"):
            try:
                value = getattr(attrs, name)
            except Exception as error:  # noqa: BLE001 - unreadable pickles
                _log.debug("PyME metadata %s not read: %s", name, error)
                continue
            value = _pyme_metadata_value(value)
            if value is not None:
                metadata[f"{prefix}.{name}" if prefix else name] = value
    return metadata


def _pyme_read(path: str) -> tuple[dict[str, np.ndarray], dict]:
    """Read the localizations and metadata of a PyME file.

    Returns
    -------
    columns : dict
        Flattened localization columns, see ``_pyme_flatten``.
    metadata : dict
        Flat PyME metadata, see ``_pyme_read_metadata``.
    """
    import tables

    with tables.open_file(path, "r") as h5file:
        records = _pyme_find_table(h5file, path).read()
        metadata = _pyme_read_metadata(h5file)
    columns = {
        name: values
        for name, values in _pyme_flatten(records).items()
        if not name.startswith(_PYME_SKIPPED_PREFIXES)
    }
    return columns, metadata


def _pyme_pixelsize_from_metadata(metadata: dict) -> float | None:
    """Camera pixel size (nm) from PyME metadata, which stores it in um
    as ``voxelsize.x``; None if it is missing or invalid."""
    value = metadata.get("voxelsize.x")
    if isinstance(value, (int, float)) and value > 0:
        return 1000.0 * float(value)
    return None


def pyme_pixelsize(path: str) -> float | None:
    """Read the camera pixel size stored in a PyME localization file.

    Parameters
    ----------
    path : str
        Path to the PyME ``.h5r`` or ``.hdf`` file.

    Returns
    -------
    pixelsize : float or None
        Camera pixel size in nm (PyME stores ``voxelsize.x`` in um), or
        None if the file does not store it or cannot be read.
    """
    import tables

    try:
        with tables.open_file(path, "r") as h5file:
            if "/MetaData/voxelsize" not in h5file:
                return None
            attrs = h5file.get_node("/MetaData/voxelsize")._v_attrs
            value = _pyme_metadata_value(getattr(attrs, "x", None))
    except Exception as error:  # noqa: BLE001 - not a readable HDF5 file
        _log.debug("PyME pixel size of %s not read: %s", path, error)
        return None
    return _pyme_pixelsize_from_metadata({"voxelsize.x": value})


def _pyme_photons_per_count(metadata: dict) -> float | None:
    """Photons per camera count, ``Camera.ElectronsPerCount /
    Camera.TrueEMGain``, from PyME metadata; None if unknown."""
    per_count = metadata.get("Camera.ElectronsPerCount")
    gain = metadata.get("Camera.TrueEMGain", 1)
    if not isinstance(per_count, (int, float)) or per_count <= 0:
        return None
    if not isinstance(gain, (int, float)) or gain <= 0:
        return None
    return float(per_count) / float(gain)


def _pyme_picasso_infos(metadata: dict) -> list[list[dict]] | None:
    """Picasso metadata of each channel stored by ``export_pyme_multi``
    (``Picasso.Info``), or None if there is none."""
    raw = metadata.get("Picasso.Info")
    if not isinstance(raw, str):
        return None
    try:
        infos = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(infos, list) or not all(
        isinstance(info, list) and info and isinstance(info[0], dict)
        for info in infos
    ):
        return None
    return infos


def _pyme_restore_info(
    restored: list[dict], imported: list[dict], probe: int | None = None
) -> list[dict]:
    """Picasso metadata of a channel exported by ``export_pyme_multi``,
    updated with the canvas (and its offset, see ``lib.fit_canvas``) of
    the imported localizations.

    Parameters
    ----------
    restored : list of dicts
        Picasso metadata stored in the PyME file.
    imported : list of dicts
        Metadata created by ``import_pyme``.
    probe : int or None, optional
        PyME channel (``probe``) of the localizations, if split.

    Returns
    -------
    info : list of dicts
        ``restored`` with the imported canvas and a dictionary on the
        import appended.
    """
    canvas_keys = (*lib.CANVAS_OFFSET_KEYS, *lib.CAMERA_SIZE_KEYS)
    info = copy.deepcopy(restored)
    for inf in info:
        for key in canvas_keys:
            inf.pop(key, None)
        for key in ("Width", "Height"):
            if key in inf:
                inf[key] = imported[0][key]
    # Render reads the canvas from the first dictionary
    info[0]["Width"] = imported[0]["Width"]
    info[0]["Height"] = imported[0]["Height"]
    added = {
        key: value
        for key, value in imported[0].items()
        if key in ("Generated by", "File", "PyME metadata", *canvas_keys)
    }
    if probe is not None:
        added["PyME probe"] = probe
    info.append(added)
    return info


def _pyme_frames(t: np.ndarray | None, n: int) -> np.ndarray:
    """Frames of the localizations from PyME's ``t`` (``tIndex``),
    starting at 0; all 0 without ``t``."""
    if t is None:
        return np.zeros(n, dtype=np.int64)
    frames = np.rint(np.nan_to_num(t)).astype(np.int64)
    if n and frames.min() < 0:
        frames -= frames.min()
    return frames


def _pyme_precisions(
    take: Callable, n: int, is_3d: bool, precision: float | None, path: str
) -> dict:
    """``lpx``, ``lpy`` and, in 3D, ``lpz`` (float32) from the columns
    of a PyME file that ``take`` returns, see ``import_pyme``: one of
    ``lpx`` and ``lpy`` for both if only one is present, ``precision``
    if neither is (a MissingPrecisionError without it, unless the file
    holds no localizations)."""
    lpx = take("error_x", "fitError_x0")
    lpy = take("error_y", "fitError_y0")
    if lpx is None:
        lpx = lpy
    if lpy is None:
        lpy = lpx
    if lpx is None:
        if precision is None and n:
            raise MissingPrecisionError(
                f"PyME file {path} stores no localization precision "
                "(error_x, error_y). Give one value for all localizations "
                "(nm)."
            )
        lpx = lpy = np.full(n, precision if precision is not None else 1.0)
    precisions = {"lpx": lpx.astype(np.float32), "lpy": lpy.astype(np.float32)}
    if is_3d:
        lpz = take("error_z", "fitError_z0")
        if lpz is not None:
            precisions["lpz"] = lpz.astype(np.float32)
    return precisions


def _pyme_sigmas(
    take: Callable, n: int, pixelsize: float
) -> tuple[np.ndarray, np.ndarray, bool]:
    """PSF widths in x and y (nm) from the columns of a PyME file that
    ``take`` returns, see ``import_pyme``, and whether the file has
    any; one camera pixel if not."""
    sx = take("sigx", "fitResults_sigmax")
    sy = take("sigy", "fitResults_sigmay")
    if sx is None or sy is None:
        sigma = take("sig", "fitResults_sigma")
        sx = sigma if sx is None else sx
        sy = sigma if sy is None else sy
    if sx is None:
        sx = sy
    if sy is None:
        sy = sx
    has_sigma = sx is not None
    if not has_sigma:
        sx = sy = np.full(n, pixelsize)  # one camera pixel
    return sx, sy, has_sigma


def _pyme_photons_from_amplitude(
    amplitude: np.ndarray | None,
    sx: np.ndarray,
    sy: np.ndarray,
    pixelsize: float,
    to_photons: float,
    n: int,
) -> np.ndarray:
    """Photons as the integral of the fitted Gaussian, ``2 pi A sx sy``,
    see ``import_pyme``; 1 without an amplitude (or PSF width)."""
    if amplitude is None:
        return np.ones(n)
    # the amplitude is per camera pixel, so the widths are taken in
    # camera pixels
    return (
        amplitude.astype(np.float64)
        * 2
        * np.pi
        * (sx / pixelsize)
        * (sy / pixelsize)
        * to_photons
    )


def _pyme_background(take: Callable, to_photons: float, n: int) -> np.ndarray:
    """Background (photons per pixel) from the columns of a PyME file
    that ``take`` returns, see ``import_pyme``: ``bg``, else the fitted
    background plus the subtracted one, converted to photons, else 0."""
    bg = take("bg")
    if bg is not None:
        return bg
    bg = take("fitResults_background")
    if bg is None:
        return np.zeros(n)
    subtracted = take("subtractedBackground")
    if subtracted is not None:
        bg = bg + subtracted
    return bg * to_photons


def _pyme_add_extra_columns(
    data: dict, columns: dict[str, np.ndarray], used: set[str]
) -> None:
    """Add the numeric PyME ``columns`` not ``used`` for Picasso's
    columns to ``data``, with sanitized names; float columns as
    float32."""
    for name, values in columns.items():
        if name in used or values.dtype.kind not in "biuf":
            continue
        name = _sanitize_column_name(name)
        if name in data:
            continue
        if values.dtype.kind == "f":
            values = values.astype(np.float32)
        data[name] = values


def import_pyme(
    path: str,
    pixelsize: float | None = None,
    *,
    precision: float | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Import localization data from a PyME (python-microscopy,
    PYMEVisualize) file.

    Reads both the raw fit results of PyME's localization (``.h5r``,
    table ``FitResults`` with nested ``fitResults``/``fitError``
    fields) and the localizations saved by PYMEVisualize (``.hdf``,
    usually table ``Localizations``). PyME stores x, y, z, the PSF
    widths and the localization precisions in nm and frames as ``t``
    (``tIndex`` in ``.h5r``), starting at 0. The columns are converted
    as follows (the first column found is used):

    - ``frame``: ``t``, ``tIndex``.
    - ``x``, ``y``: ``x``/``fitResults_x0``, ``y``/``fitResults_y0`` (nm).
    - ``z``: ``z``, ``fitResults_z0`` (nm). Omitted if all values are
      zero, i.e., for 2D data, for which PYMEVisualize adds ``z = 0``.
    - ``lpx``, ``lpy``: ``error_x``/``fitError_x0``,
      ``error_y``/``fitError_y0`` (nm; one is used for both if only one
      is present, ``precision`` if neither is). Localizations whose
      precision is not positive (0, negative or missing) are dropped
      (logged as a warning), as Picasso cannot use them.
    - ``lpz``: ``error_z``, ``fitError_z0`` (nm), 3D data only.
    - ``sx``, ``sy``: ``sigx``/``fitResults_sigmax``,
      ``sigy``/``fitResults_sigmay``, otherwise ``sig``/
      ``fitResults_sigma`` for both (nm; one camera pixel if absent).
    - ``photons``: ``nPhotons``. Otherwise the integral of the fitted
      Gaussian, ``2 pi A sx sy`` (``A``/``fitResults_A`` is the peak
      amplitude in camera counts), converted to photons with
      ``Camera.ElectronsPerCount / Camera.TrueEMGain`` from the
      metadata. **If the metadata does not store the camera
      conversion, the photons are given in camera counts.** 1 if there
      is no amplitude or PSF sigma.
    - ``bg``: ``bg`` (files exported by Picasso), otherwise
      ``fitResults_background + subtractedBackground`` (camera counts
      per pixel, converted to photons as above), otherwise 0.

    All other numeric columns (e.g., ``A``, ``probe``, ``nchi2``,
    ``clumpIndex``, ``dbscanClumpID``) are kept as extra columns, with
    their names sanitized. Several channels stored in one file (PyME's
    ``probe`` column) can be split with ``split_pyme_channels``.

    If a localization lies left of or above the camera image, e.g.,
    after drift correction, the canvas is extended with
    ``lib.fit_canvas`` rather than removing the localization. Files
    exported by Picasso (``export_pyme_multi``) with a single channel
    get their Picasso metadata back.

    Parameters
    ----------
    path : str
        The path to the PyME ``.h5r`` or ``.hdf`` file.
    pixelsize : float or None, optional
        Camera pixel size in nm, used only if the file does not store
        it (``voxelsize.x``). Default is None.
    precision : float or None, optional
        Localization precision in nm (positive) of every localization,
        used for ``lpx`` and ``lpy`` only if the file stores no
        precision; recorded in the metadata (``"Precision (nm)"``).
        Default is None.

    Returns
    -------
    locs : pd.DataFrame
        The localization data imported from the file.
    info : list of dicts
        Minimal metadata information, including the PyME metadata
        (``"PyME metadata"``).

    Raises
    ------
    MissingPrecisionError
        If the file stores no localization precision and ``precision``
        is not given.
    ValueError
        If the file contains no localizations, stores no pixel size
        and ``pixelsize`` is not given, or ``precision`` is not
        positive.
    """
    _check_path_length(path)
    precision = _check_precision(precision)
    columns, metadata = _pyme_read(path)
    file_pixelsize = _pyme_pixelsize_from_metadata(metadata)
    if file_pixelsize is not None:
        pixelsize = file_pixelsize
    elif pixelsize is None:
        raise ValueError(
            f"PyME file {path} does not store the camera pixel size "
            "(voxelsize.x); please provide it."
        )
    pixelsize = float(pixelsize)

    used = set()

    def take(*names: str) -> np.ndarray | None:
        """The first of the given columns present (as float64), marked
        as converted, i.e., not copied as an extra column."""
        for name in names:
            if name in columns:
                used.add(name)
                return columns[name].astype(np.float64)
        return None

    x = take("x", "fitResults_x0")
    y = take("y", "fitResults_y0")
    if x is None or y is None:
        raise ValueError(f"PyME file {path} has no x and y columns.")
    n = len(x)
    frames = _pyme_frames(take("t", "tIndex"), n)

    data = {
        "frame": frames.astype(np.uint32),
        "x": x.astype(np.float32),  # nm in both PyME and Picasso
        "y": y.astype(np.float32),
    }

    z = take("z", "fitResults_z0")
    is_3d = z is not None and bool(np.any(np.nan_to_num(z) != 0))
    if is_3d:
        data["z"] = z.astype(np.float32)  # nm in both PyME and Picasso
    has_precision = any(
        name in columns
        for name in ("error_x", "fitError_x0", "error_y", "fitError_y0")
    )
    data.update(_pyme_precisions(take, n, is_3d, precision, path))

    sx, sy, has_sigma = _pyme_sigmas(take, n, pixelsize)
    per_count = _pyme_photons_per_count(metadata)
    to_photons = 1.0 if per_count is None else per_count
    photons = take("nPhotons")
    if photons is None:
        # the amplitude is kept as an extra column, too
        amplitude = columns.get("A", columns.get("fitResults_A"))
        photons = _pyme_photons_from_amplitude(
            amplitude if has_sigma else None, sx, sy, pixelsize, to_photons, n
        )
    data["photons"] = photons.astype(np.float32)
    data["sx"] = sx.astype(np.float32)
    data["sy"] = sy.astype(np.float32)
    data["bg"] = _pyme_background(take, to_photons, n).astype(np.float32)
    _pyme_add_extra_columns(data, columns, used)

    locs = pd.DataFrame(data)
    locs, n_dropped = _drop_non_positive_precision(locs, path)
    locs.sort_values(kind="quicksort", by="frame", inplace=True)
    locs.reset_index(drop=True, inplace=True)

    # the canvas covers the camera ROI and every localization
    width = metadata.get("Camera.ROIWidth")
    height = metadata.get("Camera.ROIHeight")
    width = int(width) if isinstance(width, (int, float)) else 0
    height = int(height) if isinstance(height, (int, float)) else 0
    width = max(width, _canvas_pixels(data["x"], pixelsize))
    height = max(height, _canvas_pixels(data["y"], pixelsize))

    img_info = lib.step_info("pyme2hdf")
    img_info["File"] = path
    img_info["Frames"] = int(np.max(frames)) + 1 if n else 1
    img_info["Height"] = max(height, 1)
    img_info["Width"] = max(width, 1)
    img_info["Pixelsize"] = pixelsize
    if not has_precision and n:
        img_info["Precision (nm)"] = precision
    if n_dropped:
        img_info["Localizations with precision <= 0"] = n_dropped
    img_info["PyME metadata"] = {
        key: value
        for key, value in metadata.items()
        if not key.startswith("Picasso.")
    }
    info = [img_info]
    # localizations left of or above the camera image are kept
    lib.fit_canvas([locs], [info])

    restored = _pyme_picasso_infos(metadata)
    if restored is not None and len(restored) == 1:
        info = _pyme_restore_info(restored[0], info)
    return locs, info


def _split_by_column(
    locs: pd.DataFrame, column: str
) -> list[tuple[int | None, pd.DataFrame]]:
    """Localizations per (rounded, integer) value of ``column``, sorted
    by value, without ``column``.

    Returns
    -------
    list of tuples
        ``(value, locs)`` per value. With at most one value, a single
        ``(value or None, locs)`` that keeps every localization.
    """
    rounded = np.rint(locs[column].to_numpy(dtype=np.float64))
    values = np.unique(rounded[np.isfinite(rounded)]).astype(np.int64)
    if len(values) <= 1:
        value = int(values[0]) if len(values) else None
        return [(value, locs.drop(columns=column))]
    return [
        (
            int(value),
            locs[rounded == value].drop(columns=column).reset_index(drop=True),
        )
        for value in values
    ]


def split_pyme_channels(
    path: str, locs: pd.DataFrame, info: list[dict]
) -> list[tuple[str, pd.DataFrame, list[dict]]]:
    """Split localizations imported with ``import_pyme`` into one
    channel per PyME ``probe`` value.

    PyME stores several channels in one file with an integer ``probe``
    column, Picasso one channel per file.

    Parameters
    ----------
    path : str
        The path to the PyME file the localizations were imported from.
    locs : pd.DataFrame
        Localizations returned by ``import_pyme``.
    info : list of dicts
        Metadata returned by ``import_pyme``.

    Returns
    -------
    channels : list of tuples
        ``(path, locs, info)`` per channel, sorted by ``probe``. With a
        single channel, the input is returned (without a constant
        ``probe`` column). Otherwise, each channel's path is
        ``<base>_probe<k><ext>``, its localizations do not contain the
        ``probe`` column and its metadata is the Picasso metadata stored
        by ``export_pyme_multi`` (if present) or a copy of ``info``,
        with the probe value added (``"PyME probe"``).
    """
    if "probe" not in locs.columns:
        return [(path, locs, info)]
    parts = _split_by_column(locs, "probe")
    if len(parts) == 1:
        return [(path, parts[0][1], info)]
    values = [value for value, _ in parts]

    restored = None
    try:
        import tables

        with tables.open_file(path, "r") as h5file:
            restored = _pyme_picasso_infos(_pyme_read_metadata(h5file))
    except Exception as error:  # noqa: BLE001 - restoring is optional
        _log.debug("Picasso metadata of %s not restored: %s", path, error)
        restored = None
    if restored is not None and list(values) != list(range(len(restored))):
        restored = None

    base, ext = os.path.splitext(path)
    channels = []
    for value, channel_locs in parts:
        if restored is not None:
            channel_info = _pyme_restore_info(
                restored[value], info, int(value)
            )
        else:
            channel_info = copy.deepcopy(info)
            channel_info[-1]["PyME probe"] = int(value)
        channels.append(
            (f"{base}_probe{value}{ext}", channel_locs, channel_info)
        )
    return channels


def _pyme_channel_table(
    locs: pd.DataFrame, info: list[dict], pixelsize: float, probe: int
) -> pd.DataFrame:
    """PyME columns of one channel, see ``export_pyme_multi``."""
    n = len(locs)
    # PyME's coordinates refer to the camera image, i.e., without the
    # translation of the canvas (see lib.fit_canvas)
    offset_x, offset_y = (
        lib.get_from_metadata(info, key, 0) for key in lib.CANVAS_OFFSET_KEYS
    )

    def column(name: str, default: float = 0.0) -> np.ndarray:
        """A Picasso column as float64, or a default-filled one if the
        column is absent."""
        if name in locs.columns:
            return locs[name].to_numpy(dtype=np.float64)
        return np.full(n, default, dtype=np.float64)

    table = {
        "x": column("x") - offset_x,  # nm in both PyME and Picasso
        "y": column("y") - offset_y,
        "t": column("frame").astype(np.int32),
        "error_x": column("lpx"),
        "error_y": column("lpy"),
        "nPhotons": column("photons"),
        "sigx": column("sx", pixelsize),
        "sigy": column("sy", pixelsize),
        "bg": column("bg"),
    }
    if "z" in locs.columns:
        table["z"] = column("z")  # nm in both PyME and Picasso
        if "lpz" in locs.columns:
            table["error_z"] = column("lpz")
    for key, values in table.items():
        if values.dtype.kind == "f":
            table[key] = values.astype(np.float32)
    table["probe"] = np.full(n, probe, dtype=np.int32)
    _pyme_copy_other_columns(table, locs)
    return pd.DataFrame(table)


def _pyme_copy_other_columns(table: dict, locs: pd.DataFrame) -> None:
    """Copy the numeric columns of ``locs`` that are not converted to
    PyME's (``_PYME_EXPORTED_COLUMNS``) to ``table`` as they are, with
    sanitized names, see ``export_pyme_multi``."""
    for name in locs.columns:
        if name in _PYME_EXPORTED_COLUMNS:
            continue
        values = locs[name].to_numpy()
        if values.dtype.kind not in "biuf":
            continue
        name = _sanitize_column_name(name)
        if name not in table:
            table[name] = values


def _pyme_write_metadata(h5file, entries: dict) -> None:
    """Write PyME metadata, i.e., ``"a.b.c": value`` as the attribute
    ``c`` of the group ``/MetaData/a/b``."""
    for key, value in entries.items():
        *groups, name = key.split(".")
        where = "/".join(["", "MetaData", *groups])
        if where in h5file:
            group = h5file.get_node(where)
        else:
            parent, child = where.rsplit("/", 1)
            group = h5file.create_group(
                parent or "/", child, createparents=True
            )
        group._f_setattr(name, value)


def export_pyme(path: str, locs: pd.DataFrame, info: list[dict]) -> None:
    """Export localizations as a PyME ``.hdf`` file that PYMEVisualize
    opens, see ``export_pyme_multi``.

    Parameters
    ----------
    path : str
        The path where the file will be saved. The ``.hdf`` extension
        is enforced.
    locs : pd.DataFrame
        The localization data to be exported.
    info : list of dicts
        Metadata dictionaries.
    """
    export_pyme_multi(path, [locs], [info])


def _pyme_camera_size(infos: list[list[dict]], axis: int) -> int:
    """Size of the camera image along x (0) or y (1) of the largest of
    the channels' ``infos``, i.e., the canvas without its translation
    (see ``lib.fit_canvas``); 0 if none is recorded."""
    sizes = []
    for info in infos:
        size = lib.get_from_metadata(info, lib.CAMERA_SIZE_KEYS[axis])
        if size is None:
            size = lib.get_from_metadata(info, ("Width", "Height")[axis])
        if size is not None:
            sizes.append(int(size))
    return max(sizes, default=0)


def _pyme_export_metadata(
    infos: list[list[dict]],
    pixelsize: float,
    channel_names: list[str] | None,
) -> dict:
    """The PyME metadata of a file written by ``export_pyme_multi``:
    the pixel size, the camera image size, the Picasso metadata of each
    channel and, if given, the channel names."""
    metadata = {
        "voxelsize.x": pixelsize / 1000,
        "voxelsize.y": pixelsize / 1000,
        "voxelsize.units": "um",
    }
    width = _pyme_camera_size(infos, 0)
    height = _pyme_camera_size(infos, 1)
    if width and height:
        metadata["Camera.ROIWidth"] = width
        metadata["Camera.ROIHeight"] = height
    try:
        metadata["Picasso.Info"] = json.dumps(
            [list(info) for info in infos],
            default=_json_default,
            ensure_ascii=True,
        )
    except (TypeError, ValueError) as e:
        warnings.warn(
            "Could not store the Picasso metadata in the PyME file "
            f"({type(e).__name__}: {e}).",
            stacklevel=3,
        )
    if channel_names is not None:
        metadata["Picasso.ChannelNames"] = json.dumps(
            list(channel_names), ensure_ascii=True
        )
    return metadata


def export_pyme_multi(
    path: str,
    locs: list[pd.DataFrame],
    infos: list[list[dict]],
    *,
    channel_names: list[str] | None = None,
) -> None:
    """Export one or more channels as a single PyME ``.hdf`` file that
    PYMEVisualize opens (the format of its "Save filtered
    localizations").

    The localizations are stored in the table ``Localizations`` with
    the PyME columns (lengths in nm):

    - ``x``, ``y``: ``x``, ``y`` converted to nm.
    - ``t``: ``frame``.
    - ``z``, ``error_z``: ``z``, ``lpz`` (3D data only).
    - ``error_x``, ``error_y``: ``lpx``, ``lpy`` converted to nm.
    - ``nPhotons``: ``photons``.
    - ``sigx``, ``sigy``: ``sx``, ``sy`` converted to nm.
    - ``bg``: ``bg`` (photons per pixel).
    - ``probe``: the index of the channel, i.e., PyME shows the
      channels as ``chan0``, ``chan1``, etc.

    All other numeric columns (e.g., ``group``, ``net_gradient``) are
    copied as they are. With several channels, only the columns present
    in all of them are stored.

    Note that the PyME columns ``A`` (peak amplitude in camera counts)
    and ``sig`` are not written: PYMEVisualize filters the
    localizations by these by default (``sig`` between 95 and 200 nm),
    which would hide localizations without notice. Its default filter
    of ``error_x`` and ``error_y`` (below 30 nm) applies, though, and
    may need to be changed in PYMEVisualize.

    Like in PyME, the coordinates refer to the camera image, i.e., a
    translation of the canvas (``lib.fit_canvas``, e.g., after moving a
    channel beyond the top left edge) is undone.

    The metadata stores the pixel size (``voxelsize.x``/``.y`` in um),
    the camera image size (``Camera.ROIWidth``/``ROIHeight``) and
    Picasso's metadata of each channel (``Picasso.Info``, a JSON
    string), which ``import_pyme`` and ``split_pyme_channels`` restore.

    Parameters
    ----------
    path : str
        The path where the file will be saved. The ``.hdf`` extension
        is enforced, as PyME does not recognize ``.hdf5`` files.
    locs : list of pd.DataFrames
        The localizations of each channel.
    infos : list of lists of dicts
        Metadata of each channel.
    channel_names : list of strs or None, optional
        Names of the channels, stored as ``Picasso.ChannelNames``.
        Default is None, i.e., not stored.

    Raises
    ------
    ValueError
        If no channel is given or the channels' pixel sizes differ.
    """
    import tables

    if not len(locs) or len(locs) != len(infos):
        raise ValueError(
            "Provide the localizations and the metadata of each channel."
        )
    pixelsizes = [
        float(lib.get_from_metadata(info, "Pixelsize", raise_error=True))
        for info in infos
    ]
    if not np.allclose(pixelsizes, pixelsizes[0]):
        raise ValueError(
            "All channels exported to one PyME file need the same pixel "
            f"size; found {pixelsizes} nm."
        )
    pixelsize = pixelsizes[0]

    path = os.path.splitext(path)[0] + ".hdf"
    tables_ = [
        _pyme_channel_table(locs_, info, pixelsize, probe)
        for probe, (locs_, info) in enumerate(zip(locs, infos))
    ]
    # only the columns present in all channels
    records = pd.concat(tables_, join="inner", ignore_index=True)
    records = records.to_records(index=False)
    metadata = _pyme_export_metadata(infos, pixelsize, channel_names)

    filters = tables.Filters(complevel=5, complib="zlib", shuffle=True)
    with tables.open_file(path, "w") as h5file:
        h5file.create_table("/", "Localizations", obj=records, filters=filters)
        _pyme_write_metadata(h5file, metadata)


# MINFLUX localization files written by pyMINFLUX
# (https://github.com/bsse-scf/pyMINFLUX). Its ``.pmx`` file (HDF5) and
# its ``.csv`` export hold the same filtered table, one row per MINFLUX
# localization: trace ID ``tid``, time ``tim`` (s), ``x``, ``y``, ``z``
# (nm, z already corrected with pyMINFLUX's z scaling factor), ``efo``,
# ``cfr``, ``eco``, ``dcr``, ``dwell``, fluorophore ID ``fluo`` and,
# depending on the version, ``fbg`` and ``iid``. Other MINFLUX tables
# saved as ``.csv`` (e.g., converted from Imspector's .mat files) may
# hold only ``tid``, the time ``t`` (s), ``x``, ``y`` and ``z``.

#: Extension of pyMINFLUX's native file format (HDF5).
MINFLUX_EXTENSIONS = (".pmx",)

#: Versions of the ``.pmx`` format that ``import_minflux`` reads.
_MINFLUX_PMX_VERSIONS = ("1.0", "2.0", "3.0")

#: Columns of pyMINFLUX's localization table that identify its ``.csv``
#: export.
_MINFLUX_CSV_COLUMNS = ("tid", "tim", "x", "y", "efo", "cfr", "eco", "dcr")

#: Columns ``import_minflux`` requires (``tim`` may be named ``t`` in a
#: ``.csv`` file). In a ``.csv`` file, they identify a MINFLUX table
#: (and tell it apart from, e.g., a ThunderSTORM ``.csv``).
_MINFLUX_REQUIRED_COLUMNS = ("tid", "tim", "x", "y")

#: Other names of MINFLUX columns in ``.csv`` files, mapped to
#: pyMINFLUX's names.
_MINFLUX_CSV_ALIASES = {"t": "tim"}

#: Largest |z| (nm) of a 2D acquisition; pyMINFLUX takes data with
#: |z| > 1e-11 m as 3D (2D files can hold z of a few 1e-4 nm).
_MINFLUX_2D_Z_TOLERANCE = 0.01

#: Localization precision (nm) of traces with a single localization when
#: no trace of the file has more than one.
_MINFLUX_DEFAULT_PRECISION = 1.0

#: Nominal camera pixel size (nm) of MINFLUX data, which has no camera;
#: it only sets the extent of the field of view (``lib.field_of_view``).
_MINFLUX_PIXELSIZE = 10.0

#: Margin (nm) between the localizations and the edges of the field of
#: view when ``import_minflux`` moves the data to the origin.
_MINFLUX_MARGIN = 100.0

#: Values of ``origin`` of ``import_minflux``.
_MINFLUX_ORIGINS = ("data", "stage")


def _minflux_csv_header(path: str) -> list[str] | None:
    """Column names of a ``.csv`` file: its first line that is neither
    empty nor a ``#`` comment, split at commas. None if the file cannot
    be read or has no such line."""
    try:
        with open(path, encoding="utf-8", errors="replace") as file:
            for line in file:
                line = line.strip()
                if line and not line.startswith("#"):
                    return [
                        name.strip().strip('"') for name in line.split(",")
                    ]
    except OSError:
        return None
    return None


def is_minflux_file(path: str) -> bool:
    """Whether ``path`` names a MINFLUX localization file: pyMINFLUX's
    native ``.pmx`` file, or a ``.csv`` file with a MINFLUX localization
    table, e.g., exported by pyMINFLUX (recognized by its columns
    ``tid``, ``x``, ``y`` and the time, ``tim`` or ``t``).

    Parameters
    ----------
    path : str
        Path to a file.

    Returns
    -------
    bool
        True for ``.pmx`` files and MINFLUX ``.csv`` files.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in MINFLUX_EXTENSIONS:
        return True
    if ext != ".csv":
        return False
    header = _minflux_csv_header(path)
    if header is None:
        return False
    columns = {_MINFLUX_CSV_ALIASES.get(name, name) for name in header}
    return set(_MINFLUX_REQUIRED_COLUMNS) <= columns


def _minflux_pmx_parameters(parameters: h5py.Group) -> dict:
    """The datasets of the ``/parameters`` group of a pyMINFLUX ``.pmx``
    file that can be stored in the metadata, by name."""
    values = {}
    for key, item in parameters.items():
        if isinstance(item, h5py.Dataset):
            value = _pyme_metadata_value(item[()])
            if value is not None:
                values[key] = value
    return values


def _minflux_pmx_names(parameters: h5py.Group, path: str) -> dict[int, str]:
    """Fluorophore names by ID, stored as JSON in the
    ``fluorophore_names`` attribute of the ``/parameters`` group of a
    pyMINFLUX ``.pmx`` file at ``path``; empty if not stored or not
    readable."""
    names_json = _pyme_metadata_value(
        parameters.attrs.get("fluorophore_names")
    )
    if not isinstance(names_json, str):
        return {}
    try:
        return {
            int(key): str(value)
            for key, value in json.loads(names_json).items()
        }
    except (ValueError, AttributeError) as error:
        _log.debug("Fluorophore names of %s not read: %s", path, error)
        return {}


def _minflux_read_pmx(
    path: str,
) -> tuple[pd.DataFrame, dict, dict[int, str]]:
    """Read the localization table, the parameters and the fluorophore
    names of a pyMINFLUX ``.pmx`` file.

    Returns
    -------
    table : pd.DataFrame
        pyMINFLUX's filtered localization table (``/paraview/dataframe``)
        with its original column types.
    metadata : dict
        Format, file version and the datasets of ``/parameters``.
    names : dict
        Fluorophore names by fluorophore ID; empty if not stored.

    Raises
    ------
    FileFormatError
        If the file has an unknown ``file_version`` or no localization
        table.
    """
    with h5py.File(path, "r") as file:
        version = _pyme_metadata_value(file.attrs.get("file_version"))
        if version not in _MINFLUX_PMX_VERSIONS:
            raise FileFormatError(
                f"{path} is not a pyMINFLUX .pmx file of a known version "
                f"(file_version {version!r}, supported: "
                f"{', '.join(_MINFLUX_PMX_VERSIONS)})."
            )
        if "paraview/dataframe" not in file:
            raise FileFormatError(
                f"pyMINFLUX file {path} contains no localizations "
                "(/paraview/dataframe)."
            )
        dataset = file["paraview/dataframe"]
        columns = [
            _pyme_metadata_value(name)
            for name in dataset.attrs["column_names"]
        ]
        types = [
            _pyme_metadata_value(name)
            for name in dataset.attrs.get("column_types", [])
        ]
        values = np.asarray(dataset[()]).reshape(-1, len(columns))

        metadata = {"Format": "pyMINFLUX .pmx", "File version": version}
        reader_version = file.attrs.get("reader_version")
        if reader_version is not None:
            metadata["Reader version"] = _pyme_metadata_value(reader_version)
        names = {}
        parameters = file.get("parameters")
        if isinstance(parameters, h5py.Group):
            metadata.update(_minflux_pmx_parameters(parameters))
            names = _minflux_pmx_names(parameters, path)

    table = pd.DataFrame(values, columns=columns)
    for column, dtype in zip(columns, types):
        try:
            table[column] = table[column].astype(dtype)
        except (TypeError, ValueError):  # e.g., NaN in an integer column
            pass
    return table, metadata, names


def _minflux_read_csv(
    path: str,
) -> tuple[pd.DataFrame, dict, dict[int, str]]:
    """Read the localization table and the fluorophore names (header
    comments ``# fluo_<id>=<name>``) of a MINFLUX ``.csv`` file, e.g.,
    exported by pyMINFLUX; see ``_minflux_read_pmx`` for the returned
    values. Columns named as in ``_MINFLUX_CSV_ALIASES`` are renamed
    unless the file also has pyMINFLUX's name."""
    names = {}
    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            if not line.startswith("#"):
                break
            match = re.match(
                r"#\s*fluo_(\d+)\s*=\s*(.*)$", line.rstrip("\r\n")
            )
            if match:
                names[int(match.group(1))] = match.group(2).strip()
    table = pd.read_csv(path, comment="#")
    is_pyminflux = set(_MINFLUX_CSV_COLUMNS) <= set(table.columns)
    table = table.rename(
        columns={
            alias: name
            for alias, name in _MINFLUX_CSV_ALIASES.items()
            if alias in table.columns and name not in table.columns
        }
    )
    file_format = "pyMINFLUX .csv" if is_pyminflux else "MINFLUX .csv"
    return table, {"Format": file_format}, names


def _minflux_trace_precision(
    values: np.ndarray, codes: np.ndarray, per_trace: bool
) -> np.ndarray:
    """Localization precision from the spread of the localizations of
    each trace.

    Parameters
    ----------
    values : np.ndarray
        One coordinate (nm) of each localization.
    codes : np.ndarray
        Trace index (0, 1, ...) of each localization.
    per_trace : bool
        If True, return the standard error of each trace's mean (one
        value per trace), otherwise the standard deviation of the
        trace's localizations (one value per localization).

    Returns
    -------
    np.ndarray
        Precision (nm). Traces with a single localization get the median
        of the other traces' values (``_MINFLUX_DEFAULT_PRECISION`` if
        no trace has more than one localization).
    """
    grouped = pd.Series(values, dtype=np.float64).groupby(codes)
    precision = grouped.std().to_numpy()  # ddof=1, as pyMINFLUX
    if per_trace:
        precision = precision / np.sqrt(grouped.size().to_numpy())
    finite = np.isfinite(precision)
    fill = (
        float(np.median(precision[finite]))
        if finite.any()
        else _MINFLUX_DEFAULT_PRECISION
    )
    precision = np.where(finite, precision, fill)
    return precision if per_trace else precision[codes]


def _minflux_extra_columns(
    table: pd.DataFrame, skip: set[str]
) -> list[tuple[str, str]]:
    """Numeric columns of a MINFLUX table that are copied as they are,
    as ``(MINFLUX name, Picasso name)`` pairs."""
    return [
        (column, _sanitize_column_name(str(column)))
        for column in table.columns
        if column not in skip and table[column].dtype.kind in "biuf"
    ]


def _minflux_localizations(table: pd.DataFrame, is_3d: bool) -> dict:
    """Picasso columns of every MINFLUX localization, see
    ``import_minflux``; ``table`` is sorted by time."""
    codes = pd.factorize(table["tid"], sort=False)[0]
    n = len(table)
    data = {
        "frame": np.arange(n, dtype=np.uint32),
        "x": table["x"].to_numpy(dtype=np.float32),
        "y": table["y"].to_numpy(dtype=np.float32),
    }
    if is_3d:
        data["z"] = table["z"].to_numpy(dtype=np.float32)
    for axis in ("x", "y", "z") if is_3d else ("x", "y"):
        data[f"lp{axis}"] = _minflux_trace_precision(
            table[axis].to_numpy(), codes, per_trace=False
        ).astype(np.float32)
    if "eco" in table.columns:
        data["photons"] = table["eco"].to_numpy(dtype=np.float32)
    for column, name in _minflux_extra_columns(table, {"x", "y", "z", "eco"}):
        if name in data:
            continue
        values = table[column].to_numpy()
        if values.dtype.kind == "f":
            values = values.astype(np.float32)
        data[name] = values
    return data


def _minflux_trace_means(table: pd.DataFrame, is_3d: bool) -> dict:
    """Picasso columns of one localization per MINFLUX trace, the
    photon-weighted mean of the trace's localizations, see
    ``import_minflux``; ``table`` is sorted by time, so the traces come
    in the order of their first localization."""
    codes, tids = pd.factorize(table["tid"], sort=False)
    n_traces = len(tids)
    counts = np.bincount(codes, minlength=n_traces)

    # weights: eco, or equal weights in traces without photon counts
    if "eco" in table.columns:
        weights = np.nan_to_num(table["eco"].to_numpy(dtype=np.float64))
        weights = np.clip(weights, 0, None)
    else:
        weights = np.ones(len(table))
    totals = np.bincount(codes, weights, minlength=n_traces)
    no_counts = totals[codes] <= 0
    weights[no_counts] = 1.0
    totals = np.bincount(codes, weights, minlength=n_traces)

    def weighted_mean(column: str) -> np.ndarray:
        values = table[column].to_numpy(dtype=np.float64)
        return (
            np.bincount(codes, weights * values, minlength=n_traces) / totals
        )

    data = {
        "frame": np.arange(n_traces, dtype=np.uint32),
        "x": weighted_mean("x").astype(np.float32),
        "y": weighted_mean("y").astype(np.float32),
    }
    if is_3d:
        data["z"] = weighted_mean("z").astype(np.float32)
    for axis in ("x", "y", "z") if is_3d else ("x", "y"):
        data[f"lp{axis}"] = _minflux_trace_precision(
            table[axis].to_numpy(), codes, per_trace=True
        ).astype(np.float32)
    if "eco" in table.columns:
        data["photons"] = np.bincount(
            codes, table["eco"].to_numpy(dtype=np.float64), minlength=n_traces
        ).astype(np.float32)
    data["tid"] = np.asarray(tids)
    data["n"] = counts.astype(np.uint32)
    data["tim"] = (
        np.bincount(codes, table["tim"].to_numpy(dtype=np.float64)) / counts
    ).astype(np.float32)
    if "fluo" in table.columns:
        # the most frequent fluorophore of each trace (traces should
        # have one), as pyMINFLUX
        pairs = pd.DataFrame(
            {"trace": codes, "fluo": table["fluo"].to_numpy()}
        )
        mode = (
            pairs.value_counts()
            .reset_index()
            .sort_values(["trace", "count"], ascending=[True, False])
            .drop_duplicates("trace")
            .set_index("trace")["fluo"]
        )
        data["fluo"] = mode.reindex(range(n_traces)).to_numpy()

    skip = {"x", "y", "z", "eco", "tid", "tim", "fluo", "iid"}
    medians = _minflux_extra_columns(table, skip)
    if medians:
        grouped = table[[column for column, _ in medians]].groupby(codes)
        median = grouped.median()
        for column, name in medians:
            if name not in data:
                data[name] = median[column].to_numpy(dtype=np.float32)
    return data


def _minflux_read(path: str) -> tuple[pd.DataFrame, dict, dict[int, str]]:
    """Read a pyMINFLUX ``.pmx`` or a MINFLUX ``.csv`` file, see
    ``_minflux_read_pmx``.

    Raises
    ------
    FileFormatError
        If ``path`` is neither.
    """
    if os.path.splitext(path)[1].lower() in MINFLUX_EXTENSIONS:
        return _minflux_read_pmx(path)
    if is_minflux_file(path):
        return _minflux_read_csv(path)
    raise FileFormatError(
        f"{path} is not a MINFLUX localization file (pyMINFLUX .pmx, "
        "or .csv with the columns tid, tim (or t), x and y)."
    )


def _minflux_move_to_origin(
    table: pd.DataFrame, pixelsize: float
) -> dict[str, float]:
    """Move the MINFLUX localizations in ``table`` (in place) to start
    ``_MINFLUX_MARGIN`` from the origin, by whole nominal pixels so
    that the shift is exact in the metadata. Returns the shift (nm) of
    x and y, see ``import_minflux``."""
    offsets = {}
    for axis in ("x", "y"):
        values = table[axis].to_numpy(dtype=np.float64)
        offset = (
            np.floor((values.min() - _MINFLUX_MARGIN) / pixelsize) * pixelsize
        )
        table[axis] = values - offset
        offsets[axis] = float(offset)
    return offsets


def import_minflux(
    path: str,
    *,
    average_traces: bool = False,
    pixelsize: float = _MINFLUX_PIXELSIZE,
    origin: Literal["data", "stage"] = "data",
) -> tuple[pd.DataFrame, list[dict]]:
    """Import MINFLUX localizations processed with pyMINFLUX
    (https://github.com/bsse-scf/pyMINFLUX) or saved as a ``.csv`` table.

    Reads pyMINFLUX's native ``.pmx`` file (versions 1.0 to 3.0) and the
    ``.csv`` file it exports, which hold the same filtered table of
    localizations. Other ``.csv`` files with a MINFLUX table are read,
    too: they need the columns ``tid``, ``x``, ``y`` and the time
    (``tim``, or ``t``, which is renamed to ``tim``); ``z`` and the other
    columns are optional. MINFLUX localizes one emitter at a time, repeatedly:
    the localizations of one emitter in one on-event form a trace
    (``tid``). By default, every localization is imported; with
    ``average_traces``, one localization per trace.

    Every localization (default), sorted by time:

    - ``frame``: the index of the localization in time (0, 1, ...), as
      MINFLUX has no camera frames; ``tim`` keeps the time (s).
    - ``x``, ``y``, ``z``: ``x``, ``y``, ``z`` (nm in both pyMINFLUX and
      Picasso). ``z`` is omitted for 2D data (z within 0.01 nm of 0).
    - ``lpx``, ``lpy``, ``lpz``: standard deviation of ``x``, ``y``,
      ``z`` of the trace's localizations (as pyMINFLUX's ``sx``, ``sy``,
      ``sz``); traces with a single localization get the median of the
      other traces.
    - ``photons``: ``eco`` (photon counts of the localization).
    - All other numeric columns (``tid``, ``tim``, ``efo``, ``cfr``,
      ``dcr``, ``dwell``, ``fbg``, ``iid``, ``fluo``) are kept as they
      are.

    One localization per trace (``average_traces=True``), sorted by the
    start of the trace:

    - ``frame``: the index of the trace in time.
    - ``x``, ``y``, ``z``: mean of the trace's localizations weighted by
      their ``eco`` (as pyMINFLUX's weighted localizations).
    - ``lpx``, ``lpy``, ``lpz``: standard error of the mean, i.e., the
      standard deviation of the trace divided by the square root of its
      number of localizations.
    - ``photons``: sum of ``eco``; ``n``: number of localizations;
      ``tim``: mean time (s); ``tid``; ``fluo``: the trace's (most
      frequent) fluorophore; the other numeric columns (``efo``,
      ``cfr``, ``dcr``, ...) hold the median of the trace.

    MINFLUX coordinates are absolute (stage) coordinates, often many um
    away from 0. By default (``origin="data"``), the localizations are
    moved such that they start 100 nm (rounded to whole nominal pixels)
    from the origin of the field of view, which Picasso shows from 0 nm;
    the stage coordinates of Picasso's origin are stored in the metadata
    (``"MINFLUX origin x (nm)"`` and ``"MINFLUX origin y (nm)"``), i.e.,
    stage x = x + origin x. The fluorophores of one file stay registered,
    separate files usually not. With ``origin="stage"``, coordinates are
    kept as they are (negative ones extend the canvas, see
    ``lib.fit_canvas``), so separate files of the same sample stay
    registered. Several fluorophores in one file (``fluo``) can be split
    with ``split_minflux_channels``.

    Parameters
    ----------
    path : str
        The path to the pyMINFLUX ``.pmx`` or MINFLUX ``.csv`` file.
    average_traces : bool, optional
        If True, import one localization per trace instead of every
        localization. Default is False.
    pixelsize : float, optional
        Nominal camera pixel size in nm. MINFLUX has no camera, but
        Picasso metadata requires a pixel size; it only sets the extent
        of the field of view (``Width`` and ``Height``). Default is 10.
    origin : {"data", "stage"}, optional
        ``"data"`` moves the localizations next to the origin of the
        field of view, ``"stage"`` keeps the absolute coordinates, see
        above. Default is ``"data"``.

    Returns
    -------
    locs : pd.DataFrame
        The localization data imported from the file.
    info : list of dicts
        Minimal metadata information, including the pyMINFLUX parameters
        (``"MINFLUX metadata"``) and the fluorophore names
        (``"MINFLUX fluorophores"``, if stored).

    Raises
    ------
    FileFormatError
        If the file is not a MINFLUX file (or a pyMINFLUX ``.pmx`` of a
        known version), lacks the columns ``tid``, ``tim``, ``x`` or
        ``y``, or contains no localizations.
    ValueError
        If ``origin`` is neither ``"data"`` nor ``"stage"``.
    """
    if origin not in _MINFLUX_ORIGINS:
        raise ValueError(
            f"origin must be one of {', '.join(_MINFLUX_ORIGINS)}, "
            f"not {origin!r}."
        )
    _check_path_length(path)
    table, metadata, names = _minflux_read(path)
    missing = [c for c in _MINFLUX_REQUIRED_COLUMNS if c not in table.columns]
    if missing:
        raise FileFormatError(
            f"MINFLUX file {path} lacks the column(s) {', '.join(missing)}."
        )
    finite = np.isfinite(table["x"].to_numpy(dtype=np.float64)) & np.isfinite(
        table["y"].to_numpy(dtype=np.float64)
    )
    table = table[finite]
    if not len(table):
        raise FileFormatError(
            f"MINFLUX file {path} contains no localizations."
        )
    table = table.sort_values("tim", kind="stable").reset_index(drop=True)

    pixelsize = float(pixelsize)
    offsets = {}
    if origin == "data":
        offsets = _minflux_move_to_origin(table, pixelsize)

    is_3d = "z" in table.columns and bool(
        np.nanmax(np.abs(table["z"].to_numpy(dtype=np.float64)))
        > _MINFLUX_2D_Z_TOLERANCE
    )
    if average_traces:
        data = _minflux_trace_means(table, is_3d)
    else:
        data = _minflux_localizations(table, is_3d)
    locs = pd.DataFrame(data)

    # the same margin on the far side when the data is moved
    margin = _MINFLUX_MARGIN if origin == "data" else 0.0
    img_info = lib.step_info("minflux2hdf")
    img_info["File"] = path
    img_info["Frames"] = len(locs)
    img_info["Width"] = _canvas_pixels(data["x"] + margin, pixelsize)
    img_info["Height"] = _canvas_pixels(data["y"] + margin, pixelsize)
    img_info["Pixelsize"] = pixelsize
    img_info["Average traces"] = bool(average_traces)
    for axis, offset in offsets.items():
        img_info[f"MINFLUX origin {axis} (nm)"] = offset
    img_info["MINFLUX metadata"] = metadata
    if names:
        img_info["MINFLUX fluorophores"] = names
    info = [img_info]
    # localizations at negative (stage) coordinates are kept
    lib.fit_canvas([locs], [info])
    return locs, info


def split_minflux_channels(
    path: str, locs: pd.DataFrame, info: list[dict]
) -> list[tuple[str, pd.DataFrame, list[dict]]]:
    """Split localizations imported with ``import_minflux`` into one
    channel per fluorophore (pyMINFLUX's ``fluo`` column).

    Parameters
    ----------
    path : str
        The path to the pyMINFLUX file the localizations were imported
        from.
    locs : pd.DataFrame
        Localizations returned by ``import_minflux``.
    info : list of dicts
        Metadata returned by ``import_minflux``.

    Returns
    -------
    channels : list of tuples
        ``(path, locs, info)`` per channel, sorted by fluorophore ID.
        With a single fluorophore, the input is returned (without a
        constant ``fluo`` column). Otherwise, each channel's path is
        ``<base>_<name><ext>``, with the fluorophore's name stored by
        pyMINFLUX or ``fluo<ID>``; its localizations do not contain the
        ``fluo`` column and its metadata is a copy of ``info`` with the
        fluorophore added (``"MINFLUX fluorophore"``).
    """
    if "fluo" not in locs.columns:
        return [(path, locs, info)]
    parts = _split_by_column(locs, "fluo")
    if len(parts) == 1:
        return [(path, parts[0][1], info)]

    names = lib.get_from_metadata(info, "MINFLUX fluorophores") or {}
    base, ext = os.path.splitext(path)
    channels = []
    labels = set()
    for value, channel_locs in parts:
        name = names.get(value, names.get(str(value)))
        if name is None or str(name) == str(value):  # pyMINFLUX's default
            name = str(value)
            label = f"fluo{value}"
        else:
            name = str(name)
            label = _sanitize_column_name(name)
        if label in labels:
            label = f"{label}_fluo{value}"
        labels.add(label)
        channel_info = copy.deepcopy(info)
        channel_info[-1]["MINFLUX fluorophore"] = {"ID": value, "Name": name}
        channels.append((f"{base}_{label}{ext}", channel_locs, channel_info))
    return channels
