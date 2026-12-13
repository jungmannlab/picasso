"""
picasso.localize
~~~~~~~~~~~~~~~~

Identify and localize fluorescent single molecules in a frame
sequence.

Spot detection and the localization table live here; the fits themselves are
run by :mod:`picasso.fitting` (Gaussian and cubic-spline PSF models on the CPU
and on CUDA GPUs). This module owns the translation between them:
calibration dicts, initial parameters, the device choice, and the
Cramer-Rao lower bounds that become the reported localization precisions.

References
----------
Przybylski, A., Thiel, B., Keller-Findeisen, J., Stock, B. & Bates, M.
"Gpufit: An open-source toolkit for GPU-accelerated curve fitting."
Scientific Reports 7, 15722 (2017).
https://doi.org/10.1038/s41598-017-15313-9
License (MIT): ``LICENSES/Gpufit-LICENSE.txt``.

:authors: Joerg Schnitzbauer, Maximilian Thomas Strauss,
    Rafal Kowalewski
:copyright: Copyright (c) 2016-2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import functools
import logging
import math
import numbers
import os
import sqlite3
import threading
import time
import warnings
from collections import OrderedDict
from contextlib import closing
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, Future, as_completed
from concurrent.futures import wait as wait_futures
from itertools import chain
from typing import Literal, Callable, TypeAlias, Union
from datetime import datetime

import numba
import numpy as np
from numba import cuda
import dask.array as da
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit
from scipy.signal import fftconvolve
from scipy.spatial.distance import cdist
from scipy import stats

from .ext import bitplane

from . import (
    io,
    lib,
    avgroi,
    postprocess,
    vectorfit,
    zfit,
)

# aliased: `transforms` is used as a local name for lists of channel
# transforms all over this module
from . import transforms as tform

# aliased: `wavelet` is the keyword that passes the wavelet identification
# settings all over this module
from . import wavelet as wavelets
from .fitting import (
    gaussfit,
    gaussfit_cuda,
    phasor,
    precision,
    residualfit,
    seeds,
    splinefit,
    splinefit_cuda,
)

_log = logging.getLogger(__name__)

__all__ = [
    "FIT_METHODS",
    "FIT_METHOD_ALIASES",
    "resolve_fit_method",
    "IDENTIFY_METHODS",
    "IdentificationParameters",
    "NetGradient",
    "PSFFilter",
    "MultiEmitterParameters",
    # one channel
    "localize",
    "localize_frames",
    "localize_multi_emitter",
    "identify",
    "identify_in_frame",
    "identify_by_frame_number",
    "estimate_min_net_gradient",
    "clip_rois",
    "add_roi_id",
    "get_spots",
    "to_photons",
    "fit",
    "fit_spots_gauss",
    "gauss_schedule",
    "locs_from_fits_gauss",
    "fit_spots_spline",
    "fit_spots_splinefit",
    "locs_from_fits_spline",
    "reduced_chi_square",
    "picks_to_identifications",
    "locs_to_identifications",
    # several channels or regions
    "SummedChannelsMovie",
    "unregistered_sum_transforms",
    "identify_multichannel_sum",
    "fit_gauss_multichannel",
    "fit_spots_gauss_multichannel",
    "locs_from_fits_gauss_multichannel",
    "fit_gauss_split_fov",
    "fit_spline_multichannel",
    "fit_spline_multichannel_ratiometric",
    "channel_roi_geometry",
    "channel_roi_residuals",
    "fit_spline_split_fov",
    "fit_independent",
    "fit_split_fov_independent",
    "split_locs_by_region",
    "locs_to_region_coordinates",
    # lateral corrections
    "calibrate_lateral_transform",
    "fit_lateral_transform",
    "plot_lateral_calibration",
    "lateral_transform_from_matrix",
    # quality checks and the summary database (Picasso: Server)
    "check_nena",
    "check_kinetics",
    "check_drift",
    "get_file_summary",
    "db_filename",
    "add_file_to_db",
]

# Check for CUDA availability of the *fitting* backends. Otherwise, CPU is
# used. The CRLB kernels have their own probe in picasso.fitting.precision.
try:
    CUDA_AVAILABLE = bool(cuda.is_available())
except Exception:
    CUDA_AVAILABLE = False


plt.style.use("ggplot")


#: A movie Picasso can read frames from: one loaded by
#: ``picasso.io.load_movie`` (an ``io.AbstractPicassoMovie``, or the
#: ``np.memmap`` of a ``.raw`` file). Not a plain 3D array: the readers are
#: lazy, so a movie is only indexed frame by frame.
LoadedMovie: TypeAlias = Union["io.AbstractPicassoMovie", np.memmap]

#: Anything the identification reads frames from, i.e. a loaded movie or one
#: of the filter wrappers below, which deliberately do not implement
#: ``io.AbstractPicassoMovie`` so that they cannot reach the fit (see
#: ``TemporalMedianMovie``).
MovieLike: TypeAlias = Union[
    LoadedMovie,
    "TemporalMedianMovie",
    "GaussianFilteredMovie",
    "PSFFilteredMovie",
]


MAX_LOCS = int(1e6)

#: How multichannel (or split-FOV) data is fitted: all channels tied into one
#: global fit, or each channel on its own. Recorded in the metadata of every
#: independent fit and shown as the ``Fit`` setting in Picasso: Localize.
FIT_MODE_JOINT = "Jointly (registered channels)"
FIT_MODE_INDEPENDENT = "Each channel separately"

# Axial multi-start. A single in-focus seed leaves a spline fit z-degenerate
# at large |z|. Several seeds spanning the calibration stack are run per spot
# and the one that best explains the data is kept. One seed per ~20
# calibration planes, bounded; the rule the calibration diagnostic has
# always used.
_Z_STARTS_PER_PLANES = 20
_Z_STARTS_MIN = 5
_Z_STARTS_MAX = 15


def _default_n_z_starts(calibration: dict) -> int:
    """Number of axial seeds for a spline fit, from the calibration's z depth.

    1 (i.e. no multi-start) for a 2D model, which has no z to be degenerate in,
    and for a calibration whose ``n_data`` does not describe a z axis."""
    if calibration.get("model") == "spline-2d":
        return 1
    n_data = calibration.get("n_data")
    if n_data is None or len(n_data) < 3:
        return 1
    n_z = int(n_data[2])
    return int(
        np.clip(n_z // _Z_STARTS_PER_PLANES, _Z_STARTS_MIN, _Z_STARTS_MAX)
    )


# The columns under base are available for most fits (spherical Gaussians
# have no ellipticity, and spots identified by wavelet segmentation have no
# net gradient) and the keys such as "3D only" will be displayed in the save
# columns dialog in the GUI for clarity
LOCALIZATION_COLUMNS = {
    "Base": [
        "frame",
        "x",
        "y",
        "photons",
        "sx",
        "sy",
        "bg",
        "lpx",
        "lpy",
        "ellipticity",
        "net_gradient",
    ],
    "3D only": ["z", "d_zcalib", "lpz"],
    "Rotation only": ["angle", "angle_unc"],
    "Picked spots only": ["n_id"],
    "MLE only": ["log_likelihood", "iterations"],
    "Least squares only": ["chi_square"],
    "Goodness of fit": ["reduced_chi_square"],
    "Uncertainty": ["photons_unc", "bg_unc", "sx_unc", "sy_unc"],
    "Multi-emitter only": ["significance", "n_emitters"],
    "Phasor only": ["phasor_magnitude_x", "phasor_magnitude_y"],
    "Multichannel only": (
        [f"photons_ch{c}" for c in range(precision._LINK_XYZ_MAX_CHANNELS)]
        + [f"bg_ch{c}" for c in range(precision._LINK_XYZ_MAX_CHANNELS)]
        + [
            f"rel_photons_ch{c}"
            for c in range(precision._LINK_XYZ_MAX_CHANNELS)
        ]
        + ["color"]
    ),
}
# Column naming the ROI a localization was found in, see ``add_roi_id``.
# Only a fit restricted to ROIs has it, so it is not in
# LOCALIZATION_COLUMNS.
ROI_ID_COLUMN = "roi_id"
# ``ROI_ID_COLUMN`` for a localization inside none of the ROIs.
NO_ROI_ID = -1
# For database:
MEAN_COLS = LOCALIZATION_COLUMNS["Base"] + LOCALIZATION_COLUMNS["3D only"]
SET_COLS = [
    "Frames",
    "Height",
    "Width",
    "Box Size",
    "Min. Net Gradient",
    "Pixelsize",
]
# Memory budget for the cached temporal windows of TemporalMedianMovie.
TEMPORAL_MEDIAN_CACHE_BYTES = 512 * 1024**2
# Gaussian filter for spot identification
GAUSSIAN_FILTER_TRUNCATE = 4.0
GAUSSIAN_FILTER_MODE = "nearest"
#: Spot identification methods, recorded under ``"Identification Method"`` in
#: the identification metadata: local maxima thresholded by their net
#: gradient, or the wavelet segmentation of :mod:`picasso.wavelet`.
IDENTIFY_METHOD_NET_GRADIENT = "net gradient"
IDENTIFY_METHOD_WAVELET = "wavelet"
IDENTIFY_METHODS = (IDENTIFY_METHOD_NET_GRADIENT, IDENTIFY_METHOD_WAVELET)
# Default bead-detection / matching parameters for
# `calibrate_lateral_transform`.
_LATERAL_MATCH_MAX_DIST_PX = 40.0  # max distance between matched pair
_AFFINE_XCORR_HALF_WIDTH = 18  # half-width of bead crop for xcorr


@dataclass(frozen=True)
class NetGradient:
    """Settings of the net gradient spot identification: spots are the
    local maxima whose net gradient exceeds ``minimum``.

    The net gradient adds up the intensity gradients in the box around a
    local maximum that point towards it. It scales with the brightness of
    the spots and with the camera gain, so the threshold has to be tuned
    for every dye and camera - unlike the noise-relative threshold of
    :class:`picasso.wavelet.WaveletParameters`.

    Parameters
    ----------
    minimum : float
        Minimum net gradient for a local maximum to count as a spot.

    Raises
    ------
    ValueError
        If ``minimum`` is not a single finite number.

    Examples
    --------
    >>> from picasso import localize
    >>> localize.NetGradient(5000)
    NetGradient(minimum=5000)
    """

    minimum: float

    def __post_init__(self) -> None:
        value = self.minimum
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                "The minimum net gradient must be a single number, got "
                f"{value!r}. For one threshold per ROI, give one NetGradient "
                "per ROI."
            )
        if not np.isfinite(value):
            raise ValueError(
                f"The minimum net gradient must be finite, got {value}."
            )
        # frozen: normalize the type through object.__setattr__ (plain
        # Python numbers keep the metadata free of numpy scalars)
        value = int(value) if isinstance(value, (int, np.integer)) else value
        object.__setattr__(self, "minimum", value)


#: Metadata key of the PSF filter: the path of the spline calibration whose
#: PSF the frames were filtered with (see :class:`PSFFilter`).
PSF_FILTER_INFO_KEY = "PSF Filter Calibration"


@dataclass(frozen=True, eq=False)
class PSFFilter:
    """The PSF filter of the spot identification: every frame is filtered
    with the PSF of a spline calibration, averaged over z, before the spots
    are identified.

    This is a matched filter. A spot then shows as one maximum at the
    center of the calibration's PSF, whatever its shape: the lobes of a
    double helix merge into one maximum on its rotation axis, where the
    raw frame has none. The box of every identified spot is then centered
    where the spline fit expects the PSF, at every z. A Gaussian filter
    (``IdentificationParameters.gaussian_filter_sigma``) merges lobes only
    when it is about as wide as they are apart, and then not reliably.

    Build it from a calibration with :meth:`from_calibration` or
    :meth:`from_file`.

    Parameters
    ----------
    kernel : np.ndarray
        ``(height, width)`` kernel, both sides odd, rows are y; normalized
        to a sum of 1. See ``spline.psf_filter_kernel``.
    calibration_path : str, optional
        The spline calibration the kernel was made from, recorded in the
        identification metadata so the identification can be repeated (see
        :meth:`IdentificationParameters.from_info`). Default None.

    Raises
    ------
    ValueError
        If ``kernel`` is not a 2D array with odd sides, or is not finite,
        or has no positive sum.

    Examples
    --------
    >>> from picasso import localize
    >>> psf_filter = localize.PSFFilter.from_file("spline_calib.hdf5")
    >>> parameters = localize.IdentificationParameters(
    ...     method=localize.NetGradient(500), box=21, psf_filter=psf_filter
    ... )
    """

    kernel: np.ndarray
    calibration_path: str | None = None

    def __post_init__(self) -> None:
        kernel = np.array(self.kernel, dtype=np.float32)
        if (
            kernel.ndim != 2
            or kernel.shape[0] % 2 == 0
            or (kernel.shape[1] % 2 == 0)
        ):
            raise ValueError(
                "The PSF filter kernel must be a 2D array with odd sides, "
                f"got shape {kernel.shape}."
            )
        total = float(kernel.sum())
        if not np.isfinite(kernel).all() or total <= 0:
            raise ValueError(
                "The PSF filter kernel must be finite with a positive sum."
            )
        kernel /= total
        kernel.setflags(write=False)
        object.__setattr__(self, "kernel", kernel)
        if self.calibration_path is not None:
            object.__setattr__(
                self, "calibration_path", str(self.calibration_path)
            )

    @property
    def radius(self) -> int:
        """Half-width (pixels) of the kernel: how far from a pixel the
        filter reaches."""
        return int(max(self.kernel.shape) // 2)

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, PSFFilter)
            and self.calibration_path == other.calibration_path
            and np.array_equal(self.kernel, other.kernel)
        )

    def __hash__(self) -> int:
        return hash(
            (self.kernel.shape, self.kernel.tobytes(), self.calibration_path)
        )

    def __repr__(self) -> str:
        return (
            f"PSFFilter(kernel={self.kernel.shape[0]}x"
            f"{self.kernel.shape[1]}, "
            f"calibration_path={self.calibration_path!r})"
        )

    @classmethod
    def from_calibration(
        cls,
        calibration: dict,
        path: str | None = None,
        channel: int | None = None,
    ) -> PSFFilter:
        """The PSF filter of a spline calibration.

        Parameters
        ----------
        calibration : dict
            A spline calibration (see ``spline.psf_filter_kernel``).
        path : str, optional
            Its file, recorded in the metadata. None (the default) uses
            the calibration's own ``"Path"``.
        channel : int, optional
            For a multichannel calibration, the channel whose PSF is used;
            None (the default) adds all channels up.

        Returns
        -------
        PSFFilter
            The filter.
        """
        from . import spline

        if path is None:
            path = calibration.get("Path")
            if path in (None, "", "N/A"):
                path = None
        return cls(spline.psf_filter_kernel(calibration, channel), path)

    @classmethod
    def from_file(cls, path: str) -> PSFFilter:
        """The PSF filter of the spline calibration saved at ``path``.

        Parameters
        ----------
        path : str
            A spline calibration ``.hdf5`` file.

        Returns
        -------
        PSFFilter
            The filter.
        """
        stat = os.stat(path)
        kernel = _psf_filter_kernel_from_file(
            os.path.abspath(path), stat.st_mtime_ns, stat.st_size
        )
        return cls(kernel, str(path))


@functools.lru_cache(maxsize=8)
def _psf_filter_kernel_from_file(
    path: str, mtime_ns: int, size: int
) -> np.ndarray:
    """The PSF filter kernel of the spline calibration at ``path``, cached
    by its modification time and size: the identification parameters are
    rebuilt from the metadata on every preview, and a calibration file can
    be tens of MB."""
    from . import io, spline

    return spline.psf_filter_kernel(io.load_spline_calibration(path))


#: One spot identification method: :class:`NetGradient` or
#: :class:`picasso.wavelet.WaveletParameters`.
IdentificationMethod: TypeAlias = Union[
    NetGradient, "wavelets.WaveletParameters"
]


def _validate_method(
    method: IdentificationMethod | list | tuple,
) -> IdentificationMethod | tuple:
    """Check an identification method: one method, or a non-empty sequence
    of methods of one kind (one per ROI), which is returned as a tuple."""
    kinds = (NetGradient, wavelets.WaveletParameters)
    if isinstance(method, kinds):
        return method
    if isinstance(method, (list, tuple)):
        methods = tuple(method)
        if not methods:
            raise ValueError(
                "The identification method is an empty sequence; give one "
                "method, or one per ROI."
            )
        kind = next((k for k in kinds if isinstance(methods[0], k)), None)
        if kind is None or not all(isinstance(m, kind) for m in methods):
            raise TypeError(
                "The per-ROI identification methods must all be NetGradient "
                "or all wavelet.WaveletParameters, got "
                f"{[type(m).__name__ for m in methods]}."
            )
        return methods
    raise TypeError(
        "The identification method must be a NetGradient (e.g. "
        "NetGradient(5000)) or a wavelet.WaveletParameters, or a sequence of "
        f"them (one per ROI), got {method!r}."
    )


def _is_wavelet(method: IdentificationMethod | list | tuple) -> bool:
    """Whether ``method`` (one method or one per ROI) is the wavelet
    identification."""
    if isinstance(method, (list, tuple)):
        method = method[0]
    return isinstance(method, wavelets.WaveletParameters)


def _as_method_list(
    method: IdentificationMethod | list | tuple, n_rois: int
) -> list:
    """Normalize ``method`` into one identification method per ROI.

    One method applies to every ROI. A sequence gives each ROI its own
    settings, which is what split-FOV data needs: the regions are separate
    channels imaged through different optics, so neither their brightness
    nor their noise need be alike. A one-element sequence is treated as a
    single method.

    Raises
    ------
    TypeError, ValueError
        If ``method`` is not a valid method (see
        :class:`IdentificationParameters`).
    ValueError
        If a sequence is given whose length is neither 1 nor ``n_rois``.
    """
    method = _validate_method(method)
    methods = list(method) if isinstance(method, tuple) else [method]
    if len(methods) == 1:
        return methods * n_rois
    if len(methods) != n_rois:
        raise ValueError(
            f"Got {len(methods)} identification methods but there are "
            f"{n_rois} ROI(s); give one per ROI or a single shared one."
        )
    return methods


@dataclass(frozen=True, kw_only=True)
class IdentificationParameters:
    """How spots are identified: the method with its threshold, the box
    and the filters applied to the movie before identifying.

    Taken by :func:`identify`, :func:`localize` and the functions built on
    them. The ROI and the frame range, which say *where* to identify rather
    than *how*, are separate arguments of those functions. All arguments
    are keyword-only.

    Parameters
    ----------
    method : NetGradient, wavelet.WaveletParameters or sequence of them
        The identification method: local maxima above a minimum net
        gradient (:class:`NetGradient`), or the wavelet segmentation of
        Izeddin et al. (2012) (:class:`picasso.wavelet.WaveletParameters`).
        A sequence gives each ROI its own settings, one per ROI and all of
        the same method; split-FOV regions are separate channels and need
        not share a brightness scale or noise.
    box : int
        Side length (in camera pixels) of the box around each spot, used
        for the net gradient and to cut out the spots for the fit. Should
        be odd.
    temporal_median_window : int, optional
        If non-zero, a temporal median background over a window of this
        many frames is subtracted from every frame before identifying, see
        ``TemporalMedianMovie``. Default is 0 (no filtering).
    temporal_median_stride : int or None, optional
        Spacing between the frames at which the temporal median is
        evaluated, see ``TemporalMedianMovie``. None (the default) uses
        ``temporal_median_window``, which is the fastest setting.
    gaussian_filter_sigma : float, optional
        If non-zero, every frame is smoothed with a Gaussian of this
        standard deviation (in camera pixels) before identifying, see
        ``GaussianFilteredMovie``. This merges the several local maxima of
        a spot that is not Gaussian-shaped into one. Applied after the
        temporal median filter, if both are used. Default is 0 (no
        filtering).
    psf_filter : PSFFilter, optional
        If given, every frame is filtered with the PSF of a spline
        calibration before identifying (a matched filter, see
        :class:`PSFFilter` and ``PSFFilteredMovie``). The spots are then
        found at the center of the calibration's PSF, also when it has
        several lobes, e.g. a double helix. Applied after the other
        filters. Default is None (no filtering).
    edge_spots : bool, optional
        Also identify spots closer to the edge of the frame than half a
        box, whose box would reach past it. Their maximum and net gradient
        are taken over the part of the box inside the frame, and
        :func:`fit` shifts their box inward until it lies in the frame, so
        the spot is fitted off-center. Default is True. False restricts
        the identification to spots whose whole box lies inside the frame,
        as in Picasso 0.x. Ignored when identifying a sum of channels
        (:class:`SummedChannelsMovie`), whose joint fits need the box
        inside every channel.

    Raises
    ------
    TypeError
        If ``method`` is not one of the methods above, or a sequence that
        mixes them.
    ValueError
        If ``box`` is not a positive integer, ``temporal_median_window``
        is negative, ``temporal_median_stride`` is not positive or
        ``gaussian_filter_sigma`` is negative or not finite.
    TypeError
        If ``psf_filter`` is neither a :class:`PSFFilter` nor None.

    Notes
    -----
    The filters apply to the identification only: the spots are always cut
    out of and fitted on the raw movie. They change the scale of the net
    gradient, so the minimum net gradient has to be re-tuned when a filter
    is switched on or off. The wavelet threshold is in units of the noise
    and needs no re-tuning.

    References
    ----------
    Izeddin, I. et al. Wavelet analysis for single molecule localization
    microscopy. Opt Express 20, 2081-2095 (2012).
    https://doi.org/10.1364/OE.20.002081

    Examples
    --------
    Local maxima above a minimum net gradient of 5000, in 7x7 pixel boxes:

    >>> from picasso import localize, wavelet
    >>> parameters = localize.IdentificationParameters(
    ...     method=localize.NetGradient(5000), box=7
    ... )

    The wavelet identification, on a movie whose background is removed by
    a temporal median filter over 100 frames:

    >>> parameters = localize.IdentificationParameters(
    ...     method=wavelet.WaveletParameters(threshold=1.0),
    ...     box=7,
    ...     temporal_median_window=100,
    ... )

    One threshold per ROI, e.g., for the two regions of a split field of
    view:

    >>> parameters = localize.IdentificationParameters(
    ...     method=[localize.NetGradient(5000), localize.NetGradient(3000)],
    ...     box=7,
    ... )

    The parameters a file was identified with, read back from its
    metadata:

    >>> from picasso import io
    >>> locs, info = io.load_locs("movie_locs.hdf5")
    >>> identify_info = next(_ for _ in info if "Box Size" in _)
    >>> parameters = localize.IdentificationParameters.from_info(
    ...     identify_info
    ... )
    """

    method: IdentificationMethod | tuple
    box: int
    temporal_median_window: int = 0
    temporal_median_stride: int | None = None
    gaussian_filter_sigma: float = 0.0
    edge_spots: bool = True
    psf_filter: PSFFilter | None = None

    def __post_init__(self) -> None:
        # frozen: normalize the values through object.__setattr__
        object.__setattr__(self, "method", _validate_method(self.method))
        if int(self.box) != self.box or self.box < 1:
            raise ValueError(
                f"The box size must be a positive integer, got {self.box}."
            )
        object.__setattr__(self, "box", int(self.box))
        window = self.temporal_median_window
        if int(window) != window or window < 0:
            raise ValueError(
                "The temporal median window must be a non-negative integer, "
                f"got {window}."
            )
        object.__setattr__(self, "temporal_median_window", int(window))
        stride = self.temporal_median_stride
        if stride is not None:
            if int(stride) != stride or stride < 1:
                raise ValueError(
                    "The temporal median stride must be a positive integer "
                    f"or None, got {stride}."
                )
            object.__setattr__(self, "temporal_median_stride", int(stride))
        sigma = float(self.gaussian_filter_sigma)
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError(
                "The Gaussian filter sigma must be a non-negative number, "
                f"got {self.gaussian_filter_sigma}."
            )
        object.__setattr__(self, "gaussian_filter_sigma", sigma)
        object.__setattr__(self, "edge_spots", bool(self.edge_spots))
        if self.psf_filter is not None and not isinstance(
            self.psf_filter, PSFFilter
        ):
            raise TypeError(
                "The PSF filter must be a localize.PSFFilter (e.g. "
                "PSFFilter.from_file(path)) or None, got "
                f"{self.psf_filter!r}."
            )

    def to_info(self) -> dict:
        """The parameters under the keys of the identification metadata.

        The settings of per-ROI methods give one list per key, in ROI
        order. ``"Temporal Median Stride"`` is only recorded when set.

        Returns
        -------
        info : dict
            ``"Identification Method"`` (see ``IDENTIFY_METHODS``), the
            settings of the method (``"Min. Net Gradient"`` or those of
            ``wavelet.WaveletParameters.to_info``), ``"Box Size"``,
            ``"Temporal Median Window"``, ``"Gaussian Filter Sigma"`` and
            ``"Edge Spots"``, and with the PSF filter the path of its
            calibration under ``"PSF Filter Calibration"`` ("N/A" if the
            calibration was not saved).
        """
        if _is_wavelet(self.method):
            method_info = {
                "Identification Method": IDENTIFY_METHOD_WAVELET,
                **wavelet_info(self.method),
            }
        else:
            method_info = {
                "Identification Method": IDENTIFY_METHOD_NET_GRADIENT,
                "Min. Net Gradient": (
                    [_.minimum for _ in self.method]
                    if isinstance(self.method, tuple)
                    else self.method.minimum
                ),
            }
        info = {
            **method_info,
            "Box Size": self.box,
            "Temporal Median Window": self.temporal_median_window,
        }
        if self.temporal_median_stride is not None:
            info["Temporal Median Stride"] = self.temporal_median_stride
        info["Gaussian Filter Sigma"] = self.gaussian_filter_sigma
        if self.psf_filter is not None:
            info[PSF_FILTER_INFO_KEY] = (
                self.psf_filter.calibration_path or "N/A"
            )
        info["Edge Spots"] = self.edge_spots
        return info

    @classmethod
    def from_info(cls, info: dict) -> IdentificationParameters:
        """Read the parameters from a dictionary with the keys of
        :meth:`to_info`, e.g., the identification metadata of a file.

        A missing ``"Identification Method"`` means the net gradient, as in
        files written before the wavelet identification existed; missing
        filter settings mean no filtering and missing wavelet settings take
        the defaults of Izeddin et al. (2012). A missing ``"Edge Spots"``
        means False, as files written before it existed were identified
        away from the frame edge. A list under a setting holds one value
        per ROI. A ``"PSF Filter Calibration"`` is loaded from its file to
        rebuild the PSF filter.

        Parameters
        ----------
        info : dict
            Identification metadata or parameters, with at least
            ``"Box Size"`` and, for the net gradient identification,
            ``"Min. Net Gradient"``.

        Returns
        -------
        IdentificationParameters
            The parameters found in ``info``.

        Raises
        ------
        ValueError
            If a required key is missing or the identification method is
            unknown, or the calibration of the PSF filter cannot be found.

        References
        ----------
        Izeddin, I. et al. Wavelet analysis for single molecule
        localization microscopy. Opt Express 20, 2081-2095 (2012).
        https://doi.org/10.1364/OE.20.002081
        """
        settings = wavelet_from_parameters(info)
        if settings is not None:
            method = settings
        elif info.get("Min. Net Gradient") is None:
            raise ValueError(
                "The net gradient identification needs a 'Min. Net Gradient'."
            )
        else:
            minimum = info["Min. Net Gradient"]
            # a list holds one threshold per ROI
            method = (
                [NetGradient(_) for _ in np.asarray(minimum).tolist()]
                if isinstance(minimum, (list, tuple, np.ndarray))
                else NetGradient(minimum)
            )
        if info.get("Box Size") is None:
            raise ValueError(
                "The identification parameters need a 'Box Size'."
            )
        psf_filter = None
        psf_path = info.get(PSF_FILTER_INFO_KEY)
        if psf_path:
            if psf_path == "N/A" or not os.path.isfile(psf_path):
                raise ValueError(
                    "The spots were identified with the PSF filter of the "
                    f"spline calibration {psf_path!r}, which is not found. "
                    "Give the calibration again."
                )
            psf_filter = PSFFilter.from_file(psf_path)
        return cls(
            method=method,
            box=info["Box Size"],
            temporal_median_window=info.get("Temporal Median Window") or 0,
            temporal_median_stride=info.get("Temporal Median Stride"),
            gaussian_filter_sigma=info.get("Gaussian Filter Sigma") or 0.0,
            edge_spots=bool(info.get("Edge Spots", False)),
            psf_filter=psf_filter,
        )


@numba.jit(nopython=True, nogil=True, cache=False)
def _local_maxima(
    frame: lib.IntArray2D, box: int, edges: bool = False
) -> tuple[lib.IntArray1D, lib.IntArray1D]:
    """Find pixels with maximum value within a region of interest.

    Parameters
    ----------
    frame : lib.IntArray2D
        An image frame, 2D array of shape (Y, X).
    box : int
        Size of the box to search for local maxima. Should be an odd
        integer.
    edges : bool, optional
        Also search the pixels whose box reaches past the frame edge,
        comparing them with the part of their box inside the frame.
        Default is False, i.e., only pixels whose whole box lies inside
        the frame (and one pixel less on the bottom and right).

    Returns
    -------
    y : lib.IntArray1D
        y-coordinates of the local maxima.
    x : lib.IntArray1D
        x-coordinates of the local maxima.
    """
    Y, X = frame.shape
    maxima_map = np.zeros(frame.shape, np.uint8)
    box_half = int(box / 2)
    box_half_1 = box_half + 1
    if edges:
        for i in range(Y):
            i0 = max(i - box_half, 0)
            i1 = min(i + box_half + 1, Y)
            for j in range(X):
                j0 = max(j - box_half, 0)
                j1 = min(j + box_half + 1, X)
                local_frame = frame[i0:i1, j0:j1]
                flat_max = np.argmax(local_frame)
                width = j1 - j0
                if (i0 + flat_max // width == i) and (
                    j0 + flat_max % width == j
                ):
                    if i == i0 and j == j0:
                        # the top-left pixel of the frame comes first in its
                        # own window, so argmax picks it on a tie, too (a
                        # flat corner); it has to be the only maximum
                        n_max = 0
                        for value in local_frame.ravel():
                            if value >= local_frame[0, 0]:
                                n_max += 1
                        if n_max > 1:
                            continue
                    maxima_map[i, j] = 1
    else:
        for i in range(box_half, Y - box_half_1):
            for j in range(box_half, X - box_half_1):
                local_frame = frame[
                    i - box_half : i + box_half + 1,
                    j - box_half : j + box_half + 1,
                ]
                flat_max = np.argmax(local_frame)
                i_local_max = int(flat_max / box)
                j_local_max = int(flat_max % box)
                if (i_local_max == box_half) and (j_local_max == box_half):
                    maxima_map[i, j] = 1
    y, x = np.where(maxima_map)
    return y, x


@numba.jit(nopython=True, nogil=True, cache=False)
def _gradient_at(
    frame: lib.IntArray2D,
    y: int,
    x: int,
    i: int,
) -> tuple[float, float]:
    """Calculate the gradient at a specific pixel in the frame.

    Parameters
    ----------
    frame : lib.IntArray2D
        An image frame, 2D array of shape (Y, X).
    y, x : int
        Coordinates of the pixel where the gradient is calculated.
    i : int
        Index of the pixel in the list of maxima. Not used in this
        function.

    Returns
    -------
    gy : float
        Gradient in the y-direction at the pixel (y, x).
    gx : float
        Gradient in the x-direction at the pixel (y, x).
    """
    gy = frame[y + 1, x] - frame[y - 1, x]
    gx = frame[y, x + 1] - frame[y, x - 1]
    return gy, gx


@numba.jit(nopython=True, nogil=True, cache=False)
def _net_gradient(
    frame: lib.IntArray2D,
    y: lib.IntArray1D,
    x: lib.IntArray1D,
    box: int,
    uy: lib.FloatArray2D,
    ux: lib.FloatArray2D,
) -> lib.FloatArray1D:
    """Calculate the net gradient at the identified maxima in the
    frame.

    Parameters
    ----------
    frame : lib.IntArray2D
        An image frame, 2D array of shape (Y, X).
    y, x : lib.IntArray1D
        Coordinates of the identified maxima in the frame.
    box : int
        Size of the box used for calculating the gradient.
    uy, ux : lib.FloatArray2D
        Arrays of shape (box, box) containing the y and x components
        of the gradient, respectively.

    Returns
    -------
    ng : lib.FloatArray1D
        Net gradient values at the identified maxima. The shape is
        (len(y),).
    """
    box_half = int(box / 2)
    Y, X = frame.shape
    ng = np.zeros(len(x), dtype=np.float32)
    for i, (yi, xi) in enumerate(zip(y, x)):
        for k_index, k in enumerate(range(yi - box_half, yi + box_half + 1)):
            # near the frame edge (spots identified with ``edges``), only
            # the pixels whose central-difference gradient lies inside the
            # frame count; elsewhere every pixel of the box does
            if k < 1 or k > Y - 2:
                continue
            for l_index, m in enumerate(
                range(xi - box_half, xi + box_half + 1)
            ):
                if m < 1 or m > X - 2:
                    continue
                if not (k == yi and m == xi):
                    gy, gx = _gradient_at(frame, k, m, i)
                    ng[i] += (
                        gy * uy[k_index, l_index] + gx * ux[k_index, l_index]
                    )
    return ng


@numba.jit(nopython=True, nogil=True, cache=False)
def identify_in_image(
    image: lib.IntArray2D,
    minimum_ng: float,
    box: int,
    edges: bool = False,
) -> tuple[lib.IntArray1D, lib.IntArray1D, lib.FloatArray1D]:
    """Identify local maxima in the image and calculate the net gradient
    at those maxima.

    Parameters
    ----------
    image : lib.IntArray2D
        An image frame, 2D array of shape (Y, X).
    minimum_ng : float
        Minimum net gradient value to consider a maximum as valid.
    box : int
        Size of the box used for calculating the gradient. Should be
        an odd integer.
    edges : bool, optional
        Also identify spots whose box reaches past the image edge; their
        maximum and net gradient are taken over the part of the box
        inside the image. Default is False, i.e., only spots whose whole
        box lies inside the image.

    Returns
    -------
    y : lib.IntArray1D
        y-coordinates of the identified maxima.
    x : lib.IntArray1D
        x-coordinates of the identified maxima.
    ng : lib.FloatArray1D
        Net gradient values at the identified maxima. The shape is
        (len(y),).
    """
    y, x = _local_maxima(image, box, edges)
    box_half = int(box / 2)
    # Now comes basically a meshgrid
    ux = np.zeros((box, box), dtype=np.float32)
    uy = np.zeros((box, box), dtype=np.float32)
    for i in range(box):
        val = box_half - i
        ux[:, i] = uy[i, :] = val
    unorm = np.sqrt(ux**2 + uy**2)
    ux /= unorm
    uy /= unorm
    ng = _net_gradient(image, y, x, box, uy, ux)
    positives = ng > minimum_ng
    y = y[positives]
    x = x[positives]
    ng = ng[positives]
    return y, x, ng


def _normalize_rect(
    rect: tuple[tuple[int, int], tuple[int, int]],
) -> list[list[int]]:
    """Return a rectangle as ``[[y_min, x_min], [y_max, x_max]]`` with
    integer, correctly ordered corners (the input corners may be given
    in any order)."""
    (y0, x0), (y1, x1) = rect
    return [
        [int(min(y0, y1)), int(min(x0, x1))],
        [int(max(y0, y1)), int(max(x0, x1))],
    ]


def _subtract_rect(
    a: list[list[int]], b: list[list[int]]
) -> list[list[list[int]]]:
    """Subtract rectangle ``b`` from rectangle ``a``.

    Returns the parts of ``a`` not covered by ``b`` as a list of up to
    four disjoint axis-aligned rectangles (a guillotine split into top,
    bottom, left and right bands around the intersection). If the
    rectangles do not overlap, ``[a]`` is returned unchanged. Both
    rectangles must use the ``[[y_min, x_min], [y_max, x_max]]`` format.
    """
    (ay0, ax0), (ay1, ax1) = a
    (by0, bx0), (by1, bx1) = b
    # intersection
    iy0, iy1 = max(ay0, by0), min(ay1, by1)
    ix0, ix1 = max(ax0, bx0), min(ax1, bx1)
    if iy0 >= iy1 or ix0 >= ix1:
        return [a]  # no overlap
    pieces = []
    if ay0 < iy0:  # top band, full width of a
        pieces.append([[ay0, ax0], [iy0, ax1]])
    if iy1 < ay1:  # bottom band, full width of a
        pieces.append([[iy1, ax0], [ay1, ax1]])
    if ax0 < ix0:  # left band, between the horizontal cuts
        pieces.append([[iy0, ax0], [iy1, ix0]])
    if ix1 < ax1:  # right band, between the horizontal cuts
        pieces.append([[iy0, ix1], [iy1, ax1]])
    return pieces


def clip_rois(
    rois: list[tuple[tuple[int, int], tuple[int, int]]],
    min_size: int = 0,
) -> list[list[list[int]]]:
    """Clip a list of (possibly overlapping) ROIs into a list of
    disjoint rectangles.

    The ROIs are processed in order; each rectangle is trimmed against
    the union of the already-accepted rectangles (via ``_subtract_rect``)
    so that earlier ROIs take precedence and no pixel is covered twice.
    A single ROI may therefore split into several rectangles. Corners
    are normalized and pieces smaller than ``min_size`` in either
    dimension are dropped (pass ``box`` so slivers that cannot hold a
    spot are discarded).

    Parameters
    ----------
    rois : list of rectangles
        Each rectangle is ``((y_min, x_min), (y_max, x_max))`` (corners
        may be in any order).
    min_size : int, optional
        Minimum side length (in pixels) for a clipped piece to be kept.
        Default is 0 (keep any piece with positive area).

    Returns
    -------
    list of rectangles
        Disjoint rectangles in ``[[y_min, x_min], [y_max, x_max]]``
        format whose union equals the union of the inputs (minus dropped
        slivers).
    """
    accepted: list[list[list[int]]] = []
    for rect in rois:
        pieces = [_normalize_rect(rect)]
        for acc in accepted:
            new_pieces: list[list[list[int]]] = []
            for piece in pieces:
                new_pieces.extend(_subtract_rect(piece, acc))
            pieces = new_pieces
        for piece in pieces:
            height = piece[1][0] - piece[0][0]
            width = piece[1][1] - piece[0][1]
            if height > 0 and width > 0:
                if height >= min_size and width >= min_size:
                    accepted.append(piece)
    return accepted


def _as_roi_list(
    roi: tuple[tuple[int, int], tuple[int, int]] | list | None,
) -> list[list[list[int]]] | None:
    """Normalize the ``roi`` argument into a list of rectangles or None.

    Accepts a single rectangle ``((y0, x0), (y1, x1))`` (for backward
    compatibility) or a list of such rectangles. An empty list and
    ``None`` both map to ``None`` (whole frame).
    """
    if roi is None or len(roi) == 0:
        return None
    first = roi[0][0]
    if isinstance(first, (list, tuple, np.ndarray)):
        rois = [_normalize_rect(r) for r in roi]  # list of rectangles
    else:
        rois = [_normalize_rect(roi)]  # single rectangle
    return rois if len(rois) else None


def wavelet_info(
    wavelet: wavelets.WaveletParameters | list,
) -> dict:
    """The wavelet settings under the keys of the identification metadata;
    per-ROI settings give one list per key, in ROI order (see
    :func:`wavelet_from_parameters`, which reads them back).

    Parameters
    ----------
    wavelet : wavelet.WaveletParameters or sequence of them
        Wavelet settings, shared or one per ROI.

    Returns
    -------
    info : dict
        The settings, or lists of the per-ROI settings.
    """
    if isinstance(wavelet, wavelets.WaveletParameters):
        return wavelet.to_info()
    infos = [_.to_info() for _ in wavelet]
    return {key: [info[key] for info in infos] for key in infos[0]}


def add_roi_id(
    locs: pd.DataFrame,
    roi: tuple[tuple[int, int], tuple[int, int]] | list | None = None,
    *,
    pixelsize: float | None = None,
) -> pd.DataFrame:
    """Name the ROI each localization was found in.

    A fit restricted to several ROIs produces one table, so the ROI a
    localization came from is only recoverable from its coordinates. A
    ``roi_id`` column is appended holding the index of the rectangle the
    localization falls in - indexing ``roi`` as given, which is the order
    ``clip_rois`` returned it in and the order the ``ROI`` entry of a
    saved file's metadata lists. The rectangles being disjoint (see
    :func:`clip_rois`), the index is unambiguous; a localization inside
    none of them gets ``NO_ROI_ID`` (-1), which the sub-pixel result of a
    fit can be when the spot was detected right at an ROI's edge.

    Call this on the localizations as they come out of the fit: drift
    correction, lateral corrections and z fitting all move ``x`` and
    ``y``, which can push a localization near the seam between two ROIs
    into the neighboring rectangle.

    Parameters
    ----------
    locs : pd.DataFrame
        Localizations with ``x`` and ``y`` columns in nm, in the frame
        of the camera image the ROIs are given in.
    roi : tuple or list of tuples, optional
        Region(s) of interest the localizations were identified in
        (camera pixels), see :func:`identify_in_frame`. None or an empty
        list means the whole frame was used and no column is added.
        Default is None.
    pixelsize : float, optional
        Camera pixel size in nm, converting the localizations to the
        pixel grid of the ROIs. Required when ``roi`` is given.

    Returns
    -------
    locs : pd.DataFrame
        A copy with an ``int32`` ``roi_id`` column appended, or ``locs``
        itself when there is no ROI to name.

    Raises
    ------
    ValueError
        If ``roi`` is given without ``pixelsize``.
    """
    rois = _as_roi_list(roi)
    if rois is None:
        return locs
    if pixelsize is None:
        raise ValueError(
            "add_roi_id needs the camera pixel size (nm) to compare the "
            "localization coordinates (nm) with the ROIs (camera pixels)."
        )
    x = np.asarray(locs["x"], dtype=np.float64) / float(pixelsize)
    y = np.asarray(locs["y"], dtype=np.float64) / float(pixelsize)
    roi_id = np.full(len(locs), NO_ROI_ID, dtype=np.int32)
    for c, ((y0, x0), (y1, x1)) in enumerate(rois):
        inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        # first match wins, so overlapping rectangles (which clip_rois
        # does not produce) still give one index per localization
        roi_id[inside & (roi_id == NO_ROI_ID)] = c
    return locs.assign(**{ROI_ID_COLUMN: roi_id})


def _temporal_median(
    frames: np.ndarray, max_stripe_bytes: int = 64 * 1024**2
) -> lib.FloatArray2D:
    """Per-pixel median of a stack of frames, i.e. the median along
    axis 0.

    ``np.partition`` is used instead of ``np.median`` because only the
    middle order statistic is needed and because it keeps the data in its
    native (usually integer) dtype - ``np.median`` promotes to float64,
    which doubles the memory traffic. The stack is processed in stripes of
    rows so that the copy ``np.partition`` makes internally stays bounded
    regardless of the window length and the frame size.

    Parameters
    ----------
    frames : np.ndarray
        Stack of frames of shape (N, Y, X).
    max_stripe_bytes : int, optional
        Approximate memory budget for one stripe. Default is 64 MB.

    Returns
    -------
    lib.FloatArray2D
        Per-pixel median, 2D array of shape (Y, X) and dtype float32.
    """
    n_frames, height, width = frames.shape
    median = np.empty((height, width), dtype=np.float32)
    lower = (n_frames - 1) // 2
    upper = n_frames // 2  # == lower for an odd number of frames
    kth = lower if lower == upper else (lower, upper)
    stripe_rows = max(
        1, int(max_stripe_bytes // max(n_frames * width * frames.itemsize, 1))
    )
    for y0 in range(0, height, stripe_rows):
        y1 = min(y0 + stripe_rows, height)
        stripe = np.partition(frames[:, y0:y1], kth, axis=0)
        if lower == upper:
            median[y0:y1] = stripe[lower]
        else:  # cast before adding, the sum can overflow the input dtype
            median[y0:y1] = 0.5 * (
                stripe[lower].astype(np.float32)
                + stripe[upper].astype(np.float32)
            )
    return median


class _TemporalMedianBlock:
    """One cached temporal window of a ``TemporalMedianMovie``.

    ``ready`` is set once ``median`` (and possibly ``frames``) has been
    filled in, or once the attempt has failed and ``error`` holds the
    exception. Threads that did not win the race to compute the block wait
    on it.
    """

    __slots__ = ("start", "stop", "median", "frames", "ready", "error")

    def __init__(self, start: int, stop: int) -> None:
        self.start = start
        self.stop = stop
        self.median: lib.FloatArray2D | None = None
        self.frames: np.ndarray | None = None
        self.ready = threading.Event()
        self.error: BaseException | None = None

    @property
    def nbytes(self) -> int:
        """Memory held by this block."""
        total = 0 if self.median is None else self.median.nbytes
        if self.frames is not None:
            total += self.frames.nbytes
        return total


class TemporalMedianMovie:
    """Lazily evaluated, read-only temporal median filtered view of a
    movie.

    Frame ``t`` is ``max(movie[t] - median(movie[window(t)]), 0)`` as
    float32, where ``window(t)`` is a window of ``window`` frames centered
    on ``t``. At the edges of the movie the window is shifted inwards
    rather than truncated, so it always covers ``window`` frames.

    Computing that median for every single frame is far too slow for real
    movies, so the median is only evaluated at *anchor* frames spaced
    ``stride`` apart and shared by the frames in between. The default
    ``stride=window`` gives ``n_frames / window`` medians; ``stride=1``
    reproduces the exact per-frame filter.

    This class is meant for spot identification only - fitting, spot
    cutting and photon conversion must always use the raw movie, since
    the subtracted background would otherwise corrupt the photon counts.
    It deliberately does not implement the ``io.AbstractPicassoMovie``
    interface so that accidentally handing it to ``fit`` trips that
    function's input assertion instead of silently returning wrong
    photon numbers.

    Note that subtracting a per-pixel background changes the scale of the
    net gradient, so the minimum net gradient has to be re-tuned when the
    filter is switched on or off.

    References
    ----------
    Martens, K. J. A., Turkowyd, B. & Endesfelder, U.
    "Raw Data to Results: A Hands-On Introduction and Overview of
    Computational Analysis for Single-Molecule Localization Microscopy."
    Frontiers in Bioinformatics 1, 817254 (2022).
    https://doi.org/10.3389/fbinf.2021.817254

    Parameters
    ----------
    movie : MovieLike
        The raw movie, i.e. any object supporting ``len()`` and integer
        indexing that returns 2D frames.
    window : int, optional
        Number of frames in the temporal window used for the median.
        Clipped to the length of the movie. Default is 51.
    stride : int or None, optional
        Spacing (in frames) between the anchors at which the median is
        evaluated. Clipped to ``[1, window]``. None (the default) uses
        ``window``, which is the fastest setting; 1 evaluates the median
        for every frame.
    roi : tuple, list of tuples or None, optional
        Region(s) of interest that will be identified in, in the same
        format as ``identify``. When given, the median is only computed
        inside their (padded) bounding box and the returned frames are
        zero outside it. Default is None (whole frame).
    roi_pad : int, optional
        Number of pixels the ROI bounding box is grown by, so that the
        gradients of maxima sitting on the ROI border are still computed
        from filtered pixels. Pass ``int(box / 2) + 1``. Default is 0.
    cache_bytes : int, optional
        Memory budget for the cached temporal windows. Default is
        ``TEMPORAL_MEDIAN_CACHE_BYTES``.

    Attributes
    ----------
    raw : lib.IntArray3D
        The underlying unfiltered movie.
    window, stride, roi : as above
    """

    # The wrapper is internally thread safe (see _read_lock), so it tells
    # identify_by_frame_number not to serialize reads on the identification
    # lock - that lock is also what _identify_worker hands out frame
    # numbers with, so holding it across a median would stall every worker.
    supports_concurrent_reads = True

    def __init__(
        self,
        movie: MovieLike,
        window: int = 51,
        *,
        stride: int | None = None,
        roi: tuple[tuple[int, int], tuple[int, int]] | list | None = None,
        roi_pad: int = 0,
        cache_bytes: int = TEMPORAL_MEDIAN_CACHE_BYTES,
    ) -> None:
        self.raw = movie
        self.n_frames = len(movie)
        if self.n_frames == 0:
            raise ValueError("Cannot temporally filter an empty movie.")
        self.window = max(1, min(int(window), self.n_frames))
        stride = self.window if stride is None else int(stride)
        self.stride = max(1, min(stride, self.window))
        self.roi = roi
        self.roi_pad = int(roi_pad)
        self.cache_bytes = int(cache_bytes)
        # one read to learn the frame geometry; movies do not agree on
        # whether they expose .shape (TiffMap does not) or a usable .dtype
        probe = np.asarray(movie[0])
        self.frame_shape = probe.shape
        self._raw_dtype = probe.dtype
        self._bbox = self._roi_bbox(roi, self.roi_pad)
        self._cache: OrderedDict[int, _TemporalMedianBlock] = OrderedDict()
        self._lock = threading.Lock()  # guards _cache only, never held long
        concurrent = getattr(
            movie, "supports_concurrent_reads", False
        ) or isinstance(movie, np.memmap)
        self._read_lock = None if concurrent else threading.Lock()

    def _roi_bbox(
        self,
        roi: tuple[tuple[int, int], tuple[int, int]] | list | None,
        pad: int,
    ) -> tuple[slice, slice] | None:
        """Bounding box of the ROIs, grown by ``pad`` and clipped to the
        frame, or None to use the whole frame."""
        rois = _as_roi_list(roi)
        if rois is None:
            return None
        height, width = self.frame_shape
        y0 = max(0, min(int(r[0][0]) for r in rois) - pad)
        x0 = max(0, min(int(r[0][1]) for r in rois) - pad)
        y1 = min(height, max(int(r[1][0]) for r in rois) + pad)
        x1 = min(width, max(int(r[1][1]) for r in rois) + pad)
        if y1 <= y0 or x1 <= x0:
            return None
        # the median costs O(window * area), so restricting it only pays
        # off when the bounding box is substantially smaller than the frame
        if (y1 - y0) * (x1 - x0) > 0.5 * height * width:
            return None
        return slice(y0, y1), slice(x0, x1)

    def _block_index(self, frame_number: int) -> int:
        """Index of the temporal window used to filter ``frame_number``.
        Frames are tiled into groups of ``stride``, each sharing one
        median."""
        return frame_number // self.stride

    def _bounds(self, block_index: int) -> tuple[int, int]:
        """Start (inclusive) and stop (exclusive) frame of a block's
        temporal window.

        The window covers the block's own ``stride`` frames and is grown
        symmetrically around them up to ``window`` frames; at the edges of
        the movie it is shifted inwards rather than truncated, so it
        always spans ``window`` frames. Every frame of the block therefore
        lies inside its own window, which is what lets the block serve raw
        frames straight out of its cached window.

        The two extremes are exactly the ones we care about:
        ``stride == window`` tiles the movie into non-overlapping blocks,
        and ``stride == 1`` reduces to a window centered on the frame,
        i.e. the exact per-frame filter.
        """
        start = block_index * self.stride - (self.window - self.stride) // 2
        stop = start + self.window
        if start < 0:
            stop -= start
            start = 0
        if stop > self.n_frames:
            start -= stop - self.n_frames
            stop = self.n_frames
        return max(start, 0), min(stop, self.n_frames)

    def _read_frame(self, index: int) -> np.ndarray:
        if self._read_lock is None:
            return np.asarray(self.raw[index])
        with self._read_lock:
            return np.asarray(self.raw[index])

    def _read(self, start: int, stop: int) -> np.ndarray:
        """Read frames ``[start, stop)`` into one array. Frames are read
        one by one because not every movie class supports slice
        indexing."""
        frames = np.empty(
            (stop - start, *self.frame_shape), dtype=self._raw_dtype
        )
        if self._read_lock is None:
            for i in range(start, stop):
                frames[i - start] = self.raw[i]
        else:
            with self._read_lock:
                for i in range(start, stop):
                    frames[i - start] = self.raw[i]
        return frames

    def _fill(self, block: _TemporalMedianBlock) -> None:
        """Compute a block's median (and keep its frames if they fit in
        the cache budget)."""
        frames = self._read(block.start, block.stop)
        if self._bbox is None:
            block.median = _temporal_median(frames)
        else:
            sy, sx = self._bbox
            block.median = _temporal_median(frames[:, sy, sx])
        # every frame this block serves lies inside its own window (since
        # stride <= window), so keeping the frames means each frame of the
        # movie is read exactly once overall. Two blocks stay resident, so
        # only keep the frames if two windows still fit in the budget.
        if 2 * frames.nbytes <= self.cache_bytes:
            block.frames = frames

    def _evict(self) -> None:
        """Keep the cache within its memory budget. Must be called with
        ``_lock`` held.

        Raw frames are dropped before whole blocks: a block's median is
        tiny (one float32 image) and re-reading a frame is far cheaper
        than recomputing a median. The two most recent blocks are always
        kept intact, since the worker pool straddles at most two of them.
        """
        if len(self._cache) <= 2:
            return
        total = sum(block.nbytes for block in self._cache.values())
        if total <= self.cache_bytes:
            return
        for block in list(self._cache.values())[:-2]:  # oldest first
            if block.frames is not None:
                total -= block.frames.nbytes
                block.frames = None
                if total <= self.cache_bytes:
                    return
        while len(self._cache) > 2 and total > self.cache_bytes:
            total -= self._cache.popitem(last=False)[1].nbytes

    def _block(self, frame_number: int) -> _TemporalMedianBlock:
        """The cached block used to filter ``frame_number``, computing it
        if necessary. Exactly one thread computes a given block; the
        others wait for it without holding the cache lock."""
        index = self._block_index(frame_number)
        with self._lock:
            block = self._cache.get(index)
            owner = block is None
            if owner:
                block = _TemporalMedianBlock(*self._bounds(index))
                self._cache[index] = block
            else:
                self._cache.move_to_end(index)
        if not owner:
            block.ready.wait()
            if block.error is not None:
                raise block.error
            return block
        try:
            self._fill(block)
        except BaseException as error:
            block.error = error
            with self._lock:
                self._cache.pop(index, None)
            raise
        finally:
            block.ready.set()
        with self._lock:
            self._evict()
        return block

    def clear_cache(self) -> None:
        """Drop all cached temporal windows."""
        with self._lock:
            self._cache.clear()

    def __getitem__(self, it):
        if isinstance(it, tuple):
            if len(it) == 1:
                return self[it[0]]
            return self[it[0]][tuple(it[1:])]
        if isinstance(it, slice):
            return np.stack(
                [self[i] for i in range(*it.indices(self.n_frames))]
            )
        index = int(it)
        if index < 0:
            index += self.n_frames
        if not 0 <= index < self.n_frames:
            raise IndexError(
                f"Frame {it} is out of range for a movie with "
                f"{self.n_frames} frames."
            )
        block = self._block(index)
        # bind once: another thread's eviction may clear block.frames
        # between the check and the lookup
        frames = block.frames
        if frames is not None:
            raw = frames[index - block.start]
        else:
            raw = self._read_frame(index)
        if self._bbox is None:
            return np.maximum(raw.astype(np.float32) - block.median, 0)
        sy, sx = self._bbox
        filtered = np.zeros(self.frame_shape, dtype=np.float32)
        filtered[sy, sx] = np.maximum(
            raw[sy, sx].astype(np.float32) - block.median, 0
        )
        return filtered

    def __iter__(self):
        for i in range(self.n_frames):
            yield self[i]

    def __len__(self) -> int:
        return self.n_frames

    @property
    def shape(self) -> tuple[int, int, int]:
        """``(n_frames, height, width)``, as a raw movie's."""
        return (self.n_frames, *self.frame_shape)

    @property
    def dtype(self) -> np.dtype:
        """``float32``: the dtype every frame of this view is returned in."""
        return np.dtype(np.float32)

    def close(self) -> None:
        """Drop the cached medians and close the underlying raw movie."""
        self.clear_cache()
        close = getattr(self.raw, "close", None)
        if close is not None:
            close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def gaussian_filter_radius(
    sigma: float | None, truncate: float = GAUSSIAN_FILTER_TRUNCATE
) -> int:
    """Half-width (in pixels) of the kernel that
    ``scipy.ndimage.gaussian_filter`` actually uses for ``sigma``.

    This is the same ``int(truncate * sd + 0.5)`` expression as
    ``scipy.ndimage.gaussian_filter1d``, so a filtered pixel depends on
    exactly the pixels within this distance and no further.

    Parameters
    ----------
    sigma : float or None
        Standard deviation of the Gaussian kernel, in pixels. None or 0
        means no filtering.
    truncate : float, optional
        Kernel cut-off in units of sigma. Default is
        ``GAUSSIAN_FILTER_TRUNCATE``.

    Returns
    -------
    radius : int
        Kernel half-width in pixels, 0 if no filtering takes place.
    """
    if not sigma or sigma <= 0:
        return 0
    return int(float(truncate) * float(sigma) + 0.5)


def _identification_crop_pad(
    box: int, method: IdentificationMethod | tuple | None = None
) -> int:
    """Number of pixels ``identify_in_frame`` reads outside a ROI.

    The net gradient is computed up to ``int(box / 2) + 1`` pixels from
    the ROI. The wavelet identification crops that much and the reach of
    its wavelet planes on top, so that the planes, and with them the
    regions of the spots at the ROI border, are the same as in the whole
    frame.
    """
    pad = int(box / 2) + 1
    if method is not None and _is_wavelet(method):
        pad += wavelets.WAVELET_RADIUS
    return pad


def identification_roi_pad(
    box: int,
    gaussian_filter_sigma: float | None = None,
    method: IdentificationMethod | tuple | None = None,
    psf_filter: PSFFilter | None = None,
) -> int:
    """Number of pixels a ROI has to be grown by so that every pixel the
    identification actually reads is validly filtered.

    ``identify_in_frame`` reads pixels up to ``int(box / 2) + 1`` pixels
    outside a ROI, plus ``wavelet.WAVELET_RADIUS`` for the wavelet
    identification. A Gaussian filter mixes in everything within its
    kernel radius, so with the filter on the valid region has to extend
    that much further still - otherwise the zeros that a
    ``TemporalMedianMovie`` leaves outside its bounding box get smeared
    into the very pixels the identification reads.

    Parameters
    ----------
    box : int
        Box side length used for identification.
    gaussian_filter_sigma : float or None, optional
        Sigma of the spatial Gaussian filter, see
        ``GaussianFilteredMovie``. Default is None (no filtering).
    method : NetGradient, wavelet.WaveletParameters or None, optional
        The identification method (or one per ROI), see
        :class:`IdentificationParameters`. None stands for the net
        gradient. Default is None.
    psf_filter : PSFFilter or None, optional
        The PSF filter, which reaches as far as its kernel. Default is None
        (no filtering).

    Returns
    -------
    pad : int
        Padding in pixels.
    """
    return (
        _identification_crop_pad(box, method)
        + gaussian_filter_radius(gaussian_filter_sigma)
        + (psf_filter.radius if psf_filter is not None else 0)
    )


class GaussianFilteredMovie:
    """Lazily evaluated, read-only spatially Gaussian smoothed view of a
    movie.

    Frame ``t`` is ``gaussian_filter(movie[t], sigma)`` as float32.

    Spot identification looks for a single local maximum per spot. A PSF
    may break up into several local maxima, so one molecule can be
    difficult to find.

    This class is meant for spot identification only - fitting, spot
    cutting and photon conversion must always use the raw movie, since
    the smoothed intensities would otherwise corrupt the photon counts.
    It deliberately does not implement the ``io.AbstractPicassoMovie``
    interface so that accidentally handing it to ``fit`` trips that
    function's input assertion instead of silently returning wrong
    photon numbers.

    Note that smoothing lowers gradient magnitudes, so the minimum net
    gradient has to be re-tuned whenever sigma changes.

    Parameters
    ----------
    movie : MovieLike
        The raw movie, i.e. any object supporting ``len()`` and integer
        indexing that returns 2D frames. May itself be a
        ``TemporalMedianMovie``, in which case the median is subtracted
        before smoothing.
    sigma : float
        Standard deviation of the Gaussian kernel, in camera pixels.
        Must be positive; use the unwrapped movie to identify without
        smoothing.
    truncate : float, optional
        Kernel cut-off in units of sigma. Default is
        ``GAUSSIAN_FILTER_TRUNCATE``.
    mode : str, optional
        How the frame borders are extended, see
        ``scipy.ndimage.gaussian_filter``. Default is
        ``GAUSSIAN_FILTER_MODE``.

    Attributes
    ----------
    raw : lib.IntArray3D
        The underlying unsmoothed movie.
    radius : int
        Kernel half-width in pixels, see ``gaussian_filter_radius``.
    sigma, truncate, mode : as above
    """

    # Filtering a frame is stateless (there is no cache, and scipy.ndimage
    # is re-entrant), so reads never have to be serialized on the
    # identification lock.
    supports_concurrent_reads = True

    def __init__(
        self,
        movie: MovieLike,
        sigma: float,
        *,
        truncate: float = GAUSSIAN_FILTER_TRUNCATE,
        mode: str = GAUSSIAN_FILTER_MODE,
    ) -> None:
        self.raw = movie
        self.n_frames = len(movie)
        if self.n_frames == 0:
            raise ValueError("Cannot filter an empty movie.")
        self.sigma = float(sigma)
        if self.sigma <= 0:
            raise ValueError(
                "The Gaussian filter sigma must be positive; identify on "
                "the unwrapped movie to not filter at all."
            )
        self.truncate = float(truncate)
        self.mode = mode
        # one read to learn the frame geometry; movies do not agree on
        # whether they expose .shape (TiffMap does not)
        self.frame_shape = np.asarray(movie[0]).shape
        concurrent = getattr(
            movie, "supports_concurrent_reads", False
        ) or isinstance(movie, np.memmap)
        self._read_lock = None if concurrent else threading.Lock()

    @property
    def radius(self) -> int:
        """Half-width (in pixels) of the kernel used."""
        return gaussian_filter_radius(self.sigma, self.truncate)

    def _read_frame(self, index: int) -> np.ndarray:
        if self._read_lock is None:
            return np.asarray(self.raw[index])
        with self._read_lock:
            return np.asarray(self.raw[index])

    def clear_cache(self) -> None:
        """Do nothing; this view caches nothing. Kept so that callers can
        treat both identification filters alike."""

    def __getitem__(self, it):
        if isinstance(it, tuple):
            if len(it) == 1:
                return self[it[0]]
            return self[it[0]][tuple(it[1:])]
        if isinstance(it, slice):
            return np.stack(
                [self[i] for i in range(*it.indices(self.n_frames))]
            )
        index = int(it)
        if index < 0:
            index += self.n_frames
        if not 0 <= index < self.n_frames:
            raise IndexError(
                f"Frame {it} is out of range for a movie with "
                f"{self.n_frames} frames."
            )
        raw = self._read_frame(index)
        # gaussian_filter keeps the input dtype unless told otherwise, so
        # a uint16 movie would come back rounded to integers
        return gaussian_filter(
            raw.astype(np.float32, copy=False),
            self.sigma,
            output=np.float32,
            mode=self.mode,
            truncate=self.truncate,
        )

    def __iter__(self):
        for i in range(self.n_frames):
            yield self[i]

    def __len__(self) -> int:
        return self.n_frames

    @property
    def shape(self) -> tuple[int, int, int]:
        """``(n_frames, height, width)``, as a raw movie's."""
        return (self.n_frames, *self.frame_shape)

    @property
    def dtype(self) -> np.dtype:
        """``float32``: the dtype every frame of this view is returned in."""
        return np.dtype(np.float32)

    def close(self) -> None:
        """Close the underlying raw movie."""
        close = getattr(self.raw, "close", None)
        if close is not None:
            close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class PSFFilteredMovie(GaussianFilteredMovie):
    """Lazily evaluated, read-only view of a movie filtered with the PSF of
    a spline calibration (a matched filter, see :class:`PSFFilter`).

    Frame ``t`` is ``movie[t]`` correlated with the kernel, as float32, the
    borders extended by their nearest pixels. Like
    :class:`GaussianFilteredMovie`, which it extends, it is meant for spot
    identification only and does not implement the
    ``io.AbstractPicassoMovie`` interface.

    Parameters
    ----------
    movie : MovieLike
        The movie, raw or itself a filtered view.
    kernel : np.ndarray
        ``(height, width)`` kernel with odd sides, e.g.
        ``PSFFilter.kernel``.

    Attributes
    ----------
    raw : MovieLike
        The underlying unfiltered movie.
    kernel : np.ndarray
        The kernel, normalized to a sum of 1.
    radius : int
        Kernel half-width in pixels.
    """

    def __init__(self, movie: MovieLike, kernel: np.ndarray) -> None:
        self.kernel = PSFFilter(kernel).kernel
        self.raw = movie
        self.n_frames = len(movie)
        if self.n_frames == 0:
            raise ValueError("Cannot filter an empty movie.")
        self.sigma = None
        self.truncate = None
        self.mode = "nearest"
        self.frame_shape = np.asarray(movie[0]).shape
        concurrent = getattr(
            movie, "supports_concurrent_reads", False
        ) or isinstance(movie, np.memmap)
        self._read_lock = None if concurrent else threading.Lock()

    @property
    def radius(self) -> int:
        """Half-width (in pixels) of the kernel."""
        return int(max(self.kernel.shape) // 2)

    def __getitem__(self, it):
        if isinstance(it, tuple):
            if len(it) == 1:
                return self[it[0]]
            return self[it[0]][tuple(it[1:])]
        if isinstance(it, slice):
            return np.stack(
                [self[i] for i in range(*it.indices(self.n_frames))]
            )
        index = int(it)
        if index < 0:
            index += self.n_frames
        if not 0 <= index < self.n_frames:
            raise IndexError(
                f"Frame {it} is out of range for a movie with "
                f"{self.n_frames} frames."
            )
        return psf_filter_frame(self._read_frame(index), self.kernel)


def psf_filter_frame(frame: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """One frame correlated with a PSF filter kernel (see
    :class:`PSFFilteredMovie`), the borders extended by their nearest
    pixels; float32, the frame's shape."""
    ry, rx = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = np.pad(
        np.asarray(frame, dtype=np.float32), ((ry, ry), (rx, rx)), mode="edge"
    )
    # correlation = convolution with the flipped kernel
    out = fftconvolve(padded, kernel[::-1, ::-1], mode="valid")
    return out.astype(np.float32, copy=False)


class SummedChannelsMovie:
    """Lazily evaluated, read-only view of several registered channels added
    together in the reference channel's coordinates.

    Frame ``t`` is ``sum_c warp(photons(movies[c][t]), transforms[c])``: every
    channel is converted to photons, mapped into the reference channel through
    its affine and accumulated. A molecule that is too dim to be detected in
    any single channel can still stand out in that sum, which is the point -
    identifying on the sum finds the molecules a per-channel identification
    would lose, and the resulting detections are already the cross-channel
    consensus that a joint multichannel fit needs (no linking step).

    Photons, not raw counts, are summed: the channels' baselines would
    otherwise pile up as a pedestal and their gains would weight the channels
    against each other, so a dim channel would contribute by its camera's gain
    rather than by its signal.

    This class is meant for spot identification only - fitting, spot cutting
    and photon conversion must always use the raw movie of the channel in
    question. Like ``GaussianFilteredMovie`` it deliberately does not implement
    the ``io.AbstractPicassoMovie`` interface, so that accidentally handing it
    to ``fit`` trips that function's input assertion instead of silently
    returning wrong photon numbers.

    Note that the minimum net gradient has to be re-tuned for the sum: adding
    ``n`` channels scales the net gradient roughly by ``n``, and the counts to
    photons conversion rescales it again.

    Parameters
    ----------
    movies : list of MovieLike
        One movie per channel, reference first (or at ``reference``). For
        split-FOV data the single movie is repeated once per region, exactly
        as :func:`fit_spline_split_fov` does.
    transforms : list of lib.FloatArray2D
        One ``(2, 3)`` affine per channel, mapping reference-channel
        coordinates into that channel (the calibration's
        ``channel_transforms``; the reference's is the identity). None entries
        are rejected: a channel that could not be registered must not be summed
        in at the identity, since that would smear the sum. To add channels as
        they are, pass :func:`unregistered_sum_transforms` explicitly.
    camera_infos : list of dict, optional
        One camera info per channel, used to convert counts to photons. If
        None, the raw counts are summed instead (only sensible when the
        channels share a camera and a baseline).
    regions : list, optional
        Split-FOV: one ``[[y_min, x_min], [y_max, x_max]]`` rectangle per
        channel. Only the reference region of the canvas is filled (the rest
        stays zero), so the identified coordinates remain absolute frame
        coordinates and only the reference region is ever analyzed. If None,
        the channels are separate movies and the whole frame is filled.
    reference : int, optional
        Index of the reference channel in ``movies``/``transforms``/
        ``regions``. Default is 0.
    order : int, optional
        Spline order of the resampling, see ``scipy.ndimage.affine_transform``.
        Default is 1 (bilinear): higher orders overshoot on noisy
        single-molecule data, which shows up directly in the net gradient.
    camera_calibrations : list of dict, optional
        One sCMOS camera calibration per channel (``offset``, ``gain`` full
        frame maps). Applied before warping, since the maps live in each
        channel's own coordinates.

    Attributes
    ----------
    movies, transforms, camera_infos, regions, reference, order : as above
    frame_shape : tuple
        ``(Y, X)`` of the reference channel, i.e. of the summed frames.
    """

    # Summing a frame is stateless (there is no cache, and scipy.ndimage is
    # re-entrant), so reads never have to be serialized on the identification
    # lock. The wrapped movies serialize their own reads if they need to.
    supports_concurrent_reads = True

    def __init__(
        self,
        movies: list,
        transforms: list,
        *,
        camera_infos: list | None = None,
        regions: list | None = None,
        reference: int = 0,
        order: int = 1,
        camera_calibrations: list | None = None,
    ) -> None:
        self._validate_channels(movies, transforms, regions, reference)
        self.movies = list(movies)
        self.transforms = [tform.from_dict(t) for t in transforms]
        self.camera_infos = (
            None if camera_infos is None else list(camera_infos)
        )
        self.camera_calibrations = (
            None if camera_calibrations is None else list(camera_calibrations)
        )
        self.regions = (
            None if regions is None else [_normalize_rect(r) for r in regions]
        )
        self.reference = int(reference)
        self.order = int(order)
        lengths = [len(m) for m in self.movies]
        self.n_frames = int(min(lengths))
        if self.n_frames == 0:
            raise ValueError("Cannot sum an empty movie.")
        if len(set(lengths)) > 1:
            warnings.warn(
                f"The channels have different lengths ({lengths}); the sum "
                f"covers their common {self.n_frames} frames.",
                stacklevel=2,
            )
        # one read to learn the frame geometry; movies do not agree on
        # whether they expose .shape (TiffMap does not)
        self.frame_shape = np.asarray(self.movies[self.reference][0]).shape
        # the window of the canvas that is filled: the reference region for
        # split-FOV data, the whole frame for separate channel movies
        if self.regions is None:
            self._check_identity_shapes()
            self._window = [[0, 0], list(self.frame_shape)]
        else:
            self._window = self.regions[self.reference]

    @staticmethod
    def _validate_channels(
        movies: list,
        transforms: list,
        regions: list | None,
        reference: int,
    ) -> None:
        """Raise a ValueError if the channels cannot be summed, see
        ``__init__``."""
        n_channels = len(movies)
        if n_channels < 2:
            raise ValueError(
                "Summing channels needs at least two channels; identify on "
                "the movie itself to not sum at all."
            )
        if len(transforms) != n_channels:
            raise ValueError(
                f"Got {n_channels} channels but {len(transforms)} channel "
                "transforms."
            )
        unregistered = [c for c, t in enumerate(transforms) if t is None]
        if unregistered:
            raise ValueError(
                f"Channel(s) {unregistered} have no affine transform, so they "
                "cannot be mapped onto the reference channel. Register them "
                "(load a multichannel spline calibration or identify every "
                "channel so the transforms can be estimated) before summing."
            )
        if not 0 <= reference < n_channels:
            raise ValueError(
                f"The reference channel {reference} is not one of the "
                f"{n_channels} channels."
            )
        if regions is not None and len(regions) != n_channels:
            raise ValueError(
                f"Got {n_channels} channels but {len(regions)} regions."
            )

    def _check_identity_shapes(self) -> None:
        """Raise a ValueError if a channel at the identity transform has
        a frame size other than the reference's: it is added pixel for
        pixel, which needs the reference's frame size (a resampled one
        is not)."""
        for c, transform in enumerate(self.transforms):
            shape = np.asarray(self.movies[c][0]).shape
            if transform.is_identity() and shape != self.frame_shape:
                raise ValueError(
                    f"Channel {c}'s frames ({shape[0]} x {shape[1]}) "
                    "differ from the reference's "
                    f"({self.frame_shape[0]} x {self.frame_shape[1]}); "
                    "register the channels to sum them."
                )

    @property
    def filled_window(self) -> list | None:
        """The rectangle of the canvas that holds the sum, for split-FOV
        data (the reference region), or None when the sum fills the whole
        frame.

        The identification searches this rectangle alone (see
        :func:`identify`): the ROI crops are padded to find spots on their
        border, and on the full canvas that padding would reach into the
        empty rest, whose step at the region's edge reads as spots and whose
        zeros throw off the noise estimate of the wavelet identification.
        """
        return None if self.regions is None else self._window

    def clear_cache(self) -> None:
        """Do nothing; this view caches nothing. Kept so that callers can
        treat all identification views alike."""

    def matches_regions(self, regions: list | None) -> bool:
        """Whether this sum was built for these region rectangles.

        The sum is only valid for the layout it was built for, and the corners
        of a rectangle may be given in any order - so callers compare through
        this rather than against ``regions`` directly.

        Parameters
        ----------
        regions : list or None
            The region rectangles to compare against, in any corner order.

        Returns
        -------
        matches : bool
        """
        if self.regions is None or regions is None:
            return self.regions is None and regions is None
        if len(regions) != len(self.regions):
            return False
        return all(
            _normalize_rect(rect) == mine
            for rect, mine in zip(regions, self.regions)
        )

    def _channel_photons(self, channel: int, index: int) -> np.ndarray:
        """One channel's frame in photons, in that channel's own
        coordinates."""
        frame = np.asarray(self.movies[channel][index])
        if self.camera_infos is None:
            return frame.astype(np.float32, copy=False)
        calibration = (
            None
            if self.camera_calibrations is None
            else self.camera_calibrations[channel]
        )
        offset = gain = None
        if calibration is not None:
            offset = calibration.get("offset")
            gain = calibration.get("gain")
        return to_photons(
            frame, self.camera_infos[channel], offset=offset, gain_patch=gain
        )

    def __getitem__(self, it):
        if isinstance(it, tuple):
            if len(it) == 1:
                return self[it[0]]
            return self[it[0]][tuple(it[1:])]
        if isinstance(it, slice):
            return np.stack(
                [self[i] for i in range(*it.indices(self.n_frames))]
            )
        index = int(it)
        if index < 0:
            index += self.n_frames
        if not 0 <= index < self.n_frames:
            raise IndexError(
                f"Frame {it} is out of range for a movie with "
                f"{self.n_frames} frames."
            )
        canvas = np.zeros(self.frame_shape, dtype=np.float32)
        (y0, x0), (y1, x1) = self._window
        out_shape = (y1 - y0, x1 - x0)
        for c in range(len(self.movies)):
            image = self._channel_photons(c, index)
            if self.transforms[c].is_identity():
                # the channel already is in reference coordinates: take its
                # pixels as they are rather than resampling them
                canvas[y0:y1, x0:x1] += image[y0:y1, x0:x1]
                continue
            # The output grid *is* the reference frame, so the reference ->
            # channel transform is already the pull map that resampling needs
            # - no inversion. Sample only the window, i.e. shift the output
            # origin into it.
            canvas[y0:y1, x0:x1] += tform.warp_image(
                image,
                self.transforms[c],
                output_shape=out_shape,
                origin=(y0, x0),
                order=self.order,
                cval=0.0,
                dtype=np.float32,
            )
        return canvas

    def __iter__(self):
        for i in range(self.n_frames):
            yield self[i]

    def __len__(self) -> int:
        return self.n_frames

    @property
    def shape(self) -> tuple[int, int, int]:
        """``(n_frames, height, width)``, as a raw movie's."""
        return (self.n_frames, *self.frame_shape)

    @property
    def dtype(self) -> np.dtype:
        """``float32``: the dtype every frame of this view is returned in."""
        return np.dtype(np.float32)

    def close(self) -> None:
        """Close every underlying channel movie, each one only once."""
        closed = []
        for movie in self.movies:
            # split-FOV repeats one movie per channel; close it once
            if any(movie is other for other in closed):
                continue
            closed.append(movie)
            close = getattr(movie, "close", None)
            if close is not None:
                close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class CroppedMovie:
    """Read-only view of one rectangle of every frame of a movie.

    Frame ``t`` is ``movie[t][y0:y1, x0:x1]``, so coordinates in the view
    are offset by ``(y0, x0)`` from those in the movie. The identification
    uses it to search only the part of a canvas that holds data (see
    ``filled_window`` of :class:`SummedChannelsMovie`).

    Parameters
    ----------
    movie : MovieLike
        The movie to crop, read frame by frame.
    window : list
        The ``[[y0, x0], [y1, x1]]`` rectangle to keep.

    Attributes
    ----------
    raw : MovieLike
        The underlying uncropped movie.
    window : list
        The rectangle kept, as ``[[y_min, x_min], [y_max, x_max]]``.
    """

    def __init__(self, movie, window: list) -> None:
        self.raw = movie
        self.window = _normalize_rect(window)
        self.n_frames = len(movie)
        self.supports_concurrent_reads = getattr(
            movie, "supports_concurrent_reads", False
        ) or isinstance(movie, np.memmap)

    def __getitem__(self, index):
        (y0, x0), (y1, x1) = self.window
        return np.asarray(self.raw[int(index)])[y0:y1, x0:x1]

    def __len__(self) -> int:
        return self.n_frames


class EmbeddedMovie:
    """Read-only view that puts every frame of a movie into one rectangle
    of an otherwise empty (zero) canvas: the inverse of
    :class:`CroppedMovie`.

    Picasso: Localize filters the reference region of a split-FOV sum on
    its own and displays it in place on the canvas through this view. Its
    ``filled_window`` tells the identification to search that rectangle
    alone, as it does for the sum itself.

    Parameters
    ----------
    movie : MovieLike
        The movie whose frames fill the rectangle.
    window : list
        The ``[[y0, x0], [y1, x1]]`` rectangle the frames fill; its size
        must match theirs.
    frame_shape : tuple
        ``(Y, X)`` of the canvas.

    Attributes
    ----------
    raw : MovieLike
        The underlying movie.
    filled_window : list
        The rectangle the frames fill, as ``[[y_min, x_min], [y_max,
        x_max]]``.
    frame_shape : tuple
        ``(Y, X)`` of the canvas.
    """

    def __init__(self, movie, window: list, frame_shape: tuple) -> None:
        self.raw = movie
        self.filled_window = _normalize_rect(window)
        self.frame_shape = tuple(frame_shape)
        self.n_frames = len(movie)
        self.supports_concurrent_reads = getattr(
            movie, "supports_concurrent_reads", False
        ) or isinstance(movie, np.memmap)

    def __getitem__(self, index):
        frame = np.asarray(self.raw[int(index)])
        canvas = np.zeros(self.frame_shape, dtype=frame.dtype)
        (y0, x0), (y1, x1) = self.filled_window
        canvas[y0:y1, x0:x1] = frame
        return canvas

    def __len__(self) -> int:
        return self.n_frames


def _roi_in_window(
    roi: tuple[tuple[int, int], tuple[int, int]] | list | None,
    window: list,
) -> list | None:
    """``roi`` clipped to ``window`` and shifted into its coordinates, for
    identifying in a :class:`CroppedMovie`. None stays None (the whole
    window); a ROI outside the window becomes an empty one rather than
    being dropped, so that one identification method per ROI still lines
    up."""
    rois = _as_roi_list(roi)
    if rois is None:
        return None
    (y0, x0), (y1, x1) = window
    return [
        [
            [min(max(ry0, y0), y1) - y0, min(max(rx0, x0), x1) - x0],
            [min(max(ry1, y0), y1) - y0, min(max(rx1, x0), x1) - x0],
        ]
        for (ry0, rx0), (ry1, rx1) in rois
    ]


def _identify_in_crop(
    image: lib.FloatArray2D,
    box: int,
    method: IdentificationMethod,
    edges: bool = False,
) -> tuple[lib.IntArray1D, lib.IntArray1D, lib.FloatArray1D | None]:
    """Identify spots in a float32 image with one identification method;
    the net gradient is None for the wavelet identification. ``edges``
    also identifies spots whose box reaches past the image edge."""
    if isinstance(method, NetGradient):
        return identify_in_image(image, method.minimum, box, edges)
    y, x = wavelets.identify_in_image(image, box, method, edges=edges)
    return y, x, None


def unregistered_sum_transforms(
    n_channels: int,
    regions: list | None = None,
    reference: int = 0,
) -> list:
    """The transforms that add channels up as they are, without registering
    them against each other.

    For :class:`SummedChannelsMovie` and :func:`identify_multichannel_sum`,
    when the channels already overlay each other pixel for pixel (or when no
    registration is at hand): separate channel movies are summed at the
    identity, and split-FOV regions (all the same size) are overlaid, i.e.
    region ``c`` is shifted by its offset from the reference region. The
    shifts are whole pixels, so no pixel is interpolated either way.

    Parameters
    ----------
    n_channels : int
        Number of channels (or split-FOV regions).
    regions : list, optional
        Split-FOV: one ``[[y_min, x_min], [y_max, x_max]]`` rectangle per
        channel. If None, the channels are separate movies.
    reference : int, optional
        Index of the reference channel. Default is 0.

    Returns
    -------
    transforms : list of transforms.Transform
        One reference->channel transform per channel.
    """
    if regions is None:
        return [tform.identity() for _ in range(n_channels)]
    if len(regions) != n_channels:
        raise ValueError(
            f"Got {n_channels} channels but {len(regions)} regions."
        )
    rects = [_normalize_rect(r) for r in regions]
    (y_ref, x_ref), _ = rects[reference]
    return [
        tform.TranslationTransform.from_shift((x0 - x_ref, y0 - y_ref))
        for (y0, x0), _ in rects
    ]


def identify_in_frame(
    frame: lib.IntArray2D,
    method: IdentificationMethod | list | tuple,
    box: int,
    roi: tuple[tuple[int, int], tuple[int, int]] | list | None = None,
    *,
    edges: bool = False,
) -> tuple[lib.IntArray1D, lib.IntArray1D, lib.FloatArray1D | None]:
    """Identify spots in a single frame within optionally specified
    subregion(s) (ROI).

    Spots are local maxima whose net gradient exceeds a minimum
    (:class:`NetGradient`), or they are found by wavelet segmentation
    (:class:`picasso.wavelet.WaveletParameters`), in which case no net
    gradient is computed.

    Parameters
    ----------
    frame : lib.IntArray2D
        An image frame, 2D array of shape (Y, X).
    method : NetGradient, wavelet.WaveletParameters or sequence of them
        The identification method. A sequence gives each ROI in ``roi``
        its own settings (split-FOV regions are separate channels and need
        not share a brightness scale); it must have one method per ROI,
        all of the same kind. With the wavelet identification, each ROI,
        grown by ``int(box / 2) + 1 + wavelet.WAVELET_RADIUS`` pixels, is
        segmented on its own, with the noise estimated inside it.
    box : int
        Size of the box used for calculating the gradient. Should be
        an odd integer.
    roi : tuple or list of tuples, optional
        Region(s) of interest (ROI). A single ROI is a tuple of two
        tuples, where the first contains the start coordinates
        (y_start, x_start) and the second the end coordinates
        (y_end, x_end). A list of such tuples restricts identification to
        several (disjoint) regions. If None, the entire frame is used.
        Note that the origin of the image is in the top-left corner.
        Default is None.
    edges : bool, optional
        Also identify spots whose box reaches past the frame edge (see
        ``IdentificationParameters.edge_spots``). The edge of a ROI that
        lies inside the frame is not an edge: spots there are compared
        with the pixels around them, as without ``edges``. Default is
        False.

    Returns
    -------
    y : lib.IntArray1D
        y-coordinates of the identified spots.
    x : lib.IntArray1D
        x-coordinates of the identified spots.
    net_gradient : lib.FloatArray1D or None
        Net gradient values at the identified spots, shape (len(y),).
        None for the wavelet identification.
    """
    rois = _as_roi_list(roi)
    if rois is None:
        image = np.float32(frame)  # otherwise numba goes crazy
        return _identify_in_crop(
            image, box, _as_method_list(method, 1)[0], edges
        )
    methods = _as_method_list(method, len(rois))
    wavelet = _is_wavelet(methods[0])
    height, width = frame.shape
    # pad each ROI to identify at the border
    pad = _identification_crop_pad(box, methods[0])
    ys, xs, ngs = [], [], []
    for roi_index, ((y0, x0), (y1, x1)) in enumerate(rois):
        py0, px0 = max(y0 - pad, 0), max(x0 - pad, 0)
        py1, px1 = min(y1 + pad, height), min(x1 + pad, width)
        image = np.float32(frame[py0:py1, px0:px1])  # numba needs float32!
        # the crop is padded by more than half a box, so with ``edges`` a
        # spot inside the ROI reaches a crop border only where the frame
        # ends; maxima at the other crop borders lie outside the ROI and
        # are dropped below
        y, x, net_gradient = _identify_in_crop(
            image, box, methods[roi_index], edges
        )
        y += py0  # offset back to global frame coordinates
        x += px0
        # keep only spots centered inside the actual ROI
        inside = (y >= y0) & (y < y1) & (x >= x0) & (x < x1)
        ys.append(y[inside])
        xs.append(x[inside])
        if net_gradient is not None:
            ngs.append(net_gradient[inside])
    y, x = np.concatenate(ys), np.concatenate(xs)
    return y, x, (None if wavelet else np.concatenate(ngs))


def _identifications_frame(
    frame: lib.IntArray1D,
    x: lib.IntArray1D,
    y: lib.IntArray1D,
    net_gradient: lib.FloatArray1D | None,
) -> pd.DataFrame:
    """Identifications as a DataFrame; without a ``net_gradient`` column
    if ``net_gradient`` is None (wavelet identification).

    Every frame of one identification run has the same columns, so that
    concatenating them never fills a missing column with NaN (which
    ``lib.ensure_sanity`` would drop together with the whole row).
    """
    columns = {
        "frame": np.asarray(frame).astype(int),
        "x": np.asarray(x).astype(int),
        "y": np.asarray(y).astype(int),
    }
    if net_gradient is not None:
        columns["net_gradient"] = np.asarray(net_gradient).astype(np.float32)
    return pd.DataFrame(columns)


def identify_by_frame_number(
    movie: MovieLike,
    method: IdentificationMethod | list | tuple,
    box: int,
    frame_number: int,
    *,
    roi: tuple[tuple[int, int], tuple[int, int]] | list | None = None,
    frame_bounds: tuple[int, int] | list | None = None,
    lock: threading.Lock | None = None,
    edges: bool = False,
) -> pd.DataFrame:
    """Identify spots in a specific frame of a movie, see
    :func:`identify_in_frame`. Optionally, a lock can be used to ensure
    thread safety when accessing the movie data.

    Parameters
    ----------
    movie : MovieLike
        A 3D array representing the movie of shape (N, Y, X), where N is
        the number of frames, Y is the height, and X is the width.
    method : NetGradient, wavelet.WaveletParameters or sequence of them
        The identification method, shared or one per ROI (see
        :func:`identify_in_frame`).
    box : int
        Size of the box used for calculating the gradient. Should be
        an odd integer.
    frame_number : int
        The index of the frame in the movie sequence to be processed.
    roi : tuple or list of tuples, optional
        Region(s) of interest (ROI). A single ROI is a tuple of two
        tuples, where the first contains the start coordinates
        (y_start, x_start) and the second the end coordinates
        (y_end, x_end). A list of such tuples restricts identification to
        several (disjoint) regions. If None, the entire frame is used.
        Note that the origin of the image is in the top-left corner.
        Default is None.
    frame_bounds : tuple, list of tuples, optional
        Frame numbers to consider for the identification. A single
        ``(min, max)`` tuple restricts identification to one contiguous,
        inclusive range; a list of such tuples restricts it to several
        (disjoint) segments, where a frame is processed if it falls in any
        segment. If None, all frames are used. If only min or max is to be
        specified, the other is to be set to None, for example,
        ``(5, None)`` sets minimum frame to 5 without maximum frame.
        Default is None.
    lock : threading.Lock, optional
        If provided, this lock will be used to ensure thread safety when
        accessing the movie data. This is useful in a multithreaded
        environment. Default is None.
    edges : bool, optional
        Also identify spots whose box reaches past the frame edge, see
        :func:`identify_in_frame`. Ignored for a movie with a
        ``filled_window`` (a sum of channels), whose window border is not
        the edge of a camera frame. Default is False.

    Returns
    -------
    identifications : pd.DataFrame
        DataFrame containing the frame number, x and y coordinates of
        the identified spots, and their net gradient (not for the wavelet
        identification).
    """
    # check frame bounds before reading, so that frames that are skipped
    # anyway cost nothing (a TemporalMedianMovie would otherwise compute a
    # whole temporal window for them)
    if not lib.frame_in_bounds(frame_number, frame_bounds, len(movie)):
        empty = np.empty(0, dtype=int)
        return _identifications_frame(
            empty,
            empty,
            empty,
            None if _is_wavelet(method) else np.empty(0, dtype=np.float32),
        )
    # Movies that read each frame through their own per-thread file
    # handle (TiffMap, STKMovie and the multi-file maps) or a memory map
    # are safe to read concurrently, so they skip the shared lock. This
    # lets several frame reads be in flight at once, which hides per-frame
    # I/O latency on network storage. Formats whose readers are not
    # reentrant stay serialized behind the lock.
    concurrent = getattr(
        movie, "supports_concurrent_reads", False
    ) or isinstance(movie, np.memmap)
    if lock is not None and not concurrent:
        with lock:
            frame = movie[frame_number]
    else:
        frame = movie[frame_number]
    # search only the part of the canvas that holds data, see ``identify``
    window = getattr(movie, "filled_window", None)
    if window is not None:
        (y0, x0), (y1, x1) = window
        frame = np.asarray(frame)[y0:y1, x0:x1]
        roi = _roi_in_window(roi, window)
        # the summed channels are fitted channel by channel, where a box
        # must fit inside every channel; the window border is no frame edge
        edges = False
    # identify
    y, x, net_gradient = identify_in_frame(
        frame, method, box, roi, edges=edges
    )
    if window is not None:
        y = y + y0  # back to canvas coordinates
        x = x + x0
    frame = frame_number * np.ones(len(x))
    return _identifications_frame(frame, x, y, net_gradient)


def _identify_worker(
    movie: MovieLike,
    current: list[int],
    method: IdentificationMethod | tuple,
    box: int,
    roi: tuple[tuple[int, int], tuple[int, int]] | list | None,
    frame_bounds: tuple[int, int] | list | None,
    lock: threading.Lock | None,
    edges: bool = False,
) -> list[pd.DataFrame]:
    """Worker function for identifying spots in a movie. This function is
    designed to be run in a separate thread and processes each frame
    independently. ``current`` is ``[claimed, finished]``: the next frame to
    claim and the number of frames finished, both guarded by ``lock``;
    setting ``current[0]`` to the frame count stops every worker after its
    current frame."""
    n_frames = len(movie)
    identifications = []
    while True:
        with lock:
            index = current[0]
            if index >= n_frames:
                return identifications
            current[0] += 1
        identifications.append(
            identify_by_frame_number(
                movie,
                method,
                box,
                index,
                roi=roi,
                frame_bounds=frame_bounds,
                lock=lock,
                edges=edges,
            )
        )
        with lock:
            current[1] += 1


def identifications_from_futures(
    futures: list[Future],
) -> pd.DataFrame:
    """Collect the results from a list of futures and combines them
    into a single ``DataFrame``.

    Parameters
    ----------
    futures : list of concurrent.futures.Future
        The futures of the identification threads, see
        :func:`identify_async`.

    Returns
    -------
    ids : pd.DataFrame
        Data frame containing the combined results from
        all futures. Contains fields ``frame``, ``x``, ``y``, and
        ``net_gradient`` (not for the wavelet identification).
    """
    ids_list_of_lists = [_.result() for _ in futures]
    ids_list = list(chain(*ids_list_of_lists))
    ids = pd.concat(ids_list, ignore_index=True)
    # stable sort: frames are processed by racing threads, so rows can
    # arrive in a scheduling-dependent order; a non-stable sort would let
    # that non-determinism leak into the relative order of same-frame spots
    ids.sort_values(by="frame", kind="stable", inplace=True)
    return ids


def identify_async(
    movie: MovieLike,
    method: IdentificationMethod | list | tuple,
    box: int,
    *,
    roi: tuple[tuple[int, int], tuple[int, int]] | list | None = None,
    frame_bounds: tuple[int, int] | list | None = None,
    edges: bool = False,
) -> tuple[list[int], list[Future]]:
    """Start identifying spots in a movie on a pool of threads and return
    without waiting for them. The threads claim the frames one by one;
    their number is set by the ``cpu_utilization`` of the "Localize"
    section of the user settings.

    Parameters
    ----------
    movie : MovieLike
        The input movie, read frame by frame.
    method : NetGradient, wavelet.WaveletParameters or sequence of them
        The identification method, shared or one per ROI (see
        :func:`identify_in_frame`).
    box : int
        The size of the box to extract around each spot.
    roi : tuple or list of tuples, optional
        Region(s) of interest (ROI). A single ROI is a tuple of two
        tuples, where the first contains the start coordinates
        (y_start, x_start) and the second the end coordinates
        (y_end, x_end). A list of such tuples restricts identification to
        several (disjoint) regions. If None, the entire frame is used.
        Default is None.
    frame_bounds : tuple, list of tuples, optional
        Frame numbers to consider for the identification. A single
        ``(min, max)`` tuple restricts identification to one contiguous,
        inclusive range; a list of such tuples restricts it to several
        (disjoint) segments, where a frame is processed if it falls in any
        segment. If None, all frames are used. If only min or max is to be
        specified, the other is to be set to None, for example,
        ``(5, None)`` sets minimum frame to 5 without maximum frame.
        Default is None.
    edges : bool, optional
        Also identify spots whose box reaches past the frame edge, see
        :func:`identify_in_frame`. Default is False.

    Returns
    -------
    current : list[int]
        The processing state, ``[claimed, finished]``: the number of frames
        the threads have started on and the number they have finished.
        The identification is complete when ``current[1]`` reaches the
        number of frames (or all futures are done).
    f : list of concurrent.futures.Future
        One future per thread; pass them to
        :func:`identifications_from_futures` once all are done.
    """
    # fail here rather than in every worker thread
    method = _validate_method(method)
    # Use the user settings to define the number of workers that are being used
    settings = io.load_user_settings()

    # avoid the problem when cpu_utilization is not set
    try:
        cpu_utilization = settings["Localize"]["cpu_utilization"]
    except KeyError:
        cpu_utilization = 0.8

    if isinstance(cpu_utilization, float):
        if cpu_utilization >= 1:
            cpu_utilization = 0.8
    else:
        _log.info("CPU utilization was not set; it is set to 0.8.")
        cpu_utilization = 0.8
    settings["Localize"]["cpu_utilization"] = cpu_utilization
    io.save_user_settings(settings)

    n_workers = lib.n_workers(cpu_utilization)

    lock = threading.Lock()
    current = [0, 0]
    executor = ThreadPoolExecutor(n_workers)
    f = [
        executor.submit(
            _identify_worker,
            movie,
            current,
            method,
            box,
            roi,
            frame_bounds,
            lock,
            edges,
        )
        for _ in range(n_workers)
    ]
    executor.shutdown(wait=False)
    return current, f


def _identify_threaded(
    movie,
    method,
    box,
    roi,
    frame_bounds,
    progress: lib.Progress,
    abort_callback,
    edges: bool = False,
):
    """Run identify_async and report the finished frames to ``progress``
    (an already started phase) from the calling thread.

    Returns the identifications, or None if aborted.
    """
    N = len(movie)
    current, futures = identify_async(
        movie,
        method,
        box,
        roi=roi,
        frame_bounds=frame_bounds,
        edges=edges,
    )
    try:
        while True:
            # polled before the completion check, so that an abort is
            # honored even when the work finishes before the first poll
            if abort_callback is not None and abort_callback():
                return None
            _, pending = wait_futures(futures, timeout=0.2)
            if not pending:
                break
            progress.set_value(current[1])
        ids = identifications_from_futures(futures)
        progress.set_value(N)
        return ids
    finally:
        # stops the workers after their current frame (no-op once done),
        # e.g. on abort or when the tracker canceled the computation
        current[0] = N


def _identify_serial(
    movie,
    method,
    box,
    roi,
    frame_bounds,
    progress: lib.Progress,
    abort_callback=None,
    edges: bool = False,
):
    """Identify spots frame-by-frame in the current thread, reporting the
    finished frames to ``progress`` (an already started phase).

    Returns None if ``abort_callback``, polled between frames, asked to
    stop.
    """
    N = len(movie)
    identifications = []
    for i in range(N):
        if abort_callback is not None and abort_callback():
            return None
        identifications.append(
            identify_by_frame_number(
                movie,
                method,
                box,
                i,
                roi=roi,
                frame_bounds=frame_bounds,
                edges=edges,
            )
        )
        progress.set_value(i + 1)
    progress.set_value(N)
    ids = pd.concat(identifications, ignore_index=True)
    ids.sort_values(by="frame", kind="stable", inplace=True)
    return ids


def _identification_filtered_movie(
    movie: MovieLike,
    parameters: IdentificationParameters,
    roi: tuple[tuple[int, int], tuple[int, int]] | list | None,
) -> MovieLike:
    """``movie`` as :func:`identify` searches it: temporal median
    filtered, Gaussian smoothed and PSF filtered, as ``parameters`` set
    (lazy views; the movie itself without filters). The temporal median is
    computed only within ``roi`` (with a margin)."""
    if parameters.temporal_median_window:
        movie = TemporalMedianMovie(
            movie,
            parameters.temporal_median_window,
            stride=parameters.temporal_median_stride,
            roi=roi,
            roi_pad=identification_roi_pad(
                parameters.box,
                parameters.gaussian_filter_sigma,
                parameters.method,
                parameters.psf_filter,
            ),
        )
    # temporal median first, then smoothing: the Gaussian is meant to merge
    # the maxima of one spot, not those of the background it sits on
    if parameters.gaussian_filter_sigma:
        movie = GaussianFilteredMovie(movie, parameters.gaussian_filter_sigma)
    if parameters.psf_filter is not None:
        movie = PSFFilteredMovie(movie, parameters.psf_filter.kernel)
    return movie


def identify(
    movie: MovieLike,
    info: list[dict] | None = None,
    *,
    parameters: IdentificationParameters,
    roi: tuple[tuple[int, int], tuple[int, int]] | list | None = None,
    frame_bounds: tuple[int, int] | list | None = None,
    parallel: bool = True,
    progress: lib.Progress | Literal["console"] | None = None,
    abort_callback: Callable[[], bool] | None = None,
) -> tuple[pd.DataFrame, list[dict]] | None:
    """Identify spots in a movie, on a pool of threads or in the calling
    thread.

    How the spots are identified is set by ``parameters``: local maxima
    whose net gradient exceeds a minimum (:class:`NetGradient`), or the
    wavelet segmentation of Izeddin et al. (2012)
    (:class:`picasso.wavelet.WaveletParameters`), optionally on a movie
    filtered by a temporal median and/or a Gaussian filter.

    Since v1.0.0: only the movie and its metadata are accepted
    positionally, the identification settings are passed as one
    :class:`IdentificationParameters`, and the complete metadata of the
    identifications is returned.

    Parameters
    ----------
    movie : MovieLike
        The input movie, read frame by frame. A movie with a
        ``filled_window`` rectangle (the sum of split-FOV channels, see
        :class:`SummedChannelsMovie`) is filtered and searched in that
        rectangle only, and the ROIs are clipped to it.
    info : list of dicts or None, optional
        Metadata of the movie, e.g., from ``io.load_movie``. Default is None,
        i.e., no earlier metadata, so the returned metadata holds only the
        entry of this step.
    parameters : IdentificationParameters
        The identification method with its threshold(s), the box size and
        the filters applied before identifying. The filters apply to the
        identification only - the returned coordinates refer to the raw
        movie, which is what the spots must be fitted on.
    roi : tuple or list of tuples, optional
        Region(s) of interest (ROI). A single ROI is a tuple of two
        tuples, where the first contains the start coordinates
        (y_start, x_start) and the second the end coordinates
        (y_end, x_end). A list of such tuples restricts identification to
        several (disjoint) regions, each with its own identification
        method if ``parameters.method`` is a sequence. If None, the entire
        frame is used. Note that the origin of the image is in the
        top-left corner. Default is None.
    frame_bounds : tuple, list of tuples, optional
        Frame numbers to consider for the identification. A single
        ``(min, max)`` tuple restricts identification to one contiguous,
        inclusive range; a list of such tuples restricts it to several
        (disjoint) segments, where a frame is processed if it falls in any
        segment. If None, all frames are used. If only min or max is to be
        specified, the other is to be set to None, for example,
        ``(5, None)`` sets minimum frame to 5 without maximum frame.
        Default is None.
    parallel : bool, optional
        If True, the frames are identified on a pool of threads (the
        ``cpu_utilization`` of the "Localize" section of the user
        settings, 80% of the CPU cores by default); if False, one after
        another in the calling thread. Default is True.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports one phase, "Identifying spots",
        over the frames of the movie. Default is None.
    abort_callback : callable, optional
        A callable for aborting the identification, e.g., from the GUI.
        If a callable provided, it must accept no input and return a
        boolean indicating whether the identification should be aborted.
        Default is None.

    Returns
    -------
    ids : pd.DataFrame
        Data frame containing the identified spots. Contains fields
        `frame`, `x`, `y`, and `net_gradient` (not for the wavelet
        identification).
    info : list of dicts
        Metadata of the identifications: ``info`` with an entry appended
        (see ``lib.append_metadata``) recording the parameters (see
        :meth:`IdentificationParameters.to_info`), the ``"ROI"`` and the
        ``"Frame Bounds"``, and, for the sum of several channels (a
        :class:`SummedChannelsMovie`), how they were summed.

    None is returned instead if the identification was aborted via
    ``abort_callback``.

    References
    ----------
    Izeddin, I. et al. Wavelet analysis for single molecule localization
    microscopy. Opt Express 20, 2081-2095 (2012).
    https://doi.org/10.1364/OE.20.002081

    Examples
    --------
    Local maxima above a minimum net gradient of 5000, in 7x7 pixel boxes:

    >>> from picasso import io, localize, wavelet
    >>> movie, movie_info = io.load_movie("movie.ome.tif")
    >>> parameters = localize.IdentificationParameters(
    ...     method=localize.NetGradient(5000), box=7
    ... )
    >>> ids, ids_info = localize.identify(
    ...     movie, movie_info, parameters=parameters
    ... )

    The wavelet identification, after subtracting a temporal median
    background, in the first 1,000 frames only:

    >>> parameters = localize.IdentificationParameters(
    ...     method=wavelet.WaveletParameters(threshold=1.0),
    ...     box=7,
    ...     temporal_median_window=100,
    ... )
    >>> ids, ids_info = localize.identify(
    ...     movie, movie_info, parameters=parameters, frame_bounds=(0, 999)
    ... )

    Two regions of interest, each with its own minimum net gradient:

    >>> rois = [((0, 0), (256, 256)), ((0, 256), (256, 512))]
    >>> parameters = localize.IdentificationParameters(
    ...     method=[localize.NetGradient(5000), localize.NetGradient(3000)],
    ...     box=7,
    ... )
    >>> ids, ids_info = localize.identify(
    ...     movie, movie_info, parameters=parameters, roi=rois
    ... )
    """
    if not isinstance(parameters, IdentificationParameters):
        raise TypeError(
            "parameters must be an IdentificationParameters, got "
            f"{type(parameters).__name__}."
        )
    method = parameters.method
    box = parameters.box
    summed = movie if isinstance(movie, SummedChannelsMovie) else None
    # A movie that holds data in one part of its canvas only (a split-FOV
    # channel sum) is searched in that part alone, and the filters are
    # applied to it alone too, so that the empty rest never bleeds in.
    window = getattr(movie, "filled_window", None)
    search_roi = roi
    if window is not None:
        movie = CroppedMovie(movie, window)
        search_roi = _roi_in_window(roi, window)
    # A channel sum is fitted channel by channel (the joint fits), where a
    # box must lie inside every channel, so it is never searched at the edge.
    edges = parameters.edge_spots and summed is None
    # note that identify_async() is not wrapped: callers driving the
    # thread pool themselves build the filtered views explicitly
    movie = _identification_filtered_movie(movie, parameters, search_roi)
    with lib.tracked_progress(
        progress, "Identifying spots", unit="frame"
    ) as progress:
        lib.start_phase(
            progress, "Identifying spots", len(movie), unit="frame"
        )
        if parallel:
            ids = _identify_threaded(
                movie,
                method,
                box,
                search_roi,
                frame_bounds,
                progress,
                abort_callback,
                edges,
            )
            if ids is None:
                return
        else:
            ids = _identify_serial(
                movie,
                method,
                box,
                search_roi,
                frame_bounds,
                progress,
                abort_callback,
                edges,
            )
            if ids is None:
                return
    if window is not None:
        # back to canvas coordinates
        (y0, x0), _ = window
        ids["y"] += y0
        ids["x"] += x0
    entry = {
        **lib.step_info("Identify"),
        **parameters.to_info(),
        "ROI": roi,
        "Frame Bounds": frame_bounds,
    }
    if summed is not None:
        entry["Identification Mode"] = "sum"
        entry["Sum Channel Transforms"] = [
            t.to_dict() for t in summed.transforms
        ]
        entry["Sum Regions"] = summed.regions
        entry["Sum Reference Channel"] = summed.reference
        entry["Sum Interpolation Order"] = summed.order
        entry["Sum In Photons"] = summed.camera_infos is not None
    return ids, lib.append_metadata(info, entry)


def _sample_frame_numbers(n_frames: int, n_sample: int) -> lib.IntArray1D:
    """``n_sample`` frames evenly spaced from the first frame on (one
    more if the spacing does not divide the movie evenly), as
    picasso-workflow samples them; all frames of a shorter movie."""
    n_sample = min(n_sample, n_frames)
    if n_sample < 2:
        return np.arange(n_frames)
    step = int(n_frames / (n_sample - 1))
    return np.arange(0, n_frames, step)


def _background_peak_threshold(
    net_gradients: lib.FloatArray1D,
    start_net_gradient: float,
    zscore: float,
) -> dict:
    """The histogram analysis of :func:`estimate_min_net_gradient` on the
    net gradients of the local maxima."""
    high = np.quantile(net_gradients, 0.9995)
    bins = np.linspace(start_net_gradient, high, num=500)
    hist, edges = np.histogram(net_gradients, bins=bins, density=True)
    # the background peak is assumed to be the highest; its width is
    # taken from its lower half, which spots do not reach
    peak_height, peak = np.max(hist), int(np.argmax(hist))
    half_below = np.argsort(np.abs(hist[:peak] - peak_height / 2))
    if len(half_below) == 0:
        half_below = [peak - 1]
    fwhm = 2 * np.abs(peak - half_below[0])  # in bins
    width = fwhm / np.sqrt(4 * np.log(2))  # in bins
    threshold = min(int(zscore * width) + peak, len(edges) - 1)
    return {
        "min_net_gradient": float(edges[threshold]),
        "background": float(edges[peak]),
        "background_width": float(width * (edges[1] - edges[0])),
        "histogram": hist,
        "bin_edges": edges,
    }


def estimate_min_net_gradient(
    movie: MovieLike,
    *,
    box: int,
    frames: int | list[int] = 40,
    roi: tuple[tuple[int, int], tuple[int, int]] | list | None = None,
    frame_bounds: tuple[int, int] | list | None = None,
    zscore: float = 5.0,
    start_net_gradient: float = -3000.0,
    progress: lib.Progress | Literal["console"] | None = None,
) -> dict:
    """Estimate the minimum net gradient that separates spots from the
    background, from the net gradients of the local maxima of a sample
    of frames.

    The local maxima are identified with a minimum net gradient of
    ``start_net_gradient`` (see :class:`NetGradient`), low enough to
    include those of the background, i.e., without a spot. Their net
    gradients are histogrammed in 500 bins from ``start_net_gradient``
    to their 99.95% quantile. The highest bin is taken as the peak of
    the background, which is assumed to be Gaussian. Its width is found
    from the lower half of the peak, which spots do not reach: w = FWHM
    / sqrt(4 ln 2), where the full width at half maximum, FWHM, is twice
    the distance from the peak to the bin below it whose height is
    closest to half the peak's (w is sqrt(2) times the standard
    deviation of a Gaussian). The estimate is ``zscore`` widths above
    the background peak, at a bin edge.

    The method was written by Heinrich Grabmayr for picasso-workflow
    (https://github.com/jungmannlab/picasso-workflow).

    Parameters
    ----------
    movie : MovieLike
        The movie, (N, Y, X), in camera counts as it is identified.
    box : int
        Size of the box used for calculating the net gradient (odd), as
        in the identification.
    frames : int or list of int, optional
        The number of frames to sample, evenly spaced from the first
        frame on (one more if the spacing does not divide the movie
        evenly; all frames of a shorter movie), or the frame numbers.
        Default is 40.
    roi : tuple or list of tuples, optional
        Region(s) of interest to search, as in :func:`identify`. If
        None, the entire frame is searched. Default is None.
    frame_bounds : tuple or list of tuples, optional
        Frame range(s) to sample the frames from, as in
        :func:`identify`; only used when ``frames`` is a number. If
        None, all frames are sampled from. Default is None.
    zscore : float, optional
        Number of background widths above the background peak at which
        the minimum net gradient is set. Default is 5.0.
    start_net_gradient : float, optional
        Lowest net gradient of the local maxima that are included,
        below the background. Default is -3000.0.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports one phase over the frames.
        Default is None.

    Returns
    -------
    result : dict
        "min_net_gradient" (the estimate), "background" (net gradient of
        the background peak), "background_width" (w, see above),
        "frames" (the frame numbers used), "histogram" (density of the
        net gradients in each bin) and "bin_edges".

    Raises
    ------
    ValueError
        If no local maxima are found in the frames.
    """
    if isinstance(frames, (int, np.integer)):
        n_frames = len(movie)
        segments = lib.normalize_frame_bounds(frame_bounds, n_frames)
        if segments is None:
            candidates = np.arange(n_frames)
        else:
            candidates = np.unique(
                np.concatenate(
                    [
                        np.arange(max(lo, 0), min(hi, n_frames - 1) + 1)
                        for lo, hi in segments
                    ]
                )
            )
        frame_numbers = candidates[
            _sample_frame_numbers(len(candidates), int(frames))
        ]
    else:
        frame_numbers = np.asarray(frames, dtype=int)
    method = NetGradient(start_net_gradient)
    net_gradients = []
    with lib.tracked_progress(
        progress, "Estimating the min. net gradient", unit="frame"
    ) as progress:
        lib.start_phase(
            progress,
            "Estimating the min. net gradient",
            len(frame_numbers),
            unit="frame",
        )
        for i, frame_number in enumerate(frame_numbers):
            ids = identify_by_frame_number(
                movie, method, box, int(frame_number), roi=roi
            )
            net_gradients.append(ids["net_gradient"].to_numpy(np.float64))
            progress.set_value(i + 1)
    net_gradients = (
        np.concatenate(net_gradients) if net_gradients else np.empty(0)
    )
    if net_gradients.size == 0:
        raise ValueError(
            "No local maxima were found in the frames, so the minimum net "
            "gradient cannot be estimated."
        )
    result = _background_peak_threshold(
        net_gradients, start_net_gradient, zscore
    )
    result["frames"] = frame_numbers
    return result


def wavelet_from_parameters(
    parameters: dict,
) -> wavelets.WaveletParameters | None:
    """The wavelet identification settings in a dictionary of
    identification parameters (or metadata).

    Parameters
    ----------
    parameters : dict
        Identification parameters under the keys of
        :meth:`IdentificationParameters.to_info`, e.g., the identification
        metadata. ``"Identification Method"`` selects the method (the net
        gradient if missing, as in files written before the wavelet
        identification existed) and the keys of
        ``wavelet.WaveletParameters.to_info`` its settings.

    Returns
    -------
    wavelet.WaveletParameters, list of them or None
        The wavelet settings, or None for the net gradient
        identification. Split-FOV parameters store a list per setting,
        one value per region, and give one ``WaveletParameters`` per
        region (see :func:`wavelet_info`).

    Raises
    ------
    ValueError
        If the identification method is unknown, or the per-region
        settings differ in length.
    """
    method = parameters.get(
        "Identification Method", IDENTIFY_METHOD_NET_GRADIENT
    )
    if method == IDENTIFY_METHOD_NET_GRADIENT:
        return None
    if method == IDENTIFY_METHOD_WAVELET:
        keys = list(wavelets.WaveletParameters().to_info())
        stored = {key: parameters[key] for key in keys if key in parameters}
        lengths = {
            len(value)
            for value in stored.values()
            if isinstance(value, (list, tuple))
        }
        if not lengths:
            return wavelets.WaveletParameters.from_info(stored)
        # split-FOV: one setting per region (a scalar applies to all)
        if len(lengths) > 1:
            raise ValueError(
                f"The per-region wavelet settings differ in length: {stored}."
            )
        n_regions = lengths.pop()
        return [
            wavelets.WaveletParameters.from_info(
                {
                    key: (
                        value[i] if isinstance(value, (list, tuple)) else value
                    )
                    for key, value in stored.items()
                }
            )
            for i in range(n_regions)
        ]
    raise ValueError(
        f"Unknown identification method {method!r}; use one of "
        f"{', '.join(IDENTIFY_METHODS)}."
    )


def identification_info(parameters: dict) -> dict:
    """Identification parameters without the settings of the method that
    was not used, for the metadata: the minimum net gradient of a
    wavelet identification or the wavelet settings of a net gradient one.

    Parameters
    ----------
    parameters : dict
        Identification parameters holding the settings of both methods,
        like those of Picasso: Localize.

    Returns
    -------
    info : dict
        A copy of ``parameters`` with only the settings of the method
        named under ``"Identification Method"``.
    """
    info = dict(parameters)
    if wavelet_from_parameters(parameters) is None:
        for key in wavelets.WaveletParameters().to_info():
            info.pop(key, None)
    else:
        info.pop("Min. Net Gradient", None)
    return info


def _calibration_identification_info(
    method: IdentificationMethod | list, box: int
) -> dict:
    """How the spots of a calibration (beads, or single molecules for a
    registration from the signal) were identified, for its
    ``"Identification"`` entry.

    The keys are those of :meth:`IdentificationParameters.to_info`, so
    ``IdentificationParameters.from_info`` reads the entry back. No
    filters are applied to calibration movies, so the filter settings are
    always off, and calibrations never identify at the frame edge. Per-channel
    methods that are all the same are recorded as one.

    Parameters
    ----------
    method : NetGradient, wavelet.WaveletParameters or list
        The identification method, shared or one per channel in channel
        order.
    box : int
        Box size used to identify the spots.

    Returns
    -------
    info : dict
        The identification metadata.
    """
    if isinstance(method, (list, tuple)) and all(
        m == method[0] for m in method
    ):
        method = method[0]
    return IdentificationParameters(
        method=method, box=box, edge_spots=False
    ).to_info()


def identify_multichannel_sum(
    movies: list,
    info: list[dict] | None = None,
    *,
    transforms: list,
    parameters: IdentificationParameters,
    camera_infos: list | None = None,
    regions: list | None = None,
    reference: int = 0,
    camera_calibrations: list | None = None,
    roi: tuple[tuple[int, int], tuple[int, int]] | list | None = None,
    frame_bounds: tuple[int, int] | list | None = None,
    parallel: bool = True,
    order: int = 1,
    progress: lib.Progress | Literal["console"] | None = None,
    abort_callback: Callable[[], bool] | None = None,
) -> tuple[pd.DataFrame, list[dict]] | None:
    """Identify spots on the *sum* of registered channels.

    The spots are identified on the sum rather than in each channel on its
    own. Every channel is converted to photons, mapped into the reference
    channel through its affine transform and added up (see
    :class:`SummedChannelsMovie`); the summed movie is then identified exactly
    as a single-channel movie is. This is the mode for data where a channel is
    too dim to detect in by itself: the molecule is found from the combined
    signal, and the resulting detections are the reference-channel positions a
    joint multichannel fit takes directly - they are already the cross-channel
    consensus, so a :func:`filter_linked_identifications` step would only throw
    away exactly the molecules this mode is meant to recover.

    The temporal median and Gaussian filters apply to the *sum*, matching the
    "identify on the sum" semantics: it is the summed image that is being
    searched for maxima, so it is the summed image that is background
    subtracted and smoothed.

    Since v1.0.0: only the movies and their metadata are accepted
    positionally.

    Parameters
    ----------
    movies : list of MovieLike
        One movie per channel, reference first (or at ``reference``). For
        split-FOV data pass the single movie repeated once per region.
    info : list of dicts or None, optional
        Metadata of the reference channel's movie. Default is None, i.e., no
        earlier metadata, so the returned metadata holds only the entry of this
        step.
    transforms : list of lib.FloatArray2D
        One ``(2, 3)`` reference->channel affine per channel; see
        :class:`SummedChannelsMovie`.
    parameters : IdentificationParameters
        How the summed movie is identified, as in :func:`identify`. Give a
        single method, as there is one summed image. A minimum net gradient
        has to be re-tuned relative to the per-channel thresholds, since the
        sum is in photons and over all channels (see
        :class:`SummedChannelsMovie`).
    camera_infos : list of dict, optional
        One camera info per channel, used to convert counts to photons;
        see :class:`SummedChannelsMovie`. Default is None.
    regions : list, optional
        Split-FOV: one ``[[y_min, x_min], [y_max, x_max]]`` rectangle per
        channel; see :class:`SummedChannelsMovie`. Default is None.
    reference : int, optional
        Index of the reference channel. Default is 0.
    camera_calibrations : list of dict, optional
        One sCMOS camera calibration per channel; see
        :class:`SummedChannelsMovie`. Default is None.
    roi : tuple or list of tuples, optional
        Region(s) to identify in, in reference-channel coordinates. Defaults to
        the reference region for split-FOV data (the only part of the canvas
        that is filled) and to the whole frame otherwise. For split-FOV data,
        the ROIs are clipped to the reference region.
    frame_bounds : tuple, list of tuples, optional
        Frame numbers to consider, as in :func:`identify`. Default is None.
    parallel : bool, optional
        Whether to identify on a pool of threads, as in :func:`identify`.
        Default is True.
    order : int, optional
        Spline order of the resampling; see :class:`SummedChannelsMovie`.
        Default is 1.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports one phase, "Identifying spots",
        over the frames, as in :func:`identify`. Default is None.
    abort_callback : callable, optional
        Abort check, as in :func:`identify`. Default is None.

    Returns
    -------
    ids : pd.DataFrame
        The identified spots in *reference-channel* coordinates, with fields
        `frame`, `x`, `y` and `net_gradient` (the latter measured on the sum,
        and not for the wavelet identification).
    info : list of dicts
        Metadata of the identifications: ``info`` with an entry appended
        (see ``lib.append_metadata``), as in :func:`identify`, recording
        the summing under ``"Identification Mode"``,
        ``"Sum Channel Transforms"``, ``"Sum Regions"``,
        ``"Sum Reference Channel"``, ``"Sum Interpolation Order"`` and
        ``"Sum In Photons"`` (False if the raw counts were summed).

    None is returned instead if the identification was aborted via
    ``abort_callback``.
    """
    summed = SummedChannelsMovie(
        movies,
        transforms,
        camera_infos=camera_infos,
        regions=regions,
        reference=reference,
        order=order,
        camera_calibrations=camera_calibrations,
    )
    if roi is None and regions is not None:
        # only the reference region of the canvas holds the sum (and only it
        # is searched, see ``SummedChannelsMovie.filled_window``)
        roi = [summed.regions[summed.reference]]
    # records how the channels were summed
    return identify(
        summed,
        info,
        parameters=parameters,
        roi=roi,
        frame_bounds=frame_bounds,
        parallel=parallel,
        progress=progress,
        abort_callback=abort_callback,
    )


def picks_to_identifications(
    picks: list[tuple],
    *,
    pixelsize: float,
    n_frames: int | None = None,
    drift: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Convert circular picks (from Picasso: Render) to identifications.
    Only circular picks are allowed.

    Parameters
    ----------
    picks : list of tuples
        List of circular picks positions (centers) in nm. See
        ``io.load_picks``.
    pixelsize : float
        Camera pixel size in nm: identifications are positions on the
        camera pixel grid of the movie.
    n_frames : int, optional
        Number of frames in the acquisition movie. If None is given,
        it will be extracted from the drift file (if provided).
        Otherwise, an error is raised.
    drift : pd.DataFrame or None, optional
        A data frame of length n_frames and with columns 'x' and 'y' in
        nm (see ``io.load_drift``). Used to adjust the positions of
        identifications throughout acquisition. Only x and y drift is
        used; if 'z' is present, it is ignored.

    Returns
    -------
    identifications : pd.DataFrame
        Data frame containing the identified spots. Contains fields
        `frame`, `x`, `y` (camera pixels), and `net_gradient`. Note that
        `net_gradient` is a dummy value.

    Raises
    ------
    ValueError
        If `n_frames` and `drift` are not provided.
    """
    assert isinstance(picks, (list, tuple)), "picks must be a list or a tuple."
    assert all([len(_) == 2 for _ in picks]), (
        "Circular picks are required. Each element in 'picks' must "
        "contain two numbers (x and y coordinates)."
    )
    if isinstance(drift, pd.DataFrame):
        assert all(col in drift.columns for col in ["x", "y"]), (
            "Drift data frame must contain 'x' and 'y' columns."
        )
    if n_frames is None:
        if drift is None:
            raise ValueError(
                "n_frames must be given if no drift file is provided"
            )
        else:
            n_frames = len(drift)
    else:
        assert isinstance(n_frames, int), "n_frames must be an integer."
        if drift is not None:
            assert n_frames == len(drift), (
                f"{n_frames} frames were provided but the drift suggests"
                f" {len(drift)} frames."
            )
    return _picks_to_identifications(picks, n_frames, drift, float(pixelsize))


def _picks_to_identifications(
    picks: list[tuple],
    n_frames: int,
    drift: pd.DataFrame | None,
    pixelsize: float,
) -> pd.DataFrame:
    """Convert circular picks (nm) to identifications (camera pixels),
    can be drift-corrected. Assumes correct inputs. See
    ``picks_to_identifications`` for more details."""
    data = []
    n_id = 0
    for pick_x, pick_y in picks:
        # drifted, on the camera pixel grid:
        xloc = np.ones((n_frames,), dtype=float) * pick_x / pixelsize
        yloc = np.ones((n_frames,), dtype=float) * pick_y / pixelsize
        if drift is not None:
            xloc += drift["x"].to_numpy() / pixelsize
            yloc += drift["y"].to_numpy() / pixelsize

        frames = np.arange(n_frames)
        gradient = np.ones(n_frames) + 100
        n_id_all = np.ones(n_frames) + n_id
        temp = np.array([frames, xloc, yloc, gradient, n_id_all])
        data.append([tuple(temp[:, j]) for j in range(temp.shape[1])])
        n_id += 1

    data = [item for sublist in data for item in sublist]
    identifications = pd.DataFrame(
        {
            "frame": [item[0] for item in data],
            "x": [item[1] for item in data],
            "y": [item[2] for item in data],
            "net_gradient": [item[3] for item in data],
            "n_id": [item[4] for item in data],
        }
    )
    identifications.sort_values(
        by="frame",
        inplace=True,
        kind="quicksort",
    )
    return identifications


def locs_to_identifications(
    locs: pd.DataFrame,
    movie_info: list[dict],
    n_frames: int,
    *,
    pixelsize: float | None = None,
) -> pd.DataFrame:
    """Convert localizations to identifications.

    Parameters
    ----------
    locs : pd.DataFrame
        Localizations.
    movie_info : list of dicts
        Movie file metadata.
    n_frames : int
        Number of frames around localizations that are to be used for
        extracting identifications.
    pixelsize : float, optional
        Camera pixel size in nm: identifications are positions on the
        camera pixel grid of the movie. Default is None, i.e., the
        ``Pixelsize`` of ``movie_info``.

    Returns
    -------
    identifications : pd.DataFrame
        Data frame containing the identified spots. Contains fields
        `frame`, `x`, `y` (camera pixels), and `net_gradient`. Note that
        `net_gradient` is a dummy value.

    Raises
    ------
    KeyError
        If ``pixelsize`` is None and ``movie_info`` has no ``Pixelsize``.
    """
    assert isinstance(locs, pd.DataFrame), (
        "Localizations must be a pandas data frame"
    )
    assert isinstance(n_frames, int) and n_frames >= 0, (
        "n_frames must be a non-negative integer"
    )
    max_frames = lib.get_from_metadata(movie_info, "Frames", raise_error=True)
    if pixelsize is None:
        pixelsize = lib.get_from_metadata(
            movie_info, "Pixelsize", raise_error=True
        )
    pixelsize = float(pixelsize)
    data = []
    n_id = 0
    for _, element in locs.iterrows():
        currframe = element["frame"]
        if currframe > n_frames and currframe < (max_frames - n_frames):
            xloc = np.full(2 * n_frames + 1, element["x"] / pixelsize)
            yloc = np.full(2 * n_frames + 1, element["y"] / pixelsize)
            frames = np.arange(
                currframe - n_frames,
                currframe + n_frames + 1,
            )
            gradient = np.ones(2 * n_frames + 1) + 100
            n_id_all = np.ones(2 * n_frames + 1) + n_id
            temp = np.array([frames, xloc, yloc, gradient, n_id_all])
            data.append([tuple(temp[:, j]) for j in range(temp.shape[1])])
        n_id += 1
    data = [item for sublist in data for item in sublist]
    identifications = pd.DataFrame(
        {
            "frame": [item[0] for item in data],
            "x": [item[1] for item in data],
            "y": [item[2] for item in data],
            "net_gradient": [item[3] for item in data],
            "n_id": [item[4] for item in data],
        }
    )
    return identifications


@numba.jit(nopython=True, cache=False)
def _cut_spots_numba_into(
    movie: lib.IntArray3D,
    ids_frame: lib.IntArray1D,
    ids_x: lib.IntArray1D,
    ids_y: lib.IntArray1D,
    box: int,
    spots: lib.IntArray3D,
    start: int,
) -> None:
    """Extract spots out of a movie directly into a preallocated array.

    Spots are written into `spots[start : start + len(ids_x)]`, avoiding
    an intermediate allocation and copy. Used for chunked, progress-aware
    cutting.
    """
    r = int(box / 2)
    for id, (frame, xc, yc) in enumerate(zip(ids_frame, ids_x, ids_y)):
        spots[start + id] = movie[
            frame, yc - r : yc + r + 1, xc - r : xc + r + 1
        ]


@numba.jit(nopython=True, cache=False)
def _cut_spots_numba(
    movie: lib.IntArray3D,
    ids_frame: lib.IntArray1D,
    ids_x: lib.IntArray1D,
    ids_y: lib.IntArray1D,
    box: int,
) -> lib.IntArray3D:
    """Extract the spots out of a movie using Numba for performance."""
    n_spots = len(ids_x)
    spots = np.zeros((n_spots, box, box), dtype=movie.dtype)
    _cut_spots_numba_into(movie, ids_frame, ids_x, ids_y, box, spots, 0)
    return spots


@numba.jit(nopython=True, cache=False)
def _cut_spots_frame(
    frame: lib.IntArray2D,
    frame_number: int,
    ids_frame: lib.IntArray1D,
    ids_x: lib.IntArray1D,
    ids_y: lib.IntArray1D,
    r: int,
    start: int,
    N: int,
    spots: lib.IntArray3D,
) -> int:
    """Extract spots from a movie frame."""
    for j in range(start, N):
        if ids_frame[j] > frame_number:
            break
        if ids_frame[j] < frame_number:
            break
        yc = ids_y[j]
        xc = ids_x[j]
        spots[j] = frame[yc - r : yc + r + 1, xc - r : xc + r + 1]
    return j


@numba.jit(nopython=True, nogil=True, cache=False)
def _cut_spots_single_frame_into(
    frame: lib.IntArray2D,
    ids_x: lib.IntArray1D,
    ids_y: lib.IntArray1D,
    r: int,
    start: int,
    end: int,
    spots: lib.IntArray3D,
) -> None:
    """Cut every spot in ``ids_[start:end]`` out of a single 2D frame
    into ``spots[start:end]``.

    ``nogil=True`` lets several threads cut (and, more importantly, read
    their frame) at the same time. Each call writes a disjoint slice of
    ``spots``, so no locking is needed around the writes."""
    for j in range(start, end):
        yc = ids_y[j]
        xc = ids_x[j]
        spots[j] = frame[yc - r : yc + r + 1, xc - r : xc + r + 1]


def _n_io_workers() -> int:
    """Number of threads to use for I/O-bound frame reading, derived from
    the same ``cpu_utilization`` user setting as identification."""
    settings = io.load_user_settings()
    try:
        cpu_utilization = settings["Localize"]["cpu_utilization"]
    except KeyError:
        cpu_utilization = 0.8
    if not isinstance(cpu_utilization, float) or cpu_utilization >= 1:
        cpu_utilization = 0.8
    return lib.n_workers(cpu_utilization)


@numba.jit(nopython=True, cache=False)
def _cut_spots_daskmov(
    movie: MovieLike,
    l_mov: lib.IntArray1D,
    ids_frame: lib.IntArray1D,
    ids_x: lib.IntArray1D,
    ids_y: lib.IntArray1D,
    box: int,
    spots: lib.IntArray3D,
):
    """Extract the spots out of a movie frame by frame.

    Parameters
    ----------
    movie : MovieLike
        The input movie, read frame by frame.
    l_mov : lib.IntArray1D
        Length of the movie, a 1D array with a single element.
    ids_frame, ids_x, ids_y : lib.IntArray1D
        1D arrays containing spot positions in the image data.
    box : int
        Size of the box to cut out around each spot. Should be an odd
        integer.
    spots : lib.IntArray3D
        3D array to store the cut spots, with shape (k, box, box),
        where k is the number of spots identified.

    Returns
    -------
    spots : lib.IntArray3D
        3D array with extracted spots of shape (k, box, box), where k is
        the number of spots identified.
    """
    r = int(box / 2)
    N = len(ids_frame)
    start = 0
    for frame_number in range(l_mov[0]):
        frame = movie[frame_number, :, :]
        start = _cut_spots_frame(
            frame,
            frame_number,
            ids_frame,
            ids_x,
            ids_y,
            r,
            start,
            N,
            spots,
        )
    return spots


def _cut_spots_framebyframe(
    movie: MovieLike,
    ids_frame: lib.IntArray1D,
    ids_x: lib.IntArray1D,
    ids_y: lib.IntArray1D,
    box: int,
    spots: lib.IntArray3D,
    progress: lib.Progress,
    offset: int = 0,
):
    """Extract the spots out of a movie frame by frame.

    Parameters
    ----------
    movie : MovieLike
        The input movie, read frame by frame.
    ids_frame, ids_x, ids_y : lib.IntArray1D
        1D arrays containing spot positions in the image data.
    box : int
        Size of the box to cut out around each spot. Should be an odd
        integer.
    spots : lib.IntArray3D
        3D array to store the cut spots, with shape (k, box, box),
        where k is the number of spots identified.
    progress : lib.Progress
        Normalized tracker of the running phase, told ``offset`` plus the
        cumulative number of spots cut after each frame (from the calling
        thread).
    offset : int, optional
        Spots of the running phase cut before this call. Default 0.

    Returns
    -------
    spots : lib.IntArray3D
        3D array with extracted spots of shape (k, box, box), where k is
        the number of spots identified.

    Notes
    -----
    When the movie supports concurrent reads (its frames are read
    through a per-thread file handle), frames are read and cut in
    parallel, which hides per-frame I/O latency the same way threaded
    identification does. ``ids_frame`` is assumed to be sorted (as
    ``identify`` returns it), so each frame maps to one contiguous slice
    of ``spots``.
    """
    r = int(box / 2)
    N = len(ids_frame)
    n_frames = len(movie)

    # Since ids are frame-sorted, frame f's spots are the contiguous
    # slice spots[starts[f]:ends[f]].
    starts = np.searchsorted(ids_frame, np.arange(n_frames), side="left")
    ends = np.append(starts[1:], N)

    if getattr(movie, "supports_concurrent_reads", False):

        def _read_and_cut(frame_number: int) -> None:
            start = int(starts[frame_number])
            end = int(ends[frame_number])
            frame = movie[frame_number]
            _cut_spots_single_frame_into(
                frame, ids_x, ids_y, r, start, end, spots
            )

        executor = ThreadPoolExecutor(_n_io_workers())
        try:
            pending = {
                executor.submit(_read_and_cut, frame_number): frame_number
                for frame_number in range(n_frames)
            }
            # progress is reported here, in the calling thread, never from
            # the I/O workers
            done = 0
            for future in as_completed(pending):
                future.result()  # propagate a worker's exception
                frame_number = pending[future]
                done += int(ends[frame_number] - starts[frame_number])
                progress.set_value(offset + done)
        finally:
            # on an error or a cancellation, drop the frames not yet read
            executor.shutdown(wait=True, cancel_futures=True)
        return spots

    # Serial fallback for movies whose readers are not reentrant
    # (e.g. ND2/CZI/LIF).
    cum = 0
    for frame_number in range(n_frames):
        start = int(starts[frame_number])
        end = int(ends[frame_number])
        frame = movie[frame_number]
        _cut_spots_single_frame_into(frame, ids_x, ids_y, r, start, end, spots)
        cum += end - start
        progress.set_value(offset + cum)
    return spots


def _cut_spots(
    movie: MovieLike,
    ids: pd.DataFrame,
    box: int,
    progress: lib.Progress | None = None,
    offset: int = 0,
) -> lib.IntArray3D:
    """Cut out spots from a movie based on the identified positions.

    ``progress`` is a normalized tracker (or None for no reporting) whose
    running phase, started by the caller, is told ``offset`` plus the
    cumulative number of spots cut so far. The final report is the
    caller's.
    """
    progress = lib.normalize_progress(progress)
    N = len(ids)
    ids_frame = ids["frame"].to_numpy()
    ids_x = ids["x"].to_numpy()
    ids_y = ids["y"].to_numpy()
    if isinstance(movie, np.ndarray):
        if type(progress) is lib.MockProgress:
            # nobody listens: one call, no chunks
            return _cut_spots_numba(movie, ids_frame, ids_x, ids_y, box)
        # cut in chunks so that progress can be reported; spots are
        # written directly into the output array to avoid an extra copy
        spots = np.zeros((N, box, box), dtype=movie.dtype)
        chunk = max(1, N // 100)
        for chunk_start in range(0, N, chunk):
            chunk_end = min(chunk_start + chunk, N)
            _cut_spots_numba_into(
                movie,
                ids_frame[chunk_start:chunk_end],
                ids_x[chunk_start:chunk_end],
                ids_y[chunk_start:chunk_end],
                box,
                spots,
                chunk_start,
            )
            progress.set_value(offset + chunk_end)
        return spots
    elif isinstance(movie, io.ND2Movie) and movie.use_dask:
        """Assumes that identifications are in order of frames!"""
        spots = np.zeros((N, box, box), dtype=movie.dtype)
        spots = da.apply_gufunc(
            _cut_spots_daskmov,
            "(p,n,m),(b),(k),(k),(k),(),(k,l,l)->(k,l,l)",
            movie.data,
            np.array([len(movie)]),
            ids_frame,
            ids_x,
            ids_y,
            box,
            spots,
            output_dtypes=[movie.dtype],
            allow_rechunk=True,
        ).compute()
        # dask runs the whole cut at once: the only report is the final one
        return spots
    else:
        """Assumes that identifications are in order of frames!"""
        spots = np.zeros((N, box, box), dtype=movie.dtype)
        spots = _cut_spots_framebyframe(
            movie,
            ids_frame,
            ids_x,
            ids_y,
            box,
            spots,
            progress,
            offset,
        )
        return spots


def _cut_map(
    image: lib.FloatArray2D, ids: pd.DataFrame, box: int
) -> lib.FloatArray3D:
    """Cut ``(box, box)`` patches out of a full-frame map, one per spot.

    The geometry is that of :func:`_cut_spots_numba_into`
    (``image[yc - r : yc + r + 1, xc - r : xc + r + 1]``), so a patch lines up
    pixel for pixel with the corresponding spot. A camera map has no frame
    axis, so this is a plain fancy-index rather than another ``_cut_spots``
    backend.
    """
    r = box // 2
    offsets = np.arange(box)
    rows = ids["y"].to_numpy()[:, None] - r + offsets  # (k, box)
    cols = ids["x"].to_numpy()[:, None] - r + offsets  # (k, box)
    return np.ascontiguousarray(
        image[rows[:, :, None], cols[:, None, :]], dtype=np.float32
    )


def _sensitivity(
    camera_info: dict, gain_patch: lib.FloatArray3D | None
) -> float | lib.FloatArray3D:
    """Counts-to-photoelectrons factor, scalar or per pixel.

    Picasso's ``Sensitivity`` is electrons per A/D count, i.e. the reciprocal
    of the amplification gain ``g`` a camera calibration measures in ADU per
    photoelectron (Huang et al. 2013, Supplementary Note Section 2.3).

    References
    ----------
    Huang, F. et al. Video-rate nanoscopy using sCMOS camera-specific
    single-molecule localization algorithms. Nat Methods 10, 653-658
    (2013).
    https://doi.org/10.1038/nmeth.2488
    """
    if gain_patch is None:
        return camera_info["Sensitivity"]
    return 1.0 / gain_patch


def to_photons(
    spots: lib.FloatArray3D,
    camera_info: dict,
    *,
    offset: lib.FloatArray3D | None = None,
    gain_patch: lib.FloatArray3D | None = None,
) -> lib.FloatArray3D:
    """Convert camera counts to photons (photoelectrons).

    The baseline is subtracted and the counts are scaled by
    ``Sensitivity / Gain``: photons = (counts - Baseline) *
    Sensitivity / Gain.

    Parameters
    ----------
    spots : lib.FloatArray3D
        Camera counts (ADU), e.g., the spots cut by ``get_spots``
        (``(n_spots, box, box)``) or a frame.
    camera_info : dict
        Camera parameters with the keys "Baseline", "Sensitivity"
        (electrons per count) and "Gain" (EM gain, 1 without EM).
    offset : lib.FloatArray3D or None, optional
        Per-pixel offset of an sCMOS camera calibration, in the shape of
        ``spots``, replacing "Baseline". Default is None.
    gain_patch : lib.FloatArray3D or None, optional
        Per-pixel gain (counts per photoelectron) of an sCMOS camera
        calibration, in the shape of ``spots``; its reciprocal replaces
        "Sensitivity". Default is None.

    Returns
    -------
    photons : lib.FloatArray3D
        ``spots`` in photons, as float32.
    """
    spots = np.float32(spots)
    baseline = camera_info["Baseline"] if offset is None else offset
    sensitivity = _sensitivity(camera_info, gain_patch)
    gain = camera_info["Gain"]
    return (spots - baseline) * sensitivity / (gain)


def _variance_to_photons(
    variance: lib.FloatArray3D,
    camera_info: dict,
    gain_patch: lib.FloatArray3D | None = None,
) -> lib.FloatArray3D:
    """Convert a readout variance from ADU squared to photoelectrons squared.

    :func:`to_photons` scales counts by ``Sensitivity / Gain``, so a variance
    scales by its square. This is Huang et al.'s ``var / g^2``, the quantity
    the noise model adds to both the data and the model mean.

    References
    ----------
    Huang, F. et al. Video-rate nanoscopy using sCMOS camera-specific
    single-molecule localization algorithms. Nat Methods 10, 653-658
    (2013).
    https://doi.org/10.1038/nmeth.2488
    """
    sensitivity = _sensitivity(camera_info, gain_patch)
    gain = camera_info["Gain"]
    return np.float32(variance) * (sensitivity / gain) ** 2


def _validate_camera_calibration(
    camera_calibration: dict | None, movie, camera_info: dict
) -> None:
    """Check a camera calibration against the movie it will be applied to.

    The maps are indexed with the identifications' absolute frame coordinates,
    so a calibration recorded with a different camera ROI or binning would
    silently read the wrong pixels. Checked once, before any spot is cut.
    """
    if camera_calibration is None:
        return
    for name in ("offset", "variance"):
        if camera_calibration.get(name) is None:
            raise ValueError(
                f"Invalid camera calibration: missing the '{name}' map. Build "
                "one with picasso.scmos.calibrate_scmos or load it with "
                "picasso.io.load_camera_calibration."
            )
    dims = io._readable_movie_dims(movie)
    height, width = dims.get("Height"), dims.get("Width")
    if height is None or width is None:
        shape = getattr(movie, "shape", None)
        if shape is not None and len(shape) == 3:
            height, width = int(shape[1]), int(shape[2])
    map_shape = np.shape(camera_calibration["offset"])
    if height is not None and width is not None:
        if map_shape != (height, width):
            raise ValueError(
                f"The camera calibration was computed on {map_shape[0]}x"
                f"{map_shape[1]} frames but this movie is {height}x{width}. "
                "Compute the offset/variance maps from a dark movie acquired "
                "with the same camera ROI and binning."
            )
    if (
        camera_calibration.get("gain") is not None
        and camera_info.get("Gain", 1) > 1
    ):
        warnings.warn(
            "A per-pixel camera calibration was supplied together with an EM "
            "gain > 1. The sCMOS noise model of Huang et al. (2013) assumes a "
            "non-multiplying sensor; the EMCCD excess-noise factor of 2 is "
            "still applied to every uncertainty, which double-counts the "
            "noise. Set the EM gain to 1 for an sCMOS camera.",
            RuntimeWarning,
        )


def _mean_readout_variance(
    variance: lib.FloatArray3D | None,
) -> lib.FloatArray1D | float:
    """Per-spot mean readout variance, for the closed-form precisions.

    The Mortensen-family formulas describe a spatially uniform background, so
    a per-pixel map can only enter them through its mean over the fitting box.
    Returns 0.0 when there is no calibration, which leaves those formulas
    exactly as they were."""
    if variance is None:
        return 0.0
    return variance.reshape(len(variance), -1).mean(axis=1)


def reduced_chi_square(
    spots: np.ndarray,
    n_parameters: int,
    em: bool,
    log_likelihood: lib.FloatArray1D | None = None,
    chi_square: lib.FloatArray1D | None = None,
    variance: np.ndarray | None = None,
) -> lib.FloatArray1D:
    """Goodness of fit normalized for the box size and the spot brightness.

    ``log_likelihood`` and ``chi_square`` grow with the number of fitted
    pixels and, for least squares, with the photon counts, so neither can be
    compared between spots of different brightness or fits with different
    box sizes. Dividing each by the value a correct model is expected to
    reach under the noise alone gives a statistic that is about 1 for a good
    fit whatever the spot, and larger where the model does not describe the
    data (overlapping emitters, a wrong PSF model, a failed fit).

    - **Maximum likelihood.** Picasso's ``log_likelihood`` is minus half the
      Poisson deviance, the likelihood-ratio chi-square against the saturated
      model, which is asymptotically chi-square distributed with ``n_pixels -
      n_parameters`` degrees of freedom. The deviance divided by that is
      returned. The asymptotics need a few photons per pixel: on a background
      well below one photon per pixel the expected deviance falls short of the
      degrees of freedom and a good fit scores below 1.
    - **Least squares.** ``chi_square`` is the unweighted residual sum of
      squares. Its expectation is the summed per-pixel variance, scaled by
      ``(n_pixels - n_parameters) / n_pixels`` for the fitted degrees of
      freedom. The Poisson variance of a pixel is its model mean, and since
      the fitted background makes the residuals sum to zero, the summed model
      is the summed data, so no model has to be re-evaluated. The sCMOS
      readout variance adds to it pixel by pixel.

    In both cases an EMCCD's excess noise doubles the variance of the photon
    counts, which the data in photons carries but the Poisson model does not
    know about, so it is divided out as well.

    Parameters
    ----------
    spots : np.ndarray
        The fitted spots in photons, ``(n_spots, ...)`` with any pixel layout
        after the first axis (e.g. ``(n_spots, n_channels, box, box)`` for a
        multichannel fit). Only the least-squares normalization reads the
        values; maximum likelihood needs only the pixel count.
    n_parameters : int
        Number of free parameters the fit optimized per spot.
    em : bool
        Whether the data came from an EMCCD.
    log_likelihood : lib.FloatArray1D, optional
        Per-spot log-likelihood of a maximum-likelihood fit. Exactly one of
        ``log_likelihood`` and ``chi_square`` must be given.
    chi_square : lib.FloatArray1D, optional
        Per-spot residual sum of squares of a least-squares fit.
    variance : np.ndarray, optional
        Per-pixel sCMOS readout variance in photoelectrons squared, with as
        many pixels per spot as ``spots``. Only used for least squares: the
        maximum-likelihood fit already absorbs it into the likelihood (see
        Huang et al., Nat. Methods 10, 653-658, 2013).

    Returns
    -------
    reduced_chi_square : lib.FloatArray1D
        Per-spot reduced chi-square, ``float32``.

    Raises
    ------
    ValueError
        If not exactly one of ``log_likelihood`` and ``chi_square`` is given.

    References
    ----------
    Huang, F. et al. Video-rate nanoscopy using sCMOS camera-specific
    single-molecule localization algorithms. Nat Methods 10, 653-658
    (2013).
    https://doi.org/10.1038/nmeth.2488
    """
    if (log_likelihood is None) == (chi_square is None):
        raise ValueError(
            "Give exactly one of 'log_likelihood' and 'chi_square'."
        )
    n_spots = len(spots)
    n_pixels = int(np.prod(np.shape(spots)[1:]))
    degrees_of_freedom = max(n_pixels - n_parameters, 1)
    excess_noise = 2.0 if em else 1.0
    if log_likelihood is not None:
        deviance = -2.0 * np.asarray(log_likelihood, dtype=np.float64)
        reduced = deviance / (excess_noise * degrees_of_freedom)
    else:
        total = np.asarray(spots, dtype=np.float64).reshape(n_spots, n_pixels)
        expected = excess_noise * total.sum(axis=1)
        if variance is not None:
            expected += (
                np.asarray(variance, dtype=np.float64)
                .reshape(n_spots, n_pixels)
                .sum(axis=1)
            )
        # At least one photon squared over the whole box, so a box without
        # signal cannot divide by zero; an infinite value would make
        # lib.ensure_sanity drop the localization.
        expected = np.maximum(expected, 1.0) * degrees_of_freedom / n_pixels
        reduced = np.asarray(chi_square, dtype=np.float64) / expected
    return reduced.astype(np.float32)


def _fit_statistic_columns(
    spots: np.ndarray | None,
    n_parameters: int,
    em: bool,
    log_likelihood: lib.FloatArray1D | None,
    iterations: lib.FloatArray1D | None,
    chi_square: lib.FloatArray1D | None,
    variance: np.ndarray | None,
) -> dict:
    """The goodness-of-fit columns shared by every fit's localizations.

    Each of ``log_likelihood``, ``iterations`` and ``chi_square`` becomes a
    column of the same name when given. ``reduced_chi_square`` (see
    :func:`reduced_chi_square`) is added when the ``spots`` and either
    statistic are given."""
    columns = {}
    if log_likelihood is not None:
        columns["log_likelihood"] = np.asarray(log_likelihood).astype(
            np.float32
        )
    if iterations is not None:
        columns["iterations"] = np.asarray(iterations).astype(np.int32)
    if chi_square is not None:
        columns["chi_square"] = np.asarray(chi_square).astype(np.float32)
    if spots is not None and (
        log_likelihood is not None or chi_square is not None
    ):
        columns["reduced_chi_square"] = reduced_chi_square(
            spots,
            n_parameters,
            em,
            # a caller passing both gets the MLE normalization; no fit
            # reports both
            log_likelihood=log_likelihood,
            chi_square=None if log_likelihood is not None else chi_square,
            variance=variance,
        )
    return columns


def _clip_for_mle(
    spots: lib.FloatArray3D, variance: lib.FloatArray3D | None
) -> lib.FloatArray3D:
    """Floor the data where the Poisson likelihood is defined.

    Camera offset subtraction pushes dim pixels below zero, and a Poisson
    likelihood is undefined there. Without a noise model the floor is zero, as
    it has always been. With one, the likelihood is evaluated on the *shifted*
    data ``d + var``, so the floor moves to ``-var``: clipping at zero instead
    would discard exactly the negative excursions readout noise creates, and
    bias the fitted background upward on the noisiest pixels - the opposite of
    what the noise model is for.
    """
    if variance is None:
        return np.maximum(spots, 0)
    return np.maximum(spots, -variance)


def camera_calibration_info(camera_calibration: dict | None) -> dict:
    """Provenance of an sCMOS camera calibration, for the saved metadata.

    Every caller that fits with a calibration must record this, or a
    localization file carries no trace of the noise model that produced it and
    two runs become indistinguishable after the fact. It is shared by
    ``fit`` and the joint fits of several channels, so that they record
    the same keys.

    Parameters
    ----------
    camera_calibration : dict or None
        The loaded sCMOS camera calibration.

    Returns
    -------
    info : dict
        Metadata keys describing the calibration's path, frame count and the
        source of the offset and gain maps, plus its median offset, median
        variance and hot-pixel count when they were recorded. An empty dict
        when there is no calibration, so callers can ``update()``
        unconditionally.
    """
    if not camera_calibration:
        return {}
    info = {
        "Camera calibration path": camera_calibration.get("Path", "N/A"),
        "Camera calibration frames": camera_calibration.get("Frames"),
        "Camera offset source": "per-pixel map",
        "Camera gain source": (
            "per-pixel map"
            if camera_calibration.get("gain") is not None
            else "Sensitivity (scalar)"
        ),
    }
    for key in (
        "Offset median (ADU)",
        "Variance median (ADU^2)",
        "Hot pixels",
    ):
        if key in camera_calibration:
            info[f"Camera calibration {key}"] = camera_calibration[key]
    return info


def _seed_spots(
    spots: lib.FloatArray3D, variance: lib.FloatArray3D | None
) -> lib.FloatArray3D:
    """Spots to estimate the initial fit parameters from.

    The seeds take the background from the dimmest pixel of the ROI and the
    amplitude from the brightest minus the dimmest. That is fine on data
    floored at zero, but :func:`_clip_for_mle` floors at ``-var``, so on a
    noisy pixel the dimmest value can be tens of photons *below* zero. Seeding
    a background there makes the model mean negative across the whole ROI, the
    likelihood is then floored everywhere, the first Hessian is singular and
    the fit aborts - which cost about a third of all spots on a sensor with
    realistic hot pixels.

    The seed is only a starting point, and a negative background is never a
    sensible one, so it is estimated from the zero-floored data. The fit
    itself still runs on the ``-var`` floored data, where the shifted Poisson
    likelihood is defined. This also keeps the seed identical with and without
    a calibration, so any difference between the two fits comes from the noise
    model rather than from where they started.
    """
    if variance is None:
        return spots
    return np.maximum(spots, 0)


def get_spots(
    movie: MovieLike,
    identifications: pd.DataFrame,
    *,
    box: int,
    camera_info: dict,
    progress: lib.Progress | Literal["console"] | None = None,
    camera_calibration: dict | None = None,
    return_variance: bool = False,
    photons: bool = True,
) -> lib.FloatArray3D | tuple[lib.FloatArray3D, lib.FloatArray3D | None]:
    """Extract the spots from a movie based on the identified positions
    and convert camera signal to photon counts.

    Since v1.0.0: only ``movie`` and ``identifications`` are accepted
    positionally.

    Parameters
    ----------
    movie : MovieLike
        The input movie, read frame by frame.
    identifications : pd.DataFrame
        Data frame containing the identified spots. Contains fields
        `frame`, `x`, `y`, and `net_gradient` (which is missing for spots
        identified by wavelet segmentation and then also from the
        localizations). The box of a spot closer to the frame edge than
        half a box (see ``IdentificationParameters.edge_spots``) is
        shifted inward until it lies in the frame, so the spot is off its
        center.
    box : int
        Size of the box to cut out around each spot. Should be an odd
        integer.
    camera_info : dict
        A dictionary containing camera information such as
        `Baseline`, `Sensitivity`, and `Gain`.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports one phase, "Cutting spots", over
        the identifications. Default is None.
    camera_calibration : dict or None, optional
        Per-pixel sCMOS camera calibration from ``picasso.scmos``. Its
        ``offset`` map replaces the scalar ``Baseline`` and, if present, its
        ``gain`` map replaces the scalar ``Sensitivity``. Default is None.
    return_variance : bool, optional
        Also return the per-spot readout variance in photoelectrons squared,
        cut from the same ROIs as the spots. None when no calibration was
        given. Not with ``photons=False``. Default is False.
    photons : bool, optional
        Convert the spots to photons. If False, they are returned in camera
        counts, in the data type of the movie, and ``camera_info`` and
        ``camera_calibration`` are ignored; :func:`fit` takes such spots
        as ``spots``. Default is True.

    Returns
    -------
    spots : lib.FloatArray3D
        A 3D numpy array containing the extracted spots, with shape
        (k, box, box), where k is the number of spots identified.
    variance : lib.FloatArray3D or None
        Only if ``return_variance``.
    """
    if return_variance and not photons:
        raise ValueError(
            "The readout variance is in photons: return_variance needs "
            "photons=True."
        )
    with lib.tracked_progress(progress, "Cutting spots", "spot") as progress:
        lib.start_phase(
            progress, "Cutting spots", len(identifications), unit="spot"
        )
        result = _get_spots(
            movie,
            identifications,
            box,
            camera_info,
            progress,
            camera_calibration=camera_calibration,
            return_variance=return_variance,
            photons=photons,
        )
        progress.set_value(len(identifications))
    return result


def _get_spots(
    movie: MovieLike,
    identifications: pd.DataFrame,
    box: int,
    camera_info: dict,
    progress: lib.Progress,
    camera_calibration: dict | None = None,
    return_variance: bool = False,
    progress_offset: int = 0,
    photons: bool = True,
) -> lib.FloatArray3D | tuple[lib.FloatArray3D, lib.FloatArray3D | None]:
    """The work of :func:`get_spots`, reporting ``progress_offset`` plus the
    spots cut so far to the running phase of ``progress`` (a normalized
    tracker), which the caller starts and ends."""
    # spots at the frame edge are cut from boxes shifted into the frame
    # (a no-op for the spots ``fit`` placed already)
    identifications, _, _, _ = _place_boxes(
        identifications, box, movie, int(box) // 2
    )
    spots = _cut_spots(
        movie, identifications, box, progress, offset=progress_offset
    )
    if not photons:
        return spots
    spots, variance = _counts_to_photons(
        spots,
        identifications,
        box,
        camera_info,
        camera_calibration,
        return_variance=return_variance,
    )
    if return_variance:
        return spots, variance
    return spots


def _counts_to_photons(
    spots: lib.IntArray3D,
    identifications: pd.DataFrame,
    box: int,
    camera_info: dict,
    camera_calibration: dict | None,
    return_variance: bool = True,
) -> tuple[lib.FloatArray3D, lib.FloatArray3D | None]:
    """Convert spots in camera counts, cut at the (placed) boxes of
    ``identifications``, to photons, and, if ``return_variance``, cut the
    readout variance of ``camera_calibration`` (photoelectrons squared,
    None without one) at the same boxes."""
    offset = gain_patch = variance = None
    if camera_calibration is not None:
        offset = _cut_map(camera_calibration["offset"], identifications, box)
        if camera_calibration.get("gain") is not None:
            gain_patch = _cut_map(
                camera_calibration["gain"], identifications, box
            )
        if return_variance:
            variance = _variance_to_photons(
                _cut_map(camera_calibration["variance"], identifications, box),
                camera_info,
                gain_patch,
            )
    spots = to_photons(
        spots, camera_info, offset=offset, gain_patch=gain_patch
    )
    return spots, variance


def fit(
    movie: LoadedMovie,
    info: list[dict] | None = None,
    *,
    camera_info: dict,
    identifications: pd.DataFrame,
    box: int,
    fitting_method: Literal[
        "gausslq",
        "gausslq-spherical",
        "gausslq-rotated",
        "gausslq-gpu",
        "gausslq-rotated-gpu",
        "gausslq-spherical-gpu",
        "gaussmle",
        "gaussmle-spherical",
        "gaussmle-gpu",
        "gaussmle-rotated-gpu",
        "gaussmle-spherical-gpu",
        "spline",
        "spline-mle",
        "spline-gpu",
        "spline-mle-gpu",
        "avg",
        "vectorfit",
        "vectorfit-gpu",
        "phasor",
    ] = "gausslq",
    eps: float | None = None,
    max_it: int | None = None,
    spline_calibration: dict | None = None,
    vectorfit_parameters: dict | None = None,
    phasor_calibration: dict | None = None,
    camera_calibration: dict | None = None,
    lateral_transforms: dict | list | str | None = None,
    parallel: bool = True,
    progress: lib.Progress | Literal["console"] | None = None,
    abort_callback: Callable[[], bool] | None = None,
    spots: lib.IntArray3D | None = None,
) -> tuple[pd.DataFrame | None, list[dict]]:
    """Fit 2D localizations to a movie, given positions of the detected
    spots (identifications).

    Since v0.11.0: renamed from ``fit2D`` (removed in v1.0.0). Since
    v1.0.0, only the movie and the metadata are accepted positionally, and
    the complete metadata of the localizations is returned.

    Parameters
    ----------
    movie : LoadedMovie
        The input movie, as loaded by ``picasso.io.load_movie``.
    info : list of dicts or None, optional
        Metadata of the identifications (see :func:`identify`) or of the movie.
        Default is None, i.e., no earlier metadata, so the returned metadata
        holds only the entry of this step.
    camera_info : dict
        A dictionary containing camera information: "Baseline",
        "Sensitivity", "Gain" and "Pixelsize".
    identifications : pd.DataFrame
        Data frame containing the identified spots. Contains fields
        `frame`, `x`, `y`, and `net_gradient` (which is missing for spots
        identified by wavelet segmentation and then also from the
        localizations). A spot closer to the frame edge than half a box
        (see ``IdentificationParameters.edge_spots``) is fitted in a box
        shifted inward until it lies in the frame, off-center, by the
        Gaussian fits and by the spline fits as far as the calibration
        reaches beyond the box (see :func:`_edge_spot_margin`). The other
        methods, and the spline fits beyond that, need the spot centered:
        such spots are not fitted, and their number is recorded under
        ``"Edge spots not fitted"`` in the metadata.
    box : int
        Size of the box to cut out around each spot. Should be an odd
        integer.
    fitting_method : {"gausslq", "gausslq-spherical", "gausslq-rotated", \
            "gausslq-gpu", "gausslq-rotated-gpu", "gausslq-spherical-gpu", \
            "gaussmle", "gaussmle-spherical", "gaussmle-gpu", \
            "gaussmle-rotated-gpu", "gaussmle-spherical-gpu", "spline-gpu", \
            "spline-mle-gpu", "avg", "vectorfit", "vectorfit-gpu" or \
            "phasor"}, optional
        Which 2D fitting algorithm to use. "gausslq" for least-squares
        fitting of a 2D Gaussian. "gausslq-gpu" for its GPU
        implementation (if available). "gaussmle" for MLE 2D Gaussian
        fitting (CPU). "gaussmle-gpu" for MLE fitting of a 2D Gaussian
        on the GPU (the Poisson maximum likelihood estimator).
        "gausslq-rotated" for CPU least-squares fitting, and
        "gausslq-rotated-gpu" and "gaussmle-rotated-gpu" for GPU
        least-squares and MLE fitting, respectively, of a rotated
        elliptical Gaussian, whose fitted rotation angle (in degrees)
        is saved in the column "angle". "gausslq-spherical" and
        "gaussmle-spherical" for CPU least-squares and MLE fitting, and
        "gausslq-spherical-gpu" and "gaussmle-spherical-gpu" for their
        GPU counterparts, of a spherical (isotropic) Gaussian with a
        single width; the saved "sx" and "sy" columns are identical.
        "spline" and "spline-mle" for CPU least-squares /
        maximum-likelihood fitting of an experimentally measured
        cubic-spline PSF, and "spline-gpu" and "spline-mle-gpu" for their
        GPU counterparts. All four
        require ``spline_calibration``, and a 3D spline calibration yields
        the fitted ``z`` directly. "avg" for taking the average of each
        spot. "vectorfit" for maximum-likelihood fitting of a vectorial
        PSF model with the optional VectorFit library (CPU), configured by
        ``vectorfit_parameters``; its 3D model yields ``z`` directly.
        "vectorfit-gpu" for the same on the GPU, which needs VectorFit's
        GPU build, vectorfit-py-cu12 (built with CUDA 12, so it needs
        NVIDIA driver 525 or newer; see
        ``vectorfit.gpu_unavailable_reason``). "phasor" for phasor
        localization (Martens et al., J. Chem. Phys. 148, 123311, 2018):
        non-iterative, from the first Fourier coefficients of each spot,
        with photons and background from aperture photometry (see
        ``picasso.fitting.phasor``); it gives no widths, and its
        ``lpx``/``lpy`` are Picasso's error-propagation estimate (see
        ``picasso.fitting.precision.phasor_precision``), not part of the
        published method. With ``phasor_calibration`` it also gives
        ``z``.
    eps : float or None, optional
        The convergence criterion, honored by every iterating method on
        either device (all of them except "avg" and "phasor"). None (the
        default) picks the value that suits the method: 0.001 for
        "gaussmle", 0.01 for "gausslq" and the GPU Gaussians, for either
        spline backend 1e-4 with the axial multi-start and 1e-2 without,
        and 5e-10 for either VectorFit device.
    max_it : int or None, optional
        The maximum number of iterations per spot, as ``eps``. None (the
        default) means 100 for "gaussmle", 200 for "gausslq" (MINPACK's
        own default), 20 for the GPU Gaussians, for either spline
        backend 100 with the axial multi-start and 20 without, and 20 for
        either VectorFit device.
    spline_calibration : dict or None, optional
        Cubic-spline PSF calibration (see ``io.load_spline_calibration``),
        required for any "spline*" ``fitting_method`` and ignored
        otherwise. For a 3D spline calibration the resulting localizations
        contain the fitted ``z`` directly (no separate z-fitting step is
        needed). Default is None.
    vectorfit_parameters : dict or None, optional
        Optical and model settings of the "vectorfit" and "vectorfit-gpu"
        methods; missing ones take their defaults:

        - "Fit model": "2D" or "3D" (also fits ``z``), default "2D";
        - "Wavelength": emission wavelength in nm, default 680;
        - "NA": numerical aperture, default 1.5;
        - "Refractive index medium", "Refractive index cover slip",
          "Refractive index immersion": defaults 1.406, 1.525, 1.515;
        - "Refractive index immersion (nominal)": of the immersion fluid
          the objective is designed for (e.g. 1.52 for an oil objective
          used with water), default None, i.e. the immersion index;
        - "Vertical astigmatism" (Z_2^2), "Oblique astigmatism" (Z_2^-2),
          "Horizontal coma" (Z_3^1), "Vertical coma" (Z_3^-1),
          "Spherical aberration" (Z_4^0): fixed primary aberrations in
          nm, default 0;
        - "Discard outliers": drop the spots VectorFit flags as outliers,
          default True;
        - "Mirror z after fitting": multiply the fitted ``z`` by -1
          (3D model only), default False. The model cannot tell ``z``
          from ``-z`` together with the opposite astigmatism and spherical
          aberration, so which way ``z`` points depends on the setup;
        - "Estimate aberrations": estimate the field-dependent
          aberrations from the spots before the fit (see
          ``picasso.vectorfit_aberrations``) instead of using the
          aberrations above, which are then ignored; default False. The
          estimate is recorded in the metadata as "VectorFit estimated
          aberrations";
        - "Aberration estimation spots": spots the estimation uses,
          default 1000; each global update (the fit of the aberrations)
          uses a random fifth of them;
        - "Aberration estimation max total iterations": most
          alternations between fitting the spots and the aberrations,
          default 20;
        - "Aberration estimation total tolerance": the alternation stops
          once the summed log-likelihood changes by less than this
          (relative), default 1e-06;
        - "Aberration estimation max global iterations": most iterations
          of one global update (at least 2: the first one evaluates the
          starting aberrations), default 20. The global updates take
          ``eps`` as tolerance, and the fits of the spots during the
          estimation take ``eps`` and ``max_it``, as the final fit does.

        The pixel size is read from ``camera_info``. The number of
        outliers the fit discarded is recorded in the metadata as
        "VectorFit outliers discarded". Ignored by the other methods.
        Default is None.
    phasor_calibration : dict or None, optional
        Astigmatic phasor calibration (see ``zfit.calibrate_z_phasor`` and
        ``io.load_calibration``), only for ``fitting_method="phasor"``:
        the fit then also gives ``z`` and ``lpz`` (nm, scaled by the
        calibration's "Magnification factor") from the ratio of the
        phasor magnitudes, and drops the localizations whose ratio lies
        outside the calibrated range (counted in the metadata as
        "Outside calibrated z range"). The calibration must have been
        made with the same box size and camera pixel size. Default is
        None (2D).
        Per-pixel sCMOS camera calibration (see
        ``io.load_camera_calibration`` and ``scmos.calibrate_scmos``),
        holding the maps "offset" (ADU), "variance" (ADU^2) and,
        optionally, "gain" (ADU/e-). The maps must match the full frame
        shape of ``movie``. When given, they replace the scalar
        "Baseline" (and, if a gain map is present, "Sensitivity") of
        ``camera_info``, and the per-pixel readout variance enters the
        noise model of Huang et al., Nat. Methods 10:653 (2013): every
        MLE fit and every uncertainty estimate ("lpx", "lpy", CRLB) then
        de-emphasizes noisy pixels. Least-squares fits are unaffected by
        the variance term itself (the shift cancels), but their
        uncertainties do grow on noisy pixels; prefer an MLE method for
        sCMOS data. "vectorfit" uses the offset and gain maps but not the
        readout variance. Default is None.
    lateral_transforms : dict, list, str or None, optional
        Lateral (x, y) corrections applied to the localizations after the
        fit, e.g., a chromatic correction: a calibration with an
        ``"Affine transforms"`` list, the list itself, or the path of a
        calibration file (see ``lib.resolve_lateral_transforms``). Those
        that ``spline_calibration`` or ``phasor_calibration`` carries, and
        the fit therefore applies itself, are skipped with a
        ``lib.DuplicateLateralTransformWarning``.
        They are recorded in an entry of their own. Default is None.
    parallel : bool, optional
        If True, the CPU fits run on a pool of threads ("gausslq",
        "gaussmle", "spline" and their variants, "phasor") or, for "avg",
        of worker processes; if False, they run in the calling thread.
        Ignored by the GPU methods. Default is True.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports the phases
        "Cutting spots" over the identifications (unless ``spots`` are
        given), "Fitting spots" over the spots finished (per chunk on the
        GPU) and, for the "spline*" methods, "Computing spline CRLB" over
        the localizations. Default is None.
    abort_callback : callable or None, optional
        A callable for aborting the fit, e.g., from the GUI. If a
        callable provided, it must accept no input and return a boolean
        indicating whether the fitting should be aborted. Polled after the
        spots are cut and throughout the fit, by every method. Default is
        None.
    spots : lib.IntArray3D or None, optional
        The spots of ``identifications`` in camera counts, as cut by
        ``get_spots(..., box=box, photons=False)``, e.g. kept from an
        earlier fit of the same identifications. The fit then skips
        cutting them and converts them to photons with ``camera_info``
        and ``camera_calibration``. They are not checked against the
        identifications. Default is None, i.e., the spots are cut from
        ``movie``.

    Returns
    -------
    locs : pd.DataFrame
        Data frame containing the localized spots, with every length
        (``x``, ``y``, ``sx``, ``sy``, ``lpx``, ``lpy``, ``z``, ``lpz``,
        ...) in nm; ``camera_info["Pixelsize"]`` converts the fit, which
        works on the camera pixel grid. Returns None if fitting was
        aborted.
    info : list of dicts
        Metadata of the localizations: ``info`` with an entry recording
        the fit and ``camera_info`` appended (see
        ``lib.append_metadata``), and one recording ``lateral_transforms``
        if any were applied.

    References
    ----------
    Martens, K. J. A., Bader, A. N., Baas, S., Rieger, B. & Hohlbein, J.
    Phasor based single-molecule localization microscopy in 3D
    (pSMLM-3D): an algorithm for MHz localization rates using standard
    CPUs. J Chem Phys 148, 123311 (2018).
    https://doi.org/10.1063/1.5005899

    Huang, F. et al. Video-rate nanoscopy using sCMOS camera-specific
    single-molecule localization algorithms. Nat Methods 10, 653-658
    (2013).
    https://doi.org/10.1038/nmeth.2488
    """
    _validate_fit_args(
        movie,
        camera_info,
        identifications,
        box,
        fitting_method,
        spline_calibration,
        eps,
        max_it,
        parallel,
        camera_calibration,
        phasor_calibration,
    )
    if fitting_method.startswith("vectorfit"):
        # before cutting the spots, which can take a while
        vectorfit_parameters = vectorfit.parameters_with_defaults(
            vectorfit_parameters
        )
        vectorfit.check_box(box)
        if fitting_method == "vectorfit-gpu":
            vectorfit.check_gpu()
        if vectorfit_parameters["Estimate aberrations"]:
            from . import vectorfit_aberrations

            vectorfit_aberrations.check_supported()
            if len(identifications) < vectorfit_aberrations.MIN_SPOTS:
                raise ValueError(
                    "Estimating aberrations needs at least "
                    f"{vectorfit_aberrations.MIN_SPOTS} spots, got "
                    f"{len(identifications)}."
                )
    identifications, box_offsets, n_edge_dropped, kept = _place_boxes(
        identifications,
        box,
        movie,
        _edge_shift_limit(fitting_method, box, spline_calibration),
    )
    with lib.tracked_progress(progress, "Fitting spots", "spot") as progress:
        if spots is None:
            spots, variance = get_spots(
                movie,
                identifications,
                box=box,
                camera_info=camera_info,
                progress=progress,
                camera_calibration=camera_calibration,
                return_variance=True,
            )
        else:
            if kept is not None:  # the spots this method cannot fit
                spots = spots[kept]
            spots, variance = _counts_to_photons(
                spots, identifications, box, camera_info, camera_calibration
            )
        em = camera_info["Gain"] > 1
        gauss_flags = parse_gauss_code(fitting_method)
        # counts some backends report for the metadata
        fit_stats = {}
        if callable(abort_callback) and abort_callback():
            locs = None  # aborted while the spots were cut
        else:
            locs = _dispatch_fit_placed(
                box_offsets,
                fitting_method=fitting_method,
                gauss_flags=gauss_flags,
                spots=spots,
                identifications=identifications,
                box=box,
                em=em,
                variance=variance,
                eps=eps,
                max_it=max_it,
                spline_calibration=spline_calibration,
                parallel=parallel,
                progress=progress,
                vectorfit_parameters=vectorfit_parameters,
                phasor_calibration=phasor_calibration,
                fit_stats=fit_stats,
                abort_callback=abort_callback,
                pixelsize=float(camera_info["Pixelsize"]),
                image_shape=(
                    tuple(movie.shape[1:3])
                    if fitting_method.startswith("vectorfit")
                    else None
                ),
            )
    localize_info = _fit_localize_info(
        fitting_method,
        gauss_flags,
        box,
        eps,
        max_it,
        spline_calibration,
        camera_calibration,
        vectorfit_parameters,
        phasor_calibration,
    )
    localize_info.update(fit_stats)
    if n_edge_dropped:
        localize_info["Edge spots not fitted"] = n_edge_dropped
    if fitting_method.startswith("vectorfit") and locs is not None:
        # the only spots the vectorfit localizations leave out are the
        # outliers it discards (none when it keeps them)
        localize_info[vectorfit.OUTLIERS_KEY] = len(identifications) - len(
            locs
        )
    info = lib.append_metadata(info, localize_info | camera_info)
    if locs is None:  # aborted
        return None, info
    # the spline or phasor calibration's own corrections were applied by
    # the fit
    if fitting_method.startswith("spline"):
        applied = spline_calibration
    elif fitting_method == "phasor":
        applied = phasor_calibration
    else:
        applied = None
    return _apply_extra_affine(locs, info, lateral_transforms, applied)


def _is_positive_number(value) -> bool:
    """Whether ``value`` is a positive real number, also a NumPy scalar
    (e.g., a pixel size read from movie metadata); booleans are not."""
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and value > 0
    )


def _reference_pixelsize(camera_infos: list[dict]) -> float:
    """Camera pixel size (nm) of the reference channel of a multichannel
    fit, whose coordinates the localizations are expressed in.

    Raises
    ------
    ValueError
        If the reference channel's ``camera_info`` lacks ``Pixelsize``.
    """
    pixelsize = camera_infos[0].get("Pixelsize")
    if not _is_positive_number(pixelsize):
        raise ValueError(
            "The reference channel's camera_info needs 'Pixelsize', the "
            "camera pixel size in nm, to express the coordinates in nm."
        )
    return float(pixelsize)


def _validate_fit_args(
    movie: LoadedMovie,
    camera_info: dict,
    identifications: pd.DataFrame,
    box: int,
    fitting_method: str,
    spline_calibration: dict | None,
    eps: float | None,
    max_it: int | None,
    parallel: bool,
    camera_calibration: dict | None,
    phasor_calibration: dict | None = None,
) -> None:
    """Validate ``fit``'s arguments.

    Raises
    ------
    ValueError
        If ``camera_info`` lacks a positive ``Pixelsize`` (nm), or if
        ``phasor_calibration`` does not suit the fit.
    """
    accepted_movie_types = (
        io.AbstractPicassoMovie,
        np.memmap,
        bitplane.MovieMapper,
        bitplane.MovieMapperStack,
    )
    assert isinstance(movie, accepted_movie_types), (
        "movie must be a movie loaded by picasso.io.load_movie"
    )
    assert isinstance(camera_info, dict), "camera_info must be a dict"
    assert isinstance(identifications, pd.DataFrame), (
        "identifications must be a DataFrame"
    )
    assert isinstance(box, int) and box > 0, "box must be a positive integer"
    assert fitting_method in FIT_METHODS, (
        f"fitting_method '{fitting_method}' is not one of "
        f"{', '.join(FIT_METHODS)}"
    )
    if fitting_method.startswith("spline"):
        assert isinstance(spline_calibration, dict), (
            "spline_calibration (a spline PSF calibration dict, see "
            "io.load_spline_calibration) is required for spline fitting"
        )
    assert eps is None or (isinstance(eps, (int, float)) and eps > 0), (
        "eps must be a positive number or None"
    )
    assert max_it is None or (isinstance(max_it, int) and max_it > 0), (
        "max_it must be a positive integer or None"
    )
    assert isinstance(parallel, bool), "parallel must be a boolean"
    pixelsize = camera_info.get("Pixelsize")
    if not _is_positive_number(pixelsize):
        raise ValueError(
            "camera_info needs 'Pixelsize', the effective camera pixel size "
            "in nm (after magnification): coordinates are stored in nm, "
            f"so the fit cannot run without it. Got {pixelsize!r}."
        )

    # ``camera_info`` is merged verbatim into the saved YAML at the end, so an
    # array in it would be dumped element by element into every sidecar. The
    # per-pixel maps travel as ``camera_calibration`` precisely so that cannot
    # happen. Checked here rather than at the merge so the message arrives
    # before to_photons turns it into an opaque broadcast error.
    for _key, _value in camera_info.items():
        if isinstance(_value, np.ndarray):
            raise ValueError(
                f"camera_info['{_key}'] is an array. Per-pixel camera maps "
                "belong in the camera_calibration argument, not in "
                "camera_info, which is written to the metadata file as-is."
            )
    _validate_camera_calibration(camera_calibration, movie, camera_info)
    if fitting_method == "phasor":
        phasor._check_box(box)
    _validate_phasor_calibration(
        phasor_calibration, fitting_method, box, float(pixelsize)
    )


def _validate_phasor_calibration(
    calibration: dict | None,
    fitting_method: str,
    box: int,
    pixelsize: float,
) -> None:
    """Check that ``calibration`` is an astigmatic phasor calibration
    made with the box size and camera pixel size of this fit, which its
    magnitudes depend on; None passes."""
    if calibration is None:
        return
    if fitting_method != "phasor":
        raise ValueError(
            "phasor_calibration is only used by fitting_method='phasor'."
        )
    if not zfit._is_phasor_calibration(calibration):
        raise ValueError(
            "phasor_calibration is not a phasor calibration: a Gaussian "
            "astigmatism calibration (picasso.zfit.calibrate_z) holds "
            "fitted spot widths, which the phasor fit does not give. "
            "Calibrate with picasso.zfit.calibrate_z_phasor (Localize: "
            "Calibration > Calibrate astigmatism (phasor))."
        )
    if io.FORMAT_VERSION_ATTR in calibration:
        io.check_format_version(
            calibration[io.FORMAT_VERSION_ATTR],
            calibration.get("Path", ""),
            kind="3D calibration",
        )
    if "Magnification factor" not in calibration:
        raise ValueError("phasor_calibration has no 'Magnification factor'.")
    calibration_box = calibration.get("Fit box size")
    if calibration_box != box:
        raise ValueError(
            f"The phasor calibration was made with a box of "
            f"{calibration_box} pixels, this fit uses {box}: the phasor "
            "magnitudes depend on the box. Fit with the calibration's box "
            "size or calibrate again with this one."
        )
    calibration_pixelsize = calibration.get("Pixelsize")
    if calibration_pixelsize is None or not math.isclose(
        float(calibration_pixelsize), pixelsize, rel_tol=1e-6
    ):
        raise ValueError(
            f"The phasor calibration was made with a camera pixel size of "
            f"{calibration_pixelsize} nm, this movie has {pixelsize:g} nm: "
            "the phasor magnitudes depend on the PSF in camera pixels. "
            "Calibrate with the same camera and magnification."
        )


def _edge_shift_limit(
    fitting_method: str, box: int, spline_calibration: dict | None
) -> int:
    """How far (camera pixels) :func:`fit` may shift the box of a spot at
    the frame edge inward for ``fitting_method``.

    The Gaussian fits start at the spot wherever it is in its box, so up to
    half a box (any spot in the frame). The spline fits as far as the
    calibration covers the box around the spot (see
    :func:`_edge_spot_margin`). Phasor, Vectorfit and the averaging method
    take the spot to be at the box center, so 0."""
    if parse_gauss_code(fitting_method) is not None:
        return int(box) // 2
    if fitting_method.startswith("spline") and spline_calibration:
        return _edge_spot_margin(spline_calibration, box)
    return 0


def _frame_shape(movie: MovieLike) -> tuple[int, int]:
    """``(height, width)`` of the frames of ``movie``: from its ``shape``
    or ``frame_shape``, else from its first frame."""
    shape = getattr(movie, "shape", None)
    if shape is not None and len(shape) == 3:
        return int(shape[1]), int(shape[2])
    frame_shape = getattr(movie, "frame_shape", None)
    if frame_shape is not None:
        return int(frame_shape[0]), int(frame_shape[1])
    frame = np.asarray(movie[0])
    return int(frame.shape[0]), int(frame.shape[1])


def _place_boxes(
    identifications: pd.DataFrame,
    box: int,
    movie: MovieLike,
    max_shift: int,
) -> tuple[pd.DataFrame, np.ndarray | None, int, np.ndarray | None]:
    """Shift the boxes of spots at the frame edge inward until they lie in
    the frame.

    A spot closer to the edge than half a box (identified with
    ``IdentificationParameters.edge_spots``) keeps its box size; its box is
    moved inward, so the spot sits off its center. Spots that would need a
    shift of more than ``max_shift`` pixels (see :func:`_edge_shift_limit`)
    are dropped.

    Parameters
    ----------
    identifications : pd.DataFrame
        The identified spots, with integer ``x`` and ``y``.
    box : int
        Box side length in camera pixels.
    movie : MovieLike
        The movie the spots are cut from (see :func:`_frame_shape`).
    max_shift : int
        Largest shift allowed along x and along y.

    Returns
    -------
    identifications : pd.DataFrame
        The spots that are kept, with ``x`` and ``y`` the centers of their
        boxes. The input itself (not a copy) when no box is shifted.
    box_offsets : np.ndarray or None
        ``(n_spots, 2)`` integer offsets (x, y) of each spot from its box
        center, or None when every kept spot is centered.
    n_dropped : int
        Number of spots dropped.
    kept : np.ndarray or None
        Indices of the rows of ``identifications`` that are kept, or None
        when every row is.
    """
    half = int(box) // 2
    height, width = _frame_shape(movie)
    x = np.asarray(identifications["x"]).astype(np.int64)
    y = np.asarray(identifications["y"]).astype(np.int64)
    box_x = np.clip(x, half, width - 1 - half)
    box_y = np.clip(y, half, height - 1 - half)
    dx = x - box_x
    dy = y - box_y
    if not (dx.any() or dy.any()):
        return identifications, None, 0, None
    keep = np.flatnonzero(
        (np.abs(dx) <= max_shift) & (np.abs(dy) <= max_shift)
    )
    placed = identifications.iloc[keep].reset_index(drop=True)
    placed["x"] = box_x[keep].astype(identifications["x"].dtype)
    placed["y"] = box_y[keep].astype(identifications["y"].dtype)
    offsets = np.column_stack([dx[keep], dy[keep]])
    n_dropped = len(x) - len(keep)
    return (
        placed,
        (offsets if offsets.any() else None),
        n_dropped,
        (keep if n_dropped else None),
    )


def _dispatch_fit_placed(
    box_offsets: np.ndarray | None, **kwargs
) -> pd.DataFrame | None:
    """:func:`_dispatch_fit` for spots placed by :func:`_place_boxes`.

    The centered spots are fitted exactly as without edge spots, those in
    shifted boxes separately, with their ``box_offsets``; the localizations
    are put together sorted by frame. ``kwargs`` are those of
    :func:`_dispatch_fit`, with ``spots``, ``identifications`` and
    ``variance`` for every spot."""
    if box_offsets is None:
        return _dispatch_fit(**kwargs)
    shifted = box_offsets.any(axis=1)
    if shifted.all():
        return _dispatch_fit(**kwargs, box_offsets=box_offsets)
    parts = []
    for mask, offsets in ((~shifted, None), (shifted, box_offsets[shifted])):
        index = np.flatnonzero(mask)
        part = dict(kwargs)
        part["spots"] = kwargs["spots"][index]
        part["identifications"] = (
            kwargs["identifications"].iloc[index].reset_index(drop=True)
        )
        if kwargs.get("variance") is not None:
            part["variance"] = kwargs["variance"][index]
        locs = _dispatch_fit(**part, box_offsets=offsets)
        if locs is None:  # aborted
            return None
        parts.append(locs)
    locs = pd.concat(parts, ignore_index=True)
    locs.sort_values(
        by="frame", kind="stable", inplace=True, ignore_index=True
    )
    return locs


def _dispatch_fit(
    *,
    fitting_method: str,
    gauss_flags: dict | None,
    spots: np.ndarray,
    identifications: pd.DataFrame,
    box: int,
    em: bool,
    variance: np.ndarray | None,
    eps: float | None,
    max_it: int | None,
    spline_calibration: dict | None,
    parallel: bool,
    progress: lib.Progress,
    abort_callback: Callable[[], bool] | None,
    vectorfit_parameters: dict | None = None,
    phasor_calibration: dict | None = None,
    fit_stats: dict | None = None,
    pixelsize: float,
    image_shape: tuple[int, int] | None = None,
    box_offsets: np.ndarray | None = None,
) -> pd.DataFrame | None:
    """Run the fitting backend selected by ``fitting_method``.

    Parameters
    ----------
    fitting_method : str
        The fit code, as in :func:`fit`.
    gauss_flags : dict or None
        Flags of a Gaussian fit code (see :func:`parse_gauss_code`), or
        None if ``fitting_method`` is not a Gaussian fit.
    spots : np.ndarray
        The spots cut out of the movie, in photons.
    identifications : pd.DataFrame
        The identified spots, one per entry of ``spots``.
    box : int
        Side length of the spots in camera pixels.
    em : bool
        Whether the camera uses EM gain.
    variance : np.ndarray or None
        Per-pixel sCMOS readout variance in photoelectrons squared, laid
        out like ``spots``, or None for a uniform camera.
    eps : float or None
        The convergence criterion, as in :func:`fit`.
    max_it : int or None
        The maximum number of iterations per spot, as in :func:`fit`.
    spline_calibration : dict or None
        Cubic-spline PSF calibration for the "spline*" methods.
    parallel : bool
        Whether to fit on a pool of workers, as in :func:`fit`.
    progress : lib.Progress
        Normalized tracker, given the fit's phases, as in :func:`fit`.
    abort_callback : callable or None
        Abort check, as in :func:`fit`.
    vectorfit_parameters : dict or None, optional
        Settings of the "vectorfit" method, see :func:`fit`.
    phasor_calibration : dict or None, optional
        Astigmatic phasor calibration of the "phasor" method, see
        :func:`fit`.
    fit_stats : dict or None, optional
        Filled with the counts a backend reports for the metadata (the
        phasor fit: the localizations outside the calibrated z range).
    pixelsize : float
        Camera pixel size in nm, converting the fitted positions to nm.
    image_shape : tuple of int or None, optional
        ``(height, width)`` of the movie frames, needed by "vectorfit".
    box_offsets : np.ndarray or None, optional
        ``(n_spots, 2)`` whole-pixel offsets (x, y) of the spots from the
        centers of their boxes, which ``identifications`` hold, for boxes
        shifted to stay inside the frame (see :func:`_place_boxes`). Only
        the Gaussian and spline fits take them. Default None, i.e., every
        spot is centered in its box.

    Returns
    -------
    locs : pd.DataFrame or None
        Data frame containing the localized spots; None if the fit was
        aborted.
    """
    if gauss_flags is not None:
        locs = _fit2d_gauss(
            spots=spots,
            identifications=identifications,
            box=box,
            em=em,
            tolerance=eps,
            max_iterations=max_it,
            progress=progress,
            variance=variance,
            parallel=parallel,
            abort_callback=abort_callback,
            pixelsize=pixelsize,
            box_offsets=box_offsets,
            **gauss_flags,
        )
    elif fitting_method in ("spline-gpu", "spline-mle-gpu"):
        # "spline-mle-gpu" uses the Poisson maximum-likelihood estimator,
        # "spline-gpu" least squares. The fit is reported per launched
        # chunk, then the CRLB per chunk of localizations.
        locs = _fit2d_spline_gpu(
            spots=spots,
            identifications=identifications,
            box=box,
            em=em,
            calibration=spline_calibration,
            mle=fitting_method == "spline-mle-gpu",
            progress=progress,
            tolerance=eps,
            max_iterations=max_it,
            variance=variance,
            abort_callback=abort_callback,
            pixelsize=pixelsize,
            box_offsets=box_offsets,
        )
    elif fitting_method in ("spline", "spline-mle"):
        # The CPU cubic-spline fit (picasso.fitting.splinefit), reported per
        # spot, then the CRLB. eps / max_it override the convergence
        # schedule; None picks the one matching the multi-start.
        locs = _fit2d_spline_cpu(
            spots=spots,
            identifications=identifications,
            box=box,
            em=em,
            calibration=spline_calibration,
            mle=fitting_method == "spline-mle",
            tolerance=eps,
            max_iterations=max_it,
            parallel=parallel,
            progress=progress,
            abort_callback=abort_callback,
            variance=variance,
            pixelsize=pixelsize,
            box_offsets=box_offsets,
        )
    elif fitting_method == "avg":
        locs = _fit2d_avg(
            spots,
            identifications,
            box,
            em,
            parallel,
            progress,
            abort_callback,
            variance=variance,
            pixelsize=pixelsize,
        )
    elif fitting_method.startswith("vectorfit"):
        locs = _fit2d_vectorfit(
            spots=spots,
            identifications=identifications,
            em=em,
            parameters=vectorfit_parameters,
            pixelsize=pixelsize,
            image_shape=image_shape,
            tolerance=eps,
            max_iterations=max_it,
            parallel=parallel,
            use_gpu=fitting_method.endswith("-gpu"),
            progress=progress,
            abort_callback=abort_callback,
            fit_stats=fit_stats,
        )
    elif fitting_method == "phasor":
        locs = _fit2d_phasor(
            spots=spots,
            identifications=identifications,
            em=em,
            variance=variance,
            calibration=phasor_calibration,
            parallel=parallel,
            progress=progress,
            abort_callback=abort_callback,
            pixelsize=pixelsize,
            fit_stats=fit_stats,
        )
    return locs


def _fit_localize_info(
    fitting_method: str,
    gauss_flags: dict | None,
    box: int,
    eps: float | None,
    max_it: int | None,
    spline_calibration: dict | None,
    camera_calibration: dict | None,
    vectorfit_parameters: dict | None = None,
    phasor_calibration: dict | None = None,
) -> dict:
    """Build the "Generated by"/schedule metadata dict written by ``fit``:
    step ``"Fit 3D spline"`` for a 3D spline calibration, ``"Fit 3D
    phasor"`` for a phasor fit with a calibration (both fits yield z),
    else ``"Fit 2D"``."""
    spline_3d = (
        fitting_method.startswith("spline")
        and spline_calibration.get("model") != "spline-2d"
    )
    if spline_3d:
        step = "Fit 3D spline"
    elif fitting_method == "phasor" and phasor_calibration is not None:
        step = "Fit 3D phasor"
    else:
        step = "Fit 2D"
    localize_info = {
        **lib.step_info(step),
        "Fit method": fitting_method,
        # not "Box Size", which marks the identification entry
        "Fit box size": int(box),
    }
    # Record the schedule the fit actually ran with, per method - each
    # backend has its own defaults, and "None" in the caller means "yours".
    if gauss_flags is not None:
        tolerance, max_iterations = gauss_schedule(
            gauss_flags["mle"], gauss_flags["use_gpu"], eps, max_it
        )
        localize_info["Convergence criterion"] = tolerance
        localize_info["Max iterations"] = max_iterations
    if fitting_method.startswith("spline"):
        localize_info["Spline calibration model"] = spline_calibration.get(
            "model"
        )
        localize_info["Spline calibration path"] = spline_calibration.get(
            "Path", "N/A"
        )
        # the lateral corrections the calibration carries, which the fit
        # applies (see ``_locs_from_fits_spline``)
        own = lib.describe_lateral_transforms(spline_calibration)
        if own:
            localize_info["Lateral corrections applied"] = own
        on_gpu = fitting_method.endswith("-gpu")
        localize_info["Spline fit device"] = "GPU" if on_gpu else "CPU"
        localize_info["Spline CRLB device"] = (
            "GPU" if precision.CUDA_AVAILABLE else "CPU"
        )
        localize_info.update(
            _spline_schedule_info(spline_calibration, None, eps, max_it)
        )
    if fitting_method.startswith("vectorfit"):
        localize_info["Convergence criterion"] = (
            vectorfit.TOLERANCE if eps is None else eps
        )
        localize_info["Max iterations"] = (
            vectorfit.MAX_ITERATIONS if max_it is None else max_it
        )
        # only the settings that apply (e.g. not the manual aberrations
        # when they are estimated)
        for key, value in vectorfit.applicable_parameters(
            vectorfit_parameters
        ).items():
            localize_info[f"VectorFit {key}"] = value
        localize_info["VectorFit device"] = (
            vectorfit.GPU_DEVICE if fitting_method.endswith("-gpu") else "cpu"
        )
    if fitting_method == "phasor":
        localize_info.update(_phasor_info(phasor_calibration))
    localize_info.update(camera_calibration_info(camera_calibration))
    return localize_info


#: How the phasor fit's ``lpx``/``lpy`` (and ``lpz``) come about, as its
#: metadata records it: the published method gives no precision.
PHASOR_PRECISION_NOTE = (
    "Error propagation of the pixel noise through the phasor estimator "
    "(Picasso's estimate, not part of the published phasor method; not a "
    "Cramer-Rao bound)"
)


def _phasor_info(calibration: dict | None) -> dict:
    """The metadata entries of a phasor fit: how its precision and
    photometry are obtained and, with a calibration, the calibration
    (under keys of its own, so that its frame bounds and frame count do
    not read as those of the localizations)."""
    info = {
        "Localization precision": PHASOR_PRECISION_NOTE,
        "Photometry": (
            "Aperture photometry: signal within box // 2 pixels of the "
            "center pixel; background per pixel = "
            f"{round(100 * phasor.BACKGROUND_PERCENTILE)}th percentile of the "
            f"ring out to box // 2 + {phasor.RING_WIDTH} pixels"
        ),
    }
    if calibration is None:
        return info
    info["Calibration path"] = calibration.get("Path", "N/A")
    for key in (
        zfit._PHASOR_X,
        zfit._PHASOR_Y,
        zfit._PHASOR_Z_RANGE,
        "Magnification factor",
    ):
        info[key] = calibration[key]
    # the lateral corrections the calibration carries, which the fit
    # applies (see ``_locs_from_fits_phasor``)
    own = lib.describe_lateral_transforms(calibration)
    if own:
        info["Lateral corrections applied"] = own
    return info


def _spline_schedule_info(
    calibration: dict,
    n_z_starts: int | None,
    tolerance: float | None,
    max_iterations: int | None,
) -> dict:
    """Metadata keys of the schedule a spline fit ran with: what the fit
    actually used, not what was requested, as the schedule depends on
    whether the axial multi-start ran (see ``_prepare_splinefit_args``).
    Identical on both devices - they share ``_run_splinefit``."""
    if n_z_starts is None:
        n_z_starts = _default_n_z_starts(calibration)
    _, apply_seeds = _spline_z_seeds(calibration, n_z_starts)
    tolerance, max_iterations = _spline_schedule(
        apply_seeds, tolerance, max_iterations
    )
    return {
        "Convergence criterion": tolerance,
        "Max iterations": max_iterations,
        "Axial seeds": n_z_starts if apply_seeds else 1,
    }


# Per-method convergence schedules. Each backend's own defaults, kept here so
# the resolved values reach both the fit and the saved metadata, and so that
# rerouting a method to a new backend cannot silently change where it stops.
#: Tokens a Gaussian fit code may carry after ``gausslq``/``gaussmle``.
_GAUSS_TOKENS = frozenset({"spherical", "rotated", "gpu"})


def parse_gauss_code(fitting_method: str) -> dict | None:
    """Flags of a Gaussian fit code, or None if it is not one.

    The grammar is ``gauss{lq,mle}[-spherical|-rotated][-gpu]``.

    Parameters
    ----------
    fitting_method : str
        The fit code to parse, e.g. ``"gaussmle-spherical-gpu"``.

    Returns
    -------
    flags : dict or None
        ``{"mle", "spherical", "rotated", "use_gpu"}``, all bool. None for
        anything that is not a valid Gaussian code, so callers can use this as
        both the parser and the validator.
    """
    tokens = fitting_method.split("-")
    if tokens[0] not in ("gausslq", "gaussmle"):
        return None
    if len(set(tokens[1:])) != len(tokens[1:]):
        return None  # a repeated token, e.g. "gausslq-gpu-gpu"
    flags = {
        "mle": tokens[0] == "gaussmle",
        "spherical": False,
        "rotated": False,
        "use_gpu": False,
    }
    for token in tokens[1:]:
        if token not in _GAUSS_TOKENS:
            return None
        if token == "spherical":
            flags["spherical"] = True
        elif token == "rotated":
            flags["rotated"] = True
        else:  # "gpu"
            flags["use_gpu"] = True
    if flags["spherical"] and flags["rotated"]:
        return None
    return flags


def gauss_fit_methods() -> list[str]:
    """Every Gaussian fit code :func:`parse_gauss_code` accepts.

    Returns
    -------
    codes : list of str
        Generated from the grammar rather than listed by hand, so a code
        cannot be offered somewhere and rejected here.
    """
    codes = []
    for estimator in ("gausslq", "gaussmle"):
        for shape in ("", "-spherical", "-rotated"):
            for device in ("", "-gpu"):
                code = f"{estimator}{shape}{device}"
                if parse_gauss_code(code) is not None:
                    codes.append(code)
    return codes


#: Every ``fit`` method. Generated for the Gaussians (see
#: :func:`gauss_fit_methods`) and listed for the rest, which have no grammar.
FIT_METHODS = tuple(
    gauss_fit_methods()
    + [
        "spline",
        "spline-mle",
        "spline-gpu",
        "spline-mle-gpu",
        "avg",
        "vectorfit",
        "vectorfit-gpu",
        "phasor",
    ]
)

#: Short names of the fitting methods, as ``picasso localize
#: --fit-method`` takes them, mapped to the fitting method (one of
#: ``FIT_METHODS``). The names ending in "-3d" ask for an astigmatic 3D
#: fit: the 2D Gaussian fit followed by ``zfit.zfit`` with a z
#: calibration (see ``resolve_fit_method``); for "phasor-3d", the phasor
#: fit with an astigmatic phasor calibration, from which the fit takes z
#: itself (see ``zfit.calibrate_z_phasor``).
FIT_METHOD_ALIASES = {
    "mle": "gaussmle",
    "mle-gpu": "gaussmle-gpu",
    "mle-spherical": "gaussmle-spherical",
    "mle-spherical-gpu": "gaussmle-spherical-gpu",
    "mle-rotated": "gaussmle-rotated",
    "mle-rotated-gpu": "gaussmle-rotated-gpu",
    "lq": "gausslq",
    "lq-spherical": "gausslq-spherical",
    "lq-spherical-gpu": "gausslq-spherical-gpu",
    "lq-rotated": "gausslq-rotated",
    "lq-rotated-gpu": "gausslq-rotated-gpu",
    "lq-gpu": "gausslq-gpu",
    "lq-3d": "gausslq",
    "lq-gpu-3d": "gausslq-gpu",
    "mle-3d": "gaussmle",
    "spline": "spline",
    "spline-mle": "spline-mle",
    "spline-gpu": "spline-gpu",
    "spline-mle-gpu": "spline-mle-gpu",
    "avg": "avg",
    "vectorfit": "vectorfit",
    "vectorfit-gpu": "vectorfit-gpu",
    "phasor": "phasor",
    "phasor-3d": "phasor",
}


def resolve_fit_method(name: str) -> tuple[str, bool]:
    """Return the fitting method that a short name stands for.

    Parameters
    ----------
    name : str
        Short name of the fitting method, one of
        ``FIT_METHOD_ALIASES`` (as ``picasso localize --fit-method``
        takes it), e.g., "mle", "lq-gpu-3d" or "spline".

    Returns
    -------
    fitting_method : str
        The fitting method, one of ``FIT_METHODS``, as ``fit`` and
        ``localize`` take it.
    astigmatic_3d : bool
        Whether the name asks for an astigmatic 3D fit (the names ending
        in "-3d"): the 2D Gaussian fit is followed by ``zfit.zfit`` with
        a z calibration, and the phasor fit ("phasor-3d") takes z from
        an astigmatic phasor calibration itself. Spline fits find z
        themselves and are not included.

    Raises
    ------
    ValueError
        If ``name`` is not a short name of a fitting method.
    """
    try:
        fitting_method = FIT_METHOD_ALIASES[name]
    except KeyError:
        raise ValueError(
            f"Unknown fitting method {name!r}; choose one of "
            f"{', '.join(FIT_METHOD_ALIASES)}."
        ) from None
    return fitting_method, name.endswith("-3d")


_GAUSS_SCHEDULES = {
    # (mle, use_gpu) -> (tolerance, max_iterations)
    #
    # On the CPU each estimator gets a schedule that converges it properly;
    # for least squares that is the historical MINPACK schedule, kept in
    # ``gaussfit`` as ``*_LSQ_CPU``. On the GPU both keep Gpufit's, which is
    # looser - deliberate rather than ideal, since it is what every "-gpu"
    # code has always meant and changing it would silently move existing
    # results. These are only *defaults*: pass ``eps``/``max_it``, or use the
    # Localize parameters dialog, to change them.
    (False, False): (
        gaussfit.TOLERANCE_LSQ_CPU,
        gaussfit.MAX_ITERATIONS_LSQ_CPU,
    ),
    (True, False): (1e-5, 100),
    (False, True): (gaussfit_cuda.TOLERANCE, gaussfit_cuda.MAX_ITERATIONS),
    (True, True): (gaussfit_cuda.TOLERANCE, gaussfit_cuda.MAX_ITERATIONS),
}


def gauss_schedule(
    mle: bool,
    use_gpu: bool,
    tolerance: float | None = None,
    max_iterations: int | None = None,
) -> tuple:
    """The convergence schedule a Gaussian fit uses, explicit values winning.

    Parameters
    ----------
    mle : bool
        Whether the fit uses the maximum-likelihood estimator.
    use_gpu : bool
        Whether the fit runs on the GPU.
    tolerance : float, optional
        Relative convergence tolerance. ``None`` (the default) picks the
        default of the method, which differs by estimator and device - see
        :data:`_GAUSS_SCHEDULES`.
    max_iterations : int, optional
        Iteration cap. ``None`` as for ``tolerance``.

    Returns
    -------
    tolerance : float
    max_iterations : int
    """
    default = _GAUSS_SCHEDULES[(bool(mle), bool(use_gpu))]
    if tolerance is None:
        tolerance = default[0]
    if max_iterations is None:
        max_iterations = default[1]
    return float(tolerance), int(max_iterations)


def _gauss_model(rotated: bool, spherical: bool) -> int:
    """The :mod:`picasso.fitting.gaussfit` model of a method's flags."""
    if spherical:
        return gaussfit.SPHERICAL
    if rotated:
        return gaussfit.ROTATED
    return gaussfit.ELLIPTIC


def _gauss_photons(
    parameters: lib.FloatArray2D, spherical: bool
) -> lib.FloatArray2D:
    """The fitted parameters of ``fit_spots_gauss`` with the peak height
    converted to total photons (in place); those of the isotropic
    models, ``[amplitude, x, y, s, bg]``, expanded to the elliptical
    layout with ``sx == sy``."""
    if spherical:
        # Expand to the standard elliptical layout with sx == sy so the
        # rest of the pipeline (CRLB, column building) is unchanged.
        s = parameters[:, 3]
        expanded = np.empty((len(parameters), 6), dtype=parameters.dtype)
        expanded[:, 0] = parameters[:, 0]
        expanded[:, 1] = parameters[:, 1]
        expanded[:, 2] = parameters[:, 2]
        expanded[:, 3] = s
        expanded[:, 4] = s
        expanded[:, 5] = parameters[:, 4]
        expanded[:, 0] *= 2.0 * np.pi * s * s
        return expanded
    # The models fit a peak height; convert to total photons.
    parameters[:, 0] *= 2.0 * np.pi * parameters[:, 3] * parameters[:, 4]
    return parameters


def fit_spots_gauss(
    spots: lib.FloatArray3D,
    *,
    rotated: bool = False,
    mle: bool = False,
    spherical: bool = False,
    use_gpu: bool = False,
    return_stats: bool = False,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    progress: lib.Progress | Literal["console"] | None = None,
    variance: lib.FloatArray3D | None = None,
    parallel: bool = True,
    abort_callback: Callable[[], bool] | None = None,
) -> (
    lib.FloatArray2D
    | tuple[
        lib.FloatArray2D,
        lib.FloatArray1D | None,
        lib.FloatArray1D,
        lib.FloatArray1D | None,
    ]
    | None
):
    """Fit spots with a 2D Gaussian on the CPU or the GPU.

    The one entry point for every Gaussian method Picasso offers. Both devices
    run the identical Levenberg-Marquardt algorithm
    (:mod:`picasso.fitting.gaussfit` and ``gaussfit_cuda``), so ``use_gpu``
    only affects speed - the arrangement :func:`fit_spots_spline` already uses
    for the spline models.

    Since v1.0.0: only ``spots`` is accepted positionally.

    Parameters
    ----------
    spots : lib.FloatArray3D
        ``(n_spots, box, box)`` photon counts.
    rotated : bool, optional
        Fit a rotated elliptical Gaussian, whose seventh parameter is the
        rotation angle in radians. Cannot be combined with ``spherical``.
    mle : bool, optional
        Use the Poisson maximum-likelihood estimator instead of least squares.
    spherical : bool, optional
        Fit a single shared width. The returned parameters still use the
        elliptical layout with ``sx == sy``, so the rest of the pipeline is
        unchanged.
    use_gpu : bool, optional
        Run on a CUDA GPU. Default False.
    return_stats : bool, optional
        Additionally return ``(log_likelihood, iterations, chi_square)``.
    tolerance : float or None, optional
        Convergence criterion. ``None`` uses the method's own schedule, see
        :func:`gauss_schedule`.
    max_iterations : int or None, optional
        Maximum number of iterations per spot. ``None`` uses the method's
        own schedule, see :func:`gauss_schedule`.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports one phase, "Fitting spots", over
        the spots finished: per chunk of 64 spots on the CPU, per launched
        chunk on the GPU. Default is None.
    variance : lib.FloatArray3D, optional
        Per-pixel sCMOS readout variance in photoelectrons squared, laid out
        exactly like ``spots`` (from ``get_spots(..., return_variance=True)``).
        Applies Huang et al.'s noise model to the maximum-likelihood
        estimator; least squares is unaffected by construction. Default is
        None.
    parallel : bool, optional
        If True, the CPU fit runs on a pool of threads (the kernels are
        ``nogil``); if False, in the calling thread. Ignored on the GPU,
        where one launch fits a chunk of spots. Default is True.
    abort_callback : callable or None, optional
        Polled during the fit; returning True stops it and the function
        returns None. Default is None.

    Returns
    -------
    parameters : lib.FloatArray2D
        ``[photons, x, y, sx, sy, bg]``, plus the rotation angle (radians) if
        ``rotated``. Positions are box-local.
    log_likelihood : lib.FloatArray1D or None
        Only if ``return_stats``. None for least squares - each estimator
        reports the goodness of fit that means something for it.
    number_iterations : lib.FloatArray1D
        Only if ``return_stats``. Iterations each spot took.
    chi_square : lib.FloatArray1D or None
        Only if ``return_stats``. The residual sum of squares at the optimum;
        None for maximum likelihood.
    None
        If ``abort_callback`` asked to stop.

    References
    ----------
    Huang, F. et al. Video-rate nanoscopy using sCMOS camera-specific
    single-molecule localization algorithms. Nat Methods 10, 653-658
    (2013).
    https://doi.org/10.1038/nmeth.2488
    """
    return _fit_spots_gauss(
        spots,
        rotated=rotated,
        mle=mle,
        spherical=spherical,
        use_gpu=use_gpu,
        return_stats=return_stats,
        tolerance=tolerance,
        max_iterations=max_iterations,
        progress=progress,
        variance=variance,
        parallel=parallel,
        abort_callback=abort_callback,
    )


def _fit_spots_gauss(
    spots: lib.FloatArray3D,
    *,
    rotated: bool = False,
    mle: bool = False,
    spherical: bool = False,
    use_gpu: bool = False,
    return_stats: bool = False,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    progress: lib.Progress | Literal["console"] | None = None,
    variance: lib.FloatArray3D | None = None,
    parallel: bool = True,
    abort_callback: Callable[[], bool] | None = None,
    seed_offsets: np.ndarray | None = None,
):
    """:func:`fit_spots_gauss`, seeding each spot ``seed_offsets``
    (``(n_spots, 2)`` whole pixels, x and y) away from the box center if
    given: the spots of boxes that :func:`fit` shifted inward to keep them
    inside the frame (see ``IdentificationParameters.edge_spots``)."""
    if rotated and spherical:
        raise ValueError("'rotated' and 'spherical' are mutually exclusive.")
    if use_gpu and not CUDA_AVAILABLE:
        raise ImportError(
            "GPU fitting was requested but no CUDA-capable GPU is available."
        )
    model = _gauss_model(rotated, spherical)
    tolerance, max_iterations = gauss_schedule(
        mle, use_gpu, tolerance, max_iterations
    )
    if mle:
        spots = _clip_for_mle(spots, variance)
    size = spots.shape[1]
    initial_parameters = seeds.initial_parameters_gauss(
        _seed_spots(spots, variance) if mle else spots,
        size,
        rotated=rotated,
        spherical=spherical,
        offsets=seed_offsets,
    ).astype(np.float64)

    kwargs = dict(
        mle=mle,
        tolerance=tolerance,
        max_iterations=max_iterations,
        variance=variance,
    )
    with lib.tracked_progress(progress, "Fitting spots", "spot") as progress:
        if use_gpu:
            # starts and ends its own "Fitting spots" phase; stops between
            # chunks when aborted, leaving the remaining spots unfitted
            result = gaussfit_cuda.fit_spots(
                model,
                spots,
                initial_parameters,
                progress=progress,
                abort_callback=abort_callback,
                **kwargs,
            )
            if callable(abort_callback) and abort_callback():
                return None
        elif not parallel or len(spots) == 0:
            # starts and ends its own "Fitting spots" phase
            result = gaussfit.fit_spots(
                model,
                spots,
                initial_parameters,
                progress=progress,
                abort_callback=abort_callback,
                **kwargs,
            )
            if result is None:
                return None
        else:
            n_spots = len(spots)
            lib.start_phase(progress, "Fitting spots", n_spots, unit="spot")
            job = gaussfit.fit_spots_async(
                model, spots, initial_parameters, **kwargs
            )
            if not _await_async_fit(job, n_spots, progress, abort_callback):
                return None
            result = job.results()
    parameters, chi_squares, _states, number_iterations = result
    parameters = _gauss_photons(parameters.astype(np.float32), spherical)
    chi_squares = chi_squares.astype(np.float32)

    if return_stats:
        # The MLE chi-square equals twice the negative Poisson
        # log-likelihood, so -0.5 * chi_square reproduces the CPU MLE
        # fit's log_likelihood (both Stirling-approximated). For least
        # squares the chi-square is the plain residual sum of squares -
        # not a likelihood, since least squares assumes no noise model -
        # and is reported as such, as this fit's goodness-of-fit metric.
        log_likelihood = -0.5 * chi_squares if mle else None
        chi_square = None if mle else chi_squares
        return parameters, log_likelihood, number_iterations, chi_square
    return parameters


def fit_spots_gauss_gpu(
    spots: lib.FloatArray3D,
    rotated: bool = False,
    mle: bool = False,
    spherical: bool = False,
    return_stats: bool = False,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    variance: lib.FloatArray3D | None = None,
) -> (
    lib.FloatArray2D
    | tuple[
        lib.FloatArray2D,
        lib.FloatArray1D | None,
        lib.FloatArray1D,
        lib.FloatArray1D | None,
    ]
):
    """Fit spots with a 2D Gaussian on the GPU.

    Thin wrapper over :func:`fit_spots_gauss` with ``use_gpu=True``, kept
    because it is the established public name.

    Parameters
    ----------
    spots : lib.FloatArray3D
        ``(n_spots, box, box)`` photon counts.
    rotated : bool, optional
        Fit a rotated elliptical Gaussian. Default False.
    mle : bool, optional
        Use the Poisson maximum-likelihood estimator instead of least
        squares. Default False.
    spherical : bool, optional
        Fit a single shared width. Default False.
    return_stats : bool, optional
        Additionally return ``(log_likelihood, iterations, chi_square)``.
        Default False.
    tolerance : float or None, optional
        Convergence criterion, as in :func:`fit_spots_gauss`.
    max_iterations : int or None, optional
        Maximum number of iterations per spot, as in
        :func:`fit_spots_gauss`.
    variance : lib.FloatArray3D, optional
        Per-pixel sCMOS readout variance in photoelectrons squared, as in
        :func:`fit_spots_gauss`. Default is None.

    Returns
    -------
    parameters : lib.FloatArray2D
        As in :func:`fit_spots_gauss`.
    log_likelihood : lib.FloatArray1D or None
        Only if ``return_stats``, as in :func:`fit_spots_gauss`.
    number_iterations : lib.FloatArray1D
        Only if ``return_stats``, as in :func:`fit_spots_gauss`.
    chi_square : lib.FloatArray1D or None
        Only if ``return_stats``, as in :func:`fit_spots_gauss`.
    """
    return fit_spots_gauss(
        spots,
        rotated=rotated,
        mle=mle,
        spherical=spherical,
        use_gpu=True,
        return_stats=return_stats,
        tolerance=tolerance,
        max_iterations=max_iterations,
        variance=variance,
    )


#: Columns of fitted localizations that the fit produces in camera
#: pixels (box coordinates) and that the ``locs_from_fits_*`` builders
#: convert to nm with the camera pixel size.
_PIXEL_LENGTH_COLUMNS = (
    "x",
    "y",
    "sx",
    "sy",
    "lpx",
    "lpy",
    "sx_unc",
    "sy_unc",
)


def _lengths_to_nm(columns: dict, pixelsize: float) -> dict:
    """Convert the lateral lengths of fitted localization ``columns``
    (``_PIXEL_LENGTH_COLUMNS``, camera pixels) to nm in place and
    return the dict. ``z`` and ``lpz`` are in nm already."""
    pixelsize = float(pixelsize)
    if not np.isfinite(pixelsize) or pixelsize <= 0:
        raise ValueError(
            f"The camera pixel size must be positive, got {pixelsize} nm."
        )
    for name in _PIXEL_LENGTH_COLUMNS:
        if name in columns:
            values = np.asarray(columns[name])
            columns[name] = (values.astype(np.float64) * pixelsize).astype(
                np.float32
            )
    return columns


def locs_from_fits_gauss(
    identifications: pd.DataFrame,
    theta: lib.FloatArray2D,
    *,
    box: int,
    em: bool,
    mle: bool = False,
    log_likelihood: lib.FloatArray1D | None = None,
    iterations: lib.FloatArray1D | None = None,
    spherical: bool = False,
    chi_square: lib.FloatArray1D | None = None,
    variance: lib.FloatArray3D | None = None,
    spots: lib.FloatArray3D | None = None,
    pixelsize: float,
) -> pd.DataFrame:
    """Convert the fit results from a Gaussian fit into a data frame of
    localizations.

    Backend-agnostic: ``picasso.fitting.gaussfit`` (CPU) and
    ``picasso.fitting.gaussfit_cuda`` (GPU) return the same ``theta``
    layout, so both are converted here.

    Since v1.0.0: only ``identifications`` and ``theta`` are accepted
    positionally.

    Parameters
    ----------
    identifications : pd.DataFrame
        Data frame containing the identifications of the spots,
        including frame numbers, x and y coordinates, and net gradient.
    theta : lib.FloatArray2D
        A 2D array with the optimized parameters for each spot, where
        each row corresponds to a spot and the columns are the
        parameters in the following order: [photons, x, y, sx, sy, bg]
        or, for the rotated elliptical Gaussian,
        [photons, x, y, sx, sy, bg, angle (radians)]. In the latter
        case, the resulting data frame contains the column ``angle``
        (in degrees).
    box : int
        The size of the box used for localization, which is used to
        calculate the offsets for the x and y coordinates.
    em : bool
        Whether EMCCD was used for the localization.
    mle : bool, optional
        Whether ``theta`` came from the maximum-likelihood
        estimator. If True, the localization precisions ``lpx`` / ``lpy``
        and the per-parameter uncertainties (``photons_unc``, ``bg_unc``,
        ``sx_unc``, ``sy_unc`` and, for the rotated model, ``angle_unc``)
        are the Poisson Cramer-Rao bound from the Fisher information of
        the fitted Gaussian model (:func:`precision._gauss_crlb`), matching
        the CPU MLE fit output. If False (least squares), ``lpx`` / ``lpy`` use
        the Mortensen et al. closed form and no per-parameter
        uncertainties are added. Default is False.
    log_likelihood : lib.FloatArray1D, optional
        The per-spot Poisson log-likelihood (from an MLE fit). If
        provided together with ``iterations``, the ``log_likelihood``
        and ``iterations`` columns are added, matching the CPU MLE fit
        output. Default is None.
    iterations : lib.FloatArray1D, optional
        The number of iterations taken to converge for each spot.
        Default is None.
    spherical : bool, optional
        If True, the fit was a spherical (isotropic) Gaussian, so
        ``sx == sy`` and the ellipticity is always 0. The
        ``ellipticity`` column is then omitted as it carries no
        information. Default is False.
    chi_square : lib.FloatArray1D, optional
        The per-spot residual sum of squares at the fit optimum (from a
        least-squares fit). If provided, the ``chi_square`` column is
        added. It is the least-squares counterpart of the MLE fits'
        ``log_likelihood``: a goodness-of-fit measure in photons squared,
        so it scales with the spot brightness and the box size and is
        only comparable between fits of the same box size;
        ``reduced_chi_square`` is its normalized form. Default is None.
    variance : lib.FloatArray3D, optional
        Per-pixel sCMOS readout variance in photoelectrons squared, laid out
        exactly like the fitted spots. It enters the Cramer-Rao bound of an
        MLE fit pixel by pixel, and the Mortensen closed form of a
        least-squares fit as its mean over the box. Default is None.
    spots : np.ndarray, optional
        The spots that were fitted, in photons. With ``log_likelihood`` or
        ``chi_square`` they add the ``reduced_chi_square`` column, the
        goodness of fit normalized for the box size and the photon counts
        (see :func:`reduced_chi_square`). Default is None.
    pixelsize : float
        Camera pixel size in nm. The fit works in camera pixels; the
        positions, widths and precisions are converted to nm with it.

    Returns
    -------
    locs : pd.DataFrame
        Data frame containing the localized spots, with every length in
        nm.

    References
    ----------
    Mortensen, K. I., Churchman, L. S., Spudich, J. A. & Flyvbjerg, H.
    Optimized localization analysis for single-molecule tracking and
    super-resolution microscopy. Nat Methods 7, 377-381 (2010).
    https://doi.org/10.1038/nmeth.1447
    """
    box_offset = int(box / 2)
    rotated = theta.shape[1] == 7
    x = theta[:, 1] + identifications["x"] - box_offset
    y = theta[:, 2] + identifications["y"] - box_offset
    if mle:
        # Poisson Cramer-Rao bound from the Fisher information of the
        # point-sampled Gaussian model the fitters optimize. Columns of
        # ``crlb`` follow ``theta``: [photons, x, y, sx, sy, bg, (angle)].
        crlb = precision._gauss_crlb(
            theta, box, em, rotated=rotated, variance=variance
        )
        with np.errstate(invalid="ignore"):
            lpx = np.sqrt(crlb[:, 1])
            lpy = np.sqrt(crlb[:, 2])
    else:
        # The closed form has no per-pixel notion, so the readout noise enters
        # as its mean over the box; see precision.localization_precision.
        readout = _mean_readout_variance(variance)
        lpx = precision.localization_precision(
            theta[:, 0],
            theta[:, 3],
            theta[:, 4],
            theta[:, 5],
            em=em,
            readout_variance=readout,
        )
        lpy = precision.localization_precision(
            theta[:, 0],
            theta[:, 4],
            theta[:, 3],
            theta[:, 5],
            em=em,
            readout_variance=readout,
        )
    columns = {
        "frame": identifications["frame"].astype(np.uint32),
        "x": x.astype(np.float32),
        "y": y.astype(np.float32),
        "photons": theta[:, 0].astype(np.float32),
        "sx": theta[:, 3].astype(np.float32),
        "sy": theta[:, 4].astype(np.float32),
        "bg": theta[:, 5].astype(np.float32),
        "lpx": lpx.astype(np.float32),
        "lpy": lpy.astype(np.float32),
    }
    if not spherical:
        # For a spherical (isotropic) Gaussian sx == sy, so the
        # ellipticity is always 0 and carries no information.
        a = np.maximum(theta[:, 3], theta[:, 4])
        b = np.minimum(theta[:, 3], theta[:, 4])
        ellipticity = (a - b) / a
        columns["ellipticity"] = ellipticity.astype(np.float32)
    columns.update(lib.net_gradient_column(identifications))
    if rotated:  # rotated elliptical Gaussian
        # Normalize to [-90, 90) as the ellipse repeats every half turn.
        angle = -np.rad2deg(theta[:, 6])
        angle = np.mod(angle + 90.0, 180.0) - 90.0
        columns["angle"] = angle.astype(np.float32)
    if mle:
        with np.errstate(invalid="ignore"):
            columns["photons_unc"] = np.sqrt(crlb[:, 0]).astype(np.float32)
            columns["bg_unc"] = np.sqrt(crlb[:, 5]).astype(np.float32)
            columns["sx_unc"] = np.sqrt(crlb[:, 3]).astype(np.float32)
            columns["sy_unc"] = np.sqrt(crlb[:, 4]).astype(np.float32)
            if rotated:
                columns["angle_unc"] = np.rad2deg(np.sqrt(crlb[:, 6])).astype(
                    np.float32
                )
    columns.update(
        _fit_statistic_columns(
            spots,
            # a spherical fit's theta repeats its single width as sx and sy
            theta.shape[1] - 1 if spherical else theta.shape[1],
            em,
            log_likelihood,
            iterations,
            chi_square,
            variance,
        )
    )
    locs = pd.DataFrame(_lengths_to_nm(columns, pixelsize))
    if "n_id" in identifications.columns:
        # The cross-channel link index. Carried through and sorted on, as
        # the spline path does - a multichannel fit needs every channel's
        # localizations in the same order to pair them up.
        locs["n_id"] = np.asarray(identifications["n_id"]).astype(np.uint32)
        locs.sort_values(by="n_id", kind="quicksort", inplace=True)
    else:
        locs.sort_values(by="frame", kind="quicksort", inplace=True)
    return locs


def _fit2d_gauss(
    spots: lib.FloatArray3D,
    identifications: pd.DataFrame,
    box: int,
    em: bool,
    rotated: bool = False,
    mle: bool = False,
    spherical: bool = False,
    use_gpu: bool = False,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    progress: lib.Progress | None = None,
    variance: lib.FloatArray3D | None = None,
    parallel: bool = True,
    abort_callback: Callable[[], bool] | None = None,
    *,
    pixelsize: float,
    box_offsets: np.ndarray | None = None,
) -> pd.DataFrame | None:
    """Fit 2D Gaussians with least squares or, if ``mle``, maximum
    likelihood, on the CPU or the GPU. If ``rotated``, a rotated elliptical
    Gaussian is fitted and the resulting localizations contain the fitted
    rotation angle (in degrees) in the column ``angle``. If ``spherical``, an
    isotropic Gaussian with a single width is fitted and the resulting ``sx``
    and ``sy`` columns are identical. ``pixelsize`` (nm) converts the result
    to nm. ``progress`` (a normalized tracker, or None) gets the "Fitting
    spots" phase. See ``fit`` for more details. ``box_offsets``
    (``(n_spots, 2)`` whole pixels, x and y) are the offsets of the spots
    from the centers of boxes that ``fit`` shifted to keep them inside the
    frame: the fit starts there, and ``identifications`` hold the box
    centers, so the positions need no further correction.

    Returns None if ``abort_callback`` asked to stop."""
    result = _fit_spots_gauss(
        spots,
        rotated=rotated,
        mle=mle,
        spherical=spherical,
        use_gpu=use_gpu,
        return_stats=True,
        tolerance=tolerance,
        max_iterations=max_iterations,
        progress=progress,
        variance=variance,
        parallel=parallel,
        abort_callback=abort_callback,
        seed_offsets=box_offsets,
    )
    if result is None:
        return None
    theta, log_likelihood, iterations, chi_square = result
    locs = locs_from_fits_gauss(
        identifications,
        theta,
        box=box,
        em=em,
        mle=mle,
        log_likelihood=log_likelihood,
        iterations=iterations,
        spherical=spherical,
        chi_square=chi_square,
        variance=variance,
        spots=spots,
        pixelsize=pixelsize,
    )
    return locs


# ----------------------------------------------------------------------
# Multichannel (joint) spherical Gaussian fitting
#
# Several registered channels are fitted at once with one shared position and
# width, the globLoc arrangement (Li et al., Nat. Commun. 13, 3133, 2022) the
# spline models already use. The channel registration comes from a standalone
# calibration (see ``picasso.registration``) rather than a PSF calibration, so
# this needs no measured PSF - only where each channel sits.
# ----------------------------------------------------------------------


def fit_spots_gauss_multichannel(
    spots: np.ndarray,
    *,
    residuals: np.ndarray,
    jacobians: np.ndarray,
    mle: bool = False,
    link_photons: bool = True,
    use_gpu: bool | None = None,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    parallel: bool = True,
    progress: lib.Progress | Literal["console"] | None = None,
    abort_callback: Callable[[], bool] | None = None,
    variance: np.ndarray | None = None,
    return_stats: bool = False,
) -> np.ndarray | tuple | None:
    """Jointly fit registered channels with a spherical Gaussian.

    The Gaussian counterpart of :func:`fit_spots_spline`, and arranged the same
    way: the channel-major reshape, the seeds and the convergence schedule are
    computed once *here*, above the device dispatch, so the CPU and GPU
    backends are guaranteed to see byte-identical inputs and a comparison
    between them tests the algebra rather than two translation layers.

    Since v1.0.0: only ``spots`` is accepted positionally.

    Parameters
    ----------
    spots : np.ndarray
        ``(n_spots, box, box, n_channels)`` photon counts, as
        :func:`get_spots_multichannel` returns them.
    residuals, jacobians : np.ndarray
        The channel geometry from the same call: ``(n_spots, n_channels, 2)``
        sub-pixel ROI offsets and ``(n_spots, n_channels, 4)`` local Jacobians.
    mle : bool, optional
        Poisson maximum likelihood instead of least squares.
    link_photons : bool, optional
        Share one amplitude and background across the channels. This assumes
        every channel collects the same number of photons - see
        :func:`fit_gauss_multichannel`.
    use_gpu : bool or None, optional
        None uses a CUDA GPU when one is available.
    tolerance : float or None, optional
        Convergence criterion. None uses the method's own, see
        :func:`gauss_schedule`.
    max_iterations : int or None, optional
        Maximum number of iterations per spot. None uses the method's own,
        see :func:`gauss_schedule`.
    parallel : bool, optional
        Run the CPU kernels on a thread pool (they are ``nogil``). Ignored on
        the GPU, where one launch fits every spot.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports one phase, "Fitting spots", over
        the spots finished: per spot on the CPU, per chunk on the GPU.
        Default is None.
    abort_callback : callable, optional
        Polled during the fit; returning True stops it.
    variance : np.ndarray, optional
        Per-pixel sCMOS readout variance in photoelectrons squared, laid out
        like ``spots``. None fits the plain Poisson model.
    return_stats : bool, optional
        Also return ``(log_likelihood, iterations, chi_square)``.

    Returns
    -------
    theta : np.ndarray
        ``[amplitude, x, y, sigma, bg]`` (linked) or
        ``[x, y, sigma, N_0.., bg_0..]`` (decoupled). The amplitude is a peak
        height; :func:`locs_from_fits_gauss_multichannel` converts it.
    log_likelihood, iterations, chi_square
        Only if ``return_stats``. ``log_likelihood`` is None for least squares
        and ``chi_square`` is None for maximum likelihood - each estimator
        reports the goodness of fit that means something for it.
    None
        If ``abort_callback`` asked to stop.
    """
    n_channels = spots.shape[-1] if spots.ndim == 4 else 1
    spots = precision._spline_channel_major(np.asarray(spots), n_channels)
    variance = precision._crlb_variance_channel_major(variance, n_channels)
    box = spots.shape[2]
    kind = (
        gaussfit.MULTI_KIND_SHARED
        if link_photons
        else gaussfit.MULTI_KIND_DECOUPLED
    )
    use_gpu = _spline_use_gpu(use_gpu)
    tolerance, max_iterations = gauss_schedule(
        mle, use_gpu, tolerance, max_iterations
    )
    if mle:
        spots = _clip_for_mle(spots, variance)
    initial_parameters = seeds.initial_parameters_gauss_multichannel(
        _seed_spots(spots, variance) if mle else spots,
        box,
        link_photons=link_photons,
    ).astype(np.float64)

    with lib.tracked_progress(progress, "Fitting spots", "spot") as progress:
        if use_gpu:
            # starts and ends its own "Fitting spots" phase
            result = gaussfit_cuda.fit_spots_multichannel(
                kind,
                spots,
                jacobians,
                residuals,
                initial_parameters,
                mle=mle,
                tolerance=tolerance,
                max_iterations=max_iterations,
                progress=progress,
                abort_callback=abort_callback,
                variance=variance,
            )
            if result is None:
                return None
        elif not parallel or len(spots) == 0:
            # starts and ends its own "Fitting spots" phase
            result = gaussfit.fit_spots_multichannel(
                kind,
                spots,
                jacobians,
                residuals,
                initial_parameters,
                mle=mle,
                tolerance=tolerance,
                max_iterations=max_iterations,
                progress=progress,
                variance=variance,
                abort_callback=abort_callback,
            )
            if result is None:
                return None
        else:
            n_spots = len(spots)
            lib.start_phase(progress, "Fitting spots", n_spots, unit="spot")
            job = gaussfit.fit_spots_multichannel_async(
                kind,
                spots,
                jacobians,
                residuals,
                initial_parameters,
                mle=mle,
                tolerance=tolerance,
                max_iterations=max_iterations,
                variance=variance,
            )
            if not _await_async_fit(job, n_spots, progress, abort_callback):
                return None
            result = job.results()

    theta, chi_squares, _states, iterations = result
    theta = theta.astype(np.float32)
    if return_stats:
        # As for every other Picasso fit: the maximum-likelihood chi-square is
        # twice the negative Poisson log-likelihood, the least-squares one the
        # residual sum of squares.
        log_likelihood = (
            (-0.5 * chi_squares).astype(np.float32) if mle else None
        )
        chi_square = None if mle else chi_squares.astype(np.float32)
        return theta, log_likelihood, iterations, chi_square
    return theta


def locs_from_fits_gauss_multichannel(
    identifications: pd.DataFrame,
    theta: np.ndarray,
    *,
    box: int,
    em: bool,
    jacobians: np.ndarray,
    residuals: np.ndarray,
    link_photons: bool = True,
    mle: bool = False,
    log_likelihood: lib.FloatArray1D | None = None,
    iterations: lib.FloatArray1D | None = None,
    chi_square: lib.FloatArray1D | None = None,
    variance: np.ndarray | None = None,
    spots: np.ndarray | None = None,
    pixelsize: float,
    progress: lib.Progress | Literal["console"] | None = None,
) -> pd.DataFrame:
    """Localizations from a multichannel spherical Gaussian fit.

    The positions are in the **reference channel's** coordinates, as for the
    multichannel spline fit: the fit solves for one shared position and the
    reference channel's box sits on the detection itself.

    Since v1.0.0: only ``identifications`` and ``theta`` are accepted
    positionally.

    Parameters
    ----------
    identifications : pd.DataFrame
        The detections that were fitted, in the reference channel, with
        ``frame``, ``x``, ``y`` and ``net_gradient`` (the latter is copied
        if present).
    theta : np.ndarray
        Fitted parameters from :func:`fit_spots_gauss_multichannel`, box-local
        and with the amplitude as a peak height.
    box : int
        Box side length (camera pixels), used to place the box-local positions
        back into the frame.
    em : bool
        Whether an EMCCD was used; its excess noise doubles every reported
        variance.
    jacobians, residuals : np.ndarray
        The channel geometry the fit used: ``(n_locs, n_channels, 4)`` local
        Jacobians and ``(n_locs, n_channels, 2)`` sub-pixel ROI offsets. Passed
        on to the Cramer-Rao bound, so the reported precision describes the
        geometry that was actually fitted.
    link_photons : bool, optional
        Which model produced ``theta``. Default False.
    mle : bool, optional
        Whether ``theta`` came from the maximum-likelihood estimator. Selects
        the Poisson Cramer-Rao bound over the least-squares sandwich for the
        reported uncertainties. Default False.
    log_likelihood, iterations, chi_square : optional
        Per-spot fit statistics; each is written to a column of the same name
        when given.
    variance : np.ndarray, optional
        Channel-major per-pixel sCMOS readout variance, for the uncertainties.
    spots : np.ndarray, optional
        The spots that were fitted in all channels, in photons. With
        ``log_likelihood`` or ``chi_square`` they add the
        ``reduced_chi_square`` column, the goodness of fit normalized for the
        box size and the photon counts (see :func:`reduced_chi_square`).
        Default is None.
    pixelsize : float
        Camera pixel size of the reference channel in nm; the positions,
        widths and precisions are converted to nm with it.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports one phase,
        "Computing Gaussian CRLB", over the localizations. Default is
        None.

    Returns
    -------
    locs : pd.DataFrame
        The localizations, sorted by ``frame`` (or by ``n_id`` when the
        identifications carry one). ``photons`` and ``bg`` are the totals
        **across all channels** in both models, so the two are directly
        comparable with each other and with the spline path: the decoupled
        model sums its per-channel counts, and the linked model - which fits
        one amplitude shared *literally* by every channel - multiplies by the
        channel count. The decoupled model additionally reports
        ``photons_ch{c}``, ``bg_ch{c}`` and ``rel_photons_ch{c}`` per channel.
        Widths appear as ``sx`` and ``sy``, both the single fitted sigma; no
        ``ellipticity`` column is written, since a spherical fit constrains it
        to zero and it would carry no information.
    """
    n_channels = jacobians.shape[1]
    box_offset = int(box / 2)
    theta = np.asarray(theta, dtype=np.float64)
    if link_photons:
        x_shift, y_shift, sigma = theta[:, 1], theta[:, 2], theta[:, 3]
        # peak height -> photons, as the single-channel Gaussian fit does
        photons_per_channel = theta[:, 0] * 2.0 * np.pi * sigma * sigma
        photons = n_channels * photons_per_channel
        bg = theta[:, 4]
        crlb_theta = np.column_stack(
            [x_shift, y_shift, sigma, photons_per_channel, bg]
        )
    else:
        x_shift, y_shift, sigma = theta[:, 0], theta[:, 1], theta[:, 2]
        scale = 2.0 * np.pi * sigma * sigma
        photons_ch = theta[:, 3 : 3 + n_channels] * scale[:, None]
        bg_ch = theta[:, 3 + n_channels :]
        photons = photons_ch.sum(axis=1)
        bg = bg_ch.sum(axis=1)
        crlb_theta = np.column_stack(
            [x_shift, y_shift, sigma, photons_ch, bg_ch]
        )

    with lib.tracked_progress(
        progress, "Computing Gaussian CRLB", "loc"
    ) as progress:
        # starts and ends its own "Computing Gaussian CRLB" phase
        crlb = precision._gauss_crlb_multichannel(
            crlb_theta,
            box,
            jacobians,
            residuals,
            mle=mle,
            em=em,
            link_photons=link_photons,
            variance=variance,
            progress=progress,
        )
    # Both models put the shared parameters first and the CRLB comes back in
    # the order it was given, so x, y and sigma are always columns 0, 1, 2.
    with np.errstate(invalid="ignore"):
        lpx = np.sqrt(crlb[:, 0])
        lpy = np.sqrt(crlb[:, 1])

    x = x_shift + identifications["x"] - box_offset
    y = y_shift + identifications["y"] - box_offset
    columns = {
        "frame": identifications["frame"].astype(np.uint32),
        "x": np.asarray(x, dtype=np.float32),
        "y": np.asarray(y, dtype=np.float32),
        "photons": photons.astype(np.float32),
        "sx": sigma.astype(np.float32),
        "sy": sigma.astype(np.float32),
        "bg": bg.astype(np.float32),
        "lpx": lpx.astype(np.float32),
        "lpy": lpy.astype(np.float32),
        **lib.net_gradient_column(identifications),
    }
    if not link_photons:
        with np.errstate(invalid="ignore", divide="ignore"):
            total = photons_ch.sum(axis=1)
            relative = np.where(
                total[:, None] > 0, photons_ch / total[:, None], np.nan
            )
        for c in range(n_channels):
            columns[f"photons_ch{c}"] = photons_ch[:, c].astype(np.float32)
            columns[f"bg_ch{c}"] = bg_ch[:, c].astype(np.float32)
            columns[f"rel_photons_ch{c}"] = relative[:, c].astype(np.float32)
    with np.errstate(invalid="ignore"):
        if link_photons:
            # ``photons`` is n_channels times the fitted per-channel count, so
            # its uncertainty scales with it.
            columns["photons_unc"] = (n_channels * np.sqrt(crlb[:, 3])).astype(
                np.float32
            )
            columns["bg_unc"] = np.sqrt(crlb[:, 4]).astype(np.float32)
        else:
            photon_var = crlb[:, 3 : 3 + n_channels]
            bg_var = crlb[:, 3 + n_channels :]
            # independent per-channel estimates, so their variances add
            columns["photons_unc"] = np.sqrt(
                np.nansum(photon_var, axis=1)
            ).astype(np.float32)
            columns["bg_unc"] = np.sqrt(np.nansum(bg_var, axis=1)).astype(
                np.float32
            )
        sigma_unc = np.sqrt(crlb[:, 2]).astype(np.float32)
    columns["sx_unc"] = sigma_unc
    columns["sy_unc"] = sigma_unc
    columns.update(
        _fit_statistic_columns(
            spots,
            theta.shape[1],
            em,
            log_likelihood,
            iterations,
            chi_square,
            variance,
        )
    )
    locs = pd.DataFrame(_lengths_to_nm(columns, pixelsize))
    if "n_id" in identifications.columns:
        locs["n_id"] = np.asarray(identifications["n_id"]).astype(np.uint32)
        locs.sort_values(by="n_id", kind="quicksort", inplace=True)
    else:
        locs.sort_values(by="frame", kind="quicksort", inplace=True)
    return locs


def _joint_fit_entry(
    step: str,
    fit_method: str,
    camera_infos: list[dict],
    calibration: dict,
    *,
    box: int,
    link_photons: bool | str,
    use_gpu: bool | None,
    tolerance: float | None,
    max_iterations: int | None,
    camera_calibrations: list[dict | None] | None,
    n_z_starts: int | None = None,
    apply_roi_residuals: bool | None = None,
) -> dict:
    """Metadata entry recording a joint fit of several channels (or
    split-FOV regions): the method and the device it ran on, the box, the
    calibration or channel registration (its ``"Path"`` and ``"model"``),
    the schedule the fit ran with (for a spline fit also its axial seeds,
    from ``n_z_starts``, and whether the ROI residuals were applied), the
    sCMOS calibration and the reference channel's camera information.
    The camera information and sCMOS calibrations of all channels are
    listed too if they differ between the channels."""
    use_gpu = _spline_use_gpu(use_gpu)  # the device the fit ran on
    entry = {
        **lib.step_info(step),
        "Fit method": fit_method + ("-gpu" if use_gpu else ""),
        # not "Box Size", which marks the identification entry
        "Fit box size": int(box),
        "Channels": len(calibration.get("channel_transforms") or camera_infos),
        "Link photons": link_photons,
        "Calibration path": calibration.get("Path", "N/A"),
    }
    if calibration.get("model"):
        entry["Calibration model"] = calibration["model"]
    if fit_method.startswith("spline"):
        entry.update(
            _spline_schedule_info(
                calibration, n_z_starts, tolerance, max_iterations
            )
        )
        entry["ROI residuals applied"] = bool(apply_roi_residuals)
    else:
        tolerance, max_iterations = gauss_schedule(
            "mle" in fit_method, use_gpu, tolerance, max_iterations
        )
        entry["Convergence criterion"] = tolerance
        entry["Max iterations"] = max_iterations
    camera_calibrations = camera_calibrations or [None]
    entry.update(camera_calibration_info(camera_calibrations[0]))
    paths = [
        camera_calibration_info(c).get("Camera calibration path")
        for c in camera_calibrations
    ]
    if len(set(paths)) > 1:
        entry["Camera calibration paths per channel"] = paths
    if any(c != camera_infos[0] for c in camera_infos[1:]):
        entry["Camera information per channel"] = [
            dict(c) for c in camera_infos
        ]
    return entry | camera_infos[0]


def _record_regions(
    info: list[dict],
    regions: list,
    reference: int,
    confine_to_reference: bool,
) -> list[dict]:
    """``info`` of a joint fit with the split-FOV regions it fitted
    recorded in its last entry (a new dict, see ``lib.append_metadata``)."""
    info[-1].update(
        {
            "Split FOV": True,
            "Regions": [_normalize_rect(region) for region in regions],
            "Reference region": int(reference),
            "Confined to reference region": bool(confine_to_reference),
        }
    )
    return info


def _fit_entry(info: list[dict]) -> dict:
    """The last entry of ``info`` that records a fit (see ``fit``), i.e.,
    not the one of the lateral corrections applied after it."""
    return next(
        entry
        for entry in reversed(info)
        if entry.get("Step") != "Affine correction"
    )


def fit_gauss_multichannel(
    movies: list,
    info: list[dict] | None = None,
    *,
    camera_infos: list[dict],
    identifications: pd.DataFrame,
    box: int,
    channel_registration: dict,
    mle: bool = False,
    link_photons: bool = False,
    use_gpu: bool | None = None,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    parallel: bool = True,
    progress: lib.Progress | Literal["console"] | None = None,
    abort_callback: Callable[[], bool] | None = None,
    camera_calibrations: list[dict | None] | None = None,
) -> tuple[pd.DataFrame, list[dict]] | None:
    """Fit a spherical Gaussian jointly across several registered channels.

    Global fit in the sense of globLoc (Li et al., Nat. Commun. 13, 3133,
    2022): every channel contributes to one fit with a linked x, y and width.
    The Gaussian counterpart of :func:`fit_spline_multichannel`, needing only a
    channel registration rather than a measured PSF.

    Since v1.0.0: only the movies and their metadata are accepted
    positionally.

    Parameters
    ----------
    movies : list
        One movie per channel; ``movies[0]`` is the reference channel and the
        order must match the registration's channels.
    info : list of dicts or None, optional
        Metadata of the reference channel's identifications (see
        :func:`identify`) or movie. Default is None, i.e., no earlier metadata,
        so the returned metadata holds only the entry of this step.
    camera_infos : list of dict
        One camera-info dict per channel.
    identifications : pd.DataFrame
        Detections in the reference channel.
    box : int
        Box side length (camera pixels).
    channel_registration : dict
        A calibration carrying ``channel_transforms``, from
        :mod:`picasso.registration`.
    mle : bool, optional
        Use the Poisson maximum-likelihood estimator. Default False.
    link_photons : bool, optional
        Share one photon count and background across the channels. Default
        **False**, unlike the spline fit: this model has no per-channel
        brightness scale (a spline calibration carries one in its coefficient
        table), so linking assumes every channel collects the *same* number of
        photons - true for equally split, redundant channels and wrong for an
        uneven beam splitter. The decoupled default fits each channel its own
        photon count and background, reported as ``photons_ch{c}`` /
        ``bg_ch{c}`` / ``rel_photons_ch{c}``, and shares only x, y and the
        width.
    use_gpu : bool or None, optional
        Fit on the GPU, the CPU, or (None, the default) whichever is available.
    tolerance : float or None, optional
        Convergence criterion. None uses the method's own, see
        :func:`gauss_schedule`.
    max_iterations : int or None, optional
        Maximum number of iterations per spot. None uses the method's own,
        see :func:`gauss_schedule`.
    parallel : bool, optional
        Run the CPU kernels on a thread pool (they are ``nogil``). Ignored on
        the GPU. Default True.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports the phases
        "Cutting spots" over the spots of all channels, "Fitting spots"
        over the molecules and "Computing Gaussian CRLB" over the
        localizations. Default is None.
    abort_callback : callable, optional
        Polled during the fit; returning True stops it and returns None.
    camera_calibrations : list of dict or None, optional
        One per-pixel sCMOS calibration per channel, or None. Individual
        entries may be None when only some channels sit on a characterized
        camera.

    Returns
    -------
    locs : pd.DataFrame
        Localizations in the reference channel's coordinates - see
        :func:`locs_from_fits_gauss_multichannel` for the columns.
    info : list of dicts
        Metadata of the localizations: ``info`` with an entry recording
        the fit appended (see ``lib.append_metadata``).

    None is returned instead if ``abort_callback`` asked to stop.

    Raises
    ------
    ValueError
        If the registration carries no ``channel_transforms``, if the number of
        movies does not match it, or if the photon-decoupled model is asked for
        outside the 2 to 6 channel range it supports.

    References
    ----------
    Li, Y. et al. Global fitting for high-accuracy multi-channel
    single-molecule localization. Nat Commun 13, 3133 (2022).
    https://doi.org/10.1038/s41467-022-30719-4
    """
    transforms = channel_registration.get("channel_transforms")
    if not transforms:
        raise ValueError(
            "fit_gauss_multichannel needs a calibration with "
            "'channel_transforms' (see picasso.registration)."
        )
    if len(movies) != len(transforms):
        raise ValueError(
            f"Got {len(movies)} channels but the registration has "
            f"{len(transforms)} channel transforms."
        )
    if not link_photons:
        n_channels = len(transforms)
        if not (2 <= n_channels <= precision._LINK_XYZ_MAX_CHANNELS):
            raise ValueError(
                "The photon-decoupled multichannel Gaussian model supports 2 "
                f"to {precision._LINK_XYZ_MAX_CHANNELS} channels, got "
                f"{n_channels}."
            )
    identifications = multichannel_inbounds_ids(
        identifications, box, movies, transforms
    )
    with lib.tracked_progress(progress, "Fitting spots", "spot") as progress:
        spots, residuals, variance, jacobians = get_spots_multichannel(
            movies,
            identifications,
            box,
            camera_infos,
            transforms,
            progress=progress,
            return_residuals=True,
            camera_calibrations=camera_calibrations,
            return_variance=True,
            return_jacobians=True,
        )
        result = fit_spots_gauss_multichannel(
            spots,
            residuals=residuals,
            jacobians=jacobians,
            mle=mle,
            link_photons=link_photons,
            use_gpu=use_gpu,
            tolerance=tolerance,
            max_iterations=max_iterations,
            parallel=parallel,
            progress=progress,
            abort_callback=abort_callback,
            variance=variance,
            return_stats=True,
        )
        if result is None:
            return None
        theta, log_likelihood, iterations, chi_square = result
        em = camera_infos[0].get("Gain", 1) > 1
        locs = locs_from_fits_gauss_multichannel(
            identifications,
            theta,
            box=box,
            em=em,
            jacobians=jacobians,
            residuals=residuals,
            link_photons=link_photons,
            mle=mle,
            pixelsize=_reference_pixelsize(camera_infos),
            log_likelihood=log_likelihood,
            iterations=iterations,
            chi_square=chi_square,
            variance=precision._crlb_variance_channel_major(
                variance, len(transforms)
            ),
            spots=spots,
            progress=progress,
        )
    entry = _joint_fit_entry(
        "Fit multichannel Gaussian",
        "gaussmle-spherical" if mle else "gausslq-spherical",
        camera_infos,
        channel_registration,
        box=box,
        link_photons=link_photons,
        use_gpu=use_gpu,
        tolerance=tolerance,
        max_iterations=max_iterations,
        camera_calibrations=camera_calibrations,
    )
    return locs, lib.append_metadata(info, entry)


def fit_gauss_split_fov(
    movie,
    info: list[dict] | None = None,
    *,
    camera_info: dict,
    identifications: pd.DataFrame,
    box: int,
    channel_registration: dict,
    regions: list | None = None,
    mle: bool = False,
    link_photons: bool = False,
    confine_to_reference: bool = True,
    use_gpu: bool | None = None,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    parallel: bool = True,
    progress: lib.Progress | Literal["console"] | None = None,
    abort_callback: Callable[[], bool] | None = None,
    camera_calibration: dict | None = None,
) -> tuple[pd.DataFrame, list[dict]] | None:
    """Fit a spherical Gaussian jointly across the regions of one movie.

    The split-FOV counterpart of :func:`fit_gauss_multichannel`, for channels
    imaged side by side on a single sensor, and the Gaussian counterpart of
    :func:`fit_spline_split_fov`.

    The registration stores the *inter-channel* mapping region-locally (see
    :func:`decompose_region_transforms`), independent of where the channels sit
    on the chip, so the same file applies to data whose split sits elsewhere -
    the regions in use are re-drawn at fit time. This function repeats the one
    ``movie`` / ``camera_info`` once per channel and delegates to the standard
    multichannel fitter.

    Since v1.0.0: only the movie and its metadata are accepted
    positionally.

    Parameters
    ----------
    movie : LoadedMovie
        The single loaded movie.
    info : list of dicts or None, optional
        Metadata of the reference channel's identifications (see
        :func:`identify`) or movie. Default is None, i.e., no earlier metadata,
        so the returned metadata holds only the entry of this step.
    camera_info : dict
        Camera info of ``movie``.
    identifications : pd.DataFrame
        Detections. With ``confine_to_reference`` (the default) they are
        filtered to the reference region, so each molecule yields one spot that
        is mapped into the other regions via the transforms.
    box : int
        Box side length (camera pixels).
    channel_registration : dict
        A split-FOV registration, from :mod:`picasso.registration`.
    regions : list, optional
        The channel ROIs *for this data*, one ``[[y_min, x_min], [y_max,
        x_max]]`` per channel, reference first. When given, the absolute
        channel transforms are rebuilt at these positions from the stored
        region-local ones. None uses the registration's own regions.
    mle : bool, optional
        Use the Poisson maximum-likelihood estimator, as in
        :func:`fit_gauss_multichannel`. Default False.
    link_photons : bool, optional
        Share one photon count and background across the channels, as in
        :func:`fit_gauss_multichannel`. Default False.
    confine_to_reference : bool, optional
        Restrict the detections to the reference region first. Default True.
    use_gpu : bool or None, optional
        Fit on the GPU, the CPU, or (None, the default) whichever is
        available.
    tolerance : float or None, optional
        Convergence criterion, as in :func:`fit_gauss_multichannel`.
    max_iterations : int or None, optional
        Maximum number of iterations per spot, as in
        :func:`fit_gauss_multichannel`.
    parallel : bool, optional
        Run the CPU kernels on a thread pool. Default True.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports the phases
        of :func:`fit_gauss_multichannel`. Default is None.
    abort_callback : callable, optional
        Polled during the fit; returning True stops it and returns None.
    camera_calibration : dict, optional
        One per-pixel sCMOS calibration for the single camera. Split-FOV is one
        sensor and the maps are indexed by absolute frame coordinates, so the
        same full-frame calibration serves every region.

    Returns
    -------
    locs : pd.DataFrame
        Localizations in the reference region's coordinates.
    info : list of dicts
        Metadata of the localizations: ``info`` with an entry recording
        the fit, including the regions, appended (see
        ``lib.append_metadata``).

    None is returned instead if ``abort_callback`` asked to stop.
    """
    fit_regions, reference, transforms = split_fov_fit_geometry(
        channel_registration, regions
    )
    n_channels = len(fit_regions)

    ids = identifications
    if confine_to_reference:
        ids = confine_to_region(ids, fit_regions[reference])

    # the fitter reads channel_transforms off the registration; hand it the
    # transforms placed at the regions actually in use
    channel_registration = dict(channel_registration)
    channel_registration["channel_transforms"] = list(transforms)

    result = fit_gauss_multichannel(
        [movie] * n_channels,
        camera_infos=[camera_info] * n_channels,
        identifications=ids,
        box=box,
        channel_registration=channel_registration,
        mle=mle,
        link_photons=link_photons,
        use_gpu=use_gpu,
        tolerance=tolerance,
        max_iterations=max_iterations,
        parallel=parallel,
        progress=progress,
        abort_callback=abort_callback,
        # one physical camera, so every region reads the same maps; _cut_map
        # indexes them with absolute frame coordinates, which is what makes one
        # full-frame calibration serve all regions
        camera_calibrations=(
            None
            if camera_calibration is None
            else [camera_calibration] * n_channels
        ),
        info=info,
    )
    if result is None:  # aborted
        return None
    locs, info = result
    return locs, _record_regions(
        info, fit_regions, reference, confine_to_reference
    )


# ----------------------------------------------------------------------
# Cubic-spline PSF fitting
#
# The spline models fit an experimentally measured PSF (a cubic-spline model
# built from a bead z-stack, see ``spline.calibrate_spline``). Unlike the
# Gaussian models they
# need a coefficient table, which lives inside the calibration dict (see
# ``io.load_spline_calibration``) and is handed to the kernels by
# ``precision._spline_coeff_reshaped``.
# ----------------------------------------------------------------------


def _as_link_xyz_calibration(calibration: dict) -> dict:
    """Shallow copy of a ``spline-3d-multichannel`` calibration
    re-tagged for the photon-decoupled (link-XYZ) fit. Validates the
    supported channel range."""

    if calibration.get("model") != "spline-3d-multichannel":
        raise ValueError(
            "Photon-decoupled (link-XYZ) fitting requires a "
            "'spline-3d-multichannel' calibration."
        )
    n_channels = precision._spline_n_channels(calibration)
    if not 2 <= n_channels <= precision._LINK_XYZ_MAX_CHANNELS:
        raise ValueError(
            "Photon decoupling (link-XYZ) supports 2 to "
            f"{precision._LINK_XYZ_MAX_CHANNELS} channels; this calibration "
            f"has {n_channels}. The limit is the per-thread device memory the "
            "fit kernel needs, which grows as the square of the parameter "
            "count. Keep photons linked - the shared-amplitude model works "
            "for any number of channels."
        )
    cal = dict(calibration)
    cal["model"] = precision._LINK_XYZ_MODEL
    return cal


def crop_spline_calibration(calibration: dict, box: int) -> dict:
    """Adapt a spline calibration to a smaller lateral fit box.

    This derives a smaller-box calibration by cropping the coefficient
    interval grid to the **central** ``box x box`` lateral region -
    centered on the PSF, so a spot centered in its ROI still starts
    (and converges) at ``x_shift = y_shift = 0`` and the reconstructed
    x/y carry no global shift. The axial (z) grid is untouched.

    Parameters
    ----------
    calibration : dict
        A spline PSF calibration, of any of the supported models.
    box : int
        The lateral fit box (camera pixels). Must be a positive integer no
        larger than the calibration's own box. A smaller box of the opposite
        parity is allowed - the crop is then off-center by at most half a
        pixel, a harmless constant shift of all localizations.

    Returns
    -------
    cropped : dict
        A copy of the calibration with ``coefficients``, ``n_intervals``,
        ``n_data`` and ``box`` adapted. The calibration itself (not a copy) if
        ``box`` already equals its box.

    Raises
    ------
    ValueError
        If ``box`` is out of range, or the calibration's model is unknown.
    """
    model = calibration["model"]
    n_data = list(calibration["n_data"])
    cal_box = int(n_data[0])
    box = int(box)
    if box == cal_box:
        return calibration
    if box <= 0 or box > cal_box:
        raise ValueError(
            f"Fit box ({box}) must be a positive integer no larger than the "
            f"spline calibration's box ({cal_box})."
        )
    off = (cal_box - box) // 2  # centered offset (floored for odd size diffs)
    ni = box - 1  # lateral intervals after cropping
    lat = slice(off, off + ni)
    coeff = np.ascontiguousarray(calibration["coefficients"], dtype=np.float32)

    if model == "spline-2d":
        _, nix, niy = coeff.shape
        phys = coeff.ravel(order="C").reshape(niy, nix, 4, 4)
        phys_c = np.ascontiguousarray(phys[lat, lat, :, :])
        new_coeff = phys_c.ravel(order="C").reshape(16, ni, ni)
        new_n_intervals = [ni, ni]
        new_n_data = [box, box]
    elif model == "spline-3d":
        _, nix, niy, niz = coeff.shape
        phys = coeff.ravel(order="C").reshape(niz, niy, nix, 4, 4, 4)
        phys_c = np.ascontiguousarray(phys[:, lat, lat, :, :, :])
        new_coeff = phys_c.ravel(order="C").reshape(64, ni, ni, niz)
        new_n_intervals = [ni, ni, int(niz)]
        new_n_data = [box, box, int(n_data[2])]
    elif model in ("spline-3d-multichannel", precision._LINK_XYZ_MODEL):
        _, nix, niy, niz, n_channels = coeff.shape
        new_coeff = np.empty((64, ni, ni, niz, n_channels), dtype=np.float32)
        for c in range(n_channels):
            sub = np.ascontiguousarray(coeff[..., c])
            phys = sub.ravel(order="C").reshape(niz, niy, nix, 4, 4, 4)
            phys_c = np.ascontiguousarray(phys[:, lat, lat, :, :, :])
            new_coeff[..., c] = phys_c.ravel(order="C").reshape(
                64, ni, ni, niz
            )
        new_n_intervals = [ni, ni, int(niz)]
        new_n_data = [box, box, int(n_data[2])]
    else:
        raise ValueError(f"Unknown spline model '{model}'.")

    cropped = dict(calibration)
    cropped["coefficients"] = np.ascontiguousarray(new_coeff, dtype=np.float32)
    cropped["n_intervals"] = new_n_intervals
    cropped["n_data"] = new_n_data
    cropped["box"] = box
    return cropped


# ----------------------------------------------------------------------
# CPU cubic-spline fitting
#
# The numerical core lives in ``picasso.fitting.splinefit``, a numba port of
# Gpufit's
# Levenberg-Marquardt driver and its spline models). What follows is the
# translation layer: calibration dict in, plain arrays out, plus the
# device-agnostic entry points the multichannel fitters call so that a single
# ``use_gpu`` flag selects the backend.
# ----------------------------------------------------------------------


def _spline_kind(model: str) -> int:
    """``picasso.fitting.splinefit`` model kind for a spline calibration
    ``model``."""
    if model == "spline-2d":
        return splinefit.KIND_2D
    if model in ("spline-3d", "spline-3d-multichannel"):
        return splinefit.KIND_3D
    if model == precision._LINK_XYZ_MODEL:
        return splinefit.KIND_LINK_XYZ
    raise ValueError(
        f"Unknown spline calibration model '{model}'. Expected one of "
        "'spline-2d', 'spline-3d', 'spline-3d-multichannel', "
        f"'{precision._LINK_XYZ_MODEL}'."
    )


def _spline_z_seeds(calibration: dict, n_z_starts: int) -> tuple:
    """Axial seeds for the multi-start, as ``(z_seeds, apply_seeds)``.

    The seeds span the calibration z-stack (``z_shift = -z_plane``, so
    ``[-(n_z - 1), 0]``); both devices get the same grid, so they explore
    the same axial minima."""
    n_seeds = max(1, int(n_z_starts))
    if n_seeds == 1 or calibration["model"] == "spline-2d":
        return np.zeros(1), False
    n_z = int(calibration["n_data"][2])
    return np.linspace(-(n_z - 1), 0.0, n_seeds), True


def _spline_schedule(
    apply_seeds: bool,
    tolerance: float | None,
    max_iterations: int | None,
) -> tuple:
    """Resolve a spline fit's convergence schedule. Same on either device.

    A multi-start has to rank its seeds on the chi-square and therefore needs a
    much tighter stop than a single start. ``None`` picks whichever applies;
    explicit values always win."""
    return splinefit.resolve_schedule(apply_seeds, tolerance, max_iterations)


def _run_splinefit(
    spots: lib.FloatArray3D,
    calibration: dict,
    mle: bool = False,
    n_z_starts: int | None = None,
    residuals: np.ndarray | None = None,
    jacobians: np.ndarray | None = None,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    parallel: bool = True,
    progress: lib.Progress | None = None,
    abort_callback: Callable[[], bool] | None = None,
    use_gpu: bool = False,
    variance: lib.FloatArray3D | None = None,
    seed_shifts: np.ndarray | None = None,
    grid_margin: int = 0,
) -> tuple | None:
    """Low-level spline fit: unpack the calibration and run the kernels.

    Returns ``(theta, chi_squares, states, iterations)``, or None if
    ``abort_callback`` asked to stop. The axial multi-start runs inside the
    per-spot kernel on both devices, so every seed is tried while that spot's
    data is still in cache and progress is reported once per spot (once per
    chunk on the GPU) rather than once per pass. ``progress`` is a
    normalized tracker (None reports nothing); the fit is reported as one
    phase, "Fitting spots".

    ``use_gpu`` selects :mod:`picasso.fitting.splinefit_cuda` over
    :mod:`picasso.fitting.splinefit`. The two backends are driven from *this*
    function
    rather than from separate translation layers deliberately: everything above
    the dispatch - the box crop, the channel-major reshape, the coefficient
    view, the channel Jacobians, the ROI residuals, the initial parameters
    and the
    schedule - is computed once, so both devices are guaranteed to see
    byte-identical inputs. That is what makes a CPU/GPU comparison meaningful
    rather than a test of two translation layers agreeing.

    ``parallel`` selects a pool of **threads**: the CPU kernels are
    ``nogil``, so the workers run concurrently while sharing the spots and
    the coefficient table rather than pickling a copy of each into a
    subprocess. False runs the fit serially in the calling thread, which is
    what the tests use for reproducibility. It is ignored on the GPU, where
    one launch fits every spot.

    ``grid_margin`` widens the calibration crop by that many pixels on each
    side of the box, and ``seed_shifts`` (``(n_spots, 2)``, x and y) are
    added to the lateral seeds. A spot ``d`` pixels off the box center is
    seeded at ``d - grid_margin``: the model only depends on the shift
    relative to the grid, so the fit is that of the centered case, with the
    spline evaluated over the whole box around the spot. The fitted shifts
    are relative to the wider grid's center (see
    :func:`_locs_from_fits_spline`).
    """
    box = spots.shape[1]
    # Fit a smaller-than-calibration box against a centered crop, exactly as
    # locs_from_fits_spline crops identically itself, so its CRLB matches
    # the fit geometry. Spots off-center in boxes that ``fit`` shifted to
    # stay inside the frame are fitted against a crop ``grid_margin`` pixels
    # wider on each side (see ``_edge_spot_margin``), so the model covers the
    # whole box around them; ``seed_shifts`` start them where they are.
    calibration = crop_spline_calibration(calibration, box + 2 * grid_margin)
    args, kwargs, n_spots = _prepare_splinefit_args(
        spots,
        calibration,
        mle,
        n_z_starts,
        residuals,
        jacobians,
        tolerance,
        max_iterations,
        variance,
        seed_shifts=seed_shifts,
    )
    progress = lib.normalize_progress(progress)
    aborted = callable(abort_callback) and abort_callback()
    if aborted:
        return None
    if use_gpu:
        return _run_splinefit_gpu(args, kwargs, progress, abort_callback)
    if not parallel or n_spots == 0:
        # starts and ends its own "Fitting spots" phase
        return splinefit.fit_spots(
            *args, progress=progress, abort_callback=abort_callback, **kwargs
        )
    return _run_splinefit_threaded(
        args, kwargs, n_spots, progress, abort_callback
    )


def _prepare_splinefit_args(
    spots: lib.FloatArray3D,
    calibration: dict,
    mle: bool,
    n_z_starts: int | None,
    residuals: np.ndarray | None,
    jacobians: np.ndarray | None,
    tolerance: float | None,
    max_iterations: int | None,
    variance: lib.FloatArray3D | None,
    seed_shifts: np.ndarray | None = None,
) -> tuple[tuple, dict, int]:
    """Build the positional/keyword arguments shared by both fit kernels.

    Everything computed here - the channel-major reshape, the coefficient
    view, the channel Jacobians, the ROI residuals, the initial parameters
    and the schedule - must be byte-identical between the CPU and GPU
    backends for a CPU/GPU comparison to be meaningful.

    Parameters
    ----------
    spots : lib.FloatArray3D
        Photon counts of the spots, as in :func:`fit_spots_splinefit`.
    calibration : dict
        A spline PSF calibration, cropped to the spots' box.
    mle : bool
        Use the Poisson maximum-likelihood estimator instead of least
        squares.
    n_z_starts : int or None
        Number of axial seeds of the multi-start; None uses
        ``_default_n_z_starts``.
    residuals : np.ndarray or None
        Sub-pixel ROI offsets of the multichannel models; None means
        zeros.
    jacobians : np.ndarray or None
        Local Jacobians of the channel transforms; None means the
        identity.
    tolerance : float or None
        Convergence criterion; None uses the default schedule.
    max_iterations : int or None
        Maximum number of iterations; None uses the default schedule.
    variance : lib.FloatArray3D or None
        Per-pixel sCMOS readout variance in photoelectrons squared, laid
        out like ``spots``.
    seed_shifts : np.ndarray or None, optional
        ``(n_spots, 2)`` lateral seeds (x, y shift) added to those of
        ``seeds.initial_parameters_spline``, for spots that are not at the
        center of the template (see :func:`_run_splinefit`). Default None.

    Returns
    -------
    args : tuple
        Positional arguments for ``splinefit(_cuda).fit_spots*``.
    kwargs : dict
        Keyword arguments for the same.
    n_spots : int
        Number of spots, after the MLE clip (unaffected by it).
    """
    model = calibration["model"]
    kind = _spline_kind(model)
    n_channels = precision._spline_n_channels(calibration)
    if mle:
        # A Poisson likelihood is undefined for negative counts. Same clip as
        # on the GPU; see :func:`_clip_for_mle`.
        spots = _clip_for_mle(spots, variance)
    fit_data = precision._spline_channel_major(spots, n_channels)
    # The variance rides through the same reshape, so it stays aligned with
    # the spots pixel for pixel on both devices.
    fit_variance = (
        None
        if variance is None
        else precision._spline_channel_major(variance, n_channels)
    )
    initial = np.ascontiguousarray(
        seeds.initial_parameters_spline(
            _seed_spots(spots, variance) if mle else spots, calibration
        ),
        dtype=np.float64,
    )
    if seed_shifts is not None:
        # the lateral shifts are the first two parameters of the
        # photon-decoupled model and follow the amplitude otherwise
        x_col = 0 if model == precision._LINK_XYZ_MODEL else 1
        initial[:, x_col : x_col + 2] += np.asarray(
            seed_shifts, dtype=np.float64
        )
    coefficients = precision._spline_coeff_reshaped(calibration)
    channel_jacobians = precision._spline_channel_jacobians(
        jacobians, len(spots), n_channels, calibration
    )
    roi_residuals = precision._spline_crlb_residuals(
        residuals, len(spots), n_channels
    )
    if n_z_starts is None:
        n_z_starts = _default_n_z_starts(calibration)
    z_seeds, apply_seeds = _spline_z_seeds(calibration, n_z_starts)
    tolerance, max_iterations = _spline_schedule(
        apply_seeds, tolerance, max_iterations
    )

    args = (
        kind,
        fit_data,
        coefficients,
        channel_jacobians,
        roi_residuals,
        initial,
        z_seeds,
        apply_seeds,
    )
    kwargs = {
        "mle": mle,
        "tolerance": tolerance,
        "max_iterations": max_iterations,
        "variance": fit_variance,
    }
    return args, kwargs, len(spots)


def _run_splinefit_gpu(
    args: tuple,
    kwargs: dict,
    progress: lib.Progress,
    abort_callback: Callable[[], bool] | None,
) -> tuple | None:
    """Run the CUDA spline kernel, translating its abort signal to None.
    The kernel reports its own "Fitting spots" phase to ``progress``."""
    stopped_early = False

    def _abort() -> bool:
        nonlocal stopped_early
        if abort_callback():
            stopped_early = True
            return True
        return False

    result = splinefit_cuda.fit_spots(
        *args,
        progress=progress,
        abort_callback=_abort if callable(abort_callback) else None,
        **kwargs,
    )
    return None if stopped_early else result


def _run_splinefit_threaded(
    args: tuple,
    kwargs: dict,
    n_spots: int,
    progress: lib.Progress,
    abort_callback: Callable[[], bool] | None,
) -> tuple | None:
    """Run the CPU spline kernel's thread pool and poll it to completion,
    reporting the "Fitting spots" phase to ``progress``."""
    lib.start_phase(progress, "Fitting spots", n_spots, unit="spot")
    fit = splinefit.fit_spots_async(*args, **kwargs)
    if not _await_async_fit(fit, n_spots, progress, abort_callback):
        return None
    return fit.results()


def _await_async_fit(
    job: splinefit.AsyncFit,
    n_spots: int,
    progress: lib.Progress,
    abort_callback: Callable[[], bool] | None,
) -> bool:
    """Poll a fit running on a CPU thread pool until every worker exited.

    Reports the number of spots *finished* (fitted, results written) to the
    running phase of ``progress``, from the calling thread, and ends the
    phase at ``n_spots``. However this returns or raises - completion, an
    abort, a worker error or a tracker raising ``lib.OperationCanceled`` -
    no worker writes into the result arrays afterwards.

    Parameters
    ----------
    job : picasso.fitting.splinefit.AsyncFit
        The running fit, e.g. from ``splinefit.fit_spots_async`` or
        ``gaussfit.fit_spots_multichannel_async``.
    n_spots : int
        Total number of spots.
    progress : lib.Progress
        Normalized tracker whose phase the caller started.
    abort_callback : callable or None
        Polled on every iteration; returning True stops the fit.

    Returns
    -------
    completed : bool
        False if ``abort_callback`` stopped the fit.

    Raises
    ------
    RuntimeError
        If the workers exited without fitting every spot.
    """
    completed = False
    try:
        while True:
            # polled before the completion check, as in _identify_threaded
            if callable(abort_callback) and abort_callback():
                return False
            if job.finished():
                break
            # The workers write into preallocated arrays and nothing ever
            # collects their futures, so a worker that died would leave the
            # counter frozen. Surface the error instead.
            job.raise_errors()
            progress.set_value(min(job.n_done, n_spots))
            time.sleep(0.1)
        job.raise_errors()
        if job.n_done < n_spots:
            raise RuntimeError(
                "The fitting workers stopped after "
                f"{job.n_done} of {n_spots} spots."
            )
        completed = True
    finally:
        if not completed:
            job.stop()
            # spots in flight run to completion; wait for them
            while not job.finished():
                time.sleep(0.05)
    progress.set_value(n_spots)
    return True


def fit_spots_splinefit(
    spots: lib.FloatArray3D,
    calibration: dict,
    *,
    mle: bool = False,
    n_z_starts: int | None = None,
    return_stats: bool = False,
    residuals: np.ndarray | None = None,
    jacobians: np.ndarray | None = None,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    parallel: bool = True,
    progress: lib.Progress | Literal["console"] | None = None,
    abort_callback: Callable[[], bool] | None = None,
    use_gpu: bool = False,
    variance: lib.FloatArray3D | None = None,
) -> np.ndarray | tuple | None:
    """Fit multiple spots with a cubic-spline PSF model using the numba
    kernels.

    Runs on the CPU by default and on the GPU with ``use_gpu``; the two are the
    same algorithm, so the choice only affects speed. Same arguments, parameter
    conventions and return shape as :func:`fit_spots_spline_gpu`, so all
    three are interchangeable (see :func:`fit_spots_spline`, which picks
    between them). Every spline model is supported: ``spline-2d``,
    ``spline-3d``, ``spline-3d-multichannel`` and the photon-decoupled
    ``spline-3d-multichannel-link-xyz``.

    Since v1.0.0: only ``spots`` and ``calibration`` are accepted positionally.

    Parameters
    ----------
    spots : lib.FloatArray3D
        ``(n_spots, box, box)`` photon counts, or
        ``(n_spots, n_channels, box, box)`` for the multichannel models.
    calibration : dict
        A spline PSF calibration. Cropped to the spots' box if needed (see
        :func:`crop_spline_calibration`).
    mle : bool, optional
        Use the Poisson maximum-likelihood estimator instead of least squares.
        Default False.
    n_z_starts : int, optional
        Number of axial seeds of the multi-start. None (the default) uses
        ``_default_n_z_starts``, i.e. the calibration's z depth; a 2D model
        never runs a multi-start.
    return_stats : bool, optional
        Additionally return ``(log_likelihood, iterations, chi_square)``.
        Default False.
    residuals : np.ndarray, optional
        ``(n_spots, n_channels, 2)`` sub-pixel ROI offsets of the multichannel
        models (see :func:`channel_roi_geometry`). None (the default) means
        zeros, which is what a single-channel fit needs.
    jacobians : np.ndarray, optional
        ``(n_spots, n_channels, 4)`` local Jacobians of the channel transforms
        (see :func:`channel_roi_geometry`). None (the default) means the
        identity.
    tolerance : float or None, optional
        Convergence criterion. None (the default) uses the one that fit
        would use by default, see
        ``picasso.fitting.splinefit.convergence_schedule``.
    max_iterations : int or None, optional
        Maximum number of iterations per spot. None (the default) uses the
        one that fit would use by default, see
        ``picasso.fitting.splinefit.convergence_schedule``.
    parallel : bool, optional
        If True, the CPU kernels (which are ``nogil``) run on a pool of
        threads; if False, serially in the calling thread. Ignored on the
        GPU. Default True.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports one phase, "Fitting spots", over
        the spots finished: per spot on the CPU, per chunk on the GPU.
        Default is None.
    abort_callback : callable or None, optional
        Polled while the fit runs; returning True stops it.
    use_gpu : bool, optional
        Run on a CUDA GPU. Default False.
    variance : lib.FloatArray3D, optional
        Per-pixel sCMOS readout variance in photoelectrons squared, laid out
        exactly like ``spots``. Default None.

    Returns
    -------
    theta : np.ndarray or None
        ``(n_spots, n_params)`` fitted parameters, in the model's own order
        (see ``picasso.fitting.seeds.initial_parameters_spline``). None if
        ``abort_callback`` asked to stop.
    log_likelihood : np.ndarray or None
        Only if ``return_stats``. None for least squares - each estimator
        reports the goodness of fit that means something for it.
    iterations : np.ndarray
        Only if ``return_stats``. Iterations the winning seed took.
    chi_square : np.ndarray or None
        Only if ``return_stats``. The residual sum of squares at the optimum;
        None for maximum likelihood.
    """
    return _fit_spots_splinefit(
        spots,
        calibration,
        mle=mle,
        n_z_starts=n_z_starts,
        return_stats=return_stats,
        residuals=residuals,
        jacobians=jacobians,
        tolerance=tolerance,
        max_iterations=max_iterations,
        parallel=parallel,
        progress=progress,
        abort_callback=abort_callback,
        use_gpu=use_gpu,
        variance=variance,
    )


def _fit_spots_splinefit(
    spots: lib.FloatArray3D,
    calibration: dict,
    *,
    mle: bool = False,
    n_z_starts: int | None = None,
    return_stats: bool = False,
    residuals: np.ndarray | None = None,
    jacobians: np.ndarray | None = None,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    parallel: bool = True,
    progress: lib.Progress | Literal["console"] | None = None,
    abort_callback: Callable[[], bool] | None = None,
    use_gpu: bool = False,
    variance: lib.FloatArray3D | None = None,
    seed_shifts: np.ndarray | None = None,
    grid_margin: int = 0,
) -> np.ndarray | tuple | None:
    """:func:`fit_spots_splinefit` with the edge-spot geometry of
    :func:`_run_splinefit` (``seed_shifts`` and ``grid_margin``)."""
    with lib.tracked_progress(progress, "Fitting spots", "spot") as progress:
        result = _run_splinefit(
            spots,
            calibration,
            mle=mle,
            n_z_starts=n_z_starts,
            residuals=residuals,
            jacobians=jacobians,
            tolerance=tolerance,
            max_iterations=max_iterations,
            parallel=parallel,
            progress=progress,
            abort_callback=abort_callback,
            use_gpu=use_gpu,
            variance=variance,
            seed_shifts=seed_shifts,
            grid_margin=grid_margin,
        )
    if result is None:
        return None
    theta, chi_squares, _states, iterations = result
    theta = theta.astype(np.float32)
    if return_stats:
        # As in fit_spots_spline_gpu: the maximum-likelihood chi-square is
        # twice the negative Poisson log-likelihood, the least-squares one is
        # the residual sum of squares.
        log_likelihood = (
            (-0.5 * chi_squares).astype(np.float32) if mle else None
        )
        chi_square = None if mle else chi_squares.astype(np.float32)
        return theta, log_likelihood, iterations, chi_square
    return theta


def _fit_splinefit_multistart(
    spots: lib.FloatArray3D,
    calibration: dict,
    mle: bool = False,
    n_z_starts: int = 1,
    residuals: np.ndarray | None = None,
    jacobians: np.ndarray | None = None,
    use_gpu: bool = False,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    variance: lib.FloatArray3D | None = None,
    progress: lib.Progress | None = None,
) -> tuple:
    """Axial multi-start with the numba kernels, on either device.

    Returns ``(parameters, chi_squares, converged, n_iterations)``.
    :func:`fit_spline_multichannel_ratiometric` uses this form because it ranks
    photon-ratio hypotheses on the chi-square and needs to know which fits
    converged.

    There is no separate seed loop here: both kernels run the multi-start
    per spot internally and return the winning seed, so this only has to
    translate the fit state into the ``converged`` mask. ``progress`` (a
    normalized tracker, or None) gets the "Fitting spots" phase."""
    theta, chi_squares, states, iterations = _run_splinefit(
        spots,
        calibration,
        mle=mle,
        n_z_starts=n_z_starts,
        residuals=residuals,
        jacobians=jacobians,
        tolerance=tolerance,
        max_iterations=max_iterations,
        progress=progress,
        use_gpu=use_gpu,
        variance=variance,
    )
    finite = np.isfinite(theta).all(axis=1) & np.isfinite(chi_squares)
    converged = finite & (
        (states == splinefit.FIT_STATE_CONVERGED) if mle else True
    )
    return theta.astype(np.float32), chi_squares, converged, iterations


def _spline_use_gpu(use_gpu: bool | None) -> bool:
    """Resolve a ``use_gpu`` flag: None means "whatever is available".

    Raises if the GPU was explicitly asked for but is unusable, so an explicit
    request never silently becomes a (much slower) CPU fit."""
    if use_gpu is None:
        return CUDA_AVAILABLE
    if use_gpu and not CUDA_AVAILABLE:
        raise ImportError(
            "GPU spline fitting was requested but no CUDA-capable GPU is "
            "available. Pass use_gpu=False to fit the spline PSF on the CPU "
            "instead."
        )
    return bool(use_gpu)


def fit_spots_spline(
    spots: lib.FloatArray3D,
    calibration: dict,
    *,
    mle: bool = False,
    n_z_starts: int | None = None,
    return_stats: bool = False,
    residuals: np.ndarray | None = None,
    jacobians: np.ndarray | None = None,
    use_gpu: bool | None = None,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    progress: lib.Progress | Literal["console"] | None = None,
    variance: lib.FloatArray3D | None = None,
) -> np.ndarray | tuple | None:
    """Fit spots with a cubic-spline PSF model on the available device.

    A thin wrapper over :func:`fit_spots_splinefit` that resolves the device.
    Both devices run the same algorithm, so the choice only affects speed.

    Since v1.0.0: only ``spots`` and ``calibration`` are accepted positionally.

    Parameters
    ----------
    spots : lib.FloatArray3D
        ``(n_spots, box, box)`` photon counts, or
        ``(n_spots, n_channels, box, box)`` for the multichannel models.
    calibration : dict
        A spline PSF calibration.
    mle : bool, optional
        Use the Poisson maximum-likelihood estimator instead of least
        squares. Default False.
    n_z_starts : int, optional
        Number of axial seeds of the multi-start, as in
        :func:`fit_spots_splinefit`. Default None.
    return_stats : bool, optional
        Additionally return ``(log_likelihood, iterations, chi_square)``.
        Default False.
    residuals : np.ndarray, optional
        Sub-pixel ROI offsets of the multichannel models, as in
        :func:`fit_spots_splinefit`. Default None.
    jacobians : np.ndarray, optional
        Local Jacobians of the channel transforms, as in
        :func:`fit_spots_splinefit`. Default None.
    use_gpu : bool, optional
        None (the default) uses the GPU when one is available; True raises if
        none is.
    tolerance : float or None, optional
        Convergence criterion, as in :func:`fit_spots_splinefit`.
    max_iterations : int or None, optional
        Maximum number of iterations per spot, as in
        :func:`fit_spots_splinefit`.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports one phase, "Fitting spots", over
        the spots, as in :func:`fit_spots_splinefit`. Default is None.
    variance : lib.FloatArray3D, optional
        Per-pixel sCMOS readout variance in photoelectrons squared, laid
        out like ``spots``. Default None.

    Returns
    -------
    theta : np.ndarray or None
        As in :func:`fit_spots_splinefit`.
    log_likelihood : np.ndarray or None
        Only if ``return_stats``, as in :func:`fit_spots_splinefit`.
    iterations : np.ndarray
        Only if ``return_stats``, as in :func:`fit_spots_splinefit`.
    chi_square : np.ndarray or None
        Only if ``return_stats``, as in :func:`fit_spots_splinefit`.
    """
    return fit_spots_splinefit(
        spots,
        calibration,
        mle=mle,
        n_z_starts=n_z_starts,
        return_stats=return_stats,
        residuals=residuals,
        jacobians=jacobians,
        tolerance=tolerance,
        max_iterations=max_iterations,
        progress=progress,
        use_gpu=_spline_use_gpu(use_gpu),
        variance=variance,
    )


def _fit_spline_multistart(
    spots: lib.FloatArray3D,
    calibration: dict,
    mle: bool = False,
    n_z_starts: int = 1,
    residuals: np.ndarray | None = None,
    jacobians: np.ndarray | None = None,
    use_gpu: bool | None = None,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    variance: lib.FloatArray3D | None = None,
    progress: lib.Progress | None = None,
) -> tuple:
    """Axial multi-start on whichever device is available.

    See :func:`_fit_splinefit_multistart`, which does the work on either
    device; this only resolves which one."""
    return _fit_splinefit_multistart(
        spots,
        calibration,
        mle=mle,
        n_z_starts=n_z_starts,
        residuals=residuals,
        jacobians=jacobians,
        tolerance=tolerance,
        max_iterations=max_iterations,
        use_gpu=_spline_use_gpu(use_gpu),
        variance=variance,
        progress=progress,
    )


def _locs_from_fits_spline_link_xyz(
    identifications: pd.DataFrame,
    theta: lib.FloatArray2D,
    box: int,
    calibration: dict,
    mle: bool = False,
    em: bool = False,
    log_likelihood: lib.FloatArray1D | None = None,
    iterations: lib.FloatArray1D | None = None,
    progress: lib.Progress | None = None,
    residuals: np.ndarray | None = None,
    jacobians: np.ndarray | None = None,
    chi_square: lib.FloatArray1D | None = None,
    variance: lib.FloatArray4D | None = None,
    spots: np.ndarray | None = None,
    *,
    pixelsize: float,
) -> pd.DataFrame:
    """Localizations from a photon-decoupled (link-XYZ) multichannel spline
    fit, with every length in nm (``pixelsize`` is the camera pixel size).

    ``theta`` columns are ``[x_shift, y_shift, z_shift, N_0..N_{c-1},
    bg_0..bg_{c-1}]``. Emits the shared ``x, y, z`` plus per-channel photon and
    background columns ``photons_ch{c}`` / ``bg_ch{c}``, their totals in
    ``photons`` / ``bg``, and ``rel_photons_ch{c}`` = that channel's share of
    the total photons (the continuous ratiometric readout that the free photon
    ratio provides; the shares sum to 1). ``calibration`` is assumed already
    cropped to ``box``. ``progress`` (a normalized tracker, or None) gets the
    CRLB phase(s), see ``precision._spline_crlb``."""
    n_channels = precision._spline_n_channels(calibration)
    variance = precision._crlb_variance_channel_major(variance, n_channels)
    oversampling = float(calibration.get("oversampling", 1.0))
    box_offset = int(box / 2)
    center = (box - 1) / 2.0

    theta = np.asarray(theta, dtype=np.float64)
    x_shift = theta[:, 0]
    y_shift = theta[:, 1]
    z_shift = theta[:, 2]
    amp = theta[:, 3 : 3 + n_channels]  # per-channel amplitude
    bg_ch = theta[
        :, 3 + n_channels : 3 + 2 * n_channels
    ]  # per-channel background

    ps = _photon_scales(calibration, n_channels)  # (n_channels,)
    photons_ch = amp * ps[None, :]  # per-channel photon counts
    photons = photons_ch.sum(axis=1)
    bg_total = bg_ch.sum(axis=1)

    ids_x = np.asarray(identifications["x"], dtype=np.float64)
    ids_y = np.asarray(identifications["y"], dtype=np.float64)
    x = x_shift / oversampling + center + ids_x - box_offset
    y = y_shift / oversampling + center + ids_y - box_offset

    crlb = precision._spline_link_xyz_crlb(
        theta,
        calibration,
        box,
        mle=mle,
        em=em,
        progress=progress,
        residuals=residuals,
        jacobians=jacobians,
        variance=variance,
    )  # variances [x, y, z, N_0.., bg_0..]
    var_amp = crlb[:, 3 : 3 + n_channels]
    var_bg = crlb[:, 3 + n_channels : 3 + 2 * n_channels]
    with np.errstate(invalid="ignore"):
        lpx = np.sqrt(crlb[:, 0]) / oversampling
        lpy = np.sqrt(crlb[:, 1]) / oversampling
        # total-photon uncertainty: independent per-channel photon
        # variances add
        photons_unc = np.sqrt(np.sum(var_amp * (ps[None, :] ** 2), axis=1))
        bg_unc = np.sqrt(np.sum(var_bg, axis=1))

    z, lpz = _spline_z_nm(z_shift, crlb[:, 2], calibration)
    with np.errstate(invalid="ignore", divide="ignore"):
        # Each channel's share of the total photons; sums to 1 per spot.
        rel_photons = np.where(
            photons[:, None] > 0, photons_ch / photons[:, None], np.nan
        )

    columns = {
        "frame": np.asarray(identifications["frame"]).astype(np.uint32),
        "x": x.astype(np.float32),
        "y": y.astype(np.float32),
        "z": z.astype(np.float32),
        "photons": photons.astype(np.float32),
        "bg": bg_total.astype(np.float32),
        "lpx": lpx.astype(np.float32),
        "lpy": lpy.astype(np.float32),
        "lpz": lpz.astype(np.float32),
        **lib.net_gradient_column(identifications),
        "photons_unc": photons_unc.astype(np.float32),
        "bg_unc": bg_unc.astype(np.float32),
    }
    for c in range(n_channels):
        columns[f"photons_ch{c}"] = photons_ch[:, c].astype(np.float32)
        columns[f"bg_ch{c}"] = bg_ch[:, c].astype(np.float32)
        columns[f"rel_photons_ch{c}"] = rel_photons[:, c].astype(np.float32)
    columns.update(
        _fit_statistic_columns(
            spots,
            theta.shape[1],
            em,
            log_likelihood,
            iterations,
            chi_square,
            variance,
        )
    )
    locs = pd.DataFrame(_lengths_to_nm(columns, pixelsize))
    locs.sort_values(by="frame", kind="quicksort", inplace=True)
    return locs


def _spline_z_nm(
    z_shift: np.ndarray, z_variance: np.ndarray, calibration: dict
) -> tuple[np.ndarray, np.ndarray]:
    """``z`` and ``lpz`` (nm) of spline fits from their fitted z shift
    (spline slices, the negative of the native spline coordinate) and its
    variance.

    The shift from the sharpest slice is scaled by the magnification
    factor; the offset of that slice from the calibration's z reference
    is raw stage nm."""
    z_center = float(calibration.get("z_center", 0.0))
    z_init = float(calibration.get("z_init", z_center))
    z_step_nm = float(calibration.get("z_step_nm", 1.0))
    magnification_factor = float(calibration.get("magnification_factor", 1.0))
    z = (z_shift + z_init) * z_step_nm * magnification_factor + (
        z_center - z_init
    ) * z_step_nm
    with np.errstate(invalid="ignore"):
        lpz = np.sqrt(z_variance) * z_step_nm * magnification_factor
    return z, lpz


def _spline_z_shift(z: np.ndarray, calibration: dict) -> np.ndarray:
    """The z shift (spline slices) of spline fits at ``z`` (nm), the
    inverse of :func:`_spline_z_nm`."""
    z_center = float(calibration.get("z_center", 0.0))
    z_init = float(calibration.get("z_init", z_center))
    z_step_nm = float(calibration.get("z_step_nm", 1.0))
    magnification_factor = float(calibration.get("magnification_factor", 1.0))
    z = np.asarray(z, dtype=np.float64)
    return (z - (z_center - z_init) * z_step_nm) / (
        z_step_nm * magnification_factor
    ) - z_init


def locs_from_fits_spline(
    identifications: pd.DataFrame,
    theta: lib.FloatArray2D,
    *,
    box: int,
    em: bool,
    calibration: dict,
    mle: bool = True,
    log_likelihood: lib.FloatArray1D | None = None,
    iterations: lib.FloatArray1D | None = None,
    progress: lib.Progress | Literal["console"] | None = None,
    residuals: np.ndarray | None = None,
    jacobians: np.ndarray | None = None,
    chi_square: lib.FloatArray1D | None = None,
    variance: lib.FloatArray4D | None = None,
    spots: np.ndarray | None = None,
    pixelsize: float,
) -> pd.DataFrame:
    """Convert spline fit results into a localizations data frame.

    Localization precisions (``lpx``, ``lpy``, ``lpz``) and the ``photons`` /
    ``bg`` uncertainties come from :func:`precision._spline_crlb`: the Poisson
    Cramer-Rao bound for maximum-likelihood fits or the least-squares sandwich
    covariance for least-squares ones.

    Since v1.0.0: only ``identifications`` and ``theta`` are accepted
    positionally.

    Parameters
    ----------
    identifications : pd.DataFrame
        The identifications the spots were cut from, with ``frame``, ``x``,
        ``y`` and ``net_gradient`` columns (the latter is copied if
        present).
    theta : lib.FloatArray2D
        The fitted parameters, ``[amplitude, x_shift, y_shift, offset]`` (2D)
        or ``[amplitude, x_shift, y_shift, z_shift, offset]`` (3D). The
        photon-decoupled model's ``[x, y, z, N_0.., bg_0..]`` layout is
        handled by ``_locs_from_fits_spline_link_xyz``.
    box : int
        The lateral fit box (camera pixels); sets the box offset of ``x`` /
        ``y`` and crops the calibration.
    em : bool
        Whether EMCCD was used, which doubles the variances for excess noise,
        as in the Gaussian fits.
    calibration : dict
        The spline PSF calibration the fit used.
    mle : bool, optional
        Whether ``theta`` came from the maximum-likelihood estimator. Must
        match the estimator that produced it, since it selects the CRLB
        branch. Default True.
    log_likelihood : lib.FloatArray1D, optional
        Per-spot Poisson log-likelihood from an MLE fit; becomes a column when
        given. Default None.
    iterations : lib.FloatArray1D, optional
        Iterations each spot took; becomes a column when given. Default None.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports one phase, "Computing spline
        CRLB", over the localizations; if the GPU attempt fails, the CPU
        starts over in a new phase, "Computing spline CRLB on the CPU".
        Default is None.
    residuals : np.ndarray, optional
        ``(n_spots, n_channels, 2)`` sub-pixel ROI offsets of a multichannel
        fit (see :func:`channel_roi_geometry`). Default None.
    jacobians : np.ndarray, optional
        ``(n_spots, n_channels, 4)`` local Jacobians of the channel transforms
        (see :func:`channel_roi_geometry`). Default None.
    chi_square : lib.FloatArray1D, optional
        Per-spot residual sum of squares at the optimum of a least-squares
        fit; becomes a column when given. See :func:`locs_from_fits_gauss` for
        how to read it. Default None.
    variance : lib.FloatArray4D, optional
        Per-pixel sCMOS readout variance in photoelectrons squared, laid out
        like the fitted spots; enters the CRLB pixel by pixel. Default None.
    spots : np.ndarray, optional
        The spots that were fitted, in photons. With ``log_likelihood`` or
        ``chi_square`` they add the ``reduced_chi_square`` column, the
        goodness of fit normalized for the box size and the photon counts
        (see :func:`reduced_chi_square`). Default None.
    pixelsize : float
        Camera pixel size in nm. The fit works in camera pixels; the
        positions and lateral precisions are converted to nm with it
        (``z`` and ``lpz`` come in nm from the calibration's z step).

    Returns
    -------
    locs : pd.DataFrame
        The localizations, sorted by frame, with ``frame``, ``x``, ``y``,
        ``photons``, ``bg``, ``lpx``, ``lpy``, ``net_gradient``,
        ``photons_unc`` and ``bg_unc``, plus ``z`` and ``lpz`` for a 3D model
        and whichever of ``log_likelihood``, ``iterations``, ``chi_square``
        and ``reduced_chi_square`` were given. Single-channel results
        additionally have the calibration's lateral transforms applied
        (``lib.apply_lateral_transforms``).
    """
    with lib.tracked_progress(
        progress, precision._SPLINE_CRLB_LABEL, "loc"
    ) as progress:
        return _locs_from_fits_spline(
            identifications,
            theta,
            box,
            em,
            calibration,
            mle=mle,
            log_likelihood=log_likelihood,
            iterations=iterations,
            progress=progress,
            residuals=residuals,
            jacobians=jacobians,
            chi_square=chi_square,
            variance=variance,
            spots=spots,
            pixelsize=pixelsize,
        )


def _locs_from_fits_spline(
    identifications: pd.DataFrame,
    theta: lib.FloatArray2D,
    box: int,
    em: bool,
    calibration: dict,
    mle: bool,
    log_likelihood: lib.FloatArray1D | None,
    iterations: lib.FloatArray1D | None,
    progress: lib.Progress,
    residuals: np.ndarray | None,
    jacobians: np.ndarray | None,
    chi_square: lib.FloatArray1D | None,
    variance: lib.FloatArray4D | None,
    spots: np.ndarray | None,
    *,
    pixelsize: float,
    grid_margin: int = 0,
) -> pd.DataFrame:
    """:func:`locs_from_fits_spline` with a normalized tracker.

    ``grid_margin`` is that of the fit (see :func:`_run_splinefit`): the
    calibration is cropped as wide as it was for the fit, so the CRLB is
    evaluated in the fit's geometry, and the shifts are relative to the
    center of that wider grid."""
    calibration = crop_spline_calibration(calibration, box + 2 * grid_margin)
    model = calibration["model"]
    if model == precision._LINK_XYZ_MODEL:
        # Photon-decoupled model: 3 + 2*n_channels parameters
        # [x, y, z, N_0.., bg_0..] with per-channel photons/background and a
        # continuous per-channel relative-photon readout.
        return _locs_from_fits_spline_link_xyz(
            identifications,
            theta,
            box,
            calibration,
            mle=mle,
            em=em,
            log_likelihood=log_likelihood,
            iterations=iterations,
            progress=progress,
            residuals=residuals,
            jacobians=jacobians,
            chi_square=chi_square,
            variance=variance,
            spots=spots,
            pixelsize=pixelsize,
        )
    is_3d = model != "spline-2d"
    box_offset = int(box / 2)
    oversampling = float(calibration.get("oversampling", 1.0))

    amplitude = np.asarray(theta[:, 0])
    x_shift = np.asarray(theta[:, 1])
    y_shift = np.asarray(theta[:, 2])
    offset = np.asarray(theta[:, -1])
    # the template center in box coordinates (``grid_margin`` pixels further
    # for a fit against a wider grid, see ``_run_splinefit``)
    center = (box - 1) / 2.0 + grid_margin
    x = x_shift / oversampling + center + identifications["x"] - box_offset
    y = y_shift / oversampling + center + identifications["y"] - box_offset

    # photon_scale converts the fitted (shared) amplitude to a photon count.
    # A multichannel calibration may store a per-channel array; the shared
    # amplitude then maps to the TOTAL photons across channels (their sum). A
    # scalar (single-channel, or older multichannel calibrations) is unchanged.
    photon_scale_raw = calibration.get("photon_scale", 1.0)
    if np.ndim(photon_scale_raw) > 0:
        photon_scale = float(np.sum(np.asarray(photon_scale_raw, dtype=float)))
    else:
        photon_scale = float(photon_scale_raw)
    photons = amplitude * photon_scale

    # CRLB / LSQ variances
    crlb = precision._spline_crlb(
        theta,
        calibration,
        box,
        mle=mle,
        em=em,
        progress=progress,
        residuals=residuals,
        jacobians=jacobians,
        variance=variance,
    )
    amp_var, off_var = crlb[:, -2], crlb[:, -1]
    with np.errstate(invalid="ignore"):
        lpx = np.sqrt(crlb[:, 0]) / oversampling
        lpy = np.sqrt(crlb[:, 1]) / oversampling
        photons_unc = np.sqrt(amp_var) * photon_scale
        bg_unc = np.sqrt(off_var)

    columns = {
        "frame": identifications["frame"].astype(np.uint32),
        "x": x.astype(np.float32),
        "y": y.astype(np.float32),
        "photons": photons.astype(np.float32),
        "bg": offset.astype(np.float32),
        "lpx": lpx.astype(np.float32),
        "lpy": lpy.astype(np.float32),
        **lib.net_gradient_column(identifications),
    }
    if is_3d:
        z, lpz = _spline_z_nm(np.asarray(theta[:, 3]), crlb[:, 2], calibration)
        columns["z"] = z.astype(np.float32)
        columns["lpz"] = lpz.astype(np.float32)
    columns["photons_unc"] = photons_unc.astype(np.float32)
    columns["bg_unc"] = bg_unc.astype(np.float32)
    columns.update(
        _fit_statistic_columns(
            spots,
            theta.shape[1],
            em,
            log_likelihood,
            iterations,
            chi_square,
            variance,
        )
    )
    locs = pd.DataFrame(_lengths_to_nm(columns, pixelsize))
    locs.sort_values(by="frame", kind="quicksort", inplace=True)
    if precision._spline_n_channels(calibration) > 1:
        return locs
    return lib.apply_lateral_transforms(locs, calibration)


def _fit2d_spline_gpu(
    spots: lib.FloatArray3D,
    identifications: pd.DataFrame,
    box: int,
    em: bool,
    calibration: dict,
    mle: bool = False,
    progress: lib.Progress | None = None,
    n_z_starts: int | None = None,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    variance: lib.FloatArray3D | None = None,
    abort_callback: Callable[[], bool] | None = None,
    *,
    pixelsize: float,
    box_offsets: np.ndarray | None = None,
) -> pd.DataFrame | None:
    """Fit an experimentally measured cubic-spline PSF on the GPU. For a 3D
    calibration the localizations contain the fitted ``z`` directly. See
    ``fit`` for more details. ``progress`` (a normalized tracker) gets two
    phases: "Fitting spots" (per chunk) and the CRLB of
    ``locs_from_fits_spline``.

    ``n_z_starts`` is the axial multi-start (see
    :func:`fit_spots_splinefit`); ``None`` picks it from the calibration.
    Pass 1 for the single in-focus start.

    ``box_offsets`` are the offsets of the spots from the centers of boxes
    that ``fit`` shifted to keep them inside the frame, see
    :func:`_spline_edge_geometry`.

    Returns None if ``abort_callback`` asked to stop."""
    seed_shifts, grid_margin = _spline_edge_geometry(
        calibration, box, box_offsets
    )
    result = _fit_spots_splinefit(
        spots,
        calibration,
        mle=mle,
        return_stats=True,
        n_z_starts=n_z_starts,
        tolerance=tolerance,
        max_iterations=max_iterations,
        progress=progress,
        use_gpu=True,
        variance=variance,
        abort_callback=abort_callback,
        seed_shifts=seed_shifts,
        grid_margin=grid_margin,
    )
    if result is None:
        return None
    theta, log_likelihood, iterations, chi_square = result
    return _spline_locs(
        identifications,
        theta,
        box=box,
        em=em,
        calibration=calibration,
        mle=mle,
        log_likelihood=log_likelihood,
        iterations=iterations,
        progress=progress,
        chi_square=chi_square,
        variance=variance,
        spots=spots,
        pixelsize=pixelsize,
        grid_margin=grid_margin,
    )


def _fit2d_spline_cpu(
    spots: lib.FloatArray3D,
    identifications: pd.DataFrame,
    box: int,
    em: bool,
    calibration: dict,
    mle: bool = False,
    n_z_starts: int | None = None,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    parallel: bool = True,
    progress: lib.Progress | None = None,
    abort_callback: Callable[[], bool] | None = None,
    variance: lib.FloatArray3D | None = None,
    *,
    pixelsize: float,
    box_offsets: np.ndarray | None = None,
) -> pd.DataFrame | None:
    """Fit an experimentally measured cubic-spline PSF on the CPU. For a 3D
    calibration the localizations contain the fitted ``z`` directly. See
    ``fit`` for more details. ``progress`` (a normalized tracker) gets two
    phases: "Fitting spots" (per spot) and the CRLB of
    ``locs_from_fits_spline``. ``box_offsets`` as in
    :func:`_fit2d_spline_gpu`.

    Returns None if ``abort_callback`` asked to stop."""
    seed_shifts, grid_margin = _spline_edge_geometry(
        calibration, box, box_offsets
    )
    result = _fit_spots_splinefit(
        spots,
        calibration,
        mle=mle,
        n_z_starts=n_z_starts,
        return_stats=True,
        tolerance=tolerance,
        max_iterations=max_iterations,
        parallel=parallel,
        progress=progress,
        abort_callback=abort_callback,
        variance=variance,
        seed_shifts=seed_shifts,
        grid_margin=grid_margin,
    )
    if result is None:
        return None
    theta, log_likelihood, iterations, chi_square = result
    return _spline_locs(
        identifications,
        theta,
        box=box,
        em=em,
        calibration=calibration,
        mle=mle,
        log_likelihood=log_likelihood,
        iterations=iterations,
        progress=progress,
        chi_square=chi_square,
        variance=variance,
        spots=spots,
        pixelsize=pixelsize,
        grid_margin=grid_margin,
    )


def _edge_spot_margin(calibration: dict, box: int) -> int:
    """How far (in camera pixels) ``fit`` may shift the box of a spot at
    the frame edge for a spline fit with ``calibration``.

    The box of an edge spot is shifted to stay inside the frame, so the spot
    sits off-center in it and the model has to cover the box *around the
    spot*: up to the shift beyond the centered crop on the far side. The
    calibration measured the PSF in its own box, which is usually larger than
    the fit box, so the spot may move as far as that extra width reaches
    (``(calibration box - box) // 2``), and at most half a box. Models other
    than the single-channel ``spline-2d`` and ``spline-3d``, and laterally
    oversampled calibrations, give 0: their spots must be centered."""
    if calibration.get("model") not in ("spline-2d", "spline-3d"):
        return 0
    if float(calibration.get("oversampling", 1.0)) != 1.0:
        return 0
    box = int(box)
    margin = (int(calibration["n_data"][0]) - box) // 2
    return max(0, min(box // 2, margin))


def _spline_edge_geometry(
    calibration: dict, box: int, box_offsets: np.ndarray | None
) -> tuple[np.ndarray | None, int]:
    """The ``(seed_shifts, grid_margin)`` of :func:`_run_splinefit` for
    spots ``box_offsets`` (``(n_spots, 2)`` whole pixels, x and y) from the
    centers of their boxes; ``(None, 0)`` without offsets, i.e. every spot
    centered. Each spot is seeded at its offset relative to the center of a
    calibration crop :func:`_edge_spot_margin` pixels wider on each side."""
    if box_offsets is None:
        return None, 0
    margin = _edge_spot_margin(calibration, box)
    offsets = np.asarray(box_offsets, dtype=np.float64)
    if np.abs(offsets).max(initial=0) > margin:
        raise ValueError(
            f"A spot is {np.abs(offsets).max():.0f} pixels off its box center "
            f"but the spline calibration covers only {margin} (see "
            "_edge_spot_margin)."
        )
    return offsets - margin, margin


def _spline_locs(
    identifications: pd.DataFrame,
    theta: lib.FloatArray2D,
    *,
    box: int,
    em: bool,
    calibration: dict,
    mle: bool,
    log_likelihood: lib.FloatArray1D | None,
    iterations: lib.FloatArray1D | None,
    progress: lib.Progress | None,
    chi_square: lib.FloatArray1D | None,
    variance: lib.FloatArray3D | None,
    spots: np.ndarray | None,
    pixelsize: float,
    grid_margin: int,
) -> pd.DataFrame:
    """:func:`locs_from_fits_spline` for a fit against a calibration crop
    ``grid_margin`` pixels wider on each side (see :func:`_run_splinefit`);
    the same as it for ``grid_margin=0``."""
    with lib.tracked_progress(
        progress, precision._SPLINE_CRLB_LABEL, "loc"
    ) as progress:
        return _locs_from_fits_spline(
            identifications,
            theta,
            box,
            em,
            calibration,
            mle=mle,
            log_likelihood=log_likelihood,
            iterations=iterations,
            progress=progress,
            residuals=None,
            jacobians=None,
            chi_square=chi_square,
            variance=variance,
            spots=spots,
            pixelsize=pixelsize,
            grid_margin=grid_margin,
        )


# ----------------------------------------------------------------------
# Multichannel cubic-spline PSF fitting (shared-amplitude 3D model)
#
# Several spatially-registered channels (separate movies, e.g. biplane
# microscopy) are fit simultaneously with shared x, y, z. A detection in
# the reference channel is mapped into every channel via a per-channel affine
# transform (stored in the calibration), the box ROIs are cut from each
# channel and stacked, and the stack is fitted against the per-channel spline
# coefficients. There is no affine-transform machinery elsewhere in Picasso,
# so the small least-squares helpers below are self-contained.
#
# This is the global-fitting scheme of globLoc: Li, Y., Shi, W., Liu, S.,
# Cavka, I., Wu, Y.-L., Matti, U., Wu, D., Koehler, S. & Ries, J. "Global
# fitting for high-accuracy multi-channel single-molecule localization."
# Nature Communications 13, 3133 (2022). DOI: 10.1038/s41467-022-30719-4.
# Linked parameters (shared x, y, z), the optional per-channel photon /
# background decoupling (``_as_link_xyz_calibration``) and the ratiometric
# color assignment (``fit_spline_multichannel_ratiometric``) all follow that
# work; the calibration side lives in ``picasso.spline``.
# ----------------------------------------------------------------------


def _region_origin_xy(
    rect: tuple[tuple[int, int], tuple[int, int]] | list,
) -> np.ndarray:
    """``(x, y)`` top-left origin of a ``[[y_a, x_a], [y_b, x_b]]``
    rectangle."""
    (ya, xa), (yb, xb) = rect
    return np.array([float(min(xa, xb)), float(min(ya, yb))], dtype=np.float64)


def decompose_region_transforms(
    region_rects: list, transforms: list
) -> list[tform.Transform]:
    """Region-local channel registration from absolute channel transforms
    (split-FOV).

    Each absolute ``transform`` maps reference-channel **absolute** chip
    coordinates to channel-``c`` **absolute** coordinates. This strips out the
    region placement and returns the transform ``A_c`` that maps
    reference-**region-local** coordinates (relative to the reference region's
    top-left) to channel-``c``-region-local coordinates - the *inter-channel*
    registration, independent of where the regions sit on the chip (identity
    for a perfectly aligned, same-orientation split; ``A_0`` is the identity).

    This is the ROI-agnostic form stored in the calibration: the coarse
    region offset lives in the ROI positions (chosen at fit time), while
    ``A_c`` carries only the fine sub-pixel/rotation/scale registration.
    Inverse of
    :func:`compose_region_transforms`.

    Both directions are ``T(x + pre) + post`` with the region origins as the
    two shifts, so they work for every transform model - see
    :meth:`picasso.transforms.Transform.compose_translations`, which is exact
    for affine, projective and polynomial alike.

    Parameters
    ----------
    region_rects : list
        One ``[[y_a, x_a], [y_b, x_b]]`` rectangle per channel, the reference
        first. Only their origins (top-left corners) are used.
    transforms : list
        The absolute reference -> channel transforms, each a
        ``picasso.transforms.Transform`` or a dict accepted by
        ``transforms.from_dict``.

    Returns
    -------
    affines : list of picasso.transforms.Transform
        The region-local registration ``A_c``, one per channel; ``A_0`` is the
        identity.
    """
    o0 = _region_origin_xy(region_rects[0])
    affines = []
    for rect, transform in zip(region_rects, transforms):
        oc = _region_origin_xy(rect)
        affines.append(
            tform.from_dict(transform).compose_translations(pre=o0, post=-oc)
        )
    return affines


def compose_region_transforms(
    region_rects: list, affines: list
) -> list[tform.Transform]:
    """Absolute channel transforms from region-local registration + region
    positions.

    Inverse of :func:`decompose_region_transforms`: given the region rectangles
    in use (e.g. re-drawn at fit time) and the stored region-local ``affines``,
    rebuild the absolute reference->channel transforms placed at those regions.
    Only the region *origins* enter, so fit-time regions may differ in size
    from the calibration ones - the placement follows their top-left corners.

    A fit-time region that reaches well beyond the field the transform was
    calibrated on is warned about: harmless for an affine, but a polynomial
    diverges quickly outside its ``domain``.

    Parameters
    ----------
    region_rects : list
        One ``[[y_a, x_a], [y_b, x_b]]`` rectangle per channel, the reference
        first, as in use at fit time. Only their origins are used, so they may
        differ in size from the calibration's.
    affines : list
        The region-local registration, each a
        ``picasso.transforms.Transform`` or a dict accepted by
        ``transforms.from_dict``.

    Returns
    -------
    transforms : list of picasso.transforms.Transform
        The absolute reference -> channel transforms placed at those regions.
    """
    o0 = _region_origin_xy(region_rects[0])
    transforms = []
    for c, (rect, affine) in enumerate(zip(region_rects, affines)):
        oc = _region_origin_xy(rect)
        placed = tform.from_dict(affine).compose_translations(pre=-o0, post=oc)
        _warn_if_extrapolating(placed, rect, c)
        transforms.append(placed)
    return transforms


# A fit-time region may exceed the calibrated field by this fraction of the
# domain's size before it is worth warning about.
_EXTRAPOLATION_TOLERANCE = 0.2


def _warn_if_extrapolating(transform, rect, channel: int) -> None:
    """Warn when ``rect`` reaches outside the field ``transform`` was fitted
    on. Only non-affine models can misbehave there, so only they warn (a
    translation is an affine, and extrapolates just as harmlessly)."""
    domain = getattr(transform, "domain", None)
    if domain is None or isinstance(transform, tform.AffineTransform):
        return
    (y0, x0), (y1, x1) = _normalize_rect(rect)
    corners = np.array(
        [[float(x0), float(y0)], [float(x1), float(y1)]], dtype=np.float64
    )
    span = np.maximum(domain[1] - domain[0], 1.0)
    margin = _EXTRAPOLATION_TOLERANCE * span
    if np.any(corners[0] < domain[0] - margin) or np.any(
        corners[1] > domain[1] + margin
    ):
        warnings.warn(
            f"The region used for channel {channel} reaches outside the field "
            f"its {transform.model} registration was calibrated on. That "
            "model "
            "extrapolates poorly, so the registration may be inaccurate near "
            "the edges; re-draw the region or re-calibrate.",
            stacklevel=3,
        )


def multichannel_inbounds_ids(
    identifications: pd.DataFrame,
    box: int,
    movies: list,
    transforms: list,
) -> pd.DataFrame:
    """Filter reference detections to those whose full ``box`` fits inside
    every channel's frame after mapping through the per-channel transforms.

    Parameters
    ----------
    identifications : pd.DataFrame
        Detections in the reference channel, with ``x`` and ``y`` columns.
    box : int
        Box side length (camera pixels).
    movies : list
        One movie per channel; only their frame shapes are read.
    transforms : list
        One reference -> channel transform per channel, each a
        ``picasso.transforms.Transform`` or a dict accepted by
        ``transforms.from_dict``. ``transforms[0]`` is the identity.

    Returns
    -------
    identifications : pd.DataFrame
        The rows whose box fits in every channel, re-indexed. The input frame
        itself (not a copy) when nothing is dropped.
    """
    r = box // 2
    ref_xy = np.column_stack(
        [
            np.asarray(identifications["x"], dtype=np.float64),
            np.asarray(identifications["y"], dtype=np.float64),
        ]
    )
    inside = np.ones(len(ref_xy), dtype=bool)
    for c, movie in enumerate(movies):
        xy = ref_xy if c == 0 else tform.from_dict(transforms[c]).apply(ref_xy)
        x = np.rint(xy[:, 0]).astype(np.int64)
        y = np.rint(xy[:, 1]).astype(np.int64)
        height, width = int(movie.shape[1]), int(movie.shape[2])
        inside &= (
            (x - r >= 0) & (x + r < width) & (y - r >= 0) & (y + r < height)
        )
    if inside.all():
        return identifications
    n_total = len(inside)
    n_dropped = int((~inside).sum())
    # Dropping a few edge detections is normal; dropping a large fraction
    # almost always means the inter-channel registration is wrong (detections
    # map off the frame in another channel), so make that visible instead of
    # silently returning a tiny, edge-clustered subset.
    if n_total and n_dropped / n_total >= 0.2:
        warnings.warn(
            f"Multichannel spot extraction dropped {n_dropped} of {n_total} "
            f"detections ({100 * n_dropped / n_total:.0f}%) whose box falls "
            "outside a channel after mapping - the split-FOV registration is "
            "likely off (re-register the channels or check the drawn ROIs).",
            stacklevel=2,
        )
    return identifications.iloc[np.flatnonzero(inside)].reset_index(drop=True)


def _matched_mask_within_tol(
    pred_xy: np.ndarray, target_xy: np.ndarray, tol: float
) -> np.ndarray:
    """Nearest-neighbor pairing within ``tol``, one-to-one.

    ``pred_xy`` are reference detections predicted into a channel (via the
    calibration transform), ``target_xy`` are that channel's own detections.
    Each reference proposes its nearest target; conflicts are resolved in order
    of increasing distance so every reference and every target is used at most
    once. Returns a boolean mask over ``pred_xy`` marking the paired rows - the
    same pairing the viewer's link colors use (``_nearest_unique_match`` in
    ``picasso.gui.localize``), reduced to "was this reference spot matched".
    """
    n_pred = len(pred_xy)
    matched = np.zeros(n_pred, dtype=bool)
    if n_pred == 0 or len(target_xy) == 0:
        return matched
    dists = np.sqrt(
        ((pred_xy[:, None, :] - target_xy[None, :, :]) ** 2).sum(axis=2)
    )  # (n_pred, n_target)
    nearest = np.argmin(dists, axis=1)
    best = dists[np.arange(n_pred), nearest]
    candidates = np.flatnonzero(best <= tol)
    if len(candidates) == 0:
        return matched
    # closest pair wins; a target already claimed cannot be reused
    used_target: set[int] = set()
    for k in candidates[np.argsort(best[candidates], kind="stable")]:
        j = int(nearest[k])
        if j in used_target:
            continue
        used_target.add(j)
        matched[k] = True
    return matched


def link_identifications_multichannel(
    identifications_per_channel: list,
    transforms: list,
    tol: float,
    progress: lib.Progress | Literal["console"] | None = None,
) -> np.ndarray:
    """Boolean mask over the reference channel's detections marking those that
    are also detected in *every* other channel.

    A molecule that the joint multichannel model can describe must be
    present in all channels: the fit ties one shared ``x, y, z`` to the
    *relative* intensities across channels. A reference detection with no
    counterpart in some channel is fitted there against background only,
    which biases the shared parameters. Filtering on this mask keeps only
    the cross-channel-linked molecules.

    Parameters
    ----------
    identifications_per_channel : list of pd.DataFrame
        One identification table per channel, ``[0]`` being the reference. Each
        needs ``frame``, ``x``, ``y``. ``None`` or empty entries mean that
        channel was not identified; it is then skipped (not counted as a
        missing match), so a partially identified set degrades to linking
        against the channels that are available.
    transforms : list
        One ``(2, 3)`` affine per channel mapping reference coordinates into
        that channel (as stored in the calibration's ``channel_transforms``).
    tol : float
        Pairing radius in camera pixels (the GUI preview uses ``1.5 * box``).
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports one phase,
        "Linking channels", over the reference detections. Default is
        None.

    Returns
    -------
    linked : np.ndarray
        Boolean mask over ``identifications_per_channel[0]`` rows. All
        ``False`` if no other channel carries identifications.
    """
    with lib.tracked_progress(
        progress, "Linking channels", "spot"
    ) as progress:
        reference = identifications_per_channel[0]
        n_ref = 0 if reference is None else len(reference)
        lib.start_phase(progress, "Linking channels", n_ref, unit="spot")
        linked = _link_identifications(
            identifications_per_channel, transforms, tol, progress
        )
        progress.set_value(n_ref)
    return linked


def _link_identifications(
    identifications_per_channel: list,
    transforms: list,
    tol: float,
    progress: lib.Progress,
) -> np.ndarray:
    """The work of :func:`link_identifications_multichannel`, reporting
    to the running phase of ``progress`` (a normalized tracker)."""
    reference = identifications_per_channel[0]
    n_ref = 0 if reference is None else len(reference)
    if n_ref == 0:
        return np.zeros(0, dtype=bool)
    ref_frames = np.asarray(reference["frame"], dtype=np.int64)
    ref_xy = np.column_stack(
        [
            np.asarray(reference["x"], dtype=np.float64),
            np.asarray(reference["y"], dtype=np.float64),
        ]
    )
    # frame-sorted view of the reference rows, so each frame is a slice
    ref_order = np.argsort(ref_frames, kind="stable")
    ref_frames_sorted = ref_frames[ref_order]
    frames, frame_starts = np.unique(ref_frames_sorted, return_index=True)
    frame_stops = np.append(frame_starts[1:], n_ref)

    # channels that can be linked against (an unidentified channel is skipped)
    check = [
        c
        for c in range(1, len(identifications_per_channel))
        if identifications_per_channel[c] is not None
        and len(identifications_per_channel[c])
    ]
    n_checked = len(check)
    if n_checked == 0:
        return np.zeros(n_ref, dtype=bool)

    match_count = np.zeros(n_ref, dtype=np.int64)
    for i_c, c in enumerate(check):
        ids_c = identifications_per_channel[c]
        pred = tform.from_dict(transforms[c]).apply(ref_xy)[ref_order]
        c_frames = np.asarray(ids_c["frame"], dtype=np.int64)
        c_xy = np.column_stack(
            [
                np.asarray(ids_c["x"], dtype=np.float64),
                np.asarray(ids_c["y"], dtype=np.float64),
            ]
        )
        c_order = np.argsort(c_frames, kind="stable")
        c_frames_sorted = c_frames[c_order]
        c_xy_sorted = c_xy[c_order]
        # this channel's rows for each reference frame, by binary search
        c_lo = np.searchsorted(c_frames_sorted, frames, side="left")
        c_hi = np.searchsorted(c_frames_sorted, frames, side="right")
        done = 0
        for f in range(len(frames)):
            start, stop = frame_starts[f], frame_stops[f]
            lo, hi = c_lo[f], c_hi[f]
            if hi > lo:
                matched = _matched_mask_within_tol(
                    pred[start:stop], c_xy_sorted[lo:hi], tol
                )
                match_count[ref_order[start:stop][matched]] += 1
            done += stop - start
            # one monotone 0 -> n_ref progression across all checked channels
            if f % 2000 == 0:
                progress.set_value((i_c * n_ref + done) // n_checked)
    return match_count == n_checked


def filter_linked_identifications(
    identifications_per_channel: list,
    transforms: list,
    box: int,
    tol: float | None = None,
    progress: lib.Progress | Literal["console"] | None = None,
) -> tuple[pd.DataFrame, int, int]:
    """Keep only the reference detections linked across *all* channels.

    Thin wrapper around :func:`link_identifications_multichannel`. If no other
    channel has identifications, the reference table is returned unchanged so
    an un-identified set degrades to the previous behavior instead of fitting
    nothing.

    Parameters
    ----------
    identifications_per_channel : list
        One detection table per channel, the reference first. Entries may be
        None or empty.
    transforms : list
        One reference -> channel transform per channel, each a
        ``picasso.transforms.Transform`` or a dict accepted by
        ``transforms.from_dict``.
    box : int
        Box side length (camera pixels); sets the default pairing radius.
    tol : float, optional
        Largest distance (camera pixels) at which a mapped reference detection
        and a channel detection count as the same molecule. None (the default)
        uses ``1.5 * box``.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports one phase,
        "Linking channels", over the reference detections (none if no
        other channel has identifications). Default is None.

    Returns
    -------
    identifications : pd.DataFrame
        The linked reference detections, re-indexed.
    n_kept : int
        How many were kept.
    n_total : int
        How many reference detections there were. Equal to ``n_kept`` when no
        other channel had identifications.

    Warns
    -----
    UserWarning
        If 5% or less of the reference detections survive, which means the
        registration or the pairing radius is off rather than that the sample
        is empty.
    """
    reference = identifications_per_channel[0]
    n_total = 0 if reference is None else len(reference)
    others = [
        ids
        for ids in identifications_per_channel[1:]
        if ids is not None and len(ids)
    ]
    if n_total == 0 or not others:
        return reference, n_total, n_total
    if tol is None:
        tol = 1.5 * float(box)
    linked = link_identifications_multichannel(
        identifications_per_channel,
        transforms,
        tol,
        progress=progress,
    )
    n_kept = int(linked.sum())
    # Keeping almost nothing means the inter-channel registration (or the
    # pairing radius) is off rather than that the sample is empty - the same
    # failure mode ``multichannel_inbounds_ids`` warns about.
    if n_total and n_kept / n_total <= 0.05:
        warnings.warn(
            f"Cross-channel linking kept only {n_kept} of {n_total} "
            f"reference detections ({100 * n_kept / n_total:.1f}%) - the "
            "channel registration is likely off, or the other channels were "
            "identified with a much higher threshold.",
            stacklevel=2,
        )
    return (
        reference.iloc[np.flatnonzero(linked)].reset_index(drop=True),
        n_kept,
        n_total,
    )


def get_spots_multichannel(
    movies: list,
    identifications: pd.DataFrame,
    box: int,
    camera_infos: list[dict],
    transforms: list,
    progress: lib.Progress | Literal["console"] | None = None,
    return_residuals: bool = False,
    camera_calibrations: list[dict | None] | None = None,
    return_variance: bool = False,
    return_jacobians: bool = False,
) -> np.ndarray | tuple[np.ndarray, ...]:
    """Extract channel-stacked spots for multichannel spline fitting.

    For each identification (given in the reference channel's coordinates),
    the position is mapped into every channel via its affine ``transform`` and
    the box ROI is cut from that channel's movie. The per-channel ROIs are
    stacked along a new trailing axis.

    Parameters
    ----------
    movies : list
        One movie per channel (as loaded by ``io.load_movie``). ``movies[0]``
        is the reference channel.
    identifications : pd.DataFrame
        Detections in the reference channel (``frame``, ``x``, ``y``,
        ``net_gradient``).
    box : int
        Box side length (camera pixels).
    camera_infos : list of dict
        One camera-info dict per channel (for the photon conversion).
    transforms : list
        One reference -> channel transform per channel, each a
        ``picasso.transforms.Transform`` or a dict accepted by
        ``transforms.from_dict``; ``transforms[0]`` is the identity.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports one phase,
        "Cutting spots", over the spots of all channels (identifications
        times channels). Default is None.
    return_residuals : bool, optional
        Also return the sub-pixel ROI-placement residuals, i.e. the fractional
        part discarded when each channel's box is snapped to an integer pixel.
        The fit models need these to evaluate the spline where the data
        actually is; see :func:`channel_roi_residuals`. Default False.
    camera_calibrations : list of dict or None, optional
        One per-pixel sCMOS camera calibration per channel, or None for no
        calibration at all. Individual entries may be None when only some
        channels are on a characterized camera. Default None.
    return_variance : bool, optional
        Also return the per-spot readout variance in photoelectrons squared,
        channel-stacked exactly like ``spots``. None when no calibration was
        given. Default False.
    return_jacobians : bool, optional
        Also return the local Jacobians of the channel transforms at each
        detection (see below). Default False.

    Returns
    -------
    spots : np.ndarray
        Array of shape ``(n_spots, box, box, n_channels)`` in photon units.
    residuals : np.ndarray
        Only if ``return_residuals``. ``(n_spots, n_channels, 2)`` in ``[x,
        y]`` order; channel 0 is exactly zero.
    variance : np.ndarray or None
        Only if ``return_variance``. Same shape as ``spots``.
    jacobians : np.ndarray
        Only if ``return_jacobians``. ``(n_spots, n_channels, 4)`` local
        Jacobians of the channel transforms at each detection - the other half
        of the same linearization as ``residuals`` (see
        :func:`channel_roi_geometry`). Constant across spots for an affine
        registration.

    The returned tuple is ordered ``spots, residuals, variance, jacobians``,
    each present only if requested.
    """
    n_channels = len(movies)
    if not (len(camera_infos) == len(transforms) == n_channels):
        raise ValueError(
            "movies, camera_infos and transforms must have the same length "
            "(one per channel)."
        )
    if camera_calibrations is None:
        camera_calibrations = [None] * n_channels
    elif len(camera_calibrations) != n_channels:
        raise ValueError(
            "camera_calibrations must have one entry per channel "
            f"({n_channels}), got {len(camera_calibrations)}."
        )
    ref_xy = np.column_stack(
        [
            np.asarray(identifications["x"], dtype=np.float64),
            np.asarray(identifications["y"], dtype=np.float64),
        ]
    )
    with lib.tracked_progress(progress, "Cutting spots", "spot") as progress:
        n_ids = len(identifications)
        lib.start_phase(
            progress, "Cutting spots", n_ids * n_channels, unit="spot"
        )
        result = _get_spots_multichannel(
            movies,
            identifications,
            box,
            camera_infos,
            transforms,
            progress,
            camera_calibrations,
            ref_xy,
        )
        progress.set_value(n_ids * n_channels)
    spots, residuals, variance = result
    result = (spots,)
    if return_residuals:
        result += (residuals,)
    if return_variance:
        result += (variance,)
    if return_jacobians:
        result += (tform.channel_jacobians(transforms, ref_xy),)
    return result[0] if len(result) == 1 else result


def _get_spots_multichannel(
    movies: list,
    identifications: pd.DataFrame,
    box: int,
    camera_infos: list[dict],
    transforms: list,
    progress: lib.Progress,
    camera_calibrations: list,
    ref_xy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Cut every channel's spots for :func:`get_spots_multichannel`,
    reporting the spots of all channels cut so far to the running phase of
    ``progress``. Returns ``(spots, residuals, variance)``."""
    n_channels = len(movies)
    n_ids = len(identifications)
    channel_spots = []
    channel_variance = []
    residuals = np.zeros((len(ref_xy), n_channels, 2), dtype=np.float32)
    for c in range(n_channels):
        if c == 0:
            ids_c = identifications
        else:
            mapped = tform.from_dict(transforms[c]).apply(ref_xy)
            ids_c = identifications.copy()
            # get_spots/_cut_spots cut an INTEGER-pixel box, so the box origin
            # cannot express the fractional part of the mapped position. Keep
            # it: the fit model subtracts it from the evaluation position (see
            # channel_roi_residuals). Channel 0 is the reference and its box
            # sits on the (integer) detection itself, so its residual is 0.
            rounded = np.rint(mapped)
            residuals[:, c, :] = (mapped - rounded).astype(np.float32)
            ids_c["x"] = rounded[:, 0].astype(np.int64)
            ids_c["y"] = rounded[:, 1].astype(np.int64)
        # ``ids_c`` carries this channel's *rounded* box origins, so cutting
        # the calibration maps from it here - rather than from the reference
        # identifications - is what keeps a channel's variance patch aligned
        # with the spot it accompanies.
        spots_c, variance_c = _get_spots(
            movies[c],
            ids_c,
            box,
            camera_infos[c],
            progress,
            camera_calibration=camera_calibrations[c],
            return_variance=True,
            progress_offset=c * n_ids,
        )
        channel_spots.append(spots_c)
        if variance_c is None:
            # A channel on an uncharacterized camera keeps the plain Poisson
            # model, which is what a zero readout variance means.
            variance_c = np.zeros_like(spots_c)
        channel_variance.append(variance_c)
    spots = np.stack(channel_spots, axis=-1)
    variance = (
        np.stack(channel_variance, axis=-1)
        if any(c is not None for c in camera_calibrations)
        else None
    )
    return spots, residuals, variance


def channel_roi_residuals(
    identifications: pd.DataFrame, transforms: list
) -> np.ndarray:
    """Sub-pixel ROI-placement residual per localization and channel.

    :func:`get_spots_multichannel` cuts each channel's box at an integer pixel
    (``rint`` of the mapped position), so the fractional part of the mapping is
    not representable by the box origin. That leftover, ``mapped -
    rint(mapped)``, is what this returns; the multichannel spline models
    subtract it from the position at which they evaluate the spline (see the
    residual block in the multichannel kernels).

    Detections sit on integer pixels, so for a channel transform
    ``A = I + E`` the residual is ``(E@x + b) - rint(E@x + b)``.

    :func:`get_spots_multichannel` computes the same quantity as a by-product
    of cutting the ROIs; prefer its ``return_residuals=True`` form when you are
    extracting spots anyway. This function is for callers that already have
    spots and only need the residuals.

    Parameters
    ----------
    identifications : pd.DataFrame
        Detections in the reference channel, with integer ``x``/``y`` columns -
        the same frame the ROIs are cut in.
    transforms : list
        One reference -> channel transform per channel, each a
        ``picasso.transforms.Transform`` or a dict accepted by
        ``transforms.from_dict``, ``transforms[0]`` the identity (as stored in
        the calibration's ``channel_transforms``).

    Returns
    -------
    residuals : np.ndarray
        ``(n_spots, n_channels, 2)`` float32 in ``[x, y]`` order, matching the
        model's ``[fit][channel][x, y]`` residual block. Channel 0 is the
        reference (its box is cut on the detection itself) and is exactly zero.
    """
    ref_xy = np.column_stack(
        [
            np.asarray(identifications["x"], dtype=np.float64),
            np.asarray(identifications["y"], dtype=np.float64),
        ]
    )
    residuals = np.zeros((len(ref_xy), len(transforms), 2), dtype=np.float32)
    for c in range(1, len(transforms)):
        mapped = tform.from_dict(transforms[c]).apply(ref_xy)
        residuals[:, c, :] = (mapped - np.rint(mapped)).astype(np.float32)
    return residuals


def channel_roi_geometry(
    identifications: pd.DataFrame, transforms: list
) -> tuple[np.ndarray, np.ndarray]:
    """``(residuals, jacobians)`` describing how each channel's ROI sits.

    The two halves of the same linearization, evaluated at the same points:
    the multichannel models place channel ``c``'s box at ``rint(T_c(x))`` and
    evaluate the spline at ``J_c(x) @ theta + (T_c(x) - rint(T_c(x)))``, which
    is ``T_c(x + theta)`` to first order. So the ROI residual and the local
    Jacobian belong together, and both are per localization.

    ``theta`` there is the emitter's *displacement* from the box center. The
    Gaussian models parameterize the position by its box coordinate instead,
    so their kernels linearize around the center explicitly: channel ``c``
    sits at ``center + J_c @ (theta - center) + residual``. Feeding the box
    coordinate straight into the Jacobian only looks right for a nearly
    identity registration - a mirrored (split field of view) or strongly
    rotated channel then lands outside its own box.

    They are returned separately rather than bundled because the fitters may
    zero the residuals (``apply_roi_residuals=False``) while still needing the
    geometry.

    Parameters
    ----------
    identifications : pd.DataFrame
        Detections in the reference channel, with integer ``x``/``y`` columns.
    transforms : list
        One reference -> channel transform per channel, each a
        ``picasso.transforms.Transform`` or a dict accepted by
        ``transforms.from_dict``, ``transforms[0]`` the identity.

    Returns
    -------
    residuals : np.ndarray
        ``(n_spots, n_channels, 2)`` float32, as
        :func:`channel_roi_residuals`.
    jacobians : np.ndarray
        ``(n_spots, n_channels, 4)`` float64 rows ``[a00, a01, a10, a11]``.
        Constant across spots for an affine registration, position-dependent
        for a projective or polynomial one.
    """
    ref_xy = np.column_stack(
        [
            np.asarray(identifications["x"], dtype=np.float64),
            np.asarray(identifications["y"], dtype=np.float64),
        ]
    )
    return (
        channel_roi_residuals(identifications, transforms),
        tform.channel_jacobians(transforms, ref_xy),
    )


def fit_spline_multichannel(
    movies: list,
    info: list[dict] | None = None,
    *,
    camera_infos: list[dict],
    identifications: pd.DataFrame,
    box: int,
    calibration: dict,
    mle: bool = False,
    link_photons: bool = True,
    progress: lib.Progress | Literal["console"] | None = None,
    apply_roi_residuals: bool = True,
    n_z_starts: int | None = None,
    use_gpu: bool | None = None,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    camera_calibrations: list[dict | None] | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Fit a multichannel cubic-spline PSF across several registered channels.

    Global fit in the sense of globLoc (Li et al., Nat. Commun. 13, 3133,
    2022): every channel contributes to one fit with linked x, y and z.

    Ties ``get_spots_multichannel`` (extraction via the calibration's stored
    ``channel_transforms``) to ``fit_spots_spline`` and
    ``locs_from_fits_spline``. The resulting localizations are in the
    reference channel's coordinates and contain the fitted ``z`` directly.

    Since v1.0.0: only the movies and their metadata are accepted
    positionally.

    Parameters
    ----------
    movies : list
        One movie per channel; ``movies[0]`` is the reference channel and its
        order must match the calibration's channels.
    info : list of dicts or None, optional
        Metadata of the reference channel's identifications (see
        :func:`identify`) or movie. Default is None, i.e., no earlier metadata,
        so the returned metadata holds only the entry of this step.
    camera_infos : list of dict
        One camera-info dict per channel.
    identifications : pd.DataFrame
        Detections in the reference channel.
    box : int
        Box side length (camera pixels), must match the calibration.
    calibration : dict
        A ``"spline-3d-multichannel"`` calibration (see ``picasso.spline``).
    mle : bool, optional
        Use the Poisson maximum-likelihood estimator. Default False.
    link_photons : bool, optional
        If True (default), the shared-amplitude model links one photon
        amplitude and one background across all channels. If False, use
        the photon-decoupled model: x, y, z stay shared but each channel
        gets its own photon count and background, reported as
        ``photons_ch{c}`` / ``bg_ch{c}`` / ``rel_photons_ch{c}``.
        Available for 2 to 6 channels. See :func:`_as_link_xyz_calibration`.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports the phases
        "Cutting spots" over the spots of all channels, "Fitting spots"
        over the molecules and "Computing spline CRLB" over the
        localizations. Default is None.
    apply_roi_residuals : bool, optional
        Hand the sub-pixel ROI-placement residuals to the fit model (default
        True), so each channel's spline is evaluated where its data actually
        sits rather than at the nearest whole pixel. See
        :func:`channel_roi_residuals` for why this matters and by how much. Set
        False to reproduce results from before this correction, or to A/B the
        two on the same data.
    n_z_starts : int, optional
        Number of axial seeds of the multi-start. None (the default) picks it
        from the calibration; see :func:`fit_spots_splinefit`.
    use_gpu : bool or None, optional
        Fit on the GPU (``picasso.fitting.splinefit_cuda``) or on the CPU
        (``picasso.fitting.splinefit``). None (the default) uses the GPU when
        one is available. Both compute the same quantity, so this only affects
        speed.
    tolerance : float or None, optional
        Convergence criterion. None (the default) uses the one the fit
        would use by default; see :func:`fit_spots_splinefit`.
    max_iterations : int or None, optional
        Maximum number of iterations per spot. None (the default) uses the
        one the fit would use by default; see :func:`fit_spots_splinefit`.
    camera_calibrations : list of dict or None, optional
        One per-pixel sCMOS camera calibration per channel (from
        ``picasso.scmos`` or ``io.load_camera_calibration``), or None for none
        at all; individual entries may be None when only some channels sit on
        a characterized camera. Each channel's maps are cut at that channel's
        own mapped, rounded box origin, so a calibration follows its channel
        through the affine registration. Default None.

    Returns
    -------
    locs : pd.DataFrame
        The localizations, in the reference channel's coordinates, containing
        the fitted ``z`` directly (see :func:`locs_from_fits_spline`). With
        ``link_photons=False`` they additionally carry ``photons_ch{c}``,
        ``bg_ch{c}`` and ``rel_photons_ch{c}``.
    info : list of dicts
        Metadata of the localizations: ``info`` with an entry recording
        the fit appended (see ``lib.append_metadata``).

    Raises
    ------
    ValueError
        If the calibration is not ``"spline-3d-multichannel"``, or if the
        number of movies disagrees with its channel transforms.

    References
    ----------
    Li, Y. et al. Global fitting for high-accuracy multi-channel
    single-molecule localization. Nat Commun 13, 3133 (2022).
    https://doi.org/10.1038/s41467-022-30719-4
    """
    if calibration.get("model") != "spline-3d-multichannel":
        raise ValueError(
            "fit_spline_multichannel requires a 'spline-3d-multichannel' "
            "calibration."
        )
    if not link_photons:
        calibration = _as_link_xyz_calibration(calibration)
    transforms = calibration["channel_transforms"]
    if len(movies) != len(transforms):
        raise ValueError(
            f"Got {len(movies)} channels but the calibration has "
            f"{len(transforms)} channel transforms."
        )
    identifications = multichannel_inbounds_ids(
        identifications, box, movies, transforms
    )
    with lib.tracked_progress(progress, "Fitting spots", "spot") as progress:
        spots, residuals, variance, jacobians = get_spots_multichannel(
            movies,
            identifications,
            box,
            camera_infos,
            transforms,
            progress=progress,
            return_residuals=True,
            camera_calibrations=camera_calibrations,
            return_variance=True,
            return_jacobians=True,
        )
        theta, log_likelihood, iterations, chi_square = fit_spots_spline(
            spots,
            calibration,
            mle=mle,
            return_stats=True,
            residuals=residuals if apply_roi_residuals else None,
            jacobians=jacobians,
            n_z_starts=n_z_starts,
            use_gpu=use_gpu,
            tolerance=tolerance,
            max_iterations=max_iterations,
            progress=progress,
            variance=variance,
        )
        em = camera_infos[0].get("Gain", 1) > 1
        locs = locs_from_fits_spline(
            identifications,
            theta,
            box=box,
            em=em,
            calibration=calibration,
            mle=mle,
            pixelsize=_reference_pixelsize(camera_infos),
            log_likelihood=log_likelihood,
            iterations=iterations,
            progress=progress,
            residuals=residuals if apply_roi_residuals else None,
            jacobians=jacobians,
            chi_square=chi_square,
            variance=variance,
            spots=spots,
        )
    entry = _joint_fit_entry(
        "Fit multichannel spline",
        "spline-mle" if mle else "spline",
        camera_infos,
        calibration,
        box=box,
        link_photons=link_photons,
        use_gpu=use_gpu,
        tolerance=tolerance,
        max_iterations=max_iterations,
        camera_calibrations=camera_calibrations,
        n_z_starts=n_z_starts,
        apply_roi_residuals=apply_roi_residuals,
    )
    return locs, lib.append_metadata(info, entry)


def scale_channel_blocks(
    coefficients: np.ndarray, ratios: lib.FloatArray1D
) -> np.ndarray:
    """Scale each channel's spline coefficient block by a per-channel factor.

    ``coefficients`` is a multichannel table
    ``(64, n_int_x, n_int_y, n_int_z, n_channels)``. Because the cubic
    spline is linear in its coefficients, multiplying channel ``c``'s block
    by ``r[c]`` scales that channel's model exactly:
    ``mu_c = offset + amplitude * r[c] * phi_c``. This is how a fixed
    per-channel photon **ratio** is imposed for ratiometric color assignment
    (and how an unequal biplane photon split is baked in) without changing
    the model itself. Only the *relative* ratios matter - the shared
    amplitude absorbs any overall scale.

    Parameters
    ----------
    coefficients : np.ndarray
        A ``(64, n_int_x, n_int_y, n_int_z, n_channels)`` multichannel spline
        coefficient table.
    ratios : lib.FloatArray1D
        One scale factor per channel.

    Returns
    -------
    scaled : np.ndarray
        A new ``float32`` table; the input is not modified.

    Raises
    ------
    ValueError
        If ``coefficients`` is not a multichannel table, or if ``ratios`` does
        not have one entry per channel.
    """
    coeff = np.array(coefficients, dtype=np.float32, copy=True)
    if coeff.ndim != 5:
        raise ValueError(
            "scale_channel_blocks expects a multichannel coefficient table "
            "(64, n_int_x, n_int_y, n_int_z, n_channels)."
        )
    ratios = np.asarray(ratios, dtype=np.float32)
    if coeff.shape[-1] != len(ratios):
        raise ValueError(
            f"Got {len(ratios)} ratios but the coefficient table has "
            f"{coeff.shape[-1]} channels."
        )
    for c in range(coeff.shape[-1]):
        coeff[..., c] *= ratios[c]
    return coeff


def _photon_scales(calibration: dict, n_channels: int) -> np.ndarray:
    """Per-channel ``photon_scale`` as a length-``n_channels`` array.

    Accepts either a per-channel array or a single scalar (broadcast to every
    channel, i.e. the equal-brightness assumption of older calibrations)."""
    ps = np.asarray(calibration.get("photon_scale", 1.0), dtype=float).ravel()
    if ps.size == 1:
        ps = np.repeat(ps, n_channels)
    if ps.size != n_channels:
        raise ValueError(
            f"photon_scale has {ps.size} entries but the calibration has "
            f"{n_channels} channels."
        )
    return ps


def fit_spline_multichannel_ratiometric(
    movies: list,
    info: list[dict] | None = None,
    *,
    camera_infos: list[dict],
    identifications: pd.DataFrame,
    box: int,
    calibration: dict,
    photon_ratios: lib.FloatArray2D | None = None,
    mle: bool = False,
    progress: lib.Progress | Literal["console"] | None = None,
    apply_roi_residuals: bool = True,
    n_z_starts: int | None = None,
    use_gpu: bool | None = None,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    camera_calibrations: list[dict | None] | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Ratiometric multichannel spline fit with photon-ratio color assignment.

    Implements globLoc's ratiometric scheme (Li et al., Nat. Commun. 13, 3133,
    2022) on top of the existing ``spline-3d-multichannel`` model: for each
    candidate per-channel photon **ratio** (one per dye/color), the per-channel
    coefficient blocks are scaled by that ratio (see
    :func:`scale_channel_blocks`) and the channel-stacked spots are fit. Each
    spot is then assigned the ratio whose fit best explains the data (lowest
    residual / highest likelihood); the winning ratio index is the color.

    Selection uses the **least-squares** residual by default (``mle=False``).
    The maximum-likelihood chi-square can still be unavailable for a spot whose
    fit diverged, so when ``mle=True`` the ranking is restricted to converged
    fits. (Before the Numba CUDA port this was a much bigger effect: Gpufit
    abandoned any fit whose model rang negative, which was a large fraction of
    them - see ``splinefit.MU_FLOOR``.)

    Since v1.0.0: only the movies and their metadata are accepted
    positionally.

    Parameters
    ----------
    movies : list
        One movie per channel; ``movies[0]`` is the reference channel. As
        in :func:`fit_spline_multichannel`.
    info : list of dicts or None, optional
        Metadata of the reference channel's identifications (see
        :func:`identify`) or movie. Default is None, i.e., no earlier metadata,
        so the returned metadata holds only the entry of this step.
    camera_infos : list of dict
        One camera-info dict per channel.
    identifications : pd.DataFrame
        Detections in the reference channel.
    box : int
        Box side length (camera pixels), must match the calibration.
    calibration : dict
        A ``"spline-3d-multichannel"`` calibration (see ``picasso.spline``).
    photon_ratios : lib.FloatArray2D, optional
        ``(n_hypotheses, n_channels)`` candidate per-channel photon ratios,
        one row per dye/color. None (the default) takes them from the
        calibration's ``"photon_ratios"`` field. Only the relative per-channel
        values matter (the shared amplitude absorbs the overall scale).
    mle : bool, optional
        Use the Poisson maximum-likelihood estimator. Default False.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports the phases
        "Cutting spots" over the spots of all channels, then, for every
        hypothesis k of K, "Hypothesis k/K: fitting spots" over the
        molecules, and finally "Hypothesis k/K: computing spline CRLB"
        over the localizations assigned to each winning hypothesis.
        Default is None.
    apply_roi_residuals : bool, optional
        As in :func:`fit_spline_multichannel`. Default True.
    n_z_starts : int, optional
        Number of axial seeds, shared by every hypothesis so their scores stay
        comparable. None (the default) picks it from the calibration.
    use_gpu : bool or None, optional
        As in :func:`fit_spline_multichannel`.
    tolerance : float or None, optional
        Convergence criterion. None (the default) uses the fit's own.
    max_iterations : int or None, optional
        Maximum number of iterations per spot. None (the default) uses the
        fit's own.
    camera_calibrations : list of dict or None, optional
        One per-pixel sCMOS camera calibration per channel (from
        ``picasso.scmos`` or ``io.load_camera_calibration``), or None for none
        at all; individual entries may be None when only some channels sit on
        a characterized camera. Each channel's maps are cut at that channel's
        own mapped, rounded box origin, so a calibration follows its channel
        through the affine registration. Default None.

    Returns
    -------
    locs : pd.DataFrame
        The localizations, in the reference channel's coordinates, with an
        added integer ``color`` column (the winning ratio index) and
        per-channel photon columns ``photons_ch{c}`` (``photons`` is their
        sum).
    info : list of dicts
        Metadata of the localizations: ``info`` with an entry recording
        the fit appended (see ``lib.append_metadata``).

    Raises
    ------
    ValueError
        If the calibration is not ``"spline-3d-multichannel"``, if no
        ``photon_ratios`` are given or stored, or if the movie count or the
        ratio width disagrees with the calibration's channel count.

    References
    ----------
    Li, Y. et al. Global fitting for high-accuracy multi-channel
    single-molecule localization. Nat Commun 13, 3133 (2022).
    https://doi.org/10.1038/s41467-022-30719-4
    """
    photon_ratios, transforms, n_channels = _validate_ratiometric_inputs(
        calibration, photon_ratios, movies
    )

    identifications = multichannel_inbounds_ids(
        identifications, box, movies, transforms
    )
    with lib.tracked_progress(progress, "Fitting spots", "spot") as progress:
        locs = _fit_spline_multichannel_ratiometric(
            movies,
            camera_infos,
            identifications,
            box,
            calibration,
            photon_ratios,
            transforms,
            n_channels,
            mle,
            progress,
            apply_roi_residuals,
            n_z_starts,
            use_gpu,
            tolerance,
            max_iterations,
            camera_calibrations,
        )
    entry = _joint_fit_entry(
        "Fit multichannel spline",
        "spline-mle" if mle else "spline",
        camera_infos,
        calibration,
        box=box,
        link_photons="ratiometric",
        use_gpu=use_gpu,
        tolerance=tolerance,
        max_iterations=max_iterations,
        camera_calibrations=camera_calibrations,
        n_z_starts=n_z_starts,
        apply_roi_residuals=apply_roi_residuals,
    )
    entry["Photon ratios"] = np.asarray(photon_ratios).tolist()
    return locs, lib.append_metadata(info, entry)


def _fit_spline_multichannel_ratiometric(
    movies: list,
    camera_infos: list[dict],
    identifications: pd.DataFrame,
    box: int,
    calibration: dict,
    photon_ratios: lib.FloatArray2D,
    transforms: list,
    n_channels: int,
    mle: bool,
    progress: lib.Progress,
    apply_roi_residuals: bool,
    n_z_starts: int | None,
    use_gpu: bool | None,
    tolerance: float | None,
    max_iterations: int | None,
    camera_calibrations: list[dict | None] | None,
) -> pd.DataFrame:
    """The work of :func:`fit_spline_multichannel_ratiometric`, with the
    validated inputs and a normalized tracker."""
    spots, roi_residuals, variance, jacobians = get_spots_multichannel(
        movies,
        identifications,
        box,
        camera_infos,
        transforms,
        progress=progress,
        return_residuals=True,
        camera_calibrations=camera_calibrations,
        return_variance=True,
        return_jacobians=True,
    )
    if not apply_roi_residuals:
        roi_residuals = None
    n_hyp = len(photon_ratios)
    # Normalize each hypothesis so the shared amplitude keeps a total-photon
    # meaning; the ranking is unaffected by the overall scale.
    ratios_norm = photon_ratios / photon_ratios.sum(axis=1, keepdims=True)

    # Every hypothesis gets the same axial multi-start, so the scores that
    # rank them are comparable - a hypothesis must not win by having landed in
    # a better axial minimum by luck.
    if n_z_starts is None:
        n_z_starts = _default_n_z_starts(calibration)
    thetas, chis, scores, valid = _fit_ratiometric_hypotheses(
        spots,
        calibration,
        ratios_norm,
        mle,
        n_z_starts,
        roi_residuals,
        jacobians,
        tolerance,
        max_iterations,
        use_gpu,
        variance,
        progress,
    )

    # Per spot: the best VALID hypothesis (lowest residual / chi2), falling
    # back to the best finite score if none was flagged valid.
    best_k = np.argmin(np.where(valid, scores, np.inf), axis=0)
    none_valid = ~valid.any(axis=0)
    if none_valid.any():
        best_k[none_valid] = np.argmin(scores[:, none_valid], axis=0)

    em = camera_infos[0].get("Gain", 1) > 1
    parts = _assemble_ratiometric_locs(
        n_hyp,
        best_k,
        calibration,
        ratios_norm,
        identifications,
        thetas,
        chis,
        box,
        em,
        roi_residuals,
        jacobians,
        mle,
        variance,
        n_channels,
        spots,
        _reference_pixelsize(camera_infos),
        progress,
    )

    locs = pd.concat(parts) if parts else pd.DataFrame()
    if len(locs):
        locs.sort_values(by="frame", kind="quicksort", inplace=True)
    return locs


def _validate_ratiometric_inputs(
    calibration: dict,
    photon_ratios: lib.FloatArray2D | None,
    movies: list,
) -> tuple[lib.FloatArray2D, list, int]:
    """Validate and normalize ``fit_spline_multichannel_ratiometric``'s inputs.

    Parameters
    ----------
    calibration : dict
        A ``"spline-3d-multichannel"`` calibration.
    photon_ratios : lib.FloatArray2D or None
        Candidate per-channel photon ratios; None takes them from the
        calibration.
    movies : list
        One movie per channel.

    Returns
    -------
    photon_ratios : lib.FloatArray2D
        ``(n_hypotheses, n_channels)``, resolved from the calibration if not
        given, and cast to a 2D float array.
    transforms : list
        The calibration's channel transforms.
    n_channels : int
        Number of channels.

    Raises
    ------
    ValueError
        If the calibration is not ``"spline-3d-multichannel"``, if no
        photon ratios are available, or if the channel counts disagree.
    """
    if calibration.get("model") != "spline-3d-multichannel":
        raise ValueError(
            "fit_spline_multichannel_ratiometric requires a "
            "'spline-3d-multichannel' calibration."
        )
    if photon_ratios is None:
        photon_ratios = calibration.get("photon_ratios")
    if photon_ratios is None:
        raise ValueError(
            "No photon_ratios given and none stored in the calibration; "
            "provide a (n_hypotheses, n_channels) array of candidate ratios."
        )
    photon_ratios = np.atleast_2d(np.asarray(photon_ratios, dtype=np.float64))
    transforms = calibration["channel_transforms"]
    n_channels = len(transforms)
    if len(movies) != n_channels:
        raise ValueError(
            f"Got {len(movies)} channels but the calibration has "
            f"{n_channels} channel transforms."
        )
    if photon_ratios.shape[1] != n_channels:
        raise ValueError(
            f"photon_ratios has {photon_ratios.shape[1]} channels but the "
            f"calibration has {n_channels}."
        )
    return photon_ratios, transforms, n_channels


def _fit_ratiometric_hypotheses(
    spots: lib.FloatArray3D,
    calibration: dict,
    ratios_norm: lib.FloatArray2D,
    mle: bool,
    n_z_starts: int,
    roi_residuals: np.ndarray | None,
    jacobians: np.ndarray | None,
    tolerance: float | None,
    max_iterations: int | None,
    use_gpu: bool | None,
    variance: lib.FloatArray3D | None,
    progress: lib.Progress,
) -> tuple[list, list, np.ndarray, np.ndarray]:
    """Fit every photon-ratio hypothesis, keeping per-spot params and score.

    Parameters
    ----------
    spots : lib.FloatArray3D
        Channel-stacked spots in photons.
    calibration : dict
        A ``"spline-3d-multichannel"`` calibration.
    ratios_norm : lib.FloatArray2D
        ``(n_hypotheses, n_channels)`` photon ratios, each row summing
        to 1.
    mle : bool
        Use the Poisson maximum-likelihood estimator.
    n_z_starts : int
        Number of axial seeds, shared by every hypothesis.
    roi_residuals : np.ndarray or None
        Sub-pixel ROI offsets per spot and channel, or None.
    jacobians : np.ndarray or None
        Local Jacobians of the channel transforms, or None.
    tolerance : float or None
        Convergence criterion; None uses the fit's own.
    max_iterations : int or None
        Maximum number of iterations; None uses the fit's own.
    use_gpu : bool or None
        Fit on the GPU, the CPU, or (None) whichever is available.
    variance : lib.FloatArray3D or None
        Per-pixel sCMOS readout variance, laid out like ``spots``.
    progress : lib.Progress
        Normalized tracker; every hypothesis k of K is one phase,
        "Hypothesis k/K: fitting spots".

    Returns
    -------
    thetas : list of np.ndarray
        Fitted parameters per hypothesis.
    chis : list of np.ndarray
        Raw per-hypothesis chi-squares, kept for the saved column.
    scores : np.ndarray
        ``(n_hypotheses, n_spots)`` ranking score (chi-square, or inf where
        non-finite).
    valid : np.ndarray
        ``(n_hypotheses, n_spots)`` boolean mask of usable fits.
    """
    n_spots = len(spots)
    n_hyp = len(ratios_norm)
    thetas = []
    chis = []  # raw per-hypothesis chi-squares, kept for the saved column
    scores = np.full((n_hyp, n_spots), np.inf)
    valid = np.zeros((n_hyp, n_spots), dtype=bool)
    for k in range(n_hyp):
        calib_k = dict(calibration)
        calib_k["coefficients"] = scale_channel_blocks(
            calibration["coefficients"], ratios_norm[k]
        )
        params, chi_squares, converged, _n_it = _fit_spline_multistart(
            spots,
            calib_k,
            mle=mle,
            n_z_starts=n_z_starts,
            residuals=roi_residuals,
            jacobians=jacobians,
            tolerance=tolerance,
            max_iterations=max_iterations,
            use_gpu=use_gpu,
            variance=variance,
            progress=_LabeledProgress(
                progress, f"Hypothesis {k + 1}/{n_hyp}: "
            ),
        )
        thetas.append(params)
        chis.append(np.asarray(chi_squares))
        finite = np.isfinite(params).all(axis=1) & np.isfinite(chi_squares)
        # LSE is robust here; for MLE keep only converged fits since its
        # chi-square is unreliable on the frequent negative-curvature exits.
        valid[k] = finite & (converged if mle else True)
        scores[k] = np.where(finite, chi_squares, np.inf)
    return thetas, chis, scores, valid


def _assemble_ratiometric_locs(
    n_hyp: int,
    best_k: np.ndarray,
    calibration: dict,
    ratios_norm: lib.FloatArray2D,
    identifications: pd.DataFrame,
    thetas: list,
    chis: list,
    box: int,
    em: bool,
    roi_residuals: np.ndarray | None,
    jacobians: np.ndarray | None,
    mle: bool,
    variance: lib.FloatArray3D | None,
    n_channels: int,
    spots: np.ndarray,
    pixelsize: float,
    progress: lib.Progress,
) -> list:
    """Build localizations per winning-hypothesis group.

    Each group uses that hypothesis's (scaled) calibration for z-conversion
    and CRLB. Index-aligned column assignment keeps per-channel photons
    correct across the internal frame-sort of :func:`locs_from_fits_spline`.

    Parameters
    ----------
    n_hyp : int
        Number of photon-ratio hypotheses.
    best_k : np.ndarray
        Index of the winning hypothesis per spot.
    calibration : dict
        A ``"spline-3d-multichannel"`` calibration.
    ratios_norm : lib.FloatArray2D
        ``(n_hypotheses, n_channels)`` photon ratios, each row summing
        to 1.
    identifications : pd.DataFrame
        Detections in the reference channel, one per spot.
    thetas : list of np.ndarray
        Fitted parameters per hypothesis.
    chis : list of np.ndarray
        Chi-squares per hypothesis.
    box : int
        Box side length (camera pixels).
    em : bool
        Whether the camera uses EM gain.
    roi_residuals : np.ndarray or None
        Sub-pixel ROI offsets per spot and channel, or None.
    jacobians : np.ndarray or None
        Local Jacobians of the channel transforms.
    mle : bool
        Whether the maximum-likelihood estimator was used.
    variance : lib.FloatArray3D or None
        Per-pixel sCMOS readout variance, laid out like ``spots``.
    n_channels : int
        Number of channels.
    spots : np.ndarray
        Channel-stacked spots in photons.
    pixelsize : float
        Camera pixel size of the reference channel in nm.
    progress : lib.Progress
        Normalized tracker; every non-empty group of hypothesis k of K
        gets the phase "Hypothesis k/K: computing spline CRLB".

    Returns
    -------
    parts : list of pd.DataFrame
        One data frame per non-empty winning hypothesis.
    """
    parts = []
    for k in range(n_hyp):
        rows = np.where(best_k == k)[0]
        if len(rows) == 0:
            continue
        calib_k = dict(calibration)
        calib_k["coefficients"] = scale_channel_blocks(
            calibration["coefficients"], ratios_norm[k]
        )
        ids_k = identifications.iloc[rows]
        theta_k = np.asarray(thetas[k])[rows]
        locs_k = locs_from_fits_spline(
            ids_k,
            theta_k,
            box=box,
            em=em,
            calibration=calib_k,
            mle=mle,
            residuals=(None if roi_residuals is None else roi_residuals[rows]),
            jacobians=jacobians[rows],
            # The winning hypothesis's own score. Only for least squares:
            # under MLE this chi-square is a likelihood, and the frequent
            # negative-curvature exits make it unreliable anyway (see above).
            chi_square=(None if mle else chis[k][rows]),
            variance=(None if variance is None else variance[rows]),
            spots=spots[rows],
            pixelsize=pixelsize,
            progress=_LabeledProgress(
                progress, f"Hypothesis {k + 1}/{n_hyp}: "
            ),
        )
        amp = pd.Series(np.asarray(theta_k[:, 0]), index=ids_k.index)
        ps = _photon_scales(calib_k, n_channels)
        total = None
        for c in range(n_channels):
            pc = amp * float(ratios_norm[k, c]) * float(ps[c])
            locs_k[f"photons_ch{c}"] = pc.astype(np.float32)
            total = pc if total is None else total + pc
        locs_k["photons"] = total.astype(np.float32)
        locs_k["color"] = np.int32(k)
        parts.append(locs_k)
    return parts


def _split_fov_channel_affines(calibration: dict) -> list | None:
    """Region-local channel registration for a split-FOV calibration.

    Uses the stored ``channel_registration`` when present; otherwise derives it
    from the stored absolute ``channel_transforms`` and default ``regions`` so
    those calibrations can also be re-placed at fit time. Returns None if
    neither is available."""
    affines = calibration.get("channel_registration")
    if affines is not None:
        return [tform.from_dict(a) for a in affines]
    regions = calibration.get("regions")
    transforms = calibration.get("channel_transforms")
    if regions and transforms:
        return decompose_region_transforms(regions, transforms)
    return None


def split_fov_fit_geometry(
    calibration: dict, regions: list | None = None
) -> tuple[list, int, list]:
    """Where a split-FOV fit's channels sit, and how they map onto each other.

    The channels are placed at ``regions`` (e.g. the ROIs drawn for *this*
    data) when given, else at the calibration's own regions; the inter-channel
    affine is the same either way (see :func:`compose_region_transforms`).

    Parameters
    ----------
    calibration : dict
        Split-FOV spline calibration (``spline.calibrate_spline_split_fov``).
    regions : list, optional
        One ``[[y_min, x_min], [y_max, x_max]]`` per channel, reference first.

    Returns
    -------
    fit_regions : list
        Normalized channel rectangles actually in use.
    reference : int
        Index of the reference channel in ``fit_regions``/``transforms``.
    transforms : list
        One ``(2, 3)`` affine per channel mapping reference-channel
        coordinates into that channel, placed at ``fit_regions``.
    """
    if not calibration.get("split_fov"):
        raise ValueError(
            "A split-FOV fit requires a split-FOV calibration (built with "
            "spline.calibrate_spline_split_fov / a 'regions' argument)."
        )
    calib_regions = calibration.get("regions")
    if not calib_regions:
        raise ValueError("Split-FOV calibration is missing 'regions'.")
    n_channels = len(calib_regions)

    if regions is not None:
        if len(regions) != n_channels:
            raise ValueError(
                f"Got {len(regions)} regions but the calibration has "
                f"{n_channels} channels; draw one ROI per channel "
                "(reference first)."
            )
        fit_regions = [_normalize_rect(r) for r in regions]
        reference = 0  # fit-time ROIs are drawn reference-first
        affines = _split_fov_channel_affines(calibration)
        if affines is None:
            raise ValueError(
                "Calibration has no channel_registration to re-place at the "
                "given regions."
            )
        transforms = compose_region_transforms(fit_regions, affines)
    else:
        fit_regions = [_normalize_rect(r) for r in calib_regions]
        reference = int(calibration.get("reference", 0))
        transforms = [
            tform.from_dict(t) for t in calibration["channel_transforms"]
        ]
    if len(transforms) != n_channels:
        raise ValueError(
            f"Calibration has {n_channels} channels but {len(transforms)} "
            "channel transforms."
        )
    return fit_regions, reference, transforms


def confine_to_region(
    identifications: pd.DataFrame, region: list
) -> pd.DataFrame:
    """The detections inside one rectangle.

    Parameters
    ----------
    identifications : pd.DataFrame
        Detections with ``x`` and ``y`` columns.
    region : list
        A ``[[y_min, x_min], [y_max, x_max]]`` rectangle, in any corner order.

    Returns
    -------
    identifications : pd.DataFrame
        The rows inside it (upper bounds exclusive), re-indexed.
    """
    (y0, x0), (y1, x1) = _normalize_rect(region)
    x = np.asarray(identifications["x"], dtype=np.float64)
    y = np.asarray(identifications["y"], dtype=np.float64)
    inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    return identifications.iloc[np.flatnonzero(inside)].reset_index(drop=True)


def filter_linked_identifications_split_fov(
    identifications: pd.DataFrame,
    calibration: dict,
    box: int,
    regions: list | None = None,
    tol: float | None = None,
    progress: lib.Progress | Literal["console"] | None = None,
) -> tuple[pd.DataFrame, int, int]:
    """Split-FOV counterpart of :func:`filter_linked_identifications`.

    A split-FOV movie is identified as a whole, so one table holds the
    detections of every channel. They are split by region and paired across
    regions exactly as separate channel movies are, keeping only the
    reference-region detections found in *all* other regions - the molecules
    the joint fit can describe.

    Parameters
    ----------
    identifications : pd.DataFrame
        Movie-wide detections (all regions), as identified in the GUI.
    calibration : dict
        Split-FOV spline calibration.
    box : int
        Box side length; sets the default pairing radius (``1.5 * box``).
    regions : list, optional
        Channel ROIs for this data (reference first); see
        :func:`split_fov_fit_geometry`. None (the default) uses the
        calibration's own.
    tol : float, optional
        Largest distance (camera pixels) at which detections in two regions
        count as the same molecule. None (the default) uses ``1.5 * box``.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports one phase,
        "Linking channels", over the reference-region detections, as in
        :func:`filter_linked_identifications`. Default is None.

    Returns
    -------
    linked : pd.DataFrame
        The reference-region detections that link across all regions.
    n_kept, n_total : int
        Linked and total *reference-region* detections.
    """
    fit_regions, reference, transforms = split_fov_fit_geometry(
        calibration, regions
    )
    # reference first, as ``filter_linked_identifications`` expects; the
    # transforms already map reference coordinates into each region
    order = [reference] + [
        c for c in range(len(fit_regions)) if c != reference
    ]
    ids_per_region = [
        confine_to_region(identifications, fit_regions[c]) for c in order
    ]
    return filter_linked_identifications(
        ids_per_region,
        [transforms[c] for c in order],
        box,
        tol=tol,
        progress=progress,
    )


def fit_spline_split_fov(
    movie,
    info: list[dict] | None = None,
    *,
    camera_info: dict,
    identifications: pd.DataFrame,
    box: int,
    calibration: dict,
    regions: list | None = None,
    photon_ratios: lib.FloatArray2D | None = None,
    mle: bool = False,
    link_photons: bool = True,
    confine_to_reference: bool = True,
    progress: lib.Progress | Literal["console"] | None = None,
    apply_roi_residuals: bool = True,
    n_z_starts: int | None = None,
    use_gpu: bool | None = None,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    camera_calibration: dict | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Fit a split-FOV multichannel spline PSF from a *single* movie.

    The rectangular sub-regions of the movie are the channels. Global fit as
    in globLoc (Li et al., Nat. Commun. 13, 3133, 2022), for the
    single-camera split-FOV geometry.

    The calibration (built by
    :func:`picasso.spline.calibrate_spline_split_fov`) stores the
    *inter-channel* registration as region-local ``channel_registration``
    (see :func:`decompose_region_transforms`), independent of where the
    channels sit on the chip. This function repeats the one
    ``movie``/``camera_info`` once per channel and delegates to the standard
    multichannel fitters. The model is chosen exactly as in the GUI
    ``MultichannelSplineFitWorker``: ratiometric if photon ratios are
    present, otherwise the plain linked fit.

    Since v1.0.0: only the movie and its metadata are accepted
    positionally.

    Parameters
    ----------
    movie : LoadedMovie
        The single loaded movie.
    info : list of dicts or None, optional
        Metadata of the reference channel's identifications (see
        :func:`identify`) or movie. Default is None, i.e., no earlier metadata,
        so the returned metadata holds only the entry of this step.
    camera_info : dict
        Camera info of ``movie``.
    identifications : pd.DataFrame
        Detections; when ``confine_to_reference`` is True (default) they are
        filtered to the reference region so each molecule yields one spot
        that is mapped into the other regions via the transforms.
    box : int
        Box side length (camera pixels), must match the calibration.
    calibration : dict
        A split-FOV ``"spline-3d-multichannel"`` calibration.
    regions : list, optional
        The channel ROIs *for this data* (one ``[[y_min, x_min], [y_max,
        x_max]]`` per channel, reference first), e.g. re-drawn in the GUI.
        When given, the absolute channel transforms are rebuilt at these
        positions via the stored region-local affines - so the same
        calibration can be applied to data whose split sits at a different
        position. When omitted, the calibration's own ``regions`` (the
        calibration-time positions) are used.
    photon_ratios : lib.FloatArray2D, optional
        Candidate per-channel ratios for the ratiometric path (else taken from
        the calibration).
    mle : bool, optional
        Use the Poisson maximum-likelihood estimator. Default False.
    link_photons : bool, optional
        As in :func:`fit_spline_multichannel`. Default True.
    confine_to_reference : bool, optional
        Filter ``identifications`` to the reference region first. Default
        True.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports the phases
        of whichever multichannel fitter is chosen,
        :func:`fit_spline_multichannel` or
        :func:`fit_spline_multichannel_ratiometric`. Default is None.
    apply_roi_residuals : bool, optional
        As in :func:`fit_spline_multichannel`. Default True.
    n_z_starts : int, optional
        Number of axial seeds. None (the default) picks it from the
        calibration.
    use_gpu : bool or None, optional
        As in :func:`fit_spline_multichannel`.
    tolerance : float or None, optional
        Convergence criterion. None (the default) uses the fit's own.
    max_iterations : int or None, optional
        Maximum number of iterations per spot. None (the default) uses the
        fit's own.
    camera_calibration : dict or None, optional
        A per-pixel sCMOS camera calibration for the (single) camera. All
        split-FOV regions are read from one sensor and the maps are indexed by
        absolute frame coordinates, so the same full-frame calibration serves
        every region. Default None.

    Returns
    -------
    locs : pd.DataFrame
        The localizations, in the reference region's coordinates, as returned
        by whichever multichannel fitter was chosen.
    info : list of dicts
        Metadata of the localizations: ``info`` with an entry recording
        the fit, including the regions, appended (see
        ``lib.append_metadata``).

    References
    ----------
    Li, Y. et al. Global fitting for high-accuracy multi-channel
    single-molecule localization. Nat Commun 13, 3133 (2022).
    https://doi.org/10.1038/s41467-022-30719-4
    """
    fit_regions, reference, transforms = split_fov_fit_geometry(
        calibration, regions
    )
    n_channels = len(fit_regions)

    ids = identifications
    if confine_to_reference:
        ids = confine_to_region(ids, fit_regions[reference])

    # downstream fitters read channel_transforms off the calibration; hand them
    # the transforms placed at the regions actually in use
    calibration = dict(calibration)
    calibration["channel_transforms"] = list(transforms)

    movies = [movie] * n_channels
    camera_infos = [camera_info] * n_channels
    # Split-FOV is one physical camera, so every region reads the same maps;
    # _cut_map indexes them with absolute frame coordinates, which is exactly
    # what makes one full-frame calibration serve all regions.
    camera_calibrations = (
        None
        if camera_calibration is None
        else [camera_calibration] * n_channels
    )

    if (
        not link_photons
        and 2 <= n_channels <= precision._LINK_XYZ_MAX_CHANNELS
    ):
        locs, info = fit_spline_multichannel(
            movies,
            camera_infos=camera_infos,
            identifications=ids,
            box=box,
            calibration=calibration,
            mle=mle,
            link_photons=False,
            progress=progress,
            apply_roi_residuals=apply_roi_residuals,
            n_z_starts=n_z_starts,
            use_gpu=use_gpu,
            tolerance=tolerance,
            max_iterations=max_iterations,
            camera_calibrations=camera_calibrations,
            info=info,
        )
    elif (
        photon_ratios is not None
        or calibration.get("photon_ratios") is not None
    ):
        locs, info = fit_spline_multichannel_ratiometric(
            movies,
            camera_infos=camera_infos,
            identifications=ids,
            box=box,
            calibration=calibration,
            photon_ratios=photon_ratios,
            mle=mle,
            progress=progress,
            apply_roi_residuals=apply_roi_residuals,
            n_z_starts=n_z_starts,
            use_gpu=use_gpu,
            tolerance=tolerance,
            max_iterations=max_iterations,
            camera_calibrations=camera_calibrations,
            info=info,
        )
    else:
        locs, info = fit_spline_multichannel(
            movies,
            camera_infos=camera_infos,
            identifications=ids,
            box=box,
            calibration=calibration,
            mle=mle,
            link_photons=link_photons,
            progress=progress,
            apply_roi_residuals=apply_roi_residuals,
            n_z_starts=n_z_starts,
            use_gpu=use_gpu,
            tolerance=tolerance,
            max_iterations=max_iterations,
            camera_calibrations=camera_calibrations,
            info=info,
        )
    return locs, _record_regions(
        info, fit_regions, reference, confine_to_reference
    )


# ----------------------------------------------------------------------
# Independent (per channel / per region) fitting
#
# The counterpart of the joint fits above: every channel - a separate movie,
# or one region of a split field of view - is fitted entirely on its own,
# with its own fitting method and its own calibrations, and comes out as its
# own set of localizations. Nothing is shared, nothing is linked and no
# channel registration is needed; the channels are connected afterwards (e.g.
# by aligning them in Picasso: Render).
#
# The trade-off against the global fit is deliberate: a joint fit reaches a
# better precision by tying the channels to one position, but it needs a
# registration, keeps only the molecules detected in *every* channel and
# exists for two fitting models only. Fitting independently costs that
# precision and gives back every detection, every fitting method and a
# per-channel choice of PSF / z calibration.
# ----------------------------------------------------------------------


def _per_channel_arg(value: object, n_channels: int, name: str) -> list:
    """One value of ``value`` per channel.

    A list or tuple is used as-is (and must have one entry per channel);
    anything else - including a calibration ``dict`` - is one setting shared
    by every channel and is broadcast.
    """
    if isinstance(value, (list, tuple)):
        if len(value) != n_channels:
            raise ValueError(
                f"{name} has {len(value)} entries but there are "
                f"{n_channels} channels; pass one per channel or a single "
                "value for all of them."
            )
        return list(value)
    return [value] * n_channels


class _LabeledProgress:
    """A view of a normalized progress tracker that prefixes the label of
    every phase started through it, e.g. ``"Channel 2/3: "`` turns
    "Fitting spots" into "Channel 2/3: fitting spots".

    Implements the ``lib.Progress`` interface by delegation. :meth:`close`
    does nothing: the wrapped tracker belongs to the caller, and so a
    function handed this view never ends the caller's reporting.
    """

    def __init__(self, progress: lib.Progress, prefix: str) -> None:
        self._progress = progress
        self._prefix = prefix

    def set_value(self, value: int) -> None:
        self._progress.set_value(value)

    def setMaximum(self, maximum: int) -> None:
        self._progress.setMaximum(maximum)

    def maximum(self) -> int:
        return self._progress.maximum()

    def zero_progress(self, description: str | None = None, **kwargs) -> None:
        if description:
            description = (
                self._prefix + description[:1].lower() + description[1:]
            )
        self._progress.zero_progress(description, **kwargs)

    def close(self) -> None:
        pass


def _check_single_channel_calibration(
    spline_calibration: dict | None, channel: int
) -> None:
    """Reject a joint multichannel calibration in an independent fit.

    A ``spline-3d-multichannel`` calibration describes several channels at
    once and only means anything to the global fit; fitting one channel
    against it would silently use the reference channel's PSF everywhere.
    """
    if not isinstance(spline_calibration, dict):
        return
    if spline_calibration.get("model") == "spline-3d-multichannel":
        raise ValueError(
            f"Channel {channel} was given a 'spline-3d-multichannel' "
            "calibration, which describes all channels at once and belongs "
            "to the joint "
            "fit (fit_spline_multichannel / fit_spline_split_fov). Fitting "
            "the channels independently needs one single-channel spline "
            "calibration per channel."
        )


def region_label(index: int) -> str:
    """How a split-FOV region is named on screen and in its output files.

    The first region is the reference channel, the rest are numbered.

    Parameters
    ----------
    index : int
        Index of the region, the reference first.

    Returns
    -------
    label : str
        ``"ref"`` for the reference region, else ``"ch{index}"``.
    """
    return "ref" if index == 0 else f"ch{index}"


def region_movie_info(info: list[dict], region: list) -> list[dict]:
    """Movie metadata describing one region of a split field of view.

    The region is a movie in its own right once its localizations have been
    moved into its own coordinates (see
    :func:`locs_to_region_coordinates`), so its width and height are the
    region's rather than the sensor's. Where it sat on the sensor is kept in
    ``"Region"``, so the original position is recoverable.

    Parameters
    ----------
    info : list of dict
        The movie's metadata, as loaded by ``picasso.io.load_movie``.
    region : list
        A ``[[y_min, x_min], [y_max, x_max]]`` rectangle, in any corner
        order.

    Returns
    -------
    info : list of dict
        A copy with the last entry's ``"Width"`` / ``"Height"`` set to the
        region size and ``"Region"`` recording the rectangle.
    """
    (y0, x0), (y1, x1) = _normalize_rect(region)
    new_info = [dict(_) for _ in info]
    new_info[-1] = new_info[-1] | {
        "Width": int(x1 - x0),
        "Height": int(y1 - y0),
        "Region": [[y0, x0], [y1, x1]],
    }
    return new_info


def locs_to_region_coordinates(
    locs: pd.DataFrame, region: list, pixelsize: float
) -> pd.DataFrame:
    """Move localizations into one region's own coordinate frame.

    Subtracts the region's top-left corner from ``x`` and ``y``, so that a
    region of a split field of view becomes a stand-alone channel starting at
    the origin - which is what makes the regions overlay each other when they
    are loaded side by side in Picasso: Render.

    Parameters
    ----------
    locs : pd.DataFrame
        Localizations with ``x`` and ``y`` columns (nm), in sensor
        coordinates.
    region : list
        A ``[[y_min, x_min], [y_max, x_max]]`` rectangle (camera pixels),
        in any corner order.
    pixelsize : float
        Camera pixel size in nm.

    Returns
    -------
    locs : pd.DataFrame
        A copy with ``x`` and ``y`` shifted by the region's origin.
    """
    x0, y0 = _region_origin_xy(region) * float(pixelsize)
    shifted = locs.copy()
    shifted["x"] = (np.asarray(locs["x"], dtype=np.float64) - x0).astype(
        np.float32
    )
    shifted["y"] = (np.asarray(locs["y"], dtype=np.float64) - y0).astype(
        np.float32
    )
    return shifted


def split_locs_by_region(
    locs: pd.DataFrame,
    regions: list,
    to_local: bool = True,
    *,
    pixelsize: float,
) -> list[pd.DataFrame]:
    """Split localizations by the region of the sensor they fall in.

    The localization counterpart of :func:`confine_to_region`: a fit run over
    a whole split-FOV movie is separated into one table per region. Regions
    are matched in the order given, and a localization in none of them is
    dropped.

    Parameters
    ----------
    locs : pd.DataFrame
        Localizations with ``x`` and ``y`` columns (nm), in sensor
        coordinates.
    regions : list
        One ``[[y_min, x_min], [y_max, x_max]]`` rectangle per region
        (camera pixels).
    to_local : bool, optional
        Move each region's localizations into its own coordinate frame
        (default True, see :func:`locs_to_region_coordinates`). False keeps
        them in sensor coordinates.
    pixelsize : float
        Camera pixel size in nm.

    Returns
    -------
    locs_per_region : list of pd.DataFrame
        One table per region, in the order the regions were given.
    """
    pixelsize = float(pixelsize)
    per_region = []
    for region in regions:
        (y0, x0), (y1, x1) = _normalize_rect(region)
        region_nm = [
            [y0 * pixelsize, x0 * pixelsize],
            [y1 * pixelsize, x1 * pixelsize],
        ]
        region_locs = confine_to_region(locs, region_nm)
        if to_local:
            region_locs = locs_to_region_coordinates(
                region_locs, region, pixelsize
            )
        per_region.append(region_locs)
    return per_region


def fit_independent(
    movies: list,
    infos: list[list[dict] | None] | None = None,
    *,
    camera_infos: list[dict] | dict,
    identifications: list[pd.DataFrame],
    box: int,
    fitting_method: str | list[str] = "gausslq",
    eps: float | list | None = None,
    max_it: int | list | None = None,
    spline_calibration: dict | list | None = None,
    vectorfit_parameters: dict | list | None = None,
    camera_calibration: dict | list | None = None,
    parallel: bool = True,
    progress: lib.Progress | Literal["console"] | None = None,
    abort_callback: Callable[[], bool] | None = None,
) -> list[tuple[pd.DataFrame, list[dict]]] | None:
    """Fit several channels independently, one single-channel fit each.

    The alternative to the joint fits (:func:`fit_spline_multichannel`,
    :func:`fit_gauss_multichannel`): no registration is needed, every
    detection is fitted, and each channel may use a different fitting method
    and its own calibrations. The channels come out unlinked, in their own
    coordinates, to be connected afterwards.

    Since v1.0.0: only the movies and their metadata are accepted
    positionally.

    Parameters
    ----------
    movies : list
        One movie per channel, as loaded by ``picasso.io.load_movie``.
    infos : list or None, optional
        Metadata of each channel's identifications (see :func:`identify`) or
        movie, or None. Default is None, i.e., no earlier metadata, so each
        channel's returned metadata holds only the entry of the fit.
    camera_infos : list of dict or dict
        One camera-info dict per channel, or a single one shared by all.
    identifications : list of pd.DataFrame
        That channel's own detections, one table per channel (e.g. from
        :func:`identify` run on each movie).
    box : int
        Box side length (camera pixels), shared by the channels.
    fitting_method : str or list of str, optional
        Any of ``FIT_METHODS``, either one for all channels or one per
        channel. Default "gausslq".
    eps, max_it : float, int, list or None, optional
        Convergence criterion and iteration cap, per channel or shared. See
        :func:`fit`.
    spline_calibration : dict, list or None, optional
        A single-channel spline PSF calibration per channel, or one shared by
        all. A joint ``"spline-3d-multichannel"`` calibration is rejected -
        it belongs to :func:`fit_spline_multichannel`.
    vectorfit_parameters : dict, list or None, optional
        Settings of the "vectorfit" method (see :func:`fit`) per channel, or
        one set shared by all.
    camera_calibration : dict, list or None, optional
        Per-pixel sCMOS calibration per channel, or one shared by all. Each
        must match the shape of its own movie.
    parallel : bool, optional
        Whether to fit on a pool of workers, as in :func:`fit`. Default
        True.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports the phases of
        :func:`fit` for every channel c of C, labeled "Channel c/C: ...",
        e.g. "Channel 2/3: fitting spots". Default is None.
    abort_callback : callable or None, optional
        Called with no arguments; returning True aborts. The whole batch then
        returns None.

    Returns
    -------
    results : list of (pd.DataFrame, list of dicts) or None
        One ``(locs, info)`` pair per channel, in the order given, where
        ``info`` is the channel's metadata with the fit recorded as in
        :func:`fit`, including the ``"Fit mode"`` and the ``"Channel"``.
        None if the fit was aborted.
    """
    n_channels = len(movies)
    if len(identifications) != n_channels:
        raise ValueError(
            f"{len(identifications)} identification tables for "
            f"{n_channels} movies; pass one per channel."
        )
    if infos is None:
        infos = [None] * n_channels
    if len(infos) != n_channels:
        raise ValueError(
            f"{len(infos)} metadata lists for {n_channels} movies; pass one "
            "per channel."
        )
    camera_infos = _per_channel_arg(camera_infos, n_channels, "camera_infos")
    methods = _per_channel_arg(fitting_method, n_channels, "fitting_method")
    epss = _per_channel_arg(eps, n_channels, "eps")
    max_its = _per_channel_arg(max_it, n_channels, "max_it")
    splines = _per_channel_arg(
        spline_calibration, n_channels, "spline_calibration"
    )
    cameras = _per_channel_arg(
        camera_calibration, n_channels, "camera_calibration"
    )
    vectorfits = _per_channel_arg(
        vectorfit_parameters, n_channels, "vectorfit_parameters"
    )
    for c in range(n_channels):
        _check_single_channel_calibration(splines[c], c)
    results = []
    with lib.tracked_progress(progress, "Fitting spots", "spot") as progress:
        for c in range(n_channels):
            locs, info = fit(
                movies[c],
                infos[c],
                camera_info=camera_infos[c],
                identifications=identifications[c],
                box=box,
                fitting_method=methods[c],
                eps=epss[c],
                max_it=max_its[c],
                spline_calibration=splines[c],
                vectorfit_parameters=vectorfits[c],
                camera_calibration=cameras[c],
                parallel=parallel,
                progress=_LabeledProgress(
                    progress, f"Channel {c + 1}/{n_channels}: "
                ),
                abort_callback=abort_callback,
            )
            if locs is None:  # aborted
                return None
            # the entry of the fit, which is a new dict
            info[-1].update(
                {
                    "Fit mode": FIT_MODE_INDEPENDENT,
                    "Channel": c,
                    "Channels": n_channels,
                }
            )
            results.append((locs, info))
    return results


def fit_split_fov_independent(
    movie,
    info: list[dict] | None = None,
    *,
    camera_info: dict,
    identifications: pd.DataFrame,
    box: int,
    regions: list,
    fitting_method: str | list[str] = "gausslq",
    to_local: bool = True,
    eps: float | list | None = None,
    max_it: int | list | None = None,
    spline_calibration: dict | list | None = None,
    vectorfit_parameters: dict | list | None = None,
    camera_calibration: dict | None = None,
    lateral_transforms: dict | list | str | None = None,
    parallel: bool = True,
    progress: lib.Progress | Literal["console"] | None = None,
    abort_callback: Callable[[], bool] | None = None,
) -> list[tuple[pd.DataFrame, list[dict]]] | None:
    """Fit each region of a split field of view independently.

    The split-FOV counterpart of :func:`fit_independent`: the regions of one
    movie are the channels, so each region's detections are fitted on their
    own - with that region's own fitting method and calibration - and come
    out as a stand-alone set of localizations in the region's own
    coordinates.

    Since v1.0.0: only the movie and its metadata are accepted
    positionally.

    Parameters
    ----------
    movie : LoadedMovie
        The movie holding all regions.
    info : list of dict or None, optional
        The metadata of the movie or of the identifications (see
        :func:`identify`). When given, it is adapted to each region (see
        :func:`region_movie_info`) and the region's fit is appended to it,
        so that what comes back is ready to save.
    camera_info : dict
        Camera information; one camera images every region.
    identifications : pd.DataFrame
        Detections over the whole sensor (e.g. from :func:`identify` with
        the regions as its ROIs); they are split by region here.
    box : int
        Box side length (camera pixels).
    regions : list
        One ``[[y_min, x_min], [y_max, x_max]]`` rectangle per region, the
        first being the reference region.
    fitting_method : str or list of str, optional
        Any of ``FIT_METHODS``, either one for all regions or one per
        region. Default "gausslq".
    to_local : bool, optional
        Move each region's localizations into its own coordinate frame
        (default True). False keeps them in sensor coordinates.
    eps, max_it, spline_calibration, vectorfit_parameters : optional
        Per region or shared, as in :func:`fit_independent`.
    camera_calibration : dict or None, optional
        Per-pixel sCMOS calibration for the (single) camera, covering the
        full frame. Default None.
    lateral_transforms : dict, list, str or None, optional
        Lateral (x, y) corrections applied to the localizations of every
        region after its fit, in sensor coordinates, and recorded in an
        entry of their own, as in :func:`fit`. Default None.
    parallel : bool, optional
        Whether to fit on a pool of workers, as in :func:`fit`. Default
        True.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports the phases of
        :func:`fit` for every region r of R, labeled "Region r/R: ...",
        e.g. "Region 2/3: fitting spots". Default is None.
    abort_callback : callable or None, optional
        Called with no arguments; returning True aborts. The whole batch then
        returns None.

    Returns
    -------
    results : list of (pd.DataFrame, list of dict) or None
        One ``(locs, info)`` pair per region, in the order the regions were
        given. ``info`` ends with that region's fit metadata and, when
        ``movie_info`` was passed, starts with it, adapted to the region.
        None if the fit was aborted.
    """
    n_regions = len(regions)
    if not n_regions:
        raise ValueError("fit_split_fov_independent needs at least one region")
    methods = _per_channel_arg(fitting_method, n_regions, "fitting_method")
    epss = _per_channel_arg(eps, n_regions, "eps")
    max_its = _per_channel_arg(max_it, n_regions, "max_it")
    splines = _per_channel_arg(
        spline_calibration, n_regions, "spline_calibration"
    )
    vectorfits = _per_channel_arg(
        vectorfit_parameters, n_regions, "vectorfit_parameters"
    )
    for c in range(n_regions):
        _check_single_channel_calibration(splines[c], c)
    fits = []
    with lib.tracked_progress(progress, "Fitting spots", "spot") as progress:
        for c, region in enumerate(regions):
            locs, region_info = fit(
                movie,
                (None if info is None else region_movie_info(info, region)),
                camera_info=camera_info,
                identifications=confine_to_region(identifications, region),
                box=box,
                fitting_method=methods[c],
                eps=epss[c],
                max_it=max_its[c],
                spline_calibration=splines[c],
                vectorfit_parameters=vectorfits[c],
                camera_calibration=camera_calibration,
                lateral_transforms=lateral_transforms,
                parallel=parallel,
                progress=_LabeledProgress(
                    progress, f"Region {c + 1}/{n_regions}: "
                ),
                abort_callback=abort_callback,
            )
            if locs is None:  # aborted
                return None
            fits.append((locs, region_info))
    results = []
    for c, (region, (locs, region_info)) in enumerate(zip(regions, fits)):
        if to_local:
            locs = locs_to_region_coordinates(
                locs, region, camera_info["Pixelsize"]
            )
        # the entry of the fit (before that of the lateral corrections, if
        # any), which is a new dict
        _fit_entry(region_info).update(
            {
                "Fit mode": FIT_MODE_INDEPENDENT,
                "Channel": c,
                "Channels": n_regions,
                "Region": _normalize_rect(region),
                "Region coordinates": "region" if to_local else "sensor",
            }
        )
        results.append((locs, region_info))
    return results


def _fit2d_avg(
    spots: lib.FloatArray3D,
    identifications: pd.DataFrame,
    box: int,
    em: bool,
    parallel: bool = True,
    progress: lib.Progress | None = None,
    abort_callback: Callable[[], bool] | None = None,
    variance: lib.FloatArray3D | None = None,
    *,
    pixelsize: float,
) -> pd.DataFrame | None:
    """Take localizations at the average value of the spots, see
    ``fit`` for more details. ``pixelsize`` (nm) converts the result
    to nm; ``progress`` (a normalized tracker, or None) gets the "Fitting
    spots" phase."""
    progress = lib.normalize_progress(progress)
    N = len(identifications)
    if parallel:
        lib.start_phase(progress, "Fitting spots", N, unit="spot")
        fs = avgroi.fit_spots_async(spots)
        theta = _process_fitting_futures(fs, N, progress, abort_callback)
        if theta is None:
            return
    else:
        # starts and ends its own "Fitting spots" phase
        theta = avgroi.fit_spots(spots, progress, abort_callback)
        if theta is None:
            return None
    locs = avgroi.locs_from_fits(
        identifications,
        theta,
        box,
        em,
        readout_variance=_mean_readout_variance(variance),
        pixelsize=pixelsize,
    )
    return locs


def _fit2d_phasor(
    spots: lib.FloatArray3D,
    identifications: pd.DataFrame,
    em: bool,
    variance: lib.FloatArray3D | None,
    calibration: dict | None,
    parallel: bool,
    progress: lib.Progress | None,
    abort_callback: Callable[[], bool] | None,
    *,
    pixelsize: float,
    fit_stats: dict | None = None,
) -> pd.DataFrame | None:
    """Phasor localization of the spots, see ``fit``; ``progress`` (a
    normalized tracker, or None) gets the "Fitting spots" phase. With a
    phasor ``calibration``, the number of localizations outside its z
    range goes into ``fit_stats``."""
    theta = phasor.fit_spots(
        spots,
        em=em,
        variance=variance,
        parallel=parallel,
        progress=progress,
        abort_callback=abort_callback,
    )
    if theta is None:
        return None
    locs, n_outside = _locs_from_fits_phasor(
        identifications, theta, pixelsize=pixelsize, calibration=calibration
    )
    if calibration is not None and fit_stats is not None:
        fit_stats["Outside calibrated z range"] = int(n_outside)
    return locs


def _locs_from_fits_phasor(
    identifications: pd.DataFrame,
    theta: lib.FloatArray2D,
    *,
    pixelsize: float,
    calibration: dict | None = None,
) -> tuple[pd.DataFrame, int]:
    """Localizations (lengths in nm) from the phasor estimates ``theta``
    (``picasso.fitting.phasor.COLUMNS``) of the spots cut at
    ``identifications``, and the number left out because their magnitude
    ratio lies outside the z range of ``calibration``. Spots without a
    finite estimate (e.g., an empty box) are left out too, uncounted:
    they could not be saved (``lib.ensure_sanity``)."""
    col = phasor.COLUMNS.index
    columns = {
        "frame": identifications["frame"].to_numpy().astype(np.uint32),
        # offsets from the center pixel, which the identification is at
        "x": theta[:, col("x")] + identifications["x"].to_numpy(),
        "y": theta[:, col("y")] + identifications["y"].to_numpy(),
        "photons": theta[:, col("photons")].astype(np.float32),
        "bg": theta[:, col("bg")].astype(np.float32),
        "lpx": np.sqrt(theta[:, col("var_x")]),
        "lpy": np.sqrt(theta[:, col("var_y")]),
        "phasor_magnitude_x": theta[:, col("magnitude_x")].astype(np.float32),
        "phasor_magnitude_y": theta[:, col("magnitude_y")].astype(np.float32),
        **lib.net_gradient_column(identifications),
    }
    _lengths_to_nm(columns, pixelsize)
    n_outside = 0
    if calibration is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = theta[:, col("magnitude_x")] / theta[:, col("magnitude_y")]
        z = zfit._phasor_z(ratio, calibration)
        lpz = zfit._phasor_lpz(
            z, np.sqrt(theta[:, col("var_log_ratio")]), calibration
        )
        factor = float(calibration["Magnification factor"])
        columns["z"] = (z * factor).astype(np.float32)
        columns["lpz"] = (lpz * factor).astype(np.float32)
        n_outside = int(np.count_nonzero(np.isfinite(ratio) & np.isnan(z)))
    if "n_id" in identifications.columns:
        columns["n_id"] = identifications["n_id"].to_numpy().astype(np.uint32)
    locs = pd.DataFrame(columns)
    values = locs.drop(columns="frame").to_numpy(dtype=np.float64)
    locs = locs[np.isfinite(values).all(axis=1)]
    locs = locs.sort_values(
        by="n_id" if "n_id" in locs.columns else "frame", kind="stable"
    )
    if calibration is not None:
        # after the fit, as for a spline calibration
        locs = lib.apply_lateral_transforms(locs, calibration)
    return locs.reset_index(drop=True), n_outside


def _vectorfit_estimate_info(estimate: dict) -> dict:
    """Metadata of a VectorFit aberration estimate (see
    ``vectorfit_aberrations.estimate_aberrations``): the estimated
    Legendre coefficients in nm, keyed by ``vectorfit.LEGENDRE_LABELS``,
    and how the estimation went."""
    return {
        vectorfit.ESTIMATED_ABERRATIONS_KEY: {
            label: round(float(value), 4)
            for label, value in zip(
                vectorfit.LEGENDRE_LABELS, estimate["gammas"]
            )
        },
        "VectorFit aberration estimation spots used": int(
            len(estimate["indices"])
        ),
        "VectorFit aberration estimation iterations": int(
            estimate["iterations"]
        ),
        "VectorFit aberration estimation converged": bool(
            estimate["converged"]
        ),
    }


def _fit2d_vectorfit(
    spots: lib.FloatArray3D,
    identifications: pd.DataFrame,
    em: bool,
    parameters: dict,
    pixelsize: float,
    image_shape: tuple[int, int],
    tolerance: float | None = None,
    max_iterations: int | None = None,
    parallel: bool = True,
    use_gpu: bool = False,
    progress: lib.Progress | None = None,
    abort_callback: Callable[[], bool] | None = None,
    fit_stats: dict | None = None,
) -> pd.DataFrame | None:
    """Fit a vectorial PSF model with VectorFit, on the GPU if
    ``use_gpu``, see ``fit`` for more details. On the CPU VectorFit runs
    its own threads, so ``parallel`` only chooses between all of them and
    one. ``progress`` (a normalized tracker, or None) gets the "Fitting
    spots" phase, preceded by "Estimating aberrations" if
    ``parameters["Estimate aberrations"]``; the estimate is then recorded
    in ``fit_stats`` (see ``_vectorfit_estimate_info``). Returns None if
    ``abort_callback`` asked to stop."""
    gammas = None
    if parameters["Estimate aberrations"]:
        from . import vectorfit_aberrations

        estimate = vectorfit_aberrations.estimate_aberrations(
            spots,
            vectorfit.box_centers(identifications),
            parameters=parameters,
            pixelsize=pixelsize,
            image_shape=image_shape,
            n_spots=parameters["Aberration estimation spots"],
            tolerance=tolerance,
            max_iterations=max_iterations,
            max_total_iterations=parameters[
                "Aberration estimation max total iterations"
            ],
            tolerance_total=parameters[
                "Aberration estimation total tolerance"
            ],
            max_global_iterations=parameters[
                "Aberration estimation max global iterations"
            ],
            n_threads=lib.n_workers() if parallel else 1,
            use_gpu=use_gpu,
            progress=progress,
            abort_callback=abort_callback,
        )
        if estimate is None:
            return None
        gammas = estimate["gammas"]
        if fit_stats is not None:
            fit_stats.update(_vectorfit_estimate_info(estimate))
    result = vectorfit.fit_spots(
        spots,
        identifications,
        parameters=parameters,
        pixelsize=pixelsize,
        image_shape=image_shape,
        tolerance=tolerance,
        max_iterations=max_iterations,
        n_threads=lib.n_workers() if parallel else 1,
        use_gpu=use_gpu,
        progress=progress,
        abort_callback=abort_callback,
        gammas=gammas,
    )
    if result is None:
        return None
    return vectorfit.locs_from_fits(
        identifications,
        result,
        pixelsize=pixelsize,
        em=em,
        discard_outliers=parameters["Discard outliers"],
        mirror_z=parameters["Mirror z after fitting"],
        spots=spots,
    )


def _process_fitting_futures(
    fs: list[Future],
    N: int,
    progress: lib.Progress,
    abort_callback: Callable[[], bool] | None = None,
) -> lib.FloatArray2D | None:
    """Wait for the tasks of ``avgroi.fit_spots_async``,
    reporting the spots of the finished tasks to the running phase of
    ``progress`` (a normalized tracker) and ending it at ``N``. Returns
    None if ``abort_callback`` asked to stop; the pending tasks are
    canceled then, and on any exception (e.g. ``lib.OperationCanceled``)."""
    completed = False
    try:
        while True:
            # polled before the completion check, as in _identify_threaded
            if callable(abort_callback) and abort_callback():
                return None
            done, pending = wait_futures(fs, timeout=0.2)
            if not pending:
                break
            progress.set_value(sum(len(f.result()) for f in done))
        theta = avgroi.fits_from_futures(fs)
        completed = True
    finally:
        if not completed:
            for f in fs:
                f.cancel()
    progress.set_value(N)
    return theta


# ----------------------------------------------------------------------
# Multi-emitter fitting
#
# Whole frames are fitted with all their emitters at once, so that spots
# closer than about 2 PSF sigma are localized separately rather than
# merged into one biased localization: the 3D-DAOSTORM analysis of Babcock,
# Sigal & Zhuang (2012), run by ``picasso.fitting.residualfit``.
# ----------------------------------------------------------------------

#: Most frames sampled to estimate the PSF sigma of a movie.
_PSF_SIGMA_SAMPLE_FRAMES = 200
#: Provisional PSF sigma (camera pixels) the emitters for the estimate are
#: first found with.
_PSF_SIGMA_START = 0.9
#: Fewest isolated, well fitted emitters the estimate needs.
_PSF_SIGMA_MIN_SPOTS = 10
#: p-value of the chi-square test an emitter must pass to count as well
#: fitted in the estimate.
_PSF_SIGMA_P_VALUE = 0.01


def _checked_psf_sigma(sigma, psf_model: str) -> float | None:
    """``MultiEmitterParameters.psf_sigma`` as a float, or None,
    checked."""
    if sigma is None:
        return None
    if not _is_positive_number(sigma) or not np.isfinite(sigma):
        raise ValueError(
            "psf_sigma must be None (estimated from the movie) or a "
            f"positive number of nm, got {sigma!r}."
        )
    if psf_model == "spline":
        raise ValueError(
            "psf_sigma does not apply to psf_model='spline', which "
            "takes its PSF from the spline calibration."
        )
    return float(sigma)


def _checked_peak_search_z(search_z) -> tuple[float, ...]:
    """``MultiEmitterParameters.peak_search_z`` as a tuple of floats,
    checked; a single number is taken as one."""
    given = search_z
    if isinstance(search_z, (int, float, np.number)) and not isinstance(
        search_z, (bool, np.bool_)
    ):
        search_z = (search_z,)
    try:
        values = tuple(float(z) for z in search_z)
    except (TypeError, ValueError):
        values = ()
    if (
        not values
        or any(isinstance(z, (bool, np.bool_)) for z in search_z)
        or not all(np.isfinite(values))
    ):
        raise ValueError(
            "peak_search_z must be one or more finite numbers of nm, "
            f"got {given!r}."
        )
    return values


def _checked_fit_region_size(size, psf_model: str) -> int | None:
    """``MultiEmitterParameters.fit_region_size`` as an int, or None,
    checked."""
    if size is None:
        return None
    if (
        isinstance(size, (bool, np.bool_))
        or not isinstance(size, (int, np.integer))
        or size < 3
    ):
        raise ValueError(
            "fit_region_size must be None (from the calibration) "
            f"or an integer of at least 3 pixels, got {size!r}."
        )
    if psf_model != "spline":
        raise ValueError(
            "fit_region_size applies to psf_model='spline' only; "
            "the Gaussian models take their region from the PSF "
            "sigma."
        )
    return int(size)


@dataclass(frozen=True, kw_only=True)
class MultiEmitterParameters:
    """Settings of the multi-emitter fitting, see
    :func:`localize_multi_emitter`.

    The defaults are those of 3D-DAOSTORM (Babcock et al., 2012) in its
    reference implementation, storm-analysis, except ``snr_threshold``.
    All arguments are keyword-only.

    Parameters
    ----------
    psf_model : {"fixed", "spherical", "elliptical", "spline"}, optional
        The PSF of each emitter. The Gaussian models differ in its sigma:
        "fixed" (the default) is the same for every emitter,
        ``psf_sigma``; "spherical" fits one sigma per emitter, the same in
        x and y; "elliptical" fits a sigma in x and one in y per emitter,
        e.g., for astigmatic 3D data, whose z an astigmatic calibration
        then gives (see :func:`localize_multi_emitter`). These are the
        storm-analysis models ``2dfixed``, ``2d`` and ``3d``. A fitted
        sigma stays within 0.5 to 5 times ``psf_sigma``. "spline" is an
        experimental PSF from a spline calibration (Babcock & Zhuang,
        2017), which gives z directly for a 3D calibration.
    snr_threshold : float, optional
        Peaks are found where the residual of the fit, smoothed with the
        PSF, exceeds this many times its expected noise, and an emitter
        is kept only if its significance exceeds it too. Default is 15.
        storm-analysis uses 6. The noise is that of photon
        counting; on EMCCD camera it is larger by the excess noise factor,
        so the same threshold lets more noise through.
    psf_sigma : float or None, optional
        Standard deviation of the PSF in nm: fixed in the fit, or, where
        it is fitted, its starting value. Peaks are found, and those
        closer than it pruned, with it in every Gaussian model. None (the
        default) estimates it from the movie, as the median sigma of
        isolated emitters fitted with a free sigma. Must be None for the
        spline, which takes its PSF from the calibration.
    max_cycles : int, optional
        Most cycles of finding, fitting and subtracting per frame. Default
        is 20.
    peak_radius : float, optional
        Radius (camera pixels) within which a new peak must be the
        maximum of the residual. Default is 5.
    background_sigma : float, optional
        Sigma (camera pixels) of the Gaussian low pass that estimates the
        background from the frame minus the fit. Default is 8.
    peak_search_z : tuple of float, optional
        z (nm) at which the spline PSF filters the residual to find peaks
        with a 3D calibration; a new emitter starts at the z where it is
        brightest. More than one helps only for PSFs whose shape changes
        with z beyond a blur, e.g., the double helix (Babcock & Zhuang,
        2017). Ignored by the other models. Default is (0.0,).
    fit_region_size : int or None, optional
        Side length (camera pixels) of the disc each emitter is fitted
        in with the spline: a crop of the calibration, as the box of the
        single-emitter spline fit is, of at most the calibration box less
        2. None (the default) takes it from the calibration's
        Gaussian-equivalent sigma, as the Gaussian models do from theirs:
        ``int(8 * sigma)``, or 1.5 times that (rounded down) for a 3D
        calibration, whose PSF widens with z; within the calibration box
        less 2. Must be None for the other models.

    Raises
    ------
    ValueError
        If ``psf_model`` is not one of the models, ``snr_threshold``,
        ``peak_radius`` or ``background_sigma`` not a positive number,
        ``max_cycles`` not a positive integer, ``psf_sigma`` neither None
        nor a positive number or given for the spline,
        ``peak_search_z`` not one or more finite numbers, or
        ``fit_region_size`` neither None nor an integer of at least 3 or
        given for a Gaussian model.

    References
    ----------
    Babcock, H., Sigal, Y. M. & Zhuang, X. A high-density 3D
    localization algorithm for stochastic optical reconstruction
    microscopy. Opt Nanoscopy 1, 6 (2012).
    https://doi.org/10.1186/2192-2853-1-6

    Babcock, H. P. & Zhuang, X. Analyzing single molecule localization
    microscopy data using cubic splines. Sci Rep 7, 552 (2017).
    https://doi.org/10.1038/s41598-017-00622-w

    Examples
    --------
    >>> from picasso import localize
    >>> parameters = localize.MultiEmitterParameters(snr_threshold=8.0)
    >>> parameters = localize.MultiEmitterParameters(psf_sigma=140.0)

    A sigma per emitter, e.g., where the emitters are not all in focus:

    >>> parameters = localize.MultiEmitterParameters(psf_model="spherical")

    An experimental PSF, from a spline calibration, fitted within 11
    pixels:

    >>> parameters = localize.MultiEmitterParameters(
    ...     psf_model="spline", fit_region_size=11
    ... )
    """

    psf_model: Literal["fixed", "spherical", "elliptical", "spline"] = "fixed"
    snr_threshold: float = residualfit.THRESHOLD
    psf_sigma: float | None = None
    max_cycles: int = residualfit.N_CYCLES
    peak_radius: float = residualfit.PEAK_RADIUS
    background_sigma: float = residualfit.BACKGROUND_SIGMA
    peak_search_z: tuple[float, ...] = (0.0,)
    fit_region_size: int | None = None

    def __post_init__(self) -> None:
        if self.psf_model not in residualfit.PSF_MODELS:
            raise ValueError(
                "psf_model must be one of "
                f"{', '.join(map(repr, residualfit.PSF_MODELS))}, got "
                f"{self.psf_model!r}."
            )
        # frozen: normalize the values through object.__setattr__
        for name in ("snr_threshold", "peak_radius", "background_sigma"):
            value = getattr(self, name)
            if not _is_positive_number(value) or not np.isfinite(value):
                raise ValueError(
                    f"{name} must be a positive number, got {value!r}."
                )
            object.__setattr__(self, name, float(value))
        cycles = self.max_cycles
        if (
            isinstance(cycles, (bool, np.bool_))
            or not isinstance(cycles, (int, np.integer))
            or cycles < 1
        ):
            raise ValueError(
                f"max_cycles must be a positive integer, got {cycles!r}."
            )
        object.__setattr__(self, "max_cycles", int(cycles))
        object.__setattr__(
            self,
            "psf_sigma",
            _checked_psf_sigma(self.psf_sigma, self.psf_model),
        )
        object.__setattr__(
            self, "peak_search_z", _checked_peak_search_z(self.peak_search_z)
        )
        object.__setattr__(
            self,
            "fit_region_size",
            _checked_fit_region_size(self.fit_region_size, self.psf_model),
        )

    def to_info(self) -> dict:
        """The settings under the keys of the fit's metadata.

        ``"PSF Sigma (nm)"`` and ``"Fit Region Size"`` are only recorded
        when they were given; the fit records the values it used either
        way.

        Returns
        -------
        info : dict
            ``"PSF Model"``, ``"SNR Threshold"``, ``"PSF Sigma (nm)"``,
            ``"Max. Cycles"``, ``"Peak Search Radius"``, ``"Background
            Filter Sigma"`` and, for the spline, ``"Peak Search z
            (nm)"`` and ``"Fit Region Size"``.
        """
        info = {
            "PSF Model": self.psf_model,
            "SNR Threshold": self.snr_threshold,
        }
        if self.psf_sigma is not None:
            info["PSF Sigma (nm)"] = self.psf_sigma
        info["Max. Cycles"] = self.max_cycles
        info["Peak Search Radius"] = self.peak_radius
        info["Background Filter Sigma"] = self.background_sigma
        if self.psf_model == "spline":
            info["Peak Search z (nm)"] = list(self.peak_search_z)
            if self.fit_region_size is not None:
                info["Fit Region Size"] = self.fit_region_size
        return info

    @classmethod
    def from_info(cls, info: dict) -> MultiEmitterParameters:
        """Read the settings from a dictionary with the keys of
        :meth:`to_info`, e.g., the metadata of a multi-emitter fit.

        Missing keys take the defaults. The metadata of a fit records the
        PSF sigma and, for the spline, the fit region size it used, so the
        settings read from it reproduce the fit.

        Parameters
        ----------
        info : dict
            Metadata or settings.

        Returns
        -------
        MultiEmitterParameters
            The settings found in ``info``.
        """
        return cls(
            psf_model=info.get("PSF Model", "fixed"),
            snr_threshold=info.get("SNR Threshold", residualfit.THRESHOLD),
            psf_sigma=info.get("PSF Sigma (nm)"),
            max_cycles=info.get("Max. Cycles", residualfit.N_CYCLES),
            peak_radius=info.get(
                "Peak Search Radius", residualfit.PEAK_RADIUS
            ),
            background_sigma=info.get(
                "Background Filter Sigma", residualfit.BACKGROUND_SIGMA
            ),
            peak_search_z=info.get("Peak Search z (nm)", (0.0,)),
            fit_region_size=info.get("Fit Region Size"),
        )


def _frame_photons(
    frame: np.ndarray,
    camera_info: dict,
    offset: np.ndarray | None,
    gain: np.ndarray | None,
) -> np.ndarray:
    """A camera frame in photons (float64), with the full-frame maps of an
    sCMOS camera calibration where given (see :func:`to_photons`)."""
    baseline = camera_info["Baseline"] if offset is None else offset
    sensitivity = camera_info["Sensitivity"] if gain is None else 1.0 / gain
    return (
        (np.asarray(frame, dtype=np.float64) - baseline)
        * sensitivity
        / camera_info["Gain"]
    )


def _read_frame(
    movie: LoadedMovie, frame_number: int, lock: threading.Lock
) -> np.ndarray:
    """One frame, read under ``lock`` unless the movie supports concurrent
    reads (see :func:`identify_by_frame_number`)."""
    concurrent = getattr(
        movie, "supports_concurrent_reads", False
    ) or isinstance(movie, np.memmap)
    if concurrent:
        return np.asarray(movie[frame_number])
    with lock:
        return np.asarray(movie[frame_number])


def _peak_mask(
    shape: tuple[int, int],
    pad: int,
    roi: tuple | list | None,
    window: tuple | None,
) -> np.ndarray:
    """Where new peaks may be found in a frame padded by ``pad``: inside
    the frame, the ROIs and the part of a canvas that holds data."""
    height, width = shape
    mask = np.zeros((height + 2 * pad, width + 2 * pad), dtype=bool)
    rois = _as_roi_list(roi)
    if rois is None:
        mask[pad : pad + height, pad : pad + width] = True
    else:
        for (y0, x0), (y1, x1) in rois:
            y0, y1 = max(y0, 0), min(y1, height)
            x0, x1 = max(x0, 0), min(x1, width)
            mask[pad + y0 : pad + y1, pad + x0 : pad + x1] = True
    if window is not None:
        (y0, x0), (y1, x1) = window
        inside = np.zeros_like(mask)
        inside[pad + y0 : pad + y1, pad + x0 : pad + x1] = True
        mask &= inside
    return mask


def _estimate_psf_sigma(
    movie: LoadedMovie,
    frame_numbers: np.ndarray,
    camera_info: dict,
    offset: np.ndarray | None,
    gain: np.ndarray | None,
    roi: tuple | list | None,
    parameters: MultiEmitterParameters,
    em: bool,
    progress: lib.Progress,
    abort_callback: Callable[[], bool] | None,
) -> float | None:
    """PSF standard deviation (camera pixels) of a movie: the median sigma
    of isolated emitters fitted with a free sigma, in frames sampled
    evenly from ``frame_numbers``.

    The emitters are found as in the first cycle of the multi-emitter fit,
    with a provisional sigma; if the estimate is more than 20 % off it,
    they are found once more with the estimate. Returns None if aborted.

    Raises
    ------
    ValueError
        If fewer than ``_PSF_SIGMA_MIN_SPOTS`` isolated, well fitted
        emitters were found.
    """
    n_sample = min(len(frame_numbers), _PSF_SIGMA_SAMPLE_FRAMES)
    sample = np.unique(
        frame_numbers[
            np.linspace(0, len(frame_numbers) - 1, n_sample).astype(int)
        ]
    )
    window = getattr(movie, "filled_window", None)
    lock = threading.Lock()
    sigma = _PSF_SIGMA_START
    lib.start_phase(progress, "Estimating the PSF sigma", 2 * len(sample))
    for attempt in range(2):
        half = int(math.ceil(3.0 * sigma))
        box = 2 * half + 1
        pad = residualfit.padding(sigma)
        spots = []
        for k, frame_number in enumerate(sample):
            if callable(abort_callback) and abort_callback():
                return None
            photons = _frame_photons(
                _read_frame(movie, int(frame_number), lock),
                camera_info,
                offset,
                gain,
            )
            height, width = photons.shape
            x, y = residualfit.find_peaks(
                np.pad(photons, pad, mode="symmetric"),
                _peak_mask(photons.shape, pad, roi, window),
                sigma,
                parameters.snr_threshold,
                parameters.peak_radius,
                parameters.background_sigma,
            )
            x = x - pad
            y = y - pad
            for i in range(len(x)):
                # isolated: no other peak in the box or next to it; a
                # neighbor's tail that still reaches in fails the
                # chi-square test below
                near = (np.abs(x - x[i]) <= half + 1) & (
                    np.abs(y - y[i]) <= half + 1
                )
                inside = (
                    half <= x[i] < width - half
                    and half <= y[i] < height - half
                )
                if near.sum() == 1 and inside:
                    spots.append(
                        photons[
                            y[i] - half : y[i] + half + 1,
                            x[i] - half : x[i] + half + 1,
                        ]
                    )
            progress.set_value(attempt * len(sample) + k + 1)
        clean = np.zeros(0, dtype=bool)
        if spots:
            thetas, deviance = residualfit.fit_free_sigma(
                np.clip(np.array(spots), 0, None)
            )
            p_value = stats.chi2.sf(
                deviance / (2.0 if em else 1.0), box * box - 5
            )
            center = 0.5 * (box - 1)
            with np.errstate(invalid="ignore"):
                clean = (
                    np.isfinite(thetas).all(axis=1)
                    & (p_value >= _PSF_SIGMA_P_VALUE)
                    & (np.abs(thetas[:, 1] - center) <= 1.0)
                    & (np.abs(thetas[:, 2] - center) <= 1.0)
                    & (thetas[:, 3] > 0.3)
                    & (thetas[:, 3] < half)
                    & (thetas[:, 0] > 0)
                )
        if clean.sum() < _PSF_SIGMA_MIN_SPOTS:
            raise ValueError(
                f"Only {int(clean.sum())} isolated, well fitted emitters "
                "were found to estimate the PSF sigma of the movie, too "
                "few. Give the PSF sigma as psf_sigma (nm) in the "
                "MultiEmitterParameters."
            )
        estimate = float(np.median(thetas[clean, 3]))
        converged = abs(estimate - sigma) <= 0.2 * sigma
        sigma = estimate
        if converged:
            break
    progress.set_value(2 * len(sample))
    return sigma


def _multi_emitter_frame(
    frame: np.ndarray,
    seeds: np.ndarray | None,
    camera_info: dict,
    offset: np.ndarray | None,
    gain: np.ndarray | None,
    variance: np.ndarray | None,
    mask: np.ndarray,
    sigma: float,
    parameters: MultiEmitterParameters,
    spline: residualfit.SplinePSF = residualfit.NO_SPLINE,
) -> residualfit.FrameResult:
    """Fit one camera frame (see ``residualfit.analyze_frame``); the
    results are in the coordinates of the padded frame. ``seeds`` are
    ``(n, 2)`` integer x, y pixel positions that start the first cycle
    instead of the peak finder, or None. ``spline`` is the PSF of the
    "spline" model (see :func:`_multi_emitter_spline`)."""
    pad = residualfit.padding(sigma, parameters.psf_model, spline)
    photons = np.pad(
        _frame_photons(frame, camera_info, offset, gain),
        pad,
        mode="symmetric",
    )
    if variance is None:
        padded_variance = np.zeros((1, 1))
    else:
        padded_variance = np.pad(variance, pad, mode="symmetric")
    if seeds is None:
        seed_x = seed_y = np.empty(0, dtype=np.int64)
    else:
        seed_x = seeds[:, 0].astype(np.int64) + pad
        seed_y = seeds[:, 1].astype(np.int64) + pad
    return residualfit.analyze_frame(
        photons,
        padded_variance,
        variance is not None,
        mask,
        seed_x,
        seed_y,
        sigma,
        residualfit.PSF_MODELS[parameters.psf_model],
        parameters.snr_threshold,
        parameters.max_cycles,
        parameters.peak_radius,
        parameters.background_sigma,
        spline,
    )


def _multi_emitter_spline(
    calibration: dict, parameters: MultiEmitterParameters
) -> tuple[residualfit.SplinePSF, float]:
    """The PSF of a "spline" multi-emitter fit from a spline calibration,
    and the Gaussian-equivalent sigma (camera pixels) the fit prunes
    with, which also sets the default ``fit_region_size``.

    The PSF is divided by the calibration's ``photon_scale``, the sum of
    its in-focus slice, so the fitted amplitude is in photons, as in the
    single-emitter spline fit."""
    model = calibration.get("model")
    if model not in ("spline-2d", "spline-3d"):
        raise ValueError(
            "The multi-emitter fit takes a single-channel spline "
            "calibration ('spline-2d' or 'spline-3d'), got a "
            f"{model!r} calibration."
        )
    if float(calibration.get("oversampling", 1.0)) != 1.0:
        raise ValueError(
            "The multi-emitter fit takes a spline calibration with its "
            "knots on the camera pixels (oversampling 1), got oversampling "
            f"{calibration.get('oversampling')}."
        )
    # (1, niz, niy, nix, 4, 4, 4), the layout of the single-emitter fit
    coeff = precision._spline_coeff_reshaped(calibration)
    if model == "spline-2d":
        # a 2D spline is a 3D one of a single z cell, held at z = 0
        niy, nix = coeff.shape[1:3]
        lifted = np.zeros((1, 1, niy, nix, 4, 4, 4))
        lifted[0, 0, :, :, 0] = coeff[0]
        coeff = lifted
    box = coeff.shape[3] + 1
    if box < 5:
        raise ValueError(
            "The multi-emitter fit needs a spline calibration box of at "
            f"least 5 pixels, got {box}."
        )
    coeff = coeff / float(calibration.get("photon_scale", 1.0))
    fit_z = model == "spline-3d"
    search_z = (
        -_spline_z_shift(np.asarray(parameters.peak_search_z), calibration)
        if fit_z
        else np.zeros(1)
    )
    n_slices = coeff.shape[1]
    if fit_z and (search_z.min() < 0 or search_z.max() > n_slices):
        z_min, z_max = _spline_z_nm(
            -np.array([0.0, float(n_slices)]), np.zeros(2), calibration
        )[0]
        raise ValueError(
            "peak_search_z must lie within the calibrated z range, "
            f"{min(z_min, z_max):.0f} to {max(z_min, z_max):.0f} nm, got "
            f"{list(parameters.peak_search_z)}."
        )
    sigma = calibration.get("effective_sigma")
    if sigma is None:
        # from the second moments of the PSF at its sharpest slice
        z_focus = float(calibration.get("z_init", 0.0)) if fit_z else 0.0
        image = np.clip(
            [
                [
                    splinefit._eval_spline_3d(
                        coeff, 0, float(i), float(j), z_focus
                    )[0]
                    for i in range(box)
                ]
                for j in range(box)
            ],
            0,
            None,
        )
        weights = image / image.sum()
        grid = (np.arange(box) - (box - 1) / 2) ** 2
        sigma = np.sqrt(
            0.5
            * (
                (weights.sum(axis=0) * grid).sum()
                + (weights.sum(axis=1) * grid).sum()
            )
        )
    size = parameters.fit_region_size
    if size is None:
        # as the Gaussian models from their sigma; a 3D PSF widens with z
        # as a fitted sigma does
        size = residualfit.roi_size(
            float(sigma), "elliptical" if fit_z else "fixed"
        )
        size = min(max(size, 3), box - 2)
    elif size > box - 2:
        raise ValueError(
            f"fit_region_size must be at most {box - 2} pixels with this "
            f"calibration, its box ({box}) less 2, got {size}."
        )
    spline = residualfit.spline_psf(coeff, fit_z, search_z, size)
    return spline, float(sigma)


def _multi_emitter_worker(
    movie: LoadedMovie,
    frame_numbers: np.ndarray,
    seeds: dict,
    state: list,
    lock: threading.Lock,
    results: list,
    args: tuple,
) -> None:
    """Fit frames until none is left. ``state`` is ``[claimed, finished,
    stop]``, guarded by ``lock``; ``results[k]`` receives the fit of
    frame ``frame_numbers[k]``, ``args`` the remaining arguments of
    :func:`_multi_emitter_frame`."""
    while True:
        with lock:
            k = state[0]
            if state[2] or k >= len(frame_numbers):
                return
            state[0] += 1
        frame_number = int(frame_numbers[k])
        frame = _read_frame(movie, frame_number, lock)
        results[k] = _multi_emitter_frame(
            frame, seeds.get(frame_number), *args
        )
        with lock:
            state[1] += 1


def _fit_frames_multi_emitter(
    movie: LoadedMovie,
    frame_numbers: np.ndarray,
    seeds: dict,
    args: tuple,
    parallel: bool,
    progress: lib.Progress,
    abort_callback: Callable[[], bool] | None,
) -> list | None:
    """Fit every frame of ``frame_numbers``, on a pool of threads if
    ``parallel``, reporting the frames finished to the running phase of
    ``progress``. Returns the results in frame order, or None if
    aborted."""
    n_frames = len(frame_numbers)
    results = [None] * n_frames
    lock = threading.Lock()
    state = [0, 0, False]
    if not parallel or n_frames < 2:
        for k in range(n_frames):
            if callable(abort_callback) and abort_callback():
                return None
            frame = _read_frame(movie, int(frame_numbers[k]), lock)
            results[k] = _multi_emitter_frame(
                frame, seeds.get(int(frame_numbers[k])), *args
            )
            progress.set_value(k + 1)
        return results
    n_threads = max(1, min(lib.n_workers(), n_frames))
    executor = ThreadPoolExecutor(n_threads)
    futures = [
        executor.submit(
            _multi_emitter_worker,
            movie,
            frame_numbers,
            seeds,
            state,
            lock,
            results,
            args,
        )
        for _ in range(n_threads)
    ]
    executor.shutdown(wait=False)
    try:
        while True:
            # polled before the completion check, as in _identify_threaded
            if callable(abort_callback) and abort_callback():
                return None
            _, pending = wait_futures(futures, timeout=0.2)
            for future in futures:
                if future.done() and future.exception() is not None:
                    raise future.exception()
            if not pending:
                break
            progress.set_value(state[1])
    finally:
        # on an abort, an error or a cancellation the workers stop after
        # their current frame
        with lock:
            state[2] = True
    progress.set_value(n_frames)
    return results


def _locs_from_multi_emitter_fits(
    frame_numbers: np.ndarray,
    results: list,
    sigma: float,
    psf_model: str,
    pixelsize: float,
    em: bool,
    spline: residualfit.SplinePSF | None = None,
    spline_calibration: dict | None = None,
) -> pd.DataFrame:
    """One localization per emitter, with every length in nm. A "spline"
    fit has no ``sx``, ``sy``, and its z (3D) is converted with
    ``spline_calibration``."""
    pad = residualfit.padding(sigma, psf_model, spline)
    gaussian = psf_model != "spline"
    fit_z = spline is not None and spline.fit_z
    excess_noise = 2.0 if em else 1.0
    tables = []
    for frame_number, result in zip(frame_numbers, results):
        n = len(result.x)
        crlb = excess_noise * result.crlb
        with np.errstate(invalid="ignore"):
            columns = {
                "frame": np.full(n, frame_number, dtype=np.uint32),
                "x": result.x - pad,
                "y": result.y - pad,
                "photons": result.photons,
            }
            if gaussian:
                columns["sx"] = result.sx
                columns["sy"] = result.sy
            columns["bg"] = result.bg
            columns["lpx"] = np.sqrt(crlb[:, 1])
            columns["lpy"] = np.sqrt(crlb[:, 2])
            if fit_z:
                # as the single-emitter spline fit (z shift = -native z)
                columns["z"], columns["lpz"] = _spline_z_nm(
                    -result.z, crlb[:, 6], spline_calibration
                )
            columns["photons_unc"] = np.sqrt(crlb[:, 0])
            columns["bg_unc"] = np.sqrt(crlb[:, 3])
            if psf_model in ("spherical", "elliptical"):
                columns["sx_unc"] = np.sqrt(crlb[:, 4])
                columns["sy_unc"] = np.sqrt(crlb[:, 5])
            columns |= {
                "log_likelihood": -0.5 * result.error,
                "iterations": result.iterations.astype(np.int32),
                # the deviance of the emitter's region over its degrees of
                # freedom, see reduced_chi_square
                "reduced_chi_square": result.error
                / (
                    excess_noise
                    * np.maximum(result.n_pixels - result.n_parameters, 1)
                ),
                "significance": result.significance,
                "n_emitters": result.n_emitters.astype(np.int32),
            }
        columns = {
            name: (
                values.astype(np.float32)
                if values.dtype == np.float64
                else values
            )
            for name, values in columns.items()
        }
        tables.append(pd.DataFrame(_lengths_to_nm(columns, pixelsize)))
    if not tables:
        tables.append(
            pd.DataFrame(
                _lengths_to_nm(
                    {
                        "frame": np.empty(0, dtype=np.uint32),
                        **{
                            name: np.empty(0, dtype=np.float32)
                            for name in (
                                "x",
                                "y",
                                "photons",
                                *(("sx", "sy") if gaussian else ()),
                                "bg",
                                "lpx",
                                "lpy",
                                *(("z", "lpz") if fit_z else ()),
                            )
                        },
                    },
                    pixelsize,
                )
            )
        )
    locs = pd.concat(tables, ignore_index=True)
    # an emitter whose Fisher matrix is singular has no uncertainty; it
    # cannot be saved (lib.ensure_sanity), so it is not reported
    finite = np.isfinite(locs[["lpx", "lpy"]].to_numpy()).all(axis=1)
    return locs[finite].reset_index(drop=True)


def _checked_multi_emitter_arguments(
    parameters: MultiEmitterParameters | None,
    seed_identification: IdentificationParameters | None,
    camera_info: dict,
    parallel: bool,
    fit_z_gpu: bool,
) -> MultiEmitterParameters:
    """The parameters of ``localize_multi_emitter`` (the defaults for
    None), after checking its arguments' types and the pixel size."""
    if parameters is None:
        parameters = MultiEmitterParameters()
    if not isinstance(parameters, MultiEmitterParameters):
        raise TypeError(
            "parameters must be a MultiEmitterParameters, got "
            f"{type(parameters).__name__}."
        )
    if seed_identification is not None and not isinstance(
        seed_identification, IdentificationParameters
    ):
        raise TypeError(
            "seed_identification must be an IdentificationParameters or "
            f"None, got {type(seed_identification).__name__}."
        )
    assert isinstance(camera_info, dict), "camera_info must be a dict"
    assert isinstance(parallel, bool), "parallel must be a boolean"
    assert isinstance(fit_z_gpu, bool), "fit_z_gpu must be a boolean"
    pixelsize = camera_info.get("Pixelsize")
    if not _is_positive_number(pixelsize):
        raise ValueError(
            "camera_info needs 'Pixelsize', the effective camera pixel size "
            "in nm (after magnification): coordinates are stored in nm, "
            f"so the fit cannot run without it. Got {pixelsize!r}."
        )
    return parameters


def _multi_emitter_camera_maps(
    camera_calibration: dict | None, camera_info: dict
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """The per-pixel offset, gain and variance (photons) of a camera
    calibration for ``localize_multi_emitter``; None without one (and
    the gain without a gain map)."""
    if camera_calibration is None:
        return None, None, None
    offset = np.asarray(camera_calibration["offset"], dtype=np.float64)
    gain = None
    if camera_calibration.get("gain") is not None:
        gain = np.asarray(camera_calibration["gain"], dtype=np.float64)
    variance = np.asarray(
        _variance_to_photons(
            camera_calibration["variance"], camera_info, gain
        ),
        dtype=np.float64,
    )
    return offset, gain, variance


def _multi_emitter_calibration_3d(
    calibration_3d: dict | str | None,
    parameters: MultiEmitterParameters,
    fit_z_gpu: bool,
    pixelsize: float,
) -> dict | None:
    """The astigmatic calibration of ``localize_multi_emitter``, loaded
    if a path, after checking that it can be used, before the frames
    are fitted."""
    if calibration_3d is None:
        return None
    if parameters.psf_model != "elliptical":
        raise ValueError(
            "calibration_3d needs psf_model='elliptical': z is read from "
            "the sigmas in x and y each emitter is fitted with, got "
            f"psf_model={parameters.psf_model!r}."
        )
    if fit_z_gpu and not zfit.CUDA_AVAILABLE:
        raise RuntimeError(
            "GPU z fitting requested (fit_z_gpu) but no CUDA-capable "
            "GPU is available."
        )
    if isinstance(calibration_3d, str):
        calibration_3d = io.load_calibration(
            calibration_3d, pixelsize=pixelsize
        )
    return calibration_3d


def _multi_emitter_spline_psf(
    spline_calibration: dict | str | None,
    parameters: MultiEmitterParameters,
    pixelsize: float,
) -> tuple:
    """The spline PSF of ``localize_multi_emitter``, its sigma (camera
    pixels) and the spline calibration, loaded if a path;
    ``residualfit.NO_SPLINE`` and None for the Gaussian models.

    Raises
    ------
    ValueError
        If the spline model is not given a calibration, or another model
        is.
    """
    is_spline = parameters.psf_model == "spline"
    if is_spline != (spline_calibration is not None):
        raise ValueError(
            "psf_model='spline' needs a spline_calibration, and only it "
            f"takes one; got psf_model={parameters.psf_model!r}"
            + (" without one." if is_spline else " and one.")
        )
    if not is_spline:
        return residualfit.NO_SPLINE, None, spline_calibration
    if isinstance(spline_calibration, str):
        spline_calibration = io.load_spline_calibration(
            spline_calibration, pixelsize=pixelsize
        )
    spline, spline_sigma = _multi_emitter_spline(
        spline_calibration, parameters
    )
    return spline, spline_sigma, spline_calibration


def _multi_emitter_seeds(
    movie: LoadedMovie,
    info: list[dict] | None,
    seed_identification: IdentificationParameters,
    roi,
    frame_bounds,
    parallel: bool,
    progress: lib.Progress,
    abort_callback: Callable[[], bool] | None,
) -> dict[int, np.ndarray] | None:
    """The spots ``seed_identification`` identifies, as starting peaks
    of ``localize_multi_emitter``: their x and y (camera pixels) by
    frame. None if aborted."""
    identified = identify(
        movie,
        info,
        parameters=seed_identification,
        roi=roi,
        frame_bounds=frame_bounds,
        parallel=parallel,
        progress=progress,
        abort_callback=abort_callback,
    )
    if identified is None:  # aborted
        return None
    seeds = {}
    for frame_number, group in identified[0].groupby("frame"):
        seeds[int(frame_number)] = group[["x", "y"]].to_numpy(dtype=np.int64)
    return seeds


def _multi_emitter_info(
    parameters: MultiEmitterParameters,
    spline,
    spline_calibration: dict | None,
    sigma_nm: float | None,
    seed_identification: IdentificationParameters | None,
) -> dict:
    """The metadata entry of ``localize_multi_emitter`` on its settings:
    the region the spline (if not None) was fitted in and its
    calibration, or the PSF sigma (nm) used, if any, and the seed
    identification."""
    entry = {
        **lib.step_info("Fit multi-emitter"),
        **parameters.to_info(),
    }
    if spline is not None:
        # the region the fit used, given or from the calibration
        entry["Fit Region Size"] = spline.roi
        entry["Spline calibration model"] = spline_calibration.get("model")
        entry["Spline calibration path"] = spline_calibration.get(
            "Path", "N/A"
        )
        # the lateral corrections the calibration carries, applied by
        # the fit
        own = lib.describe_lateral_transforms(spline_calibration)
        if own:
            entry["Lateral corrections applied"] = own
    else:
        if sigma_nm is not None:
            # the sigma the fit used (or started from), given or
            # estimated
            entry["PSF Sigma (nm)"] = sigma_nm
        entry["PSF Sigma Estimated"] = parameters.psf_sigma is None
    if seed_identification is not None:
        entry["Seed Identification"] = seed_identification.to_info()
    return entry


def localize_multi_emitter(
    movie: LoadedMovie,
    info: list[dict] | None = None,
    *,
    camera_info: dict,
    parameters: MultiEmitterParameters | None = None,
    roi: tuple[tuple[int, int], tuple[int, int]] | list | None = None,
    frame_bounds: tuple[int, int] | list | None = None,
    seed_identification: IdentificationParameters | None = None,
    camera_calibration: dict | None = None,
    calibration_3d: dict | str | None = None,
    spline_calibration: dict | str | None = None,
    lateral_transforms: dict | list | str | None = None,
    parallel: bool = True,
    fit_z_gpu: bool = False,
    progress: lib.Progress | Literal["console"] | None = None,
    abort_callback: Callable[[], bool] | None = None,
    psf_sigma_callback: Callable[[float], None] | None = None,
) -> tuple[pd.DataFrame | None, list[dict]]:
    """Localize overlapping emitters: find and fit all emitters of a
    frame at once.

    Single-emitter fitting (:func:`localize`) fits one PSF per box, so
    two emitters closer than about 2 PSF sigma in the same frame give
    one biased localization. This fits whole frames instead, in cycles of
    finding peaks in what the current fit leaves unexplained, fitting
    them with all others in place, and subtracting: the 3D-DAOSTORM
    analysis of Babcock, Sigal & Zhuang (2012), ported from its reference
    implementation, storm-analysis. It replaces the identification - the
    peaks are found in the residual of the fit, by their signal-to-noise
    ratio - and fits, by maximum likelihood, a Gaussian PSF integrated
    over the pixels, with a fixed sigma or, per emitter, a fitted one or a
    fitted one in x and in y, or an experimental PSF from a spline
    calibration, as in Babcock & Zhuang (2017) (``parameters.psf_model``).

    Of two emitters closer than 1 PSF sigma, only the brighter is
    kept, so pairs closer than about 1.5 PSF sigma are seldom resolved.
    See the multi-emitter page of the documentation for when to use it.

    Parameters
    ----------
    movie : LoadedMovie
        The input movie, as loaded by ``picasso.io.load_movie``.
    info : list of dicts or None, optional
        Metadata of the movie. Default is None, i.e., no earlier metadata, so
        the returned metadata holds only the entry of this step.
    camera_info : dict
        Camera information: "Baseline", "Sensitivity", "Gain" and
        "Pixelsize".
    parameters : MultiEmitterParameters or None, optional
        The settings of the fit. None (the default) uses the defaults,
        which estimate the PSF sigma from the movie.
    roi : tuple or list of tuples, optional
        Region(s) of interest in camera pixels, as in :func:`localize`:
        emitters are only found inside them, and the localizations get a
        ``roi_id`` column (see :func:`add_roi_id`). Default is None (the
        whole frame).
    frame_bounds : tuple or list of tuples, optional
        Frames to fit, as in :func:`identify`. Default is None (all).
    seed_identification : IdentificationParameters or None, optional
        Picasso's identification (net gradient or wavelet, see
        :func:`identify`) to start each frame from. If given, the movie
        is identified first, and in each frame the identified spots, at
        their pixel centers, replace the peaks that the first cycle of the
        peak finder would find; later cycles find the emitters they miss
        as usual. This reuses identification settings already tuned for
        a movie. It is not part of 3D-DAOSTORM and the GUI does not offer
        it. Default is None, i.e., the peak finder alone.
    camera_calibration : dict or None, optional
        Per-pixel sCMOS camera calibration, as in :func:`fit`: its maps
        replace the scalar "Baseline" (and "Sensitivity"), and the
        readout variance enters the noise model of the fit and of the
        peak threshold. Default is None.
    calibration_3d : dict, str or None, optional
        Astigmatic 3D calibration (see ``picasso.zfit.calibrate_z`` and
        ``io.load_calibration``), or the path of its file, to read z from
        the sigmas in x and y of an "elliptical" fit after it (see
        ``picasso.zfit.zfit``), as storm-analysis's ``3d`` model does.
        Default is None.
    spline_calibration : dict, str or None, optional
        Spline calibration of a single channel, "spline-2d" or
        "spline-3d" (see ``picasso.spline.calibrate_spline`` and
        ``io.load_spline_calibration``), or the path of its file: the PSF
        of the "spline" model, which needs it. A 3D calibration gives z
        directly, and its own lateral corrections are applied. Each
        emitter is fitted in a disc of ``parameters.fit_region_size``
        pixels, a crop of the calibration box. Default is None.
    lateral_transforms : dict, list, str or None, optional
        Lateral (x, y) corrections applied to the localizations after the
        fit, as in :func:`fit`: a calibration with an ``"Affine
        transforms"`` list, the list itself, or the path of a calibration
        file. They are recorded in an entry of their own. Default is
        None.
    parallel : bool, optional
        If True, the frames are fitted on a pool of threads; if False, in
        the calling thread. Default is True.
    fit_z_gpu : bool, optional
        If True, the z fit of ``calibration_3d`` runs on a CUDA-capable
        GPU (see ``picasso.zfit.zfit``); the frames are fitted on the CPU
        either way. Ignored without ``calibration_3d``. Default is False.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports the phases "Estimating the PSF
        sigma" over twice the sampled frames (only for a Gaussian model
        without ``parameters.psf_sigma``), "Identifying spots" (only with
        ``seed_identification``, see :func:`identify`), "Fitting
        frames" over the frames and "Fitting z" over the localizations
        (only with ``calibration_3d``). Default is None.
    abort_callback : callable or None, optional
        Polled throughout; returning True stops the fit and the function
        returns None for the localizations. Default is None.
    psf_sigma_callback : callable or None, optional
        Called with the PSF sigma (nm) as soon as it is known, i.e.,
        once estimated, or right away when ``parameters.psf_sigma`` is
        given, before the frames are fitted: the sigma of a "fixed" fit,
        or the start of a fitted one. Not called for the spline. It is
        called on the thread that runs this function. Default is None.

    Returns
    -------
    locs : pd.DataFrame or None
        One localization per emitter, with every length in nm: ``frame``,
        ``x``, ``y``, ``photons``, ``sx`` and ``sy`` (the PSF sigma in x
        and in y, fixed or fitted; not for the spline), ``bg``, the
        Cramer-Rao bounds ``lpx``, ``lpy``, ``photons_unc`` and
        ``bg_unc``, and for a fitted sigma ``sx_unc`` and ``sy_unc`` (see
        Notes), ``log_likelihood``, ``iterations`` and
        ``reduced_chi_square`` of the emitter's region, its
        ``significance`` and ``n_emitters``, the number of emitters the
        bounds were computed from: the emitter itself and its neighbors
        within 4 PSF sigma, at most the 8 nearest (1 for an isolated
        emitter, at most 9). With ``calibration_3d``, also ``z``,
        ``d_zcalib`` and ``lpz`` (see ``picasso.zfit.zfit``); with a 3D
        spline calibration, ``z`` and its bound ``lpz``, as in the
        single-emitter spline fit. None if aborted.
    info : list of dicts
        Metadata of the localizations: ``info`` with an entry recording
        the fit and ``camera_info`` appended (see ``lib.append_metadata``),
        one recording the z fit if ``calibration_3d`` was given, and one
        recording ``lateral_transforms`` if any were applied without it.

    Raises
    ------
    ValueError
        If ``camera_info`` lacks a positive "Pixelsize", the PSF sigma is
        to be estimated and the movie has too few isolated emitters,
        ``calibration_3d`` is given for a model other than "elliptical",
        ``spline_calibration`` is missing for the spline, given for
        another model, not a single-channel calibration or with a box
        below 5 pixels, or ``parameters.peak_search_z`` lies outside its z
        range.
    RuntimeError
        If ``fit_z_gpu`` is True with ``calibration_3d`` but no
        CUDA-capable GPU is available; raised before the frames are
        fitted.
    TypeError
        If ``parameters`` or ``seed_identification`` is of the wrong
        type.

    Notes
    -----
    The localization precision (``lpx``, ``lpy``, and likewise
    ``photons_unc``, ``bg_unc``, ``sx_unc``, ``sy_unc`` and ``lpz``) is
    the Cramer-Rao lower bound of the
    fitted model, which storm-analysis does not report. An emitter's
    bound comes from the Poisson Fisher information matrix of it and its
    nearest neighbors jointly (Huang et al., 2011), with photons, x, y,
    background and the fitted sigmas or z of each as parameters, over the
    union of their fit regions and evaluated at the fitted values. A
    fitted sigma costs some precision, most where the emitters overlap.
    Inverting the joint
    matrix makes a close neighbor raise the bound, as the overlap costs
    precision. Where the matrix is singular, the approximation of
    Huang et al.'s Eq. 11 is used instead. An sCMOS calibration's
    readout variance is added to the expected counts; with an EM gain
    above 1, the variances are doubled (excess noise factor 2).

    References
    ----------
    Babcock, H., Sigal, Y. M. & Zhuang, X. A high-density 3D localization
    algorithm for stochastic optical reconstruction microscopy. Opt.
    Nanoscopy 1, 6 (2012). https://doi.org/10.1186/2192-2853-1-6

    Huang, F., Schwartz, S. L., Byars, J. M. & Lidke, K. A. Simultaneous
    multiple-emitter fitting for single molecule super-resolution
    imaging. Biomed. Opt. Express 2, 1377-1393 (2011).
    https://doi.org/10.1364/BOE.2.001377

    Babcock, H. P. & Zhuang, X. Analyzing single molecule localization
    microscopy data using cubic splines. Sci. Rep. 7, 552 (2017).
    https://doi.org/10.1038/s41598-017-00622-w

    Examples
    --------
    >>> from picasso import io, localize
    >>> movie, movie_info = io.load_movie("movie.ome.tif")
    >>> camera_info = {
    ...     "Baseline": 100, "Sensitivity": 0.53, "Gain": 1, "Pixelsize": 130
    ... }
    >>> locs, info = localize.localize_multi_emitter(
    ...     movie, movie_info, camera_info=camera_info
    ... )

    Isolated emitters only (no other within 4 PSF sigma):

    >>> isolated = locs[locs["n_emitters"] == 1]

    Astigmatic 3D: a sigma in x and one in y per emitter, and z from a
    calibration:

    >>> locs, info = localize.localize_multi_emitter(
    ...     movie,
    ...     movie_info,
    ...     camera_info=camera_info,
    ...     parameters=localize.MultiEmitterParameters(
    ...         psf_model="elliptical"
    ...     ),
    ...     calibration_3d="3d_calib.yaml",
    ... )

    An experimental PSF from a spline calibration, with z for a 3D one:

    >>> locs, info = localize.localize_multi_emitter(
    ...     movie,
    ...     movie_info,
    ...     camera_info=camera_info,
    ...     parameters=localize.MultiEmitterParameters(psf_model="spline"),
    ...     spline_calibration="spline_calib.hdf5",
    ... )
    """
    parameters = _checked_multi_emitter_arguments(
        parameters, seed_identification, camera_info, parallel, fit_z_gpu
    )
    pixelsize = float(camera_info["Pixelsize"])
    _validate_camera_calibration(camera_calibration, movie, camera_info)
    offset, gain, variance = _multi_emitter_camera_maps(
        camera_calibration, camera_info
    )
    calibration_3d = _multi_emitter_calibration_3d(
        calibration_3d, parameters, fit_z_gpu, pixelsize
    )
    is_spline = parameters.psf_model == "spline"
    spline, spline_sigma, spline_calibration = _multi_emitter_spline_psf(
        spline_calibration, parameters, pixelsize
    )
    em = camera_info["Gain"] > 1
    n_frames = len(movie)
    frame_numbers = np.array(
        [
            f
            for f in range(n_frames)
            if lib.frame_in_bounds(f, frame_bounds, n_frames)
        ],
        dtype=np.int64,
    )
    sigma = None
    results = None
    with lib.tracked_progress(
        progress, "Fitting frames", unit="frame"
    ) as progress:
        if is_spline:
            sigma = spline_sigma
        elif parameters.psf_sigma is None:
            sigma = _estimate_psf_sigma(
                movie,
                frame_numbers,
                camera_info,
                offset,
                gain,
                roi,
                parameters,
                em,
                progress,
                abort_callback,
            )
        else:
            sigma = parameters.psf_sigma / pixelsize
        if (
            sigma is not None
            and not is_spline
            and callable(psf_sigma_callback)
        ):
            psf_sigma_callback(sigma * pixelsize)
        seeds = {}
        if sigma is not None and seed_identification is not None:
            seeds = _multi_emitter_seeds(
                movie,
                info,
                seed_identification,
                roi,
                frame_bounds,
                parallel,
                progress,
                abort_callback,
            )
            if seeds is None:  # aborted
                sigma = None
        if sigma is not None:
            pad = residualfit.padding(sigma, parameters.psf_model, spline)
            height, width = np.shape(movie[0])
            mask = _peak_mask(
                (height, width),
                pad,
                roi,
                getattr(movie, "filled_window", None),
            )
            args = (
                camera_info,
                offset,
                gain,
                variance,
                mask,
                sigma,
                parameters,
                spline,
            )
            lib.start_phase(
                progress, "Fitting frames", len(frame_numbers), unit="frame"
            )
            results = _fit_frames_multi_emitter(
                movie,
                frame_numbers,
                seeds,
                args,
                parallel,
                progress,
                abort_callback,
            )
        entry = _multi_emitter_info(
            parameters,
            spline if is_spline else None,
            spline_calibration,
            None if sigma is None else sigma * pixelsize,
            seed_identification,
        )
        entry["ROI"] = roi
        entry["Frame Bounds"] = frame_bounds
        entry.update(camera_calibration_info(camera_calibration))
        info = lib.append_metadata(info, entry | camera_info)
        if results is None:  # aborted
            return None, info
        locs = _locs_from_multi_emitter_fits(
            frame_numbers,
            results,
            sigma,
            parameters.psf_model,
            pixelsize,
            em,
            spline if is_spline else None,
            spline_calibration,
        )
        # before the lateral corrections, which move x and y
        locs = add_roi_id(locs, roi, pixelsize=pixelsize)
        if is_spline:
            locs = lib.apply_lateral_transforms(locs, spline_calibration)
            return _apply_extra_affine(
                locs, info, lateral_transforms, applied=spline_calibration
            )
        if calibration_3d is None:
            return _apply_extra_affine(locs, info, lateral_transforms)
        return _fit_z_multi_emitter(
            locs,
            info,
            calibration_3d,
            lateral_transforms,
            parallel,
            fit_z_gpu,
            progress,
            abort_callback,
        )


def _fit_z_multi_emitter(
    locs: pd.DataFrame,
    info: list[dict],
    calibration: dict,
    lateral_transforms: dict | list | str | None,
    parallel: bool,
    gpu: bool,
    progress: lib.Progress,
    abort_callback: Callable[[], bool] | None,
) -> tuple[pd.DataFrame | None, list[dict]]:
    """z of the localizations of an elliptical multi-emitter fit from an
    astigmatic calibration (see ``zfit.zfit``), which also applies the
    lateral corrections.

    A calibration records the widths of Picasso's single-emitter
    Gaussian, which is sampled at the pixel centers. Fitted to the pixel-
    integrated Gaussian of sigma ``s``, that Gaussian has a width of about
    ``sqrt(s^2 + a^2 / 12)``, ``a`` the pixel size: the z fit is given
    those widths, and the localizations keep their PSF sigmas. Returns
    None for the localizations if aborted."""
    pixelsize = lib.get_from_metadata(info, "Pixelsize")
    blur = pixelsize**2 / 12.0
    psf_sx = locs["sx"].to_numpy()
    psf_sy = locs["sy"].to_numpy()
    sampled = locs.assign(
        sx=np.sqrt(psf_sx.astype(np.float64) ** 2 + blur),
        sy=np.sqrt(psf_sy.astype(np.float64) ** 2 + blur),
        # carried through the z fit, which may drop localizations
        _psf_sx=psf_sx,
        _psf_sy=psf_sy,
    )
    z_locs, z_info = zfit.zfit(
        locs=sampled,
        info=info,
        calibration=calibration,
        fitting_method="gaussmle",
        filter=0,
        lateral_transforms=lateral_transforms,
        parallel=parallel,
        gpu=gpu,
        progress=progress,
        abort_callback=abort_callback,
    )
    if z_locs is None:  # aborted
        return None, info
    z_locs = z_locs.assign(sx=z_locs.pop("_psf_sx"), sy=z_locs.pop("_psf_sy"))
    return z_locs.reset_index(drop=True), z_info


def _prepare_calibration_3d(
    calibration_3d: dict | str | None,
    fitting_method: str,
    pixelsize: float | None,
    box: int,
) -> tuple[bool, dict | None, dict | None]:
    """Load and check ``localize``'s 3D calibration before the spots are
    identified, which can take a while.

    Returns whether to fit z astigmatically after the 2D fit, the
    calibration for that z fit and the phasor calibration (None when the
    fit is not a phasor fit or has no calibration).
    """
    if fitting_method == "phasor":
        # the phasor fit takes z from its own kind of calibration itself
        if calibration_3d is None:
            return False, None, None
        phasor_calibration = (
            io.load_calibration(calibration_3d, pixelsize=pixelsize)
            if isinstance(calibration_3d, str)
            else calibration_3d
        )
        if _is_positive_number(pixelsize):  # else fit() reports it
            _validate_phasor_calibration(
                phasor_calibration, fitting_method, box, float(pixelsize)
            )
        return False, calibration_3d, phasor_calibration
    fit_z = _validate_calibration_3d(calibration_3d, fitting_method)
    if not fit_z:
        return False, calibration_3d, None
    if isinstance(calibration_3d, str):
        calibration_3d = io.load_calibration(
            calibration_3d, pixelsize=pixelsize
        )
    if zfit._is_phasor_calibration(calibration_3d):
        raise ValueError(
            "calibration_3d is a phasor calibration, which only the phasor "
            "fit (fitting_method='phasor') can use; the Gaussian z fit "
            "needs a Gaussian astigmatism calibration (zfit.calibrate_z)."
        )
    return True, calibration_3d, None


def localize(
    movie: LoadedMovie,
    *,
    camera_info: dict,
    identification_parameters: IdentificationParameters,
    roi: tuple[tuple[int, int], tuple[int, int]] | None = None,
    frame_bounds: tuple[int, int] | None = None,
    movie_info: list[dict] | None = None,
    fitting_method: Literal[
        "gausslq",
        "gausslq-spherical",
        "gausslq-rotated",
        "gausslq-gpu",
        "gausslq-rotated-gpu",
        "gausslq-spherical-gpu",
        "gaussmle",
        "gaussmle-spherical",
        "gaussmle-gpu",
        "gaussmle-rotated-gpu",
        "gaussmle-spherical-gpu",
        "spline",
        "spline-mle",
        "spline-gpu",
        "spline-mle-gpu",
        "avg",
        "vectorfit",
        "vectorfit-gpu",
        "phasor",
    ] = "gausslq",
    eps: float | None = None,
    max_it: int | None = None,
    spline_calibration: dict | None = None,
    vectorfit_parameters: dict | None = None,
    calibration_3d: dict | str | None = None,
    affine_calibration: dict | list | None = None,
    camera_calibration: dict | None = None,
    parallel: bool = True,
    progress: lib.Progress | Literal["console"] | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Localize (i.e., identify and fit) spots in a movie using the
    specified parameters.

    Fits in 2D, or in 3D with ``calibration_3d`` (astigmatism, see
    ``zfit``; for the phasor fit an astigmatic phasor calibration, z from
    the fit itself) or a 3D ``spline_calibration`` (z from the fit
    itself).

    Since v0.10.0: support for frame bounds and ROI for identification +
    all fitting methods.

    Since v0.11.0: astigmatic 3D fitting via ``calibration_3d``, which
    replaces ``localize_3D`` (removed in v1.0.0).

    Since v1.0.0: only the movie is accepted positionally, and the
    identification settings are passed as one
    :class:`IdentificationParameters`.

    Parameters
    ----------
    movie : LoadedMovie
        The input movie, as loaded by ``picasso.io.load_movie``.
    camera_info : dict
        A dictionary containing camera information such as
        `Baseline`, `Sensitivity`, and `Gain`.
    identification_parameters : IdentificationParameters
        How the spots are identified (see :func:`identify`): the method
        with its threshold(s), the size of the box that is cut out around
        each spot and fitted, and the filters applied before identifying.
        The filters apply to the identification only - the spots are
        always cut out of and fitted on the raw movie.
    roi : tuple or list of tuples, optional
        Region of interest (ROI) defined as a tuple of two tuples,
        where the first tuple contains the start coordinates
        (y_start, x_start) and the second tuple contains the end
        coordinates (y_end, x_end). A list of such tuples restricts the
        identification to several (disjoint) regions, and the returned
        localizations then carry a ``roi_id`` column naming the region
        each of them came from (see :func:`add_roi_id`). If None, the
        entire frame is used. Default is None.
    frame_bounds : tuple, optional
        Minimum and maximum frame numbers to consider for the
        identification. If None, all frames are used. Default is None.
    movie_info : list[dict], optional
        Movie metadata, as returned by ``io.load_movie``. If None, only
        the movie size (``Frames``, ``Height`` and ``Width``) is
        recorded. Default is None.
    fitting_method : {"gausslq", "gausslq-spherical", "gausslq-rotated", \
            "gausslq-gpu", "gausslq-rotated-gpu", "gausslq-spherical-gpu", \
            "gaussmle", "gaussmle-spherical", "gaussmle-gpu", \
            "gaussmle-rotated-gpu", "gaussmle-spherical-gpu", "avg", \
            "vectorfit" or "vectorfit-gpu"}, optional
        Which 2D fitting algorithm to use, see ``fit``. Default is
        "gausslq".
    eps : float or None, optional
        The convergence criterion, honored by every iterating method on
        either device (all of them except "avg"). None (the default)
        picks the value that suits the method, see ``fit``.
    max_it : int or None, optional
        The maximum number of iterations per spot, as ``eps``. None (the
        default) picks the value that suits the method, see ``fit``.
    spline_calibration : dict or None, optional
        Cubic-spline PSF calibration (see ``io.load_spline_calibration``),
        required for any "spline*" ``fitting_method`` and ignored otherwise.
        For a 3D spline calibration the resulting localizations contain the
        fitted ``z`` directly, so no separate z-fitting step is needed.
        Default is None.
    vectorfit_parameters : dict or None, optional
        Settings of the "vectorfit" method, see ``fit``. Default is None.
    calibration_3d : dict, str or None, optional
        Astigmatism calibration for fitting z on top of the 2D fit,
        either an already loaded calibration dictionary or a path to a
        YAML file holding one, with the keys:

        - "X Coefficients": list of 7 floats, polynomial coefficients
          for the x-axis calibration curve;
        - "Y Coefficients": list of 7 floats, polynomial coefficients
          for the y-axis calibration curve;
        - "Magnification factor": float, magnification factor of the
          microscope, i.e., the ratio between the actual z position of
          the calibration sample and the estimated z position from the
          localization data.

        For ``fitting_method="phasor"``, an astigmatic phasor calibration
        instead (see ``zfit.calibrate_z_phasor``), from which the phasor
        fit takes z itself (see the ``phasor_calibration`` of ``fit``);
        the two kinds are not interchangeable. Ignored for the "spline*"
        fitting methods, which fit z
        themselves from ``spline_calibration``, and for "vectorfit",
        whose 3D model fits z itself. Not supported for "avg",
        which fits no Gaussian widths, nor for the "*-spherical" methods,
        which constrain sx == sy and so carry no astigmatism. The
        "*-rotated" methods report sx and sy along the rotated principal
        axes, whereas the astigmatism calibration assumes the camera
        axes, so use them for z fitting with care. Default is None (2D
        localization).
    affine_calibration : dict, list, str or None, optional
        Lateral (x, y) corrections to apply after fitting, held outside
        the calibration used for fitting - e.g. a chromatic-aberration
        calibration kept in its own file, whether or not the fit is 3D.
        A calibration dictionary carrying a ``"Lateral transforms"``
        list, the list itself, or the path of a calibration file to read
        them from; several are applied in list order. The corrections
        are in nm; a file written before Picasso 1.0 (camera pixels) is
        converted with ``camera_info["Pixelsize"]`` when loaded. With
        ``calibration_3d`` these run after the corrections that
        calibration carries, so keeping one separate gives the same
        coordinates as appending it to the 3D calibration. A correction
        ``calibration_3d`` or ``spline_calibration`` already carries is
        skipped (with a warning) rather than applied twice. Default is
        None.
    camera_calibration : dict or None, optional
        Per-pixel sCMOS camera calibration (see
        ``io.load_camera_calibration`` and ``scmos.calibrate_scmos``),
        forwarded to ``fit``. When given, its maps replace the scalar
        "Baseline" (and, if a gain map is present, "Sensitivity") of
        ``camera_info``. Default is None.
    parallel : bool, optional
        If True, the spots are identified on a pool of threads (see
        :func:`identify`), and fitted and, with ``calibration_3d``,
        z-fitted on pools of workers (see :func:`fit` and
        ``picasso.zfit.zfit``); if False, all of it runs in the calling
        thread. Default is True.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports the phases
        "Identifying spots" over the frames (see :func:`identify`), then
        those of :func:`fit` ("Cutting spots", "Fitting spots" and, for
        the "spline*" methods, "Computing spline CRLB") and, with
        ``calibration_3d``, those of ``picasso.zfit.zfit``. Default is
        None.

    Returns
    -------
    locs : pd.DataFrame
        Data frame containing the localized spots, with every length
        in nm (see :func:`fit`; the camera pixel size is
        ``camera_info["Pixelsize"]``). With ``roi`` given, a ``roi_id``
        column naming the ROI each of them came from is appended, see
        :func:`add_roi_id`.
    info : list[dict]
        A list of dictionaries containing metadata about the movie and
        the fitting process.

    Examples
    --------
    2D localization with the default least-squares Gaussian fit, of the
    spots whose net gradient exceeds 5000:

    >>> from picasso import io, localize, wavelet
    >>> movie, movie_info = io.load_movie("movie.ome.tif")
    >>> camera_info = {
    ...     "Baseline": 100, "Sensitivity": 0.53, "Gain": 1, "Pixelsize": 130
    ... }
    >>> parameters = localize.IdentificationParameters(
    ...     method=localize.NetGradient(5000), box=7
    ... )
    >>> locs, info = localize.localize(
    ...     movie,
    ...     camera_info=camera_info,
    ...     identification_parameters=parameters,
    ...     movie_info=movie_info,
    ... )

    Spots identified by wavelet segmentation on a background-subtracted
    movie, fitted by maximum likelihood on the GPU:

    >>> parameters = localize.IdentificationParameters(
    ...     method=wavelet.WaveletParameters(threshold=1.0),
    ...     box=7,
    ...     temporal_median_window=100,
    ... )
    >>> locs, info = localize.localize(
    ...     movie,
    ...     camera_info=camera_info,
    ...     identification_parameters=parameters,
    ...     movie_info=movie_info,
    ...     fitting_method="gaussmle-gpu",
    ... )

    Saved with ``io.save_locs("movie_locs.hdf5", locs, info)``, the
    parameters are recorded in the metadata, and
    :meth:`IdentificationParameters.from_info` reads them back.
    """
    assert isinstance(camera_info, dict), "camera_info must be a dict"
    if not isinstance(identification_parameters, IdentificationParameters):
        raise TypeError(
            "identification_parameters must be an IdentificationParameters, "
            f"got {type(identification_parameters).__name__}."
        )
    fit_z, calibration_3d, phasor_calibration = _prepare_calibration_3d(
        calibration_3d,
        fitting_method,
        camera_info.get("Pixelsize"),
        identification_parameters.box,
    )

    # Without movie metadata, record at least the movie size, which every
    # localization file needs (io.MINIMUM_METADATA_KEYS)
    if movie_info is None:
        n_frames, height, width = movie.shape
        movie_info = [{"Frames": n_frames, "Height": height, "Width": width}]

    with lib.tracked_progress(
        progress, "Identifying spots", "frame"
    ) as progress:
        # Identify spots
        identifications, info = identify(
            movie,
            io.strip_mm_metadata(movie_info),
            parameters=identification_parameters,
            roi=roi,
            frame_bounds=frame_bounds,
            parallel=parallel,
            progress=progress,
        )

        # Fit spots
        locs, info = fit(
            movie,
            info,
            camera_info=camera_info,
            identifications=identifications,
            box=identification_parameters.box,
            fitting_method=fitting_method,
            eps=eps,
            max_it=max_it,
            spline_calibration=spline_calibration,
            vectorfit_parameters=vectorfit_parameters,
            phasor_calibration=phasor_calibration,
            camera_calibration=camera_calibration,
            parallel=parallel,
            progress=progress,
        )
        # Before the z fit and the lateral corrections below: both move x/y,
        # which would blur the ROI a localization was detected in.
        locs = add_roi_id(locs, roi, pixelsize=camera_info["Pixelsize"])

        if fit_z:
            # Astigmatic z fitting on top of the 2D fit, see Huang, et al.
            # Science, 2008. zfit only knows gausslq/gaussmle; map the GPU /
            # rotated codes to the corresponding CPU noise model.
            locs, info = zfit.zfit(
                locs=locs,
                info=info,
                calibration=calibration_3d,
                fitting_method=(
                    "gaussmle"
                    if fitting_method.startswith("gaussmle")
                    else "gausslq"
                ),
                filter=0,
                lateral_transforms=affine_calibration,
                parallel=parallel,
                progress=progress,
            )
            # zfit applies both the calibration's own lateral corrections
            # and the separately loaded ones, in that order, and records
            # them - so a correction kept in its own file gives the same
            # coordinates as one appended to the 3D calibration.
            return locs, info

    # Standalone affine corrections (e.g. a chromatic one used without a 3D
    # calibration); those carried by the spline or phasor calibration were
    # already applied by the fit, so they are dropped here rather than
    # applied twice.
    if fitting_method.startswith("spline"):
        applied = spline_calibration
    elif fitting_method == "phasor":
        applied = phasor_calibration
    else:
        applied = None
    return _apply_extra_affine(locs, info, affine_calibration, applied)


#: Camera keys ``fit`` reads off ``camera_info`` (see ``to_photons`` /
#: ``_sensitivity``); the rest of a picasso info list is movie metadata.
#: Pulled out of the info list-of-dicts by ``localize_frames`` when no
#: ``camera_info`` is passed explicitly.
_CAMERA_INFO_KEYS = ("Baseline", "Sensitivity", "Gain", "Pixelsize")


def _camera_info_from_info(info: list[dict] | None) -> dict:
    """Collect the camera parameters from a picasso info list-of-dicts.

    The streaming contract (S0B-2, contract 3) carries the camera info inside
    ``info`` rather than as a separate argument, so ``localize_frames`` pulls
    the keys ``fit`` needs (``Baseline``, ``Sensitivity``, ``Gain`` and,
    optionally, ``Pixelsize``) out of it. Later dicts win, so a
    fit/identify block appended to a raw-movie block can override it.
    """
    camera_info: dict = {}
    for entry in info or []:
        if isinstance(entry, dict):
            for key in _CAMERA_INFO_KEYS:
                if key in entry:
                    camera_info[key] = entry[key]
    return camera_info


class _InMemoryMovie(io.AbstractPicassoMovie):
    """Minimal ``AbstractPicassoMovie`` backed by an in-memory frame stack.

    ``fit`` asserts its movie is an ``AbstractPicassoMovie`` (or a memmap) so
    that filtered movie views cannot reach it; a raw in-memory stack is a
    legitimate thing to fit, so ``localize_frames`` wraps one in this thin
    adapter that just delegates to the underlying ndarray. Spots are cut with
    the same per-frame slicing as the memmap path (``_cut_spots_framebyframe``
    vs ``_cut_spots_numba``), so the localizations are identical.
    """

    def __init__(self, frames, info: list[dict] | None = None):
        super().__init__()
        self._frames = np.asarray(frames)
        if self._frames.ndim != 3:
            raise ValueError(
                "frames must be a 3D (n_frames, height, width) stack; got "
                f"shape {self._frames.shape!r}"
            )
        self._info = info or []
        self.shape = self._frames.shape

    @property
    def n_frames(self) -> int:
        # Derived so it cannot desync from the backing array; the localize
        # pipeline reads ``len(movie)`` and ``movie.shape``, but other movie
        # classes expose ``n_frames`` and callers may expect it too.
        return self._frames.shape[0]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return None

    def info(self):
        return self._info[0] if self._info else {}

    def camera_parameters(self, config: dict) -> dict:
        return super().camera_parameters(config)

    def __getitem__(self, it):
        return self._frames[it]

    def __iter__(self):
        return iter(self._frames)

    def __len__(self) -> int:
        return len(self._frames)

    def get_frame(self, index: int):
        return self._frames[index]

    def tofile(self, file_handle, byte_order=None):
        frames = self._frames
        if byte_order is not None:
            frames = frames.astype(frames.dtype.newbyteorder(byte_order))
        frames.tofile(file_handle)

    @property
    def dtype(self):
        return self._frames.dtype


def localize_frames(
    frames,
    info: list[dict] | None,
    *,
    identification_parameters: IdentificationParameters,
    start_frame: int = 0,
    camera_info: dict | None = None,
    fitting_method: str = "gausslq",
    eps: float | None = None,
    max_it: int | None = None,
    spline_calibration: dict | None = None,
    vectorfit_parameters: dict | None = None,
    camera_calibration: dict | None = None,
    parallel: bool = True,
    progress: lib.Progress | Literal["console"] | None = None,
) -> pd.DataFrame:
    """Localize an in-memory frame stack, GUI-free (streaming/live input).

    A thin wrapper around :func:`localize` (identify + fit) for batched or
    live acquisition: it takes an in-memory frame stack instead of a movie
    loaded from disk and assigns absolute frame indices, so successive batches
    concatenate into one growing localization table. It runs no new
    localization algorithm - the fit is exactly the one :func:`localize`
    (and Picasso: Localize) runs, so the result matches that path spot for
    spot on the same frames and parameters.

    Implements contract 3 of the S0B-2 shared data contracts.

    Parameters
    ----------
    frames : array-like
        In-memory frame stack, a 3D ``(n_frames, height, width)`` array (or
        anything :func:`numpy.asarray` turns into one). An already-loaded
        movie (a memmap or an ``io.AbstractPicassoMovie``) is used as-is.
    info : list of dict or None
        Picasso info list-of-dicts: movie metadata and, unless
        ``camera_info`` is passed, the camera parameters (``Baseline``,
        ``Sensitivity``, ``Gain`` and, optionally, ``Pixelsize``),
        which are read out of it (see :func:`_camera_info_from_info`).
    identification_parameters : IdentificationParameters
        How the spots are identified, as in :func:`localize`.
    start_frame : int, optional
        Absolute index of the first frame in ``frames``. The returned
        ``frame`` column is offset by this, so a caller that increments it by
        each batch's frame count gets one table whose frame indices are
        absolute and contiguous across batch boundaries. Default is 0.
    camera_info : dict or None, optional
        Camera parameters, overriding those found in ``info``. Default None
        (read them from ``info``).
    fitting_method : str, optional
        Which fitting algorithm to use, see :func:`fit`. Default ``"gausslq"``
        (GPU variants such as ``"gausslq-gpu"`` run on the GPU if available).
    eps, max_it, spline_calibration, vectorfit_parameters, \
camera_calibration, parallel
        Forwarded to :func:`localize` unchanged.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports the phases
        of :func:`localize`. Default is None.

    Returns
    -------
    locs : pd.DataFrame
        The localization table, columns ``frame, x, y, photons, sx, sy, bg,
        lpx, lpy, net_gradient`` (plus ``z``/``lpz`` for a 3D spline fit), as
        :func:`localize` returns them, with ``frame`` shifted by
        ``start_frame``.
    """
    assert isinstance(start_frame, (int, np.integer)) and start_frame >= 0, (
        "start_frame must be a non-negative integer"
    )
    if camera_info is None:
        camera_info = _camera_info_from_info(info)
    else:
        # ``fit`` fills a missing "Pixelsize" into camera_info in place; copy
        # it so a caller reusing one dict across streaming batches is not
        # silently mutated.
        camera_info = dict(camera_info)

    if isinstance(frames, (io.AbstractPicassoMovie, np.memmap)):
        movie = frames
    else:
        movie = _InMemoryMovie(frames, info)

    locs, _ = localize(
        movie,
        camera_info=camera_info,
        identification_parameters=identification_parameters,
        movie_info=info if info is not None else [],
        fitting_method=fitting_method,
        eps=eps,
        max_it=max_it,
        spline_calibration=spline_calibration,
        vectorfit_parameters=vectorfit_parameters,
        camera_calibration=camera_calibration,
        parallel=parallel,
        progress=progress,
    )

    if start_frame:
        # Shift into absolute coordinates without changing the column dtype,
        # so a batch starting at 0 is byte-for-byte the non-streaming table.
        # ``frame`` is uint32, so the absolute index is assumed to stay below
        # 2**32 (~4.3e9 frames), which holds for any real acquisition.
        locs = locs.copy()
        locs["frame"] = (locs["frame"].to_numpy() + start_frame).astype(
            locs["frame"].dtype
        )
    return locs


def _validate_calibration_3d(
    calibration_3d: dict | str | None,
    fitting_method: str,
) -> bool:
    """Whether an astigmatic z fit is to be run after the 2D fit, i.e.
    ``calibration_3d`` was given and the fitting method supports it."""
    if calibration_3d is None:
        return False
    assert isinstance(calibration_3d, (dict, str)), (
        "calibration_3d must be a dict or a path to a YAML file"
    )
    if fitting_method.startswith("spline"):
        # The spline PSF fit recovers z itself, from spline_calibration.
        warnings.warn(
            "Ignoring calibration_3d: the spline PSF fit recovers z itself, "
            "using spline_calibration.",
            stacklevel=3,
        )
        return False
    if fitting_method.startswith("vectorfit"):
        # The 3D vectorial PSF model fits z itself.
        warnings.warn(
            "Ignoring calibration_3d: VectorFit fits z itself with its 3D "
            "model (see vectorfit_parameters).",
            stacklevel=3,
        )
        return False
    assert fitting_method != "avg", (
        "astigmatic z fitting (calibration_3d) requires fitted Gaussian "
        "widths, which 'avg' does not provide"
    )
    assert "spherical" not in fitting_method, (
        "astigmatic z fitting (calibration_3d) is not possible with the "
        "spherical Gaussian methods, which constrain sx == sy and thus "
        "carry no astigmatism"
    )
    return True


def _warn_duplicate_affine(duplicates: list) -> None:
    """Warn that corrections the fit's own calibration already applies were
    dropped, so they are not applied twice."""
    if duplicates:
        warnings.warn(
            "Skipping "
            + ", ".join(lib.describe_lateral_transforms(duplicates))
            + ": the calibration used for fitting already carries this "
            "affine correction and applies it itself. Applying it again "
            "would correct the coordinates twice.",
            lib.DuplicateLateralTransformWarning,
            stacklevel=3,
        )


def _apply_extra_affine(
    locs: pd.DataFrame,
    info: list[dict],
    affine_calibration: dict | list | None,
    applied: dict | list | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Apply affine corrections that are not carried by the fit's own
    calibration (e.g. a standalone chromatic one) and record them in the
    metadata. Corrections ``applied`` already covers are dropped instead of
    applied a second time. A no-op when there are none."""
    extra, duplicates = lib.drop_duplicate_lateral_transforms(
        lib.resolve_lateral_transforms(
            affine_calibration, lib.get_from_metadata(info, "Pixelsize")
        ),
        applied,
    )
    _warn_duplicate_affine(duplicates)
    if not extra:
        return locs, info
    locs = lib.apply_lateral_transforms(locs, extra)
    info = info + [
        {
            **lib.step_info("Affine correction"),
            "Lateral corrections applied": lib.describe_lateral_transforms(
                extra
            ),
        }
    ]
    return locs, info


def check_nena(
    locs: pd.DataFrame,
    info: list[dict] | None = None,
    *,
    progress: lib.Progress | Literal["console"] | None = None,
) -> float:
    """Calculate the NeNA (experimental localization precision) from
    localizations.

    Parameters
    ----------
    locs : pd.DataFrame
        Data frame containing the localized spots.
    info : list of dicts or None, optional
        Metadata of ``locs``. Not used; accepted so that the call
        matches the other functions on localizations. Default is None.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports the phase(s)
        of ``picasso.postprocess.nena``. Default is None.

    Returns
    -------
    nena : float
        The NeNA value in nm, representing the experimental
        localization precision; NaN if it could not be calculated.
    """
    locs = locs[0:MAX_LOCS]
    try:
        result, nena = postprocess.nena(locs, info, progress=progress)
    except lib.OperationCanceled:
        raise
    except Exception as error:
        _log.warning("NeNA could not be calculated: %s", error)
        nena = float("nan")
    _log.info("NeNA: %.2f nm.", nena)
    return nena


def check_kinetics(locs: pd.DataFrame, info: list[dict]) -> float:
    """Calculate the mean length of binding events from localizations.

    Parameters
    ----------
    locs : pd.DataFrame
        Data frame containing the localized spots.
    info : list of dicts
        A list of dictionaries containing metadata about the movie.

    Returns
    -------
    len_mean : float
        The mean length of binding events in frames.
    """
    locs = locs.iloc[0:MAX_LOCS]
    locs, _ = postprocess.link(locs, info)
    len_mean = locs.len.mean()
    _log.info("Mean length of the binding events: %.2f frames.", len_mean)
    return len_mean


def check_drift(
    locs: pd.DataFrame,
    info: list[dict],
    *,
    progress: lib.Progress | Literal["console"] | None = None,
) -> tuple[float, float]:
    """Estimate the drift of localizations in x and y directions.

    Parameters
    ----------
    locs : pd.DataFrame
        Data frame containing the localized spots.
    info : list[dict]
        A list of dictionaries containing metadata about the movie.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports the phases
        of ``picasso.postprocess.undrift`` (segmentation, then the
        correlation of the segment pairs). Default is None.

    Returns
    -------
    drift_x : float
        The estimated mean drift in the x direction (nm).
    drift_y : float
        The estimated mean drift in the y direction (nm).
    """
    steps = int(len(locs) // (MAX_LOCS))
    steps = max(1, steps)
    locs = locs[::steps]

    n_frames = lib.get_from_metadata(info, "Frames", raise_error=True)
    segmentation = max(1, int(n_frames // 10))

    _log.info("Estimating drift with segmentation %d.", segmentation)
    _, _, drift = postprocess.undrift(
        locs,
        info,
        segmentation=segmentation,
        display=False,
        progress=progress,
    )
    drift_x = float(drift["x"].mean())
    drift_y = float(drift["y"].mean())

    _log.info("Drift: X %.2f, Y %.2f.", drift_x, drift_y)

    return (drift_x, drift_y)


def get_file_summary(
    file: str,
    file_hdf: str,
    drift: tuple[float, float] | None = None,
    len_mean: float | None = None,
    nena: float | None = None,
    progress: lib.Progress | Literal["console"] | None = None,
) -> dict:
    """Generate a summary of the localization file, including metadata
    and statistics about the localizations.

    Parameters
    ----------
    file : str
        The path to the localization file (HDF5 format).
    file_hdf : str
        The path to the HDF5 file containing localizations.
    drift : tuple[float, float] | None, optional
        A tuple containing the drift in x and y directions. If None,
        the drift will be calculated from the localizations.
    len_mean : float | None, optional
        The mean length of binding events in frames. If None, it will
        be calculated from the localizations.
    nena : float | None, optional
        The NeNA value in nm. If None, it will be calculated from the
        localizations.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports the phases
        of :func:`check_nena` and :func:`check_drift` for the values that
        are calculated. Default is None.

    Returns
    -------
    summary : dict
        A dictionary containing the summary of the localization file,
        including metadata and statistics about the localizations.
    """
    if file_hdf is None:
        base, ext = os.path.splitext(file)
        file_hdf = base + "_locs.hdf5"

    locs, info = io.load_locs(file_hdf)

    summary = {}

    for col in MEAN_COLS:
        try:
            summary[col + "_mean"] = locs[col].mean()
            summary[col + "_std"] = locs[col].std()
        except KeyError:
            summary[col + "_mean"] = float("nan")
            summary[col + "_std"] = float("nan")

    for col in SET_COLS:
        col_ = col.lower()
        for inf in info:
            if col in inf:
                summary[col_] = inf[col]

    for col in SET_COLS:
        col_ = col.lower()
        if col_ not in summary:
            summary[col_] = float("nan")

    with lib.tracked_progress(progress, "Calculating NeNA") as progress:
        nena_nm = (
            check_nena(locs, info, progress=progress) if nena is None else nena
        )
        len_mean = check_kinetics(locs, info) if len_mean is None else len_mean
        drift_x, drift_y = (
            check_drift(locs, info, progress=progress)
            if drift is None
            else drift
        )

    summary["len_mean"] = len_mean
    summary["n_locs"] = len(locs)
    summary["locs_frame"] = len(locs) / summary["frames"]
    # the drift is in nm; the columns keep their names for the database
    summary["drift_x"] = drift_x
    summary["drift_y"] = drift_y
    summary["nena_nm"] = nena_nm
    summary["nena_px"] = nena_nm / summary["pixelsize"]
    summary["filename"] = os.path.normpath(file)
    summary["filename_hdf"] = file_hdf
    summary["file_created"] = datetime.fromtimestamp(os.path.getmtime(file))
    summary["entry_created"] = datetime.now()
    return summary


def db_filename() -> str:
    """Return the path to the SQLite database of localization summaries.

    The database is stored in the user's home directory under the
    ``.picasso`` folder, which is created if needed.

    Returns
    -------
    path : str
        Absolute path of the database file.
    """
    home = os.path.expanduser("~")
    picasso_dir = os.path.join(home, ".picasso")
    os.makedirs(picasso_dir, exist_ok=True)
    return os.path.abspath(os.path.join(picasso_dir, "app_0410.db"))


def _save_file_summary(summary: dict) -> None:
    """Save the summary of a localization file to a SQLite database."""
    save_file_summaries(pd.Series(summary, index=summary.keys()).to_frame().T)


def save_file_summaries(summaries: pd.DataFrame) -> None:
    """Append localization file summaries to the ``files`` table of the
    database (see ``db_filename``).

    A table created by an older Picasso version lacks the columns added
    since, for example new localization columns, which would make the
    insert fail. These columns are added to the table first and are
    empty (NULL) for the rows already in it.

    Parameters
    ----------
    summaries : pd.DataFrame
        One row per file, with the keys of :func:`get_file_summary` as
        columns.
    """
    with closing(sqlite3.connect(db_filename())) as connection, connection:
        # the names of the columns, if the table exists
        existing = {
            row[1] for row in connection.execute("PRAGMA table_info(files)")
        }
        if existing:
            for column, values in summaries.items():
                if column in existing:
                    continue
                # a summary row built from a dict has object dtype, so the
                # type is inferred from the values; an all-empty column is
                # taken as numeric, as are all statistics columns
                kind = pd.api.types.infer_dtype(values, skipna=True)
                if kind.startswith("datetime"):
                    sql_type = "TIMESTAMP"
                elif kind in (
                    "empty",
                    "floating",
                    "integer",
                    "mixed-integer-float",
                ):
                    sql_type = "FLOAT"
                else:
                    sql_type = "TEXT"
                name = column.replace('"', '""')
                connection.execute(
                    f'ALTER TABLE files ADD COLUMN "{name}" {sql_type}'
                )
        summaries.to_sql(
            "files", con=connection, if_exists="append", index=False
        )


def add_file_to_db(
    file: str,
    file_hdf: str,
    drift: tuple[float, float] | None = None,
    len_mean: float | None = None,
    nena: float | None = None,
    progress: lib.Progress | Literal["console"] | None = None,
) -> None:
    """Add a localization file summary to the SQLite database.

    Parameters
    ----------
    file : str
        Path of the analyzed file, as in :func:`get_file_summary`.
    file_hdf : str
        The path to the HDF5 file containing localizations.
    drift : tuple[float, float] | None, optional
        Drift in x and y. If None, it is calculated from the
        localizations.
    len_mean : float | None, optional
        Mean length of binding events in frames. If None, it is
        calculated from the localizations.
    nena : float | None, optional
        NeNA value in nm. If None, it is calculated from the
        localizations.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports the phases
        of :func:`get_file_summary`. Default is None.

    Notes
    -----
    The summary is built by :func:`get_file_summary` and appended to the
    ``files`` table of the database (see ``db_filename``).
    """
    summary = get_file_summary(
        file, file_hdf, drift, len_mean, nena, progress=progress
    )
    _save_file_summary(summary)


def _movie_to_image(movie) -> np.ndarray:
    """Collapse a picasso movie to a single 2D float32 image on the
    original intensity (raw-count) scale. Multi-frame movies are
    averaged; single-frame movies are passed through. Keeping the raw
    scale means the net gradient computed during bead detection is
    comparable to the "Min. Net Gradient" used for normal localization.
    Frames are read one-at-a-time so the lazy-loading movie classes in
    ``picasso.io`` don't have to materialize the full stack at once."""
    n = len(movie)
    if n == 0:
        raise ValueError("Movie has zero frames.")
    if n == 1:
        return np.asarray(movie[0], dtype=np.float32)
    acc = np.zeros(np.asarray(movie[0]).shape, dtype=np.float64)
    for i in range(n):
        acc += np.asarray(movie[i], dtype=np.float64)
    return (acc / n).astype(np.float32)


def _lateral_detect_beads(
    image: np.ndarray,
    box: int,
    identification_method: IdentificationMethod,
) -> np.ndarray:
    """Detect bead candidates using the standard spot identification
    (local maxima above a minimum net gradient, or the wavelet
    segmentation).

    Parameters
    ----------
    image : np.ndarray
        2D image to detect beads in.
    box : int
        Box size used by ``identify_in_image`` (also sets the minimum
        distance between two beads detected by their net gradient).
        Should be an odd integer.
    identification_method : NetGradient or wavelet.WaveletParameters
        How the beads are detected, see :class:`IdentificationParameters`.

    Returns
    -------
    np.ndarray
        (N, 2) array of [row, col] integer coordinates.
    """
    y, x, _ = _identify_in_crop(
        np.float32(image), box, _validate_method(identification_method)
    )
    return np.column_stack((y, x))


def _lateral_refine_bead_positions(
    image: np.ndarray, coarse: np.ndarray, box: int
) -> np.ndarray:
    """Refine coarse bead positions to sub-pixel accuracy using the
    standard 2D Gaussian least-squares spot fitting.

    Parameters
    ----------
    image : np.ndarray
        2D image the beads were detected in.
    coarse : np.ndarray
        (N, 2) array of integer [row, col] bead positions.
    box : int
        Box size cut out around each bead for fitting. Should match the
        detection box so every spot lies fully inside the image.

    Returns
    -------
    np.ndarray
        (M, 2) array of refined [row, col] coordinates (M <= N; spots
        whose fit did not converge to a finite position are dropped).
    """
    if len(coarse) == 0:
        return np.empty((0, 2))
    ids = pd.DataFrame(
        {
            "frame": np.zeros(len(coarse), dtype=np.int32),
            "x": coarse[:, 1].astype(np.int32),
            "y": coarse[:, 0].astype(np.int32),
            "net_gradient": np.ones(len(coarse), dtype=np.float32),
        }
    )
    # Treat the single image as a one-frame movie; an identity camera
    # leaves the pixel values unchanged (the fit only needs relative
    # intensities to localize each bead).
    camera_info = {"Baseline": 0, "Sensitivity": 1.0, "Gain": 1}
    spots = get_spots(image[np.newaxis], ids, box=box, camera_info=camera_info)
    theta = fit_spots_gauss(spots.astype(np.float32))
    # positions on the image grid (camera pixels), as the coarse ones
    locs = locs_from_fits_gauss(ids, theta, box=box, em=False, pixelsize=1.0)
    refined = np.column_stack((locs["y"].to_numpy(), locs["x"].to_numpy()))
    return refined[np.isfinite(refined).all(axis=1)]


def _lateral_coarse_transform(
    coords_ref: np.ndarray,
    coords_mov: np.ndarray,
    box: int,
    frame_shape: tuple[int, int],
):
    """A coarse ``mov -> ref`` affine (``[x, y]``, camera pixels) that
    lines the two bead sets up, searching every mirror orientation.

    The bead sets are registered by ICP from the identity and from one seed
    per mirror orientation (``registration.overlapping_channel_seeds``), and
    the seed that ends with the most pairs wins; the identity wins a tie, so
    images that overlap are paired as they always were. This is what lets a
    color channel that a second camera mirrors, or that sits further off
    than the pairing radius, be calibrated at all. None if no orientation
    pairs enough beads, e.g. with fewer than three of them; the caller then
    pairs the raw positions."""
    from . import registration

    if len(coords_ref) < 3 or len(coords_mov) < 3:
        return None
    ref_xy = np.asarray(coords_ref, dtype=np.float64)[:, ::-1]
    mov_xy = np.asarray(coords_mov, dtype=np.float64)[:, ::-1]
    seeds = registration.overlapping_channel_seeds(
        "affine", mov_xy, ref_xy, frame_shape
    )
    try:
        with warnings.catch_warnings():
            # only the pairing is wanted here; the transform itself is
            # refitted from the pairs with the model the user chose
            warnings.simplefilter("ignore")
            info = registration.register_from_point_sets(
                {0: mov_xy},
                {0: ref_xy},
                "affine",
                box,
                seed=seeds,
                max_pair_distance=_LATERAL_MATCH_MAX_DIST_PX,
                min_pairs=3,
            )
    except ValueError:
        return None
    return info["transform"]


def _lateral_match_bead_pairs(
    coords_ref: np.ndarray,
    coords_mov: np.ndarray,
    return_indices: bool = False,
    coarse=None,
) -> tuple:
    """Match beads via mutual nearest-neighbor with a distance threshold.
    Returns (pairs_ref, pairs_mov), each (M, 2).

    With ``coarse`` (a ``mov -> ref`` transform in ``[x, y]``, see
    :func:`_lateral_coarse_transform`), the moving beads are compared after
    mapping them through it, so a mirrored or far-displaced image is paired
    too; the pairs returned are the original positions either way.

    With ``return_indices``, the indices the pairs have in ``coords_ref``
    and ``coords_mov`` are returned as well, so a caller can tell which
    detections stayed unmatched - the Localize viewer grays those out when
    it draws the pairing (see ``Window.draw_affine_pairing``)."""
    if len(coords_ref) == 0 or len(coords_mov) == 0:
        empty = np.empty((0, 2))
        if return_indices:
            idx = np.empty(0, dtype=int)
            return empty, empty, idx, idx
        return empty, empty
    compared = (
        coords_mov
        if coarse is None
        else coarse.apply(np.asarray(coords_mov, dtype=np.float64)[:, ::-1])[
            :, ::-1
        ]
    )
    D = cdist(coords_ref, compared)
    nn_r2m = np.argmin(D, axis=1)
    nn_m2r = np.argmin(D, axis=0)
    pairs_r, pairs_m, idx_r, idx_m = [], [], [], []
    for i, j in enumerate(nn_r2m):
        if D[i, j] < _LATERAL_MATCH_MAX_DIST_PX and nn_m2r[j] == i:
            pairs_r.append(coords_ref[i])
            pairs_m.append(coords_mov[j])
            idx_r.append(i)
            idx_m.append(j)
    pairs_ref = np.array(pairs_r) if pairs_r else np.empty((0, 2))
    pairs_mov = np.array(pairs_m) if pairs_m else np.empty((0, 2))
    if return_indices:
        return (
            pairs_ref,
            pairs_mov,
            np.asarray(idx_r, dtype=int),
            np.asarray(idx_m, dtype=int),
        )
    return pairs_ref, pairs_mov


# A bead pair whose residual exceeds this many times the median (but at
# least this many pixels) is dropped before the final fit.
_LATERAL_TRIM_FACTOR = 3.0
_LATERAL_TRIM_FLOOR_PX = 2.0


def _estimate_lateral_transform(
    src: np.ndarray,
    dst: np.ndarray,
    model: str = "affine",
) -> tuple[tform.Transform, np.ndarray]:
    """Fit the ``src -> dst`` lateral correction from ``[row, col]``
    correspondences, rejecting outliers.

    Returns ``(transform, keep)``, where ``keep`` is the boolean mask of the
    pairs the returned transform was fitted on.

    The pairs come from mutual-nearest-neighbor matching, which has no
    outlier rejection of its own: a single mismatched bead barely perturbs a
    6-DOF affine but visibly warps an 8-DOF homography and wrecks a degree-3
    polynomial. So the transform is fitted once, the pairs whose residual is
    far from the median are dropped, and it is refitted - the same trim the
    signal re-registration in :mod:`picasso.spline` uses.
    """
    src_xy = np.asarray(src, dtype=np.float64)[:, ::-1]
    dst_xy = np.asarray(dst, dtype=np.float64)[:, ::-1]
    transform = tform.estimate(src_xy, dst_xy, model)
    keep = np.ones(len(src_xy), dtype=bool)
    distance = np.hypot(*(dst_xy - transform.apply(src_xy)).T)
    cutoff = max(
        _LATERAL_TRIM_FLOOR_PX,
        _LATERAL_TRIM_FACTOR * float(np.median(distance)),
    )
    trimmed = distance <= cutoff
    if trimmed.sum() >= tform.min_points(model) and not trimmed.all():
        keep = trimmed
        transform = tform.estimate(src_xy[keep], dst_xy[keep], model)
    return transform, keep


def _normalize_img(img: np.ndarray) -> np.ndarray:
    """Rescale an image to [0, 1] for RGB overlay display."""
    mn, mx = img.min(), img.max()
    return (img - mn) / (mx - mn + 1e-12)


def _prep_for_xcorr(x: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-variance normalize a patch before cross-correlating."""
    x = x - x.mean()
    s = x.std()
    return x / (s + 1e-12)


def _bead_xcorr_mean(
    frame_a: np.ndarray,
    coords_a: np.ndarray,
    frame_b: np.ndarray,
    coords_b: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Mean cross-correlation of matched bead crops across two frames.

    Parameters
    ----------
    frame_a : np.ndarray
        2D image of the first frame.
    coords_a : np.ndarray
        ``(n_pairs, 2)`` bead positions ``(y, x)`` in ``frame_a``.
    frame_b : np.ndarray
        2D image of the second frame, same shape as ``frame_a``.
    coords_b : np.ndarray
        ``(n_pairs, 2)`` positions ``(y, x)`` of the matched beads in
        ``frame_b``.

    Returns
    -------
    mean_xcorr : np.ndarray
        The averaged cross-correlation map, or zeros if no pair yielded a
        usable crop.
    count : int
        Number of pairs that contributed.
    """
    crop_r = _AFFINE_XCORR_HALF_WIDTH
    acc, count = None, 0
    ny, nx = frame_a.shape
    for (ry_a, rx_a), (ry_b, rx_b) in zip(
        coords_a.astype(int), coords_b.astype(int)
    ):
        ya0 = max(0, ry_a - crop_r)
        ya1 = min(ny, ry_a + crop_r)
        xa0 = max(0, rx_a - crop_r)
        xa1 = min(nx, rx_a + crop_r)
        yb0 = max(0, ry_b - crop_r)
        yb1 = min(ny, ry_b + crop_r)
        xb0 = max(0, rx_b - crop_r)
        xb1 = min(nx, rx_b + crop_r)
        pa = frame_a[ya0:ya1, xa0:xa1]
        pb = frame_b[yb0:yb1, xb0:xb1]
        if pa.shape[0] < 4 or pb.shape[0] < 4:
            continue
        cc = fftconvolve(
            _prep_for_xcorr(pa), _prep_for_xcorr(pb[::-1, ::-1]), mode="full"
        )
        cc -= cc.min()
        if acc is None:
            acc = np.zeros_like(cc)
        if cc.shape == acc.shape:
            acc += cc
            count += 1
    if count == 0 or acc is None:
        s = 4 * crop_r - 1
        return np.zeros((s, s)), 0
    return acc / count, count


def _xcorr_gaussian2d(xy, x0, y0, sx, sy, amp, bg):
    """2D Gaussian model for sub-pixel cross-correlation peak fitting."""
    x, y = xy
    return bg + amp * np.exp(
        -((x - x0) ** 2 / (2 * sx**2) + (y - y0) ** 2 / (2 * sy**2))
    )


def _xcorr_peak_nm(cc: np.ndarray, nm: float) -> tuple[float, float]:
    """Sub-pixel cross-correlation peak of the image-grid correlogram
    ``cc``, in nm (``nm`` is the camera pixel size)."""
    py, px = np.unravel_index(np.argmax(cc), cc.shape)
    cy_cc, cx_cc = cc.shape[0] // 2, cc.shape[1] // 2
    r = 5
    y0 = max(0, py - r)
    y1 = min(cc.shape[0], py + r + 1)
    x0 = max(0, px - r)
    x1 = min(cc.shape[1], px + r + 1)
    patch = cc[y0:y1, x0:x1]
    nyp, nxp = patch.shape
    yg, xg = np.mgrid[0:nyp, 0:nxp].astype(float)
    try:
        popt, _ = curve_fit(
            _xcorr_gaussian2d,
            (xg.ravel(), yg.ravel()),
            patch.ravel(),
            p0=[
                nxp / 2,
                nyp / 2,
                2.0,
                2.0,
                patch.max() - patch.min(),
                patch.min(),
            ],
            maxfev=400,
        )
        sub_px = x0 + popt[0] - cx_cc
        sub_py = y0 + popt[1] - cy_cc
    except Exception:
        sub_px = float(px - cx_cc)
        sub_py = float(py - cy_cc)
    return sub_py * nm, sub_px * nm


def _alignment_title(
    decomp: dict,
    n_pairs: int,
    transform_type: str,
    ref_path: str,
    target_path: str,
) -> str:
    """Build the suptitle for the lateral-alignment QC figure.
    ``decomp`` is the decomposition of the transform in nm."""
    trans_str = f"Tx={decomp['tx_nm']:.1f} nm  Ty={decomp['ty_nm']:.1f} nm"
    title = (
        f"Alignment check  |  {n_pairs} bead pairs  |  "
        f"Scale X={decomp['scale_x']:.5f}  Y={decomp['scale_y']:.5f}  "
        f"Rot={decomp['rotation_deg']:.4f}°  " + trans_str
    )
    if decomp.get("mirror"):
        # the rotation above has this flip removed (Transform.decompose)
        title += f"  |  mirrored (flip {decomp.get('flip_axis')})"
    title = f"{transform_type.capitalize()}  |  " + title
    if ref_path or target_path:
        title += (
            f"\nref: {os.path.basename(ref_path)}   "
            f"target: {os.path.basename(target_path)}"
        )
    return title


def _lateral_plot_alignment(
    img_ref: np.ndarray,
    img_mov: np.ndarray,
    img_cor: np.ndarray,
    pairs_ref: np.ndarray,
    decomp: dict,
    n_pairs: int,
    pixelsize: float,
    save_path: str = "",
    ref_path: str = "",
    target_path: str = "",
    transform_type: str = "astigmatism",
) -> None:
    """Four-panel QC figure: overlay before/after correction and mean
    per-bead cross-correlation before/after correction.

    The images and bead positions are on the camera pixel grid; the
    axes are scaled with ``pixelsize`` (nm) and labeled in nm, and
    ``decomp`` is the decomposition of the transform in nm.
    """
    nm = float(pixelsize)
    unit = "nm"

    ref_n = _normalize_img(img_ref)
    mov_n = _normalize_img(img_mov)
    cor_n = _normalize_img(img_cor)

    cc_raw, n_raw = _bead_xcorr_mean(ref_n, pairs_ref, mov_n, pairs_ref)
    cc_cor, n_cor = _bead_xcorr_mean(ref_n, pairs_ref, cor_n, pairs_ref)

    dy_raw, dx_raw = _xcorr_peak_nm(cc_raw, nm) if n_raw > 0 else (0.0, 0.0)
    dy_cor, dx_cor = _xcorr_peak_nm(cc_cor, nm) if n_cor > 0 else (0.0, 0.0)
    off_raw = np.hypot(dy_raw, dx_raw)
    off_cor = np.hypot(dy_cor, dx_cor)

    # constrained: tight_layout cannot place the colorbars' nested grids
    fig = plt.figure(figsize=(11, 11), layout="constrained")
    title = _alignment_title(
        decomp, n_pairs, transform_type, ref_path, target_path
    )
    fig.suptitle(title, fontsize=10, fontweight="bold")
    gs = gridspec.GridSpec(2, 2, figure=fig)

    ext = [0, img_ref.shape[1] * nm, img_ref.shape[0] * nm, 0]

    ax = fig.add_subplot(gs[0])
    ax.imshow(
        np.clip(np.stack([mov_n, ref_n, mov_n], axis=-1), 0, 1), extent=ext
    )
    ax.set_title(
        "Overlay  BEFORE\nRef (green) | Target (magenta)",
        fontsize=9,
        fontweight="bold",
    )
    ax.axis("off")

    ax = fig.add_subplot(gs[1])
    ax.imshow(
        np.clip(np.stack([cor_n, ref_n, cor_n], axis=-1), 0, 1), extent=ext
    )
    ax.set_title(
        "Overlay  AFTER\nRef (green) | Corrected (magenta)",
        fontsize=9,
        fontweight="bold",
    )
    ax.axis("off")

    lag = (np.arange(cc_raw.shape[1]) - cc_raw.shape[1] // 2) * nm
    e_cc = [lag[0], lag[-1], lag[-1], lag[0]]
    vmax = max(cc_raw.max(), cc_cor.max(), 1e-12)

    ax = fig.add_subplot(gs[2])
    im = ax.imshow(
        cc_raw,
        cmap="hot",
        extent=e_cc,
        vmin=0,
        vmax=vmax,
        aspect="equal",
        interpolation="bilinear",
    )
    ax.grid(False)
    ax.axhline(0, color="cyan", lw=1.0, ls="--", alpha=0.7)
    ax.axvline(0, color="cyan", lw=1.0, ls="--", alpha=0.7)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(
        f"Mean bead cross-corr  BEFORE\n"
        f"peak ({dx_raw:.1f}, {dy_raw:.1f}) {unit}  "
        f"|offset| = {off_raw:.1f} {unit}",
        fontsize=9,
        fontweight="bold",
    )
    ax.set_xlabel(f"Δx ({unit})")
    ax.set_ylabel(f"Δy ({unit})")

    ax = fig.add_subplot(gs[3])
    im2 = ax.imshow(
        cc_cor,
        cmap="hot",
        extent=e_cc,
        vmin=0,
        vmax=vmax,
        aspect="equal",
        interpolation="bilinear",
    )
    ax.grid(False)
    ax.axhline(0, color="cyan", lw=1.0, ls="--", alpha=0.7)
    ax.axvline(0, color="cyan", lw=1.0, ls="--", alpha=0.7)
    plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(
        f"Mean bead cross-corr  AFTER\n"
        f"peak ({dx_cor:.1f}, {dy_cor:.1f}) {unit}  "
        f"|offset| = {off_cor:.1f} {unit}",
        fontsize=9,
        fontweight="bold",
    )
    ax.set_xlabel(f"Δx ({unit})")
    ax.set_ylabel(f"Δy ({unit})")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def fit_lateral_transform(
    movie_ref,
    movie_target,
    *,
    calibration: dict,
    box: int,
    identification_method: IdentificationMethod,
    pixelsize: float,
    transform_type: str = "astigmatism",
    ref_path: str = "",
    target_path: str = "",
    model: str = "affine",
) -> tuple[dict, dict]:
    """Fit the target -> reference transform and append it to a calibration.

    The transform is fitted on the bead positions of the two images
    (camera pixels) and stored in nm, the unit of the coordinates it
    corrects (``picasso.transforms.Transform.rescaled``). It is appended
    to ``calibration``'s ordered list of affine corrections. This is the
    computational half of
    :func:`calibrate_lateral_transform`. It touches no matplotlib state, so
    it is safe to call from a worker thread; the returned ``qc`` dict
    carries everything :func:`plot_lateral_calibration` needs to draw the
    diagnostic figure afterwards (on the GUI thread, where matplotlib must
    be driven from).

    Since v1.0.0: only ``movie_ref`` and ``movie_target`` are accepted
    positionally.

    Parameters
    ----------
    movie_ref, movie_target : AbstractPicassoMovie
        As in :func:`calibrate_lateral_transform`.
    calibration : dict
        As in :func:`calibrate_lateral_transform`.
    box : int
        Box size used to identify bead candidates. Should be an odd
        integer.
    identification_method : NetGradient or wavelet.WaveletParameters
        How the bead candidates are detected in both images: local maxima
        above a minimum net gradient (:class:`NetGradient`) or wavelet
        segmentation (see :class:`IdentificationParameters`).
    pixelsize : float
        Camera pixel size in nm, which expresses the transform fitted on
        the bead images (camera pixels) in nm.
    transform_type : {"astigmatism", "chromatic"}, optional
        What the transform corrects. Default is "astigmatism".
    ref_path : str, optional
        Path to the reference image, recorded in the calibration. Default
        is "".
    target_path : str, optional
        Path to the target image, recorded in the calibration. Default is
        "".
    model : str, optional
        The transform model, one of ``picasso.transforms.MODELS``. Default
        is "affine".

    Notes
    -----
    All arguments are as in :func:`calibrate_lateral_transform`;
    ``plot_path`` is the only argument of that function not accepted
    here.

    Returns
    -------
    calibration : dict
        The input calibration, with the transform appended to its
        ``"Lateral transforms"`` list (an existing entry of the same type
        is replaced). The entry holds the transform in nm (``Transform``),
        its decomposition in nm (``Decomposition``, see
        ``picasso.transforms.Transform.decompose``), how the beads were
        identified (``Identification``, see
        ``IdentificationParameters.from_info``), the camera pixel size
        (``Pixelsize (nm)``) and the format marker
        (``io.FORMAT_VERSION_ATTR``). Save it with
        ``io.save_any_calibration``.
    qc : dict
        Inputs for :func:`plot_lateral_calibration`: the reference, target
        and corrected images and the matched reference bead positions
        (camera pixel grid), the decomposition (nm), the number of pairs,
        the pixel size, the transform type and the source paths.

    Raises
    ------
    ValueError
        If ``transform_type`` is unknown, if ``calibration`` is a
        multichannel spline calibration (affine corrections are
        single-channel only), if fewer bead pairs match than ``model``
        needs (see ``picasso.transforms.min_points``), or if the target
        image is mirrored and ``model`` cannot represent a mirror
        (``"translation"``, ``"rigid"``).
    """
    _check_lateral_target(calibration, transform_type)
    img_ref = _movie_to_image(movie_ref)
    img_target = _movie_to_image(movie_target)

    coarse_ref = _lateral_detect_beads(img_ref, box, identification_method)
    coarse_target = _lateral_detect_beads(
        img_target, box, identification_method
    )
    refined_ref = _lateral_refine_bead_positions(img_ref, coarse_ref, box)
    refined_target = _lateral_refine_bead_positions(
        img_target, coarse_target, box
    )
    coarse = _lateral_coarse_transform(
        refined_ref, refined_target, box, img_ref.shape
    )
    if (
        coarse is not None
        and np.linalg.det(coarse.matrix[:2, :2]) < 0
        and model in ("translation", "rigid")
    ):
        raise ValueError(
            "The target image is mirrored relative to the reference, which "
            f"a {model} transform cannot represent. Choose an affine (or "
            "more flexible) model."
        )
    pairs_ref, pairs_target, idx_ref, idx_target = _lateral_match_bead_pairs(
        refined_ref, refined_target, return_indices=True, coarse=coarse
    )

    needed = tform.min_points(model)
    if len(pairs_ref) < needed:
        raise ValueError(
            f"Only {len(pairs_ref)} matched bead pair(s) — a "
            f"{model} transform needs at "
            f"least {needed}. Check the input images / detection parameters, "
            "or choose a simpler model."
        )

    pixelsize = float(pixelsize)
    if not pixelsize > 0:
        raise ValueError(
            f"The camera pixel size must be positive, got {pixelsize} nm."
        )
    # fitted on the image grid (camera pixels), stored in nm: the unit of
    # the localizations it will correct
    transform_px, keep = _estimate_lateral_transform(
        pairs_target, pairs_ref, model
    )
    transform = transform_px.rescaled(pixelsize)
    decomp = transform.decompose()

    # What the two images are called depends on what is being corrected;
    # the fit and the way the transform is applied are identical.
    source = (
        "cylindrical" if transform_type == "astigmatism" else "target channel"
    )
    lateral_entry = {
        "Type": transform_type,
        "Transform": transform.to_dict(),
        "Direction": f"{source} -> reference (x = col, y = row)",
        "Reference image": ref_path or "N/A",
        "Target image": target_path or "N/A",
        "Bead pairs": int(keep.sum()),
        "Bead pairs rejected": int(len(keep) - keep.sum()),
        "Identification": _calibration_identification_info(
            identification_method, box
        ),
        "Decomposition": decomp,
        "Pixelsize (nm)": pixelsize,
        io.FORMAT_VERSION_ATTR: io.FORMAT_VERSION,
    }
    lib.append_lateral_transform(calibration, lateral_entry)

    qc = {
        "img_ref": img_ref,
        "img_target": img_target,
        # the warp is part of the fit's output, not of the drawing, so it
        # is computed here and only displayed by the plotting function;
        # the image lives on the camera pixel grid
        "img_cor": tform.warp_image(img_target, transform_px.inverse()),
        "pairs_ref": pairs_ref,
        # Every detection in each image plus the indices of the matched
        # ones (pair k is (idx_ref[k], idx_target[k])), so the Localize
        # viewer can draw the pairing as color-coded identification boxes.
        "beads_ref": refined_ref,
        "beads_target": refined_target,
        "idx_ref": idx_ref,
        "idx_target": idx_target,
        "box": int(box),
        "decomposition": decomp,
        "n_pairs": int(len(pairs_ref)),
        "pixelsize": pixelsize,
        "transform_type": transform_type,
        "ref_path": ref_path,
        "target_path": target_path,
    }
    return calibration, qc


def _check_lateral_target(calibration: dict, transform_type: str) -> None:
    """Raise ValueError if a ``transform_type`` lateral correction cannot be
    appended to ``calibration``."""
    if transform_type not in lib.LATERAL_TRANSFORM_TYPES:
        raise ValueError(
            f"Unknown lateral transform type '{transform_type}'; expected "
            f"one of {lib.LATERAL_TRANSFORM_TYPES}."
        )
    if calibration.get("model") in (
        "spline-3d-multichannel",
        precision._LINK_XYZ_MODEL,
    ):
        raise ValueError(
            "Lateral corrections apply to single-channel data only, but "
            f"this is a '{calibration['model']}' calibration, which "
            "registers its channels itself. Append the transform to a "
            "single-channel calibration, or save it as a standalone "
            "lateral calibration."
        )


def plot_lateral_calibration(qc: dict, save_path: str = "") -> None:
    """Draw the affine-calibration diagnostic figure from the ``qc`` dict
    returned by :func:`fit_lateral_transform`.

    Kept separate from the fit so a GUI can run the fit in a worker thread
    and still draw from the main thread.

    Parameters
    ----------
    qc : dict
        The second return value of :func:`fit_lateral_transform`.
    save_path : str, optional
        If given, the figure is written there. It is always shown
        interactively. Default is "".
    """
    _lateral_plot_alignment(
        qc["img_ref"],
        qc["img_target"],
        qc["img_cor"],
        qc["pairs_ref"],
        qc["decomposition"],
        n_pairs=qc["n_pairs"],
        pixelsize=qc["pixelsize"],
        save_path=save_path,
        ref_path=qc.get("ref_path", ""),
        target_path=qc.get("target_path", ""),
        transform_type=qc.get("transform_type", "astigmatism"),
    )


def calibrate_lateral_transform(
    movie_ref,
    movie_target,
    *,
    calibration: dict,
    box: int,
    identification_method: IdentificationMethod,
    pixelsize: float,
    transform_type: str = "astigmatism",
    ref_path: str = "",
    target_path: str = "",
    model: str = "affine",
    plot_path: str = "",
) -> dict:
    """Fit a transform that maps a bead image into a reference frame and
    append it to any calibration dict.

    The same calibration serves two corrections, selected by
    ``transform_type``:

    - ``"astigmatism"``: the cylindrical-lens image is mapped into the
      reference (no-lens) frame, undoing the lateral distortion the
      cylindrical lens introduces.
    - ``"chromatic"``: one color channel is mapped into the reference
      color channel, correcting chromatic aberration.

    Both are stored as entries of an ordered ``"Lateral transforms"`` list
    and applied to ``x``/``y`` in that order after fitting, so a 3D
    two-color experiment can chain the astigmatism correction and the
    chromatic one. The list is read from whatever calibration the fit uses
    - Gaussian astigmatism (YAML) or cubic-spline PSF (HDF5) - and an empty
    ``calibration`` dict starts a standalone affine calibration file, which
    is what a purely 2D chromatic correction needs.

    This is a **single-channel** correction: it maps one movie into a
    reference frame. A multichannel spline calibration registers its
    channels itself, so appending a transform to one raises ``ValueError``.

    The fit is performed in camera pixel coordinates on a per-pixel mean
    of each movie. Bead candidates are found by Gaussian-blur + local-max,
    refined to sub-pixel accuracy by a 2D Gaussian fit, then matched
    between the two images by mutual nearest neighbor. Before matching,
    every mirror orientation is tried, so a target image that is mirrored
    (e.g. by a second camera) or displaced by more than the pairing radius
    is still paired; images that already overlap win a tie. The transform is
    fitted by least squares (see :func:`picasso.transforms.estimate`),
    expressed in nm (the unit of the coordinates it corrects, see
    ``picasso.transforms.Transform.rescaled``) and decomposed into
    rotation / anisotropic scale / shear.

    Since v1.0.0: only ``movie_ref`` and ``movie_target`` are accepted
    positionally.

    Parameters
    ----------
    movie_ref, movie_target : AbstractPicassoMovie
        In-focus bead movies of the reference and of the frame to be
        corrected: without / with the cylindrical lens for
        ``"astigmatism"``, reference / other color channel for
        ``"chromatic"``. If a movie has multiple frames they are
        averaged; a single-frame movie is used as-is.
    calibration : dict
        Calibration the transform is appended to; may be a Gaussian
        astigmatism calibration, a single-channel spline PSF calibration,
        or ``{}`` to start a standalone affine calibration. An existing
        entry of the same ``transform_type`` is replaced. A multichannel
        spline calibration is rejected (see above).
    box : int
        Box size used to identify bead candidates (also sets the minimum
        distance between two detected beads). Should be an odd integer.
    identification_method : NetGradient or wavelet.WaveletParameters
        How the bead candidates are detected in both images: local maxima
        above a minimum net gradient (:class:`NetGradient`) or wavelet
        segmentation (see :class:`IdentificationParameters`).
    pixelsize : float
        Camera pixel size in nm. The transform is fitted on the bead
        images (camera pixels) and stored in nm; the decomposition and
        the diagnostic plot are in nm.
    transform_type : {"astigmatism", "chromatic"}, optional
        What the transform corrects; recorded in the entry and used to
        decide which existing entry it replaces. Default is
        "astigmatism".
    ref_path, target_path : str, optional
        Paths to the source images, recorded in the calibration for
        traceability and shown in the diagnostic plot title. Default
        is "".
    model : str, optional
        The transform model, one of ``picasso.transforms.MODELS``. A more
        flexible model needs more matched bead pairs and extrapolates worse
        outside the field they cover. Default is "affine".
    plot_path : str, optional
        If given, the diagnostic figure is saved to this path. The
        figure is always shown interactively. Default is "".

    Returns
    -------
    calibration : dict
        The input calibration with the transform (nm) appended to its
        ``"Lateral transforms"`` list, see :func:`fit_lateral_transform`.
        Use ``io.save_any_calibration`` to save the result to YAML or
        HDF5, whichever the calibration is.

    Notes
    -----
    Fit and figure are also available separately as
    :func:`fit_lateral_transform` and :func:`plot_lateral_calibration`, for
    callers that must not touch matplotlib from the thread doing the fit.
    """
    calibration, qc = fit_lateral_transform(
        movie_ref,
        movie_target,
        calibration=calibration,
        box=box,
        identification_method=identification_method,
        pixelsize=pixelsize,
        transform_type=transform_type,
        ref_path=ref_path,
        target_path=target_path,
        model=model,
    )
    plot_lateral_calibration(qc, save_path=plot_path)
    return calibration


def _parse_matrix_text(text: str) -> np.ndarray:
    """The numbers of a matrix typed or pasted as text, as a 2D array.

    Rows are separated by line breaks or semicolons, values by spaces,
    commas or tabs; brackets are ignored, so MATLAB's ``[a b c; d e f]``
    and NumPy's ``[[a, b, c], [d, e, f]]`` both read. Without row
    separators the values are returned as one row."""
    cleaned = text.replace("[", " ").replace("]", ";").replace(",", " ")
    rows = []
    for line in cleaned.replace(";", "\n").splitlines():
        if not line.strip():
            continue
        try:
            rows.append([float(v) for v in line.split()])
        except ValueError:
            raise ValueError(
                f"Could not read the matrix row '{line.strip()}': only "
                "numbers are allowed."
            ) from None
    if not rows:
        raise ValueError("The matrix is empty.")
    if len({len(r) for r in rows}) != 1:
        raise ValueError("Every row of the matrix needs the same length.")
    return np.array(rows, dtype=np.float64)


def lateral_transform_from_matrix(
    matrix,
    *,
    calibration: dict,
    transform_type: str = "chromatic",
    unit: Literal["nm", "px"] = "nm",
    pixelsize: float | None = None,
    direction: Literal[
        "target_to_reference", "reference_to_target"
    ] = "target_to_reference",
    layout: Literal["column", "row"] = "column",
    first_pixel_center: float = 0.0,
) -> dict:
    """Append a lateral correction given as a matrix, e.g. from another
    program, to any calibration dict.

    The counterpart of :func:`calibrate_lateral_transform` for a transform
    that was not fitted in Picasso. It is converted to Picasso's convention
    - a ``target -> reference`` map of ``x``/``y`` in nm, the center of the
    first camera pixel at 0, column vectors - and stored like a fitted one,
    so the fit applies it in the same way.

    Since v1.0.0.

    Parameters
    ----------
    matrix : array-like or str
        An affine as a 2 x 3 or 3 x 3 matrix, or a projective transform
        (homography) as a 3 x 3 matrix whose last row is not ``[0, 0, 1]``
        (transposed for ``layout="row"``). A string is read as rows
        separated by line breaks or semicolons and values separated by
        spaces, commas or tabs; brackets are ignored, so text copied from
        MATLAB, NumPy or a text file can be passed as it is. Six values
        without row separators are read as two rows of three (three rows
        of two for ``layout="row"``).
    calibration : dict
        Calibration the transform is appended to, as in
        :func:`calibrate_lateral_transform`; ``{}`` starts a standalone
        lateral calibration. An existing entry of the same
        ``transform_type`` is replaced.
    transform_type : {"astigmatism", "chromatic"}, optional
        What the transform corrects. Default is "chromatic".
    unit : {"nm", "px"}, optional
        The unit of the coordinates the matrix maps: nm, or camera pixels
        (then ``pixelsize`` is needed). Only the translation depends on
        it. Default is "nm".
    pixelsize : float, optional
        Camera pixel size in nm. Needed for ``unit="px"`` and for a
        ``first_pixel_center`` other than 0, and recorded in the
        calibration if given. Default is None.
    direction : {"target_to_reference", "reference_to_target"}, optional
        Which way the matrix maps. Picasso maps the target (cylindrical
        lens image, other color channel) into the reference; a matrix that
        maps the reference into the target is inverted. Default is
        "target_to_reference".
    layout : {"column", "row"}, optional
        ``"column"``: the matrix multiplies column vectors,
        ``[x', y', 1]^T = M [x, y, 1]^T``, as in Picasso, NumPy and
        OpenCV. ``"row"``: it multiplies row vectors,
        ``[x', y', 1] = [x, y, 1] M``, as MATLAB's ``affine2d`` and
        ``projective2d`` store ``T``; it is transposed. Default is
        "column".
    first_pixel_center : float, optional
        The coordinate, in camera pixels, of the center of the first
        pixel in the program the matrix comes from: 0 in Picasso and
        NumPy, 1 in MATLAB's intrinsic image coordinates, 0.5 where the
        corner of the image is the origin. Default is 0.0.

    Returns
    -------
    calibration : dict
        The input calibration with the transform (nm) appended to its
        ``"Lateral transforms"`` list. The entry holds the converted
        transform (``Transform``), its decomposition (``Decomposition``,
        see ``picasso.transforms.Transform.decompose``), the matrix as
        entered and how it was read (``Entered matrix``, ``Entered as``),
        ``Source: "manual"`` and the format marker. Save it with
        ``io.save_any_calibration``.

    Raises
    ------
    ValueError
        If ``transform_type``, ``unit``, ``direction`` or ``layout`` is
        unknown, if ``calibration`` is a multichannel spline calibration,
        if the matrix cannot be read, has the wrong shape, holds
        non-finite values or is not invertible, or if ``pixelsize`` is
        missing where it is needed.

    Warns
    -----
    UserWarning
        If the transform scales areas by more than a factor of 2 (or less
        than 0.5), which a lateral correction does not; usually a sign of a
        wrong unit or layout.
    """
    _check_lateral_target(calibration, transform_type)
    if unit not in ("nm", "px"):
        raise ValueError(f"Unknown unit '{unit}'; expected 'nm' or 'px'.")
    if direction not in ("target_to_reference", "reference_to_target"):
        raise ValueError(
            f"Unknown direction '{direction}'; expected "
            "'target_to_reference' or 'reference_to_target'."
        )
    if layout not in ("column", "row"):
        raise ValueError(
            f"Unknown layout '{layout}'; expected 'column' or 'row'."
        )
    first_pixel_center = float(first_pixel_center)
    needs_pixelsize = unit == "px" or first_pixel_center != 0.0
    if pixelsize is not None:
        pixelsize = float(pixelsize)
        if not pixelsize > 0:
            raise ValueError(
                f"The camera pixel size must be positive, got {pixelsize} nm."
            )
    elif needs_pixelsize:
        raise ValueError(
            "A camera pixel size is needed for a matrix in camera pixels or "
            "a first pixel center other than 0."
        )

    entered = (
        _parse_matrix_text(matrix)
        if isinstance(matrix, str)
        else np.array(matrix, dtype=np.float64)
    )
    if entered.ndim == 1 or (entered.ndim == 2 and entered.shape[0] == 1):
        flat = entered.ravel()
        if flat.size == 6:
            entered = flat.reshape((3, 2) if layout == "row" else (2, 3))
        elif flat.size == 9:
            entered = flat.reshape(3, 3)
    m = entered.T if layout == "row" else entered
    if m.shape not in ((2, 3), (3, 3)):
        expected = "3 x 2 or 3 x 3" if layout == "row" else "2 x 3 or 3 x 3"
        shape = " x ".join(str(n) for n in entered.shape)
        raise ValueError(
            f"Expected a {expected} matrix for the {layout} layout, "
            f"got {shape}."
        )
    if not np.all(np.isfinite(m)):
        raise ValueError("The matrix holds non-finite values.")
    if m.shape == (2, 3):
        m = np.vstack([m, [0.0, 0.0, 1.0]])
    if abs(m[2, 2]) > 1e-12:
        m = m / m[2, 2]
    affine = np.allclose(m[2], [0.0, 0.0, 1.0], rtol=0.0, atol=1e-12)
    singular = (
        abs(np.linalg.det(m[:2, :2])) < 1e-12
        if affine
        else abs(np.linalg.det(m)) < 1e-12
    )
    if singular:
        raise ValueError(
            "The matrix is not invertible, so it is no coordinate transform."
        )
    if affine:
        m[2] = (0.0, 0.0, 1.0)
        transform = tform.AffineTransform(matrix=m)
    else:
        transform = tform.ProjectiveTransform(matrix=m)

    # Into Picasso's pixel convention: p' = M (p + c) - c, with c the
    # coordinate the other program gives the first pixel center, in the
    # unit the matrix maps.
    if first_pixel_center:
        c = first_pixel_center * (1.0 if unit == "px" else pixelsize)
        transform = transform.compose_translations(pre=(c, c), post=(-c, -c))
    if direction == "reference_to_target":
        transform = transform.inverse()
    if unit == "px":
        transform = transform.rescaled(pixelsize)

    if not tform.is_plausible(transform):
        det = float(np.linalg.det(transform.jacobian(np.zeros((1, 2)))[0]))
        warnings.warn(
            f"This transform scales areas by a factor of {abs(det):.3g}, "
            "which a lateral correction does not; check the unit and the "
            "layout of the matrix.",
            stacklevel=2,
        )
    source = (
        "cylindrical" if transform_type == "astigmatism" else "target channel"
    )
    entry = {
        "Type": transform_type,
        "Transform": transform.to_dict(),
        "Direction": f"{source} -> reference (x = col, y = row)",
        "Source": "manual",
        "Entered matrix": [[float(v) for v in row] for row in entered],
        "Entered as": {
            "unit": unit,
            "direction": direction,
            "layout": layout,
            "first_pixel_center": first_pixel_center,
        },
        "Decomposition": transform.decompose(),
        io.FORMAT_VERSION_ATTR: io.FORMAT_VERSION,
    }
    if pixelsize is not None:
        entry["Pixelsize (nm)"] = pixelsize
    lib.append_lateral_transform(calibration, entry)
    return calibration
