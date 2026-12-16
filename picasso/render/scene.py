"""
picasso.render.scene
~~~~~~~~~~~~~~~~~~~~

Compose rendered scenes: parallel per-channel rendering, contrast
scaling, colormaps and multi-channel blending.

:authors: Joerg Schnitzbauer, Rafal Kowalewski
:copyright: Copyright (c) 2015-2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import logging
from typing import Literal, TYPE_CHECKING

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

from .. import lib
from .kernels import _compose_multi_lut, _quantize_rgb, _compose_single
from .backend import (
    SplatBackendError,
    _cpu_backend,
    _get_backend,
    note_fallback,
)
from .geometry import to_rotation
from .splat import _extract_render_columns
from .overlays_qt import rgb_to_qimage

if TYPE_CHECKING:
    from PyQt6 import QtGui
else:
    # PyQt6 is imported on first attribute access so that importing
    # picasso.render does not require PyQt6.
    QtGui = lib._LazyQtModule("PyQt6.QtGui")

_log = logging.getLogger(__name__)


N_GROUP_COLORS = 8


def solid_to_lut(rgb: tuple[float, float, float]) -> lib.FloatArray2D:
    """Build a (256, 3) float32 LUT that linearly ramps from black to
    the given RGB color.

    The returned LUT is the input format expected by
    :func:`_render_multi_channel` (and therefore :func:`render_scene`)
    when colors are passed as per-channel lookup tables. A solid-color
    channel rendered through this LUT is mathematically identical to
    the legacy ``intensity * rgb`` blend.

    Parameters
    ----------
    rgb : sequence of 3 floats
        Target RGB color, each component in range [0, 1].

    Returns
    -------
    lut : lib.FloatArray2D
        LUT with generated colormap of shape (256, 3).

    Examples
    --------
    >>> lut = solid_to_lut((1.0, 0.0, 0.0))   # black -> red
    >>> render_scene(locs=..., info=..., colors=[lut, ...], ...)
    """
    rgb_arr = np.asarray(rgb, dtype=np.float32).reshape(3)
    return np.linspace(
        np.zeros(3, dtype=np.float32), rgb_arr, 256, dtype=np.float32
    )


def stops_to_lut(
    stops: list[tuple[float, float, float, float]],
) -> lib.FloatArray2D:
    """Build a (256, 3) float32 LUT by linearly interpolating between
    color stops.

    Parameters
    ----------
    stops : sequence of (position, r, g, b) tuples
        Each ``position`` must be in [0, 1], strictly increasing, with
        the first stop at 0.0 and the last at 1.0. ``r``, ``g``, ``b``
        are also in [0, 1].

    Returns
    -------
    lut : lib.FloatArray2D
        LUT with generated colormap of shape (256, 3).

    Examples
    --------
    A 3-stop "fire" gradient (black -> red -> yellow):

    >>> lut = stops_to_lut([
    ...     (0.0, 0, 0, 0),
    ...     (0.5, 1, 0, 0),
    ...     (1.0, 1, 1, 0),
    ... ])
    >>> render_scene(locs=..., info=..., colors=[lut], ...)
    """
    arr = np.asarray(stops, dtype=np.float32)
    positions = arr[:, 0]
    rgb = arr[:, 1:4]
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.empty((256, 3), dtype=np.float32)
    for c in range(3):
        lut[:, c] = np.interp(x, positions, rgb[:, c])
    return lut


def get_colors_from_colormap(
    n_channels: int,
    cmap: str = "gist_rainbow",
) -> lib.FloatArray2D:
    """Create an array of RGB colors for rendering by property.

    One color is drawn per channel from the colormap (gist_rainbow by
    default), see
    https://matplotlib.org/stable/tutorials/colors/colormaps.html

    Parameters
    ----------
    n_channels : int
        Number of locs channels.
    cmap : str, optional
        Colormap name. Default is 'gist_rainbow'.

    Returns
    -------
    colors : lib.FloatArray2D
        RGB colors of shape (n_channels, 3), ranging between 0 and 1.
    """
    # array of shape (256, 3) with RGB channels with 256 colors
    base = plt.get_cmap(cmap)(np.arange(256))[:, :3]
    # indices to draw from base
    idx = np.linspace(0, 255, n_channels).astype(int)
    # extract the colors of interest
    colors = base[idx]
    return colors  # value ranging between 0 and 1


def get_group_color(
    locs: pd.DataFrame,
    shuffle: bool = False,
) -> lib.IntArray1D:
    """Find group color for each localization in single channel data
    with group info.

    Parameters
    ----------
    locs : pd.DataFrame
        Localizations. Must contain a ``group`` column.
    shuffle : bool, optional
        If True, build a lookup of ``np.arange(max(group) + 1)``,
        randomly permute it, and take it mod ``N_GROUP_COLORS`` before
        indexing by ``group``. This scatters adjacent group ids across
        color slots. Default is False (plain ``group % N_GROUP_COLORS``).

    Returns
    -------
    colors : lib.IntArray1D
        Array with integer group color index for each localization.
    """
    groups = locs["group"].to_numpy().astype(int)
    if shuffle:
        # initial=-1: an empty file has no maximum
        lookup = np.arange(groups.max(initial=-1) + 1)
        np.random.shuffle(lookup)
        lookup %= N_GROUP_COLORS
        return lookup[groups]
    return groups % N_GROUP_COLORS


def render_scene(
    locs: pd.DataFrame | list[pd.DataFrame],
    info: list[dict] | list[list[dict]],
    *,
    disp_px_size: float = 100.0,
    viewport: tuple[tuple[float, float], tuple[float, float]] | None = None,
    blur_method: (
        Literal["gaussian", "gaussian_iso", "smooth", "convolve"] | None
    ) = None,
    min_blur_width: float = 0.0,
    max_blur_width: float | None = None,
    ang: tuple | Rotation | None = None,
    indices: list | None = None,
    global_precision: list | tuple[float, float] | None = None,
    quadtree_capacity: int | None = None,
    triangulation_passes: int | None = None,
    triangulation_jitter: float | None = None,
    render_index: list | None = None,
    contrast: tuple[float, float] | None = None,
    invert_colors: bool = False,
    single_channel_colormap: str | lib.FloatArray2D = "magma",
    colors: list | None = None,
    channel_contrast: list[tuple[float, float]] | None = None,
    background_color: tuple[float, float, float] | None = None,
    raw_image_cache: lib.FloatArray2D | lib.FloatArray3D | None = None,
    return_contrast_limits: bool = False,
    return_raw_image: bool = False,
    depth_range: tuple[float, float] | None = None,
    depth_origin: tuple[float, float, float] | None = None,
) -> (
    tuple[QtGui.QImage, int]
    | tuple[QtGui.QImage, int, tuple[float, float]]
    | tuple[QtGui.QImage, int, lib.FloatArray2D | lib.FloatArray3D]
    | tuple[
        QtGui.QImage,
        int,
        tuple[float, float],
        lib.FloatArray2D | lib.FloatArray3D,
    ]
):
    """Render localizations into a colored image (either QImage or a
    numpy array).

    For single channel images without group info, the colormap is
    specified by `single_channel_colormap`. For single channel images
    with group info, the colormap is determined by `get_group_color` and
    `lib.get_colors`. For multi-channel images, the colors are specified
    by `colors`.

    If `raw_image_cache` is provided (the raw grayscale image of
    localizations, i.e., obtained with ``render.render``; 2D array for
    single-channel data, 3D array for multi-channel data), some of the
    arguments are not used: `locs`, `info`, `disp_px_size`, `viewport`,
    `blur_method`, `min_blur_width`, `ang`.

    Optionally, the user can request the raw grayscale image of
    localizations and/or the contrast limits used for scaling to be
    returned together with the rendered QImage and number of
    localizations rendered.

    Parameters
    ----------
    locs : pd.DataFrame or list of pd.DataFrame
        Localizations to be rendered. Can be either one localization
        file or a list thereof. If a single DataFrame is provided,
        localizations will be rendered in a single channel, i.e., using
        a color map specified by `single_channel_colormap`. If a list of
        DataFrames is provided, localizations will be rendered in
        multiple channels, and the color of each channel can be
        specified by `colors`.
    info : list of dict or list of list of dict
        List of info dictionaries corresponding to the localization
        file(s).
    disp_px_size : float, optional
        Display pixel size in nm. Default is 100.0.
    viewport : tuple, optional
        Field of view to be rendered in nm,
        ``((y_min, x_min), (y_max, x_max))``. If None, the whole field
        of view is rendered (see ``lib.field_of_view``).
    blur_method : {"gaussian", "gaussian_iso", "smooth", "convolve"} or None, \
            optional
        Defines localizations' blur. The string has to be one of
        'gaussian', 'gaussian_iso', 'smooth', 'convolve'. If None, no
        blurring is applied. 'gaussian' uses localization precisions
        of each localization to blur it (different in each dimension).
        'gaussian_iso' is similar but averages x and y localization
        precisions, so that blur is isotropic. 'smooth' applies a one
        pixel blur. 'convolve' applies the same blur to all
        localizations which is the median localization precision.
    min_blur_width : float, optional
        Minimum size of blur (nm).
    max_blur_width : float, optional
        Localizations whose ``lpx`` or ``lpy`` exceeds this (nm) are
        not rendered by 'gaussian' and 'gaussian_iso'.
        If None (default), all localizations are rendered.
    ang : tuple or scipy.spatial.transform.Rotation, optional
        Rotation of locs; either a scipy Rotation (e.g. built from a
        quaternion) or a tuple of 3 rotation angles around the x, y
        and z axes in radians (legacy Euler convention, see
        ``rotation_matrix``). If None, locs are not rotated.
    indices : list of lib.IntArray1D, optional
        For each channel (a single array for a single ``locs``
        DataFrame), the positions of the rows to render, e.g. a
        viewport pre-selection; None entries render every row. If None
        (default), all rows of every channel are rendered.
    global_precision : list of tuple or tuple, optional
        For each channel (a single ``(lpx, lpy)`` for a single ``locs``
        DataFrame), the blur of the 'convolve' method in nm
        (see ``render``); None entries use the median precision of the
        rows rendered.
    quadtree_capacity : int, optional
        Leaf capacity of the 'quadtree' method, see ``render``. If None
        (default), ``lib.RENDER_QUADTREE_CAPACITY_DEFAULT``.
    triangulation_passes : int, optional
        Number of passes averaged by the 'triangulation' method, see
        ``render``. Default is None (the method's default).
    triangulation_jitter : float, optional
        Jitter width of the 'triangulation' method, see ``render``.
        Default is None (the method's default).
    render_index : list of spatial_index.RenderIndexPyramid or None, \
            optional
        Per channel, its spatial index for the 'quadtree' method (see
        ``render``); None entries (or None) build one on the fly.
        Default is None.
    contrast : tuple of float, optional
        Contrast limits for scaling. If None, contrast is automatically
        determined.
    invert_colors : bool, optional
        If True, invert colors of the rendered image. Default is False.
    single_channel_colormap : str | lib.FloatArray2D, optional
        Colormap to use for single channel data. If a str, the
        corresponding pyplot colormap is selected. If a 2D array, a
        256x4  array is expected with values between 0 and 1. Default is
        'magma'.
    colors : list of tuples or list of lib.FloatArray2D, optional
        Colors of the channels, one entry per channel. Each entry is
        either an ``(r, g, b)`` tuple with values between 0 and 1
        (the channel is rendered as ``intensity * rgb``) or a
        ``(256, 3)`` lookup table with values between 0 and 1 (the
        channel intensity is indexed into the LUT, allowing
        per-channel colormaps; see ``solid_to_lut`` and
        ``stops_to_lut``). The two forms cannot be mixed. Channels are
        blended additively. Only needs to be specified for
        multi-channel data. Default is None, in which case colors are
        taken from ``lib.get_colors``.
    channel_contrast : list of tuple of float, optional
        Contrast window of each channel relative to the global contrast
        limits ``(vmin, vmax)`` (given by `contrast` or found
        automatically), one ``(low, high)`` pair per channel with
        ``0 <= low < high``. A channel is scaled between
        ``vmin + low * (vmax - vmin)`` and ``vmin + high * (vmax -
        vmin)``, so ``(0, 1)`` uses the global limits, ``high < 1``
        brightens the channel and ``high > 1`` dims it. Only used for
        multi-channel data. Default is None, in which case all channels
        use the global limits.
    background_color : tuple of float, optional
        ``(r, g, b)`` background color with values between 0 and 1 that
        the additively-blended channels are composited over (multi-channel
        data only). The background shows through where there are few/no
        localizations, while bright regions keep their true channel
        colors. Default is None (equivalent to a black background, i.e.
        the image is left unchanged).
    raw_image_cache : lib.FloatArray2D or lib.FloatArray3D, optional
        If provided, this raw grayscale image of localizations, i.e.,
        obtained with ``render.render`` (2D array for single-channel
        data, 3D array for multi-channel data) is used instead of
        recomputing it. Some of the arguments are not used if this is
        provided: `locs`, `info`, `disp_px_size`, `viewport`,
        `blur_method`, `min_blur_width`, `ang`.
    return_contrast_limits : bool, optional
        If True, return the contrast limits used for scaling. Default is
        False.
    return_raw_image : bool, optional
        If True, return the raw grayscale image of localizations (2D
        array for single-channel data, 3D array for multi-channel data).
        Default is False.
    depth_range : tuple of float, optional
        ``(min, max)`` depth in nm: only the localizations whose depth
        lies within it are rendered, a slab perpendicular to the viewing
        direction. The depth is the distance from `depth_origin` along
        the viewing direction after the rotation `ang`, positive toward
        the viewer. Only used with `ang`. If None (default), all
        localizations are rendered.
    depth_origin : tuple of float, optional
        ``(x, y, z)`` point (nm) at depth 0, see `depth_range`. If None
        (default), the rotation pivot: the center of `viewport` at
        ``z = 0``.

    Returns
    -------
    qimage : QtGui.QImage
        RGB image of rendered localizations as a QImage object.
    n_locs : int
        Total number of localizations rendered.
    contrast_limits : tuple of float, optional
        The (global) contrast limits used for scaling, before
        `channel_contrast` is applied. Only returned if
        return_contrast_limits is True.
    raw_image : FloatArray2D or FloatArray3D, optional
        Raw grayscale image of localizations (2D array for single-channel
        data, 3D array for multi-channel data). Only returned if
        return_raw_image is True.
    """
    if depth_range is not None and ang is not None and raw_image_cache is None:
        indices = _depth_indices(
            locs, info, indices, viewport, ang, depth_range, depth_origin
        )
    if isinstance(locs, pd.DataFrame):
        n_locs, rgb, contrast_limits, raw_image = _render_single_channel(
            locs=locs,
            info=info,
            disp_px_size=disp_px_size,
            viewport=viewport,
            blur_method=blur_method,
            min_blur_width=min_blur_width,
            max_blur_width=max_blur_width,
            ang=ang,
            indices=indices,
            global_precision=global_precision,
            quadtree_capacity=quadtree_capacity,
            triangulation_passes=triangulation_passes,
            triangulation_jitter=triangulation_jitter,
            render_index=render_index,
            contrast=contrast,
            invert_colors=invert_colors,
            single_channel_colormap=single_channel_colormap,
            raw_image_cache=raw_image_cache,
        )
    elif len(locs) == 0:
        rgb = np.zeros((1, 1, 3), dtype=np.uint8)
        n_locs = 0
        contrast_limits = contrast if contrast is not None else (0.0, 1.0)
        raw_image = np.zeros((1, 1), dtype=np.float32)
    else:
        if colors is not None:
            assert len(colors) == len(locs) == len(info), (
                f"Mismatch between {len(colors)} colors, {len(locs)} "
                f"localization files, and {len(info)} info dictionaries."
            )
        else:
            assert len(locs) == len(info), (
                f"Mismatch between {len(locs)} localization files and "
                f"{len(info)} info dictionaries."
            )
        n_locs, rgb, contrast_limits, raw_image = _render_multi_channel(
            locs=locs,
            info=info,
            disp_px_size=disp_px_size,
            colors=colors,
            viewport=viewport,
            blur_method=blur_method,
            min_blur_width=min_blur_width,
            max_blur_width=max_blur_width,
            ang=ang,
            indices=indices,
            global_precision=global_precision,
            quadtree_capacity=quadtree_capacity,
            triangulation_passes=triangulation_passes,
            triangulation_jitter=triangulation_jitter,
            render_index=render_index,
            contrast=contrast,
            channel_contrast=channel_contrast,
            invert_colors=invert_colors,
            background_color=background_color,
            raw_image_cache=raw_image_cache,
        )
    qimage = rgb_to_qimage(rgb)
    if return_raw_image and return_contrast_limits:
        return qimage, n_locs, contrast_limits, raw_image
    elif return_raw_image:
        return qimage, n_locs, raw_image
    elif return_contrast_limits:
        return qimage, n_locs, contrast_limits
    else:
        return qimage, n_locs


def _depth_indices(
    locs: pd.DataFrame | list[pd.DataFrame],
    info: list[dict] | list[list[dict]],
    indices: lib.IntArray1D | list | None,
    viewport: tuple[tuple[float, float], tuple[float, float]] | None,
    ang: tuple | Rotation,
    depth_range: tuple[float, float],
    depth_origin: tuple[float, float, float] | None,
) -> lib.IntArray1D | list:
    """``render_scene``'s ``indices`` narrowed to the rows within
    ``depth_range`` (see there): one array for a single DataFrame,
    else one per channel."""
    single = isinstance(locs, pd.DataFrame)
    channels = [locs] if single else list(locs)
    if indices is None:
        indices = [None] * len(channels)
    elif single and not isinstance(indices, (list, tuple)):
        indices = [indices]
    if depth_origin is None:
        if viewport is None:  # the whole field of view, as rendered
            width, height = lib.field_of_view(info if single else info[0])
            viewport = ((0.0, 0.0), (height, width))
        (y_min, x_min), (y_max, x_max) = viewport
        depth_origin = ((x_min + x_max) / 2, (y_min + y_max) / 2, 0.0)
    # the rotated z of a point, see ``splat._locs_rotation_arrays``
    row = to_rotation(ang).as_matrix()[2]
    low, high = float(depth_range[0]), float(depth_range[1])
    narrowed = []
    for channel, idx in zip(channels, indices):
        xyz = [channel[c].to_numpy(dtype=np.float64) for c in "xyz"]
        if idx is not None:
            idx = np.asarray(idx)
            xyz = [values[idx] for values in xyz]
        depth = sum(row[k] * (xyz[k] - depth_origin[k]) for k in range(3))
        keep = (depth >= low) & (depth <= high)
        narrowed.append(idx[keep] if idx is not None else np.flatnonzero(keep))
    return narrowed[0] if single else narrowed


def _render_channels(
    locs: list[pd.DataFrame],
    info: list[list[dict]],
    *,
    disp_px_size: float,
    viewport: tuple[tuple[float, float], tuple[float, float]] | None,
    blur_method: (
        Literal["gaussian", "gaussian_iso", "smooth", "convolve"] | None
    ),
    min_blur_width: float,
    max_blur_width: float | None = None,
    ang: tuple | Rotation | None,
    indices: list | None = None,
    global_precision: list | None = None,
    quadtree_capacity: int | None = None,
    triangulation_passes: int | None = None,
    triangulation_jitter: float | None = None,
    render_index: list | None = None,
) -> list[tuple[int, lib.FloatArray2D]]:
    """Render each channel's raw grayscale image through the selected
    splat backend.

    Column arrays are extracted once per channel (no pandas below this
    point) and handed to the ``backend.SplatBackend`` implementation
    chosen by ``backend._get_backend()`` — the CPU chunk pool today, a
    GPU backend when one is selected. If a non-CPU backend fails with
    ``SplatBackendError``, the request is re-rendered on the CPU
    backend after one logged warning; rendering never crashes on a
    backend problem.

    Parameters
    ----------
    locs : list of pd.DataFrame
        Localizations, one DataFrame per channel.
    info : list of list of dict
        Metadata, one entry per channel.
    disp_px_size : float
        Display pixel size in nm, see ``render``.
    viewport : tuple or None
        Field of view ``((y_min, x_min), (y_max, x_max))`` in nm, see
        ``render``.
    blur_method : {"gaussian", "gaussian_iso", "smooth", "convolve"} or None
        Blur method, see ``render``.
    min_blur_width : float
        Minimum size of blur (nm), see ``render``.
    max_blur_width : float, optional
        Maximum localization precision rendered by the Gaussian
        methods (nm), see ``render``. Default is None.
    ang : tuple or scipy.spatial.transform.Rotation or None
        Rotation of the localizations, see ``render``.
    indices : list of lib.IntArray1D or None, optional
        Per channel, the rows to render (see ``render``); None entries
        (or None) render every row.
    global_precision : list of tuple or None, optional
        Per channel, the 'convolve' blur (see ``render``); None entries
        (or None) use the median precision of the rows rendered.
    quadtree_capacity : int or None, optional
        Leaf capacity of the 'quadtree' method (see ``render``).
    triangulation_passes : int or None, optional
        Passes of the 'triangulation' method (see ``render``).
    triangulation_jitter : float or None, optional
        Jitter width of the 'triangulation' method (see ``render``).
    render_index : list of spatial_index.RenderIndexPyramid or None, \
            optional
        Per channel, its spatial index for the 'quadtree' method (see
        ``render``); None entries (or None) build one on the fly. The
        method renders on the CPU only.

    Returns
    -------
    renderings : list of (int, lib.FloatArray2D)
        ``render``'s ``(n, image)`` result per channel, in input order.
    """
    if indices is None:
        indices = [None] * len(locs)
    if global_precision is None:
        global_precision = [None] * len(locs)
    if render_index is None:
        render_index = [None] * len(locs)
    columns = [
        _extract_render_columns(
            channel,
            blur_method,
            ang,
            max_blur_width,
            channel_indices,
            channel_precision,
            channel_index,
        )
        for channel, channel_indices, channel_precision, channel_index in zip(
            locs, indices, global_precision, render_index
        )
    ]
    kwargs = dict(
        disp_px_size=disp_px_size,
        viewport=viewport,
        blur_method=blur_method,
        min_blur_width=min_blur_width,
        ang=ang,
        quadtree_capacity=quadtree_capacity,
        triangulation_passes=triangulation_passes,
        triangulation_jitter=triangulation_jitter,
    )
    if blur_method in ("quadtree", "triangulation"):
        # tree descent over the sorted index / Qhull passes: CPU methods
        return _cpu_backend().render_channels(columns, info, **kwargs)
    n_locs = sum(len(c) for c in columns)
    if ang is not None:
        # a rotated 3D localization costs the CPU far more than a 2D
        # one (see lib.RENDER_ROTATED_COST_FACTOR), so the small-render
        # cutoff of the selection is reached that much sooner
        n_locs *= lib.RENDER_ROTATED_COST_FACTOR
    chosen = _get_backend(n_locs=n_locs)
    cpu = _cpu_backend()
    if chosen is not cpu:
        try:
            renderings = chosen.render_channels(columns, info, **kwargs)
        except SplatBackendError as error:
            _log.warning(
                "splat backend '%s' failed; re-rendering on the CPU",
                chosen.name,
                exc_info=True,
            )
            note_fallback(str(error))
        else:
            note_fallback(None)
            return renderings
    return cpu.render_channels(columns, info, **kwargs)


def _contrast_limits(
    image: lib.FloatArray2D | lib.FloatArray3D,
    vmin: float | None,
    vmax: float | None,
    autoscale: bool,
) -> tuple[float, float]:
    """Contrast limits exactly as ``scale_contrast`` derives them,
    without scaling the image."""
    if autoscale:
        if image.ndim == 2:
            max_ = image.max()
        else:
            # lowest max value from all channels, given it's not
            # an empty image; 0 if all channels are empty
            maxima = [_.max() for _ in image if _.max() > 0]
            max_ = min(maxima) if maxima else 0.0
        vmax = 0.5 * max_
        vmin = 0.0
    vmin = vmin if vmin is not None else image.min()
    vmax = vmax if vmax is not None else image.max()
    if vmin == vmax:
        vmax = vmin + 1e-6
    return vmin, vmax


def _channel_limits(
    contrast_limits: tuple[float, float],
    channel_contrast: list[tuple[float, float]] | None,
    n_channels: int,
) -> tuple[lib.FloatArray1D, lib.FloatArray1D]:
    """Per-channel lower contrast limits and contrast ranges.

    Each channel's ``(low, high)`` window from ``channel_contrast`` is
    placed on the global limits ``(vmin, vmax)``: the channel is scaled
    between ``vmin + low * (vmax - vmin)`` and ``vmin + high * (vmax -
    vmin)``. With ``(0, 1)`` the global limits are returned unchanged
    (bit for bit).

    Parameters
    ----------
    contrast_limits : tuple of float
        The global ``(vmin, vmax)``.
    channel_contrast : list of tuple of float or None
        One ``(low, high)`` pair per channel with ``0 <= low < high``;
        None uses the global limits for every channel.
    n_channels : int
        Number of channels.

    Returns
    -------
    vmins : FloatArray1D
        Lower contrast limit of each channel.
    ranges : FloatArray1D
        Contrast range (``vmax - vmin``) of each channel.
    """
    vmin, vmax = contrast_limits
    if channel_contrast is None:
        windows = np.tile([0.0, 1.0], (n_channels, 1))
    else:
        windows = np.asarray(channel_contrast, dtype=np.float64)
        n_pairs = (n_channels, 2)
        assert windows.shape == n_pairs, (
            "channel_contrast must have one (low, high) pair per channel."
        )
        assert np.all(windows[:, 0] >= 0) and np.all(
            windows[:, 0] < windows[:, 1]
        ), "Each channel_contrast pair must satisfy 0 <= low < high."
    span = float(vmax) - float(vmin)
    vmins = float(vmin) + windows[:, 0] * span
    ranges = (windows[:, 1] - windows[:, 0]) * span
    return vmins, ranges


def _resolve_cmap(colormap: str | lib.FloatArray2D) -> lib.IntArray2D:
    """The 256-entry uint8 RGB table that ``apply_colormap`` would use
    for ``colormap`` (built identically, alpha dropped)."""
    if isinstance(colormap, str):
        cmap = np.uint8(np.round(255 * plt.get_cmap(colormap)(np.arange(256))))
    else:
        cmap = np.uint8(np.round(255 * colormap))
    return np.ascontiguousarray(cmap[:, :3])


def _render_multi_channel(
    locs: list[pd.DataFrame],
    info: list[list[dict]],
    *,
    disp_px_size: float,
    colors: list[tuple[int, int, int]] | list[np.ndarray],
    viewport: tuple[tuple[float, float], tuple[float, float]] | None = None,
    blur_method: (
        Literal["gaussian", "gaussian_iso", "smooth", "convolve"] | None
    ) = None,
    min_blur_width: float = 0.0,
    max_blur_width: float | None = None,
    ang: tuple | Rotation | None = None,
    indices: list | None = None,
    global_precision: list | None = None,
    quadtree_capacity: int | None = None,
    triangulation_passes: int | None = None,
    triangulation_jitter: float | None = None,
    render_index: list | None = None,
    contrast: tuple[float, float] | None = None,
    channel_contrast: list[tuple[float, float]] | None = None,
    invert_colors: bool = False,
    background_color: tuple[float, float, float] | None = None,
    raw_image_cache: lib.FloatArray3D | None = None,
) -> tuple[int, lib.IntArray3D, tuple[float, float], lib.FloatArray3D]:
    """Render multi-channel localizations into an RGB 8bit image
    (numpy array). See ``render_scene`` for more details.

    ``colors`` may be either a list of ``(r, g, b)`` triplets (legacy
    behavior: each channel rendered as ``intensity × rgb``, additive
    blend) or a list of ``(256, 3)`` LUTs (each channel indexed into
    its LUT before additive blending — supports per-channel
    matplotlib colormaps and user-defined colormaps from the GUI)."""
    if raw_image_cache is not None:
        assert raw_image_cache.ndim == 3, "raw_image_cache must be a 3D array."
        raw_image = raw_image_cache
        n_locs = 0
    else:
        # monochromatic images of localizations, rendered in parallel
        # across channels within the user's render CPU budget
        renderings = _render_channels(
            locs,
            info,
            disp_px_size=disp_px_size,
            viewport=viewport,
            blur_method=blur_method,
            min_blur_width=min_blur_width,
            max_blur_width=max_blur_width,
            ang=ang,
            indices=indices,
            global_precision=global_precision,
            quadtree_capacity=quadtree_capacity,
            triangulation_passes=triangulation_passes,
            triangulation_jitter=triangulation_jitter,
            render_index=render_index,
        )
        n_locs = sum([rendering[0] for rendering in renderings])
        raw_image = np.array([rendering[1] for rendering in renderings])

    vmin, vmax = contrast if contrast is not None else (None, None)
    autoscale = True if contrast is None else False
    if colors is None:  # fallback if the user did not specify colors
        colors = lib.get_colors(raw_image.shape[0])
    colors_arr = np.asarray(colors, dtype=np.float32)

    if colors_arr.ndim == 3:
        # LUT path (the GUI's path): one fused kernel does contrast ->
        # LUT gather -> blend -> background -> 8 bit in
        # two passes over the stack instead of the ~10-pass numpy chain
        n_channels = raw_image.shape[0]
        contrast_limits = _contrast_limits(raw_image, vmin, vmax, autoscale)
        vmins, ranges = _channel_limits(
            contrast_limits, channel_contrast, n_channels
        )
        has_bg = background_color is not None and any(
            c > 0 for c in background_color
        )
        bg = np.asarray(
            background_color if has_bg else (0.0, 0.0, 0.0), dtype=np.float32
        )
        rgb32 = _compose_multi_lut(
            np.ascontiguousarray(raw_image, dtype=np.float32),
            np.ascontiguousarray(colors_arr),
            vmins.astype(np.float32),
            ranges.astype(np.float32),
            bg,
            has_bg,
        )
        rgb = _quantize_rgb(rgb32)
    else:
        # legacy solid-color path: each channel is a single (r, g, b),
        # rendered as intensity x rgb through the numpy reference chain
        # (kept as-is for public-API compatibility)
        contrast_limits = _contrast_limits(raw_image, vmin, vmax, autoscale)
        vmins, ranges = _channel_limits(
            contrast_limits, channel_contrast, raw_image.shape[0]
        )
        # as in scale_contrast, with each channel's own limits
        images = np.array(
            [
                (image - lo) / rng
                for image, lo, rng in zip(
                    raw_image, vmins.tolist(), ranges.tolist()
                )
            ]
        )
        images[~np.isfinite(images)] = 0.0
        images = np.clip(images, 0.0, 1.0)
        images_f32 = np.ascontiguousarray(images, dtype=np.float32)
        rgb = np.tensordot(images_f32, colors_arr, axes=([0], [0]))
        # clip to max value of 1 (preserves relative brightness)
        np.minimum(rgb, 1.0, out=rgb)
        # composite over a background color (default black = no change).
        # The background shows through where there are few/no
        # localizations, while bright regions keep their true channel
        # colors. Alpha is the total per-pixel coverage summed across
        # channels.
        if background_color is not None and any(
            c > 0 for c in background_color
        ):
            bg = np.asarray(background_color, dtype=np.float32)
            alpha = np.clip(images_f32.sum(axis=0), 0.0, 1.0)[..., None]
            rgb = rgb + bg * (1.0 - alpha)
            np.minimum(rgb, 1.0, out=rgb)
        rgb = to_8bit(rgb)
    if invert_colors:
        rgb = 255 - rgb
    return n_locs, rgb, contrast_limits, raw_image


def _render_single_channel(
    locs: pd.DataFrame,
    info: list[dict],
    *,
    disp_px_size: float,
    viewport: tuple[tuple[float, float], tuple[float, float]] | None = None,
    blur_method: (
        Literal["gaussian", "gaussian_iso", "smooth", "convolve"] | None
    ) = None,
    min_blur_width: float = 0.0,
    max_blur_width: float | None = None,
    ang: tuple | Rotation | None = None,
    indices: list | None = None,
    global_precision: tuple[float, float] | list | None = None,
    quadtree_capacity: int | None = None,
    triangulation_passes: int | None = None,
    triangulation_jitter: float | None = None,
    render_index: object | list | None = None,
    contrast: tuple[float, float] | None = None,
    invert_colors: bool = False,
    single_channel_colormap: str = "magma",
    raw_image_cache: lib.FloatArray2D | None = None,
) -> tuple[int, lib.IntArray3D, tuple[float, float], lib.FloatArray2D]:
    """Render single-channel localizations into an RGB 8bit image (numpy
    array). See ``render_scene`` for more details."""
    if raw_image_cache is not None:
        assert raw_image_cache.ndim == 2, "raw_image_cache must be a 2D array."
        raw_image = raw_image_cache
        n_locs = 0
    else:
        # route through the channel/chunk scheduler so a large single
        # channel also renders in parallel within the CPU budget
        if indices is not None and not isinstance(indices, (list, tuple)):
            indices = [indices]  # a single channel's own index array
        if global_precision is not None and not (
            isinstance(global_precision, list)
            and len(global_precision) == 1
            and not np.isscalar(global_precision[0])
        ):
            global_precision = [global_precision]  # one channel's pair
        if render_index is not None and not isinstance(
            render_index, (list, tuple)
        ):
            render_index = [render_index]  # a single channel's pyramid
        ((n_locs, raw_image),) = _render_channels(
            [locs],
            [info],
            disp_px_size=disp_px_size,
            viewport=viewport,
            blur_method=blur_method,
            min_blur_width=min_blur_width,
            max_blur_width=max_blur_width,
            ang=ang,
            indices=indices,
            global_precision=global_precision,
            quadtree_capacity=quadtree_capacity,
            triangulation_passes=triangulation_passes,
            triangulation_jitter=triangulation_jitter,
            render_index=render_index,
        )
    vmin, vmax = contrast if contrast is not None else (None, None)
    autoscale = True if contrast is None else False
    contrast_limits = _contrast_limits(raw_image, vmin, vmax, autoscale)
    # fused kernel replacing scale_contrast -> to_8bit -> apply_colormap
    rgb = _compose_single(
        np.ascontiguousarray(raw_image, dtype=np.float32),
        _resolve_cmap(single_channel_colormap),
        contrast_limits[0],
        contrast_limits[1],
    )
    if invert_colors:
        rgb = 255 - rgb
    return n_locs, rgb, contrast_limits, raw_image


def color_range(
    n_channels: int | None,
    colors: list | None = None,
    invert_colors: bool = False,
    background_color: tuple[float, float, float] | None = None,
    single_channel_colormap: str | lib.FloatArray2D = "magma",
    channel_contrast: list[tuple[float, float]] | None = None,
) -> tuple[lib.IntArray1D, lib.IntArray1D]:
    """Find the background and maximum-contrast colors of a rendering.

    These are the colors that ``render_scene`` gives pixels without
    localizations and pixels where every channel is at the maximum
    contrast, e.g., to tell localizations apart from the background.

    The colors are those of an image containing both kinds of pixels,
    as a typical view does.

    Parameters
    ----------
    n_channels : int or None
        Number of rendered channels; None for single-channel rendering
        (``locs`` passed as a DataFrame).
    colors : list of tuples or list of lib.FloatArray2D, optional
        Colors of the channels, as in ``render_scene``. Default is
        None.
    invert_colors : bool, optional
        If True, colors are inverted, as in ``render_scene``. Default
        is False.
    background_color : tuple of float, optional
        ``(r, g, b)`` background color of multi-channel data, as in
        ``render_scene``. Default is None.
    single_channel_colormap : str or lib.FloatArray2D, optional
        Colormap of single-channel data, as in ``render_scene``.
        Default is 'magma'.
    channel_contrast : list of tuple of float, optional
        Contrast window of each channel relative to the global contrast
        limits, as in ``render_scene``. Default is None.

    Returns
    -------
    empty : IntArray1D
        RGB color (uint8) of shape ``(3,)`` of pixels without
        localizations.
    full : IntArray1D
        RGB color (uint8) of shape ``(3,)`` of pixels at the maximum
        contrast.
    """
    # a two-pixel raw image (an empty and a full pixel) is colored
    # like a rendering; nothing is rendered, so the display pixel size
    # (required by the signature) is not used and any value will do
    if n_channels is None:
        raw = np.array([[0.0, 1.0]], dtype=np.float32)
        _, rgb, _, _ = _render_single_channel(
            None,
            None,
            disp_px_size=1.0,  # unused, see above
            contrast=(0.0, 1.0),
            invert_colors=invert_colors,
            single_channel_colormap=single_channel_colormap,
            raw_image_cache=raw,
        )
    elif n_channels == 0:  # render_scene draws an empty black image
        black = np.zeros(3, dtype=np.uint8)
        return black, black.copy()
    else:
        raw = np.zeros((n_channels, 1, 2), dtype=np.float32)
        raw[:, 0, 1] = 1.0
        _, rgb, _, _ = _render_multi_channel(
            None,
            None,
            disp_px_size=1.0,  # unused, see above
            colors=colors,
            contrast=(0.0, 1.0),
            channel_contrast=channel_contrast,
            invert_colors=invert_colors,
            background_color=background_color,
            raw_image_cache=raw,
        )
    rgb = np.asarray(rgb, dtype=np.uint8)
    return rgb[0, 0].copy(), rgb[0, 1].copy()


def scale_contrast(
    image: lib.FloatArray2D | lib.FloatArray3D,
    vmin: float | None = None,
    vmax: float | None = None,
    autoscale: bool = False,
    return_contrast_limits: bool = False,
) -> (
    lib.FloatArray2D
    | lib.FloatArray3D
    | tuple[lib.FloatArray2D | lib.FloatArray3D, tuple[float, float]]
):
    """Scale contrast of the image (2D array) or images (3D array)
    according to the given contrast limits or automatically.

    Parameters
    ----------
    image : FloatArray2D or FloatArray3D
        Image (2D array) or images (3D array) to be contrast scaled.
    vmin : float or None, optional
        Minimum contrast limit. If None, the minimum pixel value of the
        image(s) is used. Default is None.
    vmax : float or None, optional
        Maximum contrast limit. If None, the maximum pixel value of the
        image(s) is used. Default is None.
    autoscale : bool, optional
        If True, automatically adjust contrast limits to optimally use
        the full range of pixel values. Default is False.
    return_contrast_limits : bool, optional
        If True, return the contrast limits used for scaling. Default is
        False.

    Returns
    -------
    scaled_images : FloatArray2D or FloatArray3D
        Contrast scaled image(s).
    contrast_limits : tuple of float, optional
        The contrast limits used for scaling. Only returned if
        return_contrast_limits is True.
    """
    vmin, vmax = _contrast_limits(image, vmin, vmax, autoscale)
    scaled_image = (image - vmin) / (vmax - vmin)
    scaled_image[~np.isfinite(scaled_image)] = 0.0
    scaled_image = np.clip(scaled_image, 0.0, 1.0)
    if return_contrast_limits:
        return scaled_image, (vmin, vmax)
    return scaled_image


def to_8bit(
    image: lib.FloatArray2D | lib.FloatArray3D,
) -> lib.IntArray2D | lib.IntArray3D:
    """Convert a float image with values between 0 and 1 to an 8-bit image
    with values between 0 and 255.

    Parameters
    ----------
    image : FloatArray2D or FloatArray3D
        Image(s) with values between 0 and 1; values outside are clipped.
        The image is not rescaled, so an image whose maximum is below 1
        stays below 255.

    Returns
    -------
    image : IntArray2D or IntArray3D
        The image as ``uint8``.
    """
    return np.round(255 * np.clip(image, 0.0, 1.0)).astype(np.uint8)


def apply_colormap(
    image: lib.IntArray2D, colormap: str | lib.FloatArray2D
) -> lib.IntArray3D:
    """Apply a colormap to a single-channel image (2D array) and return an
    RGB image (3D array).

    Parameters
    ----------
    image : IntArray2D
        Single-channel image as a 2D numpy array with integer values
        between 0 and 255 (8bit).
    colormap : str or FloatArray2D
        If a str, the corresponding pyplot colormap is selected. If a 2D
        array, a 256x4 or 256x3 array is expected with values between 0
        and 1. Note: the alpha channel (if present) is ignored and the
        colormap is applied as if all values were fully opaque.

    Returns
    -------
    image : IntArray3D
        RGB image of shape ``(height, width, 3)``, ``uint8``.
    """
    if isinstance(colormap, str):
        cmap = np.uint8(np.round(255 * plt.get_cmap(colormap)(np.arange(256))))
    else:
        cmap = np.uint8(np.round(255 * colormap))
    image = cmap[image][:, :, :3]  # drop alpha channel if present
    return image


def split_locs_by_property(
    locs: pd.DataFrame,
    *,
    property_name: str,
    n_colors: int = 32,
    min_value: float | None = None,
    max_value: float | None = None,
) -> list[pd.DataFrame]:
    """Split localizations into groups based on a specified property and
    return a list of DataFrames, one for each group.

    Parameters
    ----------
    locs : pd.DataFrame
        Localizations.
    property_name : str
        Name of the property to split the localizations by.
    n_colors : int, optional
        Number of color groups to create. Default is 32.
    min_value : float, optional
        Minimum value of the property for scaling. If None, the minimum
        value in the data is used.
    max_value : float, optional
        Maximum value of the property for scaling. If None, the maximum
        value in the data is used.

    Returns
    -------
    locs_groups : list of pd.DataFrame
        Each element corresponds to a group of localizations with
        similar property values.
    """
    assert property_name in locs.columns, (
        f"Property '{property_name}' not found in localizations."
    )
    values = locs[property_name]
    if min_value is None:
        min_value = values.min()
    if max_value is None:
        max_value = values.max()

    step = (max_value - min_value) / n_colors
    color = np.floor((values - min_value) / step).astype(int)
    color = np.clip(color, 0, n_colors - 1)

    locs_groups = []
    for i in range(n_colors):
        locs_groups.append(locs[color == i])
    return locs_groups


def split_locs_by_group(
    locs: pd.DataFrame,
    n_colors: int = N_GROUP_COLORS,
    group_color: lib.IntArray1D | None = None,
) -> list[pd.DataFrame]:
    """Split localizations into groups based on the 'group' column and
    return a list of DataFrames, one for each group.

    If no 'group' column is present, all localizations are returned as
    single-element list.

    Parameters
    ----------
    locs : pd.DataFrame
        Localizations.
    n_colors : int, optional
        Number of color groups to create if 'group' column is not present.
        Default is 8.
    group_color : IntArray1D or None, optional
        If provided, specifies the group color ids (up to `n_colors`)
        for each localization.

    Returns
    -------
    locs_groups : list of pd.DataFrame
        One data frame per group; a single-element list when there is no
        grouping to apply.
    """
    if group_color is not None:
        # a list would compare to a single bool below
        group_color = np.asarray(group_color)
        assert len(group_color) == len(locs), (
            "Length of group_color must match number of localizations."
        )
        locs_groups = [locs[group_color == _] for _ in range(n_colors)]
    elif "group" in locs.columns:
        groups = locs["group"].unique()
        locs_groups = [locs[locs["group"] == group] for group in groups]
    else:
        locs_groups = [locs]
    return locs_groups
