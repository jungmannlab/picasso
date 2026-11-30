"""
picasso.render.animation
~~~~~~~~~~~~~~~~~~~~~~~~

Build animations (video files) from sequences of rendered scenes.

:authors: Rafal Kowalewski, Joerg Schnitzbauer
:copyright: Copyright (c) 2015-2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import os
from typing import Literal, Callable, TYPE_CHECKING

import numpy as np
import pandas as pd
import imageio.v2 as imageio
from scipy.spatial.transform import Rotation

from .. import io, lib
from .geometry import viewport_width
from .grid import GridOverlay, draw_grid_3d
from .overlays_qt import draw_scalebar
from .scene import color_range, render_scene

if TYPE_CHECKING:
    from PyQt6 import QtCore, QtGui
else:
    # PyQt6 is imported on first attribute access so that importing
    # picasso.render does not require PyQt6.
    QtCore = lib._LazyQtModule("PyQt6.QtCore")
    QtGui = lib._LazyQtModule("PyQt6.QtGui")


def _normalize_animation_positions(
    positions: list,
) -> list[tuple[Rotation, tuple]]:
    """Normalize animation checkpoints to (Rotation, viewport) tuples.

    Each position must be (rotation, viewport) with rotation being a
    scipy Rotation. The legacy format (angle_x, angle_y, angle_z,
    viewport) with Euler angles was removed in v1.0.0; convert such
    angles with ``rotation_matrix``.
    """
    normalized = []
    for p in positions:
        if len(p) == 2 and isinstance(p[0], Rotation):
            normalized.append((p[0], p[1]))
        elif len(p) == 4:
            raise ValueError(
                "Animation positions given as Euler angles (angle_x, "
                "angle_y, angle_z, viewport) are no longer supported since "
                "v1.0.0. Pass (rotation, viewport) with rotation being a "
                "scipy.spatial.transform.Rotation instead, e.g. "
                "picasso.render.rotation_matrix(angle_x, angle_y, angle_z)."
            )
        else:
            raise ValueError(
                "Each position must be a tuple (rotation, viewport) with "
                "rotation being a scipy Rotation."
            )
    return normalized


ANIMATION_TRANSITIONS = ("linear", "smooth", "ease")


def _animation_sequence(
    positions: list[tuple[Rotation, tuple]],
    durations: list[float],
    fps: int,
    segment_rotations: list | None = None,
    transition: Literal["linear", "smooth", "ease"] = "linear",
) -> tuple[list[Rotation], list]:
    """Calculate the sequence of rotations and viewports for the
    animation. See ``build_animation`` for more details.

    ``transition`` sets how the motion is timed:

    - ``"linear"``: each segment runs at its own constant speed, so
      the velocity jumps at every checkpoint.
    - ``"smooth"``: the motion starts and ends at rest and passes
      through the intermediate checkpoints without any jump in
      velocity (see ``_smooth_rotations``).
    - ``"ease"``: the motion comes to rest at every checkpoint,
      accelerating and decelerating within each segment.

    Each segment follows the rotation vector given in
    ``segment_rotations``, which may include full turns (magnitude
    beyond pi), e.g. 4 pi for two full turns. Without it, the segment
    takes the shortest path between the two checkpoints.

    Such a path is followed (for ``"linear"``) as
    ``from_rotvec(t * correction) * from_rotvec(t * rotvec) * R1``,
    where ``correction`` is the (shortest) residual rotation left
    between the end of the given path and the next checkpoint. The
    segment therefore always ends exactly at the next checkpoint while
    keeping the requested turns, without having to re-derive the turns
    from the checkpoint orientations - which is impossible, as a full
    turn leaves the orientation unchanged. When the given path already
    matches the relative rotation (e.g. both around the same axis),
    the correction vanishes and this is plain slerp, split into
    sub-180-degree pieces.

    Frames are placed at ``t = 0, 1/n, ...`` for every segment but the
    last, whose final frame lands on the last checkpoint. This way each
    checkpoint is rendered once, rather than once as the end of one
    segment and again as the start of the next."""
    n_segments = len(positions) - 1
    if segment_rotations is None:
        rotvecs = np.array(
            [
                (positions[i + 1][0] * positions[i][0].inv()).as_rotvec()
                for i in range(n_segments)
            ]
        )
    else:
        rotvecs = np.array(
            [np.asarray(rotvec, dtype=float) for rotvec in segment_rotations]
        )
    durations = np.asarray(durations, dtype=float)
    # knot velocities (per second) of the rotation and of the viewport,
    # zero for "linear", where they are unused
    rot_tangents = _knot_tangents(rotvecs / durations[:, None], transition)
    vp_params = np.array([_viewport_params(vp) for _, vp in positions])
    vp_tangents = _knot_tangents(
        np.diff(vp_params, axis=0) / durations[:, None],
        transition,
        per_component=True,
    )

    rotations = []
    viewports = []
    for i in range(n_segments):
        n_frames = max(1, int(fps * durations[i]))
        # only the last segment includes its final checkpoint; the
        # others end where the next segment starts
        endpoint = i == n_segments - 1
        fractions = np.linspace(0, 1, n_frames, endpoint=endpoint)
        R1, vp1 = positions[i]
        R2, vp2 = positions[i + 1]
        relative = R2 * R1.inv()

        # rotations
        if transition == "linear":
            # residual rotation between the end of the requested path
            # and the next checkpoint, spread evenly over the segment
            correction = (
                relative * Rotation.from_rotvec(rotvecs[i]).inv()
            ).as_rotvec()
            rotations.extend(
                Rotation.from_rotvec(fraction * correction)
                * Rotation.from_rotvec(fraction * rotvecs[i])
                * R1
                for fraction in fractions
            )
        else:
            rotations.extend(
                _smooth_rotations(
                    R1,
                    relative,
                    rotvecs[i],
                    rot_tangents[i] * durations[i],
                    rot_tangents[i + 1] * durations[i],
                    fractions,
                )
            )

        # viewports
        if transition == "linear":
            ymin = np.interp(fractions, [0, 1], [vp1[0][0], vp2[0][0]])
            xmin = np.interp(fractions, [0, 1], [vp1[0][1], vp2[0][1]])
            ymax = np.interp(fractions, [0, 1], [vp1[1][0], vp2[1][0]])
            xmax = np.interp(fractions, [0, 1], [vp1[1][1], vp2[1][1]])
            viewports.extend(
                ((ymin[j], xmin[j]), (ymax[j], xmax[j]))
                for j in range(len(fractions))
            )
        else:
            params = _hermite(
                vp_params[i],
                vp_params[i + 1],
                vp_tangents[i] * durations[i],
                vp_tangents[i + 1] * durations[i],
                fractions,
            )
            viewports.extend(_viewport_from_params(p) for p in params)
    return rotations, viewports


def _knot_tangents(
    slopes: lib.FloatArray2D,
    transition: Literal["linear", "smooth", "ease"],
    per_component: bool = False,
) -> lib.FloatArray2D:
    """Velocities at the checkpoints of a smooth animation path.

    Parameters
    ----------
    slopes : lib.FloatArray2D
        Mean velocity of each segment, shape (n_segments, d).
    transition : {"linear", "smooth", "ease"}
        Transition mode, see ``_animation_sequence``. The path is at
        rest at the first and last checkpoints ("smooth") or at all of
        them ("ease", "linear" - unused there).
    per_component : bool, optional
        If True, each of the d components is treated as a separate
        curve (viewport parameters); otherwise the rows are vectors
        (angular velocities). Default is False.

    Returns
    -------
    tangents : lib.FloatArray2D
        Velocity at each checkpoint, shape (n_segments + 1, d).

    Notes
    -----
    An intermediate checkpoint takes the mean of the two adjacent
    segment velocities, like a Catmull-Rom spline, but comes to rest
    when the motion reverses or stops there (e.g. before a "stay"
    segment) and is capped at three times the slower segment's
    velocity, so that the path never overshoots a checkpoint (the
    monotonicity condition of Fritsch & Carlson, *SIAM J. Numer.
    Anal.* 1980).

    References
    ----------
    Fritsch, F. N. & Carlson, R. E. Monotone piecewise cubic
    interpolation. SIAM J Numer Anal 17, 238-246 (1980).
    https://doi.org/10.1137/0717021
    """
    if per_component:
        return np.column_stack(
            [
                _knot_tangents(slopes[:, [j]], transition)[:, 0]
                for j in range(slopes.shape[1])
            ]
        )
    tangents = np.zeros((len(slopes) + 1, slopes.shape[1]))
    if transition != "smooth":
        return tangents
    for k in range(1, len(slopes)):
        a, b = slopes[k - 1], slopes[k]
        if np.dot(a, b) <= 0:
            continue
        tangent = (a + b) / 2
        limit = 3 * min(np.linalg.norm(a), np.linalg.norm(b))
        norm = np.linalg.norm(tangent)
        if norm > limit:
            tangent *= limit / norm
        tangents[k] = tangent
    return tangents


def _smooth_rotations(
    R1: Rotation,
    relative: Rotation,
    rotvec: lib.FloatArray1D,
    tangent1: lib.FloatArray1D,
    tangent2: lib.FloatArray1D,
    fractions: lib.FloatArray1D,
) -> Rotation:
    """Rotations along one segment of a smooth animation path.

    The segment is a cumulative cubic Bezier curve on the rotation
    group (Kim, Kim & Shin, *SIGGRAPH* 1995):
    ``exp(b3 w3) exp(b2 w2) exp(b1 w1) R1`` with the cumulative
    Bernstein polynomials ``b1 = 1 - (1 - t)^3``, ``b2 = 3t^2 - 2t^3``
    and ``b3 = t^3``. Its angular velocity is ``3 w1`` at the start and
    ``3 w3`` at the end, so ``w1`` and ``w3`` follow from the knot
    velocities, and ``w2 = rotvec - w1 - w3`` carries the rest of the
    requested path, full turns included. The (shortest) residual left
    between the end of this curve and the next checkpoint is inserted
    as ``exp(b2 c)`` between the last two factors: its slope vanishes
    at both ends and, unlike a residual applied last, it does not
    rotate the end velocity ``3 w3``. The segment thus ends exactly at
    the next checkpoint with the velocities there unchanged.

    Parameters
    ----------
    R1 : Rotation
        Rotation at the start of the segment.
    relative : Rotation
        Rotation from the start to the end checkpoint.
    rotvec : lib.FloatArray1D
        Requested rotation path of the segment (radians, world frame,
        magnitude may exceed pi).
    tangent1, tangent2 : lib.FloatArray1D
        Angular velocities (world frame) at the start and end, per
        unit of the segment's parameter (i.e., multiplied by the
        segment's duration).
    fractions : lib.FloatArray1D
        Curve parameters in [0, 1] of the frames.

    Returns
    -------
    rotations : Rotation
        One rotation per fraction.

    References
    ----------
    Kim, M.-J., Kim, M.-S. & Shin, S. Y. A general construction scheme
    for unit quaternion curves with simple high order derivatives. In
    Proc. 22nd Annual Conference on Computer Graphics and Interactive
    Techniques (SIGGRAPH '95) 369-376 (1995).
    https://doi.org/10.1145/218380.218486
    """
    w1 = tangent1 / 3
    w3 = tangent2 / 3
    w2 = rotvec - w1 - w3
    E1, E2, E3 = (Rotation.from_rotvec(w) for w in (w1, w2, w3))
    # E3 * C * E2 * E1 == relative
    correction = (E3.inv() * relative * (E2 * E1).inv()).as_rotvec()
    t = np.asarray(fractions, dtype=float)[:, None]
    b1 = 1 - (1 - t) ** 3
    b2 = 3 * t**2 - 2 * t**3
    b3 = t**3
    return (
        Rotation.from_rotvec(b3 * w3)
        * Rotation.from_rotvec(b2 * correction)
        * Rotation.from_rotvec(b2 * w2)
        * Rotation.from_rotvec(b1 * w1)
        * R1
    )


def _hermite(
    p1: lib.FloatArray1D,
    p2: lib.FloatArray1D,
    m1: lib.FloatArray1D,
    m2: lib.FloatArray1D,
    fractions: lib.FloatArray1D,
) -> lib.FloatArray2D:
    """Cubic Hermite interpolation from ``p1`` (slope ``m1``) to ``p2``
    (slope ``m2``), slopes per unit of the parameter; one row per
    fraction."""
    t = np.asarray(fractions, dtype=float)[:, None]
    h00 = 2 * t**3 - 3 * t**2 + 1
    h10 = t**3 - 2 * t**2 + t
    h01 = -2 * t**3 + 3 * t**2
    h11 = t**3 - t**2
    return h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2


def _viewport_params(viewport: tuple) -> lib.FloatArray1D:
    """Center and log size of a viewport, (yc, xc, log h, log w), in
    which smooth animations interpolate: zooming then proceeds at a
    constant rate rather than speeding up as the view closes in."""
    (ymin, xmin), (ymax, xmax) = viewport
    return np.array(
        [
            (ymin + ymax) / 2,
            (xmin + xmax) / 2,
            np.log(ymax - ymin),
            np.log(xmax - xmin),
        ]
    )


def _viewport_from_params(params: lib.FloatArray1D) -> tuple:
    """Inverse of ``_viewport_params``."""
    yc, xc, log_h, log_w = params
    h, w = np.exp(log_h), np.exp(log_w)
    return ((yc - h / 2, xc - w / 2), (yc + h / 2, xc + w / 2))


def build_animation(
    path: str,
    locs: pd.DataFrame | list[pd.DataFrame],
    info: list[dict] | list[list[dict]],
    *,
    positions: (
        list[tuple[Rotation, tuple]]
        | list[tuple[tuple[float, float, float], tuple]]
    ),
    durations: list[float],
    disp_px_size: int | float,  # nm
    image_size: tuple[int, int],
    segment_rotations: list | None = None,
    transition: Literal["linear", "smooth", "ease"] = "linear",
    blur_method: (
        Literal["gaussian", "gaussian_iso", "smooth", "convolve"] | None
    ) = None,
    min_blur_width: float = 0.0,
    quadtree_capacity: int | None = None,
    triangulation_passes: int | None = None,
    triangulation_jitter: float | None = None,
    contrast: tuple[float, float] | None = None,
    invert_colors: bool = False,
    single_channel_colormap: str | lib.FloatArray2D = "magma",
    colors: list | None = None,
    channel_contrast: list[tuple[float, float]] | None = None,
    fps: int = 30,
    adjust_pixel_size: bool = True,
    scalebar_length_nm: int | float | None = None,
    scalebar_display_length: bool = True,
    scalebar_style: dict | None = None,
    grid: GridOverlay | None = None,
    grid_bounds: tuple | None = None,
    grid_origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    depth_range: tuple[float, float] | None = None,
    depth_origin: tuple[float, float, float] | None = None,
    progress: lib.Progress | Literal["console"] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> bool:
    """Build an animation of rendered localizations given the
    checkpoints (rotation, viewport, etc) and the time between them.

    Parameters
    ----------
    path : str
        Path to the animation file to be created. Must end with .mp4.
    locs : pd.DataFrame or list of pd.DataFrame
        Localizations to be rendered. Can be either one localization
        file or a list thereof.
    info : list of dict or list of list of dict
        List of info dictionaries corresponding to the localization
        file(s).
    positions : list
        Each element determines a checkpoint of the animation, which
        is a tuple of 2 elements: (rotation, viewport). Rotation is a
        ``scipy.spatial.transform.Rotation`` defining the orientation
        of the localizations at the checkpoint. Viewport is given as
        ((y_min, x_min), (y_max, x_max)) in nm. Since
        v1.0.0, the legacy format (angle_x, angle_y, angle_z, viewport)
        with Euler angles is no longer accepted; convert the angles with
        ``rotation_matrix``.
    durations : list
        List of durations in seconds between the checkpoints. Must have
        the same length as positions - 1.
    disp_px_size : int or float
        Display pixel size in nm. If 'adjust_pixel_size' is True,
        disp_px_size defines the pixel size in the last frame of the
        animation and will be adjusted if the viewport is zoomed in or
        out such that the number of display pixels remains the same.
        If 'adjust_pixel_size' is False, disp_px_size remains the same
        across the animation.
    image_size : tuple of int
        Size of the rendered image in pixels, given as (width, height).
    segment_rotations : list, optional
        One rotation vector (3 floats, radians, scipy convention) per
        segment, i.e., of length len(positions) - 1, describing the
        full rotation path from one checkpoint to the next. The
        magnitude may exceed pi to encode rotations larger than 180
        degrees, e.g. (0, 0, 4 * pi) for two full turns around the z
        axis. Any rotation left between the end of such a path and the
        next checkpoint is spread over the segment, so the segment
        always ends exactly at the next checkpoint. If None, each
        segment follows the shortest path (slerp). Default is None.
    transition : {"linear", "smooth", "ease"}, optional
        Timing of the motion between the checkpoints. 'linear' moves at
        a constant speed within each segment, so the motion changes
        abruptly at every checkpoint. 'smooth' accelerates from rest
        at the first checkpoint, passes through the intermediate ones
        without any jump in velocity (a C1-continuous spline through
        the checkpoints) and decelerates to rest at the last one; it
        comes to rest at an intermediate checkpoint only where the
        motion reverses or stops. 'ease' accelerates and decelerates
        within every segment, coming to rest at each checkpoint. For
        'smooth' and 'ease', zooming proceeds at a constant rate
        (the viewport size is interpolated logarithmically). The
        durations are kept, so the peak speeds are higher than for
        'linear'. Default is 'linear'.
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
    quadtree_capacity : int, optional
        Leaf capacity of the 'quadtree' blur method, see ``render``.
        Default is None (``lib.RENDER_QUADTREE_CAPACITY_DEFAULT``).
    triangulation_passes : int, optional
        Number of passes of the 'triangulation' blur method, see
        ``render``. Default is None (the method's default).
    triangulation_jitter : float, optional
        Jitter width of the 'triangulation' blur method, see
        ``render``. Default is None (the method's default).
    contrast : tuple of float, optional
        Contrast limits for scaling. If None, contrast is automatically
        determined. If given, only the last checkpoint is used to
        determine the contrast limits and the limits will be adjusted
        if the viewport is zoomed in or out.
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
        limits, one ``(low, high)`` pair per channel, as in
        ``render_scene``. Unlike `contrast`, it is not rescaled with
        the zoom. Only used for multi-channel data. Default is None.
    fps : int, optional
        Frames per second of the animation. Default is 30.
    adjust_pixel_size : bool, optional
        If True, adjust disp_px_size on the go such that the number of
        display pixels remains the same if the viewport is zoomed in or
        out. If False, disp_px_size remains the same across the
        animation.
    scalebar_length_nm : int or float, optional
        Length of the scale bar drawn into every frame (nm). The length
        is fixed, so the bar grows and shrinks as the animation zooms
        in and out. The bar is white, or black if 'invert_colors' is
        True. If None, no scale bar is drawn. Default is None.
    scalebar_display_length : bool, optional
        If True, the scale bar's length is printed next to it. Only
        used if 'scalebar_length_nm' is given. Default is True.
    scalebar_style : dict, optional
        Further keyword arguments of ``picasso.render.draw_scalebar``
        that set the scale bar's appearance, e.g.,
        ``{"position": "top left", "units": "auto"}``. A ``color``
        given here replaces the default color. Only used if
        'scalebar_length_nm' is given. Default is None.
    grid : GridOverlay, optional
        Grid planes or axes drawn into every frame, rotating with the
        localizations, see ``picasso.render.draw_grid_3d``. If None, no
        grid is drawn. Default is None.
    grid_bounds : tuple, optional
        ``((x_min, y_min, z_min), (x_max, y_max, z_max))`` spanned by
        the grid, in nm, in the frame of 'locs'.
        If None, the bounding box of all localizations. Only used if
        'grid' is given. Default is None.
    grid_origin : tuple of float, optional
        A point on the grid in the frame of 'locs' (nm), see
        ``picasso.render.draw_grid_3d``. Only used if 'grid' is given.
        Default is the origin.
    depth_range : tuple of float, optional
        ``(min, max)`` depth in nm: every frame shows only the
        localizations within this slab perpendicular to its viewing
        direction, i.e., the slab turns with the camera, see
        ``render_scene``. If None (default), all localizations are
        shown.
    depth_origin : tuple of float, optional
        ``(x, y, z)`` point at depth 0 in the frame of 'locs' (nm), see
        ``render_scene``. If None (default), the center of each frame's
        viewport at ``z = 0``.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports one phase, "Building animation"
        over the frames of the video (``fps`` times the total duration),
        advanced once a frame is rendered and written. Default is None.
    cancel : callable, optional
        Polled before each frame; when it returns True the build stops,
        the incomplete video file is removed and no settings file is
        written. Default is None (never canceled). A tracker raising
        ``lib.OperationCanceled`` removes the incomplete video file as
        well, and the exception propagates.

    Returns
    -------
    completed : bool
        True when the animation and its settings file were written,
        False when the build was canceled.
    """
    assert isinstance(path, str) and path.endswith(".mp4"), (
        "path must be a string ending with '.mp4'."
    )
    assert isinstance(locs, (pd.DataFrame, list)), (
        "locs must be a pd.DataFrame or a list of pd.DataFrames."
    )
    if isinstance(locs, list):
        assert all(isinstance(locs_, pd.DataFrame) for locs_ in locs), (
            "All elements of locs must be pd.DataFrames."
        )
        assert len(locs) >= 1, "locs must contain at least one DataFrame."
    assert isinstance(info, list) and len(info) >= 1, (
        "info must be a non-empty list."
    )
    assert isinstance(positions, list) and len(positions) >= 2, (
        "positions must be a list with at least 2 elements."
    )
    positions = _normalize_animation_positions(positions)
    if segment_rotations is not None:
        assert (
            isinstance(segment_rotations, list)
            and len(segment_rotations) == len(positions) - 1
        ), "segment_rotations must be a list of length len(positions) - 1."
        assert all(
            np.asarray(rotvec, dtype=float).shape == (3,)
            for rotvec in segment_rotations
        ), "Each segment rotation must be a rotation vector of 3 floats."
    assert (
        isinstance(durations, list) and len(durations) == len(positions) - 1
    ), "durations must be a list of length len(positions) - 1."
    assert all(d > 0 for d in durations), "All durations must be positive."
    assert transition in ANIMATION_TRANSITIONS, (
        "transition must be one of "
        + ", ".join(f"'{t}'" for t in ANIMATION_TRANSITIONS)
        + "."
    )
    assert isinstance(disp_px_size, (int, float)) and disp_px_size > 0, (
        "disp_px_size must be a positive number."
    )
    assert (
        isinstance(image_size, (tuple, list))
        and len(image_size) == 2
        and all(isinstance(s, int) and s > 0 for s in image_size)
    ), "image_size must be a tuple of two positive integers (width, height)."
    assert blur_method in (
        "gaussian",
        "gaussian_iso",
        "smooth",
        "convolve",
        "quadtree",
        "triangulation",
        None,
    ), (
        "blur_method must be one of 'gaussian', 'gaussian_iso', 'smooth', "
        "'convolve', 'quadtree', 'triangulation' or None."
    )
    assert isinstance(min_blur_width, (int, float)) and min_blur_width >= 0, (
        "min_blur_width must be a non-negative number."
    )
    if contrast is not None:
        assert (
            isinstance(contrast, (tuple, list))
            and len(contrast) == 2
            and contrast[0] < contrast[1]
        ), "contrast must be a tuple (vmin, vmax) with vmin < vmax."
    assert isinstance(invert_colors, bool), "invert_colors must be a bool."
    if not isinstance(single_channel_colormap, str):
        assert (
            hasattr(single_channel_colormap, "shape")
            and single_channel_colormap.ndim == 2
            and single_channel_colormap.shape[0] == 256
            and single_channel_colormap.shape[1] in (3, 4)
        ), (
            "single_channel_colormap must be a str or a 256x3 / 256x4 "
            "float array with values between 0 and 1."
        )
    if colors is not None:
        n_channels = len(locs) if isinstance(locs, list) else 1
        assert len(colors) == n_channels, (
            "colors must have one entry per channel."
        )
    if channel_contrast is not None:
        n_channels = len(locs) if isinstance(locs, list) else 1
        assert len(channel_contrast) == n_channels, (
            "channel_contrast must have one entry per channel."
        )
        assert all(
            len(pair) == 2 and 0 <= pair[0] < pair[1]
            for pair in channel_contrast
        ), "Each channel_contrast pair must satisfy 0 <= low < high."
    assert isinstance(fps, int) and fps > 0, "fps must be a positive integer."
    assert isinstance(adjust_pixel_size, bool), (
        "adjust_pixel_size must be a bool."
    )
    if scalebar_length_nm is not None:
        assert (
            isinstance(scalebar_length_nm, (int, float))
            and scalebar_length_nm > 0
        ), "scalebar_length_nm must be a positive number or None."
    assert isinstance(scalebar_display_length, bool), (
        "scalebar_display_length must be a bool."
    )
    assert scalebar_style is None or (
        isinstance(scalebar_style, dict)
        and not {
            "image",
            "viewport",
            "scalebar_length_nm",
            "display_length",
        }.intersection(scalebar_style)
    ), (
        "scalebar_style must be a dict of draw_scalebar's appearance "
        "arguments or None."
    )
    assert grid is None or isinstance(grid, GridOverlay), (
        "grid must be a GridOverlay or None."
    )
    if grid is not None and grid_bounds is not None:
        assert np.shape(grid_bounds) == (2, 3), (
            "grid_bounds must be ((x_min, y_min, z_min), "
            "(x_max, y_max, z_max))."
        )
    assert np.shape(grid_origin) == (3,), "grid_origin must have 3 values."
    if depth_range is not None:
        assert len(depth_range) == 2 and depth_range[0] <= depth_range[1], (
            "depth_range must be a tuple (min, max) with min <= max."
        )
    assert depth_origin is None or np.shape(depth_origin) == (3,), (
        "depth_origin must have 3 values."
    )
    assert cancel is None or callable(cancel), "cancel must be a callable."

    with lib.tracked_progress(
        progress, "Building animation", unit="frame"
    ) as progress:
        return _build_animation(
            path=path,
            locs=locs,
            info=info,
            positions=positions,
            durations=durations,
            segment_rotations=segment_rotations,
            transition=transition,
            disp_px_size=disp_px_size,
            image_size=image_size,
            blur_method=blur_method,
            min_blur_width=min_blur_width,
            quadtree_capacity=quadtree_capacity,
            triangulation_passes=triangulation_passes,
            triangulation_jitter=triangulation_jitter,
            contrast=contrast,
            invert_colors=invert_colors,
            single_channel_colormap=single_channel_colormap,
            colors=colors,
            channel_contrast=channel_contrast,
            fps=fps,
            adjust_pixel_size=adjust_pixel_size,
            scalebar_length_nm=scalebar_length_nm,
            scalebar_display_length=scalebar_display_length,
            scalebar_style=scalebar_style,
            grid=grid,
            grid_bounds=grid_bounds,
            grid_origin=grid_origin,
            depth_range=depth_range,
            depth_origin=depth_origin,
            progress=progress,
            cancel=cancel,
        )


def _build_animation(
    path: str,
    locs: pd.DataFrame | list[pd.DataFrame],
    info: list[dict] | list[list[dict]],
    positions: list[tuple[Rotation, tuple]],
    durations: list[float],
    segment_rotations: list | None,
    transition: Literal["linear", "smooth", "ease"],
    disp_px_size: int | float,
    image_size: tuple[int, int],
    blur_method: (
        Literal["gaussian", "gaussian_iso", "smooth", "convolve"] | None
    ),
    min_blur_width: float,
    quadtree_capacity: int | None,
    triangulation_passes: int | None,
    triangulation_jitter: float | None,
    contrast: tuple[float, float] | None,
    invert_colors: bool,
    single_channel_colormap: str | lib.FloatArray2D,
    colors: list | None,
    channel_contrast: list[tuple[float, float]] | None,
    fps: int,
    adjust_pixel_size: bool,
    scalebar_length_nm: int | float | None,
    scalebar_display_length: bool,
    progress: lib.Progress,
    scalebar_style: dict | None = None,
    cancel: Callable[[], bool] | None = None,
    grid: GridOverlay | None = None,
    grid_bounds: tuple | None = None,
    grid_origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    depth_range: tuple[float, float] | None = None,
    depth_origin: tuple[float, float, float] | None = None,
) -> bool:
    """Internal function to build an animation of rendered localizations
    given the checkpoints. See ``build_animation`` for more details;
    ``progress`` is a normalized tracker, see
    ``lib.normalize_progress``."""
    rotations, viewports = _animation_sequence(
        positions,
        durations,
        fps,
        segment_rotations=segment_rotations,
        transition=transition,
    )

    # width and height for building the animation; must be divisible by 16
    # as ffmpeg codecs require this for proper encoding
    width, height = image_size
    width = ((width + 15) // 16) * 16
    height = ((height + 15) // 16) * 16

    if scalebar_length_nm is not None:
        scalebar_style = {
            "color": QtGui.QColor("black" if invert_colors else "white"),
            **(scalebar_style or {}),
        }
    grid_color_range = None
    if grid is not None:
        grid_bounds, grid_color_range = _animation_grid_setup(
            locs,
            grid_bounds,
            colors=colors,
            invert_colors=invert_colors,
            single_channel_colormap=single_channel_colormap,
            channel_contrast=channel_contrast,
        )

    # render the frames one by one, appending each to the video
    lib.start_phase(
        progress, "Building animation", len(rotations), unit="frame"
    )
    progress.set_value(0)
    video_writer = imageio.get_writer(path, fps=fps)
    completed = False
    try:
        for i in range(len(rotations)):
            if cancel is not None and cancel():
                return False

            disp_px_size_ = (
                _adjust_disp_px_size(disp_px_size, viewports[-1], viewports[i])
                if adjust_pixel_size
                else disp_px_size
            )
            contrast_ = _adjust_contrast(contrast, viewports[-1], viewports[i])
            qimage = render_scene(
                locs=locs,
                info=info,
                disp_px_size=disp_px_size_,
                viewport=viewports[i],
                ang=rotations[i],
                blur_method=blur_method,
                min_blur_width=min_blur_width,
                quadtree_capacity=quadtree_capacity,
                triangulation_passes=triangulation_passes,
                triangulation_jitter=triangulation_jitter,
                contrast=contrast_,
                invert_colors=invert_colors,
                single_channel_colormap=single_channel_colormap,
                colors=colors,
                channel_contrast=channel_contrast,
                depth_range=depth_range,
                depth_origin=depth_origin,
            )[0]
            qimage = qimage.scaled(
                width,
                height,
                QtCore.Qt.AspectRatioMode.IgnoreAspectRatio,
            )
            qimage = _draw_animation_overlays(
                qimage,
                viewports[i],
                rotations[i],
                grid=grid,
                grid_bounds=grid_bounds,
                grid_origin=grid_origin,
                grid_color_range=grid_color_range,
                scalebar_length_nm=scalebar_length_nm,
                scalebar_display_length=scalebar_display_length,
                scalebar_style=scalebar_style,
            )

            # convert to a np.array and append
            ptr = qimage.bits()
            ptr.setsize(height * width * 4)
            frame = np.frombuffer(ptr, np.uint8).reshape((height, width, 4))
            frame = frame[:, :, :3]
            frame = frame[:, :, ::-1]  # invert RGB to BGR
            video_writer.append_data(frame)

            progress.set_value(i + 1)
        completed = True
    finally:
        video_writer.close()
        if not completed:
            # canceled or failed: leave nothing half-written behind
            try:
                os.remove(path)
            except OSError:
                pass

    # save a yaml with animation settings, note that yaml does not support
    # numpy types and arrays
    quaternions_yaml = [[float(q) for q in R.as_quat()] for R, _ in positions]
    viewports_yaml = [
        (
            (float(vp[0][0]), float(vp[0][1])),
            (float(vp[1][0]), float(vp[1][1])),
        )
        for _, vp in positions
    ]
    if segment_rotations is None:
        segment_rotations = [
            (positions[i + 1][0] * positions[i][0].inv()).as_rotvec()
            for i in range(len(positions) - 1)
        ]
    segments_yaml = [
        [float(np.degrees(v)) for v in rotvec] for rotvec in segment_rotations
    ]
    anim_settings = {
        **lib.step_info("Render 3D Animation"),
        "FPS": fps,
        "Quaternions at checkpoints (x, y, z, w)": quaternions_yaml,
        "Rotations between checkpoints (x, y, z) (deg)": segments_yaml,
        "Viewports at checkpoints (nm)": viewports_yaml,
        "Durations (s)": durations,
        "Transition": transition,
        "Scale bar length (nm)": scalebar_length_nm,
    }
    if scalebar_length_nm is not None:
        anim_settings["Scale bar length displayed"] = scalebar_display_length
    anim_settings["Grid spacing (nm)"] = (
        None if grid is None else float(grid.spacing_nm)
    )
    if grid is not None:
        anim_settings["Grid kind"] = grid.kind
    if depth_range is not None:
        anim_settings["Depth range (nm)"] = [float(d) for d in depth_range]
        anim_settings["Depth origin (nm)"] = (
            None if depth_origin is None else [float(d) for d in depth_origin]
        )
    if grid is not None and grid.kind == "grid":
        anim_settings["Grid planes"] = list(grid.planes)
        anim_settings["Grid position"] = grid.position
    info_path = os.path.splitext(path)[0] + ".yaml"
    io.save_info(info_path, [anim_settings])
    return True


def _animation_grid_setup(
    locs: pd.DataFrame | list[pd.DataFrame],
    grid_bounds: tuple | None,
    *,
    colors: list | None,
    invert_colors: bool,
    single_channel_colormap: str | lib.FloatArray2D,
    channel_contrast: list[tuple[float, float]] | None,
) -> tuple[tuple, tuple]:
    """For ``_build_animation``: the bounds of the 3D grid (those of
    the localizations if ``grid_bounds`` is None) and the colors of
    empty and full pixels, to draw the grid behind the
    localizations."""
    channels = locs if isinstance(locs, list) else [locs]
    if grid_bounds is None:
        xyz = np.concatenate(
            [c[["x", "y", "z"]].to_numpy(dtype=float) for c in channels]
        )
        grid_bounds = (xyz.min(axis=0), xyz.max(axis=0))
    grid_color_range = color_range(
        None if isinstance(locs, pd.DataFrame) else len(locs),
        colors=colors,
        invert_colors=invert_colors,
        single_channel_colormap=single_channel_colormap,
        channel_contrast=channel_contrast,
    )
    return grid_bounds, grid_color_range


def _draw_animation_overlays(
    qimage: QtGui.QImage,
    viewport: tuple,
    rotation: Rotation,
    *,
    grid: GridOverlay | None,
    grid_bounds: tuple | None,
    grid_origin: tuple[float, float, float],
    grid_color_range: tuple | None,
    scalebar_length_nm: int | float | None,
    scalebar_display_length: bool,
    scalebar_style: dict | None,
) -> QtGui.QImage:
    """For ``_build_animation``: draw the 3D grid and the scale bar
    (with ``scalebar_style`` holding its color) on a frame stretched
    to the output size, so that it spans ``viewport`` in both
    directions."""
    if grid is not None:
        qimage = draw_grid_3d(
            qimage,
            viewport,
            grid,
            rotation,
            grid_bounds,
            origin=grid_origin,
            color_range=grid_color_range,
        )
    if scalebar_length_nm is not None:
        # the frame's width spans the viewport's width; match the aspect
        # ratio so that draw_scalebar keeps that horizontal scale
        width, height = qimage.width(), qimage.height()
        (y_min, x_min), (_, x_max) = viewport
        y_max = y_min + (x_max - x_min) * height / width
        qimage = draw_scalebar(
            image=qimage,
            viewport=((y_min, x_min), (y_max, x_max)),
            scalebar_length_nm=scalebar_length_nm,
            display_length=scalebar_display_length,
            **scalebar_style,
        )
    return qimage


def _adjust_disp_px_size(
    disp_px_size_ref: float,
    viewport_ref: tuple[tuple[float, float], tuple[float, float]],
    new_viewport: tuple[tuple[float, float], tuple[float, float]],
) -> float:
    """Adjust display pixel size based on the change in viewport to keep
    the number of display pixels the same."""
    ref_width = viewport_width(viewport_ref)
    new_width = viewport_width(new_viewport)
    # below could be ref_height / new_height, should be the same since
    # we assume the shape of the viewport stays the same
    zoom_factor = ref_width / new_width
    return disp_px_size_ref / zoom_factor


def _adjust_contrast(
    contrast_ref: tuple[float, float] | None,
    viewport_ref: tuple[tuple[float, float], tuple[float, float]],
    new_viewport: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[float, float] | None:
    """Adjust contrast limits based on the change in viewport to keep the
    same contrast across zoom levels."""
    if contrast_ref is None:
        return None
    ref_width = viewport_width(viewport_ref)
    new_width = viewport_width(new_viewport)
    zoom_factor = ref_width / new_width
    vmin_ref, vmax_ref = contrast_ref
    vmin_new = vmin_ref / zoom_factor**2
    vmax_new = vmax_ref / zoom_factor**2
    return vmin_new, vmax_new
