"""
picasso.render.overlays_qt
~~~~~~~~~~~~~~~~~~~~~~~~~~

Qt drawing on rendered images (QImage): picks, points, scale bar,
legend, minimap and rotation widgets, plus PDF/SVG export.

:authors: Joerg Schnitzbauer, Rafal Kowalewski
:copyright: Copyright (c) 2015-2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Literal, TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from .. import lib, __version__
from .geometry import (
    to_rotation,
    viewport_height,
    viewport_width,
    adjust_viewport_decorator,
    map_to_view,
)

if TYPE_CHECKING:
    from PyQt6 import QtGui, QtCore, QtSvg
else:
    # PyQt6 is imported on first attribute access so that importing
    # picasso.render does not require PyQt6.
    QtGui = lib._LazyQtModule("PyQt6.QtGui")
    QtCore = lib._LazyQtModule("PyQt6.QtCore")
    QtSvg = lib._LazyQtModule("PyQt6.QtSvg")


POLYGON_POINTER_SIZE = 16  # must be even
# opacity of the fill of a brush pick, so that the localizations under
# the painted region stay visible
BRUSH_FILL_ALPHA = 70
# line styles of the tool overlays, see ``OverlayStyle``
LINE_STYLES = ("Solid", "Dashed", "Dotted", "Dash-dot")
# default pixel sizes of the text of the scale bar, the legend and the
# rotation angles (the GUIs scale them with the font size on screen)
SCALEBAR_FONT_SIZE = 20
LEGEND_FONT_SIZE = 16
ROTATION_ANGLES_FONT_SIZE = 12
#: Positions of the scale bar in the image, see ``draw_scalebar``.
SCALEBAR_POSITIONS = (
    "bottom right",
    "bottom center",
    "bottom left",
    "top right",
    "top center",
    "top left",
)
#: Where the scale bar's length is printed, see ``draw_scalebar``.
SCALEBAR_LABEL_POSITIONS = ("above", "below")
#: Units of the scale bar's length, see ``draw_scalebar``.
SCALEBAR_UNITS = ("nm", "um", "auto")


@dataclass(frozen=True)
class OverlayStyle:
    """Appearance of a tool overlay drawn onto a rendered image, such
    as picks or measured points.

    Every field left at None falls back to the default of the drawing
    function, e.g., a yellow outline for picks, with only brush picks
    filled.

    Parameters
    ----------
    color : QColor, str or None, optional
        Color of the lines and labels: a ``QColor`` or anything it
        accepts, e.g., ``"yellow"`` or ``"#FF8800"``. Default None.
    line_style : {"Solid", "Dashed", "Dotted", "Dash-dot"}, optional
        Pattern of the lines. Default "Solid".
    line_width : float, optional
        Width of the lines in display pixels. Default 1.
    opacity : float, optional
        Opacity of the lines and labels, from 0 (transparent) to 1.
        Default 1.
    fill_opacity : float or None, optional
        Opacity of the fill of closed shapes, from 0 (no fill) to 1,
        filled with ``color``. Default None.
    font_size : int or None, optional
        Pixel size of the labels. Default None.
    center_line : bool, optional
        If True, rectangular picks are drawn with the line along their
        center, from the start to the end point. Default True.

    Raises
    ------
    ValueError
        If ``line_style`` is unknown, ``line_width`` or ``font_size`` is
        not positive or an opacity is outside [0, 1].
    """

    color: QtGui.QColor | str | None = None
    line_style: Literal["Solid", "Dashed", "Dotted", "Dash-dot"] = "Solid"
    line_width: float = 1.0
    opacity: float = 1.0
    fill_opacity: float | None = None
    font_size: int | None = None
    center_line: bool = True

    def __post_init__(self) -> None:
        if self.line_style not in LINE_STYLES:
            raise ValueError(
                f"Unknown line style: {self.line_style}. Expected one of "
                f"{', '.join(LINE_STYLES)}."
            )
        if not self.line_width > 0:
            raise ValueError("line_width must be positive.")
        if self.font_size is not None and not self.font_size > 0:
            raise ValueError("font_size must be positive.")
        for name in ("opacity", "fill_opacity"):
            value = getattr(self, name)
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1.")

    def qcolor(self, default: QtGui.QColor | str = "yellow") -> QtGui.QColor:
        """Color of the lines and labels, including their opacity.

        Parameters
        ----------
        default : QColor or str, optional
            Color used if ``color`` is None. Default "yellow".

        Returns
        -------
        color : QColor
            The color.
        """
        color = QtGui.QColor(default if self.color is None else self.color)
        color.setAlphaF(color.alphaF() * self.opacity)
        return color

    def pen(self, default: QtGui.QColor | str = "yellow") -> QtGui.QPen:
        """Pen that draws the lines and labels.

        Parameters
        ----------
        default : QColor or str, optional
            Color used if ``color`` is None. Default "yellow".

        Returns
        -------
        pen : QPen
            The pen.
        """
        pen = QtGui.QPen(self.qcolor(default), self.line_width)
        pen.setStyle(
            {
                "Solid": QtCore.Qt.PenStyle.SolidLine,
                "Dashed": QtCore.Qt.PenStyle.DashLine,
                "Dotted": QtCore.Qt.PenStyle.DotLine,
                "Dash-dot": QtCore.Qt.PenStyle.DashDotLine,
            }[self.line_style]
        )
        return pen

    def fill(
        self,
        default: QtGui.QColor | str = "yellow",
        default_opacity: float = 0.0,
    ) -> QtGui.QBrush | None:
        """Brush that fills closed shapes, or None if they are not
        filled.

        Parameters
        ----------
        default : QColor or str, optional
            Color used if ``color`` is None. Default "yellow".
        default_opacity : float, optional
            Opacity used if ``fill_opacity`` is None. Default 0, i.e.,
            no fill.

        Returns
        -------
        brush : QBrush or None
            The brush.
        """
        opacity = (
            default_opacity if self.fill_opacity is None else self.fill_opacity
        )
        if opacity <= 0:
            return None
        color = QtGui.QColor(default if self.color is None else self.color)
        color.setAlphaF(color.alphaF() * opacity)
        return QtGui.QBrush(color)

    def painter(
        self,
        image: QtGui.QImage,
        default: QtGui.QColor | str = "yellow",
        default_font_size: int | None = None,
    ) -> QtGui.QPainter:
        """Open a painter on ``image`` with this style's pen and font.

        Lines wider than one pixel are antialiased; thin lines are not,
        so that they stay sharp.

        Parameters
        ----------
        image : QImage
            Image to paint on.
        default : QColor or str, optional
            Color used if ``color`` is None. Default "yellow".
        default_font_size : int or None, optional
            Pixel size of the labels if ``font_size`` is None; None
            keeps the painter's font. Default None.

        Returns
        -------
        painter : QPainter
            The painter; call its ``end`` once done.
        """
        painter = QtGui.QPainter(image)
        painter.setPen(self.pen(default))
        if self.line_width > 1:
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        font_size = (
            default_font_size if self.font_size is None else self.font_size
        )
        if font_size is not None:
            font = painter.font()
            font.setPixelSize(int(font_size))
            painter.setFont(font)
        return painter


def _overlay_style(
    style: OverlayStyle | None,
    color: QtGui.QColor | str | None,
) -> OverlayStyle:
    """Combine the ``style`` and ``color`` arguments of a drawing
    function; ``color``, if given, takes precedence."""
    if style is None:
        style = OverlayStyle()
    if color is not None:
        style = replace(style, color=color)
    return style


def export_qimage_to_pdf(
    image: QtGui.QImage, path: str, dpi: int = 96
) -> None:
    """Write a rendered image to a PDF at its original physical size.

    The page is sized so that one image pixel is 1/96 inch regardless of
    ``dpi``, which only sets the resolution the image is rasterized at.

    Parameters
    ----------
    image : QtGui.QImage
        The rendered image.
    path : str
        Where to write the PDF.
    dpi : int, optional
        Resolution of the PDF writer. Default 96.
    """
    writer = QtGui.QPdfWriter(path)

    # Fixed physical page size (1 image pixel = 1/96 inch, regardless of dpi)
    width_mm = image.width() * 25.4 / 96
    height_mm = image.height() * 25.4 / 96

    page_size = QtGui.QPageSize(
        QtCore.QSizeF(width_mm, height_mm),
        QtGui.QPageSize.Unit.Millimeter,
    )
    writer.setPageSize(page_size)
    writer.setResolution(dpi)

    # Painter coordinates: 1 unit = 1/dpi inch, so full page =
    # (width_mm / 25.4) * dpi = image.width() * dpi / 96
    draw_width = image.width() * dpi / 96
    draw_height = image.height() * dpi / 96

    painter = QtGui.QPainter(writer)
    painter.drawImage(QtCore.QRectF(0, 0, draw_width, draw_height), image)
    painter.end()


def export_qimage_to_svg(image: QtGui.QImage, path: str):
    """Write a rendered image to an SVG, embedded at its pixel size.

    Parameters
    ----------
    image : QtGui.QImage
        The rendered image.
    path : str
        Where to write the SVG.
    """
    generator = QtSvg.QSvgGenerator()
    generator.setFileName(path)
    generator.setSize(image.size())
    generator.setViewBox(QtCore.QRect(0, 0, image.width(), image.height()))

    painter = QtGui.QPainter(generator)
    painter.drawImage(0, 0, image)
    painter.end()


def get_rectangle_pick_polygon(
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
    width: float,
    return_most_right: bool = False,
) -> QtGui.QPolygonF | tuple[float, float]:
    """Find QtGui.QPolygonF object used for drawing a rectangular
    pick.

    Parameters
    ----------
    start_x, start_y : float
        One end of the rectangle's center line.
    end_x, end_y : float
        The other end of the center line.
    width : float
        Width of the rectangle, perpendicular to the center line.
    return_most_right : bool, optional
        Also return the rightmost corner, where the GUI anchors the pick
        label. Default False.

    Returns
    -------
    p : QtGui.QPolygonF
        The polygon.
    most_right : tuple
        Only if ``return_most_right``: the ``(x, y)`` of the rightmost corner.
    """
    X, Y = lib.get_pick_rectangle_corners(
        start_x, start_y, end_x, end_y, width
    )
    p = QtGui.QPolygonF()
    for x, y in zip(X, Y):
        p.append(QtCore.QPointF(x, y))
    if return_most_right:
        ix_most_right = np.argmax(X)
        x_most_right = X[ix_most_right]
        y_most_right = Y[ix_most_right]
        return p, (x_most_right, y_most_right)
    return p


def _pick_labels(picks: list, labels: list[int] | None) -> list[str]:
    """The text annotating each pick: its index in ``picks``, or in the
    full list of picks a subset of which is drawn."""
    if labels is None:
        labels = range(len(picks))
    return [str(_) for _ in labels]


def _per_pick_sizes(
    picks: list,
    pick_size: float | list[float],
    image: QtGui.QImage,
    viewport: tuple[tuple[float, float], tuple[float, float]],
) -> lib.FloatArray1D:
    """The size of each pick (one size for all picks, or one per pick)
    in display pixels."""
    sizes = np.asarray(pick_size, dtype=np.float64)
    sizes = np.broadcast_to(sizes, (len(picks),))
    return sizes * image.width() / viewport_width(viewport)


def _draw_picks_circle(
    image: QtGui.QImage,
    viewport: list[tuple[float, float], tuple[float, float]],  # nm
    picks: list[tuple],  # pick coords in nm
    pick_size: float | list[float],  # diameter(s) in nm
    point_picks: bool = False,
    annotate_picks: bool = False,
    color: QtGui.QColor | None = None,  # default: yellow
    style: OverlayStyle | None = None,
    labels: list[int] | None = None,  # annotations, default: indices
) -> QtGui.QImage:
    """Draw circular picks onto the image of rendered localizations.
    See ``draw_picks`` for more details."""
    style = _overlay_style(style, color)
    labels = _pick_labels(picks, labels)
    painter = style.painter(image)
    if point_picks:  # draw circular picks as points
        painter.setBrush(QtGui.QBrush(style.qcolor()))
        for i, pick in enumerate(picks):
            # convert from nm to display pixels
            cx, cy = map_to_view(*pick, image.size(), viewport)
            painter.drawEllipse(QtCore.QPoint(cx, cy), 3, 3)
            if annotate_picks:
                painter.drawText(cx + 20, cy + 20, labels[i])

    else:  # draw circles
        diameters = _per_pick_sizes(picks, pick_size, image, viewport)
        fill = style.fill()
        if fill is not None:
            painter.setBrush(fill)
        for i, pick in enumerate(picks):
            # check that the pick is within the view
            if (
                pick[0] < viewport[0][1]
                or pick[0] > viewport[1][1]
                or pick[1] < viewport[0][0]
                or pick[1] > viewport[1][0]
            ):
                continue

            # convert from nm to display pixels
            d = int(diameters[i])
            cx, cy = map_to_view(*pick, image.size(), viewport)
            painter.drawEllipse(int(cx - d / 2), int(cy - d / 2), d, d)
            if annotate_picks:
                painter.drawText(int(cx + d / 2), int(cy + d / 2), labels[i])
    painter.end()
    return image


def _draw_picks_rectangle(
    image: QtGui.QImage,
    viewport: tuple[tuple[float, float], tuple[float, float]],  # nm
    picks: list[tuple],  # picks in nm
    pick_size: float | list[float],  # width(s) in nm
    annotate_picks: bool = False,
    color: QtGui.QColor | None = None,  # default: yellow
    style: OverlayStyle | None = None,
    labels: list[int] | None = None,  # annotations, default: indices
) -> QtGui.QImage:
    """Draw rectangular picks onto the image of rendered
    localizations. See ``draw_picks`` for more details."""
    style = _overlay_style(style, color)
    labels = _pick_labels(picks, labels)
    widths = _per_pick_sizes(picks, pick_size, image, viewport)
    painter = style.painter(image)
    fill = style.fill()
    if fill is not None:
        painter.setBrush(fill)
    for i, pick in enumerate(picks):
        # convert from nm to display pixels
        start_x, start_y = map_to_view(*pick[0], image.size(), viewport)
        end_x, end_y = map_to_view(*pick[1], image.size(), viewport)
        # draw a rectangle
        polygon, most_right = get_rectangle_pick_polygon(
            start_x, start_y, end_x, end_y, widths[i], return_most_right=True
        )
        painter.drawPolygon(polygon)
        if style.center_line:
            # draw a straight line across the pick, over the fill
            painter.drawLine(start_x, start_y, end_x, end_y)
        if annotate_picks:
            painter.drawText(int(most_right[0]), int(most_right[1]), labels[i])
    painter.end()
    return image


def _draw_picks_polygon(
    image: QtGui.QImage,
    viewport: tuple[tuple[float, float], tuple[float, float]],  # nm
    picks: list[tuple],  # picks in nm
    annotate_picks: bool = False,
    color: QtGui.QColor | None = None,  # default: yellow
    style: OverlayStyle | None = None,
    labels: list[int] | None = None,  # annotations, default: indices
) -> QtGui.QImage:
    """Draw polygon picks onto the image of rendered localizations. See
    ``draw_picks`` for more details."""
    style = _overlay_style(style, color)
    labels = _pick_labels(picks, labels)
    painter = style.painter(image)
    fill = style.fill()
    for i, pick in enumerate(picks):
        # only closed polygons are filled; the one being drawn is not
        if fill is not None and len(pick) > 3 and pick[0] == pick[-1]:
            polygon = QtGui.QPolygonF(
                [
                    QtCore.QPointF(*map_to_view(*p, image.size(), viewport))
                    for p in pick
                ]
            )
            path = QtGui.QPainterPath()
            path.addPolygon(polygon)
            painter.fillPath(path, fill)
        oldpoint = []
        for point in pick:
            cx, cy = map_to_view(*point, image.size(), viewport)
            painter.drawEllipse(
                QtCore.QPoint(cx, cy),
                int(POLYGON_POINTER_SIZE / 2),
                int(POLYGON_POINTER_SIZE / 2),
            )
            if oldpoint != []:  # draw the line
                ox, oy = map_to_view(*oldpoint, image.size(), viewport)
                painter.drawLine(cx, cy, ox, oy)
            oldpoint = point

        # annotate picks
        if len(pick) and annotate_picks:
            painter.drawText(
                cx + int(POLYGON_POINTER_SIZE / 2) + 10,
                cy + int(POLYGON_POINTER_SIZE / 2) + 10,
                labels[i],
            )
    painter.end()
    return image


def _draw_picks_square(
    image: QtGui.QImage,
    viewport: tuple[tuple[float, float], tuple[float, float]],  # nm
    picks: list[tuple],  # picks in nm
    pick_size: float | list[float],  # side length(s) in nm
    annotate_picks: bool = False,
    color: QtGui.QColor | None = None,  # default: yellow
    style: OverlayStyle | None = None,
    labels: list[int] | None = None,  # annotations, default: indices
) -> QtGui.QImage:
    """Draw square picks onto the image of rendered localizations."""
    style = _overlay_style(style, color)
    labels = _pick_labels(picks, labels)
    side_lengths = _per_pick_sizes(picks, pick_size, image, viewport)
    painter = style.painter(image)
    fill = style.fill()
    if fill is not None:
        painter.setBrush(fill)
    for i, pick in enumerate(picks):
        # check that the pick is within the view
        if (
            pick[0] < viewport[0][1]
            or pick[0] > viewport[1][1]
            or pick[1] < viewport[0][0]
            or pick[1] > viewport[1][0]
        ):
            continue

        # convert from nm to display pixels
        w = int(side_lengths[i])
        cx, cy = map_to_view(*pick, image.size(), viewport)
        painter.drawRect(int(cx - w / 2), int(cy - w / 2), w, w)

        # annotate picks
        if annotate_picks:
            painter.drawText(
                int(cx + w / 2) + 10, int(cy + w / 2) + 10, labels[i]
            )
    painter.end()
    return image


def _draw_picks_box(
    image: QtGui.QImage,
    viewport: tuple[tuple[float, float], tuple[float, float]],  # nm
    picks: list[tuple],  # picks in nm
    annotate_picks: bool = False,
    color: QtGui.QColor | None = None,  # default: yellow
    style: OverlayStyle | None = None,
    labels: list[int] | None = None,  # annotations, default: indices
) -> QtGui.QImage:
    """Draw box picks onto the image of rendered localizations. See
    ``draw_picks`` for more details."""
    style = _overlay_style(style, color)
    labels = _pick_labels(picks, labels)
    painter = style.painter(image)
    fill = style.fill()
    if fill is not None:
        painter.setBrush(fill)
    for i, pick in enumerate(picks):
        X, Y = lib.get_pick_box_corners(pick)
        # unlike the click-placed shapes, a box can be larger than the
        # view, so cull on intersection rather than on its center
        if (
            max(X) < viewport[0][1]
            or min(X) > viewport[1][1]
            or max(Y) < viewport[0][0]
            or min(Y) > viewport[1][0]
        ):
            continue

        # convert from nm to display pixels
        x0, y0 = map_to_view(min(X), min(Y), image.size(), viewport)
        x1, y1 = map_to_view(max(X), max(Y), image.size(), viewport)
        painter.drawRect(x0, y0, x1 - x0, y1 - y0)

        # annotate picks
        if annotate_picks:
            painter.drawText(x1 + 10, y1 + 10, labels[i])
    painter.end()
    return image


def brush_pick_path(
    pick: list[tuple[float, list[tuple[float, float]]]],
    image_size: QtCore.QSize,
    viewport: tuple[tuple[float, float], tuple[float, float]],  # nm
) -> QtGui.QPainterPath:
    """Return the painted outline of a brush pick in display units.

    Each stroke is swept with a round-capped, round-joined pen of its
    own width - the same region ``lib.check_if_in_brush_stroke`` tests
    against - and the strokes of a pick are united into a single path,
    so that the region can be filled once. Filling stroke by stroke
    would darken every overlap, and the strokes of a merged pick always
    overlap.

    Parameters
    ----------
    pick : list of tuples
        One brush pick, i.e., a list of ``(width, path)`` strokes in
        nm.
    image_size : QSize
        Size of the image the pick is drawn onto.
    viewport : tuple
        Current field of view in nm, ``((y_min, x_min),
        (y_max, x_max))``.

    Returns
    -------
    path : QPainterPath
        The painted region in display coordinates.
    """
    scale = image_size.width() / viewport_width(viewport)
    region = QtGui.QPainterPath()
    for stroke in pick:
        width, X, Y = lib.brush_stroke_arrays(stroke)
        path = QtGui.QPainterPath()
        for j, (x, y) in enumerate(zip(X, Y)):
            cx, cy = map_to_view(x, y, image_size, viewport)
            point = QtCore.QPointF(cx, cy)
            if j == 0:
                path.moveTo(point)
            else:
                path.lineTo(point)
        if len(X) == 1:  # a dot: sweeping a zero-length path
            path.lineTo(path.currentPosition())
        pen = QtGui.QPen(
            QtGui.QColor("black"),
            max(width * scale, 1.0),
            QtCore.Qt.PenStyle.SolidLine,
            QtCore.Qt.PenCapStyle.RoundCap,
            QtCore.Qt.PenJoinStyle.RoundJoin,
        )
        stroker = QtGui.QPainterPathStroker(pen)
        region = region.united(stroker.createStroke(path))
    return region.simplified()


def _draw_picks_brush(
    image: QtGui.QImage,
    viewport: tuple[tuple[float, float], tuple[float, float]],  # nm
    picks: list[tuple],  # picks in nm
    annotate_picks: bool = False,
    color: QtGui.QColor | None = None,  # default: yellow
    style: OverlayStyle | None = None,
    labels: list[int] | None = None,  # annotations, default: indices
) -> QtGui.QImage:
    """Draw brush picks onto the image of rendered localizations, by
    default as a translucent highlight with a solid outline. See
    ``draw_picks`` for more details."""
    style = _overlay_style(style, color)
    labels = _pick_labels(picks, labels)
    fill = style.fill(default_opacity=BRUSH_FILL_ALPHA / 255)
    painter = style.painter(image)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    for i, pick in enumerate(picks):
        if not len(pick):
            continue
        x_min, x_max, y_min, y_max = lib.pick_bounds(pick, "Brush", None)
        # a painted region can be larger than the view, so cull on
        # intersection rather than on a center
        if (
            x_max < viewport[0][1]
            or x_min > viewport[1][1]
            or y_max < viewport[0][0]
            or y_min > viewport[1][0]
        ):
            continue

        region = brush_pick_path(pick, image.size(), viewport)
        if fill is not None:
            painter.fillPath(region, fill)
        painter.drawPath(region)

        # annotate picks just outside the end of the last stroke
        if annotate_picks:
            width, X, Y = lib.brush_stroke_arrays(pick[-1])
            cx, cy = map_to_view(X[-1], Y[-1], image.size(), viewport)
            r = int(width / 2 * image.width() / viewport_width(viewport))
            painter.drawText(cx + r + 10, cy + r + 10, labels[i])
    painter.end()
    return image


@adjust_viewport_decorator
def draw_picks(
    image: QtGui.QImage,
    viewport: tuple[tuple[float, float], tuple[float, float]],  # nm
    pick_shape: (
        Literal["Circle", "Rectangle", "Polygon", "Square", "Box", "Brush"]
        | list[str]
    ),
    picks: list[tuple],  # pick coords in nm
    pick_size: float | list[float | None] | None,  # diameter in nm
    point_picks: bool = False,
    annotate_picks: bool = False,
    color: QtGui.QColor | None = None,  # default: yellow
    style: OverlayStyle | None = None,
) -> QtGui.QImage:
    """Draw all selected picks onto the image (QImage) of rendered
    localizations.

    Parameters
    ----------
    image : QImage
        Image containing rendered localizations.
    viewport : tuple
        Current field of view in nm, ``((y_min, x_min),
        (y_max, x_max))``.
    pick_shape : {"Circle", "Rectangle", "Polygon", "Square", "Box", \
            "Brush"} or list of str
        Shape of the picks to be drawn, or the shape of each pick (see
        ``lib.pick_shapes_and_sizes``).
    picks : list of tuples
        List of picks, where each pick is a tuple specifying the pick
        coordinates. Note: this must match the format of the given pick
        shape.
    pick_size : float, list of float or None
        Size of the picks in nm, or the size of each pick. For "Circle",
        this is the diameter; for "Rectangle", this is the width; for
        "Square", this is the side length. This parameter is ignored for
        "Polygon", "Box" and "Brush" picks, which carry their own
        extent.
    point_picks : bool, optional
        If True, draw circular picks as points instead of circles.
        Default is False.
    annotate_picks : bool, optional
        If True, annotate each pick with its index in the picks list.
        Default is False.
    color : QtGui.QColor, optional
        Color of the picks; overrides the color of ``style``. Default is
        yellow.
    style : OverlayStyle, optional
        Line style, width, opacity, fill and label size of the picks.
        By default, picks are drawn with solid 1-pixel lines and only
        brush picks are filled.

    Returns
    -------
    image : QImage
        Image with the drawn picks.

    Raises
    ------
    ValueError
        If ``pick_shape`` is not recognized.
    """
    image = image.copy()
    if isinstance(pick_shape, str):
        if pick_shape not in lib.PICK_SHAPES:
            raise ValueError(f"Unknown pick shape: {pick_shape}")
        return _draw_picks_of_shape(
            image,
            viewport,
            pick_shape,
            picks,
            pick_size,
            None,
            point_picks,
            annotate_picks,
            color,
            style,
        )
    if len(pick_shape) != len(picks):
        raise ValueError("Give one pick shape, or one shape per pick.")
    sizes = np.broadcast_to(np.asarray(pick_size, dtype=object), len(picks))
    for shape in lib.PICK_SHAPES:
        idx = [i for i, _ in enumerate(pick_shape) if _ == shape]
        if idx:
            image = _draw_picks_of_shape(
                image,
                viewport,
                shape,
                [picks[i] for i in idx],
                [sizes[i] for i in idx],
                idx,
                point_picks,
                annotate_picks,
                color,
                style,
            )
    unknown = set(pick_shape) - set(lib.PICK_SHAPES)
    if unknown:
        raise ValueError(f"Unknown pick shape: {unknown.pop()}")
    return image


def _draw_picks_of_shape(
    image: QtGui.QImage,
    viewport: tuple[tuple[float, float], tuple[float, float]],  # nm
    pick_shape: str,
    picks: list[tuple],
    pick_size: float | list[float] | None,
    labels: list[int] | None,
    point_picks: bool,
    annotate_picks: bool,
    color: QtGui.QColor | None,
    style: OverlayStyle | None,
) -> QtGui.QImage:
    """Draw picks of one shape onto ``image`` (in place), annotated with
    ``labels`` (default: their indices). See ``draw_picks``."""
    kwargs = dict(
        viewport=viewport,
        picks=picks,
        annotate_picks=annotate_picks,
        color=color,
        style=style,
        labels=labels,
    )
    if pick_shape == "Circle":
        return _draw_picks_circle(
            image, pick_size=pick_size, point_picks=point_picks, **kwargs
        )
    elif pick_shape == "Rectangle":
        return _draw_picks_rectangle(image, pick_size=pick_size, **kwargs)
    elif pick_shape == "Polygon":
        return _draw_picks_polygon(image, **kwargs)
    elif pick_shape == "Square":
        return _draw_picks_square(image, pick_size=pick_size, **kwargs)
    elif pick_shape == "Box":
        return _draw_picks_box(image, **kwargs)
    return _draw_picks_brush(image, **kwargs)


@adjust_viewport_decorator
def draw_points(
    image: QtGui.QImage,
    viewport: tuple[tuple[float, float], tuple[float, float]],  # nm
    points: list[tuple],  # points in nm
    color: QtGui.QColor | None = None,  # default: yellow
    mark_width: int = 20,  # width of the drawn crosses in display pixels
    cursor: tuple | None = None,  # live cursor position in nm
    style: OverlayStyle | None = None,
) -> QtGui.QImage:
    """Draw points, lines and distances between them onto image.

    Parameters
    ----------
    image : QImage
        Image containing rendered localizations.
    viewport : tuple
        Current field of view in nm, ``((y_min, x_min),
        (y_max, x_max))``.
    points : list of tuples
        List of points, where each point is a tuple specifying the point
        coordinates in nm.
    color : QtGui.QColor, optional
        Color of the points, lines and text; overrides the color of
        ``style``. Default is yellow.
    mark_width : int, optional
        Width of the drawn crosses in display pixels. Default is 20.
    cursor : tuple or None, optional
        Current cursor position in nm. If given, it is drawn
        as a cross and, when at least one point exists, a line with the
        live distance to the last point is shown. Default is None.
    style : OverlayStyle, optional
        Line style, width and opacity of the lines between the points
        and the size of the distance labels (20 pixels by default).
        The crosses are drawn with the same width and opacity, always
        with solid lines. Its fill is ignored.

    Returns
    -------
    image : QImage
        Image with the drawn points.
    """
    style = _overlay_style(style, color)
    painter = style.painter(image, default_font_size=20)
    line_pen = painter.pen()
    # a dashed cross would lose its center, so crosses stay solid
    cross_pen = QtGui.QPen(line_pen)
    cross_pen.setStyle(QtCore.Qt.PenStyle.SolidLine)

    def draw_cross(x, y):
        """Draw a cross marker centered at display coordinates."""
        painter.setPen(cross_pen)
        painter.drawPoint(x, y)
        painter.drawLine(x, y, int(x + mark_width / 2), y)
        painter.drawLine(x, y, x, int(y + mark_width / 2))
        painter.drawLine(x, y, int(x - mark_width / 2), y)
        painter.drawLine(x, y, x, int(y - mark_width / 2))

    def draw_distance(x1, y1, x2, y2, p1, p2):
        """Draw a line and the distance label between two points."""
        painter.setPen(line_pen)
        painter.drawLine(x1, y1, x2, y2)
        # the distance in nm, truncated to 2 decimal places
        distance = int(np.hypot(p1[0] - p2[0], p1[1] - p2[1]) * 100) / 100
        painter.drawText(
            int((x1 + x2) / 2 + mark_width),
            int((y1 + y2) / 2 + mark_width),
            str(distance) + " nm",
        )

    cx = []
    cy = []
    ox = []  # together with oldpoint used for drawing
    oy = []  # lines between points
    oldpoint = []
    for point in points:
        # convert to display units
        if oldpoint != []:
            ox, oy = map_to_view(*oldpoint, image.size(), viewport=viewport)
        cx, cy = map_to_view(*point, image.size(), viewport=viewport)

        # draw a cross
        draw_cross(cx, cy)

        # draw a line between points and show distance
        if oldpoint != []:
            draw_distance(cx, cy, ox, oy, oldpoint, point)
        oldpoint = point

    # draw the live cursor as a cross and the running distance to the
    # last placed point
    if cursor is not None:
        ccx, ccy = map_to_view(*cursor, image.size(), viewport=viewport)
        draw_cross(ccx, ccy)
        if points:
            lx, ly = map_to_view(*points[-1], image.size(), viewport=viewport)
            draw_distance(ccx, ccy, lx, ly, points[-1], cursor)

    painter.end()
    return image


@adjust_viewport_decorator
def draw_scalebar(
    image: QtGui.QImage,
    viewport: tuple[tuple[float, float], tuple[float, float]],
    scalebar_length_nm: int | float,
    display_length: bool = True,
    color: QtGui.QColor | None = None,  # default: white
    display_height: int = 10,
    margin: tuple[int, int] = (35, 20),
    text_fontsize: int = SCALEBAR_FONT_SIZE,
    *,
    position: str = "bottom right",
    label_position: Literal["above", "below"] = "above",
    units: Literal["nm", "um", "auto"] = "nm",
    font_family: str | None = None,
    bold: bool = False,
    italic: bool = False,
    background_opacity: float = 0.0,
) -> QtGui.QImage:
    """Draw a scalebar into rendered localizations (QImage).

    Parameters
    ----------
    image : QImage
        Image containing rendered localizations.
    viewport : tuple
        Current field of view in nm, ``((y_min, x_min),
        (y_max, x_max))``.
    scalebar_length_nm : int or float
        Scale bar length in nm.
    display_length : bool, optional
        Whether to display scalebar length. Default is True.
    color : QColor, optional
        Color of the scalebar and text. Default is white.
    display_height : int, optional
        Thickness of the scalebar in display pixels. Default is 10.
    margin : tuple of int, optional
        Distances of the scale bar and its length from the nearest
        vertical and horizontal edges of the image in display pixels.
        The first is not used by the centered positions. Default is
        (35, 20).
    text_fontsize : int, optional
        Font size of the displayed length text in display pixels. Only
        used if display_length is True. Default is 20.
    position : str, optional
        Where the scale bar is drawn, one of ``SCALEBAR_POSITIONS``,
        e.g., "top left". Default is "bottom right".
    label_position : {"above", "below"}, optional
        Whether the length is printed above or below the bar. Only used
        if display_length is True. Default is "above".
    units : {"nm", "um", "auto"}, optional
        Unit of the displayed length: nm, µm, or µm from 1 µm on and nm
        below ("auto"). Only used if display_length is True. Default is
        "nm".
    font_family : str, optional
        Font family of the displayed length, e.g., "Arial". If None or
        unknown, the application's default font is used. Default is
        None.
    bold : bool, optional
        Whether the displayed length is bold. Default is False.
    italic : bool, optional
        Whether the displayed length is italic. Default is False.
    background_opacity : float, optional
        Opacity of a box behind the scale bar and its length, from 0
        (no box) to 1. The box is black behind a light and white behind
        a dark scale bar. Default is 0.

    Returns
    -------
    image : QImage
        Image with the drawn scalebar.

    Raises
    ------
    ValueError
        If ``position``, ``label_position`` or ``units`` is unknown.
    """
    painter = QtGui.QPainter(image)
    try:
        _paint_scalebar(
            painter,
            image.width(),
            image.height(),
            viewport,
            scalebar_length_nm,
            display_length=display_length,
            color=color,
            display_height=display_height,
            margin=margin,
            text_fontsize=text_fontsize,
            position=position,
            label_position=label_position,
            units=units,
            font_family=font_family,
            bold=bold,
            italic=italic,
            background_opacity=background_opacity,
        )
    finally:
        painter.end()
    return image


def _format_scalebar_length(
    length_nm: int | float,
    units: Literal["nm", "um", "auto"] = "nm",
) -> str:
    """Text printed next to a scale bar, e.g., ``"500 nm"`` or
    ``"1.5 µm"``.

    Parameters
    ----------
    length_nm : int or float
        Length of the scale bar in nm.
    units : {"nm", "um", "auto"}, optional
        Unit of the text: nm, µm, or µm from 1 µm on and nm below
        ("auto"). Default is "nm".

    Returns
    -------
    text : str
        The length with its unit.
    """
    if units == "um" or (units == "auto" and length_nm >= 1000):
        return f"{round(length_nm / 1000, 3):.10g} µm"
    return f"{round(length_nm, 3):.10g} nm"


def _paint_scalebar(
    painter: QtGui.QPainter,
    width: int,
    height: int,
    viewport: tuple[tuple[float, float], tuple[float, float]],
    scalebar_length_nm: int | float,
    *,
    display_length: bool = True,
    color: QtGui.QColor | None = None,
    display_height: int = 10,
    margin: tuple[int, int] = (35, 20),
    text_fontsize: int = SCALEBAR_FONT_SIZE,
    position: str = "bottom right",
    label_position: Literal["above", "below"] = "above",
    units: Literal["nm", "um", "auto"] = "nm",
    font_family: str | None = None,
    bold: bool = False,
    italic: bool = False,
    background_opacity: float = 0.0,
) -> None:
    """Paint a scale bar with ``painter`` onto a device of ``width`` x
    ``height`` display pixels that shows ``viewport`` (nm), e.g., the
    viewport of a widget. See ``draw_scalebar`` for the parameters; the
    painter's state is restored afterwards."""
    _check_scalebar_options(position, label_position, units)
    if color is None:
        color = QtGui.QColor("white")
    color = QtGui.QColor(color)
    painter.save()
    painter.setPen(QtGui.QPen(QtCore.Qt.PenStyle.NoPen))

    # the viewport's width (nm) spans the device's width (display
    # pixels)
    length_displaypxl = int(
        round(width * scalebar_length_nm / viewport_width(viewport))
    )

    # the length's text and its height, with a small gap to the bar
    text_height = gap = 0
    if display_length:
        text, text_advance, text_height, gap = _set_scalebar_font(
            painter,
            scalebar_length_nm,
            units,
            text_fontsize,
            font_family,
            bold,
            italic,
        )

    # the bar with its text keeps the margins from the nearest edges
    block_height = display_height + text_height + gap
    block_top, x, y = _scalebar_block_position(
        position,
        width,
        height,
        length_displaypxl,
        block_height,
        margin,
        (
            text_height + gap
            if display_length and label_position == "above"
            else 0
        ),
    )

    # the text is centered on the bar, but kept inside the device
    if display_length:
        center = x + length_displaypxl / 2
        center = min(center, width - 2 - text_advance / 2)
        center = max(center, 2 + text_advance / 2)
        text_left = int(round(center - text_advance / 2))
        text_top = (
            y - gap - text_height
            if label_position == "above"
            else y + display_height + gap
        )

    if background_opacity > 0:
        left, right = x, x + length_displaypxl
        if display_length:
            left = min(left, text_left)
            right = max(right, text_left + text_advance)
        _paint_scalebar_background(
            painter,
            color,
            background_opacity,
            (left, block_top, right - left, block_height),
            max(3, round(0.25 * (text_fontsize or display_height))),
        )

    # draw a rectangle
    painter.setBrush(QtGui.QBrush(color))
    painter.drawRect(x, y, length_displaypxl, display_height)

    if display_length:
        painter.setPen(color)
        painter.drawText(
            text_left,
            text_top,
            text_advance,
            text_height,
            QtCore.Qt.AlignmentFlag.AlignHCenter,
            text,
        )
    painter.restore()


def _check_scalebar_options(
    position: str,
    label_position: str,
    units: str,
) -> None:
    """For ``_paint_scalebar``: raise ValueError for an unknown
    position, label position or unit."""
    if position not in SCALEBAR_POSITIONS:
        raise ValueError(
            f"Unknown position {position!r}, use one of "
            f"{', '.join(SCALEBAR_POSITIONS)}."
        )
    if label_position not in SCALEBAR_LABEL_POSITIONS:
        raise ValueError(
            f"Unknown label_position {label_position!r}, use one of "
            f"{', '.join(SCALEBAR_LABEL_POSITIONS)}."
        )
    if units not in SCALEBAR_UNITS:
        raise ValueError(
            f"Unknown units {units!r}, use one of {', '.join(SCALEBAR_UNITS)}."
        )


def _set_scalebar_font(
    painter: QtGui.QPainter,
    scalebar_length_nm: int | float,
    units: Literal["nm", "um", "auto"],
    text_fontsize: int,
    font_family: str | None,
    bold: bool,
    italic: bool,
) -> tuple[str, int, int, int]:
    """For ``_paint_scalebar``: set the painter's font for the length's
    text and return the text, its width and height and the gap
    between it and the bar (display pixels)."""
    font = painter.font()
    if font_family:
        font.setFamily(font_family)
    font.setPixelSize(text_fontsize)
    font.setBold(bold)
    font.setItalic(italic)
    painter.setFont(font)
    text = _format_scalebar_length(scalebar_length_nm, units)
    metrics = QtGui.QFontMetrics(font)
    gap = max(1, round(0.1 * text_fontsize))
    return text, metrics.horizontalAdvance(text), metrics.height(), gap


def _scalebar_block_position(
    position: str,
    width: int,
    height: int,
    length: int,
    block_height: int,
    margin: tuple[int, int],
    text_above: int,
) -> tuple[int, int, int]:
    """For ``_paint_scalebar``: the top of the scale bar with its text
    (``block_height`` high), and the left and top of the bar
    (``length`` long, below ``text_above`` pixels of text), kept
    ``margin`` from the nearest edges of the device."""
    vertical, horizontal = position.split()
    if vertical == "top":
        block_top = margin[1]
    else:
        block_top = height - block_height - margin[1]
    if horizontal == "left":
        x = margin[0]
    elif horizontal == "center":
        x = int(round((width - length) / 2))
    else:
        x = width - length - margin[0]
    return block_top, x, block_top + text_above


def _paint_scalebar_background(
    painter: QtGui.QPainter,
    color: QtGui.QColor,
    opacity: float,
    rect: tuple[int, int, int, int],
    padding: int,
) -> None:
    """For ``_paint_scalebar``: paint a background contrasting with
    ``color`` behind ``rect`` (left, top, width, height), enlarged by
    ``padding``."""
    background = QtGui.QColor("black" if color.lightness() >= 128 else "white")
    background.setAlphaF(min(1.0, float(opacity)))
    left, top, width, height = rect
    painter.setBrush(QtGui.QBrush(background))
    painter.drawRect(
        left - padding,
        top - padding,
        width + 2 * padding,
        height + 2 * padding,
    )


def draw_legend(
    image: QtGui.QImage,
    channel_names: list[str],
    channel_colors: list[tuple[int, int, int]],
    init_pos: tuple[int, int] | None = None,
    dy: int | None = None,
    padding: int = 4,
    text_fontsize: int = LEGEND_FONT_SIZE,
) -> QtGui.QImage:
    """Draw a legend for multichannel data in the top left corner over
    rendered localizations (QImage).

    Parameters
    ----------
    image : QImage
        Image containing rendered localizations.
    channel_names : list of str
        List of channel names to be displayed in the legend.
    channel_colors : list of tuples
        List of RGB tuples corresponding to the colors of the channels.
        Must range between 0 and 255.
    init_pos : tuple of int or None, optional
        Initial position (x, y) of the first channel name in display
        pixels. Default None: (12, 26) for the default font size, y
        growing with larger text.
    dy : int or None, optional
        Space between channel names in display pixels. Default None:
        24 for the default font size, growing with larger text.
    padding : int, optional
        Padding around the text in display pixels. Default is 4.
    text_fontsize : int, optional
        Font size of the channel names in display pixels. Default is 16.

    Returns
    -------
    image : QImage
        Image with the drawn legend.
    """
    assert len(channel_names) == len(channel_colors), (
        "Length of channel_names must match number of channels in dataset."
    )
    n_channels = len(channel_names)
    ratio = text_fontsize / LEGEND_FONT_SIZE
    if init_pos is None:
        init_pos = (12, int(round(26 * ratio)))
    if dy is None:
        dy = int(round(24 * ratio))
    painter = QtGui.QPainter(image)
    # initial positions
    x, y = init_pos
    font = painter.font()
    font.setPixelSize(text_fontsize)
    painter.setFont(font)
    fm = QtGui.QFontMetrics(font)
    for i in range(n_channels):
        text = channel_names[i]
        # draw black background
        text_rect = fm.boundingRect(text)
        bg_rect = QtCore.QRect(
            x - padding,
            y - fm.ascent() - padding,
            text_rect.width() + 2 * padding,
            fm.height() + 2 * padding,
        )
        painter.setPen(QtGui.QPen(QtCore.Qt.PenStyle.NoPen))
        painter.setBrush(QtGui.QBrush(QtCore.Qt.GlobalColor.black))
        painter.drawRect(bg_rect)
        # draw colored text
        color_rgb = channel_colors[i]
        color = QtGui.QColor(color_rgb[0], color_rgb[1], color_rgb[2])
        painter.setPen(QtGui.QPen(color))
        painter.drawText(QtCore.QPoint(x, y), text)
        y += dy
    painter.end()
    return image


def _format_tick(value: float) -> str:
    """Format a color bar tick value with a sensible number of digits.

    Parameters
    ----------
    value : float
        Value of the rendered property at the tick.

    Returns
    -------
    text : str
        Formatted value.
    """
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 1e5 or magnitude < 1e-2:
        return f"{value:.1e}"
    if magnitude >= 100:
        return f"{value:.0f}"
    if magnitude >= 1:
        return f"{value:.1f}"
    return f"{value:.3f}"


def _colorbar_layout(
    colors: list[tuple[float, float, float]] | lib.FloatArray2D,
    min_value: float,
    max_value: float,
    label: str = "",
    vertical: bool = True,
    bar_length: int = 400,
    bar_width: int = 40,
    n_ticks: int = 5,
    color: QtGui.QColor | None = None,  # default: white
    background: QtGui.QColor | None = None,  # default: black
    text_fontsize: int = 20,
    margin: int = 12,
    tick_length: int = 8,
    tick_spacer: int = 4,
    format_tick: Callable[[float], str] | None = None,
) -> dict:
    """Lay out a color bar: its size and everything needed to paint it.

    Shared by ``colorbar_image`` and ``colorbar_svg``, so that the two
    draw the same bar onto their different paint devices.

    Parameters
    ----------
    colors : list of tuples or lib.FloatArray2D
        Colors of the bands, one ``(r, g, b)`` tuple (values between 0
        and 1) per color.
    min_value : float
        Value of the rendered property at the start of the bar.
    max_value : float
        Value of the rendered property at the end of the bar.
    label : str, optional
        Text displayed above the bar. Default is "", i.e., no label.
    vertical : bool, optional
        Whether the bar is drawn vertically (True) or horizontally
        (False). Default is True.
    bar_length : int, optional
        Length of the bar in display pixels. Default is 400.
    bar_width : int, optional
        Thickness of the bar in display pixels. Default is 40.
    n_ticks : int, optional
        Number of annotated positions along the bar. If less than 2, no
        ticks are drawn. Default is 5.
    color : QColor, optional
        Color of the frame, ticks and text. Default is white.
    background : QColor, optional
        Color of the background. Default is black.
    text_fontsize : int, optional
        Font size of the label and tick text in display pixels. Default
        is 20.
    margin : int, optional
        Margin around the drawn elements in display pixels. Default is
        12.
    tick_length : int, optional
        Length of the tick marks in display pixels. Default is 8.
    tick_spacer : int, optional
        Spacing between the tick marks and the tick text in display
        pixels. Default is 4.
    format_tick : callable, optional
        Text of the tick at a value. Default is None, i.e., a sensible
        number of digits (``_format_tick``).

    Returns
    -------
    layout : dict
        Everything ``_paint_colorbar`` needs, including the ``width``
        and ``height`` of the bar in display pixels.
    """
    colors_arr = np.asarray(colors, dtype=np.float32)
    assert colors_arr.ndim == 2 and colors_arr.shape[1] == 3, (
        "colors must hold one (r, g, b) tuple (0 to 1) per color."
    )
    if color is None:
        color = QtGui.QColor("white")
    if background is None:
        background = QtGui.QColor("black")

    font = QtGui.QFont()
    font.setPixelSize(text_fontsize)
    fm = QtGui.QFontMetrics(font)
    text_height = fm.height()

    # ticks as (fraction along the bar, text) pairs
    if n_ticks < 2 or max_value <= min_value:
        ticks = []
        text_width = 0
    else:
        values = np.linspace(min_value, max_value, n_ticks)
        ticks = [
            (
                (value - min_value) / (max_value - min_value),
                (format_tick or _format_tick)(value),
            )
            for value in values
        ]
        text_width = max(fm.horizontalAdvance(text) for _, text in ticks)
    # space taken by the ticks next to the bar
    tick_extent = tick_length + tick_spacer
    tick_space = (
        tick_extent + (text_width if vertical else text_height) if ticks else 0
    )
    label_height = text_height + margin // 2 if label else 0

    # size and position of the bar; the outermost tick labels stick out
    # beyond the ends of the bar, hence the padding
    if vertical:
        pad = text_height // 2 if ticks else 0
        bar_x = margin
        bar_y = margin + label_height + pad
        width = margin + bar_width + tick_space + margin
        height = bar_y + bar_length + pad + margin
    else:
        pad = text_width // 2 if ticks else 0
        bar_x = margin + pad
        bar_y = margin + label_height
        width = bar_x + bar_length + pad + margin
        height = bar_y + bar_width + tick_space + margin
    if label:  # do not cut off the label
        width = max(width, fm.horizontalAdvance(label) + 2 * margin)

    return {
        "colors": colors_arr,
        "label": label,
        "vertical": vertical,
        "bar_length": bar_length,
        "bar_width": bar_width,
        "bar_x": bar_x,
        "bar_y": bar_y,
        "width": width,
        "height": height,
        "ticks": ticks,
        "tick_length": tick_length,
        "tick_extent": tick_extent,
        "text_width": text_width,
        "text_height": text_height,
        "font": font,
        "color": color,
        "background": background,
        "margin": margin,
    }


def _paint_colorbar(painter: QtGui.QPainter, layout: dict) -> None:
    """Paint a color bar laid out by ``_colorbar_layout`` onto any paint
    device (an image or an SVG generator).

    Parameters
    ----------
    painter : QPainter
        Painter active on the paint device, sized as the layout says.
    layout : dict
        As returned by ``_colorbar_layout``.
    """
    colors = layout["colors"]
    vertical = layout["vertical"]
    bar_x, bar_y = layout["bar_x"], layout["bar_y"]
    bar_length, bar_width = layout["bar_length"], layout["bar_width"]
    color = layout["color"]
    text_width, text_height = layout["text_width"], layout["text_height"]

    painter.setFont(layout["font"])
    painter.fillRect(
        0, 0, layout["width"], layout["height"], layout["background"]
    )

    # color bands; integer edges, so that neighboring bands neither
    # overlap nor leave gaps
    n_colors = len(colors)
    edges = np.round(np.linspace(0, bar_length, n_colors + 1)).astype(int)
    painter.setPen(QtGui.QPen(QtCore.Qt.PenStyle.NoPen))
    for i in range(n_colors):
        rgb = colors[i]
        painter.setBrush(
            QtGui.QBrush(
                QtGui.QColor(
                    int(round(255 * rgb[0])),
                    int(round(255 * rgb[1])),
                    int(round(255 * rgb[2])),
                )
            )
        )
        thickness = int(edges[i + 1] - edges[i])
        if vertical:  # the first color is at the bottom
            y = bar_y + bar_length - int(edges[i + 1])
            painter.drawRect(bar_x, y, bar_width, thickness)
        else:
            x = bar_x + int(edges[i])
            painter.drawRect(x, bar_y, thickness, bar_width)

    # frame, ticks and text
    painter.setBrush(QtGui.QBrush(QtCore.Qt.BrushStyle.NoBrush))
    painter.setPen(QtGui.QPen(color))
    if vertical:
        painter.drawRect(bar_x, bar_y, bar_width, bar_length)
    else:
        painter.drawRect(bar_x, bar_y, bar_length, bar_width)
    for fraction, text in layout["ticks"]:
        if vertical:
            y = int(round(bar_y + (1 - fraction) * bar_length))
            painter.drawLine(
                bar_x + bar_width,
                y,
                bar_x + bar_width + layout["tick_length"],
                y,
            )
            text_rect = QtCore.QRect(
                bar_x + bar_width + layout["tick_extent"],
                y - text_height // 2,
                text_width,
                text_height,
            )
            alignment = (
                QtCore.Qt.AlignmentFlag.AlignLeft
                | QtCore.Qt.AlignmentFlag.AlignVCenter
            )
        else:
            x = int(round(bar_x + fraction * bar_length))
            painter.drawLine(
                x,
                bar_y + bar_width,
                x,
                bar_y + bar_width + layout["tick_length"],
            )
            text_rect = QtCore.QRect(
                x - text_width // 2,
                bar_y + bar_width + layout["tick_extent"],
                text_width,
                text_height,
            )
            alignment = (
                QtCore.Qt.AlignmentFlag.AlignHCenter
                | QtCore.Qt.AlignmentFlag.AlignTop
            )
        painter.drawText(text_rect, alignment, text)
    if layout["label"]:
        margin = layout["margin"]
        painter.drawText(
            QtCore.QRect(
                margin, margin, layout["width"] - 2 * margin, text_height
            ),
            QtCore.Qt.AlignmentFlag.AlignHCenter
            | QtCore.Qt.AlignmentFlag.AlignTop,
            layout["label"],
        )


def colorbar_image(
    colors: list[tuple[float, float, float]] | lib.FloatArray2D,
    min_value: float,
    max_value: float,
    label: str = "",
    vertical: bool = True,
    bar_length: int = 400,
    bar_width: int = 40,
    n_ticks: int = 5,
    color: QtGui.QColor | None = None,  # default: white
    background: QtGui.QColor | None = None,  # default: black
    text_fontsize: int = 20,
    margin: int = 12,
    tick_length: int = 8,
    tick_spacer: int = 4,
) -> QtGui.QImage:
    """Draw a standalone color bar (LUT) of a rendered property.

    One band is drawn per color, i.e., the bar shows the discretized
    colors that localizations are rendered with when rendering by
    property (see ``get_colors_from_colormap`` and
    ``split_locs_by_property``), not the continuous colormap. The bar is
    annotated with the property values at ``n_ticks`` evenly spaced
    positions; the two ends of the bar correspond to `min_value` and
    `max_value`. The first color is drawn at the bottom (vertical bar)
    or at the left (horizontal bar).

    Meant to be saved next to an exported image, e.g., to annotate z
    color-coding in a figure. See ``colorbar_svg`` for the same bar as a
    vector graphic and ``save_colorbar`` to write either.

    Parameters
    ----------
    colors : list of tuples or lib.FloatArray2D
        Colors of the bands, one ``(r, g, b)`` tuple (values between 0
        and 1) per color, as used for rendering, see
        ``get_colors_from_colormap``.
    min_value : float
        Value of the rendered property at the start of the bar.
    max_value : float
        Value of the rendered property at the end of the bar.
    label : str, optional
        Text displayed above the bar, e.g., 'z (nm)'. Default is "",
        i.e., no label.
    vertical : bool, optional
        Whether the bar is drawn vertically (True) or horizontally
        (False). Default is True.
    bar_length : int, optional
        Length of the bar in display pixels. Default is 400.
    bar_width : int, optional
        Thickness of the bar in display pixels. Default is 40.
    n_ticks : int, optional
        Number of annotated positions along the bar. If less than 2, no
        ticks are drawn. Default is 5.
    color : QColor, optional
        Color of the frame, ticks and text. Default is white.
    background : QColor, optional
        Color of the background. Default is black. Pass a fully
        transparent QColor for a transparent background.
    text_fontsize : int, optional
        Font size of the label and tick text in display pixels. Default
        is 20.
    margin : int, optional
        Margin around the drawn elements in display pixels. Default is
        12.
    tick_length : int, optional
        Length of the tick marks in display pixels. Default is 8.
    tick_spacer : int, optional
        Spacing between the tick marks and the tick text in display
        pixels. Default is 4.

    Returns
    -------
    image : QImage
        Image with the drawn color bar.
    """
    layout = _colorbar_layout(
        colors=colors,
        min_value=min_value,
        max_value=max_value,
        label=label,
        vertical=vertical,
        bar_length=bar_length,
        bar_width=bar_width,
        n_ticks=n_ticks,
        color=color,
        background=background,
        text_fontsize=text_fontsize,
        margin=margin,
        tick_length=tick_length,
        tick_spacer=tick_spacer,
    )
    image = QtGui.QImage(
        layout["width"], layout["height"], QtGui.QImage.Format.Format_ARGB32
    )
    image.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(image)
    _paint_colorbar(painter, layout)
    painter.end()
    return image


def colorbar_svg(path: str, **kwargs) -> None:
    """Write a color bar (LUT) of a rendered property to an SVG file.

    Unlike ``export_qimage_to_svg``, which embeds a rendered image, this
    draws the bar itself into the SVG: the bands, the frame, the ticks
    and the text stay vector objects that can be scaled and edited in
    figure software.

    Parameters
    ----------
    path : str
        Where to write the SVG.
    **kwargs
        The color bar to draw, see ``colorbar_image``.
    """
    layout = _colorbar_layout(**kwargs)
    generator = QtSvg.QSvgGenerator()
    generator.setFileName(path)
    generator.setSize(QtCore.QSize(layout["width"], layout["height"]))
    generator.setViewBox(QtCore.QRect(0, 0, layout["width"], layout["height"]))
    generator.setTitle(layout["label"] or "Color bar")
    generator.setDescription(f"Color bar generated by Picasso v{__version__}")
    painter = QtGui.QPainter(generator)
    _paint_colorbar(painter, layout)
    painter.end()


def save_colorbar(path: str, **kwargs) -> None:
    """Save a color bar (LUT) of a rendered property, in the format
    given by the extension of `path`.

    ``.svg`` gives a vector graphic (``colorbar_svg``), every other
    extension an image written by Qt (``colorbar_image``).

    Parameters
    ----------
    path : str
        Where to write the color bar; its extension selects the format.
    **kwargs
        The color bar to draw, see ``colorbar_image``.
    """
    if path.lower().endswith(".svg"):
        colorbar_svg(path, **kwargs)
    else:
        colorbar_image(**kwargs).save(path)


@adjust_viewport_decorator
def draw_minimap(
    image: QtGui.QImage,
    viewport: tuple[tuple[float, float], tuple[float, float]],  # nm
    max_viewport_size: tuple[float, float],  # (height, width) in nm
    color_main: QtGui.QColor | None = None,  # default: yellow
    color_frame: QtGui.QColor | None = None,  # default: white
    length_minimap: int = 100,
    margin: tuple[int, int] = (20, 20),
) -> QtGui.QImage:
    """Draw a minimap showing the position of current viewport.

    Parameters
    ----------
    image : QImage
        Image containing rendered localizations.
    viewport : tuple
        Current field of view in nm, ``((y_min, x_min),
        (y_max, x_max))``.
    max_viewport_size : tuple
        Maximum viewport size in nm, i.e., the whole field of view
        ``(height, width)``, see ``lib.field_of_view``.
    color_main, color_frame : QColor, optional
        Colors of the viewport and the minimap frame. Default is yellow
        and white, respectively.
    length_minimap : int, optional
        Length of the minimap in pixels. Default is 100.
    margin : tuple of int, optional
        Margins from the right and top edges in display pixels.
        Default is (20, 20).

    Returns
    -------
    image : QImage
        Image with the drawn minimap.
    """
    if color_main is None:
        color_main = QtGui.QColor("yellow")
    if color_frame is None:
        color_frame = QtGui.QColor("white")
    movie_height, movie_width = max_viewport_size
    height_minimap = int(movie_height / movie_width * length_minimap)
    # draw in the upper right corner, overview rectangle
    x = image.width() - length_minimap - margin[0]
    y = margin[1]
    painter = QtGui.QPainter(image)
    painter.setPen(color_frame)
    painter.drawRect(x, y, length_minimap, height_minimap)
    painter.setPen(color_main)
    length = int(viewport_width(viewport) / movie_width * length_minimap)
    length = max(5, length)
    height = int(viewport_height(viewport) / movie_height * height_minimap)
    height = max(5, height)
    x_vp = int(viewport[0][1] / movie_width * length_minimap)
    y_vp = int(viewport[0][0] / movie_height * height_minimap)
    painter.drawRect(x + x_vp, y + y_vp, length, height)
    return image


def draw_rotation(
    image: QtGui.QImage,
    ang: tuple[float, float, float] | Rotation,
    axis_length: int = 30,
    axis_center: tuple[int, int] = (50, -50),  # bottom left
    *,
    y_up: bool = False,
) -> QtGui.QImage:
    """Draw rotation axes icon on the image.

    Parameters
    ----------
    image : QImage
        Image containing rendered localizations.
    ang : tuple of float or scipy.spatial.transform.Rotation
        Rotation of the localizations; either a scipy Rotation or a
        tuple of 3 rotation angles around the x, y and z axes in
        radians (legacy Euler convention, see ``rotation_matrix``).
    axis_length : int, optional
        Length of the rotation axes in display pixels. Default is 30.
    axis_center : tuple of int, optional
        Position of the rotation axes icon in display pixels, with
        origin in the top left corner. Negative values indicated
        counting from the bottom right corner. Default is (50, -50).
    y_up : bool, optional
        True if the image shows the y axis pointing up (as SPINNA's
        structure preview does) instead of down (as Render does).
        Default is False.

    Returns
    -------
    image : QImage
        Image with the drawn rotation axes icon.
    """
    painter = QtGui.QPainter(image)
    x = (
        axis_center[0]
        if axis_center[0] >= 0
        else image.width() + axis_center[0]
    )
    y = (
        axis_center[1]
        if axis_center[1] >= 0
        else image.height() + axis_center[1]
    )
    center = QtCore.QPoint(x, y)

    # set the ends of the x line
    xx = axis_length
    xy = 0
    xz = 0

    # set the ends of the y line
    yx = 0
    yy = axis_length
    yz = 0

    # set the ends of the z line
    zx = 0
    zy = 0
    zz = axis_length

    # rotate these points
    coordinates = [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]]
    R = to_rotation(ang)
    coordinates = R.apply(coordinates)
    if y_up:  # the image's y axis points up, the painter's down
        coordinates[:, 1] *= -1
    coordinates = coordinates.astype(int)
    (xx, xy, xz) = coordinates[0]
    (yx, yy, yz) = coordinates[1]
    (zx, zy, zz) = coordinates[2]

    # translate the x and y coordinates of the end points towards
    # bottom right edge of the window
    xx += x
    xy += y
    yx += x
    yy += y
    zx += x
    zy += y

    # set the points at the ends of the lines
    point_x = QtCore.QPoint(xx, xy)
    point_y = QtCore.QPoint(yx, yy)
    point_z = QtCore.QPoint(zx, zy)
    line_x = QtCore.QLine(center, point_x)
    line_y = QtCore.QLine(center, point_y)
    line_z = QtCore.QLine(center, point_z)
    painter.setPen(QtGui.QPen(QtGui.QColor.fromRgbF(1, 0, 0, 1)))
    painter.drawLine(line_x)
    painter.setPen(QtGui.QPen(QtGui.QColor.fromRgbF(0, 1, 1, 1)))
    painter.drawLine(line_y)
    painter.setPen(QtGui.QPen(QtGui.QColor.fromRgbF(0, 1, 0, 1)))
    painter.drawLine(line_z)
    return image


def draw_rotation_angles(
    image: QtGui.QImage,
    ang: tuple[float, float, float],
    color: QtGui.QColor | None = None,  # default: white
    text_fontsize: int = ROTATION_ANGLES_FONT_SIZE,
) -> QtGui.QImage:
    """Draw rotation angles (numbers in degrees) on the image.

    Parameters
    ----------
    image : QImage
        Image containing rendered localizations.
    ang : tuple of float
        Rotation angles (or rotation-vector components) around x, y,
        and z axes in radians, used only for the displayed text.
    color : QColor, optional
        Color of the text. Default is white.
    text_fontsize : int, optional
        Pixel size of the text. Default ``ROTATION_ANGLES_FONT_SIZE``.

    Returns
    -------
    image : QImage
        Image with the drawn rotation angles.
    """
    if color is None:
        color = QtGui.QColor("white")
    angx, angy, angz = [int(np.round(_ * 180 / np.pi, 0)) for _ in ang]
    text = f"{angx} {angy} {angz}"
    painter = QtGui.QPainter(image)
    font = painter.font()
    font.setPixelSize(text_fontsize)
    painter.setFont(font)
    width = painter.fontMetrics().horizontalAdvance(text)
    x = image.width() - width - 10
    y = image.height() - 20
    painter.setPen(color)
    painter.drawText(QtCore.QPoint(x, y), text)
    painter.end()
    return image


def rgb_to_qimage(
    image: lib.IntArray3D, return_bgra: bool = False
) -> QtGui.QImage | tuple[QtGui.QImage, lib.IntArray3D]:
    """Convert a numpy array of shape (height, width, 3) with integer
    values between 0 and 255 to a QImage.

    Parameters
    ----------
    image : IntArray3D
        RGB image as a numpy array of shape (height, width, 3) with
        integer values between 0 and 255.
    return_bgra : bool, optional
        If True, return the BGRA numpy array instead of a QImage.
        Default is False.

    Returns
    -------
    qimage : QImage
        The converted QImage.
    bgra : IntArray3D
        The BGRA numpy array. Only returned if return_bgra is True.
    """
    bgra = np.zeros((*image.shape[:2], 4), dtype=np.uint8)
    bgra[:, :, 0] = image[:, :, 2]  # R -> B
    bgra[:, :, 1] = image[:, :, 1]  # G -> G
    bgra[:, :, 2] = image[:, :, 0]  # B -> R
    bgra[:, :, 3] = 255  # A -> 255 (opaque)
    Y, X = image.shape[:2]
    qimage = QtGui.QImage(bgra.data, X, Y, QtGui.QImage.Format.Format_RGB32)
    qimage = qimage.copy()  # make a deep copy to own the data DO NOT DELETE
    if return_bgra:
        return qimage, bgra
    return qimage


def optimal_scalebar_length(
    width_nm: int | float,
    *,
    fraction: float = 1 / 8,
) -> int:
    """Calculate the optimal scale bar length in nm based on the width
    of the field of view.

    Parameters
    ----------
    width_nm : int or float
        Width of the field of view (viewport) in nm.
    fraction : float, optional
        Approximate length relative to the width, before rounding to a
        round number. Default is 1/8.

    Returns
    -------
    scalebar : int
        Suggested scale bar length in nm.
    """
    optimal_scalebar = width_nm * fraction
    # approximate to the nearest thousands, hundreds, tens or ones
    if optimal_scalebar > 10_000:
        scalebar = 10_000
    elif optimal_scalebar > 1_000:
        scalebar = int(1_000 * round(optimal_scalebar / 1_000))
    elif optimal_scalebar > 100:
        scalebar = int(100 * round(optimal_scalebar / 100))
    elif optimal_scalebar > 10:
        scalebar = int(10 * round(optimal_scalebar / 10))
    else:
        scalebar = int(round(optimal_scalebar))
    return scalebar
