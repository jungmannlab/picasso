"""The contrast slider below the image of Render (2D and 3D) and
Localize.

Whether it is shown is set by ``contrast_slider`` in the module's
section of the user settings (one setting for both Render windows): off
by default in Render, on in Localize. Render's sliders are
bound to the minimum and maximum density of the Display Settings
dialogs.

:author: Rafal Kowalewski, 2026
:copyright: Copyright (c) 2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from picasso import io, lib_qt
from picasso.gui import localize as gui_localize
from picasso.gui import render as gui_render

WIDTH = HEIGHT = 32.0
PIXELSIZE = 130.0


def _locs(n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "frame": rng.integers(0, 1000, size=n).astype(np.int32),
            "x": rng.uniform(0.0, WIDTH, size=n) * PIXELSIZE,
            "y": rng.uniform(0.0, HEIGHT, size=n) * PIXELSIZE,
            "lpx": np.full(n, 13.0),
            "lpy": np.full(n, 13.0),
            "photons": np.full(n, 1000.0),
        }
    )


def _info() -> list[dict]:
    return [
        {
            "Width": WIDTH,
            "Height": HEIGHT,
            "Frames": 1000,
            "Pixelsize": PIXELSIZE,
        }
    ]


def _set(section: str, value) -> None:
    settings = io.load_user_settings()
    settings[section]["contrast_slider"] = value
    io.save_user_settings(settings)


@pytest.fixture
def render_window(qt_offscreen, tmp_path):
    window = gui_render.Window(plugins_loaded=True)
    window.view.add(
        str(tmp_path / "locs.hdf5"), _locs(), _info(), render_=False
    )
    window.view.viewport = [
        (0.0, 0.0),
        (HEIGHT * PIXELSIZE, WIDTH * PIXELSIZE),
    ]
    window.view.resize(128, 128)
    return window


@pytest.mark.parametrize("section", ["Render", "Localize"])
@pytest.mark.parametrize("default", [True, False])
def test_missing_key_is_written_with_the_default(section, default):
    assert lib_qt.contrast_slider_setting(section, default) is default
    assert io.load_user_settings()[section]["contrast_slider"] is default


def test_invalid_value_falls_back_to_the_default():
    _set("Render", "yes")
    assert lib_qt.contrast_slider_setting("Render", False) is False
    # the user's value is left in the file
    assert io.load_user_settings()["Render"]["contrast_slider"] == "yes"


def test_render_hides_the_slider_by_default(render_window):
    assert render_window.contrast_bar.isHidden()


def test_render_applies_the_setting_once_saved(render_window):
    _set("Render", True)
    render_window.user_settings_dialog.saved.emit()
    assert not render_window.contrast_bar.isHidden()
    _set("Render", False)
    render_window.user_settings_dialog.saved.emit()
    assert render_window.contrast_bar.isHidden()


def test_render_slider_is_bound_to_the_density_boxes(render_window):
    dialog = render_window.display_settings_dlg
    slider = render_window.contrast_slider
    # the re-render may rescale the density (display pixel size), so the
    # slider is compared with the spin boxes, not the value typed
    dialog.maximum.setValue(5.0)
    values = (dialog.minimum.value(), dialog.maximum.value())
    assert slider.values() == pytest.approx(values)
    # dragging writes into the spin boxes; the dialog's slider follows
    low, high = 0.1 * values[1], 0.5 * values[1]
    slider.setValues(low, high)
    values = (dialog.minimum.value(), dialog.maximum.value())
    assert values == pytest.approx((low, high), rel=1e-3)
    assert slider.values() == pytest.approx(values)
    assert dialog.contrast_slider.values() == pytest.approx(values)


@pytest.mark.parametrize("dragged", ["dialog", "bar"])
def test_render_sliders_keep_one_track(render_window, dragged):
    """Dragging either slider moves the other one's handle to the same
    place: the track does not shrink to the dragged value, so the other
    slider can still be dragged back up."""
    render_window.view.async_rendering = False
    render_window.view.update_scene(autoscale=True)
    dialog = render_window.display_settings_dlg
    sliders = {
        "dialog": dialog.contrast_slider,
        "bar": render_window.contrast_slider,
    }
    other = sliders["bar" if dragged == "dialog" else "dialog"]
    top = 4 * float(render_window.view.image.max())
    dialog.maximum.setValue(top)
    for high in (0.5 * top, 0.1 * top):
        sliders[dragged].setValues(0.0, high, moved="high")
        assert dialog.maximum.value() == pytest.approx(high, rel=1e-3)
        for slider in sliders.values():
            assert slider.range() == pytest.approx((0.0, top))
    # the other slider can be dragged back up past the dragged value
    other.setValues(0.0, 0.8 * top, moved="high")
    assert dialog.maximum.value() == pytest.approx(0.8 * top, rel=1e-3)


def test_render_typed_maximum_fits_the_tracks(render_window):
    """A typed maximum sets the track of both sliders, also when it is
    lower than the track was; it never goes below the brightest pixel."""
    render_window.view.async_rendering = False
    render_window.view.update_scene(autoscale=True)
    dialog = render_window.display_settings_dlg
    sliders = (dialog.contrast_slider, render_window.contrast_slider)
    brightest = float(render_window.view.image.max())
    for top in (10 * brightest, 4 * brightest):
        dialog.maximum.setValue(top)
        top = dialog.maximum.value()
        for slider in sliders:
            assert slider.range() == pytest.approx((0.0, top))
    dialog.maximum.setValue(0.5 * brightest)
    for slider in sliders:
        assert slider.range() == pytest.approx((0.0, brightest))


def test_render_double_click_fits_the_tracks(render_window):
    """Double-clicking fits both tracks to the brightest pixel and keeps
    the contrast, although its first click moved a handle."""
    from PyQt6 import QtCore
    from PyQt6.QtTest import QTest

    render_window.view.async_rendering = False
    render_window.view.update_scene(autoscale=True)
    dialog = render_window.display_settings_dlg
    bar = render_window.contrast_slider
    brightest = float(render_window.view.image.max())
    dialog.maximum.setValue(10 * brightest)
    bar.setValues(0.0, 0.5 * brightest, moved="high")
    values = (dialog.minimum.value(), dialog.maximum.value())
    bar.resize(300, 15)
    QTest.mouseDClick(
        bar, QtCore.Qt.MouseButton.LeftButton, pos=QtCore.QPoint(280, 7)
    )
    assert (dialog.minimum.value(), dialog.maximum.value()) == (
        pytest.approx(values)
    )
    for slider in (dialog.contrast_slider, bar):
        assert slider.range() == pytest.approx((0.0, brightest))
    assert "Double-click" in bar.toolTip()


def test_render_slider_follows_silent_updates(render_window):
    render_window.display_settings_dlg.silent_maximum_update(7.0)
    assert render_window.contrast_slider.values()[1] == pytest.approx(7.0)


def test_render_auto_rescales(render_window):
    render_window.display_settings_dlg.maximum.setValue(1e4)
    render_window.view.async_rendering = False
    render_window._autoscale_contrast()
    assert render_window.display_settings_dlg.maximum.value() < 1e4


def test_localize_shows_the_slider_by_default(qt_offscreen):
    window = gui_localize.Window()
    assert not window.contrast_bar.isHidden()
    _set("Localize", False)
    window.user_settings_dialog.saved.emit()
    assert window.contrast_bar.isHidden()


def test_render_bar_follows_the_image_background(render_window):
    # theme colors until something is rendered
    bar = render_window.contrast_bar
    assert bar.styleSheet() == ""
    render_window.view.async_rendering = False
    render_window.view.update_scene(autoscale=True)
    empty = tuple(int(c) for c in render_window.view._color_range[0])
    assert bar.background == empty
    assert "rgb({}, {}, {})".format(*empty) in bar.styleSheet()
    # light text on the dark (magma) background, dark on a white one
    assert "color: rgb(255, 255, 255)" in bar.auto_button.styleSheet()
    render_window.dataset_dialog.wbackground.setChecked(True)
    assert "color: rgb(0, 0, 0)" in bar.auto_button.styleSheet()


@pytest.fixture
def window_3d(qt_offscreen, tmp_path):
    window = gui_render.Window(plugins_loaded=True)
    rng = np.random.default_rng(1)
    locs = _locs().assign(z=rng.uniform(-100.0, 100.0, size=500))
    window.view.add(str(tmp_path / "locs.hdf5"), locs, _info(), render_=False)
    window.view.viewport = [
        (0.0, 0.0),
        (HEIGHT * PIXELSIZE, WIDTH * PIXELSIZE),
    ]
    window.view.resize(128, 128)
    window_rot = window.window_rot
    window_rot.view_rot.async_rendering = False
    window.open_3d_view()
    yield window_rot
    window_rot.view_rot.stop_render_worker()
    window.view.stop_render_worker()


def test_3d_hides_the_slider_by_default(window_3d):
    assert window_3d.contrast_bar.isHidden()


def test_3d_follows_the_render_setting_once_saved(window_3d):
    """One setting, ``contrast_slider`` in ``Render``, shows or hides
    the sliders of both windows."""
    main_window = window_3d.window
    _set("Render", True)
    main_window.user_settings_dialog.saved.emit()
    assert not window_3d.contrast_bar.isHidden()
    assert not main_window.contrast_bar.isHidden()
    _set("Render", False)
    main_window.user_settings_dialog.saved.emit()
    assert window_3d.contrast_bar.isHidden()
    assert main_window.contrast_bar.isHidden()


def test_3d_slider_is_bound_to_the_3d_density_boxes(window_3d):
    dialog = window_3d.display_settings_dlg
    bar = window_3d.contrast_bar.slider
    values = (dialog.minimum.value(), dialog.maximum.value())
    # silent updates (autoscale) move the bar too
    assert bar.values() == pytest.approx(values)
    low, high = 0.1 * values[1], 0.5 * values[1]
    bar.setValues(low, high)
    values = (dialog.minimum.value(), dialog.maximum.value())
    assert values == pytest.approx((low, high), rel=1e-3)
    assert dialog.contrast_slider.values() == pytest.approx(values)
    assert dialog.contrast_slider.range() == pytest.approx(bar.range())


def test_3d_auto_rescales(window_3d):
    dialog = window_3d.display_settings_dlg
    dialog.maximum.setValue(1e4)
    window_3d.contrast_bar.auto_button.click()
    assert dialog.maximum.value() < 1e4


def test_3d_bar_follows_the_image_background(window_3d):
    bar = window_3d.contrast_bar
    empty = tuple(int(c) for c in window_3d.view_rot._color_range[0])
    assert bar.background == empty
    assert "rgb({}, {}, {})".format(*empty) in bar.styleSheet()


@pytest.mark.parametrize("size", [(300, 900), (900, 300)])
def test_3d_bar_keeps_its_height(window_3d, size):
    """All extra height of the window goes to the image, not to the
    bar below it."""
    bar = window_3d.contrast_bar
    bar.setVisible(True)
    window_3d.resize(*size)
    window_3d.show()
    lib_qt.QtWidgets.QApplication.processEvents()
    central = window_3d.centralWidget()
    assert bar.height() == bar.sizeHint().height()
    assert bar.geometry().bottom() == central.height() - 1
    assert window_3d.view_rot.height() == central.height() - bar.height()
