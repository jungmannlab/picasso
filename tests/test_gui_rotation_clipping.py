"""Clipping in the 3D view of Picasso: Render (``Display settings >
Clipping`` of the rotation window).

The 3D view shows only the localizations within a box along the data
axes (z as in the main window) and within a slab perpendicular to the
viewing direction, and honors the main window's ``View > Slice``.
Clipping changes only what is rendered, never the localizations. The
slab is applied by ``render.render_scene`` (``depth_range``), so that
animations turn it with the camera.

:author: Rafal Kowalewski, 2026
:copyright: Copyright (c) 2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import pytest
import yaml
from PyQt6 import QtWidgets
from scipy.spatial.transform import Rotation

from picasso import lib, render
from picasso.gui import render as gui_render

WIDTH = HEIGHT = 32.0  # camera pixels
PIXELSIZE = 130.0
WIDTH_NM = WIDTH * PIXELSIZE
HEIGHT_NM = HEIGHT * PIXELSIZE
FULL_VIEWPORT = ((0.0, 0.0), (HEIGHT_NM, WIDTH_NM))
N_LOCS = 4000
Z_OFFSET = 500.0  # nm, so that the main window's z differs from the 3D one


def _locs(n: int = N_LOCS, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "frame": rng.integers(0, 1000, size=n).astype(np.int32),
            "x": rng.uniform(0.0, WIDTH_NM, size=n),
            "y": rng.uniform(0.0, HEIGHT_NM, size=n),
            "z": Z_OFFSET + rng.uniform(-300.0, 300.0, size=n),
            "lpx": np.full(n, 13.0),
            "lpy": np.full(n, 13.0),
            "lpz": np.full(n, 26.0),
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


@pytest.fixture
def window(qt_offscreen, tmp_path, monkeypatch):
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        staticmethod(lambda *a, **k: None),
    )
    window = gui_render.Window(plugins_loaded=True)
    window.view.add(
        str(tmp_path / "locs.hdf5"), _locs(), _info(), render_=False
    )
    window.view.viewport = [(0.0, 0.0), (HEIGHT_NM, WIDTH_NM)]
    window.view.resize(128, 128)
    window.open_3d_view()  # the field of view: every localization
    yield window
    window.window_rot.view_rot.stop_render_worker()
    window.view.stop_render_worker()


def _shown(view_rot) -> np.ndarray:
    """The localizations (main window's coordinates) the next render
    of the 3D view draws, without the slab."""
    request = view_rot._build_render_request()
    locs = request["locs"]
    indices = request["indices"]
    if indices is not None:
        locs = locs.iloc[indices]
    xyz = locs[["x", "y", "z"]].to_numpy(dtype=float)
    xyz[:, 2] += view_rot._z_shift + view_rot._pan_z
    return xyz


# --- render_scene's depth_range ---------------------------------------


def _points() -> pd.DataFrame:
    """Localizations on a line through the field's center: along z at
    the center (x, y), and along y at z = 0."""
    cx, cy = WIDTH_NM / 2, HEIGHT_NM / 2
    z = np.linspace(-400.0, 400.0, 9)
    along_z = pd.DataFrame({"x": cx, "y": cy, "z": z})
    along_y = pd.DataFrame({"x": cx, "y": cy + z, "z": 0.0})
    locs = pd.concat([along_z, along_y], ignore_index=True)
    locs["lpx"] = locs["lpy"] = 10.0
    locs["lpz"] = 20.0
    locs["frame"] = np.arange(len(locs), dtype=np.int32)
    return locs


def _n_rendered(locs, **kwargs) -> int:
    return render.render_scene(
        locs, _info(), disp_px_size=50.0, viewport=FULL_VIEWPORT, **kwargs
    )[1]


def test_depth_range_keeps_a_slab_facing_the_viewer():
    locs = _points()
    # unrotated, the depth is z (positive toward the viewer)
    assert _n_rendered(locs, ang=Rotation.identity()) == 18
    n = _n_rendered(locs, ang=Rotation.identity(), depth_range=(-150, 250))
    # z from -100 to 200 on the z line, the whole y line (z = 0)
    assert n == 4 + 9
    # turned by 90 degrees about x, the y line points at the viewer
    tilted = Rotation.from_euler("x", 90, degrees=True)
    depth = tilted.as_matrix()[2] @ np.array([0.0, 1.0, 0.0])
    assert abs(depth) == pytest.approx(1.0)
    n = _n_rendered(locs, ang=tilted, depth_range=(-150, 250))
    assert n == 4 + 9
    # without a rotation the slab does not apply
    assert _n_rendered(locs, depth_range=(-150, 250)) == 18


def test_depth_range_is_measured_from_the_origin():
    locs = _points()
    cx, cy = WIDTH_NM / 2, HEIGHT_NM / 2
    n = _n_rendered(
        locs,
        ang=Rotation.identity(),
        depth_range=(-50, 50),
        depth_origin=(cx, cy, 300.0),
    )
    assert n == 1  # z = 300 only
    # combined with a row selection: the selection is narrowed
    n = _n_rendered(
        locs,
        ang=Rotation.identity(),
        indices=np.arange(9),
        depth_range=(-150, 250),
    )
    assert n == 4
    # several channels, one selection each
    renders = render.render_scene(
        [locs, locs],
        [_info(), _info()],
        disp_px_size=50.0,
        viewport=FULL_VIEWPORT,
        ang=Rotation.identity(),
        indices=[np.arange(9), None],
        depth_range=(-150, 250),
    )
    assert renders[1] == 4 + 13


def test_animation_turns_the_slab_and_records_it(tmp_path):
    out_path = tmp_path / "anim.mp4"
    calls = []
    original = render.animation.render_scene

    def recording(*args, **kwargs):
        calls.append((kwargs["depth_range"], kwargs["depth_origin"]))
        return original(*args, **kwargs)

    render.animation.render_scene = recording
    try:
        render.build_animation(
            str(out_path),
            _points(),
            _info(),
            positions=[
                (Rotation.identity(), FULL_VIEWPORT),
                (Rotation.from_rotvec([0.5, 0.0, 0.0]), FULL_VIEWPORT),
            ],
            durations=[1.0],
            disp_px_size=PIXELSIZE,
            image_size=(64, 64),
            fps=2,
            depth_range=(-100.0, 100.0),
            depth_origin=(1.0, 2.0, 3.0),
        )
    finally:
        render.animation.render_scene = original
    assert calls and all(
        call == ((-100.0, 100.0), (1.0, 2.0, 3.0)) for call in calls
    )
    with open(out_path.with_suffix(".yaml")) as f:
        settings = yaml.safe_load(f)
    assert settings["Depth range (nm)"] == [-100.0, 100.0]
    assert settings["Depth origin (nm)"] == [1.0, 2.0, 3.0]


# --- the 3D view ------------------------------------------------------


def test_ranges_span_the_loaded_localizations(window):
    view_rot = window.window_rot.view_rot
    clipping = window.window_rot.display_settings_dlg.clipping
    locs = window.view.locs[0]
    for axis in "xyz":
        low, high = clipping.axes[axis].extent()
        assert low == pytest.approx(locs[axis].min())
        assert high == pytest.approx(locs[axis].max())
        assert clipping.axes[axis].is_full()
    # the slab reaches every corner of the bounding box
    lower, upper = view_rot._grid_bounds
    half = np.linalg.norm(np.asarray(upper) - np.asarray(lower)) / 2
    assert clipping.depth.extent() == pytest.approx((-half, half))
    assert clipping.box() == {}
    assert clipping.depth_range() is None
    # nothing clipped: no row selection, no slab
    request = view_rot._build_render_request()
    assert request["indices"] is None
    assert "depth_range" not in request
    assert len(_shown(view_rot)) == N_LOCS


def test_box_clips_in_the_main_windows_coordinates(window):
    view_rot = window.window_rot.view_rot
    clipping = window.window_rot.display_settings_dlg.clipping
    # z as in the main window, although the 3D view centers it
    assert view_rot._z_shift == pytest.approx(Z_OFFSET, abs=20)
    clipping.axes["z"].high_box.setValue(Z_OFFSET)
    clipping.axes["x"].low_box.setValue(WIDTH_NM / 2)
    assert set(clipping.box()) == {"x", "z"}
    assert clipping.summary() == "x, z"
    shown = _shown(view_rot)
    locs = window.view.locs[0]
    expected = (locs["x"] >= WIDTH_NM / 2) & (locs["z"] <= Z_OFFSET)
    assert len(shown) == expected.sum()
    assert shown[:, 0].min() >= WIDTH_NM / 2
    assert shown[:, 2].max() <= Z_OFFSET + 1e-6
    # the localizations are not changed
    assert len(view_rot.locs[0]) == N_LOCS
    assert len(window.view.locs[0]) == N_LOCS
    # rendering works with the selection
    view_rot.update_scene()
    clipping.reset()
    assert clipping.box() == {}
    assert clipping.summary() == ""
    assert len(_shown(view_rot)) == N_LOCS


def test_dragging_renders_a_preview(window, monkeypatch):
    view_rot = window.window_rot.view_rot
    clipping = window.window_rot.display_settings_dlg.clipping
    calls = []
    monkeypatch.setattr(
        view_rot, "update_scene", lambda **kwargs: calls.append(kwargs)
    )
    slider = clipping.axes["y"].slider
    low, high = slider.values()
    monkeypatch.setattr(slider, "isSliderDown", lambda: True)
    slider.setValues(low + 100, high)
    assert calls == [{"interactive": True}]
    monkeypatch.setattr(slider, "isSliderDown", lambda: False)
    clipping.axes["y"].high_box.setValue(high - 100)
    assert calls[-1] == {"interactive": False}
    assert clipping.axes["y"].values() == pytest.approx(
        (low + 100, high - 100), abs=0.05
    )


def test_moved_ends_stay_when_reloading(window):
    view_rot = window.window_rot.view_rot
    clipping = window.window_rot.display_settings_dlg.clipping
    z = clipping.axes["z"]
    z.low_box.setValue(Z_OFFSET - 100)
    # fewer localizations: the untouched ends follow, the moved one stays
    window.view.locs[0] = window.view.locs[0].iloc[: N_LOCS // 2]
    view_rot.load_locs()
    locs = window.view.locs[0]
    low, high = z.values()
    assert low == pytest.approx(Z_OFFSET - 100, abs=0.05)
    assert high == pytest.approx(locs["z"].max())
    assert clipping.axes["x"].values() == pytest.approx(
        (locs["x"].min(), locs["x"].max())
    )


def test_depth_slab_goes_to_the_renderer(window):
    view_rot = window.window_rot.view_rot
    clipping = window.window_rot.display_settings_dlg.clipping
    clipping.depth.low_box.setValue(-50.0)
    clipping.depth.high_box.setValue(80.0)
    request = view_rot._build_render_request()
    assert request["depth_range"] == pytest.approx((-50.0, 80.0))
    # the center of the loaded box, in the frame shifted by the pan
    origin = np.array(view_rot.depth_origin())
    np.testing.assert_allclose(request["depth_origin"], origin)
    view_rot._pan_z = 30.0
    request = view_rot._build_render_request()
    np.testing.assert_allclose(
        request["depth_origin"], origin - [0.0, 0.0, 30.0]
    )
    view_rot._pan_z = 0.0
    # unrotated, the slab keeps the z range around the center
    _, n, *_ = render.render_scene(**request)
    z = view_rot.locs[0]["z"].to_numpy()
    expected = ((z - origin[2] >= -50) & (z - origin[2] <= 80)).sum()
    assert n == expected
    view_rot.update_scene()


def test_main_window_slice_is_honored(window, monkeypatch):
    view_rot = window.window_rot.view_rot
    clipping = window.window_rot.display_settings_dlg.clipping
    slicer = window.slicer_dialog
    slicer.initialize()  # slices z over its whole range: nothing hidden
    assert slicer.slice_check.isChecked()
    assert len(_shown(view_rot)) == N_LOCS
    assert clipping.slice_note.isHidden()
    calls = []
    monkeypatch.setattr(
        view_rot,
        "update_scene",
        lambda **kwargs: calls.append(kwargs),
    )
    slicer.min_box.setValue(Z_OFFSET - 100)
    slicer.max_box.setValue(Z_OFFSET + 50)
    assert calls  # the open 3D view follows the slicer
    monkeypatch.undo()
    locs = window.view.locs[0]
    expected = slicer.in_range(locs["z"]).sum()
    shown = _shown(view_rot)
    assert len(shown) == expected
    assert shown[:, 2].min() >= Z_OFFSET - 100 - 1e-6
    assert shown[:, 2].max() < Z_OFFSET + 50
    assert not clipping.slice_note.isHidden()
    assert "View > Slice" in clipping.slice_note.text()
    # combined with the box
    clipping.axes["x"].high_box.setValue(WIDTH_NM / 2)
    expected = (slicer.in_range(locs["z"]) & (locs["x"] <= WIDTH_NM / 2)).sum()
    assert len(_shown(view_rot)) == expected
    # switched off, only the box clips
    slicer.slice_check.setChecked(False)
    assert len(_shown(view_rot)) == (locs["x"] <= WIDTH_NM / 2).sum()
    assert clipping.slice_note.isHidden()


def test_animation_gets_the_clipped_localizations(window, monkeypatch):
    view_rot = window.window_rot.view_rot
    window_rot = window.window_rot
    clipping = window_rot.display_settings_dlg.clipping
    clipping.axes["y"].high_box.setValue(HEIGHT_NM / 2)
    clipping.depth.high_box.setValue(100.0)
    dialog = window_rot.animation_dialog
    dialog.add_position()
    view_rot.apply_rotation(np.array([0.3, 0.0, 0.0]))
    dialog.add_position()
    captured = {}
    monkeypatch.setattr(
        dialog,
        "_start_build",
        lambda path, locs, infos, kwargs, n: captured.update(
            locs=locs, kwargs=kwargs
        ),
    )
    out = os.path.join(os.path.dirname(view_rot.paths[0]), "anim.mp4")
    monkeypatch.setattr(
        lib, "get_save_filename_ext_dialog", lambda *a, **k: (out, ".mp4")
    )
    dialog.build_animation()
    locs = captured["locs"]
    y = window.view.locs[0]["y"]
    assert len(locs) == (y <= HEIGHT_NM / 2).sum()
    assert captured["kwargs"]["depth_range"] == pytest.approx(
        (clipping.depth.extent()[0], 100.0)
    )


def test_dragging_with_the_render_worker(window, qapp, monkeypatch):
    """Regression: a drag preview of a clipped single channel failed in
    ``subsample_request``, which took the channel's index array for one
    array per channel."""
    from picasso.gui.render_worker import subsample_request

    view_rot = window.window_rot.view_rot
    clipping = window.window_rot.display_settings_dlg.clipping
    clipping.axes["z"].high_box.setValue(Z_OFFSET)
    request = view_rot._build_render_request()
    n_clipped = len(request["indices"])
    assert subsample_request(request, lambda population: 100)
    assert isinstance(request["indices"], np.ndarray)
    assert 0 < len(request["indices"]) < n_clipped
    render.render_scene(**request)
    # the real path: a preview on the worker thread, then the full render
    monkeypatch.setattr(view_rot, "async_rendering", True)
    monkeypatch.setattr(
        view_rot, "_interaction_subsample_target", lambda population=0: 100
    )
    view_rot.image = None
    slider = clipping.axes["x"].slider
    low, high = slider.values()
    monkeypatch.setattr(slider, "isSliderDown", lambda: True)
    slider.setValues(low + 200, high)
    start = time.monotonic()
    while view_rot.image is None:  # adopted once the refine render lands
        qapp.processEvents()
        time.sleep(0.005)
        assert time.monotonic() - start < 15, "no render arrived"
