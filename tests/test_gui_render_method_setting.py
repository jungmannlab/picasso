"""Tests that Render remembers the render method of the last session."""

from __future__ import annotations

import pytest
import yaml

from picasso import io
from picasso.gui import render as gui_render


def _method(window) -> str | None:
    dialog = window.display_settings_dlg
    return dialog.blur_methods[dialog.blur_buttongroup.checkedButton()]


@pytest.mark.parametrize("method", [None, "gaussian", "quadtree"])
def test_render_method_is_saved_and_restored(qt_offscreen, tmp_path, method):
    window = gui_render.Window(plugins_loaded=True)
    assert _method(window) == "convolve"  # the default of a first session
    dialog = window.display_settings_dlg
    button = next(b for b, m in dialog.blur_methods.items() if m == method)
    button.setChecked(True)
    window.close()

    saved = yaml.safe_load((tmp_path / "settings.yaml").read_text())
    expected = "none" if method is None else method
    assert saved["Render"][gui_render.RENDER_METHOD_KEY] == expected

    window = gui_render.Window(plugins_loaded=True)
    assert _method(window) == method
    window.view.stop_render_worker()


@pytest.mark.parametrize("value", ["no such method", 3, ["gaussian"]])
def test_invalid_saved_render_method_keeps_the_default(qt_offscreen, value):
    io.save_user_settings({"Render": {gui_render.RENDER_METHOD_KEY: value}})
    window = gui_render.Window(plugins_loaded=True)
    assert _method(window) == "convolve"
    window.view.stop_render_worker()
