"""Picasso: Localize keeps the spots a fit cut (``Window.spots``) for the
next fit of the same identifications, in camera counts, and drops them
when the identifications are replaced or go stale or a movie is loaded.

:author: Rafal Kowalewski, 2026
:copyright: Copyright (c) 2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import pytest

from picasso import localize
from tests.test_gui_localize_calibration import _Messages
from tests.test_gui_localize_dialogs import (  # noqa: F401 (fixtures)
    loaded,
    window,
    _wait,
)


@pytest.fixture
def cuts(monkeypatch):
    """The number of spots each ``_cut_spots`` call cut."""
    calls = []
    cut = localize._cut_spots

    def counting(movie, ids, *args, **kwargs):
        calls.append(len(ids))
        return cut(movie, ids, *args, **kwargs)

    monkeypatch.setattr(localize, "_cut_spots", counting)
    return calls


@pytest.fixture
def fitted(loaded, cuts, monkeypatch):
    _Messages(monkeypatch)
    loaded.identify()
    _wait(loaded)
    loaded.fit()
    _wait(loaded)
    assert loaded.locs is not None
    assert len(cuts) == 1
    assert len(loaded.spots) == len(loaded.identifications)
    return loaded


def _fit(window):
    window.fit()
    _wait(window)
    assert window.locs is not None


def test_a_second_fit_reuses_the_spots(fitted, cuts):
    fitted.parameters_dialog.fit_model.setCurrentIndex(1)
    _fit(fitted)
    assert len(cuts) == 1


def test_changed_identification_parameters_drop_them(fitted):
    dialog = fitted.parameters_dialog
    dialog.box_spinbox.setValue(dialog.box_spinbox.value() + 2)
    assert not fitted.ready_for_fit
    assert fitted.spots is None


def test_new_identifications_drop_them(fitted, cuts):
    fitted.identify()
    _wait(fitted)
    assert fitted.ready_for_fit
    assert fitted.spots is None
    _fit(fitted)
    assert len(cuts) == 2
    assert len(fitted.spots) == len(fitted.identifications)


def test_the_same_identifications_keep_them(fitted):
    fitted.identifications = fitted.identifications
    assert fitted.spots is not None
    fitted.identifications = None
    assert fitted.spots is None


def test_changed_camera_settings_keep_them(fitted, cuts):
    """The kept spots are camera counts; the fit converts them with the
    camera settings of the moment."""
    photons = fitted.locs["photons"].to_numpy()
    dialog = fitted.parameters_dialog
    dialog.sensitivity.setValue(2 * dialog.sensitivity.value())
    _fit(fitted)
    assert len(cuts) == 1
    assert fitted.locs["photons"].to_numpy() == pytest.approx(
        2 * photons, rel=0.05
    )


def test_loading_a_movie_drops_them(fitted):
    fitted._on_load_finished([fitted.movie], [fitted.info], ["movie.raw"])
    assert fitted.spots is None
