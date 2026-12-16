"""Tests for picasso.vectorfit_aberrations, the estimation of field-dependent
aberrations for the VectorFit fit.

The logic of the estimation (spot selection, initial values, the
symmetry bookkeeping of the global update, the likelihood derivatives) and
its wiring into ``localize``, the command line and the GUI are tested
without VectorFit. The tests that evaluate the model need VectorFit
bindings with ``Fitter.evaluate`` (vectorfit-py 0.6.0) and are skipped
without them.

:author: Thomas Bonte, 2026
"""

from __future__ import annotations

import argparse
import types

import numpy as np
import pandas as pd
import pytest

from picasso import localize, vectorfit
from picasso import vectorfit_aberrations as va


def _estimation_supported() -> bool:
    if not vectorfit.VECTORFIT_AVAILABLE:
        return False
    try:
        va.check_supported()
    except ImportError:
        return False
    return True


requires_evaluate = pytest.mark.skipif(
    not _estimation_supported(),
    reason="needs vectorfit-py >= 0.6.0",
)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class TestParameters:
    def test_estimation_is_off_by_default(self):
        parameters = vectorfit.parameters_with_defaults(None)
        assert parameters["Estimate aberrations"] is False
        assert parameters["Aberration estimation spots"] == va.N_SPOTS

    def test_estimation_settings_pass(self):
        parameters = vectorfit.parameters_with_defaults(
            {
                "Estimate aberrations": True,
                "Aberration estimation spots": 500.0,
            }
        )
        assert parameters["Estimate aberrations"] is True
        assert parameters["Aberration estimation spots"] == 500
        assert isinstance(parameters["Aberration estimation spots"], int)

    def test_schedule_defaults(self):
        parameters = vectorfit.parameters_with_defaults(None)
        assert parameters["Aberration estimation max total iterations"] == (
            va.MAX_TOTAL_ITERATIONS
        )
        assert parameters["Aberration estimation total tolerance"] == (
            va.TOLERANCE_TOTAL
        )
        assert parameters["Aberration estimation max global iterations"] == (
            va.MAX_GLOBAL_ITERATIONS
        )

    @pytest.mark.parametrize(
        "key",
        [
            "Aberration estimation max total iterations",
            "Aberration estimation max global iterations",
        ],
    )
    @pytest.mark.parametrize("value", [0, 2.5, True, "10"])
    def test_iterations_must_be_positive_integers(self, key, value):
        with pytest.raises(ValueError, match=key):
            vectorfit.parameters_with_defaults({key: value})

    @pytest.mark.parametrize("value", [0, -1e-6, 1, True, "1e-6"])
    def test_total_tolerance_must_be_in_0_1(self, value):
        key = "Aberration estimation total tolerance"
        with pytest.raises(ValueError, match=key):
            vectorfit.parameters_with_defaults({key: value})

    def test_schedule_values_pass(self):
        parameters = vectorfit.parameters_with_defaults(
            {
                "Aberration estimation max total iterations": 15.0,
                "Aberration estimation total tolerance": 1e-5,
                "Aberration estimation max global iterations": 10,
            }
        )
        assert parameters["Aberration estimation max total iterations"] == 15
        assert isinstance(
            parameters["Aberration estimation max total iterations"], int
        )
        assert parameters["Aberration estimation total tolerance"] == 1e-5

    def test_3d_estimation_needs_no_aberration(self):
        parameters = vectorfit.parameters_with_defaults(
            {"Fit model": "3D", "Estimate aberrations": True}
        )
        assert parameters["Fit model"] == "3D"
        with pytest.raises(ValueError, match="estimate the aberrations"):
            vectorfit.parameters_with_defaults({"Fit model": "3D"})

    @pytest.mark.parametrize("value", [1, "yes", None])
    def test_estimate_must_be_a_boolean(self, value):
        with pytest.raises(ValueError, match="Estimate aberrations"):
            vectorfit.parameters_with_defaults({"Estimate aberrations": value})

    @pytest.mark.parametrize("value", [10, 49, 100.5, True])
    def test_too_few_or_fractional_spots_are_rejected(self, value):
        with pytest.raises(ValueError, match="Aberration estimation spots"):
            vectorfit.parameters_with_defaults(
                {"Aberration estimation spots": value}
            )

    def test_one_label_per_legendre_coefficient(self):
        assert len(vectorfit.LEGENDRE_LABELS) == vectorfit._N_LEGENDRE
        assert len(set(vectorfit.LEGENDRE_LABELS)) == vectorfit._N_LEGENDRE
        # the primary aberrations are the constant coefficients
        for key, index in vectorfit._PRIMARY_ABERRATIONS.items():
            assert vectorfit.LEGENDRE_LABELS[index] == key


# ---------------------------------------------------------------------------
# NAT bookkeeping
# ---------------------------------------------------------------------------


class TestNatConstants:
    def test_symmetry_flips_the_even_aberrations(self):
        """Defocus, astigmatism and spherical aberration flip with z;
        coma does not (``params.symmetryvector``)."""
        expected = np.ones(va.N_GAMMAS)
        expected[[0, 1, 2, 3, 4, 5, 6, 7, 8, 12]] = -1
        np.testing.assert_array_equal(va.SYMMETRY, expected)

    def test_multiplex_factors(self):
        """Sum of the squared NAT weights (``params.multiplex_factors``)."""
        np.testing.assert_allclose(
            va.MULTIPLEX, [1, 1, 1, 2, 1, 1, 2, 2, 1.4, 1, 1, 2, 1]
        )

    def test_defocus_is_not_fitted(self):
        np.testing.assert_array_equal(va.FITTED_GAMMAS, np.arange(4, 13))

    def test_system_aberration_in_mlambda(self):
        gammas = np.zeros(va.N_GAMMAS)
        gammas[4] = 68.0
        assert va.system_aberration(gammas, 680.0) == pytest.approx(100.0)
        gammas[3] = 68.0  # multiplex factor 2
        assert va.system_aberration(gammas, 680.0) == pytest.approx(
            100.0 * np.sqrt(3)
        )


def test_vertical_astigmatism_stays_positive():
    """As VectorFit (``params.idx_pos = 5``)."""
    assert va.REFERENCE == (4, 1.0)


class TestInitialGammas:
    @pytest.mark.parametrize(
        "is_3d, level",
        [
            (True, va.INITIAL_ASTIGMATISM_3D),
            (False, va.INITIAL_ASTIGMATISM_2D),
        ],
    )
    def test_vertical_astigmatism_and_small_random_rest(self, is_3d, level):
        """``initialvalues_phasor_nat.m``: 150 mlambda (3D) or 50 mlambda
        (2D) of vertical astigmatism, the other fitted gammas random at
        about 1 mlambda, defocus 0."""
        gammas = va.initial_gammas(680.0, is_3d, np.random.default_rng(0))
        assert gammas[4] == pytest.approx(level * 680.0 * 1e-3)
        np.testing.assert_array_equal(gammas[:4], 0)
        rest = gammas.copy()
        rest[4] = 0
        assert 0 < va.system_aberration(rest, 680.0) <= va.INITIAL_LEVEL
        assert np.all(rest[5:] != 0)

    def test_reproducible_with_a_seed(self):
        np.testing.assert_array_equal(
            va.initial_gammas(680.0, False, np.random.default_rng(3)),
            va.initial_gammas(680.0, False, np.random.default_rng(3)),
        )


class TestSelectSpots:
    def test_all_spots_when_not_more(self):
        roi = np.ones((2, 30))
        np.testing.assert_array_equal(
            va.select_spots(roi, (64, 64), 30, np.random.default_rng(0)),
            np.arange(30),
        )

    def test_count_and_uniqueness(self):
        rng = np.random.default_rng(0)
        roi = rng.uniform(1, 512, (2, 5000))
        indices = va.select_spots(roi, (512, 512), 1000, rng)
        assert len(indices) == 1000
        assert len(np.unique(indices)) == 1000
        assert np.all(np.diff(indices) > 0)

    def test_spread_over_the_field_of_view(self):
        """A crowded corner does not dominate the selection: every cell of
        the 10 x 10 grid gets its share."""
        rng = np.random.default_rng(0)
        uniform = rng.uniform(1, 1000, (2, 2000))
        crowded = rng.uniform(1, 100, (2, 20000))  # one cell
        roi = np.concatenate([uniform, crowded], axis=1)
        indices = va.select_spots(roi, (1000, 1000), 1000, rng)

        def per_cell(points):
            cells = np.clip(np.ceil(points / 100), 1, 10) - 1
            return np.bincount(
                (cells[0] * 10 + cells[1]).astype(int), minlength=100
            )

        available = per_cell(roi)
        counts = per_cell(roi[:, indices])
        # 10 per cell (all of a cell's spots if fewer), the rest drawn at
        # random (mostly from the corner)
        assert np.all(counts >= np.minimum(available, 10))
        assert counts[0] < 0.9 * 1000

    def test_edge_spots_are_in_the_edge_cells(self):
        roi = np.array([[0.0, 1000.0, 500.0] * 40, [0.0, 1000.0, 1.0] * 40])
        indices = va.select_spots(
            roi, (1000, 1000), 100, np.random.default_rng(0)
        )
        assert len(indices) == 100


@pytest.mark.parametrize(
    "n_spots, expected",
    [(1000, 200), (5000, 1000), (2500, 500), (100, 50), (60, 50), (40, 40)],
)
def test_spots_per_global_update(n_spots, expected):
    """A fifth of the estimation spots, as VectorFit's Ncfg = 5 Ncfg_global,
    at least 50 (or all)."""
    assert va.spots_per_global_update(n_spots) == expected


def test_normalized_fov_matches_vectorfit():
    """``((roixy*pixelsize + x)*2 - fov) / longest side of fov``."""
    roi = np.array([[1.0, 64.0], [32.0, 1.0]])
    positions = np.array([[0.0, 0.0], [-50.0, 100.0]])
    fov = va.normalized_fov(roi, positions, 100.0, (64, 128))
    np.testing.assert_allclose(
        fov,
        [
            [(2 * 100 - 6400) / 12800, (2 * (6400 - 50) - 6400) / 12800],
            [2 * 3200 / 12800 - 1, 2 * (100 + 100) / 12800 - 1],
        ],
    )


# ---------------------------------------------------------------------------
# Likelihood and global update
# ---------------------------------------------------------------------------


def test_likelihood_derivatives_match_finite_differences():
    """Gradient exact; the Hessian is the expected (Fisher) one, exact
    where the data equal the model."""
    rng = np.random.default_rng(0)
    basis = rng.uniform(0.5, 2.0, (3, 5, 5, 2))

    def model(p):
        return 10 + np.einsum("nijp,p->nij", basis, p) * 5, basis * 5

    p0 = np.array([1.0, 2.0])
    spots = rng.poisson(model(p0)[0]).astype(float)
    mu, dmu = model(p0)
    ll, grad, hess = va._log_likelihood_derivatives(spots, mu, dmu)
    for k in range(2):
        e = np.zeros(2)
        e[k] = 1e-5
        fd = (
            va._log_likelihood(spots, model(p0 + e)[0])
            - va._log_likelihood(spots, model(p0 - e)[0])
        ) / 2e-5
        np.testing.assert_allclose(grad[:, k], fd, rtol=1e-5)
    # spots == mu: Fisher Hessian equals the true one
    _, _, hess_exact = va._log_likelihood_derivatives(mu, mu, dmu)
    np.testing.assert_allclose(
        hess_exact, -np.einsum("nij,nijp,nijq->npq", 1 / mu, dmu, dmu)
    )
    assert np.all(np.linalg.eigvalsh(hess) < 0)


class _SymmetricModel:
    """A concave log-likelihood with the z-flip symmetry of the PSF: the
    merit of gammas g with the spots' z flipped equals that of
    ``SYMMETRY * g`` without; maximal at ``target`` (unflipped)."""

    def __init__(self, target):
        self.target = np.asarray(target, dtype=np.float64)
        self.calls = []

    def evaluate(self, gammas, flip_z):
        physical = gammas * va.SYMMETRY if flip_z else gammas
        self.calls.append((gammas.copy(), flip_z))
        diff = (physical - self.target)[va.FITTED_GAMMAS]
        merit = 1e4 - np.sum(diff**2)
        gradient = -2 * diff * (va.SYMMETRY[va.FITTED_GAMMAS] if flip_z else 1)
        hessian = -2 * np.eye(len(va.FITTED_GAMMAS))
        return merit, gradient, hessian


class TestGlobalUpdate:
    def test_converges_to_the_optimum(self):
        target = np.zeros(va.N_GAMMAS)
        target[va.FITTED_GAMMAS] = np.linspace(5, 40, 9)
        model = _SymmetricModel(target)
        gammas, damping, flip, iterations = va._global_update(
            model, np.full(va.N_GAMMAS, 1.0), 1e3, (4, 1.0), 1, 40, 1e-14
        )
        np.testing.assert_allclose(
            gammas[va.FITTED_GAMMAS], target[va.FITTED_GAMMAS], atol=1e-3
        )
        assert not flip
        assert damping < 1e3

    def test_crossing_zero_flips_gammas_and_z_together(self):
        """The optimum has the reference gamma negative, so it is reached
        on the mirrored branch: with the even gammas flipped and z
        flipped, which must go together."""
        target = np.zeros(va.N_GAMMAS)
        target[va.FITTED_GAMMAS] = np.linspace(5, 40, 9)
        target[4] = -30.0
        model = _SymmetricModel(target)
        start = np.zeros(va.N_GAMMAS)
        start[4] = 10.0
        gammas, _, flip, _ = va._global_update(
            model, start, 1.0, (4, 1.0), 1, 60, 1e-14
        )
        assert flip
        assert gammas[4] > 0  # the reference keeps its sign
        np.testing.assert_allclose(
            gammas[va.FITTED_GAMMAS],
            (va.SYMMETRY * target)[va.FITTED_GAMMAS],
            atol=1e-3,
        )
        # the returned pair is the optimum
        assert model.evaluate(gammas, flip)[0] == pytest.approx(1e4)

    def test_rejected_flipped_trial_leaves_z_unflipped(self):
        """A trial that flips but is rejected must not flip z (the bug of
        ``global_update.m``): the result stays consistent."""

        class Model(_SymmetricModel):
            def evaluate(self, gammas, flip_z):
                merit, gradient, hessian = super().evaluate(gammas, flip_z)
                if flip_z:
                    merit -= 1e6  # every flipped trial is rejected
                return merit, gradient, hessian

        target = np.zeros(va.N_GAMMAS)
        target[4] = -30.0
        target[9] = 15.0
        model = Model(target)
        start = np.zeros(va.N_GAMMAS)
        start[4] = 10.0
        gammas, _, flip, _ = va._global_update(
            model, start, 1e-3, (4, 1.0), 1, 30, 1e-14
        )
        assert any(call[1] for call in model.calls)  # flips were tried
        assert not flip
        assert gammas[4] > 0
        # the coma improved on the unflipped branch, and the returned pair
        # is the best one accepted
        assert 0 < gammas[9] <= 15.0
        accepted = [
            model.evaluate(g, f)[0] for g, f in model.calls[:-1] if not f
        ]
        assert model.evaluate(gammas, flip)[0] == pytest.approx(max(accepted))

    def test_step_flips_with_the_symmetry(self):
        gammas = np.zeros(va.N_GAMMAS)
        gammas[4] = 1.0
        gammas[9] = 3.0
        gradient = np.zeros(len(va.FITTED_GAMMAS))
        gradient[0] = -4.0  # pushes gamma 4 to -1
        hessian = -2 * np.eye(len(va.FITTED_GAMMAS))
        trial, flip = va._levenberg_marquardt_step(
            gammas, gradient, hessian, 0.0, (4, 1.0)
        )
        assert flip
        assert trial[4] == pytest.approx(1.0)
        assert trial[9] == pytest.approx(3.0)  # coma unchanged


@pytest.mark.parametrize("version", ["0.3.2", "0.5.0"])
def test_check_supported_refuses_old_versions(monkeypatch, version):
    """Up to 0.5.0, VectorFit scales the field coordinates differently."""
    fake = types.SimpleNamespace(__version__=version)
    monkeypatch.setattr(vectorfit, "_import_vectorfit", lambda: fake)
    with pytest.raises(ImportError, match="0.6.0 or newer"):
        va.check_supported()


@pytest.mark.parametrize("version", ["0.6.0", "0.10.1", "1.0"])
def test_check_supported_accepts_newer_versions(monkeypatch, version):
    fake = types.SimpleNamespace(__version__=version)
    monkeypatch.setattr(vectorfit, "_import_vectorfit", lambda: fake)
    va.check_supported()


@pytest.mark.parametrize("model", ["2D", "3D"])
def test_estimation_ignores_the_manual_aberrations(monkeypatch, model):
    """It starts from VectorFit's own initial values, whatever the
    (hidden) manual aberrations, as VectorFit does."""
    started = []
    original = va.initial_gammas

    class Started(Exception):
        pass

    def recording_initial(wavelength, is_3d, rng):
        started.append((original(wavelength, is_3d, rng), is_3d))
        raise Started

    monkeypatch.setattr(va, "check_supported", lambda: None)
    monkeypatch.setattr(
        vectorfit, "_import_vectorfit", lambda: types.SimpleNamespace()
    )
    monkeypatch.setattr(vectorfit, "fit_params", lambda *a, **k: None)
    monkeypatch.setattr(
        vectorfit,
        "_fixed_aberrations",
        lambda *args: (np.full(13, 99.0), np.zeros((6, 3))),
    )
    monkeypatch.setattr(va, "initial_gammas", recording_initial)
    for manual in ({}, {"Vertical astigmatism": -80.0, "Horizontal coma": 30}):
        with pytest.raises(Started):
            va.estimate_aberrations(
                np.zeros((60, 9, 9)),
                np.ones((2, 60)),
                parameters={"Fit model": model, **manual},
                pixelsize=100.0,
                image_shape=(64, 64),
            )
    (first, is_3d), (second, _) = started
    assert is_3d == (model == "3D")
    np.testing.assert_array_equal(first, second)


def test_select_spots_bins_at_most_max_candidates(monkeypatch):
    """Like ``select_spots.m``: only a random subset of the spots is
    sorted into the grid; the rest of the selection comes from all."""
    monkeypatch.setattr(va, "MAX_CANDIDATES", 200)
    rng = np.random.default_rng(0)
    roi = rng.uniform(1, 1000, (2, 5000))
    indices = va.select_spots(roi, (1000, 1000), 1000, rng)
    assert len(np.unique(indices)) == 1000


def test_too_few_spots_are_rejected(monkeypatch):
    monkeypatch.setattr(va, "check_supported", lambda: None)
    monkeypatch.setattr(
        vectorfit, "_import_vectorfit", lambda: types.SimpleNamespace()
    )
    with pytest.raises(ValueError, match="at least 50"):
        va.estimate_aberrations(
            np.zeros((10, 9, 9)),
            np.ones((2, 10)),
            parameters={},
            pixelsize=100.0,
            image_shape=(64, 64),
        )


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


def _identifications(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {
            "frame": np.arange(n),
            "x": rng.integers(5, 60, n).astype(float),
            "y": rng.integers(5, 60, n).astype(float),
            "net_gradient": np.ones(n),
        }
    )


class TestLocalizeWiring:
    def _run(self, monkeypatch, parameters, estimate=None):
        calls = {}
        gammas = np.arange(13.0)

        def fake_estimate(spots, roi, **kwargs):
            calls["estimate"] = (roi, kwargs)
            return estimate or {
                "gammas": gammas,
                "indices": np.arange(60),
                "iterations": 7,
                "converged": True,
            }

        def fake_fit(spots, identifications, **kwargs):
            calls["fit"] = kwargs
            return None  # as if aborted: nothing to convert

        monkeypatch.setattr(va, "estimate_aberrations", fake_estimate)
        monkeypatch.setattr(vectorfit, "fit_spots", fake_fit)
        fit_stats = {}
        identifications = _identifications(80)
        localize._fit2d_vectorfit(
            spots=np.ones((80, 9, 9)),
            identifications=identifications,
            em=False,
            parameters=vectorfit.parameters_with_defaults(parameters),
            pixelsize=110.0,
            image_shape=(64, 64),
            tolerance=1e-6,
            max_iterations=10,
            fit_stats=fit_stats,
        )
        return calls, fit_stats, identifications, gammas

    def test_estimate_is_used_by_the_fit_and_recorded(self, monkeypatch):
        calls, stats, identifications, gammas = self._run(
            monkeypatch,
            {
                "Estimate aberrations": True,
                "Aberration estimation spots": 60,
                "Aberration estimation max total iterations": 15,
                "Aberration estimation total tolerance": 1e-5,
                "Aberration estimation max global iterations": 12,
            },
        )
        roi, kwargs = calls["estimate"]
        np.testing.assert_array_equal(
            roi, vectorfit.box_centers(identifications)
        )
        assert kwargs["n_spots"] == 60
        assert kwargs["image_shape"] == (64, 64)
        # the schedule of the estimation comes from the settings
        assert kwargs["max_total_iterations"] == 15
        assert kwargs["tolerance_total"] == 1e-5
        assert kwargs["max_global_iterations"] == 12
        # the fits of the spots (and the global updates) take the fit's own
        assert kwargs["tolerance"] == 1e-6
        assert kwargs["max_iterations"] == 10
        np.testing.assert_array_equal(calls["fit"]["gammas"], gammas)
        recorded = stats[vectorfit.ESTIMATED_ABERRATIONS_KEY]
        assert list(recorded) == list(vectorfit.LEGENDRE_LABELS)
        assert list(recorded.values()) == list(gammas)
        assert stats["VectorFit aberration estimation spots used"] == 60
        assert stats["VectorFit aberration estimation iterations"] == 7
        assert stats["VectorFit aberration estimation converged"] is True

    def test_no_estimate_by_default(self, monkeypatch):
        calls, stats, _, _ = self._run(monkeypatch, {})
        assert "estimate" not in calls
        assert calls["fit"]["gammas"] is None
        assert stats == {}

    def test_aborted_estimation_stops_before_the_fit(self, monkeypatch):
        monkeypatch.setattr(
            va, "estimate_aberrations", lambda *args, **kwargs: None
        )
        monkeypatch.setattr(
            vectorfit,
            "fit_spots",
            lambda *args, **kwargs: pytest.fail("fitted after an abort"),
        )
        assert (
            localize._fit2d_vectorfit(
                spots=np.ones((80, 9, 9)),
                identifications=_identifications(80),
                em=False,
                parameters=vectorfit.parameters_with_defaults(
                    {"Estimate aberrations": True}
                ),
                pixelsize=110.0,
                image_shape=(64, 64),
            )
            is None
        )

    def test_unsupported_vectorfit_stops_before_cutting(
        self, monkeypatch, movie
    ):
        def unsupported():
            raise ImportError("needs vectorfit-py 0.6.0")

        monkeypatch.setattr(va, "check_supported", unsupported)
        monkeypatch.setattr(
            localize,
            "get_spots",
            lambda *args, **kwargs: pytest.fail("spots were cut"),
        )
        with pytest.raises(ImportError, match="0.6.0"):
            localize.fit(
                movie,
                camera_info={
                    "Baseline": 100,
                    "Sensitivity": 0.45,
                    "Gain": 1,
                    "Pixelsize": 130,
                },
                identifications=_identifications(3),
                box=9,
                fitting_method="vectorfit",
                vectorfit_parameters={"Estimate aberrations": True},
            )

    def test_fit_spots_rejects_malformed_gammas(self, monkeypatch):
        monkeypatch.setattr(
            vectorfit,
            "_fixed_aberrations",
            lambda *args: (np.zeros(13), np.zeros((6, 3))),
        )
        monkeypatch.setattr(vectorfit, "fit_params", lambda *a, **k: None)
        monkeypatch.setattr(
            vectorfit, "_import_vectorfit", lambda: types.SimpleNamespace()
        )
        with pytest.raises(ValueError, match="13 finite"):
            vectorfit.fit_spots(
                np.ones((2, 9, 9)),
                _identifications(2),
                parameters={},
                pixelsize=100.0,
                image_shape=(64, 64),
                gammas=np.zeros(5),
            )


class TestCommandLine:
    def _parse(self, *args):
        from picasso import __main__ as cli

        parser = argparse.ArgumentParser()
        cli._add_vectorfit_args(parser)
        return cli._vectorfit_parameters_from_args(parser.parse_args(args))

    def test_off_by_default(self):
        assert "Estimate aberrations" not in self._parse()

    def test_flags(self):
        parameters = self._parse(
            "--vf-estimate-aberrations",
            "--vf-estimation-spots",
            "400",
            "--vf-estimation-total-iterations",
            "15",
            "--vf-estimation-total-tolerance",
            "1e-5",
            "--vf-estimation-global-iterations",
            "12",
        )
        assert parameters["Estimate aberrations"] is True
        assert parameters["Aberration estimation spots"] == 400
        assert parameters["Aberration estimation max total iterations"] == 15
        assert parameters["Aberration estimation total tolerance"] == 1e-5
        assert parameters["Aberration estimation max global iterations"] == 12
        vectorfit.parameters_with_defaults(parameters)


@pytest.mark.gui
class TestGui:
    @pytest.fixture(autouse=True)
    def _installed(self, monkeypatch):
        monkeypatch.setattr(vectorfit, "VECTORFIT_AVAILABLE", True)

    def _dialog(self):
        from PyQt6 import QtWidgets
        from picasso.gui import localize as localize_gui

        class _StubWindow(QtWidgets.QMainWindow):
            movie = None

            def draw_frame(self):
                pass

        return localize_gui.ParametersDialog(_StubWindow())

    def test_aberrations_drop_down(self, qt_offscreen):
        """First choice: the aberrations; second choice: the number of
        spots of the estimation."""
        from picasso.gui import localize as localize_gui

        dialog = self._dialog()
        try:
            combo = dialog.vectorfit_aberrations
            assert [combo.itemText(i) for i in range(combo.count())] == list(
                localize_gui.ParametersDialog.VECTORFIT_ABERRATION_MODES
            )
            assert combo.currentText() == "Define aberrations manually"

            def shown(widget):
                return not widget.isHidden()

            for key in vectorfit._PRIMARY_ABERRATIONS:
                assert shown(dialog.vectorfit_spinboxes[key])
                assert shown(dialog.vectorfit_labels[key])
            assert not shown(dialog.vectorfit_estimate_spots)
            assert not shown(dialog.vectorfit_estimate_spots_label)
            schedule = (
                dialog.vectorfit_estimate_total_iterations,
                dialog.vectorfit_estimate_total_tolerance,
                dialog.vectorfit_estimate_global_iterations,
                *dialog.vectorfit_estimate_schedule_labels,
            )
            assert not any(shown(w) for w in schedule)

            combo.setCurrentIndex(1)
            assert all(shown(w) for w in schedule)
            for key in vectorfit._PRIMARY_ABERRATIONS:
                assert not shown(dialog.vectorfit_spinboxes[key])
                assert not shown(dialog.vectorfit_labels[key])
            assert shown(dialog.vectorfit_estimate_spots)
            assert shown(dialog.vectorfit_estimate_spots_label)
            # the optics stay
            assert shown(dialog.vectorfit_spinboxes["NA"])
            assert dialog.vectorfit_parameters()["Estimate aberrations"]

            combo.setCurrentIndex(0)
            assert shown(dialog.vectorfit_spinboxes["Vertical astigmatism"])
            assert not shown(dialog.vectorfit_estimate_spots)
            assert not dialog.vectorfit_parameters()["Estimate aberrations"]
        finally:
            dialog.deleteLater()

    def test_round_trip(self, qt_offscreen):
        dialog = self._dialog()
        try:
            dialog.set_vectorfit_parameters(
                {
                    "Estimate aberrations": True,
                    "Aberration estimation spots": 2500,
                    "Vertical astigmatism": 30.0,
                    "Aberration estimation max total iterations": 15,
                    "Aberration estimation total tolerance": 1e-6,
                    "Aberration estimation max global iterations": 10,
                }
            )
            assert dialog.vectorfit_aberrations.currentIndex() == 1
            parameters = dialog.vectorfit_parameters()
            assert parameters["Estimate aberrations"] is True
            assert parameters["Aberration estimation spots"] == 2500
            assert (
                parameters["Aberration estimation max total iterations"] == 15
            )
            assert parameters["Aberration estimation total tolerance"] == 1e-6
            assert (
                parameters["Aberration estimation max global iterations"] == 10
            )
            # the hidden manual aberrations are kept for the first choice
            assert parameters["Vertical astigmatism"] == 30.0
            assert set(parameters) == set(vectorfit.DEFAULT_PARAMETERS)
        finally:
            dialog.deleteLater()

    def test_3d_needs_no_aberration_when_estimating(self, qt_offscreen):
        dialog = self._dialog()
        try:
            item = dialog.vectorfit_model.model().item(
                dialog.vectorfit_model.findText("3D")
            )
            assert not item.isEnabled()  # no manual aberration set
            dialog.vectorfit_aberrations.setCurrentIndex(1)
            assert item.isEnabled()
            dialog.vectorfit_model.setCurrentText("3D")
            assert dialog.vectorfit_parameters()["Fit model"] == "3D"
            # back to manual aberrations without any: 2D again
            dialog.vectorfit_aberrations.setCurrentIndex(0)
            assert dialog.vectorfit_model.currentText() == "2D"
            # a stored 3D estimation comes back as such
            dialog.set_vectorfit_parameters(
                {"Fit model": "3D", "Estimate aberrations": True}
            )
            assert dialog.vectorfit_model.currentText() == "3D"
        finally:
            dialog.deleteLater()


# ---------------------------------------------------------------------------
# With VectorFit
# ---------------------------------------------------------------------------


def _simulate(vectorfit_py, parameters, true, n, box, pixelsize, shape, rng):
    """Spots with the aberrations of the gammas ``true`` at their
    positions, by VectorFit's own model; returns spots, roi and theta."""
    parameters = vectorfit.parameters_with_defaults(parameters)
    common = dict(box=box, pixelsize=pixelsize, image_shape=shape)
    params = vectorfit.fit_params(
        parameters, model="xyz_aberrations", n_threads=4, **common
    )
    params_const = vectorfit.fit_params(
        parameters, model="xyz_constaberrations", **common
    )
    _, orders = vectorfit._fixed_aberrations(
        vectorfit_py, params_const, parameters
    )
    ident = pd.DataFrame(
        {
            "x": rng.integers(box, shape[1] - box, n).astype(float),
            "y": rng.integers(box, shape[0] - box, n).astype(float),
        }
    )
    roi = vectorfit.box_centers(ident)
    theta = np.zeros((n, 5 + len(orders)))
    theta[:, :2] = rng.uniform(-40, 40, (n, 2))
    theta[:, 2] = rng.uniform(-400, 400, n)
    theta[:, 3] = rng.uniform(3000, 5000, n)
    theta[:, 4] = 15.0
    fov = va.normalized_fov(roi, theta[:, :2], pixelsize, shape)
    theta[:, 5:] = va.zernike_jacobian(vectorfit_py, fov, orders) @ true
    fitter = vectorfit_py.Fitter(
        vectorfit_py.doubleArray4D(np.zeros((n, box, box, 1))),
        vectorfit_py.doubleArray2D(roi),
        params,
        "cpu",
    )
    fitter.set_theta(vectorfit_py.doubleArray2D(theta))
    fitter.evaluate()
    mu = np.array(fitter.mu())[..., 0]
    return rng.poisson(mu).astype(np.float32), roi, theta, orders, params


@requires_evaluate
class TestWithVectorFit:
    def test_zernike_derivatives_match_finite_differences(self):
        import vectorfit_py

        rng = np.random.default_rng(0)
        true = np.zeros(13)
        true[[4, 9]] = [60.0, 15.0]
        _, roi, theta, _, params = _simulate(
            vectorfit_py, {}, true, 3, 9, 100.0, (64, 64), rng
        )
        fitter = vectorfit_py.Fitter(
            vectorfit_py.doubleArray4D(np.zeros((3, 9, 9, 1))),
            vectorfit_py.doubleArray2D(roi),
            params,
            "cpu",
        )

        def mu_at(t):
            fitter.set_theta(vectorfit_py.doubleArray2D(t))
            fitter.evaluate()
            return np.array(fitter.mu())

        mu_at(theta)
        dmu = np.array(fitter.dmudtheta())[..., 0, :]
        for k in range(5, theta.shape[1]):
            t1, t2 = theta.copy(), theta.copy()
            t1[:, k] += 1e-3
            t2[:, k] -= 1e-3
            fd = (mu_at(t1) - mu_at(t2))[..., 0] / 2e-3
            np.testing.assert_allclose(
                fd, dmu[..., k], atol=1e-6 * np.abs(dmu[..., k]).max()
            )

    @pytest.mark.parametrize("shape", [(64, 64), (40, 120), (120, 40)])
    def test_field_coordinates_are_those_of_the_fitter(self, shape):
        """The fitter gives each spot the Zernike coefficients of
        ``normalized_fov``, also in a field that is not square."""
        import vectorfit_py

        params = vectorfit.fit_params(
            {"Estimate aberrations": True},
            model="xyz_constaberrations",
            box=9,
            pixelsize=100.0,
            image_shape=shape,
        )
        orders = np.array(params.InitialAberrationOrders, dtype=np.float64)
        # three corners and the center of the frame
        roi = vectorfit.box_centers(
            pd.DataFrame(
                {
                    "x": [0, 0, shape[1] - 1, shape[1] / 2],
                    "y": [0, shape[0] - 1, 0, shape[0] / 2],
                }
            )
        )
        theta = np.zeros((4, 5 + len(orders)))
        theta[:, :2] = [[0, 0], [30, -20], [-40, 10], [5, 5]]
        theta[:, 3:5] = [1000.0, 10.0]
        fov = va.normalized_fov(roi, theta[:, :2], 100.0, shape)
        gammas = np.arange(1.0, 14.0)
        fitter = vectorfit_py.Fitter(
            vectorfit_py.doubleArray4D(np.ones((4, 9, 9, 1))),
            vectorfit_py.doubleArray2D(roi),
            params,
            "cpu",
        )
        fitter.set_theta(vectorfit_py.doubleArray2D(theta))
        fitter.update_zernike_coefficients(
            vectorfit_py.doubleArray1D(gammas),
            vectorfit._aberrations(vectorfit_py, orders),
        )
        np.testing.assert_allclose(
            np.array(fitter.theta())[:, 5:],
            va.zernike_jacobian(vectorfit_py, fov, orders) @ gammas,
            atol=1e-9,
        )

    def test_set_theta_checks_the_shape(self):
        import vectorfit_py

        params = vectorfit.fit_params(
            {}, box=9, pixelsize=100.0, image_shape=(64, 64)
        )
        fitter = vectorfit_py.Fitter(
            vectorfit_py.doubleArray4D(np.ones((2, 9, 9, 1))),
            vectorfit_py.doubleArray2D(np.full((2, 2), 30.0)),
            params,
            "cpu",
        )
        with pytest.raises(Exception, match="shape"):
            fitter.set_theta(vectorfit_py.doubleArray2D(np.zeros((2, 3))))

    def test_theta_params_only_is_laid_out_correctly(self):
        """A column slice of theta: its rows must not be scrambled."""
        import vectorfit_py

        params = vectorfit.fit_params(
            {}, box=9, pixelsize=100.0, image_shape=(64, 64)
        )
        fitter = vectorfit_py.Fitter(
            vectorfit_py.doubleArray4D(np.ones((3, 9, 9, 1))),
            vectorfit_py.doubleArray2D(np.full((2, 3), 30.0)),
            params,
            "cpu",
        )
        theta = np.arange(3 * 10, dtype=np.float64).reshape(3, 10)
        fitter.set_theta(vectorfit_py.doubleArray2D(theta))
        np.testing.assert_array_equal(
            np.array(fitter.theta_params_only()), theta[:, :4]
        )

    @pytest.mark.slow
    @pytest.mark.parametrize("shape", [(512, 512), (300, 900)])
    def test_recovers_field_dependent_aberrations_3d(self, shape):
        import vectorfit_py

        rng = np.random.default_rng(0)
        true = np.zeros(13)
        true[4:] = [70.0, 10.0, 15.0, -10.0, 8.0, 20.0, -15.0, 10.0, -15.0]
        parameters = {"Fit model": "3D", "Estimate aberrations": True}
        spots, roi, *_ = _simulate(
            vectorfit_py, parameters, true, 1500, 11, 100.0, shape, rng
        )
        estimate = va.estimate_aberrations(
            spots,
            roi,
            parameters=parameters,
            pixelsize=100.0,
            image_shape=shape,
            n_spots=600,
            n_threads=8,
        )
        # (the alternation may not meet its tolerance: each global update
        # draws another random subset, so the likelihood keeps jittering)
        np.testing.assert_allclose(
            estimate["gammas"][va.FITTED_GAMMAS],
            true[va.FITTED_GAMMAS],
            atol=2.0,
        )
        np.testing.assert_array_equal(estimate["gammas"][:4], 0)
        # far better than where it started
        assert estimate["log_likelihood"][-1] > estimate["log_likelihood"][0]

    @pytest.mark.slow
    def test_negative_astigmatism_comes_out_mirrored(self):
        """The vertical astigmatism is kept positive: a negative one is
        estimated on the mirrored branch (even aberrations and z flipped
        together), whatever the manual aberrations."""
        import vectorfit_py

        rng = np.random.default_rng(1)
        true = np.zeros(13)
        true[[4, 9, 12]] = [-70.0, 15.0, 10.0]
        parameters = {
            "Fit model": "3D",
            "Estimate aberrations": True,
            "Vertical astigmatism": -40.0,  # ignored
        }
        spots, roi, *_ = _simulate(
            vectorfit_py, parameters, true, 600, 11, 100.0, (256, 256), rng
        )
        estimate = va.estimate_aberrations(
            spots,
            roi,
            parameters=parameters,
            pixelsize=100.0,
            image_shape=(256, 256),
            n_spots=400,
            n_threads=8,
        )
        mirrored = va.SYMMETRY * true
        # astigmatism flipped to positive, coma unchanged
        np.testing.assert_allclose(
            estimate["gammas"][[4, 9]], mirrored[[4, 9]], atol=3.0
        )
        # spherical aberration flipped too; only its sign is tested, as the
        # data constrain its value weakly (with these 400 spots, it can be
        # off by about 15 nm)
        assert np.sign(estimate["gammas"][12]) == np.sign(mirrored[12])

    def test_global_update_takes_the_fit_tolerance(self, monkeypatch):
        """As VectorFit's params.tollim, the tolerance of the fits of the
        spots is also that of the global updates; each uses a fifth of
        the spots (at least 50)."""
        import vectorfit_py

        seen = {}

        class Stop(Exception):
            pass

        def capture(
            model, gammas, damping, reference, min_it, max_it, tol, **kwargs
        ):
            seen.update(n=len(model.spots), max_it=max_it, tol=tol)
            raise Stop

        monkeypatch.setattr(va, "_global_update", capture)
        rng = np.random.default_rng(0)
        spots, roi, *_ = _simulate(
            vectorfit_py, {}, np.zeros(13), 300, 9, 100.0, (128, 128), rng
        )
        with pytest.raises(Stop):
            va.estimate_aberrations(
                spots,
                roi,
                parameters={},
                pixelsize=100.0,
                image_shape=(128, 128),
                n_spots=300,
                tolerance=1e-6,
                max_global_iterations=7,
            )
        assert seen["tol"] == 1e-6
        assert seen["max_it"] == 7
        assert seen["n"] <= 60  # a fifth, outliers removed

    def test_abort(self, tmp_path):
        import vectorfit_py

        rng = np.random.default_rng(0)
        spots, roi, *_ = _simulate(
            vectorfit_py,
            {},
            np.zeros(13),
            60,
            9,
            100.0,
            (64, 64),
            rng,
        )
        plot_path = tmp_path / "aberrations.png"
        assert (
            va.estimate_aberrations(
                spots,
                roi,
                parameters={},
                pixelsize=100.0,
                image_shape=(64, 64),
                abort_callback=lambda: True,
                plot_path=plot_path,
            )
            is None
        )
        assert not plot_path.exists()

    @pytest.mark.parametrize("model", ["2D", "3D"])
    def test_model_zernikes_match_vectorfit(self, model):
        params = vectorfit.fit_params(
            vectorfit.parameters_with_defaults(
                {"Fit model": model, "Estimate aberrations": True}
            ),
            model="xyz_constaberrations",
            box=9,
            pixelsize=100.0,
            image_shape=(64, 64),
            n_threads=1,
        )
        orders = [
            (int(radial), int(azimuthal))
            for radial, azimuthal, _ in params.InitialAberrationOrders
        ]
        assert orders == list(va.MODEL_ZERNIKES)
        assert {(r, a) for r, a, _ in va.PLOTTED_ZERNIKES} == set(
            va.MODEL_ZERNIKES
        ) - {(2, 0)}

    def test_zernike_surfaces(self):
        """In mlambda, over the field of view in um; VectorFit's first
        field coordinate is Picasso's y."""
        gammas = np.zeros(13)
        gammas[4] = 67.0  # constant vertical astigmatism
        gammas[1] = 10.0  # defocus, linear in VectorFit's x
        x, y, surfaces = va.zernike_surfaces(
            gammas,
            wavelength=670.0,
            pixelsize=100.0,
            image_shape=(200, 300),
            grid_size=5,
        )
        assert x.shape == y.shape == (5, 5)
        np.testing.assert_allclose(x[0], np.linspace(0, 30, 5))
        np.testing.assert_allclose(y[:, 0], np.linspace(0, 20, 5))
        np.testing.assert_allclose(surfaces[(2, 2)], 100.0)
        defocus = surfaces[(2, 0)]
        # along y (first axis) only, odd about the center
        np.testing.assert_allclose(defocus, defocus[:, :1].repeat(5, 1))
        np.testing.assert_allclose(defocus[0], -defocus[-1])
        assert defocus[-1, 0] > 0
        for zernike in [(2, -2), (3, -1), (3, 1), (4, 0)]:
            np.testing.assert_array_equal(surfaces[zernike], 0)

    @pytest.mark.parametrize("shape", [(200, 200), (200, 300), (300, 200)])
    def test_zernike_surfaces_match_the_estimation(self, shape):
        """The plot shows at each position the coefficients that the
        estimation uses there, also in a field that is not square."""
        import vectorfit_py

        gammas = np.zeros(13)
        gammas[4:] = [70.0, 10.0, 15.0, -10.0, 8.0, 20.0, -15.0, 10.0, -15.0]
        x, y, surfaces = va.zernike_surfaces(
            gammas,
            wavelength=670.0,
            pixelsize=100.0,
            image_shape=shape,
            grid_size=5,
        )
        # the same points, placed in the field of view as the fit does
        positions = np.stack([y.ravel(), x.ravel()], axis=1) * 1e3  # nm
        fov = va.normalized_fov(
            np.zeros((2, len(positions))), positions, 100.0, shape
        )
        orders = np.array([(n, m, 0.0) for n, m in va.MODEL_ZERNIKES])
        expected = va.zernike_jacobian(vectorfit_py, fov, orders) @ gammas
        expected *= 1e3 / 670.0  # nm to mlambda
        for i, zernike in enumerate(va.MODEL_ZERNIKES):
            np.testing.assert_allclose(
                surfaces[zernike].ravel(), expected[:, i], atol=1e-9
            )

    def test_plot_aberrations(self, tmp_path):
        gammas = np.zeros(13)
        gammas[4:] = [70.0, 10.0, 15.0, -10.0, 8.0, 20.0, -15.0, 10.0, -15.0]
        path = va.plot_aberrations(
            gammas,
            tmp_path / "aberrations.png",
            wavelength=670.0,
            pixelsize=100.0,
            image_shape=(256, 512),
        )
        assert path == str(tmp_path / "aberrations.png")
        with open(path, "rb") as file:
            assert file.read(8) == b"\x89PNG\r\n\x1a\n"

    def test_plot_aberrations_checks_the_gammas(self, tmp_path):
        with pytest.raises(ValueError, match="13 Legendre"):
            va.plot_aberrations(
                np.zeros(5),
                tmp_path / "aberrations.png",
                wavelength=670.0,
                pixelsize=100.0,
                image_shape=(64, 64),
            )

    def test_estimate_saves_the_plot(self, tmp_path, monkeypatch):
        import vectorfit_py

        seen = {}

        def record(gammas, path, **kwargs):
            seen.update(gammas=np.array(gammas), path=path, **kwargs)
            return str(path)

        monkeypatch.setattr(va, "plot_aberrations", record)
        rng = np.random.default_rng(0)
        spots, roi, *_ = _simulate(
            vectorfit_py, {}, np.zeros(13), 60, 9, 100.0, (64, 96), rng
        )
        estimate = va.estimate_aberrations(
            spots,
            roi,
            parameters={"Wavelength": 600.0},
            pixelsize=100.0,
            image_shape=(64, 96),
            max_total_iterations=1,
            plot_path=tmp_path / "aberrations.png",
        )
        np.testing.assert_array_equal(seen["gammas"], estimate["gammas"])
        assert seen["path"] == tmp_path / "aberrations.png"
        assert seen["wavelength"] == 600.0
        assert seen["pixelsize"] == 100.0
        assert seen["image_shape"] == (64, 96)


class TestGuiAberrationPlot:
    """The Localize window saves the figure of the estimated aberrations
    next to the localizations, read from the fit's metadata."""

    @pytest.fixture(autouse=True)
    def _app(self, qt_offscreen):
        """``lib_qt.wait_cursor`` needs the QApplication."""

    @staticmethod
    def _window(extra_info):
        from picasso.gui import localize as localize_gui

        messages = []
        window = types.SimpleNamespace(
            extra_info=extra_info,
            status_bar=types.SimpleNamespace(showMessage=messages.append),
            ABERRATION_PLOT_SETTING=(
                localize_gui.Window.ABERRATION_PLOT_SETTING
            ),
        )
        return localize_gui.Window.save_aberration_plot, window, messages

    @staticmethod
    def _info(estimated=True):
        gammas = np.arange(13, dtype=np.float64)
        fit = {
            "Fit method": "vectorfit",
            "VectorFit Wavelength": 600.0,
            "Pixelsize": 110.0,
        }
        if estimated:
            fit[vectorfit.ESTIMATED_ABERRATIONS_KEY] = dict(
                zip(vectorfit.LEGENDRE_LABELS, gammas)
            )
        return [{"Height": 64, "Width": 96}, fit, {"Step": "Undrift"}]

    @pytest.fixture
    def calls(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            va,
            "plot_aberrations",
            lambda gammas, path, **kwargs: calls.append(
                (list(gammas), path, kwargs)
            ),
        )
        return calls

    def test_saved_by_default(self, calls, tmp_path):
        from picasso import io

        save, window, _ = self._window(self._info())
        save(window, str(tmp_path / "movie_aberrations.png"))
        assert calls == [
            (
                list(range(13)),
                str(tmp_path / "movie_aberrations.png"),
                dict(
                    wavelength=600.0,
                    pixelsize=110.0,
                    image_shape=(64, 96),
                ),
            )
        ]
        # the default is written, so that it shows in the settings file
        settings = io.load_user_settings()
        assert settings["Localize"]["Save aberration plot"] is True

    def test_switched_off_in_the_settings(self, calls, tmp_path):
        from picasso import io

        settings = io.load_user_settings()
        settings["Localize"]["Save aberration plot"] = False
        io.save_user_settings(settings)
        save, window, _ = self._window(self._info())
        save(window, str(tmp_path / "movie_aberrations.png"))
        assert calls == []

    @pytest.mark.parametrize("info", [[], [{"Fit method": "gausslq"}]])
    def test_nothing_without_an_estimate(self, calls, tmp_path, info):
        from picasso import io

        save, window, _ = self._window(info)
        save(window, str(tmp_path / "movie_aberrations.png"))
        assert calls == []
        # nor is the setting written for fits that cannot use it
        assert (
            "Save aberration plot" not in io.load_user_settings()["Localize"]
        )

    def test_failure_is_reported_not_raised(self, monkeypatch, tmp_path):
        def fail(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(va, "plot_aberrations", fail)
        save, window, messages = self._window(self._info())
        save(window, str(tmp_path / "movie_aberrations.png"))
        assert messages == ["Could not save the aberration plot: disk full"]


# ---------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------


class TestGlobalIterations:
    def test_at_least_two(self):
        """The first iteration only evaluates the starting aberrations, as
        in VectorFit's global update: with one, nothing would be fitted."""
        key = "Aberration estimation max global iterations"
        with pytest.raises(ValueError, match="at least 2"):
            vectorfit.parameters_with_defaults({key: 1})
        assert vectorfit.parameters_with_defaults({key: 2})[key] == 2

    @pytest.mark.parametrize("n, moves", [(1, False), (2, True)])
    def test_first_iteration_only_evaluates(self, n, moves):
        target = np.zeros(va.N_GAMMAS)
        target[va.FITTED_GAMMAS] = 10.0
        start = np.zeros(va.N_GAMMAS)
        start[4] = 1.0
        gammas, *_ = va._global_update(
            _SymmetricModel(target), start, 1e-3, (4, 1.0), 1, n, 1e-14
        )
        assert bool(np.any(gammas != start)) is moves

    def test_zero_log_likelihood_does_not_divide_by_zero(self):
        class Zero(_SymmetricModel):
            def evaluate(self, gammas, flip_z):
                _, gradient, hessian = super().evaluate(gammas, flip_z)
                return 0.0, gradient, hessian

        va._global_update(
            Zero(np.zeros(va.N_GAMMAS)),
            np.ones(va.N_GAMMAS),
            1.0,
            (4, 1.0),
            1,
            3,
            1e-10,
        )


class TestApplicableParameters:
    def test_manual_aberrations_without_estimation_settings(self):
        given = vectorfit.applicable_parameters({"Fit model": "2D"})
        for key in vectorfit._PRIMARY_ABERRATIONS:
            assert key in given
        for key in vectorfit._ESTIMATION_KEYS:
            assert key not in given
        assert "Mirror z after fitting" not in given  # 2D
        assert given["Estimate aberrations"] is False

    def test_estimation_without_manual_aberrations(self):
        given = vectorfit.applicable_parameters(
            {"Fit model": "3D", "Estimate aberrations": True}
        )
        for key in vectorfit._PRIMARY_ABERRATIONS:
            assert key not in given
        for key in vectorfit._ESTIMATION_KEYS:
            assert key in given
        assert "Mirror z after fitting" in given

    def test_metadata_records_only_what_applies(self):
        info = localize._fit_localize_info(
            "vectorfit",
            None,
            13,
            None,
            None,
            None,
            None,
            {
                "Fit model": "3D",
                "Estimate aberrations": True,
                "Vertical astigmatism": 80.0,
            },
        )
        assert "VectorFit Vertical astigmatism" not in info
        assert info["VectorFit Aberration estimation spots"] == va.N_SPOTS
        assert info["VectorFit Mirror z after fitting"] is False


def test_too_few_identifications_stop_before_cutting(monkeypatch, movie):
    monkeypatch.setattr(va, "check_supported", lambda: None)
    monkeypatch.setattr(
        localize,
        "get_spots",
        lambda *args, **kwargs: pytest.fail("spots were cut"),
    )
    with pytest.raises(ValueError, match="at least 50 spots"):
        localize.fit(
            movie,
            camera_info={
                "Baseline": 100,
                "Sensitivity": 0.45,
                "Gain": 1,
                "Pixelsize": 130,
            },
            identifications=_identifications(10),
            box=9,
            fitting_method="vectorfit",
            vectorfit_parameters={"Estimate aberrations": True},
        )


class TestPlotEstimatedAberrations:
    """``plot_estimated_aberrations``, shared by the GUI and the command
    line, reads the inputs of the figure from the fit's metadata."""

    @pytest.fixture
    def calls(self, monkeypatch):
        calls = []

        def record(gammas, path, **kwargs):
            calls.append((list(gammas), path, kwargs))
            return str(path)

        monkeypatch.setattr(va, "plot_aberrations", record)
        return calls

    def test_from_the_last_fit(self, calls):
        info = TestGuiAberrationPlot._info()
        assert va.plot_estimated_aberrations(info, "a.png") == "a.png"
        assert calls == [
            (
                list(range(13)),
                "a.png",
                dict(wavelength=600.0, pixelsize=110.0, image_shape=(64, 96)),
            )
        ]

    @pytest.mark.parametrize(
        "info",
        [
            [],
            None,
            [{"Fit method": "gausslq"}],
            TestGuiAberrationPlot._info(estimated=False),
        ],
    )
    def test_none_without_an_estimate(self, calls, info):
        assert va.plot_estimated_aberrations(info, "a.png") is None
        assert calls == []

    def test_a_later_fit_without_estimate_wins(self, calls):
        """Only the last fit's estimate counts, e.g., after a refit."""
        info = TestGuiAberrationPlot._info() + [{"Fit method": "gausslq"}]
        assert va.plot_estimated_aberrations(info, "a.png") is None


class TestCliAberrationPlot:
    def _finish(self, monkeypatch, tmp_path, *flags, info=None):
        from picasso import __main__ as cli
        from picasso import io

        monkeypatch.setattr(io, "save_locs", lambda *args, **kwargs: None)
        written = []
        monkeypatch.setattr(
            va,
            "plot_aberrations",
            lambda gammas, path, **kwargs: written.append(path) or path,
        )
        parser = argparse.ArgumentParser()
        cli._add_vectorfit_args(parser)
        args = parser.parse_args(list(flags))
        args.fit_method = "vectorfit"
        args.suffix = ""
        args.drift = 0
        cli._localize_finish(
            pd.DataFrame({"x": [1.0]}),
            TestGuiAberrationPlot._info() if info is None else info,
            str(tmp_path / "movie.ome.tif"),
            args,
            None,
            None,
            None,
            suffix="_ref",
        )
        return written

    def test_saved_next_to_the_localizations(self, monkeypatch, tmp_path):
        written = self._finish(monkeypatch, tmp_path)
        assert written == [str(tmp_path / "movie.ome_ref_aberrations.png")]

    def test_switched_off(self, monkeypatch, tmp_path):
        assert (
            self._finish(monkeypatch, tmp_path, "--vf-no-aberration-plot")
            == []
        )

    def test_nothing_without_an_estimate(self, monkeypatch, tmp_path):
        info = [{"Fit method": "gausslq"}]
        assert self._finish(monkeypatch, tmp_path, info=info) == []
