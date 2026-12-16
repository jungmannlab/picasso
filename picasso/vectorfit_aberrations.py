"""
picasso.vectorfit_aberrations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Estimates the field-dependent aberrations of a VectorFit PSF model from
the data itself, as VectorFit's MATLAB pipeline does between segmentation
and localization (``SMLM_pipeline/estimate_aberrations.m``, with
``params.cpp = true``: the local updates by VectorFit's C++ fitter, as in
``NAT_fitting/local_update_cpp.m``). It is a port of that pipeline for
experimental data, with its defaults (``set_parameters_microtubules_3D.m``),
one rep and one init.

The aberrations are described by nodal aberration theory (NAT): the
Zernike coefficient of every primary aberration varies over the field of
view as a sum of products of Legendre polynomials in the normalized field
coordinates. Their 13 coefficients ("gammas", nm, VectorFit's
``NAT_order = 1``; see ``vectorfit.LEGENDRE_LABELS``) are fitted together
with the position, photons and background of a selection of spots, by
alternating between

- a local update: every spot is fitted (x, y, z, photons, background)
  with the aberrations the current gammas give at its position, by
  VectorFit's own fit, on the CPU or the GPU;
- a global update: the gammas are fitted by Levenberg-Marquardt with the
  local parameters fixed, maximizing the summed Poisson log-likelihood of
  a random subset of the spots. Its gradient and Hessian follow from
  VectorFit's derivatives of the PSF w.r.t. the Zernike coefficients
  (``Fitter.evaluate``), chained with the (linear) dependence of the
  Zernike coefficients on the gammas.

z is always fitted during the estimation, also for 2D data, since the
defocus of each spot must not be mistaken for an aberration. The four
defocus/field-curvature gammas are not fitted for that reason.

The PSF is unchanged when the sign of the aberrations of even azimuthal
order (astigmatism, spherical aberration) and of z flip together. That
ambiguity is broken, as in VectorFit, by keeping the constant vertical
astigmatism positive (``REFERENCE``, ``params.idx_pos``), flipping the
others and z of every spot whenever an update crosses zero. The flip
belongs to the trial update and is applied to the spots only once that
update is accepted (``global_update.m``).

The manual aberrations of the VectorFit settings are not used, as in
VectorFit, whose estimation starts from its own initial values (see
:func:`initial_gammas`).

References
----------
Droste, I. et al. "Calibration-free estimation of field-dependent
aberrations for single-molecule localization microscopy across large
fields of view." Optica 12, 1220-1229 (2025).
https://doi.org/10.1364/OPTICA.560721

:author: Thomas Bonte, 2026
"""

from __future__ import annotations

import os
import re
from typing import Callable, Literal

import numpy as np

from . import lib, vectorfit

#: Defaults of the estimation, those of VectorFit's MATLAB pipeline
#: (``set_parameters_microtubules_3D.m``).
#:
#: - N_SPOTS: spots selected (uniformly over the field of view) for the
#:   estimation (``params.Ncfg``);
#: - GLOBAL_FRACTION: fraction of them, drawn at random, that each global
#:   update uses (``params.Ncfg_global``, a fifth of ``params.Ncfg``), at
#:   least MIN_SPOTS_GLOBAL (or all of them, if fewer);
#: - MIN/MAX_TOTAL_ITERATIONS, TOLERANCE_TOTAL: the alternation between
#:   local and global updates stops once the summed log-likelihood
#:   changes by less than TOLERANCE_TOTAL (relative), after at least
#:   MIN_TOTAL_ITERATIONS;
#: - MIN/MAX_GLOBAL_ITERATIONS: the same for the Levenberg-Marquardt
#:   iterations of one global update, whose tolerance is that of the
#:   fits of the spots (``params.tollim`` for both);
#: - LAMBDA_GLOBAL, LAMBDA_FACTOR: initial Levenberg-Marquardt damping of
#:   the global update and its factor;
#: - INITIAL_LEVEL: RMS level of the random initial gammas (mlambda);
#: - INITIAL_ASTIGMATISM_3D: initial vertical astigmatism (mlambda) of a
#:   3D estimation (``params.gammas_init``);
#: - INITIAL_ASTIGMATISM_2D: that of a 2D estimation, which has none in
#:   ``params.gammas_init`` (``initialvalues_phasor_nat.m``): from (almost)
#:   zero the estimation stalls, as the PSF is then symmetric about focus,
#:   so each spot's z takes an arbitrary sign and the spots' pulls on the
#:   astigmatism and spherical aberration cancel;
#: - MAX_CANDIDATES: most spots :func:`select_spots` sorts into the grid
#:   (``Ncfg_max`` of ``select_spots.m``).
N_SPOTS = 1000
GLOBAL_FRACTION = 0.2
MIN_SPOTS_GLOBAL = 50
MIN_TOTAL_ITERATIONS = 5
MAX_TOTAL_ITERATIONS = 20
TOLERANCE_TOTAL = 1e-6
MIN_GLOBAL_ITERATIONS = 1
MAX_GLOBAL_ITERATIONS = 20
LAMBDA_GLOBAL = 1e3
LAMBDA_FACTOR = 10.0
INITIAL_LEVEL = 1.0
INITIAL_ASTIGMATISM_3D = 150.0
INITIAL_ASTIGMATISM_2D = 50.0
MAX_CANDIDATES = 100_000

#: Oldest VectorFit version the estimation works with: the first that
#: scales the field coordinates as :func:`normalized_fov` does. With an
#: older one, the estimate would be wrong in a field that is not square.
MIN_VERSION = (0, 6, 0)

#: Fewest spots an estimation accepts: 9 gammas are fitted.
MIN_SPOTS = 50

#: Number of Legendre (NAT) coefficients, see ``vectorfit.LEGENDRE_LABELS``.
N_GAMMAS = vectorfit._N_LEGENDRE

#: The gammas fitted: all but the four of defocus / field curvature, which
#: the z of each spot absorbs.
FITTED_GAMMAS = np.arange(4, N_GAMMAS)

#: Azimuthal Zernike order of each gamma (of its first NAT term).
_AZIMUTHAL_ORDER = np.array([0, 0, 0, 0, 2, -2, 2, 2, 2, 1, -1, 1, 0])

#: Multiplying the gammas elementwise by this vector, while flipping the
#: z of every spot, leaves every PSF unchanged: the aberrations of even
#: azimuthal order change sign (``params.symmetryvector``).
SYMMETRY = np.where(_AZIMUTHAL_ORDER % 2 == 0, -1.0, 1.0)

#: Sum of the squared NAT weights of each gamma, so that the RMS
#: aberration over a square field of view is ``sqrt(sum(MULTIPLEX *
#: gammas**2))`` (``params.multiplex_factors``).
MULTIPLEX = np.array(
    [1, 1, 1, 2, 1, 1, 2, 2, 1.4, 1, 1, 2, 1], dtype=np.float64
)

#: The gamma whose sign is kept to break the z-flip symmetry (see
#: ``SYMMETRY``), and that sign: the constant vertical astigmatism stays
#: positive (``params.idx_pos``).
REFERENCE = (4, 1.0)

#: The Zernike aberrations (radial order, azimuthal order) of VectorFit's
#: model (``params.aberrations``), whose coefficients the gammas set.
MODEL_ZERNIKES = ((2, -2), (2, 0), (2, 2), (3, -1), (3, 1), (4, 0))

#: The Zernike aberrations :func:`plot_aberrations` shows (radial order,
#: azimuthal order, name): all of the model's but defocus, which the z of
#: each spot absorbs.
PLOTTED_ZERNIKES = (
    (2, -2, "Oblique astigmatism"),
    (2, 2, "Vertical astigmatism"),
    (3, -1, "Vertical coma"),
    (3, 1, "Horizontal coma"),
    (4, 0, "Spherical aberration"),
)

#: Points of the field of view along each axis at which
#: :func:`plot_aberrations` evaluates the aberrations
#: (``get_NAT_inversion.m``).
PLOT_GRID_SIZE = 50


def system_aberration(gammas: np.ndarray, wavelength: float) -> float:
    """RMS aberration over a square field of view (mlambda) of
    ``gammas`` (nm), see ``MULTIPLEX``."""
    gammas = np.asarray(gammas, dtype=np.float64)
    return float(np.sqrt(np.sum(MULTIPLEX * gammas**2)) * 1e3 / wavelength)


def initial_gammas(
    wavelength: float,
    is_3d: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Initial gammas of the estimation (``initialvalues_phasor_nat.m``):
    random fitted gammas scaled to an RMS level of ``INITIAL_LEVEL``
    mlambda, then the vertical astigmatism set to
    ``INITIAL_ASTIGMATISM_3D`` (3D, ``params.gammas_init``) or
    ``INITIAL_ASTIGMATISM_2D`` (2D) mlambda, positive (``REFERENCE``).

    Parameters
    ----------
    wavelength : float
        Emission wavelength (nm).
    is_3d : bool
        Whether the data are 3D (astigmatic).
    rng : np.random.Generator

    Returns
    -------
    gammas : np.ndarray
        13 gammas (nm).
    """
    gammas = np.zeros(N_GAMMAS)
    gammas[FITTED_GAMMAS] = rng.random(len(FITTED_GAMMAS)) - 0.5
    gammas *= INITIAL_LEVEL / system_aberration(gammas, wavelength)
    level = INITIAL_ASTIGMATISM_3D if is_3d else INITIAL_ASTIGMATISM_2D
    index, sign = REFERENCE
    gammas[index] = sign * level * wavelength * 1e-3
    return gammas


def select_spots(
    roi: np.ndarray,
    image_shape: tuple[int, int],
    n_spots: int,
    rng: np.random.Generator,
    grid_size: int = 10,
) -> np.ndarray:
    """Select ``n_spots`` spots spread uniformly over the field of view
    (``select_spots.m``): the field is divided into ``grid_size`` x
    ``grid_size`` cells, an equal number of spots is drawn at random from
    each cell (all of a cell's spots if it has fewer) among a random
    subset of at most ``MAX_CANDIDATES`` spots, and the remaining ones at
    random from all the spots not yet drawn.

    Parameters
    ----------
    roi : np.ndarray
        ``(2, n)`` 1-based box centers, in camera pixels, in the order of
        ``image_shape``.
    image_shape : tuple of int
        Size of the field of view (camera pixels).
    n_spots : int
        Spots to select; all of them if there are not more.
    rng : np.random.Generator
    grid_size : int, optional
        Default 10.

    Returns
    -------
    indices : np.ndarray
        Sorted indices of the selected spots.
    """
    n_total = roi.shape[1]
    if n_spots >= n_total:
        return np.arange(n_total)
    per_cell = n_spots // grid_size**2
    cells = []
    for axis in range(2):
        cell_size = image_shape[axis] / grid_size
        cell = np.ceil(roi[axis] / cell_size).astype(np.int64)
        cells.append(np.clip(cell, 1, grid_size) - 1)
    cell_index = cells[0] * grid_size + cells[1]
    selected = []
    if per_cell > 0:
        # the candidates, in random order
        order = rng.permutation(n_total)[:MAX_CANDIDATES]
        # first per_cell candidates of each cell
        sorted_cells = cell_index[order]
        by_cell = np.argsort(sorted_cells, kind="stable")
        sorted_cells = sorted_cells[by_cell]
        starts = np.searchsorted(sorted_cells, sorted_cells, side="left")
        rank = np.arange(len(order)) - starts
        selected = order[by_cell[rank < per_cell]]
    remaining = np.setdiff1d(np.arange(n_total), selected)
    extra = rng.choice(remaining, n_spots - len(selected), replace=False)
    return np.sort(np.concatenate([selected, extra]).astype(np.int64))


def normalized_fov(
    roi: np.ndarray,
    positions: np.ndarray,
    pixelsize: float,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Normalized field coordinates of fitted spots, as VectorFit
    computes them (``Fitter::get_normalized_fov_coordinates``): centered
    on the field of view, both axes scaled by its longest side, which
    spans [-1, 1]. Scaling each axis by its own side would stretch a
    field that is not square, which the model cannot describe.

    Parameters
    ----------
    roi : np.ndarray
        ``(2, n)`` 1-based box centers (camera pixels).
    positions : np.ndarray
        ``(n, 2)`` fitted positions relative to the box centers (nm), in
        the order of ``roi``.
    pixelsize : float
        Camera pixel size (nm).
    image_shape : tuple of int
        Size of the field of view (camera pixels), in the order of
        ``roi``.

    Returns
    -------
    fov : np.ndarray
        ``(2, n)``.
    """
    size = np.asarray(image_shape, dtype=np.float64)[:, None] * pixelsize
    return ((roi * pixelsize + positions.T) * 2.0 - size) / size.max()


def zernike_jacobian(
    vectorfit_py, fov: np.ndarray, orders: np.ndarray
) -> np.ndarray:
    """Derivatives of the Zernike coefficients of each spot w.r.t. the
    gammas. The coefficients are linear in the gammas, so these are the
    coefficients VectorFit computes for each unit gamma.

    Parameters
    ----------
    vectorfit_py : module
    fov : np.ndarray
        ``(2, n)`` normalized field coordinates.
    orders : np.ndarray
        ``(n_zernike, 3)`` Zernike aberrations of the model.

    Returns
    -------
    jacobian : np.ndarray
        ``(n, n_zernike, N_GAMMAS)``.
    """
    xn = vectorfit_py.doubleArray1D(np.ascontiguousarray(fov[0]))
    yn = vectorfit_py.doubleArray1D(np.ascontiguousarray(fov[1]))
    aberrations = vectorfit._aberrations(vectorfit_py, orders)
    columns = []
    for j in range(N_GAMMAS):
        unit = np.zeros(N_GAMMAS)
        unit[j] = 1.0
        columns.append(
            np.array(
                vectorfit_py.compute_xy_gamma_legendre(
                    xn, yn, vectorfit_py.doubleArray1D(unit), aberrations
                )
            )
        )
    return np.stack(columns, axis=-1)


#: Floor of the Poisson rate in the log-likelihood (``likelihood_nat.m``).
_MU_FLOOR = 1e3 * np.finfo(np.float64).eps


def _log_likelihood(spots: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Poisson log-likelihood of each ``(n, box, box)`` spot, without the
    data-only term (``likelihood_nat.m`` without readout noise)."""
    mu = np.where(mu > 0, mu, _MU_FLOOR)
    return np.sum(spots * np.log(mu) - mu, axis=(1, 2))


def _log_likelihood_derivatives(
    spots: np.ndarray, mu: np.ndarray, dmu: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Poisson log-likelihood of each spot and its gradient and Hessian
    w.r.t. the parameters of ``dmu`` (``likelihood_nat.m`` without readout
    noise; the Hessian is the usual Fisher approximation).

    Parameters
    ----------
    spots, mu : np.ndarray
        ``(n, box, box)``.
    dmu : np.ndarray
        ``(n, box, box, p)`` derivatives of ``mu``.

    Returns
    -------
    log_likelihood : np.ndarray
        ``(n,)``.
    gradient : np.ndarray
        ``(n, p)``.
    hessian : np.ndarray
        ``(n, p, p)``.
    """
    log_likelihood = _log_likelihood(spots, mu)
    mu = np.where(mu > 0, mu, _MU_FLOOR)
    weight = (spots - mu) / mu
    dweight = spots / mu**2
    gradient = np.einsum("nij,nijp->np", weight, dmu)
    hessian = -np.einsum("nij,nijp,nijq->npq", dweight, dmu, dmu)
    return log_likelihood, gradient, hessian


def _levenberg_marquardt_step(
    gammas: np.ndarray,
    gradient: np.ndarray,
    hessian: np.ndarray,
    damping: float,
    reference: tuple[int, float],
) -> tuple[np.ndarray, bool]:
    """Trial update of the gammas (``thetaupdate_nat.m``), and whether it
    flipped the symmetric ones to keep the reference gamma's sign (which
    must go together with flipping z of every spot)."""
    matrix = hessian + damping * np.diag(np.diag(hessian))
    # rcond: reciprocal condition number in the 1-norm, as MATLAB's
    if 1.0 / np.linalg.cond(matrix, 1) > np.finfo(np.float64).eps:
        step = -np.linalg.solve(matrix, gradient)
    else:
        step = -np.linalg.pinv(matrix) @ gradient
    trial = gammas.copy()
    trial[FITTED_GAMMAS] += step
    index, sign = reference
    flip = bool(sign * trial[index] < 0)
    if flip:
        trial *= SYMMETRY
    return trial, flip


class _GlobalModel:
    """The log-likelihood of a fixed set of spots, with their local
    parameters fixed, as a function of the gammas, with its gradient and
    Hessian w.r.t. the fitted gammas."""

    def __init__(
        self,
        vectorfit_py,
        params,
        spots: np.ndarray,
        roi: np.ndarray,
        theta_local: np.ndarray,
        orders: np.ndarray,
        pixelsize: float,
        image_shape: tuple[int, int],
    ):
        self.vectorfit_py = vectorfit_py
        self.spots = spots
        self.theta_local = theta_local
        self.fitter = vectorfit_py.Fitter(
            vectorfit_py.doubleArray4D(np.ascontiguousarray(spots[..., None])),
            vectorfit_py.doubleArray2D(np.ascontiguousarray(roi)),
            params,
            "cpu",
        )
        fov = normalized_fov(roi, theta_local[:, :2], pixelsize, image_shape)
        self.jacobian = zernike_jacobian(vectorfit_py, fov, orders)
        self.n_zernike = len(orders)

    def evaluate(
        self, gammas: np.ndarray, flip_z: bool
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Summed log-likelihood, gradient and Hessian at ``gammas``, with
        the z of the spots flipped if ``flip_z``."""
        theta_local = self.theta_local.copy()
        if flip_z:
            theta_local[:, 2] *= -1
        zernikes = self.jacobian @ gammas
        theta = np.ascontiguousarray(
            np.concatenate([theta_local, zernikes], axis=1)
        )
        self.fitter.set_theta(self.vectorfit_py.doubleArray2D(theta))
        self.fitter.evaluate()
        mu = np.array(self.fitter.mu())[..., 0]
        # dmu/dtheta: x, y, z, photons, background, then the Zernikes
        dmu = np.array(self.fitter.dmudtheta())[:, :, :, 0, 5:]
        log_likelihood, gradient, hessian = _log_likelihood_derivatives(
            self.spots, mu, dmu
        )
        jacobian = self.jacobian[:, :, FITTED_GAMMAS]
        gradient = np.einsum("nzg,nz->g", jacobian, gradient)
        hessian = np.einsum("nzg,nzw,nwh->gh", jacobian, hessian, jacobian)
        return float(np.sum(log_likelihood)), gradient, hessian


def _global_update(
    model: _GlobalModel,
    gammas: np.ndarray,
    damping: float,
    reference: tuple[int, float],
    min_iterations: int,
    max_iterations: int,
    tolerance: float,
) -> tuple[np.ndarray, float, bool, int]:
    """Fit the gammas to ``model`` by Levenberg-Marquardt
    (``global_update.m``).

    Returns
    -------
    gammas : np.ndarray
        The last accepted gammas.
    damping : float
        The damping to start the next global update with.
    flip_z : bool
        Whether the accepted gammas go with flipped z of every spot.
    iterations : int
    """
    accepted = None  # log-likelihood of the accepted gammas
    flip_z = False
    trial, trial_flip = gammas, False
    monitor = 2 * tolerance
    iterations = 0
    while iterations < max_iterations and (
        monitor > tolerance or iterations < min_iterations
    ):
        merit, gradient, hessian = model.evaluate(trial, flip_z ^ trial_flip)
        if accepted is not None and merit < accepted:
            damping *= LAMBDA_FACTOR  # rejected
        else:
            if accepted is not None:
                damping /= LAMBDA_FACTOR
            previous = 0.0 if accepted is None else accepted
            monitor = abs((merit - previous) / merit) if merit else 0.0
            accepted = merit
            gammas = trial
            flip_z ^= trial_flip
            best_gradient, best_hessian = gradient, hessian
        trial, trial_flip = _levenberg_marquardt_step(
            gammas, best_gradient, best_hessian, damping, reference
        )
        iterations += 1
    return gammas, damping, flip_z, iterations


def spots_per_global_update(n_spots: int) -> int:
    """Spots each global update uses out of ``n_spots``: a fifth
    (``GLOBAL_FRACTION``), at least ``MIN_SPOTS_GLOBAL``, at most all."""
    return min(
        n_spots, max(round(GLOBAL_FRACTION * n_spots), MIN_SPOTS_GLOBAL)
    )


def zernike_surfaces(
    gammas: np.ndarray,
    *,
    wavelength: float,
    pixelsize: float,
    image_shape: tuple[int, int],
    grid_size: int = PLOT_GRID_SIZE,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Zernike coefficients that ``gammas`` give over the field of view,
    on a regular grid, by VectorFit's own evaluation of the NAT model.

    Parameters
    ----------
    gammas : np.ndarray
        The 13 Legendre coefficients (nm), see
        ``vectorfit.LEGENDRE_LABELS``.
    wavelength : float
        Emission wavelength (nm).
    pixelsize : float
        Camera pixel size (nm).
    image_shape : tuple of int
        ``(height, width)`` of the movie frames (camera pixels).
    grid_size : int, optional
        Grid points along each axis. Default ``PLOT_GRID_SIZE``.

    Returns
    -------
    x, y : np.ndarray
        ``(grid_size, grid_size)`` position in the field of view (um),
        Picasso's x (along the width) and y (along the height); y
        changes along the first axis.
    surfaces : dict
        ``(grid_size, grid_size)`` coefficient (mlambda) of each Zernike
        aberration of ``MODEL_ZERNIKES``, keyed by (radial order,
        azimuthal order).
    """
    gammas = np.asarray(gammas, dtype=np.float64)
    if gammas.shape != (N_GAMMAS,):
        raise ValueError(f"gammas must be {N_GAMMAS} Legendre coefficients.")
    vectorfit_py = vectorfit._import_vectorfit()
    size = np.asarray(image_shape, dtype=np.float64) * pixelsize * 1e-3
    extent = size / size.max()  # the longest side spans [-1, 1]
    # VectorFit's first field coordinate runs along the height (Picasso's
    # y), see ``normalized_fov``
    fov_y, fov_x = np.meshgrid(
        np.linspace(-extent[0], extent[0], grid_size),
        np.linspace(-extent[1], extent[1], grid_size),
        indexing="ij",
    )
    orders = np.array(
        [(radial, azimuthal, 0.0) for radial, azimuthal in MODEL_ZERNIKES]
    )
    coefficients = np.array(
        vectorfit_py.compute_xy_gamma_legendre(
            vectorfit_py.doubleArray1D(np.ascontiguousarray(fov_y.ravel())),
            vectorfit_py.doubleArray1D(np.ascontiguousarray(fov_x.ravel())),
            vectorfit_py.doubleArray1D(gammas),
            vectorfit._aberrations(vectorfit_py, orders),
        )
    )
    coefficients = coefficients * 1e3 / wavelength
    x = (fov_x * size.max() + size[1]) / 2.0
    y = (fov_y * size.max() + size[0]) / 2.0
    surfaces = {
        zernike: coefficients[:, i].reshape(fov_x.shape)
        for i, zernike in enumerate(MODEL_ZERNIKES)
    }
    return x, y, surfaces


def plot_aberrations(
    gammas: np.ndarray,
    path: str | os.PathLike,
    *,
    wavelength: float,
    pixelsize: float,
    image_shape: tuple[int, int],
) -> str:
    """Save a figure of the field-dependent aberrations ``gammas`` give:
    the coefficient of each Zernike aberration of ``PLOTTED_ZERNIKES``
    as a surface over the field of view, as VectorFit's MATLAB pipeline
    shows them (``get_NAT_inversion.m``).

    Parameters
    ----------
    gammas : np.ndarray
        The 13 Legendre coefficients (nm), e.g., the "gammas" of
        :func:`estimate_aberrations`.
    path : str or os.PathLike
        Image file to write; its extension sets the format, e.g., .png.
    wavelength : float
        Emission wavelength (nm).
    pixelsize : float
        Camera pixel size (nm).
    image_shape : tuple of int
        ``(height, width)`` of the movie frames (camera pixels).

    Returns
    -------
    path : str
        The file written.
    """
    # the non-interactive Agg canvas, no pyplot: this also runs outside
    # the GUI thread and without a display
    from matplotlib.figure import Figure

    x, y, surfaces = zernike_surfaces(
        gammas,
        wavelength=wavelength,
        pixelsize=pixelsize,
        image_shape=image_shape,
    )
    figure = Figure(figsize=(4.2 * len(PLOTTED_ZERNIKES), 4.6))
    for i, (radial, azimuthal, name) in enumerate(PLOTTED_ZERNIKES):
        axes = figure.add_subplot(
            1, len(PLOTTED_ZERNIKES), i + 1, projection="3d"
        )
        surface = surfaces[(radial, azimuthal)]
        axes.plot_surface(
            x,
            y,
            surface,
            color="#FF8800",
            alpha=0.7,
            linewidth=0,
            antialiased=True,
        )
        # include zero, so that a constant aberration reads as such, not
        # as a flat plane of any height
        low = min(0.0, float(surface.min()))
        high = max(0.0, float(surface.max()))
        margin = max(0.1 * (high - low), 5.0)
        axes.set_zlim(low - margin, high + margin)
        axes.set_xlabel("x (µm)")
        axes.set_ylabel("y (µm)")
        axes.set_zlabel("Zernike coefficient (mλ)")
        axes.set_title(f"{name}\n$A_{{{radial},{azimuthal}}}$")
    # from the surfaces: ``system_aberration`` averages over a square field
    rms = np.sqrt(sum(np.mean(surface**2) for surface in surfaces.values()))
    figure.suptitle(
        "Estimated aberrations (VectorFit): RMS over the field of view "
        f"{rms:.0f} mλ"
    )
    figure.subplots_adjust(left=0.02, right=0.97, bottom=0.05, top=0.82)
    path = os.fspath(path)
    figure.savefig(path, dpi=150)
    return path


def plot_estimated_aberrations(
    info: list[dict], path: str | os.PathLike
) -> str | None:
    """Save a figure of the aberrations a VectorFit fit estimated (see
    :func:`plot_aberrations`), read from the metadata of its
    localizations: the estimate (``vectorfit.ESTIMATED_ABERRATIONS_KEY``),
    the wavelength and the pixel size of the last fit, and the size of
    the field of view.

    Parameters
    ----------
    info : list of dicts
        Metadata of the localizations, as ``localize.fit`` returns it.
    path : str or os.PathLike
        Image file to write; its extension sets the format, e.g., .png.

    Returns
    -------
    path : str or None
        The file written; None if the last fit estimated no aberrations.
    """
    fit_entry = next(
        (entry for entry in reversed(info or []) if "Fit method" in entry),
        None,
    )
    if fit_entry is None:
        return None
    estimate = fit_entry.get(vectorfit.ESTIMATED_ABERRATIONS_KEY)
    if not estimate:
        return None
    return plot_aberrations(
        [estimate[label] for label in vectorfit.LEGENDRE_LABELS],
        path,
        wavelength=fit_entry["VectorFit Wavelength"],
        pixelsize=fit_entry["Pixelsize"],
        image_shape=(
            lib.get_from_metadata(info, "Height", raise_error=True),
            lib.get_from_metadata(info, "Width", raise_error=True),
        ),
    )


def check_supported() -> None:
    """Raise an ImportError if VectorFit is missing or older than
    ``MIN_VERSION``, which the estimation needs."""
    version = str(vectorfit._import_vectorfit().__version__)
    if tuple(int(_) for _ in re.findall(r"\d+", version)[:3]) < MIN_VERSION:
        raise ImportError(
            "Estimating aberrations needs vectorfit-py "
            f"{'.'.join(map(str, MIN_VERSION))} or newer; the installed one "
            f"is {version}."
        )


def estimate_aberrations(
    spots: lib.FloatArray3D,
    roi: np.ndarray,
    *,
    parameters: dict,
    pixelsize: float,
    image_shape: tuple[int, int],
    n_spots: int = N_SPOTS,
    n_spots_global: int | None = None,
    tolerance: float | None = None,
    max_iterations: int | None = None,
    min_total_iterations: int = MIN_TOTAL_ITERATIONS,
    max_total_iterations: int = MAX_TOTAL_ITERATIONS,
    tolerance_total: float = TOLERANCE_TOTAL,
    max_global_iterations: int = MAX_GLOBAL_ITERATIONS,
    tolerance_global: float | None = None,
    seed: int | None = 0,
    n_threads: int | None = None,
    use_gpu: bool = False,
    progress: lib.Progress | Literal["console"] | None = None,
    abort_callback: Callable[[], bool] | None = None,
    plot_path: str | os.PathLike | None = None,
) -> dict | None:
    """Estimate the field-dependent aberrations (gammas) of the VectorFit
    model from the spots, see the module docstring.

    Parameters
    ----------
    spots : lib.FloatArray3D
        ``(n, box, box)`` photon counts; values below 1e-3 are clipped to
        it, as in ``vectorfit.fit_spots``.
    roi : np.ndarray
        ``(2, n)`` 1-based box centers (camera pixels), in VectorFit's
        order (the first axis of ``image_shape`` first).
    parameters : dict
        VectorFit settings, see ``vectorfit.DEFAULT_PARAMETERS``. The
        optics define the model; the primary aberrations are ignored: the
        estimation starts from :func:`initial_gammas`, i.e. from
        ``INITIAL_ASTIGMATISM_3D`` / ``INITIAL_ASTIGMATISM_2D`` of
        vertical astigmatism, which stays positive (``REFERENCE``).
    pixelsize : float
        Camera pixel size (nm).
    image_shape : tuple of int
        ``(height, width)`` of the movie frames (camera pixels).
    n_spots : int, optional
        Spots selected for the estimation, uniformly over the field of
        view (see :func:`select_spots`). Default ``N_SPOTS``.
    n_spots_global : int or None, optional
        Random subset of them that each global update fits the gammas to.
        None (default) uses ``GLOBAL_FRACTION`` of them, at least
        ``MIN_SPOTS_GLOBAL`` (see :func:`spots_per_global_update`).
    tolerance, max_iterations : float, int or None, optional
        Convergence schedule of the local fits; None picks VectorFit's
        (``vectorfit.TOLERANCE``, ``vectorfit.MAX_ITERATIONS``).
    min_total_iterations, max_total_iterations, tolerance_total, \
            max_global_iterations : optional
        Convergence schedule of the alternation and of the global updates,
        see ``N_SPOTS``.
    tolerance_global : float or None, optional
        Tolerance of the global updates; None (default) uses that of the
        local fits, ``tolerance``.
    seed : int or None, optional
        Seed of the random spot selection and initial values; None for a
        different estimate on each call. Default 0.
    n_threads : int or None, optional
        CPU threads; None uses ``lib.n_workers()``.
    use_gpu : bool, optional
        Run the local fits on the GPU (the global updates always run on
        the CPU). Default False.
    progress : lib.Progress, "console" or None, optional
        Reports the phase "Estimating aberrations" over the (maximum
        number of) alternations.
    abort_callback : callable or None, optional
        Checked before every alternation; returning True stops the
        estimation.
    plot_path : str, os.PathLike or None, optional
        Image file (e.g., .png) to save a figure of the estimated
        aberrations to, see :func:`plot_aberrations`. Default is None,
        i.e., no figure.

    Returns
    -------
    estimate : dict or None
        None if aborted. Otherwise:

        - "gammas": the 13 estimated Legendre coefficients (nm), see
          ``vectorfit.LEGENDRE_LABELS``;
        - "initial_gammas": the ones the estimation started from;
        - "indices": the indices of the spots used;
        - "iterations": number of alternations;
        - "converged": whether the alternation converged before
          ``max_total_iterations``;
        - "log_likelihood": summed log-likelihood of the spots after
          each local update;
        - "gammas_history": ``(iterations, 13)`` gammas after each global
          update;
        - "flip_z": whether the spots' z ended flipped w.r.t. their first
          fit (informative only).

    Raises
    ------
    ValueError
        If there are fewer than ``MIN_SPOTS`` spots.
    ImportError
        If VectorFit is older than ``MIN_VERSION``.
    RuntimeError
        If ``use_gpu`` but VectorFit cannot fit on the GPU.
    """
    if use_gpu:
        vectorfit.check_gpu()
    check_supported()
    vectorfit_py = vectorfit._import_vectorfit()
    # estimating: the 3D model needs no manual aberration
    parameters = vectorfit.parameters_with_defaults(
        dict(parameters or {}, **{"Estimate aberrations": True})
    )
    n_total = len(spots)
    if n_total < MIN_SPOTS:
        raise ValueError(
            f"Estimating aberrations needs at least {MIN_SPOTS} spots, got "
            f"{n_total}."
        )
    if n_spots < MIN_SPOTS:
        raise ValueError(
            f"Estimating aberrations needs at least {MIN_SPOTS} spots; "
            f"n_spots is {n_spots}."
        )
    if n_threads is None:
        n_threads = lib.n_workers()
    rng = np.random.default_rng(seed)
    box = spots.shape[-1]
    common = dict(
        box=box,
        pixelsize=pixelsize,
        image_shape=image_shape,
        tolerance=tolerance,
        max_iterations=max_iterations,
        n_threads=n_threads,
    )
    params_local = vectorfit.fit_params(
        parameters, model="xyz_constaberrations", **common
    )
    params_global = vectorfit.fit_params(
        parameters, model="xyz_aberrations", **common
    )
    _, orders = vectorfit._fixed_aberrations(
        vectorfit_py, params_local, parameters
    )
    is_3d = parameters["Fit model"] == "3D"
    # the manual aberrations are not used, as in VectorFit
    gammas = initial_gammas(parameters["Wavelength"], is_3d, rng)
    initial = gammas.copy()
    reference = REFERENCE

    indices = select_spots(roi, image_shape, n_spots, rng)
    selected = np.maximum(np.asarray(spots[indices], np.float64), 1e-3)
    roi_selected = np.ascontiguousarray(roi[:, indices], dtype=np.float64)
    n_selected = len(indices)
    if n_spots_global is None:
        n_spots_global = spots_per_global_update(n_selected)
    n_global = min(n_spots_global, n_selected)
    if tolerance_global is None:
        tolerance_global = (
            vectorfit.TOLERANCE if tolerance is None else tolerance
        )
    aberrations = vectorfit._aberrations(vectorfit_py, orders)
    device = vectorfit.GPU_DEVICE if use_gpu else "cpu"

    local = vectorfit_py.Fitter(
        vectorfit_py.doubleArray4D(np.ascontiguousarray(selected[..., None])),
        vectorfit_py.doubleArray2D(roi_selected),
        params_local,
        device,
    )
    local.update_zernike_coefficients(
        vectorfit_py.doubleArray1D(gammas), aberrations
    )
    local.init()

    damping = LAMBDA_GLOBAL
    flip_pending = False
    flip_net = False
    log_likelihoods = []
    history = []
    converged = False
    with lib.tracked_progress(
        progress, "Estimating aberrations", "iteration"
    ) as progress:
        lib.start_phase(
            progress,
            "Estimating aberrations",
            max_total_iterations,
            unit="iteration",
        )
        for iteration in range(max_total_iterations):
            if callable(abort_callback) and abort_callback():
                return None
            # local update with the current gammas
            if flip_pending:
                local.flip_z()
            local.update_zernike_coefficients(
                vectorfit_py.doubleArray1D(gammas), aberrations
            )
            local.update()
            # x, y, z, photons, background (then the constant Zernikes)
            theta_local = np.array(local.theta())[:, :5]
            mu = np.array(local.mu())[..., 0]
            log_likelihoods.append(
                float(np.sum(_log_likelihood(selected, mu)))
            )
            outliers = np.asarray(local.get_outliers(), dtype=np.int64)

            # global update on a random subset of the spots
            subset = rng.choice(n_selected, n_global, replace=False)
            subset = np.sort(np.setdiff1d(subset, outliers))
            if len(subset) < 2 * len(FITTED_GAMMAS):
                # (almost) all outliers: no reliable global update
                history.append(gammas.copy())
                flip_pending = False
                progress.set_value(iteration + 1)
                continue
            model = _GlobalModel(
                vectorfit_py,
                params_global,
                selected[subset],
                roi_selected[:, subset],
                theta_local[subset],
                orders,
                pixelsize,
                image_shape,
            )
            gammas, damping, flip_pending, _ = _global_update(
                model,
                gammas,
                damping,
                reference,
                MIN_GLOBAL_ITERATIONS,
                max_global_iterations,
                tolerance_global,
            )
            flip_net ^= flip_pending
            history.append(gammas.copy())
            progress.set_value(iteration + 1)
            if len(log_likelihoods) >= 2:
                monitor = abs(
                    (log_likelihoods[-1] - log_likelihoods[-2])
                    / log_likelihoods[-1]
                )
                if (
                    iteration + 1 >= min_total_iterations
                    and monitor <= tolerance_total
                ):
                    converged = True
                    break
        progress.set_value(max_total_iterations)
    if plot_path is not None:
        plot_aberrations(
            gammas,
            plot_path,
            wavelength=parameters["Wavelength"],
            pixelsize=pixelsize,
            image_shape=image_shape,
        )
    return {
        "gammas": gammas,
        "initial_gammas": initial,
        "indices": indices,
        "iterations": len(history),
        "converged": converged,
        "log_likelihood": np.array(log_likelihoods),
        "gammas_history": np.array(history),
        "flip_z": flip_net,
    }
