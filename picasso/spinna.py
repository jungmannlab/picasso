"""
picasso.spinna
~~~~~~~~~~~~~~

Single protein simulations in DNA-PAINT for recovery of
stoichiometries of oligomerization states.

:authors: Luciano A Masullo, Rafal Kowalewski
:copyright: Copyright (c) 2022-2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import logging
import os
import time
import warnings
from typing import Literal
from concurrent import futures
from itertools import product as it_prod
from copy import deepcopy
from numbers import Number
from PIL import Image

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
from scipy.spatial import KDTree
from scipy.stats import ks_2samp, norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.exceptions import ConvergenceWarning

from . import io, lib, masking, render

_log = logging.getLogger(__name__)

__all__ = [
    "Structure",
    "StructureMixer",
    "SPINNA",
    "MaskGenerator",
    "generate_N_structures",
    "get_NN_dist",
    "get_NN_dist_experimental",
    "get_NN_dist_simulated",
    "NND_score",
    "plot_NN",
    "targets_from_structures",
    "fit_label_uncertainty",
    "compare_models",
    "fit_le",
    "batch_analysis",
]


NN_COLORS = ["#2880C4", "#97D8C4", "#F4B942", "#363636"]
N_TASKS = 100
N_BOOTSTRAPS = 20
BOOTSTRAP_DISTANCE = 30.0
BOOTSTRAP_DISTANCE_METRIC = 1.0


def _task_sizes(n_candidates: int) -> list[int]:
    """Number of candidates scored by each of the ``N_TASKS`` tasks of
    a parallel fit (see ``SPINNA.fit_stoichiometry_async``)."""
    return [
        n_candidates // N_TASKS + (1 if i < n_candidates % N_TASKS else 0)
        for i in range(N_TASKS)
    ]


def _phase_label(title: str, step: str) -> str:
    """Progress phase label of a fitting ``step`` (e.g. "Coarse pass"),
    prefixed with the ``progress_title`` of the fit if there is one."""
    return f"{title} | {step}" if title else step


def rref(M: lib.FloatArray2D | lib.IntArray2D) -> lib.FloatArray2D:
    """Convert a given matrix to its reduced row echelon form (RREF)
    using Gaussian elimination. Used for solving sets of linear
    equations.

    Based on the pseudocode from Wikipedia:
    https://en.wikipedia.org/wiki/Row_echelon_form

    Parameters
    ----------
    M : lib.FloatArray2D or lib.IntArray2D
        The matrix to be transformed.

    Returns
    -------
    M : lib.FloatArray2D
        The matrix in the reduced row echelon form.
    """
    M = M.copy()

    lead = 0  # leading column
    n_rows, n_cols = M.shape
    for r in range(n_rows):
        if n_cols <= lead:
            break
        i = r
        # find the pivot column that is non-zero
        while M[i, lead] == 0:
            i += 1
            if n_rows == i:
                i = r
                lead += 1
                if n_cols == lead:
                    break
        M[[r, i], :] = M[[i, r], :]  # swap rows i and r
        # transfor the pivot to 1
        if M[r, lead] != 0:
            M[r, :] = M[r, :] / M[r, lead]
        # eliminate all entries in the pivot column below the row
        for i in range(n_rows):
            if i != r:
                M[i, :] -= M[i, lead] * M[r, :]
        lead += 1

    return M


def _find_target_counts(
    targets: list[str],
    structures: list[Structure],
) -> lib.FloatArray2D:
    """Find the number of each molecular target in structures.

    Parameters
    ----------
    targets : list of strs
        Names of the molecular targets to be counted.
    structures : list of Structure's
        Structures that are to be simulated.

    Returns
    -------
    t_counts : lib.FloatArray2D
        Array of shape (len(targets), len(structures)) specifying the
        number of each target in each structures.
    """
    n_t = len(targets)
    n_s = len(structures)
    t_counts = np.zeros((n_t, n_s), dtype=np.float32)
    for ii, structure in enumerate(structures):
        t_counts[:, ii] = structure.get_ind_target_count(targets)
    return t_counts


def _get_structures_permutation(t_counts: lib.FloatArray2D) -> lib.IntArray1D:
    """Find a permutation that ensures that the numbers of structures
    can be found using ``generate_N_structures``.

    Gaussian elimination provides the means to find the free variables
    in the system of linear equations that is used here. For more
    details, please see: Polyanin AD, Manzhirov AV. Handbook of
    Mathematics for Engineers and Scientists. Boca Raton, FL: CRC; 2007.

    Parameters
    ----------
    t_counts : lib.FloatArray2D
        Array specifying the counts of each molecular target in each
        structure, see ``generate_N_structures``. Shape (T, S), where
        T is the number of molecular targets and S is the number of
        structures.

    Returns
    -------
    perm : lib.IntArray1D
        The permutation array, shape (S,).

    References
    ----------
    Polyanin, A. D. & Manzhirov, A. V. Handbook of Mathematics for
    Engineers and Scientists (Chapman & Hall/CRC, 2007).
    https://doi.org/10.1201/9781420010510
    """
    n_t, n_s = t_counts.shape
    perm = np.arange(n_s)  # initiate the permutation array

    # run reduced row echelon form to check if the matrix is valid
    red = rref(t_counts)
    # if the order of columns is incorrect, the diagonal element is
    # non-zero, and this needs to be switched with one of the
    # free-parameter columns, i.e., we shift the pivot columns to the
    # left such that they correspond to the dependent parameters, see
    # documentation
    lpc = n_t  # last permutated column
    for i in range(n_t):
        if red[i, i] != 1:
            perm[i] = lpc
            perm[lpc] = i
            lpc += 1
    return perm


def targets_from_structures(structures: list[Structure]) -> list[str]:
    """Return the names of the molecular targets in structures.

    Parameters
    ----------
    structures : list of Structure
        Structures, e.g., a SPINNA model.

    Returns
    -------
    targets : list of str
        Unique names of the molecular targets, in the order in which
        they first appear in ``structures``.
    """
    targets = []
    for structure in structures:
        for target in structure.targets:
            if target not in targets:
                targets.append(target)
    return targets


def _solve_unique_structure_counts(
    structures: list[Structure],
    targets: list[str],
    t_counts: lib.FloatArray2D,
    N_total: dict,
    save: str,
) -> dict:
    """Solve for structure counts when the number of structures equals
    the number of unique molecular targets, see ``generate_N_structures``.

    In this special case, the linear system ``t_counts @ counts =
    N_total`` has zero degrees of freedom, so the structure counts are
    uniquely determined and no search space needs to be sampled.

    Parameters
    ----------
    structures : list of Structure
        Structures that are to be simulated.
    targets : list of str
        Unique names of the molecular targets in ``structures``.
    t_counts : lib.FloatArray2D
        Number of each target (rows) in each structure (columns),
        shape ``(n_targets, n_structures)``.
    N_total : dict
        Total number of molecules to be simulated for each target
        (corrected for labeling efficiency), keyed by target name.
    save : str
        Path to save a .csv file with the structure counts. If '' is
        given, no file is saved.

    Returns
    -------
    structure_counts : dict
        Specifies the (single) structure counts to be simulated. Keys
        are the names of the structures and values are one-element
        arrays of integers.

    Raises
    ------
    ValueError
        If ``t_counts`` is singular.
    """
    N_total_arr = np.asarray(
        [N_total[target] for target in targets], dtype=np.float64
    )
    try:
        counts = np.linalg.solve(t_counts.astype(np.float64), N_total_arr)
    except np.linalg.LinAlgError as err:
        raise ValueError(
            "Cannot generate a search space: t_counts is singular."
        ) from err
    counts = np.maximum(np.round(counts), 0).astype(np.int32)
    structure_counts = {
        s.title: np.array([counts[i]]) for i, s in enumerate(structures)
    }
    if save:
        df = pd.DataFrame(structure_counts)
        df.to_csv(save, index=False)
    return structure_counts


def _compute_dependent_structure_counts(
    eqs: lib.FloatArray2D,
    N_structures: lib.FloatArray2D,
    n_t: int,
) -> lib.FloatArray2D:
    """Fill in the counts of the dependent structures in ``N_structures``,
    see ``generate_N_structures``.

    Based on the numbers of free structures, the numbers of dependent
    structures are found using the set of linear equations found via
    Gaussian elimination, see ``eqs``. By taking the last row of eqs,
    the counts of the first of the dependent structures can be found,
    see documentation. Once this is done, the next dependent structure
    can be found by repeating the process with the second to last row
    of eqs, and so on.

    Parameters
    ----------
    eqs : lib.FloatArray2D
        Reduced row echelon form of the augmented matrix of the linear
        system linking structure counts to the target totals.
    N_structures : lib.FloatArray2D
        Structure counts, one combination per row; the first ``n_t``
        (dependent) columns are overwritten in place, the remaining
        (free) columns are read.
    n_t : int
        Number of unique molecular targets, i.e., the number of
        dependent structures.

    Returns
    -------
    N_structures : lib.FloatArray2D
        The input array with the dependent structure counts filled in.
    """
    for i in range(n_t):  # iterate over each dependent structure
        # take the coefficients from eqs; we start from the last row
        # and take only the coefficients that are to the right side of
        # the leading one
        formula = eqs[n_t - i - 1][(n_t - i) :]
        # the last element in the formula is the constant coefficient;
        # to get the value of the dependent structure count, subtract
        # the term taken from the dot product of the coefficients from the
        # the constant coefficient (all taken from formula and the
        # structure counts)
        N_structures[:, n_t - i - 1] = formula[-1] - (
            N_structures[:, (n_t - i) :] @ formula[:-1]
        )
    return N_structures


def _save_structure_counts_csv(
    structures: list[Structure],
    N_structures: lib.FloatArray2D,
    N_total: lib.FloatArray1D,
    targets: list[str],
    save: str,
) -> None:
    """Save the generated structure counts and their proportions to a
    .csv file, see ``generate_N_structures``."""
    # find proportions first, just like in
    # StructureMixer.convert_counts_to_props
    props = np.zeros(N_structures.shape, dtype=np.float32)
    for i, structure in enumerate(structures):
        N_str_total = np.zeros(N_structures.shape[0], dtype=np.float32)
        N_per_target = structure.get_ind_target_count(targets)
        for N_mol in N_per_target:
            N_str_total = N_str_total + N_mol * N_structures[:, i]
        prop = np.round(100 * N_str_total / N_total.sum(), 2)
        props[:, i] = prop
    # if rounding error occurs, delete from the first non-zero element
    rows_to_correct = np.where(np.sum(props, axis=1) != 100)[0]
    for row in rows_to_correct:
        first_non_zero_idx = next(
            i for i, prop in enumerate(props[row, :]) if prop > 0
        )
        props[row, first_non_zero_idx] -= np.sum(props[row, :]) - 100

    # save as a .csv file
    df = pd.DataFrame(
        np.hstack((N_structures, props)),
        columns=[f"N_{_.title}" for _ in structures]
        + [f"Prop_{_.title}" for _ in structures],
    )
    df.to_csv(save, header=True, index=False)


def generate_N_structures(
    structures: list[Structure],
    N_total: dict,
    granularity: int,
    save: str = "",
) -> dict:
    """Generate combinations of numbers of structures to be simulated
    in NN_scorer. In other words, generate the parameter search space
    for NN_scorer.

    Parameters
    ----------
    structures : list of Structure's
        Structures that are to be simulated.
    N_total : dict
        Keys give the names of the targets and the corresponding values
        give the total number of molecules to be simulated for each
        species. The numbers specify the total (not observed!) number of
        molecules to be simulated for each species, i.e., corrected for
        labeling efficiency: n_observed / LE.
    granularity : int
        Controls how many structure counts are
        generated overall. The higher granularity, the more combinations
        of numbers of structures are generated.
    save : str (default='')
        Path to save a .csv file with the number of structures
        generated. If '' is given, no file is saved.

    Returns
    -------
    structure_counts : dict
        Specifies what structure counts are to be simulated for each
        iteration. Keys are the names of the structures and values
        are lists of integers.
    """
    targets = targets_from_structures(structures)

    # number of molecular targets in each structure; each row gives one
    # target species and each column gives one structure
    n_t = len(targets)
    n_s = len(structures)
    if n_s < n_t:
        raise ValueError(
            "To generate the search space, the number of unique molecular"
            " targets must not exceed the number of structures that are"
            " investigated."
        )
    t_counts = _find_target_counts(targets, structures)

    # special case: n_s == n_t — the linear system t_counts @ counts =
    # N_total has zero degrees of freedom, so the structure counts are
    # uniquely determined. Return a single-row search space without
    # invoking the sampler.
    if n_s == n_t:
        return _solve_unique_structure_counts(
            structures, targets, t_counts, N_total, save
        )

    # ensure that the order of structures is correct, i.e., the free
    # paramters in the system of linear equations are on the right side
    p = _get_structures_permutation(t_counts.copy())
    t_counts = t_counts[:, p]
    structures = [structures[_] for _ in p]

    # convert N_total to a 1D array for simplicity, keep only the
    # targets that are present in the structures
    N_total = np.asarray([N_total[target] for target in targets])

    # extend t_counts to have each target's total count (from N_total)
    # on the right side; this matrix specifies the augmented matrix for
    # the set of linear equations that specify the number of structures
    eqs = np.hstack((t_counts, N_total.reshape(-1, 1)))

    # use Gaussian elimination to find the reduced row echelon form
    # that will give the expressions for the numbers of structures
    eqs = np.float32(rref(eqs))

    # separate structures into two groups - free and dependent; free
    # structures are those whose counts can be freely changed, i.e.,
    # the free parameters in the set of linear equations, while
    # dependent structures are those whose counts are dependent on the
    # free structure counts, see eqs above. The number of free
    # structures is equal to the number of structure species minus the
    # number of unique molecular targets
    t_free = t_counts[:, n_t:]

    # find the maximum values of the free structure counts that will be
    # examined; this upper bound is given by the total number of
    # targets of each species to be simulated divided by the number of
    # targets of these species in the structures; out of all
    # structures, the lowest value is taken. This is done to reduce the
    # number of combinations of structure counts that are examined in
    # the later stages
    max_vals = N_total.max() * np.ones_like(t_free)
    np.divide(N_total.reshape(-1, 1), t_free, out=max_vals, where=t_free != 0)
    max_vals = max_vals.min(axis=0).astype(np.int32)

    # now we find the free structure counts that will be examined; to
    # do this, we find granularity-many equally spaced numbers that lie
    # between 0 and max_vals for each free structure. These numbers are
    # combined into a 2D array, where each row gives one combination of
    # the free structure counts.

    # unique counts for the free structures
    bases = [np.linspace(0, m, granularity) for m in max_vals]

    # combined numbers of free structures
    free_structures = np.array(list(it_prod(*bases)))
    N_structures = np.hstack(
        (
            np.zeros((free_structures.shape[0], n_t)),
            free_structures,
        )
    )

    # based on the numbers of free structures, we can calculate the
    # numbers of dependent structures using the set of linear equations
    # that were found above, see eqs.
    # by taking the last row of eqs, we can find the counts of
    # the first of the dependent structures, see documentation. Once
    # this is done, the next dependent structure can be found by
    # repeating the process with the second to last row of eqs, and so
    # on.
    N_structures = _compute_dependent_structure_counts(eqs, N_structures, n_t)

    # the last step is to delete the unphysical values, i.e., the
    # rows where the structure counts are negative; rows with repeating
    # counts are also filtered out
    mask = np.any(N_structures < 0, axis=1)
    N_structures = N_structures[~mask].astype(np.int32)

    # convert the resulting combinations of numbers of structures to a
    # dictionary where keys specify the names of the structures and
    # values specify the numbers of structures to be simulated
    structure_counts = {}
    for i, structure in enumerate(structures):
        structure_counts[structure.title] = N_structures[:, i]

    if save:  # if path for saving was provided
        _save_structure_counts_csv(
            structures, N_structures, N_total, targets, save
        )

    return structure_counts


def random_rotation_matrices(
    num: int,
    mode: Literal["3D", "2D"] | None = "2D",
) -> lib.FloatArray3D:
    """Generate num-many random rotation matrices. By default, 2D
    rotations are generated, although 3D rotations around the z axis
    are supported too.

    Parameters
    ----------
    num : int
        Number of rotations to be generated.
    mode : {'3D', '2D', None}
        Mode of rotation. If '3D', random rotations in 3D are
        generated; if '2D' random rotations around the z axis are
        generated; if None, no rotations are provided (i.e., identity
        matrices).

    Returns
    -------
    rots : lib.FloatArray3D
        Array of shape (num, 3, 3) specifying num-many random rotation
        matrices.
    """
    if not isinstance(num, int) or num <= 0:
        raise TypeError("Number of rotations must be a positive integer.")

    if mode == "3D":
        rots = Rotation.random(num=num).as_matrix().astype(np.float32)
    elif mode == "2D":
        # rotate only around z
        angles = np.random.uniform(0, 2 * np.pi, size=(num,))
        rots = (
            Rotation.from_euler("z", angles.reshape(-1, 1))
            .as_matrix()
            .astype(np.float32)
        )
    elif mode is None:
        rots = Rotation.identity(num=num).as_matrix().astype(np.float32)
    else:
        raise ValueError("Argument mode must be one of {'3D', '2D', None}.")
    return rots


def coords_to_locs(
    coords: lib.FloatArray2D,
    lp: float = 1.0,
) -> pd.DataFrame:
    """Convert ``coords`` array into localization list in a form of a
    data frame.

    Parameters
    ----------
    coords : lib.FloatArray2D
        Coordinates of localizations to be converted. All coordinates
        are in nm. Shape (N, 2) or (N, 3), where N is the number of
        localizations.
    lp : float (default=1)
        Localization precision (nm) to be added to the localizations.

    Returns
    -------
    locs : pd.DataFrame
        Localizations.
    """
    x = coords[:, 0].astype(np.float32)
    y = coords[:, 1].astype(np.float32)
    lpx = (lp * np.ones(len(x))).astype(np.float32)
    lpy = lpx
    # dummy value to avoid errors in Picasso Render
    frame = np.ones(len(x), dtype=np.uint32)
    if coords.shape[1] == 3:
        z = coords[:, 2].astype(np.float32)  # in nm
        locs = pd.DataFrame(
            {
                "frame": frame,
                "x": x,
                "y": y,
                "z": z,
                "lpx": lpx,
                "lpy": lpy,
            }
        )
    else:
        locs = pd.DataFrame(
            {
                "frame": frame,
                "x": x,
                "y": y,
                "lpx": lpx,
                "lpy": lpy,
            }
        )
    return locs


def plot_NN(  # noqa: C901
    data1: lib.FloatArray2D | None = None,
    data2: lib.FloatArray2D | None = None,
    n_neighbors: int = 1,
    dist: lib.FloatArray2D | None = None,
    hist_data: dict | None = None,
    mode: Literal["hist", "plot"] = "hist",
    fig: plt.Figure | None = None,
    ax: plt.axes | None = None,
    figsize: tuple[float, float] = (6, 6),
    dpi: int = 300,
    binsize: float = 4.0,
    xlim: tuple[float, float] | None = (0, 200),
    ylim: tuple[float, float] | None = None,
    colors: list = NN_COLORS,
    title: str = "Nearest neighbor distances",
    xlabel: str = "Distances (nm)",
    ylabel: str = "Norm. frequency",
    fontsize_ticks: int = 10,
    fontsize_labels: int = 12,
    fontsize_title: int = 12,
    fontname_ticks: str | None = None,
    fontname_labels: str | None = None,
    fontname_title: str | None = None,
    show_legend: bool = True,
    alpha: float = 0.6,
    edgecolor: str = "black",
    show: bool = False,
    return_fig: bool = False,
    savefig: str | list[str] = "",
) -> tuple[plt.Figure, plt.axes] | None:
    """Plot a nearest neighbor distances histogram.

    Parameters
    ----------
    data1, data2 : lib.FloatArray2D or None, optional
        Coordinates of two datasets to be compared and whose NND
        (nearest neighbor distribution) is plotted. If None, dist must
        be provided. Default is None.
    n_neighbors : int, optional
        Number of neighbors to consider. Only used if dist and
        hist_data are None. Default is 1.
    dist : lib.FloatArray2D or None, optional
        Contains the NN distances (obtained with get_NN_dist). If None,
        the distances are calculated from data1 and data2. Otherwise,
        the NND calculation is skipped. Default is None.
    hist_data : dict or None, optional
        Dictionary containing precomputed histogram data with keys
        "bins" and "counts". If provided, dist, data1 and data2 are
        ignored. Default is None.
    mode : {'hist', 'plot'}, optional
        Mode of plotting. If 'hist', histogram is plotted. If 'plot'
        NNDs are histogrammed and a line is plotted. Default is 'hist'.
    fig : plt.Figure or None, optional
        Figure to be used for plotting. If None (or ``ax`` is None), a
        new figure and axes are created. Default is None.
    ax : plt.Axes or None, optional
        Axes to be used for plotting. If None (or ``fig`` is None), a
        new figure and axes are created. Default is None.
    figsize : tuple of floats, optional
        Figure size, used when new fig and ax are created. Default is
        (6, 6).
    dpi : int, optional
        Resolution of the figure, used when a new fig and ax are created.
        Default is 300.
    binsize : float, optional
        Binsize used for histograming NNDs. Only used when hist_data is
        None. Default is 4.0.
    xlim : tuple of floats or None, optional
        Limits in which the x axis is plotted. If None, the automatic
        limits are used. Default is (0, 200).
    ylim : tuple of floats or None, optional
        Limits in which the y axis is plotted. If None, the automatic
        limits are used. Default is None.
    colors : list, optional
        List specifying the colors of the histogram bins or plotted
        lines. If the number of neighbors is larger than the number of
        colors, the colors are repeated. Each element must be specified
        as in:
        https://matplotlib.org/stable/tutorials/colors/colors.html.
        Default is ``NN_COLORS``.
    title, xlabel, ylabel : str, optional
        Title and label of x and y axes, respectively.
    fontsize_ticks, fontsize_labels, fontsize_title : int, optional
        Font sizes of the tick labels, axis labels and title,
        respectively. Defaults are 10, 12 and 12.
    fontname_ticks, fontname_labels, fontname_title : str or None, optional
        Font family (e.g. "Arial") of the tick labels, axis labels and
        title, respectively. If None, the matplotlib default is used.
        Default is None.
    show_legend : bool, optional
        If True, legend is shown. Default is True.
    alpha : float, optional
        Alpha (transparency) of histogram bins (not applied to
        lineplot). Default is 0.6.
    edgecolor : str, optional
        Histogram bin edgecolor (not applied to lineplot). Default is
        'black'.
    show : bool, optional
        If True, the plot is shown using plt.show(). Default is False.
    return_fig : bool, optional
        If True, fig and ax are returned and can be used for further
        processing. Default is False.
    savefig : str or list of strs, optional
        Path to save the plot. If '', the plot is not saved. If a list
        of strings is given, several paths can be specified (with
        different extensions). Default is ''.

    Returns
    -------
    fig : plt.Figure
        The figure drawn into. Only returned if ``return_fig``.
    ax : plt.Axes
        Its axes. Only returned if ``return_fig``.
    """
    plt.style.use("default")
    # initiate figure and axis
    if fig is None or ax is None:
        fig, ax = plt.subplots(
            1, figsize=figsize, constrained_layout=True, dpi=dpi
        )

    # calculate NNDs if not provided directly (dist or hist_data)
    if hist_data is None:
        if dist is None:
            if data1 is None or data2 is None:
                raise ValueError(
                    "If no NN distribution is given, please provide spatial"
                    " coordinates to calculate the NNDs."
                )
            else:
                dist = get_NN_dist(data1, data2, n_neighbors)
        else:
            n_neighbors = dist.shape[1] if dist.ndim == 2 else 0
    else:
        assert "bins" in hist_data and "counts" in hist_data, (
            "If hist_data is provided, it must contain 'bins' and"
            " 'counts' keys."
        )
        assert len(hist_data["bins"]) == len(hist_data["counts"]), (
            "'bins' and 'counts' in hist_data must have the same length."
        )
        n_neighbors = len(hist_data["bins"])

    # repeat colors if needed
    if n_neighbors > len(colors):
        colors = colors * (n_neighbors // len(colors) + 1)

    # histogram data manually if not provided (hist_data)
    if hist_data is None:
        hist_data = {"bins": [], "counts": []}
        for i in range(n_neighbors):
            data = dist[:, i]
            counts, bins = np.histogram(
                data,
                bins=np.arange(0, 1000, binsize),  # normalize to infinity
                density=True,
            )
            hist_data["bins"].append(bins)
            hist_data["counts"].append(counts)

    # plot histogram / line
    for i in range(n_neighbors):
        bins_ = hist_data["bins"][i]
        counts_ = hist_data["counts"][i]
        if i == 0:
            label = "1st NN"
        elif i == 1:
            label = "2nd NN"
        elif i == 2:
            label = "3rd NN"
        else:
            label = f"{i + 1}th NN"
        if mode == "hist":
            ax.bar(
                (bins_[:-1] + bins_[1:]) / 2,
                counts_,
                width=np.diff(bins_),
                edgecolor=edgecolor,
                alpha=alpha,
                color=colors[i],
                label=f"exp {label}",
            )
        elif mode == "plot":
            bin_centers = (bins_[:-1] + bins_[1:]) / 2
            ax.plot(
                bin_centers,
                counts_,
                color=colors[i],
                linewidth=0.9,  # 2
                alpha=alpha,
                label=f"sim {label}",
            )

    # display parameters
    if show_legend:
        legend_prop = {"size": fontsize_ticks}
        if fontname_ticks is not None:
            legend_prop["family"] = fontname_ticks
        ax.legend(prop=legend_prop)

    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    title_kwargs = {"fontsize": fontsize_title}
    if fontname_title is not None:
        title_kwargs["fontname"] = fontname_title
    label_kwargs = {"fontsize": fontsize_labels}
    if fontname_labels is not None:
        label_kwargs["fontname"] = fontname_labels
    ax.set_title(title, **title_kwargs)
    ax.set_xlabel(xlabel, **label_kwargs)
    ax.set_ylabel(ylabel, **label_kwargs)
    ax.tick_params(axis="both", which="major", labelsize=fontsize_ticks)
    if fontname_ticks is not None:
        for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
            tick_label.set_fontname(fontname_ticks)
    ax.grid(False)

    # save figure(s)
    if savefig:
        if isinstance(savefig, str):
            fig.savefig(savefig)
        elif isinstance(savefig, list) or isinstance(savefig, tuple):
            for name in savefig:
                fig.savefig(name)

    # display and/or return figure
    if show:
        plt.show()
    if return_fig:
        return fig, ax


def get_NN_dist(
    data1: lib.FloatArray2D,
    data2: lib.FloatArray2D,
    n_neighbors: int,
    *,
    exclude_self: bool | None = None,
) -> lib.FloatArray2D:
    """Find nearest neighbors distances between data1 and data2 for
    n_neighbors closest neighbors.

    Parameters
    ----------
    data1 : lib.FloatArray2D
        Array of points from which distances are measured. Should have
        shape (N, 2) or (N, 3) for 2D/3D case, respectively, where N
        is the number of points.
    data2 : lib.FloatArray2D
        Array of points to which distances are measured. May contain a
        different number of points but of the same dimensionality.
    n_neighbors : int
        Number of neighbors to consider.
    exclude_self : bool or None, optional
        If True, data1 and data2 hold the same molecular target and each
        point's zero distance to itself is not counted. Two different
        targets with identical coordinates (e.g., the same file loaded
        twice) must pass False so that their 0 nm matches are kept. If
        None (default), self-counting is excluded only when data1 is
        data2 (the same array object).

    Returns
    -------
    dist : lib.FloatArray2D
        Array with distances of N-th neighbors for each point in data1.
        Shape: (N, n_neighbors)
    """
    # if empty list passed, return empty array (2D, for consistency)
    if len(data1) == 0 or len(data2) == 0:
        return np.zeros((0, n_neighbors))

    # check that data1 and data2 have the same dimensionalities
    if data1.shape[1] != data2.shape[1]:
        raise ValueError(
            "data1 and data2 must have the same number of dimensions."
        )

    # avoid self-counting if data1 and data2 are the same target
    if exclude_self is None:
        exclude_self = data1 is data2
    reduce = 1 if exclude_self else 0

    # find distances
    tree = KDTree(data2)
    dist, _ = tree.query(data1, k=n_neighbors + reduce)

    # adjust the shape of the output if needed
    if n_neighbors + reduce == 1:
        dist = np.expand_dims(dist, 1)

    # avoid self-counting if data1 and data2 are the same target
    if reduce:
        dist = dist[:, 1:]

    return dist


def get_NN_dist_experimental(
    coords: dict,
    mixer: StructureMixer,
    duplicate: bool = False,
) -> list[lib.FloatArray2D]:
    """Calculate nearest neighbor distances for experimental data.

    Parameters
    ----------
    coords : dict
        Dictionary with the names of the molecular targets as keys and
        the coordinates of the localizations as values.
    mixer : StructureMixer
        Instance of the structure mixer used in simulation(s).
    duplicate : bool (default=False)
        If True, the NN distances are found for each pair of molecular
        targets in both directions, e.g., CD80 -> CD86 as well as
        CD86 -> CD80. If False, only one direction is considered.

    Returns
    -------
    dists : list of lib.FloatArray2D
        Lists of arrays of shape (N, n_neighbors) where N is the
        number of distances measured and n_neighbors is the number of
        neighbors considered. The list has the same length as
        mixer.get_neighbor_idx(), i.e. the number of molecular target
        species pairs that are considered. If duplicate is True, the
        length of the list increases.
    """
    neighbor_idx = mixer.get_neighbor_idx(duplicate=duplicate)
    dists = [[] for (_, _, nn_count) in neighbor_idx if nn_count]
    current_idx = 0
    for t1, t2, n in neighbor_idx:
        if n:
            dist = get_NN_dist(
                coords[t1], coords[t2], n, exclude_self=t1 == t2
            )
            dists[current_idx].append(dist)
            current_idx += 1
    # for consistency with get_NN_dist_simulated:
    dists = [np.concatenate(_) if _ else [] for _ in dists]
    return dists


def get_NN_dist_simulated(
    N_str: list[lib.IntArray1D],
    N_sim: int,
    mixer: StructureMixer,
    duplicate: bool = False,
) -> list[lib.FloatArray2D]:
    """Calculate nearest neighbor distances across many simulations
    with the same settings. Simulations are repeated ``N_sim`` times and
    the NN distances are calculated for each simulation.

    Parameters
    ----------
    N_str : list of lib.IntArray1D
        Numbers of structures to be simulated for each structure in
        ``mixer``.
    N_sim : int
        Number of times the simulation is repeated.
    mixer : StructureMixer
        Instance of the structure mixer used in simulation(s).
    duplicate : bool (default=False)
        If True, the NN distances are found for each pair of molecular
        targets in both directions, e.g., CD80 -> CD86 as well as
        CD86 -> CD80. If False, only one direction is considered.

    Returns
    -------
    dists : list of lib.FloatArray2D
        Lists of arrays of shape (N, n_neighbors) where N is the
        number of distances measured and n_neighbors is the number of
        neighbors considered. The list has the same length as
        mixer.get_neighbor_idx(), i.e. the number of molecular target
        species pairs that are considered. If duplicate is True, the
        length of the list increases.
    """
    neighbor_idx = mixer.get_neighbor_idx(duplicate=duplicate)

    # empty lists for each of neighbors indeces
    dists = [[] for (_, _, nn_count) in neighbor_idx if nn_count]
    # run simulations N_sim times
    for _ in range(N_sim):
        coords = mixer.run_simulation(N_str)
        # find NN distances for each pair of molecular targets
        current_idx = 0
        for t1, t2, n in neighbor_idx:
            if n:
                dist = get_NN_dist(
                    coords[t1], coords[t2], n, exclude_self=t1 == t2
                )
                dists[current_idx].append(dist)
                current_idx += 1

    # combine the results from all simulations into one array
    dists = [np.concatenate(_) if _ else [] for _ in dists]
    return dists


def NND_score(
    dists1: list[lib.FloatArray2D], dists2: list[lib.FloatArray2D]
) -> float:
    """Score the two datasets of nearest neighbor distances (NND)
    using the Kolmogorov-Smirnov test.

    Parameters
    ----------
    dists1, dists2 : list of lib.FloatArray2D
        Lists of arrays of shape (N, n_neighbors) where N is the
        number of distances measured and n_neighbors is the number
        of neighbors considered. See get_NN_dist_simulated and
        get_NN_dist_experimental, which return such dists arrays.

    Returns
    -------
    score : float
        Sum of KS test statistics. Ranges between 0 (perfect fit)
        and 1 (worst fit). Pairs of molecular targets with no
        distances measured are ignored; if no distances can be
        compared at all, 1.0 (worst fit) is returned.
    """
    scores = []
    norm = 0
    for d1, d2 in zip(dists1, dists2):  # iterate over each pair of molecules
        if len(d1) == 0 or len(d2) == 0:
            # no distances measured for this pair, e.g., one of the
            # molecular targets is absent; the KS test is undefined here
            continue
        for n in range(min(d1.shape[1], d2.shape[1])):
            scores.append(ks_2samp(d1[:, n], d2[:, n]).statistic)
            norm += 1
    if norm == 0:  # no distances could be compared at all
        return 1.0
    score = np.sum(scores) / norm
    return score


class MaskGenerator:
    """Interface for mask generation based on a Picasso .hdf5 file.

    To generate a mask, run the following command with arguments of
    choice:

    ``mask =  MaskGenerator(*args1).generate_mask(*args2).mask``

    ...

    Attributes
    ----------
    binsize : tuple of floats
        Binsize used for histograming localizations (nm), one value
        for each dimension (x and y are always equal, z can be
        different).
    image : np.array
        Histogram of localizations used for creating the mask. The last
        step before applying threshold/extracting a binary mask.
    locs : pd.DataFrame
        Localizations list used for creating the mask.
    locs_path : str
        Path to .hdf5 with ``locs`` used for masking.
    mask : np.array
        Mask giving probability mass function of finding a structure in
        each pixel/voxel.
    ndim : int (default=None)
        Dimensionality of the mask. If None, it is deduced from
        localizations (if z given, 3D mask is created). Otherwise,
        it can be specified that 3D localizations are used for
        generating a 2D mask.
    pixelsize : float
        Camera pixel size (nm), from the localizations' metadata.
    roi : list of floats
        ROI width/height (nm), i.e., the field of view of the
        localizations (``lib.field_of_view``).
    sigma : float or tuple of floats
        Sigma used in gaussian filtering in nm, one value for each
        dimension (x and y are always equal, z can be different).
    thresh : float
        Otsu threshold (see, scikit-image) used for masking and
        area/volume calculation.
    x_min : float
        Starting value of localizations' x coordinate in nm.
        (default=0.0)
    x_max : float
        Highest value of localizations' x coordinate in nm (the width of
        the field of view).
    y_min : float
        Starting value of localizations' y coordinate in nm.
        (default=0.0)
    y_max : float
        Highest value of localizations' y coordinate in nm (the height
        of the field of view).
    z_min : float
        Starting value of localizations' z coordinate in nm.
    z_max : float
        Highest value of localizations' z coordinate in nm.

    Parameters
    ----------
    locs_path : str
        Path to the .hdf5 file with localizations/molecules.
    binsize : int or tuple of ints, optional
        Binsize used for histograming localizations (nm). If an integer
        is given, the same binsize is used for all dimensions. For a 3D
        mask, different bin sizes in xy and z can be specified by
        providing a tuple of 2 values. If a 2D mask is to be generated
        and a tuple of size 2 is given, the second value is ignored.
        Default is 130.
    sigma : int or tuple of ints, optional
        Sigma used for gaussian filtering (nm). If an integer is given,
        the same sigma is used for all dimensions. For a 3D mask,
        different sigmas in xy and z can be specified by providing a
        tuple of 2 values. If a 2D mask is to be generated and a tuple
        of size 2 is given, the second value is ignored. Default is 500.
    ndim : int, optional
        Dimensionality of the mask (2 or 3). If None, the dimensionality
        is taken from the loaded localizations/molecules. Default is
        None.
    pixelsize : float, optional
        Camera pixel size in nm, used only to convert a localization
        file written before Picasso 1.0 (camera pixels) whose metadata
        lacks it, see ``io.load_locs``. Default is None.
    """

    def __init__(
        self,
        locs_path: str,
        binsize: int | tuple = 130,
        sigma: int | tuple = 500,
        ndim: int | None = None,
        pixelsize: float | None = None,
    ) -> None:
        # open localizations (coordinates in nm)
        locs, info = io.load_locs(locs_path, pixelsize=pixelsize)
        if "z" in locs.columns:
            self.locs = locs[["x", "y", "z"]]
        else:
            self.locs = locs[["x", "y"]]

        self.locs_path = locs_path
        self.ndim = (
            min(ndim, self.locs.shape[1])
            if ndim is not None
            else self.locs.shape[1]
        )
        self.set_binsize(binsize)
        self.set_sigma(sigma)

        self.mask = None
        self.thresh = None
        self.x_min = None
        self.y_min = None
        self.x_max = None
        self.y_max = None
        self.z_min = None
        self.z_max = None

        # camera pixel size
        self.pixelsize = lib.get_from_metadata(
            info, "Pixelsize", raise_error=True
        )

        # deduce roi (nm) from localizations metadata
        self.roi = list(lib.field_of_view(info))

    def set_binsize(self, binsize: int | tuple) -> None:
        """Convert the input binsize to a tuple of 2/3 values.

        Parameters
        ----------
        binsize : int or tuple
            Binsize used for histograming localizations (nm). If an
            integer is given, the same binsize is used for all
            dimensions. For a 3D mask, different bin sizes in xy and z
            can be specified by providing a tuple of 2 values. If a 2D
            mask is to be generated and a tuple of size 2 is given, the
            second value is ignored.
        """
        if isinstance(binsize, (int, float)):
            binsize = (binsize,) * self.ndim
        elif isinstance(binsize, (tuple, list)):
            assert len(binsize) == 2, (
                "If binsize is a tuple/list, it must have 2 values."
            )
            if self.ndim == 2:
                binsize = (binsize[0], binsize[0])
            else:
                binsize = (binsize[0], binsize[0], binsize[1])
        else:
            raise ValueError(
                "Binsize must be a single number or a tuple of 2 numbers."
            )
        self.binsize = binsize

    def set_sigma(self, sigma: int | tuple) -> None:
        """Convert the input sigma to a tuple of 2/3 values.

        Parameters
        ----------
        sigma : int or tuple
            Sigma used for gaussian filtering (nm). If an integer is
            given, the same sigma is used for all dimensions. For a 3D
            mask, different sigmas in xy and z can be specified by
            providing a tuple of 2 values. If a 2D mask is to be
            generated and a tuple of size 2 is given, the second value is
            ignored.
        """
        if isinstance(sigma, (int, float)):
            sigma = (sigma,) * self.ndim
        elif isinstance(sigma, (tuple, list)):
            assert len(sigma) == 2, (
                "If sigma is a tuple/list, it must have 2 values."
            )
            if self.ndim == 2:
                sigma = (sigma[0], sigma[0])
            else:
                sigma = (sigma[0], sigma[0], sigma[1])
        else:
            raise ValueError(
                "Sigma must be a single number or a tuple of 2 numbers."
            )
        self.sigma = sigma

    def render_locs(self) -> lib.FloatArray2D:
        """Render localizations histogram (2D or 3D), no blur.

        Uses ``picasso.render`` after preparing inputs.

        Returns
        -------
        image : lib.FloatArray2D
            The histogrammed localizations, at the mask's own bin size.
        """
        # prepare inputs for picasso.render: rendered pixels per nm, and
        # the field of view in nm
        oversampling = [1.0 / _ for _ in self.binsize]
        self.x_min = 0
        self.x_max = self.roi[0]
        self.y_min = 0
        self.y_max = self.roi[1]

        # 2D image
        if self.ndim == 2 or "z" not in self.locs.columns:
            _, image = render._render_hist(
                self.locs,
                oversampling[0],
                self.y_min,
                self.x_min,
                self.y_max,
                self.x_max,
            )
        # 3D image
        else:
            self.z_min = self.locs.z.min()
            self.z_max = self.locs.z.max()
            _, image = render.render_hist3d_anisotropic(
                self.locs["x"].to_numpy(),
                self.locs["y"].to_numpy(),
                self.locs["z"].to_numpy(),
                oversampling[0],
                oversampling[1],
                oversampling[2],
                self.y_min,
                self.x_min,
                self.y_max,
                self.x_max,
                self.z_min,
                self.z_max,
            )
        return image

    def generate_mask(
        self,
        apply_thresh: bool = False,
        mode: Literal["loc_den", "binary"] = "loc_den",
        thresh: float | None = None,
        verbose: bool = False,
    ) -> MaskGenerator:
        """Generate a mask (available after class initialization). The
        mask provides the probability mass function for finding a
        molecule in each mask pixel/voxel.

        Parameters
        ----------
        apply_thresh : bool, optional
            Whether or not apply Otsu thresholding to the density map
            mask. Does not apply to binary mask. Default is False.
        mode : {'loc_den', 'binary'}, optional
            If 'loc_den', mask giving probability mass function is
            created. If 'binary', a binary mask is created (i.e., each
            pixel/voxel specifies if a molecule can be found at the
            given region or not). Default is 'loc_den'.
        thresh : float, optional
            Threshold value to apply. If None, Otsu thresholding is used.
            Default is None.
        verbose : bool, optional
            Print the progress of the three mask-building steps. Default is
            False.

        Returns
        -------
        self : MaskGenerator
        """
        assert all(_ > 0 for _ in self.binsize), "Binsize must be positive."
        assert all(_ >= 0 for _ in self.sigma), "Sigma must be non-negative."
        assert len(self.binsize) == len(self.sigma) == self.ndim, (
            "Binsize and sigma must have the same number of values as "
            "the dimensionality of the mask."
        )
        if verbose:
            print(f"Generating a mask in {self.ndim}D.")
            print("Rendering localizations... (1/3)")
        image = self.render_locs()
        if verbose:
            print("Applying gaussian filter... (2/3)")
        sigma = [
            self.sigma[i] / self.binsize[i] for i in range(len(self.sigma))
        ]
        image = gaussian_filter(image, sigma=sigma, mode="constant")
        if verbose:
            print("Thresholding... (3/3)")
        image = np.float64(image / image.sum())
        self.image = deepcopy(image)
        self.thresh = (
            masking.threshold_otsu(image) if thresh is None else thresh
        )

        if mode == "loc_den":
            if apply_thresh:
                image[image < self.thresh] = 0
            self.mask = image
        elif mode == "binary":
            self.mask = np.zeros_like(image, dtype=np.float64)
            self.mask[image > self.thresh] = 1
        else:
            raise ValueError("mode must be either 'loc_den' or 'binary'.")
        self.mask = self.mask / self.mask.sum()
        return self

    def save_mask(self, path: str, save_png: bool = False) -> None:
        """Save the result in self.mask and/or in .npy/.png files.

        If .npy is saved, it is accompanied by a metadata .yaml file
        used for reading the mask in StructureSimulator.

        Parameters
        ----------
        path : str
            Where to save the mask; must end with ``.npy``.
        save_png : bool, optional
            Whether or not save the mask as .png (3D mask will be
            summed along z axis). Default is False.
        """
        if self.mask is None:
            return

        if not path.endswith(".npy"):
            raise ValueError("Path for saving mask must end with .npy")

        np.save(path, self.mask)
        self.save_mask_info(path)

        if save_png:
            outpath = os.path.splitext(path)[0] + ".png"
            if self.mask.ndim == 3:
                mask_ = np.sum(self.mask, axis=2)
            else:
                mask_ = self.mask
            mask_ = mask_ / mask_.max()  # normalized copy for the image
            im = Image.fromarray(np.uint8(mask_ * 255))
            im.save(outpath)

    def save_mask_info(self, path: str) -> None:
        """Save info about the mask in .yaml format.

        The extent of the mask (``x_min``, ``x_max``, ``y_min``, ``y_max``,
        ``z_min``, ``z_max``) is in nm and the file carries the format
        marker (``io.FORMAT_VERSION_ATTR``); masks written before Picasso
        1.0 stored the lateral extent in camera pixels (see
        ``legacy.mask_info_to_nm``).

        Parameters
        ----------
        path : str
            Path to save the mask.
        """
        # basic info (both 2D and 3D)
        info = {
            **lib.step_info("SPINNA"),
            io.FORMAT_VERSION_ATTR: io.FORMAT_VERSION,
            "Size (GB)": self.mask.nbytes / (1024**3),
            "File": path,
            "Binsize (nm)": [float(_) for _ in self.binsize],
            "Generated from": self.locs_path,
            "Gaussian blur (nm)": [float(_) for _ in self.sigma],
            "Camera pixelsize (nm)": self.pixelsize,
            "x_min": float(self.x_min),
            "x_max": float(self.x_max),
            "y_min": float(self.y_min),
            "y_max": float(self.y_max),
            "Number of molecules": len(self.locs),
            "Dimensionality": f"{self.mask.ndim}D",
            "Threshold value": float(self.thresh),
        }
        if self.mask.ndim == 3:  # 3D mask
            info["z_min"] = float(self.z_min)
            info["z_max"] = float(self.z_max)
            info["Volume (um^3)"] = float(
                1e-9 * np.prod(self.binsize) * (self.mask > self.thresh).sum()
            )
        else:  # 2D mask
            info["Area (um^2)"] = float(
                1e-6 * np.prod(self.binsize) * (self.mask > self.thresh).sum()
            )

        # save
        outpath = os.path.splitext(path)[0] + ".yaml"
        with open(outpath, "w") as file:
            yaml.dump(info, file)

    @property
    def area(self) -> float | None:
        """Calculate the area of the mask (2D case) in um^2.

        Returns
        -------
        area : float or None
            Area of the mask in um^2. If the mask is not generated yet
            or if it is 3D, None is returned.
        """
        if self.mask is None or self.mask.ndim != 2:
            return None
        area = 1e-6 * np.prod(self.binsize) * (self.mask > self.thresh).sum()
        return area

    @property
    def volume(self) -> float | None:
        """Calculate the volume of the mask (3D case) in um^3.

        Returns
        -------
        volume : float or None
            Volume of the mask in um^3. If the mask is not generated yet
            or if it is 2D, None is returned.
        """
        if self.mask is None or self.mask.ndim != 3:
            return None
        volume = 1e-9 * np.prod(self.binsize) * (self.mask > self.thresh).sum()
        return volume


class Structure:
    """Specify a structure (hetero/homomultimer).

    ...

    Attributes
    ----------
    title : str
        The name of the structure, must be defined at initialization.
    targets : list
        Names of molecular targets in the structure.
    x : dict
        x coordinates of each molecular target's molecules.
    y : dict
        y coordinates of each molecular target's molecules.
    z : dict
        z coordinates of each molecular target's molecules.

    Parameters
    ----------
    title : str
        The name of the structure.
    """

    def __init__(self, title: str) -> None:
        self.title = title
        self.targets = []
        self.x = {}
        self.y = {}
        self.z = {}

    def __repr__(self) -> str:
        display = [
            (
                f"Type: Structure, Title: {self.title}\n"
                f"Coordinates below: x, y, z (nm)\n"
            )
        ]
        for target in self.x.keys():
            display.append(f"{target}:")
            for x, y, z in zip(self.x[target], self.y[target], self.z[target]):
                display.append(f"{x}, {y}, {z}")

        return "\n".join(display) + "\n"

    def define_coordinates(
        self,
        target: str,
        x: list[float],
        y: list[float],
        z: list[float] | None = None,
    ) -> Structure:
        """Manually define coordinates of a given molecular target.

        Parameters
        ----------
        target : str
            Name of the molecular target.
        x : list of floats
            x coordinates of the molecular targets in nm.
        y : list of floats
            y coordinates of the molecular targets in nm.
        z : list of floats (default=None)
            z coordinates of the molecular targets in nm. If None, 2D
            structure is simulated.

        Returns
        -------
        self : Structure
        """
        if z is not None:  # 3D
            # assert equal lengths
            if not ((len(x) == len(y)) and (len(x) == len(z))):
                raise ValueError(
                    "x, y and z coordinates must have equal length."
                )
        else:  # 2D
            if not (len(x) == len(y)):  # assert equal lengths
                raise ValueError("x and y coordinates must have equal length.")
            z = [0] * len(x)

        # add name to self.targets if not present already
        if target not in self.targets:
            self.targets.append(target)
            self.x[target] = x
            self.y[target] = y
            self.z[target] = z
        else:  # append to the target info
            self.x[target].extend(x)
            self.y[target].extend(y)
            self.z[target].extend(z)
        return self

    def delete_target(self, target: str) -> None:
        """Delete a molecular target's information.

        Parameters
        ----------
        target : str
            Name of the molecular target to be deleted.
        """
        if target in self.targets:
            self.targets.remove(target)
            del self.x[target]
            del self.y[target]
            del self.z[target]

    def get_all_targets_count(self) -> int:
        """Find the number of all molecular targets in the structure.

        Returns
        -------
        n : int
            Number of all molecular targets in the structure.
        """
        n = sum([len(coords) for coords in self.x.values()])
        return n

    def get_ind_target_count(self, targets: str) -> list[int]:
        """Find the number of each molecular target in the structure.

        Parameters
        ----------
        targets : list of strs
            Names of molecular targets to be counted, If the target is
            not present, 0 is returned.

        Returns
        -------
        n : list
            Number of targets of each species in the structure. The
            same order as the input argument targets.
        """
        n = []
        for t in targets:
            if t in self.targets:
                n.append(len(self.x[t]))
            else:
                n.append(0)
        return n

    def get_max_nn(self, target1: str, target2: str) -> int:
        """Find the maximum number of nearest neighbors between two
        molecular targets in the structure.

        Parameters
        ----------
        target1, target2 : str
            Names of the molecular targets.

        Returns
        -------
        n : int
            Maximum number of nearest neighbors between the two targets.
        """
        if target1 not in self.targets or target2 not in self.targets:
            return 0
        elif target1 == target2:
            return max(len(self.x[target1]) - 1, 0)
        else:
            n1 = len(self.x[target1])
            n2 = len(self.x[target2])
            return min(n1, n2)

    def get_info(self) -> dict:
        """Get the structure information in a dictionary format.

        Returns
        -------
        info : dict
            Dictionary with the structure information, including title,
            molecular targets and their coordinates.
        """
        info = {
            "Structure title": self.title,
            "Molecular targets": self.targets,
        }
        for target in self.targets:
            info[f"{target}_x"] = self.x[target]
            info[f"{target}_y"] = self.y[target]
            info[f"{target}_z"] = self.z[target]
        return info

    def restart(self) -> Structure:
        """Delete all molecular targets, reset the structure but keep
        its title.

        Returns
        -------
        self : Structure
            The emptied structure, so calls can be chained.
        """
        self.targets = []
        self.x = {}
        self.y = {}
        self.z = {}
        return self

    def save(self, path: str) -> None:
        """Save the structure in a .yaml file.

        Parameters
        ----------
        path : str
            Path to save the structure. Must end with .yaml.
        """
        if not path.endswith(".yaml"):
            raise ValueError("Path for saving structure must end with .yaml")
        info = self.get_info()
        io.save_info(path, [info])


class StructureSimulator:
    """Simulate positions of one structure using CSR, taking into
    account labeling efficiency and label uncertainty for each
    molecular target as well as the number of structures to be
    simulated. Rotates each structure randomly as a rigid body in 2D or
    3D.

    Mask can be applied to structure centers after generating it with
    MaskGenerator. This provides mask metadata required for the
    simulation. Masking consists of drawing the given number of
    structures from a multinomial distribution (given by the mask) to
    distribute centers across mask pixels/voxels. The mask can be a
    binary mask or a local density map. Next, the structure centers are
    CSR distributed within the mask pixels/voxels.

    2D and 3D simulations and masking are available.

    ...

    Attributes
    ----------
    c_pos : np.array
        Positions of centers of structures (nm).
    N : int
        Number of structures to be simulated. Note: this is usually
        not equal to the number of molecular targets simulated.
    depth : float (default=None)
        Depth of the simulated ROI (nm). If None and width and height
        are provided, 2D ROI is simulated. If specified and no mask is
        given, 3D ROI is simulated. If mask is provided, ROI is
        overwritten from mask.
    height : float (default=None)
        Height of the simulated ROI (nm). If None, mask must be
        provided. If mask is provided, ROI is overwritten from mask.
    label_unc : float or list of floats
        Label uncertainty of each molecular target (nm). Must follow
        the order specified in self.structures.targets. Lies in the range
        (0, inf).
    le : float or list of floats
        labeling efficiency of each molecular target simulated. Must
        follow the order specified in self.structures.targets. Lies in the
        range [0, 1].
    mask : lib.FloatArray2D or None
        Array specifying expected number of structures to be simulated
        in each mask pixel/voxel. If None, width, height and optionally
        depth must be provided to generate a rectangular ROI.
    mask_info : dict
        Mask metadata, containing info about size of masked ROI, etc.
        Must come from the .yaml metadata file created by
        MaskGenerator.
    N : int
        Number of structures to be simulated.
    structures : Structure
        Instance of the Structure class, determining molecular
        targets' names and their positions for a single structure.
    pos : dict
        Simulated positions of all molecular target species, offset by
        structure centers and label uncertainty (before labeling
        efficiency).
    pos_obs : dict
        Observed positions of all molecular targets' species (after
        labeling efficiency).
    random_rot_mode : {"3D", "2D", None} (default="2D")
        Mode of random rotation of structures. If "3D", structures are
        rotated randomly in 3D. If "2D", structures are rotated
        randomly in 2D about z axis. If None, structures are not
        rotated.
    width : float (default=None)
        Width of the simulated ROI (nm). If None, mask must be
        provided. If mask is provided, ROI is overwritten from mask.
    x_min, x_max, y_min, y_max, z_min, z_max : float
        Lowest/highets value of structures' x/y/z coordinate in nm.
        z_min and z_max are specified for 3D simulation only.

    Parameters
    ----------
    structure : Structure
        Instance of the ``Structure`` class, determining molecular
        targets' names and their positions for a single structure.
    N_structures : int
        Number of structures to be simulated.
    le : float or list of floats
        labeling efficiency of each molecular target (nm). Must
        follow the order specified in self.structures.targets. Lies in
        the range [0, 1].
    label_unc : float or list of floats
        Label uncertainty of each molecular target (nm). Must follow the
        order specified in self.structures.targets. Lies in the range
        (0, inf).
    mask : lib.FloatArray2D or None, optional
        Mask to specify the region of interest (ROI) for the simulation.
        Default is None.
    mask_info : dict or None, optional
        Information about the mask, such as its size and position, see
        class Attributes. Default is None.
    width, height, depth : float or None, optional
        Dimensions of the region of interest (ROI) for the simulation in
        nm. Depth is required only for 3D data. If ``mask`` is not
        specified, ROI must be provided. Default is None.
    random_rot_mode : {'3D', '2D'} or None, optional
        Random rotation mode for the simulation. If None, no rotations
        are applied. Default is '2D'.
    """

    def __init__(
        self,
        structure: Structure,
        N_structures: int,
        le: float | list[float],
        label_unc: float | list[float],
        mask: lib.FloatArray2D | None = None,
        mask_info: dict | None = None,
        width: float | None = None,
        height: float | None = None,
        depth: float | None = None,
        random_rot_mode: Literal["2D", "3D"] | None = "2D",
    ) -> None:
        self.structure = structure
        self.le = le
        self.N = N_structures
        self.label_unc = label_unc
        self.random_rot_mode = random_rot_mode

        self.c_pos = None
        self.pos = {}
        self.pos_obs = {}
        self.read_mask_and_ROI(mask, mask_info, width, height, depth)

    def read_mask_and_ROI(
        self,
        mask: lib.FloatArray2D | None = None,
        mask_info: dict | None = None,
        width: float | None = None,
        height: float | None = None,
        depth: float | None = None,
    ) -> None:
        """Read mask and/or ROI.

        By default, one of the two must be specified. If both are
        given, mask overwrites the ROI.

        Parameters
        ----------
        mask : lib.FloatArray2D, optional
            Probability mass function of finding a molecule in each
            pixel/voxel, from :class:`MaskGenerator`. Default None.
        mask_info : dict, optional
            The mask's metadata, giving the camera pixel size and the ROI
            bounds it was built on. Required with ``mask``. Default None.
        width, height : float, optional
            Extent of the ROI in nm, used when no mask is given.
        depth : float, optional
            Axial extent of the ROI in nm, used when no mask is given. None
            simulates in 2D.
        """
        # ROI: width, height and depth #
        if mask is None:
            self.mask = None
            self.mask_info = None

            self.width = width
            self.height = height
            self.depth = depth

            self.x_min = 0
            self.x_max = width
            self.y_min = 0
            self.y_max = height

            if depth is not None:
                self.z_min = -depth / 2
                self.z_max = depth / 2
            else:
                self.z_min = None
                self.z_max = None

            return

        # Mask is given #
        elif mask is not None and mask_info is not None:
            # Load the ROI and mask attributes (nm; a mask written before
            # Picasso 1.0 stored its lateral extent in camera pixels)
            io.check_format_version(
                mask_info.get(io.FORMAT_VERSION_ATTR), kind="mask"
            )
            if io.FORMAT_VERSION_ATTR not in mask_info:
                from . import legacy

                mask_info = legacy.mask_info_to_nm(mask_info)
            self.x_min = mask_info["x_min"]
            self.x_max = mask_info["x_max"]
            self.y_min = mask_info["y_min"]
            self.y_max = mask_info["y_max"]

            self.width = self.x_max - self.x_min  # width in nm
            self.height = self.y_max - self.y_min  # height in nm

            if mask.ndim == 3:
                # z coordiantes are given in nm already (picasso)
                self.z_min = mask_info["z_min"]
                self.z_max = mask_info["z_max"]
                self.depth = self.z_max - self.z_min  # depth in nm
            else:
                self.z_min = None
                self.z_max = None
                self.depth = None

            # convert the mask to probabilities + set attributes
            mask = mask.astype(np.float64)
            self.mask = mask / mask.sum()
            self.mask_info = mask_info

        elif mask is not None and not mask_info:
            raise ValueError(
                "If mask is given, mask_info must be given as well."
            )

        else:
            raise ValueError("Please provide information for mask or ROI.")

    def simulate_centers(self) -> None:
        """Simulate positions of centers of structures in 2D or 3D with
        or without masking."""
        self.c_pos = None

        # no need to run anything if no structures are provided
        if self.N == 0:
            return

        if self.mask is None:
            self.simulate_centers_CSR()
        else:
            self.simulate_centers_mask()

    def simulate_centers_CSR(self) -> None:
        """Simulate CSR distributed structure center positions on a
        rectangular ROI (2D or 3D)."""
        # simulate x, y and z coordinates (in nm)
        x = np.random.uniform(self.x_min, self.x_max, self.N)
        y = np.random.uniform(self.y_min, self.y_max, self.N)
        if self.depth is not None:
            z = np.random.uniform(self.z_min, self.z_max, self.N)
            self.c_pos = np.stack((x, y, z)).T
        else:
            self.c_pos = np.stack((x, y)).T

    def simulate_centers_mask(self) -> None:
        """Simulate CSR distributed structure centers within the mask
        in 2D or 3D."""
        if self.mask.ndim == 2:
            self.simulate_centers_mask_2D()
        elif self.mask.ndim == 3:
            self.simulate_centers_mask_3D()
        else:
            raise IndexError("Incorrect mask dimensionality.")

    def simulate_centers_mask_2D(self) -> None:
        """Simulate CSR distributed structure centers within the mask
        in 2D.

        Draw numbers of structures in each mask pixel using a
        multinomial distribution (provided by the mask). Then,
        generate random positions of structure centers within each
        mask pixel."""
        # Get mask pixel size #
        binsize = self.mask_info["Binsize (nm)"]
        if isinstance(binsize, (int, float)):
            binsize = [binsize, binsize]

        # Draw from multinomial distribution #
        rng = np.random.default_rng()
        # find the number of structures to be simulated in each mask
        # pixel; numpy function only allows 1D arrays, thus this needs
        # to be later modified
        counts = rng.multinomial(self.N, pvals=self.mask.ravel())

        # CSR positions are generated using np.random.uniform();     #
        # It takes in inputs low and high specifying the min and max #
        # value of the random float generated.                       #
        # The first step is to generate a meshgrid; this will be used
        # when counting number of locs per mask pixel/voxel;
        # Lastly, let us consider the 'low' argument at first, since
        # creating high will be trivial, see below.
        bins_x_left = np.arange(self.x_min, self.x_max, binsize[0])
        bins_y_left = np.arange(self.y_min, self.y_max, binsize[1])
        bins_x_left, bins_y_left = np.meshgrid(bins_x_left, bins_y_left)

        # Then, 'low' argument is found by copying left bins edges
        # counts many times
        lows_x = np.repeat(bins_x_left.ravel(), counts)
        lows_y = np.repeat(bins_y_left.ravel(), counts)

        # 'high' is simply shifted by binsize in nm
        highs_x = lows_x + binsize[0]
        highs_y = lows_y + binsize[1]

        # generate random positions within mask pixels
        x = np.random.uniform(lows_x, highs_x)
        y = np.random.uniform(lows_y, highs_y)

        # Save center positions #
        self.c_pos = np.stack((x, y)).T

    def simulate_centers_mask_3D(self) -> None:
        """Simulate CSR distributed structure centers within the mask
        in 3D.

        Similar to 2D; see comments in self.simulate_centers_mask_2D
        for code explanation."""
        binsize = self.mask_info["Binsize (nm)"]
        if isinstance(binsize, (int, float)):
            binsize = [binsize, binsize, binsize]
        rng = np.random.default_rng()
        counts = rng.multinomial(self.N, pvals=self.mask.ravel())

        bins_x_left = np.arange(self.x_min, self.x_max, binsize[0])
        bins_y_left = np.arange(self.y_min, self.y_max, binsize[1])
        bins_z_left = np.arange(self.z_min, self.z_max, binsize[2])
        bxl, byl, bzl = np.meshgrid(bins_x_left, bins_y_left, bins_z_left)

        lows_x = np.repeat(bxl.ravel(), counts.ravel())
        lows_y = np.repeat(byl.ravel(), counts.ravel())
        lows_z = np.repeat(bzl.ravel(), counts.ravel())
        highs_x = lows_x + binsize[0]
        highs_y = lows_y + binsize[1]
        highs_z = lows_z + binsize[2]

        x = np.random.uniform(lows_x, highs_x)
        y = np.random.uniform(lows_y, highs_y)
        z = np.random.uniform(lows_z, highs_z)
        self.c_pos = np.stack((x, y, z)).T

    def simulate_all_targets(self) -> None:
        """Simulate and randomly rotate all molecular targets, given
        center positions. Takes into account label uncertainty but does
        not simulate labeling efficiency."""
        if self.c_pos is not None:
            self.pos = {}
            # generate random rotations
            rotations = random_rotation_matrices(
                len(self.c_pos), mode=self.random_rot_mode
            )

            # iterate over each molecular target species separately
            for i, target in enumerate(self.structure.targets):
                x = self.structure.x[target]
                y = self.structure.y[target]
                z = self.structure.z[target]  # required for 3D rotation

                # initialize x,y,z coordinates for each structure
                coords = self.initialize_coordinates(x, y, z)
                # rotate each structure separetely
                coords = self.rotate_structures(coords, rotations)
                # extract x and y coordinates in case of 2D simulation
                if self.depth is None:
                    coords = coords[:, :, :2]
                # shift rotated molecules by center positions
                coords += np.expand_dims(self.c_pos, 1)
                # add label uncertainty
                coords = np.random.normal(loc=coords, scale=self.label_unc[i])
                # reshape the resulting array to x,y,z coordinates
                coords = self.reshape_coordinates(coords)

                # save positions of the molecular targets
                self.pos[target] = coords

    def initialize_coordinates(
        self,
        x: list[float],
        y: list[float],
        z: list[float],
    ) -> lib.FloatArray3D:
        """Initialize coordinates of molecular targets as a 3D array.

        Parameters
        ----------
        x, y, z : list
            x/y/z coordinates of a single molecular target species.

        Returns
        -------
        coords : lib.FloatArray3D
            Array of shape (N, M, 2) for 2D or (N, M, 3) for 3D, where
            N is number of structures and M is the number of molecular
            targets in the structure.
        """
        # initialize single structure
        coords = np.stack((x, y, z)).astype(np.float32).T
        # extend to N structures
        coords = np.tile(coords, reps=(self.N, 1, 1))
        return coords

    def rotate_structures(
        self,
        coords: lib.FloatArray3D,
        rotations: lib.FloatArray3D,
    ) -> lib.FloatArray3D:
        """Rotate coordinates of each molecular target with a defined
        rotation.

        Parameters
        ----------
        coords : np.3darray
            Array of shape (N, M, 3) specifying x,y,z coordinates of
            each rotated molecular target.
            N - number of structures/structures;
            M - number of molecular targets in the structure.
        rotations : np.3darray
            Array of shape (N, 3, 3) specifying rotation matrices for
            each structure.

        Returns
        -------
        coords_rot : np3darray
            Array of shape (N, M, 3) with the rotated coordinates.
        """
        N, M, _ = coords.shape
        # reshape matrices to allow matrix multiplication
        coords_ = coords.reshape(N * M, 3)
        # rotation matrix for each molecule (not structure)
        rotations_ = np.repeat(rotations, M, axis=0)

        # apply the rotations and reshape
        coords_rot = Rotation.from_matrix(rotations_).apply(coords_)
        coords_rot = coords_rot.reshape(N, M, 3)
        return coords_rot

    def reshape_coordinates(
        self, coords: lib.FloatArray3D
    ) -> lib.FloatArray2D:
        """Reshape x,y,z coordinates to a 2D array for saving
        molecular targets' positions.

        Parameters
        ----------
        coords : np.array
            Array of shape N, M, 2) (2D) or (N, M, 3) (3D), specifying
            x,y,z coordinates of molecular targets, where N is the
            number of structures and M is the number of molecular
            targets in a single structure.

        Returns
        -------
        coords : np.array
            Reshaped array.
        """
        N, M, ndim = coords.shape
        output_shape = (N * M, ndim)
        return coords.reshape(output_shape)

    def simulate_le(self) -> None:
        """Simulate labeling efficiency by randomly choosing molecular
        targets."""
        if self.pos:
            self.pos_obs = {}
            # iterate over all molecular targets species
            for i, target in enumerate(self.pos.keys()):
                N = len(self.pos[target])  # total number of molecules
                # indeces to be kept after LE correction
                le_idx = np.random.choice(
                    N, size=int(N * self.le[i]), replace=False
                )
                # extract molecules (LE)
                self.pos_obs[target] = self.pos[target][le_idx, :]

    def run(
        self,
        save_centers: bool = False,
        save_all_mol: bool = False,
        save_obs_mol: bool = False,
        path_base: str | None = None,
    ) -> StructureSimulator:
        """Simulate positions of structure centers, arrangement of
        molecular targets around structures and labeling efficiency.

        Allows saving of molecular targets and structure centers.

        Parameters
        ----------
        save_centers : bool (defaul=False)
            Whether or not to save centers of structures.
        save_all_mol : bool (default=False)
            Whether or not to save all simulated molecular targets'
            positions.
        save_obs_mol : bool (default=False)
            Whether or not to save observed positions of molecular
            targets, i.e., after labeling efficiency correction.
        path_base : str (default=None)
            Path base for saving files. Suffixes are automatically
            generated for each molecular target species.

        Returns
        -------
        self : StructureSimulator
        """
        self.simulate_centers()
        self.simulate_all_targets()
        self.simulate_le()

        if any([save_centers, save_all_mol, save_obs_mol]):
            if path_base is not None:
                self.save(
                    path_base=path_base,
                    centers=save_centers,
                    all_mol=save_all_mol,
                    obs_mol=save_obs_mol,
                )
            else:
                raise ValueError("Please specify path_base for saving.")

        return self

    def save(
        self,
        path_base: str,
        centers: bool = True,
        all_mol: bool = True,
        obs_mol: bool = True,
        pixelsize: float | None = None,
    ) -> None:
        """Save center positions, all molecular targets and the observed
        ones in .hdf5 format compatible to read with Picasso: Render.

        The coordinates are saved in nm, with the ROI as the field of
        view: ``Width``/``Height`` are the number of camera pixels
        covering it (``floor(extent / pixelsize) + 1``).

        Parameters
        ----------
        path_base : str
            Path base for saving files. Suffixes are automatically
            generated.
        centers : bool (default=True)
            Whether or not to save centers of structures.
        all_mol : bool (default=True)
            Whether or not to save all simulated molecular targets'
            positions.
        obs_mol : bool (default=True)
            Whether or not to save observed positions of molecular
            targets, i.e., after labeling efficiency correction.
        pixelsize : float, optional
            Camera pixel size (nm) recorded in the metadata. Required if
            no mask is given; otherwise the mask metadata's ("Camera
            pixelsize (nm)") is used. Default is None.
        """
        if self.mask_info is not None:
            pixelsize = self.mask_info["Camera pixelsize (nm)"]
        if pixelsize is None:
            raise ValueError(
                "Pass the camera pixel size (pixelsize, nm) to record in "
                "the metadata; without a mask there is none to take it "
                "from."
            )
        pixelsize = float(pixelsize)

        # yaml metadata
        info = [
            {
                "Height": int(self.height // pixelsize) + 1,
                "Width": int(self.width // pixelsize) + 1,
                "Frames": 1,  # some arbitrary number
            },
            {
                **lib.step_info("SPINNA"),
                "Pixelsize": pixelsize,
            },
        ]

        # centers
        if centers and self.c_pos is not None:
            path = f"{path_base}_centers.hdf5"
            io.save_locs(path, coords_to_locs(self.c_pos, lp=1.0), info)

        for i, name in enumerate(self.structure.targets):
            # all molecular targets
            if all_mol and self.pos is not None:
                path = f"{path_base}_{name}_all_mols.hdf5"
                locs = coords_to_locs(self.pos[name], lp=self.label_unc[i])
                io.save_locs(path, locs, info)

            # observed molecular targets
            if obs_mol and self.pos_obs is not None:
                path = f"{path_base}_{name}_obs_mols.hdf5"
                locs = coords_to_locs(self.pos_obs[name], lp=self.label_unc[i])
                io.save_locs(path, locs, info)


class StructureMixer:
    """Interface for mixing different structures for simulations.

    ...

    Attributes
    ----------
    label_unc : dict
        Dictionary with molecular target names as keys and labeling
        uncertainty (due to the probe size) of these targets in nm as
        values. These are used as sigmas of Gaussian distributions
        that are used to shift the coordinates of the molecules. The
        molecular target names given must be the same as in
        self.structures. Alternatively, "ALL" can be used as the key and
        this will be applied to all molecular targets.
    le : dict
        Dictionary with molecular target names as keys and labeling
        efficiencies of these targets as values (float between 0 and
        1). The molecular target names given must be the same as in
        self.structures. Alternatively, "ALL" can be used as the key and
        this will be applied to all molecular targets.
    mask_dict : dict
        Dictionary of the form {"mask": mask, "info": mask_info}, where
        mask and mask_info are defined below.
    mask : dict
        Dictionary with molecular target names as keys and masks of
        these targets as values. The masks are 2D or 3D numpy.arrays
        giving the probabilites of finding a molecule of the given
        target in each mask pixel (2D) or voxel (3D). The molecular
        target names given must be the same as in self.structures.
        Alternatively, "ALL" can be used as the key and this will be
        applied to all molecular targets.
    mask_info : dict
        Dictionary with molecular target names as keys and masks'
        metadata as values. The masks should be created using
        MaskGenerator. Metadata specify the dimensions of the mask,
        its pixel/voxel size, etc. The molecular target names given
        must be the same as in self.structures. Alternatively, "ALL"
        can be used as the key and this will be applied to all
        molecular targets.
    nn_counts : dict or "auto"
        Dictionary with pairs of molecular target names as keys and
        the number of nearest neighbors between these pairs that are
        considered, for example, at fitting, as values. The keys must
        have the format "target1-target2". If "auto" the values are
        found automatically, see documentation.
    structures : list of SingleStructures
        List of structures that are to be simulated. These specify the
        molecular target names for each structure as well as the
        spatial coordinates of the molecular targets within each
        structure.
    targets : list of strs
        List of all unique molecular target names present across all
        structures in self.structures.
    random_rot_mode : {"3D", "2D", None} (default="2D")
        Mode of random rotation of structures. If "3D", structures are
        rotated randomly in 3D. If "2D", structures are rotated
        randomly in 2D. If None, structures are not rotated.
    simulators : list of StructureSimulators
        List of StructureSimulator instances, one for each structure in
        self.structures.
    roi : list of floats
        Width, height and depth of the simulated ROI in nm. If mask is
        provided, ROI is overwritten using the mask metadata. If width,
        height and depth are None, mask_dict must be specified. If
        width and height are given, but no mask and depth is provided,
        2D simulation will be conducted. If width, height and depth are
        given but no mask is provided, 3D simulation will be conducted.

    Parameters
    ----------
    structures : list of Structure
        List of structures to be simulated.
    label_unc : dict
        Dictionary with molecular target names as keys and their
        labeling uncertainties in nm as values.
    le : dict
        Dictionary with molecular target names as keys and their
        localisation errors in nm as values.
    mask_dict : dict or None, optional
        Dictionary with molecular target names as keys and masks of
        these targets as values. The masks are 2D or 3D numpy.arrays
        giving the probabilites of finding a molecule of the given
        target in each mask pixel (2D) or voxel (3D). The molecular
        target names given must be the same as in self.structures.
        Alternatively, "ALL" can be used as the key and this will be
        applied to all molecular targets. Default is None.
    width, height, depth : float or None
        Dimensions of the simulated region of interest (ROI) in nm.
        If mask is provided, ROI is overwritten using the mask metadata.
        If width, height and depth are None, mask_dict must be
        specified. If width and height are given, but no mask and depth
        is provided, 2D simulation will be conducted. If width, height
        and depth are given but no mask is provided, 3D simulation will
        be conducted.
    random_rot_mode : {'2D', '3D'} or None
        Mode of random rotation of structures. If "3D", structures are
        rotated randomly in 3D. If "2D", structures are rotated
        randomly in 2D. If None, structures are not rotated. Default
        is '2D'.
    nn_counts : dict or "auto"
        Dictionary with pairs of molecular target names as keys and
        the number of nearest neighbors between these pairs that are
        considered, for example, at fitting, as values. The keys must
        have the format "target1-target2". If "auto" the values are
        found automatically, see documentation.
    """

    def __init__(
        self,
        structures: list[Structure],
        label_unc: dict,
        le: dict,
        mask_dict: dict | None = None,
        width: float | None = None,
        height: float | None = None,
        depth: float | None = None,
        random_rot_mode: Literal["2D", "3D"] | None = "2D",
        nn_counts: Literal["auto"] | dict = "auto",
    ) -> None:
        self.structures = structures
        self.label_unc = label_unc
        self.le = le
        self.mask_dict = mask_dict
        self.roi = [width, height, depth]
        self.random_rot_mode = random_rot_mode
        self.nn_counts = nn_counts
        # StructureSimulator instances (one for each structure)
        self.simulators = []

        # check for correct input types
        self.ensure_correct_input()

        # get all unique molecular targets names given in
        # self.structures
        self.targets = self.get_target_names()

        # check if all inputs are compatible with each other, i.e.,
        # contain info for all molecular targets in self.structures
        self.ensure_consistency()

    def get_target_names(self) -> list[str]:
        """Extract unique molecular target names given in
        ``self.structures`` into ``self.targets``.

        Returns
        -------
        targets : list of strs
            List of all unique molecular target names present across all
            structures in self.structures.
        """
        targets = []
        for structure in self.structures:
            for target in structure.targets:
                if target not in targets:
                    targets.append(target)
        return targets

    def ensure_correct_input(self) -> None:
        """Ensure correct formats are input at initialization."""
        self.check_structures()
        self.check_label_unc()
        self.check_le()
        self.check_mask_and_roi()

    def check_structures(self) -> None:
        """Check if self.structures has correct format."""
        if isinstance(self.structures, Structure):  # single structure case
            self.structures = [self.structures]
        elif not isinstance(self.structures, list):
            raise TypeError("Please input structures as a list.")
        elif any([not isinstance(m, Structure) for m in self.structures]):
            raise TypeError(
                "All structures must be instances of the Structure class."
            )

    def check_label_unc(self) -> None:
        """Check if self.label_unc has correct format."""
        if not isinstance(self.label_unc, dict):
            raise TypeError(
                "labeling uncertainties must be input as a dictionary.\n"
                "Please provide molecular target name(s) as key(s) and"
                " labeling uncertainties in nm as corresponding values,"
                " e.g.:\n"
                '{"CD80", 2.3, "PDL1", 1.89}.'
            )
        if not all(
            [
                isinstance(label_unc, Number)
                for label_unc in self.label_unc.values()
            ]
        ):
            raise TypeError("labeling uncertainties must be positive numbers.")
        if not all([label_unc >= 0 for label_unc in self.label_unc.values()]):
            raise ValueError(
                "labeling uncertainties must be positive numbers."
            )

    def check_le(self) -> None:
        """Check if ``self.le`` has correct format."""
        if not isinstance(self.le, dict):
            raise TypeError(
                "labeling efficiencies must be input as a dictionary.\n"
                "Please provide molecular target name(s) as key(s) and"
                " labeling efficiencies (between 0.0 and 1.0) as"
                " corresponding values, e.g.:\n"
                '{"CD80", 0.53, "PDL1", 0.6}.'
            )
        if not all([isinstance(le, Number) for le in self.le.values()]):
            raise TypeError(
                "labeling efficiencies must be floats between zero and one."
            )
        if not all([0 < le <= 1 for le in self.le.values()]):
            raise ValueError(
                "labeling efficiencies must be floats between zero and one."
            )

    def check_mask_and_roi(self) -> None:
        """Check if ``self.mask_dict`` and ``self.roi`` have correct
        format."""
        if self.mask_dict is None:
            if self.roi[0] is not None and self.roi[1] is not None:
                self.mask = None
                self.mask_info = None
                self.ensure_correct_roi()
                return
            else:
                raise TypeError(
                    "If no mask is provided, ROI dimensions must be provided."
                )
        else:
            self.roi = [None, None, None]
            mask_shapes = [_.shape for _ in self.mask_dict["mask"].values()]
            assert all(
                [mask_shapes[0] == mask_shape for mask_shape in mask_shapes]
            ), "All masks must have the same shape."
            self.mask = self.mask_dict["mask"]
            self.mask_info = self.mask_dict["info"]

    def ensure_correct_roi(self) -> None:
        """Check if ``self.roi`` has correct format."""
        width, height, depth = self.roi
        try:
            width = float(width)
            height = float(height)
        except ValueError:
            raise TypeError("Width and height must be positive numbers.")
        if width <= 0 or height <= 0:
            raise ValueError("Width and height must be positive numbers.")
        if depth is not None:
            try:
                depth = float(depth)
            except ValueError:
                raise TypeError("Depth must be a positive numbers.")
            if depth <= 0:
                raise ValueError("Depth must be a positive numbers.")

    def ensure_consistency(self) -> None:
        """Check if all input parameters are consistent with each
        other, i.e., that the molecular targets listed in
        ``self.structures`` are found in all input dictionaries given in
        ``self.__init__()``."""
        for target in self.targets:
            if (
                "ALL" not in self.label_unc.keys()
                and target not in self.label_unc.keys()
            ):
                raise KeyError(
                    f"{target} defined in the model was not specified in"
                    " self.label_unc."
                )
            if "ALL" not in self.le.keys() and target not in self.le.keys():
                raise KeyError(
                    f"{target} defined in the model was not specified in"
                    " self.le."
                )
        if self.nn_counts != "auto":
            if isinstance(self.nn_counts, dict):
                for i, target1 in enumerate(self.targets):
                    for target2 in self.targets[i:]:
                        if f"{target1}-{target2}" not in self.nn_counts.keys():
                            raise KeyError(
                                f"{target1}-{target2} defined in"
                                " the model was not specified in"
                                " self.nn_counts."
                            )
            else:
                raise TypeError(
                    "Please input nearest neighbor counts as a dictionary or"
                    " choose the automatic values by inputting 'auto'."
                )

    def run_simulation(
        self,
        N_structures: list | lib.IntArray1D,
        path: str = "",
    ) -> dict:
        """Run a simulation with the given numbers of structures.

        Parameters
        ----------
        N_structures : list or lib.IntArray1D
            Each element gives the number of structures to be simulated.
            Must have the same number of elements as self.structures as
            well as the same ordering.
        path : str (default='')
            Path to save simulated molecules. If '' is given, the
            molecules are not saved. When saving molecules, "_sim_" and
            molecular targets' names will be appended to path.

        Returns
        -------
        all_locs : dict
            Dictionary with simulated molecular targets' names as keys
            and spatial coordinates of localizations (from combined
            simulations for each structure) as values.
        """
        if not isinstance(N_structures, list) and (
            not isinstance(N_structures, np.ndarray) and N_structures.ndim != 1
        ):
            raise TypeError(
                "Please input numbers of structures as a list or 1D array."
            )
        if any([N < 0 for N in N_structures]):
            raise ValueError("Numbers of structures must be positive numbers.")

        # list to store coordinates of simulated molecules
        sim_results = []
        self.simulators = []
        for i, structure in enumerate(self.structures):
            # get inputs for random distribution #
            targets = structure.targets
            # labeling efficiency
            if "ALL" in self.le.keys():
                le = [self.le["ALL"] for _ in targets]
            else:
                le = [self.le[t] for t in targets]
            # label uncertainty
            if "ALL" in self.label_unc.keys():
                label_unc = [self.label_unc["ALL"] for _ in targets]
            else:
                label_unc = [self.label_unc[t] for t in targets]
            # mask and metadata
            mask, mask_info = self.extract_mask(structure)
            # ROI
            width, height, depth = self.roi

            # generate random distribution
            simulator = StructureSimulator(
                structure=structure,
                N_structures=N_structures[i],
                le=le,
                label_unc=label_unc,
                mask=mask,
                mask_info=mask_info,
                width=width,
                height=height,
                depth=depth,
                random_rot_mode=self.random_rot_mode,
            ).run()
            self.simulators.append(simulator)
            sim_results.append(simulator.pos_obs)

        # convert simulation results into correct format
        all_locs = self.convert_sim_results(sim_results)

        if path:
            self.save(path, all_locs)

        return all_locs

    def extract_mask(
        self,
        structure: Structure,
    ) -> tuple[lib.FloatArray2D, dict] | tuple[None, None]:
        """Extract masks and metadata for the given structure.

        If a heteromultimer is simulated, weighted average of masks is
        used. In this case, it is assumed that masks have the same
        shape.

        Parameters
        ----------
        structure : Structure
            Structure to be simulated.

        Returns
        -------
        mask : lib.FloatArray2D or None
            Mask for the given molecular targets.
        mask_info : dict or None
            Metadata for the mask.
        """
        targets = structure.targets
        if self.mask is not None:
            if "ALL" in self.mask.keys():
                mask = self.mask["ALL"]
                mask_info = self.mask_info["ALL"]
            else:
                if len(targets) == 1:
                    mask = self.mask[targets[0]]
                else:  # multiplied masks
                    mask = np.ones_like(self.mask[targets[0]])
                    n_molecules = structure.get_ind_target_count(targets)
                    for n, target in zip(n_molecules, targets):
                        mask *= n * self.mask[target]
                    mask /= mask.sum()  # normalize
                mask_info = self.mask_info[targets[0]]
        else:
            mask = None
            mask_info = None
        return mask, mask_info

    def convert_sim_results(self, sim_results: list[lib.FloatArray2D]) -> dict:
        """Convert sim_results calculated by multiple
        ``StructureSimulator``'s into a dictionary with molecules
        ordered by their molecular targets' names.

        Parameters
        ----------
        sim_results : list of lib.FloatArray2D
            Each element contains spatial coordinates of simulated
            molecules for each simulated structure.

        Returns
        -------
        all_locs : dict
            Dictionary with simulated molecular targets' names as keys
            and spatial coordinates of localizations (from combined
            simulations for each structure) as values.
        """
        # initialize output
        all_locs = {t: [] for t in self.targets}

        # append coordinates to each
        for result in sim_results:
            targets = result.keys()
            for target in targets:
                coords = result[target]
                all_locs[target].append(coords)

        # concatenate coordinates for each molecular target species
        for target in all_locs:
            locs = all_locs[target]
            if len(locs):
                locs = np.concatenate(locs)
            all_locs[target] = locs

        return all_locs

    def save(
        self,
        path: str,
        all_locs: dict,
        lp: float = 1.0,
        pixelsize: float | None = None,
    ) -> None:
        """Save observed molecules. Each molecular target is saved in
        a separate .hdf5 file. The saved files can be read in Picasso
        Render. Their coordinates are in nm (see :func:`coords_to_locs`).

        Parameters
        ----------
        path : str
            Path to save molecules. Should end with ".hdf5". Each saved
            file will be added the suffix _TARGETNAME.
        all_locs : dict
            Dictionary with molecular target names as keys and
            lib.FloatArray2D's with spatial coordinates of the molecules
            to be saved. Each of the arrays must have shape (N, 2) or
            (N, 3), where N is the number of molecules of the given
            molecular target species to be saved.
        lp : float (default=1.0)
            Localization precision in nm to be assigned to saved
            molecules.
        pixelsize : float, optional
            Camera pixel size in nm recorded in the metadata (Picasso
            Render needs it). Required if no mask is given; otherwise
            the mask metadata's ("Camera pixelsize (nm)") is used.
            Default is None.
        """
        # prepare path for saving
        if not path.endswith(".hdf5"):
            path = f"{path}.hdf5"

        # prepare metadata
        if pixelsize is None:
            if self.mask_info is not None:
                pixelsize = list(self.mask_info.values())[0][
                    "Camera pixelsize (nm)"
                ]
            else:
                raise ValueError(
                    "Pass the camera pixel size (pixelsize, nm) to record "
                    "in the metadata; without a mask there is none to take "
                    "it from."
                )
        pixelsize = float(pixelsize)

        if self.mask is not None:
            binsize = list(self.mask_info.values())[0]["Binsize (nm)"]
            if isinstance(binsize, (int, float)):
                binsize = [binsize, binsize]
            height = list(self.mask.values())[0].shape[1] * binsize[1]
            width = list(self.mask.values())[0].shape[0] * binsize[0]
        else:
            width, height, _ = self.roi

        # save each molecular target separately
        for tname in self.targets:
            coords = all_locs[tname]
            if len(coords):
                locs = coords_to_locs(coords, lp=lp)
                info = self.get_metadata(tname, width, height, pixelsize)
                outpath = os.path.splitext(path)[0] + f"_{tname}.hdf5"
                io.save_locs(outpath, locs, info)

    def get_metadata(
        self,
        target: str,
        width: float,
        height: float,
        pixelsize: float,
    ) -> list[dict]:
        """Return metadata for saving molecules in Picasso format, i.e.,
        the data that will be saved in .yaml format. ``Width``/``Height``
        are the number of camera pixels covering the ROI
        (``floor(extent / pixelsize) + 1``).

        Parameters
        ----------
        target : str
            Name of the molecular target to be saved.
        width, height : float
            Width/height of the ROI in nm.
        pixelsize : float
            Camera pixel size (nm).

        Returns
        -------
        info : list of dict
            Metadata to be saved.
        """
        if "ALL" in self.label_unc.keys():
            label_unc = self.label_unc["ALL"]
        else:
            label_unc = self.label_unc[target]

        if "ALL" in self.le.keys():
            le = self.le["ALL"]
        else:
            le = self.le[target]

        info = [
            {
                "Height": int(height // pixelsize) + 1,
                "Width": int(width // pixelsize) + 1,
                "Frames": 1,
            },  # necessary to use in Picasso Render
            {
                **lib.step_info("SPINNA"),
                "Pixelsize": pixelsize,
                "Label uncertainty (nm)": label_unc,
                "labeling efficiency (%)": int(100 * le),
                "Rotations mode": self.random_rot_mode,
            },  # simulation info
        ]
        return info

    def get_neighbor_counts(self, target1: str, target2: str) -> int:
        """Find maximum number of neighbors that two molecular target
        species form in ``self.structures`` such that their nearest
        neighbor distances are not expected to follow the distances of
        complete spatial randomness. For example, if molecular targets
        A and B form dimers, the maximum number of neighbors is 1.

        Parameters
        ----------
        target1, target2 : str
            Names of molecular targets to consider. Assumes that both
            target1 and target2 are present in self.targets.

        Returns
        -------
        count : int
            Maximum number of neighbors in a structure.
        """
        if self.nn_counts == "auto":
            count = 0
            for structure in self.structures:
                current_count = structure.get_max_nn(target1, target2)
                count = max(count, current_count)
        else:
            count = self.nn_counts[f"{target1}-{target2}"]
        return count

    def get_neighbor_idx(self, duplicate: bool = False) -> list[tuple]:
        """Find which kth nearest neighbors and cross neighbors are
        relevant in the mixture.

        For each molecular target pair, assignes n_neighbors to
        consider in a tuple. For each tuple, the first two elements
        (str) give names of molecuar targets to consider and the third
        element specifies n_neighbors.

        For example, if target1 forms monomers and dimers and target2
        forms dimers with target1, the following list of tuples is
        given::

            [(target1, target2, 2),
             (target1, target2, 1)]

        Parameters
        ----------
        duplicate : bool (default=False)
            If True, two directions in pairs of molecular species are
            considered, i.e., (target1, target2) and
            (target2, target1).

        Returns
        -------
        neighbor_idx : list of tuples
            Custom indexing of pairs of molecular targets to consider.
        """
        if self.targets is None:
            return

        neighbor_idx = []

        # iterate over each possible pair of molecular targets
        # (including pairing with the same molecular target)
        for i, target1 in enumerate(self.targets):
            for target2 in self.targets[i:]:
                # how many neighbors in a single structure?
                n_neighbors = self.get_neighbor_counts(target1, target2)
                neighbor_idx.append((target1, target2, n_neighbors))
                # duplicate if requested
                if duplicate and target1 != target2:
                    neighbor_idx.append((target2, target1, n_neighbors))
        return neighbor_idx

    def get_structure_names(self) -> list[str]:
        """Return names of all structures in a list.

        Returns
        -------
        names : list of str
            The title of each structure, in mixer order.
        """
        return [m.title for m in self.structures]

    def convert_props_for_target(
        self,
        props: lib.FloatArray1D,
        target: str,
        n_mols: dict,
    ) -> lib.FloatArray1D:
        """Convert the given proportions of structures to the relative
        proportions of the given molecular target.

        Parameters
        ----------
        props : lib.FloatArray1D
            Relative proportions of structures (0 to 100). Can be 1D or
            2D.
        target : str
            Name of the molecular target for which the proportions are
            to be converted.
        n_mols : dict
            Dictionary with molecular target names as keys and numbers
            of molecules of these targets as values. The molecular
            target names given must be the same as in self.structures.

        Returns
        -------
        props_target : lib.FloatArray1D
            Relative proportions of the given molecular target.
        """
        targets_per_str = [_.get_all_targets_count() for _ in self.structures]
        t_counts = _find_target_counts([target], self.structures).reshape(-1)
        n_target = n_mols[target]
        n_total = sum(list(n_mols.values()))
        n_str = props * n_total / targets_per_str
        props_target = n_str * t_counts / n_target
        # ignore the structures where the target is not present
        props_target[t_counts == 0] = np.inf
        return props_target

    def convert_counts_to_props(
        self,
        N_structures: list | lib.IntArray1D,
    ) -> lib.FloatArray2D:
        """Convert numbers of structures to their relative
        proportions (%).

        The proportions are defined as the ratios of all
        targets arising from the given structure compared to the total
        number of targets simulated. The proportions sum to 100%.

        Parameters
        ----------
        N_structures : list or lib.IntArray1D
            Each element (1D) or row (2D) gives the number of
            structures to be simulated. Must have the same number of
            elements (1D) or columns (2D) as self.structures as well as
            the same ordering.

        Returns
        -------
        props : lib.FloatArray2D
            Resulting proportions (0 to 100).
        """
        N_structures = deepcopy(N_structures)
        N_structures = self.convert_N_structures_to_array(N_structures)

        if N_structures.ndim == 1:
            N_structures = N_structures.reshape(1, -1)
        elif N_structures.ndim != 2:
            raise TypeError(
                "Please input numbers of structures as a list or 1D/2D array."
            )

        if N_structures.shape[1] != len(self.structures):
            raise ValueError(
                "Please input numbers of structures for each structure"
                " in self.structures."
            )

        # initialize proportions array
        props = np.zeros(N_structures.shape, dtype=np.float32)

        # find total numbers of targets for each row
        N_total = np.zeros(N_structures.shape[0], dtype=np.int32)
        for i, structure in enumerate(self.structures):
            N_str_total = np.zeros(N_structures.shape[0], dtype=np.float32)
            N_per_target = structure.get_ind_target_count(self.targets)
            for N_mol in N_per_target:
                # n all targets given n structures
                N_str_total = N_str_total + N_mol * N_structures[:, i]
            N_total = N_total + np.int32(N_str_total)

        # find proportions
        for i, structure in enumerate(self.structures):
            N_str_total = np.zeros(N_structures.shape[0], dtype=np.float32)
            N_per_target = structure.get_ind_target_count(self.targets)
            for N_mol in N_per_target:
                N_str_total = N_str_total + N_mol * N_structures[:, i]
            prop = np.round(100 * N_str_total / N_total, 2)
            props[:, i] = prop

        # if rounding error occurs, delete from the first non-zero element
        rows_to_correct = np.where(np.sum(props, axis=1) != 100)[0]
        for row in rows_to_correct:
            first_non_zero_idx = next(
                i for i, prop in enumerate(props[row, :]) if prop > 0
            )
            props[row, first_non_zero_idx] -= np.sum(props[row, :]) - 100

        if props.shape[0] == 1:
            props = props.reshape(-1)

        return props

    def convert_props_to_counts(
        self,
        proportions: list | lib.FloatArray1D,
        N_total: int | lib.IntArray1D,
    ) -> lib.IntArray2D:
        """Convert relative proportions (%) of structures to their
        absolute counts.

        Input proportions are assumed to sum to 100%.

        Parameters
        ----------
        proportions : list or lib.FloatArray1D
            Each element (1D) or row (2D) gives the relative proportion
            of the given structure (0 to 100). Must have the same
            number of elements (1D) or columns (2D) as self.structures
            as well as the same ordering.
        N_total : int or lib.IntArray1D
            Total number of molecular targets (if different molecular
            species are present, they should be summed together in this
            value).

        Returns
        -------
        N_structures : lib.IntArray2D
            Resulting numbers of structures.
        """
        proportions = deepcopy(proportions)
        if isinstance(proportions, list):
            proportions = np.float32(proportions)

        if proportions.ndim == 1:
            proportions = proportions.reshape(1, -1)
        elif proportions.ndim != 2:
            raise TypeError(
                "Please input proportions of structures as a list or 1D/2D"
                " array."
            )

        if proportions.shape[1] != len(self.structures):
            raise ValueError(
                "Please input proportions of structures for each structure"
                " in self.structures."
            )

        N_total = np.int32(N_total)  # assert numpy array
        N_structures = np.zeros(proportions.shape, dtype=np.int32)
        for i, structure in enumerate(self.structures):
            N_structures[:, i] = np.int32(
                N_total
                * proportions[:, i]
                / 100
                / structure.get_all_targets_count()
            )
        if N_structures.shape[0] == 1:
            N_structures = N_structures.reshape(-1)

        return N_structures

    def convert_N_structures_to_array(
        self,
        N_structures: dict | list | lib.IntArray1D,
    ) -> lib.IntArray2D:
        """Convert numbers of structures to a 2D numpy array.

        Parameters
        ----------
        N_structures : dict or list or lib.IntArray1D
            Dictionary with structure names as keys and lists of numbers
            of structures to be simulated as values. The structure names
            given must be the same as in self.structures.

        Returns
        -------
        N_structures_array : lib.IntArray2D
            2D array with shape (N, M), where N is the number of
            simulations to be tested and M is the number of structures
            in self.structures. Each row gives the numbers of structures
            to be simulated for each structure in self.structures.
        """
        if isinstance(N_structures, np.ndarray):
            if N_structures.ndim == 2:
                return N_structures
            elif N_structures.ndim == 1:
                return N_structures.reshape(1, -1)
            else:
                raise TypeError(
                    "Please input numbers of structures as a list or 1D/2D"
                    " array."
                )
        elif isinstance(N_structures, list):
            return np.int32(N_structures)
        elif isinstance(N_structures, dict):
            N = len(list(N_structures.values())[0])  # number of simulations
            N_structures_array = np.zeros(
                (N, len(self.structures)),
                dtype=np.int32,
            )
            for i, structure in enumerate(self.structures):
                N_structures_array[:, i] = N_structures[structure.title]
            return N_structures_array
        else:
            raise TypeError(
                "Please input numbers of structures as a dictionary with"
                " structure names as keys and lists of numbers of"
                " structures to be simulated as values, or as a list or"
                " 2D array."
            )

    @property
    def roi_size(self) -> float:
        """Returns the size of the ROI in um^2 or um^3."""

        if self.mask is not None:  # extract mask area/volume
            mask_info = list(self.mask_info.values())[0]
            if mask_info["Dimensionality"] == "2D":
                return mask_info["Area (um^2)"]
            else:
                return mask_info["Volume (um^3)"]
        else:  # CSR simualtion, use width, height, and optionally depth
            if self.roi[2] is None:
                return self.roi[0] * self.roi[1] * 1e-6
            else:
                return self.roi[0] * self.roi[1] * self.roi[2] * 1e-9


class SPINNA:
    """Fit simulations produced from ``StructureMixer`` to the
    experimental data by comparing their nearest neighbors distances
    (NND) across different combinations of the numbers of the
    structures.

    Scores the candidates in a pool of worker processes (75% of the
    CPU cores by default, see ``lib.n_workers``). Uses 2-sample
    Kolmogorov-Smirnov test to compare the fitting scores.

    ...

    Attributes
    ----------
    mixer : StructureMixer
        Structure mixture used for simulations.
    dists_gt : np.array
        NNDs of ground-truth data.
    N_sim : int
        Defines how many times each simulation is repeated with the
        same settings to obtain smoother NND histograms.

    Parameters
    ----------
    mixer : StructureMixer
        Instance of the structure mixer used for simulations.
    gt_coords : dict
        Dictionary with ground-truth molecular targets' names as
        keys and spatial coordinates (nm) of the observed molecules
        as values.
    N_sim : int, optional
        Specifies how many times each simulation with the given
        structure count should be repeated. Default is 1.
    progress_title : str, optional
        Title of the progress phases reported during fitting, see
        :meth:`fit`. Default is "Spinning structures".
    """

    def __init__(
        self,
        mixer: StructureMixer,
        gt_coords: dict,
        N_sim: int = 1,
        progress_title: str = "Spinning structures",
    ) -> None:
        if not isinstance(mixer, StructureMixer):
            raise TypeError("Initialize the class with StructureMixer.")

        self.mixer = mixer
        self.N_sim = N_sim
        self.progress_title = progress_title

        # NND of the ground truth coordinates. Also, in case of 3D exp
        # data but 2D simulation, the third dimension is ignored. But if
        # masking is used, we assume that the dimensions are the same
        # for both exp. and sim. data.
        if mixer.roi[0] is not None and mixer.roi[2] is None:  # 2D CSR sim.
            gt_coords = {k: v[:, :2] for k, v in gt_coords.items()}
        self.gt_coords = gt_coords
        self.dists_gt = get_NN_dist_experimental(gt_coords, mixer)

    def fit(
        self,
        N_structures: lib.IntArray2D | dict,
        *,
        fitting_mode: Literal[
            "coarse-to-fine", "bayesian", "brute-force"
        ] = "coarse-to-fine",
        save: str = "",
        parallel: bool = True,
        bootstrap: bool = False,
        return_scores: bool = False,
        progress: lib.Progress | Literal["console"] | None = None,
    ) -> (
        tuple[lib.IntArray1D, float]
        | tuple[tuple[lib.IntArray1D, ...], tuple[float, ...]]
        | tuple[lib.IntArray1D, float, lib.FloatArray1D]
        | tuple[
            tuple[lib.IntArray1D, ...],
            tuple[float, ...],
            tuple[lib.FloatArray1D, ...],
        ]
    ):
        """Find fitting error for every combination of ``N_structures``
        using NND comparison to ground truth. Runs in parallel
        and provides progress tracking. Outputs the optimal combination
        of structures and the correspodning score. Uses 2-sample
        Kolmogorov-Smirnov to compare the fitting scores.

        Parameters
        ----------
        N_structures : lib.IntArray2D or dict
            Specifies what combinations of structures  are to be
            simulated for each iteration. Shape (N, M), where N is the
            number of simulations to be tested and M is the number of
            structures in mixer. If dict, keys are structure names and
            values are lists of numbers of structures to be simulated.
            ``N_structures`` can be generated using
            :meth:`~spinna.generate_N_structures`.
        fitting_mode : {"coarse-to-fine", "bayesian", "brute-force"}, optional
            If "coarse-to-fine", the fitting is done in two steps: first,
            a coarse grid of structure combinations is tested, (10% of
            evenly distributed structure combinations) and then a finer
            grid is tested around the best combination from the coarse
            grid. If "bayesian", Bayesian optimization with a Gaussian
            Process surrogate is used to efficiently search the space.
            If "brute-force", all combinations of structures are
            tested sequentially. Default is "coarse-to-fine".
        save : str, optional
            Path to save numbers of structures tested and their
            corresponding scores as a .csv file. If '' is given, the
            file is not saved. Default is ''.
        parallel : bool, optional
            If True, the candidates are scored in a pool of worker
            processes (75% of the CPU cores, see ``lib.n_workers``); if
            False, one after another in the calling process. The
            "bayesian" fitting mode scores one candidate at a time either
            way. Default is True.
        bootstrap : bool, optional
            If True, bootstrapping is used to estimate the fitting
            error. Default is False.
        return_scores : bool, optional
            If True, scores for all combinations of structures are also
            returned. Default is False.
        progress : lib.Progress, "console" or None, optional
            Progress tracker, see ``picasso.lib.Progress``: e.g. a
            ``lib.ProgressDialog``, "console" for a tqdm bar in the
            console, or None for no reporting. Reports one phase per
            pass over candidate structure counts, labeled with
            ``progress_title``: brute force reports one phase over all
            candidates, coarse-to-fine "<title> | Coarse pass" and
            "<title> | Fine pass", Bayesian optimization "<title> |
            Bayesian (initial sampling)" and "<title> | Bayesian
            (GP-guided)" over the evaluations (shortened if it stops
            early). Bootstrapping adds "<title> | Bootstrapping i/20"
            over the candidates near the best fit. Default is None.

        Returns
        -------
        opt_proportions : lib.FloatArray1D or tuple of lib.FloatArray1D
            The stoichiometry of structures that gives the best fit to
            ground truth.
        score : float or tuple of floats
            KS2 score of the best fit.
        scores : lib.FloatArray1D or tuple of lib.FloatArray1D, optional
            KS2 scores for all combinations of structures tested. Only
            returned if return_scores is True.
        """
        return self.fit_stoichiometry(
            N_structures,
            fitting_mode=fitting_mode,
            save=save,
            parallel=parallel,
            bootstrap=bootstrap,
            return_scores=return_scores,
            progress=progress,
        )

    def fit_stoichiometry(
        self,
        N_structures: lib.IntArray2D | dict,
        *,
        fitting_mode: Literal[
            "coarse-to-fine", "bayesian", "brute-force"
        ] = "coarse-to-fine",
        save: str = "",
        parallel: bool = True,
        bootstrap: bool = False,
        return_scores: bool = False,
        progress: lib.Progress | Literal["console"] | None = None,
    ) -> (
        tuple[lib.IntArray1D, float]
        | tuple[tuple[lib.IntArray1D, ...], tuple[float, ...]]
    ):
        """Find the stoichiometry that best explains the ground truth.

        The implementation behind :meth:`fit`, which is the alias most
        callers use.

        Parameters
        ----------
        N_structures : lib.IntArray2D or dict
            Combinations of structure counts to test, as in :meth:`fit`.
        fitting_mode : {"coarse-to-fine", "bayesian", "brute-force"}, optional
            Search strategy, as in :meth:`fit`. Default is
            "coarse-to-fine".
        save : str, optional
            Path of a .csv file for the tested combinations and scores.
            If '' is given, the file is not saved. Default is ''.
        parallel : bool, optional
            As in :meth:`fit`. Default is True.
        bootstrap : bool, optional
            If True, bootstrapping is used to estimate the fitting
            error. Default is False.
        return_scores : bool, optional
            If True, scores for all combinations of structures are also
            returned. Default is False.
        progress : lib.Progress, "console" or None, optional
            Progress tracker, see ``picasso.lib.Progress``; reports the
            phases described in :meth:`fit`. Default is None.

        Returns
        -------
        opt_proportions : lib.FloatArray1D or tuple of lib.FloatArray1D
            The stoichiometry of structures that gives the best fit.
        score : float or tuple of floats
            KS2 score of the best fit.
        scores : lib.FloatArray1D or tuple of lib.FloatArray1D, optional
            KS2 scores of every combination tested. Only returned if
            ``return_scores``.
        """
        assert fitting_mode in [
            "coarse-to-fine",
            "bayesian",
            "brute-force",
        ], (
            "fitting_mode must be 'coarse-to-fine', 'bayesian', or"
            " 'brute-force'."
        )

        # check and optionally convert N_structures
        N_structures = self.mixer.convert_N_structures_to_array(N_structures)

        # short-circuit: with a single candidate there is nothing to
        # search — the structure counts are already uniquely determined
        # (e.g. when the number of structures equals the number of
        # targets). Force brute-force on the lone entry to score it.
        if N_structures.shape[0] == 1:
            fitting_mode = "brute-force"

        with lib.tracked_progress(
            progress, self.progress_title, unit="candidate"
        ) as progress:
            if fitting_mode == "coarse-to-fine":
                return self.fit_coarse_to_fine(
                    N_structures,
                    save=save,
                    parallel=parallel,
                    bootstrap=bootstrap,
                    progress=progress,
                )
            elif fitting_mode == "bayesian":
                return self.fit_bayesian(
                    N_structures,
                    save=save,
                    bootstrap=bootstrap,
                    progress=progress,
                )
            return self._fit_brute_force(
                N_structures,
                save=save,
                parallel=parallel,
                bootstrap=bootstrap,
                return_scores=return_scores,
                progress=progress,
                label=self.progress_title,
            )

    def _fit_brute_force(
        self,
        N_structures: lib.IntArray2D,
        *,
        save: str,
        parallel: bool,
        bootstrap: bool,
        return_scores: bool,
        progress: lib.Progress,
        label: str,
    ) -> (
        tuple[lib.IntArray1D, float]
        | tuple[tuple[lib.IntArray1D, ...], tuple[float, ...]]
    ):
        """Brute-force fit of :meth:`fit_stoichiometry`, reporting one
        phase ``label`` over ``N_structures`` to the normalized tracker
        ``progress`` (plus the bootstrap phases)."""
        N_structures, scores = self._run_brute_force(
            N_structures, parallel, progress, label
        )

        if save:
            props = self.mixer.convert_counts_to_props(N_structures)
            # convert_counts_to_props squeezes to 1D for a single row
            props = np.atleast_2d(props)
            df = pd.DataFrame(
                np.hstack((N_structures, props, scores.reshape(-1, 1))),
                columns=[
                    f"N_{name}" for name in self.mixer.get_structure_names()
                ]
                + [f"Prop_{name}" for name in self.mixer.get_structure_names()]
                + ["Kolmogorov-Smirnov statistic"],
            )
            df.to_csv(save, header=True, index=False)

        index = np.argmin(scores)
        score = scores[index]
        opt_N_structures = N_structures[index]
        opt_proportions = self.mixer.convert_counts_to_props(opt_N_structures)

        if bootstrap:
            result = self._run_bootstrap(
                N_structures,
                opt_N_structures,
                opt_proportions,
                score,
                progress,
            )
            if return_scores:
                return result[0], result[1], scores
            return result
        if return_scores:
            return opt_proportions, score, scores
        return opt_proportions, score

    def fit_stoichiometry_async(
        self,
        N_structures: lib.IntArray2D,
        executor: futures.Executor | None = None,
    ) -> list:
        """Start scoring combinations of structures in a pool of worker
        processes and return without waiting for them.

        Parameters
        ----------
        N_structures : np.2darray
            Specifies what combinations of structures  are to be
            simulated for each iteration. Shape (N, M), where N is the
            number of simulations to be tested and M is the number of
            structures in mixer.
        executor : concurrent.futures.Executor, optional
            Executor the tasks are submitted to; the caller shuts it
            down. Default is None: a new ``ProcessPoolExecutor`` using
            ``lib.n_workers()`` processes, which is shut down once its
            tasks are done.

        Returns
        -------
        fs : list of Futures
            Contain the scoring for each combination of structures, one
            per task of ``N_TASKS`` (equal parts of ``N_structures``);
            pass them to :meth:`scores_from_futures` once all are done.
        """
        # split N_structures into groups that are tested by each Process
        # separately
        structures_per_task = _task_sizes(N_structures.shape[0])
        start_indices = np.cumsum([0] + structures_per_task[:-1])
        fs = []
        own_executor = executor is None
        if own_executor:
            executor = futures.ProcessPoolExecutor(lib.n_workers())
        # call NN_scorer for each group of N_structures
        for i, n_neighbors_task in zip(start_indices, structures_per_task):
            fs.append(
                executor.submit(
                    self.NN_scorer,
                    N_structures[i : i + n_neighbors_task],
                )
            )
        if own_executor:
            # the submitted tasks keep running; the processes exit after
            executor.shutdown(wait=False)
        return fs

    def fit_coarse_to_fine(
        self,
        N_structures: lib.IntArray2D | dict,
        coarse_fraction: float = 0.1,
        radius: float = BOOTSTRAP_DISTANCE,
        save: str = "",
        parallel: bool = True,
        bootstrap: bool = False,
        progress: lib.Progress | Literal["console"] | None = None,
    ) -> (
        tuple[lib.IntArray1D, float]
        | tuple[tuple[lib.IntArray1D, ...], tuple[float, ...]]
    ):
        """Two-pass coarse-to-fine fitting.

        - Pass 1: evaluate a random subsample of N_structures.
        - Pass 2: evaluate the full-resolution neighborhood around
          the coarse-pass winner.

        Parameters
        ----------
        N_structures : lib.IntArray2D or dict
            Full search space (same as in ``fit``).
        coarse_fraction : float, optional
            Fraction of N_structures to evaluate in the coarse pass
            (0 < coarse_fraction < 1). Default is 0.1.
        radius : float, optional
            Radius (in %-proportion space) around the coarse winner
            used to select candidates for the fine pass. Default is
            BOOTSTRAP_DISTANCE.
        save : str, optional
            Path of a .csv file for the tested combinations and scores,
            as in :meth:`fit`. Default is ''.
        parallel : bool, optional
            If True, the candidates are scored in a pool of worker
            processes, see :meth:`fit`. Default is True.
        bootstrap : bool, optional
            If True, bootstrapping is used to estimate the fitting
            error. Default is False.
        progress : lib.Progress, "console" or None, optional
            Progress tracker, see ``picasso.lib.Progress``: e.g. a
            ``lib.ProgressDialog``, "console" for a tqdm bar in the
            console, or None for no reporting. Reports "<title> |
            Coarse pass" and "<title> | Fine pass" over the candidates
            of each pass (``progress_title`` is the title), plus the
            bootstrap phases (see :meth:`fit`). Default is None.

        Returns
        -------
        opt_proportions : lib.IntArray1D or tuple of lib.IntArray1D
            The structure counts that gave the best fit.
        score : float or tuple of floats
            KS2 score of that fit.
        """
        with lib.tracked_progress(
            progress, self.progress_title, unit="candidate"
        ) as progress:
            return self._fit_coarse_to_fine(
                N_structures,
                coarse_fraction,
                radius,
                save,
                parallel,
                bootstrap,
                progress,
            )

    def _fit_coarse_to_fine(
        self,
        N_structures: lib.IntArray2D | dict,
        coarse_fraction: float,
        radius: float,
        save: str,
        parallel: bool,
        bootstrap: bool,
        progress: lib.Progress,
    ) -> (
        tuple[lib.IntArray1D, float]
        | tuple[tuple[lib.IntArray1D, ...], tuple[float, ...]]
    ):
        """:meth:`fit_coarse_to_fine` with a normalized tracker."""
        if isinstance(N_structures, dict):
            N_structures = self.mixer.convert_N_structures_to_array(
                N_structures
            )

        # coarse fitting: select evenly spread candidates using
        # farthest-point sampling in proportion space
        n_total = N_structures.shape[0]
        n_coarse = max(2, int(n_total * coarse_fraction))
        proportions = self.mixer.convert_counts_to_props(N_structures)
        coarse_idx = self._farthest_point_sampling(proportions, n_coarse)
        N_coarse = N_structures[coarse_idx]

        # keep the caller-supplied title as a prefix so that phase
        # labels still carry round/model context (the title itself is
        # left as it is, so repeated calls do not stack the suffixes)
        coarse_title = _phase_label(self.progress_title, "Coarse pass")
        fine_title = _phase_label(self.progress_title, "Fine pass")

        N_coarse, scores_coarse = self._run_brute_force(
            N_coarse, parallel, progress, coarse_title
        )

        coarse_best = N_coarse[np.argmin(scores_coarse)]

        # fine fitting around the coarse winner
        N_fine = self.get_subset_N_structures(
            N_structures,
            coarse_best,
            radius=radius,
        )

        spinna_results = self._fit_brute_force(
            N_fine,
            save="",
            parallel=parallel,
            bootstrap=bootstrap,
            return_scores=True,
            progress=progress,
            label=fine_title,
        )
        if save:
            # save the results of both the coarse and fine pass
            # convert_counts_to_props squeezes to 1D for a single row
            props_coarse = np.atleast_2d(
                self.mixer.convert_counts_to_props(N_coarse)
            )
            props_fine = np.atleast_2d(
                self.mixer.convert_counts_to_props(N_fine)
            )
            # get the fine scores ((non)bootstrapped results have
            # different structure)
            if bootstrap:
                scores_fine = spinna_results[-1]
            else:
                scores_fine = spinna_results[-1]
            df_coarse = pd.DataFrame(
                np.hstack(
                    (N_coarse, props_coarse, scores_coarse.reshape(-1, 1))
                ),
                columns=[
                    f"N_{name}" for name in self.mixer.get_structure_names()
                ]
                + [f"Prop_{name}" for name in self.mixer.get_structure_names()]
                + ["Kolmogorov-Smirnov statistic"],
            )
            df_fine = pd.DataFrame(
                np.hstack((N_fine, props_fine, scores_fine.reshape(-1, 1))),
                columns=[
                    f"N_{name}" for name in self.mixer.get_structure_names()
                ]
                + [f"Prop_{name}" for name in self.mixer.get_structure_names()]
                + ["Kolmogorov-Smirnov statistic"],
            )
            df_coarse["Pass"] = "Coarse"
            df_fine["Pass"] = "Fine"
            df = pd.concat([df_coarse, df_fine], ignore_index=True)
            df.to_csv(save, header=True, index=False)
        return spinna_results[:-1]

    def fit_bayesian(
        self,
        N_structures: lib.IntArray2D | dict,
        n_initial: int = 20,
        n_iterations: int = 80,
        save: str = "",
        bootstrap: bool = False,
        progress: lib.Progress | Literal["console"] | None = None,
    ) -> (
        tuple[lib.IntArray1D, float]
        | tuple[tuple[lib.IntArray1D, ...], tuple[float, ...]]
    ):
        """Bayesian optimization over the N_structures grid using a
        Gaussian Process surrogate model.

        Phase 1: Evaluate ``n_initial`` well-spread initial points
        (farthest-point sampling in proportion space).
        Phase 2: For ``n_iterations`` rounds, fit a GP to evaluated
        points, compute Expected Improvement on all unevaluated
        candidates, and evaluate the best one.

        Parameters
        ----------
        N_structures : np.2darray or dict
            Full search space (same as in ``fit``).
        n_initial : int, optional
            Number of initial space-filling evaluations. Default is 20.
        n_iterations : int, optional
            Maximum number of GP-guided iterations. Default is 80.
        save : str, optional
            Path to save evaluated candidates and scores as .csv.
            Default is ''.
        bootstrap : bool, optional
            If True, bootstrapping is used to estimate the fitting
            error. Default is False.
        progress : lib.Progress, "console" or None, optional
            Progress tracker, see ``picasso.lib.Progress``: e.g. a
            ``lib.ProgressDialog``, "console" for a tqdm bar in the
            console, or None for no reporting. Reports "<title> |
            Bayesian (initial sampling)" over the ``n_initial``
            evaluations and "<title> | Bayesian (GP-guided)" over the
            ``n_iterations`` evaluations, whose maximum shrinks to the
            evaluations run if it stops early (``progress_title`` is the
            title), plus the bootstrap phases (see :meth:`fit`). Default
            is None.

        Returns
        -------
        opt_proportions : lib.FloatArray1D or tuple of lib.FloatArray1D
            The stoichiometry of structures that gives the best fit.
        score : float or tuple of floats
            KS2 score of the best fit.
        """
        with lib.tracked_progress(
            progress, self.progress_title, unit="candidate"
        ) as progress:
            return self._fit_bayesian(
                N_structures,
                n_initial,
                n_iterations,
                save,
                bootstrap,
                progress,
            )

    def _fit_bayesian(
        self,
        N_structures: lib.IntArray2D | dict,
        n_initial: int,
        n_iterations: int,
        save: str,
        bootstrap: bool,
        progress: lib.Progress,
    ) -> (
        tuple[lib.IntArray1D, float]
        | tuple[tuple[lib.IntArray1D, ...], tuple[float, ...]]
    ):
        """:meth:`fit_bayesian` with a normalized tracker."""
        if isinstance(N_structures, dict):
            N_structures = self.mixer.convert_N_structures_to_array(
                N_structures
            )

        n_total = N_structures.shape[0]
        proportions = self.mixer.convert_counts_to_props(N_structures)

        # track evaluated candidates
        evaluated = np.zeros(n_total, dtype=bool)
        scores = np.full(n_total, np.inf)

        # total budget
        n_initial = min(n_initial, n_total)
        n_iterations = min(n_iterations, n_total - n_initial)

        # keep the caller-supplied title as a prefix so that phase
        # labels still carry round/model context
        base_title = self.progress_title
        init_title = (
            f"{base_title} | Bayesian (initial sampling)"
            if base_title
            else "Bayesian optimization (initial sampling)"
        )
        gp_title = (
            f"{base_title} | Bayesian (GP-guided)"
            if base_title
            else "Bayesian optimization (GP-guided)"
        )

        # --- Phase 1: initial space-filling design ---
        self._bayesian_initial_phase(
            proportions=proportions,
            N_structures=N_structures,
            evaluated=evaluated,
            scores=scores,
            n_initial=n_initial,
            progress=progress,
            title=init_title,
        )

        # --- Phase 2: GP-guided acquisition ---
        # skipped when the initial design already covered the whole
        # search space (a zero range would show as a busy indicator)
        if n_iterations > 0:
            lib.start_phase(progress, gp_title, n_iterations)
            evaluated, scores, _ = self._bayesian_gp_phase(
                proportions=proportions,
                N_structures=N_structures,
                evaluated=evaluated,
                scores=scores,
                n_iterations=n_iterations,
                progress=progress,
                eval_count=0,
            )
            # fill the bar (the maximum was shrunk on early stopping)
            progress.set_value(progress.maximum())

        # collect results for evaluated candidates only
        N_evaluated = N_structures[evaluated]
        scores_evaluated = scores[evaluated]

        if save:
            self._save_bayesian_csv(N_evaluated, scores_evaluated, save)

        # find best
        index = np.argmin(scores_evaluated)
        score = scores_evaluated[index]
        opt_N_structures = N_evaluated[index]
        opt_proportions = self.mixer.convert_counts_to_props(opt_N_structures)

        if bootstrap:
            return self._run_bootstrap(
                N_structures,
                opt_N_structures,
                opt_proportions,
                score,
                progress,
            )
        return opt_proportions, score

    def _bayesian_initial_phase(
        self,
        proportions: lib.FloatArray2D,
        N_structures: lib.IntArray2D,
        evaluated: np.ndarray,
        scores: np.ndarray,
        n_initial: int,
        progress: lib.Progress,
        title: str,
    ) -> None:
        """Run Phase 1 of Bayesian optimization: farthest-point sampling,
        reported as the phase ``title`` over the ``n_initial``
        evaluations.

        Modifies ``evaluated`` and ``scores`` in place.
        """
        lib.start_phase(progress, title, n_initial)

        init_idx = self._farthest_point_sampling(proportions, n_initial)
        for eval_count, idx in enumerate(init_idx, start=1):
            scores[idx] = self._evaluate_single(N_structures[idx])
            evaluated[idx] = True
            progress.set_value(eval_count)
        progress.set_value(n_initial)

    def _save_bayesian_csv(self, N_evaluated, scores_evaluated, path):
        """Write evaluated candidates and their scores to ``path``."""
        # convert_counts_to_props squeezes to 1D for a single row
        props_eval = np.atleast_2d(
            self.mixer.convert_counts_to_props(N_evaluated)
        )
        names = self.mixer.get_structure_names()
        df = pd.DataFrame(
            np.hstack(
                (N_evaluated, props_eval, scores_evaluated.reshape(-1, 1))
            ),
            columns=[f"N_{name}" for name in names]
            + [f"Prop_{name}" for name in names]
            + ["Kolmogorov-Smirnov statistic"],
        )
        df.to_csv(path, header=True, index=False)

    def _bayesian_gp_phase(
        self,
        proportions: lib.FloatArray2D,
        N_structures: lib.IntArray2D,
        evaluated: np.ndarray,
        scores: np.ndarray,
        n_iterations: int,
        progress: lib.Progress,
        eval_count: int,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Run the GP-guided acquisition phase of Bayesian optimization.

        Iteratively fits a Gaussian Process on evaluated candidates,
        computes Expected Improvement on the remaining ones, evaluates
        the most promising candidate, and stops early when no improvement
        is observed for ``patience`` rounds.

        Parameters
        ----------
        proportions : lib.FloatArray2D
            Proportion representation of every candidate in N_structures.
        N_structures : lib.IntArray2D
            Full candidate search space.
        evaluated : np.ndarray of bool
            Mask of already-evaluated candidates (modified in-place).
        scores : np.ndarray of float
            Scores array (modified in-place).
        n_iterations : int
            Maximum number of GP-guided iterations.
        progress : lib.Progress
            Normalized progress tracker (see ``lib.normalize_progress``)
            whose current phase counts the evaluations; its maximum is
            shrunk to the evaluations run on early stopping.
        eval_count : int
            Number of evaluations already completed (for progress display).

        Returns
        -------
        evaluated : np.ndarray of bool
        scores : np.ndarray of float
        eval_count : int
        """
        patience = max(10, n_iterations // 5)
        no_improvement_count = 0
        best_score_so_far = scores[evaluated].min()

        for _ in range(n_iterations):
            if evaluated.all():
                break

            # fit GP and compute Expected Improvement
            X_train = proportions[evaluated]
            y_train = scores[evaluated]
            gp = GaussianProcessRegressor(
                kernel=Matern(nu=2.5),
                n_restarts_optimizer=5,
                normalize_y=True,
                alpha=1e-6,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp.fit(X_train, y_train)
            unevaluated_mask = ~evaluated
            mu, sigma = gp.predict(
                proportions[unevaluated_mask], return_std=True
            )
            best_y = y_train.min()
            with np.errstate(divide="ignore", invalid="ignore"):
                z = (best_y - mu) / sigma
                ei = (best_y - mu) * norm.cdf(z) + sigma * norm.pdf(z)
                ei[sigma == 0.0] = 0.0

            best_idx = np.where(unevaluated_mask)[0][np.argmax(ei)]

            # evaluate the most promising candidate
            scores[best_idx] = self._evaluate_single(N_structures[best_idx])
            evaluated[best_idx] = True
            eval_count += 1

            progress.set_value(eval_count)

            # early stopping
            current_best = scores[evaluated].min()
            if current_best < best_score_so_far:
                best_score_so_far = current_best
                no_improvement_count = 0
            else:
                no_improvement_count += 1
            if no_improvement_count >= patience:
                # shrink the progress target so the bar reaches 100%
                # naturally instead of jumping at the end
                progress.setMaximum(eval_count)
                break

        return evaluated, scores, eval_count

    def _run_brute_force(
        self,
        N_structures: lib.IntArray2D,
        parallel: bool,
        progress: lib.Progress,
        label: str,
    ) -> tuple[lib.IntArray2D, lib.FloatArray1D]:
        """Score ``N_structures`` candidates, dispatching to parallel
        or single-thread mode.

        Parameters
        ----------
        N_structures : lib.IntArray2D
            Candidates to evaluate.
        parallel : bool
            If True, the candidates are scored in a pool of worker
            processes; if False, in the calling process.
        progress : lib.Progress
            Normalized progress tracker (see ``lib.normalize_progress``).
            Reports the phase ``label`` over the candidates scored.
        label : str
            Label of the progress phase.

        Returns
        -------
        N_structures : lib.IntArray2D
        scores : lib.FloatArray1D
        """
        if not parallel:
            return self._score(N_structures, progress, label)
        n_candidates = N_structures.shape[0]
        lib.start_phase(progress, label, n_candidates, unit="candidate")
        sizes = _task_sizes(n_candidates)
        executor = futures.ProcessPoolExecutor(lib.n_workers())
        try:
            fs = self.fit_stoichiometry_async(N_structures, executor)
            # report the candidates of the finished tasks from this
            # (the calling) thread until all are done
            while True:
                n_done = sum(n for f, n in zip(fs, sizes) if f.done())
                if n_done == n_candidates:
                    break
                progress.set_value(n_done)
                time.sleep(0.1)
            result = self.scores_from_futures(fs)
        finally:
            # also stops the workers if the user canceled
            executor.shutdown(wait=False, cancel_futures=True)
        progress.set_value(n_candidates)
        return result

    def _run_bootstrap(
        self,
        N_structures: lib.IntArray2D,
        opt_N_structures: lib.IntArray1D,
        opt_proportions: lib.FloatArray1D,
        score: float,
        progress: lib.Progress,
    ) -> tuple[tuple, tuple]:
        """Bootstrap the best-fit result to estimate uncertainty.

        Repeatedly simulates from ``opt_N_structures``, re-runs
        NN_scorer on a local neighborhood, and collects statistics.

        Parameters
        ----------
        N_structures : lib.IntArray2D
            Full search space (used to derive the neighborhood).
        opt_N_structures : lib.IntArray1D
            Best-fit structure counts.
        opt_proportions : lib.FloatArray1D
            Best-fit proportions.
        score : float
            Best-fit KS2 score.
        progress : lib.Progress
            Normalized progress tracker (see ``lib.normalize_progress``).
            Reports "<title> | Bootstrapping i/N" over the candidates
            near the best fit for each round, where the title is
            ``progress_title``.

        Returns
        -------
        (opt_proportions, props_std) : tuple
        (score, score_std) : tuple
        """
        boot_props, bootstrap_scores = self._bootstrap_samples(
            N_structures, opt_N_structures, progress
        )
        score_std = np.std(bootstrap_scores)
        props_std = np.std(boot_props, axis=0)
        return (opt_proportions, props_std), (score, score_std)

    def _bootstrap_samples(
        self,
        N_structures: lib.IntArray2D,
        opt_N_structures: lib.IntArray1D,
        progress: lib.Progress,
    ) -> tuple[lib.FloatArray2D, lib.FloatArray1D]:
        """Refit the structure proportions to data simulated from the
        best fit, ``N_BOOTSTRAPS`` times, see :meth:`_run_bootstrap`.

        Returns
        -------
        boot_props : lib.FloatArray2D
            Best-fitting proportions of each bootstrap round, shape
            (N_BOOTSTRAPS, n_structures).
        bootstrap_scores : lib.FloatArray1D
            Best KS2 score of each bootstrap round.
        """
        exp_dists_gt = deepcopy(self.dists_gt)
        N_structures_subset = self.get_subset_N_structures(
            N_structures, opt_N_structures
        )
        bootstrap_scores = []
        boot_props = []
        try:
            for i in range(N_BOOTSTRAPS):
                # a new phase (title, range and ETA baseline) per round
                label = _phase_label(
                    self.progress_title,
                    f"Bootstrapping {i + 1}/{N_BOOTSTRAPS}",
                )
                gt_coords_boot = self.mixer.run_simulation(opt_N_structures)
                self.dists_gt = get_NN_dist_experimental(
                    gt_coords_boot, self.mixer
                )
                N_structures_boot, scores_boot = self._score(
                    N_structures_subset, progress, label
                )
                index_boot = np.argmin(scores_boot)
                bootstrap_scores.append(scores_boot[index_boot])
                boot_props.append(
                    self.mixer.convert_counts_to_props(
                        N_structures_boot[index_boot]
                    )
                )
        finally:
            # also when canceled, so the instance keeps the real data
            self.dists_gt = exp_dists_gt
        return np.array(boot_props), np.array(bootstrap_scores)

    def _evaluate_single(self, N_row: lib.IntArray1D) -> float:
        """Evaluate a single candidate: simulate and score.

        Parameters
        ----------
        N_row : lib.IntArray1D
            1D array specifying the number of each structure to
            simulate.

        Returns
        -------
        score : float
            KS2 score for this candidate.
        """
        dists_sim = get_NN_dist_simulated(
            N_row, self.N_sim, self.mixer, duplicate=False
        )
        return NND_score(dists_sim, self.dists_gt)

    @staticmethod
    def _farthest_point_sampling(
        points: lib.FloatArray2D,
        n_samples: int,
    ) -> lib.IntArray1D:
        """Select a well-spread subset of points using farthest-point
        (maximin) sampling.

        Starts from the point closest to the centroid, then iteratively
        adds the point that is farthest from all already-selected
        points.

        Parameters
        ----------
        points : lib.FloatArray2D
            Array of shape (N, D) with N candidate points in D
            dimensions.
        n_samples : int
            Number of points to select.

        Returns
        -------
        indices : lib.IntArray1D
            Indices of the selected points in the original array.
        """
        n_total = points.shape[0]
        n_samples = min(n_samples, n_total)

        # start from the point closest to the centroid
        centroid = points.mean(axis=0)
        dists_to_centroid = np.linalg.norm(points - centroid, axis=1)
        first_idx = np.argmin(dists_to_centroid)

        selected = [first_idx]
        # min distance from each point to any selected point so far
        min_dists = np.linalg.norm(points - points[first_idx], axis=1)

        for _ in range(n_samples - 1):
            # pick the point with the largest minimum distance
            next_idx = np.argmax(min_dists)
            selected.append(next_idx)
            # update minimum distances
            new_dists = np.linalg.norm(points - points[next_idx], axis=1)
            min_dists = np.minimum(min_dists, new_dists)

        return np.array(selected)

    def NN_scorer(
        self,
        N_structures: lib.IntArray2D,
        progress: lib.Progress | Literal["console"] | None = None,
    ) -> tuple[lib.IntArray2D, lib.FloatArray1D]:
        """Score the simulations similarity to the ground truth dataset
        based on their nearest neighbor distances distribution using
        Kolmogorov-Smirnov 2 sample test.

        Uses least squares to determine the best fitting structure
        counts.

        Parameters
        ----------
        N_structures : lib.IntArray2D
            Specifies what combinations of structures  are to be
            simulated for each iteration. Shape (N, M), where N is the
            number of simulations to be tested and M is the number of
            structures in mixer.
        progress : lib.Progress, "console" or None, optional
            Progress tracker, see ``picasso.lib.Progress``: e.g. a
            ``lib.ProgressDialog``, "console" for a tqdm bar in the
            console, or None for no reporting. Reports one phase,
            labeled with ``progress_title``, over the candidates.
            Default is None.

        Returns
        -------
        N_structures : lib.IntArray2D
            Same as the input N_structures.
        scores : lib.FloatArray1D
            1D array with fit scores for each combination of structures.
        """
        with lib.tracked_progress(
            progress, self.progress_title, unit="candidate"
        ) as progress:
            return self._score(N_structures, progress, self.progress_title)

    def _score(
        self,
        N_structures: lib.IntArray2D,
        progress: lib.Progress,
        label: str,
    ) -> tuple[lib.IntArray2D, lib.FloatArray1D]:
        """:meth:`NN_scorer` in this process, reporting the phase
        ``label`` over the candidates to the normalized tracker
        ``progress``."""
        n_candidates = N_structures.shape[0]
        lib.start_phase(progress, label, n_candidates, unit="candidate")
        scores = np.zeros((n_candidates,))
        for ii in range(n_candidates):
            N = N_structures[ii]
            # calculate NNDs over self.N_sim repeated simulations
            dists_sim = get_NN_dist_simulated(
                N, self.N_sim, self.mixer, duplicate=False
            )
            # score the simulation results
            scores[ii] = NND_score(dists_sim, self.dists_gt)
            progress.set_value(ii + 1)
        progress.set_value(n_candidates)
        return N_structures, scores

    def get_subset_N_structures(
        self,
        N_structures: lib.IntArray2D,
        center_N_structures: lib.IntArray1D,
        radius: float = BOOTSTRAP_DISTANCE,
        p: float = BOOTSTRAP_DISTANCE_METRIC,
    ) -> lib.IntArray2D:
        """Find a subset of N_structures that are within a given radius
        from the center_proportions.

        Parameters
        ----------
        N_structures : lib.IntArray2D
            Array where each row specifies each structures count tested.
        center_N_structures : lib.IntArray1D
            Array with the numbers of the structures that are considered
            as the center of the subset (ground-truth).
        radius : float (default=30.0)
            Radius of the hypersphere around the center_proportions.
        p : float (default=1.0)
            Power parameter for the Minkowski metric.

        Returns
        -------
        N_structures_subset : lib.IntArray2D
            Subset of N_structures that are within the radius from the
            center_proportions.
        """
        if isinstance(N_structures, dict):
            N_structures = self.mixer.convert_N_structures_to_array(
                N_structures
            )

        proportions = self.mixer.convert_counts_to_props(N_structures)
        center_proportions = self.mixer.convert_counts_to_props(
            center_N_structures
        )

        proportions_tree = KDTree(proportions)
        indices = proportions_tree.query_ball_point(
            center_proportions, r=radius, p=p
        )
        if len(indices) > len(N_structures):
            return N_structures
        else:
            N_structures_subset = N_structures[indices]
            return N_structures_subset

    def n_futures_done(self, fs: list) -> int:
        """Find the number of tasks finished in the futures.

        Parameters
        ----------
        fs : list of concurrent.Futures
            The futures to poll.

        Returns
        -------
        n_done : int
            How many of them have completed.
        """
        return sum([_.done() for _ in fs])

    def scores_from_futures(
        self, fs: list
    ) -> tuple[lib.IntArray2D, lib.FloatArray1D]:
        """Convert futures resulting from fitting N_structures with
        multiprocessing.

        Parameters
        ----------
        fs : list of concurrent.Futures
            Futures provided from ProcessPoolExecutor after NN fitting.

        Returns
        -------
        N_structures : lib.IntArray2D
            Array where each row specifies each structures count tested.
        scores : lib.FloatArray1D
            Array with the corresponding fitting scores.
        """
        res_list = [f.result() for f in fs]
        N_structures = np.vstack([res[0] for res in res_list])
        scores = np.concatenate([res[1] for res in res_list])
        return N_structures, scores


def _fit_label_unc_for_target(
    target: str,
    models: list[list[Structure]],
    label_unc: dict,
    label_unc_input_: dict,
    nn_counts_keys: list,
    exp_data: dict,
    granularity: int,
    le: dict,
    mask_dict: dict | None,
    width: float | None,
    height: float | None,
    depth: float | None,
    random_rot_mode,
    N_sim: int,
    parallel: bool,
    savedir: str,
    progress: lib.Progress,
    fitting_mode: Literal[
        "coarse-to-fine", "bayesian", "brute-force"
    ] = "coarse-to-fine",
    round_counter: list | None = None,
    total_rounds: int | None = None,
) -> float:
    """Find the best-fit label-uncertainty value for a single target.

    If only one candidate value is provided, it is returned immediately.
    Otherwise each candidate is tested via ``compare_models_given_label_unc``
    and the value yielding the lowest KS2 score is returned.

    Parameters
    ----------
    target : str
        Name of the molecular target.
    models : list of lists of Structure
        Full set of models; only monomers of ``target`` are used.
    label_unc : dict
        Current search space – a list of floats per target.
    label_unc_input_ : dict
        Starting-point values (first element of each list) for every target.
    nn_counts_keys : list of str
        Keys for the nn_counts dict (used to reset counts per trial).
    exp_data : dict
        Molecular targets' names as keys and spatial coordinates of the
        observed molecules as values.
    granularity : int
        Granularity as in :func:`generate_N_structures`.
    le : dict
        Labeling efficiency for each molecular target species.
    mask_dict : dict or None
        Dictionary of the form {"mask": mask, "info": mask_info}, or
        None if no mask is used.
    width, height, depth : float or None
        Width, height and depth of the simulated ROI in nm, see
        :func:`compare_models_given_label_unc`.
    random_rot_mode : {"2D", "3D", None}
        Mode of random rotation of structures.
    N_sim : int
        Number of times each simulation is repeated.
    parallel : bool
        Whether the candidates are scored in a pool of worker
        processes, see ``SPINNA.fit``.
    savedir : str
        Directory where the fitting scores are saved as .csv files. If
        "" is given, the files are not saved.
    progress : lib.Progress
        Normalized progress tracker (see ``lib.normalize_progress``),
        passed to :func:`compare_models_given_label_unc`.
    fitting_mode : {"coarse-to-fine", "bayesian", "brute-force"}, optional
        How the stoichiometry search space is explored; see
        :meth:`SPINNA.fit`. Default is "coarse-to-fine".
    round_counter : list, optional
        One-element list counting the rounds run so far, see
        :func:`compare_models_given_label_unc`. Default is None.
    total_rounds : int, optional
        Total number of rounds, shown alongside ``round_counter``.
        Default is None.

    Notes
    -----
    The parameters from ``exp_data`` on are forwarded to
    :func:`compare_models_given_label_unc`.

    Returns
    -------
    best_l_unc : float
        The label-uncertainty value that produced the lowest KS2 score.
    scores : list of float or None
        KS2 score of each candidate value, or None if only one value
        was given (and nothing was fitted).
    """
    l_unc = label_unc[target]
    if len(l_unc) == 1:
        return float(l_unc[0]), None

    # build models containing only the target's monomers
    target_models = [
        [s for s in model if [target] == s.targets] for model in models
    ]

    # only compare target-to-itself 1st-NN distances
    nn_counts = {key: 0 for key in nn_counts_keys}
    nn_counts[f"{target}-{target}"] = 1

    best_score = np.inf
    best_l_unc = 5.0
    scores = []
    for k, l_unc_ in enumerate(l_unc):
        progress_title = (
            f"Fitting label uncertainty for {target}: "
            f"{l_unc_:.2f} nm ({k + 1}/{len(l_unc)})"
        )
        label_unc_input = deepcopy(label_unc_input_)
        label_unc_input[target] = l_unc_
        score = compare_models_given_label_unc(
            models=target_models,
            exp_data=exp_data,
            granularity=granularity,
            label_unc=label_unc_input,
            le=le,
            mask_dict=mask_dict,
            width=width,
            height=height,
            depth=depth,
            random_rot_mode=random_rot_mode,
            nn_counts=nn_counts,
            N_sim=N_sim,
            parallel=parallel,
            savedir=savedir,
            progress=progress,
            progress_title=progress_title,
            fitting_mode=fitting_mode,
            round_counter=round_counter,
            total_rounds=total_rounds,
        )[0]
        scores.append(float(score))
        if score < best_score:
            best_score = score
            best_l_unc = l_unc_
    return float(best_l_unc), scores


def _fit_label_uncertainties(
    targets: list[str],
    models: list[list[Structure]],
    label_unc: dict,
    nn_counts_keys: list,
    progress: lib.Progress,
    round_counter: list,
    total_rounds: int,
    **fit_kwargs,
) -> tuple[dict, dict]:
    """Fit the label uncertainty of each target in turn, see
    :func:`fit_label_uncertainty`, with a normalized tracker and the
    round counting of :func:`compare_models`.

    While one target is fitted, the other targets take the first of
    their candidate values. ``fit_kwargs`` are the remaining arguments
    of :func:`_fit_label_unc_for_target`.

    Returns
    -------
    fitted : dict
        Best-fitting label uncertainty (nm) of each target in
        ``targets``.
    scores : dict
        For each target with more than one candidate value, a dict
        with "candidates" (nm) and "scores" (KS2 score of each).
    """
    # used for the fitting of label uncertainties, each target must be
    # specified
    label_unc_start = {
        target: float(lunc[0]) for target, lunc in label_unc.items()
    }
    fitted = {}
    scores = {}
    for target in targets:
        fitted[target], target_scores = _fit_label_unc_for_target(
            target=target,
            models=models,
            label_unc=label_unc,
            label_unc_input_=label_unc_start,
            nn_counts_keys=nn_counts_keys,
            progress=progress,
            round_counter=round_counter,
            total_rounds=total_rounds,
            **fit_kwargs,
        )
        if target_scores is not None:
            scores[target] = {
                "candidates": [float(c) for c in label_unc[target]],
                "scores": target_scores,
            }
    return fitted, scores


def _nn_counts_keys(targets: list[str]) -> list[str]:
    """Keys "target1-target2" of the NN counts of all pairs of
    targets."""
    return [
        f"{target1}-{target2}"
        for ii, target1 in enumerate(targets)
        for target2 in targets[ii:]
    ]


def fit_label_uncertainty(
    models: list[list[Structure]],
    exp_data: dict,
    granularity: int,
    label_unc: dict,
    le: dict,
    N_sim: int = 1,
    mask_dict: dict | None = None,
    width: float | None = None,
    height: float | None = None,
    depth: float | None = None,
    random_rot_mode: Literal["2D", "3D"] | None = "2D",
    parallel: bool = True,
    savedir: str = "",
    progress: lib.Progress | Literal["console"] | None = None,
    fitting_mode: Literal[
        "coarse-to-fine", "bayesian", "brute-force"
    ] = "coarse-to-fine",
) -> tuple[dict, dict]:
    """Fit the label uncertainty of each molecular target species.

    For each target with more than one candidate value in
    ``label_unc``, every candidate is scored by fitting the monomers of
    that target (in each model) to the nearest neighbor distances of
    the target to itself; the candidate with the lowest
    Kolmogorov-Smirnov two-sample statistic (KS2) wins. While one
    target is fitted, the other targets take the first of their
    candidate values. This is the first step of
    :func:`compare_models`, which then compares the models with the
    fitted label uncertainties.

    Parameters
    ----------
    models : list of lists of Structure
        Each element contains the list of structures that form a SPINNA
        model. Only the monomers (structures with a single molecule of
        one target) are used.
    exp_data : dict
        Dictionary with molecular targets' names as keys and spatial
        coordinates of the observed molecules as values.
    granularity : int
        Granularity as in ``generate_N_structures``.
    label_unc : dict
        Candidate label uncertainties (nm) of each molecular target
        species, a list of floats per target. A list with one value
        fixes the label uncertainty of that target. Not modified.
    le : dict
        Labeling efficiency of each molecular target species.
    N_sim : int, optional
        Number of times each simulation is repeated to obtain smoother
        NND histograms. Default is 1.
    mask_dict : dict or None, optional
        Dictionary of the form {"mask": mask, "info": mask_info}, see
        :func:`compare_models`. Default is None.
    width, height, depth : float or None, optional
        Width, height and depth of the simulated ROI in nm, see
        :func:`compare_models`. Default is None.
    random_rot_mode : {"2D", "3D"} or None, optional
        Mode of random rotation of structures, see
        :func:`compare_models`. Default is "2D".
    parallel : bool, optional
        If True, the candidates are scored in a pool of worker
        processes (75% of the CPU cores, see ``lib.n_workers``); if
        False, one after another in the calling process. Default is
        True.
    savedir : str, optional
        Path to the directory where the fitting scores are saved as
        .csv files. If "" is given, the files are not saved. Default
        is "".
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Every stoichiometry fit (one per model
        and candidate value) reports the phases of :meth:`SPINNA.fit`,
        titled "[Round r/R] Fitting label uncertainty for <target>:
        <value> nm (k/K) | model m/M". Default is None.
    fitting_mode : {"coarse-to-fine", "bayesian", "brute-force"}, optional
        How the stoichiometry search space is explored, see
        :func:`compare_models`. Default is "coarse-to-fine".

    Returns
    -------
    label_unc : dict
        Best-fitting label uncertainty (nm) of each molecular target
        species of the models, a float per target.
    scores : dict
        For each target with more than one candidate value, a dict with
        "candidates" (the candidate label uncertainties, nm) and
        "scores" (the KS2 score of each candidate; lower is better).
    """
    targets = targets_from_structures(models[0])
    n_models = len(models)
    total_rounds = sum(
        len(label_unc[target]) * n_models
        for target in targets
        if len(label_unc[target]) > 1
    )
    with lib.tracked_progress(
        progress, "Spinning structures", unit="candidate"
    ) as progress:
        return _fit_label_uncertainties(
            targets=targets,
            models=models,
            label_unc=label_unc,
            nn_counts_keys=_nn_counts_keys(targets),
            progress=progress,
            round_counter=[0],
            total_rounds=total_rounds,
            exp_data=exp_data,
            granularity=granularity,
            le=le,
            mask_dict=mask_dict,
            width=width,
            height=height,
            depth=depth,
            random_rot_mode=random_rot_mode,
            N_sim=N_sim,
            parallel=parallel,
            savedir=savedir,
            fitting_mode=fitting_mode,
        )


def _compute_nn_counts(
    targets: list[str],
    models: list[list[Structure]],
    nn_counts: dict,
) -> dict:
    """Update ``nn_counts`` to the maximum NN count seen across all
    models and structures for every pair of targets.

    Parameters
    ----------
    targets : list of str
        Names of the molecular targets.
    models : list of lists of Structure
        Models whose structures are scanned for NN counts.
    nn_counts : dict
        NN count per "target1-target2" key. Updated in-place and
        returned.

    Returns
    -------
    nn_counts : dict
        The updated ``nn_counts``.
    """
    for ii, target1 in enumerate(targets):
        for target2 in targets[ii:]:
            key = f"{target1}-{target2}"
            for model in models:
                for structure in model:
                    nn_counts[key] = max(
                        nn_counts[key],
                        structure.get_max_nn(target1, target2),
                    )
    return nn_counts


def compare_models(
    models: list[list[Structure]],
    exp_data: dict,
    granularity: int,
    label_unc: dict,
    le: dict,
    N_sim: int = 1,
    mask_dict: dict | None = None,
    width: float | None = None,
    height: float | None = None,
    depth: float | None = None,
    random_rot_mode: Literal["2D", "3D"] | None = "2D",
    parallel: bool = True,
    savedir: str = "",
    progress: lib.Progress | Literal["console"] | None = None,
    fitting_mode: Literal[
        "coarse-to-fine", "bayesian", "brute-force"
    ] = "coarse-to-fine",
) -> tuple[float, int, dict, StructureMixer, lib.FloatArray1D]:
    """Compare different models, i.e., ``StructureMixer``'s with label
    uncertainties given the experimental dataset and
    stoichiometries-search-space.

    Parameters
    ----------
    models : list of lists of SingleStructures
        Each element contains the list of SingleStructures that form
        a SPINNA model.
    exp_data : dict
        Dictionary with molecular targets' names as keys and spatial
        coordinates of the observed molecules as values.
    granularity : int
        Granularity as in spinna.generate_N_structures.
    label_unc : dict
        Dictionary specifying the label uncertainty for each molecular
        target species. Keys specify the species and values are lists
        of floats. The label uncertainties are fitted first (see
        ``fit_label_uncertainty``), and the fitted values replace the
        lists in ``label_unc``.
    le : dict
        Dictionary specifying the labeling efficiency for each
        molecular target species. Keys specify the species and values
        are floats.
    N_sim : int, optional
        Number of times each simulation is repeated to obtain smoother
        NND histograms. Default is 1.
    mask_dict : dict, optional
        Dictionary of the form {"mask": mask, "info": mask_info}, where
        mask and mask_info are defined as in StructureMixer. Only used
        when masking is used in simulations. Default is None
    width, height, depth : float, optional
        Width, height and depth of the simulated ROI in nm. If mask is
        provided, ROI is overwritten using the mask metadata. If width,
        height and depth are None, mask_dict must be specified. If
        width and height are given, but no mask and depth is provided,
        2D CSR simulation will be conducted. If width, height and depth
        are given but no mask is provided, 3D CSR simulation will be
        conducted. Default is None
    random_rot_mode : {"2D", "3D"} or None, optional
        Mode of random rotation of structures. If "3D", structures are
        rotated randomly in 3D. If "2D", structures are rotated
        randomly in 2D about z axis. If None, structures are not
        rotated. Default is "2D".
    parallel : bool, optional
        If True, the candidates are scored in a pool of worker
        processes (75% of the CPU cores, see ``lib.n_workers``); if
        False, one after another in the calling process. The
        "bayesian" fitting mode scores one candidate at a time
        either way. Default is True.
    savedir : str, optional
        Path to the directory where the fitting scores are saved as
        .csv files. If "" is given, the files are not saved. Default
        is "".
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Every stoichiometry fit (one per model
        and label uncertainty tested) reports the phases of
        :meth:`SPINNA.fit`, titled "[Round r/R] Fitting label
        uncertainty for <target>: <value> nm (k/K) | model m/M" while
        the label uncertainties are fitted and "[Round r/R] Final
        comparison, label_unc=<values> | model m/M" for the final
        comparison of the models. Default is None.
    fitting_mode : {"coarse-to-fine", "bayesian", "brute-force"}, optional
        If "coarse-to-fine", the fitting is done in two steps: first,
        a coarse grid of structure combinations is tested, (10% of
        evenly distributed structure combinations) and then a finer
        grid is tested around the best combination from the coarse
        grid. If "bayesian", Bayesian optimization with a Gaussian
        Process surrogate is used to efficiently search the space.
        If "brute-force", all combinations of structures are
        tested sequentially. Default is "coarse-to-fine".

    Returns
    -------
    best_score : float
        The best fitting score.
    best_idx : int
        Index of the best fitting model in the models list.
    label_unc : dict
        The best fitting label uncertainties for each molecular target
        species.
    best_mixer : StructureMixer
        The best fitting StructureMixer.
    best_props : lib.FloatArray1D
        The stoichiometry of structures that gives the best fit to the
        data.
    """
    # extract the molecular targets from the models
    targets = targets_from_structures(models[0])
    nn_counts = {key: 0 for key in _nn_counts_keys(targets)}

    # count the total number of SPINNA rounds (one per fit_stoichiometry
    # call) so the progress titles can show "Round X/Y"
    n_models = len(models)
    total_rounds = n_models  # final model comparison
    for target in targets:
        if len(label_unc[target]) > 1:
            total_rounds += len(label_unc[target]) * n_models
    round_counter = [0]

    with lib.tracked_progress(
        progress, "Spinning structures", unit="candidate"
    ) as progress:
        # First we fit label_unc for each target, where we only focus on
        # the structures that contain the target. The fitting can be
        # skipped if label_unc is already provided without the search
        # space.
        fitted, _ = _fit_label_uncertainties(
            targets=targets,
            models=models,
            label_unc=label_unc,
            nn_counts_keys=list(nn_counts.keys()),
            progress=progress,
            round_counter=round_counter,
            total_rounds=total_rounds,
            exp_data=exp_data,
            granularity=granularity,
            le=le,
            mask_dict=mask_dict,
            width=width,
            height=height,
            depth=depth,
            random_rot_mode=random_rot_mode,
            N_sim=N_sim,
            parallel=parallel,
            savedir=savedir,
            fitting_mode=fitting_mode,
        )
        label_unc.update(fitted)

        # test the models with the best fitting label uncertainties; note
        # that here we'd like to pay the attention to the NNDs that are
        # present in all models, i.e., if a simpler model does not
        # contain a structure with a dimer of a certain species, it
        # should still aim to fit the "dimer" NNDs.
        nn_counts = _compute_nn_counts(targets, models, nn_counts)

        # compare the models
        progress_title = f"Final comparison, label_unc={label_unc}"
        (best_score, best_idx, best_mixer, best_props) = (
            compare_models_given_label_unc(
                models=models,
                exp_data=exp_data,
                granularity=granularity,
                label_unc=label_unc,
                le=le,
                mask_dict=mask_dict,
                width=width,
                height=height,
                depth=depth,
                random_rot_mode=random_rot_mode,
                nn_counts=nn_counts,
                N_sim=N_sim,
                parallel=parallel,
                savedir=savedir,
                progress=progress,
                progress_title=progress_title,
                fitting_mode=fitting_mode,
                round_counter=round_counter,
                total_rounds=total_rounds,
            )
        )
    return best_score, best_idx, label_unc, best_mixer, best_props


def compare_models_given_label_unc(
    models: list[list[Structure]],
    exp_data: dict,
    granularity: int,
    label_unc: dict,
    le: dict,
    mask_dict: dict | None = None,
    width: float | None = None,
    height: float | None = None,
    depth: float | None = None,
    random_rot_mode: Literal["2D", "3D"] | None = "2D",
    nn_counts: dict | str = "auto",
    N_sim: int = 1,
    parallel: bool = True,
    savedir: str = "",
    progress: lib.Progress | Literal["console"] | None = None,
    progress_title: str = "Spinning structures",
    fitting_mode: Literal[
        "coarse-to-fine", "bayesian", "brute-force"
    ] = "coarse-to-fine",
    round_counter: list | None = None,
    total_rounds: int | None = None,
) -> tuple[float, int, StructureMixer, lib.FloatArray1D]:
    """Compare different models, i.e., ``StructureMixer``'s given the
    experimental dataset, stoichiometries-search-space and label
    position uncertainty.

    Parameters
    ----------
    models : list of lists of SingleStructures
        Each element contains the list of SingleStructures that form
        a SPINNA model.
    exp_data : dict
        Dictionary with molecular targets' names as keys and spatial
        coordinates of the observed molecules as values.
    granularity : int
        Granularity as in spinna.generate_N_structures.
    label_unc : dict
        Dictionary specifying the label uncertainty for each molecular
        target species. Keys specify the species and values are floats.
    le : dict
        Dictionary specifying the labeling efficiency for each
        molecular target species. Keys specify the species and values
        are floats.
    mask_dict : dict, optional
        Dictionary of the form {"mask": mask, "info": mask_info}, where
        mask and mask_info are defined as in StructureMixer. Only used
        when masking is used in simulations. Default is None.
    width, height, depth : float, optional
        Width, height and depth of the simulated ROI in nm. If mask is
        provided, ROI is overwritten using the mask metadata. If width,
        height and depth are None, mask_dict must be specified. If
        width and height are given, but no mask and depth is provided,
        2D CSR simulation will be conducted. If width, height and depth
        are given but no mask is provided, 3D CSR simulation will be
        conducted. Default is None.
    random_rot_mode : {"2D", "3D", None}, optional
        Mode of random rotation of structures. If "3D", structures are
        rotated randomly in 3D. If "2D", structures are rotated
        randomly in 2D about z axis. If None, structures are not
        rotated. Default is "2D".
    nn_counts : {dict, "auto"}, optional
        Dictionary specifying the number of nearest neighbors that two
        molecular target species form in the structures. Keys are
        strings of the form "target1-target2" and values are integers.
        If "auto", the number of neighbors is determined automatically
        from the structures. If None, no nearest neighbors are
        considered. Default is "auto".
    N_sim : int, optional
        Number of times each simulation is repeated to obtain smoother
        NND histograms. Default is 1.
    parallel : bool, optional
        If True, the candidates are scored in a pool of worker
        processes (75% of the CPU cores, see ``lib.n_workers``); if
        False, one after another in the calling process. The
        "bayesian" fitting mode scores one candidate at a time
        either way. Default is True.
    savedir : str, optional
        Path to the directory where the fitting scores are saved as
        .csv files. If "" is given, the files are not saved. Default
        is "".
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. The stoichiometry fit of each model
        reports the phases of :meth:`SPINNA.fit`, titled
        "[Round r/R] <progress_title> | model m/M" (the round only if
        ``round_counter`` and ``total_rounds`` are given). Default is
        None.
    progress_title : str, optional
        Title of the progress phases, see ``progress``. Default is
        "Spinning structures".
    fitting_mode : {"coarse-to-fine", "bayesian", "brute-force"}, optional
        How the stoichiometry search space is explored; see
        :meth:`SPINNA.fit`. Default is "coarse-to-fine".
    round_counter : list, optional
        One-element list counting the rounds run so far across several calls;
        incremented per model and shown in the progress title. Default None.
    total_rounds : int, optional
        Total number of rounds, shown alongside ``round_counter``. Both must
        be given for the round prefix to appear. Default None.

    Returns
    -------
    best_score : float
        Best fitting score (KS2).
    best_idx : int
        Index of the best fitting model in the models list.
    best_mixer : StructureMixer
        The best fitting StructureMixer.
    best_props : lib.FloatArray1D
        The stoichiometry of structures that gives the best fit to the
        data.
    """
    with lib.tracked_progress(
        progress, progress_title, unit="candidate"
    ) as progress:
        return _compare_models_given_label_unc(
            models,
            exp_data,
            granularity,
            label_unc,
            le,
            mask_dict,
            width,
            height,
            depth,
            random_rot_mode,
            nn_counts,
            N_sim,
            parallel,
            savedir,
            progress,
            progress_title,
            fitting_mode,
            round_counter,
            total_rounds,
        )


def _compare_models_given_label_unc(
    models: list[list[Structure]],
    exp_data: dict,
    granularity: int,
    label_unc: dict,
    le: dict,
    mask_dict: dict | None,
    width: float | None,
    height: float | None,
    depth: float | None,
    random_rot_mode: Literal["2D", "3D"] | None,
    nn_counts: dict | str,
    N_sim: int,
    parallel: bool,
    savedir: str,
    progress: lib.Progress,
    progress_title: str,
    fitting_mode: Literal["coarse-to-fine", "bayesian", "brute-force"],
    round_counter: list | None,
    total_rounds: int | None,
) -> tuple[float, int, StructureMixer, lib.FloatArray1D]:
    """:func:`compare_models_given_label_unc` with a normalized
    tracker."""
    # initialize
    best_mixer = None
    best_idx = None
    best_score = np.inf
    N_total = {
        target: int(len(exp_data[target]) / le[target])
        for target in exp_data.keys()
    }

    for i, model in enumerate(models):
        if round_counter is not None and total_rounds is not None:
            round_counter[0] += 1
            round_prefix = f"[Round {round_counter[0]}/{total_rounds}] "
        else:
            round_prefix = ""
        spinner_title = (
            f"{round_prefix}{progress_title} | model {i + 1}/{len(models)}"
        )
        search_space = generate_N_structures(model, N_total, granularity)
        mixer = StructureMixer(
            structures=model,
            label_unc=label_unc,
            le=le,
            mask_dict=mask_dict,
            width=width,
            height=height,
            depth=depth,
            random_rot_mode=random_rot_mode,
            nn_counts=nn_counts,
        )
        spinner = SPINNA(
            mixer=mixer,
            gt_coords=exp_data,
            N_sim=N_sim,
            progress_title=spinner_title,
        )
        savepath = ""
        if savedir:
            suffix = ("_").join(
                [
                    f"{target}_{lunc:.2f}_nm"
                    for target, lunc in label_unc.items()
                ]
            )
            savepath = os.path.join(
                savedir, f"fit_scores_model_{i + 1}_label_unc_{suffix}.csv"
            )
        # the fit starts its own progress phases, titled spinner_title
        opt_props, score = spinner.fit_stoichiometry(
            N_structures=search_space,
            fitting_mode=fitting_mode,
            save=savepath,
            parallel=parallel,
            progress=progress,
        )
        if score < best_score:
            best_score = score
            best_mixer = mixer
            best_idx = i
            best_props = opt_props
    return best_score, best_idx, best_mixer, best_props


def fit_le(
    target_a: str,
    target_b: str,
    exp_data: dict,
    granularity: int,
    label_unc: dict,
    distances: list[float],
    N_sim: int = 1,
    mask_dict: dict | None = None,
    width: float | None = None,
    height: float | None = None,
    depth: float | None = None,
    random_rot_mode: Literal["2D", "3D"] | None = "2D",
    parallel: bool = True,
    savedir: str = "",
    progress: lib.Progress | Literal["console"] | None = None,
    fitting_mode: Literal[
        "coarse-to-fine", "bayesian", "brute-force"
    ] = "coarse-to-fine",
    bootstrap: bool = False,
) -> (
    tuple[dict, dict, float, float, lib.FloatArray1D, StructureMixer]
    | tuple[dict, dict, float, float, lib.FloatArray1D, StructureMixer, dict]
):
    """Fit labeling efficiency (LE) for two molecular target species.

    Builds the three required structures internally (monomer A, monomer B,
    and a family of heterodimers AB at the requested distances), forces
    LE to 100% during the fit, and delegates to ``compare_models`` which
    fits label uncertainty and picks the best heterodimer distance. The
    recovered structure proportions are reinterpreted as LE values via
    ``get_le_from_props``.

    Parameters
    ----------
    target_a, target_b : str
        Names of the two molecular target species. Both must appear as
        keys in ``exp_data``.
    exp_data : dict
        Dictionary with molecular target names as keys and spatial
        coordinates of the observed molecules as values.
    granularity : int
        Granularity as in ``generate_N_structures``.
    label_unc : dict
        Per-target list of label-uncertainty candidates. When a list has
        a single entry the fit of that target's label_unc is skipped.
    distances : list of float
        Heterodimer distances (nm) to test. When a single entry is
        given the heterodimer distance is fixed.
    N_sim : int, optional
        Number of times each simulation is repeated to obtain smoother
        NND histograms. Default is 1.
    mask_dict : dict or None, optional
        Dictionary of the form {"mask": mask, "info": mask_info}, see
        ``compare_models``. Default is None.
    width, height, depth : float or None, optional
        Width, height and depth of the simulated ROI in nm, see
        ``compare_models``. Default is None.
    random_rot_mode : {"2D", "3D", None}, optional
        Mode of random rotation of structures. Default is "2D".
    parallel : bool, optional
        If True, the candidates are scored in a pool of worker
        processes (75% of the CPU cores, see ``lib.n_workers``); if
        False, one after another in the calling process. The
        "bayesian" fitting mode scores one candidate at a time
        either way. Default is True.
    savedir : str, optional
        Directory where the fitting scores are saved as .csv files. If
        "" is given, the files are not saved. Default is "".
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. Reports the phases of
        :func:`compare_models`. Default is None.
    fitting_mode : {"coarse-to-fine", "bayesian", "brute-force"}, optional
        How the stoichiometry search space is explored; see
        :meth:`SPINNA.fit`. Default is "coarse-to-fine".
    bootstrap : bool, optional
        If True, the uncertainty of the LE values is estimated by
        bootstrapping: data are simulated from the best fit 20 times,
        the structure proportions are refitted near the best fit (see
        :meth:`SPINNA.fit`), and the standard deviation of the LE
        values of the refits is returned as ``le_std``. The refits can
        only find the candidates of the search space, so a coarse
        ``granularity`` limits it: if every refit finds the best fit
        again, it is 0. Default is False.

    Returns
    -------
    le_values : dict
        Recovered LE values per target (percent).
    fitted_label_unc : dict
        Label uncertainty value chosen for each target.
    best_distance : float
        Heterodimer distance that produced the best fit.
    best_score : float
        KS2 score of the best fit.
    best_props : lib.FloatArray1D
        Structure proportions at the best fit (monomer A, monomer B,
        heterodimer).
    best_mixer : StructureMixer
        Mixer corresponding to the best fit (its ``structures`` attribute
        holds [monomer_a, monomer_b, heterodimer(best_distance)]).
    le_std : dict
        Only if ``bootstrap`` is True: standard deviation of the LE
        value of each target over the bootstrap samples (percent).

    Raises
    ------
    ValueError
        If a target is missing from ``exp_data``, the two targets are
        the same, or ``distances`` is empty.
    """
    # validate
    if target_a not in exp_data or target_b not in exp_data:
        raise ValueError(
            "Both target_a and target_b must be present in exp_data."
        )
    if target_a == target_b:
        raise ValueError("target_a and target_b must be distinct.")
    if len(distances) == 0:
        raise ValueError("distances must contain at least one value.")

    # build monomers
    monomer_a = Structure(title=f"Monomer_{target_a}")
    monomer_a.define_coordinates(target_a, [0.0], [0.0], [0.0])
    monomer_b = Structure(title=f"Monomer_{target_b}")
    monomer_b.define_coordinates(target_b, [0.0], [0.0], [0.0])

    # build one model per heterodimer distance
    models = []
    for d in distances:
        het = Structure(title=f"Het_{target_a}_{target_b}_{float(d):.2f}nm")
        het.define_coordinates(target_a, [-float(d) / 2], [0.0], [0.0])
        het.define_coordinates(target_b, [float(d) / 2], [0.0], [0.0])
        models.append([monomer_a, monomer_b, het])

    # LE-fitting trick: simulate with LE = 100% so that the recovered
    # proportions absorb the true LE (le is on the 0-1 scale internally)
    le = {target_a: 1.0, target_b: 1.0}

    with lib.tracked_progress(
        progress, "Spinning structures", unit="candidate"
    ) as progress:
        best_score, idx, fitted_label_unc, best_mixer, best_props = (
            compare_models(
                models=models,
                exp_data=exp_data,
                granularity=granularity,
                label_unc=label_unc,
                le=le,
                N_sim=N_sim,
                mask_dict=mask_dict,
                width=width,
                height=height,
                depth=depth,
                random_rot_mode=random_rot_mode,
                parallel=parallel,
                savedir=savedir,
                progress=progress,
                fitting_mode=fitting_mode,
            )
        )
        best_distance = float(distances[idx])
        le_values = get_le_from_props(best_mixer.structures, best_props)
        result = (
            le_values,
            fitted_label_unc,
            best_distance,
            best_score,
            best_props,
            best_mixer,
        )
        if not bootstrap:
            return result
        le_std = _le_std_from_bootstrap(
            best_mixer, exp_data, best_props, granularity, N_sim, progress
        )
    return result + (le_std,)


def _le_std_from_bootstrap(
    mixer: StructureMixer,
    exp_data: dict,
    best_props: lib.FloatArray1D,
    granularity: int,
    N_sim: int,
    progress: lib.Progress,
) -> dict:
    """Standard deviation of the LE values of ``fit_le`` over bootstrap
    samples simulated from its best fit (``mixer`` and
    ``best_props``), see :meth:`SPINNA._run_bootstrap`.

    The LE of each sample is taken from its structure proportions, so
    that the correlation of the proportions (which sum to 1) is kept.

    Returns
    -------
    le_std : dict
        Standard deviation of the LE value of each target (percent).
    """
    # as in compare_models_given_label_unc, with LE = 100% in the fit
    N_total = {target: len(coords) for target, coords in exp_data.items()}
    search_space = generate_N_structures(
        mixer.structures, N_total, granularity
    )
    if isinstance(search_space, dict):
        search_space = mixer.convert_N_structures_to_array(search_space)
    # the candidate of the best fit
    props = np.atleast_2d(mixer.convert_counts_to_props(search_space))
    opt_N_structures = search_space[
        np.argmin(np.abs(props - best_props).sum(axis=1))
    ]
    spinner = SPINNA(
        mixer=mixer,
        gt_coords=exp_data,
        N_sim=N_sim,
        progress_title="Labeling efficiency uncertainty",
    )
    boot_props, _ = spinner._bootstrap_samples(
        search_space, opt_N_structures, progress
    )
    le_samples = [
        get_le_from_props(mixer.structures, sample) for sample in boot_props
    ]
    return {
        target: float(np.std([le[target] for le in le_samples]))
        for target in le_samples[0]
    }


def check_structures_valid_for_fitting(structures: list[Structure]) -> bool:
    """Check if the structures loaded can be used for finding LE.

    This means:
        * 2 molecular target species loaded.
        * The structures loaded are: monomer A, monomer B,
            heterodimer.

    Parameters
    ----------
    structures : list of Structure
        The loaded structures.

    Returns
    -------
    valid : bool
        True if structures loaded can be used for finding LE.
    """
    targets = list(set([structure.targets[0] for structure in structures]))
    # 2 targets are present
    if len(targets) != 2:
        return False

    # 3 structures are present
    if len(structures) != 3:
        return False

    # search through structures - monomers and heterodimer
    flag_le_structures = {"A": False, "B": False, "AB": False}
    target_a = targets[0]
    target_b = targets[1]
    for structure in structures:
        # monomer A?
        if (
            len(structure.targets) == 1
            and structure.targets[0] == target_a
            and len(structure.x[target_a]) == 1
        ):
            flag_le_structures["A"] = True
        # monomer B?
        if (
            len(structure.targets) == 1
            and structure.targets[0] == target_b
            and len(structure.x[target_b]) == 1
        ):
            flag_le_structures["B"] = True
        # heterodimer?
        if (
            len(structure.targets) == 2
            and target_a in structure.targets
            and target_b in structure.targets
            and len(structure.x[target_a]) == 1
            and len(structure.x[target_b]) == 1
        ):
            flag_le_structures["AB"] = True
    return all(flag_le_structures.values())


def get_le_from_props(
    structures: list[Structure],
    opt_props: lib.FloatArray1D | tuple[lib.FloatArray1D, lib.FloatArray1D],
) -> dict:
    """Based on the fitted proportions of structures, extract the
    LE values.

    Parameters
    ----------
    structures : list of Structure
        List of the structures used for fitting.
    opt_props : lib.FloatArray1D or tuple
        Fitted proportions of the structures. If bootstraping was used,
        the tuple is accepted and only the mean value is used; for the
        uncertainty of the LE values, see ``fit_le(bootstrap=True)``.

    Returns
    -------
    le_values : dict
        Dictionary with LE values for the two targets.

    Raises
    ------
    ValueError
        If the structures are not valid for fitting. See
        ``check_structures_valid_for_fitting`` for details.
    """
    if not check_structures_valid_for_fitting(structures):
        raise ValueError("Invalid structures for fitting.")

    targets = list(set([structure.targets[0] for structure in structures]))
    props_ = {}
    target_a = targets[0]
    target_b = targets[1]
    if isinstance(opt_props, tuple):
        opt_props = opt_props[0]
    for idx, structure in enumerate(structures):
        # monomer A?
        if (
            len(structure.targets) == 1
            and structure.targets[0] == target_a
            and len(structure.x[target_a]) == 1
        ):
            props_["A"] = opt_props[idx]
        # monomer B?
        if (
            len(structure.targets) == 1
            and structure.targets[0] == target_b
            and len(structure.x[target_b]) == 1
        ):
            props_["B"] = opt_props[idx]
        # heterodimer?
        if (
            len(structure.targets) == 2
            and target_a in structure.targets
            and target_b in structure.targets
            and len(structure.x[target_a]) == 1
            and len(structure.x[target_b]) == 1
        ):
            props_["AB"] = opt_props[idx]
    # we need the proportion of structures, not molecules in
    # structures
    props_["AB"] = props_["AB"] / 2
    le_values = {
        target_a: props_["AB"] / (props_["B"] + props_["AB"]) * 100,
        target_b: props_["AB"] / (props_["A"] + props_["AB"]) * 100,
    }
    return le_values


# SPINNA batch analysis (``picasso spinna -p``)


def _parse_float_list(value) -> list:
    """Parse a CSV cell into a list of floats. Accepts a numeric scalar
    or a comma-separated string like ``"3,4,5"``."""
    if isinstance(value, bool):
        raise ValueError("Expected a number or comma-separated string.")
    if isinstance(value, (int, float)):
        return [float(value)]
    return [float(x.strip()) for x in str(value).split(",") if x.strip()]


def _spinna_targets_from_row(row) -> list:
    """Derive target names from the ``exp_data_*`` columns of a CSV row.

    LE fitting does not load a structures yaml, so targets come from
    column names. The first non-empty ``exp_data_*`` column maps to
    ``target_a`` in ``spinna.fit_le``.
    """
    prefix = "exp_data_"
    targets = [
        c[len(prefix) :]
        for c in row.index
        if c.startswith(prefix) and pd.notna(row[c])
    ]
    if len(targets) != 2:
        raise ValueError(
            "LE fitting requires exactly two targets (two non-empty "
            f"exp_data_* columns); found: {targets}"
        )
    return targets


def _spinna_parse_distances(row) -> list:
    """Parse the ``distances`` column of an LE-fitting row into a list
    of candidate heterodimer distances (nm)."""
    if "distances" not in row.index or pd.isna(row["distances"]):
        raise ValueError("Column 'distances' is required when le_fitting=1.")
    distances = _parse_float_list(row["distances"])
    if not distances:
        raise ValueError("'distances' must contain at least one value.")
    return distances


def _spinna_resolve_relative_paths(
    parameters: pd.DataFrame, csv_dir: str
) -> None:
    """Resolve relative input paths of the parameters file in place.

    A relative path in ``structures_filename``, ``exp_data_*`` or
    ``mask_filename_*`` that does not exist relative to the current
    working directory is looked up in the folder of the parameters
    file, so that a batch runs wherever it was started from (e.g., in
    the GUI).
    """
    columns = [
        c
        for c in parameters.columns
        if c == "structures_filename"
        or c.startswith("exp_data_")
        or c.startswith("mask_filename_")
    ]
    for column in columns:
        for index, value in parameters[column].items():
            if not isinstance(value, str) or not value.strip():
                continue
            value = value.strip()
            if os.path.isabs(value) or os.path.exists(value):
                continue
            candidate = os.path.join(csv_dir, value)
            if os.path.exists(candidate):
                parameters.at[index, column] = candidate


def _spinna_validate_parameters(
    parameters_filename: str,
) -> tuple:
    """Validate the parameters file and create a result directory name.

    Also checks that all required columns are present; the result
    directory name is made unique.

    Parameters
    ----------
    parameters_filename : str
        Path to the ``.csv`` file with the SPINNA fitting parameters.

    Returns
    -------
    tuple[pd.DataFrame, str]
        ``(parameters, result_dir)``
    """
    if not isinstance(parameters_filename, str):
        raise TypeError(
            "parameters_filename must be a string ending with .csv"
        )
    elif not parameters_filename.endswith(".csv"):
        raise TypeError("parameters_filename must end with .csv")

    parameters = pd.read_csv(parameters_filename)
    if "rotation_mode" in parameters.columns:
        # "None" (no rotations) is a value, which pandas reads as missing
        parameters["rotation_mode"] = pd.read_csv(
            parameters_filename,
            usecols=["rotation_mode"],
            dtype=str,
            keep_default_na=False,
        )["rotation_mode"]

    _spinna_resolve_relative_paths(
        parameters, os.path.dirname(os.path.abspath(parameters_filename))
    )

    path, ext = os.path.splitext(parameters_filename)
    result_dir = path + "__fitting_results"
    if os.path.isdir(result_dir):
        i = 1
        while True:
            result_dir_ = result_dir + f"_{i}"
            if not os.path.isdir(result_dir_):
                result_dir = result_dir_
                break
            else:
                i += 1

    for column in [
        "granularity",
        "save_filename",
        "NND_bin",
        "NND_maxdist",
        "sim_repeats",
    ]:
        if column not in parameters.columns:
            raise ValueError(
                f"Column {column} not found in the parameters file."
            )

    return parameters, result_dir


def _spinna_check_target_columns(row, target: str, le_fitting: bool) -> None:
    """Raise if a target's required columns are missing from the row."""
    for col_name in [f"{_}_{target}" for _ in ["label_unc", "exp_data"]]:
        if col_name not in row.index:
            raise ValueError(
                f"Column {col_name} not found in the parameters file."
            )
    if not le_fitting and f"le_{target}" not in row.index:
        raise ValueError(
            f"Column le_{target} not found in the parameters file."
        )


def _spinna_parse_target_uncertainty(
    row, target: str, le_fitting: bool
) -> tuple:
    """Parse ``label_unc_TARGET`` and ``le_TARGET`` for one target."""
    if le_fitting:
        label_unc = _parse_float_list(row[f"label_unc_{target}"])
        if not label_unc:
            raise ValueError(
                f"label_unc_{target} must contain at least one value."
            )
        return label_unc, 1.0
    return float(row[f"label_unc_{target}"]), float(row[f"le_{target}"]) / 100


def _spinna_stack_exp_data(locs) -> tuple:
    """Stack loc coordinates (nm) into an (N, dim) array."""
    if "z" in locs.columns:
        return np.stack((locs.x, locs.y, locs.z)).T, 3
    return np.stack((locs.x, locs.y)).T, 2


def _spinna_load_target_data(
    row,
    targets: list,
    le_fitting: bool = False,
) -> tuple:
    """Load per-target experimental data and parameters from a CSV row.

    When ``le_fitting`` is True, ``label_unc_TARGET`` is parsed as a
    comma-separated list of candidates (single values are still accepted),
    ``le_TARGET`` is not read (LE is what is being fit), and
    ``n_simulated`` is the raw localization count (no LE division).

    Parameters
    ----------
    row : pd.Series
        One row of the parameters file.
    targets : list of str
        Names of the targets.
    le_fitting : bool, optional
        Whether the labeling efficiency is fitted. Default is False.

    Returns
    -------
    tuple[dict, dict, dict, dict, int, dict]
        ``(label_unc, le, exp_data, n_simulated, dim, infos)``
    """
    label_unc: dict = {}
    le: dict = {}
    exp_data: dict = {}
    n_simulated: dict = {}
    infos: dict = {}
    dim = 2

    for target in targets:
        _spinna_check_target_columns(row, target, le_fitting)
        label_unc[target], le[target] = _spinna_parse_target_uncertainty(
            row, target, le_fitting
        )

        locs, info = io.load_locs(str(row[f"exp_data_{target}"]))
        infos[target] = info
        exp_data[target], dim = _spinna_stack_exp_data(locs)

        if le_fitting:
            n_simulated[target] = len(locs)
        else:
            n_simulated[target] = int(len(locs) / le[target])

    return label_unc, le, exp_data, n_simulated, dim, infos


def _spinna_resolve_roi_3d(row) -> tuple:
    """Resolve a homogeneous 3D ROI (volume, z_range) from a row.

    Parameters
    ----------
    row : pd.Series
        One row of the parameters file.

    Returns
    -------
    tuple[float | None, float | None, bool]
        ``(volume, z_range, apply_mask)``
    """
    if "volume" not in row.index:
        return None, None, True
    volume = float(row["volume"])
    if "z_range" not in row.index:
        raise ValueError(
            "Column z_range not found in the parameters file."
            " 3D simulation was specified with homogeneous"
            " distribution. Please specify z_range."
        )
    return volume, float(row["z_range"]), False


def _spinna_resolve_roi_2d(row, targets: list, infos: dict | None) -> tuple:
    """Resolve a homogeneous 2D ROI (area) from a row.

    If the ``area`` column is missing or empty, the area is recovered from
    the experimental data metadata key ``"Area (um^2)"`` (taken from the
    first target's info).

    Parameters
    ----------
    row : pd.Series
        One row of the parameters file.
    targets : list of str
        Names of the targets.
    infos : dict or None
        Metadata of the experimental data per target.

    Returns
    -------
    tuple[float | None, bool]
        ``(area, apply_mask)``
    """
    if "area" in row.index and pd.notna(row["area"]):
        return float(row["area"]), False
    if infos:
        meta_area = lib.get_from_metadata(infos[targets[0]], "Area (um^2)")
        if meta_area is not None:
            return float(meta_area), False
    return None, True


def _spinna_resolve_mask_paths(row, targets: list) -> dict:
    """Collect and validate the per-target mask filenames from a row."""
    mask_paths = {}
    for target in targets:
        if f"mask_filename_{target}" not in row.index:
            raise ValueError(
                f"Column mask_filename_{target} not found in the"
                " parameters file."
            )
        mask_paths[target] = row[f"mask_filename_{target}"]
    return mask_paths


def _spinna_resolve_roi(
    row, dim: int, targets: list, infos: dict | None = None
) -> tuple:
    """Determine ROI parameters for a row: homogeneous or masked.

    Parameters
    ----------
    row : pd.Series
        One row of the parameters file.
    dim : int
        Dimensionality of the data, 2 or 3.
    targets : list of str
        Names of the targets.
    infos : dict or None, optional
        Metadata of the experimental data per target, used to recover
        the 2D area. Default is None.

    Returns
    -------
    tuple[bool, dict, float | None, float | None, float | None]
        ``(apply_mask, mask_paths, area, volume, z_range)``
    """
    apply_mask = True
    area = volume = z_range = None

    if dim == 3:
        volume, z_range, apply_mask = _spinna_resolve_roi_3d(row)
    elif dim == 2:
        area, apply_mask = _spinna_resolve_roi_2d(row, targets, infos)

    mask_paths = _spinna_resolve_mask_paths(row, targets) if apply_mask else {}
    return apply_mask, mask_paths, area, volume, z_range


def _spinna_compute_roi(
    targets: list,
    apply_mask: bool,
    mask_paths: dict,
    dim: int,
    area,
    volume,
    z_range,
) -> tuple:
    """Resolve the simulation ROI for a row.

    Parameters
    ----------
    targets : list of str
        Names of the targets.
    apply_mask : bool
        Whether masks are used instead of a homogeneous ROI.
    mask_paths : dict
        Path of the ``.npy`` mask per target.
    dim : int
        Dimensionality of the data, 2 or 3.
    area : float or None
        Area of the 2D homogeneous ROI in um^2.
    volume : float or None
        Volume of the 3D homogeneous ROI in um^3.
    z_range : float or None
        Depth of the 3D homogeneous ROI in nm.

    Returns
    -------
    tuple[dict | None, float | None, float | None, float | None]
        ``(mask_dict, width, height, depth)``
    """
    from .io import FORMAT_VERSION_ATTR, check_format_version, load_yaml

    if apply_mask:
        masks: dict = {}
        mask_info: dict = {}
        width = height = depth = None
        for target in targets:
            masks[target] = np.load(mask_paths[target])
            mask_path = os.path.splitext(mask_paths[target])[0] + ".yaml"
            mask_info[target] = load_yaml(mask_path)
            check_format_version(
                mask_info[target].get(FORMAT_VERSION_ATTR),
                mask_path,
                kind="mask",
            )
        mask_dict = {"mask": masks, "info": mask_info}
    else:
        mask_dict = None
        if dim == 2:
            width = height = np.sqrt(area * 1e6)
            depth = None
        else:  # dim == 3
            depth = z_range
            width = height = np.sqrt(volume * 1e9 / depth)

    return mask_dict, width, height, depth


def _spinna_build_mixer(
    structures: list,
    targets: list,
    label_unc: dict,
    le: dict,
    random_rot_mode: str | None,
    apply_mask: bool,
    mask_paths: dict,
    dim: int,
    area,
    volume,
    z_range,
):
    """Build a ``StructureMixer`` from resolved ROI and target data."""
    mask_dict, width, height, depth = _spinna_compute_roi(
        targets,
        apply_mask,
        mask_paths,
        dim,
        area,
        volume,
        z_range,
    )
    return StructureMixer(
        structures=structures,
        label_unc=label_unc,
        le=le,
        mask_dict=mask_dict,
        width=width,
        height=height,
        depth=depth,
        random_rot_mode=random_rot_mode,
    )


def _spinna_roi_results(
    row, targets: list, apply_mask: bool, dim: int, area, volume, z_range
) -> dict:
    """Report the ROI (mask paths, or area/volume/z-range) used for a row."""
    if apply_mask:
        return {
            "File location of masks": [
                row[f"mask_filename_{target}"] for target in targets
            ]
        }
    if dim == 2:
        return {"Area (um^2)": area}
    if dim == 3:
        return {"Volume (um^3)": volume, "Z range (nm)": z_range}
    return {}


def _spinna_collect_le_fit_results(
    row,
    targets: list,
    structures: list,
    opt_props,
    score,
    label_unc: dict,
    random_rot_mode: str | None,
    dim: int,
    granularity,
    sim_repeats: int,
    apply_mask: bool,
    area,
    volume,
    z_range,
    label_unc_search: dict | None,
    distances_search: list | None,
    best_distance: float | None,
    le_values: dict | None,
    le_std: dict | None = None,
) -> dict:
    """Assemble the results dict for an LE-fitting row; with
    bootstrapping (``le_std``), each LE is given as "mean +/- s.d.".
    """
    results: dict = {
        "Molecular targets": targets,
        "File location of experimental data": [
            str(row[f"exp_data_{target}"]) for target in targets
        ],
        "Parameters search space granularity": granularity,
        "Dimensionality": f"{dim}D",
        "Rotation mode": str(random_rot_mode),
        "Number of simulation repeats": sim_repeats,
    }
    if label_unc_search is not None:
        for target in targets:
            results[f"Label-uncertainty search space (nm) for {target}"] = (
                ", ".join(f"{float(v):.2f}" for v in label_unc_search[target])
            )
    for target in targets:
        results[f"Fitted label uncertainty (nm) for {target}"] = (
            f"{float(label_unc[target]):.4f}"
        )
    if distances_search is not None:
        results["Heterodimer distance search space (nm)"] = ", ".join(
            f"{float(v):.2f}" for v in distances_search
        )
    if best_distance is not None:
        results["Fitted heterodimer distance (nm)"] = (
            f"{float(best_distance):.4f}"
        )
    if le_values is not None:
        for target in targets:
            le_text = f"{float(le_values[target]):.2f}"
            if le_std is not None:
                le_text += f" +/- {float(le_std[target]):.2f}"
            results[f"Fitted labeling efficiency (%) for {target}"] = le_text
    results["Best fitting structure proportions (%)"] = ", ".join(
        f"{s.title}: {float(p):.2f}" for s, p in zip(structures, opt_props)
    )
    results["Modified Kolmogorov-Smirnov score"] = score
    results.update(
        _spinna_roi_results(
            row, targets, apply_mask, dim, area, volume, z_range
        )
    )
    return results


def _spinna_relative_proportions(
    targets: list, structures: list, mixer, opt_props, n_simulated: dict
) -> dict:
    """Report each target's relative proportion across structures."""
    opt_props_ = opt_props[0] if isinstance(opt_props, tuple) else opt_props
    results = {}
    for target in targets:
        rel_props = mixer.convert_props_for_target(
            opt_props_, target, n_simulated
        )
        idx_valid = np.where(rel_props != np.inf)[0]
        value = ", ".join(
            [f"{structures[i].title}: {rel_props[i]:.2f}%" for i in idx_valid]
        )
        results[f"Relative proportions of {target} in"] = value
    return results


def _spinna_collect_structure_results(
    row,
    targets: list,
    structures: list,
    mixer,
    opt_props,
    score,
    label_unc: dict,
    le: dict,
    random_rot_mode: str | None,
    dim: int,
    granularity,
    N_structures: dict,
    sim_repeats: int,
    apply_mask: bool,
    area,
    volume,
    z_range,
    n_simulated: dict,
) -> dict:
    """Assemble the results dict for a structure-fitting row."""
    results: dict = {
        "File location of structures": row["structures_filename"],
        "Molecular targets": targets,
        "File location of experimental data": [
            str(row[f"exp_data_{target}"]) for target in targets
        ],
        "Labeling efficiency (%)": [le[target] * 100 for target in targets],
        "Label uncertainty (nm)": list(label_unc.values()),
        "Rotation mode": str(random_rot_mode),
        "Dimensionality": f"{dim}D",
        "Parameters search space granularity": granularity,
        "Fitted structures names": list(N_structures.keys()),
        "Number of simulation repeats": sim_repeats,
    }

    if isinstance(opt_props, tuple):
        props_mean, props_std = opt_props
        results["Modified Kolmogorov-Smirnov score +/- s.d."] = score
        results["Fitted proportions of structures"] = ", ".join(
            [
                f"{props_mean[i]:.2f} +/- {props_std[i]:.2f}%"
                for i in range(len(props_mean))
            ]
        )
    else:
        results["Modified Kolmogorov-Smirnov score"] = score
        results["Fitted proportions of structures"] = opt_props

    if len(targets) > 1:
        results.update(
            _spinna_relative_proportions(
                targets, structures, mixer, opt_props, n_simulated
            )
        )

    results.update(
        _spinna_roi_results(
            row, targets, apply_mask, dim, area, volume, z_range
        )
    )
    return results


def _spinna_collect_results(
    row,
    targets: list,
    structures: list,
    mixer,
    opt_props,
    score,
    label_unc: dict,
    le: dict,
    random_rot_mode: str | None,
    dim: int,
    granularity,
    N_structures: dict,
    sim_repeats: int,
    apply_mask: bool,
    mask_paths: dict,
    area,
    volume,
    z_range,
    n_simulated: dict,
    le_fitting: bool = False,
    label_unc_search: dict | None = None,
    distances_search: list | None = None,
    best_distance: float | None = None,
    le_values: dict | None = None,
    le_std: dict | None = None,
) -> dict:
    """Assemble the full results dict from fitting output.

    When ``le_fitting`` is True, the dict reports the recovered LE
    values, fitted label uncertainty and heterodimer distance (plus the
    search spaces used), mirroring the GUI's Fit LE summary keys.
    """
    from datetime import datetime

    results = {"Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

    if le_fitting:
        results.update(
            _spinna_collect_le_fit_results(
                row,
                targets,
                structures,
                opt_props,
                score,
                label_unc,
                random_rot_mode,
                dim,
                granularity,
                sim_repeats,
                apply_mask,
                area,
                volume,
                z_range,
                label_unc_search,
                distances_search,
                best_distance,
                le_values,
                le_std,
            )
        )
    else:
        results.update(
            _spinna_collect_structure_results(
                row,
                targets,
                structures,
                mixer,
                opt_props,
                score,
                label_unc,
                le,
                random_rot_mode,
                dim,
                granularity,
                N_structures,
                sim_repeats,
                apply_mask,
                area,
                volume,
                z_range,
                n_simulated,
            )
        )

    return results


def _spinna_plot_nnd(
    mixer,
    targets: list,
    exp_data: dict,
    opt_props,
    n_simulated: dict,
    sim_repeats: int,
    NND_bin: float,
    NND_maxdist: float,
    nn_plotted: int,
    save_filename: str,
) -> None:
    """Compute and save NND plots for all target pairs."""
    nn_counts = {
        f"{t1}-{t2}": nn_plotted
        for i, t1 in enumerate(targets)
        for t2 in targets[i:]
    }
    mixer.nn_counts = nn_counts
    n_total = sum(n_simulated.values())

    opt_for_counts = (
        opt_props[0] if isinstance(opt_props, tuple) else opt_props
    )
    dist_sim = get_NN_dist_simulated(
        mixer.convert_props_to_counts(opt_for_counts, n_total),
        sim_repeats,
        mixer,
        duplicate=True,
    )

    for i, (t1, t2, _) in enumerate(mixer.get_neighbor_idx(duplicate=True)):
        fig, ax = plot_NN(
            dist=dist_sim[i],
            mode="plot",
            show_legend=False,
            return_fig=True,
            figsize=(4.947, 3.71),
            alpha=1.0,
            binsize=NND_bin,
            xlim=[0, NND_maxdist],
            title=f"Nearest Neighbors Distances: {t1} -> {t2}",
        )
        fig, ax = plot_NN(
            data1=exp_data[t1],
            data2=exp_data[t2],
            n_neighbors=nn_plotted,
            show_legend=False,
            fig=fig,
            ax=ax,
            mode="hist",
            return_fig=True,
            binsize=NND_bin,
            xlim=[0, NND_maxdist],
            title=f"Nearest Neighbors Distances: {t1} -> {t2}",
            savefig=[
                f"{save_filename}_NND_{t1}_{t2}.{_}" for _ in ["png", "svg"]
            ],
        )
        # release the figure; otherwise pyplot keeps every figure of
        # every batch row in memory (growing RAM + "too many figures")
        plt.close(fig)


def _spinna_row_rotation_mode(row) -> str | None:
    """Read ``rotation_mode`` from a row: "3D", "2D" or None for "None"
    (no rotations), defaulting to "2D" when it is missing or empty."""
    if "rotation_mode" not in row.index:
        return "2D"
    value = row["rotation_mode"]
    mode = "" if pd.isna(value) else str(value).strip()
    if mode in ("2D", "3D"):
        return mode
    if mode == "None":
        return None
    if mode:
        _log.warning(
            f"Invalid rotation_mode '{mode}'. Must be one of '3D', '2D', "
            "'None'. Using default: 2D"
        )
    return "2D"


def _spinna_row_nn_plotted(row) -> int:
    """Read ``nn_plotted`` from a row, defaulting to 4."""
    if "nn_plotted" not in row.index or pd.isna(row["nn_plotted"]):
        return 4
    value = row["nn_plotted"]
    # a column with an empty cell is read as floats, e.g., 3.0
    if (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and float(value).is_integer()
        and value > 0
    ):
        return int(value)
    _log.warning("Invalid nn_plotted. Using default: 4")
    return 4


def _spinna_row_fitting_mode(row) -> str | None:
    """Read ``fitting_mode`` from a row.

    None means "use the per-branch default" (bayesian for standard
    SPINNA, coarse-to-fine for LE fitting).
    """
    if "fitting_mode" not in row.index or pd.isna(row["fitting_mode"]):
        return None
    mode = str(row["fitting_mode"]).strip()
    if mode in ("coarse-to-fine", "bayesian", "brute-force"):
        return mode
    _log.warning(
        f"Invalid fitting_mode '{mode}'. Must be one of "
        "'coarse-to-fine', 'bayesian', 'brute-force'. Using default."
    )
    return None


def _spinna_row_targets_and_structures(
    index: int, row, le_fitting: bool
) -> tuple:
    """Resolve ``(structures, targets)`` for a row.

    ``structures`` is None when ``le_fitting`` is True, since LE fitting
    does not use a structures file.
    """
    if le_fitting:
        return None, _spinna_targets_from_row(row)
    if "structures_filename" not in row.index or pd.isna(
        row["structures_filename"]
    ):
        raise ValueError(
            f"Row {index}: structures_filename is required when "
            "le_fitting != 1."
        )
    return io.load_structures(row["structures_filename"])


def _spinna_process_row(
    index: int,
    row,
    parameters,
    result_dir: str,
    parallel: bool,
    bootstrap: bool,
    progress: lib.Progress,
) -> dict:
    """Run a single SPINNA analysis row and return the results dict."""
    _log.info(f"Running SPINNA on row {index + 1} out of {len(parameters)}.")

    le_fitting = (
        "le_fitting" in row.index
        and pd.notna(row["le_fitting"])
        and int(row["le_fitting"]) == 1
    )

    granularity = row["granularity"]
    NND_bin = row["NND_bin"]
    NND_maxdist = row["NND_maxdist"]
    sim_repeats = row["sim_repeats"]
    save_filename, _ = os.path.splitext(row["save_filename"])
    save_filename = os.path.join(result_dir, os.path.basename(save_filename))

    random_rot_mode = _spinna_row_rotation_mode(row)
    nn_plotted = _spinna_row_nn_plotted(row)
    fitting_mode = _spinna_row_fitting_mode(row)

    structures, targets = _spinna_row_targets_and_structures(
        index, row, le_fitting
    )

    label_unc, le, exp_data, n_simulated, dim, infos = (
        _spinna_load_target_data(
            row,
            targets,
            le_fitting=le_fitting,
        )
    )
    apply_mask, mask_paths, area, volume, z_range = _spinna_resolve_roi(
        row, dim, targets, infos
    )

    if le_fitting:
        return _spinna_process_row_le(
            row=row,
            targets=targets,
            label_unc=label_unc,
            exp_data=exp_data,
            n_simulated=n_simulated,
            dim=dim,
            granularity=granularity,
            sim_repeats=sim_repeats,
            NND_bin=NND_bin,
            NND_maxdist=NND_maxdist,
            nn_plotted=nn_plotted,
            apply_mask=apply_mask,
            mask_paths=mask_paths,
            area=area,
            volume=volume,
            z_range=z_range,
            random_rot_mode=random_rot_mode,
            save_filename=save_filename,
            parallel=parallel,
            bootstrap=bootstrap,
            progress=progress,
            fitting_mode=fitting_mode,
        )

    N_structures = generate_N_structures(structures, n_simulated, granularity)

    mixer = _spinna_build_mixer(
        structures,
        targets,
        label_unc,
        le,
        random_rot_mode,
        apply_mask,
        mask_paths,
        dim,
        area,
        volume,
        z_range,
    )

    opt_props, score = SPINNA(
        mixer=mixer,
        gt_coords=exp_data,
        N_sim=sim_repeats,
    ).fit_stoichiometry(
        N_structures,
        fitting_mode=fitting_mode if fitting_mode is not None else "bayesian",
        save=f"{save_filename}_fit_scores.csv",
        parallel=parallel,
        bootstrap=bootstrap,
        progress=progress,
    )

    results = _spinna_collect_results(
        row,
        targets,
        structures,
        mixer,
        opt_props,
        score,
        label_unc,
        le,
        random_rot_mode,
        dim,
        granularity,
        N_structures,
        sim_repeats,
        apply_mask,
        mask_paths,
        area,
        volume,
        z_range,
        n_simulated,
    )

    with open(f"{save_filename}_fit_summary.txt", "w") as f:
        for key, value in results.items():
            f.write(f"{key}: {value}\n")
    _log.info(f"Results saved to {save_filename}_fit_summary.txt")

    _spinna_plot_nnd(
        mixer,
        targets,
        exp_data,
        opt_props,
        n_simulated,
        sim_repeats,
        NND_bin,
        NND_maxdist,
        nn_plotted,
        save_filename,
    )

    return results


def _spinna_process_row_le(
    *,
    row,
    targets: list,
    label_unc: dict,
    exp_data: dict,
    n_simulated: dict,
    dim: int,
    granularity,
    sim_repeats: int,
    NND_bin: float,
    NND_maxdist: float,
    nn_plotted: int,
    apply_mask: bool,
    mask_paths: dict,
    area,
    volume,
    z_range,
    random_rot_mode: str | None,
    save_filename: str,
    parallel: bool,
    bootstrap: bool,
    progress: lib.Progress,
    fitting_mode: str | None,
) -> dict:
    """LE-fitting branch of ``_spinna_process_row``: builds monomer/
    heterodimer structures via ``spinna.fit_le`` and recovers per-target
    LE from the fitted structure proportions (with their uncertainty if
    ``bootstrap``)."""
    distances = _spinna_parse_distances(row)
    mask_dict, width, height, depth = _spinna_compute_roi(
        targets,
        apply_mask,
        mask_paths,
        dim,
        area,
        volume,
        z_range,
    )

    # snapshot the search-space inputs before calling fit_le —
    # compare_models mutates label_unc in place
    label_unc_input = {t: list(v) for t, v in label_unc.items()}
    distances_input = list(distances)

    fitted = fit_le(
        target_a=targets[0],
        target_b=targets[1],
        exp_data=exp_data,
        granularity=int(granularity),
        label_unc=label_unc,
        distances=distances,
        N_sim=int(sim_repeats),
        mask_dict=mask_dict,
        width=width,
        height=height,
        depth=depth,
        random_rot_mode=random_rot_mode,
        parallel=parallel,
        savedir=os.path.dirname(save_filename),
        progress=progress,
        fitting_mode=(
            fitting_mode if fitting_mode is not None else "bayesian"
        ),
        bootstrap=bootstrap,
    )
    le_values, fitted_label_unc, best_distance, score, best_props = fitted[:5]
    best_mixer = fitted[5]
    le_std = fitted[6] if bootstrap else None

    structures = best_mixer.structures
    results = _spinna_collect_results(
        row,
        targets,
        structures,
        best_mixer,
        best_props,
        score,
        fitted_label_unc,
        {t: 1.0 for t in targets},
        random_rot_mode,
        dim,
        granularity,
        {s.title: None for s in structures},
        sim_repeats,
        apply_mask,
        mask_paths,
        area,
        volume,
        z_range,
        n_simulated,
        le_fitting=True,
        label_unc_search=label_unc_input,
        distances_search=distances_input,
        best_distance=best_distance,
        le_values=le_values,
        le_std=le_std,
    )

    with open(f"{save_filename}_fit_summary.txt", "w") as f:
        for key, value in results.items():
            f.write(f"{key}: {value}\n")
    _log.info(f"Results saved to {save_filename}_fit_summary.txt")

    _spinna_plot_nnd(
        best_mixer,
        targets,
        exp_data,
        best_props,
        n_simulated,
        sim_repeats,
        NND_bin,
        NND_maxdist,
        nn_plotted,
        save_filename,
    )

    return results


def batch_analysis(
    parameters_filename: str,
    *,
    parallel: bool = True,
    bootstrap: bool = False,
    progress: lib.Progress | Literal["console"] | None = None,
) -> tuple[str, pd.DataFrame]:
    """SPINNA batch analysis. Results are automatically saved in
    a new subfolder named "<parameters file name>__fitting_results" in
    the folder where the parameters file is located. Parameters should be
    provided in .csv file. Each row in the file specifies one analysis
    run. The parameters (columns) are:

    - "structures_filename" : Name of the files with structures saved
        (.yaml). Required unless ``le_fitting=1``, in which case the
        monomer/heterodimer structures are built internally and targets
        are taken from the two ``exp_data_TARGET`` columns.
    - "exp_data_TARGET" : Name of the file with experimental data
        (.hdf5). Each target in the structures must have a
        corresponding column, for example, "exp_data_EGFR".
    - "le_TARGET" : Labeling efficiency (%) for each target. Each
        target in the structures must have a corresponding column,
        for example, "le_EGFR". Ignored when ``le_fitting=1``.
    - "label_unc_TARGET" : Label uncertainty (nm) for each target. Each
        target in the structures must have a corresponding column,
        for example: "label_unc_EGFR". When ``le_fitting=1``, this may
        be a comma-separated list of candidates (e.g. ``"3,4,5,6"``);
        a single value disables the per-target search.
    - "granularity" : Granularity used in parameters search space
        generation. The higher the value the more combinations of
        structure counts will be tested.
    - "sim_repeats" : Number of simulation repeats used for obtaining
        smoother NND histograms.
    - "save_filename" : Name of the file where the results will be
        saved.
    - "NND_bin" : Bin size (nm) for the nearest neighbor distance (NND)
        histogram (plotting only).
    - "NND_maxdist" : Maximum distance (nm) for the nearest neighbor
        distance (NND) histogram (plotting only).

    Depending on whether a homo- or heterogeneous (masked) distribution
    is used, the following columns must be present.

    For a homogeneous distribution:

    - "area" or "volume" : Area (2D simulation) or volume (3D
        simulation) of the simulated ROI (um^2 or um^3). For 2D rows,
        "area" is optional: if omitted, the area is read from the
        experimental data metadata key "Area (um^2)" (written by Picasso
        when picks/areas are saved).
    - "z_range" : Applicable only when "volume" is provided. Defines
        the range of z coordinates (nm) of simulated molecular targets.

    For a heterogeneous distribution:

    - "mask_filename_TARGET" : Name of the .npy file with the mask saved for
        each molecular target. Each target in the structures must have
        a corresponding column, for example, "mask_filename_EGFR".

    Optional columns are:

    - "rotation_mode" : Random rotations mode used in analysis. Values
        must be one of {"3D", "2D", "None"}. Default: "2D".
    - "nn_plotted" : Number of nearest neighbors plotted in the NND.
        Only integer values are accepted. Default: 4.
    - "fitting_mode" : Optimization method used to fit the structure
        counts. Values must be one of {"coarse-to-fine", "bayesian",
        "brute-force"}. Default: "bayesian".
    - "le_fitting" : 0 if standard SPINNA is ran, 1 if labeling
        efficiency fitting is to be performed. If the column is not
        provided, standard SPINNA is ran. When set to 1, the batch
        calls ``picasso.spinna.fit_le``: monomer A, monomer B and
        heterodimer(d) structures are built internally for each
        candidate ``distances`` value, label uncertainty is fit per
        target from the comma-separated candidates in
        ``label_unc_TARGET``, and the per-target LE is recovered from
        the fitted structure proportions. Exactly two ``exp_data_*``
        columns must be present; the first column maps to ``target_a``.
        With ``bootstrap`` (``-b/--bootstrap``), each LE is given with
        its uncertainty, see ``fit_le``. For more details about the LE
        fitting, see Hellmeier, Strauss, et al. Nature Methods, 2024.
    - "distances" : Comma-separated list of candidate heterodimer
        distances in nm (e.g. ``"5,10,15,20"``). A single value fixes
        the distance. Required when ``le_fitting=1``; ignored
        otherwise.

    Relative paths of input files are taken relative to the current
    working directory or, if a file is not found there, relative to the
    folder of the parameters file.

    The result files of each row are named after its
    "save_filename": "<save_filename>_fit_summary.txt" and the NND plots
    "<save_filename>_NND_<target 1>_<target 2>.png" (and .svg). The
    results of all rows are saved as "summary_results.csv".

    Parameters
    ----------
    parameters_filename : str
        Path to the parameters file (.csv).
    parallel : bool, optional
        If True, the candidates are scored in a pool of worker
        processes. Default is True.
    bootstrap : bool, optional
        If True, bootstrapping is used. Default is False.
    progress : lib.Progress, "console" or None, optional
        Progress tracker, see ``picasso.lib.Progress``: e.g. a
        ``lib.ProgressDialog``, "console" for a tqdm bar in the console,
        or None for no reporting. The fit of each row reports the phases
        of :meth:`SPINNA.fit` (or :func:`fit_le`). Default is None.

    Returns
    -------
    result_dir : str
        Folder with the results.
    summary : pd.DataFrame
        Results of all rows, one row each, as saved in
        "summary_results.csv".

    References
    ----------
    Hellmeier, J. et al. Quantification of absolute labeling efficiency
    at the single-protein level. Nat Methods 21, 1702-1707 (2024).
    https://doi.org/10.1038/s41592-024-02242-5
    """
    parameters, result_dir = _spinna_validate_parameters(parameters_filename)
    os.makedirs(result_dir, exist_ok=True)

    summary = []
    with lib.tracked_progress(progress, "SPINNA batch analysis") as progress:
        n_rows = len(parameters)
        for i, (index, row) in enumerate(parameters.iterrows()):
            lib.start_phase(
                progress,
                f"Row {i + 1}/{n_rows}: loading data",
                0,
            )
            results = _spinna_process_row(
                index,
                row,
                parameters,
                result_dir,
                parallel,
                bootstrap,
                progress,
            )
            summary.append(results)

    summary = pd.DataFrame(summary)
    summary.to_csv(
        os.path.join(result_dir, "summary_results.csv"),
        index=False,
    )
    return result_dir, summary
