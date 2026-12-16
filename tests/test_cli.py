"""Tests of the ``picasso`` commands that have no test file of their own:
each runs the command line as a user would (``picasso <command> ...``
through ``__main__.main``) and checks the files it writes. The analysis
behind a command is tested with its module; these tests cover the
argument parsing, the wiring to the analysis and the output files.

:author: Rafal Kowalewski, 2026
:copyright: Copyright (c) 2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import logging
import os
import sys

import h5py
import numpy as np
import pandas as pd
import pytest

from picasso import __main__ as cli
from picasso import io, transforms
from tests.test_io import _minflux_table, _write_pmx


def _picasso(monkeypatch, *args) -> None:
    """Run ``picasso <args>`` as from the command line."""
    monkeypatch.setattr(sys, "argv", ["picasso", *map(str, args)])
    cli.main()


@pytest.fixture
def locs_path(locs, info, tmp_path):
    """The bundled localizations (nine origami) saved in ``tmp_path``."""
    path = tmp_path / "locs.hdf5"
    io.save_locs(str(path), locs, info)
    return path


def _out(path, suffix: str) -> str:
    """``path`` with its extension replaced by ``suffix``."""
    return os.path.splitext(str(path))[0] + suffix


# ---------------------------------------------------------------------------
# File conversion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "command, suffix",
    [
        ("hdf2csv", ".csv"),
        ("hdf2ts", ".csv"),
        ("hdf2imagej", ".txt"),
        ("hdf2nis", ".nis.txt"),
        ("hdf2smap", "_sml.mat"),
    ],
)
def test_export_writes_one_file_per_input(
    command, suffix, locs_path, monkeypatch
):
    _picasso(monkeypatch, command, locs_path)
    assert os.path.getsize(_out(locs_path, suffix)) > 0


@pytest.mark.parametrize(
    "command, suffix", [("hdf2chimera", ".chi.xyz"), ("hdf2visp", ".visp.3d")]
)
def test_3d_export(command, suffix, locs, info, tmp_path, monkeypatch):
    path = tmp_path / "locs3d.hdf5"
    rng = np.random.default_rng(0)
    locs3d = locs.assign(z=rng.uniform(-200, 200, len(locs)).astype("f4"))
    io.save_locs(str(path), locs3d, info)
    _picasso(monkeypatch, command, path)
    with open(_out(path, suffix)) as f:
        assert len(f.read().splitlines()) >= len(locs)


@pytest.mark.parametrize("command", ["hdf2chimera", "hdf2visp"])
def test_3d_export_of_2d_localizations_warns(command, locs_path, monkeypatch):
    with pytest.warns(UserWarning, match="No z coordinate"):
        _picasso(monkeypatch, command, locs_path)


def test_export_of_a_folder_converts_every_file(
    locs, info, tmp_path, monkeypatch
):
    for name in ("a", "b"):
        io.save_locs(str(tmp_path / f"{name}.hdf5"), locs, info)
    _picasso(monkeypatch, "hdf2csv", tmp_path)
    for name in ("a", "b"):
        assert len(pd.read_csv(tmp_path / f"{name}.csv")) == len(locs)


def test_hdf2csv_keeps_the_columns(locs, locs_path, monkeypatch):
    _picasso(monkeypatch, "hdf2csv", locs_path)
    exported = pd.read_csv(_out(locs_path, ".csv"))
    assert list(exported.columns) == list(locs.columns)  # no index column
    assert np.allclose(exported["x"], locs["x"], rtol=1e-6)
    assert np.allclose(exported["photons"], locs["photons"], rtol=1e-6)


def test_thunderstorm_round_trip(locs, locs_path, monkeypatch):
    _picasso(monkeypatch, "hdf2ts", locs_path)
    _picasso(monkeypatch, "csv2hdf", _out(locs_path, ".csv"), "-p", 160)
    imported, info = io.load_locs(_out(locs_path, "_locs.hdf5"))
    assert len(imported) == len(locs)
    for column in ("x", "y"):
        assert np.allclose(
            np.sort(imported[column]), np.sort(locs[column]), atol=0.01
        )
    assert info[0]["Pixelsize"] == 160
    assert info[0]["File"] == _out(locs_path, ".csv")


def test_smap2hdf_without_precision_needs_one(tmp_path, monkeypatch, capsys):
    from scipy.io import savemat

    path = tmp_path / "a_sml.mat"
    loc = {"xnm": [100.0, 200.0], "ynm": [300.0, 400.0], "frame": [1.0, 2.0]}
    savemat(str(path), {"loc": {k: np.array(v) for k, v in loc.items()}})
    out = tmp_path / "a_sml_locs.hdf5"
    _picasso(monkeypatch, "smap2hdf", path, "-p", 160)
    assert "Skipped" in capsys.readouterr().out and not out.exists()
    _picasso(monkeypatch, "smap2hdf", path, "-p", 160, "--precision", 8)
    imported, info = io.load_locs(str(out))
    assert np.allclose(imported["lpx"], 8) and np.allclose(imported["lpy"], 8)
    assert info[0]["Precision (nm)"] == 8


def test_pyme2hdf_without_precision_needs_one(tmp_path, monkeypatch, capsys):
    from tests.test_io import _write_pyme_file

    records = np.zeros(2, dtype=[("x", "<f4"), ("y", "<f4"), ("t", "<f4")])
    records["x"], records["y"], records["t"] = [1, 2], [3, 4], [0, 1]
    path = tmp_path / "a.hdf"
    _write_pyme_file(path, "Localizations", records, {"voxelsize.x": 0.1})
    out = tmp_path / "a_locs.hdf5"
    _picasso(monkeypatch, "pyme2hdf", path)
    assert "Skipped" in capsys.readouterr().out and not out.exists()
    _picasso(monkeypatch, "pyme2hdf", path, "--precision", 6)
    imported, _ = io.load_locs(str(out))
    assert np.allclose(imported["lpx"], 6)


def test_smap_round_trip(locs, locs_path, monkeypatch):
    _picasso(monkeypatch, "hdf2smap", locs_path)
    _picasso(monkeypatch, "smap2hdf", _out(locs_path, "_sml.mat"), "-p", 160)
    imported, _ = io.load_locs(_out(locs_path, "_sml_locs.hdf5"))
    assert len(imported) == len(locs)
    assert np.allclose(np.sort(imported["x"]), np.sort(locs["x"]), atol=0.01)


@pytest.mark.parametrize(
    "args", [[], ["--average-traces"], ["--origin", "stage"]]
)
def test_minflux2hdf_writes_one_file_per_fluorophore(
    args, tmp_path, monkeypatch
):
    path = tmp_path / "minflux.pmx"
    _write_pmx(path, _minflux_table(), names={1: "Tom20", 2: "2"})
    _picasso(monkeypatch, "minflux2hdf", path, *args)
    first, _ = io.load_locs(str(tmp_path / "minflux_Tom20_locs.hdf5"))
    second, info = io.load_locs(str(tmp_path / "minflux_fluo2_locs.hdf5"))
    average = "--average-traces" in args
    assert (len(first), len(second)) == ((2, 1) if average else (5, 1))
    assert info[-1]["Average traces"] is average
    stage = "stage" in args
    assert ("MINFLUX origin x (nm)" in info[-1]) is not stage


# ---------------------------------------------------------------------------
# Postprocessing of single files
# ---------------------------------------------------------------------------


def test_link_merges_consecutive_localizations(locs, locs_path, monkeypatch):
    _picasso(monkeypatch, "link", locs_path, "-d", 50, "-t", 2)
    linked, info = io.load_locs(_out(locs_path, "_link.hdf5"))
    assert 0 < len(linked) < len(locs)
    assert linked["len"].sum() >= len(linked)
    assert info[-1]["Step"] == "Link"
    assert info[-1]["Max. distance (nm)"] == 50
    assert info[-1]["Max. transient dark frames"] == 2


def test_dark_times_of_linked_localizations(locs_path, monkeypatch):
    _picasso(monkeypatch, "link", locs_path)
    linked_path = _out(locs_path, "_link.hdf5")
    _picasso(monkeypatch, "dark", linked_path)
    dark, info = io.load_locs(_out(linked_path, "_dark.hdf5"))
    assert "dark" in dark.columns
    assert info[-1]["Generated by"].endswith("Dark")


def test_density_adds_a_column(locs, locs_path, monkeypatch):
    _picasso(monkeypatch, "density", locs_path, 50)
    dense, info = io.load_locs(_out(locs_path, "_density.hdf5"))
    assert len(dense) == len(locs)
    assert (dense["density"] >= 0).all()
    assert info[-1]["Radius (nm)"] == 50


def test_nearest_neighbor_saves_one_distance_per_localization(
    locs, locs_path, monkeypatch
):
    _picasso(monkeypatch, "nearest-neighbor", locs_path)
    distances = np.loadtxt(_out(locs_path, "_minval.txt"))
    assert len(distances) == len(locs)
    assert (distances >= 0).all()


@pytest.mark.parametrize("keep_index", [False, True])
def test_join_concatenates_files(
    keep_index, locs, info, tmp_path, monkeypatch
):
    paths = []
    for name in ("a", "b"):
        path = tmp_path / f"{name}.hdf5"
        io.save_locs(str(path), locs, info)
        paths.append(path)
    _picasso(monkeypatch, "join", *paths, *(["-k"] if keep_index else []))
    joined, joined_info = io.load_locs(_out(paths[0], "_join.hdf5"))
    assert len(joined) == 2 * len(locs)
    n_frames = info[0]["Frames"]
    if keep_index:
        assert joined["frame"].max() < n_frames
    else:
        # the second file follows the first in time
        assert joined["frame"].max() >= n_frames
        assert joined_info[0]["Frames"] == joined["frame"].max() + 1
    # which file each localization comes from
    assert list(np.bincount(joined["channel"])) == [len(locs)] * 2
    assert "channel_input" not in joined.columns


def test_join_keeps_the_channels_of_a_joined_file(
    locs, info, tmp_path, monkeypatch
):
    paths = []
    for name in ("a", "b"):
        path = tmp_path / f"{name}.hdf5"
        io.save_locs(str(path), locs, info)
        paths.append(path)
    _picasso(monkeypatch, "join", *paths)
    joined = _out(paths[0], "_join.hdf5")
    _picasso(monkeypatch, "join", joined, paths[0])
    rejoined, _ = io.load_locs(_out(joined, "_join.hdf5"))
    assert list(np.bincount(rejoined["channel"])) == [2 * len(locs), len(locs)]
    inputs = rejoined.loc[rejoined["channel"] == 0, "channel_input"]
    assert list(np.bincount(inputs)) == [len(locs)] * 2
    assert (
        rejoined.loc[rejoined["channel"] == 1, "channel_input"] == -1
    ).all()


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


N_ORIGAMI = 9  # in the bundled localizations


def test_dbscan_finds_the_origami(locs, locs_path, monkeypatch):
    _picasso(monkeypatch, "dbscan", locs_path, 50, 5)
    clustered, info = io.load_locs(_out(locs_path, "_dbscan.hdf5"))
    centers, _ = io.load_locs(_out(locs_path, "_dbclusters.hdf5"))
    assert "group" in clustered.columns
    assert len(centers) == N_ORIGAMI
    assert "DBSCAN" in info[-1]["Generated by"]


def test_hdbscan_finds_the_origami(locs_path, monkeypatch):
    _picasso(monkeypatch, "hdbscan", locs_path, 30, 5)
    clustered, _ = io.load_locs(_out(locs_path, "_hdbscan.hdf5"))
    centers, _ = io.load_locs(_out(locs_path, "_hdbclusters.hdf5"))
    assert "group" in clustered.columns
    assert len(centers) == N_ORIGAMI


def test_smlm_cluster_finds_the_origami(locs_path, monkeypatch):
    _picasso(monkeypatch, "smlm-cluster", locs_path, 50, 10)
    clustered, _ = io.load_locs(_out(locs_path, "_clusters.hdf5"))
    centers, _ = io.load_locs(_out(locs_path, "_cluster_centers.hdf5"))
    assert "group" in clustered.columns
    assert len(centers) == N_ORIGAMI


def test_smlm_cluster_with_every_argument(locs_path, monkeypatch):
    _picasso(monkeypatch, "smlm-cluster", locs_path, 50, 10, "yes", 100)
    centers, _ = io.load_locs(_out(locs_path, "_cluster_centers.hdf5"))
    assert len(centers) == N_ORIGAMI


@pytest.mark.parametrize(
    "value, expected",
    [
        ("True", True),
        ("yes", True),
        ("1", True),
        ("False", False),
        ("no", False),
        ("0", False),
    ],
)
def test_smlm_cluster_reads_the_frame_analysis_switch(
    value, expected, locs_path, monkeypatch
):
    recorded = {}

    def cluster(locs, info=None, **params):
        recorded.update(params)
        raise SystemExit  # the arguments are all that is checked

    monkeypatch.setattr("picasso.clusterer.cluster", cluster)
    with pytest.raises(SystemExit):
        _picasso(monkeypatch, "smlm-cluster", locs_path, 50, 10, value, 100)
    assert recorded["frame_analysis"] is expected


def test_smlm_cluster_rejects_an_unclear_switch(
    locs_path, monkeypatch, capsys
):
    with pytest.raises(SystemExit):
        _picasso(monkeypatch, "smlm-cluster", locs_path, 50, 10, "maybe")
    assert "expected yes or no" in capsys.readouterr().err


@pytest.fixture
def dbscan_paths(locs_path, monkeypatch):
    """``(clustered localizations, cluster centers)`` written by DBSCAN."""
    _picasso(monkeypatch, "dbscan", locs_path, 50, 5)
    return _out(locs_path, "_dbscan.hdf5"), _out(locs_path, "_dbclusters.hdf5")


def test_cluster_filter_splits_by_a_cluster_property(
    dbscan_paths, monkeypatch
):
    clustered_path, centers_path = dbscan_paths
    centers, _ = io.load_locs(centers_path)
    threshold = float(np.median(centers["n_locs"]))
    _picasso(
        monkeypatch,
        "cluster-filter",
        clustered_path,
        "-c",
        centers_path,
        "-p",
        "n_locs",
        "--min-value",
        threshold,
        "--max-value",
        1e9,
    )
    inside, info = io.load_locs(_out(clustered_path, "_filter_in.hdf5"))
    outside, _ = io.load_locs(_out(clustered_path, "_filter_out.hdf5"))
    clustered, _ = io.load_locs(clustered_path)
    assert len(inside) + len(outside) == len(clustered)
    kept = centers["group"][centers["n_locs"] > threshold]
    assert set(inside["group"]) == set(kept)
    assert info[-1]["Parameter"] == "n_locs"


def test_cluster_filter_reports_an_unknown_property(
    dbscan_paths, monkeypatch, capsys
):
    clustered_path, centers_path = dbscan_paths
    _picasso(
        monkeypatch,
        "cluster-filter",
        clustered_path,
        "-c",
        centers_path,
        "-p",
        "no_such_column",
        "--min-value",
        0,
        "--max-value",
        1,
    )
    assert "no_such_column not found" in capsys.readouterr().out
    assert not os.path.exists(_out(clustered_path, "_filter_in.hdf5"))


def test_group_properties_saves_one_row_per_group(dbscan_paths, monkeypatch):
    clustered_path, _ = dbscan_paths
    _picasso(monkeypatch, "group-properties", clustered_path)
    with h5py.File(_out(clustered_path, "_groupprops.hdf5"), "r") as f:
        groups = f["groups"][...]
        n_locs = len(f["locs"])
    clustered, _ = io.load_locs(clustered_path)
    assert n_locs == len(clustered)
    assert len(groups) == clustered["group"].nunique()


# ---------------------------------------------------------------------------
# Drift correction
# ---------------------------------------------------------------------------


def test_undrift_rcc_writes_the_drift(locs, locs_path, monkeypatch):
    _picasso(monkeypatch, "undrift", locs_path, "-s", 200)
    undrifted, info = io.load_locs(_out(locs_path, "_undrift.hdf5"))
    drift = io.load_drift(_out(locs_path, "_drift.txt"))
    assert len(undrifted) == len(locs)
    assert len(drift) == info[0]["Frames"]
    assert info[-1]["Step"] == "Undrift"
    assert info[-1]["Segmentation"] == 200


def test_undrift_from_a_drift_file(
    locs, info, locs_path, tmp_path, monkeypatch
):
    n_frames = info[0]["Frames"]
    drift = pd.DataFrame(
        {"x": np.full(n_frames, 5.0), "y": np.full(n_frames, -3.0)}
    )
    drift_path = str(tmp_path / "drift.txt")
    io.save_drift(drift_path, drift)
    _picasso(monkeypatch, "undrift", locs_path, "-f", drift_path)
    undrifted, undrift_info = io.load_locs(_out(locs_path, "_undrift.hdf5"))
    assert np.allclose(undrifted["x"], locs["x"] - 5.0, atol=1e-3)
    assert np.allclose(undrifted["y"], locs["y"] + 3.0, atol=1e-3)
    assert undrift_info[-1]["Step"] == "Apply drift"
    # recorded by postprocess.apply_drift (io.load_drift keeps the path)
    assert undrift_info[-1]["Drift file"] == drift_path


def test_aim_writes_the_drift(locs, locs_path, monkeypatch):
    _picasso(monkeypatch, "aim", locs_path, "-s", 100)
    undrifted, info = io.load_locs(_out(locs_path, "_aim.hdf5"))
    drift = io.load_drift(_out(locs_path, "_aimdrift.txt"))
    assert len(undrifted) == len(locs)
    assert len(drift) == info[0]["Frames"]


def _fiducials(n_frames: int, drift_x: float) -> pd.DataFrame:
    """Four fiducials, on in every frame, that move by ``drift_x`` nm in
    x over the movie (with 3 nm localization noise)."""
    rng = np.random.default_rng(1)
    frames = np.tile(np.arange(n_frames), 4)
    centers = np.repeat(
        [[1000, 1000], [3000, 1200], [1500, 3000], [3000, 3000]],
        n_frames,
        axis=0,
    )
    n = len(frames)
    x = centers[:, 0] + drift_x * frames / n_frames + rng.normal(0, 3, n)
    y = centers[:, 1] + rng.normal(0, 3, n)
    return pd.DataFrame(
        {
            "frame": frames.astype("u4"),
            "x": x.astype("f4"),
            "y": y.astype("f4"),
            "photons": np.full(n, 5000, "f4"),
            "sx": np.full(n, 130, "f4"),
            "sy": np.full(n, 130, "f4"),
            "bg": np.full(n, 10, "f4"),
            "lpx": np.full(n, 3, "f4"),
            "lpy": np.full(n, 3, "f4"),
        }
    )


def test_undrift_fiducials_removes_a_linear_drift(info, tmp_path, monkeypatch):
    # the command runs RCC on segments of 2000 frames first, which needs
    # at least 4 of them
    n_frames = 8000
    info = [{**info[0], "Frames": n_frames}, *info[1:]]
    path = tmp_path / "fiducials.hdf5"
    io.save_locs(str(path), _fiducials(n_frames, drift_x=40.0), info)
    _picasso(monkeypatch, "undrift-fiducials", path)
    undrifted, undrift_info = io.load_locs(
        _out(path, "_undrift_fiducials.hdf5")
    )
    assert os.path.exists(_out(path, "_drift_fiducials.txt"))
    assert undrift_info[-1]["Number of picks"] == 4
    # the spread of a fiducial in x shrinks from ~12 nm to the noise
    near = (np.abs(undrifted["x"] - 1000) < 200) & (
        np.abs(undrifted["y"] - 1000) < 200
    )
    assert undrifted.loc[near, "x"].std() < 5


def test_undrift_fiducials_of_a_short_movie(info, tmp_path, monkeypatch):
    """Segments of 2000 frames do not fit 4 times into the 1000 frames:
    the RCC before finding the fiducials uses segments of 250."""
    path = tmp_path / "fiducials.hdf5"
    io.save_locs(str(path), _fiducials(info[0]["Frames"], 40.0), info)
    _picasso(monkeypatch, "undrift-fiducials", path)
    undrifted, undrift_info = io.load_locs(
        _out(path, "_undrift_fiducials.hdf5")
    )
    # the pre-RCC entry, then the one of the fiducials
    assert undrift_info[-2]["Step"] == "Undrift"
    assert undrift_info[-2]["Segmentation"] == 250
    assert undrift_info[-1]["Step"] == "Undrift from picked"
    near = (np.abs(undrifted["x"] - 1000) < 200) & (
        np.abs(undrifted["y"] - 1000) < 200
    )
    assert undrifted.loc[near, "x"].std() < 5


@pytest.mark.parametrize("segmentation", [400, 1000])
def test_undrift_with_too_few_segments_says_why(
    segmentation, locs_path, monkeypatch
):
    with pytest.raises(SystemExit, match="at most 250 frames"):
        _picasso(monkeypatch, "undrift", locs_path, "-s", segmentation)
    assert not os.path.exists(_out(locs_path, "_undrift.hdf5"))


# ---------------------------------------------------------------------------
# Spatial statistics
# ---------------------------------------------------------------------------


@pytest.fixture
def two_channels(locs, info, tmp_path):
    """Two channels: a copy of the localizations ("same", fully
    colocalized) and a copy shifted by 1 um ("far", not colocalized)."""
    paths = {}
    for name, shift in (("same", 0.0), ("far", 1000.0)):
        path = tmp_path / f"{name}.hdf5"
        io.save_locs(str(path), locs.assign(x=locs["x"] + shift), info)
        paths[name] = path
    return paths


def test_cbc_scores_the_first_file(locs_path, two_channels, monkeypatch):
    _picasso(
        monkeypatch,
        "cbc",
        locs_path,
        two_channels["same"],
        two_channels["far"],
        "-r",
        100,
        "-s",
        10,
    )
    scored, info = io.load_locs(_out(locs_path, "_cbc.hdf5"))
    assert scored["cbc_same"].median() > 0.9
    assert scored["cbc_far"].abs().max() == 0.0  # no neighbors: undefined
    # the entry postprocess.cbc returns, as saved by Picasso: Render
    assert info[-1]["Step"] == "CBC"
    assert info[-1]["CBC columns"] == ["cbc_same", "cbc_far"]
    assert "Scored channel" not in info[-1]
    assert not os.path.exists(_out(two_channels["same"], "_cbc.hdf5"))


def test_cbc_of_all_pairs_scores_every_file(
    locs_path, two_channels, monkeypatch
):
    _picasso(
        monkeypatch,
        "cbc",
        locs_path,
        two_channels["same"],
        "-a",
        "-n",
        "first",
        "second",
        "-u",
        "remove",
    )
    first, _ = io.load_locs(_out(locs_path, "_cbc.hdf5"))
    second, _ = io.load_locs(_out(two_channels["same"], "_cbc.hdf5"))
    assert "cbc_second" in first.columns
    assert "cbc_first" in second.columns


@pytest.mark.parametrize(
    "extra, message",
    [
        ([], "at least two localization files"),
        (["{same}", "-n", "only_one"], "1 names given for 2 files"),
        (["{same}", "-n", "a.b", "a_b"], "same CBC column"),
    ],
)
def test_cbc_rejects_bad_arguments(
    extra, message, locs_path, two_channels, monkeypatch
):
    extra = [e.format(same=two_channels["same"]) for e in extra]
    with pytest.raises(SystemExit, match=message):
        _picasso(monkeypatch, "cbc", locs_path, *extra)


def test_cbc_rejects_an_undefined_value_out_of_range(locs_path, monkeypatch):
    with pytest.raises(SystemExit):
        _picasso(monkeypatch, "cbc", locs_path, locs_path, "-u", "2")


def test_nnd_saves_tables_and_a_plot(locs_path, two_channels, monkeypatch):
    _picasso(
        monkeypatch,
        "nnd",
        locs_path,
        two_channels["far"],
        "-n",
        2,
        "-s",
        10,
    )
    for suffix in ("_nnd.csv", "_nnd_summary.csv", "_nnd.png"):
        assert os.path.getsize(_out(locs_path, suffix)) > 0
    summary = pd.read_csv(_out(locs_path, "_nnd_summary.csv"))
    assert len(summary) == 4  # every ordered pair of the two channels


def test_nnd_requires_files(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="No localization files"):
        _picasso(monkeypatch, "nnd", tmp_path / "missing*.hdf5")


@pytest.mark.parametrize("command", ["rdf", "ripley-h"])
def test_pair_statistic_saves_tables_and_a_plot(
    command, locs_path, monkeypatch
):
    _picasso(monkeypatch, command, locs_path, "-n", 2, "-s", 10)
    base = _out(locs_path, "_" + command.replace("-", "_"))
    curves = pd.read_csv(base + ".csv")
    assert len(curves) == 10
    assert os.path.getsize(base + "_regions.csv") > 0
    assert os.path.getsize(base + ".png") > 0


def test_cross_pair_statistic(locs_path, two_channels, monkeypatch):
    _picasso(
        monkeypatch,
        "rdf",
        locs_path,
        "--partner",
        two_channels["same"],
        "-n",
        2,
        "-s",
        10,
    )
    assert os.path.exists(_out(locs_path, "_rdf_cross.csv"))


def test_pair_statistic_requires_files(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="No localization files"):
        _picasso(monkeypatch, "rdf", tmp_path / "missing*.hdf5")


def test_decorrelation_saves_tables_and_a_plot(locs_path, monkeypatch, capsys):
    _picasso(monkeypatch, "decorrelation", locs_path, "-px", 8, 16)
    base = _out(locs_path, "_decorrelation")
    sizes = pd.read_csv(base + ".csv")
    assert list(sizes["pixel_size_nm"]) == [8, 16]
    assert len(pd.read_csv(base + "_curves.csv")) == 50
    assert os.path.getsize(base + ".png") > 0
    out = capsys.readouterr().out
    # linked into binding events first
    assert "binding events" in out and "per um^2 of sample" in out
    assert "WARNING" not in out
    # 32 nm pixels limit the resolution of the bundled data
    _picasso(monkeypatch, "decorrelation", locs_path, "-px", 32)
    out = capsys.readouterr().out
    assert "WARNING: the resolution is close to twice" in out


def test_decorrelation_rejects_bad_arguments(locs_path, monkeypatch):
    with pytest.raises(SystemExit, match="No pixel size"):
        _picasso(monkeypatch, "decorrelation", locs_path, "-px", 1e5)
    with pytest.raises(SystemExit, match="n_radii"):
        _picasso(
            monkeypatch, "decorrelation", locs_path, "-px", 8, "--n-radii", 3
        )


def test_dye_performance_of_groups_and_picks(tmp_path, monkeypatch, capsys):
    from tests.test_postprocess import _docking_sites

    sites = _docking_sites(60, 10_000, destroyed=0.3, seed=7)
    centers = [
        (1000.0 * (k % 10) + 500, 1000.0 * (k // 10) + 500) for k in range(60)
    ]
    for k, site in enumerate(sites):
        site["x"] += centers[k][0]
        site["y"] += centers[k][1]
        site["group"] = np.int32(k)
    locs = pd.concat(sites, ignore_index=True)
    info = [
        {"Frames": 10_000, "Pixelsize": 130.0, "Width": 100, "Height": 100}
    ]
    path = str(tmp_path / "sites.hdf5")
    io.save_locs(path, locs, info)
    _picasso(monkeypatch, "dye-performance", path)
    out = capsys.readouterr().out
    assert "(60 docking sites)" in out
    assert "SBR" in out and "localization drop" in out
    base = _out(path, "_dye_performance")
    summary = pd.read_csv(base + ".csv")
    assert summary["n_sites"][0] == 60
    assert summary["destroyed_sites_percent"][0] > 10
    assert summary["max_dark_time"][0] == 0
    table = pd.read_csv(base + "_sites.csv")
    assert list(table["site"]) == list(range(60))
    assert {"t_end_frames", "dark_time_frames", "r"} <= set(table.columns)
    assert os.path.getsize(base + ".png") > 0
    # the same docking sites as picks
    ungrouped = str(tmp_path / "ungrouped.hdf5")
    io.save_locs(ungrouped, locs.drop(columns="group"), info)
    picks_path = str(tmp_path / "picks.yaml")
    io.save_picks(picks_path, centers, "Circle", 100.0)
    _picasso(monkeypatch, "dye-performance", ungrouped, "-p", picks_path)
    picked = pd.read_csv(_out(ungrouped, "_dye_performance.csv"))
    for column in ("destroyed_sites_percent", "sbr_mean"):
        assert picked[column][0] == pytest.approx(summary[column][0])
    with pytest.raises(SystemExit, match="group"):
        _picasso(monkeypatch, "dye-performance", ungrouped)
    with pytest.raises(SystemExit, match="fraction"):
        _picasso(monkeypatch, "dye-performance", path, "--fraction", 0.7)


def test_knn_density_saves_tables_and_a_plot(locs_path, monkeypatch, capsys):
    _picasso(
        monkeypatch, "knn-density", locs_path, "-k", 3, "--k-min", 2, "-n", 2
    )
    base = _out(locs_path, "_knn_density")
    curves = pd.read_csv(base + ".csv")
    assert {"k1_per_nm", "k3_csr_per_nm"} <= set(curves.columns)
    densities = pd.read_csv(base + "_densities.csv")
    assert list(densities["estimate"]) == [
        "k=1",
        "k=2",
        "k=3",
        "pooled k=2-3",
        "molecules/area",
    ]
    assert densities["p_value"][:3].notna().all()
    assert os.path.getsize(base + ".png") > 0
    out = capsys.readouterr().out
    assert "does not contain molecules" in out  # localizations
    assert "pooled k=2-3" in out


def test_knn_density_in_picks_and_3d(locs_path, tmp_path, monkeypatch):
    locs, info = io.load_locs(str(locs_path))
    rng = np.random.default_rng(0)
    locs["z"] = rng.uniform(-100, 100, len(locs)).astype(np.float32)
    path = str(tmp_path / "locs_3d.hdf5")
    io.save_locs(path, locs, info)
    picks_path = str(tmp_path / "picks.yaml")
    center = [float(locs["x"].median()), float(locs["y"].median())]
    io.save_picks(picks_path, [center], "Circle", 2000.0)
    _picasso(
        monkeypatch,
        "knn-density",
        path,
        "-p",
        picks_path,
        "--3d",
        "--z-range",
        -100,
        100,
        "-n",
        0,
        "--r-min",
        5,
    )
    densities = pd.read_csv(_out(path, "_knn_density_densities.csv"))
    assert "density_per_um3" in densities.columns
    assert densities["p_value"].isna().all()


def test_knn_density_rejects_bad_arguments(locs_path, monkeypatch):
    with pytest.raises(SystemExit, match="k_min"):
        _picasso(monkeypatch, "knn-density", locs_path, "-k", 2, "--k-min", 3)
    with pytest.raises(SystemExit, match="No localization files"):
        _picasso(monkeypatch, "knn-density", "missing*.hdf5")


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def test_render_saves_a_png(locs_path, monkeypatch):
    import matplotlib.image

    _picasso(monkeypatch, "render", locs_path, "-px", 20, "-c", "magma")
    image = matplotlib.image.imread(_out(locs_path, ".png"))
    assert image.shape[:2] == (208, 208)  # 32 camera pixels of 130 nm
    # the colormap is remembered for the next render
    assert io.load_user_settings()["Render"]["Colormap"] == "magma"


@pytest.mark.parametrize("blur", ["none", "gaussian"])
def test_render_options(blur, locs_path, monkeypatch):
    _picasso(
        monkeypatch,
        "render",
        locs_path,
        "-b",
        blur,
        "--scaling",
        "no",
        "--vmax",
        1,
    )
    assert os.path.exists(_out(locs_path, ".png"))


def test_render_uses_the_colormap_of_the_settings(locs_path, monkeypatch):
    settings = io.load_user_settings()
    settings["Render"]["Colormap"] = "gray"
    io.save_user_settings(settings)
    _picasso(monkeypatch, "render", locs_path)
    import matplotlib.image

    image = matplotlib.image.imread(_out(locs_path, ".png"))
    assert np.allclose(image[..., 0], image[..., 1])  # gray


def test_render_a_folder(locs, info, tmp_path, monkeypatch):
    for name in ("a", "b"):
        io.save_locs(str(tmp_path / f"{name}.hdf5"), locs, info)
    _picasso(monkeypatch, "render", tmp_path)
    assert os.path.exists(tmp_path / "a.png")
    assert os.path.exists(tmp_path / "b.png")


# ---------------------------------------------------------------------------
# Unit conversion of files written before Picasso 1.0
# ---------------------------------------------------------------------------


def test_convert_units(tmp_path, monkeypatch, capsys):
    from tests.test_legacy import PS, _legacy_locs, _write_legacy

    old = _legacy_locs()
    path = _write_legacy(tmp_path / "old_locs.hdf5", old)
    current = tmp_path / "current.hdf5"
    current.write_text("")
    _picasso(monkeypatch, "convert-units", path, current)
    out = capsys.readouterr().out
    converted, _ = io.load_locs(str(tmp_path / "old_locs_nm.hdf5"))
    assert np.allclose(converted["x"], old["x"] * PS, rtol=1e-6)
    assert "Converted 1 of 2 files." in out
    assert f"{current}: skipped" in out


def test_pair_correlation_plots_the_function(locs_path, monkeypatch):
    import matplotlib.pyplot as plt

    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gca()))
    _picasso(monkeypatch, "pair-correlation", locs_path, "-b", 10, "-r", 200)
    (axes,) = shown
    (line,) = axes.get_lines()
    assert len(line.get_xdata()) == 20  # 200 nm in bins of 10 nm
    plt.close("all")


# ---------------------------------------------------------------------------
# Calibrations
# ---------------------------------------------------------------------------


def _save_movie(path, movie, **extra) -> str:
    """Save ``movie`` as a .raw movie with its .yaml."""
    info = {
        "Byte Order": "<",
        "Data Type": "uint16",
        "Frames": int(movie.shape[0]),
        "Height": int(movie.shape[1]),
        "Width": int(movie.shape[2]),
        **extra,
    }
    io.save_raw(str(path), np.asarray(movie).astype(np.uint16), [info])
    return str(path)


@pytest.fixture(scope="module")
def camera_maps():
    from tests.conftest import _make_scmos_maps

    return _make_scmos_maps(height=16, width=16, seed=3)


def test_camera_calibrate_and_validate(
    camera_maps, dark_movie_factory, tmp_path, monkeypatch, capsys
):
    from picasso import scmos

    dark = _save_movie(
        tmp_path / "dark.raw", dark_movie_factory(camera_maps, 5000, seed=4)
    )
    lights = [
        _save_movie(
            tmp_path / f"light{photons}.raw",
            dark_movie_factory(
                camera_maps, 500, photons=photons, seed=photons
            ),
        )
        for photons in (50, 200)
    ]
    _picasso(
        monkeypatch,
        "camera-calibrate",
        dark,
        "-l",
        lights[0],
        "-l",
        lights[1],
        "-p",
        1,
        "-p",
        4,
    )
    calibration_path = _out(dark, "_scmos_calib.hdf5")
    calibration = io.load_camera_calibration(calibration_path)
    assert calibration["Gain levels"] == 2
    assert np.median(calibration["gain"]) == pytest.approx(2.13, rel=0.1)
    assert os.path.exists(scmos.plot_path(calibration_path))
    assert "Use it with: picasso localize" in capsys.readouterr().out

    fresh = _save_movie(
        tmp_path / "fresh.raw",
        dark_movie_factory(camera_maps, scmos.VALIDATION_FRAMES, seed=5),
    )
    _picasso(monkeypatch, "camera-validate", calibration_path, fresh)
    assert "still describes this camera" in capsys.readouterr().out


def test_camera_calibrate_without_light_movies(
    camera_maps, dark_movie_factory, tmp_path, monkeypatch, capsys
):
    dark = _save_movie(
        tmp_path / "dark.raw", dark_movie_factory(camera_maps, 2000, seed=6)
    )
    output = str(tmp_path / "camera.hdf5")
    _picasso(monkeypatch, "camera-calibrate", dark, "-o", output)
    assert "no gain map" in capsys.readouterr().out
    assert io.load_camera_calibration(output).get("gain") is None


def test_camera_calibrate_needs_one_power_per_light_movie(
    camera_maps, dark_movie_factory, tmp_path, monkeypatch
):
    dark = _save_movie(
        tmp_path / "dark.raw", dark_movie_factory(camera_maps, 200, seed=7)
    )
    light = _save_movie(
        tmp_path / "light.raw",
        dark_movie_factory(camera_maps, 200, photons=50, seed=8),
    )
    with pytest.raises(ValueError, match="one per movie"):
        _picasso(
            monkeypatch,
            "camera-calibrate",
            dark,
            "-l",
            light,
            "-p",
            1,
            "-p",
            2,
        )


def test_camera_validate_flags_a_changed_camera(
    camera_maps, dark_movie_factory, tmp_path, monkeypatch, capsys
):
    from picasso import scmos

    dark = _save_movie(
        tmp_path / "dark.raw", dark_movie_factory(camera_maps, 5000, seed=9)
    )
    _picasso(monkeypatch, "camera-calibrate", dark)
    noisier = dict(camera_maps, variance=camera_maps["variance"] * 1.6)
    fresh = _save_movie(
        tmp_path / "fresh.raw",
        dark_movie_factory(noisier, scmos.VALIDATION_FRAMES, seed=10),
    )
    _picasso(
        monkeypatch,
        "camera-validate",
        _out(dark, "_scmos_calib.hdf5"),
        fresh,
    )
    assert "looks noisier" in capsys.readouterr().out


def test_spline_calibrate(tmp_path, monkeypatch, capsys):
    from picasso import spline
    from tests.test_spline import _synthetic_bead_movie

    movie, _, _ = _synthetic_bead_movie()
    path = _save_movie(tmp_path / "beads.raw", movie)
    _picasso(
        monkeypatch,
        "spline-calibrate",
        path,
        "-s",
        20,
        "-g",
        2000,
        "-b",
        7,
        "-px",
        130,
    )
    calibration_path = _out(path, "_spline_calib.hdf5")
    calibration = io.load_any_calibration(calibration_path)
    assert spline.n_beads_used(calibration) == 3
    out = capsys.readouterr().out
    assert "Camera pixel size: 130 nm" in out
    assert f"saved to {calibration_path}" in out


def test_spline_calibrate_of_two_channels(tmp_path, monkeypatch):
    from tests.test_spline import _synthetic_bead_movie

    beads = [(12, 14), (30, 28), (16, 33), (36, 12)]
    paths = []
    for channel, shift in enumerate((0.0, 1.5)):
        movie, _, _ = _synthetic_bead_movie(
            bead_xy=[(x + shift, y) for x, y in beads]
        )
        paths.append(_save_movie(tmp_path / f"channel{channel}.raw", movie))
    output = str(tmp_path / "two_channels.hdf5")
    _picasso(
        monkeypatch,
        "spline-calibrate",
        *paths,
        "-s",
        20,
        "-g",
        2000,
        "-b",
        7,
        "-px",
        130,
        "-rm",
        "translation",
        "-o",
        output,
    )
    assert os.path.exists(output)


def test_spline_calibrate_rejects_a_bad_split_fov(tmp_path, monkeypatch):
    from tests.test_spline import _synthetic_bead_movie

    movie, _, _ = _synthetic_bead_movie()
    path = _save_movie(tmp_path / "beads.raw", movie)
    with pytest.raises(ValueError, match="4 ints"):
        _picasso(
            monkeypatch,
            "spline-calibrate",
            path,
            "-s",
            20,
            "-px",
            130,
            "-sf",
            "0,0,48;0,24,48,48",
        )


def test_lateral_calibrate(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    from picasso import lib
    from tests.test_localize import (
        _affine_bead_grid,
        _affine_bead_image,
    )

    monkeypatch.setattr(plt, "show", lambda: None)
    beads = _affine_bead_grid()
    reference = _save_movie(tmp_path / "ref.raw", _affine_bead_image(beads))
    target = _save_movie(
        tmp_path / "target.raw", _affine_bead_image(beads + [2.0, -1.0])
    )
    output = str(tmp_path / "lateral.yaml")
    plot = str(tmp_path / "lateral.png")
    _picasso(
        monkeypatch,
        "lateral-calibrate",
        reference,
        target,
        "-t",
        "chromatic",
        "-m",
        "translation",
        "-g",
        1000,
        "-px",
        130,
        "-o",
        output,
        "-p",
        plot,
    )
    (entry,) = lib.lateral_transforms(io.load_any_calibration(output))
    assert entry["Type"] == "chromatic"
    # the target is shifted by (2, -1) camera pixels
    shift = transforms.from_dict(entry["Transform"]).apply([[0.0, 0.0]])[0]
    assert shift == pytest.approx([-2.0 * 130, 1.0 * 130], abs=5)
    assert os.path.getsize(plot) > 0
    plt.close("all")


def test_lateral_calibrate_needs_an_output(tmp_path, monkeypatch):
    from tests.test_localize import _affine_bead_grid, _affine_bead_image

    movie = _save_movie(
        tmp_path / "ref.raw", _affine_bead_image(_affine_bead_grid())
    )
    with pytest.raises(Exception, match="Pass --calibration"):
        _picasso(monkeypatch, "lateral-calibrate", movie, movie, "-px", 130)


def test_lateral_matrix(tmp_path, monkeypatch):
    """A matrix from another program (MATLAB row layout, 1-based pixels,
    camera pixels) is converted and appended to an existing calibration."""
    from picasso import lib

    calibration = str(tmp_path / "lateral.yaml")
    _picasso(monkeypatch, "lateral-matrix", "1 0 4; 0 1 0", "-o", calibration)
    matrix_file = tmp_path / "matrix.txt"
    matrix_file.write_text("1 0 0\n0 1 0\n0.5 -0.25 1\n")
    _picasso(
        monkeypatch,
        "lateral-matrix",
        str(matrix_file),
        "-t",
        "astigmatism",
        "-u",
        "px",
        "-l",
        "row",
        "--first-pixel-center",
        1,
        "-px",
        100,
        "-c",
        calibration,
    )
    chromatic, astigmatism = lib.lateral_transforms(
        io.load_any_calibration(calibration)
    )
    assert chromatic["Type"] == "chromatic"
    assert chromatic["Transform"]["matrix"][0][2] == pytest.approx(4.0)
    assert astigmatism["Type"] == "astigmatism"
    shift = transforms.from_dict(astigmatism["Transform"]).apply([[0, 0]])[0]
    assert shift == pytest.approx([50.0, -25.0])


def test_lateral_matrix_needs_an_output(monkeypatch):
    with pytest.raises(Exception, match="Pass --calibration"):
        _picasso(monkeypatch, "lateral-matrix", "1 0 0; 0 1 0")


# ---------------------------------------------------------------------------
# picasso plugins
# ---------------------------------------------------------------------------


GOOD_PLUGIN = """
def _run(args):
    print(f"demo got {args.value}")


def register_cli(subparsers):
    parser = subparsers.add_parser("demo-cmd")
    parser.add_argument("value")
    parser.set_defaults(func=_run)
"""


@pytest.fixture
def plugins_dir(tmp_path, monkeypatch):
    """An empty plugins folder in ``tmp_path``."""
    from picasso import plugins

    directory = tmp_path / "plugins"
    directory.mkdir()
    monkeypatch.setattr(io, "plugins_directory", lambda: str(directory))
    plugins.clear_module_cache()
    yield directory
    plugins.clear_module_cache()


def _plugin_file(directory, name: str, source: str, enabled: bool = False):
    from picasso import plugins

    (directory / name).write_text(source)
    if enabled:
        plugins.set_enabled(plugins.load_state(), name, True)


def _enabled(name: str) -> bool:
    from picasso import plugins

    return plugins.is_enabled(plugins.load_state(), name)


def test_plugins_path_and_usage(plugins_dir, monkeypatch, capsys):
    _picasso(monkeypatch, "plugins", "path")
    assert capsys.readouterr().out.strip() == str(plugins_dir)
    _picasso(monkeypatch, "plugins")
    assert "Usage: picasso plugins" in capsys.readouterr().out


def test_plugins_list_of_an_empty_folder(plugins_dir, monkeypatch, capsys):
    _picasso(monkeypatch, "plugins", "list")
    assert "No plugin files in" in capsys.readouterr().out


def test_plugins_list_describes_each_file(plugins_dir, monkeypatch, capsys):
    _plugin_file(plugins_dir, "good.py", GOOD_PLUGIN, enabled=True)
    _plugin_file(
        plugins_dir, "broken.py", "raise RuntimeError('boom')\n", True
    )
    _plugin_file(plugins_dir, "off.py", GOOD_PLUGIN)
    _picasso(monkeypatch, "plugins", "list")
    out = capsys.readouterr().out
    assert "[x] good.py  (local file)" in out
    assert "commands: demo-cmd" in out
    assert "[ ] off.py" in out
    assert "1 file(s) not enabled" in out
    assert "[x] broken.py" in out
    assert "failed to load" in out and "boom" in out


def test_plugin_command_runs_its_handler(plugins_dir, monkeypatch, capsys):
    _plugin_file(plugins_dir, "good.py", GOOD_PLUGIN, enabled=True)
    _picasso(monkeypatch, "demo-cmd", "hello")
    assert "demo got hello" in capsys.readouterr().out


def test_plugin_command_without_a_handler(plugins_dir, monkeypatch, capsys):
    source = GOOD_PLUGIN.replace("    parser.set_defaults(func=_run)\n", "")
    _plugin_file(plugins_dir, "lazy.py", source, enabled=True)
    _picasso(monkeypatch, "demo-cmd", "hello")
    assert "does not name a handler" in capsys.readouterr().out


@pytest.mark.parametrize(
    "answer, enabled", [("y", True), ("n", False), (EOFError, False)]
)
def test_plugins_enable_asks_first(
    answer, enabled, plugins_dir, monkeypatch, capsys
):
    def ask(prompt):
        if answer is EOFError:
            raise EOFError
        return answer

    monkeypatch.setattr("builtins.input", ask)
    _plugin_file(plugins_dir, "good.py", GOOD_PLUGIN)
    _picasso(monkeypatch, "plugins", "enable", "good.py")
    assert _enabled("good.py") is enabled
    assert "full access to your computer" in capsys.readouterr().out


def test_plugins_enable_and_disable_with_yes(plugins_dir, monkeypatch):
    def ask(prompt):
        raise AssertionError("--yes must not ask")

    monkeypatch.setattr("builtins.input", ask)
    _plugin_file(plugins_dir, "good.py", GOOD_PLUGIN)
    _picasso(monkeypatch, "plugins", "enable", "good.py", "--yes")
    assert _enabled("good.py")
    _picasso(monkeypatch, "plugins", "disable", "good.py")
    assert not _enabled("good.py")


@pytest.mark.parametrize(
    "name, message",
    [
        ("../evil.py", "Not a plugin file name"),
        ("missing.py", "No such plugin"),
    ],
)
def test_plugins_enable_rejects_bad_files(
    name, message, plugins_dir, monkeypatch, capsys
):
    _picasso(monkeypatch, "plugins", "enable", name, "--yes")
    assert message in capsys.readouterr().out


@pytest.fixture
def registry(plugins_dir, monkeypatch):
    """A fake online registry with one plugin, ``demo``; returns the
    manifest entries, which a test may change."""
    import hashlib
    import json

    from picasso import plugins

    source = GOOD_PLUGIN.encode()
    entries = [
        {
            "id": "demo",
            "file": "plugins/demo.py",
            "version": "1.2.0",
            "display_name": "Demo",
            "sha256": hashlib.sha256(source).hexdigest(),
        }
    ]

    def get(url):
        if url == plugins.MANIFEST_URL:
            return json.dumps({"plugins": entries}).encode()
        if url == f"{plugins.RAW_BASE}/plugins/demo.py":
            return source
        raise AssertionError(f"unexpected download: {url}")

    monkeypatch.setattr(plugins, "_get", get)
    return entries


def test_plugins_install_and_uninstall(
    registry, plugins_dir, monkeypatch, capsys
):
    _picasso(monkeypatch, "plugins", "install", "demo", "--yes")
    assert "Installed and enabled 'demo'" in capsys.readouterr().out
    assert (plugins_dir / "demo.py").read_text() == GOOD_PLUGIN
    assert _enabled("demo.py")

    _picasso(monkeypatch, "plugins", "list")
    assert "(registry: demo 1.2.0)" in capsys.readouterr().out

    _picasso(monkeypatch, "plugins", "uninstall", "demo")
    assert "Uninstalled 'demo'" in capsys.readouterr().out
    assert not (plugins_dir / "demo.py").exists()


def test_plugins_install_can_be_declined(registry, plugins_dir, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    _picasso(monkeypatch, "plugins", "install", "demo")
    assert not (plugins_dir / "demo.py").exists()


@pytest.mark.parametrize(
    "change, plugin_id, message",
    [
        ({}, "other", "No plugin with id 'other' in the registry"),
        ({"min_picasso_version": "99.0"}, "demo", "requires Picasso 99.0"),
        ({"sha256": "0" * 64}, "demo", "Install failed: Integrity check"),
    ],
)
def test_plugins_install_reports_problems(
    change, plugin_id, message, registry, plugins_dir, monkeypatch, capsys
):
    registry[0].update(change)
    _picasso(monkeypatch, "plugins", "install", plugin_id, "--yes")
    assert message in capsys.readouterr().out
    assert not (plugins_dir / "demo.py").exists()


def test_plugins_install_without_the_registry(
    plugins_dir, monkeypatch, capsys
):
    from picasso import plugins

    def get(url):
        raise OSError("offline")

    monkeypatch.setattr(plugins, "_get", get)
    _picasso(monkeypatch, "plugins", "install", "demo", "--yes")
    assert "Could not reach the online plugin registry: offline" in (
        capsys.readouterr().out
    )


def test_plugins_uninstall_of_an_unknown_plugin(
    plugins_dir, monkeypatch, capsys
):
    _picasso(monkeypatch, "plugins", "uninstall", "demo")
    assert "'demo' is not installed from the registry" in (
        capsys.readouterr().out
    )


# ---------------------------------------------------------------------------
# SPINNA batch analysis
# ---------------------------------------------------------------------------


def _save_points(path, xyz) -> str:
    """Save points (nm), ``(n, 2)`` or ``(n, 3)``, as a localization
    file."""
    n = len(xyz)
    locs = pd.DataFrame(
        {
            "frame": np.zeros(n, "u4"),
            "x": xyz[:, 0].astype("f4"),
            "y": xyz[:, 1].astype("f4"),
            "lpx": np.full(n, 2, "f4"),
            "lpy": np.full(n, 2, "f4"),
        }
    )
    if xyz.shape[1] == 3:
        locs["z"] = xyz[:, 2].astype("f4")
    io.save_locs(
        str(path),
        locs,
        [{"Frames": 1, "Width": 40, "Height": 40, "Pixelsize": 130}],
    )
    return str(path)


@pytest.fixture
def spinna_row(tmp_path):
    """A row of a SPINNA parameters file: monomers and dimers of one
    target in 25 um^2; returns the row as a dict."""
    from picasso.spinna import Structure, StructureMixer

    monomer = Structure("Monomer")
    monomer.define_coordinates("A", [0], [0], [0])
    dimer = Structure("Dimer")
    dimer.define_coordinates("A", [-10, 10], [0, 0], [0, 0])
    structures = str(tmp_path / "structures.yaml")
    io.save_info(structures, [monomer.get_info(), dimer.get_info()])
    mixer = StructureMixer(
        structures=[monomer, dimer],
        label_unc={"A": 5.0},
        le={"A": 1.0},
        width=5000.0,
        height=5000.0,
    )
    xy = np.asarray(mixer.run_simulation([300, 300])["A"])
    return {
        "structures_filename": structures,
        "exp_data_A": _save_points(tmp_path / "A.hdf5", xy),
        "le_A": 100,
        "label_unc_A": 5,
        "area": 25.0,
        "granularity": 5,
        "sim_repeats": 1,
        "save_filename": "run",
        "NND_bin": 4,
        "NND_maxdist": 200,
        "fitting_mode": "brute-force",
    }


def _spinna(monkeypatch, tmp_path, *rows) -> str:
    """Run ``picasso spinna`` on ``rows``; returns the results folder."""
    path = tmp_path / "params.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    _picasso(monkeypatch, "spinna", "-p", path, "-a")
    return str(tmp_path / "params__fitting_results")


def test_spinna_batch(spinna_row, tmp_path, monkeypatch):
    results = _spinna(monkeypatch, tmp_path, spinna_row)
    summary = pd.read_csv(os.path.join(results, "summary_results.csv"))
    assert len(summary) == 1
    (row,) = summary.to_dict("records")
    assert row["Fitted structures names"] == "['Monomer', 'Dimer']"
    assert row["File location of experimental data"] == str(
        [spinna_row["exp_data_A"]]
    )
    assert row["Area (um^2)"] == 25.0
    assert row["Rotation mode"] == "2D"
    for name in (
        "run_fit_summary.txt",
        "run_fit_scores.csv",
        "run_NND_A_A.png",
    ):
        assert os.path.exists(os.path.join(results, name))


def test_spinna_batch_finds_relative_paths_next_to_the_csv(
    spinna_row, tmp_path, monkeypatch
):
    """Input paths relative to the parameters file are found from any
    working directory."""
    spinna_row["structures_filename"] = "structures.yaml"
    spinna_row["exp_data_A"] = "A.hdf5"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    results = _spinna(monkeypatch, tmp_path, spinna_row)
    (row,) = pd.read_csv(os.path.join(results, "summary_results.csv")).to_dict(
        "records"
    )
    assert row["File location of experimental data"] == str(
        [str(tmp_path / "A.hdf5")]
    )


def test_spinna_batch_reads_nn_plotted_from_a_column_with_gaps():
    """A column with an empty cell is read as floats."""
    from picasso.spinna import _spinna_row_nn_plotted

    assert _spinna_row_nn_plotted(pd.Series({"nn_plotted": 3.0})) == 3
    assert _spinna_row_nn_plotted(pd.Series({"nn_plotted": np.int64(2)})) == 2
    assert _spinna_row_nn_plotted(pd.Series({"nn_plotted": np.nan})) == 4
    assert _spinna_row_nn_plotted(pd.Series({"nn_plotted": 2.5})) == 4
    assert _spinna_row_nn_plotted(pd.Series({"a": 1})) == 4


def test_spinna_batch_keeps_earlier_results(spinna_row, tmp_path, monkeypatch):
    first = _spinna(monkeypatch, tmp_path, spinna_row)
    _spinna(monkeypatch, tmp_path, spinna_row)
    assert os.path.exists(first)
    assert os.path.exists(first + "_1")


def test_spinna_batch_with_a_mask(spinna_row, tmp_path, monkeypatch):
    del spinna_row["area"]
    spinna_row["exp_data_A"] = os.path.abspath("tests/data/testdata_mols.hdf5")
    spinna_row["mask_filename_A"] = os.path.abspath(
        "tests/data/testdata_mask_spinna.npy"
    )
    spinna_row["le_A"] = 50
    spinna_row["granularity"] = 3
    results = _spinna(monkeypatch, tmp_path, spinna_row)
    (row,) = pd.read_csv(os.path.join(results, "summary_results.csv")).to_dict(
        "records"
    )
    assert "testdata_mask_spinna.npy" in row["File location of masks"]


def test_spinna_batch_area_from_the_metadata(
    spinna_row, tmp_path, monkeypatch
):
    del spinna_row["area"]
    locs, info = io.load_locs(spinna_row["exp_data_A"])
    io.save_locs(
        spinna_row["exp_data_A"], locs, info + [{"Area (um^2)": 25.0}]
    )
    results = _spinna(monkeypatch, tmp_path, spinna_row)
    (row,) = pd.read_csv(os.path.join(results, "summary_results.csv")).to_dict(
        "records"
    )
    assert row["Area (um^2)"] == 25.0


@pytest.mark.parametrize("bootstrap", [False, True])
def test_spinna_batch_fits_the_labeling_efficiency(
    bootstrap, tmp_path, monkeypatch
):
    """Half of A and half of B form heterodimers 10 nm apart, so both
    labeling efficiencies are 50%; with bootstrapping, they are given
    with their uncertainty."""
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 5000, (400, 2))
    b = np.vstack([a[:200] + [10, 0], rng.uniform(0, 5000, (200, 2))])
    row = {
        "exp_data_A": _save_points(tmp_path / "A.hdf5", a),
        "exp_data_B": _save_points(tmp_path / "B.hdf5", b),
        "label_unc_A": "5",
        "label_unc_B": "5",
        "le_fitting": 1,
        "distances": "10",
        "area": 25.0,
        "granularity": 3,
        "sim_repeats": 1,
        "save_filename": "le",
        "NND_bin": 4,
        "NND_maxdist": 200,
    }
    if bootstrap:
        path = tmp_path / "params.csv"
        pd.DataFrame([row]).to_csv(path, index=False)
        _picasso(monkeypatch, "spinna", "-p", path, "-a", "-b")
        results = str(tmp_path / "params__fitting_results")
    else:
        results = _spinna(monkeypatch, tmp_path, row)
    (summary,) = pd.read_csv(
        os.path.join(results, "summary_results.csv")
    ).to_dict("records")
    for target in "AB":
        fitted = str(summary[f"Fitted labeling efficiency (%) for {target}"])
        mean, *std = fitted.split(" +/- ")
        assert float(mean) == pytest.approx(50, abs=15)
        assert len(std) == bootstrap
        if bootstrap:
            assert float(std[0]) >= 0
    assert os.path.exists(os.path.join(results, "le_NND_A_B.png"))


def test_spinna_batch_in_3d(spinna_row, tmp_path, monkeypatch):
    del spinna_row["area"]
    rng = np.random.default_rng(2)
    xyz = rng.uniform([0, 0, -200], [5000, 5000, 200], (600, 3))
    spinna_row["exp_data_A"] = _save_points(tmp_path / "A3d.hdf5", xyz)
    spinna_row["volume"] = 10.0  # um^3: 25 um^2 times 400 nm
    spinna_row["z_range"] = 400
    spinna_row["rotation_mode"] = "3D"
    results = _spinna(monkeypatch, tmp_path, spinna_row)
    (row,) = pd.read_csv(os.path.join(results, "summary_results.csv")).to_dict(
        "records"
    )
    assert row["Dimensionality"] == "3D"
    assert row["Rotation mode"] == "3D"


def test_spinna_batch_3d_needs_a_z_range(spinna_row, tmp_path, monkeypatch):
    del spinna_row["area"]
    rng = np.random.default_rng(2)
    xyz = rng.uniform([0, 0, -200], [5000, 5000, 200], (100, 3))
    spinna_row["exp_data_A"] = _save_points(tmp_path / "A3d.hdf5", xyz)
    spinna_row["volume"] = 10.0
    with pytest.raises(ValueError, match="specify z_range"):
        _spinna(monkeypatch, tmp_path, spinna_row)


def test_spinna_batch_of_two_targets_with_bootstrap(tmp_path, monkeypatch):
    from picasso.spinna import Structure

    structures = []
    for title, targets in (("MonA", "A"), ("MonB", "B"), ("Het", "AB")):
        structure = Structure(title)
        for k, target in enumerate(targets):
            structure.define_coordinates(target, [10.0 * k], [0], [0])
        structures.append(structure)
    structures_path = str(tmp_path / "structures.yaml")
    io.save_info(structures_path, [_.get_info() for _ in structures])
    rng = np.random.default_rng(3)
    a = rng.uniform(0, 5000, (300, 2))
    b = np.vstack([a[:150] + [10, 0], rng.uniform(0, 5000, (150, 2))])
    row = {
        "structures_filename": structures_path,
        "exp_data_A": _save_points(tmp_path / "A.hdf5", a),
        "exp_data_B": _save_points(tmp_path / "B.hdf5", b),
        "le_A": 100,
        "le_B": 100,
        "label_unc_A": 5,
        "label_unc_B": 5,
        "area": 25.0,
        "granularity": 3,
        "sim_repeats": 1,
        "save_filename": "two",
        "NND_bin": 4,
        "NND_maxdist": 200,
        "fitting_mode": "brute-force",
    }
    path = tmp_path / "params.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    _picasso(monkeypatch, "spinna", "-p", path, "-a", "-b")
    results = str(tmp_path / "params__fitting_results")
    (summary,) = pd.read_csv(
        os.path.join(results, "summary_results.csv")
    ).to_dict("records")
    assert "+/-" in summary["Fitted proportions of structures"]
    assert "Het:" in summary["Relative proportions of A in"]


def test_spinna_batch_without_rotations(
    spinna_row, tmp_path, monkeypatch, caplog
):
    from picasso import spinna

    modes = []

    class RecordingMixer(spinna.StructureMixer):
        def __init__(self, *args, **kwargs):
            modes.append(kwargs["random_rot_mode"])
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(spinna, "StructureMixer", RecordingMixer)
    spinna_row["rotation_mode"] = "None"
    with caplog.at_level(logging.WARNING, logger="picasso.spinna"):
        results = _spinna(monkeypatch, tmp_path, spinna_row)
    assert "Invalid rotation_mode" not in caplog.text
    assert modes == [None]
    (row,) = pd.read_csv(
        os.path.join(results, "summary_results.csv"), keep_default_na=False
    ).to_dict("records")
    assert row["Rotation mode"] == "None"


@pytest.mark.parametrize(
    "value, message", [("", False), ("4D", True)], ids=["empty", "invalid"]
)
def test_spinna_batch_default_rotations(
    value, message, spinna_row, tmp_path, monkeypatch, caplog
):
    spinna_row["rotation_mode"] = value
    with caplog.at_level(logging.WARNING, logger="picasso.spinna"):
        results = _spinna(monkeypatch, tmp_path, spinna_row)
    assert ("Invalid rotation_mode '4D'" in caplog.text) is message
    (row,) = pd.read_csv(os.path.join(results, "summary_results.csv")).to_dict(
        "records"
    )
    assert row["Rotation mode"] == "2D"


@pytest.mark.parametrize(
    "missing, message",
    [
        ("granularity", "Column granularity not found"),
        ("le_A", "Column le_A not found"),
        ("structures_filename", "structures_filename is required"),
    ],
)
def test_spinna_batch_reports_missing_columns(
    missing, message, spinna_row, tmp_path, monkeypatch
):
    del spinna_row[missing]
    with pytest.raises(ValueError, match=message):
        _spinna(monkeypatch, tmp_path, spinna_row)


def test_spinna_batch_needs_a_csv(monkeypatch):
    with pytest.raises(TypeError, match="must end with .csv"):
        _picasso(monkeypatch, "spinna", "-p", "params.txt")


def test_spinna_columns_prints_the_reference(monkeypatch, capsys):
    _picasso(monkeypatch, "spinna", "--columns")
    assert '"exp_data_TARGET"' in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Localize
# ---------------------------------------------------------------------------


def test_a_failed_drift_correction_does_not_stop_localize(
    tmp_path, monkeypatch, capsys
):
    """Each movie is saved before it is undrifted, so a movie that cannot
    be undrifted (e.g., too few frames) keeps its localizations and the
    next movie is still localized."""
    import shutil

    data = os.path.join(os.path.dirname(__file__), "data")
    for name in ("a", "b"):
        for ext in (".raw", ".yaml"):
            shutil.copy(
                os.path.join(data, "testdata" + ext),
                tmp_path / (name + ext),
            )

    def undrift(path, *args, **kwargs):
        raise SystemExit(f"{path}: too few frames to undrift")

    monkeypatch.setattr(cli, "_undrift_rcc", undrift)

    _picasso(
        monkeypatch, "localize", tmp_path / "*.raw", "-d", 100, "-px", 160
    )

    assert (tmp_path / "a_locs.hdf5").exists()
    assert (tmp_path / "b_locs.hdf5").exists()
    assert capsys.readouterr().out.count("Drift correction failed") == 2


def _copy_testdata(tmp_path) -> str:
    """The bundled test movie copied into ``tmp_path``."""
    import shutil

    data = os.path.join(os.path.dirname(__file__), "data")
    for ext in (".raw", ".yaml"):
        shutil.copy(
            os.path.join(data, "testdata" + ext), tmp_path / ("movie" + ext)
        )
    return str(tmp_path / "movie.raw")


def test_localize_sums_the_scan_frames_of_a_ptu_file(tmp_path, monkeypatch):
    from tests.test_io_ptu import _install_fake_ptufile, _spot_scan

    _install_fake_ptufile(monkeypatch, _spot_scan())
    movie = tmp_path / "scan.ptu"
    movie.write_bytes(b"")  # read by the fake ptufile
    _picasso(
        monkeypatch,
        "localize",
        movie,
        "--frame-sum-window",
        4,
        "-g",
        20,
        "-a",
        "lq",
        "-d",
        0,
    )
    locs, info = io.load_locs(_out(str(movie), "_locs.hdf5"))
    assert len(locs) == 2  # one spot in each of the two sums of 4
    assert info[0]["Frame Sum Window"] == 4
    assert info[0]["Frame Sum Stride"] == 4
    assert info[0]["Photon Counting"] is True


def test_localize_writes_one_file_per_microtime_gate(tmp_path, monkeypatch):
    from tests.test_io_ptu import _install_fake_ptufile, _spot_scan

    # 8 microtime bins of 0.04 ns, split into two gates of 4 bins
    _install_fake_ptufile(monkeypatch, _spot_scan())
    movie = tmp_path / "scan.ptu"
    movie.write_bytes(b"")  # read by the fake ptufile
    _picasso(
        monkeypatch,
        "localize",
        movie,
        "--frame-sum-window",
        4,
        "--microtime-gate",
        0,
        0.16,
        "--microtime-gate",
        0.16,
        0.32,
        "-g",
        8,
        "-a",
        "lq",
        "-d",
        0,
    )
    for gate, (start, end) in enumerate([(0.0, 0.16), (0.16, 0.32)], 1):
        out = tmp_path / f"scan_Detector_1_gate_{gate}_locs.hdf5"
        locs, info = io.load_locs(str(out))
        # the spot at (12.6, 11.3) px, in each of the two sums of 4
        near = (abs(locs["x"] / 130 - 12.6) < 1) & (
            abs(locs["y"] / 130 - 11.3) < 1
        )
        assert set(locs["frame"][near]) == {0, 1}
        assert info[0]["Channel"] == f"Detector 1 gate {gate}"
        assert info[0]["Microtime Gate (ns)"] == [start, end]
    assert not (tmp_path / "scan_locs.hdf5").exists()


@pytest.mark.parametrize(
    "option",
    [
        ["--frame-sum-window", 2],
        ["--frame-sum-stride", 2],
        ["--microtime-gate", 0, 10],
    ],
)
def test_localize_refuses_to_sum_camera_frames(tmp_path, monkeypatch, option):
    movie = _copy_testdata(tmp_path)
    with pytest.raises(SystemExit, match="photon-counting movies"):
        _picasso(monkeypatch, "localize", movie, *option, "-px", 160)
    assert not os.path.exists(_out(movie, "_locs.hdf5"))


def test_localize_multi_emitter(tmp_path, monkeypatch):
    movie = _copy_testdata(tmp_path)
    _picasso(
        monkeypatch,
        "localize",
        movie,
        "--multi-emitter",
        "--psf-sigma",
        131,
        "--snr-threshold",
        8,
        "-px",
        160,
        "-d",
        0,
    )
    locs, info = io.load_locs(_out(movie, "_locs.hdf5"))
    assert len(locs)
    assert {"significance", "n_emitters"} <= set(locs.columns)
    entry = next(e for e in info if e.get("Step") == "Fit multi-emitter")
    assert entry["PSF Sigma (nm)"] == pytest.approx(131.0)
    assert entry["SNR Threshold"] == 8.0
    assert entry["Pixelsize"] == 160


def test_localize_3d_takes_the_magnification_factor(tmp_path, monkeypatch):
    """--magnification-factor overrides the calibration's own (0.79): z
    scales with it, and the metadata records it."""
    from tests.conftest import CALIB_3D

    movie = _copy_testdata(tmp_path)
    calibration = str(tmp_path / "3d_calib.yaml")
    io.save_calibration(calibration, dict(CALIB_3D))
    z = {}
    for factor in (0.79, 0.5):
        _picasso(
            monkeypatch,
            "localize",
            movie,
            "-a",
            "lq-3d",
            "-zc",
            calibration,
            "-mf",
            factor,
            "-px",
            160,
            "-d",
            0,
            "--suffix",
            f"_{factor}",
        )
        locs, info = io.load_locs(_out(movie, f"_{factor}_locs.hdf5"))
        entry = next(e for e in info if e.get("Step") == "Fit 3D")
        assert entry["Magnification factor"] == factor
        z[factor] = locs["z"].to_numpy()
    np.testing.assert_allclose(z[0.5], z[0.79] * 0.5 / 0.79, rtol=1e-5)


def test_localize_multi_emitter_elliptical_gives_z(tmp_path, monkeypatch):
    from tests.conftest import CALIB_3D

    movie = _copy_testdata(tmp_path)
    calibration = str(tmp_path / "3d_calib.yaml")
    io.save_calibration(calibration, dict(CALIB_3D))
    _picasso(
        monkeypatch,
        "localize",
        movie,
        "--multi-emitter",
        "--psf-model",
        "elliptical",
        "--psf-sigma",
        131,
        "-zc",
        calibration,
        "-mf",
        0.6,
        "-px",
        160,
        "-d",
        0,
    )
    locs, info = io.load_locs(_out(movie, "_locs.hdf5"))
    assert len(locs)
    assert {"z", "lpz"} <= set(locs.columns)
    # a sigma in x and one in y per emitter
    assert (locs["sx"] != locs["sy"]).any()
    entry = next(e for e in info if e.get("Step") == "Fit multi-emitter")
    assert entry["PSF Model"] == "elliptical"
    z_entry = next(e for e in info if e.get("Step") == "Fit 3D")
    assert z_entry["Magnification factor"] == 0.6
    assert z_entry["Calibration path"] == calibration
    assert z_entry["Z fit method"] == "gaussmle"


def _phasor_calibration(path, box=7, pixelsize=160.0):
    """A linear astigmatic phasor calibration (see
    ``zfit.calibrate_z_phasor``), saved to ``path``."""
    io.save_calibration(
        path,
        {
            "Phasor X coefficients": [0.0, 2e-4, 0.5],
            "Phasor Y coefficients": [0.0, -2e-4, 0.5],
            "Z range in nm": [-1000.0, 1000.0],
            "Fit box size": box,
            "Pixelsize": pixelsize,
            "Magnification factor": 1.0,
            io.FORMAT_VERSION_ATTR: io.FORMAT_VERSION,
        },
    )
    return path


def test_localize_phasor(tmp_path, monkeypatch):
    movie = _copy_testdata(tmp_path)
    _picasso(
        monkeypatch, "localize", movie, "-a", "phasor", "-px", 160, "-d", 0
    )
    locs, info = io.load_locs(_out(movie, "_locs.hdf5"))
    assert len(locs)
    assert {"phasor_magnitude_x", "phasor_magnitude_y"} <= set(locs.columns)
    assert "z" not in locs.columns
    entry = next(e for e in info if e.get("Step") == "Fit 2D")
    assert entry["Fit method"] == "phasor"
    assert "Localization precision" in entry


def test_localize_phasor_3d(tmp_path, monkeypatch):
    movie = _copy_testdata(tmp_path)
    calibration = _phasor_calibration(str(tmp_path / "phasor_3d_calib.yaml"))
    _picasso(
        monkeypatch,
        "localize",
        movie,
        "-a",
        "phasor-3d",
        "-zc",
        calibration,
        "-mf",
        0.5,
        "-px",
        160,
        "-d",
        0,
    )
    locs, info = io.load_locs(_out(movie, "_locs.hdf5"))
    assert len(locs)
    assert {"z", "lpz"} <= set(locs.columns)
    entry = next(e for e in info if e.get("Step") == "Fit 3D phasor")
    assert entry["Magnification factor"] == 0.5
    assert entry["Calibration path"] == calibration
    # z comes from the fit, no Gaussian z fit runs on top
    assert not any(e.get("Step") == "Fit 3D" for e in info)


def test_localize_phasor_3d_refuses_a_gaussian_calibration(
    tmp_path, monkeypatch
):
    from tests.conftest import CALIB_3D

    movie = _copy_testdata(tmp_path)
    calibration = str(tmp_path / "3d_calib.yaml")
    io.save_calibration(calibration, dict(CALIB_3D))
    with pytest.raises(Exception, match="phasor calibration"):
        _picasso(
            monkeypatch,
            "localize",
            movie,
            "-a",
            "phasor-3d",
            "-zc",
            calibration,
            "-mf",
            1,
            "-px",
            160,
        )
    assert not os.path.exists(_out(movie, "_locs.hdf5"))


def test_localize_gaussian_3d_refuses_a_phasor_calibration(
    tmp_path, monkeypatch
):
    movie = _copy_testdata(tmp_path)
    calibration = _phasor_calibration(str(tmp_path / "phasor_3d_calib.yaml"))
    with pytest.raises(Exception, match="phasor-3d"):
        _picasso(
            monkeypatch,
            "localize",
            movie,
            "-a",
            "lq-3d",
            "-zc",
            calibration,
            "-mf",
            1,
            "-px",
            160,
        )
    assert not os.path.exists(_out(movie, "_locs.hdf5"))


@pytest.mark.parametrize("gpu", [False, True])
def test_localize_multi_emitter_fits_z_on_the_gpu(tmp_path, monkeypatch, gpu):
    """--fit-z-gpu moves the z fit of --psf-model elliptical to the GPU."""
    from picasso import zfit
    from tests.conftest import CALIB_3D

    devices = []
    fit_z = zfit.zfit

    def zfit_on(*args, gpu=False, **kwargs):
        devices.append(gpu)
        # serially on the CPU, which stands in for the GPU
        return fit_z(*args, **(kwargs | {"parallel": False}))

    monkeypatch.setattr(zfit, "CUDA_AVAILABLE", True)
    monkeypatch.setattr(zfit, "zfit", zfit_on)
    movie = _copy_testdata(tmp_path)
    calibration = str(tmp_path / "3d_calib.yaml")
    io.save_calibration(calibration, dict(CALIB_3D))
    _picasso(
        monkeypatch,
        "localize",
        movie,
        "--multi-emitter",
        "--psf-model",
        "elliptical",
        "--psf-sigma",
        131,
        "-zc",
        calibration,
        "-mf",
        0.6,
        *(["--fit-z-gpu"] if gpu else []),
        "-px",
        160,
        "-d",
        0,
    )
    assert devices == [gpu]
    locs, _ = io.load_locs(_out(movie, "_locs.hdf5"))
    assert "z" in locs.columns


def test_localize_multi_emitter_spline_gives_z(tmp_path, monkeypatch):
    from tests.test_multi_emitter import _spline_calibration

    movie = _copy_testdata(tmp_path)
    calibration = str(tmp_path / "spline_calib.hdf5")
    io.save_spline_calibration(calibration, _spline_calibration("spline-3d"))
    _picasso(
        monkeypatch,
        "localize",
        movie,
        "--multi-emitter",
        "--psf-model",
        "spline",
        "-sc",
        calibration,
        "--peak-search-z",
        -200,
        0,
        200,
        "--fit-region-size",
        9,
        "-px",
        160,
        "-d",
        0,
    )
    locs, info = io.load_locs(_out(movie, "_locs.hdf5"))
    assert len(locs)
    assert {"z", "lpz"} <= set(locs.columns)
    assert "sx" not in locs.columns
    entry = next(e for e in info if e.get("Step") == "Fit multi-emitter")
    assert entry["PSF Model"] == "spline"
    assert entry["Peak Search z (nm)"] == [-200.0, 0.0, 200.0]
    assert entry["Fit Region Size"] == 9
    assert entry["Spline calibration path"] == calibration


@pytest.mark.parametrize(
    "options",
    [
        ["-a", "lq"],
        # z needs the sigmas in x and y of --psf-model elliptical
        ["-zc", "calibration.yaml"],
        ["--psf-model", "spherical", "-zc", "calibration.yaml"],
        # a spline calibration is the PSF of --psf-model spline only
        ["-sc", "spline.hdf5"],
        ["--psf-model", "spline"],
        ["--psf-model", "spline", "-sc", "a.hdf5", "-sc", "b.hdf5"],
        ["--psf-model", "spline", "-sc", "spline.hdf5", "-zc", "c.yaml"],
        # the fit region of a Gaussian follows its sigma
        ["--fit-region-size", 11],
        ["--regions-separately", "-r", 0, 0, 16, 32, "-r", 16, 0, 32, 32],
    ],
)
def test_localize_multi_emitter_refuses(tmp_path, monkeypatch, options):
    movie = _copy_testdata(tmp_path)
    with pytest.raises(SystemExit, match="multi-emitter"):
        _picasso(
            monkeypatch,
            "localize",
            movie,
            "--multi-emitter",
            *options,
            "-px",
            160,
        )


class _FakeEstimate:
    """Records the calls to ``localize.estimate_min_net_gradient`` and
    returns a fixed estimate."""

    def __init__(self, monkeypatch, value=1234.4):
        from picasso import localize

        self.calls = []
        self.value = value
        monkeypatch.setattr(localize, "estimate_min_net_gradient", self)

    def __call__(self, movie, **kwargs):
        self.calls.append((movie, kwargs))
        return {
            "min_net_gradient": self.value,
            "background": 100.0,
            "background_width": 50.0,
            "frames": np.arange(40),
        }


def _min_net_gradient(path):
    """The minimum net gradient the localizations at ``path`` were
    identified with."""
    _, info = io.load_locs(_out(path, "_locs.hdf5"))
    return next(e for e in info if "Min. Net Gradient" in e)[
        "Min. Net Gradient"
    ]


class TestLocalizeAutoGradient:
    def test_auto_or_an_integer(self):
        import argparse

        assert cli._gradient_arg("auto") == "auto"
        assert cli._gradient_arg(" Auto ") == "auto"
        assert cli._gradient_arg("3000") == 3000
        with pytest.raises(argparse.ArgumentTypeError, match="'auto'"):
            cli._gradient_arg("fast")

    def test_the_estimate_of_the_movie_is_used(
        self, tmp_path, monkeypatch, capsys
    ):
        from picasso import localize

        path = _copy_testdata(tmp_path)
        movie, _ = io.load_movie(path)
        estimate = localize.estimate_min_net_gradient(movie, box=7)
        expected = round(estimate["min_net_gradient"])
        _picasso(
            monkeypatch, "localize", path, "-g", "auto", "-d", 0, "-px", 160
        )
        assert _min_net_gradient(path) == expected
        assert f"Min. net gradient estimated: {expected} " in (
            capsys.readouterr().out
        )

    def test_one_per_roi_is_estimated_in_its_own_roi(
        self, tmp_path, monkeypatch
    ):
        fake = _FakeEstimate(monkeypatch)
        path = _copy_testdata(tmp_path)
        _picasso(
            monkeypatch,
            "localize",
            path,
            "--roi", 0, 0, 32, 16,
            "--roi", 0, 16, 32, 32,
            "-g", "auto",
            "-g", 3000,
            "-fb", 10, 59,
            "-d", 0,
            "-px", 160,
        )  # fmt: skip
        ((_, kwargs),) = fake.calls
        assert kwargs["roi"] == [[[0, 0], [32, 16]]]
        assert kwargs["frame_bounds"] == [[10, 59]]
        assert kwargs["box"] == 7
        assert _min_net_gradient(path) == [1234, 3000]

    def test_a_single_one_is_estimated_in_all_rois(
        self, tmp_path, monkeypatch
    ):
        fake = _FakeEstimate(monkeypatch)
        path = _copy_testdata(tmp_path)
        _picasso(
            monkeypatch,
            "localize",
            path,
            "--roi", 0, 0, 32, 16,
            "--roi", 0, 16, 32, 32,
            "-g", "auto",
            "-d", 0,
            "-px", 160,
        )  # fmt: skip
        ((_, kwargs),) = fake.calls
        assert kwargs["roi"] == [[[0, 0], [32, 16]], [[0, 16], [32, 32]]]
        assert _min_net_gradient(path) == 1234

    def test_the_filtered_movie_is_searched(self, tmp_path, monkeypatch):
        from picasso import localize

        fake = _FakeEstimate(monkeypatch)
        path = _copy_testdata(tmp_path)
        _picasso(
            monkeypatch,
            "localize",
            path,
            "-g", "auto",
            "--gaussian-filter", 1.0,
            "-d", 0,
            "-px", 160,
        )  # fmt: skip
        ((movie, _),) = fake.calls
        assert isinstance(movie, localize.GaussianFilteredMovie)

    def test_not_estimated_for_the_wavelet_identification(
        self, tmp_path, monkeypatch
    ):
        fake = _FakeEstimate(monkeypatch)
        path = _copy_testdata(tmp_path)
        _picasso(
            monkeypatch,
            "localize",
            path,
            "-g", "auto",
            "--identification-method", "wavelet",
            "-d", 0,
            "-px", 160,
        )  # fmt: skip
        assert fake.calls == []
        assert os.path.exists(_out(path, "_locs.hdf5"))


class TestLocalizeEdgeSpots:
    @pytest.mark.parametrize(
        "flag, expected", [((), True), (("--no-edge-spots",), False)]
    )
    def test_edge_spots_option(self, tmp_path, monkeypatch, flag, expected):
        path = _copy_testdata(tmp_path)
        _picasso(
            monkeypatch,
            "localize",
            path,
            "-g", 5000,
            "-d", 0,
            "-px", 160,
            *flag,
        )  # fmt: skip
        _, info = io.load_locs(_out(path, "_locs.hdf5"))
        identify = next(entry for entry in info if "Edge Spots" in entry)
        assert identify["Edge Spots"] is expected


# ---------------------------------------------------------------------------
# Pick similar
# ---------------------------------------------------------------------------

PICK_SIZE = 1.5 * 130.0  # nm, the bundled localizations' pixel size


class TestPickSimilar:
    def test_by_ranges(self, locs_path, monkeypatch, capsys):
        _picasso(
            monkeypatch,
            "pick-similar",
            locs_path,
            "-d", PICK_SIZE,
            "--rmsd-range", 0, 100,
            "--save-candidates",
        )  # fmt: skip
        out = _out(locs_path, "_pick_similar.yaml")
        picks, shape, size = io.load_picks(out)
        assert len(picks) == 9  # the origami
        assert (shape, size) == ("Circle", PICK_SIZE)
        candidates = pd.read_csv(
            _out(locs_path, "_pick_similar_candidates.csv")
        )
        assert list(candidates.columns) == ["x", "y", "n_locs", "rmsd"]
        np.testing.assert_allclose(picks, candidates[["x", "y"]].to_numpy())
        # the default minimum: 1% of the frames
        assert "with at least 10 localizations" in capsys.readouterr().out

    def test_the_ranges_select(self, locs_path, monkeypatch):
        _picasso(
            monkeypatch,
            "pick-similar",
            locs_path,
            "-d", PICK_SIZE,
            "--n-locs-range", 50, 80,
            "--min-n-locs", 2,
            "--save-candidates",
        )  # fmt: skip
        picks, _, _ = io.load_picks(_out(locs_path, "_pick_similar.yaml"))
        candidates = pd.read_csv(
            _out(locs_path, "_pick_similar_candidates.csv")
        )
        expected = candidates.query("50 <= n_locs <= 80")
        assert 0 < len(picks) == len(expected) < len(candidates)

    def test_seed_picks(self, locs_path, tmp_path, monkeypatch):
        seeds = tmp_path / "seeds.yaml"
        io.save_picks(
            str(seeds), [(715.0, 715.0), (2015.0, 2015.0)], "Circle", PICK_SIZE
        )
        _picasso(
            monkeypatch, "pick-similar", locs_path, "-p", seeds, "-s", 100
        )
        out = _out(locs_path, "_pick_similar.yaml")
        picks, shape, size = io.load_picks(out)
        assert len(picks) == 9
        np.testing.assert_allclose(picks[:2], [(715, 715), (2015, 2015)])
        assert (shape, size) == ("Circle", PICK_SIZE)

    def test_one_file_per_class(self, locs_path, monkeypatch):
        classes = pd.DataFrame(
            {
                "n_candidates": [5, 4],
                "n_locs": [60.0, 40.0],
                "rmsd": [21.0, 23.0],
                "n_locs_min": [50.0, 0.0],
                "n_locs_max": [80.0, 49.0],
                "rmsd_min": [0.0, 0.0],
                "rmsd_max": [100.0, 100.0],
            }
        )

        def fake_classes(candidates):
            labels = np.where(candidates["n_locs"] >= 50, 0, 1)
            return labels, classes

        from picasso import postprocess

        monkeypatch.setattr(postprocess, "structure_classes", fake_classes)
        _picasso(
            monkeypatch,
            "pick-similar",
            locs_path,
            "-d", PICK_SIZE,
            "--classes",
            "--min-n-locs", 2,
            "--save-candidates",
        )  # fmt: skip
        candidates = pd.read_csv(
            _out(locs_path, "_pick_similar_candidates.csv")
        )
        # the classes are numbered from 1 (0: none)
        assert set(candidates["class"]) <= {1, 2}
        for number, query in ((1, "50 <= n_locs <= 80"), (2, "n_locs <= 49")):
            picks, _, _ = io.load_picks(
                _out(locs_path, f"_pick_similar_class{number}.yaml")
            )
            assert len(picks) == len(candidates.query(query))

    @pytest.mark.parametrize(
        "options",
        [
            ["-d", PICK_SIZE],
            ["-d", PICK_SIZE, "--classes", "--rmsd-range", 0, 1],
            ["--rmsd-range", 0, 1],
        ],
    )
    def test_refuses(self, locs_path, monkeypatch, options):
        with pytest.raises(SystemExit):
            _picasso(monkeypatch, "pick-similar", locs_path, *options)
