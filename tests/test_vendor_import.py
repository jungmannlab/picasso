"""Tests of the importers of microscope vendor software: Bruker Vutara
SRX (``io.import_vutara``, ``split_vutara_channels``) and Abbelight NEO
(``io.import_abbelight``), with their commands and Render loading.

The headers are those of real exports (Vutara: 4DN OligoSTORM data and
an SRX "data export"; NEO: Zenodo 8010746, a SAFe 360 demixing); the
rows are made up.

:author: Rafal Kowalewski, 2026
:copyright: Copyright (c) 2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import logging
import os
import sys

import numpy as np
import pandas as pd
import pytest

from picasso import io

PIXELSIZE = 160.0

#: header of SRX particles exports (4DN OligoSTORM data, 2018)
VUTARA_HEADER = (
    "image-ID,time-point,cycle,z-step,frame,accum,probe,photon-count,"
    "photon-count11,photon-count12,photon-count21,photon-count22,psfx,psfy,"
    "psfz,psf-photon-count,x,y,z,stdev,amp,background11,background12,"
    "background21,background22,maxResidualSlope,chisq,log-likelihood,llr,"
    "accuracy,fiducial,valid,precisionx,precisiony,precisionz,cluster-ID"
)

#: header of a newer SRX "data export" (other order, ``vis-probe``)
VUTARA_HEADER_B = (
    "image-ID,cycle,z-step,frame,accum,photon-count,photon-count11,"
    "photon-count12,photon-count21,photon-count22,psfx,psfy,psfz,"
    "psf-photon-count,x,y,z,amp,background11,background12,background21,"
    "background22,maxResidualSlope,chisq,log-likelihood,accuracy,llr,"
    "time-point,cluster-ID,precisionx,precisiony,precisionz,"
    "frame-timestamp,vis-probe"
)

#: header of NEO's demixed coordinate tables (quoted, CRLF)
NEO_HEADER = (
    '"id","frame","x [nm]","y [nm]","sigma [nm]","intensity [photon]",'
    '"amplitude [photon]","offset [photon]","bkgstd [photon]",'
    '"uncertainty_xy [nm]","ratio_demixing"'
)


def _vutara_rows(header: str, rows: list[dict]) -> str:
    """Lines of an SRX table: every column 0 unless given in ``rows``."""
    names = header.split(",")
    lines = [header]
    for row in rows:
        lines.append(",".join(str(row.get(name, 0)) for name in names))
    return "\n".join(lines) + "\n"


def _vutara_file(tmp_path, header=VUTARA_HEADER, probe="probe") -> str:
    rows = [
        {
            "image-ID": 454,
            "z-step": 2,
            "frame": 54,
            probe: 0,
            "photon-count": 1982.39,
            "x": 30014,
            "y": 13923,
            "z": 853.534,
            "precisionx": 8.78964,
            "precisiony": 9.93637,
            "precisionz": 41.3336,
            "background11": 28.5962,
            "valid": 1,
            "cluster-ID": 57,
        },
        {
            "image-ID": 12,
            "frame": 12,
            probe: 1,
            "photon-count": 920.9,
            "x": 13043.3,
            "y": 8681.61,
            "z": 286.545,
            "precisionx": 19.2187,
            "precisiony": 18.9215,
            "precisionz": 88.9588,
            "valid": 1,
        },
        {
            "image-ID": 518,
            "z-step": 2,
            "frame": 118,
            probe: 1,
            "photon-count": 1807.05,
            "x": 36725.9,
            "y": 14086.2,
            "z": 851.323,
            "precisionx": 9.40081,
            "precisiony": 10.6946,
            "precisionz": 45.9148,
            "fiducial": 1,
            "valid": 1,
        },
    ]
    path = tmp_path / "particles.csv"
    path.write_text(_vutara_rows(header, rows))
    return str(path)


def _neo_file(tmp_path, header=NEO_HEADER, rows=None, name="w1.csv") -> str:
    if rows is None:
        rows = [
            "3,54,52481.578,49255.422,179.578,10985.436,366.661,379.420,"
            "61.224,3.946,0.705",
            "4,54,48777.219,50542.840,569.448,30904.000,275.387,383.915,"
            "94.637,41.789,1.000",
            "9,61,47000.500,45000.250,160.000,4662.542,79.737,327.784,"
            "27.185,0.969,0.687",
        ]
    path = tmp_path / name
    path.write_bytes(("\r\n".join([header, *rows]) + "\r\n").encode())
    return str(path)


# ---------------------------------------------------------------------------
# Vutara SRX
# ---------------------------------------------------------------------------


class TestVutara:
    def test_columns(self, tmp_path):
        locs, info = io.import_vutara(_vutara_file(tmp_path), PIXELSIZE)
        # sorted by the running frame, image-ID
        np.testing.assert_array_equal(locs["frame"], [12, 454, 518])
        np.testing.assert_allclose(locs["x"], [13043.3, 30014, 36725.9])
        np.testing.assert_allclose(locs["z"], [286.545, 853.534, 851.323])
        np.testing.assert_allclose(locs["lpx"], [19.2187, 8.78964, 9.40081])
        np.testing.assert_allclose(locs["lpz"], [88.9588, 41.3336, 45.9148])
        np.testing.assert_allclose(locs["photons"], [920.9, 1982.39, 1807.05])
        for absent in ("bg", "sx", "sy"):
            assert absent not in locs.columns
        # extra columns, the local frame left out
        np.testing.assert_array_equal(locs["probe"], [1, 0, 1])
        np.testing.assert_array_equal(locs["fiducial"], [0, 0, 1])
        np.testing.assert_array_equal(locs["cluster_ID"], [0, 57, 0])
        np.testing.assert_array_equal(locs["z_step"], [0, 2, 2])
        assert "background11" in locs.columns
        entry = info[0]
        assert entry["Step"] == "vutara2hdf"
        assert entry["Columns"]["frame"] == "image-ID"
        assert entry["Columns not imported"] == ["frame"]
        assert entry["Frames"] == 519 and entry["Pixelsize"] == PIXELSIZE

    def test_newer_export_with_vis_probe(self, tmp_path):
        path = _vutara_file(tmp_path, VUTARA_HEADER_B, probe="vis-probe")
        locs, _ = io.import_vutara(path, PIXELSIZE)
        np.testing.assert_array_equal(locs["probe"], [1, 0, 1])
        assert "vis_probe" not in locs.columns

    def test_one_channel_per_probe(self, tmp_path):
        path = _vutara_file(tmp_path)
        locs, info = io.import_vutara(path, PIXELSIZE)
        channels = io.split_vutara_channels(path, locs, info)
        assert [os.path.basename(c[0]) for c in channels] == [
            "particles_probe0.csv",
            "particles_probe1.csv",
        ]
        assert [len(c[1]) for c in channels] == [1, 2]
        assert channels[1][2][-1]["Vutara probe"] == 1
        assert "probe" not in channels[0][1].columns
        assert "Vutara probe" not in info[-1]  # input unchanged

    def test_a_single_probe_is_one_channel(self, tmp_path):
        path = _vutara_file(tmp_path)
        locs, info = io.import_vutara(path, PIXELSIZE)
        locs = locs[locs["probe"] == 1]
        channels = io.split_vutara_channels(path, locs, info)
        assert len(channels) == 1 and channels[0][0] == path
        assert "probe" not in channels[0][1].columns

    def test_without_precisions(self, tmp_path):
        header = ",".join(
            name
            for name in VUTARA_HEADER.split(",")
            if not name.startswith("precision")
        )
        path = _vutara_file(tmp_path, header)
        with pytest.raises(io.MissingPrecisionError, match="precisionx"):
            io.import_vutara(path, PIXELSIZE)
        locs, info = io.import_vutara(path, PIXELSIZE, precision=15)
        np.testing.assert_array_equal(locs["lpx"], 15)
        np.testing.assert_array_equal(locs["lpy"], 15)
        assert info[0]["Values"] == {"lpx": 15.0, "lpy": 15.0}
        with pytest.raises(ValueError, match="positive"):
            io.import_vutara(path, PIXELSIZE, precision=0)

    def test_non_positive_precisions_are_dropped(self, tmp_path, caplog):
        rows = [
            {"image-ID": 1, "x": 1, "y": 2, "precisionx": 5,
             "precisiony": 5, "photon-count": 1},
            {"image-ID": 2, "x": 1, "y": 2, "precisionx": 0,
             "precisiony": 5, "photon-count": 1},
        ]  # fmt: skip
        path = tmp_path / "a.csv"
        path.write_text(_vutara_rows(VUTARA_HEADER, rows))
        with caplog.at_level(logging.WARNING, logger="picasso.io"):
            locs, info = io.import_vutara(str(path), PIXELSIZE)
        np.testing.assert_array_equal(locs["frame"], [1])
        assert info[0]["Localizations with precision <= 0"] == 1
        # z (and precisionz) all 0: 2D data
        assert "z" not in locs.columns and "lpz" not in locs.columns

    def test_missing_columns(self, tmp_path):
        path = tmp_path / "a.csv"
        path.write_text("x,y,photon-count\n1,2,3\n")
        with pytest.raises(io.FileFormatError, match="image-ID"):
            io.import_vutara(str(path), PIXELSIZE)


# ---------------------------------------------------------------------------
# Abbelight NEO
# ---------------------------------------------------------------------------


class TestAbbelight:
    def test_demixed_color(self, tmp_path):
        locs, info = io.import_abbelight(_neo_file(tmp_path), PIXELSIZE)
        np.testing.assert_array_equal(locs["frame"], [54, 54, 61])  # as is
        np.testing.assert_allclose(locs["x"], [52481.578, 48777.219, 47000.5])
        np.testing.assert_allclose(locs["lpx"], [3.946, 41.789, 0.969])
        np.testing.assert_allclose(locs["lpy"], locs["lpx"])
        np.testing.assert_allclose(locs["sx"], [179.578, 569.448, 160.0])
        np.testing.assert_allclose(locs["sy"], locs["sx"])
        # photons are not rounded, unlike in import_ts
        np.testing.assert_allclose(
            locs["photons"], [10985.436, 30904.0, 4662.542]
        )
        np.testing.assert_allclose(locs["bg"], [379.42, 383.915, 327.784])
        np.testing.assert_allclose(locs["ratio_demixing"], [0.705, 1, 0.687])
        np.testing.assert_array_equal(locs["id"], [3, 4, 9])
        assert {"amplitude_photon", "bkgstd_photon"} <= set(locs.columns)
        assert "z" not in locs.columns
        assert info[0]["Step"] == "abbelight2hdf"
        assert info[0]["Frames"] == 62

    def test_3d_with_separate_sigmas(self, tmp_path):
        header = (
            '"id","frame","x [nm]","y [nm]","z [nm]","sigma [nm]",'
            '"sigma_x [nm]","sigma_y [nm]","intensity [photon]",'
            '"amplitude [photon]","offset [photon]","bkgstd [photon]",'
            '"uncertainty_xy [nm]","uncertainty_z [nm]"'
        )
        row = "1,0,100.0,200.0,-50.0,150.0,140.0,160.0,1000.0,50.0,10.0,5.0,8.0,20.0"
        locs, _ = io.import_abbelight(
            _neo_file(tmp_path, header, [row]), PIXELSIZE
        )
        assert locs["z"][0] == -50 and locs["lpz"][0] == 20
        assert (locs["sx"][0], locs["sy"][0]) == (140, 160)
        assert "sigma_nm" in locs.columns  # the unused sigma is kept

    def test_without_precision(self, tmp_path):
        header = '"frame","x [nm]","y [nm]","amplitude [photon]"'
        path = _neo_file(tmp_path, header, ["0,1.0,2.0,3.0"])
        with pytest.raises(io.MissingPrecisionError, match="uncertainty"):
            io.import_abbelight(path, PIXELSIZE)
        locs, _ = io.import_abbelight(path, PIXELSIZE, precision=12)
        assert locs["lpx"][0] == 12 and locs["lpy"][0] == 12

    def test_missing_columns(self, tmp_path):
        path = _neo_file(tmp_path, '"frame","x [nm]"', ["0,1.0"])
        with pytest.raises(io.FileFormatError, match="y \\[nm\\]"):
            io.import_abbelight(path, PIXELSIZE)


def test_formats_are_told_apart(tmp_path):
    vutara = _vutara_file(tmp_path)
    neo = _neo_file(tmp_path)
    ts = str(tmp_path / "ts.csv")
    locs = pd.DataFrame(
        {
            "frame": [0],
            "x": [1.0],
            "y": [1.0],
            "sx": [100.0],
            "sy": [100.0],
            "photons": [1000.0],
            "bg": [10.0],
            "lpx": [5.0],
            "lpy": [5.0],
        }
    )
    io.export_thunderstorm(ts, locs, [{}])
    assert [io.is_vutara_file(p) for p in (vutara, neo, ts)] == [
        True,
        False,
        False,
    ]
    assert [io.is_abbelight_file(p) for p in (vutara, neo, ts)] == [
        False,
        True,
        False,
    ]
    # a NEO file has ThunderSTORM's column names, so NEO goes first
    assert io.is_thunderstorm_file(neo)
    other = tmp_path / "other.txt"
    other.write_text("image-ID,x,y,photon-count\n1,2,3,4\n")
    assert not io.is_vutara_file(str(other))  # not a .csv


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _picasso(monkeypatch, *args) -> None:
    from picasso import __main__ as cli

    monkeypatch.setattr(sys, "argv", ["picasso", *map(str, args)])
    cli.main()


def test_vutara2hdf_one_file_per_probe(tmp_path, monkeypatch, capsys):
    path = _vutara_file(tmp_path)
    _picasso(monkeypatch, "vutara2hdf", path, "-p", PIXELSIZE)
    first, _ = io.load_locs(str(tmp_path / "particles_probe0_locs.hdf5"))
    second, info = io.load_locs(str(tmp_path / "particles_probe1_locs.hdf5"))
    assert (len(first), len(second)) == (1, 2)
    assert info[-1]["Vutara probe"] == 1


def test_abbelight2hdf(tmp_path, monkeypatch, capsys):
    path = _neo_file(tmp_path)
    _picasso(monkeypatch, "abbelight2hdf", path, "-p", PIXELSIZE)
    locs, info = io.load_locs(str(tmp_path / "w1_locs.hdf5"))
    assert len(locs) == 3 and info[0]["Step"] == "abbelight2hdf"


def test_vendor_commands_skip_files_without_precision(
    tmp_path, monkeypatch, capsys
):
    path = _neo_file(tmp_path, '"frame","x [nm]","y [nm]","amplitude [photon]"',
                     ["0,1.0,2.0,3.0"])  # fmt: skip
    _picasso(monkeypatch, "abbelight2hdf", path, "-p", PIXELSIZE)
    assert "Skipped" in capsys.readouterr().out
    assert not (tmp_path / "w1_locs.hdf5").exists()
    _picasso(
        monkeypatch, "abbelight2hdf", path, "-p", PIXELSIZE,
        "--precision", 9,
    )  # fmt: skip
    locs, _ = io.load_locs(str(tmp_path / "w1_locs.hdf5"))
    assert locs["lpx"][0] == 9


# ---------------------------------------------------------------------------
# Picasso Render
# ---------------------------------------------------------------------------


def test_render_reads_vendor_files(qt_offscreen, tmp_path):
    from picasso.gui import render as gui_render

    vutara = _vutara_file(tmp_path)
    neo = _neo_file(tmp_path)
    for path in (vutara, neo):
        assert not gui_render._is_text_table(path)
    worker = gui_render.LocsLoadWorker([(vutara, PIXELSIZE), (neo, PIXELSIZE)])
    results = []
    worker.loaded.connect(lambda *args: results.append(args))
    worker.failed.connect(lambda *args: pytest.fail(str(args)))
    worker.run()
    assert [os.path.basename(r[0]) for r in results] == [
        "particles_probe0.csv",
        "particles_probe1.csv",
        "w1.csv",
    ]
    assert results[2][2][0]["Step"] == "abbelight2hdf"
