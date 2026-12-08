"""Tests of the generic text table importer: ``io.read_text_table``,
``io.guess_text_columns``, ``io.import_text``, the ``picasso text2hdf``
command and Render's ``TextImportDialog``.

:author: Rafal Kowalewski, 2026
:copyright: Copyright (c) 2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import logging
import sys
import time

import numpy as np
import pandas as pd
import pytest

from picasso import io

PIXELSIZE = 130.0

#: values of the required columns a test table lacks
PRECISIONS = {"lpx": 10.0, "lpy": 10.0}
VALUES = {"frame": 0, **PRECISIONS}


def _write(path, text: str, encoding: str = "utf-8") -> str:
    path.write_bytes(text.encode(encoding))
    return str(path)


# ---------------------------------------------------------------------------
# Guessing the columns
# ---------------------------------------------------------------------------


class TestGuessColumns:
    def test_thunderstorm_names(self):
        columns, units = io.guess_text_columns(
            [
                "id",
                "frame",
                "x [nm]",
                "y [nm]",
                "sigma [nm]",
                "intensity [photon]",
                "offset [photon]",
                "bkgstd [photon]",
                "uncertainty_xy [nm]",
            ]
        )
        assert columns == {
            "frame": "frame",
            "x": "x [nm]",
            "y": "y [nm]",
            "lpx": "uncertainty_xy [nm]",
            "lpy": "uncertainty_xy [nm]",
            "photons": "intensity [photon]",
            "bg": "offset [photon]",
            "sx": "sigma [nm]",
            "sy": "sigma [nm]",
        }
        assert set(units.values()) == {"nm"}

    def test_units_in_brackets_and_suffixes(self):
        columns, units = io.guess_text_columns(
            ["Frame", "X (µm)", "Position Y [px]", "znm", "PSFxnm"]
        )
        assert columns == {
            "frame": "Frame",
            "x": "X (µm)",
            "y": "Position Y [px]",
            "z": "znm",
            "sx": "PSFxnm",  # sy is filled from sx by import_text
        }
        assert units == {"x": "um", "y": "px", "z": "nm", "sx": "nm"}

    def test_specific_columns_win_over_shared_ones(self):
        columns, _ = io.guess_text_columns(
            ["x", "y", "precision", "precision_y"]
        )
        assert columns["lpx"] == "precision"
        assert columns["lpy"] == "precision_y"

    def test_unknown_names_are_not_mapped(self):
        columns, units = io.guess_text_columns(["a", "b", "time (s)"])
        assert columns == {} and units == {}

    def test_picasso_csv_round_trip_names(self, locs):
        columns, _ = io.guess_text_columns(locs.columns)
        for field in ("frame", "x", "y", "lpx", "lpy", "photons", "bg"):
            assert columns[field] == field


# ---------------------------------------------------------------------------
# Reading the table
# ---------------------------------------------------------------------------


class TestReadTable:
    @pytest.mark.parametrize(
        "text",
        [
            "x,y,frame\n1.5,2.5,0\n3.5,4.5,1\n",
            "x\ty\tframe\n1.5\t2.5\t0\n3.5\t4.5\t1\n",
            "x;y;frame\n1,5;2,5;0\n3,5;4,5;1\n",
            "x  y  frame\n 1.5  2.5 0\n3.5   4.5   1\n",
            "x, y, frame\n1.5, 2.5, 0\n3.5, 4.5, 1\n",
            "x|y|frame\n1.5|2.5|0\n3.5|4.5|1\n",
            "# a title\n\n# x y frame\n1.5 2.5 0\n3.5 4.5 1\n",
            "x,y,frame,\n1.5,2.5,0,\n3.5,4.5,1,\n",
        ],
        ids=[
            "comma",
            "tab",
            "semicolon-decimal-comma",
            "whitespace",
            "comma-space",
            "bar",
            "numpy-savetxt-header",
            "trailing-delimiter",
        ],
    )
    def test_layouts_are_guessed(self, text, tmp_path):
        table = io.read_text_table(_write(tmp_path / "t.txt", text))
        assert list(table.columns) == ["x", "y", "frame"]
        np.testing.assert_allclose(table["x"], [1.5, 3.5])
        np.testing.assert_allclose(table["y"], [2.5, 4.5])

    def test_without_header(self, tmp_path):
        path = _write(tmp_path / "t.txt", "1 2\n3 4\n")
        table = io.read_text_table(path)
        assert list(table.columns) == ["column_1", "column_2"]
        assert len(table) == 2

    def test_forced_header_and_skipped_rows(self, tmp_path):
        path = _write(tmp_path / "t.csv", "Exported by X\n1,2\n3,4\n")
        table = io.read_text_table(path, skip_rows=1, header=True)
        assert list(table.columns) == ["1", "2"] and len(table) == 1

    def test_utf8_bom_and_latin1(self, tmp_path):
        bom = _write(tmp_path / "bom.csv", "﻿x,y\n1,2\n", "utf-8")
        assert list(io.read_text_table(bom).columns) == ["x", "y"]
        latin = _write(
            tmp_path / "latin.csv", "X (µm),Y (µm)\n1,2\n", "latin-1"
        )
        names = list(io.read_text_table(latin).columns)
        assert names == ["X (µm)", "Y (µm)"]
        _, units = io.guess_text_columns(names)
        assert units == {"x": "um", "y": "um"}

    def test_preview_rows(self, tmp_path):
        rows = "\n".join(f"{i},{i}" for i in range(100))
        path = _write(tmp_path / "t.csv", "x,y\n" + rows)
        assert len(io.read_text_table(path, nrows=10)) == 10

    def test_empty_file(self, tmp_path):
        path = _write(tmp_path / "t.csv", "# nothing\n\n")
        with pytest.raises(io.FileFormatError, match="no table"):
            io.read_text_table(path)


# ---------------------------------------------------------------------------
# Importing
# ---------------------------------------------------------------------------


def _nis_like(tmp_path) -> str:
    """A table with the column names of Nikon NIS-Elements."""
    data = pd.DataFrame(
        {
            "Channel Name": ["Cy5", "Cy5", "Cy5"],
            "Frame": [1, 3, 2],
            "X (nm)": [1000.0, 2000.0, 3000.0],
            "Y (nm)": [500.0, 600.0, 700.0],
            "Z (nm)": [-50.0, 0.0, 50.0],
            "Photons": [1000.0, 2000.0, 3000.0],
            "Lateral Localization Accuracy": [10.0, 8.0, 6.0],
            "Width": [300.0, 310.0, 320.0],
        }
    )
    path = tmp_path / "nis.txt"
    data.to_csv(path, sep="\t", index=False)
    return str(path)


class TestImportText:
    def test_guessed_mapping(self, tmp_path):
        locs, info = io.import_text(
            _nis_like(tmp_path), pixelsize=PIXELSIZE, first_frame=1
        )
        np.testing.assert_array_equal(locs["frame"], [0, 1, 2])  # sorted
        np.testing.assert_allclose(locs["x"], [1000.0, 3000.0, 2000.0])
        np.testing.assert_allclose(locs["z"], [-50.0, 50.0, 0.0])
        np.testing.assert_allclose(locs["lpx"], locs["lpy"])
        assert "sx" not in locs.columns and "bg" not in locs.columns
        np.testing.assert_allclose(locs["Width"], [300.0, 320.0, 310.0])
        assert "Channel_Name" not in locs.columns  # not numeric
        assert locs["frame"].dtype == np.uint32
        assert locs["x"].dtype == np.float32
        entry = info[-1]
        assert entry["Step"] == "text2hdf"
        assert entry["Frames"] == 3 and entry["Pixelsize"] == PIXELSIZE
        assert entry["Columns"]["lpx"] == "Lateral Localization Accuracy"
        assert entry["First frame"] == 1 and entry["Delimiter"] == "\t"
        assert entry["Width"] == int(3000 // PIXELSIZE) + 1

    def test_saved_file_loads(self, tmp_path):
        locs, info = io.import_text(
            _nis_like(tmp_path), pixelsize=PIXELSIZE, first_frame=1
        )
        path = str(tmp_path / "out_locs.hdf5")
        io.save_locs(path, locs, info)
        loaded, _ = io.load_locs(path)
        assert len(loaded) == 3

    def test_explicit_mapping_and_units(self, tmp_path):
        path = _write(
            tmp_path / "t.csv",
            "a,b,c,d\n1.0,2.0,0.5,7\n2.0,3.0,0.25,8\n",
        )
        locs, info = io.import_text(
            path,
            pixelsize=PIXELSIZE,
            columns={"x": "a", "y": "b", "lpx": "c", "lpy": "c", "frame": "d"},
            units={"x": "um", "y": "px", "lpx": "px", "lpy": "px"},
        )
        np.testing.assert_allclose(locs["x"], [1000.0, 2000.0])
        np.testing.assert_allclose(locs["y"], [2 * PIXELSIZE, 3 * PIXELSIZE])
        np.testing.assert_allclose(locs["lpx"], [0.5 * PIXELSIZE, 32.5])
        np.testing.assert_allclose(locs["lpy"], locs["lpx"])
        np.testing.assert_array_equal(locs["frame"], [7, 8])
        assert info[-1]["Units"] == {
            "x": "um",
            "y": "px",
            "lpx": "px",
            "lpy": "px",
        }
        assert info[-1]["Frames"] == 9
        assert "Values" not in info[-1]

    def test_unit_from_explicit_column_name(self, tmp_path):
        path = _write(tmp_path / "t.csv", "x [um],y [um]\n1,2\n")
        locs, info = io.import_text(
            path,
            pixelsize=PIXELSIZE,
            columns={"x": "x [um]", "y": "y [um]"},
            values=VALUES,
        )
        np.testing.assert_allclose(locs[["x", "y"]].iloc[0], [1000, 2000])
        assert info[-1]["Units"] == {
            "x": "um",
            "y": "um",
            "lpx": "nm",
            "lpy": "nm",
        }

    def test_values_for_missing_columns(self, tmp_path):
        path = _write(tmp_path / "t.txt", "100 200\n300 400\n")
        locs, info = io.import_text(
            path,
            pixelsize=PIXELSIZE,
            columns={"x": "column_1", "y": "column_2"},
            values={"frame": 3, "lpx": 0.1, "lpy": 12.5},
            units={"lpx": "px"},
        )
        assert list(locs.columns) == ["frame", "x", "y", "lpx", "lpy"]
        assert (locs["frame"] == 3).all()  # first_frame does not apply
        np.testing.assert_allclose(locs["lpx"], 0.1 * PIXELSIZE, rtol=1e-6)
        np.testing.assert_allclose(locs["lpy"], 12.5)
        entry = info[-1]
        assert entry["Values"] == {"frame": 3, "lpx": 0.1, "lpy": 12.5}
        assert entry["Units"]["lpx"] == "px"
        assert entry["Frames"] == 4 and entry["Header"] is False

    def test_value_replaces_a_detected_column(self, tmp_path):
        path = _write(tmp_path / "t.csv", "x,y,frame,lpx,lpy\n1,2,5,3,3\n")
        locs, info = io.import_text(
            path, pixelsize=PIXELSIZE, values={"lpx": 7, "lpy": 7}
        )
        np.testing.assert_allclose(locs[["lpx", "lpy"]].iloc[0], [7, 7])
        assert "lpx" not in info[-1]["Columns"]
        # the replaced columns are not kept as extra columns either
        assert list(locs.columns) == ["frame", "x", "y", "lpx", "lpy"]

    def test_unmapped_columns_named_like_picasso_columns(self, tmp_path):
        path = _write(tmp_path / "t.csv", "a,b,z,group,c\n1,2,0,4,5\n")
        locs, info = io.import_text(
            path,
            pixelsize=PIXELSIZE,
            columns={"x": "a", "y": "b"},
            values=VALUES,
        )
        # not taken for Picasso's z (2D data would become 3D) or group
        assert "z" not in locs.columns and "group" not in locs.columns
        assert info[-1]["Columns not imported"] == ["z", "group"]
        assert locs["c"][0] == 5

    def test_required_columns(self, tmp_path):
        path = _write(tmp_path / "t.csv", "x,y\n1,2\n")
        with pytest.raises(io.FileFormatError) as error:
            io.import_text(path, pixelsize=PIXELSIZE)
        message = str(error.value)
        assert "frame, lpx, lpy" in message and "one value" in message
        # one precision column does not stand in for the other
        with pytest.raises(io.FileFormatError, match="lpy"):
            io.import_text(
                path,
                pixelsize=PIXELSIZE,
                columns={"x": "x", "y": "y", "lpx": "x"},
                values={"frame": 0},
            )

    def test_precisions_must_be_positive(self, tmp_path, caplog):
        path = _write(
            tmp_path / "t.csv",
            "x,y,frame,lp,lpz\n1,2,0,5,5\n3,4,1,0,5\n5,6,2,-1,5\n"
            "7,8,3,5,0\n9,9,4,5,5\n",
        )
        columns = {
            "x": "x",
            "y": "y",
            "frame": "frame",
            "lpx": "lp",
            "lpy": "lp",
            "lpz": "lpz",
        }
        with caplog.at_level(logging.WARNING, logger="picasso.io"):
            locs, info = io.import_text(
                path, pixelsize=PIXELSIZE, columns=columns
            )
        np.testing.assert_array_equal(locs["frame"], [0, 4])
        assert "3 of 5 rows" in caplog.text and "precision" in caplog.text
        assert info[-1]["Localizations with precision <= 0"] == 3
        path = _write(tmp_path / "zero.csv", "x,y,frame,lp\n1,2,0,0\n")
        with pytest.raises(io.FileFormatError, match="positive"):
            io.import_text(
                path, pixelsize=PIXELSIZE, columns=columns | {"lpz": "lp"}
            )

    def test_negative_coordinates_extend_the_canvas(self, tmp_path):
        path = _write(tmp_path / "t.csv", "x,y\n-500,10\n1000,2000\n")
        locs, info = io.import_text(path, pixelsize=PIXELSIZE, values=VALUES)
        assert len(locs) == 2 and (locs["x"] >= 0).all()
        np.testing.assert_allclose(np.diff(locs["x"]), 1500)
        assert info[-1]["Canvas offset x (nm)"] == 4 * PIXELSIZE

    def test_rows_without_values_are_dropped(self, tmp_path, caplog):
        path = _write(
            tmp_path / "t.csv",
            "x,y,frame,extra,gaps\n1,2,0,5,1\n,3,1,6,\n4,5,2,7,3\n",
        )
        with caplog.at_level(logging.WARNING, logger="picasso.io"):
            locs, info = io.import_text(
                path, pixelsize=PIXELSIZE, values=PRECISIONS
            )
        assert len(locs) == 2
        assert "1 of 3 rows" in caplog.text
        assert info[-1]["Rows without values"] == 1
        np.testing.assert_array_equal(locs["extra"], [5, 7])
        # 'gaps' had a missing value in a dropped row only
        np.testing.assert_allclose(locs["gaps"], [1, 3])

    def test_columns_with_missing_values_are_left_out(self, tmp_path):
        path = _write(tmp_path / "t.csv", "x,y,gaps\n1,2,1\n3,4,\n")
        locs, info = io.import_text(path, pixelsize=PIXELSIZE, values=VALUES)
        assert len(locs) == 2 and "gaps" not in locs.columns
        assert info[-1]["Columns not imported"] == ["gaps"]

    def test_other_columns_can_be_dropped(self, tmp_path):
        path = _write(tmp_path / "t.csv", "x,y,extra\n1,2,3\n")
        locs, _ = io.import_text(
            path, pixelsize=PIXELSIZE, values=VALUES, keep_other_columns=False
        )
        assert "extra" not in locs.columns

    def test_group(self, tmp_path):
        path = _write(tmp_path / "t.csv", "x,y,track_id\n1,2,3\n4,5,3\n")
        locs, _ = io.import_text(path, pixelsize=PIXELSIZE, values=VALUES)
        np.testing.assert_array_equal(locs["group"], [3, 3])
        assert locs["group"].dtype == np.int32

    def test_picasso_csv_round_trip(self, locs, info, tmp_path):
        path = tmp_path / "locs.csv"
        locs.to_csv(path, index=False)
        out, _ = io.import_text(str(path), pixelsize=PIXELSIZE)
        assert len(out) == len(locs)
        for name in locs.columns:
            np.testing.assert_allclose(
                out[name].to_numpy(dtype=float),
                locs.sort_values("frame", kind="stable")[name].to_numpy(
                    dtype=float
                ),
                rtol=1e-6,
            )

    @pytest.mark.parametrize(
        "text, kwargs, match",
        [
            ("a,b\n1,2\n", {"values": VALUES}, "x, y"),
            (
                "x,y\n1,2\n",
                {"columns": {"x": "x", "y": "q"}, "values": VALUES},
                "no column",
            ),
            ("x,y\n1,a\n", {"values": VALUES}, "does not hold numbers"),
            (
                "x,y,frame\n1,2,0.5\n",
                {"values": PRECISIONS},
                "not whole numbers",
            ),
            (
                "x,y,frame\n1,2,0\n",
                {"first_frame": 1, "values": PRECISIONS},
                "count from 0",
            ),
            ("x,y,group\n1,2,0.5\n", {"values": VALUES}, "groups"),
            ("x,y\n,\n", {"values": VALUES}, "no localizations"),
        ],
    )
    def test_file_errors(self, text, kwargs, match, tmp_path):
        path = _write(tmp_path / "t.csv", text)
        with pytest.raises(io.FileFormatError, match=match):
            io.import_text(path, pixelsize=PIXELSIZE, **kwargs)

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"columns": {"x": "x", "y": "y", "radius": "x"}}, "Unknown"),
            ({"units": {"x": "inch"}}, "Unknown unit"),
            ({"units": {"photons": "nm"}}, "not a length"),
            ({"pixelsize": 0}, "positive"),
            ({"values": {"lpx": 0, "lpy": 5, "frame": 0}}, "positive"),
            ({"values": {"lpx": -1, "lpy": 5, "frame": 0}}, "positive"),
            ({"values": {"lpx": np.nan, "lpy": 5, "frame": 0}}, "positive"),
            ({"values": {**PRECISIONS, "frame": 1.5}}, "whole number"),
            ({"values": {**PRECISIONS, "frame": -1}}, "whole number"),
            ({"values": {**VALUES, "photons": 100}}, "not for 'photons'"),
            ({"values": {**PRECISIONS, "frame": True}}, "must be a number"),
            ({"values": {**PRECISIONS, "frame": "a"}}, "must be a number"),
            (
                {
                    "columns": {"x": "x", "y": "y", "frame": "x"},
                    "values": VALUES,
                },
                "Both a column and a value",
            ),
        ],
    )
    def test_argument_errors(self, kwargs, match, tmp_path):
        path = _write(tmp_path / "t.csv", "x,y\n1,2\n")
        kwargs = {"pixelsize": PIXELSIZE, "values": VALUES, **kwargs}
        with pytest.raises(ValueError, match=match):
            io.import_text(path, **kwargs)


def test_is_thunderstorm_file(tmp_path):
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
    ts = str(tmp_path / "ts.csv")
    io.export_thunderstorm(ts, locs, [{}])
    assert io.is_thunderstorm_file(ts)
    other = _write(tmp_path / "other.csv", "x [nm],y [nm]\n1,2\n")
    assert not io.is_thunderstorm_file(other)
    assert not io.is_thunderstorm_file(str(tmp_path / "missing.csv"))


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _picasso(monkeypatch, *args) -> None:
    from picasso import __main__ as cli

    monkeypatch.setattr(sys, "argv", ["picasso", *map(str, args)])
    cli.main()


def test_text2hdf_guessed(tmp_path, monkeypatch, capsys):
    _nis_like(tmp_path)
    _picasso(
        monkeypatch, "text2hdf", tmp_path / "nis.txt", "-p", 130,
        "--first-frame", 1,
    )  # fmt: skip
    locs, info = io.load_locs(str(tmp_path / "nis_locs.hdf5"))
    assert len(locs) == 3 and info[0]["First frame"] == 1
    assert "Converted" in capsys.readouterr().out


def test_text2hdf_mapping(tmp_path, monkeypatch, capsys):
    path = _write(tmp_path / "t.txt", "# a;b\n1;2\n3;4\n")
    _picasso(
        monkeypatch, "text2hdf", path, "-p", 130,
        "--columns", "x=a", "y=b", "--values", "frame=0", "lpx=5", "lpy=5",
        "--units", "x=um", "y=px",
        "--delimiter", "semicolon", "--drop-other-columns",
    )  # fmt: skip
    locs, _ = io.load_locs(str(tmp_path / "t_locs.hdf5"))
    np.testing.assert_allclose(locs["x"], [1000, 3000])
    np.testing.assert_allclose(locs["y"], [260, 520])


def test_text2hdf_reports_unusable_files(tmp_path, monkeypatch, capsys):
    path = _write(tmp_path / "t.csv", "a,b\n1,2\n")
    _picasso(monkeypatch, "text2hdf", path, "-p", 130)
    assert "Skipped" in capsys.readouterr().out
    assert not (tmp_path / "t_locs.hdf5").exists()


def test_text2hdf_rejects_bad_pairs(tmp_path, monkeypatch):
    path = _write(tmp_path / "t.csv", "x,y\n1,2\n")
    with pytest.raises(SystemExit, match="name=value"):
        _picasso(monkeypatch, "text2hdf", path, "-p", 130, "--columns", "x")


# ---------------------------------------------------------------------------
# Picasso Render
# ---------------------------------------------------------------------------


class TestRenderDialog:
    def test_detects_and_rereads(self, qt_offscreen, tmp_path):
        from picasso.gui import render as gui_render

        path = _write(
            tmp_path / "t.csv", "X (um);Y (um);Frame;Precision\n1,5;2;1;8\n"
        )
        dialog = gui_render.TextImportDialog(path, PIXELSIZE, None)
        assert dialog.delimiter.currentText() == "Auto"
        options = dialog.options()
        assert options["columns"] == {
            "frame": "Frame",
            "x": "X (um)",
            "y": "Y (um)",
            "lpx": "Precision",
            "lpy": "Precision",
        }
        assert options["values"] == {}
        assert options["units"] == {
            "x": "um",
            "y": "um",
            "lpx": "nm",
            "lpy": "nm",
        }
        assert "1,500.0 to 1,500.0 nm" in dialog.extent.text()
        # a wrong delimiter: no columns, OK disabled
        dialog.delimiter.setCurrentIndex(1)  # comma
        ok = dialog.buttons.button(dialog.buttons.StandardButton.Ok)
        assert not ok.isEnabled()
        dialog.delimiter.setCurrentIndex(0)  # auto again
        assert ok.isEnabled()
        assert dialog.options()["columns"]["x"] == "X (um)"
        dialog.deleteLater()

    def test_missing_required_columns_take_one_value(
        self, qt_offscreen, tmp_path
    ):
        from picasso.gui import render as gui_render

        path = _write(tmp_path / "t.csv", "x,y\n1,2\n")
        dialog = gui_render.TextImportDialog(path, PIXELSIZE, None)
        ok = dialog.buttons.button(dialog.buttons.StandardButton.Ok)
        assert not ok.isEnabled()
        assert dialog.missing() == ["frame", "lpx", "lpy"]
        assert "Precision x" in dialog.extent.text()
        for field, value in (("frame", 2), ("lpx", 0.2), ("lpy", 15.0)):
            combo = dialog.columns[field]
            assert combo.currentText() == dialog.CHOOSE
            assert dialog.values[field].isHidden()
            combo.setCurrentIndex(combo.findData(dialog.VALUE_ITEM))
            assert not dialog.values[field].isHidden()
            dialog.values[field].setValue(value)
        assert ok.isEnabled()
        dialog.units["lpx"].setCurrentIndex(dialog.units["lpx"].findData("px"))
        options = dialog.options()
        assert options["values"] == {"frame": 2, "lpx": 0.2, "lpy": 15.0}
        assert options["units"]["lpx"] == "px"
        # a precision of 0 cannot be entered
        dialog.values["lpx"].setValue(0)
        assert dialog.values["lpx"].value() > 0
        # the values survive rereading the table
        dialog.skip_rows.setValue(0)
        dialog.header.setCurrentIndex(1)
        assert dialog.options()["values"]["frame"] == 2
        locs, info = io.import_text(
            path, pixelsize=PIXELSIZE, **{**dialog.options(), "header": None}
        )
        np.testing.assert_allclose(locs["lpx"], 0.001 * PIXELSIZE)
        dialog.deleteLater()

    def test_remembered_mapping(self, qt_offscreen, tmp_path):
        from picasso.gui import render as gui_render

        path = _write(tmp_path / "t.csv", "a,b,c\n1,2,3\n")
        remembered = {
            "columns": {"x": "b", "y": "c", "frame": "a"},
            "values": {"lpx": 4.0, "lpy": 5.0},
            "units": {"x": "px", "y": "px", "lpx": "nm", "lpy": "nm"},
            "first_frame": 1,
        }
        dialog = gui_render.TextImportDialog(path, PIXELSIZE, remembered)
        options = dialog.options()
        assert options["columns"] == {"x": "b", "y": "c", "frame": "a"}
        assert options["values"] == {"lpx": 4.0, "lpy": 5.0}
        assert options["units"] == remembered["units"]
        assert options["first_frame"] == 1
        dialog.deleteLater()

    def test_add_multiple_asks_once_per_layout(
        self, qt_offscreen, tmp_path, monkeypatch
    ):
        from picasso.gui import render as gui_render

        paths = [
            _write(tmp_path / f"{name}.csv", text)
            for name, text in [
                ("a", "x,y\n100,200\n"),
                ("b", "x,y\n300,400\n"),
                ("c", "u,v,w\n1,2,3\n"),
            ]
        ]
        asked = []

        def get_options(cls, path, pixelsize, parent=None):
            asked.append(path)
            if path.endswith("c.csv"):
                return None  # canceled
            return 100.0, {
                "columns": {"x": "x", "y": "y"},
                "values": VALUES,
                "units": {"x": "nm", "y": "nm"},
                "first_frame": 0,
                "delimiter": None,
                "header": None,
                "skip_rows": 0,
                "decimal": None,
                "keep_other_columns": True,
            }

        monkeypatch.setattr(
            gui_render.TextImportDialog,
            "get_options",
            classmethod(get_options),
        )
        window = gui_render.Window(plugins_loaded=True)
        window.view.add_multiple(paths)
        start = time.monotonic()
        while window.view._load_thread is not None:
            qt_offscreen.processEvents()
            time.sleep(0.005)
            assert time.monotonic() - start < 30
        qt_offscreen.processEvents()
        assert asked == [paths[0], paths[2]]
        assert [len(locs) for locs in window.view.locs] == [1, 1]
        assert window.view.pixelsizes == [100.0, 100.0]

    def test_get_options_remembers(self, qt_offscreen, tmp_path, monkeypatch):
        from PyQt6 import QtWidgets

        from picasso.gui import render as gui_render

        path = _write(tmp_path / "t.csv", "x,y,frame,lpx,lpy\n1,2,0,5,5\n")
        monkeypatch.setattr(
            gui_render.TextImportDialog,
            "exec",
            lambda self: QtWidgets.QDialog.DialogCode.Accepted,
        )
        pixelsize, options = gui_render.TextImportDialog.get_options(
            path, PIXELSIZE
        )
        assert pixelsize == PIXELSIZE
        saved = io.load_user_settings()["Render"][
            gui_render.TEXT_IMPORT_SETTINGS_KEY
        ]
        assert saved["columns"] == {
            "frame": "frame",
            "x": "x",
            "y": "y",
            "lpx": "lpx",
            "lpy": "lpy",
        }
