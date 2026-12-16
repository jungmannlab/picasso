"""Pick regions recorded in the metadata of localization files.

Every step on picked localizations records its picks under ``"Picks"``
of its metadata entry; ``io.save_locs`` (and the other HDF5 writers)
store them in the group ``/pick_regions`` and leave a short reference
in ``/metadata`` and the .yaml file, which ``io.load_info`` resolves.
``io.load_picks`` reads them back from the .hdf5 file.

:author: Rafal Kowalewski, 2026
:copyright: Copyright (c) 2026 Jungmann Lab, MPI of Biochemistry
"""

from __future__ import annotations

import json
import os

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml

from picasso import io, legacy, lib, postprocess

PIXELSIZE = 130.0
WIDTH = HEIGHT = 40


@pytest.fixture(autouse=True)
def _yaml_sidecar(monkeypatch):
    """Write the sidecar .yaml, whatever the user settings say; tests
    of the embedded metadata alone patch it off again."""
    monkeypatch.setattr(io, "_save_metadata_in_yaml", lambda: True)


def _locs(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "frame": rng.integers(0, 100, n).astype(np.uint32),
            "x": rng.uniform(0, WIDTH * PIXELSIZE, n),
            "y": rng.uniform(0, HEIGHT * PIXELSIZE, n),
            "photons": np.full(n, 1000.0),
            "sx": np.full(n, 130.0),
            "sy": np.full(n, 130.0),
            "bg": np.ones(n),
            "lpx": np.full(n, 5.0),
            "lpy": np.full(n, 5.0),
            "ellipticity": np.zeros(n),
            "net_gradient": np.ones(n),
        }
    )


def _info() -> list[dict]:
    return [
        {
            "Frames": 100,
            "Width": WIDTH,
            "Height": HEIGHT,
            "Pixelsize": PIXELSIZE,
        }
    ]


def _circles(n: int = 500, seed: int = 1) -> list[tuple[float, float]]:
    rng = np.random.default_rng(seed)
    xy = rng.uniform(500, WIDTH * PIXELSIZE - 500, (n, 2))
    return [(float(x), float(y)) for x, y in xy]


def _picked(tmp_path, picks=None, shape="Circle", size=100.0, name="a"):
    """Save the localizations outside ``picks`` (a step recording the
    picks) and return the path and the metadata saved."""
    picks = _circles() if picks is None else picks
    locs, info = postprocess.remove_locs_in_picks(
        _locs(), _info(), picks=picks, pick_shape=shape, pick_size=size
    )
    path = str(tmp_path / f"{name}.hdf5")
    io.save_locs(path, locs, info)
    return path, info


class TestStorage:
    def test_picks_go_to_their_own_group(self, tmp_path):
        path, info = _picked(tmp_path)
        entry = io.recorded_picks(info)[0]
        with h5py.File(path, "r") as f:
            assert list(f[io._PICKS_GROUP]) == [str(entry)]
            embedded = json.loads(f["metadata"][()])
            stored = json.loads(f[io._PICKS_GROUP][str(entry)][()])
        reference = f"stored in the .hdf5 file (/pick_regions/{entry})"
        assert embedded[entry]["Picks"] == reference
        assert stored == json.loads(json.dumps(info[entry]["Picks"]))

    def test_yaml_holds_one_line_per_step(self, tmp_path):
        path, info = _picked(tmp_path)
        text = open(os.path.splitext(path)[0] + ".yaml").read()
        assert "Picks: stored in the .hdf5 file (/pick_regions/1)" in text
        assert "Centers" not in text
        # the summary of the step stays readable in the .yaml
        documents = list(yaml.safe_load_all(text))
        assert documents[1]["Number of picks"] == 500
        assert documents[1]["Pick diameter (nm)"] == 100.0

    def test_input_metadata_is_not_modified(self, tmp_path):
        _, info = _picked(tmp_path)
        assert isinstance(info[1]["Picks"], dict)

    def test_no_group_without_picks(self, tmp_path):
        path = str(tmp_path / "plain.hdf5")
        io.save_locs(path, _locs(), _info())
        with h5py.File(path, "r") as f:
            assert io._PICKS_GROUP not in f

    def test_dataset_of_the_same_name_keeps_picks_inline(self, tmp_path):
        path = str(tmp_path / "datasets.hdf5")
        info = _info() + [
            {"Picks": io.picks_dict([(1.0, 2.0)], "Circle", 10.0)}
        ]
        table = pd.DataFrame({"x": [1.0]})
        io.save_datasets(path, info, **{io._PICKS_GROUP: table})
        with h5py.File(path, "r") as f:
            assert isinstance(f[io._PICKS_GROUP], h5py.Dataset)
        assert io.load_info(path)[1]["Picks"]["Centers"] == [[1.0, 2.0]]

    def test_identifications_and_datasets_store_picks(self, tmp_path):
        info = _info() + [
            {"Picks": io.picks_dict([(1.0, 2.0)], "Circle", 10.0)}
        ]
        table = pd.DataFrame({"frame": [0], "x": [1.0], "y": [2.0]})
        for name, save in (
            ("ids", lambda p: io.save_identifications(p, table, info)),
            ("groups", lambda p: io.save_datasets(p, info, groups=table)),
        ):
            path = str(tmp_path / f"{name}.hdf5")
            save(path)
            with h5py.File(path, "r") as f:
                assert "1" in f[io._PICKS_GROUP]
            assert io.load_info(path)[1]["Picks"] == info[1]["Picks"]


class TestLoading:
    def test_load_locs_restores_the_picks(self, tmp_path):
        path, info = _picked(tmp_path)
        _, loaded = io.load_locs(path)
        assert loaded[1]["Picks"] == json.loads(json.dumps(info[1]["Picks"]))

    @pytest.mark.parametrize("sidecar", [True, False])
    def test_from_yaml_or_embedded_metadata(self, tmp_path, sidecar):
        path, _ = _picked(tmp_path)
        if not sidecar:
            os.remove(os.path.splitext(path)[0] + ".yaml")
        _, info = io.load_locs(path)
        assert io.recorded_picks(info) == [1]

    def test_load_picks_from_hdf5(self, tmp_path):
        picks = _circles()
        path, _ = _picked(tmp_path, picks)
        loaded, shape, size = io.load_picks(path)
        assert shape == "Circle" and size == 100.0
        np.testing.assert_allclose(loaded, picks)

    def test_picks_survive_derived_files(self, tmp_path):
        path, _ = _picked(tmp_path)
        locs, info = io.load_locs(path)
        info = lib.append_metadata(info, lib.step_info("Something else"))
        derived = str(tmp_path / "derived.hdf5")
        io.save_locs(derived, locs, info)
        os.remove(str(tmp_path / "derived.yaml"))
        _, info = io.load_locs(derived)
        assert io.recorded_picks(info) == [1]
        assert len(io.picks_from_metadata(info)[0]) == 500

    def test_mixed_shapes_round_trip(self, tmp_path):
        picks = [(1000.0, 1000.0), ((2000.0, 2000.0), (2600.0, 2400.0))]
        path, _ = _picked(
            tmp_path, picks, shape=["Circle", "Box"], size=[150.0, None]
        )
        loaded, shape, size = io.load_picks(path)
        assert shape == ["Circle", "Box"]
        assert size == [150.0, None]
        assert loaded[0] == [1000.0, 1000.0]

    def test_unresolved_reference_warns_and_is_kept(self, tmp_path):
        path, _ = _picked(tmp_path)
        with h5py.File(path, "a") as f:
            del f[io._PICKS_GROUP]
        with pytest.warns(UserWarning, match="could not be read"):
            info = io.load_info(path)
        assert info[1]["Picks"].startswith("stored in the .hdf5 file")
        assert io.recorded_picks(info) == []


class TestPicksFromMetadata:
    def _info(self):
        first = io.picks_dict([(1.0, 1.0)], "Circle", 10.0)
        second = io.picks_dict([(2.0, 2.0), (3.0, 3.0)], "Square", 20.0)
        return _info() + [
            {"Picks": first},
            {"Step": "no picks"},
            {"Picks": second},
        ]

    def test_last_step_by_default(self):
        picks, shape, size = io.picks_from_metadata(self._info())
        assert (len(picks), shape, size) == (2, "Square", 20.0)

    def test_entry_selects_the_step(self):
        info = self._info()
        assert io.recorded_picks(info) == [1, 3]
        picks, shape, _ = io.picks_from_metadata(info, entry=1)
        assert (picks, shape) == ([[1.0, 1.0]], "Circle")
        assert io.picks_from_metadata(info, entry=-1)[1] == "Square"

    def test_entry_without_picks_raises(self):
        with pytest.raises(ValueError, match="records no pick regions"):
            io.picks_from_metadata(self._info(), entry=2)
        with pytest.raises(ValueError, match="records no pick regions"):
            io.picks_from_metadata(_info())

    def test_hdf5_without_picks_raises(self, tmp_path):
        path = str(tmp_path / "plain.hdf5")
        io.save_locs(path, _locs(), _info())
        with pytest.raises(ValueError, match="records no pick regions"):
            io.load_picks(path)

    def test_legacy_inline_picks_use_the_metadata_pixelsize(self):
        # Picasso 0.11 recorded the picks inline, in camera pixels
        regions = {"Shape": "Circle", "Centers": [[2.0, 3.0]]}
        regions["Diameter (nm)"] = 100.0
        info = _info() + [{"Picks": regions}]
        picks, _, size = io.picks_from_metadata(info)
        assert picks == [[2.0 * PIXELSIZE, 3.0 * PIXELSIZE]]
        assert size == 100.0
        with pytest.raises(io.MissingPixelsizeError):
            io.picks_from_metadata([{"Picks": regions}])

    def test_info_to_nm_converts_legacy_inline_picks(self):
        regions = {
            "Shape": "Circle",
            "Centers": [[2.0, 3.0]],
            "Diameter (nm)": 100.0,
        }
        info = legacy.info_to_nm([{"Picks": regions}], PIXELSIZE)
        converted = info[0]["Picks"]
        assert converted["Centers"] == [[2.0 * PIXELSIZE, 3.0 * PIXELSIZE]]
        assert converted[io.FORMAT_VERSION_ATTR] == io.FORMAT_VERSION
        # picks in nm are left alone
        current = io.picks_dict([(1.0, 1.0)], "Circle", 10.0)
        assert legacy.info_to_nm([{"Picks": current}], 2.0)[0]["Picks"] == (
            current
        )


class TestSteps:
    def test_api_steps_record_their_picks(self):
        picks = _circles(20)
        _, info = postprocess.remove_locs_in_picks(
            _locs(), _info(), picks=picks, pick_shape="Circle", pick_size=80.0
        )
        loaded, shape, size = io.picks_from_metadata(info)
        np.testing.assert_allclose(loaded, picks)
        assert (shape, size) == ("Circle", 80.0)


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------


@pytest.fixture
def window(qt_offscreen, tmp_path):
    """A Render window holding one channel, with three circular picks."""
    from picasso.gui import render as gui_render

    window = gui_render.Window(plugins_loaded=True)
    path = str(tmp_path / "locs.hdf5")
    window.view.add(path, _locs(), _info(), render_=False)
    window.view._set_picks(
        [(1000.0, 1000.0), (2000.0, 2000.0), (3000.0, 3000.0)],
        "Circle",
        200.0,
    )
    return window


class TestRender:
    def test_saved_picked_locs_record_the_picks(self, window, tmp_path):
        path = str(tmp_path / "picked.hdf5")
        window.view.save_picked_locs(path, 0)
        picks, shape, size = io.load_picks(path)
        assert len(picks) == 3 and (shape, size) == ("Circle", 200.0)
        assert "Centers" not in open(str(tmp_path / "picked.yaml")).read()

    def test_picks_separately_record_their_own_pick(self, window, tmp_path):
        window.view.save_picked_locs_sep(str(tmp_path / "sep.hdf5"), 0)
        picks, _, _ = io.load_picks(str(tmp_path / "sep_1.hdf5"))
        assert picks == [[2000.0, 2000.0]]

    def test_load_pick_regions_from_hdf5(self, window, tmp_path):
        path = str(tmp_path / "picked.hdf5")
        window.view.save_picked_locs(path, 0)
        window.view.clear_picks()
        window.view.load_picks(path)
        assert len(window.view._picks) == 3

    def test_several_steps_ask_which(self, window, tmp_path, monkeypatch):
        from PyQt6 import QtWidgets

        path = str(tmp_path / "picked.hdf5")
        locs, info = postprocess.remove_locs_in_picks(
            _locs(),
            _info(),
            picks=[(500.0, 500.0)],
            pick_shape="Square",
            pick_size=300.0,
        )
        window.view.infos[0] = info
        window.view.save_picked_locs(path, 0)
        asked = {}

        def get_item(parent, title, label, items, current, editable):
            asked["items"] = items
            return items[0], True

        monkeypatch.setattr(QtWidgets.QInputDialog, "getItem", get_item)
        window.view.clear_picks()
        window.view.load_picks(path)
        assert len(asked["items"]) == 2
        assert asked["items"][0].startswith("[1] ")
        assert "1 pick (Square)" in asked["items"][0]
        assert window.view._picks == [[500.0, 500.0]]

    def test_file_without_picks_says_so(self, window, tmp_path, monkeypatch):
        from PyQt6 import QtWidgets

        path = str(tmp_path / "plain.hdf5")
        io.save_locs(path, _locs(), _info())
        shown = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "information",
            lambda *args: shown.append(args[2]),
        )
        window.view.load_picks(path)
        assert "records no pick regions" in shown[0]
        assert len(window.view._picks) == 3  # unchanged

    def test_metadata_dialog_summarizes_and_loads(self, window):
        view = window.view
        view.infos[0] = view.infos[0] + [
            {
                **lib.step_info("Render : Pick"),
                "Picks": io.picks_dict(
                    [(100.0, 100.0)] * 1500, "Circle", 50.0
                ),
            }
        ]
        window.show_metadata()
        dialog = window.metadata_dialog
        section = dialog.tree.topLevelItem(1)
        rows = {
            section.child(i).text(0): section.child(i)
            for i in range(section.childCount())
        }
        row = rows["Picks"]
        assert row.text(1) == "1500 picks (Circle)"
        assert row.childCount() == 0
        dialog.load_picks_requested.emit(0, 1)
        assert len(view._picks) == 1500
        dialog.close()


def test_picks_summary_of_mixed_shapes():
    from picasso import lib_qt

    regions = io.picks_dict(
        [(1.0, 1.0), ((0.0, 0.0), (5.0, 5.0))], ["Circle", "Box"], [3, None]
    )
    assert lib_qt.picks_summary(regions) == "2 picks (different shapes)"
