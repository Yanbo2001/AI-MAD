"""Check the training and test sets, reference groups and SDI coefficients for model evaluation and steel design."""

import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from ai_mad import data
from ai_mad.sdi import PROPERTIES, calibrate, score


@pytest.mark.parametrize(
    "system, n_train, n_test, n_reference, a, b",
    [
        ("steel", 266, 67, 205, 184.94662493, 11.51306864),
        ("nine_elements", 586, 147, 415, 189.09219136, 13.52118019),
        ("nine_elements_without_steel", 320, 80, 210, 177.50985110, 14.39912721),
        ("sixteen_elements", 669, 168, 438, 194.07114096, 13.45546301),
    ],
)
def test_evaluation(tmp_path, system, n_train, n_test, n_reference, a, b):
    config = data.load_config(system)
    features = config["features"]
    train, test = data.prepare(system, tmp_path)
    assert (len(train), len(test)) == (n_train, n_test)
    assert list(train) == list(test) == features + ["SDI"]
    assert not pd.concat([train, test])[features].duplicated().any()
    meta = json.loads((tmp_path / "calibration.json").read_text())
    assert meta["stage"] == "evaluation"
    assert meta["n_measurements"] == config["measurements"]["train"]
    assert meta["n_reference_measurements"] == n_reference
    assert meta["orientation_source"] == "complete_reference_sheets"
    sizes = meta["reference_group_sizes"]
    if system != "steel":
        assert sizes["CoCrNi"] == 49
    if system != "nine_elements_without_steel":
        assert [sizes[f"Group {i}"] for i in range(1, 7)] == [19, 128, 11, 11, 16, 20]
    assert ("VCoNi" in sizes) == (system == "sixteen_elements")
    np.testing.assert_allclose([meta["a"], meta["b"]], [a, b], atol=1e-8, rtol=0)

    archive = data.DATA / "processed" / system
    for split, filename in [("train", "training_dataset.csv"), ("test", "test_dataset.csv")]:
        source = data._read_split(config, split)
        labeled = pd.read_csv(archive / f"literature_data_SDI_{config['literature']}_{split}.csv")
        pd.testing.assert_frame_equal(labeled.drop(columns="SDI"), source, check_dtype=False)
        np.testing.assert_allclose(labeled["SDI"], score(source, meta), atol=1e-8, rtol=0)
        means = labeled.groupby(features, as_index=False)["SDI"].mean()
        for folder in (archive, tmp_path):
            pd.testing.assert_frame_equal(
                pd.read_csv(folder / filename), means, check_dtype=False, atol=1e-8, rtol=0
            )


@pytest.mark.parametrize("system", data.SYSTEMS)
def test_splits_partition_the_literature(system):
    cfg = data.load_config(system)
    source = data.DATA / "raw" / system / f"literature_data_{cfg['literature']}.csv"
    parts = pd.concat([data._read_split(cfg, split) for split in ("train", "test")])
    full = pd.read_csv(source)[parts.columns]

    def records(table):
        return Counter(table.round(8).itertuples(index=False, name=None))

    assert records(parts) == records(full)


@pytest.mark.parametrize("system", ["steel", "nine_elements", "sixteen_elements"])
def test_steel_mass_balance(system):
    workbook = data.DATA / "raw" / system / "Data for SDI calculation.xlsx"
    steel = pd.read_excel(workbook, sheet_name="Group 1")
    balance = 100 - steel[["Fe", "C", "Al", "Si"]].sum(axis=1)
    np.testing.assert_allclose(steel["Mn"], balance, atol=1e-10, rtol=0)
    np.testing.assert_allclose(steel["Mn"].iloc[:8], [0.15] + [0.17] * 7)


@pytest.mark.parametrize("system", ["nine_elements", "sixteen_elements"])
def test_expanded_steel_tables_use_atomic_percent(system):
    raw = data.DATA / "raw"
    steel = pd.read_csv(raw / "steel/literature_data_high-strength steels.csv")
    expanded = pd.read_csv(raw / system / "literature_data_high-strength steels_at%.csv")
    mass = pd.Series({"C": 12.011, "Mn": 54.938, "Al": 26.982, "Si": 28.085, "Fe": 55.845})
    moles = steel[mass.index].div(mass)
    expected = moles.div(moles.sum(axis=1), axis=0).mul(100).join(steel[PROPERTIES])
    # The exports differ in row order and round tensile measurements to six decimals.
    columns = list(expected)
    np.testing.assert_allclose(
        expanded[columns].sort_values(columns), expected.sort_values(columns), atol=1e-6, rtol=0
    )


def test_reference_data_are_used_directly_without_csv_matching():
    train = pd.DataFrame({"UTS": [800, 900, 1000], "UE": [41, 35, 22]})
    # None of these pairs or concentrations needs to coincide with a CSV row.
    sheet = pd.DataFrame({
        "Co": [33.33, 33.30, 33.34],
        "UTS": [821.378862522026, 950, 1050],
        "UE": [54, 38, 32],
    })
    expected = calibrate(train, {"group": sheet[PROPERTIES]}, stage="evaluation")
    sheet["Co"] += 0.01
    assert calibrate(train, {"group": sheet}, stage="evaluation") == expected
    sheet.loc[0, "UE"] += 10
    changed = calibrate(train, {"group": sheet}, stage="evaluation")
    assert changed["a"] != pytest.approx(expected["a"])
    assert changed["b"] != pytest.approx(expected["b"])


@pytest.mark.parametrize("system", data.SYSTEMS)
def test_changing_test_csv_alone_leaves_reference_sheets_fixed(tmp_path, monkeypatch, system):
    train, test = data.prepare(system, tmp_path)
    metadata = json.loads((tmp_path / "calibration.json").read_text())
    read_split = data._read_split

    def perturb(config, split):
        frame = read_split(config, split)
        if split == "test":
            frame["UTS"] += 100
            frame["UE"] += 2
        return frame

    monkeypatch.setattr(data, "_read_split", perturb)
    new_train, new_test = data.prepare(system, tmp_path)
    assert json.loads((tmp_path / "calibration.json").read_text()) == metadata
    pd.testing.assert_frame_equal(train, new_train)
    np.testing.assert_allclose(new_test.SDI - test.SDI, 100 / metadata["a"] + 2 / metadata["b"])


@pytest.mark.parametrize("system", data.CONTROL_SYSTEMS)
@pytest.mark.parametrize("target", PROPERTIES)
def test_control_measurements_keep_composition_split(tmp_path, system, target):
    cfg = data.load_config(system)
    features = cfg["features"]
    train, test = data.prepare(system, tmp_path, target=target)
    for split, frame, name in [("train", train, "training_dataset.csv"), ("test", test, "test_dataset.csv")]:
        raw = data._read_split(cfg, split)
        pd.testing.assert_frame_equal(frame, raw[features + [target]])
        assert len(frame) == cfg["measurements"][split]
        mean_inputs = pd.read_csv(data.DATA / "processed" / system / name)[features]
        keys = frame[features].drop_duplicates().sort_values(features).reset_index(drop=True)
        pd.testing.assert_frame_equal(keys, mean_inputs, check_dtype=False)
    assert not (tmp_path / "calibration.json").exists()


def test_design_uses_full_database(tmp_path, monkeypatch):
    def reject_split(*args):
        pytest.fail("Steel design must use the complete database")

    monkeypatch.setattr(data, "_read_split", reject_split)
    training = data.prepare_design(tmp_path)
    meta = json.loads((tmp_path / "calibration.json").read_text())
    assert meta["stage"] == "design"
    assert meta["n_measurements"] == 1373 and meta["n_reference_measurements"] == 205
    np.testing.assert_allclose(
        [meta["a"], meta["b"]], [193.47924608, 12.04472764], atol=1e-8, rtol=0
    )
    assert len(training) == 333 and not (tmp_path / "test_dataset.csv").exists()
    cfg = data.load_config("steel")
    full = pd.read_csv(data.DATA / "raw/steel" / f"literature_data_{cfg['literature']}.csv")
    full["SDI"] = score(full, meta)
    pd.testing.assert_frame_equal(training, full.groupby(cfg["features"], as_index=False)["SDI"].mean())
    assert full.SDI.max() == pytest.approx(11.67, abs=0.005)
    alloy_4 = pd.DataFrame({"UTS": [1238.65], "UE": [74.44]})
    assert score(alloy_4, meta).iloc[0] == pytest.approx(12.5825, abs=0.0005)


def test_guardrails(tmp_path):
    with pytest.raises(ValueError, match="controls"):
        data.prepare("nine_elements", tmp_path, target="UTS")
    with pytest.raises(ValueError, match="target"):
        data.prepare("steel", tmp_path, target="XX")
    with pytest.raises(ValueError, match="outside"):
        data.prepare("steel", data.DATA / "processed/steel")
    with pytest.raises(ValueError, match="Unknown alloy"):
        data.load_config("../steel")
