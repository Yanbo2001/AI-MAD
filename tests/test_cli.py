"""Check which data are used for model evaluation and for each round of steel design."""

import json

import numpy as np
import pandas as pd
import pytest

from ai_mad import cli, data
from ai_mad.data import DATA
from ai_mad.sdi import score


def test_notebook_log_restores_tensorflow_handlers_between_tasks(tmp_path):
    import tensorflow as tf

    logger = tf.get_logger()
    handlers, propagate = logger.handlers, logger.propagate
    path = tmp_path / "training.log"
    with cli.notebook_log(path):
        print("first task")
        logger.warning("first diagnostic")
    assert logger.handlers is handlers and logger.propagate == propagate
    with pytest.raises(RuntimeError, match="interrupted"), cli.notebook_log(path):
        logger.warning("second diagnostic")
        raise RuntimeError("interrupted")
    assert logger.handlers is handlers and logger.propagate == propagate
    assert path.read_text(encoding="utf-8").splitlines() == [
        "first task", "first diagnostic", "second diagnostic",
    ]


@pytest.mark.parametrize("number, count", [(1, 333), (2, 335), (3, 336), (4, 338)])
def test_round_inputs_use_only_past_feedback(tmp_path, number, count):
    training = cli.round_inputs(number, tmp_path)
    assert len(training) == count
    assert not (tmp_path / "test_dataset.csv").exists()
    alloys = pd.read_csv(cli.REFERENCE / "experimental_alloys.csv", dtype=dict.fromkeys(cli.ELEMENTS, float))
    joined = alloys.merge(training, on=cli.ELEMENTS, suffixes=("_reported", "_training"))
    assert joined.alloy.tolist() == alloys.loc[alloys["round"] < number, "alloy"].tolist()
    np.testing.assert_array_equal(joined.SDI_training, joined.SDI_reported)
    metadata = json.loads((tmp_path / "calibration.json").read_text())
    assert metadata["stage"] == "design"
    assert metadata["n_measurements"] == 1373
    np.testing.assert_allclose([metadata["a"], metadata["b"]], [193.479246, 12.044728], atol=1e-6, rtol=0)


def test_measured_sdi_uses_full_database_scale(tmp_path):
    cli.round_inputs(1, tmp_path)
    scale = json.loads((tmp_path / "calibration.json").read_text())
    records = pd.read_csv(DATA / "raw/steel/literature_data_high-strength steels.csv")
    assert round(score(records, scale).max(), 2) == 11.67
    conditions = pd.read_csv(cli.REFERENCE / "processing_conditions.csv").rename(
        columns={"mean_uts_mpa": "UTS", "mean_ue_percent": "UE"}
    )
    assert conditions.groupby("alloy").size().tolist() == [31, 15, 9, 12, 21]
    calculated = score(conditions, scale)
    # The printed property means have two decimal places and SDI has four.
    tolerance = 0.005 / scale["a"] + 0.005 / scale["b"] + 0.00005
    np.testing.assert_allclose(calculated, conditions.reported_sdi, rtol=0, atol=tolerance)
    assert round(calculated.max(), 2) == 12.58
    assert round((conditions.UTS * conditions.UE / 1000).max()) == 92
    alloys = pd.read_csv(cli.REFERENCE / "experimental_alloys.csv").set_index("alloy")
    means = conditions.groupby("alloy").reported_sdi.mean()
    np.testing.assert_allclose(means, alloys.SDI, atol=0.00005, rtol=0)


def test_custom_feedback_checks_order_and_scale(tmp_path):
    path = tmp_path / "measured.csv"
    with pytest.raises(ValueError, match="one feedback"):
        cli.round_inputs(3, tmp_path, [path])
    for column, value in (("round", "2"), ("protocol", "evaluation")):
        path.write_text(f"C,Mn,Al,Si,Fe,SDI,{column}\n1,23,0,0,76,10.9,{value}\n")
        with pytest.raises(ValueError):
            cli.round_inputs(2, tmp_path, [path])


@pytest.mark.parametrize("stage, protocol, valid", [
    ("design", None, True), (None, "design", True), ("design", "design", True),
    (None, None, False), ("evaluation", None, False), ("evaluation", "design", False),
    ("design", "evaluation", False), ("", "design", False),
])
def test_feedback_requires_an_unambiguous_design_scale(tmp_path, stage, protocol, valid):
    feedback = pd.read_csv(cli.REFERENCE / "experimental_alloys.csv").iloc[:2].copy()
    for key, label in (("stage", stage), ("protocol", protocol)):
        if label is not None:
            feedback[key] = ["design", label]
    path = tmp_path / "round1.csv"
    feedback.to_csv(path, index=False)
    output = tmp_path / "round2"
    if valid:
        expected = cli.round_inputs(2, tmp_path / "reference")
        pd.testing.assert_frame_equal(cli.round_inputs(2, output, [path]), expected)
    else:
        with pytest.raises(ValueError, match="design-scale"):
            cli.round_inputs(2, output, [path])
        assert not (output / "training_dataset.csv").exists()


@pytest.mark.parametrize("split", ["train", "test"])
def test_changed_split_does_not_overwrite_run_inputs(tmp_path, monkeypatch, split):
    data.prepare("steel", tmp_path)
    (tmp_path / "models").mkdir()
    before = {p: p.read_bytes() for p in tmp_path.glob("*.*")}
    read = data._read_split

    def changed(config, part):
        rows = read(config, part)
        if part == split:
            rows.loc[0, "UTS"] += 1
        return rows

    monkeypatch.setattr(data, "_read_split", changed)
    with pytest.raises(ValueError, match="new output directory"):
        data.prepare("steel", tmp_path)
    assert all(p.read_bytes() == contents for p, contents in before.items())


def test_resume_checks_the_final_design_table(tmp_path):
    output = tmp_path / "round2"
    training = cli.round_inputs(2, output)
    (output / "models").mkdir()
    pd.testing.assert_frame_equal(cli.round_inputs(2, output), training)
    with pytest.raises(ValueError, match="training_dataset.csv"):
        cli.round_inputs(1, output)
    pd.testing.assert_frame_equal(pd.read_csv(output / "training_dataset.csv"), training)


@pytest.mark.parametrize("args", [
    ["evaluate", "--target", "UE", "--system", "sixteen_elements"],
    ["evaluate", "--protocol", "original"],
    ["design", "--round", "4"],
    ["customize", "--system", "nine_elements"],
    ["demo", "--paper-round", "2"],
    ["reproduce", "--system", "steel"],
])
def test_invalid_or_superseded_options_fail_before_training(args):
    with pytest.raises(SystemExit):
        cli.main(args)


@pytest.mark.parametrize("target, run", [("SDI", "quick-seed42-full-reference"), ("UE", "quick-seed42")])
def test_new_sdi_runs_do_not_overwrite_previous_labels(monkeypatch, tmp_path, target, run):
    monkeypatch.setattr(cli, "train", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "evaluate", lambda *args, **kwargs: {})
    base = tmp_path / "evaluation" / "steel" / target
    previous = base / "quick-seed42" / "training_dataset.csv"
    if target == "SDI":
        previous.parent.mkdir(parents=True)
        previous.write_text("previous")
    cli.evaluate_system("steel", target, quick=True, output=tmp_path)
    assert (base / run / "training_dataset.csv").is_file()
    if target == "SDI":
        assert previous.read_text() == "previous"


def test_quick_and_full_route_to_separate_stages(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(cli, "evaluate_system", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr(cli, "design_steel", lambda *a, **k: calls.append((a, k)))
    cli.main(["evaluate", "--system", "all", "--target", "UTS", "--output", str(tmp_path)])
    assert [args for args, _ in calls] == [(s, "UTS") for s in cli.CONTROL_SYSTEMS]
    assert all(not kwargs["quick"] for _, kwargs in calls)
    calls.clear()
    cli.main(["demo"])
    assert calls[0][0] == ("steel",) and calls[0][1]["quick"]
    assert calls[1][0] == (1,) and calls[1][1]["short_search"]
    cli.main(["customize", "--quick"])
    assert calls[-1][0] == (4,) and calls[-1][1]["quick"]
