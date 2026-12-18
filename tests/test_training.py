"""Test the network architectures, selection of one network per fold and prediction errors on the test set."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai_mad.data import load_config
from ai_mad.evaluation import evaluate, regression_metrics
from ai_mad.models import (
    CHECKPOINT_FORMAT, build_model, checkpoint_info, load_predictor,
    load_weights, manifest_hash, model_inputs, save_weights,
)
from ai_mad.training import (
    _best_attempt, _composition_folds, _folds, _settings, _validation_score,
    _verify_cuda_ensemble, train,
)


DATA = Path(__file__).resolve().parents[1] / "data" / "processed"


def test_carbon_scaling_preserves_raw_values():
    steel = np.array([[1.2, 23, 0, 0, 75.8]])
    inputs = model_inputs(load_config("steel"), steel)
    np.testing.assert_allclose(inputs[0, :, 0], [12, 23, 0, 0, 75.8])
    assert steel[0, 0] == 1.2
    nine = np.arange(9).reshape(1, 9)
    np.testing.assert_array_equal(model_inputs(load_config("nine_elements"), nine)[..., 0], nine)


@pytest.mark.parametrize("system, width, pools, dense", [
    ("steel", 5, 0, [128, 64, 32, 1]),
    ("nine_elements", 9, 1, [64, 1]),
    ("nine_elements_without_steel", 9, 1, [64, 1]),
    ("sixteen_elements", 16, 2, [128, 64, 32, 1]),
])
def test_architectures(system, width, pools, dense):
    layers = pytest.importorskip("tensorflow").keras.layers
    config = load_config(system)
    model = build_model(config)
    assert model.input_shape == (None, width, 1)
    filters = [layer.filters for layer in model.layers if isinstance(layer, layers.Conv1D)]
    assert filters == ([64, 32, 16, 8, 4] if width == 5 else [64, 32, 16, 8])
    dropout = [layer.rate for layer in model.layers if isinstance(layer, layers.Dropout)]
    assert dropout == ([] if width == 5 else [0.2, 0.2, 0.2])
    assert any(isinstance(layer, layers.LayerNormalization) for layer in model.layers) == (width == 5)
    assert sum(isinstance(layer, layers.MaxPooling1D) for layer in model.layers) == pools
    assert [layer.units for layer in model.layers if isinstance(layer, layers.Dense)] == dense


@pytest.mark.parametrize("system, expected", [
    ("steel", (128, 500, None)),
    ("nine_elements", (32, 1000, 400)),
    ("nine_elements_without_steel", (32, 1000, 400)),
    ("sixteen_elements", (32, 500, 200)),
])
def test_fit_settings(system, expected):
    for demo in (False, True):
        settings = _settings(system, demo)
        assert (settings["batch_size"], settings["patience"], settings["lr_patience"]) == expected
        assert settings["model"] == load_config(system)["model"]


def test_checkpoints_reject_legacy_or_mismatched_metadata(tmp_path):
    config = _settings("steel", demo=False)
    current = manifest_hash(config)
    config["model"]["feature_scales"]["C"] = 1
    changed = manifest_hash(config)
    assert current != changed
    (tmp_path / "member_000.npz").write_bytes(b"invalid")
    record = tmp_path / "member_000.json"
    for info in ({"member": 0}, {"member": 0, "manifest_sha256": changed},
                 {"member": 1, "manifest_sha256": current}):
        record.write_text(json.dumps(info))
        with pytest.raises(ValueError, match="different training run or fold"):
            checkpoint_info(tmp_path, 0, current)


def test_repeated_folds_are_disjoint_and_reproducible():
    settings = _settings("steel", demo=False)
    folds = list(_folds(266, settings, seed=42))
    assert len(folds) == 100 and settings["attempts"] == 6
    for start in range(0, 100, 5):
        held_out = np.concatenate([rows for _, rows in folds[start:start + 5]])
        np.testing.assert_array_equal(np.sort(held_out), np.arange(266))
    for (fit, validation), (_, repeated) in zip(folds, _folds(266, settings, seed=42)):
        assert not np.intersect1d(fit, validation).size
        np.testing.assert_array_equal(validation, repeated)


def test_candidate_selection_keeps_first_tie_and_ranks_constants_last():
    observed = np.arange(5)
    scores = [_validation_score(y, observed) for y in (np.ones(5), observed, -observed)]
    assert scores == [None, 1.0, 1.0]
    assert _best_attempt([{"validation_pearson_r2": value} for value in scores]) == 1


def test_cuda_reuse_requires_matching_inputs_and_complete_folds(tmp_path):
    settings = {"demo": False, "training_sha256": "original", "attempts": 2, "seed": 42, "epochs": 5000}
    requested = dict(settings, tensorflow="2")
    saved = dict(settings, backend="torch")
    folds = [(np.array([0, 2]), np.array([1, 3]))]
    with pytest.raises(ValueError, match="changed"):
        _verify_cuda_ensemble(tmp_path, saved, dict(requested, training_sha256="changed"), folds)
    with pytest.raises(ValueError, match="Incomplete"):
        _verify_cuda_ensemble(tmp_path, saved, requested, folds)

    weights = tmp_path / "member_000.npz"
    np.savez(weights, np.ones(1, dtype=np.float32))
    info = {
        "member": 0, "manifest_sha256": manifest_hash(saved),
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "attempts": [
            {"seed": 42 + i, "epochs": 700, "best_epoch": 200, "validation_mse": 0.5,
             "validation_pearson_r2": score}
            for i, score in enumerate([0.6, 0.8])
        ],
        "selected_attempt": 1, "validation_rows": [1, 3],
    }
    record = weights.with_suffix(".json")
    record.write_text(json.dumps(info))
    _verify_cuda_ensemble(tmp_path, saved, requested, folds)
    for change in ({"validation_rows": [0, 2]}, {"selected_attempt": 0}, {"attempts": []}):
        record.write_text(json.dumps({**info, **change}))
        with pytest.raises(ValueError, match="Incompatible"):
            _verify_cuda_ensemble(tmp_path, saved, requested, folds)
    for change in ({"seed": 712}, {"epochs": 199}, {"validation_pearson_r2": 1.2}):
        trials = [dict(info["attempts"][0], **change), info["attempts"][1]]
        record.write_text(json.dumps({**info, "attempts": trials}))
        with pytest.raises(ValueError, match="Invalid candidate"):
            _verify_cuda_ensemble(tmp_path, saved, requested, folds)


@pytest.mark.parametrize("system", ["steel", "nine_elements_without_steel"])
def test_control_folds_match_sdi_by_composition(system):
    config = load_config(system)
    features = config["features"]
    raw = next((DATA.parent / "splits" / system).glob("*_train.csv"))
    rows = pd.read_csv(raw)[features].to_numpy()
    sdi = pd.read_csv(DATA / system / "training_dataset.csv")[features].to_numpy()
    # Reordering repeated measurements cannot change a composition's fold.
    shuffled = np.random.default_rng(42).permutation(rows)
    settings = _settings(system, demo=False)
    splits = [_composition_folds(x, settings, 42) for x in (sdi, rows, shuffled)]
    def keys(values):
        return set(map(tuple, np.round(values, 8)))
    for sdi_fold, uts_fold, ue_fold in zip(*splits, strict=True):
        expected = keys(sdi[sdi_fold[1]])
        for values, (fit, validation) in [(rows, uts_fold), (shuffled, ue_fold)]:
            assert keys(values[validation]) == expected
            assert expected.isdisjoint(keys(values[fit]))
            assert len(fit) + len(validation) == len(values)


@pytest.mark.parametrize("target", ["UTS", "UE"])
def test_control_reports_individual_tensile_measurements(tmp_path, target):
    features = load_config("steel")["features"]
    train_df, test_df = [
        pd.read_csv(next((DATA.parent / "splits/steel").glob(f"*_{part}.csv")))[features + [target]]
        for part in ("train", "test")
    ]

    def predict(values):
        return np.full(len(values), 5.0), np.full(len(values), 0.5)

    metrics = evaluate("steel", test_df, tmp_path, target=target, predict=predict, train_df=train_df)
    assert metrics["mae"] == pytest.approx((test_df[target] - 5).abs().mean())
    for split, frame in [("training", train_df), ("test", test_df)]:
        saved = json.loads((tmp_path / f"{split}_metrics.json").read_text())
        assert saved["mae"] == pytest.approx((frame[target] - 5).abs().mean())
        result = pd.read_csv(tmp_path / f"{split}_predictions.csv")
        pd.testing.assert_frame_equal(result[features + [target]], frame)
        assert (result[f"predicted_{target.lower()}"] == 5.0).all()
        assert (result["std"] == 0.5).all()
    with pytest.raises(ValueError, match="disjoint"):
        evaluate("steel", train_df, tmp_path, target=target, predict=predict, train_df=train_df)


def test_invalid_target_and_design_scope_rejected_before_fitting(tmp_path):
    with pytest.raises(ValueError, match="controls require"):
        train("sixteen_elements", None, tmp_path, target="UE")
    with pytest.raises(ValueError, match="Design requires"):
        train("steel", None, tmp_path, stage="design", target="UTS", round_number=1)
    with pytest.raises(ValueError, match="no design round"):
        load_predictor("steel", tmp_path, round_number=1)


def test_numeric_weights_round_trip_without_model_deserialization(tmp_path, monkeypatch):
    tf = pytest.importorskip("tensorflow")
    config = load_config("steel")
    model = build_model(config)
    path = tmp_path / "member_000.npz"
    save_weights(model, path)
    with np.load(path, allow_pickle=False) as arrays:
        for i, expected in enumerate(model.get_weights()):
            np.testing.assert_array_equal(arrays[f"arr_{i}"], expected)

    def reject(*args, **kwargs):
        pytest.fail("Checkpoint restoration must not deserialize a model")

    monkeypatch.setattr(tf.keras.models, "load_model", reject)
    restored = build_model(config)
    load_weights(restored, path)
    for before, after in zip(model.get_weights(), restored.get_weights(), strict=True):
        np.testing.assert_array_equal(before, after)
    with pytest.raises(ValueError, match="checksum"):
        load_weights(restored, path, sha256="0" * 64)
    (tmp_path / "member_000.keras").write_bytes(b"legacy")
    with pytest.raises(ValueError, match="Incompatible checkpoint format"):
        checkpoint_info(tmp_path, 0, "unused")


@pytest.mark.parametrize("case", ["shape", "dtype", "nonfinite", "object", "extra", "compressed"])
def test_malformed_checkpoint_never_updates_model(tmp_path, case):
    class Model:
        def get_weights(self):
            return [np.zeros((2, 3), dtype=np.float32)]

        def set_weights(self, arrays):
            pytest.fail("Invalid archive reached set_weights")

    path = tmp_path / "weights.npz"
    weights = Model().get_weights()
    if case == "shape":
        weights[0] = weights[0].reshape(3, 2)
    elif case == "dtype":
        weights[0] = weights[0].astype(np.int32)
    elif case == "nonfinite":
        weights[0][0, 0] = np.nan
    elif case == "object":
        weights[0] = weights[0].astype(object)
    elif case == "extra":
        weights.append(weights[0])
    writer = np.savez_compressed if case == "compressed" else np.savez
    writer(path, *weights)
    with pytest.raises(ValueError):
        load_weights(Model(), path)


def test_metrics_distinguish_correlation_and_accuracy():
    metrics = regression_metrics([1, 2, 3], [2, 3, 4])
    assert metrics["pearson_r2"] == pytest.approx(1)
    assert metrics["r2"] == pytest.approx(-0.5)
    assert metrics["mape"] == pytest.approx(100 * (1 + 0.5 + 1 / 3) / 3)
    assert metrics["mae"] == metrics["mse"] == metrics["rmse"] == 1
    degenerate = regression_metrics([0, 0], [1, 1])
    assert all(degenerate[key] is None for key in ("pearson_r2", "r2", "mape"))


def test_demo_checkpoints_and_test_predictions(tmp_path):
    pytest.importorskip("tensorflow")
    training = pd.read_csv(DATA / "steel" / "training_dataset.csv")
    test = pd.read_csv(DATA / "steel" / "test_dataset.csv")
    manifest = train("steel", training, tmp_path, demo=True)
    assert manifest["target"] == "SDI"
    assert manifest["stage"] == "evaluation" and manifest["round_number"] is None
    with pytest.raises(ValueError, match="Incompatible ensemble"):
        load_predictor("steel", tmp_path, target="UE")
    with pytest.raises(ValueError, match="Incompatible ensemble"):
        load_predictor("steel", tmp_path, stage="design", round_number=1)
    assert manifest["model"] == load_config("steel")["model"]
    assert manifest["checkpoint_format"] == CHECKPOINT_FORMAT
    assert manifest["keras"] == pytest.importorskip("keras").__version__
    checkpoints = sorted((tmp_path / "models").glob("*.npz"))
    assert len(checkpoints) == 2
    first_mtime = checkpoints[0].stat().st_mtime_ns
    first_prediction = load_predictor("steel", tmp_path)(test.iloc[:, :-1].to_numpy())
    checkpoints[1].unlink()
    with pytest.raises(FileNotFoundError, match="Resume training"):
        load_predictor("steel", tmp_path)
    train("steel", training, tmp_path, demo=True)
    assert first_mtime == checkpoints[0].stat().st_mtime_ns
    metrics = evaluate("steel", test, tmp_path)
    assert json.loads((tmp_path / "test_metrics.json").read_text()) == metrics
    predictions = pd.read_csv(tmp_path / "test_predictions.csv")
    assert len(predictions) == 67
    np.testing.assert_allclose(predictions["predicted_sdi"], first_prediction[0], atol=1e-6)
    np.testing.assert_allclose(predictions["std"], first_prediction[1], atol=1e-6)
    with pytest.raises(ValueError, match="configuration or data changed"):
        train("steel", training, tmp_path, demo=True, seed=9)
    metadata = tmp_path / "models" / "training.json"
    for field, value in [("keras", "3.8.0"), ("checkpoint_format", "legacy")]:
        metadata.write_text(json.dumps({**manifest, field: value}))
        with pytest.raises(ValueError, match="Incompatible"):
            load_predictor("steel", tmp_path)
        with pytest.raises(ValueError, match="Incompatible"):
            train("steel", training, tmp_path, demo=True)
    manifest.pop("model")
    metadata.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Incompatible ensemble"):
        load_predictor("steel", tmp_path)
    with pytest.raises(ValueError, match="configuration or data changed"):
        train("steel", training, tmp_path, demo=True)
