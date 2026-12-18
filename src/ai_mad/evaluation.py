"""Evaluate predictions for the test set and, if supplied, the training set."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_config
from .models import load_predictor, run_identity


def regression_metrics(observed, predicted):
    """Use percent units for MAPE and JSON null for undefined statistics."""
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if observed.ndim != 1 or observed.shape != predicted.shape or not observed.size:
        raise ValueError("Expected two nonempty 1D arrays of equal length")
    if not np.isfinite(observed).all() or not np.isfinite(predicted).all():
        raise ValueError("Observed and predicted values must be finite")
    errors = predicted - observed
    mse = np.mean(errors**2)
    variance = np.var(observed)
    return {
        "mae": float(np.mean(np.abs(errors))),
        "mape": float(100 * np.mean(np.abs(errors / observed))) if np.all(observed) else None,
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "pearson_r2": (
            float(np.corrcoef(observed, predicted)[0, 1] ** 2)
            if np.ptp(observed) and np.ptp(predicted) else None
        ),
        "r2": float(1 - mse / variance) if variance else None,
    }


def evaluate(system, test_df, output: Path, *, target="SDI", predict=None, train_df=None):
    """Compare predicted SDI with the mean SDI for each composition. For UTS and UE, compare predictions with individual tensile measurements."""
    run_identity(system, target, "evaluation", None)
    output = Path(output)
    features = load_config(system)["features"]
    columns = [*features, target]
    if list(test_df.columns) != columns:
        raise ValueError(f"Expected test columns {columns}")
    if train_df is not None:
        if list(train_df.columns) != columns:
            raise ValueError(f"Expected training columns {columns}")
        train_keys = pd.MultiIndex.from_frame(train_df[features].round(8))
        test_keys = pd.MultiIndex.from_frame(test_df[features].round(8))
        if train_keys.isin(test_keys).any():
            raise ValueError("Training and test compositions must be disjoint.")
    if predict is None:
        predict = load_predictor(system, output, target=target)
    predicted = f"predicted_{target.lower()}"
    output.mkdir(parents=True, exist_ok=True)

    def write_predictions(frame, split):
        mean, std = predict(frame[features].to_numpy())
        metrics = regression_metrics(frame[target], mean)
        frame.assign(**{predicted: mean}, std=std).to_csv(
            output / f"{split}_predictions.csv", index=False
        )
        (output / f"{split}_metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return metrics

    if train_df is not None:
        write_predictions(train_df, "training")
    return write_predictions(test_df, "test")
