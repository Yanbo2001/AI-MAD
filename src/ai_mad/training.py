"""Train neural networks for model evaluation or steel design, grouping tensile measurements by chemical composition."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np

from .data import load_config
from .models import (
    build_model,
    check_compatibility,
    checkpoint_info,
    checkpoint_versions,
    manifest_hash,
    model_inputs,
    run_identity,
    save_weights,
)


def _settings(system, demo):
    config = load_config(system)
    return {
        "features": config["features"],
        "units": config["units"],
        "model": config["model"],
        **config["fit"],
        "folds": 2 if demo else 5,
        "repeats": 1 if demo else 20,
        "attempts": 1 if demo else 6,
        "epochs": 20 if demo else 5000,
    }


def _folds(size, settings, seed):
    """Shuffle unique composition indices once per repeat."""
    rng = random.Random(seed)
    count = settings["folds"]
    rows = np.arange(size)
    for _ in range(settings["repeats"]):
        shuffled = rows.copy()
        rng.shuffle(shuffled)
        for fold in range(count):
            start = round(fold * size / count)
            end = round((fold + 1) * size / count)
            validation = shuffled[start:end]
            yield np.setdiff1d(rows, validation), validation


def _composition_folds(compositions, settings, seed):
    """Keep all tensile measurements for the same chemical composition in the same cross-validation fold.

    Sorting unique compositions before shuffling gives the same assignments
    for the SDI means and the individual UTS and UE measurements.
    """
    unique, groups = np.unique(compositions, axis=0, return_inverse=True)
    if len(unique) < 2 * settings["folds"]:
        raise ValueError("Training requires at least two unique compositions per fold.")
    for _, validation in _folds(len(unique), settings, seed):
        held_out = np.isin(groups, validation)
        yield np.flatnonzero(~held_out), np.flatnonzero(held_out)


def _validation_score(predictions, observed):
    """Rank candidates by squared Pearson correlation, with constants last."""
    if not np.ptp(predictions) or not np.ptp(observed):
        return None
    return round(float(np.corrcoef(predictions, observed)[0, 1] ** 2), 6)


def _best_attempt(attempts):
    scores = [a["validation_pearson_r2"] for a in attempts]
    return max(range(len(scores)), key=lambda i: -1 if scores[i] is None else scores[i])


def _check_cuda_member(record, manifest, member, validation):
    """Check the fold, initialization sequence and selection before reusing its weights."""
    if record is None:
        raise ValueError("Incomplete CUDA ensemble. Resume training with scripts/train_cuda.py.")
    attempts = record.get("attempts", [])
    count = manifest["attempts"]
    if record.get("validation_rows") != validation.tolist() or len(attempts) != count:
        raise ValueError(f"Incompatible validation fold or candidate count for member {member}.")
    first_seed = manifest["seed"] + member * count
    for i, trial in enumerate(attempts):
        score = trial.get("validation_pearson_r2")
        if (
            trial.get("seed") != first_seed + i
            or not 1 <= trial.get("best_epoch", 0) <= trial.get("epochs", 0) <= manifest["epochs"]
            or not 0 <= trial.get("validation_mse", np.inf) < np.inf
            or "validation_pearson_r2" not in trial
            or (score is not None and not 0 <= score <= 1)
        ):
            raise ValueError(f"Invalid candidate record for member {member}, attempt {i}.")
    if record.get("selected_attempt") != _best_attempt(attempts):
        raise ValueError(f"Incompatible candidate selection for member {member}.")


def _fit_candidate(settings, seed, x, y, fit_rows, validation):
    from tensorflow import keras

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = build_model(settings)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=settings["patience"], restore_best_weights=True
        )
    ]
    if settings["lr_patience"] is not None:
        callbacks.append(keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=settings["lr_patience"], min_lr=1e-6
        ))
    history = model.fit(
        x[fit_rows], y[fit_rows], validation_data=(x[validation], y[validation]),
        batch_size=settings["batch_size"], epochs=settings["epochs"], callbacks=callbacks,
        verbose=0,
    )
    losses = history.history["val_loss"]
    predictions = model(x[validation], training=False).numpy().ravel()
    if not np.isfinite(predictions).all() or not np.isfinite(losses).all():
        raise ValueError(f"Non-finite training result for seed {seed}")
    return model, {
        "seed": seed,
        "best_epoch": int(np.argmin(losses)) + 1,
        "validation_mse": float(min(losses)),
        "validation_pearson_r2": _validation_score(predictions, y[validation]),
    }


def _write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _verify_cuda_ensemble(directory, saved, requested, folds):
    """Reuse a complete CUDA fit only for its original data and validation folds."""
    if requested["demo"] or any(
        key not in saved or saved[key] != value for key, value in requested.items() if key != "tensorflow"
    ):
        raise ValueError("CUDA training configuration or data changed. Use a new output directory.")
    digest = manifest_hash(saved)
    for member, (_, validation) in enumerate(folds):
        info = checkpoint_info(directory, member, digest)
        _check_cuda_member(info, saved, member, validation)


def train(
    system, train_df, output: Path, *, target="SDI", stage="evaluation",
    round_number=None, demo=False, seed=42,
):
    """Train the networks or resume training. Save the weights of the network selected for each cross-validation fold."""
    identity = run_identity(system, target, stage, round_number)
    settings = _settings(system, demo)
    features = settings["features"]
    if list(train_df.columns) != [*features, target]:
        raise ValueError(f"Expected training columns {[*features, target]}")
    compositions = train_df[features].to_numpy(dtype=np.float64)
    x = model_inputs(settings, compositions)
    y = train_df[target].to_numpy(dtype=np.float64)
    if not np.isfinite(y).all():
        raise ValueError(f"Training requires finite {target} values.")
    folds = list(_composition_folds(compositions, settings, seed))
    import tensorflow as tf

    manifest = {
        **identity, "seed": seed, "demo": demo,
        **checkpoint_versions(),
        "training_sha256": hashlib.sha256(train_df.to_numpy(dtype="<f8").tobytes()).hexdigest(),
        **settings,
    }
    directory = Path(output) / "models"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "training.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        check_compatibility(previous)
        if previous.get("backend") == "torch":
            _verify_cuda_ensemble(directory, previous, manifest, folds)
            return previous
        if previous != manifest:
            raise ValueError("Training configuration or data changed. Use a new output directory.")
    else:
        if any(directory.glob("member_*")):
            raise ValueError("Existing checkpoints lack training.json. Use a new output directory.")
        _write_json(path, manifest)

    digest = manifest_hash(manifest)
    tf.config.experimental.enable_op_determinism()
    count = len(folds)
    for member, (fit_rows, validation) in enumerate(folds):
        if checkpoint_info(directory, member, digest) is not None:
            continue
        checkpoint = directory / f"member_{member:03d}.npz"
        temporary = checkpoint.with_suffix(".tmp.npz")
        attempts = []
        best = 0
        for attempt in range(settings["attempts"]):
            candidate_seed = seed + member * settings["attempts"] + attempt
            model, stats = _fit_candidate(
                settings, candidate_seed, x, y, fit_rows, validation
            )
            attempts.append(stats)
            if _best_attempt(attempts) == attempt:
                save_weights(model, temporary)
                best = attempt
        temporary.replace(checkpoint)
        _write_json(checkpoint.with_suffix(".json"), {
            "member": member,
            "manifest_sha256": digest,
            "validation_rows": validation.tolist(),
            "attempts": attempts,
            "selected_attempt": best,
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        })
        print(f"Saved ensemble member {member + 1}/{count}", flush=True)
    return manifest
