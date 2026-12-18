"""Predict alloy properties from chemical composition using one-dimensional convolutional neural networks."""

import hashlib
import json
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np

from .data import CONTROL_SYSTEMS, load_config


CHECKPOINT_FORMAT = "numpy-weights-v1"
# The largest network currently has less than 150 KiB of float32 weights.
MAX_CHECKPOINT_BYTES = 4 * 1024 * 1024


def run_identity(system, target, stage, round_number):
    """Identify the physical quantity and data scope associated with a model."""
    if target not in ("SDI", "UTS", "UE"):
        raise ValueError(f"Unknown prediction target: {target}")
    if target != "SDI" and system not in CONTROL_SYSTEMS:
        raise ValueError("UTS and UE controls require steel or nine_elements_without_steel.")
    if stage == "evaluation":
        if round_number is not None:
            raise ValueError("Evaluation uses the fixed train/test split and has no design round.")
    elif stage == "design":
        if system != "steel" or target != "SDI" or round_number not in (1, 2, 3, 4):
            raise ValueError("Design requires a steel SDI model for round 1, 2, 3 or 4.")
    else:
        raise ValueError(f"Unknown training stage: {stage}")
    return {"system": system, "target": target, "stage": stage, "round_number": round_number}


def model_inputs(config, compositions):
    """Convert raw compositions to (samples, elements, channels) once."""
    features = config["features"]
    values = np.array(compositions, dtype=np.float32, copy=True)
    if values.ndim != 2 or values.shape[1] != len(features):
        raise ValueError(f"Expected an N x {len(features)} array in order {features}")
    if not np.isfinite(values).all():
        raise ValueError("Composition values must be finite")
    for element, factor in config["model"]["feature_scales"].items():
        values[:, features.index(element)] *= factor
    return values[..., None]


def build_model(config):
    """Build the convolutional and dense layers specified for this alloy system."""
    import keras

    layers = keras.layers
    width = len(config["features"])
    architecture = config["model"]
    model = keras.Sequential([keras.Input(shape=(width, 1))])
    for block in architecture["convolutions"]:
        model.add(layers.Conv1D(block["filters"], 3, padding="same", activation="elu"))
        if block.get("layer_norm"):
            model.add(layers.LayerNormalization())
        if "pool_size" in block:
            model.add(layers.MaxPooling1D(block["pool_size"]))
        if "dropout" in block:
            model.add(layers.Dropout(block["dropout"]))

    model.add(layers.Flatten())
    for units in architecture["dense"]:
        model.add(layers.Dense(units, activation="elu"))
    model.add(layers.Dense(1))
    return model


def manifest_hash(manifest):
    """Bind each member to its complete architecture, data and training run."""
    payload = json.dumps(manifest, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def checkpoint_versions():
    """Record the runtime used for fitting, reading and resuming this run."""
    import tensorflow as tf

    if tf.keras.backend.backend() != "tensorflow":
        raise RuntimeError("Use KERAS_BACKEND=tensorflow and restart Python for training or inference.")
    return {
        "checkpoint_format": CHECKPOINT_FORMAT,
        "keras": tf.keras.__version__,
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
    }


def check_compatibility(manifest):
    if manifest.get("checkpoint_format") != CHECKPOINT_FORMAT:
        raise ValueError("Incompatible checkpoint format. Retrain in a new output directory.")
    versions = checkpoint_versions()
    if manifest.get("backend") == "torch":
        # A completed CUDA fit has Keras-layout numeric weights and no TF optimizer state.
        if manifest.get("precision") != "float32" or not manifest.get("cuda"):
            raise ValueError("Unsupported CUDA checkpoint configuration.")
        del versions["tensorflow"]
    for key, value in versions.items():
        if manifest.get(key) != value:
            raise ValueError(f"Incompatible {key} version. Restore the original environment or retrain.")


def save_weights(model, path):
    """Save ordered floating-point arrays without model or optimizer objects."""
    weights = [np.ascontiguousarray(array) for array in model.get_weights()]
    if any(array.dtype.kind != "f" or not np.isfinite(array).all() for array in weights):
        raise ValueError("Expected finite floating-point weights")
    np.savez(path, *weights)


def _archive_bytes(path):
    with path.open("rb") as source:
        contents = source.read(MAX_CHECKPOINT_BYTES + 1)
    if len(contents) > MAX_CHECKPOINT_BYTES:
        raise ValueError(f"Oversized checkpoint in {path}")
    return contents


def _read_weight(archive, entry, expected):
    # Generate the NPY header from the trusted model. Comparing it byte for byte
    # prevents an archive from supplying sizes or dtypes for array allocation.
    header = BytesIO()
    np.lib.format.write_array_header_1_0(
        header, {"descr": expected.dtype.str, "fortran_order": False, "shape": expected.shape}
    )
    size = header.tell() + expected.nbytes
    if (
        entry.compress_type != zipfile.ZIP_STORED
        or entry.flag_bits & 1
        or entry.file_size != size
        or entry.compress_size != size
    ):
        raise ValueError(f"Invalid weight storage or size for {entry.filename}")
    with archive.open(entry) as source:
        if source.read(header.tell()) != header.getvalue():
            raise ValueError(f"Invalid weight shape or dtype for {entry.filename}")
        raw = source.read(expected.nbytes)
    array = np.frombuffer(raw, dtype=expected.dtype).reshape(expected.shape)
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite weight in {entry.filename}")
    return array


def load_weights(model, path, *, sha256=None):
    """Load only the numeric tensors expected by the locally built network."""
    contents = _archive_bytes(path)
    if sha256 is not None and hashlib.sha256(contents).hexdigest() != sha256:
        raise ValueError(f"Checkpoint checksum mismatch in {path}")
    expected = model.get_weights()
    if len(contents) > sum(array.nbytes for array in expected) + 1024 * len(expected) + 256:
        raise ValueError(f"Oversized checkpoint in {path}")
    try:
        with zipfile.ZipFile(BytesIO(contents)) as archive:
            names = [f"arr_{i}.npy" for i in range(len(expected))]
            entries = archive.infolist()
            if [entry.orig_filename for entry in entries] != names:
                raise ValueError(f"Unexpected weight names or count in {path}")
            weights = [
                _read_weight(archive, entry, array)
                for entry, array in zip(entries, expected)
            ]
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid weight archive in {path}") from exc
    model.set_weights(weights)


def checkpoint_info(directory, member, manifest_sha256):
    """A completion record and a matching model file form a checkpoint."""
    path = directory / f"member_{member:03d}.npz"
    if path.with_suffix(".keras").exists():
        raise ValueError("Incompatible checkpoint format. Retrain in a new output directory.")
    record = path.with_suffix(".json")
    if not path.is_file() or not record.is_file():
        return None
    info = json.loads(record.read_text(encoding="utf-8"))
    if info.get("manifest_sha256") != manifest_sha256 or info.get("member") != member:
        raise ValueError(f"Checkpoint belongs to a different training run or fold in {path}")
    if info.get("sha256") != hashlib.sha256(_archive_bytes(path)).hexdigest():
        raise ValueError(f"Checkpoint checksum mismatch in {path}")
    return info


def load_predictor(system, output: Path, *, target="SDI", stage="evaluation", round_number=None):
    """Return an ensemble predictor taking rows in the raw feature units."""
    expected = run_identity(system, target, stage, round_number)
    directory = Path(output) / "models"
    manifest = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    check_compatibility(manifest)
    config = load_config(system)
    features = config["features"]
    expected.update({key: config[key] for key in ("features", "units", "model")})
    expected.update(config["fit"])
    if any(key not in manifest or manifest[key] != value for key, value in expected.items()):
        raise ValueError(f"Incompatible ensemble for {system} {target} {stage} in {directory}")
    import tensorflow as tf

    digest = manifest_hash(manifest)
    models = []
    folds, repeats = manifest.get("folds"), manifest.get("repeats")
    if type(folds) is not int or type(repeats) is not int or not (1 <= folds <= 5 and 1 <= repeats <= 20):
        raise ValueError("Invalid ensemble size in training.json")
    for member in range(folds * repeats):
        info = checkpoint_info(directory, member, digest)
        if info is None:
            raise FileNotFoundError(f"Missing ensemble member {member}. Resume training first.")
        model = build_model(config)
        load_weights(model, directory / f"member_{member:03d}.npz", sha256=info["sha256"])
        models.append(model)

    # Trace once for both batched evaluation and the single-row annealing loop.
    @tf.function(input_signature=[tf.TensorSpec((None, len(features), 1), tf.float32)])
    def predict_all(inputs):
        return tf.concat([model(inputs, training=False) for model in models], axis=1)

    def predict(compositions):
        inputs = model_inputs(config, compositions)
        predictions = predict_all(inputs).numpy().astype(np.float64)
        return predictions.mean(axis=1), predictions.std(axis=1)

    return predict
