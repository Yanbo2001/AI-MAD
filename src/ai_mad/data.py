"""Prepare training and test sets with no compositions in common. Use the full steel dataset for alloy design."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .sdi import PROPERTIES, calibrate, score

# Installed wheels carry the study inputs. Keep run outputs outside site-packages.
_BUNDLE = Path(__file__).resolve().parent / "_study"
_DEFAULT = _BUNDLE if _BUNDLE.is_dir() else Path(__file__).resolve().parents[2]
STUDY = Path(os.environ.get("AI_MAD_ROOT", _DEFAULT)).expanduser().resolve()
ROOT = Path.cwd() if STUDY == _BUNDLE else STUDY
DATA = STUDY / "data"
SYSTEMS = ("steel", "nine_elements", "nine_elements_without_steel", "sixteen_elements")


def load_config(system):
    if system not in SYSTEMS:
        raise ValueError(f"Unknown alloy system: {system}")
    return yaml.safe_load((STUDY / "configs" / f"{system}.yaml").read_text(encoding="utf-8"))


CONTROL_SYSTEMS = tuple(
    system for system in SYSTEMS if set(PROPERTIES).issubset(load_config(system)["targets"])
)


def _read_measurements(path, features, count):
    rows = pd.read_csv(path)
    if len(rows) != count:
        raise ValueError(f"Unexpected measurement count in {path.name}")
    if not np.isfinite(rows[features + PROPERTIES].to_numpy(float)).all():
        raise ValueError(f"Non-finite measurement in {path.name}")
    if (rows[features] < 0).any().any() or not np.allclose(
        rows[features].sum(axis=1), 100, atol=0.01, rtol=0
    ):
        raise ValueError(f"Invalid composition in {path.name}")
    return rows


def _read_split(config, split):
    path = DATA / "splits" / config["system"] / f"literature_data_{config['literature']}_{split}.csv"
    return _read_measurements(path, config["features"], config["measurements"][split])


def _calibration(config, measurements, stage):
    workbook = DATA / "raw" / config["system"] / "Data for SDI calculation.xlsx"
    groups = pd.read_excel(workbook, sheet_name=None, engine="openpyxl")
    for name in config["exclude_sheets"]:
        del groups[name]
    for sheet in groups.values():
        sheet.rename(columns={"UTS (MPa)": "UTS", "Uniform elongation (%)": "UE"}, inplace=True)
    metadata = calibrate(measurements, groups, stage=stage)
    metadata.update(system=config["system"], features=config["features"], units=config["units"])
    return metadata


def _evaluation(config, target):
    features = config["features"]
    train = _read_split(config, "train")
    metadata = _calibration(config, train, "evaluation") if target == "SDI" else None
    test = _read_split(config, "test")
    train_keys = pd.MultiIndex.from_frame(train[features].round(8))
    test_keys = pd.MultiIndex.from_frame(test[features].round(8))
    if train_keys.isin(test_keys).any():
        raise ValueError("Identical compositions in the training and test splits")

    tables = {}
    for split, rows in (("train", train), ("test", test)):
        if len(rows[features].drop_duplicates()) != config["compositions"][split]:
            raise ValueError(f"Unexpected composition count in {split}")
        if target == "SDI":
            labeled = rows.assign(SDI=score(rows, metadata))
            tables[split] = labeled.groupby(features, as_index=False, sort=True)["SDI"].mean()
        else:
            # Keep every tensile test for the UTS and UE controls.
            tables[split] = rows[features + [target]].copy()
    return tables, metadata


def _run_directory(output):
    output = Path(output).resolve()
    if output.is_relative_to(DATA.resolve()):
        raise ValueError("Choose an output directory outside the archived data directory")
    output.mkdir(exist_ok=True, parents=True)
    return output


def save_inputs(output, training, metadata, test=None):
    """Save the input tables and SDI coefficients. Check them before reusing saved models or predictions."""
    output = _run_directory(output)
    files = {"training_dataset.csv": training.to_csv(index=False, lineterminator="\n")}
    if test is not None:
        files["test_dataset.csv"] = test.to_csv(index=False, lineterminator="\n")
    if metadata is not None:
        files["calibration.json"] = json.dumps(metadata, indent=2, allow_nan=False) + "\n"

    if (output / "models").exists() or any(output.glob("*_predictions.csv")):
        for name, contents in files.items():
            path = output / name
            if not path.is_file() or path.read_text(encoding="utf-8") != contents:
                raise ValueError(f"Run input {name} changed or is missing. Use a new output directory.")
        return

    for name, contents in files.items():
        (output / name).write_text(contents, encoding="utf-8")


def prepare(system, output: Path, *, target="SDI"):
    """Return the training and test tables for one prediction target."""
    config = load_config(system)
    if target not in ("SDI", *PROPERTIES):
        raise ValueError(f"Unknown prediction target: {target}")
    if target != "SDI" and system not in CONTROL_SYSTEMS:
        raise ValueError("UTS and UE controls require steel or nine_elements_without_steel.")
    tables, metadata = _evaluation(config, target)
    save_inputs(output, tables["train"], metadata, tables["test"])
    return tables["train"], tables["test"]


def design_inputs():
    """Calculate the SDI coefficients from the initial steel data and the mean SDI for each composition."""
    config = load_config("steel")
    features = config["features"]
    source = DATA / "raw" / "steel" / f"literature_data_{config['literature']}.csv"
    full = _read_measurements(source, features, sum(config["measurements"].values()))
    metadata = _calibration(config, full, "design")
    labeled = full.assign(SDI=score(full, metadata))
    training = labeled.groupby(features, as_index=False, sort=True)["SDI"].mean()
    if len(training) != sum(config["compositions"].values()):
        raise ValueError("Unexpected number of distinct steel compositions for design")
    return training, metadata


def prepare_design(output: Path):
    """Save the initial design data without experimental feedback."""
    training, metadata = design_inputs()
    save_inputs(output, training, metadata)
    return training
