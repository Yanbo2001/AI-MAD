"""Command-line workflows for composition-level evaluation and steel design."""

import argparse
import hashlib
import json
import logging
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

import pandas as pd

from .data import CONTROL_SYSTEMS, ROOT, STUDY, SYSTEMS, design_inputs, prepare, save_inputs
from .evaluation import evaluate
from .feedback import add_feedback
from .models import load_predictor
from .optimization import ELEMENTS, optimize
from .preprocessing import rebuild_sources
from .targeted_design import customize
from .training import train


RUNS = ROOT / "results" / "runs"
REFERENCE = STUDY / "results" / "reference"


@contextmanager
def notebook_log(path):
    """Write progress and TensorFlow diagnostics to the current notebook run log."""
    import tensorflow as tf

    # TensorFlow can bind its first handler to stdout for the life of the kernel.
    logger = tf.get_logger()
    handlers, propagate = logger.handlers, logger.propagate
    with Path(path).open("a", encoding="utf-8", buffering=1) as log, redirect_stdout(log):
        handler = logging.StreamHandler(log)
        logger.handlers, logger.propagate = [handler], False
        try:
            yield
        finally:
            logger.handlers, logger.propagate = handlers, propagate
            handler.close()


def evaluate_system(system, target="SDI", *, quick=False, seed=42, output=RUNS):
    """Train or resume training a model for SDI, UTS or UE. Evaluate its predictions on the test set."""
    budget = "quick" if quick else "full"
    suffix = "-full-reference" if target == "SDI" else ""
    folder = Path(output) / "evaluation" / system / target / f"{budget}-seed{seed}{suffix}"
    print(f"Evaluation | {system} | {target} | {folder}", flush=True)
    training, test = prepare(system, folder, target=target)
    train(system, training, folder, target=target, demo=quick, seed=seed)
    metrics = evaluate(system, test, folder, target=target, train_df=training)
    print(json.dumps(metrics, indent=2, allow_nan=False))
    return metrics


def round_inputs(round_number, folder, feedback=()):
    """Start with all steel compositions from the literature and add the experimental results from earlier rounds."""
    if round_number not in (1, 2, 3, 4):
        raise ValueError("Choose a design round from 1 to 3, or 4 for the final model.")
    if feedback and len(feedback) != round_number - 1:
        raise ValueError("Provide exactly one feedback CSV for each preceding round.")
    reported = pd.read_csv(REFERENCE / "experimental_alloys.csv")
    training, metadata = design_inputs()
    for previous in range(1, round_number):
        if feedback:
            batch = pd.read_csv(feedback[previous - 1])
            if "round" in batch and not batch["round"].eq(previous).all():
                raise ValueError(f"Expected feedback from round {previous}.")
            labels = [key for key in ("stage", "protocol") if key in batch]
            if not labels or not all(batch[key].eq("design").all() for key in labels):
                raise ValueError("Feedback requires design-scale SDI and stage=design or protocol=design.")
        else:
            batch = reported.loc[reported["round"] == previous, ELEMENTS + ["SDI"]]
        training = add_feedback(training, None, batch)
    save_inputs(folder, training, metadata)
    return training


def design_steel(round_number, *, quick=False, seed=42, output=RUNS,
                 feedback=(), short_search=False):
    """Run one round of simulated annealing (1–3) or use the results for all five experimental alloys to screen steels for a target SDI."""
    if short_search and (not quick or round_number != 1):
        raise ValueError("The 40-step example uses the first quick design model.")
    budget = "quick" if quick else "full"
    folder = Path(output) / "design" / "steel" / "SDI" / f"round-{round_number}" / f"{budget}-seed{seed}"
    if feedback:
        hashes = [hashlib.sha256(path.read_bytes()).digest() for path in feedback]
        folder /= "feedback-" + hashlib.sha256(b"".join(hashes)).hexdigest()[:12]
    print(f"Steel design | {folder}", flush=True)
    training = round_inputs(round_number, folder, feedback)
    print(f"{len(training)} training compositions", flush=True)
    train("steel", training, folder, stage="design", round_number=round_number,
          demo=quick, seed=seed)
    predict = load_predictor("steel", folder, stage="design", round_number=round_number)
    if round_number == 4:
        summary = customize(predict, folder / "customized")
        print(summary.to_string(index=False))
        return summary

    if not feedback:
        reported = pd.read_csv(REFERENCE / "experimental_alloys.csv")
        current = reported.loc[reported["round"] == round_number].copy()
        mean, std = predict(current[ELEMENTS].to_numpy())
        current["rerun_mean"] = mean
        current["rerun_std"] = std
        current["delta_vs_paper"] = mean - current["predicted_sdi"]
        current.to_csv(folder / "paper_comparison.csv", index=False)

    search = folder / ("example" if short_search else "search")
    optimize(training, predict, search, demo=short_search, seed=seed)
    candidates = pd.read_csv(search / "candidates.csv")
    print(candidates.to_string(index=False))
    return candidates


def _parser():
    parser = argparse.ArgumentParser(description="Evaluate alloy models or design steels.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output", type=Path, default=RUNS, help="Parent directory for runs")
    common.add_argument("--seed", type=int, default=42)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("sources", "prepare", "evaluate", "design", "customize", "demo"):
        command = commands.add_parser(name, parents=[common])
        if name in ("sources", "prepare", "evaluate"):
            command.add_argument("--system", choices=(*SYSTEMS, "all"), default="steel")
        if name in ("prepare", "evaluate"):
            command.add_argument("--target", type=str.upper, choices=("SDI", "UTS", "UE"), default="SDI")
        if name in ("evaluate", "design", "customize"):
            command.add_argument("--quick", action="store_true", help="Use two models for 20 epochs each")
        if name == "design":
            command.add_argument("--round", type=int, choices=(1, 2, 3), required=True)
            command.add_argument("--feedback", type=Path, action="append", default=[], metavar="CSV",
                                 help="Provide one CSV file per previous round, in order. Use the steel design coefficients to calculate SDI and set stage=design.")
        if name == "customize":
            command.add_argument("--system", choices=("steel",), default="steel")
    return parser


def main(argv=None):
    import sys

    parser = _parser()
    argv = sys.argv[1:] if argv is None else argv
    if any(option.split("=")[0] in {"--protocol", "--paper-round"} for option in argv):
        parser.error("Use evaluate --system steel to evaluate predictions on the test set or design --round N to search for steel compositions in round N.")
    if argv and argv[0] in {"train", "optimize", "reproduce"}:
        parser.error("Use evaluate --system SYSTEM --target SDI, design --round N or customize --system steel.")
    args = parser.parse_args(argv)
    if not 0 <= args.seed <= 2**32 - 600:
        parser.error("Choose a seed between 0 and 4294966696.")
    options = dict(output=args.output, seed=args.seed)
    try:
        if args.command == "demo":
            evaluate_system("steel", quick=True, **options)
            design_steel(1, quick=True, short_search=True, **options)
        elif args.command == "design":
            design_steel(args.round, quick=args.quick, feedback=args.feedback, **options)
        elif args.command == "customize":
            design_steel(4, quick=args.quick, **options)
        else:
            systems = SYSTEMS if args.system == "all" else (args.system,)
            if args.command == "sources":
                for system in systems:
                    rebuild_sources(system, args.output / "sources" / system)
                return
            if args.target != "SDI":
                if args.system == "all":
                    systems = CONTROL_SYSTEMS
                elif args.system not in CONTROL_SYSTEMS:
                    parser.error("UTS and UE controls are available for steel and nine_elements_without_steel.")
            for system in systems:
                if args.command == "prepare":
                    prepare(system, args.output / "prepared" / system / args.target, target=args.target)
                else:
                    evaluate_system(system, args.target, quick=args.quick, **options)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
