"""Search the Fe–C–Mn–Al–Si system using the ensemble's mean SDI."""

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ELEMENTS = ["C", "Mn", "Al", "Si", "Fe"]
MAX_WT = np.array([3.0, 40.0, 15.0, 10.0, 100.0])
STEP_WT = np.array([0.15, 4.0, 1.5, 1.0])
COMPOSITION_DECIMALS = 6
Predictor = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def feasible(compositions: np.ndarray) -> np.ndarray:
    """Return a mask for finite compositions within the steel design space."""
    in_bounds = (compositions >= 0) & (compositions <= MAX_WT)
    balanced = np.isclose(compositions.sum(axis=1), 100, atol=1e-6, rtol=0)
    return in_bounds.all(axis=1) & balanced


def _score(predict: Predictor, compositions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean, std = (np.asarray(values, dtype=float) for values in predict(compositions))
    for values in (mean, std):
        if values.shape != (len(compositions),) or not np.isfinite(values).all():
            raise ValueError("Each composition must have a finite mean predicted SDI and a finite standard deviation.")
    if (std < 0).any():
        raise ValueError("Ensemble standard deviations must be nonnegative.")
    return mean, std


def _rank(history: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank all proposed compositions by predicted SDI, including those rejected during simulated annealing. Select two distinct compositions from the top ten."""
    columns = ["iteration", *ELEMENTS, "predicted_sdi", "uncertainty"]
    ranked = history[columns].sort_values("predicted_sdi", ascending=False, kind="stable")
    unique = ~ranked[ELEMENTS].round(COMPOSITION_DECIMALS).duplicated()
    top = ranked[unique].head(10).reset_index(drop=True)
    if len(top) < 2:
        raise ValueError("Two distinct proposals are required for experimental selection.")
    top.insert(0, "rank", range(1, len(top) + 1))
    explore = top.loc[1:, "uncertainty"].idxmax()
    candidates = top.loc[[0, explore]].copy()
    candidates.insert(0, "strategy", ["exploitation", "exploration"])
    return top, candidates


def optimize(
    train_df: pd.DataFrame,
    predict: Predictor,
    output: Path,
    *,
    demo: bool = False,
    seed: int = 42,
) -> pd.DataFrame:
    """Run simulated annealing with element contents in wt.% and return up to ten distinct compositions with the highest predicted SDI.

    The predictor handles carbon scaling. The original cooling schedule takes
    ten steps at each of 100 temperatures. The demo runs the first four levels.
    """
    if list(train_df.columns) != [*ELEMENTS, "SDI"]:
        raise ValueError("Steel search requires columns C, Mn, Al, Si, Fe, SDI in order.")
    compositions = train_df[ELEMENTS].to_numpy(dtype=float)
    allowed = compositions[feasible(compositions)]
    if not len(allowed):
        raise ValueError("No training composition satisfies the steel search bounds.")
    means, spreads = _score(predict, allowed)
    start = means.argmax()
    current, score, spread = allowed[start], means[start], spreads[start]
    best, best_score = current, score

    rng = np.random.default_rng(seed)
    records = []
    temperature = 100.0
    while temperature > 1e-7 and (not demo or len(records) < 40):
        for _ in range(10):
            solutes = np.clip(current[:4] + rng.uniform(-STEP_WT, STEP_WT), 0, MAX_WT[:4])
            proposal = np.append(solutes, 100.0 - solutes.sum())
            means, spreads = _score(predict, proposal[None, :])
            delta = means[0] - score
            accepted = delta > 0 or rng.random() < np.exp(delta / temperature)
            if accepted:
                current, score, spread = proposal, means[0], spreads[0]
                if score > best_score:
                    best, best_score = current, score

            records.append({
                "iteration": len(records) + 1,
                "temperature": temperature,
                **dict(zip(ELEMENTS, proposal)),
                "predicted_sdi": means[0],
                "uncertainty": spreads[0],
                "accepted": accepted,
                **{f"current_{k}": v for k, v in zip(ELEMENTS, current)},
                "current_sdi": score,
                "current_uncertainty": spread,
                **{f"best_{k}": v for k, v in zip(ELEMENTS, best)},
                "best_sdi": best_score,
            })
        temperature *= 0.812

    history = pd.DataFrame(records)
    top, candidates = _rank(history)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        history.to_csv(Path(tmp) / "search_history.csv", index=False)
        top.to_csv(Path(tmp) / "top10.csv", index=False)
        candidates.to_csv(Path(tmp) / "candidates.csv", index=False)
        for path in Path(tmp).iterdir():
            path.replace(output / path.name)
    return top
