"""Enumerate the three constrained steel grids from Extended Data Fig. 9."""

from dataclasses import dataclass
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .optimization import ELEMENTS, Predictor, _score


@dataclass(frozen=True)
class DesignCase:
    name: str
    target: int
    mn: range
    al: range
    si: range
    # Nominal C, Mn, Al and Si (wt.%) selected for experimental testing.
    reported: tuple[float, int, int, int]

    @property
    def shape(self):
        return 61, len(self.mn), len(self.al), len(self.si)


CASES = (
    DesignCase("medium_mn", 8, range(3, 16), range(16), range(11), (0.25, 6, 3, 0)),
    DesignCase("lightweight", 8, range(15, 41), range(9, 16), range(11), (1.0, 25, 11, 0)),
    DesignCase("ternary", 10, range(41), range(1), range(1), (1.3, 17, 0, 0)),
)
WINDOW = 0.03
SHORTLIST_SIZE = 30


def _grid_batches(case, batch_size):
    """Visit each C/Mn/Al/Si combination once, in lexicographic order."""
    size = prod(case.shape)
    for start in range(0, size, batch_size):
        indices = np.arange(start, min(start + batch_size, size))
        carbon, mn, al, si = np.unravel_index(indices, case.shape)
        mn = mn + case.mn.start
        al = al + case.al.start
        si = si + case.si.start
        # Carbon and the Fe balance use units of 0.05 wt.% until the final division.
        iron = (100 - mn - al - si) * 20 - carbon
        yield np.column_stack((carbon / 20, mn, al, si, iron / 20))


def _screen(case, predict, batch_size):
    matches = []
    reported = None
    for batch in _grid_batches(case, batch_size):
        mean, std = _score(predict, batch)
        # Compare against the endpoints directly to include the decimal boundaries.
        keep = (mean >= case.target - WINDOW) & (mean <= case.target + WINDOW)
        if keep.any():
            matches.append(np.column_stack((batch[keep], mean[keep], std[keep])))
        index = np.flatnonzero((batch[:, :4] == case.reported).all(axis=1))
        if index.size:
            i = index[0]
            reported = {
                **dict(zip(ELEMENTS, batch[i])),
                "predicted_sdi": mean[i],
                "uncertainty": std[i],
            }

    if reported is None:
        raise ValueError(f"Reported composition is outside the {case.name} grid.")
    columns = [*ELEMENTS, "predicted_sdi", "uncertainty"]
    values = np.concatenate(matches) if matches else np.empty((0, len(columns)))
    ranked = pd.DataFrame(values, columns=columns)
    # A stable sort preserves grid order (C, Mn, Al, Si) for equal uncertainties.
    ranked = ranked.sort_values("uncertainty", kind="stable", ignore_index=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    ranked["reported_alloy"] = (ranked[ELEMENTS[:4]].to_numpy() == case.reported).all(axis=1)
    position = ranked.loc[ranked["reported_alloy"], "rank"]
    summary = {
        "case": case.name,
        "target": case.target,
        "grid_size": prod(case.shape),
        "matched_count": len(ranked),
        "shortlist_size": min(len(ranked), SHORTLIST_SIZE),
        **{f"reported_{key}": value for key, value in reported.items()},
        "reported_in_window": not position.empty,
        "reported_rank": int(position.iloc[0]) if not position.empty else None,
        "reported_in_top30": bool((position <= SHORTLIST_SIZE).any()),
    }
    return ranked, summary


def customize(predict: Predictor, output: Path, *, batch_size: int = 1024) -> pd.DataFrame:
    """Use the model trained after round 3 to find compositions within ±0.03 of each target SDI.

    Rank these compositions by increasing standard deviation of the predictions.
    A blank rank means that the predicted SDI for the alloy tested in the study
    falls outside the target range.
    """
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    with TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp)
        for case in CASES:
            ranked, row = _screen(case, predict, batch_size)
            summaries.append(row)
            folder = staging / case.name
            folder.mkdir()
            ranked.to_csv(folder / "matches.csv", index=False)
            ranked.head(SHORTLIST_SIZE).to_csv(folder / "top30.csv", index=False)

        summary = pd.DataFrame(summaries).astype({"reported_rank": "Int64"})
        summary.to_csv(staging / "summary.csv", index=False)
        for case in CASES:
            (output / case.name).mkdir(exist_ok=True)
            for name in ("matches.csv", "top30.csv"):
                (staging / case.name / name).replace(output / case.name / name)
        (staging / "summary.csv").replace(output / "summary.csv")
    return summary
