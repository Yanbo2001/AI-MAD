import numpy as np
import pandas as pd
import pytest

from ai_mad.feedback import add_feedback
from ai_mad.optimization import ELEMENTS, _rank, feasible, optimize


def steels(*rows):
    return pd.DataFrame(rows, columns=[*ELEMENTS, "SDI"], dtype=float)


TRAIN = steels([1, 23, 0, 0, 76, 11], [3.41, 0, 0, 0, 96.59, 8])
TEST = steels([0.5, 10, 0, 0, 89.5, 7])


def test_search_rejects_first_move_and_keeps_every_proposal(tmp_path):
    def predict(values):
        assert feasible(values).all()
        # The starting alloy scores far above its neighbors, forcing rejection.
        initial = (values[:, 0] == 1) & (values[:, 1] == 23)
        return np.where(initial, 1e6, values[:, 1]), values[:, 0] / 10

    top = optimize(TRAIN, predict, tmp_path)
    history = pd.read_csv(tmp_path / "search_history.csv")
    assert len(history) == 1000
    assert not history.accepted.any()
    assert (history.current_uncertainty == 0.1).all()
    assert (history.current_C == 1).all()
    assert (history.best_sdi == 1e6).all()
    assert len(top) == 10
    assert top.predicted_sdi.is_monotonic_decreasing
    assert top.predicted_sdi.iloc[0] == pytest.approx(history.predicted_sdi.max())
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "top10.csv"), top)
    candidates = pd.read_csv(tmp_path / "candidates.csv")
    assert candidates.strategy.tolist() == ["exploitation", "exploration"]
    assert candidates["rank"].tolist() == [1, top.uncertainty.iloc[1:].idxmax() + 1]


def test_rank_deduplicates_and_limits_exploration_to_next_best_in_top_ten():
    history = pd.DataFrame({
        "iteration": range(1, 13),
        "C": [1, 1 + 1e-8] + [i / 10 for i in range(10)],
        "Mn": 20, "Al": 0, "Si": 0,
        "predicted_sdi": range(12, 0, -1),
        "uncertainty": [10, 10, 1, 3, 1, 0, 1, 0, 1, 0, 1, 9],
    })
    history["Fe"] = 80 - history.C
    top, candidates = _rank(history)
    assert top.iteration.tolist() == [1, *range(3, 12)]
    assert candidates.iteration.tolist() == [1, 4]


def test_demo_is_repeatable_and_respects_bounds(tmp_path):
    def predict(values):
        return values[:, 0], values[:, 1] / 10

    first = optimize(TRAIN, predict, tmp_path, demo=True, seed=15)
    second = optimize(TRAIN, predict, tmp_path, demo=True, seed=15)
    pd.testing.assert_frame_equal(first, second)
    history = pd.read_csv(tmp_path / "search_history.csv")
    assert len(history) == 40
    assert feasible(history[ELEMENTS].to_numpy()).all()
    assert history.best_sdi.is_monotonic_increasing
    with pytest.raises(ValueError, match="bounds"):
        optimize(TRAIN.iloc[1:], predict, tmp_path)


def test_feedback_replaces_old_mean_and_averages_new_replicates():
    feedback = steels(
        [1, 23, 0, 0, 76, 10.7],
        [1.2, 23, 0, 0, 75.8, 10.0],
        [1.2, 23, 0, 0, 75.8, 11.0],
    )
    updated = add_feedback(TRAIN, TEST, feedback)
    assert updated.SDI.tolist() == [10.7, 8, 10.5]
    assert TRAIN.SDI.tolist() == [11, 8]
    pd.testing.assert_frame_equal(updated, add_feedback(updated, TEST, feedback))


@pytest.mark.parametrize("row", [
    [0.5, 10, 0, 0, 89.5, 11],  # Same composition as a held-out sample.
    [3.1, 20, 0, 0, 76.9, 10],
    [1, 20, 0, 0, 80, 10],
    [1, 20, 0, 0, 79, np.nan],
    [1, 20, 0, 0, 79, -1],
])
def test_feedback_rejects_invalid_measurements(row):
    with pytest.raises(ValueError):
        add_feedback(TRAIN, TEST, steels(row))
