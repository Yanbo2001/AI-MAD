"""Independent checks of the customized steel search and experimental lookup."""

import numpy as np
import pandas as pd
import pytest

from ai_mad.optimization import ELEMENTS
from ai_mad.targeted_design import CASES, _grid_batches, customize


@pytest.mark.parametrize("name,size,lower,upper,reported", [
    ("medium_mn", 139568, (0, 3, 0, 0), (3, 15, 15, 10), (0.25, 6, 3, 0, 90.75)),
    ("lightweight", 122122, (0, 15, 9, 0), (3, 40, 15, 10), (1, 25, 11, 0, 63)),
    ("ternary", 2501, (0, 0, 0, 0), (3, 40, 0, 0), (1.3, 17, 0, 0, 81.7)),
])
def test_grid_coverage(name, size, lower, upper, reported):
    case = next(c for c in CASES if c.name == name)
    grid = np.concatenate(list(_grid_batches(case, 997)))
    assert grid.shape == (size, 5)
    np.testing.assert_array_equal(grid[0, :4], lower)
    np.testing.assert_array_equal(grid[-1, :4], upper)
    np.testing.assert_allclose(grid.sum(axis=1), 100, atol=1e-12, rtol=0)
    assert (grid == reported).all(axis=1).sum() == 1
    axes = [np.arange(61) / 20] + [
        np.arange(lower[i], upper[i] + 1) for i in range(1, 4)
    ]
    expected = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 4)
    np.testing.assert_array_equal(grid[:, :4], expected)


def test_complete_search_and_rank_are_batch_invariant(tmp_path):
    def prediction(batch):
        c, mn, al, si, _ = batch.T
        # All 61 C levels qualify for each reported Mn/Al/Si combination.
        medium = (mn == 6) & (al == 3) & (si == 0)
        lightweight = (mn == 25) & (al == 11) & (si == 0)
        ternary = (mn == 17) & (al == 0) & (si == 0)
        mean = np.select([medium, lightweight, ternary], [7.97, 8.03, 10.03], default=0.0)
        return mean, np.where(medium, c, 3 - c)

    first = customize(prediction, tmp_path / "a", batch_size=257)
    second = customize(prediction, tmp_path / "b", batch_size=8192)
    pd.testing.assert_frame_equal(first, second)
    assert first.grid_size.sum() == 264191
    assert first.matched_count.tolist() == [61, 61, 61]
    assert first.shortlist_size.tolist() == [30, 30, 30]
    assert first.reported_in_window.all()
    assert first.reported_rank.tolist() == [6, 41, 35]
    assert first.reported_in_top30.tolist() == [True, False, False]
    assert first.reported_predicted_sdi.tolist() == [7.97, 8.03, 10.03]
    assert first.reported_uncertainty.tolist() == [0.25, 2.0, 1.7]
    for row in first.itertuples():
        folder = tmp_path / "a" / row.case
        ranked = pd.read_csv(folder / "matches.csv")
        assert ranked.uncertainty.is_monotonic_increasing
        assert ranked["rank"].tolist() == list(range(1, 62))
        assert ranked.loc[ranked.reported_alloy, "rank"].tolist() == [row.reported_rank]
        pd.testing.assert_frame_equal(pd.read_csv(folder / "top30.csv"), ranked.head(30))
        for filename in ("matches.csv", "top30.csv"):
            assert (folder / filename).read_bytes() == (tmp_path / "b" / row.case / filename).read_bytes()


def test_sparse_results_and_ties(tmp_path):
    calls = []

    def prediction(batch):
        calls.append(len(batch))
        c, mn, al, si, _ = batch.T
        selection = (c <= 0.05) & (mn == 6) & (al == 3) & (si <= 1)
        return np.where(selection, 8.0, 8.030001), np.full(len(batch), 0.2)

    summary = customize(prediction, tmp_path)
    assert max(calls) == 1024 and sum(calls) == 264191
    assert summary.matched_count.tolist() == summary.shortlist_size.tolist() == [4, 0, 0]
    assert not summary.reported_in_window.any()
    assert not summary.reported_in_top30.any()
    assert summary.reported_rank.isna().all()
    assert (summary.reported_predicted_sdi == 8.030001).all()
    assert (summary.reported_uncertainty == 0.2).all()
    assert pd.read_csv(tmp_path / "summary.csv").reported_rank.isna().all()
    short = pd.read_csv(tmp_path / "medium_mn/top30.csv")
    assert short[["C", "Si"]].values.tolist() == [[0, 0], [0, 1], [0.05, 0], [0.05, 1]]
    for name in ("lightweight", "ternary"):
        for filename in ("matches.csv", "top30.csv"):
            empty = pd.read_csv(tmp_path / name / filename)
            assert empty.empty
            assert list(empty) == ["rank", *ELEMENTS, "predicted_sdi", "uncertainty", "reported_alloy"]


def test_invalid_input_and_failed_run_leave_previous_results(tmp_path):
    for batch_size in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="batch_size"):
            customize(None, tmp_path, batch_size=batch_size)
    previous = tmp_path / "medium_mn/matches.csv"
    previous.parent.mkdir()
    previous.write_text("previous")

    def prediction(batch):
        if (batch[:, 1] > 15).any():
            return np.full(len(batch), np.nan), np.zeros(len(batch))
        return np.zeros(len(batch)), np.zeros(len(batch))

    with pytest.raises(ValueError, match="finite"):
        customize(prediction, tmp_path)
    assert previous.read_text() == "previous"
    assert not (tmp_path / "summary.csv").exists()
