"""Check the measurements extracted from Excel against the supplied CSV files."""

import pandas as pd
import pytest

from ai_mad.data import DATA, SYSTEMS
from ai_mad.preprocessing import _extract_sheet, rebuild_sources


@pytest.mark.parametrize("system", SYSTEMS)
def test_rebuild_sources(system, tmp_path):
    steel = system == "steel"
    filename = "literature_data_high-strength steels.csv" if steel else "literature_data_MEA&HEA.csv"
    expected = pd.read_csv(DATA / "raw" / system / filename)
    actual = rebuild_sources(system, tmp_path)
    assert len(actual) == (1373 if steel else 1156)
    for frame in (actual, pd.read_csv(tmp_path / filename)):
        pd.testing.assert_frame_equal(
            frame, expected, check_dtype=False, check_exact=False, atol=1e-8, rtol=0
        )


def test_elongation_filter_and_merged_cells():
    sheet = pd.DataFrame({
        "Fe": [99.0, None, None, None],
        "UTS (MPa)": [800, None, 900, None],
        "Uniform elongation (%)": [15, None, "20", 22],
        "Total elongation (%)": [18, 19, 20, 25],
    })
    rows = _extract_sheet(sheet, ["Fe", "UTS", "UE"])
    assert rows.values.tolist() == [[99, 800, 15], [99, 900, 22]]


def test_rebuild_protects_archived_sources():
    with pytest.raises(ValueError, match="outside"):
        rebuild_sources("steel", DATA / "raw/steel")
