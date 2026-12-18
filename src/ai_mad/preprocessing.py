"""Extract tensile measurements from the original Excel files for steels and for medium- and high-entropy alloys."""

from pathlib import Path

import pandas as pd

from .data import DATA, load_config

MEA_HEA_ELEMENTS = [
    "Fe", "Mn", "Co", "Cr", "Ni", "Mo", "Nb", "W", "Al", "Ti",
    "Ta", "B", "V", "C", "N", "Si", "Hf", "Zr", "Cu",
]


def _extract_sheet(sheet, columns):
    """Within each worksheet, fill missing values from preceding rows, except for uniform elongation."""
    renamed = sheet.rename(columns={"UTS (MPa)": "UTS", "Uniform elongation (%)": "UE"})
    carry = [name for name in columns if name != "UE"]
    frame = renamed[carry].ffill()
    # The original notebooks ignored textual or absent uniform elongation.
    # Do not substitute total elongation or propagate UE from another test.
    frame["UE"] = renamed["UE"]
    valid = frame["UE"].notna() & ~frame["UE"].map(lambda value: isinstance(value, str))
    result = frame.loc[valid, columns]
    if result.isna().any().any():
        raise ValueError("Missing data before the first complete measurement in a sheet")
    return result


def rebuild_sources(system: str, output: Path) -> pd.DataFrame:
    """Write one literature CSV to output and return the extracted measurements.

    For steel, extract the literature measurements from the steel workbook.
    For the other systems, extract only medium- and high-entropy alloy data.
    This function does not combine datasets or create training and test sets.
    """
    config = load_config(system)
    output = Path(output).resolve()
    if output.is_relative_to(DATA.resolve()):
        raise ValueError("Choose an output directory outside the archived data directory")

    if system == "steel":
        workbook = "Steel data-final.xlsx"
        filename = "literature_data_high-strength steels.csv"
        columns = [*config["features"], "UTS", "UE", "Year"]
        sheet_numbers = list(range(8))
    else:
        workbook = "Medium- and high-entropy data-final.xlsx"
        filename = "literature_data_MEA&HEA.csv"
        columns = [*MEA_HEA_ELEMENTS, "UTS", "UE"]
        sheet_numbers = [0]

    sheets = pd.read_excel(
        DATA / "raw" / system / workbook, sheet_name=sheet_numbers, header=2, engine="openpyxl"
    )
    table = pd.concat([_extract_sheet(sheet, columns) for sheet in sheets.values()], ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / filename, index=False)
    return table
