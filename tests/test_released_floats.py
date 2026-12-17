"""Numbers in the task tables must read the same on every platform, as in the release."""

import csv
import importlib.util
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("pandas")

from scripts.utils.released_floats import released_float  # noqa: E402
from scripts.utils.table_schema import load_table_schema, read_public_table  # noqa: E402


@pytest.mark.parametrize(
    ("text", "value", "shown"),
    [
        # pandas on x86-64 reads 5.105, which prints as 5.11.
        ("5.1049999999999995", 5.1049999999999995, "5.10"),
        # pandas reads 9.085 on every platform; exact parsing would print 9.08.
        ("9.084999999999999", 9.085, "9.09"),
        ("288.99989999999997", 288.99989999999997, "289.00"),
        # Digits after the 17th are dropped, and leading zeros count.
        ("0.16694372234020705", 0.166943722340207, "0.17"),
        ("-0.08195051904458239", -0.0819505190445823, "-0.08"),
        ("1.2345678901234567e-05", 1.2345678901234567e-05, "0.00"),
    ],
)
def test_long_numbers_read_as_in_the_release(text: str, value: float, shown: str) -> None:
    assert released_float(text) == value
    assert f"{released_float(text):.2f}" == shown


@pytest.mark.parametrize(
    ("text", "value"),
    [("12345678901234567890", 1.2345678901234567e19), ("1.2345678901234567e-310", 1.23456789012346e-310)],
)
def test_very_large_and_small_numbers(text: str, value: float) -> None:
    assert released_float(text) == value


@pytest.mark.parametrize("text", ["0", "3855.5", "-12.25", "1e-05", "100", ".5", "5.", "inf"])
def test_short_numbers_are_exact(text: str) -> None:
    assert released_float(text) == float(text)


def test_empty_field_is_missing_and_text_is_an_error() -> None:
    assert math.isnan(released_float(""))
    for text in ("NA", "not a number at all", "."):
        with pytest.raises(ValueError):
            released_float(text)


def test_read_public_table_uses_the_released_reader(tmp_path: Path) -> None:
    task = "income_mich_finance"
    spec = load_table_schema()[task]
    row = {"id": "1", "time": "2021-10-01", "release_date": "2021-12-01"}
    for column in [*spec["targets"], *spec["prompt_predictors"]]:
        row[column] = "label" if column in spec["categorical_predictors"] else "1.5"
    row["unemployment_rate_5y_mean"] = "5.1049999999999995"
    path = tmp_path / "table.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    table = read_public_table(path, task_id=task)
    assert table.loc[0, "unemployment_rate_5y_mean"] == 5.1049999999999995
    assert table[spec["targets"]].dtypes.eq("float64").all()


def test_cex_builder_reads_amounts_as_in_the_release(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("cex_build", ROOT / "scripts/1_preprocessing/cex.py")
    cex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cex)
    amounts = [column for column in cex.FINAL_COLS if column.startswith("cons_")]
    path = tmp_path / "candidates.csv"
    row = {"newid": "0012345", **dict.fromkeys(amounts, "288.99989999999997"), amounts[-1]: ""}
    path.write_text(",".join(row) + "\n" + ",".join(row.values()) + "\n", encoding="utf-8")
    records = cex.read_candidates(path)
    assert records.loc[0, "newid"] == "0012345"
    assert records.loc[0, amounts[:-1]].eq(288.99989999999997).all()
    assert math.isnan(records.loc[0, amounts[-1]])
    assert records[amounts].dtypes.eq("float64").all()
