"""The released pre-cutoff test rows stay in the test sample when a provider revises its data."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.utils import sampling  # noqa: E402
from scripts.utils.sampling import (  # noqa: E402
    _fallback_membership,
    _released_rows_first,
    load_released_test_rows,
    pretest_sample,
    released_row_key,
)

TASK = "labor_cps_ui"


def test_the_list_covers_every_released_test_row():
    rows = load_released_test_rows()
    assert len(rows) == 32
    assert sum(map(len, rows.values())) == 6079
    for positions in rows.values():
        assert sorted(positions.values()) == list(range(1, len(positions) + 1))


def test_released_rows_come_first_in_their_released_order():
    keys = ["a", "b", "c", "d", "e"]
    released = {"d": 1, "b": 2}
    assert _released_rows_first([10, 11, 12, 13, 14], keys, released) == [13, 11, 10, 12, 14]
    # With the reference inputs the released rows are already first, so nothing moves.
    assert _released_rows_first([13, 11, 10, 12, 14], ["d", "b", "a", "c", "e"], released) == [13, 11, 10, 12, 14]


def sidecar(ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "id": ids, "time": "2010-01-01", "split": "pre_cutoff_test",
        "split_position": range(1, len(ids) + 1),
    })


def test_the_sample_keeps_released_rows_and_fills_gaps_in_split_order(monkeypatch):
    released = {released_row_key(TASK, row_id, "2010-01-01"): p for p, row_id in enumerate("abc", start=1)}
    monkeypatch.setattr(sampling, "load_released_test_rows", lambda: {TASK: released})
    # The provider dropped row b and added row x, which the new shuffle put first.
    sample = pretest_sample(sidecar(["x", "c", "a", "y"]), task_id=TASK, requested_rows=3)
    assert sample["id"].tolist() == ["a", "c", "x"]
    assert pretest_sample(sidecar(["a", "b", "c", "y"]), task_id=TASK, requested_rows=3)["id"].tolist() == ["a", "b", "c"]


def test_the_released_split_positions_give_the_released_sample():
    path = ROOT / "data/householdbench/splits" / f"{TASK}.csv"
    if not path.is_file():
        pytest.skip("needs a rebuild")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame["split_position"] = pd.to_numeric(frame["split_position"])
    old = frame[frame.split.eq("pre_cutoff_test")].sort_values("split_position").head(200)
    new = pretest_sample(frame, task_id=TASK, requested_rows=200)
    assert new["id"].tolist() == old["id"].tolist()
    # Every stored key matches a rebuilt row, so the pin is active and not silently off.
    keys = {released_row_key(TASK, i, t) for i, t in zip(old["id"], old["time"])}
    assert keys == set(load_released_test_rows()[TASK])


def test_fallback_tasks_keep_released_test_rows_in_the_test_pool():
    config = sampling.load_sampling_config()
    reference = _fallback_membership(list(range(1000)), task_id="house_sce_lockin", config=config)
    tested = [index for index, split in reference.items() if split == "pre_cutoff_test"]
    # Drop one row that is not a test row and add a new one: the test rows keep their split.
    rows = [index for index in range(1001) if index != next(i for i in range(1000) if i not in tested)]
    released = {index: position for position, index in enumerate(tested, start=1)}
    changed = _fallback_membership(rows, task_id="house_sce_lockin", config=config, test_rows=released)
    assert {index for index, split in changed.items() if split == "pre_cutoff_test"} == set(tested)
    assert _fallback_membership(list(range(1000)), task_id="house_sce_lockin", config=config,
                                test_rows=released) == reference
