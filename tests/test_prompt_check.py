"""The rebuild compares its pre-cutoff test prompts with the release by group checksums."""

import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.utils import prompt_check  # noqa: E402
from scripts.utils.prompt_check import (  # noqa: E402
    GROUP_ROWS,
    PARTITIONS,
    compare_task,
    group_members,
    load_group_checksums,
    prompt_checksum,
    read_prompts,
    report,
    row_groups,
    write_differences,
)
from scripts.utils.sampling import load_released_test_rows, released_row_key  # noqa: E402

TASK = "labor_cps_ui"
TIME = "2010-01-01"


def load_command():
    spec = importlib.util.spec_from_file_location("check_test_prompts", ROOT / "scripts/2_tasks/check_test_prompts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prompts(count: int) -> list[dict]:
    return [
        {"id": f"p{number:03d}", "time": TIME, "system": "You answer survey questions.",
         "user": f"Household {number} reports an income of {number * 1000} dollars."}
        for number in range(1, count + 1)
    ]


def release(rows: list[dict]) -> tuple[dict[str, int], dict[str, str]]:
    """The released rows and group checksums of a fake task whose test sample is `rows`."""
    released = {released_row_key(TASK, row["id"], row["time"]): position for position, row in enumerate(rows, start=1)}
    members = group_members(TASK, rows, released)
    return released, {group: prompt_checksum(members[group]) for group in members}


def test_the_shipped_groups_cover_every_released_test_row_in_groups_of_at_least_ten():
    released, checksums = load_released_test_rows(), load_group_checksums()
    assert set(checksums) == set(released)
    with (ROOT / "scripts/2_tasks/released_test_prompt_groups.csv").open(newline="") as handle:
        sizes = {(row["task"], row["group"]): int(row["rows"]) for row in csv.DictReader(handle)}
    assert len(sizes) == 4856
    for task, rows in released.items():
        expected = Counter(group for groups in row_groups(task, len(rows)).values() for group in groups)
        assert set(checksums[task]) == set(expected)
        assert all(sizes[task, group] == count for group, count in expected.items())
    # No checksum covers fewer than 10 rows, so none can be reversed into one row's survey answers.
    assert min(sizes.values()) >= GROUP_ROWS


def test_the_shipped_checksums_and_the_prompt_checksum_are_the_published_ones():
    # Pinned values: a change to the file or to how prompts are serialized must be deliberate.
    path = ROOT / "scripts/2_tasks/released_test_prompt_groups.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "05e7d470544863c97d6632cc42cac81a739221f051adab3a144291194a21a495")
    rows = [{"id": "b", "time": "2010-01-01", "system": "You answer survey questions.", "user": "Größe: 5.10%"},
            {"id": 12, "time": "2009-07-01", "system": "s", "user": "u"}]
    assert prompt_checksum(rows) == "42b5f45c273a31fb9b6c1e21729b2c1463b631721ae49a5226e48273010718b4"


def test_the_group_rule_matches_the_published_one():
    # Pinned values: the rule must stay the one the published checksums were made with.
    assert row_groups("labor_cps_ui", 200)[1] == ("1.5", "2.9", "3.12", "4.1", "5.17", "6.12", "7.16", "8.15")
    assert row_groups("labor_psid_addedworker", 79)[79] == ("1.7", "2.5", "3.3", "4.6", "5.3", "6.6", "7.3", "8.7")
    groups = row_groups("labor_psid_addedworker", 79)
    assert all(len(names) == PARTITIONS for names in groups.values())
    assert sorted(Counter(name for names in groups.values() for name in names).values())[0] == 11


def test_a_matching_rebuild_names_nothing_whatever_the_order_or_extra_fields():
    rows = prompts(200)
    released, checksums = release(rows)
    shuffled = [dict(row, metadata="x") for row in reversed(rows)]
    result = compare_task(TASK, shuffled, released, checksums)
    assert (result.matching, result.changed, result.missing, result.new) == (200, [], [], [])


def test_changed_missing_and_new_rows_are_counted_and_changed_rows_named():
    rows = prompts(200)
    released, checksums = release(rows)
    rebuilt = [dict(row) for row in rows]
    rebuilt[9]["user"] = rebuilt[9]["user"].replace("dollars", "USD")
    rebuilt[120]["system"] = "Answer briefly."
    del rebuilt[50]  # a row the provider removed
    rebuilt.append({"id": "q001", "time": TIME, "system": "s", "user": "a new row took its place"})
    result = compare_task(TASK, rebuilt, released, checksums)
    assert result.changed == [(10, ("p010", TIME)), (121, ("p121", TIME))]
    assert result.missing == [51]
    assert result.new == [("q001", TIME)]
    assert result.matching == 197


def test_one_missing_row_names_no_matching_row_but_many_can():
    rows = prompts(200)
    released, checksums = release(rows)
    one = compare_task(TASK, rows[1:], released, checksums)
    assert (one.changed, one.missing) == ([], [1])
    # A missing row makes its groups differ, so with half the rows gone, some matching rows
    # are named too.
    half = compare_task(TASK, rows[::2], released, checksums)
    assert len(half.missing) == 100 and half.changed


def test_the_report_and_the_file_list_changed_and_missing_rows(tmp_path):
    rows = prompts(200)
    released, checksums = release(rows)
    rebuilt = [dict(row) for row in rows[1:]]
    rebuilt[0]["user"] += " Changed."
    results = [compare_task(TASK, rows, released, checksums), compare_task(TASK, rebuilt, released, checksums)]
    lines = report(results)
    assert lines[-1] == "2 of 400 test prompts differ from the release: 1 changed and 1 missing."
    assert lines[2].split() == [TASK, "200", "0", "0", "0"]
    assert lines[3].split() == [TASK, "198", "1", "1", "0"]
    assert report(results[:1])[-1] == "All 200 test prompts match the release."
    path = tmp_path / "differences.csv"
    assert write_differences(path, results) == 2
    assert path.read_text().splitlines() == [
        "task,status,id,time,released_position",
        f"{TASK},missing,,,1",
        f"{TASK},changed,p002,{TIME},2",
    ]


def test_the_command_reads_a_folder_and_exits_with_one_when_rows_differ(tmp_path, monkeypatch, capsys):
    rows = prompts(200)
    released, checksums = release(rows)
    monkeypatch.setattr(prompt_check, "load_released_test_rows", lambda: {TASK: released})
    monkeypatch.setattr(prompt_check, "load_group_checksums", lambda: {TASK: checksums})
    command = load_command()
    folder, output = tmp_path / "pre_cutoff", tmp_path / "out" / "differences.csv"
    folder.mkdir()
    (folder / f"{TASK}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    arguments = ["--prompts-dir", str(folder), "--output", str(output)]
    assert command.main(arguments) == 0
    assert "All 200 test prompts match the release." in capsys.readouterr().out
    (folder / f"{TASK}.jsonl").write_text(json.dumps(rows[0])[:20] + "\n")  # a truncated file
    assert command.main(arguments) == 2
    assert "not a JSON object" in capsys.readouterr().err
    (folder / f"{TASK}.jsonl").unlink()  # a task without a file: every row is missing
    assert command.main(arguments) == command.ROWS_DIFFER == 3
    assert "200 of 200 test prompts differ from the release: 0 changed and 200 missing." in capsys.readouterr().out
    assert len(output.read_text().splitlines()) == 201


def test_unreadable_prompt_files_are_refused(tmp_path):
    path = tmp_path / "task.jsonl"
    for row in ({"id": "a", "time": TIME, "user": "no system text"},
                {"id": "a", "time": TIME, "system": None, "user": "u"}):
        path.write_text(json.dumps(row) + "\n")
        with pytest.raises(ValueError, match="needs"):
            read_prompts(path)
    row = {"id": "a", "time": TIME, "system": "s", "user": "u"}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="more than once"):
        read_prompts(path)


def test_the_rebuilt_test_prompts_match_the_release():
    folder = ROOT / "data/householdbench_evalsample/pre_cutoff"
    if not folder.is_dir():
        pytest.skip("needs a rebuild")
    results = prompt_check.check_test_prompts(folder)
    assert report(results)[-1] == "All 6,079 test prompts match the release."
