"""Compare rebuilt pre-cutoff test prompts with the released ones.

The repository can't ship the prompts of the 15 rebuilt tasks, and a checksum of one prompt
could be reversed by trying the few answers a survey row can hold. It therefore ships SHA-256
checksums over groups of at least 10 test rows, in
scripts/2_tasks/released_test_prompt_groups.csv.

Each task's test rows are divided into groups 8 times, each time in a different order set by a
hash. A rebuilt row is named as changed only when all 8 of its groups differ. A missing row makes
its groups differ too. So with one or two changed or missing rows in a task the names are exact,
and with many, matching rows can be named as well.
"""

from __future__ import annotations

import csv
import functools
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from scripts.utils.sampling import load_released_test_rows, released_row_key

GROUP_CHECKSUMS_PATH = Path(__file__).resolve().parents[1] / "2_tasks" / "released_test_prompt_groups.csv"
GROUP_ROWS = 10  # rows per checksum group, at least
PARTITIONS = 8  # ways of dividing a task's test rows into groups
DIFFERENCES_COLUMNS = ["task", "status", "id", "time", "released_position"]
Key = tuple[str, str]


def row_key(row: dict) -> Key:
    return str(row["id"]), str(row["time"])


def prompt_checksum(rows: list[dict]) -> str:
    """SHA-256 of what a model sees, one line per row sorted by id and time."""
    digest = hashlib.sha256()
    for row in sorted(rows, key=row_key):
        digest.update(json.dumps([*row_key(row), row["system"], row["user"]], ensure_ascii=True).encode() + b"\n")
    return digest.hexdigest()


@functools.cache
def row_groups(task: str, rows: int) -> dict[int, tuple[str, ...]]:
    """The checksum groups of each released test row, by its released position (1 to rows).

    Each partition orders the positions by a hash and cuts them into groups of at least 10
    rows (a task with fewer rows has one group). Group "3.7" is the 7th group of partition 3.
    """
    out: dict[int, list[str]] = {position: [] for position in range(1, rows + 1)}
    count = max(1, rows // GROUP_ROWS)
    for partition in range(1, PARTITIONS + 1):
        order = sorted(out, key=lambda p: hashlib.sha256(f"{task}\t{partition}\t{p}".encode()).digest())
        size, larger = divmod(rows, count)
        start = 0
        for group in range(count):
            end = start + size + (group < larger)
            for position in order[start:end]:
                out[position].append(f"{partition}.{group + 1}")
            start = end
    return {position: tuple(names) for position, names in out.items()}


def group_members(task: str, rows: list[dict], released: dict[str, int]) -> dict[str, list[dict]]:
    """The released test rows among `rows`, by checksum group. Other rows are left out."""
    groups = row_groups(task, len(released))
    members: dict[str, list[dict]] = {}
    for row in rows:
        position = released.get(released_row_key(task, *row_key(row)))
        if position is not None:
            for group in groups[position]:
                members.setdefault(group, []).append(row)
    return members


def load_group_checksums(path: Path = GROUP_CHECKSUMS_PATH) -> dict[str, dict[str, str]]:
    """Map each task to its group checksums: group name to SHA-256."""
    groups: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            groups.setdefault(row["task"], {})[row["group"]] = row["sha256"]
    return groups


@dataclass
class TaskResult:
    task: str
    expected: int
    changed: list[tuple[int, Key]] = field(default_factory=list)  # released position and key
    missing: list[int] = field(default_factory=list)  # released positions
    new: list[Key] = field(default_factory=list)  # rows the release's test sample doesn't have

    @property
    def matching(self) -> int:
        return self.expected - len(self.changed) - len(self.missing)


def compare_task(task: str, rows: list[dict], released: dict[str, int], checksums: dict[str, str]) -> TaskResult:
    """Count a task's matching, changed, missing and new test rows."""
    result = TaskResult(task, len(released))
    positions: dict[Key, int] = {}
    for row in rows:
        position = released.get(released_row_key(task, *row_key(row)))
        if position is None:
            result.new.append(row_key(row))
        else:
            positions[row_key(row)] = position
    found = set(positions.values())
    result.missing = sorted(set(released.values()) - found)
    members = group_members(task, rows, released)
    failing = {group for group, checksum in checksums.items() if prompt_checksum(members.get(group, [])) != checksum}
    if failing:
        groups = row_groups(task, len(released))
        result.changed = sorted(
            (position, key) for key, position in positions.items() if set(groups[position]) <= failing
        )
    return result


def read_prompts(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"{path}, line {number}: not a JSON object") from None
            if (not isinstance(row, dict) or "id" not in row or "time" not in row
                    or not all(isinstance(row.get(name), str) for name in ("system", "user"))):
                raise ValueError(f"{path}, line {number}: a prompt needs `id`, `time`, and `system` and "
                                 "`user` texts")
            rows.append(row)
    repeated = [key for key, count in Counter(map(row_key, rows)).items() if count > 1]
    if repeated:
        raise ValueError(f"{path}: {len(repeated)} rows appear more than once")
    return rows


def check_test_prompts(prompts_dir: Path) -> list[TaskResult]:
    """Compare each task's <task>.jsonl in `prompts_dir` with the release. A task without a
    file counts all of its rows as missing."""
    released, checksums = load_released_test_rows(), load_group_checksums()
    if set(released) != set(checksums):
        raise ValueError("The released test rows and the group checksums list different tasks.")
    results = []
    for task in sorted(released):
        path = prompts_dir / f"{task}.jsonl"
        rows = read_prompts(path) if path.is_file() else []
        results.append(compare_task(task, rows, released[task], checksums[task]))
    return results


def report(results: list[TaskResult]) -> list[str]:
    """One line per task, then a total line."""
    width = max(len(result.task) for result in results)
    lines = [
        "Pre-cutoff test prompts compared with the release:",
        f"  {'task':<{width}}  {'match':>5}  {'changed':>7}  {'missing':>7}  {'new':>3}",
    ]
    for result in results:
        lines.append(f"  {result.task:<{width}}  {result.matching:>5}  {len(result.changed):>7}  "
                     f"{len(result.missing):>7}  {len(result.new):>3}")
    total = sum(result.expected for result in results)
    changed = sum(len(result.changed) for result in results)
    missing = sum(len(result.missing) for result in results)
    if changed + missing == 0:
        lines.append(f"All {total:,} test prompts match the release.")
    else:
        lines.append(f"{changed + missing:,} of {total:,} test prompts differ from the release: "
                     f"{changed:,} changed and {missing:,} missing.")
    new = sum(len(result.new) for result in results)
    if new:
        lines.append(f"{new:,} rows in these files aren't released test rows; a rebuild adds one for each "
                     "missing row it can replace.")
    return lines


def write_differences(path: Path, results: list[TaskResult]) -> int:
    """Write the changed and missing rows and return how many there are. A missing row has no
    id or time here, since the repository lists the released rows only by a hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(DIFFERENCES_COLUMNS)
        for result in results:
            rows = [(position, "changed", *key) for position, key in result.changed]
            rows += [(position, "missing", "", "") for position in result.missing]
            for position, status, row_id, time in sorted(rows):
                writer.writerow([result.task, status, row_id, time, position])
                written += 1
    return written
