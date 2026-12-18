#!/usr/bin/env python
"""Count how many rebuilt pre-cutoff test prompts differ from the release.

Run from the repository root: python scripts/2_tasks/check_test_prompts.py
run_pipeline.py runs it at the end of every build. It reads one <task>.jsonl per task from
--prompts-dir, prints how many test rows of each task match, changed, are missing or are new,
and writes the changed and missing rows to --output. It exits with 0 when every row matches,
3 when some differ, and 2 when it can't read the prompts.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.prompt_check import check_test_prompts, report, write_differences  # noqa: E402

ROWS_DIFFER = 3  # exit code; 1 is what Python returns on an unexpected error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--prompts-dir", type=Path, default=PROJECT_ROOT / "data/householdbench_evalsample/pre_cutoff",
        help="folder with one <task>.jsonl of pre-cutoff test prompts per task",
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "output/householdbench/test_prompt_differences.csv",
        help="CSV file for the rows that changed or are missing",
    )
    args = parser.parse_args(argv)
    if not args.prompts_dir.is_dir():
        parser.error(f"no folder {args.prompts_dir}")
    try:
        results = check_test_prompts(args.prompts_dir)
    except (OSError, ValueError) as error:
        print(f"Can't compare the test prompts: {error}", file=sys.stderr, flush=True)
        return 2
    print("\n".join(report(results)), flush=True)
    written = write_differences(args.output, results)
    if written:
        print(f"Listed the {written:,} rows in {args.output}.", flush=True)
    return ROWS_DIFFER if written else 0


if __name__ == "__main__":
    sys.exit(main())
