"""Merge sharded or per-track JSONL predictions (e.g., from multiple Kaggle accounts / GPU servers)
into a single validated task.jsonl + task.zip using the official format_checker.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_REPO = PROJECT_ROOT / "external" / "blp27_task2"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge prediction JSONL shards and validate for EvalAI.")
    parser.add_argument("--inputs", nargs="+", required=True, help="List of input .jsonl files to merge")
    parser.add_argument("--out-jsonl", required=True, help="Output merged task.jsonl path")
    parser.add_argument("--out-zip", default=None, help="Optional output task.zip path")
    parser.add_argument("--test-file", default=None, help="Optional gold/test JSONL for completeness check")
    args = parser.parse_args()

    merged: dict[tuple[str, str], dict] = {}
    for inp in args.inputs:
        for row in read_jsonl(Path(inp)):
            key = (row["subtask"], row["id"])
            if key in merged:
                raise ValueError(f"Duplicate (subtask, id)={key} encountered while merging {inp}")
            merged[key] = row

    rows = list(merged.values())
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    repo_str = str(OFFICIAL_REPO.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from format_checker.task import check_format

    if not check_format(str(out_jsonl), test_file=args.test_file):
        raise SystemExit(1)

    if args.out_zip:
        zpath = Path(args.out_zip)
        zpath.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(out_jsonl, arcname="task.jsonl")
        print(f"Packaged {zpath} ({len(rows):,} rows)")
    else:
        print(f"Merged and validated {out_jsonl} ({len(rows):,} rows)")


if __name__ == "__main__":
    main()
