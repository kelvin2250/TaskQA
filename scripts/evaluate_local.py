"""Local evaluation wrapper: runs official format_checker + scorer and logs to experiments_log.jsonl."""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_REPO = PROJECT_ROOT / "external" / "blp27_task2"
if str(OFFICIAL_REPO) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_REPO))

from scorer.task import evaluate, leaderboard_scores, print_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate predictions with official BLP-2027 Task 2 scorer.")
    parser.add_argument("--gold", required=True, help="Gold JSONL file path (e.g. external/blp27_task2/data/dev/all.jsonl)")
    parser.add_argument("--pred", required=True, help="Prediction task.jsonl path")
    parser.add_argument("--exp-name", required=True, help="Experiment identifier for logging")
    parser.add_argument("--batch-size", type=int, default=16, help="BERTScore batch size (16 safe for 4GB VRAM)")
    parser.add_argument("--device", default="cuda", help="cuda or cpu")
    parser.add_argument("--output-json", default=None, help="Optional path to save full JSON metrics")
    parser.add_argument("--log-file", default=str(PROJECT_ROOT / "runs" / "experiments_log.jsonl"))
    args = parser.parse_args()

    res = evaluate(args.gold, args.pred, batch_size=args.batch_size, device=args.device)
    print_report(res)

    flat = leaderboard_scores(res)
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    log_entry = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "exp_name": args.exp_name,
        "gold": str(args.gold),
        "pred": str(args.pred),
        "tracks": res["tracks"],
        "leaderboard": flat,
    }
    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    print(f"Logged experiment '{args.exp_name}' to {log_path}")


if __name__ == "__main__":
    main()
