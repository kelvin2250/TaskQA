"""Fast end-to-end Unicode-BM25 Regional Exemplar Baseline for BLP-2027 Task 2.

Retrieves the highest-scoring (lang, region, category) neighbor answer from train,
applies orthographic/script guardrails, validates via official format_checker,
and packages task.jsonl + task.zip for both 2A and 2B.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep.dataset import LANGUAGES, load_split, write_jsonl  # noqa: E402
from src.postprocess.guardrails import clean_answer, write_submission_jsonl  # noqa: E402
from src.retrieval.bm25_retriever import RegionalBM25Retriever  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Unicode-BM25 regional baseline.")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "external" / "blp27_task2" / "data"))
    parser.add_argument("--split", choices=["dev", "dev_test"], default="dev")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "runs" / "bm25_baseline_dev"))
    parser.add_argument("--limit-per-lang", type=int, default=0, help="If >0, take first N per lang for smoke test")
    parser.add_argument("--subtasks", nargs="+", default=["2A", "2B"], choices=["2A", "2B"])
    parser.add_argument("--category-boost", type=float, default=1.25)
    args = parser.parse_args()

    train_rows = load_split(args.data_dir, "train", "all")
    eval_rows = load_split(args.data_dir, args.split, "all")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_file_for_check = Path(args.data_dir) / args.split / "all.jsonl"
    if args.limit_per_lang > 0:
        sampled = []
        for lang in LANGUAGES:
            lang_items = [r for r in eval_rows if r["lang"] == lang][: args.limit_per_lang]
            sampled.extend(lang_items)
        eval_rows = sampled
        test_file_for_check = write_jsonl(eval_rows, out_dir / "gold_subset.jsonl")

    print(f"Building RegionalBM25Retriever on {len(train_rows):,} training QA pairs...")
    retriever = RegionalBM25Retriever(train_rows, category_boost=args.category_boost)

    preds: list[dict] = []
    for row in tqdm(eval_rows, desc=f"Retrieving ({args.split})"):
        hits = retriever.retrieve(
            question=row["question"],
            lang=row["lang"],
            region=row["region"],
            category=row["category"],
            top_k=1,
            exclude_id=row["id"],
        )
        raw_answer = hits[0]["answer"] if hits else ""
        answer = clean_answer(raw_answer, row["lang"])

        for sub in args.subtasks:
            model_name = (
                f"bm25-regional-2a-{row['lang']}"
                if sub == "2A"
                else "bm25-regional-2b-unified"
            )
            preds.append(
                {
                    "id": row["id"],
                    "subtask": sub,
                    "lang": row["lang"],
                    "answer": answer,
                    "model": model_name,
                }
            )

    jsonl_path = out_dir / "task.jsonl"
    zip_path = out_dir / "task.zip"
    write_submission_jsonl(
        rows=preds,
        out_jsonl_path=jsonl_path,
        zip_path=zip_path,
        test_file=test_file_for_check,
        official_repo_dir=PROJECT_ROOT / "external" / "blp27_task2",
    )
    print(f"Wrote validated submission: {jsonl_path} and {zip_path}")


if __name__ == "__main__":
    main()
