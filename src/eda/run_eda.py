"""Zero-dependency Dataset Forensics & EDA script for BLP-2027 Task 2.

Runs on pure Python standard library (no numpy/torch/sklearn required locally).
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "external" / "blp27_task2" / "data"

ASSAMESE_ONLY = {"\u09F0", "\u09F1"}
EXPECTED_SCRIPT = {"bn": "BENGALI", "as": "BENGALI", "hi": "DEVANAGARI", "en": "LATIN"}


def dominant_script(text: str) -> str | None:
    counts: dict[str, int] = defaultdict(int)
    for ch in text:
        if ch.isalpha() or unicodedata.category(ch).startswith("M"):
            try:
                counts[unicodedata.name(ch).split()[0]] += 1
            except ValueError:
                pass
    return max(counts, key=counts.get) if counts else None


def script_ok(text: str, lang: str) -> bool:
    if dominant_script(text) != EXPECTED_SCRIPT[lang]:
        return False
    if lang == "bn":
        return not any(ch in ASSAMESE_ONLY for ch in text)
    return True


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return round(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]), 1)


def _percentiles(values: list[int]) -> dict[str, float]:
    s = sorted(values)
    return {
        "mean": round(sum(s) / len(s), 2) if s else 0.0,
        "p10": _percentile(s, 10),
        "p50": _percentile(s, 50),
        "p90": _percentile(s, 90),
        "max": s[-1] if s else 0,
    }


def analyze_split(rows: list[dict], include_answers: bool = True) -> dict:
    by_lang = Counter(r["lang"] for r in rows)
    by_lang_region = Counter(f"{r['lang']}_{r['region']}" for r in rows)
    by_category = Counter(r["category"] for r in rows)

    grouped: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        grouped[f"{r['lang']}_{r['region']}"].append(r)

    region_stats: dict[str, dict] = {}
    for key in sorted(grouped):
        items = grouped[key]
        lang = items[0]["lang"]
        q_words = [len(r["question"].split()) for r in items]
        entry: dict = {
            "count": len(items),
            "question_words": _percentiles(q_words),
        }
        if include_answers and all("answer" in r for r in items):
            a_words = [len(r["answer"].split()) for r in items]
            a_chars = [len(r["answer"]) for r in items]
            empty_cnt = sum(1 for r in items if not r["answer"].strip())
            script_pass = sum(1 for r in items if script_ok(r["answer"], lang))
            entry["answer_words"] = _percentiles(a_words)
            entry["answer_chars"] = _percentiles(a_chars)
            entry["empty_answers"] = empty_cnt
            entry["gold_script_fidelity"] = round(script_pass / len(items), 4)
        region_stats[key] = entry

    return {
        "total": len(rows),
        "by_lang": dict(sorted(by_lang.items())),
        "by_lang_region": dict(sorted(by_lang_region.items())),
        "n_categories": len(by_category),
        "top_categories": by_category.most_common(18),
        "region_stats": region_stats,
    }


def format_markdown_report(summary: dict) -> str:
    lines = ["# BLP-2027 Task 2 — Dataset Forensics & EDA Report\n"]
    lines.append("## 1. Split Overview\n")
    lines.append("| Split | Total | Bangla (`bn`) | English (`en`) | Assamese (`as`) | Hindi (`hi`) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for split in ("train", "dev", "dev_test"):
        s = summary[split]
        bl = s["by_lang"]
        lines.append(
            f"| `{split}` | **{s['total']:,}** | {bl.get('bn', 0):,} | {bl.get('en', 0):,} | "
            f"{bl.get('as', 0):,} | {bl.get('hi', 0):,} |"
        )

    lines.append("\n## 2. Regional Breakdown & Answer Length Profile (`train`)\n")
    lines.append("| Lang_Region | Count | Q Words (p50) | Ans Words (p10 / p50 / p90) | Ans Chars (p50) | Gold Script Fidelity |")
    lines.append("| :--- | ---: | ---: | :---: | ---: | ---: |")
    for key, st in summary["train"]["region_stats"].items():
        aw = st["answer_words"]
        lines.append(
            f"| `{key}` | {st['count']:,} | {st['question_words']['p50']} | "
            f"{aw['p10']} / **{aw['p50']}** / {aw['p90']} | {st['answer_chars']['p50']} | "
            f"{st['gold_script_fidelity']:.4f} |"
        )

    lines.append("\n## 3. Category Distribution (`train`, 18 Topics)\n")
    lines.append("| Category | Count |")
    lines.append("| :--- | ---: |")
    for cat, cnt in summary["train"]["top_categories"]:
        lines.append(f"| `{cat}` | {cnt:,} |")

    return "\n".join(lines) + "\n"


def main() -> None:
    out_dir = PROJECT_ROOT / "runs" / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = read_jsonl(DATA_DIR / "train" / "all.jsonl")
    dev_rows = read_jsonl(DATA_DIR / "dev" / "all.jsonl")
    dev_test_rows = read_jsonl(DATA_DIR / "dev_test" / "all.jsonl")

    summary = {
        "train": analyze_split(train_rows, include_answers=True),
        "dev": analyze_split(dev_rows, include_answers=True),
        "dev_test": analyze_split(dev_test_rows, include_answers=False),
    }

    json_path = out_dir / "eda_summary.json"
    md_path = out_dir / "eda_report.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = format_markdown_report(summary)
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Saved EDA summary to {json_path} and {md_path}")


if __name__ == "__main__":
    main()
