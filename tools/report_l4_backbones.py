"""Report complete Dev and audited Dev-test scores for the L4 backbone wave."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import kaggle_run as kr
from unseal_dev_test import AUDIT_LOG


LANGS = ("as", "bn", "en", "hi")
COUNTS = {"dev": 5146, "dev_test": 10392}
DATA = kr.ROOT / "external" / "blp27_task2" / "data"
STATE = kr.RUNS_DIR / "scheduler_state.json"
QUEUE = kr.ROOT / "kaggle" / "queue.json"
REPORT = kr.RUNS_DIR / "l4_backbone_scores.md"
CONTROL = "L4-backbone-qwen25-7b-eval-full"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def expected_rows() -> dict[str, dict[str, str]]:
    splits = {}
    for split, count in COUNTS.items():
        with (DATA / split / "all.jsonl").open(encoding="utf-8-sig") as f:
            rows = {str(row["id"]): row["lang"] for row in map(json.loads, f)}
        if len(rows) != count or set(rows.values()) != set(LANGS):
            raise ValueError(f"Unexpected official {split} ID or language coverage")
        splits[split] = rows
    return splits


def check_scores(summary: dict, rows: list[dict], expected: dict[str, str]) -> None:
    counts = Counter(expected.values())
    if len(rows) != len(expected) or {str(r["id"]): r["lang"] for r in rows} != expected:
        raise ValueError("Scorer rows differ from official split IDs or languages")
    if summary["n_qa"] != len(expected) or {k: x["n"] for k, x in summary["by_lang"].items()} != counts:
        raise ValueError("Scorer summary counts differ from official split")
    for metric in ("BS_F1", "BS_P", "BS_R"):
        mean = sum(summary["by_lang"][lang][metric] for lang in LANGS) / len(LANGS)
        if abs(summary[metric] - mean) > 1e-6:
            raise ValueError(f"Incorrect four-language macro {metric}")


def read_full_run(job: dict, state: dict, expected: dict) -> dict:
    run = kr.ROOT / state["dir"]
    manifest = read_json(run / "manifest.json")
    cfg = manifest["config"]
    required = {"RUN_MODE": "full", "SUBTASK": "2B", "SEAL_DEV_TEST": True,
                "EVAL_DEV_TEST": True, "MODEL_NAME": job["set"]["MODEL_NAME"]}
    if manifest["n_cuda"] != 4 or "NVIDIA L4" not in manifest["gpu_name"]:
        raise ValueError("Manifest lacks four L4 GPUs")
    if any(cfg.get(key) != value for key, value in required.items()):
        raise ValueError("Run manifest differs from the queued evaluation protocol")

    dev = read_json(run / "best_dev_summary.json")
    dev_rows = kr.read_csv_rows(run / "best_dev_scores.csv")
    check_scores(dev, dev_rows, expected["dev"])
    sealed = run / "sealed_dev_test"
    dt = read_json(sealed / "dev_test_summary.json")
    check_scores(dt, kr.read_csv_rows(sealed / "dev_test_scores.csv"), expected["dev_test"])
    task = run / "submission_dev_test" / "task.jsonl"
    with task.open(encoding="utf-8-sig") as f:
        answers = list(map(json.loads, f))
    if len(answers) != COUNTS["dev_test"] or {str(a["id"]): a["lang"] for a in answers} != expected["dev_test"]:
        raise ValueError("Submission coverage differs from official Dev-test")
    if len({a["model"] for a in answers}) != 1 or any(not a["answer"].strip() for a in answers):
        raise ValueError("Submission must have one model and no empty answers")

    relative_run = run.resolve().relative_to(kr.ROOT)
    audited = set()
    if AUDIT_LOG.exists():
        audited = {Path(r["run_dir"]) for r in map(json.loads, AUDIT_LOG.read_text(encoding="utf-8").splitlines())}
    if relative_run not in audited:
        subprocess.run(
            [sys.executable, str(kr.ROOT / "tools" / "unseal_dev_test.py"), str(run),
             "--reason", f"Báo cáo điểm đầy đủ của {job['id']} trong so sánh backbone L4"],
            check=True,
        )
    return {"dev": dev, "dt": dt, "rows": dev_rows, "path": relative_run}


def delta(reference: dict | None, candidate: dict | None) -> str:
    if reference is None or candidate is None:
        return "—"
    ci = kr.paired_macro_bootstrap_ci(reference["rows"], candidate["rows"])
    gain = candidate["dev"]["BS_F1"] - reference["dev"]["BS_F1"]
    return f"{gain:+.2f} [{ci['ci95_lo']:+.2f}, {ci['ci95_hi']:+.2f}]"


def metric_cells(result: dict | None, split: str) -> str:
    if result is None:
        return "—"
    scores = result[split]
    return " / ".join(f"{scores[key]:.2f}" for key in ("BS_F1", "BS_P", "BS_R"))


def refresh(expected: dict, completed: dict) -> tuple[int, int]:
    jobs = {j["id"]: j for j in read_json(QUEUE)["jobs"] if j.get("enabled") and j["wave"] == "L4_backbone"}
    state = read_json(STATE)["jobs"]
    full = {job_id: j for job_id, j in jobs.items() if job_id.endswith("-full")}
    errors = {}
    for job_id, job in full.items():
        entry = state.get(job_id, {})
        if entry.get("status") != "done" or job_id in completed:
            continue
        try:
            completed[job_id] = read_full_run(job, entry, expected)
        except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
            errors[job_id] = str(error)

    lines = [
        "# So sánh backbone TaskQA 2B trên 4×L4", "",
        "Mỗi mô hình được SFT trên cùng dữ liệu bốn ngôn ngữ. E26 chạy lại với cùng RAG có ngưỡng và CULTURA-MBR, tắt GenMBR.",
        "Dev gồm 5.146 câu. Dev-test gồm 10.392 câu và được mở niêm phong có ghi audit để báo cáo.",
        "Các điểm là BERTScore macro trên thang 0–100. Khoảng tin cậy 95% của chênh lệch dùng paired bootstrap phân tầng theo ngôn ngữ trên Dev.", "",
        "Trạng thái `running` của scheduler gồm cả notebook đang chờ GPU trên Kaggle.", "",
        "| Mô hình | Account | Smoke SFT | SFT full | Smoke E26 | E26 full | Dev E26 F1/P/R | Dev-test E26 F1/P/R | Δ Dev E26 so với SFT cùng model [CI] | Δ Dev E26 so với Qwen 2.5 [CI] |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for eval_id, job in full.items():
        if not eval_id.endswith("-eval-full"):
            continue
        prefix = eval_id.removesuffix("-eval-full")
        train_id = f"{prefix}-train-full"
        combo, greedy = completed.get(eval_id), completed.get(train_id)
        stages = [state.get(f"{prefix}-{suffix}", {}).get("status", "pending")
                  for suffix in ("train-smoke", "train-full", "eval-smoke", "eval-full")]
        cells = [job["set"]["MODEL_NAME"], job["account"], *stages, metric_cells(combo, "dev"),
                 metric_cells(combo, "dt"), delta(greedy, combo),
                 "—" if eval_id == CONTROL else delta(completed.get(CONTROL), combo)]
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## Điểm theo ngôn ngữ và dấu vết run", "",
              "| Run | Dev macro F1/P/R | Dev-test macro F1/P/R | Dev AS/BN/EN/HI | Dev-test AS/BN/EN/HI | Thư mục |",
              "|---|---|---|---|---|---|"]
    for job_id, result in completed.items():
        lang_scores = [" / ".join(f"{result[split]['by_lang'][lang]['BS_F1']:.2f}" for lang in LANGS)
                       for split in ("dev", "dt")]
        path = result["path"].as_posix()
        cells = [job_id, metric_cells(result, "dev"), metric_cells(result, "dt"), *lang_scores,
                 f"[run](../../{path})"]
        lines.append("| " + " | ".join(cells) + " |")
    if errors:
        lines += ["", "## Lỗi xác minh", ""]
        lines.extend(f"- `{job_id}` — {error}" for job_id, error in errors.items())

    temporary = REPORT.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    return len(completed), len(full)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    expected = expected_rows()
    completed = {}
    while True:
        try:
            done, total = refresh(expected, completed)
        except (PermissionError, json.JSONDecodeError):
            if not args.watch:
                raise
        else:
            if not args.watch or done == total:
                print(f"Wrote {REPORT.relative_to(kr.ROOT)} with {done}/{total} verified full runs.")
                return
        time.sleep(45)


if __name__ == "__main__":
    main()
