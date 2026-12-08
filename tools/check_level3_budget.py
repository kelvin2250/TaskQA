"""Exact GPU quota ledger for the Level-3 <=14.0B TaskQA campaign (<=60.0h hard cap across acc8, acc9, acc14)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kaggle_run as kr  # noqa: E402


def compute_w6_taskqa_gpu_hours(allowed_accts: Sequence[str] | None = None) -> tuple[float, dict[str, float], list[tuple[str, str, float]]]:
    reg_p = ROOT / "runs" / "kaggle" / "registry.json"
    accts = list(allowed_accts or ("acc8", "acc9", "acc11", "acc13", "acc14"))
    by_acct: dict[str, float] = {a: 0.0 for a in accts}
    details: list[tuple[str, str, float]] = []
    if not reg_p.exists():
        return 0.0, by_acct, details
    raw = json.loads(reg_p.read_text(encoding="utf-8"))
    runs = raw.get("runs", raw) if isinstance(raw, dict) else raw
    if isinstance(runs, dict):
        runs = list(runs.values())
    for r in runs:
        acct = r.get("account", "")
        name = str(r.get("name") or "")
        exp = str(r.get("experiment") or "")
        if acct not in by_acct:
            continue
        if not ("w6" in name.lower() or exp.startswith(("E18", "E19", "E20", "E21", "E22", "E23", "E24", "E25", "E26"))):
            continue
        ft = r.get("fetched_to")
        hrs = 0.0
        if ft and Path(ft).exists():
            for lf in Path(ft).glob("*.log"):
                try:
                    data = json.loads(lf.read_text(encoding="utf-8", errors="ignore"))
                    if isinstance(data, list) and data:
                        hrs = max(hrs, float(data[-1].get("time", 0.0)) / 3600.0)
                except Exception:
                    pass
        by_acct[acct] = by_acct.get(acct, 0.0) + hrs
        details.append((name or exp, acct, round(hrs, 2)))
    return sum(by_acct.values()), by_acct, details


def main() -> int:
    ledger_path = ROOT / "runs" / "level3_goal_budget.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    accts = ledger["allowed_accounts"]
    cap_new_h = float(ledger["hard_stop_new_gpu_hours"])

    w6_total_h, w6_by_acct, w6_details = compute_w6_taskqa_gpu_hours(accts)
    acct_left_total = 0.0
    per_acct = {}
    print("=== Level-3 <=14.0B TaskQA GPU Budget Guard (Hard Cap <= 60.0h) ===")
    for a in accts:
        acc = kr.account(a)
        q = kr.get_quota(acc)
        assert q and "gpu" in q, f"Failed to fetch live quota for {a}"
        used_h = float(q["gpu"]["used_h"])
        left_h = float(q["gpu"]["left_h"])
        acct_left_total += left_h
        w6_h = w6_by_acct.get(a, 0.0)
        per_acct[a] = {"acct_used_h": round(used_h, 2), "acct_left_h": round(left_h, 2), "taskqa_w6_gpu_h": round(w6_h, 2)}
        print(f"  {a:6s} ({acc['username']:14s}): taskqa_w6={w6_h:5.2f}h | acct_used={used_h:5.2f}h | acct_left={left_h:5.2f}h")

    budget_left = max(0.0, cap_new_h - w6_total_h)
    print(f"  TASKQA W6 SPENT : {w6_total_h:.2f}h / {cap_new_h:.2f}h hard cap  (budget_left={budget_left:.2f}h | 3-acct pool left={acct_left_total:.2f}h)")
    if w6_details:
        print(f"  W6 runs counted : {len(w6_details)} -> {w6_details[-6:]}")

    ledger["latest_check"] = {
        "taskqa_w6_gpu_h": round(w6_total_h, 2),
        "budget_left_h": round(budget_left, 2),
        "acct_pool_left_h": round(acct_left_total, 2),
        "per_account": per_acct,
        "w6_runs_count": len(w6_details),
    }
    ledger_path.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if w6_total_h > cap_new_h:
        print(f"HARD STOP TRIGGERED: taskqa_w6_gpu_h={w6_total_h:.2f}h > {cap_new_h:.2f}h cap!")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
