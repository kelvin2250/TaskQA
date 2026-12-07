"""Event-driven Wave 3A Smoke Gate verifier + Immediate Ready-Job Wave 3B Launcher (exits cleanly; zero daemons)."""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kaggle_run as kr  # noqa: E402
import scheduler as sc  # noqa: E402

SMOKE_IDS = [
    "W3-smoke-v23-merge-mbr",
    "W3-smoke-v23-simpo-janus",
    "W3-smoke-v23-synth",
]

WAVE3B_PUSH_IDS = [
    "W3-I1-qwen3-14b-merge-sweep",
    "W3-M0-qwen3-14b-cultura-mbr",
    "W3-S1-qwen3-14b-simpo-v23",
    "W3-T3-qwen3-14b-janus-s2027",
    "W3-P0-synth-as-bridge",
    "W3-X1-qwen3-32b-v23-clean",
]

FALLBACKS = {
    "এই বিষয়ে নির্দিষ্ট তথ্য পাওয়া যায়নি।",
    "Specific information on this topic is not available.",
    "এই বিষয়ত নিৰ্দিষ্ট তথ্য উপলব্ধ নহয়।",
    "इस विषय पर सटीक जानकारी उपलब्ध नहीं है।",
}


def push_ready_w3b(state: dict, jobs_map: dict, default_prof: str) -> None:
    for jid in WAVE3B_PUSH_IDS:
        entry = state["jobs"][jid]
        if entry["status"] != "pending":
            continue
        job = jobs_map[jid]
        deps = job.get("after", [])
        if any(state["jobs"].get(d, {}).get("status") != "done" for d in deps):
            continue
        acc = job["account"]
        res, detail = sc.push_job(job, acc, default_profile=default_prof)
        if res == "ok" and detail:
            entry.update(
                status="running",
                account=acc,
                kernel_id=detail,
                pushed_at=sc.now(),
                attempts=entry.get("attempts", 0) + 1,
                tried_accounts=list(dict.fromkeys([*(entry.get("tried_accounts") or []), acc])),
            )
            sc.event("PUSH", f"{jid} -> {acc} ({detail})")
            sc.save_state(state)
        elif res == "busy":
            print(f"  [{jid}@{acc}] session teardown busy; will retry next cycle...", flush=True)
        else:
            sys.exit(f"Failed pushing Wave 3B job {jid} on {acc}: [{res}] {detail}")


def audit_smoke(jid: str, state: dict, jobs_map: dict) -> bool:
    entry = state["jobs"][jid]
    job = jobs_map[jid]
    kst = entry.pop("kaggle_status", "complete")
    _, out_f = sc.tool("fetch", "--kernel", entry["kernel_id"], "--tail", "40")
    if kst != "complete":
        print(f"!!! SMOKE ERROR on {jid} ({kst}):\n{out_f[-2500:]}", flush=True)
        entry.update(status="failed", error=kst)
        sc.save_state(state)
        return False
    info = sc.summarize(job, entry["kernel_id"])
    if not (info and info.get("ok")):
        print(f"!!! SMOKE MISSING SUMMARY on {jid}:\n{out_f[-2500:]}", flush=True)
        entry.update(status="failed", error=(info or {}).get("reason", "missing summary"))
        sc.save_state(state)
        return False

    run_dir = ROOT / info["dir"]
    dev_sub_path = run_dir / "submission_dev" / "task.jsonl"
    dev_sub = [json.loads(line) for line in dev_sub_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n_fb = sum(1 for r in dev_sub if r["answer"].strip() in FALLBACKS or not r["answer"].strip())
    print(
        f"  [{jid}] BS_F1={info['BS_F1']:.2f} (P={info['BS_P']:.2f}/R={info['BS_R']:.2f}) | "
        f"Script={info['Script']:.2f}% | dev_n={len(dev_sub)} | fallbacks={n_fb} | by_lang={info['by_lang']}",
        flush=True,
    )
    if n_fb != 0 or info["Script"] < 100.0:
        print(f"!!! SMOKE GATE QUALITY FAIL on {jid}: fallbacks={n_fb}, Script={info['Script']}", flush=True)
        entry.update(status="failed", error=f"fallbacks={n_fb}, Script={info['Script']}")
        sc.save_state(state)
        return False

    if jid == "W3-smoke-v23-merge-mbr":
        sw_p = run_dir / "merge_sweep_results.json"
        mbr_p = run_dir / "dev_mbr_cands.jsonl"
        if not (sw_p.exists() and mbr_p.exists()):
            print(f"!!! Missing merge_sweep_results.json or dev_mbr_cands.jsonl in {run_dir}", flush=True)
            return False

    if jid == "W3-smoke-v23-synth":
        fetched_root = sc.latest_fetched_dir(entry["kernel_id"])
        syn_files = list(fetched_root.rglob("as_bridge_train.jsonl")) if fetched_root else []
        if len(syn_files) != 1:
            print(f"!!! Expected 1 as_bridge_train.jsonl in {fetched_root}, got {syn_files}", flush=True)
            return False
        syn_rows = [json.loads(line) for line in syn_files[0].read_text(encoding="utf-8").splitlines() if line.strip()]
        print(f"  [{jid}] Verified as_bridge_train.jsonl ({len(syn_rows)} clean Assamese pairs)", flush=True)
        if len(syn_rows) < 2:
            return False

    entry.update(status="done", BS_F1=info["BS_F1"], BS_P=info["BS_P"], BS_R=info["BS_R"], dir=info["dir"])
    sc.append_result(job, entry, info)
    sc.event(
        "DONE",
        f"{jid}@{entry['account']} BS-F1={info['BS_F1']} (P={info['BS_P']}/R={info['BS_R']}) "
        f"by_lang={info['by_lang']} dir={info['dir']}",
    )
    sc.save_state(state)
    return True


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    queue = json.loads(sc.QUEUE.read_text(encoding="utf-8"))
    state = sc.load_state(queue)
    jobs_map = {j["id"]: j for j in queue["jobs"]}
    default_prof = queue.get("default_profile", "rtx")

    # Ensure any pending smoke is pushed
    for jid in SMOKE_IDS:
        entry = state["jobs"][jid]
        if entry["status"] in {"done", "running"}:
            print(f"  Smoke {jid}: {entry['status']} ({entry.get('kernel_id')})", flush=True)
            continue
        job = jobs_map[jid]
        acc = job["account"]
        res, detail = "busy", ""
        for _att in range(12):
            res, detail = sc.push_job(job, acc, default_profile=default_prof)
            if res != "busy":
                break
            print(f"  [{jid}@{acc}] waiting 15s for prior session teardown...", flush=True)
            time.sleep(15)
        if res != "ok" or not detail:
            sys.exit(f"Failed pushing smoke {jid} on {acc}: [{res}] {detail}")
        entry.update(
            status="running",
            account=acc,
            kernel_id=detail,
            pushed_at=sc.now(),
            attempts=entry.get("attempts", 0) + 1,
            tried_accounts=list(dict.fromkeys([*(entry.get("tried_accounts") or []), acc])),
        )
        sc.event("PUSH", f"{jid} -> {acc} ({detail})")
    sc.save_state(state)

    # Immediately launch any Wave 3B job whose smoke dependencies already passed!
    push_ready_w3b(state, jobs_map, default_prof)

    t0 = time.time()
    while True:
        active_smokes = [jid for jid in SMOKE_IDS if state["jobs"][jid]["status"] == "running"]
        if active_smokes:
            with concurrent.futures.ThreadPoolExecutor(len(active_smokes)) as ex:
                futs = {ex.submit(kr.kernel_status, state["jobs"][jid]): jid for jid in active_smokes}
                statuses = {futs[f]: f.result() for f in concurrent.futures.as_completed(futs)}
            print(
                f"[+{(time.time() - t0) / 60:.1f}m] "
                + ", ".join(f"{k}@{state['jobs'][k]['account']}={v}" for k, v in statuses.items()),
                flush=True,
            )
            for jid, st in statuses.items():
                if st in kr.TERMINAL:
                    state["jobs"][jid].update(status="fetching", kaggle_status=st, finished_at=sc.now())
                    sc.save_state(state)
                    if not audit_smoke(jid, state, jobs_map):
                        sys.exit(f"HALT: Smoke {jid} failed!")

        push_ready_w3b(state, jobs_map, default_prof)

        all_smokes_done = all(state["jobs"][jid]["status"] == "done" for jid in SMOKE_IDS)
        all_w3b_pushed = all(state["jobs"][jid]["status"] in {"running", "done"} for jid in WAVE3B_PUSH_IDS)
        if all_smokes_done and all_w3b_pushed:
            break
        time.sleep(25)

    state["waves_done"] = sorted(set([*(state.get("waves_done") or []), "W3A_smoke"]))
    sc.save_state(state)

    print("\nWaiting 30s to verify live Kaggle worker status across all 6 RTX PRO 6000 accounts...", flush=True)
    time.sleep(30)
    with concurrent.futures.ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(kr.kernel_status, state["jobs"][jid]): jid for jid in WAVE3B_PUSH_IDS}
        live_st = {futs[f]: f.result() for f in concurrent.futures.as_completed(futs)}
    for jid in WAVE3B_PUSH_IDS:
        e = state["jobs"][jid]
        print(f"  {jid:<30} | account={e['account']:<8} | kernel={e['kernel_id']:<48} | kaggle_status={live_st[jid]}", flush=True)
        if live_st[jid] in {"error", "cancelacknowledged", "cancelrequested"}:
            sys.exit(f"Immediate error detected on {jid}: {live_st[jid]}")

    print("\n=== Final Scheduler Status Table ===", flush=True)
    sc.status_table(queue, state)
    print("\nSUCCESS: All 3 Wave 3A smokes PASSED & all 6 Wave 3B RTX PRO 6000 jobs are LIVE!", flush=True)


if __name__ == "__main__":
    main()
