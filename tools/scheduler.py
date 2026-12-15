"""Bộ điều phối hàng đợi thí nghiệm tự động trên 14 tài khoản Kaggle (hỗ trợ cả `l4x4` và `rtx` / `6000pro`).

Cách dùng:
    python tools/scheduler.py                 # chạy liên tục tới khi hết hàng đợi / hết budget / HALT
    python tools/scheduler.py --status        # xem bảng trạng thái tất cả job trong kaggle/queue.json
    python tools/scheduler.py --dry-run       # kiểm tra phân bổ job -> tài khoản mà không push thật

Tệp điều khiển & nhật ký:
  - Hàng đợi: `kaggle/queue.json` (tự đọc lại mỗi vòng lặp: có thể thêm job mới khi đang chạy!)
  - Trạng thái: `runs/kaggle/scheduler_state.json` (ghi atomic chống hỏng file)
  - Sự kiện: `runs/kaggle/scheduler_events.log` (PUSH / DONE / RETRY / FAIL / WAVE_DONE / HALT / FINISHED)
  - Bảng điểm tổng hợp: `runs/kaggle/results.csv`
  - Phanh khẩn cấp: tạo file `runs/kaggle/scheduler.halt` (ngừng push mới, chờ các run đang chạy tải xong kết quả)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import glob
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "kaggle" / "queue.json"
RUNS = ROOT / "runs" / "kaggle"
STATE = RUNS / "scheduler_state.json"
EVENTS = RUNS / "scheduler_events.log"
RESULTS = RUNS / "results.csv"
HALT_FILE = RUNS / "scheduler.halt"
TOOL = [sys.executable, str(ROOT / "tools" / "kaggle_run.py")]

sys.path.insert(0, str(ROOT / "tools"))
import kaggle_run as kr  # noqa: E402


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def event(kind: str, text: str) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    line = f"{now()} {kind} {text}"
    print(line, flush=True)
    with open(EVENTS, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def load_state(queue: dict) -> dict:
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"started": now(), "jobs": {}}
    for job in queue["jobs"]:
        entry = state["jobs"].setdefault(job["id"], {"status": "pending", "attempts": 0, "tried_accounts": []})
        if job.get("adopt") and entry["status"] == "pending":
            entry.update(status="running", account=job["account"], kernel_id=job["adopt"], pushed_at=now(), attempts=1)
    return state


def save_state(state: dict) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    for delay in (0.05, 0.1, 0.2, 0.4, 0.8):
        try:
            tmp.replace(STATE)
            return
        except PermissionError:
            # A concurrent Windows reader can briefly deny replacement.
            time.sleep(delay)
    tmp.replace(STATE)


def tool(*args: str) -> tuple[int, str]:
    proc = subprocess.run([*TOOL, *args], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def push_job(job: dict, acc_alias: str, default_profile: str | None = None, dry_run: bool = False) -> tuple[str, str | None]:
    args = ["push", "--experiment", job["experiment"], "--account", acc_alias, "--no-wait", "--force"]
    prof = job.get("profile") or default_profile
    if prof:
        args += ["--profile", prof]
    if job.get("name"):
        args += ["--name", job["name"]]
    overrides = {**(job.get("set") or {}), **(job.get("set_by_account") or {}).get(acc_alias, {})}
    for key, value in overrides.items():
        args += ["--set", f"{key}={json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value}"]
    if job.get("notebook"):
        args += ["--notebook", job["notebook"]]
    if job.get("no_scorer_kernel"):
        args += ["--no-scorer-kernel"]
    for ds in job.get("datasets") or []:
        args += ["--dataset", ds]
    for ms in job.get("models") or []:
        args += ["--model-source", ms]
    for ks in job.get("kernels") or []:
        args += ["--kernel-source", ks]
    if job.get("why"):
        args += ["--why", job["why"]]
    if dry_run:
        args += ["--dry-run"]
    code, out = tool(*args)
    if dry_run:
        return ("dry" if code == 0 else "error"), out.splitlines()[0] if out else ""
    kernel = re.search(r"Push (\S+/\S+)", out)
    if code == 0 and "successfully pushed" in out.lower() and kernel:
        return "ok", kernel.group(1)
    if "maximum batch gpu session" in out.lower():
        return "busy", None
    if "weekly gpu quota" in out.lower() or "hết quota gpu" in out.lower():
        return "quota", None
    return "error", out.strip()[-600:]


def latest_fetched_dir(kernel_id: str) -> Path | None:
    slug = kernel_id.split("/")[1]
    fetched = sorted(glob.glob(str(RUNS / slug / "2*")))
    return Path(fetched[-1]) if fetched else None


def summarize(job: dict, kernel_id: str, folder: Path | None = None) -> dict | None:
    folder = folder or latest_fetched_dir(kernel_id)
    if folder is None:
        return None
    summaries = sorted(p for p in folder.rglob("best_dev_summary.json") if "sealed_dev_test" not in p.parts)
    if not summaries:
        return {"ok": False, "reason": "thiếu best_dev_summary.json", "dir": str(folder)}
    s = json.loads(summaries[-1].read_text(encoding="utf-8"))
    run_dir = summaries[-1].parent
    by_lang = {k: round(float(v["BS_F1"]), 2) for k, v in (s.get("by_lang") or {}).items()}
    by_reg = {k: round(float(v["BS_F1"]), 2) for k, v in (s.get("by_region") or {}).items()}
    return {
        "ok": True,
        "dir": str(run_dir.relative_to(ROOT)),
        "BS_F1": round(float(s["BS_F1"]), 2),
        "BS_P": round(float(s.get("BS_P", 0.0)), 2),
        "BS_R": round(float(s.get("BS_R", 0.0)), 2),
        "ROUGE_L": round(float(s.get("ROUGE_L", 0.0)), 2),
        "Script": round(float(s.get("Script", 0.0)), 2),
        "best_epoch": s.get("epoch"),
        "by_lang": by_lang,
        "by_region": by_reg,
        "seconds": round(float(s.get("seconds") or 0.0)),
    }


def append_result(job: dict, entry: dict, info: dict) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    new = not RESULTS.exists()
    with open(RESULTS, "a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(
                [
                    "job",
                    "wave",
                    "experiment",
                    "name",
                    "profile",
                    "account",
                    "kernel_id",
                    "BS_F1",
                    "BS_P",
                    "BS_R",
                    "ROUGE_L",
                    "Script",
                    "by_lang_BS_F1",
                    "by_region_BS_F1",
                    "seconds",
                    "dir",
                    "set",
                ]
            )
        writer.writerow(
            [
                job["id"],
                job.get("wave", ""),
                job["experiment"],
                job.get("name") or "",
                job.get("profile") or "",
                entry["account"],
                entry["kernel_id"],
                info["BS_F1"],
                info["BS_P"],
                info["BS_R"],
                info["ROUGE_L"],
                info["Script"],
                json.dumps(info["by_lang"], ensure_ascii=False),
                json.dumps(info["by_region"], ensure_ascii=False),
                info["seconds"],
                info["dir"],
                json.dumps(job.get("set") or {}, ensure_ascii=False),
            ]
        )


def status_table(queue: dict, state: dict) -> None:
    for job in queue["jobs"]:
        if not job.get("enabled", True):
            continue
        e = state["jobs"].get(job["id"], {"status": "pending"})
        extra = (
            f"BS-F1={e['BS_F1']:6.2f} (P={e.get('BS_P',0):5.2f}/R={e.get('BS_R',0):5.2f})"
            if "BS_F1" in e
            else e.get("error", "")[:60]
        )
        print(f"{job['id']:<26} wave={str(job.get('wave','-')):<6} {e['status']:<9} {e.get('account',''):<8} {extra}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--hold-profile", action="append", default=[],
                        help="Poll existing runs without dispatching jobs on this profile")
    parser.add_argument("--interval", type=int, default=45)
    args = parser.parse_args()

    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    state = load_state(queue)

    if args.status:
        status_table(queue, state)
        return

    all_env_accs = list(kr.accounts().keys())
    accounts = [a for a in (queue.get("accounts") or all_env_accs) if a in all_env_accs]
    default_profile = queue.get("default_profile")
    limit = queue.get("max_per_account", 1)

    if args.dry_run:
        enabled_jobs = [j for j in queue["jobs"] if j.get("enabled", True)]
        print(f"[DRY-RUN] {len(enabled_jobs)} enabled jobs across {len(accounts)} accounts (max_per_account={limit})")
        for i, j in enumerate(enabled_jobs):
            acc = j.get("account") or accounts[i % len(accounts)]
            res, detail = push_job(j, acc, default_profile=default_profile, dry_run=True)
            print(f"  {j['id']:<26} -> {acc:<8} [{res}] {detail}")
        return

    save_state(state)

    started = datetime.fromisoformat(state["started"])
    min_bs_f1 = float(queue.get("halt_if_bs_f1_below", 25.0))
    busy_until: dict[str, float] = {}
    rr_idx = 0
    announced_waves = set(state.get("waves_done", []))
    event("START", f"accounts={accounts}, max_per_account={limit}, profile={default_profile or 'config_default'}")

    while True:
        queue = json.loads(QUEUE.read_text(encoding="utf-8"))
        all_env_accs = list(kr.accounts().keys())
        accounts = [a for a in (queue.get("accounts") or all_env_accs) if a in all_env_accs]
        enabled_jobs = {j["id"]: j for j in queue["jobs"] if j.get("enabled", True)}
        budget_s = float(queue.get("budget_hours", 72)) * 3600
        if set(enabled_jobs) - set(state["jobs"]):
            state = load_state(queue)

        halted = HALT_FILE.exists() or bool(state.get("halt"))
        over_budget = (datetime.now() - started).total_seconds() > budget_s

        # 1) Kiểm tra song song trạng thái mọi job đang chạy
        running_items = [(jid, e) for jid, e in state["jobs"].items() if jid in enabled_jobs and e["status"] == "running"]
        if running_items:
            with concurrent.futures.ThreadPoolExecutor(min(14, len(running_items))) as ex:
                futs = {
                    ex.submit(kr.kernel_status, {"account": e["account"], "kernel_id": e["kernel_id"]}): jid
                    for jid, e in running_items
                }
                for fut in concurrent.futures.as_completed(futs):
                    jid = futs[fut]
                    st = fut.result()
                    if st in kr.TERMINAL:
                        state["jobs"][jid].update(status="fetching", kaggle_status=st, finished_at=now())

        # 2) Push job mới vào các tài khoản còn slot rảnh
        if not halted and not over_budget and accounts:
            running_cnt = {
                a: sum(jid in enabled_jobs and e["status"] == "running" and e.get("account") == a for jid, e in state["jobs"].items())
                for a in accounts
            }
            for job_id, job in enabled_jobs.items():
                if (job.get("profile") or default_profile) in args.hold_profile:
                    continue
                entry = state["jobs"][job_id]
                if entry["status"] != "pending":
                    continue
                deps = job.get("after", [])
                ok_set = {"done"} if job.get("after_ok", True) else {"done", "failed"}
                if any(state["jobs"].get(d, {}).get("status") not in ok_set for d in deps):
                    continue

                req_kernel_slugs = {ks.split("/")[-1] for ks in (job.get("kernels") or [])}
                affinity_accs = {
                    state["jobs"][d]["account"]
                    for d in deps
                    if state["jobs"].get(d, {}).get("kernel_id", "").split("/")[-1] in req_kernel_slugs
                    and state["jobs"].get(d, {}).get("account") in accounts
                }
                prim_acc = job.get("account")
                allow_fb = bool(job.get("allow_account_fallback", str(job.get("wave", "")).startswith("W6")))
                if affinity_accs:
                    allowed = [a for a in accounts if a in affinity_accs]
                elif prim_acc:
                    if allow_fb:
                        pool_fb = [a for a in (job.get("accounts") or accounts) if a in accounts and a != prim_acc]
                        allowed = ([prim_acc] if prim_acc in accounts else []) + pool_fb
                    else:
                        allowed = [prim_acc] if prim_acc in accounts else []
                else:
                    allowed = [a for a in (job.get("accounts") or accounts) if a in accounts]

                tried = set(entry.get("tried_accounts") or [])
                rr_order = [accounts[(rr_idx + i) % len(accounts)] for i in range(len(accounts))]
                candidates = sorted(
                    (a for a in allowed if running_cnt.get(a, 0) < limit and busy_until.get(a, 0) <= time.time()),
                    key=lambda a: (
                        0 if (prim_acc and a == prim_acc) else 1,
                        running_cnt.get(a, 0),
                        a in tried,
                        rr_order.index(a) if a in rr_order else 999,
                    ),
                )
                unqual_k_reqs = [ks for ks in (job.get("kernels") or []) if "/" not in ks]
                unqual_d_reqs = [ds for ds in (job.get("datasets") or []) if "/" not in ds]
                for acc in candidates:
                    acc_user = kr.account(acc)["username"]
                    if unqual_k_reqs:
                        k_to_chk = unqual_k_reqs if (prim_acc and acc != prim_acc) else [ks for ks in unqual_k_reqs if ks.startswith("stage-")]
                        if k_to_chk:
                            st_list = [kr.kernel_status({"account": acc, "kernel_id": f"{acc_user}/{ks}"}) for ks in k_to_chk]
                            if any(s in {"error", "cancelacknowledged", "cancelrequested"} for s in st_list):
                                busy_until[acc] = time.time() + 600
                                continue
                            if any(s != "complete" for s in st_list):
                                continue
                    if prim_acc and acc != prim_acc and unqual_d_reqs:
                        ds_ok = all(
                            "ready" in kr.kaggle(kr.account(acc), "datasets", "status", f"{acc_user}/{ds}", check=False).lower()
                            for ds in unqual_d_reqs
                        )
                        if not ds_ok:
                            continue
                    res, detail = push_job(job, acc, default_profile=default_profile)
                    if res == "ok" and detail:
                        entry.update(
                            status="running",
                            account=acc,
                            kernel_id=detail,
                            pushed_at=now(),
                            attempts=entry["attempts"] + 1,
                            tried_accounts=list(dict.fromkeys([*tried, acc])),
                        )
                        running_cnt[acc] = running_cnt.get(acc, 0) + 1
                        rr_idx = (accounts.index(acc) + 1) % len(accounts)
                        event("PUSH", f"{job_id} -> {acc} ({detail})")
                        break
                    if res == "busy":
                        busy_until[acc] = time.time() + 60
                        continue
                    if res == "quota":
                        if busy_until.get(acc, 0) <= time.time():
                            event("QUOTA", f"{acc} hết quota tuần, tạm nghỉ 30 phút")
                        busy_until[acc] = time.time() + 1800
                        continue
                    entry.update(
                        status="failed" if entry["attempts"] >= 1 else "pending",
                        attempts=entry["attempts"] + 1,
                        error=detail or "push error",
                        tried_accounts=list(dict.fromkeys([*tried, acc])),
                    )
                    event("FAIL" if entry["status"] == "failed" else "RETRY", f"{job_id}@{acc}: {(detail or '')[-220:]}")
                    break
        save_state(state)

        # 3) Tải kết quả & tổng hợp các job đã chạy xong
        for job_id, entry in state["jobs"].items():
            if job_id not in enabled_jobs or entry["status"] != "fetching":
                continue
            job = enabled_jobs[job_id]
            k_status = entry.pop("kaggle_status", "complete")
            if k_status == "complete":
                info = None
                for attempt in range(3):
                    tool("fetch", "--kernel", entry["kernel_id"], "--tail", "0")
                    info = summarize(job, entry["kernel_id"])
                    if info and info.get("ok"):
                        break
                    if attempt < 2:
                        time.sleep(45)
                if info and info.get("ok"):
                    entry.update(
                        status="done",
                        BS_F1=info["BS_F1"],
                        BS_P=info["BS_P"],
                        BS_R=info["BS_R"],
                        dir=info["dir"],
                    )
                    append_result(job, entry, info)
                    event(
                        "DONE",
                        f"{job_id}@{entry['account']} BS-F1={info['BS_F1']} (P={info['BS_P']}/R={info['BS_R']}) "
                        f"by_lang={info['by_lang']} dir={info['dir']}",
                    )
                    if info["BS_F1"] < min_bs_f1 and not job.get("allow_low"):
                        state["halt"] = f"{job_id} BS-F1={info['BS_F1']} < {min_bs_f1}: nghi lỗi pipeline!"
                        event("HALT", state["halt"])
                    continue
                entry["error"] = (info or {}).get("reason", "không tải được output")

            if entry["attempts"] < 2:
                entry.update(status="pending", error=entry.get("error", k_status))
                event("RETRY", f"{job_id} ({entry['error']})")
            else:
                entry["status"] = "failed"
                event("FAIL", f"{job_id} ({entry.get('error', k_status)})")
                if sum(e["status"] == "failed" for e in state["jobs"].values()) >= queue.get("halt_after_failures", 4):
                    state["halt"] = "Quá nhiều job lỗi liên tiếp"
                    event("HALT", state["halt"])

        for wave in sorted({j.get("wave") for j in enabled_jobs.values() if j.get("wave")}):
            members = [state["jobs"][jid] for jid, j in enabled_jobs.items() if j.get("wave") == wave]
            if wave not in announced_waves and all(m["status"] in {"done", "failed"} for m in members):
                announced_waves.add(wave)
                state["waves_done"] = sorted(announced_waves)
                event(
                    "WAVE_DONE",
                    f"{wave}: "
                    + ", ".join(f"{jid}={state['jobs'][jid].get('BS_F1', 'fail')}" for jid, j in enabled_jobs.items() if j.get("wave") == wave),
                )
        save_state(state)

        active = [e for jid, e in state["jobs"].items() if jid in enabled_jobs and e["status"] == "running"]
        pending = [e for jid, e in state["jobs"].items() if jid in enabled_jobs and e["status"] == "pending"]
        fetching = [e for jid, e in state["jobs"].items() if jid in enabled_jobs and e["status"] == "fetching"]
        idle_ok = queue.get("keep_alive", False) and not halted and not over_budget
        if not active and not fetching and (not pending or halted or over_budget) and not idle_ok:
            reason = "hết hàng đợi" if not pending else ("HALT" if halted else "hết ngân sách thời gian")
            event(
                "FINISHED",
                f"{reason}; done={sum(state['jobs'][j]['status']=='done' for j in enabled_jobs)} "
                f"failed={sum(state['jobs'][j]['status']=='failed' for j in enabled_jobs)} pending={len(pending)}",
            )
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
