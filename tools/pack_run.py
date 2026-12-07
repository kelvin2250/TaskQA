"""Gộp tối đa 4 job đơn GPU vào MỘT kernel Kaggle `l4x4` (4 × NVIDIA L4, mỗi job gán `CUDA_VISIBLE_DEVICES=i`).

Ứng dụng cực mạnh cho BLP-2027 Task 2:
  1. Huấn luyện đồng thời cả 4 model đơn ngữ Subtask 2A (`M2A_bn`, `M2A_en`, `M2A_as`, `M2A_hi`) trên 4 card L4
     chỉ trong MỘT session Kaggle duy nhất!
  2. Chạy song song 4 ablation / 4 seed trên các model 3B–8B (1 GPU L4 24GB đủ sức gánh 1 job 7B–8B LoRA bf16!).

Ví dụ sử dụng:
    # Gộp 4 ngôn ngữ của Subtask 2A vào 1 kernel L4x4 (thử smoke trước):
    python tools/pack_run.py push P2A-bn P2A-en P2A-as P2A-hi --account default --smoke
    python tools/pack_run.py push P2A-bn P2A-en P2A-as P2A-hi --account default

    # Tải kết quả của cả 4 job và tự động ghi vào scheduler_state.json + results.csv:
    python tools/pack_run.py fetch --kernel <username>/taskqa-pack-...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kaggle_run as kr  # noqa: E402
import scheduler as sched_mod  # noqa: E402

QUEUE = ROOT / "kaggle" / "queue.json"
PACK_NOTEBOOK = "taskqa_llm.ipynb"
WORK = "/kaggle/working/pack"

DRIVER = r'''import json, os, subprocess, sys, time
from pathlib import Path

CHILDREN = json.loads(__CHILDREN__)
gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()
print("\n".join(gpus), flush=True)
assert len(CHILDREN) <= len(gpus), f"Pack có {len(CHILDREN)} job nhưng máy chỉ có {len(gpus)} GPU!"

root = Path("__WORK__")
procs = []
for i, child in enumerate(CHILDREN):
    folder = root / child["job"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "child.py").write_text(child["script"], encoding="utf-8")
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(i),
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    log = open(folder / "log.txt", "w", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "child.py"], cwd=folder, stdout=log, stderr=subprocess.STDOUT, env=env)
    procs.append((child["job"], proc, log, folder))
    print(f"GPU {i} -> {child['job']} (pid={proc.pid})", flush=True)

def last_line(folder, pattern):
    lines = [l for l in (folder / "log.txt").read_text(encoding="utf-8", errors="replace").splitlines() if pattern in l]
    return lines[-1][:200] if lines else ""

started = time.time()
while any(p.poll() is None for _, p, _, _ in procs):
    time.sleep(180)
    print(f"[{(time.time() - started) / 60:.0f}m]", flush=True)
    for job, proc, _, folder in procs:
        st = "running" if proc.poll() is None else f"done rc={proc.returncode}"
        prog = last_line(folder, "TRAIN_PROGRESS") or last_line(folder, "Macro BS-F1")
        print(f"  {job}: {st} | {prog}", flush=True)

status = {}
for job, proc, log, folder in procs:
    log.close()
    status[job] = proc.returncode
    tail = (folder / "log.txt").read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
    print(f"\n===== {job} (rc={proc.returncode}) =====\n" + "\n".join(tail), flush=True)

(root / "pack_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
if all(rc != 0 for rc in status.values()):
    raise RuntimeError("Tất cả job trong pack đều lỗi! Xem pack/<job>/log.txt")
'''


def load_jobs() -> dict[str, dict]:
    return {j["id"]: j for j in json.loads(QUEUE.read_text(encoding="utf-8"))["jobs"]}


def child_overrides(job: dict, account: str, smoke: bool = False) -> dict:
    over = {**(job.get("set") or {}), **(job.get("set_by_account") or {}).get(account, {})}
    over.update(
        {
            "OUTPUT_ROOT": f"{WORK}/{job['id']}/taskqa_runs",
            "TRAIN_GPUS": 1,
            "GEN_GPUS": 1,
            "EVAL_MULTI_GPU": False,
        }
    )
    if smoke:
        over["RUN_MODE"] = "smoke"
    return over


def child_script(cfg: dict, job: dict, overrides: dict) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        code_file = kr.stage_notebook({**cfg, "notebook": PACK_NOTEBOOK}, Path(tmp), job["experiment"], overrides)
        nb = json.loads((Path(tmp) / code_file).read_text(encoding="utf-8"))
    parts = [f"# pack child: {job['id']} ({job['experiment']})"]
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        parts.append(f"# %% cell {i}\n{src}")
    return "\n\n".join(parts) + "\n"


def pack_name(job_ids: list[str], smoke: bool) -> str:
    digest = hashlib.sha1(",".join(job_ids).encode()).hexdigest()[:6]
    head = kr.slugify(job_ids[0])[:24]
    return f"{'smoke-' if smoke else ''}{head}-x{len(job_ids)}-{digest}"


def build_pack(jobs: list[dict], account: str, smoke: bool = False, profile_name: str | None = None):
    cfg = kr.load_config()
    acc = kr.account(account)
    prof_key = profile_name or "l4x4"
    profile = cfg["profiles"][prof_key]

    children = []
    datasets = list(cfg.get("datasets", {}).keys())
    kernels = [] if profile["enable_internet"] else list(cfg.get("default_kernel_sources", []))
    models = []

    for job in jobs:
        over = child_overrides(job, account, smoke)
        children.append(
            {
                "job": job["id"],
                "experiment": job["experiment"],
                "overrides": over,
                "script": child_script(cfg, job, over),
            }
        )
        datasets += job.get("datasets") or []
        kernels += list(over.get("SOURCE_KERNELS", [])) + list(job.get("kernels") or [])
        models += job.get("models") or []

    ids = [j["id"] for j in jobs]
    kernel_id = kr.kernel_id_for(cfg, acc, "pack", pack_name(ids, smoke))
    driver = DRIVER.replace("__CHILDREN__", repr(json.dumps(children, ensure_ascii=False))).replace("__WORK__", WORK)
    nb = {
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [f"Pack {len(ids)} jobs (1 GPU/job): " + ", ".join(ids)]},
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": driver.splitlines(keepends=True)},
        ],
    }
    meta = {
        "id": kernel_id,
        "title": kernel_id.split("/")[1],
        "code_file": "pack.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": cfg.get("is_private", True),
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": profile["enable_internet"],
        "dataset_sources": list(dict.fromkeys(d if "/" in d else f'{acc["username"]}/{d}' for d in datasets)),
        "competition_sources": profile.get("competition_sources", []),
        "kernel_sources": list(dict.fromkeys(k if "/" in k else f'{acc["username"]}/{k}' for k in kernels)),
        "model_sources": list(dict.fromkeys(models)),
        "machine_shape": profile["accelerator"],
    }
    return acc, prof_key, profile, kernel_id, nb, meta, children


def push_pack(jobs: list[dict], account: str, smoke: bool = False, why: str | None = None, profile_name: str | None = None, dry_run: bool = False):
    acc, prof_key, profile, kernel_id, nb, meta, children = build_pack(jobs, account, smoke, profile_name)
    stage = kr.RUNS_DIR / "_staging" / meta["title"]
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    (stage / "pack.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Pack {kernel_id} | {profile['accelerator']} | {len(children)} jobs: {', '.join(c['job'] for c in children)}")
    if dry_run:
        print("  [DRY-RUN] staged at:", stage)
        return "dry", kernel_id
    out = kr.kaggle(acc, "kernels", "push", "-p", str(stage), "--accelerator", profile["accelerator"], check=False)
    print(out.strip())
    if "maximum batch gpu session" in out.lower():
        return "busy", None
    if "weekly gpu quota" in out.lower():
        return "quota", None
    if not re.search(r"successfully pushed", out, re.I):
        return "error", out.strip()[-600:]
    version = re.search(r"version (\d+)", out)
    entries = kr.read_registry()
    entries.append(
        {
            "kernel_id": kernel_id,
            "account": account,
            "experiment": "PACK",
            "name": meta["title"],
            "profile": prof_key,
            "accelerator": profile["accelerator"],
            "overrides": {},
            "pack_members": {c["job"]: c["experiment"] for c in children},
            "version": int(version.group(1)) if version else None,
            "pushed_at": datetime.now().isoformat(timespec="seconds"),
            "status": "queued",
            "why": why,
            "dataset_sources": meta["dataset_sources"],
            "kernel_sources": meta["kernel_sources"],
            "model_sources": meta["model_sources"],
        }
    )
    kr.write_registry(entries)
    return "ok", kernel_id


def member_folder(kernel_id: str, job_id: str) -> Path | None:
    base = sched_mod.latest_fetched_dir(kernel_id)
    if base is None:
        return None
    hits = [p for p in base.rglob(job_id) if p.is_dir() and p.parent.name == "pack"]
    return hits[0] if hits else None


def cmd_push(args) -> None:
    jobs_by_id = load_jobs()
    missing = [j for j in args.jobs if j not in jobs_by_id]
    if missing:
        sys.exit(f"Job chưa khai báo trong kaggle/queue.json: {missing}")
    if len(args.jobs) > args.max:
        sys.exit(f"Tối đa {args.max} job/pack (mỗi GPU 1 job).")
    result, detail = push_pack([jobs_by_id[j] for j in args.jobs], args.account, args.smoke, args.why, args.profile, args.dry_run)
    if result not in {"ok", "dry"}:
        sys.exit(f"Push pack thất bại ({result}): {detail}")
    if result == "ok" and not args.smoke:
        queue = json.loads(QUEUE.read_text(encoding="utf-8"))
        state = sched_mod.load_state(queue)
        for jid in args.jobs:
            entry = state["jobs"].setdefault(jid, {"status": "pending", "attempts": 0})
            entry.update(status="running", account=args.account, kernel_id=detail, pushed_at=sched_mod.now(), attempts=entry.get("attempts", 0) + 1, pack=True)
        sched_mod.save_state(state)
        print(f"Đã ghi {len(args.jobs)} job vào scheduler_state.json (pack=True).")


def cmd_fetch(args) -> None:
    entries = kr.select_runs(argparse.Namespace(kernel=args.kernel, experiment=None, name=None, account=None))
    if not entries:
        sys.exit(f"Không tìm thấy {args.kernel} trong registry.json")
    entry = entries[-1]
    kr.fetch_entry(entry, False, 0)
    jobs_by_id = load_jobs()
    queue = json.loads(QUEUE.read_text(encoding="utf-8"))
    state = sched_mod.load_state(queue)
    for jid in entry.get("pack_members") or {}:
        folder = member_folder(args.kernel, jid)
        info = sched_mod.summarize(jobs_by_id.get(jid, {"id": jid, "experiment": "PACK"}), args.kernel, folder) if folder else None
        if not (info and info.get("ok")):
            print(f"  {jid}: THIẾU kết quả ({(info or {}).get('reason', 'missing pack folder')})")
            continue
        print(f"  {jid}: BS-F1={info['BS_F1']} (P={info['BS_P']}/R={info['BS_R']}) -> {info['dir']}")
        if jid in jobs_by_id and not args.smoke:
            st = state["jobs"].setdefault(jid, {"attempts": 1})
            st.update(status="done", account=entry["account"], kernel_id=args.kernel, BS_F1=info["BS_F1"], BS_P=info["BS_P"], BS_R=info["BS_R"], dir=info["dir"], finished_at=sched_mod.now(), pack=True)
            sched_mod.append_result(jobs_by_id[jid], st, info)
    if not args.smoke:
        sched_mod.save_state(state)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("push")
    p.add_argument("jobs", nargs="+")
    p.add_argument("--account", default="default")
    p.add_argument("--profile", default="l4x4")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max", type=int, default=4)
    p.add_argument("--why")
    p.set_defaults(func=cmd_push)

    f = sub.add_parser("fetch")
    f.add_argument("--kernel", required=True)
    f.add_argument("--smoke", action="store_true")
    f.set_defaults(func=cmd_fetch)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
