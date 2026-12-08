"""Điều phối chạy taskqa_llm.ipynb trên Kaggle (14 tài khoản, L4x4 / RTX PRO 6000 / T4) + Digest & Compare.

Cấu hình: kaggle/kaggle_run.json (profiles GPU, datasets). Tài khoản: .env
    KAGGLE_USERNAME=...            KAGGLE_API_TOKEN=KGAT_...          # tài khoản "default"
    KAGGLE_USERNAME_ACC2=...       KAGGLE_API_TOKEN_ACC2=KGAT_...     # tài khoản "acc2" .. "acc14"

Mỗi experiment là một kernel riêng <username>/taskqa-<experiment>[-<name>], chạy song song không đè nhau.
Mọi lần push ghi vào runs/kaggle/registry.json (atomic merge an toàn cho nhiều tiến trình).

Ví dụ sử dụng:
    python tools/kaggle_run.py accounts                         # liệt kê 14 tài khoản + kiểm tra quyền l4x4 / rtx
    python tools/kaggle_run.py quota --all                      # kiểm tra tổng giờ GPU còn lại của cả 14 tài khoản
    python tools/kaggle_run.py setup --all                      # đóng gói & upload dataset blp27-task2-data
    python tools/kaggle_run.py push --experiment E0_zeroshot --name smoke --set RUN_MODE=smoke
    python tools/kaggle_run.py push --experiment E3_lora_bm25 --account acc3 --profile rtx --no-wait
    python tools/kaggle_run.py runs                             # trạng thái mọi run
    python tools/kaggle_run.py runs --leaderboard               # bảng xếp hạng Dev BS-F1 (loại smoke)
    python tools/kaggle_run.py wait                             # theo dõi live.log, xong cái nào fetch + in digest cái đó
    python tools/kaggle_run.py fetch --experiment E3_lora_bm25  # tải output (mặc định bỏ qua checkpoint nặng)
    python tools/kaggle_run.py report E3_lora_bm25              # mổ xẻ chi tiết Dev theo lang / region / 18 category / lỗi nặng nhất
    python tools/kaggle_run.py compare E1_lora_base E3_lora_bm25
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "kaggle" / "kaggle_run.json"
RUNS_DIR = ROOT / "runs" / "kaggle"
REGISTRY = RUNS_DIR / "registry.json"
OVERRIDE_TAG = "# [kaggle_run] CFG overrides"
SKIP_HEAVY = r"^(?!.*\.(safetensors|bin|pt|pth|ckpt|npy|npz|pkl)$).*$"
TERMINAL = {"complete", "error", "cancelacknowledged", "cancelrequested"}
LENGTH_BUCKETS = [(1, 10), (11, 25), (26, 45), (46, 10**9)]


# ----------------------------------------------------------------------------- accounts / CLI
def load_dotenv(path: Path = ROOT / ".env") -> dict[str, str]:
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            values[key.removeprefix("export ").strip()] = value.strip().strip('"').strip("'")
    return {**values, **{k: v for k, v in os.environ.items() if k.startswith("KAGGLE_")}}


def _alias_sort_key(alias: str) -> tuple[int, int, str]:
    if alias == "default":
        return (0, 0, alias)
    m = re.fullmatch(r"acc(\d+)", alias)
    if m:
        return (1, int(m.group(1)), alias)
    return (2, 0, alias)


def accounts() -> dict[str, dict[str, str]]:
    env = load_dotenv()
    found: dict[str, dict[str, str]] = {}
    for key, user in env.items():
        match = re.fullmatch(r"KAGGLE_USERNAME(?:_(\w+))?", key)
        if not match or not user:
            continue
        alias = (match.group(1) or "default").lower()
        suffix = f"_{match.group(1)}" if match.group(1) else ""
        token = env.get(f"KAGGLE_API_TOKEN{suffix}") or env.get(f"KAGGLE_KEY{suffix}")
        if token:
            found[alias] = {
                "username": user,
                "token": token,
                "token_kind": "key" if f"KAGGLE_KEY{suffix}" in env else "api_token",
            }
    return {k: found[k] for k in sorted(found, key=_alias_sort_key)}


def account(alias: str) -> dict[str, str]:
    table = accounts()
    if alias not in table:
        sys.exit(f"Không có tài khoản '{alias}' trong .env. Hiện có: {list(table) or 'chưa có'}.")
    return table[alias]


def find_cli() -> str:
    explicit = os.environ.get("KAGGLE_CLI")
    if explicit:
        return explicit
    for cand in sorted(Path(os.environ.get("APPDATA", "")).glob("Python/Python3*/Scripts/kaggle.exe"), reverse=True):
        if int(re.sub(r"\D", "", cand.parent.parent.name) or 0) >= 311:
            return str(cand)
    sibling = Path(sys.executable).parent / "Scripts" / "kaggle.exe"
    if sibling.exists():
        return str(sibling)
    found = shutil.which("kaggle")
    if found:
        return found
    sys.exit("Không thấy Kaggle CLI >= 2. Cài bằng: py -3.13 -m pip install --user -U kaggle kagglesdk")


def find_kaggle_python() -> str:
    """Tìm Python >= 3.11 có cài sẵn kaggle>=2 + kagglesdk."""
    explicit = os.environ.get("KAGGLE_PYTHON")
    if explicit:
        return explicit
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python"
    for cand in sorted(local.glob("Python3*/python.exe"), reverse=True):
        ver = int(re.sub(r"\D", "", cand.parent.name) or 0)
        if ver >= 311:
            return str(cand)
    return sys.executable


def kaggle_env(acc: dict[str, str]) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE_") or k in {"KAGGLE_CLI", "KAGGLE_PYTHON"}}
    env.update({"KAGGLE_USERNAME": acc["username"], "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
    env["KAGGLE_KEY" if acc["token_kind"] == "key" else "KAGGLE_API_TOKEN"] = acc["token"]
    return env


def kaggle(acc: dict[str, str], *args: str, check: bool = True) -> str:
    env = kaggle_env(acc)
    proc = subprocess.run(
        [find_cli(), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    if check and proc.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} lỗi (exit {proc.returncode}):\n{out}")
    return out


# ----------------------------------------------------------------------------- config / registry / dataset staging
def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def slugify(text: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", text.lower())).strip("-")


def kernel_id_for(cfg: dict, acc: dict[str, str], experiment: str, name: str | None = None) -> str:
    return f'{acc["username"]}/{slugify("-".join(filter(None, [cfg["kernel_prefix"], experiment, name])))}'


def read_registry() -> list[dict]:
    return json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else []


def write_registry(entries: list[dict]) -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    key = lambda e: (e.get("kernel_id"), e.get("pushed_at"))
    mine = {key(e) for e in entries}
    others = [e for e in read_registry() if key(e) not in mine]
    merged = sorted(entries + others, key=lambda e: e.get("pushed_at") or "")
    tmp = REGISTRY.with_suffix(".tmp")
    tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, REGISTRY)


def select_runs(args, active_only: bool = False) -> list[dict]:
    entries = read_registry()
    picked = [
        e
        for e in entries
        if (not getattr(args, "experiment", None) or e["experiment"] == args.experiment)
        and (
            getattr(args, "name", None) == e.get("name")
            or not getattr(args, "experiment", None)
            or getattr(args, "kernel", None)
        )
        and (not getattr(args, "account", None) or e["account"] == args.account)
        and (not getattr(args, "kernel", None) or e["kernel_id"] == args.kernel)
        and (not active_only or e.get("status") not in TERMINAL)
    ]
    latest: dict[str, dict] = {}
    for e in picked:
        latest[e["kernel_id"]] = e
    return list(latest.values())


def prepare_local_dataset_bundle() -> Path:
    """Đóng gói gọn dữ liệu + official scorer/format_checker vào kaggle/_dataset_staging/blp27-task2-data."""
    bundle = ROOT / "kaggle" / "_dataset_staging" / "blp27-task2-data"
    official = ROOT / "external" / "blp27_task2"
    if not official.exists():
        sys.exit(f"Không tìm thấy {official}")
    bundle.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "dev_test"):
        src = official / "data" / split / "all.jsonl"
        dst_dir = bundle / "data" / split
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst_dir / "all.jsonl")
    for mod in ("format_checker", "scorer"):
        dst_mod = bundle / mod
        if dst_mod.exists():
            shutil.rmtree(dst_mod)
        shutil.copytree(official / mod, dst_mod, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return bundle


# ----------------------------------------------------------------------------- push
def parse_value(raw: str):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"true": True, "false": False}.get(raw.lower(), raw)


def stage_notebook(cfg: dict, stage: Path, experiment: str, overrides: dict) -> str:
    nb_path = ROOT / cfg["notebook"]
    if not nb_path.exists():
        sys.exit(f"Chưa có {nb_path}. Chạy `python tools/make_llm_notebook.py` trước.")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = [c for c in nb["cells"] if not "".join(c.get("source", [])).startswith(OVERRIDE_TAG)]
    config_idx = next(
        (i for i, c in enumerate(cells) if c["cell_type"] == "code" and "EXPERIMENTS = {" in "".join(c["source"])),
        None,
    )
    if config_idx is None:
        sys.exit("Không tìm thấy cell config (EXPERIMENTS = {...}) trong notebook.")
    source = "".join(cells[config_idx]["source"])
    if f'"{experiment}":' not in source:
        sys.exit(f"Experiment '{experiment}' không có trong EXPERIMENTS của {cfg['notebook']}.")
    source, n = re.subn(r'(?m)^EXPERIMENT = "[^"]*"', f'EXPERIMENT = "{experiment}"', source)
    if n != 1:
        sys.exit('Không tìm thấy đúng một dòng EXPERIMENT = "..." trong cell config.')
    cells[config_idx]["source"] = source.splitlines(keepends=True)
    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    if overrides:
        src = (
            f"{OVERRIDE_TAG}\n"
            f"CFG.update(json.loads({json.dumps(json.dumps(overrides, ensure_ascii=False))}))\n"
            "validate_config(CFG)\n"
            "print('Overrides:', json.dumps(CFG, ensure_ascii=False, indent=2))\n"
        )
        cells.insert(
            config_idx + 1,
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)},
        )
    nb["cells"] = cells
    code_file = nb_path.name
    (stage / code_file).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    return code_file


def cmd_push(args) -> None:
    cfg = load_config()
    acc = account(args.account)
    prof_name = args.profile or cfg["default_profile"]
    if prof_name not in cfg["profiles"]:
        sys.exit(f"Profile '{prof_name}' không tồn tại. Có: {list(cfg['profiles'])}")
    profile = cfg["profiles"][prof_name]

    overrides: dict = {}
    for item in args.set or []:
        key, sep, raw = item.partition("=")
        if not sep:
            sys.exit(f"--set cần KEY=VALUE, nhận: {item}")
        overrides[key.strip()] = parse_value(raw.strip())

    kernel_id = kernel_id_for(cfg, acc, args.experiment, args.name)
    slug = kernel_id.split("/")[1]
    stage = RUNS_DIR / "_staging" / slug
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    if getattr(args, "notebook", None):
        cfg["notebook"] = args.notebook
    code_file = stage_notebook(cfg, stage, args.experiment, overrides)

    extra_datasets = list(getattr(args, "dataset", None) or [])
    base_datasets = list(cfg.get("datasets", {}).keys())

    default_ks = [] if (args.no_scorer_kernel or profile["enable_internet"]) else list(cfg.get("default_kernel_sources", []))
    raw_ks = default_ks + list(getattr(args, "kernel_source", None) or []) + list(overrides.get("SOURCE_KERNELS", []))
    kernel_sources = list(dict.fromkeys(k if "/" in k else f'{acc["username"]}/{k}' for k in raw_ks))

    meta = {
        "id": kernel_id,
        "title": slug,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": cfg.get("is_private", True),
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": profile["enable_internet"],
        "dataset_sources": list(
            dict.fromkeys(
                [f'{acc["username"]}/{d}' for d in base_datasets]
                + [d if "/" in d else f'{acc["username"]}/{d}' for d in extra_datasets]
            )
        ),
        "competition_sources": profile.get("competition_sources", []),
        "kernel_sources": kernel_sources,
        "model_sources": list(getattr(args, "model_source", None) or []),
        "machine_shape": profile["accelerator"],
    }
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if getattr(args, "dry_run", False):
        print(f"[DRY-RUN] {kernel_id} | profile={prof_name} ({profile['accelerator']}) | stage={stage}")
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    running = select_runs(argparse.Namespace(kernel=kernel_id), active_only=True)
    if running and not args.force:
        sys.exit(
            f"{kernel_id} đang có run chưa xong ({running[-1].get('status')}). "
            "Push mới sẽ đè version đó; thêm --force nếu chắc chắn."
        )

    check_quota(acc, profile, args.experiment, args.force)
    print(
        f"Push {kernel_id} | account={args.account} | profile={prof_name} ({profile['accelerator']}, "
        f"internet={profile['enable_internet']}) | overrides={overrides or '{}'}"
    )
    push_args = ["kernels", "push", "-p", str(stage), "--accelerator", profile["accelerator"]]
    if args.timeout:
        push_args += ["-t", str(args.timeout)]

    out = ""
    for attempt in range(3):
        out = kaggle(acc, *push_args, check=False)
        print(out.strip())
        if re.search(r"successfully pushed", out, re.I) and not re.search(r"error|invalid|not found|failed", out, re.I):
            break
        if "saving the entity" not in out.lower() or attempt == 2:
            sys.exit(f"Push thất bại:\n{out}")
        time.sleep(15)

    version = re.search(r"version (\d+)", out)
    entries = read_registry()
    entries.append(
        {
            "kernel_id": kernel_id,
            "account": args.account,
            "experiment": args.experiment,
            "name": args.name,
            "profile": prof_name,
            "accelerator": profile["accelerator"],
            "overrides": overrides,
            "version": int(version.group(1)) if version else None,
            "pushed_at": datetime.now().isoformat(timespec="seconds"),
            "status": "queued",
            "why": args.why,
            "dataset_sources": meta["dataset_sources"],
            "kernel_sources": meta["kernel_sources"],
            "model_sources": meta["model_sources"],
        }
    )
    write_registry(entries)

    if not args.no_wait:
        time.sleep(25)
        cmd_wait(
            argparse.Namespace(
                kernel=kernel_id,
                experiment=None,
                name=None,
                account=None,
                interval=args.interval,
                tail=args.tail,
                all=False,
                stall_minutes=20,
            )
        )


# ----------------------------------------------------------------------------- quota
QUOTA_SNIPPET = """
import json
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest
api = KaggleApi(); api.authenticate()
def _td_sec(v):
    if hasattr(v, "total_seconds"):
        return float(v.total_seconds())
    return str(v or "0")
with api.build_kaggle_client() as k:
    r = k.kernels.kernels_api_client.get_accelerator_quota_statistics(ApiGetAcceleratorQuotaStatisticsRequest())
    out = {"quotaRefreshTime": str(getattr(r, "quota_refresh_time", "") or "")}
    for kind, attr in (("gpuQuota", "gpu_quota"), ("tpuQuota", "tpu_quota")):
        q = getattr(r, attr, None)
        if q is not None:
            out[kind] = {
                "timeUsed": _td_sec(getattr(q, "time_used", 0)),
                "timeReserved": _td_sec(getattr(q, "time_reserved", 0)),
                "totalTimeAllowed": _td_sec(getattr(q, "total_time_allowed", 0)),
            }
    print(json.dumps(out))
"""


def _seconds(text) -> float:
    match = re.match(r"\d+(?:\.\d+)?", str(text or "0"))
    return float(match.group(0)) if match else 0.0


def get_quota(acc: dict[str, str]) -> dict | None:
    proc = subprocess.run(
        [find_kaggle_python(), "-c", QUOTA_SNIPPET],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=kaggle_env(acc),
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    raw = json.loads(proc.stdout.strip().splitlines()[-1])
    result: dict = {"refresh": raw.get("quotaRefreshTime", "")}
    weekly_cfg = float(load_config().get("weekly_gpu_hours", 30)) * 3600
    for kind in ("gpu", "tpu"):
        q = raw.get(f"{kind}Quota") or {}
        used, total = _seconds(q.get("timeUsed")), _seconds(q.get("totalTimeAllowed"))
        if kind == "gpu":
            total = max(total, weekly_cfg)
        result[kind] = {"used_h": used / 3600, "total_h": total / 3600, "left_h": max(total - used, 0) / 3600}
    return result


def typical_hours(experiment: str) -> float | None:
    hours = [
        e["dev"]["seconds"] / 3600
        for e in read_registry()
        if e.get("experiment") == experiment
        and (e.get("dev") or {}).get("run_mode") == "full"
        and (e.get("dev") or {}).get("seconds")
    ]
    return max(hours) if hours else None


def check_quota(acc: dict[str, str], profile: dict, experiment: str, force: bool) -> None:
    quota = get_quota(acc)
    if quota is None:
        print("Không đọc được quota (bỏ qua kiểm tra).")
        return
    gpu = quota["gpu"]
    need = typical_hours(experiment)
    print(
        f"Quota GPU {acc['username']}: còn {gpu['left_h']:.1f}h / {gpu['total_h']:.1f}h "
        f"(refresh {quota['refresh'][:10]})" + (f"; {experiment} lần trước ~{need:.1f}h" if need else "")
    )
    if profile.get("competition_sources"):
        if gpu["left_h"] <= 0:
            print("CẢNH BÁO: quota GPU tuần = 0h; run gắn competition có thể vẫn bị từ chối.")
        return
    if gpu["left_h"] <= 0 and not force:
        sys.exit("Hết quota GPU tuần; thêm --force nếu vẫn muốn push.")


def cmd_quota(args) -> None:
    targets = accounts() if args.all else {args.account: account(args.account)}
    total_left = 0.0
    with concurrent.futures.ThreadPoolExecutor(min(14, len(targets))) as ex:
        futs = {ex.submit(get_quota, acc): (alias, acc) for alias, acc in targets.items()}
        rows = []
        for fut in concurrent.futures.as_completed(futs):
            alias, acc = futs[fut]
            rows.append((alias, acc["username"], fut.result()))
    for alias, username, q in sorted(rows, key=lambda r: _alias_sort_key(r[0])):
        if q is None:
            print(f"{alias:<9} {username:<22} (không đọc được quota)")
            continue
        g = q["gpu"]
        total_left += g["left_h"]
        print(f"{alias:<9} {username:<22} GPU còn {g['left_h']:5.1f}h / {g['total_h']:4.1f}h (đã dùng {g['used_h']:4.1f}h) | refresh {q['refresh'][:10]}")
    if len(targets) > 1:
        print(f"Tổng GPU khả dụng trên {len(targets)} tài khoản: {total_left:.1f} giờ")


# ----------------------------------------------------------------------------- status / wait / fetch
def kernel_status(entry: dict) -> str:
    out = kaggle(account(entry["account"]), "kernels", "status", entry["kernel_id"], check=False)
    match = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', out)
    return match.group(1).lower() if match else "unknown"


def refresh(entries: list[dict]) -> list[dict]:
    if not entries:
        return entries
    all_entries = read_registry()
    with concurrent.futures.ThreadPoolExecutor(min(14, len(entries))) as ex:
        statuses = list(ex.map(kernel_status, entries))
    now_str = datetime.now().isoformat(timespec="seconds")
    for e, st in zip(entries, statuses):
        e["status"] = st
        e["checked_at"] = now_str
        for stored in all_entries:
            if stored["kernel_id"] == e["kernel_id"] and stored["pushed_at"] == e["pushed_at"]:
                stored.update(e)
    write_registry(all_entries)
    return entries


def cmd_runs(args) -> None:
    entries = select_runs(args)
    if not args.leaderboard:
        entries = refresh(entries)
    if not entries:
        print("Registry trống.")
        return
    if args.leaderboard:
        entries = sorted(
            (e for e in entries if (e.get("dev") or {}).get("run_mode") == "full" and "BS_F1" in (e.get("dev") or {})),
            key=lambda e: -e["dev"]["BS_F1"],
        )
        print("Bảng xếp hạng Dev BERTScore-F1 (thang 0-100; chỉ tính run full):")
    else:
        entries = sorted(entries, key=lambda e: e["pushed_at"])
    for e in entries:
        name = e["experiment"] + (f" ({e['name']})" if e.get("name") else "")
        dev = e.get("dev") or {}
        score = (
            f"BS-F1 {dev['BS_F1']:6.2f} (P {dev.get('BS_P', 0):5.2f} / R {dev.get('BS_R', 0):5.2f}) {dev.get('run_mode', ''):<5}"
            if "BS_F1" in dev
            else " " * 36
        )
        print(
            f"{e['pushed_at']}  {e['account']:<8} {name:<24} {e['accelerator']:<17} {e['status']:<11} {score} {e['kernel_id']}"
            + (f"\n      ↳ {e['why']}" if e.get("why") else "")
        )


FATAL = re.compile(
    r"Traceback \(most recent call last\)|CUDA out of memory|OutOfMemoryError|"
    r"loss[^\n]{0,30}\bnan\b|\bnan\b[^\n]{0,10}loss|^Killed",
    re.I | re.M,
)


def fix_mojibake(line: str) -> str:
    try:
        return line.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return line


class LogWatcher:
    def __init__(self, entry: dict):
        self.entry = entry
        self.path = RUNS_DIR / entry["kernel_id"].split("/")[1] / "live.log"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.offset, self.last_growth, self.warned = 0, time.time(), set()
        self.start()

    def start(self) -> None:
        self.handle = open(self.path, "wb")
        self.proc = subprocess.Popen(
            [find_cli(), "kernels", "logs", "-f", self.entry["kernel_id"]],
            stdout=self.handle,
            stderr=subprocess.STDOUT,
            env=kaggle_env(account(self.entry["account"])),
        )

    def poll(self, stall_minutes: int) -> None:
        if self.proc.poll() is not None:
            self.handle.close()
            self.start()
            return
        data = self.path.read_bytes()
        new = data[self.offset :].decode("utf-8", errors="replace")
        self.offset = len(data)
        name = self.entry["experiment"] + (f"/{self.entry['name']}" if self.entry.get("name") else "")
        if new.strip():
            self.last_growth = time.time()
            lines = [fix_mojibake(l) for l in new.splitlines() if l.strip()]
            for l in lines[-3:]:
                print(f"    {name}@{self.entry['account']} | {l[:160]}")
            hit = FATAL.search("\n".join(lines))
            if hit and hit.group(0) not in self.warned:
                self.warned.add(hit.group(0))
                self.alert(name, f"phát hiện '{hit.group(0)}'")
        elif time.time() - self.last_growth > stall_minutes * 60 and "stall" not in self.warned:
            self.warned.add("stall")
            self.alert(name, f"không có log mới trong {stall_minutes} phút")

    def alert(self, name: str, reason: str) -> None:
        url = f"https://www.kaggle.com/code/{self.entry['kernel_id']}"
        print(f"!!! {name}: {reason}. Xem {self.path}; hủy tay nếu cần tại {url}", flush=True)

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
        self.handle.close()


def cmd_wait(args) -> None:
    pending = select_runs(args, active_only=True)
    if not pending:
        print("Không có run nào đang chạy khớp điều kiện.")
        return
    start, failed, watchers = time.time(), [], {}
    try:
        while pending:
            refresh(pending)
            print(
                f"[{datetime.now():%H:%M:%S} +{(time.time() - start) / 60:.0f}m] "
                + ", ".join(f"{e['experiment']}@{e['account']}={e['status']}" for e in pending),
                flush=True,
            )
            for e in pending:
                if e["status"] == "running":
                    watchers.setdefault(e["kernel_id"], LogWatcher(e)).poll(args.stall_minutes)
            for e in [e for e in pending if e["status"] in TERMINAL]:
                if e["kernel_id"] in watchers:
                    watchers.pop(e["kernel_id"]).stop()
                fetch_entry(e, args.all, args.tail)
                if e["status"] != "complete":
                    failed.append(e["kernel_id"])
            pending = [e for e in pending if e["status"] not in TERMINAL]
            if pending:
                time.sleep(args.interval)
    finally:
        for w in watchers.values():
            w.stop()
    if failed:
        sys.exit(f"Run lỗi/bị hủy: {failed}")


def fetch_entry(entry: dict, include_heavy: bool, tail: int) -> Path:
    acc = account(entry["account"])
    slug = entry["kernel_id"].split("/")[1]
    dest = RUNS_DIR / slug / datetime.now().strftime("%Y%m%dT%H%M%S")
    dest.mkdir(parents=True, exist_ok=True)
    out_args = ["kernels", "output", entry["kernel_id"], "-p", str(dest), "-o", "-q"]
    if not include_heavy:
        out_args += ["--file-pattern", SKIP_HEAVY]
    print(kaggle(acc, *out_args, check=False).strip())
    pulled = dest / "_pulled"
    kaggle(acc, "kernels", "pull", entry["kernel_id"], "-p", str(pulled), check=False)
    for log in dest.glob("*.log"):
        (dest / "log.txt").write_text(render_log(log), encoding="utf-8")
    for nb in pulled.glob("*.ipynb"):
        cells = render_cells(nb)
        if cells.strip():
            (dest / "cells.txt").write_text(cells, encoding="utf-8")

    run_dirs = find_run_dirs(dest)
    dev = None
    if run_dirs:
        s = load_run(run_dirs[-1])["summary"]
        dev = {
            "BS_F1": round(float(s["BS_F1"]), 2),
            "BS_P": round(float(s.get("BS_P", 0.0)), 2),
            "BS_R": round(float(s.get("BS_R", 0.0)), 2),
            "ROUGE_L": round(float(s.get("ROUGE_L", 0.0)), 2),
            "Script": round(float(s.get("Script", 0.0)), 2),
            "epoch": s.get("epoch"),
            "run_mode": s.get("run_mode"),
            "seconds": s.get("seconds"),
        }
    entries = read_registry()
    for stored in entries:
        if stored["kernel_id"] == entry["kernel_id"] and stored["pushed_at"] == entry["pushed_at"]:
            stored["fetched_to"] = str(dest.relative_to(ROOT))
            if dev:
                stored["dev"] = dev
    write_registry(entries)
    print(f"Đã tải {entry['kernel_id']} vào {dest}")
    show_tail(dest, tail)
    for run_dir in run_dirs:
        digest = render_digest(run_dir, {**entry, "fetched_to": str(dest.relative_to(ROOT))})
        (dest / "digest.md").write_text(digest, encoding="utf-8")
        print("\n" + digest)
    return dest


# ----------------------------------------------------------------------------- digest / compare (DEV ONLY)
def find_run_dirs(root: Path) -> list[Path]:
    return sorted({p.parent for p in Path(root).rglob("best_dev_summary.json") if "sealed_dev_test" not in p.parts})


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    summary = {
        k: v
        for k, v in json.loads((run_dir / "best_dev_summary.json").read_text(encoding="utf-8")).items()
        if not k.lower().startswith(("test", "dev_test"))
    }
    log_path = run_dir / "training_log.json"
    epochs = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    config = {}
    manifest_p = run_dir / "manifest.json"
    if manifest_p.exists():
        config = json.loads(manifest_p.read_text(encoding="utf-8")).get("config") or {}
    return {
        "dir": run_dir,
        "summary": summary,
        "epochs": epochs,
        "by_lang": read_csv_rows(run_dir / "best_dev_by_lang.csv"),
        "by_region": read_csv_rows(run_dir / "best_dev_by_region.csv"),
        "by_category": read_csv_rows(run_dir / "best_dev_by_category.csv"),
        "scores": read_csv_rows(run_dir / "best_dev_scores.csv"),
        "config": config,
    }


def length_table(scores: list[dict]) -> dict[str, tuple[int, float]]:
    table = {}
    for lo, hi in LENGTH_BUCKETS:
        rows = [r for r in scores if lo <= int(float(r.get("gold_words", 0))) <= hi]
        label = f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"
        if rows:
            table[label] = (len(rows), sum(float(r["BS_F1"]) for r in rows) / len(rows))
    return table


def short(text: str, n: int = 110) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text if len(text) <= n else text[: n - 1] + "…"


def render_digest(run_dir: Path, entry: dict | None = None, n_examples: int = 10) -> str:
    run = load_run(run_dir)
    s, entry = run["summary"], entry or {}
    out = [f"# Digest {entry.get('experiment', '')}{'/' + entry['name'] if entry.get('name') else ''} — {run['dir'].name}"]
    if entry.get("why"):
        out.append(f"Giả thuyết: {entry['why']}")
    out.append(
        f"Overrides: {json.dumps(entry.get('overrides') or {}, ensure_ascii=False)} | "
        f"GPU: {entry.get('accelerator', s.get('gpu_name', '?'))} | mode: {s.get('run_mode')} | "
        f"subtask: {s.get('subtask', '2B')} | epoch {s.get('epoch')} | {(s.get('seconds') or 0) / 3600:.2f}h"
    )
    if s.get("run_mode") == "smoke":
        out.append("**SMOKE: subset nhỏ để kiểm tra pipeline/GPU, KHÔNG dùng để kết luận phương pháp.**")

    lex_parts = []
    for lbl, key in (("R-1", "ROUGE_1"), ("R-L", "ROUGE_L"), ("METEOR", "METEOR"), ("BLEU", "BLEU")):
        if s.get(key) is not None:
            lex_parts.append(f"{lbl} {s[key]:.2f} (`{s[key]/100:.4f}`)")
    lex_str = (" | " + " | ".join(lex_parts)) if lex_parts else ""
    out.append(
        f"\n**Dev 2B-All (Macro 4-lang): BS-F1 {s['BS_F1']:.2f}** (`{s['BS_F1']/100:.4f}`) | "
        f"BS-P {s.get('BS_P', 0):.2f} (`{s.get('BS_P', 0)/100:.4f}`) | "
        f"BS-R {s.get('BS_R', 0):.2f} (`{s.get('BS_R', 0)/100:.4f}`){lex_str} | "
        f"Script {s.get('Script', 0):.2f}% | "
        f"Words pred/gold: {s.get('pred_words_mean', 0):.1f}/{s.get('gold_words_mean', 0):.1f} (n={s.get('n_qa')})"
    )

    if run["epochs"]:
        out.append("\nEpoch | train_loss | Dev BS-F1 | BS-P | BS-R")
        for e in run["epochs"]:
            tl = f"{e['train_loss']:.4f}" if e.get("train_loss") is not None else "   -  "
            bf = f"{e['BS_F1']:.2f}" if "BS_F1" in e else "  -  "
            bp = f"{e['BS_P']:.2f}" if "BS_P" in e else "  -  "
            br = f"{e['BS_R']:.2f}" if "BS_R" in e else "  -  "
            out.append(f"{e.get('epoch')} | {tl} | {bf} | {bp} | {br}")

    if run["by_lang"]:
        out.append(
            "\nTheo Ngôn ngữ: "
            + " | ".join(
                f"{r['lang']} (n={r['n']}): F1 {float(r['BS_F1']):.2f} [P {float(r['BS_P']):.1f}/R {float(r['BS_R']):.1f}, scr {float(r['Script']):.1f}%]"
                for r in run["by_lang"]
            )
        )

    if run["by_region"]:
        out.append(
            "Theo Vùng (lang_region): "
            + " | ".join(
                f"{r['lang_region']}: {float(r['BS_F1']):.2f} (w={float(r['pred_words']):.0f}/{float(r['gold_words']):.0f})"
                for r in run["by_region"]
            )
        )

    if run["by_category"]:
        cats_sorted = sorted(run["by_category"], key=lambda r: float(r["BS_F1"]))
        out.append(
            "Theo Category (thấp -> cao): "
            + " | ".join(f"{r['category']}: {float(r['BS_F1']):.1f}" for r in cats_sorted)
        )

    lengths = length_table(run["scores"])
    if lengths:
        out.append(
            "Theo độ dài Gold (từ): "
            + " | ".join(f"{k}: {f:.2f} (n={n})" for k, (n, f) in lengths.items())
        )

    worst = sorted(run["scores"], key=lambda r: float(r["BS_F1"]))[:n_examples]
    if worst:
        out.append(f"\n{n_examples} câu Dev BS-F1 thấp nhất:")
        for r in worst:
            out.append(
                f"- [{r['id']} | {r.get('lang_region','')} | {r.get('category','')} | "
                f"F1 {float(r['BS_F1']):.1f} (P {float(r['BS_P']):.0f}/R {float(r['BS_R']):.0f})] "
                f"Q: {short(r['question'], 75)} | Pred: {short(r['prediction'], 70)} | Gold: {short(r['reference'], 70)}"
            )
    return "\n".join(out) + "\n"


def resolve_run(target: str) -> tuple[Path, dict]:
    path = Path(target)
    if not path.is_absolute():
        path = ROOT / target
    if path.exists():
        dirs = find_run_dirs(path)
        if dirs:
            return dirs[-1], {"experiment": path.name}
    for e in reversed(read_registry()):
        label = e["experiment"] + (f"/{e['name']}" if e.get("name") else "")
        if target in {e["experiment"], label, e["kernel_id"]} and e.get("fetched_to"):
            dirs = find_run_dirs(ROOT / e["fetched_to"])
            if dirs:
                return dirs[-1], e
    sys.exit(f"Không tìm thấy run đã fetch cho '{target}'.")


def cmd_report(args) -> None:
    run_dir, entry = resolve_run(args.target)
    print(render_digest(run_dir, entry, args.examples))


CONFIG_NOISE = re.compile(r"DIR|PATH|ROOT|OUTPUT|RESUME|LOCAL|NAME$", re.I)


def paired_macro_bootstrap_ci(scores_a: list[dict], scores_b: list[dict], n_boot: int = 2000, seed: int = 42) -> dict | None:
    """Stratified Paired Bootstrap 95% CI cho `2B All Languages (macro)` ΔBS-F1 = mean_lang(F1_B - F1_A)."""
    import numpy as np
    map_a = {r["id"]: r for r in scores_a}
    by_lang: dict[str, list[tuple[float, float, float]]] = {}
    for rb in scores_b:
        ra = map_a.get(rb["id"])
        if ra is None:
            continue
        lg = rb.get("lang") or ra.get("lang") or "all"
        by_lang.setdefault(lg, []).append(
            (
                float(rb["BS_F1"]) - float(ra["BS_F1"]),
                float(rb.get("BS_P", 0.0)) - float(ra.get("BS_P", 0.0)),
                float(rb.get("BS_R", 0.0)) - float(ra.get("BS_R", 0.0)),
            )
        )
    if not by_lang:
        return None
    rng = np.random.default_rng(seed)
    boot_f1 = np.zeros(n_boot, dtype=np.float64)
    boot_p = np.zeros(n_boot, dtype=np.float64)
    boot_r = np.zeros(n_boot, dtype=np.float64)
    for lg in sorted(by_lang):
        arr = np.asarray(by_lang[lg], dtype=np.float64)  # (n_l, 3)
        n_l = len(arr)
        idx = rng.integers(0, n_l, size=(n_boot, n_l))
        means = arr[idx].mean(axis=1)  # (n_boot, 3)
        boot_f1 += means[:, 0]
        boot_p += means[:, 1]
        boot_r += means[:, 2]
    k = len(by_lang)
    boot_f1 /= k
    boot_p /= k
    boot_r /= k
    lo, hi = float(np.percentile(boot_f1, 2.5)), float(np.percentile(boot_f1, 97.5))
    p_val = float(np.mean(boot_f1 <= 0.0))
    return {
        "n_langs": k,
        "n_paired": sum(len(v) for v in by_lang.values()),
        "ci95_lo": lo,
        "ci95_hi": hi,
        "p_one_sided": p_val,
        "significant_win": lo > 0.0,
        "p_ci95": (float(np.percentile(boot_p, 2.5)), float(np.percentile(boot_p, 97.5))),
        "r_ci95": (float(np.percentile(boot_r, 2.5)), float(np.percentile(boot_r, 97.5))),
    }


def cmd_compare(args) -> None:
    (dir_a, _), (dir_b, _) = resolve_run(args.a), resolve_run(args.b)
    a, b = load_run(dir_a), load_run(dir_b)
    na, nb_ = args.a, args.b
    sa_sum, sb_sum = a["summary"], b["summary"]
    out = [f"# Compare A={na} vs B={nb_} (Δ = B − A, thang 0-100 & [0-1], CHỈ TRÊN DEV)"]
    if "smoke" in {sa_sum.get("run_mode"), sb_sum.get("run_mode")}:
        out.append("**CẢNH BÁO: Có run SMOKE, chênh lệch không có ý nghĩa khoa học.**")
    df1 = sb_sum["BS_F1"] - sa_sum["BS_F1"]
    dp = sb_sum.get("BS_P", 0) - sa_sum.get("BS_P", 0)
    dr = sb_sum.get("BS_R", 0) - sa_sum.get("BS_R", 0)
    out.append(
        f"Macro BS-F1 (2B-All): {sa_sum['BS_F1']:.2f} (`{sa_sum['BS_F1']/100:.4f}`) → "
        f"{sb_sum['BS_F1']:.2f} (`{sb_sum['BS_F1']/100:.4f}`) | **Δ = {df1:+.2f} (`{df1/100:+.4f}`)**\n"
        f"Macro BS-P / BS-R:   P {sa_sum.get('BS_P',0):.2f}→{sb_sum.get('BS_P',0):.2f} ({dp:+.2f}) | "
        f"R {sa_sum.get('BS_R',0):.2f}→{sb_sum.get('BS_R',0):.2f} ({dr:+.2f})"
    )
    boot = paired_macro_bootstrap_ci(a["scores"], b["scores"])
    if boot:
        verdict = "PASS Gate 2 (95% CI > 0)" if boot["significant_win"] else "NOT SIGNIFICANT (95% CI cắt 0 hoặc âm)"
        out.append(
            f"Stratified Paired Bootstrap 95% CI (B=2000, {boot['n_langs']} langs, n={boot['n_paired']}): "
            f"**[{boot['ci95_lo']:+.2f}, {boot['ci95_hi']:+.2f}]** (`[{boot['ci95_lo']/100:+.4f}, {boot['ci95_hi']/100:+.4f}]`) | "
            f"p={boot['p_one_sided']:.4f} → **{verdict}**"
        )

    la_row = {r["lang"]: r for r in a["by_lang"]}
    lb_row = {r["lang"]: r for r in b["by_lang"]}
    if la_row and lb_row:
        out.append(
            "Theo Ngôn ngữ (mỗi lang = 25% Macro): "
            + " | ".join(
                f"{k}: F1 {float(la_row[k]['BS_F1']):.2f}→{float(lb_row[k]['BS_F1']):.2f} "
                f"({float(lb_row[k]['BS_F1'])-float(la_row[k]['BS_F1']):+.2f}, "
                f"ΔP {float(lb_row[k]['BS_P'])-float(la_row[k]['BS_P']):+.1f}/ΔR {float(lb_row[k]['BS_R'])-float(la_row[k]['BS_R']):+.1f})"
                for k in la_row
                if k in lb_row
            )
        )

    ra_m = {r["lang_region"]: float(r["BS_F1"]) for r in a["by_region"]}
    rb_m = {r["lang_region"]: float(r["BS_F1"]) for r in b["by_region"]}
    if ra_m and rb_m:
        out.append("Theo Vùng: " + " | ".join(f"{k} {ra_m[k]:.2f}→{rb_m[k]:.2f} ({rb_m[k]-ra_m[k]:+.2f})" for k in ra_m if k in rb_m))

    ca = {r["category"]: float(r["BS_F1"]) for r in a["by_category"]}
    cb = {r["category"]: float(r["BS_F1"]) for r in b["by_category"]}
    if ca and cb:
        cat_diffs = sorted(((cb[k] - ca[k], k) for k in ca if k in cb), reverse=True)
        out.append("Theo Category (Δ giảm dần): " + " | ".join(f"{k} {d:+.2f}" for d, k in cat_diffs))

    if a["config"] and b["config"]:
        diff = {
            k: (a["config"].get(k), b["config"].get(k))
            for k in sorted(set(a["config"]) | set(b["config"]))
            if a["config"].get(k) != b["config"].get(k) and not CONFIG_NOISE.search(k)
        }
        out.append("Config khác nhau: " + (", ".join(f"{k}: {va!r}→{vb!r}" for k, (va, vb) in diff.items()) or "không có"))

    sa = {r["id"]: r for r in a["scores"]}
    flips = [(float(r["BS_F1"]) - float(sa[r["id"]]["BS_F1"]), sa[r["id"]], r) for r in b["scores"] if r["id"] in sa]
    better = sorted((f for f in flips if f[0] >= args.flip), key=lambda f: -f[0])
    worse = sorted((f for f in flips if f[0] <= -args.flip), key=lambda f: f[0])
    out.append(f"\nSo từng câu (|ΔBS-F1| ≥ {args.flip:g}): B tăng {len(better)} câu, B giảm {len(worse)} câu / {len(flips)} câu chung")
    for title, rows in (("B tốt hơn", better), ("B tệ hơn", worse)):
        out.append(f"\n{title} (top {args.examples}):")
        for delta, row_a, row_b in rows[: args.examples]:
            out.append(
                f"- [{row_b['id']} {row_b.get('category','')} Δ{delta:+.1f}] Q: {short(row_b['question'], 65)} | "
                f"A: {short(row_a['prediction'], 50)} | B: {short(row_b['prediction'], 50)} | Gold: {short(row_b['reference'], 50)}"
            )
    text = "\n".join(out) + "\n"
    target = RUNS_DIR / f"compare_{slugify(na)}_vs_{slugify(nb_)}.md"
    target.write_text(text, encoding="utf-8")
    print(text + f"\n(đã lưu {target.relative_to(ROOT)})")


# ----------------------------------------------------------------------------- log rendering
def render_log(log_path: Path) -> str:
    raw = log_path.read_text(encoding="utf-8", errors="replace").strip()
    entries = None
    for candidate in (raw, raw.rstrip(",\n ") + ("" if raw.endswith("]") else "]")):
        try:
            entries = json.loads(candidate, strict=False)
            break
        except json.JSONDecodeError:
            entries = None
    if entries is None or not isinstance(entries, list):
        return raw
    lines = []
    for e in entries:
        data = e.get("data", "")
        lines.append(f"{e.get('time', 0):8.1f}s [stderr] {data}" if e.get("stream_name") == "stderr" else data)
    return "".join(x if x.endswith("\n") else x + "\n" for x in lines)


def render_cells(nb_path: Path) -> str:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    parts = []
    for i, c in enumerate(nb.get("cells", [])):
        if c.get("cell_type") != "code" or not c.get("outputs"):
            continue
        first = "".join(c.get("source", [])).strip().splitlines()[:1]
        parts.append(f"\n===== cell {i}: {first[0][:90] if first else ''}")
        for o in c["outputs"]:
            if o.get("output_type") == "stream":
                parts.append("".join(o.get("text", [])).rstrip())
            elif o.get("output_type") == "error":
                parts.append(f"ERROR {o.get('ename')}: {o.get('evalue')}")
                parts.append(re.sub(r"\x1b\[[0-9;]*m", "", "\n".join(o.get("traceback", []))))
            elif "text/plain" in o.get("data", {}):
                parts.append("".join(o["data"]["text/plain"]).rstrip())
    return "\n".join(parts) + "\n"


def show_tail(dest: Path, n: int) -> None:
    if n <= 0:
        return
    for name in ("cells.txt", "log.txt"):
        path = dest / name
        if path.exists():
            text = path.read_text(encoding="utf-8").splitlines()
            errors = [l for l in text if re.search(r"Traceback|Error|CUDA out of memory|Killed", l)]
            print(f"\n--- {name}: {len(text)} dòng, {len(errors)} dòng nghi lỗi; {n} dòng cuối ---")
            print("\n".join(text[-n:]))
            return


def cmd_fetch(args) -> None:
    entries = select_runs(args)
    if not entries:
        sys.exit("Không có run khớp điều kiện trong registry.")
    for e in entries:
        fetch_entry(e, args.all, args.tail)


def cmd_log(args) -> None:
    for e in select_runs(args):
        if e.get("fetched_to"):
            show_tail(ROOT / e["fetched_to"], args.tail)


# ----------------------------------------------------------------------------- accounts / setup
def _check_account_comps(item: tuple[str, dict[str, str]]) -> tuple[str, str, list[str]]:
    alias, acc = item
    out = kaggle(acc, "competitions", "list", "--group", "entered", check=False)
    comps = re.findall(r"competitions/([\w-]+)", out)
    if not comps:
        # Kaggle CLI v2 table output fallback: first column slug
        for line in out.splitlines()[2:]:
            tok = line.strip().split()
            if tok and re.fullmatch(r"[a-z0-9-]+", tok[0]):
                comps.append(tok[0])
    return alias, acc["username"], sorted(set(comps))


def cmd_accounts(args) -> None:
    table = accounts()
    if not table:
        sys.exit("Chưa có tài khoản nào trong .env")
    with concurrent.futures.ThreadPoolExecutor(min(14, len(table))) as ex:
        rows = list(ex.map(_check_account_comps, table.items()))
    print(f"Tổng số tài khoản trong .env: {len(rows)}")
    for alias, username, comps in sorted(rows, key=lambda r: _alias_sort_key(r[0])):
        l4_ok = "L4x4:OK" if "gemma-4-developer-agent" in comps else "L4x4:chưa-join"
        rtx_ok = "6000pro:OK" if "generalist-gaming-agent" in comps else "6000pro:chưa-join"
        print(f"  {alias:<8} {username:<22} [{l4_ok:<14} | {rtx_ok:<18}] comps={', '.join(comps) or '(trống/lỗi token)'}")


def _upload_dataset_one(acc: dict[str, str], slug: str, spec: dict, update: bool, message: str) -> str:
    dataset_id = f'{acc["username"]}/{slug}'
    src = ROOT / spec["dir"]
    status_out = kaggle(acc, "datasets", "status", dataset_id, check=False).lower()
    exists = "ready" in status_out or "pending" in status_out
    if exists and not update:
        return f"{dataset_id}: đã sẵn sàng"
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / slug
        shutil.copytree(src, stage)
        (stage / "dataset-metadata.json").write_text(
            json.dumps({"title": slug, "id": dataset_id, "licenses": [{"name": spec.get("license", "other")}]}, indent=2),
            encoding="utf-8",
        )
        mode = ["-r", spec.get("dir_mode", "tar")]
        if exists:
            out = kaggle(acc, "datasets", "version", "-p", str(stage), "-m", message, *mode, check=False)
        else:
            out = kaggle(acc, "datasets", "create", "-p", str(stage), *mode, check=False)
            if "already exists" in out.lower() or "already been taken" in out.lower():
                out = kaggle(acc, "datasets", "version", "-p", str(stage), "-m", message, *mode, check=False)
    last = out.strip().splitlines()[-1] if out.strip() else "ok"
    return f"{dataset_id}: {last[:110]}"


import tempfile  # noqa: E402


def cmd_setup(args) -> None:
    prepare_local_dataset_bundle()
    cfg = load_config()
    targets = accounts() if args.all else {args.account: account(args.account)}
    print(f"Đang upload dataset cho {len(targets)} tài khoản...")
    for slug, spec in cfg["datasets"].items():
        with concurrent.futures.ThreadPoolExecutor(min(14, len(targets))) as ex:
            futs = {
                ex.submit(_upload_dataset_one, acc, slug, spec, args.update, args.message): alias
                for alias, acc in targets.items()
            }
            for fut in concurrent.futures.as_completed(futs):
                alias = futs[fut]
                print(f"  [{alias:<8}] {fut.result()}", flush=True)
    print("Gợi ý: chạy tiếp `python tools/setup_accounts.py --stage-scorers` để stage offline BERTScore encoders trên Kaggle.")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def run_filter(parser):
        parser.add_argument("--experiment")
        parser.add_argument("--name", help="hậu tố biến thể (vd. smoke, seed13)")
        parser.add_argument("--account")
        parser.add_argument("--kernel", help="username/slug")

    push = sub.add_parser("push", help="đẩy một experiment lên Kaggle")
    push.add_argument("--experiment", required=True, help="key trong EXPERIMENTS của taskqa_llm.ipynb")
    push.add_argument("--account", default="default")
    push.add_argument("--profile", help="l4x4 | rtx | t4 (mặc định theo kaggle_run.json)")
    push.add_argument("--name", help="hậu tố cho kernel slug (vd. smoke, s13)")
    push.add_argument("--set", action="append", metavar="KEY=VALUE")
    push.add_argument("--dataset", action="append", help="dataset phụ gắn thêm")
    push.add_argument("--model-source", action="append", help="Kaggle Model (vd. qwen-lm/qwen2.5/transformers/7b-instruct/1)")
    push.add_argument("--kernel-source", action="append", help="output kernel làm input (vd. stage-qwen25-7b-instruct)")
    push.add_argument("--no-scorer-kernel", action="store_true", help="không tự gắn stage-blp27-scorers")
    push.add_argument("--notebook", help="notebook tùy chỉnh thay cho taskqa_llm.ipynb")
    push.add_argument("--why", help="giả thuyết khoa học của run này")
    push.add_argument("--timeout", type=int)
    push.add_argument("--force", action="store_true")
    push.add_argument("--dry-run", action="store_true")
    push.add_argument("--no-wait", action="store_true")
    push.add_argument("--interval", type=int, default=60)
    push.add_argument("--tail", type=int, default=40)
    push.set_defaults(func=cmd_push)

    runs = sub.add_parser("runs", help="xem trạng thái hoặc bảng xếp hạng Dev")
    run_filter(runs)
    runs.add_argument("--leaderboard", action="store_true")
    runs.set_defaults(func=cmd_runs)

    quota = sub.add_parser("quota", help="kiểm tra giờ GPU/TPU còn lại")
    quota.add_argument("--account", default="default")
    quota.add_argument("--all", action="store_true", help="kiểm tra đồng thời cả 14 tài khoản")
    quota.set_defaults(func=cmd_quota)

    report = sub.add_parser("report", help="in báo cáo mổ xẻ lỗi Dev của một run")
    report.add_argument("target")
    report.add_argument("--examples", type=int, default=10)
    report.set_defaults(func=cmd_report)

    compare = sub.add_parser("compare", help="so sánh đối đầu 2 run trên Dev (Δ = B − A)")
    compare.add_argument("a")
    compare.add_argument("b")
    compare.add_argument("--flip", type=float, default=15.0, help="ngưỡng |ΔBS-F1| (thang 0-100)")
    compare.add_argument("--examples", type=int, default=6)
    compare.set_defaults(func=cmd_compare)

    wait = sub.add_parser("wait", help="chờ run đang chạy, tự fetch + xuất digest khi xong")
    run_filter(wait)
    wait.add_argument("--interval", type=int, default=60)
    wait.add_argument("--tail", type=int, default=40)
    wait.add_argument("--all", action="store_true", help="tải cả file trọng số nặng")
    wait.add_argument("--stall-minutes", type=int, default=20)
    wait.set_defaults(func=cmd_wait)

    fetch = sub.add_parser("fetch", help="tải lại output của run")
    run_filter(fetch)
    fetch.add_argument("--all", action="store_true")
    fetch.add_argument("--tail", type=int, default=40)
    fetch.set_defaults(func=cmd_fetch)

    log = sub.add_parser("log", help="in đuôi log đã tải")
    run_filter(log)
    log.add_argument("--tail", type=int, default=120)
    log.set_defaults(func=cmd_log)

    sub.add_parser("accounts", help="liệt kê tài khoản + quyền L4x4 / RTX PRO 6000").set_defaults(func=cmd_accounts)

    setup = sub.add_parser("setup", help="đóng gói & upload dataset blp27-task2-data")
    setup.add_argument("--account", default="default")
    setup.add_argument("--all", action="store_true", help="upload đồng thời cho tất cả 14 tài khoản")
    setup.add_argument("--update", action="store_true")
    setup.add_argument("-m", "--message", default="blp27 task2 data sync")
    setup.set_defaults(func=cmd_setup)

    args = p.parse_args()
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    args.func(args)


if __name__ == "__main__":
    main()
