"""Upload / update private Kaggle dataset `blp27-qwen3-14b-adapters` across active RTX accounts and verify `ready`."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kaggle_run as kr  # noqa: E402

DEFAULT_ACCOUNTS = ["default", "acc4", "acc5", "acc6", "acc7"]


def upload_one(alias: str, slug: str, src_dir: Path, tmp_root: Path, message: str) -> tuple[str, str, str]:
    acc = kr.account(alias)
    ds_id = f'{acc["username"]}/{slug}'
    st = kr.kaggle(acc, "datasets", "status", ds_id, check=False).lower()
    exists = "ready" in st or "pending" in st
    d = tmp_root / alias
    d.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if f.is_file():
            dst = d / f.name
            if dst.exists():
                dst.unlink()
            try:
                os.link(f, dst)
            except OSError:
                shutil.copy2(f, dst)
    (d / "dataset-metadata.json").write_text(
        json.dumps({"title": f"{slug}-{acc['username']}", "id": ds_id, "licenses": [{"name": "other"}]}, indent=2),
        encoding="utf-8",
    )
    if exists:
        out = kr.kaggle(acc, "datasets", "version", "-p", str(d), "-m", message, "-r", "skip", check=False)
    else:
        out = kr.kaggle(acc, "datasets", "create", "-p", str(d), "-r", "skip", check=False)
        if "already exists" in out.lower() or "already been taken" in out.lower():
            out = kr.kaggle(acc, "datasets", "version", "-p", str(d), "-m", message, "-r", "skip", check=False)
    out_low = out.lower()
    if any(tok in out_low for tok in ("error", "403", "404", "401", "failed", "invalid", "traceback")) and "starting upload" not in out_low and "successfully" not in out_low:
        raise RuntimeError(f"Upload failed on {alias} ({ds_id}):\n{out}")
    last = out.strip().splitlines()[-1] if out.strip() else "ok"
    return alias, ds_id, last[:140]


def check_status(alias: str, slug: str, expected_files: dict[str, int]) -> tuple[str, str, bool]:
    acc = kr.account(alias)
    ds_id = f'{acc["username"]}/{slug}'
    st_lines = [
        ln.strip()
        for ln in kr.kaggle(acc, "datasets", "status", ds_id, check=False).splitlines()
        if ln.strip() and not ln.strip().lower().startswith("warning:")
    ]
    st = st_lines[-1] if st_lines else "unknown"
    if "ready" not in st.lower():
        return alias, st, False
    files_out = kr.kaggle(acc, "datasets", "files", ds_id, check=False)
    remote_sizes: dict[str, int] = {}
    for ln in files_out.splitlines():
        parts = ln.strip().split()
        if len(parts) >= 2 and parts[1].isdigit():
            remote_sizes[parts[0]] = int(parts[1])
    missing = [
        f"{fname} (got {remote_sizes.get(fname)}, want {fsize})"
        for fname, fsize in expected_files.items()
        if remote_sizes.get(fname) != fsize
    ]
    if missing:
        return alias, f"stale_version_waiting_files({len(missing)}:{missing[0]})", False
    return alias, "ready+files_verified", True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slug", default="blp27-qwen3-14b-adapters")
    ap.add_argument("--accounts", nargs="*", default=DEFAULT_ACCOUNTS)
    ap.add_argument("-m", "--message", default="Stage Qwen3-14B r32 adapters v2 (c1_s42_base, c4_s1337_neft, w3t3_janus, w3s1_simpo, w3t4_asbridge)")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    src_dir = ROOT / "kaggle" / "_dataset_staging" / args.slug
    assert src_dir.exists(), f"Missing staging folder: {src_dir}"
    expected_files = {
        f.name: f.stat().st_size
        for f in sorted(src_dir.iterdir())
        if f.is_file() and f.name != "dataset-metadata.json"
    }
    assert expected_files, f"No files to stage in {src_dir}"

    if not args.check_only:
        tmp_root = ROOT / "runs" / "kaggle" / "_ds_upload_stage"
        if tmp_root.exists():
            shutil.rmtree(tmp_root)
        tmp_root.mkdir(parents=True, exist_ok=True)
        print(f"Uploading {args.slug} ({list(expected_files)}) across {args.accounts}...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(len(args.accounts)) as ex:
            futs = [ex.submit(upload_one, a, args.slug, src_dir, tmp_root, args.message) for a in args.accounts]
            for fut in concurrent.futures.as_completed(futs):
                alias, ds_id, msg = fut.result()
                print(f"  [{alias:<8}] {ds_id}: {msg}", flush=True)
        shutil.rmtree(tmp_root, ignore_errors=True)

    print(f"Polling dataset status + exact file manifest for {args.slug} across {len(args.accounts)} accounts...", flush=True)
    for poll_i in range(45):
        with concurrent.futures.ThreadPoolExecutor(len(args.accounts)) as ex:
            res_list = list(ex.map(lambda a: check_status(a, args.slug, expected_files), args.accounts))
        pairs = {a: st for a, st, _ in res_list}
        ok_map = {a: ok for a, _, ok in res_list}
        ready_n = sum(ok_map[a] for a in args.accounts)
        print(
            f"  poll {poll_i + 1:02d}: ready_and_verified={ready_n}/{len(args.accounts)} | "
            + ", ".join(f"{a}={pairs[a]}" for a in args.accounts),
            flush=True,
        )
        if ready_n == len(args.accounts):
            print(f"VERIFIED READY + EXACT FILES ({ready_n}/{len(args.accounts)}) for {args.slug}!", flush=True)
            return
        if args.check_only:
            sys.exit(1)
        time.sleep(15)
    sys.exit(f"Timed out waiting for {args.slug} ready status.")


if __name__ == "__main__":
    main()
