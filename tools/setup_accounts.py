"""Thiết lập đồng loạt 14 tài khoản Kaggle cho BLP-2027 Task 2 (Dataset + Offline Official Scorers + LLMs).

Chức năng chính:
  1. Kiểm tra cả 14 tài khoản trong .env: quyền `l4x4` (gemma-4-developer-agent), quyền `rtx` / `6000pro`
     (generalist-gaming-agent), và giờ GPU khả dụng.
  2. Upload private dataset `blp27-task2-data` (~30 MB: train/dev/dev_test + official scorer/format_checker)
     lên cả 14 tài khoản song song.
  3. Push CPU kernel có internet `stage-blp27-scorers` lên cả 14 tài khoản song song để tải sẵn:
       - 3 encoder chấm điểm chính thức: `csebuetnlp/banglabert`, `bert-base-uncased`, `ai4bharat/IndicBERTv2-MLM-only`
       - Thư viện pure-python offline (`bert-score`, `csebuetnlp/normalizer`, `rouge-score`, `sacrebleu`)
       - Dữ liệu NLTK (`wordnet`, `omw-1.4`) cho METEOR
     Nhờ đó mọi kernel GPU `l4x4` và `rtx` (vốn bắt buộc tắt internet) đều chấm được 100% điểm chuẩn của BTC!
  4. Tùy chọn stage sẵn LLM (vd. `--llms qwen25-3b-instruct qwen25-7b-instruct`) lên cả 14 tài khoản.
  5. Xuất bảng kiểm kê `runs/kaggle/accounts_inventory.json`.

Ví dụ sử dụng:
    python tools/setup_accounts.py --check-only                  # chỉ kiểm tra quyền & quota của 14 tài khoản
    python tools/setup_accounts.py --stage-scorers               # upload data + stage bộ chấm điểm offline cho 14 acc
    python tools/setup_accounts.py --stage-scorers --llms qwen25-7b-instruct --wait-stages
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kaggle_run as kr  # noqa: E402
import stage_llm_kaggle as slk  # noqa: E402

SCORER_KERNEL_SLUG = "stage-blp27-scorers"

SCORER_STAGE_SCRIPT = r"""import os, shutil, subprocess, sys
os.environ["HF_HUB_DISABLE_XET"] = "1"
from pathlib import Path
from huggingface_hub import snapshot_download

BASE = Path("/kaggle/working/blp27-scorers")
MODELS_DIR = BASE / "models"
PYLIB_DIR = BASE / "pylib"
NLTK_DIR = BASE / "nltk_data"
for d in (MODELS_DIR, PYLIB_DIR, NLTK_DIR):
    d.mkdir(parents=True, exist_ok=True)

print("1/3 Installing pure-python scorer dependencies into pylib...", flush=True)
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "--target", str(PYLIB_DIR),
    "--no-deps",
    "bert-score",
    "rouge-score",
    "sacrebleu",
    "portalocker",
    "tabulate",
    "ftfy==6.1.3",
    "wcwidth",
    "emoji==1.4.2",
    "unicode-charnames",
    "git+https://github.com/csebuetnlp/normalizer",
])

print("2/4 Downloading NLTK wordnet + omw-1.4...", flush=True)
import nltk
for pkg in ("wordnet", "omw-1.4"):
    nltk.download(pkg, download_dir=str(NLTK_DIR), quiet=True)

print("3/4 Verifying Python 3.10-3.12 compatibility of csebuetnlp normalizer & scorers...", flush=True)
sys.path.insert(0, str(PYLIB_DIR))
nltk.data.path.insert(0, str(NLTK_DIR))
import emoji as _em
if not hasattr(_em, "get_emoji_regexp"):
    import regex as _rx
    _em.get_emoji_regexp = lambda: _rx.compile("|".join(_rx.escape(k) for k in sorted(getattr(_em, "EMOJI_DATA", {}), key=len, reverse=True)) or r"(?!x)x")
from normalizer import normalize as _bn_norm
assert _bn_norm("বাংলা   টেক্সট") == "বাংলা টেক্সট", "Bangla normalizer check failed!"
import bert_score, rouge_score, sacrebleu
print("  verified normalizer + bert_score + rouge_score + sacrebleu on Python", sys.version.split()[0], flush=True)

ENCODERS = {
    "csebuetnlp/banglabert": "csebuetnlp/banglabert",
    "bert-base-uncased": "google-bert/bert-base-uncased",
    "ai4bharat/IndicBERTv2-MLM-only": "ai4bharat/IndicBERTv2-MLM-only",
}
ALLOW = ["*.json", "*.safetensors", "*.bin", "*.txt", "*.model", "spm*"]

print("4/4 Downloading official BLP-2027 Layer-9 BERTScore encoders...", flush=True)
for local_key, hf_repo in ENCODERS.items():
    dest = MODELS_DIR / local_key
    dest.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            snapshot_download(
                repo_id=hf_repo,
                local_dir=str(dest),
                allow_patterns=ALLOW,
                ignore_patterns=["*.msgpack", "*.h5", "*.ot", "tf_model*", "flax_model*", "rust_model*", "coreml/*", "onnx/*", "openvino/*"],
                token=__HF_TOKEN__ or None,
                max_workers=4,
            )
            break
        except Exception as err:
            print("retry", local_key, hf_repo, attempt, err, flush=True)
            if attempt == 3:
                raise
    shutil.rmtree(dest / ".cache", ignore_errors=True)
    # Prefer safetensors if both safetensors and pytorch_model.bin exist to save disk space
    if list(dest.glob("*.safetensors")) and (dest / "pytorch_model.bin").exists():
        (dest / "pytorch_model.bin").unlink()
    assert (dest / "config.json").exists(), f"Missing config.json in {dest}"
    print("  downloaded:", local_key, "from", hf_repo, flush=True)

(BASE / "READY.txt").write_text("ok\n", encoding="utf-8")
print("ALL SCORER ASSETS READY AT", BASE, flush=True)
"""


def _ensure_scorer_kernel(alias: str, acc: dict[str, str], hf_token: str = "", force: bool = False) -> str:
    kernel_id = f'{acc["username"]}/{SCORER_KERNEL_SLUG}'
    if not force:
        st = kr.kernel_status({"account": alias, "kernel_id": kernel_id})
        if st in {"complete", "running", "queued"}:
            return f"kernel:{SCORER_KERNEL_SLUG}({st})"
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "stage_scorers.py").write_text(
            SCORER_STAGE_SCRIPT.replace("__HF_TOKEN__", repr(hf_token or "")),
            encoding="utf-8",
        )
        meta = {
            "id": kernel_id,
            "title": SCORER_KERNEL_SLUG,
            "code_file": "stage_scorers.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        out = kr.kaggle(acc, "kernels", "push", "-p", str(d), check=False)
    last = out.strip().splitlines()[-1] if out.strip() else "pushed"
    return f"pushed:{SCORER_KERNEL_SLUG} ({last[:80]})"


def _process_account(
    item: tuple[str, dict[str, str]],
    cfg: dict,
    check_only: bool,
    update_data: bool,
    stage_scorers: bool,
    llms: list[str],
    hf_token: str,
    force_stages: bool,
) -> dict:
    alias, acc = item
    _, _, comps = kr._check_account_comps((alias, acc))
    quota = kr.get_quota(acc)
    gpu_left = round(quota["gpu"]["left_h"], 1) if quota and "gpu" in quota else None

    data_status = {}
    if check_only:
        for slug in cfg["datasets"]:
            ds_id = f'{acc["username"]}/{slug}'
            st = kr.kaggle(acc, "datasets", "status", ds_id, check=False).lower()
            data_status[slug] = "ready" if "ready" in st else ("pending" if "pending" in st else "missing")
        scorer_status = kr.kernel_status({"account": alias, "kernel_id": f'{acc["username"]}/{SCORER_KERNEL_SLUG}'})
        llm_status = {
            m: kr.kernel_status({"account": alias, "kernel_id": f'{acc["username"]}/stage-{m}'})
            for m in llms
        }
    else:
        for slug, spec in cfg["datasets"].items():
            data_status[slug] = kr._upload_dataset_one(acc, slug, spec, update=update_data, message="blp27 task2 setup")
        scorer_status = (
            _ensure_scorer_kernel(alias, acc, hf_token=hf_token, force=force_stages)
            if stage_scorers
            else kr.kernel_status({"account": alias, "kernel_id": f'{acc["username"]}/{SCORER_KERNEL_SLUG}'})
        )
        llm_status = {}
        for m in llms:
            spec = slk.PRESETS[m]
            llm_status[m] = slk._push_one(alias, acc, spec["repo"], m, spec["patterns"], hf_token, force_stages)

    return {
        "alias": alias,
        "username": acc["username"],
        "l4x4_eligible": "gemma-4-developer-agent" in comps,
        "rtx_6000pro_eligible": "generalist-gaming-agent" in comps,
        "competitions": comps,
        "gpu_hours_left": gpu_left,
        "datasets": data_status,
        "scorer_stage": scorer_status,
        "llm_stages": llm_status,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accounts", nargs="*", help="chỉ chạy trên danh sách alias chỉ định (mặc định: tất cả trong .env)")
    ap.add_argument("--check-only", action="store_true", help="chỉ kiểm tra trạng thái 14 tài khoản, không upload/push")
    ap.add_argument("--update-data", action="store_true", help="tạo version mới nếu dataset blp27-task2-data đã có")
    ap.add_argument("--stage-scorers", action="store_true", help="push kernel stage-blp27-scorers lên các tài khoản")
    ap.add_argument("--llms", nargs="*", choices=sorted(slk.PRESETS.keys()), default=[], help="stage thêm các LLM preset")
    ap.add_argument("--force-stages", action="store_true", help="push lại stage kernels kể cả khi đã complete")
    ap.add_argument("--wait-stages", action="store_true", help="chờ tất cả stage kernels hoàn tất (complete)")
    args = ap.parse_args()

    cfg = kr.load_config()
    if not args.check_only:
        kr.prepare_local_dataset_bundle()

    all_accs = kr.accounts()
    targets = {k: kr.account(k) for k in args.accounts} if args.accounts else all_accs
    hf_token = kr.load_dotenv().get("HF_TOKEN", "")

    print(f"Đang xử lý {len(targets)} tài khoản song song (check_only={args.check_only})...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(min(14, len(targets))) as ex:
        results = list(
            ex.map(
                lambda it: _process_account(
                    it,
                    cfg=cfg,
                    check_only=args.check_only,
                    update_data=args.update_data,
                    stage_scorers=args.stage_scorers,
                    llms=args.llms,
                    hf_token=hf_token,
                    force_stages=args.force_stages,
                ),
                targets.items(),
            )
        )

    results.sort(key=lambda r: kr._alias_sort_key(r["alias"]))
    for r in results:
        l4_tag = "L4x4:OK" if r["l4x4_eligible"] else "L4x4:NO"
        rtx_tag = "6000pro:OK" if r["rtx_6000pro_eligible"] else "6000pro:NO"
        q_str = f"{r['gpu_hours_left']:4.1f}h" if r["gpu_hours_left"] is not None else "  ?  "
        print(
            f"  {r['alias']:<8} {r['username']:<22} [{l4_tag} | {rtx_tag} | GPU:{q_str}] "
            f"scorers={r['scorer_stage']}",
            flush=True,
        )

    if args.wait_stages and not args.check_only:
        stage_slugs = ([SCORER_KERNEL_SLUG] if args.stage_scorers else []) + [f"stage-{m}" for m in args.llms]
        if stage_slugs:
            print(f"\nĐang chờ {len(stage_slugs)} loại stage kernel hoàn tất...", flush=True)
            for _ in range(60):
                pending = []
                for r in results:
                    for kslug in stage_slugs:
                        st = kr.kernel_status({"account": r["alias"], "kernel_id": f"{r['username']}/{kslug}"})
                        if st not in kr.TERMINAL:
                            pending.append(f"{r['alias']}:{kslug}={st}")
                if not pending:
                    print("Tất cả stage kernels đã kết thúc!", flush=True)
                    break
                print(f"  Còn {len(pending)} stage đang chạy: {pending[:6]}", flush=True)
                time.sleep(20)

    inv_path = kr.RUNS_DIR / "accounts_inventory.json"
    inv_path.parent.mkdir(parents=True, exist_ok=True)
    inv_path.write_text(json.dumps({r["alias"]: r for r in results}, indent=2, ensure_ascii=False), encoding="utf-8")
    l4_cnt = sum(1 for r in results if r["l4x4_eligible"])
    rtx_cnt = sum(1 for r in results if r["rtx_6000pro_eligible"])
    tot_h = sum(r["gpu_hours_left"] or 0.0 for r in results)
    print(
        f"\nĐã lưu inventory tại {inv_path.relative_to(ROOT)} | "
        f"L4x4 sẵn sàng: {l4_cnt}/{len(results)} acc | 6000pro sẵn sàng: {rtx_cnt}/{len(results)} acc | "
        f"Tổng quota: {tot_h:.1f}h"
    )


if __name__ == "__main__":
    main()
