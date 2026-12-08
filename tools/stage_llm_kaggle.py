"""Tải LLM / Retriever từ HuggingFace ngay trên Kaggle Cloud (CPU kernel có internet, không tốn băng thông máy cá nhân).

Output của kernel `stage-<short>` được gắn thẳng vào job GPU (`--kernel-source stage-<short>`) nên chạy được
hoàn toàn offline trên cả `l4x4` (NvidiaL4) lẫn `rtx` (NvidiaRtxPro6000 / 6000pro).

Ví dụ sử dụng:
    # Stage theo preset có sẵn lên tất cả 14 tài khoản song song:
    python tools/stage_llm_kaggle.py --preset qwen25-7b-instruct --all
    python tools/stage_llm_kaggle.py --preset qwen25-3b-instruct --accounts default acc2 acc3 acc4

    # Stage bất kỳ repo HuggingFace nào:
    python tools/stage_llm_kaggle.py --repo Qwen/Qwen2.5-7B-Instruct --short qwen25-7b-instruct --all

    # Kiểm tra trạng thái stage trên tất cả tài khoản:
    python tools/stage_llm_kaggle.py --status qwen25-7b-instruct --all
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kaggle_run as kr  # noqa: E402

DEFAULT_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.model",
    "*.tiktoken",
    "*.txt",
    "*.jinja",
    "*.py",
]

PRESETS: dict[str, dict] = {
    "qwen25-3b-instruct": {
        "repo": "Qwen/Qwen2.5-3B-Instruct",
        "patterns": DEFAULT_PATTERNS,
    },
    "qwen25-7b-instruct": {
        "repo": "Qwen/Qwen2.5-7B-Instruct",
        "patterns": DEFAULT_PATTERNS,
    },
    "qwen25-14b-instruct": {
        "repo": "Qwen/Qwen2.5-14B-Instruct",
        "patterns": DEFAULT_PATTERNS,
    },
    "gemma-3-4b-it": {
        "repo": "unsloth/gemma-3-4b-it",
        "patterns": DEFAULT_PATTERNS,
    },
    "gemma3-27b-p1": {
        "repo": "unsloth/gemma-3-27b-it",
        "patterns": [
            "*.json",
            "*.txt",
            "*.model",
            "*.tiktoken",
            "*.jinja",
            "model-00001-of-00012.safetensors",
            "model-00002-of-00012.safetensors",
            "model-00003-of-00012.safetensors",
        ],
    },
    "gemma3-27b-p2": {
        "repo": "unsloth/gemma-3-27b-it",
        "patterns": [
            "model-00004-of-00012.safetensors",
            "model-00005-of-00012.safetensors",
            "model-00006-of-00012.safetensors",
        ],
    },
    "gemma3-27b-p3": {
        "repo": "unsloth/gemma-3-27b-it",
        "patterns": [
            "model-00007-of-00012.safetensors",
            "model-00008-of-00012.safetensors",
            "model-00009-of-00012.safetensors",
        ],
    },
    "gemma3-27b-p4": {
        "repo": "unsloth/gemma-3-27b-it",
        "patterns": [
            "model-00010-of-00012.safetensors",
            "model-00011-of-00012.safetensors",
            "model-00012-of-00012.safetensors",
        ],
    },
    "gemma-2-9b-it": {
        "repo": "unsloth/gemma-2-9b-it",
        "patterns": DEFAULT_PATTERNS,
    },
    "aya-expanse-8b": {
        "repo": "CohereForAI/aya-expanse-8b",
        "patterns": DEFAULT_PATTERNS,
    },
    "sarvam-1": {
        "repo": "sarvamai/sarvam-1",
        "patterns": DEFAULT_PATTERNS,
    },
    "sarvam-m-p1": {
        "repo": "sarvamai/sarvam-m",
        "patterns": [
            "*.json",
            "*.txt",
            "*.model",
            "*.tiktoken",
            "*.jinja",
            "model-00001-of-00010.safetensors",
            "model-00002-of-00010.safetensors",
            "model-00003-of-00010.safetensors",
        ],
    },
    "sarvam-m-p2": {
        "repo": "sarvamai/sarvam-m",
        "patterns": [
            "model-00004-of-00010.safetensors",
            "model-00005-of-00010.safetensors",
            "model-00006-of-00010.safetensors",
        ],
    },
    "sarvam-m-p3": {
        "repo": "sarvamai/sarvam-m",
        "patterns": [
            "model-00007-of-00010.safetensors",
            "model-00008-of-00010.safetensors",
            "model-00009-of-00010.safetensors",
            "model-00010-of-00010.safetensors",
        ],
    },
    "bge-m3": {
        "repo": "BAAI/bge-m3",
        "patterns": DEFAULT_PATTERNS + ["pytorch_model.bin"],
    },
    "bge-reranker-v2-m3": {
        "repo": "BAAI/bge-reranker-v2-m3",
        "patterns": DEFAULT_PATTERNS,
    },
    "ministral3-14b-p1": {
        "repo": "mistralai/Ministral-3-14B-Instruct-2512-BF16",
        "patterns": [
            "*.json",
            "*.txt",
            "*.model",
            "*.tiktoken",
            "*.jinja",
            "model-00001-of-00006.safetensors",
            "model-00002-of-00006.safetensors",
            "model-00003-of-00006.safetensors",
        ],
    },
    "ministral3-14b-p2": {
        "repo": "mistralai/Ministral-3-14B-Instruct-2512-BF16",
        "patterns": [
            "model-00004-of-00006.safetensors",
            "model-00005-of-00006.safetensors",
            "model-00006-of-00006.safetensors",
        ],
    },
    "gemma3-12b-p1": {
        "repo": "unsloth/gemma-3-12b-it",
        "patterns": [
            "*.json",
            "*.txt",
            "*.model",
            "*.tiktoken",
            "*.jinja",
            "model-00001-of-00005.safetensors",
            "model-00002-of-00005.safetensors",
            "model-00003-of-00005.safetensors",
        ],
    },
    "gemma3-12b-p2": {
        "repo": "unsloth/gemma-3-12b-it",
        "patterns": [
            "model-00004-of-00005.safetensors",
            "model-00005-of-00005.safetensors",
        ],
    },
    "krutrim2-12b-p1": {
        "repo": "krutrim-ai-labs/Krutrim-2-instruct",
        "patterns": ["*.json", "*.txt", "*.model", "*.tiktoken", "*.jinja"],
        "bin_shards_to_bf16": [
            "pytorch_model-00001-of-00010.bin",
            "pytorch_model-00002-of-00010.bin",
            "pytorch_model-00003-of-00010.bin",
            "pytorch_model-00004-of-00010.bin",
            "pytorch_model-00005-of-00010.bin",
        ],
    },
    "krutrim2-12b-p2": {
        "repo": "krutrim-ai-labs/Krutrim-2-instruct",
        "patterns": [],
        "bin_shards_to_bf16": [
            "pytorch_model-00006-of-00010.bin",
            "pytorch_model-00007-of-00010.bin",
            "pytorch_model-00008-of-00010.bin",
            "pytorch_model-00009-of-00010.bin",
            "pytorch_model-00010-of-00010.bin",
        ],
    },
    "qwen35-9b-p1": {
        "repo": "Qwen/Qwen3.5-9B",
        "patterns": [
            "*.json",
            "*.txt",
            "*.model",
            "*.tiktoken",
            "*.jinja",
            "model.safetensors-00001-of-00004.safetensors",
            "model.safetensors-00002-of-00004.safetensors",
        ],
    },
    "qwen35-9b-p2": {
        "repo": "Qwen/Qwen3.5-9B",
        "patterns": [
            "model.safetensors-00003-of-00004.safetensors",
            "model.safetensors-00004-of-00004.safetensors",
        ],
    },
}

STAGE_SCRIPT = """import gc, json, os, shutil
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import snapshot_download

token = {hf_token!r} or None
out = "/kaggle/working/{short}"
os.makedirs(out, exist_ok=True)
base_patterns = {patterns!r}
bin_shards = {bin_shards!r}

if base_patterns:
    for attempt in range(5):
        try:
            snapshot_download(
                repo_id="{repo}",
                local_dir=out,
                allow_patterns=base_patterns,
                ignore_patterns=["*.msgpack", "*.h5", "*.ot", "consolidated*", "images/*"],
                token=token,
                max_workers=8,
            )
            break
        except Exception as err:
            print("retry", attempt, err, flush=True)
            if attempt == 4:
                raise
    shutil.rmtree(os.path.join(out, ".cache"), ignore_errors=True)

if bin_shards:
    import torch
    from safetensors.torch import save_file

    bin_idx = os.path.join(out, "pytorch_model.bin.index.json")
    if os.path.isfile(bin_idx):
        idx_data = json.load(open(bin_idx, encoding="utf-8"))
        wmap = idx_data.get("weight_map") or {{}}
        new_wmap = {{k: v.replace("pytorch_model-", "model-").replace(".bin", ".safetensors") for k, v in wmap.items()}}
        meta = dict(idx_data.get("metadata") or {{}})
        if "total_size" in meta:
            meta["total_size"] = int(meta["total_size"]) // 2
        st_idx = os.path.join(out, "model.safetensors.index.json")
        json.dump({{"metadata": meta, "weight_map": new_wmap}}, open(st_idx, "w", encoding="utf-8"), indent=2)
        os.remove(bin_idx)
        print("Converted pytorch_model.bin.index.json -> model.safetensors.index.json")

    cfg_p = os.path.join(out, "config.json")
    if os.path.isfile(cfg_p):
        cfg_d = json.load(open(cfg_p, encoding="utf-8"))
        cfg_d["torch_dtype"] = "bfloat16"
        json.dump(cfg_d, open(cfg_p, "w", encoding="utf-8"), indent=2)

    for bname in bin_shards:
        for attempt in range(5):
            try:
                snapshot_download(repo_id="{repo}", local_dir=out, allow_patterns=[bname], token=token, max_workers=4)
                break
            except Exception as err:
                print("retry shard", bname, attempt, err, flush=True)
                if attempt == 4:
                    raise
        shutil.rmtree(os.path.join(out, ".cache"), ignore_errors=True)
        bpath = os.path.join(out, bname)
        st_name = bname.replace("pytorch_model-", "model-").replace(".bin", ".safetensors")
        st_path = os.path.join(out, st_name)
        sd = torch.load(bpath, map_location="cpu", weights_only=True)
        sd_bf16 = {{k: (v.to(torch.bfloat16).contiguous() if torch.is_floating_point(v) else v.contiguous()) for k, v in sd.items()}}
        del sd
        gc.collect()
        os.remove(bpath)
        save_file(sd_bf16, st_path, metadata={{"format": "pt"}})
        del sd_bf16
        gc.collect()
        print("Converted", bname, "->", st_name, round(os.path.getsize(st_path) / (1024 ** 2), 2), "MB", flush=True)

shutil.rmtree(os.path.join(out, ".cache"), ignore_errors=True)
total_gb = 0.0
for f in sorted(os.listdir(out)):
    p = os.path.join(out, f)
    if os.path.isfile(p):
        sz = os.path.getsize(p)
        total_gb += sz / (1024 ** 3)
        print(f, round(sz / (1024 ** 2), 2), "MB")
print(f"DONE staging {short}: {{total_gb:.2f}} GB")
"""


def _push_one(alias: str, acc: dict[str, str], repo: str, short: str, patterns: list[str], bin_shards: list[str], hf_token: str, force: bool) -> str:
    kernel_slug = f"stage-{short}"
    kernel_id = f'{acc["username"]}/{kernel_slug}'
    if not force:
        st = kr.kernel_status({"account": alias, "kernel_id": kernel_id})
        if st in {"complete", "running", "queued"}:
            return f"{alias:<8} ({acc['username']:<20}) -> {kernel_id}: đã {st} (thêm --force nếu muốn chạy lại)"

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "stage.py").write_text(
            STAGE_SCRIPT.format(short=short, repo=repo, patterns=patterns, bin_shards=bin_shards, hf_token=hf_token),
            encoding="utf-8",
        )
        meta = {
            "id": kernel_id,
            "title": kernel_slug,
            "code_file": "stage.py",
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
    return f"{alias:<8} ({acc['username']:<20}) -> {kernel_id}: {last[:110]}"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), help="tên preset model chuẩn")
    ap.add_argument("--repo", help="HuggingFace repo_id (vd. Qwen/Qwen2.5-7B-Instruct)")
    ap.add_argument("--short", help="tên thư mục ngắn (tạo kernel stage-<short>)")
    ap.add_argument("--patterns", default=",".join(DEFAULT_PATTERNS))
    ap.add_argument("--status", metavar="SHORT", help="kiểm tra trạng thái kernel stage-<SHORT>")
    ap.add_argument("--accounts", nargs="*", help="danh sách alias tài khoản (vd. default acc2 acc3)")
    ap.add_argument("--all", action="store_true", help="chạy đồng thời trên tất cả tài khoản trong .env")
    ap.add_argument("--force", action="store_true", help="push lại kể cả khi đã complete")
    args = ap.parse_args()

    all_accs = kr.accounts()
    if args.all or not args.accounts:
        targets = all_accs
    else:
        targets = {k: kr.account(k) for k in args.accounts}

    if args.status:
        with concurrent.futures.ThreadPoolExecutor(min(14, len(targets))) as ex:
            futs = {
                ex.submit(kr.kernel_status, {"account": a, "kernel_id": f'{acc["username"]}/stage-{args.status}'}): (a, acc["username"])
                for a, acc in targets.items()
            }
            for fut in concurrent.futures.as_completed(futs):
                a, u = futs[fut]
                print(f"  {a:<8} ({u:<20}) stage-{args.status}: {fut.result()}")
        return

    if args.preset:
        spec = PRESETS[args.preset]
        repo = spec["repo"]
        short = args.short or args.preset
        patterns = spec["patterns"]
        bin_shards = spec.get("bin_shards_to_bf16", [])
    elif args.repo and args.short:
        repo = args.repo
        short = args.short
        patterns = [p.strip() for p in args.patterns.split(",") if p.strip()]
        bin_shards = []
    else:
        sys.exit("Cần truyền `--preset <name>` HOẶC cả `--repo <hf_id> --short <slug>`, hoặc `--status <slug>`.")

    env_vals = kr.load_dotenv()
    hf_token = env_vals.get("HF_TOKEN", "")
    print(f"Staging {repo} -> stage-{short} trên {len(targets)} tài khoản...")
    with concurrent.futures.ThreadPoolExecutor(min(14, len(targets))) as ex:
        futs = [
            ex.submit(_push_one, alias, acc, repo, short, patterns, bin_shards, hf_token, args.force)
            for alias, acc in targets.items()
        ]
        for fut in concurrent.futures.as_completed(futs):
            print(" ", fut.result(), flush=True)


if __name__ == "__main__":
    main()
