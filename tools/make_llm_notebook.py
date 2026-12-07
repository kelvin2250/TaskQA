"""Sinh taskqa_llm.ipynb: Notebook thực nghiệm chuẩn hóa cho BLP-2027 Task 2 trên Kaggle (L4x4 / RTX PRO 6000 / T4).

Chạy lệnh sau mỗi khi cập nhật template:
    python tools/make_llm_notebook.py

Đặc điểm thiết kế (kế thừa từ hệ thống vicoqa + tối ưu riêng cho BLP-2027 Task 2):
  - Tương thích 100% với `tools/kaggle_run.py`, `tools/scheduler.py`, và `tools/pack_run.py`:
    cell config có `EXPERIMENTS = {...}`, `EXPERIMENT = "..."`, `CFG`, `validate_config(CFG)`.
  - Chạy hoàn toàn OFFLINE (không cần internet trên `NvidiaRtxPro6000` và `NvidiaL4`):
    * LoRA viết thuần PyTorch (`LoRALinear` + `answer_loss` không tạo bảng logits B×L×V gây tràn VRAM).
    * Hỗ trợ Data-Parallel nhiều GPU (`TRAIN_GPUS=0`, `GEN_GPUS=0`, `EVAL_MULTI_GPU=True`) cho `4×Nvidia L4`
      và tự động mở rộng batch lớn khi phát hiện `RTX PRO 6000` (96 GB VRAM).
    * Unicode BM25 theo từng `(lang, region)` viết thuần Python/math + `unicodedata` (zero dependency,
      tự loại chính `id` đang train để chống lộ đáp án).
    * Cổng cắm Gated RAG (`RAG_PASSAGES_FILE`, `RAG_MIN_SCORE`, `RAG_CATEGORIES`) chống loãng ngữ cảnh.
    * Hỗ trợ Exact Layer-9 BERTScore MBR Decoding (`DECODE_MODE="mbr_bertscore"`) & LoRA Weight Soup (`SOUP_ADAPTERS`).
  - Xuất đầy đủ bảng phân tích lỗi trên `dev`:
    `best_dev_summary.json`, `best_dev_scores.csv`, `best_dev_by_lang.csv`,
    `best_dev_by_region.csv`, `best_dev_by_category.csv`, `training_log.json`, `manifest.json`,
    cùng file nộp chuẩn EvalAI `submission_dev_test/task.jsonl` + `task.zip` (đã qua `format_checker`)
    và điểm `dev_test` niêm phong trong `sealed_dev_test/`.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


CELLS = [
    md(
        r"""
# BLP-2027 Task 2 — Cultural QA Experiment Engine (`taskqa_llm.ipynb`)

File này được sinh tự động bởi `tools/make_llm_notebook.py`. Không sửa tay trực tiếp trên `.ipynb`; hãy sửa trong `tools/make_llm_notebook.py` rồi chạy lại generator.

- **Hạ tầng hỗ trợ:** Kaggle `RTX PRO 6000` (`96 GB`), Kaggle `4 × NVIDIA L4` (`4 × 24 GB`), Kaggle `2 × T4`, hoặc Linux GPU Server.
- **Giao thức chống leakage:** Mọi quyết định chọn prompt / mô hình / siêu tham số / RAG đều đọc trên `dev` (`5,146` QA); kết quả `dev_test` (`10,392` QA) được đóng gói sẵn `task.zip` và niêm phong điểm ở `<run>/sealed_dev_test/`.
"""
    ),
    code(
        r"""
import csv, gc, hashlib, json, math, os, random, re, shutil, sys, time, unicodedata, zipfile
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
"""
    ),
    code(
        r"""
EXPERIMENT = "E3_lora_bm25_2s"
OVERRIDES = {}

BASE_CFG = {
    "RUN_MODE": "full",                 # "smoke" (kiểm tra nhanh 2-3 phút) | "full"
    "SUBTASK": "2B",                    # "2B" (1 model đa ngôn ngữ) | "2A" (1 model đơn ngữ theo LANGS)
    "LANGS": ["bn", "en", "as", "hi"],  # với 2A truyền 1 ngôn ngữ, vd. ["bn"]
    "EVAL_DEV_TEST": True,              # sinh dự đoán + đóng gói task.zip cho tập dev_test
    "SEAL_DEV_TEST": True,              # niêm phong điểm dev_test vào sealed_dev_test/ (chống overfit leaderboard)
    "SAVE_BEST_ADAPTER": True,          # lưu lora.safetensors (pack 4 job có thể tắt nếu muốn tiết kiệm ổ đĩa)
    "OUTPUT_ROOT": "/kaggle/working/taskqa_runs" if Path("/kaggle").exists() else "./runs/local_nb",
    "SEED": 42,

    # --- Model ---
    "MODEL_NAME": "Qwen/Qwen2.5-7B-Instruct",
    "MODEL_PATH": "",                   # để trống = tự dò trong /kaggle/input theo MODEL_HINT, nếu có mạng thì tải HF
    "MODEL_HINT": "qwen25-7b-instruct", # chuỗi con khớp thư mục model trong /kaggle/input
    "TRUST_REMOTE_CODE": False,
    "CHAT_TEMPLATE_KWARGS": {},

    # --- Geo-Cultural Prompt & In-Domain Exemplars & Gated RAG ---
    "PROMPT_MODE": "geo_persona",       # "minimal" | "geo_persona" | "concise_expert" | "native_complete" | "slice_calibrated"
    "EXEMPLAR_K": 2,                    # số cặp (Q, A) cùng (lang, region) lấy bằng Unicode-BM25 từ tập train
    "EXEMPLAR_DROPOUT": 0.0,            # xác suất giảm/bỏ ngẫu nhiên exemplar lúc train để học tri thức tham số thực
    "FILTER_EXEMPLARS": False,          # lọc bỏ exemplar quá ngắn (<=7 từ), quá dài (>65 từ) hoặc sai script
    "EXEMPLAR_MIN_BM25": 0.0,           # ngưỡng điểm BM25 tối thiểu để giữ exemplar (vd. 5.0 chống nhiễu stopword)
    "EXEMPLAR_HYBRID_RRF": False,       # True = kết hợp Word BM25 + Char 4-gram BM25 qua Reciprocal Rank Fusion (RRF)
    "CATEGORY_BOOST": 1.25,             # hệ số ưu tiên cùng category khi truy xuất BM25
    "ADAPTIVE_BUDGET": False,           # điều chỉnh độ dài đích theo bn_in (14-24w) & câu hỏi factoid hẹp / names (10-20w)
    "TAG_EXEMPLAR_MATCH": False,        # gắn nhãn [HIGH MATCH] vs [STYLE-ONLY — different topic] đồng nhất lúc train & test
    "AS_ORTHO_FIX": False,              # sửa lỗi র->ৰ và 0-9->০-৯ cho Assamese (as) theo chuẩn 99.8% gold
    "SCRIPT_GUARD": False,              # bọc khung chủ đề bản địa nếu câu trả lời chỉ có số / từ viết tắt Latin
    "STRICT_BANGLA_BANS": True,         # chặn từ hư/trợ động từ thuần Bangla rò rỉ sang dữ liệu tổng hợp Assamese (0% FP trên gold as)
    "SYNTH_EXPORT_MODE": False,         # chế độ tổng hợp & lọc dữ liệu cầu nối Assamese (/kaggle/working/as_bridge_train.jsonl)
    "SYNTH_MAX_ITEMS": 1650,            # số mẫu nguồn pan-Indian tối đa đem chuyển dịch sang Assamese ở SYNTH_EXPORT_MODE
    "RAG_PASSAGES_FILE": "",            # chuỗi con tên file JSONL chứa external passages (nếu thử nghiệm RAG)
    "RAG_TOP_K": 2,                     # số đoạn văn tối đa đưa vào prompt
    "RAG_MIN_SCORE": 0.60,              # chốt chặn Gated RAG: đoạn văn có rerank score < ngưỡng sẽ bị loại bỏ
    "RAG_CATEGORIES": [],               # rỗng = mọi category; hoặc chỉ bật cho ["immigration","literature","names","geography"]
    "MAX_PROMPT_TOKENS": 1280,
    "MAX_TARGET_TOKENS": 512,
    "MAX_NEW_TOKENS": 192,
    "MAX_NEW_TOKENS_BY_LANG": {},

    # --- Training (Pure-PyTorch LoRA SFT & On-Policy SimPO+BC) ---
    "TRAIN": True,                      # False = chỉ chạy inference (zero-shot / LOAD_ADAPTER / SOUP / MERGE)
    "TRAIN_STAGE": "sft",               # "sft" | "simpo_bc" (hậu huấn luyện đối chiếu trực tiếp Layer-9 BERTScore)
    "INIT_ADAPTER": "",                 # nạp lora.safetensors khởi đầu khi chạy TRAIN_STAGE="simpo_bc"
    "CLEAN_TRAIN": False,               # lọc bỏ mẫu train sai script, mảnh vụn <=3 từ (ngoài names) và văn bản >110 từ
    "UNIMAX_MIX": False,                # cân bằng 1-epoch UniMax-2B (as x3.5, hi x1.35, bn_in x1.1, bn_bd x0.95, en_bd x1.15, en_qa x1.0)
    "SLICE_WEIGHTS": {},                # ghi đè tỉ lệ nhân bản theo "lang_region" (vd. {"as_in": 4.0, "hi_in": 1.4})
    "SYNTH_TRAIN_FILE": "",             # chuỗi con tên file JSONL dữ liệu tổng hợp không lặp (vd. cầu nối Assamese)
    "METHOD": "base",                   # "base" | "neftune"
    "AS_UPSAMPLE": 1,                   # nhân bản mẫu Assamese (as) lúc train 2B (vd. 3 hoặc 4 vì as chỉ có 1,131 câu)
    "LANG_TEMP_ALPHA": 1.0,             # < 1.0 (vd. 0.5, 0.35): upsample cân bằng theo (lang, region) tỉ lệ N^alpha
    "NUM_EPOCHS": 2,
    "LEARNING_RATE": 2e-4,
    "WEIGHT_DECAY": 0.0,
    "WARMUP_RATIO": 0.05,
    "MAX_GRAD_NORM": 1.0,
    "LORA_R": 16,
    "LORA_ALPHA": 32,
    "RSLORA": False,                    # True: scale = alpha / sqrt(r) (ổn định cho rank lớn r=32..64)
    "LORA_DROPOUT": 0.05,
    "LORA_TARGETS": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "NEFT_ALPHA": 5.0,
    "GRADIENT_CHECKPOINTING": True,
    "PREF_PROMPTS": 9600,               # số câu train chọn lọc để sinh cặp SimPO+BC on-policy
    "PREF_K": 6,                        # số ứng viên lấy mẫu mỗi câu khi tạo cặp SimPO+BC
    "SIMPO_BETA": 2.5,
    "SIMPO_GAMMA_RATIO": 0.5,
    "SIMPO_BC_WEIGHT": 0.15,

    # --- Hardware & Multi-GPU Auto-Scaling ---
    "AUTO_HARDWARE": True,              # tự chỉnh ngân sách token theo VRAM thực tế (RTX PRO 6000 96GB vs 4xL4 24GB vs T4)
    "TOKENS_PER_BATCH": 16384,          # tổng token mỗi bước cập nhật trọng số (optimizer step)
    "MICRO_TOKENS": 4096,               # token mỗi micro-batch trên 1 GPU
    "TRAIN_GPUS": 0,                    # 0 = dùng tất cả GPU khả dụng (data-parallel LoRA trên 4xL4); 1 = 1 GPU
    "GEN_GPUS": 0,                      # 0 = chia tải sinh đáp án trên tất cả GPU
    "EVAL_MULTI_GPU": True,             # bật sinh song song nhiều GPU
    "GEN_TOKENS_PER_BATCH": 16384,
    "GEN_MAX_BATCH": 16,

    # --- Decoding / CULTURA-MBR / Adapter Reuse / Exact DeltaW Merging (Engine v2.4) ---
    "DECODE_MODE": "greedy",            # "greedy" | "mbr_token" | "mbr_bertscore"
    "REPETITION_PENALTY": 1.05,
    "PROMPT_SAFE_REP_PENALTY": True,    # chỉ phạt lặp trên các token mới sinh (không phạt token trong prompt/exemplars)
    "EOS_MIN_WORDS_BY_REGION": {},      # vd. {"as_in": 24, "hi_in": 24, "bn_bd": 22}; quy đổi theo fertility thực của tokenizer & tự tắt trên factoid
    "EOS_MIN_NEW_TOKENS_BY_REGION": {}, # vd. {"as_in": 96, "hi_in": 76, "bn_bd": 84}; tự tắt (=0) trên câu hỏi factoid hẹp
    "EOS_PENALTY": 1.0,                 # > 1.0 (vd. 1.08): ghi đè EOS_SOFT_PENALTY trên đúng STOP_IDS / END_ID
    "EOS_SOFT_PENALTY": 1.07,           # phạt mềm CTRL trên STOP_IDS trước ngưỡng EOS_MIN_WORDS/NEW_TOKENS_BY_REGION
    "LOOP_STOPPER_MAX_PERIOD": 36,      # chặn vòng lặp cụm từ đa chu kỳ (3x cho p=2..9, 2x cho p=10..36; 0 = tắt)
    "SAMPLE_MODE": "single",            # "single" | "three_tier_minp" (greedy + focused min_p + exploratory min_p)
    "SAMPLE_N": 8,                      # số ứng viên lấy mẫu thêm (ngoài ứng viên greedy vị trí 0) khi chạy MBR
    "SAMPLE_N_BY_LANG": {},             # phân bổ số mẫu theo ngôn ngữ (vd. {"as": 12, "hi": 5, "bn": 4, "en": 4})
    "SAMPLE_TEMPERATURE": 0.7,
    "SAMPLE_TOP_P": 0.90,
    "SAMPLE_MIN_P": 0.0,                # > 0 (vd. 0.06): cắt đuôi xác suất thấp theo Min-p (Nguyen et al. ICLR 2025)
    "MBR_BETA": 1.0,                    # > 1.0 (vd. 1.22): ưu tiên Recall trong ma trận F_beta của CULTURA-MBR
    "MBR_BETA_BY_LANG": {},             # vd. {"bn": 1.12, "en": 1.15, "as": 1.24, "hi": 1.26}
    "MBR_BETA_BY_REGION": {},           # vd. {"as_in": 1.24, "hi_in": 1.26, "bn_bd": 1.16, "bn_in": 1.04, "en_bd": 1.15, "en_qa": 1.15}
    "MBR_SHORT_FACTOID_BETA": 0.95,     # khi med_len <= 16 hoặc category == "names" -> hạ beta bảo vệ Precision
    "MBR_POWER": 1.0,                   # mũ làm sắc (vd. 1.5) giảm nhiễu ứng viên ngoại lai trong MBR
    "MBR_GREEDY_WEIGHT": 1.0,           # trọng số neo cho ứng viên greedy vị trí 0 (vd. 1.25)
    "MBR_UTILITY_MODE": "raw",          # "raw" ("fbeta_power") | "rank_centroid" (Rank(BS-F_beta) + Rank(Lex+QSubj) + CBMBR centroid)
    "MBR_LEX_WEIGHT": 0.12,             # tỉ trọng Rank(0.6*ROUGE_L + 0.4*Q_Subject_Recall) khi MBR_UTILITY_MODE="rank_centroid"
    "MBR_CENTROID_BONUS": 0.0,          # thưởng RankNorm(centroid_similarity) bổ sung trên ứng viên hợp lệ khi chạy rank_centroid
    "MBR_MULTIVIEW_AS": False,          # True = lấy mẫu 3 prompt views cho Assamese (+ câu BM25 thấp khi bật MBR_MULTIVIEW_LOW_BM25)
    "MBR_MULTIVIEW_LANGS": [],          # danh sách ngôn ngữ bật 3-view MBR (vd. ["as"])
    "MBR_MULTIVIEW_K_VIEWS": [],        # vd. [2, 1, 0]: chia mẫu qua 3 mức EXEMPLAR_K (rỗng = [normal, swap, top1])
    "MBR_MULTIVIEW_LOW_BM25": 0.0,      # > 0 (vd. 13.5): bật 3-view EXEMPLAR_K=[2,1,0] cho câu có top-1 BM25 < ngưỡng
    "EXEMPLAR_SWAP": False,             # đảo thứ tự 2 exemplar đầu tiên lúc suy luận để triệt tiêu recency entity copying
    "SAVE_DEV_MBR_CANDS": True,         # xuất dev_mbr_cands.jsonl khi chạy mbr_bertscore để hậu kiểm/tinh chỉnh
    "SAMPLE_TOKENS_PER_BATCH": 10240,
    "LOAD_ADAPTER": "",                 # chuỗi con đường dẫn lora.safetensors đã train (khi TRAIN=False)
    "SOUP_ADAPTERS": [],                # danh sách đường dẫn con tới K file lora.safetensors để gộp Weight Soup
    "SOUP_NORM_PRESERVE": False,        # mặc định False cho Weight Soup tuyến tính thuần túy; True nếu muốn bảo toàn chuẩn
    "MERGE_ADAPTERS": [],               # gộp chính xác float32 DeltaW = (alpha/r)*B@A thẳng vào base.weight
    "MERGE_BASIN_GROUPS": [],           # HBSM: gộp tuyến tính nội basin trước khi căn chỉnh không gian con liên basin
    "MERGE_SVD_TOPK": 0,                # > 0 (vd. 22): khử nhiễu đuôi kỳ dị QR-SVD giữ top-k thành phần trước khi merge
    "MERGE_METHOD": "knots_ties",       # "linear" | "slerp" | "knots_ties" | "ct_knots" | "hbsm" | "iso_c" | "ties" | "dare_ties" | "della"
    "MERGE_WEIGHTS": [],
    "MERGE_ALPHAS": [],
    "MERGE_RSLORA": [],
    "MERGE_DENSITY": 0.50,
    "MERGE_LAMBDA": 1.0,
    "NORM_PRESERVE": True,              # bảo toàn chuẩn Frobenius sum_k w_k * ||DeltaW_k||_F sau khi gộp
    "MERGE_SWEEP_SPECS": [],            # danh sách cấu hình merge quét trực tiếp trên dev trong 1 kernel (khôi phục W0 từ CPU)

    # --- Scorer ---
    "SCORER_BATCH_SIZE": 32,
    "SMOKE_TRAIN_PER_LANG": 24,
    "SMOKE_EVAL_PER_LANG": 12,
    "SMOKE_MAX_STEPS": 10,
}

EXPERIMENTS = {
    # Wave 0 & 1: Baselines & Ablation trên Subtask 2B (1 model cho cả 4 ngôn ngữ)
    "E0_zeroshot":     {"TRAIN": False, "PROMPT_MODE": "minimal",     "EXEMPLAR_K": 0},
    "E0_geo_zs":       {"TRAIN": False, "PROMPT_MODE": "geo_persona", "EXEMPLAR_K": 0},
    "E0_bm25_2s_zs":   {"TRAIN": False, "PROMPT_MODE": "geo_persona", "EXEMPLAR_K": 2},
    "E1_lora_minimal": {"TRAIN": True,  "PROMPT_MODE": "minimal",     "EXEMPLAR_K": 0},
    "E2_lora_geo":     {"TRAIN": True,  "PROMPT_MODE": "geo_persona", "EXEMPLAR_K": 0},
    "E3_lora_bm25_2s": {"TRAIN": True,  "PROMPT_MODE": "geo_persona", "EXEMPLAR_K": 2},
    "E4_lora_as_up":   {"TRAIN": True,  "PROMPT_MODE": "geo_persona", "EXEMPLAR_K": 2, "AS_UPSAMPLE": 4},
    "E5_lora_neftune": {"TRAIN": True,  "PROMPT_MODE": "geo_persona", "EXEMPLAR_K": 2, "AS_UPSAMPLE": 4, "METHOD": "neftune"},

    # Wave 2: Inference-time Agreement (MBR Decoding & Multi-Seed LoRA Weight Soup)
    "E6_mbr_token":    {"TRAIN": False, "PROMPT_MODE": "geo_persona", "EXEMPLAR_K": 2, "DECODE_MODE": "mbr_token",     "SAMPLE_N": 8},
    "E7_mbr_layer9":   {"TRAIN": False, "PROMPT_MODE": "geo_persona", "EXEMPLAR_K": 2, "DECODE_MODE": "mbr_bertscore", "SAMPLE_N": 8},
    "E8_soup":         {"TRAIN": False, "PROMPT_MODE": "geo_persona", "EXEMPLAR_K": 2},

    # Wave 3: Gated External Knowledge RAG & Balanced Cultural Mixture (Subtask 2B)
    "E9_gated_rag":           {"TRAIN": True,  "PROMPT_MODE": "geo_persona",      "EXEMPLAR_K": 2, "AS_UPSAMPLE": 4, "RAG_MIN_SCORE": 0.60},
    "E10_temp_mix_05":        {"TRAIN": True,  "PROMPT_MODE": "geo_persona",      "EXEMPLAR_K": 2, "LANG_TEMP_ALPHA": 0.50},
    "E11_native_complete":    {"TRAIN": True,  "PROMPT_MODE": "native_complete",  "EXEMPLAR_K": 3, "LANG_TEMP_ALPHA": 0.50},
    "E12_rslora32_mix":       {"TRAIN": True,  "PROMPT_MODE": "native_complete",  "EXEMPLAR_K": 3, "LANG_TEMP_ALPHA": 0.50, "LORA_R": 32, "LORA_ALPHA": 64, "RSLORA": True},
    "E13_unimax_clean_v1":    {
        "TRAIN": True, "NUM_EPOCHS": 1, "CLEAN_TRAIN": True, "UNIMAX_MIX": True,
        "TOKENS_PER_BATCH": 32768, "PROMPT_MODE": "slice_calibrated", "EXEMPLAR_K": 2, "EXEMPLAR_DROPOUT": 0.35,
        "FILTER_EXEMPLARS": True, "EXEMPLAR_MIN_BM25": 5.0, "CATEGORY_BOOST": 1.30,
        "AS_ORTHO_FIX": True, "SCRIPT_GUARD": True, "LORA_R": 32, "LORA_ALPHA": 64, "RSLORA": True,
        "MAX_PROMPT_TOKENS": 1408, "MAX_TARGET_TOKENS": 512, "MAX_NEW_TOKENS": 352,
        "MAX_NEW_TOKENS_BY_LANG": {"en": 144, "hi": 296, "bn": 352, "as": 352}, "REPETITION_PENALTY": 1.06,
    },
    "E14_cultura_mbr_fbeta":  {
        "TRAIN": False, "PROMPT_MODE": "slice_calibrated", "EXEMPLAR_K": 2,
        "FILTER_EXEMPLARS": True, "EXEMPLAR_MIN_BM25": 5.0, "CATEGORY_BOOST": 1.30,
        "AS_ORTHO_FIX": True, "SCRIPT_GUARD": True, "LORA_R": 32, "LORA_ALPHA": 64, "RSLORA": True,
        "MAX_PROMPT_TOKENS": 1408, "MAX_TARGET_TOKENS": 512, "MAX_NEW_TOKENS": 352,
        "MAX_NEW_TOKENS_BY_LANG": {"en": 144, "hi": 296, "bn": 352, "as": 352}, "REPETITION_PENALTY": 1.06,
        "DECODE_MODE": "mbr_bertscore", "SAMPLE_MODE": "three_tier_minp", "SAMPLE_N": 6,
        "SAMPLE_N_BY_LANG": {"as": 12, "hi": 4, "bn": 4, "en": 4},
        "MBR_BETA_BY_LANG": {"bn": 1.12, "en": 1.15, "as": 1.24, "hi": 1.26},
        "MBR_BETA_BY_REGION": {"as_in": 1.24, "hi_in": 1.26, "bn_bd": 1.16, "bn_in": 1.04, "en_bd": 1.15, "en_qa": 1.15},
        "MBR_SHORT_FACTOID_BETA": 0.95,
        "MBR_POWER": 1.5, "MBR_GREEDY_WEIGHT": 1.25,
    },
    "E15_simpo_bc_align":     {
        "TRAIN": True, "TRAIN_STAGE": "simpo_bc", "NUM_EPOCHS": 1, "LEARNING_RATE": 1.2e-5,
        "CLEAN_TRAIN": True, "PROMPT_MODE": "slice_calibrated", "EXEMPLAR_K": 2,
        "FILTER_EXEMPLARS": True, "EXEMPLAR_MIN_BM25": 5.0, "CATEGORY_BOOST": 1.30,
        "AS_ORTHO_FIX": True, "SCRIPT_GUARD": True, "LORA_R": 32, "LORA_ALPHA": 64, "RSLORA": True,
        "MAX_PROMPT_TOKENS": 1408, "MAX_TARGET_TOKENS": 512, "MAX_NEW_TOKENS": 352,
        "MAX_NEW_TOKENS_BY_LANG": {"en": 144, "hi": 296, "bn": 352, "as": 352}, "REPETITION_PENALTY": 1.06,
    },
    "E16_deltaw_merge_mbr":   {
        "TRAIN": False, "PROMPT_MODE": "slice_calibrated", "EXEMPLAR_K": 2,
        "FILTER_EXEMPLARS": True, "EXEMPLAR_MIN_BM25": 5.0, "CATEGORY_BOOST": 1.30,
        "AS_ORTHO_FIX": True, "SCRIPT_GUARD": True, "LORA_R": 32, "LORA_ALPHA": 64, "RSLORA": True,
        "MAX_PROMPT_TOKENS": 1408, "MAX_TARGET_TOKENS": 512, "MAX_NEW_TOKENS": 352,
        "MAX_NEW_TOKENS_BY_LANG": {"en": 144, "hi": 296, "bn": 352, "as": 352}, "REPETITION_PENALTY": 1.06,
        "DECODE_MODE": "mbr_bertscore", "SAMPLE_MODE": "three_tier_minp", "SAMPLE_N": 6,
        "SAMPLE_N_BY_LANG": {"as": 12, "hi": 4, "bn": 4, "en": 4},
        "MBR_BETA_BY_LANG": {"bn": 1.12, "en": 1.15, "as": 1.24, "hi": 1.26},
        "MBR_BETA_BY_REGION": {"as_in": 1.24, "hi_in": 1.26, "bn_bd": 1.16, "bn_in": 1.04, "en_bd": 1.15, "en_qa": 1.15},
        "MBR_SHORT_FACTOID_BETA": 0.95,
        "MBR_POWER": 1.5, "MBR_GREEDY_WEIGHT": 1.25,
    },
    "E17_synth_as_bridge":    {
        "TRAIN": False, "SYNTH_EXPORT_MODE": True, "SYNTH_MAX_ITEMS": 1650, "EVAL_DEV_TEST": False,
        "PROMPT_MODE": "slice_calibrated", "EXEMPLAR_K": 2,
        "FILTER_EXEMPLARS": True, "EXEMPLAR_MIN_BM25": 5.0, "CATEGORY_BOOST": 1.30,
        "AS_ORTHO_FIX": True, "SCRIPT_GUARD": True, "LORA_R": 32, "LORA_ALPHA": 64, "RSLORA": True,
        "MAX_PROMPT_TOKENS": 1408, "MAX_TARGET_TOKENS": 512, "MAX_NEW_TOKENS": 352,
        "MAX_NEW_TOKENS_BY_LANG": {"en": 144, "hi": 296, "bn": 352, "as": 352}, "REPETITION_PENALTY": 1.06,
        "DECODE_MODE": "greedy",
    },

    # Wave 4: Subtask 2A Monolingual Specialists (có thể gộp 4 job vào 1 kernel L4x4 bằng pack_run.py!)
    "M2A_bn": {"SUBTASK": "2A", "LANGS": ["bn"], "TRAIN": True, "PROMPT_MODE": "geo_persona", "EXEMPLAR_K": 2, "TRAIN_GPUS": 1, "GEN_GPUS": 1, "EVAL_MULTI_GPU": False},
    "M2A_en": {"SUBTASK": "2A", "LANGS": ["en"], "TRAIN": True, "PROMPT_MODE": "geo_persona", "EXEMPLAR_K": 2, "TRAIN_GPUS": 1, "GEN_GPUS": 1, "EVAL_MULTI_GPU": False},
    "M2A_as": {"SUBTASK": "2A", "LANGS": ["as"], "TRAIN": True, "PROMPT_MODE": "geo_persona", "EXEMPLAR_K": 2, "NUM_EPOCHS": 4, "TRAIN_GPUS": 1, "GEN_GPUS": 1, "EVAL_MULTI_GPU": False},
    "M2A_hi": {"SUBTASK": "2A", "LANGS": ["hi"], "TRAIN": True, "PROMPT_MODE": "geo_persona", "EXEMPLAR_K": 2, "TRAIN_GPUS": 1, "GEN_GPUS": 1, "EVAL_MULTI_GPU": False},
}

VALID_LANGS = ("bn", "en", "as", "hi")


def validate_config(cfg):
    assert cfg["RUN_MODE"] in {"smoke", "full"}
    assert cfg["SUBTASK"] in {"2A", "2B"}
    assert isinstance(cfg["LANGS"], list) and len(cfg["LANGS"]) >= 1 and set(cfg["LANGS"]) <= set(VALID_LANGS)
    if cfg["SUBTASK"] == "2A":
        assert len(cfg["LANGS"]) == 1, "Subtask 2A mỗi run chuẩn hóa phụ trách đúng 1 ngôn ngữ trong LANGS."
    assert cfg["PROMPT_MODE"] in {"minimal", "geo_persona", "concise_expert", "native_complete", "slice_calibrated"}
    assert cfg["METHOD"] in {"base", "neftune"}
    assert cfg["TRAIN_STAGE"] in {"sft", "simpo_bc"}
    assert cfg["DECODE_MODE"] in {"greedy", "mbr_token", "mbr_bertscore"}
    assert cfg["SAMPLE_MODE"] in {"single", "three_tier_minp"}
    assert cfg["MERGE_METHOD"] in {"linear", "slerp", "knots_ties", "ct_knots", "hbsm", "iso_c", "ties", "dare_ties", "della"}
    assert cfg["MBR_UTILITY_MODE"] in {"raw", "fbeta", "fbeta_power", "rank_centroid"}
    assert 0.0 <= float(cfg["MBR_LEX_WEIGHT"]) <= 1.0
    assert 0.0 <= float(cfg["MBR_CENTROID_BONUS"]) <= 1.0
    assert float(cfg["MBR_MULTIVIEW_LOW_BM25"]) >= 0.0
    assert isinstance(cfg["MBR_MULTIVIEW_K_VIEWS"], list) and all(isinstance(x, int) and x >= 0 for x in cfg["MBR_MULTIVIEW_K_VIEWS"])
    assert float(cfg["EOS_SOFT_PENALTY"]) >= 1.0 and float(cfg["EOS_PENALTY"]) >= 1.0
    assert isinstance(cfg["EOS_MIN_WORDS_BY_REGION"], dict) and isinstance(cfg["EOS_MIN_NEW_TOKENS_BY_REGION"], dict)
    assert isinstance(cfg["MBR_MULTIVIEW_AS"], bool)
    assert int(cfg["MERGE_SVD_TOPK"]) >= 0
    assert isinstance(cfg["MBR_MULTIVIEW_LANGS"], list) and set(cfg["MBR_MULTIVIEW_LANGS"]) <= set(VALID_LANGS)
    assert cfg["EXEMPLAR_K"] >= 0 and cfg["AS_UPSAMPLE"] >= 1
    assert cfg["NUM_EPOCHS"] >= 1 and cfg["LORA_R"] >= 1
    assert cfg["MICRO_TOKENS"] <= cfg["TOKENS_PER_BATCH"]
    has_direct_merge = bool(cfg["MERGE_ADAPTERS"] or cfg["MERGE_BASIN_GROUPS"])
    assert not (cfg["MERGE_ADAPTERS"] and cfg["MERGE_BASIN_GROUPS"]), "Chỉ dùng một trong hai: MERGE_ADAPTERS hoặc MERGE_BASIN_GROUPS"
    assert not (cfg["LOAD_ADAPTER"] and cfg["TRAIN"]), "LOAD_ADAPTER chỉ dùng khi TRAIN=False (dùng INIT_ADAPTER cho simpo_bc)"
    assert not (cfg["SOUP_ADAPTERS"] and (cfg["TRAIN"] or cfg["LOAD_ADAPTER"] or has_direct_merge or cfg["MERGE_SWEEP_SPECS"])), "SOUP_ADAPTERS chỉ dùng riêng khi TRAIN=False"
    assert not (has_direct_merge and (cfg["TRAIN"] or cfg["LOAD_ADAPTER"] or cfg["SOUP_ADAPTERS"] or cfg["MERGE_SWEEP_SPECS"])), "MERGE_ADAPTERS/MERGE_BASIN_GROUPS chỉ dùng riêng khi TRAIN=False"
    assert not (cfg["MERGE_SWEEP_SPECS"] and (cfg["TRAIN"] or cfg["LOAD_ADAPTER"] or cfg["SOUP_ADAPTERS"] or has_direct_merge)), "MERGE_SWEEP_SPECS chỉ dùng riêng khi TRAIN=False"
    unknown = set(cfg) - set(BASE_CFG) - {"EXPERIMENT", "ADAPTER_SHA256", "SOURCE_KERNELS"}
    assert not unknown, f"Phát hiện key cấu hình lạ (sai chính tả?): {sorted(unknown)}"
    for _sp in cfg["MERGE_SWEEP_SPECS"]:
        assert _sp.get("adapters") or _sp.get("basin_groups") or _sp.get("basins"), f"MERGE_SWEEP_SPECS thiếu adapters/basin_groups: {_sp}"
        assert _sp.get("method", cfg["MERGE_METHOD"]) in {"linear", "slerp", "knots_ties", "ct_knots", "hbsm", "iso_c", "ties", "dare_ties", "della"}
        if _sp.get("cfg_overrides"):
            _ov_chk = {**cfg, **_sp["cfg_overrides"], "MERGE_SWEEP_SPECS": []}
            validate_config(_ov_chk)


def build_config(name, overrides=None):
    if name not in EXPERIMENTS:
        raise KeyError(f"EXPERIMENT '{name}' không có trong EXPERIMENTS: {list(EXPERIMENTS)}")
    cfg = {**BASE_CFG, **EXPERIMENTS[name], **(overrides or {}), "EXPERIMENT": name}
    validate_config(cfg)
    return cfg


CFG = build_config(EXPERIMENT, OVERRIDES)
print("EXPERIMENT:", EXPERIMENT)
print(json.dumps(CFG, ensure_ascii=False, indent=2))
"""
    ),
    md("## 1. Nhận diện Phần cứng (`RTX PRO 6000` vs `4×L4` vs `T4`) & Nạp Môi trường Offline"),
    code(
        r"""
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


seed_everything(CFG["SEED"])
assert torch.cuda.is_available(), "Không tìm thấy GPU CUDA! Kiểm tra lại accelerator (NvidiaL4 / NvidiaRtxPro6000)."
N_CUDA = torch.cuda.device_count()
GPU_NAME = torch.cuda.get_device_name(0)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
BF16_OK = torch.cuda.is_bf16_supported()
DTYPE = torch.bfloat16 if BF16_OK else torch.float16
print(f"GPU: {GPU_NAME} | CUDA devices: {N_CUDA} | VRAM/GPU: {VRAM_GB:.1f} GB | dtype: {DTYPE}")

if CFG["AUTO_HARDWARE"]:
    if VRAM_GB >= 70.0:
        # RTX PRO 6000 Blackwell (~95 GB VRAM trên 1 GPU): giữ GRADIENT_CHECKPOINTING=True để an toàn cho cả 7B/14B/32B
        CFG["MICRO_TOKENS"] = min(max(CFG["MICRO_TOKENS"], 8192), 8192)
        CFG["TOKENS_PER_BATCH"] = max(CFG["TOKENS_PER_BATCH"], 16384)
        CFG["GEN_TOKENS_PER_BATCH"] = max(CFG["GEN_TOKENS_PER_BATCH"], 32768)
        CFG["GEN_MAX_BATCH"] = max(CFG["GEN_MAX_BATCH"], 48)
        CFG["SAMPLE_TOKENS_PER_BATCH"] = max(CFG["SAMPLE_TOKENS_PER_BATCH"], 24576)
        CFG["SCORER_BATCH_SIZE"] = max(CFG["SCORER_BATCH_SIZE"], 64)
        CFG["GRADIENT_CHECKPOINTING"] = True
    elif VRAM_GB >= 20.0:
        # NVIDIA L4 (~22.5-24 GB VRAM, thường là cụm 4xL4)
        CFG["MICRO_TOKENS"] = min(CFG["MICRO_TOKENS"], 4096)
        CFG["GEN_TOKENS_PER_BATCH"] = min(CFG["GEN_TOKENS_PER_BATCH"], 16384)
        CFG["GEN_MAX_BATCH"] = min(CFG["GEN_MAX_BATCH"], 16)
        CFG["SAMPLE_TOKENS_PER_BATCH"] = min(CFG["SAMPLE_TOKENS_PER_BATCH"], 10240)
    else:
        # Tesla T4 / P100 (16 GB VRAM)
        CFG["MICRO_TOKENS"] = min(CFG["MICRO_TOKENS"], 2048)
        CFG["GEN_TOKENS_PER_BATCH"] = min(CFG["GEN_TOKENS_PER_BATCH"], 8192)
        CFG["GEN_MAX_BATCH"] = min(CFG["GEN_MAX_BATCH"], 8)
        CFG["SAMPLE_TOKENS_PER_BATCH"] = min(CFG["SAMPLE_TOKENS_PER_BATCH"], 4096)
        CFG["GRADIENT_CHECKPOINTING"] = True
    print(
        f"Auto-Hardware tuned -> MICRO_TOKENS={CFG['MICRO_TOKENS']}, TOKENS_PER_BATCH={CFG['TOKENS_PER_BATCH']}, "
        f"GEN_TOKENS_PER_BATCH={CFG['GEN_TOKENS_PER_BATCH']}, GEN_MAX_BATCH={CFG['GEN_MAX_BATCH']}, "
        f"GRAD_CKPT={CFG['GRADIENT_CHECKPOINTING']}"
    )

# Gắn tài nguyên offline từ kernel `stage-blp27-scorers` (nếu có trong /kaggle/input)
SCORER_BUNDLE = None
if Path("/kaggle/input").exists():
    hits = sorted(p.parent for p in Path("/kaggle/input").rglob("READY.txt") if p.parent.name == "blp27-scorers")
    if hits:
        SCORER_BUNDLE = hits[0]
        pylib = SCORER_BUNDLE / "pylib"
        nltk_d = SCORER_BUNDLE / "nltk_data"
        models_d = SCORER_BUNDLE / "models"
        if pylib.exists() and str(pylib) not in sys.path:
            sys.path.insert(0, str(pylib))
        if nltk_d.exists():
            import nltk
            tmp_nltk = Path("/tmp/nltk_data")
            for zf_p in (nltk_d / "corpora").glob("*.zip"):
                target_d = tmp_nltk / "corpora" / zf_p.stem
                if not target_d.exists():
                    target_d.parent.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(zf_p) as _zf:
                        _zf.extractall(tmp_nltk / "corpora")
            for p_str in (str(tmp_nltk), str(nltk_d)):
                if p_str not in nltk.data.path:
                    nltk.data.path.insert(0, p_str)
        if models_d.exists():
            os.environ["BLP27_MODEL_DIR"] = str(models_d)
        print("Loaded offline scorer bundle:", SCORER_BUNDLE)
"""
    ),
    md("## 2. Nạp Dữ liệu BLP-2027 Task 2 & Kho Truy xuất BM25 / Gated RAG"),
    code(
        r"""
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_task_root():
    candidates = [Path("/kaggle/input"), Path.cwd() / "external" / "blp27_task2", Path.cwd()]
    for root in candidates:
        if not root.exists():
            continue
        if (root / "data" / "train" / "all.jsonl").exists():
            return root
        for p in root.rglob("all.jsonl"):
            if p.parent.name == "train" and (p.parents[1] / "dev" / "all.jsonl").exists():
                return p.parents[2]
    raise FileNotFoundError("Không tìm thấy data/train/all.jsonl! Hãy chạy `python tools/kaggle_run.py setup` trước.")


TASK_ROOT = find_task_root()
DATA_DIR = TASK_ROOT / "data"
if (TASK_ROOT / "format_checker").exists() and str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))


def read_jsonl_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


ASSAMESE_ONLY = {"\u09F0", "\u09F1"}
EXPECTED_SCRIPT = {"bn": "BENGALI", "as": "BENGALI", "hi": "DEVANAGARI", "en": "LATIN"}


def script_ok(text, lang):
    counts = defaultdict(int)
    for ch in str(text or ""):
        if ch.isalpha() or unicodedata.category(ch).startswith("M"):
            try:
                counts[unicodedata.name(ch).split()[0]] += 1
            except ValueError:
                pass
    dom = max(counts, key=counts.get) if counts else None
    if dom != EXPECTED_SCRIPT[lang]:
        return False
    if lang == "bn":
        return not any(ch in ASSAMESE_ONLY for ch in str(text or ""))
    return True


def unicode_word_tokens(text):
    '''Giữ nguyên dấu nguyên âm Indic (Unicode category M) gắn liền với chữ cái (category L/N).'''
    tokens, buf = [], []
    for ch in str(text).lower():
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M", "N"):
            buf.append(ch)
        elif buf:
            tokens.append("".join(buf))
            buf = []
    if buf:
        tokens.append("".join(buf))
    return tokens


train_all = read_jsonl_rows(DATA_DIR / "train" / "all.jsonl")
dev_all = read_jsonl_rows(DATA_DIR / "dev" / "all.jsonl")
dev_test_all = read_jsonl_rows(DATA_DIR / "dev_test" / "all.jsonl") if (DATA_DIR / "dev_test" / "all.jsonl").exists() else []

if CFG["CLEAN_TRAIN"]:
    cleaned_train = []
    dropped_cnt = 0
    for r in train_all:
        rr = dict(r)
        if rr["lang"] == "as":
            rr["question"] = rr["question"].replace("\u09b0", "\u09f0")
            rr["answer"] = rr["answer"].replace("\u09b0", "\u09f0")
        nw = len(unicode_word_tokens(rr["answer"]))
        is_names = rr.get("category") == "names"
        if not script_ok(rr["question"], rr["lang"]):
            dropped_cnt += 1
            continue
        if not script_ok(rr["answer"], rr["lang"]) and not is_names:
            dropped_cnt += 1
            continue
        if (nw <= 3 and not is_names) or nw > 110:
            dropped_cnt += 1
            continue
        cleaned_train.append(rr)
    print(f"CLEAN_TRAIN active: kept {len(cleaned_train)}/{len(train_all)} train rows (dropped {dropped_cnt} noisy/fragment/wrong-script rows)")
    train_pool_for_sft = cleaned_train
else:
    train_pool_for_sft = train_all

if CFG["RUN_MODE"] == "smoke":
    def _cap_per_lang(rows, k):
        out = []
        for lg in CFG["LANGS"]:
            out.extend([r for r in rows if r["lang"] == lg][:k])
        return out
    train_rows = _cap_per_lang(train_pool_for_sft, CFG["SMOKE_TRAIN_PER_LANG"])
    dev_rows = _cap_per_lang(dev_all, CFG["SMOKE_EVAL_PER_LANG"])
    dev_test_rows = _cap_per_lang(dev_test_all, CFG["SMOKE_EVAL_PER_LANG"]) if dev_test_all else []
else:
    train_rows = [r for r in train_pool_for_sft if r["lang"] in CFG["LANGS"]]
    dev_rows = [r for r in dev_all if r["lang"] in CFG["LANGS"]]
    dev_test_rows = [r for r in dev_test_all if r["lang"] in CFG["LANGS"]]

def resolve_synth_train_file(sub):
    p_direct = Path(sub)
    if p_direct.is_file():
        return p_direct
    shits = []
    if Path("/kaggle/input").exists():
        shits = sorted(
            (p for p in Path("/kaggle/input").rglob("*.jsonl") if sub in str(p)),
            key=lambda p: (len(p.parts), str(p)),
        )
    assert len(shits) >= 1, f"Cần ít nhất 1 file SYNTH_TRAIN_FILE khớp '{sub}', thấy: {shits}"
    return shits[0]


STRICT_BANGLA_LEX_BANS = frozenset(
    {
        "ছিল", "ছিলেন", "হলো", "হচ্ছে", "ৰয়েছে", "রয়েছে",
        "কৰেছে", "করেছে", "কৰেছেন", "করেছেন", "কৰেন", "করেন", "কৰতে", "করতে", "কৰেছিল", "করেছিল",
        "হয়েছে", "হয়েছিল", "থেকে", "গুলো", "গুলি", "হিসেবে", "অনুযায়ী", "জন্য", "দেওয়া", "নেওয়া",
        "একটি", "এটি", "এবং", "বলতে", "কাকে", "সবচেয়ে",
    }
)
_STRICT_BANGLA_LEX_BANS_CANON = frozenset(
    unicodedata.normalize("NFC", w).replace("\u09af\u09bc", "\u09df") for w in STRICT_BANGLA_LEX_BANS
)


def _canon_bn_as_lex(text):
    return unicodedata.normalize("NFC", str(text or "")).replace("\u09af\u09bc", "\u09df")


def clean_synth_rows(raw_srows, langs, strict_bn_bans=None):
    if strict_bn_bans is None:
        strict_bn_bans = bool(CFG.get("STRICT_BANGLA_BANS", True))
    cleaned = []
    for r in raw_srows:
        lg = r.get("lang")
        if lg not in langs:
            continue
        rr = dict(r)
        q_s = str(rr.get("question") or "").strip()
        a_s = str(rr.get("answer") or "").strip()
        if lg == "as":
            q_s = q_s.replace("\u09b0", "\u09f0").replace("শুৰু", "আৰম্ভ")
            a_s = a_s.replace("\u09b0", "\u09f0").replace("শুৰু", "আৰম্ভ")
            a_s = re.sub(r"(\S+(?:\s+\S+){0,3})\s*\(\1\)", r"\1", a_s)
            if strict_bn_bans:
                joined_canon = _canon_bn_as_lex(f"{q_s} {a_s}")
                tok_set = set(unicode_word_tokens(joined_canon))
                if (tok_set & _STRICT_BANGLA_LEX_BANS_CANON) or any(sfx in joined_canon for sfx in ("গুলো", "গুলি")):
                    continue
        if not (q_s and a_s and script_ok(q_s, lg) and script_ok(a_s, lg)):
            continue
        rr["question"], rr["answer"] = q_s, a_s
        cleaned.append(rr)
    return cleaned


if CFG["TRAIN"] and CFG["SUBTASK"] == "2B" and CFG["RUN_MODE"] == "full" and (CFG["UNIMAX_MIX"] or CFG["SLICE_WEIGHTS"]):
    default_unimax = {
        "as_in": 3.50,
        "hi_in": 1.35,
        "bn_in": 1.10,
        "bn_bd": 0.95,
        "en_bd": 1.15,
        "en_qa": 1.00,
    }
    weights_map = {**(default_unimax if CFG["UNIMAX_MIX"] else {}), **(CFG["SLICE_WEIGHTS"] or {})}
    by_slice = defaultdict(list)
    for r in train_rows:
        by_slice[f"{r['lang']}_{r['region']}"].append(r)
    rng_mix = random.Random(CFG["SEED"] + 2027)
    mixed_rows = []
    for sk, grp in sorted(by_slice.items()):
        mult = float(weights_map.get(sk, 1.0))
        target_n = max(1, int(round(len(grp) * mult)))
        q, rem = divmod(target_n, len(grp))
        for rep_i in range(q):
            for item in grp:
                cp = dict(item)
                cp["_rep"] = rep_i
                mixed_rows.append(cp)
        for item in rng_mix.sample(grp, rem):
            cp = dict(item)
            cp["_rep"] = q
            mixed_rows.append(cp)
        print(f"UniMax-2B slice={sk}: {len(grp)} x {mult:.2f} -> {target_n}")
    train_rows = mixed_rows
elif CFG["TRAIN"] and CFG["SUBTASK"] == "2B" and CFG["LANG_TEMP_ALPHA"] < 1.0:
    by_slice = defaultdict(list)
    for r in train_rows:
        by_slice[(r["lang"], r["region"])].append(r)
    max_n = max(len(v) for v in by_slice.values())
    rng_mix = random.Random(CFG["SEED"] + 2027)
    mixed_rows = []
    for k, grp in sorted(by_slice.items()):
        target_n = int(round(max_n * ((len(grp) / max_n) ** CFG["LANG_TEMP_ALPHA"])))
        target_n = max(len(grp), target_n)
        q, rem = divmod(target_n, len(grp))
        mixed_rows.extend(grp * q + rng_mix.sample(grp, rem))
        print(f"TempMix alpha={CFG['LANG_TEMP_ALPHA']} slice={k}: {len(grp)} -> {target_n} (x{target_n/len(grp):.2f})")
    train_rows = mixed_rows
elif CFG["TRAIN"] and CFG["SUBTASK"] == "2B" and CFG["AS_UPSAMPLE"] > 1 and "as" in CFG["LANGS"]:
    as_rows = [r for r in train_rows if r["lang"] == "as"]
    train_rows = train_rows + as_rows * (CFG["AS_UPSAMPLE"] - 1)
    print(f"Assamese upsampled x{CFG['AS_UPSAMPLE']}: +{len(as_rows)*(CFG['AS_UPSAMPLE']-1)} rows -> total train={len(train_rows)}")

if CFG["TRAIN"] and CFG["SUBTASK"] == "2B" and CFG["SYNTH_TRAIN_FILE"]:
    spath = resolve_synth_train_file(CFG["SYNTH_TRAIN_FILE"])
    srows = clean_synth_rows(read_jsonl_rows(spath), CFG["LANGS"])
    if CFG["RUN_MODE"] == "smoke":
        srows = srows[:8]
    train_rows = list(train_rows) + srows
    print(f"[{CFG['RUN_MODE'].upper()}] Added {len(srows)} verified synthetic bridge QA pairs from {spath}")

print(f"TASK_ROOT: {TASK_ROOT} | train={len(train_rows)} | dev={len(dev_rows)} | dev_test={len(dev_test_rows)}")


class PureBM25:
    '''Inverted-index BM25Okapi: bit-identical với bản quét tuần tự nhưng nhanh hơn ~40 lần trên 56K câu.'''

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.doc_len = [len(d) for d in docs]
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 1.0
        dl_norm = [k1 * (1.0 - b + b * dl / max(1e-6, self.avgdl)) for dl in self.doc_len]
        df = Counter()
        postings = defaultdict(list)
        for i, d in enumerate(docs):
            tf = Counter(d)
            for term, f in tf.items():
                df[term] += 1
                postings[term].append((i, f))
        self.idf = {term: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
        self.weighted_postings = {
            term: [(doc_i, self.idf[term] * (f * (k1 + 1.0)) / (f + dl_norm[doc_i])) for doc_i, f in plist]
            for term, plist in postings.items()
        }

    def scores(self, query_tokens):
        out = [0.0] * self.n
        for t in query_tokens:
            plist = self.weighted_postings.get(t)
            if plist:
                for doc_i, w in plist:
                    out[doc_i] += w
        return out


def unicode_char_ngrams(text, ns=(3, 4, 5)):
    '''Tách char 3-5-gram có dấu biên từ <word> để bắt gốc từ chắp dính Indic (-ত/-ৰ/-সমূহ, -দের/-গুলোতে) trong BM25 RRF.'''
    if isinstance(ns, int):
        ns = (ns,)
    grams = []
    for w in unicode_word_tokens(text):
        pw = f"<{w}>"
        L = len(pw)
        for n in ns:
            if L <= n:
                if n == ns[0]:
                    grams.append(pw)
            else:
                for i in range(L - n + 1):
                    grams.append(pw[i : i + n])
    return grams


class RegionalExemplarBank:
    '''Truy xuất ví dụ mẫu cùng (lang, region) từ toàn bộ train_all; luôn loại trừ chính id câu hỏi hiện tại.'''

    def __init__(self, pool_rows, category_boost=1.25, filter_quality=False, min_bm25=0.0, fix_as_ortho=False, hybrid_rrf=False):
        self.category_boost = category_boost
        self.min_bm25 = float(min_bm25)
        self.hybrid_rrf = bool(hybrid_rrf)
        self.by_key = defaultdict(list)
        self.by_lang = defaultdict(list)
        kept = 0
        for r in pool_rows:
            rr = dict(r)
            if fix_as_ortho and rr["lang"] == "as":
                rr["question"] = rr["question"].replace("\u09b0", "\u09f0")
                rr["answer"] = rr["answer"].replace("\u09b0", "\u09f0")
            if filter_quality:
                ans = rr["answer"].strip()
                nw = len(unicode_word_tokens(ans))
                lo_w, hi_w = (8, 55) if (rr["lang"], rr["region"]) == ("bn", "in") else (10, 65)
                if not script_ok(ans, rr["lang"]) or nw < lo_w or nw > hi_w or len(ans) > 330 or ans.count("\n") > 2:
                    continue
            self.by_key[(rr["lang"], rr["region"])].append(rr)
            self.by_lang[rr["lang"]].append(rr)
            kept += 1
        if filter_quality:
            print(f"FILTER_EXEMPLARS active: kept {kept}/{len(pool_rows)} clean middle-length exemplars")
        self.idx_key = {k: PureBM25([unicode_word_tokens(x["question"]) for x in v]) for k, v in self.by_key.items()}
        self.idx_lang = {k: PureBM25([unicode_word_tokens(x["question"]) for x in v]) for k, v in self.by_lang.items()}
        self.char_idx_key = None
        self.char_idx_lang = None
        if self.hybrid_rrf:
            self._ensure_char_indices()

    def _ensure_char_indices(self):
        if self.char_idx_key is None:
            self.char_idx_key = {k: PureBM25([unicode_char_ngrams(x["question"]) for x in v]) for k, v in self.by_key.items()}
            self.char_idx_lang = {k: PureBM25([unicode_char_ngrams(x["question"]) for x in v]) for k, v in self.by_lang.items()}

    def retrieve(self, row, top_k, skip_rank=0, is_train=False, return_scores=False, use_hybrid_rrf=None):
        if top_k <= 0:
            return []
        key = (row["lang"], row["region"])
        use_key = key in self.idx_key
        items = self.by_key[key] if use_key else self.by_lang[row["lang"]]
        bm25 = self.idx_key[key] if use_key else self.idx_lang[row["lang"]]
        q_txt = row["question"].replace("\u09b0", "\u09f0") if (CFG.get("AS_ORTHO_FIX") and row["lang"] == "as") else row["question"]
        q_toks = unicode_word_tokens(q_txt)
        raw_scores = bm25.scores(q_toks)
        cat = row.get("category")
        min_thr = (0.9 * self.min_bm25) if row["lang"] == "as" else self.min_bm25
        rrf_active = self.hybrid_rrf if use_hybrid_rrf is None else bool(use_hybrid_rrf)
        if not rrf_active:
            ranked = sorted(
                range(len(items)),
                key=lambda i: raw_scores[i] * (self.category_boost if cat and items[i].get("category") == cat else 1.0),
                reverse=True,
            )
            out, skipped = [], 0
            for i in ranked:
                cand = items[i]
                if cand["id"] == row["id"]:
                    continue
                if min_thr > 0.0 and raw_scores[i] < min_thr:
                    break
                if skipped < skip_rank:
                    skipped += 1
                    continue
                out.append((cand, float(raw_scores[i])) if return_scores else cand)
                if len(out) >= top_k:
                    break
            return out

        self._ensure_char_indices()
        c_bm25 = self.char_idx_key[key] if use_key else self.char_idx_lang[row["lang"]]
        char_scores = c_bm25.scores(unicode_char_ngrams(q_txt))
        w_order = sorted(range(len(items)), key=raw_scores.__getitem__, reverse=True)
        c_order = sorted(range(len(items)), key=char_scores.__getitem__, reverse=True)
        pool_cap = min(len(items), max(128, (top_k + skip_rank + 4) * 32))
        rrf_map = defaultdict(float)
        w_floor = max(1e-6, min_thr)
        for rk, doc_i in enumerate(w_order[:pool_cap], start=1):
            if raw_scores[doc_i] >= w_floor:
                rrf_map[doc_i] += 1.0 / (60.0 + rk)
        for rk, doc_i in enumerate(c_order[:pool_cap], start=1):
            if (0.26 * char_scores[doc_i]) >= w_floor:
                rrf_map[doc_i] += 1.0 / (60.0 + rk)
        cand_pool = list(rrf_map.keys()) if rrf_map else list(w_order[: max(top_k + skip_rank + 4, 16)])
        ranked = sorted(
            cand_pool,
            key=lambda i: rrf_map.get(i, 0.0) * (self.category_boost if cat and items[i].get("category") == cat else 1.0),
            reverse=True,
        )
        out, skipped = [], 0
        for i in ranked:
            cand = items[i]
            if cand["id"] == row["id"]:
                continue
            eff_sc = max(float(raw_scores[i]), 0.26 * float(char_scores[i]))
            if min_thr > 0.0 and eff_sc < min_thr:
                continue
            if skipped < skip_rank:
                skipped += 1
                continue
            out.append((cand, eff_sc) if return_scores else cand)
            if len(out) >= top_k:
                break
        return out


EXEMPLAR_BANK = (
    RegionalExemplarBank(
        train_all,
        category_boost=CFG["CATEGORY_BOOST"],
        filter_quality=CFG["FILTER_EXEMPLARS"],
        min_bm25=CFG["EXEMPLAR_MIN_BM25"],
        fix_as_ortho=CFG["AS_ORTHO_FIX"],
        hybrid_rrf=CFG.get("EXEMPLAR_HYBRID_RRF", False),
    )
    if CFG["EXEMPLAR_K"] > 0
    else None
)

# --- Optional Gated External RAG Bank (supports both per-id map & on-the-fly static corpus BM25) ---
RAG_MAP = {}
WIKI_RAG_BANK = None


class StaticCorpusBM25:
    '''Truy xuất BM25 trực tiếp trên kho đoạn văn tĩnh (vd. Wikipedia 4 ngôn ngữ) hoàn toàn không rò rỉ dev/dev_test.'''

    def __init__(self, docs):
        self.by_lang = defaultdict(list)
        for d in docs:
            lg = d.get("lang")
            txt = str(d.get("text") or "").strip()
            if lg in VALID_LANGS and txt:
                if lg == "as":
                    txt = txt.replace("\u09b0", "\u09f0")
                self.by_lang[lg].append({"title": str(d.get("title") or ""), "text": txt})
        self.idx = {
            lg: PureBM25([unicode_word_tokens((x["title"] + " ") * 3 + x["text"]) for x in items])
            for lg, items in self.by_lang.items()
        }

    def retrieve(self, row, top_k, min_score):
        lg = row["lang"]
        if top_k <= 0 or lg not in self.idx:
            return []
        q_txt = row["question"].replace("\u09b0", "\u09f0") if lg == "as" else row["question"]
        sc = self.idx[lg].scores(unicode_word_tokens(q_txt))
        thr = (12.0 * float(min_score)) if float(min_score) <= 1.5 else float(min_score)
        if lg == "as":
            thr *= 0.85
        ranked = sorted(range(len(sc)), key=sc.__getitem__, reverse=True)
        out = []
        for i in ranked[: max(top_k * 2, 4)]:
            if sc[i] < thr:
                break
            out.append(self.by_lang[lg][i]["text"])
            if len(out) >= top_k:
                break
        return out


if CFG["RAG_PASSAGES_FILE"]:
    rag_hits = sorted(p for p in Path("/kaggle/input").rglob("*.jsonl") if CFG["RAG_PASSAGES_FILE"] in str(p))
    assert len(rag_hits) == 1, f"Cần đúng 1 file RAG khớp '{CFG['RAG_PASSAGES_FILE']}', thấy: {rag_hits}"
    _rag_rows = read_jsonl_rows(rag_hits[0])
    if _rag_rows and "passages" in _rag_rows[0]:
        for rec in _rag_rows:
            RAG_MAP[rec["id"]] = rec.get("passages") or []
        print(f"Loaded Gated RAG id-map ({len(RAG_MAP)} entries) from {rag_hits[0]}")
    else:
        t_rag0 = time.time()
        WIKI_RAG_BANK = StaticCorpusBM25(_rag_rows)
        print(
            f"Indexed StaticCorpusBM25 ({len(_rag_rows)} passages: "
            f"{ {k: len(v) for k, v in WIKI_RAG_BANK.by_lang.items()} }) in {time.time()-t_rag0:.2f}s"
        )
    del _rag_rows
"""
    ),
    md("## 3. Thiết kế Geo-Cultural Prompt & Guardrails Hậu xử lý"),
    code(
        r"""
LANGUAGE_NAMES = {"bn": "Bangla", "en": "English", "as": "Assamese", "hi": "Hindi"}
REGION_PERSONA = {
    ("bn", "bd"): "Bangla for Dhaka, Bangladesh (use Bangladeshi conventions, BDT, local institutions such as NID/DIP/BRTA)",
    ("bn", "in"): "Bangla for Kolkata, West Bengal, India (use Indian/West Bengal conventions, INR, Aadhaar/Passport Seva)",
    ("en", "bd"): "English for Dhaka, Bangladesh (localized to Bangladeshi everyday life, laws, and institutions)",
    ("en", "qa"): "English for Doha, Qatar (localized to Qatari laws, QAR, MOI/Metrash2/Hukoomi, Gulf context)",
    ("as", "in"): "Assamese for Assam, India (strictly use Assamese orthography including ৰ and ৱ, never Bangla ৰ->র substitution)",
    ("hi", "in"): "Hindi for Delhi, India (natural everyday Delhi Devanagari register, INR, Purna Viram ।)",
}
NON_EMPTY_FALLBACK = {
    "bn": "এই বিষয়ে নির্দিষ্ট তথ্য পাওয়া যায়নি।",
    "en": "Specific information on this topic is not available.",
    "as": "এই বিষয়ত নিৰ্দিষ্ট তথ্য উপলব্ধ নহয়।",
    "hi": "इस विषय पर सटीक जानकारी उपलब्ध नहीं है।",
}


def select_gated_passages(row, cfg):
    if cfg["RAG_CATEGORIES"] and row.get("category") not in cfg["RAG_CATEGORIES"]:
        return []
    if WIKI_RAG_BANK is not None:
        return WIKI_RAG_BANK.retrieve(row, cfg["RAG_TOP_K"], cfg["RAG_MIN_SCORE"])
    if not RAG_MAP:
        return []
    cands = RAG_MAP.get(row["id"], [])
    kept = [
        c["text"].strip()
        for c in cands
        if isinstance(c, dict) and float(c.get("score", 1.0)) >= cfg["RAG_MIN_SCORE"] and str(c.get("text", "")).strip()
    ]
    return kept[: cfg["RAG_TOP_K"]]


SLICE_BUDGET_GUIDE = {
    ("bn", "bd"): "Write 2 to 3 complete encyclopedic sentences (about 24 to 40 words, strictly under 300 characters), using Bengali digits (০-৯) where natural and ending sentences with দাড়ি (।).",
    ("bn", "in"): "Write 1 to 2 tight, complete encyclopedic sentences (about 18 to 32 words, strictly under 280 characters) in West Bengal Bangla, ending sentences with দাড়ি (।).",
    ("en", "bd"): "Write 2 to 3 complete, informative sentences (about 32 to 48 words, strictly under 300 characters) in clear Bangladeshi local English, ending with periods (.).",
    ("en", "qa"): "Write 2 to 3 complete, informative sentences (about 32 to 48 words, strictly under 300 characters) localized to Doha/Qatar rules and institutions, ending with periods (.).",
    ("as", "in"): "Write 2 complete, informative sentences (about 24 to 38 words, strictly under 290 characters) in pure Assamese orthography (ৰ, ৱ, and Assamese digits ০-৯), ending with দাড়ি (।).",
    ("hi", "in"): "Write 2 to 3 complete, informative sentences (about 30 to 48 words, strictly under 300 characters) in natural Delhi Hindi Devanagari using standard digits (0-9) and ending sentences with पूर्ण विराम (।).",
}
_AS_DIGIT_TRANS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
_FACTOID_CUES = {
    "en": ("who is ", "who was ", "when was ", "when is ", "which year", "how many ", "what is the capital", "what is the name"),
    "hi": ("कौन है", "कौन था", "कौन थे", "कौन हैं", "कब हुआ", "कितने ", "कितनी ", "नाम क्या है", "राजधानी क्या"),
    "bn": ("কে ছিলেন", "কে?", "কত সালে", "কবে ", "কয়টি", "কতটি", "নাম কি", "রাজধানী কি"),
    "as": ("কোন আছিল", "কোন?", "কিমান চনত", "কেইটা", "নাম কি", "ৰাজধানী কি"),
}


def _is_narrow_factoid(q_clean, lang_or_cat="", cat=None):
    if cat is None:
        cat = lang_or_cat
        lang = None
    else:
        lang = lang_or_cat
    if cat == "names":
        return True
    q_str = str(q_clean or "")
    q_low = q_str.lower()
    if len(unicode_word_tokens(q_str)) <= 9:
        if lang in _FACTOID_CUES:
            q_chk = q_low.replace("\u09b0", "\u09f0") if lang == "as" else q_low
            return any(cue in q_chk for cue in _FACTOID_CUES[lang])
        q_as_norm = q_low.replace("\u09b0", "\u09f0")
        return any(cue in q_low or cue in q_as_norm for cues in _FACTOID_CUES.values() for cue in cues)
    return False


def build_messages(row, cfg, is_train=False):
    lang, region, cat = row["lang"], row["region"], row["category"]
    lname = LANGUAGE_NAMES[lang]
    q_clean = row["question"].strip()
    if cfg.get("AS_ORTHO_FIX") and lang == "as":
        q_clean = q_clean.replace("\u09b0", "\u09f0")

    if cfg["PROMPT_MODE"] == "minimal":
        sys_msg = (
            "You are a helpful assistant with deep knowledge of South Asian and Middle Eastern culture. "
            "Answer the user's question concisely and accurately, in the same language as the question."
        )
        usr_msg = f"[{lname}] {q_clean}"
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}]

    persona = REGION_PERSONA.get((lang, region), f"{lname} (region: {region})")
    if cfg["PROMPT_MODE"] == "slice_calibrated":
        if cfg.get("ADAPTIVE_BUDGET", False) and (lang, region) == ("bn", "in"):
            guide = "Write 1 to 2 tight, complete encyclopedic sentences (about 14 to 24 words, strictly under 215 characters) in West Bengal Bangla, ending sentences with দাড়ি (।)."
        else:
            guide = SLICE_BUDGET_GUIDE.get((lang, region), "Write 2 to 3 complete plain-text sentences (under 300 characters).")
        if cfg.get("ADAPTIVE_BUDGET", False) and _is_narrow_factoid(q_clean, lang, cat):
            guide += (
                " Because this asks for a specific name, number, or date, answer directly in 1 complete, natural sentence "
                "(about 10 to 20 words; never a bare 1-word fragment, and avoid extra background sentences)."
            )
        elif cat == "names":
            guide += " Because the topic is 'names', keep it focused (about 15 to 28 words)."
        sys_msg = (
            f"You are an authoritative native local speaker answering in {persona}. Topic: {cat}. "
            f"{guide} Always open Sentence 1 by restating the question's core subject/entity in natural native prose "
            "(never output a bare word or bare number alone), include accurate local institutions/customs, use inline commas "
            "instead of bullet lists, and NEVER use Markdown (**bold**, headings) or conversational filler."
        )
    elif cfg["PROMPT_MODE"] == "native_complete":
        sys_msg = (
            f"You are a knowledgeable native local speaker answering in {persona}. Topic: {cat}. "
            "Provide a natural, complete, well-grounded plain-text paragraph (typically 2 to 3 full sentences) in the exact "
            "same language and script as the question. Naturally anchor your opening sentence to the specific topic/entity asked, "
            "give accurate local details (institutions, customs, practical steps), and avoid Markdown (**bold**, bullets, headings) or generic filler."
        )
    else:
        sys_msg = (
            f"You are a knowledgeable native local expert answering in {persona}. Topic: {cat}. "
            "Write a direct, factual, concise plain-text answer (typically 1 to 3 sentences) in the exact same "
            "language and script as the question. Do NOT use Markdown (**bold**, bullet lists, headings) or filler intros."
        )
    parts = []
    if EXEMPLAR_BANK is not None and cfg["EXEMPLAR_K"] > 0:
        eff_k = cfg["EXEMPLAR_K"]
        skip_r = int(row.get("_rep", 0)) if is_train else 0
        if is_train and cfg.get("EXEMPLAR_DROPOUT", 0.0) > 0.0:
            rng_ex = random.Random(hash((cfg["SEED"], row["id"], skip_r)) & 0xFFFFFFFF)
            if rng_ex.random() < cfg["EXEMPLAR_DROPOUT"]:
                eff_k = 0
            elif skip_r > 0 and eff_k > 1:
                eff_k = max(1, eff_k - (skip_r % 2))
        tag_mode = bool(cfg.get("TAG_EXEMPLAR_MATCH", False))
        rrf_kw = {"use_hybrid_rrf": True} if cfg.get("EXEMPLAR_HYBRID_RRF", False) else {}
        exs = EXEMPLAR_BANK.retrieve(row, eff_k, skip_rank=(skip_r if is_train else 0), is_train=is_train, return_scores=tag_mode, **rrf_kw)
        if exs and (not is_train) and cfg.get("EXEMPLAR_SWAP", False) and len(exs) >= 2:
            exs = [exs[1], exs[0]] + list(exs[2:])
        if exs:
            if tag_mode:
                q_set_cur = set(unicode_word_tokens(q_clean))
                hi_thr = 10.5 if lang == "as" else 14.5
                ex_blocks = []
                for i, (e, raw_sc) in enumerate(exs):
                    q_set_ex = set(unicode_word_tokens(e["question"]))
                    q_jacc = len(q_set_cur & q_set_ex) / max(1, len(q_set_cur | q_set_ex))
                    m_tag = "[HIGH MATCH]" if (raw_sc >= hi_thr or q_jacc >= 0.42) else "[STYLE-ONLY — different topic]"
                    ex_blocks.append(f"Example {i+1} {m_tag}:\nQ: {e['question'].strip()}\nA: {e['answer'].strip()}")
                hdr = (
                    "Similar local Q&A examples ([HIGH MATCH] = closely related topic, reuse relevant verified local facts; "
                    "[STYLE-ONLY — different topic] = mimic regional tone/length ONLY, ignore its topic):\n"
                )
                parts.append(hdr + "\n\n".join(ex_blocks))
            else:
                ex_txt = "\n\n".join(f"Example {i+1}:\nQ: {e['question'].strip()}\nA: {e['answer'].strip()}" for i, e in enumerate(exs))
                parts.append("Similar local Q&A examples:\n" + ex_txt)

    passages = select_gated_passages(row, cfg)
    if passages:
        parts.append("Verified reference notes (use only if directly relevant):\n" + "\n".join(f"[{i+1}] {p}" for i, p in enumerate(passages)))

    parts.append(f"Language: {lname} | Region: {region} | Category: {cat}\nQuestion: {q_clean}")
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": "\n\n".join(parts)}]


_BN_NORM = None
try:
    import emoji as _em_mod
    if not hasattr(_em_mod, "get_emoji_regexp"):
        import regex as _rx_mod
        _em_mod.get_emoji_regexp = lambda: _rx_mod.compile(
            "|".join(_rx_mod.escape(k) for k in sorted(getattr(_em_mod, "EMOJI_DATA", {}), key=len, reverse=True)) or r"(?!x)x"
        )
    from normalizer import normalize as _bn_norm_fn
    _BN_NORM = _bn_norm_fn
    print("Bangla csebuetnlp normalizer active: True")
except Exception as _bn_err:
    print("WARNING: Bangla csebuetnlp normalizer unavailable:", _bn_err)
    _BN_NORM = None

_PREFIX_PATS = [
    re.compile(r"^\s*(?:sure|certainly|of course|here(?:'s| is)(?: the)? answer)[:!,.\-\s]+", re.I),
    re.compile(r"^\s*(?:(?:answer|উত্তর|উত্তৰ|उत्तर)\s*[:\-–—]|a\s*:)\s*", re.I),
    re.compile(r"^\s*(?:নিশ্চয়ই|অবশ্যই|নিশ্চয়|जी हाँ|हाँ)\s*[,!।:\-]\s*"),
]


def _rep3(txt):
    ws = unicode_word_tokens(txt)
    if len(ws) < 4:
        return 0.0
    ng = [tuple(ws[i : i + 3]) for i in range(len(ws) - 2)]
    return 1.0 - (len(set(ng)) / max(1, len(ng)))


def _dedup_word_spans(text):
    '''Khử lặp chuỗi từ liên tiếp không cần dấu câu (3x cho p=2..3 từ, 2x cho p=4..36 từ), giữ nguyên dấu câu gốc.'''
    for _ in range(4):
        spans, buf_chars, st_idx = [], [], -1
        for idx_c, ch in enumerate(text):
            if unicodedata.category(ch)[0] in ("L", "M", "N"):
                if st_idx < 0:
                    st_idx = idx_c
                buf_chars.append(ch.lower())
            elif st_idx >= 0:
                spans.append(("".join(buf_chars), st_idx, idx_c))
                buf_chars, st_idx = [], -1
        if st_idx >= 0:
            spans.append(("".join(buf_chars), st_idx, len(text)))
        W = len(spans)
        if W < 6:
            break
        toks = [s[0] for s in spans]
        changed = False
        for i in range(W):
            max_p = min(36, (W - i) // 2)
            for p in range(max_p, 1, -1):
                need_reps = 3 if p <= 3 else 2
                if i + need_reps * p > W:
                    continue
                base_seq = toks[i : i + p]
                reps = 1
                while i + (reps + 1) * p <= W and toks[i + reps * p : i + (reps + 1) * p] == base_seq:
                    sep_slice = text[spans[i + reps * p - 1][2] : spans[i + reps * p][1]]
                    if "\n\n" in sep_slice:
                        break
                    reps += 1
                if reps >= need_reps:
                    cut_from = spans[i + p - 1][2]
                    cut_to = spans[i + reps * p - 1][2]
                    text = text[:cut_from] + text[cut_to:]
                    changed = True
                    break
            if changed:
                break
        if not changed:
            break
    return text


def clean_answer(text, lang, row=None, cfg=None):
    _cfg = CFG if cfg is None else cfg
    out = str(text or "").replace("\ufffd", "").strip()
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
    out = re.sub(r"^.*?</think>", "", out, flags=re.S).strip()
    out = re.sub(r"<\|channel>thought.*?<channel\|>", "", out, flags=re.S).strip()
    out = re.sub(r"^.*?<channel\|>", "", out, flags=re.S).strip()
    out = re.sub(r"[\u200b\ufeff`]+", "", out)
    out = re.sub(r"^\s*#{1,6}\s+", "", out, flags=re.M)
    out = re.sub(r"\*\*(.*?)\*\*", r"\1", out)
    out = re.sub(r"^\s*[\*\-•]\s+", "", out, flags=re.M)
    for pat in _PREFIX_PATS:
        out = pat.sub("", out)
    if row and row.get("question"):
        q_lit = str(row["question"]).strip()
        if lang == "as" and _cfg.get("AS_ORTHO_FIX"):
            q_lit = q_lit.replace("\u09b0", "\u09f0")
        if q_lit and q_lit.endswith(("?", "؟")) and out.startswith(q_lit) and len(out) > len(q_lit) + 8:
            out = out[len(q_lit) :].lstrip(" :-\t\n।?!")
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    # Khử lặp cụm mệnh đề có dấu câu (A, A, A -> A) & chuỗi từ liên tiếp không dấu câu
    out = re.sub(r"([^,।.!?\n]{12,}[,।.!?]\s*)\1+", r"\1", out).strip()
    out = _dedup_word_spans(out).strip()
    if lang == "bn":
        # Chặn rò rỉ chữ Assamese (ৰ, ৱ) sang Bangla để đạt 100% Script Fidelity của BTC
        out = out.replace("\u09f0", "\u09b0").replace("\u09f1", "\u09ac")
        if _BN_NORM is not None and out:
            out = _BN_NORM(out)
    elif lang == "as":
        out = unicodedata.normalize("NFC", out)
        if _cfg.get("AS_ORTHO_FIX"):
            # Sửa rò rỉ chữ Bangla র (\u09b0) -> Assamese ৰ (\u09f0); giữ nguyên ব hợp lệ của Assamese
            out = out.replace("\u09b0", "\u09f0")
            if "http" not in out.lower() and "www." not in out.lower():
                out = out.translate(_AS_DIGIT_TRANS)
    elif lang == "hi":
        out = unicodedata.normalize("NFC", out)

    out = out.strip()
    # Nếu câu trả lời dài bị cắt lửng giữa chừng (không kết thúc bằng dấu câu trọn vẹn), lùi về câu hoàn chỉnh cuối cùng nếu đủ >= 13 từ
    if out and out[-1] not in "।.?!\"'”’)" and len(unicode_word_tokens(out)) >= 16:
        best_cut = -1
        if lang in ("bn", "as", "hi"):
            for m_end in re.finditer(r"[।?!]", out):
                best_cut = m_end.end()
        else:
            for m_end in re.finditer(r"(?<=[a-zA-Z0-9\)\"'])[\.\?!](?=\s|$)", out):
                best_cut = m_end.end()
        if best_cut > 0:
            cand_prefix = out[:best_cut].strip()
            if len(unicode_word_tokens(cand_prefix)) >= 13:
                out = cand_prefix

    out = out.strip()
    if not out:
        return NON_EMPTY_FALLBACK[lang]

    if _cfg.get("SCRIPT_GUARD") and not script_ok(out, lang):
        # Nếu đáp án chỉ gồm chữ số ("2010") hoặc tên viết tắt Latin trên câu hỏi Indic -> bọc khung chủ đề bản địa
        q_stem = str((row or {}).get("question") or "").strip().rstrip("?।.! ")
        if lang == "bn":
            q_stem = q_stem.replace("\u09f0", "\u09b0").replace("\u09f1", "\u09ac")
            out = f"{q_stem} হলো {out}।" if q_stem and script_ok(q_stem, "bn") else f"সঠিক উত্তর হলো {out}।"
            if _BN_NORM is not None:
                out = _BN_NORM(out)
        elif lang == "as":
            q_stem = q_stem.replace("\u09b0", "\u09f0")
            out = f"{q_stem} হ'ল {out}।" if q_stem and script_ok(q_stem, "as") else f"ইয়াৰ উত্তৰ হ'ল {out}।"
        elif lang == "hi":
            out = f"{q_stem} का उत्तर {out} है।" if q_stem and script_ok(q_stem, "hi") else f"इसका सही उत्तर {out} है।"
    return out
"""
    ),
    md("## 4. Nạp Base LLM & Khởi tạo Pure-PyTorch LoRA / Weight Soup"),
    code(
        r"""
from transformers import AutoModelForCausalLM, AutoTokenizer


def _assemble_multipart_llm_if_needed(cand_dir, hint, search_root):
    idx_file = Path(cand_dir) / "model.safetensors.index.json"
    if not idx_file.is_file():
        return str(cand_dir)
    try:
        needed = set((json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map") or {}).values())
    except Exception:
        return str(cand_dir)
    if not needed or all((Path(cand_dir) / s).exists() for s in needed):
        return str(cand_dir)
    part_dirs = [Path(cand_dir)]
    for p in sorted(Path(search_root).rglob("*")):
        if p.is_dir() and p != Path(cand_dir) and "blp27-scorers" not in str(p) and hint in str(p).lower():
            if any(p.glob("*.safetensors")) or any(p.glob("*.json")):
                part_dirs.append(p)
    import tempfile as _tempfile
    slug = re.sub(r"[^a-z0-9]+", "_", hint).strip("_") or "llm"
    merged_dir = Path(_tempfile.gettempdir()) / f"llm_merged_{slug}"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    for d in part_dirs:
        for f in sorted(d.iterdir()):
            if f.is_file():
                dst = merged_dir / f.name
                if not dst.exists():
                    try:
                        os.symlink(f, dst)
                    except OSError:
                        shutil.copy2(f, dst)
    missing = sorted(s for s in needed if not (merged_dir / s).exists())
    assert not missing, f"Multi-part offline LLM '{hint}' thiếu shard safetensors: {missing} (scanned={part_dirs})"
    print(f"Assembled multi-part offline LLM ({len(needed)} shards from {len(part_dirs)} dirs) at {merged_dir}")
    return str(merged_dir)


def resolve_llm_path(cfg):
    if cfg["MODEL_PATH"] and Path(cfg["MODEL_PATH"]).exists():
        return cfg["MODEL_PATH"]
    hint = (cfg["MODEL_HINT"] or cfg["MODEL_NAME"].split("/")[-1]).lower()
    root = Path("/kaggle/input")
    if root.exists():
        hits = sorted(
            {
                p.parent
                for p in root.rglob("config.json")
                if "blp27-scorers" not in str(p)
                and hint in str(p.parent).lower()
                and (any(p.parent.glob("*.safetensors")) or any(p.parent.glob("*.bin")))
            }
        )
        if hits:
            print("Found offline LLM candidates:", [str(h) for h in hits])
            return _assemble_multipart_llm_if_needed(hits[0], hint, root)
    # Fallback sang MODEL_NAME (dùng được khi profile t4 có internet hoặc server có cache HF)
    print(f"Không thấy '{hint}' trong /kaggle/input -> nạp trực tiếp từ '{cfg['MODEL_NAME']}'")
    return cfg["MODEL_NAME"]


MODEL_PATH = resolve_llm_path(CFG)
DEVICE = torch.device("cuda:0")
_tok_id_low = f"{MODEL_PATH} {CFG['MODEL_NAME']}".lower()
if any(k in _tok_id_low for k in ("sarvam-m", "mistral", "ministral", "krutrim")):
    try:
        tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=CFG["TRUST_REMOTE_CODE"], fix_mistral_regex=True)
        print("Loaded AutoTokenizer with fix_mistral_regex=True")
    except TypeError:
        tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=CFG["TRUST_REMOTE_CODE"])
else:
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=CFG["TRUST_REMOTE_CODE"])
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token

import inspect as _inspect
import types as _types

load_kwargs = dict(trust_remote_code=CFG["TRUST_REMOTE_CODE"], low_cpu_mem_usage=True)


def _set_model_use_cache(m, flag):
    flag = bool(flag)
    for holder in (
        getattr(m, "config", None),
        getattr(getattr(m, "config", None), "text_config", None),
        getattr(m, "generation_config", None),
    ):
        if holder is not None and hasattr(holder, "use_cache"):
            holder.use_cache = flag


def _repair_rotary_buffers(mdl):
    '''Khắc phục lỗi custom modeling (vd. SarvamMoE trên transformers 5.20+ low_cpu_mem_usage) để quên inv_freq=0 / original_inv_freq trên meta.'''
    repaired = 0
    for mod in mdl.modules():
        inv = getattr(mod, "inv_freq", None)
        comp_fn = getattr(mod, "compute_default_rope_parameters", None)
        if not (torch.is_tensor(inv) and callable(comp_fn)):
            continue
        if getattr(mod, "rope_type", "default") != "default":
            continue
        try:
            dev = None if getattr(inv, "is_meta", False) else inv.device
            ref_inv, ref_scale = comp_fn(getattr(mod, "config", None), device=dev)
        except Exception:
            continue
        bad_inv = (
            getattr(inv, "is_meta", False)
            or inv.shape != ref_inv.shape
            or (not bool(torch.isfinite(inv).all()))
            or float((inv.float().cpu() - ref_inv.float().cpu()).abs().max()) > 1e-4
        )
        orig = getattr(mod, "original_inv_freq", None)
        bad_orig = torch.is_tensor(orig) and (
            getattr(orig, "is_meta", False)
            or orig.shape != ref_inv.shape
            or ("original_inv_freq" not in getattr(mod, "_buffers", {}))
        )
        if bad_inv or bad_orig:
            mod.register_buffer("inv_freq", ref_inv, persistent=False)
            if "original_inv_freq" in getattr(mod, "__dict__", {}):
                delattr(mod, "original_inv_freq")
            mod.register_buffer("original_inv_freq", ref_inv.clone(), persistent=False)
            if hasattr(mod, "attention_scaling"):
                mod.attention_scaling = ref_scale
            repaired += 1
    if repaired:
        print(f"Repaired {repaired} uninitialized/meta rotary_emb inv_freq buffer(s)")


def _eval_last_tok_pre_hook(mod, args):
    if (
        getattr(mod, "_allow_last_tok_slice", True)
        and (not mod.training)
        and (not torch.is_grad_enabled())
        and args
        and torch.is_tensor(args[0])
        and args[0].dim() == 3
        and args[0].size(1) > 1
    ):
        return (args[0][:, -1:, :],) + args[1:]
    return None


def _register_prefill_lm_head_guard(mdl):
    head = getattr(mdl, "lm_head", None)
    if not isinstance(head, nn.Linear) or getattr(head, "_has_last_tok_guard", False):
        return
    head._allow_last_tok_slice = True
    head._has_last_tok_guard = True
    head.register_forward_pre_hook(_eval_last_tok_pre_hook)
    orig_fwd = mdl.forward

    def _guarded_model_fwd(self, *f_args, **f_kwargs):
        has_labels = f_kwargs.get("labels", None) is not None
        uc = f_kwargs.get("use_cache", None)
        if uc is None:
            cfg_m = getattr(self, "config", None)
            tcfg = getattr(cfg_m, "text_config", cfg_m)
            uc = getattr(cfg_m, "use_cache", getattr(tcfg, "use_cache", True))
        self.lm_head._allow_last_tok_slice = bool(
            (not self.training) and (not torch.is_grad_enabled()) and (not has_labels) and uc
        )
        try:
            return orig_fwd(*f_args, **f_kwargs)
        finally:
            self.lm_head._allow_last_tok_slice = True

    mdl.forward = _types.MethodType(_guarded_model_fwd, mdl)


def _patch_sarvam_moe_experts(mdl):
    '''Thay vòng lặp 128 lần mask.any() lúc train của SarvamMoEExperts bằng sorted-token dispatch (hỗ trợ cả bản 1-arg Kaggle Hub và 2-arg HF).'''
    patched = 0
    for mod in mdl.modules():
        if type(mod).__name__ == "SarvamMoEExperts" and isinstance(mod, nn.ModuleList) and not hasattr(mod, "_orig_forward"):
            _takes_rw = bool(len(mod) > 0 and len(_inspect.signature(mod[0].forward).parameters) >= 2)

            def _fast_experts_fwd(self, hidden_states, top_k_index, top_k_weights, __takes_rw=_takes_rw):
                if not self.training:
                    return self._orig_forward(hidden_states, top_k_index, top_k_weights)
                flat_idx = top_k_index.reshape(-1)
                counts = torch.bincount(flat_idx, minlength=len(self)).cpu().tolist()
                order = flat_idx.argsort(stable=True)
                sorted_x = hidden_states[order // top_k_index.size(1)]
                sorted_w = top_k_weights.reshape(-1)[order]
                outs, st = [], 0
                for exp_i, n_tok in enumerate(counts):
                    if n_tok == 0:
                        continue
                    ed = st + n_tok
                    if __takes_rw:
                        outs.append(self[exp_i](sorted_x[st:ed], sorted_w[st:ed]))
                    else:
                        outs.append(self[exp_i](sorted_x[st:ed]))
                    st = ed
                cat_out = torch.cat(outs, dim=0) if outs else sorted_x.new_empty((0, hidden_states.size(-1)))
                inv_order = torch.empty_like(order)
                inv_order[order] = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
                unsorted = cat_out[inv_order]
                if __takes_rw:
                    return unsorted.view(*top_k_weights.shape, -1).to(top_k_weights.dtype).sum(dim=1).to(hidden_states.dtype)
                weighted = unsorted.view(*top_k_weights.shape, -1).to(top_k_weights.dtype) * top_k_weights.unsqueeze(-1)
                return weighted.sum(dim=1).to(hidden_states.dtype)

            mod._orig_forward = mod.forward
            mod.forward = _types.MethodType(_fast_experts_fwd, mod)
            patched += 1
    if patched:
        print(f"Patched {patched} SarvamMoEExperts blocks with 1-sync sorted-token training dispatch")


def _strip_unused_multimodal_towers(mdl):
    _repair_rotary_buffers(mdl)
    _patch_sarvam_moe_experts(mdl)
    # Chỉ bóc thẳng sang language_model nếu nó là một CausalLM độc lập (có cả generate và lm_head)
    if (
        hasattr(mdl, "language_model")
        and hasattr(mdl.language_model, "generate")
        and getattr(mdl.language_model, "get_output_embeddings", lambda: None)() is not None
    ):
        print("Unwrapping standalone causal language_model")
        outer_gen_cfg = getattr(mdl, "generation_config", None)
        mdl = mdl.language_model
        if outer_gen_cfg is not None and getattr(mdl, "generation_config", None) is not None:
            for _gk in ("eos_token_id", "bos_token_id", "pad_token_id"):
                if getattr(outer_gen_cfg, _gk, None) is not None and getattr(mdl.generation_config, _gk, None) is None:
                    setattr(mdl.generation_config, _gk, getattr(outer_gen_cfg, _gk))
        gc.collect()
    else:
        # Với Gemma-4 / Gemma-3 / Qwen3.5 / Mistral3 (*ForConditionalGeneration có lm_head ở lớp vỏ ngoài):
        # giữ nguyên vỏ GenerationMixin + lm_head nhưng giải phóng toàn bộ tháp vision/audio trước khi đưa lên GPU & gắn LoRA!
        dropped = []
        for holder in (mdl, getattr(mdl, "model", None)):
            if holder is None:
                continue
            for attr in (
                "visual",
                "vision_tower",
                "audio_tower",
                "vision_embedder",
                "audio_embedder",
                "embed_vision",
                "embed_audio",
                "multi_modal_projector",
                "multimodal_projector",
            ):
                if hasattr(holder, attr) and getattr(holder, attr) is not None:
                    setattr(holder, attr, None)
                    dropped.append(attr)
        if dropped:
            gc.collect()
            print("Stripped unused multimodal towers before GPU load:", dropped)
    if getattr(getattr(mdl, "generation_config", None), "cache_implementation", None) == "hybrid":
        mdl.generation_config.cache_implementation = None
        print("Cleared static HybridCache -> using DynamicCache for multi-sample MBR compatibility")
    try:
        fwd_params = _inspect.signature(mdl.forward).parameters
    except Exception:
        fwd_params = {}
    if "logits_to_keep" not in fwd_params and isinstance(getattr(mdl, "lm_head", None), nn.Linear):
        _register_prefill_lm_head_guard(mdl)
        print("Registered last-token prefill VRAM guard on lm_head")
    return mdl


def _load_llm_instance(model_path, dtype, extra_kwargs=None):
    kw = {**load_kwargs, **(extra_kwargs or {})}
    prefer_vlm = False
    cfg_file = Path(model_path) / "config.json"
    if cfg_file.is_file():
        try:
            archs = json.loads(cfg_file.read_text(encoding="utf-8")).get("architectures") or []
            prefer_vlm = any(str(a).endswith("ForConditionalGeneration") for a in archs)
        except Exception:
            prefer_vlm = False
    if prefer_vlm:
        from transformers import AutoModelForImageTextToText
        try:
            mdl = AutoModelForImageTextToText.from_pretrained(model_path, dtype=dtype, attn_implementation="sdpa", **kw)
        except TypeError:
            mdl = AutoModelForImageTextToText.from_pretrained(model_path, torch_dtype=dtype, **kw)
    else:
        try:
            mdl = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, attn_implementation="sdpa", **kw)
        except TypeError:
            mdl = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, **kw)
        except (ValueError, AttributeError):
            from transformers import AutoModelForImageTextToText
            try:
                mdl = AutoModelForImageTextToText.from_pretrained(model_path, dtype=dtype, attn_implementation="sdpa", **kw)
            except TypeError:
                mdl = AutoModelForImageTextToText.from_pretrained(model_path, torch_dtype=dtype, **kw)
    return _strip_unused_multimodal_towers(mdl)


model = _load_llm_instance(MODEL_PATH, DTYPE)
model.to(DEVICE)
model.requires_grad_(False)
MODEL_VRAM_GB = torch.cuda.memory_allocated(0) / (1024 ** 3)
print(f"Loaded base LLM on {DEVICE} | base weights VRAM: {MODEL_VRAM_GB:.2f} GB / {VRAM_GB:.1f} GB")

if CFG["AUTO_HARDWARE"] and VRAM_GB >= 70.0:
    if MODEL_VRAM_GB >= 48.0:
        # 27B-32B BF16 (~50-66 GB weights on 96 GB RTX PRO 6000): ~30-45 GB free VRAM
        _has_deltanet = any("deltanet" in type(m).__name__.lower() for m in model.modules())
        CFG["MICRO_TOKENS"] = 6144
        CFG["TOKENS_PER_BATCH"] = max(CFG["TOKENS_PER_BATCH"], 16384)
        CFG["GEN_TOKENS_PER_BATCH"] = 32768 if _has_deltanet else 49152
        CFG["GEN_MAX_BATCH"] = 32 if _has_deltanet else 48
        CFG["SAMPLE_TOKENS_PER_BATCH"] = 16384 if _has_deltanet else 24576
        CFG["GRADIENT_CHECKPOINTING"] = True
        print(f"RTX 96GB Heavyweight (27B-32B, deltanet={_has_deltanet}) tuned -> MICRO_TOKENS={CFG['MICRO_TOKENS']}, GEN_MAX_BATCH={CFG['GEN_MAX_BATCH']}, GRAD_CKPT=True")
    elif MODEL_VRAM_GB >= 36.0:
        # 20B-26B BF16 (~38-47 GB weights on 96 GB RTX PRO 6000, vd. Sarvam-M-24B): ~50 GB free VRAM
        CFG["MICRO_TOKENS"] = 8192
        CFG["TOKENS_PER_BATCH"] = max(CFG["TOKENS_PER_BATCH"], 16384)
        CFG["GEN_TOKENS_PER_BATCH"] = 65536
        CFG["GEN_MAX_BATCH"] = 64
        CFG["SAMPLE_TOKENS_PER_BATCH"] = 40960
        CFG["GRADIENT_CHECKPOINTING"] = True
        print(f"RTX 96GB Upper-Midweight (20B-26B) tuned -> MICRO_TOKENS={CFG['MICRO_TOKENS']}, GEN_MAX_BATCH={CFG['GEN_MAX_BATCH']}, GRAD_CKPT=True")
    elif MODEL_VRAM_GB >= 19.5:
        # 12B-14B BF16 (~20-30 GB text weights on 96 GB RTX PRO 6000): ~65-74 GB free VRAM
        CFG["MICRO_TOKENS"] = 12288
        CFG["TOKENS_PER_BATCH"] = max(CFG["TOKENS_PER_BATCH"], 16384)
        CFG["GEN_TOKENS_PER_BATCH"] = 114688
        CFG["GEN_MAX_BATCH"] = 96
        CFG["SAMPLE_TOKENS_PER_BATCH"] = 81920
        CFG["GRADIENT_CHECKPOINTING"] = True
        print(f"RTX 96GB Midweight (12B-14B) tuned -> MICRO_TOKENS={CFG['MICRO_TOKENS']}, GEN_MAX_BATCH={CFG['GEN_MAX_BATCH']}, GRAD_CKPT=True")
    else:
        # 7B-9B BF16 (~14-18 GB weights on 96 GB RTX PRO 6000): >75 GB free VRAM -> tắt grad_ckpt tăng gấp đôi tốc độ
        CFG["MICRO_TOKENS"] = 16384
        CFG["TOKENS_PER_BATCH"] = max(CFG["TOKENS_PER_BATCH"], 16384)
        CFG["GEN_TOKENS_PER_BATCH"] = 65536
        CFG["GEN_MAX_BATCH"] = 64
        CFG["SAMPLE_TOKENS_PER_BATCH"] = 32768
        CFG["GRADIENT_CHECKPOINTING"] = False
        print(f"RTX 96GB Lightweight (7B-9B) tuned -> MICRO_TOKENS={CFG['MICRO_TOKENS']}, GEN_MAX_BATCH={CFG['GEN_MAX_BATCH']}, GRAD_CKPT=False")


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout, rslora=False):
        super().__init__()
        self.base = base
        self.scale = (alpha / math.sqrt(r)) if rslora else (alpha / r)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + delta * self.scale


_NON_TEXT_LORA_BANS = ("vision", "audio", "visual", "multi_modal", "multimodal", "aligner", "connector", "projector")


def _lora_target_match(parent_name, child_name, targets):
    full_name = f"{parent_name}.{child_name}" if parent_name else child_name
    low_full = full_name.lower()
    if any(b in low_full for b in _NON_TEXT_LORA_BANS):
        return False
    for t in targets:
        if "." in t:
            if full_name == t or full_name.endswith(f".{t}"):
                return True
        elif child_name == t:
            return True
    return False


def add_lora(mdl, cfg):
    targets, replaced = list(cfg["LORA_TARGETS"]), []
    for name, module in list(mdl.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and _lora_target_match(name, child_name, targets):
                setattr(
                    module,
                    child_name,
                    LoRALinear(child, cfg["LORA_R"], cfg["LORA_ALPHA"], cfg["LORA_DROPOUT"], rslora=cfg.get("RSLORA", False)),
                )
                replaced.append(f"{name}.{child_name}")
    assert replaced, f"Không gắn được LoRA vào bất kỳ lớp nào trong {cfg['LORA_TARGETS']}"
    return replaced


def n_gpus(setting):
    return N_CUDA if setting == 0 else min(setting, N_CUDA)


def make_replica(gi, lora_cfg=None):
    dev = torch.device(f"cuda:{gi}")
    try:
        rep = _load_llm_instance(MODEL_PATH, DTYPE, extra_kwargs={"device_map": {"": gi}})
    except Exception:
        rep = _load_llm_instance(MODEL_PATH, DTYPE).to(dev)
    rep.requires_grad_(False)
    if lora_cfg is not None:
        add_lora(rep, lora_cfg)
    return rep, dev


def sync_lora(src, reps):
    state = {n: p.detach() for n, p in src.named_parameters() if "lora_" in n}
    if not state:
        return
    with torch.no_grad():
        for rep, dev in reps:
            params = dict(rep.named_parameters())
            for n, v in state.items():
                params[n].copy_(v.to(dev))
            for a, b in zip(
                [m for m in src.modules() if isinstance(m, LoRALinear)],
                [m for m in rep.modules() if isinstance(m, LoRALinear)],
            ):
                b.scale = a.scale


@torch.no_grad()
def unwrap_and_fold_lora(mdl):
    '''Gộp chính xác float32 W0 += scale * (B @ A) và gỡ bỏ vỏ bọc LoRALinear về nn.Linear thuần (tăng tốc decode ~2.8x).'''
    folded = 0
    for _, module in list(mdl.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                base_lin = child.base
                w0 = base_lin.weight
                dw = child.scale * (child.lora_B.float() @ child.lora_A.float())
                w0.copy_((w0.float() + dw.to(w0.device)).to(w0.dtype))
                setattr(module, child_name, base_lin)
                del dw
                folded += 1
    if folded:
        torch.cuda.empty_cache()
        print(f"Unwrapped & folded {folded} LoRALinear modules into native nn.Linear!")
    return folded


@torch.no_grad()
def temp_fold_lora_for_inference(mdl):
    '''Sao lưu W0 ra CPU, gộp tạm LoRA vào nn.Linear để lấy mẫu nhanh gấp ~2.8x, sau đó khôi phục bit-exact cho SimPO.'''
    backup = []
    for _, module in list(mdl.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                base_lin = child.base
                w0 = base_lin.weight
                w0_cpu = w0.detach().cpu().clone()
                dw = child.scale * (child.lora_B.float() @ child.lora_A.float())
                w0.copy_((w0.float() + dw.to(w0.device)).to(w0.dtype))
                setattr(module, child_name, base_lin)
                backup.append((module, child_name, child, w0_cpu))
                del dw
    torch.cuda.empty_cache()
    print(f"Temporarily folded {len(backup)} LoRALinear layers into native nn.Linear for fast on-policy sampling")
    return backup


@torch.no_grad()
def restore_lora_after_inference(backup):
    for module, child_name, lora_child, w0_cpu in backup:
        w0 = lora_child.base.weight
        w0.copy_(w0_cpu.to(w0.device, w0.dtype))
        setattr(module, child_name, lora_child)
    backup.clear()
    gc.collect()
    torch.cuda.empty_cache()
    print("Restored bit-exact W0 & trainable LoRALinear wrappers")


@torch.no_grad()
def backup_target_linear_weights_cpu(mdl, target_names):
    tlist = list(target_names)
    snap = {}
    for name, module in mdl.named_modules():
        if isinstance(module, nn.Linear):
            p_name, c_name = name.rsplit(".", 1) if "." in name else ("", name)
            if _lora_target_match(p_name, c_name, tlist):
                snap[name] = module.weight.detach().cpu().clone()
    print(f"Backed up {len(snap)} base linear weight matrices to CPU RAM for MERGE_SWEEP_SPECS")
    return snap


@torch.no_grad()
def restore_target_linear_weights_cpu(mdl, snap):
    mod_dict = dict(mdl.named_modules())
    for name, w_cpu in snap.items():
        w_gpu = mod_dict[name].weight
        w_gpu.copy_(w_cpu.to(w_gpu.device, w_gpu.dtype))


def _load_safetensors_ram(p):
    '''Đọc tuần tự toàn bộ file safetensors vào RAM thay vì mmap qua gcsfuse (nhanh hơn ~30x & tránh treo D-state trên FUSE).'''
    from safetensors.torch import load as _st_load_bytes
    return _st_load_bytes(Path(p).read_bytes())


def _qr_svd_lowrank(sB, A, svd_topk=0):
    '''QR-SVD chính xác trên không gian con bậc thấp sB @ A (d_out x R) @ (R x d_in) trong <0.4ms/layer, không cấp phát ma trận đặc.'''
    Q_b, R_b = torch.linalg.qr(sB, mode="reduced")
    Q_a, R_a = torch.linalg.qr(A.T, mode="reduced")
    U_sm, S, Vh_sm = torch.linalg.svd(R_b @ R_a.T, full_matrices=False)
    if S.numel() == 0:
        return Q_b[:, :1], torch.zeros(1, device=sB.device, dtype=torch.float32), Q_a[:, :1].T
    r_keep = S.numel()
    if svd_topk and int(svd_topk) > 0:
        r_keep = min(r_keep, int(svd_topk))
    r_eff = max(1, int((S[:r_keep] > (S[0] * 1e-6)).sum().item())) if float(S[0].item()) > 0.0 else 1
    r_eff = min(r_eff, r_keep)
    U = Q_b @ U_sm[:, :r_eff]
    S_top = S[:r_eff]
    Vh = Vh_sm[:r_eff, :] @ Q_a.T
    return U, S_top, Vh


def _frob_norm_lowrank(sB, A):
    gram = (sB.T @ sB) * (A @ A.T)
    return float(torch.sqrt(gram.sum().clamp(min=0.0)).item())


@torch.no_grad()
def merge_lora_checkpoints_into_base(
    mdl,
    adapter_paths=None,
    weights=None,
    alphas=None,
    rslora_flags=None,
    method="knots_ties",
    density=0.50,
    lambda_scale=1.0,
    norm_preserve=True,
    svd_topk=0,
    basin_groups=None,
    basins=None,
    seed=42,
    preloaded_states=None,
    state_cache=None,
):
    '''Gộp chính xác float32 DeltaW vào base.weight: hỗ trợ HBSM (basin_groups/basins), QR-SVD denoising (svd_topk), CT-KnOTS, QR-KnOTS, SLERP & Iso-C.'''
    svd_topk = int(svd_topk or 0)
    if basin_groups is None and basins is not None:
        basin_groups = basins
    use_basins = bool(basin_groups)

    if use_basins:
        norm_groups = []
        inferred_outer_w = []
        loaded_by_key = {}
        first_state = None
        for grp in basin_groups:
            assert grp, f"basin_groups chứa nhóm rỗng: {basin_groups}"
            if isinstance(grp, dict) and "adapters" in grp:
                adp_sub_list = list(grp["adapters"])
                in_ws = list(grp.get("weights") or [1.0] * len(adp_sub_list))
                in_alps = list(grp.get("alphas") or [float(CFG["LORA_ALPHA"])] * len(adp_sub_list))
                in_rsls = list(grp.get("rslora_flags") or [bool(CFG.get("RSLORA", False))] * len(adp_sub_list))
                inferred_outer_w.append(float(grp.get("weight", 1.0)))
                grp_iter = [
                    {"adapter": a_r, "w": w_r, "alpha": al_r, "rslora": rs_r}
                    for a_r, w_r, al_r, rs_r in zip(adp_sub_list, in_ws, in_alps, in_rsls)
                ]
            else:
                grp_iter = grp
                inferred_outer_w.append(1.0)
            g_items = []
            raw_gw = []
            for item in grp_iter:
                if isinstance(item, dict):
                    adp_ref = item["adapter"]
                    w_in = float(item.get("w", 1.0))
                    alp_in = float(item.get("alpha", CFG["LORA_ALPHA"]))
                    rsl_in = bool(item.get("rslora", CFG.get("RSLORA", False)))
                else:
                    adp_ref = item
                    w_in = 1.0
                    alp_in = float(CFG["LORA_ALPHA"])
                    rsl_in = bool(CFG.get("RSLORA", False))
                key_s = str(adp_ref)
                if key_s not in loaded_by_key:
                    if state_cache is not None and key_s in state_cache:
                        loaded_by_key[key_s] = state_cache[key_s]
                    else:
                        loaded_by_key[key_s] = _load_safetensors_ram(adp_ref)
                if first_state is None:
                    first_state = loaded_by_key[key_s]
                g_items.append((key_s, alp_in, rsl_in))
                raw_gw.append(w_in)
            gw_sum = sum(raw_gw) if sum(raw_gw) > 0 else float(len(raw_gw))
            norm_groups.append([(k_s, w_i / gw_sum, alp_i, rsl_i) for (k_s, alp_i, rsl_i), w_i in zip(g_items, raw_gw)])
        K = len(norm_groups)
        raw_w = inferred_outer_w if not weights else [float(w) for w in weights]
        assert len(raw_w) == K, f"Số lượng weights ({len(raw_w)}) phải khớp số basin_groups ({K})"
        w_sum = sum(raw_w) if sum(raw_w) > 0 else float(K)
        w_norm = [w / w_sum for w in raw_w]
        a_keys = sorted(k for k in first_state.keys() if k.endswith("lora_A"))
    else:
        adapter_paths = list(adapter_paths or [])
        K = len(preloaded_states) if preloaded_states is not None else len(adapter_paths)
        assert K >= 1, "merge_lora_checkpoints_into_base cần ít nhất 1 adapter hoặc basin_groups"
        raw_w = [1.0 / K] * K if not weights else [float(w) for w in weights]
        assert len(raw_w) == K, f"Số lượng weights ({len(raw_w)}) phải khớp số adapters ({K})"
        w_sum = sum(raw_w) if sum(raw_w) > 0 else float(K)
        w_norm = [w / w_sum for w in raw_w]
        alphas = [float(CFG["LORA_ALPHA"])] * K if not alphas else [float(a) for a in alphas]
        rslora_flags = [bool(CFG.get("RSLORA", False))] * K if not rslora_flags else [bool(x) for x in rslora_flags]
        if preloaded_states is not None:
            states = list(preloaded_states)
        else:
            states = [
                state_cache[str(p)] if (state_cache is not None and str(p) in state_cache) else _load_safetensors_ram(p)
                for p in adapter_paths
            ]
        a_keys = sorted(k for k in states[0].keys() if k.endswith("lora_A"))

    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    mod_dict = dict(mdl.named_modules())
    t_m0 = time.time()
    need_svd_factors = (svd_topk > 0) or (method in ("ct_knots", "hbsm", "iso_c"))

    for ka in a_keys:
        kb = ka[:-6] + "lora_B"
        mod_name = ka[:-7]
        if mod_name.endswith(".base"):
            mod_name = mod_name[:-5]
        target_mod = mod_dict[mod_name]
        W0 = target_mod.base.weight if hasattr(target_mod, "base") else target_mod.weight

        As, Bs, Us, Ss, Vhs, norms = [], [], [], [], [], []
        if use_basins:
            for grp in norm_groups:
                g_Bs, g_As = [], []
                for key_s, w_in, alp_in, rsl_in in grp:
                    st_d = loaded_by_key[key_s]
                    A_m = st_d[ka].to(DEVICE, dtype=torch.float32)
                    B_m = st_d[kb].to(DEVICE, dtype=torch.float32)
                    r_m = A_m.size(0)
                    sc_m = (alp_in / math.sqrt(r_m)) if rsl_in else (alp_in / r_m)
                    g_Bs.append((w_in * sc_m) * B_m)
                    g_As.append(A_m)
                sB_k = g_Bs[0] if len(g_Bs) == 1 else torch.cat(g_Bs, dim=1)
                A_k = g_As[0] if len(g_As) == 1 else torch.cat(g_As, dim=0)
                if need_svd_factors or len(grp) > 1:
                    U_k, S_k, Vh_k = _qr_svd_lowrank(sB_k, A_k, svd_topk=svd_topk)
                    sB_k = U_k * S_k.unsqueeze(0)
                    A_k = Vh_k
                    Us.append(U_k)
                    Ss.append(S_k)
                    Vhs.append(Vh_k)
                    norms.append(float(torch.linalg.norm(S_k).item()))
                else:
                    norms.append(_frob_norm_lowrank(sB_k, A_k))
                Bs.append(sB_k)
                As.append(A_k)
        else:
            for k in range(K):
                A_k = states[k][ka].to(DEVICE, dtype=torch.float32)
                B_k = states[k][kb].to(DEVICE, dtype=torch.float32)
                r_k = A_k.size(0)
                sc_k = (alphas[k] / math.sqrt(r_k)) if rslora_flags[k] else (alphas[k] / r_k)
                sB_k = sc_k * B_k
                if need_svd_factors:
                    U_k, S_k, Vh_k = _qr_svd_lowrank(sB_k, A_k, svd_topk=svd_topk)
                    sB_k = U_k * S_k.unsqueeze(0)
                    A_k = Vh_k
                    Us.append(U_k)
                    Ss.append(S_k)
                    Vhs.append(Vh_k)
                    norms.append(float(torch.linalg.norm(S_k).item()))
                else:
                    norms.append(_frob_norm_lowrank(sB_k, A_k))
                Bs.append(sB_k)
                As.append(A_k)

        target_norm = sum(wn * nm for wn, nm in zip(w_norm, norms))

        if method == "linear" or (K == 1 and method != "iso_c"):
            dW_merged = sum(w * (sb @ ak) for w, sb, ak in zip(w_norm, Bs, As))
        elif method == "slerp":
            assert K == 2, f"MERGE_METHOD='slerp' yêu cầu đúng K=2 adapters/basins, nhận K={K}"
            dw0, dw1 = Bs[0] @ As[0], Bs[1] @ As[1]
            t_val = w_norm[1]
            n0, n1 = norms[0], norms[1]
            if n0 < 1e-8 or n1 < 1e-8:
                dW_merged = (1.0 - t_val) * dw0 + t_val * dw1
            else:
                u0, u1 = dw0 / n0, dw1 / n1
                dot = float(torch.clamp((u0 * u1).sum(), -1.0 + 1e-7, 1.0 - 1e-7).item())
                if abs(dot) > 0.9995:
                    u_m = (1.0 - t_val) * u0 + t_val * u1
                    u_m = u_m / torch.linalg.norm(u_m).clamp(min=1e-8)
                else:
                    theta = math.acos(dot)
                    sin_t = math.sin(theta)
                    u_m = (math.sin((1.0 - t_val) * theta) / sin_t) * u0 + (math.sin(t_val * theta) / sin_t) * u1
                dW_merged = target_norm * u_m
            del dw0, dw1
        elif method in ("ct_knots", "hbsm"):
            # Projector-consensus subspace alignment (P = sum_k w_k U_k U_k^T via compact factor M = [sqrt(w_k) U_k])
            # + canonical SVD gauge rotation inside span(U_cons) (arXiv:2607.20561 Eq. 5) + variance-exact sqrt(sum w_k) residual scaling
            M_proj = torch.cat([math.sqrt(max(0.0, w_k)) * U_k for w_k, U_k in zip(w_norm, Us)], dim=1)
            Q_m, R_m = torch.linalg.qr(M_proj, mode="reduced")
            U_ms, S_m, _ = torch.linalg.svd(R_m, full_matrices=False)
            r_cons = max(1, int((S_m > (S_m[0] * 1e-5)).sum().item())) if S_m.numel() > 0 and float(S_m[0].item()) > 0.0 else 1
            U_cons = Q_m @ U_ms[:, :r_cons]
            H_rot = torch.cat(
                [math.sqrt(max(0.0, w_k)) * ((U_cons.T @ U_k) * S_k.unsqueeze(0)) for w_k, U_k, S_k in zip(w_norm, Us, Ss)],
                dim=1,
            )
            P_rot, _, _ = torch.linalg.svd(H_rot, full_matrices=False)
            U_cons = U_cons @ P_rot
            eig_P = (U_cons.T @ M_proj).square().sum(dim=1)
            is_shared_cons = (eig_P > (max(w_norm) + 1e-3)).unsqueeze(1)
            proj = [(U_cons.T @ U_k) @ (S_k.unsqueeze(1) * Vh_k) for U_k, S_k, Vh_k in zip(Us, Ss, Vhs)]
            trimmed = []
            for g_k in proj:
                if density < 1.0:
                    keep_n = max(1, int(density * g_k.numel()))
                    thr = torch.topk(g_k.abs().flatten(), keep_n).values.min()
                    g_res = g_k * (g_k.abs() >= thr)
                    trimmed.append(torch.where(is_shared_cons, g_k, g_res))
                else:
                    trimmed.append(g_k)
            w_t = torch.tensor(w_norm, device=DEVICE, dtype=torch.float32).view(K, 1, 1)
            stacked = torch.stack(trimmed, dim=0)
            elect_sign = torch.sign((w_t * stacked).sum(dim=0))
            mask = (torch.sign(stacked) == elect_sign) & (elect_sign != 0)
            denom = (w_t * mask).sum(dim=0).clamp(min=1e-8)
            G_ties = ((w_t * stacked) * mask).sum(dim=0) / denom
            dW_merged = U_cons @ G_ties
        elif method == "iso_c":
            # Isotropic singular-value replacement (Marczak et al. ICML 2025, arXiv:2502.04959): negative ablation
            B_iso = torch.cat([w_k * sb for w_k, sb in zip(w_norm, Bs)], dim=1)
            A_iso = torch.cat(As, dim=0)
            U_iso, S_iso, Vh_iso = _qr_svd_lowrank(B_iso, A_iso, svd_topk=svd_topk)
            s_mean = float(S_iso.mean().item()) if S_iso.numel() > 0 else 0.0
            dW_merged = s_mean * (U_iso @ Vh_iso)
        elif method == "knots_ties":
            # Exact QR-SVD trên không gian con bậc R = sum(r_k) <= 128 (nhanh hơn ~42x so với SVD đặc trên O x K*I!)
            B_cat = torch.cat(Bs, dim=1)
            Q_B, R_B = torch.linalg.qr(B_cat, mode="reduced")
            r_splits = [b.size(1) for b in Bs]
            R_blocks = torch.split(R_B, r_splits, dim=1)
            C_cat = torch.cat([rb @ ak for rb, ak in zip(R_blocks, As)], dim=1)
            Q_C, R_C = torch.linalg.qr(C_cat.T, mode="reduced")
            U_small, S, Vh_small = torch.linalg.svd(R_C.T, full_matrices=False)
            r_eff = max(1, int((S > (S[0] * 1e-5)).sum().item()))
            U = Q_B @ U_small[:, :r_eff]
            S = S[:r_eff]
            Vh = Vh_small[:r_eff, :] @ Q_C.T
            proj = [S.unsqueeze(1) * vh for vh in torch.chunk(Vh, K, dim=1)]
            trimmed = []
            for p_k in proj:
                keep_n = max(1, int(density * p_k.numel()))
                thr = torch.topk(p_k.abs().flatten(), keep_n).values.min()
                trimmed.append(p_k * (p_k.abs() >= thr))
            w_t = torch.tensor(w_norm, device=DEVICE, dtype=torch.float32).view(K, 1, 1)
            stacked = torch.stack(trimmed, dim=0)
            elect_sign = torch.sign((w_t * stacked).sum(dim=0))
            mask = (torch.sign(stacked) == elect_sign) & (elect_sign != 0)
            denom = (w_t * mask).sum(dim=0).clamp(min=1e-8)
            dW_merged = U @ (((w_t * stacked) * mask).sum(dim=0) / denom)
        else:
            dWs = [sb @ ak for sb, ak in zip(Bs, As)]
            proc = []
            drop_p = 1.0 - density
            for dw in dWs:
                if method == "ties":
                    keep_n = max(1, int(density * dw.numel()))
                    thr = torch.topk(dw.abs().flatten(), keep_n).values.min()
                    proc.append(dw * (dw.abs() >= thr))
                elif method == "dare_ties":
                    keep_mask = (torch.rand(dw.shape, device=DEVICE, generator=gen) >= drop_p).float()
                    proc.append(dw * keep_mask / max(1e-6, 1.0 - drop_p))
                else:
                    eps = min(0.20, 2.0 * min(drop_p, 1.0 - drop_p))
                    ranks = dw.abs().argsort(dim=-1, descending=True).argsort(dim=-1).float()
                    p_drop = (drop_p - eps / 2.0) + (eps / max(1, dw.size(1) - 1)) * ranks
                    keep_mask = (torch.rand(dw.shape, device=DEVICE, generator=gen) >= p_drop).float()
                    proc.append(dw * keep_mask / (1.0 - p_drop).clamp(min=1e-4))
            w_t = torch.tensor(w_norm, device=DEVICE, dtype=torch.float32).view(K, 1, 1)
            stacked = torch.stack(proc, dim=0)
            elect_sign = torch.sign((w_t * stacked).sum(dim=0))
            mask = (torch.sign(stacked) == elect_sign) & (elect_sign != 0)
            denom = (w_t * mask).sum(dim=0).clamp(min=1e-8)
            dW_merged = ((w_t * stacked) * mask).sum(dim=0) / denom
            del dWs

        if norm_preserve and K >= 2 and method != "slerp":
            cur_norm = float(torch.linalg.norm(dW_merged).item())
            if cur_norm > 1e-8 and target_norm > 0.0:
                dW_merged = dW_merged * (target_norm / cur_norm)

        W0.copy_((W0.float() + lambda_scale * dW_merged).to(W0.dtype))
        del As, Bs, Us, Ss, Vhs, dW_merged

    if state_cache is None:
        if use_basins:
            loaded_by_key.clear()
        elif preloaded_states is None:
            del states
    torch.cuda.empty_cache()
    mode_lbl = f"HBSM({K} basins)" if use_basins else f"{K} adapters"
    print(
        f"Folded {mode_lbl} into native Linear via '{method}' "
        f"(weights={[round(x,3) for x in w_norm]}, svd_topk={svd_topk}, density={density}, norm_preserve={norm_preserve}, lambda={lambda_scale}) in {time.time()-t_m0:.2f}s",
        flush=True,
    )


def find_adapter_file(sub):
    p_direct = Path(sub)
    if p_direct.is_file():
        return p_direct
    roots = [r for r in (Path("/kaggle/input/datasets"), Path("/kaggle/input/notebooks"), Path("/kaggle/input")) if r.exists()]
    seen, all_hits = set(), []
    for rt in roots[:2] if len(roots) >= 2 else roots:
        for p in rt.rglob("*.safetensors"):
            if p in seen or "blp27-scorers" in str(p):
                continue
            seen.add(p)
            if sub in str(p) and p.stat().st_size < (1536 * 1024 * 1024):
                all_hits.append(p)
    if not all_hits and Path("/kaggle/input").exists():
        all_hits = sorted(
            p
            for p in Path("/kaggle/input").rglob("*.safetensors")
            if "models" not in p.parts and sub in str(p) and "blp27-scorers" not in str(p) and p.stat().st_size < (1536 * 1024 * 1024)
        )
    all_hits = sorted(all_hits)
    pref = [p for p in all_hits if "_trained_adapter" not in p.parts]
    chosen = pref if pref else all_hits
    assert len(chosen) == 1, f"Cần đúng 1 adapter safetensors khớp '{sub}', thấy: {chosen}"
    return chosen[0]


def _resolve_basin_groups_paths(basin_groups):
    resolved = []
    for grp in basin_groups:
        if isinstance(grp, dict) and "adapters" in grp:
            resolved.append({**grp, "adapters": [str(find_adapter_file(a)) for a in grp["adapters"]]})
            continue
        r_grp = []
        for item in grp:
            if isinstance(item, dict):
                r_grp.append({**item, "adapter": str(find_adapter_file(item["adapter"]))})
            else:
                r_grp.append({"adapter": str(find_adapter_file(item)), "w": 1.0})
        resolved.append(r_grp)
    return resolved


def _iter_spec_adapter_subs(sp):
    subs = []
    b_grps = sp.get("basin_groups") or sp.get("basins")
    if b_grps:
        for grp in b_grps:
            if isinstance(grp, dict) and "adapters" in grp:
                subs.extend(grp["adapters"])
            else:
                for item in grp:
                    subs.append(item["adapter"] if isinstance(item, dict) else item)
    elif sp.get("adapters"):
        subs.extend(sp["adapters"])
    return subs


HAS_LORA_WEIGHTS = False
PRE_REPLICAS = []
BASE_W0_CPU = None
SWEEP_ADAPTER_CACHE = {}
RESOLVED_LOAD_ADAPTER_PATH = None
PRELOADED_SYNTH_ADAPTER_STATE = None

if CFG["TRAIN"]:
    lora_names = add_lora(model, CFG)
    HAS_LORA_WEIGHTS = True
    if CFG["INIT_ADAPTER"]:
        ihit = find_adapter_file(CFG["INIT_ADAPTER"])
        istate = _load_safetensors_ram(ihit)
        params = dict(model.named_parameters())
        with torch.no_grad():
            for n, t in istate.items():
                params[n].copy_(t.to(params[n].device, params[n].dtype))
        print("Initialized trainable LoRA from INIT_ADAPTER:", ihit)
    lora_params = [p for n, p in model.named_parameters() if "lora_" in n]
    print(f"Initialized LoRA on {len(lora_names)} linear layers ({sum(p.numel() for p in lora_params)/1e6:.2f}M trainable params)")
    if CFG["GRADIENT_CHECKPOINTING"]:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        except Exception as err:
            print("Gradient checkpointing fallback:", err)
            CFG["GRADIENT_CHECKPOINTING"] = False
    _set_model_use_cache(model, False)

elif CFG["MERGE_SWEEP_SPECS"]:
    uniq_subs = []
    for sp in CFG["MERGE_SWEEP_SPECS"]:
        subs = _iter_spec_adapter_subs(sp)
        assert subs, f"MERGE_SWEEP_SPECS thiếu 'adapters' hoặc 'basin_groups': {sp}"
        for sub in subs:
            if sub not in uniq_subs:
                uniq_subs.append(sub)
    for sub in uniq_subs:
        ap_hit = find_adapter_file(sub)
        SWEEP_ADAPTER_CACHE[str(ap_hit)] = _load_safetensors_ram(ap_hit)
    print(f"Preloaded {len(SWEEP_ADAPTER_CACHE)} unique adapter checkpoints into CPU RAM for MERGE_SWEEP_SPECS")
    BASE_W0_CPU = backup_target_linear_weights_cpu(model, CFG["LORA_TARGETS"])
    model.requires_grad_(False)

elif CFG["MERGE_BASIN_GROUPS"] or CFG["MERGE_ADAPTERS"]:
    merge_files = [find_adapter_file(sub) for sub in CFG["MERGE_ADAPTERS"]] if CFG["MERGE_ADAPTERS"] else None
    res_basins = _resolve_basin_groups_paths(CFG["MERGE_BASIN_GROUPS"]) if CFG["MERGE_BASIN_GROUPS"] else None
    merge_lora_checkpoints_into_base(
        model,
        merge_files,
        weights=CFG["MERGE_WEIGHTS"],
        alphas=CFG["MERGE_ALPHAS"],
        rslora_flags=CFG["MERGE_RSLORA"],
        method=CFG["MERGE_METHOD"],
        density=CFG["MERGE_DENSITY"],
        lambda_scale=CFG["MERGE_LAMBDA"],
        norm_preserve=CFG.get("NORM_PRESERVE", True),
        svd_topk=CFG.get("MERGE_SVD_TOPK", 0),
        basin_groups=res_basins,
        seed=CFG["SEED"],
    )
    model.requires_grad_(False)

elif CFG["LOAD_ADAPTER"] and not CFG.get("SYNTH_EXPORT_MODE", False):
    hit = find_adapter_file(CFG["LOAD_ADAPTER"])
    merge_lora_checkpoints_into_base(
        model,
        [hit],
        weights=[1.0],
        alphas=[CFG["LORA_ALPHA"]],
        rslora_flags=[CFG.get("RSLORA", False)],
        method="linear",
        norm_preserve=False,
        seed=CFG["SEED"],
    )
    model.requires_grad_(False)
    CFG["ADAPTER_SHA256"] = sha256_file(hit)
    print("Loaded & folded trained LoRA adapter into native nn.Linear:", hit)

elif CFG["LOAD_ADAPTER"] and CFG.get("SYNTH_EXPORT_MODE", False):
    hit = find_adapter_file(CFG["LOAD_ADAPTER"])
    RESOLVED_LOAD_ADAPTER_PATH = hit
    raw_adp_bytes = Path(hit).read_bytes()
    CFG["ADAPTER_SHA256"] = hashlib.sha256(raw_adp_bytes).hexdigest()
    from safetensors.torch import load as _st_load_bytes
    PRELOADED_SYNTH_ADAPTER_STATE = _st_load_bytes(raw_adp_bytes)
    del raw_adp_bytes
    model.requires_grad_(False)
    print("Preloaded LOAD_ADAPTER into CPU RAM for Phase-B of SYNTH_EXPORT_MODE (keeping pure base LLM for Phase-A):", hit, flush=True)

elif CFG["SOUP_ADAPTERS"]:
    soup_files = [find_adapter_file(sub) for sub in CFG["SOUP_ADAPTERS"]]
    merge_lora_checkpoints_into_base(
        model,
        soup_files,
        method="linear",
        norm_preserve=bool(CFG.get("SOUP_NORM_PRESERVE", False)),
        seed=CFG["SEED"],
    )
    model.requires_grad_(False)
    print(f"Folded exact {len(soup_files)}-adapter LoRA Weight Soup into native nn.Linear!")

if not CFG["TRAIN"]:
    _set_model_use_cache(model, True)
model.eval()
"""
    ),
    md("## 5. Mã hóa Chat Template & Huấn luyện Data-Parallel LoRA SFT"),
    code(
        r"""
HAS_CHAT_TEMPLATE = bool(getattr(tok, "chat_template", None))
_EMPTY_THINK_PREFIX = ""
if HAS_CHAT_TEMPLATE:
    try:
        _probe_gen = tok.apply_chat_template(
            [{"role": "user", "content": "Hi"}],
            tokenize=False,
            add_generation_prompt=True,
            **CFG["CHAT_TEMPLATE_KWARGS"],
        )
        _probe_ans = tok.apply_chat_template(
            [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "ZQZQ"}],
            tokenize=False,
            add_generation_prompt=False,
            **CFG["CHAT_TEMPLATE_KWARGS"],
        )
        if _probe_ans.startswith(_probe_gen) and "ZQZQ" in _probe_ans:
            _mid_think = _probe_ans[len(_probe_gen) : _probe_ans.index("ZQZQ")]
            if _mid_think and "<think>" in _mid_think and "</think>" in _mid_think:
                _EMPTY_THINK_PREFIX = _mid_think
                print("Detected assistant empty-think prefix:", repr(_EMPTY_THINK_PREFIX))
    except Exception:
        _EMPTY_THINK_PREFIX = ""


def render_chat(messages, answer=None):
    msgs = list(messages) + ([{"role": "assistant", "content": answer}] if answer is not None else [])
    if HAS_CHAT_TEMPLATE:
        try:
            rendered = tok.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=(answer is None),
                **CFG["CHAT_TEMPLATE_KWARGS"],
            )
        except Exception:
            # Fallback cho các chat template không hỗ trợ role 'system' (vd. Gemma-2-IT)
            if len(msgs) >= 2 and msgs[0]["role"] == "system" and msgs[1]["role"] == "user":
                folded = [{"role": "user", "content": f"{msgs[0]['content']}\n\n{msgs[1]['content']}"}] + msgs[2:]
                rendered = tok.apply_chat_template(
                    folded,
                    tokenize=False,
                    add_generation_prompt=(answer is None),
                    **CFG["CHAT_TEMPLATE_KWARGS"],
                )
            else:
                raise
        if answer is None and _EMPTY_THINK_PREFIX and not rendered.endswith(_EMPTY_THINK_PREFIX):
            rendered = rendered + _EMPTY_THINK_PREFIX
        return rendered
    body = "\n\n".join(f"### {m['role'].upper()}:\n{m['content']}" for m in messages)
    prompt = f"{body}\n\n### ASSISTANT:\n"
    return prompt if answer is None else f"{prompt}{answer}"


def detect_end_token_id():
    if HAS_CHAT_TEMPLATE:
        probe = render_chat([{"role": "user", "content": "Hi"}], answer="ZQZQ")
        tail = probe.split("ZQZQ", 1)[1].strip()
        first_line = tail.split("\n")[0].strip() if tail else ""
        ids = tok(first_line, add_special_tokens=False)["input_ids"] if first_line else []
        if len(ids) == 1:
            return ids[0]
    return tok.eos_token_id


END_ID = detect_end_token_id()
_raw_stops = [END_ID, tok.eos_token_id]
for _eos_holder in (
    getattr(model, "generation_config", None),
    getattr(model, "config", None),
    getattr(getattr(model, "config", None), "text_config", None),
):
    _h_eos = getattr(_eos_holder, "eos_token_id", None)
    if isinstance(_h_eos, (list, tuple, set)):
        _raw_stops.extend(_h_eos)
    elif isinstance(_h_eos, int):
        _raw_stops.append(_h_eos)
STOP_IDS = sorted({int(i) for i in _raw_stops if isinstance(i, int) and i >= 0})
_THOUGHT_END_IDS = set()
_unk_id = getattr(tok, "unk_token_id", None)
for _th_tag in ("<channel|>", "</think>"):
    try:
        _cid = tok.convert_tokens_to_ids(_th_tag) if hasattr(tok, "convert_tokens_to_ids") else None
        if isinstance(_cid, int) and _cid >= 0 and _cid != _unk_id and _cid not in STOP_IDS:
            _THOUGHT_END_IDS.add(int(_cid))
    except Exception:
        pass
    try:
        _eids = tok(_th_tag, add_special_tokens=False)["input_ids"]
        if len(_eids) == 1 and isinstance(_eids[0], int) and _eids[0] >= 0 and _eids[0] != _unk_id and _eids[0] not in STOP_IDS:
            _THOUGHT_END_IDS.add(int(_eids[0]))
    except Exception:
        pass
print("Detected turn end token:", repr(tok.convert_ids_to_tokens(END_ID)), "| STOP_IDS:", STOP_IDS, "| THOUGHT_END_IDS:", sorted(_THOUGHT_END_IDS))


def encode_prompt_ids(row, cfg, is_train=False):
    msgs = build_messages(row, cfg, is_train=is_train)
    ids = tok(render_chat(msgs, answer=None), add_special_tokens=False)["input_ids"]
    if tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
        if "gemma" in cfg["MODEL_NAME"].lower() or bool(getattr(tok, "add_bos_token", False)):
            ids = [tok.bos_token_id] + ids
    had_bos = bool(ids and tok.bos_token_id is not None and ids[0] == tok.bos_token_id)
    if len(ids) > cfg["MAX_PROMPT_TOKENS"]:
        # Giữ phần cuối của prompt (chứa câu hỏi hiện tại) và bảo toàn BOS đầu chuỗi nếu có
        if had_bos:
            ids = [tok.bos_token_id] + ids[-(cfg["MAX_PROMPT_TOKENS"] - 1) :]
        else:
            ids = ids[-cfg["MAX_PROMPT_TOKENS"] :]
    return ids


def encode_target_ids(text, cfg):
    raw_t = tok(text.strip(), add_special_tokens=False)["input_ids"]
    max_t = int(cfg.get("MAX_TARGET_TOKENS", max(384, cfg["MAX_NEW_TOKENS"])))
    if len(raw_t) <= max_t:
        return raw_t + [END_ID]
    # Không gắn END_ID nếu đáp án quá dài bị cắt bớt, tránh dạy mô hình dừng sớm giữa từ UTF-8!
    return raw_t[:max_t]


def encode_train_examples(rows, cfg):
    examples = []
    for r in rows:
        p_ids = encode_prompt_ids(r, cfg, is_train=True)
        t_ids = encode_target_ids(r["answer"], cfg)
        examples.append({"input_ids": p_ids + t_ids, "labels": [-100] * len(p_ids) + t_ids})
    lens = np.array([len(e["input_ids"]) for e in examples])
    print(f"Encoded {len(examples)} SFT examples | token lengths p50={np.median(lens):.0f}, p95={np.percentile(lens,95):.0f}, max={lens.max()}")
    return examples


def token_batches(examples, budget, seed):
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["input_ids"]))
    batches, cur, cur_max = [], [], 0
    for i in order:
        L = len(examples[i]["input_ids"])
        if cur and max(cur_max, L) * (len(cur) + 1) > budget:
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    random.Random(seed).shuffle(batches)
    return batches


def collate_on(examples, idx, dev):
    L = max(len(examples[i]["input_ids"]) for i in idx)
    ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
    lab = torch.full((len(idx), L), -100, dtype=torch.long)
    att = torch.zeros((len(idx), L), dtype=torch.long)
    for row_i, i in enumerate(idx):
        e = examples[i]
        n = len(e["input_ids"])
        ids[row_i, :n] = torch.tensor(e["input_ids"])
        lab[row_i, :n] = torch.tensor(e["labels"])
        att[row_i, :n] = 1
    return ids.to(dev), lab.to(dev), att.to(dev)


def _get_text_backbone(m):
    inner = getattr(m, "model", None)
    if inner is not None and getattr(inner, "language_model", None) is not None:
        return inner.language_model
    return getattr(m, "get_decoder", lambda: None)()


def _apply_lm_head(m, h):
    head = m.get_output_embeddings()
    logits = (F.linear(h, head.weight) if isinstance(head, nn.Embedding) else head(h)).float()
    cfg_m = getattr(m, "config", None)
    tcfg = getattr(cfg_m, "text_config", cfg_m)
    softcap = getattr(tcfg, "final_logit_softcapping", None) or getattr(cfg_m, "final_logit_softcapping", None)
    if softcap is not None:
        cap = float(softcap)
        logits = torch.tanh(logits / cap) * cap
    return logits


def answer_loss_on(m, ids, lab, att):
    '''Chỉ tính lm_head trên đúng các token đáp án (lab != -100), tiết kiệm hàng chục GB VRAM & hỗ trợ logit softcapping.'''
    decoder = _get_text_backbone(m)
    if decoder is not None and m.get_output_embeddings() is not None:
        hidden = decoder(input_ids=ids, attention_mask=att, use_cache=False)[0]
        target = lab[:, 1:]
        mask = target != -100
        logits = _apply_lm_head(m, hidden[:, :-1][mask])
        return F.cross_entropy(logits, target[mask])
    return m(input_ids=ids, attention_mask=att, labels=lab, use_cache=False).loss


training_log = []
TRAIN_SECONDS = 0.0

if CFG["TRAIN"] and CFG["TRAIN_STAGE"] == "sft":
    from concurrent.futures import ThreadPoolExecutor

    neft_handles = []
    if CFG["METHOD"] == "neftune":
        def _neft_hook(module, inputs, output):
            if module.training:
                dims = output.size(1) * output.size(2)
                emb_sc = getattr(module, "scalar_embed_scale", None)
                if emb_sc is None and hasattr(module, "embed_scale"):
                    _es = getattr(module, "embed_scale")
                    emb_sc = float(_es.item()) if torch.is_tensor(_es) else float(_es)
                mag = (CFG["NEFT_ALPHA"] / math.sqrt(dims)) * (float(emb_sc) if emb_sc is not None else 1.0)
                noise = torch.empty(output.shape, device=output.device, dtype=torch.float32).uniform_(-mag, mag)
                return (output.float() + noise).to(output.dtype)
            return output
        neft_handles.append(model.get_input_embeddings().register_forward_hook(_neft_hook))

    train_examples = encode_train_examples(train_rows, CFG)
    steps_per_epoch = len(token_batches(train_examples, CFG["TOKENS_PER_BATCH"], 0))
    total_steps = steps_per_epoch * CFG["NUM_EPOCHS"]
    if CFG["RUN_MODE"] == "smoke":
        total_steps = min(total_steps, CFG["SMOKE_MAX_STEPS"])

    optimizer = torch.optim.AdamW(lora_params, lr=CFG["LEARNING_RATE"], weight_decay=CFG["WEIGHT_DECAY"])
    warmup = max(1, int(total_steps * CFG["WARMUP_RATIO"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, total_steps)))),
    )

    train_reps = []
    if n_gpus(CFG["TRAIN_GPUS"]) > 1:
        train_reps = [make_replica(gi, CFG) for gi in range(1, n_gpus(CFG["TRAIN_GPUS"]))]
        sync_lora(model, train_reps)
        for gi, (rep_, dev_) in enumerate(train_reps, start=1):
            with torch.cuda.device(dev_):
                torch.cuda.manual_seed(CFG["SEED"] * 100 + gi)
            if CFG["GRADIENT_CHECKPOINTING"]:
                try:
                    rep_.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except Exception:
                    pass
            _set_model_use_cache(rep_, False)
            if CFG["METHOD"] == "neftune":
                neft_handles.append(rep_.get_input_embeddings().register_forward_hook(_neft_hook))
        print(f"Data-Parallel LoRA SFT enabled across {1 + len(train_reps)} GPUs!")

    main_lora_map = {n: p for n, p in model.named_parameters() if "lora_" in n}
    rep_lora_maps = [{n: p for n, p in rep_.named_parameters() if "lora_" in n} for rep_, _ in train_reps]

    step, t0 = 0, time.time()
    for epoch in range(1, CFG["NUM_EPOCHS"] + 1):
        model.train()
        for rep_, _ in train_reps:
            rep_.train()
        batches = token_batches(train_examples, CFG["TOKENS_PER_BATCH"], CFG["SEED"] * 1000 + epoch)
        ep_loss, ep_steps, ep_t0 = 0.0, 0, time.time()

        for bidx in batches:
            if step >= total_steps:
                break
            sub = [train_examples[i] for i in bidx]
            n_tok = sum(sum(1 for x in e["labels"] if x != -100) for e in sub)
            micro = token_batches(sub, CFG["MICRO_TOKENS"], 0)

            if train_reps:
                workers = [(model, DEVICE)] + train_reps
                shards = [micro[g :: len(workers)] for g in range(len(workers))]
                def _dp_worker(m_, d_, ms):
                    tot = 0.0
                    with torch.cuda.device(d_):
                        for mb in ms:
                            ids, lab, att = collate_on(sub, mb, d_)
                            m_tok = int((lab[:, 1:] != -100).sum())
                            loss = answer_loss_on(m_, ids, lab, att) * (m_tok / max(1, n_tok))
                            loss.backward()
                            tot += float(loss.detach())
                    return tot
                with ThreadPoolExecutor(len(workers)) as ex:
                    step_loss = sum(f.result() for f in [ex.submit(_dp_worker, m_, d_, ms) for (m_, d_), ms in zip(workers, shards) if ms])
                with torch.no_grad():
                    for rmap in rep_lora_maps:
                        for n, p in rmap.items():
                            if p.grad is not None:
                                g = p.grad.to(DEVICE)
                                if main_lora_map[n].grad is None:
                                    main_lora_map[n].grad = g
                                else:
                                    main_lora_map[n].grad.add_(g)
                                p.grad = None
            else:
                step_loss = 0.0
                for mb in micro:
                    ids, lab, att = collate_on(sub, mb, DEVICE)
                    m_tok = int((lab[:, 1:] != -100).sum())
                    loss = answer_loss_on(model, ids, lab, att) * (m_tok / max(1, n_tok))
                    loss.backward()
                    step_loss += float(loss.detach())

            torch.nn.utils.clip_grad_norm_(lora_params, CFG["MAX_GRAD_NORM"])
            optimizer.step()
            sched.step()
            optimizer.zero_grad(set_to_none=True)
            if train_reps:
                sync_lora(model, train_reps)

            ep_loss += step_loss
            ep_steps += 1
            step += 1
            if step == 1 or step % 25 == 0 or step == total_steps:
                el = (time.time() - t0) / 60
                eta = el / step * (total_steps - step)
                print(
                    f"TRAIN_PROGRESS epoch {epoch} step {step}/{total_steps} "
                    f"loss={ep_loss/ep_steps:.4f} lr={sched.get_last_lr()[0]:.2e} | {el:.1f}m elapsed, ETA {eta:.1f}m",
                    flush=True,
                )

        ep_sec = time.time() - ep_t0
        TRAIN_SECONDS += ep_sec
        training_log.append({"epoch": epoch, "optimizer_steps": step, "train_loss": ep_loss / max(1, ep_steps), "seconds": ep_sec})
        if step >= total_steps:
            break

    for h in neft_handles:
        h.remove()
    model.eval()
    _set_model_use_cache(model, True)
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    for rep_, _ in train_reps:
        rep_.eval()
        _set_model_use_cache(rep_, True)
        try:
            rep_.gradient_checkpointing_disable()
        except Exception:
            pass
    if train_reps and CFG["EVAL_MULTI_GPU"]:
        PRE_REPLICAS = train_reps[: max(0, n_gpus(CFG["GEN_GPUS"]) - 1)]
    del optimizer, train_reps, rep_lora_maps, main_lora_map
    gc.collect()
    torch.cuda.empty_cache()
    if CFG["SAVE_BEST_ADAPTER"] and CFG["RUN_MODE"] == "full":
        from safetensors.torch import save_file
        early_dir = Path(CFG["OUTPUT_ROOT"]) / "_trained_adapter"
        early_dir.mkdir(parents=True, exist_ok=True)
        save_file({n: p.detach().cpu().contiguous() for n, p in model.named_parameters() if "lora_" in n}, str(early_dir / "lora.safetensors"))
        print("Saved trained LoRA adapter at", early_dir / "lora.safetensors")
    unwrap_and_fold_lora(model)
    for rep_, _ in PRE_REPLICAS:
        unwrap_and_fold_lora(rep_)
    HAS_LORA_WEIGHTS = False
    print("Peak GPU VRAM during training (GB):", [round(torch.cuda.max_memory_allocated(i) / (1024**3), 2) for i in range(N_CUDA)])
"""
    ),
    md("## 6. Sinh Đáp án Đa GPU, MBR Decoding & Bộ Chấm điểm Chính thức (Layer-9 BERTScore)"),
    code(
        r"""
REPLICAS = None
if PRE_REPLICAS:
    REPLICAS = [(model, DEVICE)] + PRE_REPLICAS


def _clear_replicas():
    global REPLICAS
    if REPLICAS:
        REPLICAS.clear()
        REPLICAS = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        REPLICAS = None


def get_gen_replicas(cfg):
    global REPLICAS
    if REPLICAS is None:
        k = n_gpus(cfg["GEN_GPUS"]) if cfg["EVAL_MULTI_GPU"] else 1
        REPLICAS = [(model, DEVICE)]
        if k > 1:
            lora_cfg = CFG if HAS_LORA_WEIGHTS else None
            for gi in range(1, k):
                rep, dev = make_replica(gi, lora_cfg=lora_cfg)
                rep.eval()
                _set_model_use_cache(rep, True)
                if not HAS_LORA_WEIGHTS:
                    with torch.no_grad():
                        for p_dst, p_src in zip(rep.parameters(), model.parameters()):
                            p_dst.copy_(p_src.to(dev, p_dst.dtype))
                REPLICAS.append((rep, dev))
            if HAS_LORA_WEIGHTS:
                sync_lora(model, REPLICAS[1:])
        print(f"Inference active on {len(REPLICAS)} GPU(s):", [str(d) for _, d in REPLICAS])
    return REPLICAS


from transformers import LogitsProcessor, LogitsProcessorList


class MinPLogitsProcessor(LogitsProcessor):
    '''Nguyen et al. (ICLR 2025 Oral, arXiv:2407.01082): cắt đuôi động trong log-space (không cần softmax toàn từ điển).'''

    def __init__(self, min_p=0.06):
        self.min_p = float(min_p)
        self.log_min_p = math.log(self.min_p) if 0.0 < self.min_p < 1.0 else None

    def __call__(self, input_ids, scores):
        if self.log_min_p is None:
            return scores
        s_max = scores.max(dim=-1, keepdim=True).values
        return scores.masked_fill(scores < (s_max + self.log_min_p), float("-inf"))


class PromptSafeRepetitionPenaltyLogitsProcessor(LogitsProcessor):
    '''Chỉ phạt lặp trên phần token mới sinh input_ids[:, prompt_len:], tuyệt đối không phạt token trong prompt/exemplars!'''

    def __init__(self, prompt_len, penalty=1.06):
        self.prompt_len = int(prompt_len)
        self.penalty = float(penalty)

    def __call__(self, input_ids, scores):
        if self.penalty == 1.0 or input_ids.size(1) <= self.prompt_len:
            return scores
        gen_ids = input_ids[:, self.prompt_len :]
        score = torch.gather(scores, 1, gen_ids)
        score = torch.where(score < 0, score * self.penalty, score / self.penalty)
        return scores.scatter(1, gen_ids, score)


class MultiPeriodLoopStopperLogitsProcessor(LogitsProcessor):
    '''Chặn vòng lặp cụm từ đa chu kỳ (3x cho p=2..9, 2x cho p=10..max_period) hoàn toàn trên GPU (zero CPU sync, zero full_like).'''

    def __init__(self, prompt_len, max_period=36, stop_id=None):
        self.prompt_len = int(prompt_len)
        self.max_period = int(max_period)
        self.stop_id = stop_id

    def __call__(self, input_ids, scores):
        gen_len = input_ids.size(1) - self.prompt_len
        if gen_len < 6 or self.max_period < 2 or self.stop_id is None:
            return scores
        gen = input_ids[:, self.prompt_len :]
        looped = torch.zeros(input_ids.size(0), device=input_ids.device, dtype=torch.bool)
        for p in range(2, min(10, self.max_period + 1)):
            if gen_len >= 3 * p:
                a = gen[:, -p:]
                b = gen[:, -2 * p : -p]
                c = gen[:, -3 * p : -2 * p]
                looped = looped | ((a == b).all(dim=-1) & (b == c).all(dim=-1))
        for p in range(10, self.max_period + 1):
            if gen_len >= 2 * p:
                a = gen[:, -p:]
                b = gen[:, -2 * p : -p]
                looped = looped | (a == b).all(dim=-1)
        if tok.pad_token_id is not None:
            looped = looped & (gen[:, -1] != tok.pad_token_id)
        stop_idx = int(self.stop_id)
        looped = looped & (gen[:, -1] != stop_idx)
        orig_stop = scores[:, stop_idx].clone()
        out = scores.masked_fill(looped.unsqueeze(-1), float("-inf"))
        out[:, stop_idx] = torch.where(looped, torch.zeros_like(orig_stop), orig_stop)
        return out


class EOSMinLengthLogitsProcessor(LogitsProcessor):
    '''ChatML Soft EOS Horizon: phạt mềm CTRL (logit/p nếu >=0, logit*p nếu <0) chỉ trên STOP_IDS trước ngưỡng row_min_new_tok.'''

    def __init__(self, prompt_len, min_new_tokens_per_row, stop_ids, penalty=1.07):
        self.prompt_len = int(prompt_len)
        if isinstance(min_new_tokens_per_row, (int, float)):
            self.min_new_list = [max(0, int(min_new_tokens_per_row))]
            self._is_scalar = True
        else:
            self.min_new_list = [max(0, int(x)) for x in min_new_tokens_per_row]
            self._is_scalar = False
        self.max_min_new = max(self.min_new_list) if self.min_new_list else 0
        self.stop_ids = sorted({int(s) for s in stop_ids if isinstance(s, int) and int(s) >= 0})
        self.penalty = float(penalty)
        self._cached_key = None
        self._min_t = None
        self._stop_t = None

    def __call__(self, input_ids, scores):
        if self.penalty <= 1.0 or self.max_min_new <= 0 or not self.stop_ids:
            return scores
        cur_new = input_ids.size(1) - self.prompt_len
        if cur_new >= self.max_min_new:
            return scores
        B = scores.size(0)
        bsz = len(self.min_new_list)
        key = (scores.device, B, scores.size(1))
        if self._cached_key != key:
            if self._is_scalar:
                base_t = torch.full((B,), self.min_new_list[0], device=scores.device, dtype=torch.long)
            else:
                base_t = torch.tensor(self.min_new_list, device=scores.device, dtype=torch.long)
                if B != bsz and bsz > 0 and B % bsz == 0:
                    base_t = base_t.repeat_interleave(B // bsz)
            valid_stops = [s for s in self.stop_ids if s < scores.size(1)]
            self._min_t = base_t
            self._stop_t = torch.tensor(valid_stops, device=scores.device, dtype=torch.long)
            self._cached_key = key
        if self._stop_t.numel() == 0:
            return scores
        active = (cur_new < self._min_t).unsqueeze(1)
        stop_logits = scores.index_select(1, self._stop_t)
        penalized = torch.where(stop_logits < 0, stop_logits * self.penalty, stop_logits / self.penalty)
        updated = torch.where(active, penalized, stop_logits).to(scores.dtype)
        out = scores.clone()
        out.index_copy_(1, self._stop_t, updated)
        return out


_TOK_PER_WORD_CACHE = {}
_EMPIRICAL_BPE_TOK_PER_WORD = {"as": 7.50, "bn": 7.12, "hi": 4.85, "en": 1.35}


def _tok_per_word_ratio(lang):
    tok_obj = globals().get("tok")
    cache_key = (id(tok_obj), lang)
    if cache_key in _TOK_PER_WORD_CACHE:
        return _TOK_PER_WORD_CACHE[cache_key]
    ratio = float(_EMPIRICAL_BPE_TOK_PER_WORD.get(lang, 1.35))
    pool = globals().get("train_all") or []
    if callable(tok_obj) and pool:
        ratios = []
        for r in pool:
            if r.get("lang") != lang:
                continue
            ans = str(r.get("answer") or "").strip()
            if lang == "as":
                ans = ans.replace("\u09b0", "\u09f0")
            nw = len(unicode_word_tokens(ans))
            if 15 <= nw <= 45:
                try:
                    nt = len(tok_obj(ans, add_special_tokens=False)["input_ids"])
                    if nt > 0:
                        ratios.append(nt / nw)
                except Exception:
                    break
                if len(ratios) >= 48:
                    break
        if ratios:
            ratio = float(np.median(ratios))
    _TOK_PER_WORD_CACHE[cache_key] = max(1.0, ratio)
    return _TOK_PER_WORD_CACHE[cache_key]


def _row_min_new_tokens(row, cfg, cur_max_new=None):
    eos_tok_map = cfg.get("EOS_MIN_NEW_TOKENS_BY_REGION") or {}
    eos_word_map = cfg.get("EOS_MIN_WORDS_BY_REGION") or {}
    if not eos_tok_map and not eos_word_map:
        return 0
    lang = row["lang"]
    reg = row.get("region", "")
    rk = f"{lang}_{reg}"
    raw_min = int(eos_tok_map.get(rk, eos_tok_map.get(lang, 0)) or 0)
    if raw_min <= 0 and eos_word_map:
        min_w = int(eos_word_map.get(rk, eos_word_map.get(lang, 0)) or 0)
        if min_w > 0:
            raw_min = int(round(min_w * _tok_per_word_ratio(lang)))
    if raw_min <= 0:
        return 0
    q_clean = str(row.get("question") or "").strip()
    if not q_clean:
        return 0
    if lang == "as":
        q_clean = q_clean.replace("\u09b0", "\u09f0")
    nf_fn = globals().get("_is_narrow_factoid")
    if callable(nf_fn) and nf_fn(q_clean, lang, row.get("category", "")):
        return 0
    if cur_max_new is not None:
        raw_min = min(raw_min, max(0, int(cur_max_new) - 8))
    return max(0, raw_min)


def _decode_gen_ids(seq_1d):
    g_ids = seq_1d.tolist() if hasattr(seq_1d, "tolist") else list(seq_1d)
    _stop_set = set(STOP_IDS)
    for cut_k, tid in enumerate(g_ids):
        if tid in _stop_set:
            g_ids = g_ids[:cut_k]
            break
    if globals().get("_THOUGHT_END_IDS"):
        _th_set = globals()["_THOUGHT_END_IDS"]
        last_th = -1
        for pos_k, tid in enumerate(g_ids):
            if tid in _th_set:
                last_th = pos_k
        if last_th >= 0:
            g_ids = g_ids[last_th + 1 :]
    return tok.decode(g_ids, skip_special_tokens=True)


@torch.no_grad()
def generate_shard(rows, encoded, cfg, n_samples=0, m=None, dev=None, temp_override=None, min_p_override=None, top_p_override=None):
    m = model if m is None else m
    dev = DEVICE if dev is None else dev
    lang_max_map = cfg.get("MAX_NEW_TOKENS_BY_LANG") or {}
    def _row_max_new(idx_i):
        return int(lang_max_map.get(rows[idx_i]["lang"], cfg["MAX_NEW_TOKENS"]))
    order = sorted(range(len(rows)), key=lambda idx_i: (_row_max_new(idx_i), len(encoded[idx_i])))
    outputs = [None] * len(rows)
    per = max(1, n_samples)
    temp_val = float(cfg["SAMPLE_TEMPERATURE"] if temp_override is None else temp_override)
    min_p_val = float(cfg.get("SAMPLE_MIN_P", 0.0) if min_p_override is None else min_p_override)
    top_p_val = float(cfg["SAMPLE_TOP_P"] if top_p_override is None else top_p_override)
    prompt_safe_rep = bool(cfg.get("PROMPT_SAFE_REP_PENALTY", True))
    hf_rep_pen = 1.0 if prompt_safe_rep else float(cfg["REPETITION_PENALTY"])
    loop_max_p = int(cfg.get("LOOP_STOPPER_MAX_PERIOD", 36))
    i = 0
    while i < len(order):
        cur_max_new = _row_max_new(order[i])
        same_cap = []
        for cand_j in order[i : i + cfg["GEN_MAX_BATCH"]]:
            if _row_max_new(cand_j) != cur_max_new:
                break
            same_cap.append(cand_j)
        budget = cfg["SAMPLE_TOKENS_PER_BATCH"] if n_samples else cfg["GEN_TOKENS_PER_BATCH"]
        bsz = 1
        for k_cand in range(2, len(same_cap) + 1):
            if k_cand * per * (len(encoded[same_cap[k_cand - 1]]) + cur_max_new) > budget:
                break
            bsz = k_cand
        idx = same_cap[:bsz]
        L = max(len(encoded[j]) for j in idx)
        ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r_i, j in enumerate(idx):
            e = encoded[j]
            ids[r_i, L - len(e) :] = torch.tensor(e)
            att[r_i, L - len(e) :] = 1

        lps = []
        if prompt_safe_rep and float(cfg["REPETITION_PENALTY"]) != 1.0:
            lps.append(PromptSafeRepetitionPenaltyLogitsProcessor(L, cfg["REPETITION_PENALTY"]))
        eos_soft_pen = float(cfg["EOS_PENALTY"]) if float(cfg.get("EOS_PENALTY", 1.0)) > 1.0 else float(cfg.get("EOS_SOFT_PENALTY", 1.07))
        if eos_soft_pen > 1.0 and ((cfg.get("EOS_MIN_NEW_TOKENS_BY_REGION") or {}) or (cfg.get("EOS_MIN_WORDS_BY_REGION") or {})):
            row_mins = [_row_min_new_tokens(rows[j], cfg, cur_max_new=cur_max_new) for j in idx]
            if any(m_tok > 0 for m_tok in row_mins):
                lps.append(EOSMinLengthLogitsProcessor(L, row_mins, STOP_IDS, eos_soft_pen))
        if loop_max_p >= 2 and END_ID is not None:
            lps.append(MultiPeriodLoopStopperLogitsProcessor(L, loop_max_p, END_ID))
        if n_samples > 0 and min_p_val > 0.0:
            lps.append(MinPLogitsProcessor(min_p_val))
        lp_list = LogitsProcessorList(lps) if lps else None

        if n_samples > 0:
            chunk = n_samples if len(idx) > 1 else max(1, min(n_samples, budget // max(1, L + cur_max_new)))
            parts = []
            for s0 in range(0, n_samples, chunk):
                k = min(chunk, n_samples - s0)
                gen_kw = dict(
                    input_ids=ids.to(dev),
                    attention_mask=att.to(dev),
                    max_new_tokens=cur_max_new,
                    do_sample=True,
                    temperature=temp_val,
                    top_p=(1.0 if min_p_val > 0.0 else top_p_val),
                    top_k=0,
                    repetition_penalty=hf_rep_pen,
                    num_return_sequences=k,
                    eos_token_id=STOP_IDS,
                    pad_token_id=tok.pad_token_id,
                    use_cache=True,
                )
                if lp_list is not None:
                    gen_kw["logits_processor"] = lp_list
                out = m.generate(**gen_kw)
                parts.append([[_decode_gen_ids(out[r_i * k + s, L:]) for s in range(k)] for r_i in range(len(idx))])
                del out
            for r_i, j in enumerate(idx):
                outputs[j] = [t for p in parts for t in p[r_i]]
        else:
            gen_kw = dict(
                input_ids=ids.to(dev),
                attention_mask=att.to(dev),
                max_new_tokens=cur_max_new,
                do_sample=False,
                repetition_penalty=hf_rep_pen,
                eos_token_id=STOP_IDS,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
            if lp_list is not None:
                gen_kw["logits_processor"] = lp_list
            out = m.generate(**gen_kw)
            for r_i, j in enumerate(idx):
                outputs[j] = _decode_gen_ids(out[r_i, L:])
            del out
        i += len(idx)
    assert all(x is not None for x in outputs), f"generate_shard bug: {sum(x is None for x in outputs)} None outputs!"
    return outputs


def generate_all(rows, cfg, n_samples=0, temp_override=None, min_p_override=None, top_p_override=None, encoded_override=None):
    if not rows:
        return []
    tok.padding_side = "left"
    encoded = encoded_override if encoded_override is not None else [encode_prompt_ids(r, cfg) for r in rows]
    reps = get_gen_replicas(cfg)
    t0 = time.time()
    if len(reps) == 1:
        res = generate_shard(
            rows, encoded, cfg, n_samples=n_samples, m=reps[0][0], dev=reps[0][1],
            temp_override=temp_override, min_p_override=min_p_override, top_p_override=top_p_override,
        )
    else:
        from concurrent.futures import ThreadPoolExecutor
        shards = [list(range(g, len(rows), len(reps))) for g in range(len(reps))]
        def _worker(sh, m_, d_):
            with torch.cuda.device(d_):
                return generate_shard(
                    [rows[j] for j in sh], [encoded[j] for j in sh], cfg, n_samples=n_samples, m=m_, dev=d_,
                    temp_override=temp_override, min_p_override=min_p_override, top_p_override=top_p_override,
                )
        with ThreadPoolExecutor(len(reps)) as ex:
            futs = [ex.submit(_worker, sh, m_, d_) for sh, (m_, d_) in zip(shards, reps) if sh]
            parts = [f.result() for f in futs]
        res = [None] * len(rows)
        for sh, out in zip([s for s in shards if s], parts):
            for j, val in zip(sh, out):
                res[j] = val
    assert all(x is not None for x in res), f"generate_all bug: {sum(x is None for x in res)} None outputs!"
    print(f"Generated {len(rows)} items (n_samples={n_samples}, T={temp_override or cfg['SAMPLE_TEMPERATURE']}) across {len(reps)} GPU(s) in {(time.time()-t0)/60:.1f}m", flush=True)
    return res


OFFICIAL_ENCODERS = {
    "bn": ("csebuetnlp/banglabert", 9, True),
    "en": ("bert-base-uncased", 9, False),
    "hi": ("ai4bharat/IndicBERTv2-MLM-only", 9, False),
    "as": ("ai4bharat/IndicBERTv2-MLM-only", 9, False),
}

_INTERROGATIVE_STOPS = frozenset(
    {
        "what", "who", "when", "where", "why", "how", "which", "whose", "whom",
        "is", "are", "was", "were", "do", "does", "did", "can", "could", "should", "would",
        "the", "a", "an", "in", "of", "to", "for", "on", "at", "by", "with", "from",
        "কি", "কী", "কে", "কেন", "কবে", "কোথায়", "কিভাবে", "কীভাবে", "কোন", "কত", "কয়টি", "কোনটি", "কাকে",
        "কিমান", "কেতিয়া", "কিয়", "কেনেকৈ", "কাক", "কোনটো", "কোনখন", "কেইটা",
        "क्या", "कौन", "कब", "कहाँ", "क्यों", "कैसे", "कितने", "कितनी", "कितना", "किस", "किसे", "है", "हैं", "था", "थे",
    }
)


def lcs_rouge_l(cand, ref):
    ct, rt = unicode_word_tokens(cand), unicode_word_tokens(ref)
    if not ct or not rt:
        return 0.0
    m, n = len(ct), len(rt)
    dp = [0] * (n + 1)
    for a in ct:
        prev = 0
        for j, b in enumerate(rt, start=1):
            tmp = dp[j]
            dp[j] = prev + 1 if a == b else (dp[j] if dp[j] >= dp[j - 1] else dp[j - 1])
            prev = tmp
    lcs = dp[n]
    return (2.0 * lcs / (m + n)) if lcs else 0.0


def _question_subject_tokens(q_text, lang, cfg):
    q_s = str(q_text or "").strip()
    if not q_s:
        return set()
    if cfg.get("AS_ORTHO_FIX") and lang == "as":
        q_s = q_s.replace("\u09b0", "\u09f0")
    all_t = [t for t in unicode_word_tokens(q_s) if len(t) >= 2 or any(ch.isdigit() for ch in t)]
    subj = {t for t in all_t if t not in _INTERROGATIVE_STOPS}
    return subj if subj else set(all_t)


def _offdiag_midranks(mat_2d, mask_2d):
    vals = mat_2d[mask_2d]
    n_v = vals.numel()
    out = torch.zeros_like(mat_2d)
    if n_v <= 1:
        return out
    gt = (vals.unsqueeze(1) > vals.unsqueeze(0)).float().sum(dim=1)
    eq = (vals.unsqueeze(1) == vals.unsqueeze(0)).float().sum(dim=1) - 1.0
    out[mask_2d] = (gt + 0.5 * eq) / float(n_v - 1)
    return out


@torch.no_grad()
def cultura_mbr_select_lang(cand_lists_lang, rows_lang, lang, cfg):
    '''Vectorized Cached-Embedding Layer-9 CULTURA-MBR (hỗ trợ cả raw F_beta và RankAvg + CBMBR Centroid).'''
    repo, layer, norm_bn = OFFICIAL_ENCODERS[lang]
    _sc_obj = None
    try:
        from scorer.bertscore import get_scorer
        _sc_obj = get_scorer(lang=lang, batch_size=cfg["SCORER_BATCH_SIZE"], device="cuda")
        etok, emdl = _sc_obj._scorer._tokenizer, _sc_obj._scorer._model.eval()
    except Exception:
        from transformers import AutoModel, AutoTokenizer as _AT
        local_root = os.environ.get("BLP27_MODEL_DIR")
        mpath = str(Path(local_root) / repo) if local_root and (Path(local_root) / repo / "config.json").exists() else repo
        etok = _AT.from_pretrained(mpath)
        emdl = AutoModel.from_pretrained(mpath).to("cuda").eval()
        model_limit = getattr(emdl.config, "max_position_embeddings", 512)
        if etok.model_max_length is None or etok.model_max_length > min(512, model_limit):
            etok.model_max_length = min(512, model_limit)

    prep_lists, uniq_map, uniq_texts = [], {}, []
    for cands in cand_lists_lang:
        row_ids = []
        for c in cands:
            s = _BN_NORM(c.strip()) if (norm_bn and _BN_NORM and c.strip()) else c.strip()
            if not s:
                row_ids.append(-1)
            else:
                if s not in uniq_map:
                    uniq_map[s] = len(uniq_texts)
                    uniq_texts.append(s)
                row_ids.append(uniq_map[s])
        prep_lists.append(row_ids)

    emb_cache = [None] * len(uniq_texts)
    bsz = max(64, cfg["SCORER_BATCH_SIZE"] * 2)
    order = sorted(range(len(uniq_texts)), key=lambda i: len(uniq_texts[i]))
    for st in range(0, len(order), bsz):
        idx_chunk = order[st : st + bsz]
        enc = etok([uniq_texts[i] for i in idx_chunk], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
        h9 = F.normalize(emdl(**enc, output_hidden_states=True).hidden_states[layer].float(), dim=-1)
        lens = enc["attention_mask"].sum(dim=-1).tolist()
        for b_i, u_idx in enumerate(idx_chunk):
            lc = int(lens[b_i])
            emb_cache[u_idx] = h9[b_i, 1 : lc - 1].to(torch.float16) if lc > 2 else None
        del enc, h9

    reg_beta_map = cfg.get("MBR_BETA_BY_REGION") or {}
    lang_beta_map = cfg.get("MBR_BETA_BY_LANG") or {}
    short_beta = float(cfg.get("MBR_SHORT_FACTOID_BETA", 0.95))
    rho = float(cfg.get("MBR_POWER", 1.0))
    greedy_w = float(cfg.get("MBR_GREEDY_WEIGHT", 1.0))
    util_mode = str(cfg.get("MBR_UTILITY_MODE", "raw"))
    w_lex = float(cfg.get("MBR_LEX_WEIGHT", 0.12))
    c_bonus = float(cfg.get("MBR_CENTROID_BONUS", 0.0))
    fb_str = NON_EMPTY_FALLBACK[lang]

    chosen = []
    for row, cands, u_ids in zip(rows_lang, cand_lists_lang, prep_lists):
        K = len(cands)
        valid = [u_idx >= 0 and emb_cache[u_idx] is not None for u_idx in u_ids]
        if not any(valid):
            chosen.append(cands[0])
            continue
        tok_lists = [unicode_word_tokens(c) for c in cands]
        word_lens = [len(tl) for tl in tok_lists]
        rep3_vals = [_rep3(c) for c in cands]
        soks = [script_ok(c, lang) for c in cands]
        valid_ref = [
            ok_e and sok and (r3 < 0.32) and (c.strip() != fb_str)
            for ok_e, sok, r3, c in zip(valid, soks, rep3_vals, cands)
        ]
        clean_lens = [word_lens[b] for b, ok_r in enumerate(valid_ref) if ok_r]
        med_len = float(np.median(clean_lens if clean_lens else word_lens))

        reg_key = f"{lang}_{row['region']}"
        if med_len <= 16.0 or row.get("category") == "names":
            beta_row = short_beta
        elif reg_key in reg_beta_map:
            beta_row = float(reg_beta_map[reg_key])
        elif lang in lang_beta_map:
            beta_row = float(lang_beta_map[lang])
        else:
            beta_row = float(cfg.get("MBR_BETA", 1.0))
        beta_sq = beta_row ** 2

        L_max = max(emb_cache[u_idx].size(0) for u_idx, ok in zip(u_ids, valid) if ok)
        d = next(emb_cache[u_idx].size(1) for u_idx, ok in zip(u_ids, valid) if ok)
        pad_e = torch.zeros((K, L_max, d), device="cuda", dtype=torch.float16)
        mask_e = torch.zeros((K, L_max), device="cuda", dtype=torch.bool)
        for a, (u_idx, ok) in enumerate(zip(u_ids, valid)):
            if ok:
                t = emb_cache[u_idx]
                pad_e[a, : t.size(0)] = t
                mask_e[a, : t.size(0)] = True

        sim = torch.einsum("ald,bmd->ablm", pad_e, pad_e).float()
        sim.masked_fill_(~mask_e.unsqueeze(0).unsqueeze(2), -1e9)
        max_sim = sim.max(dim=-1).values * mask_e.unsqueeze(1)
        P_mat = max_sim.sum(dim=-1) / mask_e.sum(dim=-1).clamp(min=1).unsqueeze(1)
        v_mask = torch.tensor(valid, device="cuda")
        P_mat = P_mat * (v_mask.unsqueeze(1) & v_mask.unsqueeze(0))
        R_mat = P_mat.T

        denom = (beta_sq * P_mat + R_mat).clamp(min=1e-8)
        U_bs = torch.where((P_mat + R_mat) > 0, (1.0 + beta_sq) * P_mat * R_mat / denom, torch.zeros_like(P_mat))

        ref_weights = torch.ones(K, device="cuda")
        ref_weights[0] = greedy_w
        for b_i, ok_r in enumerate(valid_ref):
            if not ok_r:
                ref_weights[b_i] = 0.0
        if float(ref_weights.sum().item()) <= 1e-6:
            ref_weights = torch.tensor([greedy_w if b_i == 0 else 1.0 for b_i in range(K)], device="cuda") * v_mask.float()
        if float(ref_weights.sum().item()) <= 1e-6:
            chosen.append(cands[0])
            continue

        if util_mode == "rank_centroid" and K >= 2:
            f1_den = (P_mat + R_mat).clamp(min=1e-8)
            F1_mat = torch.where((P_mat + R_mat) > 0, 2.0 * P_mat * R_mat / f1_den, torch.zeros_like(P_mat))
            vr_mask = ref_weights > 0
            eye_m = torch.eye(K, device="cuda", dtype=torch.bool)
            off_mask = (~eye_m) & v_mask.unsqueeze(1) & vr_mask.unsqueeze(0)
            if int(off_mask.sum().item()) >= 2:
                q_subj = _question_subject_tokens(row.get("question", ""), lang, cfg)
                q_rec = [
                    (len(set(tl) & q_subj) / len(q_subj)) if q_subj else 0.0
                    for tl in tok_lists
                ]
                L_cpu = torch.zeros((K, K), dtype=torch.float32)
                for a_i in range(K):
                    if not valid[a_i]:
                        continue
                    for b_i in range(a_i + 1, K):
                        if not valid[b_i]:
                            continue
                        rl_v = lcs_rouge_l(cands[a_i], cands[b_i])
                        if q_subj:
                            L_cpu[a_i, b_i] = 0.60 * rl_v + 0.40 * q_rec[a_i]
                            L_cpu[b_i, a_i] = 0.60 * rl_v + 0.40 * q_rec[b_i]
                        else:
                            L_cpu[a_i, b_i] = rl_v
                            L_cpu[b_i, a_i] = rl_v
                L_mat = L_cpu.to("cuda")
                R_bs = _offdiag_midranks(U_bs, off_mask)
                R_lex = _offdiag_midranks(L_mat, off_mask)
                U_mat = (1.0 - w_lex) * R_bs + w_lex * R_lex
                U_mat = torch.where(eye_m & v_mask.unsqueeze(1), torch.ones_like(U_mat), U_mat)
            else:
                U_mat = U_bs
            if rho != 1.0:
                U_mat = U_mat.clamp(min=0.0).pow(rho)
            # CBMBR (arXiv:2402.11197) clone deduplication + centroid reweighting:
            # dampen near-duplicate surface clones (F1 >= 0.95 & lexical Jaccard >= 0.85) before computing centroid mass
            tok_sets = [set(tl) for tl in tok_lists]
            clone_mult = torch.ones(K, device="cuda", dtype=torch.float32)
            for b_i in range(K):
                if not valid_ref[b_i]:
                    continue
                c_cnt = 0.0
                sb = tok_sets[b_i]
                for a_i in range(K):
                    if not valid_ref[a_i]:
                        continue
                    sa = tok_sets[a_i]
                    u_sz = len(sa | sb)
                    jacc = (len(sa & sb) / u_sz) if u_sz > 0 else 1.0
                    if jacc >= 0.85 and float(F1_mat[a_i, b_i].item()) >= 0.95:
                        c_cnt += 1.0
                clone_mult[b_i] = max(1.0, c_cnt) ** 0.75
            ref_weights = ref_weights / clone_mult
            if bool(vr_mask.any().item()) and float(ref_weights.sum().item()) > 1e-6:
                w_dedup = ref_weights / ref_weights.sum()
                cent_j = (F1_mat * w_dedup.unsqueeze(1)).sum(dim=0)
                mean_cent = cent_j[vr_mask].mean().clamp(min=1e-6)
                cent_norm = (cent_j / mean_cent).clamp(min=0.05)
                ref_weights = ref_weights * cent_norm
        else:
            U_mat = U_bs
            if rho != 1.0:
                U_mat = U_mat.clamp(min=0.0).pow(rho)

        exp_util = (U_mat * ref_weights.unsqueeze(0)).sum(dim=1) / ref_weights.sum()
        if util_mode == "rank_centroid" and K >= 2 and c_bonus > 0.0 and bool(vr_mask.any().item()):
            c_vals = cent_j[v_mask]
            if c_vals.numel() > 1:
                c_gt = (c_vals.unsqueeze(1) > c_vals.unsqueeze(0)).float().sum(dim=1)
                c_eq = (c_vals.unsqueeze(1) == c_vals.unsqueeze(0)).float().sum(dim=1) - 1.0
                c_rk = torch.zeros_like(cent_j)
                c_rk[v_mask] = (c_gt + 0.5 * c_eq) / float(c_vals.numel() - 1)
                exp_util = exp_util + c_bonus * c_rk

        for a, c in enumerate(cands):
            if (
                not valid[a]
                or not soks[a]
                or rep3_vals[a] >= 0.32
                or (med_len >= 12.0 and word_lens[a] < 0.50 * med_len)
                or (med_len <= 16.0 and word_lens[a] > max(26.0, 1.75 * med_len))
            ):
                exp_util[a] = -1.0

        best_a = int(exp_util.argmax().item())
        chosen.append(cands[best_a] if exp_util[best_a] >= 0 else cands[0])

    _sc_obj = None
    del emdl, emb_cache
    gc.collect()
    torch.cuda.empty_cache()
    return chosen


def _sample_single_view(sub_rows, cfg, n_req, seed_offset=0, encoded_override=None):
    torch.manual_seed(cfg["SEED"] + 777 + n_req + seed_offset)
    if cfg.get("SAMPLE_MODE") == "three_tier_minp" and n_req >= 2:
        if n_req >= 4 or seed_offset > 0:
            n1 = n_req // 2
            n2 = n_req - n1
            raw_t1 = generate_all(sub_rows, cfg, n_samples=n1, temp_override=0.55, min_p_override=0.08, encoded_override=encoded_override)
            torch.manual_seed(cfg["SEED"] + 1777 + n_req + seed_offset)
            raw_t2 = generate_all(sub_rows, cfg, n_samples=n2, temp_override=0.85, min_p_override=0.05, encoded_override=encoded_override)
            return [a + b for a, b in zip(raw_t1, raw_t2)]
    return generate_all(sub_rows, cfg, n_samples=n_req, encoded_override=encoded_override)


def predict_split(rows, cfg):
    '''Sinh dự đoán cho một tập (dev hoặc dev_test) theo DECODE_MODE (hỗ trợ SAMPLE_N_BY_LANG & MBR_MULTIVIEW_AS / MBR_MULTIVIEW_LANGS).'''
    _ca_accepts_cfg = "cfg" in getattr(getattr(clean_answer, "__code__", None), "co_varnames", ())
    def _clean_one(txt, r):
        return clean_answer(txt, r["lang"], row=r, cfg=cfg) if _ca_accepts_cfg else clean_answer(txt, r["lang"], row=r)
    greedy_raw = generate_all(rows, cfg, n_samples=0)
    greedy_clean = [_clean_one(t, r) for r, t in zip(rows, greedy_raw)]
    if cfg["DECODE_MODE"] == "greedy":
        return greedy_clean, [[c] for c in greedy_clean]

    n_by_lang = cfg.get("SAMPLE_N_BY_LANG") or {}
    mv_langs = set(cfg.get("MBR_MULTIVIEW_LANGS") or [])
    if cfg.get("MBR_MULTIVIEW_AS", False):
        mv_langs.add("as")
    low_bm25_thr = float(cfg.get("MBR_MULTIVIEW_LOW_BM25", 0.0)) if cfg.get("MBR_MULTIVIEW_AS", False) else 0.0
    ex_bank_cur = globals().get("EXEMPLAR_BANK")
    groups_std = defaultdict(list)
    groups_mv = defaultdict(list)
    for idx, r in enumerate(rows):
        n_req = int(n_by_lang.get(r["lang"], cfg["SAMPLE_N"]))
        if cfg["RUN_MODE"] == "smoke":
            n_req = min(n_req, 6)
        use_mv = (r["lang"] in mv_langs) and (n_req >= 2)
        if (not use_mv) and low_bm25_thr > 0.0 and n_req >= 3 and ex_bank_cur is not None and int(cfg.get("EXEMPLAR_K", 0)) >= 2:
            top1_ex = ex_bank_cur.retrieve(r, top_k=1, is_train=False, return_scores=True)
            if top1_ex and float(top1_ex[0][1]) < low_bm25_thr:
                use_mv = True
        if use_mv:
            groups_mv[(r["lang"], n_req)].append(idx)
        else:
            groups_std[n_req].append(idx)

    sampled_raw = [[] for _ in rows]
    for n_req, g_idxs in sorted(groups_std.items()):
        if n_req <= 0:
            continue
        sub_rows = [rows[idx] for idx in g_idxs]
        sub_sampled = _sample_single_view(sub_rows, cfg, n_req, seed_offset=0)
        for idx, ss in zip(g_idxs, sub_sampled):
            sampled_raw[idx] = ss

    k_views_cfg = list(cfg.get("MBR_MULTIVIEW_K_VIEWS") or [])
    for (lg_mv, n_req), g_idxs in sorted(groups_mv.items()):
        sub_rows = [rows[idx] for idx in g_idxs]
        base_k = int(cfg.get("EXEMPLAR_K", 2))
        nv0 = (n_req + 2) // 3 if n_req >= 3 else 1
        nv1 = (n_req + 1) // 3 if n_req >= 3 else (n_req - nv0)
        nv2 = n_req - nv0 - nv1
        if len(k_views_cfg) >= 3:
            view_specs = [
                (0, {**cfg, "EXEMPLAR_K": int(k_views_cfg[0]), "EXEMPLAR_SWAP": False}, nv0),
                (1, {**cfg, "EXEMPLAR_K": int(k_views_cfg[1]), "EXEMPLAR_SWAP": False}, nv1),
                (2, {**cfg, "EXEMPLAR_K": int(k_views_cfg[2]), "EXEMPLAR_SWAP": False}, nv2),
            ]
        else:
            view_specs = [
                (0, {**cfg, "EXEMPLAR_SWAP": False}, nv0),
                (1, {**cfg, "EXEMPLAR_K": max(2, base_k), "EXEMPLAR_SWAP": True}, nv1),
                (2, {**cfg, "EXEMPLAR_K": max(0, base_k - 1), "EXEMPLAR_SWAP": False}, nv2),
            ]
        view_parts = [[] for _ in sub_rows]
        for v_i, v_cfg, nv in view_specs:
            if nv <= 0:
                continue
            enc_v = [encode_prompt_ids(r, v_cfg) for r in sub_rows]
            part_v = _sample_single_view(sub_rows, v_cfg, nv, seed_offset=(100 * (v_i + 1)), encoded_override=enc_v)
            for r_i, pv in enumerate(part_v):
                view_parts[r_i].extend(pv)
        print(f"Multi-view MBR sampled {len(sub_rows)} '{lg_mv}' rows across 3 prompt views (normal/swap/top1 counts={[nv0, nv1, nv2]})", flush=True)
        for idx, ss in zip(g_idxs, view_parts):
            sampled_raw[idx] = ss

    cand_lists = [
        [g] + [_clean_one(s, r) for s in ss]
        for r, g, ss in zip(rows, greedy_clean, sampled_raw)
    ]

    if cfg["DECODE_MODE"] == "mbr_token":
        def _tok_f1(a, b):
            ta, tb = unicode_word_tokens(a), unicode_word_tokens(b)
            if not ta or not tb:
                return 0.0
            ov = sum((Counter(ta) & Counter(tb)).values())
            return (2.0 * ov / (len(ta) + len(tb))) if ov else 0.0
        chosen = []
        for cands in cand_lists:
            scores = [sum(_tok_f1(c, o) for k, o in enumerate(cands) if k != i) for i, c in enumerate(cands)]
            chosen.append(cands[int(np.argmax(scores))])
        return chosen, cand_lists

    t_mbr = time.time()
    chosen = list(greedy_clean)
    for lg in sorted({r["lang"] for r in rows}):
        lg_indices = [idx for idx, r in enumerate(rows) if r["lang"] == lg]
        lg_cands = [cand_lists[idx] for idx in lg_indices]
        lg_rows = [rows[idx] for idx in lg_indices]
        lg_sel = cultura_mbr_select_lang(lg_cands, lg_rows, lg, cfg)
        for idx, ans in zip(lg_indices, lg_sel):
            chosen[idx] = ans
    print(f"Vectorized Layer-9 CULTURA-MBR ({cfg.get('MBR_UTILITY_MODE', 'raw')}) selected {len(rows)} answers in {time.time()-t_mbr:.1f}s", flush=True)
    return chosen, cand_lists


def build_lang_bertscorer(lang, batch_size=32):
    '''Dùng `scorer.bertscore.get_scorer` chính thức nếu có; fallback sang Pure-PyTorch Layer-9 BERTScore tương đương số học.'''
    try:
        from scorer.bertscore import get_scorer
        sc = get_scorer(lang=lang, batch_size=batch_size, device="cuda")
        return lambda cands, refs: sc.score(cands, refs)
    except Exception as err:
        print(f"[Scorer fallback cho {lang}]: {err}")
        from transformers import AutoModel, AutoTokenizer as _AT
        repo, layer, norm_bn = OFFICIAL_ENCODERS[lang]
        local_root = os.environ.get("BLP27_MODEL_DIR")
        mpath = str(Path(local_root) / repo) if local_root and (Path(local_root) / repo / "config.json").exists() else repo
        etok = _AT.from_pretrained(mpath)
        emdl = AutoModel.from_pretrained(mpath).to("cuda").eval()

        @torch.no_grad()
        def _pure_layer9(cands, refs):
            P_all, R_all, F_all = [0.0] * len(cands), [0.0] * len(cands), [0.0] * len(cands)
            cs = [(_BN_NORM(c.strip()) if (norm_bn and _BN_NORM and c.strip()) else c.strip()) for c in cands]
            rs = [(_BN_NORM(r.strip()) if (norm_bn and _BN_NORM and r.strip()) else r.strip()) for r in refs]
            keep = [i for i, (c, r) in enumerate(zip(cs, rs)) if c and r]
            for st in range(0, len(keep), batch_size):
                 chunk = keep[st : st + batch_size]
                 ec = etok([cs[i] for i in chunk], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
                 er = etok([rs[i] for i in chunk], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
                 hc = F.normalize(emdl(**ec, output_hidden_states=True).hidden_states[layer], dim=-1)
                 hr = F.normalize(emdl(**er, output_hidden_states=True).hidden_states[layer], dim=-1)
                 for b_i, orig_i in enumerate(chunk):
                     lc = int(ec["attention_mask"][b_i].sum().item())
                     lr = int(er["attention_mask"][b_i].sum().item())
                     # Bỏ [CLS] đầu và [SEP] cuối giống hệt bert_score
                     vc = hc[b_i, 1 : max(2, lc - 1)]
                     vr = hr[b_i, 1 : max(2, lr - 1)]
                     sim = vc @ vr.T
                     p = float(sim.max(dim=1).values.mean().item())
                     r = float(sim.max(dim=0).values.mean().item())
                     f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
                     P_all[orig_i], R_all[orig_i], F_all[orig_i] = p, r, f
            return P_all, R_all, F_all

        return _pure_layer9


def seq_logps_on(m, ids, lab, att):
    '''Tính trung bình log-prob chỉ trên các token đáp án (lab != -100), không cấp phát bảng (B, L, V).'''
    decoder = _get_text_backbone(m)
    if decoder is not None and m.get_output_embeddings() is not None:
        h = decoder(input_ids=ids, attention_mask=att, use_cache=False)[0]
        tgt = lab[:, 1:]
        mask = tgt != -100
        logits = _apply_lm_head(m, h[:, :-1][mask])
        nll = F.cross_entropy(logits, tgt[mask], reduction="none")
        tok_lp = torch.zeros_like(tgt, dtype=torch.float32)
        tok_lp[mask] = -nll
        lens = mask.sum(dim=-1).clamp(min=1).float()
        sum_lp = tok_lp.sum(dim=-1)
        return sum_lp / lens, sum_lp, lens
    out = m(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1].float()
    tgt = lab[:, 1:]
    mask = tgt != -100
    tok_lp = torch.zeros_like(tgt, dtype=torch.float32)
    tok_lp[mask] = -F.cross_entropy(out[mask], tgt[mask], reduction="none")
    lens = mask.sum(dim=-1).clamp(min=1).float()
    sum_lp = tok_lp.sum(dim=-1)
    return sum_lp / lens, sum_lp, lens


_NON_ASSAM_MUNICIPAL_BANS = (
    # Hindi state / municipal exclusions
    "दिल्ली", "केजरीवाल", "नोएडा", "गुरुग्राम", "गुड़गांव", "कोलकाता", "ममता", "पश्चिम बंगाल",
    "उत्तर प्रदेश", "योगी", "मुंबई", "महाराष्ट्र", "बिहार", "राजस्थान", "पंजाब", "हरियाणा", "गुजरात",
    "मध्य प्रदेश", "छत्तीसगढ़", "झारखंड", "उत्तराखंड", "हिमाचल", "तमिलनाडु", "केरल", "कर्नाटक",
    "आंध्र", "तेलंगाना", "ओडिशा", "गोवा", "कश्मीर", "लद्दाख", "चंडीगढ़", "पटना", "जयपुर", "लखनऊ", "भोपाल",
    # Bangla state / municipal / Bangladesh exclusions
    "কলকাতা", "পশ্চিমবঙ্গ", "মমতা", "কন্যাশ্রী", "রূপশ্রী", "লক্ষ্মীর ভাণ্ডার", "স্বাস্থ্যসাথী",
    "নবান্ন", "হাওড়া", "হুগলি", "বর্ধমান", "মেদিনীপুর", "পুরুলিয়া", "বাঁকুড়া", "বীরভূম", "মুর্শিদাবাদ",
    "নদিয়া", "দার্জিলিং", "জলপাইগুড়ি", "কোচবিহার", "সুন্দরবন", "দিল্লি", "মুম্বাই", "বাংলাদেশ", "ঢাকা", "চট্টগ্রাম",
)


def run_synth_as_bridge_export(cfg):
    '''2-Phase Bridge: (A) Base LLM dịch câu hỏi sang Assamese chuẩn -> (B) Folded C4 sinh đáp án Assamese PAA bám sát dữ kiện nguồn.'''
    global REPLICAS, PRELOADED_SYNTH_ADAPTER_STATE
    t_s0 = time.time()
    by_cat_src = defaultdict(list)
    for r in train_all:
        if r.get("lang") not in ("hi", "bn") or r.get("region") != "in":
            continue
        q_txt, a_txt = str(r.get("question") or "").strip(), str(r.get("answer") or "").strip()
        if not (script_ok(q_txt, r["lang"]) and script_ok(a_txt, r["lang"])):
            continue
        nw = len(unicode_word_tokens(a_txt))
        if nw < 16 or nw > 46 or len(a_txt) > 300:
            continue
        joined = f"{q_txt} {a_txt}"
        if any(ban in joined for ban in _NON_ASSAM_MUNICIPAL_BANS):
            continue
        by_cat_src[r["category"]].append(r)

    rng_s = random.Random(cfg["SEED"] + 2027)
    for c_list in by_cat_src.values():
        rng_s.shuffle(c_list)
    cap_total = 20 if cfg["RUN_MODE"] == "smoke" else int(cfg.get("SYNTH_MAX_ITEMS", 1650))
    cats_order = sorted(by_cat_src.keys())
    selected_src, ptr = [], 0
    while len(selected_src) < cap_total:
        added_any = False
        for c_k in cats_order:
            if ptr < len(by_cat_src[c_k]):
                selected_src.append(by_cat_src[c_k][ptr])
                added_any = True
                if len(selected_src) >= cap_total:
                    break
        if not added_any:
            break
        ptr += 1

    print(f"[SYNTH_AS_BRIDGE] Phase A: Translating {len(selected_src)} pan-Indian train questions into Assamese via Base LLM...")
    q_sys = (
        "Translate the Indian Hindi or Bangla question accurately into natural Assamese (অসমীয়া). "
        "Strictly use Assamese orthography ('ৰ' and 'ৱ', never Bangla 'র', and Assamese digits ০-৯). "
        "Output ONLY the translated Assamese question on a single line, nothing else."
    )
    fewshot_q = [
        {"role": "system", "content": q_sys},
        {"role": "user", "content": "भारत का राष्ट्रीय गीत कौन सा है?"},
        {"role": "assistant", "content": "ভাৰতৰ ৰাষ্ট্ৰীয় গীতৰ নাম কি?"},
        {"role": "user", "content": "ধর্মীয় বহুত্ববাদ কি?"},
        {"role": "assistant", "content": "ধৰ্মীয় বহুত্ববাদ কি?"},
        {"role": "user", "content": "भारत में सबसे अधिक खेले जाने वाला खेल कौन सा है?"},
        {"role": "assistant", "content": "ভাৰতত সৰ্বাধিক খেলা খেল কোনখন?"},
    ]
    q_enc_prompts, q_dummy_rows = [], []
    for src in selected_src:
        msgs_q = fewshot_q + [{"role": "user", "content": src["question"].strip()}]
        p_ids = tok(render_chat(msgs_q, answer=None), add_special_tokens=False)["input_ids"][-cfg["MAX_PROMPT_TOKENS"] :]
        q_enc_prompts.append(p_ids)
        q_dummy_rows.append({"lang": "as", "region": "in", "category": src["category"], "id": src["id"]})

    REPLICAS = None
    q_cfg = {**cfg, "MAX_NEW_TOKENS": 96, "MAX_NEW_TOKENS_BY_LANG": {"as": 96}}
    raw_qs = generate_all(q_dummy_rows, q_cfg, n_samples=0, encoded_override=q_enc_prompts)
    if raw_qs:
        print("  [Phase A sample raw Q]:", repr(raw_qs[0][:140]))

    def _has_devanagari(s):
        # Loại trừ dấu câu dùng chung দাড়ি U+0964 (।) và U+0965 (॥) của Assamese/Bangla!
        return any(("\u0900" <= ch <= "\u0963") or ("\u0966" <= ch <= "\u097f") for ch in s)

    seen_q = {" ".join(unicode_word_tokens(r["question"].replace("\u09b0", "\u09f0"))) for r in train_all if r["lang"] == "as"}
    rej = Counter()
    phase_b_items = []
    for src, rq in zip(selected_src, raw_qs):
        q0 = re.sub(r"<think>.*?</think>", "", str(rq or ""), flags=re.S).replace("\ufffd", "").strip()
        q0 = [ln.strip() for ln in q0.splitlines() if ln.strip()][0] if q0.strip() else ""
        q0 = re.sub(r"^(?:Q_AS|Question|Assamese|প্ৰশ্ন|প্রশ্ন)\s*[:：\-]\s*", "", q0, flags=re.I).strip(" \"'`*")
        q_as = unicodedata.normalize("NFC", q0).replace("\u09b0", "\u09f0").translate(_AS_DIGIT_TRANS)
        if not q_as or not script_ok(q_as, "as") or _has_devanagari(q_as):
            rej["q_script"] += 1
            continue
        qw = unicode_word_tokens(q_as)
        if not (2 <= len(qw) <= 32):
            rej["q_len"] += 1
            continue
        q_key = " ".join(qw)
        if q_key in seen_q:
            rej["q_dup"] += 1
            continue
        seen_q.add(q_key)
        if q_as[-1] not in "?।!":
            q_as = q_as + "?"
        phase_b_items.append((src, q_as))

    print(f"[SYNTH_AS_BRIDGE] Phase A kept {len(phase_b_items)}/{len(selected_src)} clean Assamese questions (rej={dict(rej)})", flush=True)

    if cfg.get("LOAD_ADAPTER"):
        hit_adp = RESOLVED_LOAD_ADAPTER_PATH or find_adapter_file(cfg["LOAD_ADAPTER"])
        merge_lora_checkpoints_into_base(
            model,
            [hit_adp],
            weights=[1.0],
            alphas=[cfg["LORA_ALPHA"]],
            rslora_flags=[cfg.get("RSLORA", False)],
            method="linear",
            norm_preserve=False,
            seed=cfg["SEED"],
            preloaded_states=[PRELOADED_SYNTH_ADAPTER_STATE] if PRELOADED_SYNTH_ADAPTER_STATE is not None else None,
        )
        PRELOADED_SYNTH_ADAPTER_STATE = None
        REPLICAS = None
        print("Folded LOAD_ADAPTER into native nn.Linear for Phase-B Assamese PAA synthesis & Dev check:", hit_adp, flush=True)

    a_enc_prompts, as_rows_b = [], []
    for src, q_as in phase_b_items:
        as_r = {
            "id": f"synth_as_{src['id']}",
            "lang": "as",
            "region": "in",
            "category": src["category"],
            "question": q_as,
        }
        msgs_a = build_messages(as_r, cfg, is_train=False)
        ref_note = (
            "Verified reference notes (adapt these verified Indian facts into 2 complete Assamese sentences; "
            "never copy Hindi/Devanagari characters):\n"
            f"[1] {src['answer'].strip()}\n\nLanguage: Assamese"
        )
        msgs_a[1]["content"] = msgs_a[1]["content"].replace("Language: Assamese", ref_note, 1)
        p_ids_a = tok(render_chat(msgs_a, answer=None), add_special_tokens=False)["input_ids"][-cfg["MAX_PROMPT_TOKENS"] :]
        a_enc_prompts.append(p_ids_a)
        as_rows_b.append(as_r)

    a_cfg = {**cfg, "MAX_NEW_TOKENS": 352, "MAX_NEW_TOKENS_BY_LANG": {"as": 352}}
    raw_as = generate_all(as_rows_b, a_cfg, n_samples=0, encoded_override=a_enc_prompts) if as_rows_b else []
    if raw_as:
        print("  [Phase B sample raw A]:", repr(raw_as[0][:180]))

    accepted = []
    for (src, q_as), as_r, ra in zip(phase_b_items, as_rows_b, raw_as):
        a_as = clean_answer(ra, "as", row=as_r)
        if not script_ok(a_as, "as") or "\u09b0" in a_as or a_as == NON_EMPTY_FALLBACK["as"]:
            rej["a_script"] += 1
            continue
        if _has_devanagari(a_as):
            rej["a_devanagari"] += 1
            continue
        if ("\u09f0" not in (q_as + a_as)) and ("\u09f1" not in (q_as + a_as)):
            rej["no_as_char"] += 1
            continue
        aw = unicode_word_tokens(a_as)
        if cfg.get("STRICT_BANGLA_BANS", True) and (set(unicode_word_tokens(q_as) + aw) & STRICT_BANGLA_LEX_BANS):
            rej["a_bn_bleed"] += 1
            continue
        if not (10 <= len(aw) <= 54 and len(a_as) <= 340):
            rej["a_len"] += 1
            continue
        if _rep3(a_as) >= 0.25:
            rej["a_rep3"] += 1
            continue
        if a_as[-1] not in "।.?!":
            a_as = a_as + "।"
        accepted.append({**as_r, "answer": a_as, "source_id": src["id"]})

    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(cfg["OUTPUT_ROOT"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "as_bridge_train.jsonl"
    with open(out_file, "w", encoding="utf-8") as f_out:
        for item in accepted:
            f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
    min_req = 2 if cfg["RUN_MODE"] == "smoke" else 750
    print(
        f"[SYNTH_AS_BRIDGE] Wrote {len(accepted)}/{len(selected_src)} verified Assamese QA pairs to {out_file} "
        f"in {(time.time()-t_s0)/60:.1f}m | rej={dict(rej)}",
        flush=True,
    )
    for sp_item in accepted[:2]:
        print("  Sample synth pair:", json.dumps(sp_item, ensure_ascii=False))
    assert len(accepted) >= min_req, f"SYNTH_EXPORT_MODE chỉ thu được {len(accepted)} < {min_req} mẫu đạt chuẩn (rej={dict(rej)})!"


if CFG.get("SYNTH_EXPORT_MODE", False):
    run_synth_as_bridge_export(CFG)


def _simpo_gold_len_ok(r):
    lg, reg = r["lang"], r["region"]
    if not (script_ok(r["question"], lg) and script_ok(r["answer"], lg)):
        return False
    gw = len(unicode_word_tokens(r["answer"]))
    if r.get("category") == "names":
        return 8 <= gw <= 36
    if (lg, reg) == ("bn", "in"):
        return 12 <= gw <= 40
    if lg == "as" or (lg, reg) == ("bn", "bd"):
        return 16 <= gw <= 48
    return 20 <= gw <= 55


if CFG["TRAIN"] and CFG["TRAIN_STAGE"] == "simpo_bc":
    t_simpo0 = time.time()
    model.eval()
    _set_model_use_cache(model, True)
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    REPLICAS = None

    rng_pf = random.Random(CFG["SEED"] + 909)
    seen_tr_ids = set()
    by_lg_tr = defaultdict(list)
    for r in train_rows:
        if r["id"] in seen_tr_ids:
            continue
        seen_tr_ids.add(r["id"])
        if _simpo_gold_len_ok(r):
            by_lg_tr[r["lang"]].append(r)

    if CFG["RUN_MODE"] == "smoke":
        pref_pool = [r for lg in CFG["LANGS"] for r in by_lg_tr[lg][:8]]
        pref_k = 4
        pref_k_as = 4
    else:
        tot_p = CFG["PREF_PROMPTS"]
        as_p = list(by_lg_tr["as"])
        rem_p = max(400, tot_p - len(as_p))
        q_hi = min(len(by_lg_tr["hi"]), int(rem_p * 0.38))
        q_bn = min(len(by_lg_tr["bn"]), int(rem_p * 0.32))
        q_en = min(len(by_lg_tr["en"]), rem_p - q_hi - q_bn)
        pref_pool = (
            as_p
            + rng_pf.sample(by_lg_tr["hi"], q_hi)
            + rng_pf.sample(by_lg_tr["bn"], q_bn)
            + rng_pf.sample(by_lg_tr["en"], q_en)
        )
        rng_pf.shuffle(pref_pool)
        pref_k = CFG["PREF_K"]
        pref_k_as = max(pref_k, 6)

    print(
        f"[SimPO+BC] Sampling on-policy candidates (K={pref_k}, K_as={pref_k_as}) for {len(pref_pool)} "
        f"P25-P85 length-filtered unique prompts..."
    )
    _simpo_lora_bak = temp_fold_lora_for_inference(model)
    HAS_LORA_WEIGHTS = False
    REPLICAS = None

    raw_cands = [None] * len(pref_pool)
    as_idxs_pool = [i for i, r in enumerate(pref_pool) if r["lang"] == "as"]
    other_idxs_pool = [i for i, r in enumerate(pref_pool) if r["lang"] != "as"]
    torch.manual_seed(CFG["SEED"] + 515)
    if as_idxs_pool:
        as_gen = generate_all([pref_pool[i] for i in as_idxs_pool], CFG, n_samples=pref_k_as, temp_override=0.80, min_p_override=0.06)
        for idx, g_list in zip(as_idxs_pool, as_gen):
            raw_cands[idx] = g_list
    if other_idxs_pool:
        ot_gen = generate_all([pref_pool[i] for i in other_idxs_pool], CFG, n_samples=pref_k, temp_override=0.80, min_p_override=0.06)
        for idx, g_list in zip(other_idxs_pool, ot_gen):
            raw_cands[idx] = g_list

    restore_lora_after_inference(_simpo_lora_bak)
    HAS_LORA_WEIGHTS = True
    REPLICAS = None

    pairs_built = []
    for lg in sorted({r["lang"] for r in pref_pool}):
        idxs = [i for i, r in enumerate(pref_pool) if r["lang"] == lg]
        sc_fn = build_lang_bertscorer(lg, batch_size=CFG["SCORER_BATCH_SIZE"])
        hyps_flat, refs_flat, offsets = [], [], []
        clean_grid = []
        for idx in idxs:
            r = pref_pool[idx]
            cs = [clean_answer(t, lg, row=r) for t in raw_cands[idx]]
            clean_grid.append(cs)
            st_off = len(hyps_flat)
            for c in cs:
                hyps_flat.append(c)
                refs_flat.append(r["answer"])
            offsets.append((st_off, len(hyps_flat)))
        P_fl, R_fl, F_fl = sc_fn(hyps_flat, refs_flat)
        del sc_fn
        gc.collect()
        torch.cuda.empty_cache()

        for loc_i, idx in enumerate(idxs):
            r = pref_pool[idx]
            cs = clean_grid[loc_i]
            st_off, ed_off = offsets[loc_i]
            p_sub = P_fl[st_off:ed_off]
            r_sub = R_fl[st_off:ed_off]
            f_sub = F_fl[st_off:ed_off]
            gw = max(12, len(unicode_word_tokens(r["answer"])))
            sk = f"{lg}_{r['region']}"
            is_names = r.get("category") == "names"
            shaped = []
            for k_i, c in enumerate(cs):
                sok = 1.0 if script_ok(c, lg) else 0.0
                pw = len(unicode_word_tokens(c))
                if sk == "bn_in" or is_names:
                    q_term = 0.75 * f_sub[k_i] + 0.25 * p_sub[k_i]
                elif sk in ("hi_in", "as_in"):
                    q_term = 0.55 * f_sub[k_i] + 0.45 * r_sub[k_i]
                else:
                    q_term = 0.65 * f_sub[k_i] + 0.35 * r_sub[k_i]
                l_pen = 0.18 * max(0.0, (pw / gw) - 1.25) + 0.12 * max(0.0, 0.55 - (pw / gw))
                s_val = sok * (q_term - l_pen - 0.25 * _rep3(c))
                shaped.append(s_val)

            order_k = sorted(range(len(cs)), key=shaped.__getitem__, reverse=True)
            best_i, worst_i = order_k[0], order_k[-1]
            p_ids = encode_prompt_ids(r, CFG, is_train=False)

            if f_sub[best_i] >= 0.50 and script_ok(cs[best_i], lg) and _rep3(cs[best_i]) < 0.25:
                yw, yl = cs[best_i], cs[worst_i]
                margin = shaped[best_i] - shaped[worst_i]
            else:
                yw = clean_answer(r["answer"], lg, row=r)
                yl = cs[worst_i]
                margin = max(0.05, 0.85 - shaped[worst_i])

            if margin >= 0.040 and yw != yl and len(unicode_word_tokens(yw)) >= 4:
                tw = encode_target_ids(yw, CFG)
                tl = encode_target_ids(yl, CFG)
                pairs_built.append(
                    {
                        "w": {"input_ids": p_ids + tw, "labels": [-100] * len(p_ids) + tw},
                        "l": {"input_ids": p_ids + tl, "labels": [-100] * len(p_ids) + tl},
                    }
                )

            # Cặp rời rạc thứ 2 cho Assamese (as) để nhân đôi tín hiệu học 25% trọng số Macro mà không lặp mẫu
            if lg == "as" and len(order_k) >= 4:
                b2, w2 = order_k[1], order_k[-2]
                if b2 != w2 and f_sub[b2] >= 0.50 and script_ok(cs[b2], lg) and _rep3(cs[b2]) < 0.25:
                    yw2, yl2 = cs[b2], cs[w2]
                    m2 = shaped[b2] - shaped[w2]
                    if m2 >= 0.040 and yw2 != yl2 and yw2 != yw and len(unicode_word_tokens(yw2)) >= 4:
                        tw2 = encode_target_ids(yw2, CFG)
                        tl2 = encode_target_ids(yl2, CFG)
                        pairs_built.append(
                            {
                                "w": {"input_ids": p_ids + tw2, "labels": [-100] * len(p_ids) + tw2},
                                "l": {"input_ids": p_ids + tl2, "labels": [-100] * len(p_ids) + tl2},
                            }
                        )

    print(f"[SimPO+BC] Built {len(pairs_built)} clean on-policy preference pairs across {len(pref_pool)} prompts")
    model.train()
    _set_model_use_cache(model, False)
    if CFG["GRADIENT_CHECKPOINTING"]:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            pass

    pair_bsz = max(1, min(8, CFG["MICRO_TOKENS"] // 1024))
    grad_acc = max(1, 32 // pair_bsz)
    rng_pf.shuffle(pairs_built)
    total_opt_steps = max(1, math.ceil(len(pairs_built) / (pair_bsz * grad_acc)) * CFG["NUM_EPOCHS"])
    if CFG["RUN_MODE"] == "smoke":
        total_opt_steps = min(total_opt_steps, CFG["SMOKE_MAX_STEPS"])

    optimizer = torch.optim.AdamW(lora_params, lr=CFG["LEARNING_RATE"], weight_decay=CFG["WEIGHT_DECAY"])
    warmup = max(1, int(total_opt_steps * 0.10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, total_opt_steps)))),
    )

    opt_step, accum_i, run_loss = 0, 0, 0.0
    beta_s = float(CFG["SIMPO_BETA"])
    gamma_r = float(CFG["SIMPO_GAMMA_RATIO"])
    bc_w = float(CFG["SIMPO_BC_WEIGHT"])

    for ep in range(1, CFG["NUM_EPOCHS"] + 1):
        rng_pf.shuffle(pairs_built)
        for p0 in range(0, len(pairs_built), pair_bsz):
            if opt_step >= total_opt_steps:
                break
            chunk = pairs_built[p0 : p0 + pair_bsz]
            w_exs = [c["w"] for c in chunk]
            l_exs = [c["l"] for c in chunk]
            ids_w, lab_w, att_w = collate_on(w_exs, list(range(len(w_exs))), DEVICE)
            ids_l, lab_l, att_l = collate_on(l_exs, list(range(len(l_exs))), DEVICE)
            avg_w, _, _ = seq_logps_on(model, ids_w, lab_w, att_w)
            avg_l, _, _ = seq_logps_on(model, ids_l, lab_l, att_l)
            loss = (-F.logsigmoid(beta_s * (avg_w - avg_l - gamma_r)).mean() - bc_w * avg_w.mean()) / grad_acc
            loss.backward()
            run_loss += float(loss.detach()) * grad_acc
            accum_i += 1
            if accum_i >= grad_acc or (p0 + pair_bsz) >= len(pairs_built):
                torch.nn.utils.clip_grad_norm_(lora_params, CFG["MAX_GRAD_NORM"])
                optimizer.step()
                sched.step()
                optimizer.zero_grad(set_to_none=True)
                accum_i = 0
                opt_step += 1
                if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_opt_steps:
                    print(f"SIMPO_PROGRESS step {opt_step}/{total_opt_steps} loss={run_loss/opt_step:.4f} lr={sched.get_last_lr()[0]:.2e}", flush=True)

    model.eval()
    _set_model_use_cache(model, True)
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    del optimizer
    gc.collect()
    torch.cuda.empty_cache()
    TRAIN_SECONDS = time.time() - t_simpo0
    training_log.append({"epoch": CFG["NUM_EPOCHS"], "optimizer_steps": opt_step, "train_loss": run_loss / max(1, opt_step), "seconds": TRAIN_SECONDS})
    if CFG["SAVE_BEST_ADAPTER"] and CFG["RUN_MODE"] == "full":
        from safetensors.torch import save_file
        early_dir = Path(CFG["OUTPUT_ROOT"]) / "_trained_adapter"
        early_dir.mkdir(parents=True, exist_ok=True)
        save_file({n: p.detach().cpu().contiguous() for n, p in model.named_parameters() if "lora_" in n}, str(early_dir / "lora.safetensors"))
        print("Saved SimPO+BC LoRA adapter at", early_dir / "lora.safetensors")
    unwrap_and_fold_lora(model)
    HAS_LORA_WEIGHTS = False
    REPLICAS = None
"""
    ),
    md("## 7. Đánh giá Toàn diện Tập `dev`, Lưu Adapter & Niêm phong `dev_test`"),
    code(
        r"""
def score_predictions(rows, preds, batch_size):
    by_lang_idx = defaultdict(list)
    for i, r in enumerate(rows):
        by_lang_idx[r["lang"]].append(i)

    P_arr, R_arr, F_arr = [0.0] * len(rows), [0.0] * len(rows), [0.0] * len(rows)
    lex_by_lang = {}
    try:
        from scorer.lexical_metrics import lexical_scores as _official_lexical_scores
    except Exception as _lex_err:
        print(f"[Lexical metrics fallback]: {_lex_err}")
        _official_lexical_scores = None

    for lg, idxs in by_lang_idx.items():
        scorer_fn = build_lang_bertscorer(lg, batch_size=batch_size)
        cands = [preds[i] for i in idxs]
        refs = [rows[i]["answer"] for i in idxs]
        P, R, F = scorer_fn(cands, refs)
        for j, orig_i in enumerate(idxs):
            P_arr[orig_i], R_arr[orig_i], F_arr[orig_i] = P[j] * 100.0, R[j] * 100.0, F[j] * 100.0
        del scorer_fn
        gc.collect()
        torch.cuda.empty_cache()
        if _official_lexical_scores is not None:
            try:
                lx = _official_lexical_scores(cands, refs)
                lex_by_lang[lg] = {k: float(v) * 100.0 for k, v in lx.items()}
            except Exception as _lx_e:
                print(f"[Lexical metrics fallback on {lg}]: {_lx_e}")

    records = []
    for i, (r, pred) in enumerate(zip(rows, preds)):
        rl = lcs_rouge_l(pred, r["answer"]) * 100.0
        sok = float(script_ok(pred, r["lang"])) * 100.0
        pw = len(unicode_word_tokens(pred))
        gw = len(unicode_word_tokens(r["answer"]))
        records.append(
            {
                "id": r["id"],
                "lang": r["lang"],
                "region": r["region"],
                "lang_region": f"{r['lang']}_{r['region']}",
                "category": r["category"],
                "BS_F1": round(F_arr[i], 4),
                "BS_P": round(P_arr[i], 4),
                "BS_R": round(R_arr[i], 4),
                "ROUGE_L": round(rl, 4),
                "Script": round(sok, 2),
                "pred_words": pw,
                "gold_words": gw,
                "question": r["question"],
                "prediction": pred,
                "reference": r["answer"],
            }
        )
    df = pd.DataFrame(records)
    by_lang_df = (
        df.groupby("lang", as_index=False)
        .agg(
            n=("BS_F1", "size"),
            BS_F1=("BS_F1", "mean"),
            BS_P=("BS_P", "mean"),
            BS_R=("BS_R", "mean"),
            ROUGE_L=("ROUGE_L", "mean"),
            Script=("Script", "mean"),
            pred_words=("pred_words", "mean"),
            gold_words=("gold_words", "mean"),
        )
    )
    if lex_by_lang:
        for col, key in (("ROUGE_1", "rouge1"), ("ROUGE_2", "rouge2"), ("ROUGE_L", "rougeL"), ("METEOR", "meteor"), ("BLEU", "bleu")):
            by_lang_df[col] = [lex_by_lang.get(lg, {}).get(key, float("nan")) for lg in by_lang_df["lang"]]
    by_reg_df = (
        df.groupby("lang_region", as_index=False)
        .agg(
            n=("BS_F1", "size"),
            BS_F1=("BS_F1", "mean"),
            BS_P=("BS_P", "mean"),
            BS_R=("BS_R", "mean"),
            ROUGE_L=("ROUGE_L", "mean"),
            Script=("Script", "mean"),
            pred_words=("pred_words", "mean"),
            gold_words=("gold_words", "mean"),
        )
    )
    by_cat_df = (
        df.groupby("category", as_index=False)
        .agg(
            n=("BS_F1", "size"),
            BS_F1=("BS_F1", "mean"),
            BS_P=("BS_P", "mean"),
            BS_R=("BS_R", "mean"),
            ROUGE_L=("ROUGE_L", "mean"),
            pred_words=("pred_words", "mean"),
            gold_words=("gold_words", "mean"),
        )
    )
    # Macro-average theo 4 ngôn ngữ: (bn + en + as + hi) / 4 — khớp 100% chuẩn `2B All Languages (macro)` trên EvalAI!
    macro_f1 = float(by_lang_df["BS_F1"].mean())
    macro_p = float(by_lang_df["BS_P"].mean())
    macro_r = float(by_lang_df["BS_R"].mean())
    summary = {
        "n_qa": int(len(df)),
        "langs": sorted(df["lang"].unique().tolist()),
        "BS_F1": macro_f1,
        "BS_P": macro_p,
        "BS_R": macro_r,
        "BS_F1_01": round(macro_f1 / 100.0, 4),
        "BS_P_01": round(macro_p / 100.0, 4),
        "BS_R_01": round(macro_r / 100.0, 4),
        "BS_F1_micro": float(df["BS_F1"].mean()),
        "ROUGE_1": float(by_lang_df["ROUGE_1"].mean()) if "ROUGE_1" in by_lang_df else None,
        "ROUGE_2": float(by_lang_df["ROUGE_2"].mean()) if "ROUGE_2" in by_lang_df else None,
        "ROUGE_L": float(by_lang_df["ROUGE_L"].mean()),
        "METEOR": float(by_lang_df["METEOR"].mean()) if "METEOR" in by_lang_df else None,
        "BLEU": float(by_lang_df["BLEU"].mean()) if "BLEU" in by_lang_df else None,
        "Script": float(by_lang_df["Script"].mean()),
        "pred_words_mean": float(df["pred_words"].mean()),
        "gold_words_mean": float(df["gold_words"].mean()),
        "by_lang": by_lang_df.set_index("lang").to_dict("index"),
        "by_region": by_reg_df.set_index("lang_region").to_dict("index"),
        "by_category": by_cat_df.set_index("category").to_dict("index"),
    }
    return summary, df, by_lang_df, by_reg_df, by_cat_df


def _paired_macro_bootstrap(df_base, df_cand, n_boot=2000, seed=42):
    rng_b = np.random.default_rng(seed)
    boot = np.zeros(n_boot, dtype=np.float64)
    langs = sorted(df_base["lang"].unique().tolist())
    for lg in langs:
        diffs = (df_cand.loc[df_cand["lang"] == lg, "BS_F1"].values - df_base.loc[df_base["lang"] == lg, "BS_F1"].values)
        idx = rng_b.integers(0, len(diffs), size=(n_boot, len(diffs)))
        boot += diffs[idx].mean(axis=1)
    boot /= max(1, len(langs))
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), float(np.mean(boot <= 0.0))


run_identity = {k: v for k, v in CFG.items() if k not in {"OUTPUT_ROOT", "EVAL_DEV_TEST", "SEAL_DEV_TEST", "MODEL_PATH"}}
RUN_HASH = hashlib.sha256(json.dumps(run_identity, sort_keys=True).encode()).hexdigest()
RUN_DIR = Path(CFG["OUTPUT_ROOT"]) / f"{datetime.now():%Y%m%dT%H%M%S}_{CFG['EXPERIMENT']}_{RUN_HASH[:8]}"
RUN_DIR.mkdir(parents=True, exist_ok=True)

def _eval_cfg_for_spec(sp, base_cfg):
    out_c = dict(base_cfg)
    if sp.get("cfg_overrides"):
        out_c.update(sp["cfg_overrides"])
    if "eos_min_words_by_region" in sp:
        out_c["EOS_MIN_WORDS_BY_REGION"] = sp["eos_min_words_by_region"] or {}
    if "eos_min_new_tokens_by_region" in sp:
        out_c["EOS_MIN_NEW_TOKENS_BY_REGION"] = sp["eos_min_new_tokens_by_region"] or {}
    if "eos_penalty" in sp:
        out_c["EOS_PENALTY"] = float(sp["eos_penalty"])
    if "eos_soft_penalty" in sp:
        out_c["EOS_SOFT_PENALTY"] = float(sp["eos_soft_penalty"])
    return out_c


def _merge_spec_into_model(mdl, sp, base_cfg):
    raw_b = sp.get("basin_groups") or sp.get("basins")
    sp_basins = _resolve_basin_groups_paths(raw_b) if raw_b else None
    sp_files = [find_adapter_file(s) for s in sp["adapters"]] if (not sp_basins and sp.get("adapters")) else None
    merge_lora_checkpoints_into_base(
        mdl,
        sp_files,
        weights=sp.get("weights"),
        alphas=sp.get("alphas"),
        rslora_flags=sp.get("rslora_flags"),
        method=sp.get("method", base_cfg["MERGE_METHOD"]),
        density=sp.get("density", base_cfg["MERGE_DENSITY"]),
        lambda_scale=sp.get("lambda", base_cfg["MERGE_LAMBDA"]),
        norm_preserve=sp.get("norm_preserve", base_cfg.get("NORM_PRESERVE", True)),
        svd_topk=sp.get("svd_topk", base_cfg.get("MERGE_SVD_TOPK", 0)),
        basin_groups=sp_basins,
        seed=base_cfg["SEED"],
        state_cache=SWEEP_ADAPTER_CACHE or None,
    )


if CFG["MERGE_SWEEP_SPECS"]:
    sweep_records = []
    best_idx = 0
    best_tuple = None
    best_preds, best_cands = None, None
    ref_df_0 = None
    for sp_i, sp in enumerate(CFG["MERGE_SWEEP_SPECS"]):
        sp_name = sp.get("name", f"spec_{sp_i}")
        restore_target_linear_weights_cpu(model, BASE_W0_CPU)
        _clear_replicas()
        _merge_spec_into_model(model, sp, CFG)
        sp_eval_cfg = _eval_cfg_for_spec(sp, CFG)
        c_preds, c_cands = predict_split(dev_rows, sp_eval_cfg)
        c_sum, c_df, c_lang_df, c_reg_df, c_cat_df = score_predictions(dev_rows, c_preds, CFG["SCORER_BATCH_SIZE"])
        ci_info = None
        if sp_i == 0:
            ref_df_0 = c_df
        elif ref_df_0 is not None:
            lo, hi, pval = _paired_macro_bootstrap(ref_df_0, c_df)
            ci_info = {"vs": CFG["MERGE_SWEEP_SPECS"][0].get("name", "spec_0"), "ci95": [round(lo, 3), round(hi, 3)], "p_one_sided": round(pval, 4)}
        by_lg_short = {k: round(float(v["BS_F1"]), 2) for k, v in c_sum["by_lang"].items()}
        rec = {
            "index": sp_i,
            "name": sp_name,
            "spec": sp,
            "BS_F1": round(c_sum["BS_F1"], 4),
            "BS_P": round(c_sum["BS_P"], 4),
            "BS_R": round(c_sum["BS_R"], 4),
            "ROUGE_L": round(c_sum["ROUGE_L"], 4),
            "pred_words_mean": round(c_sum["pred_words_mean"], 2),
            "Script": round(c_sum["Script"], 2),
            "by_lang": by_lg_short,
            "bootstrap_vs_first": ci_info,
        }
        sweep_records.append(rec)
        print(
            f"[MERGE_SWEEP {sp_i+1}/{len(CFG['MERGE_SWEEP_SPECS'])}] {sp_name}: "
            f"Macro BS-F1={c_sum['BS_F1']:.2f} (P={c_sum['BS_P']:.2f}/R={c_sum['BS_R']:.2f}, words={c_sum['pred_words_mean']:.1f}) | "
            f"by_lang={by_lg_short} | CI={ci_info}",
            flush=True,
        )
        if best_tuple is None or c_sum["BS_F1"] > best_tuple[0]["BS_F1"]:
            best_idx = sp_i
            best_tuple = (c_sum, c_df, c_lang_df, c_reg_df, c_cat_df)
            best_preds, best_cands = c_preds, c_cands

    winner_sp = CFG["MERGE_SWEEP_SPECS"][best_idx]
    winner_eval_cfg = _eval_cfg_for_spec(winner_sp, CFG)
    print(f"==> MERGE_SWEEP WINNER on Dev: [{best_idx}] {winner_sp.get('name')} (BS-F1={best_tuple[0]['BS_F1']:.2f})", flush=True)
    (RUN_DIR / "merge_sweep_results.json").write_text(
        json.dumps({"winner_index": best_idx, "winner_name": winner_sp.get("name"), "results": sweep_records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    dev_preds, dev_cand_lists = best_preds, best_cands
    dev_summary, dev_df, dev_lang_df, dev_reg_df, dev_cat_df = best_tuple
    dev_summary["merge_sweep_winner"] = winner_sp.get("name")

    if CFG["EVAL_DEV_TEST"] and dev_test_rows:
        if best_idx != len(CFG["MERGE_SWEEP_SPECS"]) - 1:
            restore_target_linear_weights_cpu(model, BASE_W0_CPU)
            _clear_replicas()
            _merge_spec_into_model(model, winner_sp, CFG)
        SWEEP_ADAPTER_CACHE.clear()
        BASE_W0_CPU.clear()
        del BASE_W0_CPU
        gc.collect()
        dev_test_preds = predict_split(dev_test_rows, winner_eval_cfg)[0]
    else:
        SWEEP_ADAPTER_CACHE.clear()
        BASE_W0_CPU.clear()
        del BASE_W0_CPU
        gc.collect()
        dev_test_preds = []

    del model
    if REPLICAS:
        REPLICAS.clear()
    if PRE_REPLICAS:
        PRE_REPLICAS.clear()
    gc.collect()
    torch.cuda.empty_cache()
else:
    dev_preds, dev_cand_lists = predict_split(dev_rows, CFG)
    dev_test_preds = predict_split(dev_test_rows, CFG)[0] if (CFG["EVAL_DEV_TEST"] and dev_test_rows) else []

    # Giải phóng VRAM của LLM trước khi nạp 3 encoder BERTScore chấm điểm
    del model
    if REPLICAS:
        REPLICAS.clear()
    if PRE_REPLICAS:
        PRE_REPLICAS.clear()
    gc.collect()
    torch.cuda.empty_cache()

    dev_summary, dev_df, dev_lang_df, dev_reg_df, dev_cat_df = score_predictions(dev_rows, dev_preds, CFG["SCORER_BATCH_SIZE"])

if CFG["DECODE_MODE"] == "mbr_bertscore" and CFG.get("SAVE_DEV_MBR_CANDS", True):
    with open(RUN_DIR / "dev_mbr_cands.jsonl", "w", encoding="utf-8") as _f_mbr:
        for _r, _p, _cl in zip(dev_rows, dev_preds, dev_cand_lists):
            _f_mbr.write(
                json.dumps(
                    {"id": _r["id"], "lang": _r["lang"], "region": _r["region"], "category": _r["category"], "chosen": _p, "candidates": _cl},
                    ensure_ascii=False,
                )
                + "\n"
            )
    print("Saved MBR candidate pool at", RUN_DIR / "dev_mbr_cands.jsonl")
epoch_num = CFG["NUM_EPOCHS"] if CFG["TRAIN"] else 0
dev_summary.update(
    {
        "epoch": epoch_num,
        "experiment": CFG["EXPERIMENT"],
        "subtask": CFG["SUBTASK"],
        "run_mode": CFG["RUN_MODE"],
        "model": CFG["MODEL_NAME"],
        "prompt_mode": CFG["PROMPT_MODE"],
        "exemplar_k": CFG["EXEMPLAR_K"],
        "decode_mode": CFG["DECODE_MODE"],
        "gpu_name": GPU_NAME,
        "n_gpus": N_CUDA,
        "seconds": TRAIN_SECONDS,
        "run_hash": RUN_HASH,
    }
)

if CFG["RUN_MODE"] == "smoke" and CFG["SUBTASK"] == "2B" and (
    CFG["TRAIN"] or CFG["LOAD_ADAPTER"] or CFG["SOUP_ADAPTERS"] or CFG["MERGE_ADAPTERS"] or CFG["MERGE_BASIN_GROUPS"] or CFG["MERGE_SWEEP_SPECS"]
):
    _fb_cnt = sum(1 for _r, _p in zip(dev_rows, dev_preds) if _p.strip() == NON_EMPTY_FALLBACK[_r["lang"]])
    assert _fb_cnt <= max(2, len(dev_rows) // 5), (
        f"SMOKE GATE FAILED: {_fb_cnt}/{len(dev_rows)} dev predictions fell back to NON_EMPTY_FALLBACK!"
    )
    assert dev_summary["Script"] >= 95.0 and dev_summary["BS_F1"] >= 44.0, (
        f"SMOKE GATE FAILED: Macro BS-F1={dev_summary['BS_F1']:.2f}, Script={dev_summary['Script']:.2f}% below healthy floor!"
    )

(RUN_DIR / "best_dev_summary.json").write_text(json.dumps(dev_summary, ensure_ascii=False, indent=2), encoding="utf-8")
dev_df.to_csv(RUN_DIR / "best_dev_scores.csv", index=False, encoding="utf-8-sig")
dev_lang_df.to_csv(RUN_DIR / "best_dev_by_lang.csv", index=False, encoding="utf-8-sig")
dev_reg_df.to_csv(RUN_DIR / "best_dev_by_region.csv", index=False, encoding="utf-8-sig")
dev_cat_df.to_csv(RUN_DIR / "best_dev_by_category.csv", index=False, encoding="utf-8-sig")

if not training_log:
    training_log = [{"epoch": 0, "optimizer_steps": 0, "train_loss": None, "seconds": 0.0}]
training_log[-1].update({"BS_F1": dev_summary["BS_F1"], "BS_P": dev_summary["BS_P"], "BS_R": dev_summary["BS_R"]})
(RUN_DIR / "training_log.json").write_text(json.dumps(training_log, indent=2), encoding="utf-8")
(RUN_DIR / "manifest.json").write_text(
    json.dumps(
        {
            "config": CFG,
            "model_path": MODEL_PATH,
            "gpu_name": GPU_NAME,
            "n_cuda": N_CUDA,
            "vram_gb": round(VRAM_GB, 2),
            "run_hash": RUN_HASH,
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)


def package_submission(rows, preds, out_folder, gold_check_file=None):
    out_folder.mkdir(parents=True, exist_ok=True)
    short_m = slug_m = re.sub(r"[^a-z0-9]+", "-", CFG["MODEL_NAME"].split("/")[-1].lower()).strip("-")
    sub_rows = []
    for r, ans in zip(rows, preds):
        m_id = f"{short_m}-{CFG['EXPERIMENT'].lower()}-2a-{r['lang']}" if CFG["SUBTASK"] == "2A" else f"{short_m}-{CFG['EXPERIMENT'].lower()}-2b"
        sub_rows.append({"id": r["id"], "subtask": CFG["SUBTASK"], "lang": r["lang"], "answer": ans, "model": m_id})
    jpath = out_folder / "task.jsonl"
    with open(jpath, "w", encoding="utf-8") as f:
        for sr in sub_rows:
            f.write(json.dumps(sr, ensure_ascii=False) + "\n")
    if CFG["RUN_MODE"] == "full" and gold_check_file and Path(gold_check_file).exists():
        try:
            from format_checker.task import check_format
            # Nếu chỉ chạy 1 ngôn ngữ của 2A thì vẫn hợp lệ theo format_checker của BTC!
            if CFG["SUBTASK"] == "2A" or set(CFG["LANGS"]) == set(VALID_LANGS):
                assert check_format(str(jpath), test_file=str(gold_check_file)), "format_checker báo lỗi!"
        except ImportError:
            pass
    zpath = out_folder / "task.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(jpath, arcname="task.jsonl")
    return jpath, zpath


package_submission(dev_rows, dev_preds, RUN_DIR / "submission_dev", DATA_DIR / "dev" / "all.jsonl")

if dev_test_preds:
    package_submission(dev_test_rows, dev_test_preds, RUN_DIR / "submission_dev_test", DATA_DIR / "dev_test" / "all.jsonl")
    dt_out = (RUN_DIR / "sealed_dev_test") if CFG["SEAL_DEV_TEST"] else (RUN_DIR / "dev_test_eval")
    dt_out.mkdir(parents=True, exist_ok=True)
    dt_summary, dt_df, dt_lang_df, dt_reg_df, dt_cat_df = score_predictions(dev_test_rows, dev_test_preds, CFG["SCORER_BATCH_SIZE"])
    (dt_out / "dev_test_summary.json").write_text(json.dumps(dt_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    dt_df.to_csv(dt_out / "dev_test_scores.csv", index=False, encoding="utf-8-sig")
    dt_lang_df.to_csv(dt_out / "dev_test_by_lang.csv", index=False, encoding="utf-8-sig")
    if CFG["SEAL_DEV_TEST"]:
        print(f"DEV_TEST đã sinh task.zip và NIÊM PHONG điểm tại {dt_out} (chỉ mở bằng tools/unseal_dev_test.py khi chốt phương pháp).")
    else:
        print(f"DEV_TEST Macro BS-F1: {dt_summary['BS_F1']:.2f} ({dt_summary['BS_F1']/100:.4f})")

print(f"\n===== KẾT QUẢ DEV [{CFG['EXPERIMENT']}] =====")
print(
    f"Macro BS-F1: {dev_summary['BS_F1']:.2f} ({dev_summary['BS_F1']/100:.4f}) | "
    f"BS-P: {dev_summary['BS_P']:.2f} | BS-R: {dev_summary['BS_R']:.2f} | "
    f"ROUGE-L: {dev_summary['ROUGE_L']:.2f} | Script: {dev_summary['Script']:.2f}%"
)
print(dev_lang_df.to_string(index=False))
print("\nTheo vùng (lang_region):")
print(dev_reg_df.to_string(index=False))
trained_adp = Path(CFG["OUTPUT_ROOT"]) / "_trained_adapter" / "lora.safetensors"
if trained_adp.exists():
    (RUN_DIR / "best_model").mkdir(parents=True, exist_ok=True)
    shutil.move(str(trained_adp), str(RUN_DIR / "best_model" / "lora.safetensors"))
    shutil.rmtree(trained_adp.parent, ignore_errors=True)
    print("Moved adapter to", RUN_DIR / "best_model" / "lora.safetensors")
print("Run directory:", RUN_DIR)
"""
    ),
]


def main() -> None:
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = ROOT / "taskqa_llm.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("Wrote", out)


if __name__ == "__main__":
    main()
