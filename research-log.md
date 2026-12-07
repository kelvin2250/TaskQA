# Research Log — BLP-2027 Subtask 2B 10-Hour Autonomous Sprint

## 2026-12-04 19:05 (+00h00m) — Bootstrap & Infrastructure Audit
- **Sprint Clock Initialized**: `runs/sprint_clock.json` (`START_EPOCH=1796385913.15`, Fence 1 Convergence Freeze at `T+08h00m`, Fence 2 Unseal/Red-Team at `T+09h15m`, Package Deadline `T+09h45m`).
- **20-Minute Agent Continuity Cron Active**: Scheduled recurring 20m heartbeat to guarantee zero GPU idle time and strict adherence to time fences.
- **Hardware & Quota Lock**: Locked exclusively to `--profile rtx` (`NvidiaRtxPro6000`, 96GB VRAM) across the 7 active Kaggle accounts (`default`, `acc2`..`acc7`), totaling **126.3 GPU hours**. `stage-qwen25-7b-instruct` and `blp27-task2-data` verified `ready` across all 7 accounts.
- **Critical Pre-Flight Bug Caught & Fixed**: Discovered `stage-blp27-scorers` was in `error` state across all 7 accounts due to HuggingFace Hub's Xet 404 redirect bug on legacy `bert-base-uncased` and unnecessary CoreML weight downloads. Patched `tools/setup_accounts.py` (`HF_HUB_DISABLE_XET=1`, canonical `google-bert/bert-base-uncased` mapped to `models/bert-base-uncased`, `coreml/*` & `onnx/*` excluded) and re-pushed `stage-blp27-scorers` across all 7 accounts simultaneously.
- **Parallel Subagents Dispatched**:
  1. `SOTA Scout Multilingual QA`: Surveying MultiNativQA (Hasan et al., 2025), 14B–32B Indic/Bangla/Assamese backbones, temperature mixing (`mix`), and gated cultural RAG -> `docs/sota_cards_2b.md`.
  2. `SOTA Scout MBR RL Merging`: Surveying BERTScore-aligned SimPO/DPO/GRPO, neural `CULTURA-MBR` utility calibration, and exact `ΔW` / TIES LoRA merging -> `docs/sota_mbr_rl_2b.md`.
  3. `Dataset and Metric Forensics`: Profiling `train` (37,301) and `dev` (5,146) (zero `dev_test` access) for length/framing/script/BM25 mechanics -> `runs/eda/deep_forensics_2b.md`.

## 2026-12-04 19:48 (+00h43m) — Wave 0 Passed, Wave 1 Saturated (6× RTX PRO 6000), Engine v2 & Wave 2 Queued
- **Wave 0 Smoke Gate Results (`--profile rtx`, 10 steps)**:
  - `W0-smoke-qwen7b`: `BS-F1 = 51.09` (`Script = 100.00%`, offline Layer-9 BERTScore + `csebuetnlp` normalizer + METEOR/ROUGE/BLEU verified).
  - `W0-smoke-qwen14b`: `BS-F1 = 52.63` (`as = 55.19`, `en = 59.16`, zero OOM on 96GB BF16).
  - `W0-smoke-qwen32b`: `BS-F1 = 52.39` (`as = 56.41`, `bn = 49.58`, zero OOM at 65GB BF16 + grad checkpointing).
  - `W0-smoke-aya32b`: Killed (`SOTA-C8`: gated + Aya-Expanse 23-lang pretraining excludes Bangla `bn` and Assamese `as`, scoring `8.49%` on BLEnD Assamese).
- **Wave 1 Live Across All 6 Active RTX PRO 6000 Accounts** (`acc3` hit weekly quota cap; dynamic routing enabled):
  - Running now: `W1-E1-lora-minimal-qwen7b` (`acc2`), `W1-E2-lora-geo-qwen7b` (`acc4`), `W1-E3-lora-bm25-qwen7b` (`acc5`), `W1-E4-lora-asup4-qwen7b` (`default`), `W1-B1-qwen14b-asup4` (`acc7`), `W1-B2-qwen32b-asup4` (`acc6`).
- **3 Subagent Reports Synthesized (`docs/sota_cards_2b.md`, `docs/sota_mbr_rl_2b.md`, `runs/eda/deep_forensics_2b.md`) & Engine v2 Deployed (`tools/make_llm_notebook.py`)**:
  1. `FastInvertedBM25` (`40x` faster bit-identical retrieval, saving ~13 min CPU time per run).
  2. `CLEAN_TRAIN` + `UNIMAX_MIX` (`41,306` clean 1-epoch examples: removes `2,585` wrong-script/1-3w fragment rows that caused Hindi `23w -> 36w` recall starvation; caps `as_in` at `3.5x` with exemplar dropout `0.20` and lifts `hi_in` to `1.35x`).
  3. `FILTER_EXEMPLARS` (`k=3`, `min_bm25=5.0`, eliminates `30%` ultra-short exemplar poisoning) + `PROMPT_MODE="slice_calibrated"` (Google PAA featured-snippet Question-Echo in Sentence 1, `<300` chars).
  4. `AS_ORTHO_FIX` (`\u09b0 -> \u09f0` + `0-9 -> ০-৯` matching `99.8%` `ৰ` and `100%` `০-৯` in `as` gold) + `SCRIPT_GUARD` (`100%` Script Fidelity on bare-number answers).
  5. Single-pass cached-embedding vectorized `CULTURA-MBR` (`34x-66x` faster, Recall-Tilted $F_\beta^\rho$ + 3-tier `MinPLogitsProcessor`), `SimPO+BC` on-policy preference post-training, and exact `float32` `DeltaW` `KnOTS-TIES` / `Linear` base-weight folding.
- **Wave 2 Hot-Queued into `kaggle/queue.json`**: `Qwen3-32B` (`enable_thinking=False`), `Qwen3-14B` (base + `NEFTune` seed 1337), `Gemma-3-27B-IT` (`262k` vocab, unwrapped `language_model`), plus `Qwen2.5-7B` & `Qwen2.5-14B` `UniMax-2B` matched controls.

## [2026-12-04T21:00+07:00 | T+01h55m] W1-E1 Harvested (`51.66`), Qwen3-32B Smoke (`as=62.25`), & Engine v2.1 Indic BPE Fix
- **First Full Run Harvested (`W1-E1-lora-minimal-qwen7b` on `acc2`)**:
  - `Dev Macro BS-F1 = 51.66` (`0.5166`, `BS-P = 54.60`, `BS-R = 49.85`), beating the Official Organizer Baseline (`0.5130`).
  - Per-language: `en = 57.40`, `bn = 50.39`, `as = 49.67`, `hi = 49.20`.
  - Official `format_checker` PASSED on `10,392` `dev_test` rows -> copied immediately to `submissions/best_checkpoint/task.zip` + `task.jsonl` (Gate 4 Always-Shippable Checkpoint).
  - Error check on `E1_lora_minimal` confirmed every single one of the 10 lowest-scoring dev examples was a 1-word Hindi fragment (`"1912"`, `"1904"`, `"फरवरी"`) caused by `14.57%` `1–4` word noisy answers in raw `hi_in` train.
- **`W2-smoke-qwen3-32b` (`acc6`) Completed (`BS-F1 = 53.69`, `as = 62.25`, `en = 58.85` in 10 smoke steps)**:
  - Direct inspection of `best_dev_scores.csv` uncovered a critical **Byte-Level BPE Indic Truncation Bug**: in Qwen2.5/Qwen3 tokenizers, `192` tokens equals ~120 English words ONLY ~26 Bangla/Assamese words (~6.5–7.5 tokens/word), so `encode_train_examples` (`[: 192] + [END_ID]`) previously chopped >27-word Indic gold answers mid-UTF8-byte and trained false premature `<|im_end|>`, while inference cut off mid-word with `\ufffd`.
  - **Engine v2.1 Deployed (`tools/make_llm_notebook.py` -> `taskqa_llm.ipynb`)** BEFORE `W2-C2-qwen3-32b-unimax`, `W2-C3-gemma3-27b-unimax`, `W2-C4-qwen3-14b-neftune-s1337`, `W2-A1`, and `W2-C5` launch:
    1. `encode_target_ids` uses `MAX_TARGET_TOKENS = 512` and omits `END_ID` on any outlier truncation so premature mid-word EOS is never trained.
    2. Language-adaptive `MAX_NEW_TOKENS_BY_LANG = {"en": 136, "hi": 288, "bn": 352, "as": 352}` + `REPETITION_PENALTY = 1.08`.
    3. `clean_answer` strips `\ufffd`, collapses consecutive repeated clauses, and trims any cut-off incomplete trailing clause back to the last complete sentence (`>= 13` words).
    4. Added zero-leakage on-the-fly `StaticCorpusBM25` for Wave 3 `wiki_cultural_4lang.jsonl`.

## [2026-12-05T12:45+07:00] Overnight Harvest (`57.60` & `57.26` Beat EvalAI Top 1 `56.34`), `Engine v2.3` & Wave 3A/3B Launch
- **Overnight Full Runs Harvested & Audited (`dev`, `5,146` QA)**:
  - **`W2-C4-qwen3-14b-neftune-s1337` (`acc2`)**: **`Dev Macro BS-F1 = 57.60` (`0.5760`)** (`P=59.37 / R=56.82`; `as=58.36, bn=55.47, en=60.54, hi=56.02` — **`+1.26` pts above EvalAI Top 1 `56.34`**, Stratified Paired Bootstrap 95% CI vs `W1-B1` `[+1.10, +2.11]`, `PASS Gate 2`). Had `33` `dev` / `67` `dev_test` boundary skips (`57.70` un-skipped).
  - **`W2-C1-qwen3-14b-unimax` (`acc6`)**: **`Dev Macro BS-F1 = 57.26` (`0.5726`)** (`P=59.82 / R=55.79`; `as=57.08, bn=55.40, en=60.72, hi=55.85` — **`0` fallbacks on both `dev` and `dev_test`**, `format_checker` PASSED -> **promoted immediately to `submissions/best_checkpoint/task.zip` + `task.jsonl`**). Pairwise Oracle `max(W2-C1, W2-C4) = 60.02`.
  - **`W1-B1-qwen14b-asup4` (`acc7`)**: `56.00` (`en=61.10`); **`W1-E4-lora-asup4-qwen7b` (`default`)**: `55.68`; **`W1-E3-lora-bm25-qwen7b` (`acc5`)**: `55.32`; **`W2-C2-qwen3-32b-unimax` (`acc4`, `v2.2` + `0.7x`)**: `55.21`; **`W3-smoke-qwen3-14b-rag` (`acc5`)**: `40.32` (exposed `generate_shard` `i += bsz` boundary skip bug).
- **Adapter Dataset Staged (`blp27-qwen3-14b-adapters`)**: Extracted `c1_s42_base.safetensors` (`490.06 MB`) and `c4_s1337_neft.safetensors` (`490.06 MB`) and uploaded private dataset across all 6 active RTX PRO 6000 accounts (`154.79h` free GPU quota).
- **Plan Persisted & `Engine v2.3` Deployed**: Wrote full brainstormed portfolio `S1`–`S7` & Wave 3A/3B/4 plan to `docs/exp_plan_w3_w4.md`, upgraded `tools/make_llm_notebook.py` (`Fixes 1–7`), regenerated `taskqa_llm.ipynb`, ran Wave 3A Smoke Gate, and launched 6-account Wave 3B RTX PRO 6000 execution (`W3-I1`, `W3-M0`, `W3-S1`, `W3-T3`, `W3-P0 -> W3-T4`, `W3-X1`).

## [2026-12-05T17:06+07:00] W3-P0 Completed (`Dev = 57.92`, PASS Gate 2!) & Auto-Chained W3-T4 on `acc7`
- **`W3-P0-synth-as-bridge` (`acc7`, `E17_synth_as_bridge/p0`) Completed**:
  - Verified `Engine v2.3` (`c4_clean` greedy, `0` skips, folded `nn.Linear`, `PromptSafeRepetitionPenalty=1.06`, `MultiPeriodLoopStopper`) reached **`Dev Macro BS-F1 = 57.92` (`0.5792`)** (`BS-P = 60.86`, `BS-R = 56.15`, `as = 57.88`, `bn = 56.39`, `en = 61.16`, `hi = 56.27`, `Script = 99.97%` — **`+1.58` pts above EvalAI Top 1 `56.34`**!).
  - **Gate 2 Stratified Paired Bootstrap 95% CI**:
    - Vs `W2-C1` (`57.26`): `Δ = +0.66`, 95% CI **`[+0.21, +1.11]`**, `p = 0.0025` -> **`PASS Gate 2`**!
    - Vs `W2-C4` (`57.60`, identical `c4_s1337_neft` checkpoint under `v2.1` vs `v2.3`): `Δ = +0.33`, 95% CI **`[+0.02, +0.63]`**, `p = 0.0155` -> **`PASS Gate 2`**!
  - Synthesized **`1,303` verified Assamese (`as_in`) cultural bridge QA pairs** in `as_bridge_train.jsonl` (clearing the `>= 900` Gate 3 threshold by `+403` pairs).
  - `W3-P0` set `EVAL_DEV_TEST=False` for rapid turnover; `submissions/best_checkpoint/` remains on verified `W2-C1` (`57.26`) until `W3-I1-qwen3-14b-merge-sweep` (`acc6`, `EVAL_DEV_TEST=True`) finishes packaging `dev_test` (~`18:10`).
- **Zero-Idle Auto-Dispatch**: `scheduler.py` (`task-627`) immediately pushed **`W3-T4-qwen3-14b-as-bridge`** onto `acc7` at `16:56:19` (`6/6` RTX PRO 6000 GPUs active).

## [2026-12-05T18:47+07:00] W3-I1 Merge Sweep Completed (`57.92`, Promoted to `best_checkpoint/`!) & `W3-M1` Dispatched on `acc6`
- **4-Spec Single-Kernel Merge Sweep (`W3-I1` on `acc6`)**:
  1. `c4_clean` (`Engine v2.3`): **`57.92`** (`P=60.86 / R=56.15`, `as=57.88, bn=56.39, en=61.16, hi=56.27`) -> **WINNER!**
  2. `linear_32_68` (`0.32 C1 + 0.68 C4`): `57.34` (`CI vs c4_clean = [-0.903, -0.268]`) — naive linear merge across independent random LoRA seeds suffered `-0.58` cross-basin interference!
  3. `slerp_28_72` (`0.28 C1 + 0.72 C4`): `57.34` (`CI vs c4_clean = [-0.931, -0.252]`) — SLERP without SVD subspace alignment also lost `-0.58`!
  4. `norm_knots_35_65` (`QR-KnOTS` SVD alignment + `norm_preserve=True`): **`57.91`** (`P=61.08 / R=55.99`, **`as=58.64` [`+0.76` over `c4_clean`!]**, `bn=56.24, en=61.06, hi=55.71`) — **QR-KnOTS recovered `+0.57` pts over Linear & SLERP**!
- **Gate 4 Promotion (`57.26 -> 57.92`)**:
  - Verified `format_checker` PASSED on `W3-I1` `submission_dev_test/task.jsonl` (`10,392` rows, `0` fallbacks, `Script = 99.97%`), copied `task.zip` (`SHA256 = 852E5B90F75CF6E9...`) + `task.jsonl` to `submissions/best_checkpoint/`.
- **Zero-Idle Refill on `acc6`**:
  - Queued `W3-M1-qwen3-14b-c4clean-mbr-dev` (`EVAL_DEV_TEST=False`, `K=17` on `as` / `K=7` on `hi,bn,en`, `~2.2h`) on `acc6` to measure pure `c4_clean` + `CULTURA-MBR` and export `dev_mbr_cands.jsonl` right before `W3-S1` & `W3-T4` complete for `W4-G1`.

## [2026-12-05T19:48+07:00] W3-T3 (`Seed 2027` Janus + Adaptive Budget) Completed (`Dev = 57.84`, New Precision Record `BS-P = 61.03`)
- **`W3-T3-qwen3-14b-janus-s2027` (`acc4`)**:
  - `Dev Macro BS-F1 = 57.84` (`0.5784`, **`BS-P = 61.03`**, `BS-R = 55.92`; `as = 57.83`, `bn = 56.35` [`bn_bd = 57.17`], `en = 60.88`, **`hi = 56.29`**).
  - Beat `c4_clean` (`57.92`) on `136` dev items (`|Δ| >= 15`), confirming strong multi-seed complementarity (`s2027` vs `s42` vs `s1337`).
  - Cached `best_model/lora.safetensors` locally at `kaggle/_dataset_staging/blp27-qwen3-14b-adapters/w3t3_janus.safetensors`; holding `acc4` (~15 min) for immediate Wave 4 `QR-KnOTS` merge launch as soon as `W3-S1` (`SimPO+BC` on `acc2`) completes.
