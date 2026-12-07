---
name: blp27-task2b-sprint
description: Orchestrates an autonomous time-boxed multi-agent research sprint for BLP-2027 Subtask 2B (Single-Model Multilingual Cultural QA across Bangla, English, Assamese, Hindi) on Kaggle RTX PRO 6000 (96GB) / L4x4 using TaskQA's tools/kaggle_run.py and tools/scheduler.py.
---

# BLP-2027 Subtask 2B Autonomous Sprint Orchestrator

Follow this flexible **Two-Loop Event-Driven Protocol** while strictly enforcing `AGENTS.md`.

## 1. Clock & Two Hard Time Fences (No Rigid Per-Wave Timers)
At session start, record `START_EPOCH` and `DEADLINE_EPOCH = START_EPOCH + WALLTIME_HOURS * 3600` in `runs/sprint_clock.json`. Check elapsed wall time before every dispatch:
- **Active Discovery & Iteration Zone (`0h -> T - 2h00m`)**: Run overlapping GPU waves + parallel subagent forensics/coding.
- **Fence 1 — Convergence Freeze (`T - 2h00m`)**: Stop launching new heavy backbone training (>45 min). Focus exclusively on **Subtask 2B compliant consolidation**: same-architecture weight merging (`model-merging` skill: LoRA Soup / TIES / DARE into 1 checkpoint), single-model `CULTURA-MBR` candidate count/temperature/utility tuning, Indic/Bangla normalization, and slice-specific prompt/retrieval gating.
- **Fence 2 — Unseal, Red-Team & Package Freeze (`T - 0h45m`)**: Run audited evaluation on `sealed_holdout` for at most 2 finalist single-model checkpoints, spawn a fresh-context **Red-Team Auditor** subagent to verify single-model rule compliance + zero `dev_test` leakage + 0 empty/wrong-language outputs, and write final submission + `runs/FINAL_SPRINT_REPORT.md` **at least 15 minutes before hard deadline**.

## 2. Multi-Agent Overlapping Execution (Zero GPU Idle Time)
Act as a lean **Research Coordinator**. Never serialize CPU research/coding with GPU execution:
1. **Bootstrap Turn (First 20–30 min)**:
   - Inspect `README.md`, `configs/`, `kaggle/queue.json`, `runs/accounts_inventory.json`, and existing leaderboard runs (`& $PY tools\kaggle_run.py runs --leaderboard`) so you build **on top of** existing `TaskQA` progress rather than starting from zero!
   - Ensure the current best baseline (or a new clean anchor) is running/scored, and run `& $PY tools\kaggle_run.py report <BEST_EXP>` to see real per-language (`bn`, `en`, `as`, `hi`) and 18-category bottlenecks immediately.
   - Concurrently spawn 2–3 `self` subagents as **Targeted SOTA Scouts** (using `literature_search_arxiv` / `literature_search_openalex` / `huggingface-papers`) focused specifically on the observed weak slices and Subtask 2B levers, writing verified findings to `docs/sota_cards_2b.md`.
2. **Continuous Outer/Inner Loop**:
   - **Inner Loop (Matched-Control Atomic Experiments)**:
     - Change **one orthogonal factor at a time** relative to the current best anchor so attribution is exact.
     - Always pass **Smoke Gate (`--set RUN_MODE=smoke`)** via `tools\kaggle_run.py push` before queuing full runs in `kaggle\queue.json` / `tools\scheduler.py`.
     - While Kaggle kernels execute asynchronously, immediately assign **Exp-Builder** subagents to prepare and smoke-test the next wave's candidate configs/modules.
   - **Outer Loop (Immediate Error Forensics & Fork-and-Flush)**:
     - Every time a run finishes, execute `tools\kaggle_run.py compare <ANCHOR> <CANDIDATE>` and `report <CANDIDATE>`.
     - Inspect **Worst-30 examples per weak language (`as`, `bn`, `hi`, `en`)** to classify failure modes:
       - *Language drift / code-switching* (answering in English/Hindi for Assamese/Bangla)
       - *Cultural factual hallucination* (missing regional entity knowledge)
       - *Verbosity / length mismatch hurting BERTScore Precision vs Recall* (`bert_score` Layer 9 penalizes fluff!)
       - *Unicode / script normalization mismatch* (`csebuetnlp` normalizer on `bn`, Indic script variants on `as`/`hi`)
     - **Fork-and-Flush Rule**: If 4 consecutive completed experiments fail to beat the anchor's Paired Bootstrap CI, STOP incremental tweaking on that axis — consult `brainstorming-research-ideas` / `creative-thinking-for-research` skills to pivot to an orthogonal axis below.

## 3. High-Prior Orthogonal Search Axes for Subtask 2B (Single Multilingual Model)
Target: Beat EvalAI Top 1 **`0.5634`** (`56.34`, `Learners ((mix_v7))`: `BS-P=0.5867`, `BS-R=0.5534`; Rank 2 `0.5355`; Baseline `0.5130`) and push past **`0.5750+`** on **`2B All Languages (macro)` = `(F1_bn + F1_en + F1_as + F1_hi) / 4`** (25% per language -> huge leverage on `as` & `bn`; primary leaderboard bottleneck is **low `BERTScore-R` relative to `BERTScore-P`**). Let actual slice error forensics dictate priority among these 5 Subtask-2B-legal axes (consult `.agents/skills/<skill>` before coding, and always use `Set-Location d:\TaskQA` / `powershell -NoProfile`):

1. **96GB RTX PRO 6000 Single Multilingual Backbone Scaling (`peft` / `unsloth`)**:
   - Scale beyond 7B using `--profile rtx` (96GB BF16): test strong Indic+Multilingual single backbones (`Qwen2.5-14B/32B-Instruct`, `Gemma-2/3-27B-IT`, `CohereForAI/aya-expanse-32b`) with high-rank LoRA/DoRA + rsLoRA trained jointly on all 4 languages.
2. **Low-Resource Balancing & Cultural Curriculum (`src/data_prep/`)**:
   - Temperature-based language upsampling (especially `as` and `bn`), cross-lingual cultural consistency augmentation from open public corpora (strictly excluding `dev_test`), and strict target-length/style alignment matching native references.
3. **Knowledge-Gated Cultural Retrieval (`faiss` / `sentence-transformers` -> `src/retrieval/`)**:
   - Hybrid BM25 + multilingual dense embeddings (`BAAI/bge-m3` / Indic embeddings) over curated regional Wikipedia/cultural sources.
   - **Critical Gate**: Add a relevance gate so noisy retrieved passages are omitted when similarity is low (preventing BERTScore Precision degradation).
4. **Direct Metric-Aligned RL / Preference Post-Training (`grpo-rl-training` / `simpo` / `trl`)**:
   - Post-train the SFT multilingual checkpoint with **GRPO** (or DPO/SimPO over sampled $K$-candidate pairs scored offline) using a composite verifiable reward:
     `R(x, y) = BERTScore_F1_lang(y, y*) - lambda_lang * I[lang(y) != lang(x)] - lambda_empty * I[len(y) == 0]`
5. **Single-Model Weight Merging & `CULTURA-MBR` Decoding (`model-merging` / `vllm` -> `src/inference/` & `src/postprocess/`)**:
   - Merge complementary LoRA adapters trained on different seeds/curricula/retrieval mixes **of the same base model** into **one single merged model** (Linear LoRA soup / TIES / DARE).
   - Use `vllm` fast batched sampling ($K = 8\text{--}32$) from that **single** model and select the `CULTURA-MBR` winner maximizing expected language-specific Layer-9 BERTScore F1, followed by `csebuetnlp` / Indic Unicode normalization and strict language-match fallback.