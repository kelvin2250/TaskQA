# ==============================================================================
# 1-CLICK INSTALLER CHO REPO TaskQA (BLP-2027 SUBTASK 2B) TRÊN ANTIGRAVITY IDE
# Cách chạy: Đặt file này vào thư mục gốc TaskQA\ rồi chạy trong PowerShell:
#   powershell -ExecutionPolicy Bypass -File .\setup_task2b_all_in_one.ps1
# ==============================================================================

$ErrorActionPreference = "Stop"
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$Root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }

Write-Host "==> [1/5] Kiểm tra thư mục gốc TaskQA: $Root" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path (Join-Path $Root "docs\_archive") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Root ".agents\skills\blp27-task2b-sprint") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Root "submissions\best_checkpoint") | Out-Null

$oldPrompt = Join-Path $Root "AUTONOMOUS_RESEARCH_PROMPT.md"
if (Test-Path $oldPrompt) {
    Move-Item -Force $oldPrompt (Join-Path $Root "docs\_archive\AUTONOMOUS_RESEARCH_PROMPT.md.bak")
    Write-Host "    Đã cất AUTONOMOUS_RESEARCH_PROMPT.md cũ vào docs\_archive\" -ForegroundColor Yellow
}

Write-Host "==> [2/5] Ghi file TaskQA\AGENTS.md (Chuẩn UTF-8)..." -ForegroundColor Cyan
$agentsMd = @'
# TaskQA Workspace Constitution — BLP-2027 Subtask 2B (Multilingual Cultural QA)

## 1. Hard Competition Rules & Real EvalAI Leaderboard Targets (Subtask 2B ONLY)
- **Target Track**: **`2B All Languages (macro)`** (`2B-bn`, `2B-en`, `2B-as`, `2B-hi` — Bangla, English, Assamese, Hindi). Do NOT spend compute on Subtask 2A monolingual-only tracks.
- **STRICT SINGLE-MODEL RULE (Subtask 2B)**: Every 2B answer across all four languages MUST be produced by **a single multilingual model trained on all four languages**.
  - **FORBIDDEN**: Multi-model / cross-family ensembling at test time (e.g., routing `bn` to Model A and `hi` to Model B, or blending outputs from Qwen + Gemma).
  - **ALLOWED & ENCOURAGED**:
    1. Training one unified multilingual model/adapter across `bn`, `en`, `as`, `hi` (leveraging **96GB VRAM on RTX PRO 6000** / `4×L4`).
    2. **Weight-space merging** (LoRA Soup / TIES / DARE merging of multiple checkpoints/adapters of the **same architecture** into **ONE single checkpoint** before final evaluation/submission).
    3. **Single-model test-time compute (`CULTURA-MBR`)**: Sampling $K$ candidates from that **single** model and selecting the Minimum Bayes Risk answer using the exact language-specific Layer-9 BERTScore F1 utility matrix.
    4. Shared knowledge-gated cultural retrieval (`src/retrieval/` or `RAG_PASSAGES_FILE` + `RAG_MIN_SCORE`) feeding into that single model, provided test/`dev_test` leakage is zero.
- **Official Ranking Metric (`2B All Languages (macro)` BERTScore F1)**:
  - **EXACT MACRO FORMULA**: Unweighted arithmetic mean across the 4 languages:
    $$\text{Macro BS-F1} = \frac{\text{F1}_{\text{bn}} + \text{F1}_{\text{en}} + \text{F1}_{\text{as}} + \text{F1}_{\text{hi}}}{4}$$
    *(Note: `TaskQA` reports both `0–100` scale, e.g. `56.34`, and `0–1` EvalAI scale, e.g. `0.5634`. Because each language carries **25.0% weight**, Assamese `as` [only 1,131 train / 157 dev rows] and Bangla `bn` have massive leverage on Macro BS-F1!)*
  - **Encoder Config** (Layer 9, `idf=False`, no baseline rescaling, inputs truncated to 512 tokens; empty answers score `0.0`; answer language & script MUST match question language):
    - `bn`: `csebuetnlp/banglabert` (**MUST** normalize with `csebuetnlp` normalizer; forbid Assamese `ৰ`/`ৱ`)
    - `en`: `bert-base-uncased`
    - `hi`, `as`: `ai4bharat/IndicBERTv2-MLM-only`
- **Verified EvalAI Public Leaderboard Benchmarks (`2B All Languages (macro)`)**:
  - **Official Organizer Baseline**: **`0.5130`** (`51.30` — `BS-P: 0.5635`, `BS-R: 0.4802`, `ROUGE-1: 0.2302`, `METEOR: 0.1372`)
  - **Current Rank 2 (`LinguaMind AI`)**: **`0.5355`** (`53.55` — `BS-P: 0.5701`, `BS-R: 0.5159`)
  - **CURRENT TOP 1 (`Learners ((mix_v7))`)**: **`0.5634`** (`56.34` — `BS-P: 0.5867`, `BS-R: 0.5534`, `ROUGE-1: 0.2876`, `ROUGE-L: 0.2338`, `METEOR: 0.2039`, `BLEU: 0.0474`)
  - **Campaign Goal**: Beat **`0.5634`** (`56.34`) with statistical significance (positive Stratified Paired Bootstrap 95% CI), push toward **`0.5750+`** (`57.50+`), and continue uncapped optimization until Convergence Freeze (`T+08h00m`), completing final packaging before `T+09h45m`.
  - **Key Bottleneck Insight (`BERTScore-R << BERTScore-P`)**: Across the leaderboard, Recall lags Precision heavily (`0.4802` -> `0.5159` -> Top 1's `0.5534`). Top 1 (`Learners ((mix_v7))`) won by lifting **BERTScore-R (+3.75 pts over Rank 2)** via strategic multilingual/cultural data mixture (`mix_v7`) and factual completeness without verbose filler that would hurt `BS-P`.
- **ZERO DATA LEAKAGE**: Never use `MultiNativQA` test or `dev_test` (`external/blp27_task2/data/dev_test/all.jsonl`) for training, LoRA adaptation, hyperparameter selection, BM25/dense RAG corpus indexing, or few-shot exemplars.

## 2. Mandatory Environment Locks & Workspace Tooling (Do NOT Reinvent Runner Scripts)
- **CRITICAL POWERSHELL `-NoProfile` & WORKSPACE PATH LOCK**:
  - This machine's default PowerShell `$PROFILE` automatically switches directory to `D:\vicoqa`!
  - Therefore: **(a)** EVERY PowerShell command session MUST begin with `Set-Location d:\TaskQA` (or use explicit `d:\TaskQA\...` paths), **(b)** whenever invoking nested `powershell` / `powershell.exe`, you **MUST** pass `-NoProfile` (`powershell -NoProfile -ExecutionPolicy Bypass ...`), and **(c)** NEVER read, modify, or write files inside `D:\vicoqa`.
- **Standard Local Binaries**:
  - Python 3.13: `$PY = "C:\Users\phatt\AppData\Local\Programs\Python\Python313\python.exe"`
  - `uv` (for `literature_search_arxiv` / `literature_search_openalex`): `$UV = "C:\Users\phatt\AppData\Local\Programs\Python\Python313\Scripts\uv.exe"` (also added to User `PATH`).
- **TaskQA Orchestration CLI (`README.md`)**:
  - **Notebook Generator** (edit `tools\make_llm_notebook.py`, never hand-edit `taskqa_llm.ipynb` directly):
    `Set-Location d:\TaskQA; & $PY tools\make_llm_notebook.py`
  - **Smoke Gate (2–5 min, mandatory before any full GPU run)**:
    `Set-Location d:\TaskQA; & $PY tools\kaggle_run.py push --experiment <EXP_ID> --name smoke --profile <rtx|l4x4> --kernel-source <STAGE_SLUG> --set RUN_MODE=smoke`
  - **Batch Parallel Queue Execution (14 Kaggle Accounts, all `L4x4` + `RTX PRO 6000 96GB` eligible)**:
    Register validated experiments in `kaggle\queue.json` and run `Set-Location d:\TaskQA; & $PY tools\scheduler.py`.
  - **Leaderboard, Slice Forensics & Stratified Paired Bootstrap Diff**:
    - `Set-Location d:\TaskQA; & $PY tools\kaggle_run.py runs --leaderboard`
    - `Set-Location d:\TaskQA; & $PY tools\kaggle_run.py report <EXP_ID>` (inspect Macro 4-lang `BS-F1`/`BS-P`/`BS-R` & 18 cultural categories)
    - `Set-Location d:\TaskQA; & $PY tools\kaggle_run.py compare <BASELINE_EXP> <CANDIDATE_EXP>` (automatically computes **Stratified Paired Bootstrap 95% CI** on Macro `ΔBS-F1` + per-language `ΔP`/`ΔR`)

## 3. Five Evidence Gates (Non-Negotiable)
1. **Full Traceability**: Every claimed score must map 1-to-1 to a recorded run in `runs/` with exact experiment ID, config, profile, and official scorer output. Never cherry-pick or fabricate numbers.
2. **Sealed Holdout & Anti-Winner's-Curse**: Use `dev` (`5,146` QA) for all iterative decisions (`SEAL_DEV_TEST=True` keeps `dev_test` sealed in `sealed_dev_test/`). Touch `tools\unseal_dev_test.py` at most twice right before final submission packaging. Require positive **Stratified Paired Bootstrap 95% CI** (`compare` output `PASS Gate 2`) over the matched control before promoting a new `best_anchor`.
3. **Verified Literature Grounding**: Never cite a paper without verifying it via search/arXiv/OpenAlex tools (`[Abstract-only]` tag if full text wasn't read). Attach an explicit **Kill Criterion** to every experiment before pushing to GPU.
4. **Always-Shippable Checkpoint**: Whenever a run becomes the new `2B All Languages (macro)` best anchor (verified single-model compliance + 4-language non-empty script-faithful answers), immediately copy its verified `submission_dev_test/task.zip` (and `task.jsonl`) to `submissions/best_checkpoint/`.
5. **Parallel Subagent Hygiene**: All subagents share the workspace (`inherit`). Isolate concurrent config/experiment additions cleanly, coordinate edits to `tools/make_llm_notebook.py` or `src/` through the coordinator, and always use `self` (not network-disabled `research`) when launching subagents for web/literature search.
'@
[System.IO.File]::WriteAllText((Join-Path $Root "AGENTS.md"), $agentsMd, $Utf8NoBom)

Write-Host "==> [3/5] Ghi file .agents\skills\blp27-task2b-sprint\SKILL.md..." -ForegroundColor Cyan
$sprintSkillMd = @'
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
'@
[System.IO.File]::WriteAllText((Join-Path $Root ".agents\skills\blp27-task2b-sprint\SKILL.md"), $sprintSkillMd, $Utf8NoBom)

Write-Host "==> [4/5] Ghi file KICKOFF_2B.md (Prompt ngắn để gọi @KICKOFF_2B.md)..." -ForegroundColor Cyan
$kickoffMd = @'
Kích hoạt skill `blp27-task2b-sprint` và `autoresearch` để chạy chiến dịch Autonomous Research **10 giờ** (đóng băng huấn luyện nặng ở `T+08h00m`, kiểm toán Red-Team & đóng gói xong toàn bộ trước `T+09h45m`) cho duy nhất **BLP-2027 Subtask 2B (`2B All Languages (macro)` — 1 model đa ngôn ngữ duy nhất cho cả 4 ngôn ngữ `bn`, `en`, `as`, `hi`)**:

### 1. Bảng Điểm Thật Trên EvalAI Public Leaderboard (`Split: 2B All Languages (macro)`) & Mục Tiêu
- **Official Organizer Baseline**: **`0.5130`** (`51.30` — `BERTScore-P: 0.5635`, `BERTScore-R: 0.4802`, `ROUGE-1: 0.2302`, `METEOR: 0.1372`).
- **Current Rank 2 (`LinguaMind AI`)**: **`0.5355`** (`53.55` — `BERTScore-P: 0.5701`, `BERTScore-R: 0.5159`).
- **CURRENT TOP 1 (`Learners ((mix_v7))`)**: **`0.5634`** (`56.34` — `BERTScore-P: 0.5867`, `BERTScore-R: 0.5534`, `ROUGE-1: 0.2876`, `ROUGE-L: 0.2338`, `METEOR: 0.2039`, `BLEU: 0.0474`).
- **Mục tiêu chiến dịch**: Đánh bại mốc **`0.5634`** (`56.34`) có ý nghĩa thống kê trên **Stratified Paired Bootstrap 95% CI**, hướng thẳng tới **`0.5750+`** (`57.50+`) và tiếp tục tối ưu không giới hạn trần cho tới mốc đóng băng `T+08h00m` (hoàn tất đóng gói nộp bài trước `T+09h45m`).

### 2. Chẩn Đoán Chiến Lược Cốt Lõi (Bắt Buộc Khai Thác)
- **Đòn bẩy công thức `2B All Languages (macro)`**: Điểm xếp hạng là trung bình cộng đều 4 ngôn ngữ `(F1_bn + F1_en + F1_as + F1_hi) / 4` (mỗi ngôn ngữ chiếm đúng **25%**). Dù Assamese (`as`) chỉ có `1,131` mẫu train / `157` mẫu dev (~3% tập dữ liệu), tăng `+4.0` điểm trên `as` sẽ kéo thẳng `+1.00` điểm (`+0.0100`) trên bảng tổng sắp!
- **Điểm nghẽn Recall (`BERTScore-R << BERTScore-P`)**: Toàn bộ leaderboard đang hụt `BERTScore-R` nặng so với `BERTScore-P` (`0.4802` ở Baseline, `0.5159` ở Rank 2). Top 1 `Learners ((mix_v7))` bứt phá nhờ kéo `BERTScore-R` vọt lên **`0.5534`** mà vẫn giữ `BERTScore-P` cao (`0.5867`) thông qua **data mixture (`mix_v7`)** + **độ phủ tri thức văn hóa địa phương** (trả lời trúng và đủ ý cốt lõi, không viết lan man làm tụt `P`).

### 3. Trạng Thái Xuất Phát & Quy Tắc Vận Hành Khép Kín
- **Hạ tầng đã sẵn sàng 100%**: 14 tài khoản Kaggle (`default`, `acc2`..`acc14`) đều đủ quyền **`rtx` (`RTX PRO 6000 96GB`)** và **`l4x4` (`4×L4 96GB`)**, đã upload sẵn `blp27-task2-data` và stage sẵn bộ chấm offline `stage-blp27-scorers` (có `csebuetnlp` normalizer chuẩn cho `bn` + 3 encoder Layer-9) cùng LLM nền.
- **An toàn môi trường**: Luôn `Set-Location d:\TaskQA` ở đầu mỗi lệnh (và thêm `-NoProfile` nếu gọi `powershell.exe` lồng nhau) để `$PROFILE` không bao giờ nhảy sang `D:\vicoqa`.
- **Khởi động ngay**: Ghi mốc `START_EPOCH` vào `runs/sprint_clock.json`, kiểm tra ngay `runs --leaderboard` & trạng thái các run có sẵn trong `D:\TaskQA` để kế thừa trực tiếp, đẩy ngay Wave GPU trên 14 tài khoản song song với Subagents mổ xẻ lỗi `Worst-30` (`ΔP` vs `ΔR` theo từng ngôn ngữ/vùng/18 chủ đề) + săn SOTA thực chiến cho đến khi vượt xa mốc **`0.5634`**!
'@
[System.IO.File]::WriteAllText((Join-Path $Root "KICKOFF_2B.md"), $kickoffMd, $Utf8NoBom)

Write-Host "==> [5/5] Tải chọn lọc 16 Open-Source Research Skills về .agents\skills\..." -ForegroundColor Cyan
$tmp = Join-Path $env:TEMP ("agy_skills_" + [guid]::NewGuid().ToString("N").Substring(0,8))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null

try {
    git clone --depth 1 https://github.com/Orchestra-Research/AI-Research-SKILLs.git "$tmp\orchestra"
    $keepOrchestra = @(
        "0-autoresearch-skill",
        "brainstorming-research-ideas",
        "creative-thinking-for-research",
        "peft", "unsloth", "trl-fine-tuning", "grpo-rl-training", "simpo",
        "dspy", "faiss", "sentence-transformers",
        "vllm", "model-merging", "rigor-reviewer"
    )
    Get-ChildItem -Path "$tmp\orchestra" -Recurse -Filter "SKILL.md" | ForEach-Object {
        $dir = $_.Directory
        if ($keepOrchestra -contains $dir.Name) {
            $destName = if ($dir.Name -eq "0-autoresearch-skill") { "autoresearch" } else { $dir.Name }
            Copy-Item -Recurse -Force $dir.FullName (Join-Path $Root ".agents\skills\$destName")
            Write-Host "    + Orchestra: $destName" -ForegroundColor Green
        }
    }

    git clone --depth 1 https://github.com/google-deepmind/science-skills.git "$tmp\gdm"
    Get-ChildItem -Path "$tmp\gdm\skills" -Directory | Where-Object {
        $_.Name -match "arxiv|openalex"
    } | ForEach-Object {
        Copy-Item -Recurse -Force $_.FullName (Join-Path $Root ".agents\skills\$($_.Name)")
        Write-Host "    + Google DeepMind: $($_.Name)" -ForegroundColor Green
    }

    git clone --depth 1 https://github.com/huggingface/skills.git "$tmp\hf"
    Get-ChildItem -Path "$tmp\hf\skills" -Directory | Where-Object {
        $_.Name -match "papers|datasets"
    } | ForEach-Object {
        Copy-Item -Recurse -Force $_.FullName (Join-Path $Root ".agents\skills\$($_.Name)")
        Write-Host "    + HuggingFace: $($_.Name)" -ForegroundColor Green
    }
}
finally {
    if (Test-Path $tmp) {
        Remove-Item -Recurse -Force $tmp
    }
}

Write-Host "`n==================================================================" -ForegroundColor Cyan
Write-Host "HOÀN TẤT SETUP CHO TaskQA (SUBTASK 2B)!" -ForegroundColor Green
Write-Host "1. Đã tạo: AGENTS.md, KICKOFF_2B.md, .agents\skills\blp27-task2b-sprint\SKILL.md"
Write-Host "2. Tổng số skills đã cài trong .agents\skills\: $((Get-ChildItem (Join-Path $Root '.agents\skills')).Count)"
Write-Host "3. Mở khung Chat mới trên Antigravity IDE, sửa điểm mục tiêu trong KICKOFF_2B.md, rồi gõ:"
Write-Host "   /goal /boost @KICKOFF_2B.md" -ForegroundColor Yellow
Write-Host "==================================================================" -ForegroundColor Cyan
