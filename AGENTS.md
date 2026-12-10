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
2. **Dev-Test Reporting & Anti-Winner's-Curse**: Use `dev` (`5,146` QA) for all iterative decisions. `SEAL_DEV_TEST=True` stores scored `dev_test` results in `sealed_dev_test/`. Completed runs with saved scores may be unsealed for reporting using `tools\unseal_dev_test.py`, with no numeric cap and an audit entry for each newly disclosed run. Require positive **Stratified Paired Bootstrap 95% CI** on `dev` (`compare` output `PASS Gate 2`) over the matched control before promoting a new `best_anchor`.
3. **Verified Literature Grounding**: Never cite a paper without verifying it via search/arXiv/OpenAlex tools (`[Abstract-only]` tag if full text wasn't read). Attach an explicit **Kill Criterion** to every experiment before pushing to GPU.
4. **Always-Shippable Checkpoint**: Whenever a run becomes the new `2B All Languages (macro)` best anchor (verified single-model compliance + 4-language non-empty script-faithful answers), immediately copy its verified `submission_dev_test/task.zip` (and `task.jsonl`) to `submissions/best_checkpoint/`.
5. **Parallel Subagent Hygiene**: All subagents share the workspace (`inherit`). Isolate concurrent config/experiment additions cleanly, coordinate edits to `tools/make_llm_notebook.py` or `src/` through the coordinator, and always use `self` (not network-disabled `research`) when launching subagents for web/literature search.
