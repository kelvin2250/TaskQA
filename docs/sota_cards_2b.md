# Actionable SOTA Cards for BLP-2027 Subtask 2B (`2B All Languages (macro)`)

> **Target**: Beat Current EvalAI Top 1 **`Learners ((mix_v7))` = `0.5634`** (`BS-P: 0.5867`, `BS-R: 0.5534`) with positive Stratified Paired Bootstrap 95% CI on `dev` (`5,146` QA) and push toward **`>= 0.5750`** under the **STRICT SINGLE-MODEL RULE** on **Kaggle `RTX PRO 6000` (96GB BF16)** and **`4×NVIDIA L4` (96GB total)**.
> **Literature Verification**: Grounded in 24 verified papers documented in [literature/survey.md](file:///d:/TaskQA/literature/survey.md) (`literature-search-arxiv`, `literature-search-openalex`, `huggingface-papers`).

---

## Priority Ranking Matrix (Wave 2 -> Wave 3 Execution Order)

| Rank | Card ID | Intervention (Single-Model 2B Compliant) | Primary Lever | Expected Macro `ΔBS-F1` | Compute Profile & Time | Risk |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: |
| **1** | **SOTA-C1** | **Bidirectional `as`/`bn` Orthographic Guard + PAA Snippet Length-Anchored Prompting** | Zero-cost `as` token match + `BS-R`/`BS-P` balance | **`+0.35` to `+0.90` pts** (`+0.0035`–`+0.0090`) | `0` extra GPU hrs (applies to every run) | Very Low |
| **2** | **SOTA-C2** | **Scale Single 2B Backbone to `Qwen3-32B` (`enable_thinking=False`) & `Qwen3-14B` on 96GB BF16** | 119-lang / 36T-token parametric cultural recall | **`+1.40` to `+2.60` pts** over 7B anchor | `rtx` 96GB: `~75m` (14B) / `~145m` (32B) | Low |
| **3** | **SOTA-C3** | **Stage & Fine-Tune `unsloth/gemma-3-27b-it` (`language_model` unwrapped, 262k Vocab)** | Best Bangla/Hindi/Assamese subword fertility + local knowledge (`ECLeKTic`, `MILU`) | **`+1.50` to `+2.80` pts** over 7B anchor | `rtx` 96GB: `~130m` | Medium (unwrap vision tower) |
| **4** | **SOTA-C4** | **`UniMax-2B` Epoch-Capped Language & Region Mixture (`mix_v8` Core)** | Eliminates 8× `as` overfitting at 27B–32B while lifting `as` (`25%` wt) & `hi` + cutting steps 40% | **`+0.60` to `+1.30` pts** (`+1.8`–`+3.5` on `as`, `+0.6` on `hi`) | **Saves ~40% train time** on `rtx` / `l4x4` | Low |
| **5** | **SOTA-C5** | **Cross-Lingual Assam Knowledge Bridge (`hi_in`/`bn_in` Train -> `as_in` Synthetic PAA Pairs)** | Unlocks 2.2×–3.0× English/Indic Assam knowledge (`BLEnD`) without repeating `1,131` `as` rows | **`+0.50` to `+1.20` pts** Macro (`+2.0`–`+4.5` pts on `as`!) | `~25m` offline synthesis on `rtx` + SFT | Low–Med |
| **6** | **SOTA-C6** | **`SA-RetRobust` Wikipedia Lead-Snippet Gated Cultural RAG (`20231101.{as,bn,hi,en}`)** | Lifts `BS-R` on tail proper nouns (`literature`, `names`, `geography`, `immigration`) w/o `BS-P` drop | **`+0.40` to `+0.95` pts** | `15m` CPU/GPU index + `0` inference overhead | Medium |
| **7** | **SOTA-C7** | **Same-Architecture Multi-Seed / Multi-Mix LoRA Soup + Layer-9 `CULTURA-MBR` (`K=9..13`)** | Variance reduction + direct Bayes-optimal selection under official Layer-9 encoders | **`+0.55` to `+1.15` pts** (`BS-P` & `BS-R` joint lift) | `rtx` 96GB inference: `~35–50m` | Very Low |
| **8** | **SOTA-C8** | **NEGATIVE / KILL CARD: Do NOT Stage `aya-expanse-32b`, Narrow 7B Indic LMs, or Raw Long/Short External QA** | Saves 15–30 GPU-hours & prevents data leakage (`SpokenNativQA`) / length collapse | Prevents `-2.0` to `-8.0` pt regressions | Saves 4+ accounts | Zero |

---

## SOTA-C1: Bidirectional Eastern Nagari Script Repair (`as` + `bn`) & PAA Featured-Snippet Calibration

- **Literature & Forensic Grounding**:
  - `Hasan et al. (ACL 2025 Findings, 2407.09823v3)` `[Full-text verified]`: Gold MultiNativQA answers are Google "People Also Ask" featured snippets (`avg = 34.6–36.4` words; normalized Levenshtein edit distance `= 0.17` overall, `0.132` on `as`). Over-terse `"very concise"` SFT prompts caused `hi` (`0.606 -> 0.521`) and `bn_in` (`0.451 -> 0.421`) regressions (`Table 3`).
  - Empirical audit of `external/blp27_task2/data/train/{as,bn}.jsonl`:
    - `as` (`N=1,131`): `U+09F0` (`ৰ`) = `15,738` vs `U+09B0` (`র`) = `26` (**99.84% `U+09F0`**); `U+09AC` (`ব`) = `5,244`, `U+09F1` (`ৱ`) = `1,741`.
    - `bn` (`N=13,909`): `U+09B0` (`র`) = `172,032` vs `U+09F0` (`ৰ`) = `32` (**99.98% `U+09B0`**); `U+09AC` (`ব`) = `91,021` vs `U+09F1` (`ৱ`) = `4`.
- **Gap Identified in Current Codebase (`tools/make_llm_notebook.py` line 564)**:
  - `clean_answer(text, lang)` fixes `bn` (`\u09f0 -> \u09b0`, `\u09f1 -> \u09ac`), **but leaves leaked Bangla `\u09b0` (`র`) untouched when `lang == "as"`!**
- **Exact Implementation Spec (Coordinator Hook)**:
  1. In `clean_answer(text, lang)`:
     - When `lang == "as"`: `out = unicodedata.normalize("NFC", out).replace("\u09b0", "\u09f0")` *(Strictly DO NOT touch `\u09ac` `ব` in `as`, which is valid Assamese *ba*!)*.
     - Strip leaked trailing incomplete sentences if generation hits `MAX_NEW_TOKENS` mid-clause, and strip conversational prefixes in Bangla/Assamese/Hindi (`নিশ্চয়ই`, `অবশ্যই`, `নিশ্চয়`, `हाँ,`).
  2. Prompt Mode: Use `PROMPT_MODE = "native_complete"` (already defined at line 499 of `make_llm_notebook.py`! Instructs *"plain-text paragraph (typically 2 to 3 full sentences)... Naturally anchor your opening sentence to the specific topic/entity asked"*) paired with `EXEMPLAR_K = 2` same-`(lang, region)` BM25 exemplars (`CATEGORY_BOOST = 1.35`).
- **Expected Impact**:
  - `as` `ΔBS-F1`: `+0.8` to `+2.2` pts (both `ΔBS-P > 0` and `ΔBS-R > 0` via exact `IndicBERTv2` subword recovery on `ৰ`).
  - All 4 langs `ΔBS-R`: `+0.5` to `+1.2` pts from `"native_complete"` entity-anchored 2–3 sentence structure (`p50 = 28–38` words) vs terse 1-sentence generation.
- **Kill Criterion**:
  - Kill `"native_complete"` over `"geo_persona"` if `dev` Macro `BS-P` drops by `> 0.0080` (`0.80` pts) without at least `1.5×` larger gain in `BS-R`, or if `compare` Stratified Paired Bootstrap 95% CI on `dev` Macro `BS-F1` includes `<= 0`. Kill `\u09b0 -> \u09f0` post-filter if `dev` `as` `BS-F1` drops by even `0.0001` (can be verified offline in 30 seconds on any existing `dev` prediction file!).

---

## SOTA-C2: Scale Single 2B Backbone to `Qwen/Qwen3-32B` & `Qwen/Qwen3-14B` (Non-Thinking Mode)

- **Literature Grounding**:
  - `Qwen3 Technical Report (2505.09388v1)` `[Full-text verified]`: Pretrained on **36T tokens across 119 languages & dialects** (vs 29 in Qwen2.5). `Qwen3-14B-Base` beats `Qwen2.5-14B` and matches `Qwen2.5-32B` (`INCLUDE: 64.55 vs 64.35`; `MGSM: 79.20 vs 78.12`). `Qwen3-32B-Base` jumps to `MMMLU = 83.83`, `MGSM = 83.06`, `INCLUDE = 67.87` (`+3.52` pts over `Qwen2.5-32B`) and matches/beats `Qwen2.5-72B` on 10/15 benchmarks.
- **Critical Integration Requirement (`enable_thinking=False`)**:
  - `Qwen3` (`arch: Qwen3ForCausalLM`, supported natively in `transformers>=4.56` in `requirements-cloud.txt`) defaults to `<think>...</think>` mode! Without disabling thinking, `MAX_NEW_TOKENS=192` truncates inside `<think>`.
- **Exact Hyperparameters (`RTX PRO 6000` 96GB BF16)**:
  - **Stage Command**: `python tools/stage_llm_kaggle.py --repo Qwen/Qwen3-14B --short qwen3-14b --accounts ...` and `--repo Qwen/Qwen3-32B --short qwen3-32b --accounts ...` (`61.02 GB` safetensors, ungated Apache 2.0!).
  - **Config Overrides**:
    ```json
    {
      "MODEL_NAME": "Qwen/Qwen3-32B",
      "MODEL_HINT": "qwen3-32b",
      "CHAT_TEMPLATE_KWARGS": {"enable_thinking": false},
      "PROMPT_MODE": "native_complete",
      "EXEMPLAR_K": 2,
      "LORA_R": 32,
      "LORA_ALPHA": 64,
      "RSLORA": true,
      "LORA_DROPOUT": 0.05,
      "LEARNING_RATE": 1e-4,
      "WARMUP_RATIO": 0.06,
      "MICRO_TOKENS": 4096,
      "TOKENS_PER_BATCH": 16384,
      "GRADIENT_CHECKPOINTING": true,
      "MAX_NEW_TOKENS": 160
    }
    ```
    *(For `Qwen/Qwen3-14B`: `LEARNING_RATE = 1.5e-4`, `MICRO_TOKENS = 8192` on `rtx` or `4096` data-parallel across `4×L4`!)*
- **Expected Impact**:
  - `+1.40` to `+2.60` Macro `BS-F1` pts over `Qwen2.5-7B-Instruct`, driven primarily by **`ΔBS-R = +2.0` to `+3.5` pts** on `as`, `bn`, and `hi` factual cultural entities while raising `BS-P` by `+0.8` to `+1.5` pts.
- **Kill Criterion**:
  - Smoke Gate (`RUN_MODE=smoke`): Must confirm `0` `<think>` tags in raw outputs, `VRAM <= 84 GB` peak during training on `rtx`, and `100%` Script Fidelity across all 4 languages.
  - Full `dev` Gate: Kill `Qwen3-32B` if it fails to beat matched `Qwen3-14B` / `Qwen2.5-14B` control by **`>= +0.0040` (`+0.40` pts)** with positive 95% Bootstrap CI (if 14B ties 32B within `<0.3` pts, use 14B for 2.2× faster multi-seed soup + MBR!).

---

## SOTA-C3: `unsloth/gemma-3-27b-it` (`262k` Gemini Tokenizer + Unwrapped Causal LM on 96GB BF16)

- **Literature Grounding**:
  - `Gemma 3 Technical Report (2503.19786v1)` `[Full-text verified]` + `MILU (2411.02538v3)` `[Full-text verified]` + `Qwen2.5 Report Table 14 (2412.15115v2)` `[Full-text verified]`:
    - On `MILU` (`Table 3`), `Gemma-2-27B-IT` already achieved **`bn = 59.82%`, `hi = 61.25%`, `en = 73.70%`**, and even `Gemma-2-9B-IT` beat `Qwen2.5-32B-Instruct` on `BLEnD` cultural QA (`28.31` vs `27.88`!).
    - `Gemma-3-27B-IT` (`54.0 GB` BF16) introduces Gemini 2.0's balanced **262,208-token SentencePiece vocabulary**, `UniMax` 140-language pretraining, and `5:1` local/global attention (`sw=1024`, `<15%` KV-cache overhead), jumping **+6.5 pts** on `Global-MMLU-Lite` (`75.1`), **+2.9 pts** on `XQuAD Indic` (`77.8`), **+7.3 pts** on `ECLeKTic` cross-lingual local knowledge (`24.4`), and **`68.94` on `INCLUDE`** (beating `Qwen3-32B = 67.87` and `Qwen2.5-32B = 64.35`).
- **Critical Engineering Patch Required Before Smoke Test**:
  - Verified via `unsloth/gemma-3-27b-it/model.safetensors.index.json`: checkpoint is `Gemma3ForConditionalGeneration` (`gated: False`), containing `language_model.model.layers.*` AND `vision_tower.vision_model.encoder.layers.*` (`q_proj`, `k_proj`, `v_proj`).
  - **Coordinator 4-line hook in `make_llm_notebook.py`**:
    1. Load via `AutoModelForImageTextToText` / `Gemma3ForConditionalGeneration` (or `AutoModelForCausalLM` fallback) and immediately unwrap `if hasattr(model, "language_model"): model = model.language_model; gc.collect(); torch.cuda.empty_cache()` (strips unused 417M SigLIP vision encoder, avoids `token_type_ids` training requirement, and prevents LoRA from wrapping vision layers!).
    2. Ensure `tok` prepends `tok.bos_token_id` if `render_chat` doesn't already start with `<bos>` (`Table 4` of `2503.19786v1`), and include `<end_of_turn>` in `STOP_IDS` (`detect_end_token_id()` at line 791 of `make_llm_notebook.py` already detects `<end_of_turn>`!).
- **Exact Hyperparameters (`RTX PRO 6000` 96GB BF16)**:
  - `MODEL_NAME = "unsloth/gemma-3-27b-it"`, `MODEL_HINT = "gemma-3-27b-it"`
  - `LORA_R = 32`, `LORA_ALPHA = 64`, `RSLORA = True`, `LEARNING_RATE = 8e-5` (Gemma 3 post-norm/QK-norm prefers slightly lower LR `8e-5`–`1e-4` than 7B Qwen's `2e-4`), `WARMUP_RATIO = 0.06`, `MICRO_TOKENS = 4096`, `TOKENS_PER_BATCH = 16384`, `GRADIENT_CHECKPOINTING = True`.
- **Expected Impact**:
  - Highest single-model ceiling on **`bn` (`bn_bd` + `bn_in`)** and **`as`** due to 262k SentencePiece subword integrity + Gemini multilingual distillation: expected **`+1.50` to `+2.80` pts Macro `BS-F1`** over 7B baseline (`ΔBS-R = +2.2` to `+3.8` pts).
- **Kill Criterion**:
  - Smoke Gate (`RUN_MODE=smoke` on `rtx`): Must pass training + generation + `<end_of_turn>` clean stopping in `<6 min` with `0` NaN loss and `100%` Script Fidelity. If `Gemma-3-27B-IT` underperforms `Qwen3-32B` across *all four* languages on `dev` (`compare` 95% CI strictly negative), consolidate Wave 3 Weight Soup + MBR exclusively onto the `Qwen3-32B` family (since cross-family ensembling is forbidden in 2B!).

---

## SOTA-C4: `UniMax-2B` Epoch-Capped Language & Regional Data Mixture (`mix_v8` Core)

- **Literature Grounding**:
  - `Chung et al. (ICLR 2023, 2304.09151v1)` `[Full-text verified]` (`UniMax`): Naive temperature sampling repeats low-resource tail datasets too many times, causing **memorization overfitting that specifically emerges at 13B–32B model scales** (`Section 5.1`, lines 171–173). `UniMax` allocates budget as uniformly as possible across languages subject to a strict per-language epoch cap $N_{\max}$.
  - Dataset & Leaderboard Forensics:
    - Macro `2B-All` weights each language **25.0%**, yet raw `train` (`37,301`) is `bn=37.3%`, `en=34.8%`, `hi=24.9%`, `as=3.0%` (`1,131` rows).
    - Running `NUM_EPOCHS=2, AS_UPSAMPLE=4` (`E4`) repeats identical `as` examples **8 times** (`9,048` rows) and spends `74,602+` steps heavily dominated by `bn` and `en_qa`, while `hi` (`0.4699` lowest mT5 baseline; `0.336` highest edit variance) and `bn_in` (`58.5%` of `bn` `dev_test` vs `49.5%` of `bn` `train`) are under-weighted!
- **Exact `UniMax-2B` Sampling Recipe (Single Epoch Budget $\approx 44,500$ Examples)**:
  Instead of `NUM_EPOCHS=2` over naive concatenation (`81,388` rows), construct a **deterministic seed-controlled `UniMax` training schedule** (`NUM_EPOCHS = 1` over the mixed epoch, or `2` half-epochs with fresh negative/exemplar shuffles) where **no raw `as` row is seen more than $N_{\max} = 4$ times**:
  - `as_in` (`1,131` unique): **$3.5\times$** (`3,958` rows — each repeat paired with a *different* subset/order of `EXEMPLAR_K` in-context exemplars (`k=0, 1, 2`) so the prompt context is not byte-identical across repeats!).
  - `hi_in` (`9,288` unique): **$1.35\times$** (`12,539` rows — addresses Hindi's high lexical variance and lagging recall).
  - `bn_in` (`6,891` unique): **$1.10\times$** (`7,580` rows) + `bn_bd` (`7,018` unique): **$0.95\times$** (`6,667` rows) -> `bn` total = `14,247` rows (aligns with `bn_in`'s higher share in `dev_test` without hurting `bn_bd`).
  - `en_bd` (`4,761` unique): **$1.15\times$** (`5,475` rows) + `en_qa` (`8,212` unique): **$1.00\times$** (`8,212` rows) -> `en` total = `13,687` rows.
  - **Total = `44,431` SFT steps/examples** (`31.6%` faster than `E3`'s `74,602` and `45.4%` faster than `E4`'s `81,388`!), with effective share: `bn=32.1%, en=30.8%, hi=28.2%, as=8.9%` (rising to `~15%` `as` once non-repeating **SOTA-C5** Assamese bridge examples are added!).
  - **Exemplar Dropout (`p_drop = 0.20`)**: Drop `EXEMPLAR_K` to `0` on 20% of training instances so the LoRA adapter learns parametric cultural recall rather than purely copying BM25 neighbors!
- **Expected Impact**:
  - `+0.60` to `+1.30` pts Macro `BS-F1` over naive `NUM_EPOCHS=2, AS_UPSAMPLE=1` (`+1.8` to `+3.5` pts on `as`, `+0.5` to `+1.0` pts on `hi`), while **saving ~40% GPU runtime** on `rtx` 96GB!
- **Kill Criterion**:
  - Kill `UniMax-2B` over matched `E4_lora_as_up` (`NUM_EPOCHS=2, AS_UPSAMPLE=4`) if `dev` Macro `BS-F1` is not positive (`Δ < +0.0015`) OR if `bn`/`en` `dev` `BS-F1` regresses by `> 0.0030` (`0.30` pts).

---

## SOTA-C5: Cross-Lingual Assam Knowledge Bridge (`train` Pan-Indian `hi_in`/`bn_in` -> Native `as_in`)

- **Literature Grounding**:
  - `Myung et al. (NeurIPS 2024, BLEnD, 2406.09948v2)` `[Full-text verified]`: On identical Assam cultural questions (`Tables 10 & 11`), open 32B–70B LLMs score **`47.7%–51.3%` in English vs `17.4%–22.2%` in Assamese** (`2.15×–2.95×` latent-to-surface gap!).
  - `Qwen3 Technical Report (2505.09388v1, Section 4.3, line 306)` `[Full-text verified]` & `Shaham et al. (ACL 2024, 2401.01854v4)` `[Full-text verified]`: Explicitly adding cross-lingual / translation-aligned pairs during SFT unlocks pretrained high-resource knowledge in low-resource target scripts without overfitting on repeated native rows.
- **Zero-Leakage Construction Protocol (100% Self-Contained Offline on `rtx` 96GB)**:
  1. Filter **`external/blp27_task2/data/train/{hi,bn}.jsonl` ONLY** (`NEVER` `dev` or `dev_test`!) to `region == "in"` rows in pan-Indian / shared cultural categories (`plants`, `animals`, `weather`, `religion`, `sports`, `education`, `general`, `food_drinks`, `cloths`) whose question/answer does **not** mention Delhi-only or Kolkata-only municipal entities (`~1,800` candidate QA pairs, length `18–45` words).
  2. Plus extract **~1,200 Assamese Wikipedia (`wikimedia/wikipedia` `20231101.as`)** articles on Assam `literature` (`14.6%` of `as`!), `tradition` (Bihu, Sattriya, Namghar), `geography` (Brahmaputra, Majuli, Kaziranga, districts), `names` (Ahom kings, writers), and `food_drinks`, generating `(natural Assamese question, 25–40 word encyclopedic lead-snippet answer)` pairs using our staged `Qwen3-32B` / `Gemma-3-27B-IT` on Kaggle `rtx`.
  3. **Strict Quality & Orthography Filter**:
     - Enforce `script_ok(q, "as") and script_ok(a, "as")`.
     - Enforce `\u09b0 -> \u09f0` (`0` Bengali `র` leakage) and presence of native Assamese characters (`ৰ` or `ৱ`).
     - Enforce answer word count $\in [18, 45]$ words (matching `as_in` `p10=7, p50=28, p90=42` distribution!).
  4. Mix `2,000–2,500` verified synthetic `as` pairs (`weight = 1.0×` each, 1 pass only!) alongside `3.0×` authentic `train/as.jsonl` (`3,393` rows) inside **SOTA-C4** (`UniMax-2B`).
- **Expected Impact**:
  - Because `as` carries **25.0% of Macro `2B-All`**, lifting `as` `BS-F1` by **`+2.0` to `+4.8` pts** (`BS-R +3.0` to `+6.0` pts on Assam `literature`/`names`/`tradition`) directly yields **`+0.50` to `+1.20` pts on Macro `2B-All`**!
- **Kill Criterion**:
  - Kill synthetic `as` augmentation if `dev` `as` (`N=157`) `BS-P` drops by `> 0.0100` (`1.0` pt — indicating synthetic translationese/verbosity) OR if `compare` Stratified Paired Bootstrap 95% CI on `dev` Macro `BS-F1` vs `SOTA-C4` control is not strictly positive.

---

## SOTA-C6: `SA-RetRobust` Precision-Safe Wikipedia Lead-Snippet Gated Cultural RAG

- **Literature Grounding**:
  - `Yoran et al. (ICLR 2024, 2310.01558v2)` `[Full-text verified]`: Always-RAG causes 77% distractor-entity copying on noisy passages; exposing ~1,000+ SFT examples to a **50% top-1 relevant / 50% hard-negative passage mix** (`SA-RetRobust`) makes the LLM immune to noisy retrieval while boosting relevant-context gains by `+2.7` to `+3.3` pts (`Section 4`). Keep few-shot exemplars retrieval-free (`SA-NR`, `+2` to `+10` pts over `SA-R@1`!).
  - `Mallen et al. (ACL 2023, 2212.10511v4)` `[Full-text verified]`: Scaling to 27B/32B does *not* solve rare long-tail proper nouns (`log10(pop) < 4`); **BM25 excels on rare named entities**, and **per-category confidence gating (`Adaptive Retrieval`)** prevents the 10% parametric-to-wrong regression on popular/general queries.
- **Exact Offline Pipeline (`RAG_PASSAGES_FILE` Hook Already in `make_llm_notebook.py`!)**:
  1. **Zero-Leakage Corpus**: Stage `wikimedia/wikipedia` `20231101` **lead paragraphs only (first 2–3 sentences, capped at 75 words — matching Google PAA snippets!)** for:
     - `20231101.as` (all `12,338` Assamese articles — `<25 MB`!)
     - `20231101.bn` (`143,069` Bangla articles, tagged `bd` vs `in` where country cues appear)
     - `20231101.hi` (`163,093` Hindi articles)
     - `20231101.en` filtered to articles mentioning Qatar/Doha/GCC, Bangladesh/Dhaka, Assam, West Bengal/Kolkata, or Delhi/India (`~80,000` articles).
  2. **2-Stage Retrieval + Cross-Encoder Reranking**:
     - Stage 1: Unicode BM25 (`top-20`) + `BAAI/bge-m3` (`top-20`, enabling cross-lingual English/Bangla Assam snippet recall when Assamese Wikipedia lacks the entity!).
     - Stage 2: Rerank with **`BAAI/bge-reranker-v2-m3`** (already in `tools/stage_llm_kaggle.py` presets!).
  3. **`SA-RetRobust` Train + Strict Inference Gate**:
     - **During SFT**: Attach `1` passage (`<= 75` words) to `20%` of training rows (`10%` genuine `score >= 0.68`, `10%` hard-negative `rank-10` passage with unmodified gold answer) so LoRA learns selective attention.
     - **During Inference (`dev` / `dev_test`)**: Set `RAG_TOP_K = 1`, sweep `RAG_MIN_SCORE` on `dev` $\in \{0.65, 0.72, 0.78\}$, and restrict `RAG_CATEGORIES` to empirically verified entity-deficit slices on `dev` (`["literature", "names", "geography", "immigration", "events", "education"]`).
- **Expected Impact**:
  - `+0.40` to `+0.95` pts Macro `BS-F1` (`+0.8` to `+1.8` pts on entity-heavy categories `literature`, `names`, `immigration`, `geography`), lifting `BS-R` while holding `ΔBS-P >= -0.0015`.
- **Kill Criterion**:
  - Evaluate RAG gate **first at inference (`TRAIN=False, LOAD_ADAPTER=...`) on `dev`**, then with `SA-RetRobust` SFT. **Immediately kill RAG** for any category or language where `dev` `ΔBS-F1 <= 0` or `ΔBS-P < -0.0030`, or if overall Stratified Paired Bootstrap 95% CI on `dev` does not clear `0` (`PASS Gate 2`).

---

## SOTA-C7: Single-Architecture LoRA Weight Soup + Exact Layer-9 `CULTURA-MBR` (`K = 9..13`)

- **Literature & Metric Grounding**:
  - `Dang et al. / Aya Expanse (2412.04261v1, Section 5.1, line 68)` `[Full-text verified]` & `Gemma 3 (2503.19786v1, WARM/WARP)`: Merging SFT/post-trained checkpoints of the **same base model** (`SOUP_ADAPTERS` in `make_llm_notebook.py` lines 732–755, which constructs the exact block-rank-$Kr$ linear operator $\frac{1}{K}\sum_{i=1}^K \Delta W_i$ as **ONE single model** before inference!) yields `+5.1%` win-rate improvement without extra inference cost.
  - **Exact Metric-Aligned Minimum Bayes Risk (`DECODE_MODE="mbr_bertscore"`, lines 1161–1183)**:
    - Because official evaluation uses **unrescaled Layer-9 greedy cosine BERTScore F1** (`csebuetnlp/banglabert`, `bert-base-uncased`, `ai4bharat/IndicBERTv2-MLM-only`), selecting
      $$\hat{y} = \arg\max_{y_a \in \mathcal{C}} \frac{1}{|\mathcal{C}|} \sum_{y_b \in \mathcal{C}} \text{BS-F1}_{\text{Layer9},\,\ell}(y_a, y_b)$$
      over `1` greedy + `SAMPLE_N` sampled candidates from that **single merged model** directly maximizes expected official metric under the model's posterior!
    - **Why MBR simultaneously lifts BOTH `BS-P` and `BS-R`**: Outlier hallucinations in individual samples have low Layer-9 cosine similarity with other samples (penalized on `BS-P`), while overly truncated 1-clause samples miss consensus entities present across the sample pool (penalized on `BS-R`). The MBR centroid naturally selects a complete, hallucination-free 25–38 word answer!
- **Exact Hyperparameters**:
  1. **Adapter Soup (`SOUP_ADAPTERS`)**: Merge `K = 3` diverse adapters on the **winning single backbone** (e.g., Seed 42 `UniMax-2B` + Seed 1337 `UniMax-2B + NEFTune alpha=5` + Seed 2027 `UniMax-2B + SA-RetRobust`). *Note: `make_llm_notebook.py` line 741 uses exact rank-$Kr$ concatenation `(lora_A cat dim 0, lora_B/K cat dim 1)`, which is mathematically exact to averaging $\frac{1}{K}\sum B_i A_i$ with zero cross-term interference!*
  2. **Layer-9 MBR (`DECODE_MODE = "mbr_bertscore"`)**:
     - `SAMPLE_N = 8` (total `9` candidates = `1` greedy + `8` sampled; upgrade to `SAMPLE_N = 12` -> `13` candidates on `rtx` 96GB for final anchor!).
     - Sweep `SAMPLE_TEMPERATURE` $\in \{0.55, 0.70\}$, `SAMPLE_TOP_P = 0.90` on `dev`. (At 27B–32B scale, `T = 0.55–0.65` preserves Indic/Assamese orthographic precision better than `T = 0.85+`!).
- **Expected Impact**:
  - LoRA Weight Soup: `+0.25` to `+0.45` pts Macro `BS-F1` over best single seed.
  - Exact Layer-9 `CULTURA-MBR` (`K=9..13`): **`+0.40` to `+0.80` pts Macro `BS-F1`** (`ΔBS-P +0.5` to `+0.9` pts, `ΔBS-R +0.3` to `+0.7` pts) — combined **`+0.65` to `+1.20` pts** pure single-model test-time gain!
- **Kill Criterion**:
  - Both `SOUP_ADAPTERS` and `mbr_bertscore` require **zero retraining** (`TRAIN=False`). Promote only if `kaggle_run.py compare <SINGLE_GREEDY> <SOUP_MBR>` passes Gate 2 (`95% Bootstrap CI lower bound > 0`) and maintains `100%` Script Fidelity across all 4 languages.

---

## SOTA-C8: Negative Evidence & Hard Guardrails Card (What NOT to Run in Wave 2–3)

1. **DO NOT stage or train `CohereForAI/aya-expanse-32b` (`2412.04261`)**:
   - **Verified Reasons**: (a) Returns `HTTP 401 Unauthorized` (gated) on Hugging Face; (b) Trained on only 23 languages (**excludes Bangla `bn` and Assamese `as`**); (c) `Aya-23-35B` scores `32.90%` on `MILU` Bangla (`-26.92` pts behind `Gemma-2-27B-IT`) and `8.49%` on `BLEnD` Assamese.
2. **DO NOT use narrow 3B–7B Indic/Bangla continual-pretrained models (`sarvam-1`, `OpenHathi-7B`, `Navarasa-2.0`, `TituLLM-3B`) for Subtask 2B**:
   - **Verified Reasons**: Across `MILU` (`2411.02538`), `SANSKRITI` (`2506.15355`), and `TituLLMs` (`2502.11187`), small continual-pretrained Indic models score `25%–38%` on factual/cultural benchmarks due to catastrophic world-knowledge forgetting and lack multi-script `bn`+`en`+`as`+`hi` capacity.
3. **DO NOT touch `QCRI/SpokenNativQA` (`LEAKAGE BAN`)**:
   - **Verified Reason**: Contains `2,322` `english_qa` test queries = BLP-2027 `dev_test` (`AGENTS.md` Zero-Leakage rule).
4. **DO NOT mix raw `CaLMQA` (300–450 token long-form answers) or raw `MMCQA-SemEval27` / `IndicQA` (1–3 word answers) directly into SFT**:
   - **Verified Reason**: MultiNativQA gold answers tightly cluster around `23–39` words (`1–3` sentence Google PAA snippets). Mixing 400-token essays collapses `BS-P`; mixing 2-word spans collapses `BS-R`.
