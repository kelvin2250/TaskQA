# BLP-2027 Subtask 2B (`2B All Languages (macro)`) — Deep Quantitative Dataset & Layer-9 BERTScore Forensics

> **Zero-Leakage Compliance Certificate**: All metrics, distributions, examples, and retrieval simulations in this report were computed strictly on `external/blp27_task2/data/train/all.jsonl` (**37,301** rows) and `external/blp27_task2/data/dev/all.jsonl` (**5,146** rows) via `runs/eda/run_deep_forensics_2b.py` and `runs/eda/extra_probes.py`. `dev_test` was never opened or inspected.

---

## Executive Summary: Top 7 High-Leverage Discoveries to Beat `0.5634` (`Learners ((mix_v7))`)

1. **Why `BERTScore-R << BERTScore-P` (Two Compounding Root Causes)**:
   - **Cause A — Severe `train -> dev` Short-Fragment Contamination Shift in Hindi (`hi_in`) & English-Qatar (`en_qa`)**: In `hi_in` (`25.0%` of Macro BS-F1!), `train` contains **14.57%** ultra-short `1–4` word fragments (`26.80%` $\le 10$ words; `25.10%` lacking end punctuation; median = **23.0 words / 126 chars**). In `dev` `hi_in`, `1–4` word fragments drop **3.7×** to **3.97%**, `36–80` word paragraphs jump from `36.12%` to **51.71%**, and median answer length jumps **+56.5%** to **36.0 words / 196 chars**! Similarly, `en_qa` $\le 4$-word fragments drop **7.0×** from `3.65%` (`train`) to **0.52%** (`dev`, median = **41.0 words**). Standard SFT on unfiltered `train` + unfiltered BM25 exemplars teaches the model to emit short answers that starve Layer-9 `BS-R`.
   - **Cause B — Exemplar Length Poisoning in `RegionalExemplarBank`**: Under current `EXEMPLAR_K=2` over unfiltered `train_all`, **29.32%** of `hi_in` `dev` prompts and **30.43%** of `bn_in` `dev` prompts inject at least one ultra-short ($\le 6$-word) training answer into the few-shot context, directly inducing short single-clause generations at test time.
   - **Why `Learners ((mix_v7))` Won on Recall (`BS-R = 0.5534` vs Rank 2's `0.5159`)**: Filtering/downweighting ultra-short ($\le 4$-word) fragments, wrong-script noise (`303` rows in `train`), and web-dump outliers ($> 100$ words) during SFT + exemplar indexing (`mix_clean`), combined with Assamese/Hindi temperature balancing, directly eliminates the short-answer bias and aligns output length with `dev`'s `180–280` character encyclopedic paragraphs.
2. **The Universal ~300–320 Character Google Featured Snippet Cliff (`BS-P` Ceiling)**:
   - Across **all 6 `(lang, region)` slices**, `p90–p95` character length hits a sharp ceiling at **278–321 characters** (`97.1%–98.9%` of `en_qa`, `bn_in`, `as_in`, `hi_in` and `88.7%–91.3%` of `en_bd`, `bn_bd` `dev` answers are $\le 320$ chars). Generating `2–3` dense factual sentences (**180–280 chars**: ~`25–38` words in `bn`/`as`, ~`32–48` words in `hi`, ~`35–48` words in `en`) maximizes `BS-R` without crossing the 320-char cliff where `BS-P` degrades.
3. **Sentence-1 Question-Subject Echo = Free Unweighted Layer-9 `BS-R` + `BS-P`**:
   - Official BERTScore uses `idf=False` and `rescale_with_baseline=False`, weighting every reference subword equally. In `dev`, **63.7%–77.1%** of gold answers restate the question's core subject/entity in **Sentence 1**, and **34.8%–47.7%** of question content words appear verbatim in the gold answer. Prompting/training the model to **always open Sentence 1 by restating the question subject in native prose** locks in near-`1.0` cosine matches on `20%–30%` of gold reference tokens immediately, and eliminates `0.0` script-fidelity failures on numeric answers (`"১৯৮৭"` $\to$ `script_ok=False` because digits have no script!).
4. **12× Leaderboard Leverage on Assamese (`as_in`) + Missing `clean_answer` Guardrail (`\u09b0 -> \u09f0` & `0-9 -> ০-৯`)**:
   - One `as_in` `dev` question (`N=157`) is worth **15.92 basis points** of `2B All Languages (macro)` BS-F1 — **12.0×** one `bn` question (`1.33 bp`) and **8.2×** one `hi` question (`1.94 bp`).
   - `as_in` gold answers use Assamese `ৰ` (`\u09f0`) in **99.36%** of `dev` rows (`2,252` chars) and **100.0% Bengali/Assamese digits (`০-৯`)** (`0.0%` ASCII `0-9`!). Bangla `র` (`\u09b0`) appears only `7` times in `dev` (`3` rows, all typos like `গ্রীষ্মমণ্ডলীয়`). Currently `clean_answer()` converts `\u09f0 -> \u09b0` for `bn`, **but lacks `\u09b0 -> \u09f0` for `as`!** Adding `\u09b0 -> \u09f0` (and ASCII digit $\to$ `০-৯` outside URLs) for `lang == "as"` fixes `IndicBERTv2` subword fragmentation on leaked Bangla `র` for free. *(Warning: NEVER map `ব` `\u09ac` $\to$ `ৱ` `\u09f1` in `as`; `ব` occurs `5,244` times legitimately in `as` `train`!)*
5. **Regional Digit Script Divergence**:
   - `as_in`: **100.0%** `০-৯` | `bn_bd`: **74.5%** `০-৯` | `bn_in`: **65.8%** ASCII `0-9` (`35.9%` `০-৯`) | `hi_in`: **97.3%** ASCII `0-9` (`2.95%` Devanagari `०-९`) | `en_bd`/`en_qa`: **100.0%** ASCII `0-9`. Explicitly specify `"ASCII digits 0-9"` in `hi_in` persona and `"Assamese digits ০-৯"` in `as_in` persona!
6. **Training Data Hygiene (`360+` Corrupted / Wrong-Language Rows in `train`)**:
   - `train` contains **34** `en_bd` rows that are 100% Bangla Q&A, **23** `en_qa` rows that are 100% Arabic Q&A, **44** `bn_in` rows with English questions, and **117** `hi_in` + **94** `bn_in` answers failing `script_ok` (including `0`-word punctuation-only answers in `hi_in`). Dropping wrong-script training rows prevents cross-lingual generation misfires in a unified 2B model.
7. **BM25 Exemplar Upgrade (`EXEMPLAR_K=3` + Quality-Filtered Pool + `FastInvertedBM25` Saving ~12 Min/Run)**:
   - Moving `EXEMPLAR_K` from `2` $\to$ `3` over a **quality-filtered `train` pool** (`10 <= words <= 65`, `script_ok=True`, $\le 2$ newlines) boosts gold answer vocabulary coverage by **+5.4 to +6.6 pts** across all 6 regions, cuts exemplar-to-gold length MAE by up to **4.0 words**, and eliminates short-snippet style poisoning.
   - Replacing linear-scan `PureBM25` in `tools/make_llm_notebook.py` with a 15-line `FastInvertedBM25` produces **bit-identical** scores **30× faster** (`2.68s` vs `~80s` on `5,146` queries), saving **~12–14 minutes of single-core CPU time on every Kaggle GPU run** (`56,232` total train+dev+dev_test queries).

---

## 1. Split & Distribution Shift Check (`train` vs `dev`) & Temperature Sampling

### 1.1 Split Integrity & Exact Question Overlap
- **Row Counts**: `train = 37,301` (`37,039` unique questions), `dev = 5,146` (`5,141` unique questions). Zero ID overlap (`0`).
- **Question Overlap (`train` $\cap$ `dev`)**: Only **70** `dev` questions (`1.36%`) match a `train` question verbatim (**87** rows = `1.69%` after Unicode word normalization; among those 87 pairs, mean gold answer word Jaccard is `0.446` and `27.6%` share essentially the same snippet). Thus `98.3%` of `dev` tests genuine generalization and topical neighborhood transfer rather than exact memorization.

### 1.2 Language & `(lang, region)` Proportions + Per-Item Leaderboard Leverage

| Language / Slice | `train` Rows | `train` % | `dev` Rows | `dev` % | In-Lang Share (`tr` / `dv`) | EvalAI Macro Weight | Macro Leverage per `dev` Item |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **Bangla (`bn`)** | **13,909** | 37.29% | **1,883** | 36.59% | 100% / 100% | **25.00%** | `1.328 bp` (`1.00×`) |
| ↳ `bn_bd` (Bangladesh) | 7,018 | 18.81% | 953 | 18.52% | 50.46% / 50.61% (`1.003×`) | 12.65% | `1.328 bp` |
| ↳ `bn_in` (India / WB) | 6,891 | 18.47% | 930 | 18.07% | 49.54% / 49.39% (`0.997×`) | 12.35% | `1.328 bp` |
| **English (`en`)** | **12,973** | 34.78% | **1,820** | 35.37% | 100% / 100% | **25.00%** | `1.374 bp` (`1.03×`) |
| ↳ `en_bd` (Bangladesh) | 4,761 | 12.76% | 656 | 12.75% | 36.70% / 36.04% (`0.982×`) | 9.01% | `1.374 bp` |
| ↳ `en_qa` (Qatar) | 8,212 | 22.02% | 1,164 | 22.62% | 63.30% / 63.96% (`1.010×`) | 15.99% | `1.374 bp` |
| **Assamese (`as_in`)** | **1,131** | **3.03%** | **157** | **3.05%** | 100% / 100% (`1.000×`) | **25.00%** | **`15.924 bp` (`11.99×`)** |
| **Hindi (`hi_in`)** | **9,288** | 24.90% | **1,286** | 24.99% | 100% / 100% (`1.000×`) | **25.00%** | `1.944 bp` (`1.46×`) |
| **Total** | **37,301** | 100.00% | **5,146** | 100.00% | — | **100.00%** | — |

*(Note: `1 bp` = `0.01` on the `0–100` Macro BS-F1 scale = `0.0001` on EvalAI's `0–1` scale. Improving `as_in` by `+4.0` BS-F1 lifts overall Macro BS-F1 by **`+1.00` full point (`+0.0100`)**! Also note `en_qa` is `64.0%` of English while `en_bd` is `36.0%`.)*

### 1.3 Exact Temperature Sampling Weights $p_l \propto N_l^\alpha$ & Epoch Multipliers

Let $N_{\text{bn}}=13,909$, $N_{\text{en}}=12,973$, $N_{\text{hi}}=9,288$, $N_{\text{as}}=1,131$ ($N_{\text{tot}}=37,301$). Below are both:
- **Fixed-37.3k Budget Multipliers** ($m_l^{\text{fixed}} = \frac{p_l N_{\text{tot}}}{N_l}$, which downsamples `bn`/`en` if $\alpha < 1$), and
- **Zero-Downsampling Multipliers** ($m_l^{\text{up}} = (N_{\text{bn}}/N_l)^{1-\alpha}$, anchoring `bn = 1.00×` so 100% of clean `bn`/`en` data is seen every epoch!).

| $\alpha$ | $p_{\text{bn}}$ | $p_{\text{en}}$ | $p_{\text{hi}}$ | $p_{\text{as}}$ | Fixed-37.3k Multipliers (`bn` / `en` / `hi` / `as`) | Zero-Downsample Multipliers (`bn` / `en` / `hi` / `as`) | Total Rows/Epoch (Zero-Downsample) |
| :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **`1.0`** *(Natural)* | 0.3729 | 0.3478 | 0.2490 | 0.0303 | `1.000×` / `1.000×` / `1.000×` / `1.000×` | `1.000×` / `1.000×` / `1.000×` / `1.000×` | 37,301 |
| **`0.7`** | 0.3474 | 0.3308 | 0.2618 | 0.0600 | `0.932×` / `0.951×` / `1.052×` / `1.978×` | `1.000×` / `1.021×` / `1.129×` / `2.123×` | 40,041 |
| **`0.5`** *(Sqrt — Rec.)* | **0.3259** | **0.3148** | **0.2663** | **0.0929** | `0.874×` / `0.905×` / `1.070×` / **`3.065×`** | **`1.000×` / `1.035×` / `1.224×` / `3.507×`** | **42,674** |
| **`0.3`** *(Aggressive)* | **0.2997** | **0.2935** | **0.2655** | **0.1412** | `0.804×` / `0.844×` / `1.066×` / **`4.656×`** | **`1.000×` / `1.050×` / `1.327×` / `5.793×`** | **46,404** |
| **`0.0`** *(Uniform 25%)* | 0.2500 | 0.2500 | 0.2500 | 0.2500 | `0.670×` / `0.719×` / `1.004×` / `8.245×` | `1.000×` / `1.072×` / `1.498×` / `12.298×` | 55,636 |

> **Engineering Verdict on Sampling**:
> - $\alpha = 0.0$ (`12.3×` Assamese = `24.6` effective passes over `1,131` rows in a 2-epoch run) will severely overfit `as_in` memorization and degrade generalization!
> - Current `AS_UPSAMPLE = 4` (`E4_lora_as_up`) corresponds closely to **Zero-Downsampling $\alpha \approx 0.45$** (`as` = `4,524` rows, `9.7%` of batch tokens), **except `hi_in` gets under-weighted once noisy short `hi_in` rows are cleaned**!
> - **Optimal SFT Mixture (`mix_clean_a04`)**: After filtering corrupt/ultra-short training rows (which removes ~`15%` of `hi_in` and `bn_in`), set **`AS_UPSAMPLE = 5`** (or `4`–`5` with NEFTune) and **`HI_UPSAMPLE = 1.35`** (duplicating a random `35%` of clean `hi_in` per epoch) to hit the exact $\alpha \approx 0.35\text{–}0.45$ sweet spot without discarding a single clean `bn` or `en` example.

### 1.4 Category Distribution Across `(lang, category)` (All 18 Topics)

| Category | `train` (`%`) | `dev` (`%`) | `bn` (`tr`/`dv`) | `en` (`tr`/`dv`) | `as` (`tr`/`dv`) | `hi` (`tr`/`dv`) | `dev` Word `p10 / p50 / p90` | `dev` Sent-1 Echo |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `general` | 4,514 (12.1%) | 672 (13.1%) | 1300 / 166 | 2582 / 408 | 129 / 17 | 503 / 81 | `10 / 35.5 / 53` | 70.2% |
| `food_drinks` | 3,226 (8.7%) | 483 (9.4%) | 679 / 90 | **2201 / 330** | **38 / 8** | 308 / 55 | `13 / 39.0 / 53` | 72.5% |
| `plants` | 2,548 (6.8%) | 376 (7.3%) | 635 / 102 | 1100 / 136 | **73 / 17** | 740 / 121 | `10 / 37.5 / 53.5` | 75.3% |
| `religion` | 2,251 (6.0%) | 285 (5.5%) | 919 / 103 | 760 / 107 | 97 / 11 | 475 / 64 | `10 / 31.0 / 50` | 67.4% |
| `business` | 2,075 (5.6%) | 278 (5.4%) | 686 / 95 | 581 / 79 | **49 / 7** | 759 / 97 | `18 / 38.0 / 56` | 71.6% |
| `names` | 2,037 (5.5%) | 278 (5.4%) | 1076 / 149 | 405 / 61 | 90 / 9 | 466 / 59 | **`2 / 17.0 / 48`** | 61.2% |
| `geography` | 2,030 (5.4%) | 255 (5.0%) | 1003 / 127 | 468 / 64 | 98 / 10 | 461 / 54 | `7.4 / 29.0 / 52` | 74.5% |
| `literature` | 2,018 (5.4%) | 249 (4.8%) | 1088 / 116 | 370 / 53 | 148 / 25 | 412 / 55 | `6 / 26.0 / 52` | 75.1% |
| `animals` | 2,007 (5.4%) | 255 (5.0%) | 1013 / 138 | 471 / 53 | **47 / 7** | 476 / 57 | `9 / 28.0 / 50` | 69.8% |
| `tradition` | 1,914 (5.1%) | 256 (5.0%) | 748 / 109 | 734 / 77 | **17 / 5** | 415 / 65 | `11 / 33.5 / 54` | 77.0% |
| `weather` | 1,822 (4.9%) | 230 (4.5%) | 617 / 84 | 576 / 63 | **36 / 3** | 593 / 80 | `11 / 31.0 / 55.1` | 69.1% |
| `immigration` | 1,789 (4.8%) | 244 (4.7%) | 684 / 95 | 501 / 69 | **43 / 5** | 561 / 75 | **`15 / 38.0 / 58`** | 67.2% |
| `sports` | 1,750 (4.7%) | 265 (5.2%) | 631 / 93 | 622 / 93 | **37 / 5** | 460 / 74 | `7 / 28.0 / 48.6` | 72.1% |
| `travel` | 1,693 (4.5%) | 223 (4.3%) | 614 / 80 | 291 / 49 | **37 / 1** | 751 / 93 | `10 / 34.0 / 55.8` | 72.2% |
| `education` | 1,668 (4.5%) | 259 (5.0%) | 669 / 121 | 474 / 63 | 76 / 10 | 449 / 65 | `12 / 32.0 / 50` | **77.6%** |
| `language` | 1,503 (4.0%) | 215 (4.2%) | 574 / 79 | 283 / 31 | 68 / 11 | 578 / 94 | `10 / 36.0 / 54.6` | 71.6% |
| `events` | 1,495 (4.0%) | 193 (3.8%) | 598 / 82 | 396 / 60 | **29 / 4** | 472 / 47 | `9 / 30.0 / 53` | 72.5% |
| `cloths` | 961 (2.6%) | 130 (2.5%) | 375 / 54 | 158 / 24 | **19 / 2** | 409 / 50 | `11 / 33.5 / 55` | 69.2% |

- **Underrepresented / Sparse Slices**:
  1. **Assamese (`as_in`) has 10 categories with `< 50` training rows**, three of which are heavily **over-indexed in `dev` vs `train`**: `as:tradition` (`17` train vs `5` dev = **2.12×** dev/train ratio), `as:plants` (`73` train vs `17` dev = **1.68×**), and `as:food_drinks` (`38` train vs `8` dev = **1.52×**). Because `bn_in` (`6,891`) and `hi_in` (`9,288`) have thousands of Indian cultural examples in `tradition`, `plants`, and `food_drinks`, **unified Subtask 2B training transfers pan-Indian cultural facts into `as_in`** far better than a monolingual 2A model — provided `as_in` orthography (`ৰ`/`ৱ`/`০-৯`) is strictly enforced!
  2. **Regional skew inside `en`**: `en_qa` dominates `food_drinks` (`1,991` vs `en_bd`'s `210`) and `general` (`2,138` vs `444`), whereas `en_qa` is sparse in `cloths` (`28`), `literature` (`77`), and `events` (`94`).
  3. **Category Length Outliers**: `names` is uniquely short (`dev` median = **17.0 words**, `p10 = 2.0`), whereas `immigration` (`mean = 40.1` words, `p50 = 38.0`), `food_drinks` (`p50 = 39.0`), `business` (`p50 = 38.0`), and `plants` (`p50 = 37.5`) require fuller 2–3 sentence explanations.

---

## 2. Gold Answer Structural & Style Forensics (Why `BS-R << BS-P`)

### 2.1 Complete Word, Character & Sentence Distributions (`train` vs `dev` per `(lang, region)`)

*(Word counts below use the official Indic-safe `unicode_word_tokens` tokenizer.)*

| Slice | Split | Mean Words | `p10 / p25 / p50 / p75 / p90` Words | `p10 / p50 / p90` Chars | `% <= 320` Chars | `% 1–4` Words | `% 21–55` Words | Sents `p50` (`mean`) |
| :--- | :---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **`bn_bd`** | `train` | 30.40 | `8 / 16 / 29 / 40 / 47` | `56 / 196 / 305` | 95.28% | 3.61% | 63.32% | `2.0` (2.57) |
| **`bn_bd`** | **`dev`** | **31.62** | **`8 / 14 / 26 / 39 / 50`** | **`54 / 174 / 314`** | **91.29%** | **3.04%** | **52.57%** | **`2.0` (2.59)** |
| **`bn_in`** | `train` | 23.77 | `3 / 10 / 24 / 36 / 43` | `20 / 165 / 289` | 98.97% | **13.47%** | 56.36% | `1.0` (1.89) |
| **`bn_in`** | **`dev`** | **21.31** | **`3 / 8 / 19 / 33 / 41`** | **`20 / 130 / 279`** | **98.39%** | **13.76%** | **46.24%** | **`1.0` (1.70)** |
| **`en_bd`** | `train` | 40.46 | `19 / 29 / 40 / 48 / 54` | `121 / 251 / 318` | 92.23% | 0.44% | 80.32% | `2.0` (2.40) |
| **`en_bd`** | **`dev`** | **41.27** | **`18 / 28 / 40 / 48 / 56`** | **`118 / 251 / 333`** | **88.72%** | **0.61%** | **76.07%** | **`2.0` (2.60)** |
| **`en_qa`** | `train` | 37.94 | `11 / 23 / 38 / 47 / 53` | `64 / 230 / 310` | 96.38% | **3.65%** | 72.18% | `2.0` (2.74) |
| **`en_qa`** | **`dev`** | **38.58** | **`18 / 29 / 41 / 48 / 53`** | **`109 / 246 / 311`** | **97.08%** | **0.52%** | **81.36%** | **`2.0` (2.73)** |
| **`as_in`** | `train` | 26.69 | `8 / 16 / 28 / 37 / 43` | `50 / 183 / 275` | 98.76% | 3.63% | 64.37% | `2.0` (1.91) |
| **`as_in`** | **`dev`** | **28.49** | **`10 / 20 / 30 / 37 / 45`** | **`69 / 201 / 278`** | **98.73%** | **1.91%** | **72.62%** | **`2.0` (1.90)** |
| **`hi_in`** | `train` | 27.29 | **`3 / 10 / 23 / 45 / 55`** | **`14 / 126 / 292`** | 98.51% | **14.57%** | 44.81% | `1.0` (1.72) |
| **`hi_in`** | **`dev`** | **34.97** | **`10 / 21 / 36 / 50 / 56`** | **`57 / 196 / 298`** | **98.91%** | **3.97%** | **63.84%** | **`2.0` (2.03)** |

> **Critical Insight on `hi_in` vs `bn_in`**:
> - Look at **`hi_in`**: `train` has a massive `14.57%` spike of `1–4` word bare answers (`p25 = 10` words, `p50 = 23` words), whereas `dev` `hi_in` is overwhelmingly **full 2–3 sentence paragraphs** (`p25 = 21`, **`p50 = 36` words**, `p75 = 50` words; only `3.97%` are `1–4` words!). If we train SFT on raw `hi_in`, the model learns a `23`-word (or 3-word!) prior and loses massive `BERTScore-R` on `dev` (`25%` of total leaderboard score)!
> - Look at **`bn_in`** vs **`bn_bd`**: `bn_in` genuinely has shorter, tighter answers in *both* `train` (`p50 = 24`) and `dev` (`p50 = 19` words, `1–2` sentences) than `bn_bd` (`p50 = 26–29` words, `2–3` sentences). Conditioning explicitly on `(lang, region)` lets the single model calibrate `bn_in` to ~`20–28` words while giving `bn_bd` ~`26–36` words and `hi_in` ~`32–45` words!

### 2.2 Punctuation Endings, List/Newline Formatting & `clean_answer()` Audit (`dev` Gold)

| Slice (`dev`) | Ends `।` | Ends `.` | No End Punct | Space Before `।` | Any `\n` | Bullet `*-•` | Numbered List | `**bold**` | Parens `(...)` | `clean_answer` Modified |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bn_bd` | **90.45%** | 0.52% | 7.66% | 11.26% | 9.02% | **0.00%** | 0.94% | 0.00% | 18.68% | 1.57% (`15/953`) |
| `bn_in` | **76.88%** | 1.40% | **20.11%** | 14.79% | 3.87% | **0.00%** | 0.11% | 0.00% | 16.88% | 3.12% (`29/930`) |
| `en_bd` | 0.00% | **94.36%** | 4.73% | — | 10.06% | **0.00%** | 1.83% | 0.00% | 28.96% | 1.37% (`9/656`) |
| `en_qa` | 0.00% | **95.70%** | 1.98% | — | 7.82% | **0.34%** | 0.43% | 0.09% | 20.70% | 0.52% (`6/1164`) |
| `as_in` | **95.54%** | 1.27% | 2.55% | 0.64% | **1.27%** | **0.00%** | **0.00%** | 0.00% | 20.38% | 3.18% (`5/157`) |
| `hi_in` | **81.03%** | 7.70% | 10.26% | 10.90% | 2.95% | **0.16%** | 0.31% | 0.00% | 17.11% | 2.33% (`30/1286`) |

- **Verdict on Bullets, Lists & `clean_answer()`**:
  - **99.8%+ of gold answers have ZERO Markdown bullets or bolding**, and **90%–98.7% are single-paragraph continuous prose** (even when enumerating items, gold answers use inline comma-separated lists like `"মেজবানি গোশত, কালাভুনা, শুটকি... প্রভৃতি চট্টগ্রামের নিজস্ব ঐতিহ্যবাহী খাবারের অন্তর্ভূক্ত।"` rather than bullet points!).
  - Across all `5,146` `dev` rows, `clean_answer()`'s `bullet_strip` fires on only **4 rows (`0.08%`)** (`2` in `en_qa`, `2` in `hi_in`), while safely stripping zero-width spaces, double spaces, and Markdown artifacts that LLMs habitually inject. **Keep bullet/bold/heading stripping active**, and add stripping for **numbered-list prefixes (`1. `, `2. `) when LLMs output multi-line bullets**, OR instruct the prompt strictly to enumerate items inline with commas in one paragraph!

### 2.3 Question-Echo / Lexical Grounding Forensics & 18 Real `train` Register Examples

| Slice | `dev` All Q-Words in Answer | `dev` Content Q-Words in Answer | `dev` Content Q-Words in Sent 1 | `dev` Sent 1 Restates Subject | `train` Sent 1 Restates Subject |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `bn_bd` | 33.89% | **44.03%** | 35.71% | **73.14%** | 71.50% |
| `bn_in` | 27.13% | **36.35%** | 32.31% | **65.48%** | 61.91% |
| `en_bd` | 45.48% | **47.72%** | 40.01% | **77.13%** | 74.75% |
| `en_qa` | 44.65% | **47.23%** | 37.24% | **67.96%** | 65.49% |
| `as_in` | 29.96% | **34.75%** | 30.50% | **63.69%** | 64.28% |
| `hi_in` | 44.85% | **45.93%** | 39.30% | **75.82%** | 66.43% *(+9.4 pt jump in dev!)* |

**Real `train` Gold Examples Illustrating Native Featured-Snippet Register (3 per `(lang, region)`)**:

- **`bn_bd` (Bangladeshi Bangla — Encyclopedic / Institutional, `০-৯` digits, Danda `।`)**:
  1. `[language | 16w, 1s]` **Q**: *বাঙালি ভাষার নাম কি?* → **A**: *বাংলাদেশের সংবিধানের তৃতীয় অনুচ্ছেদ অনুযায়ী, বাংলা ভাষা বাংলাদেশের একমাত্র সরকারি ভাষা তথা রাষ্ট্রভাষা ও জাতীয় ভাষা।*
  2. `[religion | 25w, 2s]` **Q**: *বর্তমান বায়তুল মোকাররম মসজিদের খতিব কে?* → **A**: *রুহুল আমিন (জন্ম: ১২ মার্চ ১৯৬২) একজন বাংলাদেশি দেওবন্দি ইসলামি পণ্ডিত ও শিক্ষাবিদ। বর্তমানে তিনি বাংলাদেশের জাতীয় মসজিদ বায়তুল মোকাররমের খতিব হিসেবে দায়িত্ব পালন করছেন।*
  3. `[food_drinks | 44w, 3s]` **Q**: *চট্টগ্রামের ঐতিহ্যবাহী খাবার কি কি?* → **A**: *মেজবানি গোশত, কালাভুনা, শুটকি, মধুভাত, বেলা বিস্কুট, দুরুস, বাকরখানি, লক্ষিশাক, গরুর গোস্ত ভুনা, ফেলন ডাল, বিরিয়ানি, আফলাতুন হালুয়া, তালের পিঠা, নোনা ইলিশ প্রভৃতি চট্টগ্রামের নিজস্ব ঐতিহ্যবাহী খাবারের অন্তর্ভূক্ত। পর্তুগিজরা ১৫২৮ সালের দিকে চট্টগ্রামে এসে গোড়াপত্তন করে। যদিও মুঘল বিজয়ের পরে ১৬৬৬ সালে চলে যায়।* *(Inline comma list, zero bullets!)*
- **`bn_in` (West Bengal / Indian Bangla — Tighter 1–2 sentences, frequent ASCII digits, Danda `।`)**:
  1. `[animals | 6w, 1s]` **Q**: *বাঘ কত বছর অন্তর বাচ্চা দেয়?* → **A**: *গর্ভাবস্থা গড়ে 103 দিন স্থায়ী হয়।*
  2. `[tradition | 28w, 3s]` **Q**: *সিঁদুর কি দিয়ে তৈরি হয়?* → **A**: *সিঁদুর হল একটি ঘন, অস্বচ্ছ রঙ্গক যার একটি পরিষ্কার, উজ্জ্বল রঙ। রঙ্গকটি মূলত সিনাবার ( পারদ সালফাইড ) এর গুঁড়ো পিষে তৈরি করা হয়েছিল। বেশিরভাগ পারদ যৌগের মতো এটিও বিষাক্ত ।*
  3. `[religion | 35w, 2s]` **Q**: *ধর্মীয় বহুত্ববাদ কি?* → **A**: *ধর্মীয় বহুত্ববাদ হল একটি ধারণা যা একক সমাজে একাধিক ধর্মের গ্রহণযোগ্যতা এবং সহাবস্থানকে নির্দেশ করে। এটি বিভিন্ন ধর্মীয় ঐতিহ্যকে একে অপরের উপর আধিপত্য বা দমন ছাড়াই একে অপরের সাথে যোগাযোগ, সহাবস্থান এবং শিখতে উত্সাহিত করে।*
- **`en_bd` (Bangladeshi English — 2–3 sentences, ~40 words, direct subject restatement)**:
  1. `[business | 31w, 2s]` **Q**: *What is statutory and regulatory framework?* → **A**: *Legislative framework is the statutory or regulatory frameworks created by government. These are the laws and legislation created by government which guide, control or influence people, functions and the government itself.*
  2. `[literature | 36w, 2s]` **Q**: *What is the role of literature society?* → **A**: *According to a realist perspective, literature's role is to transform society by realistically portraying or mirroring society within a narrative. Charles Dickens is an example of a realist novelist, who used literature to enact change.*
  3. `[education | 46w, 4s]` **Q**: *What are the major challenges in Bangladesh's education sector?* → **A**: *One of the biggest challenges facing Bangladesh's education system is access. Currently, only about 60% of children in Bangladesh are enrolled in primary school. This means that millions of children are not getting the education they need to succeed in life. Another challenge is quality.*
- **`en_qa` (Qatar English — 2–3 sentences, ~40 words, local institutions/QAR/practical specifics)**:
  1. `[food_drinks | 25w, 1s]` **Q**: *What is the difference between a supermarket and a superstore?* → **A**: *"Superstore" on road signs it means "large supermarket"; in self-service shop names it denotes an outlet larger than that particular chain's usual size.*
  2. `[weather | 37w, 1s]` **Q**: *What are the disadvantages of extreme heat?* → **A**: *Rapid rises in heat gain due to exposure to hotter than average conditions compromises the body's ability to regulate temperature and can result in a cascade of illnesses, including heat cramps, heat exhaustion, heatstroke, and hyperthermia.*
  3. `[general | 46w, 3s]` **Q**: *Where can I study cyber security in Qatar?* → **A**: *CUC Ulster University Qatar is one of the only universities in the region providing a professional cyber security certification programme. This course involves 160 classroom and lab hours, providing participants with an internationally recognised Certificate of Completion. The total cost is QAR 8,320 for individuals.*
- **`as_in` (Assamese — Strict `ৰ` `\u09f0`, `ৱ` `\u09f1`, `০-৯` digits, `1–2` dense sentences, Danda `।`)**:
  1. `[tradition | 12w, 1s]` **Q**: *ভাৰতৰ ৰাষ্ট্ৰীয় সংগীতৰ নাম কি?* → **A**: *বংকিমচন্দ্ৰ চট্টোপাধ্যায়ৰ সংস্কৃত গীত বন্দে মাতৰম তেওঁলোকৰ স্বাধীনতা সংগ্ৰামৰ প্ৰেৰণাৰ উৎস আছিল।*
  2. `[education | 24w, 2s]` **Q**: *বিজ্ঞান, প্ৰযুক্তি আৰু সমাজৰ প্ৰভাৱ?* → **A**: *বৈজ্ঞানিক আৰু প্ৰযুক্তিগত বিকাশে সমাজ আৰু পৰিৱেশৰ ওপৰত যথেষ্ট প্ৰভাৱ পেলায়। তথ্য আৰু দূৰসংযোগ, কৃষি, স্বাস্থ্য, শিক্ষা, পৰিবেশ আদি বিভিন্ন ক্ষেত্ৰত অগ্ৰগতিত অৰিহণা যোগায়।*
  3. `[business | 34w, 2s]` **Q**: *অসমত কি কি পাৰ্বত অবস্থিত?* → **A**: *অসমৰ পাহাৰীয়া ষ্টেচনসমূহ হ’ল হাফলং হিলছ, ডিফু, গেংটক, দাৰ্জিলিং, মিৰিক, শিলিগুৰি, কালিমপং, কুৰ্চেয়ং, জলধাকা, ৰিম্বিক আৰু দুৱাৰছ আৰু বহুতো। অসমৰ পাহাৰীয়া ষ্টেচনসমূহ তুলনামূলকভাৱে অনাৱিষ্কৃত আৰু পুৰণি পৃথিৱীৰ শ্ৰেষ্ঠত্বৰ লগতে আধুনিক মনোমোহাতাও প্ৰদান কৰে।*
- **`hi_in` (Delhi / Indian Hindi — `2` sentences / ~`36` words in `dev`, ASCII `0-9` digits, Purna Viram `।`)**:
  1. `[weather | 12w, 1s]` **Q**: *आज भारत का सबसे गर्म स्थान कौन सा है?* → **A**: *फलोदी भारत में सबसे गर्म स्थान होने के लिए जाना जाता है।*
  2. `[sports | 26w, 1s]` **Q**: *क्या भारत विश्व कप टीम की घोषणा हो गई है?* → **A**: *चयन पैनल का नेतृत्व अजीत अगरकर ने किया और बीसीसीआई सचिव जय शाह के साथ उन्होंने 2024 टी20 विश्व कप की टीम की घोषणा की है।*
  3. `[cloths | 47w, 3s]` **Q**: *घर में टाई डाई कैसे करें?* → **A**: *अपनी डाई तैयार करें एक टाई-डाई किट लें और पैकेज निर्देशों का पालन करें। अत्यधिक सांद्रित रंग आंशिक रूप से खाली धार वाली बोतलों में आएंगे। अधिकांश किटों में पाउडर डाई को गर्म पानी के साथ मिलाने और मिलाने के लिए हिलाने की आवश्यकता होती है।*

---

## 3. Script Fidelity & Orthography Traps (`scorer/task.py` Forensics)

### 3.1 Exact Breakdown of Gold `script_ok` Failures (`train` vs `dev`)

| Slice | `train` Fidelity (`Fails`) | `train` Root Causes | `dev` Fidelity (`Fails`) | `dev` Root Causes | `% Rows w/ Latin Words` (`dev`) | Dominant Digit Script (`dev`) |
| :--- | :---: | :--- | :---: | :--- | ---: | :--- |
| **`bn_bd`** | `0.9953` (`33`) | `26` Latin-dom, `5` Assamese `ৰ/ৱ`, `2` Digits-only | `0.9990` (`1`) | `1` Assamese `ৰ` (`ভ্ৰমণ`) | 6.19% | **74.5% `০-৯`** (`26.7%` `0-9`) |
| **`bn_in`** | **`0.9864` (`94`)** | **`49` Latin-dom, `39` Digits-only, `6` Assamese `ৰ/ৱ`** | `0.9914` (`8`) | `4` Digits-only (`৭৭`, `1919`), `3` Latin, `1` `ৰ` | 6.88% | **65.8% `0-9`** (`35.9%` `০-৯`) |
| **`en_bd`** | `0.9929` (`34`) | **`34` Bangla-dominant (mislabeled Bangla Q&A!)** | `1.0000` (`0`) | None | 100.0% | **100.0% `0-9`** |
| **`en_qa`** | `0.9971` (`24`) | **`23` Arabic-dominant (mislabeled Arabic Q&A!)**, `1` No-alpha | `0.9983` (`2`) | `2` Arabic answers | 100.0% | **100.0% `0-9`** |
| **`as_in`** | `0.9991` (`1`) | `1` Latin scientific name (`Dipterocarpus...`) | `0.9936` (`1`) | `1` Latin scientific name (`Canis lupus...`) | 5.10% | **100.0% `০-৯`** (`0.0%` `0-9`!) |
| **`hi_in`** | **`0.9874` (`117`)** | **`62` Digits/punct-only (`2010`, `12 ।`), `53` Latin-dom**, `2` Other | `0.9969` (`4`) | `4` Bare English (`INR 4076.`, `Yogurt`, `Muhammad Ali`) | 5.75% | **97.3% `0-9`** (`3.0%` `०-९`) |

### 3.2 Assamese `as_in` vs Bangla `bn` Orthography Audit (`ৰ` `\u09f0`, `ৱ` `\u09f1`, `র` `\u09b0`, `ব` `\u09ac`)

| Split & Field | Rows | Assamese `ৰ` (`\u09f0`) Chars (% Rows) | Assamese `ৱ` (`\u09f1`) Chars (% Rows) | Bangla `র` (`\u09b0`) Chars (% Rows) | Shared `ব` (`\u09ac`) Chars |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train` `as_in` Questions | 1,131 | `2,497` (**97.79%**) | `153` (12.73%) | `62` (5.22% — query typos) | `778` |
| `train` `as_in` Gold Answers | 1,131 | **`15,738` (99.03%)** | **`1,741` (64.81%)** | **`26` (1.50% — 17 typo rows)** | **`5,244`** |
| `dev` `as_in` Questions | 157 | `332` (**96.18%**) | `32` (19.75%) | `4` (2.55% — query typos) | `96` |
| `dev` `as_in` Gold Answers | 157 | **`2,252` (99.36%)** | **`262` (73.89%)** | **`7` (1.91% — 3 typo rows)** | **`737`** |
| `train` `bn` Gold Answers | 13,909 | `32` (0.07% — 10 rows) | `4` (0.02% — 3 rows) | **`172,032` (96.03%)** | `91,021` |
| `dev` `bn` Gold Answers | 1,883 | `2` (0.11% — 2 rows) | `0` (0.00%) | **`22,849` (95.80%)** | `12,209` |

- **Orthography Proof**:
  1. In Assamese (`as_in`), `\u09f0` (`ৰ`) outnumbers `\u09b0` (`র`) by **605 : 1** in `train` (`15,738` vs `26`) and **322 : 1** in `dev` (`2,252` vs `7`), and every single `\u09b0` in `as_in` is a conjunct typo (`গ্রীষ্মমণ্ডলীয়`, `প্রদূষণ`). **Postprocessing `out.replace("\u09b0", "\u09f0")` on `lang == "as"` is 99.8%+ exact** and directly repairs `IndicBERTv2` subword tokenization whenever the LLM slips into high-resource Bangla `র`!
  2. Notice `as_in` **questions** themselves contain `5.22%` (`train`) / `2.55%` (`dev`) Bangla `র` (`নগর`, `পত্রিকা`, `মুখ্যমন্ত্রী`, `পুরাণ`)! When a `dev`/`test` Assamese question contains a typo `র`, an LLM readily copies `র` into the generated answer unless `clean_answer` normalizes `\u09b0 -> \u09f0` (or we also normalize `র -> ৰ` on the Assamese input prompt question!).
  3. **NEVER** replace `\u09ac` (`ব`) with `\u09f1` (`ৱ`) in Assamese: `ব` (`/b/`) is a core Assamese consonant (`5,244` occurrences in `train`), distinct from `ৱ` (`/w, v/`, `1,741` occurrences).

---

## 4. BM25 Exemplar & Question Overlap Analysis (`train -> dev`)

### 4.1 Regional `PureBM25` Score Distributions, Topical Tiers & Category Boost

| Slice | Pool (`All` / `Clean`) | Rank-1 Raw BM25 (`p10 / p50 / p90`) | `% Near-Paraphrase` (`Jacc >= 0.6`) | `% Strong Topical` (`0.3–0.6`) | `% 0-Content Noise` | Cat Match (`1.0×` $\to$ `1.25×`) | `% k=2 Has <=6w Poison` |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: |
| `bn_bd` | `7,018` / `5,736` | `10.0 / 15.4 / 22.9` | 26.02% | 57.29% | 1.78% | `63.9%` $\to$ **`83.6%`** | 12.38% |
| `bn_in` | `6,891` / `5,113` | `10.4 / 15.4 / 23.4` | **30.97%** | 56.24% | 2.04% | `61.2%` $\to$ **`80.2%`** | **30.43%** |
| `en_bd` | `4,761` / `4,215` | `10.1 / 15.0 / 22.3` | 26.37% | 51.83% | 1.22% | `60.1%` $\to$ **`82.2%`** | 1.52% |
| `en_qa` | `8,212` / `6,766` | `10.6 / 15.7 / 22.4` | 26.37% | 52.23% | 3.18% | `60.7%` $\to$ **`83.2%`** | 9.54% |
| `as_in` | `1,131` / `978` | **`6.8 / 10.2 / 15.8`** | 20.38% | 58.60% | 1.91% | `40.8%` $\to$ **`70.7%`** | 10.19% |
| `hi_in` | `9,288` / `6,742` | `11.8 / 17.4 / 25.0` | **31.42%** | 55.75% | 0.47% | `70.8%` $\to$ **`89.2%`** | **29.32%** |

### 4.2 Scaling `EXEMPLAR_K` (`k = 1..4`) & Quality-Filtered Exemplar Pool Impact

| Slice | Gold Token Coverage (`k=1` / `k=2` / `k=3` / `k=4`) | Length MAE Unfiltered (`k=2` $\to$ `k=3`) | Length MAE **Quality-Filtered** (`k=2` $\to$ `k=3`) | Q1 (Lowest BM25) vs Q4 (Highest BM25) Gold Answer Recall |
| :--- | :---: | :---: | :---: | :---: |
| `bn_bd` | `23.5% / 31.8% / 37.3% / 41.4%` | `18.35w` $\to$ `17.63w` | **`17.02w` $\to$ `16.75w`** | `11.8%` (`BM25 < 12.2`) vs **`35.5%`** (`BM25 > 18.6`) |
| `bn_in` | `21.2% / 30.1% / 35.9% / 39.4%` | `11.68w` $\to$ `11.29w` | `13.90w` $\to$ `13.57w` *(removes 3w noise)* | `11.3%` (`BM25 < 12.2`) vs **`28.6%`** (`BM25 > 19.0`) |
| `en_bd` | `29.5% / 38.5% / 43.8% / 47.6%` | `17.68w` $\to$ `16.71w` | **`15.13w` $\to$ `14.93w`** | `19.6%` (`BM25 < 11.8`) vs **`41.0%`** (`BM25 > 18.4`) |
| `en_qa` | `27.2% / 37.1% / 43.2% / 47.1%` | `16.51w` $\to$ `15.65w` | **`12.51w` $\to$ `11.86w` (`-4.65w` error!)** | `19.8%` (`BM25 < 12.5`) vs **`37.9%`** (`BM25 > 18.9`) |
| `as_in` | `22.1% / 32.0% / 37.4% / 40.8%` | `10.47w` $\to$ `9.65w` | **`10.86w` $\to$ `10.12w`** | `12.6%` (`BM25 < 8.0`) vs **`33.4%`** (`BM25 > 12.3`) |
| `hi_in` | `23.0% / 32.6% / 39.2% / 42.9%` | `14.82w` $\to$ `14.01w` | **`13.57w` $\to$ `13.04w`** | `18.4%` (`BM25 < 14.0`) vs **`27.1%`** (`BM25 > 20.9`) |

- **Strict Regional Partitioning Confirmed**: Testing language-wide BM25 (`bn_bd + bn_in` together, `en_bd + en_qa` together) causes **14.8%–22.8%** cross-region exemplar leakage (`bn_in` getting Bangladeshi NID/BDT exemplars; `en_bd` getting Qatari QAR/MOI exemplars!) for `< 1%` token-overlap change. **Keep strict `(lang, region)` partitioning!**
- **Why `EXEMPLAR_K = 3` + Quality-Filtered Pool + Score Gate Wins**:
  1. `EXEMPLAR_BANK` is functioning simultaneously as **style calibration** AND **in-domain factual QA memory** (`78%–89%` of `dev` queries have a strong topical or near-paraphrase neighbor in `train`, and in Q4 `BM25 >= 18`, the Rank-1 `train` exemplar answer alone already contains **27%–41%** of the exact `dev` gold answer words!).
  2. Filtering `EXEMPLAR_BANK` to `10 <= words <= 65` (`8 <= words <= 55` for `bn_in`), `len(answer) <= 330`, `script_ok(answer, lang) == True`, and `answer.count("\n") <= 2` retains `73%–89%` of `train` while **completely eliminating the `29%–30%` ultra-short (`<=6w`) exemplar poisoning** in `hi_in` and `bn_in` AND `>80w` web-dump noise in `en_bd`/`en_qa`.
  3. Increasing `EXEMPLAR_K` from `2` $\to$ `3` adds only ~`90` prompt tokens (`well inside MAX_PROMPT_TOKENS=1280`) while jumping union gold-answer token recall by **+5.4 to +6.6 percentage points** across all 6 slices!
  4. Adding a minimum raw BM25 threshold (`MIN_EXEMPLAR_BM25 = 5.0` for `as_in`, `6.0` for others — dropping stopword-only matches like `"ভুখা মিছিল কি?"` matching `"কুমিল্লা কি কি আছে?"` at `BM25=1.65`) prevents topical hallucination on low-overlap tail queries while keeping at least 1 clean same-category style exemplar if needed.

---

## 5. Concrete Engineering Blueprint for `0.5750+` Macro BS-F1

### 5.1 Target Answer Length & Style Budgets per `(lang, region)` (Prompt Conditioning)

Replace the generic `"typically 1 to 3 sentences"` instruction with **slice-calibrated encyclopedic snippet targets** that match `dev` `p25–p75` and stay strictly under the `320`-character `BS-P` cliff:

| `(lang, region)` | Target Word Budget | Target Sentences | Mandatory Orthography, Digits & Punctuation Rules |
| :--- | :---: | :---: | :--- |
| **`("bn", "bd")`** | **24–40 words** (~170–260 chars) | **2–3 sentences** | Bangladeshi Bangla (`BDT`, `NID`/`DIP`/`BRTA`), Bangla digits `০-৯`, end with `।`, restate question subject in Sentence 1, inline comma lists only. |
| **`("bn", "in")`** | **18–32 words** (~130–220 chars) | **1–2 sentences** | West Bengal / Indian Bangla (`INR`, `Aadhaar`/`Passport Seva`), end with `।`, direct encyclopedic definition restating the subject in Sentence 1. |
| **`("en", "bd")`** | **32–48 words** (~200–290 chars) | **2–3 sentences** | Bangladeshi English (`BDT`, Bangladeshi laws/institutions), ASCII digits `0-9`, end with `.`, restate the question subject directly in Sentence 1. |
| **`("en", "qa")`** | **32–48 words** (~200–290 chars) | **2–3 sentences** | Doha/Qatar English (`QAR`, `MOI`/`Metrash2`/`Hukoomi`, Qatari law/culture), ASCII digits `0-9`, end with `.`, restate subject in Sentence 1. |
| **`("as", "in")`** | **24–38 words** (~170–250 chars) | **2 sentences** | Strict Assamese (`ৰ` `\u09f0` and `ৱ` `\u09f1`, **NEVER** Bangla `র`), Assamese digits `০-৯`, end with `।`, restate question subject in Sentence 1. |
| **`("hi", "in")`** | **30–48 words** (~170–265 chars) | **2–3 sentences** | Natural Delhi/Indian Devanagari Hindi (`INR`), **ASCII digits `0-9`**, end with Purna Viram `।`, restate question subject in Sentence 1 (never bare 1–3 word fragments). |

*(Category exception: when `category == "names"`, allow concise `1–2` sentences / `15–30` words if the question asks for a specific person's name or acronym expansion, while still wrapping the name in a complete native-script sentence so `script_ok == True`!)*

### 5.2 SFT Data Mixture (`mix_clean_2b`) Rules
1. **Drop Hard Corruptions from `train` (`~520` rows = `1.4%`)**:
   - Exclude rows where `not script_ok(r["question"], r["lang"])` (`135` wrong-language questions) or `not script_ok(r["answer"], r["lang"])` (`303` wrong-script / bare-digit answers), or `len(unicode_word_tokens(r["answer"])) == 0`.
2. **Eliminate `train -> dev` Short-Fragment & Web-Dump Skew**:
   - Exclude (or downsample by `0.15×` outside `category == "names"`) training rows with `<= 3` words in `hi_in`, `en_qa`, `as_in`, `bn_bd` (and `<= 2` words in `bn_in`), plus extreme web-dump outliers with `> 110` words (`> 600` chars).
3. **Balanced Zero-Downsampling Temperature Upsampling ($\alpha \approx 0.40$)**:
   - Keep 100% of clean `bn` (`1.0×`) and `en` (`1.0×`).
   - Upsample clean **`as_in` by `5×`** (`AS_UPSAMPLE = 5`) and clean **`hi_in` by `1.35×`** (`HI_UPSAMPLE = 1.35`) so the model allocates gradient capacity proportional to the 25%-per-language Macro BS-F1 objective.

### 5.3 High-Precision Postprocessing Upgrades (`clean_answer` + `FastInvertedBM25`)
1. **Assamese Orthography & Digit Guardrail (`lang == "as"`)**:
   - `out = out.replace("\u09b0", "\u09f0")` (converts leaked Bangla `র` $\to$ Assamese `ৰ`; **never** touch `ব` `\u09ac`).
   - Convert standalone ASCII digits `0-9` $\to$ Assamese `০-৯` (`str.translate`) when no URL (`http`/`www`) is present (`100.0%` match with `dev` `as_in`!).
   - Also normalize typo `\u09b0 -> \u09f0` inside `as_in` user prompt questions (`2.55%` of `dev` questions have typo `র`) so the LLM isn't primed to emit `র`!
2. **Inline Enumeration Guardrail**:
   - Strip leading numbered-list markers (`^\s*[0-9০-৯०-९]+[\.\)]\s+`) when LLM emits multi-line lists, joining short list items cleanly into prose if needed, while preserving `csebuetnlp` normalization on `bn` (`\u09f0 -> \u09b0`, `\u09f1 -> \u09ac`) and NFC on `hi`/`as`.
3. **Bare-Number / Wrong-Script Fallback Guardrail**:
   - If `not script_ok(out, lang)` after cleaning (e.g., model emitted a bare number `"1971"` or bare English acronym `"SEZ"`), wrap or append a minimal native-script framing clause echoing the question topic, guaranteeing **100.00% Script Fidelity** across all 4 languages.
4. **Drop-In `FastInvertedBM25` Replacement**:
   - Replace `PureBM25` linear scan in `tools/make_llm_notebook.py` with the pre-weighted inverted index (`runs/eda/extra_probes.py` lines `56–84`) to cut CPU preprocessing time on Kaggle from `~12–14 minutes` down to **`~15 seconds`** with zero numerical change.
