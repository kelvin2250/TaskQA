# BLP-2027 Subtask 2B — Wave 1 & Engine v2 Surgical Error Forensics
**Scope:** Full Wave-1 controls `E1_lora_minimal` (`5,146` dev rows, Macro `BS-F1 = 51.66`) & newly-landed `E2_lora_geo` (`5,146` dev rows, Macro `BS-F1 = 51.61`, `bn_in +0.76`, `hi_in -0.83`) + matched 48-row (`12/lang`) side-by-side audit across `W0-smoke-qwen7b` (`51.09`), `W0-smoke-qwen14b` (`52.63`), `W0-smoke-qwen32b` (`52.39`), `W2-smoke-qwen3-14b` (`54.13`), and `W2-smoke-qwen3-32b` (`53.69`). *(Note: `smokeg327b` was still running at analysis cutoff; `SMOKE_EVAL_PER_LANG=12` evaluates 12 dev rows/lang = 48 rows, while `SMOKE_TRAIN_PER_LANG=24`.)*
## 0. Executive Summary — Five High-Leverage Discoveries
1. **P0 Engine Bug #1 (`MAX_NEW_TOKENS = 192` Indic BPE Truncation + Broken UTF-8 `\ufffd` + SFT `[END_ID]` Poisoning):** In Qwen2.5/Qwen3 byte-level BPE, `192` tokens equals only **`~163` Assamese chars, `~184` Bangla chars, and `~204` Hindi chars** (vs `~780` English chars). In `E1_lora_minimal`, **`59.87%` of `as_in` (`94/157`), `57.89%` of `bn` (`1,090/1,883`), and `41.84%` of `hi_in` (`538/1,286`)** dev predictions (`1,742/5,146 = 33.85%` overall) are hard-chopped mid-sentence, and **`582` answers (`26.75%` of `as`, `20.82%` of `bn`, `11.51%` of `hi`) end with a broken UTF-8 replacement char `\ufffd` (``)**! Even in `W2-smoke-qwen3-14b`, **`10/12` `bn` (`83.3%`)** and **`5/12` `as` (`41.7%`)** answers hit the 192-token wall — chopping **100% verbatim gold hits** (`bn_bd_e9401e4e`, `as_in_3e931309`) down to `84.57` and `83.85` (**losing `-15.4` to `-16.2` F1 pts per row**). Worse, `encode_train_examples` slices `t_ids[:192] + [END_ID]`, training `<|im_end|>` onto mid-word fragments on **`56.0%` (`as_in`), `53.3%` (`bn_bd`), `44.3%` (`bn_in`), and `33.4%` (`hi_in`)** of SFT targets! **Fix:** `MAX_NEW_TOKENS = 384` drops Indic SFT truncation below `1–3%`.
2. **P0 Engine Bug #2 (Verbatim Exemplar-Copy Shortcut Collapse on `bn` & `hi`):** Because `MultiNativQA` `train` contains paraphrase clusters sharing identical Google snippets, LoRA SFT with `EXEMPLAR_K=2` + `EXEMPLAR_MIN_BM25=5.0` taught both Qwen2.5 (`W0`) and Qwen3 (`W2`) to **copy `Example 1`'s answer verbatim (`overlap = 0.95–1.00`) on `21/48` (`43.8%`) smoke rows** (`5/12 bn`, `8/12 hi`, `4/12 as`, `4/12 en`). Where `dev` had true duplicates (`3/12 as`, `2/12 en`), copying vaulted `as` to **`58.02` (`62.25` on 32B)** and `en` to **`59.79`**. Where `dev` had only lexical distractors (`11/12 bn`, `10/12 hi`), `W2-14B` copied **Kuwait** for **Canada**, **e-Visa** for **migration** (`44.17` vs `E1`'s `49.50`), and **VOA country list** for **What is VOA?** (`35.43` vs `E1`'s `53.17`, **`-17.74` F1**)! Across full `dev`, `PureBM25 >= 5.0` fires on **`>96%`** of queries, yet for `BM25 in [5, 12)` mean exemplar-to-gold token F1 is only **`12–16%`**.
3. **Counterfactual Leverage on `E1_lora_minimal` (`51.66` Macro `BS-F1`):**
   - **Exact `<8w` -> Slice Median replacement (`584` rows = `11.35%` of dev):** Unlocks **`+2.09` F1 on `hi`** (`+0.52` Macro pts; `144` `<=4w` bare fragments in `hi` average just `30.87` F1!), while *unconditionally* replacing `<8w` on `bn`/`as` slightly *lowers* `bn` (`-0.93`) and `as` (`-0.62`) because `13.76%` of `bn_in` golds are `<=4w` short factoids where crisp `<8w` answers score `55.34` (> slice median `49.07`).
   - **Flooring underperforming `<8w` answers at Slice Median (fixing bare fragments without bloating valid short factoids):** Unlocks **`+0.83` Macro `BS-F1` (`51.66 -> 52.50`)** (`hi +2.57`, `as +0.36`, `bn +0.30`, `en +0.10`).
   - **Fixing `MAX_NEW_TOKENS=192` truncations (`1,742` rows) + loops (`418` rows) + `<8w` fragments (`2,365` rows total, floored at slice median):** Unlocks **`+2.13` Macro `BS-F1` (`51.66 -> 53.79`)** (`hi +3.85`, `bn +2.38`, `as +2.02`, `en +0.25`) *before* any model scale or RAG gain!
4. **Why Smoke `bn=47.86` & `hi=50.86` Looked Artificially Depressed:** On the exact same 48 smoke IDs, full-dev `E1_lora_minimal` (`51.66` overall) scores only **`48.83`** (`bn=47.77`, `hi=45.85`, `as=51.05`, `en=50.68`) — so `W2-smoke-qwen3-14b` (`54.13`) is actually **`+5.30` Macro pts ahead of `E1` (`+5.01` on `hi`, `+6.97` on `as`, `+9.11` on `en`)** despite running only **`3` optimizer steps** (`UNIMAX_MIX` is gated on `RUN_MODE=='full'`) and facing `62.9`-word `bn_bd` immigration golds (`2.37x` full-dev `bn` length).
5. **Full-Dev Confirmation from `E2_lora_geo` (`51.61` vs `E1` `51.66`) & Gated RAG Targeting (`RAG_CATEGORIES`):**
   - Newly-landed `E2_lora_geo` (`5,146` dev rows) proves **both** halves of our Bucket `(E)` + Bucket `(A)` diagnosis: adding `REGION_PERSONA` jumped **`bn_in` by `+0.76` (`50.20 -> 50.96`)**, `+0.15` on `en`, and `+0.06` on `as` (curing Bangladesh->West Bengal bleed, e.g. `বিশ্ব কবির নাম কি?` `+52.0` F1), **but** the word `'concise'` in `geo_persona` increased `<=4w` bare fragments (`'हाँ'`, `'इंग्लैंड'`, `'1969'`) in `hi_in` (`11.20% -> 16.80%`), dropping `hi_in` by **`-0.83` (`49.20 -> 48.37`)**!
   - **Core Tier-1 `RAG_CATEGORIES` (`Bucket F >= 50%`, `Bucket G <= 13%`):** **`['cloths', 'names', 'literature', 'geography', 'education']`** (plus optional high-threshold Tier-2 `['weather', 'language', 'events', 'business']`). Strictly **exclude** `['immigration', 'religion', 'plants', 'food_drinks', 'sports', 'general']` where Bucket `G` noisy/scraped/1w golds (`13–20%`) or Bucket `A` bare years (`sports 47%`) dominate.
---
## 1. `E1_lora_minimal` Worst-30 Root-Cause Forensics & Counterfactuals
### 1.1 Worst-30 Per Language (`as`, `bn`, `hi`, `en` — 120 Manually Verified Items)
| Lang | Dev `n` | E1 `BS-F1` | Worst-30 Mean `F1` | `(A)` 1-4w Bare (Plausible) | `(B)` 5-12w Brief | `(C)` >65w / Loop | `(D)` Stem Omitted | `(E)` Regional Mismatch | `(F)` Hard Factual Miss | `(G)` Noisy/1w Gold | Structural Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`as`** | 157 | 49.67 | 39.75 | **1** (3%) | **3** (10%) | **5** (17%) | **0** (0%) | **0** (0%) | **19** (63%) | **2** (7%) | 16/30 truncated at ~163 chars; 5 loops; 2 corrupted golds (#08, #12) |
| **`bn`** | 1883 | 50.39 | 30.41 | **0** (0%) | **0** (0%) | **5** (17%) | **1** (3%) | **3** (10%) | **14** (47%) | **7** (23%) | 23/30 in `bn_in`! 21/30 have `gold<=4w`; 3 `bn_bd->bn_in` bleeds (#12,#17,#26) |
| **`hi`** | 1286 | 49.20 | 16.77 | **14** (47%) | **0** (0%) | **0** (0%) | **0** (0%) | **1** (3%) | **13** (43%) | **2** (7%) | 30/30 (`100%`) have `pred<=2w`! 14/30 `Script=0` bare years/CBSE; 14 `(A)`, 13 `(F)`, 1 `(E)`, 2 `(G)` |
| **`en`** | 1820 | 57.40 | 35.17 | **1** (3%) | **3** (10%) | **5** (17%) | **2** (7%) | **2** (7%) | **9** (30%) | **8** (27%) | 20/30 in `en_qa`; 9 scraped/1w golds (`G`); 5 >60w/char loops (`C`) |

### 1.2 All 18 Categories — Worst-30 Bucket Distribution & `RAG_CATEGORIES` ROI Ranking
| Category | Dev `n` | `BS-F1` | `BS-P` | `BS-R` | `A` | `B` | `C` | `D` | `E` | `F` (Factual) | `G` (Noisy Gold) | `Gold<=4w` % | RAG Net ROI | Wave-3 RAG Policy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `cloths` | 130 | 50.61 | 51.99 | 49.85 | 1 | 3 | 5 | 1 | 1 | **18 (60%)** | **1 (3%)** | 0.8% | +55.8 | **ENABLE RAG** |
| `names` | 278 | 51.26 | 52.92 | 50.95 | 3 | 2 | 1 | 0 | 1 | **20 (67%)** | **3 (10%)** | 17.3% | +54.2 | **ENABLE RAG** |
| `literature` | 249 | 52.86 | 54.25 | 52.64 | 3 | 0 | 5 | 1 | 1 | **18 (60%)** | **2 (7%)** | 7.2% | +51.7 | **ENABLE RAG** |
| `geography` | 255 | 55.02 | 58.22 | 53.14 | 3 | 4 | 4 | 0 | 1 | **16 (53%)** | **2 (7%)** | 3.5% | +45.0 | **ENABLE RAG** |
| `weather` | 230 | 52.62 | 55.58 | 50.81 | 9 | 0 | 5 | 0 | 1 | **14 (47%)** | **1 (3%)** | 3.0% | +42.5 | **OPTIONAL (High Thr)** |
| `language` | 215 | 50.79 | 53.52 | 49.13 | 6 | 1 | 8 | 0 | 1 | **13 (43%)** | **1 (3%)** | 2.8% | +39.2 | **OPTIONAL (High Thr)** |
| `events` | 193 | 52.46 | 55.25 | 50.99 | 7 | 1 | 7 | 1 | 1 | **12 (40%)** | **1 (3%)** | 5.2% | +35.8 | **OPTIONAL (High Thr)** |
| `business` | 278 | 53.52 | 56.55 | 51.42 | 8 | 2 | 7 | 2 | 1 | **10 (33%)** | **0 (0%)** | 1.1% | +33.3 | **OPTIONAL (High Thr)** |
| `education` | 259 | 51.34 | 54.28 | 49.62 | 3 | 1 | 6 | 0 | 1 | **15 (50%)** | **4 (13%)** | 1.9% | +33.3 | **ENABLE RAG** |
| `tradition` | 256 | 52.29 | 54.01 | 51.38 | 5 | 3 | 7 | 1 | 1 | **11 (37%)** | **2 (7%)** | 1.6% | +28.3 | **OPTIONAL (High Thr)** |
| `animals` | 255 | 51.57 | 55.04 | 49.52 | 5 | 2 | 7 | 0 | 1 | **12 (40%)** | **3 (10%)** | 4.3% | +27.5 | **OPTIONAL (High Thr)** |
| `travel` | 223 | 52.28 | 56.15 | 50.06 | 3 | 4 | 5 | 0 | 1 | **13 (43%)** | **4 (13%)** | 2.7% | +26.7 | **OPTIONAL (High Thr)** |
| `general` | 672 | 54.18 | 56.49 | 52.89 | 4 | 1 | 6 | 0 | 2 | **12 (40%)** | **5 (17%)** | 4.0% | +19.2 | **SKIP (Noisy/Bare)** |
| `sports` | 265 | 50.18 | 53.27 | 48.61 | 14 | 1 | 2 | 0 | 0 | **9 (30%)** | **4 (13%)** | 7.2% | +13.3 | **OPTIONAL (High Thr)** |
| `food_drinks` | 483 | 54.66 | 57.74 | 52.61 | 4 | 2 | 5 | 2 | 2 | **10 (33%)** | **5 (17%)** | 2.5% | +12.5 | **SKIP (Noisy/Bare)** |
| `plants` | 376 | 53.04 | 56.26 | 51.01 | 10 | 1 | 2 | 0 | 0 | **11 (37%)** | **6 (20%)** | 3.7% | +11.7 | **SKIP (Noisy/Bare)** |
| `religion` | 285 | 51.34 | 54.10 | 49.82 | 7 | 1 | 7 | 1 | 1 | **8 (27%)** | **5 (17%)** | 4.2% | +5.8 | **SKIP (Noisy/Bare)** |
| `immigration` | 244 | 50.00 | 52.32 | 48.61 | 4 | 1 | 8 | 1 | 1 | **9 (30%)** | **6 (20%)** | 3.7% | +5.0 | **SKIP (Noisy/Bare)** |

### 1.3 Exact Macro `BS-F1` Counterfactuals on `E1_lora_minimal` (`Base = 51.6644`)
> **Crucial Finding on `<8w` Predictions:** In `hi`, `<8w` predictions (`246` rows = `19.13%`) average a dismal **`39.25` BS-F1** (`144` `<=4w` bare fragments average **`30.87`**!), so setting `<8w` to median slice `BS-F1` (`50.16`) unlocks **`+2.09` F1 on `hi` (`+0.52` Macro)** unconditionally, and **`+2.57` F1 on `hi` (`+0.64` Macro)** when floored at median. Conversely, in `bn` (`13.76%` of `bn_in` golds are `<=4w` factoids), crisp `<8w` predictions on genuine short factoids average **`55.34` BS-F1** (> slice median `49.07`), so *unconditional* replacement lowers `bn` by `-0.93`, whereas *flooring* under-elaborated `<8w` answers at slice median gains **`+0.83` Macro (`51.66 -> 52.50`)**!

| Counterfactual Scenario | Affected Rows (`% dev`) | Mode | `Δ as` | `Δ bn` | `Δ en` | `Δ hi` | New Macro `BS-F1` | **`Δ Macro BS-F1`** |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `pred_words < 8` -> Slice Median | 584 (`11.35%`) | Exact Set | -0.62 | -0.93 | -0.02 | +2.09 | **51.80** | **+0.13** |
| `pred_words < 8` -> Slice Median | 584 (`11.35%`) | Floor if < Med | +0.36 | +0.30 | +0.10 | +2.57 | **52.50** | **+0.83** |
| `pred_words <= 4` (Bare Fragment) -> Slice Median | 207 (`4.02%`) | Exact Set | -0.26 | +0.02 | +0.02 | +2.16 | **52.15** | **+0.48** |
| `pred_words <= 4` (Bare Fragment) -> Slice Median | 207 (`4.02%`) | Floor if < Med | +0.04 | +0.13 | +0.04 | +2.27 | **52.28** | **+0.62** |
| `MAX_NEW_TOKENS=192` Mid-Word Truncated -> Slice Median | 1742 (`33.85%`) | Exact Set | +0.42 | +1.02 | +0.12 | +0.37 | **52.15** | **+0.48** |
| `MAX_NEW_TOKENS=192` Mid-Word Truncated -> Slice Median | 1742 (`33.85%`) | Floor if < Med | +1.61 | +2.06 | +0.12 | +1.24 | **52.92** | **+1.26** |
| Degenerate N-gram Loops -> Slice Median | 418 (`8.12%`) | Exact Set | +0.03 | +0.47 | +0.09 | +0.30 | **51.89** | **+0.23** |
| Degenerate N-gram Loops -> Slice Median | 418 (`8.12%`) | Floor if < Med | +0.38 | +0.60 | +0.11 | +0.49 | **52.06** | **+0.40** |
| `Script = 0` (Bare Digits/Acronyms) -> Slice Median | 25 (`0.49%`) | Exact Set | -0.09 | +0.00 | +0.00 | +0.45 | **51.75** | **+0.09** |
| `Script = 0` (Bare Digits/Acronyms) -> Slice Median | 25 (`0.49%`) | Floor if < Med | +0.00 | +0.00 | +0.01 | +0.45 | **51.78** | **+0.12** |
| Combined (`<8w` OR Truncated OR Loop) -> Slice Median | 2365 (`45.96%`) | Exact Set | -0.21 | +0.09 | +0.11 | +2.46 | **52.28** | **+0.61** |
| Combined (`<8w` OR Truncated OR Loop) -> Slice Median | 2365 (`45.96%`) | Floor if < Med | +2.02 | +2.38 | +0.25 | +3.85 | **53.79** | **+2.13** |

### 1.4 Question-Stem Echo Impact Across Full Dev (`gold_words >= 15` with Gold Stem Echo)
| Lang | Prose Rows w/ Gold Stem | `%` Preds Omitting Stem | Mean `BS-F1` WITH Stem Echo | Mean `BS-F1` WITHOUT Stem Echo | **`Δ BS-F1` from Stem Echo** |
|---|---:|---:|---:|---:|---:|
| `as` | 47 | 4.26% | **51.71** | 58.05 | **-6.34** |
| `bn` | 522 | 6.90% | **51.37** | 46.69 | **+4.69** |
| `en` | 756 | 7.94% | **59.07** | 53.98 | **+5.10** |
| `hi` | 533 | 11.26% | **53.16** | 32.23 | **+20.93** |

---
## 2. Engine v2 Diagnostic (`W2-smoke-qwen3-14b` & `32b` vs `W0-smoke-qwen14b` & `32b`)
### 2.1 Matched 48 Dev Smoke IDs (`12/lang`) Side-by-Side Pathology Matrix
| Run | Macro `F1` (`P` / `R`) | `as F1` (trunc/12, loop) | `bn F1` (trunc/12, `\ufffd`) | `en F1` (words) | `hi F1` (`P` / `R`, trunc/12) |
|---|---:|---|---|---|---|
| `E1_full_qwen25_7b` | **48.84** (`50.7`/`48.3`) | `51.05` (9/12, L=0) | `47.77` (**11/12**, ufffd=6) | `50.68` (34.1w) | `45.85` (`44.5`/`49.4`, 6/12) |
| `W0_qwen25_7b` | **51.09** (`52.2`/`50.9`) | `51.31` (11/12, L=3) | `45.13` (**11/12**, ufffd=3) | `56.22` (32.7w) | `51.71` (`49.7`/`55.8`, 5/12) |
| `W0_qwen25_14b` | **52.63** (`53.6`/`52.6`) | `55.19` (7/12, L=0) | `47.98` (**11/12**, ufffd=5) | `59.16` (50.8w) | `48.21` (`47.0`/`50.8`, 4/12) |
| `W0_qwen25_32b` | **52.39** (`54.0`/`51.8`) | `56.41` (8/12, L=2) | `49.58` (**8/12**, ufffd=2) | `53.81` (42.9w) | `49.76` (`48.0`/`52.7`, 6/12) |
| `W2_qwen3_14b` | **54.13** (`56.5`/`52.9`) | `58.02` (5/12, L=2) | `47.86` (**10/12**, ufffd=3) | `59.79` (40.0w) | `50.86` (`49.4`/`54.0`, 3/12) |
| `W2_qwen3_32b` | **53.69** (`55.9`/`52.5`) | `62.25` (2/12, L=0) | `45.86` (**5/12**, ufffd=2) | `58.85` (49.1w) | `47.80` (`47.2`/`49.6`, 3/12) |

### 2.2 Concrete Evidence of the Four `bn` / `hi` Failure Modes on Matched Smoke Rows
1. **`MAX_NEW_TOKENS=192` Chopping Verbatim Gold Hits & Emitting `\ufffd` (`bn` & `as`):**
   - `bn_bd_e9401e4e` (`ভিসা পাসপোর্ট কি?`, gold `50w / 284ch`): `W2-qwen3-14b` generated the **exact gold text** (`পাসপোর্ট হলো আপনার পরিচয় পত্র... ঐ দেশ`) and got chopped mid-word at `181 chars` (`192` tokens), scoring `F1=84.57 (R=76.00)` instead of `100.00` (**`-15.43` F1 lost**).
   - `as_in_3e931309` (`অসমৰ প্ৰাকৃতিক সম্পদ কি কি?`, gold `43w / 281ch`): `W2-qwen3-14b` generated the **exact gold text** and got chopped mid-word `আন আন` at `166 chars` (`192` tokens), scoring `F1=83.85 (R=73.95)` instead of `100.00` (**`-16.15` F1 lost**).
   - `bn_bd_ec2085b7`, `bn_bd_220a1203`, `bn_bd_f294d521`: `W2-qwen3-14b` ended mid-UTF8-byte with `` (`...আপনার পাসপ`, `...আবেদন ফরম ডা`, `...নথি সংগ্রহ `).
2. **Verbatim Exemplar-Copy Contamination (`5/12 bn`, `8/12 hi` in `W2-qwen3-14b` copied `Example 1` with `95–100%` overlap):**
   - `bn_bd_286d3c70` (`অন অ্যারাইভাল ভিসা কি?`): Retrieved `EX_Q = কোন দেশ বাংলাদেশে অন এরাইভাল ভিসা দেয়?` (`BM25=11.44`). `W2-14b` copied the country-list answer verbatim (`আগমনের ভিসা (VOA) এবং ট্রানজিট ভিসা যুক্তরাজ্য...`), crashing to **`F1=35.43`** while `E1_minimal` (0 exemplars!) scored **`53.17` (`+17.74` higher)**!
   - `bn_bd_8c29ea17` (`জার্মানি ভিসা লাগবে কি?`): Copied `EX_Q = জার্মানি ভিসা পাওয়া কি সহজ?` (`BM25=13.18`) verbatim -> **`F1=39.68`** vs `E1_minimal`'s **`46.53`**.
   - `hi_in_7d0fb161` (`प्रवास के क्या फायदे हैं?` — migration benefits): Copied `EX_Q = ई-वीजा के क्या फायदे हैं?` (`BM25=11.72`) verbatim (`ई-वीज़ा ने वीज़ा आवेदन प्रक्रिया में क्रांति ला दी है...`) -> **`F1=44.17`** vs `W0`'s `52.19` and `E1`'s `49.50`!
   - `hi_in_d87ac943` (asked **Canada** documents) -> copied **Kuwait** exemplar verbatim; `hi_in_6bf34dd5` (generic work permit) -> copied **USCIS** exemplar verbatim; `as_in_b5f6ba70` (what is **capitalist economy**?) -> copied **Assam agricultural economy** exemplar verbatim (`BM25=8.08`)!
3. **Rigid `30–48w` Prompt Budget Crushing `hi` Precision on Short Factoid Golds:**
   - `hi_in_1c7a67d1` (gold `2w`: `30 दिन`) & `hi_in_df4922dc` (gold `2w`: `चीनी उद्योग`): Forcing `26–32w` prose drove `BS-P` down to `29.33` and `18.32`, making `hi` the ONLY language where `BS-P < BS-R` (`49.35` vs `54.01`).
4. **Digit Script Distribution Across Golds (`train` & `dev`):**
   - `as_in` dev: **`31.21%` `০-৯` vs `0.00%` `0-9`** (`AS_ORTHO_FIX` is 100% exact).
   - `hi_in` dev: **`30.79%` `0-9` vs `0.93%` `०-९`** (ASCII `0-9` is 97% dominant).
   - `bn_bd` dev: **`34.31%` `০-৯` vs `12.28%` `0-9`** (`০-৯` preferred in prose, `0-9` in URLs/codes like `DS-160`, `EB-2`).
   - `bn_in` dev: **`20.86%` `0-9` vs `11.40%` `০-৯`** (West Bengal `bn_in` uses ASCII `0-9` nearly **2:1** over `০-৯`! Never force `0-9 -> ০-৯` on `bn_in`).

---
## 3. Actionable Wave 3 Engineering & Prompt Specifications
### 3.1 Exact Optimal `(min_words, max_words, max_chars)` Target Windows Per `(lang, region)`
*Derived from `E1_lora_minimal` `BS-F1 >= 65` predictions, deconfounded for `MAX_NEW_TOKENS=192` right-censoring in Indic scripts and split by explanatory prose vs factoid/names queries:*

| Slice | E1 `BS-F1>=65` `pred_words` P25/P50/P75 | Dev Gold `words` P25/P50/P75 | **Wave-3 Prose `(min_w, max_w, max_ch)`** | **Wave-3 Factoid/`names` `(min_w, max_w, max_ch)`** |
|---|---|---|---|---|
| **`as_in`** | `6 / 17 / 27` | `20 / 30 / 37` | **`(18, 34, 250)`** | **`(8, 18, 135)`** |
| **`bn_bd`** | `7 / 8 / 11` | `14 / 26 / 39` | **`(18, 34, 250)`** | **`(8, 16, 120)`** |
| **`bn_in`** | `5 / 8 / 11` | `8 / 19 / 33` | **`(14, 28, 210)`** | **`(6, 14, 105)`** |
| **`en_bd`** | `17 / 28 / 38` | `28 / 40 / 48` | **`(20, 38, 260)`** | **`(10, 22, 150)`** |
| **`en_qa`** | `15 / 23 / 35` | `29 / 41 / 48` | **`(18, 35, 245)`** | **`(10, 20, 140)`** |
| **`hi_in`** | `8 / 11 / 13` | `21 / 36 / 50` | **`(18, 36, 230)`** | **`(8, 18, 120)`** |

### 3.2 Five Surgical Wave-3 Code Upgrades for `tools/make_llm_notebook.py`
1. **Fix `MAX_NEW_TOKENS` (`192 -> 384`) & SFT `[END_ID]` Slicing:** Set `MAX_NEW_TOKENS = 384` so 250-char `as`/`bn`/`hi` answers (~230–295 Qwen BPE tokens) finish cleanly with `।` (`0%` `\ufffd` corruption), and in `encode_train_examples` only append `[END_ID]` if `len(full_t_ids) <= cfg['MAX_NEW_TOKENS']` (otherwise omit `[END_ID]` so SFT never learns mid-word EOS!).
2. **Break Exemplar-Copy Shortcut:** Set `EXEMPLAR_MIN_BM25 = 11.0`, `EXEMPLAR_DROPOUT = 0.55`, and relabel the prompt header to `'Reference Q&A for local style and sentence length ONLY (answer ONLY the final Question; NEVER copy facts from examples if the entity or topic differs):'`.
3. **Question-Type Adaptive `SLICE_BUDGET_GUIDE`:** Detect factoid interrogatives (`কে/কয়টি/কবে/কত সালে/কোনটি` | `কেতিয়া/কিমানখন/কোনখন` | `कौन/कब/कितने/किस वर्ष` | `who/when/how many/which year` or `category == 'names'`) -> instruct **1 complete sentence (`8–18 words`)** opening with the question stem + exact entity; otherwise instruct **2 complete sentences** using the exact prose `(min_words, max_words, max_chars)` table above.
4. **Harden `clean_answer()`:** Strip `\ufffd`, strip verbatim leading question echo (`if first_clause == q_clean`), deduplicate consecutive repeated sentences/clauses (`>=4` words repeated `>=2x`), and trim trailing incomplete mid-word fragments back to the last `।`/`.` when `len(sentences) >= 2`.
5. **Gated External RAG Categories:** Set Tier-1 `RAG_CATEGORIES = ['cloths', 'names', 'literature', 'geography', 'education']` (optionally adding Tier-2 `['weather', 'language', 'events', 'business']` at `RAG_MIN_SCORE >= 0.70`), and strictly exclude `['immigration', 'religion', 'plants', 'food_drinks', 'sports', 'general']`.
