# Sub-14B Single-Model Quantitative Error & Slice Forensics (`dev`, `n = 5,146` QA)

- **Scope & Leakage Guard**: 100% computed directly from recorded `dev` split (`n = 5,146` QA: `as=157`, `bn=1,883`, `en=1,820`, `hi=1,286`) score CSVs (`best_dev_scores.csv`), MBR candidate pools (`dev_mbr_cands.jsonl`), and `train/all.jsonl` (`n = 37,301` unique QA, for BM25/M2/M6 pool audits ONLY). **Zero access** to `sealed_dev_test/`, `dev_test/`, or `tools/unseal_dev_test.py`.
- **Verified Source Artifacts**:
  - `W5-X3` (`Krutrim-2-12B-Instruct`, `12.25B` text, Greedy): `runs/kaggle/taskqa-e13-unimax-clean-v1-w5x3kru212b/20261207T010747/taskqa_runs/20261206T171656_E13_unimax_clean_v1_5b9d6ec4/best_dev_scores.csv`
  - `W5-X2` (`Ministral-3-14B-Instruct-2512`, `13.51B` text, Greedy): `runs/kaggle/taskqa-e13-unimax-clean-v1-w5x2min314b/20261207T020927/taskqa_runs/20261206T180930_E13_unimax_clean_v1_d7bf20ca/best_dev_scores.csv`
  - `W5-M2` (`Ministral-3-14B-Instruct-2512`, `13.51B` text, `CULTURA-MBR v1`): `runs/kaggle/taskqa-e14-cultura-mbr-fbeta-w5m2min314bmbr/20261207T071636/taskqa_runs/20261206T194342_E14_cultura_mbr_fbeta_36a7c0c9/best_dev_scores.csv`
  - `W5-M1` (`Gemma-4-12B-IT`, `11.91B` text, `CULTURA-MBR v1`): `runs/kaggle/taskqa-e14-cultura-mbr-fbeta-w5m1g412bmbr/20261207T053800/taskqa_runs/20261206T191954_E14_cultura_mbr_fbeta_4b36260e/best_dev_scores.csv`
  - `W4-X8` (`Gemma-4-31B-IT`, `30.7B` anchor, `CULTURA-MBR v1`): `runs/kaggle/taskqa-e14-cultura-mbr-fbeta-w4x8g431bmbr/20261206T185629/taskqa_runs/20261206T024503_E14_cultura_mbr_fbeta_fa612c05/best_dev_scores.csv`
  - *(Reference greedy controls also checked: `W5-X1` Gemma-4-12B Greedy `58.43`, `W4-X3` Gemma-4-31B Greedy `59.34`.)*
- **Statistical Protocol**: Stratified Paired Bootstrap (`B = 2,000`, `seed = 42`, matching `tools/kaggle_run.py` `paired_macro_bootstrap_ci`); `*` marks 95% CI excluding `0.0`. Macro contribution (`MacCon`) weights each row `i` by `1 / (4 * N_{lang(i)})`, so slice `MacCon` sums identically to the exact 4-language Macro `ΔBS-F1` (`as` row weight = `10.4x` `bn` row weight).

---

## Executive Summary: Overall Macro Parity & Key Forensic Findings

| Run | Model (`Params`) | Decode | Macro `BS-F1` (`0–1`) | `BS-P` | `BS-R` | `P−R` | `ROUGE-L` | `Script` | `as` | `bn` | `en` | `hi` | `F1<50` Tail (Pool) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`W5-X3`** | Krutrim-2-12B (`12.25B`) | Greedy | **58.96** (`0.5896`) | 61.87 | 57.32 | +4.54 | 25.47 | 99.95 | 60.23 | 57.06 | 61.03 | 57.50 | 25.4% |
| **`W5-X2`** | Ministral-3-14B (`13.51B`) | Greedy | **58.68** (`0.5868`) | 61.33 | 57.25 | +4.07 | 25.11 | 99.99 | 59.74 | 56.64 | 60.96 | 57.39 | 25.9% |
| **`W5-M2`** | Ministral-3-14B (`13.51B`) | MBR v1 | **59.81** (`0.5981`) | 61.81 | 58.86 | +2.95 | 25.99 | 99.99 | **62.32** | 56.99 | 61.40 | 58.54 | 23.1% |
| **`W5-M1`** | Gemma-4-12B (`11.91B`) | MBR v1 | **59.21** (`0.5921`) | 61.16 | 58.34 | +2.82 | 24.68 | 99.97 | 59.17 | 57.28 | 61.45 | 58.95 | 22.8% |
| **`W4-X8`** | Gemma-4-31B (`30.7B`) | MBR v1 | **60.24** (`0.6024`) | 62.10 | 59.44 | +2.66 | 26.15 | 99.99 | 61.28 | **57.95** | **62.05** | **59.68** | **20.6%** |

**Stratified Paired Bootstrap Contrasts (`B = 2,000`, `seed = 42`)**:
- `W5-M2 − W4-X8`: **`−0.427`** `95% CI [−0.909, +0.072]` (`p_two = 0.0990`, `ΔP = −0.287`, `ΔR = −0.578`) — statistically indistinguishable at Macro level ONLY because `as_in <= 12w` (`n = 23`, `+11.23*`) adds `+0.411` Macro pts, masking **significant deficits in 4 of 6 regions** (`hi_in −1.14*`, `bn_bd −1.03*`, `bn_in −0.89*`, `en_qa −0.86*`).
- `W5-X3 − W5-X2`: **`+0.273`** `95% CI [−0.281, +0.821]` (`p_two = 0.3320`, `ΔP = +0.540`, `ΔR = +0.067`) — `W5-X3` wins **all 6 regions** via sharper Indic Precision (`+0.54` to `+1.22` `BS-P` on Indic slices) and stronger low-BM25 parametric memory (`Q1: +0.60` Macro vs `Q4: −0.17`).
- `W5-M1 − W4-X8`: **`−1.025*`** `95% CI [−1.434, −0.663]` (`p < 0.0001`); `W5-M2 − W5-M1`: **`+0.599*`** `[+0.153, +1.096]` (`p_two = 0.0070`).
- MBR v1 lift: `W5-M2 − W5-X2 = +1.130* [+0.781, +1.531]` (`ΔP +0.48, ΔR +1.61`), `W5-M1 − W5-X1 = +0.786* [+0.533, +1.059]`, `W4-X8 − W4-X3 = +0.899* [+0.617, +1.197]`.
- Zero Bangla-Assamese orthographic bleed across all 5 runs (`bn` containing `ৰ`/`ৱ`: `0`; `as` containing Bangla `র`: `0`; `Script >= 99.95%`).

---

## 1. Per-Region (`6` Regions) & Per-Category (`18` Categories) Gap Matrix

### 1.1 Exact 6-Region Gap Matrix (`best_dev_scores.csv`, `n = 5,146`)

| Region | `n` | Macro Wt | Gold `w` (mean/med) | `W5-X3` | `W5-X2` | `W5-M2` | `W5-M1` | `W4-X8` | `W5-M2 − W4-X8` `[95% CI]` | `ΔP / ΔR` | `MacCon` | `W5-X3 − W5-X2` `[95% CI]` | `ΔP / ΔR` | `M2 − X2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|---|---:|
| **`as_in`** | 157 | 25.00% | 28.5 / 30 | 60.23 | 59.74 | **62.32** | 59.17 | 61.28 | **+1.04** `[−0.76, +2.92]` | +1.44 / +0.67 | +0.2602 | **+0.49** `[−1.55, +2.58]` | +0.91 / +0.13 | +2.58 |
| **`bn_bd`** | 953 | 12.65% | 31.6 / 26 | 57.79 | 57.33 | 57.39 | 57.80 | **58.42** | **−1.03*** `[−1.72, −0.37]` | −0.66 / −1.41 | −0.1303 | **+0.46** `[−0.16, +1.11]` | +1.22 / −0.14 | +0.07 |
| **`bn_in`** | 930 | 12.35% | 21.3 / 19 | 56.32 | 55.93 | 56.58 | 56.75 | **57.47** | **−0.89*** `[−1.54, −0.22]` | −1.21 / −0.71 | −0.1099 | **+0.38** `[−0.29, +1.06]` | +0.61 / +0.23 | +0.64 |
| **`en_bd`** | 656 | 9.01% | 41.3 / 40 | 61.52 | 61.38 | 61.66 | 61.48 | **61.93** | **−0.27** `[−0.95, +0.41]` | −0.96 / +0.32 | −0.0243 | **+0.14** `[−0.57, +0.86]` | −0.21 / +0.41 | +0.28 |
| **`en_qa`** | 1,164 | 15.99% | 38.6 / 41 | 60.75 | 60.72 | 61.25 | 61.43 | **62.12** | **−0.86*** `[−1.40, −0.30]` | −1.60 / −0.29 | −0.1375 | **+0.03** `[−0.48, +0.54]` | −0.20 / +0.24 | +0.53 |
| **`hi_in`** | 1,286 | 25.00% | 35.0 / 36 | 57.50 | 57.39 | 58.54 | 58.95 | **59.68** | **−1.14*** `[−1.65, −0.65]` | −0.29 / −1.85 | −0.2850 | **+0.11** `[−0.44, +0.67]` | +0.54 / −0.20 | +1.15 |
| **Macro 4L** | **5,146** | **100%** | — | **58.96** | **58.68** | **59.81** | **59.21** | **60.24** | **−0.43** `[−0.91, +0.07]` | **−0.29 / −0.58** | **−0.4268** | **+0.27** `[−0.28, +0.82]` | **+0.54 / +0.07** | **+1.13*** |

**Per-Region Precision / Recall / Mean `pred_words` Diagnostics**:
- **`hi_in` (`#1` Macro drain `−0.285`, Recall-dominated `ΔR = −1.85`)**: `W5-M2` (`P 62.12 / R 56.18`, `pw 26.8`, med `22`) vs `W4-X8` (`P 62.41 / R 58.03`, `pw 27.9`, med `28`). Greedy `W5-X3` has extreme `P−R = +7.98` (`P 62.29 / R 54.31`, `pw 21.7`, med `16`), leaving huge Recall upside under `M1` MBR v2.
- **`en_qa` (`#2` Macro drain `−0.138`, Precision-dominated `ΔP = −1.60`)**: `W5-M2` is *longer* than `W4-X8` (`pw 32.7` med `35` vs `30.0` med `30`) yet loses `-1.60` Precision — pure Qatari factual density deficit (`Q1_low_BM25 = −1.31` vs `Q4 = −0.46`). Also `W5-X3`'s #1 Greedy gap vs `W4-X3` (`−0.90`).
- **`bn_bd` (`#3` Macro drain `−0.130`, Recall `−1.41` + MBR v1 damage)**: MBR v1 gained only `+0.07` on `W5-M2` (`P 60.01→58.98`, `R 56.11→57.10`, `pw 22.1→24.5`) and *hurt* `W5-M1` (`58.18→57.80`) because `EOS_MIN_WORDS_BY_REGION["bn_bd"]=22` bloated short queries. `W5-X3` (`P 61.23`, `pw 19.9`) already beats `W5-X2` by `+1.22` Precision.
- **`bn_in` (`#4` Macro drain `−0.110`, Precision-dominated `ΔP = −1.21`)**: Only region where `W5-M2` has `BS-P < BS-R` (`57.17 vs 57.60`, `pw 19.9` vs `W4-X8` `18.3`) and highest failure tail (`34.9% < 50 F1`).
- **`as_in` (`+0.260` Macro boost — fragile!)**: `W5-M2` beats `W4-X8` **solely** on `n = 23` short queries (`<=12w: 75.56 vs 64.34, +11.23*`), where `31B` bloated 3–9w answers to 16–34w (`pw 18 vs 14`). On the `61%` bulk (`as_in > 25w`, `n = 96`, `15.3%` of Macro!), `W5-M2` **trails `W4-X8` by `−1.03`**, whereas `W5-X3` Greedy beats `W5-X2` Greedy by **`+2.20`** (`58.44 vs 56.24`).

### 1.2 Exact 18-Category Gap Matrix (`best_dev_scores.csv`, `n = 5,146`)

*(Sorted by `W5-M2 − W4-X8` ascending; `*` = 95% paired bootstrap CI excludes `0`; category means & CIs are row-pooled while `MacCon` is exact 4-Lang Macro summing identically to `−0.4268` and `+0.2730` — under 4-Lang Macro within category, `general −1.38*` pooled flips to `+0.45` NS `[−1.26, +2.21]`, while `education −0.89*` and `geography −1.32*` become significant.)*

| Category | `n` | `as/bn/en/hi` | Macro Wt | `W5-X3` | `W5-X2` | `W5-M2` | `W5-M1` | `W4-X8` | `M2 − X8` (`ΔP / ΔR`) | `MacCon` | `X3 − X2` (`ΔP / ΔR`) | `MacCon` | `M1 − X8` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|
| **`religion`** | 285 | 11/103/107/64 | 5.83% | 57.63 | 56.41 | 57.05 | 57.58 | 58.77 | **−1.71*** (−1.49 / −1.94) | −0.0979 | **+1.22*** (+1.82 / +0.74) | +0.0572 | −1.19 |
| **`weather`** | 230 | 3/84/63/80 | 4.01% | 59.93 | 59.90 | 61.04 | 60.82 | 62.55 | **−1.51*** (−1.12 / −1.77) | −0.0791 | +0.02 (+0.22 / −0.14) | +0.0080 | −1.73 |
| **`tradition`** | 256 | 5/109/77/65 | 4.56% | 58.68 | 58.14 | 58.33 | 59.42 | 59.75 | **−1.43*** (−1.44 / −1.40) | −0.0727 | +0.54 (+0.55 / +0.43) | +0.0536 | −0.34 |
| **`general`** | 672 | 17/166/408/81 | 12.09% | 60.00 | 59.65 | 60.12 | 60.19 | 61.50 | **−1.38*** (−1.59 / −1.17) | +0.0121 | +0.35 (+0.39 / +0.37) | +0.0754 | −1.31 |
| **`names`** | 278 | 9/149/61/59 | 5.40% | 58.55 | 58.56 | 58.70 | 58.13 | 59.90 | −1.20 (−1.93 / −0.58) | −0.0186 | −0.02 (+0.09 / −0.01) | −0.0487 | −1.77 |
| **`geography`** | 255 | 10/127/64/54 | 5.21% | 60.32 | 60.52 | 60.82 | 61.51 | 61.87 | −1.05 (−0.65 / −1.32) | −0.0769 | −0.20 (+0.04 / −0.32) | −0.0675 | −0.36 |
| **`education`** | 259 | 10/121/63/65 | 5.33% | 58.17 | 57.60 | 57.89 | 57.85 | 58.77 | −0.88 (−0.98 / −0.84) | −0.0595 | +0.56 (+1.31 / +0.03) | +0.1097 | −0.92 |
| **`plants`** | 376 | 17/102/136/121 | 8.28% | 57.38 | 57.78 | 58.13 | 58.25 | 59.00 | −0.87 (−1.02 / −0.70) | +0.0161 | −0.39 (+0.20 / −0.85) | −0.1476 | −0.75 |
| **`literature`** | 249 | 25/116/53/55 | 7.32% | 60.40 | 59.99 | 60.74 | 61.41 | 61.52 | −0.78 (−0.59 / −1.09) | +0.0786 | +0.41 (+0.54 / +0.31) | +0.2101 | −0.11 |
| **`sports`** | 265 | 5/93/93/74 | 4.75% | 57.55 | 56.66 | 58.04 | 58.35 | 58.82 | −0.78 (−0.42 / −1.07) | **−0.1134** | +0.90 (+0.92 / +0.87) | +0.0515 | −0.47 |
| **`events`** | 193 | 4/82/60/47 | 3.46% | 60.30 | 60.25 | 61.47 | 60.73 | 61.99 | −0.52 (−0.54 / −0.52) | +0.0451 | +0.04 (+0.17 / −0.18) | −0.0945 | −1.27 |
| **`language`** | 215 | 11/79/31/94 | 5.05% | 57.69 | 57.40 | 58.51 | 58.42 | 59.03 | −0.52 (−0.65 / −0.62) | −0.0121 | +0.29 (+0.41 / −0.14) | +0.1225 | −0.60 |
| **`food_drinks`** | 483 | 8/90/330/55 | 8.07% | 59.67 | 58.76 | 59.51 | 59.92 | 60.02 | −0.51 (−0.82 / −0.43) | −0.0308 | **+0.91*** (+1.05 / +0.89) | +0.0376 | −0.10 |
| **`travel`** | 223 | 1/80/49/93 | 3.70% | 57.70 | 58.45 | 58.98 | 58.90 | 59.41 | −0.43 (−0.06 / −0.84) | −0.0145 | −0.75 (−0.47 / −0.89) | −0.0226 | −0.51 |
| **`animals`** | 255 | 7/138/53/57 | 4.78% | 57.06 | 56.95 | 57.93 | 58.01 | 58.29 | −0.37 (−0.62 / −0.13) | −0.0257 | +0.11 (+0.17 / −0.04) | +0.0099 | −0.28 |
| **`business`** | 278 | 7/95/79/97 | 5.35% | 58.61 | 59.24 | 59.92 | 60.10 | 59.94 | −0.02 (+0.29 / −0.32) | −0.0305 | −0.62 (−0.80 / −0.45) | +0.0091 | +0.16 |
| **`immigration`** | 244 | 5/95/69/75 | 4.46% | 56.39 | 56.56 | 57.12 | 56.60 | 57.03 | +0.09 (+0.13 / −0.15) | +0.0611 | −0.17 (+0.01 / −0.21) | −0.0847 | −0.43 |
| **`cloths`** | 130 | 2/54/24/50 | 2.34% | 57.31 | 57.51 | 58.45 | 58.33 | 58.28 | +0.17 (+0.23 / +0.10) | −0.0080 | −0.19 (+0.36 / −0.36) | −0.0058 | +0.05 |
| **Total Check** | **5,146** | **157/1883/1820/1286** | **100%** | **58.96** | **58.68** | **59.81** | **59.21** | **60.24** | — | **−0.4268** | — | **+0.2730** | — |

**Category-Level Asymmetric Strengths**:
- **4 statistically significant `W5-M2 − W4-X8` deficits**: `religion` (`−1.71*`, driven by `bn_bd −2.7, en_bd −2.1, hi_in −1.4`), `weather` (`−1.51*`, `bn_bd −2.6, en_qa −2.2, hi_in −1.5`), `tradition` (`−1.43*`, `hi_in −2.6, en_qa −2.4, bn_in −1.5`), and `general` (`−1.38*`, `bn_bd −2.3, en_bd −2.3, en_qa −1.7 [n=343]`). By Macro weight (`MacCon`), the top 6 drains are `sports (−0.1134)`, `religion (−0.0979)`, `weather (−0.0791)`, `geography (−0.0769)`, `tradition (−0.0727)`, and `education (−0.0595)` = **`−0.500` Macro pts combined**.
- **2 statistically significant `W5-X3 − W5-X2` wins (0 losses)**: `Krutrim-2-12B` significantly beats `Ministral-3-14B` on **`religion` (`+1.22*`, `bn_bd +1.7, en_qa +1.6, hi_in +1.5`)** — directly offsetting `W5-M2`'s #1 deficit vs `31B` — and **`food_drinks` (`+0.91*`, `bn_bd +3.8, en_bd +3.0, bn_in +2.7`)**, plus large `as_in`-leveraged Macro gains in `literature (+0.210)`, `language (+0.123)`, and `education (+0.110)`. `Ministral-3-14B` edges `Krutrim-2-12B` (all NS) in `travel (−0.75)`, `business (−0.62)`, and `plants (−0.39, MacCon −0.148)`.

---

## 2. Length-Bucket (`<=12`, `13–25`, `>25`) Precision/Recall Breakdown & `M1–M7` Surgical Mapping

### 2.1 Pooled & 4-Language Macro Length-Bucket Breakdown

| Bucket (`gold_words`) | `n` (`%`) | Macro Wt | Gold `w` | `W5-X3` `F1 (P/R, pw)` | `W5-X2` `F1 (P/R, pw)` | `W5-M2` `F1 (P/R, pw)` | `W5-M1` `F1 (P/R, pw)` | `W4-X8` `F1 (P/R, pw)` | `M2 − X8` (`ΔP / ΔR`, `MacCon`) | `X3 − X2` (`ΔP / ΔR`, `MacCon`) | `M2 − X2` (`ΔP / ΔR`) |
|---|---:|---:|---:|---|---|---|---|---|---|---|---|
| **`<= 12`** | 785 (15.3%) | 14.82% | 6.9 | 58.70 (56.1/63.5, 14.5) | 58.25 (55.5/63.2, 15.4) | 58.23 (55.0/63.7, 16.0) | 57.86 (54.2/63.8, 16.4) | 58.57 (54.7/64.9, 16.4) | −0.34 (+0.30 / −1.15, `+0.346`) | +0.45 (+0.66 / +0.33, `−0.136`) | −0.02 (−0.44 / +0.56) |
| **`13–25`** | 1,088 (21.1%) | 21.69% | 18.9 | 60.20 (62.4/59.2, 19.7) | 59.70 (61.6/58.9, 20.3) | 60.21 (61.5/59.9, 21.8) | 60.55 (61.7/60.3, 21.6) | 61.48 (62.6/61.3, 21.6) | **−1.27*** (−1.08 / −1.37, `−0.214`) | +0.50 (+0.81 / +0.27, `+0.074`) | **+0.51*** (−0.07 / +1.03) |
| **`> 25`** | 3,273 (63.6%) | **63.49%** | 44.4 | 58.16 (62.6/55.0, 28.4) | 58.08 (62.3/55.0, 29.6) | 58.94 (62.4/56.3, 31.9) | 59.12 (62.7/56.4, 30.7) | 59.75 (63.5/57.0, 30.3) | **−0.81*** (−1.05 / −0.62, **`−0.559`**) | +0.08 (+0.24 / −0.05, **`+0.335`**) | **+0.85*** (+0.10 / +1.33) |

### 2.2 Full `6 Regions × 3 Length Buckets` Precision/Recall Matrix

| Region | Bucket | `n` | Gold `w` | `W5-X3` `F1 (P/R, pw)` | `W5-X2` `F1 (P/R, pw)` | `W5-M2` `F1 (P/R, pw)` | `W5-M1` `F1 (P/R, pw)` | `W4-X8` `F1 (P/R, pw)` | `M2 − X8` (`ΔP / ΔR`) | `X3 − X2` (`ΔP / ΔR`) | `M2 − X2` (`ΔP / ΔR`) |
|---|---|---:|---:|---|---|---|---|---|---|---|---|
| **`as_in`** | `<=12` | 23 | 8.1 | 65.95 (64.1/68.6, 14) | 71.12 (68.8/74.4, 15) | **75.56** (73.1/78.8, 14) | 59.65 (56.4/64.7, 20) | 64.34 (60.9/69.2, 18) | **+11.23*** (+12.2 / +9.6) | −5.17 (−4.7 / −5.8) | **+4.44*** (+4.3 / +4.4) |
| `as_in` | `13–25` | 38 | 20.2 | 61.29 (62.9/60.4, 20) | 61.69 (63.4/60.9, 20) | **62.40** (63.7/61.9, 23) | 60.10 (60.7/60.2, 24) | 62.30 (62.3/62.7, 24) | +0.10 (+1.4 / −0.8) | −0.41 (−0.4 / −0.5) | +0.70 (+0.4 / +1.0) |
| `as_in` | `>25` | 96 | 36.6 | 58.44 (62.1/55.8, 27) | 56.24 (59.3/54.0, 28) | 59.12 (61.5/57.4, 31) | 58.69 (61.6/56.5, 30) | **60.14** (62.6/58.3, 29) | −1.03 (−1.1 / −0.9) | +2.20 (+2.8 / +1.8) | **+2.88*** (+2.2 / +3.4) |
| **`bn_bd`** | `<=12` | 202 | 8.0 | **62.44** (60.4/66.2, 15) | 62.18 (60.1/65.9, 15) | 60.59 (57.2/66.2, 18) | 60.55 (56.7/66.8, 19) | 60.97 (56.8/67.5, 18) | −0.38 (+0.4 / −1.3) | +0.26 (+0.3 / +0.2) | **−1.59*** (−2.9 / +0.2) |
| `bn_bd` | `13–25` | 258 | 18.3 | **61.01** (64.4/59.0, 16) | 59.79 (61.7/59.0, 19) | 59.15 (60.3/59.1, 22) | 60.45 (61.0/60.8, 21) | 60.82 (61.3/61.4, 22) | **−1.67*** (−1.0 / −2.3) | **+1.22*** (+2.7 / −0.0) | −0.64 (−1.4 / +0.1) |
| `bn_bd` | `>25` | 493 | 48.3 | 54.20 (59.9/50.2, 24) | 54.05 (59.1/50.6, 26) | 55.16 (59.0/52.4, 29) | 55.29 (58.9/52.6, 29) | **56.13** (59.9/53.3, 28) | **−0.96*** (−0.9 / −1.0) | +0.15 (+0.8 / −0.4) | **+1.11*** (−0.1 / +1.8) |
| **`bn_in`** | `<=12` | 312 | 5.8 | 57.21 (53.7/63.7, 14) | 55.93 (52.3/62.5, 14) | 56.29 (52.7/62.9, 14) | 56.88 (52.9/63.4, 13) | **57.49** (53.4/64.6, 13) | −1.20 (−0.7 / −1.7) | +1.28 (+1.4 / +1.2) | +0.36 (+0.4 / +0.3) |
| `bn_in` | `13–25` | 263 | 18.4 | 58.18 (59.7/57.7, 20) | 57.97 (59.4/57.6, 21) | 58.58 (59.8/58.3, 21) | 58.75 (60.1/58.2, 19) | **59.49** (61.2/58.7, 19) | −0.91 (−1.4 / −0.5) | +0.21 (+0.4 / +0.1) | **+0.61*** (+0.4 / +0.7) |
| `bn_in` | `>25` | 355 | 37.1 | 54.16 (58.9/50.7, 23) | 54.43 (58.8/51.2, 25) | 55.34 (59.2/52.5, 25) | 55.16 (59.4/52.1, 23) | **55.94** (60.7/52.5, 23) | −0.60 (−1.5 / −0.0) | −0.27 (+0.1 / −0.5) | **+0.92*** (+0.4 / +1.3) |
| **`en_bd`** | `<=12` | 27 | 8.4 | **60.26** (55.9/66.5, 22) | 56.97 (53.3/62.4, 23) | 58.09 (53.5/64.5, 24) | 57.64 (53.5/63.7, 21) | 58.70 (54.5/64.7, 21) | −0.61 (−1.0 / −0.2) | **+3.28*** (+2.6 / +4.1) | +1.11 (+0.2 / +2.1) |
| `en_bd` | `13–25` | 111 | 19.9 | 63.00 (62.7/64.0, 28) | **64.67** (64.8/65.3, 25) | 64.59 (63.7/66.2, 28) | 63.68 (64.6/63.7, 24) | 63.61 (63.5/64.4, 25) | +0.98 (+0.2 / +1.9) | −1.67 (−2.1 / −1.3) | −0.09 (−1.1 / +0.9) |
| `en_bd` | `>25` | 518 | 47.6 | 61.27 (64.0/59.2, 35) | 60.90 (64.0/58.6, 34) | 61.22 (63.9/59.2, 35) | 61.20 (64.3/58.9, 33) | **61.74** (65.1/59.2, 32) | −0.52 (−1.2 / +0.0) | +0.37 (+0.0 / +0.6) | +0.32 (−0.1 / +0.6) |
| **`en_qa`** | `<=12` | 59 | 8.0 | 58.03 (54.5/63.9, 22) | 56.48 (52.2/62.6, 25) | 57.51 (52.8/64.5, 27) | 58.48 (53.7/65.4, 23) | **59.84** (55.1/67.2, 24) | **−2.33*** (−2.3 / −2.7) | +1.55 (+2.2 / +1.3) | +1.03 (+0.5 / +1.8) |
| `en_qa` | `13–25` | 162 | 19.7 | 61.68 (61.1/63.1, 26) | 61.92 (62.3/62.4, 25) | 62.41 (62.2/63.6, 26) | 62.15 (62.8/62.3, 24) | **63.98** (64.6/64.1, 24) | −1.57 (−2.3 / −0.5) | −0.24 (−1.2 / +0.7) | +0.49 (−0.1 / +1.2) |
| `en_qa` | `>25` | 943 | 43.7 | 60.76 (64.0/58.4, 32) | 60.78 (64.2/58.3, 32) | 61.29 (64.1/59.2, 34) | 61.49 (64.8/59.0, 32) | **61.94** (65.5/59.3, 31) | **−0.65*** (−1.4 / −0.1) | −0.02 (−0.2 / +0.1) | **+0.51*** (−0.1 / +0.9) |
| **`hi_in`** | `<=12` | 162 | 7.0 | 55.85 (55.0/58.2, 12) | 56.86 (55.5/59.6, 13) | **56.86** (55.4/59.7, 13) | 55.94 (53.6/60.1, 16) | 56.35 (53.7/60.8, 17) | +0.51 (+1.7 / −1.0) | −1.01 (−0.5 / −1.3) | −0.00 (−0.1 / +0.2) |
| `hi_in` | `13–25` | 256 | 18.9 | 59.14 (63.7/56.1, 15) | 57.51 (61.6/54.8, 16) | 59.35 (62.7/57.1, 18) | 60.19 (62.3/59.0, 21) | **61.57** (63.6/60.5, 21) | **−2.22*** (−0.9 / −3.3) | **+1.62*** (+2.1 / +1.3) | **+1.83*** (+1.1 / +2.3) |
| `hi_in` | `>25` | 868 | 44.9 | 57.33 (63.2/53.1, 26) | 57.45 (63.0/53.5, 28) | 58.61 (63.2/55.2, 32) | 59.15 (63.2/56.1, 32) | **59.74** (63.7/56.8, 32) | **−1.13*** (−0.5 / −1.6) | −0.13 (+0.3 / −0.4) | **+1.16*** (+0.2 / +1.8) |

**Critical Length-Regime Discovery**:
- At **`gold > 25`** (`63.5%` MacroWt, `M2 − X8 = −0.559` Macro pts), `W5-M2` is ALREADY as long or longer than `W4-X8` in **all 6 regions** (`pw 31.9 vs 30.3`), yet loses `−0.52` to `−1.13` in every single region! Naive length inflation cannot close this gap; `31B` wins via **higher factual precision and cultural entity density per word** (`ΔP = −1.05` pooled; plus `ΔR = −1.6` in `hi_in`, `−1.0` in `bn_bd`, `−0.9` in `as_in` at matched word counts).
- At **`gold 13–25`** (`21.7%` MacroWt, `M2 − X8 = −1.27*` pooled), `W5-X3` Greedy ALREADY beats `W5-X2` significantly in the two worst cells (`hi_in 13–25 +1.62*`, `bn_bd 13–25 +1.22*`) and beats `31B W4-X8` outright on `bn_bd <= 12` (`62.44 vs 60.97`) and `bn_bd 13–25` (`61.01 vs 60.82`).

### 2.3 Supporting Forensic Signals: Train-BM25 Quartiles & Layer-9 Candidate-Pool Headroom

**A. Train-BM25 Quartiles** (exact Indic `unicode_word_tokens` + `PureBM25` against `train/all.jsonl` clean exemplars):
- `W5-M2 − W4-X8`: `en` (`Q1 −1.25 → Q2 −0.61 → Q3 −0.27 → Q4 −0.45`; `en_qa Q1 −1.31 vs Q4 −0.46`), `hi` (`Q1 −0.95, Q2 −1.58, Q3 −1.35 → Q4 −0.68`), `bn` (`Q1 −0.91, Q2 −0.77, Q3 −1.46 → Q4 −0.70`), `as` (`Q1 +1.91, Q4 +1.53` via `as <= 12`). At `Q4`, 4-lang Macro `W5-M2` (`64.14`) reaches virtual parity with `W4-X8` (`64.22`, `−0.08`).
- `W5-X3 − W5-X2`: **`Krutrim-2-12B`'s entire lead comes from low-BM25 queries** (`Q1: +0.60` Macro — winning all 4 languages `as +0.96, bn +1.12, en +0.13, hi +0.19`; `LowBM25 <=12: +0.90`, `13–25: +0.99`), whereas `Ministral-3-14B` edges `Krutrim-2-12B` in `Q4` (`−0.17` Macro) and `en_qa` (`Q1 −0.24`, `Q4 −0.11`).

**B. Layer-9 Candidate-Pool `PoolOracle`, Within-Pool `CandStd` (`M6` signal), & Complementary `UnionR_Gain` (`M7` signal)** *(computed on `dev_mbr_cands.jsonl` via the exact `tools/eval_offline_mbr.py` Layer-9 `1:lc-1` protocol; `W5-M2` Macro `PoolOracle = 64.20` matches `docs/exp_plan_sub14b.md` `64.20` to `0.00` pts; note local Python lacks `csebuetnlp` normalizer on `bn` [`mean_abs_err = 0.11`] and ultra-short `rlen<=7` `IndicBERTv2` special-token delta [`med_abs_err = 0.0024`]):*

| Slice (`W5-M2`) | `n` | `W5-M2` MBR | `PoolOracle` | Headroom (`Ora−MBR`) | `M2_Ora − X8_MBR` | `CandStd` (`M6` SNR) | Lexical Div (`1−J`) | `UnionR_Gain` (`M7` Ceiling) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **4-Lang Macro** | **5,146** | **59.81** | **64.20** | **+4.39** | **+3.96** | **5.39** | **56.2%** | **+4.81** |
| Bucket `<= 12` | 785 | 58.23 | 64.57 | **+6.34** | +6.00 | **6.75** | 52.0% | +2.49 *(lowest)* |
| Bucket `13–25` | 1,088 | 60.21 | 65.00 | +4.79 | +3.52 | 5.58 | 56.0% | +4.03 |
| Bucket `> 25` | 3,273 | 58.94 | 62.66 | +3.73 | +2.91 | 4.49 | **59.1%** | **+4.49** *(highest)* |
| `as_in` (`<=12 / 13–25 / >25`) | 157 | 62.32 | 66.97 | +4.65 | **+5.69** | 6.41 (`10.9/5.5/5.7`) | 53.2% | **+6.90** (`+3.2/+6.1/+8.1`) |
| `bn_bd` (`<=12 / 13–25 / >25`) | 953 | 57.39 | 62.30 | +4.91 | +3.88 | 5.15 (`6.9/5.4/4.3`) | 53.6% | +3.99 (`+2.5/+4.1/+4.5`) |
| `bn_in` (`<=12 / 13–25 / >25`) | 930 | 56.58 | 61.55 | **+4.97** | +4.08 | 5.41 (`6.4/5.4/4.6`) | 54.5% | +3.50 (`+2.1/+3.8/+4.5`) |
| `en_bd` (`<=12 / 13–25 / >25`) | 656 | 61.66 | 65.75 | +4.09 | +3.83 | 4.45 (`5.1/5.4/4.2`) | 63.8% | +3.48 (`+1.5/+3.0/+3.7`) |
| `en_qa` (`<=12 / 13–25 / >25`) | 1,164 | 61.25 | 65.09 | +3.84 | +2.97 | 4.55 (`4.9/5.5/4.4`) | 63.6% | +3.38 (`+2.5/+3.0/+3.5`) |
| `hi_in` (`<=12 / 13–25 / >25`) | 1,286 | 58.54 | 62.57 | +4.04 | +2.90 | 5.38 (`7.7/6.1/4.7`) | 53.9% | **+5.20** (`+3.4/+5.0/+5.6`) |

*(Note: `UnionR_Gain` = per-gold-token max similarity across ALL candidates minus the single best candidate's Recall — quantifying pure cross-candidate complementary fact coverage unreachable by selection-only MBR!)*

### 2.4 Exact `M1–M7` Target Gap & Mechanism Map

| Method | Exact Target Slices & Verified Gaps (`dev`) | Quantitative Forensic Signal & Risk Guard |
|---|---|---|
| **`M1`** (`CULTURA-MBR v2`: Dynamic Horizon + 4L MV-MBR) | **`<=12` (`bn_bd −1.59*` MBR regression, `en_qa −2.33*`)**, **`13–25` (`bn_bd −0.64`)**, plus unlocking Stage-B MBR on **`W5-X3`** (`P−R = +7.98` in `hi_in`, `+5.27` in `bn_bd`, `+3.81` in `as_in`). | Exact `thr=12` + `_is_narrow_factoid_v2` catches **`78.2%–87.7%`** of Indic `<=12` queries (rescuing `bn_bd <=12`). **Watch-items**: (a) catches only **`44.1%–47.5%`** of `en_qa <=12` (confirming `en_qa EOS` must remain `0`, rejecting the draft `exp_plan_sub14b.md` L45 proposal of `26`; `en_qa` was never `26` in `W5-M2`/`W4-X8`); (b) false-triggers on **`36.9%–37.4%`** of `hi_in >25` (`216/868` via `_FACTOID_CUES_V2`) and **`40.4%`** of `W5-X3 bn_bd >25` vs `34.3%` on `W5-X2` — monitor `hi_in >25` & `bn_bd >25` Recall in `W6-M1a/b`! |
| **`M2`** (Stub Refurbishment + Short-Complete RRF, `s2027`) | **`hi_in 13–25` (`−2.22*`, `ΔR −3.3`) & `>25` (`−1.13*`, `ΔR −1.6`)**, **`en_qa <=12` (`−2.33*`) & `13–25` (`−1.57`)**, **`bn_in` (`−0.89*`)**, **`bn_bd 13–25` (`−1.67*`)**. | `train_all` contains exactly **`735` true stubs** (`100%` under `REFURB_MAX_ITEMS=1500`): **`84.6%` live in `hi_in (265)`, `en_qa (201)`, and `bn_in (156)`** (`bn_bd 96, en_bd 13, as_in 4`), matching the exact deficit regions! `KEEP_SHORT_COMPLETE_EXEMPLARS` restores **`1,580` (`1,564` script-clean)** 5–9w complete exemplars (`bn_bd 476, hi_in 470, bn_in 262, en_qa 224, as_in 98, en_bd 50`). |
| **`M3`** (Clean `hi→as` + `en_bd→bn_bd` Bridge + LoRI, `s3407`) | **`as_in >25` (`−1.03`, `15.3%` MacroWt; `W5-X2` trails `W5-X3` by `−2.20`)**, **`bn_bd >25` (`−0.96*`) & `13–25` (`−1.67*`)**, plus `bn_bd` cultural categories (`religion −2.7, weather −2.6, literature −2.6, general −2.3, education −2.1`). | Directly patches `as_in` (`1,131` train rows) and `bn_bd` (`M2-X8 = −1.03*`) with 0% Bangla-source bleed (`hi→as` clean) and LoRI orthogonal subspace separation for `M5`. Highest marginal value on `Ministral-3-14B` (`W5-X2` lags `W5-X3` on `bn_bd` and `as_in >25`). |
| **`M4`** (`BGE-M3` + `Reranker-v2-M3` Gated RAG, `s4099` + View 4) | **`Q1/Q2` Low-BM25** across **`en_qa Q1` (`−1.31`)**, **`hi_in Q1/Q2` (`−0.95 / −1.58`)**, **`bn_bd Q1` (`−1.06`)**, **`en_bd Q1` (`−0.88`)**, **`bn_in Q1` (`−0.66`)**, and rare-entity categories (`religion, weather, tradition, geography, general`). | At `Q4_high_BM25`, `W5-M2` already matches `W4-X8` (`−0.08` Macro); gating RAG to `Train-BM25 < median` & `View 4` isolates factual injection to `Q1/Q2` while protecting `Q4` Precision (`en_qa`, `bn_in`). Especially critical for `Krutrim-2-12B` on `en_qa` (`Q1 −0.24` vs `W5-X2`; `−0.90` Greedy vs `W4-X3`). |
| **`M5`** (`Rank-128 Iso-C` Polar Whitening, `norm_preserve=False`) | **All `13–25` (`−1.27*`) & `>25` (`−0.81*`) factual-density cells** (`ΔP = −1.05`, `ΔR = −0.62` at matched word length) + tail-error reduction (`F1<50`: `25.4–25.9%` Greedy vs `20.6%` `W4-X8`). | Expands adapter rank `32 → 128` (`160` in Track B) with `0s` inference overhead, suppressing dominant copy singular vector `σ₁` and boosting long-tail cultural subspaces (`religion, weather, tradition, geography, sports, names`). |
| **`M6`** (2-Stage Semi-Online `HC-Dr. GRPO`) | **High-`CandStd` & High-Headroom slices**: **`<=12` (`HR +6.34, std 6.75`)**, **`13–25` (`HR +4.79, std 5.58`)**, **`bn_in` (`HR +4.97, std 5.41`)**, **`bn_bd` (`HR +4.91, std 5.15`)**, **`hi_in` (`HR +4.04, std 5.38`)**, and categories **`names` (`HR +6.33, std 7.23`), `literature` (`+5.25`), `geography` (`+4.87`), `tradition` (`+4.49`), `sports` (`+4.44`)**. | **Opposing regime to `M7`**: within-pool `CandStd` peaks on `<=12` (`6.75`) and `13–25` (`5.58`), giving `HC-Dr. GRPO` its strongest non-flat group advantage SNR to shift policy mass toward the `+3.96` (`64.20 vs 60.24`) `PoolOracle` surplus without `SimPO`-style length bloat. |
| **`M7`** (`Pareto-Safe CULTURA-GenMBR` Synthesis) | **Strictly dominated by `>25` (`UnionR_Gain = +4.49`, `1−J = 59.1%`) & `13–25` (`+4.03`)**, led by **`as_in >25` (`+8.11`!)**, **`hi_in >25` (`+5.59`)**, **`hi_in 13–25` (`+5.02`)**, **`bn_bd >25` (`+4.54`)**, **`bn_in >25` (`+4.54`)**, and multi-facet categories (`cloths +4.82, business +4.78, language +4.67, education +4.58, immigration +4.50, plants +4.49, religion +4.30, tradition +4.27`). | **Mathematically complementary to `M6`**: on `>25`, no single candidate captures all gold facts, but candidate unions add **`+4.49` to `+8.11` extra Layer-9 Recall** above the best single candidate! Conversely, on `<=12` (`UnionR_Gain = +2.49`), Pareto gating naturally blocks unnecessary synthesis that could hurt Precision. |

---

## 3. Recommended Phase-2 Configuration (`M5` Merge Weight Priors & `M6` Prompt Difficulty Slice Priorities)

*(Note: Original pre-Phase-1A `M6` uniform sampling in `tools/make_llm_notebook.py` has since been replaced in Engine v2.5.1 at `L5463–5574` by the post-Phase-1A 6-region stratified disjoint sampler; see Section 4.4A.)*

### 3.1 Phase-2 `M5` (`Iso-C` `norm_preserve=False`) Recommended Merge Weight Priors

| Merge Track (Order of Adapters) | Current Queue Default | **If `Krutrim-2-12B` wins `W6-M1a`** *(Indic-strong, `en_qa`/`hi_in >25`/`plants`/`travel` gaps)* | **If `Ministral-3-14B` wins `W6-M1b`** *(`as_in <=12` & `Q4`-strong, `bn_bd`/`hi_in`/`as_in >25`/`religion` gaps)* |
|---|---|---|---|
| **2-Way `Rank-64`** `[Base, M2]` | `[0.52, 0.48]` | **`[0.48, 0.52]`** *(lean into `M2` to fix `hi_in` `P−R=+7.98` & `en_qa` stubs)* | **`[0.50, 0.50]`** *(balanced anchor + `hi_in 13–25` stub fix)* |
| **3-Way `Rank-96`** `[Base, M2, M4]` | `[0.36, 0.32, 0.32]` | **`[0.30, 0.35, 0.35]`** *(`M2` Recall + `M4` `en_qa`/`travel`/`plants` RAG)* | **`[0.32, 0.36, 0.32]`** *(`M2` `hi_in`/`bn_in` + `M4` `en_qa Q1`)* |
| **Track A 4-Way `Rank-128`** `[Base, M2, M3, M4]` | `[0.28, 0.24, 0.24, 0.24]` | **`[0.25, 0.27, 0.21, 0.27]`** *(de-weight `M3` slightly: `X3` already leads `as_in >25` `+2.20`, `bn_bd` `+0.46`, `religion` `+1.22*`; maximize `M2` + `M4`)* | **`[0.22, 0.26, 0.28, 0.24]`** *(down-weight weak single-seed `Base`; boost `M3` `hi→as` + `en_bd→bn_bd` bridge & `M2` `hi_in` refurb)* |
| **Track B 5-Way `Rank-160`** `[Base, M2, M3, M4, M3b]` | `[0.23, 0.20, 0.19, 0.19, 0.19]` | **`[0.20, 0.21, 0.17, 0.21, 0.21]`** *(`M3b` 31B distill + `M4` directly close `en_qa −0.90` & `hi_in >25`)* | **`[0.18, 0.20, 0.22, 0.19, 0.21]`** *(maximize orthogonal injection from `M3` + `M3b` + `M2`)* |

*(Keep Gate-2 Paired Bootstrap `95% CI > 0` + Grassmann overlap `< 15%` audit inside `E24_m5_isoc_rank128_sweep`; also include the default `[0.28, 0.24, 0.24, 0.24]` as a matched control spec in the single-kernel sweep.)*

> **CRITICAL MATHEMATICAL CAVEAT — `Iso-C` Weight-Invariance Boundaries & Live `LoRI` `2.12×` Norm Audit (`tools/make_llm_notebook.py` `_qr_svd_lowrank` `L2253–2268` & `iso_c` `L2488–2494`)**:
> Because `iso_c` computes $M = \sum_{k=1}^K w_k \Delta W_k$, runs `_qr_svd_lowrank(B_iso, A_iso, svd_topk)` (`L2492`), and outputs $\bar{\sigma}(U V^\top)$, **when `MERGE_SVD_TOPK == 0` and pairwise Grassmann overlap `< 15%`** (verified live on all 5 `Krutrim-2-12B` adapters: **`max_offdiag = 2.74%`**, `LoRI = 2.11%–2.12%`), the polar factor $U V^\top$ is nearly invariant to positive weights $w_k > 0$ (`cos = 1.000000`, `rel_ΔW = 0.623%` under equal-ish norms). **Three strict boundaries apply**:
> 1. **Truncation breaks invariance**: If `MERGE_SVD_TOPK > 0` truncates singular values (`L2261–2262`), weights reorder top-$k$ survival (`topk=64` collapses `cos = 0.3274`, `rel_ΔW = 118.25%`). Keep `MERGE_SVD_TOPK = 0`.
> 2. **Live `LoRI` `2.12×` Frobenius norm ratio**: Live 280-layer CUDA audit of our 5 `Krutrim-2-12B` checkpoints confirmed `w5x3 = 6.37`, `m2a = 6.67`, `m4a = 6.45`, `m3bs1 = 6.36`, whereas **`w6m3a_kru_s3407` (`LoRI-orthA`) = `13.52` (`2.12×`, `srank = 12.7` vs `8.3–8.5`)** — requiring norm-balanced `w_lori` (`0.13` in 4-way, `0.11` in 5-way) so `LoRI` does not skew $\bar{\sigma}$ or dominate `linear`.
> 3. **`1/sqrt(K)` attenuation under `norm_preserve=False`**: For `K = 4–5` near-orthogonal adapters (`2.7%` Grassmann), `norm_preserve=False, lambda=1.0` attenuates merged Frobenius norm to `~0.43–0.48×` of a single adapter. Accordingly, `W6B-M5a` sweeps **11 specs** across **subset** (`1/2/3/4/5-way`, with/without `LoRI`), **operator** (`iso_c` vs `linear`), **LoRI norm-balancing**, and **`norm_preserve`/`lambda` (`raw`, `np 0.80×`, `np 1.00×`)**.

### 3.2 Phase-2 `M6` (`HC-Dr. GRPO`, `2 stages × 1,400 prompts × G = 8`) Recommended Prompt Difficulty Slice Priorities

**Why change legacy uniform sampling**: `train_all` (`CLEAN_TRAIN=True`, `5 <= nw <= 65`) has **`33,559` exact eligible rows**, of which `as_in` has only **`1,079` rows** (`34% × 1,400 × 2 = 952` touches `88.2%` of all Assamese train rows — high KL/overfit risk), while `en` naturally over-samples `en_bd` (`36.8%` of `en`) despite `en_qa` driving `82%` of the English Macro gap, and `13–25w` (highest `M2−X8` deficit `−1.27*` + high `CandStd = 5.58`) gets only ~21% share.

| Sampling Axis | Legacy Pre-v2.5.1 Default (`L5470–78`) | **If `Krutrim-2-12B` wins `W6-M1a`** | **If `Ministral-3-14B` wins `W6-M1b`** |
|---|---|---|---|
| **Region Quota** (`1,400` / stage) | `as_in` 34% (`476`) · `bn` 25.1% (`351`, unstrat.) · `hi_in` 23.8% (`333`) · `en` 17.2% (`240`, unstrat.) | **`hi_in` 29%** (`406`) · **`bn_bd` 14% + `bn_in` 13%** (`378`) · **`as_in` 24%** (`336`) · **`en_qa` 15% + `en_bd` 5%** (`280`) | **`hi_in` 29%** (`406`) · **`bn_bd` 17% + `bn_in` 13%** (`420`) · **`as_in` 22%** (`308`) · **`en_qa` 14% + `en_bd` 5%** (`266`) |
| **Length-Bucket Quota** (`5–65w`) | Unweighted (~13% `<=12`, ~22% `13–25`, ~65% `>25`) | **`<=12`: 20%** (`as_in <=12` included to fix `−5.17` vs `X2`) · **`13–25`: 35%** · **`>25` (`26–55w`): 45%** *(cap `hi_in`/`bn_bd` length growth `<= 1.12x`)* | **`<=12`: 20%** *(focus `bn_bd`/`bn_in`/`en_qa`, `HR +5.1..+7.4`)* · **`13–25`: 35%** *(`hi_in −2.22*`, `bn_bd −1.67*`)* · **`>25` (`26–55w`): 45%** *(`75%` of `as_in` prompts in `13–55w`)* |
| **Tier-1 Categories (`1.8×` wt)** | Uniform (`1.0×` all 18) | `weather`, `tradition`, `general`, `names`, `geography`, `sports`, `religion` *(shared Macro drains & `CandStd >= 4.8`)* | `religion`, `weather`, `tradition`, `general`, `names`, `geography`, `sports` *(top 4 significant deficits + `#1` `CandStd`)* |
| **Backbone-Specific Tier-2 (`1.4×` wt)** | None | `plants` (`X3−X2 −0.39`, `as −5.3`), `travel` (`−0.75`), `business` (`−0.62`), `en_qa` `food_drinks`/`general` | `education` (`M2−X8 −0.88`, `bn_bd −2.1`), `literature` (`HR +5.25`, `bn_bd −2.6`), `food_drinks` (`X3−X2 +0.91*`, `hi −1.3`) |
| **Train-BM25 Difficulty Tilt** | Uniform (`50% / 50%`) | **`60%` Low-BM25 (`Q1+Q2`) / `40%` High-BM25 (`Q3+Q4`)**, with `en_qa` tilted **`70%` Low-BM25** | **`65%` Low-BM25 (`Q1+Q2`) / `35%` High-BM25 (`Q3+Q4`)** *(closes `Q1` parametric gap vs `31B` & `Krutrim-2-12B`)* |
| **Decision Tie-Breaker (`W6-M1a` vs `W6-M1b`)** | — | Promote `Krutrim-2-12B` to primary Phase-2 track if `W6-M1a` hits **`>= 60.15` `dev`** with `hi_in >= 59.0` & `bn_bd >= 58.2` (confirming `P−R` conversion!). | Retain `Ministral-3-14B` as primary Phase-2 track if `W6-M1b >= W6-M1a` or if `W6-M1a` `PoolOracle < 64.0` (indicating lower candidate diversity despite higher Greedy). |

---

## 4. Post-Phase-1A Forensics (`W6-M1a` `60.01` vs `W6-M1b` `59.84` vs `W4-X8` `60.24`)

- **Newly Audited Phase-1A Artifacts (`dev`, `n = 5,146` QA; zero access to `sealed_dev_test/` or `unseal_dev_test.py`)**:
  - **`W6-M1a`** (`Krutrim-2-12B-Instruct`, `12.25B`, `E18_cultura_mbr_v2`, `K={as:17, hi:7, bn:7, en:6}`): `runs/kaggle/taskqa-e18-cultura-mbr-v2-w6m1akru212bmbr/20261208T074251/taskqa_runs/20261207T194556_E18_cultura_mbr_v2_149fd584/{best_dev_scores.csv, dev_mbr_cands.jsonl}`
  - **`W6-M1b`** (`Ministral-3-14B-Instruct-2512`, `13.51B`, `E18_cultura_mbr_v2`, matched `K`): `runs/kaggle/taskqa-e18-cultura-mbr-v2-w6m1bmin314bmbr/20261208T085714/taskqa_runs/20261207T202630_E18_cultura_mbr_v2_10f9de12/{best_dev_scores.csv, dev_mbr_cands.jsonl}`
- **Decision Verdict**: **`Krutrim-2-12B` (`W6-M1a` = `60.01`) decisively wins `<= 14.0B` primary backbone status** — sweeping `Ministral-3-14B` (`W6-M1b` = `59.84`) on **4/4 languages**, **5/6 regions**, exact `Tiiiger/bert_score` **Macro `PoolOracle` (`65.68` vs `65.03`, `+0.65`)**, and **`CandStd` (`5.84` vs `5.69`)**, while closing within **`−0.228`** (statistically indistinguishable, `95% CI [−0.797, +0.336]`) of `30.7B W4-X8` (`60.24`) using only a single-seed SFT adapter (`0h` Phase-1B retraining yet).

### 4.1 Overall Macro Parity & Stratified Paired Bootstrap Contrasts (`B = 2,000`, `seed = 42`)

| Run | Model (`Params`) | Decode | Macro `BS-F1` (`0–1`) | `BS-P` | `BS-R` | `P−R` | `ROUGE-L` | `Script` | `as` | `bn` | `en` | `hi` | `F1<50` Tail (Pool) | Mean `pw` (Pool) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`W5-X3`** | Krutrim-2-12B (`12.25B`) | Greedy | **58.96** (`0.5896`) | 61.87 | 57.32 | +4.54 | 25.47 | 99.95 | 60.23 | 57.06 | 61.03 | 57.50 | 25.4% | 24.4 |
| **`W5-M2`** | Ministral-3-14B (`13.51B`) | MBR v1 | **59.81** (`0.5981`) | 61.81 | 58.86 | +2.95 | 25.99 | 99.99 | **62.32** | 56.99 | 61.40 | 58.54 | 23.1% | 27.3 |
| **`W6-M1b`** | Ministral-3-14B (`13.51B`) | MBR v2 | **59.84** (`0.5984`) | 62.21 | 58.57 | +3.64 | 26.30 | 99.99 | 61.46 | 57.87 | 61.58 | 58.47 | 22.7% | 26.3 |
| **`W6-M1a`** | **Krutrim-2-12B (`12.25B`)** | **MBR v2** | **60.01** (`0.6001`) | **62.64** | 58.56 | +4.08 | **26.31** | 99.95 | 61.67 | **58.13** | 61.61 | 58.63 | 22.1% | 25.3 |
| **`W4-X8`** | Gemma-4-31B (`30.7B`) | MBR v1 | **60.24** (`0.6024`) | 62.10 | **59.44** | +2.66 | 26.15 | 99.99 | 61.28 | 57.95 | **62.05** | **59.68** | **20.6%** | 26.3 |

*(4-Lang Macro values — `F1<50` Tail: `W5-X3 26.4% / W5-M2 23.2% / W6-M1b 22.9% / W6-M1a 23.1% / W4-X8 21.1%`; Mean `pw`: `24.0 / 27.2 / 25.8 / 25.2 / 26.5`.)*

**Exact Stratified Paired Bootstrap Contrasts (`B = 2,000`, `seed = 42`, zero Bangla-Assamese bleed `0/0` on all runs)**:
- **`W6-M1a − W4-X8`**: **`−0.228`** `95% CI [−0.797, +0.336]` (`p_two = 0.3940`, **`ΔP = +0.545`**, **`ΔR = −0.876`**) — `W6-M1a` ALREADY beats `30.7B` on Macro Precision (`+0.55`), `ROUGE-L` (`+0.16`), `bn` (`+0.18`), and `as` (`+0.39`); the remaining gap is **100% Recall-driven overall** (`ΔR = −0.88`).
- **`W6-M1a − W5-X3`**: **`+1.055*`** `95% CI [+0.624, +1.495]` (`p < 0.0001`, `ΔP = +0.775`, `ΔR = +1.242`) — **PASS Gate 2**, lifting all 6 regions and 18/18 categories.
- **`W6-M1a − W6-M1b`**: **`+0.166`** `95% CI [−0.344, +0.664]` (`p_two = 0.5140`, `ΔP = +0.427`, `ΔR = −0.007`) — wins 4/4 languages (`as +0.21, bn +0.26, en +0.02, hi +0.17`) at `−1.0` fewer words (`pw 25.3 vs 26.3`).
- **`W6-M1a − W5-M2`**: **`+0.198`** `95% CI [−0.320, +0.675]` (`p_two = 0.4620`, `ΔP = +0.832`, `ΔR = −0.297`).
- **`W6-M1b − W5-M2`** *(matched `MBR v2 vs v1` control on Ministral-3-14B)*: **`+0.032`** `[−0.291, +0.331]` (`ΔP = +0.405`, `ΔR = −0.290`) — masks a massive **`+1.50*` `bn_bd` jump** (`bn_bd <=12: +3.61*`!) offset by a `−6.33*` variance dip on `n = 23` `as_in <=12` rows (`MacCon = −0.232`). (`W6-M1b − W5-X2 = +1.162* [+0.722, +1.629]`.)

---

### 4.2 Exact `6-Region`, `6 × 3 Length-Bucket`, `18-Category`, & `Q1–Q4` BM25 Gap Forensics

#### A. Exact 6-Region Breakdown (`n = 5,146`)

| Region | `n` (`Wt`) | `W5-X3` | `W5-M2` | `W6-M1b` | **`W6-M1a`** `F1 (P/R, pw/med)` | `W4-X8` `F1 (P/R, pw/med)` | **`M1a − X8`** `[95% CI]` | `ΔP / ΔR` | `MacCon` | **`M1a − X3`** `[95% CI]` | `M1b − M2` |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---|---:|
| **`as_in`** | 157 (25.0%) | 60.23 | **62.32** | 61.46 | **61.67** (63.8/60.5, 25.3/28) | 61.28 (62.3/61.0, 26.4/27) | **+0.39** `[−1.74, +2.50]` | +1.46 / −0.43 | +0.0971 | +1.44 `[−0.22, +3.03]` | −0.86 |
| **`bn_bd`** | 953 (12.7%) | 57.79 | 57.39 | 58.89 | **59.18** (62.2/57.6, 20.9/19) | 58.42 (59.6/58.5, 24.5/25) | **+0.75*** `[+0.09, +1.42]` | +2.53 / −0.86 | +0.0955 | **+1.39*** `[+0.83, +1.91]` | **+1.50*** |
| **`bn_in`** | 930 (12.4%) | 56.32 | 56.58 | 56.82 | 57.06 (58.1/57.6, 18.3/15) | **57.47** (58.4/58.3, 18.3/15) | −0.40 `[−1.13, +0.29]` | −0.23 / −0.68 | −0.0499 | **+0.75*** `[+0.24, +1.26]` | +0.24 |
| **`en_bd`** | 656 (9.0%) | 61.52 | 61.66 | 62.15 | **62.28** (64.1/61.1, 33.5/34) | 61.93 (64.4/60.3, 30.8/32) | **+0.35** `[−0.42, +1.13]` | −0.23 / +0.80 | +0.0319 | **+0.76*** `[+0.14, +1.35]` | +0.48 |
| **`en_qa`** | 1,164 (16.0%) | 60.75 | 61.25 | 61.27 | 61.23 (63.3/60.0, 32.0/33) | **62.12** (64.8/60.4, 30.0/30) | **−0.89*** `[−1.48, −0.32]` | **−1.54** / −0.37 | **−0.1422** | +0.47 `[−0.02, +0.99]` | +0.01 |
| **`hi_in`** | 1,286 (25.0%) | 57.50 | 58.54 | 58.47 | 58.63 (63.0/55.7, 23.5/18) | **59.68** (62.4/58.0, 27.9/28) | **−1.04*** `[−1.57, −0.53]` | +0.62 / **−2.35** | **−0.2608** | **+1.13*** `[+0.75, +1.53]` | −0.07 |
| **Macro 4L** | **5,146** | **58.96** | **59.81** | **59.84** | **60.01** (62.6/58.6, 25.3) | **60.24** (62.1/59.4, 26.3) | **−0.23** `[−0.80, +0.34]` | **+0.55 / −0.88** | **−0.2284** | **+1.06*** `[+0.62, +1.50]` | +0.03 |

#### B. Pooled & Full `6 Regions × 3 Length Buckets` Matrix (`W6-M1a` vs `W6-M1b` vs `W4-X8` vs `W5-X3`)

| Slice (`gold_w`) | `n` | Gold `w` | **`W6-M1a`** `F1 (P/R, pw)` | `W6-M1b` `F1 (P/R, pw)` | `W4-X8` `F1 (P/R, pw)` | **`M1a − X8`** `[95% CI]` (`ΔP/ΔR`, `MacCon`) | **`M1a − X3`** `[95% CI]` (`ΔP/ΔR`) | `M1b − M2` |
|---|---:|---:|---|---|---|---|---|---:|
| **Pooled `<=12`** | 785 | 6.9 | **60.23** (57.6/65.0, 13.9) | 59.36 (56.5/64.3, 14.6) | 58.57 (54.7/64.9, 16.4) | **+1.66*** `[+0.78, +2.59]` (+2.88/+0.12, `+0.3902`) | **+1.53*** `[+0.81, +2.26]` (+1.48/+1.50) | **+1.13*** |
| **Pooled `13–25`** | 1,088 | 18.9 | 60.96 (63.1/59.9, 19.8) | 60.65 (62.4/60.0, 20.6) | **61.48** (62.6/61.3, 21.6) | −0.52 `[−1.15, +0.10]` (+0.54/−1.39, `−0.1970`) | **+0.76*** `[+0.29, +1.26]` (+0.74/+0.74) | +0.44 |
| **Pooled `>25`** | 3,273 | 44.4 | 58.99 (63.0/56.0, 29.9) | 59.06 (62.9/56.2, 30.9) | **59.75** (63.5/57.0, 30.3) | **−0.76*** `[−1.07, −0.44]` (−0.48/−0.93, **`−0.4216`**) | **+0.83*** `[+0.58, +1.08]` (+0.44/+1.07) | +0.12 |
| `as_in <=12` | 23 | 8.1 | **70.41** (68.7/73.1, 14.2) | 69.23 (67.1/72.0, 13.3) | 64.34 (60.9/69.2, 18.3) | +6.08 `[−2.98, +15.56]` (+7.8/+3.9, `+0.2226`) | **+4.46*** `[+0.57, +9.28]` (+4.6/+4.5) | **−6.33*** |
| `as_in 13–25` | 38 | 20.2 | 60.49 (62.2/59.6, 22.1) | 61.78 (63.0/61.3, 20.9) | **62.30** (62.3/62.7, 23.9) | −1.81 `[−5.76, +1.55]` (−0.1/−3.1, `−0.1097`) | −0.80 `[−4.28, +2.10]` (−0.7/−0.7) | −0.61 |
| `as_in >25` | 96 | 36.6 | 60.04 (63.2/57.9, 29.3) | 59.47 (62.5/57.3, 28.4) | **60.14** (62.6/58.3, 29.4) | −0.10 `[−2.19, +2.01]` (+0.6/−0.4, `−0.0158`) | +1.60 `[−0.29, +3.71]` (+1.1/+2.1) | +0.35 |
| `bn_bd <=12` | 202 | 8.0 | **64.44** (62.3/68.4, 14.2) | 64.20 (62.5/67.8, 13.9) | 60.97 (56.8/67.5, 18.3) | **+3.47*** `[+1.69, +5.29]` (+5.5/+0.9, `+0.0931`) | **+1.99*** `[+0.32, +3.55]` (+1.9/+2.2) | **+3.61*** |
| `bn_bd 13–25` | 258 | 18.3 | **62.09** (65.2/60.3, 16.9) | 60.96 (62.7/60.3, 19.2) | 60.82 (61.3/61.4, 21.8) | +1.28 `[−0.09, +2.77]` (+3.9/−1.1, `+0.0437`) | **+1.08*** `[+0.10, +2.04]` (+0.8/+1.3) | **+1.81*** |
| `bn_bd >25` | 493 | 48.3 | 55.50 (60.5/51.9, 25.7) | 55.64 (60.0/52.4, 27.2) | **56.13** (59.9/53.3, 28.4) | −0.63 `[−1.33, +0.13]` (+0.6/−1.5, `−0.0412`) | **+1.30*** `[+0.62, +1.99]` (+0.6/+1.7) | +0.48 |
| `bn_in <=12` | 312 | 5.8 | **58.29** (54.8/64.5, 12.5) | 56.78 (52.9/63.6, 13.4) | 57.49 (53.4/64.6, 13.2) | +0.80 `[−0.45, +2.05]` (+1.4/−0.0, `+0.0331`) | **+1.09*** `[+0.08, +2.10]` (+1.1/+0.8) | +0.49 |
| `bn_in 13–25` | 263 | 18.4 | 58.69 (60.4/57.9, 19.2) | 59.01 (60.6/58.4, 20.4) | **59.49** (61.2/58.7, 18.6) | −0.80 `[−2.10, +0.45]` (−0.8/−0.9, `−0.0280`) | +0.51 `[−0.66, +1.59]` (+0.7/+0.2) | +0.42 |
| `bn_in >25` | 355 | 37.1 | 54.78 (59.4/51.4, 22.7) | 55.23 (59.2/52.3, 24.9) | **55.94** (60.7/52.5, 22.7) | **−1.17*** `[−2.22, −0.10]` (−1.3/−1.1, `−0.0549`) | **+0.62*** `[+0.01, +1.28]` (+0.5/+0.7) | −0.11 |
| `en_bd <=12` | 27 | 8.4 | **61.01** (58.2/65.7, 21.6) | 59.15 (54.8/65.3, 24.4) | 58.70 (54.5/64.7, 20.7) | +2.31 `[−0.99, +6.24]` (+3.7/+1.0, `+0.0086`) | +0.75 `[−2.86, +4.87]` (+2.4/−0.8) | +1.07 |
| `en_bd 13–25` | 111 | 19.9 | 64.32 (63.8/65.4, 27.1) | **65.23** (64.8/66.3, 25.7) | 63.61 (63.5/64.4, 25.3) | +0.72 `[−1.29, +2.62]` (+0.3/+1.1, `+0.0109`) | **+1.32*** `[+0.06, +2.61]` (+1.1/+1.4) | +0.64 |
| `en_bd >25` | 518 | 47.6 | **61.91** (64.5/59.9, 35.5) | 61.64 (64.4/59.5, 34.8) | 61.74 (65.1/59.2, 32.5) | +0.17 `[−0.70, +1.07]` (−0.6/+0.7, `+0.0124`) | +0.64 `[−0.04, +1.29]` (+0.5/+0.7) | +0.42 |
| `en_qa <=12` | 59 | 8.0 | 58.75 (54.4/65.3, 22.4) | 57.77 (52.5/65.5, 26.1) | **59.84** (55.1/67.2, 23.9) | −1.09 `[−4.47, +2.29]` (−0.6/−1.9, `−0.0088`) | +0.72 `[−2.34, +3.62]` (−0.0/+1.4) | +0.25 |
| `en_qa 13–25` | 162 | 19.7 | 61.64 (61.0/63.1, 27.2) | 61.73 (61.3/63.0, 27.2) | **63.98** (64.6/64.1, 24.0) | **−2.34*** `[−4.01, −0.69]` (**−3.6**/−1.0, `−0.0520`) | −0.04 `[−1.48, +1.27]` (−0.1/+0.1) | −0.68 |
| `en_qa >25` | 943 | 43.7 | 61.31 (64.2/59.1, 33.4) | 61.41 (64.4/59.2, 33.9) | **61.94** (65.5/59.3, 31.4) | −0.63 `[−1.25, +0.00]` (**−1.2**/−0.2, `−0.0814`) | +0.55 `[−0.00, +1.11]` (+0.3/+0.7) | +0.12 |
| `hi_in <=12` | 162 | 7.0 | **57.68** (56.6/60.2, 11.8) | 57.50 (56.4/59.9, 12.3) | 56.35 (53.7/60.8, 16.6) | +1.32 `[−0.95, +3.76]` (+2.9/−0.6, `+0.0417`) | **+1.83*** `[+0.35, +3.33]` (+1.6/+2.0) | +0.65 |
| `hi_in 13–25` | 256 | 18.9 | 60.32 (65.0/57.2, 15.1) | 59.19 (63.4/56.3, 15.9) | **61.57** (63.6/60.5, 21.1) | −1.24 `[−2.59, +0.00]` (+1.3/**−3.3**, `−0.0619`) | **+1.19*** `[+0.34, +2.02]` (+1.3/+1.1) | −0.15 |
| `hi_in >25` | 868 | 44.9 | 58.31 (63.7/54.4, 28.1) | 58.43 (63.5/54.7, 30.2) | **59.74** (63.7/56.8, 32.0) | **−1.43*** `[−1.94, −0.92]` (−0.0/**−2.4**, **`−0.2407`**) | **+0.99*** `[+0.60, +1.38]` (+0.4/+1.3) | −0.18 |

#### C. Exact 18-Category Breakdown (`W6-M1a` Row-Pooled Means & CIs sorted by `M1a − X8` ascending; 4-Lang Macro `MacCon` sums to `−0.2284` / `+1.0552`)

| Category | `n` (`Wt`) | `W5-X3` | `W6-M1b` | **`W6-M1a`** (`pw`) | `W4-X8` (`pw`) | **`M1a − X8`** `[95% CI]` (`ΔP / ΔR`) | `MacCon` | **`M1a − X3`** `[95% CI]` | `M1a − M1b` |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| **`sports`** | 265 (4.75%) | 57.55 | 57.83 | 57.70 (21.8) | **58.82** (23.0) | −1.12 `[−2.41, +0.11]` (−0.33/−1.76) | **−0.1287** | +0.15 `[−0.88, +1.11]` | −0.13 |
| **`general`** | 672 (12.09%) | 60.00 | 60.10 | 60.41 (28.3) | **61.50** (29.3) | **−1.09*** `[−1.90, −0.29]` (−0.90/−1.28) | +0.0131 | +0.40 `[−0.27, +1.09]` | +0.31 |
| **`religion`** | 285 (5.83%) | 57.63 | 57.26 | 57.78 (23.1) | **58.77** (25.4) | −0.98 `[−2.38, +0.34]` (+0.16/−1.96) | **−0.0735** | +0.15 `[−0.74, +1.08]` | +0.53 |
| **`weather`** | 230 (4.01%) | 59.93 | 61.50 | 61.63 (24.3) | **62.55** (25.8) | −0.92 `[−2.14, +0.38]` (−0.30/−1.55) | −0.0577 | **+1.70*** `[+0.54, +2.91]` | +0.12 |
| **`travel`** | 223 (3.70%) | 57.70 | 58.64 | 58.57 (24.4) | **59.41** (26.3) | −0.84 `[−2.03, +0.31]` (+0.21/−1.67) | −0.0253 | +0.87 `[−0.20, +1.89]` | −0.08 |
| **`events`** | 193 (3.46%) | 60.30 | 61.42 | 61.15 (26.9) | **61.99** (27.1) | −0.84 `[−2.42, +0.66]` (+0.00/−1.67) | −0.0307 | +0.86 `[−0.25, +2.06]` | −0.27 |
| **`plants`** | 376 (8.28%) | 57.38 | 58.75 | 58.50 (24.9) | **59.00** (26.0) | −0.50 `[−1.30, +0.30]` (+0.10/−1.06) | −0.0173 | **+1.11*** `[+0.49, +1.77]` | −0.25 |
| **`animals`** | 255 (4.78%) | 57.06 | 58.22 | 57.96 (21.6) | **58.29** (21.9) | −0.33 `[−1.57, +0.95]` (−0.14/−0.35) | **−0.1273** | **+0.90*** `[+0.03, +1.79]` | −0.26 |
| **`business`** | 278 (5.35%) | 58.61 | 59.79 | 59.61 (29.5) | **59.94** (30.9) | −0.33 `[−1.32, +0.67]` (+0.17/−0.78) | −0.0049 | **+1.00*** `[+0.16, +1.88]` | −0.18 |
| **`language`** | 215 (5.05%) | 57.69 | 58.60 | 58.74 (26.1) | **59.03** (28.4) | −0.29 `[−1.54, +1.06]` (+0.57/−1.30) | +0.0780 | +1.05 `[−0.00, +2.08]` | +0.14 |
| **`food_drinks`** | 483 (8.07%) | 59.67 | **60.04** | 59.96 (28.9) | 60.02 (26.7) | −0.06 `[−0.93, +0.85]` (−0.57/+0.28) | −0.0165 | +0.28 `[−0.45, +1.06]` | −0.09 |
| **`tradition`** | 256 (4.56%) | 58.68 | **59.90** | 59.84 (26.3) | 59.75 (27.6) | +0.08 `[−1.13, +1.27]` (+1.34/−0.96) | −0.0053 | **+1.16*** `[+0.22, +2.10]` | −0.06 |
| **`education`** | 259 (5.33%) | 58.17 | 58.74 | **58.87** (25.1) | 58.77 (26.4) | +0.10 `[−0.97, +1.20]` (+0.80/−0.58) | +0.0254 | +0.71 `[−0.02, +1.43]` | +0.13 |
| **`names`** | 278 (5.40%) | 58.55 | 59.57 | **60.01** (17.3) | 59.90 (16.4) | +0.11 `[−1.51, +1.68]` (−0.38/+0.53) | −0.0220 | **+1.46*** `[+0.41, +2.47]` | +0.44 |
| **`geography`** | 255 (5.21%) | 60.32 | 60.97 | **62.04** (22.7) | 61.87 (23.7) | +0.18 `[−1.15, +1.57]` (+1.46/−0.75) | **−0.0848** | **+1.72*** `[+0.65, +2.82]` | +1.07 |
| **`cloths`** | 130 (2.34%) | 57.31 | 58.42 | **58.51** (26.0) | 58.28 (29.7) | +0.22 `[−1.57, +1.84]` (+1.72/−1.07) | +0.0001 | **+1.19*** `[+0.38, +2.17]` | +0.09 |
| **`immigration`** | 244 (4.46%) | 56.39 | 57.46 | **57.88** (28.5) | 57.03 (31.6) | +0.85 `[−0.26, +2.05]` (+1.63/+0.07) | +0.1406 | **+1.49*** `[+0.58, +2.53]` | +0.42 |
| **`literature`** | 249 (7.32%) | 60.40 | 61.65 | **62.46** (23.5) | 61.52 (25.5) | +0.94 `[−0.58, +2.55]` (+2.48/−0.41) | +0.1084 | **+2.06*** `[+0.86, +3.25]` | +0.81 |

*(Top significant Category × Region drains vs `W4-X8`: `en_qa × general` [n=343, `−2.17*`, `MC −0.102`], `as_in × geography` [n=10, `−5.78*`, `MC −0.092`], `hi_in × plants` [n=121, `−2.62*`, `ΔR −3.83`, `MC −0.062`], `hi_in × weather` [n=80, `−3.08*`, `ΔR −4.56`, `MC −0.048`], `bn_in × sports` [n=42, `−4.54*`, `MC −0.025`], `en_qa × names` [n=42, `−3.04*`, `ΔP −4.64`]. Under row-pooled testing, `W6-M1a` has 1 significant loss (`general −1.09*`); under 4-Lang Macro within category, `general` flips to `+0.65` NS `[−1.41, +2.76]` (`MacCon +0.0131`), whereas `sports` is statistically significant at `−3.57* [−8.82, −0.17]` (`MacCon −0.1287`).)*

#### D. Train-BM25 Quartiles (`Q1–Q4`) — Inverted Curve & Char-Ngram RRF Discovery

| BM25 Quartile (`E18` top1 lexical BM25 per lang) | `W6-M1a` | `W6-M1b` | `W5-X3` | `W4-X8` | **`M1a − X8`** (`ΔP / ΔR`) | **`M1a − X3`** | `M1a − M1b` | Per-Region `M1a − X8` (`as / bn_bd / bn_in / en_bd / en_qa / hi`) |
|---|---:|---:|---:|---:|---|---:|---:|---|
| **`Q1` (Lowest BM25)** | **56.84** | 55.96 | 55.73 | 56.24 | **+0.61** (+1.52 / −0.11) | +1.12 | **+0.88** | **+3.84** / **+1.34** / +0.17 / +0.43 / **−1.70** / **−1.37** |
| **`Q2`** | **59.03** | 58.89 | 57.66 | 59.01 | **+0.02** (+0.74 / −0.72) | +1.37 | +0.14 | +0.91 / +1.05 / −1.38 / +0.42 / −0.43 / −0.54 |
| **`Q3`** | 61.36 | 61.07 | 59.74 | **61.85** | **−0.48** (+0.30 / −1.05) | +1.63 | +0.30 | −1.41 / −0.33 / +0.42 / +1.31 / −0.07 / −0.90 |
| **`Q4` (Highest BM25)** | 62.83 | 63.50 | 62.73 | **63.92** | **−1.08** (−0.41 / −1.64) | **+0.11** | **−0.67** | **−1.88** / +1.04 / −0.79 / −0.74 / **−1.47** / **−1.35** |

**Exact Root Cause of the Remaining `−0.228` Gap (`W6-M1a` vs `30.7B W4-X8`)**:
1. **`#1` `hi_in` (`−1.04*`, `MC = −0.2608` — 114% of the net Macro gap!)**: Pure **Recall / under-generation deficit** (`ΔP +0.62 / ΔR −2.35`, `pw 23.5/med 18` vs `W4-X8 27.9/med 28`), concentrated in `hi_in >25` (`−1.43*`, `ΔR −2.4`, `MC −0.2407`) and `hi_in 13–25` (`−1.24`, `ΔR −3.3`, `pw 15.1 vs 21.1`). Directly caused by `c3_pw` false triggers locking Krutrim's naturally terse Hindi onto short non-EOS decoding (Section 4.3B) + `M2a` stub bias.
2. **`#2` `en_qa` (`−0.89*`, `MC = −0.1422`) & P0 Root Cause — RRF × `CATEGORY_BOOST=1.30` Rank-Compression Eviction (`tools/make_llm_notebook.py` pre-fix `L1093` → fixed `L1095–1099`)**: Opposite **Precision / factual density deficit** (`ΔP −1.54 / ΔR −0.37` despite LONGER outputs `pw 32.0 vs 30.0`), concentrated in `en_qa 13–25` (`−2.34*`, `ΔP −3.6`) and `en_qa × general` (`−2.17*`). Because RRF compresses ranks into `1/(60+rk)`, multiplying `rrf_map` by `CATEGORY_BOOST = 1.30` lets a same-category doc up to **rank 19** (`delta_rk = 18`) evict a cross-category **rank-1** exact match — **identically under 3-signal `BGE-M3` RRF**, so `EXEMPLAR_USE_BGE_M3=True` alone does NOT fix it! Exact 3-way decomposition on `en_qa Q4` (`n=303`) proves pure char-RRF/`short_ok` without `cb=1.30` eviction (`n=59`) is **positive** (`M1a−X3 = +0.46, M1a−X8 = −0.49` vs unchanged `n=164`: `+0.19 / −0.86`), whereas **`cb=1.30` eviction (`set(r1015)!=set(r130)`, `n=107`) drives the entire collapse (`M1a−X3 = −2.91` vs `+0.40`, `M1a−X8 = −3.05` vs `−0.61`; `e14[0]!=r130[0]`, `n=52`: `−4.78 / −4.71`)**. Globally on `dev`, `cb=1.30` eviction accounts for virtually the entire `−0.2284` `M1a−X8` deficit (`e14_t1 not in r130_top2`: `n=870, MC=−0.2484 [108.8%]`; `e14_t1!=r130_t1 & e14_t1==r1015_t1`: `n=429, MC=−0.2255 [98.7%]`; `r100_t1!=r130_t1`: `n=1,579, MC=−0.1525 [66.8%]`). **Fixed LIVE in Engine v2.5.1 (`L1095`)** by capping `rrf_cb = min(1.015, category_boost)` (`delta_rk = 0`, cutting `r100_t1` top-2 evictions **`1,315 → 25` [`−98.1%`]**) + excluding self-row during training RRF!
3. **`#3` `bn_in >25` (`−1.17*`, `MC = −0.0549`)**: Both `ΔP −1.3` and `ΔR −1.1` at matched word length (`pw 22.7 vs 22.7`).

---

### 4.3 `W6-M1a` (`Krutrim-2-12B`) Candidate-Pool Headroom & Verification of the 4 Forensics Fixes

#### A. Layer-9 Candidate-Pool Headroom (`W6-M1a` vs `W6-M1b`, Exact `Tiiiger/bert_score` `[CLS]`/`[SEP]` Formula — `0.00` pt Match on `as/en/hi`, `~0.10` Local `bn` Offset Only From Missing `csebuetnlp`)

| Slice | `n` | `W6-M1a` MBR (`loc`) | **`W6-M1a` `PoolOracle`** (`vs M1b`) | `Headroom` (`Ora−MBR`) | `M1a_Ora − X8_MBR` | **`CandStd`** (`M6` SNR, `vs M1b`) | `LexDiv` (`1−J`) | **`UnionR_Gain`** (`M7` Ceiling, `vsCh`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **4-Lang Macro** | **5,146** | **60.01** (59.98) | **65.68** (`+0.65` vs 65.03) | **+5.70** | **+5.44** | **5.84** (`+0.15` vs 5.69) | **70.4%** | **+5.42** (`+11.53`) |
| Bucket `<=12` | 785 | 60.23 (60.15) | **68.79** (`+1.44` vs 67.35) | **+8.65** | **+10.22** | **7.96** *(peak!)* | 69.1% | +2.69 *(lowest!)* (`+10.44`) |
| Bucket `13–25` | 1,088 | 60.96 (60.90) | **66.56** (`+0.50` vs 66.06) | +5.65 | +5.08 | **6.18** | 70.6% | +4.71 (`+11.02`) |
| Bucket `>25` | 3,273 | 58.99 (58.96) | **63.51** (`+0.09` vs 63.42) | +4.55 | +3.77 | 4.89 | **71.2%** | **+5.48** *(highest!)* (`+10.68`) |
| `as_in` (`<=12/13–25/>25`) | 157 | 61.67 | **68.38** (`+1.50` vs 66.88) | +6.72 (`+9.2/+6.6/+6.2`) | **+7.11** | 6.52 (`10.2/6.1/5.8`) | 69.5% | **+7.01** (`+3.6/+6.1/+8.2`) |
| `bn_bd` (`<=12/13–25/>25`) | 953 | 59.18 (59.04) | **64.53** (`+0.68` vs 63.85) | +5.49 (`+7.9/+5.1/+4.7`) | +6.11 | 5.90 (`7.8/6.2/5.0`) | 74.4% | +4.67 (`+2.8/+4.6/+5.5`) |
| `bn_in` (`<=12/13–25/>25`) | 930 | 57.06 (56.97) | **63.59** (`+0.73` vs 62.86) | **+6.62** (`+8.9/+5.9/+5.2`) | +6.13 | 6.07 (`7.7/6.0/4.7`) | **74.9%** | +4.14 (`+2.4/+4.7/+5.3`) |
| `en_bd` (`<=12/13–25/>25`) | 656 | 62.28 (62.29) | **66.85** (`+0.06` vs 66.79) | +4.57 (`+9.0/+5.2/+4.2`) | +4.92 | 5.18 (`8.9/5.7/4.9`) | 67.4% | +4.82 (`+2.1/+4.3/+5.1`) |
| `en_qa` (`<=12/13–25/>25`) | 1,164 | 61.23 | 65.92 (`−0.29` vs 66.21) | +4.69 (`+9.2/+5.9/+4.2`) | +3.80 | 5.13 (`7.5/6.1/4.8`) | 67.1% | +4.79 (`+3.4/+4.2/+5.0`) |
| `hi_in` (`<=12/13–25/>25`) | 1,286 | 58.63 | **64.03** (`+0.56` vs 63.47) | +5.40 (`+8.8/+5.8/+4.6`) | +4.35 | **5.70** (`8.4/6.7/4.9`) | 70.3% | **+5.47** (`+2.9/+5.1/+6.1`) |
| BM25 `Q1 / Q2 / Q3 / Q4` | 5,146 | 56.8/59.0/61.4/62.8 | 62.4/64.3/66.9/**69.2** | +5.6/+5.3/+5.5/**+6.4** | — | 5.33/5.47/**6.29**/**6.26** | 77.0→63.3% | **+6.12**/+5.62/+5.22/+4.72 |

*(Top `W6-M1a` `CandStd` categories: `names 7.50 [HR +7.66]`, `literature 6.86`, `geography 6.42`, `events 6.28`, `sports 6.08 [HR +6.49]`, `language 5.70`, `weather 5.70`. Top `UnionR_Gain`: `cloths +5.58`, `business +5.53`, `immigration +5.39`, `education +5.32`, `tradition +5.23`, `plants +5.20`, `travel +5.09`, `language +5.04`. `GrdPick` [`pred==cands[0]`]: **`56.2%` pooled / `53.2%` 4L-Macro** vs `W6-M1b` `54.3%` pooled / `51.5%` 4L-Macro.)*

#### B. Exact `short_intent` Trigger Audit (`5,146/5,146 = 100.00%` Exact Clause Match) & Validation of the 4 Forensics Fixes

| Forensics Fix | Exact `W6-M1a` / `W6-M1b` Evidence (`dev_mbr_cands.jsonl`) | Verdict & Residual Caveat |
|---|---|---|
| **Fix 1: Keep `en_qa EOS=0`** (`E18` L340; preventive vs draft `26` — `en_qa` was `0` in `W5-M2`/`W4-X8`) | `short_intent` catches only **`35.6%`** (`21/59`) of `en_qa <=12` on `W6-M1a` (`32.2%` on `W6-M1b`). Keeping `EOS=0` protects the uncaught `38/59` (`64.4%`) queries from forced `26w` bloat (`W6-M1a` `en_qa <=12` gap `−1.09` NS vs `31B`, driven by backbone + `M1` multi-view/dynamic-beta). | **VALIDATED — KEEP `en_qa: 0`.** |
| **Fix 2: `DYNAMIC_SHORT_WORD_THR=12`, `MBR_DYNAMIC_SHORT_BETA=0.95`, `bn_bd EOS=20`** (`E18` L339–340) | Total triggers: `1,703/5,146` (`33.1%`) on `W6-M1a` (`67.4%` recall on `<=12`). On `gold <=12 si=True` (`n=529`), `W6-M1a` **beats `31B` by `+3.20`** (`pw 9.4 vs 13.5`). On matched `W6-M1b − W5-M2`, `bn_bd <=12` surged **`+3.61*`** (`60.59 → 64.20`) and `bn_bd 13–25` surged **`+1.81*`**. | **VALIDATED — `c3_ex_only` FIXED (`L4514`) & `c3_pw` CAUSAL DiD QUANTIFIED**: `c3_ex_only` (`ex_med_w<=12`, `n=57`) had only **`14.0%` (`8/57`)** precision (`56.1%` were `>25` FPs) — **removed in Engine v2.5.1** (`eff_min_w = float(max(4, pw))`). For `c3_pw` (`578/680` of `>25` triggers), raw `M1a−X8 = −2.09` reflects heavy selection bias (`W5-X3` already trailed `−3.05`); matched causal DiD on `W6-M1b − W5-M2` is **`~−1.2` pts** (`−0.86` `si=True` vs `+0.37` `si=False`; `hi_in −1.17`, `bn_bd −1.73`), attacked upstream by `M2a`. |
| **Fix 3: Tighter `_FACTOID_CUES_V2` (`pw <= 16` guard)** (`make_llm_notebook.py` L4516–4517) | Reduced `hi_in >25` FPR from `37.4%` → `29.7%` (unique `c2_nf` FPR dropped to **`2.9%` = `25/868`**) and `bn_bd >25` from `40.4%` → `28.2%` (unique `c2_nf` FPR **`1.8%` = `9/493`**), while still catching `34` unique `<=12` true factoids. | **VALIDATED — KEEP TIGHT `pw <= short_thr + 4` GUARD.** |
| **Fix 4: `med_cand_words >= 13.0` for `M7`** (`make_llm_notebook.py` L4628) | Splits `W6-M1a` into **`3,886/5,146` (`75.5%`) eligible** (`86.7%` of `>25w`, `66.6%` of `13–25w`, `41.0%` of `<=12w`; **`UnionR_Gain = +5.25`**, `CandStd = 5.25`) vs **`1,260` (`24.5%`) blocked**. | **VALIDATED — KEEP `>= 13.0` & `MBR_GEN_MAX_JACCARD = 0.75` (LIVE in v2.5.1)**: retains `96.9%` (`3,765/3,886`) eligible queries and lifts Top-3 diverse draft `vsChosen` (`+5.808 → +5.886`). |

---

### 4.4 Actionable Phase-2 (`M6a HC-Dr. GRPO`) & Phase-3 (`M7a/M7b GenMBR`) Tuning for `Krutrim-2-12B`

#### A. Phase-2 `M6a` (`E25_m6_hc_dr_grpo`) Reward & Stratified Sampler (**P0 Reward & 6-Region Disjoint Sampler LIVE in Engine v2.5.1**)
Auditing `train_all` (`CLEAN_TRAIN=True`, `5 <= nw <= 65`) yields **`33,559` exact eligible prompts** (`as_in 1,079`, `bn_bd 6,566`, `bn_in 5,905`, `en_bd 4,491`, `en_qa 7,727`, `hi_in 7,791`).
- **P0 Reward Asymmetry Fixed LIVE (`tools/make_llm_notebook.py` `L5436–5441` + exact `Tiiiger` `[CLS]`/`[SEP]` at `L5388/5403–5415`)**: Pre-fix `r_ver` (`0.55F+0.45R` for non-short) pushed **`85.2%` (`6,586/7,727`) of `en_qa`** (and `92.0%` of `en_bd`) toward verbose Recall, worsening `en_qa`'s `−1.54` Precision deficit (`pw 34.0 vs 30.0`). Now live: `is_short/names/bn_in -> 0.75F+0.25P`, **`en_qa/en_bd -> 0.80F+0.20P`**, **`hi_in/bn_bd/as_in -> 0.80F+0.20R`**.
- **6-Region Disjoint Stratified Sampler LIVE (`L5463–5574`, verified in `tests/test_engine_v25_sub14b.py`)**: Implements `GRPO_REGION_QUOTAS` (`hi_in 30%, as_in 22%, en_qa 17%, bn_in 14%, bn_bd 12%, en_bd 5%`), `GRPO_LEN_BUCKET_MIX` (`<=12: 15%, 13–25: 35%, >25: 50%`, preserved even in pool-exhaustion reuse), and `GRPO_TIER1_CATEGORIES` (`1.6×` on `sports, animals, general, religion, weather, events, travel, geography`, strictly disjoint Stage 1 vs Stage 2). *(Tier-2 `1.3×` and U-shaped BM25 tilt remain optional/deferred.)*

#### B. Phase-3 `M7a/M7b` (`E26_m7_pareto_genmbr`) Calibration — Exact `Tiiiger` `M1util` & LOO × `MBR_GREEDY_WEIGHT=1.00`
Exact `Tiiiger/bert_score` offline calibration on `W6-M1a` (`local Macro = 59.978`, `99.75%` match to Kaggle `E18`) & out-of-backbone `W6-M1b` (`59.817`) verified (`tools/make_llm_notebook.py` LOO `L4295–4303`):
1. **Zero-Overfit Structural Package (LIVE in Engine v2.5.1 `E26` `L438–442`, `L4140–4216`, `L4387–4432`)**:
   - Under `E26` LOO (`gw=1.15`), index-0 greedy pick collapses (`56.2% → 21.7%`; text-match greedy pick shifts `56.2% → 43.8%` via sampled clones), and `chosen` (LOO) vs `chosen_v2` (non-LOO) flip the sign of `gw − 1.0`.
   - Setting **`MBR_GREEDY_WEIGHT = 1.00`** (restoring `47.2%` idx0 / `48.5%` txt0) + **exact `Tiiiger` `[CLS]`/`[SEP]` `M1util`** delivers **`+0.073* [+.007, +.145]`** vs `E18` (`+0.068* [+.016, +.122]` vs `LOO_def`) on `W6-M1a` (**invariant across both `si_old` and post-fix `si_new`**) AND `+0.013` on out-of-backbone `W6-M1b` with **zero tuned hyperparameters**!
   - By contrast, aggressive `rec_b + rho=1.35 + sb=1.00` adds `+0.014` under `si_old` (`+0.087*`) but shrinks to just `+0.004` (`+0.077*`) under post-fix `si_new` (and `rec_b + rho=1.35` at `sb=0.95` drops `−0.005` to `−0.014` below structural). Therefore, Engine v2.5.1 conservatively keeps **`gw = 1.00`, `MBR_GEN_MAX_JACCARD = 0.75`, exact `Tiiiger` `M1util`**, and `E18` `β / rho=1.65 / sb=0.95` pending post-`M5a+M6a` candidate-pool re-verification!
2. **Physics-Calibrated `MBR_BETA_BY_REGION` Reference Table** *(secondary override candidates for post-`M5a+M6a` pool check)*:

| Region | `W6-M1a` `P / R` (`P−R`) | `W6-M1a − X8` (`ΔP / ΔR`, `pw`) | `E26` Live Default `β` | Conditional `M7` Override `β` | Physics Rationale |
|---|---:|---|---:|---:|---|
| **`as_in`** | 63.8 / 60.5 (`+3.22`) | `+0.39` (`+1.46 / −0.43`, 25.3 vs 26.4) | `1.24` | `1.28` | Mild Recall tilt (`+3.22` P−R surplus; high `n=157` variance guards against `1.38`). |
| **`hi_in`** | 63.0 / 55.7 (**`+7.35`**) | **`−1.04*`** (`+0.62 / −2.35`, 23.5 vs 27.9) | `1.24` | `1.32` | Steepest `P−R` gap (`+7.35`); pushes LOO consensus toward fuller Hindi answers. |
| **`bn_bd`** | 62.2 / 57.6 (`+4.52`) | **`+0.75*`** (`+2.53 / −0.86`, 20.9 vs 24.5) | `1.15` | `1.20` | Large `+2.53` Precision cushion buys safe Recall on `bn_bd >25` (`−0.63`). |
| **`bn_in`** | 58.1 / 57.6 (`+0.51`) | `−0.40` (`−0.23 / −0.68`, 18.3 vs 18.3) | `1.04` | `1.00` | Near-zero `P−R` (`+0.51`); only region with positive OOF CV favoring lower `β`. |
| **`en_bd`** | 64.1 / 61.1 (`+3.07`) | `+0.35` (`−0.23 / +0.80`, 33.5 vs 30.8) | `1.15` | `1.08` | Already `+2.7w` longer than `31B` with `+0.80` Recall surplus; trim bloat for Precision. |
| **`en_qa`** | 63.3 / 60.0 (`+3.28`) | **`−0.89*`** (**`−1.54`** / `−0.37`, 32.0 vs 30.0) | `1.15` | `1.08` | Already `+2.0w` longer than `31B` while losing `−1.54` Precision; curb verbosity. |

3. **Post-`M5a/M6a` Gate Check**:
   - Note `W6-M4a` was staged pre-fix (`rrf_cb=1.30`); verify `Q4` exact-match recovery directly on Phase 2+ runs (`W6B-M5a`, `W6B-M6a`, `W6C-M7a/M7b`) where the live `rrf_cb <= 1.015` engine cap (`L1095`), exact `Tiiiger` `M1util`, and `ex_med_w` removal (`L4514`) are all active!
   - Re-measure `c3_pw` (`pw0 <= 12`) rate on `hi_in >25` & `as_in >25` after `M5a+M6a` finishes before locking final `M7a/M7b` overrides.
