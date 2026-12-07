# Evolving Research Findings — BLP-2027 Subtask 2B (`2B All Languages (macro)`)

## 1. Problem Formulation & Strategic Diagnosis
- **Target**: Beat EvalAI Public Top 1 `Learners ((mix_v7))` (`0.5634` Macro BS-F1; `BS-P=0.5867`, `BS-R=0.5534`) and push past **`0.5800+`** using **strictly one single multilingual model** across Bangla (`bn`), English (`en`), Assamese (`as`), and Hindi (`hi`).
- **Current Breakthrough**:
  - **`W2-C4-qwen3-14b-neftune-s1337` (`Qwen3-14B` `v2.1` NEFTune)**: **`57.60` (`0.5760`)** (`BS-P=59.37, BS-R=56.82`; `as=58.36, bn=55.47, en=60.54, hi=56.02` — **`+1.26` pts above EvalAI Top 1**, Bootstrap 95% CI vs `W1-B1` `[+1.10, +2.11]`, `57.70` un-skipped).
  - **`W2-C1-qwen3-14b-unimax` (`Qwen3-14B` `v2.0` base `s42`)**: **`57.26` (`0.5726`)** (`BS-P=59.82, BS-R=55.79`; `as=57.08, bn=55.40, en=60.72, hi=55.85` — **`0` fallbacks** on `dev` and `dev_test`, **staged in `submissions/best_checkpoint/`**).
  - **Pairwise Oracle `max(W2-C1, W2-C4)` on `dev`**: **`60.02`** (`+2.42` pts headroom for weight-space SLERP/QR-KnOTS merging + `CULTURA-MBR`!).

## 2. Verified Empirical Discoveries (`Wave 1 + Wave 2` Full Runs)
1. **In-Domain Regional BM25 Exemplars = `+3.71` Macro BS-F1 (`W1-E2 51.61 -> W1-E3 55.32`)**:
   - Adding 2-shot `(lang, region)` Unicode-BM25 exemplars lifted `BS-P` (`55.11 -> 58.30`) and `BS-R` (`49.36 -> 53.57`) simultaneously across all 4 languages (`as +4.46, hi +3.88, bn +3.50, en +3.02`).
2. **Assamese Upsampling + Clean-Train + `UniMax-2B` + `Qwen3-14B` = `+2.28` Further Gain (`55.32 -> 57.60`)**:
   - `AS_UPSAMPLE=4` (`W1-E4`: `55.68`) lifted `as` `+1.75` pts (`54.19 -> 55.94`).
   - Upgrading to `Qwen3-14B` (`enable_thinking=False`) + `CLEAN_TRAIN` + `UniMax-2B` + `slice_calibrated` + `AS_ORTHO_FIX` (`W2-C1`: `57.26`, `W2-C4`: `57.60`) eliminated the `hi_in` 1-word fragment collapse, jumping **`hi` by `+3.71` pts (`52.31 -> 56.02`)** and **`as` by `+2.48` pts (`55.88 -> 58.36`)** while running in 1 epoch (`~2.5h` vs `5.2h` on `W1-B1`).
3. **Why `Engine v2.2` Regressed (`W2-C2` `Qwen3-32B` = `55.21`) & Two Critical Engine Bugs Fixed in `Engine v2.3`**:
   - **Bug A (`generate_shard` boundary skip)**: Advancing `i += bsz` instead of `i += len(idx)` when `_row_max_new` broke at language boundaries left `33` `dev` / `67` `dev_test` items as `None -> NON_EMPTY_FALLBACK` in `W2-C4` (`-0.10` Macro F1) and `16/48` in `W3-smoke-rag` (`40.32`). Fixed in `v2.3` with `i += len(idx)` + `assert all(x is not None for x in outputs)`.
   - **Bug B (`v2.2` over-censorship)**: Raising `EXEMPLAR_MIN_BM25` from `5.0 -> 12.0`, censoring `ov_ratio >= 0.60` during training, shrinking `SLICE_BUDGET_GUIDE`, stripping `q_lit` on non-`?` queries, and cutting `SLICE_WEIGHTS` to `0.7x` starved topical exemplar grounding and Sentence-1 echo. Reverted cleanly to `v2.1` defaults in `Engine v2.3`.
   - **Bug C (`repetition_penalty=1.08` penalizing prompt tokens)**: Standard HF `repetition_penalty` penalizes question-stem and exemplar entity tokens! Replaced in `v2.3` with `PromptSafeRepetitionPenaltyLogitsProcessor(prompt_len=L, penalty=1.06)` + `MultiPeriodLoopStopperLogitsProcessor(prompt_len=L, max_period=36)`.
   - **Speedup D (`unwrap_and_fold_lora`)**: Folding `W0 += scale * (B @ A)` in `float32` back into native `nn.Linear` before inference/sampling accelerates generation by `~2.5x–3.0x`.

## 3. Experimental Trajectory (`runs/kaggle/results.csv`)
| Job ID | Model | Config / Engine | Mode | Macro BS-F1 | BS-P / BS-R | `as` / `bn` / `en` / `hi` | Notes |
|---|---|---|---|---:|---:|---|---|
| **`W2-C4-qwen3-14b-neftune-s1337`** | **Qwen3-14B** | `E13` (v2.1 NEFTune) | **full** | **`57.60`** | `59.37 / 56.82` | `58.36 / 55.47 / 60.54 / 56.02` | **+1.26 over EvalAI Top 1** (`33` boundary skips -> `57.70` clean) |
| **`W2-C1-qwen3-14b-unimax`** | **Qwen3-14B** | `E13` (v2.0 base) | **full** | **`57.26`** | `59.82 / 55.79` | `57.08 / 55.40 / 60.72 / 55.85` | **Anchor #2 (`best_checkpoint/`, `0` skips)** |
| `W1-B1-qwen14b-asup4` | Qwen2.5-14B | `E4_lora_as_up` (v1) | **full** | `56.00` | `58.86 / 54.43` | `55.88 / 54.70 / 61.10 / 52.31` | `en = 61.10` |
| `W1-E4-lora-asup4-qwen7b` | Qwen2.5-7B | `E4_lora_as_up` (v1) | **full** | `55.68` | `58.49 / 54.11` | `55.94 / 54.23 / 60.56 / 52.00` | `as` +1.75 over `E3` |
| `W1-E3-lora-bm25-qwen7b` | Qwen2.5-7B | `E3_lora_bm25_2s` (v1) | **full** | `55.32` | `58.30 / 53.57` | `54.19 / 54.28 / 60.56 / 52.25` | +3.71 from 2-shot BM25 |
| `W2-C2-qwen3-32b-unimax` | Qwen3-32B | `E13` (v2.2 `0.7x`) | **full** | `55.21` | `57.98 / 53.59` | `54.61 / 53.44 / 57.71 / 55.10` | `v2.2` censorship + `0.7x` mix regression |
| `W1-E1-lora-minimal-qwen7b` | Qwen2.5-7B | `E1_lora_minimal` (v1) | **full** | `51.66` | `54.60 / 49.85` | `49.67 / 50.39 / 57.40 / 49.20` | Initial Anchor #1 |
| `W1-E2-lora-geo-qwen7b` | Qwen2.5-7B | `E2_lora_geo` (v1) | **full** | `51.61` | `55.11 / 49.36` | `49.73 / 50.78 / 57.54 / 48.37` | `"concise"` hurt `hi` R |

## 4. Wave 3A / Wave 3B / Wave 4 Plan (`docs/exp_plan_w3_w4.md`)
- Full portfolio (`S1`–`S7`), Kill Criteria, and 6-account RTX PRO 6000 schedule documented in [docs/exp_plan_w3_w4.md](file:///d:/TaskQA/docs/exp_plan_w3_w4.md).
