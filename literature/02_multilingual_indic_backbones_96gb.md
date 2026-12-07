# Literature Note 02: Multilingual & Indic LLM Backbones (14B–32B Class on 96GB BF16)

> **Verification Provenance**: All papers below were retrieved and verified via `literature-search-arxiv`, `literature-search-openalex`, and `huggingface-papers` skills.
> - **Gemma Team (2025)** `[Full-text verified]`: *Gemma 3 Technical Report*, `arXiv:2503.19786v1` (`https://arxiv.org/abs/2503.19786`)
> - **Qwen Team (2025)** `[Full-text verified]`: *Qwen3 Technical Report*, `arXiv:2505.09388v1` (`https://arxiv.org/abs/2505.09388`)
> - **Qwen Team (2024)** `[Full-text verified]`: *Qwen2.5 Technical Report*, `arXiv:2412.15115v2` (`https://arxiv.org/abs/2412.15115`)
> - **Gemma Team (2024)** `[Full-text verified]`: *Gemma 2: Improving Open Language Models at a Practical Size*, `arXiv:2408.00118v3` (`https://arxiv.org/abs/2408.00118`)
> - **Dang et al. / Cohere For AI (2024)** `[Full-text verified]`: *Aya Expanse: Combining Research Breakthroughs for a New Multilingual Frontier*, `arXiv:2412.04261v1` (`https://arxiv.org/abs/2412.04261`)
> - **Nahin et al. incl. Firoj Alam (ACL 2025 Findings)** `[Full-text verified]`: *TituLLMs: A Family of Bangla LLMs with Comprehensive Benchmarking*, `arXiv:2502.11187v3` (`https://arxiv.org/abs/2502.11187`)
> - **Verma et al. / AI4Bharat (2024)** `[Full-text verified]`: *MILU: A Multi-task Indic Language Understanding Benchmark*, `arXiv:2411.02538v3` (`https://arxiv.org/abs/2411.02538`)
> - **Myung et al. (NeurIPS 2024)** `[Full-text verified]`: *BLEnD: A Benchmark for LLMs on Everyday Knowledge in Diverse Cultures and Languages*, `arXiv:2406.09948v2` (`https://arxiv.org/abs/2406.09948`)
> - **Maji et al. (2025)** `[Full-text verified]`: *SANSKRITI: A Comprehensive Benchmark for Evaluating Language Models' Knowledge of Indian Culture*, `arXiv:2506.15355v2` (`https://arxiv.org/abs/2506.15355`)
> - **Maji et al. (EMNLP 2025 Main)** `[Full-text verified]`: *DRISHTIKON: A Multimodal Multilingual Benchmark for Testing Language Models' Understanding on Indian Culture*, `arXiv:2509.19274v1` (`https://arxiv.org/abs/2509.19274`)

---

## 1. Cross-Paper Empirical Comparison of 14B–32B Backbones for `bn`, `en`, `as`, `hi`

| Model (Ungated HF Repo) | BF16 Weights VRAM | Vocab & Pretraining | `MILU` `bn` / `hi` / `en` (`2411.02538`) | Cultural / Regional Benchmarks (`2503.19786`, `2505.09388`, `2412.15115`) | Suitability for BLP-2027 2B (`RTX PRO 6000 96GB`) |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **`unsloth/gemma-3-27b-it`** (`27B`, 62L) | **54.0 GB** (`+KV 32K = 72.7 GB`) | **262k SentencePiece** (Gemini 2.0 vocab), 14T tokens, **140+ langs** w/ **UniMax** sampling + Gemini distillation | Upgrades `Gemma-2-27B` (+2.9 XQuAD Indic `77.8`, +2.6 Flores Indic `59.5`) | `Global-MMLU-Lite = 75.1` (`+6.5` over Gemma-2-27B), `INCLUDE = 68.94` (beats Qwen3-32B `67.87` & Qwen2.5-32B `64.35`), `ECLeKTic = 24.4` (`+42.7%` rel. local knowledge), Arena Elo `1338` | **TIER-1 CO-ANCHOR** (Best Indic/Bangla/Assamese script tokenizer + local cultural knowledge) |
| **`Qwen/Qwen3-32B`** (`32B`, 64L) | **61.0 GB** | 151,669 BBPE, **36T tokens**, **119 langs & dialects** (up from 29 in Qwen2.5!) | Beats Qwen2.5-32B across all multilingual suites | `MMMLU = 83.83`, `MGSM = 83.06`, `INCLUDE = 67.87` (`+3.52` over Qwen2.5-32B), matches/beats Qwen2.5-72B on 10/15 benchmarks | **TIER-1 CO-ANCHOR** (Strongest 32B dense reasoning + 119-lang expansion; **MUST set `enable_thinking=False`**) |
| **`Qwen/Qwen3-14B`** (`14B`, 40L) | **~28.5 GB** | 151,669 BBPE, **36T tokens**, **119 langs & dialects** | Matches Qwen2.5-32B at `<50%` VRAM | `MMMLU = 79.69`, `MGSM = 79.20`, `INCLUDE = 64.55` (beats Qwen2.5-32B `64.35` & Gemma-3-12B `63.34`!) | **TIER-1 FAST ITERATOR** (Runs on BOTH `4×L4` and `RTX PRO 6000` at 2.2× speed of 32B!) |
| **`unsloth/gemma-3-12b-it`** (`12B`, 48L) | **24.0 GB** | 262k SentencePiece, 12T tokens, 140+ langs w/ UniMax | `XQuAD Indic = 75.2`, `Flores Indic = 58.0` (beats Gemma-2-27B!) | `Global-MMLU-Lite = 69.5` (beats Gemma-2-27B `68.6`!), `INCLUDE = 63.34` (beats Qwen2.5-14B `60.26`) | **TIER-2 FAST L4x4/RTX CANDIDATE** |
| **`Qwen/Qwen2.5-32B-Instruct`** (`32B`, 64L) | **~61.5 GB** | 151,669 BBPE, 18T tokens, 29 core langs | Strong `hi`/`en`, weaker `as` zero-shot than Gemma | `Global-MMLU = 75.0`, `BLEnD = 27.88` (trails `Gemma-2-9B-IT = 28.31` in Qwen2.5's own Table 14!), `INCLUDE = 64.35` | **TIER-2 BASELINE** (Superseded by `Qwen3-32B` on same architecture & VRAM) |
| **`Qwen/Qwen2.5-14B-Instruct`** (`14B`, 48L) | **~28.5 GB** | 151,669 BBPE, 18T tokens, 29 core langs | Already in `stage_llm_kaggle.py` | `BLEnD = 26.99` (vs `Qwen2.5-7B = 23.66`, `+3.33` pts), `INCLUDE = 60.26` | **ALREADY IN PRESETS** (Immediate bridge from 7B while staging `Qwen3-32B`/`Gemma-3-27B`) |
| **`unsloth/gemma-2-27b-it`** (`27B`, 46L) | **~54.0 GB** | 256k SentencePiece, 13T tokens | **`bn = 59.82`**, **`hi = 61.25`**, **`en = 73.70`** (crushes Llama-3.1-70B-IT on `hi`/`en`!) | `Global-MMLU-Lite = 68.6`, `IndicGenBench = 62.1`; note soft-capping slows non-eager kernels | **TIER-2** (Cleanly superseded by `Gemma-3-27B-IT` which replaces soft-capping with QK-Norm) |
| **`CohereForAI/aya-expanse-32b`** (`32B`) | ~64 GB (**GATED 401**) | 256k vocab, **ONLY 23 languages (`hi`, `en`; NO `bn`, NO `as`!)** | `Aya-23-35B` on `MILU`: **`bn = 32.90%`** (near 25% random!), `hi = 43.53%` | `Aya-23` on `BLEnD` Assamese: **`as = 8.49%`** (vs Qwen1.5-32B `22.22%`); HF repo returns `401 Unauthorized` | **DO NOT USE / ELIMINATED** (Catastrophic on `bn` & `as` + gated license) |
| **Narrow Indic/Bangla 3B–7B LMs** (`OpenHathi-7B`, `Navarasa-2.0`, `sarvam-1`, `TituLLM-3B`) | 4–14 GB | Continual pretraining on monolingual/Indic corpora | `MILU`: `OpenHathi = 29.17%`, `sarvam-1 = 30.25%`, `Navarasa-2.0 = 38.64%`; `SANSKRITI`: `OpenHathi = 0.32` | `TituLLM-3B` (`2502.11187`) scores `0.25` on Bangla MMLU due to world-knowledge forgetting | **DO NOT USE FOR 2B** |

---

## 2. Three Critical Implementation & Orthographic Traps Discovered

### Trap A: `Qwen3` Default `<think>` Mode Truncates Answers at `MAX_NEW_TOKENS=192`
- **Source**: *Qwen3 Technical Report* (`2505.09388v1`, Section 4.3, lines 310–316).
- **Mechanism**: By default, `Qwen3-14B` and `Qwen3-32B` generate `<think>...</think>` reasoning traces before outputting the final answer. With `MAX_NEW_TOKENS=192`, the reasoning trace frequently consumes all 192 tokens without emitting `</think>`, leaving an empty or unclosed chain-of-thought that scores near `0.0` BERTScore!
- **Exact Fix**: Set **`CHAT_TEMPLATE_KWARGS={"enable_thinking": False}`** in `CFG` for all `Qwen3` experiments. Hugging Face's `Qwen3` `tokenizer_config.json` natively supports `enable_thinking=False` by appending an empty `<think>\n\n</think>\n\n` block to the generation prompt, yielding fast, pure Featured-Snippet generation.

### Trap B: `unsloth/gemma-3-27b-it` (`Gemma3ForConditionalGeneration`) Vision Tower & `token_type_ids`
- **Source**: *Gemma 3 Technical Report* (`2503.19786v1`, Section 2 & Table 4) + Hugging Face `model.safetensors.index.json` inspection.
- **Mechanism**: `unsloth/gemma-3-27b-it` (`12b-it`, `4b-it`) has `architectures: ["Gemma3ForConditionalGeneration"]` containing both `language_model.model.layers.*` (`27B` text model) and `vision_tower.vision_model.encoder.layers.*` (`417M` SigLIP vision encoder, which *also* has `q_proj`, `k_proj`, `v_proj` Linear layers!). Furthermore, `Gemma3ForConditionalGeneration.forward()` in `transformers>=4.50` requires `token_type_ids` when training, whereas unwrapping `model = model.language_model` (`Gemma3ForCausalLM`) removes the unused 417M vision tower, avoids attaching LoRA to dead vision weights, and accepts standard `(input_ids, attention_mask)`! Also ensure `BOS` token is present (`add_special_tokens=True` or explicit `[tok.bos_token_id]` prefix if `render_chat` doesn't emit `<bos>`).

### Trap C: Asymmetric Eastern Nagari Script Bleed (`bn` $\leftrightarrow$ `as`)
- **Empirical Verification on `external/blp27_task2/data/train/{as,bn}.jsonl`**:
  - In `train/as.jsonl` (`N=1,131`): Assamese *ra* `ৰ` (`U+09F0`) occurs **15,738** times vs Bengali *ra* `র` (`U+09B0`) **26** times (**99.84% `U+09F0`**). Meanwhile, `ব` (`U+09AC`, Assamese *ba*) occurs **5,244** times alongside `ৱ` (`U+09F1`, Assamese *wa*, **1,741** times).
  - In `train/bn.jsonl` (`N=13,909`): Bengali `র` (`U+09B0`) occurs **172,032** times vs `ৰ` (`U+09F0`) **32** times (**99.98% `U+09B0`**); `ব` (`U+09AC`) occurs **91,021** times vs `ৱ` (`U+09F1`) **4** times (**99.996% `U+09AC`**).
- **Current Gap in `tools/make_llm_notebook.py` (`clean_answer`, lines 559–565)**:
  - `clean_answer` currently repairs `bn` (`\u09f0 -> \u09b0`, `\u09f1 -> \u09ac`), **but does NOT repair leaked Bengali `\u09b0` (`র`) -> Assamese `\u09f0` (`ৰ`) when `lang == "as"`!**
  - Because a unified Subtask 2B model trains on **12.3× more Bangla than Assamese**, dominant-neighbor contamination leaks `\u09b0` (`র`) into Assamese outputs, fragmenting `ai4bharat/IndicBERTv2-MLM-only` subwords and hurting both `BS-P` and `BS-R` on `as` (`25%` of Macro score!).
  - **Exact Safe Rule**: For `lang == "as"`, apply `out = unicodedata.normalize("NFC", out).replace("\u09b0", "\u09f0")` (**NEVER** replace `\u09ac` `ব` in `as`, because `ব` is legitimate Assamese *ba*!).
