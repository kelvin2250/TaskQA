# Literature Note 03: Multilingual Data Mixing (`mix_v7` Hypothesis) & Low-Resource Cross-Lingual Transfer

> **Verification Provenance**: Retrieved and verified in full text via `literature-search-arxiv`, `literature-search-openalex`, and `huggingface-papers` skills.
> - **Chung et al. (ICLR 2023)** `[Full-text verified]`: *UniMax: Fairer and More Effective Language Sampling for Large-Scale Multilingual Pretraining*, `arXiv:2304.09151v1` (`https://arxiv.org/abs/2304.09151`)
> - **Xue et al. (NAACL 2021)** `[Full-text verified]`: *mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer*, `arXiv:2010.11934v3` (`https://arxiv.org/abs/2010.11934`)
> - **Shaham et al. (ACL 2024 Findings)** `[Full-text verified]`: *Multilingual Instruction Tuning With Just a Pinch of Multilinguality*, `arXiv:2401.01854v4` (`https://arxiv.org/abs/2401.01854`)
> - **Üstün et al. (ACL 2024)** `[Full-text verified]`: *Aya Model: An Instruction Finetuned Open-Access Multilingual Language Model*, `arXiv:2402.07827v1` (`https://arxiv.org/abs/2402.07827`)
> - **Myung et al. (NeurIPS 2024)** `[Full-text verified]`: *BLEnD: A Benchmark for LLMs on Everyday Knowledge in Diverse Cultures and Languages*, `arXiv:2406.09948v2` (`https://arxiv.org/abs/2406.09948`)
> - **Arora et al. (2024/2025)** `[Full-text verified]`: *CaLMQA: Exploring Culturally Specific Long-Form Question Answering across 23 Languages*, `arXiv:2406.17761v3` (`https://arxiv.org/abs/2406.17761`)

---

## 1. Forensic Reverse-Engineering of Leaderboard Top 1: `Learners ((mix_v7))`

Compare the official EvalAI `2B All Languages (macro)` leaderboard metrics:
- **Organizer mT5-base (`2B`)**: `BS-F1 = 0.5130` (`BS-P = 0.5635`, `BS-R = 0.4802`, `R-1 = 0.2302`, `METEOR = 0.1372`)
  - Per-language mT5 `2B` (`external/blp27_task2/README.md`): `bn = 0.5086`, `en = 0.5465`, **`as = 0.5272`** (`+2.53` pts higher than monolingual `2A-as = 0.5019`!), **`hi = 0.4699`** (`BS-P = 0.4939`, `BS-R = 0.4597`).
- **Rank 2 (`LinguaMind AI`)**: `BS-F1 = 0.5355` (`BS-P = 0.5701`, `BS-R = 0.5159`) — `P - R` gap is still `+5.42` pts.
- **Rank 1 (`Learners ((mix_v7))`)**: **`BS-F1 = 0.5634`** (`BS-P = 0.5867`, **`BS-R = 0.5534`**, `R-1 = 0.2876`, `R-L = 0.2338`, `METEOR = 0.2039`, `BLEU = 0.0474`) — `P - R` gap narrowed to `+3.33` pts via a **`+3.75` pt surge in `BS-R`** while *also* lifting `BS-P` by `+1.66` pts!

Why does a carefully engineered **multilingual data mixture (`mix_v7`)** simultaneously raise `BS-R` (+3.75 pts) and `BS-P` (+1.66 pts)? Literature reveals three compounding mechanisms:

---

## 2. Mechanism 1: Temperature Sampling vs. `UniMax` Epoch-Capped Balancing at 14B–32B Scale

### The Imbalance Problem in BLP-2027 `train` (`37,301` rows)
| Language / Region | `train` Rows | Natural Share ($p_l$) | `dev` Share | `dev_test` Share | Official `2B-All` Weight |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Bangla (`bn`)** (`bn_bd=7,018`, `bn_in=6,891`) | 13,909 | 37.29% | 36.59% | 35.29% (`bn_in` is **58.5%** of `bn`!) | **25.00%** |
| **English (`en`)** (`en_bd=4,761`, `en_qa=8,212`) | 12,973 | 34.78% | 35.37% | 33.05% (`en_qa` is **67.6%** of `en`!) | **25.00%** |
| **Hindi (`hi`)** (`hi_in=9,288`) | 9,288 | 24.90% | 24.99% | 26.41% | **25.00%** |
| **Assamese (`as`)** (`as_in=1,131`) | 1,131 | **3.03%** | 3.05% | 5.24% | **25.00%** |

1. **Temperature-Based Sampling (`mT5`, Xue et al., 2021; `UniMax`, Chung et al., 2023)**:
   $$q_l = \frac{p_l^{1/\tau}}{\sum_{l' \in \{bn, en, hi, as\}} p_{l'}^{1/\tau}}$$
   - At $\tau = 1.0$ (unweighted): `bn=37.3%, en=34.8%, hi=24.9%, as=3.0%` -> Assamese receives only 3% of gradient steps despite carrying **25%** of Macro BS-F1.
   - At $\tau = 2.0$ (XLM default): `bn=31.0%, en=30.0%, hi=25.4%, as=13.6%` (`as` effective multiplier $\approx 4.5\times$ relative to $\tau=1$).
   - At $\tau = 3.33$ (mT5/XLM-R default): `bn=28.3%, en=27.7%, hi=25.1%, as=18.9%` (`as` effective multiplier $\approx 6.2\times$).
2. **The 14B–32B Overfitting Cliff (`UniMax`, Chung et al., 2023, Section 5.1, lines 171–173)**:
   - Chung et al. prove that **overfitting from naive tail-language repetition emerges specifically at larger model scales (`13B+`)**, citing Hernandez et al. (2022) that repeating a small subset excessively degrades representations across *all* languages.
   - In `TaskQA`, running `NUM_EPOCHS=2` with `AS_UPSAMPLE=4` repeats the exact same `1,131` Assamese answers **8 times**! On a 27B–32B backbone, 8 identical passes memorize training targets and hurt `dev` generalization.
   - **Actionable `UniMax-2B` Schedule**:
     - Cap exact repeats of `train/as.jsonl` at **$N_{\max} = 3\text{–}4$ total passes** across the entire training run (e.g., if `NUM_EPOCHS=1` over `bn`/`en` + `1.35×` on `hi` + `3.5–4.0×` on `as`, total SFT examples $\approx 44,000$ instead of `81,000`: `bn=31.6%, en=29.5%, hi=28.5%, as=10.3%`, **cutting training wall-clock by 45%** on 96GB RTX PRO 6000 while keeping `as` strictly $\le 4$ passes!).
     - Even better: **Two-Stage Annealed Curriculum** — Stage 1 (1 epoch balanced across all 4 languages + cross-lingual auxiliary pairs) followed by Stage 2 (short cosine cooldown of 0.35 epoch at $0.2\times$ LR stratified uniformly across all 6 `(lang, region)` buckets: `as_in`, `bn_bd`, `bn_in`, `en_bd`, `en_qa`, `hi_in`).

---

## 3. Mechanism 2: Unlocking Latent Assam Knowledge via Cross-Lingual Alignment (`BLEnD` + `Qwen3`)

The single most important empirical discovery across our benchmark survey is in **`BLEnD` (`Myung et al., NeurIPS 2024`, `2406.09948v2`, Tables 10 vs. 11)**:
- On identical everyday cultural questions about **Assam (`AS`)**:
  - `Qwen1.5-32B` scores **`22.22%`** when asked in **Assamese (`as`)**, but **`47.69%`** (`2.15×` higher!) when asked in **English (`en`)**!
  - `Llama-3.1-70B` scores **`17.40%`** in **Assamese**, but **`51.26%`** (`2.95×` higher!) in **English**!
- **Why**: Pretrained 14B–32B LLMs store vast factual knowledge about Assam, Northeast India, pan-Indian laws/schemes, and Bengali/Assamese shared cultural concepts inside their **English, Hindi, and Bangla** latent spaces, **but fail to project those facts into fluent Assamese orthography (`ৰ`, `ৱ`)**.
- **How `Qwen3` (`2505.09388v1`, Section 4.3, line 306) & `Shaham et al.` (`2401.01854v4`) bridge this gap**:
  - `Qwen3` explicitly reports: *"To enhance the performance on tasks with low-resource languages, we particularly increase the proportion of translation tasks [during SFT]."*
  - Furthermore, inside `MultiNativQA` `train` itself:
    - `bn_in` (`6,891` Kolkata/India QAs) and `hi_in` (`9,288` Delhi/India QAs) share pan-Indian institutions, festivals, plants, sports, education, and laws with `as_in` (`1,131`).
    - `bn_bd` (`7,018`) and `en_bd` (`4,761`) share exact Dhaka/Bangladesh cultural facts across two languages.
  - **Synthetic In-Domain Cross-Lingual Augmentation (Zero External Leakage)**:
    Using our strongest staged 27B/32B model (offline on Kaggle GPU, or curated from `train` only!) to translate/adapt ~1,500 pan-Indian `hi_in`/`bn_in` `train` QA pairs (`plants`, `general`, `education`, `sports`, `business`, `weather`, `religion` — excluding city-specific Delhi/Kolkata questions!) into native Assamese (`as`, verified with `script_ok` + `\u09b0 -> \u09f0` guard) gives Assamese **unique, non-repeating PAA-style QA pairs**, bypassing UniMax's 4-epoch memorization ceiling cleanly!

---

## 4. Publicly Available Non-Leaking Cultural / Indic Datasets (Verified on HuggingFace)

| Dataset | License / Access | Relevant Subsets | Best Use in Sprint (`mix_v7+` & RAG) |
| :--- | :--- | :--- | :--- |
| **`wikimedia/wikipedia` (`20231101.{as,bn,hi,en}`)** | CC BY-SA / **Ungated** | `as`: **12,338** articles; `bn`: **143,069**; `hi`: **163,093**; `en`: regional subset | **#1 Gated Cultural RAG Corpus**: Lead paragraphs match MultiNativQA's 35-word encyclopedic Google PAA snippet style! Zero `dev_test` leakage. |
| **`CohereLabs/aya_dataset`** (`train` split) | Apache 2.0 / **Ungated** (`202,362` train rows) | Human-written native prompts/responses (`Bengali`, `Hindi`, `English`, etc.) | **Optional SFT Regularizer** ONLY if length-filtered to `15–60` words plain-text (raw chat responses can be too long and hurt `BS-P`). |
| **`shanearora/CaLMQA`** (`2406.17761`) | **Ungated** (`38,641` rows) | Culturally specific QA (includes `Hindi`, `English`, `Arabic`) | **Caution**: Long-form answers (`mean ~300–450` tokens in `Table 17`!) — **DO NOT mix raw long-form answers into 2B SFT** or `BS-P` will drop sharply! |
| **`ai4bharat/IndicQA` / `BanglaRQA` / `SANSKRITI` / `BLEnD`** | Gated (`401`) or legacy script (`501`) on HF | Extractive spans (1–4 words) or 4-way MCQs | **DO NOT MIX RAW EXTRACTIVE/MCQ ANSWERS INTO SFT** — 2-word spans destroy `BS-R` against 35-word references! |

> **Key Takeaway on `mix_v7`**: Mixing external *long-form* QA (`CaLMQA`, 400 tokens) crushes `BS-P`, while mixing external *extractive/VQA/MCQ* QA (`IndicQA`, `MMCQA`, 2 words) crushes `BS-R`! Therefore, a winning `mix` for BLP-2027 Subtask 2B **MUST preserve the 20–45 word encyclopedic PAA snippet distribution** — achieved by:
> 1. **UniMax region-and-language-balanced sampling** of `MultiNativQA` `train` (`37,301` rows), plus
> 2. **Length-matched (25–40 word) cross-lingual Assamese (`as`) + Hindi (`hi`) QA synthesis** translated/adapted strictly from `MultiNativQA` `train` (`hi_in`/`bn_in` pan-Indian & general topics) + **Wikipedia lead-sentence QA pairs** (`wikimedia/wikipedia` `20231101.as` `12,338` articles)!
