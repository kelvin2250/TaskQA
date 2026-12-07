# Literature Note 01: MultiNativQA & NativQA Framework Forensics

> **Verification Provenance**: Retrieved and verified in full text via `literature-search-arxiv`, `literature-search-openalex`, and `huggingface-papers` skills.
> - **Hasan et al. (ACL 2025 Findings)** `[Full-text verified]`: *NativQA: Multilingual Culturally-Aligned Natural Query for LLMs*, `arXiv:2407.09823v3` / `https://aclanthology.org/2025.findings-acl.770/` / `https://arxiv.org/abs/2407.09823`
> - **Alam et al. (2025)** `[Full-text verified]`: *NativQA Framework: Enabling LLMs and VLMs with Native, Local, and Everyday Knowledge*, `arXiv:2504.05995v3` / `https://arxiv.org/abs/2504.05995`

---

## 1. How Gold Answers Were Collected & Curated (Critical for `BS-R` and `BS-P`)

Understanding the exact data-generating process of **MultiNativQA** (`QCRI/MultiNativQA`, which directly supplies BLP-2027 Task 2 `train` = 37,301, `dev` = 5,146, and `dev_test` = 10,392) explains why standard instruction-tuned chat LLMs lose massive BERTScore Precision (`BS-P`) when verbose and lose massive BERTScore Recall (`BS-R`) when overly terse:

1. **Seed Query Collection (QC, Section 3.1 & 4.1)**:
   - Native speakers residing in or native to **Dhaka (`bn_bd`, `en_bd`), Kolkata (`bn_in`), Assam (`as_in`), Delhi (`hi_in`), and Doha (`en_qa`)** wrote 10–50 natural search-engine-style queries per topic across 18 everyday topics (`animals`, `business`, `cloths`, `education`, `events`, `food_drinks`, `general`, `geography`, `immigration`, `language`, `literature`, `names`, `plants`, `religion`, `sports`, `tradition`, `travel`, `weather`).
   - Seed queries were expanded $10\times$ with GPT-4 (`Table 20` of `2407.09823v3`) and exact-deduplicated (`889` seed queries for `bn_bd`, `900` for `bn_in`, `900` for `as_in`, `1,184` for `hi_in`, `1,339` for `en_bd`, `3,414` for `en_qa`).
2. **Search-Engine "People Also Ask" Extraction (QAC, Section 3.2)**:
   - Using Google Search with explicit **city/country locale + language flags** over $N_{\text{iter}} \in [3, 7]$ BFS hops, the pipeline scraped Google's **"People Also Ask" (PAA)** boxes: `(question Q, featured-snippet answer A, attribution URL L)`.
   - Raw yield across 7 languages was `154,725` QA pairs (`21,009` raw for Assamese, `27,066` raw for Bangla, `16,328` raw for Hindi, `43,365` raw for English).
   - **Why Assamese dropped from 21,009 raw to 1,833 final (`1,131` train / `157` dev / `545` test)**: Google PAA frequently returned Hindi or English snippets for Assamese queries; `fastText` + human filtering removed non-Assamese responses (Section 4.5).
3. **Domain Reliability Check (DRC) & Human Answer Editing (QAA, Section 4.2 & Appendix C.5, H)**:
   - 3 native annotators per language vetted `3,181` web domains, keeping `2,080` (`65.38%`) credible domains (`.gov`, news, encyclopedias, official portals).
   - Annotators filtered out opinion-seeking or false-presupposition questions (e.g., *"What is the national language of India?"* or *"Who is the chief minister of India?"* were explicitly marked **Bad** in `Table 8` because India has official languages under the Eighth Schedule and state-wise Chief Ministers!).
   - **Minimal Editing Law (`Table 24`, Appendix H)**: Annotators were strictly restricted to copying/completing from the **single attributed source webpage** and removing trailing `(...)` or irrelevant clauses (`Appendix C.5`: *"The answer should be to the point and concise... Any unnecessary parts should be removed"*).
   - **Normalized Levenshtein Edit Distance between raw Google PAA snippet and final gold answer (`Table 24`)**:
     - Overall dataset average: **0.17** (83% verbatim Google PAA featured snippet!).
     - Per-region (`Train` / `Dev` / `Test` -> `Average`):
       - `as_in` (Assam): `0.136 / 0.096 / 0.165` -> **0.132** (nearly pure PAA featured snippet!)
       - `en_qa` (Doha): `0.149 / 0.053 / 0.043` -> **0.082**
       - `en_bd` (Dhaka): `0.114 / 0.160 / 0.001` -> **0.092**
       - `bn_bd` (Dhaka): `0.191 / 0.307 / 0.005` -> **0.168**
       - `bn_in` (Kolkata): `0.265 / 0.366 / 0.166` -> **0.266**
       - `hi_in` (Delhi): `0.362 / 0.186 / 0.460` -> **0.336** (highest human editing on Hindi — explaining why Hindi has wider variance `p10=3` to `p90=55` words and lowest mT5 baseline `0.4699`!).

### Actionable Consequence for SFT, Prompting & Decoding
Gold answers are **1–3 sentence encyclopedic Google Featured Snippets** (`avg = 34.6–36.4` words in `Table 18`; `train` medians in `runs/eda/eda_report.md`: `hi_in=23w`, `bn_in=24w`, `as_in=28w`, `bn_bd=29w`, `en_qa=37w`, `en_bd=39w`):
- They **re-anchor the subject entity and core answer in sentence 1** (boosting `BS-R` token coverage), give specific local names/numbers/institutions in sentence 2, and stop cleanly at ~25–45 words without chatty intros, bullet lists, or closing summaries (protecting `BS-P`).

---

## 2. Benchmark LLM Performance & Reported Failure Modes in Hasan et al. (2025)

1. **Important Scorer Note**: In the original ACL 2025 Findings paper (`Table 25`), Hasan et al. used `ai4bharat/indic-bert` (v1) for Assamese/Hindi and `sagorsarker/bangla-bert-base` for `bn_in`, whereas **BLP-2027 Task 2 Official Scorer (`scorer/bertscore.py`)** standardizes on **Layer 9** of:
   - `bn` (both `bd` and `in`): `csebuetnlp/banglabert` + `csebuetnlp` normalizer
   - `en` (both `bd` and `qa`): `bert-base-uncased`
   - `hi` and `as`: `ai4bharat/IndicBERTv2-MLM-only`
   *(Therefore raw BERTScore magnitudes in `Table 2` of `2407.09823v3` are not on the same numeric scale as BLP-2027 EvalAI `0.5130–0.5634`, though relative model rankings hold.)*
2. **Closed vs. Open Model Rankings (`Table 2` & `Table 4` GPT-4o-Judge 1–10)**:
   - **Gemini 1.5 Flash** (`5.90/10` judge avg) slightly beat **GPT-4o** (`5.80/10`) overall and decisively beat GPT-4o on `Bangla-BD` (`5.32 vs 5.08`), `Bangla-IN` (`6.03 vs 5.71`), `Hindi` (`7.22 vs 6.87`), and `English-BD`/`QA`, while GPT-4o led on `Assamese` (`4.82 vs 4.17`).
   - Open 7B–8B models lagged badly zero-shot: `Llama-3.1-8B-Instruct` (`4.35/10`; Assamese `2.71`, Bangla-BD `3.11`, Bangla-IN `3.63`, Hindi `5.28`) and `Mistral-7B-v0.1` (`3.28/10`; Bangla-BD `1.53`, Assamese `2.31`).
3. **Why Naive LoRA SFT Degraded `bn_in` and `hi` in `Table 3` of Hasan et al. (2025)!**
   - Hasan et al. fine-tuned `Llama-3.1-8B-Instruct` (`r=64, alpha=16`, 1 epoch, FP16, `max_seq_len=512`) with **20 random English instruction templates** ending in *"Make your answer very concise and to the point. Return only the answer..."* (`Appendix E.3`, line 650).
   - **Result (`Table 3`)**: Assamese BERTScore F1 rose (`0.550 -> 0.565`, BLEU `0.020 -> 0.130`), **but Hindi F1 DROPPED (`0.606 -> 0.521`) and Bangla-IN F1 DROPPED (`0.451 -> 0.421`)!**
   - **Root Cause**:
     1. Over-terse instruction suffix (*"very concise"*) collapsed generation length below the 24–36 word PAA snippet distribution (`Appendix K`, line 792 explicitly notes length mismatch between short model outputs and multi-sentence references!).
     2. Random instruction templates without **explicit `(lang, region, category)` conditioning** caused cross-regional interference (`bn_bd` bleeding into `bn_in`, generic answers in `hi_in`).
4. **Three Explicit Error Modes Highlighted by Human Annotators (`Section 6`, line 291 & `Figures 11–12`)**:
   - **(i) Region-specific Proper Noun Failures**: Returning pan-Indian or Bangladeshi entities when Kolkata (`bn_in`) or Assam (`as_in`) or Doha (`en_qa`) entities were required.
   - **(ii) Temporal / Current Institution Drift**: Failing on contemporary regulations, fees, office names, or recent schedules (`immigration`, `business`, `events`, `education`).
   - **(iii) Numerical & Procedural Vagueness**: Giving vague qualitative prose instead of specific numbers, measurements, or official portal names (`Metrash2`, `Hukoomi`, `NID`, `Aadhaar`).
5. **Topic Skew Across Languages (`Appendix G`, line 680)**:
   - **Assamese (`as_in`)**: `literature` is the #1 category (**14.6%** of Assamese data — e.g., Assamese poets, *Buranjis*, Sahitya Akademi winners, Srimanta Sankardev, Lakshminath Bezbaroa!).
   - **English-BD (`en_bd`)**: `religion` (10.7%) & local Bangladesh norms.
   - **English-QA (`en_qa`)**: `general` (26.5%) & `food_drinks` / `immigration`.
   - **Hindi (`hi_in`)**: `travel` (8.1%) & `plants` (8.1%).

---

## 3. Zero-Leakage Audit of QCRI Sibling Datasets (`AGENTS.md` Gate 1 & Gate 2)

We audited all 16 public Hugging Face repositories under `QCRI/` (`hf_ds_qcri.json`) against `MultiNativQA`:

| Dataset ID | Modality & Languages | Audit Finding | Sprint Verdict |
| :--- | :--- | :--- | :--- |
| `QCRI/MultiNativQA` (`test` split) | Text QA (`bn`, `en`, `as`, `hi`, `ar`, `ne`, `tr`) | **IDENTICAL** to BLP-2027 `dev_test` (`10,392` rows across `bn`, `en`, `as`, `hi`). | **STRICTLY FORBIDDEN** |
| `QCRI/SpokenNativQA` | ASR-transcribed QA (`en_qa=2,322`, `ar=988`) | **CONTAINS `english_qa` `test` (`dev_test`) QUESTIONS!** (`num_examples=2,322` matches `en_qa` `dev_test` exactly). | **STRICTLY FORBIDDEN (LEAKAGE TRAP)** |
| `QCRI/MMCQA-SemEval27` (`OASIS`, `arXiv:2510.06371`) | VQA (`image + question -> 1-3 word answer`, includes `india_as=4,530`, `bangladesh_bn=9,715`, `india_hi=9,880` train) | Separate SemEval-2027 VQA dataset, **but** questions depend on an unseen image (*"What dish is shown?"*) and answers are **1–3 words**, which severely corrupts 35-word SFT length calibration if mixed directly. | **DO NOT MIX INTO SFT** |
| `QCRI/MultiNativQA` (`train` split = `37,301` in `external/blp27_task2/data/train/`) | Text QA (`bn`, `en`, `as`, `hi`) | Official in-domain training set. | **PRIMARY SFT & EXEMPLAR CORPUS** |
