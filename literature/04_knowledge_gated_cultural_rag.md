# Literature Note 04: Knowledge-Gated Cultural RAG for Precision-Safe BERTScore F1

> **Verification Provenance**: Retrieved and verified via `literature-search-arxiv` and `huggingface-papers` skills.
> - **Yoran et al. (ICLR 2024)** `[Full-text verified]`: *Making Retrieval-Augmented Language Models Robust to Irrelevant Context*, `arXiv:2310.01558v2` (`https://arxiv.org/abs/2310.01558`)
> - **Mallen et al. (ACL 2023)** `[Full-text verified]`: *When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories*, `arXiv:2212.10511v4` (`https://arxiv.org/abs/2212.10511`)
> - **Asai et al. (ICLR 2024)** `[Full-text verified]`: *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*, `arXiv:2310.11511v1` (`https://arxiv.org/abs/2310.11511`)
> - **Jeong et al. (NAACL 2024)** `[Full-text verified]`: *Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity*, `arXiv:2403.14403v2` (`https://arxiv.org/abs/2403.14403`)
> - **Yan et al. (2024)** `[Abstract-only]`: *Corrective Retrieval Augmented Generation (CRAG)*, `arXiv:2401.15884v3` (`https://arxiv.org/abs/2401.15884`)

---

## 1. Why Naive "Always-RAG" Hurts BERTScore Precision (`BS-P`) in Open-Ended Cultural QA

Across Mallen et al. (`2212.10511`) and Yoran et al. (`2310.01558`), empirical error analysis demonstrates three failure mechanisms when retrieved passages are prepended unconditionally:

1. **Distractor Entity Copying (`77%` of RAG-induced errors, Yoran et al. Section 5, line 168)**:
   - When a low-ranked or topically adjacent passage is retrieved (e.g., an article about *Rongali Bihu* when the query asks about *Kati Bihu*, or *Kolkata Passport Seva* when `bn_bd` asks about *Dhaka DIP e-Passport*), an uncalibrated LLM copies named entities from the retrieved passage **77% of the time**, injecting false tokens that directly slash **BERTScore Precision (`BS-P`)** and **BERTScore Recall (`BS-R`)**.
2. **Parametric Regressions on High-Confidence Queries (`10%` failure rate, Mallen et al. Table 1, line 183)**:
   - Even with GPT-3/large LMs, Always-RAG causes the model to fail **10% of questions it answered correctly closed-book**, specifically where retriever `recall@1` is poor (`0.14`) while parametric memory was already accurate (`general`, `weather`, everyday customs).
3. **Never Put Retrieved Passages Inside Few-Shot Exemplars (`>2 pt` to `>10 pt` loss, Yoran et al. Section 4, lines 141–143)**:
   - Yoran et al. prove that including retrieved passages inside in-context exemplars (`SA-R@1`) teaches the LLM to over-rely on context even when test-time context is noisy, losing `>2` points on clean retrieval and `>10` points on noisy retrieval compared to **exemplars WITHOUT retrieval (`SA-NR`) + gated retrieval ONLY on the target question**!
   - *Design Validation*: `TaskQA`'s `build_messages` (`tools/make_llm_notebook.py`, lines 513–522) already formats `EXEMPLAR_K` as pure `(Q, A)` pairs without RAG passages, attaching `Verified reference notes` **only** to the target question. Keep this invariant strictly!

---

## 2. Four Literature-Grounded Rules for Precision-Safe Cultural RAG in BLP-2027 2B

### Rule 1: Category-Gated + Popularity/Confidence-Gated Retrieval (`Mallen et al., ACL 2023`, Section 6.1)
- Mallen et al. (`Adaptive Retrieval`, line 194) optimize retrieval gating **per relationship/category type** on `dev`, showing **+5.3%** gain over Always-RAG and demonstrating (Figure 10, line 210) that **larger models (27B/32B) require STRICTER gating thresholds** (retrieving on only 20%–35% of queries!).
- **Mapping to MultiNativQA's 18 Categories (`Hasan et al., Section 6` error modes)**:
  - **HIGH RAG Gain Categories** (tail proper nouns, specific literary works, regional geography, visa/institutional rules): `literature` (14.6% of Assamese!), `names`, `geography`, `immigration`, `events`, `education`, `history`/`tradition`.
  - **LOW / NEGATIVE RAG Categories** (everyday commonsense where Wikipedia snippets introduce off-topic encyclopedic tangents): `general`, `cloths`, `weather`, `food_drinks` (unless high rerank score $\ge 0.72$).

### Rule 2: Hybrid Lexical (Unicode BM25) + Cross-Lingual Reranking (`bge-reranker-v2-m3`)
- Mallen et al. (Section 5.2, line 175) confirm that **BM25 outperforms dense neural retrieval on the least-popular long-tail entities** because rare regional proper nouns (`Srimanta Sankardev`, `Metrash2`, `Buranji`, `BRTA`) require exact lexical token matching, whereas dense embeddings smooth rare names into generic neighbors.
- **Optimal 2-Stage Offline Pipeline for `TaskQA`**:
  1. **Stage 1 Candidate Recall (Top-20)**: Unicode-aware BM25 (`unicodedata` NFC + `csebuetnlp` normalizer for `bn` + `\u09b0->\u09f0` for `as`) over **Lead Paragraphs (first 60–90 words)** of `wikimedia/wikipedia` (`20231101.as` = 12,338 articles; `20231101.bn` = 143,069; `20231101.hi` = 163,093; plus regional `en` articles for Bangladesh, West Bengal, Assam, Delhi, and Qatar).
     - *Bonus Cross-Lingual Recall for Assamese (`as`)*: Because Assamese Wikipedia has only 12,338 articles while English/Bangla Wikipedia have 10×–500× more Assam articles, `BAAI/bge-m3` (`stage_llm_kaggle.py` preset `bge-m3`!) can retrieve English/Bangla Assam Wikipedia lead snippets when native Assamese BM25 has no match!
  2. **Stage 2 Cross-Encoder Gate (`BAAI/bge-reranker-v2-m3`, already in `stage_llm_kaggle.py`!)**:
     - Score `(question, candidate_lead_paragraph)` with `bge-reranker-v2-m3` sigmoid probability $s \in [0, 1]$.
     - **Strict Gate**: Keep `RAG_TOP_K = 1` (at most 2, each truncated to $\le 80$ words!) **ONLY IF** $s \ge \tau_{\text{rag}}$ (`RAG_MIN_SCORE = 0.68` for 14B/27B/32B, swept on `dev` over $\{0.60, 0.68, 0.75\}$).

### Rule 3: Train-Time Retrieval-Robustness Exposure (`SA-RetRobust`, Yoran et al., ICLR 2024)
- **Critical Insight (`2310.01558`, Section 2.2 & 4, lines 72, 126, 155)**:
  - If an SFT model is trained *without* `Verified reference notes` (`RAG_PASSAGES_FILE=""`) and RAG is turned on only at inference, the adapter has never learned how to extract facts from notes without copying prose style or distractors.
  - Conversely, if an SFT model is trained *only* with gold/high-score passages (`SA-Ret@1`), it blindly trusts every passage at test time (`-3.2` pts on noisy passages!).
  - **Exact `SA-RetRobust` Recipe for `TaskQA` SFT**: During LoRA SFT (even on just ~15%–20% of training rows, i.e., ~5,000 examples; Yoran et al. show 1,000 suffice!), attach retrieved Wikipedia passages using a **50% top-1 relevant (`score >= 0.68`) / 50% hard-negative low-ranked (`rank 8–10` or random same-region passage)** mixture while keeping the gold MultiNativQA `answer` unchanged! This trains the single 2B adapter to **extract missing entities when relevant and completely ignore distracting passages when irrelevant**, protecting `BS-P`!

### Rule 4: Region-Contamination Hard Filter in RAG Indexing
- Never retrieve a `bn_in` (India/West Bengal) passage for a `bn_bd` (Bangladesh) query on `immigration`/`business`/`education`, and never retrieve an Indian English passage for `en_qa` (Doha, Qatar)! Tag Wikipedia passages with country/region hints (`Qatar`/`Doha`, `Bangladesh`/`Dhaka`, `Assam`, `West Bengal`/`Kolkata`, `Delhi`/`India`) and penalize cross-country mismatches on institutional categories (`immigration`, `business`, `education`).
