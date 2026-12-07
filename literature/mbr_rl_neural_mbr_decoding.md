# Verified Literature Notes: Neural MBR Decoding (`CULTURA-MBR`), Truncation Sampling & Linear-Time Caching

> **Retrieval Provenance**: Retrieved and verified using the `literature-search-arxiv` skill (`scripts/search_arxiv.py`, `scripts/download_paper.py`) and `huggingface-papers` full-text Markdown API. Please review arXiv's API Terms of Use (`https://info.arxiv.org/help/api/index.html`) and verify individual paper licenses.

---

## 1. Follow the Wisdom of the Crowd: Effective Text Generation via Minimum Bayes Risk Decoding
- **Authors**: Mirac Suzgun, Luke Melas-Kyriazi, Dan Jurafsky (ACL Findings 2023)
- **URL**: https://arxiv.org/abs/2211.07634 | PDF: https://arxiv.org/pdf/2211.07634v1
- **Verification**: **[Full-text verified]**
- **Core Formulation & Findings**:
  - Formalizes **MBRD-BERTScore** ("crowd sampling" / soft semantic majority voting):
    $$\tilde{c}^* = \arg\max_{c_i \in \mathcal{C}} \sum_{y_j \in \mathcal{R}} \operatorname{BERTScore}(c_i, y_j)$$
  - Across summarization, data-to-text, translation, and StrategyQA, `MBRD-BERTScore` consistently matches or outperforms `MBRD-BLEURT` and beats greedy / nucleus / majority voting by **+3 to +7 ROUGE/BLEU points** (and +15 pts on longer multi-sentence generation).
  - **Candidate Pool Size Scaling (§6.1, Table 4)**: Monotonic gains from $|\mathcal{C}| = 1 \to 4 \to 8 \to 16 \to 32 \to 64$, with the **steepest Pareto knee at $K = 16$–$32$** (`R-L`: `29.8` @ 1 $\to$ `33.4` @ 8 $\to$ `34.8` @ 16 $\to$ `36.0` @ 32 $\to$ `36.5` @ 64).
  - **Temperature Calibration (§6.4–6.5, Tables 6 & 8)**:
    - Few-shot / uncalibrated models peak at **$\tau = 0.5$** (`[0.3, 0.7]` opportune range; $\tau \ge 0.9$ degrades consensus).
    - **Fine-tuned models** (already sharper on the task manifold) peak at **lower temperatures $\tau \in [0.3, 0.6]$** when $K \le 16$, unless protected by tail truncation (`epsilon_cutoff` / `min_p`).

---

## 2. Epsilon Sampling Rocks: Investigating Sampling Strategies for Minimum Bayes Risk Decoding
- **Authors**: Markus Freitag, Behrooz Ghorbani, Patrick Fernandes (EMNLP Findings 2023)
- **URL**: https://arxiv.org/abs/2305.09860 | PDF: https://arxiv.org/pdf/2305.09860v2
- **Verification**: **[Full-text PDF verified]**
- **Core Mechanism & Findings**:
  - **Why `top_p=0.90` and `top_k` hurt MBR (§4.1, Figs. 2–3)**: Under flat/uncertain next-token distributions (e.g., open-ended cultural explanations or low-resource Assamese `as`), `top_p=0.90` includes **hundreds of tail tokens with $p < 0.005$**, injecting hallucinated entities into the pseudo-reference pool $\mathcal{H}_{\text{model}}$. Conversely, `top_k` fails to prune bad tokens when the model is confident.
  - **Epsilon Sampling (Hewitt et al., 2022)**: Prunes all tokens with raw probability $P_{\text{model}}(y_t \mid x, y_{<t}) < \epsilon$:
    $$\tilde{P}(y \mid x, y_{<t}) \propto \begin{cases} P_{\text{model}}(y \mid x, y_{<t})^{1/\tau} & \text{if } P_{\text{model}}(y \mid x, y_{<t}) \ge \epsilon \\ 0 & \text{otherwise} \end{cases}$$
  - **Winning Setting Across All 4 Language Pairs (Table 1, $p=0.001$ significance)**: **`epsilon_cutoff = 0.02`, $\tau = 1.0$** beats beam search, ancestral, top-$k$, and nucleus (`p=0.9`) MBR on both neural metrics and expert human MQM. Appendix A shows **100% of major human-annotated hallucination spans** in nucleus/top-$k$ MBR contained at least one token with $P < 0.02$!
  - **Warning on $\tau \ge 2.0$ ("Reward Overfitting", §4.3)**: Very high temperatures ($\tau = 2.0$) artificially game neural utility "honey pots" while hurting true quality; stay in $\tau \in [0.6, 1.0]$.
  - **Critical Implementation Detail (§2.2, p. 3)**: **Do NOT deduplicate the pseudo-reference multiset** before averaging utility! Keeping duplicate draws weights high-probability hypotheses proportionally to their Monte Carlo sampling frequency $P_{\text{model}}(y \mid x)$ automatically (while deduplicating only the *encoder forward pass* saves compute with zero mathematical change!).

---

## 3. Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs
- **Authors**: Minh Nhat Nguyen, Andrew Baker, Clement Neo, Allen Roush, Andreas Kirsch, Ravid Shwartz-Ziv (ICLR 2025 Oral)
- **URL**: https://arxiv.org/abs/2407.01082 | PDF: https://arxiv.org/pdf/2407.01082v8
- **Verification**: **[Full-text verified]**
- **Core Mathematical Formulation**:
  - Let $p_{\max} = \max_{v \in \mathcal{V}} P(v \mid x_{1:t-1})$. Retain $\mathcal{V}_{\min} = \{v \in \mathcal{V} : P(v \mid x_{1:t-1}) \ge p_{\text{base}} \cdot p_{\max}\}$ with **$p_{\text{base}} \in [0.05, 0.10]$** (standalone — do **not** stack simultaneously with tight `top_p`, §3.4).
  - Improves over static $\epsilon$-sampling on multi-sentence LLM QA: when $p_{\max} = 0.95$ (deterministic entity/script token), threshold is $0.05 \times 0.95 = 0.0475$ (strictly blocking script/entity typos); when $p_{\max} = 0.18$ (valid phrasing branch), threshold relaxes to $0.009$ (preserving semantic recall diversity for MBR!).

---

## 4. Linear-Time Minimum Bayes Risk Decoding with Reference Aggregation
- **Authors**: Jannis Vamvas, Rico Sennrich (ACL 2024)
- **URL**: https://arxiv.org/abs/2402.04251 | PDF: https://arxiv.org/pdf/2402.04251v3
- **Verification**: **[Full-text PDF verified]**
- **Core Algorithmic Insight (Appendix C & D)**:
  - Utility estimation has two stages: **(1) Feature Extraction** and **(2) Pairwise Scoring**.
  - **Stage 1 Caching (Exact, Zero Approximation Error — Amrhein & Sennrich 2022; Appendix D)**: When $\mathcal{H} = \mathcal{R}$ of size $K$, feature extraction (Layer-9 BERT forward pass!) is **$O(K)$, NOT $O(K^2)$**! Notice `tools/make_llm_notebook.py` currently passes $K^2$ `(hyp, ref)` pairs into `scorer_fn(hyps, refs)`, doing **$2K^2$ BERT forward passes instead of $\le K$** ($34\times$ wasted compute at $K=17$!).
  - **Stage 2 Scoring**: Once Layer-9 token embeddings $\{V_a\}_{a=1}^K$ ($V_a \in \mathbb{R}^{L_a \times 768}$, L2-normalized) are cached in GPU RAM, exact $K \times K$ pairwise BERTScore (`torch.einsum('ald,bmd->ablm', pad_E, pad_E)`) takes **< 0.15 ms per question** on RTX PRO 6000 even for $K = 32$! And for $K \ge 64$, **Aggregate-to-Fine MBR** (pruning to top-$T=16$ via mean-pooledLayer-9 cosine similarity $\bar{v}_{\text{ref}} = \frac{1}{K}\sum_b \bar{v}_b$, then exact token-level BERTScore on $16 \times K$) preserves 100% of exact MBR gains in linear time.

---

## 5. Supporting Foundational MBR & Neural Metric References (`[Abstract-only]` + Cross-Checked Equations)
- **Freitag, Grangier, Tan, Liang (TACL 2022)** — *High Quality Rather than High Model Probability: Minimum Bayes Risk Decoding with Neural Metrics* (`https://arxiv.org/abs/2111.09388`) **[Abstract-only]**: Establishes that MAP/beam outputs correlate poorly with human quality while neural-metric MBR selects lower-likelihood but substantially higher-quality generations.
- **Eikema & Aziz (EMNLP 2022)** — *Sampling-Based Approximations to Minimum Bayes Risk Decoding for NMT* (`https://arxiv.org/abs/2108.04718`) **[Abstract-only]**: Decouples the **hypothesis pool $\mathcal{H}$** (which benefits from mode-seeking / greedy + low-temperature candidates) from the **pseudo-reference evidence pool $\mathcal{R}$** (which must reflect diverse plausible references).
- **Jinnai, Morimura, Honda, Ariu, Abe (ICML 2024)** — *Model-Based Minimum Bayes Risk Decoding for Text Generation* (`https://arxiv.org/abs/2311.05263`) **[Abstract-only]**: Analyzes weighting pseudo-references by length-normalized model probability $p_\theta(y|x)^{1/|y|}$ vs uniform Monte Carlo counts.
- **Hewitt, Manning, Liang (EMNLP Findings 2022)** — *Truncation Sampling as Language Model Desmoothing* (`https://arxiv.org/abs/2210.15191`) **[Abstract-only]**: Introduces $\epsilon$-sampling and $\eta$-sampling to remove smoothing noise in vocabulary tails.
- **Zhang, Kishore, Wu, Weinberger, Artzi (ICLR 2020)** — *BERTScore: Evaluating Text Generation with BERT* (`https://arxiv.org/abs/1904.09675`) **[Abstract-only + official `external/blp27_task2/scorer/bertscore.py` code verified]**: Defines greedy max-cosine precision $P_{\text{BERT}}$, recall $R_{\text{BERT}}$, and generalized $F_\beta = \frac{(1+\beta^2) P R}{\beta^2 P + R}$.
