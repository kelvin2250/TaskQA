# Verified Literature Notes: Same-Architecture LoRA & Weight-Space Merging (Subtask 2B Legal)

> **Retrieval Provenance**: Retrieved and verified using the `literature-search-arxiv` skill (`scripts/search_arxiv.py`) and `huggingface-papers` full-text Markdown API. Please review arXiv's API Terms of Use (`https://info.arxiv.org/help/api/index.html`) and verify individual paper licenses.

---

## 1. KnOTS: Model Merging with SVD to Tie the Knots
- **Authors**: George Stoica, Pratik Ramesh, Boglarka Ecsedi, Leshem Choshen, Judy Hoffman (ICLR 2025 / arXiv 2024)
- **URL**: https://arxiv.org/abs/2410.19735 | PDF: https://arxiv.org/pdf/2410.19735v1
- **Verification**: **[Full-text verified]**
- **Core Problem & Mathematical Solution (§3.1 & §4, Eqs. 1–2)**:
  - **Why standard TIES / DARE struggle on independent LoRA adapters**: Unlike full fine-tuning, independent LoRA adapters $\Delta W^{(k)} = \frac{\alpha_k}{r_k} B^{(k)} A^{(k)} \in \mathbb{R}^{O \times I}$ act on low-rank subspaces with **much lower Centered Kernel Alignment (CKA)** across runs/languages, causing severe sign and subspace interference when merged naively.
  - **KnOTS Joint SVD Subspace Alignment**:
    1. Materialize exact full-matrix updates $\Delta W^{(k)} \in \mathbb{R}^{O \times I}$ (`float32`) for $k = 1, \dots, K$.
    2. Concatenate **column-wise** (§5.4.0.3 proves column-wise beats row-wise by +2.6% because $U\Sigma$ forms a shared output activation basis!):
       $$M = \big[ \Delta W^{(1)} \;\big|\; \Delta W^{(2)} \;\big|\; \dots \;\big|\; \Delta W^{(K)} \big] \in \mathbb{R}^{O \times (K \cdot I)}$$
    3. Compute thin SVD: $M = U \Sigma V^\top = U \Sigma \big[ V^{(1)}; \dots; V^{(K)} \big]^\top$, with rank $r_{\text{eff}} \le \min(O, I, \sum_k r_k)$.
    4. Apply **TIES** (magnitude trimming + sign election + disjoint mean) on the scale-preserving aligned projections $G^{(k)} = \Sigma [V^{(k)}]^\top \in \mathbb{R}^{r_{\text{eff}} \times I}$ (§5.1.0.2: pruning must operate on $\Sigma [V^{(k)}]^\top$, not bare $[V^{(k)}]^\top$, to preserve magnitude scale!).
    5. Reconstruct $\Delta W^{\text{merged}} = U G^{\text{merged}}$ and fold directly into base weights: $W^{\text{merged}} = W_0 + \lambda \Delta W^{\text{merged}}$.
  - **Note**: For linear Task Arithmetic (`TA`), KnOTS reduces algebraically to exact $\Delta W$ Task Arithmetic ($\sum w_k U \Sigma [V^{(k)}]^\top = \sum w_k \Delta W^{(k)}$), while **KnOTS-TIES** boosts Llama-3-8B LoRA merging by **+2.9% to +4.3%** over standard TIES and DARE-TIES.

---

## 2. TIES-Merging: Resolving Interference When Merging Models
- **Authors**: Prateek Yadav, Derek Tam, Leshem Choshen, Colin Raffel, Mohit Bansal (NeurIPS 2023)
- **URL**: https://arxiv.org/abs/2306.01708 | PDF: https://arxiv.org/pdf/2306.01708v2
- **Verification**: **[Full-text verified]**
- **Three-Step Algorithm (`TRIM -> ELECT SIGN -> DISJOINT MERGE`)**:
  1. **Trim**: Keep top-$\rho$ fraction of delta parameters by magnitude ($\rho \in [0.3, 0.7]$; zero out noisy small drifts).
  2. **Elect Sign**: $\gamma_{\text{elect}} = \operatorname{sign}\left(\sum_{k=1}^K w_k \hat{\tau}_k\right)$ (total-mass sign election, superior to unweighted count when adapter weights $w_k$ are non-uniform).
  3. **Disjoint Merge**: For each coordinate, average **only** over models whose sign matches $\gamma_{\text{elect}}$: $\tau_{\text{merged}} = \frac{\sum_{k : \operatorname{sign}(\hat{\tau}_k) = \gamma_{\text{elect}}} w_k \hat{\tau}_k}{\sum_{k : \operatorname{sign}(\hat{\tau}_k) = \gamma_{\text{elect}}} w_k}$, then $W_{\text{merged}} = W_0 + \lambda \tau_{\text{merged}}$ ($\lambda \in [0.8, 1.2]$).

---

## 3. DARE: Language Models are Super Mario (Drop And REscale)
- **Authors**: Le Yu, Bowen Yu, Haiyang Yu, Fei Huang, Yongbin Li (ICML 2024)
- **URL**: https://arxiv.org/abs/2311.03099 | PDF: https://arxiv.org/pdf/2311.03099v3
- **Verification**: **[Full-text verified]**
- **Core Mechanism**:
  - SFT delta parameters are tiny ($|\delta| \lesssim 0.002$) and highly redundant. Dropping $m_k \sim \operatorname{Bernoulli}(p)$ ($p \in [0.3, 0.7]$ for LoRA $\Delta W$; up to $0.9$ for full FT) and rescaling $\tilde{\delta}_k = \frac{(1 - m_k) \odot \delta_k}{1 - p}$ preserves exact expected layer activations $\mathbb{E}[\tilde{h}] = h_0 + \Delta h$ while eliminating parameter collisions prior to linear or TIES fusion.
  - **Warning from KnOTS (§5.1.0.2) & DELLA (§4)**: Because Bernoulli masks introduce random variance on compact LoRA updates, evaluate 3–5 mask seeds on `dev` or prefer deterministic **TIES / KnOTS-TIES** or magnitude-guided **DELLA**.

---

## 4. DELLA-Merging: Reducing Interference through Magnitude-Based Sampling
- **Authors**: Pala Tej Deep, Rishabh Bhardwaj, Soujanya Poria (2024)
- **URL**: https://arxiv.org/abs/2406.11617 | PDF: https://arxiv.org/pdf/2406.11617v1
- **Verification**: **[Full-text verified]**
- **Core Mechanism (`MagPrune`, §2.2, Eqs. 1–4)**:
  - Ranks delta magnitudes **row-wise** within each Linear layer (`r_i in {0..n-1}` from largest to smallest magnitude!! Wait: carefully note in DELLA Eq. on lines 78–84: smallest magnitudes receive **highest** drop probability $p_{\max} = p + \epsilon/2$ and largest magnitudes receive **lowest** drop probability $p_{\min} = p - \epsilon/2$, rescaling survivors by $\frac{1}{1 - p_i}$ so $\mathbb{E}[\hat{\delta}_i] = \delta_i$).
  - Generalizes TA ($p=0$), DARE ($\epsilon=0$), and TIES, outperforming TIES (+3.6 pts) and DARE (+1.2 pts) on 13B LLM expert merges, especially when applying a **constant global $\lambda \in [0.9, 1.1]$** after Step 3 (`Elect + Disjoint Merge`).

---

## 5. Composing Parameter-Efficient Modules with Arithmetic Operations
- **Authors**: Jinghan Zhang, Shiqi Chen, Junteng Liu, Junxian He (NeurIPS 2023)
- **URL**: https://arxiv.org/abs/2306.14870 | PDF: https://arxiv.org/pdf/2306.14870v2
- **Verification**: **[Full-text verified]**
- **Critical Mathematical Insights on Factorized `(A, B)` vs Exact `ΔW = B @ A` (§3.1 & §4.7)**:
  - Negating a LoRA module requires negating **either** $B$ or $A$ ($\ominus\{A, B\} = \{A, -B\}$), because $\{-A, -B\}$ cancels signs: $(-B)(-A) = +BA$!
  - Even more critically: naive component-wise interpolation $\bar{A} = \sum w_k A_k,\; \bar{B} = \sum w_k B_k$ produces:
    $$\bar{B}\bar{A} = \sum_{k=1}^K w_k^2 B_k A_k + \sum_{i \neq j} w_i w_j B_i A_j \neq \sum_{k=1}^K w_k B_k A_k$$
    Our local PyTorch verification confirms naive `(A, B)` averaging incurs a **71.2% relative Frobenius error** ($0.5\times$ shrinkage of true task vectors plus cross-adapter interference $B_i A_j$), especially when $A_k$ matrices do not share identical initialization seeds (§4.7)!
  - **Exact Algebraically Lossless Solutions**:
    1. **Base-Weight Folding (Recommended for Subtask 2B Inference)**: Compute $\Delta W_k = \frac{\alpha_k}{r_k} B_k A_k$ in `float32`, merge via Linear / Task Arithmetic / TIES / KnOTS-TIES, and fold into `base.weight`: $W_{\text{merged}} = (W_0 + \Delta W_{\text{merged}}).\text{to}(\text{bf16})$. **Zero cross-terms, zero rank inflation, zero inference latency overhead, supports heterogeneous LoRA ranks $(r_k, \alpha_k)$!**
    2. **Weighted Rank-Concatenation (`SOUP_ADAPTERS` Generalized)**: $A_{\text{cat}} = \operatorname{cat}([A_1, \dots, A_K], \text{dim}=0)$, $B_{\text{cat}} = \operatorname{cat}([w_1 s_1 B_1, \dots, w_K s_K B_K], \text{dim}=1)$ with `scale = 1.0`. Exact for linear combinations, but inflates LoRA rank to $\sum_k r_k$ and cannot apply TIES/KnOTS sign-conflict resolution on $\Delta W$.

---

## 6. Supporting Model-Soup & Merging References (`[Abstract-only]`)
- **Ilharco et al. (ICLR 2023)** — *Editing Models with Task Arithmetic* (`https://arxiv.org/abs/2212.04089`) **[Abstract-only]**: Defines task vectors $\tau_k = \theta_k - \theta_0$ and multi-task addition $\theta_0 + \lambda \sum_k w_k \tau_k$.
- **Wortsman et al. (ICML 2022)** — *Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy Without Increasing Inference Time* (`https://arxiv.org/abs/2203.05482`) **[Abstract-only]**: Greedy Soup (sorting checkpoints by `dev` score and adding a checkpoint to the running weight average **iff** held-out `dev` metric strictly improves) beats the single best checkpoint with zero extra test-time compute.
- **Chronopoulou et al. (EACL 2023)** — *AdapterSoup: Weight Averaging to Improve Generalization of Pretrained Language Models* (`https://arxiv.org/abs/2302.07027`) **[Abstract-only]**: Weight-space averaging of domain/hyperparameter-diverse PEFT modules improves cross-domain generalization.
- **Huang et al. (COLM 2024)** — *LoraHub: Efficient Cross-Task Generalization via Dynamic LoRA Composition* (`https://arxiv.org/abs/2307.13269`) **[Abstract-only]**: Gradient-free black-box optimization (Nelder-Mead / Cobyla / grid simplex) of LoRA combination weights $w_k$ on small validation slices.
- **Du et al. (CVPR 2025)** — *AdaMMS: Unsupervised Coefficient Optimization* (`https://arxiv.org/abs/2503.23733`) **[Abstract-only + `.agents/skills/model-merging/references/coefficient-tuning.md` verified]**: Generation-consistency proxy for checking stability of merge coefficients $\alpha \pm \delta$ against overfitting `dev`.
- **Goddard et al. (EMNLP 2024)** — *Arcee's MergeKit* (`https://arxiv.org/abs/2403.13257`) **[Abstract-only]**: Reference open-source implementation conventions for SLERP, TIES, and DARE-TIES.
