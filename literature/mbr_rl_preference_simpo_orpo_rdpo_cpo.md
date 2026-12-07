# Verified Literature Notes: Metric-Aligned Offline & Monolithic Preference Post-Training

> **Retrieval Provenance**: Retrieved and verified using the `literature-search-arxiv` skill (`scripts/search_arxiv.py`) and `huggingface-papers` full-text Markdown API. Please review arXiv's API Terms of Use (`https://info.arxiv.org/help/api/index.html`) and verify individual paper licenses.

---

## 1. SimPO: Simple Preference Optimization with a Reference-Free Reward
- **Authors**: Yu Meng, Mengzhou Xia, Danqi Chen (NeurIPS 2024)
- **URL**: https://arxiv.org/abs/2405.14734 | PDF: https://arxiv.org/pdf/2405.14734v3
- **Verification**: **[Full-text verified]**
- **Core Mathematical Formulation**:
  - Replaces DPO's reference-dependent log-ratio reward with the **length-normalized average log-likelihood** directly optimized during beam/greedy decoding:
    $$r_{\text{SimPO}}(x, y) = \frac{\beta}{|y|} \log \pi_\theta(y \mid x) = \frac{\beta}{|y|} \sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{<t})$$
  - Adds a **target reward margin** $\gamma > 0$ into the Bradley-Terry objective:
    $$\mathcal{L}_{\text{SimPO}}(\pi_\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \frac{\beta}{|y_w|} \log \pi_\theta(y_w \mid x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l \mid x) - \gamma \right) \right]$$
    Equivalently parameterized via $\gamma/\beta$ (`gamma_beta_ratio`): $\text{logits} = \bar{\ell}_\theta(y_w \mid x) - \bar{\ell}_\theta(y_l \mid x) - (\gamma / \beta)$, $\mathcal{L} = -\log \sigma(\beta \cdot \text{logits})$.
- **Key Empirical Findings**:
  - DPO satisfies average-log-likelihood ranking $\bar{\ell}_\theta(y_w|x) > \bar{\ell}_\theta(y_l|x)$ on only **~50%** of training pairs because $\pi_{\text{ref}}$ cancels out at test time; SimPO aligns training reward directly with test-time likelihood.
  - **On-policy regeneration recipe (§3)**: Sampling $K=5$ responses from the SFT model at temperature $\tau = 0.8$, scoring with the target metric/reward model, and pairing $y_w = \arg\max_k S(y_k)$ vs $y_l = \arg\min_k S(y_k)$ in a **single pass** yields +6.4 pts on AlpacaEval 2 LC and +7.5 pts on Arena-Hard without length explosion.
  - Recommended hyperparameters: $\beta \in [2.0, 2.5]$ (up to $5.0$ for crisp metric signals), $\gamma \in [0.5, 1.5]$ ($\gamma/\beta \in [0.3, 0.6]$), low LR ($3\times 10^{-7}$–$1\times 10^{-6}$ for full FT; $5\times 10^{-6}$–$2\times 10^{-5}$ for LoRA), plus optional SFT/NLL weight $\lambda_{\text{sft}} \in [0.05, 0.20]$ on $y_w$ to prevent forgetting.
- **BLP-2027 Subtask 2B Takeaway**:
  - Zero reference model in VRAM (saves ~15 GB on 7B/9B models and halves forward-pass compute).
  - **Critical nuance for `BERTScore-R << BERTScore-P`**: Because SimPO normalizes by $|y|$, it does **not** automatically lengthen outputs unless $y_w$ is explicitly selected for higher `BERTScore-F1` (and higher `BERTScore-R`) without rambling filler. Pairing on-policy candidates (or mixing gold $y_{\text{gold}}$ into the candidate pool when $\max_k \text{BS-F1}(y_k, y_{\text{gold}}) < 0.72$) directly teaches factual completeness at matched precision.

---

## 2. CPO: Contrastive Preference Optimization
- **Authors**: Haoran Xu, Amr Sharaf, Yunmo Chen, Weiting Tan, Lingfeng Shen, Benjamin Van Durme, Kenton Murray, Young Jin Kim (ICML 2024)
- **URL**: https://arxiv.org/abs/2401.08417 | PDF: https://arxiv.org/pdf/2401.08417v4
- **Verification**: **[Full-text verified]**
- **Core Mathematical Formulation**:
  - Approximates the ideal reference policy $\pi_w$ with a uniform prior $U$ (eliminating $\pi_{\text{ref}}$ from memory/compute) and enforces a KL constraint $\mathbb{E}[\mathrm{KL}(\pi_w(y_w|x) \,\|\, \pi_\theta(y_w|x))] < \epsilon$ via a **Behavior Cloning (BC / SFT NLL) regularizer** on the winning response:
    $$\mathcal{L}_{\text{CPO}}(\pi_\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \big( \beta \log \pi_\theta(y_w \mid x) - \beta \log \pi_\theta(y_l \mid x) \big) + \log \pi_\theta(y_w \mid x) \right]$$
- **Key Empirical Findings**:
  - Demonstrates on multilingual generation (FLORES-200 / WMT'21–'23 across 5 languages including low-resource Icelandic) that SFT alone mimics suboptimal/incomplete references and fails to **reject "adequate but incomplete" answers** (where minor details are omitted — the exact cause of low `BERTScore-R`!).
  - Constructing preference pairs from candidate triplets ranked by neural evaluation metrics and optimizing LoRA (`12M` params on 22K examples) lifts ALMA-R to match/beat WMT winners.
- **BLP-2027 Subtask 2B Takeaway**:
  - Combining **SimPO's length-normalized margin loss** with **CPO's NLL anchor (`sft_weight = 0.15–0.25`)** on $\max(y_{\text{gold}}, y_{\text{best\_sample}})$ gives the best of both worlds: strong rejection of incomplete low-recall generations (`BS-R` bottleneck) while anchoring multilingual/Assamese orthography and cultural facts without KL drift.

---

## 3. R-DPO: Disentangling Length from Quality in Direct Preference Optimization
- **Authors**: Ryan Park, Rafael Rafailov, Stefano Ermon, Chelsea Finn (ACL Findings 2024)
- **URL**: https://arxiv.org/abs/2403.19159 | PDF: https://arxiv.org/pdf/2403.19159v2
- **Verification**: **[Full-text verified]**
- **Core Mathematical Formulation**:
  - Adds an explicit token-length penalty $-\alpha |y|$ to the RLHF reward objective, yielding a closed-form length-regularized DPO loss:
    $$\mathcal{L}_{\text{R-DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} + \alpha (|y_w| - |y_l|) \right) \right]$$
  - Note the sign inside $\sigma(\cdot)$: when $\alpha > 0$ and $|y_w| > |y_l|$, $+\alpha(|y_w| - |y_l|)$ makes the sigmoid argument already larger, **down-weighting the gradient** on pairs where the winner is longer and **up-weighting the gradient** on pairs where the winner is shorter!
- **Key Empirical Findings**:
  - Proves standard DPO suffers severe OOD length exploitation (30–46% of implicit reward variance explained by length OOD, doubling answer length within 10% of Epoch 1).
  - With $\alpha \in [0.005, 0.05]$, length-regularized DPO prevents OOD rambling and keeps improving quality across 2 full epochs instead of peaking early and degrading.
- **BLP-2027 Subtask 2B Takeaway**:
  - Directly guards `BERTScore-P`: when constructing BERTScore preference pairs offline, we penalize candidates whose word count exceeds language-calibrated reference bounds via a smooth Gaussian/hinge length ratio penalty in the **pair-scoring utility** itself, AND if using DPO (with frozen base + LoRA toggle `disable_adapter` as zero-memory $\pi_{\text{ref}}$!), add $+\alpha(|y_w| - |y_l|)$ with $\alpha = 0.01$.

---

## 4. ORPO: Monolithic Preference Optimization without Reference Model
- **Authors**: Jiwoo Hong, Noah Lee, James Thorne (EMNLP 2024)
- **URL**: https://arxiv.org/abs/2403.07691 | PDF: https://arxiv.org/pdf/2403.07691v2
- **Verification**: **[Full-text verified]**
- **Core Mathematical Formulation**:
  - Let $\bar{p}_\theta(y \mid x) = \exp\left(\frac{1}{|y|} \sum_{t=1}^{|y|} \log P_\theta(y_t \mid x, y_{<t})\right)$ be the geometric-mean token probability, and $\operatorname{odds}_\theta(y \mid x) = \frac{\bar{p}_\theta(y \mid x)}{1 - \bar{p}_\theta(y \mid x)}$.
  - Monolithic objective combining NLL on $y_w$ with log-odds-ratio contrast:
    $$\mathcal{L}_{\text{ORPO}} = \mathbb{E}_{(x, y_w, y_l)} \left[ \mathcal{L}_{\text{SFT}}(x, y_w) - \lambda \log \sigma \left( \log \frac{\operatorname{odds}_\theta(y_w \mid x)}{\operatorname{odds}_\theta(y_l \mid x)} \right) \right]$$
    where $\log \operatorname{odds}_\theta(y \mid x) = \log \bar{p}_\theta(y \mid x) - \log(1 - \bar{p}_\theta(y \mid x)) = \bar{\ell}_\theta - \operatorname{log1p}(-\exp(\bar{\ell}_\theta))$.
- **Key Empirical Findings**:
  - Optimal $\lambda \in [0.1, 0.25]$ across 2.7B–7B models (`0.1` for Mistral-7B, `0.2` for Llama-2-7B).
  - Milder suppression of rejected token logits than raw probability-ratio losses, avoiding token degeneration when simultaneously adapting to domain style and preferences.
  - Caution (§6.4 Table 4): ORPO reduces **per-input diversity** (sharper distribution around the mode) more than DPO — beneficial for greedy decoding, slightly narrower for MBR candidate sampling unless sampling temperature is raised slightly ($\tau \approx 0.75$–$0.85$).

---

## 5. DPO: Direct Preference Optimization
- **Authors**: Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn (NeurIPS 2023)
- **URL**: https://arxiv.org/abs/2305.18290 | PDF: https://arxiv.org/pdf/2305.18290v3
- **Verification**: **[Abstract-only + exact equations verified via SimPO/R-DPO full text]**
- **BLP-2027 Subtask 2B Note**:
  - With `TaskQA`'s pure-PyTorch `LoRALinear` (`scale = alpha / r`), if we initialize LoRA on top of a merged SFT base model (or toggle `m.scale = 0.0` vs `alpha / r` for base-as-reference, or store a 130 MB CPU/GPU copy of `sft_lora_state`), **LoRA-DPO costs zero extra base-model VRAM**! However, SimPO+BC (`sft_weight=0.15`) avoids the second forward pass entirely (2× faster per step) and aligns directly with length-normalized inference likelihood.
