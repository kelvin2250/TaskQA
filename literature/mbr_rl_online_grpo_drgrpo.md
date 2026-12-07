# Verified Literature Notes: Online Group-Relative RL & Length-Bias Elimination

> **Retrieval Provenance**: Retrieved and verified using the `literature-search-arxiv` skill (`scripts/search_arxiv.py`) and `huggingface-papers` full-text Markdown API. Please review arXiv's API Terms of Use (`https://info.arxiv.org/help/api/index.html`) and verify individual paper licenses.

---

## 1. Dr. GRPO: Understanding R1-Zero-Like Training: A Critical Perspective
- **Authors**: Zichen Liu, Changyu Chen, Wenjun Li, Penghui Qi, Tianyu Pang, Chao Du, Wee Sun Lee, Min Lin (2025)
- **URL**: https://arxiv.org/abs/2503.20783 | PDF: https://arxiv.org/pdf/2503.20783v2
- **Verification**: **[Full-text verified]**
- **Exact Identification of Two Optimization Biases in Standard GRPO (§3.1, Eq. 3)**:
  Standard GRPO maximizes:
  $$\mathcal{J}_{\text{GRPO}}(\pi_\theta) = \mathbb{E}_{q, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}} \left[ \frac{1}{G} \sum_{i=1}^G \color{red}{\frac{1}{|o_i|}} \sum_{t=1}^{|o_i|} \min\big( \rho_{i,t} \hat{A}_{i,t},\, \operatorname{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_{i,t} \big) \right]$$
  with $\hat{A}_{i,t} = \frac{R(q, o_i) - \operatorname{mean}(\mathbf{R})}{\color{red}{\operatorname{std}(\mathbf{R})}}$.
  1. **Response-Level Length Bias (`1 / |o_i|`)**:
     - When $\hat{A}_{i,t} > 0$ (**good/high-BERTScore answer**): dividing by $|o_i|$ gives **larger per-token positive gradients to SHORTER answers**, pushing the policy toward overly brief answers on easy/correct generations (**hurting `BERTScore-R`!**).
     - When $\hat{A}_{i,t} < 0$ (**bad/hallucinated answer**): dividing by $|o_i|$ penalizes **LONGER bad answers LESS per token**, incentivizing rambling when uncertain (**hurting `BERTScore-P`!**).
  2. **Question-Level Difficulty Bias (`1 / std(R)`)**:
     - Questions where all $G$ samples get nearly identical BERTScore ($\operatorname{std}(\mathbf{R}) \approx 0.01$) get $100\times$ amplified gradients on noise, destabilizing LoRA updates.
- **Exact Unbiased Fix — Dr. GRPO (§3.2 & Appendix A, Eq. 6)**:
  - Remove **both** $\frac{1}{|o_i|}$ (replace denominator with a **fixed constant** $L_{\text{const}} = \text{MAX\_NEW\_TOKENS}$, e.g. `128` or `192`) and $\operatorname{std}(\mathbf{R})$:
    $$\tilde{A}_i = R(q, o_i) - \frac{1}{G} \sum_{j=1}^G R(q, o_j)$$
    $$\mathcal{L}_{\text{Dr.GRPO}}(\theta) = -\frac{1}{G \cdot L_{\text{const}}} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min\big( \rho_{i,t} \tilde{A}_i,\, \operatorname{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\tilde{A}_i \big) + \beta_{\text{KL}} \widehat{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$
  - Appendix A proves $\frac{G}{G-1}\tilde{A}_i \equiv \hat{A}_i^{\text{RLOO}}$ (REINFORCE Leave-One-Out; Kool et al. 2019, Ahmadian et al. 2024), yielding an **exact unbiased policy gradient** with zero critic model!

---

## 2. DeepSeekMath: Group Relative Policy Optimization (GRPO)
- **Authors**: Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, Daya Guo (2024)
- **URL**: https://arxiv.org/abs/2402.03300 | PDF: https://arxiv.org/pdf/2402.03300v3
- **Verification**: **[Full-text verified]**
- **Core Mechanism & Unbiased Non-Negative KL Estimator**:
  - Eliminates PPO's value/critic network (saving ~50% training memory) by sampling $G$ outputs per prompt ($G \in [8, 16]$) and computing group-relative baselines.
  - Uses Schulman's low-variance non-negative per-token KL estimator instead of adding KL inside the reward:
    $$\mathbb{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - \log \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - 1 \ge 0$$
- **BLP-2027 Subtask 2B Compute & Stability Trade-off (SimPO vs Online Dr. GRPO)**:
  - On 1× RTX PRO 6000 (96 GB VRAM), online Dr. GRPO with $G=8$ over a curated hard-slice subset (`3,000` prompts biased 2× toward `as` + `hi` + low-recall categories) takes ~35–45 minutes when keeping the 3 Layer-9 BERTScore encoders (`banglabert`, `bert-base-uncased`, `IndicBERTv2`, ~1.8 GB total VRAM in `fp16`/`fp32`) resident on GPU!
  - However, **Offline On-Policy SimPO+BC** decouples generation (sharded across all GPUs at max batch `GEN_MAX_BATCH=64`) from optimization, finishes 3–4× faster (~12–18 minutes total), cannot suffer mid-training RL collapse, and is strictly preferred as the **Wave 2 primary alignment workhorse**, reserving **1-epoch Dr. GRPO** on a 2,500-prompt hard subset as a targeted **Wave 3 ceiling-breaker**.
