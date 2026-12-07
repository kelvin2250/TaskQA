"""GPU-accelerated Exact Layer-9 BERTScore Minimum Bayes Risk (MBR) Decoder."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import torch


def load_official_bert_scorer(
    lang: str,
    batch_size: int = 16,
    device: str | None = None,
    official_repo_dir: str | Path = "external/blp27_task2",
):
    """Instantiate the exact official Layer-9 BERTScorer for a target language."""
    repo_str = str(Path(official_repo_dir).resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from scorer.bertscore import get_scorer

    return get_scorer(lang=lang, batch_size=batch_size, device=device)


@torch.no_grad()
def mbr_select_layer9(
    candidates: Sequence[str],
    scorer,
    weights: Sequence[float] | None = None,
) -> tuple[str, list[float]]:
    """Select candidate maximizing weighted expected Layer-9 BERTScore-F1.

    Returns (best_candidate, expected_scores_per_candidate).
    """
    cleaned = [c.strip() for c in candidates if c and c.strip()]
    if not cleaned:
        return "", []
    if len(cleaned) == 1:
        return cleaned[0], [1.0]

    k = len(cleaned)
    if weights is None:
        w = torch.full((k,), 1.0 / k, dtype=torch.float32)
    else:
        w = torch.tensor(list(weights[:k]), dtype=torch.float32)
        w = w / w.sum().clamp_min(1e-8)

    hyps: list[str] = []
    refs: list[str] = []
    for i in range(k):
        for j in range(k):
            hyps.append(cleaned[i])
            refs.append(cleaned[j])

    _, _, f1_flat = scorer.score(hyps, refs)
    f1_mat = torch.tensor(f1_flat, dtype=torch.float32).view(k, k)
    expected = (f1_mat * w.unsqueeze(0)).sum(dim=1)
    best_idx = int(torch.argmax(expected).item())
    return cleaned[best_idx], [float(x) for x in expected.tolist()]
