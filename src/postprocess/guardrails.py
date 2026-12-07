"""Orthographic, Unicode & script guardrails + EvalAI submission packager."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
import zipfile
from pathlib import Path

_NORMALIZE_BN = None

# Conversational filler prefixes that harm unrescaled BERTScore Precision
_PREFIX_PATTERNS = [
    re.compile(r"^\s*(?:sure|certainly|of course|here(?:'s| is)(?: the)? answer)[:!,.\-\s]+", re.IGNORECASE),
    re.compile(r"^\s*(?:answer|উত্তর|উত্তৰ|उत्तर)\s*[:\-–—]\s*", re.IGNORECASE),
]

_MD_BOLD_RE = re.compile(r"\*\*(.*?)\*\*")
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.*?)(?<!\*)\*(?!\*)")
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+", re.MULTILINE)
_MD_BULLET_RE = re.compile(r"^\s*[\*\-•]\s+", re.MULTILINE)
_MD_CODE_RE = re.compile(r"`+")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\ufeff]")

# Fallback answers if a generator ever emits an empty string (empty strings score 0.0)
_NON_EMPTY_FALLBACK = {
    "bn": "এই বিষয়ে নির্দিষ্ট তথ্য পাওয়া যায়নি।",
    "en": "Specific information on this topic is not available.",
    "as": "এই বিষয়ত নিৰ্দিষ্ট তথ্য উপলব্ধ নহয়।",
    "hi": "इस विषय पर सटीक जानकारी उपलब्ध नहीं है।",
}


def _get_bn_normalizer():
    global _NORMALIZE_BN
    if _NORMALIZE_BN is None:
        try:
            from normalizer import normalize as bn_norm
            _NORMALIZE_BN = bn_norm
        except ImportError:
            _NORMALIZE_BN = False
    return _NORMALIZE_BN if _NORMALIZE_BN else None


def clean_answer(text: str, lang: str) -> str:
    """Clean Markdown, filler prefixes, and apply language-specific Unicode/script guardrails."""
    if not text:
        return _NON_EMPTY_FALLBACK.get(lang, "N/A")

    out = text.strip()
    out = _ZERO_WIDTH_RE.sub("", out)
    out = _MD_CODE_RE.sub("", out)
    out = _MD_HEADING_RE.sub("", out)
    out = _MD_BOLD_RE.sub(r"\1", out)
    out = _MD_ITALIC_RE.sub(r"\1", out)
    out = _MD_BULLET_RE.sub("", out)

    for pat in _PREFIX_PATTERNS:
        out = pat.sub("", out)

    out = _MULTI_SPACE_RE.sub(" ", out)
    out = _MULTI_NL_RE.sub("\n\n", out).strip()

    if lang == "bn":
        # Replace leaked Assamese-only characters (ৰ, ৱ) so script_ok('bn') passes 100%
        out = out.replace("\u09f0", "\u09b0").replace("\u09f1", "\u09ac")
        bn_norm = _get_bn_normalizer()
        if bn_norm is not None and out:
            out = bn_norm(out)
    elif lang in ("hi", "as"):
        # Official scorer does not normalize hi/as; enforce NFC for consistent IndicBERTv2 tokenization
        out = unicodedata.normalize("NFC", out)

    out = out.strip()
    if not out:
        return _NON_EMPTY_FALLBACK.get(lang, "N/A")
    return out


def write_submission_jsonl(
    rows: list[dict],
    out_jsonl_path: str | Path,
    zip_path: str | Path | None = None,
    test_file: str | Path | None = None,
    official_repo_dir: str | Path = "external/blp27_task2",
) -> Path:
    """Write submission JSONL, run official format_checker, and optionally package task.zip."""
    out_path = Path(out_jsonl_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    repo_str = str(Path(official_repo_dir).resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from format_checker.task import check_format

    valid = check_format(str(out_path), test_file=str(test_file) if test_file else None)
    if not valid:
        raise ValueError(f"Submission failed official format_checker: {out_path}")

    if zip_path is not None:
        zpath = Path(zip_path)
        zpath.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(out_path, arcname="task.jsonl")

    return out_path
