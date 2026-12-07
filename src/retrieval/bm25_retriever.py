"""Unicode-aware BM25 in-domain exemplar retriever partitioned by (lang, region)."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import regex
from rank_bm25 import BM25Okapi

# Matches the Indic-safe Unicode tokenizer used in official scorer/lexical_metrics.py
_TOKEN_RE = regex.compile(r"[\p{L}\p{M}\p{N}]+")


def unicode_tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class RegionalBM25Retriever:
    """BM25Okapi retriever strictly partitioned by (lang, region) with optional category boost."""

    def __init__(self, train_rows: Iterable[dict], category_boost: float = 1.25):
        self.category_boost = category_boost
        self._by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
        self._by_lang: dict[str, list[dict]] = defaultdict(list)

        for row in train_rows:
            self._by_key[(row["lang"], row["region"])].append(row)
            self._by_lang[row["lang"]].append(row)

        self._bm25_key: dict[tuple[str, str], BM25Okapi] = {}
        self._bm25_lang: dict[str, BM25Okapi] = {}

        for key, items in self._by_key.items():
            corpus = [unicode_tokenize(r["question"]) for r in items]
            self._bm25_key[key] = BM25Okapi(corpus)

        for lang, items in self._by_lang.items():
            corpus = [unicode_tokenize(r["question"]) for r in items]
            self._bm25_lang[lang] = BM25Okapi(corpus)

    def retrieve(
        self,
        question: str,
        lang: str,
        region: str,
        category: str | None = None,
        top_k: int = 3,
        exclude_id: str | None = None,
    ) -> list[dict]:
        """Return top_k training rows from the same (lang, region) (fallback to lang)."""
        key = (lang, region)
        if key in self._bm25_key:
            items = self._by_key[key]
            bm25 = self._bm25_key[key]
        else:
            items = self._by_lang[lang]
            bm25 = self._bm25_lang[lang]

        tokens = unicode_tokenize(question)
        if not tokens:
            return [r for r in items if r["id"] != exclude_id][:top_k]

        scores = bm25.get_scores(tokens)
        if category and self.category_boost != 1.0:
            boosted = [
                (score * self.category_boost if items[i].get("category") == category else score, i)
                for i, score in enumerate(scores)
            ]
        else:
            boosted = [(score, i) for i, score in enumerate(scores)]

        boosted.sort(key=lambda x: x[0], reverse=True)
        results: list[dict] = []
        for _, idx in boosted:
            cand = items[idx]
            if exclude_id and cand["id"] == exclude_id:
                continue
            results.append(cand)
            if len(results) >= top_k:
                break
        return results
