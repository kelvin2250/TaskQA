"""Deterministic offline passage retrieval for the cached 2B dev replay."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import re

import regex

from src.inference.numeric_replay import numeric_query

_TOKEN_RE = regex.compile(r"[\p{L}\p{M}\p{N}]+")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_REGIONS = {
    "bd": (
        "bangladesh", "dhaka", "chittagong", "chattogram",
        "বাংলাদেশ", "বাংলাদেশের", "বাংলাদেশে", "ঢাকা", "ঢাকার", "ঢাকায়",
        "বাংলাদেশৰ", "বাংলাদেশত", "बांग्लादेश", "ढाका",
    ),
    "in": (
        "india", "west bengal", "kolkata", "calcutta", "assam", "guwahati",
        "ভারত", "ভারতের", "ভারতে", "পশ্চিমবঙ্গ", "পশ্চিমবঙ্গের", "পশ্চিমবঙ্গে",
        "কলকাতা", "কলকাতার", "কলকাতায়", "আসাম", "অসম", "অসমৰ", "অসমত",
        "ভাৰত", "ভাৰতৰ", "ভাৰতত", "গুৱাহাটী", "গুৱাহাটীৰ",
        "भारत", "पश्चिम बंगाल", "कोलकाता", "असम", "गुवाहाटी",
    ),
    "qa": (
        "qatar", "doha", "কাতার", "কাতারের", "কাতারে", "দোহা", "দোহার",
        "কাটাৰ", "কাটাৰত", "कतर", "क़तर", "दोहा",
    ),
}
_RELATIONS = {
    "year": (
        "when", "year", "কবে", "কোন সালে", "কত সালে", "কেতিয়া", "কোন চনত",
        "কিমান চনত", "कब", "किस वर्ष", "किस साल", "कौन से वर्ष",
    ),
    "count": (
        "how many", "how much", "কত", "কয়টি", "কয়টা", "কিমান", "কেইটা",
        "कितने", "कितनी", "कितना",
    ),
}


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(_TOKEN_RE.findall(unicodedata.normalize("NFKC", text).casefold()))


def _alias_pattern(words: tuple[str, ...]) -> re.Pattern:
    phrases = sorted((re.escape(" ".join(_tokens(word))) for word in words), key=len, reverse=True)
    return re.compile(r"(?:^| )(?:%s)(?= |$)" % "|".join(phrases))


_REGION_PATTERNS = {key: _alias_pattern(words) for key, words in _REGIONS.items()}
_LOCALE_TERMS = {token for aliases in _REGIONS.values() for name in aliases for token in _tokens(name)}
_RELATION_TERMS = {token for aliases in _RELATIONS.values() for name in aliases for token in _tokens(name)}
_MATCH_TERMS = _LOCALE_TERMS | _RELATION_TERMS


def explicit_locales(text: str) -> frozenset[str]:
    """Recognize unambiguous supported country-level mentions, without source metadata."""
    return _match_locales(" ".join(_tokens(text)))


def _match_locales(normalized: str) -> frozenset[str]:
    return frozenset(key for key, pattern in _REGION_PATTERNS.items() if pattern.search(normalized))


def locale_slice(question: str, region: str) -> str:
    locales = explicit_locales(question)
    if not locales:
        return "unresolved"
    if len(locales) > 1:
        return "ambiguous"
    return "aligned" if region in locales else "conflict"


@dataclass(frozen=True, slots=True)
class Passage:
    question: str
    answer: str
    source_id: str
    language: str
    region: str = ""
    category: str = ""
    locale: str = ""


class EvidenceIndex:
    """Shared inverted BM25 index with source, explicit and source-fallback locale policies."""

    def __init__(self, passages: list[Passage], provenance: dict | None = None):
        self.passages = passages
        self.provenance = provenance or {}
        self._wiki = self.provenance.get("kind") == "wikipedia"
        self._postings = defaultdict(list)
        self._questions = []
        self._question_tokens = []
        self._lengths = []
        self._numeric_signature = []
        self._numeric_queries = []
        self._placebo_groups = defaultdict(list)
        for idx, passage in enumerate(passages):
            question = _tokens(passage.question)
            terms = Counter(question)
            if self._wiki:
                # Title terms count twice. Snippet-only matches can still retrieve a passage.
                terms.update(question)
                terms.update(_tokens(passage.answer))
            self._questions.append(question)
            self._question_tokens.append(frozenset(question))
            self._lengths.append(sum(terms.values()))
            numbers = _NUMBER_RE.findall(passage.answer)
            signature = (min(len(numbers), 3), any(len(number) == 4 and number.isdecimal() for number in numbers))
            self._numeric_signature.append(signature)
            parsed = numeric_query(passage.question, passage.language) if signature[0] and not self._wiki else None
            self._numeric_queries.append(parsed)
            if self._wiki or parsed:
                shape = (parsed.relation, parsed.unit) if parsed else None
                group = (passage.language, passage.category, shape)
                self._placebo_groups[group].append(idx)
            for term, frequency in terms.items():
                self._postings[term].append((idx, frequency))
        count = len(passages)
        self._idf = {
            term: math.log1p((count - len(items) + 0.5) / (len(items) + 0.5))
            for term, items in self._postings.items()
        }
        expected_length = sum(self._lengths) / max(count, 1) or 1.0
        self._norms = [1.2 * (0.25 + 0.75 * length / expected_length) for length in self._lengths]
        self._indices = {passage.source_id: idx for idx, passage in enumerate(passages)}
        self._exact_questions = {
            (p.language, tokens) for p, tokens in zip(passages, self._questions)
        }
        if len(self._indices) != count:
            raise ValueError("Evidence corpus contains duplicate source IDs")

    @classmethod
    def from_train(cls, path: str | Path) -> EvidenceIndex:
        path = Path(path)
        if path.resolve().parent.name != "train":
            raise ValueError("Train evidence expects a JSONL file directly under a train split")
        rows, digest = _load_jsonl(path)
        passages = []
        for row in rows:
            question = row["question"]
            answer = row["answer"]
            locales = explicit_locales(question)
            passages.append(Passage(
                question, answer, row["id"], row["lang"], row["region"], row["category"],
                next(iter(locales)) if len(locales) == 1 else "",
            ))
        return cls(passages, {"kind": "train_qa", "path": str(path), "sha256": digest, "rows": len(passages)})

    @classmethod
    def from_wikipedia(cls, path: str | Path, manifest_path: str | Path) -> EvidenceIndex:
        path = Path(path)
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        attestation = manifest.get("zero_leakage_attestation", {})
        if attestation.get("strict_zero_dev_and_dev_test_leakage") is not True:
            raise ValueError("Wikipedia corpus requires a train-only build attestation")
        rows, digest = _load_jsonl(path)
        if digest != manifest.get("output_sha256") or len(rows) != manifest.get("total_passages"):
            raise ValueError("Wikipedia corpus hash or row count disagrees with the manifest")
        passages = []
        for row in rows:
            title, snippet = row["title"], row["text"]
            title_locales = explicit_locales(title)
            locales = title_locales or explicit_locales(snippet)
            passages.append(Passage(
                title, snippet, row["id"], row["lang"], locale=next(iter(locales)) if len(locales) == 1 else "",
            ))
        return cls(passages, {
            "kind": "wikipedia", "path": str(path), "manifest": str(manifest_path),
            "sha256": digest, "rows": len(passages),
            "snapshot": attestation["wikipedia_dump_snapshot"],
            "vocabulary_filter_sha256": attestation["vocabulary_filter_source_sha256"],
        })

    @staticmethod
    def locale_slice(question: str, region: str) -> str:
        return locale_slice(question, region)

    def train_overlap(self, question: str, language: str) -> str:
        """Report same-language train duplication, using question text alone."""
        if self._wiki:
            raise ValueError("Duplicate audit requires the train index")
        tokens = _tokens(question)
        if (language, tokens) in self._exact_questions:
            return "exact"
        query = set(tokens)
        overlap: Counter[int] = Counter()
        for token in query:
            for idx, _ in self._postings.get(token, ()):
                if self.passages[idx].language == language:
                    overlap[idx] += 1
        for idx, shared in overlap.items():
            union = len(self._question_tokens[idx]) + len(query) - shared
            if shared * 100 >= union * 85:
                return "near"
        return "none"

    def locale_diagnostics(self, question: str, passages: list[Passage]) -> dict:
        """Count lexical proxies for locale and topic. They are not relevance labels."""
        terms = _tokens(question)
        locales = _match_locales(" ".join(terms))
        target = next(iter(locales)) if len(locales) == 1 else ""
        anchors = self._rare_anchors(terms)
        matching = [p for p in passages if target and p.locale == target]
        return {
            "context_tokens": sum(len(_tokens(p.answer)) for p in passages),
            "locale_target": target,
            "locale_hits": len(matching),
            "topic_locale_hits": sum(bool(anchors.intersection(_tokens(p.question + " " + p.answer))) for p in matching),
        }

    def retrieve(
        self, question: str, language: str, region: str, category: str | None = None,
        *, policy: str = "source", top_k: int = 3, exclude_id: str | None = None,
    ) -> list[Passage]:
        terms = _tokens(question)
        locations = _match_locales(" ".join(terms))
        target = next(iter(locations)) if len(locations) == 1 else ""
        if policy == "source":
            target = region
        elif policy == "fallback":
            target = target or (region if not locations else "")
        elif policy != "explicit":
            raise ValueError(f"Unknown locale policy {policy!r}")
        terms_set = set(terms)
        anchors = terms_set - _MATCH_TERMS
        scores: dict[int, float] = defaultdict(float)
        for term in sorted(terms_set):
            idf = self._idf.get(term, 0.0)
            for idx, frequency in self._postings.get(term, ()):
                passage = self.passages[idx]
                # QA metadata says where the question came from. A passage mention says
                # what location it addresses. Wikipedia has only the latter.
                location = (passage.region or passage.locale) if policy == "source" else passage.locale
                if target and location != target:
                    if policy != "fallback" or locations or passage.region != target or passage.locale:
                        continue
                if passage.language != language and (
                    not self._wiki or not target or term not in anchors
                ):
                    continue
                scores[idx] += idf * 2.2 * frequency / (frequency + self._norms[idx])

        def eligible():
            for idx, score in scores.items():
                passage = self.passages[idx]
                if passage.source_id == exclude_id:
                    continue
                if not self._wiki:
                    passage_terms = self._question_tokens[idx]
                    shared = len(terms_set & passage_terms)
                    union = len(terms_set | passage_terms)
                    if self._questions[idx] == terms or (union and shared / union >= 0.85):
                        continue
                if passage.language != language:
                    score *= 0.75
                if category and passage.category == category:
                    score *= 1.15
                yield (-score, passage.source_id, idx)

        return [self.passages[idx] for _, _, idx in heapq.nsmallest(top_k, eligible())]

    def placebo(
        self, question: str, language: str, region: str, category: str | None,
        passages: list[Passage], *, top_k: int = 3,
    ) -> list[Passage]:
        """Match each passage to one numeric comparator with disjoint rare entity proxies."""
        query = _tokens(question)
        parsed_query = None if self._wiki else numeric_query(question, language)
        locations = _match_locales(" ".join(query))
        target = next(iter(locations)) if len(locations) == 1 else ""
        used = {passage.source_id for passage in passages}
        replacements = []
        topical_matches: Counter[int] = Counter()
        if self._wiki and target:
            for token in set(query) - _MATCH_TERMS:
                if token.isdecimal() or self._idf.get(token, 0.0) < 1.5:
                    continue
                for candidate_idx, _ in self._postings[token]:
                    topical_matches[candidate_idx] += 1
        for original in passages[:top_k]:
            idx = self._indices[original.source_id]
            count, has_year = self._numeric_signature[idx]
            parsed_original = self._numeric_queries[idx]
            if not self._wiki and not (count and parsed_original and parsed_query):
                continue
            shape = (parsed_original.relation, parsed_original.unit) if parsed_original else None
            if parsed_query and shape != (parsed_query.relation, parsed_query.unit):
                continue
            original_question = self._questions[idx]
            group = self._placebo_groups.get((
                original.language, original.category, shape,
            ), ())
            anchors = self._rare_anchors(original_question) if self._wiki else set()
            forbidden_locales = {locale for locale in (target, original.locale) if locale}
            if self._wiki and not target:
                continue
            original_length = self._lengths[idx]
            answer_length = len(original.answer)
            best = None
            for candidate_idx in group:
                candidate = self.passages[candidate_idx]
                if candidate.source_id in used:
                    continue
                if not self._wiki and self._numeric_signature[candidate_idx] != (count, has_year):
                    continue
                parsed_candidate = self._numeric_queries[candidate_idx]
                if parsed_candidate and (
                    set(parsed_candidate.entity) & set(parsed_query.entity)
                    or set(parsed_candidate.entity) & set(parsed_original.entity)
                ):
                    continue
                if forbidden_locales and (not candidate.locale or candidate.locale in forbidden_locales):
                    continue
                if not forbidden_locales and candidate.region != original.region:
                    continue
                topic_overlap = topical_matches.get(candidate_idx, 0)
                if self._wiki and not topic_overlap:
                    continue
                if anchors & self._question_tokens[candidate_idx]:
                    continue
                length_gap = abs(self._lengths[candidate_idx] - original_length) / max(original_length, 1)
                answer_gap = abs(len(candidate.answer) - answer_length) / max(answer_length, 1)
                if length_gap > 0.5 or answer_gap > 0.5:
                    continue
                match = (length_gap + answer_gap, -topic_overlap, candidate.source_id, candidate)
                if best is None or match[:3] < best[:3]:
                    best = match
            if best is not None:
                replacement = best[3]
                used.add(replacement.source_id)
                replacements.append(replacement)
        return replacements

    def _rare_anchors(self, terms: tuple[str, ...]) -> set[str]:
        # Exclude the high-document-frequency tail of each language through a fixed
        # corpus rarity cutoff. These anchors are lexical proxies, not entity labels.
        return {
            term for term in terms
            if term not in _MATCH_TERMS and not term.isdecimal() and self._idf.get(term, 0.0) >= 3.0
        }


def _load_jsonl(path: Path) -> tuple[list[dict], str]:
    digest = hashlib.sha256()
    rows = []
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            if line.strip():
                rows.append(json.loads(line))
    return rows, digest.hexdigest()
