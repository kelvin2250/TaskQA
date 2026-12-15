"""Replay conservative numeric selection on an unchanged pool of model drafts."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import re
import unicodedata
from typing import Protocol, Sequence

from src.eda.run_eda import script_ok


@dataclass(frozen=True)
class Evidence:
    question: str
    answer: str
    source_id: str


class EvidencePassage(Protocol):
    @property
    def question(self) -> str: ...

    @property
    def answer(self) -> str: ...

    @property
    def source_id(self) -> str: ...


@dataclass(frozen=True)
class Decision:
    answer: str
    reason: str
    value: str | None = None
    source_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class NumericQuery:
    relation: str
    entity: tuple[str, ...]
    unit: tuple[str, ...]


_YEAR_QUERY = {
    "en": ("in which year", "in what year", "which year", "what year", "when"),
    "bn": ("কত সালে", "কোন সালে", "কোন বছরে", "কত সনে", "কখন"),
    "as": ("কোন চনত", "কিমান চনত", "কোন বছৰত", "কেতিয়া"),
    "hi": ("किस वर्ष", "किस साल", "कौन से वर्ष", "कौन से साल", "कब"),
}
_COUNT_QUERY = {
    "en": ("how many",),
    "bn": ("কতগুলো", "কয়টি", "কতগুলি", "কতজন", "কয়জন", "কতটি", "কত"),
    "as": ("কিমানগৰাকী", "কিমানখন", "কিমানজন", "কিমানটা", "কিমান"),
    "hi": ("कितने", "कितनी", "कितना"),
}
_WRAPPERS = {
    "en": "the a an did does do is was were has have had been be are there of in on at for to".split(),
    "bn": "কি কী হয় হয়েছিল হয়েছে হয়েছিলো হয়েছিলে আছে ছিল হলো হল রয়েছে মধ্যে এর মোট".split(),
    "as": "কি কী হয় হৈছিল হৈছে আছে আছিল থাকে মুঠ".split(),
    "hi": "क्या है हैं था थी थे हुए हुई हुआ में की का के को से गया गई गए किया कुल".split(),
}
_YEAR_UNITS = {
    "en": "year in ad ce".split(),
    "bn": "সাল সালে সালের সনে সন খ্রিস্টাব্দ খ্রিস্টাব্দে".split(),
    "as": "চন চনত চনৰ খ্ৰীষ্টাব্দ খ্ৰীষ্টাব্দত".split(),
    "hi": "साल सन सन् वर्ष ईस्वी ईसवी में".split(),
}
_MONTHS = {
    "en": "january february march april may june july august september october november december".split(),
    "bn": "জানুয়ারি ফেব্রুয়ারি মার্চ এপ্রিল মে জুন জুলাই আগস্ট সেপ্টেম্বর অক্টোবর নভেম্বর ডিসেম্বর".split(),
    "as": "জানুৱাৰী ফেব্ৰুৱাৰী মাৰ্চ এপ্ৰিল মে জুন জুলাই আগষ্ট ছেপ্টেম্বৰ অক্টোবৰ নৱেম্বৰ ডিচেম্বৰ".split(),
    "hi": "जनवरी फ़रवरी फरवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split(),
}
_CLASSIFIERS = {"en": (), "bn": ("টি", "টা", "জন", "খানা"), "as": ("টা", "খন", "জন", "গৰাকী"), "hi": ()}
_YEAR_RELATIONS = {
    "en": {
        "foundation": ("establish", "established", "founded", "founded on", "set up"),
        "birth": ("born", "birth"),
        "death": ("die", "died", "death", "pass away", "passed away"),
        "release": ("released", "release", "published", "publish"),
        "opening": ("inaugurated", "inaugurate", "opened", "open"), "signature": ("signed", "sign"),
        "start": ("began", "begin", "started", "start"),
    },
    "bn": {
        "foundation": ("প্রতিষ্ঠিত", "প্রতিষ্ঠা"), "birth": ("জন্ম",),
        "death": ("মৃত্যু", "মারা যান"), "release": ("প্রকাশিত", "প্রকাশ", "মুক্তি"),
        "opening": ("উদ্বোধন",), "start": ("শুরু",), "signature": ("স্বাক্ষরিত", "স্বাক্ষর"),
    },
    "as": {
        "foundation": ("প্ৰতিষ্ঠা", "প্ৰতিষ্ঠিত"), "birth": ("জন্ম",),
        "death": ("মৃত্যু",), "release": ("প্ৰকাশ", "প্ৰকাশিত", "মুক্তি"),
        "opening": ("উদ্বোধন",), "start": ("আৰম্ভ",), "signature": ("স্বাক্ষৰিত", "স্বাক্ষৰ"),
    },
    "hi": {
        "foundation": ("स्थापित", "स्थापना"), "birth": ("जन्म",),
        "death": ("मृत्यु", "निधन"), "release": ("रिलीज", "प्रकाशित", "प्रकाशन"),
        "opening": ("उद्घाटन",), "start": ("शुरू", "आरंभ", "प्रारंभ"),
        "signature": ("हस्ताक्षरित", "हस्ताक्षर"),
    },
}
# A count selector does not convert quantities with dimensions, currencies, or scales.
_NON_COUNT_UNITS = frozenset("""
    percent percentage kilometre kilometer mile metre meter kg kilogram gram litre liter
    taka rupee dollar million billion lakh crore hour minute second day month year acre
    শতাংশ ভাগ বছর মাস দিন ঘন্টা ঘণ্টা কিলোমিটার মিটার মাইল গ্রাম কেজি লিটার টাকা লক্ষ লাখ কোটি
    শতাংশ বছৰ মাহ দিন ঘণ্টা কিলোমিটাৰ মিটাৰ মাইল গ্ৰাম লিটাৰ টকা লাখ কোটি
    प्रतिशत फीसदी वर्ष साल दिन महीने घंटा किलोमीटर मीटर मील किलो ग्राम लीटर रुपए रुपये लाख करोड़
""".split())
_UNSUPPORTED_MODIFIERS = frozenset("""
    about approx approximately around roughly least most more less between almost nearly over under
    bc bce decades decade century centuries
    প্রায় প্রায় আনুমানিক বেশি কম অধিক খ্রিস্টপূর্ব শতাব্দী দশক
    প্ৰায় প্ৰায় আনুমানিক অধিক কম খ্ৰীষ্টপূৰ্ব দশক
    लगभग करीब अनुमानित अधिक कम ईसापूर्व शताब्दी दशक
""".split())
_NUMBER = re.compile(r"(?<![0-9])(?:[0-9]{1,3}(?:,[0-9]{2})*,[0-9]{3}|[0-9]+)(?:\.[0-9]+)?(?![0-9])")
_CLAUSE_BOUNDARY = re.compile(r"(?<!\d)[.!?;।\n]|[.!?;।\n](?!\d)")
_RANGE_CONNECTORS = frozenset("to through or and থেকে পর্যন্ত বা অথবা লৈ বা से तक या और".split())
_NUMBER_PUNCTUATION = ("-", "−", "–", "—", "/", "%", "+", "$", "₹", "৳")
_NEGATION = frozenset("not never no নয় না নাছিল নহয় नहीं नही न".split())
_COUNT_PREDICATES = {
    "en": ("has", "have", "contains", "consists of", "comprises", "includes"),
    "bn": ("আছে", "রয়েছে", "নিয়ে গঠিত"),
    "as": ("আছে", "গঠিত"),
    "hi": ("है", "हैं", "शामिल हैं"),
}


def _normalize(text: str) -> str:
    return "".join(
        str(unicodedata.decimal(char)) if char.isdecimal() else char
        for char in unicodedata.normalize("NFKC", text).casefold()
        if unicodedata.category(char) != "Cf"
    )


def _tokens(text: str) -> tuple[str, ...]:
    # Python's \w splits Indic graphemes at combining signs.
    letters = (char if unicodedata.category(char)[0] in "LMN" else " " for char in text)
    return tuple("".join(letters).split())


def _find(tokens: tuple[str, ...], phrase: tuple[str, ...]) -> int | None:
    return next((i for i in range(len(tokens)) if tokens[i:i + len(phrase)] == phrase), None)


def _markers(tokens: tuple[str, ...], options: Sequence[str]) -> list[tuple[int, int]]:
    matches = []
    for option in options:
        phrase = _tokens(_normalize(option))
        start = _find(tokens, phrase)
        if start is not None:
            matches.append((start, start + len(phrase)))
    return matches


def _unit_token(token: str, language: str) -> str:
    if language == "en":
        # Admit common singular/plural variants within the requested unit phrase.
        if token.endswith("ies") and len(token) > 4:
            return token[:-3] + "y"
        if token.endswith("s") and not token.endswith(("ss", "us", "is")) and len(token) > 3:
            return token[:-1]
    return token


def numeric_query(question: str, language: str) -> NumericQuery | None:
    """Parse a supported question into a literal mention, relation, and answer unit."""
    if language not in _YEAR_QUERY or question.count("?") > 1:
        return None
    tokens = _tokens(_normalize(question))
    wrappers = frozenset(_normalize(token) for token in _WRAPPERS[language])
    year = _markers(tokens, _YEAR_QUERY[language])
    count = _markers(tokens, _COUNT_QUERY[language])
    if year and count:
        return None
    if year:
        start, end = max(year, key=lambda span: span[1] - span[0])
        remaining = tokens[:start] + tokens[end:]
        relations = {
            name: _markers(remaining, phrases) for name, phrases in _YEAR_RELATIONS[language].items()
        }
        relations = {name: spans for name, spans in relations.items() if spans}
        if len(relations) != 1:
            return None
        relation, spans = next(iter(relations.items()))
        start, end = max(spans, key=lambda span: span[1] - span[0])
        entity = tuple(token for token in remaining[:start] + remaining[end:] if token not in wrappers)
        return NumericQuery(relation, entity, ("year",)) if entity else None
    if count:
        start, end = max(count, key=lambda span: span[1] - span[0])
        # Extract the contiguous requested noun phrase before the first grammatical boundary.
        unit_end = next((i for i in range(end, len(tokens)) if tokens[i] in wrappers), len(tokens))
        unit = tuple(_unit_token(token, language) for token in tokens[end:unit_end])
        entity = tuple(token for token in tokens[:start] + tokens[unit_end:] if token not in wrappers)
        if entity and 1 <= len(unit) <= 4 and not _NON_COUNT_UNITS.intersection(unit):
            return NumericQuery("count", entity, unit)
    return None


def _value(match: re.Match) -> str:
    return match.group().replace(",", "")


def _standalone_date(before: tuple[str, ...], after: tuple[str, ...], language: str) -> bool:
    numeric_glue = {"en": {"on", "in", "st", "nd", "rd", "th"}, "bn": {"ই", "এ", "শে", "রা"},
                    "as": {"ৰ", "তাৰিখে"}, "hi": {"को", "की"}}
    dates = tuple(token for token in before + after
                  if token not in numeric_glue[language] and token not in _YEAR_UNITS[language])
    months = frozenset(_normalize(token) for token in _MONTHS[language])
    return (len(dates) == 2 and sum(token in months for token in dates) == 1
            and any(token.isdecimal() and 1 <= int(token) <= 31 for token in dates))


def _bound_values(answer: str, query: NumericQuery, language: str) -> set[str]:
    normalized = _normalize(answer)
    values = set()
    for match in _NUMBER.finditer(normalized):
        value = _value(match)
        if not value.isdecimal():
            continue
        left, right = normalized[:match.start()], normalized[match.end():]
        if left.rstrip().endswith(_NUMBER_PUNCTUATION) or right.lstrip().startswith(_NUMBER_PUNCTUATION):
            continue
        if left and left[-1].isalnum():
            continue
        before, after = _tokens(left), _tokens(right)
        if _UNSUPPORTED_MODIFIERS.intersection(before[-2:] + after[:2]):
            continue
        clause_left = _tokens(_CLAUSE_BOUNDARY.split(left)[-1])
        clause_right = _tokens(_CLAUSE_BOUNDARY.split(right)[0])
        if _NEGATION.intersection(clause_left + clause_right):
            continue
        if len(before) >= 2 and before[-2].isdecimal() and before[-1] in _RANGE_CONNECTORS:
            continue
        if len(after) >= 2 and after[1].isdecimal() and after[0] in _RANGE_CONNECTORS:
            continue
        if after[:1] and after[0].isdecimal() and "," in right[:2]:
            continue
        bare = not before and not after
        if query.relation == "count":
            if after and after[0] in _CLASSIFIERS[language]:
                after = after[1:]
                bare = not before and not after
            observed_unit = tuple(_unit_token(token, language) for token in after[:len(query.unit)])
            if bare or observed_unit == query.unit:
                following = after[len(query.unit):len(query.unit) + 1]
                if not _NON_COUNT_UNITS.intersection(following):
                    values.add(str(int(value)))
            continue
        if len(value) != 4 or not 1000 <= int(value) <= 2099:
            continue
        if _standalone_date(before, after, language):
            values.add(value)
            continue
        if right.lstrip().startswith(","):
            right = right.split(",", 1)[0]
        before = _tokens(_CLAUSE_BOUNDARY.split(left)[-1])
        after = _tokens(_CLAUSE_BOUNDARY.split(right)[0])
        markers = _YEAR_UNITS[language]
        # A preposition alone is insufficient if the number directly modifies a noun.
        followed_by_year = bool(after and after[0] in markers and after[0] not in {"in", "में"})
        matched_relation = bool(_markers(before[-6:] + after[:6], _YEAR_RELATIONS[language][query.relation]))
        entity_near = _find(before[-12:] + after[:12], query.entity) is not None
        terminal = not after
        close_prefix = bool(before and before[-1] in markers)
        only_year = (followed_by_year and not before and len(after) == 1) or (
            close_prefix and terminal and len(before) == 1
        ) or (language == "hi" and not before and after == ("में",))
        if bare or only_year:
            values.add(value)
        elif matched_relation and entity_near and (followed_by_year or (close_prefix and terminal)):
            values.add(value)
    return values


def _candidate_values(candidates: Sequence[str], query: NumericQuery, language: str) -> dict[str, list[str]]:
    by_value = defaultdict(list)
    for candidate in candidates:
        if not script_ok(candidate, language) and not re.fullmatch(r"[0-9,.।\s]+", _normalize(candidate)):
            continue
        values = _bound_values(candidate, query, language)
        if len(values) == 1:
            by_value[next(iter(values))].append(candidate)
    return dict(by_value)


def is_numeric_disagreement(question: str, language: str, candidates: Sequence[str], baseline: str) -> bool:
    query = numeric_query(question, language)
    return baseline in candidates and query is not None and len(_candidate_values(candidates, query, language)) >= 2


def _choose(baseline: str, candidates: dict[str, list[str]], scores: Counter, reason: str,
            source_ids: dict[str, list[str]] | None = None) -> Decision:
    ranked = scores.most_common(2)
    if not ranked or (len(ranked) == 2 and ranked[0][1] == ranked[1][1]):
        return Decision(baseline, "ambiguous_or_absent_support")
    value = ranked[0][0]
    sources = tuple(source_ids[value]) if source_ids else ()
    if baseline in candidates[value]:
        return Decision(baseline, "baseline_supported", value, sources)
    return Decision(candidates[value][0], reason, value, sources)


def _grounded(query: NumericQuery, language: str, passages: Sequence[EvidencePassage],
              candidate_values: dict[str, list[str]], baseline: str) -> Decision:
    support = defaultdict(list)
    for passage in passages:
        source_query = numeric_query(passage.question, language)
        if source_query != query:
            continue
        values = _bound_values(passage.answer, source_query, language)
        for value in values:
            if passage.source_id not in support[value]:
                support[value].append(passage.source_id)
    if len(support) != 1 or next(iter(support)) not in candidate_values:
        return Decision(baseline, "conflicting_or_unusable_evidence" if support else "no_bound_evidence")
    return _choose(baseline, candidate_values, Counter(support.keys()), "supported_value", support)


def select_numeric(question: str, language: str, candidates: Sequence[str], baseline: str,
                   evidence: Sequence[EvidencePassage] = (), placebo: Sequence[EvidencePassage] = (),
                   ) -> dict[str, Decision]:
    """Select existing drafts only. The arguments carry no reference answers."""
    decisions = {"mbr": Decision(baseline, "cached_mbr")}
    query = numeric_query(question, language)
    by_value = _candidate_values(candidates, query, language) if query else {}
    if baseline not in candidates:
        raise ValueError("Cached MBR answer must appear in the original candidate pool")
    if query is None or len(by_value) < 2:
        decisions.update({key: Decision(baseline, "no_numeric_disagreement")
                          for key in ("vote", "frequency", "grounded", "placebo")})
        return decisions
    vote = Counter({value: len(drafts) for value, drafts in by_value.items()})
    frequency = Counter(str(int(value)) for passage in evidence
                        for match in _NUMBER.finditer(_normalize(passage.answer))
                        if (value := _value(match)).isdecimal() and str(int(value)) in by_value)
    decisions["vote"] = _choose(baseline, by_value, vote, "candidate_vote")
    decisions["frequency"] = _choose(baseline, by_value, frequency, "passage_frequency")
    decisions["grounded"] = _grounded(query, language, evidence, by_value, baseline)
    decisions["placebo"] = _grounded(query, language, placebo, by_value, baseline)
    return decisions


def _wiki_values(passage: EvidencePassage, query: NumericQuery, language: str) -> set[str]:
    # In Wikipedia passages, question and answer hold the original page title and paragraph.
    title = _tokens(_normalize(passage.question))
    if title != query.entity:
        return set()
    predicates = (_COUNT_PREDICATES[language] if query.relation == "count"
                  else _YEAR_RELATIONS[language][query.relation])
    values = set()
    for clause in _CLAUSE_BOUNDARY.split(_normalize(passage.answer)):
        tokens = _tokens(clause)
        if tokens[:len(title)] != title:
            continue
        # Exact title in subject position plus an affirmative same-clause predicate.
        remainder = tokens[len(title):]
        span = _markers(remainder, predicates)
        if not span:
            continue
        if language == "en" and query.relation == "count":
            at_subject = (end for start, end in span if start == 0)
            end = next(at_subject, None)
            if end is None or not remainder[end:]:
                continue
            after_predicate = remainder[end:]
            if after_predicate[:3] == ("a", "total", "of"):
                after_predicate = after_predicate[3:]
            if not after_predicate or not after_predicate[0].isdecimal():
                continue
        values.update(_bound_values(clause, query, language))
    return values


def select_wiki_numeric(question: str, language: str, candidates: Sequence[str], baseline: str,
                        evidence: Sequence[EvidencePassage], placebo: Sequence[EvidencePassage],
                        ) -> dict[str, Decision]:
    """Apply the same numeric intervention to article titles and paragraphs."""
    if baseline not in candidates:
        raise ValueError("Cached MBR answer must appear in the original candidate pool")
    query = numeric_query(question, language)
    by_value = _candidate_values(candidates, query, language) if query else {}
    if query is None or len(by_value) < 2:
        return {key: Decision(baseline, "no_numeric_disagreement") for key in ("wiki_grounded", "wiki_placebo")}
    result = {}
    for key, passages in (("wiki_grounded", evidence), ("wiki_placebo", placebo)):
        support = defaultdict(list)
        for passage in passages:
            for value in _wiki_values(passage, query, language):
                if passage.source_id not in support[value]:
                    support[value].append(passage.source_id)
        if len(support) == 1 and next(iter(support)) in by_value:
            result[key] = _choose(baseline, by_value, Counter(support.keys()), "supported_value", support)
        else:
            reason = "conflicting_or_unusable_evidence" if support else "no_bound_evidence"
            result[key] = Decision(baseline, reason)
    return result
