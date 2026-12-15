from src.retrieval.evidence_replay import EvidenceIndex, Passage, locale_slice


def test_locale_filters_and_source_metadata_are_distinct():
    index = EvidenceIndex([
        Passage("When was the Majestic cinema in Kolkata founded?", "1950", "in", "en", "in", "cinema", "in"),
        Passage("When did Majestic cinema in Dhaka open?", "1964", "bd", "en", "in", "cinema", "bd"),
        Passage("When was the Majestic cinema founded?", "1980", "local", "en", "in", "cinema"),
    ])
    question = "When was Majestic cinema founded in Bangladesh?"
    assert locale_slice(question, "in") == "conflict"
    assert locale_slice("বাংলাদেশের প্রথম চলচ্চিত্র কোনটি?", "in") == "conflict"
    assert locale_slice("Cinema in India and Qatar", "in") == "ambiguous"
    assert {p.source_id for p in index.retrieve(question, "en", "in", policy="source")} == {"in", "bd", "local"}
    for policy in ("explicit", "fallback"):
        assert [p.source_id for p in index.retrieve(question, "en", "in", policy=policy)] == ["bd"]


def test_train_duplicates_audited_and_not_returned():
    question = "Did the Majestic cinema screen the first Bengali sound film in Bengal"
    index = EvidenceIndex([
        Passage(question.upper() + "?", "One", "a", "en", "in"),
        Passage(question + " first", "Two", "b", "en", "in"),
        Passage(question + " yesterday", "Two", "c", "en", "in"),
        Passage("Majestic cinema film schedule", "Three", "d", "en", "in"),
    ])
    assert index.train_overlap(question, "en") == "exact"
    assert index.train_overlap(question + " today", "en") == "near"
    assert index.train_overlap(question, "as") == "none"
    assert [p.source_id for p in index.retrieve(question, "en", "in")] == ["d"]


def test_numeric_placebo_matches_relation_and_changes_entity():
    original = Passage("Which year was Majestic Cinema founded?", "1964", "a", "en", "in", "cinema")
    index = EvidenceIndex([
        original,
        Passage("In what year was Imperial Hall founded?", "1975", "b", "en", "in", "cinema"),
        Passage("In what year was Imperial Hall opened?", "1976", "c", "en", "in", "cinema"),
        Passage("When was Majestic Cinema established?", "1964", "d", "en", "in", "cinema"),
    ])
    result = index.placebo("When was Majestic Cinema established?", "en", "in", "cinema", [original])
    assert [p.source_id for p in result] == ["b"]
