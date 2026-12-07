"""Geo-cultural & category-conditioned prompt builders for BLP-2027 Task 2."""

from __future__ import annotations

LANGUAGE_NAMES = {
    "bn": "Bangla",
    "en": "English",
    "as": "Assamese",
    "hi": "Hindi",
}

REGION_PERSONA = {
    ("bn", "bd"): "Bangla for Dhaka, Bangladesh (use Bangladeshi conventions, BDT, local institutions such as NID/DIP/BRTA)",
    ("bn", "in"): "Bangla for Kolkata, West Bengal, India (use Indian/West Bengal conventions, INR, Aadhaar/Passport Seva)",
    ("en", "bd"): "English for Dhaka, Bangladesh (localized to Bangladeshi everyday life, laws, and institutions)",
    ("en", "qa"): "English for Doha, Qatar (localized to Qatari laws, QAR, MOI/Metrash2/Hukoomi, Middle East Gulf context)",
    ("as", "in"): "Assamese for Assam, India (strictly use Assamese orthography including ৰ and ৱ, avoiding Bangla spelling)",
    ("hi", "in"): "Hindi for Delhi, India (natural everyday Delhi Devanagari register, INR, ASCII digits, Purna Viram ।)",
}


def get_region_persona(lang: str, region: str) -> str:
    return REGION_PERSONA.get(
        (lang, region),
        f"{LANGUAGE_NAMES.get(lang, lang)} (region: {region})",
    )


def build_geo_cultural_prompt(
    row: dict,
    exemplars: list[dict] | None = None,
    passages: list[str] | None = None,
) -> list[dict[str, str]]:
    """Build chat messages conditioned explicitly on (lang, region, category) + optional few-shots & RAG."""
    lang = row["lang"]
    region = row["region"]
    category = row["category"]
    persona = get_region_persona(lang, region)

    system_msg = (
        f"You are a knowledgeable native local expert answering in {persona}. "
        f"Topic: {category}. "
        "Provide an accurate, direct, and concise plain-text prose answer in the exact same "
        "language and script as the question. Do NOT use Markdown formatting (**bold**, bullets, "
        "headings) or conversational filler."
    )

    user_parts: list[str] = []
    if exemplars:
        ex_lines = []
        for idx, ex in enumerate(exemplars, start=1):
            ex_lines.append(f"Example {idx}:\nQ: {ex['question']}\nA: {ex['answer']}")
        user_parts.append("Similar local Q&A examples:\n" + "\n\n".join(ex_lines))

    if passages:
        ev_lines = [f"[{i}] {p.strip()}" for i, p in enumerate(passages, start=1) if p.strip()]
        if ev_lines:
            user_parts.append("Reference local snippets:\n" + "\n".join(ev_lines))

    user_parts.append(
        f"Language: {LANGUAGE_NAMES.get(lang, lang)} | Region: {region} | Category: {category}\n"
        f"Question: {row['question']}"
    )

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]
