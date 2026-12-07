"""Build compact, high-signal, zero-leakage 4-language Wikipedia Cultural RAG corpus (v2).

Outputs:
  - d:/TaskQA/data_rag/wiki_cultural_4lang.jsonl (< 110 MB uncompressed)
  - d:/TaskQA/data_rag/BUILD_MANIFEST.json

Strict Zero-Leakage Guarantee:
  - Reads ONLY d:/TaskQA/external/blp27_task2/data/train/all.jsonl for topical vocabulary scoring.
  - NEVER touches data/dev/, data/dev_test/, or sealed_dev_test/.
"""

from __future__ import annotations

import collections
import gc
import hashlib
import json
import math
import re
import shutil
import tempfile
import time
import tracemalloc
import unicodedata
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
import regex

ROOT = Path(r"d:\TaskQA")
TRAIN_JSONL = ROOT / "external" / "blp27_task2" / "data" / "train" / "all.jsonl"
OUT_DIR = ROOT / "data_rag"
OUT_JSONL = OUT_DIR / "wiki_cultural_4lang.jsonl"
OUT_MANIFEST = OUT_DIR / "BUILD_MANIFEST.json"

# Hard safety assertions against data leakage
assert "train" in TRAIN_JSONL.parts and "dev" not in TRAIN_JSONL.parts and "dev_test" not in TRAIN_JSONL.parts

ASSAMESE_ONLY = {"\u09F0", "\u09F1"}
EXPECTED_SCRIPT = {"bn": "BENGALI", "as": "BENGALI", "hi": "DEVANAGARI", "en": "LATIN"}

HF_SHARD_SOURCES = {
    "as": [
        "https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/20231101.as/train/0.parquet",
    ],
    "bn": [
        "https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/20231101.bn/train/0.parquet",
        "https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/20231101.bn/train/1.parquet",
    ],
    "hi": [
        "https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/20231101.hi/train/0.parquet",
        "https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/20231101.hi/train/1.parquet",
    ],
    "en": [
        "https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/20231101.simple/train/0.parquet",
        "https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/20231101.en/train/0.parquet",
        "https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/20231101.en/train/1.parquet",
        "https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/20231101.en/train/2.parquet",
    ],
}

TARGET_COUNTS = {
    "as": None,   # Keep ALL clean Assamese encyclopedic article leads (target 8,000-14,000)
    "bn": 22000,
    "hi": 22000,
    "en": 22000,
}

WORD_BOUNDS = {
    "as": (10, 68),
    "bn": (12, 62),
    "hi": (12, 62),
    "en": (15, 62),
}

# Stopwords, interrogatives & generic Wikipedia meta-words excluded from unigram topical overlap
STOPWORDS = {
    "bn": {
        "এবং", "ও", "বা", "কি", "কী", "কে", "কার", "কাকে", "কেন", "কখন", "কোথায়", "কত", "কোন", "কোনটি",
        "কোনগুলো", "কিভাবে", "কীভাবে", "হয়", "হল", "হলো", "হয়েছে", "হবে", "হতে", "হয়ে", "হিসেবে", "হয়নি",
        "করে", "করা", "করেন", "করতে", "করার", "করেছে", "করেছেন", "ছিল", "ছিলেন", "আছে", "নেই", "থাকে", "থাকা",
        "থেকে", "জন্য", "এর", "এই", "সেই", "ওই", "একটি", "এক", "একজন", "এটি", "এটা", "তার", "তাদের", "তিনি",
        "যারা", "যা", "যে", "যদি", "যায়", "যেতে", "মধ্যে", "সাথে", "সঙ্গে", "দ্বারা", "দিয়ে", "নিয়ে", "পর", "পরে",
        "আগে", "উপর", "নিচে", "কাছে", "বলে", "বলা", "বলতে", "পারে", "পারেন", "যাবে", "সালে", "সালের", "সাল",
        "খুব", "অনেক", "সব", "সবচেয়ে", "প্রথম", "প্রধান", "বিভিন্ন", "অন্য", "অন্যান্য", "কিছু", "কোনো", "প্রতি",
        "দুই", "তিন", "চার", "পাঁচ", "নাম", "ধরনের", "ভাবে", "ক্ষেত্রে", "সময়", "দিন", "বছর", "মাস", "কাজ", "ব্যবহার",
        "অবস্থিত", "পরিচিত", "অন্তর্গত", "অনুষ্ঠিত", "প্রদান", "স্থাপিত", "প্রতিষ্ঠিত", "বিভাগ", "বিভাগের", "দল",
    },
    "hi": {
        "है", "हैं", "था", "थी", "थे", "हो", "होता", "होती", "होते", "होना", "होने", "हुआ", "हुई", "हुए", "गया", "गई", "गए",
        "में", "के", "का", "की", "को", "से", "पर", "और", "या", "तथा", "एवं", "कि", "जो", "जिस", "जिसे", "जिन", "जिसका",
        "जिसकी", "जिसके", "यह", "वह", "ये", "वे", "इस", "उस", "इन", "उन", "इसका", "इसकी", "इसके", "उसका", "उनके",
        "एक", "दो", "तीन", "चार", "पांच", "क्या", "क्यों", "कब", "कहाँ", "कहां", "कैसे", "कौन", "कितना", "कितनी", "कितने",
        "किस", "किसे", "किसका", "लिए", "साथ", "द्वारा", "बाद", "पहले", "तक", "भी", "ही", "तो", "नहीं", "ना", "मत",
        "जाता", "जाती", "जाते", "जाना", "जाने", "करता", "करती", "करते", "करना", "करने", "किया", "किये", "किए", "कर",
        "सकता", "सकती", "सकते", "चाहिए", "वाला", "वाली", "वाले", "सबसे", "बहुत", "अधिक", "कम", "कुछ", "सभी", "सब",
        "अन्य", "कई", "प्रत्येक", "अपना", "अपनी", "अपने", "कहा", "कहते", "नाम", "प्रकार", "तरह", "रूप", "समय", "वर्ष",
        "साल", "दिन", "महीने", "प्रमुख", "मुख्य", "प्रथम", "पहला", "पहली", "सा", "सी", "समझते", "अर्थ", "मतलब",
        "स्थित", "शामिल", "दौरान", "आधार", "अनुसार", "टीम", "अंतरराष्ट्रीय", "अंतर्राष्ट्रीय", "राष्ट्रीय", "क्षेत्र", "भाग",
    },
    "en": {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "am", "have", "has", "had", "having",
        "do", "does", "did", "doing", "done", "can", "could", "will", "would", "shall", "should", "may", "might", "must",
        "of", "in", "to", "for", "with", "on", "at", "from", "by", "about", "as", "into", "like", "through", "after",
        "over", "between", "out", "against", "during", "without", "before", "under", "around", "among", "within", "along",
        "and", "or", "but", "if", "because", "while", "when", "where", "how", "what", "which", "who", "whom", "whose", "why",
        "this", "that", "these", "those", "it", "its", "they", "them", "their", "he", "him", "his", "she", "her", "we", "us",
        "our", "you", "your", "i", "me", "my", "no", "not", "nor", "only", "own", "same", "so", "than", "too", "very", "just",
        "more", "most", "other", "some", "such", "any", "all", "both", "each", "few", "many", "much", "several", "one", "two",
        "three", "four", "five", "first", "second", "new", "old", "good", "best", "high", "well", "way", "use", "used", "using",
        "make", "made", "get", "got", "take", "taken", "know", "known", "called", "also", "there", "here", "then", "now",
        "time", "year", "years", "day", "days", "people", "type", "types", "part", "name", "named", "mean", "means", "work",
        "national", "international", "world", "team", "club", "record", "major", "page", "list", "ranking", "united", "states",
        "state", "country", "city", "town", "place", "system", "group", "number", "general", "public", "official", "based",
    },
}

# Primary Target-Slice Geographies (Subtask 2B: as_in, bn_bd, bn_in, hi_in, en_qa, en_bd)
REGIONAL_ANCHORS = {
    "bn": {
        "বাংলাদেশ", "বাংলাদেশের", "বাংলাদেশে", "ঢাকা", "ঢাকার", "চট্টগ্রাম", "সিলেট", "রাজশাহী", "খুলনা",
        "বরিশাল", "রংপুর", "ময়মনসিংহ", "কুমিল্লা", "কক্সবাজার", "সুন্দরবন", "পদ্মা", "মেঘনা", "যমুনা",
        "পশ্চিমবঙ্গ", "পশ্চিমবঙ্গের", "কলকাতা", "কলকাতার", "দার্জিলিং", "শান্তিনিকেতন", "ভারত", "ভারতের", "ভারতে",
        "বাঙালি", "বাংলা", "বঙ্গ", "আসাম", "ত্রিপুরা",
    },
    "hi": {
        "भारत", "भारतीय", "दिल्ली", "मुंबई", "कोलकाता", "चेन्नई", "बेंगलुरु", "हैदराबाद", "वाराणसी", "अयोध्या",
        "जयपुर", "आगरा", "मथुरा", "हरिद्वार", "ऋषिकेश", "बिहार", "राजस्थान", "पंजाब", "हरियाणा", "उत्तराखंड",
        "हिमाचल", "गुजरात", "महाराष्ट्र", "कश्मीर", "केरल", "असम", "बंगाल", "गंगा", "यमुना", "हिमालय",
    },
    "en": {
        # High-priority Qatar/Gulf/Arab & Bangladesh/Bengal/South-Asia anchors for en_qa + en_bd
        "qatar", "qatari", "doha", "lusail", "wakrah", "khor", "rayyan", "dukhan", "mesaieed", "zubara",
        "arab", "arabic", "arabia", "arabian", "bedouin", "riyal", "kafala", "aljazeera", "hamad", "waqif", "katara",
        "bangladesh", "bangladeshi", "dhaka", "chittagong", "chattagram", "sylhet", "rajshahi", "khulna",
        "barisal", "rangpur", "mymensingh", "sundarbans", "bengal", "bengali", "kolkata", "assam", "assamese",
        "taka", "jamdani", "hilsa", "ekushey", "boishakh", "pohela", "padma", "grameen", "rohingya",
    },
}

SECONDARY_REGIONAL_EN = {
    "india", "indian", "delhi", "mumbai", "south", "asia", "asian", "pakistan", "nepal", "kuwait", "bahrain",
    "oman", "emirates", "dubai", "abu", "dhabi", "saudi", "mecca", "medina", "persian", "gulf",
}

CULTURAL_KEYWORDS = {
    "bn": {
        "উৎসব", "পহেলা", "বৈশাখ", "একুশে", "মুক্তিযুদ্ধ", "স্বাধীনতা", "ঈদ", "পূজা", "দুর্গাপূজা", "রমজান", "ইসলাম",
        "হিন্দু", "বৌদ্ধ", "খ্রিস্টান", "মসজিদ", "মন্দির", "খাবার", "রন্ধনশৈলী", "ভাত", "ইলিশ", "মাছ", "পিঠা", "বিরিয়ানি",
        "মিষ্টি", "রসগোল্লা", "দই", "চা", "পোশাক", "শাড়ি", "জামদানি", "লুঙ্গি", "পাঞ্জাবি", "সাহিত্য", "কবিতা", "উপন্যাস",
        "রবীন্দ্রনাথ", "নজরুল", "সংগীত", "গান", "নৃত্য", "ঐতিহ্য", "সংস্কৃতি", "ইতিহাস", "ক্রিকেট", "ফুটবল", "অলিম্পিক",
        "খেলা", "পাসপোর্ট", "ভিসা", "নাগরিকত্ব", "পরিচয়পত্র", "সংবিধান", "আইন", "ব্যাংক", "টাকা", "রুপি", "শিক্ষা",
        "বিশ্ববিদ্যালয়", "আবহাওয়া", "মৌসুমী", "বর্ষা", "ঘূর্ণিঝড়", "উদ্ভিদ", "গাছ", "ফল", "ফুল", "আম", "কাঁঠাল", "পাট",
        "প্রাণী", "পাখি", "বাঘ", "নদী", "পর্যটন",
    },
    "hi": {
        "त्योहार", "पर्व", "उत्सव", "दिवाली", "दीपावली", "होली", "दशहरा", "नवरात्रि", "ईद", "रक्षाबंधन", "संक्रांति",
        "कुम्भ", "छठ", "गणेश", "जन्माष्टमी", "बैसाखी", "ओणम", "पोंगल", "हिन्दू", "हिंदू", "इस्लाम", "मुस्लिम", "सिख",
        "बौद्ध", "जैन", "मंदिर", "मस्जिद", "गुरुद्वारा", "वेद", "उपनिषद", "रामायण", "महाभारत", "गीता", "योग", "आयुर्वेद",
        "इतिहास", "संस्कृति", "परंपरा", "लोक", "संगीत", "नृत्य", "कथक", "भरतनाट्यम", "भोजन", "व्यंजन", "मिठाई", "मसाला",
        "रोटी", "चावल", "दाल", "चाय", "परिधान", "साड़ी", "कुर्ता", "धोती", "पगड़ी", "क्रिकेट", "ओलंपिक", "हॉकी",
        "कबड्डी", "कुश्ती", "साहित्य", "कविता", "हिन्दी", "संस्कृत", "उर्दू", "भाषा", "शिक्षा", "विश्वविद्यालय", "संविधान",
        "कानून", "संसद", "पासपोर्ट", "वीज़ा", "वीजा", "आधार", "नागरिकता", "बैंक", "रुपया", "अर्थव्यवस्था", "मौसम",
        "मानसून", "ऋतु", "पौधा", "वृक्ष", "फल", "फूल", "आम", "तुलसी", "नीम", "पशु", "पक्षी", "बाघ", "मोर", "हाथी", "पर्यटन",
    },
    "en": {
        "islam", "islamic", "muslim", "muslims", "quran", "ramadan", "eid", "hajj", "umrah", "mosque", "halal",
        "sharia", "imam", "prayer", "fasting", "zakat", "hindu", "hinduism", "buddhism", "festival", "holiday",
        "tradition", "traditional", "culture", "cultural", "custom", "heritage", "wedding", "marriage", "cuisine",
        "food", "dish", "drink", "rice", "bread", "spice", "tea", "coffee", "dates", "biryani", "curry", "kabsa",
        "machboos", "majboos", "shawarma", "falafel", "hummus", "karak", "pitha", "dessert", "fruit", "mango",
        "jackfruit", "plant", "tree", "flower", "herb", "animal", "bird", "camel", "falcon", "oryx", "tiger",
        "clothing", "dress", "garment", "sari", "abaya", "thobe", "thawb", "keffiyeh", "ghutra", "hijab", "henna",
        "olympics", "cricket", "fifa", "passport", "visa", "residency", "immigration", "citizenship", "embassy",
        "constitution", "currency", "monsoon", "desert", "climate", "literature", "poetry",
    },
}

_FAST_TOKEN_RE = regex.compile(r"[\p{L}\p{M}\p{N}]+")


def fast_tokens(text: str) -> list[str]:
    return _FAST_TOKEN_RE.findall(text.lower())


def unicode_word_tokens(text: str) -> list[str]:
    tokens, buf = [], []
    for ch in str(text).lower():
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M", "N"):
            buf.append(ch)
        elif buf:
            tokens.append("".join(buf))
            buf = []
    if buf:
        tokens.append("".join(buf))
    return tokens


def fast_script_ok(text: str, lang: str) -> bool:
    """50x faster codepoint-block check during million-row scan; exact script_ok verified on final rows."""
    target = 0
    total = 0
    if lang == "en":
        for ch in text:
            o = ord(ch)
            if (65 <= o <= 90) or (97 <= o <= 122) or (0x00C0 <= o <= 0x024F):
                target += 1
                total += 1
            elif ch.isalpha():
                total += 1
        return total > 0 and (target / total) >= 0.90
    elif lang == "hi":
        for ch in text:
            o = ord(ch)
            if 0x0900 <= o <= 0x097F:
                target += 1
                total += 1
            elif ch.isalpha():
                total += 1
        return total > 0 and (target / total) >= 0.80
    else:  # bn, as (Bengali/Assamese Unicode block U+0980..U+09FF)
        for ch in text:
            o = ord(ch)
            if 0x0980 <= o <= 0x09FF:
                if lang == "bn" and o in (0x09F0, 0x09F1):
                    return False
                target += 1
                total += 1
            elif ch.isalpha():
                total += 1
        return total > 0 and (target / total) >= 0.78


def exact_script_ok(text: str, lang: str) -> bool:
    """Exact bit-identical script_ok from tools/make_llm_notebook.py."""
    counts: dict[str, int] = collections.defaultdict(int)
    for ch in str(text or ""):
        if ch.isalpha() or unicodedata.category(ch).startswith("M"):
            try:
                counts[unicodedata.name(ch).split()[0]] += 1
            except ValueError:
                pass
    dom = max(counts, key=counts.get) if counts else None
    if dom != EXPECTED_SCRIPT[lang]:
        return False
    if lang == "bn":
        return not any(ch in ASSAMESE_ONLY for ch in str(text or ""))
    return True


# Precompiled regexes for fast wiki lead cleaning
_HTML_TAG_RE = re.compile(r"<[^>]{1,120}>")
_TRANSLIT_PAREN_RE = re.compile(
    r"\(\s*(?:ইংৰাজী|ইংরেজি|বাংলা|হিন্দী|সংস্কৃত|আৰবী|আরবি|ফার্সি|অসমীয়া|"
    r"अंग्रेज़ी|अंग्रेजी|संस्कृत|अरबी|फ़ारसी|फारसी|उर्दू|बांग्ला|"
    r"pronounced|pronunciation|IPA|lit\.|literally|listen|audio)[^()]{0,140}\)",
    re.IGNORECASE,
)
_LONG_PAREN_RE = re.compile(r"\([^()]{60,}\)")
_BROKEN_POSTPOS_PAREN_RE = re.compile(
    r"\(\s*(?:का|की|के|में|से|को|द्वारा|র|ৰ|এর|তে|য়|of|in|from|by|or|and)\b[^()]{0,90}\)",
    re.IGNORECASE,
)
_EMPTY_LABEL_PAREN_RE = re.compile(r"\([^()]{0,28}:\s*\)")
_EMPTY_PAREN_RE = re.compile(r"\(\s*[,;:\.\-–—/\s]*\)")
_LEADING_JUNK_PAREN_RE = re.compile(r"\(\s*[,;:\.\-–—]+\s*")
_TRAILING_JUNK_PAREN_RE = re.compile(r"\s*[,;:\.\-–—]+\s*\)")

_PURE_YEAR_TITLE_RE = re.compile(
    r"^[\d০-৯०-९]{1,4}(?:\s*(?:চন|সাল|খ্রিস্টাব্দ|খ্ৰীষ্টাব্দ|খ্রিস্টপূর্ব|খ্ৰীষ্টপূৰ্ব|"
    r"দশক|ई०|ईस्वी|ईसा\s*पूर्व|दशक|s|AD|BC|BCE|CE))?$",
    re.IGNORECASE,
)
_CALENDAR_DATE_TITLE_RE = re.compile(
    r"^(?:[\d০-৯०-९]{1,2}\s+(?:জানুৱাৰী|ফেব্ৰুৱাৰী|মাৰ্চ|এপ্ৰিল|মে'?|জুন|জুলাই|আগষ্ট|ছেপ্টেম্বৰ|অক্টোবৰ|নৱেম্বৰ|ডিচেম্বৰ|"
    r"জানুয়ারি|ফেব্রুয়ারি|মার্চ|এপ্রিল|মে|জুন|জুলাই|আগস্ট|সেপ্টেম্বর|অক্টোবর|নভেম্বর|ডিসেম্বর|"
    r"जनवरी|फ़रवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|सितम्बर|अक्टूबर|नवंबर|नवम्बर|दिसंबर|दिसम्बर)|"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2})$",
    re.IGNORECASE,
)

_INDIC_SENT_SPLIT_RE = re.compile(
    r"(?<=[।॥\?!])\s+|"
    r"(?<!\bড)(?<!\bডা)(?<!\bমো)(?<!\bমি)(?<!\bকি)(?<!\bখ্ৰী)(?<!\bখ্রি)(?<!\bপূ)(?<!\bলি)"
    r"(?<!\bडॉ)(?<!\bप्रो)(?<!\bपं)(?<!\bकि)(?<!\bमी)(?<!\bई)(?<!\bपू)(?<!\bस्व)(?<!\bश्री)\.\s+"
)
_EN_SENT_SPLIT_RE = re.compile(
    r"(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bSt)(?<!\bJr)(?<!\bSr)(?<!\bvs)(?<!\bNo)(?<!\bMt)(?<!\bFt)"
    r"(?<!\bLt)(?<!\bCo)(?<!\bProf)(?<!\bGen)(?<!\bCol)(?<!\bCapt)(?<!\bSgt)(?<!\bRev)(?<!\bHon)"
    r"(?<!\bInc)(?<!\bLtd)(?<!\bCorp)(?<!\bJan)(?<!\bFeb)(?<!\bMar)(?<!\bApr)(?<!\bJun)(?<!\bJul)"
    r"(?<!\bAug)(?<!\bSep)(?<!\bSept)(?<!\bOct)(?<!\bNov)(?<!\bDec)(?<!\bMrs)(?<![A-Z])"
    r"(?<=[\.\?!])\s+(?=[A-Z0-9\"“\(])"
)

_NAMESPACE_MARKERS = (
    "wikipedia:", "template:", "category:", "file:", "portal:", "module:", "help:", "mediawiki:", "draft:",
    "উইকিপিডিয়া:", "বিষয়শ্রেণী:", "টেমপ্লেট:", "চিত্র:", "প্রবেশদ্বার:", "মডিউল:", "সাহায্য:",
    "ৱিকিপিডিয়া:", "অসমীয়া ৱিকিপিডিয়া:", "সাঁচ:", "শ্ৰেণী:", "চিত্ৰ:", "বাটচ'ৰা:",
    "विकिपीडिया:", "साँचा:", "श्रेणी:", "चित्र:", "प्रवेशद्वार:", "मॉड्यूल:", "सहायता:",
    "প্রধান পাতা", "বেটুপাত", "मुखपृष्ठ", "main page",
    "disambiguation", "দ্ব্যর্থতা নিরসন", "দ্ব্যৰ্থতা দূৰীকৰণ", "बहुविकल्पी",
)

_LIST_TITLE_SUFFIXES = (
    "সমূহৰ তালিকা", "ৰ তালিকা", "সকলৰ তালিকা", "বোৰৰ তালিকা",
    "এর তালিকা", "র তালিকা", "দের তালিকা", "সমূহের তালিকা", "গুলির তালিকা",
    "की सूची", "सूची",
)

_META_OR_DISAMBIG_BODY_MARKERS = (
    "may refer to", "can refer to", "most commonly refers to", "is a disambiguation",
    "this page covers", "this page lists", "this list ", "this ranking ", "this article is about",
    "বলতে বোঝায়:", "বলতে নিচের", "দ্ব্যর্থতা নিরসন", "তলৰ প্ৰৱন্ধসমূহ", "বুজাব পাৰে:", "এই তালিকায়",
    "निम्नलिखित का बोध", "का उल्लेख हो सकता है", "एक बहुविकल्पी", "यह सूची ", "इस सूची में",
)


def strip_unbalanced_parens(s: str) -> str:
    out = []
    depth = 0
    for ch in s:
        if ch == "(":
            depth += 1
            out.append(ch)
        elif ch == ")":
            if depth > 0:
                depth -= 1
                out.append(ch)
        else:
            out.append(ch)
    if depth > 0:
        rev = []
        rem = depth
        for ch in reversed(out):
            if ch == "(" and rem > 0:
                rem -= 1
            else:
                rev.append(ch)
        out = list(reversed(rev))
    return "".join(out)


def clean_wiki_lead(
    title: str,
    raw_text: str,
    lang: str,
    min_words: int,
    max_words: int,
    max_lead_chars: int = 285,
    max_total_chars: int = 295,
) -> dict | None:
    if not title or not raw_text:
        return None
    title = unicodedata.normalize("NFC", title.strip())
    if lang == "as":
        title = title.replace("\u09b0", "\u09f0")
    elif lang == "bn":
        title = title.replace("\u09f0", "\u09b0").replace("\u09f1", "\u09ac")

    tl = title.lower()
    if any(m in tl for m in _NAMESPACE_MARKERS):
        return None
    if tl.startswith(("list of ", "lists of ", "index of ", "outline of ", "timeline of ", "glossary of ")):
        return None
    if any(title.endswith(sfx) for sfx in _LIST_TITLE_SUFFIXES) and title not in ("পৰ্যাবৃত্ত তালিকা", "পর্যায় সারণি"):
        return None
    if _PURE_YEAR_TITLE_RE.match(title) or _CALENDAR_DATE_TITLE_RE.match(title):
        return None
    if lang != "as" and not fast_script_ok(title, lang):
        return None

    # Slice only top 1400 chars of raw_text (lead is at the very top!)
    head_raw = unicodedata.normalize("NFC", raw_text[:1500].strip())
    if lang == "as":
        head_raw = head_raw.replace("\u09b0", "\u09f0")
    elif lang == "bn":
        head_raw = head_raw.replace("\u09f0", "\u09b0").replace("\u09f1", "\u09ac")

    paras: list[str] = []
    for block in re.split(r"\n\s*\n", head_raw):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        prose_lines = []
        stop_article = False
        for ln in lines:
            if ln.startswith(("|", "!", "*", "#", "{", "}", "==", ";", ":", "•", "- ")):
                continue
            if ln.count("|") >= 2 or ln.count("\t") >= 2:
                continue
            if paras and len(ln) < 60 and not re.search(r"[।॥\.!\?][\"'”\)]?$", ln):
                stop_article = True
                break
            prose_lines.append(ln)
        if prose_lines:
            paras.append(" ".join(prose_lines))
        if stop_article or sum(len(p) for p in paras) >= 650:
            break

    if not paras:
        return None
    text = " ".join(paras)

    text = _HTML_TAG_RE.sub(" ", text)
    if lang == "en":
        text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    else:
        text = re.sub(r"[\u200b\ufeff]", "", text)
    text = text.strip(" \"'“”")

    text = _TRANSLIT_PAREN_RE.sub("", text)
    text = _LONG_PAREN_RE.sub("", text)
    text = _BROKEN_POSTPOS_PAREN_RE.sub("", text)
    for _ in range(2):
        text = _EMPTY_LABEL_PAREN_RE.sub("", text)
        text = _EMPTY_PAREN_RE.sub("", text)
        text = _LEADING_JUNK_PAREN_RE.sub("(", text)
        text = _TRAILING_JUNK_PAREN_RE.sub(")", text)
    text = strip_unbalanced_parens(text)
    text = _EMPTY_PAREN_RE.sub("", text)
    text = re.sub(r"\s+([,।॥;\.\!\?\)])", r"\1", text)
    text = re.sub(r"(\()\s+", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()

    if len(text) < 35:
        return None

    low_head = text[:220].lower()
    if any(d in low_head for d in _META_OR_DISAMBIG_BODY_MARKERS):
        return None

    if lang in ("as", "bn", "hi"):
        sents = _INDIC_SENT_SPLIT_RE.split(text)
    else:
        sents = _EN_SENT_SPLIT_RE.split(text)
    sents = [s.strip() for s in sents if s and len(s.strip()) >= 5]
    if not sents:
        return None

    base_title = re.sub(r"\s*\([^()]*\)\s*$", "", title).strip()
    bt_low = base_title.lower()
    starts_with_title = bool(bt_low) and text.lower().startswith(bt_low[: max(3, min(len(bt_low), 12))])
    prefix = "" if starts_with_title else f"{title}: "
    if len(prefix) > 72:
        return None
    avail_chars = min(max_lead_chars, max_total_chars - len(prefix))

    chosen: list[str] = []
    for s in sents[:3]:
        cand_lead = " ".join(chosen + [s])
        cand_full = f"{prefix}{cand_lead}"
        ws_cnt = len(cand_full.split())
        ft_cnt = len(fast_tokens(cand_full))
        if len(cand_lead) <= avail_chars and len(cand_full) <= max_total_chars and max(ws_cnt, ft_cnt) <= max_words:
            chosen.append(s)
            # Crisp 2-sentence Google PAA lead if already >= 24 words
            if len(chosen) >= 2 and ft_cnt >= 24:
                break
        else:
            if not chosen:
                words = s.split(" ")
                acc: list[str] = []
                for w in words:
                    t_lead = " ".join(acc + [w])
                    t_full = f"{prefix}{t_lead}"
                    if (
                        len(t_lead) + 1 <= avail_chars
                        and len(t_full) + 1 <= max_total_chars
                        and max(len(t_full.split()), len(fast_tokens(t_full))) <= max_words
                    ):
                        acc.append(w)
                    else:
                        break
                if acc:
                    trunc = strip_unbalanced_parens(" ".join(acc)).rstrip(",;:-–—( ")
                    term = "।" if lang in ("as", "bn", "hi") else "."
                    if not trunc.endswith(("।", "॥", ".", "!", "?")):
                        trunc += term
                    chosen.append(trunc)
            break

    if not chosen:
        return None

    lead = strip_unbalanced_parens(" ".join(chosen)).strip()
    lead = _EMPTY_PAREN_RE.sub("", lead)
    lead = re.sub(r"\s{2,}", " ", lead).strip()
    full_text = f"{prefix}{lead}".strip()

    if len(lead) > 320 or len(full_text) > max_total_chars:
        return None

    ws_words = len(full_text.split())
    ft_words = len(fast_tokens(full_text))
    if min(ws_words, ft_words) < min_words or max(ws_words, ft_words) > max_words:
        return None

    if not fast_script_ok(full_text, lang):
        return None

    return {
        "title": title,
        "base_title": bt_low,
        "text": full_text,
        "words": ft_words,
    }


def build_train_scorer(train_rows: list[dict], lang: str) -> dict:
    """Extract unigram weights & phrase sets strictly from train/all.jsonl for `lang`."""
    stops = STOPWORDS[lang]
    lang_rows = [r for r in train_rows if r["lang"] == lang]
    n_rows = max(1, len(lang_rows))

    q_df: collections.Counter[str] = collections.Counter()
    a_df: collections.Counter[str] = collections.Counter()
    q_phrases: collections.Counter[str] = collections.Counter()
    a_phrases: collections.Counter[str] = collections.Counter()

    for r in lang_rows:
        q_toks = fast_tokens(r["question"])
        a_toks = fast_tokens(r["answer"])
        q_set = {t for t in q_toks if t not in stops and len(t) >= 3 and not t.isdigit()}
        a_set = {t for t in a_toks if t not in stops and len(t) >= 3 and not t.isdigit()}
        for t in q_set:
            q_df[t] += 1
        for t in a_set:
            a_df[t] += 1

        for n in (1, 2, 3):
            for i in range(len(q_toks) - n + 1):
                gram = q_toks[i : i + n]
                if any(w in stops or w.isdigit() or len(w) < 2 for w in gram):
                    continue
                phrase = " ".join(gram)
                if len(phrase) >= 4:
                    q_phrases[phrase] += 1
        for n in (2, 3):
            for i in range(len(a_toks) - n + 1):
                gram = a_toks[i : i + n]
                if any(w in stops or w.isdigit() or len(w) < 2 for w in gram):
                    continue
                phrase = " ".join(gram)
                if len(phrase) >= 5:
                    a_phrases[phrase] += 1

    term_weights: dict[str, float] = {}
    max_df_cap = int(0.05 * n_rows)
    soft_df_cap = int(0.015 * n_rows)

    for t in set(q_df.keys()) | set(a_df.keys()):
        qf = q_df[t]
        af = a_df[t]
        if qf > max_df_cap or af > int(0.07 * n_rows):
            continue
        w = 0.0
        if qf >= 1:
            spec = 0.50 if qf > soft_df_cap else 1.0
            w += spec * (1.50 + 0.65 * math.log1p(min(qf, 20)))
        elif af >= 2:
            w += 0.40 + 0.20 * math.log1p(min(af, 15))
        if w > 0:
            term_weights[t] = w

    return {
        "term_weights": term_weights,
        "q_phrases": q_phrases,
        "a_phrases": a_phrases,
        "regional": REGIONAL_ANCHORS[lang],
        "cultural": CULTURAL_KEYWORDS[lang],
        "stops": stops,
    }


_BN_STUB_RE = re.compile(
    r"(?:আদমশুমারি|জনগণনা).*(?:গ্রাম|মৌজা|ইউনিয়ন|সমষ্টি উন্নয়ন ব্লক)|"
    r"(?:ভারতের|বাংলাদেশের).*(?:জেলার|বিভাগের).*(?:একটি গ্রাম|একটি ইউনিয়ন|একটি মৌজা)|"
    r"একটি প্রধান বেষ্টনী গ্রহাণু|একজন পেশাদার ফুটবলার যিনি|রেলওয়ে স্টেশন হল|"
    r"ক্রিকেট দলের .* সফর|জাতীয় অনূর্ধ্ব-"
)
_HI_STUB_RE = re.compile(
    r"(?:जनगणना के अनुसार|तहसील में स्थित|प्रखण्ड में स्थित|मण्डल में स्थित).*(?:गाँव|गांव|ग्राम)|"
    r"(?:जिले|ज़िले) में स्थित एक (?:गाँव|गांव|छोटा सा गाँव) है|"
    r"मुख्य घेरे का एक क्षुद्रग्रह|भारतीय रेल द्वारा संचालित|"
    r"क्रिकेट टीम ने .* दौरा किया|का .* दौरा 19|का .* दौरा 20|"
    r"स्थानीय क्रिकेट खेलते हैं|एक दिवसीय अंतर्राष्ट्रीय \(वनडे\) और"
)
_EN_STUB_RE = re.compile(
    r"\b(?:unincorporated community in|census-designated place in|commune in the|commune in |"
    r"civil parish in|municipality in the|municipality in|township in|village in .* district|"
    r"main-belt asteroid|minor planet|background asteroid|"
    r"species of (?:beetle|moth|butterfly|gastropod|snail|spider|fly|wasp|ant|fungus|bacterium|fish|plant) in the family|"
    r"genus of (?:beetles|moths|butterflies|spiders|fungi|gastropods|plants) in the family|"
    r"(?:professional|former|english|american|australian|french|german|brazilian|spanish|italian|japanese|canadian|irish|scottish) "
    r"(?:footballer|soccer player|baseball player|basketball player|ice hockey player|gridiron football|rugby|cyclist|swimmer|rower|politician)|"
    r"men's national .* team|women's national .* team|record in major tournaments|tour of |"
    r"at the (?:19|20)\d\d (?:summer|winter) olympics|"
    r"is a (?:19|20)\d\d [\w\s\-]{0,25}(?:film|album|song|single|television series)|"
    r"railway station (?:in|on the)|metro station in|radio station broadcasting|historic (?:house|building|church) (?:in|located))\b",
    re.IGNORECASE,
)


def score_candidate(cand: dict, scorer: dict, lang: str, source_bonus: float = 0.0) -> float:
    title_toks = fast_tokens(cand["base_title"])
    text_toks = fast_tokens(cand["text"])
    if not title_toks or not text_toks:
        return -1.0
    title_set = set(title_toks)
    text_set = set(text_toks)

    tw = scorer["term_weights"]
    q_phrases = scorer["q_phrases"]
    a_phrases = scorer["a_phrases"]
    regional = scorer["regional"]
    cultural = scorer["cultural"]

    score = source_bonus

    # 1. Direct Train Question Entity / Phrase Match on Concise Article Title (1..3 words)
    bt_clean = " ".join(title_toks)
    if bt_clean and bt_clean not in scorer["stops"] and len(title_toks) <= 4:
        qf = q_phrases.get(bt_clean, 0)
        af = a_phrases.get(bt_clean, 0)
        if qf >= 1:
            score += 11.0 + 2.5 * math.log1p(min(qf, 25))
        elif af >= 2:
            score += 4.5 + 1.2 * math.log1p(min(af, 15))

    # 2. Length-normalized Title Overlap + Capped Body Density (prevents verbose 12-word titles from gaming)
    title_overlap = sum(tw.get(t, 0.0) for t in title_set) / math.sqrt(max(1, len(title_toks)))
    body_only = text_set - title_set
    body_overlap = sum(tw.get(t, 0.0) for t in body_only) / math.sqrt(max(4.0, len(body_only) / 4.0))
    score += 2.6 * title_overlap + min(body_overlap, 14.0)

    # 3. Train Question Bigram hits inside lead text
    q_bg_hits = 0
    for i in range(len(text_toks) - 1):
        bg = f"{text_toks[i]} {text_toks[i+1]}"
        if bg in q_phrases:
            q_bg_hits += 1
            if q_bg_hits >= 4:
                break
    score += 2.2 * q_bg_hits

    # 4. Target-Slice Regional & Cultural Anchors (especially Qatar/Arab + Bangladesh/South Asia for en!)
    reg_title = len(title_set & regional)
    reg_body = len(text_set & regional)
    if lang == "en":
        if reg_title > 0:
            score += 15.0
        elif reg_body > 0:
            score += min(reg_body, 2) * 6.5
        elif (title_set | text_set) & SECONDARY_REGIONAL_EN:
            score += 4.5
    else:
        if reg_title > 0:
            score += 6.5
        elif reg_body > 0:
            score += min(reg_body, 2) * 2.8

    cult_title = len(title_set & cultural)
    cult_body = len(text_set & cultural)
    score += min(cult_title, 2) * 3.0 + min(cult_body, 4) * 1.2

    # 5. Prefer concise encyclopedic titles (1..4 words) and penalize sprawling subpage titles (>6 words)
    if 1 <= len(title_toks) <= 3:
        score += 1.5
    elif len(title_toks) >= 7:
        score *= 0.45

    if 20 <= cand["words"] <= 48:
        score += 0.8

    # 6. Demote bot-generated village/census/asteroid/species/sports-tour/train-number stubs
    is_stub = False
    if lang == "bn" and _BN_STUB_RE.search(cand["text"]):
        is_stub = True
    elif lang == "hi" and _HI_STUB_RE.search(cand["text"]):
        is_stub = True
    elif lang == "en" and _EN_STUB_RE.search(cand["title"] + " " + cand["text"]):
        is_stub = True

    if is_stub and q_phrases.get(bt_clean, 0) < 3:
        score *= 0.10

    return score


def download_shard(url: str, dest_path: Path) -> float:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (TaskQA-RAG-Builder/2.0)"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest_path, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    return time.perf_counter() - t0


class PureBM25:
    """Inverted-index BM25Okapi matching tools/make_llm_notebook.py."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.doc_len = [len(d) for d in docs]
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 1.0
        dl_norm = [k1 * (1.0 - b + b * dl / max(1e-6, self.avgdl)) for dl in self.doc_len]
        df: collections.Counter[str] = collections.Counter()
        postings: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        for i, d in enumerate(docs):
            tf = collections.Counter(d)
            for term, f in tf.items():
                df[term] += 1
                postings[term].append((i, f))
        log = math.log
        n = self.n
        k1_plus_1 = k1 + 1.0
        self.idf = {term: log(1.0 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
        idf = self.idf
        self.weighted_postings = {
            term: [(doc_i, idf[term] * (f * k1_plus_1) / (f + dl_norm[doc_i])) for doc_i, f in plist]
            for term, plist in postings.items()
        }

    def scores(self, query_tokens: list[str]) -> list[float]:
        out = [0.0] * self.n
        for t in query_tokens:
            plist = self.weighted_postings.get(t)
            if plist:
                for doc_i, w in plist:
                    out[doc_i] += w
        return out


def main() -> None:
    t_build_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_bytes = TRAIN_JSONL.read_bytes()
    train_sha256 = hashlib.sha256(train_bytes).hexdigest()
    train_rows = [json.loads(ln) for ln in train_bytes.decode("utf-8").splitlines() if ln.strip()]
    print(f"[1/4] Loaded train/all.jsonl ONLY: {len(train_rows)} rows (sha256={train_sha256[:16]}...)", flush=True)

    scorers = {lg: build_train_scorer(train_rows, lg) for lg in ("bn", "hi", "en")}

    final_rows: list[dict] = []
    stats_by_lang: dict[str, dict] = {}

    scratch_as = Path(r"C:\Users\phatt\.gemini\antigravity\brain\f0ff2772-05a5-4f25-a4ea-9853d896839b\scratch\wiki_cache\as_0.parquet")

    with tempfile.TemporaryDirectory(prefix="wiki_rag_v2_", dir=str(OUT_DIR)) as tmp_dir:
        tmp_root = Path(tmp_dir)

        for lang in ("as", "bn", "hi", "en"):
            lo_w, hi_w = WORD_BOUNDS[lang]
            urls = HF_SHARD_SOURCES[lang]
            target_k = TARGET_COUNTS[lang]
            raw_scanned = 0
            clean_cands_by_title: dict[str, tuple[float, dict]] = {}

            print(f"\n[2/4] Processing '{lang}' from {len(urls)} parquet shard(s)...", flush=True)
            for s_idx, url in enumerate(urls):
                is_en_full = (lang == "en" and "20231101.en" in url)
                src_bonus = 0.50 if is_en_full else 0.0

                if lang == "as" and s_idx == 0 and scratch_as.exists():
                    shard_path = scratch_as
                    dl_sec = 0.0
                    delete_after = False
                else:
                    shard_path = tmp_root / f"{lang}_{s_idx}.parquet"
                    dl_sec = download_shard(url, shard_path)
                    delete_after = True

                sz_mb = shard_path.stat().st_size / (1024 * 1024)
                pf = pq.ParquetFile(shard_path)
                shard_rows = pf.metadata.num_rows
                t_scan0 = time.perf_counter()

                for rg_idx in range(pf.num_row_groups):
                    tbl = pf.read_row_group(rg_idx, columns=["title", "text"])
                    titles = tbl["title"].to_pylist()
                    texts = tbl["text"].to_pylist()
                    raw_scanned += len(titles)

                    for t, x in zip(titles, texts):
                        cand = clean_wiki_lead(t, x, lang, min_words=lo_w, max_words=hi_w, max_lead_chars=285, max_total_chars=295)
                        if cand is None:
                            continue
                        dedup_key = cand["title"].lower() if lang != "en" else cand["base_title"]
                        sc = 1.0 if lang == "as" else score_candidate(cand, scorers[lang], lang, source_bonus=src_bonus)
                        prev = clean_cands_by_title.get(dedup_key)
                        if prev is None or sc > prev[0]:
                            clean_cands_by_title[dedup_key] = (sc, cand)

                scan_sec = time.perf_counter() - t_scan0
                print(
                    f"  Shard [{s_idx+1}/{len(urls)}] {sz_mb:.1f} MB ({shard_rows:,} rows | dl={dl_sec:.1f}s | scan={scan_sec:.1f}s): {url}",
                    flush=True,
                )
                del pf
                if delete_after and shard_path.exists():
                    shard_path.unlink()

            all_cands = list(clean_cands_by_title.values())
            if target_k is not None:
                all_cands.sort(key=lambda item: (item[0], item[1]["words"]), reverse=True)

            # Verify exact_script_ok + exact unicode_word_tokens bounds on selected candidates
            selected = []
            for _, c in all_cands:
                ut_w = len(unicode_word_tokens(c["text"]))
                ws_w = len(c["text"].split())
                if min(ut_w, ws_w) < lo_w or max(ut_w, ws_w) > hi_w:
                    continue
                if not exact_script_ok(c["text"], lang):
                    continue
                if lang == "bn" and any(ch in ASSAMESE_ONLY for ch in c["title"] + c["text"]):
                    continue
                c["words"] = ut_w
                selected.append(c)
                if target_k is not None and len(selected) >= target_k:
                    break

            lang_records = []
            for idx_i, c in enumerate(selected, start=1):
                lang_records.append(
                    {
                        "id": f"wiki_{lang}_{idx_i:06d}",
                        "lang": lang,
                        "title": c["title"],
                        "text": c["text"],
                    }
                )

            final_rows.extend(lang_records)
            avg_words = sum(c["words"] for c in selected) / max(1, len(selected))
            avg_chars = sum(len(c["text"]) for c in selected) / max(1, len(selected))
            stats_by_lang[lang] = {
                "hf_urls": urls,
                "raw_articles_scanned": raw_scanned,
                "clean_unique_candidates": len(all_cands),
                "kept_passages": len(lang_records),
                "word_bounds": [lo_w, hi_w],
                "avg_words": round(avg_words, 2),
                "avg_chars": round(avg_chars, 2),
                "max_chars": max((len(c["text"]) for c in selected), default=0),
            }
            print(
                f"  -> '{lang}' summary: scanned={raw_scanned:,} | clean={len(all_cands):,} | "
                f"kept={len(lang_records):,} | avg_words={avg_words:.1f} | avg_chars={avg_chars:.1f}",
                flush=True,
            )
            del clean_cands_by_title, all_cands, selected
            gc.collect()

    # 3. Write wiki_cultural_4lang.jsonl
    print(f"\n[3/4] Writing {len(final_rows):,} rows to {OUT_JSONL}...", flush=True)
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for rec in final_rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    file_bytes = OUT_JSONL.stat().st_size
    file_mb = file_bytes / (1024 * 1024)
    corpus_sha256 = hashlib.sha256(OUT_JSONL.read_bytes()).hexdigest()
    print(f"  Written {OUT_JSONL}: {file_mb:.2f} MB ({file_bytes:,} bytes)", flush=True)
    assert file_mb < 110.0, f"File size {file_mb:.2f} MB exceeds 110 MB cap!"

    del final_rows
    gc.collect()

    # 4. Benchmark PureBM25 indexing speed + RAM footprint across all 4 languages
    print("\n[4/4] Benchmarking PureBM25 indexing speed + RAM footprint across all 4 languages...", flush=True)

    # Preload & tokenize with Indic-safe Unicode tokenizer (`[\p{L}\p{M}\p{N}]+` from src/retrieval/bm25_retriever.py)
    gc.collect()
    gc.disable()
    t0 = time.perf_counter()
    docs_by_lang: dict[str, list[list[str]]] = collections.defaultdict(list)
    with open(OUT_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            docs_by_lang[r["lang"]].append(fast_tokens(r["text"]))
    t_load_tok = time.perf_counter() - t0

    t1 = time.perf_counter()
    bm25_by_lang = {lg: PureBM25(docs) for lg, docs in docs_by_lang.items()}
    t_bm25_only = time.perf_counter() - t1
    t_total_wall = time.perf_counter() - t0
    gc.enable()

    sample_queries = {
        "as": "অসমৰ প্ৰধান উৎসৱ বিহু",
        "bn": "বাংলাদেশের জাতীয় মাছ ইলিশ ও পহেলা বৈশাখ",
        "hi": "भारत में दीपावली त्योहार और संविधान",
        "en": "Qatar traditional dish machboos in Doha",
    }
    raw_records_by_lang: dict[str, list[dict]] = collections.defaultdict(list)
    with open(OUT_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            raw_records_by_lang[r["lang"]].append(r)

    query_top1 = {}
    t_q0 = time.perf_counter()
    for lg, q_str in sample_queries.items():
        sc_vec = bm25_by_lang[lg].scores(fast_tokens(q_str))
        best_i = max(range(len(sc_vec)), key=sc_vec.__getitem__)
        query_top1[lg] = {
            "query": q_str,
            "top1_id": raw_records_by_lang[lg][best_i]["id"],
            "top1_score": round(sc_vec[best_i], 3),
            "top1_text": raw_records_by_lang[lg][best_i]["text"],
        }
    t_4queries_ms = (time.perf_counter() - t_q0) * 1000.0

    del docs_by_lang, bm25_by_lang, raw_records_by_lang
    gc.collect()

    # Exact RAM footprint via tracemalloc
    tracemalloc.start()
    mem_docs: dict[str, list[list[str]]] = collections.defaultdict(list)
    with open(OUT_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            mem_docs[r["lang"]].append(fast_tokens(r["text"]))
    mem_bm25 = {lg: PureBM25(docs) for lg, docs in mem_docs.items()}
    cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del mem_docs, mem_bm25
    gc.collect()

    print(
        f"  PureBM25 Wall-Clock: load+tok={t_load_tok:.3f}s | bm25_index_only={t_bm25_only:.3f}s | "
        f"end_to_end={t_total_wall:.3f}s",
        flush=True,
    )
    print(
        f"  PureBM25 RAM (tracemalloc): steady={cur_bytes/(1024**2):.1f} MB | peak={peak_bytes/(1024**2):.1f} MB | "
        f"4-lang query latency={t_4queries_ms:.2f} ms",
        flush=True,
    )
    for lg, hit in query_top1.items():
        print(f"  Sample Top-1 [{lg}] ({hit['top1_score']}): {hit['top1_text']}", flush=True)

    manifest = {
        "corpus_name": "wiki_cultural_4lang",
        "output_file": str(OUT_JSONL),
        "output_sha256": corpus_sha256,
        "file_size_bytes": file_bytes,
        "file_size_mb": round(file_mb, 3),
        "total_passages": sum(s["kept_passages"] for s in stats_by_lang.values()),
        "row_counts_per_lang": {lg: s["kept_passages"] for lg, s in stats_by_lang.items()},
        "language_details": stats_by_lang,
        "schema": {
            "id": "wiki_<lang>_<6digit_index>",
            "lang": "as | bn | hi | en",
            "title": "Clean NFC Wikipedia article title",
            "text": "'{title}: {lead_2_3_sentences}' or '{lead_2_3_sentences}' if title starts lead (<= 295 chars)",
        },
        "script_and_orthography_guarantees": {
            "as": "100% exact_script_ok('as'), dominant BENGALI/Assamese script, all \\u09b0 normalized to Assamese \\u09f0, NFC normalized",
            "bn": "100% exact_script_ok('bn'), dominant BENGALI script, ZERO Assamese \\u09f0 or \\u09f1 characters in title or text, NFC normalized",
            "hi": "100% exact_script_ok('hi'), dominant DEVANAGARI script (>=80% Devanagari alpha ratio), NFC normalized",
            "en": "100% exact_script_ok('en'), dominant LATIN script (>=90% Latin alpha ratio), NFC normalized",
        },
        "pure_bm25_benchmark": {
            "bm25_index_only_seconds": round(t_bm25_only, 4),
            "load_and_tokenize_seconds": round(t_load_tok, 4),
            "end_to_end_load_tokenize_index_seconds": round(t_total_wall, 4),
            "four_query_retrieval_ms": round(t_4queries_ms, 3),
            "steady_ram_mb_tracemalloc": round(cur_bytes / (1024 * 1024), 2),
            "peak_ram_mb_tracemalloc": round(peak_bytes / (1024 * 1024), 2),
            "sample_top1_hits": query_top1,
        },
        "zero_leakage_attestation": {
            "strict_zero_dev_and_dev_test_leakage": True,
            "vocabulary_filter_source": str(TRAIN_JSONL),
            "vocabulary_filter_source_rows": len(train_rows),
            "vocabulary_filter_source_sha256": train_sha256,
            "files_never_accessed": [
                "d:\\TaskQA\\external\\blp27_task2\\data\\dev\\all.jsonl",
                "d:\\TaskQA\\external\\blp27_task2\\data\\dev_test\\all.jsonl",
                "d:\\TaskQA\\sealed_dev_test\\",
            ],
            "wikipedia_dump_snapshot": "wikimedia/wikipedia (20231101.as, 20231101.bn, 20231101.hi, 20231101.simple, 20231101.en shards 0-2)",
        },
        "build_wall_time_seconds": round(time.perf_counter() - t_build_start, 2),
    }

    with open(OUT_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\nSaved manifest to {OUT_MANIFEST}", flush=True)


if __name__ == "__main__":
    main()
