"""Deep Quantitative Dataset & Layer-9 BERTScore Forensics for BLP-2027 Subtask 2B.

STRICT ZERO LEAKAGE: Reads ONLY `data/train/all.jsonl` (37,301 rows) and `data/dev/all.jsonl` (5,146 rows).
Never accesses `dev_test`.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"d:\TaskQA")
DATA_DIR = ROOT / "external" / "blp27_task2" / "data"
OUT_DIR = ROOT / "runs" / "eda"

TRAIN_PATH = DATA_DIR / "train" / "all.jsonl"
DEV_PATH = DATA_DIR / "dev" / "all.jsonl"

LANGS = ["bn", "en", "as", "hi"]
REGIONS = ["bn_bd", "bn_in", "en_bd", "en_qa", "as_in", "hi_in"]
ASSAMESE_ONLY = {"\u09F0", "\u09F1"}
EXPECTED_SCRIPT = {"bn": "BENGALI", "as": "BENGALI", "hi": "DEVANAGARI", "en": "LATIN"}


def read_jsonl(path: Path) -> list[dict]:
    assert "dev_test" not in str(path).lower(), "FORBIDDEN: zero leakage lock on dev_test!"
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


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


def pct(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return round(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]), 2)


def dist_summary(vals: list[int | float]) -> dict[str, float]:
    if not vals:
        return {}
    s = sorted(vals)
    return {
        "n": len(s),
        "mean": round(sum(s) / len(s), 2),
        "std": round(statistics.pstdev(s), 2) if len(s) > 1 else 0.0,
        "min": round(s[0], 2),
        "p10": pct(s, 10),
        "p25": pct(s, 25),
        "p50": pct(s, 50),
        "p75": pct(s, 75),
        "p90": pct(s, 90),
        "p95": pct(s, 95),
        "max": round(s[-1], 2),
    }


def script_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for ch in text:
        if ch.isalpha() or unicodedata.category(ch).startswith("M"):
            try:
                counts[unicodedata.name(ch).split()[0]] += 1
            except ValueError:
                pass
    return dict(counts)


def dominant_script(text: str) -> str | None:
    c = script_counts(text)
    return max(c, key=c.get) if c else None


def script_ok(text: str, lang: str) -> bool:
    if dominant_script(text) != EXPECTED_SCRIPT[lang]:
        return False
    if lang == "bn":
        return not any(ch in ASSAMESE_ONLY for ch in text)
    return True


import regex as _rx
_SENT_SPLIT_RE = _rx.compile(r"(?:[।॥!?]+|(?<!\b(?:mr|ms|dr|st|no|vs|etc|prof|inc|ltd|jr|sr))(?<!\b[a-zA-Z0-9])\.(?=\s+|$))+", _rx.I)


def split_sentences(text: str) -> list[str]:
    t = text.strip()
    if not t:
        return []
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    sents = []
    for ln in lines:
        parts = [p.strip() for p in _SENT_SPLIT_RE.split(ln) if p.strip()]
        if parts:
            sents.extend(parts)
        else:
            sents.append(ln)
    return sents


# Notebook clean_answer exact replica (without normalizer first, and also check normalizer if installed)
_PREFIX_PATS = [
    re.compile(r"^\s*(?:sure|certainly|of course|here(?:'s| is)(?: the)? answer)[:!,.\-\s]+", re.I),
    re.compile(r"^\s*(?:answer|উত্তর|উত্তৰ|उत्तर)\s*[:\-–—]\s*", re.I),
]


def clean_answer_structural(text: str, lang: str) -> tuple[str, list[str]]:
    """Replica of clean_answer tracking which regex/rule modified the text."""
    out = str(text or "").strip()
    reasons = []
    nxt = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
    if nxt != out:
        reasons.append("think_tag")
        out = nxt
    nxt = re.sub(r"[\u200b\ufeff`]+", "", out)
    if nxt != out:
        reasons.append("zwsp_or_backtick")
        out = nxt
    nxt = re.sub(r"^\s*#{1,6}\s+", "", out, flags=re.M)
    if nxt != out:
        reasons.append("md_heading")
        out = nxt
    nxt = re.sub(r"\*\*(.*?)\*\*", r"\1", out)
    if nxt != out:
        reasons.append("md_bold")
        out = nxt
    nxt = re.sub(r"^\s*[\*\-•]\s+", "", out, flags=re.M)
    if nxt != out:
        reasons.append("bullet_strip")
        out = nxt
    for pat in _PREFIX_PATS:
        nxt = pat.sub("", out)
        if nxt != out:
            reasons.append("prefix_strip")
            out = nxt
    nxt = re.sub(r"[ \t]{2,}", " ", out)
    if nxt != out:
        reasons.append("multi_space")
        out = nxt
    nxt = re.sub(r"\n{3,}", "\n\n", out).strip()
    if nxt != out:
        reasons.append("multi_nl")
        out = nxt
    if lang == "bn":
        nxt = out.replace("\u09f0", "\u09b0").replace("\u09f1", "\u09ac")
        if nxt != out:
            reasons.append("bn_assamese_char_fix")
            out = nxt
    elif lang in ("hi", "as"):
        nxt = unicodedata.normalize("NFC", out)
        if nxt != out:
            reasons.append("nfc_norm")
            out = nxt
    return out.strip(), reasons


class PureBM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.doc_len = [len(d) for d in docs]
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 1.0
        self.tfs = []
        df: Counter[str] = Counter()
        for d in docs:
            tf = Counter(d)
            self.tfs.append(tf)
            for term in tf:
                df[term] += 1
        self.df = df
        self.idf = {term: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def scores(self, query_tokens: list[str]) -> list[float]:
        out = [0.0] * self.n
        q_terms = [t for t in query_tokens if t in self.idf]
        if not q_terms:
            return out
        for i, tf in enumerate(self.tfs):
            dl_norm = self.k1 * (1.0 - self.b + self.b * self.doc_len[i] / max(1e-6, self.avgdl))
            s = 0.0
            for t in q_terms:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * (f * (self.k1 + 1.0)) / (f + dl_norm)
            out[i] = s
        return out


# Language-specific interrogatives & function words for clean Question-Echo Content-Word analysis
STOPWORDS = {
    "en": {
        "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
        "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did",
        "can", "could", "should", "would", "will", "shall", "may", "might", "must",
        "have", "has", "had", "a", "an", "the", "in", "on", "at", "to", "for", "of",
        "with", "by", "from", "about", "as", "into", "like", "through", "after",
        "over", "between", "out", "against", "during", "without", "before", "under",
        "around", "among", "and", "or", "but", "if", "than", "that", "this", "these",
        "those", "it", "its", "you", "your", "i", "my", "we", "our", "they", "their",
        "there", "many", "much", "any", "some",
    },
    "bn": {
        "কি", "কী", "কে", "কার", "কাকে", "কাদের", "কোন", "কোনটি", "কোথায়", "কখন", "কেন",
        "কিভাবে", "কীভাবে", "কত", "কয়টি", "কয়", "হয়", "হলো", "হল", "ছিল", "আছে", "থাকে",
        "করা", "করে", "করতে", "যায়", "বলে", "বলা", "বলতে", "বোঝো", "বোঝায়", "বুঝায়",
        "এবং", "ও", "বা", "অথবা", "থেকে", "জন্য", "সাথে", "মধ্যে", "উপর", "দিয়ে", "দ্বারা",
        "একটি", "এক", "এই", "সেই", "কোনো", "কোনও", "এর", "তার", "পারে", "হয়েছে", "না", "নয়",
    },
    "as": {
        "কি", "কোন", "কোনে", "কাৰ", "কাক", "ক'ত", "কত", "কেতিয়া", "কিয়", "কেনেকৈ", "কিমান",
        "কেইটা", "হয়", "হৈছে", "আছিল", "আছে", "থাকে", "কৰা", "কৰে", "কৰিব", "কৰি", "পাৰি",
        "বোলে", "বুলি", "কোৱা", "আৰু", "বা", "পৰা", "বাবে", "লগত", "ভিতৰত", "ওপৰত", "দ্বাৰা",
        "এটা", "এখন", "এই", "সেই", "কোনো", "ই", "তাৰ", "নহয়", "না",
    },
    "hi": {
        "क्या", "कौन", "किस", "किसका", "किसकी", "किसके", "किसे", "कहाँ", "कहां", "कब", "क्यों",
        "कैसे", "कितना", "कितनी", "कितने", "है", "हैं", "था", "थी", "थे", "होता", "होती", "होते",
        "हो", "होना", "जाता", "जाती", "जाते", "किया", "करना", "करते", "कर", "सकता", "सकती", "सकते",
        "का", "की", "के", "को", "में", "से", "पर", "के", "लिए", "और", "या", "एक", "यह", "वह",
        "इस", "उस", "कोई", "कहा", "कहते", "नहीं", "जा", "रहा", "गया",
    },
}


def analyze_splits(train_rows: list[dict], dev_rows: list[dict]) -> dict:
    out = {}
    n_tr, n_dv = len(train_rows), len(dev_rows)

    # Check ID & Question overlap
    tr_ids = {r["id"] for r in train_rows}
    dv_ids = {r["id"] for r in dev_rows}
    tr_q_norm = {" ".join(unicode_word_tokens(r["question"])) for r in train_rows}
    dv_q_exact = sum(1 for r in dev_rows if r["question"].strip() in {x["question"].strip() for x in train_rows})
    dv_q_norm_ov = sum(1 for r in dev_rows if " ".join(unicode_word_tokens(r["question"])) in tr_q_norm)
    tr_unique_q = len({r["question"].strip() for r in train_rows})
    dv_unique_q = len({r["question"].strip() for r in dev_rows})

    out["integrity"] = {
        "train_n": n_tr,
        "dev_n": n_dv,
        "id_overlap": len(tr_ids & dv_ids),
        "train_unique_questions": tr_unique_q,
        "dev_unique_questions": dv_unique_q,
        "dev_exact_question_in_train": dv_q_exact,
        "dev_norm_question_in_train": dv_q_norm_ov,
    }

    # By lang
    tr_lang = Counter(r["lang"] for r in train_rows)
    dv_lang = Counter(r["lang"] for r in dev_rows)
    by_lang = {}
    for lg in LANGS:
        by_lang[lg] = {
            "train_n": tr_lang[lg],
            "train_pct": round(100.0 * tr_lang[lg] / n_tr, 2),
            "dev_n": dv_lang[lg],
            "dev_pct": round(100.0 * dv_lang[lg] / n_dv, 2),
            "macro_weight_pct": 25.0,
            "train_share_vs_macro_ratio": round((tr_lang[lg] / n_tr) / 0.25, 3),
            "dev_item_macro_value_bp": round((25.0 / dv_lang[lg]) * 100, 3),  # basis points of 100-pt Macro BS-F1 per dev item
        }
    out["by_lang"] = by_lang

    # Temperature sampling weights
    temp_table = {}
    for alpha in [1.0, 0.7, 0.5, 0.3, 0.0]:
        raw = {lg: (tr_lang[lg] ** alpha) for lg in LANGS}
        z = sum(raw.values())
        probs = {lg: raw[lg] / z for lg in LANGS}
        # Fixed epoch size (N_tot = 37,301)
        mult_fixed = {lg: (probs[lg] * n_tr) / tr_lang[lg] for lg in LANGS}
        # Zero-downsampling (anchor bn = 1.0x)
        bn_mult = mult_fixed["bn"]
        mult_nodown = {lg: mult_fixed[lg] / bn_mult for lg in LANGS}
        eff_counts_nodown = {lg: int(round(tr_lang[lg] * mult_nodown[lg])) for lg in LANGS}
        temp_table[str(alpha)] = {
            "probs": {lg: round(probs[lg], 4) for lg in LANGS},
            "epoch_mult_fixed_37k": {lg: round(mult_fixed[lg], 3) for lg in LANGS},
            "epoch_mult_anchor_bn_1x": {lg: round(mult_nodown[lg], 3) for lg in LANGS},
            "counts_anchor_bn_1x": eff_counts_nodown,
            "total_rows_anchor_bn_1x": sum(eff_counts_nodown.values()),
        }
    out["temperature_sampling"] = temp_table

    # By (lang, region)
    tr_reg = Counter(f"{r['lang']}_{r['region']}" for r in train_rows)
    dv_reg = Counter(f"{r['lang']}_{r['region']}" for r in dev_rows)
    by_reg = {}
    for rg in REGIONS:
        lg = rg.split("_")[0]
        tr_in_lg = tr_reg[rg] / tr_lang[lg]
        dv_in_lg = dv_reg[rg] / dv_lang[lg]
        by_reg[rg] = {
            "train_n": tr_reg[rg],
            "train_pct_all": round(100.0 * tr_reg[rg] / n_tr, 2),
            "train_pct_in_lang": round(100.0 * tr_in_lg, 2),
            "dev_n": dv_reg[rg],
            "dev_pct_all": round(100.0 * dv_reg[rg] / n_dv, 2),
            "dev_pct_in_lang": round(100.0 * dv_in_lg, 2),
            "dev_vs_train_in_lang_ratio": round(dv_in_lg / max(1e-9, tr_in_lg), 3),
            "effective_macro_share_pct": round(25.0 * dv_in_lg, 2),
        }
    out["by_lang_region"] = by_reg

    # Categories (all 18) & (lang, category) & (lang_region, category)
    all_cats = sorted({r["category"] for r in train_rows} | {r["category"] for r in dev_rows})
    tr_cat = Counter(r["category"] for r in train_rows)
    dv_cat = Counter(r["category"] for r in dev_rows)
    tr_lg_cat = Counter((r["lang"], r["category"]) for r in train_rows)
    dv_lg_cat = Counter((r["lang"], r["category"]) for r in dev_rows)
    tr_rg_cat = Counter((f"{r['lang']}_{r['region']}", r["category"]) for r in train_rows)
    dv_rg_cat = Counter((f"{r['lang']}_{r['region']}", r["category"]) for r in dev_rows)

    cat_table = {}
    for c in all_cats:
        cat_table[c] = {
            "train_n": tr_cat[c],
            "train_pct": round(100.0 * tr_cat[c] / n_tr, 2),
            "dev_n": dv_cat[c],
            "dev_pct": round(100.0 * dv_cat[c] / n_dv, 2),
            "dev_vs_train_ratio": round((dv_cat[c] / n_dv) / max(1e-9, tr_cat[c] / n_tr), 3),
            "by_lang_train": {lg: tr_lg_cat[(lg, c)] for lg in LANGS},
            "by_lang_dev": {lg: dv_lg_cat[(lg, c)] for lg in LANGS},
        }
    out["by_category"] = cat_table

    # Flag underrepresented (lang, category) slices in train vs dev
    shifted_slices = []
    sparse_slices = []
    for lg in LANGS:
        for c in all_cats:
            tn = tr_lg_cat[(lg, c)]
            dn = dv_lg_cat[(lg, c)]
            tp = tn / tr_lang[lg]
            dp = dn / dv_lang[lg]
            ratio = dp / max(1e-9, tp) if tn > 0 else 999.0
            if tn < 50:
                sparse_slices.append({"lang": lg, "category": c, "train_n": tn, "dev_n": dn, "train_pct_lang": round(100 * tp, 2), "dev_pct_lang": round(100 * dp, 2)})
            if dn >= 5 and (ratio >= 1.25 or ratio <= 0.75):
                shifted_slices.append({
                    "lang": lg,
                    "category": c,
                    "train_n": tn,
                    "dev_n": dn,
                    "train_pct_in_lang": round(100 * tp, 2),
                    "dev_pct_in_lang": round(100 * dp, 2),
                    "dev_over_train_ratio": round(ratio, 3),
                })
    shifted_slices.sort(key=lambda x: x["dev_over_train_ratio"], reverse=True)
    sparse_slices.sort(key=lambda x: x["train_n"])
    out["shifted_lang_category_slices"] = shifted_slices
    out["sparse_lang_category_slices"] = sparse_slices

    # Also check (lang_region, category) shifts
    rg_cat_matrix = {}
    for rg in REGIONS:
        rg_cat_matrix[rg] = {c: {"tr": tr_rg_cat[(rg, c)], "dv": dv_rg_cat[(rg, c)]} for c in all_cats}
    out["region_category_matrix"] = rg_cat_matrix
    return out


def analyze_style_and_echo(rows: list[dict], split_name: str) -> dict:
    # Build per-lang question DF for automatic stopword verification
    q_df: dict[str, Counter[str]] = {lg: Counter() for lg in LANGS}
    lg_counts = Counter(r["lang"] for r in rows)
    for r in rows:
        for t in set(unicode_word_tokens(r["question"])):
            q_df[r["lang"]][t] += 1

    def group_metrics(items: list[dict]) -> dict:
        utoks_lens = []
        ws_lens = []
        char_lens = []
        sent_lens = []
        end_punct = Counter()
        space_before_danda = 0
        has_danda = 0
        has_nl = 0
        has_double_nl = 0
        has_bullet = 0
        has_num_list = 0
        has_md_bold = 0
        has_colon = 0
        has_parens = 0
        has_first_person = 0
        clean_mod_cnt = 0
        clean_reasons = Counter()

        len_buckets = Counter()
        echo_all_ratios = []
        echo_content_ratios = []
        echo_sent1_ratios = []
        sent1_has_content = 0
        eligible_content_q = 0

        fp_re_by_lang = {
            "en": re.compile(r"\b(?:i|my|we|our)\b", re.I),
            "bn": re.compile(r"(?:^|\s)(?:আমি|আমার|আমরা|আমাদের)(?:\s|[।,!?]|$)"),
            "as": re.compile(r"(?:^|\s)(?:মই|মোৰ|আমি|আমাৰ)(?:\s|[।,!?]|$)"),
            "hi": re.compile(r"(?:^|\s)(?:मैं|मेरा|मेरी|मेरे|हम|हमारा|हमारी)(?:\s|[।,!?]|$)"),
        }
        bullet_re = re.compile(r"(?:^\s*[\*\-•]\s+|•)", re.M)
        num_list_re = re.compile(r"(?:^|\n)\s*(?:[0-9০-৯०-९]+|[a-zA-Z])[\.\)]\s+", re.M)

        for r in items:
            lg = r["lang"]
            ans = r["answer"].strip()
            q = r["question"].strip()
            ut = unicode_word_tokens(ans)
            wt = ans.split()
            sents = split_sentences(ans)

            uw = len(ut)
            utoks_lens.append(uw)
            ws_lens.append(len(wt))
            char_lens.append(len(ans))
            sent_lens.append(len(sents))

            # Length buckets
            if uw <= 4:
                len_buckets["01_1to4_words"] += 1
            elif uw <= 10:
                len_buckets["02_5to10_words"] += 1
            elif uw <= 20:
                len_buckets["03_11to20_words"] += 1
            elif uw <= 35:
                len_buckets["04_21to35_words"] += 1
            elif uw <= 55:
                len_buckets["05_36to55_words"] += 1
            elif uw <= 80:
                len_buckets["06_56to80_words"] += 1
            else:
                len_buckets["07_gt80_words"] += 1

            # Ending punctuation
            last_ch = ans[-1] if ans else ""
            if last_ch == "।":
                end_punct["danda_।"] += 1
            elif last_ch == "॥":
                end_punct["double_danda_॥"] += 1
            elif last_ch == ".":
                end_punct["period_."] += 1
            elif last_ch == "?":
                end_punct["question_?"] += 1
            elif last_ch == "!":
                end_punct["exclam_!"] += 1
            elif last_ch in ('"', "'", "”", "’", ")"):
                end_punct["quote_or_paren"] += 1
            else:
                end_punct["no_punct"] += 1

            if "।" in ans:
                has_danda += 1
                if " ।" in ans:
                    space_before_danda += 1

            if "\n" in ans:
                has_nl += 1
            if "\n\n" in ans:
                has_double_nl += 1
            if bullet_re.search(ans):
                has_bullet += 1
            if num_list_re.search(ans):
                has_num_list += 1
            if "**" in ans:
                has_md_bold += 1
            if ":" in ans:
                has_colon += 1
            if "(" in ans and ")" in ans:
                has_parens += 1
            if fp_re_by_lang[lg].search(ans):
                has_first_person += 1

            _, reasons = clean_answer_structural(ans, lg)
            if reasons:
                clean_mod_cnt += 1
                for rs in reasons:
                    clean_reasons[rs] += 1

            # Question-Echo / Lexical Grounding
            q_toks = unicode_word_tokens(q)
            ans_tok_set = set(ut)
            sent1_tok_set = set(unicode_word_tokens(sents[0])) if sents else set()

            if q_toks:
                echo_all_ratios.append(sum(1 for t in set(q_toks) if t in ans_tok_set) / len(set(q_toks)))

            sw = STOPWORDS[lg]
            # Content words = not in explicit stopword list AND question DF <= 12% of that language
            max_df = max(5, int(0.12 * lg_counts[lg]))
            c_toks = [t for t in dict.fromkeys(q_toks) if t not in sw and q_df[lg][t] <= max_df and len(t) >= 2]
            if not c_toks:
                c_toks = [t for t in dict.fromkeys(q_toks) if t not in sw]
            if c_toks:
                eligible_content_q += 1
                ov_full = sum(1 for t in c_toks if t in ans_tok_set) / len(c_toks)
                ov_s1 = sum(1 for t in c_toks if t in sent1_tok_set) / len(c_toks)
                echo_content_ratios.append(ov_full)
                echo_sent1_ratios.append(ov_s1)
                if any(t in sent1_tok_set for t in c_toks):
                    sent1_has_content += 1

        n = len(items)
        return {
            "n": n,
            "unicode_words": dist_summary(utoks_lens),
            "whitespace_words": dist_summary(ws_lens),
            "chars": dist_summary(char_lens),
            "sentences": dist_summary(sent_lens),
            "length_buckets_pct": {k: round(100.0 * len_buckets[k] / n, 2) for k in sorted(len_buckets)},
            "gt_150_words_pct": round(100.0 * sum(1 for x in utoks_lens if x > 150) / n, 2),
            "end_punct_pct": {k: round(100.0 * v / n, 2) for k, v in end_punct.most_common()},
            "formatting_pct": {
                "any_newline": round(100.0 * has_nl / n, 2),
                "double_newline": round(100.0 * has_double_nl / n, 2),
                "bullet_marker": round(100.0 * has_bullet / n, 2),
                "numbered_list": round(100.0 * has_num_list / n, 2),
                "md_bold": round(100.0 * has_md_bold / n, 2),
                "colon": round(100.0 * has_colon / n, 2),
                "parentheses": round(100.0 * has_parens / n, 2),
                "first_person_pronoun": round(100.0 * has_first_person / n, 2),
                "space_before_danda_when_danda": round(100.0 * space_before_danda / max(1, has_danda), 2),
                "clean_answer_modified": round(100.0 * clean_mod_cnt / n, 2),
            },
            "clean_answer_reasons": dict(clean_reasons),
            "question_echo": {
                "all_q_words_in_ans_mean_pct": round(100.0 * sum(echo_all_ratios) / max(1, len(echo_all_ratios)), 2),
                "content_words_in_ans_mean_pct": round(100.0 * sum(echo_content_ratios) / max(1, len(echo_content_ratios)), 2),
                "content_words_in_sent1_mean_pct": round(100.0 * sum(echo_sent1_ratios) / max(1, len(echo_sent1_ratios)), 2),
                "sent1_restates_any_subject_pct": round(100.0 * sent1_has_content / max(1, eligible_content_q), 2),
            },
        }

    by_reg = {}
    grouped_reg = defaultdict(list)
    grouped_cat = defaultdict(list)
    grouped_lang = defaultdict(list)
    for r in rows:
        grouped_reg[f"{r['lang']}_{r['region']}"].append(r)
        grouped_cat[r["category"]].append(r)
        grouped_lang[r["lang"]].append(r)

    for rg in REGIONS:
        by_reg[rg] = group_metrics(grouped_reg[rg])
    by_lang = {lg: group_metrics(grouped_lang[lg]) for lg in LANGS}
    by_cat = {cat: group_metrics(grouped_cat[cat]) for cat in sorted(grouped_cat)}

    # Also compute per-(lang_region, category) median & mean word counts!
    reg_cat_words = {}
    for rg in REGIONS:
        reg_cat_words[rg] = {}
        for cat in sorted(grouped_cat):
            sub = [len(unicode_word_tokens(r["answer"])) for r in grouped_reg[rg] if r["category"] == cat]
            if sub:
                s = sorted(sub)
                reg_cat_words[rg][cat] = {
                    "n": len(s),
                    "mean": round(sum(s) / len(s), 1),
                    "p50": pct(s, 50),
                }

    return {
        "split": split_name,
        "by_region": by_reg,
        "by_lang": by_lang,
        "by_category": by_cat,
        "region_category_words": reg_cat_words,
    }


def pick_representative_examples(train_rows: list[dict]) -> dict[str, list[dict]]:
    """Select 3 genuine representative train examples per (lang, region) near p50 length across diverse categories."""
    grouped = defaultdict(list)
    for r in train_rows:
        grouped[f"{r['lang']}_{r['region']}"].append(r)

    out = {}
    for rg in REGIONS:
        items = grouped[rg]
        lens = sorted(len(unicode_word_tokens(r["answer"])) for r in items)
        med = lens[len(lens) // 2]
        # Pick 3 clean examples from top distinct categories: 1 concise (~p25), 1 median (~p50), 1 detailed (~p75)
        targets = [lens[len(lens) // 4], med, lens[(3 * len(lens)) // 4]]
        used_cats = set()
        picked = []
        for tgt in targets:
            cands = [
                r for r in items
                if script_ok(r["answer"], r["lang"])
                and r["category"] not in used_cats
                and abs(len(unicode_word_tokens(r["answer"])) - tgt) <= 4
                and "\n" not in r["answer"]
            ]
            if not cands:
                cands = [r for r in items if script_ok(r["answer"], r["lang"]) and r["category"] not in used_cats]
            chosen = cands[0]
            used_cats.add(chosen["category"])
            picked.append({
                "id": chosen["id"],
                "category": chosen["category"],
                "words": len(unicode_word_tokens(chosen["answer"])),
                "sentences": len(split_sentences(chosen["answer"])),
                "question": chosen["question"].strip(),
                "answer": chosen["answer"].strip(),
            })
        out[rg] = picked
    return out


def analyze_scripts_and_orthography(train_rows: list[dict], dev_rows: list[dict]) -> dict:
    def audit_split(rows: list[dict]) -> dict:
        by_reg = {}
        grouped = defaultdict(list)
        for r in rows:
            grouped[f"{r['lang']}_{r['region']}"].append(r)

        ascii_digit_re = re.compile(r"[0-9]")
        bn_digit_re = re.compile(r"[০-৯]")
        hi_digit_re = re.compile(r"[०-९]")
        latin_word_re = re.compile(r"[A-Za-z]{2,}")

        for rg in REGIONS:
            items = grouped[rg]
            lg = rg.split("_")[0]
            failures = []
            fail_causes = Counter()
            has_latin_word = 0
            has_ascii_dig = 0
            has_bn_dig = 0
            has_hi_dig = 0
            has_both_dig = 0
            has_any_dig = 0

            for r in items:
                ans = r["answer"]
                ok = script_ok(ans, lg)
                sc = script_counts(ans)
                dom = max(sc, key=sc.get) if sc else None

                if not ok:
                    if dom is None:
                        cause = "NO_LETTERS_DIGITS_OR_PUNCT_ONLY"
                    elif lg == "bn" and dom == "BENGALI" and any(ch in ASSAMESE_ONLY for ch in ans):
                        cause = "ASSAMESE_RA_OR_WA_IN_BANGLA"
                    else:
                        cause = f"DOMINANT_SCRIPT_{dom}_EXPECTED_{EXPECTED_SCRIPT[lg]}"
                    fail_causes[cause] += 1
                    if len(failures) < 12:
                        failures.append({
                            "id": r["id"],
                            "category": r["category"],
                            "cause": cause,
                            "script_counts": sc,
                            "question": r["question"][:100],
                            "answer": ans[:180],
                        })

                if lg != "en" and latin_word_re.search(ans):
                    has_latin_word += 1

                ad = bool(ascii_digit_re.search(ans))
                bd = bool(bn_digit_re.search(ans))
                hd = bool(hi_digit_re.search(ans))
                if ad or bd or hd:
                    has_any_dig += 1
                    if ad:
                        has_ascii_dig += 1
                    if bd:
                        has_bn_dig += 1
                    if hd:
                        has_hi_dig += 1
                    if ad and (bd or hd):
                        has_both_dig += 1

            n = len(items)
            by_reg[rg] = {
                "n": n,
                "script_ok_count": n - sum(fail_causes.values()),
                "script_fail_count": sum(fail_causes.values()),
                "script_fidelity": round((n - sum(fail_causes.values())) / n, 4),
                "fail_causes": dict(fail_causes),
                "sample_failures": failures,
                "code_mixing_latin_words_pct": round(100.0 * has_latin_word / n, 2) if lg != "en" else 100.0,
                "digits": {
                    "rows_with_any_digit_pct": round(100.0 * has_any_dig / n, 2),
                    "ascii_0_9_share_of_digit_rows_pct": round(100.0 * has_ascii_dig / max(1, has_any_dig), 2),
                    "bengali_0_9_share_of_digit_rows_pct": round(100.0 * has_bn_dig / max(1, has_any_dig), 2),
                    "devanagari_0_9_share_of_digit_rows_pct": round(100.0 * has_hi_dig / max(1, has_any_dig), 2),
                    "mixed_digit_scripts_share_pct": round(100.0 * has_both_dig / max(1, has_any_dig), 2),
                },
            }
        return by_reg

    # Deep Assamese vs Bangla Ra/Wa/Ba/Nukta audit
    def assamese_bangla_audit(rows: list[dict], split_name: str) -> dict:
        as_rows = [r for r in rows if r["lang"] == "as"]
        bn_rows = [r for r in rows if r["lang"] == "bn"]

        def char_stats(sub_rows: list[dict], field: str) -> dict:
            c_as_ra = sum(r[field].count("\u09f0") for r in sub_rows)  # ৰ
            c_as_wa = sum(r[field].count("\u09f1") for r in sub_rows)  # ৱ
            c_bn_ra = sum(r[field].count("\u09b0") for r in sub_rows)  # র
            c_bn_ba = sum(r[field].count("\u09ac") for r in sub_rows)  # ব
            r_as_ra = sum(1 for r in sub_rows if "\u09f0" in r[field])
            r_as_wa = sum(1 for r in sub_rows if "\u09f1" in r[field])
            r_bn_ra = sum(1 for r in sub_rows if "\u09b0" in r[field])
            r_non_nfc = sum(1 for r in sub_rows if unicodedata.normalize("NFC", r[field]) != r[field])
            samples_bn_ra = [
                {"id": r["id"], "text": r[field][:160]}
                for r in sub_rows if "\u09b0" in r[field]
            ][:8]
            samples_as_in_bn = [
                {"id": r["id"], "region": r["region"], "text": r[field][:160]}
                for r in sub_rows if ("\u09f0" in r[field] or "\u09f1" in r[field])
            ][:8]
            n = len(sub_rows)
            return {
                "n_rows": n,
                "assamese_ra_u09f0_chars": c_as_ra,
                "assamese_ra_u09f0_rows": r_as_ra,
                "assamese_ra_u09f0_rows_pct": round(100.0 * r_as_ra / max(1, n), 2),
                "assamese_wa_u09f1_chars": c_as_wa,
                "assamese_wa_u09f1_rows": r_as_wa,
                "assamese_wa_u09f1_rows_pct": round(100.0 * r_as_wa / max(1, n), 2),
                "bangla_ra_u09b0_chars": c_bn_ra,
                "bangla_ra_u09b0_rows": r_bn_ra,
                "bangla_ra_u09b0_rows_pct": round(100.0 * r_bn_ra / max(1, n), 2),
                "shared_ba_u09ac_chars": c_bn_ba,
                "non_nfc_rows": r_non_nfc,
                "samples_with_u09b0": samples_bn_ra,
                "samples_with_u09f0_u09f1": samples_as_in_bn,
            }

        return {
            "split": split_name,
            "as_questions": char_stats(as_rows, "question"),
            "as_answers": char_stats(as_rows, "answer"),
            "bn_questions": char_stats(bn_rows, "question"),
            "bn_answers": char_stats(bn_rows, "answer"),
        }

    return {
        "train_by_region": audit_split(train_rows),
        "dev_by_region": audit_split(dev_rows),
        "orthography_train": assamese_bangla_audit(train_rows, "train"),
        "orthography_dev": assamese_bangla_audit(dev_rows, "dev"),
    }


def analyze_bm25_exemplars(train_rows: list[dict], dev_rows: list[dict]) -> dict:
    # Partition train by (lang, region)
    by_reg_all = defaultdict(list)
    by_reg_filtered = defaultdict(list)
    q_df_lang: dict[str, Counter[str]] = {lg: Counter() for lg in LANGS}
    lg_tr_counts = Counter(r["lang"] for r in train_rows)

    for r in train_rows:
        rg = f"{r['lang']}_{r['region']}"
        by_reg_all[rg].append(r)
        for t in set(unicode_word_tokens(r["question"])):
            q_df_lang[r["lang"]][t] += 1
        # Quality-filtered pool: script_ok, 10 <= words <= 65, no huge listicle (>3 newlines)
        uw = len(unicode_word_tokens(r["answer"]))
        if script_ok(r["answer"], r["lang"]) and 10 <= uw <= 65 and r["answer"].count("\n") <= 2:
            by_reg_filtered[rg].append(r)

    bm25_all = {rg: PureBM25([unicode_word_tokens(x["question"]) for x in items]) for rg, items in by_reg_all.items()}
    bm25_flt = {rg: PureBM25([unicode_word_tokens(x["question"]) for x in items]) for rg, items in by_reg_filtered.items()}

    # Also build lang-wide pool for bn and en to test if cross-region retrieval ever helps or hurts!
    by_lang_all = defaultdict(list)
    for r in train_rows:
        by_lang_all[r["lang"]].append(r)
    bm25_lang = {lg: PureBM25([unicode_word_tokens(x["question"]) for x in items]) for lg, items in by_lang_all.items()}

    dev_by_reg = defaultdict(list)
    for r in dev_rows:
        dev_by_reg[f"{r['lang']}_{r['region']}"].append(r)

    def content_tokens(text: str, lg: str) -> set[str]:
        sw = STOPWORDS[lg]
        max_df = max(5, int(0.12 * lg_tr_counts[lg]))
        toks = unicode_word_tokens(text)
        ct = {t for t in toks if t not in sw and q_df_lang[lg][t] <= max_df and len(t) >= 2}
        return ct if ct else {t for t in toks if t not in sw}

    def tok_f1_recall(cand_toks: list[str], ref_toks: list[str]) -> tuple[float, float]:
        if not cand_toks or not ref_toks:
            return 0.0, 0.0
        ov = sum((Counter(cand_toks) & Counter(ref_toks)).values())
        f1 = (2.0 * ov / (len(cand_toks) + len(ref_toks))) if ov else 0.0
        rec = ov / len(ref_toks)
        return f1, rec

    results_by_reg = {}
    for rg in REGIONS:
        lg = rg.split("_")[0]
        pool = by_reg_all[rg]
        idx = bm25_all[rg]
        pool_f = by_reg_filtered[rg]
        idx_f = bm25_flt[rg]
        d_items = dev_by_reg[rg]

        r1_raw, r2_raw, r3_raw, r4_raw = [], [], [], []
        r1_boost = []
        q_tiers = Counter()
        cat_match_k1_noboost = 0
        cat_match_k1_boost = 0

        # Answer overlap & length alignment across k=1,2,3,4 (unfiltered vs quality-filtered)
        ans_rec_by_k = {1: [], 2: [], 3: [], 4: []}
        union_rec_by_k = {1: [], 2: [], 3: [], 4: []}
        len_mae_unfiltered = {1: [], 2: [], 3: [], 4: []}
        len_mae_filtered = {1: [], 2: [], 3: [], 4: []}
        poison_short_in_k2 = 0
        poison_long_in_k2 = 0

        # Stratified by Rank-1 raw BM25 quartiles / thresholds
        records_for_quartiles = []
        sample_high = []
        sample_low = []

        for r in d_items:
            qt = unicode_word_tokens(r["question"])
            raw = idx.scores(qt)
            cat = r["category"]
            boosted = [raw[i] * (1.25 if pool[i]["category"] == cat else 1.0) for i in range(len(pool))]

            top_raw_idx = sorted(range(len(pool)), key=lambda i: raw[i], reverse=True)[:4]
            top_bst_idx = sorted(range(len(pool)), key=lambda i: boosted[i], reverse=True)[:4]

            r1_raw.append(raw[top_raw_idx[0]])
            r2_raw.append(raw[top_raw_idx[1]])
            r3_raw.append(raw[top_raw_idx[2]])
            r4_raw.append(raw[top_raw_idx[3]])
            r1_boost.append(boosted[top_bst_idx[0]])

            if pool[top_raw_idx[0]]["category"] == cat:
                cat_match_k1_noboost += 1
            if pool[top_bst_idx[0]]["category"] == cat:
                cat_match_k1_boost += 1

            # Question content overlap with Rank-1 boosted exemplar
            best_ex = pool[top_bst_idx[0]]
            cq_dev = content_tokens(r["question"], lg)
            cq_ex = content_tokens(best_ex["question"], lg)
            inter = len(cq_dev & cq_ex)
            union = len(cq_dev | cq_ex)
            jacc = (inter / union) if union else 0.0

            if jacc >= 0.60:
                q_tiers["01_near_paraphrase_jacc_ge_0.60"] += 1
            elif jacc >= 0.30 or inter >= 2:
                q_tiers["02_strong_topical_jacc_0.30_0.60"] += 1
            elif inter == 1:
                q_tiers["03_weak_1_content_word"] += 1
            else:
                q_tiers["04_zero_content_word_noise"] += 1

            gold_toks = unicode_word_tokens(r["answer"])
            gold_set = set(gold_toks)
            gold_len = len(gold_toks)

            # Check poisoning in k=2 unfiltered
            k2_lens = [len(unicode_word_tokens(pool[i]["answer"])) for i in top_bst_idx[:2]]
            if any(L <= 6 for L in k2_lens):
                poison_short_in_k2 += 1
            if any(L > 80 for L in k2_lens):
                poison_long_in_k2 += 1

            # Filtered retrieval
            raw_f = idx_f.scores(qt)
            boosted_f = [raw_f[i] * (1.25 if pool_f[i]["category"] == cat else 1.0) for i in range(len(pool_f))]
            top_flt_idx = sorted(range(len(pool_f)), key=lambda i: boosted_f[i], reverse=True)[:4]

            union_toks = set()
            for k in (1, 2, 3, 4):
                ex_k_toks = [unicode_word_tokens(pool[i]["answer"]) for i in top_bst_idx[:k]]
                for et in ex_k_toks:
                    union_toks.update(et)
                _, rec1 = tok_f1_recall(ex_k_toks[0], gold_toks)
                ans_rec_by_k[k].append(max(tok_f1_recall(et, gold_toks)[1] for et in ex_k_toks))
                union_rec_by_k[k].append(len(gold_set & union_toks) / max(1, len(gold_set)))

                mean_len_u = sum(len(et) for et in ex_k_toks) / k
                len_mae_unfiltered[k].append(abs(mean_len_u - gold_len))

                ex_f_lens = [len(unicode_word_tokens(pool_f[i]["answer"])) for i in top_flt_idx[:k]]
                mean_len_f = sum(ex_f_lens) / k
                len_mae_filtered[k].append(abs(mean_len_f - gold_len))

            f1_r1, rec_r1 = tok_f1_recall(unicode_word_tokens(best_ex["answer"]), gold_toks)
            records_for_quartiles.append((raw[top_bst_idx[0]], f1_r1, rec_r1, jacc))

            if raw[top_bst_idx[0]] >= 18.0 and len(sample_high) < 3:
                sample_high.append({
                    "bm25_raw": round(raw[top_bst_idx[0]], 2),
                    "dev_q": r["question"],
                    "train_q": best_ex["question"],
                    "ans_tok_recall": round(rec_r1, 3),
                })
            if raw[top_bst_idx[0]] < 5.0 and len(sample_low) < 3:
                sample_low.append({
                    "bm25_raw": round(raw[top_bst_idx[0]], 2),
                    "dev_q": r["question"],
                    "train_q": best_ex["question"],
                    "ans_tok_recall": round(rec_r1, 3),
                })

        # Quartile breakdown of BM25 score vs gold answer token recall
        records_for_quartiles.sort(key=lambda x: x[0])
        nq = len(records_for_quartiles)
        q_bins = {}
        for qi, label in enumerate(["Q1_lowest_25pct", "Q2_25_50pct", "Q3_50_75pct", "Q4_highest_25pct"]):
            chunk = records_for_quartiles[(qi * nq) // 4 : ((qi + 1) * nq) // 4]
            q_bins[label] = {
                "bm25_range": [round(chunk[0][0], 2), round(chunk[-1][0], 2)],
                "mean_q_content_jaccard": round(sum(x[3] for x in chunk) / len(chunk), 3),
                "mean_ans_rouge1_f1": round(100.0 * sum(x[1] for x in chunk) / len(chunk), 2),
                "mean_ans_token_recall": round(100.0 * sum(x[2] for x in chunk) / len(chunk), 2),
            }

        nd = len(d_items)
        results_by_reg[rg] = {
            "train_pool_all": len(pool),
            "train_pool_quality_filtered": len(pool_f),
            "train_pool_retained_pct": round(100.0 * len(pool_f) / len(pool), 2),
            "dev_queries": nd,
            "bm25_raw_rank1": dist_summary(r1_raw),
            "bm25_raw_rank2_p50": pct(sorted(r2_raw), 50),
            "bm25_raw_rank3_p50": pct(sorted(r3_raw), 50),
            "bm25_raw_rank4_p50": pct(sorted(r4_raw), 50),
            "bm25_zero_score_pct": round(100.0 * sum(1 for s in r1_raw if s == 0.0) / nd, 2),
            "bm25_lt_5_pct": round(100.0 * sum(1 for s in r1_raw if s < 5.0) / nd, 2),
            "bm25_ge_12_pct": round(100.0 * sum(1 for s in r1_raw if s >= 12.0) / nd, 2),
            "cat_match_rank1_noboost_pct": round(100.0 * cat_match_k1_noboost / nd, 2),
            "cat_match_rank1_boost125_pct": round(100.0 * cat_match_k1_boost / nd, 2),
            "question_overlap_tiers_pct": {k: round(100.0 * q_tiers[k] / nd, 2) for k in sorted(q_tiers)},
            "best_ans_token_recall_by_k_pct": {str(k): round(100.0 * sum(ans_rec_by_k[k]) / nd, 2) for k in (1, 2, 3, 4)},
            "union_ans_type_coverage_by_k_pct": {str(k): round(100.0 * sum(union_rec_by_k[k]) / nd, 2) for k in (1, 2, 3, 4)},
            "length_mae_unfiltered_words": {str(k): round(sum(len_mae_unfiltered[k]) / nd, 2) for k in (1, 2, 3, 4)},
            "length_mae_quality_filtered_words": {str(k): round(sum(len_mae_filtered[k]) / nd, 2) for k in (1, 2, 3, 4)},
            "k2_contains_ultrashort_le6w_pct": round(100.0 * poison_short_in_k2 / nd, 2),
            "k2_contains_ultralong_gt80w_pct": round(100.0 * poison_long_in_k2 / nd, 2),
            "quartiles": q_bins,
            "sample_high_bm25": sample_high,
            "sample_low_bm25": sample_low,
        }

    return results_by_reg


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading train and dev splits...")
    train_rows = read_jsonl(TRAIN_PATH)
    dev_rows = read_jsonl(DEV_PATH)
    print(f"Loaded train={len(train_rows)}, dev={len(dev_rows)}")

    print("1/4 Analyzing split distributions & temperature sampling...")
    split_res = analyze_splits(train_rows, dev_rows)

    print("2/4 Analyzing gold answer structure, length shift, clean_answer & question-echo...")
    style_train = analyze_style_and_echo(train_rows, "train")
    style_dev = analyze_style_and_echo(dev_rows, "dev")
    examples = pick_representative_examples(train_rows)

    print("3/4 Auditing script fidelity, code-mixing, digits & Assamese/Bangla orthography...")
    script_res = analyze_scripts_and_orthography(train_rows, dev_rows)

    print("4/4 Evaluating PureBM25 exemplar retrieval alignment (k=1..4, gating & pool filtering)...")
    bm25_res = analyze_bm25_exemplars(train_rows, dev_rows)

    full_data = {
        "splits_and_sampling": split_res,
        "style_train": style_train,
        "style_dev": style_dev,
        "representative_train_examples": examples,
        "scripts_and_orthography": script_res,
        "bm25_exemplars": bm25_res,
    }
    out_json = OUT_DIR / "deep_forensics_2b.json"
    out_json.write_text(json.dumps(full_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved complete quantitative forensics JSON to {out_json}")


if __name__ == "__main__":
    main()
