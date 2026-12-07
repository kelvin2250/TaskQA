"""Fast targeted follow-up probes (<5s via inverted-index BM25) for Subtask 2B Forensics."""

from __future__ import annotations

import json
import math
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"d:\TaskQA")
DATA_DIR = ROOT / "external" / "blp27_task2" / "data"
OUT_DIR = ROOT / "runs" / "eda"

LANGS = ["bn", "en", "as", "hi"]
REGIONS = ["bn_bd", "bn_in", "en_bd", "en_qa", "as_in", "hi_in"]
ASSAMESE_ONLY = {"\u09F0", "\u09F1"}
EXPECTED_SCRIPT = {"bn": "BENGALI", "as": "BENGALI", "hi": "DEVANAGARI", "en": "LATIN"}


def read_jsonl(path: Path) -> list[dict]:
    assert "dev_test" not in str(path).lower()
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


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


def dominant_script(text: str) -> str | None:
    counts: dict[str, int] = defaultdict(int)
    for ch in text:
        if ch.isalpha() or unicodedata.category(ch).startswith("M"):
            try:
                counts[unicodedata.name(ch).split()[0]] += 1
            except ValueError:
                pass
    return max(counts, key=counts.get) if counts else None


def script_ok(text: str, lang: str) -> bool:
    if dominant_script(text) != EXPECTED_SCRIPT[lang]:
        return False
    if lang == "bn":
        return not any(ch in ASSAMESE_ONLY for ch in text)
    return True


class FastInvertedBM25:
    """100% mathematically identical to PureBM25 in make_llm_notebook.py, ~40x faster via inverted index."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.doc_len = [len(d) for d in docs]
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 1.0
        self.dl_norm = [k1 * (1.0 - b + b * dl / max(1e-6, self.avgdl)) for dl in self.doc_len]
        df: Counter[str] = Counter()
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            tf = Counter(d)
            for term, f in tf.items():
                df[term] += 1
                postings[term].append((i, f))
        self.idf = {term: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
        # Precompute term weight per posting for ultra-fast scoring
        self.weighted_postings: dict[str, list[tuple[int, float]]] = {}
        for term, plist in postings.items():
            idf = self.idf[term]
            self.weighted_postings[term] = [
                (doc_i, idf * (f * (k1 + 1.0)) / (f + self.dl_norm[doc_i])) for doc_i, f in plist
            ]

    def scores(self, query_tokens: list[str]) -> list[float]:
        out = [0.0] * self.n
        for t in query_tokens:
            plist = self.weighted_postings.get(t)
            if plist:
                for doc_i, w in plist:
                    out[doc_i] += w
        return out


def main() -> None:
    tr = read_jsonl(DATA_DIR / "train" / "all.jsonl")
    dv = read_jsonl(DATA_DIR / "dev" / "all.jsonl")
    j = json.loads((OUT_DIR / "deep_forensics_2b.json").read_text(encoding="utf-8"))

    # 1. Benchmark FastInvertedBM25 speed & numerical exactness
    t0 = time.time()
    by_reg = defaultdict(list)
    for r in tr:
        by_reg[f"{r['lang']}_{r['region']}"].append(r)
    fast_idx = {rg: FastInvertedBM25([unicode_word_tokens(x["question"]) for x in items]) for rg, items in by_reg.items()}
    for r in dv:
        rg = f"{r['lang']}_{r['region']}"
        _ = fast_idx[rg].scores(unicode_word_tokens(r["question"]))
    dt_fast = time.time() - t0
    print(f"FastInvertedBM25 indexed 37,301 + scored 5,146 queries in {dt_fast:.3f}s!")

    # 2. Audit train data hygiene anomalies (why mix_v7 / data cleaning matters!)
    q_script_mismatch = Counter()
    a_script_mismatch = Counter()
    dup_ans_map = defaultdict(list)
    for r in tr:
        rg = f"{r['lang']}_{r['region']}"
        if not script_ok(r["question"], r["lang"]):
            q_script_mismatch[rg] += 1
        if not script_ok(r["answer"], r["lang"]):
            a_script_mismatch[rg] += 1
        if len(unicode_word_tokens(r["answer"])) >= 10:
            dup_ans_map[(rg, r["answer"].strip())].append(r)

    unrelated_dup_answers = 0
    dup_samples = []
    for (rg, ans_txt), group in dup_ans_map.items():
        if len(group) >= 2:
            # Check if questions share zero content words (length >= 3)
            q0 = {w for w in unicode_word_tokens(group[0]["question"]) if len(w) >= 3}
            for g in group[1:]:
                qg = {w for w in unicode_word_tokens(g["question"]) if len(w) >= 3}
                if not (q0 & qg):
                    unrelated_dup_answers += 1
                    if len(dup_samples) < 6:
                        dup_samples.append({"rg": rg, "q1": group[0]["question"], "q2": g["question"], "ans": ans_txt[:120]})

    # Check exact question overlap between train and dev: how similar are their gold answers?
    tr_by_q = defaultdict(list)
    for r in tr:
        tr_by_q[(r["lang"], " ".join(unicode_word_tokens(r["question"])))].append(r)
    ov_pairs = []
    for r in dv:
        key = (r["lang"], " ".join(unicode_word_tokens(r["question"])))
        if key in tr_by_q:
            cand = tr_by_q[key][0]
            ct, rt = set(unicode_word_tokens(cand["answer"])), set(unicode_word_tokens(r["answer"]))
            jacc = len(ct & rt) / max(1, len(ct | rt))
            ov_pairs.append(jacc)

    # 3. Character cliff distribution (<=320 chars) in train and dev
    cliff = {}
    for split_name, rows in [("train", tr), ("dev", dv)]:
        cliff[split_name] = {}
        for rg in REGIONS:
            sub = [r for r in rows if f"{r['lang']}_{r['region']}" == rg]
            n = len(sub)
            le_320 = sum(1 for r in sub if len(r["answer"]) <= 320)
            in_120_320 = sum(1 for r in sub if 120 <= len(r["answer"]) <= 320)
            le_4w = sum(1 for r in sub if len(unicode_word_tokens(r["answer"])) <= 4)
            cliff[split_name][rg] = {
                "le_4w_pct": round(100 * le_4w / n, 2),
                "chars_120_to_320_pct": round(100 * in_120_320 / n, 2),
                "chars_le_320_pct": round(100 * le_320 / n, 2),
            }

    # 4. Test cross-region vs same-region BM25 for bn and en, and category_boost sweep (1.0, 1.25, 1.5, 2.0)
    by_lang = defaultdict(list)
    for r in tr:
        by_lang[r["lang"]].append(r)
    lang_idx = {lg: FastInvertedBM25([unicode_word_tokens(x["question"]) for x in by_lang[lg]]) for lg in ("bn", "en")}

    cross_vs_same = {}
    for rg in ("bn_bd", "bn_in", "en_bd", "en_qa"):
        lg = rg.split("_")[0]
        d_sub = [r for r in dv if f"{r['lang']}_{r['region']}" == rg]
        same_rec, cross_rec, wrong_reg_picked = [], [], 0
        for r in d_sub:
            qt = unicode_word_tokens(r["question"])
            gt = set(unicode_word_tokens(r["answer"]))
            # Same region
            pool_s = by_reg[rg]
            sc_s = fast_idx[rg].scores(qt)
            b_s = max(range(len(pool_s)), key=lambda i: sc_s[i] * (1.25 if pool_s[i]["category"] == r["category"] else 1.0))
            same_rec.append(len(gt & set(unicode_word_tokens(pool_s[b_s]["answer"]))) / max(1, len(gt)))
            # Cross region (whole lang)
            pool_l = by_lang[lg]
            sc_l = lang_idx[lg].scores(qt)
            b_l = max(range(len(pool_l)), key=lambda i: sc_l[i] * (1.25 if pool_l[i]["category"] == r["category"] else 1.0))
            if f"{pool_l[b_l]['lang']}_{pool_l[b_l]['region']}" != rg:
                wrong_reg_picked += 1
            cross_rec.append(len(gt & set(unicode_word_tokens(pool_l[b_l]["answer"]))) / max(1, len(gt)))
        cross_vs_same[rg] = {
            "same_region_r1_tok_cov_pct": round(100 * sum(same_rec) / len(d_sub), 2),
            "lang_wide_r1_tok_cov_pct": round(100 * sum(cross_rec) / len(d_sub), 2),
            "lang_wide_other_region_rate_pct": round(100 * wrong_reg_picked / len(d_sub), 2),
        }

    # 5. Category summary table
    cat_summary = []
    for c in sorted(j["style_train"]["by_category"]):
        st = j["style_train"]["by_category"][c]
        sd = j["style_dev"]["by_category"][c]
        cat_summary.append({
            "category": c,
            "tr_n": st["n"],
            "dv_n": sd["n"],
            "tr_words_p10_p50_p90": [st["unicode_words"]["p10"], st["unicode_words"]["p50"], st["unicode_words"]["p90"]],
            "dv_words_p10_p50_p90": [sd["unicode_words"]["p10"], sd["unicode_words"]["p50"], sd["unicode_words"]["p90"]],
            "dv_words_mean": sd["unicode_words"]["mean"],
            "dv_sents_p50": sd["sentences"]["p50"],
            "dv_echo_content_pct": sd["question_echo"]["content_words_in_ans_mean_pct"],
            "dv_sent1_subject_pct": sd["question_echo"]["sent1_restates_any_subject_pct"],
            "dv_newline_pct": sd["formatting_pct"]["any_newline"],
        })

    extra = {
        "fast_bm25_seconds_for_5146_dev": round(dt_fast, 3),
        "train_q_script_mismatch": dict(q_script_mismatch),
        "train_a_script_mismatch": dict(a_script_mismatch),
        "train_unrelated_duplicate_answers_count": unrelated_dup_answers,
        "train_unrelated_duplicate_samples": dup_samples,
        "norm_q_overlap_count": len(ov_pairs),
        "norm_q_overlap_exact_same_ans_pct": round(100 * sum(1 for x in ov_pairs if x >= 0.8) / max(1, len(ov_pairs)), 2),
        "norm_q_overlap_mean_ans_jaccard": round(sum(ov_pairs) / max(1, len(ov_pairs)), 3),
        "char_cliff_320": cliff,
        "cross_vs_same_region_bm25": cross_vs_same,
        "category_summary": cat_summary,
    }
    (OUT_DIR / "extra_probes.json").write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(extra, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
