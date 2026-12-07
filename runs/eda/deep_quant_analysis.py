"""Deep quantitative forensics for BLP-2027 Subtask 2B:
1. Counterfactual BS-F1 gains on E1_lora_minimal (5,146 dev rows)
2. Truncation, UTF-8 \ufffd corruption, repetition loops, Script=0, and digit-script audit across train/dev & runs
3. PureBM25 Exemplar Bank score vs verbatim-copy audit on matched smoke rows & full dev
4. Top-quartile (BS-F1 >= 65) optimal (min_words, max_words, max_chars) windows per (lang, region)
5. All 18 categories quantitative profile (for RAG_CATEGORIES selection)
Strictly reads ONLY train/all.jsonl, dev/all.jsonl, and completed dev CSVs. NEVER reads dev_test or sealed_dev_test.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"d:\TaskQA")
EDA_DIR = ROOT / "runs" / "eda"
DATA_DIR = ROOT / "external" / "blp27_task2" / "data"

E1_CSV = ROOT / r"runs\kaggle\taskqa-e1-lora-minimal\20261204T205247\taskqa_runs\20261204T134947_E1_lora_minimal_8963f7de\best_dev_scores.csv"
SMOKE_CSVS = {
    "W0_qwen25_7b": ROOT / r"runs\kaggle\taskqa-e4-lora-as-up-smoke\20261204T193553\taskqa_runs\20261204T122558_E4_lora_as_up_b898a2cb\best_dev_scores.csv",
    "W0_qwen25_14b": ROOT / r"runs\kaggle\taskqa-e4-lora-as-up-smoke14b\20261204T193927\taskqa_runs\20261204T122849_E4_lora_as_up_66149752\best_dev_scores.csv",
    "W0_qwen25_32b": ROOT / r"runs\kaggle\taskqa-e4-lora-as-up-smoke32b\20261204T194444\taskqa_runs\20261204T123452_E4_lora_as_up_65ea9b2b\best_dev_scores.csv",
    "W2_qwen3_14b": ROOT / r"runs\kaggle\taskqa-e13-unimax-clean-v1-smokeq314b\20261204T204155\taskqa_runs\20261204T133958_E13_unimax_clean_v1_93fedb27\best_dev_scores.csv",
    "W2_qwen3_32b": ROOT / r"runs\kaggle\taskqa-e13-unimax-clean-v1-smokeq332b\20261204T205528\taskqa_runs\20261204T135400_E13_unimax_clean_v1_ccf2fd76\best_dev_scores.csv",
}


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


def rep3_ratio(text: str) -> float:
    ws = unicode_word_tokens(text)
    if len(ws) < 6:
        return 0.0
    ng = [tuple(ws[i : i + 3]) for i in range(len(ws) - 2)]
    return 1.0 - (len(set(ng)) / max(1, len(ng)))


def rep1_max_share(text: str) -> float:
    ws = unicode_word_tokens(text)
    if len(ws) < 8:
        return 0.0
    c = Counter(ws)
    return c.most_common(1)[0][1] / len(ws)


def is_degenerate_loop(text: str) -> bool:
    return rep3_ratio(text) >= 0.28 or rep1_max_share(text) >= 0.35


def ends_clean_punct(text: str) -> bool:
    s = str(text or "").strip()
    return bool(s) and s[-1] in "।.!?\"')]”’"


def q_stem_overlap(q: str, ans: str) -> float:
    qt = set(unicode_word_tokens(q))
    # Remove common short question words across 4 langs
    q_stops = {
        "কি", "কী", "কে", "কেন", "কখন", "কোথায়", "কত", "কোন", "কোনটি", "কিভাবে", "কীভাবে", "কাকে", "কয়টি", "হয়", "বলে", "বলতে",
        "কিমান", "কিয়", "কেনেকৈ", "ক’ত", "কোনটো", "কোনখন", "হৈছে", "মানে",
        "क्या", "कौन", "कब", "कहाँ", "कहां", "कैसे", "क्यों", "कितने", "कितना", "कितनी", "किस", "किसे", "है", "हैं", "था", "थी", "थे", "में", "का", "की", "के", "को", "से",
        "what", "who", "when", "where", "why", "how", "which", "is", "are", "was", "were", "do", "does", "did", "can", "in", "of", "the", "a", "an", "to", "for",
    }
    content_q = {w for w in qt if w not in q_stops and len(w) >= 2}
    if not content_q:
        return 1.0
    first_sent = re.split(r"[।.!?\n]", str(ans or "").strip())[0]
    at = set(unicode_word_tokens(first_sent))
    return len(content_q & at) / len(content_q)


class PureBM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.doc_len = [len(d) for d in docs]
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 1.0
        dl_norm = [k1 * (1.0 - b + b * dl / max(1e-6, self.avgdl)) for dl in self.doc_len]
        df = Counter()
        postings = defaultdict(list)
        for i, d in enumerate(docs):
            tf = Counter(d)
            for term, f in tf.items():
                df[term] += 1
                postings[term].append((i, f))
        self.idf = {term: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
        self.weighted_postings = {
            term: [(doc_i, self.idf[term] * (f * (k1 + 1.0)) / (f + dl_norm[doc_i])) for doc_i, f in plist]
            for term, plist in postings.items()
        }

    def scores(self, query_tokens):
        out = [0.0] * self.n
        for t in query_tokens:
            plist = self.weighted_postings.get(t)
            if plist:
                for doc_i, w in plist:
                    out[doc_i] += w
        return out


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    e1 = pd.read_csv(E1_CSV)
    e1["prediction"] = e1["prediction"].fillna("").astype(str)
    e1["reference"] = e1["reference"].fillna("").astype(str)
    e1["question"] = e1["question"].fillna("").astype(str)
    e1["pred_chars"] = e1["prediction"].str.len()
    e1["gold_chars"] = e1["reference"].str.len()
    e1["has_ufffd"] = e1["prediction"].str.contains("\ufffd", regex=False)
    e1["ends_punct"] = e1["prediction"].apply(ends_clean_punct)
    e1["rep3"] = e1["prediction"].apply(rep3_ratio)
    e1["is_loop"] = e1["prediction"].apply(is_degenerate_loop)
    # Truncation heuristic: no terminal punctuation AND pred_words >= 15 (not a 1-4w bare noun)
    e1["is_truncated"] = (~e1["ends_punct"]) & (e1["pred_words"] >= 15)
    e1["pred_q_echo"] = [q_stem_overlap(q, p) for q, p in zip(e1["question"], e1["prediction"])]
    e1["gold_q_echo"] = [q_stem_overlap(q, g) for q, g in zip(e1["question"], e1["reference"])]

    results = {}

    # --- 1. Counterfactuals on E1_lora_minimal ---
    slice_medians = e1.groupby("lang_region")["BS_F1"].median().to_dict()
    lang_medians = e1.groupby("lang")["BS_F1"].median().to_dict()
    slice_means = e1.groupby("lang_region")["BS_F1"].mean().to_dict()

    base_by_lang = e1.groupby("lang")["BS_F1"].mean().to_dict()
    base_macro = float(np.mean(list(base_by_lang.values())))

    def eval_counterfactual(mask_series: pd.Series, target_mode: str = "slice_median") -> dict:
        cf_f1 = e1["BS_F1"].copy()
        for idx in e1.index[mask_series]:
            lr = e1.loc[idx, "lang_region"]
            lg = e1.loc[idx, "lang"]
            target = slice_medians[lr] if target_mode == "slice_median" else lang_medians[lg]
            # Only lift if below target (counterfactual: fixing underperforming short/broken answers to median)
            # Wait: also compute exact unconditional replacement vs max(BS_F1, median) so both are crystal clear!
            cf_f1.loc[idx] = target
        cf_uncond_lang = e1.assign(cf=cf_f1).groupby("lang")["cf"].mean().to_dict()
        cf_uncond_macro = float(np.mean(list(cf_uncond_lang.values())))

        cf_f1_lift = e1["BS_F1"].copy()
        for idx in e1.index[mask_series]:
            lr = e1.loc[idx, "lang_region"]
            lg = e1.loc[idx, "lang"]
            target = slice_medians[lr] if target_mode == "slice_median" else lang_medians[lg]
            if cf_f1_lift.loc[idx] < target:
                cf_f1_lift.loc[idx] = target
        cf_lift_lang = e1.assign(cf=cf_f1_lift).groupby("lang")["cf"].mean().to_dict()
        cf_lift_macro = float(np.mean(list(cf_lift_lang.values())))

        counts_by_lang = e1[mask_series].groupby("lang").size().to_dict()
        mean_f1_subset = e1[mask_series].groupby("lang")["BS_F1"].mean().to_dict()
        return {
            "total_rows": int(mask_series.sum()),
            "pct_of_dev": round(100.0 * mask_series.mean(), 2),
            "counts_by_lang": {lg: int(counts_by_lang.get(lg, 0)) for lg in ["as", "bn", "en", "hi"]},
            "pct_by_lang": {
                lg: round(100.0 * counts_by_lang.get(lg, 0) / len(e1[e1["lang"] == lg]), 2)
                for lg in ["as", "bn", "en", "hi"]
            },
            "subset_mean_BS_F1_by_lang": {lg: round(float(mean_f1_subset.get(lg, 0.0)), 2) for lg in ["as", "bn", "en", "hi"]},
            "exact_replacement_with_median": {
                "new_macro_BS_F1": round(cf_uncond_macro, 4),
                "delta_macro_BS_F1": round(cf_uncond_macro - base_macro, 4),
                "delta_by_lang": {lg: round(cf_uncond_lang[lg] - base_by_lang[lg], 4) for lg in ["as", "bn", "en", "hi"]},
                "macro_points_contributed_by_lang": {
                    lg: round((cf_uncond_lang[lg] - base_by_lang[lg]) / 4.0, 4) for lg in ["as", "bn", "en", "hi"]
                },
            },
            "floor_at_median_if_below": {
                "new_macro_BS_F1": round(cf_lift_macro, 4),
                "delta_macro_BS_F1": round(cf_lift_macro - base_macro, 4),
                "delta_by_lang": {lg: round(cf_lift_lang[lg] - base_by_lang[lg], 4) for lg in ["as", "bn", "en", "hi"]},
                "macro_points_contributed_by_lang": {
                    lg: round((cf_lift_lang[lg] - base_by_lang[lg]) / 4.0, 4) for lg in ["as", "bn", "en", "hi"]
                },
            },
        }

    results["e1_baseline"] = {
        "macro_BS_F1": round(base_macro, 4),
        "by_lang_mean_BS_F1": {k: round(v, 4) for k, v in base_by_lang.items()},
        "slice_median_BS_F1": {k: round(v, 4) for k, v in slice_medians.items()},
        "lang_median_BS_F1": {k: round(v, 4) for k, v in lang_medians.items()},
        "slice_mean_BS_F1": {k: round(v, 4) for k, v in slice_means.items()},
    }

    results["counterfactuals"] = {
        "lt_8w_to_slice_median": eval_counterfactual(e1["pred_words"] < 8, "slice_median"),
        "lt_8w_to_lang_median": eval_counterfactual(e1["pred_words"] < 8, "lang_median"),
        "lt_5w_bare_fragment_to_slice_median": eval_counterfactual(e1["pred_words"] <= 4, "slice_median"),
        "lt_12w_to_slice_median": eval_counterfactual(e1["pred_words"] < 12, "slice_median"),
        "truncated_192tok_to_slice_median": eval_counterfactual(e1["is_truncated"], "slice_median"),
        "degenerate_loops_to_slice_median": eval_counterfactual(e1["is_loop"], "slice_median"),
        "script_zero_to_slice_median": eval_counterfactual(e1["Script"] < 100.0, "slice_median"),
        "combined_fixable_pathology_lt8w_or_loop_or_trunc": eval_counterfactual(
            (e1["pred_words"] < 8) | e1["is_loop"] | e1["is_truncated"], "slice_median"
        ),
    }

    # --- 2. Full Pathology Rates on E1 by Slice ---
    slice_pathologies = {}
    for sk, grp in e1.groupby("lang_region"):
        slice_pathologies[sk] = {
            "n": int(len(grp)),
            "BS_F1": round(float(grp["BS_F1"].mean()), 2),
            "BS_P": round(float(grp["BS_P"].mean()), 2),
            "BS_R": round(float(grp["BS_R"].mean()), 2),
            "median_BS_F1": round(float(grp["BS_F1"].median()), 2),
            "pct_pw_le_4": round(100.0 * (grp["pred_words"] <= 4).mean(), 2),
            "pct_pw_lt_8": round(100.0 * (grp["pred_words"] < 8).mean(), 2),
            "pct_pw_5_12": round(100.0 * ((grp["pred_words"] >= 5) & (grp["pred_words"] <= 12)).mean(), 2),
            "pct_pw_gt_65": round(100.0 * (grp["pred_words"] > 65).mean(), 2),
            "pct_truncated_no_end_punct": round(100.0 * grp["is_truncated"].mean(), 2),
            "pct_ufffd_broken_utf8": round(100.0 * grp["has_ufffd"].mean(), 2),
            "pct_degenerate_loop": round(100.0 * grp["is_loop"].mean(), 2),
            "pct_script_fail": round(100.0 * (grp["Script"] < 100.0).mean(), 2),
            "pct_gold_le_4w": round(100.0 * (grp["gold_words"] <= 4).mean(), 2),
            "pct_gold_gt_65w": round(100.0 * (grp["gold_words"] > 65).mean(), 2),
            "mean_pred_q_echo": round(float(grp["pred_q_echo"].mean()), 3),
            "mean_gold_q_echo": round(float(grp["gold_q_echo"].mean()), 3),
        }
    results["e1_slice_pathologies"] = slice_pathologies

    # --- 3. Digit script & length audit on Gold Data (train & dev) ---
    train_rows = read_jsonl(DATA_DIR / "train" / "all.jsonl")
    dev_rows = read_jsonl(DATA_DIR / "dev" / "all.jsonl")

    digit_audit = {}
    for split_name, rows in [("train", train_rows), ("dev", dev_rows)]:
        by_sk = defaultdict(list)
        for r in rows:
            by_sk[f"{r['lang']}_{r['region']}"].append(r)
        digit_audit[split_name] = {}
        for sk, grp in sorted(by_sk.items()):
            has_ascii = sum(1 for r in grp if any("0" <= c <= "9" for c in r["answer"]))
            has_bn = sum(1 for r in grp if any("\u09e6" <= c <= "\u09ef" for c in r["answer"]))
            has_hi = sum(1 for r in grp if any("\u0966" <= c <= "\u096f" for c in r["answer"]))
            w_arr = np.array([len(unicode_word_tokens(r["answer"])) for r in grp])
            c_arr = np.array([len(r["answer"]) for r in grp])
            # Estimate Qwen BPE token length for Indic vs English based on observed smoke char-to-192-token ratio:
            # Observed exact 192-token cutoffs: as=163 chars (~1.178 tok/ch), bn=184 chars (~1.043 tok/ch), hi=204 chars (~0.941 tok/ch), en=780 chars (~0.246 tok/ch)
            lg = sk.split("_")[0]
            tok_per_char = {"as": 192 / 163.0, "bn": 192 / 184.0, "hi": 192 / 204.0, "en": 192 / 780.0}[lg]
            est_toks = c_arr * tok_per_char
            digit_audit[split_name][sk] = {
                "n": len(grp),
                "pct_has_ascii_0_9": round(100.0 * has_ascii / len(grp), 2),
                "pct_has_bengali_digits": round(100.0 * has_bn / len(grp), 2),
                "pct_has_devanagari_digits": round(100.0 * has_hi / len(grp), 2),
                "gold_words_p25_p50_p75_p90": [round(float(x), 1) for x in np.percentile(w_arr, [25, 50, 75, 90])],
                "gold_chars_p25_p50_p75_p90": [round(float(x), 1) for x in np.percentile(c_arr, [25, 50, 75, 90])],
                "est_pct_exceeding_192_qwen_tokens": round(100.0 * float((est_toks > 192).mean()), 2),
                "est_pct_exceeding_320_qwen_tokens": round(100.0 * float((est_toks > 320).mean()), 2),
                "est_pct_exceeding_384_qwen_tokens": round(100.0 * float((est_toks > 384).mean()), 2),
            }
    results["gold_digit_and_token_budget_audit"] = digit_audit

    # --- 4. Smoke Runs Diagnostic Table (truncation, ufffd, loops, digits, exemplar copying) ---
    # Build exact FILTER_EXEMPLARS bank from train_rows to inspect retrieved Exemplar 1 on the 48 smoke rows!
    filt_by_key = defaultdict(list)
    raw_by_key = defaultdict(list)
    for r in train_rows:
        rr = dict(r)
        raw_by_key[(rr["lang"], rr["region"])].append(rr)
        if rr["lang"] == "as":
            rr["question"] = rr["question"].replace("\u09b0", "\u09f0")
            rr["answer"] = rr["answer"].replace("\u09b0", "\u09f0")
        ans = rr["answer"].strip()
        nw = len(unicode_word_tokens(ans))
        lo_w, hi_w = (8, 55) if (rr["lang"], rr["region"]) == ("bn", "in") else (10, 65)
        # simple script ok
        if nw < lo_w or nw > hi_w or len(ans) > 330 or ans.count("\n") > 2:
            continue
        filt_by_key[(rr["lang"], rr["region"])].append(rr)

    bm25_filt = {k: PureBM25([unicode_word_tokens(x["question"]) for x in v]) for k, v in filt_by_key.items()}
    bm25_raw = {k: PureBM25([unicode_word_tokens(x["question"]) for x in v]) for k, v in raw_by_key.items()}

    smoke_dfs = {k: pd.read_csv(p) for k, p in SMOKE_CSVS.items()}
    smoke_ids = smoke_dfs["W2_qwen3_14b"]["id"].tolist()
    smoke_dfs["E1_full_qwen25_7b"] = e1.set_index("id").loc[smoke_ids].reset_index()

    smoke_diag = {}
    for rname, sdf in smoke_dfs.items():
        sdf = sdf.copy()
        sdf["prediction"] = sdf["prediction"].fillna("").astype(str)
        sdf["pred_chars"] = sdf["prediction"].str.len()
        sdf["has_ufffd"] = sdf["prediction"].str.contains("\ufffd", regex=False)
        sdf["ends_punct"] = sdf["prediction"].apply(ends_clean_punct)
        sdf["is_trunc"] = (~sdf["ends_punct"]) & (sdf["pred_words"] >= 15)
        sdf["is_loop"] = sdf["prediction"].apply(is_degenerate_loop)
        sdf["has_ascii_dig"] = sdf["prediction"].apply(lambda s: any("0" <= c <= "9" for c in s))
        sdf["has_bn_dig"] = sdf["prediction"].apply(lambda s: any("\u09e6" <= c <= "\u09ef" for c in s))
        by_lg_diag = {}
        for lg, g in sdf.groupby("lang"):
            by_lg_diag[lg] = {
                "BS_F1": round(float(g["BS_F1"].mean()), 2),
                "BS_P": round(float(g["BS_P"].mean()), 2),
                "BS_R": round(float(g["BS_R"].mean()), 2),
                "ROUGE_L": round(float(g["ROUGE_L"].mean()), 2),
                "pred_words": round(float(g["pred_words"].mean()), 1),
                "gold_words": round(float(g["gold_words"].mean()), 1),
                "pred_chars": round(float(g["pred_chars"].mean()), 1),
                "trunc_count_of_12": int(g["is_trunc"].sum()),
                "ufffd_count_of_12": int(g["has_ufffd"].sum()),
                "loop_count_of_12": int(g["is_loop"].sum()),
                "ascii_dig_rows": int(g["has_ascii_dig"].sum()),
                "bn_dig_rows": int(g["has_bn_dig"].sum()),
            }
        smoke_diag[rname] = {
            "macro_BS_F1": round(float(np.mean([v["BS_F1"] for v in by_lg_diag.values()])), 2),
            "macro_BS_P": round(float(np.mean([v["BS_P"] for v in by_lg_diag.values()])), 2),
            "macro_BS_R": round(float(np.mean([v["BS_R"] for v in by_lg_diag.values()])), 2),
            "by_lang": by_lg_diag,
        }
    results["smoke_diagnostics"] = smoke_diag

    # Check Exemplar copying on the 48 smoke rows in W2_qwen3_14b and W0_qwen25_14b!
    dev_map = {r["id"]: r for r in dev_rows}
    exemplar_copy_events = []
    w2_14 = smoke_dfs["W2_qwen3_14b"].set_index("id")
    w2_32 = smoke_dfs["W2_qwen3_32b"].set_index("id")
    w0_14 = smoke_dfs["W0_qwen25_14b"].set_index("id")
    e1_sm = smoke_dfs["E1_full_qwen25_7b"].set_index("id")

    for sid in smoke_ids:
        r = dev_map[sid]
        key = (r["lang"], r["region"])
        q_txt = r["question"].replace("\u09b0", "\u09f0") if r["lang"] == "as" else r["question"]
        q_toks = unicode_word_tokens(q_txt)
        items = filt_by_key[key]
        sc = bm25_filt[key].scores(q_toks)
        ranked = sorted(range(len(items)), key=lambda i: sc[i] * (1.30 if items[i].get("category") == r["category"] else 1.0), reverse=True)
        top_i = ranked[0]
        top_ex = items[top_i]
        raw_bm25 = sc[top_i]
        # Compute word overlap between W2_14b prediction and top_ex["answer"]
        p_toks = unicode_word_tokens(w2_14.loc[sid, "prediction"])
        ex_toks = unicode_word_tokens(top_ex["answer"])
        ov = sum((Counter(p_toks) & Counter(ex_toks)).values()) / max(1, min(len(p_toks), len(ex_toks)))
        exemplar_copy_events.append({
            "id": sid,
            "lang": r["lang"],
            "category": r["category"],
            "top1_raw_bm25": round(raw_bm25, 2),
            "pred_ex1_overlap": round(ov, 2),
            "W2_14b_F1": float(w2_14.loc[sid, "BS_F1"]),
            "W2_32b_F1": float(w2_32.loc[sid, "BS_F1"]),
            "W0_14b_F1": float(w0_14.loc[sid, "BS_F1"]),
            "E1_no_ex_F1": float(e1_sm.loc[sid, "BS_F1"]),
            "question": r["question"],
            "ex1_question": top_ex["question"],
            "ex1_answer_head": top_ex["answer"][:140],
            "w2_14b_pred_head": str(w2_14.loc[sid, "prediction"])[:140],
        })
    results["smoke_exemplar_copy_audit"] = exemplar_copy_events

    # --- 5. Optimal (min_words, max_words, max_chars) from Top-Quartile / BS-F1 >= 65 in E1_lora_minimal ---
    optimal_windows = {}
    for sk, grp in e1.groupby("lang_region"):
        hi_q = grp[grp["BS_F1"] >= 65.0]
        top25 = grp[grp["BS_F1"] >= grp["BS_F1"].quantile(0.75)]
        # Also compute BS-F1 across word-count bins to verify empirically where F1 peaks!
        bins = [(1, 4), (5, 9), (10, 14), (15, 19), (20, 24), (25, 29), (30, 39), (40, 49), (50, 65), (66, 999)]
        bin_curve = {}
        for lo, hi_b in bins:
            sub_b = grp[(grp["pred_words"] >= lo) & (grp["pred_words"] <= hi_b)]
            if len(sub_b) >= 3:
                bin_curve[f"{lo}-{hi_b}w"] = {
                    "n": int(len(sub_b)),
                    "BS_F1": round(float(sub_b["BS_F1"].mean()), 2),
                    "BS_P": round(float(sub_b["BS_P"].mean()), 2),
                    "BS_R": round(float(sub_b["BS_R"].mean()), 2),
                }
        # Note: in E1, Indic predictions were artificially truncated at ~192 tokens (~163-205 chars),
        # so we ALSO look at GOLD words/chars on BS-F1>=65 AND untruncated high-scoring predictions!
        hi_untrunc = hi_q[~hi_q["is_truncated"]]
        src = hi_q if len(hi_q) >= 10 else top25
        optimal_windows[sk] = {
            "n_slice": int(len(grp)),
            "n_ge_65": int(len(hi_q)),
            "pct_ge_65": round(100.0 * len(hi_q) / len(grp), 2),
            "n_ge_65_untruncated": int(len(hi_untrunc)),
            "q75_threshold_BS_F1": round(float(grp["BS_F1"].quantile(0.75)), 2),
            "ge65_pred_words_p10_p25_p50_p75_p90": [round(float(x), 1) for x in np.percentile(src["pred_words"], [10, 25, 50, 75, 90])],
            "ge65_pred_chars_p10_p25_p50_p75_p90": [round(float(x), 1) for x in np.percentile(src["pred_chars"], [10, 25, 50, 75, 90])],
            "ge65_gold_words_p25_p50_p75_p90": [round(float(x), 1) for x in np.percentile(src["gold_words"], [25, 50, 75, 90])],
            "ge65_gold_chars_p25_p50_p75_p90": [round(float(x), 1) for x in np.percentile(src["gold_chars"], [25, 50, 75, 90])],
            "top25pct_pred_words_p25_p50_p75_p90": [round(float(x), 1) for x in np.percentile(top25["pred_words"], [25, 50, 75, 90])],
            "top25pct_pred_chars_p25_p50_p75_p90": [round(float(x), 1) for x in np.percentile(top25["pred_chars"], [25, 50, 75, 90])],
            "all_gold_words_p25_p50_p75": [round(float(x), 1) for x in np.percentile(grp["gold_words"], [25, 50, 75])],
            "all_gold_chars_p25_p50_p75": [round(float(x), 1) for x in np.percentile(grp["gold_chars"], [25, 50, 75])],
            "pred_word_bin_curve": bin_curve,
        }
    results["optimal_length_windows_analysis"] = optimal_windows

    (EDA_DIR / "quant_analysis_raw.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote quant_analysis_raw.json successfully!")

    # Print key highlights to console
    print("\n=== COUNTERFACTUALS ON E1_LORA_MINIMAL (Base Macro BS-F1 = {:.4f}) ===".format(base_macro))
    for k, v in results["counterfactuals"].items():
        ex = v["exact_replacement_with_median"]
        fl = v["floor_at_median_if_below"]
        print(
            f"  {k:50s}: n={v['total_rows']:4d} ({v['pct_of_dev']:5.2f}%) | "
            f"exact_med: +{ex['delta_macro_BS_F1']:.4f} (-> {ex['new_macro_BS_F1']:.2f}) per_lang_dF1={ex['delta_by_lang']} | "
            f"floor_med: +{fl['delta_macro_BS_F1']:.4f} (-> {fl['new_macro_BS_F1']:.2f})"
        )

    print("\n=== E1 SLICE PATHOLOGIES ===")
    print(pd.DataFrame(slice_pathologies).T.to_string())

    print("\n=== SMOKE EXEMPLAR COPY AUDIT (rows with pred_ex1_overlap >= 0.45) ===")
    for ev in exemplar_copy_events:
        if ev["pred_ex1_overlap"] >= 0.45:
            print(
                f"  {ev['id']} ({ev['lang']}, bm25={ev['top1_raw_bm25']:5.2f}, ov={ev['pred_ex1_overlap']:.2f}) | "
                f"W2_14b={ev['W2_14b_F1']:5.2f} vs E1_no_ex={ev['E1_no_ex_F1']:5.2f} | Q={ev['question'][:45]} | EX_Q={ev['ex1_question'][:45]}"
            )


if __name__ == "__main__":
    main()
