"""Forensics probe for E1_lora_minimal (5,146 dev rows) and W0/W2 smoke runs (48 matched dev rows).
Strictly reads ONLY train/all.jsonl, dev/all.jsonl, and best_dev_scores.csv / best_dev_summary.json / .log files.
NEVER touches dev_test or sealed_dev_test.
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"d:\TaskQA")
EDA_DIR = ROOT / "runs" / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

RUNS = {
    "E1_full_qwen25_7b": ROOT / r"runs\kaggle\taskqa-e1-lora-minimal\20261204T205247\taskqa_runs\20261204T134947_E1_lora_minimal_8963f7de\best_dev_scores.csv",
    "W0_smoke_e3_qwen25_7b": ROOT / r"runs\kaggle\taskqa-e3-lora-bm25-2s-smoke\20261204T193516\taskqa_runs\20261204T122452_E3_lora_bm25_2s_0bc9e2b0\best_dev_scores.csv",
    "W0_smoke_qwen25_7b": ROOT / r"runs\kaggle\taskqa-e4-lora-as-up-smoke\20261204T193553\taskqa_runs\20261204T122558_E4_lora_as_up_b898a2cb\best_dev_scores.csv",
    "W0_smoke_qwen25_14b": ROOT / r"runs\kaggle\taskqa-e4-lora-as-up-smoke14b\20261204T193927\taskqa_runs\20261204T122849_E4_lora_as_up_66149752\best_dev_scores.csv",
    "W0_smoke_qwen25_32b": ROOT / r"runs\kaggle\taskqa-e4-lora-as-up-smoke32b\20261204T194444\taskqa_runs\20261204T123452_E4_lora_as_up_65ea9b2b\best_dev_scores.csv",
    "W2_smoke_qwen3_14b": ROOT / r"runs\kaggle\taskqa-e13-unimax-clean-v1-smokeq314b\20261204T204155\taskqa_runs\20261204T133958_E13_unimax_clean_v1_93fedb27\best_dev_scores.csv",
    "W2_smoke_qwen3_32b": ROOT / r"runs\kaggle\taskqa-e13-unimax-clean-v1-smokeq332b\20261204T205528\taskqa_runs\20261204T135400_E13_unimax_clean_v1_ccf2fd76\best_dev_scores.csv",
}

LOG_FILES = {
    "W0_smoke_qwen25_14b": ROOT / r"runs\kaggle\taskqa-e4-lora-as-up-smoke14b\20261204T193927\taskqa-e4-lora-as-up-smoke14b.log",
    "W0_smoke_qwen25_32b": ROOT / r"runs\kaggle\taskqa-e4-lora-as-up-smoke32b\20261204T194444\taskqa-e4-lora-as-up-smoke32b.log",
    "W2_smoke_qwen3_14b": ROOT / r"runs\kaggle\taskqa-e13-unimax-clean-v1-smokeq314b\20261204T204155\taskqa-e13-unimax-clean-v1-smokeq314b.log",
    "W2_smoke_qwen3_32b": ROOT / r"runs\kaggle\taskqa-e13-unimax-clean-v1-smokeq332b\20261204T205528\taskqa-e13-unimax-clean-v1-smokeq332b.log",
    "E1_full_qwen25_7b": ROOT / r"runs\kaggle\taskqa-e1-lora-minimal\20261204T205247\taskqa-e1-lora-minimal.log",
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


def char_diagnostics(text: str) -> dict:
    s = str(text or "")
    latin_alpha = sum(1 for c in s if "A" <= c <= "Z" or "a" <= c <= "z")
    ascii_digits = sum(1 for c in s if "0" <= c <= "9")
    bn_digits = sum(1 for c in s if "\u09e6" <= c <= "\u09ef")
    hi_digits = sum(1 for c in s if "\u0966" <= c <= "\u096f")
    as_ra_wa = sum(1 for c in s if c in ("\u09f0", "\u09f1"))
    bn_ra = sum(1 for c in s if c == "\u09b0")
    dari = s.count("।")
    periods = s.count(".")
    ends_punct = bool(s.strip()) and s.strip()[-1] in "।.!?\"')]"
    latin_words = re.findall(r"[A-Za-z]{2,}", s)
    return {
        "chars": len(s),
        "words": len(unicode_word_tokens(s)),
        "latin_alpha": latin_alpha,
        "latin_words": latin_words,
        "ascii_digits": ascii_digits,
        "bn_digits": bn_digits,
        "hi_digits": hi_digits,
        "as_ra_wa": as_ra_wa,
        "bn_ra": bn_ra,
        "dari": dari,
        "periods": periods,
        "ends_punct": ends_punct,
    }


def extract_stdout_from_kaggle_log(log_path: Path) -> str:
    if not log_path.exists():
        return f"[MISSING: {log_path}]"
    raw = log_path.read_text(encoding="utf-8", errors="replace")
    try:
        arr = json.loads(raw)
        lines = []
        for item in arr:
            if item.get("stream_name") == "stdout":
                lines.append(item.get("data", ""))
        return "".join(lines)
    except Exception:
        return raw


def main():
    # 1. Extract clean stdout logs
    log_report = []
    for k, p in LOG_FILES.items():
        log_report.append(f"==================== LOG STDOUT: {k} ====================")
        log_report.append(extract_stdout_from_kaggle_log(p))
    (EDA_DIR / "kaggle_stdout_logs.txt").write_text("\n".join(log_report), encoding="utf-8")

    # 2. Load all runs
    dfs = {k: pd.read_csv(p) for k, p in RUNS.items()}
    smoke_ids = dfs["W2_smoke_qwen3_14b"]["id"].tolist()
    assert len(smoke_ids) == 48

    # Check matched 48 smoke IDs across ALL runs including E1_full
    smoke_comp_lines = []
    smoke_summary_table = []
    for rname in [
        "E1_full_qwen25_7b",
        "W0_smoke_e3_qwen25_7b",
        "W0_smoke_qwen25_7b",
        "W0_smoke_qwen25_14b",
        "W0_smoke_qwen25_32b",
        "W2_smoke_qwen3_14b",
        "W2_smoke_qwen3_32b",
    ]:
        sub = dfs[rname].set_index("id").loc[smoke_ids].reset_index()
        by_lg = sub.groupby("lang").agg(
            n=("BS_F1", "size"),
            BS_F1=("BS_F1", "mean"),
            BS_P=("BS_P", "mean"),
            BS_R=("BS_R", "mean"),
            ROUGE_L=("ROUGE_L", "mean"),
            pred_words=("pred_words", "mean"),
            gold_words=("gold_words", "mean"),
        )
        macro_f1 = by_lg["BS_F1"].mean()
        macro_p = by_lg["BS_P"].mean()
        macro_r = by_lg["BS_R"].mean()
        smoke_summary_table.append({
            "run": rname,
            "Macro_F1": round(macro_f1, 2),
            "Macro_P": round(macro_p, 2),
            "Macro_R": round(macro_r, 2),
            "as_F1": round(by_lg.loc["as", "BS_F1"], 2),
            "bn_F1": round(by_lg.loc["bn", "BS_F1"], 2),
            "en_F1": round(by_lg.loc["en", "BS_F1"], 2),
            "hi_F1": round(by_lg.loc["hi", "BS_F1"], 2),
            "as_words": round(by_lg.loc["as", "pred_words"], 1),
            "bn_words": round(by_lg.loc["bn", "pred_words"], 1),
            "en_words": round(by_lg.loc["en", "pred_words"], 1),
            "hi_words": round(by_lg.loc["hi", "pred_words"], 1),
        })

    smoke_comp_lines.append("=== MATCHED 48 SMOKE DEV IDS SUMMARY ===")
    smoke_comp_lines.append(pd.DataFrame(smoke_summary_table).to_string(index=False))
    smoke_comp_lines.append("\n")

    # Detailed row-by-row dump for all 48 smoke IDs
    key_runs = [
        "E1_full_qwen25_7b",
        "W0_smoke_qwen25_14b",
        "W0_smoke_qwen25_32b",
        "W2_smoke_qwen3_14b",
        "W2_smoke_qwen3_32b",
    ]
    indexed = {k: dfs[k].set_index("id") for k in key_runs}
    for sid in smoke_ids:
        base_r = indexed["W2_smoke_qwen3_14b"].loc[sid]
        gd = char_diagnostics(base_r["reference"])
        smoke_comp_lines.append("=" * 100)
        smoke_comp_lines.append(
            f"ID={sid} | lang={base_r['lang']} | region={base_r['region']} | cat={base_r['category']} | "
            f"gold_w={gd['words']} gold_ch={gd['chars']} gold_ascii_dig={gd['ascii_digits']} gold_bn_dig={gd['bn_digits']} gold_latin={gd['latin_words']}"
        )
        smoke_comp_lines.append(f"Q   : {base_r['question']}")
        smoke_comp_lines.append(f"GOLD: {base_r['reference']}")
        for kr in key_runs:
            rr = indexed[kr].loc[sid]
            pdg = char_diagnostics(rr["prediction"])
            smoke_comp_lines.append(
                f"  [{kr:21s}] F1={rr['BS_F1']:5.2f} (P={rr['BS_P']:5.2f}, R={rr['BS_R']:5.2f}, RL={rr['ROUGE_L']:5.2f}) | "
                f"w={pdg['words']:2d} ch={pdg['chars']:3d} end_ok={pdg['ends_punct']} "
                f"dig(0-9={pdg['ascii_digits']},bn={pdg['bn_digits']}) lat={pdg['latin_words']}"
            )
            smoke_comp_lines.append(f"     PRED: {rr['prediction']}")

    (EDA_DIR / "smoke_side_by_side.txt").write_text("\n".join(smoke_comp_lines), encoding="utf-8")

    # 3. Dump Worst-30 per language on E1_lora_minimal + full stats
    e1 = dfs["E1_full_qwen25_7b"].copy()
    e1["pred_chars"] = e1["prediction"].astype(str).str.len()
    e1["gold_chars"] = e1["reference"].astype(str).str.len()
    e1["ends_punct"] = e1["prediction"].astype(str).str.strip().apply(lambda s: bool(s) and s[-1] in "।.!?\"')]")

    worst30_dump = {}
    worst30_txt = []
    for lg in ["as", "bn", "hi", "en"]:
        sub = e1[e1["lang"] == lg].sort_values("BS_F1", ascending=True).head(30)
        items = []
        worst30_txt.append("#" * 100)
        worst30_txt.append(f"WORST-30 FOR LANG={lg} (out of {len(e1[e1['lang']==lg])} rows)")
        worst30_txt.append("#" * 100)
        for rank_i, (_, row) in enumerate(sub.iterrows(), start=1):
            pdg = char_diagnostics(row["prediction"])
            gdg = char_diagnostics(row["reference"])
            rec = {
                "rank": rank_i,
                "id": str(row["id"]),
                "lang": row["lang"],
                "region": row["region"],
                "lang_region": row["lang_region"],
                "category": row["category"],
                "BS_F1": float(row["BS_F1"]),
                "BS_P": float(row["BS_P"]),
                "BS_R": float(row["BS_R"]),
                "ROUGE_L": float(row["ROUGE_L"]),
                "Script": float(row["Script"]),
                "pred_words": int(row["pred_words"]),
                "gold_words": int(row["gold_words"]),
                "pred_chars": int(row["pred_chars"]),
                "gold_chars": int(row["gold_chars"]),
                "ends_punct": bool(pdg["ends_punct"]),
                "question": str(row["question"]),
                "prediction": str(row["prediction"]),
                "reference": str(row["reference"]),
            }
            items.append(rec)
            worst30_txt.append(
                f"\n[{lg} #{rank_i:02d}] id={rec['id']} | slice={rec['lang_region']} | cat={rec['category']} | "
                f"F1={rec['BS_F1']:.2f} (P={rec['BS_P']:.2f}, R={rec['BS_R']:.2f}) | Script={rec['Script']:.0f} | "
                f"pw={rec['pred_words']} gw={rec['gold_words']} | pch={rec['pred_chars']} gch={rec['gold_chars']} | end_ok={rec['ends_punct']}"
            )
            worst30_txt.append(f"  Q   : {rec['question']}")
            worst30_txt.append(f"  PRED: {rec['prediction']}")
            worst30_txt.append(f"  GOLD: {rec['reference']}")
        worst30_dump[lg] = items

    (EDA_DIR / "e1_worst30_dump.json").write_text(json.dumps(worst30_dump, ensure_ascii=False, indent=2), encoding="utf-8")
    (EDA_DIR / "e1_worst30_dump.txt").write_text("\n".join(worst30_txt), encoding="utf-8")

    # Also dump worst-10 per category across all 18 categories so we have deep visibility into every category!
    cat_txt = []
    for cat, grp in e1.groupby("category"):
        cat_txt.append("=" * 100)
        cat_txt.append(f"CATEGORY={cat} (n={len(grp)}, mean_F1={grp['BS_F1'].mean():.2f}, P={grp['BS_P'].mean():.2f}, R={grp['BS_R'].mean():.2f})")
        for rank_i, (_, row) in enumerate(grp.sort_values("BS_F1", ascending=True).head(12).iterrows(), start=1):
            cat_txt.append(
                f"  [{cat} #{rank_i:02d}] id={row['id']} ({row['lang_region']}) F1={row['BS_F1']:.2f} (P={row['BS_P']:.2f}, R={row['BS_R']:.2f}) pw={row['pred_words']} gw={row['gold_words']}"
            )
            cat_txt.append(f"    Q   : {row['question']}")
            cat_txt.append(f"    PRED: {row['prediction']}")
            cat_txt.append(f"    GOLD: {row['reference']}")
    (EDA_DIR / "e1_worst_by_category.txt").write_text("\n".join(cat_txt), encoding="utf-8")

    print("Forensics probe wrote:")
    print(" - kaggle_stdout_logs.txt")
    print(" - smoke_side_by_side.txt")
    print(" - e1_worst30_dump.json / .txt")
    print(" - e1_worst_by_category.txt")
    print("\nMatched 48 smoke IDs summary:")
    print(pd.DataFrame(smoke_summary_table).to_string(index=False))


if __name__ == "__main__":
    main()
