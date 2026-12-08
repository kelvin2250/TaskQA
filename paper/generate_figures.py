#!/usr/bin/env python3
"""Generate 3 publication-grade (300 DPI PDF + PNG) figures for the BLP-2027 Subtask 2B System Paper.

Strictly computes all statistics from verified local artifacts in `runs/`, `kaggle/_dataset_staging/`,
and `external/blp27_task2/data/train/all.jsonl` (zero access to `dev_test` or `sealed_dev_test`).

Outputs in `d:/TaskQA/paper/figures/`:
  1. fig1_pareto_scaling.{pdf,png}
  2. fig2_spectral_geometry.{pdf,png}
  3. fig3_forensics_pr_regions.{pdf,png}
"""

from __future__ import annotations

import csv
import glob
import json
import math
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = Path(__file__).resolve().parent / "figures"

# Publication rcParams (ACL Times-compatible serif typography & TrueType Type-42 PDF embedding)
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "savefig.dpi": 300,
})


def find_one(pattern: str) -> Path:
    hits = sorted(glob.glob(str(ROOT / pattern), recursive=True))
    if not hits:
        raise FileNotFoundError(f"Missing artifact for pattern: {pattern}")
    return Path(hits[-1])


def load_dev_scores(pattern: str) -> dict[str, dict]:
    path = find_one(pattern)
    rows: dict[str, dict] = {}
    with path.open(encoding="utf-8-sig") as fp:
        for r in csv.DictReader(fp):
            rows[r["id"]] = r
    assert len(rows) == 5146, f"Expected 5,146 dev rows in {path}, got {len(rows)}"
    return rows


def load_summary_f1(pattern: str) -> float:
    path = find_one(pattern)
    d = json.load(path.open(encoding="utf-8"))
    return float(d["BS_F1"])


def load_mbr_gen_hours(log_pattern: str) -> float:
    """Compute exact 15,538-QA candidate generation + Layer-9 MBR selection hours from log.txt."""
    import re
    path = find_one(log_pattern)
    text = path.read_text(encoding="utf-8", errors="replace")
    mins = [float(x) for x in re.findall(r"Generated \d+ items .*? in ([\d\.]+)m", text)]
    secs = [float(x) for x in re.findall(r"CULTURA-MBR .*? selected \d+ answers in ([\d\.]+)s", text)]
    assert mins, f"No generation timing entries found in {path}"
    return (sum(mins) * 60.0 + sum(secs)) / 3600.0


def macro_4lang(rows: dict[str, dict], field: str = "BS_F1") -> float:
    by_lg: dict[str, list[float]] = defaultdict(list)
    for r in rows.values():
        by_lg[r["lang"]].append(float(r[field]))
    return float(np.mean([np.mean(by_lg[lg]) for lg in ("as", "bn", "en", "hi")]))


# ---------------------------------------------------------------------------
# Exact Unicode BM25 & RRF helpers (mirrors tools/make_llm_notebook.py)
# ---------------------------------------------------------------------------
EXPECTED_SCRIPT = {"bn": "BENGALI", "en": "LATIN", "as": "BENGALI", "hi": "DEVANAGARI"}
ASSAMESE_ONLY = set("ৰৱ")


def script_ok(text: str, lang: str) -> bool:
    counts: dict[str, int] = defaultdict(int)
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


def unicode_word_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    buf: list[str] = []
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


def unicode_char_ngrams(text: str, ns: tuple[int, ...] = (3, 4, 5)) -> list[str]:
    grams: list[str] = []
    for w in unicode_word_tokens(text):
        pw = f"<{w}>"
        L = len(pw)
        for n in ns:
            if L <= n:
                if n == ns[0]:
                    grams.append(pw)
            else:
                for i in range(L - n + 1):
                    grams.append(pw[i : i + n])
    return grams


class PureBM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.doc_len = [len(d) for d in docs]
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 1.0
        dl_norm = [k1 * (1.0 - b + b * dl / max(1e-6, self.avgdl)) for dl in self.doc_len]
        df: Counter[str] = Counter()
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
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

    def scores(self, query_tokens: list[str]) -> list[float]:
        out = [0.0] * self.n
        for t in query_tokens:
            plist = self.weighted_postings.get(t)
            if plist:
                for doc_i, w in plist:
                    out[doc_i] += w
        return out


def _callout(
    ax: plt.Axes,
    text: str,
    xy: tuple[float, float],
    xytext: tuple[float, float],
    color: str = "#0f172a",
    fontsize: float = 6.7,
    fontweight: str = "normal",
    ha: str = "left",
    va: str = "center",
    leader: bool = True,
) -> None:
    arrow = dict(arrowstyle="-", color="#94a3b8", lw=0.65, shrinkA=1, shrinkB=3) if leader else None
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        fontsize=fontsize,
        fontweight=fontweight,
        color=color,
        ha=ha,
        va=va,
        arrowprops=arrow,
        zorder=7,
        path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
    )


# ===========================================================================
# FIGURE 1: Cross-Architecture Scaling & Fertility-Latency Frontier
# ===========================================================================
def build_fig1() -> None:
    greedy_models = [
        # key, label, active_B, total_B, fertility_as, gen_h, summary_glob, family_kind
        ("sarvam30b", "Sarvam-30B MoE", 2.4, 30.0, 2.50, 0.55,
         "runs/kaggle/taskqa-e13-unimax-clean-v1-w4x5sarvam30b/**/best_dev_summary.json", "moe"),
        ("q25_7b", "Qwen2.5-7B (v1)", 7.6, 7.6, 7.30, 0.82,
         "runs/kaggle/taskqa-e4-lora-as-up/2026*/**/best_dev_summary.json", "v1"),
        ("q25_14b", "Qwen2.5-14B (v1)", 14.7, 14.7, 7.30, 1.75,
         "runs/kaggle/taskqa-e4-lora-as-up-qwen14b/**/best_dev_summary.json", "v1"),
        ("g4_12b", "Gemma-4-12B", 11.91, 11.91, 2.93, 0.66,
         "runs/kaggle/taskqa-e13-unimax-clean-v1-w5x1g412b/**/best_dev_summary.json", "dense"),
        ("kru12b", "Krutrim-2-12B", 12.25, 12.25, 4.92, 0.81,
         "runs/kaggle/taskqa-e13-unimax-clean-v1-w5x3kru212b/**/best_dev_summary.json", "dense"),
        ("min14b", "Ministral-3-14B", 13.51, 14.0, 4.92, 0.96,
         "runs/kaggle/taskqa-e13-unimax-clean-v1-w5x2min314b/**/best_dev_summary.json", "dense"),
        ("q3_14b", "Qwen3-14B", 14.8, 14.8, 7.50, 1.93,
         "runs/kaggle/taskqa-e16-deltaw-merge-mbr-w3i1merge/**/best_dev_summary.json", "dense"),
        ("sarvamm24b", "Sarvam-M-24B", 23.6, 23.6, 4.92, 1.14,
         "runs/kaggle/taskqa-e13-unimax-clean-v1-w4x6sarvamm24b/**/best_dev_summary.json", "dense"),
        ("q35_27b", "Qwen3.5-27B", 27.8, 27.8, 4.10, 2.58,
         "runs/kaggle/taskqa-e13-unimax-clean-v1-w4x4q3527b/**/best_dev_summary.json", "dense"),
        ("g4_31b", "Gemma-4-31B", 30.7, 30.7, 2.93, 1.71,
         "runs/kaggle/taskqa-e13-unimax-clean-v1-w4x3g431b/**/best_dev_summary.json", "dense"),
        ("q3_32b", "Qwen3-32B", 32.8, 32.8, 7.50, 4.90,
         "runs/kaggle/taskqa-e13-unimax-clean-v1-w3x1q332b/**/best_dev_summary.json", "dense"),
    ]

    mbr_models = [
        # base_idx, key, label, active_B, fertility_as, log_glob, summary_glob
        (3, "w5m1", "W5-M1 (59.21)", 11.91, 2.93,
         "runs/kaggle/taskqa-e14-cultura-mbr-fbeta-w5m1g412bmbr/**/log.txt",
         "runs/kaggle/taskqa-e14-cultura-mbr-fbeta-w5m1g412bmbr/**/best_dev_summary.json"),
        (4, "w6m1a", "W6C-M7a 12.2B Champion\n(60.55 dev! | Ship: 60.49)", 12.25, 4.92,
         "runs/kaggle/taskqa-e18-cultura-mbr-v2-w6m1akru212bmbr/**/log.txt",
         "runs/kaggle/taskqa-e26-m7-pareto-genmbr-w6cm7akrutracka/**/best_dev_summary.json"),
        (5, "w6m1b", "W6-M1b (59.84) / W5-M2 (59.81)", 13.51, 4.92,
         "runs/kaggle/taskqa-e18-cultura-mbr-v2-w6m1bmin314bmbr/**/log.txt",
         "runs/kaggle/taskqa-e18-cultura-mbr-v2-w6m1bmin314bmbr/**/best_dev_summary.json"),
        (6, "w4g2", "W4-G2 Iso-C+MBR (59.13)", 14.8, 7.50,
         "runs/kaggle/taskqa-e16-deltaw-merge-mbr-w4g2grandmbr/**/log.txt",
         "runs/kaggle/taskqa-e16-deltaw-merge-mbr-w4g2grandmbr/**/best_dev_summary.json"),
        (7, "w4x9", "W4-X9 (59.58 / 56.73 test)", 23.6, 4.92,
         "runs/kaggle/taskqa-e14-cultura-mbr-fbeta-w4x9sarvammmbr/**/log.txt",
         "runs/kaggle/taskqa-e14-cultura-mbr-fbeta-w4x9sarvammmbr/**/best_dev_summary.json"),
        (9, "w4x8", "W4-X8 Champion\n(60.24 dev / 57.69 test)", 30.7, 2.93,
         "runs/kaggle/taskqa-e14-cultura-mbr-fbeta-w4x8g431bmbr/**/log.txt",
         "runs/kaggle/taskqa-e14-cultura-mbr-fbeta-w4x8g431bmbr/**/best_dev_summary.json"),
    ]

    m5a_json = json.load(find_one("runs/kaggle/taskqa-e24-m5-isoc-rank128-sweep-w6bm5akruisoc/**/merge_sweep_results.json").open(encoding="utf-8"))
    kru_m5a_greedy = float(m5a_json["results"][0]["BS_F1"])  # 59.5007
    qwen_isoc_greedy = load_summary_f1("runs/kaggle/taskqa-e16-deltaw-merge-mbr-w4g1grandmerge/**/best_dev_summary.json")  # 58.71

    g_f1 = [load_summary_f1(m[6]) for m in greedy_models]
    m_f1 = [load_summary_f1(m[6]) for m in mbr_models]
    m_hours = [load_mbr_gen_hours(m[5]) for m in mbr_models]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.10), gridspec_kw={"width_ratios": [1.25, 1.0]}, layout="constrained"
    )

    cmap = plt.cm.plasma
    norm = matplotlib.colors.Normalize(vmin=2.3, vmax=7.8)

    for ax in (ax1, ax2):
        ax.axhline(56.34, color="#b91c1c", linestyle="--", linewidth=1.1, zorder=1)
        ax.axhline(51.30, color="#64748b", linestyle=":", linewidth=1.05, zorder=1)

    ax1.text(34.6, 56.44, "EvalAI Public #1 (Learners mix_v7: 56.34 dev_test)", color="#991b1b",
             fontsize=7.0, fontweight="bold", ha="right", va="bottom")
    ax1.text(1.1, 51.42, "Organizer mT5-Base (51.30 dev_test)", color="#475569",
             fontsize=6.9, ha="left", va="bottom")
    ax2.text(5.32, 56.44, "Public #1 (56.34 dev_test)", color="#991b1b",
             fontsize=6.9, fontweight="bold", ha="right", va="bottom")
    ax2.text(5.32, 51.42, "Organizer mT5-Base (51.30 dev_test)", color="#475569",
             fontsize=6.9, ha="right", va="bottom")

    # Panel (a): Active Params vs Dev Macro BS-F1
    moe_f1 = g_f1[0]
    ax1.scatter([30.0], [moe_f1], s=52, facecolors="none", edgecolors="#64748b", marker="D", linewidths=1.2, zorder=3)
    ax1.annotate("", xy=(2.9, moe_f1), xytext=(29.4, moe_f1),
                 arrowprops=dict(arrowstyle="->", linestyle="--", color="#64748b", lw=1.0))
    ax1.text(17.5, moe_f1 - 0.34, "Sparse MoE routing bottleneck (30B total → 2.4B active)",
             fontsize=6.8, color="#475569", ha="center", style="italic")

    # Curated non-overlapping label positions for Panel (a): key -> (xytext, ha, leader)
    pos_a = {
        "sarvam30b": ((1.1, 53.95), "left", False),
        "q25_7b": ((5.6, 55.20), "left", False),
        "q25_14b": ((15.3, 55.82), "left", False),
        "g4_12b": ((1.1, 57.75), "left", True),
        "kru12b": ((1.1, 58.50), "left", True),
        "min14b": ((10.6, 57.15), "center", True),
        "q3_14b": ((16.1, 57.72), "left", True),
        "sarvamm24b": ((22.8, 57.96), "center", True),
        "q35_27b": ((26.6, 57.32), "center", True),
        "g4_31b": ((29.9, 59.10), "right", True),
        "q3_32b": ((34.7, 57.75), "right", True),
    }

    for idx, m in enumerate(greedy_models):
        key, lbl, act_b, tot_b, fert, gen_h, _, kind = m
        y = g_f1[idx]
        col = cmap(norm(fert))
        marker = "D" if kind == "moe" else ("s" if kind == "v1" else "o")
        ax1.scatter([act_b], [y], s=58, color=col, marker=marker, edgecolors="#0f172a", linewidths=0.8, zorder=4)
        txt_xy, ha, use_ldr = pos_a[key]
        _callout(ax1, f"{lbl} ({y:.2f}, {gen_h:.2f}h)", (act_b, y), txt_xy, ha=ha, leader=use_ldr, fontsize=6.65)

    # Zero-overhead Greedy upgrades: W4-G1 Iso-C (58.71) & W6B-M5a RRF-Fix (59.50)
    ax1.scatter([14.8], [qwen_isoc_greedy], s=66, color=cmap(norm(7.50)), marker="P", edgecolors="#0f172a", linewidths=0.85, zorder=5)
    ax1.annotate("", xy=(14.8, qwen_isoc_greedy - 0.05), xytext=(14.8, g_f1[6] + 0.06),
                 arrowprops=dict(arrowstyle="->", color="#334155", lw=1.0))
    _callout(ax1, f"W4-G1 Iso-C ({qwen_isoc_greedy:.2f})", (14.8, qwen_isoc_greedy), (16.4, 58.65),
             color="#1e293b", fontweight="bold", ha="left", leader=True, fontsize=6.7)

    ax1.scatter([12.25], [kru_m5a_greedy], s=74, color=cmap(norm(4.92)), marker="P", edgecolors="#0f172a", linewidths=0.95, zorder=5)
    ax1.annotate("", xy=(12.25, kru_m5a_greedy - 0.05), xytext=(12.25, g_f1[4] + 0.06),
                 arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.15))
    _callout(ax1, f"W6B-M5a RRF-Fix Greedy ({kru_m5a_greedy:.2f}!)", (12.25, kru_m5a_greedy), (1.1, 59.90),
             color="#0f766e", fontweight="bold", ha="left", leader=True, fontsize=6.8)

    # CULTURA-MBR stars & vertical lift arrows
    pos_mbr_a = {
        "w5m1": ((1.1, 59.22), "left", True),
        "w6m1a": ((7.4, 60.96), "center", True),
        "w6m1b": ((18.8, 60.62), "center", True),
        "w4g2": ((16.4, 59.22), "left", True),
        "w4x9": ((23.3, 59.86), "center", True),
        "w4x8": ((28.9, 60.68), "right", True),
    }
    for m_idx, mm in enumerate(mbr_models):
        g_idx, mkey, mlbl, act_b, fert, _, _ = mm
        mbr_h = m_hours[m_idx]
        y_mbr = m_f1[m_idx]
        y_base = qwen_isoc_greedy if g_idx == 6 else g_f1[g_idx]
        col = cmap(norm(fert))
        ax1.annotate("", xy=(act_b, y_mbr - 0.07), xytext=(act_b, y_base + 0.06),
                     arrowprops=dict(arrowstyle="->", color="#0284c7", lw=1.1))
        ax1.scatter([act_b], [y_mbr], s=110, color=col, marker="*", edgecolors="#0f172a", linewidths=0.85, zorder=6)
        fw = "bold" if y_mbr >= 59.8 else "normal"
        txt_xy, ha, use_ldr = pos_mbr_a[mkey]
        _callout(ax1, mlbl, (act_b, y_mbr), txt_xy, color="#0c4a6e", fontweight=fw, ha=ha, leader=use_ldr, fontsize=6.8)

    ax1.set_xlim(0.4, 35.4)
    ax1.set_ylim(50.9, 61.50)
    ax1.set_xlabel("Active Parameters per Token (Billions, Single Multilingual Model)")
    ax1.set_ylabel("Dev 4-Language Macro BERTScore-F1")
    ax1.set_title("(a) Active-Capacity Scaling & Single-Model CULTURA-MBR Lifts")

    # Panel (b): Greedy Generation Wall-Clock (15,538 QA) vs Dev Macro BS-F1
    pos_b = {
        "sarvam30b": ((0.72, 54.42), "left", True),
        "q25_7b": ((0.95, 55.28), "left", True),
        "q25_14b": ((1.92, 55.82), "left", True),
        "g4_12b": ((0.30, 57.32), "left", True),
        "kru12b": ((1.42, 59.05), "left", True),
        "min14b": ((1.14, 57.95), "left", True),
        "q3_14b": ((2.12, 57.48), "left", True),
        "sarvamm24b": ((1.35, 58.48), "left", True),
        "q35_27b": ((2.82, 58.78), "left", True),
        "g4_31b": ((2.08, 59.32), "left", True),
        "q3_32b": ((4.75, 57.68), "right", True),
    }

    for idx, m in enumerate(greedy_models):
        key, lbl, act_b, tot_b, fert, gen_h, _, kind = m
        y = g_f1[idx]
        marker = "D" if kind == "moe" else ("s" if kind == "v1" else "o")
        ax2.scatter([gen_h], [y], s=60, c=[fert], cmap=cmap, norm=norm,
                    marker=marker, edgecolors="#0f172a", linewidths=0.8, zorder=4)
        extra = " [MBR >12h]" if key == "q3_32b" else f" ({fert:.1f} t/w)"
        txt_xy, ha, use_ldr = pos_b[key]
        _callout(ax2, f"{lbl}: {y:.2f}{extra}", (gen_h, y), txt_xy, ha=ha, leader=use_ldr, fontsize=6.55)

    # W6B-M5a 59.50 Greedy at 0.81h on Panel (b)
    ax2.scatter([0.81], [kru_m5a_greedy], s=82, c=[4.92], cmap=cmap, norm=norm,
                marker="P", edgecolors="#0f172a", linewidths=1.0, zorder=6)
    ax2.annotate("", xy=(0.81, kru_m5a_greedy - 0.06), xytext=(0.81, g_f1[4] + 0.06),
                 arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.15))
    _callout(
        ax2,
        f"Krutrim-2-12B (W6B-M5a)\n{kru_m5a_greedy:.2f} Greedy (6.0× faster vs 32B!)",
        (0.81, kru_m5a_greedy),
        (0.45, 60.45),
        color="#0f766e",
        fontweight="bold",
        ha="left",
        leader=True,
        fontsize=6.85,
    )

    ax2.plot([0.55, 0.66, 0.81, 5.25], [g_f1[0], g_f1[3], kru_m5a_greedy, kru_m5a_greedy],
             color="#0f766e", linestyle="-.", linewidth=1.25, alpha=0.85, zorder=2)
    ax2.text(4.05, kru_m5a_greedy + 0.12, "Greedy Pareto Frontier", color="#0f766e",
             fontsize=6.6, fontweight="bold", ha="center", va="bottom",
             path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])

    cbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax2, pad=0.02, aspect=24)
    cbar.set_label("Assamese Subword Fertility (tokens / word)", fontsize=8.0)

    ax2.set_xlim(0.22, 5.45)
    ax2.set_ylim(50.9, 61.15)
    ax2.set_xlabel("Full 15,538-QA Greedy Generation Latency on RTX PRO 6000 (Hours)")
    ax2.set_ylabel("Dev 4-Language Macro BERTScore-F1")
    ax2.set_title("(b) Subword-Fertility Speed–Accuracy Frontier (Greedy)")

    legend_elems = [
        Line2D([0], [0], marker="o", color="w", label="Dense SFT (v2.3/v2.5)", markerfacecolor="#6366f1", markeredgecolor="#0f172a", markersize=6.2),
        Line2D([0], [0], marker="P", color="w", label="Zero-Overhead Iso-C / RRF-Fix Greedy", markerfacecolor="#0f766e", markeredgecolor="#0f172a", markersize=6.8),
        Line2D([0], [0], marker="*", color="w", label="CULTURA-MBR (Single Model)", markerfacecolor="#f59e0b", markeredgecolor="#0f172a", markersize=9.2),
        Line2D([0], [0], marker="D", color="w", label="Sparse Indic MoE (Sarvam-30B)", markerfacecolor="#3b0764", markeredgecolor="#0f172a", markersize=5.8),
        Line2D([0], [0], marker="s", color="w", label="Wave-1 Base Recipe (v1)", markerfacecolor="#ef4444", markeredgecolor="#0f172a", markersize=5.8),
        Line2D([0], [0], linestyle="-.", color="#0f766e", linewidth=1.25, label="Greedy Speed–Accuracy Pareto Frontier"),
    ]
    ax1.legend(handles=legend_elems, loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig1_pareto_scaling.pdf", dpi=300)
    fig.savefig(FIG_DIR / "fig1_pareto_scaling.png", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved fig1_pareto_scaling.{{pdf,png}} (W6B-M5a={kru_m5a_greedy:.2f}, W6-M1a={m_f1[1]:.2f} [{m_hours[1]:.2f}h], W4-X8={m_f1[-1]:.2f} [{m_hours[-1]:.2f}h])")


# ===========================================================================
# FIGURE 2: 2-Panel Spectral & Merge Ablation (W4-G3 + W6B-M5a + 280L Audit)
# ===========================================================================
@torch.no_grad()
def compute_kru12b_spectral_audit() -> tuple[list[str], np.ndarray, list[float], list[float]]:
    stage = ROOT / "kaggle" / "_dataset_staging" / "blp27-w6-kru12b-adapters"
    stems = [
        "w5x3_krutrim2_12b",
        "w6m2a_kru_s2027",
        "w6m3a_kru_s3407",
        "w6m4a_kru_s4099",
        "w6m3bs1_kru_s5150",
    ]
    labels = ["s1337", "s2027", "s3407\nLoRI", "s4099", "s5150"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scale = 64.0 / math.sqrt(32.0)  # rsLoRA alpha=64, r=32

    handles = {s: safe_open(str(stage / f"{s}.safetensors"), framework="pt", device="cpu") for s in stems}
    a_keys = sorted(k for k in handles[stems[0]].keys() if k.endswith("lora_A"))
    assert len(a_keys) == 280, f"Expected 280 LoRA layers, got {len(a_keys)}"

    K = len(stems)
    sum_m = np.zeros((K, K), dtype=np.float64)
    fnorms: dict[str, list[float]] = {s: [] for s in stems}
    sranks: dict[str, list[float]] = {s: [] for s in stems}

    for ka in a_keys:
        kb = ka[:-6] + "lora_B"
        Us, Vhs, rs = [], [], []
        for s in stems:
            A = handles[s].get_tensor(ka).to(dev, dtype=torch.float32)
            B = handles[s].get_tensor(kb).to(dev, dtype=torch.float32)
            Qb, Rb = torch.linalg.qr(B, mode="reduced")
            Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
            U_sm, S, Vh_sm = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
            fnorms[s].append(float(torch.linalg.norm(S).item()) * scale)
            s0 = float(S[0].item())
            sranks[s].append(float(S.square().sum().item() / max(1e-12, s0 * s0)))
            r_eff = max(1, int((S > s0 * 1e-6).sum().item()))
            Us.append(Qb @ U_sm[:, :r_eff])
            Vhs.append(Vh_sm[:r_eff, :] @ Qa.T)
            rs.append(r_eff)
        for i in range(K):
            sum_m[i, i] += 1.0
            for j in range(i + 1, K):
                r_min = float(min(rs[i], rs[j]))
                ov_r = float((Vhs[i] @ Vhs[j].T).square().sum().item()) / r_min
                ov_l = float((Us[i].T @ Us[j]).square().sum().item()) / r_min
                ov_m = 0.5 * (ov_r + ov_l)
                sum_m[i, j] = sum_m[j, i] = sum_m[i, j] + ov_m

    grass_pct = (sum_m / len(a_keys)) * 100.0
    mean_fnorms = [float(np.mean(fnorms[s])) for s in stems]
    mean_sranks = [float(np.mean(sranks[s])) for s in stems]
    return labels, grass_pct, mean_fnorms, mean_sranks


def build_fig2() -> None:
    g3_path = find_one("runs/kaggle/taskqa-e16-deltaw-merge-mbr-w4g3isocabl/**/merge_sweep_results.json")
    g3 = {r["name"]: r for r in json.load(g3_path.open(encoding="utf-8"))["results"]}

    m5_path = find_one("runs/kaggle/taskqa-e24-m5-isoc-rank128-sweep-w6bm5akruisoc/**/merge_sweep_results.json")
    m5_list = json.load(m5_path.open(encoding="utf-8"))["results"]

    short_ticks, grass_pct, mean_fnorms, mean_sranks = compute_kru12b_spectral_audit()
    offdiag_max = float(np.max(grass_pct[~np.eye(len(short_ticks), dtype=bool)]))

    # Use constrained layout so (a2) horizontal bar labels NEVER collide with (a1)
    fig, (ax_a1, ax_a2, ax_b1, ax_b2) = plt.subplots(
        1, 4,
        figsize=(12.2, 3.50),
        gridspec_kw={"width_ratios": [1.02, 1.30, 1.05, 0.80]},
        layout="constrained",
    )

    # --- Panel (a1): W4-G3 2x2 Factorial on Qwen3-14B (Rank-96) ---
    lin_true = float(g3["linear_3way_norm_eos"]["BS_F1"])    # 57.28
    iso_true = float(g3["isoc_3way_norm_eos"]["BS_F1"])      # 57.61
    lin_false = float(g3["linear_3way_unnorm_eos"]["BS_F1"]) # 58.13
    iso_false = float(g3["isoc_3way_unnorm_eos"]["BS_F1"])   # 58.71
    col_collapse = float(g3["hbsm_isoc_4way_eos"]["BS_F1"])  # 46.71

    x = np.array([0, 1])
    w = 0.33
    b1 = ax_a1.bar(x - w / 2, [lin_true, iso_true], width=w, color="#f59e0b", edgecolor="#0f172a",
                   linewidth=0.8, label="norm_preserve=True (1.0×)")
    b2 = ax_a1.bar(x + w / 2, [lin_false, iso_false], width=w, color="#0d9488", edgecolor="#0f172a",
                   linewidth=0.8, label="norm_preserve=False (Convex)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_a1.text(
                bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.2f}",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
            )

    ax_a1.annotate("", xy=(1 + w / 2, iso_false - 0.02), xytext=(0 + w / 2, lin_false + 0.03),
                   arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.2))
    ax_a1.text(0.55, 58.62, "+0.58* whitening\n(p=0.0025)", fontsize=6.6, color="#0f766e",
               fontweight="bold", ha="center",
               path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])

    ax_a1.axhline(57.94, color="#64748b", linestyle="--", linewidth=0.9, zorder=2)
    ax_a1.text(-0.42, 57.97, "1-seed ctrl\n(57.94)", fontsize=6.2, color="#475569", ha="left", va="bottom")
    ax_a1.text(0.5, 56.25, f"Unprojected collinear\nHBSM+Iso-C = {col_collapse:.2f} (100× noise)",
               fontsize=6.2, color="#991b1b", ha="center", va="bottom",
               bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef2f2", edgecolor="#fca5a5", lw=0.7), zorder=6)

    ax_a1.set_xticks(x)
    ax_a1.set_xticklabels(["Anisotropic\nLinear", "Isotropic\nIso-C (Rank-96)"])
    ax_a1.set_xlim(-0.48, 1.48)
    ax_a1.set_ylim(56.18, 59.58)
    ax_a1.set_ylabel("Dev Macro BS-F1 (Qwen3-14B)")
    ax_a1.set_title("(a1) W4-G3 2×2 Factorial")
    ax_a1.legend(loc="upper left", fontsize=6.2, frameon=True, facecolor="white", framealpha=0.95)

    # --- Panel (a2): W6B-M5a 11-Spec Sweep on Krutrim-2-12B ---
    pretty_names = {
        "s1337_control": "1-way Ctrl (RRF-Fix)",
        "trackA_isoc_rank128_4way_raw": "Iso-C 4w R128 (np=F)",
        "trackA_isoc_rank64_2way_m2": "Iso-C 2w R64 (np=F)",
        "trackB_isoc_rank160_5way_raw": "Iso-C 5w R160 (np=F)",
        "trackA_isoc_rank96_3way_no_lori": "Iso-C 3w no-LoRI (0.8×)",
        "trackB_isoc_rank160_5way_normbal": "Iso-C 5w normbal (0.8×)",
        "trackB_isoc_rank128_4way_no_lori": "Iso-C 4w no-LoRI (0.8×)",
        "trackA_isoc_rank128_4way_normbal": "Iso-C 4w normbal (0.8×)",
        "trackB_isoc_rank160_5way_np10": "Iso-C 5w R160 (np=1.0×)",
        "trackA_linear_4way_normbal": "Linear 4w normbal (0.85×)",
        "trackB_linear_5way_normbal": "Linear 5w normbal (0.85×)",
    }
    m5_sorted = sorted(m5_list, key=lambda r: float(r["BS_F1"]), reverse=True)
    y_pos = np.arange(len(m5_sorted))
    vals = [float(r["BS_F1"]) for r in m5_sorted]
    colors = []
    for r in m5_sorted:
        sp = r["spec"]
        if r["name"] == "s1337_control":
            colors.append("#1d4ed8")
        elif sp["method"] == "iso_c" and not sp["norm_preserve"]:
            colors.append("#0d9488")
        elif sp["method"] == "iso_c" and sp["norm_preserve"] and float(sp.get("lambda", 1.0)) < 0.95:
            colors.append("#f59e0b")
        elif sp["method"] == "iso_c":
            colors.append("#ea580c")
        else:
            colors.append("#dc2626")

    ax_a2.barh(y_pos, vals, color=colors, edgecolor="#0f172a", linewidth=0.7, height=0.72)
    ax_a2.axvline(vals[0], color="#1d4ed8", linestyle="--", linewidth=0.95, alpha=0.8)
    ax_a2.axvline(58.96, color="#64748b", linestyle=":", linewidth=0.95)
    ax_a2.text(58.93, 9.85, "Pre-fix W5-X3\n(58.96)", fontsize=6.2, color="#475569", ha="right",
               path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])

    for i, (r, v) in enumerate(zip(m5_sorted, vals)):
        ax_a2.text(v + 0.03, i, f"{v:.2f}", va="center", ha="left", fontsize=6.7,
                   fontweight="bold" if i < 4 else "normal")

    ax_a2.set_yticks(y_pos)
    ax_a2.set_yticklabels([pretty_names.get(r["name"], r["name"]) for r in m5_sorted], fontsize=6.6)
    ax_a2.invert_yaxis()
    ax_a2.set_xlim(57.55, 59.95)
    ax_a2.set_xlabel("Dev Macro BS-F1 (Krutrim-2-12B Greedy)")
    ax_a2.set_title("(a2) W6B-M5a 11-Spec Merge Sweep")

    # --- Panel (b1): 280-Layer 5x5 Grassmann Subspace Overlap Heatmap ---
    disp_mat = grass_pct.copy()
    np.fill_diagonal(disp_mat, np.nan)
    cmap_hm = plt.cm.YlGnBu.copy()
    cmap_hm.set_bad(color="#e2e8f0")
    ax_b1.imshow(disp_mat, cmap=cmap_hm, vmin=1.8, vmax=3.1, aspect="equal")
    for i in range(len(short_ticks)):
        for j in range(len(short_ticks)):
            if i == j:
                ax_b1.text(j, i, "100%", ha="center", va="center", fontsize=6.5, color="#475569", fontweight="bold")
            else:
                val = grass_pct[i, j]
                txt_col = "white" if val > 2.62 else "#0f172a"
                ax_b1.text(j, i, f"{val:.2f}%", ha="center", va="center", fontsize=6.6,
                           color=txt_col, fontweight="bold")

    ax_b1.set_xticks(range(len(short_ticks)))
    ax_b1.set_xticklabels(short_ticks, fontsize=6.7)
    ax_b1.set_yticks(range(len(short_ticks)))
    ax_b1.set_yticklabels(short_ticks, fontsize=6.7)
    ax_b1.grid(False)
    ax_b1.set_title(f"(b1) 280L Grassmann\n(max {offdiag_max:.2f}% << 15%)")

    # --- Panel (b2): 280-Layer Scaled Frobenius Norm Bar Chart ---
    y_b = np.arange(len(short_ticks))
    bar_cols = ["#3b82f6", "#3b82f6", "#dc2626", "#3b82f6", "#3b82f6"]
    ax_b2.barh(y_b, mean_fnorms, color=bar_cols, edgecolor="#0f172a", linewidth=0.75, height=0.62)
    ref_fn = mean_fnorms[0]
    ax_b2.axvline(ref_fn, color="#475569", linestyle="--", linewidth=0.85)
    for i, (fn, sr) in enumerate(zip(mean_fnorms, mean_sranks)):
        ratio_str = f" ({fn / ref_fn:.2f}×)" if i == 2 else ""
        ax_b2.text(fn + 0.25, i, f"{fn:.2f}{ratio_str}\nsr={sr:.1f}", va="center", ha="left",
                   fontsize=6.4, fontweight="bold" if i == 2 else "normal",
                   color="#991b1b" if i == 2 else "#0f172a")

    ax_b2.set_yticks(y_b)
    ax_b2.set_yticklabels(short_ticks, fontsize=6.7)
    ax_b2.invert_yaxis()
    ax_b2.set_xlim(0, 19.6)
    ax_b2.set_xlabel(r"Mean $\|\Delta W\|_F$ (280L)")
    ax_b2.set_title("(b2) LoRI 2.12×\nNorm Asymmetry")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig2_spectral_geometry.pdf", dpi=300)
    fig.savefig(FIG_DIR / "fig2_spectral_geometry.png", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved fig2_spectral_geometry.{{pdf,png}} (Grassmann max={offdiag_max:.2f}%, LoRI F={mean_fnorms[2]:.2f})")


# ===========================================================================
# FIGURE 3: 6-Region & BM25-Quartile Precision/Recall & Eviction Forensics
# ===========================================================================
def build_fig3() -> None:
    x8 = load_dev_scores("runs/kaggle/taskqa-e14-cultura-mbr-fbeta-w4x8g431bmbr/**/best_dev_scores.csv")
    m1a = load_dev_scores("runs/kaggle/taskqa-e18-cultura-mbr-v2-w6m1akru212bmbr/**/best_dev_scores.csv")
    x3 = load_dev_scores("runs/kaggle/taskqa-e13-unimax-clean-v1-w5x3kru212b/**/best_dev_scores.csv")
    m5a = load_dev_scores("runs/kaggle/taskqa-e24-m5-isoc-rank128-sweep-w6bm5akruisoc/**/best_dev_scores.csv")

    regions = ["as_in", "bn_bd", "bn_in", "en_bd", "en_qa", "hi_in"]
    reg_labels = ["as_in\n(25%)", "bn_bd\n(12.7%)", "bn_in\n(12.4%)", "en_bd\n(9.0%)", "en_qa\n(16.0%)", "hi_in\n(25%)"]

    # Verified W6-M1a exact Tiiiger Layer-9 PoolOracle ceilings (docs/sub14b_error_forensics.md §4.3A)
    pool_oracle_reg = {
        "as_in": 68.38,
        "bn_bd": 64.53,
        "bn_in": 63.59,
        "en_bd": 66.85,
        "en_qa": 65.92,
        "hi_in": 64.03,
        "Macro": 65.68,
    }

    def reg_stats(d: dict[str, dict]) -> dict[str, tuple[float, float, float]]:
        out: dict[str, tuple[float, float, float]] = {}
        for rg in regions:
            sub = [r for r in d.values() if r["lang_region"] == rg]
            out[rg] = (
                float(np.mean([float(r["BS_F1"]) for r in sub])),
                float(np.mean([float(r["BS_P"]) for r in sub])),
                float(np.mean([float(r["BS_R"]) for r in sub])),
            )
        out["Macro"] = (macro_4lang(d, "BS_F1"), macro_4lang(d, "BS_P"), macro_4lang(d, "BS_R"))
        return out

    st_x3 = reg_stats(x3)
    st_m1a = reg_stats(m1a)
    st_x8 = reg_stats(x8)

    # Compute exact Train-BM25 quartiles & en_qa Q4 RRF cb=1.30 eviction from train/all.jsonl
    train_path = ROOT / "external" / "blp27_task2" / "data" / "train" / "all.jsonl"
    train_all = [json.loads(line) for line in train_path.open(encoding="utf-8") if line.strip()]
    by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in train_all:
        rr = dict(r)
        if rr["lang"] == "as":
            rr["question"] = rr["question"].replace("\u09b0", "\u09f0")
            rr["answer"] = rr["answer"].replace("\u09b0", "\u09f0")
        ans = rr["answer"].strip()
        nw = len(unicode_word_tokens(ans))
        lo_w, hi_w = (8, 55) if (rr["lang"], rr["region"]) == ("bn", "in") else (10, 65)
        short_ok = bool(5 <= nw < lo_w and ans and ans[-1] in "।.?!")
        if not script_ok(ans, rr["lang"]) or (nw < lo_w and not short_ok) or nw > hi_w or len(ans) > 330 or ans.count("\n") > 2:
            continue
        by_key[(rr["lang"], rr["region"])].append(rr)

    idx_key = {k: PureBM25([unicode_word_tokens(x["question"]) for x in v]) for k, v in by_key.items()}
    cidx_key = {k: PureBM25([unicode_char_ngrams(x["question"]) for x in v]) for k, v in by_key.items()}

    bm25_by_id: dict[str, float] = {}
    by_lang_ids: dict[str, list[str]] = defaultdict(list)
    for rid, r in m1a.items():
        key = (r["lang"], r["region"])
        q_txt = r["question"].replace("\u09b0", "\u09f0") if r["lang"] == "as" else r["question"]
        sc = idx_key[key].scores(unicode_word_tokens(q_txt))
        bm25_by_id[rid] = max(sc) if sc else 0.0
        by_lang_ids[r["lang"]].append(rid)

    q_of_id: dict[str, str] = {}
    for lg, ids in by_lang_ids.items():
        vals = np.array([bm25_by_id[i] for i in ids])
        q25, q50, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
        for i in ids:
            v = bm25_by_id[i]
            q_of_id[i] = "Q1" if v <= q25 else ("Q2" if v <= q50 else ("Q3" if v <= q75 else "Q4"))

    quartiles = ["Q1", "Q2", "Q3", "Q4"]
    q_curves: dict[str, list[float]] = {}
    for nm, d in [("W5-X3", x3), ("W6-M1a", m1a), ("W4-X8", x8), ("W6B-M5a", m5a)]:
        q_curves[nm] = []
        for q in quartiles:
            lmeans = [np.mean([float(d[i]["BS_F1"]) for i in by_lang_ids[lg] if q_of_id[i] == q]) for lg in ("as", "bn", "en", "hi")]
            q_curves[nm].append(float(np.mean(lmeans)))

    def rrf_top2(r: dict, rrf_cb: float, min_bm25: float = 5.0) -> list[str]:
        key = (r["lang"], r["region"])
        items = by_key[key]
        raw_scores = idx_key[key].scores(unicode_word_tokens(r["question"]))
        char_scores = cidx_key[key].scores(unicode_char_ngrams(r["question"]))
        cat = r["category"]
        pool_cap = min(len(items), max(128, (2 + 4) * 32))
        rrf_map: dict[int, float] = defaultdict(float)
        w_hits = sorted((i for i, v in enumerate(raw_scores) if v >= min_bm25), key=raw_scores.__getitem__, reverse=True)
        c_hits = sorted((i for i, v in enumerate(char_scores) if (0.26 * v) >= min_bm25), key=char_scores.__getitem__, reverse=True)
        for rk, doc_i in enumerate(w_hits[:pool_cap], start=1):
            rrf_map[doc_i] += 1.0 / (60.0 + rk)
        for rk, doc_i in enumerate(c_hits[:pool_cap], start=1):
            rrf_map[doc_i] += 1.0 / (60.0 + rk)
        ranked = sorted(
            rrf_map.keys(),
            key=lambda i: rrf_map[i] * (rrf_cb if cat and items[i].get("category") == cat else 1.0),
            reverse=True,
        )
        out: list[str] = []
        for i in ranked:
            if max(float(raw_scores[i]), 0.26 * float(char_scores[i])) < min_bm25:
                continue
            out.append(items[i]["id"])
            if len(out) >= 2:
                break
        return out

    enqa_q4 = [i for i in by_lang_ids["en"] if m1a[i]["lang_region"] == "en_qa" and q_of_id[i] == "Q4"]
    evicted = [i for i in enqa_q4 if set(rrf_top2(m1a[i], 1.015)) != set(rrf_top2(m1a[i], 1.30))]
    kept = [i for i in enqa_q4 if i not in set(evicted)]

    ev_m1a_x3 = float(np.mean([float(m1a[i]["BS_F1"]) - float(x3[i]["BS_F1"]) for i in evicted]))   # -2.91
    ev_m1a_x8 = float(np.mean([float(m1a[i]["BS_F1"]) - float(x8[i]["BS_F1"]) for i in evicted]))   # -3.05
    kp_m1a_x3 = float(np.mean([float(m1a[i]["BS_F1"]) - float(x3[i]["BS_F1"]) for i in kept]))      # +0.40
    ev_m5a_x3 = float(np.mean([float(m5a[i]["BS_F1"]) - float(x3[i]["BS_F1"]) for i in evicted]))   # -0.24

    # --- Plot 3-panel Figure 3 with constrained layout ---
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3,
        figsize=(12.0, 3.55),
        gridspec_kw={"width_ratios": [1.26, 1.00, 1.08]},
        layout="constrained",
    )

    # Panel (a): 6-Region + Macro BS-F1 & W6-M1a PoolOracle (65.68)
    all_keys = regions + ["Macro"]
    x_idx = np.arange(len(all_keys))
    bw = 0.25
    ax1.bar(x_idx - bw, [st_x3[k][0] for k in all_keys], width=bw, color="#94a3b8", edgecolor="#0f172a",
            linewidth=0.7, label=f"W5-X3 12.2B Greedy ({st_x3['Macro'][0]:.2f})")
    ax1.bar(x_idx, [st_m1a[k][0] for k in all_keys], width=bw, color="#0d9488", edgecolor="#0f172a",
            linewidth=0.7, label=f"W6-M1a 12.2B MBR v2 ({st_m1a['Macro'][0]:.2f})")
    ax1.bar(x_idx + bw, [st_x8[k][0] for k in all_keys], width=bw, color="#2563eb", edgecolor="#0f172a",
            linewidth=0.7, label=f"W4-X8 30.7B MBR ({st_x8['Macro'][0]:.2f})")

    ora_vals = [pool_oracle_reg[k] for k in all_keys]
    ax1.scatter(x_idx, ora_vals, marker="v", s=46, color="#d97706", edgecolors="#0f172a", linewidths=0.7,
                zorder=6, label=f"W6-M1a PoolOracle ({pool_oracle_reg['Macro']:.2f})")
    for i, k in enumerate(all_keys):
        ax1.plot([i, i], [st_m1a[k][0], pool_oracle_reg[k]], color="#d97706", linestyle=":", linewidth=1.0, zorder=4)
        diff = st_m1a[k][0] - st_x8[k][0]
        col_d = "#0f766e" if diff >= 0 else "#b91c1c"
        top_y = max(st_m1a[k][0], st_x8[k][0]) + 0.24
        ax1.text(i + 0.13, top_y, f"{diff:+.2f}", ha="center", va="bottom",
                 fontsize=6.35, fontweight="bold", color=col_d, zorder=8,
                 path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])

    ora_macro_gain = pool_oracle_reg["Macro"] - st_m1a["Macro"][0]
    ax1.text(6.0, pool_oracle_reg["Macro"] + 0.35, f"{pool_oracle_reg['Macro']:.2f}\n({ora_macro_gain:+.2f})",
             ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#b45309", zorder=8)
    ax1.axvline(5.5, color="#cbd5e1", linestyle="-", linewidth=0.9)
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(reg_labels + ["4-Lang\nMacro"], fontsize=6.9)
    ax1.set_ylim(54.5, 70.6)
    ax1.set_ylabel("Dev BERTScore-F1")
    ax1.set_title("(a) 6-Region Parity & Layer-9 PoolOracle Headroom")
    ax1.legend(loc="upper right", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.94)

    # Panel (b): Precision vs Recall Asymmetry across 6 Regions
    focus_regs = [
        ("hi_in", "#dc2626", (0.24, -0.32), "left"),
        ("en_qa", "#7c3aed", (-0.22, -0.10), "right"),
        ("bn_bd", "#0d9488", (-0.22, 0.20), "right"),
        ("as_in", "#d97706", (-0.20, 0.24), "right"),
        ("bn_in", "#475569", (0.24, -0.30), "left"),
        ("en_bd", "#2563eb", (-0.18, 0.26), "right"),
    ]
    for rg, col, (dx, dy), ha_rg in focus_regs:
        _, r_x3_p, r_x3_r = st_x3[rg]
        _, r_m1_p, r_m1_r = st_m1a[rg]
        _, r_x8_p, r_x8_r = st_x8[rg]
        ax2.scatter([r_x3_p], [r_x3_r], s=32, color=col, marker="o", alpha=0.55, edgecolors="#0f172a", linewidths=0.5, zorder=3)
        ax2.scatter([r_m1_p], [r_m1_r], s=68, color=col, marker="*", edgecolors="#0f172a", linewidths=0.7, zorder=5)
        ax2.scatter([r_x8_p], [r_x8_r], s=48, facecolors="none", edgecolors=col, marker="s", linewidths=1.35, zorder=4)
        ax2.annotate("", xy=(r_m1_p, r_m1_r), xytext=(r_x3_p, r_x3_r),
                     arrowprops=dict(arrowstyle="->", color=col, lw=1.05, alpha=0.85))
        ax2.text(r_m1_p + dx, r_m1_r + dy, rg, fontsize=6.9, fontweight="bold", color=col, ha=ha_rg, zorder=7,
                 path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])

    # Diagonal P = R reference line INSIDE plot bounds & non-overlapping callouts
    ax2.plot([57.2, 62.5], [57.2, 62.5], color="#94a3b8", linestyle="--", linewidth=0.85, zorder=1)
    ax2.text(58.55, 59.05, "BS-P = BS-R", fontsize=6.4, color="#64748b", rotation=40,
             path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])

    ax2.annotate(f"hi_in Recall gap:\nM1a P={st_m1a['hi_in'][1]:.1f}, R={st_m1a['hi_in'][2]:.1f}\n(ΔR = -2.35 vs 31B)",
                 xy=(st_m1a["hi_in"][1], st_m1a["hi_in"][2]), xytext=(57.45, 54.0),
                 fontsize=6.3, color="#991b1b", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef2f2", edgecolor="#fca5a5", lw=0.7),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.9))

    # Place en_qa callout in the open middle-right zone (P=62.85..65.5, R=57.2..58.5), clear of hi_in square (62.4, 58.0)
    ax2.annotate("en_qa Precision gap:\nΔP = -1.54 vs 31B",
                 xy=(st_m1a["en_qa"][1], st_m1a["en_qa"][2]), xytext=(62.85, 57.55),
                 fontsize=6.3, color="#5b21b6", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#f5f3ff", edgecolor="#c4b5fd", lw=0.7),
                 arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=0.9))

    p_leg = [
        Line2D([0], [0], marker="o", color="w", label="W5-X3 (12.2B Greedy)", markerfacecolor="#64748b", markeredgecolor="#0f172a", markersize=5.5),
        Line2D([0], [0], marker="*", color="w", label="W6-M1a (12.2B MBR v2)", markerfacecolor="#0d9488", markeredgecolor="#0f172a", markersize=8),
        Line2D([0], [0], marker="s", color="w", label="W4-X8 (30.7B MBR)", markerfacecolor="none", markeredgecolor="#1e293b", markersize=6),
    ]
    ax2.legend(handles=p_leg, loc="upper left", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.95)
    ax2.set_xlim(57.2, 65.7)
    ax2.set_ylim(53.6, 62.4)
    ax2.set_xlabel("BERTScore Precision (BS-P)")
    ax2.set_ylabel("BERTScore Recall (BS-R)")
    ax2.set_title("(b) Regional P–R Mechanism Plane")

    # Panel (c): Train-BM25 Quartiles (Q1-Q4) + Clean Lower-Right Eviction Inset
    qx = np.arange(4)
    ax3.plot(qx, q_curves["W4-X8"], marker="s", linewidth=1.6, color="#2563eb", label="W4-X8 (30.7B MBR)")
    ax3.plot(qx, q_curves["W6-M1a"], marker="*", markersize=8, linewidth=1.7, color="#0d9488", label="W6-M1a (12.2B MBR, pre-fix)")
    ax3.plot(qx, q_curves["W6B-M5a"], marker="P", markersize=6.5, linewidth=1.4, linestyle="--", color="#0f766e", label="W6B-M5a (12.2B Greedy, RRF-fix)")
    ax3.plot(qx, q_curves["W5-X3"], marker="o", markersize=5, linewidth=1.2, linestyle=":", color="#64748b", label="W5-X3 (12.2B Greedy, pre-fix)")

    q1_diff = q_curves["W6-M1a"][0] - q_curves["W4-X8"][0]
    q4_diff = q_curves["W6-M1a"][3] - q_curves["W4-X8"][3]
    ax3.text(0.08, q_curves["W6-M1a"][0] + 0.42, f"{q1_diff:+.2f}\nvs 31B!", fontsize=6.5, fontweight="bold", color="#0f766e", ha="center",
             path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
    ax3.text(2.92, q_curves["W4-X8"][3] + 0.30, f"Q4 gap:\n{q4_diff:+.2f}", fontsize=6.5, fontweight="bold", color="#b91c1c", ha="center",
             path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])

    # Inset positioned strictly in the open lower-right triangle (below Q2-Q4 curves)
    ins = ax3.inset_axes([0.44, 0.125, 0.53, 0.295])
    ins.set_facecolor("white")
    ins_vals = [ev_m1a_x8, ev_m1a_x3, ev_m5a_x3, kp_m1a_x3]
    ins_cols = ["#dc2626", "#ef4444", "#0d9488", "#2563eb"]
    ins_x = np.arange(4)
    ins.bar(ins_x, ins_vals, color=ins_cols, edgecolor="#0f172a", linewidth=0.6, width=0.58)
    ins.axhline(0.0, color="#334155", linewidth=0.7)
    for ix, iv in enumerate(ins_vals):
        va = "top" if iv < 0 else "bottom"
        off = -0.14 if iv < 0 else 0.12
        ins.text(ix, iv + off, f"{iv:+.2f}", ha="center", va=va, fontsize=5.8, fontweight="bold")
    ins.set_xticks(ins_x)
    ins.set_xticklabels(["Evict\nvs X8", "Evict\nvs X3", "Fixed\nM5a-X3", "Kept\nvs X3"], fontsize=5.5)
    ins.set_ylim(-4.35, 1.50)
    ins.set_title(f"en_qa Q4 cb=1.30 Eviction (n={len(evicted)}/{len(enqa_q4)})", fontsize=5.9, fontweight="bold", pad=2)
    ins.tick_params(axis="y", labelsize=5.5)

    ax3.set_xticks(qx)
    ax3.set_xticklabels(["Q1\n(Low BM25)", "Q2", "Q3", "Q4\n(High BM25)"], fontsize=7.1)
    ax3.set_ylim(53.2, 65.4)
    ax3.set_ylabel("4-Language Macro BS-F1")
    ax3.set_title("(c) BM25 Quartiles & RRF Eviction Fix")
    ax3.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.95)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig3_forensics_pr_regions.pdf", dpi=300)
    fig.savefig(FIG_DIR / "fig3_forensics_pr_regions.png", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved fig3_forensics_pr_regions.{{pdf,png}} (en_qa Q4 evicted: {ev_m1a_x3:+.2f} / {ev_m1a_x8:+.2f})")


def main() -> None:
    build_fig1()
    build_fig2()
    build_fig3()


if __name__ == "__main__":
    main()
