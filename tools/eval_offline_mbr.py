"""Fast cached-embedding offline CUDA calibrator for RankAvg + Centroid CULTURA-MBR on `dev_mbr_cands.jsonl`."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import importlib.metadata as _im
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

_orig_im_version = _im.version
_im.version = lambda n: "0.35.0" if n in ("huggingface-hub", "huggingface_hub") else _orig_im_version(n)
from transformers import AutoModel, AutoTokenizer
import transformers.tokenization_utils_base as _tub
_tub.list_repo_templates = lambda *a, **k: []

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "blp27_task2"))


def load_notebook_mbr_ns() -> dict:
    nb = json.loads((ROOT / "taskqa_llm.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    ns: dict = {"__name__": "__offline_mbr_eval__"}
    exec(cells[0], ns)
    exec(cells[1], ns)
    ns["CFG"] = ns["build_config"]("E14_cultura_mbr_fbeta", {})
    exec(cells[3], ns)
    exec(cells[4], ns)
    c7 = cells[7]
    mbr_part = c7[c7.index("OFFICIAL_ENCODERS =") : c7.index("def seq_logps_on")]
    exec(mbr_part, ns)
    c8 = cells[8]
    score_part = c8[c8.index("def _paired_macro_bootstrap") : c8.index("run_identity =")]
    exec(score_part, ns)
    return ns


@torch.no_grad()
def precompute_lang_embeddings(ns: dict, lang: str, texts: list[str], batch_size: int = 128) -> dict[str, torch.Tensor | None]:
    repo, layer, norm_bn = ns["OFFICIAL_ENCODERS"][lang]
    bn_norm = ns.get("_BN_NORM")
    local_root = os.environ.get("BLP27_MODEL_DIR")
    if local_root and (Path(local_root) / repo / "config.json").exists():
        mpath = str(Path(local_root) / repo)
    else:
        from huggingface_hub import snapshot_download
        ldir = ROOT / "runs" / "_hf_scorers" / repo.replace("/", "__")
        mpath = snapshot_download(repo, local_dir=str(ldir), ignore_patterns=["*.msgpack", "*.h5", "*.ot", "tf_model*", "flax_model*"])
    etok = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
    emdl = AutoModel.from_pretrained(mpath, local_files_only=True).to("cuda").eval()
    uniq_raw = sorted(set(texts))
    prep_map = {t: (bn_norm(t.strip()) if (norm_bn and bn_norm and t.strip()) else t.strip()) for t in uniq_raw}
    uniq_prep = sorted({v for v in prep_map.values() if v})

    prep_embs: dict[str, torch.Tensor | None] = {"": None}
    order = sorted(range(len(uniq_prep)), key=lambda i: len(uniq_prep[i]))
    for st in range(0, len(order), batch_size):
        chunk = [uniq_prep[i] for i in order[st : st + batch_size]]
        enc = etok(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
        h9 = F.normalize(emdl(**enc, output_hidden_states=True).hidden_states[layer].float(), dim=-1)
        lens = enc["attention_mask"].sum(dim=-1).tolist()
        for b_i, s_txt in enumerate(chunk):
            lc = int(lens[b_i])
            prep_embs[s_txt] = h9[b_i, :lc].to(torch.float16).cpu() if lc > 2 else None
        del enc, h9
    del emdl
    torch.cuda.empty_cache()
    return {t: prep_embs.get(prep_map[t]) for t in uniq_raw}


@torch.no_grad()
def fast_select_and_score_lang(
    ns: dict,
    rows_lang: list[dict],
    cands_lang: list[list[str]],
    emb_dict: dict[str, torch.Tensor | None],
    lang: str,
    cfg: dict,
) -> tuple[list[float], list[float], list[float]]:
    reg_beta_map = cfg.get("MBR_BETA_BY_REGION") or {}
    lang_beta_map = cfg.get("MBR_BETA_BY_LANG") or {}
    short_beta = float(cfg.get("MBR_SHORT_FACTOID_BETA", 0.95))
    rho = float(cfg.get("MBR_POWER", 1.0))
    greedy_w = float(cfg.get("MBR_GREEDY_WEIGHT", 1.0))
    util_mode = str(cfg.get("MBR_UTILITY_MODE", "raw"))
    w_lex = float(cfg.get("MBR_LEX_WEIGHT", 0.12))
    c_bonus = float(cfg.get("MBR_CENTROID_BONUS", 0.0))
    fb_str = ns["NON_EMPTY_FALLBACK"][lang]
    unicode_word_tokens = ns["unicode_word_tokens"]
    script_ok = ns["script_ok"]
    _rep3 = ns["_rep3"]
    lcs_rouge_l = ns["lcs_rouge_l"]
    _question_subject_tokens = ns["_question_subject_tokens"]
    _offdiag_midranks = ns["_offdiag_midranks"]

    P_out, R_out, F_out = [], [], []
    for row, cands in zip(rows_lang, cands_lang):
        if cfg.get("_FORCE_GREEDY"):
            chosen_c = cands[0]
        else:
            K = len(cands)
            n_orig = int(row.get("n_orig_cands", row.get("_n_orig_cands", K)) or K)
            if n_orig <= 0 or n_orig > K:
                n_orig = K
            embs = [emb_dict.get(c) for c in cands]
            valid = [e is not None for e in embs]
            if not any(valid):
                chosen_c = cands[0]
            else:
                tok_lists = [unicode_word_tokens(c) for c in cands]
                word_lens = [len(tl) for tl in tok_lists]
                rep3_vals = [_rep3(c) for c in cands]
                soks = [script_ok(c, lang) for c in cands]
                valid_ref = [
                    (b_idx < n_orig) and ok_e and sok and (r3 < 0.32) and (c.strip() != fb_str)
                    for b_idx, (ok_e, sok, r3, c) in enumerate(zip(valid, soks, rep3_vals, cands))
                ]
                clean_lens = [word_lens[b] for b, ok_r in enumerate(valid_ref) if ok_r]
                orig_lens = word_lens[:n_orig] if word_lens[:n_orig] else word_lens
                med_len = float(np.median(clean_lens if clean_lens else orig_lens))
                reg_key = f"{lang}_{row['region']}"
                if row.get("_short_intent", False):
                    beta_row = float(cfg.get("MBR_DYNAMIC_SHORT_BETA", short_beta))
                elif med_len <= 16.0 or row.get("category") == "names":
                    beta_row = short_beta
                elif reg_key in reg_beta_map:
                    beta_row = float(reg_beta_map[reg_key])
                elif lang in lang_beta_map:
                    beta_row = float(lang_beta_map[lang])
                else:
                    beta_row = float(cfg.get("MBR_BETA", 1.0))
                beta_sq = beta_row ** 2

                L_max = max(e.size(0) for e in embs if e is not None)
                d = next(e.size(1) for e in embs if e is not None)
                pad_e = torch.zeros((K, L_max, d), device="cuda", dtype=torch.float16)
                valid_mask = torch.zeros((K, L_max), device="cuda", dtype=torch.bool)
                content_mask = torch.zeros((K, L_max), device="cuda", dtype=torch.bool)
                for a, e in enumerate(embs):
                    if e is not None:
                        la = e.size(0)
                        pad_e[a, :la] = e.to("cuda")
                        valid_mask[a, :la] = True
                        content_mask[a, 1 : la - 1] = True
                sim = torch.einsum("ald,bmd->ablm", pad_e, pad_e).float()
                sim.masked_fill_(~valid_mask.unsqueeze(0).unsqueeze(2), -1e9)
                max_sim = sim.max(dim=-1).values * content_mask.unsqueeze(1)
                P_mat = max_sim.sum(dim=-1) / content_mask.sum(dim=-1).clamp(min=1).unsqueeze(1)
                v_mask = torch.tensor(valid, device="cuda")
                P_mat = P_mat * (v_mask.unsqueeze(1) & v_mask.unsqueeze(0))
                R_mat = P_mat.T
                denom = (beta_sq * P_mat + R_mat).clamp(min=1e-8)
                U_bs = torch.where((P_mat + R_mat) > 0, (1.0 + beta_sq) * P_mat * R_mat / denom, torch.zeros_like(P_mat))

                ref_weights = torch.ones(K, device="cuda")
                ref_weights[0] = greedy_w
                if n_orig < K:
                    ref_weights[n_orig:] = 0.0
                for b_i, ok_r in enumerate(valid_ref):
                    if not ok_r:
                        ref_weights[b_i] = 0.0
                if float(ref_weights.sum().item()) <= 1e-6:
                    orig_mask = torch.tensor([b_i < n_orig for b_i in range(K)], device="cuda", dtype=torch.float32)
                    ref_weights = torch.tensor([greedy_w if b_i == 0 else 1.0 for b_i in range(K)], device="cuda") * v_mask.float() * orig_mask
                if float(ref_weights.sum().item()) <= 1e-6:
                    chosen_c = cands[0]
                    vc = emb_dict.get(chosen_c)
                    vr = emb_dict.get(row["answer"])
                    if vc is None or vr is None:
                        P_out.append(0.0); R_out.append(0.0); F_out.append(0.0)
                    else:
                        sim_gr = (vc.to("cuda").float() @ vr.to("cuda").float().T)
                        p_v = float(sim_gr.max(dim=1).values.mean().item()) * 100.0
                        r_v = float(sim_gr.max(dim=0).values.mean().item()) * 100.0
                        P_out.append(p_v); R_out.append(r_v); F_out.append((2.0 * p_v * r_v / (p_v + r_v)) if (p_v + r_v) > 0 else 0.0)
                    continue

                if util_mode == "rank_centroid" and K >= 2:
                    f1_den = (P_mat + R_mat).clamp(min=1e-8)
                    F1_mat = torch.where((P_mat + R_mat) > 0, 2.0 * P_mat * R_mat / f1_den, torch.zeros_like(P_mat))
                    vr_mask = ref_weights > 0
                    eye_m = torch.eye(K, device="cuda", dtype=torch.bool)
                    off_mask = (~eye_m) & v_mask.unsqueeze(1) & vr_mask.unsqueeze(0)
                    if int(off_mask.sum().item()) >= 2:
                        q_subj = _question_subject_tokens(row.get("question", ""), lang, cfg)
                        q_rec = [(len(set(tl) & q_subj) / len(q_subj)) if q_subj else 0.0 for tl in tok_lists]
                        L_cpu = torch.zeros((K, K), dtype=torch.float32)
                        for a_i in range(K):
                            if not valid[a_i]:
                                continue
                            for b_i in range(a_i + 1, K):
                                if not valid[b_i]:
                                    continue
                                rl_v = lcs_rouge_l(cands[a_i], cands[b_i])
                                if q_subj:
                                    L_cpu[a_i, b_i] = 0.60 * rl_v + 0.40 * q_rec[a_i]
                                    L_cpu[b_i, a_i] = 0.60 * rl_v + 0.40 * q_rec[b_i]
                                else:
                                    L_cpu[a_i, b_i] = rl_v
                                    L_cpu[b_i, a_i] = rl_v
                        L_mat = L_cpu.to("cuda")
                        R_bs = _offdiag_midranks(U_bs, off_mask)
                        R_lex = _offdiag_midranks(L_mat, off_mask)
                        U_mat = (1.0 - w_lex) * R_bs + w_lex * R_lex
                        U_mat = torch.where(eye_m & v_mask.unsqueeze(1), torch.ones_like(U_mat), U_mat)
                    else:
                        U_mat = U_bs
                    if rho != 1.0:
                        U_mat = U_mat.clamp(min=0.0).pow(rho)
                    if cfg.get("_USE_CENTROID", True):
                        tok_sets = [set(tl) for tl in tok_lists]
                        clone_mult = torch.ones(K, device="cuda", dtype=torch.float32)
                        for b_i in range(K):
                            if not valid_ref[b_i]:
                                continue
                            c_cnt = 0.0
                            sb = tok_sets[b_i]
                            for a_i in range(K):
                                if not valid_ref[a_i]:
                                    continue
                                sa = tok_sets[a_i]
                                u_sz = len(sa | sb)
                                jacc = (len(sa & sb) / u_sz) if u_sz > 0 else 1.0
                                if jacc >= 0.85 and float(F1_mat[a_i, b_i].item()) >= 0.95:
                                    c_cnt += 1.0
                            clone_mult[b_i] = max(1.0, c_cnt) ** 0.75
                        ref_weights = ref_weights / clone_mult
                        if bool(vr_mask.any().item()) and float(ref_weights.sum().item()) > 1e-6:
                            w_dedup = ref_weights / ref_weights.sum()
                            cent_j = (F1_mat * w_dedup.unsqueeze(1)).sum(dim=0)
                            mean_cent = cent_j[vr_mask].mean().clamp(min=1e-6)
                            cent_norm = (cent_j / mean_cent).clamp(min=0.05)
                            ref_weights = ref_weights * cent_norm
                else:
                    U_mat = U_bs.clamp(min=0.0).pow(rho) if rho != 1.0 else U_bs

                if n_orig < K and K >= 3:
                    eye_loo = torch.eye(K, device="cuda", dtype=torch.float32)
                    w_row_mat = ref_weights.unsqueeze(0) * (1.0 - eye_loo)
                    row_den = w_row_mat.sum(dim=1)
                    exp_util = torch.where(
                        row_den > 1e-6,
                        (U_mat * w_row_mat).sum(dim=1) / row_den.clamp(min=1e-6),
                        (U_mat * ref_weights.unsqueeze(0)).sum(dim=1) / ref_weights.sum(),
                    )
                else:
                    exp_util = (U_mat * ref_weights.unsqueeze(0)).sum(dim=1) / ref_weights.sum()
                if util_mode == "rank_centroid" and K >= 2 and c_bonus > 0.0 and cfg.get("_USE_CENTROID", True) and bool(vr_mask.any().item()):
                    c_vals = cent_j[v_mask]
                    if c_vals.numel() > 1:
                        c_gt = (c_vals.unsqueeze(1) > c_vals.unsqueeze(0)).float().sum(dim=1)
                        c_eq = (c_vals.unsqueeze(1) == c_vals.unsqueeze(0)).float().sum(dim=1) - 1.0
                        c_rk = torch.zeros_like(cent_j)
                        c_rk[v_mask] = (c_gt + 0.5 * c_eq) / float(c_vals.numel() - 1)
                        exp_util = exp_util + c_bonus * c_rk

                for a, c in enumerate(cands):
                    if (
                        not valid[a]
                        or not soks[a]
                        or rep3_vals[a] >= 0.32
                        or (med_len >= 12.0 and word_lens[a] < 0.50 * med_len)
                        or (med_len <= 16.0 and word_lens[a] > max(26.0, 1.75 * med_len))
                        or (a >= n_orig and word_lens[a] > max(26.0, 1.38 * med_len))
                    ):
                        exp_util[a] = -1.0
                best_a = int(exp_util.argmax().item())
                chosen_c = cands[best_a] if exp_util[best_a] >= 0 else cands[0]

        vc = emb_dict.get(chosen_c)
        vr = emb_dict.get(row["answer"])
        if vc is None or vr is None:
            P_out.append(0.0)
            R_out.append(0.0)
            F_out.append(0.0)
        else:
            sim_gr = (vc.to("cuda").float() @ vr.to("cuda").float().T)
            p_v = float(sim_gr[1:-1, :].max(dim=1).values.mean().item()) * 100.0
            r_v = float(sim_gr[:, 1:-1].max(dim=0).values.mean().item()) * 100.0
            f_v = (2.0 * p_v * r_v / (p_v + r_v)) if (p_v + r_v) > 0 else 0.0
            P_out.append(p_v)
            R_out.append(r_v)
            F_out.append(f_v)
    return P_out, R_out, F_out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cands_jsonl", help="Path to dev_mbr_cands.jsonl")
    args = ap.parse_args()

    cpath = Path(args.cands_jsonl)
    ns = load_notebook_mbr_ns()
    dev_rows = [dict(r) for r in ns["dev_rows"]]
    cand_recs = [json.loads(ln) for ln in cpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rec_by_id = {r["id"]: r for r in cand_recs}
    cand_lists = []
    for r in dev_rows:
        rec = rec_by_id[r["id"]]
        if "n_orig_cands" in rec:
            r["n_orig_cands"] = int(rec["n_orig_cands"])
        if rec.get("short_intent"):
            r["_short_intent"] = True
        cand_lists.append(rec["candidates"])

    t0 = time.time()
    emb_by_lang = {}
    for lg in ("as", "bn", "en", "hi"):
        idxs = [i for i, r in enumerate(dev_rows) if r["lang"] == lg]
        all_t = [dev_rows[i]["answer"] for i in idxs] + [c for i in idxs for c in cand_lists[i]]
        emb_by_lang[lg] = precompute_lang_embeddings(ns, lg, all_t)
    print(f"Precomputed all Layer-9 embeddings across 4 languages in {time.time()-t0:.1f}s!", flush=True)

    base_cfg = ns["build_config"](
        "E14_cultura_mbr_fbeta",
        {
            "MBR_BETA_BY_REGION": {"as_in": 1.24, "hi_in": 1.26, "bn_bd": 1.16, "bn_in": 1.04, "en_bd": 1.15, "en_qa": 1.15},
            "MBR_SHORT_FACTOID_BETA": 0.95,
            "MBR_POWER": 1.5,
            "MBR_GREEDY_WEIGHT": 1.25,
        },
    )
    specs = [
        ("greedy_c4_clean", {"_FORCE_GREEDY": True}),
        ("w3m1_raw_fbeta_p15", {"MBR_UTILITY_MODE": "raw", "MBR_POWER": 1.5, "MBR_GREEDY_WEIGHT": 1.25}),
        ("raw_fbeta_p20_gw10", {"MBR_UTILITY_MODE": "raw", "MBR_POWER": 2.0, "MBR_GREEDY_WEIGHT": 1.00}),
        ("rank_only_w08_p15", {"MBR_UTILITY_MODE": "rank_centroid", "MBR_LEX_WEIGHT": 0.08, "_USE_CENTROID": False, "MBR_POWER": 1.5}),
        ("rank_only_w12_p15", {"MBR_UTILITY_MODE": "rank_centroid", "MBR_LEX_WEIGHT": 0.12, "_USE_CENTROID": False, "MBR_POWER": 1.5}),
        ("rank_centroid_w06_p15", {"MBR_UTILITY_MODE": "rank_centroid", "MBR_LEX_WEIGHT": 0.06, "_USE_CENTROID": True, "MBR_POWER": 1.5}),
        ("rank_centroid_w12_p15", {"MBR_UTILITY_MODE": "rank_centroid", "MBR_LEX_WEIGHT": 0.12, "_USE_CENTROID": True, "MBR_POWER": 1.5}),
        ("rank_centroid_w12_p10", {"MBR_UTILITY_MODE": "rank_centroid", "MBR_LEX_WEIGHT": 0.12, "_USE_CENTROID": True, "MBR_POWER": 1.0}),
        ("rank_centroid_w08_cb05", {"MBR_UTILITY_MODE": "rank_centroid", "MBR_LEX_WEIGHT": 0.08, "_USE_CENTROID": True, "MBR_CENTROID_BONUS": 0.05, "MBR_POWER": 1.5}),
    ]

    ref_df = None
    m1_df = None
    for name, ov in specs:
        cfg = {**base_cfg, **ov}
        recs = []
        for lg in ("as", "bn", "en", "hi"):
            idxs = [i for i, r in enumerate(dev_rows) if r["lang"] == lg]
            P_l, R_l, F_l = fast_select_and_score_lang(
                ns, [dev_rows[i] for i in idxs], [cand_lists[i] for i in idxs], emb_by_lang[lg], lg, cfg
            )
            for j, i in enumerate(idxs):
                recs.append({"id": dev_rows[i]["id"], "lang": lg, "BS_P": P_l[j], "BS_R": R_l[j], "BS_F1": F_l[j]})
        df = pd.DataFrame(recs).sort_values("id").reset_index(drop=True)
        by_lg = df.groupby("lang")["BS_F1"].mean().to_dict()
        mac_f1 = float(np.mean(list(by_lg.values())))
        mac_p = float(df.groupby("lang")["BS_P"].mean().mean())
        mac_r = float(df.groupby("lang")["BS_R"].mean().mean())
        if name == "greedy_c4_clean":
            ref_df = df
            ci_str = "baseline"
        elif name == "w3m1_raw_fbeta_p15":
            m1_df = df
            lo, hi, pv = ns["_paired_macro_bootstrap"](ref_df, df)
            ci_str = f"vs_greedy=[{lo:+.3f},{hi:+.3f}]"
        else:
            lo, hi, pv = ns["_paired_macro_bootstrap"](m1_df, df)
            ci_str = f"vs_w3m1=[{lo:+.3f},{hi:+.3f}] p={pv:.3f}"
        lg_s = {k: round(v, 2) for k, v in sorted(by_lg.items())}
        print(f"[{name:24s}] Macro={mac_f1:.4f} (P={mac_p:.2f}/R={mac_r:.2f}) | {ci_str:32s} | {lg_s}", flush=True)


if __name__ == "__main__":
    main()
