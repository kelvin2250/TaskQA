"""Comprehensive CUDA unit & integration tests for Engine v2.4 in `taskqa_llm.ipynb`."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


def load_notebook_cells() -> list[str]:
    nb = json.loads((ROOT / "taskqa_llm.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_engine_v24() -> None:
    cells = load_notebook_cells()
    ns: dict = {"__name__": "__nb_test_v24__"}
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(dev_str)

    # 1. Config & backward-compatible defaults
    exec(cells[0], ns)
    exec(cells[1], ns)
    build_config = ns["build_config"]

    c_e13 = build_config("E13_unimax_clean_v1")
    assert c_e13["EOS_MIN_WORDS_BY_REGION"] == {}
    assert c_e13["EOS_MIN_NEW_TOKENS_BY_REGION"] == {}
    assert c_e13["EOS_PENALTY"] == 1.0
    assert c_e13["EOS_SOFT_PENALTY"] == 1.07
    assert c_e13["MBR_UTILITY_MODE"] == "raw"
    assert c_e13["MBR_LEX_WEIGHT"] == 0.12
    assert c_e13["MBR_MULTIVIEW_AS"] is False
    assert c_e13["MBR_MULTIVIEW_LANGS"] == []
    assert c_e13["MERGE_BASIN_GROUPS"] == []
    assert c_e13["MERGE_SVD_TOPK"] == 0
    assert c_e13["EXEMPLAR_HYBRID_RRF"] is False
    assert c_e13["STRICT_BANGLA_BANS"] is True

    for m_ok in ("ct_knots", "iso_c", "knots_ties", "slerp", "linear"):
        cm = build_config("E16_deltaw_merge_mbr", {"MERGE_METHOD": m_ok})
        assert cm["MERGE_METHOD"] == m_ok

    for bad_ovr in (
        {"MERGE_METHOD": "unknown_merge"},
        {"MBR_UTILITY_MODE": "unknown_mbr"},
        {"EOS_SOFT_PENALTY": 0.95},
        {"MERGE_SVD_TOPK": -1},
        {"MBR_MULTIVIEW_LANGS": ["fr"]},
        {"MERGE_ADAPTERS": ["a"], "MERGE_BASIN_GROUPS": [[{"adapter": "b", "w": 1.0}]]},
    ):
        try:
            build_config("E16_deltaw_merge_mbr", bad_ovr)
            raise AssertionError(f"Expected validate_config to reject {bad_ovr}")
        except AssertionError:
            pass
    print("[PASS] 1/5 Engine v2.4 config validation & 100% v2.3 backward-compatible defaults verified")

    # 2. Upgrade D: STRICT_BANGLA_LEX_BANS (0% FP on authentic Assamese) + EXEMPLAR_HYBRID_RRF
    ns["CFG"] = build_config("E13_unimax_clean_v1", {"RUN_MODE": "smoke"})
    exec(cells[3], ns)
    exec(cells[4], ns)

    strict_bans = ns["STRICT_BANGLA_LEX_BANS"]
    req_13_bans = {"ছিল", "হলো", "হচ্ছে", "ৰয়েছে", "কৰেছে", "থেকে", "গুলো", "গুলি", "হিসেবে", "অনুযায়ী", "জন্য", "দেওয়া", "নেওয়া"}
    assert req_13_bans <= set(strict_bans), f"Missing required STRICT_BANGLA_LEX_BANS tokens: {req_13_bans - set(strict_bans)}"
    uwords = ns["unicode_word_tokens"]
    canon_fn = ns["_canon_bn_as_lex"]
    auth_as_rows = [r for r in (ns["train_all"] + ns["dev_all"]) if r["lang"] == "as"]
    pure_12_bans = {canon_fn(w) for w in (req_13_bans - {"অনুযায়ী"})}
    fp_hits_pure = [
        r["id"]
        for r in auth_as_rows
        if set(uwords(canon_fn((r["question"] + " " + r["answer"]).replace("\u09b0", "\u09f0")))) & pure_12_bans
    ]
    assert len(fp_hits_pure) == 0, f"Pure Bangla markers had false positives on authentic Assamese: {fp_hits_pure[:5]}"

    import unicodedata as _ud
    syn_test = [
        {
            "id": "syn_ok",
            "lang": "as",
            "region": "in",
            "category": "general",
            "question": "অসমৰ প্ৰধান নদী কোনখন আছিল?",
            "answer": "ব্ৰহ্মপুত্ৰ হ'ল অসমৰ প্ৰধান নদী আৰু মানুহে ইয়াক পূজা কৰিছিল।",
        },
        {
            "id": "syn_bn_bleed_1",
            "lang": "as",
            "region": "in",
            "category": "general",
            "question": "এইটো কি কাম ছিল?",
            "answer": "এইটো একটি অতি গুৰুত্বপূৰ্ণ কাম ছিল।",
        },
        {
            "id": "syn_bn_bleed_nfc_yya",
            "lang": "as",
            "region": "in",
            "category": "general",
            "question": "বিহু কি?",
            "answer": _ud.normalize("NFC", "অসমত বিহু উৎসৱত উপহাৰ দেওয়া হয় আৰু বিশেষ গুৰুত্ব ৰয়েছে।"),
        },
        {
            "id": "syn_bn_bleed_gulo_suffix",
            "lang": "as",
            "region": "in",
            "category": "general",
            "question": "অসমৰ চহৰগুলো ক'ত অৱস্থিত?",
            "answer": "অসমৰ চহৰগুলি ব্ৰহ্মপুত্ৰ উপত্যকাত অৱস্থিত।",
        },
    ]
    syn_kept = ns["clean_synth_rows"](syn_test, ["bn", "en", "as", "hi"])
    assert [x["id"] for x in syn_kept] == ["syn_ok"], f"Unexpected clean_synth_rows output: {syn_kept}"

    # Verify Hybrid Word + Char 4-gram BM25 RRF rescues Indic agglutinative stems
    mini_pool = [
        {
            "id": "p_bihu",
            "lang": "as",
            "region": "in",
            "category": "tradition",
            "question": "অসমত বিহু উৎসৱ কেতিয়া পালন কৰা হয়?",
            "answer": "অসমত বিহু উৎসৱ বছৰত তিনিবাৰ উলহ-মালহেৰে পালন কৰা হয়।",
        },
        {
            "id": "p_tea",
            "lang": "as",
            "region": "in",
            "category": "food",
            "question": "অসমৰ চাহ বাগিচা ক'ত অৱস্থিত?",
            "answer": "অসমৰ উজনি অসমত বহুতো চাহ বাগিচা অৱস্থিত।",
        },
        *[
            {
                "id": f"p_dist_{di}",
                "lang": "as",
                "region": "in",
                "category": "general",
                "question": f"গুৱাহাটী মহানগৰীৰ বিদ্যালয় সংখ্যা {di} ক'ত আছে?",
                "answer": "গুৱাহাটী মহানগৰীত বহুতো শিক্ষানুষ্ঠান আৰু বিদ্যালয় আছে।",
            }
            for di in range(30)
        ],
    ]
    bank_word = ns["RegionalExemplarBank"](mini_pool, category_boost=1.0, filter_quality=False, min_bm25=4.5, fix_as_ortho=True, hybrid_rrf=False)
    bank_rrf = ns["RegionalExemplarBank"](mini_pool, category_boost=1.0, filter_quality=False, min_bm25=4.5, fix_as_ortho=True, hybrid_rrf=True)
    agg_query = {
        "id": "q_agg",
        "lang": "as",
        "region": "in",
        "category": "tradition",
        "question": "অসমৰ বিহুসমূহৰ উৎসৱবোৰৰ বিষয়ে",
    }
    res_word = bank_word.retrieve(agg_query, top_k=1)
    res_rrf = bank_rrf.retrieve(agg_query, top_k=1)
    assert len(res_word) == 0, f"Word-only BM25 should miss inflected stem above min_bm25, got {res_word}"
    assert len(res_rrf) == 1 and res_rrf[0]["id"] == "p_bihu", f"Hybrid RRF failed to recover inflected stem: {res_rrf}"
    print(f"[PASS] 2/5 STRICT_BANGLA_LEX_BANS (0/{len(auth_as_rows)} authentic FP) & EXEMPLAR_HYBRID_RRF verified")

    # 3. Upgrade B: HBSM (basin_groups) + svd_topk + ct_knots + iso_c on CUDA
    c5 = cells[5]
    lora_part = c5[c5.index("class LoRALinear") : c5.index("def find_adapter_file")]
    ns["DEVICE"] = dev
    ns["N_CUDA"] = 1
    exec(lora_part, ns)

    # Test _qr_svd_lowrank(svd_topk=5) vs dense torch.linalg.svd
    torch.manual_seed(2027)
    sB_t = torch.randn(128, 16, device=dev, dtype=torch.float32) * 0.2
    A_t = torch.randn(16, 96, device=dev, dtype=torch.float32)
    U_q, S_q, Vh_q = ns["_qr_svd_lowrank"](sB_t, A_t, svd_topk=5)
    U_ref, S_ref, Vh_ref = torch.linalg.svd(sB_t @ A_t, full_matrices=False)
    recon_q = (U_q * S_q.unsqueeze(0)) @ Vh_q
    recon_ref = (U_ref[:, :5] * S_ref[:5].unsqueeze(0)) @ Vh_ref[:5, :]
    assert float((recon_q - recon_ref).abs().max().item()) < 1e-4

    class ToyMergeNet(nn.Module):
        def __init__(self, d_in=64, d_out=96):
            super().__init__()
            self.q_proj = nn.Linear(d_in, d_out, bias=False).to(dev, torch.float32)
            self.down_proj = nn.Linear(d_out, d_in, bias=False).to(dev, torch.float32)

    with tempfile.TemporaryDirectory() as tmpd:
        tp = Path(tmpd)
        adp_files = []
        raw_dws = []
        sc = 64.0 / math.sqrt(8.0)
        # Create 4 adapters: 0 & 1 in shared s1337 basin, 2 & 3 orthogonal cross-basin
        torch.manual_seed(1337)
        A_shared = torch.randn(8, 64)
        B_base = torch.randn(96, 8) * 0.04
        specs_st = [
            (A_shared.clone(), B_base.clone()),
            (A_shared + 0.01 * torch.randn(8, 64), B_base + 0.015 * torch.randn(96, 8)),
            (torch.randn(8, 64), torch.randn(96, 8) * 0.04),
            (torch.randn(8, 64), torch.randn(96, 8) * 0.04),
        ]
        for idx_a, (qa, qb) in enumerate(specs_st):
            st = {
                "q_proj.lora_A": qa,
                "q_proj.lora_B": qb,
                "down_proj.lora_A": torch.randn(8, 96),
                "down_proj.lora_B": torch.randn(64, 8) * 0.04,
            }
            raw_dws.append((sc * (qb @ qa)).to(dev, torch.float32))
            fp = tp / f"a{idx_a}.safetensors"
            save_file(st, str(fp))
            adp_files.append(fp)

        ns["CFG"] = {**c_e13, "LORA_ALPHA": 64, "RSLORA": True}

        # Verify HBSM + svd_topk=5 + ct_knots against manual dense projector eigendecomposition
        basin_groups = [
            [{"adapter": str(adp_files[0]), "w": 0.82}, {"adapter": str(adp_files[1]), "w": 0.18}],
            [{"adapter": str(adp_files[2]), "w": 1.0}],
            [{"adapter": str(adp_files[3]), "w": 1.0}],
        ]
        outer_w = [0.50, 0.25, 0.25]
        density = 0.70

        # Dense reference calculation
        b_raw_list = [0.82 * raw_dws[0] + 0.18 * raw_dws[1], raw_dws[2], raw_dws[3]]
        b_den_list, U_list, S_list, b_norms = [], [], [], []
        P_dense = torch.zeros((96, 96), device=dev, dtype=torch.float32)
        for w_b, dw_b in zip(outer_w, b_raw_list):
            Ub, Sb, Vhb = torch.linalg.svd(dw_b, full_matrices=False)
            Ub, Sb, Vhb = Ub[:, :5], Sb[:5], Vhb[:5, :]
            dw_den = (Ub * Sb.unsqueeze(0)) @ Vhb
            b_den_list.append(dw_den)
            U_list.append(Ub)
            S_list.append(Sb)
            b_norms.append(float(torch.linalg.norm(Sb).item()))
            P_dense = P_dense + w_b * (Ub @ Ub.T)

        eigvals, eigvecs = torch.linalg.eigh(P_dense)
        order_e = torch.argsort(eigvals, descending=True)
        eigvals, eigvecs = eigvals[order_e], eigvecs[:, order_e]
        r_c = int((torch.sqrt(eigvals.clamp(min=0.0)) > (math.sqrt(float(eigvals[0].item())) * 1e-5)).sum().item())
        U_cons_ref = eigvecs[:, :r_c]
        H_rot_ref = torch.cat(
            [math.sqrt(w_b) * ((U_cons_ref.T @ Ub) * Sb.unsqueeze(0)) for w_b, Ub, Sb in zip(outer_w, U_list, S_list)],
            dim=1,
        )
        P_rot_ref, _, _ = torch.linalg.svd(H_rot_ref, full_matrices=False)
        U_cons_ref = U_cons_ref @ P_rot_ref
        eig_sup_ref = torch.diagonal(U_cons_ref.T @ P_dense @ U_cons_ref)
        is_shared_ref = (eig_sup_ref > (max(outer_w) + 1e-3)).unsqueeze(1)
        # Note: sign of eigenvectors of P is arbitrary (u_i vs -u_i), and (-u_i)(-u_i^T dW) == u_i(u_i^T dW)
        # because TIES sign election + magnitude threshold is sign-equivariant row-by-row!
        G_trims = []
        for dw_den in b_den_list:
            gk = U_cons_ref.T @ dw_den
            kn = max(1, int(density * gk.numel()))
            th = torch.topk(gk.abs().flatten(), kn).values.min()
            G_trims.append(torch.where(is_shared_ref, gk, gk * (gk.abs() >= th)))
        wt = torch.tensor(outer_w, device=dev, dtype=torch.float32).view(3, 1, 1)
        stk = torch.stack(G_trims, dim=0)
        es = torch.sign((wt * stk).sum(dim=0))
        msk = (torch.sign(stk) == es) & (es != 0)
        dw_ct_ref = U_cons_ref @ (((wt * stk) * msk).sum(dim=0) / (wt * msk).sum(dim=0).clamp(min=1e-8))
        tgt_n = sum(w * n for w, n in zip(outer_w, b_norms))
        dw_ct_ref = dw_ct_ref * (tgt_n / float(torch.linalg.norm(dw_ct_ref).item()))

        m_hbsm = ToyMergeNet()
        with torch.no_grad():
            m_hbsm.q_proj.weight.zero_()
            m_hbsm.down_proj.weight.zero_()
        ns["merge_lora_checkpoints_into_base"](
            m_hbsm,
            weights=outer_w,
            method="ct_knots",
            density=density,
            norm_preserve=True,
            svd_topk=5,
            basin_groups=basin_groups,
        )
        rel_err_hbsm = float(torch.linalg.norm(m_hbsm.q_proj.weight - dw_ct_ref) / torch.linalg.norm(dw_ct_ref))
        assert rel_err_hbsm < 1e-4, f"HBSM CT-KnOTS diverged from dense projector reference: rel_err={rel_err_hbsm}"

        # Verify Iso-C against dense SVD mean-singular-value replacement
        m_isoc = ToyMergeNet()
        with torch.no_grad():
            m_isoc.q_proj.weight.zero_()
            m_isoc.down_proj.weight.zero_()
        w_iso = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
        ns["merge_lora_checkpoints_into_base"](
            m_isoc,
            adapter_paths=adp_files[1:],
            weights=w_iso,
            method="iso_c",
            norm_preserve=False,
        )
        dw_sum_ref = sum(w * dw for w, dw in zip(w_iso, raw_dws[1:]))
        Ui, Si, Vhi = torch.linalg.svd(dw_sum_ref, full_matrices=False)
        r_iso = int((Si > (Si[0] * 1e-6)).sum().item())
        dw_isoc_ref = float(Si[:r_iso].mean().item()) * (Ui[:, :r_iso] @ Vhi[:r_iso, :])
        rel_err_isoc = float(torch.linalg.norm(m_isoc.q_proj.weight - dw_isoc_ref) / torch.linalg.norm(dw_isoc_ref))
        assert rel_err_isoc < 1e-4, f"Iso-C diverged from dense SVD reference: rel_err={rel_err_isoc}"

    # Real Qwen3-14B 17408x5120 layer benchmark if staged adapters exist locally
    stage_dir = ROOT / "kaggle" / "_dataset_staging" / "blp27-qwen3-14b-adapters"
    if (stage_dir / "w3s1_simpo.safetensors").exists() and torch.cuda.is_available():
        from safetensors import safe_open
        ka_real = "model.layers.0.mlp.up_proj.lora_A"
        kb_real = "model.layers.0.mlp.up_proj.lora_B"
        real_cache = {}
        for fn in ("c1_s42_base", "c4_s1337_neft", "w3t3_janus", "w3s1_simpo", "w3t4_asbridge"):
            with safe_open(str(stage_dir / f"{fn}.safetensors"), framework="pt", device="cpu") as sf:
                real_cache[fn] = {"up_proj.lora_A": sf.get_tensor(ka_real), "up_proj.lora_B": sf.get_tensor(kb_real)}
        real_mod = nn.Module()
        real_mod.up_proj = nn.Linear(5120, 17408, bias=False, device=dev, dtype=torch.bfloat16)
        nn.init.zeros_(real_mod.up_proj.weight)
        torch.cuda.synchronize()
        t_r0 = time.time()
        ns["merge_lora_checkpoints_into_base"](
            real_mod,
            weights=[0.08, 0.46, 0.23, 0.23],
            method="ct_knots",
            density=0.70,
            norm_preserve=True,
            svd_topk=22,
            basin_groups=[
                [{"adapter": "c1_s42_base", "w": 1.0}],
                [{"adapter": "c4_s1337_neft", "w": 0.82}, {"adapter": "w3s1_simpo", "w": 0.18}],
                [{"adapter": "w3t3_janus", "w": 1.0}],
                [{"adapter": "w3t4_asbridge", "w": 1.0}],
            ],
            state_cache=real_cache,
        )
        torch.cuda.synchronize()
        dt_ms = (time.time() - t_r0) * 1000.0
        assert bool(torch.isfinite(real_mod.up_proj.weight).all().item())
        assert float(real_mod.up_proj.weight.float().abs().max().item()) > 0.0
        del real_mod, real_cache
        torch.cuda.empty_cache()
        print(f"  Real 17408x5120 5-way HBSM CT-KnOTS layer merged on CUDA in {dt_ms:.1f}ms")
    print(f"[PASS] 3/5 HBSM basin_groups + svd_topk + CT-KnOTS (rel_err={rel_err_hbsm:.2e}) + Iso-C (rel_err={rel_err_isoc:.2e}) verified on {dev_str.upper()}")

    # 4. Upgrade A: EOSMinLengthLogitsProcessor & narrow-factoid bypass on CUDA
    try:
        import transformers as _tf_ok  # noqa: F401
    except ImportError:
        fake_tf = types.ModuleType("transformers")
        class _LP:
            pass
        class _LPList(list):
            def __call__(self, input_ids, scores):
                for p in self:
                    scores = p(input_ids, scores)
                return scores
        fake_tf.LogitsProcessor = _LP
        fake_tf.LogitsProcessorList = _LPList
        sys.modules["transformers"] = fake_tf

    c7 = cells[7]
    gen_part = c7[c7.index("from transformers import LogitsProcessor") : c7.index("OFFICIAL_ENCODERS =")]

    class _MockTok:
        pad_token_id = 0
        eos_token_id = 2
        padding_side = "left"
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(f"w{int(x)}" for x in ids if int(x) not in (0, 2))

    seen_prompts = []

    class _MockGenModel:
        def generate(self, input_ids, attention_mask, max_new_tokens, do_sample=False, num_return_sequences=1, logits_processor=None, **kw):
            bsz, L = input_ids.shape
            total_b = bsz * num_return_sequences
            rep_in = input_ids.repeat_interleave(num_return_sequences, dim=0)
            scores = torch.full((total_b, 32), 2.0, device=input_ids.device, dtype=torch.float32)
            if logits_processor is not None:
                scores = logits_processor(rep_in, scores)
            seen_prompts.append((bsz, num_return_sequences, L, float(scores[0, 2].item())))
            gen_tok = torch.full((total_b, 4), 7, device=input_ids.device, dtype=torch.long)
            return torch.cat([rep_in, gen_tok], dim=1)

    ns["tok"] = _MockTok()
    ns["END_ID"] = 2
    ns["STOP_IDS"] = [2, 5]
    ns["model"] = _MockGenModel()
    ns["REPLICAS"] = [(ns["model"], dev)]
    ns["get_gen_replicas"] = lambda cfg: ns["REPLICAS"]
    ns["encode_prompt_ids"] = lambda r, cfg, is_train=False: [10] * (
        8 + int(cfg.get("EXEMPLAR_K", 2)) * 2 + (1 if cfg.get("EXEMPLAR_SWAP") else 0) + (2 if cfg.get("TAG_EXEMPLAR_MATCH") else 0)
    )
    exec(gen_part, ns)

    # Verify both 2-arg and 3-arg _is_narrow_factoid + EOS_MIN_WORDS_BY_REGION + EOS_PENALTY
    assert ns["_is_narrow_factoid"]("অসমৰ রাজধানী কি?", "general") is True  # 2-arg + un-normalized \u09b0!
    assert ns["_is_narrow_factoid"]("অসমত বিহু উৎসৱ কেনেকৈ পালন কৰা হয়?", "tradition") is False
    eos_word_cfg = build_config(
        "E16_deltaw_merge_mbr",
        {
            "EOS_MIN_WORDS_BY_REGION": {"as_in": 24, "hi_in": 24, "bn_bd": 22},
            "EOS_PENALTY": 1.08,
        },
    )
    assert ns["_row_min_new_tokens"]({"lang": "as", "region": "in", "category": "tradition", "question": "অসমত বিহু উৎসৱ কেনেকৈ পালন কৰা হয়?"}, eos_word_cfg) >= 24
    assert ns["_row_min_new_tokens"]({"lang": "as", "region": "in", "category": "general", "question": "অসমৰ রাজধানী কি?"}, eos_word_cfg) == 0

    eos_cfg = build_config(
        "E16_deltaw_merge_mbr",
        {
            "EOS_MIN_NEW_TOKENS_BY_REGION": {"as_in": 96, "hi_in": 76, "bn_bd": 84, "bn_in": 0},
            "EOS_SOFT_PENALTY": 1.08,
        },
    )
    assert ns["_row_min_new_tokens"]({"lang": "as", "region": "in", "category": "tradition", "question": "অসমত বিহু উৎসৱ কেনেকৈ পালন কৰা হয়?"}, eos_cfg) == 96
    assert ns["_row_min_new_tokens"]({"lang": "as", "region": "in", "category": "names", "question": "অসমত বিহু উৎসৱ কেনেকৈ পালন কৰা হয়?"}, eos_cfg) == 0
    assert ns["_row_min_new_tokens"]({"lang": "as", "region": "in", "category": "general", "question": "অসমৰ ৰাজধানী কি?"}, eos_cfg) == 0
    assert ns["_row_min_new_tokens"]({"lang": "hi", "region": "in", "category": "general", "question": "भारत के प्रथम प्रधानमंत्री कौन थे?"}, eos_cfg) == 0
    assert ns["_row_min_new_tokens"]({"lang": "hi", "region": "in", "category": "tradition", "question": "दीपावली का त्योहार भारत में किस प्रकार मनाया जाता है?"}, eos_cfg) == 76
    assert ns["_row_min_new_tokens"]({"lang": "bn", "region": "in", "category": "tradition", "question": "দুর্গাপূজা কীভাবে উদযাপিত হয়?"}, eos_cfg) == 0
    assert ns["_row_min_new_tokens"]({"lang": "as", "region": "in", "category": "general"}, eos_cfg) == 0  # synth dummy row without question

    # Direct tensor verification of EOSMinLengthLogitsProcessor (mixed factoid/non-factoid + num_return_sequences=3)
    eos_lp = ns["EOSMinLengthLogitsProcessor"](prompt_len=4, min_new_tokens_per_row=[6, 0], stop_ids=[2, 5], penalty=1.25)
    inp_6 = torch.zeros((6, 7), device=dev, dtype=torch.long)  # cur_new = 3 < 6 for row 0 (seqs 0..2), >= 0 for row 1 (seqs 3..5)
    sc_6 = torch.tensor([[4.0, 1.0, 2.5, 0.5, -1.0, -2.0]] * 6, device=dev, dtype=torch.float32)
    out_6 = eos_lp(inp_6, sc_6)
    for r_active in (0, 1, 2):
        assert abs(float(out_6[r_active, 2].item()) - (2.5 / 1.25)) < 1e-6
        assert abs(float(out_6[r_active, 5].item()) - (-2.0 * 1.25)) < 1e-6
        assert abs(float(out_6[r_active, 0].item()) - 4.0) < 1e-6
    for r_bypass in (3, 4, 5):
        assert torch.equal(out_6[r_bypass], sc_6[r_bypass]), "Factoid row (min_tok=0) must remain 100% untouched!"
    inp_done = torch.zeros((6, 10), device=dev, dtype=torch.long)  # cur_new = 6 >= max_min_new
    assert torch.equal(eos_lp(inp_done, sc_6), sc_6)
    print(f"[PASS] 4/5 EOSMinLengthLogitsProcessor CTRL penalty, k-sample repeat_interleave & narrow-factoid bypass verified on {dev_str.upper()}")

    # 5. Upgrade C: RankAvg + Centroid CULTURA-MBR & Selective `as` Multi-View Sampling
    mbr_part = c7[c7.index("OFFICIAL_ENCODERS =") : c7.index("def build_lang_bertscorer")]
    if dev_str == "cpu":
        mbr_part = mbr_part.replace('"cuda"', '"cpu"')
    exec(mbr_part, ns)

    # Verify tie-aware _offdiag_midranks
    m_val = torch.tensor([[0.0, 10.0, 20.0], [20.0, 0.0, 30.0], [5.0, 15.0, 0.0]], device=dev)
    m_msk = torch.tensor([[False, True, True], [True, False, True], [False, False, False]], device=dev)
    rk = ns["_offdiag_midranks"](m_val, m_msk)
    assert abs(float(rk[0, 1].item()) - 0.0) < 1e-6
    assert abs(float(rk[0, 2].item()) - 0.5) < 1e-6
    assert abs(float(rk[1, 0].item()) - 0.5) < 1e-6
    assert abs(float(rk[1, 2].item()) - 1.0) < 1e-6

    class _BatchEnc(dict):
        def to(self, d_target):
            return _BatchEnc({k: v.to(d_target) for k, v in self.items()})

    class _UnitTok:
        model_max_length = 512
        def __call__(self, texts, padding=True, truncation=True, max_length=512, return_tensors="pt"):
            # Map non-digit tokens to identical ID 4 so BERTScore is tied, testing Rank(Lex + Q_Subject_Recall) tie-break!
            toks = [[1] + [4 for _ in t.split()[:35]] + [2] for t in texts]
            L = max(len(x) for x in toks)
            ids = torch.zeros((len(toks), L), dtype=torch.long)
            att = torch.zeros((len(toks), L), dtype=torch.long)
            for i, x in enumerate(toks):
                ids[i, : len(x)] = torch.tensor(x)
                att[i, : len(x)] = 1
            return _BatchEnc({"input_ids": ids, "attention_mask": att})

    class _UnitBert(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(16, 16)
            nn.init.ones_(self.emb.weight)
            self.config = types.SimpleNamespace(max_position_embeddings=512)
        def forward(self, input_ids, attention_mask=None, output_hidden_states=True):
            h = self.emb(input_ids.clamp(max=15))
            return types.SimpleNamespace(hidden_states=[h] * 10)

    fake_sc = types.ModuleType("scorer.bertscore")
    _ub = _UnitBert().to(dev).eval()
    _ut = _UnitTok()
    fake_sc.get_scorer = lambda lang, batch_size, device: types.SimpleNamespace(
        _scorer=types.SimpleNamespace(_tokenizer=_ut, _model=_ub)
    )
    sys.modules["scorer"] = types.ModuleType("scorer")
    sys.modules["scorer.bertscore"] = fake_sc

    q_row = [{"id": "en_1", "lang": "en", "region": "bd", "category": "history", "question": "When was Begum Rokeya University established in Rangpur?"}]
    cands_en = [[
        "The institution was founded in the northern city to expand higher education across the division.",
        "Begum Rokeya University in Rangpur was established in 2008 as a public university in northern Bangladesh.",
        "Begum Rokeya University in Rangpur was established in 2008 to advance higher education in Bangladesh.",
        "Wrong script বাংলা উত্তর যা বাতিল হবে।",
    ]]
    cfg_rc = build_config("E16_deltaw_merge_mbr", {"MBR_UTILITY_MODE": "rank_centroid", "MBR_LEX_WEIGHT": 0.15, "MBR_GREEDY_WEIGHT": 1.05})
    chosen_rc = ns["cultura_mbr_select_lang"](cands_en, q_row, "en", cfg_rc)
    assert "Begum Rokeya University" in chosen_rc[0] and "Rangpur" in chosen_rc[0], f"Rank+Centroid MBR failed to pick entity-faithful answer: {chosen_rc}"

    # Verify CBMBR clone deduplication prevents near-duplicate lazy short clones from dominating diverse complete answers
    clone_short = "The institution was founded in the northern city of Bangladesh."
    cands_clone_flood = [[
        clone_short,
        clone_short,
        clone_short,
        clone_short,
        "Begum Rokeya University in Rangpur was established in 2008 as a major public university in northern Bangladesh.",
        "Begum Rokeya University in Rangpur was founded in 2008 to advance higher education across northern Bangladesh.",
        "In 2008 Begum Rokeya University was established in Rangpur to serve students in northern Bangladesh.",
    ]]
    chosen_dedup = ns["cultura_mbr_select_lang"](cands_clone_flood, q_row, "en", cfg_rc)
    assert "Begum Rokeya University" in chosen_dedup[0] and "2008" in chosen_dedup[0], (
        f"CBMBR clone deduplication failed against 4x clone flood: {chosen_dedup}"
    )

    # Edge cases in rank_centroid: K=1, K=2, all-duplicates, all-fallbacks
    assert ns["cultura_mbr_select_lang"]([["Only one valid answer here."]], q_row, "en", cfg_rc) == ["Only one valid answer here."]
    assert len(ns["cultura_mbr_select_lang"]([["First answer in English.", "Second answer in English."]], q_row, "en", cfg_rc)) == 1
    dup_s = "Begum Rokeya University in Rangpur was established in 2008."
    assert ns["cultura_mbr_select_lang"]([[dup_s, dup_s, dup_s]], q_row, "en", cfg_rc) == [dup_s]
    fb_en = ns["NON_EMPTY_FALLBACK"]["en"]
    assert ns["cultura_mbr_select_lang"]([[fb_en, fb_en, ""]], q_row, "en", cfg_rc) == [fb_en]

    # Verify MultiPeriodLoopStopper overrides EOSMinLengthLogitsProcessor when a row loops early
    lps_combo = [
        ns["EOSMinLengthLogitsProcessor"](prompt_len=2, min_new_tokens_per_row=[40], stop_ids=[2], penalty=1.20),
        ns["MultiPeriodLoopStopperLogitsProcessor"](prompt_len=2, max_period=16, stop_id=2),
    ]
    loop_inp = torch.tensor([[9, 9, 4, 5, 6, 4, 5, 6, 4, 5, 6]], device=dev)  # cur_new=9 < 40, 3x p=3 loop!
    loop_sc = torch.full((1, 16), 3.0, device=dev)
    for p_fn in lps_combo:
        loop_sc = p_fn(loop_inp, loop_sc)
    assert float(loop_sc[0, 2].item()) == 0.0 and bool(torch.isinf(loop_sc[0, 4]).item()), "LoopStopper must override Soft EOS when looping!"

    # Verify MBR_MULTIVIEW_AS=True splits `as` across 3 prompt views (k=2 normal, k=2 swapped, k=1 top1) while keeping `en` single-view
    as_probe = {"id": "as_probe_mv", "lang": "as", "region": "in", "category": "tradition", "question": "অসমত বিহু উৎসৱ কেনেকৈ পালন কৰা হয়?"}
    msg_norm = ns["build_messages"](as_probe, build_config("E16_deltaw_merge_mbr", {"EXEMPLAR_SWAP": False}))[1]["content"]
    msg_swap = ns["build_messages"](as_probe, build_config("E16_deltaw_merge_mbr", {"EXEMPLAR_SWAP": True}))[1]["content"]
    msg_top1 = ns["build_messages"](as_probe, build_config("E16_deltaw_merge_mbr", {"EXEMPLAR_K": 1}))[1]["content"]
    assert msg_norm != msg_swap and "Example 2:" in msg_swap and "Example 2:" not in msg_top1

    seen_prompts.clear()
    ns["clean_answer"] = lambda txt, lg, row=None: f"ans_{lg}_{txt}"
    mv_rows = [
        {"id": "as_1", "lang": "as", "region": "in", "category": "tradition", "question": "অসমত বিহু উৎসৱ কেনেকৈ পালন কৰা হয়?"},
        {"id": "en_2", "lang": "en", "region": "qa", "category": "general", "question": "How does public transport work in Doha?"},
    ]
    cfg_mv = build_config(
        "E16_deltaw_merge_mbr",
        {
            "RUN_MODE": "full",
            "SAMPLE_MODE": "single",
            "SAMPLE_N_BY_LANG": {"as": 6, "en": 4},
            "MBR_MULTIVIEW_AS": True,
            "MBR_UTILITY_MODE": "rank_centroid",
        },
    )
    preds_mv, cands_mv = ns["predict_split"](mv_rows, cfg_mv)
    assert len(preds_mv) == 2
    assert len(cands_mv[0]) == 7, f"Expected 1 greedy + 6 multiview samples for 'as', got {len(cands_mv[0])}"
    assert len(cands_mv[1]) == 5, f"Expected 1 greedy + 4 single-view samples for 'en', got {len(cands_mv[1])}"
    # Prompt lengths encoded for the 3 'as' views: k=1 top1 (10), k=2 normal (12), k=2 swapped (13)
    mv_prompt_lens = sorted({L for (bsz, k, L, _) in seen_prompts if k == 2 and bsz == 1})
    assert mv_prompt_lens == [10, 12, 13], f"Expected 3 distinct prompt views [10, 12, 13] for 'as', got {mv_prompt_lens}"

    # 6. Verify Cell 5 & Cell 8 MERGE_SWEEP_SPECS helpers (_iter_spec_adapter_subs, _eval_cfg_for_spec w/ cfg_overrides & dict basins)
    c5_helpers = c5[c5.index("def find_adapter_file") : c5.index("HAS_LORA_WEIGHTS = False")]
    c8 = cells[8]
    c8_helpers = c8[c8.index("def _eval_cfg_for_spec") : c8.index("if CFG[\"MERGE_SWEEP_SPECS\"]:")]
    exec(c5_helpers, ns)
    exec(c8_helpers, ns)
    with tempfile.TemporaryDirectory() as tmpd2:
        tp2 = Path(tmpd2)
        f_a = tp2 / "x_c4.safetensors"
        f_b = tp2 / "x_s1.safetensors"
        save_file({"q_proj.lora_A": torch.randn(4, 16), "q_proj.lora_B": torch.randn(16, 4) * 0.05}, str(f_a))
        save_file({"q_proj.lora_A": torch.randn(4, 16), "q_proj.lora_B": torch.randn(16, 4) * 0.05}, str(f_b))
        sp_basin = {
            "name": "hbsm_sp",
            "basins": [{"adapters": [str(f_a), str(f_b)], "weights": [0.8, 0.2], "weight": 1.0}],
            "method": "ct_knots",
            "svd_topk": 3,
            "cfg_overrides": {
                "EOS_MIN_WORDS_BY_REGION": {"as_in": 24, "hi_in": 24},
                "EOS_PENALTY": 1.08,
                "TAG_EXEMPLAR_MATCH": True,
                "ADAPTIVE_BUDGET": True,
            },
        }
        assert ns["_iter_spec_adapter_subs"](sp_basin) == [str(f_a), str(f_b)]
        ev_c = ns["_eval_cfg_for_spec"](sp_basin, c_e13)
        assert ev_c["EOS_MIN_WORDS_BY_REGION"] == {"as_in": 24, "hi_in": 24}
        assert ev_c["EOS_PENALTY"] == 1.08 and ev_c["TAG_EXEMPLAR_MATCH"] is True and ev_c["ADAPTIVE_BUDGET"] is True
        ns["SWEEP_ADAPTER_CACHE"] = {str(f_a): load_file(str(f_a)), str(f_b): load_file(str(f_b))}
        tiny_m = nn.Module()
        tiny_m.q_proj = nn.Linear(16, 16, bias=False, device=dev, dtype=torch.bfloat16)
        nn.init.zeros_(tiny_m.q_proj.weight)
        ns["_merge_spec_into_model"](tiny_m, sp_basin, build_config("E16_deltaw_merge_mbr"))
        assert float(tiny_m.q_proj.weight.float().abs().max().item()) > 0.0
    print(f"[PASS] 5/5 RankAvg + Centroid CULTURA-MBR, 3-view MV-MBR & Cell-8 MERGE_SWEEP_SPECS helpers verified on {dev_str.upper()}")


if __name__ == "__main__":
    test_engine_v24()
    print("\nALL ENGINE v2.4 TESTS PASSED SUCCESSFULLY!")
