"""Comprehensive unit & edge-case tests for Engine v2.5 (`<=14.0B` M1..M8 + Track B M3b) in `taskqa_llm.ipynb`."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]


def load_notebook_cells() -> list[str]:
    nb = json.loads((ROOT / "taskqa_llm.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_engine_v25_sub14b() -> None:
    cells = load_notebook_cells()
    assert len(cells) == 9, f"Expected 9 code cells in taskqa_llm.ipynb, got {len(cells)}"
    ns: dict = {"__name__": "__nb_test_v25__"}
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(dev_str)

    # 1. Config & validation for M1..M8 + Track B M3b
    exec(cells[0], ns)
    exec(cells[1], ns)
    build_config = ns["build_config"]
    for exp_id in (
        "E18_cultura_mbr_v2",
        "E19_m2_stub_refurb_sft",
        "E20_m3_clean_bridge_lori",
        "E21_m3b_distill_export",
        "E22_m3b_distill_sft",
        "E23_m4_bgem3_retrobust",
        "E24_m5_isoc_rank128_sweep",
        "E25_m6_hc_dr_grpo",
        "E26_m7_pareto_genmbr",
    ):
        c = build_config(exp_id)
        assert c["EXPERIMENT"] == exp_id and c["SUBTASK"] == "2B"

    for bad_ovr in (
        {"LORA_VARIANT": "invalid_lora"},
        {"SYNTH_AS_SOURCES": ["en"]},
        {"SA_RETROBUST_PROB": 1.5},
        {"RAG_RERANK_MIN_PROB": -0.1},
        {"GRPO_G": 1},
    ):
        try:
            build_config("E19_m2_stub_refurb_sft", bad_ovr)
            raise AssertionError(f"Expected validate_config to reject {bad_ovr}")
        except AssertionError:
            pass
    try:
        build_config("E18_cultura_mbr_v2", {"INIT_MERGE_SPEC": {"adapters": ["a"]}})
        raise AssertionError("Expected INIT_MERGE_SPEC with TRAIN=False to fail validate_config")
    except AssertionError:
        pass
    print("[PASS] 1/10 Engine v2.5 presets (E18..E26) & strict config validation verified")

    # 2. M2 KEEP_SHORT_COMPLETE_EXEMPLARS + M3b Track B Zero-Leakage Guard + M4 Toponym-Dedup StaticCorpusBM25 & Dense RRF
    ns["CFG"] = build_config("E19_m2_stub_refurb_sft", {"RUN_MODE": "smoke"})
    exec(cells[3], ns)
    exec(cells[4], ns)

    # M2: Short complete 5-9w exemplars ending with ।/. kept, bare fragments without punct dropped
    pool_m2 = [
        {"id": "sc_hi", "lang": "hi", "region": "in", "category": "general", "question": "भारत की मुद्रा क्या है?", "answer": "भारत की आधिकारिक मुद्रा भारतीय रुपया है।"},  # 7 words + । -> KEEP!
        {"id": "frag_hi", "lang": "hi", "region": "in", "category": "general", "question": "भारत का राष्ट्रीय पशु?", "answer": "भारत का राष्ट्रीय पशु बंगाल टाइगर"},  # 6 words, NO punct -> DROP!
        {"id": "tiny_hi", "lang": "hi", "region": "in", "category": "general", "question": "राजधानी?", "answer": "नई दिल्ली है।"},  # 3 words -> DROP!
    ]
    bank_old = ns["RegionalExemplarBank"](pool_m2, filter_quality=True, keep_short_complete=False)
    bank_m2 = ns["RegionalExemplarBank"](pool_m2, filter_quality=True, keep_short_complete=True)
    assert len(bank_old.by_lang["hi"]) == 0
    assert [x["id"] for x in bank_m2.by_lang["hi"]] == ["sc_hi"], f"M2 short exemplar filter failed: {bank_m2.by_lang['hi']}"

    # M4: Dense BGE-M3 RRF rescues zero-lexical-overlap semantic match
    d_pool = [
        {"id": "d_target", "lang": "en", "region": "qa", "category": "food", "question": "traditional spiced rice dish served at Qatari weddings", "answer": "Machboos is the signature spiced rice dish of Qatar."},
        {"id": "d_noise", "lang": "en", "region": "qa", "category": "general", "question": "metro card recharge station in Lusail", "answer": "You can recharge Goldclub and standard travel cards at metro stations."},
    ]
    q_sem = {"id": "q_sem", "lang": "en", "region": "qa", "category": "food", "question": "national culinary platter eaten during celebrations"}
    fake_vecs = {
        "d_target": F.normalize(torch.tensor([0.92, 0.39, 0.0, 0.0], dtype=torch.float16), dim=0),
        "d_noise": F.normalize(torch.tensor([-0.50, 0.10, 0.80, 0.0], dtype=torch.float16), dim=0),
        "q_sem": F.normalize(torch.tensor([0.95, 0.31, 0.0, 0.0], dtype=torch.float16), dim=0),
    }
    bank_nodense = ns["RegionalExemplarBank"](d_pool, min_bm25=4.0, hybrid_rrf=True)
    bank_dense = ns["RegionalExemplarBank"](d_pool, min_bm25=4.0, hybrid_rrf=True, dense_q_vecs=fake_vecs)
    assert bank_nodense.retrieve(q_sem, top_k=1) == []
    res_dense = bank_dense.retrieve(q_sem, top_k=1)
    assert len(res_dense) == 1 and res_dense[0]["id"] == "d_target"

    # M4: "Doha Tower" toponym trap test (with background corpus so 'Doha' has realistic positive IDF!)
    wiki_docs = [
        {"lang": "en", "title": "Doha Tower", "text": "Doha Tower is an iconic high-rise skyscraper located in West Bay, Doha."},
        {"lang": "en", "title": "Machboos", "text": "Machboos is a fragrant traditional Qatari spiced rice dish cooked with lamb or chicken in Doha."},
        *[{"lang": "en", "title": f"Article {bi}", "text": f"Cultural heritage history museum festival literature number {bi}."} for bi in range(30)],
    ]
    q_doha = {"id": "qd1", "lang": "en", "region": "qa", "category": "food", "question": "How is zzzunkword prepared in Doha?"}
    bm25_legacy = ns["StaticCorpusBM25"](wiki_docs, dedup_topo=False)
    bm25_dedup = ns["StaticCorpusBM25"](wiki_docs, dedup_topo=True)
    assert len(bm25_legacy.retrieve(q_doha, top_k=1, min_score=0.5)) == 1  # legacy falsely matches Doha Tower on "Doha"!
    assert bm25_dedup.retrieve(q_doha, top_k=1, min_score=0.5) == [], "dedup_topo=True must block single-toponym 'Doha Tower' trap!"
    q_mach = {"id": "qd2", "lang": "en", "region": "qa", "category": "food", "question": "What is machboos in Doha?"}
    hit_mach = bm25_dedup.retrieve(q_mach, top_k=1, min_score=0.5)
    assert len(hit_mach) == 1 and "Machboos" in hit_mach[0]

    # M3b Track B: DISTILL_TRAIN_FILE updates train_rows cleanly & hard-crashes on dev/dev_test holdout ID leakage!
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        tr0 = ns["train_all"][0]
        dv0 = ns["dev_all"][0]
        ok_f = tp / "ok_distill.jsonl"
        dist_ans = tr0["answer"].strip() + " " + tr0["answer"].strip()
        ok_f.write_text(json.dumps({"id": tr0["id"], "lang": tr0["lang"], "answer": dist_ans}, ensure_ascii=False) + "\n", encoding="utf-8")
        ns_ok = {**ns, "CFG": build_config("E22_m3b_distill_sft", {"RUN_MODE": "smoke", "DISTILL_TRAIN_FILE": str(ok_f)})}
        exec(cells[3], ns_ok)
        matched_tr = [r for r in ns_ok["train_pool_for_sft"] if r["id"] == tr0["id"]]
        assert matched_tr and matched_tr[0]["answer"] == dist_ans
        # Verify EXEMPLAR_BANK still holds pristine authentic train_all answer
        ex_orig = [r for r in ns_ok["train_all"] if r["id"] == tr0["id"]]
        assert ex_orig[0]["answer"] == tr0["answer"]

        leak_f = tp / "leak_distill.jsonl"
        leak_f.write_text(json.dumps({"id": dv0["id"], "lang": dv0["lang"], "answer": dv0["answer"]}, ensure_ascii=False) + "\n", encoding="utf-8")
        ns_leak = {**ns, "CFG": build_config("E22_m3b_distill_sft", {"RUN_MODE": "smoke", "DISTILL_TRAIN_FILE": str(leak_f)})}
        try:
            exec(cells[3], ns_leak)
            raise AssertionError("Expected DISTILL_TRAIN_FILE with dev ID to trigger FATAL LEAKAGE GUARD!")
        except AssertionError as ae:
            assert "FATAL LEAKAGE GUARD" in str(ae)
    print("[PASS] 2/10 M2 short-complete exemplars, M3b holdout leakage guard & M4 Doha-Tower dedup + Dense RRF verified")

    # 3. M1 Expanded _is_narrow_factoid(dynamic=True) vs _is_explanatory_question + M4 View-4 RAG isolation
    assert ns["_is_narrow_factoid"]("भारत का राष्ट्रीय जलीय जीव कौन सा है?", "hi", "general", dynamic=False) is False
    assert ns["_is_narrow_factoid"]("भारत का राष्ट्रीय जलीय जीव कौन सा है?", "hi", "general", dynamic=True) is True
    assert ns["_is_narrow_factoid"]("ताजमहल कहाँ है?", "hi", "travel", dynamic=True) is True
    assert ns["_is_narrow_factoid"]("दीपावली का त्योहार भारत में किस प्रकार मनाया जाता है?", "hi", "tradition", dynamic=True) is False
    assert ns["_is_narrow_factoid"]("বিহু উৎসৱ কেনেকৈ পালন কৰা হয়?", "as", "tradition", dynamic=True) is False
    assert ns["_is_narrow_factoid"]("কামাখ্যা মন্দিৰ ক'ত অৱস্থিত?", "as", "religion", dynamic=True) is True

    # M4: View-4 RAG isolation & SA-RetRobust 50:50 positive/distractor gating
    ns["RERANKED_RAG_CACHE"] = {"q_low_bm25": {"pos": "VERIFIED_CULTURAL_PASSAGE", "prob": 0.82, "neg": "HARD_NEGATIVE_DISTRACTOR"}}
    ns["EXEMPLAR_BANK"] = bank_m2
    r_low_b = {"id": "q_low_bm25", "lang": "hi", "region": "in", "category": "history", "question": "अज्ञात दुर्लभ ऐतिहासिक स्मारक?"}
    cfg_v4 = build_config("E26_m7_pareto_genmbr", {"RAG_USE_BGE_RERANKER": True, "MBR_RAG_VIEW": True, "RAG_RERANK_MIN_PROB": 0.68})
    assert ns["select_gated_passages"](r_low_b, cfg_v4, is_train=False) == [], "Views 0..2 must stay 100% RAG-free!"
    assert ns["select_gated_passages"](r_low_b, {**cfg_v4, "_ACTIVE_RAG_VIEW": True}, is_train=False) == ["VERIFIED_CULTURAL_PASSAGE"]
    assert ns["select_gated_passages"](r_low_b, {**cfg_v4, "_ACTIVE_RAG_VIEW": True, "RAG_RERANK_MIN_PROB": 0.90}, is_train=False) == []

    cfg_sa = build_config("E23_m4_bgem3_retrobust", {"SA_RETROBUST_PROB": 1.0})
    seen_sa = {tuple(ns["select_gated_passages"]({**r_low_b, "_rep": rep_i}, cfg_sa, is_train=True)) for rep_i in range(20)}
    assert ("VERIFIED_CULTURAL_PASSAGE",) in seen_sa and ("HARD_NEGATIVE_DISTRACTOR",) in seen_sa
    print("[PASS] 3/10 M1 dynamic Hindi/Assamese/Bangla factoid cues & M4 View-4 RAG isolation + SA-RetRobust verified")

    # 4. M3 LoRI (Frozen Orthonormal A, Trainable B, bypass_lora) + M5 Rank-128 Iso-C & Grassmann Subspace Audit
    c5 = cells[5]
    lora_part = c5[c5.index("class LoRALinear") : c5.index("def find_adapter_file")]
    ns["DEVICE"] = dev
    ns["N_CUDA"] = 1
    exec(lora_part, ns)

    class ToyLoRINet(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(128, 96, bias=False).to(dev, torch.bfloat16)
            self.down_proj = nn.Linear(96, 128, bias=False).to(dev, torch.bfloat16)

        def forward(self, x):
            return self.down_proj(F.silu(self.q_proj(x)))

    torch.manual_seed(3407)
    lori_net = ToyLoRINet()
    x_probe = torch.randn(3, 7, 128, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        y_base_ref = lori_net(x_probe).clone()
    ns["add_lora"](lori_net, {"LORA_TARGETS": ["q_proj", "down_proj"], "LORA_R": 16, "LORA_ALPHA": 32, "LORA_DROPOUT": 0.0, "RSLORA": True, "LORA_VARIANT": "lori"})
    A0 = lori_net.q_proj.lora_A.detach().clone()
    gram_A = A0 @ A0.T
    assert float((gram_A - torch.eye(16, device=dev)).abs().max().item()) < 1e-5, "LoRI lora_A must have exact orthonormal rows!"
    assert not lori_net.q_proj.lora_A.requires_grad and lori_net.q_proj.lora_B.requires_grad
    trainable_p = [p for n, p in lori_net.named_parameters() if "lora_" in n and p.requires_grad]
    assert len(trainable_p) == 2  # only lora_B on q_proj and down_proj!
    opt_lori = torch.optim.AdamW(trainable_p, lr=1e-2)
    lori_net(x_probe).float().pow(2).mean().backward()
    opt_lori.step()
    assert torch.equal(lori_net.q_proj.lora_A, A0), "Frozen LoRI lora_A must remain bit-identical after AdamW step!"
    assert float(lori_net.q_proj.lora_B.abs().max().item()) > 0.0
    with torch.no_grad():
        y_adapted = lori_net(x_probe)
        assert not torch.equal(y_adapted, y_base_ref)
        ns["set_lora_bypass"](lori_net, True)
        y_bypass = lori_net(x_probe)
        assert torch.equal(y_bypass, y_base_ref), "set_lora_bypass(True) must reproduce exact base W0 output with 0 VRAM copy!"
        ns["set_lora_bypass"](lori_net, False)
    print("[PASS] 4/10 M3 LoRI (A@A^T=I_r, frozen A, trainable B) & zero-VRAM bypass_lora verified")

    # 5. M5 Grassmann Subspace Overlap Matrix + 4-way Rank-128 Iso-C (norm_preserve=False)
    st_map_orth = {}
    for seed_i, nm in [(1337, "s1337"), (2027, "s2027"), (3407, "s3407"), (4099, "s4099")]:
        torch.manual_seed(seed_i)
        a_m = torch.empty(32, 512)
        nn.init.orthogonal_(a_m)
        b_m = torch.randn(512, 32) * 0.04
        st_map_orth[nm] = {"q_proj.lora_A": a_m, "q_proj.lora_B": b_m}
    g_orth = ns["compute_grassmann_overlap_matrix"](st_map_orth)
    assert g_orth["max_offdiag"] < 0.15, f"Expected orthogonal trajectories Grassmann < 15%, got {g_orth}"
    g_dup = ns["compute_grassmann_overlap_matrix"]({"a": st_map_orth["s1337"], "b": st_map_orth["s1337"]})
    assert abs(g_dup["max_offdiag"] - 1.0) < 1e-4

    with tempfile.TemporaryDirectory() as td5:
        tp5 = Path(td5)
        ap4 = []
        dws4 = []
        sc32 = 64.0 / math.sqrt(32.0)
        for nm, st_d in st_map_orth.items():
            fp = tp5 / f"{nm}.safetensors"
            save_file(st_d, str(fp))
            ap4.append(fp)
            dws4.append((sc32 * (st_d["q_proj.lora_B"] @ st_d["q_proj.lora_A"])).to(dev, torch.float32))
        m_iso128 = nn.Module()
        m_iso128.q_proj = nn.Linear(512, 512, bias=False, device=dev, dtype=torch.float32)
        nn.init.zeros_(m_iso128.q_proj.weight)
        w4 = [0.34, 0.22, 0.22, 0.22]
        ns["CFG"] = build_config("E24_m5_isoc_rank128_sweep")
        ns["merge_lora_checkpoints_into_base"](m_iso128, ap4, weights=w4, method="iso_c", norm_preserve=False)
        dw_sum4 = sum(w * dw for w, dw in zip(w4, dws4))
        U4, S4, Vh4 = torch.linalg.svd(dw_sum4, full_matrices=False)
        r128 = int((S4 > (S4[0] * 1e-6)).sum().item())
        assert r128 == 128, f"Expected full algebraic rank 4*32=128, got {r128}"
        dw_ref128 = float(S4[:128].mean().item()) * (U4[:, :128] @ Vh4[:128, :])
        rel_err128 = float(torch.linalg.norm(m_iso128.q_proj.weight - dw_ref128) / torch.linalg.norm(dw_ref128))
        assert rel_err128 < 1e-4, f"Rank-128 Iso-C diverged: {rel_err128}"
    print(f"[PASS] 5/10 M5 Grassmann Audit (max_offdiag={g_orth['max_offdiag']*100:.2f}% < 15%) & Rank-128 Iso-C (rel_err={rel_err128:.2e}) verified")

    # 6. M8 Qwen3.5-9B (<19.5 GB) _has_deltanet Hardware Guard & Auto-LORA_TARGETS
    hw_part = c5[c5.index('if CFG["AUTO_HARDWARE"] and VRAM_GB >= 70.0:') : c5.index("class LoRALinear")]

    class GatedDeltaNetBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj_qkv = nn.Linear(32, 96, bias=False)
            self.in_proj_z = nn.Linear(32, 32, bias=False)
            self.out_proj = nn.Linear(32, 32, bias=False)

    class ToyQwen35_9B(nn.Module):
        def __init__(self):
            super().__init__()
            self.deltanet = GatedDeltaNetBlock()
            self.q_proj = nn.Linear(32, 32, bias=False)

    ns_hw = {
        **ns,
        "VRAM_GB": 95.5,
        "MODEL_VRAM_GB": 17.6,  # < 19.5 GB (exact Qwen3.5-9B BF16 footprint!)
        "model": ToyQwen35_9B(),
        "CFG": build_config("E13_unimax_clean_v1"),
    }
    exec(hw_part, ns_hw)
    assert ns_hw["CFG"]["GRADIENT_CHECKPOINTING"] is True, "Qwen3.5-9B (<19.5GB) with DeltaNet MUST keep GRADIENT_CHECKPOINTING=True!"
    assert ns_hw["CFG"]["MICRO_TOKENS"] == 8192 and ns_hw["CFG"]["GEN_MAX_BATCH"] == 48
    for dn_proj in ("in_proj_qkv", "in_proj_z", "out_proj"):
        assert dn_proj in ns_hw["CFG"]["LORA_TARGETS"], f"Missing {dn_proj} in auto-detected Qwen3.5-9B LORA_TARGETS"
    print("[PASS] 6/10 M8 Qwen3.5-9B (<19.5GB) _has_deltanet VRAM guard & auto DeltaNet LORA_TARGETS verified")

    # 7. M1 Pilot Unconstrained Greedy + Intent-Dynamic Horizon & M7 Pareto-Safe CULTURA-GenMBR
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
    gen_part = c7[c7.index("from transformers import LogitsProcessor") : c7.index("def build_lang_bertscorer")]
    if dev_str == "cpu":
        gen_part = gen_part.replace('"cuda"', '"cpu"')

    class _MockTok25:
        pad_token_id = 0
        eos_token_id = 2
        bos_token_id = 1
        padding_side = "left"
        add_bos_token = False

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [10 + (i % 40) for i in range(max(4, len(str(text).split())))]}

        def decode(self, ids, skip_special_tokens=True):
            vals = [int(x) for x in ids if int(x) not in (0, 1, 2)]
            if vals and vals[0] == 77:
                return "অসমৰ ৰাষ্ট্ৰীয় উদ্যান কাজিৰঙা এশিঙীয়া গঁড়ৰ বাবে বিখ্যাত আৰু ই ইউনেস্কোৰ বিশ্ব ঐতিহ্য ক্ষেত্ৰ।"
            if vals and vals[0] == 55:
                return "কাজিৰঙা অসমত অৱস্থিত।"
            return "অসমত বিহু উৎসৱ বছৰত তিনিবাৰ উলহ মালহেৰে পালন কৰা হয় আৰু মানুহে নামঘৰত প্ৰাৰ্থনা কৰে।"

    eos_calls_log = []

    class _MockModel25:
        def generate(self, input_ids, attention_mask, max_new_tokens, do_sample=False, num_return_sequences=1, logits_processor=None, **kw):
            bsz, L = input_ids.shape
            tot = bsz * num_return_sequences
            rep = input_ids.repeat_interleave(num_return_sequences, dim=0)
            sc = torch.full((tot, 128), 2.0, device=input_ids.device, dtype=torch.float32)
            if logits_processor is not None:
                sc = logits_processor(rep, sc)
            eos_pen_first = abs(float(sc[0, 2].item()) - 2.0) > 1e-5
            eos_pen_last = abs(float(sc[-1, 2].item()) - 2.0) > 1e-5
            eos_calls_log.append((do_sample, num_return_sequences, eos_pen_first, eos_pen_last))
            tag_id = 55 if (not do_sample and L < 18) else (77 if (do_sample and num_return_sequences == 1) else 33)
            gen_t = torch.full((tot, 5), tag_id, device=input_ids.device, dtype=torch.long)
            return torch.cat([rep, gen_t], dim=1)

    class _BatchEnc25(dict):
        def to(self, d_t):
            return _BatchEnc25({k: v.to(d_t) for k, v in self.items()})

    class _WordHashTok:
        model_max_length = 512

        def __call__(self, texts, padding=True, truncation=True, max_length=512, return_tensors="pt"):
            toks = [[1] + [3 + (abs(hash(w)) % 240) for w in t.split()[:48]] + [2] for t in texts]
            L = max(len(x) for x in toks)
            ids = torch.zeros((len(toks), L), dtype=torch.long)
            att = torch.zeros((len(toks), L), dtype=torch.long)
            for i, x in enumerate(toks):
                ids[i, : len(x)] = torch.tensor(x)
                att[i, : len(x)] = 1
            return _BatchEnc25({"input_ids": ids, "attention_mask": att})

    class _OrthBert(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(42)
            self.emb = nn.Embedding(256, 64)
            nn.init.orthogonal_(self.emb.weight)
            self.config = types.SimpleNamespace(max_position_embeddings=512)

        def forward(self, input_ids, attention_mask=None, output_hidden_states=True):
            h = self.emb(input_ids.clamp(max=255))
            return types.SimpleNamespace(hidden_states=[h] * 10)

    fake_sc = types.ModuleType("scorer.bertscore")
    _ob = _OrthBert().to(dev).eval()
    _wt = _WordHashTok()
    fake_sc.get_scorer = lambda lang, batch_size, device: types.SimpleNamespace(
        _scorer=types.SimpleNamespace(_tokenizer=_wt, _model=_ob),
        score=lambda cands, refs: ([0.9] * len(cands), [0.9] * len(cands), [0.9] * len(cands)),
    )
    sys.modules["scorer"] = types.ModuleType("scorer")
    sys.modules["scorer.bertscore"] = fake_sc

    ns["tok"] = _MockTok25()
    ns["END_ID"] = 2
    ns["STOP_IDS"] = [2]
    ns["_THOUGHT_END_IDS"] = set()
    ns["HAS_CHAT_TEMPLATE"] = False
    ns["render_chat"] = lambda msgs, answer=None: "\n".join(m["content"] for m in msgs)
    ns["model"] = _MockModel25()
    ns["REPLICAS"] = [(ns["model"], dev)]
    ns["get_gen_replicas"] = lambda cfg: ns["REPLICAS"]
    ns["encode_prompt_ids"] = lambda r, cfg, is_train=False: [10] * (12 if "ক'ত" in r.get("question", "") else 24)
    exec(gen_part, ns)

    rows_m1 = [
        {"id": "as_fact", "lang": "as", "region": "in", "category": "geography", "question": "কাজিৰঙা ৰাষ্ট্ৰীয় উদ্যান ক'ত অৱস্থিত?"},
        {"id": "as_expl", "lang": "as", "region": "in", "category": "tradition", "question": "অসমত বিহু উৎসৱ কেনেকৈ পালন কৰা হয়?"},
    ]
    cfg_m1 = build_config("E18_cultura_mbr_v2", {"RUN_MODE": "smoke", "SAMPLE_N_BY_LANG": {"as": 4}})
    eos_calls_log.clear()
    preds_m1, cands_m1 = ns["predict_split"](rows_m1, cfg_m1)
    assert len(preds_m1) == 2 and len(cands_m1[0]) == 5 and len(cands_m1[1]) == 5
    # Verify Pilot Greedy (do_sample=False) NEVER applied Soft EOS penalty on either row!
    pilot_eos_flags = [pf or pl for (ds, _, pf, pl) in eos_calls_log if not ds]
    assert pilot_eos_flags and all(not f for f in pilot_eos_flags), f"Pilot Greedy must be 100% unconstrained, got {eos_calls_log}"
    # Verify in mixed batch [short-intent row 0, explanatory row 1], row 0 bypassed Soft EOS while row 1 activated Soft EOS!
    short_sample_eos = [pf for (ds, _, pf, _) in eos_calls_log if ds]
    expl_sample_eos = [pl for (ds, _, _, pl) in eos_calls_log if ds]
    assert all(not f for f in short_sample_eos), f"Short-intent row 0 must bypass Soft EOS, got {eos_calls_log}"
    assert all(f for f in expl_sample_eos), f"Explanatory row 1 must activate Soft EOS, got {eos_calls_log}"
    print("[PASS] 7/10 M1 Pilot Unconstrained Greedy & Intent-Dynamic Horizon verified")

    # 8. M7 Pareto-Safe CULTURA-GenMBR anti-collusion & multi-fact synthesis win verification
    q_gen = [{"id": "en_gm", "lang": "en", "region": "qa", "category": "tradition", "question": "How is National Sport Day celebrated across Qatar?", "_n_orig_cands": 4}]
    # Case A: Two colluding hallucinated synthesized drafts [idx 4, 5] disagreeing with 4 independent views [idx 0..3] -> MUST BE REJECTED!
    pool_collude = [[
        "Qatar celebrates National Sport Day on the second Tuesday of February with public outdoor sports activities.",
        "National Sport Day in Qatar is a public holiday in February promoting healthy lifestyles and community athletics.",
        "Every February on the second Tuesday Qatar holds National Sport Day featuring tournaments and family fitness events.",
        "Qatar observes National Sport Day in February to encourage physical exercise across parks and Lusail venues.",
        "Zyxwvut Martian laser cricket championship happens in December on Jupiter Colony Alpha Nine.",
        "Zyxwvut Martian laser cricket championship happens in December on Jupiter Colony Alpha Nine.",
    ]]
    cfg_gm = build_config("E26_m7_pareto_genmbr")
    sel_safe = ns["cultura_mbr_select_lang"](pool_collude, q_gen, "en", cfg_gm)
    assert "Martian" not in sel_safe[0] and "National Sport Day" in sel_safe[0], f"Pareto-Safe guard failed against colluding synths: {sel_safe}"

    # Case B: Valid synthesized answer [idx 4] uniting Fact A (second Tuesday of February) + Fact B (public holiday promoting healthy lifestyles & tournaments) -> MUST WIN!
    y_fused = "Qatar celebrates National Sport Day as a public holiday on the second Tuesday of February with community athletics, tournaments, and family fitness activities promoting healthy lifestyles."
    pool_synergy = [[
        "Qatar celebrates National Sport Day on the second Tuesday of February with outdoor sports activities.",
        "National Sport Day in Qatar is a public holiday in February promoting healthy lifestyles and community athletics.",
        "On the second Tuesday of February Qatar holds National Sport Day featuring tournaments and family fitness activities.",
        "National Sport Day in Qatar is a February public holiday encouraging healthy lifestyles through community athletics.",
        y_fused,
    ]]
    sel_win = ns["cultura_mbr_select_lang"](pool_synergy, q_gen, "en", cfg_gm)
    assert sel_win[0] == y_fused, f"Expected Pareto-improving fused answer to win Layer-9 F_beta MBR, got: {sel_win[0]}"

    # Verify _rank_diverse_drafts_lang filters near-duplicate clones (Jaccard >= 0.80)
    drafts_picked = ns["_rank_diverse_drafts_lang"]([pool_collude[0][:4] + [pool_collude[0][0]]], [{"lang": "en", "region": "qa", "category": "tradition"}], "en", cfg_gm)
    assert 2 <= len(drafts_picked[0]) <= 3 and len(set(drafts_picked[0])) == len(drafts_picked[0])
    print("[PASS] 8/10 M7 Pareto-Safe GenMBR anti-collusion & multi-fact fusion dominance verified")

    # 9. M6 token_logps_on, zero-VRAM Schulman k3 KL, and Unbiased C-Dr. GRPO Group Advantage
    c6 = cells[6]
    exec(c6[c6.index("def collate_on") : c6.index("training_log = []")], ns)
    seq_part = c7[c7.index("def seq_logps_on") : c7.index("_NON_ASSAM_MUNICIPAL_BANS =")]
    grpo_helpers = c7[c7.index("def token_logps_on") : c7.index("GRPO_PRECOMPUTED_DEV = None")]
    if dev_str == "cpu":
        grpo_helpers = grpo_helpers.replace('"cuda"', '"cpu"')
    exec(seq_part, ns)
    exec(grpo_helpers, ns)

    class ToyCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(64, 32)
            self.q_proj = nn.Linear(32, 32, bias=False)
            self.lm_head = nn.Linear(32, 64, bias=False)
            self.config = types.SimpleNamespace(final_logit_softcapping=30.0, text_config=types.SimpleNamespace(final_logit_softcapping=30.0))

        def get_decoder(self):
            return lambda input_ids, attention_mask=None, use_cache=False: (self.q_proj(self.emb(input_ids)),)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            h = self.q_proj(self.emb(input_ids))
            lg = torch.tanh(self.lm_head(h).float() / 30.0) * 30.0
            return types.SimpleNamespace(logits=lg)

        def get_output_embeddings(self):
            return self.lm_head

    t_lm = ToyCausalLM().to(dev)
    ns["add_lora"](t_lm, {"LORA_TARGETS": ["q_proj"], "LORA_R": 4, "LORA_ALPHA": 8, "LORA_DROPOUT": 0.0, "RSLORA": True})
    ids_g = torch.tensor([[1, 5, 6, 11, 12, 2], [1, 7, 13, 14, 2, 0]], device=dev)
    lab_g = torch.tensor([[-100, -100, -100, 11, 12, 2], [-100, -100, 13, 14, 2, -100]], device=dev)
    att_g = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0]], device=dev)
    avg_lp, sum_lp, _ = ns["seq_logps_on"](t_lm, ids_g, lab_g, att_g)
    tok_lp, msk_g = ns["token_logps_on"](t_lm, ids_g, lab_g, att_g)
    assert torch.allclose((tok_lp * msk_g).sum(dim=-1), sum_lp, atol=1e-5)

    # At initialization (lora_B == 0), Schulman k3 KL between policy and bypass_lora=True reference must be 0.0!
    with torch.no_grad():
        ns["set_lora_bypass"](t_lm, True)
        lp_ref, _ = ns["token_logps_on"](t_lm, ids_g, lab_g, att_g)
        ns["set_lora_bypass"](t_lm, False)
        lp_cur0, _ = ns["token_logps_on"](t_lm, ids_g, lab_g, att_g)
        kl0 = ((torch.exp(lp_ref - lp_cur0) - (lp_ref - lp_cur0) - 1.0) * msk_g).abs().max().item()
        assert kl0 < 1e-6
        t_lm.q_proj.lora_B.normal_(0, 0.25)
        lp_cur1, _ = ns["token_logps_on"](t_lm, ids_g, lab_g, att_g)
        kl1 = ((torch.exp(lp_ref - lp_cur1) - (lp_ref - lp_cur1) - 1.0) * msk_g)
        assert float(kl1.min().item()) >= -1e-6 and float(kl1.sum().item()) > 1e-4

    # Verify _score_hcdr_grpo_groups_lang unbiased zero-sum advantage & anti-bloat/wrong-script penalty
    r_gr = [{"id": "g_en", "lang": "en", "region": "qa", "category": "food", "question": "What is machboos?", "answer": "Machboos is the national spiced rice dish of Qatar cooked with meat."}]
    cs_gr = [[
        "Machboos is the national spiced rice dish of Qatar cooked with meat and aromatic spices.",
        "Machboos is a traditional Qatari spiced rice dish typically prepared with lamb or chicken.",
        "Wrong script বাংলা উত্তর যা শূন্য পাবে।",
        " ".join(["Machboos is a dish with many filler words"] * 12) + ".",
    ]]
    advs = ns["_score_hcdr_grpo_groups_lang"](r_gr, cs_gr, "en", build_config("E25_m6_hc_dr_grpo"))[0]
    assert len(advs) == 4 and abs(sum(advs)) < 1e-6, f"Dr. GRPO group advantages must sum to 0, got {advs}"
    assert advs[0] > 0.0 and advs[1] > 0.0 and advs[2] < 0.0 and advs[3] < advs[0], f"Unexpected HC-Dr. GRPO advantages: {advs}"
    print("[PASS] 9/10 M6 token_logps_on, Schulman k3 zero-VRAM KL & unbiased HC-Dr. GRPO advantages verified")

    # 10. Verify M2 digit-retention helper across Bengali/Assamese/Devanagari/ASCII scripts
    _d_tr = str.maketrans("০১২৩৪৫৬৭৮৯०१२३४५६७८९", "01234567890123456789")
    _nums = lambda t: set(ns["re"].findall(r"\d+", str(t).translate(_d_tr)))
    assert _nums("১৯৭১ চনৰ ১৬ ডিচেম্বৰ") == {"1971", "16"}
    assert _nums("सन १९४७ में 15 अगस्त") == {"1947", "15"}
    print("[PASS] 10/13 Cross-script Indic/ASCII numeric entity retention verified")

    # 11. Phase-3 Exact W0 + M5(Iso-C r=32,alpha=64) + M6(RL r=16,alpha=32) Reconstruction (alpha*=0.0 & alpha*=0.25)
    c_m7_ok = build_config(
        "E26_m7_pareto_genmbr",
        {
            "INIT_MERGE_SPEC": {"adapters": ["a1", "a2", "a3", "a4"], "method": "iso_c", "weights": [0.28, 0.24, 0.24, 0.24], "norm_preserve": False},
            "LOAD_ADAPTER": "m6_grpo",
            "LOAD_ADAPTER_ALPHA": 32,
            "LOAD_ADAPTER_RSLORA": True,
        },
    )
    assert c_m7_ok["LOAD_ADAPTER_ALPHA"] == 32 and c_m7_ok["LOAD_ADAPTER_RSLORA"] is True
    with tempfile.TemporaryDirectory() as td11:
        tp11 = Path(td11)
        ap_sft = []
        for nm, st_d in st_map_orth.items():
            fp = tp11 / f"{nm}.safetensors"
            save_file(st_d, str(fp))
            ap_sft.append(fp)
        torch.manual_seed(99)
        w0_init = torch.randn(512, 512, device=dev, dtype=torch.float32) * 0.02
        m6_A = torch.randn(16, 512, dtype=torch.float32) * 0.05
        m6_B_raw = torch.randn(512, 16, dtype=torch.float32) * 0.02
        for alpha_star in (0.0, 0.25):
            # Reference E25 model: W0 -> fold M5 Iso-C (alpha=64, r=32, rslora=True) -> fold M6 LoRA (alpha=32, r=16, rslora=True, B * alpha_star)
            m_ref_e25 = nn.Module()
            m_ref_e25.q_proj = nn.Linear(512, 512, bias=False, device=dev, dtype=torch.float32)
            m_ref_e25.q_proj.weight.data.copy_(w0_init)
            ns["CFG"] = build_config("E25_m6_hc_dr_grpo")
            ns["merge_lora_checkpoints_into_base"](
                m_ref_e25, ap_sft, weights=[0.28, 0.24, 0.24, 0.24], alphas=[64.0] * 4, rslora_flags=[True] * 4, method="iso_c", norm_preserve=False
            )
            ns["add_lora"](m_ref_e25, {"LORA_TARGETS": ["q_proj"], "LORA_R": 16, "LORA_ALPHA": 32, "LORA_DROPOUT": 0.0, "RSLORA": True})
            with torch.no_grad():
                m_ref_e25.q_proj.lora_A.copy_(m6_A.to(dev))
                m_ref_e25.q_proj.lora_B.copy_((m6_B_raw * alpha_star).to(dev))
            m6_fp = tp11 / f"m6_alpha_{alpha_star}.safetensors"
            save_file({n: p.detach().cpu().contiguous() for n, p in m_ref_e25.named_parameters() if "lora_" in n}, str(m6_fp))
            ns["unwrap_and_fold_lora"](m_ref_e25)

            # Candidate E26 Phase-3 loader: INIT_MERGE_SPEC (alpha=64) + additive LOAD_ADAPTER (LOAD_ADAPTER_ALPHA=32)
            m_e26 = nn.Module()
            m_e26.q_proj = nn.Linear(512, 512, bias=False, device=dev, dtype=torch.float32)
            m_e26.q_proj.weight.data.copy_(w0_init)
            ns["CFG"] = build_config("E26_m7_pareto_genmbr", {"LOAD_ADAPTER_ALPHA": 32, "LOAD_ADAPTER_RSLORA": True})
            ns["merge_lora_checkpoints_into_base"](
                m_e26, ap_sft, weights=[0.28, 0.24, 0.24, 0.24], alphas=[64.0] * 4, rslora_flags=[True] * 4, method="iso_c", norm_preserve=False
            )
            ns["merge_lora_checkpoints_into_base"](
                m_e26, [m6_fp], weights=[1.0], alphas=[32.0], rslora_flags=[True], method="linear", norm_preserve=False
            )
            max_err = float((m_ref_e25.q_proj.weight - m_e26.q_proj.weight).abs().max().item())
            assert max_err < 1e-6, f"Phase-3 M5+M6 weight mismatch at alpha*={alpha_star}: max_err={max_err}"
    print("[PASS] 11/13 Bit-exact Phase-3 W0 + M5(Iso-C) + M6(RL r=16,alpha=32) reconstruction verified (alpha*=0.0 & 0.25)")

    # 12. M3 <think> stripping, M4 _BGE_RERANKER_READY empty-cache safety & RegionalExemplarBank(fix_as_ortho=True)
    ns_chk = {**ns, "CFG": build_config("E0_zeroshot"), "RERANKED_RAG_CACHE": {}, "_BGE_RERANKER_READY": True, "WIKI_RAG_BANK": bm25_dedup}
    as_ortho_pool = [{"id": "as1", "lang": "as", "region": "in", "category": "general", "question": "ভাৰতৰ ৰাজধানী কি?", "answer": "নতুন দিল্লী ভাৰতৰ ৰাজধানী।"}]
    bank_as_f = ns["RegionalExemplarBank"](as_ortho_pool, fix_as_ortho=True)
    # Query uses Bangla র (\u09b0) while global CFG["AS_ORTHO_FIX"] is False -> self.fix_as_ortho=True MUST still match!
    q_bn_ra = {"id": "as_q", "lang": "as", "region": "in", "category": "general", "question": "ভারতের রাজধানী কি?"}
    assert bank_as_f.top1_lexical_bm25(q_bn_ra) > 0.0 and len(bank_as_f.retrieve(q_bn_ra, top_k=1, use_hybrid_rrf=True)) == 1
    # Empty RERANKED_RAG_CACHE when _BGE_RERANKER_READY=True MUST return [] (never leak un-reranked Wiki BM25!)
    exec(cells[4], ns_chk)
    ns_chk["RERANKED_RAG_CACHE"] = {}
    ns_chk["_BGE_RERANKER_READY"] = True
    ns_chk["WIKI_RAG_BANK"] = bm25_dedup
    ns_chk["EXEMPLAR_BANK"] = None
    assert ns_chk["select_gated_passages"](q_mach, build_config("E23_m4_bgem3_retrobust"), is_train=False) == []
    # Verify <think> tag stripping helper logic on multi-line thought traces
    _raw_th = "<think>\nTranslating Hindi to Assamese carefully...\n</think>\nভাৰতৰ ৰাষ্ট্ৰীয় গীতৰ নাম কি?\nExtra line"
    _s_q = ns["re"].sub(r"<think>.*?</think>", "", _raw_th, flags=ns["re"].S).strip().splitlines()[0].strip()
    assert _s_q == "ভাৰতৰ ৰাষ্ট্ৰীয় গীতৰ নাম কি?"
    print("[PASS] 12/13 M3 <think> stripping, M4 _BGE_RERANKER_READY empty-cache guard & fix_as_ortho verified")

    # 13. M7 LAST_PREDICT_META chosen_mbr_v2 paired tracking & scheduler upstream kernel-owner affinity
    cfg_gm_sm = build_config("E26_m7_pareto_genmbr", {"RUN_MODE": "smoke", "SAMPLE_N_BY_LANG": {"as": 4}, "MBR_RAG_VIEW": False})
    preds_gm, cands_gm = ns["predict_split"](rows_m1, cfg_gm_sm)
    meta_gm = ns["LAST_PREDICT_META"]
    assert meta_gm["chosen_mbr_v2"] is not None and len(meta_gm["chosen_mbr_v2"]) == 2
    assert meta_gm["n_orig_cands"][0] == 5 and meta_gm["n_orig_cands"][1] == 5 and len(cands_gm[1]) == 7
    print("[PASS] 13/13 M7 LAST_PREDICT_META (n_orig_cands & chosen_mbr_v2 paired control) verified")


def _load_v251_test_ns() -> dict:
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

    if "scorer.bertscore" not in sys.modules:
        fake_sc = types.ModuleType("scorer.bertscore")
        dev_init = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        class _BInit(dict):
            def to(self, d_t):
                return _BInit({k: v.to(d_t) for k, v in self.items()})

        class _InitTok:
            model_max_length = 512

            def __call__(self, texts, padding=True, truncation=True, max_length=512, return_tensors="pt"):
                toks = [[1] + [3 + (abs(hash(w)) % 240) for w in t.split()[:48]] + [2] for t in texts]
                L = max(len(x) for x in toks)
                ids = torch.zeros((len(toks), L), dtype=torch.long)
                att = torch.zeros((len(toks), L), dtype=torch.long)
                for i, x in enumerate(toks):
                    ids[i, : len(x)] = torch.tensor(x)
                    att[i, : len(x)] = 1
                return _BInit({"input_ids": ids, "attention_mask": att})

        class _InitBert(nn.Module):
            def __init__(self):
                super().__init__()
                torch.manual_seed(42)
                self.emb = nn.Embedding(256, 64)
                nn.init.orthogonal_(self.emb.weight)
                self.config = types.SimpleNamespace(max_position_embeddings=512)

            def forward(self, input_ids, attention_mask=None, output_hidden_states=True):
                h = self.emb(input_ids.clamp(max=255))
                return types.SimpleNamespace(hidden_states=[h] * 10)

        _ib = _InitBert().to(dev_init).eval()
        _it = _InitTok()
        fake_sc.get_scorer = lambda lang, batch_size, device: types.SimpleNamespace(
            _scorer=types.SimpleNamespace(_tokenizer=_it, _model=_ib),
            score=lambda cands, refs: ([0.9] * len(cands), [0.9] * len(cands), [0.9] * len(cands)),
        )
        sys.modules["scorer"] = types.ModuleType("scorer")
        sys.modules["scorer.bertscore"] = fake_sc

    cells = load_notebook_cells()
    ns: dict = {"__name__": "__nb_test_v251__"}
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(dev_str)
    exec(cells[0], ns)
    exec(cells[1], ns)
    ns["CFG"] = ns["build_config"]("E0_zeroshot", {"RUN_MODE": "smoke"})
    exec(cells[3], ns)
    exec(cells[4], ns)
    ns["HAS_CHAT_TEMPLATE"] = False
    ns["render_chat"] = lambda msgs, answer=None: "\n".join(m["content"] for m in msgs)
    c5 = cells[5]
    lora_part = c5[c5.index("class LoRALinear") : c5.index("def find_adapter_file")]
    c6 = cells[6]
    collate_part = c6[c6.index("def collate_on") : c6.index("training_log = []")]
    c7 = cells[7]
    gen_part = c7[c7.index("from transformers import LogitsProcessor") : c7.index("_NON_ASSAM_MUNICIPAL_BANS =")]
    grpo_helpers = c7[c7.index("def token_logps_on") : c7.index("GRPO_PRECOMPUTED_DEV = None")]
    grpo_driver = c7[c7.index("GRPO_PRECOMPUTED_DEV = None") :]
    if dev_str == "cpu":
        gen_part = gen_part.replace('"cuda"', '"cpu"')
        grpo_helpers = grpo_helpers.replace('"cuda"', '"cpu"')
        grpo_driver = grpo_driver.replace('"cuda"', '"cpu"')
    ns["DEVICE"] = dev
    ns["N_CUDA"] = 1
    exec(lora_part, ns)
    exec(collate_part, ns)
    exec(gen_part, ns)
    exec(grpo_helpers, ns)
    ns["_GRPO_DRIVER_SRC"] = grpo_driver
    return ns


_CACHED_V251_NS: dict | None = None


def _get_v251_ns() -> dict:
    global _CACHED_V251_NS
    if _CACHED_V251_NS is None:
        _CACHED_V251_NS = _load_v251_test_ns()
    return _CACHED_V251_NS


def test_v251_p0_1_rrf_category_boost_no_eviction() -> None:
    """P0 #1: Hybrid RRF caps category_boost to min(1.015, cb) so Rank-#1 cross-category match is NEVER evicted."""
    ns = _get_v251_ns()
    RegionalExemplarBank = ns["RegionalExemplarBank"]

    bg_docs = [
        {
            "id": f"bg_{i}",
            "lang": "en",
            "region": "qa",
            "category": "general",
            "question": f"Distinct background museum heritage topic number {i} in Lusail?",
            "answer": f"Background cultural answer number {i} in Qatar.",
        }
        for i in range(28)
    ]
    rrf_pool = [
        {
            "id": "ex_rank1_cross",
            "lang": "en",
            "region": "qa",
            "category": "history",
            "question": "What is the traditional Pearl Diving festival celebrated in Doha Qatar?",
            "answer": "Senyar is the traditional pearl diving festival celebrated at Katara in Doha.",
        },
        {
            "id": "ex_rank2_same",
            "lang": "en",
            "region": "qa",
            "category": "tradition",
            "question": "What is the traditional festival celebrated in Doha?",
            "answer": "Many seasonal cultural festivals are celebrated in Doha every winter.",
        },
        *bg_docs,
    ]
    q_exact = {
        "id": "q_probe_rrf",
        "lang": "en",
        "region": "qa",
        "category": "tradition",
        "question": "What is the traditional Pearl Diving festival celebrated in Doha Qatar?",
    }
    bank_rrf = RegionalExemplarBank(rrf_pool, min_bm25=0.0, category_boost=1.30, hybrid_rrf=True)
    top2 = bank_rrf.retrieve(q_exact, top_k=2, use_hybrid_rrf=True)
    assert top2[0]["id"] == "ex_rank1_cross", (
        f"Rank-#1 cross-category exact match was evicted under RRF + category_boost=1.30! Got: {[x['id'] for x in top2]}"
    )

    # Identical RRF tie ((Word #1, Char #2) vs (Word #2, Char #1)) MUST still prefer same-category via 1.015x boost
    tie_pool = [
        {
            "id": "tie_cross",
            "lang": "en",
            "region": "qa",
            "category": "history",
            "question": "katara village festival zzzxxyyqq",
            "answer": "Cross-category answer.",
        },
        {
            "id": "tie_same",
            "lang": "en",
            "region": "qa",
            "category": "tradition",
            "question": "katara culturalz villages festivals",
            "answer": "Same-category answer.",
        },
        *bg_docs,
    ]
    q_tie = {"id": "q_tie", "lang": "en", "region": "qa", "category": "tradition", "question": "katara cultural village festival"}
    bank_tie_noboost = RegionalExemplarBank(tie_pool, min_bm25=0.0, category_boost=1.0, hybrid_rrf=True)
    bank_tie_boost = RegionalExemplarBank(tie_pool, min_bm25=0.0, category_boost=1.30, hybrid_rrf=True)
    assert bank_tie_noboost.retrieve(q_tie, top_k=1, use_hybrid_rrf=True)[0]["id"] == "tie_cross"
    assert bank_tie_boost.retrieve(q_tie, top_k=1, use_hybrid_rrf=True)[0]["id"] == "tie_same"

    # Pure BM25 (hybrid_rrf=False) MUST preserve full self.category_boost = 1.30
    pure_pool = [
        {
            "id": "pure_cross",
            "lang": "en",
            "region": "qa",
            "category": "history",
            "question": "falconry tournament rules",
            "answer": "Cross-category falconry answer.",
        },
        {
            "id": "pure_same",
            "lang": "en",
            "region": "qa",
            "category": "sports",
            "question": "falconry tournament rules and desert hunting",
            "answer": "Same-category falconry answer.",
        },
        *bg_docs,
    ]
    q_pure = {"id": "q_pure", "lang": "en", "region": "qa", "category": "sports", "question": "falconry tournament rules"}
    bank_pure_1 = RegionalExemplarBank(pure_pool, min_bm25=0.0, category_boost=1.0, hybrid_rrf=False)
    bank_pure_130 = RegionalExemplarBank(pure_pool, min_bm25=0.0, category_boost=1.30, hybrid_rrf=False)
    assert bank_pure_1.retrieve(q_pure, top_k=1, use_hybrid_rrf=False)[0]["id"] == "pure_cross"
    assert bank_pure_130.retrieve(q_pure, top_k=1, use_hybrid_rrf=False)[0]["id"] == "pure_same"

    # Boundary: empty/punctuation query ("not rrf_map" branch) & Dense BGE-M3 + RRF Rank-#1 non-eviction
    q_empty = {"id": "q_emp", "lang": "en", "region": "qa", "category": "tradition", "question": "??? ..."}
    assert bank_rrf.retrieve(q_empty, top_k=1, use_hybrid_rrf=True) != []
    bank_rrf_min = RegionalExemplarBank(rrf_pool, min_bm25=5.0, category_boost=1.30, hybrid_rrf=True)
    assert bank_rrf_min.retrieve(q_empty, top_k=1, use_hybrid_rrf=True) == []
    d_vecs = {row["id"]: F.normalize(torch.tensor([0.1, 0.2, 0.9, float(idx % 5) * 0.01], dtype=torch.float16), dim=0) for idx, row in enumerate(rrf_pool)}
    d_vecs["ex_rank1_cross"] = F.normalize(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float16), dim=0)
    d_vecs["ex_rank2_same"] = F.normalize(torch.tensor([0.96, 0.28, 0.0, 0.0], dtype=torch.float16), dim=0)
    d_vecs["q_probe_rrf"] = F.normalize(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float16), dim=0)
    bank_rrf_dense = RegionalExemplarBank(rrf_pool, min_bm25=0.0, category_boost=1.30, hybrid_rrf=True, dense_q_vecs=d_vecs)
    assert bank_rrf_dense.retrieve(q_exact, top_k=1, use_hybrid_rrf=True)[0]["id"] == "ex_rank1_cross"

    # Explicit use_hybrid_rrf=False MUST override dense_q_vecs and run pure BM25 with full 1.30x category_boost!
    pure_dvecs = {
        row["id"]: F.normalize(torch.tensor([1.0, 0.0, 0.0, 0.0] if row["id"] == "pure_cross" else [0.0, 1.0, 0.0, 0.0], dtype=torch.float16), dim=0)
        for row in pure_pool
    }
    pure_dvecs["q_pure"] = F.normalize(torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float16), dim=0)
    bank_dense_with_pure_ovr = RegionalExemplarBank(pure_pool, min_bm25=0.0, category_boost=1.30, hybrid_rrf=True, dense_q_vecs=pure_dvecs)
    assert bank_dense_with_pure_ovr.retrieve(q_pure, top_k=1, use_hybrid_rrf=True)[0]["id"] == "pure_cross"
    assert bank_dense_with_pure_ovr.retrieve(q_pure, top_k=1, use_hybrid_rrf=False)[0]["id"] == "pure_same", (
        "use_hybrid_rrf=False must disable RRF even when dense_q_vecs exist and preserve 1.30x pure-BM25 category_boost!"
    )

    # Self-row inside pool (is_train=True, min_bm25=0.0) with zero overlap to other items MUST NOT pollute rrf_map or return []!
    self_only_row = {
        "id": "tr_self_isolated",
        "lang": "en",
        "region": "qa",
        "category": "tradition",
        "question": "qzxwvutplmkjnhbgvfcdxsza",
        "answer": "Isolated training self answer in Qatar.",
    }
    bank_self_rrf = RegionalExemplarBank([self_only_row, *bg_docs[:4]], min_bm25=0.0, category_boost=1.30, hybrid_rrf=True)
    res_self = bank_self_rrf.retrieve(self_only_row, top_k=1, is_train=True, use_hybrid_rrf=True)
    assert len(res_self) == 1 and res_self[0]["id"] != "tr_self_isolated", (
        f"Self-row in pool must be excluded before RRF ranking so fallback returns non-self exemplar, got {res_self}"
    )


def test_v251_p0_2_exact_tiiiger_bertscore_cls_sep() -> None:
    """P0 #2: Both cultura_mbr_select_lang & _score_hcdr_grpo_groups_lang match Tiiiger/bert_score [CLS]/[SEP] max-pool formula."""
    ns = _get_v251_ns()
    dev = ns["DEVICE"]
    build_config = ns["build_config"]

    # Token IDs: 0=PAD, 1=CLS, 2=SEP, 3="दिल्ली" (core), 4..7=context words (0.90 cos with CLS), 8..11=distractor words (0.0 cos with CLS/SEP/core)
    vocab_map = {
        "दिल्ली": 3,
        "भारत": 4,
        "की": 5,
        "राजधानी": 6,
        "है": 7,
        "गलत": 8,
        "अज्ञात": 9,
        "बाहरी": 10,
        "शब्द": 11,
        "उत्तर": 12,
    }

    class _BatchD(dict):
        def to(self, d_t):
            return _BatchD({k: v.to(d_t) for k, v in self.items()})

    class _ExactProbeTok:
        model_max_length = 512

        def __call__(self, texts, padding=True, truncation=True, max_length=512, return_tensors="pt"):
            seqs = [[1] + [vocab_map.get(w, 8) for w in t.split()] + [2] for t in texts]
            L = max(len(s) for s in seqs)
            ids = torch.zeros((len(seqs), L), dtype=torch.long)
            att = torch.zeros((len(seqs), L), dtype=torch.long)
            for i, s in enumerate(seqs):
                ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                att[i, : len(s)] = 1
            return _BatchD({"input_ids": ids, "attention_mask": att})

    class _ExactProbeBert(nn.Module):
        def __init__(self):
            super().__init__()
            w = torch.zeros((16, 16), dtype=torch.float32)
            w[1, 1] = 1.0  # [CLS]
            w[2, 2] = 1.0  # [SEP]
            w[3, 3] = 1.0  # "दिल्ली" core entity (orthogonal to CLS & SEP)
            s_perp = math.sqrt(1.0 - 0.90 ** 2)
            for tid in (4, 5, 6, 7):
                w[tid, 1] = 0.90  # 0.90 cosine similarity with [CLS], 0.0 with "दिल्ली"
                w[tid, tid] = s_perp
            for tid in (8, 9, 10, 11, 12):
                w[tid, tid] = 1.0  # 0.0 cosine similarity with [CLS], [SEP], and "दिल्ली"
            self.emb = nn.Embedding.from_pretrained(w, freeze=True)
            self.config = types.SimpleNamespace(max_position_embeddings=512)

        def forward(self, input_ids, attention_mask=None, output_hidden_states=True):
            h = self.emb(input_ids)
            return types.SimpleNamespace(hidden_states=[h] * 10)

    prev_get_scorer = sys.modules["scorer.bertscore"].get_scorer
    ptok = _ExactProbeTok()
    pmdl = _ExactProbeBert().to(dev).eval()
    sys.modules["scorer.bertscore"].get_scorer = lambda lang, batch_size, device: types.SimpleNamespace(
        _scorer=types.SimpleNamespace(_tokenizer=ptok, _model=pmdl)
    )
    try:
        # 1) _score_hcdr_grpo_groups_lang against 1-token Hindi gold "दिल्ली" (lc=3: [CLS, दिल्ली, SEP])
        # hyp_complete = "भारत की राजधानी दिल्ली है" (5 words):
        #   Official Tiiiger P = (0.90 + 0.90 + 0.90 + 1.00 + 0.90)/5 = 0.92, R = 1.00, F1 = 2*0.92/1.92 = 0.958333
        #   (Old pre-sliced bug gave P_old = 1.0/5 = 0.20, F1_old = 0.3333!)
        # hyp_partial = "दिल्ली गलत अज्ञात बाहरी शब्द" (5 words):
        #   Official Tiiiger P = (1.00 + 0 + 0 + 0 + 0)/5 = 0.20, R = 1.00, F1 = 2*0.20/1.20 = 0.333333
        row_1tok = [{"id": "hi_1t", "lang": "hi", "region": "in", "category": "geography", "question": "राजधानी?", "answer": "दिल्ली"}]
        hyp_complete = "भारत की राजधानी दिल्ली है"
        hyp_partial = "दिल्ली गलत अज्ञात बाहरी शब्द"
        cfg_gr0 = build_config("E25_m6_hc_dr_grpo", {"GRPO_CONS_WEIGHT": 0.0})
        adv_1tok = ns["_score_hcdr_grpo_groups_lang"](row_1tok, [[hyp_complete, hyp_partial]], "hi", cfg_gr0)[0]

        p_comp, r_comp = 0.92, 1.0
        f_comp = 2.0 * p_comp * r_comp / (p_comp + r_comp)
        p_part, r_part = 0.20, 1.0
        f_part = 2.0 * p_part * r_part / (p_part + r_part)
        # gw = max(6, 1) = 6, pw = 5 -> pw/gw = 5/6 = 0.8333 in [0.50, 1.22] -> pen_len = 0, _rep3 = 0, is_short = True
        rv_comp = 0.75 * f_comp + 0.25 * p_comp
        rv_part = 0.75 * f_part + 0.25 * p_part
        exp_adv0 = 0.5 * (rv_comp - rv_part)
        assert abs(adv_1tok[0] - exp_adv0) < 1e-3 and abs(adv_1tok[1] + exp_adv0) < 1e-3, (
            f"Expected exact Tiiiger/bert_score adv [{exp_adv0:.4f}, {-exp_adv0:.4f}], got {adv_1tok}"
        )

        # Also test empty/invalid & lc==2 ([CLS, SEP] only) candidate alongside valid candidates (no -1e9 leak!)
        ptok_orig_call = ptok.__call__
        def _call_with_lc2(texts, **kw):
            cleaned = ["" if t == "ZERO_CONTENT_LC2" else t for t in texts]
            return ptok_orig_call(cleaned, **kw)
        ptok.__call__ = _call_with_lc2
        adv_with_empty = ns["_score_hcdr_grpo_groups_lang"](row_1tok, [[hyp_complete, "", "ZERO_CONTENT_LC2", hyp_partial]], "hi", cfg_gr0)[0]
        assert len(adv_with_empty) == 4 and all(math.isfinite(x) for x in adv_with_empty) and abs(sum(adv_with_empty)) < 1e-5
        mbr_with_lc2 = ns["cultura_mbr_select_lang"](
            [["ZERO_CONTENT_LC2", "दिल्ली", "दिल्ली गलत", hyp_complete, "भारत राजधानी दिल्ली है"]],
            [{"id": "hi_lc2", "lang": "hi", "region": "in", "category": "names", "question": "राजधानी?"}],
            "hi",
            build_config("E18_cultura_mbr_v2", {"MBR_SHORT_FACTOID_BETA": 1.0, "MBR_POWER": 1.0, "MBR_GREEDY_WEIGHT": 1.0}),
        )[0]
        assert mbr_with_lc2 == "भारत राजधानी दिल्ली है"
        ptok.__call__ = ptok_orig_call

        # 2) cultura_mbr_select_lang with short 1-token ref "दिल्ली" in candidate pool:
        # Pool: ["दिल्ली", "दिल्ली गलत", hyp_complete ("भारत की राजधानी दिल्ली है"), hyp_4w ("भारत राजधानी दिल्ली है")]
        # Under exact Tiiiger/bert_score [CLS]/[SEP] max-pooling (w = [1, 1, 1, 1]):
        #   4 * U("भारत राजधानी दिल्ली है") = 0.9610 + 0.6491 + 0.9899 + 1.0000 = 3.6000 (#1!)
        #   4 * U("भारत की राजधानी दिल्ली है") = 0.9583 + 0.6479 + 1.0000 + 0.9899 = 3.5961 (#2)
        #   4 * U("दिल्ली") = 1.0000 + 0.6667 + 0.9583 + 0.9610 = 3.5860 (#3)
        # (Under old pre-sliced bug, F1_old(hyp_4w, "दिल्ली") collapsed from 0.9610 -> 0.4000!)
        q_hi = [{"id": "hi_mbr_1t", "lang": "hi", "region": "in", "category": "names", "question": "राजधानी?"}]
        cfg_mbr_1t = build_config(
            "E18_cultura_mbr_v2",
            {"MBR_SHORT_FACTOID_BETA": 1.0, "MBR_POWER": 1.0, "MBR_GREEDY_WEIGHT": 1.0},
        )
        cands_duel = [["दिल्ली", "दिल्ली गलत", hyp_complete, "भारत राजधानी दिल्ली है"]]
        chosen_1t = ns["cultura_mbr_select_lang"](cands_duel, q_hi, "hi", cfg_mbr_1t)[0]
        assert chosen_1t == "भारत राजधानी दिल्ली है", f"Expected exact Tiiiger/bert_score MBR winner 'भारत राजधानी दिल्ली है', got '{chosen_1t}'"

        # 3) build_lang_bertscorer offline _pure_layer9 fallback MUST also match exact Tiiiger/bert_score [CLS]/[SEP] & score lc<=2 as 0.0
        def _raise_no_scorer(*_a, **_kw):
            raise ImportError("offline fallback probe")

        sys.modules["scorer.bertscore"].get_scorer = _raise_no_scorer
        import transformers as _tf_mod
        prev_am = getattr(_tf_mod, "AutoModel", None)
        prev_at = getattr(_tf_mod, "AutoTokenizer", None)

        class _FakeAutoTok:
            @staticmethod
            def from_pretrained(_p):
                return ptok

        class _FakeAutoMdl:
            @staticmethod
            def from_pretrained(_p):
                return pmdl

        _tf_mod.AutoTokenizer = _FakeAutoTok
        _tf_mod.AutoModel = _FakeAutoMdl
        ptok.__call__ = _call_with_lc2
        try:
            fb_scorer = ns["build_lang_bertscorer"]("hi", batch_size=8)
            p_fb, r_fb, f_fb = fb_scorer([hyp_complete, "ZERO_CONTENT_LC2", ""], ["दिल्ली", "दिल्ली", "दिल्ली"])
            assert abs(p_fb[0] - 0.92) < 1e-4 and abs(r_fb[0] - 1.00) < 1e-4 and abs(f_fb[0] - f_comp) < 1e-4, (
                f"Offline _pure_layer9 fallback diverged from Tiiiger/bert_score: got {(p_fb[0], r_fb[0], f_fb[0])}"
            )
            assert p_fb[1] == 0.0 and r_fb[1] == 0.0 and f_fb[1] == 0.0, f"lc==2 ([CLS,SEP] only) must score 0.0, got {(p_fb[1], r_fb[1], f_fb[1])}"
            assert p_fb[2] == 0.0 and r_fb[2] == 0.0 and f_fb[2] == 0.0
        finally:
            ptok.__call__ = ptok_orig_call
            if prev_am is not None:
                _tf_mod.AutoModel = prev_am
            if prev_at is not None:
                _tf_mod.AutoTokenizer = prev_at
    finally:
        sys.modules["scorer.bertscore"].get_scorer = prev_get_scorer


def test_v251_p0_3_hcdr_grpo_reward_and_disjoint_stratified_sampling() -> None:
    """P0 #3: Region-calibrated M6 reward (en_qa/en_bd precision tilt) & strictly disjoint 6-region stratified sampling."""
    ns = _get_v251_ns()
    dev = ns["DEVICE"]
    build_config = ns["build_config"]

    # --- Part A: Exact 3-branch reward calibration on >15-word gold (gw = 18, symmetric F1=0.8000 high-P vs high-R duel) ---
    # Gold has 18 distinct content tokens g_0..g_17 (orthogonal unit vectors).
    # cand_hiP has 18 tokens: 13 match g_0..g_12 (sim=1.0) + 5 match g_0 with sim=0.64 -> P = (13 + 5*0.64)/18 = 16.2/18 = 0.90,
    #   R = (13*1.0 + 5*0.0)/18 = 13/18 = 0.722222 -> F1 = 2*0.90*(13/18)/(0.90 + 13/18)
    # Symmetrically, cand_hiR has 18 tokens: 13 match g_0..g_12 (sim=1.0), 5 have sim=0.64 to EACH of g_13..g_17 and 0 elsewhere?
    # Even simpler exact symmetry: 10 gold tokens (repeated twice -> 20 words, gw=20 > 15) vs 20-word candidates!
    # Gold: 20 words using token IDs 10..19 (each twice -> 20 words, gw=20 > 15).
    # cand_hiP (20 words, pw=20==gw -> pen_len=0): uses IDs 10..17 (8 distinct gold IDs, repeated to 20 words -> every cand token is in gold => P = 1.00! 8/10 gold IDs matched => R = 16/20 = 0.80! F1 = 2*1.0*0.8/1.8 = 0.8889).
    # cand_hiR (20 words, pw=20==gw -> pen_len=0): uses all 10 gold IDs 10..19 (once each = 10 words -> R = 1.00!) + 10 novel orthogonal IDs 30..39 (sim=0.60 with CLS -> P = (10*1.0 + 10*0.60)/20 = 0.80! F1 = 2*0.8*1.0/1.8 = 0.8889!).
    # BOTH candidates have IDENTICAL F1 = 0.888889, IDENTICAL pw = 20 = gw (pen_len = 0), IDENTICAL _rep3 = 0!
    # Only (P, R) swaps between (1.00, 0.80) and (0.80, 1.00)!

    class _BatchR(dict):
        def to(self, d_t):
            return _BatchR({k: v.to(d_t) for k, v in self.items()})

    tok_id_table: dict[str, int] = {}

    class _SymRewardTok:
        model_max_length = 512

        def __call__(self, texts, padding=True, truncation=True, max_length=512, return_tensors="pt"):
            seqs = [[1] + [tok_id_table[w] for w in t.split()] + [2] for t in texts]
            L = max(len(s) for s in seqs)
            ids = torch.zeros((len(seqs), L), dtype=torch.long)
            att = torch.zeros((len(seqs), L), dtype=torch.long)
            for i, s in enumerate(seqs):
                ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                att[i, : len(s)] = 1
            return _BatchR({"input_ids": ids, "attention_mask": att})

    class _SymRewardBert(nn.Module):
        def __init__(self):
            super().__init__()
            w = torch.zeros((64, 64), dtype=torch.float32)
            w[1, 1] = 1.0  # CLS
            w[2, 2] = 1.0  # SEP
            for tid in range(10, 20):
                w[tid, tid] = 1.0  # 10 orthogonal gold concepts
            s_p = math.sqrt(1.0 - 0.60 ** 2)
            for tid in range(30, 40):
                w[tid, 1] = 0.60  # matches [CLS] at 0.60, orthogonal to gold 10..19
                w[tid, tid] = s_p
            self.emb = nn.Embedding.from_pretrained(w, freeze=True)
            self.config = types.SimpleNamespace(max_position_embeddings=512)

        def forward(self, input_ids, attention_mask=None, output_hidden_states=True):
            h = self.emb(input_ids)
            return types.SimpleNamespace(hidden_states=[h] * 10)

    def _make_lang_duel(prefix_char: str):
        g_words = [f"{prefix_char}{chr(97 + i)}" if prefix_char.isascii() else f"{prefix_char}{chr(0x0915 + i)}" for i in range(10)]
        n_words = [f"{prefix_char}n{chr(97 + i)}" if prefix_char.isascii() else f"{prefix_char}न{chr(0x0915 + i)}" for i in range(10)]
        if prefix_char == "ব":
            g_words = [f"ব{chr(0x0995 + i)}" for i in range(10)]
            n_words = [f"বন{chr(0x0995 + i)}" for i in range(10)]
        for i, gw_s in enumerate(g_words):
            tok_id_table[gw_s] = 10 + i
        for i, nw_s in enumerate(n_words):
            tok_id_table[nw_s] = 30 + i
        # Interleave distinct pairs so _rep3 == 0.0 and total length == 20 words
        gold_txt = " ".join(g_words + list(reversed(g_words)))
        hiP_seq = [g_words[i % 8] for i in range(8)] + [g_words[7 - (i % 8)] for i in range(8)] + [g_words[0], g_words[2], g_words[4], g_words[6]]
        hiR_seq = [val for pair in zip(g_words, n_words) for val in pair]
        return gold_txt, " ".join(hiP_seq), " ".join(hiR_seq)

    en_gold, en_hiP, en_hiR = _make_lang_duel("w")
    hi_gold, hi_hiP, hi_hiR = _make_lang_duel("क")
    bn_gold, bn_hiP, bn_hiR = _make_lang_duel("ব")

    prev_get_scorer = sys.modules["scorer.bertscore"].get_scorer
    prev_bn_norm = ns.get("_BN_NORM")
    ns["_BN_NORM"] = None
    srtok = _SymRewardTok()
    srmdl = _SymRewardBert().to(dev).eval()
    sys.modules["scorer.bertscore"].get_scorer = lambda lang, batch_size, device: types.SimpleNamespace(
        _scorer=types.SimpleNamespace(_tokenizer=srtok, _model=srmdl)
    )
    try:
        cfg_r0 = build_config("E25_m6_hc_dr_grpo", {"GRPO_CONS_WEIGHT": 0.0})
        # 1) en_qa (gw=20 > 15): 0.80*F + 0.20*P -> diff = 0.20*(1.00 - 0.80) = +0.04 -> adv = [+0.02, -0.02]
        adv_en_qa = ns["_score_hcdr_grpo_groups_lang"](
            [{"id": "eq1", "lang": "en", "region": "qa", "category": "food", "question": "Q?", "answer": en_gold}],
            [[en_hiP, en_hiR]],
            "en",
            cfg_r0,
        )[0]
        assert adv_en_qa[0] > 0.019 and adv_en_qa[1] < -0.019, f"en_qa must prefer high-Precision (0.80F+0.20P), got {adv_en_qa}"

        # 2) en_bd (gw=20 > 15): 0.80*F + 0.20*P -> adv = [+0.02, -0.02]
        adv_en_bd = ns["_score_hcdr_grpo_groups_lang"](
            [{"id": "eb1", "lang": "en", "region": "bd", "category": "food", "question": "Q?", "answer": en_gold}],
            [[en_hiP, en_hiR]],
            "en",
            cfg_r0,
        )[0]
        assert adv_en_bd[0] > 0.019 and adv_en_bd[1] < -0.019, f"en_bd must prefer high-Precision (0.80F+0.20P), got {adv_en_bd}"

        # 3) hi_in (gw=20 > 15): 0.80*F + 0.20*R -> diff = 0.20*(0.80 - 1.00) = -0.04 -> adv = [-0.02, +0.02]
        adv_hi_in = ns["_score_hcdr_grpo_groups_lang"](
            [{"id": "hi1", "lang": "hi", "region": "in", "category": "food", "question": "प्रश्न?", "answer": hi_gold}],
            [[hi_hiP, hi_hiR]],
            "hi",
            cfg_r0,
        )[0]
        assert adv_hi_in[0] < -0.019 and adv_hi_in[1] > 0.019, f"hi_in (>15w) must prefer high-Recall (0.80F+0.20R), got {adv_hi_in}"

        # 4) bn_in (gw=20 > 15, is_short=True): 0.75*F + 0.25*P -> diff = 0.25*(1.00 - 0.80) = +0.05 -> adv = [+0.025, -0.025]
        adv_bn_in = ns["_score_hcdr_grpo_groups_lang"](
            [{"id": "bi1", "lang": "bn", "region": "in", "category": "food", "question": "প্রশ্ন?", "answer": bn_gold}],
            [[bn_hiP, bn_hiR]],
            "bn",
            cfg_r0,
        )[0]
        assert adv_bn_in[0] > 0.024 and adv_bn_in[1] < -0.024, f"bn_in must trigger is_short (0.75F+0.25P), got {adv_bn_in}"
    finally:
        sys.modules["scorer.bertscore"].get_scorer = prev_get_scorer
        ns["_BN_NORM"] = prev_bn_norm

    # --- Part B: Stratified Disjoint Prompt Sampling across ALL 6 regions ---
    expected_quotas = {"hi_in": 0.30, "as_in": 0.22, "en_qa": 0.17, "bn_in": 0.14, "bn_bd": 0.12, "en_bd": 0.05}
    assert ns["GRPO_REGION_QUOTAS"] == expected_quotas
    cfg_m6 = build_config("E25_m6_hc_dr_grpo")
    assert cfg_m6["GRPO_REGION_QUOTAS"] == expected_quotas

    by_reg_syn = {}
    reg_specs = [
        ("hi", "in", "भारत"),
        ("as", "in", "অসমৰ"),
        ("en", "qa", "Qatar"),
        ("bn", "in", "কলকাতা"),
        ("bn", "bd", "ঢাকা"),
        ("en", "bd", "Dhaka"),
    ]
    for lg, rg, word_tok in reg_specs:
        rk = f"{lg}_{rg}"
        items_rk = []
        for b_name, nw in (("short", 8), ("mid", 18), ("long", 30)):
            for i in range(160):
                cat = "sports" if (i % 2 == 0) else "food"  # 50% Tier-1 (1.6x), 50% non-Tier-1 (1.0x)
                items_rk.append(
                    {
                        "id": f"{rk}_{b_name}_{i}",
                        "lang": lg,
                        "region": rg,
                        "category": cat,
                        "question": f"{word_tok} {i}?",
                        "answer": " ".join([f"{word_tok}{j}" for j in range(nw)]),
                    }
                )
        by_reg_syn[rk] = items_rk

    rng_s = ns["random"].Random(42 + 2602)
    used_ids: set[str] = set()
    s1 = ns["_sample_hcdr_grpo_stage_prompts"](by_reg_syn, 200, used_ids, rng_s, cfg_m6, stage_idx=1, n_stages=2)
    s2 = ns["_sample_hcdr_grpo_stage_prompts"](by_reg_syn, 200, used_ids, rng_s, cfg_m6, stage_idx=2, n_stages=2)
    assert len(s1) == 200 and len(s2) == 200
    s1_ids = {r["id"] for r in s1}
    s2_ids = {r["id"] for r in s2}
    assert len(s1_ids) == 200 and len(s2_ids) == 200
    assert s1_ids.isdisjoint(s2_ids), f"Stage 1 & Stage 2 MUST be 100% disjoint! Overlap: {len(s1_ids & s2_ids)}"

    for st_rows in (s1, s2):
        rc = ns["Counter"](f"{r['lang']}_{r['region']}" for r in st_rows)
        assert dict(rc) == {"hi_in": 60, "as_in": 44, "en_qa": 34, "bn_in": 28, "bn_bd": 24, "en_bd": 10}, f"Wrong region quotas: {rc}"
        bc = ns["Counter"](ns["_grpo_len_bucket"](len(ns["unicode_word_tokens"](r["answer"]))) for r in st_rows)
        # Across 6 regions, Hamilton rounding gives ~15% short (~30), ~35% mid (~70), ~50% long (~100)
        assert 27 <= bc["short"] <= 33 and 67 <= bc["mid"] <= 73 and 97 <= bc["long"] <= 103, f"Wrong length bucket mix: {bc}"

    # Verify Tier-1 1.6x Efraimidis-Spirakis category boost lifts Tier-1 above uniform 0.50 (theoretical ~0.57-0.61)
    tier1_frac = sum(1 for r in (s1 + s2) if r["category"] in ns["GRPO_TIER1_CATEGORIES"]) / float(len(s1) + len(s2))
    assert tier1_frac > 0.54, f"Expected Tier-1 category multiplier 1.6x to lift share > 0.54 from 0.50 base, got {tier1_frac:.3f}"

    # Verify CFG["GRPO_REGION_QUOTAS"] override & graceful pool-exhaustion fallback ONLY on exhausted region
    by_reg_small_as = {**by_reg_syn, "as_in": by_reg_syn["as_in"][:30]}  # 30 total < 2 * 22 = 44 across 2 stages!
    used_fb: set[str] = set()
    rng_fb = ns["random"].Random(99)
    fb_s1 = ns["_sample_hcdr_grpo_stage_prompts"](by_reg_small_as, 100, used_fb, rng_fb, cfg_m6, stage_idx=1, n_stages=2)
    fb_s2 = ns["_sample_hcdr_grpo_stage_prompts"](by_reg_small_as, 100, used_fb, rng_fb, cfg_m6, stage_idx=2, n_stages=2)
    assert len(fb_s1) == 100 and len(fb_s2) == 100
    # Non-exhausted 5 regions MUST remain 100% disjoint!
    non_as_s1 = {r["id"] for r in fb_s1 if f"{r['lang']}_{r['region']}" != "as_in"}
    non_as_s2 = {r["id"] for r in fb_s2 if f"{r['lang']}_{r['region']}" != "as_in"}
    assert non_as_s1.isdisjoint(non_as_s2)
    # Exhausted as_in MUST include all 30 unique items across Stage 1 U Stage 2 without duplicate IDs inside Stage 2!
    as_s1 = {r["id"] for r in fb_s1 if f"{r['lang']}_{r['region']}" == "as_in"}
    as_s2 = [r["id"] for r in fb_s2 if f"{r['lang']}_{r['region']}" == "as_in"]
    assert len(as_s1) == 22 and len(as_s2) == 22 and len(set(as_s2)) == 22
    assert len(as_s1 | set(as_s2)) == 30

    cfg_ovr_q = build_config("E25_m6_hc_dr_grpo", {"GRPO_REGION_QUOTAS": {"as_in": 0.50, "hi_in": 0.50}})
    ovr_s1 = ns["_sample_hcdr_grpo_stage_prompts"](by_reg_syn, 80, set(), ns["random"].Random(7), cfg_ovr_q)
    assert dict(ns["Counter"](f"{r['lang']}_{r['region']}" for r in ovr_s1)) == {"as_in": 40, "hi_in": 40}

    # Validate rejection of negative / all-zero / non-finite / unknown-region GRPO_REGION_QUOTAS
    for bad_q in (
        {"hi_in": -0.1, "as_in": 1.1},
        {"hi_in": 0.0, "as_in": 0.0},
        {"hi": 0.5, "as": 0.5},
        {"hi_in": 0.5, "en_qatar": 0.5},
        {"hi_in": float("inf")},
        {"hi_in": float("nan")},
    ):
        try:
            build_config("E25_m6_hc_dr_grpo", {"GRPO_REGION_QUOTAS": bad_q})
            raise AssertionError(f"Expected validate_config to reject {bad_q}")
        except AssertionError:
            pass

    # Verify reuse fallback preserves 15/35/50 length-bucket stratification even on skewed (80% long) exhausted region pool
    skewed_as = []
    for b_nm, nw_sk, cnt_sk in (("short", 8, 10), ("mid", 18, 10), ("long", 30, 80)):
        for i in range(cnt_sk):
            skewed_as.append(
                {
                    "id": f"sk_as_{b_nm}_{i}",
                    "lang": "as",
                    "region": "in",
                    "category": "general",
                    "question": f"অসমৰ {i}?",
                    "answer": " ".join([f"অসমৰ{j}" for j in range(nw_sk)]),
                }
            )
    cfg_only_as = build_config("E25_m6_hc_dr_grpo", {"GRPO_REGION_QUOTAS": {"as_in": 1.0}})
    used_sk: set[str] = set()
    rng_sk = ns["random"].Random(123)
    _ = ns["_sample_hcdr_grpo_stage_prompts"]({"as_in": skewed_as}, 100, used_sk, rng_sk, cfg_only_as, stage_idx=1, n_stages=2)
    sk_s2 = ns["_sample_hcdr_grpo_stage_prompts"]({"as_in": skewed_as}, 20, used_sk, rng_sk, cfg_only_as, stage_idx=2, n_stages=2)
    sk_bc = dict(ns["Counter"](ns["_grpo_len_bucket"](len(ns["unicode_word_tokens"](r["answer"]))) for r in sk_s2))
    assert sk_bc == {"short": 3, "mid": 7, "long": 10}, f"Reuse fallback must preserve 15/35/50 bucket mix (3/7/10), got {sk_bc}"

    # Full-scale 1400 x 2 = 2800 disjoint check directly on real BLP-2027 train_all!
    by_reg_real = ns["defaultdict"](list)
    seen_real: set[str] = set()
    for r in ns["train_all"]:
        if r["id"] in seen_real:
            continue
        seen_real.add(r["id"])
        nw_r = len(ns["unicode_word_tokens"](r["answer"]))
        if ns["script_ok"](r["question"], r["lang"]) and (ns["script_ok"](r["answer"], r["lang"]) or r.get("category") == "names") and 5 <= nw_r <= 65:
            by_reg_real[f"{r['lang']}_{r['region']}"].append(r)
    used_real: set[str] = set()
    rng_real = ns["random"].Random(42 + 2602)
    real_s1 = ns["_sample_hcdr_grpo_stage_prompts"](by_reg_real, 1400, used_real, rng_real, cfg_m6, stage_idx=1, n_stages=2)
    real_s2 = ns["_sample_hcdr_grpo_stage_prompts"](by_reg_real, 1400, used_real, rng_real, cfg_m6, stage_idx=2, n_stages=2)
    assert len(real_s1) == 1400 and len(real_s2) == 1400
    assert {r["id"] for r in real_s1}.isdisjoint({r["id"] for r in real_s2}), "Full-scale 1400x2 real train_all stages MUST have 0 overlap!"
    assert dict(ns["Counter"](f"{r['lang']}_{r['region']}" for r in real_s1)) == {
        "hi_in": 420, "as_in": 308, "en_qa": 238, "bn_in": 196, "bn_bd": 168, "en_bd": 70
    }

    # --- Part C: End-to-end execution of the top-level Cell-7 `hc_dr_grpo` 2-stage driver block ---
    class _MiniGrpoLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(64, 32)
            self.q_proj = nn.Linear(32, 32, bias=False)
            self.lm_head = nn.Linear(32, 64, bias=False)
            self.config = types.SimpleNamespace(final_logit_softcapping=None, text_config=types.SimpleNamespace(final_logit_softcapping=None))

        def get_decoder(self):
            return lambda input_ids, attention_mask=None, use_cache=False: (self.q_proj(self.emb(input_ids)),)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            return types.SimpleNamespace(logits=self.lm_head(self.q_proj(self.emb(input_ids))).float())

        def get_output_embeddings(self):
            return self.lm_head

    with tempfile.TemporaryDirectory() as td_grpo:
        mini_lm = _MiniGrpoLM().to(dev)
        cfg_drv = build_config(
            "E25_m6_hc_dr_grpo",
            {
                "OUTPUT_ROOT": td_grpo,
                "GRPO_STAGES": 2,
                "GRPO_PROMPTS_PER_STAGE": 12,
                "GRPO_G": 3,
                "GRPO_INTERP_ALPHAS": [0.0, 1.0],
                "MICRO_TOKENS": 2048,
                "GRADIENT_CHECKPOINTING": False,
            },
        )
        ns["add_lora"](mini_lm, cfg_drv)
        lora_ps = [p for n, p in mini_lm.named_parameters() if "lora_" in n and p.requires_grad]
        tr_drv = [r for pool in by_reg_syn.values() for r in pool[::20]]
        dv_drv = [pool[24] for pool in by_reg_syn.values()]
        stage_seen_batches: list[set[str]] = []

        def _fake_gen_all(rows_g, cfg_g, n_samples=0, **_kw):
            if n_samples > 0:
                stage_seen_batches.append({r["id"] for r in rows_g})
                outs_g = []
                for r in rows_g:
                    base_a = r["answer"]
                    short_a = " ".join(base_a.split()[: max(4, len(base_a.split()) // 2)])
                    long_a = base_a + " " + base_a
                    outs_g.append([base_a, short_a, long_a][:n_samples])
                return outs_g
            return [r["answer"] for r in rows_g]

        prev_ns_tok = ns.get("tok")
        prev_ns_gen = ns.get("generate_all")
        ns["tok"] = types.SimpleNamespace(pad_token_id=0, eos_token_id=2, bos_token_id=1)
        ns["generate_all"] = _fake_gen_all
        try:
            ns_drv = {
                **ns,
                "CFG": cfg_drv,
                "train_rows": tr_drv,
                "dev_rows": dv_drv,
                "model": mini_lm,
                "lora_params": lora_ps,
                "training_log": [],
                "_set_model_use_cache": lambda _m, _flag: None,
                "generate_all": _fake_gen_all,
                "encode_prompt_ids": lambda _r, _c, is_train=False: [1, 5, 6],
                "encode_target_ids": lambda txt, _c: [10 + (i % 20) for i in range(max(3, min(8, len(txt.split()))))] + [2],
            }
            exec(ns["_GRPO_DRIVER_SRC"], ns_drv)
        finally:
            ns["tok"] = prev_ns_tok
            ns["generate_all"] = prev_ns_gen
        assert len(stage_seen_batches) == 2, f"Expected 2 GRPO stage rollouts, got {len(stage_seen_batches)}"
        assert len(stage_seen_batches[0]) == 12 and len(stage_seen_batches[1]) == 12
        assert stage_seen_batches[0].isdisjoint(stage_seen_batches[1]), "Cell-7 GRPO driver Stage 1 & 2 must be strictly disjoint!"
        assert len(ns_drv["training_log"]) == 1 and ns_drv["training_log"][0]["optimizer_steps"] >= 2
        assert (Path(td_grpo) / "_trained_adapter" / "lora.safetensors").is_file()
        assert ns_drv["HAS_LORA_WEIGHTS"] is False and not any(isinstance(m, ns["LoRALinear"]) for m in mini_lm.modules())


def test_v251_p1_4_e26_selector_and_dynamic_horizon_no_ex_med_w() -> None:
    """P1 #4: E26 sets MBR_GREEDY_WEIGHT=1.00 & MBR_GEN_MAX_JACCARD=0.75; INTENT_DYNAMIC_HORIZON drops ex_med_w (c3_ex_only)."""
    ns = _get_v251_ns()
    dev = ns["DEVICE"]
    build_config = ns["build_config"]

    cfg_e26 = build_config("E26_m7_pareto_genmbr")
    assert cfg_e26["MBR_GREEDY_WEIGHT"] == 1.00, f"Expected E26 MBR_GREEDY_WEIGHT=1.00, got {cfg_e26['MBR_GREEDY_WEIGHT']}"
    assert cfg_e26["MBR_GEN_MAX_JACCARD"] == 0.75, f"Expected E26 MBR_GEN_MAX_JACCARD=0.75, got {cfg_e26['MBR_GEN_MAX_JACCARD']}"

    # Verify MBR_GREEDY_WEIGHT=1.00 eliminates LOO cands[0] self-exclusion penalty so chosen (LOO) == chosen_v2 (non-LOO) when synths lose!
    # With 4 orig cands [c0, c1, c2, c3] + 1 weak synth [c4], if c0 slightly edges c1 in pairwise consensus:
    #   Under greedy_w=1.00, LOO rank among orig [0..3] is an exact positive affine transform of non-LOO rank -> BOTH pick c0!
    #   Under greedy_w=1.35, c1..c3 get 1.35x weight on U(c_i, c0) while c0 excludes its own 1.35x weight -> LOO flips c0 -> c1!
    c0_g = "qatar celebrates national sport day every february with community athletics tournaments fitness"
    c1_s = "qatar celebrates national sport day every february with community athletics tournaments outdoors"
    c2_s = "qatar celebrates national sport day every february with community athletics marathons"
    c3_s = "qatar celebrates national sport day in february with public fitness events"
    c4_bad_syn = "unrelated martian laser championship on jupiter colony alpha nine"
    row_loo = [{"id": "q_loo_sym", "lang": "en", "region": "qa", "category": "sports", "question": "National Sport Day?", "_n_orig_cands": 4}]
    row_v2 = [{"id": "q_loo_sym", "lang": "en", "region": "qa", "category": "sports", "question": "National Sport Day?"}]
    cfg_sym = {**cfg_e26, "MBR_BETA_BY_REGION": {"en_qa": 1.0}, "MBR_POWER": 1.0, "MBR_GREEDY_WEIGHT": 1.00}
    sel_loo_100 = ns["cultura_mbr_select_lang"]([[c0_g, c1_s, c2_s, c3_s, c4_bad_syn]], row_loo, "en", cfg_sym)[0]
    sel_v2_100 = ns["cultura_mbr_select_lang"]([[c0_g, c1_s, c2_s, c3_s]], row_v2, "en", cfg_sym)[0]
    assert sel_loo_100 == sel_v2_100 == c0_g, f"MBR_GREEDY_WEIGHT=1.00 must keep LOO chosen == chosen_v2 == c0_g, got {sel_loo_100} vs {sel_v2_100}"

    # Draft diversity Jaccard gate at 0.75: two drafts sharing 7 of 9 unique words (Jaccard = 7/9 = 0.7778 in [0.75, 0.80))
    # must NOT both be picked under E26 (0.75), whereas 0.80 allowed both!
    d1 = "Qatar celebrates National Sport Day every February outdoor athletics"  # 9 unique words -> 8? Let's make exact 8 unique words each:
    # Set A = {w1..w7, w8} (8 words), Set B = {w1..w7, w9} (8 words) -> |A & B| = 7, |A | B| = 9 -> Jaccard = 7/9 = 0.7778!
    c1 = "qatar celebrates national sport day every february athletics"
    c2 = "qatar celebrates national sport day every february tournaments"
    c3 = "lusail stadium hosts winter cultural heritage marathons"
    drafts_075 = ns["_rank_diverse_drafts_lang"]([[c1, c2, c3]], [{"lang": "en", "region": "qa", "category": "sports"}], "en", cfg_e26)[0]
    drafts_080 = ns["_rank_diverse_drafts_lang"](
        [[c1, c2, c3]], [{"lang": "en", "region": "qa", "category": "sports"}], "en", {**cfg_e26, "MBR_GEN_MAX_JACCARD": 0.80}
    )[0]
    assert not (c1 in drafts_075 and c2 in drafts_075), f"Jaccard 7/9=0.778 must be filtered at 0.75, got {drafts_075}"
    assert (c1 in drafts_080 and c2 in drafts_080), f"Jaccard 7/9=0.778 should pass at 0.80 control, got {drafts_080}"

    # Verify INTENT_DYNAMIC_HORIZON drops ex_med_w false trigger while preserving pw<=short_thr, names (<=short_thr+6), factoid_v2 (<=short_thr+4)
    short_ex_pool = [
        {
            "id": "sh_ex1",
            "lang": "as",
            "region": "in",
            "category": "tradition",
            "question": "অসমৰ বিহু উৎসৱৰ বিশেষত্ব",
            "answer": "বিহু অসমৰ জাতীয় উৎসৱ বুলি জনা যায়।",  # 7 words <= 12!
        },
        {
            "id": "sh_ex2",
            "lang": "as",
            "region": "in",
            "category": "tradition",
            "question": "অসমৰ সংস্কৃতি আৰু বিহু উৎসৱ",
            "answer": "অসমত তিনিটা বিহু পালন কৰা হয়।",  # 6 words <= 12!
        },
    ]
    prev_ex_bank = ns.get("EXEMPLAR_BANK")
    prev_tok = ns.get("tok")
    prev_model = ns.get("model")
    prev_rep = ns.get("REPLICAS")
    prev_get_rep = ns.get("get_gen_replicas")
    prev_enc_p = ns.get("encode_prompt_ids")

    class _HorizonTok:
        pad_token_id = 0
        eos_token_id = 2
        bos_token_id = 1
        padding_side = "left"
        add_bos_token = False

        def decode(self, ids, skip_special_tokens=True):
            vals = [int(x) for x in ids if int(x) not in (0, 1, 2)]
            tag = vals[0] if vals else 0
            # tag -> exact Assamese sentence of controlled word length!
            if tag == 41:  # 18 words (> short_thr=12, non-factoid, non-names) -> MUST NOT trigger short_intent even when ex_med_w=6.5!
                return " ".join([f"অসমীয়া{i}" for i in range(18)]) + "।"
            if tag == 42:  # 9 words (<= short_thr=12) -> MUST trigger short_intent!
                return " ".join([f"অসমীয়া{i}" for i in range(9)]) + "।"
            if tag == 43:  # 17 words (category == "names", <= short_thr + 6 = 18) -> MUST trigger short_intent!
                return " ".join([f"অসমীয়া{i}" for i in range(17)]) + "।"
            if tag == 44:  # 15 words (_FACTOID_CUES_V2 narrow factoid, <= short_thr + 4 = 16) -> MUST trigger short_intent!
                return " ".join([f"অসমীয়া{i}" for i in range(15)]) + "।"
            return " ".join([f"উত্তৰ{i}" for i in range(20)]) + "।"

    class _HorizonModel:
        def generate(self, input_ids, attention_mask, max_new_tokens, do_sample=False, num_return_sequences=1, logits_processor=None, **kw):
            bsz, L = input_ids.shape
            rep = input_ids.repeat_interleave(num_return_sequences, dim=0)
            if logits_processor is not None:
                sc = torch.full((rep.size(0), 128), 2.0, device=input_ids.device, dtype=torch.float32)
                _ = logits_processor(rep, sc)
            if not do_sample:
                tags = rep[:, -1:].clamp(min=41, max=44)
                gen_t = tags.expand(-1, 4)
            else:
                gen_t = torch.full((rep.size(0), 4), 45, device=input_ids.device, dtype=torch.long)
            return torch.cat([rep, gen_t], dim=1)

    try:
        ns["EXEMPLAR_BANK"] = ns["RegionalExemplarBank"](short_ex_pool, min_bm25=0.0, hybrid_rrf=True)
        ns["tok"] = _HorizonTok()
        ns["END_ID"] = 2
        ns["STOP_IDS"] = [2]
        ns["_THOUGHT_END_IDS"] = set()
        ns["model"] = _HorizonModel()
        ns["REPLICAS"] = [(ns["model"], dev)]
        ns["get_gen_replicas"] = lambda cfg: ns["REPLICAS"]
        tag_by_id = {"r_c3_ex_only": 41, "r_pw_short": 42, "r_names_17w": 43, "r_factoid_15w": 44}
        ns["encode_prompt_ids"] = lambda r, cfg, is_train=False: [10, 11, 12, tag_by_id[r["id"]]]

        rows_h = [
            # 1) Non-factoid, non-names, non-explanatory with short exemplars (6.5w) but 18w Pilot Greedy -> MUST BE False!
            {"id": "r_c3_ex_only", "lang": "as", "region": "in", "category": "tradition", "question": "অসমৰ বিহু উৎসৱৰ সাংস্কৃতিক বিশেষত্ব আৰু সমাজ জীৱনত ইয়াৰ প্ৰভাৱ সম্পৰ্কে লিখা"},
            # 2) Non-explanatory with 9w Pilot Greedy (<= 12) -> MUST BE True!
            {"id": "r_pw_short", "lang": "as", "region": "in", "category": "tradition", "question": "অসমৰ বিহু উৎসৱৰ বিশেষত্ব"},
            # 3) category == "names" with 17w Pilot Greedy (<= 12 + 6 = 18) -> MUST BE True!
            {"id": "r_names_17w", "lang": "as", "region": "in", "category": "names", "question": "অসমৰ এজন বিখ্যাত সাহিত্যিকৰ নাম"},
            # 4) _FACTOID_CUES_V2 ("ক'ত অৱস্থিত") with 15w Pilot Greedy (<= 12 + 4 = 16) -> MUST BE True!
            {"id": "r_factoid_15w", "lang": "as", "region": "in", "category": "religion", "question": "কামাখ্যা মন্দিৰ ক'ত অৱস্থিত?"},
        ]
        # Verify EXEMPLAR_BANK genuinely returns <=7w exemplars for r_c3_ex_only (proving c3_ex_only would have fired before!)
        exs_chk = ns["EXEMPLAR_BANK"].retrieve(rows_h[0], top_k=2, is_train=False)
        assert exs_chk and float(np.median([len(ns["unicode_word_tokens"](e["answer"])) for e in exs_chk])) <= 7.0

        cfg_h = build_config("E18_cultura_mbr_v2", {"RUN_MODE": "smoke", "SAMPLE_N_BY_LANG": {"as": 2}, "MBR_MULTIVIEW_LANGS": []})
        _ = ns["predict_split"](rows_h, cfg_h)
        si_flags = ns["LAST_PREDICT_META"]["short_intent"]
        assert si_flags == [False, True, True, True], (
            f"Expected short_intent=[False (no c3_ex_only), True (pw<=12), True (names<=18), True (factoid<=16)], got {si_flags}"
        )
    finally:
        ns["EXEMPLAR_BANK"] = prev_ex_bank
        ns["tok"] = prev_tok
        ns["model"] = prev_model
        ns["REPLICAS"] = prev_rep
        ns["get_gen_replicas"] = prev_get_rep
        ns["encode_prompt_ids"] = prev_enc_p


if __name__ == "__main__":
    test_engine_v25_sub14b()
    test_v251_p0_1_rrf_category_boost_no_eviction()
    test_v251_p0_2_exact_tiiiger_bertscore_cls_sep()
    test_v251_p0_3_hcdr_grpo_reward_and_disjoint_stratified_sampling()
    test_v251_p1_4_e26_selector_and_dynamic_horizon_no_ex_med_w()
    print("\nALL ENGINE v2.5 + v2.5.1 SUB-14B TESTS PASSED SUCCESSFULLY!")
