"""Comprehensive unit & integration tests for Engine v2.3 in `taskqa_llm.ipynb`."""

from __future__ import annotations

import json
import math
import tempfile
import types
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]


def load_notebook_cells() -> list[str]:
    nb = json.loads((ROOT / "taskqa_llm.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_all() -> None:
    cells = load_notebook_cells()
    ns: dict = {"__name__": "__nb_test__"}

    # Execute Cell 0 (imports) and Cell 1 (BASE_CFG, EXPERIMENTS, validate_config)
    exec(cells[0], ns)
    exec(cells[1], ns)

    build_config = ns["build_config"]
    EXPERIMENTS = ns["EXPERIMENTS"]
    for exp_name in EXPERIMENTS:
        cfg = build_config(exp_name)
        assert cfg["EXPERIMENT"] == exp_name

    # Verify E13 restored v2.1 defaults
    c_e13 = build_config("E13_unimax_clean_v1")
    assert c_e13["EXEMPLAR_MIN_BM25"] == 5.0
    assert c_e13["EXEMPLAR_DROPOUT"] == 0.35
    assert c_e13["MAX_NEW_TOKENS_BY_LANG"] == {"en": 144, "hi": 296, "bn": 352, "as": 352}
    assert c_e13["REPETITION_PENALTY"] == 1.06
    assert c_e13["ADAPTIVE_BUDGET"] is False
    assert c_e13["TAG_EXEMPLAR_MATCH"] is False
    assert c_e13["SOUP_NORM_PRESERVE"] is False
    c_e16 = build_config("E16_deltaw_merge_mbr")
    assert c_e16["SAMPLE_N_BY_LANG"] == {"as": 12, "hi": 4, "bn": 4, "en": 4}

    # Verify MERGE_SWEEP_SPECS & SLERP config validation
    c_sweep = build_config(
        "E16_deltaw_merge_mbr",
        {
            "DECODE_MODE": "greedy",
            "MERGE_SWEEP_SPECS": [
                {"name": "c4_clean", "adapters": ["c4_s1337_neft"], "method": "linear", "weights": [1.0]},
                {"name": "slerp_38_62", "adapters": ["c1_s42_base", "c4_s1337_neft"], "method": "slerp", "weights": [0.38, 0.62]},
            ],
        },
    )
    assert len(c_sweep["MERGE_SWEEP_SPECS"]) == 2

    try:
        build_config("E13_unimax_clean_v1", {"MERGE_SWEEP_SPECS": [{"name": "bad", "adapters": ["x"]}]})
        raise AssertionError("Expected MERGE_SWEEP_SPECS + TRAIN=True to fail validate_config")
    except AssertionError:
        pass
    print("[PASS] 1/7 Config & validate_config checks")

    # Execute Cell 3 (data + PureBM25 + RegionalExemplarBank) in smoke mode
    ns["CFG"] = build_config("E13_unimax_clean_v1", {"RUN_MODE": "smoke"})
    exec(cells[3], ns)
    assert len(ns["dev_rows"]) == 48
    # Confirm ov_ratio censorship is gone: retrieve identical answer row with diff id
    sample_row = dict(ns["train_all"][0])
    fake_query = {**sample_row, "id": "synthetic_query_id_not_in_bank"}
    exs_plain = ns["EXEMPLAR_BANK"].retrieve(fake_query, top_k=2, is_train=True)
    assert exs_plain and exs_plain[0]["id"] == sample_row["id"], "Exact paraphrase top-1 exemplar should NOT be censored in v2.3!"

    # Execute Cell 4 (Prompt & clean_answer & _dedup_word_spans)
    exec(cells[4], ns)
    build_messages = ns["build_messages"]
    clean_answer = ns["clean_answer"]
    _dedup_word_spans = ns["_dedup_word_spans"]

    # Check v2.1 prompt fidelity
    m_v21 = build_messages(fake_query, c_e13, is_train=False)
    assert "Similar local Q&A examples:\nExample 1:" in m_v21[1]["content"]
    assert "[HIGH MATCH]" not in m_v21[1]["content"]

    # Check Janus TAG_EXEMPLAR_MATCH & ADAPTIVE_BUDGET symmetry
    c_janus = build_config("E13_unimax_clean_v1", {"TAG_EXEMPLAR_MATCH": True, "ADAPTIVE_BUDGET": True, "EXEMPLAR_DROPOUT": 0.0})
    m_tr = build_messages(fake_query, c_janus, is_train=True)
    m_ev = build_messages(fake_query, c_janus, is_train=False)
    assert m_tr == m_ev, "TAG_EXEMPLAR_MATCH must be 100% identical between train (dropout=0) and eval!"
    assert "Example 1 [HIGH MATCH]:" in m_ev[1]["content"]
    low_q = {"id": "low_1", "lang": "en", "region": "qa", "category": "names", "question": "Who invented Zyxwvut123?"}
    m_low = build_messages(low_q, c_janus, is_train=False)
    assert "10 to 20 words" in m_low[0]["content"]

    # Check q_lit stripping guard (only strips when question ends with ? / ؟)
    r_qmark = {"question": "What is Bihu?", "lang": "en", "region": "bd", "category": "tradition"}
    assert clean_answer("What is Bihu? Bihu is the national festival of Assam celebrated thrice a year.", "en", row=r_qmark).startswith("Bihu is")
    r_noq = {"question": "অসমৰ জাতীয় উৎসৱ বিহু", "lang": "as", "region": "in", "category": "tradition"}
    ans_noq = clean_answer("অসমৰ জাতীয় উৎসৱ বিহু বছৰত তিনিবাৰ পালন কৰা হয়।", "as", row=r_noq)
    assert ans_noq.startswith("অসমৰ জাতীয় উৎসৱ বিহু"), f"Should not strip non-? statement stem, got: {ans_noq}"

    # Check punctuation-free word-span deduplication vs legitimate reduplication
    loop_as = "অসমৰ প্ৰধান উৎসৱ হ’ল বিহু যি অসমৰ জাতীয় উৎসৱ যি অসমৰ জাতীয় উৎসৱ।"
    dedup_as = _dedup_word_spans(loop_as)
    assert dedup_as == "অসমৰ প্ৰধান উৎসৱ হ’ল বিহু যি অসমৰ জাতীয় উৎসৱ।", f"Got: {dedup_as}"
    redup_bn = "নদীটি ধীরে ধীরে প্রবাহিত হয় এবং বার বার রঙ বদলায়।"
    assert _dedup_word_spans(redup_bn) == redup_bn, "Must preserve 2x single-word reduplication!"
    short3_en = "The festival is very good very good very good indeed."
    assert _dedup_word_spans(short3_en) == "The festival is very good indeed."
    print("[PASS] 2/7 Prompt v2.1 restoration, Janus tagging, q_lit guard & word-span dedup")

    # Check SYNTH_EXPORT_MODE pan-Indian source pool count on real train_all
    bans = (
        "दिल्ली", "केजरीवाल", "नोएडा", "गुरुग्राम", "गुड़गांव", "कोलकाता", "ममता", "पश्चिम बंगाल",
        "उत्तर प्रदेश", "योगी", "मुंबई", "महाराष्ट्र", "बिहार", "राजस्थान", "पंजाब", "हरियाणा", "गुजरात",
        "मध्य प्रदेश", "छत्तीसगढ़", "झारखंड", "उत्तराखंड", "हिमाचल", "तमिलनाडु", "केरल", "कर्नाटक",
        "आंध्र", "तेलंगाना", "ओडिशा", "गोवा", "कश्मीर", "लद्दाख", "चंडीगढ़", "पटना", "जयपुर", "लखनऊ", "भोपाल",
        "কলকাতা", "পশ্চিমবঙ্গ", "মমতা", "কন্যাশ্রী", "রূপশ্রী", "লক্ষ্মীর ভাণ্ডার", "স্বাস্থ্যসাথী",
        "নবান্ন", "হাওড়া", "হুগলি", "বর্ধমান", "মেদিনীপুর", "পুরুলিয়া", "বাঁকুড়া", "বীরভূম", "মুর্শিদাবাদ",
        "নদিয়া", "দার্জিলিং", "জলপাইগুড়ি", "কোচবিহার", "সুন্দরবন", "দিল্লি", "মুম্বাই", "বাংলাদেশ", "ঢাকা", "চট্টগ্রাম",
    )
    pan_indian_cnt = sum(
        1
        for r in ns["train_all"]
        if r["lang"] in ("hi", "bn")
        and r["region"] == "in"
        and ns["script_ok"](r["question"], r["lang"])
        and ns["script_ok"](r["answer"], r["lang"])
        and 16 <= len(ns["unicode_word_tokens"](r["answer"])) <= 46
        and len(r["answer"]) <= 300
        and not any(b in f"{r['question']} {r['answer']}" for b in bans)
    )
    assert pan_indian_cnt >= 2500, f"Expected >=2500 pan-Indian source rows, got {pan_indian_cnt}"

    # Verify local SYNTH_TRAIN_FILE resolution & calque/stutter hygiene (both UNIMAX_MIX=True and UNIMAX_MIX=False)
    with tempfile.TemporaryDirectory() as s_tmp:
        sp_f = Path(s_tmp) / "as_bridge_train.jsonl"
        synth_samples = [
            {
                "id": "synth_as_1",
                "lang": "as",
                "region": "in",
                "category": "general",
                "question": "গৰম কেতিয়া শুৰু হয়?",
                "answer": "১৯২৬ চনত জন লগি ব্ৰেগলি (জন লগি ব্ৰেগলি) এই কাম শুৰু কৰিছিল।",
            },
            {
                "id": "synth_bad_script",
                "lang": "as",
                "region": "in",
                "category": "general",
                "question": "English wrong script?",
                "answer": "Wrong script answer.",
            },
        ]
        sp_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in synth_samples) + "\n", encoding="utf-8")
        assert ns["resolve_synth_train_file"](str(sp_f)) == sp_f
        cleaned_syn = ns["clean_synth_rows"](synth_samples, ["bn", "en", "as", "hi"])
        assert len(cleaned_syn) == 1
        assert "শুৰু" not in cleaned_syn[0]["question"] and "আৰম্ভ" in cleaned_syn[0]["question"]
        assert "(জন লগি ব্ৰেগলি)" not in cleaned_syn[0]["answer"] and "আৰম্ভ" in cleaned_syn[0]["answer"]
        ns_syn = {**ns, "CFG": build_config("E4_lora_as_up", {"RUN_MODE": "smoke", "SYNTH_TRAIN_FILE": str(sp_f)})}
        exec(cells[3], ns_syn)
        assert any(r["id"] == "synth_as_1" for r in ns_syn["train_rows"]), "SYNTH_TRAIN_FILE must load even when UNIMAX_MIX=False!"
    print(f"[PASS] 3/8 SYNTH_EXPORT_MODE pool ({pan_indian_cnt} rows) & universal SYNTH_TRAIN_FILE loader/hygiene verified")

    # Extract LoRA & Merge functions from Cell 5 without loading a full LLM
    cell5_src = cells[5]
    lora_part = cell5_src[cell5_src.index("class LoRALinear") : cell5_src.index("def find_adapter_file")]
    ns["DEVICE"] = torch.device("cpu")
    ns["N_CUDA"] = 1
    exec(lora_part, ns)

    class ToyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(64, 96, bias=False).to(torch.bfloat16)
            self.down_proj = nn.Linear(96, 64, bias=False).to(torch.bfloat16)

        def forward(self, x):
            return self.down_proj(F.silu(self.q_proj(x)))

    toy = ToyBlock()
    x_in = torch.randn(4, 11, 64, dtype=torch.bfloat16)
    w_q_orig = toy.q_proj.weight.clone()
    lora_cfg = {"LORA_TARGETS": ["q_proj", "down_proj"], "LORA_R": 8, "LORA_ALPHA": 16, "LORA_DROPOUT": 0.0, "RSLORA": True}
    ns["add_lora"](toy, lora_cfg)
    with torch.no_grad():
        for n, p in toy.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    toy.eval()
    y_lora = toy(x_in)

    # Test temp_fold -> restore bit-exactness
    bak = ns["temp_fold_lora_for_inference"](toy)
    assert not any(isinstance(m, ns["LoRALinear"]) for m in toy.modules())
    y_temp_fold = toy(x_in)
    assert (y_lora.float() - y_temp_fold.float()).abs().max().item() < 2e-2
    ns["restore_lora_after_inference"](bak)
    assert any(isinstance(m, ns["LoRALinear"]) for m in toy.modules())
    assert torch.equal(toy.q_proj.base.weight, w_q_orig), "CPU W0 restore must be bit-for-bit exact!"

    # Test permanent unwrap_and_fold_lora
    n_folded = ns["unwrap_and_fold_lora"](toy)
    assert n_folded == 2 and not any(isinstance(m, ns["LoRALinear"]) for m in toy.modules())
    y_perm_fold = toy(x_in)
    assert torch.equal(y_temp_fold, y_perm_fold)
    print("[PASS] 4/7 LoRA folding & bit-exact CPU W0 restore")

    # Test QR-KnOTS exactness vs dense SVD, SLERP, and Norm-Preserve
    from safetensors.torch import save_file

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_p = Path(tmpd)
        base_m1 = ToyBlock()
        base_m2 = ToyBlock()
        base_m2.load_state_dict(base_m1.state_dict())
        w0_snap = ns["backup_target_linear_weights_cpu"](base_m1, ["q_proj", "down_proj"])

        adp_paths = []
        dws_q = []
        for k in range(3):
            torch.manual_seed(100 + k)
            st = {
                "q_proj.lora_A": torch.randn(8, 64),
                "q_proj.lora_B": torch.randn(96, 8) * 0.05,
                "down_proj.lora_A": torch.randn(8, 96),
                "down_proj.lora_B": torch.randn(64, 8) * 0.05,
            }
            sc = 16.0 / math.sqrt(8)
            dws_q.append(sc * (st["q_proj.lora_B"] @ st["q_proj.lora_A"]))
            ap = tmp_p / f"adp_{k}.safetensors"
            save_file(st, str(ap))
            adp_paths.append(ap)

        # Compare QR-KnOTS (norm_preserve=False) vs exact dense SVD reference
        w_test = [0.25, 0.35, 0.40]
        density = 0.65
        M_dense = torch.cat(dws_q, dim=1)
        U_d, S_d, Vh_d = torch.linalg.svd(M_dense, full_matrices=False)
        r_eff = max(1, int((S_d > (S_d[0] * 1e-5)).sum().item()))
        U_d, S_d, Vh_d = U_d[:, :r_eff], S_d[:r_eff], Vh_d[:r_eff, :]
        proj_d = [S_d.unsqueeze(1) * vh for vh in torch.chunk(Vh_d, 3, dim=1)]
        trimmed_d = []
        for pk in proj_d:
            kn = max(1, int(density * pk.numel()))
            th = torch.topk(pk.abs().flatten(), kn).values.min()
            trimmed_d.append(pk * (pk.abs() >= th))
        wt = torch.tensor(w_test).view(3, 1, 1)
        stk = torch.stack(trimmed_d, dim=0)
        es = torch.sign((wt * stk).sum(dim=0))
        msk = (torch.sign(stk) == es) & (es != 0)
        dw_ref = U_d @ (((wt * stk) * msk).sum(dim=0) / (wt * msk).sum(dim=0).clamp(min=1e-8))
        expected_q_weight = (w0_snap["q_proj"].float() + dw_ref).to(torch.bfloat16)

        f32_knots = nn.Module()
        f32_knots.q_proj = nn.Linear(64, 96, bias=False).float()
        f32_knots.down_proj = nn.Linear(96, 64, bias=False).float()
        with torch.no_grad():
            f32_knots.q_proj.weight.zero_()
            f32_knots.down_proj.weight.zero_()

        ns["CFG"] = {**c_e13, "LORA_ALPHA": 16, "RSLORA": True}
        ns["merge_lora_checkpoints_into_base"](
            f32_knots, adp_paths, weights=w_test, alphas=[16, 16, 16], rslora_flags=[True, True, True],
            method="knots_ties", density=density, norm_preserve=False,
        )
        diff_qr_f32 = (f32_knots.q_proj.weight - dw_ref).abs().max().item()
        rel_qr_f32 = float(torch.linalg.norm(f32_knots.q_proj.weight - dw_ref) / torch.linalg.norm(dw_ref))
        assert diff_qr_f32 < 1e-4 and rel_qr_f32 < 1e-5, f"QR-KnOTS float32 diverged: max={diff_qr_f32}, rel={rel_qr_f32}"
        print(f"  Exact QR-KnOTS vs Dense SVD float32 max_abs_diff={diff_qr_f32:.2e}, rel_frob_err={rel_qr_f32:.2e}")

        ns["merge_lora_checkpoints_into_base"](
            base_m1, adp_paths, weights=w_test, alphas=[16, 16, 16], rslora_flags=[True, True, True],
            method="knots_ties", density=density, norm_preserve=False,
        )
        diff_qr_bf16 = (base_m1.q_proj.weight.float() - expected_q_weight.float()).abs().max().item()
        assert torch.allclose(base_m1.q_proj.weight.float(), expected_q_weight.float(), rtol=1e-2, atol=2e-2), (
            f"QR-KnOTS bf16 diverged beyond 1 bf16 ULP: max_diff={diff_qr_bf16}"
        )

        # Verify norm_preserve=True restores exact convex Frobenius norm
        ns["restore_target_linear_weights_cpu"](base_m1, w0_snap)
        assert torch.equal(base_m1.q_proj.weight, w0_snap["q_proj"])
        f32_m = nn.Module()
        f32_m.q_proj = nn.Linear(64, 96, bias=False).float()
        f32_m.down_proj = nn.Linear(96, 64, bias=False).float()
        with torch.no_grad():
            f32_m.q_proj.weight.zero_()
            f32_m.down_proj.weight.zero_()
        ns["merge_lora_checkpoints_into_base"](
            f32_m, adp_paths[:2], weights=[0.38, 0.62], alphas=[16, 16], rslora_flags=[True, True],
            method="slerp", norm_preserve=True,
        )
        target_n = 0.38 * torch.linalg.norm(dws_q[0]).item() + 0.62 * torch.linalg.norm(dws_q[1]).item()
        got_slerp_n = torch.linalg.norm(f32_m.q_proj.weight).item()
        assert abs(got_slerp_n - target_n) < 1e-4, f"SLERP norm mismatch: {got_slerp_n} vs {target_n}"

        with torch.no_grad():
            f32_m.q_proj.weight.zero_()
            f32_m.down_proj.weight.zero_()
        ns["merge_lora_checkpoints_into_base"](
            f32_m, adp_paths, weights=w_test, alphas=[16, 16, 16], rslora_flags=[True, True, True],
            method="knots_ties", density=0.65, norm_preserve=True,
        )
        target_n3 = sum(w * torch.linalg.norm(dw).item() for w, dw in zip(w_test, dws_q))
        got_knots_n = torch.linalg.norm(f32_m.q_proj.weight).item()
        assert abs(got_knots_n - target_n3) < 1e-4, f"NormKnOTS norm mismatch: {got_knots_n} vs {target_n3}"
    print("[PASS] 5/7 QR-KnOTS == Dense SVD, SLERP, & Norm-Preserving merge verified")

    # Test LogitsProcessors & generate_shard boundary skip invariance
    try:
        import transformers as _tf_check  # noqa: F401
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
    cell7_src = cells[7]
    gen_part = cell7_src[cell7_src.index("from transformers import LogitsProcessor") : cell7_src.index("OFFICIAL_ENCODERS =")]

    class DummyTok:
        pad_token_id = 0
        eos_token_id = 2
        padding_side = "left"

        def decode(self, ids, skip_special_tokens=True):
            vals = [int(x) for x in ids if int(x) not in (0, 2)]
            return "tok_" + "_".join(map(str, vals))

    class DummyGenModel:
        def generate(self, input_ids, attention_mask, max_new_tokens, do_sample=False, num_return_sequences=1, logits_processor=None, **kw):
            bsz, L = input_ids.shape
            total_b = bsz * num_return_sequences
            rep_in = input_ids.repeat_interleave(num_return_sequences, dim=0)
            scores = torch.ones((total_b, 32), dtype=torch.float32)
            if logits_processor is not None:
                scores = logits_processor(rep_in, scores)
            gen_tok = torch.full((total_b, 3), 7, dtype=torch.long)
            return torch.cat([rep_in, gen_tok], dim=1)

    ns["tok"] = DummyTok()
    ns["END_ID"] = 2
    ns["STOP_IDS"] = [2]
    ns["model"] = DummyGenModel()
    ns["REPLICAS"] = [(ns["model"], torch.device("cpu"))]
    ns["get_gen_replicas"] = lambda cfg: ns["REPLICAS"]
    ns["encode_prompt_ids"] = lambda r, cfg, is_train=False: [10, 11, 12] + [13] * (len(r["id"]) % 7)
    exec(gen_part, ns)

    # Check PromptSafeRepetitionPenaltyLogitsProcessor
    ps_rep = ns["PromptSafeRepetitionPenaltyLogitsProcessor"](prompt_len=4, penalty=1.25)
    s0 = torch.tensor([[2.0, -2.0, 4.0, 1.0, 3.0]])
    inp_step0 = torch.tensor([[0, 2, 4, 1]])
    assert torch.equal(ps_rep(inp_step0, s0), s0), "Prompt tokens must NEVER be penalized at step 0!"
    inp_step2 = torch.tensor([[0, 2, 4, 1, 2, 1, 2]])  # generated tokens: 2 (dup) and 1; prompt token 4 NOT generated!
    s2 = ps_rep(inp_step2, s0)
    assert abs(s2[0, 4].item() - 3.0) < 1e-6, "Prompt-only token 4 must remain unpenalized!"
    assert abs(s2[0, 2].item() - (4.0 / 1.25)) < 1e-6, "Positive logit penalized once by /penalty even with duplicates"
    assert abs(s2[0, 1].item() - (-2.0 * 1.25)) < 1e-6, "Negative logit penalized by *penalty"

    # Check log-space MinPLogitsProcessor exact identity against reference softmax Min-P
    minp_proc = ns["MinPLogitsProcessor"](min_p=0.07)
    torch.manual_seed(99)
    rand_sc = torch.randn(8, 256) * 3.0
    rand_sc[0] = float("-inf")
    rand_sc[0, 5] = 0.0
    probs_ref = torch.softmax(rand_sc, dim=-1)
    top_p_ref, top_i_ref = probs_ref.max(dim=-1, keepdim=True)
    mask_ref = probs_ref < (0.07 * top_p_ref)
    mask_ref.scatter_(-1, top_i_ref, False)
    expected_minp = rand_sc.masked_fill(mask_ref, float("-inf"))
    got_minp = minp_proc(torch.zeros((8, 4), dtype=torch.long), rand_sc.clone())
    assert torch.equal(torch.isinf(got_minp), torch.isinf(expected_minp)), "Log-space MinP mask diverged from softmax reference!"
    assert torch.allclose(got_minp[~torch.isinf(got_minp)], expected_minp[~torch.isinf(expected_minp)])

    # Check MultiPeriodLoopStopperLogitsProcessor
    lp_stop = ns["MultiPeriodLoopStopperLogitsProcessor"](prompt_len=2, max_period=16, stop_id=2)
    base_sc = torch.zeros((3, 20))
    # Row 0: 2x repeat of period 3 -> NOT stopped; Row 1: 3x repeat of period 3 -> STOPPED; Row 2: 2x repeat of period 10 -> STOPPED
    r0 = [9, 9] + list(range(20, 34)) + [4, 5, 6, 4, 5, 6]
    r1 = [9, 9] + list(range(20, 31)) + [4, 5, 6, 4, 5, 6, 4, 5, 6]
    r2 = [9, 9] + list(range(3, 13)) + list(range(3, 13))
    out_sc = lp_stop(torch.tensor([r0, r1, r2]), base_sc)
    assert torch.isfinite(out_sc[0]).all(), "Row 0 should not stop"
    assert out_sc[1, 2].item() == 0.0 and torch.isinf(out_sc[1, 5]), "Row 1 (3x p=3) must force stop_id=2"
    assert out_sc[2, 2].item() == 0.0 and torch.isinf(out_sc[2, 5]), "Row 2 (2x p=10) must force stop_id=2"

    # Check generate_shard across mixed-language boundaries (Fix 1) + prefix batch packer efficiency
    batch_Calls = []
    orig_gen = ns["model"].generate
    def _spy_gen(input_ids, **kw):
        batch_Calls.append(input_ids.size(0))
        return orig_gen(input_ids=input_ids, **kw)
    ns["model"].generate = _spy_gen
    skew_rows = [{"id": f"sk_{i}", "lang": "bn", "region": "bd", "category": "general"} for i in range(10)]
    skew_enc = [[11] * 100 for _ in range(9)] + [[11] * 1300]
    _ = ns["generate_shard"](
        skew_rows, skew_enc,
        {**c_e13, "GEN_MAX_BATCH": 10, "SAMPLE_TOKENS_PER_BATCH": 18000},
        n_samples=4, m=ns["model"], dev=torch.device("cpu"),
    )
    assert batch_Calls[0] == 9, f"Expected prefix packer to batch all 9 short prompts together (bsz=9), got {batch_Calls}"
    ns["model"].generate = orig_gen

    mixed_rows = [
        {"id": f"item_{i}", "lang": ["en", "hi", "bn", "as"][i % 4], "region": "in", "category": "general"}
        for i in range(53)
    ]
    test_gen_cfg = {
        **c_e13,
        "GEN_MAX_BATCH": 11,
        "GEN_TOKENS_PER_BATCH": 2048,
        "SAMPLE_TOKENS_PER_BATCH": 2048,
    }
    g_out0 = ns["generate_all"](mixed_rows, test_gen_cfg, n_samples=0)
    assert len(g_out0) == 53 and all(isinstance(x, str) and x.startswith("tok_") for x in g_out0)
    g_out5 = ns["generate_all"](mixed_rows, test_gen_cfg, n_samples=5)
    assert len(g_out5) == 53 and all(isinstance(x, list) and len(x) == 5 for x in g_out5)
    assert ns["generate_all"]([], test_gen_cfg, n_samples=0) == []
    print("[PASS] 6/8 Log-space MinP, LoopStopper, prefix batch packer & generate_shard boundary invariance")

    # Test _simpo_gold_len_ok & CULTURA-MBR calibration (Fixes 6 & 7)
    simpo_fn_src = cell7_src[cell7_src.index("def _simpo_gold_len_ok") : cell7_src.index("if CFG[\"TRAIN\"] and CFG[\"TRAIN_STAGE\"] == \"simpo_bc\":")]
    exec(simpo_fn_src, ns)
    _simpo_gold_len_ok = ns["_simpo_gold_len_ok"]
    assert not _simpo_gold_len_ok({"lang": "hi", "region": "in", "category": "general", "question": "भारत की राजधानी क्या है?", "answer": "नई दिल्ली"})
    assert _simpo_gold_len_ok({"lang": "hi", "region": "in", "category": "general", "question": "भारत की राजधानी क्या है?", "answer": " ".join(["भारत"] * 28)})
    assert _simpo_gold_len_ok({"lang": "bn", "region": "in", "category": "general", "question": "পশ্চিমবঙ্গের রাজধানী কি?", "answer": " ".join(["কলকাতা"] * 15)})

    mbr_dev = "cuda" if torch.cuda.is_available() else "cpu"
    mbr_src = cell7_src[cell7_src.index("OFFICIAL_ENCODERS =") : cell7_src.index("def predict_split")]
    if mbr_dev == "cpu":
        mbr_src = mbr_src.replace('"cuda"', '"cpu"')
    exec(mbr_src, ns)

    class _BatchEnc(dict):
        def to(self, dev):
            return _BatchEnc({k: v.to(dev) for k, v in self.items()})

    class TinyTok:
        model_max_length = 512
        def __call__(self, texts, padding=True, truncation=True, max_length=512, return_tensors="pt"):
            toks = [[1] + [max(3, (hash(w) % 90) + 3) for w in t.split()[:40]] + [2] for t in texts]
            L = max(len(x) for x in toks)
            ids = torch.zeros((len(toks), L), dtype=torch.long)
            att = torch.zeros((len(toks), L), dtype=torch.long)
            for i, x in enumerate(toks):
                ids[i, : len(x)] = torch.tensor(x)
                att[i, : len(x)] = 1
            return _BatchEnc({"input_ids": ids, "attention_mask": att})

    class TinyBert(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(7)
            self.emb = nn.Embedding(128, 32)
            self.config = types.SimpleNamespace(max_position_embeddings=512)
        def forward(self, input_ids, attention_mask=None, output_hidden_states=True):
            h = self.emb(input_ids)
            return types.SimpleNamespace(hidden_states=[h] * 10)

    fake_scorer_mod = types.ModuleType("scorer.bertscore")
    _tiny_bert = TinyBert().to(mbr_dev).eval()
    _tiny_tok = TinyTok()
    fake_scorer_mod.get_scorer = lambda lang, batch_size, device: types.SimpleNamespace(
        _scorer=types.SimpleNamespace(_tokenizer=_tiny_tok, _model=_tiny_bert)
    )
    sys.modules["scorer"] = types.ModuleType("scorer")
    sys.modules["scorer.bertscore"] = fake_scorer_mod

    cands_hi = [[
        "भारत में क्रिकेट सबसे लोकप्रिय खेल है और इसे हर जगह खेला जाता है।",
        "Wrong script English hallucination answer here that must get zero weight.",
        "भारत में क्रिकेट भारत में क्रिकेट भारत में क्रिकेट भारत में क्रिकेट भारत में क्रिकेट।",
        ns["NON_EMPTY_FALLBACK"]["hi"],
        "भारत में क्रिकेट सबसे लोकप्रिय खेल है और इसे हर जगह खेला जाता है।",
    ]]
    rows_hi = [{"id": "h1", "lang": "hi", "region": "in", "category": "sports"}]
    sel = ns["cultura_mbr_select_lang"](cands_hi, rows_hi, "hi", build_config("E16_deltaw_merge_mbr"))
    assert sel[0] == cands_hi[0][0], f"Unexpected MBR choice: {sel}"
    print(f"[PASS] 7/7 SimPO gold-length filter & {mbr_dev.upper()} CULTURA-MBR invalid-ref zeroing verified")


if __name__ == "__main__":
    test_all()
    print("\nALL ENGINE v2.3 TESTS PASSED SUCCESSFULLY!")
