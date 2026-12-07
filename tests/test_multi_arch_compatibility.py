"""Unit & edge-case verification for Gemma-4, Qwen3.5, and Sarvam-30B compatibility in `taskqa_llm.ipynb`."""

from __future__ import annotations

import json
import math
import re
import types
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from jinja2 import Environment
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]


def load_notebook_cells() -> list[str]:
    nb = json.loads((ROOT / "taskqa_llm.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_multi_arch() -> None:
    cells = load_notebook_cells()
    ns: dict = {"__name__": "__multi_arch_test__"}
    exec(cells[0], ns)
    exec(cells[1], ns)

    # Execute Cell 4 (clean_answer) with minimal globals
    ns["EXEMPLAR_BANK"] = None
    ns["WIKI_RAG_BANK"] = None
    ns["RAG_MAP"] = {}
    ns["VALID_LANGS"] = ("bn", "en", "as", "hi")
    ns["EXPECTED_SCRIPT"] = {"bn": "BENGALI", "as": "BENGALI", "hi": "DEVANAGARI", "en": "LATIN"}
    ns["ASSAMESE_ONLY"] = {"\u09F0", "\u09F1"}

    def _script_ok(text, lang):
        counts = defaultdict(int)
        for ch in str(text or ""):
            if ch.isalpha() or unicodedata.category(ch).startswith("M"):
                try:
                    counts[unicodedata.name(ch).split()[0]] += 1
                except ValueError:
                    pass
        dom = max(counts, key=counts.get) if counts else None
        if dom != ns["EXPECTED_SCRIPT"][lang]:
            return False
        if lang == "bn":
            return not any(ch in ns["ASSAMESE_ONLY"] for ch in str(text or ""))
        return True

    def _uwords(text):
        tokens, buf = [], []
        for ch in str(text).lower():
            if unicodedata.category(ch)[0] in ("L", "M", "N"):
                buf.append(ch)
            elif buf:
                tokens.append("".join(buf))
                buf = []
        if buf:
            tokens.append("".join(buf))
        return tokens

    ns["script_ok"] = _script_ok
    ns["unicode_word_tokens"] = _uwords
    exec(cells[4], ns)
    clean_answer = ns["clean_answer"]

    # 1. Verify Gemma-4 <|channel>thought...<channel|> and Sarvam/Qwen <think>...</think> stripping
    g4_raw = "<|channel>thought\nLet me recall Assamese culture.<channel|>অসমৰ জাতীয় উৎসৱ হ'ল বিহু।"
    assert clean_answer(g4_raw, "as") == "অসমৰ জাতীয় উৎসৱ হ'ল বিহু।"
    g4_empty = "<|channel>thought\n<channel|>Dhaka is the capital of Bangladesh."
    assert clean_answer(g4_empty, "en") == "Dhaka is the capital of Bangladesh."
    g4_partial = "orphan thought prefix<channel|>भारत की राजधानी नई दिल्ली है।"
    assert clean_answer(g4_partial, "hi") == "भारत की राजधानी नई दिल्ली है।"
    sarvam_empty = "<think></think>\nবাংলাদেশের জাতীয় ফুল শাপলা।"
    assert "শাপলা" in clean_answer(sarvam_empty, "bn") and "<think>" not in clean_answer(sarvam_empty, "bn")
    print("[PASS] 1/5 Thought-channel hygiene (<|channel>thought & <think>) verified")

    # 2. Extract multimodal tower stripper, prefill hook, and dotted LoRA helpers from Cell 5
    c5 = cells[5]
    helper_part = c5[c5.index("import inspect as _inspect") : c5.index("model = _load_llm_instance")]
    lora_part = c5[c5.index("class LoRALinear") : c5.index("def find_adapter_file")]
    ns["DEVICE"] = torch.device("cpu")
    ns["N_CUDA"] = 1
    ns["DTYPE"] = torch.bfloat16
    exec(helper_part, ns)
    exec(lora_part, ns)

    # Test Gemma4 / Qwen3.5 multimodal wrapper: property language_model has NO lm_head/generate -> must NOT unwrap, MUST strip towers!
    class ToyTextModel(nn.Module):
        def __init__(self, d=32, v=128):
            super().__init__()
            self.embed_tokens = nn.Embedding(v, d)
            self.q_proj = nn.Linear(d, d, bias=False)
            self.gate_proj = nn.Linear(d, d * 2, bias=False)
            self.down_proj = nn.Linear(d * 2, d, bias=False)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            x = self.embed_tokens(input_ids)
            h = x + self.down_proj(F.silu(self.gate_proj(self.q_proj(x))))
            return (h,)

    class ToyVisionTower(nn.Module):
        def __init__(self, d=32):
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)  # would pollute LoRA if not stripped!

    class ToyGemma4Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = ToyTextModel()
            self.vision_tower = ToyVisionTower()
            self.audio_tower = ToyVisionTower()
            self.embed_vision = nn.Linear(32, 32)

    class ToyGemma4CondGen(nn.Module):
        def __init__(self, softcap=30.0):
            super().__init__()
            self.model = ToyGemma4Inner()
            self.lm_head = nn.Linear(32, 128, bias=False)
            self.config = types.SimpleNamespace(
                text_config=types.SimpleNamespace(final_logit_softcapping=softcap),
                final_logit_softcapping=None,
            )
            self.generation_config = types.SimpleNamespace(eos_token_id=[1, 106, 50])

        @property
        def language_model(self):
            return self.model.language_model

        def get_input_embeddings(self):
            return self.model.language_model.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

        def generate(self, **kw):
            return kw["input_ids"]

        def forward(self, input_ids, attention_mask=None, logits_to_keep=0, **kw):
            h = self.model.language_model(input_ids, attention_mask=attention_mask)[0]
            if logits_to_keep:
                h = h[:, -logits_to_keep:, :]
            logits = self.lm_head(h).float()
            cap = self.config.text_config.final_logit_softcapping
            if cap is not None:
                logits = torch.tanh(logits / cap) * cap
            return types.SimpleNamespace(logits=logits)

    g4 = ToyGemma4CondGen(softcap=30.0)
    g4 = ns["_strip_unused_multimodal_towers"](g4)
    assert isinstance(g4, ToyGemma4CondGen), "Must preserve outer GenerationMixin + lm_head on Gemma4!"
    assert g4.model.vision_tower is None and g4.model.audio_tower is None and g4.model.embed_vision is None
    replaced_g4 = ns["add_lora"](
        g4,
        {"LORA_TARGETS": ["q_proj", "gate_proj", "down_proj"], "LORA_R": 4, "LORA_ALPHA": 8, "LORA_DROPOUT": 0.0, "RSLORA": True},
    )
    assert len(replaced_g4) == 3 and all("vision_tower" not in r and "audio_tower" not in r for r in replaced_g4)
    print("[PASS] 2/5 Gemma-4/Qwen3.5 multimodal tower stripping & pure text LoRA verified")

    # 3. Verify _get_text_backbone, _apply_lm_head (softcap=30.0), answer_loss_on, seq_logps_on, and NEFTune hook
    c6 = cells[6]
    loss_part = c6[c6.index("def _get_text_backbone") : c6.index("training_log = []")]
    exec(loss_part, ns)
    c7 = cells[7]
    seq_lp_part = c7[c7.index("def seq_logps_on") : c7.index("_NON_ASSAM_MUNICIPAL_BANS =")]
    exec(seq_lp_part, ns)

    with torch.no_grad():
        for n, p in g4.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.2)
        g4.lm_head.weight.normal_(0, 2.5)  # large weights so logits exceed 30.0 and exercise tanh softcapping!

    ids = torch.tensor([[2, 10, 11, 12, 21, 22, 106], [2, 15, 16, 25, 26, 106, 0]], dtype=torch.long)
    lab = torch.tensor([[-100, -100, -100, -100, 21, 22, 106], [-100, -100, -100, 25, 26, 106, -100]], dtype=torch.long)
    att = torch.tensor([[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0]], dtype=torch.long)

    g4.eval()
    loss_got = ns["answer_loss_on"](g4, ids, lab, att)
    # Manual reference with exact Gemma-4 softcapping=30.0
    h_full = g4.model.language_model(ids, attention_mask=att, use_cache=False)[0]
    tgt = lab[:, 1:]
    msk = tgt != -100
    raw_lg = g4.lm_head(h_full[:, :-1][msk]).float()
    assert raw_lg.abs().max().item() > 15.0, "Expected large raw logits to test softcapping"
    capped_lg = torch.tanh(raw_lg / 30.0) * 30.0
    loss_ref = F.cross_entropy(capped_lg, tgt[msk])
    loss_uncapped = F.cross_entropy(raw_lg, tgt[msk])
    assert abs(loss_got.item() - loss_ref.item()) < 1e-6, f"Softcap mismatch: {loss_got.item()} vs {loss_ref.item()}"
    assert abs(loss_got.item() - loss_uncapped.item()) > 1e-2, "Softcapping did not take effect!"

    avg_lp, sum_lp, lens_lp = ns["seq_logps_on"](g4, ids, lab, att)
    assert lens_lp.tolist() == [3.0, 3.0]
    diff_seq = abs((-sum_lp.sum() / lens_lp.sum()).item() - loss_ref.item())
    assert diff_seq < 1e-5, f"seq_logps_on mismatch: diff={diff_seq}, got={(-sum_lp.sum() / lens_lp.sum()).item()}, ref={loss_ref.item()}"

    # Verify backward + NEFTune hook on g4.get_input_embeddings()
    g4.requires_grad_(False)
    for n, p in g4.named_parameters():
        if "lora_" in n:
            p.requires_grad_(True)
    hook_fired = [0]
    def _spy_neft(mod, inp, out):
        if mod.training:
            hook_fired[0] += 1
        return out
    h_neft = g4.get_input_embeddings().register_forward_hook(_spy_neft)
    g4.train()
    l_tr = ns["answer_loss_on"](g4, ids, lab, att)
    l_tr.backward()
    h_neft.remove()
    assert hook_fired[0] == 1, "NEFTune hook on get_input_embeddings() did not fire!"
    assert all(p.grad is not None and p.grad.abs().sum().item() > 0 for n, p in g4.named_parameters() if "lora_" in n)
    print("[PASS] 3/5 Gemma-4 softcapping=30.0 in answer_loss_on/seq_logps_on + NEFTune + LoRA grad verified")

    # 4. Verify Sarvam-30B dotted LORA_TARGETS + _eval_last_tok_pre_hook prefill VRAM guard + Qwen3.5 DeltaNet targets
    class ToySarvamMoE(nn.Module):
        def __init__(self, d=16, v=64):
            super().__init__()
            self.layers = nn.ModuleList([nn.Module(), nn.Module()])
            # Layer 0: dense MLP
            self.layers[0].attention = nn.Module()
            self.layers[0].attention.query_key_value = nn.Linear(d, d * 3, bias=False)
            self.layers[0].attention.dense = nn.Linear(d, d, bias=False)
            self.layers[0].mlp = nn.Module()
            self.layers[0].mlp.gate_proj = nn.Linear(d, d * 2, bias=False)
            self.layers[0].mlp.up_proj = nn.Linear(d, d * 2, bias=False)
            self.layers[0].mlp.down_proj = nn.Linear(d * 2, d, bias=False)
            # Layer 1: MoE with shared_experts + 4 routed experts
            self.layers[1].attention = nn.Module()
            self.layers[1].attention.query_key_value = nn.Linear(d, d * 3, bias=False)
            self.layers[1].attention.dense = nn.Linear(d, d, bias=False)
            self.layers[1].mlp = nn.Module()
            self.layers[1].mlp.shared_experts = nn.Module()
            self.layers[1].mlp.shared_experts.gate_proj = nn.Linear(d, d, bias=False)
            self.layers[1].mlp.shared_experts.up_proj = nn.Linear(d, d, bias=False)
            self.layers[1].mlp.shared_experts.down_proj = nn.Linear(d, d, bias=False)
            self.layers[1].mlp.experts = nn.ModuleList()
            for _ in range(4):
                ex = nn.Module()
                ex.gate_proj = nn.Linear(d, d, bias=False)
                ex.up_proj = nn.Linear(d, d, bias=False)
                ex.down_proj = nn.Linear(d, d, bias=False)
                self.layers[1].mlp.experts.append(ex)
            self.lm_head = nn.Linear(d, v, bias=False)

        def forward(self, hidden_states, past_key_values=None, labels=None, use_cache=True):  # intentionally NO logits_to_keep!
            return self.lm_head(hidden_states).float()

    sarvam = ToySarvamMoE()
    sarvam = ns["_strip_unused_multimodal_towers"](sarvam)
    sarvam_targets = [
        "query_key_value", "dense",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
        "shared_experts.gate_proj", "shared_experts.up_proj", "shared_experts.down_proj",
    ]
    rep_sarvam = ns["add_lora"](
        sarvam,
        {"LORA_TARGETS": sarvam_targets, "LORA_R": 4, "LORA_ALPHA": 8, "LORA_DROPOUT": 0.0, "RSLORA": True},
    )
    assert len(rep_sarvam) == 10, f"Expected 10 shared+dense+attn layers, got {len(rep_sarvam)}: {rep_sarvam}"
    assert not any(".experts." in r for r in rep_sarvam), f"Routed experts must NOT be wrapped: {rep_sarvam}"
    ns["unwrap_and_fold_lora"](sarvam)
    snap_s = ns["backup_target_linear_weights_cpu"](sarvam, sarvam_targets)
    assert len(snap_s) == 10

    # Test _register_prefill_lm_head_guard on 3D cached prefill vs full-seq labels/use_cache=False vs 2D train
    sarvam.eval()
    h3d = torch.randn(3, 19, 16)
    with torch.no_grad():
        full_last = F.linear(h3d[:, -1:, :], sarvam.lm_head.weight).float()
        full_all = F.linear(h3d, sarvam.lm_head.weight).float()
        hooked_out = sarvam(h3d, use_cache=True)
        unhooked_labels = sarvam(h3d, labels=torch.zeros(3, 19, dtype=torch.long), use_cache=True)
        unhooked_nocache = sarvam(h3d, use_cache=False)
    assert hooked_out.shape == (3, 1, 64), f"Expected prefill sliced (3, 1, 64), got {hooked_out.shape}"
    assert torch.equal(hooked_out, full_last)
    assert unhooked_labels.shape == (3, 19, 64) and torch.equal(unhooked_labels, full_all), "labels!=None must NOT slice lm_head!"
    assert unhooked_nocache.shape == (3, 19, 64) and torch.equal(unhooked_nocache, full_all), "use_cache=False must NOT slice lm_head!"
    sarvam.train()
    h2d = torch.randn(11, 16, requires_grad=True)
    out2d = sarvam.lm_head(h2d)
    assert out2d.shape == (11, 64)
    out2d.sum().backward()
    assert h2d.grad is not None
    print("[PASS] 4/10 Sarvam-30B dotted LORA_TARGETS (0 routed experts) & guarded prefill lm_head VRAM hook verified")

    # 5. Verify _EMPTY_THINK_PREFIX, STOP_IDS union, and BOS left-truncation preservation
    env = Environment(extensions=["jinja2.ext.loopcontrols"])
    sarvam_tpl = env.from_string(
        "[@BOS@]\n"
        "{% for m in messages %}"
        "{% if m.role == 'system' %}<|start_of_turn|><|system|>\n{{ m.content }}<|end_of_turn|>\n"
        "{% elif m.role == 'user' %}<|start_of_turn|><|user|>\n{{ m.content }}"
        "{{ '<|nothink|>' if (enable_thinking is defined and not enable_thinking) else '' }}<|end_of_turn|>\n"
        "{% elif m.role == 'assistant' %}<|start_of_turn|><|assistant|>\n<think></think>\n{{ m.content }}<|end_of_turn|>\n"
        "{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}<|start_of_turn|><|assistant|>\n{% endif %}"
    )

    class MockTemplateTok:
        chat_template = "mock"
        bos_token_id = 2
        eos_token_id = 1
        pad_token_id = 0

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, **kw):
            return sarvam_tpl.render(messages=msgs, add_generation_prompt=add_generation_prompt, **kw)

        def __call__(self, text, add_special_tokens=False):
            ids = []
            if text.startswith("[@BOS@]"):
                ids.append(2)
                text = text[len("[@BOS@]") :]
            if text.strip() == "<|end_of_turn|>":
                return {"input_ids": [1]}
            ids.extend([10 + (ord(c) % 50) for c in text])
            return {"input_ids": ids}

        def convert_ids_to_tokens(self, idx):
            return {1: "<|end_of_turn|>", 2: "[@BOS@]"}.get(idx, f"tok_{idx}")

    ns_chat = {
        **ns,
        "tok": MockTemplateTok(),
        "model": g4,
        "CFG": ns["build_config"](
            "E13_unimax_clean_v1",
            {"MODEL_NAME": "sarvamai/sarvam-30b", "CHAT_TEMPLATE_KWARGS": {"enable_thinking": False}, "MAX_PROMPT_TOKENS": 32},
        ),
    }
    chat_part = c6[c6.index("HAS_CHAT_TEMPLATE =") : c6.index("def encode_train_examples")]
    exec(chat_part, ns_chat)
    assert ns_chat["_EMPTY_THINK_PREFIX"] == "<think></think>\n"
    rendered_p = ns_chat["render_chat"]([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}], answer=None)
    assert rendered_p.endswith("<|start_of_turn|><|assistant|>\n<think></think>\n")
    assert ns_chat["STOP_IDS"] == [1, 50, 106], f"Expected union STOP_IDS=[1, 50, 106], got {ns_chat['STOP_IDS']}"
    p_trunc = ns_chat["encode_prompt_ids"](
        {"id": "x1", "lang": "as", "region": "in", "category": "general", "question": "অসমৰ প্ৰধান উৎসৱ কি?"},
        ns_chat["CFG"],
        is_train=False,
    )
    assert len(p_trunc) == 32 and p_trunc[0] == 2, f"Expected BOS=2 preserved at index 0 after truncation, got {p_trunc[:4]}"
    print("[PASS] 5/8 _EMPTY_THINK_PREFIX, STOP_IDS union, and BOS left-truncation preservation verified")

    # 6. Verify _patch_sarvam_moe_experts exact bfloat16 forward + autograd equivalence vs upstream loop
    class SarvamMoEExperts(nn.ModuleList):
        def __init__(self, n_exp=8, d=16, inter=24, top_k=2):
            class _Exp(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.gate_proj = nn.Linear(d, inter, bias=False, dtype=torch.bfloat16)
                    self.up_proj = nn.Linear(d, inter, bias=False, dtype=torch.bfloat16)
                    self.down_proj = nn.Linear(inter, d, bias=False, dtype=torch.bfloat16)

                def forward(self, x, rw=None):
                    h = F.silu(self.gate_proj(x)) * self.up_proj(x)
                    out = F.linear(h.float(), self.down_proj.weight.float())
                    return (out * rw.unsqueeze(-1)).to(x.dtype) if rw is not None else out.to(x.dtype)

            super().__init__([_Exp() for _ in range(n_exp)])
            self.num_experts_per_tok = top_k

        def forward(self, hidden_states, top_k_index, top_k_weights):
            flat_topk_idx = top_k_index.view(-1)
            x = hidden_states.repeat_interleave(self.num_experts_per_tok, dim=0)
            y = torch.empty_like(x)
            for i, expert in enumerate(self):
                mask = flat_topk_idx == i
                if mask.any():
                    y[mask] = expert(x[mask], top_k_weights.reshape(-1)[mask])
            y = y.view(*top_k_weights.shape, -1).to(top_k_weights.dtype).sum(dim=1)
            return y.to(hidden_states.dtype)

    class _Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = SarvamMoEExperts(n_exp=8, d=16, inter=24, top_k=2)

    torch.manual_seed(2027)
    ref_holder = _Holder()
    fast_holder = _Holder()
    fast_holder.load_state_dict(ref_holder.state_dict())
    ref_holder.requires_grad_(False)
    fast_holder.requires_grad_(False)
    ns["_patch_sarvam_moe_experts"](fast_holder)
    assert hasattr(fast_holder.experts, "_orig_forward")

    # Edge cases: sparse routing (some experts 0 tokens), all-to-one routing, and mixed bfloat16 + float32 weights
    for topk_idx in [
        torch.tensor([[3, 0], [7, 3], [0, 3], [5, 7], [3, 5]], dtype=torch.long),
        torch.tensor([[2, 2], [2, 2], [2, 2]], dtype=torch.long),
    ]:
        ntok = topk_idx.size(0)
        x_ref = torch.randn(ntok, 16, dtype=torch.bfloat16, requires_grad=True)
        x_fast = x_ref.detach().clone().requires_grad_(True)
        w_rt = torch.softmax(torch.randn(ntok, 2, dtype=torch.float32), dim=-1)
        ref_holder.train()
        fast_holder.train()
        y_ref = ref_holder.experts(x_ref, topk_idx, w_rt)
        y_fast = fast_holder.experts(x_fast, topk_idx, w_rt)
        assert torch.equal(y_ref, y_fast), f"MoE forward mismatch: max_diff={(y_ref.float()-y_fast.float()).abs().max().item()}"
        g_out = torch.randn_like(y_ref)
        (y_ref * g_out).sum().backward()
        (y_fast * g_out).sum().backward()
        assert torch.allclose(x_ref.grad.float(), x_fast.grad.float(), atol=1e-2, rtol=1e-2)
    print("[PASS] 6/8 SarvamMoEExperts 1-sync sorted-token training patch bit-exact forward & autograd verified")

    # 7. Verify _assemble_multipart_llm_if_needed symlink assembly & missing-shard guard
    import shutil
    import tempfile

    res_part = c5[c5.index("def _assemble_multipart_llm_if_needed") : c5.index("MODEL_PATH = resolve_llm_path")]
    ns["shutil"] = shutil
    ns["os"] = __import__("os")
    exec(res_part, ns)
    with tempfile.TemporaryDirectory() as tmpd:
        rt = Path(tmpd)
        p1 = rt / "stage-sarvam-m-p1" / "sarvam-m-p1"
        p2 = rt / "stage-sarvam-m-p2" / "sarvam-m-p2"
        p1.mkdir(parents=True)
        p2.mkdir(parents=True)
        (p1 / "config.json").write_text('{"model_type": "mistral"}', encoding="utf-8")
        (p1 / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
            encoding="utf-8",
        )
        (p1 / "model-00001-of-00002.safetensors").write_bytes(b"shard1")
        # Missing shard 2 -> must raise AssertionError
        try:
            ns["_assemble_multipart_llm_if_needed"](p1, "sarvam-m", rt)
            raise AssertionError("Expected missing shard assertion!")
        except AssertionError as ae:
            assert "model-00002-of-00002.safetensors" in str(ae)
        # Present shard 2 -> must assemble cleanly
        (p2 / "model-00002-of-00002.safetensors").write_bytes(b"shard2")
        assembled = Path(ns["_assemble_multipart_llm_if_needed"](p1, "sarvam-m", rt))
        assert (assembled / "config.json").is_file()
        assert (assembled / "model-00001-of-00002.safetensors").read_bytes() == b"shard1"
        assert (assembled / "model-00002-of-00002.safetensors").read_bytes() == b"shard2"
        shutil.rmtree(assembled, ignore_errors=True)
    print("[PASS] 7/8 Multi-part offline LLM symlink assembly & missing-shard guard verified")

    # 8. Verify _NON_TEXT_LORA_BANS blocks nested vision/audio/connector modules
    assert not ns["_lora_target_match"]("model.vision_tower.encoder.layers.0.self_attn", "q_proj", ["q_proj"])
    assert not ns["_lora_target_match"]("model.multi_modal_projector", "up_proj", ["up_proj"])
    assert ns["_lora_target_match"]("model.language_model.layers.0.self_attn", "q_proj", ["q_proj"])
    print("[PASS] 8/10 _NON_TEXT_LORA_BANS guard verified")

    # 9. Verify Kaggle Hub 1-arg SarvamMoEMLP.forward(self, x) in _patch_sarvam_moe_experts (preventing Step-1 TypeError!)
    class _KaggleHubSarvamExperts(nn.ModuleList):
        def __init__(self, n_exp=8, d=16, inter=24, top_k=2):
            class _Exp1Arg(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.gate_proj = nn.Linear(d, inter, bias=False, dtype=torch.bfloat16)
                    self.up_proj = nn.Linear(d, inter, bias=False, dtype=torch.bfloat16)
                    self.down_proj = nn.Linear(inter, d, bias=False, dtype=torch.bfloat16)

                def forward(self, x):  # EXACT 1-arg signature shipped in lopure/sarvam-30b/transformers/fp16-native/1
                    return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

            super().__init__([_Exp1Arg() for _ in range(n_exp)])
            self.num_experts_per_tok = top_k

        def forward(self, hidden_states, top_k_index, top_k_weights):
            flat_topk_idx = top_k_index.view(-1)
            x = hidden_states.repeat_interleave(self.num_experts_per_tok, dim=0)
            y = torch.empty_like(x)
            for i, expert in enumerate(self):
                mask = flat_topk_idx == i
                if mask.any():
                    y[mask] = expert(x[mask])
            y = (y.view(*top_k_weights.shape, -1).to(top_k_weights.dtype) * top_k_weights.unsqueeze(-1)).sum(dim=1)
            return y.to(hidden_states.dtype)

    _KaggleHubSarvamExperts.__name__ = "SarvamMoEExperts"

    class _Holder1Arg(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = _KaggleHubSarvamExperts(n_exp=8, d=16, inter=24, top_k=2)

    torch.manual_seed(3031)
    ref_1arg = _Holder1Arg()
    fast_1arg = _Holder1Arg()
    fast_1arg.load_state_dict(ref_1arg.state_dict())
    ns["_patch_sarvam_moe_experts"](fast_1arg)
    assert hasattr(fast_1arg.experts, "_orig_forward")
    for topk_idx in [
        torch.tensor([[3, 0], [7, 3], [0, 3], [5, 7], [3, 5]], dtype=torch.long),
        torch.tensor([[4, 4], [4, 4]], dtype=torch.long),
    ]:
        ntok = topk_idx.size(0)
        x_r = torch.randn(ntok, 16, dtype=torch.bfloat16, requires_grad=True)
        x_f = x_r.detach().clone().requires_grad_(True)
        w_rt = torch.softmax(torch.randn(ntok, 2, dtype=torch.float32), dim=-1)
        ref_1arg.train()
        fast_1arg.train()
        y_r = ref_1arg.experts(x_r, topk_idx, w_rt)
        y_f = fast_1arg.experts(x_f, topk_idx, w_rt)
        assert torch.equal(y_r, y_f), f"1-arg Kaggle Hub MoE mismatch: {(y_r.float()-y_f.float()).abs().max().item()}"
        g_o = torch.randn_like(y_r)
        (y_r * g_o).sum().backward()
        (y_f * g_o).sum().backward()
        assert torch.allclose(x_r.grad.float(), x_f.grad.float(), atol=1e-2, rtol=1e-2)
    print("[PASS] 9/10 Kaggle Hub 1-arg SarvamMoEMLP.forward(self, x) sorted-token dispatch verified")

    # 10. Verify _repair_rotary_buffers (zeroed inv_freq + meta original_inv_freq) and _set_model_use_cache / STOP_IDS
    class _BrokenRotary(nn.Module):
        def __init__(self, dim=8, base=8_000_000.0):
            super().__init__()
            self.rope_type = "default"
            self.config = types.SimpleNamespace(rope_theta=base, head_dim=dim)
            self.register_buffer("inv_freq", torch.zeros(dim // 2, dtype=torch.float32), persistent=False)
            # Simulate meta-device plain attribute left behind by custom __init__ without super()._init_weights
            self.original_inv_freq = torch.empty(dim // 2, device="meta", dtype=torch.float32)
            self.attention_scaling = 0.0

        @staticmethod
        def compute_default_rope_parameters(config=None, device=None, seq_len=None):
            dim = config.head_dim
            inv = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
            return inv, 1.0

    class _RotaryWrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.rotary_emb = _BrokenRotary()

    rw_mod = _RotaryWrap()
    assert rw_mod.rotary_emb.original_inv_freq.is_meta
    ns["_repair_rotary_buffers"](rw_mod)
    ref_inv, _ = _BrokenRotary.compute_default_rope_parameters(rw_mod.rotary_emb.config)
    assert torch.allclose(rw_mod.rotary_emb.inv_freq, ref_inv)
    assert not rw_mod.rotary_emb.original_inv_freq.is_meta
    assert "original_inv_freq" in rw_mod.rotary_emb._buffers
    assert rw_mod.rotary_emb.attention_scaling == 1.0

    dummy_vlm = types.SimpleNamespace(
        config=types.SimpleNamespace(use_cache=False, eos_token_id=1, text_config=types.SimpleNamespace(use_cache=False, eos_token_id=106)),
        generation_config=types.SimpleNamespace(use_cache=False, eos_token_id=26),
    )
    ns["_set_model_use_cache"](dummy_vlm, True)
    assert dummy_vlm.config.use_cache is True and dummy_vlm.config.text_config.use_cache is True and dummy_vlm.generation_config.use_cache is True
    ns["_set_model_use_cache"](dummy_vlm, False)
    assert dummy_vlm.config.use_cache is False and dummy_vlm.config.text_config.use_cache is False and dummy_vlm.generation_config.use_cache is False

    ns_stops = {**ns_chat, "model": dummy_vlm}
    exec(chat_part, ns_stops)
    assert ns_stops["STOP_IDS"] == [1, 26, 106], f"Expected STOP_IDS=[1, 26, 106] across config+text_config+gen_config, got {ns_stops['STOP_IDS']}"
    print("[PASS] 10/12 _repair_rotary_buffers, _set_model_use_cache, and multi-config STOP_IDS union verified")

    # 11. Verify real Cell-6 _neft_hook scales by embed_scale on Gemma-3/Gemma-4 ScaledWordEmbedding in bfloat16
    neft_src = c6[c6.index("    neft_handles = []") : c6.index("    train_examples = encode_train_examples")]
    neft_block = "\n".join(ln[4:] if ln.startswith("    ") else ln for ln in neft_src.splitlines())

    class _ScaledWordEmb(nn.Embedding):
        def __init__(self, num_embeddings, embedding_dim, padding_idx, embed_scale):
            super().__init__(num_embeddings, embedding_dim, padding_idx)
            self.scalar_embed_scale = embed_scale
            self.register_buffer("embed_scale", torch.tensor(embed_scale), persistent=False)

        def forward(self, input_ids):
            return super().forward(input_ids) * self.embed_scale.to(self.weight.dtype)

    class _EmbWrap(nn.Module):
        def __init__(self, emb):
            super().__init__()
            self.emb = emb

        def get_input_embeddings(self):
            return self.emb

    torch.manual_seed(77)
    g4_emb = _ScaledWordEmb(128, 5376, 0, embed_scale=5376 ** 0.5).to(torch.bfloat16)
    nn.init.normal_(g4_emb.weight, 0.0, 0.02)
    q_emb = nn.Embedding(128, 5120, 0).to(torch.bfloat16)
    nn.init.normal_(q_emb.weight, 0.0, 0.02)

    for tag_e, emb_mod in [("gemma4_scaled", g4_emb), ("qwen_unscaled", q_emb)]:
        wrap_e = _EmbWrap(emb_mod)
        wrap_e.eval()
        x_in_e = torch.randint(4, 120, (2, 256))
        clean_out = wrap_e.emb(x_in_e).clone()
        ns_neft = {
            **ns,
            "CFG": {"METHOD": "neftune", "NEFT_ALPHA": 5.0},
            "model": wrap_e,
        }
        exec(neft_block, ns_neft)
        wrap_e.train()
        noisy_out = wrap_e.emb(x_in_e)
        for h in ns_neft["neft_handles"]:
            h.remove()
        rel_std = float((noisy_out.float() - clean_out.float()).std() / clean_out.float().std())
        frac_chg = float((noisy_out != clean_out).float().mean().item())
        assert 0.06 < rel_std < 0.16, f"{tag_e} NEFTune rel_std out of expected ~0.11 range: {rel_std:.5f}"
        assert frac_chg > 0.90, f"{tag_e} NEFTune bf16 rounding killed perturbation: frac_chg={frac_chg:.4f}"
    print("[PASS] 11/12 Real Cell-6 _neft_hook verified on Gemma-3/4 ScaledWordEmbedding & unscaled Embedding in bfloat16")

    # 12. Verify _THOUGHT_END_IDS + _decode_gen_ids strips special=True <channel|> thought prefix & STOP_IDS tail
    class _Gemma4SpecialTok:
        chat_template = None
        bos_token_id = 2
        eos_token_id = 1
        pad_token_id = 0
        unk_token_id = 3
        _special = {0, 1, 2, 3, 98, 100, 101, 105, 106}
        _vocab = {"<|channel>": 100, "<channel|>": 101, "<turn|>": 106}

        def convert_tokens_to_ids(self, t):
            return self._vocab.get(t, 3)

        def convert_ids_to_tokens(self, i):
            return {1: "<eos>", 100: "<|channel>", 101: "<channel|>", 106: "<turn|>"}.get(i, f"c_{i}")

        def __call__(self, text, add_special_tokens=False):
            if text in self._vocab:
                return {"input_ids": [self._vocab[text]]}
            return {"input_ids": [200 + ord(c) for c in text]}

        def decode(self, ids, skip_special_tokens=True):
            chars = [chr(int(i) - 200) for i in ids if (not skip_special_tokens or int(i) not in self._special) and int(i) >= 200]
            return "".join(chars)

    g4_tok_mock = _Gemma4SpecialTok()
    ns_g4_dec = {
        **ns,
        "tok": g4_tok_mock,
        "model": g4,
        "CFG": ns["build_config"]("E13_unimax_clean_v1", {"MODEL_NAME": "google/gemma-4-31B-it"}),
    }
    exec(chat_part, ns_g4_dec)
    assert 101 in ns_g4_dec["_THOUGHT_END_IDS"], f"Expected <channel|> (101) in _THOUGHT_END_IDS, got {ns_g4_dec['_THOUGHT_END_IDS']}"
    dec_fn_src = c7[c7.index("def _decode_gen_ids") : c7.index("@torch.no_grad()\ndef generate_shard")]
    exec(dec_fn_src, ns_g4_dec)
    raw_seq = torch.tensor(
        [100] + g4_tok_mock("thought\nLet me think.")["input_ids"] + [101] + g4_tok_mock("বিহু।")["input_ids"] + [106] + g4_tok_mock("TRAILING_JUNK")["input_ids"]
    )
    # Without _decode_gen_ids, skip_special_tokens=True deletes 100 & 101 and leaks 'thought\nLet me think.'!
    assert g4_tok_mock.decode(raw_seq.tolist(), skip_special_tokens=True).startswith("thought\nLet me think.")
    assert ns_g4_dec["_decode_gen_ids"](raw_seq) == "বিহু।"
    print("[PASS] 12/12 Gemma-4 special=True <channel|> (id=101) & STOP_IDS token-level decode hygiene verified")


if __name__ == "__main__":
    test_multi_arch()
    print("\nALL MULTI-ARCHITECTURE COMPATIBILITY TESTS PASSED SUCCESSFULLY!")
