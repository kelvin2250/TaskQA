"""Unit & integration tests for `tools/prepare_w6_phase2_adapters.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import kaggle_run as kr  # noqa: E402
import prepare_w6_phase2_adapters as pw  # noqa: E402


# ----------------------------------------------------------------------------- helpers
def _make_lora_state(
    seed: int,
    rank: int = 32,
    d_in: int = 256,
    d_out: int = 256,
    n_layers: int = 4,
    *,
    lori_orth: bool = False,
    dtype: torch.dtype = torch.float32,
    key_prefix: str = "model.layers",
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    state: dict[str, torch.Tensor] = {}
    for idx in range(n_layers):
        base = f"{key_prefix}.{idx}.self_attn.q_proj"
        if lori_orth:
            a = torch.empty(rank, d_in, dtype=torch.float32)
            # Deterministic orthogonal matrix using seeded Gaussian QR
            raw = torch.randn(d_in, rank, generator=g, dtype=torch.float32)
            q, _ = torch.linalg.qr(raw, mode="reduced")
            a.copy_(q.T)
        else:
            a = torch.randn(rank, d_in, generator=g, dtype=torch.float32) * 0.05
        b = torch.randn(d_out, rank, generator=g, dtype=torch.float32) * 0.05
        state[f"{base}.lora_A"] = a.to(dtype).contiguous()
        state[f"{base}.lora_B"] = b.to(dtype).contiguous()
    return state


def _write_fake_queue(queue_path: Path, backbone: str) -> None:
    spec = pw.BACKBONE_SPECS[backbone]
    stems = [a.stem for a in spec.adapters]
    jobs: list[dict[str, Any]] = [
        {
            "id": spec.m5_job_id,
            "datasets": [spec.dataset_slug],
            "set": {
                "MERGE_SWEEP_SPECS": [
                    {"name": "s1337_control", "adapters": [stems[0]]},
                    {"name": "trackA_4way", "adapters": stems[:4]},
                    {"name": "trackB_5way", "adapters": stems},
                ]
            },
        },
        {
            "id": spec.m6_job_id,
            "datasets": [spec.dataset_slug],
            "set": {"INIT_MERGE_SPEC": {"adapters": stems[:4]}},
        },
        {
            "id": spec.m7_job_ids[0],
            "datasets": [spec.dataset_slug],
            "set": {"INIT_MERGE_SPEC": {"adapters": stems[:4]}},
        },
        {
            "id": spec.m7_job_ids[1],
            "datasets": [spec.dataset_slug],
            "set": {"MERGE_ADAPTERS": stems},
        },
    ]
    for adp in spec.adapters:
        jobs.append({"id": adp.job_id, "experiment": adp.experiment, "name": adp.run_name})
    queue_path.write_text(json.dumps({"jobs": jobs}, indent=2), encoding="utf-8")


def _write_budget_ledger(budget_path: Path, cap_h: float = 60.0) -> dict[str, Any]:
    data = {
        "allowed_accounts": ["acc8", "acc9", "acc14"],
        "hard_stop_new_gpu_hours": cap_h,
        "baseline_used_h": {"acc8": 2.4, "acc9": 3.83, "acc14": 3.49},
        "baseline_total_used_h": 9.72,
        "latest_check": {
            "total_used_h": 10.92,
            "total_new_spent_h": 1.2,
            "budget_left_h": 58.8,
            "per_account": {
                "acc8": {"used_h": 3.05, "new_spent_h": 0.65, "left_h": 26.95},
                "acc9": {"used_h": 4.31, "new_spent_h": 0.48, "left_h": 25.69},
                "acc14": {"used_h": 3.56, "new_spent_h": 0.07, "left_h": 26.44},
            },
        },
    }
    budget_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


# ----------------------------------------------------------------------------- 1. Queue & spec validation
@pytest.mark.parametrize(
    ("backbone", "expected_slug", "expected_files"),
    [
        (
            "kru12b",
            "blp27-w6-kru12b-adapters",
            [
                "w5x3_krutrim2_12b.safetensors",
                "w6m2a_kru_s2027.safetensors",
                "w6m3a_kru_s3407.safetensors",
                "w6m4a_kru_s4099.safetensors",
                "w6m3bs1_kru_s5150.safetensors",
            ],
        ),
        (
            "min14b",
            "blp27-w6-min14b-adapters",
            [
                "w5x2_ministral3_14b.safetensors",
                "w6m2b_min_s2027.safetensors",
                "w6m3c_min_s3407.safetensors",
                "w6m4b_min_s4099.safetensors",
                "w6m3bs2_min_s5150.safetensors",
            ],
        ),
    ],
)
def test_real_queue_cross_validation_both_backbones(
    backbone: str,
    expected_slug: str,
    expected_files: list[str],
) -> None:
    spec = pw.BACKBONE_SPECS[backbone]
    assert spec.dataset_slug == expected_slug
    assert [a.filename for a in spec.adapters] == expected_files
    errors = pw.validate_spec_against_queue(spec, ROOT / "kaggle" / "queue.json")
    assert errors == [], f"Queue cross-check errors for {backbone}: {errors}"


def test_queue_cross_validation_detects_mismatches(tmp_path: Path) -> None:
    spec = pw.BACKBONE_SPECS["kru12b"]
    bad_queue = tmp_path / "queue.json"
    bad_queue.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "id": spec.m5_job_id,
                        "datasets": ["wrong-dataset-slug"],
                        "set": {"MERGE_SWEEP_SPECS": [{"adapters": ["w5x3_krutrim2_12b", "unknown_stem"]}]},
                    },
                    {"id": "W6-M2a-kru12b-refurb-s2027", "experiment": "WRONG_EXP", "name": "wrong_name"},
                ]
            }
        ),
        encoding="utf-8",
    )
    errors = pw.validate_spec_against_queue(spec, bad_queue)
    joined = "\n".join(errors)
    assert "missing 'blp27-w6-kru12b-adapters'" in joined
    assert "unknown_stem" in joined
    assert "experiment mismatch" in joined
    assert "name mismatch" in joined
    assert spec.m6_job_id in joined


# ----------------------------------------------------------------------------- 2. Registry resolution
def test_resolve_registry_entry_priority_and_smoke_exclusion() -> None:
    entries = [
        # Smoke run with same exp/name should be ignored
        {
            "kernel_id": "u8/taskqa-e19-smoke",
            "account": "acc8",
            "experiment": "E19_m2_stub_refurb_sft",
            "name": "w6m2akrus2027",
            "status": "complete",
            "overrides": {"RUN_MODE": "smoke"},
            "pushed_at": "2026-12-08T09:00:00",
            "dev": {"BS_F1": 65.0, "run_mode": "smoke"},
        },
        # Older completed entry marked status="complete"
        {
            "kernel_id": "u8/taskqa-e19-old",
            "account": "acc8",
            "experiment": "E19_m2_stub_refurb_sft",
            "name": "w6m2akrus2027",
            "status": "complete",
            "pushed_at": "2026-12-08T01:00:00",
            "fetched_to": "runs/kaggle/old",
            "dev": {"BS_F1": 58.8, "run_mode": "full"},
        },
        # Newer scheduler-completed entry (status still "queued" but has dev & fetched_to!)
        {
            "kernel_id": "u9/taskqa-e19-new",
            "account": "acc9",
            "experiment": "E19_m2_stub_refurb_sft",
            "name": "w6m2akrus2027",
            "status": "queued",
            "pushed_at": "2026-12-08T04:00:00",
            "fetched_to": "runs/kaggle/new",
            "dev": {"BS_F1": 59.4, "run_mode": "full"},
        },
        # Even newer failed retry should NOT beat the completed run!
        {
            "kernel_id": "u14/taskqa-e19-err",
            "account": "acc14",
            "experiment": "E19_m2_stub_refurb_sft",
            "name": "w6m2akrus2027",
            "status": "error",
            "pushed_at": "2026-12-08T06:00:00",
        },
    ]
    picked = pw.resolve_registry_entry(entries, "E19_m2_stub_refurb_sft", "w6m2akrus2027", preferred_accounts=["acc8", "acc9", "acc14"])
    assert picked is not None
    assert picked["kernel_id"] == "u9/taskqa-e19-new"
    assert pw.entry_is_completed(picked) is True


def test_resolve_adapter_plan_w5_fallback_and_live_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = pw.BACKBONE_SPECS["kru12b"]
    staging_root = tmp_path / "staging"
    # Intentionally DO NOT create blp27-w5-adapters/w5x3_krutrim2_12b.safetensors -> must fall back to registry!
    entries = [
        {
            "kernel_id": "hieuho669/taskqa-e13-unimax-clean-v1-w5x3kru212b",
            "account": "acc6",
            "experiment": "E13_unimax_clean_v1",
            "name": "w5x3kru212b",
            "status": "queued",
            "pushed_at": "2026-12-06T21:56:47",
            "dev": {"BS_F1": 58.96, "run_mode": "full"},
        },
        {
            "kernel_id": "u8/taskqa-m2",
            "account": "acc8",
            "experiment": "E19_m2_stub_refurb_sft",
            "name": "w6m2akrus2027",
            "status": "running",
            "pushed_at": "2026-12-08T02:00:00",
        },
        {
            "kernel_id": "u9/taskqa-m3",
            "account": "acc9",
            "experiment": "E20_m3_clean_bridge_lori",
            "name": "w6m3akrus3407",
            "status": "running",
            "pushed_at": "2026-12-08T02:00:00",
        },
        {
            "kernel_id": "u14/taskqa-m4",
            "account": "acc14",
            "experiment": "E23_m4_bgem3_retrobust",
            "name": "w6m4akrus4099",
            "status": "queued",
            "pushed_at": "2026-12-08T02:00:00",
        },
    ]

    live_map = {
        "u8/taskqa-m2": "complete",
        "u9/taskqa-m3": "running",
        "u14/taskqa-m4": "error",
    }
    monkeypatch.setattr(kr, "kernel_status", lambda e: live_map[e["kernel_id"]])

    plan = pw.resolve_adapter_plan(spec, entries, staging_root, preferred_accounts=["acc8", "acc9", "acc14"], check_live_status=True)
    by_role = {x["role"]: x for x in plan}
    assert by_role["s1337"]["ready"] is True and by_role["s1337"]["source_mode"] == "registry_fallback"
    assert by_role["s2027"]["ready"] is True and "READY_LIVE" in by_role["s2027"]["status_note"]
    assert by_role["s3407"]["ready"] is False and by_role["s3407"]["source_mode"] == "registry_pending"
    assert by_role["s4099"]["ready"] is False and by_role["s4099"]["source_mode"] == "registry_failed"
    assert by_role["s5150"]["ready"] is False and by_role["s5150"]["source_mode"] == "missing"


# ----------------------------------------------------------------------------- 3. Download selection & collection
def test_select_downloaded_adapter_file_variants(tmp_path: Path) -> None:
    # 1) Empty dir -> FileNotFoundError
    d_empty = tmp_path / "empty"
    d_empty.mkdir()
    with pytest.raises(FileNotFoundError):
        pw.select_downloaded_adapter_file(d_empty, "u/k1")

    # 2) Zero-byte file -> FileNotFoundError
    d_zero = tmp_path / "zero"
    d_zero.mkdir()
    (d_zero / "lora.safetensors").write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        pw.select_downloaded_adapter_file(d_zero, "u/k2")

    # 3) Prefers best_model/lora.safetensors over _trained_adapter/lora.safetensors
    d_both = tmp_path / "both"
    (d_both / "_trained_adapter").mkdir(parents=True)
    (d_both / "taskqa_runs" / "r1" / "best_model").mkdir(parents=True)
    (d_both / "_trained_adapter" / "lora.safetensors").write_bytes(b"temp")
    canon = d_both / "taskqa_runs" / "r1" / "best_model" / "lora.safetensors"
    canon.write_bytes(b"canonical")
    assert pw.select_downloaded_adapter_file(d_both, "u/k3") == canon

    # 4) Ambiguous multiple non-temp safetensors -> RuntimeError
    d_amb = tmp_path / "amb"
    d_amb.mkdir()
    (d_amb / "a.safetensors").write_bytes(b"111")
    (d_amb / "b.safetensors").write_bytes(b"222")
    with pytest.raises(RuntimeError, match="Ambiguous"):
        pw.select_downloaded_adapter_file(d_amb, "u/k4")


def test_collect_adapters_downloads_caches_and_rejects_stray(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = pw.BACKBONE_SPECS["kru12b"]
    staging_root = tmp_path / "staging"
    w5_dir = staging_root / "blp27-w5-adapters"
    w5_dir.mkdir(parents=True)
    save_file(_make_lora_state(1337, rank=8, d_in=64, d_out=64, n_layers=2), str(w5_dir / "w5x3_krutrim2_12b.safetensors"))

    entries = [
        {
            "kernel_id": f"user_{idx}/taskqa-{adp.run_name}",
            "account": acc,
            "experiment": adp.experiment,
            "name": adp.run_name,
            "status": "queued",
            "pushed_at": f"2026-12-08T0{idx}:00:00",
            "dev": {"BS_F1": 59.0 + idx * 0.1, "run_mode": "full"},
        }
        for idx, (adp, acc) in enumerate(zip(spec.adapters[1:], ["acc8", "acc9", "acc14", "acc14"]), start=1)
    ]

    fake_accounts = {
        "acc8": {"username": "user_1", "token": "t8", "token_kind": "api_token"},
        "acc9": {"username": "user_2", "token": "t9", "token_kind": "api_token"},
        "acc14": {"username": "user_3", "token": "t14", "token_kind": "api_token"},
    }
    monkeypatch.setattr(kr, "account", lambda alias: fake_accounts[alias])

    dl_calls: list[tuple[str, tuple[str, ...]]] = []

    def fake_kaggle(acc: dict[str, str], *args: str, check: bool = True) -> str:
        dl_calls.append((acc["username"], args))
        assert args[0:2] == ("kernels", "output")
        assert "--file-pattern" in args
        fp_idx = args.index("--file-pattern")
        assert args[fp_idx + 1] == pw.SAFETENSORS_FILE_PATTERN
        out_dir = Path(args[args.index("-p") + 1])
        run_best = out_dir / "taskqa_runs" / "20261208_run" / "best_model"
        run_best.mkdir(parents=True, exist_ok=True)
        seed_val = 2000 + len(dl_calls) * 100
        save_file(_make_lora_state(seed_val, rank=8, d_in=64, d_out=64, n_layers=2), str(run_best / "lora.safetensors"))
        return "Downloaded lora.safetensors"

    monkeypatch.setattr(kr, "kaggle", fake_kaggle)

    plan = pw.resolve_adapter_plan(spec, entries, staging_root, preferred_accounts=["acc8", "acc9", "acc14"])
    collected, prov = pw.collect_adapters(spec, plan, staging_root)
    assert len(dl_calls) == 4  # s1337 came from local blp27-w5-adapters!
    assert list(collected.keys()) == [a.stem for a in spec.adapters]
    for adp in spec.adapters:
        assert (staging_root / spec.dataset_slug / adp.filename).is_file()

    # Write manifest -> second collect without force_download should hit cache (0 new downloads)
    audit = pw.audit_adapters_rank_and_grassmann(collected, expected_rank=8, device="cpu")
    pw.write_manifest(staging_root / spec.dataset_slug, spec, prov, audit)
    dl_calls.clear()
    pw.collect_adapters(spec, plan, staging_root, force_download=False)
    assert len(dl_calls) == 0

    # force_download=True should re-download all 4 registry adapters
    pw.collect_adapters(spec, plan, staging_root, force_download=True)
    assert len(dl_calls) == 4

    # Stray safetensors file in staging dir must fail validation!
    (staging_root / spec.dataset_slug / "stray_old.safetensors").write_bytes(b"junk")
    with pytest.raises(pw.AdapterValidationError, match="Unexpected extra"):
        pw.collect_adapters(spec, plan, staging_root, skip_download=True)


# ----------------------------------------------------------------------------- 4. Grassmann & rank audit
def test_grassmann_5x5_orthogonal_pass_and_lori_detection(tmp_path: Path) -> None:
    stems = ["w5x3_krutrim2_12b", "w6m2a_kru_s2027", "w6m3a_kru_s3407", "w6m4a_kru_s4099", "w6m3bs1_kru_s5150"]
    seeds = [1337, 2027, 3407, 4099, 5150]
    paths: dict[str, Path] = {}
    for stem, sd in zip(stems, seeds):
        p = tmp_path / f"{stem}.safetensors"
        st = _make_lora_state(
            sd,
            rank=16,
            d_in=384,
            d_out=384,
            n_layers=6,
            lori_orth=(sd == 3407),
            dtype=(torch.bfloat16 if sd == 4099 else torch.float32),
        )
        save_file(st, str(p))
        paths[stem] = p

    rep = pw.audit_adapters_rank_and_grassmann(paths, expected_rank=16, max_overlap_warn=0.15, device="cpu")
    assert rep["passed_m5_orthogonality"] is True
    assert rep["exceeding_pairs"] == []
    assert rep["duplicate_sha256_groups"] == []
    assert rep["n_layers_audited"] == 6 and rep["n_layers_total"] == 6
    assert rep["max_offdiag"] < 0.15
    assert rep["per_adapter"]["w6m3a_kru_s3407"]["lora_A_orthonormal"] is True
    assert rep["per_adapter"]["w5x3_krutrim2_12b"]["lora_A_orthonormal"] is False

    mat = rep["mean_overlap"]
    assert len(mat) == 5 and all(len(r) == 5 for r in mat)
    for i in range(5):
        assert abs(mat[i][i] - 1.0) < 1e-5
        for j in range(5):
            assert abs(mat[i][j] - mat[j][i]) < 1e-5

    txt = pw.format_grassmann_report(rep)
    assert "PASS [M5 Orthogonality]" in txt
    assert "[LoRI-orthA]" in txt
    for s in stems:
        assert s in txt


def test_grassmann_warns_above_15pct_threshold_and_duplicate_detection(tmp_path: Path) -> None:
    stems = ["s1337", "s2027", "s3407", "s4099", "s5150"]
    paths: dict[str, Path] = {}
    base_state = _make_lora_state(1337, rank=16, d_in=384, d_out=384, n_layers=4)
    save_file(base_state, str(tmp_path / "s1337.safetensors"))
    paths["s1337"] = tmp_path / "s1337.safetensors"

    for stem, sd in [("s2027", 2027), ("s3407", 3407), ("s4099", 4099)]:
        p = tmp_path / f"{stem}.safetensors"
        save_file(_make_lora_state(sd, rank=16, d_in=384, d_out=384, n_layers=4), str(p))
        paths[stem] = p

    # Construct s5150 sharing 50% of s1337's subspace (~50% Grassmann overlap > 15%!)
    indep_state = _make_lora_state(5150, rank=16, d_in=384, d_out=384, n_layers=4)
    half_collinear: dict[str, torch.Tensor] = {}
    for k in base_state:
        if k.endswith("lora_A"):
            half_collinear[k] = torch.cat([base_state[k][:8], indep_state[k][8:]], dim=0).contiguous()
        else:
            half_collinear[k] = torch.cat([base_state[k][:, :8], indep_state[k][:, 8:]], dim=1).contiguous()
    p5 = tmp_path / "s5150.safetensors"
    save_file(half_collinear, str(p5))
    paths["s5150"] = p5

    rep = pw.audit_adapters_rank_and_grassmann(paths, expected_rank=16, max_overlap_warn=0.15, device="cpu")
    assert rep["passed_m5_orthogonality"] is False
    assert len(rep["exceeding_pairs"]) == 1
    assert rep["exceeding_pairs"][0]["pair"] == ["s1337", "s5150"]
    assert 0.35 < rep["exceeding_pairs"][0]["mean_overlap"] < 0.70

    txt = pw.format_grassmann_report(rep)
    assert "WARNING [M5 KILL CRITERION]" in txt
    assert "s1337 vs s5150" in txt
    assert "!" in txt

    # Exact duplicate checkpoint triggers both 100% Grassmann and duplicate SHA-256 warning
    p_dup = tmp_path / "s5150_dup.safetensors"
    save_file(base_state, str(p_dup))
    rep_dup = pw.audit_adapters_rank_and_grassmann({"s1337": paths["s1337"], "s5150": p_dup}, expected_rank=16, device="cpu")
    assert abs(rep_dup["max_offdiag"] - 1.0) < 1e-4
    assert rep_dup["duplicate_sha256_groups"] == [["s1337", "s5150"]]
    assert "WARNING [DUPLICATE CHECKPOINT]" in pw.format_grassmann_report(rep_dup)


def test_grassmann_parity_with_notebook_implementation(tmp_path: Path) -> None:
    """Prove exact mathematical parity with `compute_grassmann_overlap_matrix` in `taskqa_llm.ipynb`."""
    nb = json.loads((ROOT / "taskqa_llm.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    target_cell = next(c for c in cells if "def compute_grassmann_overlap_matrix" in c)
    snippet = target_cell[target_cell.index("def _qr_svd_lowrank") : target_cell.index("def find_adapter_file")]
    ns: dict[str, Any] = {
        "torch": torch,
        "np": __import__("numpy"),
        "math": __import__("math"),
        "time": __import__("time"),
        "Path": Path,
        "DEVICE": torch.device("cpu"),
    }
    exec(snippet, ns)

    state_map: dict[str, dict[str, torch.Tensor]] = {}
    paths: dict[str, Path] = {}
    for sd in (1337, 2027, 3407):
        nm = f"adp_{sd}"
        st = _make_lora_state(sd, rank=12, d_in=192, d_out=160, n_layers=8)
        state_map[nm] = st
        p = tmp_path / f"{nm}.safetensors"
        save_file(st, str(p))
        paths[nm] = p

    nb_rep = ns["compute_grassmann_overlap_matrix"](state_map, max_layers=4)
    pw_rep = pw.audit_adapters_rank_and_grassmann(paths, expected_rank=12, max_layers=4, device="cpu")

    assert nb_rep["n_layers"] == pw_rep["n_layers_audited"] == 4
    assert abs(nb_rep["max_offdiag"] - pw_rep["max_offdiag"]) < 1e-4
    for i in range(3):
        for j in range(3):
            assert abs(nb_rep["mean_overlap"][i][j] - pw_rep["mean_overlap"][i][j]) < 1e-4
            assert abs(nb_rep["right_overlap"][i][j] - pw_rep["right_overlap"][i][j]) < 1e-4


def test_rank_and_integrity_validation_failures_and_edge_cases(tmp_path: Path) -> None:
    good = _make_lora_state(1337, rank=16, d_in=64, d_out=64, n_layers=2)
    p_good = tmp_path / "good.safetensors"
    save_file(good, str(p_good))

    # 1. Wrong rank (8 vs expected 16)
    p_rank = tmp_path / "bad_rank.safetensors"
    save_file(_make_lora_state(2027, rank=8, d_in=64, d_out=64, n_layers=2), str(p_rank))
    with pytest.raises(pw.AdapterValidationError, match="expected_rank=16"):
        pw.audit_adapters_rank_and_grassmann({"good": p_good, "bad": p_rank}, expected_rank=16, device="cpu")

    # 2. Mismatched layer keys (e.g., kru12b vs min14b prefix)
    p_keys = tmp_path / "bad_keys.safetensors"
    save_file(_make_lora_state(2027, rank=16, d_in=64, d_out=64, n_layers=2, key_prefix="model.language_model.layers"), str(p_keys))
    with pytest.raises(pw.AdapterValidationError, match="Layer key set differs"):
        pw.audit_adapters_rank_and_grassmann({"good": p_good, "bad": p_keys}, expected_rank=16, device="cpu")

    # 3. Mismatched (d_out, d_in) shapes
    p_shape = tmp_path / "bad_shape.safetensors"
    save_file(_make_lora_state(2027, rank=16, d_in=128, d_out=64, n_layers=2), str(p_shape))
    with pytest.raises(pw.AdapterValidationError, match="shape mismatch"):
        pw.audit_adapters_rank_and_grassmann({"good": p_good, "bad": p_shape}, expected_rank=16, device="cpu")

    # 4. NaN weights
    nan_st = {k: v.clone() for k, v in good.items()}
    nan_st["model.layers.0.self_attn.q_proj.lora_B"][0, 0] = float("nan")
    p_nan = tmp_path / "nan.safetensors"
    save_file(nan_st, str(p_nan))
    with pytest.raises(pw.AdapterValidationError, match="Non-finite"):
        pw.audit_adapters_rank_and_grassmann({"nan": p_nan}, expected_rank=16, device="cpu")

    # 5. All-zero lora_B (untrained / dead adapter)
    zero_b = {k: (torch.zeros_like(v) if k.endswith("lora_B") else v.clone()) for k, v in good.items()}
    p_zero = tmp_path / "zero_b.safetensors"
    save_file(zero_b, str(p_zero))
    with pytest.raises(pw.AdapterValidationError, match="identically zero"):
        pw.audit_adapters_rank_and_grassmann({"zero": p_zero}, expected_rank=16, device="cpu")

    # 6. Missing lora_B pair
    missing_b = {k: v for k, v in good.items() if not k.endswith("0.self_attn.q_proj.lora_B")}
    p_miss = tmp_path / "missing_b.safetensors"
    save_file(missing_b, str(p_miss))
    with pytest.raises(pw.AdapterValidationError, match="Missing 1 matching lora_B"):
        pw.audit_adapters_rank_and_grassmann({"miss": p_miss}, expected_rank=16, device="cpu")

    # 7. Corrupted non-safetensors file
    p_corrupt = tmp_path / "corrupt.safetensors"
    p_corrupt.write_bytes(b"<html>404 not found</html>")
    with pytest.raises(pw.AdapterValidationError, match="Failed reading safetensors"):
        pw.audit_adapters_rank_and_grassmann({"corrupt": p_corrupt}, expected_rank=16, device="cpu")

    # 8. Rank-deficient (effective rank = 6 inside nominal rank 16) + zero lora_A in layer 0
    lowr = {k: v.clone() for k, v in good.items()}
    for k in lowr:
        if k.endswith("lora_B"):
            lowr[k][:, 6:] = 0.0
    p_lowr = tmp_path / "lowr.safetensors"
    save_file(lowr, str(p_lowr))
    rep_lowr = pw.audit_adapters_rank_and_grassmann({"good": p_good, "lowr": p_lowr}, expected_rank=16, device="cpu")
    assert rep_lowr["per_adapter"]["lowr"]["mean_eff_rank"] == 6.0

    # Zero A in layer 0 only (layer 1 remains active) -> must not produce NaN
    zero_a0 = {k: v.clone() for k, v in good.items()}
    zero_a0["model.layers.0.self_attn.q_proj.lora_A"].zero_()
    p_za0 = tmp_path / "za0.safetensors"
    save_file(zero_a0, str(p_za0))
    rep_za0 = pw.audit_adapters_rank_and_grassmann({"good": p_good, "za0": p_za0}, expected_rank=16, device="cpu")
    assert 0.0 <= rep_za0["max_offdiag"] <= 1.0


# ----------------------------------------------------------------------------- 5. Upload & ready polling
def test_parse_dataset_files_output_csv_and_table() -> None:
    csv_out = (
        "Warning: Looks like you're using an outdated `kaggle` version\n"
        "name,size,creationDate\n\n"
        "w5x3_krutrim2_12b.safetensors,456192688,2026-12-08 01:00:00\n"
        "adapters_manifest.json,2048,2026-12-08 01:00:01\n"
    )
    assert pw.parse_dataset_files_output(csv_out) == {
        "w5x3_krutrim2_12b.safetensors": 456192688,
        "adapters_manifest.json": 2048,
    }

    tbl_out = (
        "Warning: outdated\n"
        "name                             size  creationDate\n"
        "-----------------------------  ------  -------------------\n"
        "w5x2_ministral3_14b.safetensors 487658384 2026-12-08 01:00:00\n"
    )
    assert pw.parse_dataset_files_output(tbl_out) == {"w5x2_ministral3_14b.safetensors": 487658384}


def test_check_upload_cli_output_catches_mid_upload_failures() -> None:
    ok_create = (
        "Starting upload for file w5x3_krutrim2_12b.safetensors\n"
        "Upload successful: w5x3_krutrim2_12b.safetensors (435MB)\n"
        "Your private Dataset is being created. Please check progress at https://www.kaggle.com/u/ds\n"
    )
    assert "Your private Dataset is being created" in pw.check_upload_cli_output(ok_create, "acc8", "u/ds")

    mid_fail = (
        "Starting upload for file w5x3_krutrim2_12b.safetensors\n"
        "Dataset creation error: The requested title is invalid\n"
    )
    with pytest.raises(RuntimeError, match="Upload failed on acc8"):
        pw.check_upload_cli_output(mid_fail, "acc8", "u/ds")

    ver_fail = (
        "Starting upload for file a.safetensors\n"
        "Dataset version creation error: Quota exceeded\n"
    )
    with pytest.raises(RuntimeError, match="Upload failed on acc9"):
        pw.check_upload_cli_output(ver_fail, "acc9", "u/ds")


def test_upload_and_wait_ready_create_fallback_version_and_polling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    slug = "blp27-w6-kru12b-adapters"
    src_dir = tmp_path / slug
    src_dir.mkdir()
    (src_dir / "w5x3_krutrim2_12b.safetensors").write_bytes(b"A" * 1234)
    (src_dir / "adapters_manifest.json").write_text('{"ok": true}\n', encoding="utf-8")
    manifest_sz = (src_dir / "adapters_manifest.json").stat().st_size

    fake_accs = {
        "acc8": {"username": "very_long_kaggle_username_1234567890_xyz", "token": "t8", "token_kind": "api_token"},
        "acc9": {"username": "user_acc9", "token": "t9", "token_kind": "api_token"},
        "acc14": {"username": "user_acc14", "token": "t14", "token_kind": "api_token"},
    }
    monkeypatch.setattr(kr, "account", lambda alias: fake_accs[alias])

    poll_counts: dict[str, int] = {"acc8": 0, "acc9": 0, "acc14": 0}
    user_to_alias = {v["username"]: k for k, v in fake_accs.items()}
    recorded_ops: list[tuple[str, str]] = []
    seen_titles: list[str] = []

    def fake_kaggle(acc: dict[str, str], *args: str, check: bool = True) -> str:
        alias = user_to_alias[acc["username"]]
        op = f"{args[0]}:{args[1]}"
        recorded_ops.append((alias, op))

        if args[0:2] == ("datasets", "status"):
            # Initial pre-upload status vs polling status
            if not any(a == alias and o in ("datasets:create", "datasets:version") for a, o in recorded_ops):
                return "ready" if alias == "acc14" else "404 - Not Found"
            poll_counts[alias] += 1
            if alias == "acc8" and poll_counts[alias] == 1:
                return "pending"
            return "ready"

        if args[0:2] == ("datasets", "create"):
            stage_p = Path(args[args.index("-p") + 1])
            meta = json.loads((stage_p / "dataset-metadata.json").read_text(encoding="utf-8"))
            seen_titles.append(meta["title"])
            assert 6 <= len(meta["title"]) <= 50, f"Invalid title length: {meta['title']!r}"
            if alias == "acc9":
                return 'Dataset creation error: The requested title "x" is already in use by a dataset.'
            return "Your private Dataset is being created. Please check progress at https://kaggle.com/x"

        if args[0:2] == ("datasets", "version"):
            return "Dataset version is being created. Please check progress at https://kaggle.com/x"

        if args[0:2] == ("datasets", "files"):
            # acc9 returns stale size on poll 1, exact sizes on poll 2
            if alias == "acc9" and poll_counts[alias] == 1:
                return "name,size,creationDate\nw5x3_krutrim2_12b.safetensors,999,2026-12-08\n"
            return (
                "name,size,creationDate\n"
                f"w5x3_krutrim2_12b.safetensors,1234,2026-12-08\n"
                f"adapters_manifest.json,{manifest_sz},2026-12-08\n"
            )
        raise AssertionError(f"Unexpected kaggle call: {args}")

    monkeypatch.setattr(kr, "kaggle", fake_kaggle)

    res = pw.upload_and_wait_ready(slug, src_dir, ["acc8", "acc9", "acc14"], message="test msg", poll_interval=0, poll_attempts=5)
    assert res == {
        "acc8": "ready+files_verified",
        "acc9": "ready+files_verified",
        "acc14": "ready+files_verified",
    }
    assert ("acc9", "datasets:create") in recorded_ops and ("acc9", "datasets:version") in recorded_ops
    assert ("acc14", "datasets:version") in recorded_ops and ("acc14", "datasets:create") not in recorded_ops
    assert len(seen_titles) == 2  # acc8 + acc9 both verified <= 50 chars

    # Timeout check when dataset stays pending
    monkeypatch.setattr(kr, "kaggle", lambda acc, *args, check=True: "pending" if args[1] == "status" else "Dataset version is being created.")
    with pytest.raises(TimeoutError, match="Timed out waiting"):
        pw.upload_and_wait_ready(slug, src_dir, ["acc8"], message="t", poll_interval=0, poll_attempts=2)


# ----------------------------------------------------------------------------- 6. Read-only budget verification
def test_verify_campaign_budget_cached_live_and_hard_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    budget_path = tmp_path / "level3_goal_budget.json"
    _write_budget_ledger(budget_path, cap_h=60.0)
    before_bytes = budget_path.read_bytes()

    # Dry-run cached snapshot (never touches network or budget file)
    monkeypatch.setattr(kr, "get_quota", lambda acc: (_ for _ in ()).throw(AssertionError("Must not call get_quota in live=False")))
    b_cached = pw.verify_campaign_budget(["acc8", "acc9", "acc14"], budget_path, live=False)
    assert b_cached["available"] is True and b_cached["live"] is False
    assert b_cached["hard_stop_triggered"] is False
    assert b_cached["fits_phase23"] is True and b_cached["fits_m7_single_session"] is True
    assert budget_path.read_bytes() == before_bytes  # 100% read-only!

    # Live quota under budget
    fake_accs = {
        "acc8": {"username": "u8", "token": "t", "token_kind": "api_token"},
        "acc9": {"username": "u9", "token": "t", "token_kind": "api_token"},
        "acc14": {"username": "u14", "token": "t", "token_kind": "api_token"},
        "acc2": {"username": "u2", "token": "t", "token_kind": "api_token"},
    }
    monkeypatch.setattr(kr, "account", lambda a: fake_accs[a])
    quotas = {
        "u8": {"gpu": {"used_h": 12.0, "left_h": 18.0, "total_h": 30.0}},
        "u9": {"gpu": {"used_h": 14.0, "left_h": 16.0, "total_h": 30.0}},
        "u14": {"gpu": {"used_h": 10.0, "left_h": 20.0, "total_h": 30.0}},
        "u2": {"gpu": {"used_h": 30.0, "left_h": 0.0, "total_h": 30.0}},
    }
    monkeypatch.setattr(kr, "get_quota", lambda acc: quotas[acc["username"]])

    b_live = pw.verify_campaign_budget(["acc8", "acc9", "acc14", "acc2"], budget_path, live=True)
    # Sum across allowed [acc8, acc9, acc14] = 36.0h -> new spent = 36.0 - 9.72 = 26.28h <= 60.0h
    assert abs(b_live["total_new_spent_h"] - 26.28) < 1e-2
    assert b_live["hard_stop_triggered"] is False
    assert b_live["disallowed_requested"] == ["acc2"]
    assert "outside ledger allowed_accounts" in pw.format_budget_report(b_live)
    assert budget_path.read_bytes() == before_bytes

    # Live quota OVER 60.0h hard stop
    quotas_over = {
        "u8": {"gpu": {"used_h": 25.0, "left_h": 5.0, "total_h": 30.0}},
        "u9": {"gpu": {"used_h": 25.0, "left_h": 5.0, "total_h": 30.0}},
        "u14": {"gpu": {"used_h": 22.0, "left_h": 8.0, "total_h": 30.0}},
    }
    monkeypatch.setattr(kr, "get_quota", lambda acc: quotas_over[acc["username"]])
    b_over = pw.verify_campaign_budget(["acc8", "acc9", "acc14"], budget_path, live=True)
    assert b_over["hard_stop_triggered"] is True
    assert "HARD STOP" in pw.format_budget_report(b_over)


# ----------------------------------------------------------------------------- 7. Full CLI end-to-end tests
@pytest.mark.parametrize("backbone", ["kru12b", "min14b"])
def test_cli_end_to_end_dry_run_skip_upload_and_full_upload(
    backbone: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    spec = pw.BACKBONE_SPECS[backbone]
    staging_root = tmp_path / "staging"
    w5_dir = staging_root / "blp27-w5-adapters"
    w5_dir.mkdir(parents=True)
    queue_path = tmp_path / "queue.json"
    registry_path = tmp_path / "registry.json"
    budget_path = tmp_path / "level3_goal_budget.json"
    _write_fake_queue(queue_path, backbone)
    _write_budget_ledger(budget_path, cap_h=60.0)

    # Save s1337 locally in blp27-w5-adapters (rank=32 to match spec.expected_rank!)
    save_file(
        _make_lora_state(1337, rank=32, d_in=512, d_out=512, n_layers=2),
        str(w5_dir / spec.adapters[0].filename),
    )

    # Build completed registry entries for s2027, s3407, s4099, s5150
    entries = []
    seed_by_kernel: dict[str, int] = {}
    for idx, (adp, acc) in enumerate(zip(spec.adapters[1:], ["acc8", "acc9", "acc14", "acc14"]), start=1):
        kid = f"user_{acc}/taskqa-{adp.run_name}"
        entries.append(
            {
                "kernel_id": kid,
                "account": acc,
                "experiment": adp.experiment,
                "name": adp.run_name,
                "status": "queued",
                "pushed_at": f"2026-12-08T0{idx}:00:00",
                "fetched_to": f"runs/kaggle/{adp.run_name}",
                "dev": {"BS_F1": 59.0 + idx * 0.2, "run_mode": "full"},
            }
        )
        seed_by_kernel[kid] = adp.seed
    registry_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")

    # 1) --dry-run (no network calls, no staging dir created)
    rc_dry = pw.main(
        [
            "--backbone",
            backbone,
            "--accounts",
            "acc8",
            "acc9",
            "acc14",
            "--dry-run",
            "--staging-root",
            str(staging_root),
            "--registry",
            str(registry_path),
            "--queue",
            str(queue_path),
            "--budget-file",
            str(budget_path),
        ]
    )
    assert rc_dry == 0
    out_dry = capsys.readouterr().out
    assert "Adapter Ready : 5/5" in out_dry
    assert not (staging_root / spec.dataset_slug).exists()

    # 2) Mock Kaggle CLI & Quota for --skip-upload and full upload
    fake_accs = {
        "acc8": {"username": "user_acc8", "token": "t8", "token_kind": "api_token"},
        "acc9": {"username": "user_acc9", "token": "t9", "token_kind": "api_token"},
        "acc14": {"username": "user_acc14", "token": "t14", "token_kind": "api_token"},
    }
    monkeypatch.setattr(kr, "account", lambda a: fake_accs[a])
    monkeypatch.setattr(kr, "get_quota", lambda acc: {"gpu": {"used_h": 10.0, "left_h": 20.0, "total_h": 30.0}})

    uploaded_sizes: dict[str, dict[str, int]] = {}

    def fake_kaggle(acc: dict[str, str], *args: str, check: bool = True) -> str:
        if args[0:2] == ("kernels", "output"):
            kid = args[2]
            out_dir = Path(args[args.index("-p") + 1])
            best = out_dir / "taskqa_runs" / "r1" / "best_model"
            best.mkdir(parents=True, exist_ok=True)
            sd = seed_by_kernel[kid]
            save_file(
                _make_lora_state(sd, rank=32, d_in=512, d_out=512, n_layers=2, lori_orth=(sd == 3407)),
                str(best / "lora.safetensors"),
            )
            return "Downloaded"
        if args[0:2] == ("datasets", "status"):
            return "ready" if acc["username"] in uploaded_sizes else "404 - Not Found"
        if args[0:2] in (("datasets", "create"), ("datasets", "version")):
            stage_p = Path(args[args.index("-p") + 1])
            uploaded_sizes[acc["username"]] = {
                f.name: f.stat().st_size
                for f in stage_p.iterdir()
                if f.is_file() and f.name != "dataset-metadata.json"
            }
            return "Your private Dataset is being created. Please check progress at https://kaggle.com/ok"
        if args[0:2] == ("datasets", "files"):
            rows = ["name,size,creationDate"] + [
                f"{fn},{sz},2026-12-08" for fn, sz in uploaded_sizes.get(acc["username"], {}).items()
            ]
            return "\n".join(rows)
        raise AssertionError(f"Unexpected call: {args}")

    monkeypatch.setattr(kr, "kaggle", fake_kaggle)

    # 2a) --skip-upload stages, audits Grassmann 5x5, writes manifest, and uploads NOTHING
    rc_skip = pw.main(
        [
            "--backbone",
            backbone,
            "--accounts",
            "acc8",
            "acc9",
            "acc14",
            "--skip-upload",
            "--device",
            "cpu",
            "--staging-root",
            str(staging_root),
            "--registry",
            str(registry_path),
            "--queue",
            str(queue_path),
            "--budget-file",
            str(budget_path),
        ]
    )
    assert rc_skip == 0
    assert uploaded_sizes == {}
    out_skip = capsys.readouterr().out
    assert "PASS [M5 Orthogonality]" in out_skip
    manifest = json.loads((staging_root / spec.dataset_slug / "adapters_manifest.json").read_text(encoding="utf-8"))
    assert manifest["backbone"] == backbone
    assert set(manifest["adapters"].keys()) == {a.filename for a in spec.adapters}
    assert manifest["grassmann_audit"]["passed_m5_orthogonality"] is True

    # 2b) Full upload across acc8, acc9, acc14 + ready verification
    rc_full = pw.main(
        [
            "--backbone",
            backbone,
            "--accounts",
            "acc8",
            "acc9",
            "acc14",
            "--device",
            "cpu",
            "--poll-interval",
            "0",
            "--poll-attempts",
            "3",
            "--staging-root",
            str(staging_root),
            "--registry",
            str(registry_path),
            "--queue",
            str(queue_path),
            "--budget-file",
            str(budget_path),
        ]
    )
    assert rc_full == 0
    out_full = capsys.readouterr().out
    assert "VERIFIED READY + EXACT FILES (3/3)" in out_full
    assert set(uploaded_sizes.keys()) == {"user_acc8", "user_acc9", "user_acc14"}
    for u_files in uploaded_sizes.values():
        assert set(u_files.keys()) == {a.filename for a in spec.adapters} | {"adapters_manifest.json"}


def test_cli_strict_grassmann_and_strict_budget_aborts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = pw.BACKBONE_SPECS["kru12b"]
    staging_root = tmp_path / "staging"
    stage_dir = staging_root / spec.dataset_slug
    stage_dir.mkdir(parents=True)
    queue_path = tmp_path / "queue.json"
    registry_path = tmp_path / "registry.json"
    budget_path = tmp_path / "level3_goal_budget.json"
    _write_fake_queue(queue_path, "kru12b")
    _write_budget_ledger(budget_path, cap_h=10.0)
    registry_path.write_text("[]", encoding="utf-8")

    # Stage 5 files where s1337 and s5150 are identical (100% Grassmann overlap!)
    base_st = _make_lora_state(1337, rank=32, d_in=256, d_out=256, n_layers=2)
    save_file(base_st, str(stage_dir / spec.adapters[0].filename))
    for adp in spec.adapters[1:4]:
        save_file(_make_lora_state(adp.seed, rank=32, d_in=256, d_out=256, n_layers=2), str(stage_dir / adp.filename))
    save_file(base_st, str(stage_dir / spec.adapters[4].filename))

    # --strict-grassmann returns 3 and never uploads
    monkeypatch.setattr(kr, "kaggle", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should not call kaggle upload!")))
    rc_g = pw.main(
        [
            "--backbone",
            "kru12b",
            "--accounts",
            "acc8",
            "--skip-download",
            "--skip-budget",
            "--strict-grassmann",
            "--device",
            "cpu",
            "--staging-root",
            str(staging_root),
            "--registry",
            str(registry_path),
            "--queue",
            str(queue_path),
            "--budget-file",
            str(budget_path),
        ]
    )
    assert rc_g == 3

    # --strict-budget returns 2 when live quota exceeds hard_stop_new_gpu_hours=10.0
    monkeypatch.setattr(kr, "account", lambda a: {"username": f"u_{a}", "token": "t", "token_kind": "api_token"})
    monkeypatch.setattr(kr, "get_quota", lambda acc: {"gpu": {"used_h": 15.0, "left_h": 15.0, "total_h": 30.0}})
    rc_b = pw.main(
        [
            "--backbone",
            "kru12b",
            "--accounts",
            "acc8",
            "acc9",
            "acc14",
            "--skip-download",
            "--strict-budget",
            "--device",
            "cpu",
            "--staging-root",
            str(staging_root),
            "--registry",
            str(registry_path),
            "--queue",
            str(queue_path),
            "--budget-file",
            str(budget_path),
        ]
    )
    assert rc_b == 2

    # Invalid threshold rejected
    with pytest.raises(ValueError, match="--grassmann-threshold"):
        pw.main(["--backbone", "kru12b", "--grassmann-threshold", "0.0", "--dry-run"])

    # --skip-download with missing staged files fails cleanly
    empty_stage = tmp_path / "empty_stage"
    with pytest.raises(FileNotFoundError, match="missing staged adapters"):
        pw.main(
            [
                "--backbone",
                "kru12b",
                "--skip-download",
                "--skip-budget",
                "--skip-upload",
                "--staging-root",
                str(empty_stage),
                "--registry",
                str(registry_path),
                "--queue",
                str(queue_path),
            ]
        )

    # Normal collect with unready adapters raises RuntimeError listing missing roles
    with pytest.raises(RuntimeError, match="5/5 adapters are not ready"):
        pw.main(
            [
                "--backbone",
                "kru12b",
                "--skip-budget",
                "--skip-upload",
                "--staging-root",
                str(empty_stage),
                "--registry",
                str(registry_path),
                "--queue",
                str(queue_path),
            ]
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_grassmann_cuda_cpu_parity(tmp_path: Path) -> None:
    paths: dict[str, Path] = {}
    for sd in (1337, 2027, 3407):
        nm = f"s{sd}"
        p = tmp_path / f"{nm}.safetensors"
        save_file(_make_lora_state(sd, rank=16, d_in=256, d_out=256, n_layers=3), str(p))
        paths[nm] = p

    rep_cpu = pw.audit_adapters_rank_and_grassmann(paths, expected_rank=16, device="cpu")
    rep_cuda = pw.audit_adapters_rank_and_grassmann(paths, expected_rank=16, device="cuda")
    assert rep_cuda["device"].startswith("cuda")
    assert abs(rep_cpu["max_offdiag"] - rep_cuda["max_offdiag"]) < 1e-4
    for i in range(3):
        for j in range(3):
            assert abs(rep_cpu["mean_overlap"][i][j] - rep_cuda["mean_overlap"][i][j]) < 1e-4


# ----------------------------------------------------------------------------- 8. Regression tests for review findings
def test_registry_overwritten_kernel_id_cancelled_status_and_newest_completed() -> None:
    # 1) Same kernel_id pushed at v1 (complete) then overwritten at v2 (error) -> MUST NOT select dead v1!
    overwritten = [
        {
            "kernel_id": "u8/taskqa-e19-m2",
            "account": "acc8",
            "experiment": "E19_m2_stub_refurb_sft",
            "name": "w6m2akrus2027",
            "version": 1,
            "status": "complete",
            "pushed_at": "2026-12-08T01:00:00",
            "fetched_to": "runs/kaggle/v1",
            "dev": {"BS_F1": 59.1, "run_mode": "full"},
        },
        {
            "kernel_id": "u8/taskqa-e19-m2",
            "account": "acc8",
            "experiment": "E19_m2_stub_refurb_sft",
            "name": "w6m2akrus2027",
            "version": 2,
            "status": "error",
            "pushed_at": "2026-12-08T03:00:00",
        },
    ]
    picked_ov = pw.resolve_registry_entry(overwritten, "E19_m2_stub_refurb_sft", "w6m2akrus2027")
    assert picked_ov is not None
    assert picked_ov["version"] == 2
    assert pw.entry_is_completed(picked_ov) is False

    # 2) status="cancelled" must be treated as FAILED (not pending!)
    cancelled = [
        {
            "kernel_id": "u8/taskqa-e19-cancel",
            "account": "acc8",
            "experiment": "E19_m2_stub_refurb_sft",
            "name": "w6m2akrus2027",
            "status": "cancelled",
            "pushed_at": "2026-12-08T05:00:00",
        },
        {
            "kernel_id": "u9/taskqa-e19-running",
            "account": "acc9",
            "experiment": "E19_m2_stub_refurb_sft",
            "name": "w6m2akrus2027",
            "status": "running",
            "pushed_at": "2026-12-08T04:00:00",
        },
    ]
    picked_c = pw.resolve_registry_entry(cancelled, "E19_m2_stub_refurb_sft", "w6m2akrus2027")
    assert picked_c is not None and picked_c["kernel_id"] == "u9/taskqa-e19-running"

    # 3) Newer completed run (status="complete", unfetched) MUST beat older fetched completed run!
    newer_vs_fetched = [
        {
            "kernel_id": "u8/taskqa-e19-old",
            "account": "acc8",
            "experiment": "E19_m2_stub_refurb_sft",
            "name": "w6m2akrus2027",
            "status": "complete",
            "pushed_at": "2026-12-08T01:00:00",
            "fetched_to": "runs/kaggle/old",
            "dev": {"BS_F1": 58.2, "run_mode": "full"},
        },
        {
            "kernel_id": "u9/taskqa-e19-new",
            "account": "acc9",
            "experiment": "E19_m2_stub_refurb_sft",
            "name": "w6m2akrus2027",
            "status": "complete",
            "pushed_at": "2026-12-08T04:00:00",
        },
    ]
    picked_new = pw.resolve_registry_entry(newer_vs_fetched, "E19_m2_stub_refurb_sft", "w6m2akrus2027")
    assert picked_new is not None and picked_new["kernel_id"] == "u9/taskqa-e19-new"


def test_resolve_adapter_plan_live_fallback_across_accounts_and_skip_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = pw.BACKBONE_SPECS["kru12b"]
    staging_root = tmp_path / "staging"
    entries = [
        # Older unfetched run on acc8 actually succeeded on Kaggle
        {
            "kernel_id": "u8/taskqa-m2-ok",
            "account": "acc8",
            "experiment": "E19_m2_stub_refurb_sft",
            "name": "w6m2akrus2027",
            "status": "queued",
            "pushed_at": "2026-12-08T01:00:00",
        },
        # Newer unfetched retry on acc9 actually errored on Kaggle
        {
            "kernel_id": "u9/taskqa-m2-bad",
            "account": "acc9",
            "experiment": "E19_m2_stub_refurb_sft",
            "name": "w6m2akrus2027",
            "status": "queued",
            "pushed_at": "2026-12-08T02:00:00",
        },
        # Cancelled entry for M3 must resolve to registry_failed
        {
            "kernel_id": "u9/taskqa-m3-cancel",
            "account": "acc9",
            "experiment": "E20_m3_clean_bridge_lori",
            "name": "w6m3akrus3407",
            "status": "cancelled",
            "pushed_at": "2026-12-08T02:00:00",
        },
    ]
    live_map = {"u9/taskqa-m2-bad": "error", "u8/taskqa-m2-ok": "complete"}
    monkeypatch.setattr(kr, "kernel_status", lambda e: live_map[e["kernel_id"]])

    plan = pw.resolve_adapter_plan(spec, entries, staging_root, preferred_accounts=["acc8", "acc9"], check_live_status=True)
    by_role = {x["role"]: x for x in plan}
    assert by_role["s2027"]["ready"] is True
    assert by_role["s2027"]["entry"]["kernel_id"] == "u8/taskqa-m2-ok"
    assert by_role["s3407"]["ready"] is False and by_role["s3407"]["source_mode"] == "registry_failed"

    # --skip-download plan accurately reflects staged files
    stage_dir = staging_root / spec.dataset_slug
    stage_dir.mkdir(parents=True)
    for adp in spec.adapters[:3]:
        (stage_dir / adp.filename).write_bytes(b"staged")
    plan_skip = pw.resolve_adapter_plan(spec, [], staging_root, skip_download=True)
    assert sum(1 for x in plan_skip if x["ready"]) == 3
    assert all(x["source_mode"] == "staged_only" for x in plan_skip[:3])
    assert all(x["source_mode"] == "missing" for x in plan_skip[3:])


def test_collect_adapters_cache_invalidation_on_missing_pushed_at_or_tampered_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = pw.BACKBONE_SPECS["kru12b"]
    staging_root = tmp_path / "staging"
    w5_dir = staging_root / "blp27-w5-adapters"
    w5_dir.mkdir(parents=True)
    save_file(_make_lora_state(1337, rank=8, d_in=64, d_out=64, n_layers=2), str(w5_dir / "w5x3_krutrim2_12b.safetensors"))

    entries = [
        {
            "kernel_id": f"u/k_{idx}",
            "account": "acc8",
            "experiment": adp.experiment,
            "name": adp.run_name,
            "version": 1,
            "status": "complete",
            "pushed_at": f"2026-12-08T0{idx}:00:00",
            "dev": {"BS_F1": 59.0, "run_mode": "full"},
        }
        for idx, adp in enumerate(spec.adapters[1:], start=1)
    ]
    monkeypatch.setattr(kr, "account", lambda a: {"username": "u", "token": "t", "token_kind": "api_token"})

    dl_kernels: list[str] = []

    def fake_kaggle(acc: dict[str, str], *args: str, check: bool = True) -> str:
        kid = args[2]
        dl_kernels.append(kid)
        out_dir = Path(args[args.index("-p") + 1])
        best = out_dir / "best_model"
        best.mkdir(parents=True, exist_ok=True)
        sd = 2000 + int(kid.split("_")[-1]) * 10
        save_file(_make_lora_state(sd, rank=8, d_in=64, d_out=64, n_layers=2), str(best / "lora.safetensors"))
        return "ok"

    monkeypatch.setattr(kr, "kaggle", fake_kaggle)
    plan = pw.resolve_adapter_plan(spec, entries, staging_root)
    collected, prov = pw.collect_adapters(spec, plan, staging_root)
    audit = pw.audit_adapters_rank_and_grassmann(collected, expected_rank=8, device="cpu")
    pw.write_manifest(staging_root / spec.dataset_slug, spec, prov, audit)
    assert len(dl_kernels) == 4

    # Replace s2027 with a DIFFERENT checkpoint of the EXACT SAME byte size -> sha256 mismatch must invalidate cache!
    s2027_path = staging_root / spec.dataset_slug / spec.adapters[1].filename
    orig_size = s2027_path.stat().st_size
    save_file(_make_lora_state(99999, rank=8, d_in=64, d_out=64, n_layers=2), str(s2027_path))
    assert s2027_path.stat().st_size == orig_size

    dl_kernels.clear()
    pw.collect_adapters(spec, plan, staging_root, force_download=False)
    assert dl_kernels == ["u/k_1"]  # Only the tampered file re-downloaded!

    # Entry with pushed_at=None must never hit cache
    entries_no_ts = [{**e, "pushed_at": None} for e in entries]
    plan_no_ts = pw.resolve_adapter_plan(spec, entries_no_ts, staging_root)
    dl_kernels.clear()
    pw.collect_adapters(spec, plan_no_ts, staging_root, force_download=False)
    assert len(dl_kernels) == 4


def test_parse_status_files_json_next_page_token_and_upload_fail_closed() -> None:
    # Status JSON, plain text, and Kaggle 2.2.4 missing-dataset 403
    assert pw.parse_dataset_status_output('Warning: outdated\n{"status": "ready", "current_version_number": 3}') == ("ready", 3)
    assert pw.parse_dataset_status_output("Warning: outdated\npending\n") == ("pending", None)
    st_403, v_403 = pw.parse_dataset_status_output(
        "Warning: outdated\n403 Client Error: Forbidden for url: https://api.kaggle.com/v1/datasets.DatasetApiService/GetDatasetStatus\n"
    )
    assert st_403 not in {"ready", "pending", "error"} and v_403 is None

    # Files JSON and CSV preceded by Next Page Token banner
    json_files = 'Warning: outdated\n[{"name": "a.safetensors", "size": 12345}, {"name": "m.json", "size": 99}]'
    assert pw.parse_dataset_files_output(json_files) == {"a.safetensors": 12345, "m.json": 99}
    csv_paged = (
        "Warning: outdated\n"
        "Next Page Token = CfDJ8abc123\n"
        "name,size,creationDate\n"
        "a.safetensors,12345,2026-12-08\n"
    )
    assert pw.parse_dataset_files_output(csv_paged) == {"a.safetensors": 12345}

    # Upload fail-closed checks
    for bad_out in [
        "",
        "Warning: outdated\n",
        "Authentication required to call the Kaggle API.\nFirst, you will need a Kaggle account.\n",
        "Quota exceeded",
        "403 Client Error: Forbidden for url: https://api.kaggle.com/v1/datasets",
        "The following are not valid tags and could not be added to the dataset: ['x']",
    ]:
        with pytest.raises(RuntimeError, match="Upload failed on acc8"):
            pw.check_upload_cli_output(bad_out, "acc8", "u/ds")

    # URL containing "404" in a valid creation confirmation must NOT false-fail
    ok_url_404 = "Your private Dataset is being created. Please check progress at https://www.kaggle.com/u/ds-404"
    assert "ds-404" in pw.check_upload_cli_output(ok_url_404, "acc8", "u/ds-404")


def test_upload_and_wait_ready_version_monotonic_extra_remote_and_fast_fail_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slug = "blp27-w6-kru12b-adapters"
    src_dir = tmp_path / slug
    src_dir.mkdir()
    (src_dir / "w5x3_krutrim2_12b.safetensors").write_bytes(b"X" * 512)
    (src_dir / "adapters_manifest.json").write_text('{"ok": true}\n', encoding="utf-8")
    man_sz = (src_dir / "adapters_manifest.json").stat().st_size

    monkeypatch.setattr(kr, "account", lambda a: {"username": f"u_{a}", "token": "t", "token_kind": "api_token"})

    # 1) Existing v1 dataset re-uploaded with IDENTICAL byte sizes: must wait until v2 AND no stray remote safetensors!
    status_poll_n = 0
    files_poll_n = 0

    def fake_kaggle_ver(acc: dict[str, str], *args: str, check: bool = True) -> str:
        nonlocal status_poll_n, files_poll_n
        if args[0:2] == ("datasets", "status"):
            status_poll_n += 1
            # Call 1: pre-upload check -> v1 ready
            # Call 2: poll 1 -> STILL stale v1 ready (must NOT pass early!)
            # Call 3+: poll 2+ -> v2 ready
            if status_poll_n <= 2:
                return '{"status": "ready", "current_version_number": 1}'
            return '{"status": "ready", "current_version_number": 2}'
        if args[0:2] == ("datasets", "version"):
            return "Dataset version is being created. Please check progress at https://kaggle.com/u/ds"
        if args[0:2] == ("datasets", "files"):
            files_poll_n += 1
            if files_poll_n == 1:
                # Extra stale safetensors file on remote must block verification!
                return (
                    "name,size,creationDate\n"
                    "w5x3_krutrim2_12b.safetensors,512,2026-12-08\n"
                    f"adapters_manifest.json,{man_sz},2026-12-08\n"
                    "old_stray.safetensors,512,2026-12-07\n"
                )
            return (
                "name,size,creationDate\n"
                "w5x3_krutrim2_12b.safetensors,512,2026-12-08\n"
                f"adapters_manifest.json,{man_sz},2026-12-08\n"
            )
        raise AssertionError(f"Unexpected call: {args}")

    monkeypatch.setattr(kr, "kaggle", fake_kaggle_ver)
    res = pw.upload_and_wait_ready(slug, src_dir, ["acc8"], message="v2", poll_interval=0, poll_attempts=5)
    assert res == {"acc8": "ready+files_verified"}
    assert status_poll_n == 4  # 1 pre-upload + 1 stale v1 + 1 extra-file v2 + 1 clean v2

    # 2) Terminal status="error" during polling must FAIL FAST (poll 1), not hang for 10 polls!
    err_polls = 0

    def fake_kaggle_err(acc: dict[str, str], *args: str, check: bool = True) -> str:
        nonlocal err_polls
        if args[0:2] == ("datasets", "status"):
            err_polls += 1
            if err_polls == 1:
                return "403 Client Error: Forbidden"
            return '{"status": "error", "current_version_number": 1}'
        if args[0:2] == ("datasets", "create"):
            return "Your private Dataset is being created. Please check progress at https://kaggle.com/u/ds"
        raise AssertionError(f"Unexpected call: {args}")

    monkeypatch.setattr(kr, "kaggle", fake_kaggle_err)
    with pytest.raises(RuntimeError, match="processing failed \\(status=error\\)"):
        pw.upload_and_wait_ready(slug, src_dir, ["acc8"], message="v1", poll_interval=0, poll_attempts=10)
    assert err_polls == 2  # 1 pre-upload + 1 poll -> fast fail!


def test_budget_partial_quota_failure_lower_bound_and_strict_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    budget_path = tmp_path / "level3_goal_budget.json"
    _write_budget_ledger(budget_path, cap_h=60.0)
    queue_path = tmp_path / "queue.json"
    _write_fake_queue(queue_path, "kru12b")
    registry_path = tmp_path / "registry.json"
    registry_path.write_text("[]", encoding="utf-8")

    monkeypatch.setattr(kr, "account", lambda a: {"username": f"u_{a}", "token": "t", "token_kind": "api_token"})
    # acc8=25h (base 2.4 -> 22.6), acc9=25h (base 3.83 -> 21.17), acc14=None (API failure!)
    quotas = {
        "u_acc8": {"gpu": {"used_h": 25.0, "left_h": 5.0, "total_h": 30.0}},
        "u_acc9": {"gpu": {"used_h": 25.0, "left_h": 5.0, "total_h": 30.0}},
        "u_acc14": None,
    }
    monkeypatch.setattr(kr, "get_quota", lambda acc: quotas[acc["username"]])

    b = pw.verify_campaign_budget(["acc8", "acc9", "acc14"], budget_path, live=True)
    assert b["quota_incomplete"] is True
    assert b["allowed_quota_errors"] == ["acc14"]
    # Lower bound = (25 + 25) - (2.4 + 3.83) = 43.77h (must NOT subtract acc14's 3.49h baseline!)
    assert abs(b["total_new_spent_h"] - 43.77) < 1e-2
    assert "UNVERIFIED BUDGET" in pw.format_budget_report(b)

    # --strict-budget must FAIL CLOSED (exit code 2) when allowed account quota could not be verified
    rc = pw.main(
        [
            "--backbone",
            "kru12b",
            "--accounts",
            "acc8",
            "acc9",
            "acc14",
            "--skip-download",
            "--strict-budget",
            "--staging-root",
            str(tmp_path / "empty_stage"),
            "--registry",
            str(registry_path),
            "--queue",
            str(queue_path),
            "--budget-file",
            str(budget_path),
        ]
    )
    assert rc == 2


def test_grassmann_empty_tensor_rounding_boundary_and_queue_seed_model_checks(tmp_path: Path) -> None:
    # 1) Zero-element tensor must fail cleanly even when expected_rank=0
    p_empty = tmp_path / "zero_rank.safetensors"
    save_file(
        {
            "model.layers.0.self_attn.q_proj.lora_A": torch.empty((0, 64), dtype=torch.float32),
            "model.layers.0.self_attn.q_proj.lora_B": torch.empty((64, 0), dtype=torch.float32),
        },
        str(p_empty),
    )
    with pytest.raises(pw.AdapterValidationError, match="empty tensor"):
        pw.audit_adapters_rank_and_grassmann({"zr": p_empty}, expected_rank=0, device="cpu")

    # 2) format_grassmann_report '!' flag stays consistent with exceeding_pairs even at rounding boundary 0.15000
    fake_rep = {
        "device": "cpu",
        "adapters": ["a", "b"],
        "expected_rank": 32,
        "threshold": 0.15,
        "n_layers_audited": 1,
        "n_layers_total": 1,
        "per_adapter": {
            nm: {
                "rank": 32,
                "min_eff_rank": 32,
                "max_eff_rank": 32,
                "mean_eff_rank": 32.0,
                "mean_stable_rank": 10.0,
                "n_lora_A": 1,
                "size_mb": 1.0,
                "sha256": "0" * 64,
                "lora_A_orthonormal": False,
            }
            for nm in ("a", "b")
        },
        "mean_overlap": [[1.0, 0.15], [0.15, 1.0]],
        "max_offdiag": 0.15,
        "max_left_offdiag": 0.15,
        "max_right_offdiag": 0.15,
        "exceeding_pairs": [{"pair": ["a", "b"], "mean_overlap": 0.15, "left_overlap": 0.15, "right_overlap": 0.15}],
        "duplicate_sha256_groups": [],
        "passed_m5_orthogonality": False,
    }
    txt = pw.format_grassmann_report(fake_rep)
    assert "15.00%!" in txt

    # 3) validate_spec_against_queue detects SEED and MODEL_NAME mismatches
    spec = pw.BACKBONE_SPECS["kru12b"]
    q_path = tmp_path / "q_bad_seed.json"
    _write_fake_queue(q_path, "kru12b")
    q_data = json.loads(q_path.read_text(encoding="utf-8"))
    for j in q_data["jobs"]:
        if j["id"] == "W6-M2a-kru12b-refurb-s2027":
            j["set"] = {"SEED": 9999, "MODEL_NAME": "mistralai/Ministral-3-14B-Instruct-2512-BF16"}
    q_path.write_text(json.dumps(q_data), encoding="utf-8")
    errs = "\n".join(pw.validate_spec_against_queue(spec, q_path))
    assert "SEED mismatch" in errs
    assert "MODEL_NAME mismatch" in errs
