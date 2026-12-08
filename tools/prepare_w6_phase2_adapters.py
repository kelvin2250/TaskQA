"""Consolidate, Grassmann-audit, budget-verify, and upload Wave 6 Phase-2/3 adapters.

Collects all 5 orthogonal LoRA `.safetensors` checkpoints for the chosen <=14.0B backbone
(`kru12b` or `min14b`):
  - s1337 base (from `blp27-w5-adapters`, or registry fallback)
  - s2027 M2  (Fact-Locked Stub Refurbishment + Hybrid RRF)
  - s3407 M3  (Clean Asymmetric Cultural Bridge + LoRI)
  - s4099 M4  (BGE-M3 + Reranker + SA-RetRobust)
  - s5150 M3b (Track B Train-Only Distillation SFT)

Verifies exact naming against `kaggle/queue.json` (read-only), runs local PyTorch rank/integrity
and full 5x5 Grassmann subspace overlap auditing (warning if any off-diagonal pair exceeds the
15% M5 kill criterion), checks read-only campaign GPU budget against `runs/level3_goal_budget.json`,
and uploads the verified Kaggle dataset (`blp27-w6-kru12b-adapters` or `blp27-w6-min14b-adapters`)
across `--accounts` while polling until every account is `ready` with exact remote file sizes.

Examples:
    python tools/prepare_w6_phase2_adapters.py --backbone kru12b --accounts acc8 acc9 acc14 --dry-run
    python tools/prepare_w6_phase2_adapters.py --backbone kru12b --accounts acc8 acc9 acc14 --skip-upload
    python tools/prepare_w6_phase2_adapters.py --backbone min14b --accounts acc8 acc9 acc14
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import kaggle_run as kr  # noqa: E402

DEFAULT_ACCOUNTS = ("acc8", "acc9", "acc14")
SAFETENSORS_FILE_PATTERN = r".*\.safetensors$"
DEFAULT_GRASSMANN_THRESHOLD = 0.15
PHASE23_EST_GPU_HOURS = 11.3  # M5 (~1.8h) + M6 (~2.8h) + M7 (~6.7h)
M7_SINGLE_SESSION_EST_HOURS = 6.7
FAILED_STATUSES = frozenset({
    "error",
    "failed",
    "cancelled",
    "canceled",
    "cancelacknowledged",
    "cancelrequested",
    "cancel_acknowledged",
    "cancel_requested",
})


class AdapterValidationError(RuntimeError):
    """Raised when one or more adapter checkpoints fail structural, rank, or integrity checks."""


@dataclass(frozen=True)
class AdapterSpec:
    role: str
    label: str
    stem: str
    source_kind: str  # "w5_dataset" | "registry"
    experiment: str
    run_name: str
    job_id: str
    seed: int
    w5_dataset_slug: str = ""

    @property
    def filename(self) -> str:
        return f"{self.stem}.safetensors"


@dataclass(frozen=True)
class BackboneSpec:
    key: str
    model_name: str
    dataset_slug: str
    m5_job_id: str
    m6_job_id: str
    m7_job_ids: tuple[str, ...]
    expected_rank: int
    adapters: tuple[AdapterSpec, ...]


BACKBONE_SPECS: dict[str, BackboneSpec] = {
    "kru12b": BackboneSpec(
        key="kru12b",
        model_name="krutrim-ai-labs/Krutrim-2-instruct",
        dataset_slug="blp27-w6-kru12b-adapters",
        m5_job_id="W6B-M5a-kru12b-isoc-sweep",
        m6_job_id="W6B-M6a-kru12b-hcdr-grpo",
        m7_job_ids=("W6C-M7a-kru12b-trackA-genmbr", "W6C-M7b-kru12b-trackB-genmbr"),
        expected_rank=32,
        adapters=(
            AdapterSpec(
                role="s1337",
                label="s1337 Base (W5-X3)",
                stem="w5x3_krutrim2_12b",
                source_kind="w5_dataset",
                experiment="E13_unimax_clean_v1",
                run_name="w5x3kru212b",
                job_id="W5-X3-krutrim2-12b-neftune",
                seed=1337,
                w5_dataset_slug="blp27-w5-adapters",
            ),
            AdapterSpec(
                role="s2027",
                label="s2027 M2 Refurb",
                stem="w6m2a_kru_s2027",
                source_kind="registry",
                experiment="E19_m2_stub_refurb_sft",
                run_name="w6m2akrus2027",
                job_id="W6-M2a-kru12b-refurb-s2027",
                seed=2027,
            ),
            AdapterSpec(
                role="s3407",
                label="s3407 M3 LoRI",
                stem="w6m3a_kru_s3407",
                source_kind="registry",
                experiment="E20_m3_clean_bridge_lori",
                run_name="w6m3akrus3407",
                job_id="W6-M3a-kru12b-lori-s3407",
                seed=3407,
            ),
            AdapterSpec(
                role="s4099",
                label="s4099 M4 BGE-M3",
                stem="w6m4a_kru_s4099",
                source_kind="registry",
                experiment="E23_m4_bgem3_retrobust",
                run_name="w6m4akrus4099",
                job_id="W6-M4a-kru12b-bgem3-s4099",
                seed=4099,
            ),
            AdapterSpec(
                role="s5150",
                label="s5150 M3b-SFT",
                stem="w6m3bs1_kru_s5150",
                source_kind="registry",
                experiment="E22_m3b_distill_sft",
                run_name="w6m3bs1krus5150",
                job_id="W6-M3b-S1-kru12b-s5150",
                seed=5150,
            ),
        ),
    ),
    "min14b": BackboneSpec(
        key="min14b",
        model_name="mistralai/Ministral-3-14B-Instruct-2512-BF16",
        dataset_slug="blp27-w6-min14b-adapters",
        m5_job_id="W6B-M5b-min14b-isoc-sweep",
        m6_job_id="W6B-M6b-min14b-hcdr-grpo",
        m7_job_ids=("W6C-M7c-min14b-trackA-genmbr", "W6C-M7d-min14b-trackB-genmbr"),
        expected_rank=32,
        adapters=(
            AdapterSpec(
                role="s1337",
                label="s1337 Base (W5-X2)",
                stem="w5x2_ministral3_14b",
                source_kind="w5_dataset",
                experiment="E13_unimax_clean_v1",
                run_name="w5x2min314b",
                job_id="W5-X2-ministral3-14b-neftune",
                seed=1337,
                w5_dataset_slug="blp27-w5-adapters",
            ),
            AdapterSpec(
                role="s2027",
                label="s2027 M2 Refurb",
                stem="w6m2b_min_s2027",
                source_kind="registry",
                experiment="E19_m2_stub_refurb_sft",
                run_name="w6m2bmins2027",
                job_id="W6-M2b-min14b-refurb-s2027",
                seed=2027,
            ),
            AdapterSpec(
                role="s3407",
                label="s3407 M3 LoRI",
                stem="w6m3c_min_s3407",
                source_kind="registry",
                experiment="E20_m3_clean_bridge_lori",
                run_name="w6m3cmins3407",
                job_id="W6-M3c-min14b-lori-s3407",
                seed=3407,
            ),
            AdapterSpec(
                role="s4099",
                label="s4099 M4 BGE-M3",
                stem="w6m4b_min_s4099",
                source_kind="registry",
                experiment="E23_m4_bgem3_retrobust",
                run_name="w6m4bmins4099",
                job_id="W6-M4b-min14b-bgem3-s4099",
                seed=4099,
            ),
            AdapterSpec(
                role="s5150",
                label="s5150 M3b-SFT",
                stem="w6m3bs2_min_s5150",
                source_kind="registry",
                experiment="E22_m3b_distill_sft",
                run_name="w6m3bs2mins5150",
                job_id="W6-M3b-S2-min14b-s5150",
                seed=5150,
            ),
        ),
    ),
}


# ----------------------------------------------------------------------------- queue cross-check
def _collect_queue_adapter_stems(job: dict[str, Any]) -> set[str]:
    stems: set[str] = set()
    s = job.get("set") or {}
    for sp in s.get("MERGE_SWEEP_SPECS") or []:
        stems.update(sp.get("adapters") or [])
        for grp in sp.get("basin_groups") or sp.get("basins") or []:
            if isinstance(grp, dict):
                stems.update(grp.get("adapters") or [])
            elif isinstance(grp, list):
                for item in grp:
                    stems.add(item["adapter"] if isinstance(item, dict) else item)
    init_sp = s.get("INIT_MERGE_SPEC") or {}
    if isinstance(init_sp, dict):
        stems.update(init_sp.get("adapters") or [])
    stems.update(s.get("MERGE_ADAPTERS") or [])
    return stems


def validate_spec_against_queue(spec: BackboneSpec, queue_path: Path) -> list[str]:
    """Read-only cross-validation that BACKBONE_SPECS matches `kaggle/queue.json`."""
    errors: list[str] = []

    # Verify pairwise non-substring uniqueness for Kaggle's `find_adapter_file(sub)`
    stems = [a.stem for a in spec.adapters]
    for i, s1 in enumerate(stems):
        if s1 in spec.dataset_slug:
            errors.append(f"Adapter stem '{s1}' is a substring of dataset slug '{spec.dataset_slug}'")
        for j, s2 in enumerate(stems):
            if i != j and s1 in s2:
                errors.append(f"Adapter stem '{s1}' is a substring of '{s2}' (breaks find_adapter_file uniqueness)")

    if not queue_path.exists():
        errors.append(f"Queue file not found: {queue_path}")
        return errors

    queue = json.loads(queue_path.read_text(encoding="utf-8"))
    jobs_by_id = {j["id"]: j for j in queue.get("jobs") or [] if isinstance(j, dict) and "id" in j}
    spec_stems = set(stems)

    for jid in (spec.m5_job_id, spec.m6_job_id, *spec.m7_job_ids):
        job = jobs_by_id.get(jid)
        if job is None:
            errors.append(f"Missing Phase-2/3 job '{jid}' in {queue_path}")
            continue
        job_set = job.get("set") or {}
        if job_set.get("MODEL_NAME") and job_set.get("MODEL_NAME") != spec.model_name:
            errors.append(
                f"Job '{jid}' MODEL_NAME mismatch: queue={job_set.get('MODEL_NAME')!r}, spec={spec.model_name!r}"
            )
        ds_list = job.get("datasets") or []
        if spec.dataset_slug not in ds_list:
            errors.append(f"Job '{jid}' mounts datasets={ds_list}, missing '{spec.dataset_slug}'")
        ref_stems = _collect_queue_adapter_stems(job)
        missing_in_spec = sorted(ref_stems - spec_stems)
        if missing_in_spec:
            errors.append(f"Job '{jid}' expects adapter stems not in BACKBONE_SPECS[{spec.key}]: {missing_in_spec}")
        if jid == spec.m5_job_id:
            extra_in_spec = sorted(spec_stems - ref_stems)
            if extra_in_spec:
                errors.append(f"BACKBONE_SPECS[{spec.key}] has stems unused by {jid}: {extra_in_spec}")

    for adp in spec.adapters:
        job = jobs_by_id.get(adp.job_id)
        if job is None:
            # W5-X2/W5-X3 might be archived in older queues; only require W6 jobs strictly if present
            if adp.source_kind == "registry":
                errors.append(f"Missing Phase-1B source job '{adp.job_id}' in {queue_path}")
            continue
        if job.get("experiment") != adp.experiment:
            errors.append(
                f"Job '{adp.job_id}' experiment mismatch: queue={job.get('experiment')!r}, spec={adp.experiment!r}"
            )
        if job.get("name") != adp.run_name:
            errors.append(
                f"Job '{adp.job_id}' name mismatch: queue={job.get('name')!r}, spec={adp.run_name!r}"
            )
        src_set = job.get("set") or {}
        if src_set.get("MODEL_NAME") and src_set.get("MODEL_NAME") != spec.model_name:
            errors.append(
                f"Job '{adp.job_id}' MODEL_NAME mismatch: queue={src_set.get('MODEL_NAME')!r}, spec={spec.model_name!r}"
            )
        if "SEED" in src_set and int(src_set["SEED"]) != adp.seed:
            errors.append(
                f"Job '{adp.job_id}' SEED mismatch: queue={src_set['SEED']!r}, spec={adp.seed!r}"
            )
    return errors


# ----------------------------------------------------------------------------- registry resolution
def read_registry_entries(registry_path: Path) -> list[dict[str, Any]]:
    if not registry_path.exists():
        return []
    raw = json.loads(registry_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON list in {registry_path}, got {type(raw).__name__}")
    return raw


def _is_smoke_entry(entry: dict[str, Any]) -> bool:
    ovr = entry.get("overrides") or {}
    dev = entry.get("dev") or {}
    return str(ovr.get("RUN_MODE") or "").lower() == "smoke" or str(dev.get("run_mode") or "").lower() == "smoke"


def entry_is_completed(entry: dict[str, Any]) -> bool:
    """True when the registry record proves a completed non-failed run.

    Note: `tools/scheduler.py` populates `dev` and `fetched_to` via `kaggle_run.py fetch`
    without updating `status` from `"queued"` to `"complete"`, so either `status == "complete"`
    or a non-failed entry with `dev["BS_F1"]` counts as completed.
    """
    st = str(entry.get("status") or "").lower()
    if st in FAILED_STATUSES:
        return False
    if st == "complete":
        return True
    dev = entry.get("dev")
    return isinstance(dev, dict) and "BS_F1" in dev and str(dev.get("run_mode") or "").lower() != "smoke"


def _latest_entries_by_kernel(entries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse duplicate `kernel_id` records to the latest push per `kernel_id`.

    `kaggle kernels output <owner>/<slug>` always downloads the latest pushed version of
    a kernel, so an older completed push of the same `kernel_id` is overwritten once a
    newer version is pushed to that `kernel_id`.
    """
    latest: dict[str, tuple[tuple[str, int, int], dict[str, Any]]] = {}
    for idx, e in enumerate(entries):
        if not isinstance(e, dict):
            continue
        kid = e.get("kernel_id")
        if not kid:
            continue
        ver_raw = e.get("version")
        try:
            ver_num = int(ver_raw) if ver_raw is not None else 0
        except (TypeError, ValueError):
            ver_num = 0
        push_key = (str(e.get("pushed_at") or ""), ver_num, idx)
        prev = latest.get(kid)
        if prev is None or push_key >= prev[0]:
            latest[kid] = (push_key, e)
    return [pair[1] for pair in latest.values()]


def rank_registry_candidates(
    entries: Sequence[dict[str, Any]],
    experiment: str,
    run_name: str,
    preferred_accounts: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Return deduplicated non-smoke candidate entries for `(experiment, run_name)`, best first."""
    pref = set(preferred_accounts or ())
    collapsed = _latest_entries_by_kernel(entries)
    matches = [
        e
        for e in collapsed
        if e.get("experiment") == experiment
        and e.get("name") == run_name
        and not _is_smoke_entry(e)
    ]
    if not matches:
        return []

    def _rank_key(e: dict[str, Any]) -> tuple[int, int, str, int, int]:
        st = str(e.get("status") or "").lower()
        is_completed = 1 if entry_is_completed(e) else 0
        not_failed = 0 if st in FAILED_STATUSES else 1
        pushed_at = str(e.get("pushed_at") or "")
        has_fetched = 1 if bool(e.get("fetched_to")) else 0
        in_pref = 1 if (pref and e.get("account") in pref) else 0
        return (is_completed, not_failed, pushed_at, has_fetched, in_pref)

    return sorted(matches, key=_rank_key, reverse=True)


def resolve_registry_entry(
    entries: Sequence[dict[str, Any]],
    experiment: str,
    run_name: str,
    preferred_accounts: Sequence[str] | None = None,
) -> dict[str, Any] | None:
    """Select the best matching non-smoke entry for `(experiment, run_name)` from `registry.json`."""
    cands = rank_registry_candidates(entries, experiment, run_name, preferred_accounts=preferred_accounts)
    return cands[0] if cands else None


def resolve_adapter_plan(
    spec: BackboneSpec,
    entries: Sequence[dict[str, Any]],
    staging_root: Path,
    preferred_accounts: Sequence[str] | None = None,
    check_live_status: bool = False,
    skip_download: bool = False,
) -> list[dict[str, Any]]:
    """Resolve source locations for all 5 adapters without mutating disk or network (unless `check_live_status`)."""
    stage_dir = staging_root / spec.dataset_slug
    plan: list[dict[str, Any]] = []

    for adp in spec.adapters:
        dst_path = stage_dir / adp.filename
        cands = rank_registry_candidates(entries, adp.experiment, adp.run_name, preferred_accounts=preferred_accounts)
        top_entry = cands[0] if cands else None

        item: dict[str, Any] = {
            "role": adp.role,
            "label": adp.label,
            "stem": adp.stem,
            "filename": adp.filename,
            "job_id": adp.job_id,
            "experiment": adp.experiment,
            "run_name": adp.run_name,
            "dst_path": dst_path,
            "ready": False,
            "source_mode": "missing",
            "local_src": None,
            "entry": top_entry,
            "status_note": "NOT FOUND IN REGISTRY",
        }

        if skip_download:
            if dst_path.is_file() and dst_path.stat().st_size > 0:
                item.update(
                    ready=True,
                    source_mode="staged_only",
                    local_src=dst_path,
                    status_note=f"STAGED_LOCAL ({dst_path.stat().st_size / (1024**2):.1f} MB; --skip-download)",
                )
            else:
                item.update(
                    ready=False,
                    source_mode="missing",
                    status_note=f"MISSING IN STAGING DIR ({dst_path.name}; --skip-download)",
                )
            plan.append(item)
            continue

        if adp.source_kind == "w5_dataset":
            w5_file = staging_root / adp.w5_dataset_slug / adp.filename
            if w5_file.is_file() and w5_file.stat().st_size > 0:
                item.update(
                    ready=True,
                    source_mode="local_w5",
                    local_src=w5_file,
                    status_note=f"LOCAL_W5 ({w5_file.stat().st_size / (1024**2):.1f} MB)",
                )
                plan.append(item)
                continue

        if top_entry is None:
            if dst_path.is_file() and dst_path.stat().st_size > 0:
                item.update(
                    source_mode="staged_only",
                    local_src=dst_path,
                    status_note=f"STAGED_LOCAL_ONLY ({dst_path.stat().st_size / (1024**2):.1f} MB; not in registry)",
                )
            plan.append(item)
            continue

        st = str(top_entry.get("status") or "unknown").lower()
        dev = top_entry.get("dev") or {}
        dev_str = f"BS_F1={dev['BS_F1']:.2f}" if isinstance(dev, dict) and "BS_F1" in dev else "no_dev_score"

        if entry_is_completed(top_entry):
            item.update(
                ready=True,
                entry=top_entry,
                source_mode="registry_fallback" if adp.source_kind == "w5_dataset" else "registry",
                status_note=f"READY ({top_entry['account']}:{top_entry['kernel_id']}, {dev_str})",
            )
        elif st in FAILED_STATUSES:
            item.update(
                ready=False,
                entry=top_entry,
                source_mode="registry_failed",
                status_note=f"FAILED ({st}: {top_entry['account']}:{top_entry['kernel_id']})",
            )
        elif check_live_status:
            # Probe unconfirmed non-failed candidates newest-first so an older completed account isn't masked by a newer failed retry
            live_pending: tuple[dict[str, Any], str] | None = None
            live_failed: tuple[dict[str, Any], str] | None = None
            resolved_live = False
            for cand in cands:
                cst = str(cand.get("status") or "unknown").lower()
                if cst in FAILED_STATUSES:
                    continue
                live_st = str(kr.kernel_status(cand) or "unknown").lower()
                if live_st == "complete":
                    item.update(
                        ready=True,
                        entry=cand,
                        source_mode="registry_fallback" if adp.source_kind == "w5_dataset" else "registry",
                        status_note=f"READY_LIVE (complete: {cand['account']}:{cand['kernel_id']})",
                    )
                    resolved_live = True
                    break
                if live_st in FAILED_STATUSES:
                    if live_failed is None:
                        live_failed = (cand, live_st)
                elif live_pending is None:
                    live_pending = (cand, live_st)
            if not resolved_live:
                if live_pending is not None:
                    cand, live_st = live_pending
                    item.update(
                        ready=False,
                        entry=cand,
                        source_mode="registry_pending",
                        status_note=f"IN_PROGRESS_LIVE ({live_st}: {cand['account']}:{cand['kernel_id']})",
                    )
                elif live_failed is not None:
                    cand, live_st = live_failed
                    item.update(
                        ready=False,
                        entry=cand,
                        source_mode="registry_failed",
                        status_note=f"FAILED_LIVE ({live_st}: {cand['account']}:{cand['kernel_id']})",
                    )
                else:
                    item.update(
                        ready=False,
                        entry=top_entry,
                        source_mode="registry_pending",
                        status_note=f"PENDING_IN_REGISTRY (status={st}, {dev_str}, {top_entry['account']}:{top_entry['kernel_id']})",
                    )
        else:
            item.update(
                ready=False,
                entry=top_entry,
                source_mode="registry_pending",
                status_note=f"PENDING_IN_REGISTRY (status={st}, {dev_str}, {top_entry['account']}:{top_entry['kernel_id']})",
            )
        plan.append(item)
    return plan


# ----------------------------------------------------------------------------- download & collection
def select_downloaded_adapter_file(dl_dir: Path, kernel_id: str = "") -> Path:
    """Pick the single canonical `lora.safetensors` downloaded from a Kaggle kernel output."""
    hits = sorted(p for p in dl_dir.rglob("*.safetensors") if p.is_file() and p.stat().st_size > 0)
    if not hits:
        raise FileNotFoundError(
            f"No non-empty `.safetensors` file downloaded for kernel '{kernel_id}' in {dl_dir}"
        )
    if len(hits) == 1:
        return hits[0]

    non_temp = [p for p in hits if "_trained_adapter" not in p.parts]
    cand = non_temp if non_temp else hits
    if len(cand) == 1:
        return cand[0]

    best_hits = [p for p in cand if "best_model" in p.parts and p.name == "lora.safetensors"]
    if len(best_hits) == 1:
        return best_hits[0]

    lora_hits = [p for p in cand if p.name == "lora.safetensors"]
    if len(lora_hits) == 1:
        return lora_hits[0]

    raise RuntimeError(
        f"Ambiguous `.safetensors` outputs for kernel '{kernel_id}' ({len(hits)} files): "
        + ", ".join(str(p.relative_to(dl_dir)) for p in hits)
    )


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            if dst.samefile(src):
                return
        except OSError:
            pass
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)


def _download_kernel_safetensors(entry: dict[str, Any], dl_dir: Path) -> Path:
    acc = kr.account(entry["account"])
    kernel_id = entry["kernel_id"]
    out = kr.kaggle(
        acc,
        "kernels",
        "output",
        kernel_id,
        "-p",
        str(dl_dir),
        "-o",
        "-q",
        "--file-pattern",
        SAFETENSORS_FILE_PATTERN,
        "--page-size",
        "200",
        check=False,
    )
    try:
        return select_downloaded_adapter_file(dl_dir, kernel_id=kernel_id)
    except FileNotFoundError as exc:
        tail = "\n".join(out.strip().splitlines()[-15:]) if out.strip() else "(empty Kaggle CLI output)"
        raise FileNotFoundError(f"{exc}\nKaggle CLI output:\n{tail}") from exc


def collect_adapters(
    spec: BackboneSpec,
    plan: list[dict[str, Any]],
    staging_root: Path,
    skip_download: bool = False,
    force_download: bool = False,
) -> tuple[dict[str, Path], dict[str, dict[str, Any]]]:
    """Download/collect all 5 `.safetensors` files into `staging_root / spec.dataset_slug`."""
    stage_dir = staging_root / spec.dataset_slug
    stage_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = stage_dir / "adapters_manifest.json"
    existing_manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing_manifest = {}

    if skip_download:
        missing_local = [
            item["filename"]
            for item in plan
            if not (item["dst_path"].is_file() and item["dst_path"].stat().st_size > 0)
        ]
        if missing_local:
            raise FileNotFoundError(
                f"--skip-download set, but missing staged adapters in {stage_dir}: {missing_local}"
            )
    else:
        not_ready = [f"{item['role']} ({item['job_id']}: {item['status_note']})" for item in plan if not item["ready"]]
        if not_ready:
            raise RuntimeError(
                f"Cannot consolidate '{spec.key}': {len(not_ready)}/5 adapters are not ready:\n  - "
                + "\n  - ".join(not_ready)
            )

    collected: dict[str, Path] = {}
    provenance: dict[str, dict[str, Any]] = {}

    for item in plan:
        stem = item["stem"]
        fname = item["filename"]
        dst: Path = item["dst_path"]
        entry = item.get("entry")

        if skip_download:
            print(f"  [SKIP-DL ] {fname:<34} -> {dst.stat().st_size / (1024**2):6.1f} MB (existing staged)", flush=True)
            prev = existing_manifest.get("adapters", existing_manifest).get(fname, {})
            provenance[fname] = {
                "role": item["role"],
                "job_id": item["job_id"],
                "source_mode": "existing_staged",
                "source_account": prev.get("source_account") or (entry["account"] if entry else None),
                "source_kernel": prev.get("source_kernel") or (entry["kernel_id"] if entry else None),
                "pushed_at": prev.get("pushed_at") or (entry.get("pushed_at") if entry else None),
            }
            collected[stem] = dst
            continue

        if item["source_mode"] == "local_w5":
            src: Path = item["local_src"]
            _link_or_copy(src, dst)
            print(f"  [LOCAL-W5] {fname:<34} <- {src} ({dst.stat().st_size / (1024**2):6.1f} MB)", flush=True)
            provenance[fname] = {
                "role": item["role"],
                "job_id": item["job_id"],
                "source_mode": "local_w5",
                "source_dataset": "blp27-w5-adapters",
                "source_path": str(src),
                "source_account": entry["account"] if entry else None,
                "source_kernel": entry["kernel_id"] if entry else None,
                "version": entry.get("version") if entry else None,
                "pushed_at": entry.get("pushed_at") if entry else None,
                "dev_bs_f1": (entry.get("dev") or {}).get("BS_F1") if entry else None,
            }
            collected[stem] = dst
            continue

        assert entry is not None, f"Internal error: missing registry entry for {fname}"
        prev_entries = existing_manifest.get("adapters", existing_manifest)
        prev = prev_entries.get(fname, {}) if isinstance(prev_entries, dict) else {}
        pushed_at_val = entry.get("pushed_at")
        ver_match = (
            prev.get("version") == entry.get("version")
            if (prev.get("version") is not None or entry.get("version") is not None)
            else True
        )
        cache_hit = (
            not force_download
            and bool(pushed_at_val)
            and dst.is_file()
            and dst.stat().st_size > 0
            and prev.get("source_kernel") == entry["kernel_id"]
            and prev.get("pushed_at") == pushed_at_val
            and prev.get("size_bytes") == dst.stat().st_size
            and ver_match
            and (not prev.get("sha256") or prev.get("sha256") == _sha256_file(dst))
        )
        if cache_hit:
            print(
                f"  [CACHED  ] {fname:<34} <- {entry['account']}:{entry['kernel_id']} "
                f"({dst.stat().st_size / (1024**2):6.1f} MB)",
                flush=True,
            )
        else:
            print(
                f"  [DOWNLOAD] {fname:<34} <- {entry['account']}:{entry['kernel_id']} "
                f"(--file-pattern '{SAFETENSORS_FILE_PATTERN}')",
                flush=True,
            )
            with tempfile.TemporaryDirectory(prefix=f"._dl_{stem}_", dir=str(stage_dir)) as td:
                src_dl = _download_kernel_safetensors(entry, Path(td))
                tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
                if tmp_dst.exists():
                    tmp_dst.unlink()
                shutil.move(str(src_dl), str(tmp_dst))
                os.replace(tmp_dst, dst)
            print(
                f"             saved {dst.name} ({dst.stat().st_size / (1024**2):6.1f} MB)",
                flush=True,
            )

        provenance[fname] = {
            "role": item["role"],
            "job_id": item["job_id"],
            "source_mode": item["source_mode"],
            "source_account": entry["account"],
            "source_kernel": entry["kernel_id"],
            "version": entry.get("version"),
            "pushed_at": pushed_at_val,
            "dev_bs_f1": (entry.get("dev") or {}).get("BS_F1"),
        }
        collected[stem] = dst

    # Guard against stray `.safetensors` files in stage_dir that could break `find_adapter_file`
    expected_st_names = {item["filename"] for item in plan}
    stray = sorted(p.name for p in stage_dir.glob("*.safetensors") if p.name not in expected_st_names)
    if stray:
        raise AdapterValidationError(
            f"Unexpected extra `.safetensors` files found in {stage_dir}: {stray}. "
            f"Remove them so Kaggle `find_adapter_file` stays unambiguous."
        )

    return collected, provenance


# ----------------------------------------------------------------------------- PyTorch Grassmann & rank audit
def qr_svd_lowrank(sB: torch.Tensor, A: torch.Tensor, svd_topk: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact QR-SVD of low-rank matrix `sB @ A` without forming dense `(d_out, d_in)`."""
    Q_b, R_b = torch.linalg.qr(sB, mode="reduced")
    Q_a, R_a = torch.linalg.qr(A.T, mode="reduced")
    U_sm, S, Vh_sm = torch.linalg.svd(R_b @ R_a.T, full_matrices=False)
    if S.numel() == 0:
        return Q_b[:, :1], torch.zeros(1, device=sB.device, dtype=torch.float32), Q_a[:, :1].T
    r_keep = S.numel() if svd_topk <= 0 else min(S.numel(), int(svd_topk))
    s0 = float(S[0].item())
    r_eff = max(1, int((S[:r_keep] > (s0 * 1e-6)).sum().item())) if s0 > 0.0 else 1
    r_eff = min(r_eff, r_keep)
    U = Q_b @ U_sm[:, :r_eff]
    S_top = S[:r_eff]
    Vh = Vh_sm[:r_eff, :] @ Q_a.T
    return U, S_top, Vh


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@torch.no_grad()
def audit_adapters_rank_and_grassmann(
    adapter_paths: dict[str, Path],
    expected_rank: int = 32,
    max_overlap_warn: float = DEFAULT_GRASSMANN_THRESHOLD,
    max_layers: int = 0,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Verify tensor/rank integrity across all adapters and compute full KxK Grassmann overlap."""
    dev = _resolve_device(device)
    names = list(adapter_paths.keys())
    K = len(names)
    if K == 0:
        raise AdapterValidationError("No adapter files provided for Grassmann & rank audit.")

    per_adapter: dict[str, dict[str, Any]] = {}
    ref_a_keys: list[str] | None = None
    ref_shapes: dict[str, tuple[int, int]] | None = None
    errors: list[str] = []
    sha_to_names: dict[str, list[str]] = {}

    # Phase 1: Full structural, shape, rank, dtype, finiteness, and non-zero validation across ALL layers
    for nm in names:
        p = Path(adapter_paths[nm])
        if not p.is_file() or p.stat().st_size == 0:
            raise AdapterValidationError(f"Adapter '{nm}' missing or empty: {p}")
        sha = _sha256_file(p)
        sha_to_names.setdefault(sha, []).append(nm)

        try:
            with safe_open(str(p), framework="pt", device="cpu") as f:
                all_keys = sorted(f.keys())
                a_keys = [k for k in all_keys if k.endswith("lora_A")]
                b_keys = [k for k in all_keys if k.endswith("lora_B")]
                if not a_keys:
                    errors.append(f"[{nm}] No `*lora_A` tensors found (keys={len(all_keys)})")
                    continue
                b_set = set(b_keys)
                expected_b = [ka[:-6] + "lora_B" for ka in a_keys]
                missing_b = [kb for kb in expected_b if kb not in b_set]
                orphan_b = sorted(b_set - set(expected_b))
                if missing_b:
                    errors.append(f"[{nm}] Missing {len(missing_b)} matching lora_B keys (e.g. {missing_b[0]})")
                if orphan_b:
                    errors.append(f"[{nm}] Found {len(orphan_b)} orphan lora_B keys (e.g. {orphan_b[0]})")

                ranks_found: set[int] = set()
                dtypes_found: set[str] = set()
                layer_shapes: dict[str, tuple[int, int]] = {}
                max_abs_b = 0.0
                nonfinite_layers: list[str] = []
                shape_errors: list[str] = []

                for ka in a_keys:
                    kb = ka[:-6] + "lora_B"
                    if kb not in b_set:
                        continue
                    tA = f.get_tensor(ka)
                    tB = f.get_tensor(kb)
                    dtypes_found.add(str(tA.dtype))
                    dtypes_found.add(str(tB.dtype))
                    if tA.ndim != 2 or tB.ndim != 2:
                        shape_errors.append(f"{ka}: A.ndim={tA.ndim}, B.ndim={tB.ndim}")
                        continue
                    if tA.numel() == 0 or tB.numel() == 0:
                        shape_errors.append(f"{ka}: empty tensor A{tuple(tA.shape)} / B{tuple(tB.shape)}")
                        continue
                    if tA.shape[0] != tB.shape[1]:
                        shape_errors.append(f"{ka}: rank mismatch A{tuple(tA.shape)} vs B{tuple(tB.shape)}")
                        continue
                    if not bool(torch.isfinite(tA).all().item()) or not bool(torch.isfinite(tB).all().item()):
                        nonfinite_layers.append(ka)
                    r_layer = int(tA.shape[0])
                    ranks_found.add(r_layer)
                    layer_shapes[ka] = (int(tB.shape[0]), int(tA.shape[1]))
                    b_max = float(tB.float().abs().max().item()) if tB.numel() > 0 else 0.0
                    if b_max > max_abs_b:
                        max_abs_b = b_max

                if shape_errors:
                    errors.append(f"[{nm}] Shape/rank mismatches ({len(shape_errors)}): {shape_errors[:3]}")
                if nonfinite_layers:
                    errors.append(f"[{nm}] Non-finite (NaN/Inf) weights in {len(nonfinite_layers)} layers: {nonfinite_layers[:3]}")
                if expected_rank > 0 and ranks_found != {expected_rank}:
                    errors.append(f"[{nm}] Observed ranks {sorted(ranks_found)} != expected_rank={expected_rank}")
                if max_abs_b < 1e-12:
                    errors.append(f"[{nm}] All lora_B tensors are identically zero (max_abs={max_abs_b:.2e}); adapter untrained/corrupt")

                if ref_a_keys is None:
                    ref_a_keys = a_keys
                    ref_shapes = layer_shapes
                else:
                    if a_keys != ref_a_keys:
                        only_cur = sorted(set(a_keys) - set(ref_a_keys))
                        only_ref = sorted(set(ref_a_keys) - set(a_keys))
                        errors.append(
                            f"[{nm}] Layer key set differs from '{names[0]}' "
                            f"(+{len(only_cur)}/-{len(only_ref)}; e.g. +{only_cur[:1]} -{only_ref[:1]})"
                        )
                    elif ref_shapes is not None:
                        diff_sh = [
                            f"{k}: {layer_shapes.get(k)} != {ref_shapes.get(k)}"
                            for k in ref_a_keys
                            if layer_shapes.get(k) != ref_shapes.get(k)
                        ]
                        if diff_sh:
                            errors.append(f"[{nm}] Layer (d_out, d_in) shape mismatch vs '{names[0]}': {diff_sh[:3]}")

                per_adapter[nm] = {
                    "filename": p.name,
                    "size_bytes": p.stat().st_size,
                    "size_mb": round(p.stat().st_size / (1024**2), 2),
                    "sha256": sha,
                    "n_tensors": len(all_keys),
                    "n_lora_A": len(a_keys),
                    "n_lora_B": len(b_keys),
                    "ranks": sorted(ranks_found),
                    "rank": sorted(ranks_found)[0] if len(ranks_found) == 1 else sorted(ranks_found),
                    "expected_rank_ok": (expected_rank <= 0 or ranks_found == {expected_rank}),
                    "dtypes": sorted(dtypes_found),
                    "max_abs_lora_B": round(max_abs_b, 6),
                }
        except Exception as exc:
            errors.append(f"[{nm}] Failed reading safetensors '{p.name}': {type(exc).__name__}: {exc}")
            continue

    if errors:
        raise AdapterValidationError("Adapter structural/rank validation FAILED:\n  - " + "\n  - ".join(errors))

    duplicate_groups = [grp for grp in sha_to_names.values() if len(grp) > 1]

    assert ref_a_keys is not None
    eval_keys = list(ref_a_keys)
    if max_layers > 0 and len(eval_keys) > max_layers:
        step_l = max(1, len(eval_keys) // max_layers)
        eval_keys = eval_keys[::step_l][:max_layers]

    sum_m = np.zeros((K, K), dtype=np.float64)
    sum_l = np.zeros((K, K), dtype=np.float64)
    sum_r = np.zeros((K, K), dtype=np.float64)
    eff_ranks: dict[str, list[int]] = {nm: [] for nm in names}
    stable_ranks: dict[str, list[float]] = {nm: [] for nm in names}
    orth_err_a: dict[str, list[float]] = {nm: [] for nm in names}

    # Phase 2: Stream layer-by-layer QR-SVD & pairwise Grassmann subspace overlap
    with contextlib.ExitStack() as stack:
        handles = {nm: stack.enter_context(safe_open(str(adapter_paths[nm]), framework="pt", device="cpu")) for nm in names}
        for ka in eval_keys:
            kb = ka[:-6] + "lora_B"
            Us: list[torch.Tensor] = []
            Vhs: list[torch.Tensor] = []
            rs: list[int] = []

            for nm in names:
                A_k = handles[nm].get_tensor(ka).to(dev, dtype=torch.float32)
                B_k = handles[nm].get_tensor(kb).to(dev, dtype=torch.float32)
                r_nom = int(A_k.size(0))
                gram_a = A_k @ A_k.T
                eye_r = torch.eye(r_nom, device=dev, dtype=torch.float32)
                orth_err_a[nm].append(float((gram_a - eye_r).abs().max().item()))

                a_zero = float(A_k.abs().max().item()) < 1e-12
                b_zero = float(B_k.abs().max().item()) < 1e-12
                if a_zero:
                    U_k = torch.zeros((B_k.size(0), 1), device=dev, dtype=torch.float32)
                    Vh_k = torch.zeros((1, A_k.size(1)), device=dev, dtype=torch.float32)
                    eff_ranks[nm].append(0)
                    stable_ranks[nm].append(0.0)
                    rs.append(1)
                elif b_zero:
                    Q_a, _ = torch.linalg.qr(A_k.T, mode="reduced")
                    U_k = torch.zeros((B_k.size(0), Q_a.size(1)), device=dev, dtype=torch.float32)
                    Vh_k = Q_a.T
                    eff_ranks[nm].append(0)
                    stable_ranks[nm].append(0.0)
                    rs.append(max(1, Q_a.size(1)))
                else:
                    U_k, S_k, Vh_k = qr_svd_lowrank(B_k, A_k)
                    r_eff = int(S_k.numel())
                    s0 = float(S_k[0].item())
                    srank = float(S_k.square().sum().item() / max(1e-12, s0 * s0)) if s0 > 0.0 else 0.0
                    eff_ranks[nm].append(r_eff)
                    stable_ranks[nm].append(srank)
                    rs.append(max(1, min(U_k.size(1), Vh_k.size(0))))

                Us.append(U_k)
                Vhs.append(Vh_k)

            for i in range(K):
                sum_m[i, i] += 1.0
                sum_l[i, i] += 1.0
                sum_r[i, i] += 1.0
                for j in range(i + 1, K):
                    r_min = float(max(1, min(rs[i], rs[j])))
                    ov_r = float((Vhs[i] @ Vhs[j].T).square().sum().item()) / r_min
                    ov_l = float((Us[i].T @ Us[j]).square().sum().item()) / r_min
                    ov_r = min(1.0, max(0.0, ov_r))
                    ov_l = min(1.0, max(0.0, ov_l))
                    ov_m = min(1.0, max(0.0, 0.5 * (ov_r + ov_l)))
                    sum_r[i, j] = sum_r[j, i] = sum_r[i, j] + ov_r
                    sum_l[i, j] = sum_l[j, i] = sum_l[i, j] + ov_l
                    sum_m[i, j] = sum_m[j, i] = sum_m[i, j] + ov_m

    denom = float(max(1, len(eval_keys)))
    mat_m = (sum_m / denom).tolist()
    mat_l = (sum_l / denom).tolist()
    mat_r = (sum_r / denom).tolist()

    for nm in names:
        er = eff_ranks[nm]
        sr = stable_ranks[nm]
        oa = orth_err_a[nm]
        per_adapter[nm].update(
            mean_eff_rank=round(float(np.mean(er)), 2) if er else 0.0,
            min_eff_rank=int(min(er)) if er else 0,
            max_eff_rank=int(max(er)) if er else 0,
            mean_stable_rank=round(float(np.mean(sr)), 2) if sr else 0.0,
            lora_A_orthonormal=bool(oa and float(np.max(oa)) < 1e-4),
        )

    offdiag_pairs: list[dict[str, Any]] = []
    exceeding_pairs: list[dict[str, Any]] = []
    for i in range(K):
        for j in range(i + 1, K):
            rec = {
                "pair": [names[i], names[j]],
                "mean_overlap": round(float(mat_m[i][j]), 5),
                "left_overlap": round(float(mat_l[i][j]), 5),
                "right_overlap": round(float(mat_r[i][j]), 5),
            }
            offdiag_pairs.append(rec)
            if mat_m[i][j] > max_overlap_warn:
                exceeding_pairs.append(rec)

    max_off_m = max((p["mean_overlap"] for p in offdiag_pairs), default=0.0)
    max_off_l = max((p["left_overlap"] for p in offdiag_pairs), default=0.0)
    max_off_r = max((p["right_overlap"] for p in offdiag_pairs), default=0.0)

    return {
        "device": str(dev),
        "adapters": names,
        "expected_rank": expected_rank,
        "threshold": float(max_overlap_warn),
        "n_layers_audited": len(eval_keys),
        "n_layers_total": len(ref_a_keys),
        "per_adapter": per_adapter,
        "mean_overlap": [[round(v, 5) for v in row] for row in mat_m],
        "left_overlap": [[round(v, 5) for v in row] for row in mat_l],
        "right_overlap": [[round(v, 5) for v in row] for row in mat_r],
        "max_offdiag": round(float(max_off_m), 5),
        "max_left_offdiag": round(float(max_off_l), 5),
        "max_right_offdiag": round(float(max_off_r), 5),
        "offdiag_pairs": offdiag_pairs,
        "exceeding_pairs": exceeding_pairs,
        "duplicate_sha256_groups": duplicate_groups,
        "passed_m5_orthogonality": (len(exceeding_pairs) == 0 and len(duplicate_groups) == 0),
    }


def format_grassmann_report(report: dict[str, Any]) -> str:
    """Render human-readable rank/integrity table and full KxK Grassmann matrix (%)."""
    names: list[str] = report["adapters"]
    mat_m: list[list[float]] = report["mean_overlap"]
    thr_pct = report["threshold"] * 100.0

    lines: list[str] = [
        f"=== PyTorch Rank & Grassmann Subspace Audit ({report['n_layers_audited']}/{report['n_layers_total']} layers on {report['device']}) ===",
        "Adapter Integrity & Effective Rank:",
    ]
    for nm in names:
        st = report["per_adapter"][nm]
        lori_tag = " [LoRI-orthA]" if st.get("lora_A_orthonormal") else ""
        lines.append(
            f"  {nm:<22} | rank={st['rank']} (eff {st['min_eff_rank']}..{st['max_eff_rank']}, mean={st['mean_eff_rank']:.1f}, "
            f"srank={st['mean_stable_rank']:.1f}) | layers={st['n_lora_A']} | {st['size_mb']:6.1f} MB | "
            f"sha256={st['sha256'][:12]}{lori_tag}"
        )

    col_w = max(12, max(len(n) for n in names) + 2)
    exceeding_set = {
        frozenset(p["pair"])
        for p in (report.get("exceeding_pairs") or [])
        if isinstance(p, dict) and len(p.get("pair") or ()) == 2
    }
    lines.append("")
    lines.append(f"Pairwise Mean Grassmann Overlap Matrix (%) [M5 kill limit <= {thr_pct:.1f}%]:")
    header = " " * col_w + "".join(f"{n} ".rjust(col_w) for n in names)
    lines.append(header)
    for i, nm in enumerate(names):
        row_cells = []
        for j, val in enumerate(mat_m[i]):
            pct = val * 100.0
            is_exc = i != j and (frozenset((nm, names[j])) in exceeding_set)
            flag = "!" if is_exc else " "
            row_cells.append(f"{pct:6.2f}%{flag}".rjust(col_w))
        lines.append(f"{nm:<{col_w}}" + "".join(row_cells))

    lines.append("")
    lines.append(
        f"Max Off-Diagonal Grassmann Overlap: mean={report['max_offdiag']*100:.2f}% "
        f"(col/U={report['max_left_offdiag']*100:.2f}%, row/V={report['max_right_offdiag']*100:.2f}%)"
    )

    if report.get("duplicate_sha256_groups"):
        lines.append(
            f"WARNING [DUPLICATE CHECKPOINT]: Identical SHA-256 detected across adapters: {report['duplicate_sha256_groups']}"
        )

    if report["exceeding_pairs"]:
        lines.append(
            f"WARNING [M5 KILL CRITERION]: {len(report['exceeding_pairs'])} pair(s) exceed {thr_pct:.1f}% Grassmann overlap!"
        )
        for p in report["exceeding_pairs"]:
            a, b = p["pair"]
            lines.append(
                f"  !! {a} vs {b}: mean={p['mean_overlap']*100:.2f}% "
                f"(col/U={p['left_overlap']*100:.2f}%, row/V={p['right_overlap']*100:.2f}%) > {thr_pct:.1f}%"
            )
    else:
        lines.append(f"PASS [M5 Orthogonality]: All off-diagonal pairs <= {thr_pct:.1f}% Grassmann overlap.")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- read-only campaign GPU budget verification
def verify_campaign_budget(
    accounts: Sequence[str],
    budget_path: Path,
    live: bool = True,
) -> dict[str, Any]:
    """Read-only Level-3 <=14.0B GPU budget verification against `runs/level3_goal_budget.json`."""
    if not budget_path.exists():
        return {
            "available": False,
            "live": live,
            "note": f"Budget ledger not found at {budget_path}; skipping budget cap check.",
        }

    ledger = json.loads(budget_path.read_text(encoding="utf-8"))
    allowed = list(ledger.get("allowed_accounts") or [])
    base_map: dict[str, float] = {k: float(v) for k, v in (ledger.get("baseline_used_h") or {}).items()}
    cap_new_h = float(ledger.get("hard_stop_new_gpu_hours", 60.0))
    total_base = float(ledger.get("baseline_total_used_h", sum(base_map.values())))
    disallowed_requested = [a for a in accounts if allowed and a not in allowed]

    if not live:
        latest = ledger.get("latest_check") or {}
        per_acc = latest.get("per_account") or {}
        total_new = float(latest.get("total_new_spent_h", 0.0))
        budget_left = float(latest.get("budget_left_h", max(0.0, cap_new_h - total_new)))
        pool_left = sum(float(v.get("left_h", 0.0)) for v in per_acc.values()) if per_acc else 0.0
        max_single_left = max((float(v.get("left_h", 0.0)) for v in per_acc.values()), default=0.0)
        return {
            "available": True,
            "live": False,
            "cached_snapshot_missing": (not bool(latest) or not bool(per_acc)),
            "allowed_accounts": allowed,
            "disallowed_requested": disallowed_requested,
            "quota_errors": [],
            "quota_incomplete": False,
            "hard_stop_new_gpu_hours": cap_new_h,
            "total_new_spent_h": round(total_new, 2),
            "budget_left_h": round(budget_left, 2),
            "acct_pool_left_h": round(pool_left, 2),
            "max_single_acct_left_h": round(max_single_left, 2),
            "hard_stop_triggered": total_new > cap_new_h,
            "fits_phase23": (bool(per_acc) and budget_left >= PHASE23_EST_GPU_HOURS and pool_left >= PHASE23_EST_GPU_HOURS),
            "fits_m7_single_session": (bool(per_acc) and max_single_left >= M7_SINGLE_SESSION_EST_HOURS),
            "per_account": per_acc,
        }

    query_accts = list(dict.fromkeys([*allowed, *accounts]))

    def _query_one(alias: str) -> tuple[str, str, dict[str, Any] | None]:
        acc = kr.account(alias)
        return alias, acc["username"], kr.get_quota(acc)

    per_acc_out: dict[str, dict[str, Any]] = {}
    cur_used_allowed = 0.0
    cur_left_allowed = 0.0
    observed_base_allowed = 0.0
    max_single_left = 0.0
    quota_errors: list[str] = []
    allowed_quota_errors: list[str] = []

    with concurrent.futures.ThreadPoolExecutor(max(1, min(8, len(query_accts)))) as ex:
        for alias, username, q in ex.map(_query_one, query_accts):
            is_allowed = (not allowed) or (alias in allowed)
            if not q or "gpu" not in q:
                quota_errors.append(alias)
                if is_allowed:
                    allowed_quota_errors.append(alias)
                per_acc_out[alias] = {"username": username, "error": "quota_fetch_failed"}
                continue
            used_h = float(q["gpu"]["used_h"])
            left_h = float(q["gpu"]["left_h"])
            base_h = float(base_map.get(alias, 0.0))
            new_h = max(0.0, used_h - base_h)
            per_acc_out[alias] = {
                "username": username,
                "base_h": round(base_h, 2),
                "used_h": round(used_h, 2),
                "new_spent_h": round(new_h, 2),
                "left_h": round(left_h, 2),
            }
            if is_allowed:
                cur_used_allowed += used_h
                cur_left_allowed += left_h
                observed_base_allowed += base_h
                max_single_left = max(max_single_left, left_h)

    quota_incomplete = bool(allowed_quota_errors)
    eff_base = observed_base_allowed if quota_incomplete else total_base
    total_new = max(0.0, cur_used_allowed - eff_base)
    budget_left = max(0.0, cap_new_h - total_new)
    return {
        "available": True,
        "live": True,
        "allowed_accounts": allowed,
        "disallowed_requested": disallowed_requested,
        "quota_errors": quota_errors,
        "allowed_quota_errors": allowed_quota_errors,
        "quota_incomplete": quota_incomplete,
        "hard_stop_new_gpu_hours": cap_new_h,
        "total_used_h": round(cur_used_allowed, 2),
        "total_new_spent_h": round(total_new, 2),
        "budget_left_h": round(budget_left, 2),
        "acct_pool_left_h": round(cur_left_allowed, 2),
        "max_single_acct_left_h": round(max_single_left, 2),
        "hard_stop_triggered": total_new > cap_new_h,
        "fits_phase23": (
            not quota_errors
            and budget_left >= PHASE23_EST_GPU_HOURS
            and cur_left_allowed >= PHASE23_EST_GPU_HOURS
        ),
        "fits_m7_single_session": (not quota_errors and max_single_left >= M7_SINGLE_SESSION_EST_HOURS),
        "per_account": per_acc_out,
    }


def format_budget_report(budget: dict[str, Any]) -> str:
    if not budget.get("available"):
        return f"=== Campaign GPU Budget ===\n  {budget.get('note', 'Unavailable')}"
    mode = "LIVE QUOTA" if budget.get("live") else "CACHED SNAPSHOT (--dry-run)"
    lines = [f"=== Level-3 <=14.0B GPU Budget Verification ({mode}, read-only) ==="]
    for alias, info in (budget.get("per_account") or {}).items():
        if "error" in info:
            lines.append(f"  {alias:<8} ({info.get('username','?'):<16}): ERROR fetching live quota")
            continue
        user_s = f" ({info['username']})" if info.get("username") else ""
        lines.append(
            f"  {alias:<8}{user_s:<18}: used={info.get('used_h', 0):5.2f}h | "
            f"new_spent={info.get('new_spent_h', 0):5.2f}h | left={info.get('left_h', 0):5.2f}h"
        )
    prefix_spend = "PARTIAL NEW SPENT (LOWER BOUND)" if budget.get("quota_incomplete") else "TOTAL NEW SPENT"
    lines.append(
        f"  {prefix_spend:<16}: {budget['total_new_spent_h']:.2f}h / {budget['hard_stop_new_gpu_hours']:.2f}h cap "
        f"(budget_left={budget['budget_left_h']:.2f}h, acct_pool_left={budget['acct_pool_left_h']:.2f}h)"
    )
    lines.append(
        f"  PHASE-2/3 FIT   : est={PHASE23_EST_GPU_HOURS:.1f}h (M7 single-run={M7_SINGLE_SESSION_EST_HOURS:.1f}h) -> "
        f"pool={'OK' if budget['fits_phase23'] else 'TIGHT/INSUFFICIENT'} | "
        f"m7_slot={'OK' if budget['fits_m7_single_session'] else 'LOW'}"
    )
    if budget.get("cached_snapshot_missing"):
        lines.append("  NOTE: Budget ledger has no cached `latest_check`; run live verification without --dry-run.")
    if budget.get("disallowed_requested"):
        lines.append(
            f"  WARNING: Requested accounts {budget['disallowed_requested']} are outside ledger allowed_accounts={budget['allowed_accounts']}!"
        )
    if budget.get("quota_errors"):
        lines.append(f"  WARNING: Failed fetching live quota for: {budget['quota_errors']}")
    if budget.get("quota_incomplete"):
        lines.append(
            f"  WARNING [UNVERIFIED BUDGET]: Missing live quota for allowed account(s) {budget.get('allowed_quota_errors')}; "
            "total_new_spent is only a lower bound!"
        )
    if budget.get("hard_stop_triggered"):
        lines.append(
            f"  WARNING [HARD STOP]: total_new_spent={budget['total_new_spent_h']:.2f}h > {budget['hard_stop_new_gpu_hours']:.2f}h cap!"
        )
    return "\n".join(lines)


# ----------------------------------------------------------------------------- Kaggle dataset upload & ready polling
def parse_dataset_status_output(output_text: str) -> tuple[str, int | None]:
    """Parse `kaggle datasets status <ds_id> [--format json]` into `(status_lower, current_version_number)`."""
    clean_lines = [
        ln.strip()
        for ln in output_text.splitlines()
        if ln.strip() and not ln.strip().lower().startswith("warning:")
    ]
    if not clean_lines:
        return "unknown", None

    # JSON format (`--format json`): `{"status": "ready", "current_version_number": 1}`
    joined = "\n".join(clean_lines)
    json_start = joined.find("{")
    if json_start != -1:
        try:
            obj = json.loads(joined[json_start:])
            if isinstance(obj, dict) and "status" in obj:
                st = str(obj["status"]).strip().lower()
                ver_raw = obj.get("current_version_number")
                ver = int(ver_raw) if ver_raw is not None else None
                return st, ver
        except (ValueError, TypeError):
            pass

    last = clean_lines[-1]
    last_low = last.lower()
    if last_low in {"ready", "pending", "error"}:
        return last_low, None
    return last, None


def parse_dataset_files_output(output_text: str) -> dict[str, int]:
    """Parse `kaggle datasets files <ds_id>` (JSON, `--csv`, or table) into `{filename: size_bytes}`."""
    remote_sizes: dict[str, int] = {}
    clean_lines = [
        ln.strip()
        for ln in output_text.splitlines()
        if ln.strip() and not ln.strip().lower().startswith("warning:")
    ]
    if not clean_lines:
        return remote_sizes

    # JSON format (`--format json`): `[{"name": "...", "size": 1234, ...}]`
    joined = "\n".join(clean_lines)
    arr_start = joined.find("[")
    if arr_start != -1:
        try:
            arr = json.loads(joined[arr_start:])
            if isinstance(arr, list):
                for row in arr:
                    if isinstance(row, dict) and row.get("name") and str(row.get("size", "")).isdigit():
                        remote_sizes[str(row["name"]).strip()] = int(row["size"])
                if remote_sizes:
                    return remote_sizes
        except (ValueError, TypeError):
            pass

    # CSV format: locate `name,size,...` header even if preceded by `Next Page Token = ...`
    hdr_idx = next((i for i, ln in enumerate(clean_lines) if ln.lower().startswith("name,size")), None)
    if hdr_idx is not None:
        reader = csv.DictReader(io.StringIO("\n".join(clean_lines[hdr_idx:])))
        for row in reader:
            name = (row.get("name") or "").strip()
            sz = (row.get("size") or "").strip()
            if name and sz.isdigit():
                remote_sizes[name] = int(sz)
        return remote_sizes

    # Tabular format: `<name>   <bytes>   <creationDate>`
    for ln in clean_lines:
        parts = ln.split()
        if len(parts) >= 2 and parts[1].isdigit():
            remote_sizes[parts[0]] = int(parts[1])
    return remote_sizes


def check_upload_cli_output(out: str, alias: str, ds_id: str) -> str:
    """Validate Kaggle CLI `datasets create/version` output, failing closed on any missing confirmation."""
    out_low = out.lower()
    explicit_fail_markers = (
        "dataset creation error",
        "dataset version creation error",
        "traceback (most recent call last)",
        "client error:",
        "server error:",
        "401 - unauthorized",
        "403 - forbidden",
        "404 - not found",
        "400 - bad request",
        "500 - internal server error",
        "authentication required",
        "not valid tags",
    )
    if any(m in out_low for m in explicit_fail_markers):
        raise RuntimeError(f"Upload failed on {alias} ({ds_id}):\n{out}")

    has_success = ("is being created" in out_low) or ("successfully" in out_low)
    if not has_success:
        raise RuntimeError(
            f"Upload failed on {alias} ({ds_id}) (no Kaggle creation confirmation in CLI output):\n"
            f"{out or '(empty Kaggle CLI output)'}"
        )

    lines = [ln.strip() for ln in out.splitlines() if ln.strip() and not ln.strip().lower().startswith("warning:")]
    return lines[-1][:160] if lines else "ok"


def _upload_dataset_one_with_meta(
    alias: str,
    slug: str,
    src_dir: Path,
    tmp_root: Path,
    message: str,
) -> tuple[str, str, str, str, int | None]:
    acc = kr.account(alias)
    ds_id = f'{acc["username"]}/{slug}'
    st_raw = kr.kaggle(acc, "datasets", "status", ds_id, "--format", "json", check=False)
    pre_status, pre_version = parse_dataset_status_output(st_raw)
    exists = pre_status in {"ready", "pending", "error"}

    acc_stage = tmp_root / alias
    acc_stage.mkdir(parents=True, exist_ok=True)
    for f in sorted(src_dir.iterdir()):
        if f.is_file() and f.name != "dataset-metadata.json" and not f.name.endswith(".tmp"):
            _link_or_copy(f, acc_stage / f.name)

    title = f"{slug}-{acc['username']}"[:50].rstrip("-")
    meta = {
        "title": title,
        "id": ds_id,
        "licenses": [{"name": "other"}],
    }
    (acc_stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    used_version = False
    if exists:
        out = kr.kaggle(acc, "datasets", "version", "-p", str(acc_stage), "-m", message, "-r", "skip", check=False)
        used_version = True
    else:
        out = kr.kaggle(acc, "datasets", "create", "-p", str(acc_stage), "-r", "skip", check=False)
        out_l = out.lower()
        if "is being created" not in out_l and any(
            tok in out_l for tok in ("already exists", "already been taken", "already in use", "409 - conflict", "409 client error")
        ):
            out = kr.kaggle(acc, "datasets", "version", "-p", str(acc_stage), "-m", message, "-r", "skip", check=False)
            used_version = True

    last = check_upload_cli_output(out, alias, ds_id)
    min_version = (pre_version + 1) if (used_version and pre_version is not None) else None
    return alias, ds_id, last, pre_status, min_version


def upload_dataset_one(alias: str, slug: str, src_dir: Path, tmp_root: Path, message: str) -> tuple[str, str, str]:
    alias, ds_id, last, _, _ = _upload_dataset_one_with_meta(alias, slug, src_dir, tmp_root, message)
    return alias, ds_id, last


def check_dataset_status_one(
    alias: str,
    slug: str,
    expected_files: dict[str, int],
    min_version: int | None = None,
) -> tuple[str, str, bool]:
    acc = kr.account(alias)
    ds_id = f'{acc["username"]}/{slug}'
    st_raw = kr.kaggle(acc, "datasets", "status", ds_id, "--format", "json", check=False)
    st, cur_version = parse_dataset_status_output(st_raw)

    if st == "error":
        if min_version is not None and cur_version is not None and cur_version < min_version:
            return alias, f"stale_error_waiting_v{min_version}(cur=v{cur_version})", False
        return alias, "error", False

    if st != "ready":
        return alias, st, False

    if min_version is not None and cur_version is not None and cur_version < min_version:
        return alias, f"stale_version_waiting_v{min_version}(cur=v{cur_version})", False

    files_out = kr.kaggle(acc, "datasets", "files", ds_id, "--csv", "--page-size", "200", check=False)
    remote_sizes = parse_dataset_files_output(files_out)
    if not remote_sizes:
        files_out_tbl = kr.kaggle(acc, "datasets", "files", ds_id, "--page-size", "200", check=False)
        remote_sizes = parse_dataset_files_output(files_out_tbl)

    missing = [
        f"{fname} (got {remote_sizes.get(fname)}, want {fsize})"
        for fname, fsize in expected_files.items()
        if remote_sizes.get(fname) != fsize
    ]
    if missing:
        return alias, f"stale_version_waiting_files({len(missing)}:{missing[0]})", False

    extra_remote_st = sorted(
        fname for fname in remote_sizes if fname.endswith(".safetensors") and fname not in expected_files
    )
    if extra_remote_st:
        return alias, f"unexpected_remote_safetensors({extra_remote_st[0]})", False

    return alias, "ready+files_verified", True


def upload_and_wait_ready(
    slug: str,
    src_dir: Path,
    accounts: Sequence[str],
    message: str,
    poll_interval: int = 15,
    poll_attempts: int = 45,
) -> dict[str, str]:
    """Upload `src_dir` to all `accounts` and poll until every account reports `ready` + exact manifest."""
    expected_files = {
        f.name: f.stat().st_size
        for f in sorted(src_dir.iterdir())
        if f.is_file() and f.name != "dataset-metadata.json" and not f.name.endswith(".tmp")
    }
    if not expected_files:
        raise RuntimeError(f"No files to upload in {src_dir}")

    print(f"\nUploading dataset '{slug}' ({len(expected_files)} files) to {list(accounts)}...", flush=True)
    min_versions: dict[str, int | None] = {}
    pre_statuses: dict[str, str] = {}
    upload_errors: list[str] = []

    with tempfile.TemporaryDirectory(prefix=f"._upload_{slug}_", dir=str(src_dir.parent)) as tmp_dir:
        tmp_root = Path(tmp_dir)
        with concurrent.futures.ThreadPoolExecutor(max(1, len(accounts))) as ex:
            futs = {
                ex.submit(_upload_dataset_one_with_meta, a, slug, src_dir, tmp_root, message): a
                for a in accounts
            }
            for fut in concurrent.futures.as_completed(futs):
                a_name = futs[fut]
                try:
                    alias, ds_id, msg, pre_st, min_ver = fut.result()
                    pre_statuses[alias] = pre_st
                    min_versions[alias] = min_ver
                    ver_note = f" [expect >=v{min_ver}]" if min_ver is not None else ""
                    print(f"  [{alias:<8}] {ds_id}: {msg}{ver_note}", flush=True)
                except Exception as exc:
                    upload_errors.append(f"[{a_name}] {exc}")

    if upload_errors:
        raise RuntimeError("Upload failed on one or more accounts:\n" + "\n".join(upload_errors))

    print(
        f"Polling dataset status + exact file manifest for '{slug}' across {len(accounts)} account(s)...",
        flush=True,
    )
    last_pairs: dict[str, str] = {}
    consecutive_errors: dict[str, int] = {a: 0 for a in accounts}
    for poll_i in range(max(1, poll_attempts)):
        with concurrent.futures.ThreadPoolExecutor(max(1, len(accounts))) as ex:
            res_list = list(
                ex.map(
                    lambda a: check_dataset_status_one(a, slug, expected_files, min_version=min_versions.get(a)),
                    accounts,
                )
            )
        last_pairs = {a: st for a, st, _ in res_list}
        ok_map = {a: ok for a, _, ok in res_list}
        ready_n = sum(1 for a in accounts if ok_map[a])
        print(
            f"  poll {poll_i + 1:02d}/{poll_attempts:02d}: ready_and_verified={ready_n}/{len(accounts)} | "
            + ", ".join(f"{a}={last_pairs[a]}" for a in accounts),
            flush=True,
        )
        if ready_n == len(accounts):
            print(f"VERIFIED READY + EXACT FILES ({ready_n}/{len(accounts)}) for '{slug}'!", flush=True)
            return last_pairs

        # Fail fast if Kaggle reports terminal dataset processing error (avoid hanging for 11+ minutes)
        terminal_err_accts: list[str] = []
        for a in accounts:
            if last_pairs[a] == "error":
                consecutive_errors[a] += 1
                # If pre_status was already "error" with unknown version, tolerate 2 polls in case Kaggle hasn't flipped to pending yet
                grace = 3 if (pre_statuses.get(a) == "error" and min_versions.get(a) is None) else 1
                if consecutive_errors[a] >= grace:
                    terminal_err_accts.append(a)
            else:
                consecutive_errors[a] = 0
        if terminal_err_accts:
            raise RuntimeError(
                f"Kaggle dataset processing failed (status=error) for '{slug}' on {terminal_err_accts}: {last_pairs}"
            )

        if poll_i + 1 < poll_attempts and poll_interval > 0:
            time.sleep(poll_interval)

    raise TimeoutError(f"Timed out waiting for '{slug}' ready status across {list(accounts)}: {last_pairs}")


# ----------------------------------------------------------------------------- orchestration & CLI
def write_manifest(
    stage_dir: Path,
    spec: BackboneSpec,
    provenance: dict[str, dict[str, Any]],
    audit_report: dict[str, Any],
) -> Path:
    adapters_meta: dict[str, Any] = {}
    for adp in spec.adapters:
        fname = adp.filename
        st = audit_report["per_adapter"][adp.stem]
        adapters_meta[fname] = {
            **provenance.get(fname, {}),
            "stem": adp.stem,
            "size_bytes": st["size_bytes"],
            "size_mb": st["size_mb"],
            "sha256": st["sha256"],
            "n_tensors": st["n_tensors"],
            "n_lora_A": st["n_lora_A"],
            "n_lora_B": st["n_lora_B"],
            "rank": st["rank"],
            "mean_eff_rank": st["mean_eff_rank"],
            "mean_stable_rank": st["mean_stable_rank"],
            "dtypes": st["dtypes"],
        }

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "backbone": spec.key,
        "model_name": spec.model_name,
        "dataset_slug": spec.dataset_slug,
        "adapters": adapters_meta,
        "grassmann_audit": {
            "n_layers_audited": audit_report["n_layers_audited"],
            "n_layers_total": audit_report["n_layers_total"],
            "threshold": audit_report["threshold"],
            "max_offdiag": audit_report["max_offdiag"],
            "max_left_offdiag": audit_report["max_left_offdiag"],
            "max_right_offdiag": audit_report["max_right_offdiag"],
            "mean_overlap": audit_report["mean_overlap"],
            "exceeding_pairs": audit_report["exceeding_pairs"],
            "passed_m5_orthogonality": audit_report["passed_m5_orthogonality"],
        },
    }
    manifest_path = stage_dir / "adapters_manifest.json"
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)
    return manifest_path


def print_dry_run_plan(
    spec: BackboneSpec,
    plan: list[dict[str, Any]],
    accounts: Sequence[str],
    staging_root: Path,
    queue_errors: list[str],
    budget: dict[str, Any],
    grassmann_threshold: float,
    skip_upload: bool,
) -> None:
    stage_dir = staging_root / spec.dataset_slug
    ready_cnt = sum(1 for item in plan if item["ready"])
    print(f"=== [DRY-RUN] Wave 6 Phase-2/3 Adapter Consolidation ({spec.key}) ===")
    print(f"Backbone      : {spec.key} ({spec.model_name})")
    print(f"Target Slug   : {spec.dataset_slug}")
    print(f"Staging Dir   : {stage_dir}")
    print(f"Target Accts  : {list(accounts)} (upload={'SKIPPED' if skip_upload else 'ENABLED'})")
    print(f"Queue Check   : {'PASS (' + spec.m5_job_id + ')' if not queue_errors else 'ERRORS: ' + '; '.join(queue_errors)}")
    print(f"Adapter Ready : {ready_cnt}/{len(plan)}")
    print("")
    for item in plan:
        flag = "OK  " if item["ready"] else "WAIT"
        print(f"  [{flag}] {item['role']:<6} -> {item['filename']:<32} | {item['status_note']}")
        if item["source_mode"] in ("registry", "registry_fallback") and item.get("entry"):
            e = item["entry"]
            print(
                f"         cmd: kaggle kernels output {e['kernel_id']} -p <tmp> -o -q "
                f"--file-pattern '{SAFETENSORS_FILE_PATTERN}' --page-size 200  (account={e['account']})"
            )
    print("")
    print(
        f"Grassmann Check: 5x5 PyTorch QR-SVD subspace overlap + rank={spec.expected_rank} check "
        f"(M5 warning threshold={grassmann_threshold * 100:.1f}%)"
    )
    print("")
    print(format_budget_report(budget))
    print("\n[DRY-RUN] No files downloaded, modified, or uploaded.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--backbone", required=True, choices=sorted(BACKBONE_SPECS), help="Winning <=14.0B backbone")
    p.add_argument(
        "--accounts",
        nargs="+",
        default=list(DEFAULT_ACCOUNTS),
        help="Kaggle account aliases to upload verified dataset to (default: acc8 acc9 acc14)",
    )
    p.add_argument("--dry-run", action="store_true", help="Preview resolution, queue check, and cached budget without downloading or uploading")
    p.add_argument("--skip-upload", action="store_true", help="Download/collect & Grassmann-audit locally without uploading to Kaggle")
    p.add_argument("--skip-download", action="store_true", help="Use already-staged .safetensors files without downloading from Kaggle")
    p.add_argument("--force-download", action="store_true", help="Re-download registry .safetensors even if manifest cache matches")
    p.add_argument("--skip-budget", action="store_true", help="Skip GPU quota budget verification")
    p.add_argument("--grassmann-threshold", type=float, default=DEFAULT_GRASSMANN_THRESHOLD, help="M5 Grassmann overlap warning threshold in [0, 1] (default: 0.15)")
    p.add_argument("--max-layers", type=int, default=0, help="Max layers to sample for Grassmann SVD (0 = all layers)")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="PyTorch device for Grassmann SVD")
    p.add_argument("--strict-grassmann", action="store_true", help="Abort before upload if any pair exceeds --grassmann-threshold or has duplicate SHA-256")
    p.add_argument("--strict-budget", action="store_true", help="Abort with exit code 2 if campaign GPU budget hard stop is exceeded")
    p.add_argument("--staging-root", type=Path, default=ROOT / "kaggle" / "_dataset_staging")
    p.add_argument("--registry", type=Path, default=ROOT / "runs" / "kaggle" / "registry.json")
    p.add_argument("--queue", type=Path, default=ROOT / "kaggle" / "queue.json")
    p.add_argument("--budget-file", type=Path, default=ROOT / "runs" / "level3_goal_budget.json")
    p.add_argument("-m", "--message", default="", help="Optional Kaggle dataset version message")
    p.add_argument("--poll-interval", type=int, default=15, help="Seconds between Kaggle dataset status polls")
    p.add_argument("--poll-attempts", type=int, default=45, help="Max Kaggle dataset status polls before timeout")
    return p


def run_pipeline(args: argparse.Namespace) -> int:
    if not (0.0 < args.grassmann_threshold <= 1.0):
        raise ValueError(f"--grassmann-threshold must be in (0, 1], got {args.grassmann_threshold}")
    if args.max_layers < 0:
        raise ValueError(f"--max-layers must be >= 0, got {args.max_layers}")

    spec = BACKBONE_SPECS[args.backbone]
    accounts = list(dict.fromkeys(args.accounts))
    queue_errors = validate_spec_against_queue(spec, args.queue)

    entries = read_registry_entries(args.registry)
    plan = resolve_adapter_plan(
        spec,
        entries=entries,
        staging_root=args.staging_root,
        preferred_accounts=accounts,
        check_live_status=(not args.dry_run and not args.skip_download),
        skip_download=args.skip_download,
    )

    budget: dict[str, Any]
    if args.skip_budget:
        budget = {"available": False, "live": False, "note": "Skipped via --skip-budget."}
    else:
        budget = verify_campaign_budget(accounts, args.budget_file, live=(not args.dry_run))

    if args.dry_run:
        print_dry_run_plan(
            spec=spec,
            plan=plan,
            accounts=accounts,
            staging_root=args.staging_root,
            queue_errors=queue_errors,
            budget=budget,
            grassmann_threshold=args.grassmann_threshold,
            skip_upload=args.skip_upload,
        )
        return 1 if queue_errors else 0

    if queue_errors:
        raise RuntimeError(f"Queue cross-validation failed for '{spec.key}':\n  - " + "\n  - ".join(queue_errors))

    print(format_budget_report(budget), flush=True)
    if args.strict_budget and (budget.get("hard_stop_triggered") or budget.get("quota_incomplete")):
        reason = "campaign GPU hard stop exceeded" if budget.get("hard_stop_triggered") else "live quota could not be verified for all allowed accounts"
        print(f"ABORTING: --strict-budget set and {reason}.", flush=True)
        return 2

    print(f"\n=== Collecting 5 Orthogonal LoRA Adapters for '{spec.key}' ({spec.dataset_slug}) ===", flush=True)
    collected, provenance = collect_adapters(
        spec=spec,
        plan=plan,
        staging_root=args.staging_root,
        skip_download=args.skip_download,
        force_download=args.force_download,
    )

    print("", flush=True)
    audit_report = audit_adapters_rank_and_grassmann(
        adapter_paths=collected,
        expected_rank=spec.expected_rank,
        max_overlap_warn=args.grassmann_threshold,
        max_layers=args.max_layers,
        device=args.device,
    )
    print(format_grassmann_report(audit_report), flush=True)

    stage_dir = args.staging_root / spec.dataset_slug
    manifest_path = write_manifest(stage_dir, spec, provenance, audit_report)
    print(f"\nWrote manifest: {manifest_path}", flush=True)

    if args.strict_grassmann and not audit_report["passed_m5_orthogonality"]:
        print("ABORTING: --strict-grassmann set and M5 Grassmann orthogonality check failed.", flush=True)
        return 3

    if args.skip_upload:
        print(f"\n--skip-upload set: verified adapters staged locally at {stage_dir}.", flush=True)
        return 0

    msg = args.message.strip() or (
        f"Stage W6 {spec.key} 5 orthogonal r{spec.expected_rank} adapters "
        f"(max Grassmann={audit_report['max_offdiag']*100:.2f}%)"
    )
    upload_and_wait_ready(
        slug=spec.dataset_slug,
        src_dir=stage_dir,
        accounts=accounts,
        message=msg,
        poll_interval=args.poll_interval,
        poll_attempts=args.poll_attempts,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
