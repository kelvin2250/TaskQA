"""Replay the W6C-M7a Dev candidate pool and score frozen selector predictions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OFFICIAL = ROOT / "external/blp27_task2"
DATA = OFFICIAL / "data"
SOURCE = (
    ROOT / "runs/kaggle/taskqa-e26-m7-pareto-genmbr-w6cm7akrutracka/20261209T034340"
    / "taskqa_runs/20261208T184345_E26_m7_pareto_genmbr_43045fbe"
)
LANG_COUNTS = {"as": 157, "bn": 1883, "en": 1820, "hi": 1286}
TRAIN_VARIANTS = ("mbr", "vote", "frequency", "grounded", "placebo")
WIKI_VARIANTS = ("wiki_grounded", "wiki_placebo")
POLICIES = ("source", "explicit", "fallback")
METRICS = ("BS_P", "BS_R", "BS_F1")
DEV = DATA / "dev/all.jsonl"
TRAIN = DATA / "train/all.jsonl"
CACHE = SOURCE / "dev_mbr_cands.jsonl"
SUBMISSION = SOURCE / "submission_dev/task.jsonl"
RECORDED = SOURCE / "best_dev_scores.csv"
SOURCE_MANIFEST = SOURCE / "manifest.json"


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def jsonl(path: Path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def indexed(rows, label):
    result = {}
    for row in rows:
        key = row["id"]
        if key in result:
            raise ValueError(f"{label} contains duplicate ID {key}")
        result[key] = row
    return result


def same_ids(table, expected, label):
    if table.keys() != expected.keys():
        raise ValueError(f"{label} ID mismatch: missing={len(expected.keys() - table.keys())}, "
                         f"extra={len(table.keys() - expected.keys())}")


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_jsonl(path, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def load_inputs():
    questions = indexed(
        ({key: row[key] for key in ("id", "lang", "region", "category", "question")}
         for row in jsonl(DEV)), "official dev questions"
    )
    cache = indexed(jsonl(CACHE), "M7a candidate cache")
    submission = indexed(jsonl(SUBMISSION), "M7a Dev submission")
    same_ids(cache, questions, "M7a candidate cache")
    same_ids(submission, questions, "M7a Dev submission")
    if Counter(row["lang"] for row in questions.values()) != LANG_COUNTS:
        raise ValueError("Official Dev language counts changed")
    if len({row["model"] for row in submission.values()}) != 1:
        raise ValueError("Recorded M7a submission has multiple model identifiers")
    for key, row in questions.items():
        pool = cache[key]
        submitted = submission[key]
        metadata = ("lang", "region", "category")
        if any(row[field] != pool[field] for field in metadata):
            raise ValueError(f"Dev and cache metadata mismatch for {key}")
        if submitted["lang"] != row["lang"] or submitted["subtask"] != "2B":
            raise ValueError(f"M7a Dev submission metadata mismatch for {key}")
        baseline = pool["chosen_mbr_v2"]
        if baseline != pool["chosen"] or baseline != submitted["answer"]:
            raise ValueError(f"Recorded MBR baseline mismatch for {key}")
        count = pool["n_orig_cands"]
        if type(count) is not int or not 1 <= count <= len(pool["candidates"]):
            raise ValueError(f"Invalid original candidate count for {key}")
        pool["candidates"] = pool["candidates"][:count]
        if not baseline.strip() or baseline not in pool["candidates"]:
            raise ValueError(f"Recorded MBR answer is empty or outside its original pool for {key}")
    return questions, cache, submission


def smoke_ids(questions, cache, size):
    from src.inference.numeric_replay import is_numeric_disagreement

    rng = random.Random(42)
    selected = set()
    for lang in LANG_COUNTS:
        keys = [key for key, row in questions.items() if row["lang"] == lang]
        rng.shuffle(keys)
        disagreements = [
            key for key in keys if is_numeric_disagreement(
                questions[key]["question"], lang, cache[key]["candidates"], cache[key]["chosen_mbr_v2"]
            )
        ]
        selected.update(disagreements[: size // 2])
        selected.update([key for key in keys if key not in selected][: size - min(len(disagreements), size // 2)])
    return [key for key in questions if key in selected]


def retrieval_call(clock, operation):
    start = time.perf_counter()
    result = operation()
    clock.append((time.perf_counter() - start) * 1000)
    return result


def timed_summary(times):
    if not times:
        return {"calls": 0, "total_ms": 0.0}
    return {
        "calls": len(times), "total_ms": math.fsum(times),
        "median_ms": statistics.median(times),
        "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
    }


def predict(args):
    from src.eda.run_eda import script_ok
    from src.inference.numeric_replay import is_numeric_disagreement, select_numeric
    from src.retrieval.evidence_replay import EvidenceIndex

    if bool(args.wikipedia) != bool(args.wikipedia_manifest):
        raise ValueError("Provide both --wikipedia and --wikipedia-manifest")
    questions, cache, submission = load_inputs()
    keys = list(questions) if args.mode == "full" else smoke_ids(questions, cache, args.smoke_per_language)
    train = EvidenceIndex.from_train(TRAIN)
    wiki = (EvidenceIndex.from_wikipedia(args.wikipedia, args.wikipedia_manifest)
            if args.wikipedia else None)
    variants = (*TRAIN_VARIANTS, *WIKI_VARIANTS) if wiki is not None else TRAIN_VARIANTS
    if wiki is not None:
        from src.inference.numeric_replay import select_wiki_numeric
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    times = {name: [] for name in ("train_evidence", "train_placebo", *POLICIES, "placebo")}
    changes = Counter()
    script_failures = Counter()
    eligible_count = 0
    for key in keys:
        row = questions[key]
        question, lang, region, category = (row[field] for field in ("question", "lang", "region", "category"))
        pool = cache[key]["candidates"]
        baseline = cache[key]["chosen_mbr_v2"]
        eligible = is_numeric_disagreement(question, lang, pool, baseline)
        evidence, placebo = [], []
        if eligible:
            eligible_count += 1
            evidence = retrieval_call(times["train_evidence"], lambda: train.retrieve(
                question, lang, region, category, policy="fallback", top_k=args.top_k, exclude_id=key
            ))
            placebo = retrieval_call(times["train_placebo"], lambda: train.placebo(
                question, lang, region, category, evidence, top_k=args.top_k
            ))
        decisions = select_numeric(question, lang, pool, baseline, evidence, placebo)
        result = {
            **row, "numeric_disagreement": eligible, "greedy": pool[0],
            "train_overlap": train.train_overlap(question, lang),
            "train_placebo_matched": bool(evidence) and len(placebo) == len(evidence),
            "train_evidence": [asdict(passage) for passage in evidence],
            "train_placebo": [asdict(passage) for passage in placebo],
        }
        if wiki is not None:
            arms = {}
            for policy in POLICIES:
                arms[policy] = retrieval_call(times[policy], lambda: wiki.retrieve(
                    question, lang, region, category, policy=policy, top_k=args.top_k, exclude_id=key
                ))
            arms["placebo"] = retrieval_call(times["placebo"], lambda: wiki.placebo(
                question, lang, region, category, arms["fallback"], top_k=args.top_k
            ))
            result["retrieval"] = {
                "slice": wiki.locale_slice(question, region),
                "placebo_matched": bool(arms["fallback"]) and len(arms["placebo"]) == len(arms["fallback"]),
                "arms": {name: [asdict(passage) for passage in passages] for name, passages in arms.items()},
                "diagnostics": {name: wiki.locale_diagnostics(question, passages)
                                for name, passages in arms.items()},
            }
            decisions.update(select_wiki_numeric(question, lang, pool, baseline, arms["fallback"], arms["placebo"]))
        if decisions.keys() != set(variants) or decisions["mbr"].answer != submission[key]["answer"]:
            raise ValueError(f"Selector variant set or baseline mismatch for {key}")
        for name, decision in decisions.items():
            if not decision.answer.strip() or decision.answer not in pool:
                raise ValueError(f"{name} returned an empty answer or answer outside the pool for {key}")
            changes[name] += decision.answer != baseline
            script_failures[name] += not script_ok(decision.answer, lang)
        result["decisions"] = {name: asdict(decision) for name, decision in decisions.items()}
        rows.append(result)
    pred_file = output / "predictions.jsonl"
    write_jsonl(pred_file, rows)
    sources = [CACHE, SUBMISSION, SOURCE_MANIFEST, DEV, TRAIN, Path(__file__),
               ROOT / "src/inference/numeric_replay.py", ROOT / "src/retrieval/evidence_replay.py"]
    if wiki is not None:
        sources.extend((args.wikipedia.resolve(), args.wikipedia_manifest.resolve()))
    metadata = {
        "mode": args.mode, "split": "dev", "checkpoint": SOURCE.name,
        "model": next(iter(submission.values()))["model"],
        "candidate_pool": "First n_orig_cands entries from the recorded candidate cache.",
        "variants": variants,
        "recorded_baseline_matches": len(questions), "prediction_count": len(rows),
        "language_counts": dict(Counter(row["lang"] for row in rows)),
        "seed": 42, "smoke_per_language": args.smoke_per_language,
        "top_k": args.top_k, "numeric_disagreements": eligible_count,
        "train_provenance": train.provenance,
        "wikipedia_provenance": wiki.provenance if wiki is not None else None,
        "different_from_mbr": dict(changes), "retrieval_latency": {
            key: timed_summary(values) for key, values in times.items()
        },
        "script_check_failures": dict(script_failures),
        "inputs_sha256": {str(path): file_hash(path) for path in sources},
        "predictions_sha256": file_hash(pred_file),
    }
    if wiki is not None:
        write_json(output / "retrieval_diagnostics.json", retrieval_summary(rows))
    write_json(output / "prediction_manifest.json", metadata)
    print(json.dumps({k: metadata[k] for k in ("prediction_count", "numeric_disagreements", "different_from_mbr")},
                     ensure_ascii=True), flush=True)


def read_recorded(gold):
    with RECORDED.open(encoding="utf-8-sig", newline="") as stream:
        recorded = indexed(csv.DictReader(stream), "M7a scored Dev rows")
    same_ids(recorded, gold, "M7a scored Dev rows")
    for key, record in recorded.items():
        if record["lang"] != gold[key]["lang"] or record["reference"] != gold[key]["answer"]:
            raise ValueError(f"M7a scored Dev reference mismatch for {key}")
    return recorded


def score_pairs(args, pairs_by_lang, gold):
    if not any(pairs_by_lang.values()):
        return {}, {}
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(OFFICIAL))
    from scorer.bertscore import LANG_MODEL_CONFIG, get_scorer

    scores, model_paths = {}, {}
    for lang, pairs in pairs_by_lang.items():
        if not pairs:
            continue
        cfg = dict(LANG_MODEL_CONFIG[lang])
        model = cfg["model"]
        model_dir = args.model_dir / model.replace("/", "__")
        if not (model_dir / "config.json").is_file():
            model_dir = args.model_dir / model
        if not (model_dir / "config.json").is_file():
            raise FileNotFoundError(f"Missing local official scorer model {model} in {args.model_dir}")
        cfg["model"] = str(model_dir.resolve())
        model_paths[lang] = cfg["model"]
        scorer = get_scorer(lang, batch_size=args.batch_size, device=args.device, config={lang: cfg})
        values = scorer.score([answer for key, answer in pairs], [gold[key]["answer"] for key, answer in pairs])
        for pair, values_per_pair in zip(pairs, zip(*values, strict=True), strict=True):
            scores[pair] = {metric: value * 100.0 for metric, value in zip(METRICS, values_per_pair, strict=True)}
        del scorer
    return scores, model_paths


def score_summary(rows):
    by_language = {
        lang: {"n": len(selected), **{
            metric: statistics.mean(row[metric] for row in selected) for metric in METRICS
        }}
        for lang in LANG_COUNTS if (selected := [row for row in rows if row["lang"] == lang])
    }
    return {
        "by_language": by_language,
        "macro": {metric: statistics.mean(row[metric] for row in by_language.values()) for metric in METRICS},
    }


def score_delta(before, after):
    return {field: after[field] - before[field] for field in METRICS}


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def retrieval_summary(predictions):
    retrieved = [row for row in predictions if "retrieval" in row]
    out = {}
    for locale_slice in sorted({row["retrieval"]["slice"] for row in retrieved}):
        for overlap in ("all", "none"):
            selected = [row for row in retrieved
                        if row["retrieval"]["slice"] == locale_slice
                        and (overlap == "all" or row["train_overlap"] == overlap)]
            if not selected:
                continue
            subset = {}
            for policy in (*POLICIES, "placebo"):
                rows = [row["retrieval"] for row in selected
                        if policy != "placebo" or row["retrieval"]["placebo_matched"]]
                arm = {
                    "n_queries": len(rows),
                    "n_retrieved": sum(bool(row["arms"][policy]) for row in rows),
                    "n_passages": sum(len(row["arms"][policy]) for row in rows),
                    "n_locale_hit": sum(row["diagnostics"][policy]["locale_hits"] > 0 for row in rows),
                    "n_topic_locale_hit": sum(row["diagnostics"][policy]["topic_locale_hits"] > 0 for row in rows),
                    "context_tokens_total": sum(row["diagnostics"][policy]["context_tokens"] for row in rows),
                }
                if policy == "placebo":
                    arm["paired_fallback_n_locale_hit"] = sum(
                        row["diagnostics"]["fallback"]["locale_hits"] > 0 for row in rows
                    )
                    arm["paired_fallback_n_topic_locale_hit"] = sum(
                        row["diagnostics"]["fallback"]["topic_locale_hits"] > 0 for row in rows
                    )
                subset[policy] = arm
            out[f"{locale_slice}/{overlap}"] = subset
    return out


def evaluate(args):
    from tools.kaggle_run import paired_macro_bootstrap_ci

    output = args.output.resolve()
    pred_file = output / "predictions.jsonl"
    manifest = json.loads((output / "prediction_manifest.json").read_text(encoding="utf-8"))
    if manifest["split"] != "dev" or file_hash(pred_file) != manifest["predictions_sha256"]:
        raise ValueError("Prediction file does not match its frozen Dev manifest")
    for path in (DEV, SUBMISSION, CACHE, TRAIN):
        if file_hash(path) != manifest["inputs_sha256"][str(path)]:
            raise ValueError(f"Dev replay input changed since predictions were frozen: {path}")
    predictions_by_id = indexed(jsonl(pred_file), "frozen predictions")
    gold = indexed(jsonl(DEV), "official dev references")
    if manifest["mode"] == "full":
        same_ids(predictions_by_id, gold, "frozen full predictions")
    predictions = list(predictions_by_id.values())
    if (len(predictions) != manifest["prediction_count"]
            or Counter(row["lang"] for row in predictions) != manifest["language_counts"]):
        raise ValueError("Frozen predictions disagree with the recorded counts")
    recorded = read_recorded(gold)
    variants = tuple(manifest["variants"])
    if variants not in (TRAIN_VARIANTS, (*TRAIN_VARIANTS, *WIKI_VARIANTS)):
        raise ValueError("Frozen prediction manifest lists unknown contrasts")
    names = (*variants, "greedy") if args.include_greedy else variants
    pairs_by_lang = {lang: [] for lang in LANG_COUNTS}
    answers_by_id = {}
    for row in predictions:
        key = row["id"]
        if row["lang"] != gold[key]["lang"]:
            raise ValueError(f"Official Dev language mismatch for {key}")
        answers = {name: row["decisions"][name]["answer"] for name in variants}
        if args.include_greedy:
            answers["greedy"] = row["greedy"]
        if answers["mbr"] != recorded[key]["prediction"]:
            raise ValueError(f"M7a scored Dev prediction mismatch for {key}")
        answers_by_id[key] = answers
        unique_answers = list(dict.fromkeys(answers.values()))
        if len(unique_answers) > 1:
            pairs_by_lang[row["lang"]].extend((key, answer) for answer in unique_answers)
    rescored, model_paths = score_pairs(args, pairs_by_lang, gold)
    cached = []
    variant_scores = {name: [] for name in names}
    transitions = {name: Counter() for name in names}
    changes_by_language = {name: Counter() for name in names}
    train_answers = {(row["lang"], normalize(row["answer"])) for row in jsonl(TRAIN)}
    scores_rows = []
    for row in predictions:
        key, lang = row["id"], row["lang"]
        reference = normalize(gold[key]["answer"])
        known = (lang, reference) in train_answers
        original = {metric: float(recorded[key][metric]) for metric in METRICS}
        cached.append({"id": key, "lang": lang, **original})
        answers = answers_by_id[key]
        baseline = answers["mbr"]
        base_exact = normalize(baseline) == reference
        score_row = {"id": key, "lang": lang, "reference_seen_in_train": known, "scores": {}}
        for name, answer in answers.items():
            values = rescored.get((key, answer), original)
            variant_scores[name].append({"id": key, "lang": lang, **values})
            score_row["scores"][name] = values
            if answer != baseline:
                changes_by_language[name][lang] += 1
                new_exact = normalize(answer) == reference
                transition = {
                    (False, True): "gain", (True, False): "loss",
                    (True, True): "both_match", (False, False): "neither_matches",
                }[base_exact, new_exact]
                transitions[name][f"all/{transition}"] += 1
                transitions[name][f"{'seen' if known else 'unseen'}/{transition}"] += 1
        scores_rows.append(score_row)
    controls = variant_scores["mbr"]
    control_summary = score_summary(controls)
    cached_summary = score_summary(cached)
    report = {
        "split": "dev", "mode": manifest["mode"], "checkpoint": manifest["checkpoint"],
        "prediction_sha256": manifest["predictions_sha256"], "cached_scores_sha256": file_hash(RECORDED),
        "prediction_count": len(predictions), "scale": "0–100",
        "scorer": {"models": model_paths, "device": args.device, "batch_size": args.batch_size,
                   "code_sha256": file_hash(OFFICIAL / "scorer/bertscore.py"),
                   "locally_scored_pairs_by_language": {lang: len(pairs) for lang, pairs in pairs_by_lang.items()},
                   "cached_score_policy": "Rescore matched MBR and alternatives where any arm changed an answer. "
                                          "Reuse recorded scores for unchanged rows."},
        "recorded_mbr": cached_summary, "matched_mbr": control_summary,
        "matched_minus_recorded_mbr": {
            "macro_delta": score_delta(cached_summary["macro"], control_summary["macro"]),
            "paired_bootstrap": paired_macro_bootstrap_ci(cached, controls),
        },
        "retrieval_diagnostics": retrieval_summary(predictions), "variants": {},
    }
    for name, scores in variant_scores.items():
        summary = score_summary(scores)
        report["variants"][name] = {
            **summary,
            "macro_delta_to_mbr": score_delta(control_summary["macro"], summary["macro"]),
            "language_delta_to_mbr": {
                lang: score_delta(control_summary["by_language"][lang], summary["by_language"][lang])
                for lang in summary["by_language"]
            },
            "paired_to_mbr": paired_macro_bootstrap_ci(controls, scores),
            "changes_by_language": {lang: changes_by_language[name][lang] for lang in LANG_COUNTS},
            "exact_match_transitions": dict(transitions[name]),
        }
    report["grounded_paired_to_placebo"] = paired_macro_bootstrap_ci(
        variant_scores["placebo"], variant_scores["grounded"]
    )
    for control, candidate, flag in (
        ("placebo", "grounded", lambda row: row["train_placebo_matched"]),
        ("wiki_placebo", "wiki_grounded", lambda row: row["retrieval"]["placebo_matched"]),
    ):
        if control not in variant_scores:
            continue
        matched = {row["id"] for row in predictions if flag(row)}
        report[f"{candidate}_paired_to_{control}_matched_subset"] = paired_macro_bootstrap_ci(
            [row for row in variant_scores[control] if row["id"] in matched],
            [row for row in variant_scores[candidate] if row["id"] in matched],
        )
    if "wiki_grounded" in variant_scores:
        report["wiki_grounded_paired_to_wiki_placebo"] = paired_macro_bootstrap_ci(
            variant_scores["wiki_placebo"], variant_scores["wiki_grounded"]
        )
    write_jsonl(output / "scores.jsonl", scores_rows)
    write_json(output / "evaluation.json", report)
    print(json.dumps({name: values["macro"] for name, values in report["variants"].items()}, ensure_ascii=True),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prediction = commands.add_parser("predict")
    prediction.add_argument("--mode", choices=("smoke", "full"), required=True)
    prediction.add_argument("--output", type=Path, required=True)
    prediction.add_argument("--smoke-per-language", type=int, default=8)
    prediction.add_argument("--top-k", type=int, default=3)
    prediction.add_argument("--wikipedia", type=Path)
    prediction.add_argument("--wikipedia-manifest", type=Path)
    score = commands.add_parser("score")
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--model-dir", type=Path, default=ROOT / "runs/_hf_scorers")
    score.add_argument("--batch-size", type=int, default=16)
    score.add_argument("--device", default="cpu")
    score.add_argument("--include-greedy", action="store_true")
    args = parser.parse_args()
    if args.command == "predict":
        if not 2 <= args.smoke_per_language <= min(LANG_COUNTS.values()) or args.top_k <= 0:
            parser.error("Require 2–157 smoke questions per language and positive top-k")
        predict(args)
    else:
        if args.batch_size <= 0:
            parser.error("Require a positive batch size")
        evaluate(args)


if __name__ == "__main__":
    main()
