"""JSONL dataset utilities and Stratified K-Fold splitter for BLP-2027 Task 2."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from sklearn.model_selection import StratifiedKFold

LANGUAGES = ("bn", "en", "as", "hi")
REQUIRED_INPUT_FIELDS = ("id", "lang", "region", "category", "question")


def read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no} is not a JSON object")
            rows.append(obj)
    return rows


def write_jsonl(rows: Iterable[dict], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path


def load_split(data_dir: str | Path, split: str, lang: str = "all") -> list[dict]:
    """Load one split ('train', 'dev', 'dev_test', or 'test') for 'all' or a specific lang."""
    path = Path(data_dir) / split / f"{lang}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Dataset split file not found: {path}")
    rows = read_jsonl(path)
    for idx, row in enumerate(rows):
        missing = [k for k in REQUIRED_INPUT_FIELDS if k not in row]
        if missing:
            raise ValueError(f"{path} row {idx} missing fields: {missing}")
    return rows


def create_stratified_folds(
    rows: list[dict],
    n_splits: int = 5,
    seed: int = 42,
) -> list[int]:
    """Assign fold IDs stratified by (lang, region, category) with safe fallback for rare strata."""
    raw_keys = [f"{r['lang']}|{r['region']}|{r['category']}" for r in rows]
    counts = Counter(raw_keys)
    # Collapse ultra-rare strata (< n_splits) to (lang, region) so StratifiedKFold never fails
    strata = [
        k if counts[k] >= n_splits else f"{r['lang']}|{r['region']}"
        for k, r in zip(raw_keys, rows)
    ]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [-1] * len(rows)
    for fold_idx, (_, val_idx) in enumerate(skf.split(rows, strata)):
        for i in val_idx:
            folds[int(i)] = fold_idx
    return folds


def group_by_lang_region(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["lang"], row["region"])].append(row)
    return dict(grouped)
