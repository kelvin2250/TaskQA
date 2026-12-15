"""Draw a blinded, language-stratified dev sample to diagnose missing facts."""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
JOB = "W6C-M7a-kru12b-trackA-genmbr"


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle]


def export(output, per_language, seed):
    with (ROOT / "runs/kaggle/results.csv").open(encoding="utf-8-sig", newline="") as handle:
        dirs = {row["dir"] for row in csv.DictReader(handle) if row["job"] == JOB}
    if len(dirs) != 1:
        raise ValueError(f"Expected one run directory for {JOB}, found {dirs}")
    cache = read_jsonl(ROOT / dirs.pop() / "dev_mbr_cands.jsonl")
    dev = read_jsonl(ROOT / "external/blp27_task2/data/dev/all.jsonl")
    questions = {row["id"]: row for row in dev}
    if (len(questions) != len(dev) or len(cache) != len(dev)
            or {row["id"] for row in cache} != questions.keys()):
        raise ValueError("Candidate cache and official dev IDs must match one-to-one.")
    groups = defaultdict(list)
    for row in cache:
        if questions[row["id"]]["lang"] != row["lang"]:
            raise ValueError(f"Language mismatch for {row['id']}")
        groups[row["lang"]].append(row)
    if set(groups) != {"as", "bn", "en", "hi"} or not 1 <= per_language <= min(map(len, groups.values())):
        raise ValueError("Sample must cover all four languages without replacement.")

    rng = random.Random(seed)
    sample = []
    for lang in sorted(groups):
        sample.extend(rng.sample(sorted(groups[lang], key=lambda r: r["id"]), per_language))
    rng.shuffle(sample)
    ballots, key = [], []
    for index, row in enumerate(sample, 1):
        q = questions[row["id"]]
        original = row["candidates"][:row["n_orig_cands"]]
        answers = list(dict.fromkeys(original))
        if row["chosen_mbr_v2"] not in answers:
            raise ValueError(f"Recorded MBR choice missing for {row['id']}")
        rng.shuffle(answers)
        for slot, answer in enumerate(answers, 1):
            ballot_id = f"Q{index:04d}-{slot:02d}"
            ballots.append(dict(ballot_id=ballot_id, lang=q["lang"], question=q["question"],
                                reference=q["answer"], candidate=answer, required_fact="",
                                verdict="", supporting_source="", notes=""))
            key.append(dict(ballot_id=ballot_id, id=q["id"], lang=q["lang"],
                            region=q["region"], category=q["category"],
                            selected=answer == row["chosen_mbr_v2"],
                            inclusion_probability=per_language / len(groups[q["lang"]])))
    output.mkdir(parents=True, exist_ok=False)
    for filename, rows in (("ballot.csv", ballots), ("coordinator_key.csv", key)):
        with (output / filename).open("x", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(sample)} questions, {len(ballots)} distinct question/answer pairs in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--per-language", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()
    export(args.output, args.per_language, args.seed)
