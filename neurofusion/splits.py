"""Deterministic, participant-disjoint fold assignments from a local trial manifest."""
import argparse
import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path

FIELDS = ("dataset", "participant_id", "trial_id")


def assign_folds(rows, folds=5, seed=42):
    if folds < 2:
        raise ValueError("at least two folds required")
    groups = defaultdict(set)
    seen = set()
    for row in rows:
        key = tuple((row.get(field) or "").strip() for field in FIELDS)
        if not all(key):
            raise ValueError("missing dataset, participant or trial identifier")
        if key in seen:
            raise ValueError("duplicate trial")
        seen.add(key)
        groups[key[0]].add(key[1])
    if not groups:
        raise ValueError("empty manifest")
    assignments = []
    rng = random.Random(seed)
    for dataset, participants in sorted(groups.items()):
        if len(participants) < folds:
            raise ValueError(f"{dataset}: fewer participants than folds")
        ordered = sorted(participants)
        rng.shuffle(ordered)
        assignments.extend(
            {"dataset": dataset, "participant_id": person, "fold": i % folds}
            for i, person in enumerate(ordered)
        )
    validate_folds(assignments, folds)
    return sorted(assignments, key=lambda a: (a["dataset"], a["participant_id"]))


def validate_folds(assignments, folds):
    seen = set()
    covered = defaultdict(set)
    for item in assignments:
        key = (item["dataset"], item["participant_id"])
        fold = item["fold"]
        if key in seen or not isinstance(fold, int) or not 0 <= fold < folds:
            raise ValueError("duplicate participant or invalid fold")
        seen.add(key)
        covered[key[0]].add(fold)
    if not covered or any(v != set(range(folds)) for v in covered.values()):
        raise ValueError("every dataset must cover every fold")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must differ")
    raw = args.input.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if not set(FIELDS).issubset(reader.fieldnames or []):
        parser.error("required columns: " + ", ".join(FIELDS))
    try:
        assignments = assign_folds(reader, args.folds, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    report = {"schema_version": 1, "input_sha256": hashlib.sha256(raw).hexdigest(),
              "seed": args.seed, "folds": args.folds, "assignments": assignments}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
