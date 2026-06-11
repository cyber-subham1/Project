#!/usr/bin/env python3
"""Choose an abstention threshold from prediction records."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, help="CSV/JSONL with confidence and correct fields.")
    parser.add_argument("--confidence-column", default="confidence")
    parser.add_argument("--correct-column", default="correct")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    records = read_records(args.predictions)
    best = None
    for step in range(0, 101):
        threshold = step / 100.0
        kept = [row for row in records if float(row[args.confidence_column]) >= threshold]
        if not kept:
            continue
        correct = sum(int(row[args.correct_column]) for row in kept)
        accuracy = correct / len(kept)
        coverage = len(kept) / len(records)
        score = 2 * accuracy * coverage / (accuracy + coverage) if accuracy + coverage else 0.0
        candidate = {
            "threshold": threshold,
            "kept": len(kept),
            "total": len(records),
            "coverage": coverage,
            "accuracy_at_threshold": accuracy,
            "accuracy_coverage_hmean": score,
        }
        if best is None or candidate["accuracy_coverage_hmean"] > best["accuracy_coverage_hmean"]:
            best = candidate
    text = json.dumps(best or {}, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


def read_records(path: str) -> list[dict[str, object]]:
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    main()
