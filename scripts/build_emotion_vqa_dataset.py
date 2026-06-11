#!/usr/bin/env python3
"""Build emotion VQA JSONL samples from an image,label CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enhanced_vqa.dataset_tools import build_emotion_vqa_samples, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="CSV containing image and label columns.")
    parser.add_argument("--image-column", default="image_path")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--out", default="data/emotion_vqa.jsonl")
    parser.add_argument("--hard-negatives", type=int, default=3)
    args = parser.parse_args()

    samples = []
    with open(args.csv, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            samples.extend(
                build_emotion_vqa_samples(
                    row[args.image_column],
                    row[args.label_column],
                    hard_negatives=args.hard_negatives,
                )
            )
    write_jsonl(samples, args.out)
    print(f"wrote {len(samples)} samples to {args.out}")


if __name__ == "__main__":
    main()
