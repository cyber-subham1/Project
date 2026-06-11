#!/usr/bin/env python3
"""Prepare RAF-DB compound emotion VQA JSONL from an image-label file."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enhanced_vqa.dataset_tools import build_basic_emotion_vqa_samples, build_emotion_vqa_samples, write_jsonl

RAF_PAPER_LABELS = [
    "happily_surprised",
    "happily_disgusted",
    "sadly_fearful",
    "sadly_angry",
    "sadly_surprised",
    "sadly_disgusted",
    "fearfully_angry",
    "fearfully_surprised",
    "angrily_surprised",
    "angrily_disgusted",
    "disgustedly_surprised",
]

BASIC_RAF_LABELS = [
    "surprise",
    "fear",
    "disgust",
    "happy",
    "sad",
    "angry",
    "neutral",
]


def read_rows(path: str, image_column: str, label_column: str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        sample = handle.read(2048)
        handle.seek(0)
        if "," in sample.splitlines()[0]:
            return list(csv.DictReader(handle))
        rows = []
        for line in handle:
            parts = line.strip().split()
            if len(parts) >= 2:
                rows.append({image_column: parts[0], label_column: parts[1]})
        return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True, help="RAF label file or CSV.")
    parser.add_argument("--image-root", default="", help="Optional root prepended to image names.")
    parser.add_argument("--image-column", default="image_path")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--out", default="data/rafdb_emotion_vqa.jsonl")
    parser.add_argument("--label-base", type=int, default=1)
    parser.add_argument("--label-space", choices=["auto", "basic", "compound"], default="auto")
    args = parser.parse_args()

    rows = read_rows(args.labels, args.image_column, args.label_column)
    label_space = infer_label_space(rows, args.label_column, args.label_space)
    samples = []
    for row in rows:
        image_column = args.image_column if args.image_column in row else "image" if "image" in row else args.image_column
        raw_label = row[args.label_column]
        image_path = resolve_image_path(args.image_root, row[image_column], raw_label)
        if label_space == "basic":
            label = BASIC_RAF_LABELS[int(raw_label) - args.label_base] if raw_label.isdigit() else raw_label
            samples.extend(build_basic_emotion_vqa_samples(image_path, label))
        else:
            label = RAF_PAPER_LABELS[int(raw_label) - args.label_base] if raw_label.isdigit() else raw_label
            samples.extend(build_emotion_vqa_samples(image_path, label))
    write_jsonl(samples, args.out)
    print(f"wrote {len(samples)} RAF-DB {label_space} emotion VQA samples to {args.out}")


def infer_label_space(rows: list[dict[str, str]], label_column: str, requested: str) -> str:
    if requested != "auto":
        return requested
    numeric_labels = [int(row[label_column]) for row in rows if str(row[label_column]).isdigit()]
    if numeric_labels and max(numeric_labels) <= len(BASIC_RAF_LABELS):
        return "basic"
    return "compound"


def resolve_image_path(image_root: str, image_name: str, raw_label: str) -> str:
    if not image_root:
        return image_name
    root = Path(image_root)
    split = "train" if image_name.startswith("train") else "test" if image_name.startswith("test") else ""
    image = Path(image_name)
    aligned_name = image.name
    if "_aligned" not in image.stem:
        aligned_name = f"{image.stem}_aligned{image.suffix}"
    candidates = [
        root / image_name,
        root / aligned_name,
        root / split / raw_label / image_name if split else root / raw_label / image_name,
        root / split / raw_label / aligned_name if split else root / raw_label / aligned_name,
        root / split / image_name if split else root / image_name,
        root / split / aligned_name if split else root / aligned_name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(candidates[0])


if __name__ == "__main__":
    main()
