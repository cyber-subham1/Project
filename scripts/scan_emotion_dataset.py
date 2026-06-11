#!/usr/bin/env python3
"""Scan RAF-style emotion datasets into a canonical image,label,split CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enhanced_vqa.image_features import IMAGE_EXTENSIONS, iter_images
from enhanced_vqa.taxonomy import BASIC_RAF_NUMERIC_LABELS, COMPOUND_RAF_NUMERIC_LABELS, normalize_emotion


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Dataset image root or folder containing train/test class folders.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--labels", default="", help="Optional RAF label file/CSV. Supports official list_patition_label.txt.")
    parser.add_argument("--image-column", default="image_path")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--label-space", choices=["auto", "basic", "compound"], default="auto")
    parser.add_argument("--split", default="", help="Optional fixed split if not inferred from path.")
    args = parser.parse_args()

    if args.labels:
        rows = scan_label_file(
            args.root,
            args.labels,
            args.label_space,
            args.split,
            image_column=args.image_column,
            label_column=args.label_column,
        )
    else:
        rows = scan_folder(args.root, args.label_space, args.split)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "label", "raw_label", "split"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


def scan_folder(root: str, label_space: str, fixed_split: str = "") -> list[dict[str, str]]:
    root_path = Path(root)
    image_paths = sorted(iter_images(root_path))
    raw_labels = [infer_raw_label(path, root_path) for path in image_paths]
    resolved_space = infer_label_space(raw_labels, label_space)
    rows = []
    for path, raw_label in zip(image_paths, raw_labels):
        rows.append(
            {
                "image_path": str(path),
                "label": normalize_label(raw_label, resolved_space),
                "raw_label": raw_label,
                "split": fixed_split or infer_split(path),
            }
        )
    return rows


def scan_label_file(
    image_root: str,
    labels_path: str,
    label_space: str,
    fixed_split: str = "",
    image_column: str = "image_path",
    label_column: str = "label",
) -> list[dict[str, str]]:
    root_path = Path(image_root)
    label_rows = read_label_rows(labels_path, image_column, label_column)
    raw_labels = [row[label_column] for row in label_rows]
    resolved_space = infer_label_space(raw_labels, label_space)
    rows = []
    for row in label_rows:
        image_name = row[image_column]
        raw_label = row[label_column]
        rows.append(
            {
                "image_path": str(resolve_image_path(root_path, image_name, raw_label)),
                "label": normalize_label(raw_label, resolved_space),
                "raw_label": raw_label,
                "split": fixed_split or infer_split(Path(image_name)),
            }
        )
    return rows


def read_label_rows(path: str, image_column: str, label_column: str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        first_line = sample.splitlines()[0] if sample.splitlines() else ""
        if "," in first_line:
            rows = list(csv.DictReader(handle))
            if not rows:
                return []
            source_image_column = image_column if image_column in rows[0] else "image" if "image" in rows[0] else "filename"
            source_label_column = label_column if label_column in rows[0] else "label" if "label" in rows[0] else "raw_label"
            return [
                {image_column: row[source_image_column], label_column: row[source_label_column]}
                for row in rows
                if row.get(source_image_column) and row.get(source_label_column)
            ]
        rows = []
        for line in handle:
            parts = line.strip().split()
            if len(parts) >= 2:
                rows.append({image_column: parts[0], label_column: parts[1]})
        return rows


def resolve_image_path(root: Path, image_name: str, raw_label: str) -> Path:
    name_path = Path(image_name)
    split = "train" if name_path.name.startswith("train") else "test" if name_path.name.startswith("test") else ""
    aligned_name = name_path.name
    if "_aligned" not in name_path.stem:
        aligned_name = f"{name_path.stem}_aligned{name_path.suffix}"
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
            return candidate
    return candidates[0]


def infer_raw_label(path: Path, root: Path) -> str:
    parts = path.relative_to(root).parts
    for part in reversed(parts[:-1]):
        lowered = part.lower()
        if lowered in {"train", "test", "val", "valid", "validation", "images", "aligned", "dataset"}:
            continue
        return part
    return path.parent.name


def infer_split(path: Path) -> str:
    for part in path.parts:
        lowered = part.lower()
        if lowered in {"train", "test", "val", "valid", "validation"}:
            return "val" if lowered in {"valid", "validation"} else lowered
    name = path.name.lower()
    if name.startswith("train"):
        return "train"
    if name.startswith("test"):
        return "test"
    return "unknown"


def infer_label_space(raw_labels: list[str], requested: str) -> str:
    if requested != "auto":
        return requested
    numeric = [int(label) for label in raw_labels if str(label).isdigit()]
    if numeric and max(numeric) <= len(BASIC_RAF_NUMERIC_LABELS):
        return "basic"
    return "compound"


def normalize_label(raw_label: str, label_space: str) -> str:
    raw = str(raw_label).strip()
    if raw.isdigit():
        index = int(raw) - 1
        labels = BASIC_RAF_NUMERIC_LABELS if label_space == "basic" else COMPOUND_RAF_NUMERIC_LABELS
        if 0 <= index < len(labels):
            return labels[index]
    normalized = normalize_emotion(raw)
    return normalized or raw.lower().replace("-", "_").replace(" ", "_")


if __name__ == "__main__":
    main()
