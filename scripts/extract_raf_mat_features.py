#!/usr/bin/env python3
"""Export RAF-provided .mat feature matrices to canonical feature CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import scipy.io as sio


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="Canonical image_path,label,raw_label,split CSV.")
    parser.add_argument("--mat", required=True, help="RAF feature .mat file.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--train-key", default="", help="MAT key for train features. Auto-detected when omitted.")
    parser.add_argument("--test-key", default="", help="MAT key for test features. Auto-detected when omitted.")
    parser.add_argument("--prefix", default="", help="Feature column prefix. Defaults to MAT filename stem.")
    parser.add_argument("--max-features", type=int, default=0, help="Optional first-N feature cap for fast smoke tests.")
    args = parser.parse_args()

    manifest = read_manifest(args.manifest)
    train_rows = [row for row in manifest if row["split"].lower() == "train"]
    test_rows = [row for row in manifest if row["split"].lower() == "test"]

    data = sio.loadmat(args.mat)
    train_key, test_key = resolve_keys(data, args.train_key, args.test_key)
    train_x = data[train_key]
    test_x = data[test_key]
    if args.max_features:
        train_x = train_x[:, : args.max_features]
        test_x = test_x[:, : args.max_features]
    if train_x.shape[0] != len(train_rows) or test_x.shape[0] != len(test_rows):
        raise SystemExit(
            f"Feature row mismatch: {train_key} has {train_x.shape[0]} rows for {len(train_rows)} train images; "
            f"{test_key} has {test_x.shape[0]} rows for {len(test_rows)} test images."
        )

    prefix = args.prefix or Path(args.mat).stem.lower().replace("-", "_")
    feature_names = [f"{prefix}_{index:04d}" for index in range(train_x.shape[1])]
    rows = rows_with_features(train_rows, train_x, feature_names)
    rows.extend(rows_with_features(test_rows, test_x, feature_names))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {len(rows)} rows and {len(feature_names)} features to {args.out}")


def read_manifest(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def resolve_keys(data: dict, train_key: str, test_key: str) -> tuple[str, str]:
    public_keys = [key for key in data if not key.startswith("__")]
    if train_key and test_key:
        return train_key, test_key
    train_candidates = [key for key in public_keys if key.lower().endswith("_train") or "train" in key.lower()]
    test_candidates = [key for key in public_keys if key.lower().endswith("_test") or "test" in key.lower()]
    if not train_candidates or not test_candidates:
        raise SystemExit(f"Could not auto-detect train/test keys. Available keys: {public_keys}")
    return train_candidates[0], test_candidates[0]


def rows_with_features(
    metadata_rows: list[dict[str, str]],
    matrix,
    feature_names: list[str],
) -> list[dict[str, object]]:
    rows = []
    for metadata, values in zip(metadata_rows, matrix):
        row: dict[str, object] = {
            "image_path": metadata["image_path"],
            "label": metadata["label"],
            "raw_label": metadata["raw_label"],
            "split": metadata["split"],
        }
        row.update({name: float(value) for name, value in zip(feature_names, values)})
        rows.append(row)
    return rows


if __name__ == "__main__":
    main()
