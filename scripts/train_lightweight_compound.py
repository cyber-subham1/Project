#!/usr/bin/env python3
"""Train a CPU compound-emotion classifier from numeric feature CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from enhanced_vqa.compound_classifier import HierarchicalCompoundClassifier, SklearnCompoundClassifier


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="CSV with a label column and numeric feature columns.")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--model-out", default="models/lightweight_compound.pkl")
    parser.add_argument(
        "--model-type",
        default="logreg",
        choices=["logreg", "random_forest", "linear_svm", "hist_gbdt", "hierarchical_logreg"],
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--train-split", default="", help="Use rows with this split value for training when a split column exists.")
    parser.add_argument("--test-split", default="", help="Use rows with this split value for testing when a split column exists.")
    parser.add_argument(
        "--include-prefixes",
        default="",
        help="Optional comma-separated numeric feature prefixes to keep, e.g. basic_,blendshape_,au_,geom_.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    if args.label_column not in df.columns:
        raise SystemExit(f"Missing label column: {args.label_column}")
    drop_columns = [column for column in [args.label_column, "image_path", "raw_label", "split", "compound_label", "basic_label"] if column in df.columns]
    feature_df = df.drop(columns=drop_columns).select_dtypes(include="number").replace([np.inf, -np.inf], 0.0).fillna(0.0)
    if args.include_prefixes:
        prefixes = tuple(prefix.strip() for prefix in args.include_prefixes.split(",") if prefix.strip())
        feature_df = feature_df[[column for column in feature_df.columns if column.startswith(prefixes)]]
        if feature_df.empty:
            raise SystemExit(f"No numeric feature columns matched prefixes: {args.include_prefixes}")
    labels = df[args.label_column].astype(str)
    if args.train_split and args.test_split and "split" in df.columns:
        split_values = df["split"].astype(str).str.lower()
        train_mask = split_values == args.train_split.lower()
        test_mask = split_values == args.test_split.lower()
        train_x, test_x = feature_df[train_mask], feature_df[test_mask]
        train_y, test_y = labels[train_mask], labels[test_mask]
        if train_x.empty or test_x.empty:
            raise SystemExit(
                f"Requested split train={args.train_split!r}, test={args.test_split!r}, "
                f"but got {len(train_x)} train rows and {len(test_x)} test rows."
            )
    else:
        train_x, test_x, train_y, test_y = train_test_split(
            feature_df,
            labels,
            test_size=args.test_size,
            random_state=42,
            stratify=labels if labels.value_counts().min() >= 2 else None,
        )

    if args.model_type == "hierarchical_logreg":
        clf = HierarchicalCompoundClassifier().fit(train_x.to_dict(orient="records"), train_y.tolist())
    else:
        clf = SklearnCompoundClassifier().fit(train_x.to_dict(orient="records"), train_y.tolist(), model_type=args.model_type)
    predictions = [clf.predict_one(row).label for row in test_x.to_dict(orient="records")]
    report = classification_report(test_y, predictions, output_dict=True, zero_division=0)
    clf.save(args.model_out)

    report_path = Path(args.model_out).with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"model": args.model_out, "report": str(report_path), "macro_f1": report["macro avg"]["f1-score"]}, indent=2))


if __name__ == "__main__":
    main()
