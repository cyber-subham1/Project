#!/usr/bin/env python3
"""Evaluate a lightweight compound classifier with macro-F1 and confusion matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from enhanced_vqa.compound_classifier import load_compound_classifier


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Feature CSV with labels.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--split", default="", help="Optional split value to evaluate, for example test.")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    if args.split:
        if "split" not in df.columns:
            raise SystemExit("--split was provided but CSV has no split column.")
        df = df[df["split"].astype(str).str.lower() == args.split.lower()].copy()
        if df.empty:
            raise SystemExit(f"No rows found for split={args.split!r}.")
    labels = df[args.label_column].astype(str).tolist()
    drop_columns = [column for column in [args.label_column, "image_path", "raw_label", "split", "compound_label", "basic_label"] if column in df.columns]
    feature_df = df.drop(columns=drop_columns).select_dtypes(include="number").replace([np.inf, -np.inf], 0.0).fillna(0.0)
    model = load_compound_classifier(args.model)
    predictions = [model.predict_one(row).label for row in feature_df.to_dict(orient="records")]
    class_names = sorted(set(labels) | set(predictions))
    report = {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels, predictions, average="weighted", zero_division=0),
        "classification_report": classification_report(labels, predictions, output_dict=True, zero_division=0),
        "labels": class_names,
        "confusion_matrix": confusion_matrix(labels, predictions, labels=class_names).tolist(),
        "total": len(labels),
    }
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
