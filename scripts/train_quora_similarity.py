#!/usr/bin/env python3
"""Train a CPU similar-question classifier from Quora Question Pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from enhanced_vqa.question_pair_classifier import QuestionPairSimilarityModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--question1-column", default="question1")
    parser.add_argument("--question2-column", default="question2")
    parser.add_argument("--label-column", default="is_duplicate")
    parser.add_argument("--max-rows", type=int, default=100000)
    parser.add_argument("--model-out", default="models/quora_similarity.pkl")
    parser.add_argument(
        "--variant",
        default="tfidf_logreg_baseline",
        choices=["tfidf_logreg_baseline", "word_char_symmetric_linearsvc"],
    )
    parser.add_argument("--tune-threshold-for-accuracy", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    df = df[[args.question1_column, args.question2_column, args.label_column]].dropna()
    if args.max_rows and len(df) > args.max_rows:
        df = df.sample(args.max_rows, random_state=42)
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df[args.label_column],
    )
    model = QuestionPairSimilarityModel(variant=args.variant).fit(
        train_df[args.question1_column].astype(str).tolist(),
        train_df[args.question2_column].astype(str).tolist(),
        train_df[args.label_column].astype(int).tolist(),
        variant=args.variant,
    )
    train_questions1 = train_df[args.question1_column].astype(str).tolist()
    train_questions2 = train_df[args.question2_column].astype(str).tolist()
    train_labels = train_df[args.label_column].astype(int).to_numpy()
    test_questions1 = test_df[args.question1_column].astype(str).tolist()
    test_questions2 = test_df[args.question2_column].astype(str).tolist()
    test_labels = test_df[args.label_column].astype(int).to_numpy()
    if args.tune_threshold_for_accuracy:
        train_scores = np.asarray(model.predict_raw_scores_for_pairs(train_questions1, train_questions2))
        model.decision_threshold = choose_threshold_for_accuracy(train_scores, train_labels)
    predictions = model.predict_labels_for_pairs(test_questions1, test_questions2)
    report = classification_report(test_labels, predictions, output_dict=True, zero_division=0)
    paper_rf_accuracy = 0.8154
    report.update(
        {
            "variant": args.variant,
            "max_rows": args.max_rows,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "decision_threshold": float(model.decision_threshold),
            "accuracy": float(accuracy_score(test_labels, predictions)),
            "precision_duplicate": float(precision_score(test_labels, predictions, zero_division=0)),
            "recall_duplicate": float(recall_score(test_labels, predictions, zero_division=0)),
            "f1_duplicate": float(f1_score(test_labels, predictions, zero_division=0)),
            "confusion_matrix_labels_1_0": confusion_matrix(test_labels, predictions, labels=[1, 0]).tolist(),
            "paper_table6": {
                "logistic_regression_accuracy": 0.7619,
                "xgb_accuracy": 0.7593,
                "random_forest_accuracy": paper_rf_accuracy,
                "delta_vs_random_forest_points": float((accuracy_score(test_labels, predictions) - paper_rf_accuracy) * 100),
            },
        }
    )
    model.save(args.model_out)
    report_path = Path(args.model_out).with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "model": args.model_out,
                "report": str(report_path),
                "variant": args.variant,
                "accuracy": report["accuracy"],
                "f1_duplicate": report["f1_duplicate"],
                "delta_vs_paper_rf_points": report["paper_table6"]["delta_vs_random_forest_points"],
            },
            indent=2,
        )
    )


def choose_threshold_for_accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    candidates = np.quantile(scores, np.linspace(0.02, 0.98, 193))
    best_threshold = 0.5
    best_accuracy = -1.0
    for threshold in candidates:
        accuracy = accuracy_score(labels, scores >= threshold)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = float(threshold)
    return best_threshold


if __name__ == "__main__":
    main()
