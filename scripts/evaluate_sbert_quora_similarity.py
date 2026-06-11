#!/usr/bin/env python3
"""Evaluate SBERT cosine-threshold question-pair similarity on Quora."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--question1-column", default="question1")
    parser.add_argument("--question2-column", default="question2")
    parser.add_argument("--label-column", default="is_duplicate")
    parser.add_argument("--max-rows", type=int, default=100000)
    parser.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--cache-folder", default="")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out", required=True)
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

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.model_name, cache_folder=args.cache_folder or None)
    train_scores = cosine_scores(
        model,
        train_df[args.question1_column].astype(str).tolist(),
        train_df[args.question2_column].astype(str).tolist(),
        args.batch_size,
    )
    test_scores = cosine_scores(
        model,
        test_df[args.question1_column].astype(str).tolist(),
        test_df[args.question2_column].astype(str).tolist(),
        args.batch_size,
    )
    train_y = train_df[args.label_column].astype(int).to_numpy()
    test_y = test_df[args.label_column].astype(int).to_numpy()
    threshold = choose_threshold(train_scores, train_y)
    predictions = (test_scores >= threshold).astype(int)
    report = {
        "backend": "sbert_cosine_threshold",
        "model_name": args.model_name,
        "max_rows": args.max_rows,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(test_y, predictions)),
        "precision": float(precision_score(test_y, predictions, zero_division=0)),
        "recall": float(recall_score(test_y, predictions, zero_division=0)),
        "f1_duplicate": float(f1_score(test_y, predictions, zero_division=0)),
        "classification_report": classification_report(test_y, predictions, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(test_y, predictions, labels=[1, 0]).tolist(),
        "paper_table6": {
            "logistic_regression_accuracy": 0.7619,
            "xgb_accuracy": 0.7593,
            "random_forest_accuracy": 0.8154,
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def cosine_scores(model, question1: list[str], question2: list[str], batch_size: int) -> np.ndarray:
    emb1 = model.encode(question1, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
    emb2 = model.encode(question2, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
    return np.sum(emb1 * emb2, axis=1)


def choose_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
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
