#!/usr/bin/env python3
"""Evaluate deterministic emotion-state answering on JSONL samples."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from enhanced_vqa import EmotionQuestionAnswerer
from enhanced_vqa.compound_classifier import load_compound_classifier
from enhanced_vqa.dataset_tools import state_from_label
from enhanced_vqa.detectors import LabelStateBuilder
from enhanced_vqa.schemas import EmotionState, FaceObservation
from enhanced_vqa.taxonomy import BASIC_EMOTIONS, COMPOUND_COMPONENTS, COMPOUND_EMOTIONS


def normalize_answer(text: str) -> str:
    return " ".join(str(text).lower().replace("-", " ").split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--feature-csv", default="", help="Optional feature CSV used to predict labels before answering.")
    parser.add_argument("--compound-model", default="", help="Optional compound classifier for feature-csv rows.")
    parser.add_argument("--split", default="", help="Optional feature split to use, for example test.")
    parser.add_argument("--low-confidence-threshold", type=float, default=0.25)
    parser.add_argument("--paper-baseline", type=float, default=0.74)
    args = parser.parse_args()

    answerer = EmotionQuestionAnswerer(low_confidence_threshold=args.low_confidence_threshold)
    predicted_states = {}
    if args.feature_csv and args.compound_model:
        predicted_states = load_predicted_states(args.feature_csv, args.compound_model, args.split)
    total = 0
    correct = 0
    by_task: dict[str, dict[str, int]] = {}
    binary_records: list[tuple[str, int, int]] = []
    failures = []
    with open(args.jsonl, encoding="utf-8") as handle:
        for line in handle:
            sample = json.loads(line)
            image_path = sample.get("image_path", "")
            if predicted_states:
                state = predicted_states.get(image_path) or predicted_states.get(Path(image_path).name)
                if state is None:
                    continue
            else:
                label = sample.get("compound_label")
                basic_label = sample.get("basic_label")
                if label:
                    state = state_from_label(label, image_path=image_path)
                elif basic_label:
                    state = LabelStateBuilder().from_basic(basic_label, image_path=image_path)
                else:
                    continue
            result = answerer.answer(sample["question"], state)
            expected = normalize_answer(sample["answer"])
            predicted = normalize_answer(result.answer)
            is_correct = expected == predicted
            if expected in {"yes", "no"} and predicted in {"yes", "no"}:
                binary_records.append((sample.get("task", "unknown"), int(expected == "yes"), int(predicted == "yes")))
            total += 1
            correct += int(is_correct)
            task = sample.get("task", "unknown")
            by_task.setdefault(task, {"total": 0, "correct": 0})
            by_task[task]["total"] += 1
            by_task[task]["correct"] += int(is_correct)
            if not is_correct and len(failures) < 20:
                failures.append(
                    {
                        "question": sample["question"],
                        "expected": sample["answer"],
                        "predicted": result.answer,
                        "label": sample.get("compound_label") or sample.get("basic_label"),
                        "task": task,
                        "image_path": image_path,
                    }
                )

    accuracy = correct / total if total else 0.0
    report = {
        "accuracy": accuracy,
        "total": total,
        "correct": correct,
        "by_task": {
            task: {**stats, "accuracy": stats["correct"] / stats["total"] if stats["total"] else 0.0}
            for task, stats in sorted(by_task.items())
        },
        "failures": failures,
        "binary_metrics": binary_metrics(binary_records),
        "paper_baseline_accuracy": args.paper_baseline,
        "delta_vs_paper_baseline": accuracy - args.paper_baseline if total else None,
        "prediction_source": "feature_classifier" if predicted_states else "ground_truth_label_state",
    }
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


def binary_metrics(records: list[tuple[str, int, int]]) -> dict[str, object]:
    if not records:
        return {}
    y_true = [record[1] for record in records]
    y_pred = [record[2] for record in records]
    by_task: dict[str, dict[str, object]] = {}
    for task in sorted({record[0] for record in records}):
        task_true = [record[1] for record in records if record[0] == task]
        task_pred = [record[2] for record in records if record[0] == task]
        by_task[task] = metric_dict(task_true, task_pred)
    return {"overall": metric_dict(y_true, y_pred), "by_task": by_task}


def metric_dict(y_true: list[int], y_pred: list[int]) -> dict[str, object]:
    tp = sum(1 for true, pred in zip(y_true, y_pred) if true == 1 and pred == 1)
    fn = sum(1 for true, pred in zip(y_true, y_pred) if true == 1 and pred == 0)
    fp = sum(1 for true, pred in zip(y_true, y_pred) if true == 0 and pred == 1)
    tn = sum(1 for true, pred in zip(y_true, y_pred) if true == 0 and pred == 0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix_expected_true_false_predicted_true_false": [[tp, fn], [fp, tn]],
        "total": len(y_true),
    }


def load_predicted_states(feature_csv: str, model_path: str, split: str = "") -> dict[str, EmotionState]:
    import numpy as np
    import pandas as pd

    df = pd.read_csv(feature_csv)
    if split:
        if "split" not in df.columns:
            raise SystemExit("--split was provided but feature CSV has no split column.")
        df = df[df["split"].astype(str).str.lower() == split.lower()].copy()
    drop_columns = [
        column
        for column in ["label", "image_path", "raw_label", "split", "compound_label", "basic_label"]
        if column in df.columns
    ]
    feature_df = df.drop(columns=drop_columns).select_dtypes(include="number").replace([np.inf, -np.inf], 0.0).fillna(0.0)
    model = load_compound_classifier(model_path)
    states: dict[str, EmotionState] = {}
    for metadata, features in zip(df.to_dict(orient="records"), feature_df.to_dict(orient="records")):
        prediction = model.predict_one(features)
        if prediction.label not in COMPOUND_EMOTIONS:
            continue
        basic_scores = {emotion: 0.0 for emotion in BASIC_EMOTIONS}
        for component in COMPOUND_COMPONENTS[prediction.label]:
            basic_scores[component] = 1.0
        face = FaceObservation(
            face_id=1,
            basic_scores=basic_scores,
            compound_scores=prediction.scores,
            source="feature_classifier",
        )
        state = EmotionState(image_path=metadata["image_path"], faces=[face])
        states[metadata["image_path"]] = state
        states[Path(metadata["image_path"]).name] = state
    return states


if __name__ == "__main__":
    main()
