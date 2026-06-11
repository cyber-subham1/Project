#!/usr/bin/env python3
"""Evaluate the enhanced pipeline end-to-end on VQA JSONL samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enhanced_vqa import EnhancedEmotionVQAPipeline
from enhanced_vqa.captioning import HuggingFaceBertQABackend, HuggingFaceBLIPCaptioner, HuggingFaceBLIPVQABackend
from enhanced_vqa.compound_classifier import load_compound_classifier
from enhanced_vqa.perception import DeepFaceEmotionAnalyzer, MediaPipeFaceLandmarkerAnalyzer, RichEmotionAnalyzer


def normalize_answer(text: str) -> str:
    return " ".join(str(text).lower().replace("-", " ").split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--compound-model", default="")
    parser.add_argument("--mediapipe-model", default="")
    parser.add_argument("--use-deepface", action="store_true")
    parser.add_argument("--captioner", choices=["none", "blip"], default="none")
    parser.add_argument("--qa-backend", choices=["none", "bert", "blip"], default="none")
    args = parser.parse_args()

    compound_model = load_compound_classifier(args.compound_model) if args.compound_model else None
    deepface = DeepFaceEmotionAnalyzer() if args.use_deepface else None
    mediapipe = MediaPipeFaceLandmarkerAnalyzer(args.mediapipe_model) if args.mediapipe_model else None
    analyzer = RichEmotionAnalyzer(deepface=deepface, mediapipe=mediapipe, compound_classifier=compound_model)
    captioner = HuggingFaceBLIPCaptioner() if args.captioner == "blip" else None
    qa_backend = None
    if args.qa_backend == "bert":
        qa_backend = HuggingFaceBertQABackend()
    elif args.qa_backend == "blip":
        qa_backend = HuggingFaceBLIPVQABackend()
    pipeline = EnhancedEmotionVQAPipeline(captioner=captioner, face_analyzer=analyzer, qa_backend=qa_backend)

    total = 0
    correct = 0
    failures = []
    by_task: dict[str, dict[str, int]] = {}
    with open(args.jsonl, encoding="utf-8") as handle:
        for line in handle:
            if args.limit and total >= args.limit:
                break
            sample = json.loads(line)
            result = pipeline.answer(sample["question"], image_path=sample["image_path"])
            expected = normalize_answer(sample["answer"])
            predicted = normalize_answer(result.answer)
            is_correct = expected == predicted
            total += 1
            correct += int(is_correct)
            task = sample.get("task", "unknown")
            by_task.setdefault(task, {"total": 0, "correct": 0})
            by_task[task]["total"] += 1
            by_task[task]["correct"] += int(is_correct)
            if not is_correct and len(failures) < 50:
                failures.append(
                    {
                        "image_path": sample["image_path"],
                        "question": sample["question"],
                        "expected": sample["answer"],
                        "predicted": result.answer,
                        "source": result.source,
                        "task": task,
                    }
                )

    report = {
        "accuracy": correct / total if total else 0.0,
        "total": total,
        "correct": correct,
        "by_task": {
            task: {**stats, "accuracy": stats["correct"] / stats["total"] if stats["total"] else 0.0}
            for task, stats in sorted(by_task.items())
        },
        "failures": failures,
        "paper_baseline_accuracy": 0.74,
        "delta_vs_paper_baseline": (correct / total - 0.74) if total else None,
    }
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
