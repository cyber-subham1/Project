#!/usr/bin/env python3
"""Extract CPU image/face features from a canonical image,label CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enhanced_vqa.image_features import extract_cpu_image_features
from enhanced_vqa.features import face_feature_vector
from enhanced_vqa.perception import DeepFaceEmotionAnalyzer, MediaPipeFaceLandmarkerAnalyzer, RichEmotionAnalyzer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="CSV with image_path,label,split columns.")
    parser.add_argument("--out", required=True, help="Output numeric feature CSV.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--use-deepface", action="store_true", help="Add DeepFace basic emotion probabilities when available.")
    parser.add_argument("--mediapipe-model", default="", help="Optional MediaPipe Face Landmarker .task model path.")
    args = parser.parse_args()

    with open(args.manifest, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if args.limit:
        rows = rows[: args.limit]

    output_rows = []
    errors = []
    feature_names: set[str] = set()
    analyzer = None
    if args.use_deepface or args.mediapipe_model:
        analyzer = RichEmotionAnalyzer(
            deepface=DeepFaceEmotionAnalyzer() if args.use_deepface else None,
            mediapipe=MediaPipeFaceLandmarkerAnalyzer(args.mediapipe_model) if args.mediapipe_model else None,
        )
    for index, row in enumerate(rows, start=1):
        try:
            features = extract_cpu_image_features(row["image_path"], image_size=args.image_size)
            if analyzer is not None:
                faces = analyzer.analyze(row["image_path"])
                if faces:
                    rich_features = face_feature_vector(
                        faces[0].basic_scores,
                        faces[0].blendshapes,
                        faces[0].action_units,
                        faces[0].landmarks,
                    )
                    features.update(rich_features)
                    features["rich_face_quality"] = float(faces[0].quality)
                    features["rich_face_warning_count"] = float(len(faces[0].warnings))
        except Exception as exc:
            if not args.continue_on_error:
                raise
            errors.append({"image_path": row.get("image_path", ""), "error": str(exc)})
            continue
        feature_names.update(features)
        output_rows.append({**row, **features})
        if index % 500 == 0:
            print(f"processed {index}/{len(rows)} images")

    fieldnames = ["image_path", "label", "raw_label", "split"] + sorted(feature_names)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"wrote {len(output_rows)} feature rows to {args.out}")
    if errors:
        error_path = Path(args.out).with_suffix(Path(args.out).suffix + ".errors.jsonl")
        with error_path.open("w", encoding="utf-8") as handle:
            for error in errors:
                handle.write(str(error) + "\n")
        print(f"wrote {len(errors)} errors to {error_path}")


if __name__ == "__main__":
    main()
