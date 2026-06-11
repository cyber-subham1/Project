"""Optional perception backends for building rich emotion states from images."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .compound_classifier import RuleBasedCompoundClassifier
from .features import face_feature_vector
from .schemas import FaceObservation
from .taxonomy import BASIC_EMOTIONS


class CompositeFaceAnalyzer:
    """Merge observations from multiple analyzers by face index."""

    def __init__(self, analyzers: Iterable[object]) -> None:
        self.analyzers = list(analyzers)

    def analyze(self, image_path: str) -> list[FaceObservation]:
        merged: list[FaceObservation] = []
        warnings: list[str] = []
        for analyzer in self.analyzers:
            try:
                observations = analyzer.analyze(image_path)
            except Exception as exc:
                warnings.append(f"{analyzer.__class__.__name__}: {exc}")
                continue
            for index, observation in enumerate(observations):
                if index >= len(merged):
                    merged.append(FaceObservation(face_id=index + 1))
                merge_face_observation(merged[index], observation)
        if not merged and warnings:
            return [FaceObservation(face_id=1, warnings=warnings)]
        for face in merged:
            face.warnings.extend(warnings)
        return merged


class DeepFaceEmotionAnalyzer:
    """DeepFace basic-emotion probability extractor."""

    def __init__(self, detector_backend: str = "opencv", enforce_detection: bool = False) -> None:
        self.detector_backend = detector_backend
        self.enforce_detection = enforce_detection

    def analyze(self, image_path: str) -> list[FaceObservation]:
        try:
            from deepface import DeepFace
        except Exception as exc:
            return [FaceObservation(face_id=1, warnings=[f"deepface unavailable: {exc}"])]

        result = DeepFace.analyze(
            img_path=image_path,
            actions=["emotion"],
            detector_backend=self.detector_backend,
            enforce_detection=self.enforce_detection,
            silent=True,
        )
        items = result if isinstance(result, list) else [result]
        observations: list[FaceObservation] = []
        for index, item in enumerate(items, start=1):
            raw_scores = item.get("emotion", {}) if isinstance(item, dict) else {}
            total = sum(float(value) for value in raw_scores.values()) or 1.0
            scores = {emotion: float(raw_scores.get(emotion, 0.0)) / total for emotion in BASIC_EMOTIONS}
            region = item.get("region", {}) if isinstance(item, dict) else {}
            bbox = None
            if region:
                bbox = (
                    float(region.get("x", 0.0)),
                    float(region.get("y", 0.0)),
                    float(region.get("w", 0.0)),
                    float(region.get("h", 0.0)),
                )
            observations.append(FaceObservation(face_id=index, bbox=bbox, basic_scores=scores, source="deepface"))
        return observations


class MediaPipeFaceLandmarkerAnalyzer:
    """MediaPipe Face Landmarker landmarks and blendshape extractor.

    Requires `mediapipe` and a `.task` model asset. The official Google AI Edge
    docs describe Face Landmarker as outputting 3D face landmarks and face
    blendshape scores for expression analysis.
    """

    def __init__(self, model_asset_path: str, num_faces: int = 5) -> None:
        self.model_asset_path = model_asset_path
        self.num_faces = num_faces
        self._landmarker = None

    def analyze(self, image_path: str) -> list[FaceObservation]:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except Exception as exc:
            return [FaceObservation(face_id=1, warnings=[f"mediapipe unavailable: {exc}"])]

        if not Path(self.model_asset_path).exists():
            return [FaceObservation(face_id=1, warnings=[f"mediapipe model missing: {self.model_asset_path}"])]

        landmarker = self._get_landmarker(python, vision)
        mp_image = mp.Image.create_from_file(image_path)
        result = landmarker.detect(mp_image)
        width, height = _image_size(image_path)
        observations: list[FaceObservation] = []
        for index, landmarks in enumerate(result.face_landmarks, start=1):
            points = [(float(point.x), float(point.y), float(point.z)) for point in landmarks]
            blendshapes = {}
            if result.face_blendshapes and index - 1 < len(result.face_blendshapes):
                blendshapes = {
                    category.category_name: float(category.score)
                    for category in result.face_blendshapes[index - 1]
                }
            bbox = _bbox_from_landmarks(points, width, height)
            observations.append(
                FaceObservation(
                    face_id=index,
                    bbox=bbox,
                    landmarks=points,
                    blendshapes=blendshapes,
                    action_units=approximate_action_units_from_blendshapes(blendshapes),
                    quality=_landmark_quality(points),
                    source="mediapipe_face_landmarker",
                )
            )
        return observations

    def _get_landmarker(self, python, vision):
        if self._landmarker is not None:
            return self._landmarker
        base_options = python.BaseOptions(
            model_asset_path=self.model_asset_path,
            delegate=python.BaseOptions.Delegate.CPU,
        )
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=self.num_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        return self._landmarker


class RichEmotionAnalyzer:
    """DeepFace + MediaPipe + lightweight compound classifier in one analyzer."""

    def __init__(
        self,
        deepface: DeepFaceEmotionAnalyzer | None = None,
        mediapipe: MediaPipeFaceLandmarkerAnalyzer | None = None,
        compound_classifier=None,
        rule_fallback: RuleBasedCompoundClassifier | None = None,
        min_compound_confidence: float = 0.25,
    ) -> None:
        analyzers = [item for item in (deepface, mediapipe) if item is not None]
        self.composite = CompositeFaceAnalyzer(analyzers)
        self.compound_classifier = compound_classifier
        self.rule_fallback = rule_fallback or RuleBasedCompoundClassifier()
        self.min_compound_confidence = min_compound_confidence

    def analyze(self, image_path: str) -> list[FaceObservation]:
        faces = self.composite.analyze(image_path)
        for face in faces:
            if not face.compound_scores:
                if self.compound_classifier is not None:
                    features = face_feature_vector(face.basic_scores, face.blendshapes, face.action_units, face.landmarks)
                    prediction = self.compound_classifier.predict_one(features)
                else:
                    prediction = self.rule_fallback.predict_from_basic_scores(face.basic_scores)
                if prediction.label != "unknown":
                    face.compound_scores = prediction.scores
                    if prediction.confidence < self.min_compound_confidence:
                        face.warnings.append(
                            f"low compound confidence: {prediction.label}={prediction.confidence:.3f}"
                        )
        return faces


def merge_face_observation(target: FaceObservation, source: FaceObservation) -> None:
    if source.bbox and not target.bbox:
        target.bbox = source.bbox
    target.basic_scores.update(source.basic_scores)
    target.compound_scores.update(source.compound_scores)
    if source.landmarks:
        target.landmarks = source.landmarks
    target.blendshapes.update(source.blendshapes)
    target.action_units.update(source.action_units)
    target.quality = min(target.quality, source.quality)
    if target.source == "unknown":
        target.source = source.source
    elif source.source != "unknown" and source.source not in target.source:
        target.source = f"{target.source}+{source.source}"
    target.warnings.extend(source.warnings)


def approximate_action_units_from_blendshapes(blendshapes: dict[str, float]) -> dict[str, float]:
    def max_of(*names: str) -> float:
        return max(float(blendshapes.get(name, 0.0)) for name in names)

    return {
        "AU01": max_of("browInnerUp"),
        "AU02": max_of("browOuterUpLeft", "browOuterUpRight"),
        "AU04": max_of("browDownLeft", "browDownRight"),
        "AU05": max_of("eyeWideLeft", "eyeWideRight"),
        "AU06": max_of("cheekSquintLeft", "cheekSquintRight"),
        "AU07": max_of("eyeSquintLeft", "eyeSquintRight"),
        "AU09": max_of("noseSneerLeft", "noseSneerRight"),
        "AU10": max_of("mouthShrugUpper"),
        "AU12": max_of("mouthSmileLeft", "mouthSmileRight"),
        "AU15": max_of("mouthFrownLeft", "mouthFrownRight"),
        "AU20": max_of("mouthStretchLeft", "mouthStretchRight"),
        "AU23": max_of("mouthPressLeft", "mouthPressRight"),
        "AU24": max_of("mouthPucker"),
        "AU25": max_of("jawOpen", "mouthClose"),
        "AU26": max_of("jawOpen"),
    }


def _image_size(image_path: str) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(image_path) as image:
            return image.size
    except Exception:
        return 1, 1


def _bbox_from_landmarks(landmarks: list[tuple[float, float, float]], width: int, height: int):
    xs = [point[0] for point in landmarks]
    ys = [point[1] for point in landmarks]
    x0, x1 = min(xs) * width, max(xs) * width
    y0, y1 = min(ys) * height, max(ys) * height
    return (float(x0), float(y0), float(x1 - x0), float(y1 - y0))


def _landmark_quality(landmarks: list[tuple[float, float, float]]) -> float:
    if not landmarks:
        return 0.0
    in_range = [0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y, _ in landmarks]
    return sum(in_range) / len(in_range)
