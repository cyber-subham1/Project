"""Optional local detectors used to build an emotion state from an image."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .compound_classifier import RuleBasedCompoundClassifier, SklearnCompoundClassifier
from .features import face_feature_vector
from .schemas import EmotionState, FaceObservation
from .taxonomy import BASIC_EMOTIONS, COMPOUND_EMOTIONS, facs_for_emotion


class Captioner(Protocol):
    def caption(self, image_path: str) -> str: ...


class FaceAnalyzer(Protocol):
    def analyze(self, image_path: str) -> list[FaceObservation]: ...


class NullCaptioner:
    def caption(self, image_path: str) -> str:
        return ""


class LabelStateBuilder:
    """Build states from labels for dataset generation, ablations, and smoke tests."""

    def from_basic(
        self,
        basic: str,
        image_path: str | None = None,
        general_caption: str = "",
        face_id: int = 1,
    ) -> EmotionState:
        scores = {emotion: 0.0 for emotion in BASIC_EMOTIONS}
        scores[basic] = 1.0
        face = FaceObservation(face_id=face_id, basic_scores=scores, source="label")
        return EmotionState(image_path=image_path, general_caption=general_caption, faces=[face])

    def from_compound(
        self,
        compound: str,
        image_path: str | None = None,
        general_caption: str = "",
        face_id: int = 1,
    ) -> EmotionState:
        if compound not in COMPOUND_EMOTIONS:
            raise ValueError(f"Unknown compound emotion: {compound}")
        from .taxonomy import COMPOUND_COMPONENTS

        basic_scores = {emotion: 0.0 for emotion in BASIC_EMOTIONS}
        for component in COMPOUND_COMPONENTS[compound]:
            basic_scores[component] = 1.0
        compound_scores = {emotion: 0.0 for emotion in COMPOUND_EMOTIONS}
        compound_scores[compound] = 1.0
        action_units = {au: 1.0 for au in facs_for_emotion(compound)}
        face = FaceObservation(
            face_id=face_id,
            basic_scores=basic_scores,
            compound_scores=compound_scores,
            action_units=action_units,
            source="label",
        )
        return EmotionState(image_path=image_path, general_caption=general_caption, faces=[face])


class OpenCVFaceAnalyzer:
    """CPU face detector using OpenCV Haar cascades.

    This does detection only. Emotion scores are intentionally left empty so the
    caller can attach DeepFace, MediaPipe, or precomputed feature predictions.
    """

    def __init__(self, min_size: tuple[int, int] = (32, 32)) -> None:
        self.min_size = min_size

    def analyze(self, image_path: str) -> list[FaceObservation]:
        try:
            import cv2
        except Exception as exc:
            return [FaceObservation(face_id=1, warnings=[f"opencv unavailable: {exc}"])]
        image = cv2.imread(str(image_path))
        if image is None:
            return [FaceObservation(face_id=1, warnings=[f"image not readable: {image_path}"])]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        detector = cv2.CascadeClassifier(cascade_path)
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=self.min_size)
        observations: list[FaceObservation] = []
        for index, (x, y, w, h) in enumerate(faces, start=1):
            observations.append(FaceObservation(face_id=index, bbox=(float(x), float(y), float(w), float(h)), source="opencv_haar"))
        return observations


class PrecomputedFaceAnalyzer:
    """Serve face observations from a precomputed dictionary keyed by image path."""

    def __init__(self, states: dict[str, EmotionState]) -> None:
        self.states = states

    def analyze(self, image_path: str) -> list[FaceObservation]:
        state = self.states.get(image_path) or self.states.get(Path(image_path).name)
        return list(state.faces) if state else []


class CompoundPredictingAnalyzer:
    """Attach compound predictions to observations produced by another analyzer."""

    def __init__(
        self,
        base_analyzer: FaceAnalyzer,
        classifier: SklearnCompoundClassifier | None = None,
        rule_fallback: RuleBasedCompoundClassifier | None = None,
    ) -> None:
        self.base_analyzer = base_analyzer
        self.classifier = classifier
        self.rule_fallback = rule_fallback or RuleBasedCompoundClassifier()

    def analyze(self, image_path: str) -> list[FaceObservation]:
        faces = self.base_analyzer.analyze(image_path)
        for face in faces:
            if face.compound_scores:
                continue
            if self.classifier is not None:
                features = face_feature_vector(face.basic_scores, face.blendshapes, face.action_units, face.landmarks)
                prediction = self.classifier.predict_one(features)
            else:
                prediction = self.rule_fallback.predict_from_basic_scores(face.basic_scores)
            if prediction.label != "unknown":
                face.compound_scores = prediction.scores
        return faces
