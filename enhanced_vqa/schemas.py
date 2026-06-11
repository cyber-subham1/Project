"""Data structures for the enhanced emotion VQA pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .taxonomy import BASIC_EMOTIONS, COMPOUND_EMOTIONS, display_emotion


def _top_score(scores: dict[str, float]) -> tuple[str | None, float]:
    if not scores:
        return None, 0.0
    label, score = max(scores.items(), key=lambda item: item[1])
    return label, float(score)


@dataclass
class FaceObservation:
    """All evidence known for one detected face."""

    face_id: int
    bbox: tuple[float, float, float, float] | None = None
    basic_scores: dict[str, float] = field(default_factory=dict)
    compound_scores: dict[str, float] = field(default_factory=dict)
    landmarks: list[tuple[float, float, float]] = field(default_factory=list)
    blendshapes: dict[str, float] = field(default_factory=dict)
    action_units: dict[str, float] = field(default_factory=dict)
    quality: float = 1.0
    source: str = "unknown"
    warnings: list[str] = field(default_factory=list)

    @property
    def basic_emotion(self) -> str | None:
        return _top_score(self.basic_scores)[0]

    @property
    def basic_confidence(self) -> float:
        return _top_score(self.basic_scores)[1]

    @property
    def compound_emotion(self) -> str | None:
        return _top_score(self.compound_scores)[0]

    @property
    def compound_confidence(self) -> float:
        return _top_score(self.compound_scores)[1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "face_id": self.face_id,
            "bbox": self.bbox,
            "basic_scores": self.basic_scores,
            "compound_scores": self.compound_scores,
            "landmarks": self.landmarks,
            "blendshapes": self.blendshapes,
            "action_units": self.action_units,
            "quality": self.quality,
            "source": self.source,
            "warnings": self.warnings,
        }


@dataclass
class EmotionState:
    """Structured visual-emotion state used before answer generation."""

    image_path: str | None = None
    general_caption: str = ""
    faces: list[FaceObservation] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def face_count(self) -> int:
        return len(self.faces)

    def count_basic(self, emotion: str) -> int:
        return sum(self._is_basic_present(face, emotion) for face in self.faces)

    def count_compound(self, emotion: str) -> int:
        return sum(self._is_compound_present(face, emotion) for face in self.faces)

    def present_basic(self) -> list[str]:
        return [emotion for emotion in BASIC_EMOTIONS if self.count_basic(emotion)]

    def present_compounds(self) -> list[str]:
        return [emotion for emotion in COMPOUND_EMOTIONS if self.count_compound(emotion)]

    def to_context(self, include_absences: bool = True) -> str:
        parts: list[str] = []
        if self.general_caption:
            parts.append(self.general_caption.strip().rstrip(".") + ".")
        if self.face_count == 0:
            parts.append("No face is detected.")
        elif self.face_count == 1:
            parts.append("1 person is visible.")
        else:
            parts.append(f"{self.face_count} people are visible.")

        for emotion in BASIC_EMOTIONS:
            count = self.count_basic(emotion)
            if count:
                noun = "person is" if count == 1 else "people are"
                parts.append(f"{count} {noun} {display_emotion(emotion)}.")
            elif include_absences:
                parts.append(f"No one is {display_emotion(emotion)}.")

        for emotion in COMPOUND_EMOTIONS:
            count = self.count_compound(emotion)
            if count:
                noun = "person is" if count == 1 else "people are"
                parts.append(f"{count} {noun} {display_emotion(emotion)}.")
            elif include_absences:
                parts.append(f"No one is {display_emotion(emotion)}.")

        return " ".join(parts)

    def known_question_answers(self) -> dict[str, str]:
        qas: dict[str, str] = {}
        for emotion in BASIC_EMOTIONS:
            display = display_emotion(emotion)
            count = self.count_basic(emotion)
            qas[f"is anyone {display}?"] = "yes" if count else "no"
            qas[f"how many people are {display}?"] = str(count)
        for emotion in COMPOUND_EMOTIONS:
            display = display_emotion(emotion)
            count = self.count_compound(emotion)
            qas[f"is anyone {display}?"] = "yes" if count else "no"
            qas[f"how many people are {display}?"] = str(count)
        qas["how many people are there?"] = str(self.face_count)
        qas["what emotions are present?"] = ", ".join(
            display_emotion(item) for item in self.present_basic() + self.present_compounds()
        ) or "none"
        return qas

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_path": self.image_path,
            "general_caption": self.general_caption,
            "faces": [face.to_dict() for face in self.faces],
            "metadata": self.metadata,
        }

    def _is_basic_present(self, face: FaceObservation, emotion: str) -> bool:
        score = float(face.basic_scores.get(emotion, 0.0))
        return score >= 0.5 or face.basic_emotion == emotion

    def _is_compound_present(self, face: FaceObservation, emotion: str) -> bool:
        score = float(face.compound_scores.get(emotion, 0.0))
        return score >= 0.5 or face.compound_emotion == emotion
