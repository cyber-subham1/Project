"""Deterministic emotion answerer with optional known-question fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import Counter

from .question_router import QuestionRouter, QuestionType
from .schemas import EmotionState
from .similarity import KnownQuestionMatcher
from .taxonomy import (
    BASIC_EMOTIONS,
    COMPOUND_EMOTIONS,
    NEGATIVE_EMOTIONS,
    POSITIVE_EMOTIONS,
    display_emotion,
)


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    confidence: float
    source: str
    question_type: str
    evidence: dict[str, object] = field(default_factory=dict)


class EmotionQuestionAnswerer:
    def __init__(
        self,
        router: QuestionRouter | None = None,
        matcher: KnownQuestionMatcher | None = None,
        low_confidence_threshold: float = 0.25,
    ) -> None:
        self.router = router or QuestionRouter()
        self.matcher = matcher or KnownQuestionMatcher()
        self.low_confidence_threshold = low_confidence_threshold

    def answer(self, question: str, state: EmotionState) -> AnswerResult:
        routed = self.router.route(question)
        if routed.question_type == QuestionType.COUNT:
            return self._answer_count(state, routed.emotion)
        if routed.question_type in {QuestionType.BASIC_PRESENCE, QuestionType.COMPOUND_PRESENCE}:
            return self._answer_presence(state, routed.emotion, routed.negated, routed.everyone, routed.question_type.value)
        if routed.question_type == QuestionType.LIST:
            return self._answer_list(state)
        if routed.question_type == QuestionType.COMPONENT_LIST:
            return self._answer_components(state)
        if routed.question_type == QuestionType.COMPOUND_CLASS:
            return self._answer_compound_class(state)
        if routed.question_type == QuestionType.MAJORITY:
            return self._answer_majority(state)
        if routed.question_type == QuestionType.POLARITY:
            return self._answer_polarity(state)

        match = self.matcher.match(question, state.known_question_answers())
        if match.answer is not None:
            return AnswerResult(
                answer=match.answer,
                confidence=match.score,
                source=f"known_question_{match.backend}",
                question_type=QuestionType.GENERAL.value,
                evidence={"matched_question": match.question},
            )
        return AnswerResult(
            answer="I cannot answer this from the structured emotion state.",
            confidence=0.0,
            source="abstain",
            question_type=QuestionType.GENERAL.value,
            evidence={"context": state.to_context(include_absences=False)},
        )

    def _answer_count(self, state: EmotionState, emotion: str | None) -> AnswerResult:
        if emotion is None:
            return AnswerResult(str(state.face_count), 1.0, "state_count", QuestionType.COUNT.value)
        count = state.count_compound(emotion) if emotion in COMPOUND_EMOTIONS else state.count_basic(emotion)
        return AnswerResult(
            answer=str(count),
            confidence=1.0,
            source="state_count",
            question_type=QuestionType.COUNT.value,
            evidence={"emotion": emotion, "count": count},
        )

    def _answer_presence(
        self,
        state: EmotionState,
        emotion: str | None,
        negated: bool,
        everyone: bool,
        question_type: str,
    ) -> AnswerResult:
        if emotion is None:
            return AnswerResult("unknown", 0.0, "router_missing_emotion", question_type)
        if state.face_count == 0:
            return AnswerResult("no face detected", 0.0, "abstain_no_face", question_type)
        count = state.count_compound(emotion) if emotion in COMPOUND_EMOTIONS else state.count_basic(emotion)
        if everyone:
            present = state.face_count > 0 and count == state.face_count
        else:
            present = count > 0
        if negated:
            present = not present
        confidence = self._aggregate_confidence(state, emotion)
        if count > 0 and confidence < self.low_confidence_threshold:
            return AnswerResult(
                f"uncertain {display_emotion(emotion)}",
                confidence,
                "abstain_low_confidence",
                question_type,
                evidence={"emotion": emotion, "count": count, "face_count": state.face_count, "threshold": self.low_confidence_threshold},
            )
        return AnswerResult(
            "yes" if present else "no",
            confidence,
            "state_presence",
            question_type,
            evidence={"emotion": emotion, "count": count, "face_count": state.face_count, "negated": negated},
        )

    def _answer_list(self, state: EmotionState) -> AnswerResult:
        emotions = state.present_basic() + state.present_compounds()
        answer = ", ".join(display_emotion(emotion) for emotion in emotions) if emotions else "none"
        return AnswerResult(answer, 1.0 if emotions else 0.5, "state_list", QuestionType.LIST.value)

    def _answer_components(self, state: EmotionState) -> AnswerResult:
        from .taxonomy import components_for

        compound = self._majority_compound_label(state)
        components = components_for(compound) if compound else tuple(state.present_basic())
        answer = ", ".join(display_emotion(component) for component in components) if components else "none"
        return AnswerResult(answer, 1.0 if components else 0.0, "state_components", QuestionType.COMPONENT_LIST.value)

    def _answer_compound_class(self, state: EmotionState) -> AnswerResult:
        compound = self._majority_compound_label(state)
        if compound is None:
            return AnswerResult("unknown", 0.0, "state_compound", QuestionType.COMPOUND_CLASS.value)
        confidence = self._aggregate_confidence(state, compound)
        if confidence < self.low_confidence_threshold:
            return AnswerResult(
                "uncertain compound emotion",
                confidence,
                "abstain_low_confidence",
                QuestionType.COMPOUND_CLASS.value,
                evidence={"compound": compound, "threshold": self.low_confidence_threshold},
            )
        return AnswerResult(display_emotion(compound), confidence, "state_compound", QuestionType.COMPOUND_CLASS.value)

    def _answer_majority(self, state: EmotionState) -> AnswerResult:
        labels = [face.compound_emotion or face.basic_emotion for face in state.faces]
        labels = [label for label in labels if label]
        if not labels:
            return AnswerResult("unknown", 0.0, "state_majority", QuestionType.MAJORITY.value)
        label, count = Counter(labels).most_common(1)[0]
        return AnswerResult(
            display_emotion(label),
            count / max(state.face_count, 1),
            "state_majority",
            QuestionType.MAJORITY.value,
            evidence={"label": label, "count": count},
        )

    def _answer_polarity(self, state: EmotionState) -> AnswerResult:
        present = set(state.present_basic() + state.present_compounds())
        positive = sorted(present & POSITIVE_EMOTIONS)
        negative = sorted(present & NEGATIVE_EMOTIONS)
        if positive and not negative:
            answer = "positive"
        elif negative and not positive:
            answer = "negative"
        elif positive and negative:
            answer = "mixed"
        else:
            answer = "neutral or unknown"
        return AnswerResult(
            answer,
            1.0 if present else 0.3,
            "state_polarity",
            QuestionType.POLARITY.value,
            evidence={"positive": positive, "negative": negative},
        )

    def _aggregate_confidence(self, state: EmotionState, emotion: str) -> float:
        scores = []
        for face in state.faces:
            if emotion in BASIC_EMOTIONS and face.basic_emotion == emotion:
                scores.append(face.basic_confidence)
            if emotion in COMPOUND_EMOTIONS and face.compound_emotion == emotion:
                scores.append(face.compound_confidence)
        return max(scores) if scores else 1.0

    def _majority_compound_label(self, state: EmotionState) -> str | None:
        labels = [face.compound_emotion for face in state.faces if face.compound_emotion]
        if not labels:
            return None
        return Counter(labels).most_common(1)[0][0]
