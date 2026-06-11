"""Rule-based router for emotion VQA question types."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re

from .taxonomy import COMPOUND_EMOTIONS, EMOTION_ALIASES, normalize_emotion


class QuestionType(str, Enum):
    BASIC_PRESENCE = "basic_presence"
    COMPOUND_PRESENCE = "compound_presence"
    COUNT = "count"
    LIST = "list"
    COMPONENT_LIST = "component_list"
    COMPOUND_CLASS = "compound_class"
    POLARITY = "polarity"
    MAJORITY = "majority"
    GENERAL = "general"


@dataclass(frozen=True)
class RoutedQuestion:
    question: str
    question_type: QuestionType
    emotion: str | None = None
    negated: bool = False
    everyone: bool = False


class QuestionRouter:
    """Small deterministic router, intentionally transparent for paper use."""

    def route(self, question: str) -> RoutedQuestion:
        q = re.sub(r"[^a-z0-9_\-\s]", " ", question.lower())
        q = " ".join(q.strip().split())
        emotion = self._find_emotion(q)
        negated = bool(re.search(r"\b(no one|nobody|not|isn't|aren't|without)\b", q))
        everyone = bool(re.search(r"\b(everyone|everybody|all people|all persons)\b", q))

        if re.search(r"\b(how many|number of|count)\b", q):
            return RoutedQuestion(question, QuestionType.COUNT, emotion, negated, everyone)
        if re.search(r"\b(positive|negative|polarity|sentiment)\b", q):
            return RoutedQuestion(question, QuestionType.POLARITY, emotion, negated, everyone)
        if re.search(r"\b(which|what|list)\b", q) and re.search(r"\b(components?|basic emotions?)\b", q):
            return RoutedQuestion(question, QuestionType.COMPONENT_LIST, emotion, negated, everyone)
        if re.search(r"\b(what|which)\b", q) and re.search(r"\bcompound emotions?\b", q):
            return RoutedQuestion(question, QuestionType.COMPOUND_CLASS, emotion, negated, everyone)
        if re.search(r"\b(what|which|list|tell me)\b", q) and re.search(r"\b(emotions?|expressions?|feelings?|moods?)\b", q):
            if re.search(r"\b(most|majority|dominant|main)\b", q):
                return RoutedQuestion(question, QuestionType.MAJORITY, emotion, negated, everyone)
            return RoutedQuestion(question, QuestionType.LIST, emotion, negated, everyone)
        if emotion:
            qtype = QuestionType.COMPOUND_PRESENCE if emotion in COMPOUND_EMOTIONS else QuestionType.BASIC_PRESENCE
            return RoutedQuestion(question, qtype, emotion, negated, everyone)
        return RoutedQuestion(question, QuestionType.GENERAL, None, negated, everyone)

    def _find_emotion(self, question: str) -> str | None:
        candidates = sorted(EMOTION_ALIASES, key=len, reverse=True)
        normalized_question = re.sub(r"[^a-z0-9_\-\s]", " ", question.lower())
        padded = f" {normalized_question.replace('-', ' ').replace('_', ' ')} "
        for candidate in candidates:
            normalized_candidate = candidate.replace("-", " ").replace("_", " ")
            if f" {normalized_candidate} " in padded:
                return normalize_emotion(candidate)
        return None
