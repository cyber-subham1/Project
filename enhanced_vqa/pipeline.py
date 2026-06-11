"""End-to-end enhanced emotion VQA pipeline."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from .answering import AnswerResult, EmotionQuestionAnswerer
from .detectors import Captioner, FaceAnalyzer, NullCaptioner, OpenCVFaceAnalyzer
from .question_pair_classifier import QuestionPairSimilarityModel
from .schemas import EmotionState
from .similarity import KnownQuestionMatcher


class EnhancedEmotionVQAPipeline:
    def __init__(
        self,
        captioner: Captioner | None = None,
        face_analyzer: FaceAnalyzer | None = None,
        answerer: EmotionQuestionAnswerer | None = None,
        qa_backend=None,
        quora_pair_model=None,
        quora_pair_model_path: str | Path | None = None,
        quora_pair_threshold: float = 0.5,
    ) -> None:
        self.captioner = captioner or NullCaptioner()
        self.face_analyzer = face_analyzer or OpenCVFaceAnalyzer()
        pair_model = quora_pair_model
        if pair_model is None and quora_pair_model_path is not None:
            pair_model = QuestionPairSimilarityModel.load(quora_pair_model_path)
        if answerer is None and pair_model is not None:
            matcher = KnownQuestionMatcher(threshold=quora_pair_threshold, pair_model=pair_model)
            answerer = EmotionQuestionAnswerer(matcher=matcher)
        self.answerer = answerer or EmotionQuestionAnswerer()
        self.qa_backend = qa_backend

    def build_state(self, image_path: str) -> EmotionState:
        faces = self.face_analyzer.analyze(image_path)
        caption = self.captioner.caption(image_path)
        return EmotionState(image_path=image_path, general_caption=caption, faces=faces)

    def answer(self, question: str, image_path: str | None = None, state: EmotionState | None = None) -> AnswerResult:
        if state is None:
            if image_path is None:
                raise ValueError("Either image_path or state must be provided.")
            state = self.build_state(image_path)
        result = self.answerer.answer(question, state)
        if result.source != "abstain" or self.qa_backend is None:
            return result
        return self._answer_with_qa_backend(question, state)

    def _answer_with_qa_backend(self, question: str, state: EmotionState) -> AnswerResult:
        context = state.to_context()
        image_path = state.image_path
        try:
            if hasattr(self.qa_backend, "answer"):
                payload = self.qa_backend.answer(question=question, context=context, image_path=image_path)
            else:
                payload = self.qa_backend(question=question, context=context, image_path=image_path)
        except TypeError:
            try:
                payload = self.qa_backend(question=question, context=context)
            except TypeError:
                payload = self.qa_backend({"question": question, "context": context})
        if isinstance(payload, dict):
            answer = str(payload.get("answer", ""))
            score = float(payload.get("score", 0.0))
        else:
            answer = str(payload)
            score = 0.5
        return AnswerResult(answer, score, "qa_backend", "general", {"context": context})

    def run(self, image_path: str, question: str) -> dict[str, object]:
        state = self.build_state(image_path)
        answer = self.answer(question, state=state)
        return {"state": state.to_dict(), "answer": asdict(answer), "context": state.to_context()}
