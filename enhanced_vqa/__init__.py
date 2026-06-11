"""CPU-friendly enhanced compound-emotion VQA pipeline."""

from .answering import AnswerResult, EmotionQuestionAnswerer
from .captioning import HuggingFaceBertQABackend, HuggingFaceBLIPCaptioner, HuggingFaceBLIPVQABackend
from .pipeline import EnhancedEmotionVQAPipeline
from .perception import DeepFaceEmotionAnalyzer, MediaPipeFaceLandmarkerAnalyzer, RichEmotionAnalyzer
from .question_pair_classifier import QuestionPairSimilarityModel
from .schemas import EmotionState, FaceObservation
from .similarity import KnownQuestionMatcher

__all__ = [
    "AnswerResult",
    "EmotionQuestionAnswerer",
    "EmotionState",
    "EnhancedEmotionVQAPipeline",
    "FaceObservation",
    "HuggingFaceBertQABackend",
    "HuggingFaceBLIPCaptioner",
    "HuggingFaceBLIPVQABackend",
    "DeepFaceEmotionAnalyzer",
    "MediaPipeFaceLandmarkerAnalyzer",
    "KnownQuestionMatcher",
    "QuestionPairSimilarityModel",
    "RichEmotionAnalyzer",
]
