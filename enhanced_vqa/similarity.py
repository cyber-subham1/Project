"""Known-question fallback with SBERT when available and TF-IDF otherwise."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Mapping


@dataclass(frozen=True)
class SimilarityMatch:
    question: str | None
    answer: str | None
    score: float
    backend: str


class KnownQuestionMatcher:
    def __init__(self, threshold: float = 0.55, prefer_sbert: bool = True, pair_model=None) -> None:
        self.threshold = threshold
        self.prefer_sbert = prefer_sbert
        self.pair_model = pair_model
        self._sbert_model = None

    def match(self, question: str, known_qas: Mapping[str, str]) -> SimilarityMatch:
        if not known_qas:
            return SimilarityMatch(None, None, 0.0, "none")
        normalized = question.lower().strip()
        exact = {key.lower().strip(): key for key in known_qas}
        if normalized in exact:
            key = exact[normalized]
            return SimilarityMatch(key, known_qas[key], 1.0, "exact")
        if self.pair_model is not None:
            match = self._match_pair_model(question, known_qas)
            if match.answer is not None:
                return match
        if self.prefer_sbert:
            match = self._match_sbert(question, known_qas)
            if match is not None:
                return match
        return self._match_tfidf(question, known_qas)

    def _match_pair_model(self, question: str, known_qas: Mapping[str, str]) -> SimilarityMatch:
        known = list(known_qas)
        scores = self.pair_model.predict_scores(question, known)
        best_index = max(range(len(known)), key=lambda idx: scores[idx])
        score = float(scores[best_index])
        key = known[best_index]
        answer = known_qas[key] if score >= self.threshold else None
        return SimilarityMatch(key if answer is not None else None, answer, score, "quora_pair_model")

    def _match_sbert(self, question: str, known_qas: Mapping[str, str]) -> SimilarityMatch | None:
        try:
            from sentence_transformers import SentenceTransformer
            from sklearn.metrics.pairwise import cosine_similarity
        except Exception:
            return None
        if self._sbert_model is None:
            self._sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
        known = list(known_qas)
        query_embedding = self._sbert_model.encode([question])
        known_embeddings = self._sbert_model.encode(known)
        similarities = cosine_similarity(query_embedding, known_embeddings)[0]
        best_index = int(similarities.argmax())
        score = float(similarities[best_index])
        key = known[best_index]
        answer = known_qas[key] if score >= self.threshold else None
        return SimilarityMatch(key if answer is not None else None, answer, score, "sbert")

    def _match_tfidf(self, question: str, known_qas: Mapping[str, str]) -> SimilarityMatch:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
        except Exception:
            return self._match_token_overlap(question, known_qas)
        known = list(known_qas)
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        matrix = vectorizer.fit_transform([question] + known)
        similarities = cosine_similarity(matrix[0:1], matrix[1:])[0]
        best_index = int(similarities.argmax())
        score = float(similarities[best_index])
        key = known[best_index]
        answer = known_qas[key] if score >= self.threshold else None
        return SimilarityMatch(key if answer is not None else None, answer, score, "tfidf")

    def _match_token_overlap(self, question: str, known_qas: Mapping[str, str]) -> SimilarityMatch:
        q_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
        best_key = None
        best_score = 0.0
        for key in known_qas:
            k_tokens = set(re.findall(r"[a-z0-9]+", key.lower()))
            denom = math.sqrt(max(len(q_tokens), 1) * max(len(k_tokens), 1))
            score = len(q_tokens & k_tokens) / denom
            if score > best_score:
                best_key = key
                best_score = score
        answer = known_qas[best_key] if best_key and best_score >= self.threshold else None
        return SimilarityMatch(best_key if answer is not None else None, answer, best_score, "token_overlap")
