"""CPU question-pair similarity model trained from Quora Question Pairs."""

from __future__ import annotations

from pathlib import Path
import json
import pickle
import re


def _sigmoid(score: float) -> float:
    return float(1.0 / (1.0 + pow(2.718281828, -score)))


class QuestionPairSimilarityModel:
    """TF-IDF pair classifier for paraphrase/similar-question fallback."""

    def __init__(
        self,
        vectorizer=None,
        classifier=None,
        *,
        word_vectorizer=None,
        char_vectorizer=None,
        variant: str = "tfidf_logreg_baseline",
        decision_threshold: float = 0.5,
    ) -> None:
        self.vectorizer = vectorizer
        self.classifier = classifier
        self.word_vectorizer = word_vectorizer
        self.char_vectorizer = char_vectorizer
        self.variant = variant
        self.decision_threshold = decision_threshold

    def fit(
        self,
        question1: list[str],
        question2: list[str],
        labels: list[int],
        *,
        variant: str | None = None,
    ) -> "QuestionPairSimilarityModel":
        self.variant = variant or self.variant
        if self.variant == "word_char_symmetric_linearsvc":
            return self._fit_word_char_symmetric_linearsvc(question1, question2, labels)
        return self._fit_baseline_logreg(question1, question2, labels)

    def _fit_baseline_logreg(
        self,
        question1: list[str],
        question2: list[str],
        labels: list[int],
    ) -> "QuestionPairSimilarityModel":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        self.vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1, max_features=80000)
        self.vectorizer.fit(list(question1) + list(question2))
        x = self._features(question1, question2)
        self.classifier = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.classifier.fit(x, labels)
        self.decision_threshold = 0.5
        return self

    def _fit_word_char_symmetric_linearsvc(
        self,
        question1: list[str],
        question2: list[str],
        labels: list[int],
    ) -> "QuestionPairSimilarityModel":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.svm import LinearSVC

        corpus = list(question1) + list(question2)
        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_features=160000,
            sublinear_tf=True,
        )
        self.char_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            max_features=120000,
            sublinear_tf=True,
        )
        self.word_vectorizer.fit(corpus)
        self.char_vectorizer.fit(corpus)
        x = self._features(question1, question2)
        self.classifier = LinearSVC(C=0.5, dual="auto", max_iter=3000)
        self.classifier.fit(x, labels)
        self.decision_threshold = 0.0
        return self

    def predict_scores(self, question: str, candidates: list[str]) -> list[float]:
        if self.vectorizer is None or self.classifier is None:
            if self.word_vectorizer is None or self.char_vectorizer is None or self.classifier is None:
                raise RuntimeError("QuestionPairSimilarityModel is not fitted or loaded.")
        if not candidates:
            return []
        q1 = [question] * len(candidates)
        return self.predict_scores_for_pairs(q1, candidates)

    def predict_labels_for_pairs(self, question1: list[str], question2: list[str]) -> list[int]:
        scores = self.predict_raw_scores_for_pairs(question1, question2)
        return [int(score >= self.decision_threshold) for score in scores]

    def predict_raw_scores_for_pairs(self, question1: list[str], question2: list[str]) -> list[float]:
        if not self._is_ready():
            raise RuntimeError("QuestionPairSimilarityModel is not fitted or loaded.")
        if not question1:
            return []
        x = self._features(question1, question2)
        if hasattr(self.classifier, "predict_proba"):
            return [float(score) for score in self.classifier.predict_proba(x)[:, 1]]
        return [float(score) for score in self.classifier.decision_function(x)]

    def predict_scores_for_pairs(self, question1: list[str], question2: list[str]) -> list[float]:
        if not self._is_ready():
            raise RuntimeError("QuestionPairSimilarityModel is not fitted or loaded.")
        if not question1:
            return []
        raw_scores = self.predict_raw_scores_for_pairs(question1, question2)
        if hasattr(self.classifier, "predict_proba"):
            return raw_scores
        return [_sigmoid(score - self.decision_threshold) for score in raw_scores]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vectorizer": self.vectorizer,
            "classifier": self.classifier,
            "word_vectorizer": self.word_vectorizer,
            "char_vectorizer": self.char_vectorizer,
            "variant": self.variant,
            "decision_threshold": self.decision_threshold,
        }
        with path.open("wb") as handle:
            pickle.dump(payload, handle)
        path.with_suffix(path.suffix + ".json").write_text(
            json.dumps(
                {
                    "backend": "quora_question_pair_classifier",
                    "variant": self.variant,
                    "decision_threshold": self.decision_threshold,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "QuestionPairSimilarityModel":
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        return cls(
            payload.get("vectorizer"),
            payload["classifier"],
            word_vectorizer=payload.get("word_vectorizer"),
            char_vectorizer=payload.get("char_vectorizer"),
            variant=payload.get("variant", "tfidf_logreg_baseline"),
            decision_threshold=payload.get("decision_threshold", 0.5),
        )

    def _features(self, question1: list[str], question2: list[str]):
        from scipy.sparse import hstack

        if self.variant == "word_char_symmetric_linearsvc":
            return hstack(
                [
                    *self._symmetric_tfidf_features(self.word_vectorizer, question1, question2),
                    *self._symmetric_tfidf_features(self.char_vectorizer, question1, question2),
                    self._dense_features(question1, question2),
                ],
                format="csr",
            )
        q1 = self.vectorizer.transform(question1)
        q2 = self.vectorizer.transform(question2)
        return hstack([q1, q2, abs(q1 - q2), q1.multiply(q2)], format="csr")

    def _is_ready(self) -> bool:
        if self.classifier is None:
            return False
        if self.variant == "word_char_symmetric_linearsvc":
            return self.word_vectorizer is not None and self.char_vectorizer is not None
        return self.vectorizer is not None

    @staticmethod
    def _symmetric_tfidf_features(vectorizer, question1: list[str], question2: list[str]):
        q1 = vectorizer.transform(question1)
        q2 = vectorizer.transform(question2)
        return [abs(q1 - q2), q1.multiply(q2)]

    @staticmethod
    def _dense_features(question1: list[str], question2: list[str]):
        from scipy.sparse import csr_matrix

        rows = []
        for first, second in zip(question1, question2):
            first_norm = first.strip().lower()
            second_norm = second.strip().lower()
            first_words = re.findall(r"[a-z0-9]+", first_norm)
            second_words = re.findall(r"[a-z0-9]+", second_norm)
            first_set = set(first_words)
            second_set = set(second_words)
            intersection = len(first_set & second_set)
            union = len(first_set | second_set) or 1
            first_chars = len(first_norm)
            second_chars = len(second_norm)
            first_word_count = len(first_words)
            second_word_count = len(second_words)
            rows.append(
                [
                    first_chars / 200,
                    second_chars / 200,
                    abs(first_chars - second_chars) / 200,
                    min(first_chars, second_chars) / max(first_chars, second_chars, 1),
                    first_word_count / 40,
                    second_word_count / 40,
                    abs(first_word_count - second_word_count) / 40,
                    min(first_word_count, second_word_count) / max(first_word_count, second_word_count, 1),
                    intersection / 20,
                    intersection / union,
                    intersection / max(len(first_set), 1),
                    intersection / max(len(second_set), 1),
                    float(first_norm == second_norm),
                ]
            )
        return csr_matrix(rows, dtype="float32")
