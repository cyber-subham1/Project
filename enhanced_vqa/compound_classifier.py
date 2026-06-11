"""Train and serve lightweight CPU compound-emotion classifiers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import pickle
from typing import Iterable

import numpy as np

from .taxonomy import BASIC_EMOTIONS, COMPOUND_EMOTIONS, COMPOUND_COMPONENTS, compound_from_components


@dataclass
class CompoundPrediction:
    label: str
    confidence: float
    scores: dict[str, float]


class RuleBasedCompoundClassifier:
    """No-training fallback that maps top two basic emotions to a compound."""

    def predict_from_basic_scores(self, basic_scores: dict[str, float]) -> CompoundPrediction:
        ranked = [label for label, _ in sorted(basic_scores.items(), key=lambda item: item[1], reverse=True)]
        for i, first in enumerate(ranked):
            for second in ranked[i + 1 :]:
                label = compound_from_components(first, second)
                if label:
                    confidence = min(float(basic_scores[first]), float(basic_scores[second]))
                    return CompoundPrediction(label, confidence, {label: confidence})
        return CompoundPrediction("unknown", 0.0, {})


class SklearnCompoundClassifier:
    def __init__(self, model=None, feature_names: list[str] | None = None, labels: list[str] | None = None) -> None:
        self.model = model
        self.feature_names = feature_names or []
        self.labels = labels or list(COMPOUND_EMOTIONS)

    def fit(self, rows: Iterable[dict[str, float]], labels: Iterable[str], model_type: str = "logreg") -> "SklearnCompoundClassifier":
        from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import LinearSVC

        rows = list(rows)
        labels = list(labels)
        self.feature_names = sorted({key for row in rows for key in row})
        x = self._matrix(rows)
        y = np.asarray(labels)
        if model_type == "random_forest":
            model = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)
        elif model_type == "linear_svm":
            model = make_pipeline(StandardScaler(with_mean=False), LinearSVC(class_weight="balanced", random_state=42))
        elif model_type == "hist_gbdt":
            model = HistGradientBoostingClassifier(random_state=42)
        else:
            model = make_pipeline(
                StandardScaler(with_mean=False),
                LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
            )
        model.fit(x, y)
        self.model = model
        self.labels = sorted(set(labels))
        return self

    def predict_one(self, row: dict[str, float]) -> CompoundPrediction:
        if self.model is None:
            raise RuntimeError("Classifier is not fitted or loaded.")
        x = self._matrix([row])
        label = str(self.model.predict(x)[0])
        scores = {label: 1.0}
        confidence = 1.0
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(x)[0]
            classes = list(self.model.classes_)
            scores = {str(cls): float(prob) for cls, prob in zip(classes, probs)}
            confidence = float(max(probs))
        elif hasattr(self.model, "decision_function"):
            raw = np.asarray(self.model.decision_function(x)).reshape(-1)
            if raw.size:
                shifted = raw - raw.max()
                exp = np.exp(shifted)
                probs = exp / max(exp.sum(), 1e-12)
                classes = getattr(self.model, "classes_", self.labels)
                scores = {str(cls): float(prob) for cls, prob in zip(classes, probs)}
                confidence = float(max(probs))
        return CompoundPrediction(label, confidence, scores)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(
                {
                    "class_name": "SklearnCompoundClassifier",
                    "model": self.model,
                    "feature_names": self.feature_names,
                    "labels": self.labels,
                },
                handle,
            )
        meta = {"feature_names": self.feature_names, "labels": self.labels}
        path.with_suffix(path.suffix + ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SklearnCompoundClassifier":
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        return cls(payload["model"], payload["feature_names"], payload.get("labels"))

    def _matrix(self, rows: list[dict[str, float]]) -> np.ndarray:
        return np.asarray([[float(row.get(name, 0.0)) for name in self.feature_names] for row in rows], dtype=np.float32)


class HierarchicalCompoundClassifier:
    """Predict basic components first, then map the top pair to a compound label."""

    def __init__(self, model=None, feature_names: list[str] | None = None, components: list[str] | None = None) -> None:
        self.model = model
        self.feature_names = feature_names or []
        self.components = components or [emotion for emotion in BASIC_EMOTIONS if emotion != "neutral"]

    def fit(self, rows: Iterable[dict[str, float]], labels: Iterable[str]) -> "HierarchicalCompoundClassifier":
        from sklearn.linear_model import LogisticRegression
        from sklearn.multioutput import MultiOutputClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        rows = list(rows)
        labels = list(labels)
        self.feature_names = sorted({key for row in rows for key in row})
        x = self._matrix(rows)
        y = np.asarray([[1 if component in COMPOUND_COMPONENTS[label] else 0 for component in self.components] for label in labels])
        base = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
        self.model = make_pipeline(StandardScaler(with_mean=False), MultiOutputClassifier(base))
        self.model.fit(x, y)
        return self

    def predict_one(self, row: dict[str, float]) -> CompoundPrediction:
        if self.model is None:
            raise RuntimeError("Classifier is not fitted or loaded.")
        x = self._matrix([row])
        component_scores = self._component_scores(x)
        scores: dict[str, float] = {}
        for compound, components in COMPOUND_COMPONENTS.items():
            first, second = components
            positive = component_scores[first] * component_scores[second]
            negatives = [1.0 - component_scores[item] for item in self.components if item not in components]
            negative_score = float(np.prod(negatives)) if negatives else 1.0
            scores[compound] = float(positive * max(negative_score, 1e-6))
        label = max(scores, key=scores.get)
        total = sum(scores.values())
        if total > 0:
            scores = {key: value / total for key, value in scores.items()}
        return CompoundPrediction(label, float(scores[label]), scores)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(
                {
                    "class_name": "HierarchicalCompoundClassifier",
                    "model": self.model,
                    "feature_names": self.feature_names,
                    "components": self.components,
                },
                handle,
            )
        meta = {"feature_names": self.feature_names, "components": self.components}
        path.with_suffix(path.suffix + ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "HierarchicalCompoundClassifier":
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        return cls(payload["model"], payload["feature_names"], payload.get("components"))

    def _matrix(self, rows: list[dict[str, float]]) -> np.ndarray:
        return np.asarray([[float(row.get(name, 0.0)) for name in self.feature_names] for row in rows], dtype=np.float32)

    def _component_scores(self, x) -> dict[str, float]:
        multi = self.model[-1] if hasattr(self.model, "__getitem__") else self.model
        if hasattr(multi, "predict_proba"):
            probs = multi.predict_proba(x)
            return {
                component: float(prob[0][1]) if prob.shape[1] > 1 else float(prob[0][0])
                for component, prob in zip(self.components, probs)
            }
        prediction = np.asarray(self.model.predict(x)).reshape(-1)
        return {component: float(value) for component, value in zip(self.components, prediction)}


def load_compound_classifier(path: str | Path):
    with Path(path).open("rb") as handle:
        payload = pickle.load(handle)
    class_name = payload.get("class_name", "SklearnCompoundClassifier")
    if class_name == "HierarchicalCompoundClassifier":
        return HierarchicalCompoundClassifier(payload["model"], payload["feature_names"], payload.get("components"))
    return SklearnCompoundClassifier(payload["model"], payload["feature_names"], payload.get("labels"))
