"""Feature engineering for lightweight CPU compound-emotion models."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from .taxonomy import BASIC_EMOTIONS

LANDMARK_PAIRS = {
    "mouth_width": (61, 291),
    "mouth_open": (13, 14),
    "left_eye_open": (159, 145),
    "right_eye_open": (386, 374),
    "brow_gap_left": (65, 159),
    "brow_gap_right": (295, 386),
}


def normalize_landmarks(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if arr.shape[1] == 2:
        zeros = np.zeros((arr.shape[0], 1), dtype=np.float32)
        arr = np.concatenate([arr, zeros], axis=1)
    center = arr.mean(axis=0, keepdims=True)
    arr = arr - center
    scale = np.linalg.norm(arr[:, :2], axis=1).max()
    if scale > 1e-6:
        arr = arr / scale
    return arr.astype(np.float32)


def landmark_geometry_features(landmarks: Sequence[Sequence[float]]) -> dict[str, float]:
    arr = normalize_landmarks(landmarks)
    if len(arr) < 468:
        return {name: 0.0 for name in LANDMARK_PAIRS}
    features: dict[str, float] = {}
    for name, (left, right) in LANDMARK_PAIRS.items():
        features[name] = float(math.dist(arr[left][:2], arr[right][:2]))
    features["mouth_open_ratio"] = features["mouth_open"] / max(features["mouth_width"], 1e-6)
    eye_avg = (features["left_eye_open"] + features["right_eye_open"]) / 2.0
    features["eye_to_mouth_open_ratio"] = eye_avg / max(features["mouth_open"], 1e-6)
    return features


def face_feature_vector(
    basic_scores: Mapping[str, float] | None = None,
    blendshapes: Mapping[str, float] | None = None,
    action_units: Mapping[str, float] | None = None,
    landmarks: Sequence[Sequence[float]] | None = None,
) -> dict[str, float]:
    features: dict[str, float] = {}
    for emotion in BASIC_EMOTIONS:
        features[f"basic_{emotion}"] = float((basic_scores or {}).get(emotion, 0.0))
    for name, score in sorted((blendshapes or {}).items()):
        features[f"blendshape_{name}"] = float(score)
    for name, score in sorted((action_units or {}).items()):
        features[f"au_{name.upper()}"] = float(score)
    if landmarks:
        features.update({f"geom_{key}": value for key, value in landmark_geometry_features(landmarks).items()})
    return features
