"""CPU feature extraction for face/emotion experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_images(root: str | Path) -> Iterable[Path]:
    root = Path(root)
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def extract_cpu_image_features(image_path: str | Path, image_size: int = 96) -> dict[str, float]:
    """Extract cheap numeric features from the largest detected face crop.

    These features are intentionally CPU-only and dependency-light. They are not a
    replacement for real landmarks/AUs, but they give us a fast baseline and a
    common CSV format that can later be extended with MediaPipe/py-feat columns.
    """

    try:
        import cv2
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("OpenCV is required for CPU image feature extraction.") from exc

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    crop, bbox, detected = _largest_face_crop(cv2, gray, image)
    crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    crop_gray = cv2.resize(crop_gray, (image_size, image_size), interpolation=cv2.INTER_AREA)
    crop_color = cv2.resize(crop, (image_size, image_size), interpolation=cv2.INTER_AREA)

    features: dict[str, float] = {
        "image_width": float(width),
        "image_height": float(height),
        "face_detected": float(detected),
    }
    if bbox is not None:
        x, y, w, h = bbox
        features.update(
            {
                "bbox_x": x / max(width, 1),
                "bbox_y": y / max(height, 1),
                "bbox_w": w / max(width, 1),
                "bbox_h": h / max(height, 1),
                "bbox_area": (w * h) / max(width * height, 1),
            }
        )
    else:
        features.update({"bbox_x": 0.0, "bbox_y": 0.0, "bbox_w": 1.0, "bbox_h": 1.0, "bbox_area": 1.0})

    normalized = crop_gray.astype(np.float32) / 255.0
    features.update(_summary_features("gray", normalized))
    features.update(_histogram_features("gray_hist", normalized, bins=16, value_range=(0.0, 1.0)))
    features.update(_grid_features(normalized, grid=4))
    features.update(_symmetry_features(normalized))
    features.update(_gradient_features(cv2, crop_gray))
    features.update(_edge_features(cv2, crop_gray))
    features.update(_color_histogram_features(cv2, crop_color))
    features.update(_lbp_features(crop_gray))
    return features


def _largest_face_crop(cv2, gray, image):
    cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    detector = cv2.CascadeClassifier(cascade_path)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
    if len(faces) == 0:
        return image, None, False
    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    pad_x = int(w * 0.08)
    pad_y = int(h * 0.08)
    x0 = max(x - pad_x, 0)
    y0 = max(y - pad_y, 0)
    x1 = min(x + w + pad_x, image.shape[1])
    y1 = min(y + h + pad_y, image.shape[0])
    return image[y0:y1, x0:x1], (float(x), float(y), float(w), float(h)), True


def _summary_features(prefix: str, arr: np.ndarray) -> dict[str, float]:
    return {
        f"{prefix}_mean": float(arr.mean()),
        f"{prefix}_std": float(arr.std()),
        f"{prefix}_min": float(arr.min()),
        f"{prefix}_max": float(arr.max()),
        f"{prefix}_p10": float(np.percentile(arr, 10)),
        f"{prefix}_p50": float(np.percentile(arr, 50)),
        f"{prefix}_p90": float(np.percentile(arr, 90)),
    }


def _histogram_features(prefix: str, arr: np.ndarray, bins: int, value_range: tuple[float, float]) -> dict[str, float]:
    hist, _ = np.histogram(arr.ravel(), bins=bins, range=value_range)
    hist = hist.astype(np.float32)
    hist = hist / max(hist.sum(), 1.0)
    return {f"{prefix}_{idx:02d}": float(value) for idx, value in enumerate(hist)}


def _grid_features(arr: np.ndarray, grid: int) -> dict[str, float]:
    features: dict[str, float] = {}
    h, w = arr.shape
    for gy in range(grid):
        for gx in range(grid):
            cell = arr[gy * h // grid : (gy + 1) * h // grid, gx * w // grid : (gx + 1) * w // grid]
            features[f"grid_{gy}_{gx}_mean"] = float(cell.mean())
            features[f"grid_{gy}_{gx}_std"] = float(cell.std())
    return features


def _symmetry_features(arr: np.ndarray) -> dict[str, float]:
    flipped = np.fliplr(arr)
    top = arr[: arr.shape[0] // 2]
    bottom = np.flipud(arr[arr.shape[0] - top.shape[0] :])
    return {
        "horizontal_symmetry_mae": float(np.mean(np.abs(arr - flipped))),
        "vertical_symmetry_mae": float(np.mean(np.abs(top - bottom))),
    }


def _gradient_features(cv2, gray: np.ndarray) -> dict[str, float]:
    gray_f = gray.astype(np.float32) / 255.0
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx * gx + gy * gy)
    angle = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi)
    features = _summary_features("grad_mag", magnitude)
    features.update(_histogram_features("grad_angle_hist", angle, bins=8, value_range=(0.0, 1.0)))
    return features


def _edge_features(cv2, gray: np.ndarray) -> dict[str, float]:
    edges = cv2.Canny(gray, 80, 160)
    return {"edge_density": float((edges > 0).mean())}


def _color_histogram_features(cv2, image: np.ndarray) -> dict[str, float]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    features: dict[str, float] = {}
    for idx, name in enumerate(("h", "s", "v")):
        channel = hsv[:, :, idx].astype(np.float32)
        max_value = 180.0 if name == "h" else 255.0
        features.update(_histogram_features(f"hsv_{name}_hist", channel / max_value, bins=8, value_range=(0.0, 1.0)))
    return features


def _lbp_features(gray: np.ndarray) -> dict[str, float]:
    center = gray[1:-1, 1:-1]
    code = np.zeros_like(center, dtype=np.uint8)
    neighbors = [
        gray[:-2, :-2],
        gray[:-2, 1:-1],
        gray[:-2, 2:],
        gray[1:-1, 2:],
        gray[2:, 2:],
        gray[2:, 1:-1],
        gray[2:, :-2],
        gray[1:-1, :-2],
    ]
    for bit, neighbor in enumerate(neighbors):
        code |= ((neighbor >= center).astype(np.uint8) << bit)
    hist, _ = np.histogram(code.ravel(), bins=16, range=(0, 256))
    hist = hist.astype(np.float32) / max(hist.sum(), 1.0)
    return {f"lbp_hist_{idx:02d}": float(value) for idx, value in enumerate(hist)}
