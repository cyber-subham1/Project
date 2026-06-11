#!/usr/bin/env python3
"""Local web UI for the enhanced emotion VQA pipeline.

This server intentionally uses only the Python standard-library HTTP server so
the UI can run in the current project without installing Flask/FastAPI/Gradio.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import importlib.util
import json
import mimetypes
import os
import sys
import urllib.parse
import urllib.request
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = Path(__file__).resolve().parent / "static"
UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
STATE_CACHE: dict[str, object] = {}

EXTERNAL_ROOT = Path(os.environ.get("MTECH_VQA_DATA_ROOT", "/home/tejas/Downloads/MTECH-final/mtech_vqa_finall/mtech_vqa (1)/mtech_vqa"))
DERIVED = EXTERNAL_ROOT / "derived"
RAF_ALIGNED = EXTERNAL_ROOT / "raf_db_compound/compound/Image/aligned"

ARTIFACTS = {
    "manifest": DERIVED / "rafdb_compound_manifest.csv",
    "vqa_jsonl": DERIVED / "rafdb_compound_vqa.jsonl",
    "dlp_features": DERIVED / "rafdb_compound_dlp_features.csv",
    "rich_features": DERIVED / "rafdb_compound_rich_deepface_mediapipe_features.csv",
    "dlp_hierarchical_model": DERIVED / "rafdb_compound_dlp_hierarchical_py310.pkl",
    "rich_rf_model": DERIVED / "rafdb_compound_rich_face_rf.pkl",
    "quora_model": DERIVED / "quora_similarity_word_char_svc_full.pkl",
    "mediapipe_task": EXTERNAL_ROOT / "models/mediapipe/face_landmarker.task",
    "final_report": ROOT / "reports/final_architecture_update_report.md",
}

METRICS = {
    "compound": [
        {"label": "Paper compound", "baseline": "43.20%", "ours": "43.20%", "delta": "reference"},
        {"label": "DLP hierarchical", "baseline": "43.20%", "ours": "49.49%", "delta": "+6.29 pts"},
        {"label": "Live rich RF", "baseline": "43.20%", "ours": "45.20%", "delta": "+2.00 pts"},
    ],
    "vqa": [
        {"label": "Paper model", "baseline": "74.00%", "ours": "74.00%", "delta": "reference"},
        {"label": "DLP full structured", "baseline": "74.00%", "ours": "76.23%", "delta": "+2.23 pts"},
        {"label": "DLP paper-style", "baseline": "74.00%", "ours": "81.52%", "delta": "+7.52 pts"},
        {"label": "Live rich full", "baseline": "74.00%", "ours": "73.17%", "delta": "-0.83 pts"},
    ],
    "quora": [
        {"label": "Paper RF", "baseline": "81.54%", "ours": "81.54%", "delta": "reference"},
        {"label": "Old TF-IDF Logistic", "baseline": "81.54%", "ours": "79.78%", "delta": "-1.76 pts"},
        {"label": "Old SBERT", "baseline": "81.54%", "ours": "78.33%", "delta": "-3.21 pts"},
        {"label": "New word+char LinearSVC", "baseline": "81.54%", "ours": "86.20%", "delta": "+4.66 pts"},
    ],
}

MODE_DETAILS = {
    "dlp_benchmark": {
        "label": "DLP benchmark",
        "scope": "RAF sample images",
        "metric": "49.49% compound, 76.23% full VQA",
    },
    "rich_precomputed": {
        "label": "Rich precomputed",
        "scope": "RAF sample images",
        "metric": "45.20% compound, 73.17% full VQA",
    },
    "label_truth": {
        "label": "Label state",
        "scope": "RAF sample images",
        "metric": "ground-truth state sanity path",
    },
    "rich_live": {
        "label": "Live rich",
        "scope": "uploaded or RAF image",
        "metric": "runtime DeepFace + MediaPipe + RF",
    },
    "opencv_light": {
        "label": "OpenCV light",
        "scope": "uploaded or RAF image",
        "metric": "face detection only",
    },
}

LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali",
    "te": "Telugu",
    "ta": "Tamil",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "ur": "Urdu",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ar": "Arabic",
    "zh-CN": "Chinese Simplified",
    "ja": "Japanese",
}


def configure_external_caches() -> None:
    os.environ.setdefault("HF_HOME", str(EXTERNAL_ROOT / "models/huggingface"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(EXTERNAL_ROOT / "models/huggingface"))
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(EXTERNAL_ROOT / "models/sentence_transformers"))
    os.environ.setdefault("TORCH_HOME", str(EXTERNAL_ROOT / "models/torch"))
    os.environ.setdefault("DEEPFACE_HOME", str(EXTERNAL_ROOT / "models/deepface"))


configure_external_caches()


def read_json(handler: BaseHTTPRequestHandler) -> dict:
    length = int(handler.headers.get("Content-Length", "0"))
    raw = handler.rfile.read(length)
    return json.loads(raw.decode("utf-8")) if raw else {}


def safe_json(value):
    try:
        import numpy as np
    except Exception:
        np = None
    if np is not None:
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.ndarray):
            return [safe_json(item) for item in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): safe_json(val) for key, val in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [safe_json(item) for item in value]
    return value


def write_json(handler: BaseHTTPRequestHandler, payload: dict, status: int = 200) -> None:
    body = json.dumps(safe_json(payload), indent=2).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


@lru_cache(maxsize=1)
def load_manifest() -> list[dict[str, str]]:
    path = ARTIFACTS["manifest"]
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows


@lru_cache(maxsize=1)
def sample_map() -> dict[str, dict[str, str]]:
    return {Path(row["image_path"]).name: row for row in load_manifest() if row.get("image_path")}


def sample_list(limit: int = 72) -> list[dict[str, str]]:
    rows = [row for row in load_manifest() if row.get("split") == "test"]
    by_label: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)
    selected: list[dict[str, str]] = []
    labels = sorted(by_label)
    while len(selected) < limit and labels:
        next_labels = []
        for label in labels:
            bucket = by_label[label]
            if bucket:
                row = bucket.pop(0)
                name = Path(row["image_path"]).name
                selected.append(
                    {
                        "id": name,
                        "name": name,
                        "label": row["label"],
                        "split": row["split"],
                        "image_url": f"/api/sample-image?id={name}",
                    }
                )
            if bucket:
                next_labels.append(label)
            if len(selected) >= limit:
                break
        labels = next_labels
    return selected


def artifact_status() -> dict[str, object]:
    imports = {}
    for name in ("cv2", "PIL", "sklearn", "deepface", "mediapipe", "transformers", "sentence_transformers"):
        imports[name] = importlib.util.find_spec(name) is not None
    return {
        "artifacts": {key: {"path": str(path), "exists": path.exists()} for key, path in ARTIFACTS.items()},
        "imports": imports,
        "metrics": METRICS,
        "modes": MODE_DETAILS,
        "languages": LANGUAGES,
        "google_translate_configured": GoogleTranslateService.configured(),
        "samples": sample_list(),
    }


def sample_path(sample_id: str) -> Path:
    row = sample_map().get(sample_id)
    if not row:
        raise ValueError(f"Unknown RAF sample id: {sample_id}")
    path = Path(row["image_path"])
    if not path.exists():
        raise ValueError(f"Sample image missing: {path}")
    return path


def save_upload(image_data: str, filename: str = "upload.jpg") -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(filename or "upload.jpg").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        suffix = ".jpg"
    if "," in image_data:
        image_data = image_data.split(",", 1)[1]
    raw = base64.b64decode(image_data)
    path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    path.write_bytes(raw)
    return path


def uploaded_path(image_id: str) -> Path:
    if not image_id or not all(char in "0123456789abcdef" for char in image_id):
        raise ValueError("Invalid upload id.")
    matches = list(UPLOAD_DIR.glob(f"{image_id}.*"))
    if not matches:
        raise ValueError("Uploaded image not found.")
    return matches[0]


@lru_cache(maxsize=8)
def load_feature_frame(path: str):
    import pandas as pd

    frame = pd.read_csv(path)
    frame["_sample_id"] = frame["image_path"].map(lambda value: Path(str(value)).name)
    return frame.set_index("_sample_id", drop=False)


@lru_cache(maxsize=8)
def load_compound_model(path: str):
    from enhanced_vqa.compound_classifier import load_compound_classifier

    return load_compound_classifier(path)


def load_quora_model_path(use_quora: bool) -> str | None:
    path = ARTIFACTS["quora_model"]
    return str(path) if use_quora and path.exists() else None


def make_qa_backend(name: str):
    if name == "bert":
        from enhanced_vqa.captioning import HuggingFaceBertQABackend

        return HuggingFaceBertQABackend()
    if name == "blip":
        from enhanced_vqa.captioning import HuggingFaceBLIPVQABackend

        return HuggingFaceBLIPVQABackend()
    return None


def make_captioner(enabled: bool):
    if not enabled:
        return None
    from enhanced_vqa.captioning import HuggingFaceBLIPCaptioner

    return HuggingFaceBLIPCaptioner()


class BestAvailableQABackend:
    """Try BLIP VQA first, then BERT over structured context."""

    def __init__(self) -> None:
        self._blip = None
        self._bert = None
        self.warnings: list[str] = []

    def answer(self, question: str, context: str, image_path: str | None = None) -> dict[str, object]:
        if image_path:
            try:
                if self._blip is None:
                    from enhanced_vqa.captioning import HuggingFaceBLIPVQABackend

                    self._blip = HuggingFaceBLIPVQABackend()
                result = self._blip.answer(question=question, context=context, image_path=image_path)
                if str(result.get("answer", "")).strip():
                    return result
            except Exception as exc:
                self.warnings.append(f"BLIP VQA unavailable: {exc}")
        try:
            if self._bert is None:
                from enhanced_vqa.captioning import HuggingFaceBertQABackend

                self._bert = HuggingFaceBertQABackend()
            result = self._bert.answer(question=question, context=context, image_path=image_path)
            if str(result.get("answer", "")).strip():
                return result
        except Exception as exc:
            self.warnings.append(f"BERT QA unavailable: {exc}")
        return {"answer": "I cannot answer this from the uploaded image state.", "score": 0.0}


class GoogleTranslateService:
    """Small Cloud Translation REST client using an API key from the environment."""

    endpoint = "https://translation.googleapis.com/language/translate/v2"

    @classmethod
    def configured(cls) -> bool:
        return bool(cls.api_key())

    @staticmethod
    def api_key() -> str:
        return os.environ.get("GOOGLE_TRANSLATE_API_KEY") or os.environ.get("GOOGLE_CLOUD_TRANSLATE_API_KEY", "")

    def translate(self, text: str, target: str, source: str = "") -> dict[str, object]:
        if not text or target == "en" and source == "en":
            return {"text": text, "detected_source": source or "en", "used": False}
        key = self.api_key()
        if not key:
            return {
                "text": text,
                "detected_source": source or "",
                "used": False,
                "warning": "Google Translate API key is not configured.",
            }
        payload = {
            "q": text,
            "target": target,
            "format": "text",
        }
        if source and source != "auto":
            payload["source"] = source
        body = urllib.parse.urlencode(payload).encode("utf-8")
        url = f"{self.endpoint}?key={urllib.parse.quote(key)}"
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
        item = data["data"]["translations"][0]
        return {
            "text": html.unescape(item.get("translatedText", text)),
            "detected_source": item.get("detectedSourceLanguage", source or ""),
            "used": True,
        }


@lru_cache(maxsize=1)
def best_live_pipeline():
    from enhanced_vqa import EnhancedEmotionVQAPipeline
    from enhanced_vqa.compound_classifier import load_compound_classifier
    from enhanced_vqa.perception import DeepFaceEmotionAnalyzer, MediaPipeFaceLandmarkerAnalyzer, RichEmotionAnalyzer

    compound_model = load_compound_classifier(ARTIFACTS["rich_rf_model"]) if ARTIFACTS["rich_rf_model"].exists() else None
    mediapipe = (
        MediaPipeFaceLandmarkerAnalyzer(str(ARTIFACTS["mediapipe_task"]))
        if ARTIFACTS["mediapipe_task"].exists()
        else None
    )
    analyzer = RichEmotionAnalyzer(
        deepface=DeepFaceEmotionAnalyzer(),
        mediapipe=mediapipe,
        compound_classifier=compound_model,
    )
    return EnhancedEmotionVQAPipeline(
        face_analyzer=analyzer,
        qa_backend=BestAvailableQABackend(),
        quora_pair_model_path=load_quora_model_path(True),
    )


def answer_best_chat(image_path: Path, question: str, language: str = "en") -> dict:
    pipeline = best_live_pipeline()
    translator = GoogleTranslateService()
    translation: dict[str, object] = {
        "requested_language": language,
        "configured": translator.configured(),
        "question_translated": False,
        "answer_translated": False,
    }
    pipeline_question = question
    if language != "en":
        translated_question = translator.translate(question, target="en", source="auto")
        pipeline_question = str(translated_question.get("text", question))
        translation["question_translated"] = bool(translated_question.get("used", False))
        translation["detected_source"] = translated_question.get("detected_source", "")
        if translated_question.get("warning"):
            translation["warning"] = translated_question["warning"]
    cache_key = str(image_path.resolve())
    state = STATE_CACHE.get(cache_key)
    if state is None:
        state = pipeline.build_state(str(image_path))
        STATE_CACHE[cache_key] = state
    answer = pipeline.answer(pipeline_question, state=state)
    english_answer = answer.answer
    if language != "en":
        translated_answer = translator.translate(answer.answer, target=language, source="en")
        if translated_answer.get("used"):
            answer.answer = str(translated_answer.get("text", answer.answer))
            translation["answer_translated"] = True
        if translated_answer.get("warning") and "warning" not in translation:
            translation["warning"] = translated_answer["warning"]
    payload = response_payload(answer, state)
    payload["mode"] = "best_live_default"
    payload["image"] = {"path": str(image_path)}
    payload["translation"] = {
        **translation,
        "original_question": question,
        "pipeline_question": pipeline_question,
        "english_answer": english_answer,
        "display_answer": answer.answer,
    }
    payload["best_config"] = {
        "face_analyzer": "DeepFace + MediaPipe Face Landmarker",
        "compound_model": str(ARTIFACTS["rich_rf_model"]),
        "question_similarity": str(ARTIFACTS["quora_model"]),
        "general_fallback": "BLIP VQA, then BERT QA",
    }
    return payload


def answer_precomputed(mode: str, image_path: Path, sample_id: str, question: str, options: dict) -> dict:
    from enhanced_vqa import EnhancedEmotionVQAPipeline
    from enhanced_vqa.dataset_tools import state_from_label

    row = sample_map().get(sample_id)
    if not row:
        raise ValueError("Precomputed modes require a RAF sample image.")

    if mode == "label_truth":
        state = state_from_label(row["label"], image_path=str(image_path))
        state.metadata.update({"mode": mode, "ground_truth": row["label"], "prediction_source": "label"})
    else:
        if mode == "dlp_benchmark":
            feature_path = ARTIFACTS["dlp_features"]
            model_path = ARTIFACTS["dlp_hierarchical_model"]
            source = "dlp_hierarchical"
        elif mode == "rich_precomputed":
            feature_path = ARTIFACTS["rich_features"]
            model_path = ARTIFACTS["rich_rf_model"]
            source = "rich_deepface_mediapipe_rf"
        else:
            raise ValueError(f"Unsupported precomputed mode: {mode}")
        if not feature_path.exists() or not model_path.exists():
            raise ValueError(f"Missing artifact for {mode}.")
        features = load_feature_frame(str(feature_path))
        if sample_id not in features.index:
            raise ValueError(f"Feature row not found for sample: {sample_id}")
        feature_row = features.loc[sample_id].to_dict()
        clean_row = {
            key: float(value)
            for key, value in feature_row.items()
            if key not in {"image_path", "label", "raw_label", "split", "_sample_id"}
        }
        prediction = load_compound_model(str(model_path)).predict_one(clean_row)
        state = state_from_label(prediction.label, image_path=str(image_path))
        state.metadata.update(
            {
                "mode": mode,
                "ground_truth": row["label"],
                "prediction_source": source,
                "predicted_compound": prediction.label,
                "prediction_confidence": prediction.confidence,
                "top_compound_scores": top_scores(prediction.scores),
            }
        )
        if state.faces:
            state.faces[0].source = source
            state.faces[0].compound_scores = prediction.scores
    pipeline = EnhancedEmotionVQAPipeline(
        qa_backend=make_qa_backend(options.get("qa_backend", "none")),
        quora_pair_model_path=load_quora_model_path(bool(options.get("use_quora", True))),
    )
    answer = pipeline.answer(question, state=state)
    return response_payload(answer, state)


def answer_live(mode: str, image_path: Path, question: str, options: dict) -> dict:
    from enhanced_vqa import EnhancedEmotionVQAPipeline
    from enhanced_vqa.compound_classifier import load_compound_classifier
    from enhanced_vqa.detectors import OpenCVFaceAnalyzer
    from enhanced_vqa.perception import DeepFaceEmotionAnalyzer, MediaPipeFaceLandmarkerAnalyzer, RichEmotionAnalyzer

    if mode == "opencv_light":
        analyzer = OpenCVFaceAnalyzer()
    elif mode == "rich_live":
        compound_model = load_compound_classifier(ARTIFACTS["rich_rf_model"]) if ARTIFACTS["rich_rf_model"].exists() else None
        mediapipe = (
            MediaPipeFaceLandmarkerAnalyzer(str(ARTIFACTS["mediapipe_task"]))
            if ARTIFACTS["mediapipe_task"].exists()
            else None
        )
        analyzer = RichEmotionAnalyzer(
            deepface=DeepFaceEmotionAnalyzer(),
            mediapipe=mediapipe,
            compound_classifier=compound_model,
        )
    else:
        raise ValueError(f"Unsupported live mode: {mode}")
    pipeline = EnhancedEmotionVQAPipeline(
        captioner=make_captioner(bool(options.get("use_blip_caption", False))),
        face_analyzer=analyzer,
        qa_backend=make_qa_backend(options.get("qa_backend", "none")),
        quora_pair_model_path=load_quora_model_path(bool(options.get("use_quora", True))),
    )
    result = pipeline.run(str(image_path), question)
    return {
        **result,
        "summary": summarize_state(result["state"]),
        "metrics": METRICS,
    }


def top_scores(scores: dict[str, float], limit: int = 5) -> list[dict[str, object]]:
    return [
        {"label": label, "score": float(score)}
        for label, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]
    ]


def response_payload(answer, state) -> dict:
    state_dict = state.to_dict()
    return {
        "state": state_dict,
        "answer": {
            "answer": answer.answer,
            "confidence": answer.confidence,
            "source": answer.source,
            "question_type": answer.question_type,
            "evidence": answer.evidence,
        },
        "context": state.to_context(),
        "summary": summarize_state(state_dict),
        "metrics": METRICS,
    }


def summarize_state(state: dict) -> dict:
    faces = state.get("faces", [])
    face_summaries = []
    for face in faces:
        basic = top_scores(face.get("basic_scores", {}), 3)
        compound = top_scores(face.get("compound_scores", {}), 3)
        face_summaries.append(
            {
                "face_id": face.get("face_id"),
                "source": face.get("source"),
                "bbox": face.get("bbox"),
                "basic": basic,
                "compound": compound,
                "blendshape_count": len(face.get("blendshapes", {})),
                "landmark_count": len(face.get("landmarks", [])),
                "warnings": face.get("warnings", []),
            }
        )
    return {
        "face_count": len(faces),
        "caption": state.get("general_caption", ""),
        "metadata": state.get("metadata", {}),
        "faces": face_summaries,
    }


class VQAHandler(BaseHTTPRequestHandler):
    server_version = "EnhancedVQAUI/1.0"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/status":
            write_json(self, artifact_status())
            return
        if parsed.path == "/api/sample-image":
            self.serve_sample_image(parsed.query)
            return
        if parsed.path == "/api/uploaded-image":
            self.serve_uploaded_image(parsed.query)
            return
        if parsed.path.startswith("/api/"):
            write_json(self, {"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        self.serve_static(parsed.path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/upload":
            self.handle_upload()
            return
        if parsed.path == "/api/chat":
            self.handle_chat()
            return
        if parsed.path != "/api/answer":
            write_json(self, {"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            payload = read_json(self)
            question = str(payload.get("question", "")).strip()
            if not question:
                raise ValueError("Question is required.")
            mode = str(payload.get("mode", "dlp_benchmark"))
            sample_id = str(payload.get("sample_id", "")).strip()
            image_data = str(payload.get("image_data", "")).strip()
            if image_data:
                image_path = save_upload(image_data, str(payload.get("filename", "upload.jpg")))
                sample_id = ""
            elif sample_id:
                image_path = sample_path(sample_id)
            else:
                raise ValueError("Select a RAF sample or upload an image.")
            if mode in {"dlp_benchmark", "rich_precomputed", "label_truth"}:
                result = answer_precomputed(mode, image_path, sample_id, question, payload)
            else:
                result = answer_live(mode, image_path, question, payload)
            result["mode"] = mode
            result["image"] = {"path": str(image_path), "sample_id": sample_id}
            write_json(self, result)
        except Exception as exc:
            write_json(
                self,
                {
                    "error": str(exc),
                    "trace": traceback.format_exc(limit=4),
                },
                HTTPStatus.BAD_REQUEST,
            )

    def handle_upload(self) -> None:
        try:
            payload = read_json(self)
            image_data = str(payload.get("image_data", "")).strip()
            if not image_data:
                raise ValueError("Image data is required.")
            path = save_upload(image_data, str(payload.get("filename", "upload.jpg")))
            write_json(
                self,
                {
                    "image_id": path.stem,
                    "image_url": f"/api/uploaded-image?id={path.stem}",
                    "filename": path.name,
                },
            )
        except Exception as exc:
            write_json(self, {"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def handle_chat(self) -> None:
        try:
            payload = read_json(self)
            question = str(payload.get("message", payload.get("question", ""))).strip()
            if not question:
                raise ValueError("Message is required.")
            image_id = str(payload.get("image_id", "")).strip()
            image_data = str(payload.get("image_data", "")).strip()
            if image_id:
                image_path = uploaded_path(image_id)
            elif image_data:
                image_path = save_upload(image_data, str(payload.get("filename", "upload.jpg")))
            else:
                raise ValueError("Upload an image before chatting.")
            language = str(payload.get("language", "en")).strip() or "en"
            if language not in LANGUAGES:
                language = "en"
            write_json(self, answer_best_chat(image_path, question, language=language))
        except Exception as exc:
            write_json(
                self,
                {
                    "error": str(exc),
                    "trace": traceback.format_exc(limit=4),
                },
                HTTPStatus.BAD_REQUEST,
            )

    def serve_static(self, path: str) -> None:
        if path in {"", "/"}:
            path = "/index.html"
        target = (WEB_ROOT / path.lstrip("/")).resolve()
        if WEB_ROOT.resolve() not in target.parents and target != WEB_ROOT.resolve():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        if not target.exists() or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = target.read_bytes()
        mime = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def serve_sample_image(self, query: str) -> None:
        sample_id = parse_qs(query).get("id", [""])[0]
        try:
            path = sample_path(sample_id)
        except Exception as exc:
            write_json(self, {"error": str(exc)}, HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def serve_uploaded_image(self, query: str) -> None:
        image_id = parse_qs(query).get("id", [""])[0]
        try:
            path = uploaded_path(image_id)
        except Exception as exc:
            write_json(self, {"error": str(exc)}, HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        print(f"{self.address_string()} - {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the enhanced VQA local web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    httpd = ThreadingHTTPServer((args.host, args.port), VQAHandler)
    print(f"Enhanced VQA UI running at http://{args.host}:{args.port}")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
