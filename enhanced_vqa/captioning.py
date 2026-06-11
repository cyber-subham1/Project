"""Frozen captioning and QA backends."""

from __future__ import annotations


class HuggingFaceBLIPCaptioner:
    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base", device: int = -1) -> None:
        self.model_name = model_name
        self.device = device
        self._pipeline = None

    def caption(self, image_path: str) -> str:
        pipe = self._get_pipeline()
        result = pipe(image_path)
        if isinstance(result, list) and result:
            return str(result[0].get("generated_text", ""))
        return str(result)

    def _get_pipeline(self):
        if self._pipeline is None:
            from transformers import pipeline

            self._pipeline = pipeline("image-to-text", model=self.model_name, device=self.device)
        return self._pipeline


class HuggingFaceBertQABackend:
    def __init__(self, model_name: str = "deepset/bert-base-cased-squad2", device: int = -1) -> None:
        self.model_name = model_name
        self.device = device
        self._pipeline = None

    def answer(self, question: str, context: str, image_path: str | None = None) -> dict[str, object]:
        pipe = self._get_pipeline()
        return pipe({"question": question, "context": context})

    def __call__(self, *args, **kwargs):
        return self.answer(*args, **kwargs)

    def _get_pipeline(self):
        if self._pipeline is None:
            from transformers import pipeline

            self._pipeline = pipeline("question-answering", model=self.model_name, device=self.device)
        return self._pipeline


class HuggingFaceBLIPVQABackend:
    def __init__(self, model_name: str = "Salesforce/blip-vqa-base", device: int = -1) -> None:
        self.model_name = model_name
        self.device = device
        self._pipeline = None

    def answer(self, question: str, context: str = "", image_path: str | None = None) -> dict[str, object]:
        if image_path is None:
            return {"answer": "", "score": 0.0}
        pipe = self._get_pipeline()
        try:
            result = pipe(image=image_path, question=question)
        except TypeError:
            result = pipe({"image": image_path, "question": question})
        if isinstance(result, list) and result:
            item = result[0]
            return {"answer": item.get("answer", item.get("generated_text", "")), "score": item.get("score", 0.5)}
        if isinstance(result, dict):
            return {"answer": result.get("answer", result.get("generated_text", "")), "score": result.get("score", 0.5)}
        return {"answer": str(result), "score": 0.5}

    def __call__(self, *args, **kwargs):
        return self.answer(*args, **kwargs)

    def _get_pipeline(self):
        if self._pipeline is None:
            from transformers import pipeline

            self._pipeline = pipeline("visual-question-answering", model=self.model_name, device=self.device)
        return self._pipeline
