"""Dataset helpers for RAF-style compound emotion VQA construction."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random

from .detectors import LabelStateBuilder
from .taxonomy import BASIC_EMOTIONS, COMPOUND_COMPONENTS, COMPOUND_EMOTIONS, display_emotion


@dataclass(frozen=True)
class VQASample:
    image_path: str
    question: str
    answer: str
    task: str
    compound_label: str | None = None
    basic_label: str | None = None


def build_emotion_vqa_samples(image_path: str, compound_label: str, hard_negatives: int = 3) -> list[VQASample]:
    components = set(COMPOUND_COMPONENTS[compound_label])
    samples: list[VQASample] = []
    for emotion in BASIC_EMOTIONS:
        if emotion == "neutral":
            continue
        answer = "yes" if emotion in components else "no"
        samples.append(VQASample(image_path, f"Is anyone {display_emotion(emotion)}?", answer, "basic_presence", compound_label, None))

    samples.append(
            VQASample(
                image_path,
                f"Is anyone {display_emotion(compound_label)}?",
                "yes",
                "compound_presence",
                compound_label,
                None,
            )
        )

    negatives = confusable_compounds(compound_label)
    for negative in negatives[:hard_negatives]:
        samples.append(
            VQASample(
                image_path,
                f"Is anyone {display_emotion(negative)}?",
                "no",
                "hard_negative_compound",
                compound_label,
                None,
            )
        )

    samples.append(VQASample(image_path, "What compound emotion is shown?", display_emotion(compound_label), "compound_class", compound_label, None))
    component_answer = ", ".join(display_emotion(component) for component in COMPOUND_COMPONENTS[compound_label])
    samples.append(VQASample(image_path, "Which basic emotions are present?", component_answer, "component_list", compound_label, None))
    return samples


def build_basic_emotion_vqa_samples(image_path: str, basic_label: str) -> list[VQASample]:
    samples: list[VQASample] = []
    for emotion in BASIC_EMOTIONS:
        answer = "yes" if emotion == basic_label else "no"
        samples.append(VQASample(image_path, f"Is anyone {display_emotion(emotion)}?", answer, "basic_presence", None, basic_label))
    samples.append(VQASample(image_path, "What emotion is shown?", display_emotion(basic_label), "basic_class", None, basic_label))
    return samples


def confusable_compounds(compound_label: str) -> list[str]:
    components = set(COMPOUND_COMPONENTS[compound_label])
    shared = [
        label
        for label, label_components in COMPOUND_COMPONENTS.items()
        if label != compound_label and components & set(label_components)
    ]
    others = [label for label in COMPOUND_EMOTIONS if label != compound_label and label not in shared]
    return shared + others


def write_jsonl(samples: list[VQASample], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.__dict__) + "\n")


def split_by_image(
    image_to_label: dict[str, str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[str]]:
    rng = random.Random(seed)
    by_label: dict[str, list[str]] = {}
    for image, label in image_to_label.items():
        by_label.setdefault(label, []).append(image)
    splits = {"train": [], "val": [], "test": []}
    for images in by_label.values():
        images = list(images)
        rng.shuffle(images)
        n = len(images)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        splits["train"].extend(images[:train_end])
        splits["val"].extend(images[train_end:val_end])
        splits["test"].extend(images[val_end:])
    return splits


def state_from_label(compound_label: str, image_path: str | None = None):
    return LabelStateBuilder().from_compound(compound_label, image_path=image_path)
