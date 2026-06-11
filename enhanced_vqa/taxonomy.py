"""Emotion labels, aliases, and deterministic compound-emotion rules."""

from __future__ import annotations

BASIC_EMOTIONS = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
)

COMPOUND_COMPONENTS = {
    "fearfully_surprised": ("fear", "surprise"),
    "disgustedly_surprised": ("disgust", "surprise"),
    "happily_surprised": ("happy", "surprise"),
    "happily_disgusted": ("happy", "disgust"),
    "sadly_disgusted": ("sad", "disgust"),
    "sadly_surprised": ("sad", "surprise"),
    "angrily_surprised": ("angry", "surprise"),
    "sadly_fearful": ("sad", "fear"),
    "angrily_disgusted": ("angry", "disgust"),
    "fearfully_angry": ("fear", "angry"),
    "sadly_angry": ("sad", "angry"),
}

COMPOUND_EMOTIONS = tuple(COMPOUND_COMPONENTS.keys())

BASIC_RAF_NUMERIC_LABELS = (
    "surprise",
    "fear",
    "disgust",
    "happy",
    "sad",
    "angry",
    "neutral",
)

COMPOUND_RAF_NUMERIC_LABELS = (
    "happily_surprised",
    "happily_disgusted",
    "sadly_fearful",
    "sadly_angry",
    "sadly_surprised",
    "sadly_disgusted",
    "fearfully_angry",
    "fearfully_surprised",
    "angrily_surprised",
    "angrily_disgusted",
    "disgustedly_surprised",
)

DISPLAY_NAMES = {
    "angry": "angry",
    "disgust": "disgusted",
    "fear": "fearful",
    "happy": "happy",
    "sad": "sad",
    "surprise": "surprised",
    "neutral": "neutral",
    "fearfully_surprised": "fearfully surprised",
    "disgustedly_surprised": "disgustedly surprised",
    "happily_surprised": "happily surprised",
    "happily_disgusted": "happily disgusted",
    "sadly_disgusted": "sadly disgusted",
    "sadly_surprised": "sadly surprised",
    "angrily_surprised": "angrily surprised",
    "sadly_fearful": "sadly fearful",
    "angrily_disgusted": "angrily disgusted",
    "fearfully_angry": "fearfully angry",
    "sadly_angry": "sadly angry",
}

EMOTION_ALIASES = {
    "anger": "angry",
    "angry": "angry",
    "mad": "angry",
    "furious": "angry",
    "disgust": "disgust",
    "disgusted": "disgust",
    "fear": "fear",
    "fearful": "fear",
    "afraid": "fear",
    "scared": "fear",
    "happy": "happy",
    "happiness": "happy",
    "joy": "happy",
    "joyful": "happy",
    "sad": "sad",
    "sadness": "sad",
    "surprise": "surprise",
    "surprised": "surprise",
    "neutral": "neutral",
    "expressionless": "neutral",
}

for compound, display in DISPLAY_NAMES.items():
    if compound in COMPOUND_COMPONENTS:
        EMOTION_ALIASES[compound] = compound
        EMOTION_ALIASES[display] = compound
        EMOTION_ALIASES[display.replace(" ", "-")] = compound

POSITIVE_EMOTIONS = {"happy", "surprise", "happily_surprised"}
NEGATIVE_EMOTIONS = {
    "angry",
    "disgust",
    "fear",
    "sad",
    "fearfully_surprised",
    "disgustedly_surprised",
    "happily_disgusted",
    "sadly_disgusted",
    "sadly_surprised",
    "angrily_surprised",
    "sadly_fearful",
    "angrily_disgusted",
    "fearfully_angry",
    "sadly_angry",
}

FACS_HINTS = {
    "happy": ("AU06", "AU12"),
    "surprise": ("AU01", "AU02", "AU05", "AU26"),
    "sad": ("AU01", "AU04", "AU15"),
    "angry": ("AU04", "AU05", "AU07", "AU23"),
    "fear": ("AU01", "AU02", "AU04", "AU05", "AU20", "AU26"),
    "disgust": ("AU09", "AU10", "AU17"),
    "neutral": (),
}


def normalize_emotion(text: str) -> str | None:
    key = " ".join(text.lower().replace("-", " ").replace("_", " ").split())
    if key in EMOTION_ALIASES:
        return EMOTION_ALIASES[key]
    underscored = key.replace(" ", "_")
    return EMOTION_ALIASES.get(underscored)


def display_emotion(emotion: str) -> str:
    return DISPLAY_NAMES.get(emotion, emotion.replace("_", " "))


def compound_from_components(first: str, second: str) -> str | None:
    wanted = {first, second}
    for compound, components in COMPOUND_COMPONENTS.items():
        if set(components) == wanted:
            return compound
    return None


def components_for(emotion: str) -> tuple[str, ...]:
    if emotion in COMPOUND_COMPONENTS:
        return COMPOUND_COMPONENTS[emotion]
    if emotion in BASIC_EMOTIONS:
        return (emotion,)
    return ()


def facs_for_emotion(emotion: str) -> tuple[str, ...]:
    aus: list[str] = []
    for component in components_for(emotion):
        aus.extend(FACS_HINTS.get(component, ()))
    return tuple(dict.fromkeys(aus))
