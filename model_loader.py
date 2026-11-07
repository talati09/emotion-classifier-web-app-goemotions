"""Resolve which emotion model to load.

Default preference when `models/prefer_transformer.json` says so (test acc >= 60%):
  Hugging Face SamLowe/roberta-base-go_emotions via transformer_emotion.py

Sklearn fallbacks (in order):
1. Accuracy-tuned classical (if trained)
2. Soft-voting ensemble
3. Improved word+char LinearSVC
4. Baseline GoEmotions TF-IDF + LR
5. Legacy pickles
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib

_APP_ROOT = Path(__file__).resolve().parent
_MODELS = _APP_ROOT / "models"
_PREFER_TRANSFORMER = _MODELS / "prefer_transformer.json"

_ACCURACY = _MODELS / "emotion_classifier_goemotions_accuracy.pkl"
_ENSEMBLE = _MODELS / "emotion_classifier_goemotions_ensemble.pkl"
_IMPROVED = _MODELS / "emotion_classifier_goemotions_improved.pkl"
_GOEMOTIONS = _MODELS / "emotion_classifier_goemotions_tfidf_lr.pkl"
_LEXICON = _MODELS / "emotion_classifier_lexicon_lr.pkl"
_LEGACY = _MODELS / "emotion_classifier_pipe_lr_16_june_2021.pkl"

_CANDIDATES = [
    ("goemotions-accuracy", _ACCURACY),
    ("goemotions-ensemble", _ENSEMBLE),
    ("goemotions-improved", _IMPROVED),
    ("goemotions", _GOEMOTIONS),
    ("lexicon-trained", _LEXICON),
    ("legacy", _LEGACY),
]


def prefer_transformer() -> bool:
    if not _PREFER_TRANSFORMER.is_file():
        return False
    try:
        data = json.loads(_PREFER_TRANSFORMER.read_text(encoding="utf-8"))
        return bool(data.get("prefer_transformer"))
    except Exception:
        return False


def emotion_model_source() -> str:
    if prefer_transformer():
        try:
            from transformer_emotion import transformers_available

            if transformers_available():
                return "transformer/roberta-go_emotions"
        except Exception:
            pass
    for name, path in _CANDIDATES:
        if path.is_file():
            return name
    return "none"


def list_available_sklearn_models() -> list[tuple[str, Path]]:
    return [(name, path) for name, path in _CANDIDATES if path.is_file()]


def load_emotion_pipeline(prefer: str | None = None):
    """Load a sklearn pipeline. If prefer matches a candidate name, use that file."""
    if prefer:
        for name, path in _CANDIDATES:
            if name == prefer and path.is_file():
                return joblib.load(path)
    for _, path in _CANDIDATES:
        if path.is_file():
            return joblib.load(path)
    raise FileNotFoundError(
        f"No model found under {_MODELS}. "
        "Train with: python scripts/train_goemotions_improved.py --ensemble"
    )


def load_best_available():
    """Return (kind, model) where kind is 'transformer' or 'sklearn'."""
    if prefer_transformer():
        try:
            from transformer_emotion import load_transformer_emotion_model, transformers_available

            if transformers_available():
                return "transformer", load_transformer_emotion_model()
        except Exception:
            pass
    return "sklearn", load_emotion_pipeline()
