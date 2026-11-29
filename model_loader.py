"""Load the evaluated local classifier, with RoBERTa and sklearn fallbacks."""

from __future__ import annotations

from functools import lru_cache
import json
import logging
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression

_LOG = logging.getLogger(__name__)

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


def list_available_sklearn_models() -> list[tuple[str, Path]]:
    return [(name, path) for name, path in _CANDIDATES if path.is_file()]


def _restore_logistic_compatibility(estimator):
    if isinstance(estimator, LogisticRegression) and not hasattr(estimator, "multi_class"):
        # The bundled ensemble was saved after sklearn removed this attribute.
        # Older supported versions still read it when predicting probabilities.
        estimator.multi_class = "multinomial" if len(estimator.classes_) > 2 else "ovr"
    for _, value in getattr(estimator, "steps", ()):
        _restore_logistic_compatibility(value)
    for value in getattr(estimator, "estimators_", ()):
        _restore_logistic_compatibility(value)


def load_emotion_pipeline(prefer: str | None = None):
    """Load a local sklearn pipeline, preferring a requested candidate if it exists."""
    candidates = dict(list_available_sklearn_models())
    if not candidates:
        raise FileNotFoundError(f"No sklearn model found under {_MODELS}.")
    source = prefer if prefer in candidates else next(iter(candidates))
    return _load_sklearn_model(source, candidates[source])


@lru_cache(maxsize=None)
def _load_sklearn_model(source: str, path: Path):
    model = joblib.load(path)
    _restore_logistic_compatibility(model)
    model.source = source
    return model


def transformer_option() -> str | None:
    from finetuned_emotion import MODEL_SOURCE, checkpoint_exists
    from transformer_emotion import HF_MODEL_ID, transformers_available

    if not transformers_available():
        return None
    if checkpoint_exists():
        return MODEL_SOURCE
    return HF_MODEL_ID if prefer_transformer() else None


@lru_cache(maxsize=1)
def load_preferred_transformer():
    from finetuned_emotion import FineTunedEmotionModel, MODEL_SOURCE
    from transformer_emotion import load_transformer_emotion_model

    selected = transformer_option()
    if selected == MODEL_SOURCE:
        return FineTunedEmotionModel()
    if selected is not None:
        return load_transformer_emotion_model()
    raise RuntimeError("No enabled transformer checkpoint is available.")


def load_best_available():
    """Return the selected model and its backend for normal app inference."""
    try:
        if transformer_option() is not None:
            return "transformer", load_preferred_transformer()
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        _LOG.warning("Transformer model unavailable, using the sklearn fallback: %s", error)
    return "sklearn", load_emotion_pipeline()


def emotion_model_source(model=None) -> str:
    """Report the model actually used by the caller."""
    if model is None:
        _, model = load_best_available()
    return model.source
