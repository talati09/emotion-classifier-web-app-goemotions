"""Optional high-accuracy GoEmotions classifier via Hugging Face Transformers.

Uses SamLowe/roberta-base-go_emotions (multi-label, sigmoid). When available this
typically beats classical TF-IDF baselines by a large margin on GoEmotions.

Install (optional):
    pip install torch transformers

If transformers/torch are missing, callers should fall back to the sklearn model.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

HF_MODEL_ID = "SamLowe/roberta-base-go_emotions"


def transformers_available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


@lru_cache(maxsize=1)
def _load_pipeline():
    from transformers import pipeline

    return pipeline(
        "text-classification",
        model=HF_MODEL_ID,
        top_k=None,
        truncation=True,
        max_length=512,
    )


class TransformerEmotionModel:
    """Thin wrapper so the rest of the app can treat it like sklearn predict_proba."""

    def __init__(self):
        self._pipe = _load_pipeline()
        # Fixed GoEmotions label order from the HF model config
        labels = list(self._pipe.model.config.id2label.values())
        self.classes_ = np.array(labels)

    def predict(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for text in texts:
            scores = self._score_one(text)
            out.append(self.classes_[int(np.argmax(scores))])
        return np.array(out)

    def predict_proba(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        rows = [self._score_one(t) for t in texts]
        return np.vstack(rows)

    def _score_one(self, text: str) -> np.ndarray:
        results: list[dict[str, Any]] = self._pipe(text)[0]
        # results is list of {label, score} for all classes
        label_to_score = {r["label"]: float(r["score"]) for r in results}
        return np.array([label_to_score.get(c, 0.0) for c in self.classes_], dtype=float)


def load_transformer_emotion_model() -> TransformerEmotionModel:
    if not transformers_available():
        raise ImportError(
            "Install optional deps for the high-accuracy model: "
            "pip install torch transformers"
        )
    return TransformerEmotionModel()
