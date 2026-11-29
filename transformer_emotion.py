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

    source = HF_MODEL_ID

    def __init__(self):
        self._pipe = _load_pipeline()
        labels_by_id = self._pipe.model.config.id2label
        self.classes_ = np.array([labels_by_id[i] for i in range(len(labels_by_id))])

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]

    def predict_proba(self, texts):
        texts = [texts] if isinstance(texts, str) else list(texts)
        if not texts:
            return np.empty((0, len(self.classes_)), dtype=float)
        results: list[list[dict[str, Any]]] = self._pipe(texts, batch_size=16)
        class_ids = {label: i for i, label in enumerate(self.classes_)}
        scores = np.zeros((len(texts), len(self.classes_)), dtype=float)
        for i, row in enumerate(results):
            for item in row:
                scores[i, class_ids[item["label"]]] = item["score"]
        return scores


def load_transformer_emotion_model() -> TransformerEmotionModel:
    if not transformers_available():
        raise ImportError(
            "Install optional deps for the high-accuracy model: "
            "pip install torch transformers"
        )
    return TransformerEmotionModel()
