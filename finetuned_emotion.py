"""Batch inference for the locally fine-tuned GoEmotions MiniLM checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models" / "goemotions-minilm"
MODEL_SOURCE = "transformer/goemotions-minilm"


def checkpoint_exists(path: Path = MODEL_DIR) -> bool:
    return all((path / filename).is_file() for filename in (
        "emotion_config.json", "model.safetensors", "head.safetensors", "tokenizer.json",
    ))


def classify_hidden(encoder, head, batch):
    """Mean-pool the unpadded token representations used for training."""
    hidden = encoder(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1)
    return head((hidden * mask).sum(dim=1) / mask.sum(dim=1))


def classical_scores(model, member, texts, labels):
    """Align the existing classical model's columns to the MiniLM label order."""
    if member:
        features, voting = (estimator for _, estimator in model.steps)
        probabilities = voting.named_estimators_[member].predict_proba(features.transform(texts))
    else:
        probabilities = model.predict_proba(texts)
    class_ids = {label: i for i, label in enumerate(model.classes_)}
    return probabilities[:, [class_ids[label] for label in labels]]


def blend_logits(logits, weight, classical_probabilities):
    return (1 - weight) * logits + weight * np.log(np.clip(classical_probabilities, 1e-12, 1))


class FineTunedEmotionModel:
    """One normalized score per class, in the same order as classes_."""

    source = MODEL_SOURCE

    def __init__(self, path: Path = MODEL_DIR, *, device: str | None = None):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer

        settings = json.loads((path / "emotion_config.json").read_text(encoding="utf-8"))
        self.classes_ = np.asarray(settings["labels"])
        self.max_length = int(settings["max_length"])
        self.score_offsets = np.asarray(settings["score_offsets"], dtype=np.float32)
        self.temperature = float(settings["temperature"])
        self.blend = settings.get("classical_blend")
        if self.blend:
            from model_loader import list_available_sklearn_models, load_emotion_pipeline

            model_id = self.blend["model"]
            if model_id not in dict(list_available_sklearn_models()):
                raise OSError(f"The selected MiniLM checkpoint requires the {model_id} artifact.")
            self.classical = load_emotion_pipeline(model_id)
            member = self.blend.get("member")
            classical_source = f"{model_id}/{member}" if member else model_id
            self.source = f"{MODEL_SOURCE} + {classical_source}"
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(path, local_files_only=True).to(self.device).eval()
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, len(self.classes_))
        self.head.load_state_dict(load_file(str(path / "head.safetensors")))
        self.head.to(self.device).eval()

    def logits(self, texts, *, batch_size: int = 64) -> np.ndarray:
        import torch

        texts = [texts] if isinstance(texts, str) else list(texts)
        if not texts:
            return np.empty((0, len(self.classes_)), dtype=np.float32)
        batches = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = self.tokenizer(
                    texts[start:start + batch_size], padding=True, truncation=True,
                    max_length=self.max_length, return_tensors="pt",
                ).to(self.device)
                logits = classify_hidden(self.encoder, self.head, batch)
                batches.append(logits.cpu().numpy())
        return np.concatenate(batches, axis=0)

    def predict_proba(self, texts) -> np.ndarray:
        texts = [texts] if isinstance(texts, str) else list(texts)
        logits = (self.logits(texts) + self.score_offsets) / self.temperature
        if not texts:
            return logits
        if self.blend:
            classical = classical_scores(self.classical, self.blend.get("member"), texts, self.classes_)
            logits = blend_logits(logits, self.blend["weight"], classical)
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, texts) -> np.ndarray:
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]
