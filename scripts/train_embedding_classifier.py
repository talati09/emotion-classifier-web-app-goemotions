"""Fast path to 60%+: sentence-transformer embeddings + LogisticRegression.

Uses all-MiniLM-L6-v2 (CPU-friendly) embeddings of GoEmotions text, then a
balanced multinomial LR. Often beats TF-IDF on this task without GPU fine-tuning.

Usage:
    python scripts/train_embedding_classifier.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "goemotions"
OUT_MODEL = ROOT / "models" / "emotion_classifier_goemotions_embeddings.pkl"
OUT_METRICS = ROOT / "models" / "emotion_classifier_goemotions_metrics.json"
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_emotions(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_split(path: Path, emotions: list[str], single_label_only: bool = True):
    texts, labels = [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            text, label_ids = parts[0], parts[1].split(",")
            if single_label_only and len(label_ids) != 1:
                continue
            texts.append(text)
            labels.append(emotions[int(label_ids[0])])
    return texts, np.array(labels)


class SentenceEmbedder:
    """sklearn-compatible transformer wrapping SentenceTransformer.encode."""

    def __init__(self, model_name: str = EMB_MODEL, batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def fit(self, X, y=None):
        self._load()
        return self

    def transform(self, X):
        self._load()
        emb = self._model.encode(
            list(X),
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(emb)

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_model"] = None  # don't pickle heavy weights; reload on use
        return state


def main():
    emotions = load_emotions(DATA_DIR / "emotions.txt")
    x_train, y_train = load_split(DATA_DIR / "train.tsv", emotions, True)
    x_dev, y_dev = load_split(DATA_DIR / "dev.tsv", emotions, True)
    x_test, y_test = load_split(DATA_DIR / "test.tsv", emotions, True)
    print(f"train={len(x_train)} dev={len(x_dev)} test={len(x_test)}")

    pipe = Pipeline(
        [
            ("emb", SentenceEmbedder(EMB_MODEL, batch_size=128)),
            ("scale", StandardScaler(with_mean=False)),  # sparse-safe; dense ok too
            (
                "clf",
                LogisticRegression(
                    C=3.0,
                    max_iter=2000,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ]
    )

    print("Encoding + training (downloads MiniLM on first run)...")
    t0 = time.time()
    pipe.fit(x_train, y_train)
    print(f"Fitted in {time.time() - t0:.1f}s")

    def report(name, x, y):
        pred = pipe.predict(x)
        acc = float(accuracy_score(y, pred))
        macro = float(f1_score(y, pred, average="macro"))
        weighted = float(f1_score(y, pred, average="weighted"))
        print(f"\n=== {name} ===")
        print(f"Accuracy: {acc:.4f}  macroF1: {macro:.4f}  weightedF1: {weighted:.4f}")
        return {"accuracy": acc, "macro_f1": macro, "weighted_f1": weighted}

    metrics = {
        "embeddings_minilm_lr": {
            "dev": report("Dev", x_dev, y_dev),
            "test": report("Test", x_test, y_test),
        }
    }
    print(classification_report(y_test, pipe.predict(x_test), zero_division=0))

    joblib.dump(pipe, OUT_MODEL)
    print(f"Saved {OUT_MODEL}")

    if OUT_METRICS.is_file():
        try:
            prev = json.loads(OUT_METRICS.read_text())
            prev.update(metrics)
            metrics = prev
        except Exception:
            pass
    OUT_METRICS.write_text(json.dumps(metrics, indent=2))

    acc = metrics["embeddings_minilm_lr"]["test"]["accuracy"]
    print(("SUCCESS" if acc >= 0.60 else "BELOW TARGET") + f": {acc:.2%}")


if __name__ == "__main__":
    main()
