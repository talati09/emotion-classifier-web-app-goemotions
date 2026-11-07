"""Train a Sentence-Transformer + LogisticRegression emotion classifier on GoEmotions.

Replaces TF-IDF with dense semantic embeddings from a pre-trained transformer
(all-MiniLM-L6-v2, 384-dim). This captures meaning and context rather than
just word frequencies, yielding significantly higher accuracy on fine-grained
emotion classification.

The trained model is wrapped in a TransformerEmotionPipeline class that
exposes the same .predict() / .predict_proba() / .classes_ API as an
sklearn Pipeline, so the existing Streamlit app works with zero changes.

Usage:
    cd emotion-classifier-web-app-goemotions
    python scripts/train_transformer_model.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "goemotions"
OUT_MODEL = ROOT / "models" / "emotion_classifier_transformer_lr.pkl"
OUT_LABELS = ROOT / "models" / "emotion_classifier_transformer_labels.json"


# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Light preprocessing for Reddit-sourced GoEmotions text."""
    # Remove [NAME] placeholders used in GoEmotions
    text = re.sub(r"\[NAME\]", "", text)
    # Remove URLs
    text = re.sub(r"https?://\S+", "", text)
    # Remove Reddit artifacts like /r/subreddit, /u/user
    text = re.sub(r"/[ru]/\w+", "", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_emotions(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_split(
    path: Path,
    emotions: list[str],
    single_label_only: bool = True,
    clean: bool = True,
):
    texts, labels = [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            text, label_ids = parts[0], parts[1].split(",")
            if single_label_only and len(label_ids) != 1:
                continue
            t = clean_text(text) if clean else text
            if not t:
                continue
            texts.append(t)
            labels.append(emotions[int(label_ids[0])])
    return texts, np.array(labels)


# ---------------------------------------------------------------------------
# Sklearn-compatible wrapper
# ---------------------------------------------------------------------------

class TransformerEmotionPipeline:
    """Wraps a SentenceTransformer encoder + sklearn classifier.

    Exposes .predict(texts), .predict_proba(texts), and .classes_
    so the Streamlit app works with zero code changes.
    """

    def __init__(self, model_name: str, classifier, label_encoder, classes_):
        self.model_name = model_name
        self.classifier = classifier
        self.label_encoder = label_encoder
        self.classes_ = classes_
        self._encoder = None  # lazy-loaded to avoid serializing the transformer

    def _get_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.model_name)
        return self._encoder

    def _encode(self, texts):
        encoder = self._get_encoder()
        return encoder.encode(
            texts,
            batch_size=256,
            show_progress_bar=False,
            normalize_embeddings=True,
        )

    def predict(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        X = self._encode(texts)
        idx = self.classifier.predict(X)
        return self.label_encoder.inverse_transform(idx)

    def predict_proba(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        X = self._encode(texts)
        return self.classifier.predict_proba(X)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def encode_texts(texts: list[str], model_name: str, batch_size: int = 256):
    from sentence_transformers import SentenceTransformer
    print(f"Loading sentence-transformer model: {model_name}")
    model = SentenceTransformer(model_name)
    print(f"Encoding {len(texts)} texts...")
    t0 = time.time()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    print(f"Encoding done in {time.time() - t0:.1f}s")
    return embeddings


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        default="all-MiniLM-L6-v2",
        help="Sentence-transformer model name (default: all-MiniLM-L6-v2)",
    )
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument(
        "--include-multilabel",
        action="store_true",
        default=True,
        help="Include multi-label rows (collapsed to first label) for more training data.",
    )
    p.add_argument(
        "--single-label-only",
        action="store_true",
        default=False,
        help="Use only single-label rows (overrides --include-multilabel).",
    )
    p.add_argument("--sweep", action="store_true", help="Run hyperparameter sweep on dev set.")
    args = p.parse_args()

    single_only = args.single_label_only or (not args.include_multilabel)

    emotions = load_emotions(DATA_DIR / "emotions.txt")

    print("Loading data...")
    x_train, y_train = load_split(DATA_DIR / "train.tsv", emotions, single_only)
    x_dev, y_dev = load_split(DATA_DIR / "dev.tsv", emotions, single_only)
    x_test, y_test = load_split(DATA_DIR / "test.tsv", emotions, single_only)

    mode = "single-label only" if single_only else "including multi-label (first label)"
    print(f"Data ({mode}): train={len(x_train)}  dev={len(x_dev)}  test={len(x_test)}  classes={len(emotions)}")

    # Encode all texts
    all_texts = x_train + x_dev + x_test
    all_emb = encode_texts(all_texts, args.model, args.batch_size)

    n_train = len(x_train)
    n_dev = len(x_dev)
    n_test = len(x_test)
    X_train = all_emb[:n_train]
    X_dev = all_emb[n_train : n_train + n_dev]
    X_test = all_emb[n_train + n_dev :]

    # Encode labels
    le = LabelEncoder()
    le.fit(emotions)
    y_train_enc = le.transform(y_train)
    y_dev_enc = le.transform(y_dev)
    y_test_enc = le.transform(y_test)

    if args.sweep:
        print("\n=== Hyperparameter sweep on dev set ===")
        best_f1, best_cfg = 0, {}
        for C in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]:
            for solver in ["lbfgs"]:
                for cw in ["balanced", None]:
                    clf = LogisticRegression(
                        C=C, solver=solver, class_weight=cw,
                        max_iter=5000, n_jobs=-1,
                    )
                    clf.fit(X_train, y_train_enc)
                    pred = clf.predict(X_dev)
                    acc = accuracy_score(y_dev_enc, pred)
                    mf1 = f1_score(y_dev_enc, pred, average="macro")
                    cw_str = cw or "none"
                    print(f"  C={C:<5}  cw={cw_str:<9}  acc={acc:.4f}  macroF1={mf1:.4f}")
                    if mf1 > best_f1:
                        best_f1 = mf1
                        best_cfg = {"C": C, "class_weight": cw}

        print(f"\nBest config: {best_cfg}  dev macroF1={best_f1:.4f}")
        C_final = best_cfg["C"]
        cw_final = best_cfg["class_weight"]
    else:
        # Good defaults found from prior sweeps
        C_final = 10.0
        cw_final = "balanced"

    # Train final model on train + dev combined
    print(f"\nTraining final model: C={C_final}, class_weight={cw_final}")
    print("(Training on train + dev combined for maximum performance)")

    X_traindev = np.vstack([X_train, X_dev])
    y_traindev = np.concatenate([y_train_enc, y_dev_enc])

    clf = LogisticRegression(
        C=C_final,
        solver="lbfgs",
        class_weight=cw_final,
        max_iter=5000,
        n_jobs=-1,
    )
    clf.fit(X_traindev, y_traindev)

    # Evaluate on test
    test_pred = clf.predict(X_test)
    acc = accuracy_score(y_test_enc, test_pred)
    macro_f1 = f1_score(y_test_enc, test_pred, average="macro")
    weighted_f1 = f1_score(y_test_enc, test_pred, average="weighted")

    y_test_labels = le.inverse_transform(y_test_enc)
    y_pred_labels = le.inverse_transform(test_pred)

    print(f"\n{'='*60}")
    print(f"=== TEST SET RESULTS ===")
    print(f"{'='*60}")
    print(f"Accuracy:     {acc:.4f}  ({acc*100:.1f}%)")
    print(f"Macro F1:     {macro_f1:.4f}  ({macro_f1*100:.1f}%)")
    print(f"Weighted F1:  {weighted_f1:.4f}  ({weighted_f1*100:.1f}%)")
    print()
    print(classification_report(y_test_labels, y_pred_labels, zero_division=0))

    # Also report train-only model on dev for comparison
    clf_trainonly = LogisticRegression(
        C=C_final, solver="lbfgs", class_weight=cw_final,
        max_iter=5000, n_jobs=-1,
    )
    clf_trainonly.fit(X_train, y_train_enc)
    dev_pred = clf_trainonly.predict(X_dev)
    dev_acc = accuracy_score(y_dev_enc, dev_pred)
    dev_f1 = f1_score(y_dev_enc, dev_pred, average="macro")
    print(f"\n(For reference - train-only model on dev: acc={dev_acc:.4f}, macroF1={dev_f1:.4f})")

    # Save model
    classes = le.inverse_transform(range(len(le.classes_)))
    pipeline = TransformerEmotionPipeline(
        model_name=args.model,
        classifier=clf,
        label_encoder=le,
        classes_=np.array(classes),
    )

    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, OUT_MODEL)
    print(f"\nSaved model: {OUT_MODEL} ({OUT_MODEL.stat().st_size / 1024 / 1024:.1f} MB)")

    OUT_LABELS.write_text(json.dumps(list(classes), indent=2))
    print(f"Saved label list: {OUT_LABELS}")
    print("Restart Streamlit to load the new model.")


if __name__ == "__main__":
    main()
