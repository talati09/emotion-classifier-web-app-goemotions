"""Train a TF-IDF + LogisticRegression emotion classifier on GoEmotions.

GoEmotions (Demszky et al., 2020) is Google's benchmark of 58k Reddit
comments, human-annotated across 27 emotion categories + neutral.
Source: https://github.com/google-research/google-research/tree/master/goemotions

This script expects the official train/dev/test TSVs and the emotions.txt
label file to already be downloaded into data/goemotions/ (see
scripts/download_goemotions.py).

GoEmotions is natively multi-label (~16% of examples carry >1 emotion).
To keep this app's single-label UI (one predicted emotion + a probability
distribution over classes) we train on the single-label subset only, which
is the standard simplification used by most single-label GoEmotions
baselines. This still leaves ~36k training examples across 28 classes.

Usage:
    cd emotion-classifier-web-app
    python scripts/train_goemotions_model.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "goemotions"
OUT_MODEL = ROOT / "models" / "emotion_classifier_goemotions_tfidf_lr.pkl"
OUT_LABELS = ROOT / "models" / "emotion_classifier_goemotions_labels.json"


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
            # Multi-label rows (when kept) are reduced to their first label so
            # every row still has exactly one target class.
            texts.append(text)
            labels.append(emotions[int(label_ids[0])])
    return texts, np.array(labels)


def make_pipe(c: float, max_features: int, min_df: int) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=(1, 2),
                    min_df=min_df,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=3000,
                    C=c,
                    class_weight="balanced",
                    solver="lbfgs",  # multinomial by default for solver="lbfgs"
                    n_jobs=-1,
                ),
            ),
        ]
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--c", type=float, default=5.0)
    p.add_argument("--max-features", type=int, default=60_000)
    p.add_argument("--min-df", type=int, default=2)
    p.add_argument(
        "--keep-multilabel",
        action="store_true",
        help="Include multi-label rows, collapsed to their first label, instead of dropping them.",
    )
    args = p.parse_args()

    emotions = load_emotions(DATA_DIR / "emotions.txt")
    single_only = not args.keep_multilabel

    x_train, y_train = load_split(DATA_DIR / "train.tsv", emotions, single_only)
    x_dev, y_dev = load_split(DATA_DIR / "dev.tsv", emotions, single_only)
    x_test, y_test = load_split(DATA_DIR / "test.tsv", emotions, single_only)

    print(f"train: {len(x_train)}  dev: {len(x_dev)}  test: {len(x_test)}  classes: {len(emotions)}")

    pipe = make_pipe(args.c, args.max_features, args.min_df)
    pipe.fit(x_train, y_train)

    dev_pred = pipe.predict(x_dev)
    print("\n=== Dev set ===")
    print(f"Accuracy: {accuracy_score(y_dev, dev_pred):.4f}")
    print(f"Macro F1: {f1_score(y_dev, dev_pred, average='macro'):.4f}")

    test_pred = pipe.predict(x_test)
    print("\n=== Test set ===")
    print(f"Accuracy: {accuracy_score(y_test, test_pred):.4f}")
    print(f"Macro F1: {f1_score(y_test, test_pred, average='macro'):.4f}")
    print(classification_report(y_test, test_pred, labels=sorted(set(y_test)), zero_division=0))

    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, OUT_MODEL)
    print(f"\nSaved model: {OUT_MODEL}")

    OUT_LABELS.write_text(json.dumps(list(pipe.classes_), indent=2))
    print(f"Saved label list: {OUT_LABELS}")
    print("Restart Streamlit to load the new model.")


if __name__ == "__main__":
    main()
