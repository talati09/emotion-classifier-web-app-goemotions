"""Train a stronger classical GoEmotions classifier.

Compared to the baseline TF-IDF(word) + LogisticRegression pipeline, this uses:
  - FeatureUnion of word (1-2) and character (3-5) TF-IDF
  - Calibrated LinearSVC (usually stronger than LR on sparse text)
  - Soft voting ensemble of LinearSVC + LogisticRegression as a second artifact

Usage:
    python scripts/train_goemotions_improved.py
    python scripts/train_goemotions_improved.py --ensemble
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "goemotions"
OUT_SVC = ROOT / "models" / "emotion_classifier_goemotions_improved.pkl"
OUT_ENSEMBLE = ROOT / "models" / "emotion_classifier_goemotions_ensemble.pkl"
OUT_LABELS = ROOT / "models" / "emotion_classifier_goemotions_labels.json"
OUT_METRICS = ROOT / "models" / "emotion_classifier_goemotions_metrics.json"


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


def make_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    max_features=50_000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=40_000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def make_svc_pipe() -> Pipeline:
    base = LinearSVC(C=1.0, class_weight="balanced", max_iter=8000, dual="auto")
    return Pipeline(
        [
            ("features", make_vectorizer()),
            ("clf", CalibratedClassifierCV(base, cv=3)),
        ]
    )


def make_ensemble_pipe() -> Pipeline:
    lr = LogisticRegression(
        C=5.0,
        max_iter=3000,
        class_weight="balanced",
        solver="lbfgs",
    )
    svc = CalibratedClassifierCV(
        LinearSVC(C=1.0, class_weight="balanced", max_iter=8000, dual="auto"),
        cv=3,
    )
    return Pipeline(
        [
            ("features", make_vectorizer()),
            (
                "clf",
                VotingClassifier(
                    estimators=[("lr", lr), ("svc", svc)],
                    voting="soft",
                    n_jobs=-1,
                ),
            ),
        ]
    )


def evaluate(pipe, x, y, split_name: str) -> dict:
    pred = pipe.predict(x)
    metrics = {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
    }
    print(f"\n=== {split_name} ===")
    print(f"Accuracy:    {metrics['accuracy']:.4f}")
    print(f"Macro F1:    {metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--ensemble",
        action="store_true",
        help="Also train soft-voting LR+SVC ensemble (slower, often slightly better).",
    )
    args = p.parse_args()

    emotions = load_emotions(DATA_DIR / "emotions.txt")
    x_train, y_train = load_split(DATA_DIR / "train.tsv", emotions, True)
    x_dev, y_dev = load_split(DATA_DIR / "dev.tsv", emotions, True)
    x_test, y_test = load_split(DATA_DIR / "test.tsv", emotions, True)
    print(f"train={len(x_train)}  dev={len(x_dev)}  test={len(x_test)}  classes={len(emotions)}")

    all_metrics: dict = {}

    print("\nTraining improved LinearSVC (word+char TF-IDF)...")
    t0 = time.time()
    svc_pipe = make_svc_pipe()
    svc_pipe.fit(x_train, y_train)
    print(f"Fitted in {time.time() - t0:.1f}s")
    all_metrics["improved_svc"] = {
        "dev": evaluate(svc_pipe, x_dev, y_dev, "Improved SVC — Dev"),
        "test": evaluate(svc_pipe, x_test, y_test, "Improved SVC — Test"),
    }
    print(classification_report(y_test, svc_pipe.predict(x_test), zero_division=0))

    OUT_SVC.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(svc_pipe, OUT_SVC)
    print(f"Saved: {OUT_SVC}")
    OUT_LABELS.write_text(json.dumps(list(svc_pipe.classes_), indent=2))

    if args.ensemble:
        print("\nTraining soft-voting ensemble (LR + SVC)...")
        t0 = time.time()
        ens = make_ensemble_pipe()
        ens.fit(x_train, y_train)
        print(f"Fitted in {time.time() - t0:.1f}s")
        all_metrics["ensemble"] = {
            "dev": evaluate(ens, x_dev, y_dev, "Ensemble — Dev"),
            "test": evaluate(ens, x_test, y_test, "Ensemble — Test"),
        }
        joblib.dump(ens, OUT_ENSEMBLE)
        print(f"Saved: {OUT_ENSEMBLE}")

    OUT_METRICS.write_text(json.dumps(all_metrics, indent=2))
    print(f"\nSaved metrics: {OUT_METRICS}")
    print("Restart Streamlit to load the new model.")


if __name__ == "__main__":
    main()
