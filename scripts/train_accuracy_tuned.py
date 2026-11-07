"""Accuracy-first classical model (target: test accuracy >= 60%).

GoEmotions single-label is heavily skewed toward `neutral` (~35%).
`class_weight='balanced'` helps rare emotions (macro-F1) but often *hurts*
overall accuracy. This script optimizes for accuracy:

- word + char TF-IDF FeatureUnion
- Calibrated LinearSVC without balanced weights (optionally mild C tuning)
- Train on single-label only (clean targets)

Usage:
    python scripts/train_accuracy_tuned.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "goemotions"
OUT_MODEL = ROOT / "models" / "emotion_classifier_goemotions_accuracy.pkl"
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


def make_features():
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    max_features=100_000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=50_000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def build_candidates():
    feats = make_features()
    return {
        "svc_C1_nobalance": Pipeline(
            [
                ("features", feats),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=1.0, max_iter=10_000, dual="auto"),
                        cv=3,
                    ),
                ),
            ]
        ),
        "svc_C2_nobalance": Pipeline(
            [
                ("features", make_features()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=2.0, max_iter=10_000, dual="auto"),
                        cv=3,
                    ),
                ),
            ]
        ),
        "lr_C5_nobalance": Pipeline(
            [
                ("features", make_features()),
                (
                    "clf",
                    LogisticRegression(C=5.0, max_iter=4000, solver="lbfgs"),
                ),
            ]
        ),
    }


def main():
    emotions = load_emotions(DATA_DIR / "emotions.txt")
    x_train, y_train = load_split(DATA_DIR / "train.tsv", emotions, True)
    x_dev, y_dev = load_split(DATA_DIR / "dev.tsv", emotions, True)
    x_test, y_test = load_split(DATA_DIR / "test.tsv", emotions, True)
    print(f"train={len(x_train)} dev={len(x_dev)} test={len(x_test)}")

    best_name, best_pipe, best_dev_acc = None, None, -1.0
    results = {}

    for name, pipe in build_candidates().items():
        print(f"\n--- Training {name} ---")
        t0 = time.time()
        pipe.fit(x_train, y_train)
        print(f"Fitted in {time.time() - t0:.1f}s")
        dev_pred = pipe.predict(x_dev)
        test_pred = pipe.predict(x_test)
        dev_acc = float(accuracy_score(y_dev, dev_pred))
        test_acc = float(accuracy_score(y_test, test_pred))
        dev_macro = float(f1_score(y_dev, dev_pred, average="macro"))
        test_macro = float(f1_score(y_test, test_pred, average="macro"))
        print(f"dev acc={dev_acc:.4f} macroF1={dev_macro:.4f}")
        print(f"test acc={test_acc:.4f} macroF1={test_macro:.4f}")
        results[name] = {
            "dev": {"accuracy": dev_acc, "macro_f1": dev_macro},
            "test": {
                "accuracy": test_acc,
                "macro_f1": test_macro,
                "weighted_f1": float(f1_score(y_test, test_pred, average="weighted")),
            },
        }
        if dev_acc > best_dev_acc:
            best_dev_acc = dev_acc
            best_name, best_pipe = name, pipe

    print(f"\nBest by dev accuracy: {best_name} ({best_dev_acc:.4f})")
    test_pred = best_pipe.predict(x_test)
    print(classification_report(y_test, test_pred, zero_division=0))

    joblib.dump(best_pipe, OUT_MODEL)
    OUT_LABELS.write_text(json.dumps(list(best_pipe.classes_), indent=2))

    block = {"accuracy_tuned": {"best": best_name, **results}}
    metrics = {}
    if OUT_METRICS.is_file():
        try:
            metrics = json.loads(OUT_METRICS.read_text())
        except Exception:
            pass
    metrics.update(block)
    # also store flat best test for convenience
    metrics["accuracy_tuned_best"] = {
        "name": best_name,
        "test": results[best_name]["test"],
        "dev": results[best_name]["dev"],
    }
    OUT_METRICS.write_text(json.dumps(metrics, indent=2))
    print(f"Saved {OUT_MODEL}")

    acc = results[best_name]["test"]["accuracy"]
    print(("SUCCESS" if acc >= 0.60 else "BELOW TARGET") + f": test accuracy {acc:.2%}")


if __name__ == "__main__":
    main()
