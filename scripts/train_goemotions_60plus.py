"""Push classical GoEmotions accuracy above 60%.

Strategies combined:
1. Use full train set (multi-label rows collapsed to first label) for more data
2. Stronger word+char TF-IDF (higher feature caps, 1-3 word grams)
3. Soft-voting: Calibrated LinearSVC + LogisticRegression + SGD (log_loss)
4. Optional: down-weight extreme neutral dominance via class_weight balanced

Usage:
    python scripts/train_goemotions_60plus.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "goemotions"
OUT_MODEL = ROOT / "models" / "emotion_classifier_goemotions_60plus.pkl"
OUT_LABELS = ROOT / "models" / "emotion_classifier_goemotions_labels.json"
OUT_METRICS = ROOT / "models" / "emotion_classifier_goemotions_metrics.json"


def load_emotions(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_split(path: Path, emotions: list[str], single_label_only: bool = False):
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


def make_features() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    max_features=80_000,
                    ngram_range=(1, 3),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    max_features=50_000,
                    min_df=2,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
        ]
    )


def make_pipe() -> Pipeline:
    svc = CalibratedClassifierCV(
        LinearSVC(C=0.8, class_weight="balanced", max_iter=10_000, dual="auto"),
        cv=3,
    )
    lr = LogisticRegression(
        C=4.0,
        max_iter=4000,
        class_weight="balanced",
        solver="lbfgs",
    )
    sgd = SGDClassifier(
        loss="log_loss",
        alpha=1e-5,
        class_weight="balanced",
        max_iter=3000,
        tol=1e-4,
        random_state=42,
    )
    return Pipeline(
        [
            ("features", make_features()),
            (
                "clf",
                VotingClassifier(
                    estimators=[("svc", svc), ("lr", lr), ("sgd", sgd)],
                    voting="soft",
                    weights=[2, 2, 1],
                ),
            ),
        ]
    )


def eval_split(pipe, x, y, name: str) -> dict:
    pred = pipe.predict(x)
    m = {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
    }
    print(f"\n=== {name} ===")
    print(f"Accuracy:    {m['accuracy']:.4f}")
    print(f"Macro F1:    {m['macro_f1']:.4f}")
    print(f"Weighted F1: {m['weighted_f1']:.4f}")
    return m


def main():
    emotions = load_emotions(DATA_DIR / "emotions.txt")
    # More training signal: keep multi-label rows (first label)
    x_train, y_train = load_split(DATA_DIR / "train.tsv", emotions, single_label_only=False)
    # Evaluate on single-label only (fair, matches app UI)
    x_dev, y_dev = load_split(DATA_DIR / "dev.tsv", emotions, single_label_only=True)
    x_test, y_test = load_split(DATA_DIR / "test.tsv", emotions, single_label_only=True)

    print(
        f"train(all)={len(x_train)}  "
        f"dev(single)={len(x_dev)}  test(single)={len(x_test)}  classes={len(emotions)}"
    )

    print("\nTraining 60+ ensemble (word+char, SVC+LR+SGD)...")
    t0 = time.time()
    pipe = make_pipe()
    pipe.fit(x_train, y_train)
    print(f"Fitted in {time.time() - t0:.1f}s")

    metrics = {
        "goemotions_60plus": {
            "dev": eval_split(pipe, x_dev, y_dev, "60plus — Dev (single-label)"),
            "test": eval_split(pipe, x_test, y_test, "60plus — Test (single-label)"),
        }
    }
    print(classification_report(y_test, pipe.predict(x_test), zero_division=0))

    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, OUT_MODEL)
    OUT_LABELS.write_text(json.dumps(list(pipe.classes_), indent=2))

    # Merge into existing metrics file if present
    if OUT_METRICS.is_file():
        try:
            prev = json.loads(OUT_METRICS.read_text())
            prev.update(metrics)
            metrics = prev
        except Exception:
            pass
    OUT_METRICS.write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved model: {OUT_MODEL}")
    print(f"Saved metrics: {OUT_METRICS}")

    acc = metrics["goemotions_60plus"]["test"]["accuracy"]
    if acc >= 0.60:
        print(f"\nSUCCESS: test accuracy {acc:.2%} >= 60%")
    else:
        print(f"\nBELOW TARGET: test accuracy {acc:.2%} < 60% — try transformer script next.")


if __name__ == "__main__":
    main()
