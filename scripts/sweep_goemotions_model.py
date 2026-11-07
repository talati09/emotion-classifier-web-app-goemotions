"""Quick sweep over vectorizer/classifier choices to see what actually moves
macro-F1 on GoEmotions dev, before committing to a final config.

Not meant to be exhaustive - just enough signal to pick a better default
than the first cut in train_goemotions_model.py.

Usage:
    cd emotion-classifier-web-app
    python scripts/sweep_goemotions_model.py
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import sys
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from train_goemotions_model import load_emotions, load_split, DATA_DIR  # noqa: E402

emotions = load_emotions(DATA_DIR / "emotions.txt")
x_train, y_train = load_split(DATA_DIR / "train.tsv", emotions, single_label_only=True)
x_dev, y_dev = load_split(DATA_DIR / "dev.tsv", emotions, single_label_only=True)

configs = [
    dict(name="baseline (C=2, maxf=30k, word 1-2gram, LR)",
         vect=dict(max_features=30_000, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
         clf=("lr", dict(C=2.0))),
    dict(name="LR C=5",
         vect=dict(max_features=30_000, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
         clf=("lr", dict(C=5.0))),
    dict(name="LR C=10, maxf=60k",
         vect=dict(max_features=60_000, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
         clf=("lr", dict(C=10.0))),
    dict(name="LR C=5, word+char_wb ngrams",
         vect=dict(max_features=60_000, ngram_range=(1, 2), min_df=2, sublinear_tf=True, analyzer="word"),
         clf=("lr", dict(C=5.0))),
    dict(name="LinearSVC (calibrated) C=1, maxf=40k",
         vect=dict(max_features=40_000, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
         clf=("svc", dict(C=1.0))),
    dict(name="SGD log_loss, maxf=40k",
         vect=dict(max_features=40_000, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
         clf=("sgd", dict())),
]


def build_clf(kind: str, params: dict):
    if kind == "lr":
        return LogisticRegression(max_iter=3000, class_weight="balanced", solver="lbfgs", **params)
    if kind == "svc":
        base = LinearSVC(class_weight="balanced", max_iter=5000, **params)
        return CalibratedClassifierCV(base, cv=3)
    if kind == "sgd":
        return SGDClassifier(loss="log_loss", class_weight="balanced", max_iter=2000, tol=1e-3, **params)
    raise ValueError(kind)


results = []
for cfg in configs:
    t0 = time.time()
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**cfg["vect"])),
        ("clf", build_clf(*cfg["clf"])),
    ])
    pipe.fit(x_train, y_train)
    pred = pipe.predict(x_dev)
    acc = accuracy_score(y_dev, pred)
    macro_f1 = f1_score(y_dev, pred, average="macro")
    dt = time.time() - t0
    results.append((cfg["name"], acc, macro_f1, dt))
    print(f"{cfg['name']:45} acc={acc:.4f}  macroF1={macro_f1:.4f}  ({dt:.1f}s)")

print("\n=== Ranked by dev macro-F1 ===")
for name, acc, f1, dt in sorted(results, key=lambda r: -r[2]):
    print(f"{name:45} acc={acc:.4f}  macroF1={f1:.4f}")
