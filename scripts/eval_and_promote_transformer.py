"""Evaluate SamLowe/roberta-base-go_emotions on our single-label test split.

If test accuracy >= 60%, write a small marker JSON so the app prefers
the transformer path by default.

Usage:
    python scripts/eval_and_promote_transformer.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "goemotions"
OUT_METRICS = ROOT / "models" / "emotion_classifier_goemotions_metrics.json"
OUT_PROMOTE = ROOT / "models" / "prefer_transformer.json"
HF_MODEL = "SamLowe/roberta-base-go_emotions"
BATCH = 16


def load_emotions(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_single_label(path: Path, emotions: list[str]):
    texts, labels = [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            text, label_ids = parts[0], parts[1].split(",")
            if len(label_ids) != 1:
                continue
            texts.append(text)
            labels.append(emotions[int(label_ids[0])])
    return texts, np.array(labels)


def main():
    from transformers import pipeline

    emotions = load_emotions(DATA_DIR / "emotions.txt")
    x_test, y_test = load_single_label(DATA_DIR / "test.tsv", emotions)
    print(f"Test single-label examples: {len(x_test)}")
    print(f"Loading {HF_MODEL} (first run downloads weights)...")

    clf = pipeline(
        "text-classification",
        model=HF_MODEL,
        top_k=None,
        truncation=True,
        max_length=128,
        device=-1,
    )

    preds = []
    t0 = time.time()
    for i in tqdm(range(0, len(x_test), BATCH), desc="predict"):
        batch = x_test[i : i + BATCH]
        outs = clf(batch)
        for row in outs:
            # row: list[{label, score}] — pick highest score as single-label
            best = max(row, key=lambda r: r["score"])
            preds.append(best["label"])
    dt = time.time() - t0
    preds = np.array(preds)

    acc = float(accuracy_score(y_test, preds))
    macro = float(f1_score(y_test, preds, average="macro"))
    weighted = float(f1_score(y_test, preds, average="weighted"))
    print(f"\n=== Transformer test ({dt:.1f}s) ===")
    print(f"Accuracy:    {acc:.4f}")
    print(f"Macro F1:    {macro:.4f}")
    print(f"Weighted F1: {weighted:.4f}")
    print(classification_report(y_test, preds, zero_division=0))

    block = {
        "transformer_roberta_go_emotions": {
            "model_id": HF_MODEL,
            "test": {
                "accuracy": acc,
                "macro_f1": macro,
                "weighted_f1": weighted,
            },
        }
    }
    metrics = {}
    if OUT_METRICS.is_file():
        try:
            metrics = json.loads(OUT_METRICS.read_text())
        except Exception:
            metrics = {}
    metrics.update(block)
    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.write_text(json.dumps(metrics, indent=2))

    promote = {
        "prefer_transformer": acc >= 0.60,
        "model_id": HF_MODEL,
        "test_accuracy": acc,
        "test_macro_f1": macro,
        "reason": "Auto-promoted because test accuracy >= 60%"
        if acc >= 0.60
        else "Below 60%; keep sklearn as default",
    }
    OUT_PROMOTE.write_text(json.dumps(promote, indent=2))
    print(f"\nWrote {OUT_PROMOTE}")
    if acc >= 0.60:
        print(f"SUCCESS: {acc:.2%} >= 60% — app will prefer transformer when available.")
    else:
        print(f"BELOW TARGET: {acc:.2%}")


if __name__ == "__main__":
    main()
