"""Measure the 28-class, single-label GoEmotions text benchmark.

Run from the repository root: python scripts/benchmark_goemotions.py --split test
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA_DIR = ROOT / "data" / "goemotions"


def load_labels(data_dir: Path) -> list[str]:
    return (data_dir / "emotions.txt").read_text(encoding="utf-8").splitlines()


def load_split(data_dir: Path, split: str, *, single_label: bool = True):
    """Keep the official split order and preserve every training annotation."""
    texts, targets = [], []
    with (data_dir / f"{split}.tsv").open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source, delimiter="\t", quoting=csv.QUOTE_NONE)
        for text, labels, _ in reader:
            indices = [int(label) for label in labels.split(",")]
            if not single_label or len(indices) == 1:
                texts.append(text)
                targets.append(indices[0] if single_label else indices)
    return texts, np.asarray(targets) if single_label else targets


def measure(gold, predictions, labels: list[str]) -> dict:
    index = np.arange(len(labels))
    report = {"examples": len(gold), "accuracy": float(accuracy_score(gold, predictions))}
    for average in ("micro", "macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            gold, predictions, labels=index, average=average, zero_division=0,
        )
        report[average] = {"precision": float(p), "recall": float(r), "f1": float(f)}
    p, r, f, n = precision_recall_fscore_support(
        gold, predictions, labels=index, zero_division=0,
    )
    report["per_class"] = {
        label: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(n[i])}
        for i, label in enumerate(labels)
    }
    confusion = confusion_matrix(gold, predictions, labels=index)
    report["confusion_matrix"] = confusion.tolist()
    report["most_confused"] = [
        {"gold": labels[row], "prediction": labels[col], "count": int(count)}
        for count, row, col in sorted(
            ((confusion[row, col], row, col) for row, col in np.ndindex(confusion.shape) if row != col),
            reverse=True,
        )[:10]
        if count
    ]
    return report


def rank_predictions(model, texts, labels):
    scores = model.predict_proba(texts)
    class_ids = {label: i for i, label in enumerate(labels)}
    label_indices = np.asarray([class_ids[label] for label in model.classes_])
    order = np.argsort(-scores, axis=1, kind="stable")
    return label_indices[order], scores.max(axis=1)


def select_threshold(confidence, correct, target):
    """Maximize dev coverage subject to the requested accuracy on accepted predictions."""
    order = np.argsort(-confidence, kind="stable")
    ranked = confidence[order]
    # Add or remove tied scores together, as the inference rule uses >=.
    eligible = np.flatnonzero(np.r_[ranked[:-1] != ranked[1:], True])
    accuracy = np.cumsum(correct[order])[eligible] / (eligible + 1)
    valid = eligible[accuracy >= target]
    if not valid.size:
        raise ValueError(f"No confidence threshold reached {target:.1%} accuracy on dev.")
    return float(ranked[valid[-1]])


def selective_result(confidence, correct, threshold):
    accepted = confidence >= threshold
    count = int(accepted.sum())
    correct_count = int(correct[accepted].sum())
    return {
        "threshold": threshold,
        "accepted": count,
        "abstained": int(accepted.size - count),
        "correct": correct_count,
        "coverage": float(count / accepted.size),
        "accuracy": float(correct_count / count) if count else None,
    }


def selective_metrics(gold, predictions, confidence, labels, threshold):
    result = selective_result(confidence, predictions == gold, threshold)
    accepted = confidence >= threshold
    result["accepted_metrics"] = (
        measure(gold[accepted], predictions[accepted], labels) if result["accepted"] else None
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="minilm", help="minilm, roberta, or an existing sklearn model ID")
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--min-dev-accuracy", type=float, metavar="TARGET",
                        help="Choose a confidence cutoff on dev before scoring selective accuracy.")
    parser.add_argument("--confusion-csv", type=Path, help="Write the full raw-count confusion matrix.")
    args = parser.parse_args()
    if args.min_dev_accuracy is not None and not 0 < args.min_dev_accuracy <= 1:
        parser.error("--min-dev-accuracy must be greater than 0 and at most 1")
    labels = load_labels(DATA_DIR)
    texts, gold = load_split(DATA_DIR, args.split)
    if args.model == "minilm":
        import torch
        from finetuned_emotion import FineTunedEmotionModel
        torch.set_num_threads(args.threads)
        model = FineTunedEmotionModel()
    elif args.model == "roberta":
        import torch
        from transformer_emotion import load_transformer_emotion_model
        torch.set_num_threads(args.threads)
        model = load_transformer_emotion_model()
    else:
        from model_loader import list_available_sklearn_models, load_emotion_pipeline
        if args.model not in dict(list_available_sklearn_models()):
            parser.error(f"unknown sklearn model ID: {args.model}")
        model = load_emotion_pipeline(args.model)
    threshold = None
    if args.min_dev_accuracy is not None:
        dev_texts, dev_gold = (texts, gold) if args.split == "dev" else load_split(DATA_DIR, "dev")
        dev_ranked, dev_confidence = rank_predictions(model, dev_texts, labels)
        dev_correct = dev_ranked[:, 0] == dev_gold
        threshold = select_threshold(dev_confidence, dev_correct, args.min_dev_accuracy)
        dev_result = selective_metrics(dev_gold, dev_ranked[:, 0], dev_confidence, labels, threshold)

    if threshold is not None and args.split == "dev":
        ranked, confidence = dev_ranked, dev_confidence
    else:
        ranked, confidence = rank_predictions(model, texts, labels)
    top3_hits = int(np.any(ranked[:, :3] == gold[:, None], axis=1).sum())
    report = {
        "model": args.model, "split": args.split,
        **measure(gold, ranked[:, 0], labels),
        "top_3_accuracy": float(top3_hits / gold.size),
        "top_3_correct": top3_hits,
    }
    if threshold is not None:
        report["selective"] = {
            "target_dev_accuracy": args.min_dev_accuracy,
            "dev_at_threshold": dev_result,
            **selective_metrics(gold, ranked[:, 0], confidence, labels, threshold),
        }
    if args.confusion_csv:
        with args.confusion_csv.open("w", encoding="utf-8", newline="") as matrix_file:
            writer = csv.writer(matrix_file)
            writer.writerow(["actual / predicted", *labels])
            writer.writerows([label, *row] for label, row in zip(labels, report["confusion_matrix"]))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary_keys = ("model", "split", "examples", "accuracy", "top_3_accuracy", "macro", "weighted", "selective")
    summary = {key: report[key] for key in summary_keys if key in report}
    if "selective" in summary:
        summary["selective"] = {
            key: value for key, value in report["selective"].items()
            if key not in ("dev_at_threshold", "accepted_metrics")
        }
        accepted_metrics = report["selective"]["accepted_metrics"]
        if accepted_metrics is not None:
            summary["selective"]["accepted_metrics"] = {
                key: accepted_metrics[key] for key in ("micro", "macro", "weighted")
            }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
