"""Fine-tune MiniLM on the official training set and select it on dev."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from safetensors.torch import save_file
from sklearn.metrics import f1_score
from scipy.special import logsumexp
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.benchmark_goemotions import DATA_DIR, load_labels, load_split, measure
from finetuned_emotion import MODEL_DIR, blend_logits, classical_scores, classify_hidden

BASE = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_LENGTH = 64
BATCH_SIZE = 96
SEED = 16
EPOCHS = 4


def batches(tokens, training):
    order = np.random.permutation(len(tokens)) if training else np.arange(len(tokens))
    result = []
    for start in range(0, len(order), 2048):
        bucket = sorted(order[start:start + 2048], key=lambda i: len(tokens[i]))
        result.extend(bucket[i:i + BATCH_SIZE] for i in range(0, len(bucket), BATCH_SIZE))
    if training:
        random.shuffle(result)
    return result


def score(encoder, head, tokenizer, tokens, indices):
    packed = tokenizer.pad({"input_ids": [tokens[i] for i in indices]}, return_tensors="pt")
    return classify_hidden(encoder, head, packed.to(encoder.device))


def validation_logits(encoder, head, tokenizer, tokens, label_count):
    result = np.empty((len(tokens), label_count), dtype=np.float32)
    encoder.eval()
    head.eval()
    with torch.inference_mode():
        for indices in batches(tokens, False):
            result[indices] = score(encoder, head, tokenizer, tokens, indices).cpu().numpy()
    return result


def tune_scores(logits, gold, label_prior, neutral_label):
    """Choose a frequency correction on dev, then fit a global temperature."""
    log_prior = np.log(label_prior)
    label_ids = np.arange(len(log_prior))
    best = (-np.inf, -np.inf, -np.inf)
    offsets = np.zeros(len(log_prior), dtype=np.float32)
    selection = {}
    for frequency_weight in (0.0, -0.04, 0.04, -0.08, 0.08, -0.12, 0.12, -0.16, 0.16, -0.22, 0.22):
        for neutral_shift in (0.0, -0.10, 0.10, -0.20, 0.20, -0.30, 0.30):
            candidate = (frequency_weight * log_prior).copy()
            candidate[neutral_label] += neutral_shift
            predicted = (logits + candidate).argmax(axis=1)
            acc = float((predicted == gold).mean())
            macro = float(f1_score(gold, predicted, labels=label_ids, average="macro", zero_division=0))
            rank = ((acc + macro) / 2, macro, acc)
            if rank > best:
                best = rank
                offsets = candidate
                selection = {"frequency_weight": frequency_weight, "neutral_shift": neutral_shift}
    shifted = logits + offsets
    rows = np.arange(gold.size)
    def nll(temperature):
        scaled = shifted / temperature
        return float(np.mean(logsumexp(scaled, axis=1) - scaled[rows, gold]))
    temperature = min((0.65, 0.8, 1.0, 1.15, 1.3, 1.5), key=nll)
    return offsets, temperature, selection


def save_checkpoint(output, encoder, head, tokenizer, labels, epoch, checkpoint_weights, decision):
    offsets, temperature, blend, selection = decision
    output.mkdir(parents=True, exist_ok=True)
    encoder.save_pretrained(output)
    tokenizer.save_pretrained(output)
    save_file({k: v.detach().cpu() for k, v in head.state_dict().items()}, str(output / "head.safetensors"))
    config = {
        "base_checkpoint": BASE,
        "base_revision": REVISION,
        "labels": labels,
        "max_length": MAX_LENGTH,
        "epoch": epoch,
        "checkpoint_weights": checkpoint_weights,
        "classical_blend": blend,
        "score_offsets": offsets.tolist(),
        "temperature": temperature,
        **selection,
    }
    (output / "emotion_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def collect_classical_scores(texts, labels):
    from model_loader import list_available_sklearn_models, load_emotion_pipeline

    candidates = {
        ("goemotions", None),
        ("goemotions-ensemble", None),
        ("goemotions-ensemble", "lr"),
        ("goemotions-improved", None),
    }
    available = dict(list_available_sklearn_models())
    scores = {}
    for name, member in sorted(candidates, key=lambda row: (row[0], row[1] or "")):
        if name in available:
            scores[name, member] = classical_scores(load_emotion_pipeline(name), member, texts, labels)
    return scores


def select_decision(logits, gold, labels, label_prior, classical):
    offsets, temperature, selection = tune_scores(logits, gold, label_prior, labels.index("neutral"))
    ranked = (-np.inf, -np.inf, -np.inf)
    decision = None
    for name, member, mixing, temperatures in [
        (None, None, (0.0,), (temperature,)),
        *((name, member, (0.10, 0.2, 0.3), (1.1, 1.3)) for name, member in classical),
    ]:
        for t in temperatures:
            base = (logits + offsets) / t
            for weight in mixing:
                scores = blend_logits(base, weight, classical[name, member]) if name else base
                predicted = scores.argmax(1)
                acc = float((predicted == gold).mean())
                f1 = float(f1_score(gold, predicted, labels=np.arange(len(labels)), average="macro", zero_division=0))
                rank = ((acc + f1) / 2, f1, acc)
                if rank > ranked:
                    ranked = rank
                    blend = {"model": name, "member": member, "weight": weight} if name else None
                    decision = (offsets, t, blend, selection)
    return ranked, decision


def snapshot(encoder, head):
    return (
        {name: value.detach().cpu().clone() for name, value in encoder.state_dict().items()},
        {name: value.detach().cpu().clone() for name, value in head.state_dict().items()},
    )


def load_average(encoder, head, snapshots, plan):
    """Average weights from the same training run before scoring on dev."""
    for component, model in enumerate((encoder, head)):
        model.load_state_dict({
            name: sum(weight * snapshots[epoch][component][name] for epoch, weight in plan)
            for name in model.state_dict()
        })


def select_checkpoint(encoder, head, tokenizer, tokens, labels, gold, label_prior, snapshots, classical):
    plans = [[(epoch, 1.0)] for epoch in snapshots]
    plans += [[(2, 0.5), (3, 0.5)], [(2, 0.25), (3, 0.75)]]
    if 4 in snapshots:
        plans += [[(2, 0.25), (3, 0.5), (4, 0.25)], [(3, 0.5), (4, 0.5)]]
    best = ((-np.inf, -np.inf, -np.inf), None, None)
    for plan in plans:
        load_average(encoder, head, snapshots, plan)
        logits = validation_logits(encoder, head, tokenizer, tokens, len(labels))
        rank, decision = select_decision(logits, gold, labels, label_prior, classical)
        print(f"checkpoint={plan} dev accuracy={rank[2]:.4f} macro-F1={rank[1]:.4f} blend={decision[2]}", flush=True)
        if rank > best[0]:
            best = (rank, plan, decision)
    rank, plan, decision = best
    load_average(encoder, head, snapshots, plan)
    return plan, decision, rank


def train(args):
    labels = load_labels(DATA_DIR)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION, local_files_only=args.offline)
    encoder = AutoModel.from_pretrained(BASE, revision=REVISION, local_files_only=args.offline).to(args.device)
    train_texts, annotations = load_split(DATA_DIR, "train", single_label=False)
    dev_texts, gold = load_split(DATA_DIR, "dev")
    train_tokens = tokenizer(train_texts, truncation=True, max_length=MAX_LENGTH)["input_ids"]
    dev_tokens = tokenizer(dev_texts, truncation=True, max_length=MAX_LENGTH)["input_ids"]
    targets = torch.zeros(len(train_tokens), len(labels))
    for row, indices in enumerate(annotations):
        targets[row, indices] = 1
    prior = targets.mean(0)
    linear = torch.nn.Linear(encoder.config.hidden_size, len(labels))
    with torch.no_grad():
        linear.bias.copy_(torch.logit(prior))
    head = torch.nn.Sequential(torch.nn.Dropout(0.12), linear).to(args.device)
    parameters = list(encoder.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW([
        {"params": encoder.parameters(), "lr": 6e-5},
        {"params": head.parameters(), "lr": 5e-4},
    ], weight_decay=0.01)
    steps = len(batches(train_tokens, True))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min(1, (i + 1) / 35) * max(0.25, 1 - i / (EPOCHS * steps)),
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best = -np.inf
    snapshots = {}
    for epoch in range(1, EPOCHS + 1):
        start = time.monotonic()
        encoder.train()
        head.train()
        for step, indices in enumerate(batches(train_tokens, True), start=1):
            optimizer.zero_grad(set_to_none=True)
            logits = score(encoder, head, tokenizer, train_tokens, indices)
            loss = loss_fn(logits, targets[indices].to(encoder.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            scheduler.step()
            if step % 100 == 0:
                print(f"epoch={epoch} step={step}/{steps} loss={loss.item():.4f}", flush=True)
        logits = validation_logits(encoder, head, tokenizer, dev_tokens, len(labels))
        predictions = logits.argmax(1)
        report = measure(gold, predictions, labels)
        acc, macro = report["accuracy"], report["macro"]["f1"]
        rank = (acc + macro) / 2
        print(f"epoch={epoch} dev accuracy={acc:.4f} macro-F1={macro:.4f} seconds={time.monotonic()-start:.1f}")
        if epoch in (2, 3) or (epoch == 4 and rank > best):
            snapshots[epoch] = snapshot(encoder, linear)
        best = max(best, rank)
    plan, decision, rank = select_checkpoint(
        encoder, linear, tokenizer, dev_tokens, labels, gold, prior.numpy(),
        snapshots, collect_classical_scores(dev_texts, labels),
    )
    save_checkpoint(
        args.output, encoder, linear, tokenizer, labels,
        max(epoch for epoch, _ in plan), plan, decision,
    )
    print(f"Saved {args.output}: dev accuracy={rank[2]:.4f}, macro-F1={rank[1]:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODEL_DIR)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--offline", action="store_true")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
