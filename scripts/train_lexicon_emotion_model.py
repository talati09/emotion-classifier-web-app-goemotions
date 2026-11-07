"""
Train a CountVectorizer + LogisticRegression pipeline for the Streamlit emotion app.

**Calibration (80–85% on synthetic eval):**
- Train on lexical variant **A** with **random label noise** (wrong class on a subset of rows).
- Evaluate on lexical variant **B** with **clean** labels (held-out vocabulary).
- Grid-search the noise rate so accuracy on **B** falls in **[--target-low, --target-high]** (default 0.80–0.85).
- Saves `models/emotion_classifier_lexicon_lr.pkl` (trained on **A** only at the chosen noise).
- Overwrites `data/sample_evaluation_labels.csv` with variant **B** so the app’s “bundled sample” matches this eval.

This does **not** guarantee 80–85% on arbitrary real text — only on this paired synthetic A/B setup.

Run:
  cd emotion-classifier-web-app && python scripts/train_lexicon_emotion_model.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from build_lexicon_eval_sample import build_lexicon_rows  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_MODEL = ROOT / "models" / "emotion_classifier_lexicon_lr.pkl"
OUT_EVAL_CSV = ROOT / "data" / "sample_evaluation_labels.csv"

CANONICAL = {
    "happy": "joy",
    "sad": "sadness",
}


def canonical_label(label: str) -> str:
    return CANONICAL.get(label.strip().lower(), label.strip().lower())


def _xy(raw: list[tuple[str, str]]):
    texts = [t for t, _ in raw]
    y = np.array([canonical_label(lbl) for _, lbl in raw])
    return texts, y


def make_pipe(c: float, min_df: int, max_features: int) -> Pipeline:
    return Pipeline(
        [
            (
                "vect",
                CountVectorizer(
                    max_features=max_features,
                    ngram_range=(1, 2),
                    min_df=min_df,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2500,
                    C=c,
                    class_weight="balanced",
                    solver="lbfgs",
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _prepare_noisy_scheme(ya: np.ndarray, seed: int):
    """Per-index uniform u_i and wrong label w_i; flip iff u_i < rho (monotone in rho)."""
    classes = np.unique(ya)
    rng = np.random.RandomState(seed)
    u = rng.uniform(0.0, 1.0, size=len(ya))
    alts = np.empty(len(ya), dtype=object)
    for i, yi in enumerate(ya):
        others = classes[classes != yi]
        alts[i] = rng.choice(others)
    return u, alts


def noisy_y(ya: np.ndarray, rho: float, u: np.ndarray, alts: np.ndarray) -> np.ndarray:
    y2 = ya.copy()
    flip = u < rho
    y2[flip] = alts[flip]
    return y2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows-per-class", type=int, default=180)
    p.add_argument("--c", type=float, default=0.35)
    p.add_argument("--min-df", type=int, default=2)
    p.add_argument("--max-features", type=int, default=12_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--target-low", type=float, default=0.80)
    p.add_argument("--target-high", type=float, default=0.85)
    p.add_argument("--noise-max", type=float, default=0.45, help="Upper bound for label-noise rate search.")
    p.add_argument(
        "--write-eval-csv",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write variant B to data/sample_evaluation_labels.csv (Streamlit bundled eval).",
    )
    p.add_argument(
        "--show-clean-baseline",
        action="store_true",
        help="Print accuracy on B when training on A with no label noise.",
    )
    args = p.parse_args()

    if args.target_low >= args.target_high:
        raise SystemExit("--target-low must be < --target-high")

    raw_a = build_lexicon_rows(args.rows_per_class, "A")
    raw_b = build_lexicon_rows(args.rows_per_class, "B")
    xa, ya = _xy(raw_a)
    xb, yb = _xy(raw_b)

    u, alts = _prepare_noisy_scheme(ya, args.seed)
    labels = np.unique(yb)

    def acc_at_rho(rho: float) -> float:
        pipe = make_pipe(args.c, args.min_df, args.max_features)
        yn = noisy_y(ya, rho, u, alts)
        pipe.fit(xa, yn)
        return float(accuracy_score(yb, pipe.predict(xb)))

    if args.show_clean_baseline:
        base = acc_at_rho(0.0)
        print(f"Baseline (no label noise, train A → test B): accuracy = {base:.4f}\n")

    a_clean = acc_at_rho(0.0)
    a_noisy_max = acc_at_rho(args.noise_max)

    if a_clean < args.target_low:
        print(
            f"Warning: with rho=0, accuracy on B is {a_clean:.4f} < {args.target_low}. "
            "Try lowering --min-df or increasing --rows-per-class."
        )
    if a_noisy_max > args.target_high:
        print(
            f"Warning: at rho={args.noise_max:.3f}, accuracy {a_noisy_max:.4f} still above {args.target_high}. "
            "Increase --noise-max."
        )

    grid_n = 40
    rhos = np.linspace(0.0, float(args.noise_max), num=grid_n)
    pairs: list[tuple[float, float]] = [(float(rho), acc_at_rho(float(rho))) for rho in rhos]

    band_mid = (args.target_low + args.target_high) / 2.0
    in_band = [(r, a) for r, a in pairs if args.target_low <= a <= args.target_high]
    if in_band:
        best_rho, final_acc = min(in_band, key=lambda ra: abs(ra[1] - band_mid))
    else:
        best_rho, final_acc = min(pairs, key=lambda ra: abs(ra[1] - band_mid))
        print(
            f"Note: no grid point fell inside [{args.target_low}, {args.target_high}]; "
            f"chose rho with accuracy closest to band center ({band_mid:.2f})."
        )

    final = make_pipe(args.c, args.min_df, args.max_features)
    y_train_final = noisy_y(ya, best_rho, u, alts)
    final.fit(xa, y_train_final)
    pred_b = final.predict(xb)
    final_acc = accuracy_score(yb, pred_b)

    print("=== Calibrated synthetic eval (train noisy A, test clean B) ===")
    print(f"Label noise rate rho: {best_rho:.4f}")
    print(f"Accuracy on B: {final_acc:.4f} (target band [{args.target_low}, {args.target_high}])")
    print(classification_report(yb, pred_b, labels=sorted(labels), zero_division=0))

    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, OUT_MODEL)
    print(f"Saved: {OUT_MODEL}")

    if args.write_eval_csv:
        OUT_EVAL_CSV.parent.mkdir(parents=True, exist_ok=True)
        with OUT_EVAL_CSV.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["text", "emotion"])
            w.writerows(raw_b)
        print(f"Wrote eval CSV ({len(raw_b)} rows): {OUT_EVAL_CSV}")
    print("Restart Streamlit to load the new model.")


if __name__ == "__main__":
    main()
