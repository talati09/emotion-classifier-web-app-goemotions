"""
Offline evaluation for the active emotion classifier: metrics + ROC / confusion matrix plots.
Expects a CSV with text and label columns (column names are configurable).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

_APP_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = _APP_ROOT / "data" / "sample_evaluation_labels.csv"

DEFAULT_SYNONYMS = {
    "happy": "joy",
    "sad": "sadness",
}


def _load_pipeline():
    try:
        from model_loader import load_best_available

        return load_best_available()[1]
    except FileNotFoundError:
        return None


def _normalize_label(s: str) -> str:
    return str(s).strip().lower()


def _apply_synonyms(label: str, synonyms: dict[str, str]) -> str:
    return synonyms.get(label, label)


def _build_roc_figure(y_true_idx: np.ndarray, y_proba: np.ndarray, class_names: np.ndarray):
    """Multiclass one-vs-rest ROC curves (one line per class)."""
    n_classes = len(class_names)
    fig = go.Figure()
    aucs = []
    for i in range(n_classes):
        y_true_bin = (y_true_idx == i).astype(int)
        if y_true_bin.sum() == 0 or y_true_bin.sum() == len(y_true_bin):
            continue
        fpr, tpr, _ = roc_curve(y_true_bin, y_proba[:, i])
        auc_i = auc(fpr, tpr) if len(fpr) > 1 else float("nan")
        aucs.append((class_names[i], auc_i))
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{class_names[i]} (AUC={auc_i:.3f})",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Chance",
            line=dict(dash="dash", color="gray"),
        )
    )
    fig.update_layout(
        title="ROC curves (one-vs-rest)",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        width=None,
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=-0.35, xanchor="center", x=0.5),
    )
    return fig, aucs


def _build_pr_figure(y_true_idx: np.ndarray, y_proba: np.ndarray, class_names: np.ndarray):
    """Per-class precision–recall curves (from predicted scores)."""
    fig = go.Figure()
    for i in range(len(class_names)):
        y_true_bin = (y_true_idx == i).astype(int)
        if y_true_bin.sum() == 0:
            continue
        scores = y_proba[:, i]
        order = np.argsort(-scores)
        y_sorted = y_true_bin[order]
        tp = np.cumsum(y_sorted)
        fp = np.cumsum(1 - y_sorted)
        rec = tp / max(y_true_bin.sum(), 1)
        prec = tp / np.maximum(tp + fp, 1)
        fig.add_trace(
            go.Scatter(
                x=rec,
                y=prec,
                mode="lines",
                name=str(class_names[i]),
            )
        )
    fig.update_layout(
        title="Precision–recall curves (one-vs-rest, score-sorted)",
        xaxis_title="Recall",
        yaxis_title="Precision",
        height=480,
        legend=dict(orientation="h", yanchor="bottom", y=-0.35, xanchor="center", x=0.5),
    )
    return fig


def app():
    st.markdown(
        """
        # Model evaluation

        Upload a **labeled** CSV to score the saved classifier: accuracy, precision, recall, F1,
        multiclass ROC (one-vs-rest), confusion matrix, and precision–recall curves.
        """
    )

    pipe = _load_pipeline()
    if pipe is None:
        st.error(
            "No emotion model found under `models/`. "
            "Train with `python scripts/train_goemotions_improved.py --ensemble` "
            "or `python scripts/train_goemotions_model.py`."
        )
        return

    from model_loader import emotion_model_source

    st.caption(f"Loaded model: **{emotion_model_source(pipe)}**")

    model_classes = np.array([_normalize_label(c) for c in pipe.classes_])
    st.caption(f"Model classes ({len(model_classes)}): {', '.join(model_classes)}")

    use_sample = st.checkbox("Use bundled sample CSV (demo)", value=False)
    uploaded = None if use_sample else st.file_uploader("Upload CSV", type=["csv"])

    if use_sample:
        if not SAMPLE_CSV.is_file():
            st.warning(
                f"Sample file missing at `{SAMPLE_CSV}`. Upload your own CSV or add the sample file."
            )
            return
        df = pd.read_csv(SAMPLE_CSV)
        st.success(f"Loaded sample: {len(df)} rows")
    elif uploaded is not None:
        df = pd.read_csv(uploaded)
    else:
        st.info("Upload a CSV or enable the bundled sample to run evaluation.")
        return

    cols = list(df.columns)
    if len(cols) < 2:
        st.error("CSV must have at least two columns (text and label).")
        return

    text_col = st.selectbox("Text column", cols, index=cols.index("text") if "text" in cols else 0)
    label_col = st.selectbox(
        "Label column", [c for c in cols if c != text_col] or cols, index=0
    )
    if label_col == text_col and len(cols) > 1:
        st.error("Pick different columns for text and label.")
        return

    map_synonyms = st.checkbox(
        "Map common synonyms (happy→joy, sad→sadness) to match model labels",
        value=True,
    )

    work = df[[text_col, label_col]].copy()
    work.columns = ["text", "label_raw"]
    work["text"] = work["text"].astype(str).str.strip()
    work = work[work["text"].str.len() > 0]
    work["label"] = work["label_raw"].map(_normalize_label)
    if map_synonyms:
        work["label"] = work["label"].map(lambda x: _apply_synonyms(x, DEFAULT_SYNONYMS))

    before = len(work)
    work = work[work["label"].isin(model_classes)]
    dropped = before - len(work)
    if dropped:
        st.warning(
            f"Dropped **{dropped}** rows whose labels are not in the model's class list "
            "(after normalization and optional synonym mapping)."
        )
    if len(work) < 5:
        st.error("Need at least a few labeled rows that match model classes after filtering.")
        return

    X = work["text"].tolist()
    y_true = work["label"].values

    with st.spinner("Running predictions…"):
        y_proba = pipe.predict_proba(X)
        y_pred = model_classes[y_proba.argmax(axis=1)]

    class_to_idx = {c: i for i, c in enumerate(model_classes)}
    y_true_idx = np.array([class_to_idx[c] for c in y_true])

    acc = accuracy_score(y_true, y_pred)
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    # The legacy RoBERTa backend returns independent sigmoid scores.
    # Normalize for sklearn's multiclass AUC input contract.
    row_totals = y_proba.sum(axis=1, keepdims=True)
    auc_scores = np.divide(y_proba, row_totals, out=np.zeros_like(y_proba), where=row_totals > 0)
    try:
        auc_macro = roc_auc_score(
            y_true_idx, auc_scores, multi_class="ovr", average="macro", labels=np.arange(len(model_classes))
        )
    except ValueError:
        auc_macro = float("nan")
    try:
        auc_weighted = roc_auc_score(
            y_true_idx,
            y_proba,
            multi_class="ovr",
            average="weighted",
            labels=np.arange(len(model_classes)),
        )
    except ValueError:
        auc_weighted = float("nan")

    kappa = cohen_kappa_score(y_true, y_pred)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{acc:.4f}")
    m2.metric("F1 (macro)", f"{f1_m:.4f}")
    m3.metric("F1 (weighted)", f"{f1_w:.4f}")
    m4.metric("Cohen's κ", f"{kappa:.4f}")

    m5, m6, m7 = st.columns(3)
    m5.metric("ROC AUC (macro OVR)", f"{auc_macro:.4f}" if auc_macro == auc_macro else "—")
    m6.metric("ROC AUC (weighted OVR)", f"{auc_weighted:.4f}" if auc_weighted == auc_weighted else "—")
    m7.metric("Rows evaluated", len(work))

    st.subheader("Precision / recall / F1 (macro & weighted)")
    st.dataframe(
        pd.DataFrame(
            {
                "average": ["macro", "weighted"],
                "precision": [prec_m, prec_w],
                "recall": [rec_m, rec_w],
                "f1": [f1_m, f1_w],
            }
        ),
        use_container_width=True,
    )

    report = classification_report(
        y_true, y_pred, labels=model_classes, zero_division=0, output_dict=True
    )
    report_rows = []
    for k, v in report.items():
        if k in ("accuracy", "macro avg", "weighted avg"):
            continue
        if isinstance(v, dict):
            report_rows.append(
                {
                    "class": k,
                    "precision": v["precision"],
                    "recall": v["recall"],
                    "f1-score": v["f1-score"],
                    "support": v["support"],
                }
            )
    st.subheader("Per-class report")
    st.dataframe(pd.DataFrame(report_rows), use_container_width=True)

    cm = confusion_matrix(y_true, y_pred, labels=model_classes)
    cm_fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=model_classes,
            y=model_classes,
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            colorbar=dict(title="Count"),
        )
    )
    cm_fig.update_layout(
        title="Confusion matrix (rows=true, columns=predicted)",
        xaxis_title="Predicted",
        yaxis_title="True",
        height=560,
    )
    st.plotly_chart(cm_fig, use_container_width=True)

    st.subheader("ROC (one-vs-rest)")
    roc_fig, auc_list = _build_roc_figure(y_true_idx, y_proba, model_classes)
    st.plotly_chart(roc_fig, use_container_width=True)
    if auc_list:
        st.dataframe(
            pd.DataFrame(auc_list, columns=["class", "auc_ovr"]),
            use_container_width=True,
        )

    st.subheader("Precision–recall (one-vs-rest)")
    pr_fig = _build_pr_figure(y_true_idx, y_proba, model_classes)
    st.plotly_chart(pr_fig, use_container_width=True)

    with st.expander("Raw classification report (JSON-style keys)"):
        st.json(report)


if __name__ == "__main__":
    app()
