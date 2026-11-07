"""Lightweight explainability helpers for the emotion classifier.

For sklearn TF-IDF pipelines: contribution ≈ tfidf(token) * coef[class, token].
Works with plain TfidfVectorizer pipelines and FeatureUnion(word+char) pipelines
(word features only — char n-grams are harder to show as readable tokens).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _get_named_steps(pipe) -> dict[str, Any]:
    return dict(pipe.named_steps) if hasattr(pipe, "named_steps") else {}


def _extract_vectorizer_and_clf(pipe):
    steps = _get_named_steps(pipe)
    if "tfidf" in steps and "clf" in steps:
        return steps["tfidf"], steps["clf"], "plain"
    if "features" in steps and "clf" in steps:
        return steps["features"], steps["clf"], "union"
    return None, None, None


def _unwrap_linear_estimator(clf):
    """Return an estimator with coef_ if possible (Voting / Calibrated unwrap)."""
    if hasattr(clf, "coef_"):
        return clf
    # CalibratedClassifierCV
    if hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
        est = clf.calibrated_classifiers_[0].estimator
        if hasattr(est, "coef_"):
            return est
    # VotingClassifier — average coefs of linear members that expose them
    if hasattr(clf, "estimators_"):
        coefs = []
        classes = None
        for est in clf.estimators_:
            inner = _unwrap_linear_estimator(est)
            if inner is not None and hasattr(inner, "coef_"):
                coefs.append(inner.coef_)
                classes = getattr(inner, "classes_", classes)
        if coefs:
            class _Avg:
                coef_ = np.mean(coefs, axis=0)
                classes_ = classes

            return _Avg()
    return None


def top_contributing_words(pipe, text: str, predicted_label: str, top_k: int = 8):
    """Return list of (token, contribution) for the predicted class.

    Empty list if the pipeline shape is not explainable.
    """
    vectorizer, clf, kind = _extract_vectorizer_and_clf(pipe)
    if vectorizer is None:
        return []

    linear = _unwrap_linear_estimator(clf)
    if linear is None or not hasattr(linear, "coef_"):
        return []

    classes = list(getattr(pipe, "classes_", getattr(linear, "classes_", [])))
    if not classes:
        return []
    try:
        class_idx = classes.index(predicted_label)
    except ValueError:
        # case mismatch
        lowered = [str(c).lower() for c in classes]
        if predicted_label.lower() not in lowered:
            return []
        class_idx = lowered.index(predicted_label.lower())

    if kind == "plain":
        X = vectorizer.transform([text])
        feature_names = np.array(vectorizer.get_feature_names_out())
        coef_row = linear.coef_[class_idx]
        # Align length if FeatureUnion-trained coef is longer — shouldn't happen for plain
        n = min(X.shape[1], coef_row.shape[0], len(feature_names))
        data = X.toarray()[0][:n]
        contrib = data * coef_row[:n]
        nz = np.where(data > 0)[0]
        if len(nz) == 0:
            return []
        order = nz[np.argsort(-contrib[nz])][:top_k]
        return [(feature_names[i], float(contrib[i])) for i in order if contrib[i] > 0]

    # FeatureUnion: explain using the word branch only
    if not hasattr(vectorizer, "transformer_list"):
        return []
    word_vect = None
    word_offset = 0
    for name, trans in vectorizer.transformer_list:
        n_feats = len(trans.get_feature_names_out())
        if name == "word":
            word_vect = trans
            break
        word_offset += n_feats
    if word_vect is None:
        return []

    Xw = word_vect.transform([text])
    feature_names = np.array(word_vect.get_feature_names_out())
    coef_row = linear.coef_[class_idx]
    n = min(Xw.shape[1], len(feature_names))
    # coef slice for word features
    end = min(word_offset + n, coef_row.shape[0])
    start = word_offset
    if end <= start:
        return []
    slice_coef = coef_row[start:end]
    data = Xw.toarray()[0][: len(slice_coef)]
    contrib = data * slice_coef
    nz = np.where(data > 0)[0]
    if len(nz) == 0:
        return []
    order = nz[np.argsort(-contrib[nz])][:top_k]
    return [(feature_names[i], float(contrib[i])) for i in order if contrib[i] > 0]


def top_emotions(proba_row, classes, k: int = 3):
    """Return top-k (label, probability) pairs from a single proba vector."""
    classes = np.asarray(classes)
    proba_row = np.asarray(proba_row).ravel()
    idx = np.argsort(-proba_row)[:k]
    return [(str(classes[i]), float(proba_row[i])) for i in idx]


def emotion_intensity(proba_row) -> float:
    """0–100 intensity from top-class probability (calibrated-ish display score)."""
    return float(np.max(proba_row) * 100)
