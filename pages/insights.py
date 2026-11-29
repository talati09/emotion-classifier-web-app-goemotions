"""Next-level analytics: batch emotion scan, mood report, multi-emotion view,
and sentiment drift / escalation detection."""

from __future__ import annotations

from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from emotion_explain import emotion_intensity, top_contributing_words, top_emotions
from model_loader import emotion_model_source, load_best_available

# Emotions that contribute to the negativity score
_NEGATIVE_EMOTIONS = {
    "anger", "annoyance", "disapproval", "disgust", "fear",
    "grief", "sadness", "disappointment", "remorse", "nervousness",
    "embarrassment", "shame", "confusion",
}

# Reuse emoji map from classifier module when possible
try:
    from pages.emotionClassifier import _EMOJI, _FALLBACK_EMOJI
except Exception:
    _EMOJI = {}
    _FALLBACK_EMOJI = "🙂"


def _get_pipe():
    if "insights_pipe" not in st.session_state:
        _, st.session_state.insights_pipe = load_best_available()
    return st.session_state.insights_pipe



def app():
    st.markdown(
        """
        # Emotion Insights Lab

        Batch-analyze many texts at once, see secondary emotions, and get a
        simple **mood report** — useful for journals, support tickets, or demos.
        """
    )
    pipe = _get_pipe()
    st.caption(f"Active model: `{emotion_model_source(pipe)}` · {len(pipe.classes_)} classes")

    tab_batch, tab_live, tab_report, tab_escalation = st.tabs(
        ["Batch CSV / paste", "Live multi-emotion", "Session mood report", "🚨 Escalation Detector"]
    )

    with tab_batch:
        _batch_tab(pipe)

    with tab_live:
        _live_tab(pipe)

    with tab_report:
        _report_tab()

    with tab_escalation:
        _escalation_tab(pipe)


def _batch_tab(pipe):
    st.subheader("Batch emotion scan")
    mode = st.radio("Input", ["Paste lines", "Upload CSV"], horizontal=True)

    texts: list[str] = []
    if mode == "Paste lines":
        raw = st.text_area(
            "One text per line",
            height=180,
            placeholder="I am so grateful for your help!\nThis is frustrating and confusing.\n...",
        )
        if raw.strip():
            texts = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    else:
        up = st.file_uploader("CSV with a text column", type=["csv"])
        if up is not None:
            df_in = pd.read_csv(up)
            col = st.selectbox("Text column", list(df_in.columns))
            texts = [str(t).strip() for t in df_in[col].tolist() if str(t).strip()]

    if not texts:
        st.info("Add some texts to run a batch scan.")
        return

    st.write(f"**{len(texts)}** texts ready.")
    if not st.button("Run batch classification", type="primary"):
        return

    with st.spinner("Classifying…"):
        preds = pipe.predict(texts)
        probas = pipe.predict_proba(texts)

    rows = []
    for text, pred, proba in zip(texts, preds, probas):
        top3 = top_emotions(proba, pipe.classes_, k=3)
        rows.append(
            {
                "text": text[:200],
                "top_emotion": str(pred),
                "confidence_%": round(emotion_intensity(proba), 1),
                "2nd": f"{top3[1][0]} ({top3[1][1]*100:.0f}%)" if len(top3) > 1 else "",
                "3rd": f"{top3[2][0]} ({top3[2][1]*100:.0f}%)" if len(top3) > 2 else "",
            }
        )
    out = pd.DataFrame(rows)
    st.dataframe(out, use_container_width=True)

    counts = out["top_emotion"].value_counts().reset_index()
    counts.columns = ["emotion", "count"]
    chart = (
        alt.Chart(counts)
        .mark_bar()
        .encode(x="count", y=alt.Y("emotion", sort="-x"), color="emotion")
        .properties(title="Batch emotion distribution", height=320)
    )
    st.altair_chart(chart, use_container_width=True)

    csv = out.to_csv(index=False).encode("utf-8")
    st.download_button("Download results CSV", csv, "batch_emotions.csv", "text/csv")

    # stash for mood report
    st.session_state.batch_emotion_summary = counts


def _live_tab(pipe):
    st.subheader("Multi-emotion + why?")
    text = st.text_area(
        "Text to analyze",
        value=st.session_state.get("shared_text", ""),
        height=120,
        key="insights_live_text",
    )
    if not st.button("Analyze", type="primary") or not text.strip():
        return

    pred = pipe.predict([text])[0]
    proba = pipe.predict_proba([text])[0]
    intensity = emotion_intensity(proba)
    emoji = _EMOJI.get(str(pred).lower(), _FALLBACK_EMOJI)

    c1, c2, c3 = st.columns(3)
    c1.metric("Primary emotion", f"{str(pred).upper()} {emoji}")
    c2.metric("Confidence", f"{intensity:.1f}%")
    c3.metric("Ambiguity", "High" if intensity < 35 else ("Medium" if intensity < 55 else "Low"))

    st.progress(min(intensity / 100.0, 1.0), text=f"Emotion intensity · {intensity:.0f}%")

    top5 = top_emotions(proba, pipe.classes_, k=5)
    top_df = pd.DataFrame(top5, columns=["emotion", "probability"])
    chart = (
        alt.Chart(top_df)
        .mark_bar()
        .encode(x="probability", y=alt.Y("emotion", sort="-x"), color="emotion")
        .properties(title="Top 5 emotions (multi-signal view)")
    )
    st.altair_chart(chart, use_container_width=True)

    words = top_contributing_words(pipe, text, str(pred), top_k=10)
    st.markdown("### Why this prediction?")
    if words:
        wdf = pd.DataFrame(words, columns=["word / phrase", "contribution"])
        st.dataframe(wdf, use_container_width=True)
        st.caption("Higher contribution = stronger push toward the predicted emotion (TF-IDF × model weight).")
    else:
        st.info(
            "Word-level explanation is available for sklearn TF-IDF models. "
            "Transformer models show probabilities only."
        )

    st.session_state.shared_text = text


def _report_tab():
    st.subheader("Session mood report")
    preds = st.session_state.get("predictions") or []
    texts = st.session_state.get("texts") or []
    dates = st.session_state.get("date") or []
    probas = st.session_state.get("probas") or []

    if not preds:
        batch = st.session_state.get("batch_emotion_summary")
        if batch is not None:
            st.write("From latest batch scan:")
            st.dataframe(batch, use_container_width=True)
            return
        st.warning("No classifications yet. Use Emotion Classifier, Guided Pipeline, or Batch scan first.")
        return

    df = pd.DataFrame(
        {
            "Text": texts,
            "Emotion": preds,
            "Confidence": probas,
            "Date": dates if len(dates) == len(preds) else [None] * len(preds),
        }
    )
    st.metric("Classifications this session", len(df))
    dist = df["Emotion"].value_counts().reset_index()
    dist.columns = ["emotion", "count"]
    st.altair_chart(
        alt.Chart(dist)
        .mark_arc(innerRadius=50)
        .encode(theta="count", color="emotion", tooltip=["emotion", "count"])
        .properties(title="Your session emotion mix", height=360),
        use_container_width=True,
    )

    dominant = dist.iloc[0]["emotion"]
    avg_conf = float(np.mean(df["Confidence"])) if len(df) else 0.0
    st.success(
        f"**Mood snapshot:** Your session leans toward **{dominant}** "
        f"(avg confidence {avg_conf:.1f}%). Generated {datetime.now():%Y-%m-%d %H:%M}."
    )
    st.download_button(
        "Download session history CSV",
        df.to_csv(index=False).encode("utf-8"),
        "session_mood_report.csv",
        "text/csv",
    )



def _negativity_score(proba: np.ndarray, classes) -> float:
    """Return sum of probabilities for negative-emotion classes (0 – 1)."""
    score = 0.0
    for i, cls in enumerate(classes):
        if str(cls).lower() in _NEGATIVE_EMOTIONS:
            score += float(proba[i])
    return min(score, 1.0)


def _trend_arrow(prev: float | None, curr: float) -> str:
    if prev is None:
        return "—"
    diff = curr - prev
    if diff > 0.05:
        return "↑"
    if diff < -0.05:
        return "↓"
    return "→"


def _escalation_level(scores: list[float]) -> tuple[str, str, str]:
    """Return (level, colour, description) based on the negativity score series."""
    if len(scores) < 2:
        return "Stable", "🟢", "Not enough data to detect a trend."

    # Consecutive increases
    increases = sum(
        1 for a, b in zip(scores, scores[1:]) if b > a + 0.03
    )
    last = scores[-1]
    avg = float(np.mean(scores))

    # Rolling-window slope (last 3 entries)
    window = scores[-3:] if len(scores) >= 3 else scores
    slope = (window[-1] - window[0]) / max(len(window) - 1, 1)

    if (increases >= len(scores) - 1 or slope > 0.12) and last > 0.60:
        return "Critical", "🔴", (
            "Negativity is **sharply and consistently rising**. "
            "Immediate attention recommended."
        )
    if (increases >= len(scores) // 2 or slope > 0.06) and last > 0.40:
        return "Warning", "🟠", (
            "A **clear upward trend** in negative emotions is detected. "
            "Monitor closely."
        )
    if avg > 0.35 or last > 0.45:
        return "Watch", "🟡", (
            "Elevated but **not yet escalating** negativity. "
            "Keep an eye on further entries."
        )
    return "Stable", "🟢", "No significant escalation detected. Emotions appear balanced."


def _escalation_tab(pipe):
    st.subheader("🚨 Escalation Detector")
    st.markdown(
        """
        Paste or upload an **ordered sequence** of texts (e.g. support ticket messages,
        diary entries, chat messages) and this tool will detect whether negative emotions
        are **escalating** over time.

        > **Tip:** Order matters — put the oldest entry first, newest last.
        """
    )

    mode = st.radio("Input method", ["Paste texts", "Upload CSV"], horizontal=True, key="esc_mode")
    texts: list[str] = []

    if mode == "Paste texts":
        raw = st.text_area(
            "Paste one text per line (oldest → newest)",
            height=200,
            placeholder=(
                "I'm a bit confused about the delay.\n"
                "This is really frustrating, nobody is responding.\n"
                "I am absolutely furious — fix this NOW!"
            ),
            key="esc_paste",
        )
        if raw.strip():
            texts = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    else:
        up = st.file_uploader("CSV with a text column (rows = chronological order)", type=["csv"], key="esc_upload")
        if up is not None:
            df_in = pd.read_csv(up)
            col = st.selectbox("Text column", list(df_in.columns), key="esc_col")
            texts = [str(t).strip() for t in df_in[col].tolist() if str(t).strip()]

    if not texts:
        st.info("Add some texts above to run the escalation analysis.")
        return

    st.write(f"**{len(texts)}** texts loaded (ordered oldest → newest).")

    if not st.button("🔍 Detect Escalation", type="primary", key="esc_run"):
        return

    if len(texts) < 2:
        st.warning("Please provide at least 2 texts to detect a trend.")
        return

    with st.spinner("Analysing emotion drift…"):
        preds = pipe.predict(texts)
        probas = pipe.predict_proba(texts)

    # Build per-entry scores
    neg_scores: list[float] = []
    rows = []
    for i, (text, pred, proba) in enumerate(zip(texts, preds, probas)):
        neg = _negativity_score(proba, pipe.classes_)
        neg_scores.append(neg)
        top3 = top_emotions(proba, pipe.classes_, k=3)
        arrow = _trend_arrow(neg_scores[i - 1] if i > 0 else None, neg)
        rows.append({
            "Entry #": i + 1,
            "Text (preview)": text[:80] + ("…" if len(text) > 80 else ""),
            "Top Emotion": f"{str(pred).upper()}",
            "Confidence %": round(emotion_intensity(proba), 1),
            "Negativity Score": round(neg, 3),
            "Trend": arrow,
            "2nd": f"{top3[1][0]} ({top3[1][1]*100:.0f}%)" if len(top3) > 1 else "",
        })

    # ── Alert badge ────────────────────────────────────────────────────────
    level, badge, description = _escalation_level(neg_scores)

    alert_map = {
        "Critical": st.error,
        "Warning":  st.warning,
        "Watch":    st.warning,
        "Stable":   st.success,
    }
    alert_fn = alert_map.get(level, st.info)
    alert_fn(f"## {badge} **{level}**\n\n{description}")

    st.divider()

    # ── Metrics row ────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Negativity", f"{np.mean(neg_scores):.2f}")
    c2.metric("Peak Negativity", f"{max(neg_scores):.2f}", help="Entry with highest negativity score")
    c3.metric("Final Negativity", f"{neg_scores[-1]:.2f}")
    delta_total = neg_scores[-1] - neg_scores[0]
    c4.metric(
        "Overall Drift",
        f"{delta_total:+.2f}",
        delta=f"{'↑ rising' if delta_total > 0.05 else ('↓ falling' if delta_total < -0.05 else '→ flat')}",
    )

    st.divider()

    # ── Per-entry results table ────────────────────────────────────────────
    st.markdown("#### Entry-by-Entry Breakdown")
    result_df = pd.DataFrame(rows)

    # Colour-code the Trend column via styling
    def _style_row(row):
        colour = ""
        if row["Trend"] == "↑":
            colour = "background-color: #fef2f2; color: #991b1b"
        elif row["Trend"] == "↓":
            colour = "background-color: #f0fdf4; color: #166534"
        return [colour] * len(row)

    styled = result_df.style.apply(_style_row, axis=1)
    st.dataframe(styled, use_container_width=True, height=min(50 + 35 * len(rows), 420))

    st.divider()

    # ── Negativity drift line chart ────────────────────────────────────────
    st.markdown("#### Negativity Score Over Time")
    drift_df = pd.DataFrame({
        "Entry": list(range(1, len(neg_scores) + 1)),
        "Negativity Score": neg_scores,
        "Top Emotion": [str(p) for p in preds],
    })

    # Reference lines at 0.4 (warning) and 0.6 (critical)
    ref_lines = pd.DataFrame([
        {"y": 0.4, "label": "Warning threshold (0.4)"},
        {"y": 0.6, "label": "Critical threshold (0.6)"},
    ])

    base = alt.Chart(drift_df)
    line = (
        base.mark_line(point=True, strokeWidth=3, color="#7c3aed")
        .encode(
            x=alt.X("Entry:Q", axis=alt.Axis(tickMinStep=1), title="Entry # (oldest → newest)"),
            y=alt.Y("Negativity Score:Q", scale=alt.Scale(domain=[0, 1]), title="Negativity Score"),
            tooltip=["Entry", "Top Emotion", alt.Tooltip("Negativity Score", format=".3f")],
        )
    )
    warn_rule = (
        alt.Chart(ref_lines)
        .mark_rule(strokeDash=[6, 3])
        .encode(
            y=alt.Y("y:Q"),
            color=alt.Color(
                "label:N",
                scale=alt.Scale(
                    domain=["Warning threshold (0.4)", "Critical threshold (0.6)"],
                    range=["#f59e0b", "#ef4444"],
                ),
                legend=alt.Legend(title="Thresholds"),
            ),
        )
    )
    st.altair_chart((line + warn_rule).properties(height=320), use_container_width=True)

    # ── Stacked emotion-category area chart ───────────────────────────────
    st.markdown("#### Emotion Category Mix Over Time")
    emotion_classes = list(pipe.classes_)
    # Group into positive / negative / neutral for readability
    cat_rows = []
    for i, proba in enumerate(probas):
        pos = sum(float(proba[j]) for j, c in enumerate(emotion_classes) if c.lower() in {
            "admiration","amusement","approval","caring","excitement",
            "gratitude","happy","joy","love","optimism","pride","relief",
        })
        neg = _negativity_score(proba, emotion_classes)
        neu = max(0.0, 1.0 - pos - neg)
        cat_rows.append({"Entry": i + 1, "Category": "Positive 😊", "Score": round(pos, 3)})
        cat_rows.append({"Entry": i + 1, "Category": "Negative 😞", "Score": round(neg, 3)})
        cat_rows.append({"Entry": i + 1, "Category": "Neutral 😐",  "Score": round(neu, 3)})

    cat_df = pd.DataFrame(cat_rows)
    area_chart = (
        alt.Chart(cat_df)
        .mark_area(opacity=0.75)
        .encode(
            x=alt.X("Entry:Q", axis=alt.Axis(tickMinStep=1), title="Entry #"),
            y=alt.Y("Score:Q", stack="normalize", title="Proportion", axis=alt.Axis(format="%")),
            color=alt.Color(
                "Category:N",
                scale=alt.Scale(
                    domain=["Positive 😊", "Neutral 😐", "Negative 😞"],
                    range=["#22c55e", "#94a3b8", "#ef4444"],
                ),
            ),
            tooltip=["Entry", "Category", alt.Tooltip("Score", format=".2f")],
        )
        .properties(height=260)
    )
    st.altair_chart(area_chart, use_container_width=True)

    # ── Download ───────────────────────────────────────────────────────────
    st.divider()
    csv_out = result_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download full escalation report CSV",
        csv_out,
        file_name="escalation_report.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    app()
