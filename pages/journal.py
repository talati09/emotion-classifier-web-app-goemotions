"""Emotion Journal page — persistent mood tracking backed by SQLite.

Tabs
----
1. Write & Classify  — type text, classify, auto-save to DB
2. My Mood History   — timeline, streak, charts, per-row delete
3. Mood Report       — summary paragraph + PDF download
"""

from __future__ import annotations

from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import emotion_db
from emotion_explain import emotion_intensity, top_emotions
from model_loader import emotion_model_source, load_best_available

# ── constants ─────────────────────────────────────────────────────────────────

_EMOJI = {
    "admiration": "😍", "amusement": "😂", "anger": "😠", "annoyance": "😒",
    "approval": "👍", "caring": "🤗", "confusion": "😕", "curiosity": "🤔",
    "desire": "😏", "disappointment": "😞", "disapproval": "👎", "disgust": "🤮",
    "embarrassment": "😳", "excitement": "🤩", "fear": "😨", "gratitude": "🙏",
    "grief": "😢", "happy": "🤗", "joy": "😊", "love": "😍",
    "nervousness": "😬", "neutral": "😐", "optimism": "🙂", "pride": "😌",
    "realization": "💡", "relief": "😌", "remorse": "😔", "sad": "😔",
    "sadness": "😔", "shame": "😳", "surprise": "😮",
}
_FALLBACK_EMOJI = "🙂"

_NEGATIVE_EMOTIONS = {
    "anger", "annoyance", "disapproval", "disgust", "fear",
    "grief", "sadness", "disappointment", "remorse", "nervousness",
    "embarrassment", "shame", "confusion",
}

_POSITIVE_EMOTIONS = {
    "admiration", "amusement", "approval", "caring", "excitement",
    "gratitude", "happy", "joy", "love", "optimism", "pride", "relief",
}

_PERIOD_OPTIONS = {
    "Last 7 days": 7,
    "Last 30 days": 30,
    "Last 90 days": 90,
    "All time": None,
}


# ── model loading (cached) ─────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading emotion model…")
def _load_model():
    return load_best_available()


# ── helpers ───────────────────────────────────────────────────────────────────

def _classify(text: str, model, kind: str) -> tuple[str, float, list]:
    proba = model.predict_proba([text])[0]
    pred = model.classes_[proba.argmax()]
    confidence = emotion_intensity(proba)
    top5 = top_emotions(proba, model.classes_, k=5)
    return str(pred), confidence, top5


def _pdf_report(df: pd.DataFrame, summary_text: str) -> bytes:
    """Generate a plain PDF report using fpdf2."""
    try:
        from fpdf import FPDF

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # Title
        pdf.set_font("Helvetica", "B", 18)
        pdf.cell(0, 12, "Emotion Journal — Mood Report", ln=True, align="C")
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True, align="C")
        pdf.ln(6)

        # Summary paragraph
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 9, "Summary", ln=True)
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 7, summary_text)
        pdf.ln(6)

        # Stats table header
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 9, "Emotion Distribution", ln=True)
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_fill_color(230, 230, 230)
        pdf.cell(80, 8, "Emotion", border=1, fill=True)
        pdf.cell(40, 8, "Count", border=1, fill=True)
        pdf.cell(50, 8, "Avg Confidence %", border=1, ln=True, fill=True)

        pdf.set_font("Helvetica", "", 10)
        dist = df.groupby("emotion").agg(
            count=("emotion", "count"),
            avg_conf=("confidence", "mean"),
        ).sort_values("count", ascending=False)
        for emotion, row in dist.iterrows():
            pdf.cell(80, 7, str(emotion).capitalize(), border=1)
            pdf.cell(40, 7, str(int(row["count"])), border=1)
            pdf.cell(50, 7, f"{row['avg_conf']:.1f}%", border=1, ln=True)

        pdf.ln(6)

        # Recent entries
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 9, "Recent Entries (last 20)", ln=True)
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_fill_color(230, 230, 230)
        pdf.cell(35, 8, "Date", border=1, fill=True)
        pdf.cell(100, 8, "Text (truncated)", border=1, fill=True)
        pdf.cell(35, 8, "Emotion", border=1, fill=True)
        pdf.cell(20, 8, "Conf%", border=1, ln=True, fill=True)

        pdf.set_font("Helvetica", "", 9)
        for _, r in df.head(20).iterrows():
            date_str = str(r["ts"])[:10] if "ts" in r else str(r.get("date", ""))
            text_snip = str(r["text"])[:55].replace("\n", " ")
            pdf.cell(35, 7, date_str, border=1)
            pdf.cell(100, 7, text_snip, border=1)
            pdf.cell(35, 7, str(r["emotion"]).capitalize(), border=1)
            pdf.cell(20, 7, f"{r['confidence']:.0f}%", border=1, ln=True)

        return pdf.output()
    except Exception as e:
        # Fallback: plain text bytes if fpdf2 fails
        lines = [
            "Emotion Journal — Mood Report",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            "",
            summary_text,
            "",
            f"Error generating full PDF: {e}",
        ]
        return "\n".join(lines).encode("utf-8")


# ── tab renderers ─────────────────────────────────────────────────────────────

def _write_tab(model, kind: str):
    st.subheader("✍️ Write & Classify")
    st.markdown(
        "Type how you're feeling — your entry will be classified and "
        "**automatically saved** to your journal."
    )

    with st.form("journal_write_form", clear_on_submit=True):
        text = st.text_area(
            "What's on your mind?",
            height=160,
            placeholder="Today I felt really overwhelmed by the amount of work…",
        )
        col_a, col_b = st.columns([3, 1])
        with col_a:
            share = st.checkbox("Also send to shared workspace text", value=False)
        submitted = st.form_submit_button("📖 Save to Journal", type="primary", use_container_width=True)

    if not submitted:
        return
    if not text.strip():
        st.warning("Please write something before saving.")
        return

    with st.spinner("Classifying…"):
        pred, confidence, top5 = _classify(text.strip(), model, kind)

    emoji = _EMOJI.get(pred.lower(), _FALLBACK_EMOJI)
    row_id = emotion_db.log_entry(
        text=text.strip(),
        emotion=pred,
        confidence=confidence,
        model_kind=kind,
        source="journal",
    )

    st.success(f"Saved! Entry #{row_id}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Emotion", f"{pred.upper()} {emoji}")
    c2.metric("Confidence", f"{confidence:.1f}%")
    ambiguity = "High" if confidence < 35 else ("Medium" if confidence < 55 else "Low")
    c3.metric("Ambiguity", ambiguity)

    st.progress(min(confidence / 100.0, 1.0), text=f"Emotion intensity · {confidence:.0f}%")

    top_df = pd.DataFrame(top5, columns=["emotion", "probability"])
    st.altair_chart(
        alt.Chart(top_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("probability:Q", axis=alt.Axis(format=".0%"), title="Probability"),
            y=alt.Y("emotion:N", sort="-x", title=""),
            color=alt.Color("emotion:N", legend=None),
            tooltip=["emotion", alt.Tooltip("probability", format=".1%")],
        )
        .properties(title="Top emotion signals", height=180),
        use_container_width=True,
    )

    if share:
        st.session_state.shared_text = text.strip()
        st.info("Text sent to shared workspace.")


def _history_tab():
    st.subheader("📅 My Mood History")

    period_label = st.selectbox("Show entries from", list(_PERIOD_OPTIONS.keys()), index=1)
    days = _PERIOD_OPTIONS[period_label]
    df = emotion_db.get_entries(days=days)

    if df.empty:
        st.info("No journal entries yet. Write your first entry in the 'Write & Classify' tab!")
        return

    # ── streak + quick stats ──────────────────────────────────────────────────
    streak = emotion_db.streak_days()
    total = len(df)
    dominant = df["emotion"].value_counts().idxmax()
    avg_conf = df["confidence"].mean()

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("🔥 Streak", f"{streak} day{'s' if streak != 1 else ''}")
    s2.metric("📝 Entries", total)
    s3.metric("💡 Dominant Emotion", f"{dominant.upper()} {_EMOJI.get(dominant, _FALLBACK_EMOJI)}")
    s4.metric("📊 Avg Confidence", f"{avg_conf:.1f}%")

    st.divider()

    # ── timeline chart ────────────────────────────────────────────────────────
    st.markdown("#### Emotion Timeline")
    timeline_df = df.copy()
    timeline_df["ts_str"] = timeline_df["ts"].astype(str).str[:16]

    timeline_chart = (
        alt.Chart(timeline_df)
        .mark_circle(size=90, opacity=0.85)
        .encode(
            x=alt.X("ts_str:O", title="Date & Time", sort=None,
                    axis=alt.Axis(labelAngle=-40, labelOverlap=True)),
            y=alt.Y("emotion:N", title="", sort=alt.EncodingSortField("ts_str", order="ascending")),
            color=alt.Color("emotion:N", legend=alt.Legend(title="Emotion")),
            size=alt.Size("confidence:Q", scale=alt.Scale(range=[40, 300]), legend=None),
            tooltip=["ts_str", "emotion", alt.Tooltip("confidence", format=".1f"), "text"],
        )
        .properties(height=340, title="Each dot = one journal entry  (size = confidence)")
        .interactive()
    )
    st.altair_chart(timeline_chart, use_container_width=True)

    # ── emotion distribution donut ────────────────────────────────────────────
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Emotion Distribution")
        dist_df = df["emotion"].value_counts().reset_index()
        dist_df.columns = ["emotion", "count"]
        donut = (
            alt.Chart(dist_df)
            .mark_arc(innerRadius=55, outerRadius=110)
            .encode(
                theta=alt.Theta("count:Q"),
                color=alt.Color("emotion:N", legend=alt.Legend(title="Emotion")),
                tooltip=["emotion", "count"],
            )
            .properties(height=280)
        )
        st.altair_chart(donut, use_container_width=True)

    with col_right:
        st.markdown("#### Confidence Trend")
        trend_df = df.sort_values("ts").copy()
        trend_df["entry_num"] = range(1, len(trend_df) + 1)
        trend_df["ts_str"] = trend_df["ts"].astype(str).str[:16]
        trend_chart = (
            alt.Chart(trend_df)
            .mark_line(point=True, color="#7c3aed")
            .encode(
                x=alt.X("entry_num:Q", title="Entry #"),
                y=alt.Y("confidence:Q", title="Confidence %", scale=alt.Scale(domain=[0, 100])),
                tooltip=["emotion", alt.Tooltip("confidence", format=".1f"), "ts_str"],
            )
            .properties(height=280)
        )
        st.altair_chart(trend_chart, use_container_width=True)

    st.divider()

    # ── full history table ────────────────────────────────────────────────────
    st.markdown("#### All Entries")
    display_df = df[["id", "ts", "emotion", "confidence", "source", "text"]].copy()
    display_df["ts"] = display_df["ts"].astype(str).str[:19]
    display_df["emotion"] = display_df["emotion"].str.upper()
    display_df["confidence"] = display_df["confidence"].round(1)
    display_df.columns = ["ID", "Timestamp", "Emotion", "Confidence %", "Source", "Text"]
    st.dataframe(display_df, use_container_width=True, height=320)

    # Download
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download history as CSV",
        csv,
        file_name="emotion_journal.csv",
        mime="text/csv",
    )

    # Delete
    st.divider()
    st.markdown("#### Delete an Entry")
    del_col1, del_col2 = st.columns([2, 1])
    with del_col1:
        del_id = st.number_input("Enter Entry ID to delete", min_value=1, step=1, value=1)
    with del_col2:
        st.write("")
        st.write("")
        if st.button("🗑️ Delete Entry", type="secondary"):
            emotion_db.delete_entry(int(del_id))
            st.success(f"Entry #{del_id} deleted.")
            st.rerun()

    if st.button("⚠️ Clear ALL journal entries", type="secondary"):
        emotion_db.clear_all()
        st.warning("All journal entries cleared.")
        st.rerun()


def _report_tab():
    st.subheader("📋 Mood Report")

    period_label = st.selectbox(
        "Report period", list(_PERIOD_OPTIONS.keys()), index=1, key="report_period"
    )
    days = _PERIOD_OPTIONS[period_label]
    df = emotion_db.get_entries(days=days)

    if df.empty:
        st.info("No journal entries for the selected period. Start writing to generate a report!")
        return

    total = len(df)
    dominant = df["emotion"].value_counts().idxmax()
    dominant_pct = df["emotion"].value_counts(normalize=True).iloc[0] * 100
    avg_conf = df["confidence"].mean()
    streak = emotion_db.streak_days()

    # Positive / negative breakdown
    pos_count = df["emotion"].str.lower().isin(_POSITIVE_EMOTIONS).sum()
    neg_count = df["emotion"].str.lower().isin(_NEGATIVE_EMOTIONS).sum()
    neu_count = total - pos_count - neg_count
    pos_pct = pos_count / total * 100
    neg_pct = neg_count / total * 100

    # Summary paragraph
    period_str = f"the last {days} days" if days else "all time"
    summary_text = (
        f"Over {period_str} you recorded {total} journal {'entry' if total == 1 else 'entries'}. "
        f"Your dominant emotion was {dominant.upper()} ({dominant_pct:.0f}% of entries). "
        f"Overall your mood split was {pos_pct:.0f}% positive, {neg_pct:.0f}% negative, "
        f"and {100 - pos_pct - neg_pct:.0f}% neutral. "
        f"Average model confidence across all entries was {avg_conf:.1f}%. "
        f"You are currently on a {streak}-day journaling streak."
    )

    # Display metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("Positive entries", f"{pos_pct:.0f}%", delta=None)
    m2.metric("Negative entries", f"{neg_pct:.0f}%", delta=None)
    m3.metric("Neutral entries", f"{100 - pos_pct - neg_pct:.0f}%", delta=None)

    # Mood polarity bar
    st.markdown("#### Overall Mood Polarity")
    polarity_df = pd.DataFrame({
        "Category": ["Positive 😊", "Negative 😞", "Neutral 😐"],
        "Count": [pos_count, neg_count, neu_count],
        "Color": ["#22c55e", "#ef4444", "#94a3b8"],
    })
    polarity_chart = (
        alt.Chart(polarity_df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("Category:N", title=""),
            y=alt.Y("Count:Q", title="Entries"),
            color=alt.Color("Color:N", scale=None, legend=None),
            tooltip=["Category", "Count"],
        )
        .properties(height=220)
    )
    st.altair_chart(polarity_chart, use_container_width=True)

    # Alert if mostly negative
    if neg_pct > 40:
        st.warning(
            f"⚠️ **Heads up:** {neg_pct:.0f}% of your entries in this period contain negative emotions. "
            "Consider talking to someone you trust."
        )

    st.divider()
    st.markdown("#### Summary")
    st.info(summary_text)

    # PDF download
    st.divider()
    if st.button("📄 Generate PDF Report"):
        with st.spinner("Building PDF…"):
            pdf_bytes = _pdf_report(df, summary_text)
        st.download_button(
            "⬇️ Download PDF",
            data=bytes(pdf_bytes),
            file_name=f"mood_report_{datetime.now().strftime('%Y%m%d')}.pdf",
            mime="application/pdf",
        )


# ── main page ─────────────────────────────────────────────────────────────────

def app():
    emotion_db.init_db()

    st.markdown(
        """
        # 📓 Emotion Journal

        Your private mood diary — write how you're feeling, let the AI classify it,
        and track your emotional patterns over time. Every entry is saved locally to
        your device and persists between sessions.
        """
    )

    kind, model = _load_model()
    st.caption(f"Active model: `{emotion_model_source(model)}` · {len(model.classes_)} emotion classes")

    tab_write, tab_history, tab_report = st.tabs(
        ["✍️ Write & Classify", "📅 My Mood History", "📋 Mood Report"]
    )

    with tab_write:
        _write_tab(model, kind)

    with tab_history:
        _history_tab()

    with tab_report:
        _report_tab()


if __name__ == "__main__":
    app()
