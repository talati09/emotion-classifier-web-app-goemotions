import streamlit as st
import altair as alt
import pandas as pd
import numpy as np
from datetime import datetime
import base64

import emotion_db
from emotion_explain import emotion_intensity, top_contributing_words, top_emotions
from model_loader import load_emotion_pipeline, emotion_model_source, prefer_transformer

pipe_lr = load_emotion_pipeline()
_active_model = pipe_lr
_active_kind = "sklearn"


def _default_model_choice() -> str:
    """Transformer is default when eval showed >=60% and deps are installed."""
    if prefer_transformer():
        try:
            from transformer_emotion import transformers_available

            if transformers_available():
                return "transformer"
        except Exception:
            pass
    return "sklearn"


def _resolve_model():
    """Prefer session choice: transformer (high acc) or sklearn (fast)."""
    global _active_model, _active_kind
    choice = st.session_state.get("emotion_model_choice", _default_model_choice())
    if choice == "transformer":
        try:
            from transformer_emotion import load_transformer_emotion_model, transformers_available

            if transformers_available():
                if _active_kind != "transformer":
                    _active_model = load_transformer_emotion_model()
                    _active_kind = "transformer"
                return _active_model, "transformer"
        except Exception as e:
            st.warning(f"Transformer model unavailable ({e}). Using sklearn.")
            st.session_state.emotion_model_choice = "sklearn"
    _active_model = pipe_lr
    _active_kind = "sklearn"
    return pipe_lr, "sklearn"



def predict_emotion(text):
    model = _active_model if _active_kind else pipe_lr
    return model.predict([text])[0]


def get_prediction_proba(text):
    model = _active_model if _active_kind else pipe_lr
    return model.predict_proba([text])


_EMOJI = {
    "admiration": "😍", "amusement": "😂", "anger": "😠", "annoyance": "😒",
    "approval": "👍", "caring": "🤗", "confusion": "😕", "curiosity": "🤔",
    "desire": "😏", "disappointment": "😞", "disapproval": "👎", "disgust": "🤮",
    "embarrassment": "😳", "excitement": "🤩", "fear": "😨", "gratitude": "🙏",
    "grief": "😢", "happy": "🤗", "joy": "😂", "love": "😍",
    "nervousness": "😬", "neutral": "😐", "optimism": "🙂", "pride": "😌",
    "realization": "💡", "relief": "😌", "remorse": "😔", "sad": "😔",
    "sadness": "😔", "shame": "😳", "surprise": "😮",
}
_FALLBACK_EMOJI = "🙂"


def _ensure_session_state():
    if "texts" not in st.session_state:
        st.session_state.texts = []
    if "predictions" not in st.session_state:
        st.session_state.predictions = []
    if "probas" not in st.session_state:
        st.session_state.probas = []
    if "date" not in st.session_state:
        st.session_state.date = []
    if "shared_text" not in st.session_state:
        st.session_state.shared_text = ""
    if "emotion_input_text" not in st.session_state:
        st.session_state.emotion_input_text = st.session_state.shared_text
    if "emotions" not in st.session_state or "occurence" not in st.session_state:
        st.session_state.emotions = [c.upper() for c in pipe_lr.classes_]
        st.session_state.occurence = [0] * len(st.session_state.emotions)
    if "emotion_model_choice" not in st.session_state:
        st.session_state.emotion_model_choice = _default_model_choice()


def app():
    _ensure_session_state()
    emotions_emoji_dict = _EMOJI

    try:
        from transformer_emotion import transformers_available

        has_transformer = transformers_available()
    except Exception:
        has_transformer = False

    if has_transformer:
        model_options = [
            "transformer (61.8% test acc — recommended)",
            "sklearn (fast, local ~58%)",
        ]
        default_idx = 0 if st.session_state.emotion_model_choice == "transformer" else 1
    else:
        model_options = ["sklearn (fast, local)"]
        default_idx = 0

    picked = st.radio(
        "Model",
        model_options,
        index=default_idx,
        horizontal=True,
        help="Transformer = SamLowe/roberta-base-go_emotions (measured 61.8% on GoEmotions test).",
    )
    st.session_state.emotion_model_choice = (
        "transformer" if picked.startswith("transformer") else "sklearn"
    )

    model, kind = _resolve_model()
    source_label = (
        "transformer/roberta-go_emotions" if kind == "transformer" else emotion_model_source()
    )

    st.markdown(
        f"""
    # Emotion text classification

    Classifies text into one of **{len(model.classes_)}** emotion categories
    (model source: `{source_label}`).
    """
    )
    if st.session_state.shared_text:
        st.info("Shared text loaded. You can classify it directly.")

    # Seed the widget only before it is created. Do not mutate the widget key after
    # the text_area has been instantiated, otherwise Streamlit rejects the session update.
    if "emotion_input_text" not in st.session_state and st.session_state.shared_text:
        st.session_state.emotion_input_text = st.session_state.shared_text

    with st.form(key="emotion_clf_form"):
        text = st.text_area("Type here", key="emotion_input_text")
        submit = st.form_submit_button(label="Classify text emotion")

    if not submit:
        return

    if not text:
        st.write("No text has been submitted!")
        return

    st.session_state.shared_text = text
    st.write(f"{text}")
    col1, col2, col3 = st.columns(3)

    prediction = model.predict([text])[0]
    datePrediction = datetime.now()
    probability = model.predict_proba([text])
    proba_row = np.asarray(probability).ravel()
    confidence = emotion_intensity(proba_row)

    with col1:
        emoji_icon = emotions_emoji_dict.get(str(prediction).lower(), _FALLBACK_EMOJI)
        st.success(f"Emotion Predicted : {str(prediction).upper()} {emoji_icon}")

    with col2:
        st.success(f"Confidence: {confidence:.1f}%")

    with col3:
        ambiguity = "High" if confidence < 35 else ("Medium" if confidence < 55 else "Low")
        st.info(f"Ambiguity: {ambiguity}")

    st.progress(min(confidence / 100.0, 1.0), text=f"Emotion intensity · {confidence:.0f}%")

    # Multi-emotion top signals
    top5 = top_emotions(proba_row, model.classes_, k=5)
    st.markdown("### Top emotion signals")
    top_df = pd.DataFrame(top5, columns=["emotion", "probability"])
    st.altair_chart(
        alt.Chart(top_df)
        .mark_bar()
        .encode(x="probability", y=alt.Y("emotion", sort="-x"), color="emotion")
        .properties(title="Top 5 emotions"),
        use_container_width=True,
    )

    # Explainability (sklearn only)
    st.markdown("### Why this prediction?")
    words = top_contributing_words(model, text, str(prediction), top_k=8) if kind == "sklearn" else []
    if words:
        st.dataframe(
            pd.DataFrame(words, columns=["word / phrase", "contribution"]),
            use_container_width=True,
        )
        st.caption("Contribution ≈ TF-IDF weight × model coefficient for the predicted class.")
    else:
        st.caption("Word-level explanation shown for sklearn TF-IDF models.")

    st.markdown("### Classification Probability")
    proba_df = pd.DataFrame(probability, columns=model.classes_)
    st.write(proba_df)

    proba_df_clean = proba_df.T.reset_index()
    proba_df_clean.columns = ["emotions", "probability"]
    fig = alt.Chart(proba_df_clean).mark_bar().encode(
        x="emotions", y="probability", color="emotions"
    )
    st.altair_chart(fig, use_container_width=True)

    st.markdown("### Collecting inputs and classifications")
    st.session_state.texts.append(text)
    st.session_state.predictions.append(str(prediction).upper())
    st.session_state.probas.append(confidence)
    st.session_state.date.append(datePrediction)

    # Persist to journal DB
    try:
        emotion_db.log_entry(
            text=text,
            emotion=str(prediction),
            confidence=confidence,
            model_kind=kind,
            source="classifier",
        )
    except Exception:
        pass  # Never break the classifier page due to DB errors

    prdcts = st.session_state.predictions
    txts = st.session_state.texts
    probas = st.session_state.probas
    dateUser = st.session_state.date

    def get_table_download_link(df):
        csv = df.to_csv(index=False)
        b64 = base64.b64encode(csv.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}">Download csv file</a>'
        st.markdown(href, unsafe_allow_html=True)

    if prdcts and txts and probas:
        st.write("Data Frame")
        d = {"Text": txts, "Emotion": prdcts, "Probability": probas, "Date": dateUser}
        df = pd.DataFrame(d)
        st.write(df)
        get_table_download_link(df)

        label_up = str(prediction).upper()
        if label_up in st.session_state.emotions:
            index_emotion = st.session_state.emotions.index(label_up)
            st.session_state.occurence[index_emotion] += 1

        d_pie = {
            "Emotion": st.session_state.emotions,
            "Occurence": st.session_state.occurence,
        }
        df_pie = pd.DataFrame(d_pie)

        col3, col4 = st.columns(2)
        with col3:
            st.write("Emotion Occurence")
            st.write(df_pie)
        with col4:
            chart = (
                alt.Chart(df)
                .mark_line()
                .encode(
                    x=alt.X("Date"),
                    y=alt.Y("Probability"),
                    color=alt.Color("Emotion"),
                )
                .properties(title="Emotions evolution by time")
            )
            st.altair_chart(chart, use_container_width=True)

        import plotly.express as px

        st.write("Probability of total predicted emotions")
        fig = px.pie(df_pie, values="Occurence", names="Emotion")
        st.write(fig)


if __name__ == "__main__":
    app()
