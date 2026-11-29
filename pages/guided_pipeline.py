"""One-click, start-to-finish accessibility flow.

Chains the pieces that otherwise live in separate tabs:
speak/upload/type -> transcribe (if audio) -> auto-translate to English
(if needed) -> classify emotion -> speak the result back.

This exists because the accessibility-first users this app targets
(people who find typing difficult, prefer speaking, or aren't comfortable
in English) previously had to manually click through three tabs to get
from "how I feel" to an answer. This page collapses that into one button.
"""

from __future__ import annotations

from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import speech_recognition as sr
import streamlit as st
from deep_translator.constants import GOOGLE_LANGUAGES_TO_CODES
from gtts import gTTS

from emotion_explain import emotion_intensity, top_contributing_words, top_emotions
from guided_translation import TranslationError, english_text
from model_loader import emotion_model_source, load_best_available
import emotion_db
from pages.emotionClassifier import (
    _EMOJI,
    _FALLBACK_EMOJI,
    _ensure_session_state,
)

# Load the same default backend used by the classifier and journal.
_kind, pipe_lr = load_best_available()


def predict_emotion(text):
    return pipe_lr.predict([text])[0]


def get_prediction_proba(text):
    return pipe_lr.predict_proba([text])



RESULT_AUDIO_FILE = "guided_pipeline_result.mp3"
INPUT_LANGUAGES = {
    "Auto-detect": "auto",
    "English": "en",
    **{label.title(): code for label, code in sorted(GOOGLE_LANGUAGES_TO_CODES.items()) if code != "en"},
}


def _transcribe_uploaded(file, language: str = "en-US") -> str:
    name = file.name
    with open(name, "wb") as f:
        f.write(file.getbuffer())
    r = sr.Recognizer()
    with sr.AudioFile(name) as source:
        audio_data = r.record(source)
    return r.recognize_google(audio_data, language=language)


def _transcribe_microphone(duration: int, language: str = "en-US") -> str:
    r = sr.Recognizer()
    with sr.Microphone() as source:
        audio_data = r.record(source, duration=duration)
    return r.recognize_google(audio_data, language=language)


def _speak(text: str, lang: str = "en") -> None:
    tts = gTTS(text, lang=lang)
    tts.save(RESULT_AUDIO_FILE)
    with open(RESULT_AUDIO_FILE, "rb") as f:
        st.audio(f.read(), format="audio/mp3")


def _record_history(text: str, prediction: str, probability) -> None:
    """Mirror the bookkeeping emotionClassifier.app() does on submit, so
    guided-pipeline runs also show up in that tab's history/analytics."""
    _ensure_session_state()
    st.session_state.texts.append(text)
    st.session_state.predictions.append(prediction.upper())
    st.session_state.probas.append(float(np.max(probability) * 100))
    st.session_state.date.append(datetime.now())
    label = prediction.upper()
    if label in st.session_state.emotions:
        idx = st.session_state.emotions.index(label)
        st.session_state.occurence[idx] += 1

    # Persist to journal DB
    try:
        emotion_db.log_entry(
            text=text,
            emotion=prediction,
            confidence=float(np.max(probability) * 100),
            model_kind=_kind,
            source="guided",
        )
    except Exception:
        pass  # Never break guided pipeline due to DB errors


def app():
    _ensure_session_state()

    st.markdown(
        """
        # Guided Pipeline (one click, start to finish)

        Speak or type how you're feeling. This page transcribes it (if needed),
        auto-translates to English (if needed), classifies the emotion, and can
        read the result back to you — all from a single button, no tab-switching.
        """
    )

    input_mode = st.radio(
        "How would you like to share how you're feeling?",
        ["Type text", "Upload audio (WAV)", "Record from microphone"],
        help="Pick whichever is easiest for you.",
    )

    col1, col2 = st.columns(2)
    with col1:
        auto_translate = st.checkbox(
            "Auto-translate to English before classifying",
            value=True,
            help="Keep this on for non-English text. Turn it off when your input is already in English.",
        )
    with col2:
        speak_result = st.checkbox("Read the result aloud", value=True)

    raw_text = None
    run = False
    source_language = "auto"

    if input_mode == "Type text":
        if "guided_pipeline_text" not in st.session_state:
            st.session_state.guided_pipeline_text = ""
        # Only auto-fill from shared text when the box is currently empty,
        # so we never clobber text the user is actively typing.
        if st.session_state.shared_text and not st.session_state.guided_pipeline_text:
            st.session_state.guided_pipeline_text = st.session_state.shared_text

        if auto_translate:
            input_language = st.selectbox(
                "Input language",
                list(INPUT_LANGUAGES),
                help="Choose a language if auto-detection gets short or romanized text wrong.",
            )
            source_language = INPUT_LANGUAGES[input_language]
        raw_text = st.text_area("What's on your mind?", key="guided_pipeline_text").strip()
        run = st.button("Analyze my feelings", type="primary")
        if run and not raw_text:
            st.warning("Please type something first.")
            run = False

    elif input_mode == "Upload audio (WAV)":
        uploaded = st.file_uploader("Upload a WAV recording", type=["wav"])
        run = st.button("Analyze my feelings", type="primary")
        if run:
            if uploaded is None:
                st.warning("Please upload a WAV file first.")
                run = False
            else:
                with st.spinner("Transcribing your audio..."):
                    try:
                        raw_text = _transcribe_uploaded(uploaded)
                    except Exception as e:
                        st.error(f"Could not transcribe audio: {e}")
                        run = False

    else:  # Record from microphone
        rec_lang = st.selectbox("Language you'll speak", ["English", "French"])
        rec_lang_code = "fr-FR" if rec_lang == "French" else "en-US"
        source_language = "fr" if rec_lang == "French" else "en"
        duration = st.slider("Recording length (seconds)", min_value=5, max_value=30, value=10)
        run = st.button("Analyze my feelings", type="primary")
        if run:
            with st.spinner(f"Listening for {duration} seconds..."):
                try:
                    raw_text = _transcribe_microphone(duration, rec_lang_code)
                except Exception as e:
                    st.error(f"Could not process audio: {e}")
                    run = False

    if not run or not raw_text:
        return

    st.markdown("### Original text" if input_mode == "Type text" else "### Transcript")
    st.info(raw_text)

    text_for_model = raw_text
    if auto_translate:
        with st.spinner("Checking translation..."):
            try:
                text_for_model = english_text(raw_text, source_language)
            except TranslationError:
                st.error(
                    "Could not translate this input to English. "
                    "Try again, choose the input language, or enter an English translation."
                )
                return
        if text_for_model != raw_text:
            st.markdown("### Translated to English")
            st.info(text_for_model)

    st.session_state.shared_text = text_for_model

    with st.spinner("Classifying emotion..."):
        prediction = predict_emotion(text_for_model)
        probability = get_prediction_proba(text_for_model)

    emoji_icon = _EMOJI.get(str(prediction).lower(), _FALLBACK_EMOJI)
    proba_row = np.asarray(probability).ravel()
    confidence = emotion_intensity(proba_row)

    st.markdown("### Result")
    st.success(
        f"It sounds like you might be feeling **{str(prediction).upper()}** {emoji_icon}  "
        f"(confidence: {confidence:.1f}%)"
    )
    if confidence < 30:
        st.caption("Low confidence — the text may be short, ambiguous, or mix multiple emotions.")

    st.progress(min(confidence / 100.0, 1.0), text=f"Emotion intensity · {confidence:.0f}%")

    top5 = top_emotions(proba_row, pipe_lr.classes_, k=5)
    top_df = pd.DataFrame(top5, columns=["emotion", "probability"])
    chart = (
        alt.Chart(top_df)
        .mark_bar()
        .encode(x="probability", y=alt.Y("emotion", sort="-x"), color="emotion")
        .properties(title="Top predicted emotions")
    )
    st.altair_chart(chart, use_container_width=True)

    words = top_contributing_words(pipe_lr, text_for_model, str(prediction), top_k=6)
    if words:
        st.markdown("#### Words that pushed this prediction")
        st.dataframe(
            pd.DataFrame(words, columns=["word / phrase", "contribution"]),
            use_container_width=True,
        )


    if speak_result:
        phrase = f"It sounds like you might be feeling {prediction}."
        with st.spinner("Generating spoken result..."):
            try:
                _speak(phrase)
            except Exception as e:
                st.warning(f"Could not generate spoken result: {e}")

    _record_history(text_for_model, prediction, probability)

    st.caption(
        f"Model: {emotion_model_source(pipe_lr)} ({_kind}) · {len(pipe_lr.classes_)} possible emotions. "
        "This result is also saved to the Emotion Classifier tab's history."
    )



if __name__ == "__main__":
    app()
