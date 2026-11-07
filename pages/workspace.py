import streamlit as st
from pages import (
    emotionClassifier,
    speech,
    text,
    model_evaluation,
    guided_pipeline,
    insights,
    journal,
)


def app():
    if "shared_text" not in st.session_state:
        st.session_state.shared_text = ""
    if "emotion_input_text" not in st.session_state:
        st.session_state.emotion_input_text = st.session_state.shared_text

    st.markdown(
        """
        # Unified NLP Workspace
        Use one page for all major features and switch quickly with tabs.
        """
    )

    guided_tab, emotion_tab, insights_tab, journal_tab, speech_tab, translation_tab, metrics_tab = st.tabs(
        [
            "Guided Pipeline (One-Click)",
            "Emotion Classifier",
            "Insights Lab",
            "📓 Emotion Journal",
            "Speech to Text",
            "Translation + TTS",
            "Model evaluation",
        ]
    )

    with guided_tab:
        guided_pipeline.app()

    with emotion_tab:
        emotionClassifier.app()

    with insights_tab:
        insights.app()

    with journal_tab:
        journal.app()

    with speech_tab:
        speech.app()

    with translation_tab:
        text.app()

    with metrics_tab:
        model_evaluation.app()


if __name__ == "__main__":
    app()

