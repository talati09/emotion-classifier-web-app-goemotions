import streamlit as st
from PIL import Image


def app():
    st.markdown(
        """
        # Emotion Classifier Web App

        Accessibility-first NLP: **speech → translation → emotion** in one workspace,
        powered by a GoEmotions-trained ensemble classifier.
        """
    )

    image = Image.open("images/nlp1.png")
    st.image(image)

    st.markdown(
        """
        ### What you can do
        - **Guided Pipeline** — one-click voice/text → English → emotion → spoken result
        - **Emotion Classifier** — 28 GoEmotions classes, intensity meter, word-level explanations
        - **Insights Lab** — batch CSV scan, multi-emotion view, session mood report
        - **Speech / Translation / TTS** — assistive input and multilingual bridge
        - **Model evaluation** — accuracy, F1, ROC, confusion matrix on labeled data

        Start from **Unified Workspace (Recommended)** in the sidebar.
        """
    )


if __name__ == "__main__":
    app()
