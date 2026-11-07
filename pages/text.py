"""Translation + Text-to-Speech page.

Fixes vs the previous version:
- gTTS output is MP3, but the player used format='audio/ogg' (broken playback)
- TTS was regenerated on every keystroke / Streamlit rerun (slow + flaky)
- Translation results vanished after the next UI interaction (not in session state)
- Summarize saved as .wav while gTTS always writes MP3
- Missing try/except for network/API failures
"""

from __future__ import annotations

import time
from pathlib import Path

import streamlit as st
from deep_translator import GoogleTranslator, MyMemoryTranslator
from deep_translator.exceptions import TooManyRequests
from gtts import gTTS


_APP_ROOT = Path(__file__).resolve().parents[1]
_AUDIO_DIR = _APP_ROOT / "tmp_audio"
_SPEECH_FILE = _AUDIO_DIR / "speech.mp3"
_TRANSLATION_FILE = _AUDIO_DIR / "translation.mp3"
_SUMMARY_FILE = _AUDIO_DIR / "summarized.mp3"

LANGS = {
    "English": "en",
    "French": "fr",
    "Hindi": "hi",
    "Tamil": "ta",
    "Telugu": "te",
    "Punjabi": "pa",
    "Bengali": "bn",
    "Gujarati": "gu",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Marathi": "mr",
    "Portuguese": "pt",
    "Spanish": "es",
    "Urdu": "ur",
}


def save_audio(text: str, lang: str, slow: bool, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # gTTS rejects empty / whitespace-only strings
    clean = (text or "").strip()
    if not clean:
        raise ValueError("Nothing to speak — enter some text first.")
    tts = gTTS(text=clean, lang=lang, slow=slow)
    tts.save(str(path))
    return path


def play_audio(path: Path) -> None:
    if not path.is_file():
        st.warning("Audio file was not created.")
        return
    # Must be audio/mp3 — gTTS always writes MP3 (old code used audio/ogg).
    st.audio(path.read_bytes(), format="audio/mp3")


def translate_text(text: str, target: str, source: str = "en", retries: int = 2) -> str:
    """Translate text using MyMemoryTranslator (primary) with GoogleTranslator fallback.

    Args:
        text:    The text to translate.
        target:  ISO 639-1 target language code (e.g. 'en', 'hi', 'mr').
        source:  ISO 639-1 source language code.  Defaults to 'en' but callers
                 should pass the actual source language for best accuracy.
        retries: Number of attempts per backend.

    MyMemory is tried first because Google's free unofficial API is aggressively
    rate-limited.  MyMemory allows ~5 000 words/day without an API key.
    """
    last_err: Exception | None = None
    src_locale = _mymemory_code(source)
    tgt_locale = _mymemory_code(target)

    # ── Primary: MyMemory ──────────────────────────────────────────────────
    for attempt in range(retries):
        try:
            out = MyMemoryTranslator(source=src_locale, target=tgt_locale).translate(text)
            if out and out.strip():
                return out.strip()
            raise RuntimeError("Empty response from MyMemory.")
        except Exception as e:
            last_err = e
            time.sleep(0.8 * (attempt + 1))

    # ── Fallback: GoogleTranslator ─────────────────────────────────────────
    for attempt in range(retries):
        try:
            out = GoogleTranslator(source="auto", target=target).translate(text)
            if out and out.strip():
                return out.strip()
            raise RuntimeError("Empty response from Google.")
        except TooManyRequests as e:
            last_err = e
            time.sleep(2.0 * (attempt + 1))
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (attempt + 1))

    raise RuntimeError(
        f"Translation failed (MyMemory + Google both failed). "
        f"Check your internet connection or wait and retry. Last error: {last_err}"
    )


def _mymemory_code(iso_code: str) -> str:
    """Map ISO 639-1 codes to MyMemory locale codes (language-REGION)."""
    codes = {
        "en": "en-GB",
        "fr": "fr-FR",
        "hi": "hi-IN",
        "ta": "ta-IN",
        "te": "te-IN",
        "pa": "pa-IN",
        "bn": "bn-IN",
        "gu": "gu-IN",
        "kn": "kn-IN",
        "ml": "ml-IN",
        "mr": "mr-IN",
        "pt": "pt-PT",
        "es": "es-ES",
        "ur": "ur-PK",
    }
    return codes.get(iso_code, iso_code)


def _mymemory_name(code: str) -> str:
    """Map ISO 639-1 codes to MyMemory-accepted language names (kept for reference)."""
    names = {
        "en": "english",
        "fr": "french",
        "hi": "hindi",
        "ta": "tamil india",
        "te": "telugu",
        "pa": "punjabi",
        "bn": "bengali",
        "gu": "gujarati",
        "kn": "kannada",
        "ml": "malayalam",
        "mr": "marathi",
        "pt": "portuguese",
        "es": "spanish",
        "ur": "urdu",
    }
    return names.get(code, code)


def _contains_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097F" for ch in text)


def _contains_latin(text: str) -> bool:
    return any("a" <= ch.lower() <= "z" for ch in text)


def _use_translation_result():
    if st.session_state.get("translated_output"):
        st.session_state.translation_input = st.session_state.translated_output
        st.session_state.shared_text = st.session_state.translated_output


def _clear_translation_result():
    st.session_state.translated_output = ""
    st.session_state.last_tts_path = ""


def app():

    if "shared_text" not in st.session_state:
        st.session_state.shared_text = ""
    if "translation_input" not in st.session_state:
        st.session_state.translation_input = ""
    if "translated_output" not in st.session_state:
        st.session_state.translated_output = ""
    if "last_tts_path" not in st.session_state:
        st.session_state.last_tts_path = ""

    st.markdown(
        """
        # Translation + Text to Speech

        Translate text across English, French, and major Indian languages, then
        hear it spoken with Google TTS. Use **Translate to English** to feed the
        Emotion Classifier.
        """
    )

    image_path = _APP_ROOT / "images" / "text-to-speech.png"
    if image_path.is_file():
        st.image(str(image_path))

    page_names = list(LANGS.keys())
    col1, col2 = st.columns(2)
    with col1:
        speech_label = st.selectbox("Speech language (TTS voice)", page_names, index=0)
        speech_code = LANGS[speech_label]
    with col2:
        target_label = st.selectbox(
            "Translate into",
            page_names,
            index=page_names.index("Hindi") if "Hindi" in page_names else 0,
            help="Language to translate your text into",
        )
        target_code = LANGS[target_label]

    slow = st.checkbox("Slower speech", value=False)

    # Prefill once from shared workspace text without clobbering edits.
    if st.session_state.shared_text and not st.session_state.translation_input:
        st.session_state.translation_input = st.session_state.shared_text

    if st.session_state.shared_text:
        st.info("Shared text detected. You can edit it before translating or speaking.")

    text = st.text_area("Enter your text", key="translation_input", height=140)

    b1, b2, b3, b4 = st.columns(4)
    do_speak = b1.button("Speak (TTS)", type="primary", use_container_width=True)
    do_translate = b2.button(f"Translate → {target_label}", use_container_width=True)
    do_english = b3.button("→ English for Emotion", use_container_width=True)
    do_summary = b4.button("Summarize", use_container_width=True)

    if do_speak:
        if not text.strip():
            st.warning("Enter text to speak.")
        else:
            with st.spinner("Generating speech…"):
                try:
                    save_audio(text, speech_code, slow, _SPEECH_FILE)
                    st.session_state.last_tts_path = str(_SPEECH_FILE)
                    st.success(f"Spoken in {speech_label}")
                except Exception as e:
                    st.error(f"TTS failed: {e}")

    if do_translate:
        if not text.strip():
            st.warning("Enter text to translate.")
        else:
            if target_code == "hi" and _contains_devanagari(text):
                st.warning("The text is already in Hindi. Choose a different target language to translate.")
                st.session_state.translated_output = text
                st.session_state.shared_text = text
            else:
                with st.spinner(f"Translating to {target_label}…"):
                    try:
                        out = translate_text(text, target_code, source=speech_code)
                        st.session_state.translated_output = out
                        st.session_state.shared_text = out
                        # Speak the translation in the target language
                        try:
                            save_audio(out, target_code, slow, _TRANSLATION_FILE)
                            st.session_state.last_tts_path = str(_TRANSLATION_FILE)
                        except Exception as tts_err:
                            st.warning(f"Translated, but TTS failed for {target_label}: {tts_err}")
                        st.success(f"Translated to {target_label} and saved to shared workspace text.")
                    except Exception as e:
                        st.error(f"Translation failed: {e}")

    if do_english:
        if not text.strip():
            st.warning("Enter text to translate.")
        else:
            if speech_code == "en" and _contains_latin(text) and not _contains_devanagari(text):
                st.warning("The text is already in English. Use another language target if you want a translation.")
                st.session_state.translated_output = text
                st.session_state.shared_text = text
            else:
                with st.spinner("Translating to English…"):
                    try:
                        out = translate_text(text, "en", source=speech_code)
                        st.session_state.translated_output = out
                        st.session_state.shared_text = out
                        try:
                            save_audio(out, "en", slow, _TRANSLATION_FILE)
                            st.session_state.last_tts_path = str(_TRANSLATION_FILE)
                        except Exception as tts_err:
                            st.warning(f"Translated, but English TTS failed: {tts_err}")
                        st.success("English text saved for Emotion Classifier.")
                    except Exception as e:
                        st.error(f"Translation failed: {e}")


    if do_summary:
        if not text.strip():
            st.warning("Enter text to summarize.")
        else:
            with st.spinner("Summarizing…"):
                try:
                    from sumy.nlp.tokenizers import Tokenizer
                    from sumy.parsers.plaintext import PlaintextParser
                    from sumy.summarizers.lex_rank import LexRankSummarizer

                    parser = PlaintextParser.from_string(text, Tokenizer("english"))
                    summary = LexRankSummarizer()(parser.document, 3)
                    summary_text = " ".join(str(s) for s in summary).strip()
                    if not summary_text:
                        summary_text = text.strip()
                    st.session_state.translated_output = summary_text
                    try:
                        save_audio(summary_text, speech_code, slow, _SUMMARY_FILE)
                        st.session_state.last_tts_path = str(_SUMMARY_FILE)
                    except Exception as tts_err:
                        st.warning(f"Summary ready, but TTS failed: {tts_err}")
                    st.success("Summary ready.")
                except Exception as e:
                    st.error(f"Summarization failed: {e}")

    # Persist results across reruns
    if st.session_state.translated_output:
        st.markdown("### Result")
        st.write(st.session_state.translated_output)
        c1, c2 = st.columns(2)
        c1.button("Use result as input text", on_click=_use_translation_result)
        c2.button("Clear result", on_click=_clear_translation_result)

    if st.session_state.last_tts_path:
        path = Path(st.session_state.last_tts_path)
        if path.is_file():
            st.markdown("### Audio")
            play_audio(path)


if __name__ == "__main__":
    app()
