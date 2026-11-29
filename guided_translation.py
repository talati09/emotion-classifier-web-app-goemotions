"""Prepare English input for the guided emotion classifier."""

from html import unescape
from unicodedata import normalize

import requests
from langdetect import DetectorFactory, LangDetectException
from langdetect.detector_factory import PROFILES_DIRECTORY


class TranslationError(RuntimeError):
    """Neither provider returned usable English text."""


_detector_factory = DetectorFactory()
_detector_factory.load_profile(PROFILES_DIRECTORY)
_detector_factory.set_seed(0)
_TIMEOUT = (3, 6)


def _detect_language(text: str) -> str | None:
    detector = _detector_factory.create()
    detector.append(text)
    try:
        best = detector.get_probabilities()[0]
    except LangDetectException:
        return None
    return best.lang if best.prob >= 0.95 else None


def _translate_with_google(text: str, source: str) -> tuple[str, str | None]:
    with requests.get(
        "https://translate.googleapis.com/translate_a/single",
        params={"client": "gtx", "sl": source, "tl": "en", "dt": "t", "q": text},
        timeout=_TIMEOUT,
    ) as response:
        response.raise_for_status()
        payload = response.json()
    translated = "".join(segment[0] for segment in payload[0] if segment and segment[0])
    return translated.strip(), payload[2] if len(payload) > 2 else None


def _translate_with_mymemory(text: str, source: str) -> str:
    with requests.get(
        "https://api.mymemory.translated.net/get",
        params={"langpair": f"{source}|en", "q": text},
        timeout=_TIMEOUT,
    ) as response:
        response.raise_for_status()
        payload = response.json()
    if str(payload.get("responseStatus")) != "200":
        return ""
    result = payload.get("responseData", {}).get("translatedText")
    return unescape(result).strip() if isinstance(result, str) else ""


def _comparable(text: str) -> str:
    return "".join(char for char in normalize("NFKC", text).casefold() if char.isalnum())


def _is_translation(original: str, translated: str) -> bool:
    # Providers sometimes echo the input with only punctuation or case changes.
    return any("a" <= char <= "z" for char in translated.lower()) and (
        _comparable(original) != _comparable(translated)
    )


def _uses_latin_letters(text: str) -> bool:
    letters = (char for char in text.casefold() if char.isalpha())
    return all("a" <= char <= "z" for char in letters)


def english_text(text: str, source: str = "auto") -> str:
    if source == "en" or not any(char.isalpha() for char in text):
        return text

    detected = _detect_language(text) if source == "auto" else source
    if detected == "en":
        return text

    provider_language = None
    try:
        translated, provider_language = _translate_with_google(text, source)
        if _is_translation(text, translated):
            return translated
        if (
            source == "auto"
            and provider_language == "en"
            and _uses_latin_letters(text)
            and _comparable(text) == _comparable(translated)
        ):
            return text
    except (requests.RequestException, TypeError, ValueError, IndexError, KeyError):
        pass

    fallback_source = detected
    if source == "auto" and provider_language not in (None, "en", "auto", "und"):
        fallback_source = provider_language
    if isinstance(fallback_source, str) and fallback_source not in {"en", "auto", "und"}:
        try:
            translated = _translate_with_mymemory(text, fallback_source)
            if _is_translation(text, translated):
                return translated
        except (requests.RequestException, AttributeError, TypeError, ValueError):
            pass

    raise TranslationError("Could not get an English translation.")
