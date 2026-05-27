"""
chatbot/app/translate.py

AWS Translate wrapper for multilingual support.

Strategy:
  - German question  → translate to English → agent (reasons in English)
  - English answer   → translate to German  → return to user
  - English requests → no translation calls (zero overhead)

AWS Translate is available in eu-central-1 and uses the same IAM role
as Bedrock — no extra credentials needed.
"""
import asyncio
import logging
import boto3
from botocore.exceptions import ClientError

from app.config import AWS_REGION

logger = logging.getLogger(__name__)

# Supported language codes
SUPPORTED_LANGUAGES = {"en", "de"}
DEFAULT_LANGUAGE = "en"

# Lazy-initialised client (created once, reused across requests)
_translate_client: boto3.client = None


def _get_client():
    global _translate_client
    if _translate_client is None:
        _translate_client = boto3.client("translate", region_name=AWS_REGION)
    return _translate_client


def _do_translate(text: str, source_lang: str, target_lang: str) -> str:
    """
    Synchronous AWS Translate call.
    Returns original text on any error (graceful degradation).
    """
    if source_lang == target_lang:
        return text
    if not text or not text.strip():
        return text

    try:
        response = _get_client().translate_text(
            Text=text,
            SourceLanguageCode=source_lang,
            TargetLanguageCode=target_lang,
        )
        translated = response.get("TranslatedText", text)
        logger.debug(
            "Translated %s→%s | %d chars → %d chars",
            source_lang, target_lang, len(text), len(translated),
        )
        return translated

    except ClientError as exc:
        code = exc.response["Error"]["Code"]
        logger.warning("AWS Translate failed (%s): %s — returning original text", code, exc)
        return text
    except Exception as exc:
        logger.warning("AWS Translate unexpected error: %s — returning original text", exc)
        return text


async def translate_to_english(text: str, source_lang: str) -> str:
    """
    Translate text from source_lang → English.
    No-op if source_lang is already 'en'.
    """
    if source_lang == "en":
        return text
    return await asyncio.to_thread(_do_translate, text, source_lang, "en")


async def translate_to_language(text: str, target_lang: str) -> str:
    """
    Translate text from English → target_lang.
    No-op if target_lang is 'en'.
    """
    if target_lang == "en":
        return text
    return await asyncio.to_thread(_do_translate, text, "en", target_lang)


def normalize_language(lang: str | None) -> str:
    """
    Normalise and validate a language code.
    Returns 'en' for None, empty, or unsupported values.
    """
    if not lang:
        return DEFAULT_LANGUAGE
    lang = lang.strip().lower()
    return lang if lang in SUPPORTED_LANGUAGES else DEFAULT_LANGUAGE
