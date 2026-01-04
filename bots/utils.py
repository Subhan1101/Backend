from langdetect import detect
import os
import logging
import redis

logger = logging.getLogger(__name__)


def get_redis_client(url: str | None = None, decode_responses: bool = True):
    """Return a redis client if reachable, otherwise return None.

    Tries to ping the Redis instance at `url`. If DNS lookup or connect fails
    the function logs a warning and returns None. This prevents import-time
    crashes when running the app locally without access to a remote Redis.
    """
    if not url:
        url = os.getenv("REDIS_URL", "redis://localhost:6379")

    try:
        client = redis.from_url(url, decode_responses=decode_responses)
        # Try ping to validate connectivity / DNS resolution
        client.ping()
        return client
    except Exception as e:
        logger.warning("Redis not available at %s: %s", url, e)
        return None


def detect_message_language(text: str) -> str:
    """Return the ISO language code (e.g. 'en', 'fr', 'es').

    This makes it easier for callers to instruct the LLM to reply in the
    detected language. Falls back to 'en' when detection fails.
    """
    try:
        lang_code = detect(text)
    except Exception:
        return "en"

    # langdetect can return codes like 'en', 'fr', 'es', 'zh-cn'. Normalize to
    # primary tag (e.g. 'zh-cn' -> 'zh').
    if "-" in lang_code:
        lang_code = lang_code.split("-")[0]

    return lang_code or "en"


def language_name_from_code(code: str) -> str:
    """Return a human-friendly language name for common codes.

    This is best-effort and used only for nicer system prompts. Unknown
    codes are returned as-is.
    """
    mapping = {
        "en": "English",
        "ar": "Arabic",
        "ur": "Urdu",
        "hi": "Hindi",
        "es": "Spanish",
        "fr": "French",
        "de": "German",
        "zh": "Chinese",
        "pt": "Portuguese",
        "ru": "Russian",
        "ja": "Japanese",
        "ko": "Korean",
        "it": "Italian",
    }
    primary = (code or "").split("-")[0].lower()
    return mapping.get(primary, code)
