"""Plain HTTP client for the HKO weather API (no LangChain code here)."""

from copy import deepcopy
from threading import Condition

import requests
import structlog
from cachetools import TTLCache, cached

from config import settings
from logging_config import Timer

logger = structlog.get_logger()
_LANGUAGES = ("en", "tc", "sc")


def _request_hko(data_type: str, lang: str) -> dict:
    """Fetch fresh data and raise requests.RequestException on failure."""
    log = logger.bind(method="GET", data_type=data_type, lang=lang)
    log.debug("hko_request_started", timeout_seconds=settings.hko.timeout_seconds)
    timer = Timer()
    try:
        response = requests.get(
            settings.hko.weather_url,
            params={"dataType": data_type, "lang": lang},
            timeout=settings.hko.timeout_seconds,
        )
        log = log.bind(status_code=response.status_code)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as error:
        log.error(
            "hko_request_failed",
            error_type=type(error).__name__,
            duration_ms=timer.elapsed_ms(),
        )
        raise

    log.info("hko_request_completed", duration_ms=timer.elapsed_ms())
    return data


class _WeatherCache(TTLCache):
    """Log the lookup made by @cached without reading the cache twice."""

    def __getitem__(self, lang: str) -> dict:
        try:
            data = super().__getitem__(lang)
        except KeyError:
            logger.debug("cache_miss", data_type="rhrread", lang=lang)
            raise  # Let @cached fetch and store a fresh response.

        logger.debug("cache_hit", data_type="rhrread", lang=lang)
        return data


# Only rhrread uses this cache, so the language alone identifies a response.
@cached(
    cache=_WeatherCache(maxsize=len(_LANGUAGES), ttl=settings.hko.rhrread_cache_ttl_seconds),
    key=lambda lang: lang,
    condition=Condition(),  # Concurrent requests for the same language share one fetch.
)
def _cached_current_weather(lang: str) -> dict:
    return _request_hko("rhrread", lang)


def fetch_hko(data_type: str, lang: str = settings.hko.default_lang) -> dict:
    """Reuse recent current weather data within this process, per language."""
    if (
        data_type != "rhrread"
        or lang not in _LANGUAGES
        or settings.hko.rhrread_cache_ttl_seconds == 0
    ):
        logger.debug("cache_bypass", data_type=data_type, lang=lang)
        return _request_hko(data_type, lang)

    # Copy outside the decorator so callers cannot modify the cached response.
    return deepcopy(_cached_current_weather(lang))
