"""Plain HTTP client for the HKO weather API (no LangChain code here)."""

import requests

from config import settings


def fetch_hko(data_type: str, lang: str = settings.hko.default_lang) -> dict:
    """Return the JSON for one HKO dataset. Raises requests.RequestException on failure."""
    response = requests.get(
        settings.hko.weather_url,
        params={"dataType": data_type, "lang": lang},
        timeout=settings.hko.timeout_seconds,
    )
    response.raise_for_status()
    return response.json()
