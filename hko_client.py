"""Plain HTTP client for the HKO weather API (no LangChain code here)."""

import requests

from hko_config import HKO_DEFAULT_LANG, HKO_TIMEOUT_SECONDS, HKO_WEATHER_URL


def fetch_hko(data_type: str, lang: str = HKO_DEFAULT_LANG) -> dict:
    """Return the JSON for one HKO dataset. Raises requests.RequestException on failure."""
    response = requests.get(
        HKO_WEATHER_URL,
        params={"dataType": data_type, "lang": lang},
        timeout=HKO_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()
