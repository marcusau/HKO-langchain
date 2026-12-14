"""LangChain tools that let the agent query the Hong Kong Observatory."""

import json
import logging
from typing import Literal

import requests
from langchain.tools import tool

from config import settings
from hko_client import fetch_hko
from hko_format import slim

logger = logging.getLogger(__name__)

# Shown to the model before raw JSON, so it knows to read the data itself.
RAW_FALLBACK_NOTE = "Could not summarise this HKO response; raw data follows."


@tool
def get_hk_weather(
    data_type: Literal["rhrread", "flw", "fnd", "warnsum", "warningInfo", "swt"],
    lang: Literal["en", "tc", "sc"] = settings.hko.default_lang,
) -> str:
    """Get live Hong Kong weather data from the Hong Kong Observatory.

    Args:
        data_type: which dataset to fetch.
            rhrread: current temperature, humidity, rainfall and UV by district
            flw: local forecast for today and tomorrow
            fnd: nine-day forecast
            warnsum: summary of weather warnings in force
            warningInfo: full text of weather warnings in force
            swt: special weather tips
        lang: language of the data. Match the user's language:
            en = English, tc = Traditional Chinese, sc = Simplified Chinese.
    """
    try:
        data = fetch_hko(data_type, lang)
    except requests.RequestException as error:
        # Hand the error to the model so it can tell the user, instead of crashing.
        return f"HKO API request failed: {error}"

    try:
        # slim() also turns an empty warning or tips reply into "... none in force".
        return slim(data_type, data)
    except (KeyError, TypeError, AttributeError) as error:
        # HKO changed its format. Keep answering from the raw data, but log it so
        # hko_format.py gets updated; the user would not otherwise notice.
        logger.warning("Could not slim HKO %s (%s): %r", data_type, lang, error)
        # ensure_ascii=False keeps Chinese readable and uses fewer tokens.
        return f"{RAW_FALLBACK_NOTE}\n{json.dumps(data, ensure_ascii=False)}"
