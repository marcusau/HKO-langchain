"""LangChain tools that let the agent query the Hong Kong Observatory."""

import json
from typing import Literal

import requests
from langchain.tools import tool

from hko_client import fetch_hko
from hko_config import HKO_DEFAULT_LANG


@tool
def get_hk_weather(
    data_type: Literal["rhrread", "flw", "fnd", "warnsum", "warningInfo", "swt"],
    lang: Literal["en", "tc", "sc"] = HKO_DEFAULT_LANG,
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

    if not data:
        return (
            "HKO returned no data. For warning datasets this means nothing is in force."
        )

    # ensure_ascii=False keeps Chinese readable and uses fewer tokens.
    return json.dumps(data, ensure_ascii=False)
