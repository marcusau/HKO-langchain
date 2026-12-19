"""LangChain tools that let the agent query the Hong Kong Observatory."""

import json
import logging
from datetime import datetime
from typing import Annotated, Literal

import requests
import structlog
from langchain.tools import tool
from pydantic import AfterValidator, Field

from config import settings
from hko_client import fetch_hko
from hko_format import extract_stations, slim
from logging_config import Timer

logger = structlog.get_logger()
# Keep the existing raw-fallback warning available to standard logging consumers.
fallback_logger = logging.getLogger(__name__)

# Shown to the model before raw JSON, so it knows to read the data itself.
RAW_FALLBACK_NOTE = "Could not summarise this HKO response; raw data follows."


def validate_forecast_date(value: str) -> str:
    """Check the calendar date and preserve HKO's YYYYMMDD string."""
    try:
        datetime.strptime(value, "%Y%m%d")
    except ValueError as error:
        raise ValueError("date must be a valid calendar date in YYYYMMDD format.") from error
    return value


StationName = Annotated[str, Field(pattern=r"\S")]
StationList = Annotated[list[StationName], Field(min_length=1)]

ForecastDays = Annotated[int, Field(ge=1, le=9)]
ForecastDate = Annotated[
    str,
    Field(pattern=r"^[0-9]{8}$"),
    AfterValidator(validate_forecast_date),
]


@tool
def get_available_stations(
    lang: Literal["en", "tc", "sc"] = settings.hko.default_lang,
) -> str:
    """List current HKO station and rainfall district names by reading type.

    Use before requesting location-specific current weather. Select exact names
    from the relevant lists and use the same language for the weather request.

    Args:
        lang: Language of the names. Use en for English, tc for Traditional
            Chinese or sc for Simplified Chinese.
    """
    log = logger.bind(tool="get_available_stations", lang=lang)
    log.info("tool_started")
    timer = Timer()
    try:
        data = fetch_hko("rhrread", lang)
    except requests.RequestException as error:
        log.error(
            "tool_failed",
            stage="fetch",
            error_type=type(error).__name__,
            duration_ms=timer.elapsed_ms(),
        )
        return f"HKO API request failed: {error}"

    try:
        stations = extract_stations(data)
    except (KeyError, TypeError, AttributeError) as error:
        log.error(
            "tool_failed",
            stage="extract_stations",
            error_type=type(error).__name__,
            duration_ms=timer.elapsed_ms(),
        )
        return "Could not read the station list from the HKO response."

    result = json.dumps(stations, ensure_ascii=False)
    log.info(
        "tool_completed",
        counts={key: len(names) for key, names in stations.items()},
        duration_ms=timer.elapsed_ms(),
    )
    return result


@tool
def get_hk_weather(
    data_type: Literal["rhrread", "flw", "fnd", "warnsum", "warningInfo", "swt"],
    lang: Literal["en", "tc", "sc"] = settings.hko.default_lang,
    days: ForecastDays | None = None,
    date: ForecastDate | None = None,
    stations: StationList | None = None,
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
        days: Number of forecast days to return (1–9). Only use with data_type="fnd".
            For example, use days=3 for the next three days.
            Omit both days and date to return all nine forecast days.
        date: Specific forecast date in YYYYMMDD format, e.g. "20261225".
            Only use with data_type="fnd". Do not combine with days.
        stations: For rhrread only, a non-empty list of station or rainfall
            district names, e.g. ["沙田", "大埔"]. Use the names as listed
            in the requested language. Omit for all readings.
    """
    log = logger.bind(tool="get_hk_weather", data_type=data_type, lang=lang)
    log.info("tool_started")
    timer = Timer()
    log.debug("tool_parameters", days=days, date=date, stations=stations)
    if days is not None and date is not None:
        log.warning(
            "tool_validation_failed",
            reason="days_and_date_conflict",
            duration_ms=timer.elapsed_ms(),
        )
        return "Specify either date or days, not both."

    if data_type != "fnd" and (days is not None or date is not None):
        log.warning(
            "tool_validation_failed",
            reason="forecast_filters_require_fnd",
            duration_ms=timer.elapsed_ms(),
        )
        return "days and date are only supported for data_type='fnd'."

    if stations is not None and data_type != "rhrread":
        log.warning(
            "tool_validation_failed",
            reason="stations_require_rhrread",
            duration_ms=timer.elapsed_ms(),
        )
        return "stations is only supported for data_type='rhrread'."

    try:
        data = fetch_hko(data_type, lang)
    except requests.RequestException as error:
        log.error(
            "tool_failed",
            stage="fetch",
            error_type=type(error).__name__,
            duration_ms=timer.elapsed_ms(),
        )
        # Hand the error to the model so it can tell the user, instead of crashing.
        return f"HKO API request failed: {error}"

    try:
        # slim() also turns an empty warning or tips reply into "... none in force".
        result = slim(data_type, data, days=days, date=date, stations=stations)
    except (KeyError, TypeError, AttributeError) as error:
        # HKO changed its format. Keep answering from the raw data, but log it so
        # hko_format.py gets updated; the user would not otherwise notice.
        fallback_logger.warning("Could not slim HKO %s (%s): %r", data_type, lang, error)
        # ensure_ascii=False keeps Chinese readable and uses fewer tokens.
        result = f"{RAW_FALLBACK_NOTE}\n{json.dumps(data, ensure_ascii=False)}"
        log.info("tool_completed", output="raw_fallback", duration_ms=timer.elapsed_ms())
        return result

    log.info("tool_completed", output="slim", duration_ms=timer.elapsed_ms())
    return result
