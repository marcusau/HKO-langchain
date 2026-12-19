"""Turn raw HKO JSON into short text for the model (no HTTP or LangChain code here).

Only trim and lay out the data. Leave interpretation (e.g. "will it rain?") to the model,
so nothing silently breaks when the language changes.

Access is strict on purpose: a key HKO always sends is read with data["key"], so a
format change raises instead of quietly reporting "no warnings". .get() is used only
for fields that are genuinely optional, and each one says why.
"""

from collections.abc import Callable
from dataclasses import dataclass

# rhrread free-text fields: "" when nothing to say, otherwise a string or a list.
RHRREAD_TEXT_FIELDS = {
    "warningMessage": "Warnings",
    "tcmessage": "Tropical cyclone",
    "specialWeatherTips": "Special weather tips",
    "mintempFrom00To09": "Min temperature 00:00-09:00",
    "rainfallFrom00To12": "Rainfall 00:00-12:00",
    "rainfallLastMonth": "Rainfall last month",
    "rainfallJanuaryToLastMonth": "Rainfall January to last month",
}


def _texts(value: str | list | None) -> list[str]:
    """Normalise HKO's "" / "text" / ["text", ...] fields into a list of non-empty strings.

    None stands for an optional field that was not sent. Any other type is a format change.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(item) for item in value if item]
    raise TypeError(f"Unexpected HKO text field: {value!r}")


def _rain_amount(entry: dict) -> str:
    # Optional: "min" only comes with a range such as 0-5 mm.
    if "min" in entry:
        return f"{entry['min']}-{entry['max']}"
    return str(entry["max"])


def extract_stations(data: dict) -> dict[str, list[str]]:
    """List available rhrread stations and rainfall districts by reading type."""
    uvindex = data["uvindex"]
    uv_readings = [] if uvindex == "" else uvindex["data"]

    return {
        "temperature": [entry["place"] for entry in data["temperature"]["data"]],
        "humidity": [entry["place"] for entry in data["humidity"]["data"]],
        "rainfall": [
            entry["place"]
            for entry in data["rainfall"]["data"]
            if entry["main"] != "TRUE"
        ],
        "uvindex": [entry["place"] for entry in uv_readings],
    }


def slim_rhrread(data: dict, stations: list[str] | None = None) -> str:
    """Match HKO station and rainfall district names exactly, keeping general notices."""
    lines = [f"Updated: {data['updateTime']}"]
    names = set(stations) if stations is not None else None
    if names is not None and (not names or any(not name.strip() for name in names)):
        return "Specify one or more district or station names."

    def select(entries: list[dict]) -> list[dict]:
        if names is None:
            return entries
        return [entry for entry in entries if entry["place"] in names]

    temperature = select(data["temperature"]["data"])
    if temperature:
        unit = temperature[0]["unit"]
        readings = ", ".join(f"{t['place']} {t['value']}" for t in temperature)
        lines.append(f"Temperature ({unit}): {readings}")

    humidity = select(data["humidity"]["data"])
    if humidity:
        readings = ", ".join(f"{h['place']} {h['value']}%" for h in humidity)
        lines.append(f"Humidity: {readings}")

    rainfall = data["rainfall"]
    gauges = select(rainfall["data"])
    # main == "TRUE" marks a gauge under maintenance, so it has no reading.
    working = [r for r in gauges if r["main"] != "TRUE"]
    down = [r["place"] for r in gauges if r["main"] == "TRUE"]
    reported = [r for r in working if stations is not None or r["max"] > 0]
    period = f"{rainfall['startTime']} to {rainfall['endTime']}"
    if reported:
        amounts = ", ".join(f"{r['place']} {_rain_amount(r)}" for r in reported)
        lines.append(f"Rainfall {period} (mm): {amounts}")
    elif stations is None:
        lines.append(f"Rainfall {period}: none recorded in any district")
    if down:
        lines.append(f"Rain gauges under maintenance: {', '.join(down)}")

    # uvindex is "" when there is no reading (e.g. at night), otherwise a dict.
    uvindex = data["uvindex"]
    uv = select(uvindex["data"]) if uvindex != "" else []
    if uvindex == "" and stations is None:
        lines.append("UV index: no reading (none is issued at night)")
    elif uv:
        readings = ", ".join(
            f"{u['place']} {u['value']} ({u['desc']})" for u in uv
        )
        lines.append(f"UV index ({uvindex['recordDesc']}): {readings}")

    if names is not None:
        # A gauge under maintenance is still a known location.
        matched = {
            entry["place"]
            for group in (temperature, humidity, gauges, uv)
            for entry in group
        }
        missing = names - matched
        if missing:
            lines.append(f"No matching HKO district or station for {', '.join(sorted(missing))}.")
        if not matched:
            return "\n".join(lines)

    for field, label in RHRREAD_TEXT_FIELDS.items():
        # Optional: some of these keys (e.g. specialWeatherTips) are left out when unused.
        for text in _texts(data.get(field)):
            lines.append(f"{label}: {text}")

    return "\n".join(lines)


def _date(yyyymmdd: str) -> str:
    # HKO sends "20261215"; spell it out so the model does not misread it.
    return f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:]}"


def _range(low: dict, high: dict) -> str:
    return f"{low['value']}-{high['value']}"


def slim_fnd(data: dict, days: int | None = None, date: str | None = None) -> str:
    """Summarise the HKO nine-day forecast, one line per day.

    Args:
        data: Raw HKO nine-day forecast response.
        days: Include the first N forecast days, or all days if None.
        date: Select a single forecast date (YYYYMMDD). Cannot be combined with days.
    """
    if date is not None and days is not None:
        return "Specify either date or days, not both."

    lines = [f"Updated: {data['updateTime']}"]
    forecasts = data["weatherForecast"]
    if date is not None:
        selected = [day for day in forecasts if day["forecastDate"] == date]
        if not selected:
            lines.append(f"No forecast available for {date}.")
            if forecasts:
                lines.append(
                    f"Available forecast dates: {forecasts[0]['forecastDate']} "
                    f"to {forecasts[-1]['forecastDate']}."
                )
            return "\n".join(lines)
    else:
        selected = forecasts[:days]

    lines += [f"General situation: {text}" for text in _texts(data["generalSituation"])]

    for day in selected:
        temp_unit = day["forecastMaxtemp"]["unit"]
        lines.append(
            f"{_date(day['forecastDate'])} ({day['week']}): "
            f"{_range(day['forecastMintemp'], day['forecastMaxtemp'])}{temp_unit}, "
            f"humidity {_range(day['forecastMinrh'], day['forecastMaxrh'])}%, "
            f"chance of rain (PSR) {day['PSR']}. "
            f"{day['forecastWeather']} Wind: {day['forecastWind']}"
        )

    return "\n".join(lines)


FLW_FIELDS = {
    "generalSituation": "General situation",
    "tcInfo": "Tropical cyclone",
    "fireDangerWarning": "Fire danger warning",
    "forecastDesc": "Forecast",
    "outlook": "Outlook",
}


def slim_flw(data: dict) -> str:
    """Local forecast: already prose, so only drop the empty fields."""
    lines = [f"Updated: {data['updateTime']}"]
    lines += _texts(data["forecastPeriod"])
    for field, label in FLW_FIELDS.items():
        for text in _texts(data[field]):
            lines.append(f"{label}: {text}")
    return "\n".join(lines)


def slim_warnsum(data: dict) -> str:
    """Warnings in force, keyed by warning code, e.g. {"WFIRE": {...}}. {} means none."""
    lines = []
    for warning in data.values():
        # A cancelled warning can still be listed for a while; it is no longer in force.
        if warning["actionCode"] == "CANCEL":
            continue
        # Optional: "type" is the level, sent only for multi-level warnings (e.g. Yellow fire).
        name = " ".join(filter(None, [warning.get("type"), warning["name"]]))
        line = f"{name}: issued {warning['issueTime']}"
        if warning.get("updateTime"):
            line += f", updated {warning['updateTime']}"
        # Optional: only some warnings have an expiry time.
        if warning.get("expireTime"):
            line += f", expires {warning['expireTime']}"
        lines.append(line)
    return "\n".join(lines)


def slim_warning_info(data: dict) -> str:
    """Full text of warnings in force: one paragraph per warning."""
    # HKO sends {} when no warning is in force; anything else must have "details".
    if not data:
        return ""
    blocks = []
    for detail in data["details"]:
        text = " ".join(_texts(detail["contents"]))
        blocks.append(f"[Updated {detail['updateTime']}] {text}")
    return "\n\n".join(blocks)


def slim_swt(data: dict) -> str:
    """Special weather tips: one line per tip. {"swt": []} means none."""
    return "\n".join(
        f"[Updated {tip['updateTime']}] {tip['desc']}" for tip in data["swt"]
    )


@dataclass(frozen=True)
class Dataset:
    """Everything specific to one HKO dataType, kept in one place."""

    slim: Callable[[dict], str]
    # Returned when slim() produces nothing. None: these datasets always have content.
    empty_message: str | None = None


NO_WARNINGS = "No weather warnings in force."

DATASETS = {
    "rhrread": Dataset(slim_rhrread),
    "flw": Dataset(slim_flw),
    "fnd": Dataset(slim_fnd),
    "warnsum": Dataset(slim_warnsum, NO_WARNINGS),
    "warningInfo": Dataset(slim_warning_info, NO_WARNINGS),
    "swt": Dataset(slim_swt, "No special weather tips in force."),
}


def slim(
    data_type: str,
    data: dict,
    days: int | None = None,
    date: str | None = None,
    stations: list[str] | None = None,
) -> str:
    """Return the trimmed text for one HKO dataset.

    Args:
        data_type: HKO dataset type.
        data: Raw HKO API response.
        days: Number of forecast days to include for fnd. None includes all
            days. Other datasets ignore this parameter.
        date: Select one fnd forecast by date (YYYYMMDD). Omit days when using date.
        stations: Select rhrread readings by station or rainfall district names.

    Raises KeyError or TypeError when HKO's format is not what this module expects.
    """
    dataset = DATASETS[data_type]
    if data_type == "fnd":
        text = slim_fnd(data, days=days, date=date)
    elif data_type == "rhrread":
        text = slim_rhrread(data, stations=stations)
    else:
        text = dataset.slim(data)

    # Covers both an empty reply ({} or {"swt": []}) and one with only cancelled warnings.
    if not text and dataset.empty_message:
        return dataset.empty_message
    return text
