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


def slim_rhrread(data: dict) -> str:
    """Current weather report: readings by station or district, plus any notices."""
    lines = [f"Updated: {data['updateTime']}"]

    temperature = data["temperature"]["data"]
    if temperature:
        unit = temperature[0]["unit"]
        readings = ", ".join(f"{t['place']} {t['value']}" for t in temperature)
        lines.append(f"Temperature ({unit}): {readings}")

    humidity = data["humidity"]["data"]
    if humidity:
        readings = ", ".join(f"{h['place']} {h['value']}%" for h in humidity)
        lines.append(f"Humidity: {readings}")

    rainfall = data["rainfall"]
    # main == "TRUE" marks a gauge under maintenance, so it has no reading.
    working = [r for r in rainfall["data"] if r["main"] != "TRUE"]
    down = [r["place"] for r in rainfall["data"] if r["main"] == "TRUE"]
    wet = [r for r in working if r["max"] > 0]
    period = f"{rainfall['startTime']} to {rainfall['endTime']}"
    if wet:
        amounts = ", ".join(f"{r['place']} {_rain_amount(r)}" for r in wet)
        lines.append(f"Rainfall {period} (mm): {amounts}")
    else:
        lines.append(f"Rainfall {period}: none recorded in any district")
    if down:
        lines.append(f"Rain gauges under maintenance: {', '.join(down)}")

    # uvindex is "" when there is no reading (e.g. at night), otherwise a dict.
    uvindex = data["uvindex"]
    if uvindex == "":
        lines.append("UV index: no reading (none is issued at night)")
    else:
        readings = ", ".join(
            f"{u['place']} {u['value']} ({u['desc']})" for u in uvindex["data"]
        )
        lines.append(f"UV index ({uvindex['recordDesc']}): {readings}")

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


def slim_fnd(data: dict) -> str:
    """Nine-day forecast: one line per day. Icons, sea and soil temperature are dropped."""
    lines = [f"Updated: {data['updateTime']}"]
    lines += [f"General situation: {text}" for text in _texts(data["generalSituation"])]

    for day in data["weatherForecast"]:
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


def slim(data_type: str, data: dict) -> str:
    """Return the trimmed text for one HKO dataset.

    Raises KeyError or TypeError when HKO's format is not what this module expects.
    """
    dataset = DATASETS[data_type]
    text = dataset.slim(data)
    # Covers both an empty reply ({} or {"swt": []}) and one with only cancelled warnings.
    if not text and dataset.empty_message:
        return dataset.empty_message
    return text
