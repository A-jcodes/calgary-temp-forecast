"""Pull daily Calgary weather from Open-Meteo (free, no API key)."""

from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

from . import config

COLUMN_MAP = {
    "time": "date",
    "temperature_2m_mean": "temp_mean",
    "temperature_2m_max": "temp_max",
    "temperature_2m_min": "temp_min",
    "precipitation_sum": "precip",
    "wind_speed_10m_max": "wind_max",
}


def _get(url: str, params: dict) -> dict:
    for attempt in range(3):
        try:
            resp = requests.get(url, params=params, timeout=60)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException:
            if attempt == 2:
                raise
    raise RuntimeError("unreachable")


def _to_frame(payload: dict, source: str) -> pd.DataFrame:
    df = pd.DataFrame(payload["daily"]).rename(columns=COLUMN_MAP)
    df["source"] = source
    df["fetched_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return df.dropna(subset=["temp_mean"])


def fetch_archive(start: str, end: str) -> pd.DataFrame:
    """Historical reanalysis. Lags real time by about 5 days."""
    payload = _get(config.ARCHIVE_URL, {
        "latitude": config.LATITUDE, "longitude": config.LONGITUDE,
        "start_date": start, "end_date": end,
        "daily": ",".join(config.DAILY_VARS), "timezone": config.TIMEZONE,
    })
    return _to_frame(payload, "archive")


def fetch_recent(today: date) -> pd.DataFrame:
    """Last few complete days. Today is dropped because it isn't over yet."""
    payload = _get(config.FORECAST_URL, {
        "latitude": config.LATITUDE, "longitude": config.LONGITUDE,
        "past_days": config.RECENT_DAYS, "forecast_days": 1,
        "daily": ",".join(config.DAILY_VARS), "timezone": config.TIMEZONE,
    })
    df = _to_frame(payload, "recent")
    return df[df["date"] < today.isoformat()]


def pull(latest_stored: str | None, today: date) -> pd.DataFrame:
    """Everything that is new since the last run (or the full history on run one)."""
    frames = []
    archive_end = today - timedelta(days=6)
    if latest_stored is None:
        frames.append(fetch_archive(config.HISTORY_START, archive_end.isoformat()))
    elif latest_stored < (today - timedelta(days=config.RECENT_DAYS)).isoformat():
        # The job missed several days: fill the gap from the archive.
        start = (date.fromisoformat(latest_stored) + timedelta(days=1)).isoformat()
        if start <= archive_end.isoformat():
            frames.append(fetch_archive(start, archive_end.isoformat()))
    frames.append(fetch_recent(today))
    return pd.concat(frames).drop_duplicates("date", keep="last")
