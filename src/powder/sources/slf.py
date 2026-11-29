"""Ground truth from Swiss IMIS automatic snow stations (WSL Institute for Snow and
Avalanche Research SLF). Data licence: CC BY 4.0, with attribution required wherever it's
shown ("Data: WSL Institute for Snow and Avalanche Research SLF").

* History: one CSV per station at measurement-data.slf.ch (30-minute readings since the
  1990s, refreshed daily).
* Live: the measurement API, which serves only the last 1, 3 or 7 days.

HS = snow height in cm, measured every 30 minutes. We turn that into one *start-of-day*
depth per local calendar day: the median of readings within an hour of local midnight.
The median shrugs off a single bad ultrasonic reading. Start-of-day matches the CDEC
convention, so these stations use align offset 1 (see truth.NETWORK_ALIGN_OFFSET).
IMIS snow stations don't measure SWE, so swe_in is left empty.
"""

from __future__ import annotations

import io
import logging

import pandas as pd
import requests

from powder.http import get_bytes, get_json

log = logging.getLogger(__name__)

HISTORY_URL = "https://measurement-data.slf.ch/imis/data/by_station/{code}.csv"
LIVE_URL = "https://measurement-api.slf.ch/public/api/imis/station/{code}/measurements"
CM_PER_IN = 2.54
MIDNIGHT_WINDOW_MIN = 60
MIN_READINGS = 2
COLUMNS = ["obs_date", "snow_depth_in", "swe_in"]


def fetch_history(code: str) -> bytes:
    return get_bytes(HISTORY_URL.format(code=code), timeout=300)


def fetch_live(code: str) -> list:
    """Last 7 days. Returns [] if the station isn't in the live feed (e.g. SCH2 was
    missing in Nov 2026 while its history file kept updating); history then covers it."""
    try:
        return get_json(LIVE_URL.format(code=code), {"period_in_days": 7})
    except requests.HTTPError as e:
        if getattr(e.response, "status_code", None) == 404:
            log.warning("SLF live feed has no station %s; using history only", code)
            return []
        raise


def daily_depth(times_utc, hs_cm, tz: str) -> pd.DataFrame:
    """Start-of-day snow depth (inches) per local date from sub-daily readings."""
    df = pd.DataFrame(
        {
            "t": pd.to_datetime(pd.Series(times_utc), utc=True),
            "hs": pd.to_numeric(pd.Series(hs_cm), errors="coerce"),
        }
    ).dropna()
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    local = df["t"].dt.tz_convert(tz)
    minutes = local.dt.hour * 60 + local.dt.minute
    near = (minutes >= 24 * 60 - MIDNIGHT_WINDOW_MIN) | (minutes <= MIDNIGHT_WINDOW_MIN)
    df = df[near.to_numpy()]
    # 23:xx readings belong to the *next* day's start; shifting by the window does that.
    day = (local[near] + pd.Timedelta(minutes=MIDNIGHT_WINDOW_MIN)).dt.date
    g = df.assign(obs_date=day.to_numpy()).groupby("obs_date")["hs"]
    out = pd.DataFrame({"hs": g.median(), "n": g.size()})
    out = out[out["n"] >= MIN_READINGS]
    return pd.DataFrame(
        {
            "obs_date": out.index,
            "snow_depth_in": (out["hs"] / CM_PER_IN).to_numpy(),
            "swe_in": float("nan"),
        }
    )


def parse_history(raw: bytes, tz: str) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), usecols=["measure_date", "HS"])
    return daily_depth(df["measure_date"], df["HS"], tz)


def parse_live(payload: list, tz: str) -> pd.DataFrame:
    if not payload:
        return pd.DataFrame(columns=COLUMNS)
    return daily_depth([r["measure_date"] for r in payload], [r.get("HS") for r in payload], tz)
