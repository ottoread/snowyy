"""Weather-model forecasts from Open-Meteo.

Two kinds of pull:

* **Archive** (for backtesting): Open-Meteo's Previous Runs API exposes variables like
  ``snowfall_previous_day3``: the value for each hour as forecast by the model run made
  about 3 days earlier. Adding those hours up over a local day gives the 24h snowfall
  that was forecast about 3 days ahead. That gives honest lead-time backtests: we only
  use what a forecaster would actually have seen at the time.
* **Live**: the latest run (no suffix), for the 7-day forecast page.

Snowfall: we use the model's own snowfall output when it has one. Some models (ECMWF on
this API, and GFS before Dec 2024) have no snowfall for some hours. There we derive it as
precipitation x 0.7 cm/mm when the 2m temperature is at or below freezing (+0.5 C slack),
Open-Meteo's own convention. Every daily row records how many of its hours were derived.

Weather context (v3), also per local day:
* temp_mean_c: mean 2m temperature.
* temp_precip_c: 2m temperature weighted by precipitation, i.e. "how cold was it *while it
  was falling*". That's what sets snow density (cold = fluffy = more inches per inch of
  water). Empty on dry days.
* wind_mean_kmh: mean 10m wind. Wind packs and blows snow away from flat sensor sites.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date

import numpy as np
import pandas as pd

from powder.config import Resort
from powder.http import get_json

CM_PER_IN = 2.54
MM_PER_IN = 25.4
SNOW_CM_PER_MM_PRECIP = 0.7
FREEZE_TEMP_C = 0.5

FORECAST_COLUMNS = [
    "target_date",
    "lead_days",
    "snowfall_in",
    "precip_in",
    "derived_hours",
    "hours",
    "temp_mean_c",
    "temp_precip_c",
    "wind_mean_kmh",
]
WET_HOUR_MM = 0.1  # an hour counts as "precipitating" above this


def _suffix(lead: int | None) -> str:
    return "" if lead is None else f"_previous_day{lead}"


def _hourly_vars(leads: Iterable[int | None]) -> list[str]:
    return [
        f"{v}{_suffix(lead)}"
        for lead in leads
        for v in ("snowfall", "precipitation", "temperature_2m", "wind_speed_10m")
    ]


def fetch(
    resort: Resort,
    model: str,
    base_url: str,
    *,
    leads: Iterable[int | None],
    start: date | None = None,
    end: date | None = None,
    forecast_days: int | None = None,
) -> dict:
    """Fetch hourly snowfall/precip/temperature for a resort's truth station."""
    st = resort.station
    params: dict = {
        "latitude": st.lat,
        "longitude": st.lon,
        # Downscale to the station's elevation: temperature, and so rain vs snow,
        # depends strongly on height.
        "elevation": round(st.elevation_m),
        "hourly": ",".join(_hourly_vars(leads)),
        "models": model,
        "timezone": resort.timezone,
    }
    if start and end:
        params["start_date"] = start.isoformat()
        params["end_date"] = end.isoformat()
    if forecast_days:
        params["forecast_days"] = forecast_days
    return get_json(base_url, params)


def hourly_to_daily(times: pd.Series, snow_cm, precip_mm, temp_c, wind_kmh=None) -> pd.DataFrame:
    """Aggregate one hourly series to local-day totals.

    A day only gets a value if *every* hour in it has a usable snowfall (native or
    derived). A partial sum would look like a light-snow forecast, which is worse than
    a missing value.
    """
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(times),
            "snow": pd.to_numeric(pd.Series(snow_cm), errors="coerce"),
            "precip": pd.to_numeric(pd.Series(precip_mm), errors="coerce"),
            "temp": pd.to_numeric(pd.Series(temp_c), errors="coerce"),
            "wind": pd.to_numeric(pd.Series(wind_kmh, dtype="float64"), errors="coerce")
            if wind_kmh is not None
            else np.nan,
        }
    )
    wet = df["precip"].where(df["precip"] > WET_HOUR_MM, 0.0)
    df["wet"] = wet
    df["wet_temp"] = wet * df["temp"]
    derived = np.where(df["temp"] <= FREEZE_TEMP_C, df["precip"] * SNOW_CM_PER_MM_PRECIP, 0.0)
    derived = pd.Series(derived, index=df.index).where(df["precip"].notna() & df["temp"].notna())
    df["is_derived"] = df["snow"].isna() & derived.notna()
    df["snow_final"] = df["snow"].fillna(derived)
    df["target_date"] = df["time"].dt.date

    daily = (
        df.groupby("target_date")
        .agg(
            snow_cm=("snow_final", lambda s: s.sum() if s.notna().all() else np.nan),
            precip_mm=("precip", lambda s: s.sum() if s.notna().all() else np.nan),
            derived_hours=("is_derived", "sum"),
            hours=("time", "size"),
            temp_mean_c=("temp", "mean"),
            wet=("wet", "sum"),
            wet_temp=("wet_temp", "sum"),
            wind_mean_kmh=("wind", "mean"),
        )
        .reset_index()
    )
    daily["temp_precip_c"] = (daily["wet_temp"] / daily["wet"]).where(daily["wet"] > 0)
    daily = daily.drop(columns=["wet", "wet_temp"])
    daily["snowfall_in"] = daily["snow_cm"] / CM_PER_IN
    daily["precip_in"] = daily["precip_mm"] / MM_PER_IN
    return daily.drop(columns=["snow_cm", "precip_mm"])


def parse_archive(payload: dict, leads: Iterable[int]) -> pd.DataFrame:
    """Turn a Previous Runs API response into one row per (target_date, lead_days)."""
    h = payload["hourly"]
    frames = []
    for lead in leads:
        sfx = _suffix(lead)
        daily = hourly_to_daily(
            h["time"],
            h.get(f"snowfall{sfx}"),
            h.get(f"precipitation{sfx}"),
            h.get(f"temperature_2m{sfx}"),
            h.get(f"wind_speed_10m{sfx}"),
        )
        daily["lead_days"] = lead
        frames.append(daily)
    out = pd.concat(frames, ignore_index=True)
    # Drop the 23h/25h edge days a timezone shift can leave at either end of the range.
    out = out[out["hours"] >= 23]
    return out.dropna(subset=["snowfall_in"])[FORECAST_COLUMNS]


def parse_live(payload: dict, issued: date) -> pd.DataFrame:
    """Turn a latest-run response into rows, with lead = target_date - issue date."""
    h = payload["hourly"]
    daily = hourly_to_daily(
        h["time"],
        h.get("snowfall"),
        h.get("precipitation"),
        h.get("temperature_2m"),
        h.get("wind_speed_10m"),
    )
    daily["lead_days"] = [(d - issued).days for d in daily["target_date"]]
    daily = daily[(daily["lead_days"] >= 0) & (daily["hours"] >= 23)]
    return daily.dropna(subset=["snowfall_in"])[FORECAST_COLUMNS]
