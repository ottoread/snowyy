"""Ground truth from NRCS SNOTEL stations (AWDB REST API).

SNWD = snow depth (inches), WTEQ = snow water equivalent (inches). The daily value stamped
day D behaves like an *end-of-day* reading: it already includes D's snowfall. Measured with
`powder check-alignment`; see truth.NETWORK_ALIGN_OFFSET.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from powder.http import get_json

AWDB_URL = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1/data"
ELEMENTS = {"SNWD": "snow_depth_in", "WTEQ": "swe_in"}


def fetch(station_id: str, start: date, end: date) -> list:
    return get_json(
        AWDB_URL,
        {
            "stationTriplets": station_id,
            "elements": ",".join(ELEMENTS),
            "duration": "DAILY",
            "beginDate": start.isoformat(),
            "endDate": end.isoformat(),
        },
    )


def parse(payload: list) -> pd.DataFrame:
    """One row per day with snow_depth_in and swe_in (NaN where missing)."""
    series = {}
    for station in payload:
        for block in station.get("data", []):
            col = ELEMENTS.get(block["stationElement"]["elementCode"])
            if col is None:
                continue
            series[col] = pd.Series(
                {date.fromisoformat(v["date"][:10]): v.get("value") for v in block["values"]},
                dtype="float64",
            )
    df = pd.DataFrame(series)
    for col in ELEMENTS.values():
        if col not in df:
            df[col] = float("nan")
    df.index.name = "obs_date"
    return df.reset_index()[["obs_date", "snow_depth_in", "swe_in"]]
