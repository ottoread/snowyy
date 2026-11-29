"""Ground truth from California Data Exchange Center (CDEC) snow sensors.

Sensor 18 = snow depth (inches), sensor 3 = snow water equivalent (inches).
Daily (dur_code=D) values are stamped 00:00 and behave as start-of-day readings
(unlike SNOTEL; see truth.NETWORK_ALIGN_OFFSET).
CDEC marks missing data with -9999.
"""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd

from powder.http import get_json

CDEC_URL = "https://cdec.water.ca.gov/dynamicapp/req/JSONDataServlet"
SENSORS = {18: "snow_depth_in", 3: "swe_in"}
MISSING = -9999


def fetch(station_id: str, start: date, end: date) -> list:
    return get_json(
        CDEC_URL,
        {
            "Stations": station_id,
            "SensorNums": ",".join(str(s) for s in SENSORS),
            "dur_code": "D",
            "Start": start.isoformat(),
            "End": end.isoformat(),
        },
    )


def parse(payload: list) -> pd.DataFrame:
    rows = []
    for rec in payload:
        col = SENSORS.get(rec.get("SENSOR_NUM"))
        if col is None:
            continue
        value = rec.get("value")
        if value is None or value == MISSING:
            value = float("nan")
        obs_date = datetime.strptime(rec["date"], "%Y-%m-%d %H:%M").date()
        rows.append({"obs_date": obs_date, "col": col, "value": float(value)})
    if not rows:
        return pd.DataFrame(columns=["obs_date", "snow_depth_in", "swe_in"])
    df = pd.DataFrame(rows).pivot_table(
        index="obs_date", columns="col", values="value", aggfunc="first", dropna=False
    )
    for col in SENSORS.values():
        if col not in df:
            df[col] = float("nan")
    return df.reset_index()[["obs_date", "snow_depth_in", "swe_in"]]
