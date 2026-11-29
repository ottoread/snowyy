"""DuckDB storage: one local file, fast analytics, easy to move to Postgres later."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "powder.duckdb"

SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (
    resort_id     VARCHAR NOT NULL,
    model         VARCHAR NOT NULL,
    source        VARCHAR NOT NULL,   -- 'archive' (Previous Runs API) or 'live'
    target_date   DATE    NOT NULL,   -- local calendar day the snow falls on
    lead_days     INTEGER NOT NULL,   -- how many days ahead the forecast was made
    snowfall_in   DOUBLE,
    precip_in     DOUBLE,
    derived_hours INTEGER,            -- hours where snowfall came from precip + temperature
    hours         INTEGER,
    temp_mean_c   DOUBLE,             -- v3 weather context (see sources/openmeteo.py)
    temp_precip_c DOUBLE,
    wind_mean_kmh DOUBLE,
    fetched_at    TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (resort_id, model, source, target_date, lead_days)
);

CREATE TABLE IF NOT EXISTS observations (
    resort_id     VARCHAR NOT NULL,
    station_id    VARCHAR NOT NULL,
    obs_date      DATE    NOT NULL,   -- start-of-day sensor reading
    snow_depth_in DOUBLE,
    swe_in        DOUBLE,
    fetched_at    TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (resort_id, obs_date)
);
"""

FORECAST_COLS = [
    "resort_id",
    "model",
    "source",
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
# Columns added after the first release; existing databases get them on connect.
MIGRATIONS = [
    "ALTER TABLE forecasts ADD COLUMN IF NOT EXISTS temp_mean_c DOUBLE",
    "ALTER TABLE forecasts ADD COLUMN IF NOT EXISTS temp_precip_c DOUBLE",
    "ALTER TABLE forecasts ADD COLUMN IF NOT EXISTS wind_mean_kmh DOUBLE",
]
OBS_COLS = ["resort_id", "station_id", "obs_date", "snow_depth_in", "swe_in"]


def connect(path: Path | str = DEFAULT_DB) -> duckdb.DuckDBPyConnection:
    path = Path(path)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(SCHEMA)
    for stmt in MIGRATIONS:
        con.execute(stmt)
    return con


def _upsert(con: duckdb.DuckDBPyConnection, table: str, cols: list[str], df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    # Optional columns a caller didn't supply are stored as NULL.
    frame = df.reindex(columns=cols)  # noqa: F841 (read by DuckDB by name below)
    col_list = ", ".join(cols)
    con.execute(f"INSERT OR REPLACE INTO {table} ({col_list}) SELECT {col_list} FROM frame")
    return len(df)


def upsert_forecasts(con, df: pd.DataFrame) -> int:
    return _upsert(con, "forecasts", FORECAST_COLS, df)


def upsert_observations(con, df: pd.DataFrame) -> int:
    return _upsert(con, "observations", OBS_COLS, df)
