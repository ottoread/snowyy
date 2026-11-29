"""Pull data from every source into DuckDB."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import date, timedelta

import pandas as pd

from powder import db
from powder.config import Config, Resort
from powder.sources import cdec, openmeteo, slf, snotel

log = logging.getLogger(__name__)

ARCHIVE_CHUNK_DAYS = 90
LIVE_FORECAST_DAYS = 7


def date_chunks(start: date, end: date, days: int) -> Iterator[tuple[date, date]]:
    """Split [start, end] into consecutive inclusive windows of at most `days` days."""
    cur = start
    while cur <= end:
        stop = min(cur + timedelta(days=days - 1), end)
        yield cur, stop
        cur = stop + timedelta(days=1)


def winter_ranges(start: date, end: date) -> Iterator[tuple[date, date]]:
    """Clip [start, end] to ski seasons (Nov 1 - May 15) to avoid fetching summers."""
    for year in range(start.year - 1, end.year + 1):
        s, e = max(date(year, 11, 1), start), min(date(year + 1, 5, 15), end)
        if s <= e:
            yield s, e


def backfill_forecasts(
    con, cfg: Config, start: date, end: date, resorts: list[Resort] | None = None
) -> int:
    total = 0
    for resort in resorts or cfg.resorts:
        for model in cfg.settings.models:
            for ws, we in winter_ranges(start, end):
                for cs, ce in date_chunks(ws, we, ARCHIVE_CHUNK_DAYS):
                    payload = openmeteo.fetch(
                        resort,
                        model,
                        cfg.settings.openmeteo_base_url,
                        leads=cfg.settings.lead_days,
                        start=cs,
                        end=ce,
                    )
                    df = openmeteo.parse_archive(payload, cfg.settings.lead_days)
                    df = df.assign(resort_id=resort.id, model=model, source="archive")
                    n = db.upsert_forecasts(con, df)
                    log.info("archive %s %s %s..%s: %d rows", resort.id, model, cs, ce, n)
                    total += n
    return total


def ingest_live(con, cfg: Config, issued: date | None = None) -> int:
    issued = issued or date.today()
    total = 0
    for resort in cfg.resorts:
        for model in cfg.settings.models:
            payload = openmeteo.fetch(
                resort,
                model,
                cfg.settings.openmeteo_base_url,
                leads=[None],
                forecast_days=LIVE_FORECAST_DAYS,
            )
            df = openmeteo.parse_live(payload, issued)
            df = df.assign(resort_id=resort.id, model=model, source="live")
            total += db.upsert_forecasts(con, df)
            log.info("live %s %s: %d days", resort.id, model, len(df))
    return total


def fetch_observations(resort: Resort, start: date, end: date) -> pd.DataFrame:
    st = resort.station
    if st.network == "snotel":
        df = snotel.parse(snotel.fetch(st.id, start, end))
    elif st.network == "cdec":
        df = cdec.parse(cdec.fetch(st.id, start, end))
    elif st.network == "slf":
        # The live API only covers 7 days; older days come from the history file.
        live = slf.parse_live(slf.fetch_live(st.id), resort.timezone)
        if start >= date.today() - timedelta(days=6):
            df = live
        else:
            hist = slf.parse_history(slf.fetch_history(st.id), resort.timezone)
            df = pd.concat([hist, live]).drop_duplicates("obs_date", keep="last")
        df = df[(df["obs_date"] >= start) & (df["obs_date"] <= end)]
    else:
        raise ValueError(f"Unknown station network: {st.network}")
    return df.assign(resort_id=resort.id, station_id=st.id)


def backfill_observations(con, cfg: Config, start: date, end: date) -> int:
    total = 0
    for resort in cfg.resorts:
        df = fetch_observations(resort, start, end)
        n = db.upsert_observations(con, df)
        log.info("obs %s (%s): %d days", resort.id, resort.station.id, n)
        total += n
    return total
