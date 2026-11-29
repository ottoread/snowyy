"""How much does "rise in sensor depth" undercount real snowfall?

Our ground truth everywhere is the day-on-day rise in automatic snow depth (D4), which
loses snow to settling and melt. The Jungfrau region lets us measure that loss: the SLF
manual study plot at Grindel (1,950 m), where an observer measures new snow on a board
every morning since 1991, is ~1.2 km from the First automatic station (FIR2, 2,111 m).

Manual readings are taken ~07:00 local and cover the previous 24h. We label each one with
the day before (when most of it fell). That leaves a 7-hour mismatch with our midnight
days, so single-day comparisons are noisy. Winter totals aren't affected by the offset.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

from powder import scoring
from powder.config import Config
from powder.http import get_bytes

STUDY_PLOT_URL = "https://measurement-data.slf.ch/study-plot/data/by_station/{code}.csv"
MANUAL_STATION, AUTO_RESORT, TZ = "1GD0", "grindelwald", "Europe/Zurich"
CM_PER_IN = 2.54
MIN_SEASON_DAYS = 150


def manual_new_snow(raw: bytes) -> pd.Series:
    """Daily manual new snow (inches), labelled with the day it mostly fell."""
    df = pd.read_csv(io.BytesIO(raw), usecols=["measure_date", "HN_1D"]).dropna()
    t = pd.to_datetime(df["measure_date"], utc=True).dt.tz_convert(TZ)
    day = (t - pd.Timedelta(days=1)).dt.normalize().dt.tz_localize(None)
    return (df["HN_1D"] / CM_PER_IN).groupby(day.to_numpy()).first()


def compare(manual: pd.Series, auto: pd.Series, threshold_in: float) -> dict:
    j = pd.concat({"manual": manual, "auto": auto}, axis=1).dropna()
    j = j[j.index.month.isin(scoring.WINTER_MONTHS)]
    season = np.where(j.index.month >= 11, j.index.year + 1, j.index.year)
    s = j.groupby(season).agg(
        manual=("manual", "sum"), auto=("auto", "sum"), days=("manual", "size")
    )
    s = s[s["days"] >= MIN_SEASON_DAYS]
    s["ratio"] = s["auto"] / s["manual"]
    big = j[j["manual"] >= threshold_in]
    return {
        "seasons": s,
        "median_ratio": float(s["ratio"].median()),
        "corr_1d": float(j["manual"].corr(j["auto"])),
        "corr_3d": float(j.rolling("3D").sum().corr().loc["manual", "auto"]),
        "manual_powder_days": len(big),
        "auto_agrees": float((big["auto"] >= threshold_in).mean()) if len(big) else float("nan"),
    }


def run(con, cfg: Config) -> dict:
    raw = get_bytes(STUDY_PLOT_URL.format(code=MANUAL_STATION))
    truth = scoring.truth_table(con, cfg)
    auto = truth[truth["resort_id"] == AUTO_RESORT].set_index("obs_date")["new_snow_in"]
    return compare(manual_new_snow(raw), auto, cfg.settings.powder_threshold_in)


def text(r: dict, threshold_in: float) -> str:
    return "\n".join(
        [
            "Grindel manual board (1,950 m) vs First automatic depth gain (2,111 m), winters:",
            r["seasons"].round(2).to_string(),
            f"\nMedian automatic / manual winter total: {r['median_ratio']:.2f}",
            f"Correlation, daily: {r['corr_1d']:.2f}; 3-day totals: {r['corr_3d']:.2f}",
            f'Manual powder days (>= {threshold_in:g}"): {r["manual_powder_days"]}; '
            f'automatic also >= {threshold_in:g}" on {r["auto_agrees"]:.0%} of them',
        ]
    )
