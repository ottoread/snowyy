import numpy as np
import pandas as pd
import pytest

from powder import db
from powder.config import load_config


@pytest.fixture
def synthetic_db():
    """A tiny world: one resort where it dumps every 4th day and one model knows it."""
    cfg = load_config()
    con = db.connect(":memory:")
    rng = np.random.default_rng(0)
    resort = "mammoth"

    # Observations: climatology years + backtest season, depth rising 10" on storm days.
    days = pd.date_range("2020-11-01", "2025-04-30", freq="D")
    storm = (np.arange(len(days)) % 4) == 0
    # Start-of-day readings: a storm on day i first shows in the reading on day i+1.
    gain = np.where(storm, 10.0, 0.0)
    depth = 20 + np.concatenate([[0.0], np.cumsum(gain)[:-1]])
    obs = pd.DataFrame(
        {
            "resort_id": resort,
            "station_id": "MHP",
            "obs_date": days.date,
            "snow_depth_in": depth,
            "swe_in": depth / 10,
        }
    )
    db.upsert_observations(con, obs)

    # Forecasts in the backtest season: snow on day D shows up between readings D and D+1.
    bt = [d for d in days if d >= pd.Timestamp(cfg.settings.backtest_start)]
    rows = []
    for d in bt:
        i = days.get_loc(d)
        truth = 10.0 if storm[i] else 0.0
        for m in cfg.settings.models:
            noise = 0.0 if m == "ecmwf_ifs025" else rng.normal(0, 6)
            for lead in cfg.settings.lead_days:
                rows.append(
                    {
                        "resort_id": resort,
                        "model": m,
                        "source": "archive",
                        "target_date": d.date(),
                        "lead_days": lead,
                        "snowfall_in": max(0.0, truth + noise),
                        "precip_in": None,
                        "derived_hours": 0,
                        "hours": 24,
                    }
                )
    db.upsert_forecasts(con, pd.DataFrame(rows))
    return con, cfg
