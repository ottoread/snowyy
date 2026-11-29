from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from powder import db, scoring
from powder.config import load_config
from powder.ingest import date_chunks, winter_ranges


def test_brier_and_skill():
    o = np.array([1, 0, 0, 1])
    assert scoring.brier(o, o) == 0
    assert scoring.brier(np.full(4, 0.5), o) == 0.25
    assert scoring.brier_skill(o, np.full(4, 0.5), o) == 1.0
    assert scoring.brier_skill(np.full(4, 0.5), np.full(4, 0.5), o) == 0.0


def test_reliability_bins():
    p = np.array([0.05, 0.05, 0.95, 0.95])
    o = np.array([0, 0, 1, 1])
    t = scoring.reliability_table(p, o)
    assert t["obs_freq"].tolist() == [0.0, 1.0]
    assert t["n"].tolist() == [2, 2]


def test_date_chunks_cover_range_without_overlap():
    chunks = list(date_chunks(date(2025, 1, 1), date(2025, 1, 10), 4))
    assert chunks == [
        (date(2025, 1, 1), date(2025, 1, 4)),
        (date(2025, 1, 5), date(2025, 1, 8)),
        (date(2025, 1, 9), date(2025, 1, 10)),
    ]


def test_winter_ranges_skip_summer():
    rngs = list(winter_ranges(date(2024, 11, 15), date(2025, 12, 31)))
    assert rngs == [
        (date(2024, 11, 15), date(2025, 5, 15)),
        (date(2025, 11, 1), date(2025, 12, 31)),
    ]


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


def test_backtest_rewards_the_perfect_model(synthetic_db):
    con, cfg = synthetic_db
    bt = scoring.run_backtest(con, cfg)
    s = bt.summary.set_index(["method", "lead_days"])
    assert s.loc[("ecmwf_ifs025 yes/no", 1), "bss"] == pytest.approx(1.0)
    assert s.loc[("ecmwf_ifs025 yes/no", 1), "pod"] == 1.0
    assert s.loc[("climatology", 1), "bss"] == pytest.approx(0.0)
    assert (bt.amounts.query("model == 'ecmwf_ifs025'")["mae_in"] == 0).all()


def test_alignment_check_prefers_offset_one(synthetic_db):
    con, cfg = synthetic_db
    a = scoring.alignment_check(con, cfg).set_index("resort_id")
    assert a.loc["mammoth"].idxmax() == 1


def test_upsert_is_idempotent():
    con = db.connect(":memory:")
    obs = pd.DataFrame(
        {
            "resort_id": ["x"],
            "station_id": ["s"],
            "obs_date": [date(2025, 1, 1)],
            "snow_depth_in": [10.0],
            "swe_in": [1.0],
        }
    )
    db.upsert_observations(con, obs)
    db.upsert_observations(con, obs.assign(snow_depth_in=12.0))
    assert con.execute("SELECT count(*), max(snow_depth_in) FROM observations").fetchone() == (
        1,
        12.0,
    )


def test_climatology_has_no_lookahead(synthetic_db):
    con, cfg = synthetic_db
    truth = scoring.truth_table(con, cfg)
    # Poison the backtest period: if climatology looked at it, January's rate would change.
    poisoned = truth.copy()
    after = poisoned["obs_date"] >= pd.Timestamp(cfg.settings.backtest_start)
    poisoned.loc[after, "new_snow_in"] = 99.0
    a = scoring.climatology(truth, cfg)
    b = scoring.climatology(poisoned, cfg)
    pd.testing.assert_frame_equal(a, b)
    assert (date.today() - timedelta(days=1)) > cfg.settings.backtest_start


def test_truth_table_uses_each_networks_alignment():
    """SNOTEL values are end-of-day, CDEC start-of-day (found by check-alignment)."""
    cfg = load_config()
    con = db.connect(":memory:")
    days = [date(2025, 1, 1), date(2025, 1, 2), date(2025, 1, 3)]
    for resort, station in [("palisades", "784:CA:SNTL"), ("mammoth", "MHP")]:
        obs = pd.DataFrame(
            {
                "resort_id": resort,
                "station_id": station,
                "obs_date": days,
                "snow_depth_in": [40.0, 50.0, 50.0],
                "swe_in": [10.0, 11.0, 11.0],
            }
        )
        db.upsert_observations(con, obs)
    t = scoring.truth_table(con, cfg).set_index(["resort_id", "obs_date"])["new_snow_in"]
    jan2 = pd.Timestamp("2025-01-02")
    assert t[("palisades", jan2)] == 10.0  # SNOTEL: the 2nd's reading already holds the 2nd's snow
    assert t[("mammoth", jan2)] == 0.0  # CDEC: the 2nd's snow shows in the 3rd's reading
