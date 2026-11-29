from datetime import date

import pandas as pd
import pytest
import requests

from powder import units
from powder.alerts import Alert
from powder.sources import slf

TZ = "Europe/Zurich"  # UTC+1 in winter


def test_daily_depth_uses_median_around_local_midnight():
    # Local midnight Jan 2 = 23:00 UTC Jan 1. Readings 22:30-00:00 UTC are within 1h.
    times = [
        "2025-01-01T22:30Z",
        "2025-01-01T23:00Z",
        "2025-01-01T23:30Z",
        "2025-01-02T00:00Z",
        "2025-01-02T11:00Z",
    ]
    hs = [100.0, 102.0, 999.0, 104.0, 50.0]  # one glitch, one midday reading
    out = slf.daily_depth(times, hs, TZ)
    assert out["obs_date"].tolist() == [date(2025, 1, 2)]
    # median of 100, 102, 999, 104 = 103 cm; the midday reading is ignored.
    assert out["snow_depth_in"].iloc[0] == pytest.approx(103 / 2.54)


def test_daily_depth_needs_two_readings():
    out = slf.daily_depth(["2025-01-01T23:00Z"], [100.0], TZ)
    assert out.empty


def test_parse_history_csv():
    raw = (
        b"station_code,measure_date,hyear,HS,TA_30MIN_MEAN\n"
        b"MAE2,2025-01-01 22:30:00+00:00,2025,50.8,-3\n"
        b"MAE2,2025-01-01 23:30:00+00:00,2025,50.8,-3\n"
        b"MAE2,2025-01-02 22:30:00+00:00,2025,,-3\n"
    )
    out = slf.parse_history(raw, TZ)
    assert out["obs_date"].tolist() == [date(2025, 1, 2)]
    assert out["snow_depth_in"].iloc[0] == pytest.approx(20.0)
    assert out["swe_in"].isna().all()


def test_fetch_live_404_falls_back_to_empty(monkeypatch):
    resp = requests.Response()
    resp.status_code = 404

    def boom(*a, **k):
        raise requests.HTTPError("404", response=resp)

    monkeypatch.setattr(slf, "get_json", boom)
    assert slf.fetch_live("SCH2") == []


def test_units():
    assert units.snow(6.0, metric=True) == "15 cm"
    assert units.snow(6.0, metric=False) == '6.0"'
    assert units.threshold(6.0, metric=True) == "15 cm"
    assert units.elevation(7093, metric=True) == "2,162 m"


def test_metric_alert_message():
    a = Alert(
        "wengen",
        "Wengen–Männlichen",
        date(2026, 12, 1),
        0.42,
        None,
        {"GFS": 8.0, "ECMWF": 4.0},
        6.0,
        metric=True,
    )
    msg = a.message()
    assert "42% chance of 15 cm+" in msg and "GFS 20 cm" in msg and "ECMWF 10 cm" in msg
    assert pd.notna(msg)
