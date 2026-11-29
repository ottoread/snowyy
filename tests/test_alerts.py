from datetime import date

import pandas as pd
import pytest

from powder import alerts, db
from powder.config import load_config


@pytest.fixture
def setup():
    cfg = load_config()
    con = db.connect(":memory:")
    return con, cfg


def _live(rows):
    base = {"gfs_seamless": 7.0, "ecmwf_ifs025": 6.0, "icon_seamless": 5.0, "gem_seamless": 8.0}
    return pd.DataFrame([{**base, **r} for r in rows]).assign(
        target_date=lambda d: pd.to_datetime(d["target_date"])
    )


def test_threshold_and_same_day_filter(setup):
    con, cfg = setup
    live = _live(
        [
            {"resort_id": "mammoth", "target_date": "2026-12-01", "lead_days": 1, "p_powder": 0.6},
            {
                "resort_id": "palisades",
                "target_date": "2026-12-01",
                "lead_days": 1,
                "p_powder": 0.1,
            },
            {"resort_id": "kirkwood", "target_date": "2026-11-30", "lead_days": 0, "p_powder": 0.9},
        ]
    )
    out = alerts.pending(con, cfg, live)
    assert [a.resort_id for a in out] == ["mammoth"]
    msg = out[0].message()
    assert "Mammoth Mountain" in msg and "60%" in msg and 'GFS 7.0"' in msg


class FakeResp:
    def raise_for_status(self):
        pass


def test_send_records_and_dedupes(setup, monkeypatch):
    con, cfg = setup
    posted = []
    monkeypatch.setattr(
        alerts.requests, "post", lambda url, json, timeout: posted.append(json) or FakeResp()
    )
    row = {"resort_id": "mammoth", "target_date": "2026-12-01", "lead_days": 2}

    first = alerts.pending(con, cfg, _live([{**row, "p_powder": 0.40}]))
    assert alerts.send(con, first, "https://example.invalid/webhook") == 1
    # Same or slightly higher probability next day: no repeat.
    assert alerts.pending(con, cfg, _live([{**row, "p_powder": 0.50}])) == []
    # A big jump re-alerts, mentioning the old value.
    up = alerts.pending(con, cfg, _live([{**row, "p_powder": 0.70}]))
    assert len(up) == 1 and up[0].previous_p == pytest.approx(0.40)
    assert "up from 40%" in up[0].message()
    assert len(posted) == 1
    stored = con.execute("SELECT resort_id, target_date FROM alerts_sent").fetchall()
    assert stored == [("mammoth", date(2026, 12, 1))]


def test_failed_post_is_not_recorded(setup, monkeypatch):
    con, cfg = setup

    class Boom(FakeResp):
        def raise_for_status(self):
            raise alerts.requests.HTTPError("500")

    monkeypatch.setattr(alerts.requests, "post", lambda *a, **k: Boom())
    pend = alerts.pending(
        con,
        cfg,
        _live(
            [{"resort_id": "mammoth", "target_date": "2026-12-01", "lead_days": 1, "p_powder": 0.9}]
        ),
    )
    with pytest.raises(alerts.requests.HTTPError):
        alerts.send(con, pend, "https://example.invalid/webhook")
    assert con.execute("SELECT count(*) FROM alerts_sent").fetchone() == (0,)
