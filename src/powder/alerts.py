"""Discord "powder watch" alerts.

An alert goes out when the v2 probability for a resort and day reaches
``alert_threshold`` (0.3 by default: in the 2025-26 walk-forward that caught ~75% of
powder days at 1-2 days ahead, with ~2 in 3 alerts correct; see docs/decisions.md D13).

No spam: each resort/day alerts once, then again only if the probability has risen by
at least RE_ALERT_STEP since the last alert ("upgraded: 35% -> 60%").

The webhook URL comes from the POWDER_DISCORD_WEBHOOK environment variable and is never
stored in the repo. Without it, `powder alert` only prints what it would send.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date

import pandas as pd
import requests

from powder import units
from powder.config import Config

WEBHOOK_ENV = "POWDER_DISCORD_WEBHOOK"
RE_ALERT_STEP = 0.15

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts_sent (
    resort_id   VARCHAR NOT NULL,
    target_date DATE    NOT NULL,
    p_powder    DOUBLE  NOT NULL,
    sent_at     TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (resort_id, target_date)
);
"""


@dataclass(frozen=True)
class Alert:
    resort_id: str
    resort_name: str
    target_date: date
    p_powder: float
    previous_p: float | None
    inches: dict[str, float]
    threshold_in: float = 6.0
    metric: bool = False

    def message(self) -> str:
        day = pd.Timestamp(self.target_date).strftime("%a %-d %b")
        pct = round(self.p_powder * 100)
        thr = units.threshold(self.threshold_in, self.metric)
        head = f"❄️ **Powder watch: {self.resort_name}, {day}**: {pct}% chance of {thr}+"
        if self.previous_p is not None:
            head += f" (up from {round(self.previous_p * 100)}%)"
        models = ", ".join(f"{k} {units.snow(v, self.metric)}" for k, v in self.inches.items())
        return f"{head}\nModel snowfall: {models}"


def pending(con, cfg: Config, live: pd.DataFrame) -> list[Alert]:
    """Alerts that should go out now, given live probabilities and what was already sent."""
    con.execute(SCHEMA)
    if live.empty:
        return []
    sent = con.execute("SELECT resort_id, target_date, p_powder FROM alerts_sent").df()
    last = {
        (r.resort_id, pd.Timestamp(r.target_date).date()): r.p_powder for r in sent.itertuples()
    }
    resorts = {r.id: r for r in cfg.resorts}
    out = []
    # Lead >= 1 only: an alert about today arrives after the snow has started falling.
    hot = live[(live["p_powder"] >= cfg.settings.alert_threshold) & (live["lead_days"] >= 1)]
    for row in hot.sort_values(["target_date", "resort_id"]).itertuples():
        d = pd.Timestamp(row.target_date).date()
        prev = last.get((row.resort_id, d))
        if prev is not None and row.p_powder < prev + RE_ALERT_STEP:
            continue
        inches = {m.split("_")[0].upper(): float(getattr(row, m)) for m in cfg.settings.models}
        out.append(
            Alert(
                row.resort_id,
                resorts[row.resort_id].name,
                d,
                float(row.p_powder),
                prev,
                inches,
                cfg.settings.powder_threshold_in,
                resorts[row.resort_id].metric,
            )
        )
    return out


def send(con, alerts: list[Alert], webhook_url: str, timeout: float = 20.0) -> int:
    """Post alerts to Discord and record each one only after Discord accepts it."""
    con.execute(SCHEMA)
    sent = 0
    for a in alerts:
        resp = requests.post(webhook_url, json={"content": a.message()}, timeout=timeout)
        resp.raise_for_status()
        con.execute(
            "INSERT OR REPLACE INTO alerts_sent (resort_id, target_date, p_powder) "
            "VALUES (?, ?, ?)",
            [a.resort_id, a.target_date, a.p_powder],
        )
        sent += 1
    return sent


def webhook_from_env() -> str | None:
    return os.environ.get(WEBHOOK_ENV) or None
