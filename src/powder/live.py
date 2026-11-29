"""Apply the v2 model to today's live forecasts."""

from __future__ import annotations

import pandas as pd

from powder import model, scoring
from powder.config import Config

# The model was trained on leads 1-5. Today (lead 0) and day 6 are clamped to the nearest
# trained lead instead of extrapolating outside the data.
MIN_LEAD, MAX_LEAD = 1, 5


def live_wide(con, cfg: Config) -> pd.DataFrame:
    """Latest live run per resort/model/day, one column of inches per weather model."""
    df = con.execute(
        """
        SELECT resort_id, model, target_date, lead_days, snowfall_in,
               temp_mean_c, temp_precip_c, wind_mean_kmh
        FROM forecasts f
        WHERE source = 'live' AND target_date >= current_date
          AND fetched_at = (SELECT max(fetched_at) FROM forecasts g
                            WHERE g.source = 'live' AND g.resort_id = f.resort_id
                              AND g.model = f.model)
        """
    ).df()
    if df.empty:
        return pd.DataFrame()
    df["target_date"] = pd.to_datetime(df["target_date"])
    models = list(cfg.settings.models)
    wide = df.pivot_table(
        index=["resort_id", "target_date", "lead_days"], columns="model", values="snowfall_in"
    ).reset_index()
    if any(m not in wide for m in models):
        return pd.DataFrame()
    wide = scoring.add_weather(wide.dropna(subset=models), df)
    wide["month"] = wide["target_date"].dt.month
    clim = scoring.climatology(scoring.truth_table(con, cfg), cfg)
    return wide.merge(clim, on=["resort_id", "month"], how="left")


def live_probabilities(con, cfg: Config) -> pd.DataFrame:
    """resort_id, target_date, lead_days, p_powder (v2 logistic), plus model inches."""
    wide = live_wide(con, cfg)
    train = scoring.training_table(con, cfg)
    if wide.empty or train.empty:
        return pd.DataFrame(columns=["resort_id", "target_date", "lead_days", "p_powder"])
    fitted = model.fit(train, cfg)
    x = model.features(wide.assign(lead_days=wide["lead_days"].clip(MIN_LEAD, MAX_LEAD)), cfg)
    return wide.assign(p_powder=fitted.predict(x))
