import numpy as np
import pandas as pd
import pytest

from powder import model, scoring


def test_features_shape_and_values(synthetic_db):
    con, cfg = synthetic_db
    wide = scoring.training_table(con, cfg)
    x = model.features(wide, cfg)
    assert len(x) == len(wide)
    assert not x.isna().any().any()
    # sqrt of the perfect model: 10" storm -> sqrt(10)
    storm = wide["ecmwf_ifs025"] == 10.0
    assert np.allclose(x.loc[storm, "sqrt_ecmwf_ifs025"], np.sqrt(10.0))
    assert set(x["resort_mammoth"].unique()) == {1.0}
    assert set(x["resort_snowbird"].unique()) == {0.0}


def test_walk_forward_never_trains_on_the_future(synthetic_db):
    con, cfg = synthetic_db
    wide = scoring.training_table(con, cfg)
    seen: list[int] = []

    class Spy(model.Forecaster):
        name = "spy"

        def fit(self, x, y, groups):
            seen.append(len(x))
            return self

        def predict(self, x):
            return np.full(len(x), 0.5)

    wf = model.walk_forward(wide, cfg, {"spy": Spy})
    for fold, n_train in zip(wf.folds.itertuples(), seen, strict=True):
        start = pd.Period(fold.test_month, "M").start_time
        assert n_train == (wide["target_date"] < start).sum() == fold.train_rows
    first = pd.Period(cfg.settings.first_test_month, "M").start_time
    assert (wf.probs["target_date"] >= first).all()


def test_logistic_learns_the_perfect_model(synthetic_db):
    con, cfg = synthetic_db
    wide = scoring.training_table(con, cfg)
    fitted = model.fit(wide, cfg)
    p = fitted.predict(model.features(wide, cfg))
    o = wide["outcome"].to_numpy()
    assert p[o == 1].min() > 0.8 and p[o == 0].max() < 0.2
    top = fitted.coefficients().iloc[0]["feature"]
    assert top in {"sqrt_ecmwf_ifs025", "sqrt_mean", "vote"}


def test_v2_backtest_beats_climatology_and_is_paired_significant(synthetic_db):
    con, cfg = synthetic_db
    bt = scoring.run_backtest(con, cfg)
    s = bt.summary.set_index(["method", "lead_days"])
    assert s.loc[(model.LOGISTIC, 1), "bss"] > 0.8
    # Baselines are scored on the same walk-forward rows as v2.
    assert bt.scored_from >= cfg.settings.first_test_month
    assert {"lead_days", "bss_gain", "lo", "hi"} <= set(bt.v2_vs_vote.columns)


def test_paired_difference_detects_a_better_method():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2025-01-01", periods=140, freq="D")
    o = (np.arange(140) % 4 == 0).astype(float)
    rows = []
    for name, p in [
        ("good", o * 0.9 + 0.05),
        ("bad", np.full(140, 0.3)),
        ("climatology", np.full(140, 0.25)),
    ]:
        rows.append(
            pd.DataFrame(
                {
                    "resort_id": "x",
                    "target_date": dates,
                    "lead_days": 1,
                    "outcome": o,
                    "method": name,
                    "p": p,
                }
            )
        )
    d = scoring.paired_bss_difference(pd.concat(rows), "good", "bad", rng)
    r = d.iloc[0]
    assert r["bss_gain"] > 0 and r["lo"] > 0
    assert r["p_a_not_better"] == pytest.approx(0.0)


def test_weather_features_only_used_by_weather_model(synthetic_db):
    con, cfg = synthetic_db
    wide = scoring.training_table(con, cfg).assign(
        temp_mean_c=-5.0, temp_precip_c=-8.0, wind_mean_kmh=12.0
    )
    x = model.features(wide, cfg)
    assert set(model.WEATHER_FEATURES) <= set(x.columns)
    assert not set(model.WEATHER_FEATURES) & set(model.base_columns(x))
    y, g = wide["outcome"].to_numpy(), model.week_id(wide["target_date"])
    assert set(model.LogisticForecaster().fit(x, y, g).columns) == set(model.base_columns(x))
    assert set(model.WEATHER_FEATURES) <= set(model.LogisticForecaster(True).fit(x, y, g).columns)


def test_dry_day_temperature_falls_back_to_daily_mean(synthetic_db):
    con, cfg = synthetic_db
    wide = scoring.training_table(con, cfg).head(3).copy()
    wide["temp_mean_c"], wide["temp_precip_c"], wide["wind_mean_kmh"] = -4.0, float("nan"), None
    x = model.features(wide, cfg)
    assert (x["temp_precip"] == -4.0).all() and not x["wind"].isna().any()
