"""v2: statistical models that turn raw weather-model output into calibrated probabilities.

Why a model at all? v1 showed two fixable problems with the raw "model vote":
  1. It's *underconfident* at the low end: when 1 of 4 models says powder (25%), it
     dumps about 50% of the time.
  2. It throws away information: 5.9" and 0.1" both count as "no".

Main model: logistic regression
-------------------------------
    P(powder) = sigmoid(w . x + b)

One model shared by all resorts and lead times. We only have ~2 seasons (~130 powder
days per lead), so separate models per resort or lead would each see a handful of events
and overfit. Pooling shares strength; resort and lead are still features, so the model
can shift its baseline for each.

Features (see `features`):
  * sqrt(snowfall) from each weather model. Square root compresses big storms, so one
    30" outlier doesn't dominate the fit, and it keeps "0 -> 3 inches" meaningful.
  * mean and spread (std) of those across models. Spread = disagreement = uncertainty.
  * vote: share of models over the threshold (the v1 baseline, kept as an input).
  * lead_days, and lead x mean: forecasts made further ahead should count for less.
  * logit(climatology): the historical base rate for that resort and month.
  * one-hot resort: per-resort offset (e.g. a station that systematically under-reads).

L2 regularisation strength C is chosen *inside each training window* by cross-validation
that holds out whole weeks (storms span days, so day-level CV would leak).

Comparisons, run through the same walk-forward:
  * calibrated vote: logistic regression on just [vote, lead]. Fixes problem 1 only.
  * gradient boosting: shallow trees on the same features. More flexible; the question is
    whether ~130 events per lead is enough data to make that flexibility pay off.

Walk-forward
------------
For each month M from ``first_test_month`` on: train on every day *before* M, predict M.
That's how the model would run live, so no future data leaks into any prediction.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from powder.config import Config

P_CLIP = 1e-3
MIN_TRAIN_EVENTS = 20
CV_FOLDS = 5
C_GRID = np.logspace(-3, 1, 9)

LOGISTIC = "logistic (v2)"
CALIBRATED_VOTE = "calibrated vote (v2)"
BOOSTING = "gradient boosting (v2)"
WEATHER = "logistic + weather (v3)"

WEATHER_FEATURES = ["temp_precip", "sqrt_mean_x_temp", "wind"]


def _logit(p: pd.Series) -> pd.Series:
    p = p.clip(P_CLIP, 1 - P_CLIP)
    return np.log(p / (1 - p))


def week_id(dates: pd.Series) -> np.ndarray:
    iso = pd.to_datetime(dates).dt.isocalendar()
    return (iso["year"].astype(int) * 100 + iso["week"].astype(int)).to_numpy()


def features(wide: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Model inputs from the wide table (one column of inches per weather model)."""
    models = list(cfg.settings.models)
    thr = cfg.settings.powder_threshold_in
    roots = np.sqrt(wide[models].clip(lower=0))
    x = pd.DataFrame(index=wide.index)
    for m in models:
        x[f"sqrt_{m}"] = roots[m]
    x["sqrt_mean"] = roots.mean(axis=1)
    x["sqrt_spread"] = roots.std(axis=1, ddof=0)
    x["vote"] = (wide[models] >= thr).mean(axis=1)
    x["lead_days"] = wide["lead_days"].astype(float)
    x["lead_x_mean"] = x["lead_days"] * x["sqrt_mean"]
    x["logit_clim"] = _logit(wide["p_clim"].fillna(wide["p_clim"].mean()))
    for r in cfg.resorts:
        x[f"resort_{r.id}"] = (wide["resort_id"] == r.id).astype(float)
    if "temp_precip_c" in wide:
        # Temperature while it falls (models' mean); dry days fall back to the daily mean,
        # then to 0 C. Colder snow is fluffier: more inches per inch of water.
        temp = wide["temp_precip_c"].fillna(wide["temp_mean_c"]).fillna(0.0)
        x["temp_precip"] = temp
        # Lets the amount signal depend on temperature: same water, colder -> deeper.
        x["sqrt_mean_x_temp"] = x["sqrt_mean"] * temp
        x["wind"] = wide["wind_mean_kmh"].fillna(wide["wind_mean_kmh"].median()).fillna(0.0)
    return x


def base_columns(x: pd.DataFrame) -> list[str]:
    return [c for c in x.columns if c not in WEATHER_FEATURES]


# ---------------------------------------------------------------------------- models


class Forecaster:
    """Minimal interface every v2 method implements."""

    name: str

    def fit(self, x: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> Forecaster: ...

    def predict(self, x: pd.DataFrame) -> np.ndarray: ...


class LogisticForecaster(Forecaster):
    """L2 logistic regression. ``weather`` decides whether the v3 weather inputs are used."""

    def __init__(self, weather: bool = False):
        self.weather = weather
        self.name = WEATHER if weather else LOGISTIC

    def fit(self, x, y, groups):
        n_folds = min(CV_FOLDS, len(np.unique(groups)))
        folds = list(GroupKFold(n_splits=n_folds).split(x, y, groups))
        self.columns = list(x.columns) if self.weather else base_columns(x)
        x = x[self.columns]
        self.pipe = make_pipeline(
            StandardScaler(),
            LogisticRegressionCV(
                Cs=C_GRID,
                l1_ratios=(0.0,),  # pure L2 (ridge) penalty
                cv=folds,
                scoring="neg_brier_score",  # pick C by the metric we're graded on
                max_iter=5000,
                use_legacy_attributes=False,
            ),
        )
        self.pipe.fit(x, y)
        return self

    def predict(self, x):
        return self.pipe.predict_proba(x[self.columns])[:, 1]

    def coefficients(self) -> pd.DataFrame:
        """Standardised coefficients: effect on log-odds of a 1-std change in each input."""
        lr = self.pipe[-1]
        return (
            pd.DataFrame({"feature": self.columns, "coef": lr.coef_[0]})
            .assign(abs=lambda d: d["coef"].abs())
            .sort_values("abs", ascending=False)
            .drop(columns="abs")
            .reset_index(drop=True)
            .pipe(
                lambda d: pd.concat(
                    [d, pd.DataFrame([{"feature": "C", "coef": float(np.ravel(lr.C_)[0])}])]
                )
            )
        )


class CalibratedVote(Forecaster):
    name = CALIBRATED_VOTE
    COLS = ["vote", "lead_days"]

    def fit(self, x, y, groups):
        self.lr = LogisticRegression(C=1.0, max_iter=1000).fit(x[self.COLS], y)
        return self

    def predict(self, x):
        return self.lr.predict_proba(x[self.COLS])[:, 1]


class BoostingForecaster(Forecaster):
    name = BOOSTING

    def fit(self, x, y, groups):
        self.columns = base_columns(x)  # same inputs as v2 logistic, for a fair comparison
        x = x[self.columns]
        # Deliberately constrained: shallow trees, large leaves, slow learning.
        self.gb = HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.05,
            max_iter=200,
            min_samples_leaf=40,
            l2_regularization=1.0,
            random_state=0,
        ).fit(x, y)
        return self

    def predict(self, x):
        return self.gb.predict_proba(x[self.columns])[:, 1]


FACTORIES: dict[str, Callable[[], Forecaster]] = {
    LOGISTIC: LogisticForecaster,
    WEATHER: lambda: LogisticForecaster(weather=True),
    CALIBRATED_VOTE: CalibratedVote,
    BOOSTING: BoostingForecaster,
}


def fit(wide: pd.DataFrame, cfg: Config, factory=LogisticForecaster) -> Forecaster:
    x = features(wide, cfg)
    return factory().fit(x, wide["outcome"].to_numpy(), week_id(wide["target_date"]))


# ------------------------------------------------------------------------ walk-forward


@dataclass
class WalkForward:
    probs: pd.DataFrame  # resort_id, target_date, lead_days, outcome, method, p
    folds: pd.DataFrame  # one row per test month: train size, events


def walk_forward(
    wide: pd.DataFrame, cfg: Config, factories: dict[str, Callable[[], Forecaster]] = FACTORIES
) -> WalkForward:
    """Expanding-window, month-by-month out-of-sample predictions."""
    wide = wide.reset_index(drop=True)
    x = features(wide, cfg)
    y = wide["outcome"].to_numpy()
    groups = week_id(wide["target_date"])
    month = wide["target_date"].dt.to_period("M")
    first = pd.Period(cfg.settings.first_test_month, "M")

    out, fold_rows = [], []
    for m in sorted(month[month >= first].unique()):
        train = (wide["target_date"] < m.start_time).to_numpy()
        test = (month == m).to_numpy()
        if y[train].sum() < MIN_TRAIN_EVENTS or not test.any():
            continue
        keys = wide.loc[test, ["resort_id", "target_date", "lead_days", "outcome"]]
        for name, factory in factories.items():
            model = factory().fit(x[train], y[train], groups[train])
            out.append(keys.assign(method=name, p=model.predict(x[test])))
        fold_rows.append(
            {
                "test_month": str(m),
                "train_rows": int(train.sum()),
                "train_events": int(y[train].sum()),
                "test_rows": int(test.sum()),
            }
        )
    probs = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return WalkForward(probs=probs, folds=pd.DataFrame(fold_rows))
