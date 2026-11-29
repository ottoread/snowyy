"""Backtesting: turn forecasts into powder-day probabilities and grade them honestly.

The question each forecast answers: "Will at least T inches of new snow fall at this
resort on day D?" (T = powder_threshold_in.) A forecast is a probability p, and the
outcome o is 1 if it happened and 0 if not.

Metrics
-------
* **Brier score** = mean((p - o)^2). Lower is better. 0 is perfect.
* **Brier skill score (BSS)** = 1 - Brier / Brier_climatology. The fraction of the
  "always guess the historical rate" error that a method removes. > 0 means it beats
  climatology; < 0 means you'd be better off ignoring it.
* **Reliability**: of all the days a method said "40%", did it snow on about 40% of them?
* For yes/no methods: **POD** (share of powder days we caught) and **FAR** (share of
  our powder calls that were wrong).
* **Amount errors** (MAE, bias) of each model's raw inch forecast against the sensor.

Honesty rules
-------------
* No lookahead: climatology comes only from seasons *before* ``backtest_start``.
* Confidence intervals use a **block bootstrap by week**. Storms last several days and
  hit several resorts at once, so days aren't independent. Resampling single days would
  make the intervals look tighter than they really are.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from powder.config import Config
from powder.truth import NETWORK_ALIGN_OFFSET, new_snow

WINTER_MONTHS = (11, 12, 1, 2, 3, 4)
KEYS = ["resort_id", "target_date", "lead_days", "outcome"]
BOOTSTRAP_SAMPLES = 1000
RNG_SEED = 42


# --------------------------------------------------------------------------- truth


def truth_table(con, cfg: Config, align_offset: int | None = None) -> pd.DataFrame:
    """Daily new snow per resort.

    Each sensor network stamps its daily readings differently (see NETWORK_ALIGN_OFFSET).
    Pass ``align_offset`` only to override that, e.g. in `alignment_check`.
    """
    obs = con.execute("SELECT resort_id, obs_date, snow_depth_in, swe_in FROM observations").df()
    networks = {r.id: r.station.network for r in cfg.resorts}
    frames = [
        new_snow(
            g, align_offset if align_offset is not None else NETWORK_ALIGN_OFFSET[networks[rid]]
        ).assign(resort_id=rid)
        for rid, g in obs.groupby("resort_id")
        if rid in networks
    ]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out["obs_date"] = pd.to_datetime(out["obs_date"])
    return out


def climatology(truth: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """P(powder day) per resort and calendar month, from pre-backtest seasons only."""
    t = truth.dropna(subset=["new_snow_in"])
    t = t[
        (t["obs_date"] >= pd.Timestamp(cfg.settings.climatology_start))
        & (t["obs_date"] < pd.Timestamp(cfg.settings.backtest_start))
    ]
    t = t.assign(
        month=t["obs_date"].dt.month, event=t["new_snow_in"] >= cfg.settings.powder_threshold_in
    )
    return t.groupby(["resort_id", "month"])["event"].mean().rename("p_clim").reset_index()


# ------------------------------------------------------------------- evaluation set


def eval_frame(con, cfg: Config, align_offset: int | None = None) -> pd.DataFrame:
    """Archived forecasts joined to what actually fell. One row per resort/day/lead/model."""
    fc = con.execute(
        "SELECT resort_id, model, target_date, lead_days, snowfall_in, "
        "temp_mean_c, temp_precip_c, wind_mean_kmh "
        "FROM forecasts WHERE source = 'archive' AND target_date >= ?",
        [cfg.settings.backtest_start],
    ).df()
    fc["target_date"] = pd.to_datetime(fc["target_date"])
    truth = truth_table(con, cfg, align_offset)
    df = fc.merge(
        truth, left_on=["resort_id", "target_date"], right_on=["resort_id", "obs_date"], how="inner"
    )
    df = df[df["target_date"].dt.month.isin(WINTER_MONTHS)]
    df = df.dropna(subset=["snowfall_in", "new_snow_in"])
    return df.drop(columns=["obs_date"])


def wide_table(ev: pd.DataFrame, clim: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per resort/day/lead with a column of inches per weather model.

    Only rows where *every* model has a forecast are kept, so all methods are graded on
    exactly the same days.
    """
    models = list(cfg.settings.models)
    wide = ev.pivot_table(
        index=["resort_id", "target_date", "lead_days", "new_snow_in"],
        columns="model",
        values="snowfall_in",
    ).reset_index()
    missing = [m for m in models if m not in wide]
    if missing or wide.empty:
        return pd.DataFrame()
    wide = wide.dropna(subset=models).copy()
    wide = add_weather(wide, ev)
    wide["outcome"] = (wide["new_snow_in"] >= cfg.settings.powder_threshold_in).astype(float)
    wide["month"] = wide["target_date"].dt.month
    return wide.merge(clim, on=["resort_id", "month"], how="left")


WEATHER_COLS = ["temp_mean_c", "temp_precip_c", "wind_mean_kmh"]


def add_weather(wide: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    """Attach the across-model mean of each weather column (if the long table has them)."""
    cols = [c for c in WEATHER_COLS if c in long]
    if not cols:
        return wide
    keys = ["resort_id", "target_date", "lead_days"]
    means = long.groupby(keys)[cols].mean().reset_index()
    return wide.merge(means, on=keys, how="left")


def training_table(con, cfg: Config) -> pd.DataFrame:
    """Every graded resort/day/lead with model inches, climatology and outcome."""
    truth = truth_table(con, cfg)
    return wide_table(eval_frame(con, cfg), climatology(truth, cfg), cfg)


def baseline_probs(wide: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """v1 baselines. Long format: resort, date, lead, outcome, method, p."""
    if wide.empty:
        return pd.DataFrame(columns=KEYS + ["method", "p"])
    thr = cfg.settings.powder_threshold_in
    models = list(cfg.settings.models)
    methods: dict[str, pd.Series] = {"climatology": wide["p_clim"]}
    for m in models:
        methods[f"{m} yes/no"] = (wide[m] >= thr).astype(float)
    methods["model-mean yes/no"] = (wide[models].mean(axis=1) >= thr).astype(float)
    methods["model vote"] = (wide[models] >= thr).mean(axis=1)
    keys = wide[KEYS]
    frames = [keys.assign(method=name, p=vals.to_numpy()) for name, vals in methods.items()]
    return pd.concat(frames, ignore_index=True).dropna(subset=["p"])


def probabilities(ev: pd.DataFrame, clim: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    return baseline_probs(wide_table(ev, clim, cfg), cfg)


# ------------------------------------------------------------------------- metrics


def brier(p: np.ndarray, o: np.ndarray) -> float:
    p, o = np.asarray(p, float), np.asarray(o, float)
    return float(np.mean((p - o) ** 2)) if len(p) else float("nan")


def brier_skill(p: np.ndarray, p_ref: np.ndarray, o: np.ndarray) -> float:
    ref = brier(p_ref, o)
    return float("nan") if ref == 0 or np.isnan(ref) else 1.0 - brier(p, o) / ref


def reliability_table(p: np.ndarray, o: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Observed frequency vs. predicted probability, in equal-width bins."""
    df = pd.DataFrame({"p": p, "o": o})
    edges = np.linspace(0, 1, bins + 1)
    df["bin"] = np.clip(np.digitize(df["p"], edges[1:-1]), 0, bins - 1)
    g = df.groupby("bin").agg(p_mean=("p", "mean"), obs_freq=("o", "mean"), n=("o", "size"))
    return g.reset_index()


def block_bootstrap_bss(
    df: pd.DataFrame, rng: np.random.Generator, samples: int = BOOTSTRAP_SAMPLES
) -> tuple[float, float]:
    """90% CI for BSS, resampling whole ISO weeks (all resorts together)."""
    weeks = df["week"].to_numpy()
    uniq, inv = np.unique(weeks, return_inverse=True)
    if len(uniq) < 5:
        return float("nan"), float("nan")
    p, pr, o = df["p"].to_numpy(), df["p_ref"].to_numpy(), df["outcome"].to_numpy()
    # Per-week error totals let each resample be computed with a bincount.
    se = np.bincount(inv, (p - o) ** 2)
    se_ref = np.bincount(inv, (pr - o) ** 2)
    draws = rng.integers(0, len(uniq), size=(samples, len(uniq)))
    num, den = se[draws].sum(axis=1), se_ref[draws].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        bss = 1 - num / den
    bss = bss[np.isfinite(bss)]
    return float(np.percentile(bss, 5)), float(np.percentile(bss, 95))


def paired_bss_difference(
    probs: pd.DataFrame, a: str, b: str, rng: np.random.Generator, samples: int = BOOTSTRAP_SAMPLES
) -> pd.DataFrame:
    """Is method `a` really better than `b`? BSS(a) - BSS(b) per lead, with a 90% CI.

    Paired: both methods are resampled on the *same* bootstrap weeks, so shared noise
    (a big storm both got right) cancels out. If the interval excludes 0, the gain is
    unlikely to be luck.
    """
    rows = []
    wide = probs.pivot_table(
        index=["resort_id", "target_date", "lead_days", "outcome"], columns="method", values="p"
    ).reset_index()
    for lead, g in wide.groupby("lead_days"):
        if not {a, b, "climatology"} <= set(g.columns):
            continue
        weeks = model_week(g["target_date"])
        uniq, inv = np.unique(weeks, return_inverse=True)
        o = g["outcome"].to_numpy()
        se = {m: np.bincount(inv, (g[m].to_numpy() - o) ** 2) for m in (a, b, "climatology")}
        draws = rng.integers(0, len(uniq), size=(samples, len(uniq)))
        ref = se["climatology"][draws].sum(axis=1)
        diff = (se[b][draws].sum(axis=1) - se[a][draws].sum(axis=1)) / ref
        point = (se[b].sum() - se[a].sum()) / se["climatology"].sum()
        rows.append(
            {
                "lead_days": lead,
                "bss_gain": float(point),
                "lo": float(np.percentile(diff, 5)),
                "hi": float(np.percentile(diff, 95)),
                "p_a_not_better": float((diff <= 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def model_week(dates: pd.Series) -> np.ndarray:
    iso = pd.to_datetime(dates).dt.isocalendar()
    return (iso["year"].astype(int) * 100 + iso["week"].astype(int)).to_numpy()


@dataclass
class Backtest:
    threshold_in: float
    summary: pd.DataFrame  # method x lead: n, events, brier, bss, ci, pod, far
    by_resort: pd.DataFrame  # resort x method (lead 1-2 pooled): bss
    amounts: pd.DataFrame  # model x lead: mae, bias, corr
    reliability: pd.DataFrame  # method x lead x bin
    probs: pd.DataFrame  # the long probability table
    folds: pd.DataFrame  # walk-forward months (empty if v2 is off)
    scored_from: str  # first date every method is graded on
    v2_vs_vote: pd.DataFrame  # paired BSS gain of logistic (v2) over model vote
    weather_vs_v2: pd.DataFrame  # paired BSS gain of logistic + weather (v3) over v2


def score_probs(probs: pd.DataFrame, rng: np.random.Generator):
    """Grade a long probability table. Climatology must be one of its methods."""
    ref = probs[probs["method"] == "climatology"][
        ["resort_id", "target_date", "lead_days", "p"]
    ].rename(columns={"p": "p_ref"})
    scored = probs.merge(ref, on=["resort_id", "target_date", "lead_days"])
    iso = scored["target_date"].dt.isocalendar()
    scored["week"] = iso["year"].astype(int) * 100 + iso["week"].astype(int)

    rows = []
    for (method, lead), g in scored.groupby(["method", "lead_days"]):
        lo, hi = block_bootstrap_bss(g, rng) if method != "climatology" else (0.0, 0.0)
        yes = g["p"] >= 0.5
        hits = int((yes & (g["outcome"] == 1)).sum())
        events = int(g["outcome"].sum())
        rows.append(
            {
                "method": method,
                "lead_days": lead,
                "n": len(g),
                "events": events,
                "brier": brier(g["p"], g["outcome"]),
                "bss": brier_skill(g["p"], g["p_ref"], g["outcome"]),
                "bss_lo": lo,
                "bss_hi": hi,
                "pod": hits / events if events else float("nan"),
                "far": 1 - hits / yes.sum() if yes.sum() else float("nan"),
            }
        )
    summary = pd.DataFrame(rows).sort_values(["lead_days", "bss"], ascending=[True, False])

    near = scored[scored["lead_days"] <= 2]
    by_resort = (
        near.groupby(["resort_id", "method"])
        .apply(lambda g: brier_skill(g["p"], g["p_ref"], g["outcome"]), include_groups=False)
        .rename("bss")
        .reset_index()
    )
    rel = [
        reliability_table(g["p"].to_numpy(), g["outcome"].to_numpy()).assign(
            method=m, lead_days=lead
        )
        for (m, lead), g in scored.groupby(["method", "lead_days"])
    ]
    reliability = pd.concat(rel, ignore_index=True) if rel else pd.DataFrame()
    return summary, by_resort, reliability


def amount_errors(ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, lead), g in ev.groupby(["model", "lead_days"]):
        err = g["snowfall_in"] - g["new_snow_in"]
        rows.append(
            {
                "model": model,
                "lead_days": lead,
                "n": len(g),
                "mae_in": float(err.abs().mean()),
                "bias_in": float(err.mean()),
                "corr": float(g["snowfall_in"].corr(g["new_snow_in"])),
            }
        )
    return pd.DataFrame(rows)


def run_backtest(con, cfg: Config, align_offset: int | None = None, v2: bool = True) -> Backtest:
    """Grade every method. With v2 on, all methods are graded only on walk-forward test
    months, so baselines and models are compared on identical days."""
    from powder import model  # local import: sklearn is only needed here

    rng = np.random.default_rng(RNG_SEED)
    truth = truth_table(con, cfg, align_offset)
    clim = climatology(truth, cfg)
    ev = eval_frame(con, cfg, align_offset)
    wide = wide_table(ev, clim, cfg)
    probs = baseline_probs(wide, cfg)
    folds = pd.DataFrame()

    if v2 and not wide.empty:
        wf = model.walk_forward(wide, cfg)
        folds = wf.folds
        if not wf.probs.empty:
            tested = wf.probs[["resort_id", "target_date", "lead_days"]].drop_duplicates()
            probs = pd.concat([probs.merge(tested), wf.probs], ignore_index=True)
            ev = ev.merge(tested)

    summary, by_resort, reliability = score_probs(probs, rng)
    gain = paired_bss_difference(probs, model.LOGISTIC, "model vote", rng) if v2 else pd.DataFrame()
    weather_gain = (
        paired_bss_difference(probs, model.WEATHER, model.LOGISTIC, rng) if v2 else pd.DataFrame()
    )
    scored_from = str(probs["target_date"].min().date()) if not probs.empty else ""
    return Backtest(
        cfg.settings.powder_threshold_in,
        summary,
        by_resort,
        amount_errors(ev),
        reliability,
        probs,
        folds,
        scored_from,
        gain,
        weather_gain,
    )


def alignment_check(con, cfg: Config) -> pd.DataFrame:
    """Which sensor-day offset lines up best with the forecasts?

    The offset that correlates best with day-1 forecasts tells us which day a reading
    really belongs to. It should match NETWORK_ALIGN_OFFSET for each station's network.
    A wrong offset would quietly shift every outcome by a day.
    """
    rows = []
    for offset in (0, 1, 2):
        ev = eval_frame(con, cfg, offset)
        ev = ev[ev["lead_days"] == 1]
        mean_fc = (
            ev.groupby(["resort_id", "target_date"])
            .agg(fc=("snowfall_in", "mean"), obs=("new_snow_in", "first"))
            .reset_index()
        )
        for rid, g in mean_fc.groupby("resort_id"):
            rows.append(
                {
                    "resort_id": rid,
                    "offset": offset,
                    "corr": round(float(g["fc"].corr(g["obs"])), 3),
                    "n": len(g),
                }
            )
    return (
        pd.DataFrame(rows).pivot(index="resort_id", columns="offset", values="corr").reset_index()
    )


def text_summary(bt: Backtest) -> str:
    fmt = {
        "brier": "{:.4f}".format,
        "bss": "{:+.3f}".format,
        "bss_lo": "{:+.3f}".format,
        "bss_hi": "{:+.3f}".format,
        "pod": "{:.2f}".format,
        "far": "{:.2f}".format,
        "mae_in": "{:.2f}".format,
        "bias_in": "{:+.2f}".format,
        "corr": "{:.2f}".format,
    }
    parts = [
        f'Powder day = >= {bt.threshold_in:g}" new snow in 24h. Scored from {bt.scored_from}.\n',
        "== Probability skill (BSS > 0 beats climatology; 90% block-bootstrap CI) ==",
        bt.summary.to_string(index=False, formatters=fmt),
        "\n== Is v2 really better than the vote? (paired week-block bootstrap, 90% CI) ==",
        bt.v2_vs_vote.to_string(index=False, float_format="{:+.3f}".format)
        if not bt.v2_vs_vote.empty
        else "(v2 off)",
        "\n== Does weather (v3) help over v2? (paired week-block bootstrap, 90% CI) ==",
        bt.weather_vs_v2.to_string(index=False, float_format="{:+.3f}".format)
        if not bt.weather_vs_v2.empty
        else "(v2 off)",
        "\n== Walk-forward folds (train on everything before each test month) ==",
        bt.folds.to_string(index=False) if not bt.folds.empty else "(v2 off)",
        "\n== Raw snowfall amount errors (forecast - sensor, inches) ==",
        bt.amounts.sort_values(["lead_days", "mae_in"]).to_string(index=False, formatters=fmt),
    ]
    return "\n".join(parts)
