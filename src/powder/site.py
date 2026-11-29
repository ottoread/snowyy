"""Render a static site (site/index.html + site/track-record.html).

Static HTML for now: it can be hosted free on GitHub Pages and needs no server. A real
backend (FastAPI) comes in when accounts need one. See docs/decisions.md (D6).
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape

from powder import live, model, scoring, units
from powder.config import Config

SITE_DIR = Path(__file__).resolve().parents[2] / "site"

MODEL_LABELS = {
    "gfs_seamless": "GFS (US)",
    "ecmwf_ifs025": "ECMWF (EU)",
    "icon_seamless": "ICON (DE)",
    "gem_seamless": "GEM (CA)",
}
# Methods drawn on the skill chart (single-model yes/no lines are in the table only).
CHART_METHODS = [
    model.LOGISTIC,
    model.WEATHER,
    model.BOOSTING,
    model.CALIBRATED_VOTE,
    "model vote",
    "model-mean yes/no",
]
RESORT_METHODS = [model.LOGISTIC, model.BOOSTING, "model vote"]


def _label(method: str) -> str:
    for key, lab in MODEL_LABELS.items():
        method = method.replace(key, lab)
    return method


def _live_forecasts(con, cfg: Config) -> list[dict]:
    probs = live.live_probabilities(con, cfg)
    if probs.empty:
        return []
    updated = (
        con.execute(
            "SELECT resort_id, max(fetched_at) AS t FROM forecasts WHERE source = 'live' "
            "GROUP BY resort_id"
        )
        .df()
        .set_index("resort_id")["t"]
    )
    out = []
    for resort in cfg.resorts:
        g = probs[probs["resort_id"] == resort.id].sort_values("target_date")
        if g.empty:
            continue
        days = [
            {
                "date": pd.Timestamp(r["target_date"]).strftime("%a %-d %b"),
                "models": {
                    MODEL_LABELS.get(m, m): units.snow_value(float(r[m]), resort.metric)
                    for m in cfg.settings.models
                },
                "p": float(r["p_powder"]),
                # Same rule as alerts.pending: no alerts for today.
                "alert": float(r["p_powder"]) >= cfg.settings.alert_threshold
                and r["lead_days"] >= 1,
            }
            for _, r in g.iterrows()
        ]
        out.append(
            {
                "name": resort.name,
                "station": resort.station.name,
                "elevation": units.elevation(resort.station.elevation_ft, resort.metric),
                "unit": "cm" if resort.metric else "in",
                "days": days,
                "updated": str(updated.get(resort.id, ""))[:16],
            }
        )
    return out


def _series(summary: pd.DataFrame, method: str, col: str) -> list[float]:
    return summary[summary["method"] == method].sort_values("lead_days")[col].round(3).tolist()


def build(con, cfg: Config, out_dir: Path = SITE_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = Environment(
        loader=PackageLoader("powder", "templates"), autoescape=select_autoescape(["html"])
    )
    bt = scoring.run_backtest(con, cfg)
    s = bt.summary.assign(label=bt.summary["method"].map(_label))

    present = [m for m in CHART_METHODS if m in set(s["method"])]
    bss_chart = {
        "leads": sorted(s["lead_days"].unique().tolist()),
        "series": [
            {
                "label": _label(m),
                "data": _series(s, m, "bss"),
                "lo": _series(s, m, "bss_lo"),
                "hi": _series(s, m, "bss_hi"),
            }
            for m in present
        ],
    }

    rel_series = []
    for m, lead in [
        (model.LOGISTIC, 1),
        (model.LOGISTIC, 3),
        (model.LOGISTIC, 5),
        ("model vote", 1),
    ]:
        g = bt.reliability[(bt.reliability["method"] == m) & (bt.reliability["lead_days"] == lead)]
        if not g.empty:
            rel_series.append(
                {
                    "label": f"{'v2' if m == model.LOGISTIC else 'vote'} {lead}d ahead",
                    "points": g[["p_mean", "obs_freq", "n"]].round(3).to_dict("records"),
                    "dashed": m != model.LOGISTIC,
                }
            )

    lead1 = s[s["lead_days"] == 1].sort_values("bss", ascending=False)
    amounts = bt.amounts.assign(model=bt.amounts["model"].map(MODEL_LABELS.get))
    br = bt.by_resort[bt.by_resort["method"].isin(RESORT_METHODS)]
    by_resort = br.assign(method=br["method"].map(_label)).pivot(
        index="resort_id", columns="method", values="bss"
    )[[_label(m) for m in RESORT_METHODS if _label(m) in set(br["method"].map(_label))]]
    names = {r.id: r.name for r in cfg.resorts}
    by_resort.index = [names.get(i, i) for i in by_resort.index]

    clim_rows = bt.probs[bt.probs["method"] == "climatology"]
    coefs = model.fit(scoring.training_table(con, cfg), cfg).coefficients()
    coefs["feature"] = coefs["feature"].map(_label)

    common = {
        "threshold": cfg.settings.powder_threshold_in,
        "threshold_label": (
            f"{units.threshold(cfg.settings.powder_threshold_in, False)} "
            f"({units.threshold(cfg.settings.powder_threshold_in, True)})"
        ),
        "alert_threshold": cfg.settings.alert_threshold,
        "built": date.today().isoformat(),
        "models": [MODEL_LABELS.get(m, m) for m in cfg.settings.models],
    }
    (out_dir / "index.html").write_text(
        env.get_template("index.html").render(resorts=_live_forecasts(con, cfg), **common)
    )
    (out_dir / "track-record.html").write_text(
        env.get_template("track_record.html").render(
            bss_chart=json.dumps(bss_chart),
            rel_chart=json.dumps(rel_series),
            lead1=lead1.to_dict("records"),
            amounts=amounts.to_dict("records"),
            by_resort=by_resort.round(3).reset_index(names="resort").to_dict("records"),
            by_resort_cols=list(by_resort.columns),
            gain=bt.v2_vs_vote.to_dict("records"),
            folds=bt.folds.to_dict("records"),
            coefs=coefs.to_dict("records"),
            n_days=clim_rows["target_date"].nunique(),
            n_events=int(clim_rows[clim_rows["lead_days"] == 1]["outcome"].sum()),
            scored_from=bt.scored_from,
            clim_start=cfg.settings.climatology_start.year,
            resort_count=len(cfg.resorts),
            **common,
        )
    )
    return out_dir / "index.html"
