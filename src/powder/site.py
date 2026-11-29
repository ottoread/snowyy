"""Render a static site (site/index.html + site/track-record.html).

Static HTML for now: it can be hosted free on GitHub Pages and needs no server. A real
backend (FastAPI) comes in when alerts and accounts need one. See docs/decisions.md (D6).
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape

from powder.config import Config
from powder.scoring import run_backtest

SITE_DIR = Path(__file__).resolve().parents[2] / "site"

MODEL_LABELS = {
    "gfs_seamless": "GFS (US)",
    "ecmwf_ifs025": "ECMWF (EU)",
    "icon_seamless": "ICON (DE)",
    "gem_seamless": "GEM (CA)",
}


def _label(method: str) -> str:
    for key, lab in MODEL_LABELS.items():
        method = method.replace(key, lab)
    return method


def _live_forecasts(con, cfg: Config) -> list[dict]:
    df = con.execute("""
        SELECT resort_id, model, target_date, snowfall_in, fetched_at
        FROM forecasts
        WHERE source = 'live'
          AND fetched_at = (SELECT max(fetched_at) FROM forecasts f2
                            WHERE f2.source = 'live' AND f2.resort_id = forecasts.resort_id
                              AND f2.model = forecasts.model)
          AND target_date >= current_date
        ORDER BY resort_id, target_date
    """).df()
    thr = cfg.settings.powder_threshold_in
    out = []
    for resort in cfg.resorts:
        g = df[df["resort_id"] == resort.id]
        if g.empty:
            continue
        wide = g.pivot_table(index="target_date", columns="model", values="snowfall_in")
        days = []
        for d, row in wide.iterrows():
            vals = {m: row.get(m) for m in cfg.settings.models}
            have = [v for v in vals.values() if pd.notna(v)]
            days.append(
                {
                    "date": pd.Timestamp(d).strftime("%a %-d %b"),
                    "models": {
                        MODEL_LABELS.get(m, m): (None if pd.isna(v) else round(v, 1))
                        for m, v in vals.items()
                    },
                    "vote": (sum(v >= thr for v in have) / len(have)) if have else None,
                    "max": max(have) if have else 0.0,
                }
            )
        out.append(
            {
                "id": resort.id,
                "name": resort.name,
                "station": resort.station.name,
                "elevation_ft": int(resort.station.elevation_ft),
                "days": days,
                "updated": str(g["fetched_at"].max())[:16],
            }
        )
    return out


def build(con, cfg: Config, out_dir: Path = SITE_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = Environment(
        loader=PackageLoader("powder", "templates"), autoescape=select_autoescape(["html"])
    )
    bt = run_backtest(con, cfg)

    summary = bt.summary.assign(label=bt.summary["method"].map(_label))
    methods = [m for m in summary.sort_values("bss", ascending=False)["label"].unique()]
    bss_chart = {
        "leads": sorted(summary["lead_days"].unique().tolist()),
        "series": [
            {
                "label": m,
                "data": summary[summary["label"] == m]
                .sort_values("lead_days")["bss"]
                .round(3)
                .tolist(),
                "lo": summary[summary["label"] == m]
                .sort_values("lead_days")["bss_lo"]
                .round(3)
                .tolist(),
                "hi": summary[summary["label"] == m]
                .sort_values("lead_days")["bss_hi"]
                .round(3)
                .tolist(),
            }
            for m in methods
            if m != "climatology"
        ],
    }
    rel = bt.reliability[bt.reliability["method"] == "model vote"]
    rel_chart = {
        str(lead): g[["p_mean", "obs_freq", "n"]].round(3).to_dict("records")
        for lead, g in rel.groupby("lead_days")
    }

    lead1 = summary[summary["lead_days"] == 1].sort_values("bss", ascending=False)
    amounts = bt.amounts.assign(model=bt.amounts["model"].map(MODEL_LABELS.get))
    by_resort = bt.by_resort.assign(method=bt.by_resort["method"].map(_label)).pivot(
        index="resort_id", columns="method", values="bss"
    )
    names = {r.id: r.name for r in cfg.resorts}
    by_resort.index = [names.get(i, i) for i in by_resort.index]
    n_days = bt.probs[bt.probs["method"] == "climatology"]["target_date"].nunique()
    n_events = int(
        bt.probs[(bt.probs["method"] == "climatology") & (bt.probs["lead_days"] == 1)][
            "outcome"
        ].sum()
    )

    common = {
        "threshold": cfg.settings.powder_threshold_in,
        "built": date.today().isoformat(),
        "models": [MODEL_LABELS.get(m, m) for m in cfg.settings.models],
    }
    (out_dir / "index.html").write_text(
        env.get_template("index.html").render(resorts=_live_forecasts(con, cfg), **common)
    )
    (out_dir / "track-record.html").write_text(
        env.get_template("track_record.html").render(
            bss_chart=json.dumps(bss_chart),
            rel_chart=json.dumps(rel_chart),
            lead1=lead1.to_dict("records"),
            amounts=amounts.to_dict("records"),
            by_resort=by_resort.round(3).reset_index(names="resort").to_dict("records"),
            by_resort_cols=list(by_resort.columns),
            n_days=n_days,
            n_events=n_events,
            backtest_start=cfg.settings.backtest_start.isoformat(),
            clim_start=cfg.settings.climatology_start.year,
            resort_count=len(cfg.resorts),
            **common,
        )
    )
    return out_dir / "index.html"
