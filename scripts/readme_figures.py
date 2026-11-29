"""Render the README graphics (light + dark SVG) from the real backtest.

    uv run python scripts/readme_figures.py

Writes docs/img/{hero,skill,reliability,resorts}-{light,dark}.svg. No plotting library:
hand-built SVG keeps the files small, crisp and dependency-free.

Colours follow the validated reference palette: categorical slots 1-3 (blue, orange,
aqua) pass every colour-vision check in both modes. Light-mode aqua is under 3:1
contrast, so every line is labelled directly.
"""

from __future__ import annotations

import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from powder import db, model, scoring  # noqa: E402
from powder.config import load_config  # noqa: E402

OUT = ROOT / "docs" / "img"
FONT = 'system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'

THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
        "ring": "rgba(11,11,11,0.10)",
        "s1": "#2a78d6",
        "s2": "#eb6834",
        "s3": "#1baf7a",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#f0efec",
        "ink2": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#383835",
        "ring": "rgba(255,255,255,0.10)",
        "s1": "#3987e5",
        "s2": "#d95926",
        "s3": "#199e70",
    },
}


# ------------------------------------------------------------------ svg helpers


def svg(w: int, h: int, body: str, t: dict, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}" '
        f"font-family='{FONT}'>"
        f"<title>{escape(title)}</title>"
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" '
        f'fill="{t["surface"]}" stroke="{t["ring"]}"/>'
        f"{body}</svg>"
    )


def text(x, y, s, fill, size=13, anchor="start", weight=400, extra="") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" '
        f'text-anchor="{anchor}" font-weight="{weight}" {extra}>{escape(str(s))}</text>'
    )


def header(t, title, subtitle, x=28) -> str:
    return text(x, 38, title, t["ink"], 18, weight=650) + text(x, 60, subtitle, t["ink2"], 13)


def dot(x, y, fill, t, r=4.5) -> str:
    # 2px surface ring so overlapping markers stay distinct
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{t["surface"]}" stroke-width="2"/>'


def polyline(pts, stroke, width=2.5, dash="") -> str:
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<polyline points="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" '
        f'stroke-linejoin="round" stroke-linecap="round"{da}/>'
    )


# ---------------------------------------------------------------------- figures


def skill_chart(t: dict, series: dict) -> str:
    """BSS by lead time. series: label -> (colour key, [bss], [lo], [hi] | None)."""
    w, h = 800, 400
    left, right, top, bottom = 64, 190, 88, 56
    pw, ph = w - left - right, h - top - bottom
    y0, y1 = -0.1, 0.6
    leads = [1, 2, 3, 4, 5]

    def X(lead):
        return left + (lead - 1) / 4 * pw

    def Y(v):
        return top + (y1 - v) / (y1 - y0) * ph

    b = [
        header(
            t,
            "Forecast skill by lead time",
            "Brier skill score vs. climatology · walk-forward, Jan 2025 – Nov 2026 · 8 resorts",
        )
    ]
    for v in [round(-0.1 + 0.1 * i, 1) for i in range(8)]:
        stroke, sw = (t["axis"], 1.5) if v == 0 else (t["grid"], 1)
        b.append(
            f'<line x1="{left}" x2="{left + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{stroke}" stroke-width="{sw}"/>'
        )
        b.append(text(left - 10, Y(v) + 4, f"{v:+.1f}" if v else "0", t["muted"], 12, "end"))
    b.append(text(left + pw - 4, Y(0) - 7, "climatology", t["muted"], 11, "end"))
    for lead in leads:
        b.append(
            text(
                X(lead),
                top + ph + 22,
                f"{lead} day{'s' if lead > 1 else ''}",
                t["muted"],
                12,
                "middle",
            )
        )
    b.append(
        text(left + pw / 2, h - 10, "forecast made this many days ahead", t["muted"], 12, "middle")
    )

    # CI band (first series only: overlapping bands are unreadable)
    first = next(iter(series.values()))
    if first[2] is not None:
        c = t[first[0]]
        upper = [(X(lead), Y(v)) for lead, v in zip(leads, first[3], strict=True)]
        lower = [(X(lead), Y(v)) for lead, v in zip(leads, first[2], strict=True)][::-1]
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in upper + lower)
        b.append(f'<polygon points="{pts}" fill="{c}" fill-opacity="0.14"/>')

    labels = []
    for label, (ck, vals, _lo, _hi) in series.items():
        pts = [(X(lead), Y(v)) for lead, v in zip(leads, vals, strict=True)]
        b.append(polyline(pts, t[ck], 3 if ck == "s1" else 2))
        b.extend(dot(x, y, t[ck], t) for x, y in pts)
        labels.append([pts[-1][1], label, ck, vals[-1]])
    # direct labels at the right end, nudged apart so they never collide
    labels.sort()
    for i in range(1, len(labels)):
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + 34)
    for y, label, ck, v in labels:
        lx = left + pw + 16
        b.append(f'<rect x="{lx}" y="{y - 11:.1f}" width="4" height="22" rx="2" fill="{t[ck]}"/>')
        b.append(text(lx + 12, y - 1, label, t["ink"], 13, weight=600))
        b.append(text(lx + 12, y + 14, f"{v:+.2f} at 5 days", t["ink2"], 12))
    b.append(text(left, top - 10, "shaded: 90% CI for v2 (week-block bootstrap)", t["muted"], 11))
    return svg(w, h, "".join(b), t, "Forecast skill by lead time")


def reliability_chart(t: dict, series: dict) -> str:
    """series: label -> (colour key, [(p, freq, n)])."""
    w, h = 800, 474
    left, top, size = 64, 84, 320

    def X(p):
        return left + p * size

    def Y(p):
        return top + (1 - p) * size

    b = [
        header(
            t,
            "Reliability: when it says X%, does it snow X% of the time?",
            "1-day-ahead forecasts, binned · points on the dashed diagonal are perfectly calibrated",
        )
    ]
    for v in [0, 0.25, 0.5, 0.75, 1.0]:
        b.append(
            f'<line x1="{X(0)}" x2="{X(1)}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{t["grid"]}"/>'
        )
        b.append(
            f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{Y(0)}" y2="{Y(1)}" stroke="{t["grid"]}"/>'
        )
        b.append(text(X(0) - 10, Y(v) + 4, f"{v:.0%}", t["muted"], 12, "end"))
        b.append(text(X(v), Y(0) + 20, f"{v:.0%}", t["muted"], 12, "middle"))
    b.append(polyline([(X(0), Y(0)), (X(1), Y(1))], t["muted"], 1.5, "5 5"))
    b.append(text(X(0.5), Y(0) + 42, "forecast probability", t["muted"], 12, "middle"))
    b.append(
        text(
            X(0) - 44,
            Y(0.5),
            "observed frequency",
            t["muted"],
            12,
            "middle",
            extra=f'transform="rotate(-90 {X(0) - 44} {Y(0.5)})"',
        )
    )

    lx, ly = left + size + 48, top + 18
    for label, (ck, pts) in series.items():
        xy = [(X(p), Y(f)) for p, f, _n in pts]
        b.append(polyline(xy, t[ck], 2.5))
        b.extend(dot(x, y, t[ck], t) for x, y in xy)
        b.append(f'<rect x="{lx}" y="{ly - 11}" width="4" height="22" rx="2" fill="{t[ck]}"/>')
        b.append(text(lx + 12, ly + 4, label, t["ink"], 13, weight=600))
        ly += 34
    notes = [
        "Model vote (v1) is badly mis-scaled: at",
        "1 of 4 models it still dumps 47% of the",
        "time; at 4 of 4, only 84%.",
        "",
        "v2 tracks the diagonal below ~30%, but is",
        "too cautious above that: when it said",
        "~55%, it dumped 83% of the time.",
        "Upper bins hold few forecasts (8–23).",
    ]
    for i, line in enumerate(notes):
        b.append(text(lx, ly + 16 + i * 19, line, t["ink2"], 12.5))
    return svg(w, h, "".join(b), t, "Reliability diagram")


def resort_chart(t: dict, rows: list[tuple[str, str, float]]) -> str:
    """rows: (resort name, country code, bss), any order."""
    rows = sorted(rows, key=lambda r: -r[2])
    w = 800
    left, top, bar_h, gap = 210, 84, 24, 12
    h = top + len(rows) * (bar_h + gap) + 30
    pw = w - left - 110
    vmax = 0.8

    def X(v):
        return left + v / vmax * pw

    b = [header(t, "Skill by resort", "v2 Brier skill score, forecasts 1–2 days ahead")]
    for v in [0, 0.2, 0.4, 0.6, 0.8]:
        stroke = t["axis"] if v == 0 else t["grid"]
        b.append(
            f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top - 6}" y2="{h - 34}" stroke="{stroke}"/>'
        )
        b.append(text(X(v), h - 14, f"{v:.1f}", t["muted"], 12, "middle"))
    for i, (name, cc, v) in enumerate(rows):
        y = top + i * (bar_h + gap)
        x0, x1, r = X(0), X(max(v, 0)), 4
        # rounded data end, square at the baseline
        b.append(
            f'<path d="M{x0:.1f},{y} H{x1 - r:.1f} Q{x1:.1f},{y} {x1:.1f},{y + r} '
            f'V{y + bar_h - r} Q{x1:.1f},{y + bar_h} {x1 - r:.1f},{y + bar_h} H{x0:.1f} Z" '
            f'fill="{t["s1"]}"/>'
        )
        b.append(text(left - 14, y + bar_h / 2 + 5, name, t["ink"], 13, "end", 600))
        b.append(text(28, y + bar_h / 2 + 5, cc, t["muted"], 11, weight=600))
        b.append(text(x1 + 8, y + bar_h / 2 + 5, f"{v:+.2f}", t["ink2"], 13))
    return svg(w, h, "".join(b), t, "Skill by resort")


def hero(t: dict, mode: str) -> str:
    w, h = 1200, 330
    dark = mode == "dark"
    sky_top, sky_bot = ("#0b1a33", "#1d3a66") if dark else ("#cfe3fb", "#f4f8fd")
    far, mid, near = (
        ("#22406b", "#2f5585", "#e9f1fb") if dark else ("#9cbde6", "#6f9ad3", "#ffffff")
    )
    ink = "#f4f8fd" if dark else "#0d2747"
    ink2 = "#c3d5ee" if dark else "#33507a"
    b = [
        '<defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0" stop-color="{sky_top}"/><stop offset="1" stop-color="{sky_bot}"/>'
        "</linearGradient></defs>",
        f'<rect width="{w}" height="{h}" rx="16" fill="url(#sky)"/>',
    ]
    # deterministic snowfall / stars
    for i in range(70):
        x = (i * 173.3) % w
        y = (i * 97.7) % 210
        r = 1.2 + (i % 3) * 0.7
        b.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="#ffffff" fill-opacity="{0.55 if dark else 0.9}"/>'
        )
    # Mountains are drawn in a 1200x320 frame, then squashed into the strip below the text.
    b.append('<g transform="translate(0,150) scale(1,0.56)">')
    b.append(
        f'<path d="M0,250 L150,170 L260,215 L410,120 L540,205 L660,150 L800,230 L930,140 L1060,200 L1200,160 L1200,320 L0,320 Z" fill="{far}"/>'
    )
    b.append(
        f'<path d="M0,280 L120,215 L230,255 L360,175 L470,250 L620,190 L760,265 L880,200 L1010,260 L1120,215 L1200,240 L1200,320 L0,320 Z" fill="{mid}"/>'
    )
    # snow caps on the middle range
    b.append(
        '<path d="M360,175 L338,190 L352,188 L362,196 L373,186 L386,190 Z M620,190 L600,203 L613,201 L622,208 L632,200 L644,203 Z M880,200 L862,212 L874,210 L883,216 L892,209 L902,212 Z" fill="#ffffff" fill-opacity="0.9"/>'
    )
    b.append(
        f'<path d="M0,300 C200,270 380,300 600,285 C820,270 1000,298 1200,280 L1200,320 L0,320 Z" fill="{near}"/>'
    )
    b.append("</g>")
    b.append(text(64, 112, "❄ snowyy", ink, 58, weight=750, extra='letter-spacing="-1.5"'))
    b.append(
        text(
            68,
            152,
            "Powder-day probabilities from four weather models, graded against snow sensors.",
            ink2,
            21,
        )
    )
    b.append(
        text(
            68,
            184,
            "8 resorts · US + Swiss Alps · 4 weather models · walk-forward backtested",
            ink2,
            16,
        )
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'role="img" aria-label="snowyy: powder-day probabilities" font-family=\'{FONT}\'>'
        f"<title>snowyy</title>{''.join(b)}</svg>"
    )


# ------------------------------------------------------------------------- main


def main() -> None:
    cfg = load_config()
    con = db.connect()
    bt = scoring.run_backtest(con, cfg)
    s = bt.summary

    def col(method, c):
        return s[s["method"] == method].sort_values("lead_days")[c].round(3).tolist()

    skill = {
        "v2 logistic": (
            "s1",
            col(model.LOGISTIC, "bss"),
            col(model.LOGISTIC, "bss_lo"),
            col(model.LOGISTIC, "bss_hi"),
        ),
        "Model vote (v1)": ("s2", col("model vote", "bss"), None, None),
        "GFS alone": ("s3", col("gfs_seamless yes/no", "bss"), None, None),
    }
    rel = bt.reliability[bt.reliability["lead_days"] == 1]

    def pts(method):
        g = rel[rel["method"] == method]
        return list(zip(g["p_mean"], g["obs_freq"], g["n"], strict=True))

    reliability = {
        "v2 logistic": ("s1", pts(model.LOGISTIC)),
        "Model vote (v1)": ("s2", pts("model vote")),
    }
    names = {r.id: (r.name, "CH" if r.metric else "US") for r in cfg.resorts}
    br = bt.by_resort[bt.by_resort["method"] == model.LOGISTIC]
    resorts = [(*names[r.resort_id], float(r.bss)) for r in br.itertuples()]

    OUT.mkdir(parents=True, exist_ok=True)
    for mode, t in THEMES.items():
        (OUT / f"hero-{mode}.svg").write_text(hero(t, mode))
        (OUT / f"skill-{mode}.svg").write_text(skill_chart(t, skill))
        (OUT / f"reliability-{mode}.svg").write_text(reliability_chart(t, reliability))
        (OUT / f"resorts-{mode}.svg").write_text(resort_chart(t, resorts))
    print(f"Wrote {len(list(OUT.glob('*.svg')))} SVGs to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
