<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/hero-dark.svg">
  <img alt="snowyy: powder-day probabilities from four weather models, graded against snow sensors" src="docs/img/hero-light.svg" width="100%">
</picture>

<p align="center">
  <a href="https://github.com/ottoread/snowyy/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/ottoread/snowyy/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-2a78d6">
  <img alt="Tests: 44 offline" src="https://img.shields.io/badge/tests-44%20offline-1baf7a">
  <img alt="Resorts: 8" src="https://img.shields.io/badge/resorts-5%20US%20%C2%B7%203%20Swiss-eb6834">
</p>

<p align="center">
  <b>Will it dump?</b> snowyy gives the chance of a powder day (≥ 6" / 15 cm of new snow in 24 h)<br>
  at eight ski resorts, then checks itself against real snow sensors and publishes the score.
</p>

<table align="center">
  <tr>
    <td align="center"><h3>0.50</h3>skill 1 day ahead<br><sub>vs 0.42 for the model vote</sub></td>
    <td align="center"><h3>4 days ≈ 1 day</h3>v2's 4-day forecast matches<br><sub>the baseline's next-day one</sub></td>
    <td align="center"><h3>5 / 5</h3>lead times with a<br><sub>significant gain (90% CI)</sub></td>
    <td align="center"><h3>164</h3>powder days in the<br><sub>walk-forward test</sub></td>
  </tr>
</table>

---

## Why

Snow forecasts are everywhere. Almost none of them tell you **how often they're right**.
snowyy treats every forecast as a probability, grades it against what actually fell, and
shows the track record, including the parts that don't work yet.

## How it works

```mermaid
flowchart LR
    subgraph Inputs
        A["🌐 4 weather models<br/>GFS · ECMWF · ICON · GEM<br/>via Open-Meteo"]
        B["📡 Snow sensors<br/>SNOTEL · CDEC · SLF<br/>20+ years"]
    end
    A --> C[("DuckDB")]
    B --> C
    C --> D["Ground truth<br/>daily depth gain<br/>+ alignment check"]
    C --> E["Features<br/>√snowfall · spread · vote<br/>lead · climatology · resort"]
    D --> F["Logistic regression<br/>L2, CV by week"]
    E --> F
    F --> G["Walk-forward backtest<br/>Brier skill · reliability<br/>week-block bootstrap"]
    F --> H["📈 Static site"]
    F --> I["🔔 Discord alerts"]
```

1. **Collect.** Daily snowfall forecasts from four global models, made 1–5 days ahead, at each resort's snow-sensor location and elevation.
2. **Measure.** New snow = rise in automated sensor depth. A correlation check confirms which day each network's readings belong to.
3. **Predict.** A single logistic regression, shared by all resorts and lead times, turns the four forecasts into P(powder day).
4. **Grade.** Every month is predicted by a model trained only on earlier months, then scored against what fell.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/skill-dark.svg">
  <img alt="Line chart of Brier skill score by lead time. v2 logistic scores 0.50, 0.48, 0.44, 0.40 and 0.31 at 1 to 5 days; the model vote scores 0.42, 0.33, 0.29, 0.24 and 0.20; GFS alone falls from 0.25 to below zero." src="docs/img/skill-light.svg" width="100%">
</picture>

| Brier skill score (higher is better) | 1 day | 2 days | 3 days | 4 days | 5 days |
|---|:-:|:-:|:-:|:-:|:-:|
| GFS alone, yes/no | 0.25 | 0.15 | 0.16 | 0.03 | −0.04 |
| Model vote (v1 baseline) | 0.42 | 0.33 | 0.29 | 0.24 | 0.20 |
| **v2 logistic regression** | **0.50** | **0.48** | **0.44** | **0.40** | **0.31** |
| v2 gain, 90% CI | +0.04 … +0.13 | +0.11 … +0.20 | +0.09 … +0.20 | +0.11 … +0.21 | +0.08 … +0.15 |

<sub>0 = no better than the historical rate for that resort and month. Walk-forward, Jan 2025 – Nov 2026, 8 resorts. Intervals from a paired bootstrap that resamples whole weeks, because storms span days and resorts.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/reliability-dark.svg">
  <img alt="Reliability diagram at 1 day ahead. The model vote is mis-scaled: 47% observed at 25% forecast, 84% at 100%. v2 tracks the diagonal below about 30% but is too cautious above it." src="docs/img/reliability-light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/resorts-dark.svg">
  <img alt="Bar chart of v2 skill by resort, 1 to 2 days ahead: Mammoth 0.67, Kirkwood 0.55, Palisades 0.54, Grindelwald 0.53, Mürren 0.52, Snowbird 0.50, Jackson 0.27, Wengen 0.20." src="docs/img/resorts-light.svg" width="100%">
</picture>

## What I found along the way

| | Finding |
|---|---|
| 🐛 | **A one-day data bug, caught by a check.** SNOTEL stamps daily snow depth at the *end* of the day, while CDEC and SLF stamp it at the start. Correlating forecasts against the truth at different day shifts exposed it. Without the fix, every outcome at three resorts would have been a day late. |
| 📏 | **The ground truth undercounts by ~28%.** Over 21 winters, the automatic depth gain at Grindelwald First recorded a median 72% of the snow a person measured on a snowboard nearby. So "6 inches" here really means about 8 inches of fresh snow. ([`powder validate-truth`](src/powder/validate.py)) |
| 🎯 | **ECMWF matters most, for a surprising reason.** It had the *worst* yes/no score but gets the biggest weight in v2. Its amounts carry the most information but run low, and the regression corrects that. |
| 🧪 | **Ideas that didn't help, kept on the record.** Gradient boosting tied the logistic model. Temperature and wind had physically sensible effects but no measurable gain, because the models' snowfall already accounts for them. |
| ⚠️ | **Known weak spots.** Wengen (+0.20) and Jackson (+0.27) lag behind, and v2 is too cautious above ~30%. Both are open problems. |

Every decision, with what was considered and why, is in [**docs/decisions.md**](docs/decisions.md) (19 entries).

## Resorts

| | Resort | Truth sensor | Elevation |
|:-:|---|---|---|
| 🇺🇸 | Mammoth Mountain | CDEC Mammoth Pass (MHP) | 9,300 ft |
| 🇺🇸 | Palisades Tahoe | SNOTEL Palisades Tahoe (784) | 8,010 ft |
| 🇺🇸 | Kirkwood | CDEC Caples Lake (CAP) | 7,920 ft |
| 🇺🇸 | Snowbird | SNOTEL Snowbird (766) | 9,170 ft |
| 🇺🇸 | Jackson Hole | SNOTEL Phillips Bench (689) | 8,170 ft |
| 🇨🇭 | Wengen–Männlichen | SLF IMIS Itramen (MAE2) | 2,162 m |
| 🇨🇭 | Mürren–Schilthorn | SLF IMIS Türliboden (SCH2) | 2,332 m |
| 🇨🇭 | Grindelwald First | SLF IMIS Schmidigen-Bidmeren (FIR2) | 2,111 m |

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run powder -v backfill-obs          # ~20 years of snow-sensor history
uv run powder -v backfill-forecasts    # archived model runs since Nov 2024
uv run powder score                    # walk-forward backtest scorecard
uv run powder build-site               # site/index.html + site/track-record.html
```

<details>
<summary><b>All commands</b></summary>

| Command | What it does |
|---|---|
| `backfill-obs` | Snow-sensor history from SNOTEL, CDEC and SLF |
| `backfill-forecasts` | Archived model runs at 1–5 day leads (Open-Meteo Previous Runs API) |
| `ingest-live` | Today's 7-day forecast from every model |
| `check-alignment` | Which day each sensor reading belongs to (caught the SNOTEL bug) |
| `score` | Walk-forward backtest: skill, confidence intervals, significance |
| `explain` | What the v2 model learned (standardised coefficients) |
| `validate-truth` | Depth gain vs. a manual snowboard (Grindelwald) |
| `build-site` | Static forecast + track-record pages |
| `alert [--dry-run]` | Discord powder-watch alerts |
| `update` | Daily job: latest data, site and alerts |

</details>

<details>
<summary><b>Discord alerts</b></summary>

Create a webhook in your Discord channel (Channel settings → Integrations → Webhooks), then:

```bash
cp .env.example .env        # paste your webhook URL into .env
uv run powder alert --dry-run
uv run powder alert
```

An alert fires when the chance reaches **30%** (it caught ~75% of powder days in the backtest,
with ~2 in 3 alerts correct), only for tomorrow onwards, and once per resort and day unless the
chance jumps by 15+ points. `.env` is git-ignored: anyone with the URL can post to your channel.

</details>

<details>
<summary><b>Project layout</b></summary>

```
config/resorts.yaml          resorts, truth stations, threshold, models
src/powder/sources/          Open-Meteo, SNOTEL, CDEC and SLF clients
src/powder/truth.py          sensor depth → daily new snow
src/powder/scoring.py        baselines, Brier skill, reliability, block bootstrap
src/powder/model.py          features, logistic regression, walk-forward
src/powder/live.py           v2 applied to today's forecasts
src/powder/alerts.py         Discord powder-watch alerts
src/powder/validate.py       depth-gain undercount vs a manual snowboard
src/powder/site.py           static site generator (templates/)
scripts/readme_figures.py    regenerates the charts in this README
tests/                       44 offline tests (pytest)
docs/decisions.md            every design decision and why
```

</details>

<details>
<summary><b>Development</b></summary>

```bash
uv run pytest
uv run ruff check . && uv run ruff format .
uv run python scripts/readme_figures.py    # refresh README charts from the database
```

</details>

## Roadmap

- [x] **v0**: ingestion pipeline and forecast page
- [x] **v1**: honest baselines, Brier skill scores, public track record
- [x] **v2**: logistic regression, walk-forward evaluation, Discord alerts
- [x] **Jungfrau region**: three Swiss resorts on SLF automatic stations
- [x] **Weather inputs**: temperature and wind tested (no gain; documented)
- [ ] Fix v2's caution above ~30% and the weak Wengen/Jackson scores
- [ ] Ensemble forecasts with reforecast history (sources mapped: ~8–125 GB), plus a C++ GRIB point extractor

## Data

Forecasts: [Open-Meteo](https://open-meteo.com) · US snow sensors: [NRCS SNOTEL](https://www.nrcs.usda.gov/wps/portal/wcc/home/), [California CDEC](https://cdec.water.ca.gov) ·
Swiss snow sensors: [WSL Institute for Snow and Avalanche Research SLF](https://www.slf.ch), CC BY 4.0.

<sub>Experimental project. Not a safety or avalanche forecast.</sub>
