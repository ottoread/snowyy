# Powder Forecast — Build Plan

**Goal:** A system that gives each resort a *calibrated* powder-day probability, checks every forecast against what actually fell, and puts its track record on a public page.

The thing that sets it apart: most snow apps never show you how often they're right. This one does.

---

## Starting resorts

Start small with resorts that have reliable ground-truth snow sensors nearby:

| Resort | Why |
|---|---|
| Mammoth Mountain | Big snow years, near CA snow sensors (CDEC / Mammoth Pass) |
| Big Bear / Snow Summit | Closest to UCSD, marginal snow, which makes it a harder forecast |
| Palisades Tahoe | Lots of data, many nearby SNOTEL/CDEC sites |
| Kirkwood | Deep-snow resort, good contrast case |

(Add Rockies/Utah resorts in v2 for different climates.)

---

## Data sources (all free)

| Purpose | Source | Notes |
|---|---|---|
| **Forecasts (v0)** | [Open-Meteo](https://open-meteo.com) forecast API | Easy JSON, several models (GFS, ECMWF, HRRR…), no key. Fastest way to get started. |
| **Past forecasts (v1)** | Open-Meteo Historical Forecast API | Old model runs for backtesting without waiting a whole season. |
| **Raw model data (v3)** | NOAA on AWS Open Data: GFS, HRRR, NBM (GRIB2) | Large gridded files. This is where the C++ core earns its place. |
| **Ground truth** | NRCS SNOTEL, CA CDEC snow sensors | Measured snow depth / snow water equivalent. More reliable than resort reports, which tend to exaggerate. |
| **Resort reports (optional)** | Resort websites | Scraping breaks easily. Use as a secondary signal only. |

> Check each source's terms of use and rate limits before running scheduled jobs against it.

---

## Stack

- **Python 3.12**, managed with `uv`
- **DuckDB** for storage (one file, fast analytics, easy to move to Postgres later)
- **pandas / numpy / scipy**; **xarray + cfgrib** for GRIB later
- **FastAPI** backend, simple front end (start with server-rendered HTML + a chart library)
- **pytest** + **ruff**, **GitHub Actions** for CI and scheduled data pulls
- **C++17 + pybind11** for the performance core (v3)
- Deploy: Fly.io / Render / a small VPS

---

## Phases

### v0: "It forecasts" (about a weekend)
- [x] Repo setup: `uv`, ruff, pytest, CI
- [x] `resorts.yaml`: lat/lon/elevation for 4 resorts + nearest ground-truth station IDs
- [x] Ingest: pull Open-Meteo snowfall forecasts (several models) → DuckDB
- [x] Ingest: pull daily SNOTEL/CDEC observations → DuckDB
- [x] Simple page: 7-day snowfall per resort, one line per model

### v1: "It's honest" ← **the part that makes this CV-worthy**
- [x] Backfill past forecasts + observations (at least one full season)
- [x] Define the target: e.g. P(≥ 6" in 24h) at each resort
- [x] Baseline forecasts: climatology, raw single model, simple model average
- [x] Scoring: Brier score, reliability diagrams
- [ ] CRPS for full snowfall distributions (needs a distributional model, not just P(powder))
- [x] Public "track record" page

### v2: "It's smart"
- [x] Statistical correction per resort/model (e.g. logistic regression / quantile regression / gradient boosting on model outputs + elevation + wind)
- [x] Ensemble blending (logistic regression learns a weight per model)
- [ ] Weight models by *recent* skill (e.g. exponentially-weighted training)
- [x] Walk-forward backtesting (no lookahead, same discipline as a trading backtest)
- [x] Alerts when P(powder) crosses a threshold (Discord)

### v3: "It's fast and real"
- [ ] Ingest raw GRIB2 from NOAA instead of the API
- [ ] **C++ core** (you write it, Claude tutors/reviews): grid interpolation to resort points, ensemble statistics → pybind11 module, benchmarked against numpy
- [ ] Deploy publicly, get real users (ski club, Reddit, friends)
- [ ] Startup angle: premium tier, more resorts, API

---

## Who does what

To get both speed **and** something you can defend in an interview:

| Area | Lead |
|---|---|
| Infra, ingestion, CI, front end, deploy | Claude builds, you review |
| Forecast target definition, modelling, scoring | **You** decide, Claude explains options and reviews |
| C++ core | **You** write it, Claude tutors and reviews |

Keep a `docs/decisions.md` log: one short entry per real design decision (what, alternatives, why). You'll talk through these in interviews.

---

## CV bullet (target)

> Built a probabilistic snowfall forecasting system for N ski resorts: ingests multi-model NOAA weather data daily, blends forecasts with a statistical correction layer, and publishes calibrated powder-day probabilities. Improved Brier score X% over raw model output in walk-forward backtests; C++/pybind11 core gives Y× speedup over NumPy for gridded ensemble processing. Z active users.
