# Design decisions

A short entry for each real decision: what was chosen, what else was considered, and why.
Keep adding to this. It's what you'll talk through in interviews.

---

## D1: Open-Meteo Previous Runs API for backtesting
**Chosen:** Use `*_previous_dayN` variables (the value for each hour as forecast N days
earlier) to rebuild what a skier would have seen 1–5 days ahead.
**Considered:** Open-Meteo's Historical Forecast API (it only stitches together the first
hours of each run, so effectively lead 0. A backtest built on it would look far better
than reality). Downloading raw NOAA GRIB archives (the right long-term move, see v3, but
days of work just to get started).
**Why:** It's the only quick option that gives *honest* lead times. Check: for Mammoth
2024-25, GFS and ECMWF precipitation totals differed by almost 2×, so model choice matters.
**Caveat:** For one target day, the hours come from slightly different runs, so "lead
1" really means about 1 day (± a few hours).

## D2: Previous-runs host as the default base URL
**Chosen:** `previous-runs-api.open-meteo.com` for live forecasts too.
**Why:** `api.open-meteo.com` timed out from the dev machine, and the previous-runs host
serves the same latest-run data. Configurable in `resorts.yaml`.

## D3: Forecast at the truth station, not the resort base
**Chosen:** Request forecasts at each sensor's lat/lon and elevation.
**Why:** We grade against the sensor. Forecasting a different point would add error that
isn't the model's fault. Elevation matters most: it decides rain vs snow.

## D4: Ground truth = rise in sensor snow depth
**Chosen:** `new_snow(D) = max(0, depth at end of D − depth at start of D)`, from SNOTEL
and CDEC automated sensors. Single-day rises over 48" are treated as sensor glitches.
**Considered:** Resort snow reports (biased upward and only reported while the resort is
open; scraping breaks easily). SWE gain × an assumed snow-to-liquid ratio (the ratio varies
a lot by storm). Manual snowboard stations (very few).
**Why:** Objective, automated, 20+ years of history, and free.
**Known bias:** Settling and melt mean depth gain **undercounts** real snowfall. I expected
that to make raw models look biased high, but the 2024-26 backtest shows them slightly *low*
(−0.2 to −0.4" per day on average). Open-Meteo's fixed 7:1 snow-to-liquid ratio (0.7 cm/mm)
is lower than the ~10–15:1 typical of Sierra/Utah snow, and that more than cancels the sensor
undercount. That's fine for v1 (all methods face the same truth). v2's calibration learns the
mapping per resort. We also store SWE gain as a second signal.
**Checked, and it caught a bug:** `powder check-alignment` correlates day-ahead forecasts
with the truth at different day offsets. CDEC readings are start-of-day as assumed (offset 1,
r ≈ 0.82). SNOTEL daily values turned out to behave like **end-of-day** readings (offset 0,
r ≈ 0.76–0.79 vs 0.11–0.32 at offset 1). Without this check every SNOTEL outcome would have been
a day late. Offsets are now set per network in `truth.NETWORK_ALIGN_OFFSET`.

## D5: Baselines before any modelling
**Chosen:** v1 grades only simple methods: climatology, each model yes/no, model-mean
yes/no, model vote. Climatology uses only seasons before the backtest.
**Why:** Any v2 model has to beat these to be worth anything. With a weak baseline, a
fancy model looks good by accident.

## D6: Static site first, server later
**Chosen:** Jinja2 → static HTML (GitHub Pages-ready), Chart.js for plots.
**Considered:** FastAPI + front end now.
**Why:** No users or accounts yet. A static site is free to host, can't go down, and is
quick to build. FastAPI comes in with alerts and accounts (v2).

## D7: DuckDB for storage
**Chosen:** One DuckDB file.
**Considered:** Postgres, Parquet files.
**Why:** Analytics-heavy queries, zero setup, fine at this scale (tens of thousands of
rows). Easy to move to Postgres when there's a server with multiple writers.

## D8: Big Bear left out (for now)
**Why:** No automated snow-depth sensor near the resort at a useful elevation, so
forecasts couldn't be graded honestly. Revisit if a station is found.

## D9: Block bootstrap by week for confidence intervals
**Why:** Storms last several days and hit several resorts at once, so days aren't
independent. Resampling single days would make the intervals far too narrow. Resampling
whole weeks (all resorts together) keeps that correlation.
