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

---

# v2

## D10: One pooled logistic regression as the main model
**Chosen:** A single L2-regularised logistic regression shared by all resorts and lead times.
Inputs: √snowfall from each weather model, their mean and spread, the vote, lead time,
lead × mean, logit(climatology), and one-hot resort.
**Considered:** Calibrated vote (too little information), gradient boosting (flexible, but
~130 powder days per lead is little data), Bayesian hierarchical logistic (best way to share
data across resorts, but a steeper learning curve; a good v3 candidate).
**Why:** Open-Meteo's archive only starts in late 2024, so we have ~2 seasons. Separate
models per resort or lead would each see a handful of events. Pooling shares strength;
resort and lead are still inputs. Every coefficient can be explained.
**√snowfall:** compresses big storms, so a single 30" outlier doesn't dominate the fit.
**Result (walk-forward, Jan 2025 onward):** BSS 0.48 / 0.49 / 0.41 / 0.40 / 0.33 at 1–5
days, against 0.41 / 0.32 / 0.28 / 0.22 / 0.23 for the vote. **v2 at 4 days ahead ≈ v1 at 1
day.** Gradient boosting scored about the same (0.49 / 0.45 / 0.41 / 0.36 / 0.34), so its
extra complexity buys nothing yet.

## D11: Walk-forward evaluation, and baselines graded on the same rows
**Chosen:** Expanding window, one month at a time: train on every day before month M,
predict M. The first test month is Jan 2025 (training data: Nov 15 – Dec 31 2024).
With v2 on, *every* method, baselines included, is scored only on test months.
**Why:** A random train/test split would let the model learn from storms that come later
than the ones it's tested on, which is lookahead. Scoring baselines on different rows from
v2 would make the comparison unfair. The test `test_walk_forward_never_trains_on_the_future`
enforces this.

## D12: Regularisation chosen by week-grouped CV, scored with Brier
**Chosen:** `LogisticRegressionCV` over C ∈ [0.001, 10], GroupKFold by ISO week, Brier scoring.
**Why:** Day-level folds would put Tuesday of a storm in training and Wednesday in
validation, which leaks. Choosing C by Brier optimises the metric we report. CV picks
C ≈ 0.03 (strong shrinkage), as you'd expect with this much data.

## D13: Alert threshold 0.3, lead ≥ 1, de-duplicated
**Chosen:** Alert when P(powder) ≥ 0.3, only for tomorrow onwards. Each resort/day alerts once,
and again only if the probability rises ≥ 15 points.
**Why (walk-forward, leads 1–2):**

| Threshold | Powder days caught | Alerts correct | Alerts per resort per season |
|---|---|---|---|
| 0.2 | 85% | 56% | ~15 |
| **0.3** | **~76%** | **~67%** | **~11** |
| 0.4 | ~58% | ~72% | ~8 |
| 0.5 | ~37% | ~77% | ~5 |

0.5 sounds natural but misses two-thirds of powder days, because calibrated
probabilities rarely go that high. Alerts are labelled "powder watch" with the actual
percentage, so 30% is never presented as a promise. Same-day alerts arrive after the snow
has started, so they're skipped. A send is only recorded after Discord accepts it, so a
failed post is retried the next day.

## D14: Is the gain real? Paired week-block bootstrap
**Chosen:** Resample whole weeks; compute BSS(v2) − BSS(vote) on the *same* resample.
**Result:** 90% intervals exclude 0 at every lead (lead 1: +0.07 [+0.007, +0.13]; leads 2–5:
+0.10 to +0.19, all clearly positive).
**Why paired:** Both methods face the same storms. An unpaired comparison of two separate
CIs would count the shared luck twice and could miss a real difference.

## D15: What the model learned (and caveats)
- ECMWF gets the biggest weight despite the *worst* yes/no score in v1: its amounts carry the
  most information, but it runs low, so it rarely crossed 6". The regression corrects that.
- Snowbird gets a positive resort offset: light Utah snow means more inches of snow per inch
  of water, so the fixed 7:1 conversion undercounts there.
- Longer lead time *raises* the probability for the same forecast inches. Models forecast less
  snow further out (GFS bias −0.69"/day at 5 days ahead), so a small long-range forecast means
  more than it looks.
- The vote's coefficient is negative only because it overlaps with the amount inputs.
  Coefficients of correlated inputs should be read together.
- Slight overconfidence above ~80% (reliability chart). There are few such cases. Watch it
  as the data grows.
- Today (lead 0) and day 6 are clamped to leads 1 and 5 for live forecasts rather than
  extrapolating.

---

# Jungfrau region

## D16: Three Swiss resorts, scored against SLF automatic stations at ski height
**Chosen:** Wengen–Männlichen (IMIS MAE2, 2,162 m), Mürren–Schilthorn (SCH2, 2,332 m) and
Grindelwald First (FIR2, 2,111 m). Data from the WSL Institute for Snow and Avalanche Research
SLF, CC BY 4.0 (free, including commercial use, with visible attribution, which is in the site footer).
**Considered:** The manual study plots (better measurement, but Wengen's is in the village at
1,280 m, where it often rains while it snows on the slopes).
**How:** IMIS logs snow height every 30 minutes. We take the median of readings within ±1 h of
local midnight as the start-of-day depth. That gives the same midnight-to-midnight day as the
US resorts, and the median ignores single ultrasonic glitches. `check-alignment` confirms
offset 1 (r = 0.77–0.87).
**Data:** 30-minute history since 1994 (~127 MB of CSV, downloaded once). The live API only
serves the last 7 days, which is what the daily update uses. SCH2 vanished from the live feed,
and its data stops on 2026-09-30, so Mürren has no current truth this winter. The code falls back
to the history file and logs a warning.
**Display:** Stored and modelled in inches; shown in cm for the Swiss resorts (`units: metric`).
**Result (walk-forward, leads 1–2):** Grindelwald BSS +0.54, Mürren +0.52 (similar to the best US
resorts), Wengen only +0.20 (11 powder days; needs investigation). Adding them improved the
pooled model overall: day-1 BSS 0.48 → 0.50, and the gain over the vote is now clearly significant
at every lead (day 1: +0.09 [+0.04, +0.13]).

## D17: Depth gain undercounts real snowfall by ~28% (measured)
**Check:** `powder validate-truth` compares 21 winters of the Grindel manual snowboard
(1,950 m) with First's automatic depth gain (2,111 m, 1.2 km away).
**Result:** The automatic winter total is a median **72%** of the manual total (range 59–87%), even
though the automatic station is 160 m higher. On manual 6"+ days, depth gain also shows 6"+ only
**55%** of the time. 3-day totals correlate at 0.88, so the timing agrees and the size is what's lost.
**What it means:** Our "powder day" (≥ 6" of depth gain) is really about "≥ 8" of fresh snow". The
comparisons between methods are still fair, since all face the same truth, but the label overstates
how often 6" falls. **Open decision:** keep it (strict and simple), or lower the depth-gain threshold
to ~4.3" so it means "6 inches of real snowfall". That would change the target, so every result
would have to be rerun.

---

# v3 (small-data version)

## D18: Big ensemble downloads deferred
The research (dynamical.org ECMWF/GEFS ensembles since 2020: ~8 GB; NOAA GEFS reforecast
2000–2019: ~125 GB, ~425k range requests; GEFS fields use GRIB2 template 5.3 complex packing)
showed real options, but they're too large to download for now. The C++ GRIB point extractor
is parked with them: without that data it would be speeding up a job we don't run.

## D19: Temperature and wind: tested, no gain, not adopted
**Tried:** Store each model's daily mean temperature, *precipitation-weighted* temperature
("how cold while it falls") and mean 10 m wind (~36 MB re-fetch). Add three inputs to the
logistic model: temperature while snowing, √amount × temperature, and wind.
**Result (walk-forward, paired bootstrap):** Gain over v2 is −0.005 to +0.006 BSS at leads 1–5,
and every 90% interval straddles 0. Dropping the per-resort offsets from both models (to see
if temperature could replace them) also showed no gain.
**Why:** The signs are physically right (warmer → lower chance; windier → lower chance, since
wind strips flat sensor sites), but the models' own snowfall already uses temperature to split
rain from snow. The information was already in v2's inputs.
**Decision:** v2 stays the main model. "logistic + weather (v3)" stays in the backtest and on
the track record as a tested comparison. The weather columns stay stored for later work
(e.g. investigating Wengen, or ensembles).
