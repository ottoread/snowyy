# Powder Forecast

Calibrated powder-day probabilities for ski resorts, with a public record of how accurate they are.

> 🚧 Early development. See [PLAN.md](PLAN.md) for the roadmap and
> [docs/decisions.md](docs/decisions.md) for design decisions.

## Idea

Snow forecasts are everywhere, but few apps tell you how often they're right. This project:

1. Pulls forecasts from four weather models (GFS, ECMWF, ICON, GEM) for each resort every day
2. Turns them into a calibrated probability of a powder day (≥ 6" in 24h) with a logistic
   regression trained on how those models have performed
3. Scores every forecast against measured snowfall from automated snow sensors (SNOTEL / CDEC)
4. Publishes the track record: Brier skill scores, reliability diagrams, confidence intervals
5. Sends Discord "powder watch" alerts

Backtests are walk-forward and use only what a skier could actually have seen 1–5 days ahead.

## Results (walk-forward, Jan 2025 – Nov 2026)

Brier skill score vs. climatology (higher is better):

| Days ahead | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Model vote (v1 baseline) | 0.42 | 0.33 | 0.29 | 0.24 | 0.20 |
| **Logistic regression (v2)** | **0.50** | **0.48** | **0.44** | **0.40** | **0.31** |

8 resorts (5 US, 3 Swiss), 164 powder days at 1-day lead. The gain is statistically significant
at every lead time (paired week-block bootstrap, 90% CI).
The 4-day-ahead v2 forecast is about as skilful as the 1-day-ahead baseline.

Ground truth (sensor depth gain) undercounts real snowfall by ~28% (`powder validate-truth`,
21 winters against a manual snowboard), so "6 inches" here is really about 8 inches of fresh snow.

## Resorts

| Resort | Truth sensor | Elevation |
|---|---|---|
| Mammoth Mountain | CDEC Mammoth Pass (MHP) | 9,300 ft |
| Palisades Tahoe | SNOTEL Palisades Tahoe (784) | 8,010 ft |
| Kirkwood | CDEC Caples Lake (CAP) | 7,920 ft |
| Snowbird | SNOTEL Snowbird (766) | 9,170 ft |
| Jackson Hole | SNOTEL Phillips Bench (689) | 8,170 ft |
| Wengen–Männlichen 🇨🇭 | SLF IMIS Itramen (MAE2) | 2,162 m |
| Mürren–Schilthorn 🇨🇭 | SLF IMIS Türliboden (SCH2) | 2,332 m |
| Grindelwald First 🇨🇭 | SLF IMIS Schmidigen-Bidmeren (FIR2) | 2,111 m |

Swiss data: WSL Institute for Snow and Avalanche Research SLF, CC BY 4.0.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run powder -v backfill-obs          # ~20 years of snow sensor history
uv run powder -v backfill-forecasts    # archived model runs since the backtest start
uv run powder check-alignment          # sanity check: which day each sensor reading belongs to
uv run powder score                    # walk-forward backtest scorecard
uv run powder explain                  # what the v2 model learned
uv run powder validate-truth           # depth-gain vs manual snowboard (Grindelwald)
uv run powder ingest-live              # today's 7-day forecast
uv run powder build-site               # writes site/index.html and site/track-record.html
uv run powder alert --dry-run          # show the powder-watch alerts that would go out
```

Daily refresh: `uv run powder update`.

### Discord alerts

Create a webhook in your Discord channel (Channel settings → Integrations → Webhooks), then:

```bash
cp .env.example .env        # then paste your webhook URL into .env
uv run powder alert --dry-run
uv run powder alert
```

`.env` is git-ignored. Keep the URL out of the repo: anyone who has it can post to your
channel. An exported `POWDER_DISCORD_WEBHOOK` environment variable overrides the file.

## Layout

```
config/resorts.yaml       resorts, truth stations, threshold, models
src/powder/sources/       Open-Meteo, SNOTEL, CDEC and SLF clients
src/powder/truth.py       sensor depth -> daily new snow
src/powder/scoring.py     baselines, Brier skill, reliability, block bootstrap
src/powder/model.py       v2 features, logistic regression, walk-forward
src/powder/live.py        v2 applied to today's forecasts
src/powder/alerts.py      Discord powder-watch alerts
src/powder/validate.py    measures how much depth gain undercounts snowfall
src/powder/site.py        static site generator (templates/)
tests/                    offline unit tests (pytest)
```

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format .
```

## Status

- [x] v0: ingestion + basic forecast page
- [x] v1: backtesting + scoring against baselines
- [x] v2: calibrated logistic regression, walk-forward evaluation, Discord alerts
- [ ] v3: raw GRIB ingestion + C++ core + public launch
