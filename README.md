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
| Model vote (v1 baseline) | 0.41 | 0.32 | 0.28 | 0.22 | 0.23 |
| **Logistic regression (v2)** | **0.48** | **0.49** | **0.41** | **0.40** | **0.33** |

The gain is statistically significant at every lead time (paired week-block bootstrap, 90% CI).
The 4-day-ahead v2 forecast is about as skilful as the 1-day-ahead baseline.

## Resorts

| Resort | Truth sensor | Elevation |
|---|---|---|
| Mammoth Mountain | CDEC Mammoth Pass (MHP) | 9,300 ft |
| Palisades Tahoe | SNOTEL Palisades Tahoe (784) | 8,010 ft |
| Kirkwood | CDEC Caples Lake (CAP) | 7,920 ft |
| Snowbird | SNOTEL Snowbird (766) | 9,170 ft |
| Jackson Hole | SNOTEL Phillips Bench (689) | 8,170 ft |

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run powder -v backfill-obs          # ~20 years of snow sensor history
uv run powder -v backfill-forecasts    # archived model runs since the backtest start
uv run powder check-alignment          # sanity check: which day each sensor reading belongs to
uv run powder score                    # walk-forward backtest scorecard
uv run powder explain                  # what the v2 model learned
uv run powder ingest-live              # today's 7-day forecast
uv run powder build-site               # writes site/index.html and site/track-record.html
uv run powder alert --dry-run          # show the powder-watch alerts that would go out
```

Daily refresh: `uv run powder update`.

### Discord alerts

Create a webhook in your Discord channel (Channel settings → Integrations → Webhooks), then:

```bash
export POWDER_DISCORD_WEBHOOK="<your webhook URL>"
uv run powder alert
```

Keep the URL out of the repo: anyone who has it can post to your channel.

## Layout

```
config/resorts.yaml       resorts, truth stations, threshold, models
src/powder/sources/       Open-Meteo, SNOTEL and CDEC clients
src/powder/truth.py       sensor depth -> daily new snow
src/powder/scoring.py     baselines, Brier skill, reliability, block bootstrap
src/powder/model.py       v2 features, logistic regression, walk-forward
src/powder/live.py        v2 applied to today's forecasts
src/powder/alerts.py      Discord powder-watch alerts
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
