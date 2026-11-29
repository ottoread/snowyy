# Powder Forecast

Calibrated powder-day probabilities for ski resorts, with a public record of how accurate they are.

> 🚧 Early development. See [PLAN.md](PLAN.md) for the roadmap and
> [docs/decisions.md](docs/decisions.md) for design decisions.

## Idea

Snow forecasts are everywhere, but few apps tell you how often they're right. This project:

1. Pulls forecasts from four weather models (GFS, ECMWF, ICON, GEM) for each resort every day
2. Turns them into a probability of a powder day (≥ 6" in 24h)
3. Scores every forecast against measured snowfall from automated snow sensors (SNOTEL / CDEC)
4. Publishes the track record: Brier skill scores, reliability diagrams, confidence intervals

Backtests use only what a skier could actually have seen 1–5 days ahead (no lookahead).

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
uv run powder score                    # print the backtest scorecard
uv run powder ingest-live              # today's 7-day forecast
uv run powder build-site               # writes site/index.html and site/track-record.html
```

Daily refresh: `uv run powder update`.

## Layout

```
config/resorts.yaml       resorts, truth stations, threshold, models
src/powder/sources/       Open-Meteo, SNOTEL and CDEC clients
src/powder/truth.py       sensor depth -> daily new snow
src/powder/scoring.py     baselines, Brier skill, reliability, block bootstrap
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
- [ ] v2: statistical correction + alerts
- [ ] v3: raw GRIB ingestion + C++ core + public launch
