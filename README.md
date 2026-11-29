# Powder Forecast

Calibrated powder-day probabilities for ski resorts, with a public record of how accurate they are.

> 🚧 Early development. See [PLAN.md](PLAN.md) for the roadmap.

## Idea

Snow forecasts are everywhere, but few apps tell you how often they're right. This project:

1. Pulls multiple weather-model forecasts for each resort every day
2. Turns them into a probability of a powder day (e.g. ≥ 6" in 24h)
3. Scores every forecast against measured snowfall (SNOTEL / CDEC sensors)
4. Publishes the track record: Brier scores, reliability diagrams, the lot

## Status

- [ ] v0: ingest + basic forecast page
- [ ] v1: backtesting + scoring
- [ ] v2: statistical correction + alerts
- [ ] v3: raw GRIB ingestion + C++ core + public launch
