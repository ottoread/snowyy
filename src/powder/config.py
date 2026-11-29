"""Load resort and settings configuration from YAML."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "resorts.yaml"

FT_PER_M = 3.28084


@dataclass(frozen=True)
class Station:
    network: str  # "snotel" or "cdec"
    id: str
    name: str
    lat: float
    lon: float
    elevation_ft: float

    @property
    def elevation_m(self) -> float:
        return self.elevation_ft / FT_PER_M


@dataclass(frozen=True)
class Resort:
    id: str
    name: str
    timezone: str
    station: Station
    units: str = "imperial"  # "imperial" (inches) or "metric" (cm) for display only

    @property
    def metric(self) -> bool:
        return self.units == "metric"


@dataclass(frozen=True)
class Settings:
    powder_threshold_in: float
    lead_days: tuple[int, ...]
    models: tuple[str, ...]
    openmeteo_base_url: str
    climatology_start: date
    backtest_start: date
    first_test_month: str  # "YYYY-MM": first month the walk-forward predicts
    alert_threshold: float  # send an alert when P(powder) reaches this


@dataclass(frozen=True)
class Config:
    settings: Settings
    resorts: tuple[Resort, ...]

    def resort(self, resort_id: str) -> Resort:
        for r in self.resorts:
            if r.id == resort_id:
                return r
        raise KeyError(f"Unknown resort: {resort_id}")


def _elevation_ft(station: dict) -> float:
    if "elevation_ft" in station:
        return float(station["elevation_ft"])
    return float(station["elevation_m"]) * FT_PER_M


def load_config(path: Path | str = DEFAULT_CONFIG) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    s = raw["settings"]
    settings = Settings(
        powder_threshold_in=float(s["powder_threshold_in"]),
        lead_days=tuple(int(x) for x in s["lead_days"]),
        models=tuple(s["models"]),
        openmeteo_base_url=s["openmeteo_base_url"],
        climatology_start=date.fromisoformat(s["climatology_start"]),
        backtest_start=date.fromisoformat(s["backtest_start"]),
        first_test_month=str(s.get("first_test_month", "2025-01")),
        alert_threshold=float(s.get("alert_threshold", 0.3)),
    )
    resorts = tuple(
        Resort(
            id=r["id"],
            name=r["name"],
            timezone=r["timezone"],
            station=Station(
                network=r["station"]["network"],
                id=str(r["station"]["id"]),
                name=r["station"]["name"],
                lat=float(r["station"]["lat"]),
                lon=float(r["station"]["lon"]),
                elevation_ft=_elevation_ft(r["station"]),
            ),
            units=r.get("units", "imperial"),
        )
        for r in raw["resorts"]
    )
    return Config(settings=settings, resorts=resorts)
