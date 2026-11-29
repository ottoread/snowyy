import math
from datetime import date

import pandas as pd
import pytest

from powder.sources import cdec, openmeteo, snotel


def _hours(day: str, n: int = 24) -> list[str]:
    return [f"{day}T{h:02d}:00" for h in range(n)]


class TestHourlyToDaily:
    def test_native_snowfall_summed_and_converted_to_inches(self):
        d = openmeteo.hourly_to_daily(_hours("2025-01-01"), [2.54] * 24, [1.0] * 24, [-5.0] * 24)
        assert d["snowfall_in"].iloc[0] == pytest.approx(24.0)
        assert d["derived_hours"].iloc[0] == 0

    def test_missing_snowfall_derived_from_cold_precip(self):
        # 10 mm precip at -3 C -> 7 cm snow (0.7 cm/mm).
        snow = [None] * 24
        precip = [10.0] + [0.0] * 23
        d = openmeteo.hourly_to_daily(_hours("2025-01-01"), snow, precip, [-3.0] * 24)
        assert d["snowfall_in"].iloc[0] == pytest.approx(7 / 2.54)
        assert d["derived_hours"].iloc[0] == 24

    def test_warm_precip_is_rain_not_snow(self):
        d = openmeteo.hourly_to_daily(_hours("2025-01-01"), [None] * 24, [10.0] * 24, [5.0] * 24)
        assert d["snowfall_in"].iloc[0] == 0.0

    def test_day_with_unusable_hour_is_missing_not_partial(self):
        snow = [1.0] * 23 + [None]
        precip = [0.0] * 23 + [None]
        d = openmeteo.hourly_to_daily(_hours("2025-01-01"), snow, precip, [-1.0] * 24)
        assert math.isnan(d["snowfall_in"].iloc[0])


def test_parse_archive_one_row_per_lead():
    times = _hours("2025-01-01") + _hours("2025-01-02")
    payload = {"hourly": {"time": times}}
    for lead, cm in [(1, 1.0), (3, 0.5)]:
        payload["hourly"][f"snowfall_previous_day{lead}"] = [cm] * 48
        payload["hourly"][f"precipitation_previous_day{lead}"] = [1.0] * 48
        payload["hourly"][f"temperature_2m_previous_day{lead}"] = [-2.0] * 48
    df = openmeteo.parse_archive(payload, [1, 3])
    assert len(df) == 4
    lead1 = df[df["lead_days"] == 1]["snowfall_in"]
    assert lead1.tolist() == pytest.approx([24 / 2.54] * 2)


def test_parse_live_assigns_lead_from_issue_date():
    times = _hours("2025-01-01") + _hours("2025-01-02")
    payload = {
        "hourly": {
            "time": times,
            "snowfall": [0.0] * 48,
            "precipitation": [0.0] * 48,
            "temperature_2m": [0.0] * 48,
        }
    }
    df = openmeteo.parse_live(payload, issued=date(2025, 1, 1))
    assert df["lead_days"].tolist() == [0, 1]


def test_snotel_parse():
    payload = [
        {
            "stationTriplet": "784:CA:SNTL",
            "data": [
                {
                    "stationElement": {"elementCode": "SNWD"},
                    "values": [
                        {"date": "2025-02-01", "value": 47},
                        {"date": "2025-02-02", "value": 49},
                    ],
                },
                {
                    "stationElement": {"elementCode": "WTEQ"},
                    "values": [{"date": "2025-02-01", "value": 21.4}],
                },
            ],
        }
    ]
    df = snotel.parse(payload)
    assert df["snow_depth_in"].tolist() == [47, 49]
    assert df["swe_in"].iloc[0] == 21.4 and math.isnan(df["swe_in"].iloc[1])


def test_cdec_parse_treats_minus_9999_as_missing():
    payload = [
        {"SENSOR_NUM": 18, "date": "2025-2-1 00:00", "value": 57},
        {"SENSOR_NUM": 18, "date": "2025-2-2 00:00", "value": -9999},
        {"SENSOR_NUM": 3, "date": "2025-2-1 00:00", "value": 20.5},
    ]
    df = cdec.parse(payload)
    assert df["obs_date"].tolist() == [date(2025, 2, 1), date(2025, 2, 2)]
    assert df["snow_depth_in"].iloc[0] == 57
    assert pd.isna(df["snow_depth_in"].iloc[1])


def test_weather_context_daily():
    # 2 wet hours at -10 C (5 mm, 15 mm), the rest dry at +2 C; wind 10 then 30 km/h.
    temp = [-10.0, -10.0] + [2.0] * 22
    precip = [5.0, 15.0] + [0.0] * 22
    wind = [10.0] * 12 + [30.0] * 12
    d = openmeteo.hourly_to_daily(_hours("2025-01-01"), [None] * 24, precip, temp, wind)
    assert d["temp_precip_c"].iloc[0] == pytest.approx(-10.0)
    assert d["temp_mean_c"].iloc[0] == pytest.approx((-20 + 44) / 24)
    assert d["wind_mean_kmh"].iloc[0] == pytest.approx(20.0)


def test_dry_day_has_no_precip_temperature():
    d = openmeteo.hourly_to_daily(_hours("2025-01-01"), [0.0] * 24, [0.0] * 24, [-5.0] * 24)
    assert math.isnan(d["temp_precip_c"].iloc[0])
    assert math.isnan(d["wind_mean_kmh"].iloc[0])  # wind not supplied
