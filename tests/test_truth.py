import math
from datetime import date, timedelta

import pandas as pd

from powder.truth import new_snow


def _obs(depths, swe=None):
    start = date(2025, 1, 1)
    return pd.DataFrame(
        {
            "obs_date": [start + timedelta(days=i) for i in range(len(depths))],
            "snow_depth_in": depths,
            "swe_in": swe if swe is not None else [float("nan")] * len(depths),
        }
    )


def test_new_snow_is_next_morning_minus_this_morning():
    out = new_snow(_obs([40, 48, 47, 47]))
    assert out["new_snow_in"].tolist()[:3] == [8, 0, 0]  # settling clips to 0
    assert math.isnan(out["new_snow_in"].iloc[-1])  # no reading after the last day


def test_implausible_jump_is_dropped():
    out = new_snow(_obs([40, 140]))
    assert math.isnan(out["new_snow_in"].iloc[0])


def test_missing_reading_gives_missing_not_zero():
    obs = _obs([40, 45, 50]).drop(index=1)  # gap on Jan 2
    out = new_snow(obs)
    assert len(out) == 3
    assert math.isnan(out["new_snow_in"].iloc[0]) and math.isnan(out["new_snow_in"].iloc[1])


def test_align_offset_zero_uses_previous_morning():
    out = new_snow(_obs([40, 48, 50]), align_offset=0)
    assert math.isnan(out["new_snow_in"].iloc[0])
    assert out["new_snow_in"].tolist()[1:] == [8, 2]


def test_swe_gain():
    out = new_snow(_obs([40, 48], swe=[10.0, 10.8]))
    assert round(out["swe_gain_in"].iloc[0], 6) == 0.8
