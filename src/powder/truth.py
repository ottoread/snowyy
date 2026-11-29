"""Turn daily snow-sensor readings into "how much new snow fell on day D".

Snow-depth sensors record total depth, not snowfall. We estimate new snow as the rise
in depth over the day:

    new_snow(D) = max(0, depth at end of D - depth at start of D)

Known biases (see docs/decisions.md, D4):

* Settling and melt eat into the depth gain, so this **undercounts** compared with a
  manual snowboard measurement, especially for multi-day storms and warm snow.
* Sensors are noisy (about +-1"). Rises above MAX_PLAUSIBLE_GAIN_IN in one day are
  treated as sensor glitches and dropped.

We also keep the SWE (water) gain. It doesn't settle, so v2 can use it as a second
truth signal.
"""

from __future__ import annotations

import pandas as pd

MAX_PLAUSIBLE_GAIN_IN = 48.0

# Which reading closes day D, found empirically with `powder check-alignment` (2024-26):
#   cdec   = 1: the reading stamped D is from the start of D, so day D closes with D+1's.
#   snotel = 0: the value stamped D behaves like an end-of-day reading (it already
#            includes D's snow), so day D = reading(D) - reading(D-1).
# Getting this wrong shifts every outcome by a day and makes good forecasts look useless.
#   slf    = 1: we build start-of-day depth ourselves from 30-minute readings (sources/slf).
NETWORK_ALIGN_OFFSET = {"cdec": 1, "snotel": 0, "slf": 1}


def new_snow(obs: pd.DataFrame, align_offset: int = 1) -> pd.DataFrame:
    """Daily new snow for one station.

    ``obs`` needs columns obs_date, snow_depth_in, swe_in. ``align_offset`` is the number
    of days ahead of D whose reading closes day D. It's 1 for start-of-day readings;
    `powder check-alignment` tests that against the forecasts.
    """
    if obs.empty:
        return pd.DataFrame(columns=["obs_date", "new_snow_in", "swe_gain_in"])
    s = obs.copy()
    s["obs_date"] = pd.to_datetime(s["obs_date"])
    s = s.set_index("obs_date").sort_index()
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    s = s.reindex(full)

    later = s.shift(-align_offset)
    earlier = s.shift(-(align_offset - 1))
    depth_gain = later["snow_depth_in"] - earlier["snow_depth_in"]
    depth_gain = depth_gain.where(depth_gain <= MAX_PLAUSIBLE_GAIN_IN)
    swe_gain = later["swe_in"] - earlier["swe_in"]

    out = pd.DataFrame(
        {
            "obs_date": full.date,
            "new_snow_in": depth_gain.clip(lower=0).to_numpy(),
            "swe_gain_in": swe_gain.clip(lower=0).to_numpy(),
        }
    )
    return out
