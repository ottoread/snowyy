import numpy as np
import pandas as pd

from powder import validate


def test_manual_new_snow_labels_previous_day_in_inches():
    raw = (
        b"station_code,measure_date,hyear,HS,HN_1D,HNW_1D\n"
        b"1GD0,2025-01-02 06:00:00+00:00,2025,100,25.4,\n"
    )
    s = validate.manual_new_snow(raw)
    assert list(s.index) == [pd.Timestamp("2025-01-01")]
    assert s.iloc[0] == 10.0


def test_compare_ratio_and_agreement():
    days = pd.date_range("2024-11-01", "2025-04-30", freq="D")
    manual = pd.Series(np.where(np.arange(len(days)) % 5 == 0, 10.0, 0.0), index=days)
    auto = manual * 0.7
    r = validate.compare(manual, auto, threshold_in=6.0)
    assert round(r["median_ratio"], 6) == 0.7
    assert r["auto_agrees"] == 1.0  # 7" >= 6"
    r2 = validate.compare(manual, manual * 0.5, threshold_in=6.0)
    assert r2["auto_agrees"] == 0.0
