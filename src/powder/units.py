"""Display units. Everything is stored and modelled in inches; only output converts."""

from __future__ import annotations

CM_PER_IN = 2.54
FT_PER_M = 3.28084


def snow(inches: float, metric: bool) -> str:
    return f"{inches * CM_PER_IN:.0f} cm" if metric else f'{inches:.1f}"'


def snow_value(inches: float, metric: bool) -> float:
    """Number for a table cell whose header carries the unit."""
    return round(inches * CM_PER_IN) if metric else round(inches, 1)


def threshold(inches: float, metric: bool) -> str:
    return f"{round(inches * CM_PER_IN)} cm" if metric else f'{inches:g}"'


def elevation(feet: float, metric: bool) -> str:
    return f"{feet / FT_PER_M:,.0f} m" if metric else f"{feet:,.0f} ft"
