"""A flux's period means and its cumulative sum over a run, from its
half-hourly series after gap filling.

:func:`flux_totals` takes one flux (NEE, LE or H) as the tail end leaves
it -- the slot start times in local standard time, the values, which of
them are gap-filled -- and gives the two things a results page draws
from it: the mean by local-standard day (by week when the record is long)
with each period's share gap-filled, and the cumulative sum over the run,
half-hour by half-hour, in g C m-2 (NEE) or MJ m-2 (LE, H). It reads and
writes no file and adds no column to the output: it is a calculation on
arrays the caller already holds (fluxit-248).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pandas as pd

#: A record that covers more local-standard days than this is averaged by
#: week, any shorter one by day. A year of daily means (365 points) still
#: reads as a line; past a year it no longer does. Never by month.
WEEKLY_AFTER_DAYS = 366

#: The share of a period's half-hours that may be neither measured nor
#: filled and the period still have its mean: one in twelve, 4 of a day's
#: 48 half-hours, 28 of a week's 336 (Grey, 26 Nov, fluxit-258). The count
#: missing is in the means' ``missing`` column beside the mean.
MAX_MISSING_SHARE = 1 / 12

#: Standard atomic weight of carbon, g mol-1 (IUPAC conventional value).
CARBON_MOLAR_MASS = 12.011

#: Per flux: the units of its half-hourly values (and so of its means),
#: the units of its cumulative sum, and the factor that turns one
#: half-hour's value into that half-hour's contribution, per second of slot.
#: NEE: umol m-2 s-1 x s x 1e-6 mol umol-1 x 12.011 g C mol-1 = g C m-2.
#: LE, H: W m-2 x s = J m-2, x 1e-6 = MJ m-2.
FLUXES: dict[str, tuple[str, str, float]] = {
    "NEE": ("umol m-2 s-1", "g C m-2", CARBON_MOLAR_MASS * 1e-6),
    "LE": ("W m-2", "MJ m-2", 1e-6),
    "H": ("W m-2", "MJ m-2", 1e-6),
}

#: The period lengths, in days.
PERIODS = {"day": 1, "week": 7}

_MISSING = (-9999.0, -6999.0)
_DAY_SECONDS = 86400


@dataclass(frozen=True)
class FluxTotals:
    """What :func:`flux_totals` gives for one flux.

    ``means`` has one row per period, in order, from the record's first
    local-standard day: ``start`` and ``end`` (local standard time, ``end``
    exclusive: the next period's start), ``slots`` (the half-hours the
    period holds), ``values`` (those with a value, measured or filled),
    ``filled`` (of those, gap-filled), ``missing`` (``slots - values``: the
    half-hours neither measured nor filled, including any before the
    record's first or after its last; beside a mean, the half-hours it
    lacks), ``filled_share`` (``filled / values``) and ``mean`` (in
    ``mean_units``; NaN when more are missing than ``max_missing``).

    ``cumulative`` has one row per half-hour of the record, from its first
    to its last slot on a regular grid: ``TIMESTAMP_START`` (local
    standard), ``value`` (NaN where missing), ``filled``, ``missing`` and
    ``cumulative`` (in ``cumulative_units``: the sum up to and including
    that half-hour; NaN at a missing half-hour).

    ``total`` is the cumulative sum at the end of the record, ``missing``
    the number of the record's half-hours neither measured nor filled,
    ``record_days`` the local-standard days the record covers and
    ``max_missing`` the most half-hours a period may miss and keep its mean.
    """

    flux: str
    period: str
    record_days: int
    slot_seconds: int
    means: pd.DataFrame
    mean_units: str
    cumulative: pd.DataFrame
    cumulative_units: str
    total: float
    missing: int
    max_missing: int


def flux_totals(timestamp_start, values, filled, slot_seconds: int, flux: str, *,
                period: str | None = None,
                max_missing_share: float = MAX_MISSING_SHARE) -> FluxTotals:
    """One flux's period means and its cumulative sum over the run.

    ``timestamp_start`` is each half-hour's slot start in local standard
    time: FluxIT output's ``TIMESTAMP_START`` (``YYYYMMDDHHMM``, as text or
    integers) or naive datetimes. ``values`` is the flux after gap filling
    (NEE in umol m-2 s-1, LE and H in W m-2; ``NaN``, ``-9999`` and
    ``-6999`` are missing), ``filled`` is true where the value is
    gap-filled, ``slot_seconds`` the slot length (it must divide a day) and
    ``flux`` one of ``NEE``, ``LE``, ``H``. The rows may come in any order;
    a slot given twice, or a time off the grid of the first slot, is
    refused (``ValueError``).

    **The period.** By local-standard day, or by week when the record covers
    more than :data:`WEEKLY_AFTER_DAYS` local-standard days (counted from
    the first slot's day to the last slot's, both included). Weeks are seven
    days from the record's first day, not calendar weeks, so only the last
    can be short of the record. Never by month. ``period="day"`` or
    ``"week"`` sets it instead of the rule.

    **Half-hours neither measured nor filled.** The grid runs from the
    record's first slot to its last; a half-hour inside it with no value,
    or absent from the input, is missing. A period's mean is the mean of
    the half-hours that have a value, given only when at most
    ``max_missing`` of the period's half-hours are missing: the share
    ``max_missing_share`` of them, rounded down (by default
    :data:`MAX_MISSING_SHARE`, one in twelve: 4 of a day's 48 half-hours,
    28 of a week's 336). A mean with some missing over-weights the hours
    that were measured, and the diurnal cycle makes that a biased period;
    the ``missing`` column beside it says by how many half-hours. With more
    missing the mean is NaN, and the period's counts say why. A record that
    starts or ends more than that short of midnight therefore has no mean
    for its first or last day. The cumulative adds nothing for a
    missing half-hour and is NaN there, so a plot of it breaks over the gap
    and resumes at the total of what had a value; ``missing`` counts them.
    A ``filled`` flag on a missing half-hour is ignored: it is missing.
    """
    if flux not in FLUXES:
        raise ValueError(f"flux must be one of {', '.join(FLUXES)}, not {flux!r}")
    if period is not None and period not in PERIODS:
        raise ValueError(f"period must be one of {', '.join(PERIODS)} or None, not {period!r}")
    slot_seconds = int(slot_seconds)
    if slot_seconds <= 0 or _DAY_SECONDS % slot_seconds:
        raise ValueError(f"slot_seconds must divide a day, not {slot_seconds}")
    if not 0.0 <= max_missing_share <= 1.0:
        raise ValueError(f"max_missing_share must be in [0, 1], not {max_missing_share}")

    times = _local_standard_times(timestamp_start)
    vals = np.asarray(values, dtype=float).copy()
    flags = np.asarray(filled, dtype=bool)
    if not len(times) == len(vals) == len(flags):
        raise ValueError(f"timestamp_start, values and filled differ in length: "
                         f"{len(times)}, {len(vals)}, {len(flags)}")
    if not len(times):
        raise ValueError("the series is empty")
    vals[~np.isfinite(vals) | np.isin(vals, _MISSING)] = np.nan

    order = np.argsort(times.asi8, kind="stable")
    times, vals, flags = times[order], vals[order], flags[order]
    if times.has_duplicates:
        raise ValueError(f"a slot is given twice: {times[times.duplicated()][0]}")
    step = pd.Timedelta(seconds=slot_seconds)
    first = times[0]
    offsets = (times - first) // pd.Timedelta(seconds=1)
    if np.any(offsets % slot_seconds):
        raise ValueError(f"a time is off the {slot_seconds} s grid of the first slot "
                         f"{first}: {times[np.asarray(offsets % slot_seconds) != 0][0]}")

    grid = pd.date_range(first, times[-1], freq=step)
    at = np.asarray(offsets // slot_seconds, dtype=np.int64)
    value = np.full(len(grid), np.nan)
    value[at] = vals
    missing = ~np.isfinite(value)
    is_filled = np.zeros(len(grid), dtype=bool)
    is_filled[at] = flags
    is_filled &= ~missing

    day0 = first.normalize()
    day_of = np.asarray((grid.normalize() - day0).days, dtype=np.int64)
    record_days = int(day_of[-1]) + 1
    if period is None:
        period = "week" if record_days > WEEKLY_AFTER_DAYS else "day"
    days = PERIODS[period]

    index = day_of // days
    n_periods = int(index[-1]) + 1
    slots = days * _DAY_SECONDS // slot_seconds
    have = ~missing
    n_values = np.bincount(index, weights=have.astype(float),
                           minlength=n_periods).astype(np.int64)
    n_filled = np.bincount(index, weights=is_filled.astype(float),
                           minlength=n_periods).astype(np.int64)
    sums = np.bincount(index, weights=np.where(have, value, 0.0), minlength=n_periods)
    n_missing = slots - n_values
    # Rounded down exactly: a float share times the slot count can fall a
    # last bit short of the whole number it stands for.
    max_missing = math.floor(Fraction(max_missing_share).limit_denominator(10**6) * slots)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sums / n_values
        share = n_filled / n_values
    mean[(n_values == 0) | (n_missing > max_missing)] = np.nan
    share[n_values == 0] = np.nan
    starts = day0 + pd.to_timedelta(np.arange(n_periods) * days, unit="D")
    means = pd.DataFrame({
        "start": starts,
        "end": starts + pd.Timedelta(days=days),
        "slots": np.full(n_periods, slots, dtype=np.int64),
        "values": n_values,
        "filled": n_filled,
        "missing": n_missing,
        "filled_share": share,
        "mean": mean,
    })

    mean_units, cumulative_units, per_second = FLUXES[flux]
    contribution = np.where(have, value, 0.0) * (slot_seconds * per_second)
    running = np.cumsum(contribution)
    total = float(running[-1])
    running[missing] = np.nan
    cumulative = pd.DataFrame({
        "TIMESTAMP_START": grid,
        "value": value,
        "filled": is_filled,
        "missing": missing,
        "cumulative": running,
    })
    return FluxTotals(flux=flux, period=period, record_days=record_days,
                      slot_seconds=slot_seconds, means=means, mean_units=mean_units,
                      cumulative=cumulative, cumulative_units=cumulative_units,
                      total=total, missing=int(missing.sum()), max_missing=max_missing)


def _local_standard_times(timestamp_start) -> pd.DatetimeIndex:
    """The slot starts as naive datetimes: FluxIT output's ``YYYYMMDDHHMM``
    (text or integers, also as read into floats) or datetimes already."""
    s = pd.Series(timestamp_start)
    if pd.api.types.is_datetime64_any_dtype(s):
        if s.dt.tz is not None:
            raise ValueError("timestamp_start is local standard time: it carries no time zone")
        return pd.DatetimeIndex(s)
    if pd.api.types.is_float_dtype(s):
        s = s.astype(np.int64)
    text = s.astype(str).str.strip()
    return pd.DatetimeIndex(pd.to_datetime(text, format="%Y%m%d%H%M"))
