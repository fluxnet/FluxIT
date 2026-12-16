"""flux_totals: a flux's daily or weekly means with their share gap-filled,
and its cumulative sum over the run (fluxit-248)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit.flux_totals import CARBON_MOLAR_MASS, WEEKLY_AFTER_DAYS, flux_totals

HALF_HOUR = 1800
PER_DAY = 48


def _starts(first: str, n: int, seconds: int = HALF_HOUR) -> pd.DatetimeIndex:
    return pd.date_range(first, periods=n, freq=pd.Timedelta(seconds=seconds))


def _text(times: pd.DatetimeIndex) -> list[str]:
    """As FluxIT output writes TIMESTAMP_START."""
    return list(times.strftime("%Y%m%d%H%M"))


def test_a_constant_flux_has_its_value_as_every_mean_and_a_linear_sum():
    t = _starts("2023-05-01 00:00", 3 * PER_DAY)
    nee = flux_totals(_text(t), np.full(len(t), 5.0), np.zeros(len(t), bool), HALF_HOUR, "NEE")
    assert nee.period == "day" and nee.record_days == 3
    assert nee.mean_units == "umol m-2 s-1" and nee.cumulative_units == "g C m-2"
    assert list(nee.means["mean"]) == pytest.approx([5.0, 5.0, 5.0])
    assert list(nee.means["values"]) == [PER_DAY] * 3
    assert list(nee.means["filled_share"]) == [0.0] * 3
    per_slot = 5.0 * HALF_HOUR * CARBON_MOLAR_MASS * 1e-6
    assert nee.cumulative["cumulative"].to_numpy() == pytest.approx(
        per_slot * np.arange(1, len(t) + 1))
    assert nee.total == pytest.approx(5.0 * 3 * 86400 * 12.011e-6)
    assert nee.missing == 0

    le = flux_totals(t, np.full(len(t), 100.0), np.zeros(len(t), bool), HALF_HOUR, "LE")
    assert le.mean_units == "W m-2" and le.cumulative_units == "MJ m-2"
    assert le.total == pytest.approx(100.0 * 3 * 86400 * 1e-6)  # 25.92 MJ m-2
    h = flux_totals(t, np.full(len(t), -20.0), np.zeros(len(t), bool), HALF_HOUR, "H")
    assert h.total == pytest.approx(-20.0 * 3 * 86400 * 1e-6)


def test_a_ramp_has_the_mean_of_each_day_and_the_triangular_sum():
    t = _starts("2023-05-01 00:00", 2 * PER_DAY)
    ramp = np.arange(len(t), dtype=float)
    out = flux_totals(_text(t), ramp, np.zeros(len(t), bool), HALF_HOUR, "H")
    assert list(out.means["mean"]) == pytest.approx([23.5, 71.5])
    k = np.arange(len(t))
    assert out.cumulative["cumulative"].to_numpy() == pytest.approx(
        HALF_HOUR * 1e-6 * k * (k + 1) / 2)
    assert out.total == pytest.approx(HALF_HOUR * 1e-6 * (len(t) - 1) * len(t) / 2)


def test_a_day_with_half_its_half_hours_filled_says_so_and_keeps_its_mean():
    t = _starts("2023-05-01 00:00", 2 * PER_DAY)
    filled = np.zeros(len(t), bool)
    filled[PER_DAY:PER_DAY + PER_DAY // 2] = True
    out = flux_totals(_text(t), np.full(len(t), 3.0), filled, HALF_HOUR, "NEE")
    assert list(out.means["filled"]) == [0, PER_DAY // 2]
    assert list(out.means["filled_share"]) == [0.0, 0.5]
    assert list(out.means["mean"]) == pytest.approx([3.0, 3.0])
    assert int(out.cumulative["filled"].sum()) == PER_DAY // 2
    assert out.missing == 0


def test_a_day_with_a_few_gaps_left_keeps_its_mean_and_its_gaps_add_nothing_to_the_sum():
    t = _starts("2023-05-01 00:00", 2 * PER_DAY)
    values = np.full(len(t), 10.0)
    values[PER_DAY + 5] = np.nan
    values[PER_DAY + 6] = -9999.0
    filled = np.zeros(len(t), bool)
    filled[PER_DAY + 5] = True  # a flag on a missing half-hour is ignored
    keep = np.ones(len(t), bool)
    keep[PER_DAY + 7] = False  # absent from the input altogether
    out = flux_totals(np.asarray(_text(t))[keep], values[keep], filled[keep], HALF_HOUR, "LE")
    assert out.missing == 3
    assert list(out.means["missing"]) == [0, 3]
    assert list(out.means["filled"]) == [0, 0]
    assert out.means["mean"][0] == pytest.approx(10.0)
    assert out.means["mean"][1] == pytest.approx(10.0), "3 missing is within the 4 a day may miss"
    cum = out.cumulative
    assert len(cum) == len(t)
    assert cum["missing"].to_numpy().nonzero()[0].tolist() == [PER_DAY + 5, PER_DAY + 6,
                                                                PER_DAY + 7]
    assert cum["cumulative"][PER_DAY + 5:PER_DAY + 8].isna().all()
    per_slot = 10.0 * HALF_HOUR * 1e-6
    assert cum["cumulative"][PER_DAY + 8] == pytest.approx(per_slot * (PER_DAY + 6))
    assert out.total == pytest.approx(per_slot * (len(t) - 3))

    strict = flux_totals(np.asarray(_text(t))[keep], values[keep], filled[keep],
                         HALF_HOUR, "LE", max_missing_share=0.0)
    assert strict.max_missing == 0 and np.isnan(strict.means["mean"][1])
    assert strict.means["mean"][0] == pytest.approx(10.0)
    assert strict.cumulative["cumulative"].equals(cum["cumulative"])


@pytest.mark.parametrize(("gaps", "has_mean"), [(0, True), (4, True), (5, False)])
def test_a_day_keeps_its_mean_with_at_most_4_half_hours_missing(gaps, has_mean):
    """Grey, 26 Nov (fluxit-258): a day with a few half-hours neither
    measured nor filled keeps its mean, of the half-hours it has, with the
    count missing beside it; at most 4 of 48, one in twelve."""
    t = _starts("2023-05-01 00:00", 2 * PER_DAY)
    values = np.full(len(t), 6.0)
    values[PER_DAY:] = np.arange(PER_DAY, dtype=float)  # a ramp: the gaps move its mean
    values[PER_DAY + 10:PER_DAY + 10 + gaps] = np.nan
    out = flux_totals(_text(t), values, np.zeros(len(t), bool), HALF_HOUR, "H")
    assert out.max_missing == 4
    assert list(out.means["missing"]) == [0, gaps]
    assert list(out.means["values"]) == [PER_DAY, PER_DAY - gaps]
    assert out.means["mean"][0] == pytest.approx(6.0)
    if has_mean:
        assert out.means["mean"][1] == pytest.approx(np.nanmean(values[PER_DAY:]))
    else:
        assert np.isnan(out.means["mean"][1])
    # The cumulative sum is as it was: nothing for a missing half-hour, NaN there.
    assert out.missing == gaps
    assert out.total == pytest.approx(np.nansum(values) * HALF_HOUR * 1e-6)
    assert out.cumulative["cumulative"].isna().sum() == gaps


@pytest.mark.parametrize(("gaps", "has_mean"), [(28, True), (29, False)])
def test_a_week_keeps_its_mean_with_at_most_28_half_hours_missing(gaps, has_mean):
    """Weekly means (past 366 days) take the same one in twelve: 28 of 336."""
    t = _starts("2023-01-01 00:00", (WEEKLY_AFTER_DAYS + 1) * PER_DAY)
    values = np.full(len(t), 2.0)
    week = 7 * PER_DAY
    values[week:2 * week] = np.linspace(-5.0, 9.0, week)
    gone = week + 11 * np.arange(gaps)  # spread over the week, several in a day
    values[gone] = np.nan
    out = flux_totals(t, values, np.zeros(len(t), bool), HALF_HOUR, "NEE")
    assert out.period == "week" and out.max_missing == 28
    second = out.means.iloc[1]
    assert second["missing"] == gaps and second["values"] == week - gaps
    if has_mean:
        assert second["mean"] == pytest.approx(np.nanmean(values[week:2 * week]))
    else:
        assert np.isnan(second["mean"])
    assert out.means["mean"][0] == pytest.approx(2.0) and out.means["missing"][0] == 0
    assert out.total == pytest.approx(np.nansum(values) * HALF_HOUR * CARBON_MOLAR_MASS * 1e-6)


def test_a_record_not_starting_at_midnight_has_a_first_day_mean_only_within_4_half_hours():
    t = _starts("2023-05-01 12:00", PER_DAY // 2 + PER_DAY)
    out = flux_totals(_text(t), np.ones(len(t)), np.zeros(len(t), bool), HALF_HOUR, "NEE")
    assert out.record_days == 2
    assert list(out.means["missing"]) == [PER_DAY // 2, 0]
    assert np.isnan(out.means["mean"][0]) and out.means["mean"][1] == pytest.approx(1.0)
    assert out.missing == 0  # the half-hours before the record are not the record's

    late = _starts("2023-05-01 02:00", PER_DAY - 4 + PER_DAY)
    out = flux_totals(_text(late), np.ones(len(late)), np.zeros(len(late), bool), HALF_HOUR, "NEE")
    assert list(out.means["missing"]) == [4, 0]
    assert list(out.means["mean"]) == pytest.approx([1.0, 1.0])


@pytest.mark.parametrize(("days", "period"), [(WEEKLY_AFTER_DAYS, "day"),
                                              (WEEKLY_AFTER_DAYS + 1, "week")])
def test_the_period_turns_weekly_only_past_the_rule(days, period):
    t = _starts("2023-01-01 00:00", days * PER_DAY)
    out = flux_totals(t, np.full(len(t), 2.0), np.zeros(len(t), bool), HALF_HOUR, "H")
    assert out.record_days == days
    assert out.period == period
    if period == "day":
        assert len(out.means) == days
        assert out.means["mean"].to_numpy() == pytest.approx(2.0)
    else:
        assert len(out.means) == -(-days // 7)
        assert (out.means["end"] - out.means["start"] == pd.Timedelta(days=7)).all()
        assert out.means["start"][1] == pd.Timestamp("2023-01-08")
        full = out.means.iloc[:-1]
        assert (full["slots"] == 7 * PER_DAY).all() and (full["missing"] == 0).all()
        assert full["mean"].to_numpy() == pytest.approx(2.0)
        last = out.means.iloc[-1]  # 367 days = 52 weeks + 3 days
        assert last["values"] == 3 * PER_DAY and last["missing"] == 4 * PER_DAY
        assert np.isnan(last["mean"])
    assert out.total == pytest.approx(2.0 * days * 86400 * 1e-6)


def test_the_period_can_be_set_instead_of_the_rule():
    t = _starts("2023-05-01 00:00", 14 * PER_DAY)
    out = flux_totals(t, np.full(len(t), 1.0), np.zeros(len(t), bool), HALF_HOUR, "NEE",
                      period="week")
    assert out.period == "week" and len(out.means) == 2


def test_local_standard_days_cross_a_month_end_without_a_clock_change():
    # 31 Mar 2024 is the night clocks go forward in Europe; local standard
    # time has no such night, so every day holds 48 half-hours.
    t = _starts("2024-03-30 00:00", 3 * PER_DAY)
    values = np.repeat([1.0, 2.0, 3.0], PER_DAY)
    out = flux_totals(_text(t), values, np.zeros(len(t), bool), HALF_HOUR, "NEE")
    assert list(out.means["start"]) == [pd.Timestamp(d) for d in
                                        ("2024-03-30", "2024-03-31", "2024-04-01")]
    assert out.means["end"][1] == pd.Timestamp("2024-04-01")
    assert list(out.means["values"]) == [PER_DAY] * 3
    assert list(out.means["mean"]) == pytest.approx([1.0, 2.0, 3.0])


def test_an_hourly_slot_counts_24_to_a_day():
    t = _starts("2023-05-01 00:00", 48, seconds=3600)
    out = flux_totals(_text(t), np.full(48, 4.0), np.zeros(48, bool), 3600, "NEE")
    assert list(out.means["slots"]) == [24, 24]
    assert out.total == pytest.approx(4.0 * 48 * 3600 * 12.011e-6)


def test_rows_in_any_order_and_integer_timestamps_give_the_same_result():
    t = _starts("2023-05-01 00:00", PER_DAY)
    values = np.arange(PER_DAY, dtype=float)
    ordered = flux_totals(_text(t), values, np.zeros(PER_DAY, bool), HALF_HOUR, "H")
    shuffle = np.random.default_rng(0).permutation(PER_DAY)
    as_int = np.asarray([int(s) for s in _text(t)])[shuffle]
    mixed = flux_totals(as_int, values[shuffle], np.zeros(PER_DAY, bool), HALF_HOUR, "H")
    pd.testing.assert_frame_equal(ordered.cumulative, mixed.cumulative)
    pd.testing.assert_frame_equal(ordered.means, mixed.means)
    as_float = flux_totals(as_int.astype(float), values[shuffle], np.zeros(PER_DAY, bool),
                           HALF_HOUR, "H")
    pd.testing.assert_frame_equal(ordered.cumulative, as_float.cumulative)


def test_what_it_refuses():
    t = _starts("2023-05-01 00:00", 4)
    v, f = np.ones(4), np.zeros(4, bool)
    with pytest.raises(ValueError, match="flux must be one of"):
        flux_totals(t, v, f, HALF_HOUR, "FC")
    with pytest.raises(ValueError, match="twice"):
        flux_totals(t[[0, 1, 1, 2]], v, f, HALF_HOUR, "NEE")
    with pytest.raises(ValueError, match="off the 1800 s grid"):
        flux_totals(t + pd.to_timedelta([0, 0, 60, 0], unit="s"), v, f, HALF_HOUR, "NEE")
    with pytest.raises(ValueError, match="divide a day"):
        flux_totals(t, v, f, 7 * 60, "NEE")
    with pytest.raises(ValueError, match="no time zone"):
        flux_totals(t.tz_localize("UTC"), v, f, HALF_HOUR, "NEE")
    with pytest.raises(ValueError, match="differ in length"):
        flux_totals(t, v[:3], f, HALF_HOUR, "NEE")
    with pytest.raises(ValueError, match="period must be"):
        flux_totals(t, v, f, HALF_HOUR, "NEE", period="month")
