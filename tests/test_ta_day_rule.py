"""The air temperature judged per local day (task 086, bench-034's rule).

A day where TA follows the sonic temperature (r, slope and range ratio
against T_s) keeps TA whatever the gap; one that does not follow takes the
humidity-corrected sonic in every slot when its median gap is beyond 10 K,
or beyond the 5 K tolerance while another air temperature of the site
follows; otherwise TA. A day with fewer than 24 compared half hours is
judged slot by slot, as 075 did.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from slot_science import slot_science

from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.plausibility import (
    DAY_CLOSE,
    DAY_CONFIRMED,
    DAY_FAR,
    DAY_FOLLOWS,
    DAY_SHORT,
    DAY_UNCONFIRMED,
    SLOT_AIR_CHECKS,
    DayRule,
    day_rule_from,
    humidity_corrected_sonic,
    ta_day_table,
    ta_day_verdicts,
)
from fluxit.steps.flux.thermodynamics import thermodynamics_driver

R_H2O = 0.010            # mol/mol dry air
PA = 95_000.0
START = pd.Timestamp("2026-04-27 07:00")   # UTC: local midnight at UTC-7
OFFSET = -7 * 3600


def _day(n=48):
    """One local day of half hours: T_s a diurnal wave of +-6 K about 288 K."""
    t = START + pd.to_timedelta(np.arange(n) * 30, unit="min")
    ts = 288.0 + 6.0 * np.sin(np.arange(n) / n * 2 * np.pi - np.pi / 2)
    return t, ts


def _summary(**tas):
    t, ts = _day()
    s = pd.DataFrame({"timestamp": t, "mean_T_SONIC@A": ts,
                      "mean_H2O_MIXING_RATIO@A": R_H2O, "mean_PA@A": PA})
    tc = humidity_corrected_sonic(ts, np.full(len(ts), R_H2O), "MR", np.full(len(ts), PA))
    for col, f in tas.items():
        s[col] = f(tc)
    return s


def _verdicts(summary, **rule):
    table = ta_day_table(summary, DayRule(**rule), utc_offset_s=OFFSET)
    return dict(zip(table["candidate"], table["verdict"])), table


def test_a_probe_that_follows_keeps_ta_whatever_the_gap():
    # bench-034's constructed Logan: the sonic 6 K high, TA right
    v, table = _verdicts(_summary(**{"mean_TA@A": lambda tc: tc - 6.0}))
    assert v == {"ec:TA@A": DAY_FOLLOWS}
    assert table.loc[0, "median_k"] == pytest.approx(-6.0)
    assert table.loc[0, "slope"] == pytest.approx(1.0, abs=0.02)


def test_a_dead_probe_far_below_takes_the_sonic():
    # San Joaquin's TA_1_1_1: about -26 degC, slope 0.03 on the sonic
    v, table = _verdicts(_summary(**{"mean_TA@A": lambda tc: 247.0 + 0.03 * (tc - 288.0)}))
    assert v == {"ec:TA@A": DAY_FAR}
    assert table.loc[0, "follows"] is False or not table.loc[0, "follows"]


def test_a_correlated_dead_probe_is_caught_by_slope_and_range():
    # San Joaquin 07-07: r 0.97 but slope 0.30 -- correlation alone passes it
    v, table = _verdicts(_summary(**{"mean_TA@A": lambda tc: 247.0 + 0.3 * (tc - 288.0)}))
    assert table.loc[0, "r"] > 0.95
    assert v == {"ec:TA@A": DAY_FAR}


def test_between_the_tolerance_and_far_the_sonic_needs_a_second_ta():
    flat = {"mean_TA@A": lambda tc: tc.mean() - 7.0 + 0.3 * (tc - tc.mean())}
    v, _ = _verdicts(_summary(**flat))
    assert v == {"ec:TA@A": DAY_UNCONFIRMED}
    v, _ = _verdicts(_summary(**flat, **{"mean_T_AIR@A": lambda tc: tc + 0.5}))
    assert v == {"ec:TA@A": DAY_CONFIRMED, "ec:T_AIR@A": DAY_FOLLOWS}
    # a biomet TA that follows confirms it as well
    v, _ = _verdicts(_summary(**flat, bm_TA=lambda tc: tc - 1.0))
    assert v == {"ec:TA@A": DAY_CONFIRMED, "biomet:TA": DAY_FOLLOWS}


def test_a_day_that_does_not_follow_within_the_tolerance_keeps_ta():
    # csi-week 2023-05-07: a wet sonic in fog, the probe right
    v, _ = _verdicts(_summary(**{"mean_TA@A": lambda tc: tc.mean() - 3.0
                                 + 0.25 * (tc - tc.mean())}))
    assert v == {"ec:TA@A": DAY_CLOSE}


def _dead(tc):
    return 247.0 + 0.03 * (tc - 288.0)


def test_a_day_with_fewer_than_24_compared_slots_is_judged_slot_by_slot():
    s = _summary(**{"mean_TA@A": _dead})
    s.loc[s.index[:25], "mean_H2O_MIXING_RATIO@A"] = np.nan    # 23 compared
    v, table = _verdicts(s)
    assert v == {"ec:TA@A": DAY_SHORT} and table.loc[0, "compared"] == 23
    s.loc[s.index[24], "mean_H2O_MIXING_RATIO@A"] = R_H2O       # 24 compared
    assert _verdicts(s)[0] == {"ec:TA@A": DAY_FAR}


def test_the_minimum_is_hours_so_a_shorter_slot_needs_more_of_them():
    assert DayRule().min_slots(1800) == 24
    assert DayRule().min_slots(900) == 48
    assert DayRule(min_hours=6).min_slots(1800) == 12


def test_days_are_local_standard_time_and_every_slot_carries_its_day():
    s = _summary(**{"mean_TA@A": _dead})
    by_slot = ta_day_verdicts(s, DayRule(), utc_offset_s=OFFSET)
    assert len(by_slot) == 48
    assert {v["ec:TA@A"] for v in by_slot.values()} == {DAY_FAR}
    # read in UTC the same record is two short days, each judged slot by slot
    by_slot = ta_day_verdicts(s, DayRule(), utc_offset_s=0)
    assert {v["ec:TA@A"] for v in by_slot.values()} == {DAY_SHORT, DAY_FAR}


def test_the_rule_off_gives_no_verdicts():
    s = _summary(**{"mean_TA@A": _dead})
    assert ta_day_verdicts(s, DayRule(enabled=False), utc_offset_s=OFFSET) == {}


def test_the_thresholds_are_project_keys_with_bench_034_defaults():
    assert day_rule_from({}) == DayRule()
    p = "flux_computation.air_temperature_"
    cfg = {p + "day_far": "12", p + "day_r_min": "0.7", p + "day_slope_min": "0.6",
           p + "day_slope_max": "1.4", p + "day_range_ratio_min": "0.4",
           p + "day_range_ratio_max": "2.5", p + "day_min_hours": "10",
           p + "sonic_fallback": "false", "onboarding.air_temperature_tolerance": "4"}
    assert day_rule_from(cfg) == DayRule(4.0, 12.0, 0.7, 0.6, 1.4, 0.4, 2.5, 10.0, False)


# ── thermodynamics follows the verdict ──

TS = 300.0


def _td(st, bm=None, checks=None, **cfg):
    cfg = normalize_cfg(dict(cfg), "x.ini")
    if checks is not None:
        cfg = cfg.copy_with(**{SLOT_AIR_CHECKS: {"ta": checks}})
    res = SonicResults(anemometer_id="A", st=st)
    md = {"Site": {"elevation": "500"},
          "instrument.A": {"id": "irga", "type": "integrated", "model": "irgason"}}
    _, _, res = thermodynamics_driver(cfg, md, res, science_variables=slot_science(res.st), bm=bm, primary_h2o_ga="A")
    return res.td


def _st(ta):
    return {"T_SONIC@A": TS, "PA@A": PA, "H2O_MIXING_RATIO@A": R_H2O, "TA@A": ta}


def _corrected():
    return float(humidity_corrected_sonic(TS, R_H2O, "MR", PA))


def _k(v):
    return getattr(v, "magnitude", v)


@pytest.mark.parametrize("verdict", [DAY_FAR, DAY_CONFIRMED])
def test_a_day_for_the_sonic_takes_it_in_a_slot_within_the_tolerance(verdict):
    td = _td(_st(_corrected() - 1.0), checks={"ec:TA@A": verdict})
    assert td["TA_SOURCE"] == f"sonic:ec_day_{verdict}"
    assert _k(td["TA"]) == pytest.approx(_corrected(), abs=0.05)


@pytest.mark.parametrize("verdict", [DAY_FOLLOWS, DAY_CLOSE, DAY_UNCONFIRMED])
def test_a_day_for_ta_keeps_it_in_a_slot_beyond_the_tolerance(verdict):
    ta = _corrected() + 9.0          # EA4's slot: a humidity glitch, TA right
    td = _td(_st(ta), checks={"ec:TA@A": verdict})
    assert td["TA_SOURCE"] == f"ec:day_{verdict}"
    assert _k(td["TA"]) == pytest.approx(ta)


def test_a_short_day_or_none_is_075_s_slot_by_slot_check():
    for checks in ({"ec:TA@A": DAY_SHORT}, {"ec:T_AIR@A": DAY_FAR}, None):
        assert _td(_st(_corrected() - 40.0), checks=checks)["TA_SOURCE"] == \
            "sonic:ec_implausible"
        assert _td(_st(_corrected() - 1.0), checks=checks)["TA_SOURCE"] == "ec"


def test_the_biomet_ta_taken_is_judged_by_its_own_verdict():
    bm = {"TA_1_1_1": _corrected() - 40.0}
    td = _td(_st(_corrected()), bm=bm, checks={"biomet:TA_1_1_1": DAY_FAR,
                                                "ec:TA@A": DAY_FOLLOWS})
    assert td["TA_SOURCE"] == "sonic:biomet_day_far"
    td = _td(_st(_corrected()), bm=bm, checks={"biomet:TA_1_1_1": DAY_FOLLOWS})
    assert td["TA_SOURCE"] == "biomet:day_follows"
    assert _k(td["TA"]) == pytest.approx(_corrected() - 40.0)


def test_the_switch_off_keeps_ta_whatever_the_day_says():
    td = _td(_st(_corrected() - 40.0), checks={"ec:TA@A": DAY_FAR},
             **{"flux_computation.air_temperature_sonic_fallback": "false"})
    assert td["TA_SOURCE"] == "ec"
    assert math.isclose(_k(td["TA"]), _corrected() - 40.0)
