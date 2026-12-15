"""A barometer judged over the whole run against the site elevation (task 088).

Per half hour (task 086) a barometer more than ``pressure_tolerance`` from the
pressure at the declared elevation is taken as missing, and the elevation is
only range-checked: an elevation wrong by about 900 m or more would replace a
good barometer everywhere. Over the whole run a barometer beyond the
tolerance in nearly every half hour, by a steady offset and at a plausible
pressure, is kept, and the reduction questions the elevation instead.
"""
from __future__ import annotations

import math
import types

import numpy as np
import pandas as pd
import pytest

from fluxit import reduce as reduce_mod
from fluxit import run as run_mod
from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.notes import NOTE_CODES, NOTE_VALUES
from fluxit.plausibility import (
    PRESSURE_KEPT,
    PRESSURE_PER_SLOT,
    PRESSURE_REPLACED,
    SLOT_AIR_CHECKS,
    elevation_pressure,
    implied_elevation,
    pressure_check_elevation,
    pressure_run_rule_from,
    pressure_run_table,
    pressure_run_verdict,
    site_elevation_notes,
)
from fluxit.steps.flux.thermodynamics import thermodynamics_driver

TRUE_ELEV = 1356.0                                   # Logan
P_TRUE = elevation_pressure(TRUE_ELEV)               # ~86.06 kPa
N = 48 * 10                                          # ten days of half hours


def _times(n=N):
    return pd.date_range("2024-07-01", periods=n, freq="30min")


def _weather(n=N, seed=0):
    """A station pressure at the true elevation: a synoptic swing of
    +-1.5 % over a few days, a 0.1 % semidiurnal tide and 20 Pa of noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 48.0
    return P_TRUE * (1 + 0.015 * np.sin(2 * np.pi * t / 6.0)
                     + 0.001 * np.sin(4 * np.pi * t)) + rng.normal(0, 20, n)


def _summary(pa, col="mean_PA@A"):
    return pd.DataFrame({"timestamp": _times(len(pa)), col: pa})


# ── The rule ────────────────────────────────────────────────────────────


def test_the_implied_elevation_inverts_the_fallback_formula():
    for z in (-200.0, 0.0, 416.0, 1356.0, 3500.0):
        assert implied_elevation(elevation_pressure(z)) == pytest.approx(z, abs=1e-6)
        cn = {"flux_computation.barometric_pressure_formula": "campbell_norman"}
        assert implied_elevation(elevation_pressure(z, cn), cn) == pytest.approx(z, abs=1e-6)
    assert implied_elevation(0.0) is None and implied_elevation(float("nan")) is None


def test_the_thresholds_are_project_keys():
    rule = pressure_run_rule_from({})
    assert (rule.tolerance, rule.share, rule.spread, rule.formula) == (0.10, 0.9, 0.02, "isa")
    rule = pressure_run_rule_from({"flux_computation.pressure_run_share": "0.8",
                                   "flux_computation.pressure_run_spread": "0.05",
                                   "flux_computation.pressure_tolerance": "0.2",
                                   "flux_computation.barometric_pressure_formula":
                                       "campbell_norman"})
    assert (rule.tolerance, rule.share, rule.spread, rule.formula) == (
        0.2, 0.8, 0.05, "campbell_norman")
    assert pressure_run_rule_from({"flux_computation.pressure_run_share": "7"}).share == 1.0
    assert pressure_run_rule_from({"flux_computation.pressure_run_spread": "-1"}).spread == 0.02


def test_a_correct_elevation_changes_nothing():
    table = pressure_run_table(_summary(_weather()), TRUE_ELEV)
    assert list(table["verdict"]) == [PRESSURE_PER_SLOT]
    assert int(table["beyond"].iloc[0]) == 0
    assert pressure_run_verdict(table) is None
    assert site_elevation_notes(_summary(_weather()), TRUE_ELEV) == []


@pytest.mark.parametrize("declared", [TRUE_ELEV + 1500.0, TRUE_ELEV - 1500.0])
def test_an_elevation_1500_m_off_keeps_a_good_barometer(declared):
    summary = _summary(_weather())
    table = pressure_run_table(summary, declared)
    assert list(table["verdict"]) == [PRESSURE_KEPT]
    assert float(table["share"].iloc[0]) == 1.0
    verdict = pressure_run_verdict(table)
    assert verdict["barometer"] == "ec:PA@A"
    assert verdict["elevation"] == pytest.approx(TRUE_ELEV, abs=50.0)

    (note,) = site_elevation_notes(summary, declared)
    assert note.code == "site-elevation-doubtful" and note.subject == "Site"
    assert note.source == "reduce" and note.level == "warning"
    assert set(note.values) == set(NOTE_VALUES["site-elevation-doubtful"])
    assert note.values["implied_elevation"] == pytest.approx(TRUE_ELEV, abs=50.0)
    assert note.values["elevation"] == declared
    assert note.values["slots"] == note.values["slots_compared"] == N
    assert "site elevation looks wrong" in note.message
    assert f"implies {verdict['elevation']:.0f} m" in note.message


def test_a_few_spikes_do_not_unsettle_a_kept_barometer():
    pa = _weather()
    pa[::50] = 0.0                          # 2 % of the slots read zero
    table = pressure_run_table(_summary(pa), TRUE_ELEV + 1500.0)
    assert list(table["verdict"]) == [PRESSURE_KEPT]
    # the kept barometer's spikes are still judged per slot, at the implied elevation
    verdict = pressure_run_verdict(table)
    assert verdict["elevation"] == pytest.approx(TRUE_ELEV, abs=50.0)


def test_a_dead_barometer_at_a_correct_elevation_is_replaced():
    # reading zero, or stuck at a sea-level default
    for dead in (np.zeros(N), np.full(N, 101325.0)):
        table = pressure_run_table(_summary(dead), TRUE_ELEV)
        assert list(table["verdict"]) == [PRESSURE_REPLACED]
        assert pressure_run_verdict(table) is None
    # a barometer that fails half way: beyond in half its slots, the elevation stands
    half = _weather()
    half[N // 2:] = 0.0
    table = pressure_run_table(_summary(half), TRUE_ELEV)
    assert list(table["verdict"]) == [PRESSURE_PER_SLOT]
    assert pressure_run_verdict(table) is None


@pytest.mark.parametrize("factor", [10.0, 0.1])
def test_a_factor_10_unit_error_is_replaced(factor):
    summary = _summary(_weather() * factor)
    table = pressure_run_table(summary, TRUE_ELEV)
    assert list(table["verdict"]) == [PRESSURE_REPLACED]
    assert pressure_run_verdict(table) is None
    assert site_elevation_notes(summary, TRUE_ELEV) == []


def test_a_barometer_that_switches_unit_is_not_steady():
    # at the wrong elevation (~71.4 kPa) a third of the run reads right
    # (+20 %), the rest at half the pressure (-40 %): beyond everywhere, not steady
    pa = _weather()
    pa[N // 3:] *= 0.5
    table = pressure_run_table(_summary(pa), TRUE_ELEV + 1500.0)
    assert list(table["verdict"]) == [PRESSURE_REPLACED]
    assert float(table["share"].iloc[0]) == 1.0


def test_a_barometer_that_stands_by_the_elevation_keeps_it():
    good = _weather()
    summary = pd.DataFrame({"timestamp": _times(), "bm_PA": good * 1.15,
                            "mean_PA@A": good})
    table = pressure_run_table(summary, TRUE_ELEV)
    assert dict(zip(table["candidate"], table["verdict"])) == {
        "biomet:PA": PRESSURE_KEPT, "ec:PA@A": PRESSURE_PER_SLOT}
    assert pressure_run_verdict(table) is None


def test_the_biomet_barometer_comes_first():
    good = _weather()
    summary = pd.DataFrame({"timestamp": _times(), "bm_PA": good,
                            "mean_PA@A": good * 1.005})
    verdict = pressure_run_verdict(pressure_run_table(summary, TRUE_ELEV + 1500.0))
    assert verdict["barometer"] == "biomet:PA"


def test_the_elevation_may_change_along_the_record():
    # the declared elevation is wrong only in the second half of the record
    z = np.full(N, TRUE_ELEV)
    z[N // 2:] = TRUE_ELEV + 1500.0
    table = pressure_run_table(_summary(_weather()), z)
    assert list(table["verdict"]) == [PRESSURE_PER_SLOT]


# ── Where it is applied ─────────────────────────────────────────────────


def _pa_used(st_pa, elevation, checks=None):
    st = {"T_SONIC@A": 300.0, "H2O_MIXING_RATIO@A": 0.01, "PA@A": st_pa}
    res = SonicResults(anemometer_id="A", st=st)
    cfg = normalize_cfg({}, "x.ini")
    if checks is not None:
        cfg = cfg.copy_with(**{SLOT_AIR_CHECKS: checks})
    _, _, res = thermodynamics_driver(cfg, {"Site": {"elevation": str(elevation)}}, res,
                                      bm=None, primary_h2o_ga="A")
    return getattr(res.td["PA"], "magnitude", res.td["PA"])


def test_thermodynamics_keeps_the_barometer_the_run_kept():
    wrong = TRUE_ELEV + 1500.0
    p_wrong = elevation_pressure(wrong)
    kept = {"pa": {"barometer": "ec:PA@A", "elevation": 1360.0}}
    # per slot alone: the good barometer is replaced by the wrong elevation's pressure
    assert _pa_used(P_TRUE, wrong) == pytest.approx(p_wrong)
    # the run kept it: the barometer, in every slot
    assert _pa_used(P_TRUE * 1.01, wrong, kept) == pytest.approx(P_TRUE * 1.01)
    # a spike in a kept barometer is still taken as missing, and the slot
    # falls back to the implied elevation's pressure (task 092)
    assert _pa_used(0.0, wrong, kept) == pytest.approx(elevation_pressure(1360.0))
    # a day verdict alone changes nothing
    assert _pa_used(P_TRUE, wrong, {"ta": {}}) == pytest.approx(p_wrong)


# ── Task 092: a kept run's gaps take the implied elevation's pressure ───


def test_a_kept_run_with_gaps_in_pa_falls_back_to_the_implied_elevation():
    wrong = TRUE_ELEV + 1500.0
    pa = _weather()
    pa[::7] = np.nan                                   # one slot in seven has no reading
    verdict = pressure_run_verdict(pressure_run_table(_summary(pa), wrong))
    assert verdict is not None
    implied = verdict["elevation"]
    kept = {"pa": verdict}
    used = np.array([_pa_used(p, wrong, kept) for p in pa])
    gaps = np.isnan(pa)
    # the gaps: the implied elevation's pressure, near the barometer's, not
    # the declared elevation's 18 % below it
    assert used[gaps] == pytest.approx(np.full(gaps.sum(), elevation_pressure(implied)))
    assert abs(elevation_pressure(implied) / np.nanmedian(pa) - 1) < 0.001
    # the readings: the barometer
    assert used[~gaps] == pytest.approx(pa[~gaps])


def test_a_normal_run_with_gaps_in_pa_is_unchanged():
    pa = _weather()
    pa[::7] = np.nan
    assert pressure_run_verdict(pressure_run_table(_summary(pa), TRUE_ELEV)) is None
    used = np.array([_pa_used(p, TRUE_ELEV) for p in pa])
    gaps = np.isnan(pa)
    assert used[gaps] == pytest.approx(np.full(gaps.sum(), P_TRUE))
    assert used[~gaps] == pytest.approx(pa[~gaps])


def test_the_drift_steps_fallback_follows_the_run_verdict():
    from fluxit.steps.raw.correct_concentration_drift import _barometric_pressure
    md = {"Site": {"elevation": "2856"}}
    declared = _barometric_pressure(md)
    assert _barometric_pressure(md, {SLOT_AIR_CHECKS: {"ta": {}}}) == declared
    kept = {SLOT_AIR_CHECKS: {"pa": {"barometer": "ec:PA@A", "elevation": 1356.0}}}
    assert _barometric_pressure(md, kept) == pytest.approx(
        _barometric_pressure({"Site": {"elevation": "1356"}}))
    assert _barometric_pressure(md, kept) > 1.2 * declared


def test_the_check_elevation_comes_from_the_slot_checks():
    assert pressure_check_elevation(2856.0, None) == 2856.0
    assert pressure_check_elevation(2856.0, {SLOT_AIR_CHECKS: {"ta": {}}}) == 2856.0
    cfg = {SLOT_AIR_CHECKS: {"pa": {"barometer": "ec:PA@A", "elevation": 1360.0}}}
    assert pressure_check_elevation(2856.0, cfg) == 1360.0


class _OneState:
    """A metadata source with one state, as ``SlotMetadata`` answers."""

    def __init__(self, elevation):
        self._state = {"Site.elevation": elevation}

    def state_index_at(self, ts):
        return 0

    def state(self, i):
        return dict(self._state)


def test_processing_hands_every_slot_the_run_verdict(tmp_path, monkeypatch):
    store_dir = tmp_path / "store"
    reduction = store_dir / "ec" / "reduction" / "1800"
    reduction.mkdir(parents=True)
    _summary(_weather()).to_parquet(reduction / "summary.parquet")
    slots = [types.SimpleNamespace(timestamp=int(t.timestamp())) for t in _times()]
    cfg = normalize_cfg({"flux_computation": {"air_temperature_sonic_fallback": "false"}},
                        "x.ini")

    checks = run_mod._air_checks_by_slot(cfg, store_dir, _OneState(TRUE_ELEV + 1500.0), slots)
    assert len(checks) == N
    pa = checks[slots[0].timestamp]["pa"]
    assert pa["barometer"] == "ec:PA@A"
    assert pa["elevation"] == pytest.approx(TRUE_ELEV, abs=50.0)
    assert run_mod._air_checks_by_slot(cfg, store_dir, _OneState(TRUE_ELEV), slots) == {}


def test_the_reduction_writes_the_note(tmp_path, monkeypatch):
    reduction = tmp_path / "ec" / "reduction" / "1800"
    reduction.mkdir(parents=True)
    _summary(_weather()).to_parquet(reduction / "summary.parquet")
    store = types.SimpleNamespace(reduction_dir_for=lambda seconds: reduction,
                                  manifest=types.SimpleNamespace(reduce_notes=[]))
    from fluxit import slot_metadata
    monkeypatch.setattr(slot_metadata.SlotMetadata, "from_store",
                        classmethod(lambda cls, s: _OneState(TRUE_ELEV + 1500.0)))
    assert reduce_mod._keep_reduce_notes(store, 5.0, pressure_rule=pressure_run_rule_from({}),
                                         slot_seconds=1800)
    (note,) = store.manifest.reduce_notes
    assert note["code"] == "site-elevation-doubtful"
    assert note["values"]["implied_elevation"] == pytest.approx(TRUE_ELEV, abs=50.0)

    monkeypatch.setattr(slot_metadata.SlotMetadata, "from_store",
                        classmethod(lambda cls, s: _OneState(TRUE_ELEV)))
    assert reduce_mod._keep_reduce_notes(store, 5.0, slot_seconds=1800)
    assert store.manifest.reduce_notes == []


def test_the_note_code_is_catalogued():
    assert NOTE_CODES["site-elevation-doubtful"].origin == "reduce"
    (note,) = site_elevation_notes(_summary(_weather()), TRUE_ELEV + 1500.0)
    assert all(isinstance(v, (int, float, str)) and not (isinstance(v, float) and math.isnan(v))
               for v in note.values.values())
