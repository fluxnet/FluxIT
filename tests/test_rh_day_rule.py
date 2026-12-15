"""The biomet RH judged per local day against the analyser (task 090).

Only where the analyser is physical (RH_a <= 105 % in at least 90 % of the
day's slots) and only two failures, the ones fluxit-086's survey found
unambiguous: ``flat`` (the biomet RH's range under 1 point while the
analyser's is over 15 points, at a median under 90 %) and ``far`` (the day's
median e_b / e_a outside 0.5-2, which an RH given as a fraction is). A
failed day takes the humidity a missing biomet RH takes, in thermodynamics
and in the classing RH; the biomet echo keeps the measured values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from slot_science import slot_science

from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.notes import NOTE_CODES, NOTE_VALUES
from fluxit.onboard_products import biomet_classing_rh
from fluxit.plausibility import (
    RH_DAY_FAR,
    RH_DAY_FLAT,
    RH_DAY_OK,
    RH_DAY_SHORT,
    RH_DAY_UNPHYSICAL,
    SLOT_AIR_CHECKS,
    RhDayRule,
    analyser_humidity,
    biomet_rh_notes,
    rh_day_failures,
    rh_day_rule_from,
    rh_day_rule_signature,
    rh_day_table,
)
from fluxit.steps.flux.thermodynamics import thermodynamics_driver

R_H2O = 0.010            # mol/mol dry air
PA = 95_000.0
START = pd.Timestamp("2026-04-27 07:00")   # UTC: local midnight at UTC-7
OFFSET = -7 * 3600
DAY1, DAY2 = "2026-04-27", "2026-04-28"


def _summary(days=1, n=48, h2o=R_H2O):
    """``days`` local days of half hours: T_s a diurnal wave of +-6 K about
    288 K under a constant mixing ratio, so the analyser's RH crosses about
    40-85 % each day."""
    k = np.arange(days * n)
    t = START + pd.to_timedelta(k * 30, unit="min")
    ts = 288.0 + 6.0 * np.sin(k / n * 2 * np.pi - np.pi / 2)
    return pd.DataFrame({"timestamp": t, "mean_T_SONIC@A": ts,
                         "mean_H2O_MIXING_RATIO@A": h2o, "mean_PA@A": PA})


def _rh_a(s):
    return analyser_humidity(s, elevation=500.0)[1]


def _table(s, **rule):
    return rh_day_table(s, RhDayRule(**rule), utc_offset_s=OFFSET, elevation=500.0)


def _verdicts(s, **rule):
    t = _table(s, **rule)
    return dict(zip(zip(t["candidate"], t["day"]), t["verdict"])), t


def test_the_analyser_crosses_a_humid_days_range():
    rh = _rh_a(_summary())
    assert 35 < rh.min() < 45 and 80 < rh.max() < 90


def test_a_working_sensor_is_kept():
    s = _summary()
    s["bm_RH"] = np.clip(_rh_a(s) * 1.05 + 1.0, 0, 100)
    v, t = _verdicts(s)
    assert v == {("biomet:RH", DAY1): RH_DAY_OK}
    assert t.loc[0, "ratio"] == pytest.approx(1.07, abs=0.03)
    assert rh_day_failures(s, t, utc_offset_s=OFFSET) == {}
    assert biomet_rh_notes(t, RhDayRule()) == []


def test_a_flat_sensor_fails_its_day():
    s = _summary(days=2)
    rh_a = _rh_a(s)
    s["bm_RH"] = np.where(np.arange(len(s)) < 48, 60.0, rh_a)
    v, t = _verdicts(s)
    assert v == {("biomet:RH", DAY1): RH_DAY_FLAT, ("biomet:RH", DAY2): RH_DAY_OK}
    row = t.iloc[0]
    assert row["range_b"] == 0 and row["range_a"] > 15 and row["median_a"] < 90
    failures = rh_day_failures(s, t, utc_offset_s=OFFSET)
    assert len(failures) == 48
    assert set(map(str, failures.values())) == {str({"biomet:RH": RH_DAY_FLAT})}


def test_flat_needs_the_analyser_to_move_below_saturation():
    s = _summary()
    s["bm_RH"] = 60.0
    # the analyser's range must be over 15 points ...
    assert _verdicts(s, analyser_range=60.0)[0] == {("biomet:RH", DAY1): RH_DAY_OK}
    # ... at a median under 90 %
    assert _verdicts(s, analyser_median_max=50.0)[0] == {("biomet:RH", DAY1): RH_DAY_OK}


def test_rh_given_as_a_fraction_is_far():
    s = _summary()
    s["bm_RH"] = _rh_a(s) / 100.0
    v, t = _verdicts(s)
    assert v == {("biomet:RH", DAY1): RH_DAY_FAR}
    assert t.loc[0, "ratio"] == pytest.approx(0.01, rel=0.01)


def test_the_fog_day_signature_is_not_flagged():
    # csi-week 05-07: the biomet RH at 93-100 % in whole percents while the
    # open-path analyser reads a drier air; the analyser is what fails there
    s = _summary()
    k = np.arange(len(s))
    s["bm_RH"] = np.round(96.5 + 3.5 * np.sin(k / 48 * 2 * np.pi))
    v, t = _verdicts(s)
    assert v == {("biomet:RH", DAY1): RH_DAY_OK}
    assert 1.0 < t.loc[0, "ratio"] < 2.0 and t.loc[0, "range_b"] >= 1


def test_a_warm_sonic_does_not_fail_a_working_sensor():
    # BE-Bra 2023: the sonic 5-13 K above the biomet TA; at the sonic's
    # temperature e_b / e_a read 2.0-2.3 on working days (fluxit-090)
    s = _summary(h2o=0.005)
    s["bm_TA"] = s["mean_T_SONIC@A"] - 10.0
    s["bm_RH"] = np.clip(_rh_a(s), 0, 100)       # the analyser's RH at TA
    v, t = _verdicts(s)
    assert v == {("biomet:RH", DAY1): RH_DAY_OK}
    assert t.loc[0, "ratio"] == pytest.approx(1.0, abs=0.02)


def test_a_day_with_the_analyser_unphysical_is_not_judged():
    s = _summary(h2o=0.025)          # an analyser reading above saturation
    rh_a = _rh_a(s)
    assert np.mean(rh_a <= 105) < 0.9
    s["bm_RH"] = 60.0                # flat, and far from it
    v, t = _verdicts(s)
    assert v == {("biomet:RH", DAY1): RH_DAY_UNPHYSICAL}
    assert rh_day_failures(s, t, utc_offset_s=OFFSET) == {}


def test_a_short_day_is_not_judged():
    s = _summary(n=48).iloc[:20].copy()
    s["bm_RH"] = 60.0
    assert _verdicts(s)[0] == {("biomet:RH", DAY1): RH_DAY_SHORT}


def test_every_biomet_rh_is_judged_on_its_own():
    s = _summary()
    s["bm_RH_1_1_1"] = _rh_a(s)
    s["bm_RH_1_2_1"] = 55.0
    v, _ = _verdicts(s)
    assert v == {("biomet:RH_1_1_1", DAY1): RH_DAY_OK,
                 ("biomet:RH_1_2_1", DAY1): RH_DAY_FLAT}


def test_no_biomet_rh_or_no_analyser_gives_no_table():
    assert _table(_summary()).empty
    s = _summary().drop(columns=["mean_H2O_MIXING_RATIO@A"])
    s["bm_RH"] = 60.0
    assert _table(s).empty


def test_the_note_names_the_days_and_the_reason():
    s = _summary(days=2)
    s["bm_RH"] = 60.0
    t = _table(s)
    notes = biomet_rh_notes(t, RhDayRule())
    assert len(notes) == 1
    n = notes[0].to_dict()
    assert n["code"] == "biomet-rh-implausible" and n["subject"] == "biomet.vid.RH"
    assert n["values"]["reason"] == RH_DAY_FLAT
    assert n["values"]["days"] == [DAY1, DAY2]
    assert DAY1 in n["message"] and "flat" in n["message"]
    assert [e["day"] for e in n["values"]["evidence"]] == [DAY1, DAY2]
    assert "biomet-rh-implausible" in NOTE_CODES
    assert set(NOTE_VALUES["biomet-rh-implausible"]) == set(n["values"])


def test_the_rule_reads_the_project_keys():
    assert rh_day_rule_from({}) == RhDayRule()
    assert rh_day_rule_signature({}) == ""
    cfg = {"biomet.rh_day_check": "false", "biomet.rh_day_flat_range": "2",
           "biomet.rh_day_ratio_min": "0.4", "biomet.rh_day_ratio_max": "-1"}
    rule = rh_day_rule_from(cfg)
    assert not rule.enabled and rule.flat_range == 2.0 and rule.ratio_min == 0.4
    assert rule.ratio_max == 2.0      # not a positive number: the default
    assert rh_day_rule_signature(cfg).startswith("|rh_day=")


# ── the consumers follow the verdict ──

def _checks(cfg, rh):
    return cfg.copy_with(**{SLOT_AIR_CHECKS: {"rh": rh}})


def test_the_classing_rh_drops_a_failed_biomet_rh():
    cfg = normalize_cfg({}, "x.ini")
    assert biomet_classing_rh(cfg, {"RH": 60.0}) == 60.0
    assert biomet_classing_rh(_checks(cfg, {"biomet:RH": RH_DAY_FLAT}), {"RH": 60.0}) is None
    # another variable's failure does not touch it
    assert biomet_classing_rh(_checks(cfg, {"biomet:RH_1_2_1": RH_DAY_FAR}),
                              {"RH": 60.0}) == 60.0


def _td(bm=None, rh=None):
    cfg = normalize_cfg({}, "x.ini")
    if rh is not None:
        cfg = _checks(cfg, rh)
    res = SonicResults(anemometer_id="A", st={"T_SONIC@A": 290.0, "PA@A": PA,
                                              "H2O_MIXING_RATIO@A": R_H2O})
    md = {"Site": {"elevation": "500"},
          "instrument.A": {"id": "irga", "type": "integrated", "model": "irgason"}}
    _, _, res = thermodynamics_driver(cfg, md, res, science_variables=slot_science(res.st), bm=bm, primary_h2o_ga="A")
    return res.td


def _v(q):
    return float(getattr(q, "magnitude", q))


def test_thermodynamics_takes_the_analysers_humidity_on_a_failed_day():
    ec = _td()
    used = _td(bm={"RH": 30.0})
    failed = _td(bm={"RH": 30.0}, rh={"biomet:RH": RH_DAY_FAR})
    assert _v(used["RH"]) == pytest.approx(30.0, abs=2.0)
    assert _v(failed["RH"]) == pytest.approx(_v(ec["RH"]))
    assert _v(failed["E"]) == pytest.approx(_v(ec["E"]))
    assert abs(_v(ec["RH"]) - 30.0) > 10.0


# ── the reduction redoes the summary's rh over the whole summary ──

class _Manifest:
    reduce_notes: list = []


class _Store:
    def __init__(self, root):
        self._root = root
        self.manifest = _Manifest()

    def reduction_dir_for(self, slot_seconds):
        return self._root


@pytest.fixture
def _no_store_md(monkeypatch):
    import fluxit.plausibility
    import fluxit.run
    import fluxit.slot_metadata
    monkeypatch.setattr(fluxit.slot_metadata.SlotMetadata, "from_store",
                        staticmethod(lambda store: None))
    monkeypatch.setattr(fluxit.run, "_site_utc_offset_s", lambda cfg, md, ts: OFFSET)
    monkeypatch.setattr(fluxit.plausibility, "site_elevations_at",
                        lambda md, epochs: np.full(len(epochs), 500.0))


def test_the_reduction_gives_a_failed_day_the_ec_rh(tmp_path, _no_store_md):
    from fluxit.recipe import build_reduction_cfg
    from fluxit.reduce import _apply_rh_day_check

    s = _summary(days=2)
    s["rh_ec"] = np.clip(_rh_a(s), 0, 100)
    bm = np.where(np.arange(len(s)) < 48, 60.0, s["rh_ec"] + 2.0)
    s["bm_RH"] = bm
    s["rh"] = bm                         # as the overlay leaves it
    s.to_parquet(tmp_path / "summary.parquet", index=False)
    cfg = build_reduction_cfg(normalize_cfg({}, "x.ini"))
    notes = _apply_rh_day_check(_Store(tmp_path), cfg, normalize_cfg({}, "x.ini"))
    out = pd.read_parquet(tmp_path / "summary.parquet")
    np.testing.assert_allclose(out["rh"][:48], s["rh_ec"][:48])
    np.testing.assert_allclose(out["rh"][48:], bm[48:])
    np.testing.assert_allclose(out["bm_RH"], bm)        # the echo keeps it
    assert [n["values"]["days"] for n in notes] == [[DAY1]]
    # idempotent: a second pass changes nothing
    before = (tmp_path / "summary.parquet").stat().st_mtime_ns
    _apply_rh_day_check(_Store(tmp_path), cfg, normalize_cfg({}, "x.ini"))
    assert (tmp_path / "summary.parquet").stat().st_mtime_ns == before
    # the project's check off does not reach the reduction, whose day test
    # is fixed (fluxit-120): the failed day keeps the EC RH
    project_off = normalize_cfg({"biomet.rh_day_check": "false"}, "x.ini")
    off = build_reduction_cfg(project_off)
    again = _apply_rh_day_check(_Store(tmp_path), off, project_off)
    assert [n["values"]["days"] for n in again] == [[DAY1]]
    out = pd.read_parquet(tmp_path / "summary.parquet")
    np.testing.assert_allclose(out["rh"][:48], s["rh_ec"][:48])
    np.testing.assert_allclose(out["rh"][48:], bm[48:])


def test_the_reuse_fingerprint_carries_a_failed_rh_where_a_raw_step_reads_it():
    from fluxit.run import _reuse_day_verdicts
    checks = {"ta": {"ec:TA@A": "follows"}, "rh": {"biomet:RH": RH_DAY_FLAT}}
    assert _reuse_day_verdicts({"raw.compensate_timelag": "covmax"}, checks) is None
    assert _reuse_day_verdicts({"raw.compensate_timelag": "optimized"}, checks) \
        == {"rh": {"biomet:RH": RH_DAY_FLAT}}
    assert _reuse_day_verdicts({"raw.compensate_timelag": "optimized"},
                               {"ta": {"ec:TA@A": "follows"}}) is None
    assert _reuse_day_verdicts({"raw.correct_concentration_drift": "offset"}, checks) == checks
