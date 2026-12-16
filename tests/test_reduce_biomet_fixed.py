"""Biomet in the reduction by a fixed rule (fluxit-120): the project's
``[biomet] use_for_td``, ``[biomet.thermodynamics]`` and day-test thresholds
do not reach it, and a biomet RH is screened slot by slot for isolated
spikes and a stuck logger before the reduction classes a slot by it."""
from __future__ import annotations

import numpy as np
import pytest

from fluxit.plausibility import (
    RH_SCREEN_SPIKE,
    RH_SCREEN_STUCK,
    RH_STUCK_SLOTS,
    RhDayRule,
    biomet_rh_screen,
    rh_day_rule_from,
)
from fluxit.recipe import build_reduction_cfg, project_signature, recipe_signature
from fluxit.steps.flux.thermodynamics import _resolve_biomet_item, _use_biomet_for_td

STEP = 1800


def _epochs(n, start=1_700_000_000):
    return start + STEP * np.arange(n)


def test_an_isolated_spike_is_rejected_and_its_neighbours_kept():
    rh = np.array([80.0, 81.0, 82.0, 40.0, 82.5, 83.0, 83.0])
    out = biomet_rh_screen(_epochs(rh.size), rh, STEP)
    assert list(out) == ["", "", "", RH_SCREEN_SPIKE, "", "", ""]


def test_a_real_step_is_not_a_spike():
    # Rain onset: RH jumps 25 points and stays -- the neighbours disagree.
    rh = np.array([60.0, 61.0, 62.0, 87.0, 90.0, 91.0])
    assert not any(biomet_rh_screen(_epochs(rh.size), rh, STEP))


def test_a_slot_across_a_gap_has_no_neighbour():
    t = _epochs(5)
    t[3:] += STEP                     # a missing slot after the third
    rh = np.array([80.0, 80.0, 40.0, 80.0, 80.0])
    assert not any(biomet_rh_screen(t, rh, STEP))


def test_a_stuck_logger_is_rejected_but_saturation_is_not():
    n = RH_STUCK_SLOTS
    stuck = np.r_[[70.1, 70.4], np.full(n, 71.3), [69.0]]
    out = biomet_rh_screen(_epochs(stuck.size), stuck, STEP)
    assert list(out) == ["", ""] + [RH_SCREEN_STUCK] * n + [""]
    short = np.r_[[70.1], np.full(n - 1, 71.3), [69.0]]
    assert not any(biomet_rh_screen(_epochs(short.size), short, STEP))
    fog = np.r_[[95.0], np.full(n + 4, 100.0), [97.0]]
    assert not any(biomet_rh_screen(_epochs(fog.size), fog, STEP))


def test_the_screen_keeps_the_callers_order_and_ignores_nan():
    rh = np.array([80.0, 81.0, 82.0, 40.0, 82.5, np.nan])
    t = _epochs(rh.size)
    order = np.array([5, 3, 0, 4, 1, 2])
    out = biomet_rh_screen(t[order], rh[order], STEP)
    assert list(out) == ["", RH_SCREEN_SPIKE, "", "", "", ""]


PROJECT = {
    "biomet.enabled": "false",
    "biomet.use_for_td": "false",
    "biomet.use_for_td.RH": "false",
    "biomet.use_for_td.TA": "false",
    "biomet.thermodynamics.RH": "RH_1_2_1",
    "biomet.rh_day_check": "false",
    "biomet.rh_day_flat_range": "5",
    "biomet.data_files": "bm.csv",
}


def test_the_projects_biomet_use_does_not_reach_the_reduction():
    view = build_reduction_cfg(PROJECT)
    for var in ("TA", "PA", "RH"):
        assert _use_biomet_for_td(view, var)
    # The station's variable by name, else the first finite of the family.
    bm = {"RH_1_2_1": 40.0, "RH_1_1_1": 60.0}
    assert _resolve_biomet_item(view, bm, "RH")[0] == "RH_1_1_1"
    assert rh_day_rule_from(view) == RhDayRule()
    assert view.get("biomet.enabled") is None          # wherever the store holds biomet
    assert view.get("biomet.data_files") == "bm.csv"   # the sources still cross
    # So the project's choice changes no fingerprint ...
    assert project_signature(PROJECT) == project_signature({})
    assert build_reduction_cfg(PROJECT).flat.keys() - {"biomet.data_files"} \
        == build_reduction_cfg({}).flat.keys()
    # ... and the rule itself is in the recipe's content.
    assert len(recipe_signature()) == 16


def test_process_keeps_the_projects_biomet_use():
    assert not _use_biomet_for_td(PROJECT, "RH")
    assert _resolve_biomet_item(PROJECT, {"RH_1_2_1": 40.0, "RH_1_1_1": 60.0}, "RH")[0] \
        == "RH_1_2_1"
    with pytest.raises(AssertionError):
        assert rh_day_rule_from(PROJECT) == RhDayRule()
