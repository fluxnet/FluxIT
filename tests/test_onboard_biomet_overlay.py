"""Biomet overlay onto onboarding summary rows must honour use_for_td.RH.

Regression for the defect where onboard.py replaced the EC-derived working RH
with biomet RH whenever biomet was *ingested*, ignoring use_for_td.RH. That put
FluxIT's H2O spectral classification on a different RH than EddyPro (which, with its
biom_rh=-1, reads biomet but computes RH from EC data). The bm_* echo columns
must still be written unconditionally, as EddyPro echoes biomet to its output.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fluxit.biomet import BiometBundle
from fluxit.reduce import _overlay_biomet_on_summary

_TS = pd.Timestamp("2024-05-23 07:30:00", tz="UTC")
_EPOCH = int(_TS.timestamp())


def _bundle(rh=79.96, ta=286.2):
    """A one-slot biomet bundle keyed to _TS."""
    return BiometBundle(
        enabled=True,
        by_slot={_EPOCH: {"RH": rh, "TA": ta}},
        vars=["RH", "TA"],
        units={"RH": "percent", "TA": "K"},
        use_for_td=True,   # global; per-variable cfg keys take precedence
    )


def _rows():
    # EC-derived RH already present on the summary row (EP's RH_EP ≈ 57.6).
    return [{"timestamp": _TS, "rh": 57.607}]


def test_rh_not_overwritten_when_use_for_td_false():
    """use_for_td.RH=false (ep2fluxit's translation of biom_rh=-1) → keep EC RH."""
    rows = _rows()
    n = _overlay_biomet_on_summary({"biomet.use_for_td.RH": "false"}, rows, _bundle())
    assert n == 1
    assert rows[0]["rh"] == 57.607          # EC-derived RH untouched
    # bm_* echo columns are written regardless of use_for_td.
    assert rows[0]["bm_RH"] == 79.96
    assert rows[0]["bm_TA"] == 286.2


def test_rh_overwritten_when_use_for_td_true():
    rows = _rows()
    n = _overlay_biomet_on_summary({"biomet.use_for_td.RH": "true"}, rows, _bundle())
    assert n == 1
    assert rows[0]["rh"] == 79.96           # biomet RH substituted
    assert rows[0]["bm_RH"] == 79.96


def test_rh_default_uses_biomet_when_unset():
    """No use_for_td keys → default true (biomet used), preserving prior behaviour
    for configs that never set the knob."""
    rows = _rows()
    _overlay_biomet_on_summary({}, rows, _bundle())
    assert rows[0]["rh"] == 79.96


def test_per_variable_key_overrides_global():
    rows = _rows()
    cfg = {"biomet.use_for_td": "true", "biomet.use_for_td.RH": "false"}
    _overlay_biomet_on_summary(cfg, rows, _bundle())
    assert rows[0]["rh"] == 57.607          # per-variable false wins


def test_global_use_for_td_false_blocks_rh():
    rows = _rows()
    _overlay_biomet_on_summary({"biomet.use_for_td": "false"}, rows, _bundle())
    assert rows[0]["rh"] == 57.607
    assert rows[0]["bm_RH"] == 79.96        # echo still happens


def test_out_of_range_biomet_rh_never_substituted():
    """Even with use_for_td.RH=true, an out-of-range biomet RH is ignored."""
    rows = _rows()
    _overlay_biomet_on_summary({"biomet.use_for_td.RH": "true"}, rows,
                               _bundle(rh=-9999.0))
    assert rows[0]["rh"] == 57.607
    assert rows[0]["bm_RH"] == -9999.0      # echoed as-is


def test_disabled_or_empty_bundle_is_noop():
    rows = _rows()
    assert _overlay_biomet_on_summary({}, rows, None) == 0
    empty = BiometBundle(enabled=False, by_slot={}, vars=[], units={}, use_for_td=True)
    assert _overlay_biomet_on_summary({}, rows, empty) == 0
    assert rows[0] == {"timestamp": _TS, "rh": 57.607}    # untouched
