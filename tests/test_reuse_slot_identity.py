"""Item 1 regression: the reuse path must stamp slot identity onto ``md``.

Background
----------
``_load_from_store`` and ``_load_from_raw`` both write ``_slot_epoch_utc`` /
``_slot_label_local`` / ``_slot_minutes`` onto the per-slot ``md`` dict.
``_load_from_reuse`` did not. Downstream steps read the slot timestamp off
``md``, not off the ``Slot`` object, so on the reuse path
``_slot_utc_timestamp(md)`` returned ``None``.

The visible consequence was in in_situ: ``_get_fratini_fc`` resolves the
month class for every NON-sorbing gas through that timestamp, so it returned
``(None, None)`` and the gas loop hit ``if fc is None ... continue``. CO2 (and
CH4/N2O) came out with no spectral correction factor at all — ``FC_SCF``
missing, ``FC`` uncorrected — while sorbing H2O, whose fc is keyed off RH,
was corrected normally. Nothing was logged above DEBUG, so the defect was
silent.

These tests lock both halves: the stamping itself, and the fc lookup that
depended on it.
"""

import pandas as pd
import pytest

from fluxit.run import _load_from_reuse
from fluxit.steps.flux.spectral_corrections import (
    _get_fratini_fc,
    _slot_utc_timestamp,
)
from fluxit.timeline import Slot


SLOT_TS = 1681560000  # 2023-04-15T12:00:00Z — April, so month class 4
SLOT_MONTH = 4
DECOY_MONTH = 7


def _slot() -> Slot:
    return Slot(timestamp=SLOT_TS, ts_label="20230415_1230", window_seconds=1800)


def _empty_cache_entry() -> dict:
    return {"data": {}, "units_current": {}, "cache": {"version": 2, "sa": {}}}


def test_load_from_reuse_stamps_slot_identity():
    """The reuse loader stamps the same slot-identity keys as the other two."""
    md: dict = {}
    slot = _slot()
    _load_from_reuse({"__ini_path__": ""}, md, slot, {SLOT_TS: _empty_cache_entry()})

    assert md["_slot_epoch_utc"] == SLOT_TS
    assert md["_slot_label_local"] == "20230415_1230"
    assert md["_slot_minutes"] == 30


def test_load_from_reuse_md_yields_a_slot_timestamp():
    """``_slot_utc_timestamp`` — the accessor the spectral step uses — resolves."""
    md: dict = {}
    slot = _slot()
    _load_from_reuse({"__ini_path__": ""}, md, slot, {SLOT_TS: _empty_cache_entry()})

    ts = _slot_utc_timestamp(md)
    assert ts is not None
    assert ts == pd.Timestamp("2023-04-15 12:00:00")
    assert ts.month == SLOT_MONTH


class _TFParams:
    """Minimal stand-in for the fitted transfer-function parameters."""

    def __init__(self, fc: float):
        self.fc = fc
        self.unresolved = False
        self.rolloff_diag = None


class _Config:
    month_class_map: dict = {}
    railed_bandpass = "optimal"


class _Assessment:
    """Minimal stand-in for a static-mode spectral assessment result."""

    classification_mode = "static"
    sorbing_fc_models: dict = {}
    h2o_fc_model = None

    def __init__(self, fc: float, decoy_fc: float):
        self.config = _Config()
        # Static mode keys tf_params by (gas, month_class); April -> 4.
        # The decoy is inserted FIRST so that the "any entry for this gas"
        # fallback inside _get_fratini_fc would return the wrong cut-off if the
        # month lookup were not actually exercised.
        self.tf_params = {
            ("co2", DECOY_MONTH): _TFParams(decoy_fc),
            ("co2", SLOT_MONTH): _TFParams(fc),
        }


def test_non_sorbing_fc_resolves_from_reuse_md():
    """A non-sorbing gas gets its cut-off from an ``md`` built by the reuse path.

    This is the assertion that fails on the unfixed code: without the slot
    timestamp on ``md``, ``_get_fratini_fc`` short-circuits to ``(None, None)``
    and the caller skips the gas entirely.

    The decoy month-class entry makes the assertion sharp: only a correct
    month resolution returns 1.9068.
    """
    md: dict = {}
    _load_from_reuse({"__ini_path__": ""}, md, _slot(),
                     {SLOT_TS: _empty_cache_entry()})

    fc, tp = _get_fratini_fc("co2", md, {}, _Assessment(1.9068, 0.4242))

    assert fc == pytest.approx(1.9068)
    assert tp is not None


def test_non_sorbing_fc_is_none_without_slot_identity():
    """Guard: the failure mode is real — no timestamp on md means no fc.

    Pins the mechanism, so a future change that stops stamping ``md`` is caught
    by the test above rather than silently reintroducing the defect.
    """
    fc, tp = _get_fratini_fc("co2", {}, {}, _Assessment(1.9068, 0.4242))

    assert fc is None
    assert tp is None
