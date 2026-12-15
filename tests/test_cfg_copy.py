"""``Cfg.copy`` is an independent copy, and the reduction recipe stays out
of the run's own settings.

``copy.copy`` on a ``Cfg`` copies the object and shares both of its dicts,
so a key set on the "copy" lands in the original. ``_run_reduction_pipeline``
built its recipe config that way. Whenever the reduction ran in the main
process -- ``runtime.num_workers = 1``, or a single stale slot -- its
overrides (mauder13 despiking, covmax time lags, the vitale20 battery,
double rotation, the plausibility bounds, ...) replaced the run's own
``raw.*`` settings in place, and the ``process`` that ``run`` chains next
computed the fluxes under the recipe's choices, not the user's. With a
reuse folder configured, the same leak made the settings comparison fail
and nothing was reused.

Evidence: docs/evidence/2026-10-07-reuse-cache-fingerprint.md.
"""

from __future__ import annotations

import copy

import pandas as pd

from fluxit.config import normalize_cfg
from fluxit.reduce import _run_reduction_pipeline


def _cfg(tmp_path):
    return normalize_cfg({
        "raw.despike_raw_data": "none",
        "raw.compensate_timelag": "none",
        "raw.run_qc_tests": "none",
        "time.slot_minutes": "30",
    }, str(tmp_path / "project.ini"))


def test_copy_copy_shares_the_dicts(tmp_path):
    """The mechanism, pinned: this is why ``Cfg.copy`` exists."""
    cfg = _cfg(tmp_path)
    shared = copy.copy(cfg)
    shared["raw.despike_raw_data"] = "mauder13"
    assert cfg.get("raw.despike_raw_data") == "mauder13"


def test_cfg_copy_is_independent_in_both_dicts(tmp_path):
    cfg = _cfg(tmp_path)
    dup = cfg.copy()
    dup["raw.despike_raw_data"] = "mauder13"
    dup["raw.new_key"] = "x"

    assert cfg.get("raw.despike_raw_data") == "none"
    assert "raw.new_key" not in cfg.flat
    # The tree too: attribute access reads it, and ``__setitem__`` writes it
    # (a node with children answers through ``str``, a leaf is its value).
    assert str(cfg.raw.despike_raw_data) == "none"
    assert cfg.raw.new_key is None
    assert dup.get("raw.despike_raw_data") == "mauder13"
    assert str(dup.raw.despike_raw_data) == "mauder13"
    assert dup.raw.new_key == "x"


def test_the_reduction_recipe_does_not_reach_the_callers_cfg(tmp_path):
    """The overrides are applied before the pipeline touches the data, so
    an empty frame and no metadata are enough to see whether they leak."""
    cfg = _cfg(tmp_path)
    before = copy.deepcopy(cfg.flat)

    _run_reduction_pipeline(cfg, {}, pd.DataFrame())

    assert cfg.flat == before
    assert cfg.get("raw.despike_raw_data") == "none"
    assert cfg.get("raw.compensate_timelag") == "none"
    assert cfg.get("raw.run_qc_tests") == "none"
    assert cfg.get("raw.filter_physical_thresholds.min.U") is None
