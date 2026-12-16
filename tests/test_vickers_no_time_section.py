"""Vickers97 despiking runs in a project with no ``[time]`` section.

It read the slot length as ``cfg.time.slot_minutes``. Without a ``[time]``
section there is no ``time`` node, ``cfg.time`` is None, and every slot
raised ``AttributeError`` (fluxit-050, ``despike_raw_data.py:430``). The rest
of fluxit takes a missing ``slot_minutes`` as 30 minutes
(``config._slot_minutes``, ``reduce._slot_seconds``; CONFIG.md), so the
despiker does the same, and a project that sets ``[time]`` is read as before.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from fluxit.config import normalize_cfg
from fluxit.steps.raw.despike_raw_data import despike_vickers97

HZ = 10


def _frame(minutes: int = 30) -> pd.DataFrame:
    n = minutes * 60 * HZ
    rng = np.random.default_rng(7)
    idx = pd.date_range("2024-06-01", periods=n, freq=pd.Timedelta(seconds=1 / HZ))
    w = rng.normal(0.0, 0.3, n)
    ts = 20.0 + rng.normal(0.0, 0.2, n)
    w[[1000, 5000, 12000]] = 8.0        # isolated spikes
    ts[[3000, 9000]] = 35.0
    # a slow drift, so the window length decides what is a spike
    w += np.linspace(0.0, 3.0, n)
    w[[2000, 15000]] += 1.6
    return pd.DataFrame({"W": w, "T_SONIC": ts}, index=idx)


def _cfg(tmp_path, **extra):
    flat = {"raw.despike_raw_data": "vickers97", **extra}
    return normalize_cfg(flat, str(tmp_path / "project.ini"))


def _despike(cfg, d):
    md = {"Site": {"sampling_frequency": HZ}}
    _cfg_out, _md_out, out, _res = despike_vickers97(
        cfg, md, d.copy(), SimpleNamespace(raw={}))
    return out


def test_no_time_section_does_not_raise_and_matches_thirty_minutes(tmp_path):
    d = _frame()
    no_time = _cfg(tmp_path)
    assert no_time.time is None          # the case that crashed
    out = _despike(no_time, d)
    ref = _despike(_cfg(tmp_path, **{"time.slot_minutes": "30"}), d)
    pd.testing.assert_frame_equal(out, ref)
    # it despiked: the planted spikes are gone
    assert not np.array_equal(out["W"].to_numpy(), d["W"].to_numpy())


def test_a_time_section_is_still_read(tmp_path):
    """``[time] slot_minutes`` still sets the window: the same output as
    naming the averaging length explicitly."""
    minutes = "60"
    d = _frame()
    via_time = _despike(_cfg(tmp_path, **{"time.slot_minutes": minutes}), d)
    explicit = _despike(_cfg(tmp_path, **{
        "raw.despike_raw_data.vickers97.avrg_len_minutes": minutes}), d)
    pd.testing.assert_frame_equal(via_time, explicit)
    # and the window matters on this frame, so the equality above is not
    # two runs that both ignored the key
    default = _despike(_cfg(tmp_path), d)
    assert not via_time.equals(default)
