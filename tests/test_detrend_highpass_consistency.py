"""Item 5.5: ``detrend_raw_data = none`` and ``= block`` are the same high-pass.

``raw.detrend_raw_data`` is documented as defaulting to ``none``, while the
spectral code resolves an absent key to ``"block"``. Both are right, because
``none`` and ``block`` are numerically identical: block averaging is always
present (the flux is a covariance over the averaging period, i.e. a Reynolds
decomposition), so ``_detrend_block`` is a documented no-op and ``none`` leaves
the series untouched in exactly the same way.

What was wrong was that they resolved to DIFFERENT transfer functions:
``_DETREND_METHOD_MAP`` had no ``"none"`` entry, so an explicit
``detrend_raw_data = none`` produced no high-pass correction at all, while an
absent key produced the block-average one. The Massman00 path never had this
problem — it treats block averaging as always present and adds the detrending
term on top.
"""

import numpy as np
import pandas as pd
import pytest

from fluxit.run import _run_raw_pipeline  # noqa: F401  (import sanity)
from fluxit.steps.flux.spectral_corrections import _DETREND_METHOD_MAP
from fluxit.steps.raw.detrend_raw_data import detrend_raw_data_driver
from fluxit.aggregates import SonicResults


# ---------------------------------------------------------------------------
# The transfer-function map
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spelling", ["none", "off", "skip", "block", "ba"])
def test_no_detrending_resolves_to_the_block_average_high_pass(spelling):
    assert _DETREND_METHOD_MAP[spelling] == "block"


def test_absent_key_default_agrees_with_explicit_none():
    """The ``or "block"`` default and an explicit ``none`` must agree."""
    absent = _DETREND_METHOD_MAP.get(str(None or "block").strip().lower())
    explicit = _DETREND_METHOD_MAP.get("none")
    assert absent == explicit == "block"


def test_real_detrending_methods_are_not_collapsed_into_block():
    assert _DETREND_METHOD_MAP["linear"] == "linear"
    assert _DETREND_METHOD_MAP["running_mean"] == "running_mean"
    assert _DETREND_METHOD_MAP["running_median"] == "running_mean"


def test_als_and_custom_have_no_analytical_transfer_function():
    """Deliberate absences: no closed form (als) / unknown (custom)."""
    assert "als" not in _DETREND_METHOD_MAP
    assert "custom" not in _DETREND_METHOD_MAP


# ---------------------------------------------------------------------------
# The premise: none and block really do leave the data identical
# ---------------------------------------------------------------------------

def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 600
    trend = np.linspace(0.0, 2.0, n)          # a trend a real method would remove
    d = pd.DataFrame({
        "U@A": rng.normal(3.0, 0.5, n) + trend,
        "V@A": rng.normal(0.0, 0.3, n),
        "W@A": rng.normal(0.0, 0.1, n) + trend,
        "T_SONIC@A": rng.normal(293.0, 0.5, n) + trend,
    })
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A",
                              "T_SONIC": "T_SONIC@A"}
    d.attrs["sa_handle"] = "A"
    return d


def _detrended(method: str) -> pd.DataFrame:
    cfg = {"raw.detrend_raw_data": method}
    d = _frame()
    # The frame has no time index, so the frequency is declared, as the
    # metadata does: a running filter's window is a time.
    md = {"Site": {"sampling_frequency": 10.0}}
    _cfg, _md, out, _res = detrend_raw_data_driver(cfg, md, d, SonicResults())
    return out


def test_none_and_block_leave_the_series_identical():
    """The premise behind mapping them to the same transfer function."""
    pd.testing.assert_frame_equal(_detrended("none"), _detrended("block"))


def test_a_real_detrending_method_changes_the_series():
    """Guard: the fixture can tell a genuine no-op from a driver that ran.

    Uses ``running_mean`` rather than ``linear`` deliberately. ``linear`` and
    ``als`` currently raise ``ValueError: assignment destination is read-only``
    under pandas 3 — see docs/evidence/2026-09-06-fix-report.md, "Found along the way". Asserting on them
    here would make this test a hostage to that separate defect.
    """
    block = _detrended("block")
    running = _detrended("running_mean")
    assert not np.allclose(block["W@A"].to_numpy(), running["W@A"].to_numpy())
