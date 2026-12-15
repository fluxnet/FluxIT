"""Every detrending method must actually run, and do what it says.

Found while writing the item 5.5 tests: under pandas 3 a Series' ``to_numpy()``
returns a **read-only** array (copy-on-write), including from ``read_csv``. Two
methods then wrote into that array in place and raised
``ValueError: assignment destination is read-only``:

* ``_detrend_linear``  — ``arr[valid] -= slope_component[valid]``
* ``_detrend_als``     — ``arr[valid] = arr[valid] - baseline[valid] + mean``

So ``raw.detrend_raw_data = linear`` and ``= als`` — two of the six advertised
methods — were unusable on the current dependency set, and nothing in the suite
exercised them end to end.

These tests drive every method through its driver, so a method that cannot run
fails here rather than in a user's run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit.aggregates import SonicResults
from fluxit.steps.raw.detrend_raw_data import detrend_raw_data_driver


FS = 20.0
N = 1200  # 60 s at 20 Hz


def _frame() -> pd.DataFrame:
    """A frame with a deliberate linear trend on W and T_SONIC."""
    rng = np.random.default_rng(11)
    trend = np.linspace(0.0, 2.0, N)
    d = pd.DataFrame({
        "U@A": rng.normal(3.0, 0.5, N) + trend,
        "V@A": rng.normal(0.0, 0.3, N),
        "W@A": rng.normal(0.0, 0.1, N) + trend,
        "T_SONIC@A": rng.normal(293.0, 0.5, N) + trend,
    })
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A",
                              "T_SONIC": "T_SONIC@A"}
    d.attrs["sa_handle"] = "A"
    return d


def _md() -> dict:
    return {"Site": {"sampling_frequency": FS}, "sampling_frequency": FS}


# The running methods default to a 200 s time constant. This fixture is 60 s
# long, and a centred window wider than the series collapses to a constant
# baseline — i.e. a genuine no-op. Use a window that fits, so the tests exercise
# the filter rather than that degenerate case.
RUNNING_TIME_CONSTANT = 10.0


def _run(method: str, **extra) -> pd.DataFrame:
    cfg = {"raw.detrend_raw_data": method, "raw.sample_hz": FS,
           "raw.detrend_raw_data.time_constant": RUNNING_TIME_CONSTANT, **extra}
    _c, _m, out, _r = detrend_raw_data_driver(cfg, _md(), _frame(), SonicResults())
    return out


def test_a_running_window_wider_than_the_slot_is_a_no_op():
    """Pins the degenerate case the fixture above deliberately avoids."""
    wide = {"raw.detrend_raw_data.time_constant": 10_000.0}
    pd.testing.assert_frame_equal(_run("running_median", **wide), _frame())


ALL_METHODS = ["none", "block", "linear", "running_mean", "running_median", "als"]


@pytest.mark.parametrize("method", ALL_METHODS)
def test_method_runs_without_raising(method):
    """The regression: linear and als raised under pandas 3."""
    out = _run(method)
    assert list(out.columns) == ["U@A", "V@A", "W@A", "T_SONIC@A"]
    assert len(out) == N


@pytest.mark.parametrize("method", ALL_METHODS)
def test_method_leaves_no_new_nans(method):
    before = _frame()
    after = _run(method)
    for col in before.columns:
        assert after[col].notna().sum() == before[col].notna().sum(), col


@pytest.mark.parametrize("method", ["linear", "running_mean", "running_median", "als"])
def test_real_method_changes_a_trending_series(method):
    """A method that silently did nothing would pass the smoke test above."""
    block = _run("block")
    out = _run(method)
    assert not np.allclose(block["W@A"].to_numpy(), out["W@A"].to_numpy()), method


@pytest.mark.parametrize("method", ALL_METHODS)
def test_every_method_is_mean_preserving(method):
    """Documented contract: detrending removes the trend, not the level."""
    before = _frame()
    after = _run(method)
    for col in before.columns:
        assert after[col].mean() == pytest.approx(before[col].mean(), rel=1e-6), col


def test_linear_removes_the_slope():
    """The trend on W is 2.0 over N samples; the residual slope must vanish."""
    out = _run("linear")
    t = np.arange(N, dtype=float)
    slope = np.polyfit(t, out["W@A"].to_numpy(), 1)[0]
    before_slope = np.polyfit(t, _frame()["W@A"].to_numpy(), 1)[0]
    assert abs(slope) < abs(before_slope) / 100.0


def test_none_and_block_are_identical():
    pd.testing.assert_frame_equal(_run("none"), _run("block"))


def test_als_honours_its_parameters():
    """Different smoothness must give a different baseline, not a silent default."""
    a = _run("als", **{"raw.detrend_raw_data.als.lam": 1e4})
    b = _run("als", **{"raw.detrend_raw_data.als.lam": 1e8})
    assert not np.allclose(a["W@A"].to_numpy(), b["W@A"].to_numpy())
