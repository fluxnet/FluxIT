"""``detrend_or_centre`` on an empty or all-NaN series raises no numpy
"Mean of empty slice" warning -- its source line used to land in the run
log -- and returns what ``arr - np.nanmean(arr)`` returned for it, dtype
and bits included (fluxit-192)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from fluxit.steps.raw.qc_tests import _common as C

CASES = {
    "empty": np.array([], float),
    "all NaN": np.full(7, np.nan),
    "all NaN float32": np.full(7, np.nan, np.float32),
    "empty float32": np.array([], np.float32),
    "empty int": np.array([], np.int64),
    "all NaN 2-D": np.full((2, 3), np.nan),
    "one value": np.array([np.nan, 2.5, np.nan]),
    "a series": np.random.default_rng(192).normal(3.0, 1.0, 500),
}


def _as_before(arr):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return arr - np.nanmean(arr)


@pytest.mark.parametrize("detrend", [False, True])
@pytest.mark.parametrize("name", list(CASES))
def test_centring_says_nothing_and_returns_what_it_did(name, detrend):
    arr = CASES[name]
    if detrend and (arr.ndim != 1 or np.isfinite(arr).sum() >= 2):
        pytest.skip("the detrended branch fits a line; this case does not reach the mean")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = C.detrend_or_centre(arr, do_detrend=detrend)
    want = _as_before(arr)
    assert got.dtype == want.dtype and got.shape == want.shape
    assert got.tobytes() == want.tobytes()
