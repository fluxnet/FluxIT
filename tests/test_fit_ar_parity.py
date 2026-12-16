"""The compiled AR fit behind the Vitale timelag reproduces the Python one.

Not bit-identical (the Python version's inner products go through BLAS),
so: same selected order, coefficients to rounding, and the same detected
lag and winning combination end to end.
"""

from __future__ import annotations

import numpy as np
import pytest

from fluxit.kernels import built, pure_python
from fluxit.steps.raw import compensate_timelag_vitale as V


def _ar_series(coefs, n, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.zeros(n)
    for i in range(n):
        acc = e[i]
        for j, c in enumerate(coefs):
            if i - j - 1 >= 0:
                acc += c * x[i - j - 1]
        x[i] = acc
    return scale * x


def test_the_timelag_kernel_is_in_use():
    if pure_python():   # FLUXIT_PURE_PYTHON asks for the Python version
        assert V.TIMELAG_KERNELS == "python"
        return
    if not built("fluxit.steps.raw._timelag_kernels"):
        pytest.skip("the _timelag_kernels extension is not built (installed without a C "
                    "compiler): no compiled kernel to be in use")
    assert V.TIMELAG_KERNELS == "fluxit", (
        "the _timelag_kernels extension is not built; "
        "run `uv sync --reinstall-package fluxit`")


@pytest.mark.parametrize("coefs", [
    [0.95], [0.5, 0.3], [0.4, -0.2, 0.1, 0.05, 0.02], [0.99],
])
@pytest.mark.parametrize("n", [1000, 20000])
def test_fit_ar_matches_python_order_and_coefficients(coefs, n):
    x = _ar_series(coefs, n, seed=n + len(coefs))
    new = V._fit_ar(x)
    ref = V._fit_ar_py(x)
    assert new.size == ref.size, (new.size, ref.size)
    np.testing.assert_allclose(new, ref, rtol=1e-7, atol=1e-10)


def test_fit_ar_with_nans_and_offset():
    x = 400.0 + 0.1 * _ar_series([0.9], 12000, seed=3)
    x[np.random.default_rng(4).random(x.size) < 0.05] = np.nan
    new, ref = V._fit_ar(x), V._fit_ar_py(x)
    assert new.size == ref.size
    np.testing.assert_allclose(new, ref, rtol=1e-7, atol=1e-10)


def test_fit_ar_degenerate_inputs_match():
    assert V._fit_ar(np.arange(5.0)).size == 0 == V._fit_ar_py(np.arange(5.0)).size
    const = np.full(500, 2.5)
    assert V._fit_ar(const).size == 0 == V._fit_ar_py(const).size
    white = np.random.default_rng(9).standard_normal(5000)
    assert V._fit_ar(white).size == V._fit_ar_py(white).size


def test_autocov_biased_matches_the_dot_products():
    x = _ar_series([0.8], 5000, seed=11)
    x = x - x.mean()
    r_fft = V._autocov_biased(x, 50)
    r_dot = np.array([np.dot(x, x) / x.size]
                     + [np.dot(x[:-k], x[k:]) / x.size for k in range(1, 51)])
    np.testing.assert_allclose(r_fft, r_dot, rtol=1e-10, atol=1e-13)


def test_vitale_detect_lag_end_to_end_same_lag_and_combination(monkeypatch):
    n, fs = 24000, 20.0
    rng = np.random.default_rng(21)
    w = _ar_series([0.9], n, seed=1)
    t = 290.0 + 0.1 * _ar_series([0.92], n, seed=2)
    s = 400.0 + 0.1 * np.roll(w, 37) + 0.05 * rng.standard_normal(n)
    new = V._vitale_detect_lag(s, w, t, fs=fs, max_lag_s=5.0, n_boot=0)
    monkeypatch.setattr(V, "_fit_ar", V._fit_ar_py)
    ref = V._vitale_detect_lag(s, w, t, fs=fs, max_lag_s=5.0, n_boot=0)
    assert new["lag_samples"] == ref["lag_samples"] == 37
    assert new["combination"] == ref["combination"]
    assert new["correlation"] == pytest.approx(ref["correlation"], rel=1e-7)
