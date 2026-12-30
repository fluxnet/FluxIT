"""The fast paths reproduce the loops they replaced.

Bit-identical where the arithmetic is the same (the compiled despiker
loops, the NA-run length); to floating-point rounding where sums are
re-associated by an FFT (the lagged covariance and correlation functions
in ``fluxit.lagsums``), and where a C compiler may fuse a multiply and an
add into one rounding that Python does in two (the repeated-median
filter's level, ``y - beta*(a - k)`` and its edge extrapolation in
``rm_filter``): there the values agree to ``pinned.RTOL`` with the same NaN
pattern, and every decision (which samples are spikes) exactly. The
despike extension is built so that no compiler fuses them (``setup.py``),
and one test holds ``rm_filter`` to its Python version bit for bit. Every
reference is the original Python code, kept in the module next to its
replacement.
"""

from __future__ import annotations

import numpy as np
import pinned
import pytest

from fluxit import lagsums
from fluxit.kernels import (
    EXTENSIONS,
    PURE_PYTHON_ENV,
    built,
    fallback_warning,
    pure_python,
)
from fluxit.steps.flux import random_uncertainty as RU
from fluxit.steps.raw import compensate_timelag as TL
from fluxit.steps.raw import despike_raw_data as DS
from fluxit.steps.raw.qc_tests import _common as C
from fluxit.steps.raw.qc_tests import per_flux as PF
from fluxit.steps.raw.qc_tests._qn_np import qn_raw_np

# ────────────────────────── test signals ──────────────────────────

def _spiky(n: int, seed: int, nan_frac: float = 0.01) -> np.ndarray:
    """Noise with single spikes, runs of 2..6, NaN gaps, NaNs inside runs,
    and a spike at each end — everything the run-length logic branches on."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    x[rng.random(n) < nan_frac] = np.nan
    for _ in range(40):
        i = int(rng.integers(1, n - 8))
        run = int(rng.integers(1, 7))
        x[i:i + run] = rng.choice([-1.0, 1.0]) * rng.uniform(6, 40, run)
        if run >= 3 and rng.random() < 0.4:
            x[i + 1] = np.nan                      # a NaN inside the run
    x[0] = 30.0
    x[-1] = -30.0
    return x


def _ar1(n: int, seed: int, phi: float = 0.95) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x / x.std()


# ────────────────────────── FLUXIT_PURE_PYTHON ──────────────────────────

#: Why an "in use" test skips on an install without a C compiler.
_NOT_BUILT = ("the compiled extensions are not built (installed without a C compiler): "
              "no compiled kernel to be in use")

_WHICH = ("from fluxit.steps.raw import despike_raw_data as DS, "
          "compensate_timelag_vitale as V; "
          "from fluxit.steps.raw.qc_tests import _common as C; "
          "print(DS.DESPIKE_KERNELS, DS._WINDOW_KERNEL, V.TIMELAG_KERNELS, C.QN_KERNEL)")


@pytest.mark.parametrize("value, expect", [
    ("1", "python False python numpy"),
    ("0", "fluxit True fluxit fluxit"),
    ("", "fluxit True fluxit fluxit"),
])
def test_the_switch_picks_the_python_versions_at_import(value, expect):
    """Read once at import, in a fresh interpreter; ``0`` and empty are off."""
    import os
    import subprocess
    import sys
    if "fluxit" in expect and not all(built(m) for m in EXTENSIONS):
        pytest.skip(_NOT_BUILT)
    env = {**os.environ, PURE_PYTHON_ENV: value}
    out = subprocess.run([sys.executable, "-c", _WHICH], env=env, check=True,
                         capture_output=True, text=True)
    assert out.stdout.split()[-4:] == expect.split()
    if value == "1":
        assert f"{PURE_PYTHON_ENV} is set" in out.stderr


def test_the_not_compiled_warning_points_to_the_readme(monkeypatch):
    monkeypatch.delenv(PURE_PYTHON_ENV, raising=False)
    msg = fallback_warning("fluxit.x", "y runs")
    assert msg.startswith("fluxit.x is not compiled; y runs.")
    assert msg.endswith("https://github.com/fluxnet/FluxIT#develop")


# ────────────────────────── despiker loops ──────────────────────────

def test_the_despike_kernels_are_in_use():
    if pure_python():   # FLUXIT_PURE_PYTHON asks for the Python versions
        assert DS.DESPIKE_KERNELS == "python"
        return
    if not built("fluxit.steps.raw._despike_kernels"):
        pytest.skip(_NOT_BUILT)
    assert DS.DESPIKE_KERNELS == "fluxit", (
        "the _despike_kernels extension is not built; "
        "run `uv sync --reinstall-package fluxit`")


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("zlim", [7.0, 2.0])
def test_mauder_pass_matches_python_over_three_passes(seed, zlim):
    x = _spiky(3000, seed)
    spike_c = np.zeros(x.size, dtype=bool)
    spike_py = np.zeros(x.size, dtype=bool)
    cur_c, cur_py = x, x
    for _ in range(3):
        medx = np.nanmedian(cur_py)
        mad = np.nanmedian(np.abs(cur_py - medx))
        out_c, n_c, s_c = DS._mauder_pass(cur_c, medx, mad, zlim, spike_c)
        out_py, n_py, s_py = DS._mauder_pass_py(cur_py, medx, mad, zlim, spike_py)
        assert (n_c, s_c) == (n_py, s_py)
        assert np.array_equal(out_c, out_py, equal_nan=True)
        assert np.array_equal(spike_c, spike_py)
        cur_c, cur_py = out_c, out_py


def test_mauder_pass_with_non_finite_mad_is_a_no_op():
    x = _spiky(500, 1)
    spike = np.zeros(x.size, dtype=bool)
    out, n, s = DS._mauder_pass(x, 0.0, float("nan"), 7.0, spike)
    assert (n, s) == (0, 0) and np.array_equal(out, x, equal_nan=True)
    assert not spike.any()


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("num_spk", [3, 1])
def test_vickers_pass_matches_python_over_three_passes(seed, num_spk):
    x = _spiky(3000, seed)
    spike_c = np.zeros(x.size, dtype=bool)
    spike_py = np.zeros(x.size, dtype=bool)
    cur_c, cur_py = x, x
    adv_lim = 3.5
    for _ in range(3):
        loc_mean, loc_std = DS._local_stats(cur_py, 200, 10, 0)
        out_c, n_c, s_c = DS._vickers_pass(cur_c, loc_mean, loc_std, adv_lim,
                                           num_spk, spike_c)
        out_py, n_py, s_py = DS._vickers_pass_py(cur_py, loc_mean, loc_std, adv_lim,
                                                 num_spk, spike_py)
        assert (n_c, s_c) == (n_py, s_py)
        assert np.array_equal(out_c, out_py, equal_nan=True)
        assert np.array_equal(spike_c, spike_py)
        cur_c, cur_py = out_c, out_py
        adv_lim += 0.1


def test_vickers_pass_first_sample_and_nan_thresholds():
    """The first sample has its own branch; NaN local statistics end a run."""
    x = np.array([50.0, 0.1, 40.0, 40.0, np.nan, 0.2, 0.1, 40.0, 0.0])
    loc_mean = np.zeros(x.size)
    loc_std = np.ones(x.size)
    loc_std[5] = np.nan
    for kern in (DS._vickers_pass, DS._vickers_pass_py):
        spike = np.zeros(x.size, dtype=bool)
        out, n, s = kern(x, loc_mean, loc_std, 3.0, 3, spike)
        assert n == 3 and s == 5, (n, s)
        assert np.isnan(out[0]) and np.isnan(out[2]) and np.isnan(out[3])
        assert np.isnan(out[7]) and out[8] == 0.0


# ────────────────────────── vitale21 kernels ──────────────────────────

def _quantised(n: int, seed: int) -> np.ndarray:
    """A drifting signal on a coarse grid with spikes: many tied values and
    tied slopes, so the selections meet duplicates on every branch."""
    rng = np.random.default_rng(seed)
    x = np.round(400.0 + np.cumsum(0.05 * rng.standard_normal(n)), 1)
    idx = rng.integers(0, n, 12)
    x[idx] += rng.choice([-1.0, 1.0], idx.size) * rng.uniform(2, 20, idx.size)
    return x


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("width", [5, 7, 21])
def test_rm_filter_python_matches_the_kernel(seed, width):
    K = pytest.importorskip("fluxit.steps.raw._despike_kernels")
    for y in (_quantised(400, seed),
              400.0 + np.random.default_rng(seed).standard_normal(400)):
        lc, sc = K.rm_filter(np.ascontiguousarray(y), width)
        lp, sp = DS._rm_filter_py(y, width)
        # Levels and slopes are values, not decisions: the same NaN pattern
        # and the last bits free (a fused multiply-add in the kernel's level).
        assert lc == pinned.approx(lp)
        assert sc == pinned.approx(sp)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("width", [5, 7, 21])
def test_rm_filter_kernel_rounds_like_python_bit_for_bit(seed, width):
    """The level is a multiply feeding an add (``y - beta*(a - k)``, and the
    edge extrapolation ``level[k] + slope[k]*(t - k)``), rounded twice in
    Python. The extension is built so that no compiler fuses them into one
    rounding (``setup.py``), so on every system the kernel returns Python's
    levels and slopes exactly, and the spike decisions taken from them."""
    K = pytest.importorskip("fluxit.steps.raw._despike_kernels")
    for y in (_quantised(400, seed),
              400.0 + np.random.default_rng(seed).standard_normal(400)):
        lc, sc = K.rm_filter(np.ascontiguousarray(y), width)
        lp, sp = DS._rm_filter_py(y, width)
        assert np.array_equal(lc, lp, equal_nan=True)
        assert np.array_equal(sc, sp, equal_nan=True)


def test_rm_filter_python_rejects_the_widths_the_kernel_rejects():
    for y, width in ((np.arange(10.0), 4), (np.arange(10.0), 3), (np.arange(5.0), 7)):
        with pytest.raises(ValueError):
            DS._rm_filter_py(y, width)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("width", [2, 3, 12, 13, 14, 21])
@pytest.mark.parametrize("by", [1, 3])
@pytest.mark.parametrize("omit_na", [True, False])
def test_rolling_qn_python_matches_the_kernel(seed, width, by, omit_na):
    K = pytest.importorskip("fluxit.steps.raw._despike_kernels")
    x = _quantised(500, seed) - 400.0
    x[np.random.default_rng(seed + 10).random(x.size) < 0.03] = np.nan
    x[100:120] = np.nan                     # windows with fewer than 2 values
    rc = K.rolling_qn(np.ascontiguousarray(x), width, by, omit_na)
    rp = DS._rolling_qn_py(x, width, by, omit_na)
    assert np.array_equal(rc, rp, equal_nan=True)


def test_rolling_qn_python_rejects_what_the_kernel_rejects():
    with pytest.raises(ValueError):
        DS._rolling_qn_py(np.arange(10.0), 1, 1, True)
    with pytest.raises(ValueError):
        DS._rolling_qn_py(np.arange(10.0), 5, 0, True)


def test_vitale21_despikes_alike_on_either_kernel(monkeypatch):
    x = _quantised(1200, 4)
    ref = DS.despiking_vitale21(x, 21, 21, seed=7)
    monkeypatch.setattr(DS, "_rm_filter_c", None)
    monkeypatch.setattr(DS, "_rolling_qn_c", None)
    py = DS.despiking_vitale21(x, 21, 21, seed=7)
    # The series, the scale and the filter level are values: to the
    # tolerance, NaN where NaN. Which samples are spikes is a decision: exact.
    for key in ("ts_cleaned", "sigma", "signal"):
        assert ref[key] == pinned.approx(py[key]), key
    assert ref["spike_loc"] == py["spike_loc"]


# ────────────────────────── longest NA run ──────────────────────────

def _longest_run_loop(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


@pytest.mark.parametrize("seed", range(5))
def test_longest_na_run_matches_the_loop(seed):
    rng = np.random.default_rng(seed)
    mask = rng.random(5000) < 0.3
    assert C.longest_na_run(mask) == _longest_run_loop(mask)
    assert C.longest_na_run(np.zeros(10, dtype=bool)) == 0
    assert C.longest_na_run(np.ones(10, dtype=bool)) == 10
    assert C.longest_na_run(np.array([], dtype=bool)) == 0
    assert C.longest_na_run(np.array([True, False, True, True])) == 2


# ────────────────────────── lagged sums by FFT ──────────────────────────

def _pair(seed: int, n: int = 36000):
    """w-like and scalar-like series with a real lag, big offsets, NaN gaps
    and long NaN runs — the pairwise-complete bookkeeping under stress."""
    rng = np.random.default_rng(seed)
    w = _ar1(n, seed)
    s = 400.0 + 0.1 * np.roll(w, 37) + 0.05 * rng.standard_normal(n)   # lag 37
    w = 0.3 * w + 290.0 * (seed % 2)                                   # T_SONIC-like offset on odd seeds
    w[rng.random(n) < 0.03] = np.nan
    s[rng.random(n) < 0.03] = np.nan
    s[1000:1300] = np.nan
    return w, s


@pytest.mark.parametrize("seed", range(4))
def test_ccf_pearson_matches_the_direct_loop(seed):
    w, s = _pair(seed)
    new = PF._ccf_pearson(w, s, 60)
    ref = PF._ccf_pearson_direct(w, s, 60)
    assert np.array_equal(np.isnan(new), np.isnan(ref))
    np.testing.assert_allclose(new, ref, rtol=1e-8, atol=1e-10)


def test_ccf_pearson_nan_pattern_when_too_few_pairs():
    x = np.full(50, np.nan)
    x[:3] = [1.0, 2.0, 4.0]
    y = np.full(50, np.nan)
    y[:3] = [1.0, 3.0, 2.0]
    new = PF._ccf_pearson(x, y, 5)
    ref = PF._ccf_pearson_direct(x, y, 5)
    assert np.array_equal(np.isnan(new), np.isnan(ref))
    np.testing.assert_allclose(new, ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_lagged_cov_pairwise_matches_the_scalar_loop(seed):
    """The scalar loop forms mean(x·y) − mean(x)·mean(y) on the raw values,
    so with a 290 K offset it loses ~8 digits to cancellation; the FFT path
    centres first and does not. Compare against the loop on centred data
    (same covariance, full precision), and against the raw loop at the
    precision the raw loop actually has."""
    w, s = _pair(seed)
    lag_min, lag_max = -80, 80
    new = RU._lagged_cov_all(w, s, lag_min, lag_max)
    wc, sc = w - np.nanmean(w), s - np.nanmean(s)
    ref = np.array([RU._lagged_cov(wc, sc, k) for k in range(lag_min, lag_max + 1)])
    assert np.array_equal(np.isnan(new), np.isnan(ref))
    scale = np.nanmax(np.abs(ref))
    np.testing.assert_allclose(new, ref, rtol=1e-8, atol=1e-10 * scale)
    raw = np.array([RU._lagged_cov(w, s, k) for k in range(lag_min, lag_max + 1)])
    np.testing.assert_allclose(new, raw, rtol=1e-6, atol=1e-8 * scale)


def test_lagged_cov_beyond_the_series_length_is_nan():
    x = np.arange(10.0)
    assert np.isnan(RU._lagged_cov_all(x, x, 10, 12)).all()
    assert np.isnan(RU._lagged_cov(x, x, 10))


@pytest.mark.parametrize("seed", range(4))
def test_cross_covariance_matches_the_direct_loop_and_its_argmax(seed):
    w, s = _pair(seed)
    lag_min, lag_max = -40, 300
    new = TL._cross_covariance(w, s, lag_min, lag_max)
    ref = TL._cross_covariance_direct(w, s, lag_min, lag_max)
    assert np.array_equal(np.isnan(new), np.isnan(ref))
    scale = np.nanmax(np.abs(ref))
    np.testing.assert_allclose(new, ref, rtol=1e-8, atol=1e-10 * scale)
    assert np.nanargmax(np.abs(new)) == np.nanargmax(np.abs(ref))
    assert lag_min + int(np.nanargmax(np.abs(new))) == 37


def test_finkelstein_sims_and_its_agree_with_the_loop_formulation():
    """End to end through the public helpers: the vectorised ITS and F&S
    equal a straight re-implementation of the original loops on the same
    per-lag covariances."""
    import math
    w, s = _pair(5, n=12000)
    dt, hz, lag_max = 0.05, 20.0, 200
    its = RU._integral_turbulence_scale(w, s, lag_max, dt, "cross_e")
    c0 = RU._lagged_cov(w, s, 0)
    ref = 0.0
    for lag in range(lag_max + 1):
        c = RU._lagged_cov(w, s, lag)
        if not math.isfinite(c):
            break
        rho = c / c0
        if rho < 1.0 / math.e:
            break
        ref += dt * abs(rho)
    assert its == pytest.approx(ref, rel=1e-8)

    fs = RU._finkelstein_sims(w, s, its, hz)
    L = round(its * hz)
    var = (RU._lagged_cov(w, w, 0) * RU._lagged_cov(s, s, 0)
           + RU._lagged_cov(w, s, 0) ** 2)
    err = 0
    for lag in range(1, L + 1):
        g = (RU._lagged_cov(w, w, lag), RU._lagged_cov(s, s, lag),
             RU._lagged_cov(w, s, lag), RU._lagged_cov(w, s, -lag))
        if all(math.isfinite(v) for v in g):
            var += 2.0 * (g[0] * g[1] + g[2] * g[3])
        else:
            err += 1
    ref_fs = math.sqrt(abs(var / (len(w) - err)))
    assert fs == pytest.approx(ref_fs, rel=1e-8)


def test_lagged_pair_sums_counts_are_exact_integers():
    w, s = _pair(2, n=5000)
    sums = lagsums.lagged_pair_sums(w, s, -20, 20)
    fx, fy = np.isfinite(w), np.isfinite(s)
    for k in (-20, -1, 0, 1, 20):
        if k >= 0:
            expect = int(np.sum(fx[:len(w) - k] & fy[k:]))
        else:
            expect = int(np.sum(fx[-k:] & fy[:len(w) + k]))
        assert sums["n"][k + 20] == expect


# ────────────────────────── vickers97 window statistics ──────────────────────────

def test_the_window_kernel_is_in_use_on_this_platform():
    if pure_python():   # FLUXIT_PURE_PYTHON asks for the numpy loop
        assert not DS._WINDOW_KERNEL
        return
    if not built("fluxit.steps.raw._despike_kernels"):
        pytest.skip(_NOT_BUILT)
    assert DS._WINDOW_KERNEL, "numpy's summation differs from the compiled kernel here"


@pytest.mark.parametrize("n, window_len, step", [
    (36000, 6000, 100),     # 20 Hz half-hour, defaults
    (18000, 3000, 100),     # 10 Hz half-hour
    (7200, 1200, 100),
    (5000, 500, 20),
    (2000, 300, 7),         # odd step
    (1000, 1500, 100),      # window longer than the record
    (129, 8, 3),
])
@pytest.mark.parametrize("ddof", [0, 1])
def test_local_stats_kernel_is_bit_identical_to_the_numpy_loop(n, window_len, step, ddof):
    rng = np.random.default_rng(n + step + ddof)
    x = 400.0 + 0.1 * rng.standard_normal(n)          # CO2-like offset
    x[rng.random(n) < 0.02] = np.nan
    a = max(1, min(window_len, n) // 3)
    x[a: a + min(window_len, n) + step] = np.nan       # some all-NaN windows
    m_k, s_k = DS._local_stats(x, window_len, step, ddof)
    m_l, s_l = DS._local_stats_loop(x, window_len, step, ddof)
    assert np.array_equal(m_k, m_l, equal_nan=True)
    assert np.array_equal(s_k, s_l, equal_nan=True)


def test_kernels_accept_read_only_arrays():
    """Store frames can hand out read-only buffers (pyarrow zero-copy)."""
    from fluxit.steps.raw.qc_tests import _common as QC
    x = 400.0 + 0.1 * np.random.default_rng(5).standard_normal(3000)
    x.setflags(write=False)
    DS._local_stats(x, 600, 100, 0)
    assert np.isfinite(QC.qn_rb(x))
    loc_m = np.zeros(x.size)
    loc_m.setflags(write=False)
    loc_s = np.ones(x.size)
    loc_s.setflags(write=False)
    DS._vickers_pass(x, loc_m, loc_s, 3.5, 3, np.zeros(x.size, dtype=bool))


# ────────────────────────── Qn in NumPy ──────────────────────────
#
# ``_qn_np.qn_raw_np`` is the Qn kernel without a compiler. The task's bar is a
# relative difference of at most 1e-6 to the compiled ``qn_raw``; its counts
# are exact, so in practice the two return the same double.

_QN_KINDS = ["white", "ties", "five_values", "heavy_tails", "constant", "co2",
             "random_walk", "overflow"]


def _qn_input(kind: str, n: int, seed: int) -> np.ndarray:
    """White noise, ties, heavy tails, a constant, and series like real ones:
    a CO2 mixing ratio on its 400 offset quantised to 0.001, a drifting wind,
    and values whose differences overflow to inf."""
    rng = np.random.default_rng(seed)
    if kind == "white":
        return rng.standard_normal(n)
    if kind == "ties":
        return np.round(rng.standard_normal(n), 1)
    if kind == "five_values":
        return rng.integers(0, 5, n).astype(float)
    if kind == "heavy_tails":
        return rng.standard_cauchy(n)
    if kind == "constant":
        return np.full(n, 2.5)
    if kind == "co2":
        return 400.0 + np.round(rng.standard_normal(n) * 50.0) / 1000.0
    if kind == "random_walk":
        return 3.0 + 0.01 * np.cumsum(rng.standard_normal(n))
    if kind == "overflow":
        x = 1e307 * rng.standard_normal(n)
        x[: n // 3] = 1.7e308
        x[n // 3: 2 * n // 3] = -1.7e308
        return x
    raise ValueError(kind)


def _rel(ref: float, got: float) -> float:
    return 0.0 if ref == got else abs(got - ref) / abs(ref)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 12, 13, 300, 301, 4999, 36000,
                               46340, 46341, 72000, 200000])
def test_qn_numpy_matches_the_compiled_kernel(n):
    K = pytest.importorskip("fluxit.steps.raw.qc_tests._qn")
    for i, kind in enumerate(_QN_KINDS):
        x = _qn_input(kind, n, 10 * n + i)
        ref = K.qn_raw(np.ascontiguousarray(x))
        assert _rel(ref, qn_raw_np(x)) <= 1e-6, kind


@pytest.mark.parametrize("kind", _QN_KINDS)
@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7, 12, 13, 50, 101, 299, 300, 2001])
def test_qn_numpy_is_the_kth_of_all_pairwise_differences(kind, n):
    """Against the full list of differences: n <= 300 is listed outright, as
    the kernel itself lists it; 2001 takes the kernel through its rounds."""
    x = _qn_input(kind, n, n)
    y = np.sort(x)
    i, j = np.tril_indices(n, -1)
    with np.errstate(over="ignore"):
        d = y[i] - y[j]
    h = n // 2 + 1
    k = h * (h - 1) // 2
    assert qn_raw_np(x) == np.partition(d, k - 1)[k - 1]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_qn_numpy_is_nan_on_input_holding_nan_or_inf(bad):
    """The compiled kernel's result on such input depends on where the values
    sit (NaN, +inf, an unrelated finite value, or a RuntimeError); FluxIT
    passes only finite samples, and the NumPy kernel says NaN."""
    x = np.random.default_rng(3).standard_normal(1000)
    x[[5, 500]] = bad
    assert np.isnan(qn_raw_np(x))
    assert np.isnan(qn_raw_np(np.array([1.0, bad])))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("n", [2, 7, 1000])
def test_qn_numpy_and_the_compiled_kernel_agree_where_nothing_is_finite(bad, n):
    K = pytest.importorskip("fluxit.steps.raw.qc_tests._qn")
    x = np.full(n, bad)
    assert np.isnan(K.qn_raw(x))
    assert np.isnan(qn_raw_np(x))


def test_qn_numpy_refuses_what_the_compiled_kernel_refuses():
    for n in (0, 1):
        with pytest.raises(ValueError, match="at least 2 samples"):
            qn_raw_np(np.zeros(n))
    with pytest.raises(ValueError):
        qn_raw_np(np.zeros((3, 3)))


def test_qn_numpy_is_deterministic_and_leaves_its_input_alone():
    """A fixed seed; the bracket's sample size changes the speed only; a
    read-only array (a pyarrow zero-copy buffer) is fine."""
    x = _qn_input("co2", 46341, 1)
    x.setflags(write=False)
    before = x.copy()
    first = qn_raw_np(x)
    assert qn_raw_np(x) == first == qn_raw_np(x, 64) == qn_raw_np(x, 100_000)
    assert np.array_equal(x, before)
