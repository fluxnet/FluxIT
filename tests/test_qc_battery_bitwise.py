"""fluxit-191: the QC battery made cheaper, every number unchanged to the bit.

Three changes, each pinned against what it replaced:

* the exact Qn kernel ``_qn.qn_raw`` now selects the k-th pairwise difference
  by sampled brackets; ``_qn.qn_raw_cr`` is the Croux–Rousseeuw kernel it
  replaced, kept compiled in ``_qn.pyx`` (a Cython kernel cannot live in a test
  file) as the reference;
* the LSR test prepares each column's lagged-sum series once a slot
  (``lagsums.LagSeries``); the lagged sums and ``_pair_lsr`` as they were are
  copied below, verbatim, as the reference;
* the driver lends the battery a frame whose ``attrs`` a deep copy shares.

Equality is ``==`` on the bytes, not ``isclose``: on random data and on real
windows of station long (BE-Dor, the bench's ``icos-ascii`` set; those tests
skip where the bench is absent).
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
import testdata
from scipy.fft import irfft, next_fast_len, rfft

from fluxit import lagsums
from fluxit.kernels import built, pure_python
from fluxit.steps.raw import despike_raw_data as DS
from fluxit.steps.raw import run_qc_tests as RQ
from fluxit.steps.raw.qc_tests import _common as C
from fluxit.steps.raw.qc_tests import per_flux as PF
from fluxit.steps.raw.qc_tests import per_variable as PV
from fluxit.steps.raw.qc_tests._qn_np import qn_raw_np

_qn = pytest.importorskip("fluxit.steps.raw.qc_tests._qn",
                          reason="the _qn extension is not built")

_BENCH = testdata.bench()
_LONG = _BENCH / "icos-ascii" / "data"
_LONG_COLS = ["U", "V", "W", "T_SONIC", "CO2", "H2O"]


def _same(a, b) -> bool:
    """Equal to the bit: same shape, same bytes (NaN payloads and signed
    zeros included)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and a.tobytes() == b.tobytes()


# ─────────────── the lagged sums and _pair_lsr before fluxit-191 ───────────────

def _old_xcorr_many(pairs, lags, nfft):
    cache: dict[int, np.ndarray] = {}

    def spectrum(a):
        key = id(a)
        if key not in cache:
            cache[key] = rfft(a, nfft)
        return cache[key]

    idx = np.mod(lags, nfft)
    out = []
    for a, b in pairs:
        c = irfft(np.conj(spectrum(a)) * spectrum(b), nfft)
        out.append(c[idx])
    return out


def _old_lagged_pair_sums(x, y, lag_min, lag_max):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    if y.size != n:
        raise ValueError("lagged_pair_sums: x and y must have the same length")
    lags = np.arange(int(lag_min), int(lag_max) + 1)
    fx = np.isfinite(x)
    fy = np.isfinite(y)
    mx = float(np.mean(x[fx])) if fx.any() else 0.0
    my = float(np.mean(y[fy])) if fy.any() else 0.0
    x0 = np.where(fx, x - mx, 0.0)
    y0 = np.where(fy, y - my, 0.0)
    fxd = fx.astype(float)
    fyd = fy.astype(float)
    reach = int(max(abs(lags.min()), abs(lags.max()))) if lags.size else 0
    nfft = next_fast_len(n + reach)

    cnt, sx, sy, sxx, syy, sxy = _old_xcorr_many(
        [(fxd, fyd), (x0, fyd), (fxd, y0), (x0 * x0, fyd), (fxd, y0 * y0), (x0, y0)],
        lags, nfft)
    cnt = np.rint(cnt)
    cnt[cnt < 0] = 0.0
    return {"lags": lags, "n": cnt, "sx": sx, "sy": sy, "sxx": sxx, "syy": syy,
            "sxy": sxy, "mx": mx, "my": my}


def _old_lagged_pearson(x, y, lag_min, lag_max):
    s = _old_lagged_pair_sums(x, y, lag_min, lag_max)
    n = s["n"]
    with np.errstate(invalid="ignore", divide="ignore"):
        cxy = s["sxy"] - s["sx"] * s["sy"] / n
        cxx = s["sxx"] - s["sx"] * s["sx"] / n
        cyy = s["syy"] - s["sy"] * s["sy"] / n
        denom = np.sqrt(cxx * cyy)
        r = cxy / denom
    bad = (n < 2) | ~(denom > 0)
    r[bad] = np.nan
    return r


def _old_ccf_pearson(x, y, max_lag):
    return _old_lagged_pearson(np.asarray(x, dtype=float), np.asarray(y, dtype=float),
                               -int(max_lag), int(max_lag))


def _old_pair_lsr(w_col, s_col, d, N, max_lag):
    w = C.as_float_array(d[w_col])
    s = C.as_float_array(d[s_col])
    ind_w = np.where(np.diff(w) == 0)[0] + 1
    ind_s = np.where(np.diff(s) == 0)[0] + 1
    d0 = max(len(ind_w), len(ind_s))
    if d0 >= 0.9 * N:
        return -1.0
    if d0 == 0:
        return 1.0
    cor_ori = _old_ccf_pearson(w, s, max_lag)
    w_r = w.copy(); w_r[ind_w] = np.nan
    s_r = s.copy(); s_r[ind_s] = np.nan
    cor_sub = _old_ccf_pearson(w_r, s_r, max_lag)
    return PF._r2_origin(cor_ori, cor_sub)


# ──────────────────────────────── data ────────────────────────────────

def _random_series(rng, kind: str, n: int) -> np.ndarray:
    if kind == "normal":
        return rng.standard_normal(n)
    if kind == "ties":
        return np.round(rng.standard_normal(n), 1)
    if kind == "quantized":
        return np.round(rng.standard_normal(n) * 3, 2)
    if kind == "five_values":
        return rng.integers(0, 5, n).astype(float)
    if kind == "heavy_tails":
        return rng.standard_cauchy(n)
    if kind == "constant":
        return np.full(n, 2.5)
    if kind == "quantized_diffs":
        return np.diff(np.round(np.cumsum(rng.standard_normal(n + 1)) * 0.3, 2))
    if kind == "two_clusters":
        return np.concatenate([rng.standard_normal(n // 2),
                               1e6 + rng.standard_normal(n - n // 2)])
    raise ValueError(kind)


_KINDS = ["normal", "ties", "quantized", "five_values", "heavy_tails", "constant",
          "quantized_diffs", "two_clusters"]


def _long_windows(k: int = 3) -> list[pd.DataFrame]:
    """`k` half-hours of station long's raw 20 Hz data, spread over the record."""
    if not _LONG.is_dir():
        pytest.skip(testdata.skip_reason(_LONG))
    files = sorted(_LONG.glob("BE-Dor_EC_*.csv"))
    if len(files) < k:
        pytest.skip(f"fewer than {k} files in {_LONG}")
    picks = [files[int(i)] for i in np.linspace(0, len(files) - 1, k + 2)[1:-1]]
    return [pd.read_csv(p, usecols=_LONG_COLS, dtype=float) for p in picks]


def _hf_hd_inputs(x: np.ndarray) -> list[np.ndarray]:
    """What hf and hd hand the Qn kernel: centred fluctuations, and the
    differences after repeats are removed, both finite only."""
    flucts = C.detrend_or_centre(x, do_detrend=False)
    diffs = np.diff(C.replace_repeats(x, tol=1e-3))
    return [flucts[np.isfinite(flucts)], diffs[np.isfinite(diffs)],
            np.diff(x)[np.isfinite(np.diff(x))]]


# ───────────────────────────────── Qn ─────────────────────────────────

@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("n", [2, 3, 4, 5, 13, 101, 420, 4999, 36000, 36001])
def test_qn_equals_the_croux_rousseeuw_kernel_on_random_data(kind, n):
    rng = np.random.default_rng(n * 31 + _KINDS.index(kind))
    x = _random_series(rng, kind, n)
    assert _same(_qn.qn_raw(x), _qn.qn_raw_cr(x))
    # the bracket's sample size changes the speed only
    assert _same(_qn.qn_raw(x, 64), _qn.qn_raw_cr(x))


def test_qn_equals_the_croux_rousseeuw_kernel_beyond_the_32_bit_boundary():
    rng = np.random.default_rng(7)
    for n in (46341, 72000):
        x = rng.standard_normal(n)
        assert _same(_qn.qn_raw(x), _qn.qn_raw_cr(x))


def test_qn_is_the_kernel_qn_rb_uses():
    if pure_python():   # FLUXIT_PURE_PYTHON asks for the NumPy kernel
        assert C._qn_raw is qn_raw_np
        return
    if not built("fluxit.steps.raw.qc_tests._qn"):
        pytest.skip("the _qn extension is not built (installed without a C compiler): "
                    "no compiled kernel to be in use")
    assert C._qn_raw is _qn.qn_raw


def test_qn_equals_the_croux_rousseeuw_kernel_on_long():
    for frame in _long_windows():
        for col in _LONG_COLS:
            for arr in _hf_hd_inputs(frame[col].to_numpy(dtype=float)):
                arr = np.ascontiguousarray(arr)
                assert arr.size > 1000, col
                assert _same(_qn.qn_raw(arr), _qn.qn_raw_cr(arr)), col


# ──────────── the kernels without a compiler, on the test stations ────────────
#
# fluxit-281: with FLUXIT_PURE_PYTHON (or no C compiler) Qn runs on
# ``_qn_np.qn_raw_np`` and the despikers on their Python loops. The tests that
# use Qn must flag exactly what the compiled run flags. Both runs are made in
# one process by swapping the kernels, so this holds whichever way the suite
# runs.

_STATIONS = {"BE-Dor": ("icos-ascii", "BE-Dor_EC_*.csv"),
             "DK-Sor": ("icos-dk-sor", "DK-Sor_EC_*.csv")}
# The files' gases are in µmol/mol and mmol/mol; the battery reads SI.
_STATION_COLS = {"U": ("U@A", 1.0), "V": ("V@A", 1.0), "W": ("W@A", 1.0),
                 "T_SONIC": ("T_SONIC@A", 1.0),
                 "CO2": ("CO2_MIXING_RATIO@B", 1e-6),
                 "H2O": ("H2O_MIXING_RATIO@B", 1e-3)}


def _station_frames(station: str, k: int = 3) -> list[pd.DataFrame]:
    """`k` half-hours of a bench station's raw data, spread over its record,
    with the battery's column names and SI units."""
    sub, pattern = _STATIONS[station]
    folder = _BENCH / sub / "data"
    if not folder.is_dir():
        pytest.skip(testdata.skip_reason(folder))
    files = sorted(folder.glob(pattern))
    if len(files) < k:
        pytest.skip(f"fewer than {k} files in {folder}")
    picks = [files[int(i)] for i in np.linspace(0, len(files) - 1, k + 2)[1:-1]]
    frames = []
    for p in picks:
        raw = pd.read_csv(p, usecols=list(_STATION_COLS), dtype=float)
        frames.append(pd.DataFrame({name: raw[col] * f
                                    for col, (name, f) in _STATION_COLS.items()}))
    return frames


def _hf_hd(frame: pd.DataFrame) -> dict:
    from types import SimpleNamespace
    res = SimpleNamespace(raw={})
    PV.hf({}, {}, frame, res)
    PV.hd({}, {}, frame, res)
    return res.raw


@pytest.mark.parametrize("station", sorted(_STATIONS))
def test_hf_hd_on_the_numpy_qn_equal_the_compiled_run(station, monkeypatch):
    frames = _station_frames(station)
    monkeypatch.setattr(C, "_qn_raw", _qn.qn_raw)
    ref = [_hf_hd(f) for f in frames]
    monkeypatch.setattr(C, "_qn_raw", qn_raw_np)
    got = [_hf_hd(f) for f in frames]
    for r, g in zip(ref, got, strict=True):
        assert len(r) == 4 * len(_STATION_COLS)      # every column ran
        assert any(v > 0 for v in r.values())        # and something was counted
        assert r.keys() == g.keys()
        for key in r:
            assert _same(r[key], g[key]), key


@pytest.mark.parametrize("station", sorted(_STATIONS))
def test_vitale21_without_a_compiler_equals_the_compiled_run(station, monkeypatch):
    """The despiker that uses Qn: ``qn_rb`` for its lower bound and the
    rolling Qn for its local scale, with the robust filter. 3000 samples per
    column (the Python filter is slow)."""
    K = pytest.importorskip("fluxit.steps.raw._despike_kernels")
    frame = _station_frames(station, k=1)[0].iloc[15000:18000]

    def run() -> dict:
        return {col: DS.despiking_vitale21(frame[col].to_numpy(), 21, 21, seed=7,
                                           floor=C.qn_floor_for(col))
                for col in frame.columns}

    monkeypatch.setattr(C, "_qn_raw", _qn.qn_raw)
    monkeypatch.setattr(DS, "_rm_filter_c", K.rm_filter)
    monkeypatch.setattr(DS, "_rolling_qn_c", K.rolling_qn)
    ref = run()
    monkeypatch.setattr(C, "_qn_raw", qn_raw_np)
    monkeypatch.setattr(DS, "_rm_filter_c", None)
    monkeypatch.setattr(DS, "_rolling_qn_c", None)
    got = run()
    for col in frame.columns:
        for key in ("ts_cleaned", "sigma", "signal"):
            assert _same(ref[col][key], got[col][key]), (col, key)
        assert ref[col]["spike_loc"] == got[col]["spike_loc"], col


# ──────────────────────────── lagged sums ────────────────────────────

def _with_gaps_and_repeats(rng, x: np.ndarray) -> np.ndarray:
    x = x.copy()
    x[rng.choice(x.size, x.size // 50, replace=False)] = np.nan
    rep = rng.choice(np.arange(1, x.size), x.size // 20, replace=False)
    x[rep] = x[rep - 1]
    return x


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("lags", [(-25, 25), (-60, 20), (0, 0), (5, 3)])
def test_lagged_sums_equal_the_old_ones_on_random_data(seed, lags):
    rng = np.random.default_rng(seed)
    n = 18000 + seed
    x = _with_gaps_and_repeats(rng, rng.standard_normal(n))
    y = _with_gaps_and_repeats(rng, 0.3 * x + rng.standard_normal(n))
    new = lagsums.lagged_pair_sums(x, y, *lags)
    old = _old_lagged_pair_sums(x, y, *lags)
    assert set(new) == set(old)
    for key in old:
        assert _same(new[key], old[key]), key
    assert _same(lagsums.lagged_pearson(x, y, *lags), _old_lagged_pearson(x, y, *lags))


def test_a_prepared_series_paired_many_times_gives_the_old_sums():
    rng = np.random.default_rng(5)
    n = 12000
    w = _with_gaps_and_repeats(rng, rng.standard_normal(n))
    nfft = lagsums.lag_nfft(n, -25, 25)
    sw = lagsums.LagSeries(w, nfft)
    for k in range(4):
        s = _with_gaps_and_repeats(rng, rng.standard_normal(n) + k * w)
        new = lagsums.pair_sums(sw, lagsums.LagSeries(s, nfft), -25, 25)
        old = _old_lagged_pair_sums(w, s, -25, 25)
        for key in old:
            assert _same(new[key], old[key]), (k, key)


def test_a_prepared_series_refuses_other_lags():
    x = np.zeros(100)
    sx = lagsums.LagSeries(x, lagsums.lag_nfft(100, -5, 5))
    with pytest.raises(ValueError):
        lagsums.pair_sums(sx, sx, -40, 40)


def _lsr_frame(rng, n: int) -> pd.DataFrame:
    w = _with_gaps_and_repeats(rng, rng.standard_normal(n))
    cols = {"W@A": w}
    for i, name in enumerate(["T_SONIC@A", "CO2_MIXING_RATIO@B", "U@A", "V@A"]):
        s = np.round(rng.standard_normal(n) + 0.2 * i * np.nan_to_num(w), 2)
        cols[name] = _with_gaps_and_repeats(rng, s)
    cols["H2O_MIXING_RATIO@B"] = rng.standard_normal(n)        # no repeats at all
    return pd.DataFrame(cols)


def _all_pairs(d: pd.DataFrame) -> list[tuple[str, str]]:
    return [("W@A", c) for c in d.columns if c != "W@A"]


def test_pair_lsr_equals_the_old_one_on_random_data():
    rng = np.random.default_rng(11)
    d = _lsr_frame(rng, 9000)
    N = len(d)
    cols = PF._LsrColumns(d, lagsums.lag_nfft(N, -25, 25))
    for w_col, s_col in _all_pairs(d):
        old = _old_pair_lsr(w_col, s_col, d, N, 25)
        assert _same(PF._pair_lsr(w_col, s_col, d, N, 25, cols), old), s_col
        assert _same(PF._pair_lsr(w_col, s_col, d, N, 25), old), s_col


def test_lagged_sums_and_pair_lsr_equal_the_old_ones_on_long():
    for frame in _long_windows():
        d = frame.rename(columns={c: f"{c}@A" for c in frame.columns})
        N = len(d)
        cols = PF._LsrColumns(d, lagsums.lag_nfft(N, -25, 25))
        w = d["W@A"].to_numpy(dtype=float)
        for c in d.columns:
            if c == "W@A":
                continue
            s = d[c].to_numpy(dtype=float)
            new = lagsums.lagged_pair_sums(w, s, -25, 25)
            old = _old_lagged_pair_sums(w, s, -25, 25)
            for key in old:
                assert _same(new[key], old[key]), (c, key)
            assert _same(PF._pair_lsr("W@A", c, d, N, 25, cols),
                         _old_pair_lsr("W@A", c, d, N, 25)), c


# ─────────────────────────────── attrs ───────────────────────────────

def _attrs_frame() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    d = pd.DataFrame({"W@A": rng.standard_normal(200), "T_SONIC@A": rng.standard_normal(200)})
    d.attrs["_sonic_cols"] = {"W": "W@A", "T_SONIC": "T_SONIC@A"}
    d.attrs["_stat_cols"] = ["W@A", "T_SONIC@A"]
    d.attrs["sa_handle"] = "A"
    d.attrs["_biomet_slot"] = {"TA": {"value": 290.0, "unit": "K"}}
    return d


def test_shared_attrs_read_the_same_and_are_not_copied():
    d = _attrs_frame()
    before = {k: d.attrs[k] for k in d.attrs}
    snapshot = copy.deepcopy(dict(d.attrs))
    swapped = RQ._share_attrs(d)
    assert dict(d.attrs) == snapshot               # every test reads what it read
    col = d["W@A"]                                 # pandas copies attrs into the column
    assert col.attrs["_sonic_cols"] is d.attrs["_sonic_cols"]
    assert col.attrs["_stat_cols"] is d.attrs["_stat_cols"]
    RQ._restore_attrs(d, swapped)
    assert all(d.attrs[k] is before[k] for k in before)   # the frame's own objects
    assert type(d.attrs["_sonic_cols"]) is dict


def test_the_driver_gives_the_frame_its_own_attrs_back():
    d = _attrs_frame()
    before = {k: d.attrs[k] for k in d.attrs}
    attrs_dict = d.attrs

    class _Res:
        def __init__(self):
            self.raw: dict = {}
    res = _Res()
    cfg = {"raw.run_qc_tests.tests": "hf,hd,kid", "raw.run_qc_tests.failure_policy": "fail"}
    RQ.run_qc_tests_driver(cfg, {}, d, res, phase="post_timelag")
    assert d.attrs is attrs_dict
    assert all(d.attrs[k] is before[k] for k in before)
    assert any(k.startswith("qc.hf5.") for k in res.raw)
