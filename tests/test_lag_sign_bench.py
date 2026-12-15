"""Is the time-lag sign right, end to end? (fluxit-232)

Four half-hours of the bench's csi-week (3 May 2023, 10:00-12:00 logger
time), onboarded and reduced twice: as logged, and with the CO2 column
delayed against w by five samples -- each row's co2 is the one logged five
rows earlier, so the gas arrives 0.5 s LATER at 10 Hz. In fluxit's sign
(positive: the gas comes after w) every reading of CO2 moves by +0.5 s and
H2O's and CH4's, logged as they were, do not move:

(a) the lag the reduction found (``timelag_firstlook_`` / ``timelag_actual_``);
(b) the peak of the stored cross-correlation ``CCF_<gas>_W@A``, as stored;
(c) what the view returns: ``found_lags`` and the curves' peaks in the
    order the columns are asked in (positive where the first named comes
    late, so the peaks move by -0.5 s with w named first);
(d) the run's compensation: it shifts the delayed series the other way by
    the same five samples more, to the very series it makes of the
    undelayed one, and the covariance after it is the window's maximum.

csi-week's gases lead w as logged (CO2 -0.1 s here): this test is what
says that lead is in the data, not in fluxit's convention. Skipped where
the bench is absent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_found_lags_bench import _CSI, _csi_keys, _reduced

from fluxit.lagsums import lagged_cov_centred
from fluxit.slot_trace import trace_slot
from fluxit.visualization import (
    ViewRequest,
    available_periods,
    read_products,
    read_view,
)
from fluxit.xspectra import pair_key

pytestmark = pytest.mark.skipif(not (_CSI / "data").is_dir(),
                                reason=f"the test bench is absent: no {_CSI / 'data'}")

_FILES = tuple(f"TOA5_1982.ts_data20230504_2023_05_03_{hhmm}.dat"
               for hhmm in ("1000", "1030", "1100", "1130"))
_FS = 10.0                       # csi-week's CR5000 table, 10 Hz
_K = 5                           # the delay put on CO2, samples
_CO2_FIELD = 5                   # TIMESTAMP, RECORD, Ux, Uy, Uz, co2, ...
_W = "W@A"
_CO2 = "CO2_MOLAR_DENSITY@B"
_CONTROLS = ("H2O_MOLAR_DENSITY@B", "CH4_MOLAR_DENSITY@C")
_REACH_S = 0.9                   # the open path's physical window: +/-(2 x 0.3 s + 0.3 s)


def _copy(dst: Path, k: int) -> None:
    """The four files into ``dst``, the co2 field of each data row taken
    from ``k`` rows earlier across the four (the first ``k`` "NAN"), every
    other byte as logged."""
    heads, bodies = [], []
    for name in _FILES:
        lines = (_CSI / "data" / name).read_bytes().split(b"\n")
        heads.append(lines[:4])
        bodies.append(lines[4:])
    rows = [(i, j) for i, body in enumerate(bodies) for j, line in enumerate(body) if line.strip()]
    logged = [bodies[i][j].split(b",")[_CO2_FIELD] for i, j in rows]
    for n, (i, j) in enumerate(rows):
        fields = bodies[i][j].split(b",")
        fields[_CO2_FIELD] = logged[n - k] if n >= k else b'"NAN"'
        bodies[i][j] = b",".join(fields)
    for name, head, body in zip(_FILES, heads, bodies, strict=True):
        (dst / name).write_bytes(b"\n".join(head + body))


@pytest.fixture(scope="module")
def sides(tmp_path_factory) -> dict[str, tuple[Path, Path]]:
    """``{"orig" | "delay": (store, project ini)}``, each onboarded and
    reduced with fluxit's defaults from the same metadata."""
    root = tmp_path_factory.mktemp("lag232")
    keys = {k: v for k, v in _csi_keys(root).items() if not k.startswith("onboarding.")}
    out = {}
    for side, k in (("orig", 0), ("delay", _K)):
        data = root / side / "data"
        data.mkdir(parents=True)
        _copy(data, k)
        store = _reduced(root / side, {**keys, "project.id": f"LAG232-{side}", "io.raw_data_dir": str(data)})
        out[side] = (store, root / side / "project.ini")
    return out


def _summary(store: Path, column: str) -> pd.Series:
    s = read_products(store, "summary", (column,), available_periods(store))
    t = (pd.to_datetime(s["timestamp"], utc=True) - pd.Timestamp(0, tz="UTC")).dt.total_seconds().astype(int)
    return pd.Series(pd.to_numeric(s[column], errors="coerce").to_numpy(float), index=t.to_numpy())


def _moved(sides, column: str) -> np.ndarray:
    before, after = _summary(sides["orig"][0], column), _summary(sides["delay"][0], column)
    assert list(before.index) == list(after.index) and len(before) == len(_FILES)
    return after.to_numpy() - before.to_numpy()


def _ccf_peaks(store: Path, gas: str) -> np.ndarray:
    key = pair_key("CCF", gas, _W)
    assert key == f"CCF_{gas}_{_W}"          # the gas named first: positive where it comes late
    rows = read_products(store, "correlations", ("acf_lags", key), available_periods(store))
    peaks = []
    for _, row in rows.iterrows():
        x, y = np.asarray(row["acf_lags"], float), np.abs(np.asarray(row[key], float))
        inside = np.isfinite(y) & (np.abs(x) <= _REACH_S + 1e-9)
        peaks.append(x[inside][np.argmax(y[inside])])
    return np.asarray(peaks)


@pytest.mark.parametrize("kind", ["firstlook", "actual"])
def test_the_lag_the_reduction_found_moves_with_the_delay(sides, kind):
    assert np.allclose(_moved(sides, f"timelag_{kind}_{_CO2}"), _K / _FS, atol=1e-6)
    for gas in _CONTROLS:
        assert np.allclose(_moved(sides, f"timelag_{kind}_{gas}"), 0.0, atol=1e-6)
    # Found inside the window, not a fallback to the nominal lag.
    assert set(read_products(sides["delay"][0], "summary", (f"timelag_method_{_CO2}",),
                             available_periods(sides["delay"][0]))[f"timelag_method_{_CO2}"]) == {"covmax"}


def test_the_stored_cross_correlation_peaks_where_the_gas_is(sides):
    orig, delay = (_ccf_peaks(sides[s][0], _CO2) for s in ("orig", "delay"))
    assert len(orig) == len(_FILES) and np.allclose(delay - orig, _K / _FS, atol=1e-6)
    found = _summary(sides["delay"][0], f"timelag_actual_{_CO2}").to_numpy()
    assert np.allclose(delay, found, atol=1e-6)    # the curve peaks at the lag the step applied
    for gas in _CONTROLS:
        assert np.allclose(_ccf_peaks(sides["delay"][0], gas), _ccf_peaks(sides["orig"][0], gas), atol=1e-6)


@pytest.mark.parametrize("columns, sign", [((_CO2, _W), 1.0), ((_W, _CO2), -1.0)])
def test_the_view_moves_by_the_delay_in_its_own_sign(sides, columns, sign):
    views = {s: read_view(sides[s][0], ViewRequest(columns, available_periods(sides[s][0]),
                                                   lag_window=_REACH_S))
             for s in ("orig", "delay")}
    peaks = {s: np.asarray(v.ccf_peak_lags) for s, v in views.items()}
    assert len(peaks["orig"]) == len(_FILES)
    # The curves: positive where the first named column comes late.
    assert np.allclose(peaks["delay"] - peaks["orig"], sign * _K / _FS, atol=1e-6)
    median = {s: v.correlation.x[np.argmax(v.correlation.median)] for s, v in views.items()}
    assert median["delay"] - median["orig"] == pytest.approx(sign * _K / _FS, abs=1e-6)
    # The found lags: the summary's, positive where the gas comes after w, whatever the order.
    found = {s: np.asarray(v.found_lags.lags) for s, v in views.items()}
    assert np.allclose(found["delay"] - found["orig"], _K / _FS, atol=1e-6)


def _shifts(before: np.ndarray, after: np.ndarray) -> list[int]:
    """Every ``s`` in -10..10 with ``after[i] == before[i + s]`` wherever both are finite."""
    found = []
    n = len(before)
    for s in range(-10, 11):
        a, b = after[max(0, -s):n - max(0, s)], before[max(0, s):n - max(0, -s)]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 1000 and np.array_equal(a[ok], b[ok]):
            found.append(s)
    return found


def _compensation(store: Path, ini: Path, slot: int) -> tuple[np.ndarray, int, int, float, float]:
    """``(compensated CO2, shift, applied lag in samples, |cov| after, max |cov| in the window)``
    of one slot's compensate_timelag step, as the run takes it."""
    trace = trace_slot(store, slot, ini, columns=[_W, _CO2])
    (step,) = [s for s in trace.steps if s.name == "compensate_timelag"]
    before, after = step.before[_CO2].to_numpy(float), step.after[_CO2].to_numpy(float)
    w = step.before[_W].to_numpy(float)
    shifts = _shifts(before, after)
    assert len(shifts) == 1, shifts                      # after[i] == before[i + shift]
    applied = round(trace.timelag[_CO2]["applied"] * _FS)
    reach = round(_REACH_S * _FS)
    best = np.nanmax(np.abs(lagged_cov_centred(w, before, -reach, reach)))
    return after, shifts[0], applied, abs(lagged_cov_centred(w, after, 0, 0)[0]), best


def test_the_compensation_undoes_the_delay(sides):
    slot = int(_summary(sides["orig"][0], f"timelag_actual_{_CO2}").index[2])
    orig, delay = (_compensation(*sides[s], slot) for s in ("orig", "delay"))
    for after, shift, applied, cov_after, best in (orig, delay):
        assert shift == applied                          # positive lag: shifted earlier by it
        assert cov_after == pytest.approx(best, rel=1e-9)
    assert delay[1] - orig[1] == _K
    both = np.isfinite(orig[0]) & np.isfinite(delay[0])
    assert both.sum() > 0.99 * len(both)
    assert np.array_equal(orig[0][both], delay[0][both])
