"""The lag peak sought on first differences, in the store (fluxit-188;
reverted for the default pipeline by fluxit-193, decision 18 of
docs/design/timelag-optimisation.md).

The reduction keeps, beside each gas's plain cross-correlation with w
(``CCF_<x>_<y>``, the curve ``covmax``, ``optimized`` and the reduction seek
their peaks on, and what the plots draw), the same on first differences
(``DCCF_<x>_<y>``): the curve ``covmax_pw`` seeks its peaks on. A lag sought
again in the store seeks on the curve its method seeks on: a user's reach and
the relag under ``covmax`` or ``optimized`` on ``CCF_``, the relag under
``covmax_pw`` on ``DCCF_``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from test_timelag_user_version import _bumps, _grid, station  # noqa: F401

from fluxit import onboard_products as OP
from fluxit.steps.flux import spectral_assessment_io as SAIO
from fluxit.steps.flux import timelag_assessment as TA
from fluxit.steps.flux import timelag_io as TIO
from fluxit.store import Store

FS = 20.0
N = 12000
W = "W@A"
CO2 = "CO2_MIXING_RATIO@B"
H2O = "H2O_MIXING_RATIO@B"
STAMP = pd.Timestamp("2025-01-01 00:00")


def _ar1(n, seed, phi=0.95):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x / x.std()


def _drifting_slot() -> pd.DataFrame:
    """w and a CO2 that lags it by 1.0 s, both carrying a slow oscillation
    that the gas holds 1.5 s behind w: it dominates the plain covariance."""
    rng = np.random.default_rng(0)
    w_fast = _ar1(N, 1)
    drift = 25.0 * np.sin(2 * np.pi * np.arange(N) / (60.0 * FS))
    co2 = 400e-6 + 2e-6 * (np.roll(w_fast, 20) + np.roll(drift, 30)) \
        + 1e-7 * rng.standard_normal(N)
    return pd.DataFrame({W: w_fast + drift, CO2: co2})


def _write_correlations(folder, columns: dict[str, np.ndarray]) -> None:
    frame = pd.DataFrame({"timestamp": [STAMP], "acf_lags": [_grid().astype(np.float32)],
                          **{k: [np.asarray(v, dtype=np.float32)] for k, v in columns.items()}})
    (folder / "correlations").mkdir()
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False),
                   str(folder / "correlations" / "2025-01.parquet"))


def test_the_slot_products_keep_each_lagged_gas_on_first_differences(tmp_path):
    """``DCCF_`` is formed for each gas named in ``lag_columns``, with w, and
    filed with the correlations; read back it peaks at the gas's own lag
    inside a window where the plain curve's peak is pulled off it."""
    row = OP.compute_slot_spectra(_drifting_slot(), [W, CO2], FS, timestamp=str(STAMP),
                                  file_id="", w_col=W, lag_columns=[CO2])
    name = f"DCCF_{CO2}_{W}"                     # the pair as CCF_ names it
    assert name in row and f"CCF_{CO2}_{W}" in row
    assert row[name].dtype == np.float32 and row[name].shape == row["acf_lags"].shape
    assert SAIO._is_correlation_key(name)
    assert not any(k.startswith("DCCF_") for k in OP.compute_slot_spectra(
        _drifting_slot(), [W, CO2], FS, timestamp=str(STAMP), file_id="", w_col=W))

    _write_correlations(tmp_path, {k: row[k] for k in (name, f"CCF_{CO2}_{W}")})
    t = int(TA.summary_epochs(pd.DataFrame({"timestamp": [STAMP]}))[0])
    plain = TIO.stored_lag_ccf(tmp_path, [CO2])[CO2][t]
    diffs = TIO.stored_lag_ccf(tmp_path, [CO2], differenced=True)[CO2][t]
    assert TA._peak_on_grid(*diffs, 0.8, 1.6) == 1.0
    assert TA._peak_on_grid(*plain, 0.8, 1.6) != 1.0


def test_a_users_reach_seeks_again_on_the_plain_curve(tmp_path):
    """A first look beyond the reach is sought again inside it on the stored
    plain cross-correlation, where it was found, not on the one of first
    differences: here the two put their inner peak at 6 s and 4 s."""
    _write_correlations(tmp_path, {
        f"CCF_{H2O}_{W}": _bumps({15.0: 0.9, 6.0: 0.6}),
        f"DCCF_{H2O}_{W}": _bumps({15.0: 0.9, 4.0: 0.5})})
    summary = pd.DataFrame({
        "timestamp": [STAMP], "rh": [80.0],
        f"timelag_firstlook_{H2O}": [15.0], f"timelag_firstcov_{H2O}": [5e-5],
        f"timelag_actual_{H2O}": [2.0], f"timelag_method_{H2O}": ["optimized"],
        f"timelag_nominal_{H2O}": [0.16], f"timelag_min_{H2O}": [1.5],
        f"timelag_max_{H2O}": [3.5], f"cov_w_{H2O}": [5e-5]})
    view = TIO.lag_view(summary, TA.TimelagConfig(reach_s=10.0), tmp_path)
    assert view[f"timelag_actual_{H2O}"].iloc[0] == 6.0


def test_the_relag_seeks_where_the_pipelines_method_seeks(tmp_path):
    """``pipeline_lags``: covmax (and optimized) on the plain curve,
    covmax_pw on the first differences; the CO2 window round its 1 s
    nominal holds a plain peak at 2 s and a differenced one at 1 s."""
    _write_correlations(tmp_path, {
        f"CCF_{CO2}_{W}": _bumps({2.0: 0.6}),
        f"DCCF_{CO2}_{W}": _bumps({1.0: 0.4, 2.0: 0.1})})
    summary = pd.DataFrame({"timestamp": [STAMP], f"timelag_nominal_{CO2}": [1.0],
                            f"timelag_applied_{CO2}": [1.95]})
    t = int(TA.summary_epochs(summary)[0])
    lags = {}
    for method in ("covmax", "covmax_pw"):
        out, why = TIO.pipeline_lags({"raw.compensate_timelag": method}, summary, tmp_path,
                                     [CO2], fs=FS)
        assert why is None
        lags[method] = out[CO2][t]
    # covmax: the reduction's 1.95 s (found on the plain curve, one sample
    # from the stored peak) stands in for it; covmax_pw seeks the first
    # differences, where the reduction's lag says nothing.
    assert lags == {"covmax": 1.95, "covmax_pw": 1.0}


def test_the_reduction_stores_both_curves_for_every_gas(station):  # noqa: F811
    """The synthetic station's reduction keeps CCF_ and DCCF_ of w with each
    gas whose lag it sought, for every reduced half-hour, and the two differ."""
    reduction_dir = Store.open(station["store"]).reduction_dir_for(1800)
    summary = pq.read_table(str(reduction_dir / "summary.parquet")).to_pandas()
    epochs = {int(t) for t in TA.summary_epochs(summary)}
    for col in (H2O, CO2):
        plain = TIO.stored_lag_ccf(reduction_dir, [col])[col]
        diffs = TIO.stored_lag_ccf(reduction_dir, [col], differenced=True)[col]
        assert set(diffs) == set(plain) == epochs
        assert all(not np.allclose(plain[t][1], diffs[t][1]) for t in epochs)
        assert all(np.array_equal(plain[t][0], diffs[t][0]) for t in epochs)
        # The recipe seeks on the plain curve again (fluxit-193): a found
        # first look's method word is covmax, never covmax_pw.
        words = set(summary[f"timelag_method_{col}"].dropna().astype(str))
        assert "covmax" in words and "covmax_pw" not in words
