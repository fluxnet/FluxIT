"""Tests for tests/e2e/e2e_compare.py kind-aware row classification.

The compare script reports linear-regression metrics (R², slope, intercept)
for flux variables but uses different metrics for SCF ratios (where R²
collapses on small variance) and count diagnostics (which diverge by
design). This test pins:

* the ratio metrics computed on a synthetic near-constant SCF column,
* the absence of R²/slope from ratio-kind output, and
* the "divergent by design" marker on count-kind rows in the rendered text.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


# Load the script as a module (it lives outside src/ and isn't on
# pythonpath by default).
_SCRIPT = Path(__file__).resolve().parents[1] / "tests" / "e2e" / "e2e_compare.py"
_spec = importlib.util.spec_from_file_location("e2e_compare", _SCRIPT)
assert _spec is not None and _spec.loader is not None
e2e_compare = importlib.util.module_from_spec(_spec)
sys.modules["e2e_compare"] = e2e_compare
_spec.loader.exec_module(e2e_compare)


def test_ratio_stats_on_near_constant_scf():
    """Synthetic SCF: EP ~ 1.00 ± 0.005, FluxIT = EP + 0.005 constant offset.

    Expected: bias% ≈ +0.5 (FluxIT/EP ≈ 1.005 in the mean), narrow P5–P95
    band, within-1% near 100% on a clean signal.
    """
    rng = np.random.default_rng(42)
    n = 240
    ev = 1.00 + 0.005 * rng.standard_normal(n)
    cv = ev + 0.005  # constant additive offset, so r ≈ 1.005 ± noise

    out = e2e_compare._ratio_stats(ev, cv)

    # Multiplicative bias is the multiplicative offset, in percent.
    assert abs(out["bias_pct"] - 0.5) < 0.05, out["bias_pct"]
    # Relative RMSE should also be ~0.5% — the constant offset dominates.
    assert 0.40 < out["rel_rmse_pct"] < 0.60, out["rel_rmse_pct"]
    # P5 < P95, and both very close to the mean ratio of ~1.005.
    assert out["p5"] < out["p95"]
    assert 1.00 < out["p5"] < 1.01
    assert 1.00 < out["p95"] < 1.02
    # Constant 0.5% offset stays inside ±1% on every slot.
    assert out["within_1pct"] >= 0.99, out["within_1pct"]


def test_ratio_stats_omit_regression_fields():
    """Ratio rows must not carry r2/slope/intercept (those are nonsense
    on near-constant inputs)."""
    ev = np.full(50, 1.02)
    cv = np.full(50, 1.015)
    out = e2e_compare._ratio_stats(ev, cv)
    for forbidden in ("r2", "slope", "intercept"):
        assert forbidden not in out, (
            f"Ratio kind should not produce {forbidden!r}; got {out}"
        )


def test_stats_for_kind_dispatch():
    """The kind dispatcher must route to the right computation."""
    ev = np.linspace(0.0, 10.0, 100)
    cv = ev * 0.99 + 0.05
    flux = e2e_compare._stats_for_kind("flux", ev, cv)
    ratio = e2e_compare._stats_for_kind("ratio", ev[ev > 0], cv[ev > 0])
    count = e2e_compare._stats_for_kind("count", ev, cv)
    assert "r2" in flux and "slope" in flux
    assert "bias_pct" in ratio and "r2" not in ratio
    # count kind is base-stats only — no regression, no ratio band.
    assert "r2" not in count and "bias_pct" not in count


def _synthetic_report():
    """Build a tiny in-memory report with one ratio row and one count row."""
    rng = np.random.default_rng(7)
    n = 96
    slots = [f"2026010{i // 48 + 1}{(i % 48) * 30:04d}" for i in range(n)]
    ep_scf = 1.00 + 0.004 * rng.standard_normal(n)
    fluxit_scf = ep_scf + 0.004
    ep_cnt = rng.integers(0, 3, size=n).astype(float)
    fluxit_cnt = ep_cnt + rng.integers(0, 5, size=n)
    ep = pd.DataFrame({"H_SCF": ep_scf, "U_NUM_SPIKES": ep_cnt},
                      index=pd.Index(slots, name="_slot"))
    fluxit = pd.DataFrame({"H_SCF": fluxit_scf, "U_NUM_SPIKES": fluxit_cnt},
                      index=pd.Index(slots, name="_slot"))
    return e2e_compare.collect_compare(ep, fluxit, trim_pct=1.0)


def test_render_ratio_section_omits_r2_slope():
    """The SCF sub-table header in the rendered text must not include R²
    or Slope columns — those metrics aren't applied to ratio rows."""
    lines = e2e_compare.render_compare(_synthetic_report())
    # Locate the SCF sub-table.
    try:
        idx = next(i for i, ln in enumerate(lines)
                   if "SPECTRAL CORRECTION FACTORS" in ln)
    except StopIteration:
        raise AssertionError("SCF sub-table not rendered")
    header = lines[idx + 1]
    assert "R2" not in header and "Slope" not in header, header
    assert "bias%" in header and "within1%" in header, header


def test_render_count_section_emits_divergent_marker():
    """Count rows must surface the 'divergent by design' note rather than
    a misleading R²/slope number."""
    lines = e2e_compare.render_compare(_synthetic_report())
    assert any("COUNT DIAGNOSTICS" in ln for ln in lines), lines
    assert any(e2e_compare._COUNT_NOTE in ln for ln in lines), \
        f"Expected count-note marker; got\n{chr(10).join(lines)}"


# ── Multi-criterion trim sweep + Theil–Sen ──────────────────────────────────

def _slots(n: int) -> np.ndarray:
    """n unique, chronologically-sortable YYYYMMDDHHMM slot labels."""
    return np.array([f"202601{1 + i // 48:02d}{(i % 48) // 2:02d}"
                     f"{(i % 2) * 30:02d}" for i in range(n)])


def _linear_with_outliers(n: int, k: int, *, seed: int = 11):
    """N near-linear (EP, FluxIT, slot) triples with the last k slots corrupted.

    FluxIT ≈ EP + small noise for the clean slots; the last k slots (chronological
    end, so the edge heuristic is exercised) get a large additive corruption.
    """
    rng = np.random.default_rng(seed)
    ep = np.linspace(-50.0, 250.0, n) + rng.standard_normal(n) * 0.2
    fluxit = ep + rng.standard_normal(n) * 0.05
    for j in range(1, k + 1):
        fluxit[-j] += 300.0 * j
    return ep, fluxit, _slots(n)


_GRID = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)


def _sweep(ep, fluxit, slots, *, slope_tol=0.01, r2_tol=0.99, offset_rel=0.01,
           grid=_GRID, edge_slots=None):
    return e2e_compare._sweep_variable(
        ep, fluxit, slots, grid=list(grid), slope_tol=slope_tol, r2_tol=r2_tol,
        offset_rel=offset_rel, edge_slots=edge_slots or set())


def test_build_trim_grid_default_and_clamp():
    grid = e2e_compare._build_trim_grid(None, None, 10.0)
    assert grid[0] == 0.0 and max(grid) <= 10.0
    g2 = e2e_compare._build_trim_grid("1,2,5,20", None, 10.0)
    assert 0.0 in g2 and 20.0 not in g2 and 5.0 in g2
    g3 = e2e_compare._build_trim_grid(None, 2.5, 10.0)
    assert g3 == [0.0, 2.5, 5.0, 7.5, 10.0]


def test_theil_sen_is_outlier_immune():
    """Theil–Sen recovers slope≈1 / intercept≈0 even with k gross outliers,
    with no trimming — the headline robust agreement number."""
    n, k = 200, 8
    ep, fluxit, slots = _linear_with_outliers(n, k)
    sw = _sweep(ep, fluxit, slots)
    assert abs(sw["ts_slope"] - 1.0) < 0.01, sw["ts_slope"]
    assert abs(sw["ts_intercept"]) < 1.0, sw["ts_intercept"]


def test_sweep_clean_data_all_trims_zero():
    """Clean linear data → every criterion met at 0% trim; TS slope ≈ 1."""
    ep, fluxit, slots = _linear_with_outliers(200, 0)
    sw = _sweep(ep, fluxit, slots)
    assert sw["trim_slope"] == 0.0
    assert sw["trim_r2"] == 0.0
    assert sw["trim_offset"] == 0.0
    assert abs(sw["ts_slope"] - 1.0) < 0.01
    assert not sw["dropped"]


def test_sweep_outliers_need_trim_per_criterion():
    """k outliers drag OLS at 0%, so each criterion needs a small trim ≈ k/N%
    (and is met within the grid)."""
    n, k = 200, 3
    ep, fluxit, slots = _linear_with_outliers(n, k)
    sw = _sweep(ep, fluxit, slots)
    expected = k / n * 100.0  # 1.5%
    for key in ("trim_slope", "trim_r2", "trim_offset"):
        assert sw[key] is not None, (key, sw)
        assert sw[key] >= expected - 1e-9, (key, sw[key])
        assert sw[key] <= 3.0, (key, sw[key])


def test_slope_criterion_catches_gain_bias_that_r2_hides():
    """A clean 3% gain (FluxIT = 0.97·EP, tiny noise) gives R² ≈ 0.999 yet a real
    slope bias: trim→R² = 0 but trim→slope = NR. This is the whole point."""
    rng = np.random.default_rng(5)
    n = 300
    ep = np.linspace(1.0, 100.0, n)
    fluxit = 0.97 * ep + rng.standard_normal(n) * 0.05   # pure gain error
    sw = _sweep(ep, fluxit, _slots(n), slope_tol=0.01)
    assert sw["trim_r2"] == 0.0, sw["trim_r2"]          # R² already fine
    assert sw["trim_slope"] is None, sw["trim_slope"]   # slope never reached
    # Theil–Sen exposes the true ~0.97 systematic with no trimming.
    assert abs(sw["ts_slope"] - 0.97) < 0.005, sw["ts_slope"]


def test_sweep_constant_variable_is_flagged():
    """A zero-variance EP (e.g. a *_tlag_nominal column) → constant=True and a
    n/a row, not garbage R²/slope."""
    n = 100
    ep = np.full(n, 0.3)          # constant nominal lag
    fluxit = np.full(n, 0.3)
    sw = _sweep(ep, fluxit, _slots(n))
    assert sw["constant"] is True
    row = e2e_compare._format_sweep_row("CO2 tlag nominal", "s", sw)
    assert "n/a (constant)" in row


def test_sweep_flags_window_edge_cluster():
    """Dropped slots at the chronological edge are called an edge artifact."""
    n, k = 200, 3
    ep, fluxit, slots = _linear_with_outliers(n, k)
    edge = set(sorted(slots)[-e2e_compare._EDGE_WINDOW:])
    sw = _sweep(ep, fluxit, slots, edge_slots=edge)
    assert sw["edge_note"] is not None
    assert "edge artifact" in sw["edge_note"], sw["edge_note"]


def test_collect_compare_renders_sweep_table_columns():
    """End-to-end: the SWEEP table carries the Theil–Sen + per-criterion-trim
    headers."""
    ep_h, fluxit_h, slots = _linear_with_outliers(200, 3)
    ep = pd.DataFrame({"H": ep_h}, index=pd.Index(slots, name="_slot"))
    fluxit = pd.DataFrame({"H": fluxit_h}, index=pd.Index(slots, name="_slot"))
    report = e2e_compare.collect_compare(
        ep, fluxit, trim_grid=list(_GRID))
    h_row = next(r for r in report["rows"] if r["ep_col"] == "H")
    assert h_row["sweep"] is not None and not h_row["sweep"]["constant"]

    lines = e2e_compare.render_compare(report)
    idx = next(i for i, ln in enumerate(lines) if ln.startswith("== SWEEP"))
    header = lines[idx + 1]
    for col in ("TS_slope", "TS_icpt", "t->slope", "t->R2", "t->offset",
                "slope@b", "R2@b"):
        assert col in header, header


def test_no_sweep_disables_table():
    """--no-sweep (do_sweep=False) → no sweep rows, no SWEEP section."""
    ep_h, fluxit_h, slots = _linear_with_outliers(100, 0)
    ep = pd.DataFrame({"H": ep_h}, index=pd.Index(slots, name="_slot"))
    fluxit = pd.DataFrame({"H": fluxit_h}, index=pd.Index(slots, name="_slot"))
    report = e2e_compare.collect_compare(ep, fluxit, do_sweep=False)
    assert all(r["sweep"] is None for r in report["rows"])
    lines = e2e_compare.render_compare(report)
    assert not any(ln.startswith("== SWEEP") for ln in lines)


# ── Physical-plausibility pre-filter + DATA QUALITY block ────────────────────

def test_parse_quality_bounds_override():
    b = e2e_compare.parse_quality_bounds("H=-3000:3000,FC=200")
    assert b["H"] == (-3000.0, 3000.0)
    assert b["FC"] == (-200.0, 200.0)          # symmetric form
    assert b["LE"] == (-2000.0, 2000.0)        # untouched default


def _riming_frame(n=200, n_bad=20, seed=1):
    """Clean H with n_bad riming slots: impossible H (~1e7) at deep-cold TA."""
    rng = np.random.default_rng(seed)
    slots = _slots(n)
    ep_h = np.linspace(-100.0, 300.0, n) + rng.standard_normal(n)
    fluxit_h = ep_h + rng.standard_normal(n) * 0.1
    ta = 10.0 + rng.standard_normal(n)          # mild by default
    bad = slice(0, n_bad)
    ep_h[bad] = 1.0e7                            # impossible (riming)
    ta[bad] = -24.0                              # deep cold
    ep = pd.DataFrame({"H": ep_h, "TA_EP": ta},
                      index=pd.Index(slots, name="_slot"))
    fluxit = pd.DataFrame({"H": fluxit_h, "TA_EP": ta},
                      index=pd.Index(slots, name="_slot"))
    return ep, fluxit, n, n_bad


def test_quality_filter_drops_and_reports_riming():
    """Impossible H slots are dropped from H's metrics and surfaced in the
    DATA QUALITY block with their deep-cold mean temperature."""
    ep, fluxit, n, n_bad = _riming_frame()
    report = e2e_compare.collect_compare(ep, fluxit)
    dq = report["data_quality"]
    assert dq["enabled"]
    assert dq["temp_col"] == "TA_EP"
    h_dq = next(r for r in dq["per_var"] if r["ep_col"] == "H")
    assert h_dq["n_flagged"] == n_bad
    assert abs(h_dq["pct"] - 100.0 * n_bad / n) < 1e-9
    assert h_dq["mean_temp"] is not None and h_dq["mean_temp"] < -19.0
    # The impossible slots must not poison H's FULL regression.
    h_row = next(r for r in report["rows"] if r["ep_col"] == "H")
    assert h_row["full"]["n"] == n - n_bad
    assert h_row["full"]["max_abs"] < 1e3        # 1e7 slot is gone
    # Block renders, never silent.
    lines = e2e_compare.render_compare(report)
    assert any("DATA QUALITY" in ln for ln in lines)
    assert any("union (>=1 var)" in ln for ln in lines)


def test_quality_filter_can_be_disabled():
    """--no-quality-filter (quality_filter=False): nothing dropped, block
    says DISABLED."""
    ep, fluxit, n, n_bad = _riming_frame()
    report = e2e_compare.collect_compare(ep, fluxit, quality_filter=False)
    assert report["data_quality"]["enabled"] is False
    h_row = next(r for r in report["rows"] if r["ep_col"] == "H")
    assert h_row["full"]["n"] == n              # nothing dropped
    lines = e2e_compare.render_compare(report)
    assert any("DISABLED" in ln for ln in lines)


def test_quality_block_zero_flagged_still_prints():
    """Clean data → DATA QUALITY block still printed (never silent), all 0."""
    ep_h, fluxit_h, slots = _linear_with_outliers(100, 0)
    ep = pd.DataFrame({"H": ep_h}, index=pd.Index(slots, name="_slot"))
    fluxit = pd.DataFrame({"H": fluxit_h}, index=pd.Index(slots, name="_slot"))
    report = e2e_compare.collect_compare(ep, fluxit)
    assert report["data_quality"]["n_union"] == 0
    lines = e2e_compare.render_compare(report)
    assert any("DATA QUALITY" in ln for ln in lines)


# ---------------------------------------------------------------------------
# Item 7: NSE and OLS R-squared are different numbers and both are reported
# ---------------------------------------------------------------------------

def test_flux_stats_reports_nse_and_r2_separately():
    """The field labelled r2 used to hold the Nash-Sutcliffe efficiency."""
    _flux_stats = e2e_compare._flux_stats

    ep = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # A perfectly correlated series with a gain and an offset: R2 == 1 exactly,
    # while NSE is well below 1 because the points are far off the 1:1 line.
    fluxit = 2.0 * ep + 3.0

    s = _flux_stats(ep, fluxit)
    assert s["r2"] == pytest.approx(1.0)
    assert s["nse"] < 0.0
    assert s["slope"] == pytest.approx(2.0)
    assert s["intercept"] == pytest.approx(3.0)


def test_nse_never_exceeds_r2():
    _flux_stats = e2e_compare._flux_stats

    rng = np.random.default_rng(3)
    ep = rng.normal(0.0, 5.0, 200)
    for gain, offset, noise in ((1.0, 0.0, 0.0), (1.0, 0.5, 0.2),
                                (0.9, 0.0, 0.3), (1.1, -1.0, 0.5)):
        fluxit = gain * ep + offset + rng.normal(0.0, noise, ep.size)
        s = _flux_stats(ep, fluxit)
        assert s["nse"] <= s["r2"] + 1e-12, (gain, offset, noise, s)


def test_perfect_agreement_gives_one_for_both():
    _flux_stats = e2e_compare._flux_stats

    ep = np.array([1.0, 2.0, 3.0, 4.0])
    s = _flux_stats(ep, ep.copy())
    assert s["nse"] == pytest.approx(1.0)
    assert s["r2"] == pytest.approx(1.0)
    assert s["rmse"] == pytest.approx(0.0)
