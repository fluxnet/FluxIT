"""Finkelstein & Sims 2001 random-uncertainty estimator.

Standard error of an eddy-covariance flux from the auto- and cross-
covariance functions of (w, s) integrated to a number of lags equal to
the integral turbulence scale (ITS) of the scalar:

    var(cov_ws) = γ_ww(0)·γ_ss(0) + γ_ws(0)·γ_sw(0)
                + 2·Σ_{k=1..L} [γ_ww(k)·γ_ss(k) + γ_ws(k)·γ_sw(k)]
    σ_RE       = √|var(cov_ws) / (N − errcnt)|

Reference:
    Finkelstein, P. L., & Sims, P. F. (2001). Sampling error in eddy
    correlation flux measurements. JGR Atmospheres, 106(D4), 3503–3509.

Algorithmic notes:
  * Lagged covariances use a NaN-aware mean subtraction on the overlap,
    matching EP's ``LaggedCovarianceNoError``.
  * ITS is estimated by integrating |ρ_ws| (the normalized w–s cross-
    covariance) until it falls below a threshold (1/e by default;
    config-selectable). When that estimate fails or exceeds 2·tlag_max,
    we fall back to Wyngaard 1973 ``(z − d) / U_mean``.
  * Output is the standard error of cov(w, s) — in cov units. The
    FLUXNET writer multiplies by the appropriate density / λ to get
    flux-unit RU values.

Pipeline position: end of ``_run_raw_pipeline`` (after statistics), so
the ``d`` dataframe carries rotated, time-lag-aligned, detrended
samples. Detrending in FluxIT is mean-preserving, so the rotated U mean
remains usable as ``WS`` for the Wyngaard fallback.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict

import numpy as np
import pandas as pd

from fluxit.lagsums import lagged_cov_pairwise
from fluxit.metadata import resolve_sampling_frequency
from fluxit.species import parse_species_form
from fluxit.units import wrap_res_quantities

logger = logging.getLogger("fluxit")


_FLUX_NAME_BY_SPECIES = {"CO2": "FC", "H2O": "FH2O", "CH4": "FCH4", "N2O": "FN2O"}


# ---------------------------------------------------------------------------
# Lagged covariance — NaN-aware, mean-subtracted on the overlap.
# ---------------------------------------------------------------------------

def _lagged_cov(x: np.ndarray, y: np.ndarray, lag: int) -> float:
    """Covariance of x(t) with y(t+lag).

    For ``lag > 0`` y is "late" relative to x; means are subtracted on
    the same overlap that enters the product. Returns NaN if fewer than
    two finite pairs remain (matches EP's behaviour).
    """
    n = len(x)
    if abs(lag) >= n:
        return float("nan")
    if lag >= 0:
        a = x[: n - lag]
        b = y[lag:]
    else:
        a = x[-lag:]
        b = y[: n + lag]
    valid = np.isfinite(a) & np.isfinite(b)
    nv = int(valid.sum())
    if nv < 2:
        return float("nan")
    av = a[valid]
    bv = b[valid]
    return float((av * bv).mean() - av.mean() * bv.mean())


def _lagged_cov_all(x: np.ndarray, y: np.ndarray,
                    lag_min: int, lag_max: int) -> np.ndarray:
    """`_lagged_cov` at every lag in [lag_min, lag_max] at once.

    The same pairwise-complete, overlap-centred covariance, computed for
    all lags by FFT (`fluxit.lagsums`); differs from the per-lag scalar
    only by floating-point rounding (tests/test_kernels_parity.py).
    """
    return lagged_cov_pairwise(np.asarray(x, dtype=float),
                               np.asarray(y, dtype=float), lag_min, lag_max)


# ---------------------------------------------------------------------------
# Integral turbulence scale (ITS).
# ---------------------------------------------------------------------------

def _integral_turbulence_scale(w: np.ndarray, s: np.ndarray,
                                lag_max: int, dt: float,
                                method: str) -> float:
    """ITS(s) [seconds] from the normalized w–s cross-covariance.

    Methods:
        ``cross_e``       integrate |ρ| while ρ ≥ 1/e (default; matches EP)
        ``cross_0``       integrate |ρ| while ρ ≥ 0
        ``full_integral`` integrate |ρ| over all lags 0..lag_max
    """
    c0 = _lagged_cov(w, s, 0)
    if not math.isfinite(c0) or abs(c0) < 1e-30:
        return float("nan")
    integrate_all = method == "full_integral"
    threshold = (1.0 / math.e) if method == "cross_e" else 0.0

    # Every lag at once, then the stopping rule of the original loop:
    # integrate |rho| up to the first non-finite lag, or (unless integrating
    # everything) the first lag whose rho falls below the threshold.
    c = _lagged_cov_all(w, s, 0, lag_max)
    rho = c / c0
    stop = ~np.isfinite(c)
    if not integrate_all:
        stop |= rho < threshold
    stop_idx = np.flatnonzero(stop)
    upto = int(stop_idx[0]) if stop_idx.size else rho.size
    return float(dt * np.sum(np.abs(rho[:upto])))


# ---------------------------------------------------------------------------
# Finkelstein & Sims (2001) variance of covariance.
# ---------------------------------------------------------------------------

def _finkelstein_sims(w: np.ndarray, s: np.ndarray,
                      its_sec: float, freq_hz: float) -> float:
    """Standard error of cov(w, s) — same units as the covariance.

    Returns NaN if ``its_sec`` is non-finite, non-positive, or implies
    a sub-1-sample lag window. Always non-negative when finite.
    """
    if not (math.isfinite(its_sec) and its_sec > 0 and freq_hz > 0):
        return float("nan")
    lag_max = int(round(its_sec * freq_hz))
    if lag_max < 1:
        return float("nan")

    n = len(w)
    # Every lag at once: the two autocovariance functions over 0..lag_max
    # and the cross-covariance over -lag_max..lag_max (index k + lag_max).
    g_ww = _lagged_cov_all(w, w, 0, lag_max)
    g_ss = _lagged_cov_all(s, s, 0, lag_max)
    g_ws = _lagged_cov_all(w, s, -lag_max, lag_max)
    g_ww_0 = float(g_ww[0])
    g_ss_0 = float(g_ss[0])
    g_ws_0 = float(g_ws[lag_max])
    if not all(math.isfinite(g) for g in (g_ww_0, g_ss_0, g_ws_0)):
        return float("nan")

    # Lag-0 contribution.
    var_cov = g_ww_0 * g_ss_0 + g_ws_0 * g_ws_0

    # Symmetric positive-lag contributions (×2). γ_sw(+k) = γ_ws(−k).
    # A lag with any non-finite term is skipped and counted as an error.
    g_ww_k = g_ww[1:]
    g_ss_k = g_ss[1:]
    g_ws_pos = g_ws[lag_max + 1:]
    g_ws_neg = g_ws[lag_max - 1::-1]
    ok = (np.isfinite(g_ww_k) & np.isfinite(g_ss_k)
          & np.isfinite(g_ws_pos) & np.isfinite(g_ws_neg))
    terms = g_ww_k[ok] * g_ss_k[ok] + g_ws_pos[ok] * g_ws_neg[ok]
    var_cov += 2.0 * float(np.sum(terms))
    err_count = int(np.count_nonzero(~ok))

    denom = n - err_count
    if denom <= 0:
        return float("nan")
    var_cov /= denom
    return float(math.sqrt(abs(var_cov)))


# ---------------------------------------------------------------------------
# Helpers for the driver.
# ---------------------------------------------------------------------------

def _wyngaard_fallback(d: pd.DataFrame, sa_id: str, md: Dict[str, Any],
                       u_col: str | None) -> float | None:
    """Wyngaard 1973 / Billesbach 2011 fallback ITS = (z − d_disp) / U_mean.

    FluxIT detrending preserves the mean by design, so ``np.nanmean`` on the
    rotated U gives the streamwise wind speed.
    """
    if not u_col or u_col not in d.columns:
        return None
    u_mean = float(np.nanmean(pd.to_numeric(d[u_col], errors="coerce")))
    if not math.isfinite(u_mean) or u_mean <= 1e-6:
        return None
    z_map = md.get("z") if isinstance(md, dict) else None
    z = None
    if isinstance(z_map, dict) and sa_id:
        z = z_map.get(sa_id)
    if z is None:
        z = (md.get("Site", {}) or {}).get("measurement_height")
    d_disp = md.get("d") if isinstance(md, dict) else None
    if d_disp is None:
        d_disp = (md.get("Site", {}) or {}).get("displacement_height", 0.0)
    try:
        zd = float(z) - float(d_disp or 0.0)
    except (TypeError, ValueError):
        return None
    if zd <= 0:
        return None
    return zd / u_mean


def _resolve_targets(d: pd.DataFrame,
                     md: dict | None = None) -> list[tuple[str, str, str]]:
    """Pick (output_flux_name, column, form) triples to compute RU on.

    Always includes U (for TAU) and T_SONIC (for H) when present, plus, per
    gas species, the column its flux is computed from
    (``instruments.flux_form_order``): a closed path's mixing ratio, an open
    path's molar density. It used to take the first MR or MD column in frame
    order, so an open path logging both could get the uncertainty of the
    mixing ratio for a flux computed from the density.
    """
    from fluxit.instruments import FLUX_FORMS_ANY, flux_form_order

    sonic_cols = d.attrs.get("_sonic_cols", {}) or {}
    vid_type_map = d.attrs.get("vid_type_map", {}) or {}

    targets: list[tuple[str, str, str]] = []
    u_col = sonic_cols.get("U")
    if u_col and u_col in d.columns:
        targets.append(("TAU", u_col, ""))
    t_col = sonic_cols.get("T_SONIC")
    if t_col and t_col in d.columns:
        targets.append(("H", t_col, ""))

    # species -> form -> (column, instrument handle), first column per form
    by_species: dict[str, dict[str, tuple[str, str]]] = {}
    for col in d.columns:
        if vid_type_map.get(col) != "gas_analyzer":
            continue
        base, _, handle = col.partition("@")
        species, form = parse_species_form(base)
        if not species or form not in {"MR", "MF", "MD"}:
            continue
        by_species.setdefault(species, {}).setdefault(form, (col, handle))
    for species, forms in by_species.items():
        handle = next(iter(forms.values()))[1]
        order = flux_form_order(md, handle) if md is not None else FLUX_FORMS_ANY
        form = next((f for f in order if f in forms), None)
        if form is None:
            continue
        flux_name = _FLUX_NAME_BY_SPECIES.get(species, f"F{species}")
        targets.append((flux_name, forms[form][0], form))
    return targets


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

#: The method of a project that names none (fluxit-209, the default
#: pipeline): no random uncertainty is estimated.
DEFAULT_METHOD = "none"

#: ``flux_computation.random_uncertainty.failure_policy`` unset: a failed
#: estimate is logged and the half-hour keeps its fluxes.
DEFAULT_FAILURE_POLICY = "warn"
#: The integral-time-scale method and the longest lag it integrates to, s.
DEFAULT_ITS_METHOD = "cross_e"
DEFAULT_TLAG_MAX_S = 10.0


def random_uncertainty_driver(cfg: Dict[str, Any], md: Dict[str, Any],
                              d: pd.DataFrame, res):
    """Standard FluxIT driver: F&S 2001 random uncertainty per flux.

    Config:
        ``flux_computation.random_uncertainty`` =
            ``none`` | ``finkelstein_sims_01`` (default ``none``)
        ``flux_computation.random_uncertainty.its_method`` =
            ``cross_e`` (default) | ``cross_0`` | ``full_integral``
        ``flux_computation.random_uncertainty.tlag_max_sec`` =
            float, default ``10.0``
        ``flux_computation.random_uncertainty.failure_policy`` =
            ``fail`` | ``skip`` | ``warn`` (default ``warn``)

    Stores cov-RU values as ``res.raw["rand_uncer.cov.<flux>"]`` and
    integral-turbulence-scale values as ``res.raw["rand_uncer.its.<flux>"]``
    (both in seconds). The FLUXNET writer scales these into
    ``<FLUX>_RANDUNC_HF`` columns.
    """
    if d.empty:
        return cfg, md, d, res

    method = str(cfg.get("flux_computation.random_uncertainty") or DEFAULT_METHOD).lower()
    failure = str(cfg.get("flux_computation.random_uncertainty.failure_policy") or DEFAULT_FAILURE_POLICY).lower()

    try:
        if method in {"none", "off", "skip"}:
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if method not in {"finkelstein_sims_01", "finkelstein_sims",
                          "fs01", "f&s_01", "fs"}:
            logger.warning("Unknown random_uncertainty method '%s'; skipping.", method)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        fs = resolve_sampling_frequency(md, d)
        if not fs or fs <= 0:
            logger.warning("RU skipped: sampling frequency unavailable.")
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        sonic_cols = d.attrs.get("_sonic_cols", {}) or {}
        sa_id = d.attrs.get("sa_handle", "")
        w_col = sonic_cols.get("W")
        if not w_col or w_col not in d.columns:
            logger.warning("RU skipped: no W column for sonic %s.", sa_id or "<?>")
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        its_meth = str(cfg.get("flux_computation.random_uncertainty.its_method")
                       or DEFAULT_ITS_METHOD).lower()
        tlag_max_sec = float(cfg.get("flux_computation.random_uncertainty.tlag_max_sec")
                             or DEFAULT_TLAG_MAX_S)
        lag_max = max(1, int(round(tlag_max_sec * fs)))

        w = pd.to_numeric(d[w_col], errors="coerce").to_numpy(dtype=float)
        u_col = sonic_cols.get("U")
        its_fallback = _wyngaard_fallback(d, sa_id, md, u_col)

        for flux_name, col, form in _resolve_targets(d, md):
            s = pd.to_numeric(d[col], errors="coerce").to_numpy(dtype=float)
            its = _integral_turbulence_scale(w, s, lag_max, 1.0 / fs, its_meth)
            if not math.isfinite(its) or its > 2.0 * tlag_max_sec or its <= 0:
                its = its_fallback if its_fallback is not None else float("nan")
            if not math.isfinite(its) or its <= 0:
                continue
            ru_cov = _finkelstein_sims(w, s, its, fs)
            if math.isfinite(ru_cov):
                res.raw[f"rand_uncer.cov.{flux_name}"] = float(ru_cov)
                res.raw[f"rand_uncer.its.{flux_name}"] = float(its)
                if form:
                    # The covariance's units follow the form; the writer picks
                    # the density that turns it into a flux from this.
                    res.raw[f"rand_uncer.form.{flux_name}"] = form

        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res
    except Exception as e:
        if failure == "skip":
            logger.error("RU failed (skip): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if failure == "warn":
            logger.warning("RU failed (warn): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        raise
