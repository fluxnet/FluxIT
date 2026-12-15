"""Per-slot diagnostic computation: summary statistics and binned spectra.

Produced during the onboard step alongside the daily Parquet files.  The
spectral assessment and configuration UI read these compact files instead of
raw high-frequency data.

This module contains pure computation functions with no store dependency.
I/O (Parquet read/write) is handled by the caller (onboard.py or UI).

Output files (written by onboard to ``<store_root>/diagnostics/``):
  summary.parquet  -- scalar stats, one row per averaging interval
  spectra.parquet  -- binned spectra & cospectra, one row per averaging interval
"""
from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import correlate, correlation_lags, csd, detrend, get_window, welch

from fluxit.columns import column_base, column_role_id, is_ambient_column
from fluxit.constants import KAPPA, G
from fluxit.lenschow_noise import (
    DEFAULT_FORM,
    TOO_FEW_MEASURED,
    LenschowFit,
    lenschow_fit,
    noise_se,
)
from fluxit.spectral_peaks import (
    MIN_MEASURED_SHARE,
    PeakSearch,
    find_narrow_peaks,
    welch_dof,
)
from fluxit.variables_taxonomy import get_var_type

logger = logging.getLogger("fluxit")

# Variable roles that receive the full spectral treatment (auto/cross spectra,
# ACF, CCF). Everything else — diagnostics like GA_DIAG, cell temperatures and
# pressures (get_var_type → "unknown"), radiation, PPFD — gets summary stats
# only. Role-based rather than a fixed list, so it tracks the actual EC system
# (CH4, N2O, ...).
_SPECTRAL_VAR_TYPES = frozenset({
    "velocity", "temperature", "gas_concentration",
    "co2_concentration", "h2o_concentration", "gas_density",
})


def spectral_columns(numeric_cols: list[str]) -> list[str]:
    """Subset of columns that get spectra/cospectra/ACF/CCF (science roles);
    diagnostics get summary statistics only. See ``_SPECTRAL_VAR_TYPES``.
    Ambient state (TA, PA, RH) is a temperature or a pressure by type but
    a slow mean by nature: never spectral."""
    return [c for c in numeric_cols
            if not is_ambient_column(c)
            and get_var_type(column_base(c)) in _SPECTRAL_VAR_TYPES]


# Schema versions -- increment when columns are added/changed.
CURRENT_SUMMARY_VERSION = 1
CURRENT_SPECTRA_VERSION = 1

N_SPECTRAL_BINS = 100
CCF_MAX_LAG_S = 20.0  # pre-compute CCF/ACF over +/-20 s
# Stored lag grid for the ACF/CCF display products (read by a UI).
# Two zones: full native resolution within ±CCF_DENSE_LAG_S — where a timelag
# peak must stay sharp enough to place by eye — then every CCF_SPARSE_STRIDE-th
# sample out to ±CCF_MAX_LAG_S, where the curve only needs to be legible on a
# plot. With float32 storage this shrinks the correlations directory ~9×
# (docs/evidence/2026-09-06-performance-notes.md §4); the *computation* is unchanged — the full grid is
# produced by the same FFTs and subsampled on the way out.
CCF_DENSE_LAG_S = 2.0
CCF_SPARSE_STRIDE = 8


def _corr_lag_keep(mlag: int, fs: float) -> np.ndarray:
    """0-based indices into the full −mlag…+mlag lag axis for the two-zone
    stored grid: every sample where |lag| ≤ CCF_DENSE_LAG_S, every
    CCF_SPARSE_STRIDE-th beyond. Symmetric, always contains lag 0, and keeps
    ±mlag itself whenever (mlag − dense) is a multiple of the stride."""
    dense = min(int(CCF_DENSE_LAG_S * fs), mlag)
    sparse = np.arange(dense + CCF_SPARSE_STRIDE, mlag + 1, CCF_SPARSE_STRIDE)
    lags = np.concatenate([-sparse[::-1], np.arange(-dense, dense + 1), sparse])
    return lags + mlag


@dataclass
class SpectralSettings:
    """Configurable parameters for spectral computation.

    Mapped from config keys ``onboarding.spectral.*``.
    Defaults produce smoothed Welch estimates suitable for general use.
    To match EddyPro, set ``nperseg_mode='full'`` and ``power_of_two=True``,
    and use EP's *tapering window* — NOT boxcar: EddyPro tapers every FFT
    (``tap_win``; the ICOS operational configs use ``window='hamming'``). Also
    match EP's bin count (``n_bins``, EP default 50). ep2fluxit translates all of
    these from the EP project automatically.

    Detrending of the time series is hardcoded to ``block`` (mean-
    preserving no-op) inside ``_run_onboarding_pipeline``; the FFT path
    additionally removes the slot mean immediately before each Welch
    call, so the spectra do not depend on a user choice.
    """
    n_bins: int = 100
    nperseg_mode: str = "welch"     # "welch" = N//8 segments, "full" = single FFT
    window: str = "hann"            # any scipy.signal window name
    power_of_two: bool = False      # truncate to 2^k before FFT
    flux_avrg_period_s: float = 1800.0  # nominal averaging period (seconds)
    # The Lenschow noise fit's form (lenschow_noise.FORMS); the reduction
    # takes it from the project's onboarding.noise_fit (fluxit-264).
    noise_fit: str = DEFAULT_FORM


# ──────────────────────────────────────────────────────────────────────
# Summary statistics
# ──────────────────────────────────────────────────────────────────────

#: The ``DataFrame.attrs`` key under which the reduction pipeline leaves
#: each column's measured-sample count (``finite_counts`` taken just before
#: ``interpolate_gaps``), for ``compute_slot_summary(measured_counts=...)``.
MEASURED_COUNTS_ATTR = "n_measured"


def finite_counts(df: pd.DataFrame) -> dict[str, int]:
    """Number of finite values in each numeric column of ``df``.

    Taken by the reduction just before ``interpolate_gaps``, it is how many
    samples of each column were measured and kept by the screening
    (diagnostics, thresholds, despiking) -- the count the interpolation
    then hides by filling the gaps between them.
    """
    out: dict[str, int] = {}
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan)
        out[col] = int(np.count_nonzero(np.isfinite(vals)))
    return out


#: The ``DataFrame.attrs`` key under which the reduction pipeline leaves
#: each column's mean over its measured samples (``measured_means``, taken
#: with the counts), for ``compute_slot_summary(measured_means=...)``.
MEASURED_MEANS_ATTR = "mean_measured"


def measured_means(df: pd.DataFrame) -> dict[str, float | None]:
    """Each numeric column's :func:`slot_mean` -- the mean of its finite
    samples, ``None`` with ten or fewer.

    Taken by the reduction with :func:`finite_counts`, just before
    ``interpolate_gaps``: the mean of the samples measured and kept by the
    screening, before any gap is filled (``raw.interpolate_gaps`` defaults
    to ``linear``, ``DEFAULT_METHOD`` in ``steps/raw/interpolate_gaps.py``;
    the EddyPro converter writes ``none``). The
    classing RH's EC half is formed from these (task 110).
    """
    out: dict[str, float | None] = {}
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        out[col] = slot_mean(pd.to_numeric(df[col], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan))
    return out


#: The ``DataFrame.attrs`` key under which the reduction pipeline leaves
#: each column's ``(minimum, maximum)`` over its measured samples
#: (``measured_extremes``, taken with the counts), for
#: ``compute_slot_summary(measured_extremes=...)`` (recipe 35).
MEASURED_EXTREMES_ATTR = "extremes_measured"


def measured_extremes(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Each numeric column's ``(minimum, maximum)`` over its finite samples,
    ``(nan, nan)`` with none.

    Taken by the reduction with :func:`finite_counts`, just before
    ``interpolate_gaps``: the extremes of the samples measured and kept by
    the screening (diagnostics, thresholds, despiking), in the sonic's own
    frame -- before the rotation, the detrending and the time-lag shift --
    which are the ones ``n_valid`` counts.
    """
    out: dict[str, tuple[float, float]] = {}
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        vals = vals[np.isfinite(vals)]
        out[col] = ((float(vals.min()), float(vals.max())) if vals.size
                    else (float("nan"), float("nan")))
    return out


def compute_slot_summary(
    df: pd.DataFrame,
    numeric_cols: list[str],
    *,
    timestamp: str,
    filename: str,
    file_id: str,
    measured_counts: dict[str, int] | None = None,
    measured_means: dict[str, float | None] | None = None,
    measured_extremes: dict[str, tuple[float, float]] | None = None,
    vid_map: dict[str, str] | None = None,
    T_col: str | None = None,
    P_col: str | None = None,
    h2o_col: str | None = None,
    qc_raw: dict[str, Any] | None = None,
    elevation_m: float | None = None,
    z: float | None = None,
    d: float | None = None,
    wind: dict[str, Any] | None = None,
    north_offset: float = 0.0,
) -> dict[str, Any]:
    """Compute per-slot scalar statistics for all numeric columns.

    Parameters
    ----------
    df : raw high-frequency DataFrame for one averaging interval
    numeric_cols : column names to compute stats for
    timestamp : start-of-interval timestamp string
    filename : original raw filename
    file_id : unique identifier tying back to parquet store
    measured_counts : each column's measured samples, counted before the
              gap interpolation (``finite_counts``; the reduction passes
              ``df.attrs[MEASURED_COUNTS_ATTR]``). Where given, it is the
              column's ``n_valid``: ``df`` itself holds the filled samples
              too, so its finite count says a gappy column is complete. The
              moments are still those of ``df`` -- the series the covariances,
              the spectra and the QC tests are computed from -- but NaN
              below two measured samples as below two values: interpolation
              stretches one sample over the slot, whose std is then 0, not a
              measurement. ``None``, or a column it lacks: ``df``'s count.
    measured_means : each column's mean over its measured samples, taken
              with the counts (``measured_means``; the reduction passes
              ``df.attrs[MEASURED_MEANS_ATTR]``). Where given, the classing
              RH's EC half (``rh``, ``rh_ec`` and the ``rh_ec_*`` means) is
              formed from them, as ``process`` averages its statistics, not
              from ``df``'s filled series; the ``mean_`` columns stay
              ``df``'s. ``None``, or a column it lacks: ``df``'s mean.
    measured_extremes : each column's ``(minimum, maximum)`` over its
              measured samples, taken with the counts (``measured_extremes``;
              the reduction passes ``df.attrs[MEASURED_EXTREMES_ATTR]``):
              the column's ``min_`` and ``max_``. ``None``, or a column it
              lacks: ``df``'s own finite extremes.
    vid_map : optional mapping from VID base name (e.g. "U", "W",
              "T_SONIC", "CO2_MIXING_RATIO") to actual column name in
              the DataFrame.  Used to identify wind components and
              scalar columns for covariance computation.
    wind : pre-rotation wind result from ``compute_wind_direction``
              (``WD``, ``WD_SIGMA``). Required whenever ``df`` has been through
              a coordinate rotation -- see ``_add_wind_derived``. ``None`` means
              ``df`` is pre-rotation and the direction is computed from it.
    north_offset : degrees to add to a direction computed from ``df`` to make it
              geographic. Ignored when ``wind`` is given (the offset is already
              in it).
    T_col : column name for temperature [K] (for RH estimation).
    P_col : column name for pressure [Pa] (for RH estimation).
    h2o_col : column name for H2O mixing ratio [mol/mol] (for RH estimation).

    Returns
    -------
    Dict of column_name -> value, ready to become one row in summary.parquet.
    Per column: ``mean_``, ``std_``, ``median_``, ``skew_``, ``kurt_``;
    ``min_`` and ``max_``, the lowest and highest of the samples ``n_valid_``
    counts (in the reduction: screened and despiked, in the sonic's own
    frame, before the gap fill, the rotation and the time-lag shift), NaN
    with none; ``n_valid_`` and ``n_total_``. From ``qc_raw``, for each
    column the despiker ran on, ``spikes_``: the samples it replaced or
    removed (recipe 52).
    """
    row: dict[str, Any] = {
        "file_id": file_id,
        "timestamp": pd.Timestamp(timestamp),
        "filename": filename,
    }

    # Pre-extract arrays.  Caller is responsible for invoking this on
    # un-detrended data so absolute mean/min/max are physical.
    arrays: dict[str, np.ndarray] = {}
    for col in numeric_cols:
        arrays[col] = df[col].values.astype(float)

    # ── Per-column descriptive statistics ──
    for col in numeric_cols:
        vals = arrays[col]
        finite = vals[np.isfinite(vals)]
        n_valid = len(finite)
        n_total = len(vals)
        if measured_counts is not None and col in measured_counts:
            n_valid = int(measured_counts[col])

        if min(n_valid, len(finite)) >= 2:
            row[f"mean_{col}"] = float(np.mean(finite))
            row[f"std_{col}"] = float(np.std(finite, ddof=1))
            row[f"median_{col}"] = float(np.median(finite))
            row[f"skew_{col}"] = float(pd.Series(finite).skew())
            row[f"kurt_{col}"] = float(pd.Series(finite).kurtosis())
        else:
            row[f"mean_{col}"] = np.nan
            row[f"std_{col}"] = np.nan
            row[f"median_{col}"] = np.nan
            row[f"skew_{col}"] = np.nan
            row[f"kurt_{col}"] = np.nan

        # The extremes of the samples n_valid counts (recipe 35): in the
        # reduction, those measured and kept by the screening, before the gap
        # fill, the rotation and the time-lag shift. One measured sample is
        # its own minimum and maximum.
        if measured_extremes is not None and col in measured_extremes:
            lo, hi = measured_extremes[col]
        elif min(n_valid, len(finite)) >= 1:
            lo, hi = float(np.min(finite)), float(np.max(finite))
        else:
            lo = hi = np.nan
        row[f"min_{col}"] = float(lo)
        row[f"max_{col}"] = float(hi)

        row[f"n_valid_{col}"] = n_valid
        row[f"n_total_{col}"] = n_total

    # ── Derived wind columns ──
    # z arrives as {sa_handle: height_m} (SlotContext.z), NOT a scalar — pick the
    # anemometer used for the wind/stability computation (the W column's handle),
    # or the sole entry; also accept a bare scalar. (Passing the dict straight to
    # float() is what silently reduced the stored (z-d)/L back to 1/L.)
    z_scalar = None
    if isinstance(z, dict):
        w_col = (vid_map or {}).get("W")
        handle = w_col.split("@", 1)[1] if (w_col and "@" in w_col) else None
        if handle is not None and handle in z:
            z_scalar = z[handle]
        elif len(z) == 1:
            z_scalar = next(iter(z.values()))
    elif z is not None:
        z_scalar = z
    z_minus_d = None
    if z_scalar is not None:
        try:
            z_minus_d = float(z_scalar) - float(d if d is not None else 0.0)
        except (TypeError, ValueError):
            z_minus_d = None
    _add_wind_derived(arrays, numeric_cols, row, vid_map, z_minus_d=z_minus_d,
                      wind=wind, north_offset=north_offset)

    # ── Raw covariances (w' x scalar') ──
    _add_covariances(arrays, row, vid_map)

    # ── Structural QC: HF5 exceedance rate per variable ──
    _add_hf5(arrays, numeric_cols, row)

    # ── Persist ITC / M98 from the post-timelag QC battery ──
    _add_qc_persisted(row, qc_raw)

    # ── Persist what the timelag step found per gas column ──
    _add_timelag_persisted(row, qc_raw)

    # ── Persist each instrument's diagnostic drops (recipe 47) ──
    _add_diag_counts(row, qc_raw)

    # ── Persist each column's spike count (recipe 52) ──
    _add_spike_counts(row, qc_raw)

    # ── RH estimation ──
    _add_rh(arrays, row, T_col, P_col, h2o_col, elevation_m=elevation_m,
            measured_means=measured_means)

    return row


def obukhov_stability_zL(wt_cov: float, t_mean: float, ustar: float,
                         z_minus_d: float | None) -> float:
    """Monin–Obukhov stability ``(z-d)/L`` from the kinematic buoyancy flux.

    ``L = -(u*³ · T̄) / (κ g · cov(w,T))``. Returns ``(z-d)/L`` when ``z_minus_d``
    is given (> 0), else the bare ``1/L`` as a fallback (sign-preserving, so
    sign-only consumers such as the Ibrom fit are unaffected). ``NaN`` when the
    inputs can't form a meaningful ``L``.

    This is the single canonical implementation; the unmaintained UI PoC carries
    its own copy (``ui/preagg.py``), which should call this once it is revisited
    (moot when the PoC is removed).
    """
    kappa, g = KAPPA, G
    if not (ustar > 0.01 and abs(wt_cov) > 1e-6 and t_mean > 0):
        return np.nan
    L = -(ustar ** 3 * t_mean) / (kappa * g * wt_cov)
    if abs(L) <= 0.01:
        return np.nan
    if z_minus_d is not None and z_minus_d > 0:
        return z_minus_d / L
    return 1.0 / L


def _add_unrotated_wind(row: dict[str, Any], wind: dict[str, Any] | None) -> None:
    """The run-mean wind vector in the sonic frame before any rotation, as
    ``wind_{u,v,w}_unrot``. This is what the planar-fit assessment fits a
    plane to (``fluxit assess planar-fit``), so it has to be the pre-rotation
    vector: after a double rotation mean v and w are zero by construction."""
    for axis in ("U", "V", "W"):
        val = (wind or {}).get(f"{axis}_UNROT")
        try:
            row[f"wind_{axis.lower()}_unrot"] = float(val) if val is not None else np.nan
        except (TypeError, ValueError):
            row[f"wind_{axis.lower()}_unrot"] = np.nan


def _add_wind_derived(
    arrays: dict[str, np.ndarray],
    numeric_cols: list[str],
    row: dict[str, Any],
    vid_map: dict[str, str] | None = None,
    z_minus_d: float | None = None,
    wind: dict[str, Any] | None = None,
    north_offset: float = 0.0,
) -> None:
    """Add wind_direction, wind_speed, friction_velocity, stability.

    **Wind direction has to come from before the coordinate rotation.** Double
    rotation aligns *u* with the mean wind and drives mean *v* to zero, so a
    direction derived from rotated components is ``atan2(-0, -U)`` -- 180
    degrees for every slot, carrying no information at all. That is what this
    function used to report.

    ``wind`` carries the pre-rotation result computed by
    ``steps.raw.compute_wind_direction`` (angular mean of the per-sample
    directions with the north offset applied, and the Yamartino standard
    deviation). Pass it whenever the arrays have been through a rotation. If it
    is passed but empty, the direction is reported as missing rather than
    fabricated from rotated components.

    Pass ``wind=None`` only when ``arrays`` are genuinely pre-rotation -- the
    UI's per-file summaries read raw files directly and are in that position.
    ``north_offset`` then converts the sonic-frame direction to geographic, and
    defaults to 0 (i.e. sonic frame) when the caller has no metadata.

    Friction velocity and stability are *correctly* derived from the rotated
    arrays and are computed here in either case.
    """
    from fluxit.steps.raw.compute_wind_direction import _angular_mean_wd, wrap360
    upper_map = {c.upper(): c for c in numeric_cols}

    if vid_map:
        u_col = vid_map.get("U")
        v_col = vid_map.get("V")
        w_col = vid_map.get("W")
    else:
        u_col = upper_map.get("U")
        v_col = upper_map.get("V")
        w_col = upper_map.get("W")

    if not all((u_col, v_col, w_col)):
        row["wind_direction"] = np.nan
        row["wind_direction_sigma"] = np.nan
        row["wind_speed"] = np.nan
        row["friction_velocity"] = np.nan
        row["stability"] = np.nan
        _add_unrotated_wind(row, None)
        return

    u = arrays.get(u_col)
    v = arrays.get(v_col)
    w = arrays.get(w_col)
    if u is None or v is None or w is None:
        row["wind_direction"] = np.nan
        row["wind_direction_sigma"] = np.nan
        row["wind_speed"] = np.nan
        row["friction_velocity"] = np.nan
        row["stability"] = np.nan
        _add_unrotated_wind(row, None)
        return

    u_fin = u[np.isfinite(u)]
    v_fin = v[np.isfinite(v)]
    w_fin = w[np.isfinite(w)]

    if len(u_fin) < 10 or len(v_fin) < 10 or len(w_fin) < 10:
        row["wind_direction"] = np.nan
        row["wind_direction_sigma"] = np.nan
        row["wind_speed"] = np.nan
        row["friction_velocity"] = np.nan
        row["stability"] = np.nan
        _add_unrotated_wind(row, None)
        return

    mean_u = float(np.mean(u_fin))
    mean_v = float(np.mean(v_fin))

    # ── Wind direction (meteorological FROM, geographic) ──
    if wind is not None:
        # Computed before rotation by the pipeline; anything else derived from
        # these arrays would be an artefact of the rotation.
        wd = wind.get("WD")
        wd_sigma = wind.get("WD_SIGMA")
        row["wind_direction"] = float(wd) if wd is not None else np.nan
        row["wind_direction_sigma"] = (float(wd_sigma) if wd_sigma is not None
                                       else np.nan)
        _add_unrotated_wind(row, wind)
    else:
        # Caller asserts these arrays are pre-rotation.
        wd, wd_sigma = _angular_mean_wd(u_fin, v_fin)
        row["wind_direction"] = (wrap360(wd + north_offset)
                                 if wd is not None else np.nan)
        row["wind_direction_sigma"] = (wd_sigma if wd_sigma is not None
                                       else np.nan)
        # Pre-rotation by the caller's assertion: the means are the vector.
        _add_unrotated_wind(row, {"U_UNROT": mean_u, "V_UNROT": mean_v,
                                  "W_UNROT": float(np.mean(w_fin))})

    # Mean wind speed. Unlike the direction this survives the rotation -- it is
    # the magnitude of the mean wind vector either way -- and is computed from
    # the same components as the flux pipeline's WS, so the two agree.
    row["wind_speed"] = float(np.sqrt(mean_u**2 + mean_v**2))

    # Friction velocity: u* = (u'w'^2 + v'w'^2)^(1/4)
    n = min(len(u), len(v), len(w))
    u_n, v_n, w_n = u[:n], v[:n], w[:n]
    mask = np.isfinite(u_n) & np.isfinite(v_n) & np.isfinite(w_n)
    if mask.sum() < 10:
        row["friction_velocity"] = np.nan
        row["stability"] = np.nan
        _add_unrotated_wind(row, None)
        return

    u_m, v_m, w_m = u_n[mask], v_n[mask], w_n[mask]
    uw_cov = float(np.mean((u_m - np.mean(u_m)) * (w_m - np.mean(w_m))))
    vw_cov = float(np.mean((v_m - np.mean(v_m)) * (w_m - np.mean(w_m))))
    row["friction_velocity"] = float((uw_cov**2 + vw_cov**2) ** 0.25)

    # Stability parameter (z-d)/L -- needs T_SONIC for buoyancy flux
    t_col = None
    if vid_map:
        t_col = vid_map.get("T_SONIC") or vid_map.get("TS")
    if t_col is None:
        upper_map = {c.upper(): c for c in arrays}
        t_col = upper_map.get("T_SONIC") or upper_map.get("TS")

    if t_col is not None and t_col in arrays:
        t = arrays[t_col]
        nt = min(n, len(t))
        w_t = w[:nt]
        t_t = t[:nt]
        mask_t = np.isfinite(w_t) & np.isfinite(t_t)
        if mask_t.sum() >= 10:
            w_mt, t_mt = w_t[mask_t], t_t[mask_t]
            wt_cov = float(np.mean((w_mt - np.mean(w_mt)) * (t_mt - np.mean(t_mt))))
            t_mean = float(np.mean(t_mt))
            ustar = row["friction_velocity"]
            # Store the real (z-d)/L when z-d is available (passed from the
            # slot's resolved metadata); the store carries z and d so there is
            # no reason to keep a diminished 1/L under the name "stability".
            row["stability"] = obukhov_stability_zL(
                wt_cov, t_mean, ustar, z_minus_d)
        else:
            row["stability"] = np.nan
    else:
        row["stability"] = np.nan


def _add_covariances(
    arrays: dict[str, np.ndarray],
    row: dict[str, Any],
    vid_map: dict[str, str] | None = None,
) -> None:
    """Add raw covariances cov_w_{col} and variances var_{col} for the
    scalars paired with W, and var_{col} for the wind components (recipe
    v8), so spectral normalisation never has to square a std."""
    if vid_map is None:
        return

    # Wind components: variance over their own finite samples.
    for key in ("U", "V", "W"):
        col = vid_map.get(key)
        if col is not None and col in arrays:
            v = arrays[col][np.isfinite(arrays[col])]
            if v.size > 10:
                row[f"var_{col}"] = float(np.var(v, ddof=1))

    w_col = vid_map.get("W")
    if w_col is None or w_col not in arrays:
        return

    w = arrays[w_col]
    w_mean = np.nanmean(w)
    w_prime = w - w_mean

    # Scalar columns to pair with W: sonic temperature and every gas the
    # species registry knows, in any concentration form (recipe v8; the list
    # used to be hardcoded and left out N2O, NH3 and the rest), of every
    # analyser: two analysers measuring one form store two columns of that
    # name, and the one ``vid_map`` names is only the last (fluxit-118) --
    # the spectral assessment asks for its analyser's.
    from fluxit.columns import column_base
    from fluxit.species import parse_species_form

    def _is_gas(col: str) -> bool:
        species, form = parse_species_form(column_base(col))
        return bool(species) and form in {"MR", "MF", "MD"}

    scalar_cols = [vid_map.get("T_SONIC"), vid_map.get("TS")] + sorted(
        c for c in arrays if _is_gas(c))

    seen_cols: set[str] = set()
    for col in scalar_cols:
        if col is None or col not in arrays or col in seen_cols:
            continue
        seen_cols.add(col)

        s = arrays[col]
        if not np.isfinite(s).any():
            # No finite sample: the mask below would be empty anyway, and
            # np.nanmean would only warn "Mean of empty slice".
            continue
        s_prime = s - np.nanmean(s)
        mask = np.isfinite(w_prime) & np.isfinite(s_prime)
        if mask.sum() > 10:
            row[f"cov_w_{col}"] = float(np.mean(w_prime[mask] * s_prime[mask]))
            row[f"var_{col}"] = float(np.var(s[mask], ddof=1))


def _add_qc_persisted(row: dict[str, Any], qc_raw: dict[str, Any] | None) -> None:
    """Copy ITC and M98 statistics from the post-timelag QC battery into
    the summary row. Keys are emitted as ``qc_itc_{w,u,t}`` and
    ``qc_m98_{H,FC,LE,TAU}`` so that assess-time filters can build a
    Mauder–Foken-style composite without rerunning the QC battery."""
    if not qc_raw:
        return
    for key, val in qc_raw.items():
        parts = key.split(".", 2)
        if len(parts) != 3 or parts[0] != "qc":
            continue
        test, suffix = parts[1], parts[2]
        if test not in {"itc", "m98"}:
            continue
        unwrapped = val.magnitude if hasattr(val, "magnitude") else val
        try:
            row[f"qc_{test}_{suffix}"] = float(unwrapped)
        except (TypeError, ValueError):
            row[f"qc_{test}_{suffix}"] = float("nan")


def _add_diag_counts(row: dict[str, Any], qc_raw: dict[str, Any] | None) -> None:
    """Copy each instrument's diagnostic drops into the summary row, under
    the name the screening gives them, ``nrex.diag.<handle>``: the records
    of the slot its diagnostic rule flagged, 0 where it flagged none. The
    slot's records are ``n_total_<col>`` of any of its columns. An
    instrument no rule screens has no key, so its column is empty."""
    if not qc_raw:
        return
    for key, val in qc_raw.items():
        if not key.startswith("nrex.diag."):
            continue
        unwrapped = val.magnitude if hasattr(val, "magnitude") else val
        row[key] = int(unwrapped)


def _add_spike_counts(row: dict[str, Any], qc_raw: dict[str, Any] | None) -> None:
    """Copy each despiked column's spike count into the summary row as
    ``spikes_<col>`` (``despike_raw_data.spike_counts``): the samples of the
    slot the despiker replaced or removed, 0 where it found none. A column
    the despiker did not run on has no key, so its column is empty."""
    from fluxit.steps.raw.despike_raw_data import SPIKES_PREFIX
    if not qc_raw:
        return
    for key, val in qc_raw.items():
        if not key.startswith(SPIKES_PREFIX):
            continue
        unwrapped = val.magnitude if hasattr(val, "magnitude") else val
        row[key] = int(unwrapped)


def _add_hf5(
    arrays: dict[str, np.ndarray],
    numeric_cols: list[str],
    row: dict[str, Any],
) -> None:
    """Add HF5 exceedance rate (% of fluctuations > 5*sigma) per variable."""
    for col in numeric_cols:
        arr = arrays[col]
        if np.count_nonzero(np.isfinite(arr)) < 2:
            # Fewer than two finite samples give no finite sigma, so the rate
            # is skipped below anyway; numpy would only warn on the way.
            continue
        fluct = arr - np.nanmean(arr)
        sigma = np.nanstd(fluct, ddof=1)
        if not (np.isfinite(sigma) and sigma > 0):
            continue
        valid = np.isfinite(fluct)
        n = int(valid.sum())
        if n > 0:
            hf5 = float(
                np.count_nonzero(np.abs(fluct[valid]) > 5.0 * sigma) / n * 100.0
            )
            row[f"qc_hf5_{col}"] = hf5


def _add_rh(
    arrays: dict[str, np.ndarray],
    row: dict[str, Any],
    T_col: str | None,
    P_col: str | None,
    h2o_col: str | None,
    elevation_m: float | None = None,
    measured_means: dict[str, float | None] | None = None,
) -> None:
    """The slot's classing RH from its EC means, into ``row["rh"]`` (NaN
    where there is none), and the dry-air molar density thermodynamics
    would form from the same air, into ``row["dry_air_molar_density"]``
    with its inputs' sources (:func:`ec_dry_air_density_sourced`,
    fluxit-172).

    ``ec_classing_rh`` of the slot means (``slot_mean``) of the H2O column,
    the sonic temperature, the pressure column and the EC system's air
    temperature (task 101): the EC half of ``classing_rh``, under the
    default pressure formula and tolerance, the TA judged alone, and
    without the biomet PA and TA, which a slot reduced alone does not have. Its
    biomet half is applied afterwards, by
    ``reduce._overlay_biomet_on_summary``, once the reduction has the
    store's biomet, and ``reduce._apply_rh_day_check`` redoes the EC half
    from the means kept here under the project's pressure chain (task 097). A raw-file RH column is never read: it may be a cell's,
    not the air's (Grey, 10 Nov; fluxit-083). Cell pressure (PRESS_CELL) is
    never the pressure either -- it is below ambient and would underestimate
    the vapour partial pressure.

    Each mean is ``measured_means[col]`` where that names the column: the
    mean of the samples measured and kept, before the reduction's gap
    interpolation (task 110). The slot statistics ``process`` forms
    ``RH_USED`` from average those samples, and the interpolation's fill is
    not air: on sj-0707 a 2,810-sample gap filled linearly put the H2O mean
    15.6 % low and ``rh_ec`` 8.5 points under ``RH_USED``.
    """
    rh = None
    ta_source = ""
    h2o = form = ts = pa = None
    ta_name, ta = None, None

    def mean_of(col: str | None) -> float | None:
        if not col:
            return None
        if measured_means is not None and col in measured_means:
            return measured_means[col]
        return slot_mean(arrays.get(col))

    dry_air = (np.nan, "", "", "")
    if T_col:
        # The sonic's air state, kept with or without an H2O column: the
        # dry-air molar density is formed from it either way (fluxit-172).
        from fluxit.species import parse_species_form
        from fluxit.steps.flux.thermodynamics import _find_stat_item
        h2o = mean_of(h2o_col)
        form = parse_species_form(column_base(h2o_col))[1] if h2o_col else None
        ts = mean_of(T_col)
        pa = mean_of(P_col)
        # The EC system's air temperature thermodynamics would take (task
        # 101): the first with a slot mean, the sonic's instrument's first.
        sonic_id = column_role_id(T_col)
        means = {c: mean_of(c) for c in arrays
                 if column_base(c) in ("TA", "T_AIR", "AIR_TEMPERATURE")}
        ta_name, ta = _find_stat_item({c: v for c, v in means.items() if v is not None},
                                      ["TA", "T_AIR", "AIR_TEMPERATURE"], sonic_id,
                                      finite=True)
        ec_ta = {ta_name: ta} if ta_name else None
        if h2o_col:
            rh, ta_source = ec_classing_rh_sourced(
                h2o_mean=h2o, h2o_form=form, t_sonic_k=ts, p_pa=pa, elevation_m=elevation_m,
                ec_ta=ec_ta, sonic_id=sonic_id)
        # The density a slot reduced alone forms, without the biomet and the
        # run's verdicts: reduce._apply_rh_day_check redoes it with them.
        dry_air = ec_dry_air_density_sourced(
            h2o_mean=h2o, h2o_form=form, t_sonic_k=ts, p_pa=pa, elevation_m=elevation_m,
            ec_ta=ec_ta, sonic_id=sonic_id)
    row["rh"] = rh if rh is not None else np.nan
    # The EC half kept on its own: the reduction redoes ``rh`` over the whole
    # summary once the biomet RH's days are judged (reduce._apply_rh_day_check).
    row["rh_ec"] = row["rh"]
    # ... and its inputs, for the reduction to redo the EC half where the
    # whole run keeps its barometer against the declared elevation, which a
    # slot reduced alone cannot know (task 092).
    row["rh_ec_h2o"] = h2o if h2o is not None else np.nan
    row["rh_ec_form"] = form or ""
    row["rh_ec_ts"] = ts if ts is not None else np.nan
    row["rh_ec_pa"] = pa if pa is not None else np.nan
    # ... and the EC air temperature it took, with its column, which names
    # the day verdict the post-merge pass looks up (``ec:<column>``).
    row["rh_ec_ta"] = float(ta) if ta is not None else np.nan
    row["rh_ec_ta_col"] = ta_name or ""
    # ... and the air temperature it actually took, as thermodynamics'
    # TA_USED_SOURCE names it (task 107): a probe the slot check rejects
    # still stands in rh_ec_ta_col, while rh_ec is the sonic's.
    row["rh_ec_ta_source"] = ta_source
    # The dry-air molar density thermodynamics would form from this air
    # (mol m-3) and where its pressure, air temperature and water vapour
    # came from (fluxit-172).
    for col, value in zip(DRY_AIR_COLUMNS, dry_air):
        row[col] = value


def _ec_rh(h2o, h2o_form: str | None, *, pa, t_sonic_k=None, ta_k=None) -> float | None:
    """RH [%] from ``thermodynamics.ec_humidity``'s ``(e, T)``, as the
    driver forms it, ``100 e / es(T)`` clipped to 0-100; None where that
    gives no humidity (task 105)."""
    from fluxit.steps.flux.thermodynamics import ec_humidity, saturation_vapour_pressure
    hum = ec_humidity(h2o, h2o_form, pa=pa, t_sonic_k=t_sonic_k, ta_k=ta_k)
    if hum is None:
        return None
    e, t = hum
    e_sat = saturation_vapour_pressure(t)
    if not e_sat > 0:
        return None
    return float(np.clip(100.0 * e / e_sat, 0.0, 100.0))


def rh_from_means(h2o_mr: float, T_K: float, P_Pa: float) -> float | None:
    """RH [%] from a slot's mean H2O mixing ratio [mol/mol], sonic
    temperature [K] and atmospheric pressure [Pa], where the slot's air
    temperature is the sonic; None if any is non-positive.

    The air temperature is the sonic corrected for humidity as
    thermodynamics corrects it, with the specific humidity
    (``thermodynamics.ec_humidity``, task 105; it took the mass mixing ratio
    before, 0.02 K warmer at 20 mmol/mol). The EC estimate behind
    ``classing_rh``, the one RH a slot is classed and corrected by.
    """
    if not (h2o_mr > 0 and T_K > 0 and P_Pa > 0):
        return None
    return _ec_rh(h2o_mr, "MR", pa=P_Pa, t_sonic_k=T_K)


def rh_at_air_temperature(h2o_mean: float, h2o_form: str | None, ta_k: float,
                          p_pa: float) -> float | None:
    """RH [%] at a measured air temperature ``ta_k`` [K] (a biomet or EC
    TA, not the sonic), as thermodynamics forms it there: ``e`` is the H2O
    mole fraction times the pressure ``p_pa`` [Pa] -- ``MR / (1 + MR)``,
    ``MF``, or a molar density's ``MD R TA / P`` -- over ``es(TA)``
    (``thermodynamics.ec_humidity``), clipped to 0-100. None where the H2O
    is not a humidity (mole fraction not in (0, 1)) or the form is
    unknown."""
    return _ec_rh(h2o_mean, h2o_form, pa=p_pa, ta_k=ta_k)


#: Where a slot's classing RH came from (``classing_rh``): a biomet RH used
#: for thermodynamics, the slot's EC means, or nowhere.
CLASSING_RH_BIOMET = "biomet"
CLASSING_RH_EC = "ec_means"
CLASSING_RH_UNAVAILABLE = "unavailable"

#: A slot mean needs more finite samples than this.
_SLOT_MEAN_MIN_SAMPLES = 10


def slot_mean(values) -> float | None:
    """The mean of a slot's finite samples, or ``None`` with ten or fewer
    (or no column). Each of ``classing_rh``'s inputs is averaged on its own,
    as the slot statistics (``res.st``) average them."""
    if values is None:
        return None
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size <= _SLOT_MEAN_MIN_SAMPLES:
        return None
    return float(finite.mean())


def biomet_classing_rh(cfg, bm) -> float | None:
    """The slot's biomet RH [%] where thermodynamics uses biomet RH
    (``biomet.use_for_td.RH``, then ``biomet.use_for_td``, default true) and
    it is in range (0 < RH < 150); else ``None``. The biomet variable is the
    one thermodynamics takes (``[biomet.thermodynamics] RH``, then ``RH``,
    then the first finite ``RH_*``). A biomet RH that failed its day
    against the analyser (``plausibility.rh_day_failed``, task 090) is
    ``None`` too, as thermodynamics takes it as missing."""
    from fluxit.plausibility import rh_day_failed
    name, v = biomet_classing_rh_named(cfg, bm)
    if v is None or rh_day_failed(cfg, name):
        return None
    return v


def biomet_classing_rh_named(cfg, bm) -> tuple[str | None, float | None]:
    """:func:`biomet_classing_rh` before the day test: ``(the biomet
    variable, its RH %)``, ``(name or None, None)`` where it is not used or
    not in range."""
    if not bm or not isinstance(bm, dict):
        return None, None
    from fluxit.steps.flux.thermodynamics import (
        _mag,
        _resolve_biomet_item,
        _use_biomet_for_td,
    )
    cfg = cfg or {}
    if not _use_biomet_for_td(cfg, "RH"):
        return None, None
    name, raw = _resolve_biomet_item(cfg, bm, "RH")
    v = _mag(raw, "percent")
    if v is None or not math.isfinite(v) or not 0.0 < v < 150.0:
        return name, None
    return name, float(v)


def ec_classing_rh(*, h2o_mean: float | None, h2o_form: str | None,
                   t_sonic_k: float | None, p_pa,
                   elevation_m=None, cfg=None, bm: dict | None = None,
                   ec_ta: dict | None = None, sonic_id: str | None = None) -> float | None:
    """RH [%] from a slot's means: its H2O mean in its form (``MR``, ``MF``
    or ``MD``), its sonic temperature [K] and its pressure [Pa]; ``None``
    where the H2O or sonic mean is missing or the H2O is not positive.

    The air temperature is thermodynamics' own too,
    ``thermodynamics.slot_air_temperature`` under ``cfg`` (task 101): the
    biomet TA thermodynamics takes from ``bm``, else the EC system's from
    ``ec_ta`` (slot means by column, ``TA``/``T_AIR``/``AIR_TEMPERATURE``,
    instrument ``sonic_id``'s first), each judged against the sonic by its
    day's verdict in ``cfg`` or alone; there RH is ``e / es(TA)`` with
    ``e`` the H2O mole fraction times the pressure (a molar density's at
    TA), as thermodynamics forms it. Where it is the sonic, as follows.

    The pressure is thermodynamics' own, ``thermodynamics.slot_pressure``
    under ``cfg`` (task 097): the biomet PA thermodynamics takes from ``bm``
    where it is plausible, else the EC PA ``p_pa`` (one mean, or a list in
    order of preference) where it is plausible, else the pressure at the
    elevation by the project's formula (``flux_computation.
    barometric_pressure_formula``, ISA by default), else 101325 Pa -- each
    judged, and the fallback taken, at the elevation the run's barometer
    implies where the run kept it against the declared one (``cfg``'s slot
    checks, tasks 088 and 092). Where the air temperature is the sonic, the
    vapour pressure and the humidity-corrected sonic are thermodynamics' own
    too (``thermodynamics.ec_humidity``, task 105): ``e`` is the mole
    fraction times the pressure -- ``MR / (1 + MR)`` (task 085: an MF taken
    as the MR read RH about 1 % low at 10 mmol/mol), ``MF``, or an open
    path's ``MD R T / P`` at the corrected ``T`` (task 107) -- and ``T = T_s
    / (1 + 0.51 q)`` with the specific humidity ``q``. A mole fraction of 1
    or more is no humidity.
    """
    return ec_classing_rh_sourced(h2o_mean=h2o_mean, h2o_form=h2o_form, t_sonic_k=t_sonic_k,
                                  p_pa=p_pa, elevation_m=elevation_m, cfg=cfg, bm=bm,
                                  ec_ta=ec_ta, sonic_id=sonic_id)[0]


def ec_classing_rh_sourced(*, h2o_mean: float | None, h2o_form: str | None,
                           t_sonic_k: float | None, p_pa,
                           elevation_m=None, cfg=None, bm: dict | None = None,
                           ec_ta: dict | None = None, sonic_id: str | None = None
                           ) -> tuple[float | None, str]:
    """:func:`ec_classing_rh` with the air temperature it took, as
    ``(rh, ta_source)``: ``ta_source`` is thermodynamics' ``TA_USED_SOURCE``
    for that temperature (``thermodynamics.slot_air_temperature``:
    ``biomet``, ``ec``, ``sonic``, ``sonic:ec_implausible``,
    ``ec:day_<verdict>``, ...), ``""`` where there is no RH (task 107: the
    summary's ``rh_ec_ta_source``; ``rh_ec_ta_col`` names the probe the
    reduction saw, taken or not)."""
    rh, ta_source, _pa_source = _ec_classing_rh_full(
        h2o_mean=h2o_mean, h2o_form=h2o_form, t_sonic_k=t_sonic_k, p_pa=p_pa,
        elevation_m=elevation_m, cfg=cfg, bm=bm, ec_ta=ec_ta, sonic_id=sonic_id)
    return rh, ta_source


def _ec_classing_rh_full(*, h2o_mean, h2o_form, t_sonic_k, p_pa, elevation_m=None,
                         cfg=None, bm=None, ec_ta=None, sonic_id=None
                         ) -> tuple[float | None, str, str]:
    """:func:`ec_classing_rh_sourced` with the pressure it took too, as
    ``(rh, ta_source, pa_source)``: ``pa_source`` is thermodynamics'
    ``PA_SOURCE_*`` (``thermodynamics.slot_pressure``), ``""`` where there
    is no RH (fluxit-120: the summary's ``rh_ec_pa_source``)."""
    if h2o_mean is None or t_sonic_k is None:
        return None, "", ""
    if not (math.isfinite(h2o_mean) and math.isfinite(t_sonic_k)):
        return None, "", ""
    from fluxit.steps.flux.thermodynamics import (
        TA_SOURCE_SONIC,
        _mag,
        slot_air_temperature,
        slot_pressure,
    )
    p_pa, pa_source = slot_pressure(cfg, elevation=elevation_m, bm=bm, ec_pa=p_pa)
    st = {**(ec_ta or {}), "T_SONIC": float(t_sonic_k)}
    ta, ta_source, from_sonic = slot_air_temperature(
        cfg, bm=bm, st=st, sonic_id=sonic_id,
        h2o=float(h2o_mean) if h2o_mean > 0 else None, h2o_form=h2o_form, pa=p_pa)
    ta_k = None if from_sonic else _mag(ta, "K")
    if ta_k is not None and math.isfinite(ta_k) and ta_k > 0:
        rh = rh_at_air_temperature(h2o_mean, h2o_form, ta_k, float(p_pa))
        return (rh, ta_source, pa_source) if rh is not None else (None, "", "")
    if not h2o_mean > 0:
        return None, "", ""
    rh = _ec_rh(float(h2o_mean), h2o_form, pa=float(p_pa), t_sonic_k=float(t_sonic_k))
    if rh is None:
        return None, "", ""
    return rh, (ta_source if from_sonic else TA_SOURCE_SONIC), pa_source


#: ``dry_air_h2o_source``: the vapour pressure of the summary's
#: ``dry_air_molar_density`` came from a biomet RH, from the EC system's H2O
#: mean, or from none (the air taken as dry, thermodynamics'
#: ``AIR_DENSITY_DRY_AIR``).
DRY_AIR_H2O_BIOMET = "biomet"
DRY_AIR_H2O_EC = "ec"
DRY_AIR_H2O_NONE = "dry_air"

#: The summary columns of the dry-air molar density and its inputs' sources
#: (fluxit-172).
DRY_AIR_COLUMNS = ("dry_air_molar_density", "dry_air_pa_source", "dry_air_ta_source",
                   "dry_air_h2o_source")


def ec_dry_air_density_sourced(*, h2o_mean, h2o_form, t_sonic_k, p_pa, elevation_m=None,
                               cfg=None, bm=None, ec_ta=None, sonic_id=None, rh_pct=None
                               ) -> tuple[float, str, str, str]:
    """The slot's dry-air molar density (mol m-3) as thermodynamics forms it
    (``thermodynamics.dry_air_molar_density``, the driver's ``RHO_DRY``),
    with where each input came from: ``(density, pa_source, ta_source,
    h2o_source)`` (fluxit-172).

    The air state is the classing RH's (:func:`_ec_classing_rh_full`): the
    pressure ``thermodynamics.slot_pressure`` takes (``bm``'s PA, else the
    EC system's ``p_pa``, else the elevation's; ``PA_SOURCE_*``), the air
    temperature ``slot_air_temperature`` takes (``bm``'s TA, else the EC
    system's in ``ec_ta``, else the sonic corrected for humidity;
    ``TA_USED_SOURCE``), and the water vapour of ``rh_pct`` where a biomet
    RH is taken, else of the H2O mean where it is a humidity (``DRY_AIR_H2O_*``).
    ``(nan, "", "", "")`` where there is no sonic mean or no density."""
    from fluxit.steps.flux.thermodynamics import (
        _mag,
        dry_air_molar_density,
        slot_air_temperature,
        slot_pressure,
    )
    none = (math.nan, "", "", "")
    if t_sonic_k is None or not math.isfinite(t_sonic_k):
        return none
    humid = h2o_mean is not None and math.isfinite(h2o_mean) and h2o_mean > 0
    p_pa, pa_source = slot_pressure(cfg, elevation=elevation_m, bm=bm, ec_pa=p_pa)
    st = {**(ec_ta or {}), "T_SONIC": float(t_sonic_k)}
    ta, ta_source, from_sonic = slot_air_temperature(
        cfg, bm=bm, st=st, sonic_id=sonic_id,
        h2o=float(h2o_mean) if humid else None, h2o_form=h2o_form, pa=p_pa)
    rho = dry_air_molar_density(
        p_pa, ta_k=None if from_sonic else _mag(ta, "K"), t_sonic_k=float(t_sonic_k),
        h2o=float(h2o_mean) if humid else None, h2o_form=h2o_form, rh_pct=rh_pct)
    if rho is None or not math.isfinite(rho):
        return none
    h2o_source = (DRY_AIR_H2O_BIOMET if rh_pct is not None
                  else DRY_AIR_H2O_EC if humid else DRY_AIR_H2O_NONE)
    return rho, pa_source, ta_source, h2o_source


def summary_dry_air_density(summary: pd.DataFrame, elevation, cfg,
                            bm_rows: list[dict] | None = None,
                            ta_checks: list[dict] | None = None,
                            rh_biomet=None) -> dict[str, np.ndarray] | None:
    """Each summary row's :func:`ec_dry_air_density_sourced`, redone from
    the slot means ``_add_rh`` kept (``rh_ec_h2o``, ``rh_ec_form``,
    ``rh_ec_ts``, ``rh_ec_pa``, ``rh_ec_ta`` under ``rh_ec_ta_col``) under
    the reduction's whole-run view, as :func:`summary_ec_classing_rh_full`
    redoes the RH: ``bm_rows`` the slots' biomet means, ``ta_checks`` their
    air temperatures' day verdicts, ``cfg`` the pressure formula, tolerance
    and barometer verdict. ``rh_biomet``, one per row, is the biomet RH the
    slot's ``rh`` took (NaN where it took none). ``{column: values}`` for
    :data:`DRY_AIR_COLUMNS`; None where the summary lacks the inputs."""
    from fluxit.plausibility import SLOT_AIR_CHECKS
    cols = ("rh_ec_h2o", "rh_ec_form", "rh_ec_ts", "rh_ec_pa")
    if not all(c in summary.columns for c in cols):
        return None
    n = len(summary)
    h2o = pd.to_numeric(summary["rh_ec_h2o"], errors="coerce").to_numpy(float)
    ts = pd.to_numeric(summary["rh_ec_ts"], errors="coerce").to_numpy(float)
    pa = pd.to_numeric(summary["rh_ec_pa"], errors="coerce").to_numpy(float)
    form = summary["rh_ec_form"].fillna("").astype(str).to_numpy()
    ta = (pd.to_numeric(summary["rh_ec_ta"], errors="coerce").to_numpy(float)
          if "rh_ec_ta" in summary.columns else np.full(n, np.nan))
    ta_col = (summary["rh_ec_ta_col"].fillna("").astype(str).to_numpy()
              if "rh_ec_ta_col" in summary.columns else np.full(n, "", dtype=object))
    elev = (np.asarray(elevation, dtype=object) if np.ndim(elevation)
            else np.full(n, elevation, dtype=object))
    rh_bm = (np.asarray(rh_biomet, dtype=float) if rh_biomet is not None
             else np.full(n, np.nan))
    base = dict(cfg or {})
    checks = base.get(SLOT_AIR_CHECKS) if isinstance(base.get(SLOT_AIR_CHECKS), dict) else {}
    out = {DRY_AIR_COLUMNS[0]: np.full(n, np.nan)}
    out.update({c: np.full(n, "", dtype=object) for c in DRY_AIR_COLUMNS[1:]})
    for i in range(n):
        if not np.isfinite(ts[i]):
            continue
        row_cfg = base
        if ta_checks is not None and ta_checks[i]:
            row_cfg = {**base, SLOT_AIR_CHECKS: {**checks, "ta": ta_checks[i]}}
        values = ec_dry_air_density_sourced(
            h2o_mean=float(h2o[i]), h2o_form=form[i] or None, t_sonic_k=float(ts[i]),
            p_pa=float(pa[i]) if np.isfinite(pa[i]) else None,
            elevation_m=elev[i], cfg=row_cfg,
            bm=bm_rows[i] if bm_rows is not None else None,
            ec_ta=({ta_col[i]: float(ta[i])}
                   if ta_col[i] and np.isfinite(ta[i]) else None),
            rh_pct=float(rh_bm[i]) if np.isfinite(rh_bm[i]) else None)
        for col, value in zip(DRY_AIR_COLUMNS, values):
            out[col][i] = value
    return out


def classing_rh(cfg, bm, *, h2o_mean: float | None, h2o_form: str | None,
                t_sonic_k: float | None, p_pa,
                elevation_m=None, ec_ta: dict | None = None,
                sonic_id: str | None = None) -> tuple[float | None, str]:
    """A slot's classing RH [%] and where it came from: the one RH the
    engine classes and corrects a slot by.

    Biomet RH where thermodynamics uses it and it is in range
    (``biomet_classing_rh``), else the estimate from the slot's H2O, sonic
    temperature and pressure means (``ec_classing_rh``), else ``None``.
    Never a raw-file RH column: it may be a cell's (Grey, 10 Nov). The
    estimate is taken at thermodynamics' air temperature
    (``thermodynamics.slot_air_temperature``: ``bm``'s TA, else the EC
    system's in ``ec_ta``, each as judged against the sonic, else the
    sonic corrected for humidity; task 101), so a slot is classed at the
    RH thermodynamics computes wherever it has no biomet RH.

    Three callers, so a slot is classed and corrected at one RH (fluxit-083):
    the reduction stores it as ``rh`` (``_add_rh`` the EC half,
    ``reduce._overlay_biomet_on_summary`` the biomet half), the summary
    column the H2O spectral and time-lag assessments class on; the time
    lag's ``optimized`` method picks its RH class by it
    (``compensate_timelag._slot_rh``); and the spectral correction looks a
    sorbing gas's fc(RH) up at it (``spectral_corrections._resolve_slot_rh``).
    Each passes its own slot means: the frame's in the first two, the slot
    statistics in the third. The pressure of the EC estimate is
    thermodynamics' (``thermodynamics.slot_pressure``: ``bm``'s PA, else
    ``p_pa``, else the elevation's by the project's formula; task 097).

    The source is ``CLASSING_RH_BIOMET``, ``CLASSING_RH_EC`` or
    ``CLASSING_RH_UNAVAILABLE``.
    """
    rh = biomet_classing_rh(cfg, bm)
    if rh is not None:
        return rh, CLASSING_RH_BIOMET
    rh = ec_classing_rh(h2o_mean=h2o_mean, h2o_form=h2o_form, t_sonic_k=t_sonic_k,
                        p_pa=p_pa, elevation_m=elevation_m, cfg=cfg, bm=bm,
                        ec_ta=ec_ta, sonic_id=sonic_id)
    if rh is not None:
        return rh, CLASSING_RH_EC
    return None, CLASSING_RH_UNAVAILABLE


def summary_ec_classing_rh(summary: pd.DataFrame, elevation, cfg,
                           bm_rows: list[dict] | None = None,
                           ta_checks: list[dict] | None = None) -> np.ndarray | None:
    """The EC half of each summary row's classing RH redone from the slot
    means ``_add_rh`` kept (``rh_ec_h2o``, ``rh_ec_form``, ``rh_ec_ts``,
    ``rh_ec_pa``, ``rh_ec_ta`` under ``rh_ec_ta_col``) under ``cfg`` -- the
    reduction's whole-run view: the project's pressure formula and
    tolerance, the biomet selection, and the run's barometer verdict in its
    slot checks (task 092). ``bm_rows``, one per row, are the slots' biomet
    means (the summary's ``bm_`` echo), whose PA and TA thermodynamics takes
    before the EC ones (tasks 097, 101); ``ta_checks``, one per row, the
    air temperatures' day verdicts (``plausibility.ta_day_verdicts``), which
    decide whether thermodynamics keeps a TA or takes the sonic.
    ``elevation`` is the declared one, per row or one value. NaN where there
    is no RH; None where the summary predates the inputs (recipe 19)."""
    redone = summary_ec_classing_rh_sourced(summary, elevation, cfg, bm_rows, ta_checks)
    return None if redone is None else redone[0]


def summary_ec_classing_rh_sourced(summary: pd.DataFrame, elevation, cfg,
                                   bm_rows: list[dict] | None = None,
                                   ta_checks: list[dict] | None = None
                                   ) -> tuple[np.ndarray, np.ndarray] | None:
    """:func:`summary_ec_classing_rh` with the air temperature each row
    took (:func:`ec_classing_rh_sourced`), as ``(rh, ta_source)``: the
    summary's ``rh_ec_ta_source`` (task 107), ``""`` where there is no
    RH."""
    full = summary_ec_classing_rh_full(summary, elevation, cfg, bm_rows, ta_checks)
    return None if full is None else (full[0], full[1])


def summary_ec_classing_rh_full(summary: pd.DataFrame, elevation, cfg,
                                bm_rows: list[dict] | None = None,
                                ta_checks: list[dict] | None = None
                                ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """:func:`summary_ec_classing_rh_sourced` with the pressure each row
    took, as ``(rh, ta_source, pa_source)`` (fluxit-120)."""
    from fluxit.plausibility import SLOT_AIR_CHECKS
    cols = ("rh_ec_h2o", "rh_ec_form", "rh_ec_ts", "rh_ec_pa")
    if not all(c in summary.columns for c in cols):
        return None
    n = len(summary)
    h2o = pd.to_numeric(summary["rh_ec_h2o"], errors="coerce").to_numpy(float)
    ts = pd.to_numeric(summary["rh_ec_ts"], errors="coerce").to_numpy(float)
    pa = pd.to_numeric(summary["rh_ec_pa"], errors="coerce").to_numpy(float)
    form = summary["rh_ec_form"].fillna("").astype(str).to_numpy()
    ta = (pd.to_numeric(summary["rh_ec_ta"], errors="coerce").to_numpy(float)
          if "rh_ec_ta" in summary.columns else np.full(n, np.nan))
    ta_col = (summary["rh_ec_ta_col"].fillna("").astype(str).to_numpy()
              if "rh_ec_ta_col" in summary.columns else np.full(n, "", dtype=object))
    elev = (np.asarray(elevation, dtype=object) if np.ndim(elevation)
            else np.full(n, elevation, dtype=object))
    base = dict(cfg or {})
    checks = base.get(SLOT_AIR_CHECKS) if isinstance(base.get(SLOT_AIR_CHECKS), dict) else {}
    out = np.full(n, np.nan)
    sources = np.full(n, "", dtype=object)
    pa_sources = np.full(n, "", dtype=object)
    for i in range(n):
        if not (np.isfinite(h2o[i]) and np.isfinite(ts[i])):
            continue
        row_cfg = base
        if ta_checks is not None and ta_checks[i]:
            row_cfg = {**base, SLOT_AIR_CHECKS: {**checks, "ta": ta_checks[i]}}
        rh, sources[i], pa_sources[i] = _ec_classing_rh_full(
            h2o_mean=float(h2o[i]), h2o_form=form[i] or None, t_sonic_k=float(ts[i]),
            p_pa=float(pa[i]) if np.isfinite(pa[i]) else None,
            elevation_m=elev[i], cfg=row_cfg,
            bm=bm_rows[i] if bm_rows is not None else None,
            ec_ta=({ta_col[i]: float(ta[i])}
                   if ta_col[i] and np.isfinite(ta[i]) else None))
        if rh is not None:
            out[i] = rh
    return out, sources, pa_sources


_TIMELAG_KINDS =("ACTUAL", "APPLIED", "NOMINAL", "MIN", "MAX", "METHOD", "CLASS", "DONOR",
                 "FIRSTLOOK", "FIRSTCOV", "DECLARED")


def _add_timelag_persisted(row: dict[str, Any], qc_raw: dict[str, Any] | None) -> None:
    """Copy what the timelag step recorded per gas column
    (``TIMELAG_<KIND>_<col>`` in ``res.raw``) into the summary row as
    ``timelag_<kind>_<col>``: seconds for the lags and window bounds, text
    for the method (``covmax`` when the covariance peak was inside the
    window, ``default`` when it sat on the edge and the nominal lag was
    used), and for a sorbing gas's first look its covariance
    (``firstcov``, as ``cov_w_<col>``'s units; recipe v38), and whether the
    nominal was declared (``declared``, 1 or 0: a declared nominal lifts a
    closed path's floor of 0, ``compensate_timelag.floors_at_zero``; recipe
    v49). Recipe v7; read by ``fluxit assess timelag``."""
    if not qc_raw:
        return
    for key, val in qc_raw.items():
        if not key.startswith("TIMELAG_"):
            continue
        rest = key[len("TIMELAG_"):]
        for kind in _TIMELAG_KINDS:
            if rest.startswith(kind + "_"):
                col = rest[len(kind) + 1:]
                unwrapped = val.magnitude if hasattr(val, "magnitude") else val
                if kind in ("METHOD", "CLASS", "DONOR"):
                    row[f"timelag_{kind.lower()}_{col}"] = str(unwrapped)
                else:
                    try:
                        row[f"timelag_{kind.lower()}_{col}"] = float(unwrapped)
                    except (TypeError, ValueError):
                        row[f"timelag_{kind.lower()}_{col}"] = float("nan")
                break


# ──────────────────────────────────────────────────────────────────────
# Binned spectra and cospectra
# ──────────────────────────────────────────────────────────────────────

def _welch_psd(y: np.ndarray, fs: float,
               nperseg: int, window: str = "hann",
               detrend_mode: str | bool = "linear") -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD, dropping DC. Returns (f, psd)."""
    f, psd = welch(y, fs=fs, nperseg=nperseg, detrend=detrend_mode, window=window)
    return f[1:], psd[1:]


def _welch_csd(x: np.ndarray, y: np.ndarray, fs: float,
               nperseg: int, window: str = "hann",
               detrend_mode: str | bool = "linear") -> tuple[np.ndarray, np.ndarray]:
    """Welch cospectrum Co(f) = Re(Pxy(f)), dropping DC."""
    f, pxy = csd(x, y, fs=fs, nperseg=nperseg, detrend=detrend_mode, window=window)
    return f[1:], np.real(pxy[1:])


def _log_bin_fixed(
    f: np.ndarray,
    values: np.ndarray,
    bin_edges: np.ndarray,
    bin_centers: np.ndarray,
) -> np.ndarray:
    """Bin spectral values into pre-defined log-spaced bins.

    Uses left-open, right-closed intervals ``(edge[i], edge[i+1]]``, matching
    EP's ``ExpAvrgCospectra`` and the bin-center computation. Bins with no data
    get NaN; a bin holding any non-finite value stays NaN (mean propagates it),
    exactly as the previous per-bin ``np.mean`` did.

    Vectorised: one ``searchsorted`` for the bin index of every frequency, then
    ``bincount`` for the per-bin sums and counts (was a boolean mask per bin —
    ~100 full-array passes per spectrum).
    """
    n_bins = len(bin_centers)
    # side='left': smallest j with edges[j] >= f, so f ∈ (edges[j-1], edges[j]]
    # → bin j-1. A frequency equal to an edge falls in the lower (right-closed)
    # bin, matching the old strict-greater / less-equal test.
    idx = np.searchsorted(bin_edges, f, side="left") - 1
    valid = (idx >= 0) & (idx < n_bins)
    if not np.any(valid):
        return np.full(n_bins, np.nan)
    vidx = idx[valid]
    sums = np.bincount(vidx, weights=values[valid], minlength=n_bins)[:n_bins]
    counts = np.bincount(vidx, minlength=n_bins)[:n_bins]
    with np.errstate(invalid="ignore"):
        return np.where(counts > 0, sums / counts, np.nan)


def _compute_ccf(
    x: np.ndarray, y: np.ndarray, fs: float, max_lag_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized cross-correlation over +/-max_lag_s."""
    x = detrend(x, type="linear")
    y = detrend(y, type="linear")
    n = len(x)
    max_lag_samples = int(max_lag_s * fs)
    cc = correlate(x, y, mode="full")
    lags = correlation_lags(n, n, mode="full")
    norm = np.sqrt(np.sum(x**2) * np.sum(y**2))
    if norm > 0:
        cc = cc / norm
    mask = np.abs(lags) <= max_lag_samples
    return lags[mask] / fs, cc[mask]


def _compute_acf(
    x: np.ndarray, fs: float, max_lag_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized autocorrelation over +/-max_lag_s (symmetric grid)."""
    x = detrend(x, type="linear")
    n = len(x)
    max_lag_samples = min(int(max_lag_s * fs), n - 1)
    cc = correlate(x, x, mode="full")
    lags = correlation_lags(n, n, mode="full")
    norm = np.sum(x**2)
    if norm > 0:
        cc = cc / norm
    mask = np.abs(lags) <= max_lag_samples
    return lags[mask] / fs, cc[mask]


def _welch_segment_ffts(arrays: dict[str, np.ndarray], nperseg: int,
                        fs: float, window: str):
    """Windowed segment FFTs, one rfft per segment per column, reproducing
    ``scipy.signal.welch``/``csd`` segmentation (``noverlap = nperseg // 2``,
    ``detrend=False``, density scaling, one-sided doubling). Auto- and cross-
    spectra are then formed by multiplying the cached transforms instead of
    re-segmenting and re-FFT-ing both inputs for every pair (scipy does 11+110
    transform sets for 11 columns; this does 11).

    Returns ``(fft_by_col, freqs, scale_dbl, n_seg)`` where, dropping DC:
      PSD_x       = (mean_seg |F_x|² · scale_dbl)[1:]
      Co(x, y)    = (Re(mean_seg conj(F_x)·F_y) · scale_dbl)[1:]
    matching ``_welch_psd`` / ``_welch_csd`` (``Pxy = conj(F_x)·F_y`` — scipy's
    conjugation order, so cospectrum signs match).
    """
    win = get_window(window, nperseg).astype(float)
    scale = 1.0 / (fs * np.sum(win * win))
    noverlap = nperseg // 2
    step = nperseg - noverlap
    n = min((a.size for a in arrays.values()), default=0)
    starts = list(range(0, n - nperseg + 1, step)) if n >= nperseg else []
    nfreq = nperseg // 2 + 1
    # One-sided density: double every bin except DC and, for even nperseg, Nyquist.
    dbl = np.full(nfreq, 2.0)
    dbl[0] = 1.0
    if nperseg % 2 == 0:
        dbl[-1] = 1.0
    scale_dbl = scale * dbl
    freqs = np.fft.rfftfreq(nperseg, 1.0 / fs)

    fft_by_col: dict[str, np.ndarray | None] = {}
    for col, x in arrays.items():
        if not starts:
            fft_by_col[col] = None
            continue
        segs = np.stack([x[s:s + nperseg] for s in starts]) * win  # (n_seg, nperseg)
        fft_by_col[col] = np.fft.rfft(segs, axis=1)                # (n_seg, nfreq)
    return fft_by_col, freqs, scale_dbl, len(starts)


def _fft_xcorr(fx: np.ndarray, fy: np.ndarray, ssx: float, ssy: float,
               mlag: int, fs: float):
    """Normalised cross-correlation over ±mlag from precomputed rffts, matching
    ``_compute_ccf``: ``correlate(x, y, 'full')`` sliced to the retained lags,
    normalised by ``sqrt(sum(x²)·sum(y²))`` (post-detrend). ``fx``/``fy`` are
    ``rfft(detrended, nfft)`` with ``nfft >= n + mlag`` so circular wraparound
    cannot reach the kept lags. Returns the length-(2·mlag+1) array (−mlag…+mlag).
    """
    nfft = 2 * (len(fx) - 1)
    cc = np.fft.irfft(fx * np.conj(fy), nfft)
    full = np.concatenate([cc[-mlag:], cc[:mlag + 1]]) if mlag > 0 else cc[:1]
    norm = math.sqrt(ssx * ssy)
    return full / norm if norm > 0 else full


def _untapered_cross_periodogram(x: np.ndarray, y: np.ndarray):
    """One-sided untapered cross-periodogram of two equal-length, de-meaned
    series. ``P[k]`` is the covariance contribution at frequency ``k·fs/n``,
    normalised (Parseval) so ``Σ P = cov(x, y)`` (ddof=0): interior bins count
    the mirrored negative frequencies (×2), DC is dropped, Nyquist (even n)
    counts once. ``Re(conj(Fx)·Fy)`` matches scipy's csd(x, y) sign convention.
    Returns ``(P, freqs)`` given ``fs`` via the caller (freqs are k/n; multiply
    by fs). Shared by the degraded covariances and the full-length in_situ
    reference cospectrum so the two never drift.
    """
    n = len(x)
    cross = (np.conj(np.fft.rfft(x)) * np.fft.rfft(y)).real
    P = (2.0 / n**2) * cross
    P[0] = 0.0
    if n % 2 == 0:
        P[-1] = cross[-1] / n**2
    return P, np.arange(P.size) / n


# EddyPro degraded-covariance cut-off frequencies (degraded_covariances.f90).
DEGRADED_H_FCO: tuple[float, ...] = (
    1.626, 0.614, 0.277, 0.133, 0.065, 0.032, 0.016, 0.008, 0.004,
)


def compute_degraded_covariances(
    w: np.ndarray, ts: np.ndarray, fs: float, *, power_of_two: bool = True,
    eddypro_dc: bool = False,
) -> dict[str, float]:
    """Kinematic w'Ts' covariance — undegraded and degraded by nine first-order
    IIR low-passes — from an UNTAPERED, full-resolution cross-periodogram.

    Mirrors EddyPro's "Aux" path (``spectral_analysis.f90:99-124`` →
    ``degraded_covariances.f90``): the cospectrum is NOT tapered (EddyPro
    applies the ``'squared'`` window = all ones) and is summed at full FFT
    resolution, not over log bins. The undegraded value reproduces the kinematic
    sensible-heat covariance; each degraded value simulates it after an
    amplitude transfer function ``1/sqrt(1 + (f/f_co)^2)`` at one of the nine
    cut-off frequencies (``DEGRADED_H_FCO``).

    These feed the Ibrom correction-factor fit (``fit_ibrom_model``), which is
    magnitude-weighted on absolute covariances and so needs the untapered
    distribution: a taper redistributes power across frequency and shifts each
    degraded/undegraded ratio by a different amount, biasing c1/c2.

    ``w`` and ``ts`` are the processed (rotated, detrended, time-lagged) slot
    series — EddyPro's ``Set`` before tapering. Returns
    ``{'degH_undeg': cov, 'degH_0'..'degH_8': cov_i}``, or ``{}`` when the
    covariance can't be formed.
    """
    w = np.asarray(w, dtype=float)
    ts = np.asarray(ts, dtype=float)
    n = min(w.size, ts.size)
    if n < 4:
        return {}
    w, ts = w[:n], ts[:n]

    # Linearly interpolate over NaN gaps (needed before the mean is well-defined
    # and before the FFT).
    for a in (w, ts):
        nans = ~np.isfinite(a)
        if nans.all():
            return {}
        if nans.any():
            idx = np.arange(n)
            a[nans] = np.interp(idx[nans], idx[~nans], a[~nans])

    # Full-record Reynolds decomposition — ALWAYS, both modes. The input holds
    # ABSOLUTE values (onboarding's block detrending is mean-preserving, so
    # T_SONIC arrives at ~293 K); without this the DC bin would be mean_w·mean_ts
    # ≈ 0.3, swamping the ~0.05 turbulent covariance and collapsing every ratio
    # to 1. EddyPro operates on fluctuations (SpecSet = E2Primes(...), already
    # mean-removed over the full record), so its DC is the small residual-slice
    # mean — reproduced by de-meaning the full record HERE, then slicing.
    w = w - w.mean()
    ts = ts - ts.mean()

    # Truncate to a power of two AFTER de-meaning. The truncated slice now has a
    # small but non-zero residual mean — EddyPro's DC term — which eddypro mode
    # keeps and native drops. No second de-mean here (that would zero it).
    if power_of_two:
        n = 1 << int(math.log2(n))
        w, ts = w[:n], ts[:n]

    # Untapered one-sided cross-periodogram, normalised so the sum over
    # frequencies equals the (ddof=0) covariance (Parseval): interior bins count
    # the mirrored negative frequencies (×2); DC and Nyquist count once.
    cross = (np.fft.rfft(w) * np.conj(np.fft.rfft(ts))).real
    P = (2.0 / n**2) * cross
    if eddypro_dc:
        # EddyPro parity: DegradedCovariances sums do j=1,N/2 over a cospectrum
        # whose index 1 is DC (spectral_density.f90:16, co(1)=xx(1)·yy(1)) and
        # whose last bin (Nyquist) is excluded. The truncated fluctuation slice
        # is NOT re-centered, so its small residual-mean DC cross-term survives
        # and, with the IIR ≈ 1 at f≈0, adds a constant to every degraded value.
        # Single-count DC (no ×2 mirror); drop Nyquist.
        P[0] = cross[0] / n**2
        if n % 2 == 0:
            P[-1] = 0.0
    else:
        P[0] = 0.0
        if n % 2 == 0:
            P[-1] = cross[-1] / n**2
    freqs = np.arange(P.size) * (fs / n)
    if eddypro_dc:
        # EddyPro evaluates the degradation IIR one bin high. DegradedCovariances
        # multiplies Cospectrum(j) by iir(nf(j)) with nf(j)=j·fs/N, but bin j's
        # true frequency is (j-1)·fs/N (Cospectrum(1) is DC; spectral_density.f90
        # :16). So every bin is weighted by the NEXT frequency's transfer
        # function. Invisible at high cut-offs (IIR flat across a bin), it
        # dominates the most-degraded values where the IIR changes fastest near
        # f_co and the lowest bins carry the weight — the ~4.6 % gap at 0.004 Hz.
        # A reproduced off-by-one, not physics (labelled as such in the
        # compatibility manifest): shift the grid up one bin, cospectrum values
        # stay on their own bins. Nyquist inclusion is confirmed immaterial.
        freqs = freqs + fs / n

    out: dict[str, float] = {"degH_undeg": float(P.sum())}
    for i, fco in enumerate(DEGRADED_H_FCO):
        iir = 1.0 / np.sqrt(1.0 + (freqs / fco) ** 2)
        out[f"degH_{i}"] = float(np.sum(P * iir))
    return out


#: The per-column narrow-peak lists in a spectra row (DESIGN.md D26), each a
#: float64 array, empty where the spectrum holds no peak: frequency (Hz),
#: height over the local background, full width at half the excess (Hz) and
#: the excess's share of the column's variance. Ordered by frequency.
PEAK_COLUMNS = {"PKF_": "f", "PKH_": "height", "PKW_": "width",
                "PKV_": "variance_share"}


def _nperseg(ss: SpectralSettings, n_samples: int) -> int:
    """Welch segment length: the whole record, or max(256, N/8) samples."""
    if ss.nperseg_mode == "full":
        return n_samples
    return min(max(256, n_samples // 8), n_samples)


def _fft_arrays(df: pd.DataFrame, cols: list[str],
                n_samples: int) -> dict[str, np.ndarray]:
    """The series the FFTs take: the first ``n_samples``, NaN gaps linearly
    interpolated, the mean removed."""
    arrays: dict[str, np.ndarray] = {}
    for col in cols:
        vals = df[col].values.astype(float)[:n_samples]
        nans = ~np.isfinite(vals)
        if nans.any() and not nans.all():
            idx = np.arange(len(vals))
            vals[nans] = np.interp(idx[nans], idx[~nans], vals[~nans])
        if vals.size > 0:
            vals = vals - np.mean(vals)
        arrays[col] = vals
    return arrays


def _peak_search(f_nodc: np.ndarray, psd: np.ndarray, nperseg: int, dof: float,
                 variance) -> PeakSearch:
    """The narrow-peak search on one autospectrum (DC already dropped); an
    even segment's Nyquist bin, a single real coefficient per segment with
    half the degrees of freedom of the others, is left out."""
    if nperseg % 2 == 0:
        f_nodc, psd = f_nodc[:-1], psd[:-1]
    return find_narrow_peaks(f_nodc, psd, dof=dof, variance=variance)


#: Per column, whether its peaks were searched for (bool): False where the
#: column has no spectrum or too few measured samples (``spectral_peaks.
#: MIN_MEASURED_SHARE``), so "no peak" and "not searched" read apart.
PEAK_SEARCHED_PREFIX = "PKS_"


def _measured_shares(df: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    """Each column's share of measured samples: the reduction's counts from
    before its gap interpolation (``MEASURED_COUNTS_ATTR``) where it left
    them, else the finite values."""
    n = len(df)
    counts = df.attrs.get(MEASURED_COUNTS_ATTR) or {}
    out = {}
    for col in cols:
        c = counts.get(col)
        if c is None:
            c = int(np.count_nonzero(np.isfinite(df[col].to_numpy(dtype=float))))
        out[col] = c / n if n else 0.0
    return out


#: Per column, its autocovariance beside its ``ACF_`` (fluxit-247): the same
#: series (gaps filled, linearly detrended), unnormalised and unbiased at
#: every lag (each lag's sum over its own pairs), in the column's units
#: squared, on the ``acf_lags`` grid, float32.
ACV_PREFIX = "ACV_"
#: Per column, its half-hour's Lenschow white noise (``fluxit.lenschow_noise``,
#: fitted on the autocovariance at lags 1..``lenschow_noise.LAGS``): key
#: prefix -> ``LenschowFit`` field. The variance is in the column's units
#: squared, the standard deviation in its units, R0 (R_fit(0)) in its units
#: squared, C in its units squared per s under the ``linear`` form and per
#: s^(2/3) under ``two_thirds``; the lags fitted are a count;
#: the standard error of the variance (``lenschow_noise.noise_se``, which a
#: fit above R(0) is judged by) is in its units squared; the reason is ""
#: where there is an estimate; the form is the one fitted
#: (``lenschow_noise.FORMS``, fluxit-264), so a reader draws R0 - C tau or
#: R0 - C tau^(2/3) as the half-hour was fitted. A column with less than
#: ``MIN_MEASURED_SHARE`` of its samples measured keeps its fit but no
#: estimate: interpolated samples carry no noise.
NOISE_COLUMNS = {"NOISE_VAR_": "noise_variance", "NOISE_STD_": "noise_std",
                 "NOISE_R0_": "r0", "NOISE_C_": "c", "NOISE_LAGS_": "lags",
                 "NOISE_SE_": "se", "NOISE_WHY_": "reason", "NOISE_FORM_": "form"}


def _store_noise(row: dict[str, Any], col: str, fit: LenschowFit) -> None:
    for prefix, attr in NOISE_COLUMNS.items():
        row[f"{prefix}{col}"] = getattr(fit, attr)


def _store_peaks(row: dict[str, Any], col: str, search: PeakSearch | None) -> None:
    row[f"{PEAK_SEARCHED_PREFIX}{col}"] = search is not None
    for prefix, attr in PEAK_COLUMNS.items():
        values = getattr(search, attr) if search is not None else []
        row[f"{prefix}{col}"] = np.asarray(values, dtype=np.float64)


def full_resolution_spectra(
    df: pd.DataFrame,
    cols: list[str],
    fs: float,
    settings: SpectralSettings | None = None,
) -> dict[str, dict[str, Any]]:
    """Each column's Welch autospectrum at full resolution, as
    :func:`compute_slot_spectra` forms it before binning, with the peak
    search on it: ``{col: {f, psd, background, threshold, dof, peaks}}``.
    ``f`` (Hz) and ``psd`` (one-sided density) leave out DC and an even
    segment's Nyquist bin, as the search does; ``background`` is NaN where
    no bin is tested; ``peaks`` holds the ``PEAK_COLUMNS`` lists. For the
    Assessments page's panel (``assess_api.peaks``)."""
    ss = settings or SpectralSettings()
    measured = _measured_shares(df, cols)
    n_samples = len(df)
    if ss.power_of_two:
        n_samples = 2 ** int(math.log2(n_samples))
        df = df.iloc[:n_samples]
    nperseg = _nperseg(ss, n_samples)
    arrays = _fft_arrays(df, cols, n_samples)
    fft_by_col, freqs, scale_dbl, n_seg = _welch_segment_ffts(
        arrays, nperseg, fs, ss.window)
    dof = welch_dof(ss.window, nperseg, n_seg)
    out: dict[str, dict[str, Any]] = {}
    for col in cols:
        F = fft_by_col.get(col)
        if F is None:
            continue
        psd = (np.mean(F.real**2 + F.imag**2, axis=0) * scale_dbl)[1:]
        a = arrays[col]
        var = float(np.var(a, ddof=1)) if a.size > 1 else np.nan
        searched = measured[col] >= MIN_MEASURED_SHARE
        search = (_peak_search(freqs[1:], psd, nperseg, dof, var) if searched else
                  PeakSearch(background=np.full(psd.size - (nperseg % 2 == 0), np.nan),
                             threshold=math.inf, dof=dof))
        n = search.background.size
        out[col] = {"f": freqs[1:1 + n], "psd": psd[:n],
                    "background": search.background,
                    "threshold": search.threshold, "dof": dof,
                    "searched": searched, "measured_share": measured[col],
                    "peaks": {attr: np.asarray(getattr(search, attr), float)
                              for attr in PEAK_COLUMNS.values()}}
    return out


def compute_slot_spectra(
    df: pd.DataFrame,
    numeric_cols: list[str],
    fs: float,
    *,
    timestamp: str,
    file_id: str,
    settings: SpectralSettings | None = None,
    w_col: str | None = None,
    ts_col: str | None = None,
    ccf_columns: Mapping[str, Any] | None = None,
    lag_columns: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Compute binned spectra, cospectra, CCFs, and ACFs for one interval.

    Parameters
    ----------
    df : raw high-frequency DataFrame
    numeric_cols : columns to compute spectra for
    fs : sampling frequency in Hz
    timestamp : interval start timestamp
    file_id : unique identifier
    settings : spectral computation parameters (defaults if None)
    ccf_columns : series that replace ``df``'s columns of the same name in
        the cross-correlations only, sample for sample. The reduction passes
        the columns its time-lag step shifted, as they were before the shift
        (recipe v33): the stored CCFs peak at the lag found, while the
        spectra, cospectra and ACFs stay those of the compensated frame.
    lag_columns : the gas columns whose time lag was sought; each gets
        ``DCCF_<x>_<y>`` with ``w_col``, the cross-correlation of their first
        differences (fluxit-188).

    Returns
    -------
    Dict ready to become one row in spectra.parquet.
    - Spectral arrays in variance-preserving form f*S(f)
    - CCF_{X}_{Y}: normalized cross-correlation over +/-CCF_MAX_LAG_S
    - ACF_{col}: normalized autocorrelation
    - ACV_{col}: the autocovariance of the same series (``ACV_PREFIX``)
    - NOISE_*_{col}: its Lenschow white noise (``NOISE_COLUMNS``)
    - acf_lags: lag grid in seconds (symmetric +/-)
    """
    ss = settings or SpectralSettings()
    n_bins = ss.n_bins
    noise_form = ss.noise_fit
    measured = _measured_shares(df, numeric_cols)
    n_samples = len(df)

    # Power-of-two truncation (matches EP's power_of_two=1)
    if ss.power_of_two:
        n_samples = 2 ** int(math.log2(n_samples))
        df = df.iloc[:n_samples]

    nperseg = _nperseg(ss, n_samples)
    window = ss.window
    # No detrending here — the onboarding pipeline applies hardcoded
    # block detrending (mean-preserving no-op) before this point, and
    # mean removal for the FFT happens explicitly per Welch call.
    detrend_mode: str | bool = False

    # Log-spaced frequency bin edges, matching EddyPro's BinnedFrequencyVector:
    #   f_min = 1 / nominal_averaging_period (not fs/N)
    #   f_max = fs / 2  (Nyquist)
    #   edges exponentially spaced: edge(i) = f_min * exp(i * ln(f_max/f_min) / n_bins)
    # Bin representative frequency = arithmetic mean of raw FFT frequencies in each bin.
    # NOTE: f_min uses the nominal averaging period (e.g. 1800s for 30 min),
    # NOT the actual record length after power-of-two truncation.  This matches
    # EP's BinnedFrequencyVector which uses flux_avrg_length * 60.
    f_min = 1.0 / ss.flux_avrg_period_s
    f_max = fs / 2.0
    log_ratio = math.log(f_max / f_min)
    bin_edges = np.array([f_min * math.exp(i * log_ratio / n_bins) for i in range(n_bins + 1)])

    # Raw FFT frequencies (excluding DC)
    raw_freqs = np.arange(1, n_samples // 2 + 1) * fs / n_samples

    # Bin representative frequency = mean of raw FFT freqs in each bin; bin count
    # = how many. Same left-open/right-closed binning as _log_bin_fixed, done in
    # one searchsorted + bincount instead of a boolean mask per bin.
    _idx = np.searchsorted(bin_edges, raw_freqs, side="left") - 1
    _valid = (_idx >= 0) & (_idx < n_bins)
    _vidx = _idx[_valid]
    bin_counts = np.bincount(_vidx, minlength=n_bins)[:n_bins].astype(int)
    _fsum = np.bincount(_vidx, weights=raw_freqs[_valid], minlength=n_bins)[:n_bins]
    with np.errstate(invalid="ignore"):
        bin_centers = np.where(bin_counts > 0, _fsum / bin_counts, np.nan)

    # bin_edges used directly by _log_bin_fixed (linear, not log10)

    row: dict[str, Any] = {
        "file_id": file_id,
        "timestamp": pd.Timestamp(timestamp),
        "freq_bins": bin_centers.tolist(),
        "bin_counts": bin_counts.tolist(),
    }

    # Pre-extract arrays, linearly interpolating over NaN gaps for FFT,
    # then subtract the slot mean so the FFT receives true fluctuations.
    # The onboarding pipeline's `_detrend_block` is intentionally a no-op
    # (mean preserved upstream so summary stats stay physical), so this is
    # where Reynolds decomposition actually happens for the spectral path.
    # std / cov / var are mean-invariant, so the de-meaning here doesn't
    # affect the fft_var / fft_cov values we record below. Only the science
    # columns get here — diagnostics are summary-only (see caller / B.1).
    arrays = _fft_arrays(df, numeric_cols, n_samples)

    # (Co)variances of the EXACT samples that go to the FFT (ddof=1).
    for col in numeric_cols:
        a = arrays[col]
        row[f"fft_var_{col}"] = float(np.var(a, ddof=1)) if a.size > 1 else np.nan

    sorted_cols = sorted(numeric_cols)

    # ── Untapered, full-length w–Ts reference cospectrum for in_situ
    # (CoFull_<x>_<y>). The in_situ direct SCF is a ratio of integrals of the
    # measured cospectrum — a ratio of covariances — so its reference must NOT
    # be Welch-segmented (segmentation imposes a spurious high-pass at
    # fs/nperseg, well above the 1/T the averaging period actually reaches) nor
    # tapered (tapering discards the record ends that carry the covariance). We
    # store the same variance-preserving, 50-log-bin form as Co_<x>_<y> so the
    # direct method integrates it identically — only the source transform
    # differs (full-length untapered vs Welch/hamming). The Welch cospectra stay
    # for the assessment ensembles / noise fit / cut-off, where the variance
    # reduction is the right trade. See onboard_products / EP "SQUARED" header. ──
    if w_col and ts_col and w_col in arrays and ts_col in arrays:
        cx, cy = sorted((w_col, ts_col))
        ax, ay = arrays[cx], arrays[cy]
        nn = min(ax.size, ay.size)
        if nn > 4:
            P, kf = _untapered_cross_periodogram(ax[:nn], ay[:nn])
            pf = kf * fs                              # bin centre frequencies
            # Variance-preserving f·Co: P[k] = S_co(f_k)·Δf with Δf = fs/nn, so
            # f·S_co = f·P·nn/fs. Same units as the Welch Co_ column.
            fco_full = pf * P * (nn / fs)
            row[f"CoFull_{cx}_{cy}"] = _log_bin_fixed(
                pf, fco_full, bin_edges, bin_centers).tolist()

    # ── Autospectra + cospectra from cached segment FFTs (B.2). Each column is
    # segmented and FFT'd once; every auto-/cross-spectrum is then a product of
    # the cached transforms. Numerically identical to _welch_psd / _welch_csd. ──
    fft_by_col, freqs, scale_dbl, n_seg = _welch_segment_ffts(
        arrays, nperseg, fs, window)
    f_nodc = freqs[1:]
    # The narrow peaks of each autospectrum, found at full resolution before
    # the binning smears them (fluxit.spectral_peaks, DESIGN.md D26).
    dof = welch_dof(window, nperseg, n_seg)
    row["psd_df"] = float(freqs[1] - freqs[0]) if freqs.size > 1 else np.nan
    for col in sorted_cols:
        F = fft_by_col.get(col)
        if F is None:
            row[f"S_{col}"] = [np.nan] * n_bins
            _store_peaks(row, col, None)
            continue
        psd = (np.mean(F.real**2 + F.imag**2, axis=0) * scale_dbl)[1:]
        row[f"S_{col}"] = _log_bin_fixed(
            f_nodc, f_nodc * psd, bin_edges, bin_centers).tolist()
        _store_peaks(row, col, (_peak_search(f_nodc, psd, nperseg, dof,
                                             row[f"fft_var_{col}"])
                                if measured[col] >= MIN_MEASURED_SHARE else None))

    # Co and Q are the real and imaginary parts of one product. Q costs
    # nothing to keep and completes the cross-spectrum: with it, a stored
    # cospectrum can be re-expressed under any other time lag by a phase
    # rotation (fluxit.xspectra.relag_cospectrum), and coherence and phase
    # become computable from the store instead of from the raw data. The
    # pair is named in sorted order and the product is conj(Fx)*Fy, so the
    # phase is that of y relative to x -- fluxit.xspectra.pair_order is the
    # one place that convention is written down.
    for col_x, col_y in combinations(sorted_cols, 2):
        Fx, Fy = fft_by_col.get(col_x), fft_by_col.get(col_y)
        if Fx is None or Fy is None:
            row[f"Co_{col_x}_{col_y}"] = [np.nan] * n_bins
            row[f"Q_{col_x}_{col_y}"] = [np.nan] * n_bins
        else:
            cross = np.mean(np.conj(Fx) * Fy, axis=0) * scale_dbl
            co = np.real(cross)[1:]
            qu = np.imag(cross)[1:]
            row[f"Co_{col_x}_{col_y}"] = _log_bin_fixed(
                f_nodc, f_nodc * co, bin_edges, bin_centers).tolist()
            row[f"Q_{col_x}_{col_y}"] = _log_bin_fixed(
                f_nodc, f_nodc * qu, bin_edges, bin_centers).tolist()
        ax, ay = arrays[col_x], arrays[col_y]
        n = min(ax.size, ay.size)
        if n > 1:
            axm = ax[:n] - np.mean(ax[:n])
            aym = ay[:n] - np.mean(ay[:n])
            row[f"fft_cov_{col_x}_{col_y}"] = float(np.sum(axm * aym) / (n - 1))
        else:
            row[f"fft_cov_{col_x}_{col_y}"] = np.nan

    # ── ACF + CCF from FFT over only the retained ±CCF_MAX_LAG_S lags (B.3).
    # Each column is linear-detrended and rFFT'd once (nfft ≥ n + max_lag so
    # circular wraparound cannot reach the kept lags), reused across all pairs.
    # Numerically identical to _compute_acf / _compute_ccf. ──
    if arrays and (n_corr := min(a.size for a in arrays.values())) > 1:
        mlag = min(int(CCF_MAX_LAG_S * fs), n_corr - 1)
        nfft = 1
        while nfft < n_corr + mlag:
            nfft <<= 1
        rf: dict[str, np.ndarray] = {}
        ss: dict[str, float] = {}
        detrended: dict[str, np.ndarray] = {}
        for col in sorted_cols:
            if not np.isfinite(arrays[col][:n_corr]).all():
                continue  # An unavailable channel must not discard other pairs.
            d = detrend(arrays[col][:n_corr], type="linear")
            rf[col] = np.fft.rfft(d, nfft)
            ss[col] = float(np.sum(d * d))
            detrended[col] = d
        # Stored on the two-zone grid, as float32 ndarrays: these are display
        # products (a plotted correlation needs 2-3 digits), and lists cost
        # ~9× the bytes and the round-trip time (docs/evidence/2026-09-06-performance-notes.md §4).
        keep = _corr_lag_keep(mlag, fs)
        row["acf_lags"] = ((np.arange(-mlag, mlag + 1) / fs)[keep]
                           .astype(np.float32))
        # Pairs at each lag, for the autocovariance's unbiased mean.
        pairs = n_corr - np.abs(np.arange(-mlag, mlag + 1))
        for col in sorted_cols:
            if col not in rf:
                row[f"ACF_{col}"] = np.full(len(keep), np.nan, dtype=np.float32)
                row[f"{ACV_PREFIX}{col}"] = np.full(len(keep), np.nan, dtype=np.float32)
                _store_noise(row, col, lenschow_fit((), fs, form=noise_form))
                continue
            row[f"ACF_{col}"] = _fft_xcorr(
                rf[col], rf[col], ss[col], ss[col], mlag, fs
            )[keep].astype(np.float32)
            # The autocovariance of the same series, unnormalised, and the
            # instrument's white noise from its first lags (fluxit-247).
            acv = _fft_xcorr(rf[col], rf[col], 1.0, 1.0, mlag, fs) / pairs
            row[f"{ACV_PREFIX}{col}"] = acv[keep].astype(np.float32)
            fit = lenschow_fit(acv[mlag:], fs, form=noise_form,
                               se=noise_se(detrended[col], fs, form=noise_form))
            if not fit.reason and measured[col] < MIN_MEASURED_SHARE:
                fit = fit.without_estimate(TOO_FEW_MEASURED)
            _store_noise(row, col, fit)
        # The cross-correlations take ``ccf_columns`` in place of the frame's
        # own series where the caller gives one (the reduction: the series
        # before its time-lag shift), prepared exactly as the frame's are;
        # every other column's transform is shared with the ACFs.
        ccf_rf, ccf_ss = _ccf_transforms(ccf_columns, sorted_cols, n_samples,
                                         n_corr, nfft, rf, ss)
        for col_x, col_y in combinations(sorted_cols, 2):
            if col_x not in ccf_rf or col_y not in ccf_rf:
                row[f"CCF_{col_x}_{col_y}"] = np.full(len(keep), np.nan, dtype=np.float32)
                continue
            row[f"CCF_{col_x}_{col_y}"] = _fft_xcorr(
                ccf_rf[col_x], ccf_rf[col_y], ccf_ss[col_x], ccf_ss[col_y], mlag, fs
            )[keep].astype(np.float32)
        # The same cross-correlation of w with each gas whose lag was sought,
        # on first differences (``DCCF_<x>_<y>``, the pair as CCF_ names it;
        # fluxit-188): the curve ``covmax_pw`` seeks its peak on, so a lag it
        # seeks again in the store is sought where the step sought it.
        lagged = sorted(set(lag_columns or ()) & set(sorted_cols) - {w_col})
        if w_col in sorted_cols and lagged:
            d_rf, d_ss = _differenced_transforms([w_col, *lagged], ccf_columns, arrays,
                                                 n_samples, n_corr, nfft)
            for gas in lagged:
                col_x, col_y = sorted((w_col, gas))
                row[f"DCCF_{col_x}_{col_y}"] = (
                    _fft_xcorr(d_rf[col_x], d_rf[col_y], d_ss[col_x], d_ss[col_y], mlag, fs)
                    [keep].astype(np.float32)
                    if col_x in d_rf and col_y in d_rf
                    else np.full(len(keep), np.nan, dtype=np.float32))

    return row


def _differenced_transforms(cols: list[str], ccf_columns: Mapping[str, Any] | None,
                            arrays: dict[str, np.ndarray], n_samples: int, n_corr: int,
                            nfft: int) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """The rFFTs and sums of squares of the first differences of ``cols``,
    each series taken as the cross-correlations take it (``ccf_columns``'
    where it holds one, prepared as ``_ccf_transforms`` prepares it, else the
    frame's), linearly detrended, differenced and centred on the mean of its
    differences -- the centred differences ``compensate_timelag._decide_by_covmax``
    seeks a ``covmax_pw`` peak on, gaps interpolated. A series not finite
    throughout is left out."""
    given = [c for c in cols if ccf_columns and c in ccf_columns]
    replaced = (_fft_arrays(pd.DataFrame({c: np.asarray(ccf_columns[c], dtype=float)
                                          for c in given}), given, n_samples)
                if given else {})
    out_rf: dict[str, np.ndarray] = {}
    out_ss: dict[str, float] = {}
    for col in cols:
        series = replaced.get(col) if col in given else arrays.get(col)
        if series is None:
            continue
        series = series[:n_corr]
        if series.size < n_corr or not np.isfinite(series).all():
            continue
        dx = np.diff(detrend(series, type="linear"))
        dx = dx - dx.mean()
        out_rf[col] = np.fft.rfft(dx, nfft)
        out_ss[col] = float(np.sum(dx * dx))
    return out_rf, out_ss


def _ccf_transforms(ccf_columns: Mapping[str, Any] | None, cols: list[str],
                    n_samples: int, n_corr: int, nfft: int,
                    rf: dict[str, np.ndarray], ss: dict[str, float]):
    """The rFFTs and sums of squares the cross-correlations take: ``rf``/``ss``
    (the frame's), with each of ``cols`` that ``ccf_columns`` holds replaced
    by that series -- its first ``n_samples``, gaps interpolated, mean
    removed (``_fft_arrays``), linearly detrended -- or dropped where that
    series is not finite throughout. Returns ``rf``/``ss`` themselves when
    nothing is replaced."""
    given = [c for c in cols if ccf_columns and c in ccf_columns]
    if not given:
        return rf, ss
    out_rf, out_ss = dict(rf), dict(ss)
    frame = pd.DataFrame({c: np.asarray(ccf_columns[c], dtype=float) for c in given})
    for col, series in _fft_arrays(frame, given, n_samples).items():
        series = series[:n_corr]
        if series.size < n_corr or not np.isfinite(series).all():
            out_rf.pop(col, None)
            out_ss.pop(col, None)
            continue
        d = detrend(series, type="linear")
        out_rf[col] = np.fft.rfft(d, nfft)
        out_ss[col] = float(np.sum(d * d))
    return out_rf, out_ss
