"""Reduction: onboarded slots → the processing-independent summary of them.

Onboarding is a formatting step — it reads raw files and writes them into the
store unchanged in substance. This module is the second half of what used to be
one pass: it reads slots *back* from the store and computes the per-slot
summary statistics, spectra, cospectra and correlations that ``assess`` fits
its spectral-attenuation models to.

Keeping the two apart matters because they answer to different things. What
onboarding produces depends only on the raw files and the metadata timeline;
what reduction produces depends additionally on the fixed pre-processing recipe
below, and is what a re-derivation has to redo when that recipe changes. Fusing
them meant a store could not be re-reduced without re-reading every raw file,
and a recipe change was indistinguishable from a data change.

The reduction pipeline's method choices are **hardcoded** here, deliberately:
the products under ``<store>/ec/reduction/`` are a canonical reference for
``assess`` and must not drift with the user's flux-processing config. The
user's ``[raw]`` knobs apply to ``fluxit process`` only.
"""
from __future__ import annotations

import collections
import hashlib
from dataclasses import dataclass
import logging
import statistics
import time
from datetime import UTC, datetime
from typing import Any, Dict

import numpy as np
import pandas as pd

from fluxit import atomic
from fluxit.aggregates import SonicResults
from fluxit.columns import column_base, column_role_id
from fluxit.config import SysCfg
from fluxit.onboard_products import (
    compute_slot_summary, compute_slot_spectra, compute_degraded_covariances,
    spectral_columns, SpectralSettings, MEASURED_COUNTS_ATTR, finite_counts,
    MEASURED_MEANS_ATTR, measured_means, MEASURED_EXTREMES_ATTR, measured_extremes,
)
from fluxit.store import DEFAULT_SLOT_SECONDS, Store
from fluxit.steps.flux.spectral_assessment_io import write_diagnostics
from fluxit.steps.raw.despike_raw_data import spike_counts
from fluxit.steps.raw.filter_diagnostic_flags import diag_counts

logger = logging.getLogger("fluxit")

# Log the selected spectral-column set once per worker process.
_SPECTRAL_COLS_LOGGED = False

# Default number of workers for parallel reduction.
_DEFAULT_REDUCE_WORKERS = 4

# Bump when anything in the reduction's code or the products computed from it
# changes: a step's behaviour, a statistic, a product column. Every stored
# slot's reduction is then stale and will be recomputed, which is the point --
# the products under <store>/ec/reduction/ are only meaningful as the output
# of a known recipe, and a store that mixes two recipes is worse than one that
# is merely out of date. The recipe's SETTINGS -- every method and parameter,
# in fluxit.recipe.REDUCTION_RECIPE -- need no bump: their content is hashed
# into every fingerprint (recipe_signature), so a changed pin re-reduces by
# itself. The version is for what the dictionary cannot see.
#
# v2: ACF/CCF stored on the two-zone lag grid as float32 ndarrays
#     (CCF_DENSE_LAG_S / CCF_SPARSE_STRIDE in onboard_products.py).
# v3: HF/HD scale estimator pinned to qn_dec8 (exact Qn on every 8th
#     sample) instead of exact Qn — same estimand, ~half the reduce cost;
#     evidence in docs/evidence/2026-09-06-qn-study.md.
# 4: the summary carries the run-mean wind vector in the sonic frame before
#    rotation (wind_{u,v,w}_unrot), which the planar-fit assessment fits.
# 5: ambient columns (TA, PA, RH) are screened -- thresholds, despiking --
#    before the summary is taken, like science columns.
# 6: HF/HD scale estimator back to exact Qn. The compiled kernel
#    (qc_tests/_qn.pyx, docs/evidence/2026-09-11-qn-kernel.md) made exact
#    Qn cost what qn_dec8 did, and D. Vitale (2026-09-08) does not regard
#    the decimated statistic as formally Qn.
# 7: the summary keeps what the covmax timelag step found per gas column
#    (timelag_{actual,applied,nominal,min,max,method}_<col>): the input of
#    `fluxit assess timelag` (docs/design/timelag-optimisation.md).
# 8: var_<col> for U, V, W; the W-paired scalars are every registry gas
#    (N2O, NH3, ... were missing from a hardcoded list); `rh` also for an
#    open-path analyser (H2O molar density), which had none.
# 11: derive_sonic_temperature runs first in the reduction too: a sonic that
#     logs the speed of sound and no temperature now has T_SONIC = SOS^2 / 403
#     K in the summary's statistics, the ITC and the w'T' spectra (DESIGN.md
#     D14, 2026-10-19). Every store re-reduces once.
# 12: an all-missing spectral channel no longer makes scipy detrend discard
#     the entire interval's spectra/correlations, including unrelated pairs.
# 13: the summary's n_valid_<col> counts the samples measured and kept by the
#     screening, taken before interpolate_gaps fills the gaps (and so before
#     the time-lag shift); it counted the filled samples, so a slot with 17 %
#     of its CH4 read 100 % (fluxit-066, -076). The moments stay those of the
#     interpolated series, but are NaN below two measured samples, as below
#     two values. Every store re-reduces once.
# 14: under a bitmask diag_rule a negative status word is bad (a logger's
#     missing marker, never a status): an LI-7700 record whose word is
#     -2147483648 was kept by `bitmask 61216 0` and is now screened out
#     (fluxit-080). Every store re-reduces once.
# 15: the summary's `rh` is the slot's classing RH (`onboard_products.
#     classing_rh`): a raw-file RH column is no longer read (it may be a
#     cell's), each mean is the slot's own (a gap in PA no longer drops the
#     H2O and sonic samples beside it, and an all-NaN PA falls back to the
#     elevation's pressure instead of leaving no RH), and biomet RH is the
#     variable thermodynamics takes (fluxit-083). Every store re-reduces once.
# 16: the classing RH converts an H2O mole fraction to the mixing ratio
#     exactly, MF / (1 - MF); it took the one as the other, about 1 % of RH
#     low at 10 mmol/mol (fluxit-085). Every store re-reduces once.
# 17: the classing RH takes a PA further than 10 % from the pressure at the
#     site's elevation as missing (fluxit-086). Every store re-reduces once.
# 18: the summary keeps the classing RH's EC half as `rh_ec`, and `rh` is
#     redone over the whole summary after each reduction: a biomet RH that
#     fails its local day against the analyser gives way to `rh_ec`
#     (fluxit-090). Every store re-reduces once.
# 19: the summary keeps the EC half's slot means (`rh_ec_h2o`, `rh_ec_form`,
#     `rh_ec_ts`, `rh_ec_pa`), and where the whole run keeps its barometer
#     against the declared elevation (task 088) `rh` is redone from them at
#     the elevation the barometer implies, thermodynamics' pressure
#     (fluxit-092). Every store re-reduces once.
# 20: the plausibility screen bounds the analyser's cell temperatures
#     (T_CELL, T_CELL_IN, T_CELL_OUT: 200-373.15 K) and cell pressure
#     (PRESS_CELL: 0.1-150 kPa), converted to the column's own unit; the
#     summary's cell statistics are taken after it (fluxit-093). Every store
#     re-reduces once.
# 21: the classing RH takes thermodynamics' pressure (`thermodynamics.
#     slot_pressure`): the slot's `rh_ec` falls back to the elevation's
#     pressure by the ISA formula rather than Campbell & Norman's, and `rh`
#     is redone after every reduction under the project's formula with the
#     biomet PA thermodynamics takes (fluxit-097). Every store re-reduces once.
# 22: the cell bounds are applied ahead of the drift correction's mean shift
#     and the closed-path MD->MF conversion, which read the cell temperature
#     and pressure, rather than after them (fluxit-098). Every store
#     re-reduces once.
# 23: the classing RH's EC half takes thermodynamics' air temperature
#     (`thermodynamics.slot_air_temperature`: a biomet TA, else the EC
#     system's, each as judged against the sonic, else the corrected sonic);
#     the summary keeps the EC TA it took (`rh_ec_ta`, `rh_ec_ta_col`), and
#     `rh_ec` is rewritten after every reduction with the EC half under the
#     biomet TA and PA and the day verdicts (fluxit-101). Every store
#     re-reduces once.
# 24: where the classing RH's air temperature is the sonic, its vapour
#     pressure and humidity correction are thermodynamics' own
#     (`thermodynamics.ec_humidity`): the specific humidity rather than the
#     mass mixing ratio, an open path's e at the sonic as it is rather than
#     at a fixed point, and the driver's es (fluxit-105). Every store
#     re-reduces once.
# 25: where the air temperature is the sonic, an open path's vapour pressure
#     is its molar density's at the humidity-corrected sonic, solved together
#     with it (`plausibility.open_path_mole_fraction`), in thermodynamics and
#     so in `rh`, `rh_ec` and the biomet RH's day test (fluxit-107). Every
#     store re-reduces once.
# 26: the summary names the air temperature the EC half took,
#     `rh_ec_ta_source` (thermodynamics' TA_USED_SOURCE), beside the probe
#     the reduction saw, `rh_ec_ta_col` (fluxit-107). Every store re-reduces
#     once.
# 27: the classing RH's EC half (`rh`, `rh_ec`, `rh_ec_h2o/ts/pa/ta`) is
#     formed from the means of the samples measured and kept, taken with the
#     n_valid counts before the gap interpolation, as process averages its
#     statistics -- not from the filled series (fluxit-110). Every store
#     re-reduces once.
# 28: every spectral column's narrow peaks, found on its full-resolution
#     Welch spectrum before binning (`fluxit.spectral_peaks`), are stored in
#     the spectra rows (`PKF_`/`PKH_`/`PKW_`/`PKV_`/`PKS_<col>`, `psd_df`;
#     fluxit-114, DESIGN.md D26). No other product changes. Every store
#     re-reduces once.
# 29: the summary's wind and sonic temperature (u*, z/L, the wind variances,
#     every cov_w_<col>, the degraded w'T' covariances, CoFull_) are the first
#     anemometer's -- the sonic whose QC and wind the summary already
#     snapshots -- not whichever instrument's column of that name sorts last:
#     at ghg-week the LI-7200's flat Aux 1-4 inputs, declared u v w ts by
#     LI-COR's .metadata, took W and T_SONIC (fluxit-116). Stores with one
#     instrument declaring wind are unchanged. Every store re-reduces once.
# 30: no gas or pressure column is the last of its name (fluxit-118): every
#     analyser's gas columns get their cov_w_/var_ (two analysers measuring
#     one form used to give only the last one's, and the spectral assessment
#     asks for the first's); the classing RH takes the primary H2O
#     analyser's H2O (closed path first, as thermodynamics) and the sonic's
#     own PA, else the first. Stores with one analyser and one PA are
#     unchanged. Every store re-reduces once.
# 31: the degraded w'T' covariances are fluxit's own (`degH_undeg`,
#     `degH_0..8`, native) whatever the project's compatibility mode says,
#     and EddyPro's variant is stored beside them (`degH_ep_undeg`,
#     `degH_ep_0..8`) for the spectral assessment to take under
#     `degraded_cov = eddypro` (fluxit-120): the reduction reads no
#     compatibility setting. A store reduced in eddypro mode changes its
#     degH_*; every store re-reduces once.
# 32: biomet by a fixed rule, not the project's `[biomet] use_for_td` /
#     `[biomet.thermodynamics]` / day-test thresholds (fluxit-120): a biomet
#     TA, PA or RH is taken wherever it passes the light cleaning (bounds,
#     the day tests at their defaults, the RH slot screen
#     plausibility.biomet_rh_screen), else the EC estimate; the summary
#     records `rh_source`, `rh_biomet_rejected` and `rh_ec_pa_source` per
#     slot. Every store re-reduces once.
# 33: the stored cross-correlations (`correlations/`' CCF_<x>_<y>) are taken
#     on the slot as it stands just before the time-lag step -- rotated and
#     detrended, not yet shifted -- so they peak at the lag found rather than
#     at zero (Grey, 17 Nov; fluxit-140). The spectra, cospectra, ACFs and the
#     summary stay those of the compensated frame. Every store re-reduces once.
# 34: a sorbing gas on a closed path (H2O, NH3, ...) is decided in a window
#     found from the station's own data (Grey, 17 Nov; fluxit-156): a first
#     look up to 20 s (`timelag_firstlook_<col>`), the time-lag assessment of
#     those first looks per RH class, then the slots whose lag that window
#     moves re-reduced inside it (`_default_timelag_assessment`). Passive gases keep
#     EddyPro's window. Every store re-reduces once.
# 35: the summary keeps each column's per-slot extremes (fluxit-171, DESIGN.md
#     D34): `min_<col>` / `max_<col>` of the high-frequency samples n_valid
#     counts (screened and despiked, in the sonic's frame, before the gap
#     fill, the rotation and the time-lag shift), and
#     `min_bm_<var>` / `max_bm_<var>` / `n_valid_bm_<var>` over the stored
#     biomet records overlapping the slot. No other product changes.
# 36: the summary keeps the dry-air molar density thermodynamics would form
#     (fluxit-172, DESIGN.md D35): `dry_air_molar_density` [mol m-3], the
#     driver's RHO_DRY = (p - e) / (R T) from the classing RH's air state,
#     with `dry_air_pa_source` (PA_SOURCE_*), `dry_air_ta_source`
#     (TA_USED_SOURCE) and `dry_air_h2o_source` (biomet, ec, dry_air). The
#     sonic's means (`rh_ec_ts`, `rh_ec_pa`, `rh_ec_ta`) are kept with or
#     without an H2O column. No other product changes.
# 37: the windows a sorbing gas on a closed path is decided in (v34) come
#     from the half-hours whose |w'c'| clears the gas's minimum flux, the
#     spectral assessment's own, and an RH class too thin to resolve takes
#     the window of the nearest resolved drier class, fitted over both
#     (fluxit-175, timelag-optimisation.md decisions 13-14). The slots whose
#     lag the new windows move are reduced again; no other product changes.
# 38: a sorbing gas's first look keeps its own covariance beside it,
#     `timelag_firstcov_<col>` (w'c' at the first look's peak, formed as
#     cov_w_ is; NaN where the first look is), and the windows' votes read it
#     instead of cov_w_ at the lag the window then applied (fluxit-180,
#     timelag-optimisation.md decision 16): a fit at the defaults of the
#     reduced store is the saved default. Every store re-reduces once.
# 39: every gas is decided in its window, not only the sorbing ones on a
#     closed path (fluxit-182, timelag-optimisation.md decision 17): each gas
#     gets a first look (`timelag_firstlook_<col>`, `timelag_firstcov_<col>`;
#     a gas other than a sorbing one on a closed path in its physical window,
#     plain covmax's decision on the first pass), and the slots whose lag the
#     default time-lag assessment's window moves are reduced again inside it,
#     by RH class where the gas has classes. A gas the assessment does not
#     resolve keeps its first look. Every store re-reduces once.
# 40: every peak -- each gas's first look and its decision in its window --
#     is found on the first differences of w and the gas (the recipe's
#     `covmax_pw`, as `optimized` seeks at a run; fluxit-188,
#     timelag-optimisation.md decision 18). The covariance at the lag
#     (`timelag_firstcov_<col>`, `cov_w_<col>`) stays the plain signals'.
#     Beside each `CCF_` of w with a gas whose lag was sought, `correlations/`
#     keeps `DCCF_<x>_<y>`, the same on first differences, which a lag sought
#     again in the store (a user's reach, the spectral fit's relag) seeks on.
#     Every store re-reduces once.
# 41: v40's first differences reverted (fluxit-193, timelag-optimisation.md
#     decision 18's closing paragraph): every peak is found on the plain
#     cross-covariance again (the recipe's `covmax`, as `optimized` seeks at
#     a run), and a lag sought again in the store -- a user's reach, the
#     spectral fit's relag under `covmax` and `optimized` -- seeks on `CCF_`.
#     `DCCF_<x>_<y>` is still kept, for `covmax_pw` alone. Every store
#     re-reduces once.
# 42: the default time-lag windows of a molar-density (open-path) gas are
#     fitted to the half-hours whose flux clears the default minimum in the
#     column's own unit, mol m-2 s-1: the kinematic default times the
#     reduction's median dry-air density (fluxit-194). It was compared
#     unconverted, about 40 times too weak, so more noise peaks voted, and
#     the windows the reduction applies moved. Every store re-reduces once.
# 43: the reduction despikes and bounds the samples as the default pipeline
#     does (fluxit-196): vickers97 with the driver's defaults
#     (`despike_raw_data.VICKERS97_DEFAULTS`: window a sixth of the slot,
#     5 sigma + 0.1 per pass, 10 passes) instead of mauder13 (z 7, 10 passes),
#     and the sonic's bounds from `filter_physical_thresholds.DEFAULT_THRESHOLDS`
#     (U, V +-50, W +-10, T_SONIC 200-350 K) instead of +-30, +-5 and
#     233.15-323.15 K. The stored spectra, cospectra, first looks, the summary
#     and every default assessment now come from the samples a default run's
#     covariances do. Every store re-reduces once.
# 44: the default spectral assessment, which reduce fits and keeps in the
#     store, screens a molar-density (open-path) gas's covariance with
#     min_cov_w_gas / max_cov_w_gas in the column's own unit, mol m-2 s-1:
#     the kinematic bounds times the median dry-air density of the half-hours
#     (fluxit-198, the conversion fluxit-194 gave the time-lag minimum). Compared
#     unconverted they were about 40 times too permissive, and the cospectral
#     fit's power-spectral seed took those half-hours (csi-week: CO2's fc
#     1.664 -> 1.650 Hz). The reduction's own products do not change; the
#     default assessment is refitted only when the reduction changes, so every
#     store re-reduces once.
# 45: each gas has its own default minimum flux, the one the default time-lag
#     windows' votes and the default spectral assessment's screen both read
#     (spectral_assessment.default_min_cov_w_gas, fluxit-203): CH4 10 nmol m-2
#     s-1, N2O 1 nmol m-2 s-1 and N2O's for any gas but CO2 and H2O, which keep
#     theirs. Until then CH4 took CO2's 2 umol m-2 s-1, which no methane flux
#     reaches, so it had no votes and kept its first look. A gas whose window
#     now resolves is reduced again inside it, so its own stored products
#     change too (csi-week: CH4 0 -> 169 votes, the window it is reduced in
#     [-0.9, 0.9] -> [-0.6, 0.1] s; CO2 and H2O identical). Every store
#     re-reduces once.
# 46: the default spectral assessment fits the gases of every gas analyser,
#     each from its own analyser and on its own path (run._build_column_map,
#     fluxit-204); it read the first analyser's alone, so a second analyser's
#     gas had no fit and its flux was declined `no_fc` (csi-week: the LI-7700's
#     CH4). The reduction's own products do not change; the default assessment
#     is refitted only when the reduction changes, so every store re-reduces
#     once. A station with one gas analyser gets the same assessment.
# 47: the summary keeps, per half-hour and per instrument a diagnostic rule
#     screens, the records the rule dropped, `nrex.diag.<handle>` (0 where it
#     dropped none; the records are `n_total_<col>`), fluxit-233. The
#     screening's count was computed but not kept, so no plot of the store
#     could show it. No other product changes. Every store re-reduces once.
# 48: a declared nominal time lag keeps its sign (fluxit-242): the first
#     look's window is placed round the signed nominal, an open path's
#     centred on it, and a closed path's floor of 0 goes for a declared
#     negative nominal (`compensate_timelag.floors_at_zero`). A station with
#     no declared nominal, or a closed path with a positive one, reduces to
#     the same products; an open path with a declared nominal, or a negative
#     one on either path, gets other first looks. Every store re-reduces once.
# 49: the Mahrt (1998) ratio in the summary (`qc_m98_<flux>`) divides the
#     sixth record's within-record spread by its own number of segments less
#     one, as Mahrt's Eq. 8 and records 1-5 do, not by the slot's 36
#     segments as RFlux's `mahrt()` does (fluxit-243, DESIGN.md D37). A
#     half-hour with all six records (at most 30 pairs missing at 10 Hz)
#     gets a lower ratio, about 10 % with six similar records, and the
#     default spectral assessment's quality gate reads it. Every store
#     re-reduces once.
# 50: any declared nominal time lag lifts a closed path's floor of 0, not
#     only a negative one; a nominal fluxit estimates from the tube keeps it
#     (fluxit-244, DESIGN.md D38). The summary records per gas whether the
#     nominal was declared (`timelag_declared_<col>`), which the second pass
#     and the time-lag assessment's re-seek read. A closed path with a
#     declared positive nominal gets other first looks; a station with no
#     declared nominal reduces to the same numbers. Every store re-reduces
#     once.
# 51: beside each ACF_<col>, the autocovariance of the same series
#     (ACV_<col>, unbiased at every lag, in the column's units squared) and
#     the half-hour's white noise by Lenschow, Wulfmeyer & Senff (2000): the
#     autocovariance at lags 1-5 samples fitted with R0 - C tau^(2/3) and
#     extrapolated to lag 0 (NOISE_VAR_/STD_/R0_/C_/LAGS_/WHY_<col>,
#     fluxit.lenschow_noise; fluxit-247). Nothing else moves. Every store
#     re-reduces once.
# 52: the summary keeps each despiked column's spike count, `spikes_<col>`:
#     the samples the despiker replaced or removed in the half-hour
#     (`despike_raw_data.spike_counts`; fluxit-253). The despiker counted
#     them but the reduction dropped the count. No other product changes.
#     Every store re-reduces once.
# 53: the white-noise fit (51) is a straight line R0 - C tau by default,
#     R0 - C tau^(2/3) only under `onboarding.noise_fit = two_thirds`
#     (fluxit-264, DESIGN.md D40), and every column keeps the form it was
#     fitted with (NOISE_FORM_<col>): NOISE_VAR_/STD_/R0_/C_/SE_/WHY_ move,
#     and NOISE_C_ is in units squared per s under the line. Nothing else
#     moves. Every store re-reduces once.
# 54: the Gill R2 is made right-handed, u inverted and then the Gills' 30
#     degree turn for every wref (`[sa.r2]` negate_u, uv_rotation_always;
#     fluxit-266). Its u and v, and everything the reduction derives from
#     them, move; no other sonic's do. The instrument registry is not in the
#     fingerprint, so only the version reaches an R2 store. Every store
#     re-reduces once.
# 55: the TGA200A's cell is Campbell's published one, 12.7 mm inner diameter
#     (was 13.2) and 3.1 kPa (was a 2 kPa placeholder; fluxit-269). The
#     covmax step's nominal-lag fallback counts the cell's volume
#     (`compensate_timelag._tube_transit_time`), so a TGA200A store without
#     a physical_delay moves its nominal lag and window (801 -> 742 ms of cell
#     transit at 15 L/min); no other analyser's do. The registry is not in the
#     fingerprint, so only the version reaches a TGA200A store. Every store
#     re-reduces once.
# 56: a trace gas's molar density (any species without its own
#     concentration type in species.ini: CH4, N2O, ...) takes a repeat
#     tolerance of 1e-3 umol/m3 and a scale floor of 1e-2 umol/m3, as its
#     mixing ratio takes 1e-3 nmol/mol, instead of CO2's 1e-3 mmol/m3
#     (`qc_tests._common.repeat_tol_for`; fluxit-270). An open-path CH4's
#     HD5/HD10 are computed again (they were NaN: nearly every sample read
#     as a repeat), and its HF5/HF10/KID and the despiker's floor move. CO2,
#     H2O and every mixing ratio are unchanged. Every store re-reduces once.
REDUCTION_RECIPE_VERSION = 56


#: The representation of every stored spectrum: Welch segments of
#: max(256, N/8) samples, a Hann taper, 100 log-spaced bins, no truncation to
#: a power of two. Part of the recipe, not of the project (fluxit-111, D5101):
#: the spectral and planar-fit assessments are fitted to what the reduction
#: stores, and an assessment belongs to a pipeline, so what it is fitted to
#: may not depend on any one pipeline's settings. A change here is a change of
#: the recipe -- bump ``REDUCTION_RECIPE_VERSION``.
SPECTRAL_REPRESENTATION = {"n_bins": 100, "nperseg_mode": "welch",
                           "window": "hann", "power_of_two": False}


def _build_spectral_settings(cfg: dict) -> SpectralSettings:
    """The reduction's ``SpectralSettings``: ``SPECTRAL_REPRESENTATION`` over
    the slot length (every product is per slot), and the white-noise fit's
    form, ``onboarding.noise_fit`` (``lenschow_noise.form_from``; it changes
    the ``NOISE_*`` keys only, and is in the fingerprint when off its
    default, ``recipe.project_signature``).

    Detrending is handled by the pipeline (``raw.detrend_raw_data``),
    not inside the FFT.
    """
    from fluxit.lenschow_noise import form_from
    slot_min = cfg.get("time.slot_minutes")
    flux_avrg_period_s = (float(slot_min) * 60.0 if slot_min is not None
                          else float(DEFAULT_SLOT_SECONDS))
    return SpectralSettings(flux_avrg_period_s=flux_avrg_period_s,
                            noise_fit=form_from(cfg),
                            **SPECTRAL_REPRESENTATION)


def reduction_signature(cfg: dict | None) -> dict:
    """What the reduction's products are the output of: the recipe (its
    version and the hash of its pins) and the slot length.

    The manifest records it in the period's record when a reduction of that
    period completes (``Manifest.reduction_for(slot_seconds).signature``) and
    the spectral assessment records the one it read, so ``run`` can tell an
    assessment fitted on products the store no longer holds, and ``assess``
    can refuse a period reduced under another recipe.
    """
    from fluxit.recipe import recipe_signature
    return {"recipe": REDUCTION_RECIPE_VERSION,
            "recipe_hash": recipe_signature(),
            "slot_seconds": _slot_seconds(cfg)}


def _slot_seconds(cfg: dict | None) -> int:
    """The flux averaging period the reduction is computed over
    (:func:`fluxit.store.slot_seconds_of`). Every product is per slot -- a
    60-minute cospectrum is not the mean of two 30-minute ones -- so the
    store keeps one reduction per period (``Store.reduction_dir_for``)."""
    from fluxit.store import slot_seconds_of
    return slot_seconds_of(cfg)


@dataclass(frozen=True)
class ReductionStatus:
    """Whether a project's averaging period has a reduction and whether it is
    current (:func:`reduction_status`).

    ``exists``: the period's products are on disk and the manifest holds its
    record. ``current``: it exists, it was reduced under this recipe, and
    every slot of the record is reduced from what the store holds now (no
    stale slot). ``stale`` and ``total`` count the slots; ``reason`` says
    in words why it is not current ("" when it is).
    """

    slot_seconds: int
    exists: bool
    current: bool
    stale: int
    total: int
    reason: str


def reduction_status(store: Store, cfg: dict) -> ReductionStatus:
    """Whether ``cfg``'s averaging period has a reduction in ``store`` and
    whether ``reduce`` would leave it as it is. Reads the manifest and the
    metadata timeline and computes every slot's fingerprint as ``reduce``
    does (from the reduction's own view of ``cfg``); changes nothing."""
    from fluxit.recipe import build_reduction_cfg

    red_cfg = build_reduction_cfg(cfg)
    seconds = _slot_seconds(red_cfg)
    minutes = f"{seconds / 60:g} min"
    record = store.manifest.reduction_for(seconds)
    total = len(slot_jobs(store, seconds))
    if record is None or not _products_exist(store, seconds):
        return ReductionStatus(seconds, False, False, total, total,
                               f"not computed yet for {minutes}")
    if record.signature != reduction_signature(red_cfg):
        return ReductionStatus(seconds, True, False, total, total,
                               f"computed for {minutes} under another reduction recipe")
    stale = len(_stale_slots(store, _slot_fingerprints(store, red_cfg), seconds))
    if stale:
        return ReductionStatus(seconds, True, False, stale, total,
                               f"{stale} of {total} slots out of date for {minutes}")
    return ReductionStatus(seconds, True, True, 0, total, "")


@dataclass(frozen=True)
class SlotJob:
    """One slot to reduce: when, how long, and which stored files it reads."""
    timestamp: int
    seconds: int
    source_file: str        # the slot's files, ';'-joined (one, usually)
    file_id: str
    date_str: str


def slot_jobs(store: Store, slot_seconds: int) -> list[SlotJob]:
    """Every slot of the record that holds samples, in time order."""
    rng = store.time_range()
    if rng is None:
        return []
    first = rng[0] - rng[0] % slot_seconds
    jobs = []
    for ts in range(first, rng[1] + 1, slot_seconds):
        files = store.slot_files(ts, slot_seconds)
        if files:
            jobs.append(SlotJob(
                ts, slot_seconds, ";".join(f.source_file for f in files),
                f"{files[0].date_str}_{files[0].row_group}", files[0].date_str))
    return jobs

#: The bases the summary takes from the sonic, never from another instrument.
_SONIC_BASES = ("U", "V", "W", "T_SONIC")


def _build_vid_map(d: pd.DataFrame) -> dict[str, str]:
    """Build a VID base-name -> column-name mapping from a harmonized DataFrame.

    After onboarding, columns are VID names like 'U@A', 'CO2_MIXING_RATIO@B'.
    This maps the base name (before @) to the full column name. The wind
    and the sonic temperature are the summary's sonic's
    (``d.attrs["_sonic_cols"]``, which ``_run_reduction_pipeline`` leaves
    naming the first anemometer), wherever another instrument declares a
    column of the same name: LI-COR's ``.metadata`` declares an LI-7200's
    Aux 1-4 inputs as u, v, w, ts (``U@B`` ... ``T_SONIC@B`` beside the
    sonic's ``@A``), and the stored columns are sorted, so the name alone
    took the analyser's flat inputs (fluxit-116).
    """
    vid_map: dict[str, str] = {}
    for col in d.columns:
        if "@" in col:
            base = col.split("@")[0]
            vid_map[base] = col
        else:
            vid_map[col] = col
    sonic_cols = d.attrs.get("_sonic_cols")
    if isinstance(sonic_cols, dict):
        for base in _SONIC_BASES:
            col = sonic_cols.get(base)
            if col and col in d.columns:
                vid_map[base] = col
    return vid_map


#: The H2O forms in thermodynamics' order of preference
#: (``thermodynamics._H2O_FORM_PREFERENCE``): the open path's density last
#: (recipe v8).
_H2O_BASES = ("H2O_MIXING_RATIO", "H2O_MOLE_FRACTION", "H2O_MOLAR_DENSITY")


def _project_h2o_column(d: pd.DataFrame, md: dict) -> str | None:
    """The H2O column thermodynamics takes: the primary H2O analyser's
    (``run._resolve_primary_h2o_ga`` -- a closed path first, else the first
    analyser with H2O; the reduction is every project's, so never a
    project's ``output.primary_h2o_gas_analyzer``), in the preferred form;
    else the first H2O column of the frame. Never the last of a name: two
    analysers measuring one form both store ``H2O_MIXING_RATIO@<handle>``
    (fluxit-118)."""
    from fluxit.run import _resolve_primary_h2o_ga
    ga = _resolve_primary_h2o_ga({}, md, d)
    for base in _H2O_BASES:
        if ga and f"{base}@{ga}" in d.columns:
            return f"{base}@{ga}"
    for base in _H2O_BASES:
        col = next((c for c in d.columns if column_base(c) == base), None)
        if col:
            return col
    return None


def _pressure_column(d: pd.DataFrame, T_col: str | None) -> str | None:
    """The EC pressure column, in ``thermodynamics.ec_pressures``' order:
    the sonic's own, then the first of the frame -- never the last of the
    name (fluxit-118)."""
    sonic = column_role_id(T_col) if T_col else None
    if sonic and f"PA@{sonic}" in d.columns:
        return f"PA@{sonic}"
    return next((c for c in d.columns if column_base(c) == "PA"), None)


def _find_special_cols(
    vid_map: dict[str, str],
    d: pd.DataFrame | None = None,
    md: dict | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Find the sonic temperature, pressure and H2O columns the slot's
    classing RH (``onboard_products.classing_rh``) is estimated from.

    With the frame and its metadata the H2O is the project's analyser's and
    the pressure the sonic's own or the first; without them (a frame with
    one column per name) each is the one ``vid_map`` names. ``P`` is never
    pressure (biomet: precipitation)."""
    T_col = vid_map.get("T_SONIC") or vid_map.get("TS")
    if d is not None:
        return (T_col, _pressure_column(d, T_col),
                _project_h2o_column(d, md if md is not None else {}))
    P_col = vid_map.get("PA")
    h2o_col = next((vid_map[b] for b in _H2O_BASES if vid_map.get(b)), None)
    return T_col, P_col, h2o_col

def _spectral_snapshot(d: pd.DataFrame, taken: dict) -> dict[str, np.ndarray]:
    """Copies of ``d``'s spectral columns not already in ``taken``: the
    series as they stand just before the time-lag step."""
    numeric = [c for c in d.columns if pd.api.types.is_numeric_dtype(d[c])]
    return {c: d[c].to_numpy(dtype=float, copy=True)
            for c in spectral_columns(numeric) if c not in taken}


def _keep_shifted(before: dict[str, np.ndarray], d: pd.DataFrame,
                  pre_lag: dict) -> None:
    """Into ``pre_lag``, the snapshot's columns that the time-lag step
    changed (the series it shifted), as they were before it; the columns it
    left alone are the frame's own and are not kept twice."""
    for col, series in before.items():
        if col not in d.columns:
            continue
        now = d[col].to_numpy(dtype=float)
        if len(now) != len(series) or not np.array_equal(now, series, equal_nan=True):
            pre_lag[col] = series


def _run_reduction_pipeline(cfg, md, d, pre_lag: dict | None = None):
    """Run the reduction's share of the raw pipeline, under the recipe.

    The steps are ``steps.raw.pipeline.RAW_PIPELINE``'s -- the one sequence
    ``fluxit process`` also runs -- taken up to the reduction's stop point
    and without the ones marked omitted there (``pipeline.reduction_steps``):
    the cell bounds → drift mean shift → MF→MR (auto) → diagnostic flags →
    adjust anemometer coordinates → the other physical thresholds →
    vickers97 despike → QC pre-interp (fmr/lgd/lsr/n0)
    → linear gap interpolation → double rotation → block detrending →
    covmax time-lag compensation → QC post-timelag (m98/itc/cov_ws/IPT);
    and without the hooks. What they read is ``fluxit.recipe``'s closed
    recipe: ``cfg`` is the project's configuration, of which only the
    allowed keys cross (``build_reduction_cfg``), or already that view.

    This is NOT the user's flux-processing pipeline. Every method and every
    parameter is the recipe's, so that the products in
    ``<store>/ec/reduction/<slot seconds>/`` (summary.parquet, spectra/,
    correlations/) are a canonical reference for ``assess`` and do not vary with the project.
    The user's ``[raw]`` knobs apply to ``fluxit process`` only, and the FFT
    parameters are the recipe's too (``SPECTRAL_REPRESENTATION``).

    ``pre_lag``, when given, is filled with the spectral columns the time-lag
    step shifted, each as it stood just before the step (rotated,
    detrended, not yet shifted): the series the stored cross-correlations
    are taken from (recipe v33), so that they peak at the lag found rather
    than at zero. A column takes its copy at the first anemometer's step
    that shifts it. Nothing is re-run for it: one copy of the spectral
    columns per step, of which the unshifted are dropped again.

    Returns
    -------
    d : pd.DataFrame
        Processed DataFrame. ``d.attrs[MEASURED_COUNTS_ATTR]`` holds each
        numeric column's finite count as it stood just before the first
        sonic anemometer's ``interpolate_gaps``: the samples measured and
        kept by the screening, which ``compute_slot_summary`` reports as
        ``n_valid`` (the frame itself counts the filled samples too).
        ``d.attrs[MEASURED_MEANS_ATTR]`` holds their means, taken at the
        same point, from which the summary forms the classing RH (task 110),
        and ``d.attrs[MEASURED_EXTREMES_ATTR]`` their minimum and maximum,
        the summary's ``min_``/``max_`` (recipe 35).
        Absent when the step never ran.
    qc_raw : dict[str, Any]
        Snapshot of ``res.raw["qc.*"]``, ``TIMELAG_*``, the instruments'
        ``nrex.diag.<handle>`` and the columns' ``spikes_<col>`` from the
        first sonic anemometer, used by the caller to persist ITC / M98 /
        the covmax lags / the diagnostic drops / the spike counts into the
        slot summary row. Empty dict if the pipeline failed
        before QC ran.
    wind : dict[str, Any]
        ``WD`` / ``WD_SIGMA`` and the run-mean ``U_UNROT`` / ``V_UNROT`` /
        ``W_UNROT`` from the first sonic anemometer, computed by
        ``compute_wind_direction`` **before** the rotation. The summary cannot
        derive these from ``d`` afterwards: double rotation aligns u with the
        mean wind and zeroes mean v, so a direction taken from the returned
        frame is 180 degrees for every slot. Empty dict if the pipeline failed
        before the rotation step ran.
    """
    from fluxit.context import build_slot_context
    from fluxit.recipe import build_reduction_cfg
    from fluxit.run import _attach_sa_context, _build_sa_index
    from fluxit.steps.raw.pipeline import reduction_steps

    # The recipe's view, copied per slot so that nothing a driver sets on it
    # outlives the slot -- and nothing reaches the caller's cfg, which is
    # the run's own (776a5ce).
    rcfg = build_reduction_cfg(cfg).copy()
    # The slot's time on the frame, as the loaders of `process` put it: the
    # drift correction places the slot between its anchors by it.
    if d.attrs.get("_slot_timestamp") is None and md.get("_slot_epoch_utc") is not None:
        d.attrs["_slot_timestamp"] = md["_slot_epoch_utc"]

    qc_raw: Dict[str, Any] = {}
    wind: Dict[str, Any] = {}
    measured: dict[str, int] | None = None
    means: dict[str, float | None] = {}
    extremes: dict[str, tuple[float, float]] = {}
    try:
        slot_ctx = build_slot_context(md, rcfg)
        md['_slot_ctx'] = slot_ctx
        md['z'] = slot_ctx.z
        md['d'] = slot_ctx.d

        sa_index = _build_sa_index(md, d)
        if not sa_index:
            return d, qc_raw, wind

        for i, (sa_id, sa_info) in enumerate(sa_index.items()):
            res = SonicResults(anemometer_id=sa_id)
            _attach_sa_context(d, sa_id, sa_info)

            for step in reduction_steps():
                # The samples measured and kept by the screening, counted
                # before the interpolation fills the gaps between them
                # (recipe v13): what the summary reports as n_valid.
                if measured is None and step.name == "interpolate_gaps":
                    measured = finite_counts(d)
                    # ... and their means, which the classing RH is formed
                    # from, as process averages its statistics (task 110).
                    means = measured_means(d)
                    # ... and their extremes, the summary's min_/max_
                    # (recipe 35).
                    extremes = measured_extremes(d)
                before = (_spectral_snapshot(d, pre_lag)
                          if pre_lag is not None and step.name == "compensate_timelag"
                          else None)
                rcfg, md, d, res = step.driver(rcfg, md, d, res, **step.kwargs)
                if before:
                    _keep_shifted(before, d, pre_lag)

            # Snapshot QC values from the first SA. The summary row is a
            # single per-slot record; multi-SA persistence is not yet
            # supported (revisit when assess gains multi-SA awareness).
            # Also what the covmax timelag step found per gas column
            # (TIMELAG_*), persisted as timelag_* summary columns since
            # recipe v7 -- the input of the time-lag assessment.
            if i == 0:
                # Its columns as the steps left them (derive_sonic_temperature
                # adds a T_SONIC derived from the speed of sound).
                first_sonic = (sa_id, {"cols": dict(d.attrs.get("_sonic_cols")
                                                    or sa_info.get("cols") or {})})
                qc_raw = {k: v for k, v in res.raw.items()
                          if k.startswith("qc.") or k.startswith("TIMELAG_")}
                # ... and the records each instrument's diagnostic rule
                # dropped, per instrument (recipe 47): the summary keeps them
                # as `nrex.diag.<handle>`. The per-column copies are left out,
                # every one equals its instrument's.
                qc_raw.update(diag_counts(res.raw, d))
                # ... and the samples the despiker replaced or removed, per
                # column (recipe 52): the summary keeps them as
                # `spikes_<col>`.
                qc_raw.update(spike_counts(res.raw, d))
                # Taken from res.tu, which compute_wind_direction filled in
                # before correct_anemometer_tilt rotated anything. res.tu is not
                # Pint-wrapped, unlike res.raw.
                wind = {k: res.tu[k] for k in ("WD", "WD_SIGMA")
                        if k in res.tu}
                # The same step's pre-rotation means (sonic frame, after the
                # axis adjustment), Pint-wrapped in res.raw: the planar-fit
                # assessment fits its plane to these.
                from fluxit.steps.raw.compute_wind_direction import _as_float
                for k in ("U_UNROT", "V_UNROT", "W_UNROT"):
                    if k in res.raw:
                        wind[k] = _as_float(res.raw[k], float("nan"))

        # The summary is the first anemometer's (its QC and wind above): leave
        # the frame naming its columns for _build_vid_map, after the loop
        # has attached the others'.
        _attach_sa_context(d, *first_sonic)
        if measured is not None:
            d.attrs[MEASURED_COUNTS_ATTR] = measured
            d.attrs[MEASURED_MEANS_ATTR] = means
            d.attrs[MEASURED_EXTREMES_ATTR] = extremes
        return d, qc_raw, wind
    except Exception:
        # Not swallowed at debug level: everything above -- rotation,
        # despiking, thresholds, time lag -- decides what the summary,
        # the spectra and the cospectra are computed from. Returning the
        # raw frame here stored an unrotated, unscreened slot as reduced,
        # which no consumer could tell from a good one.
        logger.exception(
            "Reduction pipeline failed for this slot; refusing to reduce it "
            "from unprocessed data.")
        raise

#: The prefix of EddyPro's variant of the degraded covariances in the summary
#: (``degH_ep_undeg``, ``degH_ep_0..8``) beside fluxit's own ``degH_*``.
DEGRADED_COV_EDDYPRO_PREFIX = "degH_ep_"


def _degraded_covariance_columns(d_proc: pd.DataFrame, w_col: str | None,
                                 t_col: str | None, fs: float) -> dict[str, float]:
    """The slot's degraded w'T' covariances, both variants: fluxit's own
    (``degH_*``, ``compute_degraded_covariances`` native) and EddyPro's
    (``degH_ep_*``, its DC term and one-bin-high IIR). The reduction reads
    no compatibility setting; ``{}`` where the covariance cannot be formed."""
    if not (w_col and t_col and w_col in d_proc.columns and t_col in d_proc.columns):
        return {}
    out: dict[str, float] = {}
    try:
        # Copies: the function fills NaN gaps in place.
        w = d_proc[w_col].to_numpy(dtype=float)
        ts = d_proc[t_col].to_numpy(dtype=float)
        out.update(compute_degraded_covariances(w.copy(), ts.copy(), fs, eddypro_dc=False))
        ep = compute_degraded_covariances(w.copy(), ts.copy(), fs, eddypro_dc=True)
        out.update({DEGRADED_COV_EDDYPRO_PREFIX + k[len("degH_"):]: v for k, v in ep.items()})
    except Exception:  # the slot then has no Ibrom record, as before
        logger.debug("Degraded covariances unavailable for this slot.", exc_info=True)
        return {}
    return out


def _summary_epoch(row: dict) -> int:
    """A summary row's slot start as UTC epoch seconds, the biomet bundle's
    key."""
    return int(pd.Timestamp(row["timestamp"]).timestamp())


def _overlay_biomet_on_summary(cfg: dict, summary_rows: list[dict],
                               biomet) -> int:
    """Overlay a loaded biomet bundle onto reduction summary rows.

    Two distinct effects, matching EddyPro:

    * ``bm_<var>`` columns are echoed onto every matched row **always** — like
      EddyPro echoing biomet to its output — independent of thermodynamic use.
      Beside each, ``min_bm_<var>`` / ``max_bm_<var>`` / ``n_valid_bm_<var>``:
      the lowest and highest stored record overlapping the slot and how many
      finite ones there were (``biomet.extremes``; the reduction applies no
      processing to the echo, so these are the values as onboarded).
    * The working ``rh`` (which the H2O spectral classification sorts on;
      ``spectral_assessment`` reads ``row['rh']``) is replaced by biomet RH
      **only when ``use_for_td.RH`` is set**: the biomet half of the slot's
      classing RH (``onboard_products.classing_rh``, whose EC half
      ``_add_rh`` stored), ``biomet_classing_rh`` -- the variable
      thermodynamics takes, in range -- so the reduction, the time lag and
      the spectral correction class a slot by one RH.

    EddyPro's ``biom_rh=-1`` (its equivalent of ``use_for_td.RH=false``) means
    it reads biomet but still computes RH from EC data — so FluxIT must not
    override RH just because biomet was ingested. Returns the number of rows
    overlaid.
    """
    if not (biomet and biomet.enabled and biomet.by_slot):
        return 0

    from fluxit.onboard_products import biomet_classing_rh

    n_overlay = 0
    for row in summary_rows:
        ts_epoch = _summary_epoch(row)
        bm = biomet.by_slot.get(ts_epoch)
        if bm is None:
            continue
        # Substitute biomet RH only when configured for TD use, and in range.
        bm_rh = biomet_classing_rh(cfg, bm)
        if bm_rh is not None:
            row["rh"] = bm_rh
        # Echo all biomet vars (bm_ prefix), unconditionally.
        for var, val in bm.items():
            row[f"bm_{var}"] = val
        # ... and their extremes over the stored records that overlap the
        # slot, with how many there were (recipe 35). Named min_bm_ etc., not
        # bm_min_: every bm_ column is read as a biomet variable.
        for var, (lo, hi, n) in (biomet.extremes.get(ts_epoch) or {}).items():
            row[f"min_bm_{var}"] = lo
            row[f"max_bm_{var}"] = hi
            row[f"n_valid_bm_{var}"] = n
        n_overlay += 1
    return n_overlay

# ──────────────────────────────────────────────────────────────────────
# Per-slot worker (top-level for multiprocessing pickling)
# ──────────────────────────────────────────────────────────────────────

_REDUCE_STATE: Dict[str, Any] = {}


def _init_reduce_worker(md_index=None, progress_queue=None) -> None:
    """Prepare one reduction worker: cap BLAS threads, cache the metadata.

    ``md_index`` is the store's ``SlotMetadata`` (a metadata index is still
    accepted). It is constant for the whole reduction and read-only in the
    worker, and large enough that pickling it once per slot would dominate
    the dispatch cost. It goes through ``initargs`` instead — once per worker.

    ``progress_queue`` (``onboard_progress.ReadProgress.queue``) receives one
    item per slot the worker finishes, failed ones included, so the
    orchestrator can count slots as they complete rather than in the order
    it consumes their results.

    BLAS capping is delegated to ``run._init_pool_worker``, whose no-argument
    form is documented as touching nothing but the thread-count environment.
    Reduction keeps its own state dict rather than borrowing that one so that
    running it in-process (the serial path, and the tests) cannot disturb state
    a later ``process`` phase depends on.
    """
    from fluxit.run import _init_pool_worker
    _init_pool_worker()
    if md_index is not None:
        _REDUCE_STATE["md_index"] = md_index
    _REDUCE_STATE["progress"] = progress_queue


def _reduce_md_index() -> dict:
    try:
        return _REDUCE_STATE["md_index"]
    except KeyError:
        raise RuntimeError(
            "_reduce_one_slot: the metadata index is not available in this "
            "worker. The pool must be built with initializer=_init_reduce_worker "
            "and initargs=(md_index,)."
        ) from None


def _reduced_slot(store_root, entry: SlotJob, cfg, md_index, lag_windows=None):
    """One slot read back from the store and run through the fixed
    reduction pipeline: ``(d_proc, qc_raw, wind, md, ts_label, pre_lag)``,
    or None for a slot that reads back empty. ``pre_lag`` holds the columns
    the time-lag step shifted, as they were before it
    (``_run_reduction_pipeline``). ``cfg`` is the reduction's view
    (``recipe.build_reduction_cfg``). ``lag_windows`` are the windows
    ``_default_timelag_assessment`` found for the slot's gases
    (``{col: (min_s, max_s, median_s, class)}``); without one a gas is
    decided by its first look."""
    ts_utc = entry.timestamp
    # Restricted to the columns the slot's raw files actually had: what
    # is stored is padded to the store-wide schema, and reducing phantom
    # all-NaN columns would invent summary and spectra entries for
    # variables this slot never measured.
    store = Store.open_for_reading(store_root)
    d = store.read_slot_as_stored(ts_utc, entry.seconds)
    if d.empty:
        return None

    from fluxit.slot_metadata import slot_metadata_at
    _md_flat, md = slot_metadata_at(md_index, ts_utc)

    ts_label = datetime.fromtimestamp(ts_utc, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")
    md['_slot_epoch_utc'] = ts_utc
    md['_slot_label_local'] = ts_label  # UTC string during reduction
    md['_slot_minutes'] = entry.seconds // 60
    if lag_windows:
        from fluxit.steps.raw.compensate_timelag import LAG_WINDOWS_MD_KEY
        md[LAG_WINDOWS_MD_KEY] = dict(lag_windows)

    # Run the fixed reduction pipeline (rotation, filtering, etc.)
    pre_lag: dict[str, np.ndarray] = {}
    d_proc, qc_raw, wind = _run_reduction_pipeline(cfg, md, d, pre_lag)
    return d_proc, qc_raw, wind, md, ts_label, pre_lag


def slot_full_resolution(store: Store, cfg: dict, ts_utc: int,
                         columns: list[str] | None = None) -> dict:
    """One slot's full-resolution autospectra and their narrow-peak search,
    as the reduction forms them before binning (DESIGN.md D26): the slot is
    read back from the store and run through the same pipeline, metadata,
    sampling frequency and spectral settings as ``reduce_store`` uses.
    ``cfg`` is the project's; the slot is the one of its averaging period
    starting at ``ts_utc``. Returns ``{column: {f, psd, background,
    threshold, dof, peaks}}`` (``onboard_products.full_resolution_spectra``)
    for ``columns`` (default: every spectral column). Raises ``ValueError``
    where the store holds no such slot."""
    from fluxit.metadata import build_md_struct
    from fluxit.onboard import resolve_onboard_sampling_frequency
    from fluxit.onboard_products import full_resolution_spectra
    from fluxit.recipe import build_reduction_cfg
    from fluxit.slot_metadata import SlotMetadata

    rcfg = build_reduction_cfg(cfg)
    seconds = _slot_seconds(rcfg)
    ts_utc = int(ts_utc)
    files = store.slot_files(ts_utc, seconds)
    if not files:
        raise ValueError(f"The store holds no {seconds / 60:g}-minute slot "
                         f"starting at {ts_utc} (UTC epoch s).")
    entry = SlotJob(ts_utc, seconds, ";".join(f.source_file for f in files),
                    f"{files[0].date_str}_{files[0].row_group}", files[0].date_str)
    store_md = SlotMetadata.from_store(store)
    fs = resolve_onboard_sampling_frequency(
        build_md_struct(store_md.state(store_md.state_index_at(ts_utc))), rcfg)
    reduced = _reduced_slot(store.root, entry, rcfg, store_md,
                            _stored_lag_windows(store, seconds).get(ts_utc))
    if reduced is None:
        raise ValueError(f"The slot starting at {ts_utc} reads back empty.")
    d_proc = reduced[0]
    numeric = [c for c in d_proc.columns if pd.api.types.is_numeric_dtype(d_proc[c])]
    cols = spectral_columns(numeric)
    if columns is not None:
        cols = [c for c in cols if c in set(columns)]
    return full_resolution_spectra(d_proc, cols, fs, _build_spectral_settings(rcfg))


def _reduce_one_slot(args):
    """Reduce one slot (``_reduce_slot_result``) and, whatever it returns or
    raises, tell the progress queue the worker was given that the slot is
    done. Top-level function for ProcessPoolExecutor compatibility."""
    try:
        return _reduce_slot_result(args)
    finally:
        progress = _REDUCE_STATE.get("progress")
        if progress is not None:
            progress.put(args[1].timestamp)


def _reduce_slot_result(args):
    """Reduce one slot: read its chunks back, run the fixed pipeline, summarize.

    Parameters
    ----------
    args : tuple
        ``(store_root, slot_job, cfg, fs)``.

    Returns
    -------
    dict with keys ``summary``, ``spectra``, ``ts_utc``, ``source_file``,
    or ``error`` if the slot could not be reduced.
    """
    store_root, entry, cfg, fs, *windows = args
    try:
        ts_utc = entry.timestamp
        reduced = _reduced_slot(store_root, entry, cfg, _reduce_md_index(),
                                windows[0] if windows else None)
        if reduced is None:
            return {'error': 'slot read back empty', 'filename': entry.source_file}
        d_proc, qc_raw, wind, md, ts_label, pre_lag = reduced

        p_name = entry.source_file
        file_id = entry.file_id
        # Compute summary stats and spectra from the reduced data
        numeric_cols = [
            c for c in d_proc.columns
            if pd.api.types.is_numeric_dtype(d_proc[c])
        ]
        vid_map = _build_vid_map(d_proc)
        T_col, P_col, h2o_col = _find_special_cols(vid_map, d_proc, md)

        # Site elevation for Campbell-Norman fallback in _add_rh
        elevation_m = None
        site_meta = md.get("Site") if isinstance(md.get("Site"), dict) else {}
        try:
            ev = site_meta.get("elevation") if site_meta else None
            if ev is not None:
                elevation_m = float(ev)
        except (ValueError, TypeError):
            elevation_m = None

        summary = None
        spectra = None
        # The reduction pipeline applied block detrending (mean-preserving
        # no-op) and timelag.  Summary stats use absolute values; mean
        # removal for the FFT happens explicitly inside compute_slot_spectra.
        try:
            summary = compute_slot_summary(
                d_proc, numeric_cols,
                timestamp=ts_label,
                filename=p_name,
                file_id="",
                measured_counts=d_proc.attrs.get(MEASURED_COUNTS_ATTR),
                measured_means=d_proc.attrs.get(MEASURED_MEANS_ATTR),
                measured_extremes=d_proc.attrs.get(MEASURED_EXTREMES_ATTR),
                vid_map=vid_map,
                T_col=T_col,
                P_col=P_col,
                h2o_col=h2o_col,
                qc_raw=qc_raw,
                elevation_m=elevation_m,
                # Resolved above by build_slot_context; pass through so the
                # stored `stability` is the real (z-d)/L, not a bare 1/L.
                z=md.get('z'),
                d=md.get('d'),
                # d_proc has been rotated, so the direction must come from the
                # pipeline's pre-rotation computation rather than from it.
                wind=wind,
            )
        except Exception as exc:
            logger.warning("Reference summary unavailable for %s: %s", ts_label, exc)

        try:
            ss = _build_spectral_settings(cfg)
            # Only science variables (wind, sonic T, gas concentrations/density)
            # get the full spectral treatment; diagnostics (GA_DIAG, cell T/P)
            # are summary-only. At FR-Fon this is 6 of 11 columns → 15 pairs
            # instead of 55. Logged once per process so the set is inspectable.
            spectral_cols = spectral_columns(numeric_cols)
            if not _SPECTRAL_COLS_LOGGED:
                summary_only = [c for c in numeric_cols if c not in spectral_cols]
                # Counts for the user, the names for a developer (fluxit-208).
                logger.info("Spectra are computed for %d variable(s); %d diagnostic "
                            "variable(s) are summarised only.",
                            len(spectral_cols), len(summary_only))
                logger.debug("Spectral columns (science roles): %s; "
                             "diagnostics summary-only: %s",
                             spectral_cols, summary_only)
                globals()['_SPECTRAL_COLS_LOGGED'] = True
            spectra = compute_slot_spectra(
                d_proc, spectral_cols, fs,
                timestamp=ts_label,
                file_id="",
                settings=ss,
                # w and sonic-T columns for the untapered full-length in_situ
                # reference cospectrum (CoFull_*); same columns feed degH below.
                w_col=vid_map.get("W"),
                ts_col=T_col,
                # The cross-correlations before the time-lag compensation
                # (recipe v33): they peak at the lag found. The cospectra
                # stay the compensated frame's.
                ccf_columns=pre_lag,
                # ... and, for each gas whose lag was sought, the same on first
                # differences (recipe v40), the curve ``covmax_pw`` seeks on.
                lag_columns=[k[len("TIMELAG_METHOD_"):] for k in qc_raw
                             if k.startswith("TIMELAG_METHOD_")],
            )
        except Exception as exc:
            logger.warning("Reference spectra unavailable for %s: %s", ts_label, exc)

        # Degraded w'Ts' covariances for the Ibrom correction-factor fit.
        # Computed here (untapered, full-resolution — see
        # compute_degraded_covariances) and stored as summary columns, so
        # fit_ibrom_model reads them instead of re-degrading the tapered,
        # log-binned cospectrum from spectra.parquet. Both variants, whatever
        # the project's compatibility mode (fluxit-120): fluxit's own as
        # degH_*, EddyPro's as degH_ep_*; the spectral assessment takes one by
        # the project's `degraded_cov`, a processing choice.
        if summary is not None:
            summary.update(_degraded_covariance_columns(d_proc, vid_map.get("W"), T_col, fs))
        # ``compute_slot_summary``/``compute_slot_spectra`` are called with an
        # empty file_id and stamped here, as the pre-split code stamped it on
        # the main thread after the worker returned.
        if summary is not None:
            summary['file_id'] = file_id
        if spectra is not None:
            spectra['file_id'] = file_id

        return {
            'summary': summary,
            'spectra': spectra,
            'ts_utc': ts_utc,
            'filename': p_name,
        }
    except Exception as e:
        return {'error': str(e), 'filename': entry.source_file}


# ──────────────────────────────────────────────────────────────────────
# What needs reducing
# ──────────────────────────────────────────────────────────────────────

def _slot_fingerprints(store: Store, cfg: dict | None = None) -> dict[int, str]:
    """What each slot's reduction depends on, as one comparable string.

    Six things, and only these six:

    * the **source file's hash**, so re-onboarded data is re-reduced;
    * the slot's **resolved metadata**, taken from the store's own timeline --
      onboarding rewrites that timeline whenever metadata drifts, so a slot
      whose interpretation changed shows up here even when its raw file did
      not move;
    * the **recipe version**, so changing the reduction pipeline invalidates
      everything rather than leaving a store with two recipes in it;
    * the **biomet sources' hashes**: the summary carries biomet (the ``bm_``
      echo and the ``rh`` the H2O classes sort on wherever a biomet RH
      passes the recipe's fixed cleaning, fluxit-120), so biomet onboarded,
      changed or removed after a reduction re-reduces. It is one signature
      for the whole store -- biomet files span months, change rarely, and a
      full re-reduction is the simple correct answer. No project setting of
      biomet use reaches it: the rule is the recipe's;
    * the **species registry** as parsed, since its bounds, scales and
      sorbing flags are what the recipe computes with.

    The spectra's representation is the recipe's (``SPECTRAL_REPRESENTATION``,
    in the recipe hash's company: a change there is a version bump), not a
    project setting (fluxit-111).

    A slot whose fingerprint matches the manifest needs no work.
    """
    from fluxit.onboard import _timeline_signatures

    timeline = store.read_metadata_timeline()
    md_sig = _timeline_signatures(timeline)
    hashes = store.manifest.onboarded_files
    biomet_sig = "|".join(f"{k}={v}" for k, v in
                          sorted((store.manifest.biomet_files or {}).items()))
    if biomet_sig and store.manifest.biomet_metadata:
        # Biomet re-placed or re-converted under changed metadata changes the
        # summary's overlay as surely as a changed file does.
        biomet_sig += f"|metadata={store.manifest.biomet_metadata}"
    # How the biomet is used is the recipe's fixed rule (fluxit-120), in
    # recipe_signature; no project setting of it reaches the reduction.
    species_sig = _species_registry_signature()
    # The recipe's content (fluxit.recipe): a changed pin re-reduces
    # whether or not the version was bumped. And the allowed project keys
    # that change a product (raw.sample_hz, the degraded covariances' EddyPro
    # parity), only when off their default.
    from fluxit.recipe import project_signature, recipe_signature
    recipe_sig = f"recipe={recipe_signature()}"
    project_sig = project_signature(cfg)
    if project_sig.startswith("drift=offset") or "|drift=offset" in project_sig:
        # The drift's anchor files, by content: the slot's metadata names
        # them and says how to interpolate (fluxit-121), but a revised file
        # under the same path must re-reduce too (bounded: anchors change
        # rarely, as biomet does).
        from fluxit.steps.raw.correct_concentration_drift import drift_anchor_signature
        project_sig += f"|drift_anchors={drift_anchor_signature(timeline)}"
    slot_seconds = _slot_seconds(cfg)
    out: dict[int, str] = {}
    for job in slot_jobs(store, slot_seconds):
        files = store.slot_files(job.timestamp, slot_seconds)
        parts = (
            str(REDUCTION_RECIPE_VERSION),
            recipe_sig,
            f"slot={slot_seconds}",
            # every file the slot reads: its content, and the metadata it
            # was interpreted under
            *(f"{f.source_file}:{hashes.get(f.source_file, '')}:"
              f"{md_sig.get(int(f.timestamp), '')}" for f in files),
            species_sig,
        ) + ((biomet_sig,) if biomet_sig else ()) \
          + ((project_sig,) if project_sig else ())
        out[int(job.timestamp)] = hashlib.sha1(
            "\x1f".join(parts).encode("utf-8", "replace")).hexdigest()
    return out


def _species_registry_signature() -> str:
    """Hash of the declared species, as the reduction actually sees them.

    The recipe's gas plausibility bounds, output scales and sorbing flags all
    come from ``species.ini``, so a change there changes the reduction's
    numbers. Hashing the parsed registry rather than the file's bytes means a
    comment or a reordering does not invalidate every store, while a changed
    bound does.
    """
    from fluxit.species import load_species_registry

    reg = load_species_registry()
    flat = "\x1e".join(
        f"{name}=" + ",".join(f"{k}:{reg[name][k]}" for k in sorted(reg[name]))
        for name in sorted(reg))
    return hashlib.sha1(flat.encode("utf-8", "replace")).hexdigest()[:16]


def _stale_slots(store: Store, fingerprints: dict[int, str],
                 slot_seconds: int) -> set[int]:
    """Timestamps whose stored reduction over ``slot_seconds`` no longer
    matches their inputs."""
    record = store.manifest.reduction_for(slot_seconds)
    done = record.reduced if record is not None else {}
    return {ts for ts, fp in fingerprints.items() if done.get(str(ts)) != fp}


def _day_chunksize(entries: list[SlotJob]) -> int:
    """Intervals per dispatch chunk: about one day's worth.

    Sized from the store rather than assumed, because the averaging period is a
    setting (48 intervals/day at 30 minutes, 96 at 15). Capped so that a short
    record still spreads across the pool instead of landing on one worker.
    """
    if not entries:
        return 1
    per_day = collections.Counter(e.date_str for e in entries)
    typical = max(1, int(statistics.median(per_day.values())))
    # Never make so few chunks that workers would sit idle on a short record.
    return max(1, min(typical, max(1, len(entries) // 4)))


def _products_exist(store: Store, slot_seconds: int) -> bool:
    return (store.reduction_dir_for(slot_seconds) / "summary.parquet").exists()


def _discard_legacy_reduction(store: Store) -> None:
    """Remove what a reduction written before the per-period layout left
    directly in ``ec/reduction/`` (``Store.legacy_reduction_paths``). Nothing
    reads it any more and its manifest record is gone, so the store is
    reduced again into ``ec/reduction/<seconds>/``; left in place, it would
    hold a site-year's spectra for nothing, and a reader still built on the
    old path would read a stale reduction without a word."""
    import shutil
    paths = store.legacy_reduction_paths()
    if not paths:
        return
    for p in paths:
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
    logger.info("Removed the reduction of the old layout (%s) from %s; the store "
                "keeps one reduction per averaging period under it now.",
                ", ".join(p.name for p in paths), store.reduction_root)


# ──────────────────────────────────────────────────────────────────────
# Driver
# ──────────────────────────────────────────────────────────────────────

def _apply_rh_day_check(store: Store, cfg, project_cfg) -> list:
    """Judge the biomet RH per local day against the analyser over the
    whole ``summary.parquet`` (:func:`fluxit.plausibility.rh_day_table`,
    task 090) and redo each slot's classing RH ``rh`` from what the summary
    holds: the biomet RH thermodynamics takes (``onboard_products.
    biomet_classing_rh_named``, from the ``bm_`` echo) where it is in range
    and its day did not fail, else the EC half -- redone from its slot means
    (``onboard_products.summary_ec_classing_rh``) at the pressure
    thermodynamics takes (``thermodynamics.slot_pressure``: the biomet PA
    from the ``bm_`` echo, the EC PA, the elevation's by the project's
    formula, at the elevation the run's barometer implies where it keeps one
    against the declared one; tasks 092, 097) and the air temperature
    thermodynamics takes (``thermodynamics.slot_air_temperature``: the
    biomet TA from the ``bm_`` echo, else the EC system's, each kept or
    sent to the sonic by its day's verdict, ``plausibility.
    ta_day_verdicts``; task 101). ``rh_ec`` is rewritten with that EC half,
    the slot's own value being under defaults and without biomet. Done after the
    merge because a partial reduction cannot see a whole day; idempotent, so
    a reduction with nothing stale redoes it too and a changed rule takes
    effect. The dry-air molar density and its sources
    (``onboard_products.DRY_AIR_COLUMNS``) are redone from the same air
    state, with the water vapour of the biomet RH where ``rh`` took one
    (``onboard_products.summary_dry_air_density``, fluxit-172). The summary
    is rewritten only where one of them changed. ``cfg`` is
    the reduction's view (the rule, the biomet selection), ``project_cfg``
    the project's (the time zone, the pressure's formula and tolerance).
    Returns the ``biomet-rh-implausible`` notes, as dicts."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from fluxit.onboard_products import (
        CLASSING_RH_BIOMET,
        CLASSING_RH_EC,
        CLASSING_RH_UNAVAILABLE,
        DRY_AIR_COLUMNS,
        biomet_classing_rh_named,
        summary_dry_air_density,
        summary_ec_classing_rh_full,
    )
    from fluxit.plausibility import (
        SLOT_AIR_CHECKS,
        _epoch_seconds,
        biomet_rh_notes,
        biomet_rh_screen,
        day_rule_from,
        pressure_run_rule_from,
        rh_day_failures,
        rh_day_rule_from,
        rh_day_table,
        site_elevations_at,
        summary_pressure_verdict,
        ta_day_verdicts,
    )
    from fluxit.run import _site_utc_offset_s
    from fluxit.slot_metadata import SlotMetadata
    from fluxit.steps.flux.spectral_assessment_io import _ROW_GROUP_SIZE

    path = store.reduction_dir_for(_slot_seconds(cfg)) / "summary.parquet"
    if not path.exists():
        return []
    df = pq.read_table(str(path)).to_pandas()
    if df.empty or "rh_ec" not in df.columns or "timestamp" not in df.columns:
        return []
    rule = rh_day_rule_from(cfg)
    epochs = _epoch_seconds(df["timestamp"])
    failures: dict[int, dict[str, str]] = {}
    notes: list = []
    # The barometer judged over the whole run, as processing judges it
    # (task 088): where it is kept against the declared elevation, the
    # analyser's humidity and the EC half take their pressure at the
    # elevation it implies, as thermodynamics does (task 092).
    verdict = None
    elevation = None
    # The rules are the reduction's fixed ones (fluxit-120): each check at
    # its default thresholds, whatever the project processes with; only the
    # site's time base (its local days) is read from the project.
    fixed: dict = {}
    try:
        store_md = SlotMetadata.from_store(store)
        elevation = site_elevations_at(store_md, epochs)
        verdict = summary_pressure_verdict(df, elevation, fixed)
    except Exception as exc:  # the slots then keep their own pressure
        if rule.enabled:
            raise
        logger.warning("The pressure's run test was skipped for the classing RH: %s", exc)
    # The air temperatures' day verdicts, as processing passes them to
    # thermodynamics (run._slot_air_checks, task 086): the EC half (task
    # 101) and the biomet RH's day test (task 105) take the air temperature
    # thermodynamics takes.
    ta_checks = None
    by_slot: dict = {}
    day_rule = day_rule_from(fixed)
    if day_rule.enabled and elevation is not None:
        try:
            ta_offset = _site_utc_offset_s(project_cfg, store_md,
                                           sorted(int(e) for e in epochs))
            by_slot = ta_day_verdicts(df, day_rule, utc_offset_s=ta_offset,
                                      slot_seconds=_slot_seconds(cfg))
            ta_checks = [by_slot.get(int(e), {}) for e in epochs]
        except Exception as exc:  # noqa: BLE001 -- each slot is then judged alone
            logger.warning("The air temperature's day test was skipped for the "
                           "classing RH (%s); each slot is judged alone.", exc)
    if rule.enabled:
        offset = _site_utc_offset_s(project_cfg, store_md, sorted(int(e) for e in epochs))
        table = rh_day_table(df, rule, utc_offset_s=offset,
                             slot_seconds=_slot_seconds(cfg),
                             elevation=verdict["elevation"] if verdict else elevation,
                             cfg=fixed, ta_checks=by_slot)
        failures = rh_day_failures(df, table, utc_offset_s=offset)
        notes = [n.to_dict() for n in biomet_rh_notes(table, rule)]
    rh_ec_old = pd.to_numeric(df["rh_ec"], errors="coerce").to_numpy(float)

    def _text(col: str):
        return df[col].fillna("").astype(str).to_numpy() if col in df.columns else None

    text_cols = ("rh_ec_ta_source", "rh_ec_pa_source", "rh_source", "rh_biomet_rejected",
                 *DRY_AIR_COLUMNS[1:])
    text_old = {c: _text(c) for c in text_cols}
    density_old = (pd.to_numeric(df[DRY_AIR_COLUMNS[0]], errors="coerce").to_numpy(float)
                   if DRY_AIR_COLUMNS[0] in df.columns else None)
    rh = rh_ec_old.copy()
    bm_cols = [c for c in df.columns if isinstance(c, str) and c.startswith("bm_")]
    # Wherever the store holds biomet (the recipe's fixed rule, fluxit-120).
    bm_rows = ([{c[3:]: x for c, x in rec.items()} for rec in df[bm_cols].to_dict("records")]
               if bm_cols else None)
    if elevation is not None:
        # The EC half under thermodynamics' pressure chain (task 097): the
        # biomet PA it takes, the formula and tolerance, and the run's
        # barometer verdict -- none of which a slot reduced alone has -- and
        # its air temperature's (task 101): the biomet TA it takes, the
        # sonic fallback at its default switch and tolerance. The biomet
        # selection is the recipe's (fluxit-120), never the project's.
        p_rule = pressure_run_rule_from(fixed)
        p_cfg = {"flux_computation.barometric_pressure_formula": p_rule.formula,
                 "flux_computation.pressure_tolerance": p_rule.tolerance}
        for key in ("biomet.use_for_td", "biomet.use_for_td.PA", "biomet.use_for_td.TA",
                    "biomet.thermodynamics.PA", "biomet.thermodynamics.TA"):
            if cfg.get(key) is not None:
                p_cfg[key] = cfg.get(key)
        if verdict is not None:
            p_cfg[SLOT_AIR_CHECKS] = {"pa": verdict}
        redone = summary_ec_classing_rh_full(df, elevation, p_cfg, bm_rows, ta_checks)
        if redone is not None:
            rh = redone[0].copy()
            # rh_ec is the EC half under thermodynamics' pressure and air
            # temperature too, which a slot reduced alone cannot know,
            # rh_ec_ta_source the air temperature it took (task 107) and
            # rh_ec_pa_source the pressure (fluxit-120).
            df["rh_ec"] = redone[0]
            df["rh_ec_ta_source"] = redone[1]
            df["rh_ec_pa_source"] = redone[2]
    # Where the slot's RH came from, and why a biomet RH was not taken: its
    # day failed (``day_flat``/``day_far``) or the slot screen rejected it
    # (``spike``/``stuck``, plausibility.biomet_rh_screen).
    rh_source = np.where(np.isfinite(rh), CLASSING_RH_EC, CLASSING_RH_UNAVAILABLE).astype(object)
    rejected = np.full(len(df), "", dtype=object)
    if bm_rows is not None:
        named = [biomet_classing_rh_named(cfg, bm_row) for bm_row in bm_rows]
        screen = biomet_rh_screen(
            epochs, np.array([np.nan if v is None else v for _, v in named], dtype=float),
            _slot_seconds(cfg))
        for i, (epoch, (name, v)) in enumerate(zip(epochs, named)):
            if v is None:
                continue
            day = failures.get(int(epoch), {}).get(f"biomet:{name}")
            if day:
                rejected[i] = f"day_{day}"
            elif screen[i]:
                rejected[i] = screen[i]
            else:
                rh[i] = v
                rh_source[i] = CLASSING_RH_BIOMET
    df["rh_source"] = rh_source
    df["rh_biomet_rejected"] = rejected
    if elevation is not None:
        # The dry-air molar density thermodynamics would form from the same
        # air (fluxit-172): the EC half's pressure and air temperature under
        # the biomet and the run's verdicts, and the water vapour of the RH
        # the slot took -- the biomet RH where it took one.
        rh_biomet = np.where(rh_source == CLASSING_RH_BIOMET, rh, np.nan)
        dry = summary_dry_air_density(df, elevation, p_cfg, bm_rows, ta_checks, rh_biomet)
        if dry is not None:
            for col, values in dry.items():
                df[col] = values
    old = pd.to_numeric(df["rh"], errors="coerce").to_numpy(float) \
        if "rh" in df.columns else np.full(len(df), np.nan)
    rh_ec_new = pd.to_numeric(df["rh_ec"], errors="coerce").to_numpy(float)
    sources_changed = any(
        (new := _text(c)) is not None
        and (text_old[c] is None or not np.array_equal(text_old[c], new))
        for c in text_cols)
    density_changed = DRY_AIR_COLUMNS[0] in df.columns and (
        density_old is None or not np.array_equal(
            density_old, pd.to_numeric(df[DRY_AIR_COLUMNS[0]], errors="coerce").to_numpy(float),
            equal_nan=True))
    if (not np.array_equal(old, rh, equal_nan=True)
            or not np.array_equal(rh_ec_old, rh_ec_new, equal_nan=True)
            or sources_changed or density_changed):
        df["rh"] = rh
        with atomic.written_beside(path) as tmp:
            pq.write_table(pa.Table.from_pandas(df, preserve_index=False), str(tmp),
                           row_group_size=_ROW_GROUP_SIZE, compression="zstd")
        logger.info("The classing RH was redone over the summary after the biomet "
                    "RH's day test (%d slot(s) changed).",
                    int(np.sum(~((old == rh) | (np.isnan(old) & np.isnan(rh))))))
    return notes


def _rh_day_notes(store: Store, cfg, project_cfg) -> list:
    """:func:`_apply_rh_day_check`, never failing a reduction: on an error
    the summary's ``rh`` stays as the overlay left it and no note is made."""
    try:
        return _apply_rh_day_check(store, cfg, project_cfg)
    except Exception as exc:  # noqa: BLE001 -- a check must never fail a reduction
        logger.warning("The biomet RH's day test was skipped in the reduction: %s", exc)
        return []


def _keep_reduce_notes(store: Store, tolerance_k: float,
                       biomet_ta: tuple[bool, str | None] = (True, None),
                       sonic_fallback: bool = True, pressure_rule=None,
                       rh_notes: list | None = None, *, slot_seconds: int) -> bool:
    """Put what the plausibility checks find in the store's reduced slots
    (:func:`fluxit.plausibility.air_temperature_notes`,
    :func:`~fluxit.plausibility.biomet_air_temperature_notes` and
    :func:`~fluxit.plausibility.site_elevation_notes`, over the
    whole ``summary.parquet`` of the ``slot_seconds`` period just reduced,
    not only the slots this pass reduced) in the
    manifest's ``reduce_notes``, where a caller reading the store finds
    them; True when that changed them. ``biomet_ta`` is the project's
    :func:`~fluxit.plausibility.biomet_ta_selection`, ``sonic_fallback``
    its :func:`~fluxit.plausibility.sonic_fallback_from`, ``pressure_rule``
    its :func:`~fluxit.plausibility.pressure_run_rule_from`. Reads the
    summary's time stamps, means and biomet means and the store's site
    elevation only; changes no product."""
    import pyarrow.parquet as pq

    from fluxit.plausibility import (
        air_temperature_notes,
        biomet_air_temperature_notes,
        site_elevation_notes,
        site_elevations_at,
    )

    path = store.reduction_dir_for(slot_seconds) / "summary.parquet"
    notes: list[dict] = []
    if path.exists():
        try:
            names = pq.read_schema(path).names
            cols = [c for c in names
                    if c == "timestamp" or c.startswith(("mean_", "bm_"))]
            summary = pd.read_parquet(path, columns=cols)
            use_for_td, configured = biomet_ta
            found = air_temperature_notes(summary, tolerance_k,
                                          sonic_fallback=sonic_fallback)
            found += biomet_air_temperature_notes(
                summary, tolerance_k, use_for_td=use_for_td, configured=configured,
                sonic_fallback=sonic_fallback)
            from fluxit.plausibility import _epoch_seconds
            from fluxit.slot_metadata import SlotMetadata
            elevation = site_elevations_at(SlotMetadata.from_store(store),
                                           _epoch_seconds(summary["timestamp"]))
            found += site_elevation_notes(summary, elevation, pressure_rule)
            notes = [n.to_dict() for n in found]
        except Exception as exc:  # noqa: BLE001 -- a note must never fail a reduction
            logger.warning("Plausibility checks of the reduction skipped: %s", exc)
            return False
    # The biomet RH's day test (task 090), made with the summary's rh.
    notes += list(rh_notes or [])
    for n in notes:
        logger.warning("%s", n["message"])
    if store.manifest.reduce_notes == notes:
        return False
    store.manifest.reduce_notes = notes
    return True


def _reduce_workers(cfg) -> int:
    from fluxit.config import _max_supported_workers
    return min(int(cfg.get("runtime.num_workers") or _DEFAULT_REDUCE_WORKERS),
               _max_supported_workers())


def _summary_value(summary: pd.DataFrame, name: str, i: int, text: bool = False):
    """Row ``i``'s ``name``: a float (NaN when absent), or with ``text`` a
    string ("" when absent)."""
    v = summary[name].iat[i] if name in summary.columns else None
    if text:
        return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _stored_lag_windows(store: Store, slot_seconds: int) -> dict[int, dict]:
    """``{slot start: {col: (min_s, max_s, centre_s, class)}}``: the windows
    ``_default_timelag_assessment`` reduced each slot's gases in, read back
    from the summary, so that a slot can be reduced again exactly as stored
    (``slot_full_resolution``). The centre is the applied lag: it is the
    fallback where the decision fell back, and decides nothing otherwise."""
    import pyarrow.parquet as pq

    from fluxit.steps.flux.timelag_assessment import COL_FIRSTLOOK, summary_epochs
    path = store.reduction_dir_for(slot_seconds) / "summary.parquet"
    if not path.exists():
        return {}
    summary = pq.read_table(str(path)).to_pandas()
    looks = [c[len(COL_FIRSTLOOK):] for c in summary.columns if c.startswith(COL_FIRSTLOOK)]
    out: dict[int, dict] = {}
    for i, ts in enumerate(summary_epochs(summary) if looks else ()):
        for col in looks:
            if not _summary_value(summary, "timelag_method_" + col, i, True).startswith("optimized"):
                continue
            out.setdefault(int(ts), {})[col] = (
                _summary_value(summary, "timelag_min_" + col, i),
                _summary_value(summary, "timelag_max_" + col, i),
                _summary_value(summary, "timelag_applied_" + col, i),
                _summary_value(summary, "timelag_class_" + col, i, True))
    return out


#: The reduction's progress line, one per finished slot. Hosts (e.g. a
#: UI) scrape this exact form; keep it stable.
REDUCE_PROGRESS = "Progress: reduced %d / %d slots"
#: The default time-lag assessment's, for the slots it reduces in its windows.
TIMELAG_PROGRESS = "Progress: default time-lag assessment reduced %d / %d slots"


def _save_default_timelag(store: Store, slot_seconds: int, result,
                          refit: bool = True) -> tuple[Any, bool]:
    """Keep ``result`` as the station's default time-lag assessment,
    ``<store>/ec/assessment/<seconds>/default/timelag_assessment.json``, with
    the folder's record, through the io ``fluxit assess timelag`` writes
    with. Rewritten only when it differs from the file on disk; without
    ``refit`` (a reduce that changed nothing) only when there is none. A
    reduce is the only writer of ``default`` (a run that fits its own keeps
    it under a name of its own, fluxit-170). Returns ``(path, written)``."""
    import json

    from fluxit.steps.flux.timelag_assessment import as_dict
    from fluxit.steps.flux.timelag_io import write_timelag
    from fluxit.store import (
        DEFAULT_ASSESSMENT_NAME,
        MADE_AT_ONBOARDING,
        claim_assessment_name,
        record_assessment,
    )
    path = store.assessment_file(slot_seconds, DEFAULT_ASSESSMENT_NAME, "timelag")
    record = store.manifest.reduction_for(slot_seconds)
    reduction = (record.signature or None) if record is not None else None
    doc = as_dict(result)
    if reduction:
        doc["reduction"] = reduction
    if path.exists() and (not refit
                          or path.read_text(encoding="utf-8") == json.dumps(doc, indent=2)):
        return path, False
    claim_assessment_name(path.parent, DEFAULT_ASSESSMENT_NAME)
    write_timelag(result, path, reduction=reduction)
    record_assessment(path.parent, DEFAULT_ASSESSMENT_NAME, slot_seconds, "timelag",
                      settings={"time.slot_minutes": f"{slot_seconds / 60:g}"},
                      reduction=reduction, made_by=MADE_AT_ONBOARDING)
    return path, True


def _default_timelag_assessment(store: Store, cfg, syscfg: SysCfg, slot_seconds: int,
                                refit: bool = True) -> int:
    """The default time-lag assessment, onboarding's step after the
    reduction (fluxit-164; its windows since recipe v34, fluxit-156).

    The time-lag assessment -- the function ``fluxit assess timelag`` runs,
    at its default settings and with the metadata's periods, never the
    project's -- is fitted to the reduction's first looks
    (``with_first_looks``), and kept as the station's ``default`` time-lag
    assessment (:func:`_save_default_timelag`).

    Then its windows are applied, to every gas (fluxit-182; the sorbing ones
    since fluxit-156). The reduction decided each gas by its first look
    (``timelag_firstlook_<col>``): the covariance peak up to
    ``sorbing_first_look_s`` for a sorbing gas on a closed path, inside its
    physical window for any other (``first_look_window_samples``). Every
    slot gets each gas's window for its period -- for its RH class where the
    gas has classes, the gas's overall window otherwise -- fitted to the
    half-hours whose flux clears the gas's minimum (a class too thin to
    resolve: the window of the class it was pooled into;
    ``timelag_assessment``). A gas the assessment cannot resolve (too few
    such half-hours: a CH4 or N2O flux is often below the minimum) has no
    window; it keeps its first look, and the log says so. A slot already
    decided in its windows is left alone. A slot whose first-look peak lies strictly inside
    it and was applied keeps its lag to the last bit (the decision is taken
    on the first look's covariances), so only the summary's record of the
    window is rewritten. Every other slot is reduced from the store inside
    its window. The windows depend only on the first looks, which no window
    changes: a vote reads the flux at the first look's own peak
    (``timelag_firstcov_<col>``, ``with_first_looks``), not ``cov_w_<col>``
    at the lag the window then applies. So a fit at the defaults of the
    reduced store gives this default back to the last bit (fluxit-180). A
    reduce with nothing to do does not refit (``refit=False``). Returns the
    number of slots reduced in the windows.
    """
    import pyarrow.parquet as pq

    from fluxit.metadata import build_md_struct
    from fluxit.onboard import resolve_onboard_sampling_frequency
    from fluxit.run import _timelag_splits
    from fluxit.slot_metadata import SlotMetadata, record_views
    from fluxit.species import is_sorbing, parse_species_form
    from fluxit.steps.flux.spectral_assessment_io import (
        _merge_on_timestamp,
        write_summary_frame,
    )
    from fluxit.steps.flux.timelag_assessment import (
        COL_ACTUAL,
        COL_FIRSTLOOK,
        TimelagConfig,
        lag_windows_at,
        summary_epochs,
        timelag_assessment,
        with_first_looks,
    )
    from fluxit.steps.flux.timelag_io import open_path_instruments
    from fluxit.steps.raw.compensate_timelag import (
        _first_look_s,
        first_look_window_samples,
        floors_at_zero,
        windowed_in_first_look,
    )

    first_look_s = _first_look_s(cfg)
    out_dir = store.reduction_dir_for(slot_seconds)
    path = out_dir / "summary.parquet"
    if not path.exists():
        return 0
    t0 = time.monotonic()
    summary = pq.read_table(str(path)).to_pandas()
    if not any(c.startswith(COL_ACTUAL) for c in summary.columns):
        logger.info("Default time-lag assessment: no gas has a time lag in the reduction; "
                    "none made.")
        return 0
    store_md = SlotMetadata.from_store(store)
    view = with_first_looks(summary)
    open_paths = frozenset().union(*(open_path_instruments(v) for v in record_views(store_md)))
    result = timelag_assessment(view, TimelagConfig(), open_paths,
                                splits=_timelag_splits(store_md, view))
    saved, written = _save_default_timelag(store, slot_seconds, result, refit)
    logger.info("Default time-lag assessment: fitted with the default settings on %d slot(s); "
                "%s the station's default (%s).", len(summary),
                "saved as" if written else "unchanged, already", saved)
    looks = [c[len(COL_FIRSTLOOK):] for c in summary.columns if c.startswith(COL_FIRSTLOOK)]
    if first_look_s is None or not looks:
        return 0
    for col in looks:
        entry = result.columns.get(col)
        if entry is not None and not entry.overall.resolved:
            logger.info(
                "Default time-lag assessment: %s has %d half-hour(s) with a flux strong enough "
                "to vote (%d needed), so no window is resolved for it; it keeps the lag of its "
                "first look.",
                col, entry.overall.n, result.config.min_slots)
    epochs = summary_epochs(summary)
    rh = (pd.to_numeric(summary["rh"], errors="coerce").to_numpy(dtype=float)
          if "rh" in summary.columns else np.full(len(summary), np.nan))
    fs_by_state: dict[int, float] = {}

    def fs_at(ts: int) -> float:
        i = store_md.state_index_at(ts)
        if i not in fs_by_state:
            fs_by_state[i] = resolve_onboard_sampling_frequency(
                build_md_struct(store_md.state(i)), cfg)
        return fs_by_state[i]

    redo: dict[int, dict] = {}
    patches: list[tuple[int, list]] = []
    for i, ts in enumerate(int(t) for t in epochs):
        windows = {c: w for c, w in lag_windows_at(result, ts, rh[i]).items()
                   if c in looks}
        fs = fs_at(ts)

        def samples(name: str, i=i, fs=fs) -> int | None:
            x = _summary_value(summary, name, i)
            return round(x * fs) if np.isfinite(x) else None

        row_patches, again = [], False
        for col in looks:
            method = _summary_value(summary, "timelag_method_" + col, i, True)
            if not method:                      # no such gas in this slot
                continue
            window = windows.get(col)
            if window is None:                  # unresolved: the first look decides
                again |= method.startswith("optimized")
                continue
            is_open = column_role_id(col) in open_paths
            nominal_s = _summary_value(summary, "timelag_nominal_" + col, i)
            declared = _summary_value(summary, "timelag_declared_" + col, i) == 1.0
            wide = first_look_window_samples(
                nominal_s * 1000.0, fs, first_look_s,
                is_open=is_open, sorbs=is_sorbing(parse_species_form(column_base(col))[0]),
                declared=declared)
            lo, hi, centre = windowed_in_first_look(window, fs, wide,
                                                    floors_at_zero(is_open, declared))
            cls = str(window[3])
            applied = samples("timelag_applied_" + col)
            if (method.startswith("optimized")
                    and _summary_value(summary, "timelag_class_" + col, i, True) == cls
                    and samples("timelag_min_" + col) == lo
                    and samples("timelag_max_" + col) == hi
                    and (method == "optimized" or applied == centre)):
                continue                        # decided in this window already
            first = samples(COL_FIRSTLOOK + col)
            if first is not None and lo < first < hi and applied == first:
                row_patches.append((col, lo / fs, hi / fs, cls))
            else:
                again = True
        if again:
            redo[ts] = windows
        elif row_patches:
            patches.append((i, row_patches))

    if not redo and not patches:
        logger.info("Default time-lag assessment: every slot is decided in its windows "
                    "already (%.1f s).", time.monotonic() - t0)
        return 0
    for i, items in patches:
        for col, lo_s, hi_s, cls in items:
            for name, value in (("timelag_min_", lo_s), ("timelag_max_", hi_s),
                                ("timelag_method_", "optimized"), ("timelag_class_", cls)):
                name += col
                if name not in summary.columns:
                    summary[name] = None
                if isinstance(value, str) and summary[name].dtype != object:
                    summary[name] = summary[name].astype(object)
                summary.iat[i, summary.columns.get_loc(name)] = value

    n_redo = 0
    if redo:
        entries = [e for e in slot_jobs(store, slot_seconds) if int(e.timestamp) in redo]
        # As the first pass: the slots are forgotten before any product is
        # touched, so a crash leaves them stale, and remembered on completion.
        record = store.manifest.ensure_reduction(slot_seconds)
        saved = {ts: record.reduced.pop(str(ts)) for ts in redo if str(ts) in record.reduced}
        store.save_manifest()
        worker_args = [(store.root, e, cfg, fs_at(int(e.timestamp)), redo[int(e.timestamp)])
                       for e in entries]
        logger.info("Default time-lag assessment: reducing %d of %d slot(s) from the store "
                    "with each gas in its window; %d keep the lag of their first look.",
                    len(entries), len(summary), len(patches))
        rows, reduced_ok, _n_failed, _n_spectra = _reduce_entries(
            store, cfg, syscfg, store_md, entries, worker_args, out_dir, True,
            _reduce_workers(cfg), TIMELAG_PROGRESS)
        if rows:
            summary = _merge_on_timestamp(summary, pd.DataFrame(rows))
        for ts in reduced_ok:
            if ts in saved:
                record.reduced[str(ts)] = saved[ts]
        n_redo = len(reduced_ok)
    write_summary_frame(summary, out_dir)
    store.save_manifest()
    logger.info("Default time-lag assessment: done, %d slot(s) reduced in its windows "
                "(%.1f s).", n_redo, time.monotonic() - t0)
    return n_redo


def _default_assessments(store: Store, slot_seconds: int, refit: bool) -> None:
    """The default planar fit and the default spectral assessment,
    onboarding's steps after the default time-lag assessment (fluxit-164):
    each fitted from the stored reduction at its default settings and kept
    as the station's ``default`` of its kind through ``assess_api``'s
    saver, the io a UI's own versions are saved with, as made at
    onboarding (the only writer of ``default``). Made when this reduce
    changed the reduction (``refit``) or the station has none yet. A fit
    that cannot be made (too few slots, no gas) is said and passed over:
    the reduction stands without it.

    The default spectral assessment is cospectral (fluxit-189): fitted to
    the stored cospectra at the lags the reduction stored them at, the
    default time-lag setup's (fluxit-182), turning none, and recording that
    setup -- the default time-lag assessment's content with it -- so that a
    run under the default setup uses it as it is. It is fitted again when
    the default time-lag assessment changed under it
    (``assess_api.default_spectral_unpaired``)."""
    from fluxit import assess_api
    from fluxit.store import DEFAULT_ASSESSMENT_NAME, MADE_AT_ONBOARDING

    def default_spectral(loaded, _settings):
        return assess_api.spectral(
            loaded, assess_api.default_spectral_settings(slot_seconds), stored_lags=True,
            on_its_own=False)

    steps = [(assess_api.PLANAR_FIT, "planar fit", assess_api.planar_fit),
             (assess_api.SPECTRAL, "spectral assessment", default_spectral)]
    unpaired = None
    if not refit:
        unpaired = assess_api.default_spectral_unpaired(store.root, slot_seconds)
        if unpaired:
            logger.info("Default spectral assessment: refitted, since the time-lag setup it "
                        "was fitted under is no longer the default one: %s.", unpaired)
    steps = [s for s in steps if refit or not store.assessment_file(
        slot_seconds, DEFAULT_ASSESSMENT_NAME, s[0]).exists()
        or (s[0] == assess_api.SPECTRAL and unpaired)]
    if not steps:
        return
    try:
        loaded = assess_api.load(store.root, slot_seconds)
    except Exception as exc:  # noqa: BLE001 -- said; the reduction stands
        logger.warning("Default assessments: the reduction could not be read for them: %s", exc)
        return
    for kind, words, fit in steps:
        t0 = time.monotonic()
        try:
            result = fit(loaded, None)
            path = assess_api._save(loaded, DEFAULT_ASSESSMENT_NAME, kind, result,
                                    made_by=MADE_AT_ONBOARDING)
        except Exception as exc:  # noqa: BLE001 -- said; the reduction stands
            logger.warning("Default %s: not made: %s", words, exc)
            continue
        empty = _default_holds_nothing(kind, result)
        if empty is not None:
            logger.warning("Default %s: saved with %s: %s; saved as the station's default (%s) "
                           "(%.1f s).", words, empty[0], empty[1], path, time.monotonic() - t0)
            continue
        logger.info("Default %s: fitted with the default settings; saved as the station's "
                    "default (%s) (%.1f s).", words, path, time.monotonic() - t0)


def _default_holds_nothing(kind: str, result) -> tuple[str, str] | None:
    """``(what it lacks, why)`` when a default assessment about to be kept
    holds nothing a run can use -- a planar fit with no plane in any period,
    a spectral assessment with no transfer function for any gas -- else
    None (fluxit-192). The why is the fit's own reason, as it recorded it."""
    from fluxit import assess_api
    if kind == assess_api.PLANAR_FIT:
        why = _no_plane_why(result.result)
        return None if why is None else ("no plane", why)
    if kind == assess_api.SPECTRAL:
        why = _no_transfer_function_why(result)
        return None if why is None else ("no transfer function", why)
    return None


def _no_plane_why(pf) -> str | None:
    """Why a ``PlanarFitResult`` holds no plane at all, or None when one of
    its periods has a fitted sector or a fitted continuous tilt."""
    periods = pf.periods
    if any(s.fit is not None for p in periods for s in p.sectors) or any(
            p.harmonics is not None and "unresolved_reason" not in p.harmonics
            for p in periods):
        return None
    if not periods:
        sel = pf.selection or {}
        drops = ", ".join(f"{k} {v}" for k, v in sel.items() if k not in {"total", "used"} and v)
        return (f"none of the {sel.get('total', 0)} slots passed the selection"
                + (f" ({drops})" if drops else ""))
    reasons = [s.unresolved_reason for p in periods for s in p.sectors]
    reasons += [p.harmonics["unresolved_reason"] for p in periods if p.harmonics is not None]
    unique = list(dict.fromkeys(str(r) for r in reasons if r))
    return "; ".join(unique) if unique else "no sector was fitted"


def _no_transfer_function_why(fit) -> str | None:
    """Why a ``SpectralFit`` holds no transfer function for any gas, gas by
    gas in the page's words (``assess_api.no_fit_why``), or None when it
    holds one."""
    from fluxit.assess_api import no_fit_why
    a = fit.assessment
    if a.tf_params:
        return None
    parts = [f"{gas}: {no_fit_why(a, gas)}" for gas in fit.gases]
    return "; ".join(parts) if parts else "no gas to assess"


def _reduce_entries(store: Store, cfg, syscfg: SysCfg, store_md, entries: list,
                    worker_args: list, out_dir, merge: bool, num_workers: int,
                    progress_message: str = REDUCE_PROGRESS):
    """Reduce ``entries`` (``worker_args`` their arguments, in timestamp
    order) in ``num_workers`` processes, streaming their spectra and
    correlations out a month at a time into ``out_dir`` (merged when
    ``merge``), and return ``(summary_rows, reduced_ok, n_failed,
    n_spectra_rows)``: the summary rows, biomet overlaid, for the caller to
    write. The reduction and the default time-lag assessment's slots both
    run through here, each counted under its own ``progress_message``."""
    total = len(worker_args)
    summary_rows: list[dict] = []
    reduced_ok: list[int] = []
    n_failed = 0

    # Spectra/correlation rows are STREAMED out one month at a time instead of
    # accumulated until the end: results arrive in timestamp order (entries
    # are sorted and pool.map preserves submission order), so a month is
    # complete the moment the first row of the next month appears. This bounds
    # the orchestrator's memory at ~one month of rows where it used to hold
    # the whole record (~2.7 GB for a site-year — docs/evidence/2026-09-06-performance-notes.md §4).
    # Each flush goes through the same month-partitioned merge path as before,
    # and a crash between flushes is safe: the stale slots were dropped from
    # period's record before the first flush and the new fingerprints are
    # saved only on completion, so the next run re-reduces and re-merges
    # those months. Until it runs, a month flushed under a new n_bins sits
    # beside months at the old one; the assessment reader refuses the mix.
    # Summary rows stay accumulated — they are ~2 MB per site-year and the
    # biomet overlay needs them whole.
    spectra_buf: list[dict] = []
    buf_month: str | None = None
    n_spectra_rows = 0

    def _flush_spectra_month() -> None:
        nonlocal spectra_buf
        if spectra_buf:
            write_diagnostics([], spectra_buf, out_dir, merge=merge)
            spectra_buf = []

    # Hand each worker a contiguous run of intervals rather than round-robining
    # them. ``entries`` is sorted by timestamp, so a run of ~one day's length
    # keeps a worker inside one daily parquet: it opens that file once (see the
    # handle cache in store.py) and, just as importantly, the workers are then
    # spread across *different* files instead of all reading the same one.
    # Measured on this store: per-day access reads 1.9x faster single-threaded,
    # and spreading 8 workers across files cuts per-read latency from ~32 ms to
    # ~15 ms. The default chunksize of 1 produced the worst case of both.
    chunksize = _day_chunksize(entries)
    from concurrent.futures import ProcessPoolExecutor

    from fluxit.onboard_progress import ReadProgress
    parallel = num_workers > 1 and total > 1
    # "Progress: reduced K / N slots" is counted as each slot finishes, in
    # whichever worker, by a thread fed from the workers -- not here, where
    # results arrive in submission order: with day-long chunks no result came
    # back until the first worker had finished its whole first day (~44 s on
    # a site-year, task 127), and the line was throttled to every 20th slot.
    # Hosts (e.g. a UI) scrape this exact form; keep it stable.
    # The default time-lag assessment's slots count under their own words.
    progress = ReadProgress(total, parallel=parallel, message=progress_message,
                            logger_name="fluxit")
    if parallel:
        # Consumed LAZILY below — materializing this (an earlier list(...))
        # held every result in memory at once, deferred the per-month spectra
        # flushes to the very end of the run.
        pool = ProcessPoolExecutor(max_workers=num_workers,
                                   initializer=_init_reduce_worker,
                                   initargs=(store_md, progress.queue))
        result_iter = pool.map(_reduce_one_slot, worker_args,
                               chunksize=chunksize)
    else:
        # Serial path: the "worker" is this process, so initialize it here.
        pool = None
        _init_reduce_worker(store_md, progress.queue)
        result_iter = map(_reduce_one_slot, worker_args)

    try:
        for res in result_iter:
            if 'error' in res:
                n_failed += 1
                logger.error("Failed to reduce %s: %s",
                             res['filename'], res['error'])
            else:
                reduced_ok.append(int(res['ts_utc']))
                if res['summary'] is not None:
                    summary_rows.append(res['summary'])
                if res['spectra'] is not None:
                    month = datetime.fromtimestamp(
                        int(res['ts_utc']), tz=UTC).strftime("%Y-%m")
                    if buf_month is not None and month != buf_month:
                        _flush_spectra_month()
                    buf_month = month
                    spectra_buf.append(res['spectra'])
                    n_spectra_rows += 1
    finally:
        if pool is not None:
            pool.shutdown()
        else:
            _REDUCE_STATE.pop("progress", None)
        # Every slot put its item before its result came back, so closing
        # here logs the last count before anything below is said.
        progress.close()

    # ── Overlay biomet onto summary ──
    if summary_rows:
        from fluxit.biomet import load_biomet_bundle
        # Only the slots just reduced are overlaid, so only they are
        # aggregated, each as the whole record would aggregate it: a
        # station's biomet often spans years, and aggregating all of it
        # (54,480 half-hours against long's 2,920) took 17 s of every pass.
        slots = [_summary_epoch(row) for row in summary_rows]
        try:
            biomet = load_biomet_bundle(cfg, syscfg, None, store=store,
                                        store_only=True, extremes=True,
                                        slots=slots)
        except Exception as e:
            logger.debug("Biomet loading failed during reduction: %s", e)
            biomet = None

        n_overlay = _overlay_biomet_on_summary(cfg, summary_rows, biomet)
        if n_overlay > 0:
            logger.info("Overlaid biomet onto %d of %d summary rows.",
                        n_overlay, len(summary_rows))

    _flush_spectra_month()
    return summary_rows, reduced_ok, n_failed, n_spectra_rows


def reduce_store(cfg: dict, syscfg: SysCfg,
                 store: Store, force: bool = False) -> Store:
    """Reduce the stale slots of the project's averaging period, writing
    ``<store>/ec/reduction/<slot seconds>/`` and leaving every other
    period's reduction as it is.

    Reads slots back from the store rather than re-reading raw files: a stored
    slot is byte-for-byte what onboarding wrote, and reading one back costs
    ~1.7 ms against ~36 ms to re-parse its raw CSV.

    A slot is reduced when its fingerprint -- source file hash, resolved
    metadata, recipe version -- differs from what the manifest records, or when
    it has never been reduced. Everything else is left alone, and the products
    are *merged* rather than replaced, which is the only safe way to do a
    partial reduction: every product here is written whole, so writing two
    slots without merging would leave a two-row ``summary.parquet`` where a
    200-row one had been. (That is precisely what the fused onboard-and-reduce
    used to do.)

    ``force`` reduces everything regardless, for when the fingerprint cannot
    know something changed.

    Returns the store, for symmetry with ``onboard``.
    """
    from fluxit.onboard import resolve_onboard_sampling_frequency
    from fluxit.plausibility import (
        biomet_ta_selection,
        pressure_run_rule_from,
        sonic_fallback_from,
        tolerance_from,
    )
    from fluxit.recipe import build_reduction_cfg

    t_start = time.monotonic()
    # The plausibility checks' tolerance, whether the TA falls back to the
    # sonic, and the pressure's run test are the reduction's fixed ones, as
    # the classing RH they describe (fluxit-120): the notes are the store's,
    # whichever project reduces it.
    ta_tolerance = tolerance_from({})
    sonic_fallback = sonic_fallback_from({})
    pressure_rule = pressure_run_rule_from({})

    # From here on the configuration is the reduction's own: the recipe,
    # closed, plus the project keys it is allowed to read (fluxit.recipe).
    # The workers receive this view, and so does every signature below.
    project_cfg = cfg
    cfg = build_reduction_cfg(cfg)
    biomet_ta = biomet_ta_selection(cfg)    # the recipe's: biomet TA wherever there is one

    # The store keeps one reduction per averaging period, each in its own
    # folder with its own record in the manifest: two pipelines of one
    # station may average over different periods, and every product is per
    # slot. This reduction is the project's period's; the others are left
    # as they are.
    slot_seconds = _slot_seconds(cfg)
    out_dir = store.reduction_dir_for(slot_seconds)
    minutes = f"{slot_seconds / 60:g}-minute"
    _discard_legacy_reduction(store)

    all_entries = slot_jobs(store, slot_seconds)
    if not all_entries:
        logger.info("Store has no slots to reduce.")
        return store

    fingerprints = _slot_fingerprints(store, cfg)
    record = store.manifest.reduction_for(slot_seconds)
    if force or record is None or not _products_exist(store, slot_seconds):
        # No products on disk means the manifest's record of what was reduced
        # describes nothing; trusting it would leave the store permanently
        # convinced it had a reduction it does not have.
        if record is None and store.manifest.reductions:
            logger.info("The store holds no %s reduction yet; computing it "
                        "(the other averaging periods' are left as they are).",
                        minutes)
        stale = set(fingerprints)
        merge = False
    else:
        stale = _stale_slots(store, fingerprints, slot_seconds)
        merge = True

    entries = [e for e in all_entries if int(e.timestamp) in stale]
    if not entries:
        logger.info("The %s reduction is up to date (%d slot(s)); nothing to do.",
                    minutes, len(all_entries))
        # The default time-lag assessment's windows a crash interrupted are
        # applied here; applied ones leave nothing to do (it reads the
        # summary and fits the windows). A station without its default
        # assessments gets them.
        redone = _default_timelag_assessment(store, cfg, syscfg, slot_seconds, refit=False)
        if redone:
            _keep_reduce_notes(store, ta_tolerance, biomet_ta, sonic_fallback,
                               pressure_rule, _rh_day_notes(store, cfg, project_cfg),
                               slot_seconds=slot_seconds)
            store.save_manifest()
        _default_assessments(store, slot_seconds, refit=bool(redone))
        if _keep_reduce_notes(store, ta_tolerance, biomet_ta, sonic_fallback,
                              pressure_rule, _rh_day_notes(store, cfg, project_cfg),
                              slot_seconds=slot_seconds):
            store.save_manifest()
        return store
    if len(entries) < len(all_entries):
        logger.info("Reducing %d of %d slot(s); the rest are up to date.",
                    len(entries), len(all_entries))

    # The manifest must never claim a reduction the products may not hold.
    # Forget the stale slots now, before any product is touched, so a crash
    # mid-way leaves them recorded as not reduced and the next pass -- under
    # any settings, including a reverted one -- re-reduces and re-merges
    # them. Completion writes the new fingerprints (below).
    if record is not None and any(str(ts) in record.reduced for ts in stale):
        for ts in stale:
            record.reduced.pop(str(ts), None)
        store.save_manifest()

    # The metadata each slot is reduced with is the store's, the slot's own.
    from fluxit.metadata import build_md_struct
    from fluxit.slot_metadata import SlotMetadata
    store_md = SlotMetadata.from_store(store)

    # Sampling frequency is a property of the acquisition system, read from the
    # metadata of each slot; absent → fatal, never a silent default. It was
    # taken from the first stale slot for every slot, so a logger rate change
    # gave the later slots frequency axes and lags off by the ratio. Resolved
    # once per metadata state, which also keeps its warnings to one per state.
    fs_by_state: dict[int, float] = {}
    worker_args = []
    for e in entries:
        i = store_md.state_index_at(e.timestamp)
        if i not in fs_by_state:
            fs_by_state[i] = resolve_onboard_sampling_frequency(
                build_md_struct(store_md.state(i)), cfg)
        worker_args.append((store.root, e, cfg, fs_by_state[i]))

    num_workers = _reduce_workers(cfg)
    total = len(worker_args)
    logger.info("Reducing %d slots from the store (%d workers).",
                total, num_workers)

    summary_rows, reduced_ok, n_failed, n_spectra_rows = _reduce_entries(
        store, cfg, syscfg, store_md, entries, worker_args, out_dir, merge, num_workers)
    if summary_rows:
        write_diagnostics(summary_rows, [], out_dir, merge=merge)
    if summary_rows or n_spectra_rows:
        logger.info("Wrote reduction: %d summary, %d spectra rows (%s).",
                    len(summary_rows), n_spectra_rows,
                    "merged" if merge else "full rewrite")
    else:
        logger.warning("Reduction produced no rows; nothing written.")

    # Record only what actually produced rows: a slot that failed must stay
    # stale so the next run retries it rather than reporting it done.
    record = store.manifest.ensure_reduction(slot_seconds)
    if not merge:
        record.reduced = {}
    for ts in reduced_ok:
        record.reduced[str(ts)] = fingerprints[ts]
    # What the period's products are now the output of; the settings are
    # global to the period, so one signature describes every reduced slot.
    record.signature = reduction_signature(cfg)
    _keep_reduce_notes(store, ta_tolerance, biomet_ta, sonic_fallback, pressure_rule,
                       _rh_day_notes(store, cfg, project_cfg), slot_seconds=slot_seconds)
    store.save_manifest()
    if n_failed:
        # Per-slot failures were logged at ERROR above; summarize so a partial
        # reduction can't masquerade as a complete one.
        logger.warning("Skipped %d of %d slots due to reduction errors.",
                       n_failed, total)
    logger.info("Reduction complete: %d slot(s) reduced, %d in the store (%.1f s).",
                total - n_failed, len(all_entries), time.monotonic() - t_start)

    # Onboarding's steps after the reduction (fluxit-164): the default
    # time-lag assessment, fitted on the first looks just stored (v34),
    # classed by the RH the day check above settled; the slots it reduces
    # in its windows come back without the check's columns: the check
    # again. Then the default planar fit and spectral assessment.
    if _default_timelag_assessment(store, cfg, syscfg, slot_seconds):
        _keep_reduce_notes(store, ta_tolerance, biomet_ta, sonic_fallback, pressure_rule,
                           _rh_day_notes(store, cfg, project_cfg), slot_seconds=slot_seconds)
        store.save_manifest()
    _default_assessments(store, slot_seconds, refit=True)
    return store
