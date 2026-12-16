"""Spectral assessment: batch fitting of transfer function parameters.

Implements the Fratini (2012) in-situ spectral correction method, Phase 1:
ensemble-average measured spectra by classification class, fit an empirical
IIR transfer function to each class, and build the Ibrom parametric BPCF
model for low-flux fallback.

All functions are pure — arrays/DataFrames in, results out.  No store
access or file I/O.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace as _dc_replace
from typing import Any, Hashable

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, least_squares

from fluxit.refusal import Refusal
from fluxit.steps.flux.timelag_assessment import dry_air_density, in_column_unit
from fluxit.steps.flux.transfer_functions import (
    tf_iir_empirical,
    tf_iir_with_phase,
)
from fluxit.steps.raw.qc_tests._common import flux_symbol_for
from fluxit.steps.raw.qc_tests.itc import ITC_MODERATE_PCT, ITC_SEVERE_PCT
from fluxit.steps.raw.qc_tests.per_flux import M98_MODERATE, M98_SEVERE

logger = logging.getLogger("fluxit")

#: What a project that names no ``in_situ.tf_source`` fits (fluxit-189): the
#: cospectra. The reduction stores every gas's w'gas' cospectrum at the default
#: pipeline's own time lag (fluxit-182), so onboarding's default assessment is
#: a cospectral fit to them as stored, and a run under the default time-lag
#: setup uses it as it is.
DEFAULT_TF_SOURCE = 'csa'


def recorded_tf_source(config: dict | None, what: str) -> str:
    """The transfer function's source a spectral assessment file records in
    its ``config`` (``what`` names the file in the sentence). A file that
    records none is not guessed at: it is refused, to be made again."""
    source = str((config or {}).get("tf_source") or "").strip().lower()
    if not source:
        raise ValueError(f"{what} records no configuration (no tf_source), so whether it fits "
                         "the power spectra or the cospectra is not known: make it again.")
    return source

#: The ``flux_computation.correct_spectral_attenuations.in_situ.*`` keys read
#: straight into ``SpectralAssessmentConfig``'s field of the same name, typed
#: as the field is; unset, the field's default (``tf_source``: DEFAULT_TF_SOURCE).
IN_SITU_PROJECT_KEYS: tuple[str, ...] = (
    "min_ustar", "max_hf5_pct", "min_samples_per_class", "min_cov_w_Ts",
    "min_cov_w_gas", "min_un_H", "min_un_LE", "fc_rh_fit", "fc_rh_n_min_top",
    "hf_noise_method", "hfn_fmin", "ensemble_method", "tf_source",
    "classification_mode", "window_days", "step_days", "skip_qc", "unbin",
    "adaptive_fmax", "min_samples_per_bin", "snr_gate", "snr_min",
    "snr_noise_octave",
)
#: The upper bounds among them, read as floats; unset, no bound.
IN_SITU_UPPER_BOUND_KEYS: tuple[str, ...] = ("max_cov_w_Ts", "max_cov_w_gas", "max_ustar")


# ──────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────

@dataclass
class TFParams:
    """Fitted transfer function parameters for one (gas, class/period)."""
    fc: float           # cutoff frequency [Hz]
    Fn: float           # normalization factor (ratio of variances)
    tf_model: str       # 'iir' or 'iir_phase'
    t_lpf: float | None = None  # Phase B: LPF-induced time lag [s] (h_hp only)
    # Linear-in-f noise term for psa_a21 / linear noise methods:
    #   f·S_gas = Fn · f·S_ref · H²(f) + f·b
    # None when the fit had no noise term (noise_method='none').
    b: float | None = None
    noise_method: str | None = None  # 'none' | 'psa_a21' | 'linear' | 'h_hp'
    # Effective upper fit frequency [Hz] when adaptive_fmax was applied
    # (the rolloff knee where the fit was truncated). None when the
    # configured fmax was used (no truncation).
    fmax_eff: float | None = None
    # True when the fit railed — fc pinned to a bound or at/above Nyquist, i.e.
    # the fit never constrained fc. ``fc`` is kept (for diagnostics) but must
    # NOT be treated as a measured cut-off: downstream applies no HF band-pass
    # correction and labels the slot 'unresolved' (see aggregates.scf_reason).
    unresolved: bool = False
    # Low-frequency roll-off classification when unresolved: 'no_rolloff'
    # (ratio flat above f_min — no resolvable attenuation, applying none is
    # correct) or 'unrepresentable' (ratio declines monotonically — attenuation
    # is present but the IIR form can't represent it, so 'none' under-corrects).
    rolloff_diag: str | None = None
    # True when this class was not fitted but back-filled from a neighbour class
    # ('eddypro' selection only, to reproduce EddyPro's post-regression fill).
    # The value looks measured but is carried — flagged so it never passes as a
    # fit. 'optimal' never back-fills (an unfitted class stays unresolved).
    carried: bool = False


@dataclass
class CorrectionFactorModel:
    """Ibrom-style parametric BPCF model: BPCF = c1*U/(c2+fc) + 1."""
    c1: float
    c2: float


@dataclass
class SpectralAssessmentConfig:
    """Configuration for the spectral assessment."""
    # TF fitting
    tf_model: str = 'iir'
    # Per-species fit range overrides; keyed by lowercase species name.
    # Missing species fall back to default_fit_range.
    fit_range: dict = field(default_factory=dict)
    default_fit_range: tuple = (0.005, 2.0)
    # The gases the assessment fits, by lowercase species name. None = every
    # gas with a stored spectrum. A gas left out gets no fit and no factor,
    # and the result's ``notes`` say so (``select_gases``).
    gases: list | None = None

    # Classification
    # A sorbing species (H2O, NH3) on a closed path: by RH class (9 bins:
    # 10-90%), ``rh_classed``. Every other gas -- CO2, CH4, N2O, and a sorbing
    # species on an open path -- by month group or user-defined map.
    # Default: all months in a single class (matches EP's sa_co2_g1_start=1, g1_stop=12).
    # To classify per-month, use {m: m for m in range(1, 13)}.
    rh_bins: list = field(default_factory=lambda: list(range(10, 100, 10)))
    month_class_map: dict = field(default_factory=lambda: {m: 0 for m in range(1, 13)})

    # ── Ensemble selection mode ──
    #   'optimal' — fluxit native: SNR-based spectral gate, upper bounds, a
    #               per-bin sample floor, half-open RH intervals, no back-fill.
    #   'eddypro' — reproduce EddyPro's cospectra_qaqc filter (open RH intervals;
    #               sparse classes back-filled and flagged-as-carried). ep2fluxit
    #               default, to reproduce the source run.
    # A run records which mode produced its assessment (persisted in the config).
    selection: str = 'optimal'
    # How a railed-fc gas band-pass is computed: 'eddypro' runs the full
    # band-pass with the railed cut-off (reproduces EddyPro's BPCF%of);
    # 'optimal' sets the experimental low-pass term to 1 (see the railed-fc
    # branch in spectral_corrections). Independently settable; its default is
    # derived from the compatibility mode alongside ``selection``.
    railed_bandpass: str = 'optimal'
    # Which degraded w'T' covariances the Ibrom fit takes from the summary:
    # 'native' fluxit's own (degH_*), 'eddypro' EddyPro's DC term and
    # one-bin-high IIR (degH_ep_*). The reduction stores both (recipe 31,
    # fluxit-120); the choice is the project's, from the compatibility mode.
    degraded_cov: str = 'native'
    # Compatibility mode that produced this assessment ('eddypro' | 'native'),
    # recorded for provenance. Individual behaviours may be overridden away from
    # it — see fluxit.compatibility and the assessment's compatibility manifest.
    compatibility: str = 'native'

    # QA/QC thresholds — all in SI canonical units. The covariance-space
    # values stand for a flux at a nominal 41.6 mol/m³ of dry air (101 325 Pa,
    # 20 °C; timelag_assessment.NOMINAL_DRY_AIR_DENSITY) — in 'eddypro' mode
    # ep2fluxit overwrites them from the ini.
    min_cov_w_Ts: float = 0.02       # K·m/s (≈ |H| ≳ 20 W/m²)
    # The minimum |w'c'| of a gas, kinematic mol/mol·m/s (× 41.6 mol/m³ = the
    # flux in mol/m²/s): for each gas a flux a few times a fast analyser's
    # half-hourly noise on it, so that a half-hour passing it has a real
    # covariance peak — a lag worth a vote for the default time-lag windows,
    # a cospectrum worth fitting — rather than the noise's. The time-lag votes
    # read the same numbers (default_min_cov_w_gas). A gas without an entry
    # below takes this scalar, N2O's: an unknown gas's flux has no known
    # scale, and a minimum too high for it leaves it no votes and no
    # half-hour to fit, as CO2's 2 µmol/m²/s left CH4 without a single vote
    # on csi-week (fluxit-203).
    min_cov_w_gas: float = 2.4e-11   # ≈ 1 nmol/m²/s: any gas not listed below
    # Per-species minima, keyed by lowercase species name; a project's own
    # min_cov_w_gas.<gas> replaces one, its min_cov_w_gas the scalar above.
    min_cov_w_gas_overrides: dict = field(default_factory=lambda: {
        'co2': 4.8e-8,    # ≈ 2 µmol/m²/s
        'h2o': 1.1e-5,    # ≈ 0.46 mmol/m²/s, |LE| ≈ 20 W/m²
        'ch4': 2.4e-10,   # ≈ 10 nmol/m²/s
        'n2o': 2.4e-11,   # ≈ 1 nmol/m²/s
    })
    min_ustar: float = 0.1           # m/s
    # Upper bounds mirroring the minima (None = no upper bound). EddyPro's
    # sa_max_h / sa_max_le / sa_max_<gas> / sa_max_ustar; ep2fluxit populates them.
    # Catch spikes and implausible fluxes that nothing else screens.
    max_cov_w_Ts: float | None = None
    max_cov_w_gas: float | None = None
    max_cov_w_gas_overrides: dict = field(default_factory=dict)
    max_ustar: float | None = None
    max_hf5_pct: float = 4.0         # % — fluxit-only; a crude SNR proxy, kept
                                     # in 'optimal', has no EddyPro equivalent so
                                     # it is disabled in 'eddypro' mode.
    min_samples_per_class: int = 20
    # Minimum contributing slots per *bin*, not only per class. Under-populated
    # bins sit at the frequency extremes where the cut-off is decided; they are
    # dropped from the fit. 0 disables. EddyPro applies its single sa_min_smpl
    # (default 10) per bin — ep2fluxit writes that here; native 'optimal' keeps a
    # small floor alongside the per-class 20.
    min_samples_per_bin: int = 3

    # ── SNR spectral gate ('optimal' only) ──
    # Reject a slot whose gas OR reference (sonic-T) spectrum is noise-dominated
    # at the top of the TF fit band: require (S - N)/N >= snr_min, with N the
    # white-noise floor from the existing hf_noise_method / hfn_fmin fit and S
    # the spectrum at f_range[1]. Tests the spectrum itself instead of the flux-
    # magnitude proxy. Degenerate when hfn_fmin >= fs/2 (noise band collapses) →
    # falls back to the flux gate, logged.
    #
    # OFF by default: snr_min is PROVISIONAL and must be measured before the gate
    # is trusted — run scripts/sweep_snr_min.py on the campaign stores to find
    # the knee where FI-Sii's spurious cut-off disappears while clean sites are
    # untouched, then set snr_gate=true, snr_min=<measured> in 'optimal' runs.
    # (Shipping it on with an unmeasured threshold is exactly what the spec
    # warns against.)
    snr_gate: bool = False
    snr_min: float = 3.0
    # White-noise floor is the median PSD over the top ``snr_noise_octave``
    # fraction of the band up to Nyquist. The fast-rolling gas spectrum is
    # noise-dominated there and robust; the slowly-rolling sonic-T reference is
    # more sensitive, so this is a second calibration lever alongside snr_min —
    # tune both together on the cluster sweep. Larger → window nearer Nyquist.
    snr_noise_octave: float = 0.5

    # Quality gate after Vitale et al. (2020), on the post-timelag QC battery
    # the reduction persists: stationarity after Mahrt (1998) on H and on the
    # gas's own flux (``qc_m98_H``, ``qc_m98_<flux>``), integral turbulence
    # characteristics after Foken & Wichura (1996) on w (``qc_itc_w``). Each is
    # no error / moderate / severe on Vitale's thresholds, the ones
    # ``clean_fluxes`` applies; the half-hour takes the worst of the three.
    # One of ``QUALITY_GATES``: 'off' (default), 'no_error' (keeps no-error
    # half-hours only), 'no_or_moderate_error' (also keeps moderate ones).
    quality_gate: str = 'off'

    # Noise handling
    hf_noise_method: str = 'psa_a21'
    hfn_fmin: float = 1.0   # Hz, min freq for HF noise estimation (linear method)
    # Replicate each log-bin's value by its FFT-line count before fitting
    # (EP behaviour, "UnbinSpectra"). When False, every bin gets equal
    # weight — useful diagnostic when the bin_counts weighting biases
    # the fit toward high-f noise.
    unbin: bool = True
    # Adaptive upper-fit-frequency: per class, truncate the fit band at
    # the rolloff knee (where smoothed ratio is at its global minimum
    # inside the configured band). Pure 2-param IIR is used in this
    # mode (noise term unnecessary because we cut below the noise
    # plateau). Falls back to the configured fmax + configured
    # hf_noise_method when the knee can't be reliably detected.
    adaptive_fmax: bool = False

    # Acquisition sampling frequency [Hz], set from Site.sampling_frequency at
    # assess time. Enables the Nyquist sanity checks (warn when hfn_fmin >= fs/2
    # or a fitted cut-off >= fs/2). None disables them.
    sampling_frequency: float | None = None

    # Ibrom model cutoff frequencies
    ibrom_fc_values: list = field(default_factory=lambda: [
        1.626, 0.614, 0.277, 0.133, 0.065, 0.032, 0.016, 0.008, 0.004
    ])
    # BPCF bounds for fallback to Ibrom.
    # Per-species overrides; missing species use default_bpcf_bounds.
    bpcf_bounds: dict = field(default_factory=dict)
    default_bpcf_bounds: tuple = (0.8, 5.0)
    default_bpcf_bounds_sorbing: tuple = (0.8, 20.0)

    # Low-flux thresholds for the in_situ → Ibrom fallback, in EddyPro's
    # Flux0 currency (bpcf_fratini_12.f90:205-223). Per gas, EP switches to
    # Ibrom when |H| < min_un_H OR |gas flux| < min_un_<gas> (OR the BPCF is
    # out of bounds). H and LE are the Level-0 (uncorrected, pre-WPL) fluxes.
    min_un_H: float = 20.0            # W/m², sensible heat (all gases' 1st term)
    min_un_LE: float = 20.0           # W/m², latent heat (H2O's 2nd term)
    # Per-gas uncorrected molar-flux thresholds, in SI mol/m²/s. EP's
    # sa_min_un_co2/ch4/gas4 are in µmol/m²/s; ep2fluxit converts them ×1e-6.
    min_un_gas_flux: dict = field(default_factory=lambda: {
        'co2': 2e-6,    # 2 µmol/m²/s
    })
    min_un_gas_flux_default: float = 2e-6   # mol/m²/s, for gases not overridden

    # If True, all per-slot QC thresholds (min_cov_w_Ts, min_cov_w_gas,
    # min_ustar, max_hf5_pct) are bypassed and EVERY interval contributes
    # to the ensemble.  Useful for diagnostic comparisons against EP when
    # we want to remove QC asymmetries.  Default False (apply QC).
    skip_qc: bool = False

    # ── H2O fc(RH) model ──
    # How the per-RH-class cut-off frequencies are turned into the
    # fc(RH) = exp(A·x² + B·x + C) model (H2O only; CO2/CH4/gas4 read their
    # class fc directly and never touch this):
    #   'log_all'  — legacy: log-space residual over all valid classes.
    #   'eddypro'  — bit-faithful EddyPro reproduction (linear residual,
    #                x = RH/100, LM recipe + carrying). ep2fluxit default.
    #   'log_lnis' — log residual + robust point selection (longest
    #                non-increasing subsequence + top-class endpoint guard).
    # Native fluxit default is 'log_lnis'; ep2fluxit writes 'eddypro'.
    fc_rh_fit: str = 'log_lnis'
    # Stricter sample floor for the *highest* RH class only (log_lnis endpoint
    # guard): the top class is uniquely unpoliceable by monotonicity, so it is
    # merged into the class below until it holds >= this many intervals. Falls
    # back to min_samples_per_class when None.
    fc_rh_n_min_top: int = 30

    # ── Phase B options ──
    # TF source: 'psa' (power spectral, Phase A) or 'csa' (cospectral). Unset,
    # DEFAULT_TF_SOURCE, as for a project that names none (fluxit-214: one
    # default, read everywhere).
    tf_source: str = DEFAULT_TF_SOURCE
    # Fitting method: 'h' (Phase A) or 'h_hp' (Peltola Method 4)
    # 'h_hp' is forced when tf_source='csa'.
    fitting_method: str = 'h'
    # The pipeline's time lags a cospectral fit's cospectra are rotated to
    # (``timelag_io.pipeline_timelag_signature``, set by ``run._build_sa_config``
    # for tf_source='csa'): the method, its nominal overrides and donor, and the
    # content of the time-lag assessment it reads. Recorded so that ``run``
    # fits again when the lags would differ. None for a power-spectral fit,
    # which no lag changes (and then not recorded at all).
    pipeline_timelag: str | None = None
    # Ensemble averaging: 'mean' (arithmetic) or 'median' (robust to outliers)
    ensemble_method: str = 'mean'
    # Classification: 'static' (Phase A) or 'rolling' (time window)
    classification_mode: str = 'static'
    # Rolling window parameters
    window_days: int = 30
    step_days: int = 7
    segment_boundaries: list = field(default_factory=list)


@dataclass
class GasEntry:
    """Describes one gas species for the spectral assessment."""
    species: str       # lowercase species name, e.g. 'co2', 'h2o', 'ch4'
    sorbing: bool      # fitted in RH classes with an fc(RH) model: rh_classed()


def rh_classed(species: str, path_type: str) -> bool:
    """Whether a gas's in-situ fit is split into RH classes with an fc(RH)
    model: a sorbing species (``species.ini``) measured through a closed path.

    The humidity dependence is the gas held and released by the walls of the
    tube, the filter and the cell, which an open path does not have: its
    water vapour is attenuated by the path, the separation and the response
    time as CO2 is, so it is fitted as CO2 is, in one class (Grey, 25 Nov,
    fluxit-254). ``path_type`` is the analyser's (``instruments.gas_path_type``);
    an empty one is a closed path, as everywhere else.
    """
    from fluxit.species import is_sorbing
    return is_sorbing(species) and str(path_type or "").strip().lower() != "open"


@dataclass
class FcRhModel:
    """fc(RH) = exp(A·x² + B·x + C) for a sorbing gas.

    ``rh_scale`` records the x convention the coefficients were fitted in and
    MUST be honoured at evaluation time:
      - 'percent'  → x = RH in %   (log_all, log_lnis)
      - 'fraction' → x = RH / 100  (eddypro)

    ``fc_max_rh`` (optional) is the highest RH (in %) the model is trusted to
    extrapolate to; above it, evaluation holds fc constant at fc(fc_max_rh).
    None means no clamp. Used only by the drop+clamp endpoint-guard fallback.
    """
    A: float
    B: float
    C: float
    rh_scale: str = "percent"
    fc_max_rh: float | None = None

    def eval(self, rh_pct: float) -> float:
        rh = rh_pct if self.fc_max_rh is None else min(rh_pct, self.fc_max_rh)
        x = (rh / 100.0) if self.rh_scale == "fraction" else rh
        return math.exp(self.A * x * x + self.B * x + self.C)


#: The humidities (%) at which a sorbing gas's fc(RH) model is said in words.
FC_RH_SAID_AT = (50.0, 70.0, 90.0)


def describe_fc_rh(gas: str, model: FcRhModel) -> str:
    """A sorbing gas's fc(RH) model in plain words, for the run log.

    Its cut-off at 50, 70 and 90 % RH, or a single cut-off when the model is
    flat (the three agree as printed): a constant fallback is
    ``exp(0·x² + 0·x + C)``, which in coefficients reads as nonsense.
    """
    said = [f"{model.eval(rh):.3g}" for rh in FC_RH_SAID_AT]
    if len(set(said)) == 1:
        return (f"{gas.upper()} cut-off frequency: {said[0]} Hz, "
                "one cut-off for every humidity")
    at = ", ".join(f"{fc} Hz at {rh:g} %" for fc, rh in zip(said, FC_RH_SAID_AT, strict=True))
    return f"{gas.upper()} cut-off frequency by relative humidity: {at}"


def classes_fitted(n: int) -> str:
    """'1 class fitted' / 'n classes fitted'."""
    return f"{n} class fitted" if n == 1 else f"{n} classes fitted"


@dataclass
class SpectralAssessmentResult:
    """Complete output of the spectral assessment phase."""
    tf_params: dict                     # {(species, class_or_period_key): TFParams}
    h2o_fc_model: FcRhModel | None      # shortcut for H2O (backward compat)
    ibrom_stable: CorrectionFactorModel | None
    ibrom_unstable: CorrectionFactorModel | None
    config: SpectralAssessmentConfig
    # Per-species fc(RH) models for sorbing gases: {species: FcRhModel}
    sorbing_fc_models: dict | None = None
    # Phase B extensions
    classification_mode: str = 'static'            # 'static' or 'rolling'
    period_timestamps: list | None = None           # ordered period centers (rolling)
    h2o_fc_periods: dict | None = None              # {period_key: (A,B,C)} (rolling)
    # Rolling mode's per-period fc(RH) models for every sorbing gas, H2O's
    # included: {species: {period_key: FcRhModel}}. ``h2o_fc_periods`` is
    # this map's ``h2o`` entry, kept for files written before it existed.
    sorbing_fc_periods: dict | None = None
    # Selection diagnostics (assessment-side): per-gas {'mode', 'n_accepted',
    # 'reasons': {test: count}, 'snr_gate', 'per_class': {cls: {n_slots,
    # n_bins}}}. Records why slots were dropped and how populated each class is —
    # so an odd ensemble can be diagnosed without rebuilding it by hand.
    selection_report: dict | None = None
    # What the assessment says about itself in words, one line each: a gas
    # the configuration left out (``SpectralAssessmentConfig.gases``).
    notes: list[str] = field(default_factory=list)
    # The cospectral fit's rotation to the pipeline's lags (``relag_to_pipeline``):
    # per gas {'rotated', 'unmoved', 'no_quadrature', 'no_lag', 'beyond',
    # 'max_relag_s', 'median_shift_s', 'max_abs_shift_s'}, or {'unavailable':
    # reason} when the pipeline's lags could not be had. None: not rotated
    # (a power-spectral fit, which no lag changes, or no pipeline given).
    relag: dict | None = None
    # The fc(RH) endpoint guard's pooling (static mode, ``fc_rh_fit =
    # log_lnis``): per sorbing gas {RH class pooled: the class whose ensemble
    # took its half-hours}, e.g. {'h2o': {90: 60, 80: 60, 70: 60}}. A pooled
    # class has no fit of its own; a half-hour classed there reads the class
    # it was pooled into (``spectral_corrections._fitted_t_lpf``). None: no
    # class was pooled.
    pooled_classes: dict | None = None


#: The largest lag difference, in seconds, across which a half-hour's w'gas'
#: cospectrum is rotated to the pipeline's lag for the cospectral fit.
#: Through the stored, Welch-segmented product the rotation's residue grows
#: in proportion to the difference: per half-hour about 1 % of the cospectral
#: peak (1.1-1.9 % in the f·Co form the store holds) and 0.3 % of the band
#: integral per second (docs/evidence/2026-09-21-relagging-error-budget.md).
#: A half-hour further from the pipeline's lag is left out of its ensemble
#: (``relag_beyond``) rather than trusted.
MAX_RELAG_S = 1.0

#: Row key ``<prefix><gas>``: why the rotation leaves a half-hour out of that
#: gas's ensemble (``relag_no_lag``, ``relag_beyond``, ``relag_no_quadrature``).
RELAG_LEFT_OUT = "_relag_left_out_"


def _partner(co_col: str, member: str) -> str | None:
    """The other column of the stored pair ``Co_<x>_<y>`` when ``member`` is
    one of them (column names may hold underscores themselves)."""
    body = co_col.removeprefix("Co_")
    if body.startswith(member + "_"):
        return body[len(member) + 1:]
    if body.endswith("_" + member):
        return body[:-len(member) - 1]
    return None


def _row_epochs(timestamps) -> np.ndarray:
    from fluxit.steps.flux.timelag_assessment import summary_epochs
    return summary_epochs(pd.DataFrame({"timestamp": list(timestamps)}))


def relag_to_pipeline(
    spectra_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    column_map: dict[str, str],
    gases,
    lags: dict[str, dict[int, float]],
    *,
    merged_rows: list[dict] | None = None,
    max_relag_s: float = MAX_RELAG_S,
):
    """Each half-hour's w'gas' cospectrum rotated from the reduction's lag to
    the pipeline's (Route B, docs/design/cospectral-tf-and-timelag.md).

    ``lags`` is ``{gas column: {slot start, UTC epoch s: lag s}}``, the lag
    the pipeline's time-lag method applies (``timelag_io.pipeline_lags``),
    positive where the gas lags w; the stored ``Co_w_<gas>`` carries the
    reduction's ``timelag_applied_<col>``. The difference ``dt`` is applied
    with the stored quadrature (``xspectra.relag_cospectrum``, the gas moved
    ``dt`` earlier); ``dt = 0`` leaves the cospectrum as stored. A half-hour
    is left out of the gas's ensemble, by name in the selection report, when
    either lag is unknown (``relag_no_lag``), when ``|dt|`` exceeds
    ``max_relag_s`` (``relag_beyond``), or when it has no quadrature to
    rotate with (``relag_no_quadrature``). The normalising FFT covariance
    stays the stored one, as the Spectral page's drawn rotation does.

    Returns ``(spectra_df, summary_df, merged_rows, report)``: copies with
    the rotated cospectra and a ``RELAG_LEFT_OUT<gas>`` column / key, and
    the per-gas counts (``SpectralAssessmentResult.relag``).
    """
    from fluxit.xspectra import relag_cospectrum

    spectra = spectra_df.copy()
    summary = summary_df.copy()
    spec_epochs = _row_epochs(spectra["timestamp"]) if len(spectra) else np.zeros(0, int)
    sum_epochs = _row_epochs(summary["timestamp"]) if len(summary) else np.zeros(0, int)
    row_updates: dict[int, dict] = {}
    report: dict[str, dict] = {}
    for ge in gases:
        gas = ge.species if isinstance(ge, GasEntry) else str(ge)
        co_col = column_map.get(f"Co_w_{gas}")
        gas_col = (column_map.get(f"S_{gas}") or "")[2:]
        other = _partner(co_col, gas_col) if co_col and gas_col else None
        if co_col not in spectra.columns or other is None:
            continue
        q_col = "Q_" + co_col[3:]
        applied_col = "timelag_applied_" + gas_col
        reduction = dict(zip(sum_epochs.tolist(), pd.to_numeric(
            summary[applied_col], errors="coerce").to_numpy(dtype=float).tolist()
            if applied_col in summary.columns else [np.nan] * len(summary), strict=True))
        target = lags.get(gas_col) or {}
        counts = dict.fromkeys(("rotated", "unmoved", "no_quadrature", "no_lag", "beyond"), 0)
        shifts: list[float] = []
        reasons: dict[int, str | None] = {}
        new_co = list(spectra[co_col])
        q_cells = spectra[q_col].tolist() if q_col in spectra.columns else [None] * len(spectra)
        f_cells = spectra["freq_bins"].tolist() if "freq_bins" in spectra.columns \
            else [None] * len(spectra)
        for j, t in enumerate(spec_epochs.tolist()):
            co = _to_array(new_co[j])
            if co is None:
                continue
            l0, l1 = reduction.get(t, np.nan), target.get(t, np.nan)
            if not (np.isfinite(l0) and np.isfinite(l1)):
                reasons[t] = "relag_no_lag"
                continue
            dt = float(l1) - float(l0)
            if abs(dt) > max_relag_s:
                reasons[t] = "relag_beyond"
                continue
            if dt == 0.0:
                counts["unmoved"] += 1
                shifts.append(0.0)
                continue
            q, f = _to_array(q_cells[j]), _to_array(f_cells[j])
            if q is None or f is None or q.shape != co.shape or f.shape != co.shape:
                reasons[t] = "relag_no_quadrature"
                continue
            new_co[j] = relag_cospectrum(co, q, f, dt, leading=gas_col,
                                         col_x=gas_col, col_y=other)
            counts["rotated"] += 1
            shifts.append(dt)
            row_updates.setdefault(t, {})[co_col] = new_co[j]
        for why in reasons.values():
            counts[why.removeprefix("relag_")] += 1
        spectra[co_col] = new_co
        summary[RELAG_LEFT_OUT + gas] = [reasons.get(t) for t in sum_epochs.tolist()]
        for t, why in reasons.items():
            row_updates.setdefault(t, {})[RELAG_LEFT_OUT + gas] = why
        arr = np.asarray(shifts, dtype=float)
        report[gas] = {**counts, "max_relag_s": float(max_relag_s),
                       "median_shift_s": float(np.median(arr)) if arr.size else None,
                       "max_abs_shift_s": float(np.max(np.abs(arr))) if arr.size else None}
    rows = merged_rows
    if merged_rows is not None and row_updates:
        epochs = _row_epochs(r["timestamp"] for r in merged_rows) if merged_rows \
            else np.zeros(0, int)
        rows = [{**r, **row_updates[t]} if t in row_updates else r
                for r, t in zip(merged_rows, epochs.tolist(), strict=True)]
    return spectra, summary, rows, report


# ──────────────────────────────────────────────────────────────────────
# 1. Ensemble accumulation
# ──────────────────────────────────────────────────────────────────────

#: The sign the reference covariance w'T' must have for a half-hour to enter
#: a cospectral (csa) ensemble: convective conditions, where the reference
#: cospectrum's S/N is best for TF fitting.
CSA_REF_SIGN = +1


def _dominant_flux_sign(
    summary_df: pd.DataFrame,
    cov_col: str,
    min_cov: float,
    ref_col: str,
    min_ref_cov: float,
) -> int:
    """The dominant flux direction of a gas among the half-hours a
    cospectral ensemble can take.

    Returns +1 if most candidate intervals have a positive gas covariance,
    -1 if negative. Used for CSA to filter intervals by flux direction
    (Peltola et al. 2021: only average cospectra with consistent sign).
    A candidate has a reference covariance ``ref_col`` of the sign the
    ensemble requires (:data:`CSA_REF_SIGN`) and at least ``min_ref_cov`` in
    size (the ``low_H`` gate), and a gas covariance above ``min_cov`` (the
    ``low_flux`` gate). The vote is not taken over the whole record: a
    nocturnal majority (CO₂ respiration under stable w'T' < 0) can never
    enter the ensemble, and letting it vote kept only the daytime minority
    of the opposite sign (station long, fluxit-168: 33 daytime emission
    half-hours instead of about a thousand of uptake).

    A missing covariance column (e.g. the species was fully screened out
    during onboarding) yields the neutral +1 rather than a ``KeyError``;
    every interval then fails QA downstream anyway.
    """
    if cov_col not in summary_df.columns or ref_col not in summary_df.columns:
        return +1
    gas = pd.to_numeric(summary_df[cov_col], errors="coerce")
    ref = pd.to_numeric(summary_df[ref_col], errors="coerce")
    candidate = (np.sign(ref) == CSA_REF_SIGN) & (ref.abs() >= min_ref_cov) \
        & (gas.abs() > min_cov)
    above = gas[candidate]
    if len(above) == 0:
        return +1
    return +1 if (above > 0).sum() >= (above < 0).sum() else -1


def _gas_cov_threshold(gas: str, config: SpectralAssessmentConfig) -> float:
    """Return the minimum |w'c'| of a gas species, kinematic (mol mol-1 m s-1)
    as configured; ``gas_cov_bounds`` puts it in its column's unit."""
    return config.min_cov_w_gas_overrides.get(gas, config.min_cov_w_gas)


def default_min_cov_w_gas(gas: str) -> float:
    """The default minimum |w'c'| of a gas species (lower case, ``h2o``), a
    kinematic mol mol-1 m s-1: this assessment's own (``min_cov_w_gas`` and
    its overrides: about 2 umol m-2 s-1 for CO2, |LE| 20 W m-2 for H2O,
    10 nmol m-2 s-1 for CH4, 1 nmol m-2 s-1 for N2O and for any other gas,
    at 41.6 mol m-3 of air) and the one a half-hour must reach to vote for the default
    time-lag windows (``timelag_assessment.votes``), each converted to its
    column's unit by ``timelag_assessment.in_column_unit``. The one place
    both read it from."""
    return _gas_cov_threshold(gas.lower(), SpectralAssessmentConfig())


def gas_cov_bounds(gas: str, config: SpectralAssessmentConfig, cov_col: str,
                   density: float | None) -> tuple[float, float | None]:
    """The (minimum, maximum) |``cov_col``| with which a half-hour of ``gas``
    enters an ensemble (the ``low_flux`` / ``high_flux`` gates; maximum None
    when there is none), in the unit the reduction stores ``cov_col``,
    ``cov_w_<gas column>``, in. The configured bounds (``min_cov_w_gas``,
    ``max_cov_w_gas`` and their per-gas overrides) are kinematic, mol mol-1
    m s-1; an open path's molar-density covariance is a flux in mol m-2 s-1,
    so for it both are multiplied by ``density``, the whole reduction's
    median dry-air density (``timelag_assessment.in_column_unit``, the
    conversion the default time-lag minimum takes). Compared unconverted,
    the default stood for a flux about 40 times weaker than for a closed
    path (fluxit-198)."""
    col = cov_col.removeprefix("cov_w_")
    lo = in_column_unit(_gas_cov_threshold(gas, config), col, density)
    hi = _gas_cov_upper(gas, config)
    return lo, (None if hi is None else in_column_unit(hi, col, density))


def _gas_fit_range(gas: str, config: SpectralAssessmentConfig) -> tuple:
    """Return the (f_low, f_high) fit range for a gas species."""
    return config.fit_range.get(gas, config.default_fit_range)


def _gas_bpcf_bounds(gas: str, sorbing: bool,
                     config: SpectralAssessmentConfig) -> tuple:
    """Return the (low, high) BPCF bounds for a gas species."""
    if gas in config.bpcf_bounds:
        return config.bpcf_bounds[gas]
    return config.default_bpcf_bounds_sorbing if sorbing else config.default_bpcf_bounds


def _classify_interval(
    ts: pd.Timestamp,
    rh: float,
    sorbing: bool,
    config: SpectralAssessmentConfig,
) -> Hashable | None:
    """Return the classification key for one interval, or None to skip.

    Sorbing species (H2O, NH3): classify by RH bin.
    Non-sorbing species (CO2, CH4, ...): by month_class_map.
    """
    if sorbing:
        if not np.isfinite(rh):
            return None
        bins = config.rh_bins                       # class centres, e.g. 10..90
        half = (bins[1] - bins[0]) / 2.0 if len(bins) >= 2 else 5.0
        selection = str(getattr(config, 'selection', 'optimal')).lower()
        if selection == 'eddypro':
            # Open intervals (c-half, c+half): RH <= bins[0]-half, RH >=
            # bins[-1]+half and exact boundary values (15.0, 25.0 …) fall in no
            # class and are dropped — matches EddyPro's fit_rh_to_cutoff.
            for c in bins:
                if (c - half) < rh < (c + half):
                    return c
            return None
        # 'optimal': half-open [c-half, c+half) clamped to cover the full range,
        # so RH <= 5, RH >= 95 and exact boundaries are classed, not dropped.
        for c in bins[:-1]:
            if rh < c + half:
                return c
        return bins[-1]
    else:
        month = ts.month
        return config.month_class_map.get(month, month)


def _spectrum_snr_at(f_bins, spec, hfn_fmin, f_top, bin_counts=None,
                     noise_octave=0.5):
    """``(S − N) / N`` at ``f_top`` for one slot's variance-preserving spectrum.

    ``N`` is the **white-noise floor** carried up to ``f_top``: white noise has a
    flat power spectral density, so its floor level ``N0`` is estimated as the
    median PSD (``S = f·S / f``) over the top octave near Nyquist
    (``f >= noise_octave · f_nyq``), where the turbulent signal has rolled off
    and instrument noise dominates; ``N = N0 · f_top`` in f·S space. ``S`` is the
    spectrum value at the bin nearest ``f_top``. The ratio is scale-invariant, so
    it is the same on the raw or variance-normalised spectrum.

    A clean spectrum has real signal well above the noise floor at ``f_top`` →
    large SNR (kept); a noise-inflated one has ``S ≈ N`` → SNR ≈ 0 (rejected).

    NOTE: this deliberately does NOT reuse the EddyPro HF-noise *subtraction*
    line (``m·f + q`` over ``f >= hfn_fmin``). That line is fit through the
    signal roll-off and, for a rolled-off spectrum, sits above the signal at
    ``f_top`` (negative SNR) or crosses zero (``N ≤ 0``) — so it never fired.
    A robust, always-positive noise floor is required for the gate to work.

    Returns ``None`` when it can't estimate the floor (too few HF bins,
    non-finite, or ``N0 ≤ 0``); the caller then does not reject on SNR.
    """
    f = np.asarray(f_bins, dtype=float)
    s = np.asarray(spec, dtype=float)
    fpos = f[np.isfinite(f) & (f > 0)]
    if fpos.size == 0:
        return None
    f_nyq = float(fpos.max())
    lo = max(hfn_fmin, noise_octave * f_nyq)
    win = np.isfinite(s) & (f > 0) & (f >= lo) & (f <= f_nyq)
    psd = s[win] / f[win]                        # S = (f·S) / f
    psd = psd[np.isfinite(psd)]
    if psd.size < 3:
        return None
    n0 = float(np.median(psd))
    if not np.isfinite(n0) or n0 <= 0:
        return None
    N = n0 * f_top                               # white-noise floor at f_top
    idx = int(np.argmin(np.abs(f - f_top)))
    S = s[idx]
    if not np.isfinite(S):
        return None
    return (S - N) / N


def accumulate_ensembles(
    spectra_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    gas: str,
    config: SpectralAssessmentConfig,
    column_map: dict[str, str],
    sorbing: bool = False,
    selection_out: dict | None = None,
    merged_rows: list[dict] | None = None,
    slot_out: dict | None = None,
    spectra_out: dict | None = None,
    pooled_out: dict | None = None,
) -> dict[Hashable, dict]:
    """Accumulate ensemble-averaged spectra per classification class.

    Parameters
    ----------
    spectra_df : DataFrame from spectra.parquet
    summary_df : DataFrame from summary.parquet
    gas : lowercase species name (e.g. 'co2', 'h2o', 'ch4', 'n2o')
    config : assessment configuration
    column_map : maps generic names to actual column names
    sorbing : if True, classify by RH; else by month
    merged_rows : the inner join of summary and spectra on ``timestamp``
        (suffixes ``_sum``/``_spec``) as one dict per slot, made once by a
        caller that fits many times (``fluxit.assess_api``); None joins here.
        The same values, so the same ensembles.
    slot_out : optional out-dict, filled with each slot's verdict by its
        ``timestamp``: the reason it was left out, or ``("class", key)`` for
        the class whose ensemble it entered (after the endpoint guard's
        pooling); a slot whose class was too small to fit is
        ``"class_too_small"``. Records only; changes no number.
    spectra_out : optional out-dict, filled for each slot that entered an
        ensemble, by its ``timestamp``, with ``(gas, ref)``: the normalised
        spectra the ensemble took from it, NaN in the bins where either is
        not finite (the bins it did not count). Records only, so a caller
        can give the spread of the half-hours behind a curve.
    pooled_out : optional out-dict, filled with the fc(RH) endpoint guard's
        pooling, {class pooled: the class whose ensemble took its half-hours}
        (``_merge_top_rh_class``); left empty when it pooled nothing.

    Returns
    -------
    Dict mapping class_key -> {
        'f_bins': ndarray (100,),
        'gas_spec': ndarray (100,) mean f·S_gas,
        'ref_spec': ndarray (100,) mean f·S_Ts,
        'count': ndarray (100,) samples per bin,
    }
    """
    # Column name lookups
    cov_w_Ts_col = column_map.get('cov_w_Ts')
    cov_w_gas_col = column_map.get(f'cov_w_{gas}')
    ustar_col = 'friction_velocity'
    hf5_w_col = column_map.get('qc_hf5_W')
    hf5_Ts_col = column_map.get('qc_hf5_Ts')
    hf5_gas_col = column_map.get(f'qc_hf5_{gas}')

    # PSA: use autospectra.  CSA: use cospectra (normalized by covariance).
    use_csa = config.tf_source == 'csa'
    if use_csa:
        gas_spec_col = column_map.get(f'Co_w_{gas}')
        ref_spec_col = column_map.get('Co_w_Ts')
    else:
        gas_spec_col = column_map.get(f'S_{gas}')
        ref_spec_col = column_map.get('S_Ts')

    # Variance / covariance of the EXACT samples that fed the FFT
    # (post-detrend, post-timelag, power-of-2-truncated, NaN-interpolated).
    # Stored in spectra.parquet by compute_slot_spectra so we can normalise
    # each interval's spectrum by the variance of THAT interval's FFT
    # input — not by a separately-computed variance from a different
    # sample range / processing state, which would shift level and break
    # variance-preserving units.
    def _fft_var_key(s_key: str) -> str | None:
        if not s_key:
            return None
        # 'S_T_SONIC@A' -> 'fft_var_T_SONIC@A'
        return f"fft_var_{s_key[2:]}" if s_key.startswith('S_') else f"fft_var_{s_key}"

    def _fft_cov_key(co_key: str) -> str | None:
        if not co_key:
            return None
        # 'Co_T_SONIC@A_W@A' -> 'fft_cov_T_SONIC@A_W@A'
        return f"fft_cov_{co_key[3:]}" if co_key.startswith('Co_') else f"fft_cov_{co_key}"

    var_gas_col = _fft_var_key(column_map.get(f'S_{gas}'))
    var_ref_col = _fft_var_key(column_map.get('S_Ts'))
    fft_cov_w_Ts_col = _fft_cov_key(column_map.get('Co_w_Ts'))
    fft_cov_w_gas_col = _fft_cov_key(column_map.get(f'Co_w_{gas}'))

    if not all([cov_w_Ts_col, cov_w_gas_col, gas_spec_col, ref_spec_col]):
        logger.warning("Missing column mappings for gas '%s'; skipping ensemble.", gas)
        return {}

    # Merge summary and spectra on timestamp
    if merged_rows is None:
        merged = pd.merge(
            summary_df, spectra_df,
            on='timestamp', how='inner', suffixes=('_sum', '_spec'),
        )
        rows = (row for _, row in merged.iterrows())
    else:
        rows = iter(merged_rows)

    # The gas bounds in the column's own unit, with the median dry-air
    # density of the half-hours this assessment is given.
    cov_threshold, cov_upper = gas_cov_bounds(gas, config, cov_w_gas_col,
                                              dry_air_density(summary_df))

    # CSA: determine dominant flux direction and filter intervals
    # (Peltola et al. 2021: only average cospectra with consistent sign)
    gas_flux_sign = None
    ts_flux_sign = None
    if use_csa:
        gas_flux_sign = _dominant_flux_sign(summary_df, cov_w_gas_col, cov_threshold,
                                            cov_w_Ts_col, config.min_cov_w_Ts)
        ts_flux_sign = CSA_REF_SIGN
        logger.debug("CSA %s: dominant gas flux sign=%+d, Ts flux sign=%+d",
                      gas, gas_flux_sign, ts_flux_sign)

    ensembles: dict[Hashable, dict] = {}

    # ── Selection recording + SNR-gate setup ──
    selection = str(getattr(config, 'selection', 'optimal')).lower()
    f_top = _gas_fit_range(gas, config)[1]
    fs_hz = getattr(config, 'sampling_frequency', None)
    snr_requested = selection != 'eddypro' and getattr(config, 'snr_gate', True)
    snr_degenerate = bool(fs_hz and fs_hz > 0 and config.hfn_fmin >= fs_hz / 2.0)
    snr_active = snr_requested and not snr_degenerate
    if snr_requested and snr_degenerate:
        logger.warning("SNR gate disabled for %s: hfn_fmin=%.3g Hz >= Nyquist "
                       "(fs=%.4g Hz); falling back to the flux gate.",
                       gas, config.hfn_fmin, fs_hz)
    reasons: dict[str, int] = {}
    n_accepted = 0
    row: Any = None

    def _reject(r: str) -> None:
        reasons[r] = reasons.get(r, 0) + 1
        if slot_out is not None:
            slot_out[row['timestamp']] = r

    for row in rows:
        # Scalar QA/QC gate (cov / flux / u* bounds, hf5, stationarity).
        cov_w_Ts = row.get(cov_w_Ts_col)
        cov_w_gas = row.get(cov_w_gas_col)
        ustar = row.get(ustar_col)

        reason = _selection_reason(cov_w_Ts, cov_w_gas, ustar,
                                   row, hf5_w_col, hf5_Ts_col, hf5_gas_col,
                                   config, cov_threshold, gas=gas, cov_upper=cov_upper)
        if reason is not None:
            _reject(reason)
            continue

        # CSA: filter by dominant flux direction
        if use_csa:
            if not np.isfinite(cov_w_gas) or not np.isfinite(cov_w_Ts):
                _reject("csa_sign")
                continue
            if np.sign(cov_w_gas) != gas_flux_sign:
                _reject("csa_sign")
                continue
            if np.sign(cov_w_Ts) != ts_flux_sign:
                _reject("csa_sign")
                continue

        # Classification
        ts = pd.Timestamp(row['timestamp'])
        rh = row.get('rh', np.nan)
        cls = _classify_interval(ts, rh, sorbing, config)
        if cls is None:
            _reject("unclassified")
            continue

        # Extract spectra
        gas_spec = _to_array(row.get(gas_spec_col))
        ref_spec = _to_array(row.get(ref_spec_col))
        f_bins = _to_array(row.get('freq_bins'))
        bc = _to_array(row.get('bin_counts'))

        if gas_spec is None or ref_spec is None or f_bins is None:
            _reject("no_spectrum")
            continue

        n_bins = len(f_bins)
        if len(gas_spec) != n_bins or len(ref_spec) != n_bins:
            _reject("no_spectrum")
            continue

        # Normalize spectra before accumulation.
        # PSA: normalize by time-domain variance so each interval contributes
        #   equally and Fn ≈ 1 regardless of units. Uses the FFT-time variance
        #   (var of the exact samples that fed the FFT) so f·S/var integrates
        #   to ~1 over the FFT band — Parseval-consistent.
        # CSA: normalize by signed covariance, also FFT-time. All intervals
        #   have the same flux sign (filtered above), so division by signed
        #   cov produces positive unit-integral cospectra that preserve phase.
        if use_csa:
            cov_g_fft = row.get(fft_cov_w_gas_col) if fft_cov_w_gas_col else None
            cov_t_fft = row.get(fft_cov_w_Ts_col) if fft_cov_w_Ts_col else None
            if cov_g_fft is None or not np.isfinite(cov_g_fft):
                cov_g_fft = cov_w_gas
            if cov_t_fft is None or not np.isfinite(cov_t_fft):
                cov_t_fft = cov_w_Ts
            if abs(cov_g_fft) < 1e-12 or abs(cov_t_fft) < 1e-12:
                _reject("norm")
                continue
            gas_spec = gas_spec / cov_g_fft
            ref_spec = ref_spec / cov_t_fft
        else:
            gas_var = row.get(var_gas_col) if var_gas_col else None
            ref_var = row.get(var_ref_col) if var_ref_col else None
            if gas_var is None or ref_var is None:
                _reject("norm")
                continue
            if not np.isfinite(gas_var) or not np.isfinite(ref_var):
                _reject("norm")
                continue
            if gas_var <= 0 or ref_var <= 0:
                _reject("norm")
                continue
            gas_spec = gas_spec / gas_var
            ref_spec = ref_spec / ref_var

        # SNR spectral gate ('optimal' only): reject a slot whose gas OR
        # reference (sonic-T) spectrum is noise-dominated at the top of the fit
        # band. Scale-invariant, so applied on the normalised spectra above.
        if snr_active:
            _oct = getattr(config, 'snr_noise_octave', 0.5)
            snr_gas = _spectrum_snr_at(f_bins, gas_spec, config.hfn_fmin, f_top,
                                       bc, noise_octave=_oct)
            snr_ref = _spectrum_snr_at(f_bins, ref_spec, config.hfn_fmin, f_top,
                                       bc, noise_octave=_oct)
            if ((snr_gas is not None and snr_gas < config.snr_min)
                    or (snr_ref is not None and snr_ref < config.snr_min)):
                _reject("snr")
                continue

        # Accumulate
        use_median = config.ensemble_method == 'median'
        if cls not in ensembles:
            ensembles[cls] = {
                'f_bins': f_bins,
                'bin_counts': bc,
                'gas_sum': np.zeros(n_bins),
                'ref_sum': np.zeros(n_bins),
                'count': np.zeros(n_bins, dtype=int),
                'n_intervals': 0,   # contributing intervals (gate quantity)
            }
            if use_median:
                ensembles[cls]['gas_all'] = []
                ensembles[cls]['ref_all'] = []

        ens = ensembles[cls]
        valid = np.isfinite(gas_spec) & np.isfinite(ref_spec)
        ens['gas_sum'][valid] += gas_spec[valid]
        ens['ref_sum'][valid] += ref_spec[valid]
        ens['count'][valid] += 1
        ens['n_intervals'] += 1
        n_accepted += 1
        if slot_out is not None:
            slot_out[row['timestamp']] = ("class", cls)
        if use_median:
            row_gas = np.full(n_bins, np.nan)
            row_ref = np.full(n_bins, np.nan)
            row_gas[valid] = gas_spec[valid]
            row_ref[valid] = ref_spec[valid]
            ens['gas_all'].append(row_gas)
            ens['ref_all'].append(row_ref)
        if spectra_out is not None:
            spectra_out[row['timestamp']] = (np.where(valid, gas_spec, np.nan),
                                             np.where(valid, ref_spec, np.nan))

    # Endpoint guard (log_lnis, sorbing only): the highest-RH class is uniquely
    # unpoliceable by monotonicity, so pool it into the class below until it
    # holds >= fc_rh_n_min_top intervals. Pooling the ensembles (then re-fitting
    # in the per-class loop) is the correct operation, not fc-averaging.
    pooled: dict = {}
    if sorbing and str(getattr(config, 'fc_rh_fit', '')).lower() == 'log_lnis':
        n_min_top = getattr(config, 'fc_rh_n_min_top', None) or config.min_samples_per_class
        pooled = _merge_top_rh_class(ensembles, n_min_top, gas)
    if pooled_out is not None:
        pooled_out.update(pooled)

    result = _finalize_ensembles(ensembles, gas, config)

    if slot_out is not None:
        # A class the endpoint guard pooled lives on in the class it was
        # pooled into; one too small to fit enters no ensemble.
        for ts, verdict in list(slot_out.items()):
            if not isinstance(verdict, tuple):
                continue
            cls = pooled.get(verdict[1], verdict[1])
            slot_out[ts] = ("class", cls) if cls in result else "class_too_small"

    if selection_out is not None:
        min_bin = max(1, int(getattr(config, 'min_samples_per_bin', 0) or 0))
        selection_out['reasons'] = reasons
        selection_out['n_accepted'] = n_accepted
        selection_out['snr_gate'] = 'degenerate' if (snr_requested and snr_degenerate) \
            else ('on' if snr_active else 'off')
        selection_out['per_class'] = {
            str(cls): {
                'n_slots': int(r.get('n_intervals', 0)),
                'n_bins': int(np.sum(np.asarray(r['count']) >= min_bin)),
            }
            for cls, r in result.items()
        }
    return result


def _finalize_ensembles(
    ensembles: dict[Hashable, dict],
    gas: str,
    config: SpectralAssessmentConfig,
) -> dict[Hashable, dict]:
    """Compute ensemble mean or median from accumulated data."""
    use_median = config.ensemble_method == 'median'
    result: dict[Hashable, dict] = {}
    for cls, ens in ensembles.items():
        count = ens['count']
        # Gate on the number of contributing intervals (EddyPro's intent;
        # normalize_mean_spectra_cospectra.f90), not the per-bin FFT-line
        # counts. Fall back to max-over-bins for older accumulators.
        n_int = ens.get('n_intervals', int(np.max(count)) if len(count) else 0)
        if n_int < config.min_samples_per_class:
            logger.info("Class %s for %s: %d intervals < %d minimum; skipping.",
                        cls, gas, n_int, config.min_samples_per_class)
            continue

        if use_median and 'gas_all' in ens and len(ens['gas_all']) > 0:
            gas_stack = np.array(ens['gas_all'])
            ref_stack = np.array(ens['ref_all'])
            with np.errstate(invalid='ignore'):
                gas_agg = np.nanmedian(gas_stack, axis=0)
                ref_agg = np.nanmedian(ref_stack, axis=0)
        else:
            with np.errstate(divide='ignore', invalid='ignore'):
                gas_agg = np.where(count > 0, ens['gas_sum'] / count, np.nan)
                ref_agg = np.where(count > 0, ens['ref_sum'] / count, np.nan)

        # Per-bin sample floor: a bin backed by only a few slots sits at the
        # frequency extremes where the cut-off is decided. Drop under-populated
        # bins to NaN so they leave the TF fit, the HF-noise fit and any bin
        # integration together (0 disables). Per-class floor already applied.
        min_bin = int(getattr(config, 'min_samples_per_bin', 0) or 0)
        if min_bin > 0:
            sparse = np.asarray(count) < min_bin
            gas_agg = np.where(sparse, np.nan, gas_agg)
            ref_agg = np.where(sparse, np.nan, ref_agg)

        result[cls] = {
            'f_bins': ens['f_bins'],
            'bin_counts': ens.get('bin_counts'),
            'gas_spec': gas_agg,
            'ref_spec': ref_agg,
            'count': count,
            'n_intervals': n_int,
        }
    return result


# ──────────────────────────────────────────────────────────────────────
# 1b. Rolling-window ensemble accumulation (Phase B)
# ──────────────────────────────────────────────────────────────────────

def _effective_window_start(
    center: pd.Timestamp,
    window_days: int,
    segment_boundaries: list,
) -> pd.Timestamp:
    """Compute the effective start of a backward-looking window.

    The window never looks back past a segment boundary.
    """
    earliest = center - pd.Timedelta(days=window_days)
    for b in segment_boundaries:
        b_ts = pd.Timestamp(b)
        if b_ts <= center and b_ts > earliest:
            earliest = b_ts
    return earliest


def accumulate_ensembles_rolling(
    spectra_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    gas: str,
    config: SpectralAssessmentConfig,
    column_map: dict[str, str],
    sorbing: bool = False,
) -> dict[str, dict]:
    """Accumulate ensemble spectra using a backward-looking rolling window.

    For each assessment period (spaced config.step_days apart):
    1. Window = [max(center - window_days, latest_segment_boundary), center)
    2. Select qualifying intervals within the window
    3. For H2O: sub-classify by RH within the window, with bin merging
    4. For others: one ensemble per window

    Returns dict mapping period_center_str -> {
        'f_bins': ..., 'gas_spec': ..., 'ref_spec': ..., 'count': ...,
        # H2O only:
        'rh_ensembles': {rh_class: {'gas_spec': ..., 'ref_spec': ..., 'count': ...}}
    }
    """
    # Determine assessment period centers
    all_ts = pd.to_datetime(summary_df['timestamp']).sort_values()
    if all_ts.empty:
        return {}
    ts_min, ts_max = all_ts.iloc[0], all_ts.iloc[-1]
    step = pd.Timedelta(days=config.step_days)
    seg_bounds = [pd.Timestamp(b) for b in config.segment_boundaries]

    period_centers = []
    center = ts_min + pd.Timedelta(days=config.window_days)
    # Start the first period after at least one window_days of data
    if center > ts_max:
        center = ts_max
    while center <= ts_max:
        period_centers.append(center)
        center += step
    # Ensure the last period is close to ts_max
    if period_centers and (ts_max - period_centers[-1]) > step / 2:
        period_centers.append(ts_max)

    if not period_centers:
        period_centers = [ts_max]

    # Prepare merged data (same as accumulate_ensembles)
    cov_w_Ts_col = column_map.get('cov_w_Ts')
    cov_w_gas_col = column_map.get(f'cov_w_{gas}')
    ustar_col = 'friction_velocity'
    hf5_w_col = column_map.get('qc_hf5_W')
    hf5_Ts_col = column_map.get('qc_hf5_Ts')
    hf5_gas_col = column_map.get(f'qc_hf5_{gas}')

    use_csa = config.tf_source == 'csa'
    if use_csa:
        gas_spec_col = column_map.get(f'Co_w_{gas}')
        ref_spec_col = column_map.get('Co_w_Ts')
    else:
        gas_spec_col = column_map.get(f'S_{gas}')
        ref_spec_col = column_map.get('S_Ts')

    if not all([cov_w_Ts_col, cov_w_gas_col, gas_spec_col, ref_spec_col]):
        return {}

    merged = pd.merge(
        summary_df, spectra_df,
        on='timestamp', how='inner', suffixes=('_sum', '_spec'),
    )
    merged['_ts'] = pd.to_datetime(merged['timestamp'])

    # The gas bounds in the column's own unit, one density for every window.
    cov_threshold, cov_upper = gas_cov_bounds(gas, config, cov_w_gas_col,
                                              dry_air_density(summary_df))

    # CSA: the dominant flux direction among the whole record's candidates
    # (one sign for every window, as the static classes have)
    gas_flux_sign = None
    ts_flux_sign = None
    if use_csa:
        gas_flux_sign = _dominant_flux_sign(summary_df, cov_w_gas_col, cov_threshold,
                                            cov_w_Ts_col, config.min_cov_w_Ts)
        ts_flux_sign = CSA_REF_SIGN

    results: dict[str, dict] = {}

    for center in period_centers:
        win_start = _effective_window_start(center, config.window_days, seg_bounds)
        window = merged[(merged['_ts'] >= win_start) & (merged['_ts'] <= center)]

        # Sorbing species: sub-classify by RH within the window
        if sorbing:
            rh_ensembles = _accumulate_window_rh(
                window, gas, config, column_map,
                cov_w_Ts_col, cov_w_gas_col, ustar_col,
                hf5_w_col, hf5_Ts_col, hf5_gas_col,
                gas_spec_col, ref_spec_col, cov_threshold, use_csa,
                gas_flux_sign, ts_flux_sign, cov_upper=cov_upper,
            )
            if rh_ensembles:
                period_key = str(center.date())
                results[period_key] = {'rh_ensembles': rh_ensembles}
        else:
            ens = _accumulate_window_single(
                window, gas, config, column_map,
                cov_w_Ts_col, cov_w_gas_col, ustar_col,
                hf5_w_col, hf5_Ts_col, hf5_gas_col,
                gas_spec_col, ref_spec_col, cov_threshold, use_csa,
                gas_flux_sign, ts_flux_sign, cov_upper=cov_upper,
            )
            if ens is not None:
                period_key = str(center.date())
                results[period_key] = ens

    return results


def _accumulate_window_single(
    window_df, gas, config, column_map,
    cov_w_Ts_col, cov_w_gas_col, ustar_col,
    hf5_w_col, hf5_Ts_col, hf5_gas_col,
    gas_spec_col, ref_spec_col, cov_threshold, use_csa,
    gas_flux_sign=None, ts_flux_sign=None, *, cov_upper=None,
):
    """Accumulate a single ensemble from a time window (non-sorbing).
    ``cov_threshold`` and ``cov_upper`` are ``gas_cov_bounds``'."""
    acc = None
    for _, row in window_df.iterrows():
        cov_w_Ts = row.get(cov_w_Ts_col)
        cov_w_gas = row.get(cov_w_gas_col)
        ustar = row.get(ustar_col)

        if _selection_reason(cov_w_Ts, cov_w_gas, ustar,
                             row, hf5_w_col, hf5_Ts_col, hf5_gas_col,
                             config, cov_threshold, gas=gas,
                             cov_upper=cov_upper) is not None:
            continue

        # CSA: filter by dominant flux direction
        if use_csa and gas_flux_sign is not None:
            if (not np.isfinite(cov_w_gas) or not np.isfinite(cov_w_Ts) or
                    np.sign(cov_w_gas) != gas_flux_sign or
                    np.sign(cov_w_Ts) != ts_flux_sign):
                continue

        gas_spec = _to_array(row.get(gas_spec_col))
        ref_spec = _to_array(row.get(ref_spec_col))
        f_bins = _to_array(row.get('freq_bins'))
        bc = _to_array(row.get('bin_counts'))
        if gas_spec is None or ref_spec is None or f_bins is None:
            continue
        n_bins = len(f_bins)
        if len(gas_spec) != n_bins or len(ref_spec) != n_bins:
            continue

        if use_csa:
            if abs(cov_w_gas) < 1e-12 or abs(cov_w_Ts) < 1e-12:
                continue
            gas_spec = gas_spec / cov_w_gas
            ref_spec = ref_spec / cov_w_Ts
        else:
            gas_var = _spectral_variance(f_bins, gas_spec)
            ref_var = _spectral_variance(f_bins, ref_spec)
            if gas_var <= 0 or ref_var <= 0:
                continue
            gas_spec = gas_spec / gas_var
            ref_spec = ref_spec / ref_var

        if acc is None:
            acc = {
                'f_bins': f_bins,
                'bin_counts': bc,
                'gas_sum': np.zeros(n_bins),
                'ref_sum': np.zeros(n_bins),
                'count': np.zeros(n_bins, dtype=int),
            }
        valid = np.isfinite(gas_spec) & np.isfinite(ref_spec)
        acc['gas_sum'][valid] += gas_spec[valid]
        acc['ref_sum'][valid] += ref_spec[valid]
        acc['count'][valid] += 1

    if acc is None or np.max(acc['count']) < config.min_samples_per_class:
        return None

    count = acc['count']
    with np.errstate(divide='ignore', invalid='ignore'):
        gas_mean = np.where(count > 0, acc['gas_sum'] / count, np.nan)
        ref_mean = np.where(count > 0, acc['ref_sum'] / count, np.nan)
    return {'f_bins': acc['f_bins'], 'bin_counts': acc.get('bin_counts'),
            'gas_spec': gas_mean, 'ref_spec': ref_mean, 'count': count}


def _accumulate_window_rh(
    window_df, gas, config, column_map,
    cov_w_Ts_col, cov_w_gas_col, ustar_col,
    hf5_w_col, hf5_Ts_col, hf5_gas_col,
    gas_spec_col, ref_spec_col, cov_threshold, use_csa,
    gas_flux_sign=None, ts_flux_sign=None, *, cov_upper=None,
):
    """Accumulate RH-classified ensembles within a time window (H2O).
    ``cov_threshold`` and ``cov_upper`` are ``gas_cov_bounds``'.

    Returns {rh_class: {'f_bins', 'gas_spec', 'ref_spec', 'count'}} or
    a single {'all': ...} if RH bins have insufficient samples.
    """
    bins = config.rh_bins
    accumulators: dict[int, dict] = {}

    for _, row in window_df.iterrows():
        cov_w_Ts = row.get(cov_w_Ts_col)
        cov_w_gas = row.get(cov_w_gas_col)
        ustar = row.get(ustar_col)

        if _selection_reason(cov_w_Ts, cov_w_gas, ustar,
                             row, hf5_w_col, hf5_Ts_col, hf5_gas_col,
                             config, cov_threshold, gas=gas,
                             cov_upper=cov_upper) is not None:
            continue

        # CSA: filter by dominant flux direction
        if use_csa and gas_flux_sign is not None:
            if (not np.isfinite(cov_w_gas) or not np.isfinite(cov_w_Ts) or
                    np.sign(cov_w_gas) != gas_flux_sign or
                    np.sign(cov_w_Ts) != ts_flux_sign):
                continue

        rh = row.get('rh', np.nan)
        cls = _classify_interval(pd.Timestamp(row['timestamp']), rh, True, config)
        if cls is None:
            continue

        gas_spec = _to_array(row.get(gas_spec_col))
        ref_spec = _to_array(row.get(ref_spec_col))
        f_bins = _to_array(row.get('freq_bins'))
        bc = _to_array(row.get('bin_counts'))
        if gas_spec is None or ref_spec is None or f_bins is None:
            continue
        n_bins = len(f_bins)
        if len(gas_spec) != n_bins or len(ref_spec) != n_bins:
            continue

        if use_csa:
            if abs(cov_w_gas) < 1e-12 or abs(cov_w_Ts) < 1e-12:
                continue
            gas_spec = gas_spec / cov_w_gas
            ref_spec = ref_spec / cov_w_Ts
        else:
            gas_var = _spectral_variance(f_bins, gas_spec)
            ref_var = _spectral_variance(f_bins, ref_spec)
            if gas_var <= 0 or ref_var <= 0:
                continue
            gas_spec = gas_spec / gas_var
            ref_spec = ref_spec / ref_var

        if cls not in accumulators:
            accumulators[cls] = {
                'f_bins': f_bins,
                'bin_counts': bc,
                'gas_sum': np.zeros(n_bins),
                'ref_sum': np.zeros(n_bins),
                'count': np.zeros(n_bins, dtype=int),
            }
        acc = accumulators[cls]
        valid = np.isfinite(gas_spec) & np.isfinite(ref_spec)
        acc['gas_sum'][valid] += gas_spec[valid]
        acc['ref_sum'][valid] += ref_spec[valid]
        acc['count'][valid] += 1

    if not accumulators:
        return None

    # Merge bins with insufficient samples into nearest neighbor
    _merge_sparse_rh_bins(accumulators, config.min_samples_per_class)

    # Check if any bin survived; if not, pool all into single class
    valid_bins = {k: v for k, v in accumulators.items()
                  if np.max(v['count']) >= config.min_samples_per_class}

    if not valid_bins:
        # Fallback: pool everything
        logger.debug("H2O rolling window: insufficient per-RH-bin samples; "
                     "pooling all into single class.")
        pooled = None
        for acc in accumulators.values():
            if pooled is None:
                pooled = {k: v.copy() for k, v in acc.items()}
            else:
                pooled['gas_sum'] += acc['gas_sum']
                pooled['ref_sum'] += acc['ref_sum']
                pooled['count'] += acc['count']
        if pooled is not None and np.max(pooled['count']) >= config.min_samples_per_class:
            count = pooled['count']
            with np.errstate(divide='ignore', invalid='ignore'):
                return {'all': {
                    'f_bins': pooled['f_bins'],
                    'bin_counts': pooled.get('bin_counts'),
                    'gas_spec': np.where(count > 0, pooled['gas_sum'] / count, np.nan),
                    'ref_spec': np.where(count > 0, pooled['ref_sum'] / count, np.nan),
                    'count': count,
                }}
        return None

    # Finalize valid bins
    result = {}
    for cls, acc in valid_bins.items():
        count = acc['count']
        with np.errstate(divide='ignore', invalid='ignore'):
            result[cls] = {
                'f_bins': acc['f_bins'],
                'bin_counts': acc.get('bin_counts'),
                'gas_spec': np.where(count > 0, acc['gas_sum'] / count, np.nan),
                'ref_spec': np.where(count > 0, acc['ref_sum'] / count, np.nan),
                'count': count,
            }
    return result


def _n_intervals(acc: dict) -> int:
    """Contributing-interval count of an accumulator (explicit counter, with a
    max-over-bins fallback for accumulators built before the counter existed)."""
    if 'n_intervals' in acc:
        return int(acc['n_intervals'])
    c = acc.get('count')
    return int(np.max(c)) if c is not None and len(c) else 0


def _pool_accumulator(target: dict, src: dict) -> None:
    """Pool ``src``'s accumulated ensemble into ``target`` in place.

    Everything the class's ensemble is made from is pooled: the sums and
    counts a mean takes and, with ``ensemble_method = median``, the
    half-hours' own spectra (``gas_all`` / ``ref_all``), so a pooled class's
    median is the median over every half-hour it counts (fluxit-136)."""
    target['gas_sum'] += src['gas_sum']
    target['ref_sum'] += src['ref_sum']
    target['count'] += src['count']
    if 'n_intervals' in target or 'n_intervals' in src:
        target['n_intervals'] = _n_intervals(target) + _n_intervals(src)
    for key in ('gas_all', 'ref_all'):
        if key in target and key in src:
            target[key].extend(src[key])


def _merge_sparse_rh_bins(
    accumulators: dict[int, dict],
    min_samples: int,
) -> None:
    """Pool RH bins with too few contributing intervals into a neighbour, in
    place, until every surviving bin meets ``min_samples`` or only one remains.

    Repairs three defects in the original single-pass version: it now (a)
    prefers a neighbour that is itself sufficient (falling back to the nearest),
    (b) never references an already-merged key, and (c) re-evaluates after each
    merge so a still-sparse target is merged again."""
    while True:
        live = sorted(accumulators.keys())
        if len(live) <= 1:
            return
        sparse = next((c for c in live if _n_intervals(accumulators[c]) < min_samples),
                      None)
        if sparse is None:
            return
        others = [c for c in live if c != sparse]
        # Prefer a sufficient neighbour; tie-break on distance. Otherwise the
        # nearest neighbour (so two sparse bins can still coalesce).
        sufficient = [c for c in others
                      if _n_intervals(accumulators[c]) >= min_samples]
        pool = sufficient if sufficient else others
        target = min(pool, key=lambda c: (abs(c - sparse), c))
        _pool_accumulator(accumulators[target], accumulators[sparse])
        accumulators.pop(sparse)


def _merge_top_rh_class(
    accumulators: dict[int, dict],
    n_min_top: int,
    gas: str,
) -> dict[int, int]:
    """Endpoint guard (log_lnis): while the highest-RH class holds fewer than
    ``n_min_top`` contributing intervals and at least two classes remain, pool
    it into the class immediately below. Re-deriving fc from the pooled ensemble
    (done by the subsequent per-class fit) is the correct operation.

    Returns {class pooled: the class that holds its half-hours at the end},
    empty when nothing was pooled. Each merge pools the current top, which
    holds every class pooled before it, so all of them end in the last class
    merged into: RH90 into RH80, then RH80 into RH70, gives {90: 70, 80: 70}."""
    tops: list[int] = []
    below = None
    while len(accumulators) >= 2:
        top = max(accumulators)
        n_top = _n_intervals(accumulators[top])
        if n_top >= n_min_top:
            break
        below = max(c for c in accumulators if c < top)
        logger.warning("fc(RH) endpoint guard: RH%s has %d intervals < %d; "
                       "merging into RH%s (%s).", top, n_top, n_min_top, below, gas)
        _pool_accumulator(accumulators[below], accumulators[top])
        accumulators.pop(top)
        tops.append(top)
    return dict.fromkeys(tops, below)


#: The quality gate's choices: the worst Vitale et al. (2020) error class a
#: half-hour may carry and still enter the ensembles (0 no error, 1 moderate);
#: None is off.
QUALITY_GATES = {'off': None, 'no_error': 0, 'no_or_moderate_error': 1}


def _vitale_class(stat, moderate: float, severe: float) -> int:
    """Vitale et al. (2020) error class of one QC statistic: 0 no error, 1
    moderate (above ``moderate``), 2 severe (above ``severe``), as
    ``clean_fluxes`` flags it. A statistic that is not a finite number (the
    test could not be assessed) counts as severe: the gate keeps only
    half-hours shown to be clean enough."""
    if not _finite(stat):
        return 2
    if stat > severe:
        return 2
    if stat > moderate:
        return 1
    return 0


def _quality_gate_class(row, gas: str) -> int | None:
    """The worst Vitale et al. (2020) error class of the half-hour in ``row``
    for ``gas``: stationarity (Mahrt 1998) on H and on the gas's own flux,
    developed turbulence (ITC, Foken & Wichura 1996) on w. A statistic the
    reduction does not carry at all is not tested; None when it carries none
    of the three."""
    tests = (
        (row.get('qc_m98_H'), M98_MODERATE, M98_SEVERE),
        (row.get(f'qc_m98_{flux_symbol_for(gas)}'), M98_MODERATE, M98_SEVERE),
        (row.get('qc_itc_w'), ITC_MODERATE_PCT, ITC_SEVERE_PCT),
    )
    classes = [_vitale_class(stat, mod, sev) for stat, mod, sev in tests if stat is not None]
    return max(classes) if classes else None


def _quality_gate_passes(row, gas: str, config: SpectralAssessmentConfig) -> bool:
    """True if the interval passes the quality gate ``config.quality_gate``
    (always, when it is 'off')."""
    worst_kept = quality_gate_limit(config.quality_gate)
    if worst_kept is None:
        return True
    found = _quality_gate_class(row, gas)
    if found is None:
        return True   # the reduction persists none of the tests: nothing to gate on
    return found <= worst_kept


def quality_gate_limit(choice) -> int | None:
    """The worst error class the quality gate ``choice`` keeps (None: off).
    Refuses a choice that is not one of ``QUALITY_GATES``."""
    key = str(choice).strip().lower()
    if key not in QUALITY_GATES:
        raise ValueError(f"quality_gate = {choice!r} is not a choice; the choices are "
                         f"{', '.join(QUALITY_GATES)}.")
    return QUALITY_GATES[key]


def _finite(x) -> bool:
    """True iff ``x`` is a real, finite number. None / missing / non-numeric
    (e.g. an absent DataFrame column read via ``row.get``) → False, never a
    ``ufunc 'isfinite' not supported`` TypeError."""
    if x is None:
        return False
    try:
        return bool(np.isfinite(x))
    except (TypeError, ValueError):
        return False


def _gas_cov_upper(gas: str, config: SpectralAssessmentConfig):
    """Return the |w'c'| upper bound for a gas, kinematic (mol mol-1 m s-1) as
    configured, or None (no upper bound); ``gas_cov_bounds`` puts it in its
    column's unit."""
    ov = getattr(config, 'max_cov_w_gas_overrides', None) or {}
    return ov.get(gas, config.max_cov_w_gas)


def _selection_reason(
    cov_w_Ts, cov_w_gas, ustar,
    row, hf5_w_col, hf5_Ts_col, hf5_gas_col,
    config: SpectralAssessmentConfig,
    cov_threshold: float,
    *,
    gas: str = "",
    cov_upper: float | None = None,
) -> str | None:
    """Name the scalar test that rejects this interval for ensemble inclusion,
    or ``None`` if it passes them all.

    Reasons: ``low_H`` / ``high_H`` (sensible-heat covariance), ``low_flux`` /
    ``high_flux`` (gas covariance), ``low_ustar`` / ``high_ustar``, ``hf5``,
    ``stationarity``. The SNR spectral gate is applied separately (it needs the
    spectra) and reports ``snr``. The gas covariance's bounds,
    ``cov_threshold`` and ``cov_upper`` (None: no upper bound), are in its
    column's unit (``gas_cov_bounds``).

    A missing/None value counts as a rejection (never a crash) — ``_finite``
    guards every value so an absent column can't surface as a TypeError.

    A half-hour the rotation to the pipeline's lag left out
    (``relag_to_pipeline``) is rejected first, by its ``relag_*`` reason,
    whatever ``skip_qc`` says: its cospectrum is not the pipeline's.
    """
    left_out = row.get(RELAG_LEFT_OUT + gas) if gas else None
    if isinstance(left_out, str) and left_out:
        return left_out
    if config.skip_qc:
        # Diagnostic mode: include every interval with finite cov / ustar (so
        # downstream doesn't divide by NaN) but skip threshold rejection.
        if _finite(cov_w_Ts) and _finite(cov_w_gas) and _finite(ustar):
            return None
        return "nonfinite"

    eddypro = str(getattr(config, 'selection', 'optimal')).lower() == 'eddypro'

    if not _finite(cov_w_Ts) or abs(cov_w_Ts) < config.min_cov_w_Ts:
        return "low_H"
    if config.max_cov_w_Ts is not None and abs(cov_w_Ts) > config.max_cov_w_Ts:
        return "high_H"
    if not _finite(cov_w_gas) or abs(cov_w_gas) < cov_threshold:
        return "low_flux"
    if cov_upper is not None and abs(cov_w_gas) > cov_upper:
        return "high_flux"
    if not _finite(ustar) or ustar < config.min_ustar:
        return "low_ustar"
    if config.max_ustar is not None and ustar > config.max_ustar:
        return "high_ustar"

    # HF5 (fluxit-only; EddyPro has no equivalent, so it is disabled in
    # 'eddypro' selection to avoid being unconditionally stricter).
    if not eddypro:
        for hf5_col in (hf5_w_col, hf5_Ts_col, hf5_gas_col):
            if hf5_col is not None:
                hf5 = row.get(hf5_col)
                if _finite(hf5) and hf5 > config.max_hf5_pct:
                    return "hf5"

    # Vitale et al. (2020) stationarity / developed turbulence (off unless
    # quality_gate says otherwise).
    if not _quality_gate_passes(row, gas, config):
        return "stationarity"

    return None


def _spectral_variance(f: np.ndarray, fS: np.ndarray) -> float:
    """Integrate variance-preserving spectrum: ∫ f·S(f) d(ln f)."""
    valid = np.isfinite(fS) & np.isfinite(f) & (f > 0)
    if valid.sum() < 3:
        return 0.0
    f_v, fS_v = f[valid], fS[valid]
    d_ln_f = np.diff(np.log(f_v))
    mid = 0.5 * (fS_v[:-1] + fS_v[1:])
    return float(np.sum(mid * d_ln_f))


def _to_array(val) -> np.ndarray | None:
    """Convert a list or array-like value to a numpy array, or None."""
    if val is None:
        return None
    if isinstance(val, np.ndarray):
        return val.astype(float)
    if isinstance(val, (list, tuple)):
        return np.array(val, dtype=float)
    return None


# ──────────────────────────────────────────────────────────────────────
# 2. TF fitting
# ──────────────────────────────────────────────────────────────────────

def _denoise_spectrum(
    f_bins: np.ndarray,
    gas_spec: np.ndarray,
    hfn_fmin: float,
    bin_counts: np.ndarray | None = None,
) -> tuple[np.ndarray, float | None]:
    """Subtract EddyPro-style high-frequency instrument noise from the gas
    spectrum.

    Reproduces EddyPro's ``SubtractHighFreqNoise``
    (``subtract_high_freq_noise.f90``): plain least-squares of a straight line
    ``noise = m*f + q`` (with a free intercept — EddyPro does NOT force it
    through the origin) over ``f >= hfn_fmin`` up to the top of the spectrum,
    subtracted from every bin and left unclipped. Two things fluxit previously
    got wrong are corrected here:

    * **Space.** EddyPro fits in *S/var* space — its internal ``%of``, which
      ``output_spectral_assessment_results.f90`` multiplies by ``f`` only for
      the *published* column. fluxit stores ``gas_spec`` already as ``f·S/var``
      (see the ensemble builder), so we convert ``of = gas_spec / f`` before
      fitting and map the fitted line back as ``f·(m*f + q)`` before
      subtracting.
    * **Weighting.** EddyPro fits the full-resolution (unbinned) spectrum, so
      each contributes equally in *f*; fluxit's 50 log-spaced bins otherwise
      over-weight the sparse high-frequency decades (~11 bins vs thousands of
      raw frequencies above 1 Hz). Passing ``bin_counts`` (raw FFT frequencies
      per bin) as weights recovers EddyPro's leverage on the slope.

    The regression range already matched EP and is unchanged. Like EddyPro the
    subtracted noise is NOT clipped to zero — the denoised spectrum may go
    slightly negative above ~2 Hz (rarely inside the IIR fit band).

    Returns ``(denoised_spectrum, noise_slope_m)`` where ``noise_slope_m`` is
    the fitted slope in S/var space, or None when denoising couldn't run (too
    few HF bins or a degenerate fit) so the caller can record it honestly.
    """
    gas_out = gas_spec.copy()
    hf_mask = np.isfinite(gas_spec) & (f_bins >= hfn_fmin) & (f_bins > 0)
    if hf_mask.sum() < 3:
        return gas_out, None

    f = f_bins[hf_mask]
    of = gas_spec[hf_mask] / f                      # EddyPro's S/var space
    if bin_counts is not None:
        w = np.asarray(bin_counts, dtype=float)[hf_mask]
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    else:
        w = np.ones_like(f)

    W = w.sum()
    if W <= 0:
        return gas_out, None
    af = (w * f).sum() / W
    ay = (w * of).sum() / W
    denom = (w * f * f).sum() - W * af * af
    if not np.isfinite(denom) or abs(denom) < 1e-30:
        return gas_out, None                        # degenerate (all f equal)
    m = ((w * f * of).sum() - W * af * ay) / denom
    q = ay - m * af

    # Map the S-space noise line back to f·S space and subtract from all bins.
    valid = np.isfinite(gas_out) & (f_bins > 0)
    gas_out[valid] = gas_out[valid] - f_bins[valid] * (m * f_bins[valid] + q)
    return gas_out, float(m)


def _detect_rolloff_knee(
    f: np.ndarray,
    ratio: np.ndarray,
    f_range: tuple[float, float],
    smooth_bins: int = 5,
    min_drop_pct: float = 30.0,
    edge_decades: float = 0.5,
) -> float | None:
    """Find the rolloff-to-noise knee in the ratio curve.

    Returns the f-value of the knee (a.k.a. effective fmax for the IIR
    fit), or None when no reliable knee is found.

    The knee is defined as the global minimum of a moving-median-smoothed
    ratio inside the configured fit band, subject to validity checks:

    - The minimum must lie at least ``edge_decades`` log-decades inside
      both ends of the fit band (otherwise either no rolloff or no
      noise plateau is visible).
    - The minimum must be at least ``min_drop_pct`` % below the smoothed
      ratio at the start of the fit band (otherwise the data is still on
      its low-f plateau; no real rolloff to fit).

    When the validity checks fail, returns None and the caller should
    fall back to the configured fmax.
    """
    f_lo, f_hi = f_range
    in_band = (f >= f_lo) & (f <= f_hi) & np.isfinite(ratio) & (ratio > 0)
    if int(in_band.sum()) < smooth_bins * 2:
        return None
    fb = f[in_band]
    rb = ratio[in_band]

    # Moving median in log-f order (bins are typically already log-spaced)
    order = np.argsort(fb)
    fbs = fb[order]; rbs = rb[order]
    half = max(1, smooth_bins // 2)
    smooth = np.array([
        float(np.median(rbs[max(0, i - half): min(len(rbs), i + half + 1)]))
        for i in range(len(rbs))
    ])

    i_min = int(np.argmin(smooth))
    f_knee = float(fbs[i_min])
    if smooth[i_min] <= 0:
        return None

    # Validity 1: knee must be ≥ edge_decades inside both ends of the band
    if (np.log10(f_knee) - np.log10(f_lo)) < edge_decades:
        return None
    if (np.log10(f_hi) - np.log10(f_knee)) < edge_decades:
        return None

    # Validity 2: smoothed ratio must drop by min_drop_pct% from band start to knee
    drop = (smooth[0] - smooth[i_min]) / smooth[0] * 100.0
    if drop < min_drop_pct:
        return None

    return f_knee


def fit_iir_tf(
    f_bins: np.ndarray,
    gas_spec: np.ndarray,
    ref_spec: np.ndarray,
    f_range: tuple[float, float],
    noise_method: str = 'psa_a21',
    fitting_method: str = 'h',
    hfn_fmin: float = 1.0,
    bin_counts: np.ndarray | None = None,
    adaptive_fmax: bool = False,
    tau_seed: float | None = None,
) -> tuple[TFParams | None, float | None]:
    """Fit IIR transfer function to the spectral ratio.

    When fitting_method='h' (Phase A):
        f·S_gas = Fn · f·S_ref · 1/(1+(f/fc)²) [+ f·b]
        Params: Fn, fc [, b]

    When fitting_method='h_hp' (Phase B, Peltola Method 4):
        f·Co_gas = Fn · f·Co_ref · H(f)·H_p(f)
        Params: Fn, tau, t_lpf   (fc derived: fc = 1/(2π·tau))
        A cospectrum carries no white-noise floor, so ``noise_method`` does
        not apply: no f·b term and no linear denoising. ``tau_seed`` (the
        class's power-spectral τ) seeds and arbitrates the fit
        (``_fit_iir_h_hp``).

    Parameters
    ----------
    f_bins : frequency bin centers [Hz]
    gas_spec : ensemble mean spectrum (f·S or normalized f·Co)
    ref_spec : reference spectrum (f·S_Ts or normalized f·Co_wTs)
    f_range : (f_low, f_high) Hz — only fit within this range
    noise_method : 'none', 'psa_a21' (3-param), or 'linear' (denoise+2-param)
    fitting_method : 'h' (Phase A) or 'h_hp' (Peltola Method 4)
    hfn_fmin : minimum frequency [Hz] for HF noise estimation (linear method)
    bin_counts : number of raw FFT frequencies per bin (for EP-style unbinning)
    adaptive_fmax : if True, truncate the fit band at the rolloff knee
        per class and force a 2-param IIR fit (no noise term needed
        because the noise plateau is excluded). When the knee can't be
        reliably detected, falls back to the configured fmax + the
        configured noise_method.

    Returns
    -------
    Tuple ``(TFParams | None, fmax_eff | None)`` where fmax_eff is the
    effective upper fit frequency actually used (None when no
    truncation was applied).
    """
    # Denoise the FULL gas spectrum before applying the fit-range mask, using
    # all bins from hfn_fmin to the top for the noise regression (the range
    # matches EddyPro's SubtractHighFreqNoise, and includes bins above the fit
    # range's upper limit). The fit itself is done in EddyPro's S/var space and
    # weighted by bin_counts to approximate EddyPro's unbinned, full-resolution
    # regression — see _denoise_spectrum.
    noise_slope: float | None = None
    if noise_method == 'linear' and hfn_fmin > 0 and fitting_method != 'h_hp':
        gas_spec, noise_slope = _denoise_spectrum(
            f_bins, gas_spec, hfn_fmin, bin_counts)
        if noise_slope is None:
            # The subtraction silently no-op'd (too few bins >= hfn_fmin, or the
            # noise fit failed). Don't let 'linear' degrade to a plain fit
            # unnoticed — this is the class of bug that hid behind a 'none' label.
            logger.warning(
                "hf_noise_method='linear' requested but HF-noise subtraction "
                "could not run (hfn_fmin=%.3g Hz leaves too few bins, or the fit "
                "failed). Proceeding WITHOUT noise subtraction for this fit.",
                hfn_fmin)

    # Adaptive fmax: detect the rolloff knee per class and truncate the
    # fit band there. When a knee is found inside the configured band,
    # the fit switches to a pure 2-param IIR (noise term redundant
    # because the noise plateau is excluded). When no knee is found,
    # falls back to the configured fmax + the configured noise_method
    # — preserving the noise term for bins (e.g. CO2 with little
    # attenuation) where it's necessary to constrain fc.
    fmax_eff: float | None = None
    effective_noise_method = noise_method
    if adaptive_fmax:
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio_full = np.where(ref_spec > 0, gas_spec / ref_spec, np.nan)
        knee = _detect_rolloff_knee(f_bins, ratio_full, f_range)
        if knee is not None:
            fmax_eff = knee
            f_range = (f_range[0], knee)
            effective_noise_method = 'none'

    # Select fitting range
    mask = (f_bins >= f_range[0]) & (f_bins <= f_range[1])
    mask &= np.isfinite(gas_spec) & np.isfinite(ref_spec)
    # For PSA (autospectra), require positive ref for weighting.
    # For CSA (cospectra), ref can have mixed sign — use abs for weighting.
    if fitting_method == 'h':
        mask &= ref_spec > 0
    else:
        mask &= np.abs(ref_spec) > 0

    if mask.sum() < 5:
        logger.warning("Too few bins (%d) in fit range [%.4f, %.1f] Hz.",
                       mask.sum(), f_range[0], f_range[1])
        return None, fmax_eff

    f_fit = f_bins[mask]
    gas_fit = gas_spec[mask]
    ref_fit = ref_spec[mask]
    bc_fit = bin_counts[mask] if bin_counts is not None else None

    if fitting_method == 'h_hp':
        tp = _fit_iir_h_hp(f_fit, gas_fit, ref_fit, bc_fit, tau_seed=tau_seed)
    elif effective_noise_method in ('none', 'off', 'linear'):
        # After denoising, use 2-param fit (linear method already denoised above).
        tp = _fit_iir_no_noise(f_fit, gas_fit, ref_fit, bc_fit)
    elif effective_noise_method == 'psa_a21':
        tp = _fit_iir_psa_a21(f_fit, gas_fit, ref_fit, bc_fit)
    else:
        logger.warning("Unknown noise method '%s'; using psa_a21.",
                       effective_noise_method)
        tp = _fit_iir_psa_a21(f_fit, gas_fit, ref_fit, bc_fit)

    if tp is not None:
        # Record the linear method honestly: the denoise DID run (slope not
        # None), so label it 'linear' and carry the subtracted noise slope as
        # `b` — rather than the misleading 'none'/b=None the 2-param fit returns.
        if noise_method == 'linear' and noise_slope is not None:
            tp.noise_method = 'linear'
            tp.b = noise_slope
        # A cut-off frequency pinned to the fit bounds means the fit never
        # constrained fc (e.g. an in-band instrument artefact or a noise
        # plateau). Surface it instead of silently accepting fc≈100 Hz.
        _FC_LO, _FC_HI = 0.001, 100.0
        if tp.fc is not None and (tp.fc <= _FC_LO * 1.001 or tp.fc >= _FC_HI * 0.999):
            logger.warning(
                "IIR fit (%s) railed the cut-off frequency to its bound "
                "(fc=%.4g Hz) — the fit did not constrain fc. Check for an "
                "in-band instrument artefact or a noise plateau inside the fit "
                "band; the resulting cut-off is unreliable.", noise_method, tp.fc)

    if tp is not None and fmax_eff is not None:
        tp.fmax_eff = fmax_eff
    return tp, fmax_eff


def _unbin(
    f: np.ndarray,
    gas: np.ndarray,
    ref: np.ndarray,
    bin_counts: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replicate each bin's values by its FFT-line count.

    Matches EddyPro's ``UnbinSpectra`` — each binned value is repeated
    ``bin_counts[i]`` times so that high-frequency bins (with more FFT
    lines) contribute proportionally more to an unweighted least-squares
    fit.  When *bin_counts* is ``None``, returns the input arrays unchanged.
    """
    if bin_counts is None:
        return f, gas, ref
    counts = bin_counts.astype(int)
    # Skip bins with zero count
    keep = counts > 0
    return (
        np.repeat(f[keep], counts[keep]),
        np.repeat(gas[keep], counts[keep]),
        np.repeat(ref[keep], counts[keep]),
    )


def _fit_iir_no_noise(
    f: np.ndarray,
    gas: np.ndarray,
    ref: np.ndarray,
    bin_counts: np.ndarray | None,
) -> TFParams | None:
    """Pure 2-parameter IIR fit: f*S_gas = Fn * f*S_Ts * H^2(f).

    No noise modelling or subtraction. Matches EddyPro when sa_hfn_*_fmin=0.

    Weighting follows EP's UnbinSpectra approach: each bin's data point is
    replicated ``bin_counts[i]`` times (the number of raw FFT frequencies
    in that bin), then unweighted Levenberg-Marquardt is used.  This gives
    high-frequency bins (which contain more FFT lines) proportionally more
    influence on the fit.
    """
    # Unbin: replicate each bin's value by its FFT-line count
    f_long, gas_long, ref_long = _unbin(f, gas, ref, bin_counts)

    def model(f_arr, Fn, fc):
        H2 = 1.0 / (1.0 + (f_arr / fc) ** 2)
        return Fn * ref_long * H2

    ratio = gas / ref
    Fn0 = float(np.nanmedian(ratio[ratio > 0])) if np.any(ratio > 0) else 1.0
    fc0 = 1.0
    Fn_lo = Fn0 * 0.01
    Fn_hi = Fn0 * 100.0

    try:
        popt, _ = curve_fit(
            model, f_long, gas_long,
            p0=[Fn0, fc0],
            bounds=([Fn_lo, 0.001], [Fn_hi, 100.0]),
            maxfev=5000,
        )
        Fn, fc = popt
        return TFParams(fc=float(fc), Fn=float(Fn), tf_model='iir',
                        b=None, noise_method='none')
    except (RuntimeError, ValueError) as e:
        logger.warning("No-noise IIR fit failed: %s", e)
        return None


def _fit_iir_psa_a21(
    f: np.ndarray,
    gas: np.ndarray,
    ref: np.ndarray,
    bin_counts: np.ndarray | None,
) -> TFParams | None:
    """PSA_A21: simultaneous 3-parameter fit (Fn, fc, b).

    f·S_gas = Fn · f·S_Ts · 1/(1+(f/fc)²) + f·b
    """
    f_long, gas_long, ref_long = _unbin(f, gas, ref, bin_counts)

    def model(f_arr, Fn, fc, b):
        H2 = 1.0 / (1.0 + (f_arr / fc) ** 2)
        return Fn * ref_long * H2 + f_arr * b

    # Initial guesses
    ratio = gas / ref
    Fn0 = float(np.nanmedian(ratio[ratio > 0])) if np.any(ratio > 0) else 1.0
    fc0 = 1.0
    b0 = 0.0

    # Fn bounds scale with the spectral ratio (units may differ by orders
    # of magnitude, e.g. mol/mol vs K).
    Fn_lo = Fn0 * 0.01
    Fn_hi = Fn0 * 100.0

    try:
        popt, _ = curve_fit(
            model, f_long, gas_long,
            p0=[Fn0, fc0, b0],
            bounds=([Fn_lo, 0.001, -1e-3], [Fn_hi, 100.0, 1e-1]),
            maxfev=5000,
        )
        Fn, fc, b = popt
        return TFParams(fc=float(fc), Fn=float(Fn), tf_model='iir',
                        b=float(b), noise_method='psa_a21')
    except (RuntimeError, ValueError) as e:
        logger.warning("PSA_A21 fit failed: %s", e)
        return None


# The H·H_p fit's search box. τ spans the power fit's cut-off bounds
# (fc = 1/(2πτ) in [0.001, 100] Hz), so a railed τ is classified exactly as a
# railed power fit (``_classify_railed_fc``). t, the residual lag, is free in
# sign: a pipeline lag short of the signal's delay gives t < 0, covariance
# maximisation's over-compensation (Peltola et al. 2021) t > 0.
HHP_TAU_BOUNDS_S = (1.0 / (2.0 * math.pi * 100.0), 1.0 / (2.0 * math.pi * 0.001))
HHP_T_BOUNDS_S = (-10.0, 10.0)
# The grid the fit starts from: τ log-spaced, t at a twelfth of the period of
# the highest fitted frequency (no coarser than 0.05 s), so every basin of the
# cos(2πft) oscillation holds a grid point.
_HHP_TAU_PER_DECADE = 12
_HHP_T_POINTS_PER_PERIOD = 12
_HHP_T_STEP_MAX_S = 0.05
# Starts in t polished at the seed τ: the lowest local minima of the t profile.
_HHP_T_STARTS = 3
# Minima within this many residual variances of the lowest (χ², 1 dof, 95 %)
# are ones the ensemble cannot tell apart (``_fit_iir_h_hp``, step 4).
_HHP_DCHI2 = 3.84


def _hhp_profile_cost(
    f: np.ndarray, gas: np.ndarray, ref: np.ndarray, w: np.ndarray,
    tau: float, t: np.ndarray, Fn_lo: float, Fn_hi: float,
) -> np.ndarray:
    """Weighted cost of the H·H_p model at one τ and every t of ``t``, with
    Fn profiled out: for fixed (τ, t) the model is linear in Fn, so its best
    value is closed-form (clipped to the Fn bounds). Shape ``t.shape``."""
    m = ref[None, :] * tf_iir_with_phase(f[None, :], tau, t[:, None])
    smm = np.sum(w * m * m, axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        Fn = np.where(smm > 0, np.sum(w * gas * m, axis=1) / smm, Fn_lo)
    Fn = np.clip(Fn, Fn_lo, Fn_hi)
    return np.sum(w * (gas[None, :] - Fn[:, None] * m) ** 2, axis=1)


def _hhp_polish(
    f: np.ndarray, gas: np.ndarray, ref: np.ndarray, w: np.ndarray,
    tau0: float, t0: float, Fn_fallback: float, Fn_lo: float, Fn_hi: float,
    hold_tau: bool = False,
) -> tuple[float, tuple[float, float, float]] | None:
    """Bounded least squares of the H·H_p model from (τ0, t0), in
    (Fn, ln τ, t) — or in (Fn, t) with τ held at τ0. Returns
    ``(cost, (Fn, τ, t))`` or None when the solver fails."""
    sw = np.sqrt(w)
    m = ref * tf_iir_with_phase(f, tau0, t0)
    smm = float(np.sum(w * m * m))
    Fn_start = float(np.sum(w * gas * m) / smm) if smm > 0 else Fn_fallback
    (tau_lo, tau_hi), (t_lo, t_hi) = HHP_TAU_BOUNDS_S, HHP_T_BOUNDS_S
    if hold_tau:
        def resid(x):
            return sw * (gas - x[0] * ref * tf_iir_with_phase(f, tau0, x[1]))
        lo, hi = np.array([Fn_lo, t_lo]), np.array([Fn_hi, t_hi])
        x0 = [Fn_start, t0]
    else:
        def resid(x):
            return sw * (gas - x[0] * ref * tf_iir_with_phase(f, math.exp(x[1]), x[2]))
        lo = np.array([Fn_lo, math.log(tau_lo), t_lo])
        hi = np.array([Fn_hi, math.log(tau_hi), t_hi])
        x0 = [Fn_start, math.log(tau0), t0]
    span = hi - lo
    x0 = np.clip(x0, lo + 1e-9 * span, hi - 1e-9 * span)
    try:
        sol = least_squares(resid, x0, bounds=(lo, hi), x_scale='jac', max_nfev=2000)
    except (RuntimeError, ValueError) as e:
        logger.debug("H·H_p polish from τ=%.4g, t=%.4g failed: %s", tau0, t0, e)
        return None
    cost = float(np.sum(sol.fun ** 2))
    if hold_tau:
        return cost, (float(sol.x[0]), float(tau0), float(sol.x[1]))
    return cost, (float(sol.x[0]), math.exp(float(sol.x[1])), float(sol.x[2]))


def _local_minima(cost: np.ndarray, k: int) -> list[int]:
    """Indices of the ``k`` lowest interior local minima of a 1-D profile
    (the global minimum included even on an edge)."""
    idx = [i for i in range(1, len(cost) - 1)
           if cost[i] <= cost[i - 1] and cost[i] <= cost[i + 1]]
    best = int(np.argmin(cost))
    if best not in idx:
        idx.append(best)
    return sorted(idx, key=lambda i: cost[i])[:k]


def _fit_iir_h_hp(
    f: np.ndarray,
    gas: np.ndarray,
    ref: np.ndarray,
    bin_counts: np.ndarray | None,
    tau_seed: float | None = None,
) -> TFParams | None:
    """Peltola Method 4: fit H·H_p to the cospectral ratio.

    Model: gas = Fn · ref · H(f)·H_p(f), H·H_p = tf_iir_with_phase(f, τ, t)
    Free params: Fn, τ, t_lpf; fc is derived: fc = 1/(2π·τ).

    No noise term: noise in the gas signal is uncorrelated with w and leaves
    no f·b floor in a cospectrum. t_lpf is free in sign
    (``HHP_T_BOUNDS_S``).

    The (τ, t) surface has near-degenerate valleys: below the cut-off
    H·H_p ≈ 1 − (2πf)²(τ² − τt + t²/2), so the low frequencies fix one
    combination of τ and t and only the band near and above the cut-off
    separates them. The fit therefore does not descend from one guess:

    1. a grid in (log τ, t) with Fn profiled out (closed form) finds the
       basin of the global minimum without a starting guess;
    2. at the seed τ — the class's power-spectral fit, ``tau_seed``, which
       knows no lag and so pins τ independently of t (else the grid's best
       τ) — the lowest local minima of the t profile are further starts;
    3. every start is polished by bounded least squares in (Fn, ln τ, t);
       with a seed, every start in t is polished again with τ held at the
       seed and (Fn, t) free — along a valley a free τ slides wherever the
       noise puts it;
    4. the minima whose cost is within Δχ² = 3.84 (one parameter, 95 %;
       residual variance cost/(n − 3), n the fitted bins) of the lowest
       cannot be told apart by the ensemble. Among them a held minimum is
       preferred — the power spectrum's τ stands until the cospectrum
       rejects it, which an attenuation the power spectrum cannot see
       (sensor separation) does — and then the smallest |t|. The second
       rule is for the valley's mirror: below the cut-off H·H_p ≈
       cos(2πf(t − τ)), so t and 2τ − t fit alike and only the band near
       the cut-off separates them; of the two, the smaller correction to
       the pipeline's own lag is kept.

    Weights are the bins' FFT-line counts (``bin_counts``), the weighted
    form of the replication ``_unbin`` does for the power fits.
    """
    w = (np.asarray(bin_counts, dtype=float) if bin_counts is not None
         else np.ones_like(f, dtype=float))
    keep = (w > 0) & np.isfinite(gas) & np.isfinite(ref) & np.isfinite(f)
    f, gas, ref, w = f[keep], gas[keep], ref[keep], w[keep]
    n = len(f)
    if n < 4:
        logger.warning("H·H_p fit: too few bins (%d).", n)
        return None

    ratio = gas / ref
    valid_ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    Fn0 = float(np.nanmedian(valid_ratio)) if len(valid_ratio) > 0 else 1.0
    Fn_lo, Fn_hi = Fn0 * 0.01, Fn0 * 100.0
    tau_lo, tau_hi = HHP_TAU_BOUNDS_S
    t_lo, t_hi = HHP_T_BOUNDS_S

    # 1. The grid.
    n_dec = math.log10(tau_hi / tau_lo)
    taus = np.logspace(math.log10(tau_lo), math.log10(tau_hi),
                       round(n_dec * _HHP_TAU_PER_DECADE) + 1)
    dt = min(_HHP_T_STEP_MAX_S, 1.0 / (_HHP_T_POINTS_PER_PERIOD * float(np.max(f))))
    ts = np.arange(t_lo, t_hi + dt / 2, dt)
    grid = np.array([_hhp_profile_cost(f, gas, ref, w, tau, ts, Fn_lo, Fn_hi)
                     for tau in taus])
    i_tau, i_t = np.unravel_index(int(np.argmin(grid)), grid.shape)
    starts = [(float(taus[i_tau]), float(ts[i_t]))]

    # 2. Starts in t at the seed τ.
    seed_ok = tau_seed is not None and np.isfinite(tau_seed) and tau_lo < tau_seed < tau_hi
    tau_start = float(tau_seed) if seed_ok else float(taus[i_tau])
    prof = _hhp_profile_cost(f, gas, ref, w, tau_start, ts, Fn_lo, Fn_hi)
    starts += [(tau_start, float(ts[i])) for i in _local_minima(prof, _HHP_T_STARTS)]

    # 3. Polish every start with τ free and, with a seed, every start in t
    # with τ held at the seed.
    found = [(False, p) for p in (_hhp_polish(f, gas, ref, w, tau0, t0, Fn0, Fn_lo, Fn_hi)
                                  for tau0, t0 in starts) if p is not None]
    if seed_ok:
        found += [(True, p) for p in (_hhp_polish(f, gas, ref, w, tau_start, t0, Fn0,
                                                  Fn_lo, Fn_hi, hold_tau=True)
                                      for _tau0, t0 in starts[1:]) if p is not None]
    if not found:
        logger.warning("H·H_p fit failed from every start.")
        return None

    # 4. The minima the data cannot tell apart — within Δχ² = _HHP_DCHI2 of
    # the lowest, residual variance cost/(n − 3) — are decided by what the
    # cospectrum cannot see: the seed's τ first, then the smallest |t|.
    best = min(p[0] for _held, p in found)
    tied = [(held, p) for held, p in found
            if p[0] <= best + _HHP_DCHI2 * best / max(n - 3, 1)]
    _held, (_cost, (Fn, tau, t_lpf)) = min(tied, key=lambda hp: (not hp[0], abs(hp[1][1][2])))

    fc = 1.0 / (2.0 * math.pi * tau)
    return TFParams(fc=float(fc), Fn=Fn, tf_model='iir_phase',
                    t_lpf=t_lpf, b=None, noise_method='h_hp')


# ──────────────────────────────────────────────────────────────────────
# 3. fc(RH) fitting for H2O
# ──────────────────────────────────────────────────────────────────────

def fit_h2o_fc_vs_rh(
    tf_params: dict[Hashable, TFParams],
    is_open_path: bool = False,
    config: 'SpectralAssessmentConfig | None' = None,
    class_n: dict | None = None,
) -> FcRhModel | None:
    """Fit fc(RH) = exp(A·x² + B·x + C) for H2O, dispatching on
    ``config.fc_rh_fit`` (default ``log_lnis``).

    ``tf_params`` : {rh_class: TFParams}. ``class_n`` : {rh_class: interval
    count}, used by ``log_lnis`` for its tie-break and diagnostics. Returns an
    :class:`FcRhModel` (carrying its own ``rh_scale``) or None.
    """
    method = (getattr(config, 'fc_rh_fit', None) or 'log_lnis').lower()
    class_fc = {int(k): float(tp.fc) for k, tp in tf_params.items()
                if tp is not None and tp.fc is not None and tp.fc > 0}
    if not class_fc:
        return None
    if method == 'eddypro':
        all_classes = list(getattr(config, 'rh_bins', None) or range(10, 100, 10))
        model, _carried, _m = _fit_fc_rh_eddypro(class_fc, is_open_path,
                                                 all_classes=all_classes)
        return model
    if method == 'log_all':
        return _fit_fc_rh_log(sorted(class_fc), class_fc, is_open_path)
    return _fit_fc_rh_log_lnis(class_fc, class_n or {}, is_open_path)


def _fit_fc_rh_log(rh_classes, class_fc, is_open_path):
    """Log-space quadratic fit ln(fc) = A·RH² + B·RH + C over the given classes
    (RH in %). Shared by ``log_all`` and the ``log_lnis`` tail. Bit-identical to
    the historical fit for the same inputs."""
    rh = np.array([float(c) for c in rh_classes])
    fc = np.array([class_fc[c] for c in rh_classes])
    if is_open_path or len(rh) <= 3:
        return FcRhModel(0.0, 0.0, math.log(float(np.mean(fc))), rh_scale="percent")
    ln_fc = np.log(fc)

    def model(x, A, B, C):
        return A * x**2 + B * x + C

    try:
        popt, _ = curve_fit(model, rh, ln_fc,
                            p0=[0.0, -0.01, math.log(np.mean(fc))], maxfev=2000)
        return FcRhModel(float(popt[0]), float(popt[1]), float(popt[2]),
                         rh_scale="percent")
    except (RuntimeError, ValueError) as e:
        logger.warning("fc(RH) log fit failed: %s. Using constant fc.", e)
        return FcRhModel(0.0, 0.0, math.log(float(np.mean(fc))), rh_scale="percent")


def _longest_non_increasing_subsequence(class_fc: dict, class_n: dict) -> set:
    """Indices (as RH classes) of the longest fc subsequence that is
    non-increasing with increasing RH. Drops the single offending class rather
    than everything downstream of it (the greedy "walk from the peak" failure
    mode). Tie-break among maximum-length subsequences: prefer one containing
    the highest-RH class; then greater total sample count; then the
    lexicographically largest index set (deterministic)."""
    from itertools import combinations
    classes = sorted(class_fc)
    n = len(classes)
    if n <= 1:
        return set(classes)
    fc = [class_fc[c] for c in classes]
    top_idx = n - 1

    def _nonincreasing(combo):
        return all(fc[combo[i]] >= fc[combo[i + 1]] for i in range(len(combo) - 1))

    maxlen = 0
    for r in range(n, 0, -1):
        if any(_nonincreasing(c) for c in combinations(range(n), r)):
            maxlen = r
            break

    best_key = best_combo = None
    for combo in combinations(range(n), maxlen):
        if not _nonincreasing(combo):
            continue
        contains_top = 1 if top_idx in combo else 0
        tot_n = sum(class_n.get(classes[i], 0) for i in combo)
        key = (contains_top, tot_n, combo)
        if best_key is None or key > best_key:
            best_key, best_combo = key, combo
    return {classes[i] for i in best_combo}


def _fit_fc_rh_log_lnis(class_fc: dict, class_n: dict, is_open_path: bool):
    """Log residual with robust point selection (A.3). The top-class endpoint
    guard runs upstream (sparse-bin merge in ``accumulate_ensembles``); here we
    reject non-monotone interior points via the longest non-increasing
    subsequence, then fit in log space."""
    if is_open_path:
        return FcRhModel(0.0, 0.0, math.log(float(np.mean(list(class_fc.values())))),
                         rh_scale="percent")

    # B.1: drop classes with no contributing intervals BEFORE the subsequence.
    # A carried (n=0) value — e.g. RH10 copied from RH20 in an ingested EddyPro
    # table — can form a longer non-increasing run than the real curve and make
    # LNIS drop a well-sampled interior class instead.
    fc = {c: v for c, v in class_fc.items() if class_n.get(c, 1) > 0}
    if not fc:
        fc = dict(class_fc)

    kept = _longest_non_increasing_subsequence(fc, class_n)
    dropped = sorted(c for c in fc if c not in kept)
    total_n = sum(class_n.get(c, 0) for c in fc)
    if dropped:
        logger.info("fc(RH) log_lnis: kept RH%s, dropped RH%s.",
                    sorted(kept), dropped)
        for c in dropped:
            nc = class_n.get(c, 0)
            if total_n and nc >= 0.05 * total_n:
                logger.warning(
                    "fc(RH) log_lnis dropped a well-sampled class RH%d "
                    "(n=%d, %.1f%% of total) — the assessment itself may be "
                    "suspect, not just this class.", c, nc, 100.0 * nc / total_n)

    if len(kept) < 4:
        vals = [fc[c] for c in kept] or list(fc.values())
        logger.info("fc(RH) log_lnis: <4 points retained; using constant mean.")
        return FcRhModel(0.0, 0.0, math.log(float(np.mean(vals))), rh_scale="percent")

    model = _fit_fc_rh_log(sorted(kept), fc, is_open_path=False)
    # B.2: don't extrapolate above the highest retained class centre. After the
    # endpoint merge (RH90→RH80) the model would otherwise speak freely about
    # RH95 with no data above 80; clamp evaluation there.
    model.fc_max_rh = float(max(kept))
    return model


def _eddypro_carry(all_classes, valid_classes, valid_fc):
    """EddyPro post-fit carrying (fit_rh_to_cutoff.f90 step 5): invalid classes
    at/below RH50 copy fc from the nearest valid class ABOVE; RH60 and above
    copy from the nearest valid class BELOW. Returns fc for every class."""
    valid_set = set(valid_classes)
    sorted_all = sorted(all_classes)
    carried = dict(valid_fc)
    for c in sorted_all:
        if c in valid_set:
            continue
        if c <= 50:
            above = [v for v in sorted_all if v > c and v in valid_set]
            if above:
                carried[c] = valid_fc[min(above)]
        else:
            below = [v for v in sorted_all if v < c and v in valid_set]
            if below:
                carried[c] = valid_fc[max(below)]
    return carried


def _fit_fc_rh_eddypro(class_fc: dict, is_open_path: bool,
                       ac_freq: float | None = None, all_classes=None):
    """Bit-faithful EddyPro ``FitRh2Fco`` (A.2). ``class_fc`` holds only the
    classes that produced a valid per-class fc; classes in ``all_classes`` but
    absent from ``class_fc`` are the invalid/gated ones filled by carrying.
    Returns ``(FcRhModel|None, carried_fc, m)``; coefficients are x = RH/100
    (``rh_scale='fraction'``)."""
    if all_classes is None:
        all_classes = sorted(set(class_fc) | set(range(10, 100, 10)))
    all_classes = sorted(all_classes)

    # Pre-validation: fc<0 or fc > acquisition_frequency/2 → invalid.
    valid_classes = [c for c in all_classes
                     if c in class_fc and np.isfinite(class_fc[c])
                     and class_fc[c] > 0
                     and (ac_freq is None or class_fc[c] <= ac_freq / 2.0)]
    valid_fc = {c: float(class_fc[c]) for c in valid_classes}
    m = len(valid_classes)

    if is_open_path:
        if not valid_fc:
            return None, {}, 0
        mean_fc = float(np.mean(list(valid_fc.values())))
        return (FcRhModel(1e-15, 1e-15, math.log(mean_fc), rh_scale="fraction"),
                {c: mean_fc for c in all_classes}, m)

    if m == 0:
        return None, {}, 0
    if m == 1:
        fc1 = valid_fc[valid_classes[0]]
        return (FcRhModel(1e-15, 1e-15, math.log(fc1), rh_scale="fraction"),
                {c: fc1 for c in all_classes}, m)
    if m in (2, 3):
        # Constant: mean of valid, and EddyPro overwrites EVERY class with it.
        mean_fc = float(np.mean(list(valid_fc.values())))
        return (FcRhModel(1e-15, 1e-15, math.log(mean_fc), rh_scale="fraction"),
                {c: mean_fc for c in all_classes}, m)

    # m >= 4: Levenberg–Marquardt with analytic Jacobian, x = RH/100.
    from scipy.optimize import leastsq
    x = np.array([c / 100.0 for c in valid_classes])
    y = np.array([valid_fc[c] for c in valid_classes])
    p0 = np.array([-2.0, -1.0, -2.0])

    def _resid(p):
        return y - np.exp(p[0] * x * x + p[1] * x + p[2])

    def _jac(p):
        mdl = np.exp(p[0] * x * x + p[1] * x + p[2])
        return np.column_stack([-mdl * x * x, -mdl * x, -mdl])

    p, _cov, _info, _msg, ier = leastsq(
        _resid, p0, Dfun=_jac, full_output=True,
        ftol=1e-4, xtol=1e-4, gtol=0.0)
    carried = _eddypro_carry(all_classes, valid_classes, valid_fc)
    if ier not in (1, 2, 3) or np.allclose(p, p0):
        logger.warning("EddyPro fc(RH) LM did not converge (ier=%s); no model.", ier)
        return None, carried, m
    return (FcRhModel(float(p[0]), float(p[1]), float(p[2]), rh_scale="fraction"),
            carried, m)


# ──────────────────────────────────────────────────────────────────────
# 4. Ibrom correction factor model
# ──────────────────────────────────────────────────────────────────────

def compute_degraded_covariance(
    f_bins: np.ndarray,
    co_wTs: np.ndarray,
    fc: float,
    tf_type: str = 'amplitude',
) -> float:
    """Compute degraded w'T' covariance at a given cutoff frequency.

    Applies a first-order IIR low-pass to the stored binned cospectrum
    and integrates in log-space.

    Parameters
    ----------
    f_bins : frequency bin centers [Hz]
    co_wTs : variance-preserving cospectrum f·Co (same length as f_bins)
    fc : cutoff frequency [Hz]
    tf_type : 'amplitude' for |H(f)| = 1/sqrt(1+(f/fc)²) (EP convention),
              'power' for |H(f)|² = 1/(1+(f/fc)²).

    Returns
    -------
    Degraded covariance (integral of filtered cospectrum).
    """
    valid = np.isfinite(co_wTs) & np.isfinite(f_bins) & (f_bins > 0)
    if valid.sum() < 3:
        return np.nan

    f = f_bins[valid]
    co = co_wTs[valid]
    H2 = tf_iir_empirical(f, fc)   # |H|² = 1/(1+(f/fc)²)
    if tf_type == 'amplitude':
        H = np.sqrt(H2)            # |H|  = 1/sqrt(1+(f/fc)²)
    else:
        H = H2

    # Log-space integration: Σ (f·Co · H) · Δ(ln f)
    ln_f = np.log(f)
    d_ln_f = np.diff(ln_f)
    integrand = co * H
    degraded = float(np.sum(
        0.5 * (integrand[:-1] + integrand[1:]) * d_ln_f
    ))
    return degraded


def _compute_unfiltered_covariance(
    f_bins: np.ndarray,
    co_wTs: np.ndarray,
) -> float:
    """Integrate the unfiltered cospectrum in log-space."""
    valid = np.isfinite(co_wTs) & np.isfinite(f_bins) & (f_bins > 0)
    if valid.sum() < 3:
        return np.nan

    f = f_bins[valid]
    co = co_wTs[valid]
    ln_f = np.log(f)
    d_ln_f = np.diff(ln_f)
    unfiltered = float(np.sum(0.5 * (co[:-1] + co[1:]) * d_ln_f))
    return unfiltered


def _despike_column(vec: np.ndarray, n_sigma: float = 3.5) -> np.ndarray:
    """Replace outliers beyond *n_sigma* standard deviations with NaN.

    Matches EP's QuickDespiking (3.5σ).
    """
    finite = vec[np.isfinite(vec)]
    if len(finite) < 3:
        return vec
    mu = np.mean(finite)
    sigma = np.std(finite, ddof=0)
    if sigma <= 0:
        return vec
    out = vec.copy()
    out[(out < mu - n_sigma * sigma) | (out > mu + n_sigma * sigma)] = np.nan
    return out


def fit_ibrom_model(
    spectra_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    config: SpectralAssessmentConfig,
    column_map: dict[str, str],
) -> tuple[CorrectionFactorModel | None, CorrectionFactorModel | None]:
    """Fit the Ibrom correction factor model for stable and unstable.

    Model: cov_unfilt = (c1 * U / (c2 + fc) + 1) * cov_degraded

    Matches EP's correction_factor_model.f90:
    - degraded covariances computed from binned cospectrum
    - 3.5σ despiking on each column before filtering
    - monotonicity filter on Fl = cov_unfilt / cov_degraded
    - LM fit on the raw-covariance form (weighted by cov magnitude)

    Parameters
    ----------
    spectra_df : from spectra.parquet
    summary_df : from summary.parquet
    config : assessment config
    column_map : generic -> actual column name mapping

    Returns
    -------
    (ibrom_unstable, ibrom_stable) — either can be None if fit fails.
    """
    fc_values = np.array(config.ibrom_fc_values)
    Nt = len(fc_values)

    # Degraded covariances are precomputed at onboard from the UNTAPERED,
    # full-resolution w'Ts' cross-periodogram (onboard_products.
    # compute_degraded_covariances) and stored as summary columns. EddyPro
    # degrades its untapered "Aux" cospectrum, not the tapered/binned one;
    # re-degrading the log-binned cospectrum here biased c1/c2 (stable c2 −40%).
    # Both variants are stored (recipe 31); the project's degraded_cov picks.
    prefix = ('degH_ep_' if str(getattr(config, 'degraded_cov', 'native')).lower()
              == 'eddypro' else 'degH_')
    undeg = f'{prefix}undeg'
    deg_cols = [f'{prefix}{j}' for j in range(Nt)]
    required = ['wind_speed', 'stability', undeg] + deg_cols
    missing = [c for c in required if c not in summary_df.columns]
    if missing:
        logger.warning(
            "Ibrom fit: summary is missing degraded-covariance columns %s. "
            "The store predates them -- re-reduce it to populate %s / "
            "%s0..%d.", missing, undeg, prefix, Nt - 1)
        return None, None

    # Filter: valid wind speed, stability and undegraded covariance only.
    # EddyPro's Ibrom dataset (correction_factor_model.f90) applies NO u* filter
    # — u* is not in the model (Fl = c1·U/(c2+f_co) + 1). min_ustar belongs
    # solely to the ensemble spectra QA (cospectra_qaqc.f90), a different
    # dataset; filtering it here truncated the low-U tail and biased c1/c2.
    merged = summary_df.dropna(subset=['wind_speed', 'stability', undeg])

    # ── Build DegWT matrix: (N_slots × Nt+3) ──
    # Columns: [dcov_0 .. dcov_{Nt-1}, cov_unfilt, U, zL]
    rows: list[np.ndarray] = []

    for _, row in merged.iterrows():
        cov_unfilt = float(row[undeg])
        if not np.isfinite(cov_unfilt):
            continue

        rec = np.empty(Nt + 3)
        rec[:Nt] = [row[c] for c in deg_cols]
        rec[Nt] = cov_unfilt
        rec[Nt + 1] = row['wind_speed']
        rec[Nt + 2] = row['stability']
        rows.append(rec)

    if len(rows) < 10:
        logger.warning("Only %d Ibrom records; need >= 10.", len(rows))
        return None, None

    DegWT = np.array(rows)  # (N_slots, Nt+3)

    # ── 3.5σ despiking per column (EP's QuickDespiking) ──
    for col in range(DegWT.shape[1]):
        DegWT[:, col] = _despike_column(DegWT[:, col])

    # ── Compute Fl and apply monotonicity filter ──
    # Build per-record datasets: (fc, cov_unfilt, cov_degraded, U, zL)
    fit_records: list[tuple[float, float, float, float, float]] = []

    for i in range(DegWT.shape[0]):
        cov_unfilt = DegWT[i, Nt]
        U = DegWT[i, Nt + 1]
        zL = DegWT[i, Nt + 2]

        if not np.isfinite(cov_unfilt) or not np.isfinite(U) or not np.isfinite(zL):
            continue
        if abs(cov_unfilt) < 1e-15:
            continue

        dcov = DegWT[i, :Nt]

        # Compute Fl for the monotonicity check
        Fl = np.full(Nt, np.nan)
        for j in range(Nt):
            if np.isfinite(dcov[j]) and abs(dcov[j]) > 1e-15:
                Fl[j] = cov_unfilt / dcov[j]

        # All Nt values must be valid, > 1, and monotonically increasing
        # (fc_values are in decreasing order, so Fl should be increasing)
        if not np.all(np.isfinite(Fl)):
            continue
        if Fl[0] < 1.0:
            continue
        monotonic = True
        for j in range(1, Nt):
            if Fl[j] < Fl[j - 1]:
                monotonic = False
                break
        if not monotonic:
            continue

        for j in range(Nt):
            fit_records.append((
                float(fc_values[j]),
                float(cov_unfilt),
                float(dcov[j]),
                float(U),
                float(zL),
            ))

    if len(fit_records) < 10:
        logger.warning("Only %d valid Ibrom fit points; need >= 10.",
                        len(fit_records))
        return None, None

    all_data = np.array(fit_records)  # (N, 5): fc, cov_unfilt, cov_deg, U, zL
    logger.info("  Ibrom: %d records (%d fit points) after filtering.",
                DegWT.shape[0], len(fit_records))

    # Split by stability
    unstable_mask = all_data[:, 4] < 0
    stable_mask = all_data[:, 4] >= 0

    ibrom_unstable = _fit_ibrom_hyperbole(
        all_data[unstable_mask],
        p0=(2.5e-3, 6.0e-4),   # EP unstable initial guess
    ) if unstable_mask.sum() >= 5 else None
    ibrom_stable = _fit_ibrom_hyperbole(
        all_data[stable_mask],
        p0=(6.5e-3, 3.0e-3),   # EP stable initial guess
    ) if stable_mask.sum() >= 5 else None

    return ibrom_unstable, ibrom_stable


def _fit_ibrom_hyperbole(
    data: np.ndarray,
    p0: tuple[float, float] = (2.5e-3, 6.0e-4),
) -> CorrectionFactorModel | None:
    """Fit cov_unfilt = (c1*U/(c2+fc) + 1) * cov_degraded.

    Uses Levenberg-Marquardt with analytical Jacobian, matching EP's
    lmder1 + fcn 'hyperbole' case.

    Parameters
    ----------
    data : (N, 5) array with columns [fc, cov_unfilt, cov_deg, U, zL]
    p0 : initial guess (c1, c2)
    """
    if len(data) < 5:
        return None

    fc_arr = data[:, 0]
    y = data[:, 1]       # cov_unfilt (target)
    zz = data[:, 2]      # cov_degraded
    U = data[:, 3]        # wind speed

    def residuals(params):
        c1, c2 = params
        ddum = U / (c2 + fc_arr)
        return y - (c1 * ddum + 1.0) * zz

    def jacobian(params):
        c1, c2 = params
        ddum = U / (c2 + fc_arr)
        J = np.empty((len(fc_arr), 2))
        J[:, 0] = -ddum * zz
        J[:, 1] = c1 * ddum * zz / (c2 + fc_arr)
        return J

    try:
        result = least_squares(
            residuals, x0=p0, jac=jacobian,
            method='lm',       # Levenberg-Marquardt (matches EP's lmder1)
            xtol=1e-4,         # matches EP's tol
            ftol=1e-4,
            max_nfev=5000,
        )
        c1, c2 = result.x
        # EP convergence check: if params unchanged from initial, treat as failure
        if c1 == p0[0] and c2 == p0[1]:
            logger.warning("Ibrom fit did not converge (params unchanged).")
            return None
        # EP checks info in [1,3] for success
        if not result.success and result.status not in (1, 2, 3, 4):
            logger.warning("Ibrom fit failed: %s", result.message)
            return None
        # c2 <= 0 is unphysical in CF = c1·U/(c2+fc) + 1: it puts a pole at
        # fc = -c2 inside the positive-frequency axis. Such a fit is almost
        # always caused by low-frequency truncation of the input cospectrum
        # (Welch segmentation starves the low-fc degraded covariances) — see
        # the EddyPro full-record spectral preset. Reject it loudly rather than
        # store a model that can blow up a correction factor. _ibrom_bpcf then
        # falls back to the other stability class.
        if c2 <= 0.0:
            logger.warning(
                "Ibrom fit produced an unphysical c2=%.6g (<= 0), pole at "
                "fc=%.6g Hz; c1=%.6g. Rejecting this model. This usually means "
                "the reduced cospectra lack low-frequency content (the "
                "reduction's Welch segments, reduce.SPECTRAL_REPRESENTATION).",
                float(c2), float(-c2), float(c1))
            return None
        return CorrectionFactorModel(c1=float(c1), c2=float(c2))
    except Exception as e:
        logger.warning("Ibrom hyperbole fit failed: %s", e)
        return None


# ──────────────────────────────────────────────────────────────────────
# 5. Top-level assessment driver
# ──────────────────────────────────────────────────────────────────────

def spectral_assessment(
    spectra_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    config: SpectralAssessmentConfig,
    column_map: dict[str, str],
    gases: list[GasEntry] | tuple[str, ...] = (),
    ensemble_rows: list[dict] | None = None,
    *,
    merged_rows: list[dict] | None = None,
    slot_verdicts: dict | None = None,
    slot_spectra: dict | None = None,
    lags: dict | str | None = None,
) -> SpectralAssessmentResult:
    """Run the full spectral assessment.

    Dispatches to static (Phase A) or rolling (Phase B) pipeline based
    on config.classification_mode.  The tf_source and fitting_method
    settings are handled by the accumulation and fitting functions.

    Parameters
    ----------
    spectra_df : from spectra.parquet
    summary_df : from summary.parquet
    config : assessment configuration
    column_map : maps generic names to actual store column names
    gases : gas species to process
    ensemble_rows : optional out-list.  When provided, the per-(gas, class)
        ensemble spectra used for the fits are appended here so the caller
        can persist them via ``write_ensemble_spectra``.  Static mode only;
        rolling mode does not currently emit per-window ensembles.
    merged_rows : summary joined with spectra, one dict per slot
        (``accumulate_ensembles``); static mode only. The same fit.
    slot_verdicts : optional out-dict, ``{gas: {timestamp: verdict}}``
        (``accumulate_ensembles``' ``slot_out``); static mode only.
    slot_spectra : optional out-dict, ``{gas: {timestamp: (gas, ref)}}``
        (``accumulate_ensembles``' ``spectra_out``); static mode only.
    lags : the pipeline's per-half-hour lags, ``{gas column: {epoch: s}}``
        (``timelag_io.pipeline_lags``): with ``tf_source = 'csa'`` every
        w'gas' cospectrum is rotated to them before the ensembles are built
        (``relag_to_pipeline``). A string is the reason they could not be
        had: the cospectra keep the reduction's lags, and a note and a
        warning say so. None: no rotation. A power-spectral fit reads no
        lag and ignores it.

    Returns
    -------
    SpectralAssessmentResult
    """
    # Derive fitting_method from tf_source.
    # CSA uses flux-direction filtering to preserve signed cospectra,
    # enabling H·H_p (Peltola Method 4) for phase-corrected fitting.
    config.fitting_method = 'h_hp' if config.tf_source == 'csa' else 'h'

    # Normalize gas list: accept old-style string tuples for backward compat
    gas_entries, notes = select_gases(_normalize_gas_list(gases), config)
    for note in notes:
        logger.info("Spectral assessment: %s", note)

    relag = None
    if config.tf_source == 'csa' and isinstance(lags, str):
        note = (f"the cospectra keep the reduction's time lags: {lags}, so the "
                "cospectral fit is not made under the pipeline's own lags")
        logger.warning("Spectral assessment: %s.", note)
        notes.append(note)
        relag = {"unavailable": lags}
    elif config.tf_source == 'csa' and lags is not None:
        spectra_df, summary_df, merged_rows, relag = relag_to_pipeline(
            spectra_df, summary_df, column_map, gas_entries, lags, merged_rows=merged_rows)
        for gas, r in relag.items():
            logger.info(
                "Spectral assessment: %s cospectra at the pipeline's lag: %d rotated "
                "(median %s s, largest %s s), %d unmoved; left out: %d beyond %.1f s, "
                "%d without a quadrature, %d without a lag.", gas, r["rotated"],
                _fmt_s(r["median_shift_s"]), _fmt_s(r["max_abs_shift_s"]), r["unmoved"],
                r["beyond"], r["max_relag_s"], r["no_quadrature"], r["no_lag"])
            if r["beyond"]:
                logger.warning(
                    "Spectral assessment: %d %s half-hour(s) lie more than %.1f s from the "
                    "pipeline's lag; rotating them would cost more than about 1 %% of the "
                    "cospectral peak each, so they are left out of the ensembles.",
                    r["beyond"], gas, r["max_relag_s"])

    if config.classification_mode == 'rolling':
        result = _assess_rolling(spectra_df, summary_df, config, column_map, gas_entries)
    else:
        result = _assess_static(spectra_df, summary_df, config, column_map, gas_entries,
                                ensemble_rows=ensemble_rows, merged_rows=merged_rows,
                                slot_verdicts=slot_verdicts, slot_spectra=slot_spectra)
    result.notes.extend(notes)
    result.relag = relag
    return result


def _fmt_s(x) -> str:
    return "-" if x is None else f"{x:+.2f}"


def select_gases(gases: list[GasEntry],
                 config: SpectralAssessmentConfig) -> tuple[list[GasEntry], list[str]]:
    """The gases the assessment fits, and a note for each one it leaves out.

    ``config.gases`` None keeps every gas. Otherwise a gas whose species is
    not in it is left out: it gets no fit and no factor from the assessment,
    so the correction declines it (``no_fc``) as it does any gas the
    assessment holds no model for, and its flux is published uncorrected
    (fluxit-147, DESIGN.md D28).
    """
    if config.gases is None:
        return list(gases), []
    wanted = {str(g).strip().lower() for g in config.gases}
    kept = [ge for ge in gases if ge.species.lower() in wanted]
    named = ", ".join(sorted(wanted)) or "none"
    notes = [f"{ge.species}: left out by the setting gases = {named}; no fit and "
             f"no factor from this assessment." for ge in gases
             if ge.species.lower() not in wanted]
    return kept, notes


def _normalize_gas_list(gases) -> list[GasEntry]:
    """Convert gas list to GasEntry format, handling legacy string tuples."""
    from fluxit.species import is_sorbing
    if not gases:
        return []
    if isinstance(gases[0], GasEntry):
        return list(gases)
    # Legacy: tuple of strings
    return [GasEntry(species=g.lower(), sorbing=is_sorbing(g)) for g in gases]


def _hfn_at_nyquist_warning(hfn_fmin: float, fs: float | None) -> str | None:
    """Message when the HF-noise floor sits at/above Nyquist (the noise-fit band
    degenerates to Nyquist-to-Nyquist), else ``None``. Warn-only: the fit still
    runs. Common at 10 Hz sites configured with ``sa_hfn_*_fmin = 5.0``.
    """
    if not (fs and fs > 0):
        return None
    nyq = fs / 2.0
    if hfn_fmin >= nyq:
        return (f"HF-noise floor hfn_fmin={hfn_fmin:.4g} Hz is at/above Nyquist "
                f"({nyq:.4g} Hz for fs={fs:.4g} Hz): the noise-fit band runs "
                f"from Nyquist to Nyquist and the noise estimate is degenerate.")
    return None


def _fc_above_nyquist_warning(fc: float | None, fs: float | None) -> str | None:
    """Message when a fitted (or ingested) cut-off is at/above Nyquist — no such
    cut-off can be measured, so the fit railed to a bound — else ``None``. The
    value is still used as-is (warn-only).
    """
    if fc is None or not (fs and fs > 0):
        return None
    nyq = fs / 2.0
    if fc >= nyq:
        return (f"fitted cut-off fc={fc:.4g} Hz is at/above Nyquist "
                f"({nyq:.4g} Hz for fs={fs:.4g} Hz) — no cut-off above Nyquist "
                f"can be measured, so the fit almost certainly railed to a "
                f"bound. Value used as-is.")
    return None


def _ratio_lowfreq_logslope(
    f_bins: np.ndarray,
    gas_spec: np.ndarray,
    ref_spec: np.ndarray,
    f_min: float,
    decades: float = 1.0,
) -> float | None:
    """Log-log slope of the gas/ref ratio over the decade above ``f_min``.

    Near zero → the ratio is flat at low frequency (roll-off has not begun);
    strongly negative → it declines monotonically from the bottom of the band.
    Returns ``None`` when fewer than 3 bins fall in the window.
    """
    if not (f_min and f_min > 0):
        return None
    lo, hi = f_min, f_min * (10.0 ** decades)
    f = np.asarray(f_bins, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(np.asarray(ref_spec, dtype=float) != 0,
                         np.asarray(gas_spec, dtype=float)
                         / np.asarray(ref_spec, dtype=float), np.nan)
    m = (f >= lo) & (f <= hi) & (f > 0) & np.isfinite(ratio) & (ratio > 0)
    if int(np.count_nonzero(m)) < 3:
        return None
    return float(np.polyfit(np.log10(f[m]), np.log10(ratio[m]), 1)[0])


# Optimiser bounds for the IIR fit; fc pinned here means the fit never
# constrained it (mirrors the rail check inside fit_iir_tf).
_FC_RAIL_LO, _FC_RAIL_HI = 0.001, 100.0


def _classify_railed_fc(
    tp: 'TFParams',
    f_bins: np.ndarray,
    gas_spec: np.ndarray,
    ref_spec: np.ndarray,
    f_range: tuple,
    fs: float | None,
    flat_slope: float = -0.1,
) -> None:
    """Mark ``tp`` unresolved in place when its fit railed.

    A fit rails when it cannot constrain fc: pinned to the optimiser bounds
    (~0.001 / ~100 Hz) or sitting at/above Nyquist (fs/2), where no cut-off can
    be measured. ``fc`` is kept (for diagnostics) but flagged ``unresolved`` and
    given a roll-off diagnostic from the low-frequency slope of the gas/ref
    ratio: monotonic decline → 'unrepresentable' (attenuation present the IIR
    form can't fit); flat → 'no_rolloff' (no resolvable attenuation).
    """
    fc = tp.fc
    if fc is None:
        return
    nyq = (fs / 2.0) if (fs and fs > 0) else None
    railed = (fc >= _FC_RAIL_HI * 0.999) or (fc <= _FC_RAIL_LO * 1.001) \
        or (nyq is not None and fc >= nyq)
    if not railed:
        return
    tp.unresolved = True
    slope = _ratio_lowfreq_logslope(f_bins, gas_spec, ref_spec, f_range[0])
    if slope is None:
        tp.rolloff_diag = None
    elif slope <= flat_slope:
        tp.rolloff_diag = 'unrepresentable'
    else:
        tp.rolloff_diag = 'no_rolloff'


def _backfill_sparse_classes(tf_params: dict, gas: str, expected_classes: list) -> int:
    """EddyPro-style post-regression fill of unfitted classes ('eddypro'
    selection only).

    An expected class with no fit takes the fc of its nearest fitted neighbour
    (low classes the nearest higher, high the nearest lower), but only when at
    least 3 classes were fitted. The filled ``TFParams`` are flagged
    ``carried=True`` — this reproduces EddyPro's number without passing a copied
    value off as a measurement. Mutates ``tf_params`` in place; returns the
    count filled. 'optimal' never calls this (an unfitted class stays
    unresolved).
    """
    try:
        fitted = sorted(c for c in expected_classes if (gas, c) in tf_params)
    except TypeError:
        return 0
    if len(fitted) < 3:
        return 0
    n_filled = 0
    for c in expected_classes:
        if (gas, c) in tf_params:
            continue
        nearest = min(fitted, key=lambda fc_: (abs(fc_ - c), fc_))
        tf_params[(gas, c)] = _dc_replace(tf_params[(gas, nearest)], carried=True)
        n_filled += 1
    return n_filled


def _psa_tau(ens: dict, f_range: tuple[float, float],
             config: SpectralAssessmentConfig) -> float | None:
    """τ = 1/(2π·fc) of the power-spectral fit of one ensemble, None when the
    fit fails or rails (it then constrains nothing)."""
    bc = ens.get('bin_counts') if config.unbin else None
    tp, _ = fit_iir_tf(ens['f_bins'], ens['gas_spec'], ens['ref_spec'], f_range,
                       config.hf_noise_method, 'h', config.hfn_fmin, bc,
                       adaptive_fmax=config.adaptive_fmax)
    if tp is None or not tp.fc or not (_FC_RAIL_LO * 1.001 < tp.fc < _FC_RAIL_HI * 0.999):
        return None
    return 1.0 / (2.0 * math.pi * tp.fc)


def _psa_config(config: SpectralAssessmentConfig) -> SpectralAssessmentConfig:
    """The same assessment on the power spectra: the seed pass of a
    cospectral fit."""
    return _dc_replace(config, tf_source='psa', fitting_method='h')


def _psa_tau_seeds(spectra_df, summary_df, gas: str, config, column_map,
                   sorbing: bool, merged_rows=None) -> dict[Hashable, float]:
    """Per class, τ of the power-spectral fit of the same gas and class: the
    seed of the cospectral H·H_p fit (``_fit_iir_h_hp``). The power spectra
    know no lag, so their roll-off pins τ where the cospectrum leaves a
    valley in (τ, t). The same selection and classes as the cospectral
    ensembles, on the power spectra."""
    psa = _psa_config(config)
    ensembles = accumulate_ensembles(spectra_df, summary_df, gas, psa, column_map,
                                     sorbing=sorbing, merged_rows=merged_rows)
    f_range = _gas_fit_range(gas, psa)
    seeds = {cls: _psa_tau(ens, f_range, psa) for cls, ens in ensembles.items()}
    return {cls: tau for cls, tau in seeds.items() if tau is not None}


def _rolling_psa_seeds(data: dict | None, f_range: tuple[float, float],
                       psa: SpectralAssessmentConfig) -> dict:
    """One rolling window's seeds: ``{rh_class: τ}`` for a window fitted per
    RH class, ``{None: τ}`` for a pooled one, empty without a power fit."""
    if not data:
        return {}
    if 'rh_ensembles' in data:
        seeds = {c: _psa_tau(e, f_range, psa) for c, e in data['rh_ensembles'].items()}
    elif 'gas_spec' in data:
        seeds = {None: _psa_tau(data, f_range, psa)}
    else:
        return {}
    return {c: tau for c, tau in seeds.items() if tau is not None}


def _seed_for(seeds: dict, cls: Hashable) -> float | None:
    """The class's seed, else the numerically nearest class's (RH classes and
    month groups are numbers), else None."""
    if cls in seeds:
        return seeds[cls]
    try:
        near = min(seeds, key=lambda c: (abs(float(c) - float(cls)), float(c)))
    except (TypeError, ValueError):
        return None
    return seeds[near]


class NoAcceptedHalfHour(Refusal, ValueError):
    """An assessment asked for on its own (the ``assess`` command, a UI's
    Fit) found a gas the selection left without an accepted half-hour: a
    controlled failure, said in one line, never a crash (fluxit-205)."""


def _relag_only(reasons: dict) -> bool:
    return bool(reasons) and all(str(r).startswith("relag_") for r in reasons)


def selection_counts(reasons: dict) -> str:
    """Why the selection kept no half-hour of a gas, from its reason counts:
    ``the selection left out all 1 (low_H 1)``."""
    n = sum(int(v) for v in reasons.values())
    counts = ", ".join(f"{r} {int(c)}" for r, c in
                       sorted(reasons.items(), key=lambda rc: (-int(rc[1]), str(rc[0]))))
    why = (f"the selection left out all {n} ({counts})" if n
           else "there was no half-hour to select from")
    if _relag_only(reasons):
        why += (f", each more than {MAX_RELAG_S:g} s from the pipeline's lag or "
                "without a lag or quadrature")
    return why


def gases_without_half_hours(result: SpectralAssessmentResult) -> dict[str, dict]:
    """``{gas: reason counts}`` for every gas the selection left without an
    accepted half-hour, as the result's selection report records it. Such a
    gas has no fit; a run publishes its flux uncorrected (``no_fc``)."""
    gases = (getattr(result, 'selection_report', None) or {}).get('gases', {}) or {}
    return {g: dict(s.get('reasons') or {}) for g, s in gases.items()
            if isinstance(s, dict) and s.get('n_accepted', None) == 0}


def no_accepted_half_hour_warning(gas: str, reasons: dict) -> str:
    """The one warning line of a run whose own assessment has no half-hour
    for ``gas``: which gas, the selection's counts, and what follows."""
    return (f"Spectral assessment: no accepted half-hour for {gas.upper()}: "
            f"{selection_counts(reasons)}. It gets no fit, and its flux is published "
            "uncorrected (no_fc).")


def refuse_gases_without_half_hours(result: SpectralAssessmentResult) -> None:
    """Raise :class:`NoAcceptedHalfHour` -- one line naming each such gas,
    the selection's counts and the hint -- when the selection left a gas
    without an accepted half-hour. For an assessment asked for on its own;
    a run's own goes on without the gas (fluxit-205)."""
    empty = gases_without_half_hours(result)
    if not empty:
        return
    said = "; ".join(f"{g.upper()}: {selection_counts(r)}" for g, r in empty.items())
    if all(_relag_only(r) for r in empty.values()):
        hint = ("The cospectral fit cannot be made under these lags: check the time-lag "
                "method, or fit the power spectra (tf_source = psa).")
    else:
        hint = "Check the selection thresholds for this gas (crossed or mis-scaled bounds?)."
    raise NoAcceptedHalfHour(
        f"Spectral assessment not made: no accepted half-hour for {said}. {hint}")


def _assess_static(
    spectra_df, summary_df, config, column_map, gases,
    ensemble_rows: list[dict] | None = None,
    merged_rows: list[dict] | None = None,
    slot_verdicts: dict | None = None,
    slot_spectra: dict | None = None,
) -> SpectralAssessmentResult:
    """Phase A static assessment (original Fratini et al. 2012 pipeline).

    Now also supports CSA + H·H_p fitting via config.

    If ``ensemble_rows`` is provided, per-(gas, class) ensembles will be
    appended to it for later persistence (see ``write_ensemble_spectra``).
    """
    tf_params: dict[tuple[str, Hashable], TFParams] = {}
    sorbing_fc_models: dict[str, tuple] = {}  # {species: (A,B,C)}
    selection_report: dict = {'mode': str(getattr(config, 'selection', 'optimal')),
                              'gases': {}}
    pooled_classes: dict[str, dict] = {}  # {species: {class pooled: class it went into}}

    # Nyquist sanity checks (Part C).
    fs_hz = getattr(config, 'sampling_frequency', None)
    _hfn_msg = _hfn_at_nyquist_warning(config.hfn_fmin, fs_hz)
    if _hfn_msg:
        logger.warning(_hfn_msg)

    for ge in gases:
        gas = ge.species
        # Check that the required spectrum column exists
        if config.tf_source == 'csa':
            check_col = column_map.get(f'Co_w_{gas}')
        else:
            check_col = column_map.get(f'S_{gas}')
        if check_col is None:
            logger.info("No spectrum column mapped for '%s'; skipping.", gas)
            continue

        logger.info("Accumulating ensembles for %s (tf_source=%s, sorbing=%s)...",
                     gas, config.tf_source, ge.sorbing)
        sel_out: dict = {}
        pooled: dict = {}
        ensembles = accumulate_ensembles(
            spectra_df, summary_df, gas, config, column_map,
            sorbing=ge.sorbing, selection_out=sel_out, merged_rows=merged_rows,
            slot_out=(slot_verdicts.setdefault(gas, {})
                      if slot_verdicts is not None else None),
            spectra_out=(slot_spectra.setdefault(gas, {})
                         if slot_spectra is not None else None),
            pooled_out=pooled,
        )
        selection_report['gases'][gas] = sel_out
        if pooled:
            pooled_classes[gas] = pooled

        # A configured species (its spectrum column exists) that ends with zero
        # accepted half-hours gets no fit, recorded in the selection report
        # with its reasons (fluxit-205). What follows is the caller's: an
        # assessment asked for on its own refuses, in one line
        # (refuse_gases_without_half_hours); a run's own goes on, the gas's
        # flux uncorrected (`no_fc`) with a warning (Grey, fluxit-147).
        # Raising here killed a whole run with a traceback and no output.
        if sel_out.get('n_accepted', None) == 0:
            logger.info("Spectral assessment: no accepted half-hour for %s: %s; no fit.",
                        gas.upper(), selection_counts(sel_out.get('reasons', {})))
            continue

        if not ensembles:
            logger.warning("No valid ensembles for %s.", gas)
            continue

        f_range = _gas_fit_range(gas, config)
        gas_tf_params: dict[Hashable, TFParams] = {}
        tau_seeds = (_psa_tau_seeds(spectra_df, summary_df, gas, config, column_map,
                                    ge.sorbing, merged_rows=merged_rows)
                     if config.fitting_method == 'h_hp' else {})

        for cls, ens in ensembles.items():
            logger.info("  Fitting TF for %s class %s (%d max samples)...",
                        gas, cls, int(np.max(ens['count'])))
            bc = ens.get('bin_counts') if config.unbin else None
            tp, fmax_eff = fit_iir_tf(
                ens['f_bins'], ens['gas_spec'], ens['ref_spec'],
                f_range, config.hf_noise_method, config.fitting_method,
                config.hfn_fmin, bc, adaptive_fmax=config.adaptive_fmax,
                tau_seed=_seed_for(tau_seeds, cls),
            )
            if tp is not None:
                tf_params[(gas, cls)] = tp
                gas_tf_params[cls] = tp
                logger.info("    fc = %.4f Hz, Fn = %.4f", tp.fc, tp.Fn)
                # A railed fit (fc pinned to a bound or >= Nyquist) never
                # constrained fc: flag it so downstream applies no HF band-pass
                # correction and labels the slot 'unresolved' rather than
                # emitting a fake ~1.0 'direct'/'ibrom' factor.
                _classify_railed_fc(tp, ens['f_bins'], ens['gas_spec'],
                                    ens['ref_spec'], f_range, fs_hz)
                if tp.unresolved:
                    logger.warning(
                        "    %s class %s: fit did not constrain fc "
                        "(fc=%.4g Hz%s) — marking unresolved [%s]; no HF "
                        "correction will be applied.",
                        gas, cls, tp.fc,
                        f", Nyquist={fs_hz / 2:.4g} Hz" if fs_hz else "",
                        tp.rolloff_diag or "roll-off diagnostic unavailable")
            else:
                logger.warning("    Fit failed for %s class %s.", gas, cls)

            if ensemble_rows is not None:
                # Persist the exact ensemble used by the fit so downstream
                # tools (and EP↔FluxIT comparisons) can reproduce the curve
                # without re-deriving slot QC from spectra.parquet.
                ensemble_rows.append({
                    'gas': gas,
                    'class': str(cls),
                    'n_slots': int(np.max(ens['count'])) if len(ens['count']) else 0,
                    'fc': float(tp.fc) if tp is not None else float('nan'),
                    'Fn': float(tp.Fn) if tp is not None else float('nan'),
                    'b': (float(tp.b) if (tp is not None and tp.b is not None)
                          else float('nan')),
                    'noise_method': (tp.noise_method if tp is not None else ''),
                    'fmax_eff': (float(fmax_eff) if fmax_eff is not None
                                 else float('nan')),
                    'unresolved': bool(tp.unresolved) if tp is not None else False,
                    'rolloff_diag': (tp.rolloff_diag if tp is not None else None),
                    'tf_model': tp.tf_model if tp is not None else '',
                    'f_bins': np.asarray(ens['f_bins'], dtype=float).tolist(),
                    'bin_counts': (np.asarray(ens['bin_counts'], dtype=int).tolist()
                                   if ens.get('bin_counts') is not None else None),
                    'gas_spec': np.asarray(ens['gas_spec'], dtype=float).tolist(),
                    'ref_spec': np.asarray(ens['ref_spec'], dtype=float).tolist(),
                    'count': np.asarray(ens['count'], dtype=int).tolist(),
                })

        # Sorbing species: fit fc(RH) model
        if ge.sorbing and gas_tf_params:
            is_open = column_map.get(f'path_type_{gas}', 'closed') == 'open'
            class_n = {int(cls): int(ens.get('n_intervals',
                                             int(np.max(ens['count'])) if len(ens['count']) else 0))
                       for cls, ens in ensembles.items()}
            fc_model = fit_h2o_fc_vs_rh(gas_tf_params, is_open_path=is_open,
                                        config=config, class_n=class_n)
            if fc_model is not None:
                sorbing_fc_models[gas] = fc_model
                logger.info("  %s", describe_fc_rh(gas, fc_model))
                logger.debug("  %s fc(RH) model [%s]: fc = exp(%.4g·x² + %.4g·x + %.4g), "
                            "x = RH%s", gas.upper(), config.fc_rh_fit,
                            fc_model.A, fc_model.B, fc_model.C,
                            "/100" if fc_model.rh_scale == "fraction" else " %%")

        # Back-fill sparse classes ('eddypro' selection only), after the fc(RH)
        # regression so carried values never enter the fit. Flagged carried.
        if str(getattr(config, 'selection', 'optimal')).lower() == 'eddypro':
            expected = (list(config.rh_bins) if ge.sorbing
                        else sorted(set(config.month_class_map.values())))
            nfill = _backfill_sparse_classes(tf_params, gas, expected)
            if nfill:
                logger.info("  %s: back-filled %d sparse class(es) from nearest "
                            "neighbour (flagged carried, not fitted).", gas, nfill)

    # Fit Ibrom model (always from full dataset)
    logger.info("Fitting Ibrom correction factor model...")
    ibrom_unstable, ibrom_stable = fit_ibrom_model(
        spectra_df, summary_df, config, column_map,
    )
    if ibrom_unstable:
        logger.info("  Ibrom unstable: c1=%.6f, c2=%.6f",
                     ibrom_unstable.c1, ibrom_unstable.c2)
    if ibrom_stable:
        logger.info("  Ibrom stable: c1=%.6f, c2=%.6f",
                     ibrom_stable.c1, ibrom_stable.c2)

    # Backward compat: h2o_fc_model for the common H2O case
    h2o_fc_model = sorbing_fc_models.get('h2o')

    return SpectralAssessmentResult(
        tf_params=tf_params,
        h2o_fc_model=h2o_fc_model,
        sorbing_fc_models=sorbing_fc_models if sorbing_fc_models else None,
        ibrom_stable=ibrom_stable,
        ibrom_unstable=ibrom_unstable,
        config=config,
        classification_mode='static',
        selection_report=selection_report,
        pooled_classes=pooled_classes or None,
    )


def _assess_rolling(
    spectra_df, summary_df, config, column_map, gases,
) -> SpectralAssessmentResult:
    """Phase B rolling-window assessment."""
    tf_params: dict[tuple[str, Hashable], TFParams] = {}
    # {species: {period: FcRhModel}}: each sorbing gas keeps its own models.
    sorbing_fc_periods: dict[str, dict[str, FcRhModel]] = {}
    period_timestamps: list[str] = []

    # Same Nyquist reference as the fixed-class path, so the roll-off diagnostic
    # a railed fit records is identical whichever mode the site was run in.
    fs_hz = getattr(config, 'sampling_frequency', None)

    for ge in gases:
        gas = ge.species
        if config.tf_source == 'csa':
            check_col = column_map.get(f'Co_w_{gas}')
        else:
            check_col = column_map.get(f'S_{gas}')
        if check_col is None:
            continue

        logger.info("Rolling assessment for %s (window=%dd, step=%dd, sorbing=%s)...",
                     gas, config.window_days, config.step_days, ge.sorbing)
        rolling = accumulate_ensembles_rolling(
            spectra_df, summary_df, gas, config, column_map,
            sorbing=ge.sorbing,
        )

        if not rolling:
            logger.warning("No valid rolling windows for %s.", gas)
            continue

        f_range = _gas_fit_range(gas, config)
        # The cospectral fit's seeds: the same windows on the power spectra.
        psa_cfg = _psa_config(config)
        psa_rolling = (accumulate_ensembles_rolling(
            spectra_df, summary_df, gas, psa_cfg, column_map,
            sorbing=ge.sorbing) if config.fitting_method == 'h_hp' else {})

        for period_key, period_data in rolling.items():
            if period_key not in period_timestamps:
                period_timestamps.append(period_key)
            seeds = _rolling_psa_seeds(psa_rolling.get(period_key), f_range, psa_cfg)

            if ge.sorbing and 'rh_ensembles' in period_data:
                # Fit per-RH-bin within this window, then fc(RH) model
                rh_ens = period_data['rh_ensembles']
                rh_tf: dict[Hashable, TFParams] = {}
                for rh_cls, ens in rh_ens.items():
                    bc = ens.get('bin_counts') if config.unbin else None
                    tp, _fmax_eff = fit_iir_tf(
                        ens['f_bins'], ens['gas_spec'], ens['ref_spec'],
                        f_range, config.hf_noise_method, config.fitting_method,
                        bin_counts=bc,
                        adaptive_fmax=config.adaptive_fmax,
                        tau_seed=_seed_for(seeds, rh_cls),
                    )
                    if tp is not None:
                        _classify_railed_fc(tp, ens['f_bins'], ens['gas_spec'],
                                            ens['ref_spec'], f_range, fs_hz)
                        tf_params[(gas, f"{period_key}_rh{rh_cls}")] = tp
                        rh_tf[rh_cls] = tp

                if rh_tf:
                    is_open = column_map.get(f'path_type_{gas}', 'closed') == 'open'
                    fc_model = fit_h2o_fc_vs_rh(rh_tf, is_open_path=is_open,
                                               config=config)
                    if fc_model is not None:
                        sorbing_fc_periods.setdefault(gas, {})[period_key] = fc_model
            else:
                # Non-sorbing or sorbing pooled: single ensemble per window
                ens = period_data
                if 'gas_spec' not in ens:
                    continue
                bc = ens.get('bin_counts') if config.unbin else None
                tp, _fmax_eff = fit_iir_tf(
                    ens['f_bins'], ens['gas_spec'], ens['ref_spec'],
                    f_range, config.hf_noise_method, config.fitting_method,
                    bin_counts=bc,
                    adaptive_fmax=config.adaptive_fmax,
                    tau_seed=seeds.get(None),
                )
                if tp is not None:
                    _classify_railed_fc(tp, ens['f_bins'], ens['gas_spec'],
                                        ens['ref_spec'], f_range, fs_hz)
                    tf_params[(gas, period_key)] = tp
                    logger.info("  %s period %s: fc=%.4f Hz", gas, period_key, tp.fc)

    period_timestamps.sort()

    # Ibrom model: fitted once globally
    logger.info("Fitting Ibrom correction factor model (global)...")
    ibrom_unstable, ibrom_stable = fit_ibrom_model(
        spectra_df, summary_df, config, column_map,
    )

    # H2O's entry also goes out as ``h2o_fc_periods``, the key a file written
    # before the per-gas map carries; the correction reads the map first.
    h2o_fc_periods = sorbing_fc_periods.get('h2o') or None

    return SpectralAssessmentResult(
        tf_params=tf_params,
        h2o_fc_model=None,
        ibrom_stable=ibrom_stable,
        ibrom_unstable=ibrom_unstable,
        config=config,
        sorbing_fc_models=None,  # per-period, not per-class in rolling mode
        classification_mode='rolling',
        period_timestamps=period_timestamps,
        h2o_fc_periods=h2o_fc_periods,
        sorbing_fc_periods=sorbing_fc_periods or None,
    )
