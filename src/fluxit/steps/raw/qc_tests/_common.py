"""Shared helpers for the QC test battery.

Each individual test module imports from here. Keeps Qn, flux-pair
resolution, repeat handling, and the variable-list discovery in one place.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from fluxit.columns import resolve_column
from fluxit.kernels import PURE_PYTHON_ENV, fallback_warning, pure_python
from fluxit.species import parse_species_form, species_names

# The exact Qn kernel. `_qn.pyx` (compiled by setup.py when the package is
# installed) selects the k-th pairwise difference by sampled brackets
# (fluxit-191), about 6x faster than its Croux–Rousseeuw reference
# `qn_raw_cr` — statsmodels' code with an in-place weighted median and 64-bit
# counters (docs/evidence/2026-09-11-qn-r-vs-python.md) — and equal to it bit
# for bit; safe at any n. Without a C compiler the install still works, on
# `_qn_np.qn_raw_np`, the same algorithm in vectorised NumPy and the same
# value at every n (fluxit-281), with a warning.
try:
    if pure_python():
        raise ImportError(PURE_PYTHON_ENV)
    from fluxit.steps.raw.qc_tests._qn import qn_raw as _qn_raw
    QN_KERNEL = "fluxit"
except ImportError:  # installed without a C compiler
    from fluxit.steps.raw.qc_tests._qn_np import qn_raw_np as _qn_raw

    QN_KERNEL = "numpy"
    logging.getLogger("fluxit").warning(fallback_warning(
        "fluxit.steps.raw.qc_tests._qn",
        "Qn runs on its NumPy version (about 3x slower)"))


# Default IPT variable bases — matches R's qcStat which iterates over
# u, v, w, ts, co2, h2o.
DEFAULT_IPT_BASES = ["U", "V", "W", "T_SONIC"]

# FluxIT flux symbols (R uses H, Fc, LE, TAU; fluxit uppercases Fc → FC).
# Used as prefixes for per-flux output keys. The scalar fluxes present in a
# given run come from the species actually in the frame -- see
# ``flux_symbol_for`` and ``flux_pairs`` -- so this tuple is only the fixed
# part: sensible heat and momentum, which exist wherever a sonic does.
FLUX_NAMES = ("H", "FC", "LE", "TAU")

#: Flux symbols that are not simply "F" + the species label. CO2's is FLUXNET's
#: FC; water's is LE inside the QC framework, because the QC battery names the
#: latent-heat flux rather than the water flux (``output_fluxnet`` maps LE back
#: to FH2O at the boundary).
_FLUX_SYMBOL_OVERRIDES = {"CO2": "FC", "H2O": "LE"}


def flux_symbol_for(species: str) -> str:
    """The QC framework's flux symbol for a species, e.g. CH4 → FCH4."""
    sp = (species or "").upper()
    return _FLUX_SYMBOL_OVERRIDES.get(sp, f"F{sp}")


# ────────────────────────────── Array helpers ─────────────────────────────

def as_float_array(series: pd.Series | np.ndarray) -> np.ndarray:
    """Numeric float array with non-numeric coerced to NaN."""
    if isinstance(series, np.ndarray):
        return series.astype(float, copy=False)
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


# robustbase::Qn small-sample corrections for n = 2..12 (Qn source, R).
_QN_SMALL_N_CORR = (0.399356, 0.99365, 0.51321, 0.84401, 0.6122,
                    0.85877, 0.66993, 0.87344, 0.72014, 0.88906, 0.75743)


def qn_rb(arr: np.ndarray) -> float:
    """robustbase::Qn (R) with default arguments, ported exactly.

    Qn = 2.21914 × k-th order statistic of {|x_i − x_j| : i < j},
    k = choose(n%/%2 + 1, 2), with robustbase's finite-sample correction:
    a lookup table for n ≤ 12 and ``r / Qn.finite.c(n)`` for n > 12 where
        Qn.finite.c(n) = (1.60188 + (-2.1284 - 5.172/n)/n)/n + 1   (n odd)
                       = (3.67561 + (1.9654 + (6.987 - 77/n)/n)/n)/n + 1 (even)

    The raw order statistic comes from the compiled kernel ``_qn.pyx``, or
    from its NumPy version ``_qn_np.qn_raw_np`` when the extension is not
    built; ``QN_KERNEL`` says which one is in use. (statsmodels'
    ``qn_scale`` applies its own constant and correction, which differ from
    robustbase's: never a substitute here.)
    """
    n = int(arr.size)
    if n == 0:
        return float("nan")
    if n == 1:
        return 0.0
    raw = float(_qn_raw(np.ascontiguousarray(arr, dtype=np.float64)))
    r = 2.21914 * raw
    if n <= 12:
        return r * _QN_SMALL_N_CORR[n - 2]
    if n % 2:
        corr = (1.60188 + (-2.1284 - 5.172 / n) / n) / n + 1.0
    else:
        corr = (3.67561 + (1.9654 + (6.987 - 77.0 / n) / n) / n) / n + 1.0
    return r / corr


def mad_scale(arr: np.ndarray) -> float:
    """Gaussian-consistent MAD: 1.4826 × median(|x − median(x)|).

    50 % breakdown but only 37 % Gaussian efficiency (vs Qn's 82 %), and it
    presumes a symmetric distribution — kept as the reference point every
    reviewer will ask about, not as a recommended substitute for Qn.
    """
    if arr.size == 0:
        return float("nan")
    m = np.median(arr)
    return 1.482602218505602 * float(np.median(np.abs(arr - m)))


# qnorm(3/4): raw MAD of a Gaussian = sigma * _QNORM34.
_QNORM34 = 0.6744897501960817


def _erho_gauss(b: float) -> float:
    """E[min(Z², b²)] for Z ~ N(0,1) — robustbase's ``Erho``."""
    from scipy.stats import norm
    return float(2.0 * ((1.0 - b * b) * norm.cdf(b) - b * norm.pdf(b) + b * b)
                 - 1.0)


# Gaussian-consistency divisor for tau_scale with c2 = 3 (robustbase's
# ``Es2(c2) = Erho(c2 * qnorm(3/4))``), precomputed so the hot path does not
# touch scipy. Verified against _erho_gauss and by Monte Carlo.
_TAU_ES2_C3 = 0.9247153921761315


def tau_scale(arr: np.ndarray, c1: float = 4.5, c2: float = 3.0) -> float:
    """Yohai–Zamar τ-scale — ``robustbase::scaleTau2`` with its defaults.

    The standard cheap alternative to Qn: 50 % breakdown inherited from the
    starting MAD, ~95 % Gaussian efficiency from the reweighting step
    (Maronna & Zamar 2002, who recommend it as the default dispersion
    estimate precisely because Qn is expensive), computed in a handful of
    O(n) passes.

        s₀ = median(|x − med x|)                       (raw MAD)
        w  = (1 − ((x − med x)/(c₁ s₀))²)²  clipped at 0   → μ = Σwx/Σw
        τ² = s₀² · (1/n) Σ min(((x − μ)/s₀)², c₂²) / Es2(c₂)

    where Es2 makes it consistent for σ at the Gaussian.
    """
    n = int(arr.size)
    if n == 0:
        return float("nan")
    med = np.median(arr)
    absdev = np.abs(arr - med)
    sigma0 = float(np.median(absdev))
    if sigma0 <= 0.0:
        return 0.0
    u = absdev / (sigma0 * c1)
    w = 1.0 - u * u
    w = np.square((np.abs(w) + w) / 2.0)
    sw = float(np.sum(w))
    mu = float(np.sum(arr * w) / sw) if sw > 0 else med
    x2 = np.square((arr - mu) / sigma0)
    rho = np.minimum(x2, c2 * c2)
    if c2 == 3.0:
        es2 = _TAU_ES2_C3
    else:
        es2 = _erho_gauss(c2 * _QNORM34)
    return sigma0 * float(np.sqrt(np.sum(rho) / (n * es2)))


def qn_decimated(arr: np.ndarray, stride: int = 8) -> float:
    """Exact Qn on every ``stride``-th sample — same estimand, noisier.

    For high-rate EC data the information loss is far smaller than iid
    intuition suggests: at 20 Hz neighbouring samples are strongly
    autocorrelated, so the effective sample size is well below n to begin
    with, and decimation moves the sample *toward* the iid setting the
    estimator's theory assumes. Deterministic (no RNG) so runs reproduce.
    """
    if arr.size <= stride:
        return qn_rb(arr)
    return qn_rb(np.ascontiguousarray(arr[::stride]))


# The scale estimator behind HF5/HF10 and HD5/HD10. "qn" is the Vitale et al. 2020 /
# RFlux behaviour and the default; the alternatives exist for the estimator
# study (docs/evidence/2026-09-06-qn-study.md) and for sites where Qn's cost dominates the pipeline.
# Changing this changes QC *flag* statistics only — no data value is touched —
# but any published comparison against RFlux assumes "qn".
#: ``raw.run_qc_tests.scale_estimator`` unset.
DEFAULT_SCALE_ESTIMATOR = "qn"

SCALE_ESTIMATORS = {
    "qn": qn_rb,
    "tau": tau_scale,
    "qn_dec8": qn_decimated,
    "mad": mad_scale,
}


def scale_method(cfg) -> str:
    """Resolve ``raw.run_qc_tests.scale_estimator`` (default ``qn``)."""
    raw = cfg.get("raw.run_qc_tests.scale_estimator")
    method = str(raw or DEFAULT_SCALE_ESTIMATOR).strip().lower()
    if method not in SCALE_ESTIMATORS:
        import logging
        logging.getLogger("fluxit").warning(
            "Unknown scale_estimator '%s'; using 'qn'. Valid: %s",
            raw, ", ".join(sorted(SCALE_ESTIMATORS)))
        return DEFAULT_SCALE_ESTIMATOR
    return method


def scale_clamped(arr: np.ndarray, floor: float = 0.01,
                  method: str = DEFAULT_SCALE_ESTIMATOR) -> float:
    """R's `max(0.01, Qn(na.omit(...)))`, with a pluggable estimator.

    NaNs are dropped first. `floor` defaults to R's literal 0.01 (raw input
    units); for fluxit columns in canonical SI prefer ``qn_floor_for(col)``.
    """
    finite = arr[np.isfinite(arr)]
    if finite.size < 2:
        return float("nan")
    return float(max(floor, SCALE_ESTIMATORS[method](finite)))


def qn_clamped(arr: np.ndarray, floor: float = 0.01) -> float:
    """R's `max(0.01, Qn(na.omit(...)))`. NaNs are dropped first."""
    return scale_clamped(arr, floor=floor, method="qn")


def _minus_nanmean(arr: np.ndarray) -> np.ndarray:
    """``arr - np.nanmean(arr)`` without numpy's "Mean of empty slice"
    RuntimeWarning, whose source line otherwise lands in the run log
    (fluxit-192): an empty or all-NaN ``arr`` gives what that expression
    gives -- NaN everywhere, in ``arr``'s float dtype (float64 for an
    integer one)."""
    if np.isnan(arr).all():
        nan = arr.dtype.type(np.nan) if np.issubdtype(arr.dtype, np.inexact) else np.nan
        return arr - nan
    return arr - np.nanmean(arr)


def detrend_or_centre(arr: np.ndarray, do_detrend: bool) -> np.ndarray:
    """R's `inst_prob_test` flucts:
        if detrend == FALSE: x - mean(x, na.rm=TRUE)
        if detrend == TRUE:  pracma::detrend(na.omit(na.approx(x)))
    Default in qcStat is detrend=FALSE (centred only).
    """
    if not do_detrend:
        return _minus_nanmean(arr)
    mask = np.isfinite(arr)
    if mask.sum() < 2:
        return _minus_nanmean(arr)
    t = np.arange(arr.size, dtype=float)
    coeff = np.polyfit(t[mask], arr[mask], 1)
    trend = coeff[0] * t + coeff[1]
    return arr - trend


def replace_repeats(arr: np.ndarray, tol: float = 1e-3) -> np.ndarray:
    """R's `replace(x, which(abs(diff(x))<1e-3)+1, NA)`.

    For each pair (x[i-1], x[i]) with |x[i]-x[i-1]| **strictly** below tol
    (R uses `<`, not `<=` — for instrument-quantized data whose deltas sit
    exactly at the tolerance, the distinction matters), set x[i] to NaN.
    Used by IPT.KID and IPT.HD* to flag exact-zero (or near-zero) diffs as
    "frozen samples" before recomputing diffs / scale.
    """
    if arr.size < 2:
        return arr.astype(float, copy=True)
    out = arr.astype(float, copy=True)
    diff = np.abs(np.diff(out))
    rep_idx = np.where(diff < tol)[0] + 1
    out[rep_idx] = np.nan
    return out


# RFlux's `inst_prob_test.R` hardcodes `abs(diff(x)) < 10^-3` as the
# "this is a frozen-sample repeat" threshold, sized for raw EC-instrument
# resolution: 1e-3 µmol/mol for CO2, 1e-3 mmol/mol for H2O, 1e-3 K for
# sonic T, 1e-3 m/s for wind. FluxIT harmonises to SI at ingest, so the
# tolerance is 1e-3 of the unit the instrument reports in, expressed in SI.
#
# That unit is a property of the QUANTITY, not of the species, which is why
# this is keyed by the variable type the taxonomy returns rather than by a
# list of names. Keying it by name covered CO2, H2O, CH4 and N2O in two
# forms and silently gave everything else -- every molar-density column, so
# every open-path site, and every gas past the first four -- a tolerance of
# 1e-3 mol/mol, which pins the scale estimate and masks every spike.
#
# The values below reproduce the previous table exactly for the four species
# it covered, so the RFlux parity in tests/e2e/qc_compare is unchanged.
# Written out as the SI tolerance itself, not as 1e-3 times a unit factor:
# the product 1e-3 * 1e-3 is one ulp off 1e-6 in binary, which would move a
# knife-edge QC count away from the R reference for no reason.
logger = logging.getLogger("fluxit")

_REPEAT_TOL_BY_TYPE: dict[str, float] = {
    "co2_concentration": 1e-9,    # 1e-3 of a µmol/mol
    "h2o_concentration": 1e-6,    # 1e-3 of a mmol/mol
    "gas_concentration": 1e-12,   # 1e-3 of a nmol/mol, every other gas
    "gas_density":       1e-6,    # 1e-3 of a mmol/m³: CO2 and H2O
    "trace_gas_density": 1e-9,    # 1e-3 of a µmol/m³, every other gas
    "gas_mass_ratio":    1e-9,    # 1e-3 of a µg/g
    "gas_mass_density":  1e-9,    # 1e-3 of a µg/m³
    "temperature":       1e-3,    # 1e-3 K
    "velocity":          1e-3,    # 1e-3 m/s
    "pressure":          1e-3,    # 1e-3 Pa
}


#: Columns already reported as having no defined resolution, so a site with
#: an undeclared variable gets one line per column rather than one per slot.
_UNSCALED_WARNED: set[str] = set()


def warn_unscaled_once(col: str, what: str) -> None:
    """Report, once per column, that a scale-dependent test cannot run."""
    if col in _UNSCALED_WARNED:
        return
    _UNSCALED_WARNED.add(col)
    logger.warning(
        "%s: no instrument resolution is defined for the variable type of "
        "'%s', so %s is not computed for it. Declare the variable in the "
        "taxonomy, or the gas in species.ini, to enable it.",
        "qc", col, what)


def repeat_tol_for(col: str) -> float | None:
    """Scale-aware repeat tolerance for a column, or None if undecidable.

    None means the column's quantity is not one this scale is defined for;
    the caller must skip the test rather than substitute a number. See
    ``_REPEAT_TOL_BY_TYPE``.

    A molar density is split the way the mixing ratio is: a species that
    carries its own concentration type in species.ini (CO2, H2O: percent-
    level or hundreds of ppm, mmol/m³ apart) keeps 1e-3 mmol/m³; every other
    gas, which has the default ``gas_concentration``, takes 1e-3 µmol/m³, as
    its mixing ratio takes 1e-3 nmol/mol rather than CO2's 1e-3 µmol/mol.
    One tolerance for every density was sized for CO2: an LI-7700's CH4 moves
    about 1e-4 mmol/m³ from one 10 Hz sample to the next, so nearly every
    sample read as a repeat, HD5/HD10 had too few differences to run, and
    the floor of the scale masked every spike (fluxit-270).
    """
    from fluxit.variables_taxonomy import get_var_type
    base = col.split("@", 1)[0]
    vtype = get_var_type(base)
    if vtype == "gas_density":
        species, _form = parse_species_form(base)
        rec = _species_registry().get(species or "", {})
        if rec.get("concentration_type", "gas_concentration") == "gas_concentration":
            vtype = "trace_gas_density"
    return _REPEAT_TOL_BY_TYPE.get(vtype)


def _species_registry() -> dict:
    from fluxit.species import load_species_registry
    return load_species_registry()


def qn_floor_for(col: str) -> float | None:
    """SI-scaled equivalent of R's `max(0.01, Qn(...))` floor, or None.

    R's hardcoded 0.01 is in raw input units, ten times its repeat
    tolerance, so the two scale together.
    """
    tol = repeat_tol_for(col)
    return None if tol is None else 10.0 * tol


def expected_n(d: pd.DataFrame, md: dict | None = None,
               cfg=None) -> tuple[float, int, int]:
    """R: N = HZ * slot_seconds, delta = N - n. Returns (HZ, N, delta).

    RFlux's own version reads ``HZ in {10, 20}`` off the record length and
    assumes half-hour slots, because its input was always one or the other.
    FluxIT knows both: the frequency is declared per instrument and resolved
    by ``metadata.resolve_sampling_frequency``, and the slot length is a
    config knob. Guessing instead made a 50 Hz site report gap durations 2.5x
    too long, and a 15-minute slot fail the missing-record test on every slot.

    Falls back to the row-count guess only when neither is resolvable, and
    says so once.
    """
    n = len(d)
    hz = None
    if md is not None:
        try:
            from fluxit.metadata import resolve_sampling_frequency
            hz = float(resolve_sampling_frequency(md, d)) or None
        except Exception:                                    # noqa: BLE001
            hz = None
    slot_seconds = None
    if cfg is not None:
        try:
            slot_seconds = float(cfg.get("_slot_seconds") or 0) or None
        except Exception:                                    # noqa: BLE001
            slot_seconds = None
    if hz is None or slot_seconds is None:
        _warn_expected_n_guess(hz is None, slot_seconds is None)
        if hz is None:
            hz = 20.0 if n > 19000 else 10.0
        if slot_seconds is None:
            slot_seconds = 1800.0
    N = max(int(round(hz * slot_seconds)), n)
    delta = max(N - n, 0)
    return hz, N, delta


_EXPECTED_N_WARNED = False


def _warn_expected_n_guess(no_hz: bool, no_slot: bool) -> None:
    global _EXPECTED_N_WARNED
    if _EXPECTED_N_WARNED:
        return
    _EXPECTED_N_WARNED = True
    missing = " and ".join(
        x for x in (("sampling frequency" if no_hz else ""),
                    ("slot length" if no_slot else "")) if x)
    logger.warning(
        "qc: %s could not be resolved, so the expected record count falls "
        "back to RFlux's guess (20 Hz above 19 000 rows, else 10; 30-minute "
        "slots). Gap-based tests will be wrong on any other configuration.",
        missing)


def longest_na_run(mask: np.ndarray) -> int:
    """Length of the longest contiguous run of True in `mask` (matches
    `imputeTS::statsNA(x, ...)$longest_na_gap`).
    """
    m = np.asarray(mask, dtype=bool).ravel()
    if m.size == 0 or not m.any():
        return 0
    # Run boundaries from the differences of the 0/1 mask padded with 0s:
    # +1 where a run starts, -1 one past where it ends.
    edges = np.diff(np.concatenate(([0], m.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return int((ends - starts).max())


# ────────────────────────────── Column helpers ────────────────────────────

def _form_bases(d: pd.DataFrame, prefer: tuple[str, ...] = ("MR", "MF", "MD"),
                md: dict | None = None) -> list[str]:
    """Return one base per gas species.

    R's qcStat hardcodes CO2 and H2O. FluxIT generalises by iterating
    over species-form bases that survived `convert_gas_mf_to_mr` etc.
    Without ``md`` the preference is MR over MF over MD. With it, the form
    the flux is computed from (``instruments.flux_form_order``): an open-path
    analyser's molar density, not the mixing ratio it may also log, whose
    QC would otherwise flag a flux that was never computed from it.
    """
    by_species: dict[str, dict[str, str]] = {}
    handle_of: dict[str, str] = {}
    for col in d.columns:
        base, _, handle = col.partition("@")
        species, form = parse_species_form(base)
        if not species or not form:
            continue
        by_species.setdefault(species, {}).setdefault(form, base)
        handle_of.setdefault(species, handle)
    out: list[str] = []
    for species, forms in by_species.items():
        order = prefer
        if md is not None:
            from fluxit.instruments import flux_form_order
            order = tuple(f for f in flux_form_order(md, handle_of[species])
                          if f in prefer)
        for tag in order:
            if tag in forms:
                out.append(forms[tag])
                break
    return out


def resolve_sonic_col(d: pd.DataFrame, base: str) -> str | None:
    sonic_cols = d.attrs.get("_sonic_cols", {}) or {}
    col = sonic_cols.get(base)
    if col and col in d.columns:
        return col
    return resolve_column(d, base)


def iter_ipt_columns(cfg, d: pd.DataFrame, md: dict | None = None) -> list[str]:
    """Variables to run the IPT battery on. Default = wind/temperature
    sonic columns + one column per gas species (the form its flux uses)."""
    raw = cfg.get("raw.run_qc_tests.ipt.columns")
    if raw:
        bases = [c.strip() for c in str(raw).split(",") if c.strip()]
    else:
        bases = list(DEFAULT_IPT_BASES) + _form_bases(d, md=md)
    cols: list[str] = []
    seen: set[str] = set()
    for base in bases:
        col = resolve_sonic_col(d, base)
        if col and col in d.columns and col not in seen:
            cols.append(col)
            seen.add(col)
    return cols


def primary_scalar_for_species(d: pd.DataFrame, species: str,
                               md: dict | None = None) -> str | None:
    """Pick one column for a species: the form its flux uses when ``md`` is
    given, else MR > MF > MD."""
    bases = _form_bases(d, prefer=("MR", "MF", "MD"), md=md)
    for base in bases:
        if base.startswith(f"{species}_"):
            return resolve_column(d, base)
    return None


def flux_pairs(cfg, d: pd.DataFrame,
               md: dict | None = None) -> dict[str, list[tuple[str, str]]]:
    """Map flux symbol → list of (W_col, scalar_col) pairs.

        H     = (W, T_SONIC)
        FC    = (W, CO2)            # uppercase (R writes Fc)
        LE    = (W, H2O)            # the QC framework names the heat flux
        F<X>  = (W, X)              # every other declared species present
        TAU = (W, U), (W, V)        # max() over the two
    """
    w = resolve_sonic_col(d, "W")
    if not w:
        return {}
    pairs: dict[str, list[tuple[str, str]]] = {}

    ts = resolve_sonic_col(d, "T_SONIC")
    if ts:
        pairs["H"] = [(w, ts)]

    # Every declared species present in the frame, not a fixed pair of them:
    # a CH4 or N2O site used to get no flux-level QC at all, which reads in
    # the output as "no problem found" rather than as "not tested".
    for species in species_names():
        col = primary_scalar_for_species(d, species, md)
        if col:
            pairs[flux_symbol_for(species)] = [(w, col)]

    u = resolve_sonic_col(d, "U")
    v = resolve_sonic_col(d, "V")
    tau_pairs: list[tuple[str, str]] = []
    if u:
        tau_pairs.append((w, u))
    if v:
        tau_pairs.append((w, v))
    if tau_pairs:
        pairs["TAU"] = tau_pairs

    return pairs
