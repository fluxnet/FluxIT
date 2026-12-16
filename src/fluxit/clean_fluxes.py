"""Flux time-series QC — Vitale et al. (2020) steps 2 + 3.

This is a **standalone post-processing tool**, deliberately separate from
the fluxit pipeline: fluxit operates on raw high-frequency data, while this
tool operates on the resulting half-hourly *flux time series*. It takes a
fluxit output CSV (which carries the per-slot QC test statistics computed
by ``raw.run_qc_tests = vitale20``) and:

1.  **Severity flagging** (Vitale et al. 2020 step 2, after RFlux ``cleanFlux``):
    thresholds each QC statistic into NoErr / ModErr / SevErr per flux
    (NEE, LE, H, TAU; the statistics of FC for NEE). SevErr fluxes are
    discarded unconditionally.

2.  **Storage** (cleanFlux ``storage = TRUE``): each SevErr-filtered flux
    named in ``storage`` gets its storage term added, and the sum is what
    step 3 cleans and the output carries. The default is NEE alone,
    NEE = FC + SC, as cleanFlux does; LE + SLE and H + SH are there to be
    asked for (``--storage NEE,LE,H``). SC is screened first as cleanFlux
    screens it (out of range, and 3·IQR outliers per half hour of day,
    interpolated); SLE and SH are added as they are. A slot whose storage
    term is missing is a gap in the sum. ``--storage none`` cleans FC, LE
    and H alone.

3.  **Flux-series spike detection** (Vitale et al. 2020 step 3): decomposes each
    flux series with the NA-tolerant STL of ``stlplus``
    (log10(x+1000), period 48, s.window=7, two post-seasonal frequency
    components 337/7, 20 robustness iterations), then tests the residuals
    per signal decile against a Laplace α-outlier region centred on the
    decile median with Qn scale (α = 0.01). A detected spike is discarded
    **only if** the slot is also flagged ModErr.

"Discarded" = flag, never deletion: per flux the output carries
``<FLUX>_DATA_FLAG`` (0 = keep, 1 = ModErr spike, 2 = SevErr/missing) and
the binary ``<FLUX>_OVERALL_FLAG`` (1 = discarded, 0 = keep), plus the full
per-test layer mirroring RFlux's cleanset export: ``<VAR>_<TEST>_FLAG`` for
every IPT variable × {HF5, HF10, HD5, HD10, AL1, DDI, DIP, KID},
``<FLUX>_{LSR,M98}_FLAG`` (NEE's own-flux stats named ``FC_*`` as in RFlux)
and ``ITC_FLAG`` — 0 clean / 1 ModErr / 2 SevErr / NaN not assessable.
The friction velocity, which a u* filter reads, is no flux of its own:
u* = (cov(u,w)² + cov(v,w)²)^¼ is made of the covariances |TAU| = ρu*² is,
so ``USTAR``, ``USTAR_UNCLEANED``, ``USTAR_DATA_FLAG`` and
``USTAR_OVERALL_FLAG`` carry TAU's data flag (2 where u* itself is missing),
and ``USTAR`` is u* where that flag is 0.
NA semantics follow cleanFlux: a slot whose inputs are missing reports NaN
("not tested"), never a clean 0; a slot that is a gap only for want of its
storage term keeps the flags of its flux, as in cleanFlux.

Every other gas the species registry declares (CH4, N2O, ...) is classed
too when the output has its flux (``FCH4``, ``FN2O``): by FMR, LGD, LSR, the
HF/HD/KID tests on w and the gas series, and ITC, each at the four fluxes'
threshold; not by stationarity (M98, Foken), the absolute limits, DDI or
DIP, and with no out-of-range limits, storage term or u* rule. Its columns
are named as the four fluxes' are (``FCH4_DATA_FLAG``, ``CH4_HF5_FLAG``,
``FCH4_LSR_FLAG`` ...), with its stuck-signal count ``FCH4_N0_STAT`` beside
them as a value; step 3 runs on it under its own guard.

With their storage LE and H are named ``LE_PLUS_SLE`` and ``H_PLUS_SH``
(``LE_PLUS_SLE``, ``LE_PLUS_SLE_UNCLEANED``, ``LE_PLUS_SLE_DATA_FLAG``
...), so the sum is never read as LE or H; without it they are LE and H.
NEE keeps its name, which FC + SC is. The storage terms used are written
beside them as ``SC``, ``SLE`` and ``SH``, masked by their flux's missing
index as cleanFlux masks SC.

Usage::

    python -m fluxit.clean_fluxes --input fluxit__SITE__...__output.csv \
        --output flux_qc_flags.csv --hz 20 [--invalid-sector CENTRE:WIDTH]...
        [--ga-diag-col COL] [--no-despike] [--storage NEE|NEE,LE,H|none]

Faithful to RFlux ``cleanFlux.R``/``despiking.R`` (variant "v1"); the R
sources are the reference for every threshold below. SC comes from the
fluxit output's ``SC`` column — the profile storage where fluxit has one,
its single-point estimate elsewhere — or, in an output written before that
column existed, from ``SC_SINGLE``; in µmol m⁻² s⁻¹, the FLUXNET profile
being the only one that writes storage. Differences from cleanFlux: LE and
H can be given their storage terms too, which cleanFlux never adds; the SC outlier
screen removes every outlier, where car >= 3.0 ignores cleanFlux's
``id.n = Inf`` and returns at most ten per side per half hour; invalid wind
sectors are static CLI arguments rather than time-varying metadata; and the
gas-analyzer diagnostic defaults to "no severity" unless ``--ga-diag-col``
names a column (fluxit filters GA diagnostics upstream on the raw data, so
GA failures already surface through FMR/LGD).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fluxit.steps.raw.qc_tests._common import qn_rb
from fluxit.steps.raw.qc_tests.itc import ITC_MODERATE_PCT, ITC_SEVERE_PCT
from fluxit.steps.raw.qc_tests.per_flux import M98_MODERATE, M98_SEVERE
from fluxit.stlplus import stlplus

logger = logging.getLogger("fluxit")

FLUXES = ("NEE", "LE", "H", "TAU")

# Flux -> fluxit per-flux STAT prefix (fluxit writes FC_*, not NEE_*).
FLUX_STAT_PREFIX = {"NEE": "FC", "LE": "LE", "H": "H", "TAU": "TAU"}

# Flux -> flux value column in the fluxit output.
FLUX_VALUE_COL = {"NEE": "FC", "LE": "LE", "H": "H", "TAU": "TAU"}

# The friction velocity: not a flux of its own here but TAU's twin, written
# with TAU's flags (see clean_fluxes).
USTAR_COL = "USTAR"

#: The quality control's phase in the run log (fluxit-208).
QC_PHASE_WORDS = "Quality control"

# Flux -> IPT variables involved (cleanFlux unions over these).
FLUX_IPT_VARS = {
    "NEE": ("W", "CO2"),
    "LE": ("W", "H2O"),
    "H": ("W", "T_SONIC"),
    "TAU": ("U", "V", "W"),
}

# IPT variable key -> candidate fluxit output column prefixes, one per gas
# measurement form; the first whose statistic holds a value is read. An open
# path writes the molar density's; a closed path may write an empty molar
# density column beside the mixing ratio it measured.
IPT_PREFIXES = {
    "U": ("U",),
    "V": ("V",),
    "W": ("W",),
    "T_SONIC": ("T_SONIC",),
    "CO2": ("CO2_MIXING_RATIO", "CO2_MOLE_FRACTION", "CO2_MOLAR_DENSITY"),
    "H2O": ("H2O_MIXING_RATIO", "H2O_MOLE_FRACTION", "H2O_MOLAR_DENSITY"),
}

# ── The other gases' fluxes (FCH4, FN2O, ...) ────────────────────────────
# Every species the registry (species.ini) declares beyond the two the four
# fluxes carry gets a class when the output has its flux column, under the
# QC battery's flux symbol (``flux_symbol_for``: CH4 -> FCH4). Its class is
# made of the tests below only, each with the threshold the four fluxes use
# for the same test (fluxit-265, Grey 27 Nov). Not its stationarity (M98,
# Foken: a CH4 or N2O flux is too often non-stationary for the test to say
# anything about the data), nor the absolute limits, the dynamic range and
# the dip test the four fluxes' variables have; no out-of-range limits, no
# storage term and no u* rule.

#: The per-flux tests of a gas flux's class (``<FLUX>_<TEST>_STAT``).
GAS_FLUX_TESTS = ("FMR", "LGD", "LSR")
#: The per-variable tests on the gas series (``<GAS>_<FORM>_<TEST>_STAT``).
GAS_IPT_TESTS = ("HF5", "HF10", "HD5", "HD10", "KID")
#: Statistics written beside a gas flux's class that classify nothing: the
#: stuck-signal count has no Vitale threshold.
GAS_FLUX_VALUES = ("N0",)

# The gas measurement forms, in the order their statistics are read (the
# same order as the four fluxes' gases in IPT_PREFIXES).
_GAS_FORMS = ("MIXING_RATIO", "MOLE_FRACTION", "MOLAR_DENSITY")


def gas_fluxes(columns) -> dict[str, str]:
    """``{flux: species}`` for the gas fluxes beyond the four in ``columns``
    (a frame's columns): each species of the registry whose flux is not FC
    or LE, by its output name (``flux_name_for``: CH4 -> FCH4), when the
    column of that name is there."""
    from fluxit.species import species_names
    from fluxit.steps.raw.qc_tests._common import flux_symbol_for
    from fluxit.variables_taxonomy import flux_name_for

    present = set(columns)
    own = set(FLUX_STAT_PREFIX.values())
    out: dict[str, str] = {}
    for sp in species_names():
        f = flux_name_for(sp)
        if flux_symbol_for(sp) not in own and f in present:
            out[f] = sp.upper()
    return out


def gas_stat_prefix(species: str) -> str:
    """The prefix of a gas flux's per-flux statistics: the QC battery's
    flux symbol (``FCH4_FMR_STAT``)."""
    from fluxit.steps.raw.qc_tests._common import flux_symbol_for
    return flux_symbol_for(species)


def ipt_prefixes(var: str) -> tuple[str, ...]:
    """A variable's candidate statistic prefixes: :data:`IPT_PREFIXES`' for
    the four fluxes' variables, ``<GAS>_<FORM>`` for any other gas."""
    if var in IPT_PREFIXES:
        return IPT_PREFIXES[var]
    return tuple(f"{var}_{form}" for form in _GAS_FORMS)


def flux_ipt_vars(flux: str, gases: dict[str, str] | None = None) -> tuple[str, ...]:
    """The variables whose per-variable tests enter ``flux``'s class: the
    table's for the four fluxes, w and the gas for a gas flux."""
    if flux in FLUX_IPT_VARS:
        return FLUX_IPT_VARS[flux]
    sp = (gases or {}).get(flux) or flux[1:]
    return ("W", sp)


def gas_flag_columns(flux: str, species: str) -> list[str]:
    """The columns :func:`clean_fluxes` writes for a gas flux, named as the
    four fluxes' are: its value, uncleaned value, data, overall, outlying,
    severe, moderate, FMR and LGD flags, the gas series' HF/HD/KID flags,
    its LSR flag and its stuck-signal count."""
    return ([flux, f"{flux}_UNCLEANED"]
            + [f"{flux}_{k}_FLAG" for k in ("DATA", "OVERALL", "OUTLYING",
                                            "SEVER", "MODER", "FMR", "LGD")]
            + [f"{species}_{t}_FLAG" for t in GAS_IPT_TESTS]
            + [f"{flux}_LSR_FLAG"]
            + [f"{flux}_{t}_STAT" for t in GAS_FLUX_VALUES])

# Out-of-range hard limits per flux (cleanFlux; W/m2, umol/m2/s, kg/m/s2).
OOR_LIMITS = {"NEE": (-100.0, 70.0), "LE": (-300.0, 1000.0),
              "H": (-300.0, 1000.0), "TAU": (-7.0, 0.1)}

# Flux -> its storage term in the fluxit output: the unsuffixed column first,
# then the single-point one, which an output written before the unsuffixed
# columns carries alone (the same number while no profile storage exists).
# TAU has no storage term.
STORAGE_COLS = {"NEE": ("SC", "SC_SINGLE"), "LE": ("SLE", "SLE_SINGLE"),
                "H": ("SH", "SH_SINGLE")}

# Flux -> the name of its storage term in this tool's output.
STORAGE_NAME = {"NEE": "SC", "LE": "SLE", "H": "SH"}

# The fluxes that get their storage term unless the caller names others:
# NEE alone, as cleanFlux adds it (storage = TRUE).
DEFAULT_STORAGE = ("NEE",)

# Flux -> the name the storage-corrected flux and its flags carry. NEE is
# FC + SC by definition; LE + SLE and H + SH have no FLUXNET name, and
# reading either as LE or H is the mistake these names are there to prevent.
STORAGE_FLUX_NAME = {"NEE": "NEE", "LE": "LE_PLUS_SLE", "H": "H_PLUS_SH",
                     "TAU": "TAU"}

# cleanFlux's screening of the CO2 storage flux (storage = TRUE): outside
# (-100, 70) umol/m2/s it is implausible, and beyond 3 IQR from the hinges
# of its half hour of day an outlier.
SC_OOR_LIMITS = (-100.0, 70.0)
STORAGE_BOXPLOT_RANGE = 3.0

# What a fluxit output writes for "no value" (the FLUXNET profile's -9999;
# -6999 is seen in the wild). A storage term is never added as a number.
MISSING_SENTINELS = (-9999.0, -6999.0)


class StorageMissingError(ValueError):
    """The input carries no storage term for a flux that needs one."""

DESPIKE_C = 1000.0          # cleanFlux: log10(ts + 1000)
DESPIKE_ALPHA = 0.01        # Laplace alpha-outlier level
DESPIKE_MIN_DAYS = 10       # N >= 48*10 required


# ─────────────────────────── helpers ─────────────────────────────────────

def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    """Column as float array; all-NaN when absent (metrics then never
    flag, matching R's `which(NA > thr)` semantics)."""
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
    return np.full(len(df), np.nan)


def _ipt_stat(df: pd.DataFrame, var: str, metric: str) -> np.ndarray:
    """The statistic of the first of ``var``'s forms that holds a value;
    else the first present (all NaN), else all NaN."""
    present = [f"{p}_{metric}_STAT" for p in ipt_prefixes(var)
               if f"{p}_{metric}_STAT" in df.columns]
    for name in present:
        x = _col(df, name)
        if np.isfinite(x).any():
            return x
    return _col(df, present[0]) if present else np.full(len(df), np.nan)


def _gt(arr: np.ndarray, thr: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return arr > thr


def _lt(arr: np.ndarray, thr: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return arr < thr


def _le(arr: np.ndarray, thr: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return arr <= thr


def _ge(arr: np.ndarray, thr: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return arr >= thr


def _between(arr: np.ndarray, lo: float, hi: float,
             lo_open: bool = True, hi_open: bool = False) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        left = arr > lo if lo_open else arr >= lo
        right = arr < hi if hi_open else arr <= hi
    return left & right


def build_regular_grid(df: pd.DataFrame, ts_col: str = "ts_label"
                       , slot_minutes: int | None = None) -> pd.DataFrame:
    """Reindex onto a continuous 30-min grid (cleanFlux merges the workset
    onto ``reg_ts``). ``ts_label`` is fluxit's slot-END label
    ``YYYYMMDD_HHMM``."""
    if ts_col not in df.columns:
        raise ValueError(f"Input is missing the '{ts_col}' column.")
    ts = pd.to_datetime(df[ts_col].astype(str), format="%Y%m%d_%H%M")
    out = df.copy()
    out.index = ts
    minutes = slot_minutes if slot_minutes else infer_slot_minutes(ts)
    full = pd.date_range(ts.min(), ts.max(), freq=f"{int(minutes)}min")
    out = out.reindex(full)
    out.index.name = "timestamp_end"
    return out


def infer_slot_minutes(ts: pd.Series | pd.DatetimeIndex) -> int:
    """Slot length in minutes, from the input's own timestamps.

    The tool reads a FluxIT output file whose slot length is a project knob,
    and used to reindex everything onto a 30-minute grid regardless: on a
    60-minute project that inserts an all-NaN row between every real one, and
    every sample-count threshold is out by a factor of two. The modal spacing
    is robust to the gaps this function exists to fill.
    """
    diffs = pd.Series(pd.to_datetime(pd.Series(ts)).sort_values().diff().dropna())
    if diffs.empty:
        logger.warning("Only one timestamp in the input; assuming 30-minute "
                       "slots.")
        return 30
    minutes = round(diffs.mode().iloc[0].total_seconds() / 60.0)
    if minutes <= 0:
        logger.warning("Could not infer the slot length from the timestamps; "
                       "assuming 30 minutes.")
        return 30
    return minutes


# ─────────────────────────── storage terms ───────────────────────────────

def _without_sentinels(x: np.ndarray) -> np.ndarray:
    """``x`` with fluxit's missing-value sentinels as NaN."""
    out = np.asarray(x, dtype=float).copy()
    out[np.isin(out, MISSING_SENTINELS)] = np.nan
    return out


def read_storage(df: pd.DataFrame, flux: str) -> tuple[np.ndarray, str] | None:
    """A flux's storage term from the input and the column it came from:
    the unsuffixed column, else the single-point one; None when neither is
    there. Missing-value sentinels read as NaN."""
    for name in STORAGE_COLS[flux]:
        if name in df.columns:
            return _without_sentinels(_col(df, name)), name
    return None


def fivenum(x: np.ndarray) -> np.ndarray:
    """Tukey's five-number summary of the finite values of ``x`` (R's
    ``stats::fivenum``): minimum, lower hinge, median, upper hinge, maximum.
    The hinges are medians of the lower and upper halves, not quantiles."""
    x = np.sort(np.asarray(x, dtype=float)[np.isfinite(x)])
    n = x.size
    if n == 0:
        return np.full(5, np.nan)
    n4 = np.floor((n + 3) / 2.0) / 2.0
    d = np.array([1.0, n4, (n + 1) / 2.0, n + 1 - n4, float(n)])
    return 0.5 * (x[np.floor(d).astype(int) - 1] + x[np.ceil(d).astype(int) - 1])


def boxplot_outliers(x: np.ndarray, groups: np.ndarray,
                     coef: float = STORAGE_BOXPLOT_RANGE) -> np.ndarray:
    """The values of ``x`` strictly beyond ``coef`` interquartile ranges
    from the hinges of their group, as R's ``boxplot.stats(coef = coef)``
    and so ``car::Boxplot(x ~ g, range = coef)`` find them. NaN is never an
    outlier.

    cleanFlux asks car for every outlier (``id.n = Inf``). car >= 3.0 no
    longer takes ``id.n`` and, ignoring it, returns at most the ten most
    extreme on each side of each group; this function returns them all, as
    cleanFlux asks.
    """
    x = np.asarray(x, dtype=float)
    out = np.zeros(x.size, dtype=bool)
    finite = np.isfinite(x)
    for g in np.unique(groups):
        idx = np.where((groups == g) & finite)[0]
        if idx.size == 0:
            continue
        stats = fivenum(x[idx])
        iqr = stats[3] - stats[1]
        v = x[idx]
        out[idx] = (v < stats[1] - coef * iqr) | (v > stats[3] + coef * iqr)
    return out


def na_approx(x: np.ndarray) -> np.ndarray:
    """Interior NaNs linearly interpolated by position, leading and
    trailing ones kept (zoo's ``na.approx(x, na.rm = FALSE)``)."""
    x = np.asarray(x, dtype=float).copy()
    finite = np.where(np.isfinite(x))[0]
    if finite.size < 2:
        return x
    inner = np.arange(finite[0], finite[-1] + 1)
    x[inner] = np.interp(inner, finite, x[finite])
    return x


def screen_storage(storage: np.ndarray, per_day: int,
                   limits: tuple[float, float] | None = SC_OOR_LIMITS
                   ) -> tuple[np.ndarray, dict[str, int]]:
    """cleanFlux's screening of a storage series before it is added
    (``storage = TRUE``, cleanFlux.R:389-394, for ``CO2str``).

    Values outside ``limits`` are set missing; then the outliers of each
    time of day (the record's position modulo ``per_day``, cleanFlux's
    ``hod <- gl(48, 1, N)``) by :func:`boxplot_outliers`; then every interior
    gap is linearly interpolated, which refills the values just removed;
    then the slots missing from the start are missing again. A value
    removed at either end of the record has nothing to interpolate from and
    stays missing.

    Returns the screened series and the counts ``{"oor", "outliers"}``.
    """
    s = np.asarray(storage, dtype=float)
    x = s.copy()
    oor = np.zeros(s.size, dtype=bool)
    if limits is not None:
        lo, hi = limits
        oor = _gt(x, hi) | _lt(x, lo)
        x[oor] = np.nan
    outl = boxplot_outliers(x, np.arange(s.size) % per_day)
    x[outl] = np.nan
    x = na_approx(x)
    x[~np.isfinite(s)] = np.nan
    return x, {"oor": int(oor.sum()), "outliers": int(outl.sum())}


def storage_fluxes(storage) -> tuple[str, ...]:
    """The fluxes named in ``storage``, in the order of :data:`FLUXES`;
    refuses a name that has no storage term (TAU, or a typo). A string is
    one name or a comma-separated list."""
    if isinstance(storage, str):
        storage = [s for s in storage.split(",") if s.strip()]
    asked = {str(f).strip().upper() for f in storage}
    unknown = sorted(asked - set(STORAGE_COLS))
    if unknown:
        raise ValueError(
            f"No storage term for {', '.join(unknown)}: storage is added to "
            f"{', '.join(STORAGE_COLS)} only.")
    return tuple(f for f in FLUXES if f in asked)


def storage_terms(df: pd.DataFrame, per_day: int,
                  fluxes=DEFAULT_STORAGE
                  ) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """The storage term each flux in ``fluxes`` is corrected with, by flux,
    and for each the column it was read from and what the screening removed.

    NEE's is screened as cleanFlux screens it (:func:`screen_storage`); LE's
    and H's are taken as they are, cleanFlux having no storage path for them
    to follow. Refuses when the input carries none for a flux it is asked
    for.
    """
    terms: dict[str, np.ndarray] = {}
    report: dict[str, dict] = {}
    for f in storage_fluxes(fluxes):
        columns = STORAGE_COLS[f]
        found = read_storage(df, f)
        if found is None:
            names = " or ".join(columns)
            raise StorageMissingError(
                f"The input has no storage term for {f} ({names}). fluxit "
                "writes them under the FLUXNET output profile; to clean the "
                "fluxes without their storage, run with --storage none.")
        x, name = found
        counts = {"oor": 0, "outliers": 0}
        if f == "NEE":
            x, counts = screen_storage(x, per_day)
            logger.info("%s: storage from %s; screening removed %d out of "
                        "range and %d outliers, interpolated.", f, name,
                        counts["oor"], counts["outliers"])
        else:
            logger.info("%s: storage from %s, unscreened.", f, name)
        terms[f] = x
        report[f] = {"column": name, **counts}
    return terms, report


# ─────────────────────────── step 2: severity flags ──────────────────────

def _sector_direction(df: pd.DataFrame) -> np.ndarray:
    """The direction the invalid sectors are compared with: ``WD_MAG``.

    A sector is entered against local magnetic north, like every angle a
    user gives (DESIGN.md D16), and FluxIT writes the slot's direction in
    that frame as ``WD_MAG`` beside the reported, geographic ``WD`` (which
    adds ``[Site] magnetic_offset``). A table without ``WD_MAG`` -- FluxIT
    output from before 2026-11-09, a third-party FLUXNET file -- has only
    ``WD``: it is used, and a warning says the sectors are then compared
    with the geographic direction.
    """
    if "WD_MAG" in df.columns:
        return _col(df, "WD_MAG")
    logger.warning(
        "No WD_MAG column: the invalid sectors are compared with WD, the "
        "geographic direction, not the magnetic one they are entered in; "
        "they differ by the site's magnetic declination.")
    return _col(df, "WD")


def compute_severity(df: pd.DataFrame, hz: int,
                     invalid_sectors: list[tuple[float, float]] | None = None,
                     ga_diag_col: str | None = None,
                     sa_diag_max_zero_fraction: float = 0.0,
                     slot_minutes: int = 30
                     ) -> dict[str, dict[str, np.ndarray]]:
    """Vitale step 2 — per-flux SevErr/ModErr masks + per-source detail.

    Thresholds follow RFlux ``cleanFlux.R`` (SCTH1 = 4 % of a slot's
    samples, SCTH2 = 1 %; HF/HD/KID/AL1/DDI/DIP/LSR/M98/ITC/FMR/LGD). RFlux
    writes those as hz*60*30 because its slots are always half-hours;
    ``slot_minutes`` keeps the fraction while letting the slot vary.
    Returns ``{flux: {"sev": mask, "mod": mask, "sev_int": ..., ...}}``.
    """
    n = len(df)
    slot_seconds = int(slot_minutes) * 60
    scth1 = hz * slot_seconds * 0.04
    scth2 = hz * slot_seconds * 0.01

    flux_raw = {f: _col(df, FLUX_VALUE_COL[f]) for f in FLUXES}

    # ── EC-system malfunction (Source 1) + diagnostics + wind sector ──
    fmr_flag: dict[str, np.ndarray] = {}
    lgd_flag: dict[str, np.ndarray] = {}
    for f in FLUXES:
        p = FLUX_STAT_PREFIX[f]
        fmr = _col(df, f"{p}_FMR_STAT")
        lgd = _col(df, f"{p}_LGD_STAT")
        na_flux = ~np.isfinite(flux_raw[f])
        fl = np.zeros(n)
        fl[_gt(fmr, 5.0)] = 1
        fl[_gt(fmr, 15.0)] = 2
        fl[na_flux] = 2
        fmr_flag[f] = fl
        gl = np.zeros(n)
        gl[_gt(lgd, 90.0)] = 1
        gl[_gt(lgd, 180.0)] = 2
        gl[na_flux] = 2
        lgd_flag[f] = gl

    # SA-diag severity. RFlux raises SevErr on ANY sample with SA_DIAG == 0
    # (zero-count > 0); ``sa_diag_max_zero_fraction`` generalises that to a
    # fraction of the slot's samples (0.0 = RFlux parity bit-for-bit). A
    # fraction, not a count: the same count means different things at 10 vs
    # 20 Hz, the trap Vitale's own HF/HD limits avoid by scaling with hz.
    n_samples = hz * int(slot_minutes) * 60
    sa_zero_frac = _col(df, "SA_DIAG_ZERO_COUNT") / float(n_samples)
    sa_bad = _gt(sa_zero_frac, float(sa_diag_max_zero_fraction))
    if ga_diag_col:
        ga = _col(df, ga_diag_col)
        with np.errstate(invalid="ignore"):
            ga_bad = np.isfinite(ga) & (ga != 0.0)
    else:
        ga_bad = np.zeros(n, dtype=bool)

    wd_bad = np.zeros(n, dtype=bool)
    if invalid_sectors:
        wd = _sector_direction(df)
        for centre, width in invalid_sectors:
            lo = centre - width / 2.0
            hi = centre + width / 2.0
            if lo <= 0:
                lo += 360.0
            if hi >= 360:
                hi -= 360.0
            with np.errstate(invalid="ignore"):
                if hi - lo > 0:
                    wd_bad |= (wd > lo) & (wd < hi)
                else:  # sector wraps through north
                    wd_bad |= (wd > lo) | (wd < hi)

    oor_idx = {}
    for f in FLUXES:
        lo, hi = OOR_LIMITS[f]
        oor_idx[f] = _gt(flux_raw[f], hi) | _lt(flux_raw[f], lo)

    # ── Per-test 0/1/2 flag arrays (pre-NA-mask) ─────────────────────
    # These drive the SevErr/ModErr unions below AND are exported as
    # <VAR>_<TEST>_FLAG / <FLUX>_{LSR,M98}_FLAG / ITC_FLAG columns,
    # mirroring RFlux's cleanset export (0 clean, 1 ModErr, 2 SevErr;
    # NaN "not assessable" is applied at write time).
    def _flag(mod_mask: np.ndarray, sev_mask: np.ndarray) -> np.ndarray:
        fl = np.zeros(n)
        fl[mod_mask] = 1.0
        fl[sev_mask] = 2.0
        return fl

    ipt_flag: dict[str, dict[str, np.ndarray]] = {v: {} for v in IPT_PREFIXES}
    for v in IPT_PREFIXES:
        for m, thr in (("HF5", scth1), ("HF10", scth2),
                       ("HD5", scth1), ("HD10", scth2)):
            s_ = _ipt_stat(df, v, m)
            # RFlux: ModErr above half the SevErr count threshold.
            ipt_flag[v][m] = _flag(_gt(s_, thr / 2.0), _gt(s_, thr))
        a_ = _ipt_stat(df, v, "AL1")
        ipt_flag[v]["AL1"] = _flag(_between(a_, 0.5, 0.75),
                                   np.isfinite(a_) & _le(a_, 0.5))
        d_ = _ipt_stat(df, v, "DDI")
        ipt_flag[v]["DDI"] = _flag(_between(d_, hz * 30 * 5, hz * 60 * 5,
                                            lo_open=False, hi_open=True),
                                   _ge(d_, hz * 60 * 5))
        p_ = _ipt_stat(df, v, "DIP")
        # SevErr = DIP < 0 never fires (p-values are non-negative) —
        # RFlux's own rule, ported verbatim; DIP flags are only 0 or 1.
        ipt_flag[v]["DIP"] = _flag(_between(p_, 0.0, 0.1, lo_open=False),
                                   _lt(p_, 0.0))
        k_ = _ipt_stat(df, v, "KID")
        ipt_flag[v]["KID"] = _flag(_gt(k_, 30.0), _gt(k_, 50.0))

    flux_flag: dict[str, dict[str, np.ndarray]] = {}
    for f in FLUXES:
        pfx = FLUX_STAT_PREFIX[f]
        l_ = _col(df, f"{pfx}_LSR_STAT")
        m_ = _col(df, f"{pfx}_M98_STAT")
        flux_flag[f] = {
            "LSR": _flag(_le(l_, 0.995), _lt(l_, 0.99)),
            "M98": _flag(_gt(m_, M98_MODERATE), _gt(m_, M98_SEVERE)),
        }

    itc_stat = _col(df, "W_ITC_STAT")
    itc_flag = _flag(_gt(itc_stat, ITC_MODERATE_PCT), _gt(itc_stat, ITC_SEVERE_PCT))

    al1_sev = {v: ipt_flag[v]["AL1"] == 2 for v in IPT_PREFIXES}
    al1_mod = {v: ipt_flag[v]["AL1"] == 1 for v in IPT_PREFIXES}
    ddi_sev = {v: ipt_flag[v]["DDI"] == 2 for v in IPT_PREFIXES}
    ddi_mod = {v: ipt_flag[v]["DDI"] == 1 for v in IPT_PREFIXES}

    def int_sev(f: str) -> np.ndarray:
        m = wd_bad | sa_bad
        if f in ("NEE", "LE"):
            m = m | ga_bad
        m = m | (fmr_flag[f] == 2) | (lgd_flag[f] == 2) | oor_idx[f]
        for v in FLUX_IPT_VARS[f]:
            m = m | al1_sev[v] | ddi_sev[v]
        return m

    def int_mod(f: str) -> np.ndarray:
        m = (fmr_flag[f] == 1) | (lgd_flag[f] == 1)
        for v in FLUX_IPT_VARS[f]:
            m = m | al1_mod[v] | ddi_mod[v]
        return m

    # ── Low signal resolution (Source 2) ──
    def lsr_sev(f):
        return flux_flag[f]["LSR"] == 2

    def lsr_mod(f):
        return flux_flag[f]["LSR"] == 1

    # ── Structural changes (Source 3): KID, HF, HD, DIP ──
    # NB deliberate divergence from RFlux for TAU: cleanFlux's SC_TAU_ModEr
    # omits DIP_U while SC_TAU_SevEr omits DIP_V — an internal inconsistency
    # in the R source. FluxIT includes U, V and W in both (G. Fratini's
    # decision: stay consistent and document rather than reproduce it).
    def kid_sev(f):
        m = np.zeros(n, dtype=bool)
        for v in FLUX_IPT_VARS[f]:
            m |= ipt_flag[v]["KID"] == 2
        return m

    def kid_mod(f):
        m = np.zeros(n, dtype=bool)
        for v in FLUX_IPT_VARS[f]:
            m |= ipt_flag[v]["KID"] >= 1
        return m

    def hfhd(f, sev: bool):
        """Any HF5/HF10/HD5/HD10 flag at SevErr (==2) or at least ModErr."""
        m = np.zeros(n, dtype=bool)
        for v in FLUX_IPT_VARS[f]:
            for t in ("HF5", "HF10", "HD5", "HD10"):
                m |= (ipt_flag[v][t] == 2) if sev else (ipt_flag[v][t] >= 1)
        return m

    def dip_sev(f):
        m = np.zeros(n, dtype=bool)
        for v in FLUX_IPT_VARS[f]:
            m |= ipt_flag[v]["DIP"] == 2  # never fires; see flag comment
        return m

    def dip_mod(f):
        m = np.zeros(n, dtype=bool)
        for v in FLUX_IPT_VARS[f]:
            m |= ipt_flag[v]["DIP"] == 1
        return m

    def sc_sev(f):
        return hfhd(f, True) | kid_sev(f) | dip_sev(f)

    def sc_mod(f):
        return hfhd(f, False) | kid_mod(f) | dip_mod(f)

    # ── Stationarity (Source 5) + ITC (Source 4) ──
    def st_sev(f):
        return flux_flag[f]["M98"] == 2

    def st_mod(f):
        return flux_flag[f]["M98"] == 1

    itc_sev = itc_flag == 2
    itc_mod = itc_flag == 1

    out: dict[str, dict[str, np.ndarray]] = {}
    for f in FLUXES:
        sev = int_sev(f) | lsr_sev(f) | sc_sev(f) | itc_sev | st_sev(f)
        mod = int_mod(f) | lsr_mod(f) | sc_mod(f) | itc_mod | st_mod(f)
        out[f] = {
            "sev": sev,
            "mod": mod,                      # note: not yet SevErr-masked
            "int_sev": int_sev(f), "lsr_sev": lsr_sev(f),
            "sc_sev": sc_sev(f), "itc_sev": itc_sev, "st_sev": st_sev(f),
            "fmr_flag": fmr_flag[f], "lgd_flag": lgd_flag[f],
            "oor": oor_idx[f],
            "miss": (fmr_flag[f] == 2) | (lgd_flag[f] == 2),
        }
    # ── The other gases' fluxes: fmr, lgd, lsr, hf, hd, kid and itc, with
    # the thresholds above; the wind sector and the sonic's diagnostics, the
    # slot's own, as for every flux. Nothing here reads or changes the four
    # fluxes' arrays.
    gases = gas_fluxes(df.columns)
    for f, sp in gases.items():
        pfx = gas_stat_prefix(sp)
        # Its statistics with the output's missing-value sentinels as NaN,
        # "not tested": -9999 is below every lower bound (LSR's 0.99).
        own_cols = [c for c in df.columns
                    if c.endswith("_STAT") and c.startswith((f"{pfx}_", f"{sp}_"))]
        gdf = df[own_cols].apply(pd.to_numeric, errors="coerce").replace(
            list(MISSING_SENTINELS), np.nan)
        # The four fluxes' -9999 is caught by their out-of-range limits; a
        # gas flux has none, so its sentinels are read as missing here.
        na_flux = ~np.isfinite(_without_sentinels(_col(df, f)))
        fmr = _col(gdf, f"{pfx}_FMR_STAT")
        lgd = _col(gdf, f"{pfx}_LGD_STAT")
        fl = _flag(_gt(fmr, 5.0), _gt(fmr, 15.0))
        fl[na_flux] = 2
        gl = _flag(_gt(lgd, 90.0), _gt(lgd, 180.0))
        gl[na_flux] = 2
        ipt_flag[sp] = {}
        for m, thr in (("HF5", scth1), ("HF10", scth2),
                       ("HD5", scth1), ("HD10", scth2)):
            s_ = _ipt_stat(gdf, sp, m)
            ipt_flag[sp][m] = _flag(_gt(s_, thr / 2.0), _gt(s_, thr))
        k_ = _ipt_stat(gdf, sp, "KID")
        ipt_flag[sp]["KID"] = _flag(_gt(k_, 30.0), _gt(k_, 50.0))
        l_ = _col(gdf, f"{pfx}_LSR_STAT")
        flux_flag[f] = {"LSR": _flag(_le(l_, 0.995), _lt(l_, 0.99))}
        g_int_sev = wd_bad | sa_bad | (fl == 2) | (gl == 2)
        g_int_mod = (fl == 1) | (gl == 1)
        g_sc_sev = np.zeros(n, dtype=bool)
        g_sc_mod = np.zeros(n, dtype=bool)
        for v in flux_ipt_vars(f, gases):
            for t in GAS_IPT_TESTS:
                g_sc_sev |= ipt_flag[v][t] == 2
                g_sc_mod |= ipt_flag[v][t] >= 1
        g_lsr_sev = flux_flag[f]["LSR"] == 2
        g_lsr_mod = flux_flag[f]["LSR"] == 1
        out[f] = {
            "sev": g_int_sev | g_lsr_sev | g_sc_sev | itc_sev,
            "mod": g_int_mod | g_lsr_mod | g_sc_mod | itc_mod,
            "int_sev": g_int_sev, "lsr_sev": g_lsr_sev, "sc_sev": g_sc_sev,
            "itc_sev": itc_sev, "st_sev": np.zeros(n, dtype=bool),
            "fmr_flag": fl, "lgd_flag": gl,
            "oor": np.zeros(n, dtype=bool),
            "miss": (fl == 2) | (gl == 2),
        }
    out["_slot"] = {"sa_bad": sa_bad, "ga_bad": ga_bad, "wd_bad": wd_bad}
    out["_tests"] = {"ipt": ipt_flag, "flux": flux_flag, "itc": itc_flag}
    out["_gases"] = gases
    return out


# ─────────────────────────── step 3: spike detection ─────────────────────

def detect_spikes(ts: np.ndarray, alpha: float = DESPIKE_ALPHA,
                  c: float = DESPIKE_C, per_day: int = 48) -> np.ndarray:
    """Vitale step 3 spike detection on one flux series (RFlux
    ``despiking(variant="v1")``): stlplus decomposition of
    ``log10(ts + c)`` (seasonal period = one day, s.window 7 deg 0,
    fc = one week deg 1 + 7 deg 0, outer 20), residual = ts − signal,
    Laplace α-outlier test per signal decile with centre = median(res) and
    scale = Qn(res). Deciles with fewer than 10 finite residuals flag every
    finite residual (R's small-sample fallback). Returns the spike indices
    (0-based).

    ``per_day`` is the number of slots in a day. RFlux writes 48 because its
    slots are half-hours; the seasonal component is the diurnal cycle either
    way, and pinning 48 on a 60-minute record puts that cycle in the residual,
    where this test flags it as spikes.
    """
    ts = np.asarray(ts, dtype=float)
    week = per_day * 7 + 1
    mod = stlplus(np.log10(ts + c), n_p=per_day, s_window=7, s_degree=0,
                  t_window=week, fc_degree=[1, 0],
                  fc_window=[week, 7], outer=20)
    signal = np.power(10.0, mod.seasonal + mod.fc[0] + mod.fc[1]) - c
    res = ts - signal
    spikes: list[int] = []
    indq = np.nanpercentile(signal, np.arange(0, 101, 10))
    for i in range(10):
        with np.errstate(invalid="ignore"):
            ind = np.where((signal >= indq[i]) & (signal <= indq[i + 1]))[0]
        seg = res[ind]
        finite = np.isfinite(seg)
        if finite.sum() > 9:
            med = float(np.median(seg[finite]))
            sigma = qn_rb(seg[finite])
            if not np.isfinite(sigma) or sigma <= 0:
                continue
            lo = med + sigma * np.log(alpha)
            hi = med - sigma * np.log(alpha)
            with np.errstate(invalid="ignore"):
                out = (seg < lo) | (seg > hi)
            spikes.extend(ind[np.where(out)[0]].tolist())
        else:
            spikes.extend(ind[np.where(finite)[0]].tolist())
    return np.unique(np.asarray(spikes, dtype=int))


def despike_guard_ok(series: dict[str, np.ndarray], slot_minutes: int = 30) -> bool:
    """RFlux runs step 3 only when N >= 480 AND, for **every** flux, each
    of the 48 time-of-cycle subseries has fewer than (N/48 − 3) missing
    values. Ported verbatim (the check gates all four fluxes together)."""
    per_day = round(24 * 60 / max(int(slot_minutes), 1))
    n = len(next(iter(series.values())))
    if n < per_day * DESPIKE_MIN_DAYS:
        logger.warning("Spike detection needs >= %d days of data (have %d "
                       "slots); skipping step 3.", DESPIKE_MIN_DAYS, n)
        return False
    rows = np.arange(n) % per_day
    thr = n / float(per_day) - 3.0
    for name, x in series.items():
        na = ~np.isfinite(x)
        counts = np.bincount(rows[na], minlength=per_day)
        if (counts >= thr).any():
            logger.warning("Too many missing values in some half-hour "
                           "subseries of %s; skipping step 3 (as RFlux).",
                           name)
            return False
    return True


# ─────────────────────────── orchestration ───────────────────────────────

def clean_fluxes(df: pd.DataFrame, hz: int,
                 invalid_sectors: list[tuple[float, float]] | None = None,
                 ga_diag_col: str | None = None,
                 despike: bool = True,
                 alpha: float = DESPIKE_ALPHA,
                 sa_diag_max_zero_fraction: float = 0.0,
                 slot_minutes: int | None = None,
                 storage=DEFAULT_STORAGE) -> pd.DataFrame:
    """Run Vitale steps 2+3 on a fluxit output frame (a regular grid; see
    :func:`build_regular_grid`). Returns the flag frame.

    ``slot_minutes`` defaults to the spacing of the frame's own index, since
    the sample-count thresholds and the per-day spike guard both scale with
    it; it was hardcoded to 30 in five places.

    ``storage`` names the fluxes cleaned with their storage term added after
    the SevErr filtering of step 2, as cleanFlux adds SC with ``storage =
    TRUE``: by default NEE alone, NEE = FC + SC; any of ``"NEE"``, ``"LE"``,
    ``"H"`` (LE + SLE, H + SH); empty for none. A slot whose storage term is
    missing is a gap in that sum; the bare flux never stands in for it. Step 2
    is the same either way: storage changes the series that is despiked and
    written, never a SevErr or ModErr flag. A flux without its storage term is
    cleaned and written as it is (NEE is then FC).
    """
    n = len(df)
    if slot_minutes is None:
        slot_minutes = infer_slot_minutes(df.index)
    per_day = round(24 * 60 / slot_minutes)
    with_storage = storage_fluxes(storage)
    sev = compute_severity(df, hz, invalid_sectors, ga_diag_col,
                           sa_diag_max_zero_fraction=sa_diag_max_zero_fraction,
                           slot_minutes=slot_minutes)
    terms, storage_report = storage_terms(df, per_day, with_storage)
    names = {f: STORAGE_FLUX_NAME[f] if f in terms else f for f in FLUXES}
    # The other gases' fluxes (FCH4, FN2O, ...) under their own names, after
    # the four: no storage term, no out-of-range limits, no stationarity.
    gases = sev["_gases"]
    fluxes = FLUXES + tuple(gases)
    names.update({f: f for f in gases})
    for f, sp in gases.items():
        logger.info("%s: classed by %s (thresholds as for the four fluxes; no "
                    "stationarity, out-of-range, storage or u* rule); columns "
                    "%s; ITC_FLAG, SA_DIAG_FLAG and WSECT_FLAG shared.", f,
                    ", ".join([t.lower() for t in GAS_FLUX_TESTS]
                              + ["hf", "hd", "kid", "itc"]),
                    ", ".join(gas_flag_columns(f, sp)))

    flux_raw = {f: _col(df, FLUX_VALUE_COL[f]) for f in FLUXES}
    flux_raw.update({f: _without_sentinels(_col(df, f)) for f in gases})
    filtered = {}
    moder_flag = {}
    lost_to_storage: dict[str, int] = {}
    for f in fluxes:
        x = flux_raw[f].copy()
        x[sev[f]["sev"]] = np.nan
        if f in terms:
            # cleanFlux: NEE5 <- replace(NEE4, ST_NEE_SevEr, NA) + Sc.
            lost_to_storage[f] = int((np.isfinite(x) & ~np.isfinite(terms[f])).sum())
            x = x + terms[f]
            logger.info("%s: %d slots that passed step 2 have no storage term "
                        "and are gaps.", names[f], lost_to_storage[f])
        filtered[f] = x
        m = np.zeros(n)
        m[sev[f]["mod"]] = 1.0
        m[sev[f]["sev"]] = np.nan  # cleanFlux: ModErr flag is NA where SevErr
        moder_flag[f] = m

    spikes_all: dict[str, np.ndarray] = {f: np.array([], dtype=int) for f in fluxes}
    spikes_moder: dict[str, np.ndarray] = {f: np.array([], dtype=int) for f in fluxes}
    # The four fluxes pass RFlux's guard together, as cleanFlux has it; a gas
    # flux passes its own, so a gappy CH4 record neither stops step 3 for
    # the four nor is despiked where it is too gappy to be.
    four_despiked = despike and despike_guard_ok(
        {f: filtered[f] for f in FLUXES}, slot_minutes=slot_minutes)
    despiked_by_flux = {f: four_despiked for f in FLUXES}
    for f in gases:
        despiked_by_flux[f] = despike and despike_guard_ok(
            {f: filtered[f]}, slot_minutes=slot_minutes)
    despiked = four_despiked
    for f in fluxes:
        if not despiked_by_flux[f]:
            continue
        sp = detect_spikes(filtered[f], alpha=alpha, per_day=per_day)
        spikes_all[f] = sp
        keep = sp[moder_flag[f][sp] == 1.0]  # spike AND ModErr
        spikes_moder[f] = keep
        logger.info("%s: %d spikes detected, %d also ModErr (flagged).",
                    names[f], sp.size, keep.size)

    # Columns gathered first and framed once: a frame grown a column at a
    # time past a hundred warns that it is fragmented.
    cols: dict[str, object] = {}
    ts_end = df.index.to_series()
    cols["TIMESTAMP_START"] = (ts_end - pd.Timedelta(minutes=slot_minutes)
                               ).dt.strftime("%Y%m%d%H%M")
    cols["TIMESTAMP_END"] = ts_end.dt.strftime("%Y%m%d%H%M")
    for f in fluxes:
        s = sev[f]
        name = names[f]
        data_flag = np.zeros(n)
        data_flag[s["sev"]] = 2.0
        data_flag[spikes_moder[f]] = 1.0
        data_flag[s["miss"]] = 2.0
        cleaned = filtered[f].copy()
        cleaned[spikes_moder[f]] = np.nan
        uncleaned = flux_raw[f]
        if f in terms:
            # cleanFlux exports SC masked by NEE's missing index and
            # NEE_UNCLEANED = FC + SC beside it; LE and H the same way. A
            # missing flux is NaN here, never its -9999 plus a storage term.
            term = terms[f].copy()
            term[s["miss"]] = np.nan
            cols[STORAGE_NAME[f]] = term
            uncleaned = _without_sentinels(flux_raw[f]) + term
        cols[f"{name}_UNCLEANED"] = uncleaned
        cols[name] = cleaned
        cols[f"{name}_DATA_FLAG"] = data_flag.astype(int)
        cols[f"{name}_OVERALL_FLAG"] = (data_flag > 0).astype(int)
        outly = np.zeros(n)
        outly[spikes_all[f]] = 1.0
        outly[s["miss"]] = np.nan
        cols[f"{name}_OUTLYING_FLAG"] = outly
        cols[f"{name}_SEVER_FLAG"] = s["sev"].astype(int)
        moder_out = moder_flag[f].copy()
        cols[f"{name}_MODER_FLAG"] = moder_out
        if f in OOR_LIMITS:
            # cleanFlux: OOR is NA where the flux value itself is NA. A gas
            # flux has no limits and so no such column.
            oor_out = np.where(s["oor"], 2.0, 0.0)
            oor_out[~np.isfinite(flux_raw[f])] = np.nan
            cols[f"{name}_OOR_FLAG"] = oor_out
        cols[f"{name}_FMR_FLAG"] = s["fmr_flag"].astype(int)
        cols[f"{name}_LGD_FLAG"] = s["lgd_flag"].astype(int)

    # ── u*: the momentum flux's flags. cleanFlux has no u* of its own, and
    # u* = (cov(u,w)^2 + cov(v,w)^2)^(1/4) is made of the same rotated
    # covariances as |TAU| = rho u*^2, so every test and spike of TAU is one
    # of u*. A slot whose u* is missing is 2 whatever TAU's flag.
    ustar_from = None
    if USTAR_COL in df.columns:
        ustar_from = "TAU"
        ustar = _without_sentinels(_col(df, USTAR_COL))
        u_flag = np.where(np.isfinite(ustar), cols[f"{names['TAU']}_DATA_FLAG"], 2)
        cols[f"{USTAR_COL}_UNCLEANED"] = ustar
        cols[USTAR_COL] = np.where(u_flag == 0, ustar, np.nan)
        cols[f"{USTAR_COL}_DATA_FLAG"] = u_flag.astype(int)
        cols[f"{USTAR_COL}_OVERALL_FLAG"] = (u_flag > 0).astype(int)

    # ── Per-test flags (RFlux cleanset parity): 0/1/2, NaN not assessable.
    # NA masking follows cleanFlux's export: each variable's flags are
    # masked by its flux family's missing index (U,V -> TAU; W,T_SONIC -> H;
    # CO2 -> NEE; H2O -> LE); per-flux LSR/M98 by their own flux; ITC by H's.
    tests = sev["_tests"]
    fam_miss = {"U": sev["TAU"]["miss"], "V": sev["TAU"]["miss"],
                "W": sev["H"]["miss"], "T_SONIC": sev["H"]["miss"],
                "CO2": sev["NEE"]["miss"], "H2O": sev["LE"]["miss"]}
    for v in ("U", "V", "W", "T_SONIC", "CO2", "H2O"):
        for t in ("HF5", "HF10", "HD5", "HD10", "AL1", "DDI", "DIP", "KID"):
            fl = tests["ipt"][v][t].copy()
            fl[fam_miss[v]] = np.nan
            cols[f"{v}_{t}_FLAG"] = fl
    for f in FLUXES:
        # NEE's own-flux statistics are keyed to the CO2 flux and named FC_*
        # in RFlux's export; match that for LSR/M98 (the FMR/LGD flags above
        # keep the tool's NEE_* naming — a documented compatibility
        # difference the comparison harnesses map explicitly).
        pfx = FLUX_STAT_PREFIX[f]
        for t in ("LSR", "M98"):
            fl = tests["flux"][f][t].copy()
            fl[sev[f]["miss"]] = np.nan
            cols[f"{pfx}_{t}_FLAG"] = fl
    # A gas flux's own tests, masked by its missing index: the gas series'
    # HF/HD/KID, its LSR, and its stuck-signal count as a value (no class).
    for f, sp in gases.items():
        miss = sev[f]["miss"]
        for t in GAS_IPT_TESTS:
            fl = tests["ipt"][sp][t].copy()
            fl[miss] = np.nan
            cols[f"{sp}_{t}_FLAG"] = fl
        fl = tests["flux"][f]["LSR"].copy()
        fl[miss] = np.nan
        cols[f"{f}_LSR_FLAG"] = fl
        for t in GAS_FLUX_VALUES:
            v = _without_sentinels(_col(df, f"{gas_stat_prefix(sp)}_{t}_STAT"))
            v[miss] = np.nan
            cols[f"{f}_{t}_STAT"] = v
    itc_out = tests["itc"].copy()
    itc_out[sev["H"]["miss"]] = np.nan
    cols["ITC_FLAG"] = itc_out

    # ── Slot-level flags. cleanFlux keys SA-diag and wind-sector NA on
    # *H's* missing index specifically, and GA-diag on LE∪NEE — reproduced
    # as written. A slot with no data reports NaN, never a clean 0.
    slot = sev["_slot"]
    h_miss = sev["H"]["miss"]
    ga_miss = sev["LE"]["miss"] | sev["NEE"]["miss"]
    sa_out = np.where(slot["sa_bad"], 2.0, 0.0)
    sa_out[h_miss] = np.nan
    ga_out = np.where(slot["ga_bad"], 2.0, 0.0)
    ga_out[ga_miss] = np.nan
    wd_out = np.where(slot["wd_bad"], 2.0, 0.0)
    wd_out[h_miss] = np.nan
    cols["SA_DIAG_FLAG"] = sa_out
    cols["GA_DIAG_FLAG"] = ga_out
    cols["WSECT_FLAG"] = wd_out
    out = pd.DataFrame(cols, index=df.index)
    # What the run did, for a caller that reports on it; not written.
    out.attrs["clean_fluxes"] = {
        "names": dict(names),
        "despiked": bool(despiked),
        "spikes": {f: int(spikes_all[f].size) for f in fluxes},
        "spikes_moderr": {f: int(spikes_moder[f].size) for f in fluxes},
        "gases": {f: {"species": sp, "despiked": bool(despiked_by_flux[f]),
                      "columns": gas_flag_columns(f, sp)}
                  for f, sp in gases.items()},
        "lost_to_storage": lost_to_storage,
        "storage": storage_report,
        "ustar_flags_from": ustar_from,
    }
    return out


# ─────────────────────────── a finished run ──────────────────────────────

FLAGS_SUFFIX = ".flags.csv"
SUMMARY_SUFFIX = ".flags.json"

# FluxIT writes the acquisition frequency per row under this name, in Hz
# whatever the name says (output_badm.py).
SAMPLING_COL = "BADM_INST_SAMPLING_INT"


def write_flags(flags: pd.DataFrame, path) -> None:
    """The flag frame as the tool writes it: no index, missing as -9999."""
    flags.to_csv(path, index=False, na_rep="-9999")


def flags_paths(output_csv) -> tuple[Path, Path]:
    """Where :func:`clean_run` writes for the run output ``<stem>.csv``:
    the flag frame ``<stem>.flags.csv`` and the summary ``<stem>.flags.json``,
    beside it."""
    p = Path(output_csv)
    stem = p.name[:-4] if p.name.lower().endswith(".csv") else p.name
    return p.with_name(stem + FLAGS_SUFFIX), p.with_name(stem + SUMMARY_SUFFIX)


def sampling_hz(df: pd.DataFrame) -> float:
    """The acquisition frequency an output's own rows give
    (``BADM_INST_SAMPLING_INT``, Hz). The thresholds take one frequency, so
    an output without the column, or whose rows give more than one value,
    is refused: the caller passes ``hz``."""
    if SAMPLING_COL not in df.columns:
        raise ValueError(f"The output has no {SAMPLING_COL} column to take "
                         "the sampling frequency from; pass hz.")
    v = pd.to_numeric(df[SAMPLING_COL], errors="coerce").to_numpy(dtype=float)
    values = sorted({float(x) for x in v[np.isfinite(v) & (v > 0)]})
    if not values:
        raise ValueError(f"The output's {SAMPLING_COL} holds no frequency; "
                         "pass hz.")
    if len(values) > 1:
        raise ValueError(f"The output's {SAMPLING_COL} changes within the run "
                         f"({', '.join(f'{x:g}' for x in values)} Hz); its "
                         "thresholds take one frequency: pass hz.")
    return int(values[0]) if values[0].is_integer() else values[0]


def _counts(present, sev, mod, spike, data_flag, cleaned) -> dict[str, int]:
    """One flux's tally. Over the slots with a value: no_err + mod_err +
    sev_err; over all: kept + no_storage + discarded + missing = slots."""
    def n(mask) -> int:
        return int(np.count_nonzero(mask))
    finite = np.isfinite(cleaned)
    return {
        "slots": int(present.size),
        "no_err": n(present & ~sev & ~mod),
        "mod_err": n(present & ~sev & mod),
        "sev_err": n(present & sev),
        "spikes": n(present & spike),
        "spikes_discarded": n(present & (data_flag == 1)),
        "kept": n((data_flag == 0) & finite),
        "no_storage": n(present & (data_flag == 0) & ~finite),
        "discarded": n(present & (data_flag > 0)),
        "missing": n(~present),
    }


def summarise(df: pd.DataFrame, flags: pd.DataFrame) -> dict[str, dict[str, int]]:
    """What was kept and discarded per flux, by its name in ``flags``, from
    the input grid ``df`` and the frame :func:`clean_fluxes` made of it.
    ``spikes`` are the slots step 3 found; ``spikes_discarded`` those also
    ModErr. u*, when written, is tallied on TAU's flags."""
    names = flags.attrs["clean_fluxes"]["names"]

    def arr(col) -> np.ndarray:
        return flags[col].to_numpy(dtype=float)

    def masks(name):
        return (arr(f"{name}_SEVER_FLAG") == 1, arr(f"{name}_MODER_FLAG") == 1,
                arr(f"{name}_OUTLYING_FLAG") == 1)

    out: dict[str, dict[str, int]] = {}
    for f in names:
        name = names[f]
        present = np.isfinite(_without_sentinels(_col(df, FLUX_VALUE_COL.get(f, f))))
        out[name] = _counts(present, *masks(name), arr(f"{name}_DATA_FLAG"), arr(name))
    if f"{USTAR_COL}_DATA_FLAG" in flags.columns:
        present = np.isfinite(arr(f"{USTAR_COL}_UNCLEANED"))
        out[USTAR_COL] = _counts(present, *masks(names["TAU"]),
                                 arr(f"{USTAR_COL}_DATA_FLAG"), arr(USTAR_COL))
    return out


def clean_run(output_csv, *, hz: float | None = None,
              storage=DEFAULT_STORAGE, despike: bool = True,
              invalid_sectors: list[tuple[float, float]] | None = None,
              ga_diag_col: str | None = None, alpha: float = DESPIKE_ALPHA,
              sa_diag_max_zero_fraction: float = 0.0,
              slot_minutes: int | None = None) -> dict:
    """Vitale steps 2 and 3 on a finished run, from its output CSV alone.

    Reads ``output_csv`` (nothing else: no raw data, no store), cleans it
    with :func:`clean_fluxes` — NEE = FC + SC by default, LE, H, TAU and u*
    as they are — and writes beside it the flag frame ``<stem>.flags.csv``
    and the summary ``<stem>.flags.json`` (:func:`flags_paths`). Returns the
    summary: the paths, the slot grid, the frequency and where it came from,
    whether step 3 ran and if not why, NEE's storage (the column, what the
    screen removed, the slots without it), the seconds taken, and per flux
    (:func:`summarise`) how many slots were no_err, mod_err, sev_err, spikes,
    kept, discarded and missing.

    ``hz`` defaults to the output's own ``BADM_INST_SAMPLING_INT``
    (:func:`sampling_hz`); every other keyword is :func:`clean_fluxes`'.
    Refuses (:class:`StorageMissingError`) an output without the storage
    term a flux in ``storage`` needs.
    """
    import json
    import time

    t0 = time.perf_counter()
    # The phase's start and end in the run log's one form (fluxit-208,
    # run._PHASE_WORDS): "<phase>..." and "<phase>: done in <s> s.".
    logger.info("%s...", QC_PHASE_WORDS)
    src = Path(output_csv)
    raw = pd.read_csv(src, low_memory=False)
    hz_from = "argument" if hz is not None else SAMPLING_COL
    if hz is None:
        hz = sampling_hz(raw)
    df = build_regular_grid(raw, slot_minutes=slot_minutes)
    minutes = slot_minutes or infer_slot_minutes(df.index)
    flags = clean_fluxes(df, hz=hz, invalid_sectors=invalid_sectors,
                         ga_diag_col=ga_diag_col, despike=despike, alpha=alpha,
                         sa_diag_max_zero_fraction=sa_diag_max_zero_fraction,
                         slot_minutes=minutes, storage=storage)
    flags_csv, summary_json = flags_paths(src)
    write_flags(flags, flags_csv)

    info = flags.attrs["clean_fluxes"]
    per_day = round(24 * 60 / minutes)
    why_not = None
    if not info["despiked"]:
        why_not = ("off" if not despike else
                   f"fewer than {DESPIKE_MIN_DAYS} days" if len(df) < per_day * DESPIKE_MIN_DAYS
                   else "a time of day is missing on too many days")
    storage_out = {f: {**rep, "slots_without": info["lost_to_storage"].get(f, 0)}
                   for f, rep in info["storage"].items()}
    summary = {
        "input": str(src), "flags": str(flags_csv), "summary": str(summary_json),
        "rows": len(raw), "slots": len(df), "slot_minutes": int(minutes),
        "hz": hz, "hz_from": hz_from,
        "despiked": bool(info["despiked"]), "despike_skipped": why_not,
        "storage": storage_out, "ustar_flags_from": info["ustar_flags_from"],
        "gases": info["gases"],
        "fluxes": summarise(df, flags),
    }
    summary["seconds"] = round(time.perf_counter() - t0, 3)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("clean_fluxes: %s -> %s in %.1f s", src.name, flags_csv.name,
                summary["seconds"])
    logger.info("%s: done in %.1f s.", QC_PHASE_WORDS, summary["seconds"])
    return summary


# ─────────────────────────── CLI ─────────────────────────────────────────

def _parse_sector(text: str) -> tuple[float, float]:
    try:
        centre, width = text.split(":")
        return float(centre), float(width)
    except Exception as e:
        raise argparse.ArgumentTypeError(
            f"invalid sector '{text}': expected CENTRE:WIDTH in degrees") from e


def _parse_storage(text: str) -> tuple[str, ...]:
    if text.strip().lower() == "none":
        return ()
    try:
        return storage_fluxes(t for t in text.split(",") if t.strip())
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m fluxit.clean_fluxes",
        description="Vitale et al. (2020) flux time-series QC "
                    "(severity flags + STL spike detection) on a fluxit "
                    "output CSV.")
    p.add_argument("--input", required=True, help="fluxit output CSV "
                   "(must include the *_STAT QC columns; run fluxit with "
                   "raw.run_qc_tests = vitale20)")
    p.add_argument("--output", required=True, help="flag CSV to write")
    p.add_argument("--hz", type=int, required=True, choices=(10, 20),
                   help="raw data acquisition frequency (Hz); sets the "
                   "HF/HD/DDI count thresholds")
    p.add_argument("--invalid-sector", type=_parse_sector, action="append",
                   default=[], metavar="CENTRE:WIDTH",
                   help="invalid wind sector in degrees from magnetic north, "
                   "compared with the WD_MAG column (repeatable)")
    p.add_argument("--ga-diag-col", default=None,
                   help="column marking gas-analyzer diagnostic failures "
                   "(non-zero -> SevErr for NEE/LE); default: none")
    p.add_argument("--no-despike", action="store_true",
                   help="skip step 3 (spike detection)")
    p.add_argument("--alpha", type=float, default=DESPIKE_ALPHA,
                   help="Laplace alpha-outlier level (default 0.01)")
    p.add_argument("--sa-diag-max-zero-fraction", type=float, default=0.0,
                   help="SevErr when the fraction of samples with SA_DIAG==0 "
                        "exceeds this (default 0.0 = any error sample, "
                        "reproducing RFlux bit-for-bit)")
    p.add_argument("--slot-minutes", type=int, default=None,
                   help="Averaging period in minutes. Default: inferred "
                        "from the input timestamps.")
    p.add_argument("--storage", type=_parse_storage,
                   default=DEFAULT_STORAGE, metavar="NEE[,LE,H]|none",
                   help="the fluxes that get their storage term (SC, SLE, "
                        "SH) added before step 3: NEE = FC + SC, LE_PLUS_SLE, "
                        "H_PLUS_SH. Default NEE; 'none' cleans FC, LE and H "
                        "as they are (cleanFlux's storage = FALSE)")
    p.add_argument("--log-level", default="info")
    args = p.parse_args(argv)

    logging.basicConfig(level=args.log_level.upper(),
                        format="%(asctime)s | %(levelname)-8s | %(message)s")
    raw = pd.read_csv(args.input)
    df = build_regular_grid(raw, slot_minutes=args.slot_minutes)
    logger.info("Loaded %d slots (%d on the regular grid) from %s",
                len(raw), len(df), args.input)
    try:
        flags = clean_fluxes(df, hz=args.hz, slot_minutes=args.slot_minutes,
                             invalid_sectors=args.invalid_sector or None,
                             ga_diag_col=args.ga_diag_col,
                             despike=not args.no_despike,
                             alpha=args.alpha,
                             sa_diag_max_zero_fraction=args.sa_diag_max_zero_fraction,
                             storage=args.storage)
    except StorageMissingError as e:
        p.error(str(e))
    write_flags(flags, args.output)
    names = flags.attrs["clean_fluxes"]["names"]
    for f in names:
        n = len(flags)
        n2 = int((flags[f"{names[f]}_DATA_FLAG"] == 2).sum())
        n1 = int((flags[f"{names[f]}_DATA_FLAG"] == 1).sum())
        logger.info("%-4s discarded: %5d SevErr/missing (%.1f%%) + %4d "
                    "ModErr spikes (%.1f%%)", names[f], n2, 100.0 * n2 / n,
                    n1, 100.0 * n1 / n)
    logger.info("Wrote %s", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
