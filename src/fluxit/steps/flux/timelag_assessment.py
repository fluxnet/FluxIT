"""Time-lag assessment: per-gas lag statistics from the reduction summary.

Time-lag optimisation, the default time-lag method (``optimized``,
``compensate_timelag.DEFAULT_METHOD``): run covariance maximisation with a
wide window over the record, then take, per gas, the typical lag and a
plausibility window from the distribution of the lags found, and let the
flux computation search only inside that window with the typical lag as
the fallback. The window is then the data's, not a geometry's: the lag of
a closed path drifts with the flow, and a weak flux's peak in a wide
window is as often the noise's as the lag's. Water vapour (and other
sorbing species) on a closed path is done per relative-humidity class,
because the time it is held on the tube walls grows with RH; an open path
has no tube, and its gases are not classed.

FluxIT's reduction already runs covmax on every slot with the wide
physical windows (``compensate_timelag.search_window_s``) and, since
recipe v7, stores what it found
(``timelag_actual_<col>``: the covariance peak; ``timelag_method_<col>``:
whether the peak was inside the window). So the assessment is a fit over
``summary.parquet``, like the planar-fit and spectral assessments, and
costs seconds. ``fluxit assess timelag`` writes
``<store>/ec/assessment/timelag_assessment.json``; the process phase reads
it when ``raw.compensate_timelag = optimized``.

Statistic per gas and class: the median of the peaks found, and a window
from the low/high percentiles widened to at least a minimum half-width
around the median. A half-hour votes only with a flux strong enough for
its peak to stand above the noise (``votes``: the spectral assessment's own
minimum per gas unless ``min_flux`` says otherwise). A class needs
``min_slots`` votes to be resolved; an RH class with fewer is pooled into
the nearest resolved drier class (none drier: the nearest resolved one),
whose window is then fitted over both classes' votes (``pooled_classes``);
with no class resolved the gas's overall statistics stand in at process
time. Design: docs/design/timelag-optimisation.md.

Periods (version 2): the record is cut where the metadata of the sonic or
of a gas analyser changes (``splits``) and at the days the user confirmed
(``period_breaks``: what ``fluxit assess changes`` proposed and the user
accepted, or what a field log says and the timeline cannot); each period
gets its own statistics, and the whole record's stand in where a period
leaves a gas unresolved. No cut, no periods: the file reads as before.

A user's version (decision 12) is fitted from the stored products only,
never from the high-frequency data and never with a re-reduce, and has two
more knobs: ``min_flux``, a gas's own minimum in place of the default one
(``votes``), and ``reach_s``, how far from zero a lag may be; a peak the
reduction found beyond it is sought again inside it in the stored
cross-correlations (``within_reach``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd

from fluxit.columns import column_base, column_role_id
from fluxit.constants import RU
from fluxit.species import is_sorbing, parse_species_form

TIMELAG_ASSESSMENT_VERSION = 2

# Summary column prefixes written by the reduction (recipe >= 7).
COL_ACTUAL = "timelag_actual_"
COL_METHOD = "timelag_method_"
COL_APPLIED = "timelag_applied_"
# Recipe >= 34 for a sorbing gas on a closed path, >= 39 for every gas: its
# first look -- the covariance peak up to 20 s for the sorbing gas, inside
# its physical window for any other, NaN on the edge -- which its lag
# statistics are taken from (``with_first_looks``); its timelag_actual_ is
# then the peak inside the window the reduction found from them.
COL_FIRSTLOOK = "timelag_firstlook_"
# Recipe >= 38: w'c' at that first look's peak, formed as cov_w_ is
# (``compensate_timelag._first_look_covariance``), NaN where the first look
# is: the flux its vote reads (``with_first_looks``), whatever lag the slot
# was then decided at.
COL_FIRSTCOV = "timelag_firstcov_"
# w'c' of the time-lag-compensated frame, as the reduction stores it
# (``onboard_products._add_covariances``).
COL_COV_W = "cov_w_"
# The methods that mean the covariance peak was found inside the window.
PEAK_METHODS = ("covmax", "covmax_pw", "optimized")


@dataclass
class TimelagConfig:
    """Knobs under ``raw.compensate_timelag.optimized.*``."""
    min_slots: int = 30            # peaks needed to resolve a gas or an RH class
    low_pct: float = 10.0         # window from these percentiles of the peaks ...
    high_pct: float = 90.0
    min_half_width_s: float = 0.3 # ... widened to at least this around the median
    rh_class_width: float = 10.0  # % RH per class for sorbing species
    peaks_only: bool = True       # use slots whose peak was inside the window
    start: str | None = None      # optional UTC bounds on the slots used
    end: str | None = None
    # Days on which the user says a lag changed: a processing choice that
    # cuts the periods here and touches nothing in the store. ISO dates are
    # local standard midnight; a full timestamp is UTC.
    period_breaks: list[str] = field(default_factory=list)
    # How far from zero a lag may be, in seconds, within the stored
    # cross-correlations' 20 s (onboard_products.CCF_MAX_LAG_S); None: as far
    # as the reduction looked. A peak found beyond it is sought again inside
    # it in the stored cross-correlations (``within_reach``).
    reach_s: float | None = None
    # Per species, lower case (``h2o``): the weakest kinematic flux |w'c'| a
    # half-hour may have and still vote for a window (``votes``), as the
    # reduction stores it in ``cov_w_<col>``: mol mol-1 m s-1 for a mixing
    # ratio or mole fraction (x ~41.6 mol m-3 of air near sea level at 20 C
    # gives mol m-2 s-1), mol m-2 s-1 for a molar density -- the spectral
    # assessment's ``min_cov_w_gas`` convention. A species absent takes the
    # spectral assessment's own minimum (``min_flux_for``), kinematic, and
    # for a molar density times the reduction's dry-air density; 0 lets
    # every half-hour with a peak vote.
    min_flux: dict[str, float] = field(default_factory=dict)


@dataclass
class ClassStats:
    """Lag statistics of one set of slots (a gas overall, or one RH class)."""
    rh_min: float | None
    rh_max: float | None
    n: int
    median_s: float
    window_min_s: float
    window_max_s: float
    resolved: bool

    @property
    def label(self) -> str:
        if self.rh_min is None:
            return "all"
        return f"rh{int(self.rh_min)}-{int(self.rh_max)}"


@dataclass
class ColumnResult:
    column: str                    # the VID, e.g. H2O_MIXING_RATIO@B
    species: str | None
    instrument: str | None
    sorbing: bool
    overall: ClassStats
    classes: list[ClassStats] = field(default_factory=list)
    # The weakest |cov_w_<col>| that voted (``min_flux_for``); None: no minimum.
    min_flux: float | None = None
    # {class too thin to resolve: the resolved class its votes went into}, by
    # label (``rh60-70``: ``rh50-60``); ``_pool_thin_classes``.
    pooled_classes: dict[str, str] = field(default_factory=dict)

    def stats_for_rh(self, rh: float | None) -> ClassStats:
        """The class holding ``rh`` when resolved, else the resolved class it
        was pooled into, else the overall statistics."""
        if self.sorbing and rh is not None and np.isfinite(rh):
            for c in self.classes:
                last = c is self.classes[-1]
                if c.rh_min <= rh < c.rh_max or (last and rh == c.rh_max):
                    if c.resolved:
                        return c
                    into = self.pooled_classes.get(c.label)
                    return next((t for t in self.classes if t.label == into), self.overall)
        return self.overall


@dataclass
class TimelagPeriod:
    start_utc: int
    end_utc: int | None          # exclusive; None = open-ended
    reason: str                  # timeline | confirmed
    n_slots: int
    columns: dict[str, ColumnResult]


@dataclass
class TimelagAssessmentResult:
    version: int
    config: TimelagConfig
    n_slots: int
    columns: dict[str, ColumnResult]         # the whole record: the fallback
    periods: list = field(default_factory=list)

    def column_at(self, col: str, ts_utc: int | None) -> ColumnResult | None:
        """The gas's statistics for the period holding ``ts_utc``, when it
        resolved the gas; else the whole record's."""
        if ts_utc is not None:
            for p in self.periods:
                if p.start_utc <= ts_utc and (p.end_utc is None or ts_utc < p.end_utc):
                    entry = p.columns.get(col)
                    if entry is not None and entry.overall.resolved:
                        return entry
                    break
        return self.columns.get(col)


def parse_break(value: str, utc_offset_s: int) -> int:
    """A ``period_breaks`` entry as a UTC epoch: a bare date is that day's
    local standard midnight, anything longer is parsed as UTC."""
    text = str(value).strip()
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2}(?::\d{2})?)Z?)?", text)
    if not m:
        raise ValueError(f"period_breaks: {value!r} is not an ISO date (2023-04-16) or "
                         "timestamp (2023-04-16T12:00:00)")
    d = date.fromisoformat(m.group(1))
    if m.group(2) is None:
        return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp()) - int(utc_offset_s)
    hh, mm, *ss = (int(x) for x in m.group(2).split(":"))
    return int(datetime(d.year, d.month, d.day, hh, mm, ss[0] if ss else 0, tzinfo=UTC).timestamp())


# ─────────────────────────────────────────────────────────────────────
# The fit
# ─────────────────────────────────────────────────────────────────────

def _stats(lags: np.ndarray, cfg: TimelagConfig, rh_min=None, rh_max=None) -> ClassStats:
    n = int(lags.size)
    if n == 0:
        return ClassStats(rh_min, rh_max, 0, float("nan"), float("nan"),
                          float("nan"), False)
    med = float(np.median(lags))
    lo = float(np.percentile(lags, cfg.low_pct))
    hi = float(np.percentile(lags, cfg.high_pct))
    lo = min(lo, med - cfg.min_half_width_s)
    hi = max(hi, med + cfg.min_half_width_s)
    return ClassStats(rh_min, rh_max, n, med, lo, hi, n >= cfg.min_slots)


def timelag_columns(summary_df: pd.DataFrame) -> list[str]:
    """The gas columns the reduction recorded lags for."""
    return sorted(c[len(COL_ACTUAL):] for c in summary_df.columns
                  if c.startswith(COL_ACTUAL))


def with_first_looks(summary_df: pd.DataFrame) -> pd.DataFrame:
    """The summary as the lag statistics read it: a gas with a first look
    (``timelag_firstlook_<col>``) has it as its peak (``timelag_actual_``),
    found where it is finite, on the edge where it is NaN, and where it was
    found, the covariance there (``timelag_firstcov_<col>``) as its flux
    (``cov_w_<col>``, which ``votes`` reads). Every other gas is as stored.
    The reduction derives its sorbing-gas windows from this view, and
    ``fluxit assess timelag`` fits it: a peak found inside a window that
    was itself derived from the peaks would narrow the window at every fit,
    and a flux taken at the lag a window then applied would move the votes
    the window came from, so that a refit at the defaults would not give
    the default back.
    """
    looks = [c[len(COL_FIRSTLOOK):] for c in summary_df.columns if c.startswith(COL_FIRSTLOOK)]
    if not looks:
        return summary_df
    df = summary_df.copy()
    for col in looks:
        lag = pd.to_numeric(df[COL_FIRSTLOOK + col], errors="coerce")
        found = np.isfinite(lag.to_numpy(dtype=float))
        df[COL_ACTUAL + col] = lag
        df[COL_METHOD + col] = np.where(found, "covmax", "default")
        if COL_FIRSTCOV + col in df.columns:
            # An edge first look keeps the stored flux: it votes only when a
            # reach finds it a peak (``within_reach``), at a lag no covariance
            # was stored for.
            stored = (pd.to_numeric(df[COL_COV_W + col], errors="coerce").to_numpy(dtype=float)
                      if COL_COV_W + col in df.columns else np.full(len(df), np.nan))
            first = pd.to_numeric(df[COL_FIRSTCOV + col], errors="coerce").to_numpy(dtype=float)
            df[COL_COV_W + col] = np.where(found, first, stored)
    return df


#: How near a stored lag must lie to a bound of the search to count as
#: inside it, in seconds: the stored lags are float32 (within 2e-6 s of the
#: lag out to 20 s), and no sampling interval comes near 1e-5 s.
_GRID_TOL_S = 1e-5


def within_reach(summary_df: pd.DataFrame, reach_s: float,
                 ccf: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]],
                 open_path_instruments: frozenset[str] | set[str] = frozenset(),
                 ) -> pd.DataFrame:
    """The lag view (``with_first_looks``) with every peak beyond ``reach_s``
    sought again inside it, in the stored cross-correlations; a copy.

    ``ccf`` is ``{col: {slot start, UTC epoch s: (lags_s, ccf)}}``, the lag
    positive where the gas lags w (``timelag_io.stored_lag_ccf``). For each
    column in it, a slot is sought again when its lag is finite and further
    from zero than the reach, or -- for a gas with a first look
    (``timelag_firstlook_<col>``) -- NaN: its first look sat on its window's
    edge, and a peak may lie inside a shorter reach. The search runs over
    [max(lower, -reach), min(upper, reach)] of the window the first look
    searched (``compensate_timelag.first_look_window_samples`` of the
    nominal; ``open_path_instruments`` are the open-path analysers' handles):
    for a sorbing gas on a closed path from the sorbing window's lower bound
    up to the reach, for any other its physical window; for a gas without a
    first look the window the reduction searched
    (``timelag_min_``/``timelag_max_``). The stored lag with the largest |ccf|
    in it is the peak (covmax): strictly inside the stored lags of the range,
    it is the slot's lag, method ``covmax``; on the first or last of them,
    with none in the range or no correlation stored for the slot, the lag is
    NaN and the method ``default``, and the slot does not vote, as a first
    look on the 20 s edge does not. Every other slot is left as it is, to
    the bit.

    A peak sought again beyond +/-2 s is placed on the stored grid, every 8th
    sample there (0.4 s at 20 Hz; ``onboard_products.CCF_SPARSE_STRIDE``): of
    the order of the windows' 0.3 s minimum half-width, and the price of
    never reading the high-frequency data.
    """
    from fluxit.steps.raw.compensate_timelag import (
        _sorbing_window_s,
        floors_at_zero,
        search_window_s,
    )

    df = summary_df.copy()
    if not len(df):
        return df
    epochs = summary_epochs(df)
    reach = float(reach_s)

    def numbers(name: str) -> np.ndarray:
        return (pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
                if name in df.columns else np.full(len(df), np.nan))

    for col, by_slot in ccf.items():
        if COL_ACTUAL + col not in df.columns:
            continue
        lag = numbers(COL_ACTUAL + col)
        first_look = COL_FIRSTLOOK + col in df.columns
        redo = np.isfinite(lag) & (np.abs(lag) > reach)
        if first_look:
            redo |= np.isnan(lag)
        rows = np.flatnonzero(redo)
        if not rows.size:
            continue
        nominal = numbers("timelag_nominal_" + col)     # signed, as the step reads it
        declared = numbers("timelag_declared_" + col) == 1.0
        lo_s, hi_s = numbers("timelag_min_" + col), numbers("timelag_max_" + col)
        is_open = column_role_id(col) in open_path_instruments
        sorbs = is_sorbing(parse_species_form(column_base(col))[0]) and not is_open
        found = np.full(rows.size, np.nan)
        for j, i in enumerate(rows):
            stored = by_slot.get(int(epochs[i]))
            if stored is None:
                continue
            if first_look and not np.isfinite(nominal[i]):
                lower = upper = np.nan
            elif first_look and sorbs:
                lower = _sorbing_window_s(nominal[i], floors_at_zero(is_open, declared[i]))[0]
                upper = reach
            elif first_look:
                # On the sample grid the first look rounded its window to.
                lower, upper = (_nearest(stored[0], b)
                                for b in search_window_s(nominal[i], is_open, False,
                                                         declared=bool(declared[i])))
            else:
                lower, upper = lo_s[i], hi_s[i]
            # np.maximum/np.minimum keep a NaN bound NaN: no stored lag is inside.
            found[j] = _peak_on_grid(stored[0], stored[1], np.maximum(lower, -reach),
                                     np.minimum(upper, reach))
        df.iloc[rows, df.columns.get_loc(COL_ACTUAL + col)] = found
        if COL_METHOD + col in df.columns:
            df.iloc[rows, df.columns.get_loc(COL_METHOD + col)] = np.where(
                np.isfinite(found), "covmax", "default")
    return df


def _nearest(lags: np.ndarray, x: float) -> float:
    """The stored lag nearest ``x``: a bound in seconds placed on the grid
    of samples the reduction searched (dense within +/-2 s, where every
    physical window lies)."""
    lags = np.asarray(lags, dtype=float)
    return float(lags[int(np.argmin(np.abs(lags - x)))]) if lags.size else float("nan")


def _peak_on_grid(lags: np.ndarray, values: np.ndarray, a: float, b: float) -> float:
    """The stored lag in [a, b] with the largest |value|, when it is neither
    the first nor the last stored lag of the range; NaN otherwise (the
    covmax-and-default rule of ``compensate_timelag._find_optimal_lag``)."""
    lags = np.asarray(lags, dtype=float)
    inside = (lags >= a - _GRID_TOL_S) & (lags <= b + _GRID_TOL_S)
    if not inside.any():
        return float("nan")
    order = np.argsort(lags[inside])
    grid = lags[inside][order]
    size = np.abs(np.asarray(values, dtype=float)[inside][order])
    if not np.isfinite(size).any():
        return float("nan")
    k = int(np.nanargmax(size))
    return float(grid[k]) if 0 < k < grid.size - 1 else float("nan")


def lag_windows_at(result: TimelagAssessmentResult, ts_utc: int | None,
                   rh: float | None) -> dict[str, tuple[float, float, float, str]]:
    """``{col: (window_min_s, window_max_s, median_s, class label)}`` for
    every gas the assessment resolved, at the slot starting ``ts_utc`` with
    classing RH ``rh``: its period's statistics (else the record's), for its
    RH class where it has classes (a sorbing gas on a closed path), else the
    gas's overall. A gas it does not resolve has no window."""
    out: dict[str, tuple[float, float, float, str]] = {}
    for col in result.columns:
        entry = result.column_at(col, ts_utc)
        if entry is None or not entry.overall.resolved:
            continue
        s = entry.stats_for_rh(rh)
        out[col] = (s.window_min_s, s.window_max_s, s.median_s, s.label)
    return out


def summary_epochs(summary_df: pd.DataFrame) -> np.ndarray:
    """The slots' start times as UTC epoch seconds."""
    ts = pd.to_datetime(summary_df["timestamp"])
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize("UTC")
    return ((ts - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy(np.int64)


def timelag_assessment(summary_df: pd.DataFrame, cfg: TimelagConfig,
                       open_path_instruments: frozenset[str] | set[str] = frozenset(),
                       *, splits=(), utc_offset_s: int = 0) -> TimelagAssessmentResult:
    """Per-gas (and per-RH-class) lag statistics from the reduction summary,
    for the whole record and per period.

    RH classes are built for sorbing species on closed-path analysers only:
    the RH dependence of the lag is sorption on the sampling line's walls,
    and an open-path analyser has no line. ``open_path_instruments`` holds
    the instrument handles (the part of the VID after ``@``) whose path
    type is open. ``splits`` are the times at which the metadata of an
    instrument involved changed; with ``cfg.period_breaks`` they cut the
    periods.
    """
    # The whole reduction's, so every period and a UI's drawing
    # (``assess_api._timelag_slots``) convert with one density (``votes``).
    density = dry_air_density(summary_df)
    df = summary_df
    if cfg.start or cfg.end:
        ts = pd.to_datetime(df["timestamp"])
        if cfg.start:
            df = df[ts >= pd.Timestamp(cfg.start)]
        if cfg.end:
            df = df[ts < pd.Timestamp(cfg.end)]
    columns = _columns_for(df, cfg, open_path_instruments, density)
    periods: list[TimelagPeriod] = []
    if len(df):
        epochs = summary_epochs(df)
        t_first, t_last = int(epochs.min()), int(epochs.max())
        cuts = {int(s) for s in splits if t_first < int(s) <= t_last}
        confirmed = {parse_break(b, utc_offset_s) for b in cfg.period_breaks}
        confirmed = {c for c in confirmed if t_first < c <= t_last}
        edges = [t_first, *sorted(cuts | confirmed), None]
        if len(edges) > 2:
            for a, b in pairwise(edges):
                m = (epochs >= a) & ((epochs < b) if b is not None else True)
                periods.append(TimelagPeriod(
                    int(a), None if b is None else int(b),
                    "confirmed" if a in confirmed else "timeline", int(m.sum()),
                    _columns_for(df[m], cfg, open_path_instruments, density)))
    return TimelagAssessmentResult(TIMELAG_ASSESSMENT_VERSION, cfg, len(df), columns, periods)


#: The dry-air molar density, mol m-3, that the default minima's kinematic
#: values stand for (``spectral_assessment.SpectralAssessmentConfig``: 4.8e-8
#: mol mol-1 m s-1 is 2 umol m-2 s-1 of CO2 at it): 101 325 Pa and 293.15 K,
#: about 41.6. A kinematic bound is converted with it for a molar-density
#: column only when the reduction holds no density of its own
#: (``in_column_unit``).
NOMINAL_DRY_AIR_DENSITY = 101325.0 / (RU * 293.15)


def dry_air_density(summary_df: pd.DataFrame) -> float | None:
    """The median over the reduction's half-hours of its own dry-air molar
    density, mol m-3 (``dry_air_molar_density``, the density the flux
    computation uses, fluxit-172), as a UI converts a typed minimum with
    it; None when the summary holds none."""
    if "dry_air_molar_density" not in summary_df.columns:
        return None
    rho = pd.to_numeric(summary_df["dry_air_molar_density"],
                        errors="coerce").to_numpy(dtype=float)
    rho = rho[np.isfinite(rho) & (rho > 0)]
    return float(np.median(rho)) if rho.size else None


def in_column_unit(kinematic: float, col: str, density: float | None = None) -> float:
    """A kinematic |w'c'|, mol mol-1 m s-1, in the unit the reduction stores
    ``cov_w_<col>`` in: as it is for a mixing ratio or a mole fraction; for a
    molar-density column, whose covariance is a flux in mol m-2 s-1, times
    ``density`` (``dry_air_density``, the whole reduction's median; with
    none, ``NOMINAL_DRY_AIR_DENSITY``). The one conversion of a kinematic
    bound to a gas column's covariance: the default time-lag minimum
    (``min_flux_for``) and the spectral assessment's ``min_cov_w_gas`` and
    ``max_cov_w_gas`` (``spectral_assessment.gas_cov_bounds``) take it."""
    _species, form = parse_species_form(column_base(col))
    if form == "MD":
        return kinematic * (density if density else NOMINAL_DRY_AIR_DENSITY)
    return kinematic


def min_flux_for(col: str, cfg: TimelagConfig,
                 density: float | None = None) -> float | None:
    """The weakest flux |``cov_w_<col>``| with which a half-hour votes for
    ``col``'s window, in the unit the reduction stores that covariance in:
    the species' entry in ``cfg.min_flux``, else the spectral assessment's
    own minimum for it (``spectral_assessment.default_min_cov_w_gas``: about
    |LE| 20 W m-2 for H2O, 2 umol m-2 s-1 for CO2, 10 nmol m-2 s-1 for CH4,
    1 nmol m-2 s-1 for N2O and any other gas). That default is a kinematic |w'c'|, mol
    mol-1 m s-1, converted to the column's unit with ``density``
    (``in_column_unit``: for a molar-density column, a flux in mol m-2 s-1).
    A ``cfg.min_flux`` entry is taken as it is, already in the column's
    unit. None, no minimum, for a column that names no species or a minimum
    of 0. Below it a covariance peak is too often the noise's, not the lag's.
    """
    species, _form = parse_species_form(column_base(col))
    if not species:
        return None
    key = species.lower()
    if key in cfg.min_flux:
        minimum = float(cfg.min_flux[key])
    else:
        # Imported here: spectral_assessment imports from this module, and
        # the per-slot time-lag steps that import this one need none of it.
        from fluxit.steps.flux.spectral_assessment import default_min_cov_w_gas
        minimum = in_column_unit(float(default_min_cov_w_gas(key)), col, density)
    return minimum if minimum > 0 else None


def votes(df: pd.DataFrame, col: str, cfg: TimelagConfig,
          density: float | None = None) -> np.ndarray:
    """Which half-hours vote for ``col``'s window, a bool per row: a finite
    lag; found at a covariance peak, when ``peaks_only``; and a flux
    |``cov_w_<col>``| of at least ``min_flux_for(col, cfg, density)`` (a
    half-hour without one does not vote) -- in the lag view, a first look's
    own (``with_first_looks``). ``density`` is the whole reduction's
    ``dry_air_density``; None takes it from ``df``. The one selection the
    statistics, the changes assessment and a UI's drawing take
    (``assess_api._timelag_slots``)."""
    lag = pd.to_numeric(df[COL_ACTUAL + col], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(lag)
    if cfg.peaks_only and (COL_METHOD + col) in df.columns:
        method = df[COL_METHOD + col].astype(str).str.lower().to_numpy()
        ok &= np.isin(method, PEAK_METHODS)
    if density is None:
        density = dry_air_density(df)
    minimum = min_flux_for(col, cfg, density)
    if minimum is not None:
        cov = (pd.to_numeric(df[COL_COV_W + col], errors="coerce").to_numpy(dtype=float)
               if (COL_COV_W + col) in df.columns else np.full(len(df), np.nan))
        ok &= np.abs(cov) >= minimum                 # NaN compares False: no vote
    return ok


def _columns_for(df: pd.DataFrame, cfg: TimelagConfig, open_path_instruments,
                 density: float | None) -> dict[str, ColumnResult]:
    rh = pd.to_numeric(df["rh"], errors="coerce").to_numpy(dtype=float) \
        if "rh" in df.columns else np.full(len(df), np.nan)

    columns: dict[str, ColumnResult] = {}
    for col in timelag_columns(df):
        lag = pd.to_numeric(df[COL_ACTUAL + col], errors="coerce").to_numpy(dtype=float)
        ok = votes(df, col, cfg, density)
        species, _form = parse_species_form(column_base(col))
        sorbing = (is_sorbing(species)
                   and column_role_id(col) not in open_path_instruments)
        overall = _stats(lag[ok], cfg)
        classes: list[ClassStats] = []
        pooled: dict[str, str] = {}
        if sorbing:
            width = float(cfg.rh_class_width)
            edges = np.arange(0.0, 100.0 + 1e-9, width)
            members: list[np.ndarray] = []
            for lo, hi in pairwise(edges):
                last = hi >= 100.0 - 1e-9
                in_class = ok & np.isfinite(rh) & (rh >= lo) & ((rh < hi) | (last & (rh == hi)))
                members.append(in_class)
                classes.append(_stats(lag[in_class], cfg, float(lo), float(hi)))
            classes, pooled = _pool_thin_classes(classes, members, lag, cfg)
        columns[col] = ColumnResult(col, species, column_role_id(col), sorbing,
                                    overall, classes, min_flux_for(col, cfg, density), pooled)
    return columns


def _pool_thin_classes(classes: list[ClassStats], members: list[np.ndarray],
                       lag: np.ndarray, cfg: TimelagConfig,
                       ) -> tuple[list[ClassStats], dict[str, str]]:
    """Every RH class too thin to resolve on its own votes (fewer than
    ``min_slots``, none at all included) pooled into the nearest class that
    resolves on its own and is drier, or, with none drier, the nearest one:
    the target's window is fitted again over its votes and theirs, and a
    half-hour of the thin class takes it (``ColumnResult.stats_for_rh``).
    Sorption makes the lag change with RH, so the neighbouring class in RH
    is the nearest in lag, and the thin class's own votes still shape the
    window it gets; drier first, as the spectral assessment pools a thin
    humid class into the one below it.

    ``members`` holds each class's voting rows. Returns the classes (each
    target refitted, a thin class with its own statistics, unresolved) and
    {thin label: target label}; with no class resolved, the classes as they
    are and nothing pooled (the overall statistics stand in)."""
    resolved = [i for i, c in enumerate(classes) if c.resolved]
    if not resolved:
        return classes, {}
    into: dict[int, int] = {}
    for i, c in enumerate(classes):
        if not c.resolved:
            drier = [j for j in resolved if j < i]
            into[i] = drier[-1] if drier else resolved[0]
    out = list(classes)
    for j in sorted(set(into.values())):
        voters = members[j].copy()
        for i, target in into.items():
            if target == j:
                voters |= members[i]
        out[j] = _stats(lag[voters], cfg, classes[j].rh_min, classes[j].rh_max)
    return out, {classes[i].label: classes[j].label for i, j in sorted(into.items())}


def describe(result: TimelagAssessmentResult) -> str:
    lines = [f"slots in summary: {result.n_slots}"]
    _describe_columns(result.columns, result.config, lines)
    for p in result.periods:
        def _fmt(t):
            return ("open" if t is None
                    else datetime.fromtimestamp(int(t), tz=UTC).strftime("%Y-%m-%d %H:%M"))
        lines.append(f"period {_fmt(p.start_utc)} -> {_fmt(p.end_utc)} ({p.reason}), {p.n_slots} slot(s)")
        _describe_columns(p.columns, result.config, lines, indent="  ")
    return "\n".join(lines)


def _describe_columns(columns, cfg: TimelagConfig, lines: list, indent: str = "") -> None:
    for col, r in columns.items():
        o = r.overall
        state = ("resolved" if o.resolved
                 else f"UNRESOLVED (< {cfg.min_slots} peaks): no window, the lag searched "
                      "round the nominal (the reduction's first look)")
        minimum = "" if r.min_flux is None else f"  votes with |w'c'| >= {r.min_flux:.3g}"
        lines.append(f"{indent}{col}: n={o.n} median={o.median_s:.3f} s "
                     f"window=[{o.window_min_s:.3f}, {o.window_max_s:.3f}] s  {state}{minimum}")
        for c in r.classes:
            into = r.pooled_classes.get(c.label)
            tag = ("" if c.resolved else f"  (pooled into {into})" if into
                   else "  (unresolved -> overall)")
            if c.n:
                lines.append(f"{indent}    {c.label:>9}: n={c.n:<5} median={c.median_s:.3f} s "
                             f"window=[{c.window_min_s:.3f}, {c.window_max_s:.3f}]{tag}")
            else:
                lines.append(f"{indent}    {c.label:>9}: n=0{tag}")


# ─────────────────────────────────────────────────────────────────────
# Serialisation (the JSON the process phase reads)
# ─────────────────────────────────────────────────────────────────────

def _stats_dict(s: ClassStats) -> dict[str, Any]:
    return {"rh_min": s.rh_min, "rh_max": s.rh_max, "n": s.n, "median_s": s.median_s,
            "window_min_s": s.window_min_s, "window_max_s": s.window_max_s,
            "resolved": s.resolved}


def _stats_from(d: dict[str, Any]) -> ClassStats:
    return ClassStats(d.get("rh_min"), d.get("rh_max"), int(d["n"]),
                      float(d["median_s"]), float(d["window_min_s"]),
                      float(d["window_max_s"]), bool(d["resolved"]))


def _columns_dict(columns: dict[str, ColumnResult]) -> dict[str, Any]:
    return {
        col: {
            "column": r.column, "species": r.species, "instrument": r.instrument,
            "sorbing": r.sorbing, "min_flux": r.min_flux,
            "overall": _stats_dict(r.overall),
            "classes": [_stats_dict(c) for c in r.classes],
            "pooled_classes": dict(r.pooled_classes),
        } for col, r in columns.items()
    }


def _columns_from(d: dict[str, Any]) -> dict[str, ColumnResult]:
    columns = {}
    for col, r in (d or {}).items():
        minimum = r.get("min_flux")
        columns[col] = ColumnResult(
            r["column"], r.get("species"), r.get("instrument"), bool(r.get("sorbing")),
            _stats_from(r["overall"]), [_stats_from(c) for c in r.get("classes", [])],
            None if minimum is None else float(minimum),
            {str(k): str(v) for k, v in (r.get("pooled_classes") or {}).items()})
    return columns


def as_dict(result: TimelagAssessmentResult) -> dict[str, Any]:
    return {
        "version": result.version,
        "config": result.config.__dict__,
        "n_slots": result.n_slots,
        "columns": _columns_dict(result.columns),
        "periods": [{"start_utc": p.start_utc, "end_utc": p.end_utc, "reason": p.reason,
                     "n_slots": p.n_slots, "columns": _columns_dict(p.columns)}
                    for p in result.periods],
    }


def from_dict(d: dict[str, Any]) -> TimelagAssessmentResult:
    """A version 1 file (no periods) reads as one open period; ``n_runs``
    is the key's name in files written before 2026-09-22."""
    cfg = TimelagConfig(**{k: v for k, v in (d.get("config") or {}).items()
                           if k in TimelagConfig.__dataclass_fields__})
    periods = [TimelagPeriod(int(p["start_utc"]), None if p.get("end_utc") is None else int(p["end_utc"]),
                             str(p.get("reason", "timeline")), int(p.get("n_slots", p.get("n_runs", 0))),
                             _columns_from(p.get("columns")))
               for p in (d.get("periods") or [])]
    return TimelagAssessmentResult(int(d.get("version", 1)), cfg,
                                   int(d.get("n_slots", d.get("n_runs", 0))),
                                   _columns_from(d.get("columns")), periods)
