"""Timelag compensation driver and methods.

Aligns gas-analyzer signals with sonic anemometer signals by shifting
(rolling) each gas column by the appropriate timelag.  Six methods:

1. **constant** — apply the nominal lag (electronic + physical delay from
   metadata, with optional per-species and per-VID overrides in config).
2. **covmax** — covariance maximization within a search window, defaulting
   to the nominal lag when the optimum falls too close to the window edge.
3. **covmax_pw** — same as covmax but preceded by first-order differencing
   (pre-whitening) of both signals before computing the cross-covariance.
4. **optimized** — covmax inside the window the record's own lags give the
   gas (per RH class for a sorbing gas on a closed path), falling back to
   the record's typical lag. The default (:data:`DEFAULT_METHOD`).
5. **vitale_pw** — Vitale et al. (2024) AR pre-whitening with 4-combination
   CCF (scalar-W and scalar-T). See ``compensate_timelag_vitale.py``.
6. **vitale_pwb** — same as vitale_pw with block-bootstrap, MAP lag
   estimation and 95% HDI uncertainty. For weak-signal fluxes.

Why a lag at all, and why ``optimized`` by default. A scalar is measured
where the air reaches the analyser, w where it crosses the sonic: on a
closed path the air takes the tube's transit time to reach the cell, on an
open path the eddy crosses the separation between the two paths at the
wind's speed. The covariance at lag 0 is therefore taken between two
samples of different air and underestimates the flux. The transit time is
the tube's volume over the flow, so it drifts with the flow (a filter
clogging, a pump wearing), and a sorbing gas (``sorbing`` in
``species.ini``: H2O, NH3) is held on the tube walls longer the more humid
the air -- on BE-Dor's closed path in autumn 2024 (the bench's station
long) H2O lagged beyond 1 s in 2,593 of 2,920 half-hours (fluxit-166), and
the default assessment's H2O windows run
from 0.15-0.75 s at RH 50-60 % to 1.25-4.65 s at RH 90-100 % where CO2's
lies at -0.10 to 0.50 s (fluxit-175). So no fixed lag fits, and a lag found
half-hour by half-hour in a wide window finds the noise's peak whenever the
flux is weak. ``optimized`` takes the window from the record's own lags,
found by the reduction over every half-hour of strong enough flux, and
searches each half-hour only there; on the window's edge -- the peak is not
inside it -- the class's median lag stands in, a measured value rather
than a nominal from geometry.

Every peak ``optimized`` and the reduction seek is the plain signals'
covariance maximum (fluxit-193, which reverted fluxit-188's first
differences; docs/design/timelag-optimisation.md, decisions 4 and 18). For
water in a tube, sorption delays the signal by a different time at each
frequency: covariance maximisation removes as much of that delay as one
shift can, where the flux is carried, and when it fails the failure shows
at the window's edge. A peak sought on first differences follows the fast
part of the signal, which sorption delays least, so it finds the air's
transit time and leaves the rest of the delay to the spectral correction.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import pandas as pd

from fluxit.columns import column_base, column_role_id, resolve_column
from fluxit.lagsums import lagged_cov_centred
from fluxit.metadata import resolve_sampling_frequency
from fluxit.species import is_sorbing, parse_species_form
from fluxit.units import wrap_res_quantities
from fluxit.utils import _load_callable_from_str

logger = logging.getLogger("fluxit")

# Species with highly variable timelags in closed-path systems due to
# adsorption/desorption on tubing walls. Declared per species in species.ini
# as ``sorbing``; `is_sorbing` is the only reader, here and in the timelag
# assessment and the spectral corrections, so adding a sorbing gas is a
# registry edit rather than three code edits.

# Variable bases that are housekeeping/diagnostic — not science signals.
# These are never timelag-compensated even if they come from a GA; the
# single definition lives in fluxit.columns.
#
# INVARIANT: per-gas lag shifting breaks sample-by-sample alignment
# between each shifted gas column and every unshifted column (the other
# gases, these instrumental columns, the wind). Any cross-column
# sample-wise operation — MF→MR conversion using H2O, or the closed-path
# MD→MF conversion via cell T/P — MUST run BEFORE this step.
# Slot-level operations (means, the w↔scalar covariances) downstream are
# unaffected by design: aligning w with each scalar is the purpose of
# the shift.
from fluxit.columns import INSTRUMENTAL_BASES as _HOUSEKEEPING_BASES
from fluxit.config import DEFAULT_FAILURE_POLICY

# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def _gasanalyzer_path_type(md: dict, inst_handle: str) -> str:
    from fluxit.instruments import gas_path_type
    return gas_path_type(md, inst_handle)


def _select_timelag_columns(d: pd.DataFrame) -> list[str]:
    """Return gas-analyzer science columns that need timelag compensation.

    Excludes housekeeping/diagnostic columns (cell temp, pressure, diagnostics).
    """
    vid_type_map = d.attrs.get("vid_type_map", {}) or {}
    out = []
    for col in d.columns:
        if vid_type_map.get(col) != "gas_analyzer":
            continue
        if d[col].dtype.kind not in "iufc":
            continue
        base = column_base(col)
        if base in _HOUSEKEEPING_BASES:
            continue
        out.append(col)
    return out


def _tube_transit_time(block: dict, specs: dict | None = None) -> float | None:
    """Estimate tube + cell transit time in ms from geometry metadata.

    Tube geometry: tube_length (cm), tube_inner_diam (mm), flow_rate (L/min).
    Cell geometry: path_length (mm) and path_width (mm) from instrument database.
    Returns None if tube geometry fields are missing or invalid.
    """
    try:
        length_cm = float(block.get("tube_length", 0) or 0)
        diam_mm = float(block.get("tube_inner_diam", 0) or 0)
        flow_lpm = float(block.get("flow_rate", 0) or 0)
    except (ValueError, TypeError):
        return None
    if length_cm <= 0 or diam_mm <= 0 or flow_lpm <= 0:
        return None

    import math
    flow_cm3_per_s = flow_lpm * 1000.0 / 60.0   # L/min -> cm³/s

    # Tube transit time
    radius_cm = diam_mm / 20.0          # mm -> cm, then /2
    tube_vol_cm3 = math.pi * radius_cm**2 * length_cm
    tube_ms = tube_vol_cm3 / flow_cm3_per_s * 1000.0

    # Cell transit time (from instrument database specs)
    cell_ms = 0.0
    if specs:
        try:
            cell_length_mm = float(specs.get("path_length", 0) or 0)
            cell_diam_mm = float(specs.get("path_width", 0) or 0)
            if cell_length_mm > 0 and cell_diam_mm > 0:
                cell_r_cm = cell_diam_mm / 20.0
                cell_length_cm = cell_length_mm / 10.0
                cell_vol_cm3 = math.pi * cell_r_cm**2 * cell_length_cm
                cell_ms = cell_vol_cm3 / flow_cm3_per_s * 1000.0
        except (ValueError, TypeError):
            pass

    return tube_ms + cell_ms


def _nominal_lag(md: dict, cfg, col: str) -> float:
    """Resolve the nominal timelag for *col* in milliseconds.

    Priority:
    1. Per-VID override in config: ``raw.compensate_timelag.nominal.{col}``
    2. Per-species physical_delay in metadata: ``instrument.X.physical_delay.{species}``
       + electronic_delay
    3. Instrument-level electronic_delay + physical_delay
    4. Tube geometry estimate (tube_length, tube_inner_diam, flow_rate)
       + electronic_delay   [closed-path only]
    """
    return _resolve_nominal(md, cfg, col)[0]


def nominal_declared(md: dict, cfg, col: str) -> bool:
    """Whether *col*'s nominal lag is declared (``_nominal_lag``'s steps 1-3:
    the project's per-VID nominal, the metadata's ``physical_delay.<GAS>``
    or ``physical_delay``) rather than estimated by fluxit from the tube
    (step 4) or absent (the electronic delay alone). A declared nominal of
    either sign lifts a closed path's floor of 0 (``floors_at_zero``)."""
    return _resolve_nominal(md, cfg, col)[1]


def _resolve_nominal(md: dict, cfg, col: str) -> tuple[float, bool]:
    """``(nominal lag in ms, declared)`` for *col*, in ``_nominal_lag``'s
    priority; ``declared`` as ``nominal_declared`` takes it."""
    base = column_base(col)
    inst_handle = column_role_id(col)
    species, _ = parse_species_form(base)

    # 1. Per-VID config override (total lag in ms)
    vid_key = f"raw.compensate_timelag.nominal.{col}"
    vid_override = cfg.get(vid_key) if cfg is not None else None
    if vid_override is not None:
        try:
            return float(vid_override), True
        except (ValueError, TypeError):
            pass

    # 2 & 3 & 4. From instrument metadata
    block = md.get(f"instrument.{inst_handle}", {}) if inst_handle else {}
    if not isinstance(block, dict):
        block = {}

    electronic = 0.0
    try:
        electronic = float(block.get("electronic_delay", 0) or 0)
    except (ValueError, TypeError):
        pass

    # 2. Per-species physical_delay override
    if species and inst_handle:
        # In structured md, dotted keys under instrument sections get split
        # into nested dicts. Look up both the flat and nested forms.
        species_key = f"physical_delay.{species}"
        species_val = block.get(species_key)
        if species_val is None:
            # Nested form: md["instrument.X.physical_delay"]["SPECIES"]
            nested = md.get(f"instrument.{inst_handle}.physical_delay", {})
            if isinstance(nested, dict):
                species_val = nested.get(species)
        if species_val is not None:
            try:
                return electronic + float(species_val), True
            except (ValueError, TypeError):
                pass

    # 3. Instrument-level physical_delay
    phys_val = block.get("physical_delay")
    if phys_val is not None:
        try:
            physical = float(phys_val)
            return electronic + physical, True
        except (ValueError, TypeError):
            pass

    # 4. Tube geometry fallback (closed-path only)
    path_type = str(block.get("path_type") or "").strip().lower()
    if path_type == "closed":
        from fluxit.instruments import resolve_ga_specs
        specs = resolve_ga_specs(md, inst_handle) if inst_handle else {}
        transit = _tube_transit_time(block, specs)
        if transit is not None:
            logger.debug(
                "nominal lag for %s: using tube+cell geometry estimate %.1f ms",
                col, transit,
            )
            return electronic + transit, False

    return electronic, False


def _nominal_lag_samples(md: dict, cfg, col: str, fs: float) -> int:
    """Nominal lag in samples (rounded to nearest integer)."""
    lag_ms = _nominal_lag(md, cfg, col)
    return int(round(lag_ms / 1000.0 * fs))


_WINDOW_SAFETY_S = 0.3

#: The reduction's first look at a sorbing gas on a closed path, in seconds
#: (recipe key; unset in ``process``, whose covmax keeps the fixed window of
#: ``search_window_s``): the gas is searched from that window's lower bound
#: up to this lag. Set, it makes the step the reduction's: every gas gets a
#: first look (``first_look_window_samples``; any other gas in its physical
#: window), so that the time-lag assessment of those first looks finds the
#: windows the reduction then decides every gas in
#: (``reduce._default_timelag_assessment``; fluxit-156, -182).
FIRST_LOOK_KEY = "raw.compensate_timelag.sorbing_first_look_s"

#: Where the reduction hands a slot the windows found for its gases:
#: ``md[LAG_WINDOWS_MD_KEY] = {col: (min_s, max_s, median_s, class)}``.
LAG_WINDOWS_MD_KEY = "_timelag_windows"


def floors_at_zero(is_open: bool, declared: bool) -> bool:
    """Whether a gas's lag window stops at 0: on a closed path, unless its
    nominal lag is declared (``nominal_declared``), whatever its sign. The
    floor says a closed path cannot see the air before the sonic does; a
    declared nominal says where the records place the gas against w, and an
    artificial shift in the data -- the logger writing w later than the
    analyser (fluxit-232) -- can put it anywhere, so the window is placed
    round the declaration and nothing else (Grey, 24 Nov, fluxit-244). A
    nominal fluxit estimates itself from the tube is not a declaration and
    keeps the floor."""
    return not is_open and not declared


def _lower_bound_s(nominal_s: float, floored: bool) -> float:
    """A closed path's lower bound, in seconds: 2 s below the nominal,
    floored at 0 where ``floored`` (``floors_at_zero``)."""
    lower = nominal_s - 2.0
    return max(0.0, lower) if floored else lower


def _sorbing_window_s(nominal_s: float, floored: bool) -> tuple[float, float]:
    """The fixed window for a sorbing gas on a closed path, in seconds, round
    the signed nominal: nominal - 2 s to nominal + 10 x |nominal| + 0.3 s,
    the lower bound floored at 0 unless the nominal is declared
    (``floored``, ``floors_at_zero``). The lower bound is the passive gases'
    (``search_window_s``); the upper one leaves room for the time the gas
    spends held on the tube walls, which grows with RH to several times the
    transit time (BE-Dor's H2O, autumn 2024: RH 50-60 % lags 0.15-0.75 s,
    RH 90-100 % lags 1.25-4.65 s; fluxit-175)."""
    return (_lower_bound_s(nominal_s, floored),
            nominal_s + 10.0 * abs(nominal_s) + _WINDOW_SAFETY_S)


def first_look_window_samples(nominal_ms: float, fs: float, first_look_s: float, *,
                              is_open: bool, sorbs: bool, declared: bool) -> tuple[int, int]:
    """The first look's window in samples, from where the gas's lag can
    physically be (``search_window_s``), round the signed nominal. A sorbing
    gas on a closed path: the sorbing window's lower bound
    (``_sorbing_window_s``), and the larger of its upper bound and
    ``first_look_s`` -- the time the gas is held on the walls has no bound
    the geometry gives. Any other gas: its physical window itself, the
    tube's (0 to 3 x the transit time + 0.3 s) or the separation's (the
    nominal +/-(2 x max(|nominal|, 0.3 s) + 0.3 s)): the transport delay has no other
    source, and on station long CO2's peaks lie inside its 0-0.8 s with
    none between 0.8 and 2 s (fluxit-173). ``declared``
    (``nominal_declared``) lifts a closed path's floor of 0."""
    nominal_s = nominal_ms / 1000.0
    if sorbs and not is_open:
        lo_s, hi_s = _sorbing_window_s(nominal_s, floors_at_zero(is_open, declared))
        lo, hi = int(round(lo_s * fs)), int(round(hi_s * fs))
        return lo, max(hi, int(round(first_look_s * fs)))
    lo_s, hi_s = search_window_s(nominal_s, is_open, False, declared=declared)
    return round(lo_s * fs), round(hi_s * fs)


def assessed_window_samples(window_min_s: float, window_max_s: float, median_s: float,
                            fs: float, floored: bool) -> tuple[int, int, int]:
    """``(lag_min, lag_max, centre)`` in samples of a window the time-lag
    assessment found. ``floored`` (``floors_at_zero``): a closed path's lag
    cannot be negative unless a nominal is declared (the covmax rules floor
    it at 0 too); the percentile window widened around a small median can
    reach below zero."""
    centre = round(median_s * fs)
    lag_min = round(window_min_s * fs)
    lag_max = round(window_max_s * fs)
    if floored:
        lag_min = max(lag_min, 0)
        centre = max(centre, 0)
        lag_max = max(lag_max, lag_min + 1)
    return lag_min, lag_max, centre


def windowed_in_first_look(window: tuple[float, float, float, str], fs: float,
                           wide: tuple[int, int], floored: bool) -> tuple[int, int, int]:
    """An assessed window of a gas, in samples, clipped to its first look's
    window ``wide``: the decision is taken on the first look's covariances,
    so that a lag found strictly inside both is the same lag to the last
    bit, and the lag stays where it can physically be. ``floored`` as
    ``assessed_window_samples`` takes it."""
    lo, hi, centre = assessed_window_samples(window[0], window[1], window[2], fs, floored)
    lo = min(max(lo, wide[0]), wide[1] - 1)
    hi = max(min(hi, wide[1]), lo + 1)
    return lo, hi, centre


def _first_look_s(cfg) -> float | None:
    """The recipe's first-look reach in seconds, or None (``process``)."""
    val = cfg.get(FIRST_LOOK_KEY) if cfg is not None else None
    try:
        reach = float(val) if val not in (None, "") else None
    except (TypeError, ValueError):
        reach = None
    return reach if reach is not None and reach > 0 else None


def _first_look_of(md: dict, col: str, fs: float, nominal_ms: float,
                   first_look_s: float, declared: bool) -> tuple[tuple[int, int], bool]:
    """``(window in samples, floored)`` of ``col``'s first look
    (``first_look_window_samples``; ``floors_at_zero``); a path not declared
    open is closed, as ``_search_window_samples`` takes it."""
    species, _form = parse_species_form(column_base(col))
    is_open = _gasanalyzer_path_type(md, column_role_id(col)) == "open"
    return (first_look_window_samples(nominal_ms, fs, first_look_s, is_open=is_open,
                                      sorbs=is_sorbing(species), declared=declared),
            floors_at_zero(is_open, declared))


def _search_window_samples(md: dict, cfg, col: str, fs: float,
                           nominal_ms: float, declared: bool) -> tuple[int, int]:
    """Search window bounds (min_lag, max_lag) in absolute samples:
    :func:`search_window_s` from the unrounded, signed nominal lag, each
    bound then rounded to the sample grid (rounding the nominal first would
    move both bounds by up to half a sample, and the sorbing upper bound by
    eleven times that)."""
    species, _ = parse_species_form(column_base(col))
    min_s, max_s = search_window_s(nominal_ms / 1000.0,
                                   _gasanalyzer_path_type(md, column_role_id(col)) == "open",
                                   is_sorbing(species), declared=declared)
    return round(min_s * fs), round(max_s * fs)


def search_window_s(nominal_s: float, is_open: bool, is_sticky: bool, *,
                    declared: bool) -> tuple[float, float]:
    """``_search_window_samples``' window in seconds, before rounding to
    samples, from the nominal lag (s, signed: positive where the gas lags
    w), whether the analyser is open path, whether the gas sorbs and
    whether the nominal is declared (``nominal_declared``). The spectral
    assessment reads it to re-seek a process covmax lag in the stored
    cross-correlations.

    The bounds follow from where the lag can physically be, round the
    nominal (``_nominal_lag``: the declared delays, else the tube's volume
    over its flow). The nominal keeps its sign: a station whose records are
    shifted against w by a fixed offset declares it, and the window is
    placed round it (fluxit-242, -244). Without a declared nominal it is
    the tube's transit time or 0, never negative:

    - closed path, a passive gas (CO2, CH4, N2O, ...): from
      max(0, nominal - 2 s) -- a closed path cannot see the air before the
      sonic does, and 2 s of slack covers a faster flow or a nominal declared
      too long -- to nominal + 2 x |nominal| + 0.3 s: the transit time is
      volume over flow, so a flow fallen to a third (a filter clogging, a
      pump wearing) triples it, and 0.3 s more keeps the window open where
      the nominal is small or unknown (a nominal of 0 still searches 0 to
      0.3 s). A declared nominal of either sign lifts the floor of 0
      (``floors_at_zero``): the window then reaches 2 s below it;
    - closed path, a sorbing gas: the same lower bound, the upper one at
      nominal + 10 x |nominal| + 0.3 s (``_sorbing_window_s``) for the time
      the gas is held on the walls in humid air;
    - open path: centred on the nominal, nominal +/-(2 x max(|nominal|,
      0.3 s) + 0.3 s): +/-0.9 s round 0 when the nominal is 0. The lag is
      the separation between the two paths crossed at the wind's speed, so
      its sign follows the wind's direction across the separation and its
      size grows as the wind along it weakens; a declared nominal moves the
      whole window by the records' fixed offset, and an offset smaller than
      0.3 s does not narrow it (the offset says nothing of the separation).

    These windows are what ``covmax`` searches, what ``optimized`` searches
    for a gas its assessment does not resolve, and what the reduction
    searches a passive gas or an open path's gas in for the record the
    assessment is fitted to (a sorbing gas on a closed path is looked for
    up to 20 s there, ``FIRST_LOOK_KEY``)."""
    safety = _WINDOW_SAFETY_S
    if is_open:
        # Open-path: symmetric window round the nominal, from the separation
        # (an unknown nominal, NaN, is taken as 0, as it always was). A
        # declared offset moves the window; it never narrows it below the
        # 0.3 s separation scale an undeclared one gets.
        centre = float(nominal_s) if np.isfinite(nominal_s) else 0.0
        sep_s = max(abs(centre), 0.3)
        min_s = centre - sep_s * 2.0 - safety
        max_s = centre + sep_s * 2.0 + safety
    elif is_sticky:
        # Closed-path sticky species (H2O): wide window (mult=10)
        min_s, max_s = _sorbing_window_s(nominal_s, not declared)
    else:
        # Closed-path passive gases (CO2, CH4, ...): moderate window (mult=2)
        min_s = _lower_bound_s(nominal_s, not declared)
        max_s = nominal_s + 2.0 * abs(nominal_s) + safety
    return min_s, max_s


def _inherit_settings(cfg) -> tuple[str | None, float]:
    """``(donor species, refinement half-window in s)`` from
    ``raw.compensate_timelag.inherit_from`` / ``inherit_refine_s``."""
    donor = cfg.get("raw.compensate_timelag.inherit_from") if cfg is not None else None
    donor = str(donor).strip().upper() if donor is not None else ""
    if donor in {"", "NONE", "OFF", "FALSE", "0"}:
        donor = None
    refine = cfg.get("raw.compensate_timelag.inherit_refine_s") if cfg is not None else None
    try:
        refine_s = float(refine) if refine is not None else DEFAULT_INHERIT_REFINE_S
    except (ValueError, TypeError):
        refine_s = DEFAULT_INHERIT_REFINE_S
    return donor, max(0.0, refine_s)


def _slot_rh(cfg, md: dict, d: pd.DataFrame, res) -> float | None:
    """Relative humidity [%] of the run, for choosing an RH class: the
    slot's classing RH, ``onboard_products.classing_rh``.

    Biomet RH when the run uses it for thermodynamics; else the estimate
    from the run's own H2O (an open path's molar density included) and sonic
    temperature means at thermodynamics' pressure (``thermodynamics.
    slot_pressure``: the biomet PA, else the frame's PA mean, else the
    elevation's; task 097) -- the RH the reduction stored as ``rh``, the
    assessment classed by and the spectral correction looks fc(RH) up at,
    so a run lands in the class it was assessed in. Never a raw-file RH
    column, and never ``P`` as pressure (biomet's precipitation).
    """
    from fluxit.onboard_products import classing_rh, slot_mean
    bm = d.attrs.get("_biomet_slot") or getattr(res, "bm", None) or {}
    sa_id = d.attrs.get("sa_handle", "")
    t_col = resolve_column(d, "T_SONIC", sa_id)
    h2o_col = (resolve_column(d, "H2O_MIXING_RATIO")
               or resolve_column(d, "H2O_MOLE_FRACTION")
               or resolve_column(d, "H2O_MOLAR_DENSITY"))
    p_col = resolve_column(d, "PA")
    site = md.get("Site") if isinstance(md.get("Site"), dict) else {}
    # The EC system's air temperatures, which thermodynamics takes before the
    # sonic where there is no biomet TA (task 101).
    ec_ta = {c: m for c in d.columns
             if column_base(c) in ("TA", "T_AIR", "AIR_TEMPERATURE")
             and (m := slot_mean(pd.to_numeric(d[c], errors="coerce").to_numpy(dtype=float)))
             is not None}
    rh, _source = classing_rh(
        cfg, bm if isinstance(bm, dict) else {},
        h2o_mean=slot_mean(d[h2o_col].to_numpy(dtype=float)) if h2o_col else None,
        h2o_form=parse_species_form(column_base(h2o_col))[1] if h2o_col else None,
        t_sonic_k=slot_mean(d[t_col].to_numpy(dtype=float)) if t_col else None,
        p_pa=slot_mean(d[p_col].to_numpy(dtype=float)) if p_col else None,
        elevation_m=site.get("elevation"),
        ec_ta=ec_ta, sonic_id=sa_id or None,
    )
    return rh


@dataclass
class _LagDecision:
    """What the step decided for one gas column, before any shift is applied."""
    col: str
    lag: int                  # applied lag, samples
    method: str               # covmax | covmax_pw | default | optimized |
                              # optimized_default | inherited | inherited_refined
    nominal_ms: float         # the metadata nominal, ms
    fallback: int             # the lag used when no peak is found, samples
    lag_min: int              # search window, samples
    lag_max: int
    peak: int | None          # the covariance peak, samples (None: no covariance)
    cls: str | None = None    # RH class under `optimized`
    donor: str | None = None  # column the lag was inherited from
    decision: str = "found"   # how the applied lag was decided (_decision_label)


def _decision_label(found: bool, peak: int | None, source: str) -> str:
    """How the applied lag was decided, as ``TIMELAG_DECISION_<col>`` records it.

    ``found``: the covariance peak inside the search window, applied.
    Otherwise ``<cause>_<source>``: the cause is ``edge`` (the largest
    covariance sat on the window's edge; ``TIMELAG_ACTUAL`` holds that edge)
    or ``nocov`` (no covariance at all; ``TIMELAG_ACTUAL`` holds the
    fallback), and the source is the lag applied instead -- ``nominal``
    (the metadata nominal), ``assessed`` (the assessment's typical lag under
    ``optimized``) or ``donor`` (the donor gas's lag, refinement failing).
    It records what was decided and changes no lag.
    """
    if found:
        return "found"
    return f"{'nocov' if peak is None else 'edge'}_{source}"


def _seek_covariance(ref: np.ndarray, target: np.ndarray, lag_min: int, lag_max: int,
                     prewhiten: bool) -> np.ndarray:
    """The curve a lag's peak is sought on, over [lag_min, lag_max]: the
    cross-covariance of ``ref`` and ``target`` (``covmax``, ``optimized``,
    the reduction), of their first differences with ``prewhiten``
    (``covmax_pw``). The one place every search forms it."""
    if prewhiten:
        ref, target = np.diff(ref), np.diff(target)
    return _cross_covariance(ref, target, lag_min, lag_max)


def _decide_by_covmax(ref: np.ndarray, target: np.ndarray, lag_min: int, lag_max: int,
                      fallback: int, prewhiten: bool, label: str,
                      default_label: str = "default") -> tuple[int, str, int | None]:
    """``(lag, method, peak)``: the covariance peak inside the window, or
    ``fallback`` when the peak sits on the window edge or there is no
    covariance: a peak on the edge is a slope, the true peak lies outside
    the window where the lag cannot physically be, so it is not a lag."""
    cov = _seek_covariance(ref, target, lag_min, lag_max, prewhiten)
    lag, flag = _find_optimal_lag(cov, fallback, lag_min, lag_max)
    peak = None if np.all(np.isnan(cov)) else lag_min + int(np.nanargmax(np.abs(cov)))
    return lag, (label if flag == "covmax" else default_label), peak


def _decide_first_look(ref: np.ndarray, target: np.ndarray, col: str, fs: float,
                       nominal_ms: float, nominal: int, wide: tuple[int, int], floored: bool,
                       window: tuple[float, float, float, str] | None,
                       prewhiten: bool, label: str, res) -> _LagDecision:
    """The reduction's decision for a gas.

    The first look: covariance maximisation over ``wide``
    (``first_look_window_samples``: up to 20 s for a sorbing gas on a closed
    path, any other gas's physical window) -- on first differences with
    ``prewhiten`` (``covmax_pw``), on the plain signals under the recipe's
    ``covmax`` -- its peak recorded as
    ``TIMELAG_FIRSTLOOK_<col>`` and the covariance there as
    ``TIMELAG_FIRSTCOV_<col>`` (``_first_look_covariance``; both NaN when
    the peak sat on the edge), whatever window the slot is then decided in:
    the time-lag assessment's votes read that covariance -- the plain
    signals', whatever the peak was sought on -- so they do not
    move with the lag applied. Without a ``window`` that is the decision,
    the nominal lag the fallback -- for a gas other than a sorbing one on a
    closed path, the method's own decision (plain covmax's under the
    recipe) to the bit. With one -- the window
    the time-lag assessment found for the gas over the record's first looks,
    for the slot's RH class where the gas has classes -- the decision is the
    peak inside it, taken on the same covariances, with the window's median
    lag as the fallback: ``compensate_timelag_optimized``'s rule, labelled as
    it labels it.
    """
    cov = _seek_covariance(ref, target, *wide, prewhiten)
    first, flag = _find_optimal_lag(cov, nominal, *wide)
    found = flag == "covmax"
    res.raw[f"TIMELAG_FIRSTLOOK_{col}"] = first / fs if found else float("nan")
    res.raw[f"TIMELAG_FIRSTCOV_{col}"] = (_first_look_covariance(ref, target, first) if found
                                          else float("nan"))
    if window is None:
        peak = None if np.all(np.isnan(cov)) else wide[0] + int(np.nanargmax(np.abs(cov)))
        return _LagDecision(col, first, label if found else "default", nominal_ms, nominal,
                            wide[0], wide[1], peak,
                            decision=_decision_label(found, peak, "nominal"))
    lo, hi, centre = windowed_in_first_look(window, fs, wide, floored)
    sub = cov[lo - wide[0]:hi - wide[0] + 1]
    lag, flag = _find_optimal_lag(sub, centre, lo, hi)
    peak = None if np.all(np.isnan(sub)) else lo + int(np.nanargmax(np.abs(sub)))
    found = flag == "covmax"
    return _LagDecision(col, lag, "optimized" if found else "optimized_default", nominal_ms,
                        centre, lo, hi, peak, cls=str(window[3]),
                        decision=_decision_label(found, peak, "assessed"))


def _apply_inheritance(decisions: dict[str, _LagDecision], donor_species: str | None,
                       refine_s: float, ref: np.ndarray, d: pd.DataFrame, fs: float,
                       prewhiten: bool, md: dict | None = None) -> None:
    """Gases sampled by the donor's analyser take the donor's lag.

    Gases drawn through the same line and cell share the transport delay,
    and the donor (CO2, typically) is the one whose flux makes covariance
    maximisation reliable; a weak-flux gas (CH4, N2O) searching a wide
    window on its own noise is worse off. Sorbing species (H2O, NH3) never
    inherit: their lag depends on RH, not on the line alone. Instruments
    are matched by the VID's instrument handle, so a gas on another
    analyser -- a separate N2O line, say -- keeps its own decision. With
    ``refine_s`` > 0 the inherited lag is refined by covariance
    maximisation within +/- that many seconds of the donor's lag, and the
    donor's lag is kept when that peak sits on the edge.
    """
    if not donor_species:
        return
    # One donor per analyser: the donor species' column its flux is computed
    # from (instruments.flux_form_order). The last matching column used to
    # win, so a CH4 density on an open path could inherit a lag found on the
    # CO2 mixing ratio the analyser also logs.
    from fluxit.instruments import FLUX_FORMS_ANY, flux_form_order
    donors: dict[str, _LagDecision] = {}
    donor_rank: dict[str, int] = {}
    for col, dec in decisions.items():
        species, form = parse_species_form(column_base(col))
        if species != donor_species:
            continue
        handle = column_role_id(col) or ""
        order = flux_form_order(md, handle) if md is not None else FLUX_FORMS_ANY
        if form not in order:
            continue
        if handle not in donors or order.index(form) < donor_rank[handle]:
            donors[handle], donor_rank[handle] = dec, order.index(form)
    if not donors:
        return
    for col, dec in decisions.items():
        species, _form = parse_species_form(column_base(col))
        if species == donor_species or is_sorbing(species):
            continue
        donor = donors.get(column_role_id(col) or "")
        if donor is None:
            continue
        lag, method, decision = donor.lag, "inherited", "donor"
        if refine_s > 0.0:
            half = max(1, int(round(refine_s * fs)))
            lo, hi = donor.lag - half, donor.lag + half
            target = d[col].to_numpy(dtype=float)
            refined, flag, peak = _decide_by_covmax(ref, target, lo, hi, donor.lag,
                                                    prewhiten, "covmax")
            if flag == "covmax":
                lag, method = refined, "inherited_refined"
            decision = _decision_label(flag == "covmax", peak, "donor")
            dec.peak, dec.lag_min, dec.lag_max = peak, lo, hi
        dec.lag, dec.method, dec.donor, dec.decision = lag, method, donor.col, decision
        dec.fallback = donor.lag


def _apply_decisions(d: pd.DataFrame, res, decisions: dict[str, _LagDecision],
                     fs: float) -> None:
    """Shift every column by its decided lag and record what was decided,
    in seconds, positive where the gas lags w."""
    for col, dec in decisions.items():
        _apply_shift(d, col, dec.lag)
        peak = dec.peak if dec.peak is not None else dec.fallback
        res.raw[f"TIMELAG_ACTUAL_{col}"] = peak / fs
        res.raw[f"TIMELAG_APPLIED_{col}"] = dec.lag / fs
        res.raw[f"TIMELAG_NOMINAL_{col}"] = dec.nominal_ms / 1000.0
        res.raw[f"TIMELAG_MIN_{col}"] = dec.lag_min / fs
        res.raw[f"TIMELAG_MAX_{col}"] = dec.lag_max / fs
        res.raw[f"TIMELAG_METHOD_{col}"] = dec.method
        res.raw[f"TIMELAG_DECISION_{col}"] = dec.decision
        if dec.cls is not None:
            res.raw[f"TIMELAG_CLASS_{col}"] = dec.cls
        if dec.donor is not None:
            res.raw[f"TIMELAG_DONOR_{col}"] = dec.donor
        logger.debug(
            "timelag: %s shifted by %d samples (fallback=%d, window=[%d,%d], method=%s%s)",
            col, dec.lag, dec.fallback, dec.lag_min, dec.lag_max, dec.method,
            f", from {dec.donor}" if dec.donor else "",
        )


def _resolve_reference_col(cfg, d: pd.DataFrame) -> str | None:
    """Resolve the reference variable column name (default: W of current SA)."""
    ref_base = DEFAULT_REFERENCE_VARIABLE
    val = cfg.get("raw.compensate_timelag.reference_variable") if cfg is not None else None
    if val is not None:
        ref_base = str(val).strip() or DEFAULT_REFERENCE_VARIABLE

    sa_id = d.attrs.get("sa_handle", "")
    return resolve_column(d, ref_base, sa_id)


def _apply_shift(d: pd.DataFrame, col: str, lag_samples: int) -> None:
    """Shift *col* by *lag_samples* (positive = signal is delayed, shift left).

    Samples that roll off become NaN.
    """
    if lag_samples == 0:
        return
    d[col] = _shifted(d[col].to_numpy(dtype=float, copy=True), lag_samples)


def _shifted(arr: np.ndarray, lag_samples: int) -> np.ndarray:
    """``arr`` shifted as :func:`_apply_shift` shifts a column, in place:
    the samples that roll off become NaN."""
    n = len(arr)
    if abs(lag_samples) >= n:
        arr[:] = np.nan
    elif lag_samples > 0:
        arr[:-lag_samples] = arr[lag_samples:]
        arr[-lag_samples:] = np.nan
    elif lag_samples < 0:
        shift = -lag_samples
        arr[shift:] = arr[:-shift]
        arr[:shift] = np.nan
    return arr


def _first_look_covariance(ref: np.ndarray, target: np.ndarray, lag_samples: int) -> float:
    """w'c' with ``target`` shifted by ``lag_samples``, formed as the
    reduction forms the summary's ``cov_w_<col>`` from the shifted frame
    (``onboard_products._add_covariances``: each series centred on its own
    finite mean, the products averaged where both are finite, NaN with ten
    or fewer such samples), so that at the lag the reduction applies the two
    are the same number to the last bit."""
    w = np.asarray(ref, dtype=float)
    s = _shifted(np.array(target, dtype=float, copy=True), lag_samples)
    w_prime = w - np.nanmean(w)
    s_prime = s - np.nanmean(s)
    mask = np.isfinite(w_prime) & np.isfinite(s_prime)
    return float(np.mean(w_prime[mask] * s_prime[mask])) if mask.sum() > 10 else float("nan")


# ──────────────────────────────────────────────────────────────────────
# Cross-covariance computation
# ──────────────────────────────────────────────────────────────────────

def _cross_covariance(ref: np.ndarray, target: np.ndarray,
                      lag_min: int, lag_max: int) -> np.ndarray:
    """Compute cross-covariance of *ref* and *target* for lags in
    [lag_min, lag_max].

    Returns array of covariance values (length = lag_max - lag_min + 1).
    Positive lag means target is shifted left (it was delayed).

    Every lag at once (`fluxit.lagsums`): the same pairwise-complete sums
    over the whole-series-centred fluctuations that
    `_cross_covariance_direct` forms lag by lag, to floating-point
    rounding. The chosen lag is checked to be identical on real slots
    (docs/evidence/2026-09-11-fast-paths.md).
    """
    return lagged_cov_centred(np.asarray(ref, dtype=float),
                              np.asarray(target, dtype=float),
                              int(lag_min), int(lag_max))


def _cross_covariance_direct(ref: np.ndarray, target: np.ndarray,
                             lag_min: int, lag_max: int) -> np.ndarray:
    """`_cross_covariance` one lag at a time — the reference it is checked
    against in tests/test_kernels_parity.py."""
    n = len(ref)
    n_lags = lag_max - lag_min + 1
    cov = np.full(n_lags, np.nan)

    # Fluctuations (subtract mean, ignoring NaN)
    ref_mean = np.nanmean(ref)
    tgt_mean = np.nanmean(target)
    ref_prime = ref - ref_mean
    tgt_prime = target - tgt_mean

    for i, lag in enumerate(range(lag_min, lag_max + 1)):
        if lag >= 0:
            r = ref_prime[:n - lag] if lag < n else np.array([])
            t = tgt_prime[lag:] if lag < n else np.array([])
        else:
            alag = -lag
            r = ref_prime[alag:]
            t = tgt_prime[:n - alag]
        valid = np.isfinite(r) & np.isfinite(t)
        nv = valid.sum()
        if nv > 1:
            cov[i] = np.nansum(r[valid] * t[valid]) / (nv - 1)

    return cov


def _find_optimal_lag(cov: np.ndarray, nominal: int,
                      lag_min: int, lag_max: int) -> tuple[int, str]:
    """Find lag that maximizes |covariance|.

    Returns (optimal_lag, method_label) where method_label is "covmax" if the
    optimum was used, or "default" if the optimum is at the window edge
    (the caller falls back: a peak on the boundary of the search window
    says the true peak is outside it, where the lag cannot physically be).
    """
    if np.all(np.isnan(cov)):
        return nominal, "default"

    abs_cov = np.abs(cov)
    best_idx = int(np.nanargmax(abs_cov))
    optimal_lag = lag_min + best_idx

    # Fall back to nominal if the peak is at the window edge
    if optimal_lag == lag_min or optimal_lag == lag_max:
        logger.debug(
            "covmax lag %d at window edge [%d, %d]; falling back to nominal %d.",
            optimal_lag, lag_min, lag_max, nominal,
        )
        return nominal, "default"

    return optimal_lag, "covmax"


# ──────────────────────────────────────────────────────────────────────
# Methods
# ──────────────────────────────────────────────────────────────────────

def compensate_timelag_constant(cfg, md: dict, d: pd.DataFrame, res):
    """Method 1: apply constant (nominal) timelag from metadata/config."""
    fs = resolve_sampling_frequency(md, d)
    if fs <= 0:
        logger.warning("compensate_timelag: sampling_frequency unavailable; skipping.")
        return cfg, md, d, res

    columns = _select_timelag_columns(d)
    for col in columns:
        nominal_ms, declared = _resolve_nominal(md, cfg, col)
        nominal = _nominal_lag_samples(md, cfg, col, fs)
        _apply_shift(d, col, nominal)
        res.raw[f"TIMELAG_APPLIED_{col}"] = nominal / fs
        res.raw[f"TIMELAG_NOMINAL_{col}"] = nominal_ms / 1000.0
        res.raw[f"TIMELAG_DECLARED_{col}"] = float(declared)
        res.raw[f"TIMELAG_METHOD_{col}"] = "constant"
        res.raw[f"TIMELAG_DECISION_{col}"] = "nominal"
        logger.debug("timelag constant: %s shifted by %d samples", col, nominal)

    return cfg, md, d, res


def compensate_timelag_covmax(cfg, md: dict, d: pd.DataFrame, res,
                              prewhiten: bool = False):
    """Method 2/3: covariance maximization (optionally pre-whitened)."""
    fs = resolve_sampling_frequency(md, d)
    if fs <= 0:
        logger.warning("compensate_timelag: sampling_frequency unavailable; skipping.")
        return cfg, md, d, res

    ref_col = _resolve_reference_col(cfg, d)
    if ref_col is None or ref_col not in d.columns:
        logger.warning("compensate_timelag: reference variable not found; skipping.")
        return cfg, md, d, res

    ref = d[ref_col].to_numpy(dtype=float)
    method_label = "covmax_pw" if prewhiten else "covmax"

    # Decide every column first, then shift: the decisions read the
    # unshifted columns, and inheritance needs the donor's decision.
    decisions: dict[str, _LagDecision] = {}
    # The reduction: every gas a first look, then the windows found over the
    # record's first looks (recipe v34 for the sorbing gases, v39 for every
    # gas). Unset in process.
    first_look_s = _first_look_s(cfg)
    windows = md.get(LAG_WINDOWS_MD_KEY) or {}
    for col in _select_timelag_columns(d):
        nominal_ms, declared = _resolve_nominal(md, cfg, col)
        nominal = _nominal_lag_samples(md, cfg, col, fs)
        target = d[col].to_numpy(dtype=float)
        res.raw[f"TIMELAG_DECLARED_{col}"] = float(declared)
        if first_look_s is not None:
            wide, floored = _first_look_of(md, col, fs, nominal_ms, first_look_s, declared)
            decisions[col] = _decide_first_look(ref, target, col, fs, nominal_ms, nominal,
                                                wide, floored, windows.get(col), prewhiten,
                                                method_label, res)
            continue
        lag_min, lag_max = _search_window_samples(md, cfg, col, fs, nominal_ms, declared)
        lag, method, peak = _decide_by_covmax(ref, target, lag_min, lag_max, nominal,
                                              prewhiten, method_label)
        decisions[col] = _LagDecision(
            col, lag, method, nominal_ms, nominal, lag_min, lag_max, peak,
            decision=_decision_label(method == method_label, peak, "nominal"))

    donor, refine_s = _inherit_settings(cfg)
    _apply_inheritance(decisions, donor, refine_s, ref, d, fs, prewhiten, md)
    _apply_decisions(d, res, decisions, fs)
    return cfg, md, d, res


def compensate_timelag_optimized(cfg, md: dict, d: pd.DataFrame, res):
    """Method: covariance maximisation inside the window the time-lag
    assessment found for the gas -- for a sorbing species, for the run's
    RH class -- falling back to the assessed typical lag instead of the
    nominal one. The default method (:data:`DEFAULT_METHOD`).

    The window is the data's: the reduction searches every half-hour of the
    record in the wide physical window (``search_window_s``; a first look up
    to 20 s for a sorbing gas on a closed path), and the assessment keeps,
    per gas, the lags of the half-hours whose flux is strong enough for the
    peak to stand above the noise, then takes their median and their
    10th-90th percentiles widened to at least +/-0.3 s round it. A sorbing
    gas on a closed path is classed by RH, because the time it is held on
    the tube walls grows with humidity; on an open path there is no tube,
    and every gas has one window. Searching only there keeps a weak flux's
    noise peak out, and the fallback on the edge is the lag the record
    measured for that gas and humidity, where the nominal is a geometry
    that flow drift and sorption make wrong.

    The assessment (``fluxit assess timelag``, docs/design/
    timelag-optimisation.md) is read from the store; a gas it does not
    resolve gets the plain covmax treatment. ``TIMELAG_CLASS_<col>`` records
    which class the run fell in (``all`` when the overall statistics were
    used).
    """
    from fluxit.steps.flux.timelag_io import load_timelag_assessment

    fs = resolve_sampling_frequency(md, d)
    if fs <= 0:
        logger.warning("compensate_timelag: sampling_frequency unavailable; skipping.")
        return cfg, md, d, res
    ref_col = _resolve_reference_col(cfg, d)
    if ref_col is None or ref_col not in d.columns:
        logger.warning("compensate_timelag: reference variable not found; skipping.")
        return cfg, md, d, res
    ref = d[ref_col].to_numpy(dtype=float)
    assessment = load_timelag_assessment(cfg)
    slot_ts = md.get("_slot_epoch_utc")
    slot_ts = int(slot_ts) if slot_ts is not None else None
    rh: float | None = None
    rh_needed = any(r.sorbing for r in assessment.columns.values())
    if rh_needed:
        rh = _slot_rh(cfg, md, d, res)

    decisions: dict[str, _LagDecision] = {}
    for col in _select_timelag_columns(d):
        nominal_ms, declared = _resolve_nominal(md, cfg, col)
        nominal = _nominal_lag_samples(md, cfg, col, fs)
        target = d[col].to_numpy(dtype=float)
        res.raw[f"TIMELAG_DECLARED_{col}"] = float(declared)
        entry = assessment.column_at(col, slot_ts)     # the period's, else the record's
        if entry is None or not entry.overall.resolved:
            lag_min, lag_max = _search_window_samples(md, cfg, col, fs, nominal_ms, declared)
            lag, method, peak = _decide_by_covmax(ref, target, lag_min, lag_max, nominal,
                                                  False, "covmax")
            decisions[col] = _LagDecision(
                col, lag, method, nominal_ms, nominal, lag_min, lag_max, peak,
                decision=_decision_label(method == "covmax", peak, "nominal"))
            continue
        stats = entry.stats_for_rh(rh if entry.sorbing else None)
        lag_min, lag_max, centre = assessed_window_samples(
            stats.window_min_s, stats.window_max_s, stats.median_s, fs,
            floors_at_zero(_gasanalyzer_path_type(md, column_role_id(col)) != "closed",
                           declared))
        lag, method, peak = _decide_by_covmax(ref, target, lag_min, lag_max, centre,
                                              False, "optimized", "optimized_default")
        decisions[col] = _LagDecision(
            col, lag, method, nominal_ms, centre, lag_min, lag_max, peak, cls=stats.label,
            decision=_decision_label(method == "optimized", peak, "assessed"))

    donor, refine_s = _inherit_settings(cfg)
    _apply_inheritance(decisions, donor, refine_s, ref, d, fs, False, md)
    _apply_decisions(d, res, decisions, fs)
    return cfg, md, d, res


def compensate_timelag_custom(cfg, md: dict, d: pd.DataFrame, res):
    """Load and run a user-provided callable."""
    dotted = cfg.get("raw.compensate_timelag.custom_callable")
    if not dotted:
        raise ValueError("raw.compensate_timelag.custom_callable is required for custom timelag.")
    extra = cfg.get("raw.compensate_timelag.custom_extra_path")
    fn = _load_callable_from_str(dotted, extra)
    return fn(cfg, md, d, res)


# ──────────────────────────────────────────────────────────────────────
# Driver
# ──────────────────────────────────────────────────────────────────────

_ALGO_ALIASES = {
    "off": "none", "skip": "none",
    "covmax_default": "covmax", "covariance_maximization": "covmax",
    "covmax_prewhiten": "covmax_pw", "covariance_maximization_pw": "covmax_pw",
    "optimised": "optimized", "timelag_optimization": "optimized",
    "timelag_optimisation": "optimized",
    "vitale_prewhiten": "vitale_pw",
    "vitale_bootstrap": "vitale_pwb",
}

#: ``TIMELAG_DECISION_<col>`` of a slot that ended before this step ran
#: (the raw pipeline's max-missing gate): no lag was looked for.
DECISION_NOT_RUN = "not_run"

#: The method of a project that names none (``raw.compensate_timelag``
#: absent or empty; fluxit-176), for the reasons the module docstring
#: gives: lag 0 is never right, no fixed lag fits a sorbing gas, and a wide
#: search finds the noise's peak when the flux is weak. ``none`` stays a
#: method a project can name.
DEFAULT_METHOD = "optimized"

#: The method of a project that names none and processes without a reduced
#: record to assess lags in -- without a store, or from a store that holds no
#: reduction over the run's period: each gas is searched in its window round
#: the nominal lag, what ``optimized`` does for a gas the assessment does not
#: resolve.
NO_RECORD_DEFAULT_METHOD = "covmax"

#: ``raw.compensate_timelag.reference_variable`` unset: the lags are
#: searched against the sonic's W.
DEFAULT_REFERENCE_VARIABLE = "W"
#: ``raw.compensate_timelag.inherit_refine_s`` unset: an inherited lag is
#: taken as it is, not refined (s).
DEFAULT_INHERIT_REFINE_S = 0.0


def _named_method(cfg) -> str:
    """The method word the project wrote, lower case; empty when none."""
    raw = cfg.get("raw.compensate_timelag") if cfg is not None else None
    return str(raw).strip().lower() if raw is not None else ""


def timelag_method(cfg: dict[str, Any]) -> str:
    """The project's time-lag method under its canonical name;
    :data:`DEFAULT_METHOD` when it names none. The one reader of
    ``raw.compensate_timelag``: the step, the run's output schema and its
    assessments, the trace and the cospectral fit's lags all read it here."""
    algo = _named_method(cfg)
    if not algo:
        return DEFAULT_METHOD
    return _ALGO_ALIASES.get(algo, algo)


def name_default_timelag(cfg, no_record: str | None) -> str | None:
    """The method a run takes when the project names none, said once, or
    None when the project names one.

    ``no_record`` is None where the run reads a store holding a reduction
    over its period: the method is :data:`DEFAULT_METHOD`, whose assessment
    is the station's ``default`` or one the run fits, and the settings are
    left as the project wrote them -- the reuse cache's identity is the
    project's settings, and an absent key is the code's default
    (``reuse.IDENTITY_PREFIXES``). Otherwise it says why there is no record
    ("there is no store", ...): :data:`NO_RECORD_DEFAULT_METHOD` is written
    into the run's settings, a computation of its own under an identity of
    its own. Called before the run's cache identity, its schema and its
    assessments, which all read the method."""
    if _named_method(cfg):
        return None
    if no_record is None:
        logger.info("No time-lag method is named: each gas is shifted by %s, inside the "
                    "window the store's time-lag assessment gives it.", DEFAULT_METHOD)
        return DEFAULT_METHOD
    cfg["raw.compensate_timelag"] = NO_RECORD_DEFAULT_METHOD
    logger.info("No time-lag method is named and %s to assess lags in: each gas is "
                "shifted by %s, inside its window round the nominal lag.",
                no_record, NO_RECORD_DEFAULT_METHOD)
    return NO_RECORD_DEFAULT_METHOD


def record_timelag_not_run(cfg: dict[str, Any], d: pd.DataFrame, res) -> None:
    """Record, for a slot whose raw pipeline ended before this step, that no
    lag was looked for: ``TIMELAG_DECISION_<col> = not_run`` for each gas
    column the step would have shifted, so the row's ``<GAS>_TLAG_DECISION``
    says so instead of being empty. Under method ``none`` the step never
    decides a lag, and nothing is recorded."""
    if timelag_method(cfg) == "none":
        return
    for col in _select_timelag_columns(d):
        res.raw[f"TIMELAG_DECISION_{col}"] = DECISION_NOT_RUN


def compensate_timelag_driver(cfg: Dict[str, Any], md: Dict[str, Any],
                              d: pd.DataFrame, res) -> tuple:
    """Driver for timelag compensation.

    Config keys (under ``[raw]``):
        compensate_timelag = none | constant | covmax | covmax_pw | optimized
                             | vitale_pw | vitale_pwb | custom
        compensate_timelag.failure_policy = fail | skip | warn
        compensate_timelag.reference_variable = W
        compensate_timelag.nominal.{VID} = <ms>
        compensate_timelag.inherit_from = <species, e.g. CO2>
        compensate_timelag.inherit_refine_s = 0.0
        compensate_timelag.optimized.* = the assessment knobs (timelag_io)
        compensate_timelag.vitale.max_lag = 10.0
        compensate_timelag.vitale.n_boot = 99
        compensate_timelag.vitale.smoothing_width = <int>
        compensate_timelag.custom_callable = module.func
        compensate_timelag.custom_extra_path = ...

    Absent or empty, ``compensate_timelag`` is :data:`DEFAULT_METHOD`
    (``optimized``; ``covmax`` in a run without a reduced record to assess,
    :func:`name_default_timelag`). The covmax search windows are fixed
    physical bounds round the nominal lag (:func:`search_window_s`); they
    are not configurable. The reduction's
    recipe alone sets ``compensate_timelag.sorbing_first_look_s``: every gas
    then gets a first look -- a sorbing gas on a closed path up to that lag,
    any other in its physical window -- and is decided in the window the
    reduction found for it, by RH class where it has classes
    (``_decide_first_look``).
    """
    if d.empty:
        return cfg, md, d, res

    failure = str(cfg.get("raw.compensate_timelag.failure_policy") or DEFAULT_FAILURE_POLICY).lower()

    canonical = timelag_method(cfg)
    res.raw["TIMELAG_DETECTION_METHOD"] = canonical

    try:
        if canonical == "none":
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        if canonical == "constant":
            cfg, md, d, res = compensate_timelag_constant(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        if canonical == "covmax":
            cfg, md, d, res = compensate_timelag_covmax(cfg, md, d, res,
                                                         prewhiten=False)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        if canonical == "covmax_pw":
            cfg, md, d, res = compensate_timelag_covmax(cfg, md, d, res,
                                                         prewhiten=True)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        if canonical == "optimized":
            cfg, md, d, res = compensate_timelag_optimized(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        if canonical == "vitale_pw":
            from fluxit.steps.raw.compensate_timelag_vitale import (
                VITALE_PW_N_BOOT,
                compensate_timelag_vitale,
            )
            cfg, md, d, res = compensate_timelag_vitale(cfg, md, d, res,
                                                         n_boot=VITALE_PW_N_BOOT)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        if canonical == "vitale_pwb":
            from fluxit.steps.raw.compensate_timelag_vitale import (
                VITALE_PWB_N_BOOT,
                compensate_timelag_vitale,
            )
            cfg, md, d, res = compensate_timelag_vitale(cfg, md, d, res,
                                                         n_boot=VITALE_PWB_N_BOOT)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        if canonical == "custom":
            cfg, md, d, res = compensate_timelag_custom(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res

        logger.warning("Unknown timelag method '%s'; skipping.", canonical)
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res

    except Exception as e:
        if failure == "skip":
            logger.error("Timelag compensation failed (skip): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if failure == "warn":
            logger.warning("Timelag compensation failed (warn): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        raise
