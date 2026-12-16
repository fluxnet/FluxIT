"""Correct gas concentrations for analyser drift (Fratini et al. 2014).

An NDIR analyser's calibration curve is nonlinear, so a bias in absorptance
does not merely shift the mean concentration -- it moves the operating point
to a part of the curve with a different slope, which rescales the turbulent
fluctuations and therefore the flux. Fratini et al. (2014, Biogeosciences 11,
1037-1051) show the fractional flux error runs about 30-40 % of the
fractional concentration error, and give the correction implemented here.

Two methods:

``fratini14``
    The correction:

        c_corrected = c_true_mean + g * (c_measured - c_measured_mean)
        g = F'(a_true) / [F'(a_measured) * (1 - a0)]

    Note what is NOT approximated here. The curve's nonlinearity is the entire
    subject, and it is evaluated exactly: F' is taken at the biased operating
    point and at the true one, on the real polynomial, and the ratio between
    them is what the correction is. Were F linear those two slopes would be
    equal, g would collapse to 1/(1 - a0), and there would be no flux error to
    correct. On the real LI-7200 curve at 400 umol/mol with a 70 umol/mol bias
    that ratio is 0.9331 while 1/(1 - a0) is 1.0184 -- the curvature term is
    not a refinement on the answer, it is the answer, and it points the other
    way.

    What IS linearised is a different span: the arc the turbulence itself
    explores. A 70 umol/mol bias moves the absorptance by 13 % of its value; a
    +-2 umol/mol fluctuation moves it by 0.8 %. F is taken as straight across
    that second, seventeen-times-shorter span, which costs 2e-6 on the worst
    sample. The paper itself notes the error is "almost identical regardless of
    the magnitude of concentration fluctuations", which is the same statement.

    The curve is therefore consulted for two scalars per slot -- where the
    operating point sits and how its slope moves there -- and the gain is then
    applied in the column's own reported quantity.

    Two consequences follow from applying the gain in the reported quantity
    rather than in density. It is exact: ``corrected flux = g * uncorrected
    flux`` holds to 1e-15, because no per-sample conversion is involved.
    (Converting each sample to density and back divides by the per-sample
    ``n_air * (1 - chi_w)``; water correlates with ``w``, and that identity
    then fails by 1.7 % for a mixing ratio in wet conditions.) And the whole
    correction collapses to **one number per gas per slot**, so a flux already
    computed can be corrected by ``g`` without re-reading a raw sample --
    revising the anchors need not mean reprocessing an archive.

``offset``
    Shift the mean concentration to the anchored truth and leave the
    fluctuations alone. Needs **no calibration curve** -- only the anchors.

    One constant per gas per slot, in the column's own quantity, so
    ``cov(w, c - delta) = cov(w, c)`` holds exactly and the raw covariance is
    untouched. It therefore corrects the reported concentration, the storage
    term and -- where the gas needs WPL -- the flux terms carrying the mean
    concentration, but NOT the rescaling of the fluctuations, which is the
    error the paper is about. It is here because it is what can be done when
    the vendor curve is unavailable, and because it is honest about stopping
    there.

The sample-by-sample form of Eq. (10) -- every sample back to absorptance and
forward again -- was implemented and dropped (2026-09-13). It is exact only if
the per-sample state it reconstructs the absorptance from is the analyser's
real cell state, and where ambient stands in for a cell, which is most sites
older than the LI-7200, its extra terms are reconstruction noise rather than
signal. It survives as the reference implementation in
``tests/test_concentration_drift.py``, where the gain is checked against it.

The absorptance offset ``a0`` and how it moves between calibration points is
``fluxit.drift``; the unit's calibration curve is ``fluxit.calibration``.
This module only joins them to the data.

Where it runs
-------------
Early in the raw pipeline, after ``meas_statistics`` and the cell part of
the plausibility screen, and before ``convert_gas_mf_to_mr``:

* after ``meas_statistics``, so the as-measured statistics stay as measured;
* after the screen's cell part (``filter_physical_thresholds``,
  ``part="cell"``), so a cell temperature or pressure outside its bounds is
  missing here rather than read as the cell's state (task 098);
* before ``convert_gas_mf_to_mr``, because the correction is defined on what
  the analyser actually reported, and because the MF->MR conversion uses the
  analyser's own H2O, which should itself be corrected first;
* before the rest of ``filter_physical_thresholds``, because a drifted
  analyser reads outside the plausible range -- that is what drift means --
  and screening the gases first would delete the very slots the correction
  exists for.

H2O is corrected before the other gases on the same analyser, because the
corrected water is what enters their equivalent pressure.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict

import numpy as np
import pandas as pd

from fluxit.calibration import CalibrationCurve, CalibrationError, curves_from_metadata
from fluxit.constants import RU
from fluxit.drift import (DriftError, build_anchors, offset_at,
                          read_anchor_file)
from fluxit.species import parse_species_form
from fluxit.units import CELL_UNITS, _build_unit_registry, wrap_res_quantities
from fluxit.config import DEFAULT_FAILURE_POLICY

logger = logging.getLogger("fluxit")

#: ``fratini14_gain`` is the old name for ``fratini14`` and still works.
METHODS = {"fratini14", "fratini14_gain", "offset"}

#: Fallbacks when the analyser reports no cell state and the site no ambient
#: state. Only ever used by ``offset``, which does not touch the curve.
_STD_T = 293.15
_STD_P = 101325.0

#: What a plausible ambient state looks like in SI. Not a screen on the data
#: -- a screen on the *units* of a value that arrived without any.
_STATE_BOUNDS = {"TA": (150.0, 350.0), "PA": (30_000.0, 115_000.0)}


# ---------------------------------------------------------------------------
# Anchors, cached across slots
# ---------------------------------------------------------------------------

_ANCHOR_CACHE: dict[tuple[str, float, float], list[dict[str, Any]]] = {}


def _anchor_rows(path: str) -> list[dict[str, Any]]:
    """Parsed anchor rows, re-read only when the file changes.

    Each slot is a separate worker call and often a separate process; parsing
    a calibration file thousands of times would be silly, and caching on
    mtime+size keeps an edited file from being silently stale within a run.
    """
    import pathlib
    p = pathlib.Path(path)
    try:
        st = p.stat()
        key = (str(p), st.st_mtime, st.st_size)
    except OSError:
        key = (str(p), 0.0, 0.0)
    rows = _ANCHOR_CACHE.get(key)
    if rows is None:
        rows = read_anchor_file(p)
        # one entry per file: each analyser may name its own (fluxit-121)
        for stale in [k for k in _ANCHOR_CACHE if k[0] == key[0]]:
            del _ANCHOR_CACHE[stale]
        _ANCHOR_CACHE[key] = rows
    return rows


# ---------------------------------------------------------------------------
# Reading the cell state
# ---------------------------------------------------------------------------

def _series_si(cfg: Dict[str, Any], md: Dict[str, Any], d: pd.DataFrame,
               col: str, to_unit: str) -> np.ndarray | None:
    """One column in SI, converted from the unit it has in the frame now.

    That unit is ``d.attrs["_units_current"][col]``. Ingest and the store
    both put every column the variables taxonomy types -- TA, T_AIR, PA, the
    sonic temperature -- in its canonical SI unit and record it there, so
    converting those from ``source_units`` again applied the conversion twice
    (task 085: San Joaquin's TA 246.6 K read as 519.8 K, PA 101684 Pa as
    1.0e8 Pa). The declared ``source_units`` is used only where the frame
    records no unit for the column: a column the taxonomy does not type
    (``T_CELL``, ``T_CELL_IN``, ``PRESS_CELL``, ``PRESS``) in a frame read
    from the store, which converts nothing it cannot type, or any column when
    unit harmonisation is off.
    """
    if col not in d.columns:
        return None
    current = d.attrs.get("_units_current") or {}
    unit = str(current.get(col) or "").strip() if isinstance(current, dict) else ""
    if not unit:
        block = md.get(f"vid.{col}")
        unit = (str(block.get("source_units") or "").strip()
                if isinstance(block, dict) else "")
    if not unit:
        return None
    arr = pd.to_numeric(d[col], errors="coerce").to_numpy(dtype=float)
    ureg = _build_unit_registry(cfg, cfg.get("__ini_path__", ""))
    try:
        return np.asarray(ureg.Quantity(arr, unit).to(to_unit).magnitude, dtype=float)
    except Exception:
        logger.warning("correct_concentration_drift: cannot convert %s from %r "
                       "to %s", col, unit, to_unit)
        return None


def _first_series_si(cfg, md, d, candidates, to_unit) -> np.ndarray | None:
    return _first_series_si_named(cfg, md, d, candidates, to_unit)[1]


def _first_series_si_named(cfg, md, d, candidates, to_unit
                           ) -> tuple[str | None, np.ndarray | None]:
    """:func:`_first_series_si` with the column it took."""
    for col in candidates:
        arr = _series_si(cfg, md, d, col, to_unit)
        if arr is not None and np.isfinite(arr).any():
            return col, arr
    return None, None


def _biomet_state(cfg, md, d, res) -> tuple[float | None, float | None]:
    """Slot-mean ambient temperature (K) and pressure (Pa) from biomet.

    Uses the engine's own resolution rules rather than a second copy of them:
    ``biomet.thermodynamics.TA`` selects the sensor, a NaN reading falls
    through, and the same barometric fallback from site elevation applies.
    """
    return _biomet_state_named(cfg, md, d, res)[1:]


def _biomet_state_named(cfg, md, d, res) -> tuple[str | None, float | None, float | None]:
    """:func:`_biomet_state` with the biomet TA variable it took first."""
    from fluxit.plausibility import (pressure_check_elevation, pressure_plausible,
                                     site_elevation)
    from fluxit.steps.flux.thermodynamics import (_resolve_biomet_item,
                                                  _to_quantity,
                                                  _use_biomet_for_td)
    from fluxit.units import _build_unit_registry

    bm = d.attrs.get("_biomet_slot") or getattr(res, "bm", None) or {}
    if not isinstance(bm, dict) or not bm:
        return None, None, None
    ureg = _build_unit_registry(cfg, cfg.get("__ini_path__", ""))
    names: dict[str, str | None] = {}

    def _one(name, unit):
        if not _use_biomet_for_td(cfg, name):
            return None
        names[name], raw = _resolve_biomet_item(cfg, bm, name)
        if raw is None:
            return None
        try:
            q = _to_quantity(raw, unit, ureg)
            value = float(q.magnitude if hasattr(q, "magnitude") else q)
        except Exception:
            return None
        if not np.isfinite(value):
            return None
        # A biomet value without a unit is taken to be in the target unit
        # already (`_to_quantity`), so a bare 18 arrives as 18 K rather than
        # as 18 degC. That would put the operating point off the calibration
        # curve and the slot would come back merely "not corrected". Refuse
        # it loudly instead.
        lo, hi = _STATE_BOUNDS[name]
        if name == "PA" and not pressure_plausible(
                value, pressure_check_elevation(site_elevation(md), cfg), cfg):
            # thermodynamics' check (tasks 086, 088): taken as missing
            logger.debug("correct_concentration_drift: biomet PA %g Pa is "
                         "implausible at the site's elevation and is not used", value)
            return None
        if not (lo <= value <= hi):
            logger.warning(
                "correct_concentration_drift: biomet %s = %g %s is outside "
                "[%g, %g] and is not used. A biomet value carrying no unit is "
                "read as already being in %s.", name, value, unit, lo, hi, unit)
            return None
        return value

    ta, pa = _one("TA", "K"), _one("PA", "Pa")
    return names.get("TA"), ta, pa


def _barometric_pressure(md, cfg=None) -> float | None:
    """Pressure from site elevation, the engine's existing last resort: the
    declared elevation, or, where the whole run kept its barometer against
    it, the elevation the barometer implies (``plausibility.
    pressure_check_elevation``, as thermodynamics; task 092)."""
    from fluxit.constants import plausible_elevation
    from fluxit.plausibility import pressure_check_elevation

    site = md.get("Site", {})
    if not isinstance(site, dict):
        return None
    elev = plausible_elevation(pressure_check_elevation(site.get("elevation"), cfg))
    if elev is None:
        return None
    return 101325.0 * (1.0 - 2.25577e-5 * float(elev)) ** 5.25588


def _cell_state(cfg, md, d, res, inst_handle: str, path_type: str
                ) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Temperature (K) and pressure (Pa) where the absorption happens.

    For a closed path that is the analyser's own cell; for an open path the
    ambient air is the cell. Many sites carry neither in the raw EC stream --
    ambient state arrives through biomet -- so the chain descends: cell, raw
    ambient columns, biomet, and finally sonic temperature with barometric
    pressure from site elevation.

    Returns the pair and a word naming which rung was used. The run log quotes
    it, because descending a rung changes the correction and doing that
    silently is how a result stops being explicable. The sensitivity is mild:
    the state converts a mole fraction to the density the curve is a function
    of, and a 1 % error in it moves the operating point by ~4 umol/mol, which
    is a few parts in ten thousand of the gain.

    The raw ambient TA and the biomet TA each pass thermodynamics' check
    before use (task 081): the slot's mean against the slot's
    humidity-corrected sonic temperature (:func:`_sonic_check_k`), beyond
    ``onboarding.air_temperature_tolerance`` of it and with
    ``flux_computation.air_temperature_sonic_fallback`` on, the TA counts as
    absent and the chain descends. A dead probe (San Joaquin: 38-49 K below
    the sonic) would otherwise move the operating point, and so the gain. A
    slot without a finite sonic or humidity is not compared. The word then
    says why the rung was left: ``"sonic T (TA implausible)"``,
    ``"biomet T (TA implausible)"``, ``"sonic T (biomet TA implausible)"``.
    The cell rung is not checked: a cell is not the ambient air.
    """
    from fluxit.plausibility import (
        DAY_SHORT,
        DAY_TO_SONIC,
        day_verdict,
        pressure_check_elevation,
        pressure_plausible,
        site_elevation,
        sonic_fallback_from,
        tolerance_from,
    )

    if path_type == "closed":
        t = _first_series_si(cfg, md, d, [f"T_CELL@{inst_handle}",
                                          f"T_CELL_IN@{inst_handle}"], CELL_UNITS["T_CELL"])
        # a cell column with no finite value -- a dead transducer the
        # plausibility screen emptied ahead of this step (task 098) -- is a
        # missing one, and the chain descends to the ambient state
        p = _first_series_si(cfg, md, d, [f"PRESS_CELL@{inst_handle}"], CELL_UNITS["PRESS_CELL"])
        if t is not None and p is not None:
            return t, p, "cell"

    t_name, t_amb = _first_series_si_named(cfg, md, d,
                                           ["TA", "T_AIR", f"TA@{inst_handle}"], "K")
    p_amb = _first_series_si(cfg, md, d, ["PA", "PRESS", f"PA@{inst_handle}"], "Pa")
    if p_amb is not None:
        with np.errstate(invalid="ignore"):
            p_bar = float(np.nanmean(p_amb))
        if not pressure_plausible(p_bar, pressure_check_elevation(site_elevation(md), cfg),
                                  cfg):
            # thermodynamics' check (tasks 086, 088): an implausible ambient
            # pressure is a missing one, and the chain descends
            logger.debug("correct_concentration_drift: ambient PA %g Pa is "
                         "implausible at the site's elevation and is not used", p_bar)
            p_amb = None
    sonic = _first_series_si(cfg, md, d,
                             [f"T_SONIC@{d.attrs.get('sa_handle', '')}",
                              "T_SONIC"], "K")
    checking = sonic_fallback_from(cfg)
    tolerance = tolerance_from(cfg)

    def _implausible(t, t_check: float | None, what: str, candidate: str) -> bool:
        # The slot's day verdict on this TA, where processing judged its day
        # (task 086), decides as it does for thermodynamics; a day too short
        # to judge, or none, is the slot-by-slot check below.
        day = day_verdict(cfg, candidate) if checking else None
        if day is not None and day != DAY_SHORT:
            if day in DAY_TO_SONIC:
                logger.debug("correct_concentration_drift: %s does not follow the "
                             "sonic on its day (%s) and is not used", what, day)
            return day in DAY_TO_SONIC
        if t_check is None:
            return False
        with np.errstate(invalid="ignore"):
            t_bar = float(np.nanmean(t))
        if not (math.isfinite(t_bar) and abs(t_bar - t_check) > tolerance):
            return False
        logger.debug("correct_concentration_drift: %s %.2f K is beyond %g K "
                     "of the humidity-corrected sonic (%.2f K) and is not used",
                     what, t_bar, tolerance, t_check)
        return True

    # The check, as thermodynamics makes it, with the pressure this step
    # goes on to use: raw, else biomet, else barometric.
    rejected: list[str] = []
    if t_amb is not None and p_amb is not None:
        t_check = (_sonic_check_k(d, inst_handle, sonic, float(np.nanmean(p_amb)))
                   if checking else None)
        if not _implausible(t_amb, t_check, "TA", f"ec:{t_name}"):
            return t_amb, p_amb, "ambient"
        t_amb = None
        rejected.append("TA")

    bm_name, t_bm, p_bm = _biomet_state_named(cfg, md, d, res)
    baro = _barometric_pressure(md, cfg) if p_amb is None else None
    t_check = None
    if checking and (t_amb is not None or t_bm is not None):
        p_used = (float(np.nanmean(p_amb)) if p_amb is not None
                  else p_bm if p_bm is not None else baro)
        t_check = _sonic_check_k(d, inst_handle, sonic, p_used)
    if t_amb is not None and _implausible(t_amb, t_check, "TA", f"ec:{t_name}"):
        t_amb = None
        rejected.append("TA")
    if t_amb is None and t_bm is not None and _implausible(
            t_bm, t_check, "biomet TA", f"biomet:{bm_name}"):
        t_bm = None
        rejected.append("biomet TA")
    why = f" ({', '.join(rejected)} implausible)" if rejected else ""

    source: list[str] = []
    if t_amb is None and t_bm is not None:
        t_amb = np.full(len(d), t_bm)
        source.append("biomet T" + why)
    if p_amb is None and p_bm is not None:
        p_amb = np.full(len(d), p_bm)
        source.append("biomet P")

    if t_amb is None and sonic is not None:
        t_amb = sonic
        source.append("sonic T" + why)
    if p_amb is None and baro is not None:
        p_amb = np.full(len(d), baro)
        source.append("barometric P")

    if t_amb is None or p_amb is None:
        return t_amb, p_amb, "incomplete"
    return t_amb, p_amb, ", ".join(source) or "ambient"


def _sonic_check_k(d: pd.DataFrame, inst_handle: str,
                   sonic: np.ndarray | None, pa: float | None) -> float | None:
    """The slot's humidity-corrected sonic temperature (K), the reference an
    ambient TA is checked against: ``plausibility.humidity_corrected_sonic``
    -- the definition thermodynamics and the reduction's note use -- from
    the sonic's slot mean and the analyser's own H2O mean in its form as
    measured (this step runs before any conversion), MD before MF before MR
    as :func:`_gas_columns` prefers them. ``None`` where the slot has no
    finite sonic or humidity."""
    from fluxit.plausibility import humidity_corrected_sonic

    if sonic is None:
        return None
    h2o = _gas_columns(d).get(inst_handle, {}).get("H2O")
    if h2o is None:
        return None
    col, form = h2o
    with np.errstate(invalid="ignore"):
        ts_bar = float(np.nanmean(sonic))
        h2o_bar = float(np.nanmean(pd.to_numeric(d[col], errors="coerce")
                                   .to_numpy(dtype=float)))
    t = float(humidity_corrected_sonic(
        ts_bar, h2o_bar, form, pa if pa is not None else math.nan))
    return t if math.isfinite(t) else None


def _h2o_mole_fraction(d: pd.DataFrame, gas_cols: Dict[str, tuple[str, str]],
                       n_air: np.ndarray | None) -> np.ndarray | float:
    """H2O mole fraction in the cell (mol/mol) from whatever form is present."""
    entry = gas_cols.get("H2O")
    if entry is None:
        return 0.0
    col, form = entry
    arr = pd.to_numeric(d[col], errors="coerce").to_numpy(dtype=float)
    if form == "MF":
        return arr
    if form == "MR":
        with np.errstate(invalid="ignore", divide="ignore"):
            return arr / (1.0 + arr)
    if form == "MD" and n_air is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            return arr / n_air
    return 0.0


# ---------------------------------------------------------------------------
# Form conversions, against the cell state
# ---------------------------------------------------------------------------

def _to_density(values: np.ndarray, form: str, n_air: np.ndarray,
                chi_w: np.ndarray | float) -> np.ndarray:
    """The analyser's reported quantity as molar density, mol m^-3."""
    if form == "MD":
        return values
    if form == "MF":
        return values * n_air
    if form == "MR":
        # A dry mixing ratio is a mole fraction once the water is put back.
        return values * (1.0 - np.asarray(chi_w, dtype=float)) * n_air
    raise ValueError(f"cannot convert measurement form {form!r} to density")


def _from_density(rho: np.ndarray, form: str, n_air: np.ndarray,
                  chi_w: np.ndarray | float) -> np.ndarray:
    """Molar density back to the analyser's reported quantity."""
    if form == "MD":
        return rho
    with np.errstate(invalid="ignore", divide="ignore"):
        if form == "MF":
            return rho / n_air
        if form == "MR":
            return rho / n_air / (1.0 - np.asarray(chi_w, dtype=float))
    raise ValueError(f"cannot convert density to measurement form {form!r}")


# ---------------------------------------------------------------------------
# The correction itself
# ---------------------------------------------------------------------------

def _gain_and_corrected_mean(curve: CalibrationCurve, rho_bar: float,
                             pe_bar: float, a0: float) -> tuple[float, float]:
    """The two scalars the gain method needs: the corrected mean density and
    the gain on the fluctuations.

    Everything here is a slot mean. The curve is consulted to find where the
    operating point sits and how its slope moves, and for nothing else; no
    per-sample quantity enters.
    """
    a_meas_bar = float(curve.absorptance(rho_bar, pe_bar))
    if not np.isfinite(a_meas_bar):
        return math.nan, math.nan
    a_true_bar = (a_meas_bar - a0) / (1.0 - a0)
    rho_bar_true = float(curve.density(a_true_bar, pe_bar))
    slope_true = float(curve.slope(a_true_bar, pe_bar))
    slope_meas = float(curve.slope(a_meas_bar, pe_bar))
    if not (np.isfinite(slope_true) and np.isfinite(slope_meas)
            and slope_meas > 0.0 and np.isfinite(rho_bar_true)):
        return math.nan, math.nan
    return rho_bar_true, slope_true / slope_meas / (1.0 - a0)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _gas_columns(d: pd.DataFrame) -> Dict[str, Dict[str, tuple[str, str]]]:
    """analyser handle -> species -> (column, form), preferring MD > MF > MR.

    The calibration curve is a function of density, so the form closest to it
    needs the fewest assumptions to reach it.
    """
    vid_type_map = d.attrs.get("vid_type_map", {}) or {}
    priority = {"MD": 0, "MF": 1, "MR": 2}
    out: Dict[str, Dict[str, tuple[str, str]]] = {}
    for col in d.columns:
        if vid_type_map.get(col) not in {"gas_analyzer", "integrated"}:
            continue
        if "@" not in col:
            continue
        base, handle = col.split("@", 1)
        species, form = parse_species_form(base)
        if not species or form not in priority:
            continue
        current = out.setdefault(handle, {}).get(species)
        if current is None or priority[form] < priority[current[1]]:
            out[handle][species] = (col, form)
    return out


#: What determines ``a0(t)`` for an analyser, and the key of its
#: ``[calibration.<HANDLE>]`` metadata section that says it (fluxit-121).
#: Facts about the instrument's history, like the calibration curve beside
#: them, so station metadata and on the timeline: reduce and process read
#: them from the slot's resolved metadata alike, and a change mid-record
#: re-does only the slots after it. The project keeps the method alone.
DRIFT_METADATA_KEYS: Dict[str, str] = {
    "anchors": "drift_anchors",
    "model": "drift_model",
    "offset_form": "drift_offset_form",
    "extrapolate": "drift_extrapolate",
    "max_extrapolation_days": "drift_max_extrapolation_days",
    "proxy": "drift_proxy",
}

#: The project keys these replaced; a project that still sets one is refused.
RETIRED_PIPELINE_KEYS: tuple[str, ...] = tuple(
    f"raw.correct_concentration_drift.{k}" for k in DRIFT_METADATA_KEYS)


def refuse_retired_drift_keys(cfg) -> None:
    """Stop on a project that still describes the drift in ``[raw]``.

    No back compatibility (fluxit-121): read silently, the old keys would
    leave the correction without anchors; ignored, they would hand a user
    uncorrected data in silence. The sentence names the metadata key each
    moved to."""
    flat = cfg.flat if hasattr(cfg, "flat") else (cfg or {})
    present = [k for k in RETIRED_PIPELINE_KEYS
               if k in flat and flat[k] is not None and str(flat[k]).strip() != ""]
    if not present:
        return
    names = [k.split(".", 1)[1] for k in present]
    moved = ", ".join(f"{n} -> {DRIFT_METADATA_KEYS[n.rsplit('.', 1)[1]]}"
                      for n in names)
    raise ValueError(
        f"[raw] {', '.join(names)} {'is' if len(names) == 1 else 'are'} no "
        "longer a project setting: what describes an analyser's drift "
        "is station metadata, in its [calibration.<HANDLE>] section "
        f"({moved}). The project keeps only the method "
        "(raw.correct_concentration_drift = none | offset | fratini14). "
        "Move them to the metadata and remove them from the project.")


def resolve_drift_settings(md: Dict[str, Any], handle: str) -> Dict[str, Any]:
    """What determines analyser ``handle``'s ``a0(t)``, from the resolved
    metadata's ``[calibration.<handle>]``, defaults applied: the anchor file
    and the settings that interpolate it. Read by the correction in reduce
    and process alike; the anchor file's content enters the reduction's
    fingerprint by :func:`drift_anchor_signature`."""
    block = md.get(f"calibration.{handle}") if isinstance(md, dict) else None
    if not isinstance(block, dict):
        block = {}

    def text(field: str, default: str) -> str:
        value = block.get(DRIFT_METADATA_KEYS[field])
        return str(value if value not in (None, "") else default).strip()

    try:
        max_days = float(text("max_extrapolation_days", "30"))
    except (TypeError, ValueError):
        raise DriftError(
            f"[calibration.{handle}] drift_max_extrapolation_days "
            f"{block.get('drift_max_extrapolation_days')!r} is not a number") from None
    return {
        "anchors": text("anchors", ""),
        "model": text("model", "linear").lower(),
        "offset_form": text("offset_form", "exact").lower(),
        "extrapolate": text("extrapolate", "hold").lower(),
        "max_extrapolation_days": max_days,
        "proxy": text("proxy", ""),
    }


def drift_anchor_signature(timeline: pd.DataFrame | None) -> str:
    """The content of every anchor file the metadata timeline names, as a
    fingerprint part: the timeline carries each slot's path and settings,
    not what the file says, and a revised file must re-reduce. ``""`` when
    no analyser declares one."""
    import hashlib
    import pathlib

    if timeline is None or getattr(timeline, "empty", True):
        return ""
    key = "." + DRIFT_METADATA_KEYS["anchors"]
    paths: set[str] = set()
    for col in timeline.columns:
        if str(col).startswith("calibration.") and str(col).endswith(key):
            paths.update(str(v).strip() for v in timeline[col].dropna()
                         if str(v).strip())
    parts = []
    for path in sorted(paths):
        try:
            digest = hashlib.sha1(pathlib.Path(path).read_bytes()).hexdigest()[:16]
        except OSError:
            digest = "missing"
        parts.append(f"{path}={digest}")
    return ";".join(parts)


def correct_concentration_drift_method(cfg, md, d, res, method: str):
    """Apply the drift correction; see the module docstring for the methods.

    Each analyser's anchors and interpolation are its own, from its
    ``[calibration.<HANDLE>]`` metadata (:func:`resolve_drift_settings`)."""
    prefix = "raw.correct_concentration_drift"
    by_handle = _gas_columns(d)
    if not by_handle:
        return cfg, md, d, res
    settings_by_handle = {h: resolve_drift_settings(md, h) for h in by_handle}
    if not any(s["anchors"] for s in settings_by_handle.values()):
        raise DriftError(
            f"'{prefix} = {method}' needs calibration anchors; declare "
            "'drift_anchors' (a calibration-check CSV) in the metadata's "
            + ", ".join(f"[calibration.{h}]" for h in sorted(by_handle))
            + ". There is no default: without a moment when the truth was "
            "known there is no drift to remove.")

    slot_ts = d.attrs.get("_slot_timestamp")
    if slot_ts is None:
        raise DriftError("no slot timestamp on the frame; the drift "
                         "correction cannot place this slot between anchors")
    slot_ts = float(pd.Timestamp(slot_ts).timestamp()
                    if not isinstance(slot_ts, (int, float)) else slot_ts)

    applied: Dict[str, Any] = {}
    skipped: list[str] = []

    for handle, gas_cols in sorted(by_handle.items()):
        settings = settings_by_handle[handle]
        if not settings["anchors"]:
            skipped.append(handle)
            logger.warning(
                "correct_concentration_drift: analyser %s declares no "
                "drift_anchors in [calibration.%s]; its gases are left as "
                "measured.", handle, handle)
            continue
        rows = _anchor_rows(settings["anchors"])
        model = settings["model"]
        form = settings["offset_form"]
        extrapolate = settings["extrapolate"]
        max_days = settings["max_extrapolation_days"]
        proxy_key = settings["proxy"]

        inst = md.get(f"instrument.{handle}", {}) or {}
        path_type = str(inst.get("path_type") or "").strip().lower()

        try:
            curves = curves_from_metadata(md, handle)
        except CalibrationError as exc:
            raise DriftError(f"analyser {handle}: {exc}") from None
        if method != "offset" and not curves:
            skipped.append(handle)
            logger.warning(
                "correct_concentration_drift: analyser %s has no "
                "[calibration.%s] section, so '%s' cannot run on it. Declare "
                "the unit's polynomial (a .ghg archive carries it in "
                "system_config/co2app.conf), or use method 'offset', which "
                "corrects the mean only.", handle, handle, method)
            continue

        t_arr, p_arr, source = _cell_state(cfg, md, d, res, handle, path_type)
        if t_arr is None or p_arr is None:
            if method == "offset":
                t_arr = np.full(len(d), _STD_T)
                p_arr = np.full(len(d), _STD_P)
                source = "assumed"
            else:
                raise DriftError(
                    f"analyser {handle}: the drift correction needs the "
                    "temperature and pressure where the absorption happens, "
                    "and found neither "
                    f"{'T_CELL/PRESS_CELL, ' if path_type == 'closed' else ''}"
                    "nor raw TA/PA (each with a unit, current or declared), nor "
                    "biomet TA/PA, nor a sonic temperature and a site "
                    "elevation to fall back on")
        if source != "cell" and path_type == "closed":
            logger.warning(
                "correct_concentration_drift: analyser %s is closed-path but "
                "has no cell temperature/pressure; using %s instead. The "
                "absorptance is computed at the wrong state.", handle, source)

        # Slot means, not per-sample arrays. The curve is consulted only to
        # locate the operating point and read its slope there, which are
        # properties of the half hour; reconstructing a per-sample absorptance
        # would need the analyser's real per-sample cell state, and where that
        # is missing its extra terms are reconstruction noise, not signal.
        t_bar = float(np.nanmean(t_arr))
        p_bar = float(np.nanmean(p_arr))
        n_air = p_bar / (RU * t_bar) if t_bar > 0 else math.nan
        chi_w = float(np.nanmean(_h2o_mole_fraction(d, gas_cols, n_air)))

        proxy_value = math.nan
        if proxy_key:
            for candidate in (proxy_key, f"{proxy_key}@{handle}"):
                if candidate in d.columns:
                    proxy_value = float(np.nanmean(
                        pd.to_numeric(d[candidate], errors="coerce")))
                    break

        anchors = build_anchors(
            rows, curves if curves else {}, default_temperature=t_bar,
            default_pressure=p_bar, form=form) if curves else {}

        # H2O first: the corrected water is what enters the other gases'
        # equivalent pressure.
        for species in sorted(gas_cols, key=lambda s: (s != "H2O", s)):
            col, gas_form = gas_cols[species]
            gas_anchors = anchors.get(species, [])

            if method == "offset":
                delta = _mean_offset(rows, species, slot_ts, model=model,
                                     extrapolate=extrapolate,
                                     max_days=max_days, proxy=proxy_value)
                if not np.isfinite(delta):
                    continue
                values = pd.to_numeric(d[col], errors="coerce").to_numpy(float)
                # The offset must be a CONSTANT in the column's own quantity.
                # Going through density and back divides a mixing ratio by the
                # per-sample (1 - chi_w), which makes the subtracted amount
                # track water -- and therefore w. That is a spurious flux
                # change from the one method that promises not to change the
                # flux. Any conversion the anchor needs takes the slot-mean
                # state, so what leaves here is one number.
                shift = delta
                if gas_form == "MD":
                    shift = delta * float(np.nanmean(n_air))
                d[col] = values - shift
                applied[f"{col}"] = {"method": method,
                                     "form": gas_form,
                                     "mean_offset_mol_per_mol": delta,
                                     "shift_applied": float(shift),
                                     "state": source}
                continue

            curve = curves.get(species)
            if curve is None or not gas_anchors:
                continue
            a0 = offset_at(gas_anchors, slot_ts, model=model,
                           proxy=proxy_value, extrapolate=extrapolate,
                           max_extrapolation_days=max_days)
            if not np.isfinite(a0) or a0 == 0.0:
                continue
            if a0 >= 1.0:
                logger.warning("correct_concentration_drift: %s has an "
                               "absorptance offset of %.4g, which is not "
                               "physical; slot left uncorrected.", col, a0)
                continue

            values = pd.to_numeric(d[col], errors="coerce").to_numpy(float)
            values_bar = float(np.nanmean(values))
            # The slot's operating point, converted once. Taking the mean
            # BEFORE converting rather than after makes the round trip exact,
            # so a0 = 0 leaves the column untouched to the last bit.
            before = float(_to_density(np.asarray(values_bar), gas_form,
                                       n_air, chi_w))
            pe = float(curve.equivalent_pressure(
                p_bar, chi_w if species != "H2O" else None))

            rho_bar_true, gain = _gain_and_corrected_mean(curve, before, pe, a0)
            if not np.isfinite(gain):
                logger.warning(
                    "correct_concentration_drift: %s could not be corrected "
                    "at this operating point; slot left as measured.", col)
                continue

            native_bar_true = float(_from_density(
                np.asarray(rho_bar_true), gas_form, n_air, chi_w))
            d[col] = native_bar_true + gain * (values - values_bar)

            applied[col] = {
                "method": "fratini14",
                "a0": float(a0),
                "gain": float(gain),
                "mean_before_mol_m3": before,
                "mean_after_mol_m3": float(rho_bar_true),
                "state": source,
                "serial_number": curve.serial_number,
            }
            if species == "H2O":
                chi_w = float(np.nanmean(
                    _h2o_mole_fraction(d, gas_cols, n_air)))

    if applied:
        res.raw["drift_correction"] = applied
        for col, info in applied.items():
            if "gain" in info:
                res.raw[f"drift_a0_{col}"] = info["a0"]
                res.raw[f"drift_gain_{col}"] = info["gain"]
        # The state word says which temperature and pressure were used and,
        # where an ambient TA was passed over, why (``_cell_state``).
        logger.info("correct_concentration_drift: %s on %d column(s): %s",
                    method, len(applied),
                    ", ".join(f"{c} (gain {i['gain']:.5f}; state: {i['state']})"
                              if "gain" in i else f"{c} (state: {i['state']})"
                              for c, i in sorted(applied.items())))
    if skipped:
        res.raw["drift_correction_skipped"] = skipped
    return cfg, md, d, res


def _mean_offset(rows, species: str, slot_ts: float, *, model: str,
                 extrapolate: str, max_days: float, proxy: float) -> float:
    """The concentration offset (mol/mol) for the curve-free ``offset``
    method, interpolated by the same models but in concentration space."""
    from fluxit.drift import Anchor

    anchors = [Anchor(timestamp=r["timestamp"], gas=species,
                      absorptance_offset=r["measured"] - r["reference"],
                      cleaning=bool(r.get("cleaning")),
                      residual=0.0 if r.get("cleaning") else math.nan,
                      proxy=r.get("proxy", math.nan))
               for r in rows if r["gas"] == species]
    anchors.sort(key=lambda a: a.timestamp)
    if not anchors:
        return math.nan
    return offset_at(anchors, slot_ts, model=model, proxy=proxy,
                     extrapolate=extrapolate, max_extrapolation_days=max_days)


#: The method of a project that names none (fluxit-209, the default
#: pipeline): the drift correction is off: it needs the station's calibration record.
DEFAULT_METHOD = "none"


def correct_concentration_drift_driver(cfg, md, d, res):
    # before the failure policy: a retired key is the project's error, not
    # the slot's, and `skip` must not swallow it
    refuse_retired_drift_keys(cfg)
    if d.empty:
        return cfg, md, d, res

    algo = str(cfg.get("raw.correct_concentration_drift") or DEFAULT_METHOD).lower()
    failure = str(cfg.get("raw.correct_concentration_drift.failure_policy")
                  or DEFAULT_FAILURE_POLICY).lower()

    try:
        if algo in {"none", "off", "skip", ""}:
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo in METHODS:
            cfg, md, d, res = correct_concentration_drift_method(
                cfg, md, d, res, algo)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        logger.warning("correct_concentration_drift: unknown method '%s'; "
                       "skipping. Known: %s",
                       algo, ", ".join(sorted(METHODS)))
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res
    except Exception as e:
        if failure == "skip":
            logger.error("correct_concentration_drift failed (skip): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if failure == "warn":
            logger.warning("correct_concentration_drift failed (warn): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        raise
