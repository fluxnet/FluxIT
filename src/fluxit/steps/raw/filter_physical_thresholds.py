"""Filter individual data points by physical plausibility thresholds."""
from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pint.errors import PintError

from fluxit.columns import expand_base_columns
from fluxit.config import DEFAULT_FAILURE_POLICY
from fluxit.units import wrap_res_quantities
from fluxit.utils import _load_callable_from_str

logger = logging.getLogger("fluxit")

# Physical thresholds (min, max) for the quantities that are not gases.
# SI-canonical internal units. Users override per variable via config keys.
#
# Gas bounds are NOT listed here: they are declared once per species in
# species.ini as a dry mixing ratio and derived below for every form, so
# that adding a gas does not mean editing this file.
DEFAULT_THRESHOLDS: dict[str, tuple[float, float]] = {
    "U":                    (-50.0,   50.0),     # m/s
    "V":                    (-50.0,   50.0),     # m/s
    "W":                    (-10.0,   10.0),     # m/s
    "T_SONIC":              (200.0,  350.0),     # K
    # Ambient state, screened because its slot mean feeds the
    # thermodynamics: air temperature, pressure, relative humidity.
    "TA":                   (200.0,  350.0),     # K
    "T_AIR":                (200.0,  350.0),     # K (read alias of TA)
    "PA":                   (50e3,   110e3),     # Pa
    "RH":                   (0.0,    105.0),     # percent (sensor overshoot tolerated)
    # A closed-path or laser analyser's own cell. Generic, not per model:
    # instruments.ini carries no operating ranges, and no manufacturer
    # specification of one is on this machine (task 093), so the bounds
    # are the physical envelope.
    # Temperature: the cell holds the sampled air, warmed by the instrument
    # and never cooled below it, so the bottom is TA's 200 K; the top is
    # raised from TA's 350 K to water's boiling point, since a heated cell
    # runs above the air, and a reading past 100 °C is a failed sensor.
    "T_CELL":               (200.0,  373.15),    # K
    "T_CELL_IN":            (200.0,  373.15),    # K
    "T_CELL_OUT":           (200.0,  373.15),    # K
    # Pressure: ambient (PA's top, 110 kPa) at most, plus generously what a
    # pump pushing the sample can add, 150 kPa; the bottom is positive and
    # three orders of magnitude below ambient, 0.1 kPa, so a dead transducer
    # reading zero is screened while a low-pressure laser cell is not.
    "PRESS_CELL":           (100.0,  150e3),     # Pa
}

#: The cell columns are instrument housekeeping the variables taxonomy does
#: not type, so ingest and the store leave them in the unit the logger wrote
#: (``T_CELL`` in °C, ``PRESS_CELL`` in kPa, as declared in the VID's
#: ``source_units``). Their bounds above are SI, like every other row, and
#: are converted to the column's own unit before the comparison.
_SI_UNIT_OF_UNTYPED: dict[str, str] = {
    "T_CELL": "K", "T_CELL_IN": "K", "T_CELL_OUT": "K", "PRESS_CELL": "Pa",
}

#: The cell columns, screened in a pass of their own ahead of the steps that
#: read them (the drift correction's state, the closed-path MD->MF factor),
#: so that a cell value outside its bounds reaches neither (task 098). The
#: pipeline runs the screen twice: ``part="cell"`` first, ``part="rest"``
#: where the screen always stood; each column is screened by one of them.
CELL_BASES: frozenset[str] = frozenset(_SI_UNIT_OF_UNTYPED)

#: The screen's parts: the cell columns, everything else, or both at once
#: (a direct call, as before the split).
PARTS = ("all", "cell", "rest")

# Molar density of air over any plausible surface condition: 25 mol/m³ is
# thinner than the summit of Denali at 40 °C, 50 mol/m³ colder and denser
# than any inhabited surface (p/RT with T 220-330 K, p 50-110 kPa spans
# 18-60; the screen only needs to be wider than reality, not tight).
_AIR_MOLAR_DENSITY_ENVELOPE = (25.0, 50.0)

#: Species already reported as having no declared bounds, so an unscreened
#: column is announced once rather than once per slot.
_UNBOUNDED_WARNED: set[str] = set()


def _gas_thresholds(base: str) -> tuple[float, float] | None:
    """Bounds for a gas column of any form, from the species registry.

    The registry declares one pair per species, as a dry mixing ratio in
    mol/mol. A mole fraction shares those bounds to the precision a
    plausibility screen needs (they differ by the water content, at most a few
    per cent). A molar density is the mixing ratio times the molar density of
    air, so the bounds are the product with the envelope above; a mass form
    multiplies by the molar mass. Returns None when the species declares no
    bounds, which the caller reports rather than treating as "screened and
    passed".

    The bounds are returned in the column's CANONICAL unit, the one the
    ingest harmonised the data to (the SI profile by variable type), which
    is mol/mol for every ratio since 2026-10-19. Until then the profile
    stored a trace gas's ratio in nmol/mol while these bounds, and every
    equation after them, assumed mol/mol: the TGA's methane at Logan lost
    every sample to the screen (REPORT-002, finding 3). Converting here keeps
    the screen right by construction, whatever the profile says.
    """
    from fluxit.constants import MW
    from fluxit.species import molar_mass, parse_species_form, plausible_bounds

    species, form = parse_species_form(base)
    if not species or not form:
        return None
    mr = plausible_bounds(species)
    if mr is None:
        return None
    lo, hi = mr
    if form in ("MR", "MF"):
        return _in_canonical_ratio_unit(base, lo, hi)
    rho_lo, rho_hi = _AIR_MOLAR_DENSITY_ENVELOPE
    if form == "MD":
        return lo * rho_lo, hi * rho_hi
    mm = molar_mass(species)
    if mm is None:
        return None
    mm_kg = mm * 1e-3                      # registry is g/mol
    if form in ("MMR", "MMF"):             # kg of gas per kg of air
        return lo * mm_kg / MW["AIR"], hi * mm_kg / MW["AIR"]
    if form == "MMD":                      # kg/m³
        return lo * rho_lo * mm_kg, hi * rho_hi * mm_kg
    return None


@functools.cache
def _ratio_scale(unit: str) -> float:
    """How many of ``unit`` one mol/mol is (1e9 for nmol/mol)."""
    from fluxit.units import _build_unit_registry
    ureg = _build_unit_registry({}, "")
    return float(ureg.Quantity(1.0, "mol/mol").to(unit).magnitude)


def _in_canonical_ratio_unit(base: str, lo: float, hi: float) -> tuple[float, float]:
    """``(lo, hi)`` given in mol/mol, in the canonical unit of ``base``'s type."""
    from fluxit.units_profiles import get_profile_units
    from fluxit.variables_taxonomy import get_var_type
    unit = get_profile_units("SI").get(get_var_type(base))
    if not unit:
        return lo, hi
    scale = _ratio_scale(unit)
    return lo * scale, hi * scale


def _warn_unbounded_once(col: str, base: str) -> None:
    """Report, once per column, that nothing screened it.

    An unscreened column used to be indistinguishable from a screened one
    that found nothing: no bounds, no exclusion count, no log line.
    """
    if col in _UNBOUNDED_WARNED:
        return
    _UNBOUNDED_WARNED.add(col)
    from fluxit.species import parse_species_form

    species, _form = parse_species_form(base)
    if species:
        logger.warning(
            "filter_physical_thresholds: species '%s' declares no "
            "plausible_min/plausible_max in species.ini, so column '%s' is "
            "NOT screened for physical plausibility.", species, col)
    else:
        logger.warning(
            "filter_physical_thresholds: no bounds for '%s', so column '%s' "
            "is NOT screened for physical plausibility. Set "
            "raw.filter_physical_thresholds.min/max.%s to screen it.",
            base, col, base)


#: Where a bound comes from (:func:`screen_plan`): the project's
#: ``raw.filter_physical_thresholds.min|max.<column or base>``, the table
#: :data:`DEFAULT_THRESHOLDS` (or, for a lone bound, :data:`_LONE_BOUND_FLOOR`),
#: the species registry (``species.ini`` ``plausible_min`` /
#: ``plausible_max``), open (the side of a lone bound that nothing bounds:
#: -inf or +inf, so that side screens nothing), or nowhere (not screened).
SOURCE_OVERRIDE = "override"
SOURCE_DEFAULT = "default"
SOURCE_SPECIES = "species"
SOURCE_OPEN = "open"
SOURCE_NONE = "none"

#: The missing side of a lone bound, for a quantity :data:`DEFAULT_THRESHOLDS`
#: does not list and that has a physical floor of its own: a wind speed is a
#: magnitude, so ``max.WS`` alone screens ``0 <= WS <= max`` (EddyPro's
#: ``al_u_max`` is likewise a lone maximum). A floor here never switches a
#: screen on by itself: with neither bound set the quantity stays unscreened
#: (for WS, U and V keep their own bounds).
_LONE_BOUND_FLOOR: dict[str, tuple[float | None, float | None]] = {
    "WS": (0.0, None),
}


@dataclass(frozen=True)
class _Resolved:
    """A column's bounds as configured (SI, or the gas's canonical unit),
    where each came from, and why there are none."""
    bounds: tuple[float, float] | None
    source_min: str
    source_max: str
    reason: str = ""


def _resolve_thresholds_sourced(cfg, col: str, base: str, *, warn: bool = True) -> _Resolved:
    """:func:`_resolve_thresholds` with each bound's source (``SOURCE_*``).

    ``warn`` False reports nothing in the log: a caller that only shows
    the bounds (:func:`screen_plan` for a UI) must not use up the run's
    one warning per column."""
    # Check user-specified per-column thresholds first
    lo = cfg.get(f"raw.filter_physical_thresholds.min.{col}")
    hi = cfg.get(f"raw.filter_physical_thresholds.max.{col}")
    if lo is None:
        lo = cfg.get(f"raw.filter_physical_thresholds.min.{base}")
    if hi is None:
        hi = cfg.get(f"raw.filter_physical_thresholds.max.{base}")
    src_lo = SOURCE_OVERRIDE if lo is not None else SOURCE_NONE
    src_hi = SOURCE_OVERRIDE if hi is not None else SOURCE_NONE

    # Fall back to the table for non-gases, and to the species registry for
    # gases, in whichever form the column is reported.
    if lo is None or hi is None:
        default, src = DEFAULT_THRESHOLDS.get(base), SOURCE_DEFAULT
        if not default:
            default, src = _gas_thresholds(base), SOURCE_SPECIES
        if default is None and lo is None and hi is None:
            if warn:
                _warn_unbounded_once(col, base)
            from fluxit.species import parse_species_form
            species, _form = parse_species_form(base)
            return _Resolved(None, SOURCE_NONE, SOURCE_NONE,
                             f"species '{species}' declares no plausible_min/plausible_max "
                             f"in species.ini" if species else
                             f"no bounds for '{base}': set raw.filter_physical_thresholds."
                             f"min.{base} or .max.{base} to screen it")
        if default is None:
            # A bound given alone applies on its own (fluxit-143): the other
            # side is the quantity's physical floor where it has one, else open.
            floor_lo, floor_hi = _LONE_BOUND_FLOOR.get(base, (None, None))
            default = (-np.inf if floor_lo is None else floor_lo,
                       np.inf if floor_hi is None else floor_hi)
            src_lo_default = SOURCE_OPEN if floor_lo is None else SOURCE_DEFAULT
            src_hi_default = SOURCE_OPEN if floor_hi is None else SOURCE_DEFAULT
        else:
            src_lo_default = src_hi_default = src
        if lo is None:
            lo, src_lo = default[0], src_lo_default
        if hi is None:
            hi, src_hi = default[1], src_hi_default

    try:
        return _Resolved((float(lo), float(hi)), src_lo, src_hi)
    except (TypeError, ValueError):
        return _Resolved(None, SOURCE_NONE, SOURCE_NONE,
                         f"the bounds ({lo!r}, {hi!r}) do not read as numbers")


def _resolve_thresholds(cfg, col: str, base: str) -> tuple[float, float] | None:
    """Resolve (min, max) thresholds for a column from config or defaults.

    Each side is the project's override, else the default (the table or the
    species registry). A bound set alone applies on its own: where there is
    no default the other side is :data:`_LONE_BOUND_FLOOR`'s (0 for WS) or
    open (-inf / +inf). None only where neither side is set nor defaulted.
    """
    return _resolve_thresholds_sourced(cfg, col, base).bounds


def _column_unit(md: dict[str, Any], d: pd.DataFrame, col: str) -> str:
    """The unit ``col`` has in the frame now, or ``""`` if nothing says.

    ``d.attrs["_units_current"]`` where ingest recorded it; otherwise the
    VID's declared ``source_units`` -- what a frame read from the store
    holds for a column the taxonomy does not type, and what every frame
    holds with unit harmonisation off (as ``correct_concentration_drift``
    reads the same columns).
    """
    current = d.attrs.get("_units_current") or {}
    unit = str(current.get(col) or "").strip() if isinstance(current, dict) else ""
    if not unit and isinstance(md, dict):
        block = md.get(f"vid.{col}")
        if isinstance(block, dict):
            unit = str(block.get("source_units") or "").strip()
    return unit


def _si_bounds_in(cfg: dict[str, Any], si_unit: str, unit: str,
                  lo: float, hi: float) -> tuple[float, float]:
    """``(lo, hi)`` given in ``si_unit``, expressed in ``unit``, in the
    project's unit registry (the one ingest converted with)."""
    from fluxit.units import _build_unit_registry
    ureg = _build_unit_registry(cfg, cfg.get("__ini_path__", ""))
    a = float(ureg.Quantity(lo, si_unit).to(unit).magnitude)
    b = float(ureg.Quantity(hi, si_unit).to(unit).magnitude)
    return (a, b) if a <= b else (b, a)


#: Untyped columns already reported as unscreenable for want of a unit.
_UNITLESS_WARNED: set[str] = set()


def _in_column_unit(cfg: dict[str, Any], md: dict[str, Any], d: pd.DataFrame,
                    col: str, base: str, bounds: tuple[float, float]
                    ) -> tuple[tuple[float, float] | None, str]:
    """``(bounds in col's unit, "")``, or ``(None, why not)``; see
    :func:`_bounds_in_column_unit`, which says it in the log."""
    si_unit = _SI_UNIT_OF_UNTYPED.get(base)
    if si_unit is None:
        return bounds, ""
    unit = _column_unit(md, d, col)
    if not unit:
        return None, (f"the column declares no source_units (its bounds are in {si_unit} "
                      f"and its unit is unknown)")
    try:
        return _si_bounds_in(cfg, si_unit, unit, float(bounds[0]), float(bounds[1])), ""
    except (PintError, TypeError, ValueError):
        return None, f"its bounds ({si_unit}) cannot be expressed in its unit {unit!r}"


def _bounds_in_column_unit(cfg: dict[str, Any], md: dict[str, Any], d: pd.DataFrame,
                           col: str, base: str,
                           bounds: tuple[float, float], *,
                           warn: bool = True) -> tuple[float, float] | None:
    """``bounds`` (SI) in the unit ``col`` is held in, for an untyped column.

    Columns the taxonomy types are SI in the frame and pass through
    unchanged. For a cell column whose unit nobody declared, None: comparing
    a cell temperature in °C against bounds in K would discard every sample,
    so it is left unscreened and the run says so once (``warn``).
    """
    out, _why = _in_column_unit(cfg, md, d, col, base, bounds)
    if out is None and warn and col not in _UNITLESS_WARNED:
        _UNITLESS_WARNED.add(col)
        si_unit = _SI_UNIT_OF_UNTYPED.get(base)
        unit = _column_unit(md, d, col)
        if not unit:
            logger.warning(
                "filter_physical_thresholds: column '%s' declares no source_units, "
                "so it is NOT screened for physical plausibility (its bounds are "
                "in %s and its unit is unknown).", col, si_unit)
        else:
            logger.warning(
                "filter_physical_thresholds: cannot express the bounds of '%s' "
                "(%s) in its unit %r, so it is NOT screened.", col, si_unit, unit)
    return out


#: Prefix of the bounds the screen applied, ``abslim.min.<col>`` and
#: ``abslim.max.<col>`` in ``res.raw`` (``WS`` for the joint wind speed).
#: They are for the slot trace's step plots (fluxit-141) and are not output
#: columns: ``run._map_output_labels`` drops them.
BOUND_PREFIX = "abslim."


def _record_bounds(cfg: dict[str, Any], res, name: str, lo: float, hi: float,
                   unit: str) -> None:
    """Keep the bounds ``name`` was compared against, in ``unit``, the unit
    of the column as the screen read it.

    A Pint quantity in that unit where it is known and parses; otherwise the
    plain number, which the driver wraps as dimensionless like the counts.
    """
    lo_q, hi_q = float(lo), float(hi)
    if unit:
        try:
            from fluxit.units import _build_unit_registry
            ureg = _build_unit_registry(cfg, cfg.get("__ini_path__", ""))
            lo_q, hi_q = ureg.Quantity(float(lo), unit), ureg.Quantity(float(hi), unit)
        except (PintError, TypeError, ValueError, AttributeError):
            lo_q, hi_q = float(lo), float(hi)
    res.raw[f"{BOUND_PREFIX}min.{name}"] = lo_q
    res.raw[f"{BOUND_PREFIX}max.{name}"] = hi_q


#: Prefix of the project's per-column bounds, ``<prefix>min.<name>`` and
#: ``<prefix>max.<name>``, ``<name>`` a column, a column's base, or ``WS``.
OVERRIDE_PREFIX = "raw.filter_physical_thresholds."

#: Override keys already reported as matching no column, so a key is
#: announced once per process rather than once per slot.
_UNMATCHED_WARNED: set[str] = set()


@dataclass(frozen=True)
class UnmatchedOverride:
    """An override key whose name is no column the screen sees, nor a
    column's base, nor ``WS``, so the screen never reads it; ``suggested``
    are the keys that would set the same bound on the columns it most
    likely meant (same species in another form, or the same base on
    another instrument), empty where nothing comes close."""
    key: str
    suggested: tuple[str, ...] = ()


def _suggest_names(name: str, columns: list[str]) -> list[str]:
    """The names, among ``columns`` and their bases, that ``name`` most
    likely meant: the same gas species in the form the frame holds it in
    (a closed path's mole fraction is a mixing ratio by the time the screen
    reads it; a bare species name, any form of it), else the same base,
    matched without regard to case, on the
    key's instrument where it names one, else on any."""
    from fluxit.species import parse_species_form

    base, _, handle = name.partition("@")
    species, _form = parse_species_form(base)

    def same_quantity(col: str) -> bool:
        cbase = col.split("@", 1)[0]
        if species:
            return parse_species_form(cbase)[0] == species
        # a bare species name (``max.CO2``) means that gas in any form
        return cbase.upper() == base.upper() or parse_species_form(cbase)[0] == base.upper()

    hits = [c for c in columns if same_quantity(c)]
    if handle:
        on_handle = [c for c in hits if c.partition("@")[2].upper() == handle.upper()]
        return sorted(set(on_handle or hits))
    return sorted({c.split("@", 1)[0] for c in hits})


def unmatched_overrides(cfg, columns: list[str]) -> list[UnmatchedOverride]:
    """The ``raw.filter_physical_thresholds.min|max.<name>`` keys of ``cfg``
    that the screen, seeing ``columns``, never reads (:func:`_resolve_thresholds_sourced`
    looks up ``<column>`` and ``<base>``, and ``WS``), each with the keys that
    would work where there are any."""
    names = set(columns) | {c.split("@", 1)[0] for c in columns} | {WS}
    out: list[UnmatchedOverride] = []
    # Cfg has items() and no keys()
    for k in (str(item[0]) for item in cfg.items()):
        if not k.startswith(OVERRIDE_PREFIX):
            continue
        rest = k[len(OVERRIDE_PREFIX):]
        side, dot, name = rest.partition(".")
        if side not in ("min", "max") or not dot or not name or name in names:
            continue
        out.append(UnmatchedOverride(
            k, tuple(f"{OVERRIDE_PREFIX}{side}.{n}" for n in _suggest_names(name, columns))))
    return out


def _warn_unmatched_overrides_once(cfg, columns: list[str]) -> None:
    """Report, once per key, an override key that matches nothing the screen
    sees: it used to be ignored without a word, so a bound written for a
    name the screen does not use (``max.CO2_MOLE_FRACTION@B`` on a closed
    path, which the screen sees as ``CO2_MIXING_RATIO@B``) looked set and
    screened nothing."""
    for miss in unmatched_overrides(cfg, columns):
        if miss.key in _UNMATCHED_WARNED:
            continue
        _UNMATCHED_WARNED.add(miss.key)
        if miss.suggested:
            logger.warning(
                "filter_physical_thresholds: '%s' matches no column the screen sees, "
                "so it is ignored; %s would set that bound, in that column's unit.",
                miss.key, " or ".join(f"'{s}'" for s in miss.suggested))
        else:
            logger.warning(
                "filter_physical_thresholds: '%s' matches no column the screen sees, "
                "so it is ignored.", miss.key)


#: The kinds of :class:`PlannedBound`: one frame column screened against its
#: own bounds; the joint horizontal wind speed (``WS``) that screens U and V
#: together; a U or V column the joint wind speed stands in for.
KIND_COLUMN = "column"
KIND_JOINT = "joint"
KIND_BY_JOINT = "by_joint"

#: The name of the joint wind speed's entry and of its override keys.
WS = "WS"


@dataclass(frozen=True)
class PlannedBound:
    """What the screen does with one column (:func:`screen_plan`).

    ``min`` / ``max`` are in ``unit``, the unit the column has when the
    screen reads it ("" where nothing declares it); both None where it is
    not screened, and ``reason`` then says why. ``source_min`` /
    ``source_max`` are ``SOURCE_*``. ``columns`` are the frame columns the
    entry screens: the column itself, or the sonic's U and V for the joint
    wind speed. ``part`` is the pass that screens it (``"cell"`` or
    ``"rest"``). ``override_unit`` is the unit an override
    (``raw.filter_physical_thresholds.min|max.<column>``) is read in: the
    SI unit for a cell column, which the screen converts, else ``unit``.
    ``min_override`` / ``max_override`` are the same bounds in
    ``override_unit``, as resolved before any conversion (equal to ``min`` /
    ``max`` where the two units are one); None where not screened, ±inf
    where a side is open.
    """
    column: str
    base: str
    kind: str
    part: str
    min: float | None
    max: float | None
    unit: str
    override_unit: str
    source_min: str
    source_max: str
    screened: bool
    columns: tuple[str, ...] = ()
    reason: str = ""
    min_override: float | None = None
    max_override: float | None = None


def screen_plan(cfg: dict[str, Any], md: dict[str, Any], d: pd.DataFrame,
                part: str = "all", *, warn: bool = True) -> list[PlannedBound]:
    """The bounds the screen applies to ``d`` in the pass ``part``, per
    column, and the joint wind speed's; reads the frame's columns and
    attributes, never its values, so an empty frame with the run's columns
    and attributes gives the run's plan (``fluxit.threshold_bounds``).

    The screen itself (:func:`_filter_physical_thresholds_default`) applies
    exactly this plan; there is no other path from settings to bounds.
    ``warn`` False keeps the log's one-per-column warnings for the run.
    """
    if part not in PARTS:
        raise ValueError(f"filter_physical_thresholds: unknown part {part!r}")

    columns_raw = cfg.get("raw.filter_physical_thresholds.columns")
    if columns_raw:
        columns = [c.strip() for c in str(columns_raw).split(",") if c.strip()]
        columns = expand_base_columns(d, columns)
    else:
        columns = list(d.select_dtypes(include=[np.number]).columns)
    if warn and part != "cell":
        # The later pass reads the names the conversions ahead of it gave
        # (a closed path's MF is MR by then); the cell pass reads them before.
        _warn_unmatched_overrides_once(cfg, columns)
    if part == "cell":
        columns = [c for c in columns if c.split("@", 1)[0] in CELL_BASES]
    elif part == "rest":
        columns = [c for c in columns if c.split("@", 1)[0] not in CELL_BASES]

    plan: list[PlannedBound] = []
    # Horizontal wind speed filter: if WS threshold is set, filter U and V
    # jointly by sqrt(U² + V²), matching EddyPro's al_u_max behavior.
    sonic_cols = d.attrs.get("_sonic_cols", {}) or {}
    u_col = sonic_cols.get("U")
    v_col = sonic_cols.get("V")
    ws_bounds = None
    ws_on = False
    if part != "cell":
        ws = _resolve_thresholds_sourced(cfg, WS, WS, warn=warn)
        ws_bounds = ws.bounds
        ws_on = bool(ws_bounds is not None and u_col and v_col
                     and u_col in d.columns and v_col in d.columns)
        ws_unit = _column_unit(md, d, u_col) if u_col else ""
        reason = ws.reason if ws_bounds is None else (
            "" if ws_on else "the anemometer has no U and V columns to screen jointly")
        plan.append(PlannedBound(
            column=WS, base=WS, kind=KIND_JOINT, part="rest",
            min=ws_bounds[0] if ws_on else None, max=ws_bounds[1] if ws_on else None,
            unit=ws_unit, override_unit=ws_unit,
            source_min=ws.source_min, source_max=ws.source_max, screened=ws_on,
            columns=(u_col, v_col) if ws_on else (), reason=reason,
            min_override=ws_bounds[0] if ws_on else None,
            max_override=ws_bounds[1] if ws_on else None))

    for col in columns:
        base = col.split("@", 1)[0]
        pass_ = "cell" if base in CELL_BASES else "rest"
        unit = _column_unit(md, d, col)
        # Skip U and V if WS filter was applied (already handled jointly)
        if base in ("U", "V") and ws_bounds is not None:
            mine = ws_on and col in (u_col, v_col)
            plan.append(PlannedBound(
                column=col, base=base, kind=KIND_BY_JOINT, part=pass_,
                min=ws_bounds[0] if mine else None, max=ws_bounds[1] if mine else None,
                unit=unit, override_unit=unit,
                source_min=plan[0].source_min, source_max=plan[0].source_max,
                screened=mine, columns=(col,),
                reason="" if mine else ("the joint wind speed has bounds, which take the "
                                        "place of U's and V's own, and does not screen "
                                        "this column"),
                min_override=ws_bounds[0] if mine else None,
                max_override=ws_bounds[1] if mine else None))
            continue
        override_unit = _SI_UNIT_OF_UNTYPED.get(base) or unit
        resolved = _resolve_thresholds_sourced(cfg, col, base, warn=warn)
        bounds, reason = resolved.bounds, resolved.reason
        if bounds is not None:
            bounds, reason = _in_column_unit(cfg, md, d, col, base, bounds)
            if bounds is None and warn:
                _bounds_in_column_unit(cfg, md, d, col, base, resolved.bounds)
        plan.append(PlannedBound(
            column=col, base=base, kind=KIND_COLUMN, part=pass_,
            min=bounds[0] if bounds is not None else None,
            max=bounds[1] if bounds is not None else None,
            unit=unit, override_unit=override_unit,
            source_min=resolved.source_min if bounds is not None else SOURCE_NONE,
            source_max=resolved.source_max if bounds is not None else SOURCE_NONE,
            screened=bounds is not None, columns=(col,), reason=reason,
            min_override=float(resolved.bounds[0]) if bounds is not None else None,
            max_override=float(resolved.bounds[1]) if bounds is not None else None))
    return plan


def _filter_physical_thresholds_default(cfg: dict[str, Any], md: dict[str, Any],
                                        d: pd.DataFrame, res: dict, part: str = "all"):
    """NaN-out individual data points that fall outside physical plausibility bounds.

    ``part`` (:data:`PARTS`): ``"cell"`` screens the cell columns only,
    ``"rest"`` every other column and the joint wind speed, ``"all"`` both.
    The cell pass's count is kept in ``physical_threshold_filtered_cell`` and
    added into the later pass's ``physical_threshold_filtered_total``, which
    therefore counts the whole screen either way.

    Beside each column's count ``nrex.abslim.<col>`` it records the bounds it
    compared the column against, ``abslim.min.<col>`` and ``abslim.max.<col>``
    in the column's unit (:data:`BOUND_PREFIX`). Where the joint wind speed
    screened U and V, their bounds are the wind speed's, ``abslim.min.WS`` and
    ``abslim.max.WS``, and U and V have none of their own.
    """
    if d.empty:
        return cfg, md, d, res
    plan = screen_plan(cfg, md, d, part)

    # The joint horizontal wind speed, sqrt(U² + V²), screens U and V
    # together where it has bounds (EddyPro's al_u_max).
    joint = next((p for p in plan if p.kind == KIND_JOINT), None)
    ws_filtered = 0
    if joint is not None and joint.screened:
        u_col, v_col = joint.columns
        # copy=True for the reason given in the per-column loop below: the
        # in-place NaN assignment raised on a read-only view (fluxit-141).
        u_arr = pd.to_numeric(d[u_col], errors="coerce").to_numpy(dtype=float, copy=True)
        v_arr = pd.to_numeric(d[v_col], errors="coerce").to_numpy(dtype=float, copy=True)
        ws = np.sqrt(u_arr**2 + v_arr**2)
        ws_lo, ws_hi = joint.min, joint.max
        outside = ((ws < ws_lo) | (ws > ws_hi)) & np.isfinite(ws)
        ws_filtered = int(outside.sum())
        if ws_filtered > 0:
            u_arr[outside] = np.nan
            v_arr[outside] = np.nan
            d[u_col] = u_arr
            d[v_col] = v_arr
            logger.debug("physical_threshold: WS filtered %d values (bounds=%.2f..%.2f)",
                         ws_filtered, ws_lo, ws_hi)
        res.raw[f"nrex.abslim.{u_col}"] = ws_filtered
        res.raw[f"nrex.abslim.{v_col}"] = ws_filtered
        _record_bounds(cfg, res, WS, ws_lo, ws_hi, joint.unit)

    total_filtered = ws_filtered
    for entry in plan:
        # U and V under a joint wind speed with bounds are its (above)
        if entry.kind != KIND_COLUMN or not entry.screened:
            continue
        col, lo, hi = entry.column, entry.min, entry.max
        # copy=True: under pandas copy-on-write, to_numpy() on an already-float
        # column returns a read-only view, and the in-place ``arr[outside] = nan``
        # below would raise "assignment destination is read-only". We mutate and
        # write back, so an independent writable array is wanted regardless.
        arr = pd.to_numeric(d[col], errors="coerce").to_numpy(dtype=float, copy=True)
        outside = (arr < lo) | (arr > hi)
        # Don't count already-NaN values
        outside = outside & np.isfinite(arr)
        n_filtered = int(outside.sum())
        if n_filtered > 0:
            arr[outside] = np.nan
            d[col] = arr
            logger.debug("physical_threshold: %s filtered %d values (bounds=%.6e..%.6e)",
                         col, n_filtered, lo, hi)
        res.raw[f"nrex.abslim.{col}"] = n_filtered
        _record_bounds(cfg, res, col, lo, hi, entry.unit)
        total_filtered += n_filtered

    if part == "cell":
        res.raw["physical_threshold_filtered_cell"] = total_filtered
        if total_filtered:
            logger.debug("physical_threshold: the cell screen, ahead of the drift "
                         "correction, filtered %d values", total_filtered)
        return cfg, md, d, res
    if part == "rest":
        # the cell pass ran earlier in the same slot: its count is the
        # screen's too (wrapped as a dimensionless quantity by its driver)
        prior = res.raw.get("physical_threshold_filtered_cell", 0)
        total_filtered += int(getattr(prior, "magnitude", prior) or 0)
    res.raw["physical_threshold_filtered_total"] = total_filtered
    return cfg, md, d, res


def filter_physical_thresholds_custom(cfg: dict[str, Any], md: dict[str, Any],
                                      d: pd.DataFrame, res: dict):
    dotted = cfg.get("raw.filter_physical_thresholds.custom_callable")
    if not dotted:
        raise ValueError("raw.filter_physical_thresholds.custom_callable is required for custom filtering.")
    extra = cfg.get("raw.filter_physical_thresholds.custom_extra_path")
    fn = _load_callable_from_str(dotted, extra)
    out = fn(cfg, md, d, res)
    if not isinstance(out, tuple) or len(out) != 4:
        raise ValueError("Custom physical threshold callable must return (cfg, md, d, res).")
    return out


#: The method of a project that names none (fluxit-209, the default
#: pipeline): the plausibility bounds of ``DEFAULT_THRESHOLDS`` and the species registry.
DEFAULT_METHOD = "default"


def filter_physical_thresholds_driver(cfg: dict[str, Any], md: dict[str, Any],
                                      d: pd.DataFrame, res: dict, part: str = "all"):
    """
    Driver for physical plausibility threshold filtering.
    NaN-out individual data points (not whole records) outside physical bounds.

    ``part`` is which columns this pass screens (:data:`PARTS`). The raw
    pipeline runs the screen twice under the one switch: ``"cell"`` ahead of
    the drift correction and the MF->MR conversion, which read the cell
    temperature and pressure, and ``"rest"`` where the screen always stood
    (task 098). A ``custom`` method is the user's callable and runs once, in
    the ``"rest"`` pass (or ``"all"``); the ``"cell"`` pass then does nothing.

    Options:
        raw.filter_physical_thresholds = default | custom | none
        raw.filter_physical_thresholds.columns = optional comma-separated list
        raw.filter_physical_thresholds.min.<VAR> = override minimum for variable
        raw.filter_physical_thresholds.max.<VAR> = override maximum for variable
        raw.filter_physical_thresholds.custom_callable = module.func
        raw.filter_physical_thresholds.custom_extra_path = optional ; separated sys.path entries
        raw.filter_physical_thresholds.failure_policy = fail|skip|warn
    """
    if d.empty:
        return cfg, md, d, res

    algo = str(cfg.get("raw.filter_physical_thresholds") or DEFAULT_METHOD).lower()
    failure = str(cfg.get("raw.filter_physical_thresholds.failure_policy") or DEFAULT_FAILURE_POLICY).lower()

    try:
        if algo in {"none", "off", "skip"}:
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo in {"default", "basic", "on"}:
            cfg, md, d, res = _filter_physical_thresholds_default(cfg, md, d, res, part=part)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if part == "cell":
            # custom: the user's callable runs once, in the later pass;
            # unknown: the later pass says so
            return cfg, md, d, res
        if algo == "custom":
            cfg, md, d, res = filter_physical_thresholds_custom(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        logger.warning("Unknown physical threshold method '%s'; skipping.", algo)
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res
    except Exception as e:
        if failure == "skip":
            logger.error("Physical threshold filter failed (skip): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if failure == "warn":
            logger.warning("Physical threshold filter failed (warn): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        raise
