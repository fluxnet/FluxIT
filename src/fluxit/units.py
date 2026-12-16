from __future__ import annotations

import logging
import pathlib
import threading

import pandas as pd
import pint

from fluxit.units_profiles import get_profile_units
from fluxit.variables_taxonomy import get_biomet_var_type, get_var_type
from fluxit.columns import column_base, vid_to_physical_name
from fluxit.config import _resolve_path, flag_on

logger = logging.getLogger("fluxit")

# One pint.UnitRegistry per (process, definitions-file). Constructing a registry
# reparses pint's entire definitions file (~139 ms) — the onboard path built
# ~10 per slot (10.9 min / 27 % of a 40-min run). Memoize instead: registries
# are read-only after construction (the only mutation, load_definitions, happens
# below, before caching), so sharing one is safe. The lock guards the first
# build against the onboard writer thread racing the pool's parent process.
_REGISTRY_CACHE: dict[str | None, pint.UnitRegistry] = {}
_REGISTRY_LOCK = threading.Lock()


def _build_unit_registry(cfg: dict, ini_path: str) -> pint.UnitRegistry:
    defs = cfg.get("units.definitions_file")
    key: str | None = None
    if defs:
        base = pathlib.Path(ini_path).resolve().parent
        key = str(_resolve_path(base, defs))
    with _REGISTRY_LOCK:
        ureg = _REGISTRY_CACHE.get(key)
        if ureg is None:
            ureg = pint.UnitRegistry()
            if key:
                ureg.load_definitions(key)
            _REGISTRY_CACHE[key] = ureg
        return ureg


def wrap_res_quantities(cfg: dict, res: dict, unit: str = "dimensionless") -> dict:
    if not res:
        return res
    try:
        ureg = _build_unit_registry(cfg, cfg.get("__ini_path__", ""))
    except Exception:
        return res
    out = dict(res)
    for k, v in out.items():
        if isinstance(v, pint.Quantity):
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            try:
                out[k] = ureg.Quantity(v, unit)
            except Exception:
                out[k] = v
    return out


def _units_from_vids(vids_dict: dict, vids_used: list[str]) -> dict:
    """Find input (raw) units from vid.* sections, keyed by physical column name."""
    units = {}
    for vid in vids_used:
        sec = f"vid.{vid}"
        u = vids_dict.get(sec, {}).get("source_units")
        if not u:
            continue
        col, _base, _role_full, _role_id = vid_to_physical_name(vid)
        units[col] = u
    return units


def _mass_to_molar_factors(ureg: pint.UnitRegistry, from_map: dict, to_map: dict) -> dict:
    """Columns whose declared unit is a MASS density while the variable is a MOLAR density.

    A LI-7500 logged through a Campbell datalogger reports CO2 in mg m-3 and H2O in
    g m-3, and EddyPro metadata calls both ``molar_density``; a converted profile
    then declares ``mg/m^3`` for ``CO2_MOLAR_DENSITY``. Pint cannot cross [mass] and
    [substance]; the species registry can, through the molar mass. Returns
    ``{column: molar mass in g/mol}`` for the columns that need it and refuses a
    species that declares none rather than storing a mass as a molar density.
    """
    from fluxit.species import molar_mass, parse_species_form

    mass_per_volume = ureg("kg/m^3").dimensionality
    mol_per_volume = ureg("mol/m^3").dimensionality
    factors: dict[str, float] = {}
    for col, from_u in from_map.items():
        to_u = to_map.get(col)
        if not to_u:
            continue
        try:
            same = ureg(from_u).dimensionality == mass_per_volume and ureg(to_u).dimensionality == mol_per_volume
        except (pint.errors.PintError, ValueError, TypeError):
            continue   # an unparsable unit fails loudly in the conversion itself
        if not same:
            continue
        species, _form = parse_species_form(column_base(col))
        mm = molar_mass(species) if species else None
        if mm is None:
            raise ValueError(
                f"{col}: source_units {from_u} is a mass density but the variable is a molar "
                f"density, and species {species!r} declares no molar_mass in species.ini")
        factors[col] = mm
        logger.info("%s: %s divided by the molar mass of %s (%.5f g/mol) -> %s",
                    col, from_u, species, mm, to_u)
    return factors


def _convert_columns_inplace(d: pd.DataFrame, ureg: pint.UnitRegistry, from_map: dict, to_map: dict,
                             molar_masses: dict | None = None):
    Q_ = ureg.Quantity
    for col, from_u in from_map.items():
        to_u = to_map.get(col)
        if not to_u or col not in d.columns:
            continue
        arr = pd.to_numeric(d[col], errors="coerce").to_numpy()
        if molar_masses and col in molar_masses:
            # mass density -> molar density through the species' molar mass (g/mol)
            per_mol = Q_(arr, from_u).to("g/m^3") / Q_(molar_masses[col], "g/mol")
            d[col] = per_mol.to(to_u).magnitude
        else:
            d[col] = Q_(arr, from_u).to(to_u).magnitude
        logger.debug("Converting %s: %s -> %s", col, from_u, to_u)


# ── What validation checks a unit against (fluxit-286) ──────────────────
# The metadata gate and the project check refuse a unit the run could not
# convert, before any slot is processed. They hold no table of their own:
# a column's internal unit is the SI profile's unit for its taxonomy type,
# as ingest (``harmonize_units_on_ingest_from_metadata``,
# ``biomet.biomet_conversion_plan``) and the output scaling
# (``_scale_metrics_for_output``) look it up, and a source unit is tried
# with the conversion ingest itself runs.

#: An analyser's cell temperature and pressure: no taxonomy type, so stored
#: and written in the unit their source declares, but the closed-path MD ->
#: MF conversion and the drift correction read them in these units
#: (``convert_gas_mf_to_mr``, ``correct_concentration_drift``), so their
#: source unit must convert to it.
CELL_UNITS = {"T_CELL": "K", "T_CELL_IN": "K", "PRESS_CELL": "Pa"}


def internal_unit(column: str, *, biomet: bool = False) -> tuple[str | None, str]:
    """``(unit, type)``: the unit the engine holds ``column`` in, and the
    taxonomy type that decides it.

    An EC column takes its EC type; with none (``unknown``) the output
    scaling types it by the biomet taxonomy (``_output_type``), so that
    type's unit is the one its values must convert to. A biomet column
    takes its biomet type, as ``biomet_conversion_plan`` does. ``None``
    for a column of no type with a unit: it is stored and written in the
    unit its source declares. An analyser's cell variable (:data:`CELL_UNITS`)
    is untyped and stored so too, but the raw steps read it in its unit
    there, typed ``cell temperature`` / ``cell pressure``.
    """
    si = get_profile_units("SI")
    base = column_base(column)
    if biomet:
        vtype = get_biomet_var_type(base)
        return si.get(vtype), vtype
    vtype = get_var_type(base)
    if vtype == "unknown":
        if base in CELL_UNITS:
            u = CELL_UNITS[base]
            return u, "cell_temperature" if u == "K" else "cell_pressure"
        btype = get_biomet_var_type(base)
        return si.get(btype), btype
    return si.get(vtype), vtype


def ingest_conversion_error(ureg: pint.UnitRegistry, column: str, from_u: str,
                            to_u: str, *, molar: bool = True) -> str | None:
    """Why one value of ``column`` in ``from_u`` would not convert to
    ``to_u`` the way ingest converts it, or ``None`` when it does. ``molar``:
    the EC ingest, which takes a mass density to a molar density through
    the species' molar mass; the biomet ingest does not."""
    d = pd.DataFrame({column: [1.0]})
    try:
        molar = (_mass_to_molar_factors(ureg, {column: from_u}, {column: to_u})
                 if molar else None)
        _convert_columns_inplace(d, ureg, {column: from_u}, {column: to_u}, molar)
    except Exception as e:  # noqa: BLE001 -- pint raises several unrelated types
        return f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}".rstrip(": ")
    return None


def unit_examples(vtype: str) -> list[str]:
    """The spellings every output profile gives ``vtype``, SI first: units
    a source may declare for a column of that type (any unit of the same
    dimension converts; these are the ones the engine itself writes)."""
    from fluxit.units_profiles import OUTPUT_PROFILES
    vtype = {"cell_temperature": "temperature", "cell_pressure": "pressure"}.get(vtype, vtype)
    seen: list[str] = []
    for name in ("SI", *[p for p in OUTPUT_PROFILES if p != "SI"]):
        u = get_profile_units(name).get(vtype)
        if u and u not in seen:
            seen.append(u)
    return seen


def source_unit_refusal(ureg: pint.UnitRegistry, column: str, units: str, *,
                        biomet: bool = False) -> str | None:
    """Why the run cannot convert ``column`` declared in ``units``, as a
    sentence the metadata gate shows, or ``None`` when it can.

    Only a unit that parses reaches this (the gate refuses one that does
    not first). A typed column must convert to its internal unit with the
    conversion ingest runs; the output profiles all write a type in a unit
    of the same dimension (``tests/test_unit_table_converts.py``), so a
    unit that reaches the internal one reaches every output too.
    """
    target, vtype = internal_unit(column, biomet=biomet)
    if not target:
        return None
    # Only the EC ingest divides a mass density by a molar mass; an EC
    # column typed by the biomet taxonomy is converted by the output
    # scaling's plain pint conversion.
    ec_typed = not biomet and get_var_type(column_base(column)) != "unknown"
    err = ingest_conversion_error(ureg, column, units, target, molar=ec_typed)
    if err is None:
        return None
    examples = ", ".join(unit_examples(vtype)) or target
    return (f"source_units {units!r} does not convert to {target}, the unit "
            f"FluxIT reads {column_base(column)} in ({vtype.replace('_', ' ')}): "
            f"{err}. Declare a unit of the same dimension, such as {examples}.")


#: ``units.enabled`` when the project does not set it: on (fluxit-209). The
#: raw data are harmonised to SI at ingest and the output scaled to
#: ``units.output_profile``, as biomet always read it (``biomet.py``). Off
#: leaves every column in the units its source declares.
DEFAULT_ENABLED = "true"

#: ``units.output_profile`` when the project does not set it: the FLUXNET
#: units, and ``-9999`` for a missing value unless ``output.err_label`` says
#: otherwise (``writer.py``).
DEFAULT_OUTPUT_PROFILE = "FLUXNET"


def harmonize_units_on_ingest_from_metadata(cfg: dict, d: pd.DataFrame,
                                            vids_dict: dict, vids_used: list[str], ini_path: str):
    if not flag_on(cfg.get("units.enabled", DEFAULT_ENABLED)):
        return
    inp_units = _units_from_vids(vids_dict, vids_used)
    profile_units = get_profile_units("SI")

    units_current: dict[str, str] = {}
    canon: dict[str, str] = {}
    for col, from_u in inp_units.items():
        base = column_base(col)
        vtype = get_var_type(base)
        canon_u = profile_units.get(vtype)
        if canon_u:
            canon[col] = canon_u
            units_current[col] = canon_u
        else:
            units_current[col] = from_u

    ureg = _build_unit_registry(cfg, ini_path)
    molar = _mass_to_molar_factors(ureg, inp_units, canon)
    _convert_columns_inplace(d, ureg, inp_units, canon, molar)
    logger.debug("Final deep-copy unit conversion applied.")
    d.attrs["_units_current"] = units_current


def convert_for_output_copy(cfg: dict, d: pd.DataFrame, ini_path: str) -> pd.DataFrame:
    """Convert canonical internal units to presentation (output) units."""
    if not flag_on(cfg.get("units.enabled", DEFAULT_ENABLED)):
        return d

    cur = d.attrs.get("_units_current")
    if not cur:
        return d

    profile_name = str(cfg.get("units.output_profile") or DEFAULT_OUTPUT_PROFILE)
    profile_units = get_profile_units(profile_name)
    overrides = {k[len("units.override."):]: v for k, v in cfg.items() if k.startswith("units.override.")}

    out_map = {}
    for var in cur.keys():
        vtype = get_var_type(column_base(var))
        if var in overrides:
            out_map[var] = overrides[var]
        elif vtype in profile_units:
            out_map[var] = profile_units[vtype]
        else:
            out_map[var] = cur[var]

    ureg = _build_unit_registry(cfg, ini_path)
    d2 = d.copy(deep=True)
    _convert_columns_inplace(d2, ureg, cur, out_map)
    d2.attrs["_units_current"] = out_map
    return d2


def _infer_canonical_units_from_metrics(flat: dict) -> dict:
    """
    Infer canonical (SI) units for metric keys (e.g., U, U_SIGMA) using the SI profile + taxonomy.
    """
    profile_units = get_profile_units("SI")
    out: dict[str, str] = {}
    for k in (flat or {}).keys():
        var_with_inst, suffix = _parse_metric_key(str(k))
        # suffix is None for bare mean values (FLUXNET convention) or a stat name
        if suffix in {"count", "missing"}:
            continue
        base = column_base(var_with_inst)
        vtype = get_var_type(base)
        u = profile_units.get(vtype)
        if u and var_with_inst not in out:
            out[var_with_inst] = u
    return out


_STAT_SUFFIX_MAP = {
    "mean": "mean",
    "std": "std",
    "sigma": "std",
    "min": "min",
    "max": "max",
    "count": "count",
    "missing": "missing",
    "td": "td",
}


def _parse_metric_key(key: str) -> tuple[str, str | None]:
    """
    Split a metric key like 'CO2_MOLE_FRACTION_MEAN' into ('CO2_MOLE_FRACTION', 'mean').
    Only recognizes standard stat suffixes; otherwise returns (key, None).
    """
    if "_" not in key:
        return key, None
    base, suffix = key.rsplit("_", 1)
    norm = _STAT_SUFFIX_MAP.get(str(suffix).lower())
    if not norm:
        return key, None
    return base, norm


def _convert_reuse_entry_to_canonical(entry: dict, ureg: pint.UnitRegistry) -> dict:
    """Convert reused metrics (stored in output units) back to canonical SI for internal use.

    A number whose conversion fails is ``None`` (missing), never kept in the
    output unit where SI is assumed (fluxit-287); a value that is not a
    number (a text column) is kept as it is."""
    data = dict(entry.get("data", entry))
    units_map = entry.get("units_current", {}) if isinstance(entry, dict) else {}
    canon_units = get_profile_units("SI")
    out: dict = {}
    failed: dict[str, str] = {}
    for k, v in data.items():
        number = _number_or_none(v)
        if number is _NOT_A_NUMBER:
            out[k] = v
            continue
        if number is None:
            out[k] = None
            continue
        try:
            base_var, suffix = _parse_metric_key(k)
            if suffix in {"count", "missing"}:
                out[k] = number
                continue
            base_name = column_base(base_var)
            vtype = get_var_type(base_name)
            from_u = units_map.get(base_var) or units_map.get(base_name)
            to_u = canon_units.get(vtype)
            if from_u and to_u and from_u != to_u:
                out[k] = ureg.Quantity(number, from_u).to(to_u).magnitude
            else:
                out[k] = number
        except Exception as e:  # noqa: BLE001 -- the value is missing
            out[k] = None
            failed[k] = short_error(e)
    if failed:
        logger.warning("Reused values could not be converted to SI and are missing: %s",
                       ", ".join(f"{k} ({e})" for k, e in failed.items()))
    return out


#: :func:`_number_or_none`'s answer for a value that is not a number.
_NOT_A_NUMBER = object()


def _number_or_none(v):
    """``v`` as a float; ``None`` for a missing value (None, NaN);
    :data:`_NOT_A_NUMBER` for anything else (a text, a list)."""
    if v is None:
        return None
    try:
        number = float(v)
    except (TypeError, ValueError):
        return _NOT_A_NUMBER
    return None if pd.isna(number) else number


#: Result keys the output writes as computed, whatever their name's tail
#: reads as to the variable taxonomy (:func:`_scale_metrics_for_output`).
_UNSCALED_PREFIXES = ("DETREND_",)


def unit_text(unit) -> str:
    """A unit as the output names it: a profile's own spelling
    (``umol/m^2/s``) kept as it is, a pint unit written the same way
    (``kg/m^3``), a dimensionless quantity ``1``."""
    if isinstance(unit, pint.Unit):
        if unit.dimensionless and str(unit) in ("dimensionless", ""):
            return "1"
        # ASCII, as the profiles are: pint writes micro as a Greek mu.
        return format(unit, "~C").replace("**", "^").replace("µ", "u").replace("μ", "u")
    text = str(unit).strip()
    return "1" if text in ("", "dimensionless") else text


#: The longest exception text a failed row's reason or a failed variable's
#: log line carries.
_ERROR_TEXT_MAX = 160


def short_error(e: BaseException) -> str:
    """``e`` as a reason or a log line says it: its type and the first line
    of its message, cut to :data:`_ERROR_TEXT_MAX` characters."""
    lines = str(e).strip().splitlines()
    text = f"{type(e).__name__}: {lines[0].strip()}" if lines else type(e).__name__
    if len(text) > _ERROR_TEXT_MAX:
        text = text[:_ERROR_TEXT_MAX - 3] + "..."
    return text


def _scale_metrics_for_output(cfg: dict, flat: dict, units_current: dict, ini_path: str,
                              written_units: dict | None = None,
                              failures: dict | None = None) -> dict:
    """
    Scale numeric metrics for each base var using Pint, assuming pure scale conversions.
    Skips affine conversions (e.g., K->C) and non-numeric fields (count, missing).

    ``written_units``, when given, is filled with the unit each returned key
    is in, as this function leaves it: the unit it converted the value to,
    the unit it found the value in when it left it alone, ``1`` for a count
    or a spectral correction factor. A key whose unit this function does not
    know (a plain number no unit map names) is not entered; the output's
    unit table (:mod:`fluxit.output_units`) names those.

    A key whose conversion raises is returned ``None`` (the output's missing
    value) with no unit, and ``failures``, when given, gets ``{key: error}``
    for it (fluxit-287): its value in the unit it was computed in would be
    written under a column the unit table gives another unit. A value in a
    known unit pint does not convert to the column's is not a failure: it is
    written in its own unit and labelled so, as before. What fails
    before any one variable is looked at (the cfg, the output profile, the
    unit registry) raises: it concerns the whole row.
    """
    record = written_units if written_units is not None else {}
    if not flag_on(cfg.get("units.enabled", DEFAULT_ENABLED)):
        _record_unscaled_units(flat or {}, units_current or {}, record)
        return flat

    units_current = units_current or {}
    flat = flat or {}

    profile_name = str(cfg.get("units.output_profile") or DEFAULT_OUTPUT_PROFILE)
    profile_units = get_profile_units(profile_name)
    overrides = {k[len("units.override."):]: v for k, v in cfg.items() if k.startswith("units.override.")}
    ureg = _build_unit_registry(cfg, ini_path)

    def _compatible(from_u: str, to_u: str) -> bool:
        try:
            ureg.Quantity(1.0, from_u).to(to_u)
            return True
        except (pint.errors.PintError, TypeError, ValueError):
            return False

    def _output_type(var: str, from_u: str | None) -> str:
        """The EC taxonomy's type, else the biomet's: a biomet column is
        written under its FLUXNET name, and ``P`` is precipitation there
        where the EC taxonomy reads pressure; the unit it carries decides."""
        vtype = get_var_type(column_base(var))
        biomet_type = get_biomet_var_type(column_base(var))
        if vtype == "unknown" or (
                biomet_type != vtype and from_u and profile_units.get(vtype)
                and not _compatible(from_u, profile_units[vtype])):
            return biomet_type
        return vtype

    # A failure from here on is tied to one variable: that variable is
    # written missing in this row, the rest of the row is scaled (fluxit-287).
    # What raised above (the cfg, the profile, the unit registry) is tied to
    # none, and the writer fails the row (fluxit-285).
    failed = failures if failures is not None else {}
    bad_vars: dict[str, str] = {}
    desired_units = {}
    for var, from_u in units_current.items():
        try:
            vtype = _output_type(var, from_u)
            desired_units[var] = overrides.get(var) or profile_units.get(vtype) or from_u
        except Exception as e:  # noqa: BLE001 -- the variable is written missing
            bad_vars[var] = short_error(e)
    # Also cover vars in flat that aren't in units_current (e.g. td gas means)
    for k in flat.keys():
        base_var, _suffix = _parse_metric_key(str(k))
        if base_var not in desired_units and base_var not in bad_vars:
            try:
                vtype = _output_type(base_var, None)
                target = overrides.get(base_var) or profile_units.get(vtype)
            except Exception as e:  # noqa: BLE001 -- the variable is written missing
                bad_vars[base_var] = short_error(e)
                continue
            if target:
                desired_units[base_var] = target

    seen_vars = set()
    for k in flat.keys():
        var_with_inst, suffix = _parse_metric_key(str(k))
        seen_vars.add(var_with_inst)

    # Build per-variable conversion info: (from_unit, to_unit, is_affine)
    # Affine conversions (e.g. K->degC) require Pint .to(); multiplicative
    # conversions (e.g. Pa->kPa) can use a precomputed scale factor.
    conv_info: dict[str, tuple] = {}  # var -> (from_u, to_u, scale_or_None)
    for var in seen_vars:
        try:
            conv_info[var] = _conversion(var, units_current, desired_units, ureg)
        except Exception as e:  # noqa: BLE001 -- the variable is written missing
            bad_vars[var] = short_error(e)

    out = dict(flat)

    def _fail(key: str, error: str) -> None:
        out[key] = None
        record.pop(key, None)
        failed[key] = error

    for k, v in list(out.items()):
        # SCFs are dimensionless ratios — never apply flux unit conversion.
        # The detrending's parameters (DETREND_SLOPE_<COLUMN>, _TIME_CONSTANT_,
        # _ALS_LAM_, _ALS_P_) are written as computed under every profile: a
        # slope in the column's internal unit per sample, a time constant in
        # s, the ALS weights dimensionless. Their names end in the column's,
        # so the taxonomy types a gas column's as a concentration and they
        # were written x 1e9 (fluxit-218).
        if k.endswith("_SCF") or k.startswith(_UNSCALED_PREFIXES):
            if isinstance(v, pint.Quantity):
                out[k] = v.magnitude
            if k.endswith("_SCF"):
                record[k] = "1"
            continue
        base_var, suffix = _parse_metric_key(k)
        if suffix in {"count", "missing"}:
            if isinstance(v, pint.Quantity):
                out[k] = v.magnitude
            record[k] = "1"
            continue
        bad = bad_vars.get(base_var) or bad_vars.get(column_base(base_var))
        if bad:
            _fail(k, bad)
            continue
        try:
            value, unit = _scale_value(k, v, base_var, suffix, desired_units, conv_info, ureg)
        except Exception as e:  # noqa: BLE001 -- the value is written missing
            # Its value in the unit it was computed in would sit under a
            # column the unit table gives another unit (fluxit-287).
            _fail(k, short_error(e))
            continue
        out[k] = value
        if unit:
            record[k] = unit
    return out


def _converts(ureg: pint.UnitRegistry, from_u, to_u) -> bool:
    """Whether pint converts ``from_u`` to ``to_u``."""
    try:
        ureg.Quantity(1.0, from_u).to(to_u)
        return True
    except (pint.errors.PintError, TypeError, ValueError):
        return False


def _conversion(var: str, units_current: dict, desired_units: dict,
                ureg: pint.UnitRegistry) -> tuple:
    """``(from_unit, to_unit, mode)`` of output variable ``var`` for
    :func:`_scale_metrics_for_output`: ``mode`` is ``None`` when the value is
    left as found, ``"affine"`` when the conversion has an offset (K -> degC,
    done by pint per value), else the scale factor. Two units pint does not
    convert between leave the value as found, in ``from_u`` and labelled so;
    anything else that raises, raises."""
    vtype = get_var_type(column_base(var))
    from_u = units_current.get(var) or units_current.get(column_base(var)) or units_current.get(vtype)
    to_u = desired_units.get(var) or desired_units.get(column_base(var)) or desired_units.get(vtype)
    logger.debug("Checking var %s -> type %s from %s to %s", var, vtype, from_u, to_u)
    if not from_u or not to_u or from_u == to_u:
        return from_u, to_u, None
    if not _converts(ureg, from_u, to_u):
        logger.warning("Unit conversion failed for var %s (%s -> %s)", var, from_u, to_u)
        return from_u, to_u, None
    # Affine when the two points' offset is not zero.
    q0 = ureg.Quantity(0.0, from_u).to(to_u).magnitude
    q1 = ureg.Quantity(1.0, from_u).to(to_u).magnitude
    if abs(q0) > 1e-15:
        return from_u, to_u, "affine"
    return from_u, to_u, q1 - q0


def _scale_value(key: str, v, base_var: str, suffix: str | None, desired_units: dict,
                 conv_info: dict, ureg: pint.UnitRegistry) -> tuple:
    """Output key ``key``'s value ``v`` scaled for output, for
    :func:`_scale_metrics_for_output`: ``(value, unit)``, ``unit`` the unit
    the value is now in, ``None`` when none is known. Raises when the
    conversion fails; the caller writes the value missing."""
    if isinstance(v, pint.Quantity):
        to_u = desired_units.get(base_var) or desired_units.get(column_base(base_var))
        if not to_u:
            return v.magnitude, unit_text(v.units)
        if _converts(ureg, v.units, to_u):
            if suffix == "std":
                # Sigma is a spread — strip affine offset, keep scale only.
                scale = (ureg.Quantity(1.0, v.units).to(to_u).magnitude
                         - ureg.Quantity(0.0, v.units).to(to_u).magnitude)
                return v.magnitude * scale, unit_text(to_u)
            return v.to(to_u).magnitude, unit_text(to_u)
        if not v.unitless:
            # A unit the column's cannot be reached from (a <GAS>_MEAS_*
            # statistic in mol m-3 under a mole fraction's umol/mol): the
            # value is written in the unit it carries, and the unit table
            # names that unit, so nothing is under a unit it is not in.
            return v.magnitude, unit_text(v.units)
        # ``wrap_res_quantities`` gives every plain number a step leaves in
        # ``res.raw`` the unit "dimensionless": a number with no unit, not a
        # ratio. When it cannot go to its column's unit (WS_MAX, to m/s) it is
        # the plain number it is, taken below like every other: written
        # labelled "1" as before, it put an SI wind speed in the unit table
        # as a ratio (fluxit-287).
        v = v.magnitude
    info = conv_info.get(base_var)
    if not info:
        return v, None
    from_u, to_u, mode = info
    if mode is None:
        # Left as found: in its own unit when one is known.
        return v, (unit_text(from_u) if from_u else None)
    try:
        number = float(v)
    except (TypeError, ValueError):
        # Not a number (None for a value the slot lost, a text): left as
        # it is and no unit said for it. Saying the unconverted unit made
        # it the column's whole unit in the unit table when this row came
        # first (the writer keeps a column's first unit), over the
        # converted values of every later row (fluxit-285).
        return v, None
    if mode == "affine":
        if suffix == "std":
            # Standard deviation is a spread — no zero-point offset.
            # Use only the scale factor (K→°C scale is 1.0, so sigma
            # keeps its numeric value, which is correct).
            q0 = ureg.Quantity(0.0, from_u).to(to_u).magnitude
            q1 = ureg.Quantity(1.0, from_u).to(to_u).magnitude
            return number * (q1 - q0), unit_text(to_u)
        return ureg.Quantity(number, from_u).to(to_u).magnitude, unit_text(to_u)
    if mode != 1.0:
        return number * mode, unit_text(to_u)
    return v, unit_text(to_u)


def _record_unscaled_units(flat: dict, units_current: dict, record: dict) -> None:
    """The units of a row the output leaves unscaled (``units.enabled``
    off): each value in the unit the run computed it in."""
    for k, v in flat.items():
        base_var, suffix = _parse_metric_key(str(k))
        if suffix in {"count", "missing"} or str(k).endswith("_SCF"):
            record[k] = "1"
        elif isinstance(v, pint.Quantity):
            record[k] = unit_text(v.units)
        else:
            from_u = units_current.get(base_var) or units_current.get(column_base(base_var))
            if from_u:
                record[k] = unit_text(from_u)


def _convert_stats_to_canonical(row: dict, from_profile: str, ureg: pint.UnitRegistry) -> dict:
    """Convert reused stats from a previous output profile back to canonical units.

    A number whose conversion fails is ``None`` (missing), never kept in the
    profile's unit where SI is assumed (fluxit-287); a value that is not a
    number is kept as it is."""
    from_units = get_profile_units(from_profile)
    canon_units = get_profile_units("SI")
    result = {}
    for k, val in row.items():
        v = _number_or_none(val)
        if v is _NOT_A_NUMBER or v is None:
            result[k] = None if v is None else val
            continue
        try:
            var, suffix = _parse_metric_key(k)
            if suffix in {"count", "missing"}:
                result[k] = v
                continue
            vtype = get_var_type(column_base(var))
            from_u = from_units.get(vtype)
            to_u = canon_units.get(vtype)
            if from_u and to_u and from_u != to_u:
                v = ureg.Quantity(v, from_u).to(to_u).magnitude
            result[k] = v
        except Exception as e:  # noqa: BLE001 -- the value is missing
            logger.warning("Stat conversion failed for %s from %s -> canonical: %s; it is "
                           "missing.", k, from_profile, e)
            result[k] = None
    return result
