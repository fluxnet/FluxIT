"""The unit of every column of a run's output (fluxit-255).

The output file is data from the line after its header: it carries no units
row, so a reader that expects FLUXNET's layout (``TIMESTAMP_START``, values on
line 2) reads it as it is. Its units are in a table beside it,
``<output stem>.units.json`` (:func:`units_path`), which the writer writes
when it closes (``writer.OrderedWriter._write_units``), and which
:func:`read_units` gives back as ``{column: unit}`` in the file's column
order, one entry for every column.

The units are the ones the values were written in, taken from where they are
decided: the writer's scaling (``units._scale_metrics_for_output``) reports,
value by value, the unit it converted to or found the value in, and the
writer keeps it per column. That is every unit the run itself knows. The
columns it cannot know -- a column no half hour filled, a value computed as a
plain number, a column the writer adds after scaling (the FLUXNET
timestamps, ``NIGHT``, ``SW_IN_POT``), the flags, counts and text -- are
named by :func:`column_unit`, from this module's tables and the output
profile, in that order:

1. a ``[units.override]`` the project sets;
2. a named column (:data:`NAMED_UNITS`), each with the place that computes it;
3. a per-gas analyser column (:data:`PREFIX_UNITS`);
4. a text column (``writer.is_text_column``): ``-``;
5. a covariance ``<A>_<B>_COV``: the product of its operands' units;
6. a suffix (:data:`SUFFIX_UNITS`, time lags in ``s``, flags, counts, test
   statistics ``1``);
7. a suffix that keeps its base's unit (:data:`SAME_AS_BASE_SUFFIXES`): the
   base's unit, resolved by these same rules;
8. for a column NO row filled only, the profile's unit for the variable
   taxonomy's type of its base: the unit the scaling would have converted a
   value of that type to (``units_profiles``). A column a row filled and the
   scaling did not record was not converted, so the profile's unit is not
   its unit.

A column none of them names has the unit ``""``: unknown, never guessed.

Unit spelling: the output profile's own (``umol/m^2/s``, ``degC``), a pint
unit written the same way (``kg/m^3``); ``1`` for a dimensionless number
(a ratio, a flag, a count); ``-`` for a column that holds text; the format
for a timestamp (``YYYYMMDDHHMM``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

#: The unit table's file name beside the output: ``<stem>.units.json``. JSON,
#: not CSV, so no ``*output*.csv`` pattern a reader lists outputs by picks it up.
UNITS_SUFFIX = ".units.json"

#: A column that holds text: no unit.
TEXT = "-"
#: A dimensionless number: a ratio, a flag, a count.
DIMENSIONLESS = "1"

#: Columns named one by one: the native base columns, the FLUXNET timestamps
#: and sun the writer adds after scaling, and the columns ``output_fluxnet``
#: derives as plain numbers from the scaled ones' SI inputs.
NAMED_UNITS: dict[str, str] = {
    # writer.OrderedWriter.BASE_COLS (dev/CLAUDE.md, the two contracts)
    "project_id": TEXT,
    "timestamp": "s",  # UTC epoch seconds at the slot start
    "ts_label": TEXT,
    "status": TEXT,
    "reason": TEXT,
    "file_path": TEXT,
    "file_hash": TEXT,
    # output_fluxnet.derive_timestamps / derive_night_swin
    "TIMESTAMP_START": "YYYYMMDDHHMM",
    "TIMESTAMP_END": "YYYYMMDDHHMM",
    "DOY_START": "d",
    "DOY_END": "d",
    "NIGHT": DIMENSIONLESS,
    "SW_IN_POT": "W/m^2",
    # run._flatten_*: the sonic's turbulence results, computed in SI from SI
    # covariances and never scaled (no unit map names them).
    "USTAR": "m/s",
    "MO_LENGTH": "m",
    "ZL": DIMENSIONLESS,
    # compute_wind_direction (wrap360) and the mean horizontal wind, as
    # computed: no unit map names them, so a profile does not scale them.
    "WD": "deg",
    "WD_MAG": "deg",
    "WS": "m/s",
    # run.py: ET = FH2O [mol m-2 s-1] x M_w / rho_water x 3600 x 1000
    "ET": "mm/h",
    # storage.py: SET = SH2O x M_w / rho_water x 3600 x 1000
    "SET": "mm/h",
    "SET_SINGLE": "mm/h",
    # thermodynamics.py's _wrap units, under output_fluxnet._RENAME_MAP's
    # names; flattened to their magnitudes before the writer, so unscaled.
    "AIR_DENSITY": "kg/m^3",
    "DRYAIR_DENSITY": "kg/m^3",
    "VAPOR_DENSITY": "kg/m^3",
    "AIR_RHO_CP": "J/m^3/K",
    "AIR_CP": "J/kg/K",
    "SPECIFIC_HEAT_EVAP": "J/kg",
    "SPECIFIC_HUMIDITY": DIMENSIONLESS,
    "VAPOR_DRYAIR_RATIO": DIMENSIONLESS,
    "VAPOR_PARTIAL_PRESSURE": "Pa",
    "VAPOR_PARTIAL_PRESSURE_SAT": "Pa",
    "AIR_MV": "m^3/mol",
    "DRYAIR_MV": "m^3/mol",
    "RHO_DRY": "mol/m^3",
    "RHO_WET": "mol/m^3",
    # output_fluxnet.derive_turbulence
    "TKE": "m^2/s^2",
    "TSTAR": "K",
    "BOWEN": DIMENSIONLESS,
    "VPD_USED": "hPa",
    "TDEW": "degC",
    # output_fluxnet.derive_method_echo: the methods as codes
    "WBOOST_APPLIED": TEXT, "AOA_METHOD": TEXT, "AXES_ROTATION_METHOD": TEXT,
    "DETRENDING_METHOD": TEXT, "WPL_APPLIED": TEXT, "BURBA_METHOD": TEXT,
    "SPECTRAL_CORRECTION_METHOD": TEXT,
    # The planar fit's surface order (run._output_schema_for_view)
    "ROTATION_PLANAR_FIT_HARMONICS": DIMENSIONLESS,
    # output_badm.derive_badm_columns: the metadata's own units
    # (metadata_keys.toml), path lengths mm -> cm, response times ms -> s
    "BADM_LOCATION_LAT": "deg",
    "BADM_LOCATION_LONG": "deg",
    "BADM_LOCATION_ELEV": "m",
    "BADM_HEIGHTC": "m",
    "DISPLACEMENT_HEIGHT": "m",
    "ROUGHNESS_LENGTH": "m",
    "FILE_TIME_DURATION": "min",
    "BADM_INST_AVERAGING_INT": "min",
    "BADM_INST_SAMPLING_INT": "Hz",  # the acquisition rate, under EP's name
    "LOGGER_SWVER_MAJOR": TEXT,
    "LOGGER_SWVER_MINOR": TEXT,
    "LOGGER_SWVER_REVISION": TEXT,
    "BADM_INST_HEIGHT_SA": "m",
    "BADM_INST_SA_GILL_ALIGN": TEXT,
    "BADM_SA_OFFSET_NORTH": "deg",
    "HPATH_SA": "cm",
    "VPATH_SA": "cm",
    "RESPONSE_TIME_SA": "s",
}

#: The per-gas analyser columns of ``output_badm`` (``<PREFIX><gas>``).
PREFIX_UNITS: tuple[tuple[str, str], ...] = (
    ("BADM_INST_MODEL_GA_", TEXT),
    ("MANUFACTURER_GA_", TEXT),
    ("HPATH_GA_", "cm"),
    ("VPATH_GA_", "cm"),
    ("RESPONSE_TIME_GA_", "s"),
    ("BADM_INST_GA_CP_TUBE_LENGTH_GA_", "cm"),
    ("BADM_INST_GA_CP_TUBE_IN_DIAM_GA_", "mm"),
    ("BADM_INST_GA_CP_TUBE_FLOW_RATE_GA_", "L/min"),
    ("BADM_INSTPAIR_EASTWARD_SEP_GA_", "cm"),
    ("BADM_INSTPAIR_NORTHWARD_SEP_GA_", "cm"),
    ("BADM_INSTPAIR_HEIGHT_SEP_GA_", "cm"),
)

#: The operands of the FLUXNET covariances (``run`` writes ``<A>_<B>_COV``):
#: the wind in SI, the sonic temperature in K; a gas (``<GAS>_MEAS``) in the
#: FLUXNET unit of its registry concentration type, the scale ``run`` applies
#: to it under every profile (``_CONC_TYPE_FACTOR``).
_COV_WIND = {"U": "m/s", "V": "m/s", "W": "m/s", "T_SONIC": "K"}

#: Suffixes whose unit does not depend on the column's variable.
SUFFIX_UNITS: tuple[tuple[str, str], ...] = (
    # Time lags: compensate_timelag stores seconds.
    ("_TLAG_ACTUAL", "s"), ("_TLAG_USED", "s"), ("_TLAG_NOMINAL", "s"),
    ("_TLAG_MIN", "s"), ("_TLAG_MAX", "s"), ("_TLAG_DEF", "s"),
    # Spectral correction factors and ratios.
    ("_SCF", DIMENSIONLESS),
    # Counts of samples.
    ("_COUNT", DIMENSIONLESS), ("_MISSING", DIMENSIONLESS), ("_NR", DIMENSIONLESS),
    ("_NREX", DIMENSIONLESS), ("_NUM_SPIKES", DIMENSIONLESS),
    # Flags and test statistics.
    ("_FLAG", DIMENSIONLESS), ("_STAT", DIMENSIONLESS), ("_TEST", DIMENSIONLESS),
    ("_SS", DIMENSIONLESS), ("_NSR", DIMENSIONLESS), ("_CORRDIFF", DIMENSIONLESS),
)

#: Suffixes whose value is the same quantity as the column it is appended to.
SAME_AS_BASE_SUFFIXES: tuple[str, ...] = (
    "_SIGMA", "_MIN", "_MAX", "_UNCORR", "_STAGE1", "_STAGE2", "_RANDUNC_HF",
)


def units_path(output_path: str | Path) -> Path:
    """The unit table beside ``output_path``."""
    p = Path(output_path)
    return p.with_name(p.stem + UNITS_SUFFIX)


def _profile(cfg: Any) -> tuple[str, bool]:
    from fluxit.config import flag_on
    from fluxit.units import DEFAULT_ENABLED, DEFAULT_OUTPUT_PROFILE
    get = cfg.get if cfg is not None else (lambda _k, d=None: d)
    scaled = flag_on(get("units.enabled", DEFAULT_ENABLED))
    profile = str(get("units.output_profile") or DEFAULT_OUTPUT_PROFILE)
    return profile, scaled


def _overrides(cfg: Any) -> dict[str, str]:
    if cfg is None:
        return {}
    return {k[len("units.override."):]: str(v) for k, v in cfg.items()
            if str(k).startswith("units.override.")}


def _profile_unit(column: str, profile_units: Mapping[str, str]) -> str:
    """The unit the scaling converts ``column``'s taxonomy type to."""
    from fluxit.columns import column_base
    from fluxit.variables_taxonomy import get_biomet_var_type, get_var_type
    base = column_base(column)
    vtype = get_var_type(base)
    if vtype == "unknown":
        vtype = get_biomet_var_type(base)
    return profile_units.get(vtype, "")


def _cov_operand(token: str) -> str:
    if token in _COV_WIND:
        return _COV_WIND[token]
    if not token.endswith("_MEAS"):
        return ""
    from fluxit.species import load_species_registry
    from fluxit.units_profiles import get_profile_units
    rec = load_species_registry().get(token[: -len("_MEAS")]) or {}
    return get_profile_units("FLUXNET").get(str(rec.get("concentration_type")), "")


def _cov_unit(column: str) -> str:
    """``<A>_<B>_COV``: the product of its operands' units."""
    from fluxit.units import _build_unit_registry, unit_text
    body = column[: -len("_COV")]
    for i, ch in enumerate(body):
        if ch != "_":
            continue
        a, b = _cov_operand(body[:i]), _cov_operand(body[i + 1:])
        if a and b:
            ureg = _build_unit_registry({}, "")
            return unit_text(ureg.Unit(a) * ureg.Unit(b))
    return ""


def column_unit(column: str, cfg: Any = None,
                recorded: Mapping[str, str] | None = None,
                filled: Iterable[str] | None = None) -> str:
    """The unit of one output column: the one the writer recorded for it,
    else the module's rules under ``cfg``'s output profile (``""`` when none
    names it). ``filled``: the columns some row of the run had a value in
    (``None``: none did)."""
    return table([column], recorded, cfg, filled)[column]


def _resolve(column: str, recorded: dict[str, str], overrides: dict[str, str],
             profile_units: Mapping[str, str], filled: set[str]) -> str:
    from fluxit.writer import is_text_column
    if recorded.get(column):
        return recorded[column]
    if column in overrides:
        return overrides[column]
    if column in NAMED_UNITS:
        return NAMED_UNITS[column]
    for prefix, unit in PREFIX_UNITS:
        if column.startswith(prefix):
            return unit
    if is_text_column(column):
        return TEXT
    if column.endswith("_COV"):
        return _cov_unit(column)
    for suffix, unit in SUFFIX_UNITS:
        if column.endswith(suffix):
            return unit
    for suffix in SAME_AS_BASE_SUFFIXES:
        if column.endswith(suffix) and len(column) > len(suffix):
            unit = _resolve(column[: -len(suffix)], recorded, overrides, profile_units,
                            filled)
            if unit:
                return unit
    # A column some row filled was written as the scaling left it, and the
    # scaling recorded no unit for it: it did not convert it, so the
    # profile's unit is not its unit. Only a column no row filled takes the
    # profile's unit, the one a value of its type would have been written in.
    if column in filled:
        return ""
    return _profile_unit(column, profile_units)


def table(columns: Iterable[str], recorded: Mapping[str, str] | None = None,
          cfg: Any = None, filled: Iterable[str] | None = None) -> dict[str, str]:
    """``{column: unit}`` for ``columns``, in their order."""
    from fluxit.units_profiles import get_profile_units
    profile, scaled = _profile(cfg)
    profile_units = get_profile_units(profile) if scaled else {}
    overrides = _overrides(cfg) if scaled else {}
    rec = dict(recorded or {})
    done = set(filled or ())
    return {c: _resolve(c, rec, overrides, profile_units, done) for c in columns}


def write_units(output_path: str | Path, columns: Iterable[str],
                recorded: Mapping[str, str] | None, cfg: Any = None,
                filled: Iterable[str] | None = None) -> Path:
    """Write the unit table of the output at ``output_path``; return its path."""
    from fluxit.atomic import written_beside
    profile, scaled = _profile(cfg)
    doc = {"output": Path(output_path).name,
           "profile": profile if scaled else None,
           "scaled": scaled,
           "units": table(columns, recorded, cfg, filled)}
    path = units_path(output_path)
    with written_beside(path) as tmp:
        tmp.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return path


def read_units(output_path: str | Path) -> dict[str, str]:
    """``{column: unit}`` of the output at ``output_path``, one entry per
    column in the file's order, read from the table the run wrote beside it.
    Raises ``FileNotFoundError`` when there is none (an output written
    before fluxit-255, or by another program)."""
    path = units_path(output_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    units = doc.get("units")
    if not isinstance(units, dict):
        raise TypeError(f"{path} holds no unit table")
    return {str(k): str(v) for k, v in units.items()}
