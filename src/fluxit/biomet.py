"""Biomet at flux runtime: stored records → one value per flux slot.

Aggregates biomet per flux slot using per-variable rules from
``variables_taxonomy``. The records come from the store when one holds
onboarded biomet (``fluxit.onboard_biomet`` put the distinct measured channels
there, converted to fluxit canonical SI); otherwise they
are read straight from an ICOS L2 Meteo CSV, which is the path for projects
that never build a store.

Slot aggregation lives here rather than in onboarding because it depends on
``time.slot_minutes``, a processing setting: the same stored records aggregate
differently under a 30-minute and a 60-minute slot, and neither answer belongs
in the store.

This module replaces the legacy multi-profile reader (no more
``biomet.metadata_file``, ``biomet.profile_id``, ``[vid.*]`` sections,
``biomet.despike.*``, ``biomet.aggregation``, ``biomet.input_timestamp_ref``).

Assumed source file format (ICOS ETC L2 Meteo):
- Single-row header with column names; no units row.
- ``TIMESTAMP_START`` and ``TIMESTAMP_END`` columns in ``yyyymmddHHMM``,
  local standard time (no DST).
- Replicates use flat ``_<n>`` suffix; ``_<n>_SD`` / ``_<n>_N`` companions
  are diagnostic and ignored here.
- ``-9999`` is the missing-value sentinel.

EC consumes only bare-name primaries (``TA``, ``PA``, ``RH``, ...); the rest
land in ``res.bm`` but are not used by the flux pipeline.
"""
from __future__ import annotations

import logging
import pathlib
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from fluxit.biomet_catalogue import VARIABLES as _BIOMET_VARIABLES
from fluxit.config import DEFAULT_USE_BIOMET_FOR_TD, _resolve_path_cfg, flag_on
from fluxit.timeline import _resolve_utc_offset
from fluxit.units import _build_unit_registry, _convert_columns_inplace
from fluxit.units_profiles import get_profile_units
from fluxit.variables_taxonomy import (
    get_biomet_aggregation_rule,
    get_biomet_var_type,
    is_biomet_replicate,
    is_biomet_statistic_companion,
)

logger = logging.getLogger("fluxit")


# Source units in published ICOS L2 Meteo files (ICOS ETC convention).
# Looked up by *base name* after stripping replicate suffix. If a column's
# base name is not here, no unit conversion is applied for that column.
# These values are best-effort and should be cross-checked against the
# authoritative ICOS ETC QA/QC document when implementing process biomet.
ICOS_L2_SOURCE_UNITS: dict[str, str] = {
    "TA": "degC",
    "TS": "degC",
    "PA": "kPa",
    "RH": "percent",
    "VPD": "hPa",
    "WS": "m/s",
    "WD": "deg",
    "P": "mm",
    "P_SNOW": "mm",
    "D_SNOW": "cm",
    "SW_IN": "W/m^2",
    "SW_OUT": "W/m^2",
    "LW_IN": "W/m^2",
    "LW_OUT": "W/m^2",
    "NETRAD": "W/m^2",
    "G": "W/m^2",
    "ALB": "dimensionless",
    "PPFD_IN": "umol/m^2/s",
    "PPFD_OUT": "umol/m^2/s",
    "PPFD_DIF": "umol/m^2/s",
    "PPFD_BC_IN": "umol/m^2/s",
    "SWC": "percent",
}
for _code, _definition in _BIOMET_VARIABLES.items():
    ICOS_L2_SOURCE_UNITS.setdefault(_code, _definition.source_unit)


# Biomet formats only onboarding reads (fluxit.biomet_tables); the direct
# path below reads an ICOS L2 file and would misread them.
_STORE_ONLY_FORMATS = frozenset({"campbell", "csv"})


@dataclass
class BiometBundle:
    enabled: bool
    by_slot: dict[int, dict]
    vars: list[str]
    units: dict[str, str]
    use_for_td: bool
    #: Per slot, each variable's ``(minimum, maximum, count)`` over its
    #: stored records (``_aggregate_to_slots(extremes=...)``); filled only
    #: when ``load_biomet_bundle(extremes=True)`` asked, as the reduction does.
    extremes: dict[int, dict] = field(default_factory=dict)


def _cfg_bool(val: Any, default: bool = False) -> bool:
    return flag_on(val, default)


def _resolve_biomet_file(cfg: dict, ini_path: str) -> pathlib.Path | None:
    raw = cfg.get("biomet.data_file") or cfg.get("biomet.data_path")
    if not raw:
        return None
    base = pathlib.Path(ini_path).resolve().parent
    return _resolve_path_cfg(base, raw)


def _strip_replicate_index(name: str) -> str:
    """Return the bare name (no trailing ``_<n>``)."""
    from fluxit.variables_taxonomy import _strip_biomet_suffix
    return _strip_biomet_suffix(name)


# A biomet column's name in the flux output is its FLUXNET name. An ICOS
# L2 source carries it already, and ``ep2fluxit`` writes it for an EddyPro
# biomet file; a GHG archive's biomet keeps the SmartFlux labels (the
# replicate index stripped at onboarding), translated here. A label not
# listed is written as it is.
FLUXNET_BIOMET_NAMES: dict[str, str] = {
    "SWIN": "SW_IN", "SWOUT": "SW_OUT", "LWIN": "LW_IN", "LWOUT": "LW_OUT",
    "RN": "NETRAD", "PPFD": "PPFD_IN", "PPFDD": "PPFD_DIF", "PPFDR": "PPFD_OUT",
    "PPFDBC": "PPFD_BC_IN", "P_RAIN": "P", "SHF": "G", "SNOWD": "D_SNOW",
    "TC": "T_CANOPY", "LWS": "LEAF_WET", "MWS": "WS_MAX",
}
# Labels that take a FLUXNET name only when no primary label claims it: a
# SmartFlux writes both RG (global radiation) and SWIN.
_SECONDARY_BIOMET_LABELS: dict[str, str] = {"RG": "SW_IN"}

# A GHG or Campbell column keeps its ``_H_V_R`` position unless it is
# ``_1_1_1`` (``onboard_biomet.ghg_biomet_store_name``). A station whose only
# radiometer is wired at ``_1_1_2`` (the GHG week's CNR4) then has no
# primary: its ``SWIN_1_1_2`` takes the FLUXNET name ``SW_IN`` when it is
# the only column of that variable and no primary claims the name.
_POSITIONED = re.compile(r"^(.+?)_\d+_\d+_\d+$")


def _fluxnet_name_of_label(label: str) -> str | None:
    """The FLUXNET name a bare label stands for, or None for a label that
    has none (a logger channel, a vendor index)."""
    up = label.upper()
    name = _SECONDARY_BIOMET_LABELS.get(up) or FLUXNET_BIOMET_NAMES.get(up, up)
    known = name in ICOS_L2_SOURCE_UNITS or name in FLUXNET_BIOMET_NAMES.values()
    return name if known else None


def biomet_output_names(columns: list[str]) -> dict[str, str]:
    """``{biomet column: its flux-output name}``; two columns never share
    one name, the first keeping the FLUXNET name and the other its own. A
    positioned column (``SWIN_1_1_2``) is named last: it takes its
    variable's FLUXNET name only as that variable's one positioned column
    with no primary, and otherwise keeps its own."""
    taken: set[str] = set()
    names: dict[str, str] = {}
    positioned: dict[str, str] = {}
    for col in columns:
        m = _POSITIONED.match(col)
        fluxnet = _fluxnet_name_of_label(m.group(1)) if m else None
        if fluxnet is not None:
            positioned[col] = fluxnet
    secondary = [c for c in columns
                 if c.upper() in _SECONDARY_BIOMET_LABELS and c not in positioned]
    for col in [c for c in columns if c not in secondary and c not in positioned] + secondary:
        name = (_SECONDARY_BIOMET_LABELS.get(col.upper())
                or FLUXNET_BIOMET_NAMES.get(col.upper(), col))
        if name in taken:
            name = col
        taken.add(name)
        names[col] = name
    claims = Counter(positioned.values())
    for col, fluxnet in positioned.items():
        name = fluxnet if claims[fluxnet] == 1 and fluxnet not in taken else col
        taken.add(name)
        names[col] = name
    return {c: names[c] for c in columns}


def _parse_icos_timestamps(df: pd.DataFrame,
                           utc_offset_seconds: int) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``TIMESTAMP_START`` / ``TIMESTAMP_END`` to UTC epoch arrays.

    Input strings are ``yyyymmddHHMM`` in local standard time (no DST).
    """
    ts_start = pd.to_datetime(df["TIMESTAMP_START"].astype(str),
                              format="%Y%m%d%H%M", errors="raise")
    ts_end = pd.to_datetime(df["TIMESTAMP_END"].astype(str),
                            format="%Y%m%d%H%M", errors="raise")
    ts_start_utc = ts_start - pd.Timedelta(seconds=utc_offset_seconds)
    ts_end_utc = ts_end - pd.Timedelta(seconds=utc_offset_seconds)
    # Force seconds-precision before int conversion: pandas defaults vary by
    # version (3.x can return datetime64[s], earlier returned [ns]), so an
    # explicit cast keeps the int values precision-agnostic.
    return (ts_start_utc.values.astype("datetime64[s]").astype("int64"),
            ts_end_utc.values.astype("datetime64[s]").astype("int64"))


def _select_bare_columns(columns: list[str]) -> list[str]:
    """Keep only bare-name primary columns.

    Drops timestamps, replicate-indexed columns (``<var>_<n>``), and
    statistic companions (``<var>_<n>_SD``, ``<var>_<n>_N``).
    """
    out: list[str] = []
    for c in columns:
        if c in {"TIMESTAMP_START", "TIMESTAMP_END"}:
            continue
        if is_biomet_statistic_companion(c):
            continue
        if is_biomet_replicate(c):
            continue
        out.append(c)
    return out


def _select_stored_columns(columns: list[str]) -> list[str]:
    """Keep distinct measured channels, including ICOS H/V/R positions.

    A position is an identity, never permission to merge it into a primary.
    Statistic/count companions remain outside the measurement stream.
    """
    return [c for c in columns if c not in {"TIMESTAMP_START", "TIMESTAMP_END"}
            and not is_biomet_statistic_companion(c)]


def biomet_source_unit_for(col: str, md_flat: dict | None) -> str | None:
    """The declared source unit for a biomet column.

    Lookup order — most specific declaration wins:

    1. ``biomet.vid.<col>.source_units`` in the resolved metadata (the pair's
       biomet sections; a user override layer applies here like everywhere
       else, so a wrong logger unit is correctable without touching data);
    2. ``biomet.vid.<base>.source_units`` (base name, replicate suffix
       stripped);
    3. the ICOS L2 naming-convention default (``ICOS_L2_SOURCE_UNITS``) —
       which is what makes the ICOS case zero-config: the convention IS the
       metadata, synthesized rather than authored.
    """
    md_flat = md_flat or {}
    u = md_flat.get(f"biomet.vid.{col}.source_units")
    if u:
        return str(u)
    base = _strip_replicate_index(col.upper())
    u = md_flat.get(f"biomet.vid.{base}.source_units")
    if u:
        return str(u)
    return ICOS_L2_SOURCE_UNITS.get(base)


def biomet_conversion_plan(cfg: dict, columns: list[str],
                           md_flat: dict | None = None
                           ) -> tuple[dict[str, str], dict[str, str]]:
    """Which biomet columns are converted, from which unit to which.

    ``({column: source unit}, {column: stored unit})`` for every column that
    has a resolvable source unit (``biomet_source_unit_for``). A column whose
    variable type has a canonical SI unit is converted to it; an untyped
    column (a logger's own channel, ``DAQM_T``, ``DRM_V_BATTERY``) is stored
    as read and keeps the unit its source declares, the same in both maps,
    so the store and the output can say what it is in (fluxit-256). A column
    with no source unit is in neither. With ``units.enabled`` off nothing is
    converted and only the untyped columns are entered. The one decision
    behind ``_harmonize_units`` and ``onboard_biomet.biomet_stored_columns``.
    """
    from fluxit.units import DEFAULT_ENABLED as _D_UNITS
    convert = flag_on(cfg.get("units.enabled", _D_UNITS))
    profile_units = get_profile_units("SI")
    inp_units: dict[str, str] = {}
    canon: dict[str, str] = {}
    for col in columns:
        source_u = biomet_source_unit_for(col, md_flat)
        if not source_u:
            continue
        vtype = get_biomet_var_type(col)
        canon_u = profile_units.get(vtype)
        if not canon_u:
            inp_units[col] = canon[col] = source_u
        elif convert:
            inp_units[col] = source_u
            canon[col] = canon_u
    return inp_units, canon


def _harmonize_units(cfg: dict, d: pd.DataFrame, columns: list[str],
                     ini_path: str, md_flat: dict | None = None) -> dict[str, str]:
    """Convert biomet source units to fluxit canonical SI for each kept column.

    Source units come from the metadata pair's ``[biomet.vid.*]`` sections
    when declared, falling back to the ICOS L2 naming convention (see
    ``biomet_source_unit_for``). Returns a mapping of column -> canonical
    unit; columns without a resolvable source unit are left untouched and
    not entered, and an untyped column is left untouched in the unit it
    declares (``biomet_conversion_plan``).
    """
    inp_units, canon = biomet_conversion_plan(cfg, columns, md_flat)
    converted = {c: u for c, u in inp_units.items() if canon.get(c) != u}
    if converted:
        ureg = _build_unit_registry(cfg, ini_path)
        _convert_columns_inplace(d, ureg, converted, canon)
    return canon


def _angular_mean_deg(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted mean of angles in degrees via sin/cos averaging."""
    if len(values) == 0 or weights.sum() == 0:
        return float("nan")
    rad = np.deg2rad(values.astype(float))
    sin_mean = np.average(np.sin(rad), weights=weights)
    cos_mean = np.average(np.cos(rad), weights=weights)
    angle = np.rad2deg(np.arctan2(sin_mean, cos_mean))
    return float(angle if angle >= 0 else angle + 360.0)


def _aggregate(values: np.ndarray, weights: np.ndarray, rule: str) -> float:
    """Aggregate within one slot using ``rule`` ('mean' | 'sum' | 'angular_mean').

    ``weights`` carry the meaning appropriate to the rule:
    - mean / angular_mean: overlap durations in seconds.
    - sum: overlap-fraction-of-record (so the per-record contribution is
      ``value * fraction``, summed across records).
    """
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return float("nan")
    v = values[mask]
    w = weights[mask]
    if rule == "angular_mean":
        return _angular_mean_deg(v, w)
    if rule == "sum":
        return float(np.sum(v * w))
    return float(np.average(v, weights=w))


def _read_from_store(store) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    """Biomet as onboarded: native cadence, canonical SI, already harmonized.

    The store is preferred over the source CSV whenever it holds biomet,
    because onboarding is where format and units were resolved -- re-deriving
    them here would mean two code paths that have to agree forever.
    """
    from fluxit.store import BIOMET_TS_END, BIOMET_TS_START

    df = store.read_biomet()
    if df.empty:
        return df, [], {}
    reserved = {BIOMET_TS_START, BIOMET_TS_END, "source_file"}
    schema = store.manifest.biomet_column_schema
    bare_columns = ([c for c in schema if c in df.columns]
                    or [c for c in df.columns if c not in reserved])
    return df, bare_columns, dict(store.manifest.biomet_units)


def _aggregate_to_slots(df: pd.DataFrame, bare_columns: list[str],
                        ts_start_epoch, ts_end_epoch,
                        slot_seconds: int,
                        extremes: dict[int, dict] | None = None,
                        slots=None) -> dict[int, dict]:
    """Weight each record by its overlap with each slot and apply its rule.

    ``extremes``, when given, is filled per slot with each column's
    ``(minimum, maximum, count)`` over the finite records that overlap the
    slot, as stored (``(nan, nan, 0)`` with none): the reduction's summary
    keeps them (recipe 35); ``process`` does not ask for them.

    ``slots``, when given, are the only slot starts (UTC epoch seconds)
    aggregated; each comes out exactly as in the whole record's aggregation,
    and one the whole record would not hold is left out. A one-half-hour
    trace (``slot_trace``) asks for its own: a station's biomet often spans
    years, and aggregating all of it took 19 of a trace's 21 seconds.

    Kept separate from reading because the slot length is a *processing*
    setting: the same stored biomet aggregates differently under a 30-minute
    and a 60-minute slot, and neither answer belongs in the store.

    Each slot looks only at the records that can overlap it: with the records
    ordered by start, those that start before the slot ends and after its
    start less the longest record. Every record used to be compared with every
    slot, so this step grew with the square of the record -- a site-year of
    one-minute biomet is 17 520 slots against 525 600 records -- and ran at
    the start of every run.
    """
    ts_start_epoch = np.asarray(ts_start_epoch, dtype="int64")
    ts_end_epoch = np.asarray(ts_end_epoch, dtype="int64")
    rec_durations = ts_end_epoch - ts_start_epoch
    valid = rec_durations > 0
    if not valid.any():
        logger.warning("Biomet has no records with positive duration.")
        return {}

    first_slot = int((ts_start_epoch[valid].min() // slot_seconds) * slot_seconds)
    last_slot = int((ts_end_epoch[valid].max() // slot_seconds) * slot_seconds)
    longest = int(rec_durations[valid].max())

    # Stable, so records already in start order (the store's are) keep their
    # order, and each slot's weighted mean adds the same numbers in the same
    # order as before.
    order = np.argsort(ts_start_epoch, kind="stable")
    starts = ts_start_epoch[order]
    ends = ts_end_epoch[order]
    rec_dur_f = rec_durations[order].astype(float)
    rec_dur_safe = np.where(rec_dur_f > 0, rec_dur_f, np.nan)

    col_rules = {c: get_biomet_aggregation_rule(c) for c in bare_columns}
    col_values = {c: df[c].to_numpy(dtype=float)[order] for c in bare_columns}

    grid = range(first_slot, last_slot + slot_seconds, slot_seconds)
    if slots is not None:
        grid = sorted({int(s) for s in slots if int(s) in grid})
    by_slot: dict[int, dict] = {}
    for slot in grid:
        slot_end = slot + slot_seconds
        lo = int(np.searchsorted(starts, slot - longest, side="right"))
        hi = int(np.searchsorted(starts, slot_end, side="left"))
        if hi <= lo:
            continue
        overlap = (np.minimum(ends[lo:hi], slot_end)
                   - np.maximum(starts[lo:hi], slot)).astype(float)
        overlap = np.where(overlap > 0, overlap, 0.0)
        if overlap.sum() == 0:
            continue
        sum_weights = overlap / rec_dur_safe[lo:hi]
        slot_dict: dict[str, float] = {}
        for col in bare_columns:
            rule = col_rules[col]
            weights = sum_weights if rule == "sum" else overlap
            slot_dict[col] = _aggregate(col_values[col][lo:hi], weights, rule)
        by_slot[slot] = slot_dict
        if extremes is not None:
            extremes[slot] = _slot_extremes(col_values, bare_columns, lo, hi, overlap > 0)
    return by_slot


def _slot_extremes(col_values: dict[str, np.ndarray], bare_columns: list[str],
                   lo: int, hi: int, inside: np.ndarray) -> dict[str, tuple]:
    """Each column's (minimum, maximum, count) over the finite records
    ``lo:hi`` that overlap the slot (``inside``)."""
    out: dict[str, tuple] = {}
    for col in bare_columns:
        vals = col_values[col][lo:hi][inside]
        vals = vals[np.isfinite(vals)]
        out[col] = ((float(vals.min()), float(vals.max()), int(vals.size)) if vals.size
                    else (float("nan"), float("nan"), 0))
    return out


def load_biomet_bundle(cfg: dict, syscfg, md_flat: dict | None = None,
                       store=None, store_only: bool = False,
                       extremes: bool = False, slots=None) -> BiometBundle:
    """Biomet aggregated per flux slot, from the store when there is one.

    ``store`` is the onboarded source and is preferred whenever it holds
    biomet. Reading the source CSV directly remains the path for projects with
    no store at all -- ``run`` without ``io.store_dir`` streams raw to fluxes
    and never builds one.

    ``store_only`` is for a run that processes from the store: the store is
    then the only source, and biomet that is configured but was never
    onboarded is reported rather than read around it.

    ``extremes`` also keeps each slot's per-variable minimum, maximum and
    record count (``BiometBundle.extremes``), for the reduction's summary.

    ``slots`` limits ``by_slot`` to those slot starts (UTC epoch seconds),
    each aggregated as the whole record would aggregate it; the default is
    every slot the record overlaps.

    Auto-enable rules: if ``biomet.enabled`` is unset and a data file is
    configured and exists, biomet auto-enables. An explicit
    ``biomet.enabled = false`` is final.
    """
    enabled_raw = cfg.get("biomet.enabled")
    explicitly_set = enabled_raw is not None
    enabled = _cfg_bool(enabled_raw, default=False)
    use_for_td = _cfg_bool(cfg.get("biomet.use_for_td"), default=DEFAULT_USE_BIOMET_FOR_TD)

    ini_path = cfg.get("__ini_path__", "")
    data_file = _resolve_biomet_file(cfg, ini_path)

    from_store = store is not None and store.has_biomet()

    if store_only and not from_store:
        configured = any(cfg.get(k) for k in ("biomet.data_file", "biomet.data_path",
                                              "biomet.data_files", "biomet.data_dir"))
        if configured and not (explicitly_set and not enabled):
            logger.warning(
                "Biomet is configured but the store holds none, so this run "
                "has no biomet inputs. Run `fluxit onboard biomet` (or "
                "`fluxit run`, which onboards it) to bring it into the store.")
        return BiometBundle(False, {}, [], {}, use_for_td)

    if not enabled and not explicitly_set:
        enabled = from_store or bool(data_file and data_file.exists())

    if not enabled:
        return BiometBundle(False, {}, [], {}, use_for_td)

    if from_store:
        logger.info("Reading biomet from store: %s", store.biomet_data_dir)
        df, bare_columns, canonical_units = _read_from_store(store)
        if df.empty or not bare_columns:
            logger.warning("Store holds no usable biomet records; "
                           "EC will see no biomet inputs.")
            return BiometBundle(True, {}, [], {}, use_for_td)
        from fluxit.store import BIOMET_TS_END, BIOMET_TS_START
        ts_start_epoch = df[BIOMET_TS_START].to_numpy(dtype="int64")
        ts_end_epoch = df[BIOMET_TS_END].to_numpy(dtype="int64")
    else:
        if not data_file or not data_file.exists():
            raise FileNotFoundError(f"Biomet data file not found: {data_file}")
        fmt = str(cfg.get("biomet.format") or "icos_l2").strip().lower()
        if fmt in _STORE_ONLY_FORMATS:
            raise ValueError(
                f"[biomet] format = {fmt} is read into the store by `fluxit "
                "onboard biomet`; without a store a run reads only an ICOS L2 "
                "file. Set [io] store_dir.")

        logger.info("Reading biomet file: %s", data_file)
        df = pd.read_csv(data_file,
                         na_values=[-9999, -9999.0, "-9999", "-9999.0"])

        if "TIMESTAMP_START" not in df.columns or "TIMESTAMP_END" not in df.columns:
            raise ValueError(
                f"Biomet file missing TIMESTAMP_START / TIMESTAMP_END columns "
                f"(expected ICOS L2 Meteo format): {data_file}"
            )

        utc_offset = _resolve_utc_offset(md_flat or {}, cfg)
        utc_offset_seconds = int(utc_offset.total_seconds())
        ts_start_epoch, ts_end_epoch = _parse_icos_timestamps(df, utc_offset_seconds)

        bare_columns = _select_stored_columns(list(df.columns))
        if not bare_columns:
            logger.warning("Biomet file has no measurement columns; "
                           "EC will see no biomet inputs.")
            return BiometBundle(True, {}, [], {}, use_for_td)

        canonical_units = _harmonize_units(cfg, df, bare_columns, ini_path,
                                           md_flat=md_flat)

    slot_extremes: dict[int, dict] | None = {} if extremes else None
    by_slot = _aggregate_to_slots(df, bare_columns, ts_start_epoch,
                                  ts_end_epoch, int(syscfg.slot_seconds),
                                  extremes=slot_extremes, slots=slots)
    if not by_slot:
        return BiometBundle(True, {}, bare_columns, canonical_units, use_for_td)

    if "P" in [c.upper() for c in bare_columns]:
        # Heads-up: ``P`` is precipitation in ICOS L2, not pressure.
        logger.info("Biomet variable 'P' detected and treated as precipitation "
                    "(ICOS L2 convention).")

    return BiometBundle(True, by_slot, bare_columns, canonical_units, use_for_td,
                        extremes=slot_extremes or {})
