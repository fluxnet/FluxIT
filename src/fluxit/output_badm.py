"""EP-aligned BADM (Biological/Ancillary/Disturbance/Metadata) per-row columns.

EP echoes site, instrument, and instrument-pair metadata into every
output row of its FLUXNET CSV (write_out_fluxnet_fcc.f90:443-485).
This module derives the same columns from FluxIT's metadata + the
``instruments.ini`` database, and is called per-slot so dynamic
metadata (changes file) automatically reaches the row.

Two FluxIT-side design choices preserved here:

  1. **Gas-agnostic enumeration**: EP uses a fixed quartet
     (CO2/H2O/CH4/GS4); FluxIT enumerates whatever gases are configured.
     A site with H2O + CH4 only emits ``BADM_INST_MODEL_GA_H2O`` and
     ``BADM_INST_MODEL_GA_CH4`` — not the EP placeholder ``_GA_NONE``.

  2. **Open-path tube fields**: emit ``None`` (writer fills the
     configured ``output.err_label`` — usually ``-9999`` for FLUXNET)
     rather than zero. Zero is ambiguous (could be a valid tube
     length); err_label unambiguously means "not applicable".
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, Iterable

from fluxit.instruments import resolve_ga_specs, resolve_sa_specs
from fluxit.species import load_species_registry, parse_species_form

logger = logging.getLogger("fluxit")

def _species_registry():
    """Read the registry rather than snapshot it: a module-level copy made a
    newly declared gas invisible to this module for the life of the process."""
    return load_species_registry()


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f:
        return None
    return f


def _true_north_separation(md: dict[str, Any], north: float, east: float,
                           ) -> tuple[float, float]:
    """A pair separation against magnetic north, turned to true north.

    The BADM dictionary (``ICOSBADM_EC_20220805``) defines the separation as
    ``ECSYS_SEP_NORTHWARD`` "N-S separation between the SA and GA in the ECSYS
    (SA reference, negative values: SA is North of GA)" and
    ``ECSYS_SEP_EASTWARD`` "E-W separation ...". It names no north reference
    for them: where it means magnetic north it says so
    (``EC_SA_OFFSET_N``: "Orientation of the instrument from magnetic
    north"), and the north reference it does offer, ``EC_NORTHREF``, covers
    only "EC system position and SA orientation". North-south is therefore
    the geographic direction, true north.

    ``md`` has every instrument block against magnetic north
    (:func:`fluxit.metadata.resolve_angle_frames`), so the pair is turned
    back by ``[Site] magnetic_offset`` D (east positive): a magnetic
    bearing is the true one less D, so the true components are
    ``N cos D - E sin D`` and ``E cos D + N sin D``. With D 0 or undeclared
    the two norths coincide and nothing is turned.
    """
    site = md.get("Site") if isinstance(md, dict) else None
    decl = _safe_float(site.get("magnetic_offset")) if isinstance(site, dict) else None
    if not decl:
        return north, east
    rad = math.radians(decl)
    cos_d, sin_d = math.cos(rad), math.sin(rad)
    return north * cos_d - east * sin_d, east * cos_d + north * sin_d


def _instrument_handles(md: Dict[str, Any]) -> Dict[str, str]:
    """Map handle (e.g. ``A``, ``B``) → instrument type (anemometer / gas_analyzer / integrated)."""
    out: Dict[str, str] = {}
    for sec, block in (md or {}).items():
        if not isinstance(sec, str) or not sec.startswith("instrument."):
            continue
        if not isinstance(block, dict):
            continue
        handle = sec.split(".", 1)[1]
        itype = str(block.get("type") or "").strip().lower()
        if itype:
            out[handle] = itype
    return out


def _sa_handle(md: Dict[str, Any]) -> str | None:
    """Pick the primary sonic anemometer handle.

    Prefers ``anemometer`` over ``integrated`` (an integrated instrument
    contains a sonic but is not the canonical SA). Returns the smallest
    handle alphabetically when multiple match — matches FluxIT's
    ``_build_sa_index`` ordering.
    """
    handles = _instrument_handles(md)
    sa = sorted(h for h, t in handles.items() if t == "anemometer")
    if sa:
        return sa[0]
    integ = sorted(h for h, t in handles.items() if t == "integrated")
    if integ:
        return integ[0]
    return None


def _gases_from_columns(out: Dict[str, Any]) -> list[str]:
    """Discover species names from the columns already in ``out``.

    Returns short-name species (CO2, H2O, CH4, ...) for which there is
    at least one recognised gas-mean column. Recognition is anchored on
    the species registry — generic short tokens like "PA" or "TKE" do
    NOT count even though they are 2-3 uppercase letters.
    """
    species_set: set[str] = set()
    for k in out:
        if not isinstance(k, str):
            continue
        # Strip output suffixes that mean "derived from this species".
        base = k
        for sfx in ("_DRY", "_MD", "_RANDUNC_HF", "_NR", "_SSITC_TEST",
                    "_TLAG_USED", "_TLAG_ACTUAL", "_TLAG_NOMINAL",
                    "_TLAG_NOMINAL", "_TLAG_MIN", "_TLAG_MAX",
                    "_NUM_SPIKES", "_SPIKE_NREX", "_DIAG_NREX",
                    "_ABSLIM_NREX"):
            if base.endswith(sfx):
                base = base[: -len(sfx)]
                break
        if base in _species_registry():
            species_set.add(base)
    return sorted(species_set)


def _gas_handle_for_species(md: Dict[str, Any], species: str) -> str | None:
    """Find the handle of the gas analyser that owns ``species``.

    Walks the ``vid.<LABEL>@<HANDLE>`` blocks in metadata; the first
    label whose base parses to ``species`` wins.
    """
    for sec in (md or {}):
        if not isinstance(sec, str) or not sec.startswith("vid."):
            continue
        body = sec[len("vid."):]
        if "@" not in body:
            continue
        base, handle = body.split("@", 1)
        sp, form = parse_species_form(base)
        if sp == species and form in {"MR", "MF", "MD"}:
            return handle
    return None


def _site_block(md: Dict[str, Any]) -> Dict[str, Any]:
    site = md.get("Site") if isinstance(md, dict) else None
    return site if isinstance(site, dict) else {}


def _emit_or_none(value: Any) -> Any:
    """Pass numeric-or-string through; coerce empty/None to None (→ err_label)."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return value


def derive_badm(md: Dict[str, Any], cfg: Any, *,
                slot_seconds: int,
                sampling_hz: float | None,
                gas_species: Iterable[str] | None = None,
                out_for_species_discovery: Dict[str, Any] | None = None,
                ) -> Dict[str, Any]:
    """Derive every per-row BADM-class column from FluxIT metadata + cfg.

    Returns a flat dict ready to merge into the row. ``None`` values in
    the output instruct the writer to emit the configured ``err_label``.
    Skips columns whose source data is absent (gas-agnostic enumeration).
    """
    derived: Dict[str, Any] = {}
    site = _site_block(md)

    # ── Site location ──
    derived["BADM_LOCATION_LAT"]  = _emit_or_none(_safe_float(site.get("latitude")))
    derived["BADM_LOCATION_LONG"] = _emit_or_none(_safe_float(site.get("longitude")))
    derived["BADM_LOCATION_ELEV"] = _emit_or_none(_safe_float(site.get("elevation")))

    # ── Canopy / displacement / roughness ──
    derived["BADM_HEIGHTC"] = _emit_or_none(_safe_float(site.get("canopy_height")))
    d_disp = md.get("d") if isinstance(md, dict) else None
    if d_disp is None:
        d_disp = site.get("displacement_height")
    derived["DISPLACEMENT_HEIGHT"] = _emit_or_none(_safe_float(d_disp))
    derived["ROUGHNESS_LENGTH"]    = _emit_or_none(_safe_float(site.get("roughness_length")))

    # ── File / acquisition timing ──
    if slot_seconds and slot_seconds > 0:
        derived["FILE_TIME_DURATION"]      = float(slot_seconds) / 60.0  # minutes
        derived["BADM_INST_AVERAGING_INT"] = float(slot_seconds) / 60.0  # minutes
    if sampling_hz and sampling_hz > 0:
        # EP's column is misnamed: ``BADM_INST_SAMPLING_INT`` actually
        # carries ``ac_freq`` (Hz), not the inter-sample interval.
        derived["BADM_INST_SAMPLING_INT"]  = float(sampling_hz)

    # ── Logger SW version (optional metadata key) ──
    swver = site.get("logger_swver")
    if swver:
        parts = str(swver).strip().split(".")
        try:
            major = int(parts[0]) if len(parts) > 0 else None
            minor = int(parts[1]) if len(parts) > 1 else None
            rev   = int(parts[2]) if len(parts) > 2 else None
            if major is not None: derived["LOGGER_SWVER_MAJOR"]    = major
            if minor is not None: derived["LOGGER_SWVER_MINOR"]    = minor
            if rev is not None:   derived["LOGGER_SWVER_REVISION"] = rev
        except (ValueError, TypeError):
            logger.debug("Could not parse Site.logger_swver=%r", swver)

    # ── Sonic anemometer ──
    sa_handle = _sa_handle(md)
    sa_specs: Dict[str, Any] = {}
    # A sonic whose lookup failed has offsets nobody knows: the pair
    # separations below are then not written, rather than measured from an
    # assumed 0 (fluxit-285).
    sa_unknown = False
    if sa_handle:
        try:
            sa_specs = resolve_sa_specs(md, sa_handle)
        except Exception as e:
            sa_unknown = True
            logger.warning("BADM SA spec lookup failed for %s: %s", sa_handle, e)
        derived["BADM_INST_HEIGHT_SA"]      = _emit_or_none(_safe_float(sa_specs.get("height")))
        derived["BADM_INST_MODEL_SA"]       = _emit_or_none(sa_specs.get("instrument") or sa_specs.get("model"))
        derived["MANUFACTURER_SA"]          = _emit_or_none(sa_specs.get("manufacturer"))
        derived["BADM_INST_SA_WIND_FORMAT"] = _emit_or_none(sa_specs.get("wformat"))
        derived["BADM_INST_SA_GILL_ALIGN"]  = _emit_or_none(sa_specs.get("wref"))
        derived["BADM_SA_OFFSET_NORTH"]     = _emit_or_none(_safe_float(sa_specs.get("north_offset")))
        # instruments.ini stores path lengths in mm, response time in ms.
        # EP outputs path lengths in cm and response time in s.
        sa_hpath_mm = _safe_float(sa_specs.get("hpath_length"))
        sa_vpath_mm = _safe_float(sa_specs.get("path_length"))
        sa_resp_ms  = _safe_float(sa_specs.get("response_time"))
        derived["HPATH_SA"]         = _emit_or_none(sa_hpath_mm / 10.0 if sa_hpath_mm is not None else None)
        derived["VPATH_SA"]         = _emit_or_none(sa_vpath_mm / 10.0 if sa_vpath_mm is not None else None)
        derived["RESPONSE_TIME_SA"] = _emit_or_none(sa_resp_ms / 1000.0 if sa_resp_ms is not None else None)

    # ── Per-gas-analyzer block (gas-agnostic — no fixed quartet) ──
    # Discovery preference: explicit gas_species arg > columns in ``out`` >
    # metadata vid blocks. Last falls back so tests + non-output callers
    # still get the per-gas block.
    if gas_species is not None:
        gases = list(gas_species)
    elif out_for_species_discovery:
        gases = _gases_from_columns(out_for_species_discovery)
        if not gases:
            gases = _gases_from_metadata(md)
    else:
        gases = _gases_from_metadata(md)
    # The analyser's offsets are declared FROM THE SONIC (CONFIG.md "GA
    # deployment", DESIGN.md's metadata table, EddyPro's own convention), and
    # the spectral corrections read them as the separation without any sonic
    # term. A sonic that declares no offset is therefore the reference, 0,
    # not an unknown: from 2026-09-12 to 2026-09-13 an undeclared sonic offset
    # suppressed these columns on every ep2fluxit-converted site. The gas
    # side below still emits nothing when the analyser's offset is undeclared.
    sa_offset_e = _safe_float(sa_specs.get("offset_east"))
    sa_offset_n = _safe_float(sa_specs.get("offset_north"))
    sa_offset_v = _safe_float(sa_specs.get("offset_vertical"))
    if sa_offset_e is None:
        sa_offset_e = 0.0
    if sa_offset_n is None:
        sa_offset_n = 0.0
    if sa_offset_v is None:
        sa_offset_v = 0.0

    for sp in gases:
        ga_handle = _gas_handle_for_species(md, sp)
        if not ga_handle:
            continue
        try:
            ga_specs = resolve_ga_specs(md, ga_handle)
        except Exception as e:
            logger.warning("BADM GA spec lookup failed for %s/%s: %s", sp, ga_handle, e)
            continue
        path_type = str(ga_specs.get("path_type") or "").strip().lower()
        is_closed = path_type == "closed"

        derived[f"BADM_INST_MODEL_GA_{sp}"]    = _emit_or_none(ga_specs.get("instrument") or ga_specs.get("model"))
        derived[f"MANUFACTURER_GA_{sp}"]       = _emit_or_none(ga_specs.get("manufacturer"))
        # mm -> cm, ms -> s (same convention as the SA block above).
        # For closed-path GAs HPATH represents the cell diameter (EP
        # convention) — instruments.ini stores it as ``path_width``.
        ga_hpath_mm = _safe_float(ga_specs.get("hpath_length"))
        if ga_hpath_mm is None:
            ga_hpath_mm = _safe_float(ga_specs.get("path_width"))
        ga_vpath_mm = _safe_float(ga_specs.get("path_length"))
        ga_resp_ms  = _safe_float(ga_specs.get("response_time"))
        derived[f"HPATH_GA_{sp}"]         = _emit_or_none(ga_hpath_mm / 10.0 if ga_hpath_mm is not None else None)
        derived[f"VPATH_GA_{sp}"]         = _emit_or_none(ga_vpath_mm / 10.0 if ga_vpath_mm is not None else None)
        derived[f"RESPONSE_TIME_GA_{sp}"] = _emit_or_none(ga_resp_ms / 1000.0 if ga_resp_ms is not None else None)

        # Closed-path tube fields. For open-path leave as None so the
        # writer emits err_label (per session decision: zero would be
        # ambiguous with a valid 0-cm tube).
        derived[f"BADM_INST_GA_CP_TUBE_LENGTH_GA_{sp}"]   = (
            _emit_or_none(_safe_float(ga_specs.get("tube_length"))) if is_closed else None)
        derived[f"BADM_INST_GA_CP_TUBE_IN_DIAM_GA_{sp}"] = (
            _emit_or_none(_safe_float(ga_specs.get("tube_inner_diam"))) if is_closed else None)
        derived[f"BADM_INST_GA_CP_TUBE_FLOW_RATE_GA_{sp}"] = (
            _emit_or_none(_safe_float(ga_specs.get("flow_rate"))) if is_closed else None)

        # Per-pair separation: GA offset minus SA offset, in cm (the metadata
        # unit; EddyPro writes the same FLUXNET columns from metres with a
        # gain of 1d2). The horizontal pair is written against TRUE north
        # (:func:`_true_north_separation`).
        ga_e = _safe_float(ga_specs.get("offset_east"))
        ga_n = _safe_float(ga_specs.get("offset_north"))
        ga_v = _safe_float(ga_specs.get("offset_vertical"))
        # Turning needs both components; one declared alone has the other at
        # its key's absent value, 0, as resolve_angle_frames reads it.
        if sa_unknown:
            continue
        if ga_n is not None or ga_e is not None:
            sep_n, sep_e = _true_north_separation(
                md, (ga_n or 0.0) - sa_offset_n, (ga_e or 0.0) - sa_offset_e)
            derived[f"BADM_INSTPAIR_EASTWARD_SEP_GA_{sp}"]  = sep_e
            derived[f"BADM_INSTPAIR_NORTHWARD_SEP_GA_{sp}"] = sep_n
        if ga_v is not None:
            derived[f"BADM_INSTPAIR_HEIGHT_SEP_GA_{sp}"]   = ga_v - sa_offset_v

    return derived


def expected_badm_columns(md: Dict[str, Any], gas_species: Iterable[str] | None = None,
                          ) -> list[str]:
    """Schema helper: enumerate the BADM column names FluxIT would produce.

    Used by the writer to extend ``slot_res_keys``; a column no slot of the
    run populates is dropped when the writer closes.
    Gas-agnostic: only returns ``_GA_<species>`` columns for species
    present in metadata (or the supplied list).
    """
    cols = [
        "BADM_LOCATION_LAT", "BADM_LOCATION_LONG", "BADM_LOCATION_ELEV",
        "BADM_HEIGHTC", "DISPLACEMENT_HEIGHT", "ROUGHNESS_LENGTH",
        "FILE_TIME_DURATION", "BADM_INST_AVERAGING_INT", "BADM_INST_SAMPLING_INT",
        "LOGGER_SWVER_MAJOR", "LOGGER_SWVER_MINOR", "LOGGER_SWVER_REVISION",
        "BADM_INST_HEIGHT_SA", "BADM_INST_MODEL_SA", "MANUFACTURER_SA",
        "BADM_INST_SA_WIND_FORMAT", "BADM_INST_SA_GILL_ALIGN",
        "BADM_SA_OFFSET_NORTH",
        "HPATH_SA", "VPATH_SA", "RESPONSE_TIME_SA",
    ]
    species = list(gas_species) if gas_species else _gases_from_metadata(md)
    for sp in species:
        cols.extend([
            f"BADM_INST_MODEL_GA_{sp}", f"MANUFACTURER_GA_{sp}",
            f"HPATH_GA_{sp}", f"VPATH_GA_{sp}", f"RESPONSE_TIME_GA_{sp}",
            f"BADM_INST_GA_CP_TUBE_LENGTH_GA_{sp}",
            f"BADM_INST_GA_CP_TUBE_IN_DIAM_GA_{sp}",
            f"BADM_INST_GA_CP_TUBE_FLOW_RATE_GA_{sp}",
            f"BADM_INSTPAIR_EASTWARD_SEP_GA_{sp}",
            f"BADM_INSTPAIR_NORTHWARD_SEP_GA_{sp}",
            f"BADM_INSTPAIR_HEIGHT_SEP_GA_{sp}",
        ])
    return cols


def _gases_from_metadata(md: Dict[str, Any]) -> list[str]:
    """Discover species from ``vid.<LABEL>@<HANDLE>`` blocks in metadata."""
    species_set: set[str] = set()
    for sec in (md or {}):
        if not isinstance(sec, str) or not sec.startswith("vid."):
            continue
        body = sec[len("vid."):]
        if "@" not in body:
            continue
        base = body.split("@", 1)[0]
        sp, form = parse_species_form(base)
        if sp and form in {"MR", "MF", "MD"}:
            species_set.add(sp)
    return sorted(species_set)
