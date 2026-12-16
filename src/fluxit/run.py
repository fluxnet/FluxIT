#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FluxIT parallel, slot-based run
with optional per-step Feather dumps, R integration,
metadata profiles/instruments/VIDs + sparse change-log, and Pint at the edges.

CLI: only --project-settings /path/to/project.ini
All other settings live in the INI.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import os
import pathlib
import shutil
import sys
import time
import traceback
from collections.abc import Collection
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from typing import Dict, List, Optional, Any, TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from fluxit.steps.flux.spectral_assessment import SpectralAssessmentConfig

from fluxit.constants import MW, RHO_WATER
from fluxit.units_profiles import get_profile_units
from fluxit.variables_taxonomy import get_var_type
from fluxit.biomet import BiometBundle, load_biomet_bundle
from fluxit.config import (
    DEFAULT_METADATA_VALIDATION,
    STEP_OFF,
    Cfg,
    SysCfg,
    _configure_log_level,
    _parse_log_level,
    _resolve_path_cfg,
    build_syscfg_from_cfg,
    dataclasses_replace,
    flag_on,
    load_global_metadata,
    load_project_settings,
    normalize_cfg,
    raw_data_entries,
    warn_unread_keys,
)
from fluxit.steps.raw.despike_raw_data import (
    despike_raw_data_driver,
    despike_method_2,
    despike_mauder13,
    despike_vickers97,
    despike_vitale21,
    despiking_method_2,
    despiking_vitale21,
)
from fluxit.io import (
    describe_sources,
    fast_file_hash,
    find_source_files,
    load_raw_file_with_profile,
    read_fluxnet_csv_fast,
    sources_of,
)
from fluxit.metadata import (
    build_md_index,
    load_metadata_base_ini,
    load_metadata_changes,
    load_metadata_types,
    parse_profile,
)
from fluxit.store import (
    DEFAULT_SLOT_SECONDS,
    Store,
    assessment_name_of,
    assessment_named_by,
    run_settings_copy_path,
    slot_seconds_of,
)
from fluxit.output import dump_intermediate
from fluxit.plugin_runner import run_python_plugins, run_python_plugins_simple
from fluxit import atomic, leave_out
from fluxit import r as run_r
from fluxit.r import run_r_plugins
from fluxit.aliases import build_alias_map, build_alias_reverse, physical_to_alias
from fluxit.columns import column_base, column_role_id, resolve_column, split_vid, vid_to_physical_name
from fluxit.species import parse_species_form
from fluxit.steps.raw.correct_anemometer_tilt import (
    DEFAULT_PLANAR_FIT_FALLBACK,
    correct_anemometer_tilt_driver,
    rotate_double_rotation,
)
from fluxit.steps.raw.run_qc_tests import run_qc_tests_driver
from fluxit.steps.raw.adjust_anemometer_coordinates import adjust_anemometer_coordinates_driver
from fluxit.steps.raw.filter_wind_direction import (
    _parse_wind_direction_ranges,
    filter_wind_direction_driver,
)
from fluxit.steps.raw.filter_diagnostic_flags import filter_diagnostic_flags_driver
from fluxit.steps.raw.interpolate_gaps import interpolate_gaps_driver
from fluxit.steps.raw.filter_physical_thresholds import filter_physical_thresholds_driver
from fluxit.steps.raw.compensate_timelag import (
    compensate_timelag_driver,
    name_default_timelag,
    record_timelag_not_run,
    timelag_method,
)
from fluxit.steps.raw.convert_gas_mf_to_mr import convert_gas_mf_to_mr_driver
from fluxit.steps.raw.correct_concentration_drift import (
    correct_concentration_drift_driver,
)
from fluxit.steps.raw.meas_statistics import meas_statistics_driver
from fluxit.steps.raw.detrend_raw_data import detrend_raw_data_driver
from fluxit.steps.stats.statistics import statistics_driver
from fluxit.steps.flux.fluxes import fluxes_driver
from fluxit.steps.flux.micrometeorology import micrometeorology_driver
from fluxit.steps.flux.random_uncertainty import random_uncertainty_driver
from fluxit.steps.flux.spectral_corrections import correct_spectral_attenuations_driver
from fluxit.steps.flux.thermodynamics import thermodynamics_driver
# The raw pipeline as data: _run_raw_pipeline walks it, and the reduction
# walks the same sequence under its recipe (fluxit.recipe).
from fluxit.steps.raw import pipeline as raw_pipeline
# The steps' own defaults (fluxit-209).
from fluxit.steps.raw.filter_physical_thresholds import DEFAULT_METHOD as _D_ABSLIM
from fluxit.steps.raw.despike_raw_data import DEFAULT_METHOD as _D_DESPIKE
from fluxit.steps.raw.filter_diagnostic_flags import DEFAULT_METHOD as _D_DIAG
from fluxit.steps.raw.correct_concentration_drift import DEFAULT_METHOD as _D_DRIFT
from fluxit.steps.raw.run_qc_tests import DEFAULT_METHOD as _D_QC
from fluxit.steps.raw.filter_wind_direction import DEFAULT_METHOD as _D_WD_FILTER
from fluxit.steps.flux.random_uncertainty import DEFAULT_METHOD as _D_RANDUNC
from fluxit.steps.raw.correct_anemometer_tilt import NO_RECORD_DEFAULT_METHOD as _D_TILT
from fluxit.steps.flux.fluxes import DEFAULT_DENSITY_CORRECTION as _D_WPL
from fluxit.units import DEFAULT_OUTPUT_PROFILE as _D_PROFILE
from fluxit.recipe import build_reduction_cfg
from fluxit.refusal import AssessmentRefusal, SettingRefusal, StoreMissing, StoreRefusal
from fluxit.aggregates import Aggregates, SonicResults
from fluxit.timeline import (
    Slot,
    SlotSource,
    build_timeline,
    extract_timestamp_from_filename,
    floor_to_slot,
    label_local_from_epoch,
    local_standard_to_utc_epoch,
    _resolve_utc_offset,
    _resolve_input_timestamp_type,
    filename_ts_to_local_standard,
)
from fluxit.units import (
    _build_unit_registry,
    _convert_reuse_entry_to_canonical,
    _infer_canonical_units_from_metrics,
    _parse_metric_key,
    convert_for_output_copy,
    harmonize_units_on_ingest_from_metadata,
)
from fluxit.writer import (
    NO_FLUX_REASON_COLUMN,
    Checkpoint,
    OrderedWriter,
    ResultRow,
    load_checkpoint,
    save_checkpoint,
)
from fluxit.output_fluxnet import apply_fluxnet_aliases, _RENAME_MAP as _FLUXNET_RENAME_MAP
from fluxit.metadata import resolve_sampling_frequency as _resolve_sampling_frequency
from fluxit.slot_metadata import (
    SlotMetadata,
    metadata_view,
    record_views,
    slot_metadata_at,
)


def _resolve_storage_height(md_flat: dict) -> float | None:
    """Pick the EC measurement height used for single-point storage flux.

    EP source ``storage.f90:166`` uses ``E2Col(u)%Instr%height`` — the
    *anemometer's* height. We mirror that: largest ``instrument.*.height``
    among anemometers/integrated instruments, falling back to
    ``Site.measurement_height``.
    """
    anemometer_heights: list[float] = []
    for k, v in (md_flat or {}).items():
        if not k.endswith(".height"):
            continue
        if not (k.startswith("instrument.")):
            continue
        # Filter to anemometers / integrated. ``md_flat`` doesn't carry the
        # type next to ``height``; check the matching ``.type`` key.
        sec = k.rsplit(".", 1)[0]
        itype = str((md_flat.get(f"{sec}.type") or "")).strip().lower()
        if itype not in {"anemometer", "integrated"}:
            continue
        try:
            anemometer_heights.append(float(v))
        except (ValueError, TypeError):
            continue
    if anemometer_heights:
        return max(anemometer_heights)
    fallback = md_flat.get("Site.measurement_height")
    try:
        return float(fallback) if fallback is not None else None
    except (ValueError, TypeError):
        return None


def _safe_sampling_freq(md_flat: dict) -> float | None:
    """Best-effort sampling-frequency lookup from flat metadata."""
    try:
        # md_flat is the flattened sec.key dict; resolve_sampling_frequency
        # expects a structured dict, so reconstruct just the Site block.
        site = {k.split(".", 1)[1]: v for k, v in md_flat.items()
                if k.startswith("Site.")}
        fs = _resolve_sampling_frequency({"Site": site})
        return float(fs) if fs and fs > 0 else None
    except Exception:
        return None


#: A step's method words that switch it off (``config.STEP_OFF``).
_STEP_OFF = STEP_OFF

#: The wind-direction sector filter's switch, as its driver reads it.
_WD_FILTER_KEY = "raw.filter_wind_direction.method"


def _step_method(cfg, key: str, default: str) -> str:
    """The method a step runs, read as its driver reads it: ``default`` is
    the driver's own when the key is not set."""
    raw = cfg.get(key) if cfg is not None else None
    return str(raw if raw is not None and str(raw).strip() != "" else default).strip().lower()


def _step_on(cfg, key: str, default: str) -> bool:
    return _step_method(cfg, key, default) not in _STEP_OFF


def _fluxnet_align_schema(keys: list[str], cfg=None, gases=None,
                          diag_filtered: bool = True) -> list[str]:
    """Apply EP-FLUXNET renames + prepend/append derived columns to the schema.

    Mirrors the per-slot post-processing done by ``apply_fluxnet_aliases``
    so the writer header matches the row content.

    The derived columns follow the rule of fluxit-089: a column is in the
    output when there is something to compute it from and the step that
    makes it is on. ``gases`` (the species the run measures; ``None``: every
    species of the registry) decides the per-gas families and the storage
    terms, and LE / ET go with H2O; the QC flags need the QC tests on, the
    random uncertainty its method, the custom-filter counts a filtered
    diagnostic (``diag_filtered``), the detrending time constant a time
    constant.
    """
    # 1. 1:1 renames (skip a target that's already present).
    seen: set[str] = set()
    renamed: list[str] = []
    for k in keys:
        new_k = _FLUXNET_RENAME_MAP.get(k, k)
        if new_k in seen:
            continue
        seen.add(new_k)
        renamed.append(new_k)

    # 2. Prepend the EP-style timestamp columns.
    leading = ["TIMESTAMP_START", "TIMESTAMP_END", "DOY_START", "DOY_END"]
    new_keys: list[str] = []
    new_seen: set[str] = set()
    for k in leading:
        if k not in new_seen:
            new_keys.append(k)
            new_seen.add(k)
    for k in renamed:
        if k in new_seen:
            continue
        new_seen.add(k)
        new_keys.append(k)

    # 3. Append the derived columns. The per-gas families are built from the
    # registry for the gases of the run, in the registry's order (adding a
    # gas is an edit to species.ini, not to code -- CLAUDE.md); a family of
    # a gas the site does not measure has nothing to be computed from.
    from fluxit.output_fluxnet import flux_name_for
    from fluxit.species import species_names
    from fluxit.storage import storage_keys
    wanted = None if gases is None else {str(g).upper() for g in gases}
    run_species = [sp for sp in species_names() if wanted is None or sp.upper() in wanted]
    water = any(sp.upper() == "H2O" for sp in run_species)
    gas_fx = [flux_name_for(sp) for sp in run_species]
    # LE and ET are the water flux in energy and depth units.
    energy = ["H", "LE", "ET"] if water else ["H"]
    qc_on = _step_on(cfg, "raw.run_qc_tests", _D_QC)
    randunc_on = _step_on(cfg, "flux_computation.random_uncertainty", _D_RANDUNC)
    has_time_constant = cfg is not None and cfg.get("raw.detrend_raw_data.time_constant") is not None

    trailing = ["EXPECT_NR", "FILE_NR", "SONIC_NR", "T_SONIC_NR"]
    trailing += [f"{sp}_NR" for sp in run_species]
    # Per-flux NR (EP-aligned). EP does not emit FH2O_NR — it folds the H2O
    # record count into LE_NR (LE = FH2O · MW_H2O · λ).
    trailing += ["TAU_NR", "H_NR"] + (["LE_NR"] if water else [])
    trailing += [f"{fx}_NR" for fx in gas_fx if fx != "FH2O"]
    # The sector filter's count, with the filter on (off by default since
    # fluxit-209, when it was declared and never filled).
    if _step_on(cfg, _WD_FILTER_KEY, _D_WD_FILTER):
        trailing += ["WD_FILTER_NR"]
    if diag_filtered:
        trailing += ["CUSTOM_FILTER_NR", "CUSTOM_FILTER_NREX"]
    trailing += ["NIGHT", "SW_IN_POT", "TKE", "TSTAR", "BOWEN", "TDEW", "VPD_USED"]
    # SSITC flags per flux (Mauder-Foken 2004; from Foken% + ITC%): written
    # with the QC tests off too, so not gated on them.
    trailing += [f"{fx}_SSITC_TEST" for fx in ["TAU", *energy, *gas_fx]]
    # Storage fluxes (post-flux: SH/SLE/SET in W/m² and mm/hour; SC, SH2O
    # and every other species' in flux units, scaled by the unit pipeline).
    # Computed in the writer from the previous slot's mean: each term's
    # single-point estimate, the term, and its source.
    trailing += storage_keys(run_species)
    if randunc_on:
        # Finkelstein & Sims 2001 random uncertainty per flux.
        trailing += [f"{fx}_RANDUNC_HF" for fx in ["TAU", *energy, *gas_fx]]
    # Per-row processing-config echoes (EP-aligned integer codes).
    # TIMELAG_DETECTION_METHOD already populated by the timelag driver.
    trailing += ["WBOOST_APPLIED", "AOA_METHOD", "AXES_ROTATION_METHOD", "DETRENDING_METHOD"]
    if has_time_constant:
        trailing.append("DENTRENDING_TIME_CONSTANT")
    trailing += ["WPL_APPLIED", "BURBA_METHOD", "SPECTRAL_CORRECTION_METHOD"]
    # Tier 4.1 — pre-spectral-correction flux variants. Without a spectral
    # correction they equal the flux (output_fluxnet.derive_uncorr_fluxes).
    trailing += ["TAU_UNCORR", "USTAR_UNCORR", "MO_LENGTH_UNCORR", "ZL_UNCORR"]
    trailing += [f"{fx}_UNCORR" for fx in [*energy, *gas_fx]]
    # Tier 4.2 — STAGE1 / STAGE2 / SS / SS_TEST / NSR / CORRDIFF.
    staged = ["TAU", *energy, *gas_fx]
    trailing += [f"{fx}_STAGE1" for fx in staged]
    trailing += [f"{fx}_STAGE2" for fx in staged]
    if qc_on:
        # Foken stationarity and Mahrt's ratio, from the QC tests.
        trailing += [f"{fx}_SS" for fx in ["TAU", "H", *gas_fx]]
        trailing += [f"{fx}_SS_TEST" for fx in ["TAU", "H", *gas_fx]]
        trailing += [f"{fx}_NSR" for fx in ["TAU", "H", *gas_fx]]
    trailing += [f"{fx}_CORRDIFF" for fx in staged]

    # A roll angle exists only where a method computes one: the planar fit
    # rotates about the sonic x axis, double rotation does not. Registering
    # it unconditionally left every double-rotation run with the column
    # present and empty in every row.
    _tilt = str((cfg.get("raw.correct_anemometer_tilt") if cfg else "") or "").lower()
    if _tilt in {"planar_fit", "planar-fit", "planarfit"}:
        trailing.append("ROT_ROLL")
    for k in trailing:
        if k not in new_seen:
            new_keys.append(k)
            new_seen.add(k)

    return new_keys

subprocess = run_r.subprocess
_run_single_r_step = run_r._run_single_r_step


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fluxit")


def _instrument_index(md: dict) -> dict[str, dict]:
    """Build ``{handle: info}`` from metadata.

    Handles both ``base_meta`` format (nested ``md["instruments"]`` sub-dict)
    and per-slot ``md`` format (``"instrument.*"`` keys at top level).
    """
    source = md or {}
    # base_meta keeps instruments under a nested "instruments" key
    if "instruments" in source and isinstance(source["instruments"], dict):
        source = source["instruments"]
    out: dict[str, dict] = {}
    for key, val in source.items():
        if not isinstance(key, str) or not key.startswith("instrument."):
            continue
        if not isinstance(val, dict):
            continue
        parts = key.split(".")
        if len(parts) != 2:
            continue
        inst_handle = parts[1]
        inst_type = str(val.get("type", "")).strip().lower()
        out[inst_handle] = {
            "type": inst_type,
            "id": val.get("id", inst_handle),
            "model": val.get("model"),
            "block": val,
        }
    return out


#: A cached quantity: ``{_QUANTITY_VALUE: magnitude, _QUANTITY_UNIT: unit}``.
_QUANTITY_VALUE, _QUANTITY_UNIT = "__q__", "__unit__"


def _deserialize_reuse_payload(obj: Any, ureg):
    """:func:`_serialize_reuse_payload` undone: a cached quantity is a
    quantity again, in the unit it was cached with."""
    if isinstance(obj, dict):
        if _QUANTITY_VALUE in obj and _QUANTITY_UNIT in obj and len(obj) == 2:
            return ureg.Quantity(obj[_QUANTITY_VALUE], obj[_QUANTITY_UNIT])
        return {k: _deserialize_reuse_payload(v, ureg) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deserialize_reuse_payload(v, ureg) for v in obj]
    return obj


def _serialize_reuse_payload(obj: Any):
    if isinstance(obj, dict):
        return {str(k): _serialize_reuse_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize_reuse_payload(v) for v in obj]
    if hasattr(obj, "magnitude"):
        mag = obj.magnitude
        # A counter (a sample or spike count, a planar-fit sector, a flag) is
        # an int that ``wrap_res_quantities`` gave a dimensionless unit; a
        # fresh run writes it as one, so the cache keeps it one (a float here
        # made a from-cache run write 35995.0 where a fresh one wrote 35995).
        if isinstance(mag, (int, np.integer)) and not isinstance(mag, (bool, np.bool_)):
            mag = int(mag)
        else:
            try:
                mag = float(mag)
            except Exception:
                return mag
        # The unit goes with it (fluxit-216): a bare number is given a unit
        # inferred from its key's name downstream, which for the
        # <GAS>_MEAS_* statistics (mol m-3) was a mole fraction's, 10^6 off.
        return {_QUANTITY_VALUE: mag, _QUANTITY_UNIT: str(obj.units)}
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _reuse_write_dir(cfg: dict) -> pathlib.Path:
    """The folder of this run's cache: ``<root>/<identity>`` as ``main``
    stamped it, else derived here (a caller outside ``main``)."""
    from fluxit import reuse
    stamped = cfg.get("_reuse_write_dir")
    if stamped:
        return pathlib.Path(str(stamped))
    identity = reuse.cache_identity(cfg)
    store_root = cfg.get("_store_root")
    return identity.folder(reuse.write_root(
        cfg, pathlib.Path(str(store_root)) if store_root else None))


def _write_reuse_cache(cfg: dict, ts_utc: int, res: Aggregates,
                       fingerprint: str | None = None,
                       source_identity: str | None = None,
                       source_kind: str | None = None,
                       no_flux_reason: str | None = None,
                       temperature_lost: str | None = None,
                       units_current: dict | None = None,
                       file_path: str | None = None,
                       file_hash: str | None = None) -> None:
    """Write one slot's raw-phase statistics for a later run to reuse.

    The entry lives in the folder of the cache's identity
    (``fluxit.reuse``: the raw pipeline's version, the raw-phase settings,
    the two registries) and records the slot's ``fingerprint`` -- that
    identity, what the slot's data is (``source_identity``: a store slot's
    reduction fingerprint, ``source_kind = "fingerprint"``, or the raw file's
    hash, ``"file_hash"``) and the slot's resolved metadata. A later run
    reuses the entry only while it computes the same fingerprint for the
    slot. An entry written without one (``None``) is never reused.
    ``no_flux_reason`` is recorded when a raw-pipeline gate ended the slot,
    so a reused slot is still counted as skipped (``ResultRow.no_flux_reason``).
    ``temperature_lost`` is the raw phase's word on a sonic temperature the
    filters or the gate took while the wind stayed, which the downstream
    no-flux reason uses when the slot ends with no air temperature
    (``_downstream_no_flux_reason``); it is recomputed nowhere else.
    ``units_current`` (the frame's units as the raw phase left them),
    ``file_path`` and ``file_hash`` are what the fresh slot wrote its row
    with; a reused slot writes its row with the same, so its output is the
    fresh run's cell for cell (fluxit-216: units inferred from the metric
    names scaled the ``<GAS>_MEAS_*`` columns, which the frame leaves out, by
    10^6, and the row lost its file path).
    """
    from fluxit import reuse
    reuse_dir = _reuse_write_dir(cfg)
    reuse_dir.mkdir(parents=True, exist_ok=True)
    sa_payload = {}
    for sa_id, sa_res in (res.sa or {}).items():
        sa_payload[sa_id] = {
            "raw": _serialize_reuse_payload(sa_res.raw or {}),
            "st": _serialize_reuse_payload(sa_res.st or {}),
            "cv": _serialize_reuse_payload(sa_res.cv or {}),
            # tu carries WD and WD_SIGMA, which compute_wind_direction writes
            # during the RAW phase (inside the tilt-correction driver) and
            # which nothing downstream recomputes. Without them cached, a
            # reused slot had no wind direction at all. The downstream entries
            # in tu (USTAR, MO_LENGTH, ZL, WS, ...) are cached too but are
            # overwritten by micrometeorology on the next run, so caching the
            # whole dict is safe and avoids hard-coding which keys the raw
            # phase owns.
            "tu": _serialize_reuse_payload(sa_res.tu or {}),
            # Why the raw phase left a gas no data (raw_pipeline.GasLoss);
            # the downstream cannot tell it again.
            "gas_lost": dict(sa_res.gas_lost or {}),
        }
    payload = {"version": reuse.CACHE_VERSION, "sa": sa_payload,
               "identity": cfg.get("_reuse_identity") or reuse.cache_identity(cfg).hex,
               "fingerprint": fingerprint,
               "source_identity": source_identity, "source_kind": source_kind,
               "units_current": {str(k): str(v) for k, v in (units_current or {}).items()},
               "file_path": file_path, "file_hash": file_hash}
    if no_flux_reason:
        payload["no_flux_reason"] = no_flux_reason
    if temperature_lost:
        payload["temperature_lost"] = temperature_lost
    path = reuse_dir / f"{int(ts_utc)}.json"
    atomic.write_text(path, json.dumps(payload, ensure_ascii=False))


def _load_reuse_cache_files(cache_dir: pathlib.Path) -> dict[int, dict]:
    """The entries of one identity folder, by slot timestamp."""
    if not cache_dir.exists():
        return {}
    out: dict[int, dict] = {}
    for path in cache_dir.glob("*.json"):
        if not path.stem.isdigit():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict):
            out[int(path.stem)] = payload
    return out


def _flatten_downstream(res: Aggregates, alias_map: dict[str, str] | None = None) -> dict:
    out: dict = {}
    amap = alias_map or {}
    for sa_id, sa_res in (res.sa or {}).items():
        for var, val in (sa_res.td or {}).items():
            mapped = _map_td_gas_mean(var) or _TD_USED_NAMES.get(var)
            key = mapped if mapped else _map_output_base(var)
            out[key] = val

        for w_key, row in (sa_res.scf or {}).items():
            if not isinstance(row, dict):
                continue
            for var, val in row.items():
                if not _is_numeric_value(val):
                    continue
                for flux_name in _scf_flux_names(var):
                    out[f"{flux_name}_SCF"] = val

        # Which correction path each SCF came from (direct/ibrom/unresolved),
        # and why. String values, so no _is_numeric_value guard (it would drop
        # them).
        for w_key, row in (sa_res.scf_path or {}).items():
            if not isinstance(row, dict):
                continue
            for var, val in row.items():
                for flux_name in _scf_flux_names(var):
                    out[f"{flux_name}_SCF_PATH"] = val
        for w_key, row in (sa_res.scf_reason or {}).items():
            if not isinstance(row, dict):
                continue
            for var, val in row.items():
                for flux_name in _scf_flux_names(var):
                    out[f"{flux_name}_SCF_PATH_REASON"] = val
        for row in (getattr(sa_res, "scf_method", None) or {}).values():
            if not isinstance(row, dict):
                continue
            for var, val in row.items():
                for flux_name in _scf_flux_names(var):
                    out[f"{flux_name}_SCF_METHOD"] = val

        # Energy fluxes → H, plus EP-aligned H_UNCORR (Flux0 = ρ_cp · cov(w,Ts),
        # no SCF, no humidity correction). The humidity / SCF stages each
        # store enough state to recover the raw H: ``raw.raw`` is the
        # post-SCF / pre-humidity H, divide by ``raw.scf`` for pre-SCF.
        sonic_fx = sa_res.fx or {}
        energy = sonic_fx.get("energy", {})
        h_entry = energy.get("H")
        if isinstance(h_entry, dict):
            h_val = _final_fx_value(h_entry)
            if h_val is not None:
                out["H"] = h_val
            raw_payload = h_entry.get("raw") if isinstance(h_entry.get("raw"), dict) else {}
            raw_h = raw_payload.get("raw")
            scf_h = raw_payload.get("scf")
            if raw_h is not None and scf_h not in (None, 0):
                try:
                    out["H_UNCORR"] = float(raw_h) / float(scf_h)
                except (TypeError, ValueError):
                    pass

        # Matter fluxes → FC, FH2O, FCH4, ... with GA id, plus EP-aligned
        # F*_UNCORR (Flux0 = ρ_dry · cov(w, gas_MR), no SCF, no WPL). The
        # raw entry already stores ``raw.raw`` = ρ × cov pre-SCF.
        matter = sonic_fx.get("matter", {})
        for var, entry in matter.items():
            if not isinstance(entry, dict):
                continue
            species, _ = parse_species_form(var.split("@")[0] if "@" in var else var)
            ga_id = var.split("@")[1] if "@" in var else ""
            flux_name = _SPECIES_FLUX_NAME.get(species, f"F{species}") if species else var
            if ga_id:
                flux_name = f"{flux_name}@{ga_id}"
            val = _final_fx_value(entry)
            if val is not None:
                out[flux_name] = val
            raw_payload = entry.get("raw") if isinstance(entry.get("raw"), dict) else {}
            raw_flux = raw_payload.get("raw")
            if raw_flux is not None:
                try:
                    out[f"{flux_name}_UNCORR"] = float(raw_flux)
                except (TypeError, ValueError):
                    pass

        # Turbulence → USTAR, TAU
        sonic_tu = sa_res.tu or {}
        if "USTAR" in sonic_tu and _is_numeric_value(sonic_tu["USTAR"]):
            out["USTAR"] = sonic_tu["USTAR"]
        if "L" in sonic_tu and _is_numeric_value(sonic_tu["L"]):
            out["MO_LENGTH"] = sonic_tu["L"]
        if "ZL" in sonic_tu and _is_numeric_value(sonic_tu["ZL"]):
            out["ZL"] = sonic_tu["ZL"]
        if "WD" in sonic_tu and _is_numeric_value(sonic_tu["WD"]):
            out["WD"] = sonic_tu["WD"]
        if "WD_MAG" in sonic_tu and _is_numeric_value(sonic_tu["WD_MAG"]):
            out["WD_MAG"] = sonic_tu["WD_MAG"]
        if "WS" in sonic_tu and _is_numeric_value(sonic_tu["WS"]):
            out["WS"] = sonic_tu["WS"]
        raw_tu = sonic_tu.get("raw", {})
        if isinstance(raw_tu, dict):
            if "ustar" in raw_tu and _is_numeric_value(raw_tu["ustar"]) and "USTAR" not in out:
                out["USTAR"] = raw_tu["ustar"]
            if "tau" in raw_tu and _is_numeric_value(raw_tu["tau"]):
                out["TAU"] = raw_tu["tau"]

    # LE = FH2O [mmol/m²/s] * MW_H2O [g/mol] * 1e-6 [kg/mmol] * LAMBDA [J/kg]
    fh2o = None
    for k, v in out.items():
        if k == "FH2O" or k.startswith("FH2O@"):
            fh2o = v
            break
    lam = out.get("LAMBDA")
    if _is_numeric_value(fh2o) and _is_numeric_value(lam):
        out["LE"] = float(fh2o) * MW["H2O"] * float(lam)
    # ET [mm/h] = FH2O [mol/m²/s] * MW_H2O [kg/mol] / rho_water [kg/m³]
    #           * 1000 [mm/m] * 3600 [s/h], as ET_UNCORR, ET_RANDUNC_HF and
    # SET_SINGLE are. It needs no latent heat.
    if _is_numeric_value(fh2o):
        out["ET"] = float(fh2o) * MW["H2O"] / RHO_WATER * 3600.0 * 1000.0

    return out


_FLUX_OUTPUT_KEYS = {"H", "USTAR", "TAU"}
def _apply_biomet_means(res: Aggregates,
                        biomet: BiometBundle,
                        biomet_slot: dict | None,
                        canonical_units: dict) -> None:
    """The slot's biomet means into ``res.bm``, every biomet variable present
    (NaN where the slot has none), for the thermodynamics and, through
    ``_merge_biomet_into_output``, the output."""
    if not biomet or not biomet.enabled:
        return
    bm = res.bm or {}
    if biomet_slot:
        for var in biomet.vars:
            if var in biomet_slot:
                bm[var] = biomet_slot[var]
    for var in biomet.vars:
        if var not in bm:
            bm[var] = np.nan
    res.bm = bm
    for var, unit in (biomet.units or {}).items():
        canonical_units.setdefault(var, unit)


# The FLUXNET name belongs to the instrument that measures the quantity: the
# biomet station's for air temperature, pressure and humidity (and radiation,
# soil, precipitation, which the EC system does not measure), the sonic's for
# wind speed and direction. The other measurement is written with a suffix
# naming its source. The values the fluxes used are the _USED columns.
_BIOMET_OWNS = frozenset({"TA", "PA", "RH"})
_SONIC_OWNS = frozenset({"WS", "WD"})
_EC_SOURCE_SUFFIX = "_EC"
_BIOMET_SOURCE_SUFFIX = "_BIOMET"


def _merge_biomet_into_output(out: dict, bm: dict | None, biomet_units: dict | None,
                              canonical_units: dict) -> dict:
    """Write the slot's biomet means into ``out`` under their FLUXNET names.

    Runs after the output names are final. An EC column is never
    overwritten: the EC system's own TA, PA and RH move to ``TA_EC`` etc.,
    a biomet WS or WD beside the sonic's is ``WS_BIOMET``, and any other
    clash keeps the EC column and suffixes the biomet one the same way.
    """
    if not bm:
        return out
    from fluxit.biomet import biomet_output_names

    units = biomet_units or {}
    for var, name in biomet_output_names(list(bm)).items():
        if name in _BIOMET_OWNS and name in out:
            moved = f"{name}{_EC_SOURCE_SUFFIX}"
            out[moved] = out.pop(name)
            if name in canonical_units:
                canonical_units[moved] = canonical_units.pop(name)
        elif name in out:
            name = f"{name}{_BIOMET_SOURCE_SUFFIX}"
        out[name] = bm[var]
        if units.get(var):
            canonical_units[name] = units[var]
    return out


def _biomet_output_columns(biomet: BiometBundle | None,
                           ec_columns: Collection[str] = ()) -> list[str]:
    """The output columns a record's biomet can fill, for the schema: each
    variable's FLUXNET name, and the suffixed name a clash gives it or the
    EC column where ``ec_columns`` (the EC schema) has that name -- the only
    place ``_merge_biomet_into_output`` can clash. The writer writes every
    schema column, so reserving the suffixed name for every variable left
    one always-empty column per variable (fluxit-187)."""
    if not biomet or not biomet.enabled:
        return []
    from fluxit.biomet import biomet_output_names

    columns: list[str] = []
    for name in biomet_output_names(list(biomet.vars)).values():
        columns.append(name)
        if name in ec_columns:
            columns.append(f"{name}{_EC_SOURCE_SUFFIX if name in _BIOMET_OWNS else _BIOMET_SOURCE_SUFFIX}")
    return columns


def _build_sa_index(md: dict, d: pd.DataFrame) -> dict[str, dict]:
    """Build index of all sonic anemometers present in metadata and data.

    Returns {sa_id: {"type": ..., "id": ..., "model": ..., "block": ..., "cols": {U: col, V: col, ...}}}
    """
    instruments = _instrument_index(md)
    sa_index: dict[str, dict] = {}
    for inst_handle, info in sorted(instruments.items()):
        if info.get("type") not in {"anemometer", "integrated"}:
            continue
        cols = {}
        # SOS: the speed of sound a sonic may log instead of its temperature;
        # the first raw step derives T_SONIC from it and registers it here.
        for base in ("U", "V", "W", "T_SONIC", "SOS"):
            col = resolve_column(d, base, inst_handle)
            if col:
                cols[base] = col
        if not cols:
            continue
        sa_index[inst_handle] = {**info, "cols": cols}
    return sa_index


def _attach_sa_context(d: pd.DataFrame, sa_id: str, sa_info: dict) -> None:
    """Set per-SA DataFrame attrs for a single SA iteration.

    Does NOT mutate ``md``.  Drivers read the active SA id from
    ``d.attrs["sa_handle"]`` and look up instrument metadata via
    ``md[f"instrument.{sa_id}"]``.
    """
    d.attrs["sa_handle"] = sa_id
    d.attrs["_sonic_cols"] = sa_info.get("cols", {})


def _resolve_primary_h2o_ga(cfg: dict, md: dict, d: pd.DataFrame) -> str | None:
    """Resolve the primary H2O gas analyzer.

    Uses ``output.primary_h2o_gas_analyzer`` config if set, otherwise auto-detects:
    prefer closed-path GA with H2O, then first GA with H2O.
    """
    configured = cfg.get("output.primary_h2o_gas_analyzer")
    instruments = _instrument_index(md)

    # Collect GAs that have H2O columns in the data
    gas_analyzers_with_h2o: list[tuple[str, str]] = []  # (inst_handle, path_type)
    for inst_handle, info in sorted(instruments.items()):
        if info.get("type") not in {"gas_analyzer", "integrated"}:
            continue
        path_type = str(info.get("block", {}).get("path_type", "")).strip().lower()
        for col in d.columns:
            if "@" not in col:
                continue
            base, col_inst = col.split("@", 1)
            if col_inst != inst_handle:
                continue
            species, form = parse_species_form(base)
            if species == "H2O" and form in {"MR", "MF", "MD"}:
                gas_analyzers_with_h2o.append((inst_handle, path_type))
                break

    if not gas_analyzers_with_h2o:
        return None

    # Validate user config
    if configured:
        configured = str(configured).strip()
        ga_ids = {ga_id for ga_id, _ in gas_analyzers_with_h2o}
        if configured in ga_ids:
            return configured
        logger.warning(
            "output.primary_h2o_gas_analyzer = '%s' not found among GAs with H2O (%s); auto-detecting.",
            configured, ", ".join(sorted(ga_ids)),
        )

    # Auto-detect: prefer closed-path
    for inst_handle, path_type in gas_analyzers_with_h2o:
        if path_type == "closed":
            return inst_handle

    # Fallback: first GA with H2O
    return gas_analyzers_with_h2o[0][0]


def _sanitize_instrument_id(raw_id: str) -> str:
    """Sanitize a user-provided instrument ID for use in output column names."""
    return str(raw_id).strip().replace(" ", "_")


def _collect_all_vids(md: dict) -> list[str]:
    """Gather all VIDs from every profile in metadata.

    Handles both ``base_meta`` format (``md["profiles"]`` sub-dict) and
    per-slot ``md`` format (``"profile.*"`` keys at top level).
    """
    vids: list[str] = []
    seen: set[str] = set()
    profiles = md.get("profiles") or {}
    if not profiles:
        # Per-slot md: profile sections live at top level as "profile.xxx"
        profiles = {k: v for k, v in md.items()
                    if isinstance(k, str) and k.startswith("profile.") and isinstance(v, dict)}
    for _prof_key, prof in profiles.items():
        parsed = parse_profile(prof)
        for vid in parsed["vids"]:
            if vid not in seen:
                vids.append(vid)
                seen.add(vid)
    return vids


def _build_species_suffix_map(md: dict) -> dict[str, str]:
    """Decide per-handle output suffix based on species ambiguity.

    Returns ``{handle: suffix}`` where *suffix* is:

    * ``""`` — sonic variable, or gas species measured by only one instrument
    * sanitised instrument ``id`` — gas species measured by multiple instruments

    Both the output schema builder and the per-slot rename function call this
    so the naming decision lives in one place.
    """
    inst_handlex = _instrument_index(md)
    vids = _collect_all_vids(md)

    # 1. Collect species → set of GA handles that provide it
    species_handles: dict[str, set[str]] = {}
    for vid in vids:
        base, handle = split_vid(vid)
        if not handle or base.startswith("TIMESTAMP"):
            continue
        species, form = parse_species_form(base)
        if species and form in {"MR", "MF", "MD"}:
            species_handles.setdefault(species, set()).add(handle)

    # 2. Which species are ambiguous (>1 instrument)?
    ambiguous_species: set[str] = {
        sp for sp, handles in species_handles.items() if len(handles) > 1
    }

    # 3. Build handle → suffix
    out: dict[str, str] = {}
    for vid in vids:
        base, handle = split_vid(vid)
        if not handle or base.startswith("TIMESTAMP"):
            continue
        info = inst_handlex.get(handle, {})
        inst_type = info.get("type", "")

        if inst_type in {"anemometer", "integrated"}:
            # Sonic vars never get a suffix — results are per-sonic in subfolders
            out[handle] = ""
            continue

        species, form = parse_species_form(base)
        if species and form in {"MR", "MF", "MD"} and species in ambiguous_species:
            raw_id = info.get("id", handle)
            out[handle] = _sanitize_instrument_id(raw_id)
        else:
            out[handle] = ""

    return out


def _extract_col_tokens(key: str) -> list[str]:
    tokens: list[str] = []
    for i, ch in enumerate(key):
        if ch != "@":
            continue
        l = i - 1
        while l >= 0 and (key[l].isalnum() or key[l] == "_"):
            l -= 1
        r = i + 1
        while r < len(key) and key[r].isalnum():
            r += 1
        base = key[l + 1:i]
        role_id = key[i + 1:r]
        if base and role_id:
            tokens.append(f"{base}@{role_id}")
    return tokens


#: The bases an anemometer measures. In the output they are the first
#: anemometer's, whatever another instrument declares under the same name.
_SONIC_OUTPUT_BASES = frozenset({"U", "V", "W", "T_SONIC", "SOS"})


def _keep_first_anemometer_sonic(metrics: dict, sonic_handle: str | None) -> dict:
    """``metrics`` without the keys of another instrument's wind or sonic
    temperature: those of a second anemometer, or an analyser's inputs
    declared u, v, w, ts (LI-COR's ``.metadata`` declares an LI-7200's Aux
    1-4 so, as ``U@B`` ... ``T_SONIC@B``).

    The output strips the handle of a sonic variable, so ``U@A_STD`` and
    ``U@B_STD`` both became ``U_SIGMA`` and the last key read won: at bench
    ghg-week the analyser's flat inputs gave U, V, W, T_SONIC, their
    statistics, spike counts, the ``*_NR`` counts and TKE (fluxit-118).
    ``sonic_handle`` is the first anemometer, the one whose fluxes the row
    holds. The dropped columns stay in the store.
    """
    if not sonic_handle or not metrics:
        return metrics
    out = {}
    for key, val in metrics.items():
        foreign = False
        for token in _extract_col_tokens(str(key)):
            base, handle = token.split("@", 1)
            if base in _SONIC_OUTPUT_BASES and handle != sonic_handle:
                foreign = True
                break
        if not foreign:
            out[key] = val
    return out


def _build_output_rename_map(metrics: dict, md: dict) -> dict[str, str]:
    """Build a rename map from internal ``@handle`` keys to output names.

    Uses :func:`_build_species_suffix_map` so the naming decision (strip vs
    keep-with-instrument-id) is shared with the output schema builder.
    """
    suffix_map = _build_species_suffix_map(md)
    out: dict[str, str] = {}
    for key in (metrics or {}).keys():
        for token in _extract_col_tokens(str(key)):
            if token in out:
                continue
            base, handle = token.split("@", 1)
            suffix = suffix_map.get(handle)
            if suffix is None:
                # Handle not in suffix map (shouldn't happen, but be safe)
                continue
            if suffix == "":
                out[token] = base
            else:
                out[token] = f"{base}@{suffix}"
    return out


def _build_output_unrename_map(metrics: dict, md: dict) -> dict[str, str]:
    """Reverse of :func:`_build_output_rename_map` — from output names back
    to internal ``@handle`` keys.  Used when loading reuse cache entries that
    were stored with output names.
    """
    suffix_map = _build_species_suffix_map(md)
    # Invert: suffix → handle  (only works when suffixes are unique per handle,
    # which is guaranteed because ambiguous species get distinct instrument ids)
    suffix_to_handle: dict[str, str] = {}
    for handle, suffix in suffix_map.items():
        if suffix:
            suffix_to_handle[suffix] = handle

    out: dict[str, str] = {}
    for key in (metrics or {}).keys():
        for token in _extract_col_tokens(str(key)):
            if token in out:
                continue
            base, tag = token.split("@", 1)
            handle = suffix_to_handle.get(tag)
            if handle:
                out[token] = f"{base}@{handle}"
    return out


#: Text columns whose VALUE names another column of the output (the
#: water-vapour flux a correction used). They are renamed with the keys, so
#: an instrument handle never crosses the output boundary inside a value
#: (REPORT-001, finding 8).
_COLUMN_VALUED_SUFFIXES = ("_H2O_SOURCE",)


def _rename_metric_keys(metrics: dict, col_map: dict[str, str]) -> dict:
    if not col_map:
        return metrics
    out = {}
    ordered = sorted(col_map.items(), key=lambda kv: len(kv[0]), reverse=True)
    for key, val in (metrics or {}).items():
        new_key = key
        for src, dst in ordered:
            if src in new_key:
                new_key = new_key.replace(src, dst)
        # the key may still carry its own handle here (FC_WPL_H2O_SOURCE@B)
        if isinstance(val, str) and any(s in str(key) for s in _COLUMN_VALUED_SUFFIXES):
            for src, dst in ordered:
                if src in val:
                    val = val.replace(src, dst)
        out[new_key] = val
    return out


def _is_numeric_value(val: Any) -> bool:
    if isinstance(val, bool):
        return True
    if isinstance(val, (int, float, np.number)):
        return True
    if hasattr(val, "magnitude") and hasattr(val, "to"):
        return True
    return False


def _flatten_misc(prefix: str, obj: Any, out: dict) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            _flatten_misc(key, v, out)
        return
    if _is_numeric_value(obj):
        out[prefix] = obj


# The species -> flux-column mapping lives in the taxonomy, where it is
# built from the registry; this module used to keep its own four-species copy
# on the primary output path while the FLUXNET mapper used the registry one.
from fluxit.variables_taxonomy import flux_name_for as _flux_name_for


class _SpeciesFluxName:
    """``.get(species, default)`` over the registry-driven naming."""

    def get(self, species, default=None):
        if not species:
            return default
        return _flux_name_for(species)


_SPECIES_FLUX_NAME = _SpeciesFluxName()


def _scf_flux_names(var: str) -> list[str]:
    """Map an internal SCF variable key (e.g. 'CO2_MIXING_RATIO@B', 'T_SONIC@A',
    'U@A') to the EP-style flux names that share this SCF.

    Returns a list because H2O's correction applies to both FH2O and LE/ET,
    which EP emits as distinct columns with the same value.
    """
    raw = var.split("@", 1)[0]
    base = column_base(raw) if raw else raw
    species, _form = parse_species_form(base) if base else (None, None)
    if species:
        flux = _SPECIES_FLUX_NAME.get(species, f"F{species}")
        # H2O correction applies to water-mass flux (FH2O), latent heat (LE),
        # and evapotranspiration (ET) — EP emits all three SCF columns.
        if species == "H2O":
            return [flux, "LE", "ET"]
        return [flux]
    if base == "T_SONIC":
        return ["H"]
    if base in {"U", "V"}:
        return ["TAU"]
    return []

_FX_STAGE_PRIORITY = ["humidity", "wpl", "wpl_h2o", "raw"]


def _final_fx_value(entry: dict) -> Any:
    """Extract the final flux value from a multi-stage flux entry.

    Candidate order is "best-corrected first":
      - ``raw_scf``  : matter ``_matter_raw`` stores ρ·cov·SCF here;
                       energy ``_energy_fluxes_driver`` pre-multiplies
                       SCF and uses ``raw`` (so this miss is harmless).
      - ``stage``    : the natural value key for that stage (``humidity``,
                       ``wpl_h2o`` if used directly).
      - ``flux``     : ``_matter_wpl`` stores its WPL-corrected flux here.
      - ``raw``      : last resort — the *uncorrected* ρ·cov for matter,
                       or the SCF-applied H for energy. Either way, this
                       is the right fallback when nothing better is set.
    """
    for stage in _FX_STAGE_PRIORITY:
        payload = entry.get(stage)
        if not isinstance(payload, dict):
            continue
        if payload.get("refused"):
            # A correction the flux needs could not be made
            # (fluxes._refuse_wpl): an earlier stage's value is not the flux.
            return None
        for candidate in ("raw_scf", stage, "flux", "raw"):
            val = payload.get(candidate)
            if val is not None and _is_numeric_value(val):
                return val
    return None


#: A gas flux missing with every input there and no step saying why: the
#: flux computation left it not finite (``_gas_no_flux_reason``).
GAS_NO_FLUX_NOT_FINITE = "flux not finite after the flux computation"
GAS_NO_FLUX_NO_COVARIANCE = "its covariance with w is not finite"


def _gas_no_flux_reason(entry: dict, val: Any, lost: str | None) -> str | None:
    """Why a gas's flux (a matter entry, its final value ``val``) is not in
    the row, ``None`` where it is. In order: the flux step left the gas out
    (``fluxes.closed_path_left_out``); the raw phase left the gas no data
    (``lost``, ``raw_pipeline.GasLoss``); the WPL correction it needs was
    refused (``fluxes._refuse_wpl``, its reason); its covariance with w is not
    finite; else the flux computation left it not finite (fluxit-249: a
    missing gas flux beside H never goes without a reason)."""
    left_out = entry.get("left_out")
    if isinstance(left_out, dict) and left_out.get("reason"):
        return str(left_out["reason"])
    if _finite(val):
        return None
    if lost:
        return lost
    for payload in entry.values():
        if isinstance(payload, dict) and payload.get("refused") and payload.get("reason"):
            return f"the WPL correction it needs could not be made: {payload['reason']}"
    raw = entry.get("raw") if isinstance(entry.get("raw"), dict) else {}
    if not _finite(raw.get("cov")):
        return GAS_NO_FLUX_NO_COVARIANCE
    return GAS_NO_FLUX_NOT_FINITE


def _gas_reason_column(flux_name: str) -> str:
    """``<FLUX>_NO_FLUX_REASON``, with the analyser's ``@handle`` where the
    flux name has one (renamed to the output's name with the keys)."""
    base, _, handle = flux_name.partition("@")
    return f"{base}_NO_FLUX_REASON@{handle}" if handle else f"{base}_NO_FLUX_REASON"


_TD_GAS_MEAN_MAP = {
    "_MOLE_FRACTION": "",       # CO2_MOLE_FRACTION@B → CO2@B (FLUXNET: CO2)
    "_MIXING_RATIO": "_DRY",    # CO2_MIXING_RATIO@B → CO2_DRY@B (FLUXNET: CO2_DRY)
    "_MOLAR_DENSITY": "_MD",    # CO2_MOLAR_DENSITY@B → CO2_MD@B (FLUXNET: CO2_MD)
}

# The thermodynamic TA / PA / RH are the values that entered the flux
# equations -- biomet when it is used, the eddy-covariance system's own
# otherwise -- and the ICOS convention labels those *_USED. The bare names
# stay for the EC system's measured means, which a td key of the same name
# used to overwrite. TA_USED_SOURCE says where TA_USED came from
# (thermodynamics.TA_SOURCE_*: biomet | ec | sonic, or the sonic because
# the TA was implausible).
_TD_USED_NAMES = {"TA": "TA_USED", "PA": "PA_USED", "RH": "RH_USED",
                  "TA_SOURCE": "TA_USED_SOURCE"}


def _map_td_gas_mean(var: str) -> str | None:
    """Map td gas mean internal name to FLUXNET output name.

    Returns the mapped name, or None if not a gas mean variable.
    Preserves the @handle suffix for downstream rename.
    """
    base, handle = (var.split("@", 1) + [""])[:2]
    for internal_suffix, output_suffix in _TD_GAS_MEAN_MAP.items():
        if base.endswith(internal_suffix):
            species = base[:-len(internal_suffix)]
            out_base = f"{species}{output_suffix}"
            return f"{out_base}@{handle}" if handle else out_base
    return None


def _physical_vid(source: str, alias_map: dict[str, str]) -> str:
    """A matter key as the flux stage names it (the engine's alias, e.g.
    ``H2O_MR@B``, with an optional ``:wpl`` / ``:raw`` qualifier) as the
    metadata's VID (``H2O_MIXING_RATIO@B``), for the provenance columns."""
    vid, sep, qualifier = str(source).partition(":")
    alias_map = alias_map or {}
    phys = alias_map.get(vid)                 # the map is keyed with the handle
    if phys is None:
        base, at, handle = vid.partition("@")
        phys = f"{alias_map.get(base, base)}{at}{handle}"
    return f"{phys}{sep}{qualifier}"


def _flatten_sa_results(sa_id: str, sa_res: SonicResults, alias_map: dict[str, str], out: dict) -> None:
    """Flatten a single SonicResults into the output dict."""
    out.update(sa_res.raw or {})

    for key, val in (sa_res.st or {}).items():
        base, suffix = _parse_metric_key(str(key))
        phys_base = alias_map.get(base, base)
        if suffix and suffix != "mean":
            out[f"{phys_base}_{suffix}"] = val
        else:
            out[phys_base] = val

    for var, val in (sa_res.td or {}).items():
        mapped = _map_td_gas_mean(var) or _TD_USED_NAMES.get(var)
        key = mapped if mapped else _map_output_base(var)
        out[key] = val

    # Covariance matrix (post-pipeline, time-lag-aligned — flux-relevant).
    # Emit upper triangle only, skip diagonal. EP-aligned naming:
    #   * gas operands carry a ``_MEAS`` suffix (EP convention from
    #     write_out_fluxnet.f90, even though EP only emits the W-row);
    #   * pairs containing W put W first (matches EP's ``W_<X>_COV``);
    #   * other pairs are alphabetical on the bare token.
    # Note: EP's ``<gas>_MEAS_<gas>_MEAS_COV`` is lag-0 (no relative
    # shift between the two gases). FluxIT's value here is post-time-lag —
    # accepted divergence; tracked in EP_DIFFERENCES.md.
    #
    # The cov values stored in ``sa_res.cv`` are Pint Quantities, but
    # because ``mol/mol`` is dimensionless the registry collapses
    # ``m·mol/(mol·s) → m/s`` and we lose the species-specific scaling
    # info. Apply the FLUXNET concentration factor (1e6 for CO2,
    # 1e3 for H2O, 1e9 for CH4/N2O) per gas operand here so the emitted
    # value matches EP's column scale (``W_CO2_MEAS_COV`` in
    # ``m·umol/(mol·s)``, etc.). Sonic / temperature operands contribute 1.
    matrix = sa_res.cv or {}
    cov_keys = [k for k in matrix.keys() if isinstance(matrix.get(k), dict)]

    def _cov_parts(key: str) -> tuple[str, bool]:
        """Return ``(token, is_gas)`` for a cov-matrix key."""
        base = key.split("@", 1)[0] if "@" in key else key
        species, _form = parse_species_form(base)
        if species:
            return species, True
        return base, False

    from fluxit.species import load_species_registry
    _SPECIES_REG = load_species_registry()

    parts = {k: _cov_parts(k) for k in cov_keys}

    def _ep_token(key: str) -> str:
        tok, is_gas = parts[key]
        return f"{tok}_MEAS" if is_gas else tok

    # The covariance is presented in the gas's own output unit, so the scale
    # is that unit's size in SI: 1e6 for a species shown in umol/mol, 1e3 for
    # mmol/mol, 1e9 for nmol/mol. Taking it from the registry's concentration
    # type rather than from a four-species dict: the dict's silent 1.0 for
    # anything else published an NH3 covariance 1e9 times too small.
    _CONC_TYPE_FACTOR = {
        "co2_concentration": 1e6,   # umol/mol
        "h2o_concentration": 1e3,   # mmol/mol
        "gas_concentration": 1e9,   # nmol/mol
    }

    def _operand_factor(key: str) -> float:
        tok, is_gas = parts[key]
        if not is_gas:
            return 1.0
        rec = _SPECIES_REG.get((tok or "").upper()) or {}
        ctype = rec.get("concentration_type")
        factor = _CONC_TYPE_FACTOR.get(ctype)
        if factor is None:
            logger.warning(
                "covariance output: species %r is not declared in "
                "species.ini, so its covariance is written in SI rather "
                "than in the FLUXNET presentation unit.", tok)
            return 1.0
        return factor

    # Order keys so that within a pair (a,b), W (if present) comes first,
    # otherwise alphabetical on the bare token.
    bare = {k: parts[k][0] for k in cov_keys}
    sorted_keys = sorted(cov_keys, key=lambda k: bare[k])
    seen_pairs: set[tuple[str, str]] = set()
    for var_i in sorted_keys:
        row = matrix.get(var_i)
        if not isinstance(row, dict):
            continue
        tok_i, _ = parts[var_i]
        for var_j in sorted_keys:
            if var_j == var_i:
                continue
            if var_j not in row:
                continue
            tok_j, _ = parts[var_j]
            if tok_i == tok_j:
                continue
            # Decide order: W first; otherwise alphabetical.
            if tok_i == "W" or tok_j == "W":
                if tok_j == "W":
                    a_key, b_key = var_j, var_i
                else:
                    a_key, b_key = var_i, var_j
            else:
                if tok_i < tok_j:
                    a_key, b_key = var_i, var_j
                else:
                    a_key, b_key = var_j, var_i
            pair_id = (parts[a_key][0], parts[b_key][0])
            if pair_id in seen_pairs:
                continue
            seen_pairs.add(pair_id)
            val = matrix.get(a_key, {}).get(b_key)
            if not _is_numeric_value(val):
                val = matrix.get(b_key, {}).get(a_key)
            if not _is_numeric_value(val):
                continue
            mag = float(getattr(val, "magnitude", val))
            mag *= _operand_factor(a_key) * _operand_factor(b_key)
            out[f"{_ep_token(a_key)}_{_ep_token(b_key)}_COV"] = mag

    for w_key, row in (sa_res.scf or {}).items():
        if not isinstance(row, dict):
            continue
        for var, val in row.items():
            if not _is_numeric_value(val):
                continue
            for flux_name in _scf_flux_names(var):
                out[f"{flux_name}_SCF"] = val

    # Correction path (direct/ibrom/uncorrected) per flux — string values, no
    # numeric guard. "uncorrected": no factor, the flux is published without
    # one (fluxit-147).
    for w_key, row in (sa_res.scf_path or {}).items():
        if not isinstance(row, dict):
            continue
        for var, val in row.items():
            for flux_name in _scf_flux_names(var):
                out[f"{flux_name}_SCF_PATH"] = val

    # Why that path was taken (in_bounds / low_H / low_flux / bpcf_range /
    # no_rolloff / unrepresentable; for "uncorrected" the codes of
    # fluxes.UNCORRECTED_REASONS) — the part that can't be reconstructed after.
    for w_key, row in (sa_res.scf_reason or {}).items():
        if not isinstance(row, dict):
            continue
        for var, val in row.items():
            for flux_name in _scf_flux_names(var):
                out[f"{flux_name}_SCF_PATH_REASON"] = val

    # Each flux's method, when a per-variable method key is set.
    for row in (getattr(sa_res, "scf_method", None) or {}).values():
        if not isinstance(row, dict):
            continue
        for var, val in row.items():
            for flux_name in _scf_flux_names(var):
                out[f"{flux_name}_SCF_METHOD"] = val

    # Energy fluxes → FLUXNET names (H), plus EP-aligned H_UNCORR
    # (Flux0 = ρ_cp · cov(w,Ts), no SCF, no humidity correction).
    sonic_fx = sa_res.fx or {}
    energy = sonic_fx.get("energy", {})
    h_entry = energy.get("H")
    if isinstance(h_entry, dict):
        h_val = _final_fx_value(h_entry)
        if h_val is not None:
            out["H"] = h_val
        raw_payload = h_entry.get("raw") if isinstance(h_entry.get("raw"), dict) else {}
        raw_h = raw_payload.get("raw")
        scf_h = raw_payload.get("scf")
        if raw_h is not None and scf_h not in (None, 0):
            try:
                out["H_UNCORR"] = float(raw_h) / float(scf_h)
            except (TypeError, ValueError):
                pass
        # Which water-vapour flux formed w'q' in the humidity correction of
        # H, as ``<H2O column>:wpl`` (the WPL-corrected flux) or
        # ``<H2O column>:raw`` (the raw one -- every closed-path mixing-ratio
        # site, and a diagnostic on an open-path slot). Written where the
        # correction ran. The VID written here is renamed to the column's
        # output name with the keys (_rename_metric_keys), so the handle
        # never reaches the file.
        hum = h_entry.get("humidity") if isinstance(h_entry.get("humidity"), dict) else {}
        if hum.get("cov_wq") is not None and hum.get("h2o_source"):
            out["H_HUMCORR_H2O_SOURCE"] = _physical_vid(hum["h2o_source"], alias_map)

    # Matter fluxes → FLUXNET names (FC, FH2O, FCH4, ...) with GA id,
    # plus EP-aligned F<gas>_UNCORR (Flux0 = ρ · cov(w, gas), pre-SCF, pre-WPL).
    matter = sonic_fx.get("matter", {})
    # What the raw phase said of each gas it left no data, by species and
    # analyser, as the matter keys parse.
    gas_lost: dict[tuple[str, str], str] = {}
    for col, why in (sa_res.gas_lost or {}).items():
        key = raw_pipeline.gas_key(col)
        if key is not None:
            gas_lost.setdefault(key, why)
    for var, entry in matter.items():
        if not isinstance(entry, dict):
            continue
        species, _form = parse_species_form(var.split("@")[0] if "@" in var else var)
        ga_id = var.split("@")[1] if "@" in var else ""
        flux_name = _SPECIES_FLUX_NAME.get(species, f"F{species}") if species else var
        if ga_id:
            # Use @ga_id so the model rename map can convert it
            flux_name = f"{flux_name}@{ga_id}"
        val = _final_fx_value(entry)
        if val is not None:
            out[flux_name] = val
        reason = _gas_no_flux_reason(entry, val, gas_lost.pop((species, ga_id), None))
        if reason:
            # Why the flux is not computed: text beside the missing flux, as
            # the slot's NO_FLUX_REASON is beside a half-hour with none.
            out[_gas_reason_column(flux_name)] = reason
        part = (sonic_fx.get("partition") or {}).get(var)
        if isinstance(part, dict):
            # Transport by the mean flow and by turbulence, summing to the
            # flux above. See steps/flux/stefan_partition.py.
            for key, suffix in (("ndiff", "_NDIFF"), ("diff", "_DIFF")):
                v = part.get(key)
                if v is not None:
                    base = flux_name.split("@", 1)[0]
                    handle = flux_name.split("@", 1)[1] if "@" in flux_name else ""
                    out[f"{base}{suffix}@{handle}" if handle
                        else f"{base}{suffix}"] = v
            if part.get("w_stefan") is not None:
                out["W_STEFAN"] = part["w_stefan"]
        raw_payload = entry.get("raw") if isinstance(entry.get("raw"), dict) else {}
        raw_flux = raw_payload.get("raw")
        if raw_flux is not None:
            try:
                out[f"{flux_name}_UNCORR"] = float(raw_flux)
            except (TypeError, ValueError):
                pass
        # Which water-vapour flux entered the WPL dilution term: the
        # analyser's own H2O, else the station's primary one
        # (fluxes._matter_wpl), as the H2O column's output name (the VID
        # written here is renamed with the keys). Only where the term was
        # computed -- not for H2O's self-referencing form, not for a mixing
        # ratio, not for a refused WPL -- so the column follows what was
        # calculated.
        wpl = entry.get("wpl") if isinstance(entry.get("wpl"), dict) else {}
        if wpl.get("h2o_source") and not wpl.get("skipped") and not wpl.get("refused"):
            base = flux_name.split("@", 1)[0]
            handle = flux_name.split("@", 1)[1] if "@" in flux_name else ""
            out[f"{base}_WPL_H2O_SOURCE@{handle}" if handle
                else f"{base}_WPL_H2O_SOURCE"] = _physical_vid(wpl["h2o_source"], alias_map)
        # Which WPL terms the published flux carries: "dilution+thermal", or
        # "thermal" where an open-path gas's dilution term could not be
        # formed (unknown humidity; fluxes._matter_wpl, task 084). Only beside
        # a flux it describes: not for a mixing ratio, a refused WPL or a NaN.
        terms = wpl.get("terms")
        wpl_flux = wpl.get("flux")
        if (terms and not wpl.get("skipped") and not wpl.get("refused")
                and _is_numeric_value(wpl_flux)
                and np.isfinite(float(getattr(wpl_flux, "magnitude", wpl_flux)))):
            base = flux_name.split("@", 1)[0]
            handle = flux_name.split("@", 1)[1] if "@" in flux_name else ""
            out[f"{base}_WPL_TERMS@{handle}" if handle
                else f"{base}_WPL_TERMS"] = terms
    for (species, ga_id), reason in gas_lost.items():
        # A gas the raw phase left no data that the flux step never saw.
        flux_name = _SPECIES_FLUX_NAME.get(species, f"F{species}")
        out[_gas_reason_column(f"{flux_name}@{ga_id}" if ga_id else flux_name)] = reason

    # Turbulence → FLUXNET names (USTAR, TAU)
    sonic_tu = sa_res.tu or {}
    # From micrometeorology driver (uppercase, flat)
    if "USTAR" in sonic_tu and _is_numeric_value(sonic_tu["USTAR"]):
        out["USTAR"] = sonic_tu["USTAR"]
    if "L" in sonic_tu and _is_numeric_value(sonic_tu["L"]):
        out["MO_LENGTH"] = sonic_tu["L"]
    if "ZL" in sonic_tu and _is_numeric_value(sonic_tu["ZL"]):
        out["ZL"] = sonic_tu["ZL"]
    if "WD" in sonic_tu and _is_numeric_value(sonic_tu["WD"]):
        out["WD"] = sonic_tu["WD"]
    # The same direction against magnetic north, the frame of every angle a
    # user enters: what clean_fluxes' invalid sectors compare with (D16).
    if "WD_MAG" in sonic_tu and _is_numeric_value(sonic_tu["WD_MAG"]):
        out["WD_MAG"] = sonic_tu["WD_MAG"]
    if "WD_SIGMA" in sonic_tu and _is_numeric_value(sonic_tu["WD_SIGMA"]):
        out["WD_SIGMA"] = sonic_tu["WD_SIGMA"]
    if "WS" in sonic_tu and _is_numeric_value(sonic_tu["WS"]):
        out["WS"] = sonic_tu["WS"]
    # From momentum flux driver (nested under "raw", lowercase)
    raw_tu = sonic_tu.get("raw", {})
    if isinstance(raw_tu, dict):
        if "ustar" in raw_tu and _is_numeric_value(raw_tu["ustar"]) and "USTAR" not in out:
            out["USTAR"] = raw_tu["ustar"]
        if "tau" in raw_tu and _is_numeric_value(raw_tu["tau"]):
            out["TAU"] = raw_tu["tau"]

    # LE = FH2O [mmol/m²/s] * MW_H2O [g/mol] * 1e-6 [kg/mmol] * LAMBDA [J/kg]
    #    = FH2O * MW["H2O"] * LAMBDA  [W/m²]
    fh2o = None
    for k, v in out.items():
        if k == "FH2O" or k.startswith("FH2O@"):
            fh2o = v
            break
    lam = out.get("LAMBDA")
    if _is_numeric_value(fh2o) and _is_numeric_value(lam):
        out["LE"] = float(fh2o) * MW["H2O"] * float(lam)
    # ET [mm/h] = FH2O [mol/m²/s] * MW_H2O [kg/mol] / rho_water [kg/m³]
    #           * 1000 [mm/m] * 3600 [s/h], as ET_UNCORR, ET_RANDUNC_HF and
    # SET_SINGLE are. It needs no latent heat.
    if _is_numeric_value(fh2o):
        out["ET"] = float(fh2o) * MW["H2O"] / RHO_WATER * 3600.0 * 1000.0


def _flatten_aggregates(res: Aggregates, alias_map: dict[str, str]) -> dict:
    out: dict = {}

    # Every anemometer's results go into one row, under the same names (the
    # fluxes, the statistics of every column). Where two write one column the
    # first anemometer's is kept -- merged last -- as the slot's no-flux
    # reason, the reduction's summary and the output's wind columns take it
    # (fluxit-118); the last one used to win. Each is flattened on its own:
    # the flattener reads back what it wrote (LE from FH2O, USTAR's
    # fallback), which must be the same anemometer's.
    for sa_id, sa_res in reversed(list((res.sa or {}).items())):
        one: dict = {}
        _flatten_sa_results(sa_id, sa_res, alias_map, one)
        out.update(one)

    # The biomet means are written by _merge_biomet_into_output once the EC
    # names are final: written here, before the instrument suffix was
    # stripped, a biomet TA or PA overwrote the EC system's own under the
    # same name (US-Jo3's LI-7500 pressure, 87 kPa, came out as the biomet
    # 102 kPa).
    _flatten_misc("MISC", res.misc or {}, out)

    return out


def _map_output_base(token: str) -> str:
    if "@" in token:
        base, inst = token.split("@", 1)
        base = "P" if base == "PA" else base
        return f"{base}@{inst}"
    return "P" if token == "PA" else token


def _map_qc_label(key: str) -> str | None:
    if key.startswith("qc.flag.overall."):
        return key
    if key.startswith("qc.itc."):
        axis = key.split(".", 2)[2]
        return f"{axis.upper()}_ITC_STAT"
    if key.startswith("qc.flag.itc."):
        axis = key.split(".", 3)[3]
        return f"{axis.upper()}_ITC_FLAG"
    if key == "qc.sa_diag.zero_count":
        return "SA_DIAG_ZERO_COUNT"

    # Per-flux stats (key ends with H | FC | LE | TAU): emit `<FLUX>_<SUFFIX>`.
    # Per-variable stats (key ends with fluxit column name): emit `<COL>_<SUFFIX>`.
    # Both follow the same `qc.<test>.<token>` schema.
    stat_map = {
        "qc.fmr.": "FMR_STAT",
        "qc.lgd.": "LGD_STAT",
        "qc.lsr.": "LSR_STAT",
        "qc.n0.": "N0_STAT",
        "qc.m98.": "M98_STAT",
        "qc.foken.": "FOKEN_STAT",
        "qc.cov_ws.": "COV_STAT",
        "qc.hf5.": "HF5_STAT",
        "qc.hf10.": "HF10_STAT",
        "qc.hd5.": "HD5_STAT",
        "qc.hd10.": "HD10_STAT",
        "qc.kid.": "KID_STAT",
        "qc.skew.": "SKEW_STAT",
        "qc.kurt.": "KURT_STAT",
        "qc.kid0.": "KID0_STAT",
        "qc.al1.": "AL1_STAT",
        "qc.ddi.": "DDI_STAT",
        "qc.dip.": "DIP_STAT",
    }
    flag_map = {
        "qc.flag.fmr.": "FMR_FLAG",
        "qc.flag.lgd.": "LGD_FLAG",
        "qc.flag.missing.": "MISSING_FLAG",
        "qc.flag.hf5.": "HF5_FLAG",
        "qc.flag.hf10.": "HF10_FLAG",
        "qc.flag.hd5.": "HD5_FLAG",
        "qc.flag.hd10.": "HD10_FLAG",
        "qc.flag.kid.": "KID_FLAG",
        "qc.flag.struct.": "STRUCT_FLAG",
        "qc.flag.lsr.": "LSR_FLAG",
        "qc.flag.m98.": "M98_FLAG",
    }

    for prefix, suffix in stat_map.items():
        if key.startswith(prefix):
            var = key[len(prefix):]
            return f"{var}_{suffix}"
    for prefix, suffix in flag_map.items():
        if key.startswith(prefix):
            var = key[len(prefix):]
            return f"{var}_{suffix}"
    return None


def _map_output_labels(metrics: dict) -> dict:
    out: dict = {}
    for key, val in (metrics or {}).items():
        # The physical screen's bounds (abslim.min/max.<col>) are for the
        # slot trace, not output columns: the row's columns stay as they were.
        if str(key).startswith("abslim."):
            continue
        mapped = _map_qc_label(str(key))
        if mapped:
            out[mapped] = val
            continue
        if str(key).lower().endswith("_spike_events"):
            raw_var = str(key)[: -len("_spike_events")]
            raw_base = raw_var.split("@", 1)[0]
            species, _ = parse_species_form(raw_base)
            var = species if species else raw_base
            out[f"{var}_NUM_SPIKES"] = val
            continue
        if str(key).lower().endswith("_spikes"):
            raw_var = str(key)[: -len("_spikes")]
            raw_base = raw_var.split("@", 1)[0]
            species, _ = parse_species_form(raw_base)
            var = species if species else raw_base
            out[f"{var}_SPIKE_NREX"] = val
            continue
        # The drift correction's per-slot gain and absorptance offset
        # (correct_concentration_drift, fratini14), keyed by the gas column:
        # drift_gain_CO2_MOLE_FRACTION@B -> CO2_DRIFT_GAIN, drift_a0_... ->
        # CO2_DRIFT_OFFSET. They used to stay under their internal names,
        # which no schema listed (REPORT-001, finding 6).
        if str(key).startswith(("drift_gain_", "drift_a0_")):
            _drift, what, raw_var = str(key).split("_", 2)
            species, _ = parse_species_form(raw_var.split("@", 1)[0])
            if species:
                out[f"{species}_DRIFT_{'GAIN' if what == 'gain' else 'OFFSET'}"] = val
            continue
        if key == "nrex.wd_filter":
            out["WD_FILTER_NREX"] = val
            continue
        if key == "wind_direction":
            out["WD"] = val
            continue
        if key == "rotation.double.theta":
            out["ROTATION_DOUBLE_THETA"] = val
            continue
        if key == "rotation.double.phi":
            out["ROTATION_DOUBLE_PHI"] = val
            continue
        if key.startswith("rotation.planar_fit."):
            out["ROTATION_PLANAR_FIT_" + key.rsplit(".", 1)[1].upper()] = val
            continue
        # Run-level method strings, emitted verbatim (TIMELAG_DETECTION_METHOD
        # matches EP's FLUXNET column name; T_SONIC_SOURCE is FluxIT's).
        if key in ("TIMELAG_DETECTION_METHOD", "T_SONIC_SOURCE"):
            out[key] = val
            continue
        # TIMELAG_{ACTUAL|APPLIED|NOMINAL|MIN|MAX|METHOD}_{VAR@handle}
        # → {SPECIES}_TLAG_{ACTUAL|USED|NOMINAL|MIN|MAX} + {SPECIES}_TLAG_DEF
        if key.startswith("TIMELAG_"):
            parts = key.split("_", 2)  # TIMELAG, type, col
            if len(parts) == 3:
                tlag_type = parts[1]
                raw_var = parts[2].split("@", 1)[0]
                species, _ = parse_species_form(raw_var)
                var = species if species else raw_var
                tlag_map = {
                    "ACTUAL": "TLAG_ACTUAL",
                    "APPLIED": "TLAG_USED",
                    "NOMINAL": "TLAG_NOMINAL",
                    "MIN": "TLAG_MIN",
                    "MAX": "TLAG_MAX",
                }
                if tlag_type in tlag_map:
                    out[f"{var}_{tlag_map[tlag_type]}"] = val
                elif tlag_type == "METHOD":
                    # TLAG_DEF: EddyPro's flag -- maximisation failed and the
                    # fallback lag was used (the nominal under covmax, the
                    # assessed median under `optimized`). TLAG_METHOD: how
                    # the lag was decided, which decides the consistent
                    # spectral TF (docs/design/cospectral-tf-and-timelag.md).
                    out[f"{var}_TLAG_DEF"] = (
                        1 if val in ("default", "optimized_default") else 0)
                    out[f"{var}_TLAG_METHOD"] = str(val)
                elif tlag_type == "CLASS":
                    out[f"{var}_TLAG_CLASS"] = str(val)
                elif tlag_type == "DECISION":
                    # found, or why and from where the fallback came
                    # (compensate_timelag._decision_label): what tells a
                    # measured TLAG_ACTUAL from a window edge or a fallback.
                    out[f"{var}_TLAG_DECISION"] = str(val)
                elif tlag_type == "DONOR":
                    donor_species, _ = parse_species_form(str(val).split("@", 1)[0])
                    out[f"{var}_TLAG_DONOR"] = donor_species or str(val)
            continue
        # nrex.{stage}.{VAR@handle} → {VAR}_{STAGE}_NREX
        # Gas variables use species short name (CO2, H2O, CH4, N2O)
        if key.startswith("nrex."):
            parts = key.split(".", 2)
            if len(parts) == 3:
                stage = parts[1].upper()
                raw_var = parts[2].split("@", 1)[0]
                species, _ = parse_species_form(raw_var)
                var = species if species else raw_var
                out[f"{var}_{stage}_NREX"] = val
            continue

        base, suffix = _parse_metric_key(str(key))
        if suffix:
            base_out = _map_output_base(base)
            if suffix == "mean":
                out[base_out] = val
            elif suffix == "std":
                out[f"{base_out}_SIGMA"] = val
            else:
                out[f"{base_out}_{suffix.upper()}"] = val
            continue

        if "_" not in str(key) and "." not in str(key):
            out[_map_output_base(str(key))] = val
            continue

        out[str(key)] = val
    return out


def _wrap_stat_value(val, unit: str | None, ureg):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if ureg and unit:
        try:
            return ureg.Quantity(float(val), unit)
        except Exception:
            return val
    return val


def _rebuild_aggregates_from_reuse(cfg: dict, metrics: dict, cache_payload: dict | None = None) -> Aggregates:
    res = Aggregates()
    # ``metrics`` is now only a legacy fallback for caches with no JSON
    # payload; the normal path passes an empty dict and everything comes from
    # ``cache_payload``. Returning early on empty metrics would discard it.
    if not metrics and not cache_payload:
        return res

    try:
        ureg = _build_unit_registry(cfg, cfg.get("__ini_path__", ""))
    except Exception:
        ureg = None

    profile_units = get_profile_units("SI")
    suffix_map = {
        "std": "STD",
        "min": "MIN",
        "max": "MAX",
        "count": "COUNT",
        "missing": "MISSING",
    }

    # Rebuild per-SA structure from cache
    sa_data = (cache_payload or {}).get("sa", {}) if isinstance(cache_payload, dict) else {}
    if not sa_data and isinstance(cache_payload, dict):
        # Legacy v1 cache: st/cv at top level — wrap in a single SA "A"
        if "st" in cache_payload or "cv" in cache_payload:
            sa_data = {"A": cache_payload}

    # Build st from metrics (shared across all SAs for now)
    st: dict = {}
    for key, val in metrics.items():
        if not isinstance(key, str):
            continue
        base, suffix = _parse_metric_key(key)
        # None or "mean" → mean value (bare name in new FLUXNET convention)
        if suffix not in {None, "mean", "std", "min", "max", "count", "missing"}:
            continue
        unit = profile_units.get(get_var_type(column_base(base)))
        st_key = base if suffix in {None, "mean"} else f"{base}_{suffix_map[suffix]}"
        if suffix in {"count", "missing"}:
            st[st_key] = _wrap_stat_value(val, "dimensionless", ureg)
        else:
            st[st_key] = _wrap_stat_value(val, unit, ureg)

    if ureg is not None:
        sa_data = {sa_id: _deserialize_reuse_payload(sa_cache, ureg)
                   for sa_id, sa_cache in sa_data.items()}
    for sa_id, sa_cache in sa_data.items():
        sa_res = SonicResults(anemometer_id=sa_id)
        sa_res.raw = sa_cache.get("raw") or {}
        sa_res.st = sa_cache.get("st") or dict(st)
        sa_res.cv = sa_cache.get("cv") or {}
        # Absent in v2 caches; a slot restored from one has no wind direction
        # until it is re-onboarded. Nothing else in tu is raw-phase-only.
        sa_res.tu = sa_cache.get("tu") or {}
        sa_res.gas_lost = {str(k): str(v) for k, v in (sa_cache.get("gas_lost") or {}).items()}
        res.sa[sa_id] = sa_res

    # Fallback: if no SA data in cache, create a single SA with the rebuilt st
    if not res.sa:
        sa_res = SonicResults(anemometer_id="A")
        sa_res.st = st
        res.sa["A"] = sa_res

    return res




def load_reuse_cache(cfg: dict, slots: list, store_dir: pathlib.Path | None,
                     identity) -> dict[int, dict]:
    """The cached raw-phase statistics this run may reuse, by slot timestamp.

    Reuse is opt-in: ``reuse.prior_results_folder`` names a cache root (or a
    prior run's output folder), or ``reuse.enabled`` reads the root this run
    writes to (``fluxit.reuse.read_root``). Under the root, the folder of this
    run's cache identity is the only one read: compatibility is equality of
    the identity, never a score over settings. In it, an entry is kept when
    it carries a fingerprint and, for a store slot (whose fingerprint
    ``main`` computed), the same one; a raw-file slot's is compared in
    ``slot_task``, where the file is hashed.

    A cache written before the identity existed (entries straight under
    ``reuse_cache``, before 2026-10-19) is refused as stale with one warning
    per run; a root holding caches of other identities says, once, which
    parts differ (``reuse.explain_mismatch``). A run from a store reads the
    store's cache and no other (fluxit-122): a ``reuse.prior_results_folder``
    it names is said to be ignored.
    """
    from fluxit import reuse

    root = reuse.read_root(cfg, store_dir)
    if root is None:
        return {}
    ignored = reuse.ignored_prior_folder(cfg, store_dir)
    if ignored is not None:
        logger.warning(
            "reuse.prior_results_folder (%s) is ignored for a run from a store: "
            "every run of the store writes its results to %s and reads them "
            "there. Set [reuse] enabled = true instead.", ignored, root)
    pinned = str(cfg.get("reuse.identity") or "").strip()
    if pinned and pinned != identity.hex:
        logger.warning(
            "reuse.identity pins %s but this run's cache identity is %s: nothing "
            "is reused. The pin is a guard, not a selection; drop it or run with "
            "the settings it was written under.", pinned, identity.hex)
        return {}
    if not root.exists():
        logger.warning("Reuse folder does not exist: %s", root)
        return {}

    folder = next((f for f in reuse.candidate_folders(root, identity) if f.is_dir()), None)
    if folder is None:
        if reuse.is_legacy_cache(root):
            logger.warning(
                "The cache under %s predates the cache identity (written before "
                "2026-10-19): it is refused as stale and nothing is reused. This "
                "run writes a cache of identity %s under %s.",
                root, identity.hex, cfg.get("_reuse_write_dir"))
        else:
            others = reuse.other_identities(root, identity)
            if others:
                logger.info(
                    "No cache of this run's identity %s under %s; %d other "
                    "cache(s) there: %s.", identity.hex, root, len(others),
                    "; ".join(f"{o.get('identity')} ({reuse.explain_mismatch(identity, o)})"
                              for o in others[:3]))
            else:
                logger.info("No cache under %s for identity %s.", root, identity.hex)
        return {}

    reuse_cache, unverifiable, changed = _match_reuse_entries(folder, identity, slots)
    if unverifiable:
        logger.warning(
            "%d entry(ies) in %s carry no fingerprint of this cache's identity "
            "(another version or identity); they are not reused.", unverifiable, folder)
    if changed:
        logger.info(
            "%d cached slot(s) in %s were computed from other data than the "
            "store now holds for the slot (its source file or resolved metadata "
            "changed since); they are reprocessed.", changed, folder)
    logger.info("Loaded %d cached slot(s) from %s for reuse", len(reuse_cache), folder)
    return reuse_cache


def _match_reuse_entries(folder: pathlib.Path, identity, slots: list
                         ) -> tuple[dict[int, dict], int, int]:
    """The entries of the cache ``folder`` a run of ``slots`` reuses, by slot
    timestamp, with the count of entries of another version or identity or
    without a fingerprint (``unverifiable``) and of entries whose store slot's
    fingerprint moved (``changed``): ``(kept, unverifiable, changed)``. A
    slot without a fingerprint (a raw file, hashed in ``slot_task``) keeps
    its entry here."""
    from fluxit import reuse

    by_slot = {s.timestamp: s for s in slots}
    reuse_cache: dict[int, dict] = {}
    unverifiable = 0    # entries of another version, or without a fingerprint
    changed = 0         # store slots whose fingerprint moved
    for ts, payload in _load_reuse_cache_files(folder).items():
        if int(payload.get("version") or 0) < reuse.CACHE_VERSION                 or payload.get("identity") != identity.hex or not payload.get("fingerprint"):
            unverifiable += 1
            continue
        slot = by_slot.get(ts)
        if slot is None:
            continue
        if slot.fingerprint is not None and payload["fingerprint"] != slot.fingerprint:
            changed += 1
            logger.debug("Slot %s: cached statistics are for other data (cache %s, "
                         "now %s); reprocessing.", slot.ts_label,
                         payload["fingerprint"][:12], slot.fingerprint[:12])
            continue
        reuse_cache[ts] = {"cache": payload, "fingerprint": payload["fingerprint"],
                           "source_kind": payload.get("source_kind")}
    return reuse_cache, unverifiable, changed


#: Every kind of day verdict a slot can carry: ``_reuse_day_verdicts`` of
#: it is not None exactly when the project's reuse fingerprint carries one.
_ANY_DAY_VERDICTS = {"ta": {"-": "-"}, "rh": {"-": "-"}, "pa": {"-": "-"}}


def reuse_status(cfg, store_dir):
    """What the store's cache holds for a run of this project from the store
    (``assess_api.reuse_status``, fluxit-122), as a
    :class:`fluxit.reuse.ReuseStatus`. The slots are the ones the run
    processes (the store's, over the project's period and averaging
    period), each with the fingerprint ``main`` gives it -- the cache
    identity, the slot's reduction fingerprint as the store stands now, its
    resolved metadata and, where the raw phase reads them, its day verdicts
    -- and an entry counts where ``load_reuse_cache`` would keep it. The
    cache read is ``<store>/ec/cache/<identity>`` whether or not the project
    has reuse on (``enabled`` says that); ``reason`` says why none is
    reusable, naming the parts of the other caches' identities that differ
    (``reuse.explain_mismatch``). It counts for ``fluxit run``: with the
    reduction missing or out of date and an assessment the store chooses
    in the raw phase (:func:`_store_chosen_raw_phase_kinds`), which the
    run's reduce fits again, it counts none and says the reduction comes
    first (fluxit-184). Reads only; writes nothing."""
    from fluxit import reuse
    from fluxit.reduce import _slot_fingerprints
    from fluxit.steps.raw.correct_anemometer_tilt import name_default_tilt
    from fluxit.timeline import build_timeline_from_store

    store_dir = pathlib.Path(store_dir)
    store = Store.open(store_dir)
    # The tilt a project that names none runs, as ``main`` resolves it
    # (fluxit-209): it is in the cache identity and decides whether the
    # planar-fit assessment is in the slot fingerprint.
    reduced = (store.reduction_dir_for(slot_seconds_of(cfg)) / "summary.parquet").exists()
    name_default_tilt(cfg, None if reduced else "no reduction", quiet=True)
    identity = reuse.cache_identity(cfg)
    root = reuse.write_root(cfg, store_dir)
    folder = identity.folder(root)
    md_source = SlotMetadata.from_store(store)
    syscfg = SysCfg(input_dir=store_dir, output_path=store_dir / "reuse_status",
                    slot_seconds=slot_seconds_of(cfg), store_dir=store_dir, cfg=cfg,
                    input_timezone=cfg.get("time.input_timezone"))
    timeline = build_timeline_from_store(syscfg, md_source)
    slot_identities = _slot_fingerprints(store, build_reduction_cfg(cfg))
    for s in timeline:
        s.identity = slot_identities.get(s.timestamp)
    slots = [s for s in timeline if s.identity]     # the slots that hold data

    def status(reusable: int, reason: str) -> reuse.ReuseStatus:
        return reuse.ReuseStatus(
            identity=identity.hex, cache_dir=str(folder), reusable=reusable,
            total=len(slots), enabled=reuse.read_root(cfg, store_dir) is not None,
            reason=reason)

    if not slots:
        return status(0, "The store holds no data in the project's period.")
    pinned = str(cfg.get("reuse.identity") or "").strip()
    if pinned and pinned != identity.hex:
        return status(0, f"The project pins reuse.identity {pinned}, but its settings give "
                         f"the identity {identity.hex}: a run reuses nothing while the "
                         "pin stands.")
    if not folder.is_dir():
        others = reuse.other_identities(root, identity)
        if others:
            return status(0, (
                f"The store's cache holds the results of {len(others)} other "
                "configuration(s) of the raw phase and none of this project's. "
                "What differs: " + "; ".join(
                    f"{o.get('identity')}: {reuse.explain_mismatch(identity, o)}"
                    for o in others[:3]) + "."))
        if reuse.is_legacy_cache(root):
            return status(0, "The store's cache predates the cache identity (written "
                             "before 2026-10-19) and is not reused.")
        return status(0, "No run has left results in the store's cache yet.")
    # A reduction that is missing or out of date comes first in a run, and
    # every reduce fits the station's default assessments again from it
    # (fluxit-164): counted against today's default, the slots would be a
    # promise the run does not keep (fluxit-184).
    refit = _store_chosen_raw_phase_kinds(cfg)
    if refit:
        from fluxit.reduce import reduction_status
        reduction = reduction_status(store, cfg)
        if not reduction.current:
            return status(0, (
                f"The store's reduction comes first ({reduction.reason}): a run makes it "
                f"and fits the station's default {' and '.join(refit)} assessment again "
                "from it, so which of the cached slots it reuses is known only after "
                "the reduction."))
    # The assessments the raw phase would apply, chosen as main chooses them
    # and fitting nothing (fluxit-181), on a copy: the choice sets name keys.
    run_cfg = cfg.copy()
    try:
        _chosen, pending = _choose_assessments(run_cfg, syscfg, dry=True)
    except ValueError as exc:
        return status(0, f"A run of this project stops before its slots: {exc}")
    if pending is not None and (pending != "spectral"
                                or "planar_fit" in _raw_phase_assessment_files(run_cfg)):
        return status(0, (
            f"A run of this project fits its own {_ASSESSMENT_WORDS[pending][0]} assessment "
            "first (no saved one serves its settings on this reduction): which of the "
            "store's cached slots it reuses is known only once that assessment is made."))
    run_cfg["_reuse_assessments"] = reuse.assessments_signature(
        _raw_phase_assessment_files(run_cfg))
    # Over the whole timeline, as main judges them (the record's first offset).
    air_checks = (_air_checks_by_slot(cfg, store_dir, md_source, timeline)
                  if _reuse_day_verdicts(cfg, _ANY_DAY_VERDICTS) else {})
    _stamp_slot_fingerprints(run_cfg, slots, md_source, identity.hex, air_checks)
    kept, unverifiable, changed = _match_reuse_entries(folder, identity, slots)
    by_slot = {s.timestamp: s for s in slots}
    reusable = sum(1 for ts in kept if by_slot[ts].fingerprint is not None)
    if reusable:
        return status(reusable, "")
    if changed:
        return status(0, (
            f"The store's cache holds {changed} slot(s) of this project's raw-phase "
            "settings, all computed from other data than the store now holds for "
            "them: a source file, the slot's metadata or the reduction changed "
            "since, or a day verdict or the time-lag or planar-fit assessment the "
            "raw phase reads."))
    if unverifiable:
        return status(0, (
            f"The store's cache holds {unverifiable} entry(ies) under this project's "
            "identity written by an older version of FluxIT, which are not reused."))
    return status(0, "The store's cache of this project's raw-phase settings holds no "
                     "slot of the project's period.")


def _slot_identity(slot: Slot) -> str | None:
    """What the slot's data is, for the reuse cache: a store slot's reduction
    fingerprint (stamped on the slot by ``main``), a raw file's hash."""
    if slot.source == SlotSource.STORE:
        return slot.identity
    if slot.file_path is not None:
        return fast_file_hash(slot.file_path)
    return None


def _slot_current_fingerprint(cfg: dict, slot: Slot) -> str | None:
    """The fingerprint an entry must carry for this slot: stamped by ``main``
    for a store slot, computed here for a raw-file slot (its file's hash,
    one read, taken only when there is an entry to check)."""
    if slot.fingerprint is not None:
        return slot.fingerprint
    return _computed_fingerprint(cfg, _slot_identity(slot), slot.md_signature)


def _computed_fingerprint(cfg, source_identity: str | None,
                          md_signature: str | None) -> str | None:
    """A raw-file slot's reuse fingerprint, in the worker: the cache
    identity, the file's hash, the slot's metadata, its day verdicts where
    the raw phase reads them, and the content of the assessments it reads
    (``_reuse_assessments``, which ``main`` stamps)."""
    from fluxit import reuse
    return reuse.with_assessments(
        reuse.with_day_verdicts(
            reuse.slot_fingerprint(cfg.get("_reuse_identity") or "",
                                   source_identity, md_signature),
            _reuse_day_verdicts(cfg, _cfg_air_checks(cfg))),
        cfg.get("_reuse_assessments"))


def _raw_phase_assessment_files(cfg) -> dict:
    """The assessment files this configuration's raw phase reads, by kind:
    the time-lag assessment under an optimized time lag, the planar fit
    under a planar-fit tilt correction -- located by the steps' own readers
    (``timelag_io.timelag_assessment_path``,
    ``correct_anemometer_tilt._planar_fit_path``), so each is the file the
    step opens; None for one with no store to be in. The spectral
    assessment is not among them: the spectral correction is a flux-phase
    step, which a reused slot runs again (fluxit-181). Read after the run
    has chosen its objects (``_pipeline_assessment`` points the pipeline's
    name keys at them)."""
    from fluxit.steps.flux.planar_fit_io import PLANAR_FIT_METHODS
    from fluxit.steps.flux.timelag_io import OPTIMIZED_METHODS, timelag_assessment_path
    from fluxit.steps.raw.correct_anemometer_tilt import _planar_fit_path

    files: dict = {}
    if timelag_method(cfg) in OPTIMIZED_METHODS:
        try:
            files["timelag"] = timelag_assessment_path(cfg)
        except ValueError:
            files["timelag"] = None
    if str(cfg.get("raw.correct_anemometer_tilt") or _D_TILT).lower() in PLANAR_FIT_METHODS:
        try:
            files["planar_fit"] = _planar_fit_path(cfg)
        except FileNotFoundError:
            files["planar_fit"] = None
    return files


def _store_chosen_raw_phase_kinds(cfg) -> list[str]:
    """The assessments the raw phase reads that the store chooses, in words
    (``time-lag``, ``planar-fit``): those the project neither names
    (``assessment_named_by``) nor gives as a file of its own
    (:data:`_ASSESSMENT_FILE_KEYS`). Such a one is the station's default or
    an object an earlier run fitted on this reduction, and a reduction made
    again replaces it; a named one or a file stays as it is. The kinds are
    :func:`_raw_phase_assessment_files`', read from the methods alone: no
    object has been chosen yet."""
    from fluxit.steps.flux.planar_fit_io import PLANAR_FIT_METHODS
    from fluxit.steps.flux.timelag_io import OPTIMIZED_METHODS

    kinds = []
    if timelag_method(cfg) in OPTIMIZED_METHODS:
        kinds.append("timelag")
    if str(cfg.get("raw.correct_anemometer_tilt") or _D_TILT).lower() in PLANAR_FIT_METHODS:
        kinds.append("planar_fit")
    return [_ASSESSMENT_WORDS[kind][0] for kind in kinds
            if not cfg.get(_ASSESSMENT_FILE_KEYS[kind]) and not assessment_named_by(cfg, kind)]


def _stamp_slot_fingerprints(cfg, slots, md_source, identity_hex: str,
                             air_checks: dict[int, dict]) -> None:
    """Stamp each slot's resolved-metadata signature and, for a store slot,
    its reuse fingerprint: the cache identity, the slot's reduction
    fingerprint, its metadata, with the drift correction on its day
    verdicts (``air_checks``, by slot start), and the content of the
    assessments the raw phase reads (``_reuse_assessments``). A raw-file
    slot's fingerprint waits for its file's hash in ``slot_task``."""
    from fluxit import reuse
    assessments = cfg.get("_reuse_assessments")
    for s in slots:
        s.md_signature = reuse.metadata_signature(slot_metadata_at(md_source, s.timestamp)[0])
        if s.source == SlotSource.STORE:
            s.fingerprint = reuse.with_assessments(
                reuse.with_day_verdicts(
                    reuse.slot_fingerprint(identity_hex, s.identity, s.md_signature),
                    _reuse_day_verdicts(cfg, air_checks.get(int(s.timestamp)))),
                assessments)


def _cfg_air_checks(cfg) -> dict | None:
    from fluxit.plausibility import SLOT_AIR_CHECKS
    checks = cfg.get(SLOT_AIR_CHECKS) if cfg else None
    return checks if isinstance(checks, dict) else None


def _reuse_day_verdicts(cfg, checks: dict | None) -> dict | None:
    """The slot's day verdicts as the reuse fingerprint carries them: only
    when the drift correction is on, the one raw step that reads them
    (its ambient TA, task 086); otherwise None and the fingerprint is the
    data's and the metadata's alone. The biomet RH's failed days (task 090)
    are carried also where the time lag classes the slot by its RH
    (``optimized``), the other raw step that reads them, and so is the
    run's barometer verdict, whose pressure that RH now takes (task 092)."""
    method = str(cfg.get("raw.correct_concentration_drift") or _D_DRIFT).lower()
    if method not in {"none", "off", "skip", ""}:
        return checks or None
    from fluxit.steps.flux.timelag_io import OPTIMIZED_METHODS
    if checks and timelag_method(cfg) in OPTIMIZED_METHODS:
        kept = {k: checks[k] for k in ("rh", "pa") if checks.get(k)}
        return kept or None
    return None


def _reuse_entry_is_for_this_data(cfg: dict, slot: Slot, entry: dict) -> bool:
    """Whether a cache entry was computed from the data the slot reads now,
    under this run's cache identity: its fingerprint equals the slot's.

    Made here for raw-file slots and repeated for store slots, so that
    ``slot_task`` never reuses an entry on the strength of who built the
    cache dict.
    """
    recorded = entry.get("fingerprint") if isinstance(entry, dict) else None
    current = _slot_current_fingerprint(cfg, slot)
    if recorded and current and recorded == current:
        return True
    logger.info(
        "Slot %s: cached statistics are for other data (%s fingerprint %s, now %s); "
        "reprocessing.", slot.ts_label,
        (entry.get("source_kind") if isinstance(entry, dict) else None) or "slot",
        (recorded or "none")[:12], (current or "none")[:12])
    return False


def _load_from_reuse(cfg, md, slot, reuse_cache) -> Aggregates:
    """Rebuild the raw-phase aggregates for one slot from the reuse cache."""
    # Slot identity must be stamped on ``md`` here exactly as ``_load_from_store``
    # and ``_load_from_raw`` do. Downstream steps read the slot timestamp off
    # ``md``, not off ``slot``: ``_get_fratini_fc`` resolves the month class for
    # every NON-sorbing gas through ``_slot_utc_timestamp(md)``, so without these
    # keys it returned None and the CO2/CH4/N2O cut-off silently fell through
    # (``fc is None -> continue``), leaving those species with no spectral
    # correction factor at all. Sorbing H2O was unaffected because its fc is
    # keyed off RH, not off the timestamp — which is why the defect presented as
    # "FC_SCF missing, every other flux corrected normally".
    md["_slot_epoch_utc"] = slot.timestamp
    md["_slot_label_local"] = slot.ts_label
    md["_slot_minutes"] = slot.window_seconds // 60

    entry = reuse_cache[slot.timestamp]
    cache_payload = entry.get("cache") if isinstance(entry, dict) else None

    # Reconstruct the raw-phase aggregates from the JSON cache ALONE.
    #
    # The cache is written by ``_write_reuse_cache`` straight off ``res``, so
    # it holds internal keys and canonical SI magnitudes at full float
    # precision (json round-trips a Python float exactly). That makes it the
    # faithful source.
    #
    # The prior OUTPUT CSV is not. It was renamed to output labels, scaled to
    # output units and written as text, and reconstructing a run from it meant
    # inverting all three -- which did not invert cleanly and produced three
    # distinct classes of corruption: an affine K->degC conversion applied to
    # dispersion statistics (T_SONIC_SIGMA off by exactly +273.15), raw/QC
    # diagnostic columns displaced by the output-label round trip
    # (*_NUM_SPIKES lost; CUSTOM_FILTER_NR / *_SS_TEST appearing where a fresh
    # run emits nothing), and float noise at ~1e-13 from the text round trip.
    # All three disappear once the CSV is not consulted at all.
    fallback_metrics: dict = {}
    if not cache_payload and isinstance(entry, dict) and "data" in entry:
        # Legacy cache with no JSON sidecar: fall back to the prior output row
        # so an old reuse folder still works, at the old fidelity.
        fallback_metrics = _convert_reuse_entry_to_canonical(
            entry, _build_unit_registry(cfg, cfg.get("__ini_path__", "")))
        unrename_map = _build_output_unrename_map(fallback_metrics, md)
        if unrename_map:
            fallback_metrics = _rename_metric_keys(fallback_metrics, unrename_map)
        logger.warning(
            "Reuse cache for %s has no JSON payload; falling back to the prior "
            "output row. Re-run without [reuse] once to write a full cache.",
            slot.ts_label)

    return _rebuild_aggregates_from_reuse(cfg, fallback_metrics, cache_payload)


def _load_from_store(cfg, md, slot, project_id):
    """Load data from parquet store. Returns (d, file_path, file_hash)."""
    from fluxit.io import load_window_from_store
    d = load_window_from_store(slot.store_dir, slot.timestamp,
                               slot.window_seconds, md)
    file_path = f"store:{slot.store_dir.name}"
    md["source_file"] = file_path
    md["_slot_epoch_utc"] = slot.timestamp
    md["_slot_label_local"] = slot.ts_label
    md["_slot_minutes"] = slot.window_seconds // 60
    md["project.id"] = project_id
    return d, file_path, None


def _load_from_raw(cfg, md, md_flat, md_index, slot, project_id):
    """Load data from raw file. Returns (d, file_path, file_hash)."""
    file_hash = fast_file_hash(slot.file_path)
    file_path = str(slot.file_path)

    prof_id = md_flat.get("profile_id") or md_flat.get("metadata.active_profile") \
        or md_flat.get("metadata.defaults.profile_id")
    if not prof_id:
        raise ValueError("No active profile_id in metadata for this timestamp.")
    view = metadata_view(md_flat)
    prof_sec = view["profiles"].get(f"profile.{prof_id}")
    if not prof_sec:
        raise ValueError(f"Profile not found: {prof_id}")
    prof = parse_profile(prof_sec)

    _md_unused, d, orig_cols = load_raw_file_with_profile(slot.file_path, cfg, view, prof)
    d.attrs["_orig_cols"] = orig_cols
    d.attrs["_slot_timestamp"] = slot.timestamp

    md["source_file"] = slot.file_path.name
    md["_slot_epoch_utc"] = slot.timestamp
    md["_slot_label_local"] = slot.ts_label
    md["_slot_minutes"] = cfg["_slot_seconds"] // 60
    md["project.id"] = project_id
    md["source_sha1"] = file_hash

    vids_dict = view["vids"]
    vids_used = prof["vids"]
    harmonize_units_on_ingest_from_metadata(cfg, d, vids_dict, vids_used, ini_path=cfg["__ini_path__"])
    d.attrs["_stat_cols"] = list(d.columns)

    logger.debug("Units at ingest (canonicalized): %s", d.attrs.get("_units_current"))
    return d, file_path, file_hash


def _run_raw_pipeline(cfg, md, d, res, *, hooks: bool = True, observer=None):
    """Raw processing under the project's settings: every step of
    ``raw_pipeline.RAW_PIPELINE`` in order -- the as-measured statistics,
    the drift correction, MF→MR, the diagnostic, wind-direction and
    plausibility screens, despiking, the two QC phases around interpolation
    and the max-missing gate, rotation, detrending, the time lag, the
    random uncertainty and the statistics -- each followed by its hooks:
    the intermediate dump and the Python and R plugins at ``after_<label>``.
    The order, and the reasons for it, are documented on the sequence. The
    reduction runs the same sequence up to its stop point, under the recipe
    (``reduce._run_reduction_pipeline``).

    ``hooks`` False runs no hook (no dump, no plugin): the one-slot trace
    (``fluxit.slot_trace``), which writes nothing. ``observer``, when given,
    has ``before(step, d, res)`` called ahead of each step and
    ``after(step, d, res)`` once the step and its hooks are done; it reads
    and changes nothing."""
    # Which step removed the wind, counted up to the gate; it reads the
    # frame and changes nothing (raw_pipeline.WindLoss).
    loss: raw_pipeline.WindLoss | None = raw_pipeline.WindLoss(d)
    # The same for the sonic temperature, which the gate may exclude while
    # it keeps the wind: the slot then has no air temperature unless biomet
    # gives one, and the downstream reason says which filter took it.
    t_loss: raw_pipeline.WindLoss | None = raw_pipeline.WindLoss(
        d, bases=("T_SONIC",), what="sonic temperature")
    # And for every gas: the gate may blank one while the slot keeps its
    # wind, and its flux is then missing beside H (fluxit-249).
    g_losses: list[raw_pipeline.GasLoss] | None = raw_pipeline.gas_losses(d)
    for step in raw_pipeline.RAW_PIPELINE:
        if observer is not None:
            observer.before(step, d, res)
        if step.terminal:
            cfg, md, res = step.driver(cfg, md, d, res, **step.kwargs)
            if hooks:
                cfg, md, res = run_python_plugins_simple(step.hook, cfg, md, res)
            if observer is not None:
                observer.after(step, d, res)
            continue
        emptied = bool(step.gate and loss is not None and loss.emptied(d))
        t_emptied = bool(step.gate and t_loss is not None and t_loss.emptied(d))
        g_emptied = [g.emptied(d) for g in g_losses] if step.gate and g_losses else []
        cfg, md, d, res = step.driver(cfg, md, d, res, **step.kwargs)
        if step.hooks and hooks:
            dump_intermediate(step.hook, cfg, md, d)
            cfg, md, d, res = run_python_plugins(step.hook, cfg, md, d, res)
            cfg, md, d, res = run_r_plugins(step.hook, cfg, md, d, res)
        if observer is not None:
            observer.after(step, d, res)
        if not step.gate:
            for tally in (loss, t_loss, *(g_losses or ())):
                if tally is not None:
                    tally.after(step.method_key, d)
        if step.gate and d.empty:
            # The steps after the gate do not run: the time lag records
            # not_run for its gases rather than nothing.
            record_timelag_not_run(cfg, d, res)
            # The gate emptied the frame: the slot is skipped, as it was.
            # The frame carries why -- the filter that removed the most wind
            # where one did, else the gate -- so the slot's row counts as
            # skipped in the run's summary rather than as a computed flux.
            # A reason already there is an earlier anemometer's, whose gate
            # emptied the frame this one was handed.
            if not d.attrs.get("_no_flux_reason"):
                reason = loss.reason(emptied, step.gate_reason or step.name) if loss else None
                d.attrs["_no_flux_reason"] = reason or step.gate_reason or step.name
                _log_no_flux(md, d, d.attrs["_no_flux_reason"])
            return cfg, md, d, res
        if step.gate and loss is not None:
            # The gate let the slot through (raw.max_missing_percent at 100,
            # say): a wind component the filters emptied still means no
            # flux, and this anemometer says why.
            reason = loss.reason(emptied) if emptied else None
            if reason:
                d.attrs.setdefault("_wind_lost", {})[d.attrs.get("sa_handle")] = reason
                _log_no_flux(md, d, reason)
            loss = None
        if step.gate and t_loss is not None:
            # Recorded, not logged: biomet air temperature may still give
            # the slot its fluxes. The downstream reason uses it when none.
            if t_loss.emptied(d):
                excluded = f"{t_loss.what} excluded by {step.method_key}"
                reason = t_loss.reason(t_emptied, None if t_emptied else excluded)
                d.attrs.setdefault("_temperature_lost", {})[d.attrs.get("sa_handle")] = (
                    reason or excluded)
            t_loss = None
        if step.gate and g_losses is not None:
            # Recorded on the anemometer's results: the gas's flux is then
            # missing beside H, and its reason column says why.
            for g, was_emptied in zip(g_losses, g_emptied, strict=True):
                if g.column is None or not g.emptied(d):
                    continue
                excluded = f"{g.what} excluded by {step.method_key}"
                reason = g.reason(was_emptied, None if was_emptied else excluded)
                res.gas_lost[g.column] = reason or excluded
            g_losses = None
    return cfg, md, d, res


def _log_no_flux(md, d, reason: str) -> None:
    """One line per slot whose raw phase left no wind, with the reason."""
    logger.info("Slot %s, anemometer %s: no flux, %s.",
                md.get("_slot_label_local") or md.get("source_file") or "?",
                d.attrs.get("sa_handle") or "?", reason)


def _slot_no_flux_reason(d, sa_ids) -> str | None:
    """The slot's ``no_flux_reason`` after the per-anemometer raw phase: a
    gate's (``_no_flux_reason``), else the first anemometer's when every
    anemometer's wind was emptied (``_wind_lost``) -- one that kept its
    wind computes a flux."""
    reason = d.attrs.get("_no_flux_reason")
    if reason:
        return reason
    return _every_sonic_lost(d.attrs.get("_wind_lost"), sa_ids)


def _every_sonic_lost(lost: dict | None, sa_ids) -> str | None:
    """The first anemometer's entry of ``lost`` when every anemometer has
    one, else ``None``."""
    lost = lost or {}
    sa_ids = list(sa_ids)
    if sa_ids and all(lost.get(sa) for sa in sa_ids):
        return lost[sa_ids[0]]
    return None


#: The ``no_flux_reason`` of a slot that kept its wind through the raw phase
#: and still has no finite flux, by cause, in the order they are looked for
#: (``_downstream_no_flux_reason``). The sonic temperature's own reason
#: (``WindLoss`` on T_SONIC: "sonic temperature excluded by
#: raw.max_missing_percent; most removed by raw.<filter> (x% of records)")
#: replaces the air-temperature one where the raw phase recorded it.
NO_FLUX_NO_WIND_COVARIANCE = "wind covariances missing"
NO_FLUX_NO_AIR_TEMPERATURE = "air temperature missing"
NO_FLUX_NOT_FINITE = "no flux finite after the flux computation"


def _finite(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        f = float(getattr(val, "magnitude", val))
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(f))


def _slot_has_flux(agg: Aggregates) -> bool:
    """Whether any anemometer of the slot has a finite flux in the output:
    H, a gas's flux (FC, FH2O, ...; LE is FH2O's) or TAU, read as
    ``_flatten_aggregates`` reads them."""
    for sa_res in (agg.sa or {}).values():
        fx = sa_res.fx or {}
        for group in ("energy", "matter"):
            for entry in (fx.get(group) or {}).values():
                if isinstance(entry, dict) and _finite(_final_fx_value(entry)):
                    return True
        raw_tu = (sa_res.tu or {}).get("raw")
        if isinstance(raw_tu, dict) and _finite(raw_tu.get("tau")):
            return True
    return False


def _downstream_no_flux_reason(agg: Aggregates, temperature_lost: str | None) -> str:
    """Why a slot that kept its wind through the raw phase has no finite
    flux: no finite covariance with w (the flux equations have nothing to
    scale), else no air temperature (no air density, so no flux of any
    kind) -- worded by the raw phase's sonic-temperature tally where it
    recorded one -- else the flux computation itself left every flux not
    finite."""
    from fluxit.steps.flux.fluxes import _find_w_key
    sonics = list((agg.sa or {}).values())

    def _has_w_cov(sa_res) -> bool:
        cv = sa_res.cv or {}
        w_key = _find_w_key(cv, getattr(sa_res, "anemometer_id", "") or "")
        row = cv.get(w_key) if w_key else None
        return isinstance(row, dict) and any(
            _finite(v) for k, v in row.items() if k != w_key)

    if not any(_has_w_cov(r) for r in sonics):
        return NO_FLUX_NO_WIND_COVARIANCE
    if not any(_finite((r.td or {}).get("TA")) for r in sonics):
        return temperature_lost or NO_FLUX_NO_AIR_TEMPERATURE
    return NO_FLUX_NOT_FINITE

def _set_science_variables(cfg, hf_schema, md_source, left_out) -> None:
    """Put the run's science variables in ``cfg``, once, before any slot
    (fluxit-219): the steps that look a variable's statistics up by name
    (thermodynamics' gas means, ``_run_downstream``) are handed this list
    and read those names and no other key. A store run's are the store's
    columns (``hf_schema``); a store-less run (``hf_schema`` None) knows its
    columns only file by file, so it takes every variable its metadata
    declares over the record. ``left_out`` is ``leave_out.resolve``'s answer.

    ``run.main`` and ``slot_trace.trace_slot`` both call this, so a trace
    finds the gases a run finds (fluxit-227: the trace had no list and took
    every slot as dry air)."""
    cfg[leave_out.RUN_SCIENCE_VARIABLES] = leave_out.science_variables(
        hf_schema if hf_schema is not None
        else [v for view in record_views(md_source) for v in _collect_all_vids(view)],
        left_out.hf)


def _run_downstream(cfg, md, agg, slot_ctx):
    """Downstream pipeline: thermo → micromet pass1 → spectral → fluxes → micromet pass2.

    Order matters:

    * ``thermodynamics_driver`` runs FIRST so RH (and TA, PA, RHO_CP, ...)
      are populated in ``res.td`` before any consumer needs them.
    * ``micrometeorology_driver`` pass 1 then uses the humidity-corrected
      ``TA`` from thermo (slightly tighter preliminary z/L than the
      sonic-T-only fallback used previously).
    * ``correct_spectral_attenuations_driver`` consumes z/L. A sorbing
      gas's fc(RH) is looked up at the slot's classing RH
      (``onboard_products.classing_rh``, from ``agg.bm`` and the slot
      statistics), the RH the assessment classed the slot by -- not
      thermodynamics' RH, which is evaluated at TA.
    * ``fluxes_driver`` applies the SCFs and densities.
    * ``micrometeorology_driver`` pass 2 recomputes z/L with the final,
      WPL-corrected H/rho_cp, matching EddyPro's Fluxes23.
    """
    for sa_id, res in agg.sa.items():
        res.scf = {}
        res.scf_path = {}
        res.scf_reason = {}
        res.scf_method = {}
        cfg, md, res = thermodynamics_driver(
            cfg, md, res, bm=agg.bm, primary_h2o_ga=slot_ctx.primary_h2o_ga,
            science_variables=cfg.get(leave_out.RUN_SCIENCE_VARIABLES) or ())
        cfg, md, res = micrometeorology_driver(cfg, md, res, pass_num=1)
        cfg, md, res = correct_spectral_attenuations_driver(cfg, md, res, bm=agg.bm)
        cfg, md, res = fluxes_driver(cfg, md, res, primary_h2o_ga=slot_ctx.primary_h2o_ga)
        cfg, md, res = micrometeorology_driver(cfg, md, res, pass_num=2)
        agg.sa[sa_id] = res
    return cfg, md, agg


# Per-worker copy of the run-constant, read-only state that every slot needs.
# Populated once per pool worker by ``_init_pool_worker`` and read by
# ``slot_task``. See that function's docstring for why this is not passed
# per-submit.
_WORKER_STATE: Dict[str, Any] = {}


def _worker_state(key: str):
    """Read run-constant state cached in this worker by ``_init_pool_worker``.

    Raises rather than returning a silent default: a missing entry means the
    pool was constructed without ``initargs``, and quietly substituting an
    empty ``md_index`` or ``reuse_cache`` would produce wrong output instead of
    an error.
    """
    try:
        return _WORKER_STATE[key]
    except KeyError:
        raise RuntimeError(
            f"slot_task: shared worker state {key!r} is not available. The pool "
            "must be built with initializer=_init_pool_worker and initargs="
            "(md_index, project_id, reuse_cache, biomet), or the value passed "
            "explicitly to slot_task."
        ) from None


# Tasks per worker the dispatch aims for. One task per day leaves workers idle
# whenever the day count is not a multiple of the worker count -- 19 days on
# 8 workers is 3 waves, the last with 3 workers busy (79 % at best) -- and a
# short record or a large pool makes it worse. Splitting days into
# contiguous chunks until there are about this many tasks per worker brings
# the last-wave loss under ~1/(2*TASKS_PER_WORKER) while each task still
# reads a single daily file.
_TASKS_PER_WORKER = 4


def _split_day_groups(day_groups: Dict[str, List[int]],
                      num_workers: int) -> Dict[str, List[int]]:
    """Split each day's slot indices into contiguous chunks so the dispatch
    has at least ``_TASKS_PER_WORKER`` tasks per worker. Chunks never cross
    a day (one daily parquet per task) and keep timestamp order; days are
    left whole when there are already enough of them. Keys are
    ``"<day>#<chunk>"`` and sort in dispatch order."""
    n_slots = sum(len(v) for v in day_groups.values())
    target = max(1, int(num_workers)) * _TASKS_PER_WORKER
    if n_slots == 0 or len(day_groups) >= target:
        return day_groups
    chunk = max(1, -(-n_slots // target))           # ceil
    out: Dict[str, List[int]] = {}
    for d_key in sorted(day_groups):
        idxs = day_groups[d_key]
        for k, start in enumerate(range(0, len(idxs), chunk)):
            out[f"{d_key}#{k:03d}"] = idxs[start:start + chunk]
    return out


def process_day_task(items: list) -> list:
    """Process one day's slots in one worker, in timestamp order.

    ``items`` is a list of ``(slot, cfg)`` pairs; returns their ``ResultRow``s
    aligned one-to-one. Batching the work unit by day means a worker walks a
    single daily parquet front to back — it opens the file once (the handle
    cache in store.py) and, just as importantly, the 8 workers land on 8
    *different* files instead of contending for the same one, which inflated
    per-read latency 7.4× (docs/evidence/2026-09-06-performance-notes.md §2).

    A slot that raises is returned as its usual ``worker_crash`` error row,
    so a poison slot cannot take its day down with it; the orchestrator
    retries failed slots individually, exactly as before. Only a hard worker
    death (segfault, OOM kill) loses the day's future, and the orchestrator
    answers that by re-dispatching the day slot-by-slot.

    Top-level function for ProcessPoolExecutor compatibility.
    """
    rows = []
    for slot, cfg in items:
        try:
            rows.append(slot_task(slot, cfg))
        except Exception:
            rows.append(_crash_row(slot))
        _count_slot_finished()
    return rows


def _count_slot_finished() -> None:
    """One more slot finished in this worker, on the run's shared count
    (``_init_pool_worker``'s ``slots_finished``) that the progress lines
    read while the day batches run (fluxit-208)."""
    counter = _WORKER_STATE.get("slots_finished")
    if counter is not None:
        with counter.get_lock():
            counter.value += 1


def _crash_row(slot: Slot) -> ResultRow:
    """The row of a slot whose worker raised or died."""
    return ResultRow(timestamp=slot.timestamp, ts_label=slot.ts_label, data={},
                     file_path=str(slot.file_path), file_hash=None,
                     status="error", reason="worker_crash")


def _collect_rows(ex, day_futs: dict, slots: list, slot_cfg_for, writer, account,
                  checkpoint, max_retries: int) -> None:
    """Hand every slot's row to the ordered ``writer`` as the pool ``ex``
    returns it: ``day_futs`` maps each submitted :func:`process_day_task`
    future to its slots' indices in ``slots``.

    A failed slot (``status == "error"``) is run again on its own, up to
    ``max_retries`` attempts in all, and written as failed after the last.
    A skipped slot is written at once: "skip" is ``slot_task``'s word for a
    slot the store holds no data for, and another attempt reads the same
    store. Retrying it held the writer at that slot until every day batch
    and two more rounds were done (fluxit-272: Long Soroe "wrote 1156 /
    2928" for most of the run, behind 20230525_0230, a half hour with no raw
    file). ``account(row)`` counts a row as the writer wrote it (failed where
    its output scaling raised); ``checkpoint(rows)`` records the rows the
    writer wrote.

    The day batches and the single-slot retries are waited on together, so
    a retried slot's row reaches the writer as soon as it is back. Waiting
    for every day batch before collecting any retry held the writer at the
    first failed slot until the last day was done."""
    total = len(slots)
    attempts: dict[int, int] = {}
    # A day batch's future maps to its slots' indices, a retry's to its one.
    pending: dict[Any, list[int] | int] = dict(day_futs)
    completed = 0

    # The slots whose rows went to the writer and are not yet counted: a row
    # is counted as the writer wrote it, which may be failed where the slot
    # was not (a row whose output scaling raised, fluxit-285). The writer's
    # placeholders for slots with no file are not counted, as before.
    handed: set[int] = set()

    def counted(rows: list[ResultRow]) -> list[ResultRow]:
        for r in rows:
            if r.timestamp in handed:
                handed.discard(r.timestamp)
                account(r)
        return rows

    def write_or_retry(i: int, row: ResultRow) -> None:
        nonlocal completed
        attempts[i] = attempts.get(i, 0) + 1
        if row.status == "error" and attempts[i] < max_retries:
            pending[ex.submit(slot_task, slots[i], slot_cfg_for(slots[i]))] = i
            return
        handed.add(row.timestamp)
        checkpoint(counted(writer.submit(row)))
        checkpoint(counted(writer.flush_placeholders()))
        completed += 1
        if (completed % 20 == 0) or writer.is_done():
            logger.info("Progress: wrote %d / %d (%.1f%%); buffer=%d",
                        writer.next_idx, total, 100.0 * writer.next_idx / total,
                        len(writer.buffer))

    def rows_of(fut, what: list[int] | int) -> list[tuple[int, ResultRow]]:
        if isinstance(what, int):
            try:
                return [(what, fut.result())]
            except Exception:
                return [(what, _crash_row(slots[what]))]
        try:
            day_rows = fut.result()
        except Exception:
            day_rows = None
        if day_rows is None:
            # The worker died mid-day. Isolate the poison slot by
            # re-dispatching this day at slot granularity.
            return [(i, _crash_row(slots[i])) for i in what]
        return list(zip(what, day_rows))

    while pending:
        # as_completed waits on the futures it was given, so a retry
        # submitted meanwhile starts a new wait that includes it.
        for fut in as_completed(list(pending)):
            waiting = len(pending)
            for i, row in rows_of(fut, pending.pop(fut)):
                write_or_retry(i, row)
            if len(pending) >= waiting:
                break


#: How often, in seconds, the flux calculation says how many slots are
#: finished: by time, so a long record does not flood the log (fluxit-208).
PROGRESS_SECONDS = 2.0


def _say_progress(counter, total: int, slot_seconds: int, stop) -> None:
    """Every :data:`PROGRESS_SECONDS` until ``stop`` (a ``threading.Event``)
    is set, "Progress: computed <done> / <total> half-hours (<pct>%)" when
    the shared ``counter`` moved; once more at the end, at ``total``. Run on
    a thread of the parent while the pool works."""
    unit = _slot_count_words(total, slot_seconds).split(" ", 1)[1]
    said = 0

    def say(done: int) -> None:
        logger.info("Progress: computed %d / %d %s (%.1f%%)", done, total, unit,
                    100.0 * done / total if total else 100.0)

    while not stop.wait(PROGRESS_SECONDS):
        done = min(int(counter.value), total)
        if done != said:
            say(done)
            said = done
    if said != total:
        say(total)


# Tracebacks this process has logged, by exception type and the line that
# raised. A slot failure was logged as its message alone, which hid where it
# came from; now the first failure at each site logs its traceback, and a run
# whose every slot fails the same way logs it once per worker, not per slot.
_LOGGED_SLOT_TRACEBACKS: set[tuple[str, str, int | None]] = set()


def _log_slot_failure(ts_label: str, e: BaseException) -> None:
    frames = traceback.extract_tb(e.__traceback__)
    where = (frames[-1].filename, frames[-1].lineno) if frames else ("", None)
    key = (type(e).__name__, *where)
    first = key not in _LOGGED_SLOT_TRACEBACKS
    _LOGGED_SLOT_TRACEBACKS.add(key)
    logger.error("slot_task failed for %s: %s: %s", ts_label, type(e).__name__, e,
                 exc_info=e if first else None)


def slot_task(slot: Slot,
              cfg: Dict[str, Any],
              md_index: dict | None = None,
              project_id: str | None = None,
              reuse_cache: dict[int, dict] | None = None,
              biomet: "BiometBundle | None" = None) -> ResultRow:
    """Process one slot.

    ``md_index`` / ``project_id`` / ``reuse_cache`` / ``biomet`` are constant
    for the whole run. The pool passes them once per worker via
    ``_init_pool_worker``'s ``initargs`` rather than once per ``submit``, so
    they default to the cached worker state here. Explicit arguments still win,
    which keeps the function directly callable outside a pool.
    """
    if md_index is None:
        md_index = _worker_state("md_index")
    if project_id is None:
        project_id = _worker_state("project_id")
    if reuse_cache is None:
        reuse_cache = _worker_state("reuse_cache")
    if biomet is None:
        biomet = _worker_state("biomet")

    try:
        _configure_log_level(cfg.get("__log_level__", logging.INFO))
        cfg["_slot_timestamp"] = slot.timestamp

        # ── Assemble per-slot metadata and context ──
        md_flat, md, slot_ctx = _slot_md_and_context(md_index, slot, cfg)
        biomet_slot = biomet.by_slot.get(slot.timestamp) if biomet and biomet.enabled else None

        # ── Load data (one of three paths) ──
        agg = Aggregates()
        file_path: str | None = None
        file_hash: str | None = None

        reuse_entry = reuse_cache.get(slot.timestamp)
        if reuse_entry is not None and not _reuse_entry_is_for_this_data(cfg, slot, reuse_entry):
            reuse_entry = None

        no_flux_reason = None
        temperature_lost = None
        if reuse_entry is not None:
            is_reused = True
            # What the raw phase said, as its entry recorded it: the entry is
            # under "cache" (_match_reuse_entries), not the wrapper round it.
            recorded = reuse_entry.get("cache") or {}
            no_flux_reason = recorded.get("no_flux_reason")
            temperature_lost = recorded.get("temperature_lost")
            agg = _load_from_reuse(cfg, md, slot, reuse_cache)
            # The same alias map the non-reuse path derives from the data
            # columns: the profile's VIDs are those columns.
            alias_map = build_alias_map(_collect_all_vids(md))
            # The fresh run's units (its frame's "_units_current") and file,
            # as the entry recorded them: the row is written as that run
            # wrote it (_write_reuse_cache).
            canonical_units = dict(recorded.get("units_current") or {})
            file_path, file_hash = recorded.get("file_path"), recorded.get("file_hash")
            _apply_biomet_means(agg, biomet, biomet_slot, canonical_units)

        else:
            is_reused = False
            cfg, md, fresh = _fresh_raw_phase(cfg, md, md_flat, md_index, slot, project_id,
                                              agg, biomet, biomet_slot)
            if fresh is None:
                logger.warning("Slot %s not in store; skipping.", slot.ts_label)
                return ResultRow(slot.timestamp, slot.ts_label, {},
                                 file_path=None, file_hash=None,
                                 status="skip", reason="not_in_store")
            d, file_path, file_hash = fresh.d, fresh.file_path, fresh.file_hash
            canonical_units = fresh.canonical_units
            no_flux_reason = fresh.no_flux_reason
            temperature_lost = fresh.temperature_lost

        # ── Downstream (always runs: micromet → SCF → TD → fluxes) ──
        cfg, md, agg = _run_downstream(cfg, md, agg, slot_ctx)

        slot_no_flux_reason = _slot_final_no_flux_reason(md, slot, agg, no_flux_reason,
                                                         temperature_lost)

        # ── Flatten and write cache ──
        # ONE flatten for both paths. The reuse path used to build its output
        # by inverting the previous run's output CSV and patching the
        # recomputed downstream over the top; going through the same
        # _flatten_aggregates call as a fresh run is what makes the two agree
        # by construction rather than by coincidence.
        if not is_reused:
            try:
                # The entry records what it was computed from, under which
                # cache identity, so that a later run reuses it only for the
                # same data under the same raw phase.
                if slot.source == SlotSource.STORE:
                    source_identity, source_kind = slot.identity, "fingerprint"
                else:
                    source_identity, source_kind = file_hash, "file_hash"
                fingerprint = slot.fingerprint or _computed_fingerprint(
                    cfg, source_identity, slot.md_signature)
                _write_reuse_cache(cfg, slot.timestamp, agg, fingerprint=fingerprint,
                                   source_identity=source_identity, source_kind=source_kind,
                                   no_flux_reason=no_flux_reason,
                                   temperature_lost=temperature_lost,
                                   units_current=canonical_units,
                                   file_path=file_path, file_hash=file_hash)
            except Exception as e:
                logger.warning("Failed to write reuse cache for %s: %s", slot.ts_label, e)
            alias_map = d.attrs.get("_alias_map", {}) or {}

        out, canonical_units = _slot_output(cfg, md, md_flat, slot, agg, alias_map,
                                            canonical_units, biomet, slot_no_flux_reason)

        return ResultRow(
            timestamp=slot.timestamp,
            ts_label=slot.ts_label,
            data=out,
            file_path=file_path,
            file_hash=file_hash,
            status="ok",
            reason="reused" if is_reused else "processed",
            units_current=canonical_units or None,
            no_flux_reason=slot_no_flux_reason,
        )

    except Exception as e:
        _log_slot_failure(slot.ts_label, e)
        return ResultRow(
            timestamp=slot.timestamp,
            ts_label=slot.ts_label,
            data={},
            file_path=str(slot.file_path) if slot.file_path else None,
            file_hash=None,
            status="error",
            reason=f"{type(e).__name__}: {e}",
            units_current=None,
        )


def _slot_md_and_context(md_index, slot: Slot, cfg):
    """The slot's metadata, flat and assembled, and its context
    (``context.build_slot_context``), with ``md["_slot_ctx"]``, ``md["z"]``
    and ``md["d"]`` set as the steps read them."""
    md_flat, md = slot_metadata_at(md_index, slot.timestamp)
    from fluxit.context import build_slot_context
    slot_ctx = build_slot_context(md, cfg)
    md["_slot_ctx"] = slot_ctx
    md["z"] = slot_ctx.z
    md["d"] = slot_ctx.d
    return md_flat, md, slot_ctx


@dataclass
class _FreshSlot:
    """What the raw phase of a slot read afresh leaves for the rest of
    ``slot_task``: the frame, where it came from, the units of its columns
    (``d.attrs["_units_current"]`` as it stood before the steps), and why
    the raw phase left no flux, if it did."""
    d: pd.DataFrame
    file_path: str | None
    file_hash: str | None
    canonical_units: dict
    no_flux_reason: str | None
    temperature_lost: str | None


def _fresh_raw_phase(cfg, md, md_flat, md_index, slot: Slot, project_id, agg: Aggregates,
                     biomet, biomet_slot, *, hooks: bool = True, observer=None):
    """A slot read afresh -- from the store, or from its raw file -- and
    taken through the raw phase for every anemometer (``_run_raw_pipeline``,
    ``hooks`` and ``observer`` passed on), its biomet means put on ``agg``
    and each anemometer's results in ``agg.sa``. Returns ``(cfg, md,
    fresh)``; ``fresh`` is None where the store does not hold the slot."""
    if slot.source == SlotSource.STORE:
        d, file_path, file_hash = _load_from_store(cfg, md, slot, project_id)
        if d.empty:
            return cfg, md, None
    else:
        d, file_path, file_hash = _load_from_raw(cfg, md, md_flat, md_index, slot, project_id)
    # The science variables the pipeline leaves out go here, where the frame
    # is read, so no step sees them (fluxit.leave_out).
    d = leave_out.drop_columns(d, leave_out.hf_names(cfg))

    alias_map = build_alias_map(d.columns)
    if alias_map:
        d.attrs["_alias_map"] = alias_map
        d.attrs["_alias_reverse"] = build_alias_reverse(d.columns)

    canonical_units = d.attrs.get("_units_current", {})
    _apply_biomet_means(agg, biomet, biomet_slot, canonical_units)
    # The raw steps see the frame, not the aggregates: the timelag
    # step's RH-class choice (`optimized`) reads biomet RH from here.
    d.attrs["_biomet_slot"] = biomet_slot

    sa_index = _build_sa_index(md, d)
    if not sa_index:
        raise ValueError("No sonic anemometer found in metadata/data.")

    # ── Per-SA raw processing loop ──
    for sa_id, sa_info in sa_index.items():
        res = SonicResults(anemometer_id=sa_id)
        _attach_sa_context(d, sa_id, sa_info)
        cfg, md, d, res = _run_raw_pipeline(cfg, md, d, res, hooks=hooks, observer=observer)
        agg.sa[sa_id] = res
    return cfg, md, _FreshSlot(
        d=d, file_path=file_path, file_hash=file_hash, canonical_units=canonical_units,
        no_flux_reason=_slot_no_flux_reason(d, sa_index),
        temperature_lost=_every_sonic_lost(d.attrs.get("_temperature_lost"), sa_index))


def _slot_final_no_flux_reason(md, slot: Slot, agg: Aggregates, no_flux_reason,
                               temperature_lost) -> str | None:
    """The slot's ``no_flux_reason`` once the downstream has run."""
    # A slot that kept its wind may still end with no finite flux (no
    # air temperature, say): it is counted as skipped, with why, like
    # one a raw gate ended. Decided after the downstream on every path,
    # so a reused slot says what a fresh one does.
    slot_no_flux_reason = no_flux_reason
    if slot_no_flux_reason is None and not _slot_has_flux(agg):
        slot_no_flux_reason = _downstream_no_flux_reason(agg, temperature_lost)
        logger.info("Slot %s, anemometer %s: no flux, %s.",
                    md.get("_slot_label_local") or slot.ts_label,
                    next(iter(agg.sa), "?"), slot_no_flux_reason)
    return slot_no_flux_reason


def _slot_output(cfg, md, md_flat, slot: Slot, agg: Aggregates, alias_map, canonical_units,
                 biomet, slot_no_flux_reason) -> tuple[dict, dict]:
    """The slot's output row in canonical units, under its output names --
    the flattened aggregates, renamed, aligned to FLUXNET, with the biomet
    means and the no-flux reason -- and the units of its columns. What the
    writer scales to the output units (``units._scale_metrics_for_output``)
    and writes."""
    out = _flatten_aggregates(agg, alias_map)

    # ── Rename and format output ──
    first_sonic = next(iter(agg.sa), None)
    out = _keep_first_anemometer_sonic(out, first_sonic)
    canonical_units = _keep_first_anemometer_sonic(canonical_units, first_sonic)
    col_map = _build_output_rename_map(out, md)
    if col_map:
        out = _rename_metric_keys(out, col_map)
        canonical_units = _rename_metric_keys(canonical_units, col_map)

    out = _map_output_labels(out)

    # ── EP-FLUXNET column alignment (renames + derived columns) ──
    # See docs/FLUXNET_ALIGNMENT_DEFERRED.md and src/fluxit/output_fluxnet.py
    # for the full list of mappings. Pure post-processing; nothing in
    # the science pipeline depends on it.
    if str(cfg.get("units.output_profile") or _D_PROFILE).upper() == "FLUXNET":
        try:
            utc_offset = _resolve_utc_offset(md_flat, cfg)
            lat = md_flat.get("Site.latitude")
            lon = md_flat.get("Site.longitude")
            fs = _safe_sampling_freq(md_flat)
            rotation_method = str(cfg.get("raw.correct_anemometer_tilt") or "").lower()
            out = apply_fluxnet_aliases(
                out,
                timestamp_utc=int(slot.timestamp),
                slot_seconds=int(cfg.get("_slot_seconds") or 1800),
                utc_offset=utc_offset,
                latitude=float(lat) if lat is not None else None,
                longitude=float(lon) if lon is not None else None,
                sampling_hz=fs,
                rotation_method=rotation_method,
                cfg=cfg,
                md=md,
            )
        except Exception as e:
            # Written without the pass, the row kept its native names under a
            # FLUXNET header: the EC pressure mean stayed "P", FLUXNET's
            # precipitation, and the biomet rain moved aside. The slot fails
            # instead, with this as its reason (fluxit-285).
            raise RuntimeError(
                f"FLUXNET alias pass failed: {type(e).__name__}: {e}") from e

    # The slot's biomet means, under their FLUXNET names, once every EC
    # name is final.
    out = _merge_biomet_into_output(
        out, agg.bm, biomet.units if biomet else None, canonical_units)

    inferred = _infer_canonical_units_from_metrics(out)
    for k, v in inferred.items():
        canonical_units.setdefault(k, v)

    # The row says why it has no flux; empty where it has one. Text, set
    # after the unit inference so no unit is guessed for it.
    out[NO_FLUX_REASON_COLUMN] = slot_no_flux_reason or ""
    return out, canonical_units


@dataclass(frozen=True)
class StorePlan:
    """What ``fluxit run`` decided about the store, before doing anything.

    ``configured``: a store is in play, because ``io.store_dir`` is set or
    because the input is GHG archives, which only the store can read.
    ``needs_store``: something cannot run without it (a store-requiring
    method, or GHG input). ``onboard_now``: ``run`` onboards before
    processing; the onboarding itself is incremental. ``ghg``: the input
    was recognised as GHG archives.
    """
    configured: bool
    needs_store: bool
    onboard_now: bool
    ghg: bool


def raw_input_is_ghg(cfg: dict, syscfg) -> bool:
    """True when the raw input is LI-COR ``.ghg`` archives.

    The file-name template says so when the metadata was scraped from the
    archives; otherwise the raw folder is looked at, because a template can
    be generic. Streaming cannot open an archive, so this decides the
    store.
    """
    tmpl = str(cfg.get("project.file_name_template") or "").strip().lower()
    if tmpl.endswith(".ghg"):
        return True
    if tmpl:
        return False
    sources = sources_of(syscfg)
    if not sources:
        return False
    try:
        return bool(find_source_files(sources, suffix=".ghg"))
    except OSError:
        return False


def plan_store_use(cfg: dict, syscfg, command: str) -> StorePlan:
    """Decide whether the store is in play and whether ``run`` onboards.

    A configured store is used for any method: what the user set up is
    what runs. GHG input forces the store even when none is configured
    (the default location then applies). Onboarding happens whenever a
    store is in play unless ``io.onboard = false``; it is incremental, so
    an up-to-date store costs a hash pass and nothing is rebuilt.
    """
    from fluxit.steps.flux.planar_fit_io import PLANAR_FIT_METHODS

    explicit_store = cfg.get("io.store_dir") is not None
    ghg = raw_input_is_ghg(cfg, syscfg)
    from fluxit.steps.flux.spectral_corrections import uses_in_situ

    tilt_method = str(cfg.get("raw.correct_anemometer_tilt") or _D_TILT).lower()
    needs_store = (uses_in_situ(cfg)
                   or tilt_method in PLANAR_FIT_METHODS
                   or ghg)
    configured = explicit_store or ghg

    onboard_raw = cfg.get("io.onboard")
    onboard_pref = None if onboard_raw is None else flag_on(onboard_raw)
    onboard_now = bool(configured and command == "run" and onboard_pref is not False)
    return StorePlan(configured=configured, needs_store=needs_store,
                     onboard_now=onboard_now, ghg=ghg)


def _require_current_onboarding(store) -> None:
    """Refuse a store onboarded by an older recipe (``store.ONBOARD_RECIPE_VERSION``):
    its slots may sit at the wrong times or hold columns named by the wrong
    profile. Onboarding rebuilds it."""
    from fluxit.store import ONBOARD_RECIPE_VERSION
    found = store.manifest.onboard_recipe
    if found != ONBOARD_RECIPE_VERSION:
        raise StoreRefusal(
            f"The store at {store.root} was onboarded by an older recipe "
            f"({found}; this build is {ONBOARD_RECIPE_VERSION}). Onboard it "
            "again: `fluxit onboard`, or `fluxit run`, which onboards first.")


def _onboard_command(cfg, md_index, syscfg, ini_path, streams=("ec",)):
    """Execute the onboard phase: raw files → store.

    ``streams`` selects which data streams to onboard: ``ec``, ``biomet``, or
    both. The store keeps a subtree per stream, so they are onboarded
    independently and a site can refresh one without touching the other.
    """
    from fluxit.onboard import onboard, rebuild_if_recipe_changed

    streams = list(streams)
    unknown = [s for s in streams if s not in {"ec", "biomet"}]
    if unknown:
        raise SettingRefusal(f"Unknown onboarding stream(s): {unknown}")

    meta_ini = cfg.get("metadata.base_file")
    meta_ini_path = pathlib.Path(meta_ini).resolve() if meta_ini else None
    changes_path_raw = cfg.get("metadata.changes.path")
    changes_path = pathlib.Path(changes_path_raw).resolve() if changes_path_raw else None

    store = Store.open_or_create(
        syscfg.store_dir,
        source_raw_dir=describe_sources(sources_of(syscfg)),
        metadata_ini_path=meta_ini_path,
        changes_path=changes_path,
    )
    # The provenance copies are refreshed every time, not just at creation:
    # a stale copy of the metadata INI is worse than none, because it looks
    # authoritative.
    store.refresh_provenance(meta_ini_path, changes_path)
    # A store from an older onboarding recipe holds slots this build would
    # place or read differently; it is emptied and rebuilt from the raw files.
    # Which files it holds says whether it does, so they are listed then only.
    from fluxit.store import ONBOARD_RECIPE_VERSION
    raw_files = None
    if store.manifest.onboard_recipe != ONBOARD_RECIPE_VERSION:
        raw_files = find_source_files(sources_of(syscfg),
                                      glob_pattern=syscfg.glob_pattern)
    rebuild_if_recipe_changed(store, md_index, raw_files)

    if "ec" in streams:
        onboard(cfg, md_index, syscfg, store)

    if "biomet" in streams:
        from fluxit.onboard_biomet import onboard_biomet
        onboard_biomet(cfg, md_index, syscfg, store)

    logger.info("Onboarding complete. Store at: %s", syscfg.store_dir)
    return store


def _reduce_command(cfg, md_index, syscfg, ini_path):
    """Execute the reduce phase: store → per-slot reduction products."""
    from fluxit.reduce import reduce_store

    if syscfg.store_dir is None:
        raise SettingRefusal("Reduction requires a store. "
                             "Set io.store_dir in the project config.")
    if not (syscfg.store_dir / "manifest.json").exists():
        raise StoreMissing(
            f"No store at {syscfg.store_dir}. Run 'fluxit onboard' first."
        )

    store = Store.open(syscfg.store_dir)
    _require_current_onboarding(store)
    reduce_store(cfg, syscfg, store)
    logger.info("Reduction complete. Products at: %s",
                store.reduction_dir_for(slot_seconds_of(cfg)))
    _log_reduction_air_temperature(store, cfg)
    return store


def _log_reduction_air_temperature(store, cfg) -> None:
    """Say once, after the reduction, where its classing RH took the sonic
    for want of an air temperature (fluxit-177): the whole summary's
    ``rh_ec_ta_source``, so the line describes the station, not only the
    slots this reduce redid."""
    from fluxit.steps.flux.thermodynamics import air_temperature_note
    path = store.reduction_dir_for(slot_seconds_of(cfg)) / "summary.parquet"
    if not path.exists():
        return
    try:
        sources = pd.read_parquet(path, columns=["rh_ec_ta_source"])["rh_ec_ta_source"]
    except (KeyError, ValueError, OSError):
        return
    note = air_temperature_note(sources.tolist(), slot_seconds_of(cfg) / 60)
    if note:
        logger.info("%s", note)


def _reduction_summary_path(store, cfg) -> pathlib.Path:
    """The summary of the reduction over the project's averaging period,
    refused in words when the store holds none for that period."""
    seconds = slot_seconds_of(cfg)
    reduction_dir = store.reduction_dir_for(seconds)
    path = reduction_dir / "summary.parquet"
    if not path.exists():
        raise StoreMissing(
            f"Reduction products not found at {reduction_dir}: the store holds no "
            f"reduction over {seconds / 60:g} minutes yet. Run 'fluxit onboard' "
            "then 'fluxit reduce' (or 'fluxit run') for this project first.")
    return path


# Fields a spectral assessment fills in itself rather than from its settings:
# the sampling frequency from the metadata, the fitting method from tf_source.
_SPECTRAL_ASSESSMENT_DERIVED = ("sampling_frequency", "fitting_method")


def _without_retired_settings(recorded: dict) -> dict:
    """An assessment's recorded settings without the keys a later version
    retired, where they changed nothing. The spectral assessment's
    Mauder-Foken gate (until fluxit-149): its axis and flux map mattered only
    with the gate on, and its class -1 (off) or 2 (every class kept) fitted
    what the quality gate off fits now. An assessment fitted with that gate on
    keeps the key, differs from every setting now, and is fitted again."""
    out = {k: v for k, v in recorded.items()
           if k not in ("mauder_foken_axis", "mauder_foken_m98_flux_map")}
    if out.get("mauder_foken_max_class") in (-1, 2):
        del out["mauder_foken_max_class"]
    return out


def _assessment_rerun(path: pathlib.Path, settings: dict | None,
                      ignore: tuple[str, ...] = (),
                      reduction: dict | None = None) -> str | None:
    """Whether ``run`` must compute the assessment at ``path``: ``"missing"``,
    ``"reduction"``, ``"settings"``, or None when the one there serves.

    An assessment is computed from the reduction under its settings and
    records them as ``config``. ``run`` computes one when there is none, and
    again when this run's ``settings`` differ from the recorded ones; a
    changed knob otherwise never reached the fluxes of a store that already
    held an assessment. ``ignore`` names the fields the assessment fills in
    itself. ``settings`` None checks existence only, for a run that reads its
    assessment from a file of its own.

    ``reduction`` is the store manifest's reduction signature
    (``reduce.reduction_signature``: the recipe and the slot length the
    products were computed under). The spectral assessment
    records the one it read; when the store's differs, or the assessment
    recorded none, it was fitted on spectra the store no longer holds and is
    computed again. A data change alone -- new slots, a re-onboarded file --
    does not change the signature and leaves the assessment to ``fluxit
    assess`` on demand (DESIGN.md, D2). None skips the check, for a store
    whose manifest has no signature yet and for a file of the run's own.
    """
    if not path.exists():
        return "missing"
    if settings is None:
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        recorded = _without_retired_settings(doc.get("config") or {})
    except (OSError, ValueError, AttributeError):
        return "settings"
    if reduction is not None and (doc.get("reduction") or None) != reduction:
        return "reduction"

    def canonical(d: dict):
        kept = {k: v for k, v in d.items() if k not in ignore}
        return json.loads(json.dumps(kept, sort_keys=True, default=str))

    return "settings" if canonical(recorded) != canonical(settings) else None


#: Per kind: the words for it and the ``fluxit assess`` type that makes it.
_ASSESSMENT_WORDS = {"spectral": ("spectral", "spectral-attenuations"),
                     "planar_fit": ("planar-fit", "planar-fit"),
                     "timelag": ("time-lag", "timelag")}

#: A run's phases as its log says them (fluxit-208), one stable form a host
#: reads: ``<phase>...`` (with a count before the dots where there is one)
#: when it starts, ``<phase>: done in <s> s.`` when it ends, and
#: ``<phase>: off (<why>).`` for a phase the pipeline does not run.
_PHASE_WORDS = {"timelag": "Assessing time lags",
                "spectral": "Assessing spectral attenuations",
                "planar_fit": "Fitting the planar-fit planes",
                "fluxes": "Computing fluxes",
                "output": "Writing the output"}


def _say_phase_done(phase: str, started: float) -> None:
    """The line that ends ``phase`` (a :data:`_PHASE_WORDS` key), with its
    time since ``started`` (``time.perf_counter``)."""
    logger.info("%s: done in %.1f s.", _PHASE_WORDS[phase], time.perf_counter() - started)


def _slot_count_words(n: int, slot_seconds: int) -> str:
    """``n`` slots in words: "336 half-hours", "1 half-hour", "48 60-minute
    periods"."""
    if slot_seconds == 1800:
        return f"{n} half-hour" + ("" if n == 1 else "s")
    return f"{n} {slot_seconds / 60:g}-minute period" + ("" if n == 1 else "s")


def _use_named_assessment(cfg, syscfg, kind: str, name: str,
                          quiet: bool = False) -> pathlib.Path:
    """A pipeline that names its assessment of ``kind`` uses that one, the
    station's at the pipeline's averaging period (DESIGN.md D23), and gets
    its file back.

    Missing: the run stops here, in words, before any slot -- making one
    under the user's name with the pipeline's settings would put the run's
    fit where the user's was meant to be. Made on a reduction the store no
    longer holds for the period: used as it is, and said -- a saved
    assessment is never written over (fluxit-170), and one fitted on six
    months is meant to serve the week added after them. Its settings are
    its own, so the pipeline's are neither compared nor used. ``quiet``
    logs nothing (a dry choice, :func:`_pipeline_assessment`)."""
    from fluxit.store import (
        ASSESSMENT_NAME_KEYS,
        read_assessment_record,
        saved_assessments,
    )

    store = Store.open(syscfg.store_dir)
    seconds = slot_seconds_of(cfg)
    minutes = f"{seconds / 60:g}"
    words, cli = _ASSESSMENT_WORDS[kind]
    path = store.assessment_file(seconds, name, kind)
    doc = read_assessment_record(path.parent)
    if not path.is_file() or str(doc.get("name", name)) != name:
        held = [s.name for s in saved_assessments(store, seconds) if kind in s.kinds]
        holds = (f"; it holds {', '.join(repr(h) for h in held)}" if held
                 else f"; it holds no {words} assessment for {minutes} minutes")
        raise AssessmentRefusal(
            f"The pipeline uses the {words} assessment named {name!r} "
            f"({ASSESSMENT_NAME_KEYS[kind]}), but the store holds none by that name for "
            f"{minutes} minutes{holds}. Make it on the Assessments page or with "
            f"`fluxit assess {cli} --name \"{name}\"`, or remove the key and the run "
            "uses the station's default or fits its own.")
    record = store.manifest.reduction_for(seconds)
    now = (record.signature or None) if record is not None else None
    entry = (doc.get("kinds") or {}).get(kind) or {}
    if quiet:
        pass
    elif now is None or (entry.get("reduction") or None) == now:
        logger.info("Using the %s assessment %r (%s min).", words, name, minutes)
    else:
        logger.info("Using the %s assessment %r (%s min) as it is, though it was made on a "
                    "reduction the store no longer holds: a saved assessment is never "
                    "refitted.", words, name, minutes)
    if kind == "spectral":
        _refuse_cospectral(cfg, path, f"The spectral assessment {name!r} ({minutes} min) "
                                      "the pipeline names")
    return path


def _refuse_cospectral(cfg, path: pathlib.Path, what: str) -> None:
    """Stop the run, in words, when the spectral assessment at ``path`` is
    a cospectral fit made under another time-lag setup than the pipeline's
    (``timelag_io.cospectral_refusal``, fluxit-170). A file that cannot be
    read is left to the spectral step, which says so."""
    from fluxit.steps.flux.timelag_io import cospectral_refusal
    try:
        config = json.loads(path.read_text(encoding="utf-8")).get("config") or {}
    except (OSError, ValueError, AttributeError):
        return
    why = cospectral_refusal(config, cfg, what)
    if why:
        raise AssessmentRefusal(why)


#: Sections of a project INI an assessment's record leaves out: where things
#: are and how the run runs, not what the fit is made with.
_NOT_ASSESSMENT_SETTINGS = ("io.", "output.", "plugins.", "runtime.", "project.", "reuse.")


def _assess_settings(cfg) -> dict[str, str]:
    """The settings an ``assess`` command records with what it writes, as
    the flat ``section.key`` strings a refit reads back (``assess_api``):
    the ones it was given (``_assess_settings``), else the project INI's
    own, less the sections that only say where things are and how the run
    runs; the averaging period always."""
    flat = cfg.get("_assess_settings")
    if flat is None:
        ini = cfg.get("__ini_path__")
        if ini and pathlib.Path(str(ini)).is_file():
            flat = load_project_settings(str(ini))
        else:
            flat = {k: v for k, v in cfg.items() if isinstance(v, (str, int, float, bool))}
    from fluxit.store import ASSESSMENT_NAME_KEYS
    names = set(ASSESSMENT_NAME_KEYS.values())
    out = {str(k): str(v) for k, v in flat.items()
           if not str(k).startswith(("_", *_NOT_ASSESSMENT_SETTINGS))
           and str(k) not in names
           and v is not None and str(v).strip() != ""}
    out["time.slot_minutes"] = f"{slot_seconds_of(cfg) / 60:g}"
    return out


def _assessment_target(store, cfg, kind: str) -> pathlib.Path:
    """Where an ``assess`` command writes the assessment of ``kind``: the
    station's, at the project's period, under the name it is given
    (``--name``) or the pipeline names (:func:`fluxit.store.assessment_name_of`),
    or the name a run gives what it fits (``_run_id``). Refuses, before
    anything is written, a name whose folder another name holds and -- a
    saved assessment is never written over (fluxit-170) -- a time lag,
    planar fit or spectral assessment the name already holds, ``default``
    (onboarding's, written by a reduce only) and a user's name beginning
    ``run-``. The changes assessment, which no run reads, is the station's
    diagnosis and is written over at ``default``."""
    from fluxit.store import (
        DEFAULT_ASSESSMENT_NAME,
        RUN_ASSESSMENT_PREFIX,
        assessment_key,
        claim_assessment_name,
    )
    name = assessment_name_of(cfg, kind)
    seconds = slot_seconds_of(cfg)
    path = store.assessment_file(seconds, name, kind)
    claim_assessment_name(path.parent, name)
    if kind == "changes":
        return path
    words, cli = _ASSESSMENT_WORDS[kind]
    if assessment_key(name) == DEFAULT_ASSESSMENT_NAME:
        raise AssessmentRefusal(
            f"`fluxit assess {cli}` keeps what it fits as a new saved assessment under a name "
            f"of its own: give one with --name. The station's 'default' is made by onboarding's "
            "reduce and is never written over.")
    if name != cfg.get("_run_id") and name.startswith(RUN_ASSESSMENT_PREFIX):
        raise AssessmentRefusal(f"The name {name!r} is kept for what runs fit "
                                f"('{RUN_ASSESSMENT_PREFIX}...'); give a name of your own.")
    if path.exists():
        raise AssessmentRefusal(
            f"The station already holds a {words} assessment named {name!r} for "
            f"{seconds / 60:g} minutes; a saved assessment is never written over: "
            "give another name.")
    return path


def _record_assessment(cfg, path: pathlib.Path, kind: str, reduction) -> None:
    """Record what made the assessment just written at ``path``: its name,
    its period, who made it (the run, under its ``_run_id``; the user;
    onboarding for the changes assessment at ``default``), when, its
    settings, the reduction it read and, for a run's own, its identity
    (``_run_object_identity``, :func:`_run_object_identity`)."""
    from fluxit.store import (
        DEFAULT_ASSESSMENT_NAME,
        MADE_AT_ONBOARDING,
        MADE_BY_RUN,
        MADE_BY_USER,
        assessment_key,
        record_assessment,
    )
    name = assessment_name_of(cfg, kind)
    run_id = cfg.get("_run_id")
    made_by = (MADE_BY_RUN if run_id and name == run_id
               else MADE_AT_ONBOARDING if assessment_key(name) == DEFAULT_ASSESSMENT_NAME
               else MADE_BY_USER)
    identity = (json.loads(cfg.get("_run_object_identity") or "null")
                if made_by == MADE_BY_RUN else None)
    if not isinstance(identity, dict) or identity.get("kind") != kind:
        identity = None
    record_assessment(path.parent, name, slot_seconds_of(cfg), kind,
                      settings=_assess_settings(cfg), reduction=reduction or None,
                      made_by=made_by, run=run_id if made_by == MADE_BY_RUN else None,
                      identity=identity)


#: Per kind: the key a pipeline gives a file of its own by, read instead of
#: any of the station's saved assessments.
_ASSESSMENT_FILE_KEYS = {
    "timelag": "raw.compensate_timelag.optimized.assessment_path",
    "spectral": "flux_computation.correct_spectral_attenuations.in_situ.assessment_file",
    "planar_fit": "raw.correct_anemometer_tilt.planar_fit.assessment_path",
}

#: Why ``run`` fits its own, per :func:`_assessment_rerun` reason.
_RERUN_WORDS = {
    "missing": "the station holds no default",
    "reduction": "the station's default was made on a reduction the store no longer "
                 "holds (the recipe or the slot length changed)",
    "settings": "the station's default was not made with these settings",
    "timelag": "the station's default is a cospectral fit made under another time-lag setup "
               "than this pipeline's",
}


def _default_cospectral_refused(cfg, path: pathlib.Path, settings: dict, seconds: int,
                                quiet: bool) -> bool:
    """Whether a pipeline that fits the cospectra (``settings``, its spectral
    assessment's configuration) cannot use the station's default spectral
    assessment at ``path`` because that is a cospectral fit made under
    another time-lag setup than the pipeline's: the refusal fluxit-170 built
    for a named one (``timelag_io.cospectral_refusal``'s test), said in plain
    words unless ``quiet``. The run then fits its own (fluxit-189); a
    pipeline that fits power spectra differs from the default by its source
    already."""
    from fluxit.steps.flux.timelag_io import cospectral_setup_differences
    if str((settings or {}).get("tf_source") or "").strip().lower() != "csa":
        return False
    try:
        config = json.loads(path.read_text(encoding="utf-8")).get("config") or {}
    except (OSError, ValueError, AttributeError):
        return False
    try:
        differ = cospectral_setup_differences(config, cfg)
    except ValueError:
        # It names no tf_source: its recorded settings differ from these
        # already, so the run makes it again (fluxit-214).
        return False
    if not differ:
        return False
    if not quiet:
        logger.info("The station's default spectral assessment (%g min) is a cospectral (csa) "
                    "fit, and the time-lag setup it was fitted under is not this pipeline's: "
                    "%s. A cospectral fit holds only under the time lags it was fitted with, so "
                    "this run cannot use it.", seconds / 60, "; ".join(differ))
    return True


def _run_assessment_name(cfg, store, seconds: int) -> str:
    """The name a run keeps what it fits under, one per run (``_run_id``):
    ``run-<UTC moment>``, with ``-2``, ``-3``... when the period already
    holds that name."""
    from datetime import UTC, datetime

    from fluxit.store import RUN_ASSESSMENT_PREFIX
    if cfg.get("_run_id"):
        return str(cfg["_run_id"])
    base = RUN_ASSESSMENT_PREFIX + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    name, n = base, 1
    while store.named_assessment_dir(seconds, name).exists():
        n += 1
        name = f"{base}-{n}"
    cfg["_run_id"] = name
    return name


def _digest(obj) -> str:
    """The SHA-256 of ``obj`` as canonical JSON (keys sorted, anything not
    JSON as its ``str``)."""
    import hashlib
    text = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _run_object_identity(cfg, kind: str, settings: dict, ignore: tuple[str, ...],
                         record, before: list[dict]) -> dict | None:
    """What makes an object a run fits the same as one an earlier run
    fitted (fluxit-178), recorded with it (``identity``) and compared
    whole by :func:`fluxit.store.find_run_object`:

    - ``kind`` and ``slot_seconds``;
    - ``settings``: the digest of the settings record the object keeps
      (:func:`_assess_settings`: the project's settings less where things
      are and how the run runs);
    - ``config``: the digest of the step's own configuration as the code
      builds it (``settings``, less the fields the fit fills in itself,
      ``ignore``), so a default changed in code is a change;
    - ``reduction``: the digest of the reduction the store holds for the
      period (``ReductionRecord``: its signature, and every reduced slot
      with the fingerprint it was reduced from), so new data, changed
      metadata or biomet, or another recipe is another reduction, and a
      reduce that redid nothing is the same one;
    - ``uses``: the digest of the objects this run chose before this one
      (their files' bytes, in order), as a cospectral fit reads the time
      lags of the one before it.

    None when the store holds no reduction for the period: nothing is
    recorded and nothing reused."""
    import hashlib

    if record is None:
        return None
    seconds = slot_seconds_of(cfg)
    config = {k: v for k, v in (settings or {}).items() if k not in ignore}
    uses = [{"kind": u["kind"],
             "sha256": hashlib.sha256(pathlib.Path(str(u["path"])).read_bytes()).hexdigest()}
            for u in before]
    return {"kind": kind, "slot_seconds": seconds,
            "settings": _digest(_assess_settings(cfg)),
            "config": _digest(config),
            "reduction": _digest({"signature": record.signature, "reduced": record.reduced}),
            "uses": _digest(uses)}


def _pipeline_assessment(cfg, syscfg, kind: str, settings_of, fit, *,
                         ignore: tuple[str, ...] = (), before: list[dict] = (),
                         dry: bool = False) -> dict | None:
    """The assessment of ``kind`` this run uses, made when it must be, as
    the entry :func:`fluxit.store.keep_run_objects` keeps: ``kind``,
    ``path``, ``name`` (None for a file of the pipeline's own).

    In order: a file the pipeline gives (:data:`_ASSESSMENT_FILE_KEYS`),
    which must exist; the saved assessment the pipeline names
    (:func:`_use_named_assessment`); the station's ``default`` when it
    serves the pipeline's settings (``settings_of()``, compared by
    :func:`_assessment_rerun` less ``ignore``) and the store's reduction --
    a cospectral default fitted under another time-lag setup than a
    cospectral pipeline's is refused, in words
    (:func:`_default_cospectral_refused`, fluxit-189); an object an earlier run fitted with the same identity
    (:func:`_run_object_identity`, given the objects this run chose
    ``before``; fluxit-178), used as it is; else the run fits its own with
    ``fit(cfg, syscfg)`` and keeps it as a new saved assessment under the
    run's name (:func:`_run_assessment_name`) with its identity. The
    pipeline's name key then points the slots at the one used or fitted.
    Nothing is written over (fluxit-170).

    ``dry``: the same choice, said and done nowhere -- no log line, no
    name key set, no fit -- for :func:`reuse_status`, which must know the
    objects a run would read; None where the run would fit a new one.

    An empty dict where the fit wrote nothing, having nothing to fit (the
    spectral step of a station that measures no gas, fluxit-240): the run
    uses no object of ``kind`` and keeps none."""
    from fluxit.store import (
        ASSESSMENT_NAME_KEYS,
        DEFAULT_ASSESSMENT_NAME,
        find_run_object,
    )
    words, _cli = _ASSESSMENT_WORDS[kind]
    own_file = cfg.get(_ASSESSMENT_FILE_KEYS[kind])
    if own_file:
        path = pathlib.Path(str(own_file))
        if not path.is_file():
            raise AssessmentRefusal(f"The pipeline reads its {words} assessment from {path} "
                                    f"({_ASSESSMENT_FILE_KEYS[kind]}), and there is no such file.")
        if kind == "spectral":
            _refuse_cospectral(cfg, path, f"The spectral assessment the pipeline reads from {path}")
        return {"kind": kind, "path": path, "name": None, "slot_seconds": slot_seconds_of(cfg)}
    named = assessment_named_by(cfg, kind)
    if named:
        return {"kind": kind, "path": _use_named_assessment(cfg, syscfg, kind, named, quiet=dry),
                "name": named}
    store = Store.open(syscfg.store_dir)
    seconds = slot_seconds_of(cfg)
    record = store.manifest.reduction_for(seconds)
    default = store.assessment_file(seconds, DEFAULT_ASSESSMENT_NAME, kind)
    rerun = _assessment_rerun(default, settings_of(), ignore=ignore,
                              reduction=(record.signature or None) if record is not None else None)
    if rerun == "settings" and kind == "spectral" and _default_cospectral_refused(
            cfg, default, settings_of(), seconds, quiet=dry):
        rerun = "timelag"
    if rerun is None:
        if not dry:
            logger.info("Using the station's default %s assessment (%g min).",
                        words, seconds / 60)
        return {"kind": kind, "path": default, "name": DEFAULT_ASSESSMENT_NAME}
    identity = _run_object_identity(cfg, kind, settings_of(), ignore, record, list(before))
    same = find_run_object(store, seconds, kind, identity)
    if same is not None:
        if not dry:
            logger.info("Using the %s assessment %r (%g min), which an earlier run fitted with "
                        "these settings on this reduction: fitting nothing.",
                        words, same, seconds / 60)
        # Set in a dry choice too: the steps' readers, and the cospectral
        # check of a spectral object chosen after this one, read the key.
        cfg[ASSESSMENT_NAME_KEYS[kind]] = same
        return {"kind": kind, "path": store.assessment_file(seconds, same, kind), "name": same}
    if dry:
        return None
    name = _run_assessment_name(cfg, store, seconds)
    logger.info("The %s step fits its own assessment: %s; keeping it as %r...",
                words, _RERUN_WORDS[rerun], name)
    named_before = cfg.get(ASSESSMENT_NAME_KEYS[kind])
    cfg[ASSESSMENT_NAME_KEYS[kind]] = name
    # A string: the config wraps a nested dict as a node (``config.Cfg``).
    cfg["_run_object_identity"] = json.dumps(identity) if identity else ""
    try:
        fit(cfg, syscfg)
    finally:
        cfg["_run_object_identity"] = ""
    path = store.assessment_file(seconds, name, kind)
    if not path.is_file():
        # The step had nothing to fit (a spectral step with no gas,
        # fluxit-240): no object, so the run keeps none and names none.
        cfg[ASSESSMENT_NAME_KEYS[kind]] = named_before or ""
        return {}
    return {"kind": kind, "path": path, "name": name}


def _choose_assessments(cfg, syscfg, *, dry: bool = False) -> tuple[list[dict], str | None]:
    """The whole-record objects a run from the store reads, chosen in the
    order ``main`` needs them (:func:`_pipeline_assessment` each): the time
    lag under an optimized method, before the spectral assessment under the
    in-situ correction (a cospectral fit is made under the lags the first
    gives, ``timelag_io.pipeline_lags``), then the planar fit under a
    planar-fit tilt correction. The pipeline's name keys then point at the
    ones chosen, and ``_store_root`` at the store.

    Returns the entries chosen and, for a ``dry`` choice
    (:func:`reuse_status`), the kind the run would fit a new object of
    first, where the choice stops (None when it would fit none)."""
    from dataclasses import asdict

    from fluxit.steps.flux.planar_fit_io import (
        PLANAR_FIT_METHODS,
        build_planar_fit_config,
    )
    from fluxit.steps.flux.spectral_assessment_io import _config_to_dict
    from fluxit.steps.flux.spectral_corrections import uses_in_situ
    from fluxit.steps.flux.timelag_io import OPTIMIZED_METHODS, build_timelag_config

    # Each step, or why it is off: every assessment phase is said in the
    # run's order whether it runs or not (fluxit-208, _PHASE_WORDS).
    lag_method = timelag_method(cfg)
    tilt = str(cfg.get("raw.correct_anemometer_tilt") or _D_TILT).lower()
    steps = [
        ("timelag", lambda: asdict(build_timelag_config(cfg)), _assess_timelag_command, ())
        if lag_method in OPTIMIZED_METHODS
        else ("timelag", f"the time-lag method '{lag_method}' reads no assessment"),
        ("spectral", lambda: _config_to_dict(_build_sa_config(cfg)), _assess_command,
         _SPECTRAL_ASSESSMENT_DERIVED)
        if uses_in_situ(cfg)
        else ("spectral", "the spectral correction reads no in-situ assessment"),
        ("planar_fit", lambda: asdict(build_planar_fit_config(cfg)),
         _assess_planar_fit_command, ())
        if tilt in PLANAR_FIT_METHODS
        else ("planar_fit", f"the tilt correction '{tilt}' reads no planar fit"),
    ]
    used: list[dict] = []
    for step in steps:
        if len(step) == 2:
            if not dry:
                logger.info("%s: off (%s).", _PHASE_WORDS[step[0]], step[1])
            continue
        kind, settings_of, fit, ignore = step
        t0 = time.perf_counter()
        if not dry:
            logger.info("%s...", _PHASE_WORDS[kind])
        entry = _pipeline_assessment(cfg, syscfg, kind, settings_of, fit,
                                     ignore=ignore, before=used, dry=dry)
        cfg["_store_root"] = str(syscfg.store_dir)
        if entry is None:
            return used, kind
        if not dry:
            _say_phase_done(kind, t0)
        if entry:
            used.append(entry)
    return used, None


def _assess_timelag_command(cfg, syscfg):
    """Execute the time-lag assessment: reduction summary → lag statistics JSON.

    Reads the covmax lags the reduction recorded per slot and gas (recipe
    v7), takes per gas -- and per RH class for sorbing species -- the median
    and a plausibility window, and writes the station's
    ``<store>/ec/assessment/<seconds>/<name>/timelag_assessment.json`` at the
    project's averaging period, which a pipeline naming it reads when
    ``raw.compensate_timelag = optimized``.
    """
    from fluxit.steps.flux.timelag_assessment import (
        describe,
        summary_epochs,
        timelag_assessment,
    )
    from fluxit.steps.flux.timelag_io import (
        build_timelag_config,
        lag_view,
        open_path_instruments,
        write_timelag,
    )
    import pyarrow.parquet as pq

    if syscfg.store_dir is None:
        raise SettingRefusal("The time-lag assessment requires a store. "
                             "Set io.store_dir in the project config.")
    store = Store.open(syscfg.store_dir)
    _require_current_onboarding(store)
    summary_path = _reduction_summary_path(store, cfg)
    summary_df = pq.read_table(str(summary_path)).to_pandas()
    if not any(c.startswith("timelag_actual_") for c in summary_df.columns):
        raise StoreRefusal(
            "The reduction summary carries no per-slot timelags: it predates "
            "recipe version 7. Run 'fluxit reduce' to bring it up to date.")
    # An analyser that is open-path in any period of the store keeps its H2O
    # out of the RH classes.
    store_md = SlotMetadata.from_store(store)
    open_paths = frozenset().union(
        *(open_path_instruments(v) for v in record_views(store_md)))
    tl_cfg = build_timelag_config(cfg)
    ts_slots = summary_epochs(summary_df)
    # A gas's lags are its first looks (recipe v34, v39 for every gas), as
    # the reduction's own windows are derived from; with a reach, the peaks
    # beyond it are sought again in the stored cross-correlations. Stored
    # products only: a user's version never reduces again.
    summary_df = lag_view(summary_df, tl_cfg, summary_path.parent, open_paths=open_paths)
    result = timelag_assessment(summary_df, tl_cfg, open_paths,
                                splits=_timelag_splits(store_md, summary_df),
                                utc_offset_s=_site_utc_offset_s(cfg, store_md, ts_slots))
    tl_path = _assessment_target(store, cfg, "timelag")
    record = store.manifest.reduction_for(slot_seconds_of(cfg))
    reduction = (record.signature or None) if record is not None else None
    write_timelag(result, tl_path, reduction=reduction)
    _record_assessment(cfg, tl_path, "timelag", reduction)

    print(f"\n{'='*60}")
    print("Time-Lag Assessment Summary")
    print(f"{'='*60}")
    print(describe(result))
    print(f"\nAssessment written to: {tl_path}")
    print(f"{'='*60}\n")


def _assess_planar_fit_command(cfg, syscfg):
    """Execute the planar-fit assessment: reduction summary → planes JSON.

    Reads the run-mean wind vectors the reduction stored (sonic frame,
    before rotation), fits one plane per period and wind sector, and
    writes the station's
    ``<store>/ec/assessment/<seconds>/<name>/planar_fit_assessment.json`` at
    the project's averaging period, which a pipeline naming it reads when
    ``raw.correct_anemometer_tilt = planar_fit``.
    """
    from fluxit.steps.flux.planar_fit_assessment import describe, planar_fit_assessment
    from fluxit.steps.flux.planar_fit_io import (
        build_planar_fit_config,
        first_sonic_handle,
        load_slots,
        sector_directions,
        sonic_splits,
        write_planar_fit,
    )
    import pyarrow.parquet as pq

    if syscfg.store_dir is None:
        raise SettingRefusal("The planar-fit assessment requires a store. "
                             "Set io.store_dir in the project config.")
    store = Store.open(syscfg.store_dir)
    _require_current_onboarding(store)
    summary_path = _reduction_summary_path(store, cfg)

    summary_df = pq.read_table(str(summary_path)).to_pandas()
    pf_cfg = build_planar_fit_config(cfg)
    store_md = SlotMetadata.from_store(store)
    sonic = _record_choice(store_md, first_sonic_handle, "first sonic")
    ts, u, v, w, wd = load_slots(summary_df)
    # The sectors' north is the project's planar_fit.sector_frame (DESIGN.md
    # D16): magnetic by default, the slot placed by its WD less the
    # declination, as the tilt step places it by WD_MAG; geographic, by WD.
    wd = sector_directions(ts, wd, store_md, pf_cfg.sector_frame)
    # A confirmed break is a local-standard date: a UTC midnight falls in
    # the working day at American and Pacific sites.
    utc_offset_s = _site_utc_offset_s(cfg, store_md, ts)
    result = planar_fit_assessment(
        ts, u, v, w, wd, cfg=pf_cfg,
        splits=sonic_splits(store_md, sonic), sonic=sonic, utc_offset_s=utc_offset_s)
    pf_path = _assessment_target(store, cfg, "planar_fit")
    record = store.manifest.reduction_for(slot_seconds_of(cfg))
    reduction = (record.signature or None) if record is not None else None
    write_planar_fit(result, pf_path, reduction=reduction)
    _record_assessment(cfg, pf_path, "planar_fit", reduction)

    print(f"\n{'='*60}")
    print("Planar-Fit Assessment Summary")
    print(f"{'='*60}")
    print(describe(result))
    print(f"\nAssessment written to: {pf_path}")
    print(f"{'='*60}\n")


def _timelag_splits(store_md, summary_df) -> list[int]:
    """Where the metadata of an instrument a lag involves changed: the sonic
    (the reference of every lag) and each analyser the summary carries lags
    for."""
    from fluxit.steps.flux.planar_fit_io import first_sonic_handle, sonic_splits
    from fluxit.steps.flux.timelag_assessment import timelag_columns

    handles = {column_role_id(col) for col in timelag_columns(summary_df)}
    handles.add(_record_choice(store_md, first_sonic_handle, "first sonic"))
    out: set[int] = set()
    for h in handles:
        if h:
            out.update(sonic_splits(store_md, h))
    return sorted(out)


def _air_checks_by_slot(cfg, store_dir, md_source, slots) -> dict[int, dict]:
    """Each slot's day verdicts on the site's air temperatures
    (:func:`fluxit.plausibility.ta_day_table`), by the slot's start (UTC
    epoch seconds), as ``{"ta": {candidate: verdict}}``: made from the
    store's reduction summary with the project's thresholds, over the local
    standard-time days of the record's first offset. Empty without a
    summary, with ``air_temperature_sonic_fallback`` off, or where the
    summary cannot be judged -- every slot then judged alone, as before.
    Each day that takes the sonic is logged with its evidence. Where the
    whole run keeps a barometer the declared elevation would replace
    (:func:`_pressure_run_check`), every slot also carries ``"pa":
    {"barometer", "elevation"}``."""
    import pyarrow.parquet as pq

    from fluxit.plausibility import (
        DAY_TO_SONIC,
        day_rule_from,
        ta_day_table,
        ta_day_verdicts,
    )
    from fluxit.reduce import _slot_seconds

    rule = day_rule_from(cfg)
    path = (Store(pathlib.Path(store_dir)).reduction_dir_for(slot_seconds_of(cfg))
            / "summary.parquet")
    if not path.exists() or not slots:
        return {}
    try:
        names = pq.read_schema(path).names
        summary = pd.read_parquet(path, columns=[
            c for c in names if c == "timestamp" or c.startswith(("mean_", "bm_"))])
    except Exception as exc:  # noqa: BLE001 -- the slot-by-slot checks still run
        logger.warning("The reduction summary could not be read for the run's "
                       "air checks (%s); each slot is judged alone.", exc)
        return {}
    out: dict[int, dict] = {}
    pa = _pressure_run_check(cfg, summary, md_source)
    if pa is not None:
        out = {int(s.timestamp): {"pa": dict(pa)} for s in slots}
    # The air temperatures' day verdicts come first: the biomet RH's day
    # test takes the air temperature thermodynamics takes (task 105).
    table, verdicts = None, {}
    if rule.enabled:
        try:
            offset = _site_utc_offset_s(cfg, md_source,
                                        sorted(int(s.timestamp) for s in slots))
            kw = {"utc_offset_s": offset, "slot_seconds": _slot_seconds(cfg)}
            table = ta_day_table(summary, rule, **kw)
            verdicts = ta_day_verdicts(summary, rule, table=table, **kw)
        except Exception as exc:  # noqa: BLE001 -- the slot-by-slot check still runs
            logger.warning("The air temperature's day test was skipped (%s); each "
                           "slot is judged alone.", exc)
            table, verdicts = None, {}
    for ts, failed in _rh_day_check(cfg, summary, md_source, slots, pa,
                                    ta_checks=verdicts).items():
        out.setdefault(int(ts), {})["rh"] = failed
    if table is None:
        return out
    for row in table[table["verdict"].isin(DAY_TO_SONIC)].itertuples():
        logger.info("Air temperature %s on %s does not follow the sonic (r %.2f, "
                    "slope %.2f, range ratio %.2f; median %+.1f K from the "
                    "humidity-corrected sonic over %d slots): the day takes the "
                    "sonic (%s).", row.candidate, row.day, row.r, row.slope,
                    row.range_ratio, row.median_k, row.compared, row.verdict)
    for ts, v in verdicts.items():
        out.setdefault(int(ts), {})["ta"] = v
    return out


def _rh_day_check(cfg, summary, md_source, slots,
                  pa: dict | None = None,
                  ta_checks: dict | None = None) -> dict[int, dict[str, str]]:
    """The biomet RH's failed days (:func:`fluxit.plausibility.rh_day_table`,
    task 090) as each slot carries them, ``{candidate: verdict}`` by the
    slot's start, only for slots on a failed day; each failed day logged
    with its evidence. Empty with ``biomet.rh_day_check`` off or where the
    test cannot be made. ``pa`` is the run's barometer verdict
    (:func:`_pressure_run_check`): where it keeps the barometer, the
    analyser's humidity takes its pressure at the elevation the barometer
    implies, as thermodynamics does (task 092). ``ta_checks`` are the air
    temperatures' day verdicts by slot start (``ta_day_verdicts``): the
    analyser's humidity is taken at the air temperature thermodynamics
    takes (task 105)."""
    from fluxit.plausibility import (
        RH_DAY_FAILED,
        _epoch_seconds,
        rh_day_failures,
        rh_day_rule_from,
        rh_day_table,
        site_elevations_at,
    )
    from fluxit.reduce import _slot_seconds

    rule = rh_day_rule_from(cfg)
    if not rule.enabled or not slots:
        return {}
    try:
        offset = _site_utc_offset_s(cfg, md_source, sorted(int(s.timestamp) for s in slots))
        elevation = (pa["elevation"] if pa else
                     site_elevations_at(md_source, _epoch_seconds(summary["timestamp"])))
        table = rh_day_table(summary, rule, utc_offset_s=offset,
                             slot_seconds=_slot_seconds(cfg), elevation=elevation, cfg=cfg,
                             ta_checks=ta_checks)
        failures = rh_day_failures(summary, table, utc_offset_s=offset)
    except Exception as exc:  # noqa: BLE001 -- the biomet RH is then used as before
        logger.warning("The biomet RH's day test was skipped (%s); the biomet RH "
                       "is used wherever it is in range.", exc)
        return {}
    for row in table[table["verdict"].isin(RH_DAY_FAILED)].itertuples():
        logger.info("Biomet RH %s on %s fails against the analyser (%s: RH range "
                    "%.1f against the analyser's %.1f, analyser median %.0f %%, "
                    "median e_b/e_a %.3g over %d slots): the day takes the "
                    "humidity a missing biomet RH takes.", row.candidate, row.day,
                    row.verdict, row.range_b, row.range_a, row.median_a, row.ratio,
                    row.compared)
    wanted = {int(s.timestamp) for s in slots}
    return {ts: v for ts, v in failures.items() if ts in wanted}


def _pressure_run_check(cfg, summary, md_source) -> dict | None:
    """The whole run's verdict on the barometer
    (:func:`fluxit.plausibility.pressure_run_verdict`) from the reduction
    summary and the site elevation at each of its slots: ``{"barometer",
    "elevation"}`` where a barometer the declared elevation would replace is
    kept, the elevation then questioned in the log; None otherwise, and
    each slot's pressure is judged alone at the declared elevation."""
    from fluxit.plausibility import (
        _epoch_seconds,
        pressure_run_rule_from,
        pressure_run_table,
        pressure_run_verdict,
        site_elevations_at,
    )

    try:
        elevation = site_elevations_at(md_source, _epoch_seconds(summary["timestamp"]))
        table = pressure_run_table(summary, elevation, pressure_run_rule_from(cfg))
        verdict = pressure_run_verdict(table)
    except Exception as exc:  # noqa: BLE001 -- the slot-by-slot check still runs
        logger.warning("The pressure's run test was skipped (%s); each slot is "
                       "judged alone.", exc)
        return None
    if verdict is not None:
        row = table[table["candidate"] == verdict["barometer"]].iloc[0]
        logger.warning("Barometer %s is %+.1f%% from the pressure at the declared "
                       "site elevation (%g m) in %d of %d slots, steadily: it is "
                       "kept in every slot, and the site elevation looks wrong (the "
                       "barometer implies %.0f m).", verdict["barometer"],
                       100 * row.offset, row.elevation, row.beyond, row.slots,
                       verdict["elevation"])
    return verdict


def _site_utc_offset_s(cfg, store_md, ts) -> int:
    """The site's local standard time, in seconds east of UTC, at the first run."""
    if not len(ts):
        return 0
    md_flat, _ = slot_metadata_at(store_md, int(ts[0]))
    return int(_resolve_utc_offset(md_flat, cfg).total_seconds())


def _assess_changes_command(cfg, syscfg):
    """Execute the changes assessment: run means → the days on which a
    quantity of the record changed, proposed with the evidence.

    Reads the same run means as the planar fit, cuts the record at the
    timeline's splits and at the breaks already confirmed
    (``planar_fit.period_breaks``), searches each span, and writes the
    station's ``<store>/ec/assessment/<seconds>/<name>/changes_assessment.json``
    beside the named assessment's planar fit and time lag: the slots searched
    are the project's averaging period and the search is made with its
    planar-fit, time-lag and changes settings, recorded. Applies nothing:
    the user confirms a proposal by adding its date to ``period_breaks``,
    and ``assess planar-fit`` refits.
    """
    import pyarrow.parquet as pq

    from fluxit.steps.flux.changes_io import (
        build_changes_config,
        describe,
        tilt_changes,
        tilt_max_abs_w,
        timelag_changes,
        write_changes,
    )
    from fluxit.steps.flux.planar_fit_assessment import parse_break
    from fluxit.steps.flux.planar_fit_io import (
        build_planar_fit_config,
        first_sonic_handle,
        load_slots,
        sonic_splits,
    )

    if syscfg.store_dir is None:
        raise SettingRefusal("The changes assessment requires a store. "
                             "Set io.store_dir in the project config.")
    store = Store.open(syscfg.store_dir)
    _require_current_onboarding(store)
    summary_path = _reduction_summary_path(store, cfg)

    summary_df = pq.read_table(str(summary_path)).to_pandas()
    pf_cfg = build_planar_fit_config(cfg)
    store_md = SlotMetadata.from_store(store)
    sonic = _record_choice(store_md, first_sonic_handle, "first sonic")
    ts, u, v, w, _wd = load_slots(summary_df)
    utc_offset_s = _site_utc_offset_s(cfg, store_md, ts)
    ch_cfg = build_changes_config(cfg, utc_offset_s=utc_offset_s)
    confirmed = [parse_break(b, utc_offset_s) for b in pf_cfg.period_breaks]
    cuts = [*sonic_splits(store_md, sonic), *confirmed]
    sections = {"tilt": tilt_changes(ts, u, v, w, pf_cfg=pf_cfg, ch_cfg=ch_cfg, cuts=cuts,
                                     max_abs_w=tilt_max_abs_w(cfg))}
    confirmed_all = {"tilt": list(pf_cfg.period_breaks)}
    if any(c.startswith("timelag_actual_") for c in summary_df.columns):
        from fluxit.steps.flux.timelag_assessment import parse_break as parse_lag_break
        from fluxit.steps.flux.timelag_io import (
            build_timelag_config,
            lag_view,
            open_path_instruments,
        )
        tl_cfg = build_timelag_config(cfg)
        open_paths = frozenset().union(*(open_path_instruments(v) for v in record_views(store_md)))
        summary_df = lag_view(summary_df, tl_cfg, summary_path.parent, open_paths=open_paths)
        tl_cuts = [*_timelag_splits(store_md, summary_df),
                   *(parse_lag_break(b, utc_offset_s) for b in tl_cfg.period_breaks)]
        sections["timelag"] = timelag_changes(summary_df, tl_cfg=tl_cfg, ch_cfg=ch_cfg,
                                              cuts=tl_cuts, open_paths=open_paths)
        confirmed_all["timelag"] = list(tl_cfg.period_breaks)
    ch_path = _assessment_target(store, cfg, "changes")
    write_changes(sections, ch_cfg, ch_path, sonic=sonic, confirmed=confirmed_all)
    record = store.manifest.reduction_for(slot_seconds_of(cfg))
    _record_assessment(cfg, ch_path, "changes",
                       (record.signature or None) if record is not None else None)

    from fluxit.steps.flux.changes_io import read_changes
    print(f"\n{'='*60}")
    print("Changes Assessment Summary")
    print(f"{'='*60}")
    print(describe(read_changes(ch_path)))
    print(f"\nAssessment written to: {ch_path}")
    print(f"{'='*60}\n")


def _assess_command(cfg, syscfg, *, on_its_own: bool = False):
    """Execute the spectral assessment: diagnostics → assessment JSON.

    The fits and their ensemble spectra are the station's, written to
    ``<store>/ec/assessment/<seconds>/<name>/`` at the project's averaging
    period, under the name given (``--name``) or the pipeline names.

    A gas the selection leaves without an accepted half-hour has no fit
    (fluxit-205). Asked for ``on_its_own`` (``fluxit assess``) the
    assessment then refuses, :class:`NoAcceptedHalfHour`, and writes
    nothing; fitted by a run (``_pipeline_assessment``) it is saved with the
    gas not fitted, its reasons in the selection report, and one warning
    per such gas: its flux is published uncorrected.
    """
    from fluxit.steps.flux.spectral_assessment import (
        SpectralAssessmentConfig,
        gases_without_half_hours,
        no_accepted_half_hour_warning,
        refuse_gases_without_half_hours,
        spectral_assessment,
    )
    from fluxit.steps.flux.spectral_assessment_io import (
        read_diagnostics,
        write_assessment,
    )

    if syscfg.store_dir is None:
        raise SettingRefusal("Spectral assessment requires a store. "
                             "Set io.store_dir in the project config.")

    store_root = syscfg.store_dir
    store = Store.open(store_root)
    _require_current_onboarding(store)
    diagnostics_dir = _reduction_summary_path(store, cfg).parent
    assessment_path = _assessment_target(store, cfg, "spectral")

    # The fits are fits to the spectra as the store holds them, over the
    # project's averaging period. A period reduced under another recipe than
    # this code uses is not what the project describes; reduce it first. A
    # period with products and no signature is taken as it is.
    from fluxit.reduce import reduction_signature
    expected = reduction_signature(cfg)
    record = store.manifest.reduction_for(expected["slot_seconds"])
    recorded = record.signature if record is not None else {}
    if recorded and recorded != expected:
        raise StoreRefusal(
            f"The store's {expected['slot_seconds']} s reduction was computed "
            f"under recipe {recorded.get('recipe')}; this run uses recipe "
            f"{expected['recipe']}. Run `fluxit reduce` (or `fluxit run`, which "
            "reduces first) so the assessment is fitted on what the store "
            "would hold now.")

    # Read diagnostics (refuses a spectra table with mixed bin counts, the
    # trace of a re-reduction that did not complete)
    summary_df, spectra_df = read_diagnostics(diagnostics_dir)

    # Build assessment config from project INI
    sa_config = _build_sa_config(cfg)

    # Print the compatibility manifest so the run's parity behaviours — and any
    # per-behaviour overrides away from the mode — are on the record, not
    # inferred later from scattered defaults.
    from fluxit.compatibility import compatibility_manifest
    logger.info("Spectral-assessment compatibility manifest:\n%s",
                compatibility_manifest(cfg))

    # Sampling frequency (from metadata) enables the Nyquist sanity checks in
    # the fit loop; absent → checks are silently skipped (they are advisory).
    store_md = SlotMetadata.from_store(store)
    fs_hz = _safe_sampling_freq(_record_view(store_md)["flat"])
    if fs_hz:
        sa_config.sampling_frequency = fs_hz

    # Build column map from metadata
    column_map = _record_column_map(cfg, store_md)

    # Determine which gases are available (dynamic from column_map)
    from fluxit.steps.flux.spectral_assessment import GasEntry, rh_classed
    gases = []
    for key in column_map:
        if key.startswith('S_') and key != 'S_Ts':
            gas = key[2:]  # strip 'S_' prefix
            s_col = column_map[key]
            if s_col in spectra_df.columns:
                gases.append(GasEntry(species=gas, sorbing=rh_classed(
                    gas, column_map.get(f"path_type_{gas}", "closed"))))

    if not gases:
        # A sonic-only station: nothing to fit. H and TAU are corrected by
        # their own method and read no assessment (D30), so none is written
        # and a run keeps none (fluxit-240).
        logger.warning("No gas is measured, so the spectral assessment has nothing to fit "
                       "and writes nothing; H and TAU need none.")
        return

    logger.info("Running spectral assessment for: %s",
                 ', '.join(f"{ge.species}({'RH classes' if ge.sorbing else 'one fit'})"
                           for ge in gases))

    # Run assessment.  Capture the per-(gas, class) ensemble spectra used
    # for the fits so we can persist them next to the JSON result; this
    # matches EP's *_ensemble_spectra_*.csv outputs and lets downstream
    # tools reproduce the assessment plot without re-deriving the slot QC.
    ensemble_rows: list[dict] = []
    # A cospectral fit is made under the pipeline's own lags (Route B): each
    # half-hour's w'gas' cospectrum is rotated to the lag this project's
    # time-lag method gives it, sought again in the stored products.
    lags = None
    if sa_config.tf_source == 'csa':
        from fluxit.steps.flux.timelag_io import spectral_pipeline_lags
        lags = spectral_pipeline_lags(cfg, summary_df, diagnostics_dir, column_map,
                                      fs=fs_hz, store_md=store_md)
    sa_result = spectral_assessment(
        spectra_df, summary_df, sa_config, column_map, tuple(gases),
        ensemble_rows=ensemble_rows, lags=lags,
    )
    if on_its_own:
        refuse_gases_without_half_hours(sa_result)

    # Write results, recording which reduction they are fits to
    write_assessment(sa_result, assessment_path, reduction=recorded or None)
    for gas, reasons in gases_without_half_hours(sa_result).items():
        logger.warning(no_accepted_half_hour_warning(gas, reasons))
    if ensemble_rows:
        from fluxit.steps.flux.spectral_assessment_io import write_ensemble_spectra
        write_ensemble_spectra(ensemble_rows, assessment_path.parent)
    _record_assessment(cfg, assessment_path, "spectral", recorded)

    # Print summary
    print(f"\n{'='*60}")
    print("Spectral Assessment Summary")
    print(f"{'='*60}")
    print(f"Diagnostics: {len(summary_df)} intervals")
    for note in sa_result.notes:
        print(f"  Note: {note}")
    print()

    from fluxit.steps.flux.spectral_assessment import (
        classes_fitted,
        describe_fc_rh,
        select_gases,
    )
    for ge in select_gases(gases, sa_config)[0]:
        gas = ge.species
        gas_params = {k: v for k, v in sa_result.tf_params.items() if k[0] == gas}
        label = f"{gas.upper()} ({'RH classes' if ge.sorbing else 'one fit'})"
        print(f"  {label}: {classes_fitted(len(gas_params))}")
        for (g, cls), tp in sorted(gas_params.items()):
            print(f"    class {cls}: fc = {tp.fc:.4f} Hz, Fn = {tp.Fn:.4f}")

    def _fc_rh_line(sp, m):
        return f"\n  {describe_fc_rh(sp, m)}"

    if sa_result.sorbing_fc_models:
        for sp, m in sa_result.sorbing_fc_models.items():
            print(_fc_rh_line(sp, m))
    elif sa_result.h2o_fc_model is not None:
        print(_fc_rh_line("H2O", sa_result.h2o_fc_model))

    if sa_result.ibrom_unstable:
        m = sa_result.ibrom_unstable
        print(f"\n  Ibrom unstable: c1 = {m.c1:.6f}, c2 = {m.c2:.6f}")
    if sa_result.ibrom_stable:
        m = sa_result.ibrom_stable
        print(f"  Ibrom stable:   c1 = {m.c1:.6f}, c2 = {m.c2:.6f}")

    if not sa_result.ibrom_unstable and not sa_result.ibrom_stable:
        print("\n  WARNING: Ibrom model not fitted (insufficient data)")

    print(f"\nAssessment written to: {assessment_path}")
    print(f"{'='*60}\n")


def _build_sa_config(cfg) -> 'SpectralAssessmentConfig':
    """Build SpectralAssessmentConfig from project INI settings."""
    from fluxit.steps.flux.spectral_assessment import (
        DEFAULT_TF_SOURCE,
        IN_SITU_PROJECT_KEYS,
        IN_SITU_UPPER_BOUND_KEYS,
        SpectralAssessmentConfig,
    )

    # Unnamed, the transfer function is fitted to the cospectra (fluxit-189).
    sa_cfg = SpectralAssessmentConfig(tf_source=DEFAULT_TF_SOURCE)

    # Override defaults from config if present.
    # in_situ-specific settings live under spectral_corrections.in_situ.*
    prefix = "flux_computation.correct_spectral_attenuations.in_situ."
    # (selection/railed_bandpass are resolved from the compatibility mode
    # below, not from this direct-key loop.)
    for attr in IN_SITU_PROJECT_KEYS:
        val = cfg.get(prefix + attr)
        if val is not None:
            current = getattr(sa_cfg, attr)
            if isinstance(current, bool):
                setattr(sa_cfg, attr, flag_on(val))
            elif isinstance(current, float):
                setattr(sa_cfg, attr, float(val))
            elif isinstance(current, int):
                setattr(sa_cfg, attr, int(val))
            else:
                setattr(sa_cfg, attr, str(val))

    # Upper-bound thresholds (float-or-None; the loop above can't type-coerce a
    # None default). None → no upper bound.
    for attr in IN_SITU_UPPER_BOUND_KEYS:
        val = cfg.get(prefix + attr)
        if val is not None:
            try:
                setattr(sa_cfg, attr, float(val))
            except (TypeError, ValueError):
                pass

    # Segment boundaries (comma-separated timestamps)
    seg_raw = cfg.get(prefix + "segment_boundaries")
    if seg_raw:
        sa_cfg.segment_boundaries = [
            s.strip() for s in str(seg_raw).split(",") if s.strip()
        ]

    # Default fit range (comma-separated lo,hi), for every gas without its own
    # ".fit_range.<gas>" — the scalar/per-gas pair the covariance gates use.
    # Absent, the dataclass default (0.005, 2.0) stays.
    fit_default = cfg.get(prefix + "fit_range")
    if fit_default:
        parts = [float(x.strip()) for x in str(fit_default).split(",")]
        if len(parts) == 2:
            sa_cfg.default_fit_range = (parts[0], parts[1])

    # Per-species fit ranges (comma-separated lo,hi).
    # Scan all config keys matching the prefix pattern.
    fit_prefix = prefix + "fit_range."
    for k, v in cfg.items():
        if k.startswith(fit_prefix) and v:
            gas = k[len(fit_prefix):]
            parts = [float(x.strip()) for x in str(v).split(",")]
            if len(parts) == 2:
                sa_cfg.fit_range[gas] = (parts[0], parts[1])

    # The gases the assessment fits (comma-separated species names, any case).
    # Absent or empty, every gas with a stored spectrum is fitted, as before.
    # A name the species registry does not declare is refused: a typo would
    # otherwise leave the gas it meant out without a word.
    gases_raw = cfg.get(prefix + "gases")
    named = [g.strip().lower() for g in str(gases_raw or "").split(",") if g.strip()]
    if named:
        from fluxit.species import species_names
        known = {s.lower() for s in species_names()}
        unknown = [g for g in named if g not in known]
        if unknown:
            raise SettingRefusal(
                f"{prefix}gases names {', '.join(unknown)}, which the species "
                f"registry does not declare; known species: {', '.join(sorted(known))}.")
        sa_cfg.gases = list(dict.fromkeys(named))

    # A cospectral fit is made under the pipeline's own time lags; what they
    # come from is part of its settings, so that a change refits it.
    if sa_cfg.tf_source == 'csa':
        from fluxit.steps.flux.timelag_io import pipeline_timelag_signature
        sa_cfg.pipeline_timelag = pipeline_timelag_signature(cfg)

    # Month → class map for non-sorbing gases (e.g. ".month_class.7 = 1").
    # EddyPro's spectral-assessment month groups, translated by ep2fluxit. Any keys
    # present replace the single-class default {m: 0}.
    mc_prefix = prefix + "month_class."
    month_class = {int(k[len(mc_prefix):]): int(v)
                   for k, v in cfg.items()
                   if k.startswith(mc_prefix) and v not in (None, "")}
    if month_class:
        sa_cfg.month_class_map = {m: month_class.get(m, 0) for m in range(1, 13)}

    # Per-gas low-flux Ibrom-fallback thresholds, mol/m²/s
    # (e.g. ".min_un_gas_flux.co2 = 2e-06"). EddyPro's sa_min_un_<gas>.
    munf_prefix = prefix + "min_un_gas_flux."
    for k, v in cfg.items():
        if k.startswith(munf_prefix) and v not in (None, ""):
            gas = k[len(munf_prefix):]
            sa_cfg.min_un_gas_flux[gas] = float(v)

    # The quality gate after Vitale et al. (2020): off, no_error,
    # no_or_moderate_error. Any other value is refused, a typo would otherwise
    # leave the gate off without a word. Empty is absent.
    gate = cfg.get(prefix + "quality_gate")
    if gate not in (None, ""):
        from fluxit.steps.flux.spectral_assessment import quality_gate_limit
        quality_gate_limit(gate)
        sa_cfg.quality_gate = str(gate).strip().lower()
    # The Mauder-Foken gate's keys (until fluxit-149) are not read any more.
    retired = sorted(k[len(prefix):] for k, _ in cfg.items()
                     if k in (prefix + "mauder_foken_max_class", prefix + "mauder_foken_axis")
                     or k.startswith(prefix + "mauder_foken_m98_flux."))
    if retired:
        logger.warning("%s: no longer read. The spectral assessment's quality gate is "
                       "%squality_gate (Vitale et al. 2020): off, no_error or "
                       "no_or_moderate_error.", ", ".join(retired), prefix)

    # Per-gas ensemble covariance-gate overrides, both bounds
    # (e.g. ".min_cov_w_gas.h2o = 1.1e-05", ".max_cov_w_gas.h2o = 5.46e-04").
    # Each replaces its gas's default (SpectralAssessmentConfig's per-gas
    # table); a gas with neither takes the scalar.
    for bound, target in (("min_cov_w_gas.", sa_cfg.min_cov_w_gas_overrides),
                          ("max_cov_w_gas.", sa_cfg.max_cov_w_gas_overrides)):
        bp = prefix + bound
        for k, v in cfg.items():
            if k.startswith(bp) and v not in (None, ""):
                gas = k[len(bp):]
                if "." in gas:          # skip the scalar key itself (no gas suffix)
                    continue
                try:
                    target[gas] = float(v)
                except (TypeError, ValueError):
                    pass

    # Compatibility mode: one switch sets the defaults for the parity-only
    # behaviours; each stays independently overridable by its own key (which is
    # why selection/railed_bandpass are resolved here, not in the loop above).
    from fluxit.compatibility import resolve_compatibility
    compat = resolve_compatibility(cfg)
    sa_cfg.compatibility = compat["mode"]
    sa_cfg.selection = compat["behaviours"]["selection"]["effective"]
    sa_cfg.railed_bandpass = compat["behaviours"]["railed_bandpass"]["effective"]
    # Which stored degraded covariances the Ibrom fit takes (the reduction
    # keeps both, recipe 31): a processing choice, never the reduction's.
    sa_cfg.degraded_cov = compat["behaviours"]["degraded_cov"]["effective"]

    _validate_selection_bounds(sa_cfg)
    return sa_cfg


def _validate_selection_bounds(cfg) -> None:
    """Fail loudly on a crossed ensemble-selection bound (``min >= max``).

    Any species whose minimum meets or exceeds its maximum has a zero/negative-
    width window that no slot can satisfy — the assessment would complete and
    write a valid-looking JSON with that species silently empty. This is a
    configuration error; raise before any spectrum is read, naming the species
    and both values.
    """
    problems: list[str] = []

    def _check(name, lo, hi):
        if lo is not None and hi is not None and lo >= hi:
            problems.append(f"{name}: min={lo:g} >= max={hi:g}")

    _check("cov_w_Ts (sensible heat)", cfg.min_cov_w_Ts, cfg.max_cov_w_Ts)
    _check("ustar", cfg.min_ustar, cfg.max_ustar)
    gases = set(cfg.min_cov_w_gas_overrides) | set(cfg.max_cov_w_gas_overrides)
    gases.add("_scalar")
    for g in sorted(gases):
        if g == "_scalar":
            lo, hi = cfg.min_cov_w_gas, cfg.max_cov_w_gas
            label = "cov_w_gas (default)"
        else:
            lo = cfg.min_cov_w_gas_overrides.get(g, cfg.min_cov_w_gas)
            hi = cfg.max_cov_w_gas_overrides.get(g, cfg.max_cov_w_gas)
            label = f"cov_w_gas[{g}]"
        _check(label, lo, hi)

    if problems:
        raise SettingRefusal(
            "Spectral-selection bounds are crossed (min >= max), so no slot can "
            "pass and the affected assessment would be silently empty:\n  "
            + "\n  ".join(problems)
            + "\nCheck the sa_min_un_* / sa_max_* thresholds (and their "
              "covariance conversion) for these species.")


def _build_column_map(cfg, base_meta) -> dict[str, str]:
    """Build column_map: generic names -> actual VID column names.

    Reads instrument and VID info from base_meta to determine the
    actual column names used in the store. Every gas analyser contributes its
    gases, each in the form its flux is computed from on that analyser's path;
    ``path_type_<gas>`` is the path of the analyser the gas was taken from.
    """
    column_map: dict[str, str] = {}

    # Extract instrument IDs and VID names from metadata
    instruments = base_meta.get("instruments", {})
    vids = base_meta.get("vids", {})

    # The first sonic anemometer, and every gas analyser in the metadata's order
    sa_id = None
    ga_ids: list[str] = []

    for sec_key, sec_val in instruments.items():
        itype = sec_val.get("type", "").lower()
        iid = sec_key.replace("instrument.", "")
        if itype == "anemometer" and sa_id is None:
            sa_id = iid
        elif itype == "gas_analyzer":
            ga_ids.append(iid)
        elif itype == "integrated":
            if sa_id is None:
                sa_id = iid
            ga_ids.append(iid)

    from fluxit.instruments import flux_form_order, gas_path_type
    # The registry knows an LI-7500's path when the metadata does not say.
    ga_paths = {g: gas_path_type(instruments, g) or "closed" for g in ga_ids}

    if sa_id is None or not ga_ids:
        logger.warning("Cannot determine SA/GA IDs from metadata; "
                       "column_map will be incomplete.")
        return column_map

    # Wind components
    w_col = f"W@{sa_id}"
    ts_col = f"T_SONIC@{sa_id}"
    u_col = f"U@{sa_id}"
    v_col = f"V@{sa_id}"

    # Map generic names to actual column names.
    # Cospectrum columns use sorted pair names (diagnostics.py sorts cols),
    # so Co_{col_a}_{col_b} where col_a < col_b lexicographically.
    co_wTs_pair = sorted([w_col, ts_col])
    column_map['S_Ts'] = f"S_{ts_col}"
    column_map['Co_w_Ts'] = f"Co_{co_wTs_pair[0]}_{co_wTs_pair[1]}"
    column_map['cov_w_Ts'] = f"cov_w_{ts_col}"
    column_map['var_Ts'] = f"var_{ts_col}"
    column_map['qc_hf5_W'] = f"qc_hf5_{w_col}"
    column_map['qc_hf5_Ts'] = f"qc_hf5_{ts_col}"

    # Discover gas species from VID definitions in metadata, on every gas
    # analyser. For each species, the form its flux is computed from on its
    # own analyser's path (instruments.flux_form_order): a closed path's
    # mixing ratio, an open path's molar density. MR > MF > MD for every path
    # used to fit an open path's transfer function on the mixing ratio and
    # apply it to the density flux. A species two analysers measure is taken
    # from the first of them in the metadata's order, as it was when only the
    # first analyser was read: the run publishes both fluxes, each suffixed
    # with its analyser's id, and the assessment keys its fits by species.
    from fluxit.species import parse_species_form
    pref = {g: [f for f in flux_form_order(instruments, g) if f in ("MR", "MF", "MD")]
            for g in ga_ids}
    seen_species: dict[str, tuple[str, str]] = {}  # species_lower -> (vid_base, ga)
    for vid_key in vids:
        vid_name = vid_key.replace("vid.", "")
        if "@" not in vid_name:
            continue
        base, inst = vid_name.split("@", 1)
        if inst not in pref:
            continue
        species, form = parse_species_form(base)
        if not species or form not in pref[inst]:
            continue
        sp_lower = species.lower()
        if sp_lower in seen_species:
            existing_base, existing_ga = seen_species[sp_lower]
            if existing_ga != inst:
                if ga_ids.index(inst) < ga_ids.index(existing_ga):
                    seen_species[sp_lower] = (base, inst)
                continue
            existing_form = parse_species_form(existing_base)[1]
            if pref[inst].index(form) < pref[inst].index(existing_form):
                seen_species[sp_lower] = (base, inst)
        else:
            seen_species[sp_lower] = (base, inst)

    # The reduction's spectra carry the names the first raw step produces
    # (closed path: MF -> MR, and MD-only -> MR with declared cell T/P), not
    # the metadata's; map each chosen VID to its converted name, per analyser.
    from fluxit.steps.raw.convert_gas_mf_to_mr import converted_gas_bases
    vid_blocks = {k: v for k, v in vids.items()} if isinstance(vids, dict) else {}
    converted: dict[str, dict[str, str]] = {}
    for g in {ga for _base, ga in seen_species.values()}:
        ga_bases = [v.replace("vid.", "").split("@", 1)[0] for v in vids
                    if v.replace("vid.", "").endswith(f"@{g}")]
        converted[g] = converted_gas_bases(g, ga_bases, ga_paths[g], vid_blocks)
    for sp_lower, (vid_base, g) in seen_species.items():
        gas_col = f"{converted[g].get(vid_base, vid_base)}@{g}"
        co_pair = sorted([w_col, gas_col])
        column_map[f'S_{sp_lower}'] = f"S_{gas_col}"
        column_map[f'cov_w_{sp_lower}'] = f"cov_w_{gas_col}"
        column_map[f'var_{sp_lower}'] = f"var_{gas_col}"
        column_map[f'qc_hf5_{sp_lower}'] = f"qc_hf5_{gas_col}"
        column_map[f'Co_w_{sp_lower}'] = f"Co_{co_pair[0]}_{co_pair[1]}"
        column_map[f'path_type_{sp_lower}'] = ga_paths[g]

    return column_map


def _build_slot_spectra_lookup(
    store_dir: pathlib.Path,
    column_map: dict[str, str] | None,
    slot_seconds: int,
) -> dict[pd.Timestamp, dict] | None:
    """Pre-load spectra.parquet once and build a per-slot row lookup.

    For in_situ the per-slot BPCF needs only the binned freq grid + one
    cospectrum column (Co_w_Ts).  Reading the full ~100 MB parquet inside
    each worker for every slot is the dominant cost of FluxIT-process under
    Fratini.  This helper reads the parquet once on the orchestrator and
    returns a {Timestamp -> small row dict} lookup that the orchestrator
    can attach per-submit via cfg.copy_with(_slot_spectra_row=...).

    Returns None if the parquet is missing or no cospectrum column is
    configured (caller should fall back to the legacy in-worker reload).
    """
    from fluxit.steps.flux.spectral_assessment_io import (
        read_spectra, spectra_column_names)
    from fluxit.steps.flux.spectral_corrections import cofull_col_name
    co_wTs_col = (column_map or {}).get("Co_w_Ts")
    cofull_col = cofull_col_name(co_wTs_col) if co_wTs_col else None

    diag_dir = Store(pathlib.Path(store_dir)).reduction_dir_for(slot_seconds)
    try:
        available = set(spectra_column_names(diag_dir))
    except FileNotFoundError:
        logger.warning("No spectra table under %s; per-worker reload fallback.",
                       diag_dir)
        return None

    # Read only what's present: the untapered CoFull reference when the store
    # has it (preferred by in_situ), the Welch Co_ column as fallback.
    cols = ["timestamp", "freq_bins"]
    ref_cols = [c for c in (cofull_col, co_wTs_col) if c and c in available]
    cols += ref_cols
    df = read_spectra(diag_dir, columns=cols)
    if df.empty:
        return None
    # The user's log says what happened; the store's column names are for a
    # developer (fluxit-208).
    logger.info("Read the stored spectra of %d half-hour(s) once, for the in-situ "
                "spectral correction.", len(df))
    logger.debug("Pre-loaded spectra columns: %s", cols)

    lookup: dict[pd.Timestamp, dict] = {}
    ts_series = pd.to_datetime(df["timestamp"])
    fb_series = df["freq_bins"]
    for i in range(len(df)):
        ts = pd.Timestamp(ts_series.iloc[i])
        row: dict = {"freq_bins": fb_series.iloc[i]}
        for c in ref_cols:
            row[c] = df[c].iloc[i]
        lookup[ts] = row
    return lookup


def _declared_badm_columns(md: dict, cfg, md_flat: dict, gas_species) -> list[str]:
    """The BADM descriptor columns one metadata state declares: the expected
    columns to which ``derive_badm`` gives a value from this state, as it
    does on every row read under it (a roughness length, a logger version,
    a tube length the metadata does not give is not a column). Every
    expected column when the descriptors cannot be formed here."""
    from fluxit.output_badm import derive_badm, expected_badm_columns
    expected = expected_badm_columns(md, gas_species or None)
    try:
        slot_seconds = int(float(cfg.get("time.slot_minutes") or DEFAULT_SLOT_SECONDS // 60) * 60)
        values = derive_badm(md, cfg, slot_seconds=slot_seconds,
                             sampling_hz=_safe_sampling_freq(md_flat),
                             gas_species=gas_species or None)
    except Exception as e:  # noqa: BLE001 -- the schema keeps every column then
        logger.warning("The BADM descriptors could not be formed from the metadata "
                       "(%s: %s); every BADM column is written.", type(e).__name__, e)
        return expected
    # A slot's displacement height is derived from its canopy height when
    # the site does not give one (the slot md's ``d``), which the state
    # alone does not carry.
    if values.get("BADM_HEIGHTC") is not None:
        values.setdefault("DISPLACEMENT_HEIGHT", values["BADM_HEIGHTC"])
        if values["DISPLACEMENT_HEIGHT"] is None:
            values["DISPLACEMENT_HEIGHT"] = values["BADM_HEIGHTC"]
    return [c for c in expected if values.get(c) is not None]


def _output_schema_for_view(cfg, view: dict) -> list[str]:
    """The output columns one metadata state produces.

    ``view`` is a ``slot_metadata.metadata_view``. The schema used to be
    built from the base INI alone, so an analyser added by a change-log or
    override row -- or a second one that changes the instrument suffixes --
    had its columns decided per slot and missing from the header, and the
    writer, which writes only header columns, dropped them.
    """
    from fluxit.steps.flux.planar_fit_io import PLANAR_FIT_METHODS

    base_meta = view
    md_flat_base = view["flat"]
    slot_res_keys: list[str] = []
    try:
        possible_vars: set[str] = set()
        suffix_map = _build_species_suffix_map(base_meta)

        last_profile_key: str | None = None
        last_vid: str | None = None
        bases_by_handle: dict[str, set[str]] = {}
        left_out = leave_out.hf_names(cfg)
        for prof_key, prof in (base_meta.get("profiles") or {}).items():
            last_profile_key = prof_key
            parsed = parse_profile(prof)
            for vid in parsed["vids"]:
                last_vid = vid
                if vid.startswith("TIMESTAMP@"):
                    continue
                _col, base, _inst_full, handle = vid_to_physical_name(vid)
                if _col in left_out:
                    continue
                bases_by_handle.setdefault(handle or "", set()).add(base)
        # The gas forms the run produces: what the analyser measures, after
        # the first raw step's conversions, which always run (closed path:
        # MF -> MR, MD-only -> MR with declared cell T and P), as
        # convert_gas_mf_to_mr.converted_gas_bases mirrors them. A form the
        # analyser and the conversions never produce is not a column.
        from fluxit.instruments import gas_path_type
        from fluxit.steps.raw.convert_gas_mf_to_mr import converted_gas_bases
        instruments = base_meta.get("instruments") or {}
        vid_blocks = base_meta.get("vids") or {}
        vid_blocks = vid_blocks if isinstance(vid_blocks, dict) else {}
        for handle, bases in bases_by_handle.items():
            conv = converted_gas_bases(handle, sorted(bases),
                                       gas_path_type(instruments, handle) or "closed",
                                       vid_blocks)
            bases_by_handle[handle] = {conv.get(b, b) for b in bases}
        for handle, bases in bases_by_handle.items():
            suffix = suffix_map.get(handle, "")
            for base in bases:
                possible_vars.add(f"{base}@{suffix}" if suffix else base)
        # Steps switched on (configuration), each read with its driver's
        # default: a column a switched-off step would make is not written.
        from fluxit.columns import is_diagnostic_column
        from fluxit.steps.flux.spectral_corrections import (
            per_variable_keys_set,
            spectral_correction_on,
        )
        despike_on = _step_on(cfg, "raw.despike_raw_data", _D_DESPIKE)
        abslim_on = _step_on(cfg, "raw.filter_physical_thresholds", _D_ABSLIM)
        diag_on = _step_on(cfg, "raw.filter_diagnostic_flags", _D_DIAG)
        qc_on = _step_on(cfg, "raw.run_qc_tests", _D_QC)
        timelag = timelag_method(cfg)
        scf_method_on = per_variable_keys_set(cfg)
        wpl_on = _step_on(cfg, "flux_computation.compensate_density_fluctuations", _D_WPL)
        wd_filter_on = _step_on(cfg, _WD_FILTER_KEY, _D_WD_FILTER)
        tilt = _step_method(cfg, "raw.correct_anemometer_tilt", _D_TILT)
        # Which instruments declare a diagnostic (metadata): the diagnostic
        # counts need one to count from.
        diag_handles = {h for h, bases in bases_by_handle.items()
                        if any(is_diagnostic_column(f"{b}@{h}" if h else b) for b in bases)}
        sonic_diag = any("W" in bases_by_handle.get(h, ()) for h in diag_handles)

        def _gas_has_diag(species: str) -> bool:
            return any((parse_species_form(b) or (None, None))[0] == species
                       for h in diag_handles for b in bases_by_handle.get(h, ()))
        # A sonic that logs the speed of sound and no temperature gets one
        # derived by the first raw step (derive_sonic_temperature): the
        # schema lists it, or the writer, which writes header columns only,
        # would drop the derived temperature's statistics.
        for handle, bases in bases_by_handle.items():
            if "SOS" in bases and "T_SONIC" not in bases:
                suffix = suffix_map.get(handle, "")
                possible_vars.add(f"T_SONIC@{suffix}" if suffix else "T_SONIC")
        stats_suffixes = ["SIGMA", "MIN", "MAX", "COUNT", "MISSING"]
        # Per-variable IPT statistics (Vitale et al. 2020 + RFlux qcStat extras).
        # Source 3 (Aberrant structural changes) + qcStat informational metrics.
        qc_metric_suffixes = [
            "HF5_STAT", "HF10_STAT",
            "HD5_STAT", "HD10_STAT",
            "KID_STAT", "KID0_STAT",
            "SKEW_STAT", "KURT_STAT",
            "AL1_STAT", "DDI_STAT", "DIP_STAT",
        ]
        # Per-flux QC statistics. Sources 1, 2, 5 + qcStat extras (N0, COV).
        # Emitted with flux symbols H | FC | LE | TAU as the first token.
        qc_flux_metric_suffixes = [
            "FMR_STAT", "LGD_STAT",
            "LSR_STAT",
            "M98_STAT",
            "N0_STAT",
            "COV_STAT",
            "FOKEN_STAT",
        ]
        # Per-test threshold flags (e.g. <col>_FMR_FLAG) are not emitted by
        # the current QC battery — tests produce stats only; threshold
        # evaluation is a separate, future step. The corresponding columns
        # are intentionally absent from the output schema.

        _WIND_BASES = {"U", "V", "W"}

        def _append_unique(seq: list[str], key: str, seen: set[str]) -> None:
            if key not in seen:
                seq.append(key)
                seen.add(key)

        from fluxit.steps.stats.statistics import _is_science_column

        seen: set[str] = set()
        vars_sorted = sorted(possible_vars)

        # Science variables: full stats + QC + spike counts
        science_vars = [v for v in vars_sorted if _is_science_column(v)]
        aux_vars = [v for v in vars_sorted if not _is_science_column(v)]

        for v in science_vars:
            v_out = _map_output_base(v)
            _append_unique(slot_res_keys, v_out, seen)
            for sfx in stats_suffixes:
                _append_unique(slot_res_keys, f"{v_out}_{sfx}", seen)

        # Gas species short names for spike/NREX columns
        gas_species = sorted({parse_species_form(column_base(v))[0]
                              for v in science_vars
                              if parse_species_form(column_base(v))[0]})

        # Spike columns: use species short name for gases, base name for sonic vars
        spike_vars = ["U", "V", "W", "T_SONIC"] + gas_species
        if despike_on:
            for sv in spike_vars:
                _append_unique(slot_res_keys, f"{sv}_NUM_SPIKES", seen)
                _append_unique(slot_res_keys, f"{sv}_SPIKE_NREX", seen)

        # The drift correction's per-slot gain and absorptance offset, one
        # pair per gas, when the method that has them is on (fratini14; the
        # `offset` method shifts the mean and has neither).
        drift_method = str(cfg.get("raw.correct_concentration_drift") or _D_DRIFT).lower()
        if drift_method in {"fratini14", "fratini14_gain"}:
            for gs in gas_species:
                _append_unique(slot_res_keys, f"{gs}_DRIFT_GAIN", seen)
                _append_unique(slot_res_keys, f"{gs}_DRIFT_OFFSET", seen)

        # Where the slot's sonic temperature came from: logged | derived_sos
        _append_unique(slot_res_keys, "T_SONIC_SOURCE", seen)
        # Timelag columns per gas species + run-level method label; the
        # per-gas columns only with a time-lag method on, and the RH class
        # and the donor gas only under the optimised method that has them.
        from fluxit.steps.flux.timelag_io import OPTIMIZED_METHODS
        _append_unique(slot_res_keys, "TIMELAG_DETECTION_METHOD", seen)
        tlag_sfx = ["TLAG_ACTUAL", "TLAG_USED", "TLAG_NOMINAL", "TLAG_MIN", "TLAG_MAX",
                    "TLAG_DEF", "TLAG_METHOD", "TLAG_CLASS", "TLAG_DONOR", "TLAG_DECISION"]
        if timelag not in _STEP_OFF:
            for gs in gas_species:
                for sfx in tlag_sfx:
                    if sfx in ("TLAG_CLASS", "TLAG_DONOR") and timelag not in OPTIMIZED_METHODS:
                        continue
                    _append_unique(slot_res_keys, f"{gs}_{sfx}", seen)

        for v in science_vars if qc_on else ():
            v_out = _map_output_base(v)
            for sfx in qc_metric_suffixes:
                _append_unique(slot_res_keys, f"{v_out}_{sfx}", seen)
        # Per-flux QC keys (FMR, LGD, LSR, M98, N0, COV) keyed by flux symbol:
        # H, TAU and one per gas of the run (FC, LE, F<gas>), the symbols the
        # QC battery itself files under. COV is only emitted for scalar fluxes.
        from fluxit.steps.raw.qc_tests._common import flux_symbol_for
        qc_flux_names: list[str] = ["H", "TAU"]
        for sp in gas_species:
            sym = flux_symbol_for(sp)
            if sym not in qc_flux_names:
                qc_flux_names.append(sym)
        for flux_name in qc_flux_names if qc_on else ():
            for sfx in qc_flux_metric_suffixes:
                if sfx == "COV_STAT" and flux_name == "TAU":
                    continue
                _append_unique(slot_res_keys, f"{flux_name}_{sfx}", seen)
        # The QC count of sonic diagnostic errors needs a sonic diagnostic.
        if qc_on and sonic_diag:
            _append_unique(slot_res_keys, "SA_DIAG_ZERO_COUNT", seen)

        # Auxiliary variables: median only
        for v in aux_vars:
            # Diagnostics are consumed (screening, QC counts) and then
            # dropped — they never appear as output summaries.
            if is_diagnostic_column(v):
                continue
            v_out = _map_output_base(v)
            _append_unique(slot_res_keys, v_out, seen)

        # The partition is driven by evaporation, so without a water
        # measurement there is no Stefan flow to separate and the columns
        # would be empty in every row -- which is the placeholder pattern
        # this output has just been cleared of.
        _has_water = any(
            (parse_species_form(column_base(v)) or (None, None))[0] == "H2O"
            for v in science_vars)
        # The spectral correction factors, and the path each took (and why),
        # with a correction on. Every method has the path since fluxit-147:
        # a flux whose factor is missing is published uncorrected and its
        # path says so ("uncorrected"), under moncrieff97 and massman00 too.
        # Per flux: a flux whose method is off has none of them. With a
        # per-variable method key set, every flux also says its method.
        for v in science_vars:
            base = column_base(v)
            v_form = (parse_species_form(base) or (None, None))[1]
            spectral_on = spectral_correction_on(cfg, v)
            for flux_name in _scf_flux_names(v):
                if spectral_on:
                    _append_unique(slot_res_keys, f"{flux_name}_SCF", seen)
                    _append_unique(slot_res_keys, f"{flux_name}_SCF_PATH", seen)
                    _append_unique(slot_res_keys, f"{flux_name}_SCF_PATH_REASON", seen)
                if scf_method_on:
                    _append_unique(slot_res_keys, f"{flux_name}_SCF_METHOD", seen)
                # The two transport mechanisms the flux is split into, which
                # sum to it (steps/flux/stefan_partition.py). Emitted for the
                # gas fluxes only: LE and ET are the water flux in other
                # units and would repeat FH2O's partition.
                if flux_name.startswith("F") and _has_water:
                    _append_unique(slot_res_keys, f"{flux_name}_NDIFF", seen)
                    _append_unique(slot_res_keys, f"{flux_name}_DIFF", seen)
                    # The water-vapour flux the gas's WPL dilution term used
                    # (the H2O column's output name); not for the water flux
                    # itself, whose WPL is self-referencing. Only for a gas
                    # measured as a molar density with the density
                    # correction on: a mixing ratio has no WPL term.
                    if flux_name != "FH2O" and v_form == "MD" and wpl_on:
                        _append_unique(slot_res_keys, f"{flux_name}_WPL_H2O_SOURCE", seen)
                # Which WPL terms the flux carries (fluxes._matter_wpl): with
                # or without water on the site, since an open-path gas
                # without a water-vapour flux keeps the thermal term alone.
                if flux_name.startswith("F") and v_form == "MD" and wpl_on:
                    _append_unique(slot_res_keys, f"{flux_name}_WPL_TERMS", seen)
        if _has_water:
            _append_unique(slot_res_keys, "W_STEFAN", seen)
            # The water-vapour flux that formed w'q' in the humidity
            # correction of H, ``<H2O column>:wpl`` or ``<H2O column>:raw``.
            _append_unique(slot_res_keys, "H_HUMCORR_H2O_SOURCE", seen)

        # The MF -> MR conversion is already in the gas forms above
        # (possible_vars); no MF column is renamed here any more.
        mr_vars: list[str] = []

        for axis in ("w", "u", "t") if qc_on else ():
            _append_unique(slot_res_keys, f"{axis.upper()}_ITC_STAT", seen)

        # ITC_FLAG_* and qc.flag.overall.* are not emitted by the current
        # QC battery (no threshold-evaluation step yet); see _map_qc_label.

        _append_unique(slot_res_keys, "WD", seen)
        _append_unique(slot_res_keys, "WD_MAG", seen)
        _append_unique(slot_res_keys, "WD_SIGMA", seen)
        _append_unique(slot_res_keys, "WS", seen)
        _append_unique(slot_res_keys, "WS_MAX", seen)
        # Pre-rotation wind component means (EP-aligned).
        _append_unique(slot_res_keys, "U_UNROT", seen)
        _append_unique(slot_res_keys, "V_UNROT", seen)
        _append_unique(slot_res_keys, "W_UNROT", seen)
        # The double rotation's angles (ROT_YAW / ROT_PITCH in the FLUXNET
        # profile) only under a rotation that is not the planar fit, whose
        # own angles follow; with rotation "none" there are none.
        if tilt not in _STEP_OFF and tilt not in PLANAR_FIT_METHODS:
            _append_unique(slot_res_keys, "ROTATION_DOUBLE_THETA", seen)
            _append_unique(slot_res_keys, "ROTATION_DOUBLE_PHI", seen)
        if tilt in PLANAR_FIT_METHODS:
            # HARMONICS is the order of the continuous fit's surface
            # (``sectors = continuous``), empty for a sector fit.
            for k in ("YAW", "PITCH", "ROLL", "W_OFFSET", "W_RESIDUAL", "RMSE",
                      "SECTOR", "FALLBACK", "HARMONICS"):
                _append_unique(slot_res_keys, f"ROTATION_PLANAR_FIT_{k}", seen)
            # A slot whose period has no plane falls back to the double
            # rotation (fallback "neighbour" or "double") and writes its
            # angles (fluxit-218). After the planar fit's, so the FLUXNET
            # profile, where both are ROT_YAW / ROT_PITCH, keeps its order;
            # where no slot falls back they stay empty, as every column the
            # configuration switches on (fluxit-089).
            pf_fallback = str(cfg.get("raw.correct_anemometer_tilt.planar_fit.fallback")
                              or DEFAULT_PLANAR_FIT_FALLBACK).lower()
            if pf_fallback in {"neighbour", "double"}:
                _append_unique(slot_res_keys, "ROTATION_DOUBLE_THETA", seen)
                _append_unique(slot_res_keys, "ROTATION_DOUBLE_PHI", seen)

        # Flux output columns
        _append_unique(slot_res_keys, "H", seen)
        if _has_water:
            # LE and ET are the water flux in energy and depth units.
            _append_unique(slot_res_keys, "LE", seen)
            _append_unique(slot_res_keys, "ET", seen)
        for v in vars_sorted + mr_vars:
            base = column_base(v)
            species, form = parse_species_form(base)
            if species and form in {"MR", "MF", "MD"}:
                suffix = v.split("@", 1)[1] if "@" in v else ""
                flux_name = _SPECIES_FLUX_NAME.get(species, f"F{species}")
                if suffix:
                    _append_unique(slot_res_keys, f"{flux_name}@{suffix}", seen)
                else:
                    _append_unique(slot_res_keys, flux_name, seen)

        # Turbulence / micromet columns
        _append_unique(slot_res_keys, "USTAR", seen)
        _append_unique(slot_res_keys, "TAU", seen)
        _append_unique(slot_res_keys, "MO_LENGTH", seen)
        _append_unique(slot_res_keys, "ZL", seen)

        # Thermodynamic columns. TA / PA / RH are written as the values used
        # (TA_USED, ...); the rest keep their names until FLUXNET aliasing.
        for td_key in ("TA", "TA_SOURCE", "PA", "RH", "E", "ES", "RHO_AIR", "RHO_CP", "LAMBDA",
                        "RHO_D", "RHO_W", "Q", "SIGMA",
                        # EP-aligned thermo extras (renamed by FLUXNET aliasing).
                        "VA", "PD", "VD", "AIR_CP",
                        # "dry_air" where e was unknown (task 079).
                        "AIR_DENSITY_ASSUMPTION"):
            mapped = _TD_USED_NAMES.get(td_key) or _map_output_base(td_key)
            _append_unique(slot_res_keys, mapped, seen)

        # NREX columns: per-variable filter stages
        # ABSLIM with the plausibility screening on; DIAG with the diagnostic
        # filter on and a diagnostic declared on the instrument of the variable.
        nrex_vars = ["U", "V", "W", "T_SONIC"] + gas_species
        for nv in nrex_vars if abslim_on else ():
            _append_unique(slot_res_keys, f"{nv}_ABSLIM_NREX", seen)
        for nv in nrex_vars if diag_on else ():
            if sonic_diag if nv in {"U", "V", "W", "T_SONIC"} else _gas_has_diag(nv):
                _append_unique(slot_res_keys, f"{nv}_DIAG_NREX", seen)
        # The sector filter's whole-record count, with the filter on.
        if wd_filter_on:
            _append_unique(slot_res_keys, "WD_FILTER_NREX", seen)

        # Gas mean concentrations (FLUXNET: CO2, CO2_DRY, CO2_MD per species)
        for v in vars_sorted + mr_vars:
            base = column_base(v)
            species, form = parse_species_form(base)
            if not species or form not in {"MR", "MF", "MD"}:
                continue
            suffix = v.split("@", 1)[1] if "@" in v else ""
            # _MD only where the analyser measures molar density: one
            # back-calculated from a mixing ratio or mole fraction is not a
            # result, and nothing computes it.
            for out_sfx in ("", "_DRY") + (("_MD",) if form == "MD" else ()):
                gas_col = f"{species}{out_sfx}@{suffix}" if suffix else f"{species}{out_sfx}"
                _append_unique(slot_res_keys, gas_col, seen)

        # As-measured EP-aligned _MEAS_ univariate stats per gas species.
        gas_by_handle: dict[str, set[str]] = {}
        for v in vars_sorted:
            base = column_base(v)
            species, form = parse_species_form(base)
            if not species or form not in {"MR", "MF", "MD", "MMR", "MMF", "MMD"}:
                continue
            handle = v.split("@", 1)[1] if "@" in v else ""
            gas_by_handle.setdefault(handle, set()).add(species)
        species_seen: set[str] = set()
        for species_set in gas_by_handle.values():
            species_seen.update(species_set)
        for sp in sorted(species_seen):
            for sfx in ("MEDIAN", "P25", "P75", "SIGMA", "SKW", "KUR"):
                _append_unique(slot_res_keys, f"{sp}_MEAS_{sfx}", seen)
            _append_unique(slot_res_keys, f"{sp}_MEAS_TYPE", seen)

        # Post-pipeline upper-triangle covariance matrix
        # (time-lag-aligned — flux-relevant).  Sonic columns U/V/W/T_SONIC
        # plus one entry per gas species. EP-aligned naming: gas operands
        # carry ``_MEAS`` suffix; pairs containing W put W first. The
        # EP-aligned W_<scalar>_COV subset is naturally part of this set.
        sonic_tokens = ("U", "V", "W", "T_SONIC")
        gas_tokens = sorted(species_seen)
        all_tokens = list(sonic_tokens) + gas_tokens

        def _ep_cov_token(t: str) -> str:
            return f"{t}_MEAS" if t in species_seen else t

        for i, tok_i in enumerate(all_tokens):
            for tok_j in all_tokens[i + 1:]:
                if tok_i == tok_j:
                    continue
                if tok_i == "W" or tok_j == "W":
                    if tok_j == "W":
                        a, b = tok_j, tok_i
                    else:
                        a, b = tok_i, tok_j
                else:
                    a, b = sorted((tok_i, tok_j))
                _append_unique(slot_res_keys,
                                f"{_ep_cov_token(a)}_{_ep_cov_token(b)}_COV",
                                seen)

        # ── EP-FLUXNET schema augmentation ──
        # Apply the same renames the per-slot ``apply_fluxnet_aliases``
        # pass uses, then prepend the timestamp columns and append the
        # derived columns. Keeps the writer's column order EP-aligned.
        if str(cfg.get("units.output_profile") or _D_PROFILE).upper() == "FLUXNET":
            slot_res_keys = _fluxnet_align_schema(
                slot_res_keys, cfg, gases=gas_species,
                diag_filtered=diag_on and bool(diag_handles))
            # BADM block — gas-agnostic, depends on metadata. Append after
            # the FLUXNET aliasing so renames don't shadow these names. A
            # descriptor the metadata does not declare is not a column.
            from fluxit.metadata import build_md_struct
            badm_cols = _declared_badm_columns(build_md_struct(md_flat_base), cfg,
                                               md_flat_base, gas_species)
            seen_set = set(slot_res_keys)
            for c in badm_cols:
                if c not in seen_set:
                    slot_res_keys.append(c)
                    seen_set.add(c)
        # Last, so no existing column moves: why a row has no flux.
        if NO_FLUX_REASON_COLUMN not in slot_res_keys:
            slot_res_keys.append(NO_FLUX_REASON_COLUMN)
    except Exception as e:
        ctx_parts: list[str] = []
        if "last_profile_key" in locals() and last_profile_key:
            ctx_parts.append(f"profile={last_profile_key}")
        if "last_vid" in locals() and last_vid:
            ctx_parts.append(f"vid={last_vid}")
        ctx = "; ".join(ctx_parts) if ctx_parts else "context=unknown"
        raise RuntimeError(
            "Failed to build output metric schema from metadata/profiles; "
            "this would produce empty outputs. Check profile definitions and VIDs. "
            f"{ctx}. Original error: {type(e).__name__}: {e}"
        ) from e
    return slot_res_keys


def _output_schema(cfg, views: list[dict], biomet: BiometBundle | None = None) -> list[str]:
    """The output columns of a record: every column any of its metadata
    states produces, in first-seen order, then the biomet's
    (``_biomet_output_columns`` against those). Every one is written; the
    run summary names those no slot fills (``OrderedWriter.unfilled_columns``)."""
    keys: list[str] = []
    seen: set[str] = set()
    for view in views:
        for key in _output_schema_for_view(cfg, view):
            if key not in seen:
                keys.append(key)
                seen.add(key)
    for key in _biomet_output_columns(biomet, frozenset(seen)):
        if key not in seen:
            keys.append(key)
            seen.add(key)
    if not keys:
        if not any(v.get("profiles") for v in views):
            raise SettingRefusal(
                "No profiles found in metadata; this would produce empty outputs. "
                "Add [profile.*] sections and set metadata.defaults.profile_id."
            )
        raise SettingRefusal(
            "No output metrics were generated from metadata/profiles; "
            "this would produce empty outputs. Check profile definitions and VIDs."
        )
    return keys


def _storage_height_at(source):
    """The single-point storage height of each slot, as a callable: the
    anemometer height in the metadata that slot is read under
    (``_resolve_storage_height``). One height for the whole record scaled the
    storage term of every slot after a sonic was moved by the old height."""
    if isinstance(source, SlotMetadata):
        heights: dict[int, float | None] = {}

        def z_at(ts: int) -> float | None:
            i = source.state_index_at(ts)
            if i not in heights:
                heights[i] = _resolve_storage_height(source.state(i))
            return heights[i]
        return z_at
    return lambda ts: _resolve_storage_height(slot_metadata_at(source, ts)[0])


def _record_view(store_md: SlotMetadata) -> dict:
    """The metadata view of the state that covers most of the store's slots."""
    if not len(store_md):
        raise StoreRefusal("The store holds no metadata timeline. Re-onboard it "
                           "(`fluxit onboard`).")
    return metadata_view(store_md.state(store_md.dominant_state_index()))


def _record_choice(store_md: SlotMetadata, choose, what: str):
    """``choose(view)`` for the state most slots are read under.

    A record-wide model -- the spectral assessment, the planar fit, the
    time-lag windows -- is fitted once, while a record's metadata can differ
    between periods. The state covering most slots decides, and a warning
    names every other answer and how many slots it would have applied to,
    instead of the base INI deciding silently.
    """
    view = _record_view(store_md)
    dominant = store_md.dominant_state_index()
    chosen = choose(view)
    counts = store_md.slot_counts()
    others: dict[str, int] = {}
    for i in range(store_md.n_states):
        if i == dominant:
            continue
        alt = choose(metadata_view(store_md.state(i)))
        if alt != chosen:
            others[repr(alt)] = others.get(repr(alt), 0) + counts.get(i, 0)
    if others:
        logger.warning(
            "The %s differs between periods of the store. It is taken from the "
            "metadata of %d slot(s): %r. Other periods would give: %s.",
            what, counts.get(dominant, 0), chosen,
            "; ".join(f"{k} ({n} slot(s))" for k, n in others.items()))
    return chosen


def _record_column_map(cfg, store_md: SlotMetadata) -> dict[str, str]:
    """``_build_column_map`` for the store's record (``_record_choice``)."""
    return _record_choice(store_md, lambda v: _build_column_map(cfg, v),
                          "spectral assessment's column map")


def _init_pool_worker(md_index: dict | None = None,
                      project_id: str | None = None,
                      reuse_cache: dict | None = None,
                      biomet: "BiometBundle | None" = None,
                      slots_finished=None) -> None:
    """Prepare one ProcessPoolExecutor worker: cap BLAS threads, cache shared state.

    **BLAS threads.** FluxIT parallelizes slots across processes, and each
    worker's numpy/scipy stack would otherwise spawn ``cpu_count`` BLAS threads
    by default. With N workers that's N² thread oversubscription — measured
    ~10x slowdown on a 24-cpu Slurm allocation. Setting these env vars in the
    worker (before the first BLAS-touching call) caps every BLAS implementation
    at one thread per worker, which is what we actually want when the
    parallelism is at the process level. ``setdefault`` so an explicit outer
    override (e.g. an sbatch script that wants 2 BLAS threads per worker on a
    12-worker pool) wins.

    **Shared state.** ``md_index``, ``project_id``, ``reuse_cache`` and
    ``biomet`` are constant for the whole run and read-only in the worker, but
    used to be passed as arguments to every ``ex.submit``. ``ProcessPoolExecutor``
    pickles submitted arguments per task, so a 2841-entry reuse cache was
    serialized once per slot — quadratic in slot count, and paid on the
    orchestrator thread, which serialized the whole pipeline. Passing them
    through ``initargs`` moves that to once per worker.

    ``slots_finished``, a ``multiprocessing.Value`` the parent reads, counts
    the slots this worker finishes inside its day batches
    (:func:`_count_slot_finished`).

    Called with no arguments this is a pure BLAS-capping call and leaves any
    previously cached state untouched, so existing callers keep working.
    """
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    if md_index is not None:
        _WORKER_STATE["md_index"] = md_index
        _WORKER_STATE["project_id"] = project_id
        _WORKER_STATE["reuse_cache"] = reuse_cache if reuse_cache is not None else {}
        _WORKER_STATE["biomet"] = biomet
        _WORKER_STATE["slots_finished"] = slots_finished


#: Exit status of a process run in which every processed slot failed: the
#: rows say which and why, the status says that nothing was computed. 0 is a
#: run with at least one result (or nothing to do), 2 a fatal error before or
#: outside the slot loop (the __main__ handler), 3 this.
EXIT_NOTHING_PROCESSED = 3
#: Exit status of a process run in which no slot computed a flux and at least
#: one was skipped by a raw-pipeline gate (``raw.max_missing_percent``
#: excluding a wind component): the rows are written, with their biomet
#: means, but no flux. The error line before it names the counts and reasons;
#: the line "Slots: ..." after "All done" carries them on every run.
EXIT_NO_FLUX = 4
#: Exit status of ``assess spectral-attenuations`` refused because the
#: selection left a gas without an accepted half-hour: nothing is written,
#: and the error line before it names each gas, its counts and the hint
#: (fluxit-205). A run's own assessment goes on instead.
EXIT_NOT_ASSESSED = 5


def _reason_counts(counts: dict[str, int]) -> str:
    """``{"a": 2, "b": 1}`` -> ``"a: 2, b: 1"``; ``"none"`` when empty."""
    return ", ".join(f"{r}: {n}" for r, n in sorted(counts.items())) or "none"


def _check_run_paths(cfg, syscfg, ini_copy_path: pathlib.Path, use_store: bool) -> None:
    """Refuse in words, before anything is computed, a run whose own files
    would pass Windows' path limit (``fluxit.path_limit``, fluxit-250): its
    output and the ``.tmp`` that replaces it, its checkpoint, its copy of the
    project, and the deepest copy of an assessment it keeps beside its
    output -- under the name a run gives what it fits, the longest of the
    station's own (``default``) and the run's; a user's longer name is
    checked when its copy is kept (``store.keep_run_objects``)."""
    from fluxit import path_limit
    from fluxit.atomic import tmp_path
    from fluxit.store import ASSESSMENT_FILES, RUN_ASSESSMENT_PREFIX, run_objects_dir
    from fluxit.writer import checkpoint_file

    output = syscfg.output_path
    path_limit.check(tmp_path(output), "its output file")
    path_limit.check(checkpoint_file(syscfg), "its output's checkpoint")
    path_limit.check(ini_copy_path, "its copy of the project")
    if not use_store:
        return
    run_name = RUN_ASSESSMENT_PREFIX + "YYYYmmddTHHMMSSZ"
    longest = max(ASSESSMENT_FILES.values(), key=len)
    path_limit.check(run_objects_dir(output) / str(slot_seconds_of(cfg)) / run_name / longest,
                     "the copies of the assessments it uses")


def _project_store(cfg, ini_path) -> Store:
    """The project's store, opened for reading, for a command that only reads
    it: ``[io] store_dir``, else the one raw source's ``<raw>.fluxit``, as
    ``build_syscfg_from_cfg`` resolves it (which also makes the output folder,
    so it is not called)."""
    base = pathlib.Path(ini_path).resolve().parent
    if cfg.get("io.store_dir"):
        store_dir = _resolve_path_cfg(base, cfg.get("io.store_dir"))
    else:
        entries = raw_data_entries(cfg.get("io.raw_data_dir"))
        if len(entries) != 1:
            raise SettingRefusal("Set [io] store_dir: the store is where the station's "
                                 "variables are read from.")
        raw = _resolve_path_cfg(base, entries[0])
        store_dir = raw.parent / f"{raw.name}.fluxit"
    if not (store_dir / "manifest.json").exists():
        raise StoreRefusal(f"No store at {store_dir}: onboard the station first "
                           "(`fluxit onboard`).")
    return Store.open_for_reading(store_dir)


def main():
    ap = argparse.ArgumentParser(description="FluxIT EC data processing")
    ap.add_argument("command", nargs="*", default=["run"],
                    help="Command: 'run' (default), "
                         "'onboard [ec|biomet]' (both streams when no stream "
                         "is named), 'reduce', 'process', "
                         "'assess <type>' (e.g. 'assess spectral-attenuations'), "
                         "'validate-metadata' (check the metadata timeline and exit), "
                         "'preflight' (check the raw files against their description and exit), "
                         "'defaults' (write, as JSON, what a project that names no method runs "
                         "at this station, and exit), "
                         "'variables' (write, as JSON, the station's science variables and "
                         "which the project leaves out, and exit)")
    ap.add_argument("--project-settings", required=True, help="Path to project INI")
    ap.add_argument("--deep", action="store_true",
                    help="preflight: read every file in full (default: the first file of every "
                         "metadata state and one per day in full, every file cheaply)")
    ap.add_argument("--delete-extent", action="store_true",
                    help="preflight: delete the files the extent findings list (short files from "
                         "acquisition interruptions, files spanning several slots); lists them "
                         "without --yes")
    ap.add_argument("--yes", action="store_true", help="preflight --delete-extent: really delete")
    ap.add_argument("--report", default=None,
                    help="preflight: where to write the JSON report (default "
                         "<output dir>/preflight_report.json); defaults, variables: where "
                         "to write the JSON (default: standard output)")
    ap.add_argument("--name", default=None,
                    help="assess: the name the station keeps the assessment under, at the "
                         "project's averaging period (default: the name the project gives "
                         "that kind, else 'default')")
    ap.add_argument(
        "--log-level",
        choices=["debug", "info", "warning", "error", "critical", "dev", "prod", "production", "deploy"],
        help="Logging level (dev/debug for verbose, prod/info for deployment)",
    )
    args = ap.parse_args()

    # Parse command + optional subcommand
    cmd_parts = args.command if args.command else ["run"]
    command = cmd_parts[0]
    subcommand = cmd_parts[1] if len(cmd_parts) > 1 else None

    _VALID_COMMANDS = {"run", "onboard", "reduce", "process", "assess",
                       "validate-metadata", "preflight", "defaults", "variables"}
    if command not in _VALID_COMMANDS:
        ap.error(f"Unknown command '{command}'. "
                 f"Valid commands: {', '.join(sorted(_VALID_COMMANDS))}")

    _VALID_ASSESSMENTS = {"spectral-attenuations", "planar-fit", "timelag", "changes"}
    if command == "assess":
        if subcommand is None:
            ap.error("'assess' requires a type. "
                     f"Valid types: {', '.join(sorted(_VALID_ASSESSMENTS))}")
        if subcommand not in _VALID_ASSESSMENTS:
            ap.error(f"Unknown assessment type '{subcommand}'. "
                     f"Valid types: {', '.join(sorted(_VALID_ASSESSMENTS))}")
    if args.name is not None and command != "assess":
        ap.error("--name names the assessment 'assess' writes; it is for 'assess' only.")
    if args.name is not None and not str(args.name).strip():
        ap.error("--name needs a name.")

    # `onboard` takes an optional stream; no stream means every stream. An
    # unrecognised one is an error rather than a shrug: `fluxit onboard biomet`
    # used to run EC onboarding and report success, so a user could believe
    # they had onboarded biomet when nothing of the sort had happened.
    _VALID_STREAMS = {"ec", "biomet"}
    onboard_streams = sorted(_VALID_STREAMS)
    if command == "onboard" and subcommand is not None:
        if subcommand not in _VALID_STREAMS:
            ap.error(f"Unknown stream '{subcommand}' for 'onboard'. "
                     f"Valid streams: {', '.join(sorted(_VALID_STREAMS))} "
                     f"(omit the stream to onboard all of them).")
        onboard_streams = [subcommand]

    # Commands that take no noun at all say so, rather than ignoring it.
    if command in {"reduce", "process", "run", "validate-metadata", "preflight",
                   "defaults", "variables"} and subcommand:
        ap.error(f"'{command}' takes no sub-command (got '{subcommand}').")

    ini_path = args.project_settings
    cfg_flat = load_project_settings(ini_path)
    cfg = normalize_cfg(cfg_flat, ini_path)
    cfg["__ini_path__"] = ini_path
    if args.name is not None:
        cfg["_assess_name"] = str(args.name).strip()

    # `defaults` says what a project that names no method runs at this
    # station, as JSON, and touches nothing (fluxit-209).
    if command == "defaults":
        from fluxit.defaults import station_defaults
        text = json.dumps(station_defaults(cfg), indent=2) + "\n"
        if args.report:
            pathlib.Path(args.report).write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        return
    # `variables` lists the station's science variables from its store, each
    # with whether it can be left out and whether the project leaves it out
    # (fluxit.leave_out, fluxit-217), as JSON, and touches nothing.
    if command == "variables":
        text = json.dumps(leave_out.station_variables(cfg, _project_store(cfg, ini_path)),
                          indent=2) + "\n"
        if args.report:
            pathlib.Path(args.report).write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        return

    level = _parse_log_level(args.log_level or cfg.get("logging.level") or cfg.get("logging.mode"))
    _configure_log_level(level)
    cfg["__log_level__"] = level
    warn_unread_keys(cfg_flat)

    project_id = str(cfg.get("project.id", "PROJECT"))
    project_version = str(cfg.get("project.version", "0"))

    base_meta_path = cfg.get("metadata.base_file")
    if not base_meta_path:
        raise SettingRefusal("Missing [metadata].base_file (site metadata INI).")
    base_meta_abs = str(_resolve_path_cfg(pathlib.Path(ini_path).parent, base_meta_path))
    base_meta = load_metadata_base_ini(base_meta_abs)

    changes_path = cfg.get("metadata.changes.path")
    changes_fmt = cfg.get("metadata.changes.format", "wide")
    base_dir = pathlib.Path(ini_path).parent
    types_path = cfg.get("metadata.types_file")
    types_map = load_metadata_types(types_path, base_dir)
    # User correction layer (same file formats as the change log); applied
    # with precedence over base + changes — see build_md_index.
    overrides_path = cfg.get("metadata.overrides.path")
    overrides_fmt = cfg.get("metadata.overrides.format", "wide")
    md_index = build_md_index(base_meta,
                              load_metadata_changes(changes_path, base_dir, changes_fmt),
                              types_map,
                              overrides=load_metadata_changes(
                                  overrides_path, base_dir, overrides_fmt))

    # ── Metadata validation gate ─────────────────────────────────────
    # The timeline is validated ONCE, up front, instead of each consumer
    # defending itself per slot. Policy: [metadata] validation =
    # strict (default: errors abort) | warn (errors logged, run continues)
    # | off. The 'validate-metadata' command always prints the full
    # report and exits (0 if no errors, 2 otherwise).
    validation_policy = str(cfg.get("metadata.validation") or DEFAULT_METADATA_VALIDATION).lower()
    if command == "validate-metadata" or validation_policy not in {"off", "none", "skip"}:
        from fluxit.metadata_validation import validate_md_index
        from fluxit.units import _build_unit_registry
        report = validate_md_index(md_index,
                                   ureg=_build_unit_registry(cfg, ini_path),
                                   cfg=cfg)
        if command == "validate-metadata":
            print(report.render())
            sys.exit(0 if not report.errors else 2)
        for f in report.warnings:
            logger.warning("metadata [%s] %s: %s", f.code, f.subject, f.message)
        for f in report.infos:
            logger.info("metadata [%s] %s: %s", f.code, f.subject, f.message)
        if report.errors:
            if validation_policy == "warn":
                logger.warning("Metadata validation found errors "
                               "(continuing: [metadata] validation = warn):\n%s",
                               report.render())
            else:
                raise SettingRefusal("Metadata validation failed - fix the "
                                     "metadata or set [metadata] validation = "
                                     "warn to override:\n" + report.render())

    from fluxit.context import build_run_context
    cfg["_run_ctx"] = build_run_context(cfg, base_meta)

    md_flat_base = base_meta["flat"].copy()
    if "file_name_template" not in md_flat_base:
        # Project settings first, then the metadata pair's own [project]
        # section — where the .ghg scraper emits the template it derived
        # from the archive names.
        tmpl = (cfg.get("project.file_name_template")
                or md_flat_base.get("project.file_name_template"))
        if tmpl:
            md_flat_base["file_name_template"] = tmpl
        else:
            raise SettingRefusal("file_name_template missing in [project] or global metadata.")

    syscfg = build_syscfg_from_cfg(cfg, ini_path)

    # Resolve SysCfg values into cfg so slot_task doesn't need syscfg
    cfg["_output_path"] = str(syscfg.output_path)
    cfg["_output_dir"] = str(syscfg.output_path.parent)
    cfg["_slot_seconds"] = syscfg.slot_seconds

    # ── Pre-flight: the raw files against their description ──
    # (docs/design/onboarding-preflight.md). The command prints the report,
    # writes the JSON for a UI and exits 0 or 2; the gate below runs the cheap
    # checks before onboarding under [metadata] preflight = strict | warn | off.
    if command == "preflight":
        from fluxit.preflight import delete_files, run_preflight
        report = run_preflight(cfg, md_index, syscfg, deep=bool(args.deep))
        print(report.render())
        out_json = pathlib.Path(args.report) if args.report else syscfg.output_path.parent / "preflight_report.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        report.write_json(out_json)
        print(f"JSON report: {out_json}")
        if args.delete_extent:
            paths = delete_files(report, sources_of(syscfg), syscfg.output_path.parent, yes=bool(args.yes))
            if args.yes:
                print(f"Deleted {len(paths)} file(s); manifest: {syscfg.output_path.parent / 'preflight_deleted.txt'}")
            else:
                print(f"{len(paths)} file(s) would be deleted (add --yes):")
                for p in paths:
                    print(f"  {p.name}")
        sys.exit(0 if not report.errors else 2)

    plan = plan_store_use(cfg, syscfg, command)
    needs_store = plan.needs_store

    # ── Onboard-only command ──
    if command == "onboard":
        if "ec" in onboard_streams:
            from fluxit.preflight import gate as _preflight_gate
            _preflight_gate(cfg, md_index, syscfg)
        _onboard_command(cfg, md_index, syscfg, ini_path,
                         streams=onboard_streams)
        return

    # ── Reduce-only command ──
    if command == "reduce":
        _reduce_command(cfg, md_index, syscfg, ini_path)
        return

    # ── Assess command ──
    if command == "assess":
        if subcommand == "spectral-attenuations":
            from fluxit.steps.flux.spectral_assessment import NoAcceptedHalfHour
            try:
                _assess_command(cfg, syscfg, on_its_own=True)
            except NoAcceptedHalfHour as exc:
                # A controlled failure, not a crash: one line, no traceback,
                # its own exit status (fluxit-205).
                logger.error("%s Exit status %d.", exc, EXIT_NOT_ASSESSED)
                sys.exit(EXIT_NOT_ASSESSED)
        elif subcommand == "planar-fit":
            _assess_planar_fit_command(cfg, syscfg)
        elif subcommand == "timelag":
            _assess_timelag_command(cfg, syscfg)
        elif subcommand == "changes":
            _assess_changes_command(cfg, syscfg)
        return

    # ── Run command: onboard when a store is in play ──
    # Onboarding is incremental (unchanged files are skipped by content
    # hash, and reduce re-does only stale slots), so "onboard now" costs a
    # hash pass when nothing changed and never rebuilds an identical store.
    if command == "run" and plan.onboard_now and syscfg.store_dir is not None:
        if plan.ghg:
            logger.info("GHG archives are read through the store; onboarding "
                        "into %s (set io.store_dir to choose the location).",
                        syscfg.store_dir)
        logger.info("Onboarding...")
        from fluxit.preflight import gate as _preflight_gate
        _preflight_gate(cfg, md_index, syscfg)
        _onboard_command(cfg, md_index, syscfg, ini_path,
                         streams=("ec", "biomet"))
        # Onboarding only formats; the products `assess` fits its models to are
        # the reduction's, so `run` chains straight into it. Running one without
        # the other leaves a store that looks complete and has nothing to assess.
        logger.info("Reducing...")
        _reduce_command(cfg, md_index, syscfg, ini_path)
    elif command == "run" and plan.configured and not plan.onboard_now:
        store_present = (syscfg.store_dir / "manifest.json").exists() \
            if syscfg.store_dir is not None else False
        if needs_store and not store_present:
            logger.warning(
                "io.onboard=false but a store-requiring feature or GHG input "
                "needs the store and none exists; the run will likely fail. "
                "Run `python -m fluxit.run onboard ...` first or drop io.onboard=false."
            )
        elif store_present:
            # The store keeps one reduction per averaging period: a project
            # whose period another pipeline's runs never reduced, or reduced
            # under another recipe, has it computed now; onboarding stays
            # off. A period that only has stale slots is left to `reduce`.
            from fluxit.reduce import reduction_status
            status = reduction_status(Store.open(syscfg.store_dir), cfg)
            if not status.exists or status.stale == status.total:
                logger.info("Reducing (%s)...", status.reason)
                _reduce_command(cfg, md_index, syscfg, ini_path)

    # ── Process / Run: a store in play is the data source for ANY method —
    # the store is canonical onboarded data, not an in_situ-only artifact.
    # Raw streaming remains the fallback when no store is configured and the
    # input can be streamed; it is on its way out.
    use_store = (plan.configured
                 and syscfg.store_dir is not None
                 and (syscfg.store_dir / "manifest.json").exists())
    # A project that names no time-lag method runs the default, said here
    # once, before anything that reads the method (fluxit-176): optimized on
    # a reduced record, covmax where there is none to assess.
    if not use_store:
        no_record = "there is no store"
    elif not (Store.open(syscfg.store_dir).reduction_dir_for(slot_seconds_of(cfg))
              / "summary.parquet").exists():
        no_record = (f"the store holds no reduction over {slot_seconds_of(cfg) / 60:g} "
                     "minutes")
    else:
        no_record = None
    name_default_timelag(cfg, no_record)
    # The tilt and the spectral corrections likewise (fluxit-209): the
    # default pipeline's planar fit and in-situ corrections on a reduced
    # record, double rotation and H and TAU after Moncrieff without one.
    from fluxit.steps.flux.spectral_corrections import name_default_spectral
    from fluxit.steps.raw.correct_anemometer_tilt import name_default_tilt
    name_default_tilt(cfg, no_record)
    name_default_spectral(cfg, no_record)

    # The anemometer's coordinate adjustment always runs; a project that
    # switches it off hears once, here, that the key is ignored (fluxit-063).
    from fluxit.steps.raw.adjust_anemometer_coordinates import warn_if_switched_off
    warn_if_switched_off(cfg)

    ureg = _build_unit_registry(cfg, ini_path)
    # Onboarded biomet is preferred over the source CSV: onboarding is where
    # its format and units were resolved. Without a store, the CSV is read
    # directly, as it always was.
    _biomet_store = Store.open(syscfg.store_dir) if use_store else None
    # Past onboarding a store run reads its metadata and its biomet from the
    # store and from nowhere else. A store-less run resolves from the pair.
    if use_store:
        if (_biomet_store.manifest.file_index
                and not _biomet_store.metadata_timeline_path.exists()):
            raise StoreRefusal(
                f"The store at {syscfg.store_dir} holds data but no metadata "
                "timeline. Re-onboard it (`fluxit onboard`).")
        _require_current_onboarding(_biomet_store)
        md_source = SlotMetadata.from_store(_biomet_store)
    else:
        md_source = md_index

    ini_copy_path = run_settings_copy_path(syscfg.output_path, project_id)
    _check_run_paths(cfg, syscfg, ini_copy_path, use_store)
    try:
        ini_abs = pathlib.Path(ini_path).resolve()
        shutil.copyfile(ini_abs, ini_copy_path)
        logger.info("Copied project.ini to: %s", ini_copy_path)
    except Exception as e:
        logger.warning("Could not copy project.ini to output folder: %s", e)

    if use_store:
        from fluxit.reduce import _slot_fingerprints
        from fluxit.timeline import build_timeline_from_store
        logger.info("Processing from store: %s", syscfg.store_dir)
        slots = build_timeline_from_store(syscfg, md_source)
        # Each slot carries what its data is, for the statistics reuse cache:
        # its reduction fingerprint as the store stands NOW -- computed, not
        # read from the manifest, whose record is of the last reduction and a
        # bare `onboard` leaves it behind. The cache this run writes records
        # it; a later run reuses an entry only while the slot's fingerprint
        # is the same.
        # Computed from the reduction's own view of the configuration, which
        # is what the reduction stamps in the manifest.
        slot_identities = _slot_fingerprints(_biomet_store, build_reduction_cfg(cfg))
        for s in slots:
            s.identity = slot_identities.get(s.timestamp)
    else:
        slots = build_timeline(syscfg, md_flat_base, md_index)
    # Only the run's own half-hours are aggregated, each as the whole record
    # would aggregate it: a slot reads its biomet by its own start and no
    # other, and a station's biomet often spans years (long's 54,480
    # half-hours against its 2,920 took 12 s at the start of every run).
    _run_slots = [s.timestamp for s in slots]
    if use_store:
        biomet = load_biomet_bundle(cfg, syscfg, None, store=_biomet_store,
                                    store_only=True, slots=_run_slots)
    else:
        biomet = load_biomet_bundle(cfg, syscfg, md_flat_base, store=None,
                                    slots=_run_slots)
    # What the pipeline leaves out (fluxit.leave_out): refused here, once, if
    # the station cannot honour it; the biomet left out is taken out of the
    # run's biomet, the high-frequency columns where each frame is read.
    _hf_schema = list(_biomet_store.manifest.column_schema) if use_store else None
    _left_out = leave_out.resolve(cfg, _hf_schema, biomet.vars)
    if _left_out:
        leave_out.log_biomet(cfg, _left_out, biomet.vars, _hf_schema or [])
        biomet = leave_out.without_biomet(biomet, _left_out.biomet)
    _set_science_variables(cfg, _hf_schema, md_source, _left_out)
    if not slots:
        logger.info("Nothing to do.")
        return
    # The statistics reuse cache (fluxit.reuse, DESIGN.md D12): this run's
    # cache identity names the folder it writes to and the only folder it
    # reads from; each slot's fingerprint -- the identity, the slot's data,
    # its resolved metadata -- is what an entry is reused on. Store slots get
    # theirs here; a raw-file slot's waits for the file's hash in slot_task.
    from fluxit import reuse as _reuse
    cache_identity = _reuse.cache_identity(cfg)
    cfg["_reuse_identity"] = cache_identity.hex
    reuse_dir = cache_identity.folder(_reuse.write_root(
        cfg, syscfg.store_dir if use_store else None))
    cfg["_reuse_write_dir"] = str(reuse_dir)
    _reuse.write_identity_file(reuse_dir, cache_identity)
    # The air temperature judged per local day (task 086): the verdicts are
    # made here, where the reduction's summary puts every slot of a day in
    # view, and each slot gets its own through its cfg, as the spectra row.
    # The barometer judged over the whole run travels the same way (task 088).
    # Before the fingerprints: with the drift correction on, a slot's
    # verdicts are part of what its entry is reused on (task 087).
    from fluxit.plausibility import SLOT_AIR_CHECKS
    air_checks = (_air_checks_by_slot(cfg, syscfg.store_dir, md_source, slots)
                  if use_store else {})
    logger.info("Statistics cache identity %s (raw pipeline %d): %s",
                cache_identity.hex, cache_identity.parts["raw_pipeline_version"], reuse_dir)

    # ── The time-lag, spectral and planar-fit assessments the steps need ──
    # Each whole-record step uses a saved assessment or fits its own as a new
    # one (``_choose_assessments``, time lag first: a cospectral fit is made
    # under the lags it gives); ``used`` lists them for the copies the run
    # keeps beside its output.
    used: list[dict] = _choose_assessments(cfg, syscfg)[0] if use_store else []

    # The assessments are over and the fluxes start here, in the run's log
    # (fluxit-208): what follows until the pool ends is the flux calculation.
    fluxes_started = time.perf_counter()
    logger.info("%s for %s...", _PHASE_WORDS["fluxes"],
                _slot_count_words(len(slots), slot_seconds_of(cfg)))

    # ── The in-situ spectral correction's per-slot rows ──
    slot_spectra_lookup: dict[pd.Timestamp, dict] | None = None
    from fluxit.steps.flux.spectral_corrections import uses_in_situ
    if uses_in_situ(cfg) and use_store:
        # Pre-cache the column_map in cfg for the slot loop
        cfg["_in_situ_column_map"] = _record_column_map(cfg, md_source)
        # Pre-load spectra.parquet once on the orchestrator; workers will get
        # only their own per-slot row instead of reloading the full 100 MB
        # file every slot (the dominant FluxIT-process cost under in_situ).
        slot_spectra_lookup = _build_slot_spectra_lookup(
            syscfg.store_dir, cfg["_in_situ_column_map"], slot_seconds_of(cfg))

    # ── A fixed copy of every assessment the run uses, beside its output ──
    if used:
        from fluxit.store import keep_run_objects
        record = Store.open(syscfg.store_dir).manifest.reduction_for(slot_seconds_of(cfg))
        kept = keep_run_objects(
            syscfg.output_path, used, run=cfg.get("_run_id"),
            store_reduction=(record.signature or None) if record is not None else None)
        logger.info("The %d assessment(s) this run uses are kept beside its output: %s",
                    len(used), kept.parent)

    # ── The slots' reuse fingerprints, once the assessments are chosen ──
    # The raw phase applies the time-lag and planar-fit assessments' content,
    # which the settings in the cache identity only name: a slot's
    # fingerprint carries that content (fluxit-181), so a refitted
    # assessment recomputes the slots its predecessor's entries hold. Then
    # the cache: store entries are checked against the slots' fingerprints
    # up front, raw-file entries per slot.
    cfg["_reuse_assessments"] = _reuse.assessments_signature(_raw_phase_assessment_files(cfg))
    _stamp_slot_fingerprints(cfg, slots, md_source, cache_identity.hex, air_checks)
    reuse_cache = load_reuse_cache(cfg, slots, syscfg.store_dir if use_store else None,
                                   cache_identity)

    cp = load_checkpoint(syscfg)

    slot_res_keys = _output_schema(cfg, record_views(md_source), biomet)

    # Pick the largest measurement height among configured anemometers; falls
    # back to Site.measurement_height. This is the ``z`` used for EP-style
    # single-point storage (matches EP's E2Col(u)%Instr%height semantic).
    storage_z = _storage_height_at(md_source)

    # A row with no result still carries its slot's TIMESTAMP_START / _END,
    # which the writer derives with the offset in force at that slot: the
    # UTC offset is a timeline key (US-Jo3 changes zone mid-record), and the
    # rows with a result label themselves with the slot's own state, so a
    # failed row must not be stamped with the base state's offset instead.
    def writer_utc_offset(ts: int):
        try:
            return _resolve_utc_offset(slot_metadata_at(md_source, int(ts))[0], cfg)
        except ValueError:
            return None

    # And its NIGHT / SW_IN_POT, from the position in force at that slot, as
    # a row with a result has them (apply_fluxnet_aliases).
    def writer_position(ts: int):
        try:
            flat = slot_metadata_at(md_source, int(ts))[0]
            lat, lon = float(flat["Site.latitude"]), float(flat["Site.longitude"])
        except (KeyError, TypeError, ValueError):
            return None
        return (lat, lon) if np.isfinite(lat) and np.isfinite(lon) else None

    writer = OrderedWriter(syscfg,
                           slots,
                           project_id=project_id,
                           project_version=project_version,
                           slot_res_keys=slot_res_keys,
                           storage_z=storage_z,
                           utc_offset=writer_utc_offset,
                           position=writer_position)
    writer.restore_progress(cp)

    todo_idxs = list(range(writer.next_idx, len(slots)))
    # Every row this run finished, by status and, for the failures, by
    # reason: the exit status below is decided from them.
    statuses: Dict[str, int] = {}
    reasons: Dict[str, int] = {}
    # A row written "ok" by a slot a raw-pipeline gate ended computed no
    # flux: it is counted here as skipped, under the gate's reason.
    skip_reasons: dict[str, int] = {}
    # Where each slot's air temperature came from (TA_USED_SOURCE), for the
    # one line on the slots that took the sonic (fluxit-177).
    ta_sources: list[str] = []

    def _account(row: ResultRow) -> ResultRow:
        source = (row.data or {}).get("TA_USED_SOURCE")
        if row.status == "ok" and isinstance(source, str) and source:
            ta_sources.append(source)
        if row.status == "ok" and row.no_flux_reason:
            # Counted under the reason without the slot's own share, so the
            # slots one filter emptied are one count.
            statuses["no_flux"] = statuses.get("no_flux", 0) + 1
            key = raw_pipeline.no_flux_reason_key(row.no_flux_reason)
            skip_reasons[key] = skip_reasons.get(key, 0) + 1
            return row
        statuses[row.status] = statuses.get(row.status, 0) + 1
        if row.status == "error":
            reasons[str(row.reason)] = reasons.get(str(row.reason), 0) + 1
        elif row.status != "ok":
            skip_reasons[str(row.reason)] = skip_reasons.get(str(row.reason), 0) + 1
        return row

    def _slot_cfg_for(s) -> "Cfg":
        extras: dict[str, Any] = {}
        if slot_spectra_lookup is not None:
            extras["_slot_spectra_row"] = slot_spectra_lookup.get(
                pd.Timestamp(s.timestamp, unit="s"))
        if air_checks:
            extras[SLOT_AIR_CHECKS] = air_checks.get(int(s.timestamp))
        return cfg.copy_with(**extras) if extras else cfg

    # Batch the primary dispatch by day: each task is one day's slots, so a
    # worker reads one daily parquet front to back while the others read
    # different files (see process_day_task). Retry granularity stays
    # per-slot: soft failures inside a day come back as error rows and are
    # resubmitted individually below; a hard worker death loses the day's
    # future and the day is re-dispatched slot-by-slot.
    day_groups: Dict[str, List[int]] = {}
    for i in todo_idxs:
        s = slots[i]
        if s.source == SlotSource.RAW_FILE and s.file_path is None:
            continue
        d_key = datetime.fromtimestamp(s.timestamp, tz=UTC).strftime("%Y-%m-%d")
        day_groups.setdefault(d_key, []).append(i)
    day_groups = _split_day_groups(day_groups, syscfg.num_workers)

    # The slots finished so far, counted by the workers as each slot of a
    # day batch ends and said by a thread here every few seconds: a batch
    # returns its rows only when its last slot is done, so the writer's
    # "Progress: wrote" comes a day's slots late (fluxit-208).
    import multiprocessing
    import threading
    slots_finished = multiprocessing.Value("i", 0)
    progress_stop = threading.Event()
    progress = threading.Thread(
        target=_say_progress, name="fluxit-progress", daemon=True,
        args=(slots_finished, sum(len(v) for v in day_groups.values()),
              slot_seconds_of(cfg), progress_stop))

    # md_index / project_id / reuse_cache / biomet are run constants and
    # read-only in the worker, so they go through initargs (once per worker)
    # rather than through every submit (once per slot). See _init_pool_worker.
    with ProcessPoolExecutor(max_workers=syscfg.num_workers,
                             initializer=_init_pool_worker,
                             initargs=(md_source, project_id, reuse_cache, biomet,
                                       slots_finished)) as ex:
        day_futs: Dict[Any, List[int]] = {}
        for d_key in sorted(day_groups.keys()):
            idxs = day_groups[d_key]
            fut = ex.submit(process_day_task,
                            [(slots[i], _slot_cfg_for(slots[i])) for i in idxs])
            day_futs[fut] = idxs
        progress.start()

        def _checkpoint(wrote: List[ResultRow]) -> None:
            if wrote:
                save_checkpoint(syscfg, Checkpoint(last_written_ts=wrote[-1].timestamp))

        _checkpoint(writer.flush_placeholders())
        _collect_rows(ex, day_futs, slots, _slot_cfg_for, writer, _account, _checkpoint,
                      syscfg.max_retries)
        _checkpoint(writer.flush_placeholders())
    # A run that raises before here leaves the thread to die with the
    # process (a daemon); one that gets here says its last count first.
    progress_stop.set()
    progress.join()
    _say_phase_done("fluxes", fluxes_started)

    # The rows went out as the slots finished; closing the writer writes
    # what is left and the files built from the whole output.
    output_started = time.perf_counter()
    logger.info("%s...", _PHASE_WORDS["output"])
    writer.close()
    _say_phase_done("output", output_started)
    # "ok" is a slot that computed a flux; a slot a gate ended is skipped,
    # though its row is written "ok" with its biomet means as before.
    n_ok = statuses.get("ok", 0)
    n_error = statuses.get("error", 0)
    n_no_flux = statuses.get("no_flux", 0)
    n_skipped = sum(n for s, n in statuses.items() if s not in {"ok", "error"})
    logger.info("All done. Wrote %d rows to %s (%d slot(s) ok, %d failed, %d skipped)",
                writer.next_idx, syscfg.output_path, n_ok, n_error, n_skipped)
    logger.info("Slots: %d computed a flux, %d skipped (%s), %d failed (%s)",
                n_ok, n_skipped, _reason_counts(skip_reasons), n_error,
                _reason_counts(reasons))
    from fluxit.steps.flux.thermodynamics import air_temperature_note
    ta_note = air_temperature_note(ta_sources, slot_seconds_of(cfg) / 60)
    if ta_note:
        logger.info("%s", ta_note)
    # Every column of the schema is written; the ones no half hour filled
    # are named here, whole (fluxit-089).
    unfilled = writer.unfilled_columns()
    if unfilled is None:
        logger.info("Columns with no value in any half hour: not known for a resumed run "
                    "(the rows an earlier process wrote are not read back).")
    elif unfilled:
        logger.info("Columns with no value in any half hour (%d): %s",
                    len(unfilled), ", ".join(unfilled))
    # A value whose conversion for output failed is written missing, its
    # slot stays ok (fluxit-287); the summary names the columns.
    scaling_failed = writer.scaling_failed_columns()
    if scaling_failed:
        logger.warning("Columns written missing where their output scaling failed (%d): %s",
                       len(scaling_failed),
                       ", ".join(f"{k} ({n} slot(s))" for k, n in scaling_failed.items()))
    if n_no_flux and not n_ok:
        # Rows were written, but not one carries a flux: that is not a
        # successful run, and a caller that only sees the status must know.
        logger.error("No slot computed a flux: %d slot(s) skipped (%s), %d failed (%s). "
                     "Exit status %d.", n_skipped, _reason_counts(skip_reasons), n_error,
                     _reason_counts(reasons), EXIT_NO_FLUX)
        sys.exit(EXIT_NO_FLUX)
    if n_error and not n_ok:
        # A run that computed nothing says so where a caller can see it: a
        # failed slot is a row, but every slot failing is the run failing
        # (REPORT-001, finding 12; open since 2026-09-13). Skipped slots
        # (not in the store) are not attempts and do not count either way.
        logger.error("Every one of the %d processed slot(s) failed (%s); nothing was "
                     "computed. Exit status %d.", n_error,
                     ", ".join(f"{r}: {n}" for r, n in sorted(reasons.items())),
                     EXIT_NOTHING_PROCESSED)
        sys.exit(EXIT_NOTHING_PROCESSED)


#: Exit status of a run that ended on an error before or outside the slot
#: loop: a refusal (``fluxit.refusal.Refusal``) or a crash alike.
EXIT_FATAL = 2


def _main_guarded() -> None:
    """``main()`` as ``python -m fluxit.run`` runs it: a controlled refusal
    (``fluxit.refusal.Refusal``) is one ERROR line, "Refused: <reason>", with
    no traceback -- its message is the whole story (fluxit-227); any other
    exception is a crash, logged as "Fatal error during run" with the full
    traceback -- diagnosing failures like the in_situ diag-filter blocker
    required the stack. Both exit with ``EXIT_FATAL``. Set FLUXIT_DEBUG=1 to
    re-raise either and get the native traceback and exit code."""
    from fluxit.refusal import Refusal, refusal_line
    try:
        main()
    except Refusal as exc:
        logger.error("Refused: %s", refusal_line(exc))
        if os.environ.get("FLUXIT_DEBUG"):
            raise
        sys.exit(EXIT_FATAL)
    except Exception:
        logger.exception("Fatal error during run")
        if os.environ.get("FLUXIT_DEBUG"):
            raise
        sys.exit(EXIT_FATAL)


if __name__ == "__main__":
    _main_guarded()
