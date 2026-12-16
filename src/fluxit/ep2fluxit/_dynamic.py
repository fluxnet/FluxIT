"""Convert an EP dynamic metadata CSV to a FluxIT metadata-changes CSV.

EP dynamic metadata is a flat CSV with columns like ``date``, ``time``,
``canopy_height``, ``master_sonic_height``, ``co2_irga_tube_length``, ...
FluxIT's wide-format change log uses dotted keys like
``Site.canopy_height``, ``instrument.A.height``, ``instrument.B.tube_length``
under a single ``timestamp_utc`` column.
"""
from __future__ import annotations

import csv
import dataclasses
import io
import pathlib
from typing import Iterable

import logging

import pandas as pd

from . import _caveats as cav
from ._instruments import ep_path_cm_to_mm, ep_path_key_mm, map_ep_model


@dataclasses.dataclass
class DynamicConvertResult:
    text: str                 # rendered CSV text (or empty if no rows)
    n_rows: int
    log: cav.CaveatLog


# ─────────────────────────────────────────────────────────────────────
# Column mapping. Each EP column maps to one FluxIT dotted key.
# IRGA columns map to a placeholder ``__CO2__`` / ``__H2O__`` token; the
# converter substitutes the actual handle (A/B/C/...) from the species-to-
# handle map provided by the metadata conversion.
# ─────────────────────────────────────────────────────────────────────
_SITE_KEYS = {
    "canopy_height":          "Site.canopy_height",
    "displacement_height":    "Site.displacement_height",
    "roughness_length":       "Site.roughness_length",
    "altitude":               "Site.elevation",
    "latitude":               "Site.latitude",
    "longitude":              "Site.longitude",
    "acquisition_frequency":  "Site.sampling_frequency",
}
_DROP_KEYS = {
    "file_length",                    # FluxIT doesn't change avg-window mid-stream
    "master_sonic_manufacturer",
    "co2_irga_manufacturer",
    "h2o_irga_manufacturer",
    "ch4_irga_manufacturer",
    "n2o_irga_manufacturer",
    "ch4_irga_model_sw_version",
    "co2_irga_model_sw_version",
    "h2o_irga_model_sw_version",
    "co2_irga_kw", "co2_irga_ko",
    "h2o_irga_kw", "h2o_irga_ko",
}
_SONIC_KEYS = {
    "master_sonic_model":         "model",
    "master_sonic_height":        "height",
    "master_sonic_wformat":       "wformat",
    "master_sonic_wref":          "wref",
    "master_sonic_north_offset":  "north_offset",
    "master_sonic_hpath_length":  "hpath_length",
    "master_sonic_vpath_length":  "vpath_length",
}
# EddyPro's path lengths are in cm; their FluxIT keys (mm) and the value come
# from the static converter's own rule (`_instruments.ep_path_key_mm` and
# `ep_path_cm_to_mm`), so a path reads the same from either file.
_EP_PATH_KEYS = ("hpath_length", "vpath_length")
# Per-IRGA keys (gas prefix, EP suffix → FluxIT sub-key on the gas-analyzer block)
_IRGA_KEYS = {
    "model":                  "model",
    "northward_separation":   "offset_north",
    "eastward_separation":    "offset_east",
    "vertical_separation":    "offset_vertical",
    "tube_length":            "tube_length",
    "tube_diameter":          "tube_inner_diam",
    "flowrate":               "flow_rate",          # EP uses bare ``flowrate``
    "tube_flowrate":          "flow_rate",          # accept tube_-prefixed too
    "hpath_length":           "hpath_length",
    "vpath_length":           "vpath_length",
}


logger = logging.getLogger("fluxit")

# Missing-value sentinels a dynamic file may carry: copied as they are, never
# scaled into a number that no longer reads as missing.
_SENTINELS = (-9999.0, -6999.0)


def _path_column(ep_key: str, inst_type: str, values: list
                 ) -> tuple[str, list]:
    """An EddyPro path-length column as its FluxIT key and its values in mm."""
    fluxit_key = ep_path_key_mm(ep_key, inst_type)
    if fluxit_key is None:
        raise ValueError(f"no FluxIT key for {ep_key!r} on a {inst_type}")
    out = []
    for v in values:
        x = pd.to_numeric(v, errors="coerce")
        if pd.isna(x) or float(x) in _SENTINELS:
            out.append(v)
        else:
            out.append(ep_path_cm_to_mm(float(x)))
    return fluxit_key, out


def _resolve_handle(species_to_handle: dict[str, str], gas: str,
                    sonic_handle: str) -> str:
    """The FluxIT handle for a gas, from the metadata conversion's own map.

    There is no fallback. Guessing one -- CO2 and H2O on B, CH4 and N2O on C
    -- makes the change log well formed rather than correct: a tube length or
    a flow rate lands on an instrument that may not measure that gas, and the
    resulting file looks exactly like a correct one.
    """
    if gas in species_to_handle:
        return species_to_handle[gas]
    raise KeyError(
        f"no instrument handle is known for {gas!r}. The dynamic-metadata "
        "conversion needs the species-to-handle map produced by the metadata "
        "conversion; without it a change would be written against an "
        "arbitrary analyser.")


def convert_dynamic(ep_dyn_path: str | pathlib.Path,
                    *,
                    species_to_handle: dict[str, str] | None = None,
                    sonic_handle: str = "A",
                    input_timezone: str = "UTC") -> DynamicConvertResult:
    """Convert EP dynamic metadata CSV to a FluxIT wide-format changes CSV.

    Parameters
    ----------
    species_to_handle
        Map from species name (``co2`` / ``h2o`` / …) to the FluxIT instrument
        handle. Usually obtained from the metadata conversion result.
    sonic_handle
        Handle for the master sonic. Default ``A``.
    input_timezone
        How to interpret the EP ``date``+``time`` columns. EP uses the
        same convention as ``pc_time_settings``. ``UTC`` writes timestamps
        verbatim; any IANA name (``Europe/Paris``, …) localises and converts.
    """
    species_to_handle = species_to_handle or {}
    log = cav.CaveatLog()
    p = pathlib.Path(ep_dyn_path)
    df = pd.read_csv(p)
    if "date" not in df.columns or "time" not in df.columns:
        raise ValueError("EP dynamic metadata file must have 'date' and 'time' columns.")

    ts = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str),
                        errors="coerce")
    if input_timezone.upper() == "UTC":
        ts_utc = ts.dt.tz_localize("UTC")
    else:
        try:
            ts_utc = ts.dt.tz_localize(input_timezone, ambiguous="NaT",
                                       nonexistent="NaT").dt.tz_convert("UTC")
        except Exception as e:
            log.add(
                "warn", "Dynamic metadata", code="dynamic-timezone-fallback",
                summary=f"Could not localise timestamps to '{input_timezone}'; falling back to UTC.",
                detail=str(e),
            )
            ts_utc = ts.dt.tz_localize("UTC")

    # Build the output DataFrame column by column.
    out_cols: dict[str, list] = {"timestamp_utc": [t.strftime("%Y-%m-%dT%H:%M:%SZ")
                                                    if pd.notna(t) else ""
                                                    for t in ts_utc]}
    used_ep_cols: set[str] = {"date", "time"}

    # Resolved on demand, not up front: a two-gas site declares no CH4 or
    # N2O instrument, and resolving all four eagerly turned "do not guess a
    # handle" into "cannot convert an ordinary site".
    _PREFIX_SPECIES = {"co2_irga": "co2", "h2o_irga": "h2o",
                       "ch4_irga": "ch4", "n2o_irga": "n2o"}

    class _HandleForPrefix(dict):
        def get(self, prefix, default=None):
            species = _PREFIX_SPECIES.get(prefix)
            if species is None:
                return default
            if prefix not in self:
                try:
                    self[prefix] = _resolve_handle(
                        species_to_handle, species, sonic_handle)
                except KeyError as e:
                    logger.warning(
                        "%s columns are present but %s", prefix, e)
                    self[prefix] = None
            return self[prefix] if self[prefix] is not None else default

    handle_for_prefix = _HandleForPrefix()

    for col in df.columns:
        c = col.strip().lower()
        if c in used_ep_cols or c in _DROP_KEYS:
            used_ep_cols.add(c)
            continue
        if c in _SITE_KEYS:
            out_cols[_SITE_KEYS[c]] = list(df[col])
            used_ep_cols.add(c)
            continue
        if c in _SONIC_KEYS:
            sub_key = _SONIC_KEYS[c]
            values = list(df[col])
            if sub_key == "model":
                values = [map_ep_model(str(v)) if pd.notna(v) else "" for v in values]
            if sub_key in _EP_PATH_KEYS:
                sub_key, values = _path_column(sub_key, "anemometer", values)
            out_cols[f"instrument.{sonic_handle}.{sub_key}"] = values
            used_ep_cols.add(c)
            continue
        # IRGA prefixes
        matched = False
        # Iterate the known prefixes, not the lazily-filled cache: the map
        # resolves a handle the first time its prefix is actually seen.
        for prefix in _PREFIX_SPECIES:
            if not c.startswith(prefix + "_"):
                continue
            handle = handle_for_prefix.get(prefix)
            if handle:
                ep_suffix = c[len(prefix) + 1:]
                fluxit_sub = _IRGA_KEYS.get(ep_suffix)
                if fluxit_sub is None:
                    log.add(
                        "info", "Dynamic metadata", code="dynamic-column-unrecognised",
                        ep_keys=(col,), ep_values=("various",),
                        summary=f"Dropped unrecognised dynamic metadata column '{col}'.",
                    )
                    used_ep_cols.add(c)
                    matched = True
                    break
                values = list(df[col])
                if fluxit_sub == "model":
                    values = [map_ep_model(str(v)) if pd.notna(v) else "" for v in values]
                if fluxit_sub in _EP_PATH_KEYS:
                    fluxit_sub, values = _path_column(
                        fluxit_sub, "gas_analyzer", values)
                out_cols[f"instrument.{handle}.{fluxit_sub}"] = values
                used_ep_cols.add(c)
                matched = True
                break
        if matched:
            continue
        log.add(
            "info", "Dynamic metadata", code="dynamic-column-dropped",
            ep_keys=(col,), ep_values=("various",),
            summary=f"Dropped EP dynamic metadata column '{col}' (no FluxIT equivalent).",
        )

    if input_timezone.upper() == "UTC":
        log.add(
            "warn", "Dynamic metadata", code="dynamic-timestamps-utc",
            summary="Timestamps interpreted as UTC; verify against EP `pc_time_settings`.",
            detail=(
                "EP dynamic metadata files inherit `pc_time_settings` from the .metadata "
                "file. If that says `local`, rerun with `--input-timezone <IANA name>`."
            ),
        )

    # Render CSV.
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    headers = list(out_cols.keys())
    writer.writerow(headers)
    n_rows = len(out_cols["timestamp_utc"])
    for i in range(n_rows):
        row = []
        for h in headers:
            v = out_cols[h][i]
            if isinstance(v, float) and pd.isna(v):
                row.append("")
            elif v is None:
                row.append("")
            else:
                row.append(v)
        writer.writerow(row)
    return DynamicConvertResult(text=buf.getvalue(), n_rows=n_rows, log=log)
