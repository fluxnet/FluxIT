"""The bounds the physical-plausibility screen applies, per column, without a run.

For a UI to show and edit them: for a station's metadata
(from its store, or from the project's metadata files) and a project's
settings, :func:`threshold_bounds` lists every column the screen
(``steps.raw.filter_physical_thresholds``) would see, the bounds it would
compare it against in the column's unit, and where each bound comes from --
the project's override, the default table, the species registry -- or why
the column is not screened. The joint wind speed (``WS``), which takes the
place of U's and V's own bounds when it has any, is an entry of its own.

There is no second path from settings to bounds: the list is
``filter_physical_thresholds.screen_plan`` -- the function the screen itself
applies -- run on an empty frame that carries the columns and attributes a
slot's frame has when the screen reads it. Those are built from the
metadata as the run builds them (the output schema in
``run._output_schema_for_view`` makes the same prediction): every profile's
VIDs, with the conversions that run ahead of the screen applied to their
names (``convert_gas_mf_to_mr.converted_gas_bases``: a closed path's MF and
MD-only gases become MR) and ``T_SONIC`` derived where a sonic logs only the
speed of sound; units as the store frame gives them
(``io.load_window_from_store``: the SI unit of the column's type, else the
VID's ``source_units``). Nothing is read from data and nothing is written.
"""
from __future__ import annotations

import pathlib
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

import pandas as pd

#: The screen's method names that apply the bounds (its driver's spelling).
_APPLYING = frozenset({"default", "basic", "on"})


def _metadata_states(cfg, store_dir, at):
    """``(md_flat, at_utc)`` of the state the bounds are read under."""
    from fluxit.slot_metadata import SlotMetadata
    if store_dir is not None:
        from fluxit.store import Store
        sm = SlotMetadata.from_store(Store.open(pathlib.Path(store_dir)))
        times = sm.timestamps
        if not times:
            raise ValueError("The store holds no metadata timeline: re-onboard it.")
        ts = int(at) if at is not None else int(times[-1])
        return sm.flat_at(ts), ts
    from fluxit.config import _resolve_path_cfg
    from fluxit.metadata import (
        build_md_index,
        load_metadata_base_ini,
        load_metadata_changes,
        load_metadata_types,
        md_effective_at,
        timeline_state_times,
    )
    # run.main's metadata, read the same way.
    base_dir = pathlib.Path(cfg.get("__ini_path__") or "project.ini").parent
    base_file = cfg.get("metadata.base_file")
    if not base_file:
        raise ValueError("The project names no [metadata] base_file (site metadata INI).")
    base_meta = load_metadata_base_ini(str(_resolve_path_cfg(base_dir, base_file)))
    md_index = build_md_index(
        base_meta,
        load_metadata_changes(cfg.get("metadata.changes.path"), base_dir,
                              cfg.get("metadata.changes.format", "wide")),
        load_metadata_types(cfg.get("metadata.types_file"), base_dir),
        overrides=load_metadata_changes(cfg.get("metadata.overrides.path"), base_dir,
                                        cfg.get("metadata.overrides.format", "wide")))
    if at is None:
        times = timeline_state_times(md_index)
        ts = int(times[-1]) if times else None
        return md_effective_at(md_index, ts if ts is not None else 0), ts
    return md_effective_at(md_index, int(at)), int(at)


def screen_frame(cfg, md_flat: dict) -> tuple[pd.DataFrame, dict]:
    """An empty frame with the columns and attributes a slot's frame has
    when the screen's later pass reads it, under one metadata state, and
    the state's ``md``."""
    from fluxit.columns import vid_to_physical_name
    from fluxit.instruments import gas_path_type
    from fluxit.metadata import build_md_struct, parse_profile
    from fluxit.slot_metadata import metadata_view
    from fluxit.steps.raw.convert_gas_mf_to_mr import converted_gas_bases
    from fluxit.units import get_profile_units, get_var_type

    md = build_md_struct(md_flat)
    view = metadata_view(md_flat)
    bases_by_handle: dict[str, set[str]] = {}
    for prof in (view.get("profiles") or {}).values():
        for vid in parse_profile(prof)["vids"]:
            if vid.startswith("TIMESTAMP@"):
                continue
            _col, base, _role, handle = vid_to_physical_name(vid)
            bases_by_handle.setdefault(handle or "", set()).add(base)
    vid_blocks = view.get("vids") or {}
    for handle, bases in bases_by_handle.items():
        conv = converted_gas_bases(handle, sorted(bases),
                                   gas_path_type(md, handle) or "closed", vid_blocks)
        bases_by_handle[handle] = {conv.get(b, b) for b in bases}
    for bases in bases_by_handle.values():
        # derive_sonic_temperature, the first raw step
        if "SOS" in bases:
            bases.add("T_SONIC")
    columns = sorted(f"{b}@{h}" if h else b
                     for h, bases in bases_by_handle.items() for b in bases)
    d = pd.DataFrame({c: pd.Series(dtype=float) for c in columns})
    si = get_profile_units("SI")
    d.attrs["_units_current"] = {c: si[get_var_type(c.split("@", 1)[0])] for c in columns
                                 if si.get(get_var_type(c.split("@", 1)[0]))}
    return d, md


def threshold_bounds(project, store_dir=None, *, at: int | None = None) -> dict[str, Any]:
    """The bounds the physical-plausibility screen applies, per column.

    ``project``: a project INI path or its settings as a flat
    ``section.key`` mapping (``assess_api.project_cfg``). ``store_dir``: the
    station's store, whose metadata timeline is read; without it, the
    metadata files the project names (``[metadata] base_file``, changes,
    overrides), as a run from raw files reads them. ``at`` (UTC epoch s)
    picks the metadata state; by default the latest (the store's last slot,
    or the metadata's last change).

    Returns ``{"method", "applied", "at_utc", "bounds"}``: the screen's
    method, whether it applies the bounds (False for ``none`` and for a
    ``custom`` callable, which takes none of them), and one dict per entry
    of ``filter_physical_thresholds.screen_plan`` with its ``anemometer``
    (the run screens once per anemometer; U and V depend on which):
    ``column, base, kind ("column" | "joint" | "by_joint"), part ("cell" |
    "rest"), min, max, unit, override_unit, min_override, max_override,
    source_min, source_max ("override" | "default" | "species" | "open" |
    "none"), screened, columns, reason``. ``min`` / ``max`` are in ``unit``;
    ``min_override`` / ``max_override`` are the same bounds in
    ``override_unit``, the unit an override is written in (a cell column
    logged in degC or kPa: K or Pa; elsewhere equal to ``min`` / ``max``),
    None where the column is not screened. An ``"open"`` side is the
    unbounded side of a bound set alone where nothing else bounds it:
    ``min`` -inf or ``max`` +inf, in both units.
    """
    from fluxit.assess_api import project_cfg
    from fluxit.run import _attach_sa_context, _build_sa_index
    from fluxit.steps.raw.filter_physical_thresholds import screen_plan

    sd = pathlib.Path(store_dir).resolve() if store_dir is not None else None
    cfg = project_cfg(project, sd)
    if not isinstance(project, Mapping):
        cfg["__ini_path__"] = str(pathlib.Path(project).resolve())
    elif sd is not None:
        cfg["__ini_path__"] = str(sd / "project.ini")
    md_flat, at_utc = _metadata_states(cfg, sd, at)
    d, md = screen_frame(cfg, md_flat)

    from fluxit.steps.raw.filter_physical_thresholds import DEFAULT_METHOD as _D_ABSLIM
    method = str(cfg.get("raw.filter_physical_thresholds") or _D_ABSLIM).lower()
    out: list[dict[str, Any]] = []
    sa_index = _build_sa_index(md, d) or {"": {"cols": {}}}
    for sa_id, info in sa_index.items():
        _attach_sa_context(d, sa_id, info)
        for entry in screen_plan(cfg, md, d, "all", warn=False):
            row = asdict(entry)
            row["columns"] = list(entry.columns)
            row["anemometer"] = sa_id
            out.append(row)
    return {"method": method, "applied": method in _APPLYING, "at_utc": at_utc,
            "bounds": out}
