"""Pre-resolved run and slot contexts.

``RunContext`` is resolved once at startup from ``cfg`` (project settings).
``SlotContext`` is resolved once per slot from ``md`` (metadata timeline).

Both are stored inside the existing pipeline dicts so the pipeline
signature ``(cfg, md, d, res)`` stays unchanged:

* ``cfg["_run_ctx"]`` — RunContext
* ``md["_slot_ctx"]`` — SlotContext

Drivers read from these instead of re-resolving from raw metadata/config.
"""
from __future__ import annotations

import logging

from dataclasses import dataclass, field
from typing import Any, Dict

from fluxit.instruments import resolve_instrument_specs


@dataclass(frozen=True)
class InstrumentContext:
    """Pre-resolved specs for one instrument (SA or GA)."""
    handle: str
    inst_id: str
    inst_type: str          # "anemometer", "gas_analyzer", "integrated"
    model: str
    path_type: str          # "open", "closed", "" (SA)
    specs: dict             # full merged specs (user metadata + instrument DB)


@dataclass
class SlotContext:
    """Per-slot resolved metadata. Stored in ``md["_slot_ctx"]``."""
    z: Dict[str, float] = field(default_factory=dict)   # {sa_handle: height_m}
    # None, not 0.0: zero is a claim of bare ground, not an absence,
    # and it reaches (z-d)/L, every stability class and the footprint.
    d: float | None = None                               # displacement height [m]
    latitude: float | None = None
    longitude: float | None = None
    elevation: float | None = None
    sampling_frequency: float | None = None
    primary_h2o_ga: str | None = None


@dataclass
class RunContext:
    """Per-run resolved config. Stored in ``cfg["_run_ctx"]``."""
    instruments: Dict[str, InstrumentContext] = field(default_factory=dict)


logger = logging.getLogger("fluxit")


_WARNED_NO_D = False


def _warn_no_displacement_height_once() -> None:
    """Say once that stability will be computed as if over bare ground."""
    global _WARNED_NO_D
    if _WARNED_NO_D:
        return
    _WARNED_NO_D = True
    logger.warning(
        "[Site] declares neither displacement_height nor canopy_height, so "
        "the displacement height is unknown and is taken as zero downstream. "
        "That is right for short vegetation and wrong for a forest: it enters "
        "(z-d)/L, every stability class and the footprint. Declare one.")


def build_slot_context(md: dict, cfg=None) -> SlotContext:
    """Build SlotContext from structured metadata."""
    from fluxit.run import _instrument_index, _collect_all_vids
    from fluxit.species import parse_species_form

    ctx = SlotContext()
    inst_idx = _instrument_index(md)
    site = md.get("Site", {})
    if not isinstance(site, dict):
        site = {}

    # ── Latitude, longitude, elevation ──
    for attr, keys in [
        ("latitude", ("latitude", "lat")),
        ("longitude", ("longitude", "lon")),
        ("elevation", ("elevation", "elev")),
    ]:
        for k in keys:
            v = site.get(k)
            if v is not None:
                try:
                    setattr(ctx, attr, float(v))
                    break
                except (ValueError, TypeError):
                    pass

    # ── Sampling frequency ──
    v = site.get("sampling_frequency")
    if v is not None:
        try:
            ctx.sampling_frequency = float(v)
        except (ValueError, TypeError):
            pass

    # ── Per-sonic measurement height ──
    fallback_z = None
    h = site.get("measurement_height")
    if h is not None:
        try:
            fallback_z = float(h)
        except (ValueError, TypeError):
            pass

    for handle, info in inst_idx.items():
        if info.get("type") not in {"anemometer", "integrated"}:
            continue
        block = info.get("block", {})
        z_val = None
        if isinstance(block, dict):
            hh = block.get("height")
            if hh is not None:
                try:
                    z_val = float(hh)
                except (ValueError, TypeError):
                    pass
        if z_val is None:
            z_val = fallback_z
        if z_val is not None:
            ctx.z[handle] = z_val

    # ── Site-level displacement height ──
    d_val = site.get("displacement_height")
    if d_val is not None:
        try:
            ctx.d = float(d_val)
        except (ValueError, TypeError):
            pass
    elif (h_c := site.get("canopy_height")) is not None:
        try:
            # d = 2h/3, the standard closed-canopy rule of thumb
            # (Brutsaert 1982), and what EddyPro's metadata editor suggests.
            ctx.d = 0.67 * float(h_c)
        except (ValueError, TypeError):
            pass
    if ctx.d is None:
        _warn_no_displacement_height_once()

    # ── Primary H2O gas analyzer ──
    configured = cfg.get("output.primary_h2o_gas_analyzer") if cfg else None
    vids = _collect_all_vids(md)
    gas_analyzers_with_h2o: list[tuple[str, str]] = []
    for vid in vids:
        if "@" not in vid:
            continue
        base, handle = vid.split("@", 1)
        species, form = parse_species_form(base)
        if species != "H2O" or form not in {"MR", "MF", "MD"}:
            continue
        info = inst_idx.get(handle, {})
        if info.get("type") not in {"gas_analyzer", "integrated"}:
            continue
        path_type = str(info.get("block", {}).get("path_type", "")).strip().lower()
        if (handle, path_type) not in gas_analyzers_with_h2o:
            gas_analyzers_with_h2o.append((handle, path_type))

    if gas_analyzers_with_h2o:
        if configured:
            configured = str(configured).strip()
            ga_handles = {h for h, _ in gas_analyzers_with_h2o}
            if configured in ga_handles:
                ctx.primary_h2o_ga = configured
            # else: fall through to auto-detect
        if ctx.primary_h2o_ga is None:
            # Prefer closed-path
            for handle, path_type in gas_analyzers_with_h2o:
                if path_type == "closed":
                    ctx.primary_h2o_ga = handle
                    break
            else:
                ctx.primary_h2o_ga = gas_analyzers_with_h2o[0][0]

    return ctx


def build_run_context(cfg, md: dict) -> RunContext:
    """Build RunContext from config and metadata.

    Resolves instrument specs (merging user metadata with instrument DB)
    for all instruments once.  ``md`` should be ``base_meta`` (the global
    metadata dict) so specs are resolved against the full instrument list.
    """
    from fluxit.run import _instrument_index

    ctx = RunContext()
    inst_idx = _instrument_index(md)

    for handle, info in inst_idx.items():
        inst_type = info.get("type", "")
        model = str(info.get("model") or "").strip()
        inst_id = str(info.get("id", handle)).strip()
        block = info.get("block", {})
        path_type = str(block.get("path_type", "") if isinstance(block, dict) else "").strip().lower()

        try:
            specs = resolve_instrument_specs(md, handle)
        except (ValueError, KeyError) as e:
            # Not a bare `except Exception`: that swallowed programming
            # errors too, and the fallback below hands on the raw metadata
            # block, whose missing path lengths and response times read as
            # zeros -- a spectral correction that is too small, silently.
            logger.warning(
                "instrument %s: specs could not be resolved (%s); using the "
                "raw metadata block, so any spec it does not declare is "
                "absent from the corrections.", handle, e)
            specs = dict(block) if isinstance(block, dict) else {}

        ctx.instruments[handle] = InstrumentContext(
            handle=handle,
            inst_id=inst_id,
            inst_type=inst_type,
            model=model,
            path_type=path_type,
            specs=specs,
        )

    return ctx
