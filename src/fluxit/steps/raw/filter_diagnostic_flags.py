"""Per-instrument diagnostic-flag screening.

For each diagnostic VID declared in metadata (``diag_rule = ...``) — plus,
for back-compat, any column whose base label ends in ``_DIAG`` — evaluate
the rule on the raw column to build a per-sample bad-mask. Combine masks
across all diagnostic VIDs of the same instrument with a logical OR, then
NaN out every *data* column owned by that instrument on the flagged rows.

Diagnostic columns themselves are auxiliary and are NOT NaN'd. The
slot-skip threshold for excessive sonic flagging is handled exclusively by
the downstream ``raw.max_missing_percent`` check (see ``run.py``).

See ``docs/design/diagnostic-filtering.md``.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np
import pandas as pd

from fluxit.columns import diagnostic_role
from fluxit.config import DEFAULT_FAILURE_POLICY
from fluxit.instruments import resolve_instrument_specs
from fluxit.metadata import DiagRule, parse_diag_rule
from fluxit.units import wrap_res_quantities
from fluxit.utils import _load_callable_from_str

logger = logging.getLogger("fluxit")


# A ``*_DIAG`` base label identifies a column as a diagnostic. This only marks
# *which* columns are diagnostics — the screening rule itself is NEVER inferred
# from the suffix. Silently discarding a whole species via a hardcoded
# ``nonzero`` fallback is impossible by construction: an unresolved policy
# means "do not filter" (plus a warning), never "filter on a guess".
_LEGACY_DIAG_SUFFIX = "_DIAG"

# Above this fraction of samples flagged for one instrument, warn loudly: a
# near-total loss is almost always a mis-specified rule, not real bad data.
_HIGH_LOSS_WARN_PCT = 90.0


def _instrument_said(md: dict[str, Any], handle: str) -> str:
    """The instrument behind ``handle`` in words: ``the LI-7200 (B)`` from
    the registry's name for its model, else its declared model, else
    ``instrument B``."""
    try:
        specs = resolve_instrument_specs(md, handle)
    except ValueError:
        specs = md.get(f"instrument.{handle}", {}) or {}
    if not isinstance(specs, dict):
        specs = {}
    name = str(specs.get("instrument") or specs.get("model") or "").strip()
    return f"the {name} ({handle})" if name else f"instrument {handle}"


def _is_legacy_diag_base(base: str) -> bool:
    """True if the column's base label looks like a diagnostic column."""
    return bool(base) and base.endswith(_LEGACY_DIAG_SUFFIX)


def _registry_diag_rule(md: Dict[str, Any], handle: str,
                        role: str = "ga") -> Any:
    """The ``diag_rule`` declared for ``handle``'s instrument model, or None.

    Resolves via the instrument registry (metadata ``[instrument.<handle>]``
    ``model`` → ``instruments.ini``). An unknown/``custom`` model, or a model
    with no ``diag_rule``, yields None — the caller then fails safe.

    ``role`` picks the half of an integrated instrument's entry: its sonic
    and gas diagnostic words have different layouts, so the entry carries
    ``sa_diag_rule`` and ``ga_diag_rule`` and the column's role chooses.
    """
    if not handle:
        return None
    try:
        specs = resolve_instrument_specs(md, handle, role=role)
    except Exception:
        # Unknown model raises in the resolver; treat as "no policy".
        return None
    val = specs.get("diag_rule")
    return val if val not in (None, "") else None


def _resolve_diag_rules(md: Dict[str, Any], d: pd.DataFrame,
                        warn: bool = True) -> Dict[str, DiagRule]:
    """Identify diagnostic columns in ``d`` and resolve their rules.

    Resolution order (first match wins):
      1. explicit ``diag_rule`` in the column's ``[vid.<col>]`` block (a
         site/logger-specific override) — always wins;
      2. the instrument model's ``diag_rule`` from the registry
         (``instruments.ini``), keyed by ``[instrument.<handle>].model``;
      3. unknown ⇒ NOT filtered, with a prominent WARNING naming the column.

    Returns ``{col_name: DiagRule}`` for resolvable diagnostics only. A
    malformed ``diag_rule`` raises (failure_policy applies at the driver level).
    ``warn=False`` silences the unresolved-policy warning for a second caller
    on the same slot (``meas_statistics``), so it is logged once.
    """
    vid_inst_map: Dict[str, str] = d.attrs.get("vid_inst_map", {}) or {}
    rules: Dict[str, DiagRule] = {}
    unresolved: list[str] = []
    for col in d.columns:
        if "@" not in col:
            continue
        base = col.split("@", 1)[0]
        vid_block = md.get(f"vid.{col}", {}) if isinstance(md, dict) else {}
        spec = vid_block.get("diag_rule") if isinstance(vid_block, dict) else None
        if spec is not None:
            rules[col] = parse_diag_rule(spec)          # (1) explicit override
            continue
        if not _is_legacy_diag_base(base):
            continue
        handle = vid_inst_map.get(col) or col.split("@", 1)[1]
        reg_spec = _registry_diag_rule(md, handle, diagnostic_role(col))  # (2) registry by model
        if reg_spec is not None:
            rules[col] = parse_diag_rule(reg_spec)
            continue
        unresolved.append(col)                          # (3) fail safe

    for col in unresolved if warn else ():
        logger.warning(
            "filter_diagnostic_flags: no diagnostic policy for '%s' - its "
            "[vid.%s] block declares no diag_rule and its instrument model "
            "declares none in instruments.ini. NOT filtering this column "
            "(fail-safe). Declare a diag_rule to enable screening.",
            col, col)
    return rules


def _column_handle(col: str, vid_inst_map: dict[str, str]) -> str:
    """The instrument handle owning ``col``: the frame's map, else its ``@`` tag."""
    return vid_inst_map.get(col) or (col.split("@", 1)[1] if "@" in col else "")


def diag_counts(raw: dict[str, Any], d: pd.DataFrame) -> dict[str, int]:
    """Each instrument's ``nrex.diag.<handle>`` in ``raw``: the records its
    diagnostic rule flagged in the slot, as ``_filter_diagnostic_flags_basic``
    wrote them, as plain ints.

    Only the per-instrument keys: the handles are those owning a column of
    ``d`` (the frame's instrument map, else the ``@`` tag), so a per-column
    ``nrex.diag.<col>`` is never taken for one. An instrument the screening
    did not run on has no key.
    """
    vid_inst_map: dict[str, str] = d.attrs.get("vid_inst_map", {}) or {}
    handles = {_column_handle(str(c), vid_inst_map) for c in d.columns} - {""}
    out: dict[str, int] = {}
    for handle in sorted(handles):
        key = f"nrex.diag.{handle}"
        if key in raw:
            value = raw[key]
            out[key] = int(getattr(value, "magnitude", value))
    return out


#: The method of a project that names none (fluxit-209, the default
#: pipeline): the instruments' own diagnostic flags screen the samples.
DEFAULT_METHOD = "basic"


def diagnostic_mode(cfg: dict[str, Any]) -> str:
    """The project's ``raw.filter_diagnostic_flags`` setting, normalised.

    ``"basic"`` (also ``default``/``on``, and the default when unset),
    ``"none"`` (also ``off``/``skip``), ``"custom"``, or the unknown value
    as given, lower-cased.
    """
    algo = str(cfg.get("raw.filter_diagnostic_flags") or DEFAULT_METHOD).lower()
    if algo in {"none", "off", "skip"}:
        return "none"
    if algo in {"basic", "default", "on"}:
        return "basic"
    return algo


def instrument_diag_masks(md: dict[str, Any], d: pd.DataFrame,
                          warn: bool = True) -> tuple[dict[str, np.ndarray], set[str]]:
    """The per-instrument bad-record mask the ``basic`` screening applies.

    Returns ``(masks, diag_cols)``: ``masks`` maps each instrument handle
    that owns at least one diagnostic column with a resolvable rule to a
    boolean array over ``d``'s rows, True where any of that instrument's
    diagnostic rules flags the record (logical OR across its diagnostic
    columns); ``diag_cols`` are the diagnostic columns themselves. An
    instrument with no resolvable rule is absent from ``masks`` -- its
    records are all kept.

    The one place the mask is built: ``filter_diagnostic_flags`` NaNs the
    instrument's data columns on it, and ``meas_statistics`` (which runs
    earlier, on the as-measured signal) leaves out the same records, so the
    two cannot disagree on which records an analyser flagged.
    """
    rules = _resolve_diag_rules(md, d, warn=warn)
    if not rules:
        return {}, set()

    vid_inst_map: dict[str, str] = d.attrs.get("vid_inst_map", {}) or {}

    # Group diagnostic columns by instrument handle.
    diag_by_inst: dict[str, list[str]] = {}
    for col in rules:
        handle = _column_handle(col, vid_inst_map)
        if not handle:
            logger.debug("diag_filter: skipping %s (no instrument handle)", col)
            continue
        diag_by_inst.setdefault(handle, []).append(col)

    n_total = len(d)
    masks: dict[str, np.ndarray] = {}
    for handle, diag_cols_h in diag_by_inst.items():
        inst_mask = np.zeros(n_total, dtype=bool)
        for col in diag_cols_h:
            arr = pd.to_numeric(d[col], errors="coerce").to_numpy(dtype=float)
            col_mask = rules[col].evaluate(arr)
            if warn:
                logger.debug("diag_rule(%s) on %s: flagged %d samples",
                             rules[col].kind, col, int(col_mask.sum()))
            inst_mask |= col_mask
        masks[handle] = inst_mask
    return masks, set(rules.keys())


def _filter_diagnostic_flags_basic(cfg: Dict[str, Any], md: Dict[str, Any],
                                   d: pd.DataFrame, res) -> tuple:
    """Per-instrument diagnostic screening (default basic algorithm)."""
    masks, diag_cols = instrument_diag_masks(md, d)
    if not masks:
        return cfg, md, d, res

    vid_inst_map: Dict[str, str] = d.attrs.get("vid_inst_map", {}) or {}
    n_total = len(d)

    # Apply per-instrument bad-mask to non-diagnostic columns of that instrument.
    for handle, inst_mask in masks.items():
        n_bad = int(inst_mask.sum())

        # Affected data columns: every column owned by ``handle`` that is
        # not itself a diagnostic.
        affected: list[str] = []
        for col in d.columns:
            if col in diag_cols:
                continue
            if _column_handle(col, vid_inst_map) != handle:
                continue
            affected.append(col)

        if not affected:
            continue

        # The counts, per variable and per instrument, are written for every
        # instrument the screening ran on, a half hour it flagged nothing
        # included: 0 there, not an empty cell, which is what a column says
        # when no rule screened it (fluxit-229).
        for col in affected:
            res.raw[f"nrex.diag.{col}"] = n_bad
        res.raw[f"nrex.diag.{handle}"] = n_bad
        if n_bad == 0:
            continue

        # NaN the affected columns on the flagged rows. Per-column
        # reassignment avoids any chained-indexing surprises and keeps
        # behaviour identical regardless of the frame's index type.
        for col in affected:
            arr = pd.to_numeric(d[col], errors="coerce").to_numpy(dtype=float, copy=True)
            arr[inst_mask] = np.nan
            d[col] = arr

        pct = 100.0 * n_bad / n_total if n_total else 0.0
        logger.info("Diagnostic flags: %s flagged %d of %d records (%.1f %%); its "
                    "data are left out on those records.",
                    _instrument_said(md, handle), n_bad, n_total, pct)
        # Losing (almost) an entire instrument's data to diagnostic screening
        # is far more often a wrong policy than genuinely bad data. Never let
        # it pass silently — this is the regression guard against a rule that
        # discards a whole species.
        if pct > _HIGH_LOSS_WARN_PCT:
            logger.warning(
                "filter_diagnostic_flags: instrument %s diagnostic screening "
                "removed %.1f%% of samples (>%.0f%%) across %d column(s): %s. "
                "This usually means the diag_rule is wrong for this data "
                "convention (e.g. a bit field read as a threshold). Verify the "
                "rule before trusting the fluxes.",
                handle, pct, _HIGH_LOSS_WARN_PCT, len(affected), affected)

    return cfg, md, d, res


def filter_diagnostic_flags_custom(cfg: Dict[str, Any], md: Dict[str, Any],
                                   d: pd.DataFrame, res) -> tuple:
    dotted = cfg.get("raw.filter_diagnostic_flags.custom_callable")
    if not dotted:
        raise ValueError("raw.filter_diagnostic_flags.custom_callable is required for custom filtering.")
    extra = cfg.get("raw.filter_diagnostic_flags.custom_extra_path")
    fn = _load_callable_from_str(dotted, extra)
    out = fn(cfg, md, d, res)
    if not isinstance(out, tuple) or len(out) != 4:
        raise ValueError("Custom diagnostic-flag callable must return (cfg, md, d, res).")
    return out


def filter_diagnostic_flags_driver(cfg: Dict[str, Any], md: Dict[str, Any],
                                   d: pd.DataFrame, res):
    """Driver for per-instrument diagnostic-flag screening.

    Options:
        raw.filter_diagnostic_flags = basic | none | custom   (default: basic)
        raw.filter_diagnostic_flags.custom_callable = module.func
        raw.filter_diagnostic_flags.custom_extra_path = optional ; path entries
        raw.filter_diagnostic_flags.failure_policy = fail | skip | warn
    """
    if d.empty:
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res

    algo = diagnostic_mode(cfg)
    failure = str(cfg.get("raw.filter_diagnostic_flags.failure_policy") or DEFAULT_FAILURE_POLICY).lower()

    try:
        if algo == "none":
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo == "basic":
            cfg, md, d, res = _filter_diagnostic_flags_basic(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo == "custom":
            cfg, md, d, res = filter_diagnostic_flags_custom(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        logger.warning("Unknown filter_diagnostic_flags method '%s'; skipping.", algo)
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res
    except Exception as e:
        if failure == "skip":
            logger.error("filter_diagnostic_flags failed (skip): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if failure == "warn":
            logger.warning("filter_diagnostic_flags failed (warn): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        raise
