"""QC test driver for raw EC data — Vitale et al. (2020).

Dispatches to a registry of independent test modules in
`fluxit.steps.raw.qc_tests`. Each test follows the standard pipeline
signature `(cfg, md, d, res) -> (cfg, md, d, res)` and writes its result(s)
into `res.raw["qc.<test>.<key>"]`. Threshold evaluation (NoEr/ModEr/SevEr)
is a separate concern and is applied here as a post-step.

The driver is invoked twice per slot — once per phase ("pre_interp"
before ``interpolate_gaps``, "post_timelag" after ``compensate_timelag``)
— and dispatches only the tests whose registry phase matches.

Config keys (flat):
    raw.run_qc_tests                 = vitale20 | none | off | skip
    raw.run_qc_tests.tests           = comma-separated test names; default
                                       = all registered tests
    raw.run_qc_tests.failure_policy  = fail | warn | skip
    raw.run_qc_tests.custom_phase    = pre_interp | post_timelag
                                       (default: post_timelag)
"""
from __future__ import annotations

import logging
from typing import Any, Dict

import pandas as pd

from fluxit.config import DEFAULT_FAILURE_POLICY
from fluxit.units import wrap_res_quantities
from fluxit.utils import _load_callable_from_str

from . import qc_tests as QC

logger = logging.getLogger("fluxit")


class _SharedDict(dict):
    """A dict that ``copy.deepcopy`` returns as itself (see ``_share_attrs``)."""

    __slots__ = ()

    def __deepcopy__(self, memo):
        return self


class _SharedList(list):
    """A list that ``copy.deepcopy`` returns as itself (see ``_share_attrs``)."""

    __slots__ = ()

    def __deepcopy__(self, memo):
        return self


def _share_attrs(d: pd.DataFrame) -> dict:
    """Make the frame's ``attrs`` cheap to copy while the battery reads it.

    pandas deep-copies a frame's ``attrs`` into every column it hands out
    (``__finalize__``), and the battery takes each column several times: the
    slot's maps, unit table and biomet row were copied a few hundred times a
    slot to be thrown away. While the built-in tests run, every dict and list
    value is replaced by an equal one that a deep copy shares, so a test reads
    exactly what it read before. Returns what ``_restore_attrs`` puts back.
    """
    attrs = d.attrs
    swapped = {}
    for key, value in list(attrs.items()):
        if type(value) is dict:
            shared = _SharedDict(value)
        elif type(value) is list:
            shared = _SharedList(value)
        else:
            continue
        swapped[key] = (value, shared)
        attrs[key] = shared
    return swapped


def _restore_attrs(d: pd.DataFrame, swapped: dict) -> None:
    """Put the frame's own ``attrs`` values back (the same objects)."""
    attrs = d.attrs
    for key, (value, shared) in swapped.items():
        if attrs.get(key) is shared:
            attrs[key] = value


def _parse_tests(raw, default: list[str]) -> list[str]:
    if raw is None:
        return list(default)
    s = str(raw).strip().lower()
    if s in {"none", "off", "skip", ""}:
        return []
    return [tok.strip() for tok in s.split(",") if tok.strip()]


def _run_custom(cfg, md, d, res):
    """User-provided QC hook — same contract as the built-in tests."""
    dotted = cfg.get("raw.run_qc_tests.custom_callable")
    if not dotted:
        raise ValueError("raw.run_qc_tests.custom_callable is required for custom QC tests.")
    extra = cfg.get("raw.run_qc_tests.custom_extra_path")
    fn = _load_callable_from_str(dotted, extra)
    out = fn(cfg, md, d, res)
    if not isinstance(out, tuple) or len(out) != 4:
        raise ValueError("Custom QC callable must return (cfg, md, d, res).")
    return out


def _phase_of(name: str, cfg) -> str:
    """Return the phase tag for a test name. Custom tests honour
    ``raw.run_qc_tests.custom_phase`` (default ``post_timelag``)."""
    if name == "custom":
        return str(cfg.get("raw.run_qc_tests.custom_phase") or DEFAULT_CUSTOM_PHASE).lower()
    entry = QC.REGISTRY.get(name)
    if entry is None:
        return "unknown"
    return entry[1]


#: The method of a project that names none (fluxit-209, the default
#: pipeline): the Vitale et al. (2020) battery.
DEFAULT_METHOD = "vitale20"

#: ``raw.run_qc_tests.custom_phase`` unset: the custom tests run after the
#: time-lag compensation.
DEFAULT_CUSTOM_PHASE = "post_timelag"


def run_qc_tests_driver(cfg: Dict[str, Any], md: Dict[str, Any], d: pd.DataFrame, res,
                        phase: str = "post_timelag"):
    """Dispatch the configured QC tests against the slot DataFrame.

    ``phase`` selects the subset of tests to run:
      * "pre_interp"    — before ``interpolate_gaps`` (fmr/lgd/lsr/n0)
      * "post_timelag"  — after ``compensate_timelag`` (m98/itc/IPT/...)
    """
    if d.empty:
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res

    algo = str(cfg.get("raw.run_qc_tests") or DEFAULT_METHOD).lower()
    failure = str(cfg.get("raw.run_qc_tests.failure_policy") or DEFAULT_FAILURE_POLICY).lower()
    if algo in {"none", "off", "skip"}:
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res

    if phase not in QC.PHASES:
        raise ValueError(f"Unknown QC phase '{phase}'; expected one of {QC.PHASES}.")

    tests = _parse_tests(cfg.get("raw.run_qc_tests.tests"), default=QC.DEFAULT_TESTS)

    # Filter to tests whose registry phase matches the requested phase.
    tests_in_phase = [t for t in tests if _phase_of(t, cfg) == phase]
    if not tests_in_phase:
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res

    # FMR/LGD must run before any test that gates on them (only relevant
    # in the pre_interp phase, but harmless to enforce in both).
    ordered: list[str] = []
    for name in ("fmr", "lgd"):
        if name in tests_in_phase:
            ordered.append(name)
    for name in tests_in_phase:
        if name not in ordered:
            ordered.append(name)

    # A custom test may keep or replace the frame, so it sees the attrs as
    # they are; the built-in tests only read them.
    d_in = d
    swapped = _share_attrs(d) if "custom" not in ordered else {}
    try:
        for name in ordered:
            if name == "custom":
                cfg, md, d, res = _run_custom(cfg, md, d, res)
                continue
            entry = QC.REGISTRY.get(name)
            if entry is None:
                logger.warning("QC test '%s' not in registry; skipping.", name)
                continue
            fn = entry[0]
            out = fn(cfg, md, d, res)
            if not isinstance(out, tuple) or len(out) != 4:
                raise ValueError(f"QC test '{name}' must return (cfg, md, d, res).")
            cfg, md, d, res = out

        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res
    except Exception as e:
        if failure == "skip":
            logger.error("QC tests failed (skip): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if failure == "warn":
            logger.warning("QC tests failed (warn): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        raise
    finally:
        _restore_attrs(d_in, swapped)
