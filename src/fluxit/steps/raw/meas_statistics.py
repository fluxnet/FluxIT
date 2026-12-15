"""As-measured univariate statistics (EP ``_MEAS_*``).

Runs at the very top of the raw pipeline — before MF→MR conversion and
before time-lag compensation — so the values reflect the genuinely
as-measured signals from each gas analyser.  Mirrors the EP schema:

    <SPECIES>_MEAS_<MEDIAN|P25|P75|SIGMA|SKW|KUR>
    <SPECIES>_MEAS_TYPE                  (mole_fraction | mixing_ratio | molar_density)

EP does not emit a bare ``<SPECIES>_MEAS`` (mean) — the gas-mean columns
already exist in their own slots (``CO2``, ``CO2_MIXING_RATIO``,
``CO2_MOLAR_DENSITY``).

EP's ``<gas>_MEAS_<gas>_MEAS_COV`` is owned by the post-pipeline cov
matrix in ``statistics.py`` (semantic mismatch: EP is lag-0, FluxIT is
time-lag-aligned — accepted divergence noted in EP_DIFFERENCES.md).

The statistics skip the records the analyser itself flagged. The step runs
before ``filter_diagnostic_flags`` (it must see the signal before any
conversion), so it leaves out, per gas column, the records its
instrument's diagnostic rules flag -- the same per-instrument mask
``filter_diagnostic_flags`` applies (``instrument_diag_masks``), under the
same project setting ``raw.filter_diagnostic_flags``:

* ``basic`` (the default): the mask; nothing is NaN'd in the frame here.
* ``none``: every record -- the project chose not to screen.
* ``custom``: every record. A custom callable screens the frame in its own
  way, at its own place in the pipeline, and returns only the screened
  frame, not a mask; there is no mask to apply ahead of it.

A slot whose records are all flagged gets no ``<SPECIES>_MEAS_*`` value at
all, ``_MEAS_TYPE`` included -- as a slot with no finite gas sample does --
so the output writes them missing.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np
import pandas as pd

from fluxit.config import DEFAULT_FAILURE_POLICY
from fluxit.species import parse_species_form
from fluxit.steps.raw.filter_diagnostic_flags import (
    diagnostic_mode,
    instrument_diag_masks,
)
from fluxit.units import _build_unit_registry, wrap_res_quantities

logger = logging.getLogger("fluxit")

#: ``raw.meas_statistics`` unset: the as-measured gas statistics are computed.
DEFAULT_METHOD = "default"


# EP integer encoding for ``<species>_MEAS_TYPE`` (read_ex_record.f90:406):
#   0 = mixing_ratio, 1 = mole_fraction, 2 = molar_density.
_FORM_TO_TYPE_INT = {
    "MR": 0, "MMR": 0,
    "MF": 1, "MMF": 1,
    "MD": 2, "MMD": 2,
}

_STAT_SUFFIXES = ("MEDIAN", "P25", "P75", "SIGMA", "SKW", "KUR")


def _gas_columns(d: pd.DataFrame) -> list[tuple[str, str, str, str]]:
    """Return ``(col, species, form, inst_handle)`` for every gas-analyser
    column whose base name parses as a recognised species form."""
    vid_type_map = d.attrs.get("vid_type_map", {}) or {}
    vid_inst_map = d.attrs.get("vid_inst_map", {}) or {}
    out: list[tuple[str, str, str, str]] = []
    for col in d.columns:
        if vid_type_map.get(col) != "gas_analyzer":
            continue
        base = col.split("@", 1)[0]
        species, form = parse_species_form(base)
        if not species or not form:
            continue
        inst = vid_inst_map.get(col) or (col.split("@", 1)[1] if "@" in col else "")
        out.append((col, species, form, inst))
    return out


def _series_stats(series: pd.Series) -> dict[str, float] | None:
    s = pd.to_numeric(series, errors="coerce")
    finite = s[np.isfinite(s)]
    if finite.empty:
        return None
    arr = finite.to_numpy(dtype=float)
    n = arr.size
    mean = float(np.mean(arr))
    if n > 1:
        sigma = float(np.std(arr, ddof=1))
    else:
        sigma = float("nan")
    # EP convention (basic_stats.f90): raw 4th moment (NOT excess), and
    # both moments normalised by (N-1) instead of N — matches the unbiased
    # variance denominator used for ``sigma`` above.
    if n > 2 and sigma > 0:
        z = (arr - mean) / sigma
        skw = float(np.sum(z ** 3) / (n - 1))
        kur = float(np.sum(z ** 4) / (n - 1))
    else:
        skw = float("nan")
        kur = float("nan")
    return {
        "MEDIAN": float(np.median(arr)),
        "P25": float(np.percentile(arr, 25)),
        "P75": float(np.percentile(arr, 75)),
        "SIGMA": sigma,
        "SKW": skw,
        "KUR": kur,
    }


def _meas_default(cfg, md, d: pd.DataFrame, res):
    if d.empty:
        return cfg, md, d, res

    gas_cols = _gas_columns(d)
    if not gas_cols:
        return cfg, md, d, res

    # Wrap concentration-bearing stats (MEDIAN/P25/P75/SIGMA) as Pint
    # Quantities tagged with the source column's current unit (FluxIT-canonical,
    # e.g. ``mol/mol`` for closed-path MR). The output unit pipeline then
    # converts to the FLUXNET profile (``umol/mol`` for CO2,
    # ``mmol/mol`` for H2O, ...). SKW / KUR / TYPE are dimensionless and
    # left as plain floats / ints.
    try:
        ureg = _build_unit_registry(cfg, cfg.get("__ini_path__", ""))
    except Exception:
        ureg = None
    units_current = d.attrs.get("_units_current", {}) or {}

    # The records each analyser flagged, by instrument handle: left out of
    # its gas columns' statistics (module docstring). The unresolved-policy
    # warning is filter_diagnostic_flags' to give, once per slot.
    if diagnostic_mode(cfg) == "basic":
        flagged, _ = instrument_diag_masks(md, d, warn=False)
    else:
        flagged = {}

    # Emit per-species univariate stats. If a species appears in more than
    # one variant on the same analyser (rare — e.g. raw MF + derived MR),
    # the first one wins; remaining variants overwrite only if their key is
    # not yet set. EP only emits a single ``<species>_MEAS_*`` block.
    seen_species: set[tuple[str, str]] = set()  # (species, inst)
    for col, species, form, inst in gas_cols:
        key = (species, inst)
        if key in seen_species:
            continue
        seen_species.add(key)
        bad = flagged.get(inst)
        stats = _series_stats(d[col] if bad is None else d[col][~bad])
        if stats is None:
            continue
        col_unit = units_current.get(col) or "dimensionless"
        for sfx in ("MEDIAN", "P25", "P75", "SIGMA"):
            val = stats[sfx]
            if ureg is not None and val == val:  # not NaN
                res.raw[f"{species}_MEAS_{sfx}"] = ureg.Quantity(val, col_unit)
            else:
                res.raw[f"{species}_MEAS_{sfx}"] = val
        # SKW / KUR are dimensionless raw moments; TYPE is an integer code.
        for sfx in ("SKW", "KUR"):
            res.raw[f"{species}_MEAS_{sfx}"] = stats[sfx]
        type_int = _FORM_TO_TYPE_INT.get(form)
        if type_int is not None:
            res.raw[f"{species}_MEAS_TYPE"] = type_int

    res.raw = wrap_res_quantities(cfg, res.raw)
    return cfg, md, d, res


def meas_statistics_driver(cfg, md, d: pd.DataFrame, res):
    """Driver: as-measured univariate stats + within-analyser cross-gas covs."""
    if d.empty:
        return cfg, md, d, res

    algo = str(cfg.get("raw.meas_statistics") or DEFAULT_METHOD).lower()
    failure = str(cfg.get("raw.meas_statistics.failure_policy") or DEFAULT_FAILURE_POLICY).lower()

    try:
        if algo in {"none", "off", "skip"}:
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo in {"default", "basic"}:
            return _meas_default(cfg, md, d, res)
        logger.warning("Unknown meas_statistics method '%s'; skipping.", algo)
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res
    except Exception as e:
        if failure == "skip":
            logger.error("meas_statistics failed (skip): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if failure == "warn":
            logger.warning("meas_statistics failed (warn): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        raise
