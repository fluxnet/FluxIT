"""Statistics computation."""
from __future__ import annotations

import logging
from typing import Dict, Any

import numpy as np
import pandas as pd

from fluxit.utils import _load_callable_from_str
from fluxit.columns import expand_base_columns
from fluxit.species import parse_species_form
from fluxit.units import _build_unit_registry, wrap_res_quantities

logger = logging.getLogger("fluxit")

#: ``raw.stats.method`` unset.
DEFAULT_METHOD = "basic"
#: ``raw.stats_exclude`` unset: no column is left out of the statistics.
DEFAULT_EXCLUDE = ""


# Bases recognised as science (full stats + covariances).
# Single definition of "science column" lives in fluxit.columns; the
# alias keeps this module's historical import path working (run.py).
from fluxit.columns import is_science_column as _is_science_column  # noqa: E402
from fluxit.columns import is_diagnostic_column  # noqa: E402
from fluxit.columns import is_ambient_column
from fluxit.config import DEFAULT_FAILURE_POLICY


def _ensure_scf_defaults(d: pd.DataFrame,
                         res,
                         cov_cols: list[str],
                         w_col: str | None) -> None:
    if not cov_cols or not w_col:
        return
    alias_reverse = d.attrs.get("_alias_reverse", {}) or {}
    scf = res.scf or {}
    for col in cov_cols:
        if col == w_col:
            continue
        alias = alias_reverse.get(col, col)
        key = f"{w_col}_{alias}"
        scf.setdefault(key, 1.0)
    res.scf = scf


def _compute_covariance_matrix(numeric_df: pd.DataFrame,
                               alias_reverse: dict[str, str],
                               units_current: dict[str, str],
                               ureg) -> dict[str, dict[str, Any]]:
    cov = numeric_df.cov()
    cv: dict[str, dict[str, Any]] = {}
    for col_i in cov.columns:
        alias_i = alias_reverse.get(col_i, col_i)
        row = cv.setdefault(alias_i, {})
        unit_i = units_current.get(col_i) or "dimensionless"
        for col_j in cov.columns:
            alias_j = alias_reverse.get(col_j, col_j)
            unit_j = units_current.get(col_j) or "dimensionless"
            val = cov.loc[col_i, col_j]
            if ureg is None:
                row[alias_j] = val
                continue
            try:
                row[alias_j] = ureg.Quantity(val, unit_i) * ureg.Quantity(1.0, unit_j)
            except Exception:
                row[alias_j] = ureg.Quantity(val, "dimensionless")
    return cv


def _parse_gas_measure(base: str) -> tuple[str | None, str | None]:
    return parse_species_form(base)


def _gasanalyzer_path_type(md: dict, inst_handle: str) -> str:
    from fluxit.instruments import gas_path_type
    return gas_path_type(md, inst_handle)


def _allow_openpath_mr(md: dict, inst_handle: str) -> bool:
    from fluxit.instruments import allow_openpath_mr
    return allow_openpath_mr(md, inst_handle)


_NO_FLUX_FORM_WARNED: set[tuple[str, str]] = set()


def _warn_no_flux_form(inst_handle: str, gas: str, forms: list[str]) -> None:
    """Once per analyser and gas: logged forms, none of them usable for a flux."""
    key = (inst_handle, gas)
    if key in _NO_FLUX_FORM_WARNED:
        return
    _NO_FLUX_FORM_WARNED.add(key)
    logger.warning(
        "%s on open-path analyser %s is logged only as %s. Those are not used "
        "for fluxes unless instrument.%s.allow_openpath_mr = true declares "
        "them flux-grade, so no %s flux is computed.",
        gas, inst_handle, ", ".join(forms), inst_handle, gas)


def _select_covariance_columns(d: pd.DataFrame,
                               md: dict,
                               numeric_cols: list[str]) -> tuple[list[str], str | None]:
    """Select covariance columns for the current SA.

    Uses d.attrs["_sonic_cols"] to identify which sonic's wind columns to include.
    Returns (cov_cols, w_col) for the current SA.
    """
    vid_type_map = d.attrs.get("vid_type_map", {}) or {}
    sonic_cols_map = d.attrs.get("_sonic_cols", {}) or {}

    # Current SA's wind columns
    cov_cols: list[str] = []
    w_col: str | None = None
    for base in ("U", "V", "W", "T_SONIC"):
        col = sonic_cols_map.get(base)
        if col and col in numeric_cols:
            cov_cols.append(col)
            if base == "W":
                w_col = col

    # Gas columns: select one variant per gas per analyzer
    gas_groups: dict[tuple[str, str], dict[str, str]] = {}
    for col in numeric_cols:
        if vid_type_map.get(col) != "gas_analyzer":
            continue
        base = col.split("@", 1)[0]
        gas, mtype = _parse_gas_measure(base)
        if not gas or not mtype:
            continue
        inst_handle = col.split("@", 1)[1] if "@" in col else ""
        gas_groups.setdefault((inst_handle, gas), {})[mtype] = col

    seen_gas: set[str] = set()
    from fluxit.instruments import flux_form_order
    for (inst_handle, gas), variants in sorted(gas_groups.items()):
        order = flux_form_order(md, inst_handle)
        chosen = next((variants[f] for f in order if f in variants), None)
        if chosen is None:
            _warn_no_flux_form(inst_handle, gas, sorted(variants))
        if chosen and chosen not in seen_gas:
            cov_cols.append(chosen)
            seen_gas.add(chosen)

    return cov_cols, w_col


def _statistics_default(cfg: Dict[str, Any], md: Dict[str, Any], d: pd.DataFrame, res: dict):
    """
    Compute simple statistics (mean, std, min, max, count, missing)
    for all numeric columns in the current dataset.

    Results are stored in res and a stats container attached to d.attrs.
    """
    if d.empty:
        logger.warning("statistics_driver: received empty dataframe")
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, res

    include_raw = cfg.raw.stats_include
    include_cols = None
    if include_raw:
        include_cols = {c.strip() for c in str(include_raw).split(",") if c.strip()}
        include_cols = set(expand_base_columns(d, include_cols))
    else:
        include_cols = set(d.attrs.get("_stat_cols") or [])

    exclude_raw = cfg.raw.stats_exclude or DEFAULT_EXCLUDE
    exclude_cols = {c.strip() for c in str(exclude_raw).split(",") if exclude_raw and c.strip()}
    if exclude_cols:
        exclude_cols = set(expand_base_columns(d, exclude_cols))

    numeric_df_all = d.select_dtypes(include=[np.number])
    cov_cols, w_col = _select_covariance_columns(d, md, list(numeric_df_all.columns))
    if include_cols:
        numeric_df = numeric_df_all.loc[:, [c for c in numeric_df_all.columns if c in include_cols]]
    else:
        numeric_df = numeric_df_all
    if exclude_cols:
        numeric_df = numeric_df.loc[:, [c for c in numeric_df.columns if c not in exclude_cols]]
    _ensure_scf_defaults(d, res, cov_cols, w_col)

    if d.index.name and "timestamp" in str(d.index.name).lower():
        logger.debug("Timestamp index excluded from stats")
    if numeric_df.empty:
        logger.warning("statistics_driver: no numeric columns found after filtering")
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, res

    stats = {}
    st = {}
    suffix_map = {
        "mean": "MEAN",
        "std": "STD",
        "min": "MIN",
        "max": "MAX",
        "count": "COUNT",
        "missing": "MISSING",
    }
    alias_reverse = d.attrs.get("_alias_reverse", {}) or {}
    units_current = d.attrs.get("_units_current", {}) or {}
    try:
        ureg = _build_unit_registry(cfg, cfg.get("__ini_path__", ""))
    except Exception:
        ureg = None
    n_science = 0
    n_ambient = 0
    n_aux = 0
    for col in numeric_df.columns:
        series = pd.to_numeric(numeric_df[col], errors="coerce")
        alias = alias_reverse.get(col, col)
        unit = units_current.get(col) or "dimensionless"

        if _is_science_column(col):
            # Full statistics for science variables
            n_science += 1
            stats[col] = {
                "mean": float(series.mean(skipna=True)),
                "std": float(series.std(skipna=True)),
                "min": float(series.min(skipna=True)),
                "max": float(series.max(skipna=True)),
                "count": int(series.count()),
                "missing": int(series.isna().sum()),
            }
            for k, v in stats[col].items():
                res.raw[f"{col}_{suffix_map[k]}"] = v
            mean_val = stats[col]["mean"]
            if ureg:
                st[alias] = ureg.Quantity(mean_val, unit)
            else:
                st[alias] = mean_val
            for k in ("std", "min", "max", "count", "missing"):
                val = stats[col][k]
                if ureg:
                    if k in {"std", "min", "max"}:
                        st[f"{alias}_{suffix_map[k]}"] = ureg.Quantity(val, unit)
                    else:
                        st[f"{alias}_{suffix_map[k]}"] = ureg.Quantity(val, "dimensionless")
                else:
                    st[f"{alias}_{suffix_map[k]}"] = val
        elif is_ambient_column(col):
            # Ambient state (TA, PA, RH): screened upstream like science,
            # and only its mean is wanted -- it feeds the thermodynamics.
            n_ambient += 1
            mean_val = float(series.mean(skipna=True))
            res.raw[f"{col}_MEAN"] = mean_val
            if ureg:
                st[alias] = ureg.Quantity(mean_val, unit)
            else:
                st[alias] = mean_val
        elif is_diagnostic_column(col):
            # Diagnostics are consumed upstream (sample screening, QC
            # error counts) and then dropped: no summary statistic of a
            # flag/bit field is meaningful, so they get none.
            continue
        else:
            # Auxiliary/instrumental variables: median only (robust)
            n_aux += 1
            median_val = float(series.median(skipna=True))
            res.raw[f"{col}_MEDIAN"] = median_val
            if ureg:
                st[alias] = ureg.Quantity(median_val, unit)
            else:
                st[alias] = median_val
    cov_df = numeric_df_all.loc[:, [c for c in cov_cols if c in numeric_df_all.columns]]
    if not cov_df.empty:
        res.cv = _compute_covariance_matrix(cov_df, alias_reverse, units_current, ureg)
    else:
        res.cv = {}
    logger.debug("statistics_driver: %d science (full stats) + %d ambient (mean) "
                 "+ %d auxiliary (median only)", n_science, n_ambient, n_aux)
    res.st = st

    # Maximum horizontal wind speed in the slot, EP ``WS_MAX``.
    # Computed on rotated, time-lag-aligned ``d`` (mean-preserving detrend
    # in FluxIT keeps U/V means physical, so max(sqrt(U²+V²)) is meaningful).
    sonic_cols = d.attrs.get("_sonic_cols", {}) or {}
    u_col = sonic_cols.get("U")
    v_col = sonic_cols.get("V")
    if u_col and v_col and u_col in numeric_df.columns and v_col in numeric_df.columns:
        ua = pd.to_numeric(numeric_df[u_col], errors="coerce").to_numpy(dtype=float)
        va = pd.to_numeric(numeric_df[v_col], errors="coerce").to_numpy(dtype=float)
        ws = np.sqrt(ua**2 + va**2)
        if np.any(np.isfinite(ws)):
            res.raw["WS_MAX"] = float(np.nanmax(ws))

    res.raw = wrap_res_quantities(cfg, res.raw)
    return cfg, md, res


def statistics_custom(cfg: Dict[str, Any], md: Dict[str, Any], d: pd.DataFrame, res: dict):
    dotted = cfg.raw.stats.custom_callable
    if not dotted:
        raise ValueError("raw.stats.custom_callable is required for custom stats.")
    extra = cfg.raw.stats.custom_extra_path
    fn = _load_callable_from_str(dotted, extra)
    out = fn(cfg, md, d, res)
    if not isinstance(out, tuple) or len(out) != 3:
        raise ValueError("Custom stats callable must return (cfg, md, res).")
    return out


def statistics_driver(cfg: Dict[str, Any], md: Dict[str, Any], d: pd.DataFrame, res: dict):
    if d.empty:
        logger.warning("statistics_driver: received empty dataframe")
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, res

    algo = str(cfg.raw.stats.method or DEFAULT_METHOD).lower()
    failure = str(cfg.raw.stats.failure_policy or DEFAULT_FAILURE_POLICY).lower()

    try:
        if algo in {"none", "off", "skip"}:
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, res
        if algo in {"basic", "default", "statistics"}:
            return _statistics_default(cfg, md, d, res)
        if algo == "custom":
            cfg, md, res = statistics_custom(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, res
        logger.warning("Unknown stats method '%s'; skipping stats.", algo)
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, res
    except Exception as e:
        if failure == "skip":
            logger.error("Stats step failed (skip): %s", e)
            return cfg, md, res
        if failure == "warn":
            logger.warning("Stats step failed (warn): %s", e)
            return cfg, md, res
        raise
