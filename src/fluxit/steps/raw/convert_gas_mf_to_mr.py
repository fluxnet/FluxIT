"""Convert gas mole fractions (MF) to mixing ratios (MR) at raw-data level.

For closed-path analyzers, MF → MR conversion must happen point-by-point
before averaging because the conversion is nonlinear:

    MR = MF / (1 − χ_H2O)

where χ_H2O is the H2O mole fraction from the same analyzer.  H2O itself
is self-referential: MR = MF / (1 − MF).

Open-path analyzers measuring molar density (MD) are left untouched.

A **closed-path** analyzer that reports a gas only as molar density is
converted too, because for a closed path the mixing ratio is the
appropriate quantity and the open-path treatment (flux = cov(w, rho) plus
WPL with *ambient* temperature and pressure terms) is wrong: the cell damps
the temperature fluctuations the ambient WPL terms correct for. The
conversion is point by point, with the analyzer's own high-frequency cell
temperature and pressure (``T_CELL@<handle>``, ``PRESS_CELL@<handle>``):

    chi = rho * R * T_cell / P_cell        (MD -> mole fraction, MF)

after which the MF -> MR step below dries it with the analyzer's H2O. It
runs here, the first raw step, because a cross-column sample-wise operation
is only valid before ``compensate_timelag`` shifts the gas columns.

Cell temperature and pressure are not in the variables taxonomy, so the
store holds them in the units the file had; the conversion therefore needs
each one's ``[vid.<VID>] source_units`` in the metadata and converts it to
K and Pa itself. Without them nothing is converted, a warning says why,
``md_closed_path_unconverted`` in ``res.raw`` lists the columns, and the
flux step computes no flux for them (``fluxes.closed_path_left_out``;
metadata validation's ``closed-path-cell-units-missing`` says so first).
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from fluxit.config import DEFAULT_FAILURE_POLICY
from fluxit.constants import RU
from fluxit.species import parse_species_form
from fluxit.units import CELL_UNITS, _build_unit_registry, wrap_res_quantities

logger = logging.getLogger("fluxit")


def _gasanalyzer_path_type(md: dict, inst_handle: str) -> str:
    from fluxit.instruments import gas_path_type
    return gas_path_type(md, inst_handle)


def _mf_col_name_to_mr(col: str) -> str:
    """Rename a MOLE_FRACTION or _MF column to its MIXING_RATIO / _MR equivalent."""
    base, inst = col.split("@", 1) if "@" in col else (col, "")
    if base.endswith("_MOLE_FRACTION"):
        new_base = base[: -len("_MOLE_FRACTION")] + "_MIXING_RATIO"
    elif base.endswith("_MF"):
        new_base = base[: -len("_MF")] + "_MR"
    else:
        return col
    return f"{new_base}@{inst}" if inst else new_base


def _md_col_name_to_mf(col: str) -> str:
    """Rename a MOLAR_DENSITY or _MD column to its MOLE_FRACTION / _MF equivalent."""
    base, inst = col.split("@", 1) if "@" in col else (col, "")
    if base.endswith("_MOLAR_DENSITY"):
        new_base = base[: -len("_MOLAR_DENSITY")] + "_MOLE_FRACTION"
    elif base.endswith("_MD"):
        new_base = base[: -len("_MD")] + "_MF"
    else:
        return col
    return f"{new_base}@{inst}" if inst else new_base


def names_after_conversion(col: str) -> tuple[str, ...]:
    """``col`` and every name this step can give it, in the order it gives
    them: a molar density a closed path converts becomes a mole fraction
    (``_convert_closed_path_md_to_mf``), and a mole fraction a mixing ratio
    (``_convert_mf_to_mr``). Whether a slot's column is converted depends on
    its analyzer (``converted_gas_bases``); these are the names it can have
    after the step, for a reader that looks a gas up by name (fluxit-219)."""
    out = [col]
    if parse_species_form(col)[1] == "MD":
        out.append(_md_col_name_to_mf(col))
    if parse_species_form(out[-1])[1] == "MF":
        out.append(_mf_col_name_to_mr(out[-1]))
    return tuple(out)


#: The analyser's own cell variables the closed-path MD -> MF conversion
#: needs, temperature first.
CELL_BASES = ("T_CELL", "PRESS_CELL")


def _cell_units(md: dict[str, Any], col: str) -> str:
    block = md.get(f"vid.{col}")
    return str(block.get("source_units") or "").strip() if isinstance(block, dict) else ""


def cell_units_undeclared(md: dict[str, Any], inst_handle: str) -> list[str]:
    """The cell variables of analyser ``inst_handle`` (``T_CELL@<handle>``,
    ``PRESS_CELL@<handle>``) whose ``[vid.<VID>] source_units`` the metadata
    does not declare, in :data:`CELL_BASES` order. ``md`` is the assembled
    metadata or any mapping with its ``vid.<VID>`` blocks."""
    return [f"{b}@{inst_handle}" for b in CELL_BASES
            if not _cell_units(md, f"{b}@{inst_handle}")]


def molar_density_only_species(forms: dict[str, Any]) -> list[str]:
    """The species of one analyser it gives only as a molar density:
    ``forms`` maps species to the forms the analyser has for it (any
    container of ``"MD"``, ``"MF"``, ``"MR"`` ...). Sorted."""
    return sorted(sp for sp, fs in forms.items()
                  if "MD" in fs and "MF" not in fs and "MR" not in fs)


def _cell_series_si(cfg: dict[str, Any], md: dict[str, Any], d: pd.DataFrame,
                    base: str, inst_handle: str, to_unit: str) -> np.ndarray | None:
    """The analyzer's cell temperature or pressure in ``to_unit`` (K, Pa),
    converted from its declared ``source_units``; None if the column or the
    declaration is missing."""
    col = f"{base}@{inst_handle}"
    if col not in d.columns:
        return None
    unit = _cell_units(md, col)
    if not unit:
        return None
    arr = pd.to_numeric(d[col], errors="coerce").to_numpy(dtype=float)
    ureg = _build_unit_registry(cfg, cfg.get("__ini_path__", ""))
    return np.asarray(ureg.Quantity(arr, unit).to(to_unit).magnitude, dtype=float)


def _convert_closed_path_md_to_mf(cfg: dict[str, Any], md: dict[str, Any],
                                  d: pd.DataFrame, res) -> None:
    """Point-by-point MD -> MF for closed-path analyzers whose gas is
    reported only as molar density (no MR or MF of the same species on the
    same analyzer). See the module docstring."""
    vid_type_map = d.attrs.get("vid_type_map", {}) or {}
    forms: dict[str, dict[str, dict[str, str]]] = {}   # inst -> species -> form -> col
    for col in d.columns:
        if vid_type_map.get(col) != "gas_analyzer" or "@" not in col:
            continue
        base, inst_handle = col.split("@", 1)
        species, form = parse_species_form(base)
        if species and form in {"MD", "MF", "MR"}:
            forms.setdefault(inst_handle, {}).setdefault(species, {})[form] = col

    rename_map: dict[str, str] = {}
    unconverted: list[str] = []
    for inst_handle, by_species in forms.items():
        if _gasanalyzer_path_type(md, inst_handle) != "closed":
            continue
        md_only = {sp: by_species[sp]["MD"] for sp in molar_density_only_species(by_species)}
        if not md_only:
            continue
        t_cell = _cell_series_si(cfg, md, d, "T_CELL", inst_handle, CELL_UNITS["T_CELL"])
        p_cell = _cell_series_si(cfg, md, d, "PRESS_CELL", inst_handle, CELL_UNITS["PRESS_CELL"])
        if t_cell is None or p_cell is None:
            unconverted.extend(md_only.values())
            logger.warning(
                "Closed-path analyzer %s reports %s only as molar density, but "
                "T_CELL@%s / PRESS_CELL@%s with declared source_units are not both "
                "available: left as molar density, and no flux is computed for "
                "it (the open-path treatment does not apply to a closed path). "
                "Declare the cell temperature and pressure to have it converted "
                "to mixing ratio.",
                inst_handle, ", ".join(sorted(md_only)), inst_handle, inst_handle)
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            factor = RU * t_cell / p_cell
        factor[~(np.isfinite(factor) & (t_cell > 0) & (p_cell > 0))] = np.nan
        for species, col in md_only.items():
            rho = pd.to_numeric(d[col], errors="coerce").to_numpy(dtype=float)
            d[col] = rho * factor
            rename_map[col] = _md_col_name_to_mf(col)

    if rename_map:
        d.rename(columns=rename_map, inplace=True)
        _update_attrs_after_rename(d, rename_map)
        units = d.attrs.get("_units_current")
        if isinstance(units, dict):
            for new in rename_map.values():
                units[new] = "mol/mol"
        logger.info("convert_gas_mf_to_mr: closed-path MD -> MF with cell T/P: %s",
                    ", ".join(f"{a} → {b}" for a, b in rename_map.items()))
        res.raw["md_to_mf_converted"] = list(rename_map.keys())
    if unconverted:
        res.raw["md_closed_path_unconverted"] = unconverted


def converted_gas_bases(inst_handle: str, bases: list[str], path_type: str,
                        vid_blocks: dict[str, Any]) -> dict[str, str]:
    """What this step turns each gas VID base of one analyzer into.

    ``bases``: the analyzer's VID bases (``CO2_MOLAR_DENSITY``, ...);
    ``vid_blocks``: ``{"vid.<VID>": {"source_units": ...}}`` as in the
    metadata. Returns ``{original base: base after the step}`` -- the names
    the reduction's spectra and summary carry, so anything built from the
    metadata's VIDs (the spectral column map) can find them. Mirrors the
    two passes exactly: closed-path MD-only -> MF when both cell variables
    declare source_units; then MF -> MR when the analyzer has H2O (in any
    form that reaches MF).
    """
    path = (path_type or "").strip().lower()
    by_species: dict[str, dict[str, str]] = {}
    for base in bases:
        species, form = parse_species_form(base)
        if species and form in {"MD", "MF", "MR"}:
            by_species.setdefault(species, {})[form] = base

    cell_ok = path == "closed" and not cell_units_undeclared(vid_blocks, inst_handle)
    out: dict[str, str] = {}
    after_md: dict[str, str] = {}
    for species, forms in by_species.items():
        for form, base in forms.items():
            new = base
            if form == "MD" and cell_ok and "MF" not in forms and "MR" not in forms:
                new = _md_col_name_to_mf(base)
            after_md[base] = new
    h2o_mf = any(parse_species_form(b)[0] == "H2O" and parse_species_form(b)[1] == "MF"
                 for b in after_md.values())
    for base, new in after_md.items():
        if path in {"closed", ""} and parse_species_form(new)[1] == "MF" and h2o_mf:
            new = _mf_col_name_to_mr(new)
        out[base] = new
    return out


def convert_gas_mf_to_mr_driver(cfg: dict[str, Any], md: dict[str, Any],
                                 d: pd.DataFrame, res) -> tuple:
    """Convert MF columns to MR for closed-path gas analyzers.

    Follows the standard driver pattern. The step always runs: a mole
    fraction is converted to mixing ratio whenever the analyzer's water is
    available, and there is no switch to keep it as a mole fraction. The one
    config key is ``raw.convert_gas_mf_to_mr.failure_policy`` (default
    ``fail``), what to do if the conversion raises.
    """
    if d.empty:
        return cfg, md, d, res

    failure = str(cfg.get("raw.convert_gas_mf_to_mr.failure_policy") or DEFAULT_FAILURE_POLICY).lower()

    try:
        _convert_closed_path_md_to_mf(cfg, md, d, res)
        cfg, md, d, res = _convert_mf_to_mr(cfg, md, d, res)
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res

    except Exception as e:
        if failure == "skip":
            logger.error("convert_gas_mf_to_mr failed (skip): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if failure == "warn":
            logger.warning("convert_gas_mf_to_mr failed (warn): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        raise


def _convert_mf_to_mr(cfg: dict[str, Any], md: dict[str, Any],
                       d: pd.DataFrame, res) -> tuple:
    """Point-by-point MF → MR conversion for closed-path analyzers."""
    vid_type_map = d.attrs.get("vid_type_map", {}) or {}

    # Group MF columns by analyzer
    # {inst_handle: {species: col_name}}
    mf_by_analyzer: dict[str, dict[str, str]] = {}
    for col in d.columns:
        if vid_type_map.get(col) != "gas_analyzer":
            continue
        if "@" not in col:
            continue
        base, inst_handle = col.split("@", 1)
        species, form = parse_species_form(base)
        if species and form == "MF":
            path_type = _gasanalyzer_path_type(md, inst_handle)
            if path_type in {"closed", ""}:
                mf_by_analyzer.setdefault(inst_handle, {})[species] = col

    if not mf_by_analyzer:
        return cfg, md, d, res

    rename_map: dict[str, str] = {}
    converted_count = 0

    for inst_handle, species_cols in mf_by_analyzer.items():
        h2o_mf_col = species_cols.get("H2O")
        h2o_mf_arr = None
        if h2o_mf_col:
            h2o_mf_arr = pd.to_numeric(d[h2o_mf_col], errors="coerce").to_numpy()

        for species, col in species_cols.items():
            arr = pd.to_numeric(d[col], errors="coerce").to_numpy()

            if species == "H2O":
                # Self-referential: MR = MF / (1 - MF)
                with np.errstate(divide="ignore", invalid="ignore"):
                    mr_arr = arr / (1.0 - arr)
                mr_arr[arr >= 1.0] = np.nan
            elif h2o_mf_arr is not None:
                # MR = MF / (1 - χ_H2O)
                with np.errstate(divide="ignore", invalid="ignore"):
                    mr_arr = arr / (1.0 - h2o_mf_arr)
                mr_arr[h2o_mf_arr >= 1.0] = np.nan
            else:
                # No H2O available on this analyzer — cannot convert
                logger.debug(
                    "Cannot convert %s MF→MR: no H2O on analyzer %s", species, inst_handle
                )
                continue

            new_col = _mf_col_name_to_mr(col)
            if new_col in d.columns:
                # MR column already exists — drop the MF column, keep existing MR
                d.drop(columns=[col], inplace=True)
                logger.debug("convert_gas_mf_to_mr: %s dropped (MR column %s already exists)", col, new_col)
            else:
                d[col] = mr_arr
                rename_map[col] = new_col
            converted_count += 1

    # Rename columns and update attrs
    if rename_map:
        d.rename(columns=rename_map, inplace=True)
        _update_attrs_after_rename(d, rename_map)
        logger.info(
            "convert_gas_mf_to_mr: converted %d columns: %s",
            converted_count,
            ", ".join(f"{old} → {new}" for old, new in rename_map.items()),
        )
        res.raw["mf_to_mr_converted"] = list(rename_map.keys())

    return cfg, md, d, res


def _update_attrs_after_rename(d: pd.DataFrame, rename_map: dict[str, str]) -> None:
    """Update DataFrame attrs to reflect renamed columns."""
    for attr_name in ("vid_type_map", "vid_base_map", "vid_role_map", "vid_inst_map",
                      "_units_current"):
        attr = d.attrs.get(attr_name)
        if not isinstance(attr, dict):
            continue
        updated = {}
        for k, v in attr.items():
            updated[rename_map.get(k, k)] = v
        d.attrs[attr_name] = updated

    # Update _stat_cols (list of column names)
    stat_cols = d.attrs.get("_stat_cols")
    if isinstance(stat_cols, list):
        d.attrs["_stat_cols"] = [rename_map.get(c, c) for c in stat_cols]

    # Update alias maps
    alias_map = d.attrs.get("_alias_map")
    if isinstance(alias_map, dict):
        updated = {}
        for k, v in alias_map.items():
            new_k = rename_map.get(k, k)
            updated[new_k] = v
        d.attrs["_alias_map"] = updated

    alias_reverse = d.attrs.get("_alias_reverse")
    if isinstance(alias_reverse, dict):
        updated = {}
        for k, v in alias_reverse.items():
            new_v = rename_map.get(v, v)
            updated[k] = new_v
        d.attrs["_alias_reverse"] = updated

    # Update _stat_cols
    stat_cols = d.attrs.get("_stat_cols")
    if isinstance(stat_cols, list):
        d.attrs["_stat_cols"] = [rename_map.get(c, c) for c in stat_cols]
