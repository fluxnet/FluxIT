"""Derive the sonic temperature from the speed of sound.

Some sonics log the speed of sound and no sonic temperature (US-Jo3's CSAT3
between 2021-10-30 and 2021-11-12; EddyPro's ``sos`` variable, which
``ep2fluxit`` writes as ``SOS@<handle>`` in m/s, DESIGN.md D11). EddyPro turns
such a column into a temperature on read, before any processing::

    fRaw(1:N, j) = (fRaw(1:N, j))**2 / 403.        ! src_common/define_all_var_set.f90:103

kelvin from m/s. The constant is gamma * R_d of dry air rounded as EddyPro
has it (1.4 x 287.04 = 401.9; EddyPro writes 403, and this step uses
EddyPro's number so the two agree to the digit, DESIGN.md D14,
``constants.SOS_TO_T_SONIC``).

The step is the first of the raw pipeline, so the derived ``T_SONIC@<handle>``
is what every later step sees -- the as-measured statistics, the plausibility
screen, despiking, the QC battery, the rotation, the flux stage -- in both
``process`` and the reduction. A sonic that logs both keeps the logged
temperature and the speed of sound stays an auxiliary column
(``aqueduct/DECISIONS.md`` 461). The slot says which it had: ``T_SONIC_SOURCE``
is ``logged`` or ``derived_sos`` in the output (462).

Method key ``raw.derive_sonic_temperature``: ``auto`` (default) derives where
the sonic logs no temperature; ``none`` leaves such a state without one, as
every run did before 2026-10-19. The key exists because the reduction recipe
pins every step by its method key and the reuse cache's identity records it
(463); nothing else reads it.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from fluxit.aliases import build_alias_map, build_alias_reverse
from fluxit.columns import resolve_column
from fluxit.constants import SOS_TO_T_SONIC
from fluxit.units import _build_unit_registry, wrap_res_quantities

logger = logging.getLogger("fluxit")

#: The values of ``T_SONIC_SOURCE`` in the output.
SOURCE_LOGGED = "logged"
SOURCE_DERIVED = "derived_sos"

_OFF = {"none", "off", "skip", "false", "0"}
_METRES_PER_SECOND = {"m/s", "m s-1", "m s^-1", "meter / second", "meter/second", "m/sec"}


def derive_sonic_temperature_driver(cfg, md, d, res):
    """``T_SONIC@<sonic> = SOS@<sonic>^2 / 403`` K where the sonic logs no
    temperature; ``T_SONIC_SOURCE`` says which the slot had."""
    if d.empty:
        return cfg, md, d, res

    algo = str(cfg.get("raw.derive_sonic_temperature") or "auto").strip().lower()
    handle = d.attrs.get("sa_handle")
    sonic_cols = d.attrs.get("_sonic_cols")
    if not isinstance(sonic_cols, dict):
        sonic_cols = {}
        d.attrs["_sonic_cols"] = sonic_cols

    ts_col = sonic_cols.get("T_SONIC") or resolve_column(d, "T_SONIC", handle)
    if ts_col is not None and _has_values(d[ts_col]):
        # A logged sonic temperature wins; the speed of sound, if any, stays
        # an auxiliary column (461). A column with no value in the slot is
        # not a logged temperature: a store's daily parquet carries the union
        # of its files' columns, so a speed-of-sound archive read from the
        # store comes with an all-missing T_SONIC@<handle> beside it.
        res.raw["T_SONIC_SOURCE"] = SOURCE_LOGGED
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res

    if algo in _OFF:
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res
    if algo != "auto":
        logger.warning("raw.derive_sonic_temperature = %r is not a method (auto | none); "
                       "deriving as 'auto'.", algo)

    sos_col = sonic_cols.get("SOS") or resolve_column(d, "SOS", handle)
    if sos_col is None or not _has_values(d[sos_col]):
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res

    units = d.attrs.get("_units_current")
    unit = str((units or {}).get(sos_col) or "m/s").strip()
    sos = pd.to_numeric(d[sos_col], errors="coerce").to_numpy(dtype=float)
    if unit not in _METRES_PER_SECOND:
        ureg = _build_unit_registry(cfg, cfg.get("__ini_path__", ""))
        sos = np.asarray(ureg.Quantity(sos, unit).to("m/s").magnitude, dtype=float)

    new = f"T_SONIC@{handle}" if handle else "T_SONIC"
    d[new] = sos ** 2 / SOS_TO_T_SONIC
    _register_column(d, new, handle)
    sonic_cols["T_SONIC"] = new
    res.raw["T_SONIC_SOURCE"] = SOURCE_DERIVED
    logger.info("derive_sonic_temperature: %s = %s^2 / %g K (EddyPro's constant): "
                "the sonic logs the speed of sound and no temperature.",
                new, sos_col, SOS_TO_T_SONIC)
    res.raw = wrap_res_quantities(cfg, res.raw)
    return cfg, md, d, res


def _has_values(series: pd.Series) -> bool:
    """At least one finite sample in the slot."""
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return bool(np.isfinite(values).any())


def _register_column(d: pd.DataFrame, new: str, handle: str | None) -> None:
    """Make the derived column known where the raw reader and the store
    reader would have registered a logged one: its unit (K), the statistics
    column list, the VID maps and the alias maps."""
    units = d.attrs.get("_units_current")
    if isinstance(units, dict):
        units[new] = "K"
    stat_cols = d.attrs.get("_stat_cols")
    if isinstance(stat_cols, list) and new not in stat_cols:
        stat_cols.append(new)
    for attr, value in (("vid_map", new), ("vid_base_map", "T_SONIC"),
                        ("vid_role_map", handle), ("vid_inst_map", handle),
                        ("vid_type_map", "anemometer")):
        mapping = d.attrs.get(attr)
        if isinstance(mapping, dict) and value is not None:
            mapping[new] = value
    if isinstance(d.attrs.get("_alias_map"), dict):
        d.attrs["_alias_map"] = build_alias_map(d.columns)
        d.attrs["_alias_reverse"] = build_alias_reverse(d.columns)
