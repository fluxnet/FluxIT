"""Plausibility of the reduction's per-slot means: what they say about a
sensor, as coded notes (:mod:`fluxit.notes`).

The reduction summary (``<store>/ec/reduction/<slot seconds>/summary.parquet``) is where
FluxIT first holds per-slot means of the EC system's air temperature, the
sonic temperature and the humidity together. A note here never gates
anything and changes no number; the note says, for a reader of the store
(a UI), when an air temperature looks wrong.

``air-temperature-implausible``: thermodynamics prefers the EC system's air
temperature (``TA``, ``T_AIR``, ``AIR_TEMPERATURE``) to the sonic's. A dead
or miswired probe drove the air density, the humidity and every flux
silently (San Joaquin: about -26 degC, 38-49 K below the
sonic) until thermodynamics learnt to check it slot by slot against the
same corrected sonic and tolerance (:func:`humidity_corrected_sonic`,
:func:`tolerance_from`) and take the corrected sonic where it is beyond
(:func:`sonic_fallback_from`; the output's ``TA_USED_SOURCE``, task 075).
The note is the run's summary of that. Each slot's mean air temperature
is compared with the air temperature the slot's sonic temperature gives
once corrected for humidity, as thermodynamics corrects it (van Dijk et
al. 2004:
``T = T_s / (1 + 0.51 q)``). A slot without a humidity mean, a sonic mean or
an air-temperature mean is not compared: the uncorrected sonic temperature
is not used in its place.

Thermodynamics prefers a biomet TA to both (``biomet.use_for_td``), and a
dead biomet probe drives the same numbers. The reduction echoes each slot's
biomet means onto the summary as ``bm_<variable>`` (``reduce.
_overlay_biomet_on_summary``), in the store's canonical unit, kelvin for a
temperature (``store.manifest.biomet_units``); thermodynamics reads the
same number as kelvin. :func:`biomet_air_temperature_notes` picks, slot by
slot, the biomet variable thermodynamics would take
(``thermodynamics._resolve_biomet_var``) and compares it in the same way:
one note per biomet variable, the subject ``biomet.vid.<variable>``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fluxit.columns import column_base, column_role_id
from fluxit.config import flag_on

#: ``flux_computation.barometric_pressure_formula`` unset: the pressure
#: from the elevation, where none is measured, is the ISA's.
DEFAULT_BAROMETRIC_FORMULA = "isa"
from fluxit.constants import MW, RU
from fluxit.notes import Note

#: The column bases thermodynamics reads as the EC system's air temperature,
#: in its order (``thermodynamics.py``, ``_find_stat_value``).
AIR_TEMPERATURE_BASES = ("TA", "T_AIR", "AIR_TEMPERATURE")

#: The default tolerance, K: a run whose median absolute difference between
#: the air temperature and the humidity-corrected sonic temperature exceeds
#: it carries the note (``onboarding.air_temperature_tolerance``). The
#: sonic-derived air temperature is normally within 1-2 K of a working probe.
DEFAULT_TOLERANCE_K = 5.0

#: ``Rv/Rd - 1``, the sonic temperature's humidity coefficient, as
#: ``thermodynamics.py`` uses it (``ALPHA_Q``).
_ALPHA_Q = 0.51

#: The pressure assumed for a slot without a PA mean, Pa. It enters only
#: an open-path humidity (molar density -> mole fraction), where a 10 %
#: error in it moves the corrected sonic temperature by under 0.2 K.
_P_DEFAULT_PA = 101325.0

#: The humidity columns, in ``reduce._find_special_cols``'s order.
_H2O_BASES = ("H2O_MIXING_RATIO", "H2O_MOLE_FRACTION", "H2O_MOLAR_DENSITY")


def _note(level: str, *, code: str, subject: str, message: str,
          **values) -> Note:
    return Note(level=level, code=code, subject=subject, message=message,
                source="reduce", values=values)


def tolerance_from(cfg) -> float:
    """``onboarding.air_temperature_tolerance`` (K) from the project's
    configuration; the default where it is absent or not a positive
    number."""
    try:
        raw = cfg.get("onboarding.air_temperature_tolerance") if cfg else None
        value = float(raw) if raw not in (None, "") else DEFAULT_TOLERANCE_K
    except (TypeError, ValueError):
        return DEFAULT_TOLERANCE_K
    return value if math.isfinite(value) and value > 0 else DEFAULT_TOLERANCE_K


def _mean_columns(summary: pd.DataFrame) -> dict[str, list[str]]:
    """The summary's ``mean_<column>`` columns, by the column's base."""
    out: dict[str, list[str]] = {}
    for c in summary.columns:
        if isinstance(c, str) and c.startswith("mean_"):
            out.setdefault(column_base(c[5:]), []).append(c[5:])
    return {b: sorted(cols) for b, cols in out.items()}


def sonic_fallback_from(cfg) -> bool:
    """``flux_computation.air_temperature_sonic_fallback`` from the
    project's configuration, on by default: whether thermodynamics takes the
    humidity-corrected sonic temperature in a slot whose air temperature is
    beyond :func:`tolerance_from` of it."""
    raw = cfg.get("flux_computation.air_temperature_sonic_fallback") if cfg else None
    return flag_on(raw, default=True)


#: The humidity forms, as ``thermodynamics._select_h2o_stat`` names them, by
#: the summary column's base.
_H2O_FORMS = {"H2O_MIXING_RATIO": "MR", "H2O_MOLE_FRACTION": "MF",
              "H2O_MOLAR_DENSITY": "MD"}


def humidity_corrected_sonic(t_sonic, h2o, form: str, pa):
    """The air temperature (K) a sonic temperature ``t_sonic`` (K) gives,
    corrected for humidity: ``T_s / (1 + 0.51 q)`` (van Dijk et al. 2004),
    with ``q`` from the H2O mean ``h2o`` in the store's unit of its ``form``
    (``MR`` mol per mol dry air, ``MF`` mol/mol, ``MD`` mol/m^3) and the
    pressure ``pa`` (Pa, read for a molar density only). Scalars or arrays;
    NaN where the inputs are missing or not physical. The one definition
    the note (:func:`air_temperature_notes`) and thermodynamics' fallback
    (``steps/flux/thermodynamics.py``) compare an air temperature with."""
    ts = np.asarray(t_sonic, dtype=float)
    x = np.asarray(h2o, dtype=float)
    p = np.asarray(pa, dtype=float)
    p = np.where(np.isfinite(p) & (p > 0), p, _P_DEFAULT_PA)
    ok = np.isfinite(ts) & (ts > 0) & np.isfinite(x) & (x >= 0)
    ts = np.where(ok, ts, np.nan)
    x = np.where(ok, x, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = _mole_fraction(x, form, ts, p)
        x = np.where((x >= 0) & (x < 1), x, np.nan)
        return ts / (1.0 + _ALPHA_Q * _specific_humidity(x))


def _mole_fraction(h2o: np.ndarray, form: str, t_sonic: np.ndarray,
                   pa: np.ndarray) -> np.ndarray:
    """The H2O mole fraction (wet air, mol/mol) per slot from its mean in
    the store's unit: a mixing ratio (``MR``, mol per mol dry air), a mole
    fraction (``MF``), or a molar density (``MD``, mol/m^3,
    :func:`open_path_mole_fraction`)."""
    if form == "MR":
        return h2o / (1.0 + h2o)
    if form == "MF":
        return h2o.copy()
    return open_path_mole_fraction(h2o, t_sonic, pa)


#: The fixed-point steps of :func:`open_path_mole_fraction`. Each shrinks the
#: error by ``0.51 T dq/dT``, under 0.02 for any air on Earth (0.007 at 300
#: K and 20 mmol/mol), so eight leave it below the last bit of a float.
_OPEN_PATH_STEPS = 8


def open_path_mole_fraction(h2o_md, t_sonic, pa):
    """The H2O mole fraction (wet air, mol/mol) of an open path's molar
    density ``h2o_md`` (mol/m^3) where the slot's air temperature is its
    sonic ``t_sonic`` (K) corrected for humidity from that same mole
    fraction (task 107): ``x = MD R T / P`` and ``T = T_s / (1 + 0.51
    q(x))``, solved together by fixed-point iteration from ``T = T_s``
    (:data:`_OPEN_PATH_STEPS` steps), at the pressure ``pa`` (Pa). A molar
    density relates to a partial pressure through the temperature of the
    air in the path, not the sonic's virtual-like one, which runs 1-2 K
    above it from humidity alone. The one definition the TA checks
    (:func:`humidity_corrected_sonic`) and thermodynamics where it takes the
    sonic (``thermodynamics.ec_humidity`` and the driver) form an open
    path's humidity by. Scalars or arrays; the caller screens the
    inputs."""
    md = np.asarray(h2o_md, dtype=float)
    ts = np.asarray(t_sonic, dtype=float)
    p = np.asarray(pa, dtype=float)
    ta = ts.copy()
    x = np.zeros_like(md * ts)
    with np.errstate(invalid="ignore", divide="ignore"):
        for _ in range(_OPEN_PATH_STEPS):
            x = md * RU * ta / p
            ta = ts / (1.0 + _ALPHA_Q * _specific_humidity(x))
    return x


def _specific_humidity(x: np.ndarray) -> np.ndarray:
    """q (kg/kg) from the mole fraction: rho_w / (rho_d + rho_w), the
    ratio thermodynamics forms from the partial pressures."""
    mv, md = MW["H2O"], MW["AIR"]
    return x * mv / (x * mv + (1.0 - x) * md)


def sonic_air_temperature(summary: pd.DataFrame, sonic_col: str,
                          h2o_col: str, pa_col: str | None) -> np.ndarray:
    """Each slot's air temperature from its mean sonic temperature,
    corrected for humidity (K); NaN where the slot has no humidity or no
    sonic mean, or where they are not physical."""
    ts = pd.to_numeric(summary[f"mean_{sonic_col}"], errors="coerce").to_numpy(float)
    h2o = pd.to_numeric(summary[f"mean_{h2o_col}"], errors="coerce").to_numpy(float)
    if pa_col is not None:
        pa = pd.to_numeric(summary[f"mean_{pa_col}"], errors="coerce").to_numpy(float)
    else:
        pa = np.full(len(summary), _P_DEFAULT_PA)
    return humidity_corrected_sonic(ts, h2o, _H2O_FORMS[column_base(h2o_col)], pa)


def _slot_text(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%S")


def _difference_note(diff: np.ndarray, times: np.ndarray, tolerance_k: float,
                     *, subject: str, message) -> Note | None:
    """The ``air-temperature-implausible`` note for one air temperature's
    per-slot differences from the corrected sonic (K, NaN where not
    compared), or None when nothing was compared or the median absolute
    difference is within the tolerance. ``message(median, compared,
    beyond)`` words it."""
    compared = np.isfinite(diff)
    if not compared.any():
        return None
    if float(np.median(np.abs(diff[compared]))) <= tolerance_k:
        return None
    beyond = compared & (np.abs(diff) > tolerance_k)
    median = float(np.median(diff[compared]))
    first = _slot_text(times[beyond][0]) if beyond.any() else None
    last = _slot_text(times[beyond][-1]) if beyond.any() else None
    return _note(
        "warning", code="air-temperature-implausible", subject=subject,
        message=message(median, int(compared.sum()), int(beyond.sum())),
        median_difference=round(median, 3),
        slots=int(beyond.sum()),
        slots_compared=int(compared.sum()),
        tolerance=float(tolerance_k),
        first_slot_utc=first, last_slot_utc=last)


def _sorted_by_time(summary: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    order = np.argsort(pd.to_datetime(summary["timestamp"]).to_numpy(), kind="stable")
    summary = summary.iloc[order].reset_index(drop=True)
    return summary, pd.to_datetime(summary["timestamp"]).to_numpy()


def _humidity_and_pressure(cols: dict[str, list[str]]) -> tuple[str | None, str | None]:
    h2o_col = next((cols[b][0] for b in _H2O_BASES if cols.get(b)), None)
    return h2o_col, (cols.get("PA") or [None])[0]


def _where_taken(sonic_fallback: bool) -> str:
    """What the note says thermodynamics does with the air temperature."""
    if sonic_fallback:
        return (" on the days it follows the sonic, and the humidity-corrected "
                "sonic on the days it does not and sits far from it; on a day "
                "with too few slots to judge, slot by slot (TA_USED_SOURCE)")
    return (" in every slot (flux_computation.air_temperature_sonic_fallback "
            "is off)")


def air_temperature_notes(summary: pd.DataFrame,
                          tolerance_k: float = DEFAULT_TOLERANCE_K,
                          *, sonic_fallback: bool = True) -> list[Note]:
    """One ``air-temperature-implausible`` note per air-temperature column
    of the summary whose slots' median absolute difference from the
    humidity-corrected sonic temperature exceeds ``tolerance_k`` (K).

    The sonic is the air temperature's own instrument's when it has one,
    else the first in column order; the humidity is the first of the
    mixing ratio, the mole fraction and the molar density the summary
    holds; the pressure is the first PA. Values (:data:`fluxit.notes.
    NOTE_VALUES`): the signed ``median_difference`` (air minus sonic, K,
    over the slots compared), how many slots differ by more than the
    tolerance (``slots``) of how many compared (``slots_compared``), the
    ``tolerance``, and the starts of the first and last such slot in UTC
    (``first_slot_utc``, ``last_slot_utc``, ISO). No note where nothing
    could be compared. ``sonic_fallback`` is :func:`sonic_fallback_from`'s:
    it decides what the message says thermodynamics does with the column."""
    if summary is None or summary.empty or "timestamp" not in summary.columns:
        return []
    cols = _mean_columns(summary)
    sonics = cols.get("T_SONIC") or cols.get("TS") or []
    h2o_col, pa_col = _humidity_and_pressure(cols)
    if not sonics or h2o_col is None:
        return []
    summary, times = _sorted_by_time(summary)

    notes: list[Note] = []
    for base in AIR_TEMPERATURE_BASES:
        for ta_col in cols.get(base, []):
            handle = column_role_id(ta_col)
            same = [s for s in sonics if column_role_id(s) == handle]
            sonic_col = (same or sonics)[0]
            t_air = sonic_air_temperature(summary, sonic_col, h2o_col, pa_col)
            ta = pd.to_numeric(summary[f"mean_{ta_col}"], errors="coerce").to_numpy(float)

            def message(median, compared, beyond, ta_col=ta_col, sonic_col=sonic_col):
                return (f"{ta_col} differs from the air temperature the sonic "
                        f"{sonic_col} gives, corrected for humidity, by "
                        f"{median:+.1f} K (median over {compared} "
                        f"slots; {beyond} beyond {tolerance_k:g} K). "
                        "Unless a biomet TA is used, thermodynamics takes it as "
                        f"the air temperature{_where_taken(sonic_fallback)}: "
                        "check the probe.")
            note = _difference_note(ta - t_air, times, tolerance_k,
                                    subject=f"vid.{ta_col}", message=message)
            if note is not None:
                notes.append(note)
    return notes


def biomet_ta_selection(cfg) -> tuple[bool, str | None]:
    """Whether thermodynamics takes a biomet TA at all (``biomet.use_for_td.TA``,
    else ``biomet.use_for_td``, default yes: ``thermodynamics.
    _use_biomet_for_td``) and the variable ``biomet.thermodynamics.TA``
    names, if any, from the project's configuration."""
    from fluxit.steps.flux.thermodynamics import _use_biomet_for_td

    cfg = cfg or {}
    configured = cfg.get("biomet.thermodynamics.TA")
    return _use_biomet_for_td(cfg, "TA"), (str(configured) if configured else None)


def _biomet_ta_per_slot(summary: pd.DataFrame, configured: str | None
                        ) -> tuple[np.ndarray, np.ndarray]:
    """The biomet TA thermodynamics takes in each slot (K, NaN where it
    takes none) and the variable it comes from ('' where none), resolved
    as ``thermodynamics._resolve_biomet_var`` resolves it: the configured
    variable when the biomet has it, else ``TA`` when the biomet has it,
    else the first ``TA_*`` in name order that is finite in the slot. A
    variable the biomet has but that is NaN in the slot gives none: the
    slot falls back to the EC system."""
    n = len(summary)
    names = {c[3:] for c in summary.columns
             if isinstance(c, str) and c.startswith("bm_")}

    def values(var):
        return pd.to_numeric(summary[f"bm_{var}"], errors="coerce").to_numpy(float)

    if configured and configured in names:
        candidates = [configured]
    elif "TA" in names:
        candidates = ["TA"]
    else:
        candidates = sorted(v for v in names if v.startswith("TA_"))
    ta = np.full(n, np.nan)
    source = np.full(n, "", dtype=object)
    if len(candidates) == 1:
        ta = values(candidates[0])
        source[np.isfinite(ta)] = candidates[0]
        return ta, source
    for var in candidates:
        v = values(var)
        take = ~np.isfinite(ta) & np.isfinite(v)
        ta[take] = v[take]
        source[take] = var
    return ta, source


def biomet_air_temperature_notes(summary: pd.DataFrame,
                                 tolerance_k: float = DEFAULT_TOLERANCE_K,
                                 *, use_for_td: bool = True,
                                 configured: str | None = None,
                                 sonic_fallback: bool = True) -> list[Note]:
    """One ``air-temperature-implausible`` note per biomet variable that
    thermodynamics takes as the air temperature in some slots and that
    there differs from the humidity-corrected sonic temperature by a median
    absolute difference beyond ``tolerance_k`` (K); the subject is
    ``biomet.vid.<variable>``, the values those of
    :func:`air_temperature_notes`, over the slots the variable is taken in.

    ``use_for_td`` and ``configured`` are :func:`biomet_ta_selection`'s:
    no note when thermodynamics takes no biomet TA. The biomet means are
    the summary's ``bm_<variable>`` columns, kelvin as thermodynamics reads
    them; the sonic is the summary's first, the humidity and the pressure
    as for the EC system's air temperature. ``sonic_fallback`` as for
    :func:`air_temperature_notes`."""
    if (not use_for_td or summary is None or summary.empty
            or "timestamp" not in summary.columns):
        return []
    cols = _mean_columns(summary)
    sonics = cols.get("T_SONIC") or cols.get("TS") or []
    h2o_col, pa_col = _humidity_and_pressure(cols)
    if not sonics or h2o_col is None:
        return []
    summary, times = _sorted_by_time(summary)
    ta, source = _biomet_ta_per_slot(summary, configured)
    if not np.isfinite(ta).any():
        return []
    sonic_col = sonics[0]
    diff = ta - sonic_air_temperature(summary, sonic_col, h2o_col, pa_col)

    notes: list[Note] = []
    for var in sorted({s for s in source if s}):
        def message(median, compared, beyond, var=var):
            return (f"The biomet {var} differs from the air temperature the "
                    f"sonic {sonic_col} gives, corrected for humidity, by "
                    f"{median:+.1f} K (median over {compared} slots; {beyond} "
                    f"beyond {tolerance_k:g} K). Thermodynamics takes it as the "
                    f"air temperature (biomet.use_for_td){_where_taken(sonic_fallback)}: "
                    "check the probe and the unit its column is declared in.")
        note = _difference_note(np.where(source == var, diff, np.nan), times,
                                tolerance_k, subject=f"biomet.vid.{var}",
                                message=message)
        if note is not None:
            notes.append(note)
    return notes


# ──────────────────────────────────────────────────────────────────────
# The air temperature judged per local day (task 086, bench-034)
# ──────────────────────────────────────────────────────────────────────
#
# 075 judged each slot alone: 5 K from the corrected sonic and the slot took
# the sonic. Right for San Joaquin's dead probe, wrong where the sonic or its
# humidity failed (csi-week's fog day, EA4's q of 62 g/kg), and under an
# offset sonic it would replace a good TA all day. A day says more than a
# slot: a probe that follows the sonic through the day -- correlates with it,
# with a slope and a daily range like its own -- is working whatever the gap,
# and a dead one does not follow (bench-034: slopes 0.03 and 0.30, a third of
# the sonic's range, while one of them still correlates at r 0.97).

#: The cfg key processing passes one slot's verdicts under (``run.
#: _slot_cfg_for``), as ``{"ta": {<candidate>: <verdict>}}``; a candidate is
#: ``ec:<column>`` (``ec:TA@A``) or ``biomet:<variable>`` (``biomet:TA``).
SLOT_AIR_CHECKS = "_slot_air_checks"

#: A day's verdict on one air temperature. ``short``: fewer compared slots
#: than the day test needs, each slot judged alone (075). ``follows``: TA in
#: every slot. ``close``: does not follow, median gap within the tolerance --
#: TA. ``unconfirmed``: does not follow, median gap beyond the tolerance but
#: within ``far``, and no other air temperature of the site follows that day
#: -- TA. ``confirmed``: the same, but another air temperature follows -- the
#: sonic. ``far``: does not follow, median gap beyond ``far`` -- the sonic.
DAY_SHORT = "short"
DAY_FOLLOWS = "follows"
DAY_CLOSE = "close"
DAY_UNCONFIRMED = "unconfirmed"
DAY_CONFIRMED = "confirmed"
DAY_FAR = "far"
#: The verdicts that take the corrected sonic in every slot of the day.
DAY_TO_SONIC = frozenset({DAY_FAR, DAY_CONFIRMED})


@dataclass(frozen=True)
class DayRule:
    """The day test's thresholds (``[flux_computation]
    air_temperature_day_*``; bench-034 found working probes at r 0.86-1.00,
    slope 0.86-1.11 and range ratio 0.95-1.15 over 30 full days)."""
    tolerance_k: float = DEFAULT_TOLERANCE_K
    far_k: float = 10.0
    r_min: float = 0.8
    slope_min: float = 0.7
    slope_max: float = 1.3
    range_min: float = 0.5
    range_max: float = 2.0
    min_hours: float = 12.0
    enabled: bool = True

    def min_slots(self, slot_seconds: float) -> int:
        """Compared slots a day needs: ``min_hours`` of them (24 half
        hours by default)."""
        return max(1, math.ceil(self.min_hours * 3600.0 / float(slot_seconds) - 1e-9))


def _positive(cfg, key: str, default: float) -> float:
    try:
        raw = cfg.get(key) if cfg else None
        value = float(raw) if raw not in (None, "") else default
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) and value > 0 else default


def day_rule_from(cfg) -> DayRule:
    """The project's :class:`DayRule`: the tolerance is
    :func:`tolerance_from`'s, the switch :func:`sonic_fallback_from`'s, the
    rest ``flux_computation.air_temperature_day_*``, each its default where
    absent or not a positive number."""
    d = DayRule()
    p = "flux_computation.air_temperature_day_"
    return DayRule(
        tolerance_k=tolerance_from(cfg),
        far_k=_positive(cfg, p + "far", d.far_k),
        r_min=_positive(cfg, p + "r_min", d.r_min),
        slope_min=_positive(cfg, p + "slope_min", d.slope_min),
        slope_max=_positive(cfg, p + "slope_max", d.slope_max),
        range_min=_positive(cfg, p + "range_ratio_min", d.range_min),
        range_max=_positive(cfg, p + "range_ratio_max", d.range_max),
        min_hours=_positive(cfg, p + "min_hours", d.min_hours),
        enabled=sonic_fallback_from(cfg))


def _fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Pearson r and the OLS slope of ``y`` on ``x`` (finite pairs, at least
    three, neither constant); NaN otherwise."""
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return math.nan, math.nan
    x, y = x[m], y[m]
    dx, dy = x - x.mean(), y - y.mean()
    sxx, syy = float(dx @ dx), float(dy @ dy)
    if sxx <= 0 or syy <= 0:
        return math.nan, math.nan
    sxy = float(dx @ dy)
    return sxy / math.sqrt(sxx * syy), sxy / sxx


def _epoch_seconds(times) -> np.ndarray:
    t = pd.to_datetime(pd.Series(times))
    if t.dt.tz is not None:
        t = t.dt.tz_convert("UTC").dt.tz_localize(None)
    return ((t - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).to_numpy(np.int64)


def _ta_candidates(summary: pd.DataFrame, cols: dict[str, list[str]],
                   sonics: list[str]) -> list[tuple[str, np.ndarray, str]]:
    """Every air temperature of the site the summary holds, as
    ``(candidate, values K, sonic column)``: the EC system's (each against
    its own instrument's sonic where it has one) and the biomet ``TA`` and
    ``TA_*`` (against the first sonic), as the notes pair them."""
    out = []
    for base in AIR_TEMPERATURE_BASES:
        for ta_col in cols.get(base, []):
            same = [s for s in sonics if column_role_id(s) == column_role_id(ta_col)]
            out.append((f"ec:{ta_col}",
                        pd.to_numeric(summary[f"mean_{ta_col}"], errors="coerce")
                        .to_numpy(float), (same or sonics)[0]))
    for c in sorted(c for c in summary.columns if isinstance(c, str)
                    and (c == "bm_TA" or c.startswith("bm_TA_"))):
        out.append((f"biomet:{c[3:]}",
                    pd.to_numeric(summary[c], errors="coerce").to_numpy(float),
                    sonics[0]))
    return out


def ta_day_table(summary: pd.DataFrame, rule: DayRule, *, utc_offset_s: int = 0,
                 slot_seconds: float = 1800.0) -> pd.DataFrame:
    """The day test, one row per air temperature of the site and local
    day (``utc_offset_s`` east of UTC; a slot belongs to the day it starts
    in): ``candidate``, ``day``, ``slots`` (the day's slots in the summary),
    ``compared`` (TA, sonic and humidity all present), ``median_k`` (TA
    minus the humidity-corrected sonic), ``r``, ``slope`` and
    ``range_ratio`` (TA on the sonic temperature as measured, T_s, which no
    humidity glitch moves: bench-034, 3946), ``follows`` and ``verdict``
    (``DAY_*``). Empty where the summary has no sonic, no humidity or no air
    temperature."""
    columns = ["candidate", "day", "slots", "compared", "median_k", "r", "slope",
               "range_ratio", "follows", "verdict"]
    if summary is None or summary.empty or "timestamp" not in summary.columns:
        return pd.DataFrame(columns=columns)
    cols = _mean_columns(summary)
    sonics = cols.get("T_SONIC") or cols.get("TS") or []
    h2o_col, pa_col = _humidity_and_pressure(cols)
    if not sonics or h2o_col is None:
        return pd.DataFrame(columns=columns)
    epoch = _epoch_seconds(summary["timestamp"])
    day = pd.to_datetime((epoch + int(utc_offset_s)) * 1_000_000_000).strftime("%Y-%m-%d")
    day = np.asarray(day)
    need = rule.min_slots(slot_seconds)
    rows = []
    corrected: dict[str, np.ndarray] = {}
    for cand, ta, sonic_col in _ta_candidates(summary, cols, sonics):
        if sonic_col not in corrected:
            corrected[sonic_col] = sonic_air_temperature(summary, sonic_col, h2o_col, pa_col)
        ts = pd.to_numeric(summary[f"mean_{sonic_col}"], errors="coerce").to_numpy(float)
        diff = ta - corrected[sonic_col]
        for d in sorted(set(day)):
            in_day = day == d
            c = in_day & np.isfinite(diff) & np.isfinite(ts)
            n = int(c.sum())
            row = {"candidate": cand, "day": d, "slots": int(in_day.sum()),
                   "compared": n, "median_k": math.nan, "r": math.nan,
                   "slope": math.nan, "range_ratio": math.nan, "follows": False,
                   "verdict": DAY_SHORT}
            if n:
                row["median_k"] = float(np.median(diff[c]))
            if n >= need:
                r, slope = _fit(ts[c], ta[c])
                span = float(np.ptp(ts[c]))
                ratio = float(np.ptp(ta[c])) / span if span > 0 else math.nan
                follows = bool(math.isfinite(r) and r >= rule.r_min
                               and rule.slope_min <= slope <= rule.slope_max
                               and rule.range_min <= ratio <= rule.range_max)
                gap = abs(row["median_k"])
                verdict = (DAY_FOLLOWS if follows else DAY_FAR if gap > rule.far_k
                           else DAY_UNCONFIRMED if gap > rule.tolerance_k else DAY_CLOSE)
                row.update(r=r, slope=slope, range_ratio=ratio, follows=follows,
                           verdict=verdict)
            rows.append(row)
    table = pd.DataFrame(rows, columns=columns)
    # Between the tolerance and ``far`` a day is the sonic's only where
    # another air temperature of the site follows the sonic that day: then
    # it is this TA that failed, not the sonic or its humidity.
    following = set(zip(table.loc[table["verdict"] == DAY_FOLLOWS, "day"],
                        table.loc[table["verdict"] == DAY_FOLLOWS, "candidate"]))
    for i in table.index[table["verdict"] == DAY_UNCONFIRMED]:
        d, cand = table.at[i, "day"], table.at[i, "candidate"]
        if any(fd == d and fc != cand for fd, fc in following):
            table.at[i, "verdict"] = DAY_CONFIRMED
    return table


def ta_day_verdicts(summary: pd.DataFrame, rule: DayRule, *, utc_offset_s: int = 0,
                    slot_seconds: float = 1800.0,
                    table: pd.DataFrame | None = None) -> dict[int, dict[str, str]]:
    """Each slot's day verdicts, by the slot's start (UTC epoch seconds):
    ``{candidate: verdict}`` for every air temperature of the site
    (:func:`ta_day_table`, or the ``table`` it already gave for these
    arguments), every slot of a day carrying its day's verdict. Empty when
    the rule is off (``air_temperature_sonic_fallback``)."""
    if not rule.enabled:
        return {}
    if table is None:
        table = ta_day_table(summary, rule, utc_offset_s=utc_offset_s,
                             slot_seconds=slot_seconds)
    if table.empty:
        return {}
    epoch = _epoch_seconds(summary["timestamp"])
    day = np.asarray(pd.to_datetime((epoch + int(utc_offset_s)) * 1_000_000_000)
                     .strftime("%Y-%m-%d"))
    by_day: dict[str, dict[str, str]] = {}
    for cand, d, verdict in zip(table["candidate"], table["day"], table["verdict"]):
        by_day.setdefault(d, {})[cand] = verdict
    return {int(e): dict(by_day.get(d, {})) for e, d in zip(epoch, day)}


# ──────────────────────────────────────────────────────────────────────
# The biomet RH judged per local day against the analyser (task 090)
# ──────────────────────────────────────────────────────────────────────
# A biomet RH in use redefines every mean humidity of a slot (thermodynamics,
# as EddyPro) and is the RH the slot is classed by. fluxit-086's survey of
# 384 working days paired it with the analyser's humidity: only two failures
# separate from the real spread. A sensor whose RH does not move while the
# analyser's crosses a humid day's range (flat), and an RH whose vapour
# pressure is a different order from the analyser's (far: an RH given as a
# fraction, e_b / e_a about 0.01). A sensor stuck at saturation is not
# judged: it looks like a real humid day, and csi-week's fog day has that
# signature with the analyser at fault. Nor is a day on which the analyser
# itself is not physical (RH above 105 % in more than a tenth of its slots).

#: The day verdicts on a biomet RH. ``ok``, ``short`` (fewer compared slots
#: than the test needs) and ``unphysical`` (the analyser is not physical
#: that day, so it judges nothing) keep the RH; ``flat`` and ``far`` take the
#: humidity a missing biomet RH takes, in every slot of the day.
RH_DAY_OK = "ok"
RH_DAY_SHORT = "short"
RH_DAY_UNPHYSICAL = "unphysical"
RH_DAY_FLAT = "flat"
RH_DAY_FAR = "far"
RH_DAY_FAILED = frozenset({RH_DAY_FLAT, RH_DAY_FAR})


@dataclass(frozen=True)
class RhDayRule:
    """The RH day test's thresholds (``[biomet] rh_day_*``; fluxit-086's
    survey: working days have e_b / e_a 0.89-1.16 and a biomet RH that moves
    with the analyser's)."""
    flat_range: float = 1.0
    analyser_range: float = 15.0
    analyser_median_max: float = 90.0
    ratio_min: float = 0.5
    ratio_max: float = 2.0
    physical_rh: float = 105.0
    physical_share: float = 0.9
    min_hours: float = 12.0
    enabled: bool = True

    def min_slots(self, slot_seconds: float) -> int:
        """Compared slots a day needs: ``min_hours`` of them."""
        return max(1, math.ceil(self.min_hours * 3600.0 / float(slot_seconds) - 1e-9))


def rh_day_rule_from(cfg) -> RhDayRule:
    """The project's :class:`RhDayRule`: ``biomet.rh_day_check`` (on by
    default) and ``biomet.rh_day_*``, each its default where absent or not a
    positive number."""
    d = RhDayRule()
    p = "biomet.rh_day_"
    raw = cfg.get("biomet.rh_day_check") if cfg else None
    return RhDayRule(
        flat_range=_positive(cfg, p + "flat_range", d.flat_range),
        analyser_range=_positive(cfg, p + "analyser_range", d.analyser_range),
        analyser_median_max=_positive(cfg, p + "analyser_median_max",
                                      d.analyser_median_max),
        ratio_min=_positive(cfg, p + "ratio_min", d.ratio_min),
        ratio_max=_positive(cfg, p + "ratio_max", d.ratio_max),
        physical_rh=_positive(cfg, p + "physical_rh", d.physical_rh),
        physical_share=_positive(cfg, p + "physical_share", d.physical_share),
        min_hours=_positive(cfg, p + "min_hours", d.min_hours),
        enabled=flag_on(raw, default=True))


def rh_day_rule_signature(cfg) -> str:
    """The rule as a fingerprint part: ``""`` under the defaults, so a store
    reduced under them keeps its fingerprints."""
    rule, default = rh_day_rule_from(cfg), RhDayRule()
    if rule == default:
        return ""
    return "|rh_day=" + ";".join(f"{k}={getattr(rule, k)}"
                                 for k in sorted(rule.__dataclass_fields__))


def _saturation_pressure(t_k: np.ndarray) -> np.ndarray:
    """es (Pa) at ``t_k`` (K), thermodynamics' formulation (EddyPro's) as
    ``thermodynamics.saturation_vapour_pressure`` evaluates it, base
    ``2.718281828`` (task 105), elementwise."""
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return np.power(2.718281828, 77.345 + 0.0057 * t_k - 7235.0 / t_k) / t_k ** 8.2


def _analyser_pressure(summary: pd.DataFrame, elevation, cfg=None) -> np.ndarray:
    """Each slot's pressure (Pa): thermodynamics' own,
    ``thermodynamics.slot_pressure`` under ``cfg`` (task 101), from what the
    summary holds -- the biomet PA thermodynamics takes from the ``bm_``
    echo (``biomet.use_for_td``, ``[biomet.thermodynamics] PA``, then
    ``PA``, then the first finite ``PA_*``), else the EC pressures in its
    order (the ``mean_`` PA, PRESSURE and AIR_PRESSURE columns, the first
    sonic's instrument's own first), each where plausible, else the pressure
    at ``elevation`` (m, per slot or one) by the project's formula, else
    101325 Pa."""
    from fluxit.steps.flux.thermodynamics import (
        EC_PRESSURE_KEYS,
        ec_pressures,
        slot_pressure,
    )
    n = len(summary)
    elev = (np.asarray(elevation, dtype=object) if np.ndim(elevation)
            else np.full(n, elevation, dtype=object))
    cols = _mean_columns(summary)
    sonics = cols.get("T_SONIC") or cols.get("TS") or []
    sonic_id = column_role_id(sonics[0]) if sonics else None
    ec = {c: pd.to_numeric(summary[f"mean_{c}"], errors="coerce").to_numpy(float)
          for b in EC_PRESSURE_KEYS for c in cols.get(b, [])}
    bm_cols = [c for c in summary.columns if isinstance(c, str) and c.startswith("bm_")]
    bm = {c[3:]: pd.to_numeric(summary[c], errors="coerce").to_numpy(float) for c in bm_cols}
    out = np.empty(n)
    for i in range(n):
        st = {c: float(v[i]) for c, v in ec.items()}
        out[i] = slot_pressure(cfg, elevation=elev[i],
                               bm={k: float(v[i]) for k, v in bm.items()},
                               ec_pa=ec_pressures(st, sonic_id))[0]
    return out


def analyser_humidity(summary: pd.DataFrame, elevation=None, cfg=None,
                      ta_checks: dict | None = None
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Each slot's humidity by the EC analyser: ``(e_a Pa, RH_a %, T K)``,
    with ``T`` the air temperature both humidities are taken at and ``e_a``
    the analyser's vapour pressure, each as thermodynamics would take them
    without the biomet RH (task 105): the pressure is
    :func:`_analyser_pressure`'s, ``T`` is ``thermodynamics.
    slot_air_temperature`` under ``cfg`` -- the biomet TA thermodynamics
    takes from the ``bm_`` echo, else the EC system's (the ``mean_`` TA,
    T_AIR and AIR_TEMPERATURE columns, the first sonic's instrument's own
    first), each judged against the sonic by its day's verdict in
    ``ta_checks`` (``{slot start: {candidate: verdict}}``, as
    :func:`ta_day_verdicts` gives them) or alone, else the sonic -- and
    ``e_a`` and the humidity-corrected sonic are ``thermodynamics.
    ec_humidity``'s. A sonic can read several kelvin warm (BE-Bra: 5-13 K),
    which moves es and the ratio far beyond the survey's spread (fluxit-090).
    ``RH_a`` is ``e_a / es(T)``, not clipped, so an analyser reading above
    saturation shows. None where the summary has no sonic or no H2O mean;
    NaN where a slot's are missing."""
    from fluxit.steps.flux.thermodynamics import (
        _mag,
        ec_humidity,
        slot_air_temperature,
    )
    cols = _mean_columns(summary)
    sonics = cols.get("T_SONIC") or cols.get("TS") or []
    h2o_col, _pa_col = _humidity_and_pressure(cols)
    if not sonics or h2o_col is None:
        return None
    n = len(summary)
    form = _H2O_FORMS[column_base(h2o_col)]
    sonic_id = column_role_id(sonics[0])
    p = _analyser_pressure(summary, elevation, cfg)
    ts = pd.to_numeric(summary[f"mean_{sonics[0]}"], errors="coerce").to_numpy(float)
    h2o = pd.to_numeric(summary[f"mean_{h2o_col}"], errors="coerce").to_numpy(float)
    ec_ta = {c: pd.to_numeric(summary[f"mean_{c}"], errors="coerce").to_numpy(float)
             for b in AIR_TEMPERATURE_BASES for c in cols.get(b, [])}
    bm = {c[3:]: pd.to_numeric(summary[c], errors="coerce").to_numpy(float)
          for c in summary.columns if isinstance(c, str) and c.startswith("bm_")}
    epochs = (_epoch_seconds(summary["timestamp"])
              if ta_checks and "timestamp" in summary.columns else None)
    day_cfgs: dict = {}
    e_a, t = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        if not (np.isfinite(ts[i]) and ts[i] > 0 and np.isfinite(h2o[i]) and h2o[i] > 0):
            continue
        row_cfg = cfg
        day = ta_checks.get(int(epochs[i])) if epochs is not None else None
        if day:
            key = tuple(sorted(day.items()))
            if key not in day_cfgs:
                day_cfgs[key] = _with_ta_checks(cfg, day)
            row_cfg = day_cfgs[key]
        st = {c: float(v[i]) for c, v in ec_ta.items()}
        st["T_SONIC"] = float(ts[i])
        ta, _source, from_sonic = slot_air_temperature(
            row_cfg, bm={k: float(v[i]) for k, v in bm.items()}, st=st,
            sonic_id=sonic_id, h2o=float(h2o[i]), h2o_form=form, pa=float(p[i]))
        hum = ec_humidity(float(h2o[i]), form, pa=float(p[i]), t_sonic_k=float(ts[i]),
                          ta_k=None if from_sonic else _mag(ta, "K"))
        if hum is not None:
            e_a[i], t[i] = hum
    with np.errstate(invalid="ignore", divide="ignore"):
        return e_a, 100.0 * e_a / _saturation_pressure(t), t


def _with_ta_checks(cfg, day: dict):
    """``cfg`` with the slot's air-temperature day verdicts ``day`` in its
    :data:`SLOT_AIR_CHECKS`, as processing passes them to thermodynamics: a
    copy (``Cfg.copy_with``, or a new dict), the other checks kept."""
    checks = cfg.get(SLOT_AIR_CHECKS) if cfg else None
    merged = {**(checks if isinstance(checks, dict) else {}), "ta": dict(day)}
    if hasattr(cfg, "copy_with"):
        return cfg.copy_with(**{SLOT_AIR_CHECKS: merged})
    return {**(cfg or {}), SLOT_AIR_CHECKS: merged}


def _local_days(summary: pd.DataFrame, utc_offset_s: int) -> np.ndarray:
    epoch = _epoch_seconds(summary["timestamp"])
    return np.asarray(pd.to_datetime((epoch + int(utc_offset_s)) * 1_000_000_000)
                      .strftime("%Y-%m-%d"))


def rh_day_table(summary: pd.DataFrame, rule: RhDayRule, *, utc_offset_s: int = 0,
                 slot_seconds: float = 1800.0, elevation=None,
                 cfg=None, ta_checks: dict | None = None) -> pd.DataFrame:
    """The RH day test, one row per biomet RH of the site (``bm_RH``,
    ``bm_RH_*``: every one thermodynamics may take) and local day
    (``utc_offset_s`` east of UTC; a slot belongs to the day it starts in,
    as :func:`ta_day_table`): ``candidate`` (``biomet:<variable>``),
    ``day``, ``slots``, ``compared`` (both humidities present),
    ``physical_share`` (the analyser's slots at or below ``physical_rh``),
    ``range_b`` and ``range_a`` (the day's RH ranges, points),
    ``median_a`` (the analyser's median RH), ``ratio`` (the median
    ``e_b / e_a``, ``e_b = RH_b es(T)``) and ``verdict`` (``RH_DAY_*``).
    ``far`` is said before ``flat`` where both hold (an RH given as a
    fraction is both). Empty where the summary has no biomet RH or no
    analyser humidity. ``elevation`` (m, per slot or one) and ``cfg``
    resolve the pressure and the air temperature, and ``ta_checks`` (the
    air temperatures' day verdicts by slot start, :func:`ta_day_verdicts`)
    the air temperature's day, as thermodynamics does
    (:func:`analyser_humidity`)."""
    columns = ["candidate", "day", "slots", "compared", "physical_share",
               "range_b", "range_a", "median_a", "ratio", "verdict"]
    empty = pd.DataFrame(columns=columns)
    if summary is None or summary.empty or "timestamp" not in summary.columns:
        return empty
    cands = sorted(c for c in summary.columns if isinstance(c, str)
                   and (c == "bm_RH" or c.startswith("bm_RH_")))
    if not cands:
        return empty
    hum = analyser_humidity(summary, elevation, cfg, ta_checks)
    if hum is None:
        return empty
    e_a, rh_a, t = hum
    es = _saturation_pressure(t)
    day = _local_days(summary, utc_offset_s)
    need = rule.min_slots(slot_seconds)
    rows = []
    for col in cands:
        rh_b = pd.to_numeric(summary[col], errors="coerce").to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = rh_b / 100.0 * es / e_a
        for d in sorted(set(day)):
            in_day = day == d
            a = in_day & np.isfinite(rh_a)
            c = a & np.isfinite(rh_b) & np.isfinite(ratio)
            n = int(c.sum())
            row = {"candidate": f"biomet:{col[3:]}", "day": d,
                   "slots": int(in_day.sum()), "compared": n,
                   "physical_share": (float(np.mean(rh_a[a] <= rule.physical_rh))
                                      if a.any() else math.nan),
                   "range_b": math.nan, "range_a": math.nan, "median_a": math.nan,
                   "ratio": math.nan, "verdict": RH_DAY_SHORT}
            if n:
                row.update(range_b=float(np.ptp(rh_b[c])),
                           range_a=float(np.ptp(rh_a[c])),
                           median_a=float(np.median(rh_a[c])),
                           ratio=float(np.median(ratio[c])))
            if n >= need:
                if not row["physical_share"] >= rule.physical_share:
                    verdict = RH_DAY_UNPHYSICAL
                elif not rule.ratio_min <= row["ratio"] <= rule.ratio_max:
                    verdict = RH_DAY_FAR
                elif (row["range_b"] < rule.flat_range
                      and row["range_a"] > rule.analyser_range
                      and row["median_a"] < rule.analyser_median_max):
                    verdict = RH_DAY_FLAT
                else:
                    verdict = RH_DAY_OK
                row["verdict"] = verdict
            rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def rh_day_failures(summary: pd.DataFrame, table: pd.DataFrame, *,
                    utc_offset_s: int = 0) -> dict[int, dict[str, str]]:
    """Each slot's failed RH verdicts, by the slot's start (UTC epoch
    seconds): ``{candidate: verdict}`` for every biomet RH that fails its
    day (``flat`` or ``far``), every slot of that day carrying it; a slot
    with no failure is absent, so it carries nothing new."""
    if table is None or table.empty:
        return {}
    failed: dict[str, dict[str, str]] = {}
    for cand, d, verdict in zip(table["candidate"], table["day"], table["verdict"]):
        if verdict in RH_DAY_FAILED:
            failed.setdefault(d, {})[cand] = verdict
    if not failed:
        return {}
    epoch = _epoch_seconds(summary["timestamp"])
    day = _local_days(summary, utc_offset_s)
    return {int(e): dict(failed[d]) for e, d in zip(epoch, day) if d in failed}


# ──────────────────────────────────────────────────────────────────────
# The reduction's slot screen on a biomet RH (fluxit-120)
# ──────────────────────────────────────────────────────────────────────
# The bounds (0 < RH < 150) judge a slot alone and the day test a whole day;
# neither catches one bad half-hour inside a good day, or a few hours of a
# logger repeating its last value. The reduction (not process) screens the
# biomet RH it takes for both, by a fixed rule, before it classes a slot by
# it. TA and PA need no such screen: each slot of them is judged against a
# reference of its own (the humidity-corrected sonic, the elevation's
# pressure).

#: An isolated spike: a slot more than this many RH points from both
#: time-adjacent slots, on the same side, ...
RH_SPIKE_POINTS = 20.0
#: ... while those two agree within this many points.
RH_SPIKE_NEIGHBOURS = 10.0
#: A stuck sensor: at least this many time-adjacent slots of one identical
#: value (three hours of half-hours) ...
RH_STUCK_SLOTS = 6
#: ... below this RH; a sensor at saturation repeats itself honestly (fog).
RH_STUCK_BELOW = 99.0

#: Why the screen rejected a slot's biomet RH.
RH_SCREEN_SPIKE = "spike"
RH_SCREEN_STUCK = "stuck"


def biomet_rh_screen(epochs, values, slot_seconds: int) -> np.ndarray:
    """The reduction's slot screen on a biomet RH series: per slot ``""``
    (kept), :data:`RH_SCREEN_SPIKE` or :data:`RH_SCREEN_STUCK`.

    ``epochs`` are the slots' starts (UTC epoch seconds), ``values`` their
    RH [%] (NaN where there is none), in any order; neighbours are the slots
    exactly ``slot_seconds`` before and after. A spike is a slot more than
    :data:`RH_SPIKE_POINTS` from both neighbours on the same side while they
    agree within :data:`RH_SPIKE_NEIGHBOURS`; stuck is a run of at least
    :data:`RH_STUCK_SLOTS` adjacent slots of one identical value below
    :data:`RH_STUCK_BELOW`, every slot of the run."""
    t = np.asarray(epochs, dtype=np.int64)
    v = np.asarray(values, dtype=float)
    out = np.full(t.size, "", dtype=object)
    if t.size == 0:
        return out
    order = np.argsort(t, kind="stable")
    ts, vs = t[order], v[order]
    step = int(slot_seconds)
    flags = np.full(ts.size, "", dtype=object)
    for i in range(1, ts.size - 1):
        if ts[i] - ts[i - 1] != step or ts[i + 1] - ts[i] != step:
            continue
        a, b, c = vs[i - 1], vs[i], vs[i + 1]
        if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
            continue
        d1, d2 = b - a, b - c
        if (d1 * d2 > 0 and min(abs(d1), abs(d2)) > RH_SPIKE_POINTS
                and abs(c - a) < RH_SPIKE_NEIGHBOURS):
            flags[i] = RH_SCREEN_SPIKE
    start = 0
    for i in range(1, ts.size + 1):
        same = (i < ts.size and ts[i] - ts[i - 1] == step and math.isfinite(vs[i])
                and vs[i] == vs[i - 1])
        if same:
            continue
        if (i - start >= RH_STUCK_SLOTS and math.isfinite(vs[start])
                and vs[start] < RH_STUCK_BELOW):
            flags[start:i] = RH_SCREEN_STUCK
        start = i
    out[order] = flags
    return out


def rh_day_failed(cfg, name: str | None) -> str | None:
    """The slot's failed day verdict on the biomet RH ``name`` from what
    processing passed it (:data:`SLOT_AIR_CHECKS`, ``"rh"``), None where it
    did not fail its day or no verdict was passed."""
    if not name:
        return None
    checks = cfg.get(SLOT_AIR_CHECKS) if cfg else None
    if not isinstance(checks, dict):
        return None
    return (checks.get("rh") or {}).get(f"biomet:{name}")


#: How many days a ``biomet-rh-implausible`` note names in its message.
_NOTE_DAYS = 5

_RH_REASONS = {
    RH_DAY_FLAT: "is flat (its range under {flat:g} points while the analyser's "
                 "RH ranges over {arange:g} points, at a median under {amed:g} %)",
    RH_DAY_FAR: "gives a vapour pressure far from the analyser's (the day's median "
                "e_biomet / e_analyser outside {rmin:g}-{rmax:g}; an RH given as a "
                "fraction does this)",
}


def biomet_rh_notes(table: pd.DataFrame, rule: RhDayRule) -> list[Note]:
    """One ``biomet-rh-implausible`` note per biomet RH and reason, naming
    the days that fail (:func:`rh_day_table`) and the evidence of each."""
    if table is None or table.empty or not rule.enabled:
        return []
    notes = []
    failed = table[table["verdict"].isin(RH_DAY_FAILED)]
    for (cand, verdict), rows in failed.groupby(["candidate", "verdict"], sort=True):
        days = [str(d) for d in rows["day"]]
        named = ", ".join(days[:_NOTE_DAYS])
        if len(days) > _NOTE_DAYS:
            named += f" and {len(days) - _NOTE_DAYS} more"
        reason = _RH_REASONS[verdict].format(
            flat=rule.flat_range, arange=rule.analyser_range,
            amed=rule.analyser_median_max, rmin=rule.ratio_min, rmax=rule.ratio_max)
        var = cand.split(":", 1)[1]
        notes.append(_note(
            "warning", code="biomet-rh-implausible", subject=f"biomet.vid.{var}",
            message=(f"Biomet RH {var} {reason} on {named}: on those days "
                     "thermodynamics and the classing RH take the humidity a "
                     "missing biomet RH takes (the analyser's); the biomet "
                     "columns keep the measured values."),
            reason=verdict, days=days,
            evidence=[{k: (None if isinstance(v, float) and not math.isfinite(v)
                           else round(float(v), 4) if isinstance(v, float) else v)
                       for k, v in r.items() if k in ("day", "compared", "range_b",
                                                      "range_a", "median_a", "ratio")}
                      for r in rows.to_dict("records")]))
    return notes


# ──────────────────────────────────────────────────────────────────────
# The pressure judged per slot (task 086)
# ──────────────────────────────────────────────────────────────────────

#: A measured pressure further than this fraction from the pressure at the
#: site's elevation is implausible (``flux_computation.pressure_tolerance``):
#: weather moves the station pressure by a few percent, a dead barometer or a
#: kPa column read as hPa by far more.
DEFAULT_PRESSURE_TOLERANCE = 0.10

#: Without a plausible elevation, the drift step's bounds on an ambient
#: pressure, Pa (``correct_concentration_drift._STATE_BOUNDS``).
PRESSURE_BOUNDS_PA = (30_000.0, 115_000.0)


def elevation_pressure(elevation, cfg=None) -> float | None:
    """The pressure (Pa) thermodynamics falls back to at a site elevation
    (m): ``flux_computation.barometric_pressure_formula``, ``isa`` (the
    ICAO Standard Atmosphere, ``101325 (1 - 0.0065 h / 288.15)^5.2561``) or
    ``campbell_norman`` (``101300 exp(-h / 8200)``); None where the
    elevation is missing or implausible (``constants.plausible_elevation``)."""
    from fluxit.constants import plausible_elevation

    elev = plausible_elevation(elevation)
    if elev is None:
        return None
    method = str((cfg.get("flux_computation.barometric_pressure_formula") if cfg else None)
                 or DEFAULT_BAROMETRIC_FORMULA).lower()
    if method == "campbell_norman":
        return 101300.0 * math.exp(-elev / 8200.0)
    return 101325.0 * (1.0 - 0.0065 * elev / 288.15) ** 5.2561


def pressure_tolerance_from(cfg) -> float:
    """``flux_computation.pressure_tolerance`` (a fraction, default 0.10)."""
    return _positive(cfg, "flux_computation.pressure_tolerance",
                     DEFAULT_PRESSURE_TOLERANCE)


def pressure_plausible(pa, elevation, cfg=None) -> bool:
    """Whether a measured pressure ``pa`` (Pa) is plausible at a site of
    ``elevation`` (m): finite and within :func:`pressure_tolerance_from` of
    :func:`elevation_pressure`; without a plausible elevation, within
    :data:`PRESSURE_BOUNDS_PA`. The one check thermodynamics, the drift step
    and the classing RH make; an implausible pressure is taken as a missing
    one."""
    try:
        value = float(getattr(pa, "magnitude", pa))
    except (TypeError, ValueError):
        return False
    if not math.isfinite(value):
        return False
    ref = elevation_pressure(elevation, cfg)
    if ref is None:
        lo, hi = PRESSURE_BOUNDS_PA
        return lo <= value <= hi
    return abs(value - ref) <= pressure_tolerance_from(cfg) * ref


def site_elevation(md) -> object:
    """``[Site] elevation`` from a slot's metadata, None where absent."""
    site = md.get("Site", {}) if isinstance(md, dict) else {}
    return site.get("elevation") if isinstance(site, dict) else None


def day_verdict(cfg, candidate: str) -> str | None:
    """The slot's day verdict on one air temperature (``ec:<column>`` or
    ``biomet:<variable>``) from what processing passed it
    (:data:`SLOT_AIR_CHECKS`); None where there is none -- no store, no
    reduction, a column the summary does not hold -- and the slot is then
    judged alone, as a ``short`` day is."""
    checks = cfg.get(SLOT_AIR_CHECKS) if cfg else None
    if not isinstance(checks, dict):
        return None
    return (checks.get("ta") or {}).get(candidate)


# ──────────────────────────────────────────────────────────────────────
# The pressure judged over the whole run (task 088)
# ──────────────────────────────────────────────────────────────────────
# Per half hour (above) a barometer more than ``pressure_tolerance`` from the
# pressure at the declared elevation is taken as missing, and the elevation
# is only range-checked. An elevation wrong by about 900 m or more would
# then replace a good barometer everywhere with a wrong pressure. Over the
# whole run the two are told apart: a good barometer at a wrong elevation is
# beyond the tolerance almost everywhere, by a steady offset, at a pressure
# the atmosphere has; a dead or mis-scaled one is not steady, or not
# plausible, or stuck.

#: The column bases thermodynamics reads as the EC system's pressure
#: (``thermodynamics.py``, ``_find_stat_item``). ``P`` is precipitation and
#: a cell pressure is not the air's.
PRESSURE_BASES = ("PA", "PRESSURE", "AIR_PRESSURE")

#: The share of a barometer's half hours beyond the tolerance from which
#: the run questions the elevation rather than the barometer
#: (``flux_computation.pressure_run_share``).
DEFAULT_PRESSURE_RUN_SHARE = 0.9

#: The largest spread of ``PA / p_elevation - 1`` (a fraction: its 5-95 %
#: range over :data:`_P5_P95_SIGMAS`, a standard deviation for a normal
#: spread) a barometer kept over the run may have
#: (``flux_computation.pressure_run_spread``): weather moves the station
#: pressure by about 1 % (one standard deviation) over a year, a barometer
#: that switches unit or drifts by far more. The range, not the median
#: absolute deviation: the deviation ignores a third of the run reading
#: wrong, and the range still lets through a few spikes (under 5 %).
DEFAULT_PRESSURE_RUN_SPREAD = 0.02

#: The width of a normal distribution's 5-95 % range in standard deviations.
_P5_P95_SIGMAS = 3.29

#: Below this 5-95 % range of its slot means (Pa) a barometer is stuck, not
#: steady: a logger writing a constant repeats it exactly, while a working
#: barometer's means move by a few pascals even over two calm hours (EA4,
#: 2025-09-05: 6 Pa over four slots).
PRESSURE_STUCK_RANGE_PA = 1.0

#: A barometer's run verdict. ``per_slot``: within the tolerance often
#: enough that the elevation stands, each half hour judged alone. ``kept``:
#: beyond almost everywhere, steady and plausible -- the elevation is
#: questioned and the barometer kept. ``replaced``: beyond almost everywhere
#: but not steady, not plausible or stuck -- each half hour judged alone, and
#: so replaced.
PRESSURE_PER_SLOT = "per_slot"
PRESSURE_KEPT = "kept"
PRESSURE_REPLACED = "replaced"


@dataclass(frozen=True)
class PressureRunRule:
    """The run test's thresholds (``[flux_computation] pressure_*``)."""
    tolerance: float = DEFAULT_PRESSURE_TOLERANCE
    share: float = DEFAULT_PRESSURE_RUN_SHARE
    spread: float = DEFAULT_PRESSURE_RUN_SPREAD
    formula: str = "isa"


def pressure_run_rule_from(cfg) -> PressureRunRule:
    """The project's :class:`PressureRunRule`: the tolerance is
    :func:`pressure_tolerance_from`'s, the formula
    ``flux_computation.barometric_pressure_formula``'s, the rest
    ``flux_computation.pressure_run_share`` and ``_spread``, each its default
    where absent or not a positive number (a share above 1 is 1)."""
    d = PressureRunRule()
    formula = str((cfg.get("flux_computation.barometric_pressure_formula") if cfg else None)
                  or DEFAULT_BAROMETRIC_FORMULA).lower()
    return PressureRunRule(
        tolerance=pressure_tolerance_from(cfg),
        share=min(1.0, _positive(cfg, "flux_computation.pressure_run_share", d.share)),
        spread=_positive(cfg, "flux_computation.pressure_run_spread", d.spread),
        formula=formula)


def implied_elevation(pa, cfg=None) -> float | None:
    """The elevation (m) at which :func:`elevation_pressure` gives ``pa``
    (Pa): the same formula inverted, ``288.15 / 0.0065 (1 - (p / 101325)^(1
    / 5.2561))`` for ``isa``, ``-8200 ln(p / 101300)`` for
    ``campbell_norman``. None for a pressure that is not finite and
    positive."""
    try:
        p = float(getattr(pa, "magnitude", pa))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(p) and p > 0):
        return None
    method = str((cfg.get("flux_computation.barometric_pressure_formula") if cfg else None)
                 or DEFAULT_BAROMETRIC_FORMULA).lower()
    if method == "campbell_norman":
        return -8200.0 * math.log(p / 101300.0)
    return 288.15 / 0.0065 * (1.0 - (p / 101325.0) ** (1.0 / 5.2561))


def _pressure_candidates(summary: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    """Every barometer the summary holds, as ``(candidate, values Pa)``, in
    the order thermodynamics prefers them: the biomet ``PA`` and ``PA_*``
    (``biomet:<variable>``, in the store's canonical unit, Pa), then the EC
    system's (``ec:<column>``)."""
    out = []
    for c in sorted(c for c in summary.columns if isinstance(c, str)
                    and (c == "bm_PA" or c.startswith("bm_PA_"))):
        out.append((f"biomet:{c[3:]}",
                    pd.to_numeric(summary[c], errors="coerce").to_numpy(float)))
    cols = _mean_columns(summary)
    for base in PRESSURE_BASES:
        for col in cols.get(base, []):
            out.append((f"ec:{col}",
                        pd.to_numeric(summary[f"mean_{col}"], errors="coerce")
                        .to_numpy(float)))
    return out


def _elevation_pressures(elevation, n: int, cfg) -> np.ndarray:
    """:func:`elevation_pressure` for one elevation or one per slot (m), NaN
    where it is missing or implausible."""
    z = np.broadcast_to(np.asarray(elevation if elevation is not None else np.nan,
                                   dtype=float), (n,))
    out = np.full(n, np.nan)
    for value in np.unique(z[np.isfinite(z)]):
        p = elevation_pressure(float(value), cfg)
        if p is not None:
            out[z == value] = p
    return out


def pressure_run_table(summary: pd.DataFrame, elevation, rule: PressureRunRule | None = None
                       ) -> pd.DataFrame:
    """The run test, one row per barometer of the summary
    (:func:`_pressure_candidates`) against the pressure at ``elevation``
    (m, one value or one per summary row): ``candidate``, ``slots`` (half
    hours with a finite pressure and a plausible elevation), ``beyond``
    (further than the tolerance), ``share``, ``offset`` (the median of ``PA
    / p_elevation - 1``), ``spread`` (the 5-95 % range of the same over
    3.29), ``median_pa`` (Pa), ``elevation`` (the median declared,
    m), ``implied_elevation`` (m, :func:`implied_elevation` of
    ``median_pa``) and ``verdict`` (``PRESSURE_*``). A barometer with no such
    half hour has no row."""
    rule = rule or PressureRunRule()
    columns = ["candidate", "slots", "beyond", "share", "offset", "spread", "median_pa",
               "elevation", "implied_elevation", "verdict"]
    if summary is None or summary.empty:
        return pd.DataFrame(columns=columns)
    cfg = {"flux_computation.barometric_pressure_formula": rule.formula}
    n = len(summary)
    p_elev = _elevation_pressures(elevation, n, cfg)
    z = np.broadcast_to(np.asarray(elevation if elevation is not None else np.nan,
                                   dtype=float), (n,))
    lo, hi = PRESSURE_BOUNDS_PA
    rows = []
    for cand, pa in _pressure_candidates(summary):
        m = np.isfinite(pa) & np.isfinite(p_elev)
        k = int(m.sum())
        if not k:
            continue
        rel = pa[m] / p_elev[m] - 1.0
        beyond = int((np.abs(pa[m] - p_elev[m]) > rule.tolerance * p_elev[m]).sum())
        offset = float(np.median(rel))
        r5, r95 = np.percentile(rel, [5, 95])
        spread = float(r95 - r5) / _P5_P95_SIGMAS
        median_pa = float(np.median(pa[m]))
        p5, p95 = np.percentile(pa[m], [5, 95])
        stuck = not (p95 - p5 >= PRESSURE_STUCK_RANGE_PA)
        share = beyond / k
        if share < rule.share:
            verdict = PRESSURE_PER_SLOT
        elif spread <= rule.spread and lo <= median_pa <= hi and not stuck:
            verdict = PRESSURE_KEPT
        else:
            verdict = PRESSURE_REPLACED
        implied = implied_elevation(median_pa, cfg)
        rows.append({"candidate": cand, "slots": k, "beyond": beyond, "share": share,
                     "offset": offset, "spread": spread, "median_pa": median_pa,
                     "elevation": float(np.median(z[m])),
                     "implied_elevation": implied if implied is not None else math.nan,
                     "verdict": verdict})
    return pd.DataFrame(rows, columns=columns)


def pressure_run_verdict(table: pd.DataFrame) -> dict | None:
    """What the run test decides (:func:`pressure_run_table`): where a
    barometer is ``kept`` and none is within the tolerance often enough to
    stand by the elevation (``per_slot``), ``{"barometer": candidate,
    "elevation": m}`` -- the first kept barometer in thermodynamics' order
    and the elevation its median implies, at which every measured pressure
    of the run is then judged (:func:`pressure_check_elevation`). None
    otherwise: the declared elevation stands."""
    if table is None or table.empty:
        return None
    if (table["verdict"] == PRESSURE_PER_SLOT).any():
        return None
    kept = table[table["verdict"] == PRESSURE_KEPT]
    if kept.empty or not math.isfinite(float(kept.iloc[0]["implied_elevation"])):
        return None
    return {"barometer": str(kept.iloc[0]["candidate"]),
            "elevation": round(float(kept.iloc[0]["implied_elevation"]), 1)}


def pressure_check_elevation(elevation, cfg):
    """The elevation (m) of the slot's pressure: the one a measured pressure
    is judged at (:func:`pressure_plausible`) and the one whose pressure
    (:func:`elevation_pressure`) a slot without a plausible measured one
    falls back to. The site's ``elevation``, or, where the whole run kept the
    barometer (:func:`pressure_run_verdict`, passed in
    :data:`SLOT_AIR_CHECKS` under ``"pa"``), the elevation its median
    implies -- for the judgement since task 088, for the fallback since task
    092, so that a run whose elevation the barometer contradicts takes no
    pressure from the declared elevation anywhere."""
    kept = kept_barometer_elevation(cfg)
    return kept if kept is not None else elevation


def kept_barometer_elevation(cfg):
    """The elevation (m) the run's kept barometer implies, where the slot's
    checks carry one (:data:`SLOT_AIR_CHECKS` under ``"pa"``); None where the
    declared elevation stands."""
    checks = cfg.get(SLOT_AIR_CHECKS) if cfg else None
    pa = checks.get("pa") if isinstance(checks, dict) else None
    if isinstance(pa, dict) and pa.get("elevation") is not None:
        return pa["elevation"]
    return None


def summary_pressure_verdict(summary: pd.DataFrame, elevation, cfg) -> dict | None:
    """:func:`pressure_run_verdict` of a reduction summary at ``elevation``
    (m, one value or one per row) under the project's
    :func:`pressure_run_rule_from`: what processing hands every slot as
    ``"pa"`` (``run._pressure_run_check``), for the reduction to apply the
    same verdict to the summary's classing RH (task 092)."""
    return pressure_run_verdict(pressure_run_table(summary, elevation,
                                                   pressure_run_rule_from(cfg)))


def site_elevations_at(md_source, epochs) -> np.ndarray:
    """``[Site] elevation`` (m) at each slot start ``epochs`` (UTC epoch
    seconds) from a store's ``SlotMetadata`` or a metadata index; NaN where
    absent or implausible."""
    from fluxit.constants import plausible_elevation
    from fluxit.slot_metadata import slot_metadata_at

    out = np.full(len(epochs), np.nan)
    by_state: dict[int, object] = {}
    for i, ts in enumerate(epochs):
        if hasattr(md_source, "state_index_at"):
            k = md_source.state_index_at(int(ts))
            if k not in by_state:
                by_state[k] = md_source.state(k).get("Site.elevation")
            value = by_state[k]
        else:
            value = slot_metadata_at(md_source, int(ts))[0].get("Site.elevation")
        z = plausible_elevation(value)
        if z is not None:
            out[i] = z
    return out


def site_elevation_notes(summary: pd.DataFrame, elevation,
                         rule: PressureRunRule | None = None) -> list[Note]:
    """The ``site-elevation-doubtful`` note where the run keeps a barometer
    the declared elevation would have replaced (:func:`pressure_run_verdict`),
    subject ``Site``. Values (:data:`fluxit.notes.NOTE_VALUES`): the
    ``barometer``, the declared ``elevation`` and the ``implied_elevation``
    (m), the barometer's ``median_pressure`` and the declared elevation's
    ``elevation_pressure`` (Pa), how many ``slots`` beyond the ``tolerance``
    of how many with a pressure (``slots_compared``), and the ``spread``."""
    rule = rule or PressureRunRule()
    table = pressure_run_table(summary, elevation, rule)
    verdict = pressure_run_verdict(table)
    if verdict is None:
        return []
    row = table[table["candidate"] == verdict["barometer"]].iloc[0]
    declared = float(row["elevation"])
    p_elev = elevation_pressure(declared, {"flux_computation.barometric_pressure_formula":
                                           rule.formula})
    implied = verdict["elevation"]
    message = (
        f"The barometer {verdict['barometer'].split(':', 1)[1]} reads a median "
        f"{row['median_pa'] / 1000:.2f} kPa, {row['offset']:+.1%} from the "
        f"{p_elev / 1000:.2f} kPa at the declared elevation of {declared:g} m, "
        f"beyond {rule.tolerance:.0%} in {int(row['beyond'])} of {int(row['slots'])} "
        f"half hours and steady (spread {row['spread']:.1%}): the site elevation "
        f"looks wrong; the barometer implies {implied:.0f} m. The barometer is kept "
        "in every half hour; check the site elevation.")
    return [_note("warning", code="site-elevation-doubtful", subject="Site",
                  message=message, barometer=verdict["barometer"],
                  elevation=declared, implied_elevation=implied,
                  median_pressure=round(float(row["median_pa"]), 1),
                  elevation_pressure=round(float(p_elev), 1),
                  slots=int(row["beyond"]), slots_compared=int(row["slots"]),
                  tolerance=float(rule.tolerance),
                  spread=round(float(row["spread"]), 5))]
