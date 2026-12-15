"""Thermodynamic parameters derived from slot means."""
from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from functools import lru_cache
from typing import Dict, Any

from fluxit.aliases import physical_to_alias
from fluxit.config import flag_on, DEFAULT_USE_BIOMET_FOR_TD
from fluxit.constants import RD, RV, RU, MW
from fluxit.plausibility import (
    DAY_SHORT,
    DAY_TO_SONIC,
    day_verdict,
    elevation_pressure,
    humidity_corrected_sonic,
    open_path_mole_fraction,
    pressure_check_elevation,
    pressure_plausible,
    rh_day_failed,
    site_elevation,
    sonic_fallback_from,
    tolerance_from,
)
from fluxit.leave_out import RUN_SCIENCE_VARIABLES
from fluxit.species import parse_species_form
from fluxit.steps.raw.convert_gas_mf_to_mr import names_after_conversion
from fluxit.units import _build_unit_registry

logger = logging.getLogger("fluxit")


def _to_quantity(val, unit: str, ureg):
    if val is None:
        return None
    if hasattr(val, "to"):
        try:
            return val.to(unit)
        except Exception:
            return val
    if ureg:
        try:
            return ureg.Quantity(val, unit)
        except Exception:
            return None
    return val


def _mag(val, unit: str | None = None):
    if val is None:
        return None
    if hasattr(val, "to"):
        try:
            return val.to(unit).magnitude if unit else val.magnitude
        except Exception:
            return None
    try:
        return float(val)
    except Exception:
        return None


def _wrap(val, unit: str, ureg):
    if val is None:
        return None
    if hasattr(val, "to"):
        return val
    if ureg:
        try:
            return ureg.Quantity(val, unit)
        except Exception:
            return val
    return val


def _finite(v):
    """``v`` when its magnitude is a finite number, otherwise ``None``.

    A NaN or infinite TA, PA or RH is a missing one: an analyser that writes
    "NAN" through an outage leaves its column present and NaN (task 066,
    csi-week), and the resolution chain must go on to its next source rather
    than stop at the NaN. A value that is not a number at all is kept as it
    is, for ``_to_quantity`` to judge.
    """
    if v is None:
        return None
    mag = v.magnitude if hasattr(v, "magnitude") else v
    try:
        if not math.isfinite(float(mag)):
            return None
    except (TypeError, ValueError):
        pass
    return v


#: The summary statistics ``statistics_driver`` writes into ``st`` beside a
#: science variable's mean, as ``<VID>_<SUFFIX>`` (``steps/stats/
#: statistics.py``, ``suffix_map``). ``T_SONIC@A_COUNT`` starts with
#: ``T_SONIC@`` but is not a temperature.
_ST_SUMMARY_SUFFIXES = ("_STD", "_MIN", "_MAX", "_COUNT", "_MISSING")


def _is_summary_of_another(st: dict, key: str) -> bool:
    return any(key.endswith(s) and key[: -len(s)] in st for s in _ST_SUMMARY_SUFFIXES)


def _find_stat_value(st: dict, keys: list[str], inst_handle: str | None = None,
                     *, finite: bool = False):
    """The first statistic among ``keys``: the instrument's own, then any.

    With ``finite``, a non-finite candidate counts as absent and the search
    goes on, so a NaN pressure from one analyser does not hide another's.
    A key that is another key's summary statistic (``T_SONIC@A_COUNT``) is
    never a candidate.
    """
    return _find_stat_item(st, keys, inst_handle, finite=finite)[1]


def _find_stat_item(st: dict, keys: list[str], inst_handle: str | None = None,
                    *, finite: bool = False, accept=None) -> tuple[str | None, Any]:
    """:func:`_find_stat_value` with the key it found: ``(key, value)``,
    ``(None, None)`` where there is none. With ``finite``, a candidate
    ``accept`` (a predicate on the value) refuses counts as absent too."""
    if not st:
        return None, None
    for key in _stat_candidates(st, keys, inst_handle):
        # A summary is never a candidate, with or without ``finite``: the
        # plain lookup took the first ``T_SONIC@`` key in the statistics'
        # order, so another sonic's summary listed before its mean was the
        # sonic temperature (fluxit-219).
        if _is_summary_of_another(st, key):
            continue
        if not finite:
            return key, st[key]
        v = _finite(st[key])
        if v is not None and (accept is None or accept(v)):
            return key, v
    return None, None


def _stat_candidates(st: dict, keys: list[str], inst_handle: str | None) -> list[str]:
    """The statistics' keys for ``keys`` in :func:`_find_stat_item`'s order:
    the instrument's own, then each key bare, then each key under any
    instrument."""
    candidates = []
    if inst_handle:
        candidates += [f"{k}@{inst_handle}" for k in keys if f"{k}@{inst_handle}" in st]
    for k in keys:
        if k in st:
            candidates.append(k)
        pref = f"{k}@"
        candidates += [kk for kk in st if kk.startswith(pref)]
    return candidates


# ──────────────────────────────────────────────────────────────────────
# The slot's pressure (task 097)
# ──────────────────────────────────────────────────────────────────────

#: The EC statistics read as the air pressure, in order. ``P`` is not one:
#: it is precipitation in biomet, and the EC dialect writes PA.
EC_PRESSURE_KEYS = ("PA", "PRESSURE", "AIR_PRESSURE")

#: Where :func:`slot_pressure` took the slot's pressure from.
PA_SOURCE_BIOMET = "biomet"
PA_SOURCE_EC = "ec"
PA_SOURCE_ELEVATION = "elevation"
PA_SOURCE_DEFAULT = "default"


def ec_pressures(st: dict, sonic_id: str | None = None) -> list:
    """The slot statistics' finite EC pressures, in the order
    :func:`slot_pressure` tries them: the sonic's own, then any
    (:data:`EC_PRESSURE_KEYS`). A key that is another key's summary
    statistic (``PA@A_STD``) is not a pressure."""
    out = []
    for key in _stat_candidates(st or {}, list(EC_PRESSURE_KEYS), sonic_id):
        if _is_summary_of_another(st, key):
            continue
        v = _finite(st[key])
        if v is not None:
            out.append(v)
    return out


def slot_pressure(cfg, *, elevation, bm: dict | None = None, ec_pa=None
                  ) -> tuple[float, str]:
    """The slot's air pressure (Pa) and where it came from: the one pressure
    thermodynamics and the classing RH take (task 097).

    In order, the first that is there and plausible:

    1. the biomet PA thermodynamics takes (``biomet.use_for_td.PA``, then
       ``biomet.use_for_td``, default true; ``[biomet.thermodynamics] PA``,
       then ``PA``, then the first finite ``PA_*``), from ``bm``;
    2. an EC pressure, ``ec_pa``: one value or a list in order of preference
       (:func:`ec_pressures` for the slot statistics);
    3. the pressure at the elevation by the project's formula
       (``plausibility.elevation_pressure``,
       ``flux_computation.barometric_pressure_formula``, ISA by default);
    4. 101325 Pa where there is no plausible elevation.

    A measured pressure is plausible within ``flux_computation.
    pressure_tolerance`` of the elevation's pressure
    (``plausibility.pressure_plausible``, task 086); an implausible one is a
    missing one. The elevation is the site's ``elevation``, or, where the
    whole run kept its barometer against it (``cfg``'s slot checks, task
    088), the one the barometer implies -- for the judgement and for the
    fallback alike (task 092). The source is one of ``PA_SOURCE_*``.
    """
    cfg = cfg if cfg is not None else {}
    check_elevation = pressure_check_elevation(elevation, cfg)

    def _plausible(v) -> float | None:
        p = _mag(v, "Pa")
        if p is None or not pressure_plausible(p, check_elevation, cfg):
            logger.debug("PA %s is implausible at the site's elevation and is "
                         "taken as missing", v)
            return None
        return float(p)

    if bm and _use_biomet_for_td(cfg, "PA"):
        v = _resolve_biomet_var(cfg, bm, "PA")
        p = _plausible(v) if v is not None else None
        if p is not None:
            return p, PA_SOURCE_BIOMET
    candidates = ec_pa if isinstance(ec_pa, (list, tuple)) else [ec_pa]
    for v in candidates:
        if _finite(v) is None:
            continue
        p = _plausible(v)
        if p is not None:
            return p, PA_SOURCE_EC
    # An implausible elevation (the -9999 'missing' sentinel) gives none:
    # sea level then, for an inflated pressure would inflate the air density
    # and every density-bearing flux.
    p = elevation_pressure(check_elevation, cfg)
    if p is not None:
        logger.debug("Using barometric pressure from elevation (%s m): %.0f Pa",
                     check_elevation, p)
        return p, PA_SOURCE_ELEVATION
    logger.debug("Site elevation missing/implausible; using sea-level default "
                 "pressure 101325 Pa")
    return 101325.0, PA_SOURCE_DEFAULT


#: Where the slot's air temperature came from, as the output's
#: ``TA_USED_SOURCE`` says it: a biomet TA (``biomet.use_for_td``), the EC
#: system's own (``TA``, ``T_AIR``, ``AIR_TEMPERATURE``), or the sonic
#: temperature, corrected for humidity where the slot has one, because there
#: was no TA. ``sonic:biomet_implausible`` and ``sonic:ec_implausible`` are
#: the sonic too, taken because that TA was beyond
#: ``onboarding.air_temperature_tolerance`` of the corrected sonic, in a slot
#: judged alone. Where the slot's local day was judged (task 086), the value
#: names the day's verdict (``plausibility.DAY_*``): ``biomet:day_follows``,
#: ``ec:day_close``, ``ec:day_unconfirmed`` (TA kept), or
#: ``sonic:biomet_day_far``, ``sonic:ec_day_confirmed`` (the sonic taken).
TA_SOURCE_BIOMET = "biomet"
TA_SOURCE_EC = "ec"
TA_SOURCE_SONIC = "sonic"

#: The run's log line where thermodynamics and the classing RH took the
#: sonic temperature for want of an air temperature (fluxit-177, Grey's
#: words), said once per reduction and once per process run by
#: :func:`air_temperature_note`.
NO_AIR_TEMPERATURE_NOTE = "no air temperature: the sonic's is used for RH and density"


def air_temperature_note(sources, slot_minutes: float = 30) -> str | None:
    """The run's one line on the slots that took the sonic for their air
    temperature, from their ``TA_USED_SOURCE`` (or the summary's
    ``rh_ec_ta_source``) values: :data:`NO_AIR_TEMPERATURE_NOTE` where every
    slot with a source took the sonic -- no air temperature at all, or none
    judged plausible -- the same with how many of how many where only some
    did (gaps, an implausible TA), ``None`` where none did or no slot has a
    source. Empty and missing values are slots without one and not counted."""
    named = [s for s in sources if isinstance(s, str) and s]
    sonic = sum(s.startswith(TA_SOURCE_SONIC) for s in named)
    if not sonic:
        return None
    if sonic == len(named):
        return NO_AIR_TEMPERATURE_NOTE
    unit = "half-hours" if float(slot_minutes) == 30 else f"{slot_minutes:g}-minute slots"
    return (f"no air temperature in {sonic} of {len(named)} {unit}: "
            "the sonic's is used for RH and density")

#: The output's ``AIR_DENSITY_ASSUMPTION`` where the slot's vapour pressure
#: was unknown and the air densities and rho*cp are those of dry air at the
#: pressure and temperature in use (EddyPro's branch, task 079). Empty where
#: the humidity was known.
AIR_DENSITY_DRY_AIR = "dry_air"


def _corrected_sonic_k(t_sonic, h2o_val, h2o_form: str | None, pa) -> float | None:
    """The slot's humidity-corrected sonic temperature (K) the TA taken is
    checked against (``plausibility.humidity_corrected_sonic``, the
    reduction note's own), from the sonic mean, the primary H2O mean in its
    form and the pressure resolved; ``None`` where one of them is missing."""
    ts, h2o, pa_pa = _mag(t_sonic, "K"), _mag(h2o_val), _mag(pa, "Pa")
    if ts is None or h2o is None or h2o_form not in ("MR", "MF", "MD"):
        return None
    t = float(humidity_corrected_sonic(ts, h2o, h2o_form,
                                       pa_pa if pa_pa is not None else math.nan))
    return t if math.isfinite(t) else None


def slot_air_temperature(cfg, *, bm: dict | None, st: dict, sonic_id: str | None,
                         h2o=None, h2o_form: str | None = None, pa=None
                         ) -> tuple[Any, str, bool]:
    """The slot's air temperature: the one thermodynamics and the classing
    RH take (task 101), as ``(value, source, from_sonic)``.

    In order, the first that is there and finite:

    1. the biomet TA thermodynamics takes (``biomet.use_for_td.TA``, then
       ``biomet.use_for_td``, default true; ``[biomet.thermodynamics] TA``,
       then ``TA``, then the first finite ``TA_*``), from ``bm``;
    2. the EC system's (``TA``, ``T_AIR``, ``AIR_TEMPERATURE`` in ``st``,
       the sonic's instrument's own first);
    3. the sonic mean, ``from_sonic`` true: the caller corrects it for
       humidity (``T_s / (1 + 0.51 q)``).

    With ``flux_computation.air_temperature_sonic_fallback`` on (the
    default) a TA from 1 or 2 is judged against the sonic: by its local
    day's verdict where ``cfg`` carries one (``plausibility.day_verdict``,
    task 086), else alone, against the humidity-corrected sonic of the slot
    within ``onboarding.air_temperature_tolerance`` (task 075); one judged
    off gives way to the sonic mean. ``h2o`` is the slot's H2O mean in its
    form ``h2o_form`` where it is a humidity (``None`` otherwise: no
    check), ``pa`` the slot's pressure. ``value`` is as found (a quantity,
    or K), None where there is not even a sonic; ``source`` is the output's
    ``TA_USED_SOURCE`` (``TA_SOURCE_*``, with the verdict where there is
    one)."""
    cfg = cfg if cfg is not None else {}
    ta_source = TA_SOURCE_BIOMET
    ta_name, ta_val = (_resolve_biomet_item(cfg, bm, "TA") if _use_biomet_for_td(cfg, "TA")
                       else (None, None))
    if ta_val is None:
        ta_source = TA_SOURCE_EC
        ta_name, ta_val = _find_stat_item(st, ["TA", "T_AIR", "AIR_TEMPERATURE"], sonic_id,
                                          finite=True)
    if ta_val is None:
        t_sonic = _find_stat_value(st, ["T_SONIC"], sonic_id, finite=True)
        return t_sonic, TA_SOURCE_SONIC, t_sonic is not None
    if not sonic_fallback_from(cfg):
        return ta_val, ta_source, False
    # ---- An air temperature far from the corrected sonic is not used ----
    # A dead or miswired probe drove the air density, RH and every flux
    # (San Joaquin: TA 38-49 K below the sonic; task 075). The TA taken
    # above is compared with the humidity-corrected sonic temperature of
    # the same slot -- the definition and the tolerance of the reduction's
    # air-temperature-implausible note -- and beyond the tolerance the slot
    # goes the sonic's way, as a slot with no TA does. A slot without a
    # known humidity (an H2O mean that is NaN or at or below zero), sonic
    # or TA is not compared.
    #
    # Where the slot's day was judged (task 086: plausibility.ta_day_table,
    # passed by processing), the day decides instead, in every slot of it:
    # a TA that follows the sonic that day is kept whatever the gap -- an
    # offset sonic, a wet one in fog, a glitching humidity -- and one that
    # does not follow and sits far from it (or beyond the tolerance while
    # another air temperature of the site follows) gives way to the sonic.
    # TA_USED_SOURCE names the verdict: ``<source>:day_<verdict>`` where TA
    # was kept, ``sonic:<source>_day_<verdict>`` where it was not. A day too
    # short to judge, or none passed, is the slot-by-slot check.
    t_sonic = _find_stat_value(st, ["T_SONIC"], sonic_id, finite=True)
    day = day_verdict(cfg, f"{ta_source}:{ta_name}")
    if day is not None and day != DAY_SHORT:
        if day in DAY_TO_SONIC and t_sonic is not None:
            logger.debug("TA %s does not follow the sonic on its day (%s): "
                         "thermodynamics takes the sonic", ta_name, day)
            return t_sonic, f"{TA_SOURCE_SONIC}:{ta_source}_day_{day}", True
        return ta_val, f"{ta_source}:day_{day}", False
    t_check = _corrected_sonic_k(t_sonic, h2o, h2o_form, pa)
    ta_k = _mag(ta_val, "K")
    if (t_check is not None and ta_k is not None and math.isfinite(ta_k)
            and abs(ta_k - t_check) > tolerance_from(cfg)):
        logger.debug("TA %.2f K is %+.1f K from the humidity-corrected sonic "
                     "(%.2f K): thermodynamics takes the sonic", ta_k,
                     ta_k - t_check, t_check)
        return t_sonic, f"{TA_SOURCE_SONIC}:{ta_source}_implausible", True
    return ta_val, ta_source, False


#: Rv/Rd - 1: the humidity term of the sonic temperature, ``T_s = T (1 +
#: 0.51 q)`` (van Dijk et al. 2004).
ALPHA_Q = 0.51


def saturation_vapour_pressure(t_k: float) -> float:
    """es (Pa) at ``t_k`` (K): the EddyPro formulation, evaluated as the
    driver always has (base ``2.718281828``). The one es the driver and the
    classing RH take (task 105)."""
    return (pow(2.718281828, 77.345 + 0.0057 * t_k - 7235.0 / t_k)) / (t_k ** 8.2)


def ec_humidity(h2o, h2o_form: str | None, *, pa, t_sonic_k=None, ta_k=None
                ) -> tuple[float, float] | None:
    """The vapour pressure (Pa) and the air temperature (K) the driver forms
    from the EC system's H2O mean where no biomet RH is used, as ``(e,
    T)``: the one humidity the driver, the classing RH and the biomet RH's
    day test take (task 105).

    ``h2o`` is the mean in its form ``h2o_form`` (``MR`` mol per mol dry
    air, ``MF`` mol/mol, ``MD`` mol/m^3), ``pa`` the slot's pressure (Pa,
    :func:`slot_pressure`). ``ta_k`` is the air temperature
    :func:`slot_air_temperature` took where it is a measured one (K); the
    mole fraction is then ``MR / (1 + MR)``, ``MF``, or ``MD R T / P``, and
    ``e`` is it times the pressure, at ``T = ta_k``. Without ``ta_k`` the
    temperature is the sonic ``t_sonic_k`` (K) corrected for humidity, ``T
    = T_s / (1 + 0.51 q)`` with ``q`` the specific humidity ``rho_w / (rho_d
    + rho_w)``: a mixing ratio's or mole fraction's ``e`` does not depend on
    it, and an open path's is its molar density's at that corrected
    temperature, solved together with it
    (``plausibility.open_path_mole_fraction``, task 107; it was at the sonic
    as it is, 1-2 K warm). The driver's order of operations, so the two
    agree to the last bit. None where the H2O is no humidity (a mole
    fraction not in (0, 1)), the form is unknown, or the temperature or
    pressure is not positive."""
    measured = ta_k is not None
    t = _finite_float(ta_k if measured else t_sonic_k, "K")
    p = _finite_float(pa, "Pa")
    h = _finite_float(h2o)
    if t is None or p is None or h is None or not (t > 0.0 and p > 0.0):
        return None
    if h2o_form == "MR":
        x = h / (1.0 + h) if h > -1.0 else math.nan
    elif h2o_form == "MF":
        x = h
    elif h2o_form == "MD":
        x = h * (RU * t / p) if measured else float(open_path_mole_fraction(h, t, p))
    else:
        return None
    if not (math.isfinite(x) and 0.0 < x < 1.0):
        return None
    e = x * p
    if measured:
        return e, t
    rho_w = e / (RV * t)
    rho_d = (p - e) / (RD * t)
    q = rho_w / (rho_d + rho_w)
    return e, t / (1.0 + ALPHA_Q * q)


def dry_air_molar_density(pa, *, ta_k=None, t_sonic_k=None, h2o=None,
                          h2o_form: str | None = None, rh_pct=None) -> float | None:
    """The dry-air molar density (mol m-3) the driver forms, ``RHO_DRY =
    (p - e) / (R T)``: the density a mixing ratio's covariance is turned into
    a flux with (``fluxes``), here from one slot's air state (fluxit-172).

    ``pa`` is the slot's pressure (Pa, :func:`slot_pressure`); ``ta_k`` the
    air temperature :func:`slot_air_temperature` took where it is a measured
    one (K), else ``None`` and the temperature is the sonic ``t_sonic_k``
    (K) corrected for humidity. The vapour pressure is, as in the driver:

    - ``rh_pct``, a biomet RH in use: ``e = RH/100 es(T)``, at the measured
      TA, or at the sonic mean, which is then corrected with the ``q`` of
      that ``e``;
    - else the H2O mean ``h2o`` in its form ``h2o_form`` where it is a
      humidity (positive): :func:`ec_humidity`'s ``(e, T)``;
    - else none, and the air is dry (``AIR_DENSITY_ASSUMPTION``): ``p / (R
      T)`` at the measured TA or the sonic mean as it is.

    The raw file's RH column, which the driver takes only where a slot has
    no H2O mean at all, is not an input. None where the temperature or
    pressure is not positive, or the H2O is no humidity
    (:func:`ec_humidity` gives none)."""
    measured = ta_k is not None
    t = _finite_float(ta_k if measured else t_sonic_k, "K")
    p = _finite_float(pa, "Pa")
    if t is None or p is None or not (t > 0.0 and p > 0.0):
        return None
    rh = _finite_float(rh_pct)
    if rh is not None:
        e = (rh / 100.0) * saturation_vapour_pressure(t)
        if not measured and e:
            # The driver's correction of the sonic: q from rho_w and rho_d
            # at the sonic as it is, e kept.
            rho_w = e / (RV * t)
            rho_d = (p - e) / (RD * t)
            q = rho_w / (rho_d + rho_w)
            if q > 0:
                t = t / (1.0 + ALPHA_Q * q)
        return (p - e) / (RU * t)
    h = _finite_float(h2o)
    if h is not None and h > 0.0:
        hum = ec_humidity(h, h2o_form, pa=p, t_sonic_k=None if measured else t,
                          ta_k=t if measured else None)
        if hum is None:
            return None
        e, t = hum
        return (p - e) / (RU * t)
    return p / (RU * t)


def _finite_float(v, unit: str | None = None) -> float | None:
    """``v`` (a number, or a quantity taken in ``unit``) as a finite float,
    else None."""
    try:
        f = float(_mag(v, unit) if unit else _mag(v))
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _clamp_rh(rh_pct: float) -> float:
    """RH clamped to 0-100 %; an unknown (NaN) humidity stays unknown.

    ``max(0, min(100, nan))`` is 100.0 in Python, which reported an unknown
    humidity as saturation (task 066).
    """
    if not math.isfinite(rh_pct):
        return math.nan
    return max(0.0, min(100.0, rh_pct))


def _use_biomet_for_td(cfg: dict, var_name: str) -> bool:
    """Check whether biomet should be used for a given TD variable.

    Resolution order:
    1. Per-variable: ``biomet.use_for_td.{VAR}`` (e.g., ``biomet.use_for_td.TA``)
    2. Global default: ``biomet.use_for_td`` (default: ``true``)
    """
    per_var = cfg.get(f"biomet.use_for_td.{var_name}")
    if per_var is not None:
        return flag_on(per_var)
    global_val = cfg.get("biomet.use_for_td")
    if global_val is not None:
        return flag_on(global_val)
    return DEFAULT_USE_BIOMET_FOR_TD


def _resolve_biomet_var(cfg: dict, bm: dict, var_name: str) -> Any:
    """Resolve a biomet variable using config mapping or first match.

    Checks ``[biomet.thermodynamics]`` config for an explicit sensor selection
    (e.g., ``biomet.thermodynamics.TA = TA_1_1_1``).  Falls back to matching
    by base name prefix.

    Returns ``None`` when the resolved value is missing or not finite, so the
    caller's fallback chain (EC-derived) takes over. This is critical for
    slot-level robustness: a sensor outage on biomet should not poison the
    flux for that slot.
    """
    return _resolve_biomet_item(cfg, bm, var_name)[1]


def _resolve_biomet_item(cfg: dict, bm: dict, var_name: str) -> tuple[str | None, Any]:
    """:func:`_resolve_biomet_var` with the biomet variable it resolved to:
    ``(name, value)``, ``(None, None)`` where it resolves to none. The name
    is what the day test's verdict is kept under (``biomet:<name>``)."""
    if not bm:
        return None, None
    configured = cfg.get(f"biomet.thermodynamics.{var_name}")
    if configured and configured in bm:
        v = _finite(bm[configured])
        return (configured if v is not None else None), v
    if var_name in bm:
        v = _finite(bm[var_name])
        return (var_name if v is not None else None), v
    prefix = f"{var_name}_"
    for bm_key in sorted(bm.keys()):
        if bm_key.startswith(prefix):
            v = _finite(bm[bm_key])
            if v is not None:
                return bm_key, v
    return None, None


#: Preference order for the H2O statistic thermodynamics works from. Mixing
#: ratio first because it is the dry-air quantity the relations below want;
#: mole fraction next, one exact conversion away; molar density last because
#: it needs the cell or ambient state before it is either of them. Explicit
#: rather than implied by dict order, which is what decided it before.
_H2O_FORM_PREFERENCE = ("MR", "MF", "MD")


def _best_h2o(candidates: dict) -> tuple:
    for form in _H2O_FORM_PREFERENCE:
        if form in candidates:
            k, v = candidates[form]
            return k, v, form
    return None, None, None


@lru_cache(maxsize=16)
def _statistics_names(science_variables: tuple[str, ...]) -> tuple[str, ...]:
    """The names the statistics can hold the means of the run's gas science
    variables under, each once, in the list's order.

    A science variable is named as the store names it
    (``CO2_MOLAR_DENSITY@B``); its mean in ``st`` is not always under that
    name. The statistics step keys a column by its alias
    (``steps/stats/statistics.py``, ``aliases.physical_to_alias``:
    ``CO2_MD@B``), and a gas ``convert_gas_mf_to_mr`` converts point by point
    (a closed path's molar density to mole fraction, a mole fraction to
    mixing ratio) is renamed there and reaches the statistics under its new
    name (``names_after_conversion``), long or aliased. So each gas gives
    those few names, and only those are looked up."""
    out: list[str] = []
    for var in science_variables:
        if "@" not in var or parse_species_form(var)[1] not in _H2O_FORM_PREFERENCE:
            continue
        for name in names_after_conversion(var):
            for key in (physical_to_alias(name), name):
                if key and key not in out:
                    out.append(key)
    return tuple(out)


def _gas_means(st: dict, science_variables: Iterable[str]):
    """``(key, species, form, handle, mean)`` for every mean the statistics
    hold of a gas among the run's science variables, in a molar form the
    thermodynamics take (MR, MF, MD), in the list's order.

    Looked up by name (``_statistics_names``), never found by walking
    ``st``: a summary beside a mean (``CO2_MD@C_STD``, ``_COUNT`` ...) is
    no such name, so it is never read as a concentration (fluxit-218 fault
    (a), fluxit-219)."""
    for key in _statistics_names(tuple(science_variables)):
        if key not in st:
            continue
        species, form = parse_species_form(key)
        if species and form in _H2O_FORM_PREFERENCE:
            yield key, species, form, key.split("@", 1)[1], st[key]


def _select_h2o_stat(st: dict, science_variables: Iterable[str],
                     primary_h2o_ga: str | None = None):
    """Find primary H2O stat from ``st``, preferring ``primary_h2o_ga``.

    Only the run's science variables are candidates (``_gas_means``).
    Returns (key, value, form) where form is 'MR', 'MF', or 'MD', chosen by
    ``_H2O_FORM_PREFERENCE`` when the analyser reports more than one; with
    no primary analyser, or none of its H2O in the statistics, any
    analyser's, the first in the list in each form.
    """
    h2o = [(k, form, handle, v) for k, species, form, handle, v
           in _gas_means(st, science_variables) if species == "H2O"]
    if primary_h2o_ga:
        found: dict = {}
        for k, form, handle, v in h2o:
            if handle == primary_h2o_ga:
                found.setdefault(form, (k, v))
        picked = _best_h2o(found)
        if picked[0] is not None:
            return picked
    found = {}
    for k, form, _handle, v in h2o:
        found.setdefault(form, (k, v))
    return _best_h2o(found)


def _collect_gas_stats(st: dict, science_variables: Iterable[str],
                       h2o_mf_primary: float | None = None):
    """Collect mean gas concentrations from ``st``.

    For each gas × analyzer, produces both MF and MR where possible.
    H2O can always convert between MR and MF (self-referential).
    Other gases need ``h2o_mf_primary`` (primary H2O mole fraction) for MF↔MR.

    Returns dict of ``{(species, inst_handle): {"MF": val, "MR": val, "MD": val, ...}}``.

    Only the means of the run's science variables, looked up by name
    (``_gas_means``).
    """
    gas_stats: dict[tuple[str, str], dict[str, float]] = {}
    for _k, species, form, inst_handle, v in _gas_means(st, science_variables):
        val = _mag(v)
        if val is None:
            continue
        gas_stats.setdefault((species, inst_handle), {})[form] = val

    # Compute missing MF/MR where possible
    for (species, inst_handle), forms in gas_stats.items():
        if species == "H2O":
            # Self-referential: MR = MF / (1 - MF), MF = MR / (1 + MR)
            if "MR" in forms and "MF" not in forms:
                mr = forms["MR"]
                forms["MF"] = mr / (1.0 + mr)
            elif "MF" in forms and "MR" not in forms:
                mf = forms["MF"]
                if mf < 1.0:
                    forms["MR"] = mf / (1.0 - mf)
        else:
            # Need H2O mole fraction to convert
            # First try own analyzer's H2O
            own_h2o = gas_stats.get(("H2O", inst_handle))
            chi_h2o = None
            if own_h2o and "MF" in own_h2o:
                chi_h2o = own_h2o["MF"]
            elif h2o_mf_primary is not None:
                chi_h2o = h2o_mf_primary

            if chi_h2o is not None and chi_h2o < 1.0:
                if "MF" in forms and "MR" not in forms:
                    forms["MR"] = forms["MF"] / (1.0 - chi_h2o)
                elif "MR" in forms and "MF" not in forms:
                    forms["MF"] = forms["MR"] * (1.0 - chi_h2o)

    return gas_stats


def thermodynamics_driver(cfg: Dict[str, Any], md: Dict[str, Any], res,
                          bm: dict | None = None,
                          primary_h2o_ga: str | None = None,
                          science_variables: Iterable[str] | None = None):
    """Compute thermodynamic parameters from slot means.

    ``science_variables`` are the run's (``leave_out.science_variables``,
    resolved once by ``run`` and kept in ``cfg`` under
    ``leave_out.RUN_SCIENCE_VARIABLES``, which is where they are taken from
    when not given): the gas means, the H2O among them, are looked up in the
    statistics by those names and by no other key. Without a list the slot
    has no gas means.

    Resolves TA, PA, RH from biomet (``bm``) when available, falling back to
    EC-derived values from ``res.st``.  The ``[biomet.thermodynamics]`` config
    section allows explicit sensor selection when multiple biomet sensors exist
    (e.g., ``TA = TA_1_1_1``).

    ``primary_h2o_ga`` identifies the gas analyzer whose H2O is used for all
    thermodynamic calculations.  When ``None``, falls back to first available.

    The humidity comes from a biomet RH in use, else from that H2O mean, else
    -- only where the slot has no H2O mean at all -- from an RH statistic of
    the raw file. An H2O mean that is NaN or at or below zero is unknown
    humidity, as in EddyPro (``chi(h2o) > 0``): e, RH, q and sigma are
    unknown and the densities and rho*cp are dry air's
    (``AIR_DENSITY_ASSUMPTION``); the raw file's RH is not used in its place.
    """
    st = res.st or {}
    bm = bm or {}
    if not st:
        return cfg, md, res
    if science_variables is None:
        science_variables = (cfg.get(RUN_SCIENCE_VARIABLES) if cfg is not None else None) or ()
    science_variables = tuple(science_variables)

    try:
        ureg = _build_unit_registry(cfg, cfg.get("__ini_path__", ""))
    except Exception:
        ureg = None

    # Identify the current SA from stats keys
    sonic_id = getattr(res, "anemometer_id", "")
    if not sonic_id:
        sonic_ids = sorted({k.split("@", 1)[1] for k in st.keys() if k.startswith("T_SONIC@")})
        sonic_id = sonic_ids[0] if sonic_ids else None
    if not sonic_id:
        return cfg, md, res

    td: dict = {}

    # ---- Resolve primary inputs: biomet (if enabled per variable) → EC stats ----
    # Every source counts only with a finite value: a NaN one is a missing
    # one, and the chain goes on to the next (task 066, csi-week: the
    # LI-7500A's NaN pressure stopped the elevation fallback).

    # Atmospheric pressure [Pa]: slot_pressure, the chain the classing RH
    # takes too (task 097) -- a plausible biomet PA, else a plausible EC PA,
    # else the pressure at the run's elevation by the project's formula.
    pa_val, _pa_source = slot_pressure(cfg, elevation=site_elevation(md), bm=bm,
                                       ec_pa=ec_pressures(st, sonic_id))
    PA = _to_quantity(pa_val, "Pa", ureg)

    # Relative humidity [%]
    # A biomet RH that failed its local day against the analyser (task 090:
    # flat, or a vapour pressure far from the analyser's) is a missing one:
    # the slot takes the humidity a missing biomet RH takes.
    rh_name, rh_val = (_resolve_biomet_item(cfg, bm, "RH")
                       if _use_biomet_for_td(cfg, "RH") else (None, None))
    rh_day = rh_day_failed(cfg, rh_name) if rh_val is not None else None
    if rh_day:
        logger.debug("Biomet RH %s failed its day (%s): not used", rh_name, rh_day)
        rh_val = None
    biomet_rh_present = rh_val is not None
    rh_from_raw_file = False
    if rh_val is None:
        rh_val = _find_stat_value(st, ["RH", "RELATIVE_HUMIDITY"], sonic_id, finite=True)
        rh_from_raw_file = rh_val is not None
    RH = _to_quantity(rh_val, "percent", ureg) if rh_val is not None else None

    # ---- Primary H2O for thermodynamics ----

    _, h2o_val, h2o_form = _select_h2o_stat(st, science_variables, primary_h2o_ga)
    H2O_MF = None   # H2O mole fraction [mol/mol wet air], as measured
    H2O_MD_val = None  # H2O molar density [mol/m3], as measured
    if h2o_val is not None:
        raw = _mag(h2o_val)
        if raw is not None:
            if h2o_form == "MR":
                H2O_MF = raw / (1.0 + raw)
            elif h2o_form == "MF":
                H2O_MF = raw
            elif h2o_form == "MD":
                H2O_MD_val = raw

    # ---- The H2O mean as humidity: unknown unless positive ----
    # A mean at or below zero -- an open-path analyser's offset in dry, cold
    # air -- is no humidity, and is taken exactly as a NaN mean: e, RH, rho_w,
    # q and sigma unknown, the densities dry air's, the TA check not made and
    # the sonic not corrected for humidity. That is EddyPro's test, rho_w only
    # for chi(h2o) > 0 and e, RH unknown otherwise (src_rp/flux_params.f90:
    # 125-151), and in every form the sign of the mean is the sign of chi. A
    # biomet RH in use still comes first. The raw file's RH is not a stand-in:
    # it may be a cell's (Grey, 10 Nov). The gas columns and the other gases'
    # mole fraction <-> mixing ratio conversions keep the mean as measured
    # (task 082).
    h2o_mean_present = h2o_val is not None
    h2o_humidity_known = False
    if h2o_mean_present:
        raw = _mag(h2o_val)
        h2o_humidity_known = raw is not None and math.isfinite(raw) and raw > 0.0
    if h2o_mean_present and not h2o_humidity_known and rh_from_raw_file:
        RH = None

    # ---- Air temperature [K] ----
    # slot_air_temperature, the one the classing RH takes too (task 101): a
    # biomet TA (use_for_td.TA), else the EC system's, each judged against
    # the sonic by its day or alone, else the sonic, corrected for humidity
    # below.
    ta_val, ta_source, ta_from_sonic = slot_air_temperature(
        cfg, bm=bm, st=st, sonic_id=sonic_id,
        h2o=h2o_val if h2o_humidity_known else None, h2o_form=h2o_form, pa=PA)
    TA = _to_quantity(ta_val, "K", ureg) if ta_val is not None else None

    # ---- Mean gas concentrations (all three forms where available) ----

    gas_stats = _collect_gas_stats(st, science_variables, h2o_mf_primary=H2O_MF)
    for (species, inst_handle), forms in gas_stats.items():
        suffix = f"@{inst_handle}" if inst_handle else ""
        if "MF" in forms:
            td[f"{species}_MOLE_FRACTION{suffix}"] = _wrap(forms["MF"], "mol/mol", ureg)
        if "MR" in forms:
            td[f"{species}_MIXING_RATIO{suffix}"] = _wrap(forms["MR"], "mol/mol", ureg)
        if "MD" in forms:
            td[f"{species}_MOLAR_DENSITY{suffix}"] = _wrap(forms["MD"], "mol/m^3", ureg)

    # ---- Derived quantities ----

    # Saturation vapor pressure [Pa] (EddyPro formulation)
    TA_K = _mag(TA, "K")
    ES = None
    if TA_K:
        ES = saturation_vapour_pressure(TA_K)

    # Vapor pressure [Pa]
    # When biomet RH is used for TD, it takes priority: E = RH/100 * ES.
    # This follows EddyPro's approach (flux_params.f90:68-112): biomet RH
    # redefines all mean water vapor quantities (e, chi, r, d of H2O),
    # because slow biomet sensors give more accurate means than EC instruments.
    # EC covariances are NOT affected.
    E = None
    biomet_rh_used = False
    if biomet_rh_present and RH is not None and ES is not None:
        RH_pct = _mag(RH, "percent")
        if RH_pct is not None:
            E = _wrap((RH_pct / 100.0) * ES, "Pa", ureg)
            biomet_rh_used = True
    if E is None and h2o_mean_present and not h2o_humidity_known:
        # An H2O mean that is NaN or at or below zero leaves e unknown (see
        # above), and the chain stops here: it never goes on to the raw
        # file's RH below, which only a slot with no H2O mean at all reaches.
        E = _wrap(math.nan, "Pa", ureg)
    elif E is None and PA is not None and H2O_MF is not None:
        E = _wrap(H2O_MF * _mag(PA, "Pa"), "Pa", ureg)
    elif E is None and PA is not None and TA is not None and H2O_MD_val is not None:
        RU_q = ureg.Quantity(RU, "J/mol/K") if ureg else None
        VA_tmp = (RU_q * TA / PA) if RU_q else None
        if VA_tmp is not None and ta_from_sonic:
            # An open path's molar density relates to the vapour pressure
            # through the temperature of the air in the path. Where that is
            # the sonic corrected for humidity below, from this same e, the
            # two are solved together (plausibility.open_path_mole_fraction,
            # the TA checks' definition; task 107): e at the uncorrected
            # sonic, a virtual-like temperature, ran 1-2 K warm from humidity
            # alone, and the correction below then takes TA from it as before.
            chi = float(open_path_mole_fraction(H2O_MD_val, _mag(TA, "K"), _mag(PA, "Pa")))
            E = _wrap(chi * _mag(PA, "Pa"), "Pa", ureg)
        elif VA_tmp is not None:
            chi = H2O_MD_val * _mag(VA_tmp, "m^3/mol")
            E = _wrap(chi * _mag(PA, "Pa"), "Pa", ureg)
    elif E is None and ES is not None and RH is not None:
        RH_pct = _mag(RH, "percent")
        if RH_pct is not None:
            E = _wrap((RH_pct / 100.0) * ES, "Pa", ureg)

    # When biomet RH drove E, back-compute H2O mean concentrations from E
    # so that downstream density calculations use biomet-consistent values.
    # Matches EddyPro flux_params.f90:90-107.
    PA_val_early = _mag(PA, "Pa")
    if biomet_rh_used and E is not None and TA_K and PA_val_early:
        E_val_tmp = _mag(E, "Pa")
        if E_val_tmp is not None and E_val_tmp > 0:
            RHO_W_tmp = E_val_tmp / (RV * TA_K)
            VA_tmp = RU * TA_K / PA_val_early
            if VA_tmp > 0:
                H2O_MF = RHO_W_tmp * VA_tmp / MW["H2O"]
                H2O_MR_from_rh = H2O_MF / (1.0 - H2O_MF) if H2O_MF < 1.0 else None
                # Overwrite H2O mean output with biomet-derived values
                for (species, inst_handle), forms in gas_stats.items():
                    if species == "H2O":
                        suffix = f"@{inst_handle}" if inst_handle else ""
                        forms["MF"] = H2O_MF
                        td[f"H2O_MOLE_FRACTION{suffix}"] = _wrap(H2O_MF, "mol/mol", ureg)
                        if H2O_MR_from_rh is not None:
                            forms["MR"] = H2O_MR_from_rh
                            td[f"H2O_MIXING_RATIO{suffix}"] = _wrap(H2O_MR_from_rh, "mol/mol", ureg)

    # ---- Dry air where the humidity is unknown (EddyPro's branch) ----
    # With no vapour pressure -- no H2O mean, a NaN one through an analyser
    # outage, one at or below zero (task 082), no RH -- EddyPro takes the
    # air as dry rather than lose the
    # densities, and with them H and TAU (src_rp/flux_params.f90:172-214
    # with a slow TA, 289-301 without it): p_d = p, rho_d = p_d / (R_d T),
    # rho = rho_d, and later rho*cp = c_pd(T) rho_d (323-326). T is the air
    # temperature in use: the TA taken above where there is one (EddyPro's
    # Stats%T), otherwise the sonic mean as it is -- with q unknown the
    # sonic is not corrected for humidity, so EddyPro's Ambient%Ta is the
    # sonic mean already when rho_d is computed, and its reset to Mean(ts)
    # after it changes nothing. e, RH, rho_w, q and sigma stay unknown. The
    # output's AIR_DENSITY_ASSUMPTION says so (task 079).
    e_in_use = _mag(E, "Pa")
    dry_air = e_in_use is None or not math.isfinite(e_in_use)

    # Partial pressure of dry air [Pa]
    PD = None
    if PA is not None and E is not None:
        pa_val_pa = _mag(PA, "Pa")
        e_val_pa = _mag(E, "Pa")
        if pa_val_pa is not None and e_val_pa is not None:
            PD = _wrap(pa_val_pa - e_val_pa, "Pa", ureg)
    if dry_air and _mag(PA, "Pa") is not None:
        PD = _wrap(_mag(PA, "Pa"), "Pa", ureg)

    # All derived calculations use magnitudes to avoid Pint registry clashes
    PA_val = _mag(PA, "Pa")
    E_val = _mag(E, "Pa")
    PD_val = _mag(PD, "Pa")

    # Molar volumes [m3/mol]
    VA = _wrap(RU * TA_K / PA_val, "m^3/mol", ureg) if (TA_K and PA_val) else None
    VD = _wrap(RU * TA_K / PD_val, "m^3/mol", ureg) if (TA_K and PD_val) else None

    # Molar densities [mol/m3]
    RHO_WET = _wrap(PA_val / (RU * TA_K), "mol/m^3", ureg) if (TA_K and PA_val) else None
    RHO_DRY = _wrap(PD_val / (RU * TA_K), "mol/m^3", ureg) if (TA_K and PD_val) else None

    # Mass densities [kg/m3]
    RHO_W = _wrap(E_val / (RV * TA_K), "kg/m^3", ureg) if (E_val and TA_K) else None
    RHO_D = _wrap(PD_val / (RD * TA_K), "kg/m^3", ureg) if (PD_val and TA_K) else None
    if dry_air:
        RHO_AIR = RHO_D
    else:
        RHO_AIR = (_wrap(_mag(RHO_D) + _mag(RHO_W), "kg/m^3", ureg)
                   if (RHO_D is not None and RHO_W is not None) else None)

    # Specific humidity [dimensionless]
    Q = (RHO_W / RHO_AIR) if (RHO_W is not None and RHO_AIR is not None) else None

    # ---- Sonic temperature humidity correction (Van Dijk et al. 2004) ----
    # Sonic temperature measures a virtual-like temperature that includes
    # moisture effects.  When TA was derived from T_SONIC (no external T or
    # biomet), correct:  T_air = T_sonic / (1 + alpha * q)
    # where alpha = Rv/Rd - 1 = 0.51 and q = specific humidity [kg/kg].
    # Then recompute all derived quantities that depend on TA. ec_humidity
    # forms e and T in this order for the classing RH and the biomet RH's
    # day test (task 105): a change here is a change there.
    Q_val = _mag(Q)
    T_SONIC_K = _mag(_find_stat_value(st, ["T_SONIC"], sonic_id))
    if ta_from_sonic and Q_val is not None and Q_val > 0 and T_SONIC_K is not None and T_SONIC_K > 0:
        TA_K = T_SONIC_K / (1.0 + ALPHA_Q * Q_val)
        TA = _to_quantity(TA_K, "K", ureg)

        # Recompute derived quantities with corrected TA
        ES = saturation_vapour_pressure(TA_K)
        if E is not None:
            E_val = _mag(E, "Pa")
        elif PA_val and H2O_MF is not None:
            E_val = H2O_MF * PA_val
            E = _wrap(E_val, "Pa", ureg)
        else:
            E_val = _mag(E, "Pa") if E is not None else None
        if PA_val and E_val is not None:
            PD_val = PA_val - E_val
            PD = _wrap(PD_val, "Pa", ureg)
        RHO_W = _wrap(E_val / (RV * TA_K), "kg/m^3", ureg) if (E_val and TA_K) else RHO_W
        RHO_D = _wrap(PD_val / (RD * TA_K), "kg/m^3", ureg) if (PD_val and TA_K) else RHO_D
        RHO_AIR = _wrap(_mag(RHO_D) + _mag(RHO_W), "kg/m^3", ureg) if (RHO_D is not None and RHO_W is not None) else RHO_AIR
        Q = (RHO_W / RHO_AIR) if (RHO_W is not None and RHO_AIR is not None) else Q
        VA = _wrap(RU * TA_K / PA_val, "m^3/mol", ureg) if (TA_K and PA_val) else VA
        VD = _wrap(RU * TA_K / PD_val, "m^3/mol", ureg) if (TA_K and PD_val) else VD
        RHO_WET = _wrap(PA_val / (RU * TA_K), "mol/m^3", ureg) if (TA_K and PA_val) else RHO_WET
        RHO_DRY = _wrap(PD_val / (RU * TA_K), "mol/m^3", ureg) if (TA_K and PD_val) else RHO_DRY

        # Recompute RH with corrected ES
        if E_val is not None and ES > 0:
            rh_corr = _clamp_rh(100.0 * E_val / ES)
            RH = _wrap(rh_corr, "percent", ureg)

    # Volumetric heat capacity [J m-3 K-1]
    RHO_CP = None
    if TA_K and RHO_D is not None:
        cpd = 1005.0 + ((TA_K - 273.15 + 23.12) ** 2) / 3364.0
        RH_pct = _mag(RH, "percent")
        if RH_pct is None and ES is not None and E is not None:
            E_val = _mag(E, "Pa")
            if E_val is not None and ES > 0:
                RH_pct = _clamp_rh(100.0 * E_val / ES)
        # Dry air: rho*cp of dry air (flux_params.f90:323-326).
        if not dry_air and RH_pct is not None and RHO_W is not None:
            cpv = (1859.0 + 0.13 * RH_pct
                   + (0.193 + 5.6e-3 * RH_pct) * (TA_K - 273.15)
                   + (1e-3 + 5e-5 * RH_pct) * ((TA_K - 273.15) ** 2))
            RHO_CP = cpv * _mag(RHO_W, "kg/m^3") + cpd * _mag(RHO_D, "kg/m^3")
        else:
            RHO_CP = cpd * _mag(RHO_D, "kg/m^3")

    # Latent heat of vaporization [J/kg]
    LAMBDA = (3147.5 - 2.37 * TA_K) * 1e3 if TA_K else None

    # Water vapor mass mixing ratio [kg/kg]
    SIGMA = (RHO_W / RHO_D) if (RHO_W is not None and RHO_D is not None) else None

    # Specific heat capacity of moist air at constant pressure [J/kg/K].
    # Equivalent to EP's ``RhoCp / RHO%a`` (write_out_fluxnet_fcc.f90:169).
    AIR_CP = None
    if RHO_CP is not None and RHO_AIR is not None and RHO_AIR > 0:
        AIR_CP = RHO_CP / RHO_AIR

    # ---- Open-path analysers: the forms a molar density implies ----
    # An open-path analyser reports molar densities only. With the
    # ambient molar volume known, the mole fraction is chi = d * VA and
    # the dry mixing ratio r = chi / (1 - chi_h2o), the H2O of the same
    # analyser first (EddyPro molefractions_and_mixingratios.f90). The
    # td entries are (re)written so a form derived here reaches the output.
    VA_val = _mag(VA, "m^3/mol")
    if VA_val is not None and VA_val > 0:
        for forms in gas_stats.values():
            if "MD" in forms and "MF" not in forms:
                forms["MF"] = forms["MD"] * VA_val
        for (species, inst_handle), forms in gas_stats.items():
            if "MF" not in forms or "MR" in forms:
                continue
            if species == "H2O":
                chi_h2o = forms["MF"]
            else:
                own_h2o = gas_stats.get(("H2O", inst_handle)) or {}
                chi_h2o = own_h2o.get("MF", H2O_MF)
            if chi_h2o is not None and chi_h2o < 1.0:
                forms["MR"] = forms["MF"] / (1.0 - chi_h2o)
    for (species, inst_handle), forms in gas_stats.items():
        suffix = f"@{inst_handle}" if inst_handle else ""
        if "MF" in forms:
            td[f"{species}_MOLE_FRACTION{suffix}"] = _wrap(forms["MF"], "mol/mol", ureg)
        if "MR" in forms:
            td[f"{species}_MIXING_RATIO{suffix}"] = _wrap(forms["MR"], "mol/mol", ureg)

    # ---- Store resolved values in td ----
    # Keys use bare names (TA, PA, RH, …). The output writes TA, PA and RH as
    # TA_USED / PA_USED / RH_USED -- the values used, biomet or EC-derived --
    # and keeps the bare names for the EC system's own measured means.

    if TA is not None:
        td["TA"] = _wrap(TA, "K", ureg)
        # Text, not a quantity: the output's TA_USED_SOURCE.
        td["TA_SOURCE"] = ta_source
    if PA is not None:
        td["PA"] = _wrap(PA, "Pa", ureg)
    if PD is not None:
        td["PD"] = PD
    # Derive RH from E and ES if not available from biomet/sensors
    if RH is None and E is not None and ES is not None:
        E_pa = _mag(E, "Pa")
        if E_pa is not None and ES > 0:
            RH = _wrap(_clamp_rh(100.0 * E_pa / ES), "percent", ureg)
    if RH is not None:
        td["RH"] = _wrap(RH, "percent", ureg)
    if E is not None:
        td["E"] = _wrap(E, "Pa", ureg)
    if ES is not None:
        td["ES"] = _wrap(ES, "Pa", ureg)
    if VA is not None:
        td["VA"] = _wrap(VA, "m^3/mol", ureg)
    if VD is not None:
        td["VD"] = _wrap(VD, "m^3/mol", ureg)
    if RHO_WET is not None:
        td["RHO_WET"] = _wrap(RHO_WET, "mol/m^3", ureg)
    if RHO_DRY is not None:
        td["RHO_DRY"] = _wrap(RHO_DRY, "mol/m^3", ureg)
    if RHO_W is not None:
        td["RHO_W"] = _wrap(RHO_W, "kg/m^3", ureg)
    if RHO_D is not None:
        td["RHO_D"] = _wrap(RHO_D, "kg/m^3", ureg)
        if dry_air:
            # Text, not a quantity: the output's AIR_DENSITY_ASSUMPTION,
            # written only where the densities are dry air's.
            td["AIR_DENSITY_ASSUMPTION"] = AIR_DENSITY_DRY_AIR
    if RHO_AIR is not None:
        td["RHO_AIR"] = _wrap(RHO_AIR, "kg/m^3", ureg)
    if RHO_CP is not None:
        td["RHO_CP"] = _wrap(RHO_CP, "J/m^3/K", ureg)
    if LAMBDA is not None:
        td["LAMBDA"] = _wrap(LAMBDA, "J/kg", ureg)
    if Q is not None:
        td["Q"] = _wrap(Q, "dimensionless", ureg)
    if SIGMA is not None:
        td["SIGMA"] = _wrap(SIGMA, "dimensionless", ureg)
    if AIR_CP is not None:
        td["AIR_CP"] = _wrap(AIR_CP, "J/kg/K", ureg)

    if td:
        res.td = td

    return cfg, md, res
