"""Concentration-drift anchors: where the truth is known, and what happens
between those points.

Fratini et al. (2014) splits into two halves that have nothing to do with
each other. ``fluxit.calibration`` is the optics -- the analyser's curve, and
how an absorptance offset turns into a concentration error. This module is
the *bias model*: given a handful of moments when the true concentration was
known, what was the absorptance offset ``a0`` at every other moment?

EddyPro fuses the two, which is why adding a drift model there means editing
the correction. Here an anchor is a fact about the instrument and a model is
an opinion about what it did in between, and the two are separately
replaceable.

Anchors
-------
An anchor says: *at time t, the analyser read X while the truth was Y*. Three
ways to get one, in rising order of how much they ask of the operator:

1. **A calibration-check file.** A CSV, one row per gas per check::

       timestamp,gas,measured,reference,units,cleaning
       2023-12-06 17:16,CO2,466.7,400.0,umol/mol,1
       2024-01-15 10:00,CO2,470.2,400.0,umol/mol,0
       2024-01-15 10:00,H2O,14.9,11.18,mmol/mol,0

   Optional columns: ``residual`` (what the analyser read *after* cleaning),
   ``temperature`` (K or degC) and ``pressure`` (Pa or kPa) at the check,
   ``h2o`` (mmol/mol, default 0 for dry span gas), ``proxy``, ``note``.

   ``cleaning = 1`` says the optics were cleaned straight after the check, so
   the bias returns to zero (or to ``residual``, if the post-clean check was
   also recorded) and starts accumulating again. That is what makes the
   sawtooth in the paper's field experiment representable at all.

2. **A reference series** -- a parallel stable analyser, a profile system, a
   model, a background record. Any column FluxIT already has, EC or biomet.
   See ``smooth_days`` below: a reference series must be *low-passed* before
   it is believed, or the correction eats the ecosystem signal it is supposed
   to preserve.

3. **The instrument's own record.** LI-COR analysers stamp every zero and
   span with a date inside ``co2app.conf``, which travels in every ``.ghg``
   archive. Those give the *times* of calibration events for free even when
   the offsets have to be typed; see ``fluxit.calibration.parse_licor_config``.

From an anchor to ``a0``
------------------------
Inverting Eq. (9) of the paper, ``a_m = a0 + (1 - a0) a``:

    a0 = (a_m - a) / (1 - a)

where ``a = F^-1(rho(Y))`` and ``a_m = F^-1(rho(X))`` on the unit's own
calibration curve. Note this is *not* ``a_m - a``, which is what EddyPro
computes (``drift_retrieve_calibration_events.f90``); the two differ by
``a/(1-a)``, about 14 % of ``a0`` at ambient CO2, because ``a_m - a`` holds
``z/z0 = 1`` while the correction that consumes it holds ``z/z0 = 1 - a0``.
``eddypro`` is available as an explicit choice for parity work.

Models
------
What happened between anchors is not knowable, only assumable, so the
assumption is named in the analyser's metadata (``[calibration.<HANDLE>]
drift_model``, beside ``drift_anchors``) rather than built in:

``linear``
    The paper's original: contamination accumulates at a constant rate.
``step``
    The bias appears at the check and is held. The paper's own field data
    argue for this at sites where deposition is episodic ("deviations are
    mostly due to extemporary depositions") rather than continuous.
``nearest``
    Each slot takes the closer anchor. Deliberately crude, and honest about
    it: no interpolation is claimed at all.
``proxy``
    Interpolate on a *contamination proxy* instead of on time -- signal
    strength, AGC, RSSI, reference counts. This is EddyPro's
    ``signal_strength`` generalised: any declared column, any gas.
``continuous``
    No interpolation. A reference series exists throughout and the offset is
    read from it directly, after smoothing.

Every model returns NaN where it has nothing to say, and NaN means *no
correction for this slot*, never a silent zero.
"""
from __future__ import annotations

import csv
import logging
import math
import pathlib
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Sequence

import numpy as np

from fluxit.calibration import CalibrationCurve
from fluxit.refusal import Refusal

logger = logging.getLogger("fluxit")

MODELS = ("linear", "step", "nearest", "proxy", "continuous")

#: How the concentration offset is turned into an absorptance offset.
#: ``exact`` inverts Eq. (9); ``eddypro`` takes the plain difference.
OFFSET_FORMS = ("exact", "eddypro")

#: A reference series is believed only on timescales longer than this, unless
#: the config overrides it. A week separates instrument drift (days to months)
#: from the ecosystem signal (hours to days) with room to spare.
DEFAULT_SMOOTH_DAYS = 7.0


class DriftError(Refusal, ValueError):
    """The drift anchors are missing, malformed or unusable."""


@dataclass(frozen=True)
class Anchor:
    """One moment when the truth was known, for one gas."""

    timestamp: float               # UTC epoch seconds
    gas: str
    absorptance_offset: float      # a0, dimensionless
    measured: float = math.nan     # as declared, mol/mol
    reference: float = math.nan    # as declared, mol/mol
    cleaning: bool = False
    residual: float = math.nan     # a0 immediately after cleaning
    proxy: float = math.nan
    note: str = ""


# ---------------------------------------------------------------------------
# Reading anchors
# ---------------------------------------------------------------------------

_UNIT_TO_MOL_PER_MOL = {
    "mol/mol": 1.0, "mol mol-1": 1.0, "1": 1.0,
    "mmol/mol": 1e-3, "mmol mol-1": 1e-3, "ppt": 1e-3,
    "umol/mol": 1e-6, "umol mol-1": 1e-6, "ppm": 1e-6, "ppmv": 1e-6,
    "nmol/mol": 1e-9, "nmol mol-1": 1e-9, "ppb": 1e-9, "ppbv": 1e-9,
}

_TRUE = {"1", "true", "yes", "y", "t"}


def _unit_factor(unit: str, gas: str) -> float:
    key = str(unit or "").strip().lower().replace("^", "")
    if not key:
        raise DriftError(
            f"drift anchor for {gas} has no units. Declare them "
            f"(one of: {', '.join(sorted(set(_UNIT_TO_MOL_PER_MOL)))}); "
            "guessing from magnitude is how a 400 becomes 400 mol/mol.")
    if key not in _UNIT_TO_MOL_PER_MOL:
        raise DriftError(
            f"drift anchor for {gas} declares unknown units {unit!r}; "
            f"known: {', '.join(sorted(set(_UNIT_TO_MOL_PER_MOL)))}")
    return _UNIT_TO_MOL_PER_MOL[key]


def _parse_timestamp(text: str) -> float:
    import pandas as pd
    ts = pd.to_datetime(str(text).strip(), utc=True, errors="coerce")
    if ts is None or (isinstance(ts, float) and math.isnan(ts)) or pd.isna(ts):
        raise DriftError(f"drift anchor timestamp {text!r} is not a date")
    return float(ts.timestamp())


def _float_or_nan(row: Dict[str, str], key: str) -> float:
    raw = str(row.get(key, "") or "").strip()
    if not raw:
        return math.nan
    try:
        return float(raw)
    except ValueError as exc:
        raise DriftError(f"drift anchor column {key!r} value {raw!r} "
                         "is not a number") from exc


def _h2o_at_check(row: Dict[str, str], path: pathlib.Path, lineno: int) -> float:
    """Water vapour present during the check, mol/mol, from an ``h2o`` column
    declared in **mmol/mol**.

    It matters because water broadens the absorption lines of the other
    gases, so it sets the equivalent pressure at which the anchor's
    absorptances are evaluated. The default is zero, which is right for the
    usual case -- a calibration check run on dry span gas. A check made
    against ambient air, or against a parallel analyser, is moist and should
    say so: at 20 mmol/mol the equivalent pressure moves 0.3 %, which moves
    ``a0`` by about the same.

    Declared in mmol/mol because that is the only unit water vapour mole
    fraction is quoted in for this instrument class, and because the two
    plausible units are three orders of magnitude apart -- so the magnitude
    guard below can tell them apart rather than silently accepting either.
    """
    raw = str(row.get("h2o", "") or "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError as exc:
        raise DriftError(f"{path}:{lineno}: h2o value {raw!r} is not a "
                         "number") from exc
    if value < 0.0:
        raise DriftError(f"{path}:{lineno}: h2o is negative ({value})")
    if value > 100.0:
        raise DriftError(
            f"{path}:{lineno}: h2o = {value} mmol/mol is above anything a "
            "measurement cell holds; the column is mmol/mol")
    if 0.0 < value < 0.2:
        logger.warning(
            "%s:%d: h2o = %g mmol/mol is very dry for a check made in air. "
            "The column is mmol/mol, not mol/mol.", path, lineno, value)
    return value * 1e-3


def read_anchor_file(path: str | pathlib.Path) -> list[dict[str, Any]]:
    """Parse the calibration-check CSV into raw rows, units still declared.

    Kept separate from ``absorptance_offset`` so the file can be validated
    (and reported to the UI) without a calibration curve in hand.
    """
    p = pathlib.Path(path)
    if not p.exists():
        raise DriftError(f"drift anchor file not found: {p}")
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise DriftError(f"drift anchor file {p} has no header")
        have = {str(f or "").strip().lower() for f in reader.fieldnames}
        missing = {"timestamp", "gas"} - have
        if missing:
            raise DriftError(
                f"drift anchor file {p} is missing column(s) "
                f"{', '.join(sorted(missing))}; found {sorted(have)}")
        if not ({"measured", "reference"} <= have or {"offset", "reference"} <= have):
            raise DriftError(
                f"drift anchor file {p} must carry either "
                "'measured' and 'reference', or 'offset' and 'reference'")
        for lineno, raw in enumerate(reader, start=2):
            row = {str(k or "").strip().lower(): v for k, v in raw.items()}
            if not any(str(v or "").strip() for v in row.values()):
                continue
            gas = str(row.get("gas", "") or "").strip().upper()
            if not gas:
                raise DriftError(f"{p}:{lineno}: anchor has no gas")
            try:
                factor = _unit_factor(row.get("units", ""), gas)
                reference = _float_or_nan(row, "reference") * factor
                if "measured" in row and str(row.get("measured") or "").strip():
                    measured = _float_or_nan(row, "measured") * factor
                else:
                    measured = reference + _float_or_nan(row, "offset") * factor
                residual = _float_or_nan(row, "residual")
                rows.append({
                    "timestamp": _parse_timestamp(row["timestamp"]),
                    "gas": gas,
                    "measured": measured,
                    "reference": reference,
                    "residual": (residual * factor if not math.isnan(residual)
                                 else math.nan),
                    "cleaning": str(row.get("cleaning", "") or "").strip().lower()
                    in _TRUE,
                    "temperature": _float_or_nan(row, "temperature"),
                    "pressure": _float_or_nan(row, "pressure"),
                    "h2o": _h2o_at_check(row, p, lineno),
                    "proxy": _float_or_nan(row, "proxy"),
                    "note": str(row.get("note", "") or "").strip(),
                })
            except DriftError as exc:
                raise DriftError(f"{p}:{lineno}: {exc}") from None
    if not rows:
        raise DriftError(f"drift anchor file {p} has no rows")
    rows.sort(key=lambda r: (r["gas"], r["timestamp"]))
    return rows


# ---------------------------------------------------------------------------
# Concentration offset -> absorptance offset
# ---------------------------------------------------------------------------

def absorptance_offset(curve: CalibrationCurve, measured: float,
                       reference: float, *, temperature: float,
                       pressure: float, h2o_mole_fraction: float = 0.0,
                       form: str = "exact") -> float:
    """``a0`` from a measured/true concentration pair, on this unit's curve.

    ``measured`` and ``reference`` are mole fractions (mol/mol) of the gas in
    the cell, ``temperature`` in K, ``pressure`` in Pa. See the module
    docstring for why ``exact`` is not ``eddypro``.
    """
    if form not in OFFSET_FORMS:
        raise DriftError(f"unknown offset form {form!r}; "
                         f"choose from {', '.join(OFFSET_FORMS)}")
    if not (np.isfinite(measured) and np.isfinite(reference)):
        return math.nan
    if not (np.isfinite(temperature) and temperature > 0
            and np.isfinite(pressure) and pressure > 0):
        return math.nan

    from fluxit.constants import RU

    n_air = pressure / (RU * temperature)            # mol m-3 of air
    pe = float(curve.equivalent_pressure(pressure, h2o_mole_fraction))
    a_meas = float(curve.absorptance(measured * n_air, pe))
    a_true = float(curve.absorptance(reference * n_air, pe))
    if not (np.isfinite(a_meas) and np.isfinite(a_true)):
        return math.nan
    if form == "eddypro":
        return a_meas - a_true
    if a_true >= 1.0:
        return math.nan
    return (a_meas - a_true) / (1.0 - a_true)


def build_anchors(rows: Iterable[dict[str, Any]],
                  curves: Dict[str, CalibrationCurve], *,
                  default_temperature: float, default_pressure: float,
                  form: str = "exact") -> Dict[str, list[Anchor]]:
    """Turn parsed rows into ``a0`` anchors, per gas, sorted in time."""
    out: Dict[str, list[Anchor]] = {}
    for row in rows:
        gas = row["gas"]
        curve = curves.get(gas)
        if curve is None:
            logger.warning(
                "drift anchor at %s names gas %s, which has no calibration "
                "curve on this analyser; the anchor is ignored.",
                row["timestamp"], gas)
            continue
        temperature = row.get("temperature")
        if temperature is None or math.isnan(temperature):
            temperature = default_temperature
        elif temperature < 150.0:                    # plainly degrees Celsius
            temperature = temperature + 273.15
        pressure = row.get("pressure")
        if pressure is None or math.isnan(pressure):
            pressure = default_pressure
        elif pressure < 2000.0:                      # plainly kPa
            pressure = pressure * 1e3

        h2o = float(row.get("h2o") or 0.0)
        a0 = absorptance_offset(
            curve, row["measured"], row["reference"],
            temperature=temperature, pressure=pressure,
            h2o_mole_fraction=h2o, form=form)
        residual = math.nan
        if row.get("cleaning"):
            residual = 0.0
            if not math.isnan(row.get("residual", math.nan)):
                residual = absorptance_offset(
                    curve, row["residual"], row["reference"],
                    temperature=temperature, pressure=pressure,
                    h2o_mole_fraction=h2o, form=form)
        out.setdefault(gas, []).append(Anchor(
            timestamp=row["timestamp"], gas=gas, absorptance_offset=a0,
            measured=row["measured"], reference=row["reference"],
            cleaning=bool(row.get("cleaning")), residual=residual,
            proxy=row.get("proxy", math.nan), note=row.get("note", "")))
    for gas in out:
        out[gas].sort(key=lambda a: a.timestamp)
    return out


# ---------------------------------------------------------------------------
# The models: a0 at an arbitrary time
# ---------------------------------------------------------------------------

def _bracket(anchors: Sequence[Anchor], t: float) -> tuple[Anchor | None, Anchor | None]:
    """The anchors immediately at-or-before and after ``t``."""
    before = after = None
    for anchor in anchors:
        if anchor.timestamp <= t:
            before = anchor
        else:
            after = anchor
            break
    return before, after


def _value_after(anchor: Anchor) -> float:
    """``a0`` immediately *after* an anchor: a cleaning resets it."""
    if anchor.cleaning:
        return 0.0 if math.isnan(anchor.residual) else anchor.residual
    return anchor.absorptance_offset


def offset_at(anchors: Sequence[Anchor], t: float, *, model: str = "linear",
              proxy: float = math.nan, extrapolate: str = "hold",
              max_extrapolation_days: float = 30.0) -> float:
    """``a0`` at time ``t`` under the named model. NaN means *do not correct*.

    ``proxy`` is the contamination proxy for this slot, needed only by the
    ``proxy`` model.
    """
    if model not in MODELS:
        raise DriftError(f"unknown drift model {model!r}; "
                         f"choose from {', '.join(MODELS)}")
    if not anchors:
        return math.nan

    before, after = _bracket(anchors, t)

    # Outside the anchored span.
    if before is None or after is None:
        edge = before or after
        if extrapolate in {"none", "off"} or edge is None:
            return math.nan
        gap_days = abs(t - edge.timestamp) / 86400.0
        if gap_days > max_extrapolation_days:
            return math.nan
        # Before the first anchor the bias is the one that had accumulated by
        # it; after the last, the one it left behind.
        return (edge.absorptance_offset if after is not None
                else _value_after(edge))

    v0, v1 = _value_after(before), after.absorptance_offset
    if not (np.isfinite(v0) and np.isfinite(v1)):
        return math.nan

    if model == "step":
        return v0
    if model == "nearest":
        return v0 if (t - before.timestamp) <= (after.timestamp - t) else v1
    if model == "continuous":
        # Anchors are dense; treat them as a series and interpolate linearly.
        model = "linear"
    if model == "proxy":
        p0, p1 = before.proxy, after.proxy
        if not (np.isfinite(p0) and np.isfinite(p1) and np.isfinite(proxy)):
            return math.nan
        if abs(p1 - p0) < 1e-12:
            return v0
        frac = (proxy - p0) / (p1 - p0)
        # A proxy is a noisy stand-in, not a clock: it can wander outside its
        # own endpoints. Clamp rather than extrapolate a contamination state.
        frac = min(max(frac, 0.0), 1.0)
        return v0 + (v1 - v0) * frac

    span = after.timestamp - before.timestamp
    if span <= 0:
        return v0
    return v0 + (v1 - v0) * (t - before.timestamp) / span


# ---------------------------------------------------------------------------
# Continuous references
# ---------------------------------------------------------------------------

def anchors_from_reference(timestamps: np.ndarray, measured: np.ndarray,
                           reference: np.ndarray, gas: str,
                           curve: CalibrationCurve, *,
                           temperature: np.ndarray | float,
                           pressure: np.ndarray | float,
                           smooth_days: float = DEFAULT_SMOOTH_DAYS,
                           form: str = "exact") -> list[Anchor]:
    """Anchors from a continuous reference series.

    The offset is low-passed before it is believed. That is not a refinement,
    it is the point: a drift is slow and an ecosystem is not, so an offset
    followed at slot resolution would subtract the diurnal CO2 cycle as if it
    were dirt on a window. ``smooth_days`` sets where the line is drawn.

    A reference that genuinely resolves the local signal -- a parallel
    analyser on the same tower -- can be given a short window; a background
    record from a database cannot, and ``smooth_days`` is the place that
    distinction gets stated.
    """
    t = np.asarray(timestamps, dtype=float)
    m = np.asarray(measured, dtype=float)
    r = np.asarray(reference, dtype=float)
    if t.size == 0 or t.size != m.size or t.size != r.size:
        raise DriftError("reference series: timestamps, measured and "
                         "reference must be the same non-empty length")
    order = np.argsort(t)
    t, m, r = t[order], m[order], r[order]

    offset = m - r
    good = np.isfinite(offset)
    if not good.any():
        return []

    if smooth_days > 0:
        window = smooth_days * 86400.0
        smoothed = np.full(t.size, np.nan)
        # Centred running mean in real time, so irregular sampling and gaps
        # do not silently change the window.
        lo = np.searchsorted(t, t - window / 2.0, side="left")
        hi = np.searchsorted(t, t + window / 2.0, side="right")
        filled = np.where(good, offset, 0.0)
        csum = np.concatenate(([0.0], np.cumsum(filled)))
        ccnt = np.concatenate(([0], np.cumsum(good.astype(np.int64))))
        n = ccnt[hi] - ccnt[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            smoothed = np.where(n > 0, (csum[hi] - csum[lo]) / np.maximum(n, 1),
                                np.nan)
        offset = smoothed

    temperature = np.broadcast_to(np.asarray(temperature, dtype=float), t.shape)
    pressure = np.broadcast_to(np.asarray(pressure, dtype=float), t.shape)

    out: list[Anchor] = []
    for i in range(t.size):
        if not np.isfinite(offset[i]) or not np.isfinite(r[i]):
            continue
        a0 = absorptance_offset(
            curve, r[i] + offset[i], r[i],
            temperature=float(temperature[i]), pressure=float(pressure[i]),
            form=form)
        if not np.isfinite(a0):
            continue
        out.append(Anchor(timestamp=float(t[i]), gas=gas,
                          absorptance_offset=float(a0),
                          measured=float(r[i] + offset[i]),
                          reference=float(r[i]),
                          note="reference series"))
    return out
