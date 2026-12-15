"""Gas-analyser calibration curves: absorptance <-> gas density.

An NDIR analyser does not measure concentration. It measures *absorptance* --
the fraction of infrared power the gas removes over the optical path -- and
converts it to a density or a mole fraction through a calibration curve that
is fitted per production unit. The curve is strongly nonlinear, and that
nonlinearity is the entire subject of Fratini et al. (2014, Biogeosciences
11, 1037-1051): a bias in absorptance shifts the operating point along a
curved function, so it changes not only the mean concentration but the
*sensitivity* to small fluctuations, and therefore the flux.

This module is the optics. It knows how to go from a reported gas density to
the absorptance that produced it and back, and how steep the curve is at a
given point. It knows nothing about drift, anchors or time; that is
``fluxit.drift``.

The curve
---------
LI-COR analysers (LI-6262, LI-7000, LI-7200, LI-7500 and their variants)
publish, per serial number, a polynomial through the origin

    rho / Pe = A x + B x^2 + C x^3 + D x^4 + E x^5,     x = a / Pe

where ``a`` is absorptance (dimensionless, 0-1), ``rho`` the gas molar
density in mmol m^-3 and ``Pe`` the *equivalent* pressure in kPa. Equivalent
pressure accounts for the fact that water vapour broadens absorption lines
more than dry air does:

    Pe = P (1 + (psi_w - 1) chi_w)

with ``chi_w`` the water vapour mole fraction and ``psi_w`` a per-model
foreign-gas broadening coefficient -- 1.1 to 1.6 across models. It is the
``(Band (A ...))`` entry of a LI-COR ``co2app.conf``; 1.15 on the LI-7200
unit this was developed against, which is the 0.15 EddyPro hard-codes.
The water band is not broadened by water in this treatment, so H2O curves
take ``Pe = P``.

Nothing here is LI-COR-specific except the parser and the defaults: a curve
is a polynomial through the origin of whatever order the coefficients give,
and any analyser whose vendor publishes one can be declared.

Inversion
---------
Going from density to absorptance means inverting the polynomial. No closed
form exists past the quartic and none is wanted: the curve is monotone over
every physically reachable absorptance, so vectorised Newton from the
linear-term guess converges in a handful of iterations to machine precision.
``CalibrationCurve.absorptance`` does that and round-trips to ~1e-13 mmol
m^-3 on densities of order 1000. The domain is checked rather than assumed:
a curve that is not monotone where it will be evaluated is refused at
construction, because a silently non-monotone inverse would return a
plausible wrong answer.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Sequence

import numpy as np

from fluxit.refusal import Refusal

logger = logging.getLogger("fluxit")

#: Absorptance is a fraction of absorbed power. Beyond this the curve fits are
#: extrapolation, and the physical range of any EC gas is far below it.
MAX_ABSORPTANCE = 0.9

#: Water vapour foreign-gas broadening coefficient when a curve does not
#: declare one. The LI-COR ``(Band (A ...))`` value; 1.15 on every LI-7200
#: and LI-7500 config inspected so far.
DEFAULT_BAND_BROADENING = 1.15

#: ``[calibration.<handle>] density_units`` and ``pressure_units``, lower
#: case, to the factor that takes the curve's density to mol m-3 and its
#: pressure to Pa. Unset is the LI-COR convention (mmol m-3, kPa). The
#: metadata gate refuses any other spelling (fluxit-286). Each factor is
#: the one pint gives (``tests/test_unit_validation.py``); ``hPa`` and
#: ``mbar`` are the same unit (fluxit-288).
DENSITY_UNITS = {"mmol/m3": 1.0e-3, "mmol m-3": 1.0e-3, "mmol/m^3": 1.0e-3,
                 "mmol m^-3": 1.0e-3,
                 "mol/m3": 1.0, "mol m-3": 1.0, "mol/m^3": 1.0, "mol m^-3": 1.0}
PRESSURE_UNITS = {"kpa": 1.0e3, "hpa": 1.0e2, "mbar": 1.0e2, "pa": 1.0}


class CalibrationError(Refusal, ValueError):
    """A calibration curve is missing, malformed or not usable where needed."""


@dataclass(frozen=True)
class CalibrationCurve:
    """One gas, one analyser unit: the polynomial and how to read it.

    ``coefficients`` are ordered from the linear term up, as vendors publish
    them (A, B, C, ...); the constant term is zero by construction, because
    zero absorptance is zero gas.

    ``density_scale`` is how many of the curve's density units make one
    mol m^-3, and ``pressure_scale`` how many of its pressure units make one
    Pa. The LI-COR convention -- mmol m^-3 and kPa -- is the default, so a
    vendor who publishes in mol m^-3 and Pa is a declaration, not a patch.
    """

    gas: str
    coefficients: tuple[float, ...]
    band_broadening: float = DEFAULT_BAND_BROADENING
    broadened: bool = True
    density_scale: float = 1.0e-3          # mmol m^-3 -> mol m^-3
    pressure_scale: float = 1.0e3          # kPa -> Pa
    serial_number: str = ""
    source: str = ""
    max_absorptance: float = MAX_ABSORPTANCE
    _domain: float = field(default=0.0, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.coefficients:
            raise CalibrationError(
                f"calibration curve for {self.gas} has no coefficients")
        if self.coefficients[0] <= 0.0:
            raise CalibrationError(
                f"calibration curve for {self.gas} has a non-positive linear "
                f"coefficient ({self.coefficients[0]!r}); the curve must "
                "increase with absorptance")
        if not np.isfinite(self.coefficients).all():
            raise CalibrationError(
                f"calibration curve for {self.gas} has non-finite coefficients")
        if self.band_broadening <= 0.0:
            raise CalibrationError(
                f"band broadening coefficient for {self.gas} must be positive, "
                f"got {self.band_broadening!r}")
        object.__setattr__(self, "_domain", self._monotone_domain())

    # ---------------------------------------------------------------- shape
    def _monotone_domain(self) -> float:
        """Largest ``x = a/Pe`` up to which the polynomial is strictly
        increasing. Evaluated, not assumed: high-order fits turn over, and
        the LI-7200 CO2 curve's E term is negative."""
        # Pe is at least ~50 kPa anywhere an EC tower stands, so x = a/Pe
        # never exceeds max_absorptance / 50 kPa, expressed in whatever
        # pressure unit the curve's coefficients were fitted in.
        x_hi = self.max_absorptance * self.pressure_scale / 50_000.0
        xs = np.linspace(0.0, x_hi, 20001)[1:]
        slope = self._dpoly(xs)
        bad = np.flatnonzero(slope <= 0.0)
        if bad.size == 0:
            return float(x_hi)
        first = float(xs[bad[0]])
        if first < x_hi * 0.05:
            raise CalibrationError(
                f"calibration curve for {self.gas} stops increasing at "
                f"a/Pe = {first:.4g}, far inside the range it must cover; "
                "the coefficients or their units are wrong")
        return first

    # ------------------------------------------------------------ evaluation
    def _poly(self, x: np.ndarray | float) -> np.ndarray:
        out = np.zeros_like(np.asarray(x, dtype=float))
        for c in reversed(self.coefficients):
            out = (out + c) * x
        return out

    def _dpoly(self, x: np.ndarray | float) -> np.ndarray:
        out = np.zeros_like(np.asarray(x, dtype=float))
        for i in range(len(self.coefficients) - 1, -1, -1):
            out = out * x + self.coefficients[i] * (i + 1)
        return out

    def equivalent_pressure(self, pressure: np.ndarray | float,
                            h2o_mole_fraction: np.ndarray | float | None
                            ) -> np.ndarray:
        """Pe in Pa, from pressure in Pa and the H2O mole fraction in mol/mol.

        A curve that is not broadened (every H2O curve) returns the pressure
        unchanged. A broadened curve given no water returns the pressure
        unchanged too, and the caller is expected to have said so: ignoring
        broadening is a ~0.5 % error in Pe at 3 % water, not a fatal one."""
        p = np.asarray(pressure, dtype=float)
        if not self.broadened or h2o_mole_fraction is None:
            return p
        chi = np.asarray(h2o_mole_fraction, dtype=float)
        return p * (1.0 + (self.band_broadening - 1.0) * np.nan_to_num(chi))

    def density(self, absorptance: np.ndarray | float,
                equivalent_pressure: np.ndarray | float) -> np.ndarray:
        """Gas molar density in mol m^-3 from absorptance and Pe in Pa."""
        pe = np.asarray(equivalent_pressure, dtype=float) / self.pressure_scale
        a = np.asarray(absorptance, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return self._poly(a / pe) * pe * self.density_scale

    def absorptance(self, density: np.ndarray | float,
                    equivalent_pressure: np.ndarray | float) -> np.ndarray:
        """Absorptance from gas molar density in mol m^-3 and Pe in Pa.

        Vectorised Newton on the polynomial. Values outside the monotone
        domain, and non-finite inputs, come back as NaN rather than as a
        converged-looking wrong root."""
        pe = np.asarray(equivalent_pressure, dtype=float) / self.pressure_scale
        rho = np.asarray(density, dtype=float) / self.density_scale
        with np.errstate(invalid="ignore", divide="ignore"):
            y = rho / pe
        ok = np.isfinite(y) & (y >= 0.0) & np.isfinite(pe) & (pe > 0.0)
        x = np.where(ok, y / self.coefficients[0], np.nan)
        x = np.clip(x, 0.0, self._domain)
        for _ in range(60):
            f = self._poly(x) - y
            d = self._dpoly(x)
            with np.errstate(invalid="ignore", divide="ignore"):
                step = np.where(d > 0.0, f / d, 0.0)
            x_new = np.clip(x - step, 0.0, self._domain)
            if np.all(~np.isfinite(step) | (np.abs(x_new - x) < 1e-18)):
                x = x_new
                break
            x = x_new
        # Reject points the curve cannot actually reach: a density above the
        # monotone domain's image has no absorptance, and returning the
        # domain edge would silently saturate a whole slot.
        with np.errstate(invalid="ignore"):
            resid = np.abs(self._poly(x) - y)
            tol = 1e-9 * np.maximum(np.abs(y), 1.0)
            good = ok & (resid <= tol)
        return np.where(good, x * pe, np.nan)

    def slope(self, absorptance: np.ndarray | float,
              equivalent_pressure: np.ndarray | float) -> np.ndarray:
        """d(density)/d(absorptance) in mol m^-3 per unit absorptance.

        This is the sensitivity whose change with operating point is the
        whole of the Fratini et al. (2014) flux error."""
        pe = np.asarray(equivalent_pressure, dtype=float) / self.pressure_scale
        a = np.asarray(absorptance, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return self._dpoly(a / pe) * self.density_scale

    # ------------------------------------------------------------- reporting
    def describe(self) -> str:
        order = len(self.coefficients)
        sn = f" s/n {self.serial_number}" if self.serial_number else ""
        band = (f", band {self.band_broadening:g}" if self.broadened
                else ", not broadened")
        return (f"{self.gas}{sn}: order-{order} polynomial{band}"
                f" [{self.source or 'declared'}]")


# ---------------------------------------------------------------------------
# LI-COR ``co2app.conf`` -- the coefficients ship inside every .ghg archive
# ---------------------------------------------------------------------------
#
# The file is one long S-expression. The part that matters looks like
#
#   (Coef(Current(SerialNo 72H-0638)(Band (A 1.15))
#     (CO2 (A 9.96994e+01)(B 2.29587e+04)(C 4.13223e+06)(D 8.35128e+07)
#          (E -1.82959e+10)(XS 0.00055)(Z 7.310e-06)...)
#     (H2O (A 5.71765e+03)(B 4.58704e+06)(C -1.09117e+08)...)))
#
# Only A..E of each gas block are curve coefficients, in order. XS, Z and the
# SD* terms are cross-sensitivity, zero-drift and span-drift parameters that
# the instrument has already applied to what it reported; they are not part
# of the calibration polynomial and are deliberately ignored here.

_CURVE_KEYS = ("A", "B", "C", "D", "E", "F", "G")

_LICOR_GAS_SECTIONS = {"CO2": "CO2", "H2O": "H2O", "CH4": "CH4"}


def _balanced_block(text: str, start: int) -> str:
    """The S-expression beginning at ``text[start] == '('``, with its parens
    balanced. Returns '' if the parentheses never close."""
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return ""


def _find_block(text: str, name: str) -> str:
    """The block ``(name ...)`` -- the first one, at any depth."""
    for m in re.finditer(r"\(\s*" + re.escape(name) + r"\b", text):
        block = _balanced_block(text, m.start())
        if block:
            return block
    return ""


def _scalar_entries(block: str) -> Dict[str, str]:
    """``(A 1.15)(B 2.3)`` -> {'A': '1.15', 'B': '2.3'}, leaf entries only."""
    return {m.group(1): m.group(2).strip() for m in
            re.finditer(r"\(\s*([A-Za-z][A-Za-z0-9_]*)\s+([^()]*?)\s*\)", block)}


def parse_licor_config(text: str) -> Dict[str, Any]:
    """Pull the calibration coefficients and the dated calibration state out
    of a LI-COR ``co2app.conf``.

    Returns ``{"serial_number": str, "band_broadening": float,
    "curves": {gas: [coeffs]}, "calibrations": {key: {...}}}``. Everything is
    optional: a config without a ``Coef`` block yields empty ``curves``
    rather than an exception, because the same parser is used to harvest
    calibration *dates* from configs that do not carry coefficients.
    """
    out: Dict[str, Any] = {"serial_number": "", "band_broadening": None,
                           "curves": {}, "calibrations": {}}

    coef = _find_block(text, "Coef")
    current = _find_block(coef, "Current") if coef else ""
    if current:
        sn = re.search(r"\(\s*SerialNo\s+([^()]*?)\s*\)", current)
        if sn:
            out["serial_number"] = sn.group(1).strip()
        band = _find_block(current, "Band")
        if band:
            entries = _scalar_entries(band)
            if "A" in entries:
                try:
                    out["band_broadening"] = float(entries["A"])
                except ValueError:
                    pass
        for gas, section in _LICOR_GAS_SECTIONS.items():
            block = _find_block(current, section)
            if not block:
                continue
            entries = _scalar_entries(block)
            coeffs: list[float] = []
            for key in _CURVE_KEYS:
                if key not in entries:
                    break
                try:
                    coeffs.append(float(entries[key]))
                except ValueError:
                    break
            if coeffs:
                out["curves"][gas] = coeffs

    calib = _find_block(text, "Calibrate")
    if calib:
        for m in re.finditer(r"\(\s*(Zero|Span|Span2|MaxRef)([A-Z0-9]*)\s*\(", calib):
            block = _balanced_block(calib, m.start())
            if not block:
                continue
            name = m.group(1) + m.group(2)
            entries = _scalar_entries(block)
            entry: Dict[str, Any] = {}
            for k, v in entries.items():
                if k == "Date":
                    entry["date"] = v
                else:
                    try:
                        entry[k.lower()] = float(v)
                    except ValueError:
                        entry[k.lower()] = v
            out["calibrations"][name] = entry
    return out


def curves_from_licor_config(text: str, *, source: str = "co2app.conf",
                             gases: Iterable[str] | None = None
                             ) -> Dict[str, CalibrationCurve]:
    """Build ``CalibrationCurve`` objects straight from a ``co2app.conf``."""
    parsed = parse_licor_config(text)
    band = parsed["band_broadening"] or DEFAULT_BAND_BROADENING
    wanted = {g.upper() for g in gases} if gases else None
    out: Dict[str, CalibrationCurve] = {}
    for gas, coeffs in parsed["curves"].items():
        if wanted is not None and gas not in wanted:
            continue
        out[gas] = CalibrationCurve(
            gas=gas,
            coefficients=tuple(coeffs),
            band_broadening=band,
            # Water does not broaden its own band in the LI-COR treatment.
            broadened=(gas != "H2O"),
            serial_number=parsed["serial_number"],
            source=source,
        )
    return out


# ---------------------------------------------------------------------------
# Metadata declaration
# ---------------------------------------------------------------------------

def _floats(value: Any) -> tuple[float, ...]:
    if isinstance(value, (list, tuple)):
        items: Sequence[Any] = value
    else:
        items = re.split(r"[,\s]+", str(value).strip())
    out = []
    for item in items:
        item = str(item).strip()
        if not item:
            continue
        try:
            out.append(float(item))
        except ValueError as exc:
            raise CalibrationError(
                f"calibration coefficient {item!r} is not a number") from exc
    return tuple(out)


def curves_from_metadata(md: Dict[str, Any], inst_handle: str
                         ) -> Dict[str, CalibrationCurve]:
    """Read ``[calibration.<handle>]`` out of the resolved metadata.

    ::

        [calibration.B]
        serial_number   = 72H-0638
        band_broadening = 1.15
        CO2 = 9.96994e+01, 2.29587e+04, 4.13223e+06, 8.35128e+07, -1.82959e+10
        H2O = 5.71765e+03, 4.58704e+06, -1.09117e+08

    Keys that are not a declared species name are ignored, so the block can
    also carry provenance (``source``, ``calibrated_on``) without a schema.
    """
    block = md.get(f"calibration.{inst_handle}")
    if not isinstance(block, dict) or not block:
        return {}

    from fluxit.species import species_names

    known = {s.upper() for s in species_names()}
    from fluxit.steps.raw.correct_concentration_drift import DRIFT_METADATA_KEYS

    # the drift's anchors and interpolation share the section (fluxit-121)
    reserved = {"serial_number", "band_broadening", "source", "calibrated_on",
                "density_units", "pressure_units", "broadened",
                *DRIFT_METADATA_KEYS.values()}
    band = DEFAULT_BAND_BROADENING
    if block.get("band_broadening") not in (None, ""):
        try:
            band = float(block["band_broadening"])
        except (TypeError, ValueError) as exc:
            raise CalibrationError(
                f"[calibration.{inst_handle}] band_broadening "
                f"{block['band_broadening']!r} is not a number") from exc

    density_scale = DENSITY_UNITS.get(
        str(block.get("density_units") or "").strip().lower(), 1.0e-3)
    pressure_scale = PRESSURE_UNITS.get(
        str(block.get("pressure_units") or "").strip().lower(), 1.0e3)

    out: Dict[str, CalibrationCurve] = {}
    for key, value in block.items():
        name = str(key).strip()
        if name in reserved or name.lower() in reserved:
            continue
        gas = name.upper()
        if gas not in known:
            logger.warning(
                "[calibration.%s] key '%s' is not a declared species; ignored. "
                "Declare it in species.ini if it is a gas.", inst_handle, name)
            continue
        coeffs = _floats(value)
        if not coeffs:
            continue
        broadened = gas != "H2O"
        if str(block.get("broadened") or "").strip().lower() in {"false", "no", "0"}:
            broadened = False
        out[gas] = CalibrationCurve(
            gas=gas,
            coefficients=coeffs,
            band_broadening=band,
            broadened=broadened,
            density_scale=density_scale,
            pressure_scale=pressure_scale,
            serial_number=str(block.get("serial_number") or "").strip(),
            source=str(block.get("source") or f"metadata [calibration.{inst_handle}]"),
        )
    return out
