"""Fits on the relations a run's results are judged by.

The energy balance: an ordinary least-squares line of the turbulent fluxes
``H + LE`` on the available energy ``NETRAD - G`` (``NETRAD`` alone when the
output has no soil heat flux), with the energy balance ratio
``sum(H + LE) / sum(NETRAD - G)`` beside it (Wilson et al. 2002).

The light response: daytime NEE on PPFD_IN (SW_IN where the output has no
PPFD_IN), fitted on the half-hours by the rectangular hyperbola (the
default) or the non-rectangular one, with the light bins' box statistics
for a UI to draw (:func:`fit_light_response`, :func:`light_bins`).

Both read a FluxIT output and the ``clean_fluxes`` flag frame beside it, and
take the half-hours a UI's results page plots: a flux is *kept* where its
cleaned value (``flags.csv``'s ``H``, ``LE``, ``NEE``) is finite and *flagged* where
it is also ``<F>_MODER_FLAG`` > 0; a period bounds the half-hours by their
middle, in the output's local standard time (``TIMESTAMP_START``).

Each fit is a function on arrays and an engine command that writes a small
JSON file beside the output::

    python -m fluxit.relations energy-balance --input <output.csv>
        [--start YYYYMMDDHHMM] [--end YYYYMMDDHHMM] [--classes kept,flagged]
        [--flags <flags.csv>] [--output <file.json>]
    python -m fluxit.relations light-response --input <output.csv>
        [the same] [--model rectangular|non_rectangular]
        [--ustar-flags <ustar.csv>] [--bin-width W]

A fit that cannot be made is written too, as ``"fit": false`` with its
``reason``.

References
----------
Falge, E., Baldocchi, D., Olson, R., et al. (2001). Gap filling strategies
for defensible annual sums of net ecosystem exchange. Agricultural and
Forest Meteorology 107, 43-69.
Gilmanov, T. G., Verma, S. B., Sims, P. L., et al. (2003). Gross primary
production and light response parameters of four Southern Plains ecosystems
estimated using long-term CO2-flux tower measurements. Global
Biogeochemical Cycles 17(2), 1071.
Lasslop, G., Reichstein, M., Papale, D., et al. (2010). Separation of net
ecosystem exchange into assimilation and respiration using a light response
curve approach: critical issues and global evaluation. Global Change
Biology 16, 187-208.
Thornley, J. H. M., Johnson, I. R. (1990). Plant and Crop Modelling.
Clarendon Press, Oxford.
Wilson, K., Goldstein, A., Falge, E., et al. (2002). Energy balance closure
at FLUXNET sites. Agricultural and Forest Meteorology 113, 223-243.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from fluxit.clean_fluxes import MISSING_SENTINELS, flags_paths

logger = logging.getLogger(__name__)

ENERGY_BALANCE_SUFFIX = ".energy_balance.json"
LIGHT_RESPONSE_SUFFIX = ".light_response.json"

# The light-response hyperbolas, the rectangular one unless the caller sets
# another (Grey, 27 Nov 22:43: "both of course, and default to rectangular").
LIGHT_RESPONSE_MODELS = ("rectangular", "non_rectangular")
DEFAULT_LIGHT_RESPONSE_MODEL = "rectangular"

# The light bins' width, by the light the fit is on: 100 umol m-2 s-1 of
# PPFD, and the same light as shortwave (about 2 umol J-1, so 50 W m-2).
DEFAULT_BIN_WIDTH = {"PPFD_IN": 100.0, "SW_IN": 50.0}

# Points of the fitted curve written for a UI to draw, 0 to the
# brightest half-hour fitted.
CURVE_POINTS = 101

# Fewest daytime half-hours a light response is fitted on.
MIN_HALF_HOURS_LIGHT_RESPONSE = 20

CLASSES = ("kept", "flagged")
DEFAULT_CLASSES = ("kept", "flagged")

# Fewest half-hours a fit is made on: below it the standard errors of a
# line through a few points say little.
MIN_HALF_HOURS_ENERGY_BALANCE = 10

# The soil heat flux columns the output may carry: the FLUXNET name, a
# positioned one (G_1, G_1_1_1) or one renamed beside the EC system's
# (G_BIOMET). The available energy takes their mean, as a UI draws it.
G_PATTERN = re.compile(r"^G(_\d+)*(_BIOMET)?$")


# ─────────────────────────── reading ──────────────────────────────────────

def _numbers(s: pd.Series) -> np.ndarray:
    """A column as floats with FluxIT's missing-value sentinels as NaN."""
    v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, copy=True)
    v[np.isin(v, MISSING_SENTINELS)] = np.nan
    return v


def _stamps(s: pd.Series) -> pd.Series:
    """``YYYYMMDDHHMM`` stamps as text, whether read as text, int or float."""
    v = pd.to_numeric(s, errors="coerce")
    return v.map(lambda x: "" if pd.isna(x) else f"{int(x):012d}")


def _parse_stamp(text: str | None) -> pd.Timestamp | None:
    if text is None or str(text).strip() == "":
        return None
    return pd.to_datetime(str(text).strip(), format="%Y%m%d%H%M")


def output_units(output_csv) -> dict[str, str]:
    """The output's ``{column: unit}`` where the run wrote its units table,
    else empty."""
    from fluxit.output_units import read_units
    try:
        return read_units(output_csv)
    except (FileNotFoundError, ValueError):
        return {}


def load_selection(output_csv, *, flags_csv=None, ustar_csv=None,
                   start: str | None = None,
                   end: str | None = None,
                   classes: tuple[str, ...] = DEFAULT_CLASSES) -> pd.DataFrame:
    """The half-hours of a run, one row per slot of the flag frame's grid,
    with what the fits read.

    Columns: ``TIMESTAMP_START`` (text), ``inside`` (the half-hour's middle
    within ``start``..``end``, both included, local standard time as
    ``TIMESTAMP_START``), for ``H``, ``LE`` and ``NEE`` the cleaned value
    ``<F>`` and ``<F>_TAKEN`` (the flux in one of ``classes``), and from the
    output ``NETRAD``, ``G`` (the mean of the soil heat flux columns, absent
    when the output has none), ``PPFD_IN``, ``SW_IN`` and ``NIGHT``.
    The frame's ``attrs`` say which columns the output had (``g_columns``).
    ``ustar_csv``, a u* filter's table (``TIMESTAMP_START``,
    ``NEE_USTAR_FLAG``), takes NEE out of the half-hours it flags 1.
    """
    bad = [c for c in classes if c not in CLASSES]
    if bad or not classes:
        raise ValueError(f"classes must be one or more of {', '.join(CLASSES)}; "
                         f"got {', '.join(classes) or 'none'}")
    output_csv = Path(output_csv)
    flags_csv = Path(flags_csv) if flags_csv else flags_paths(output_csv)[0]
    if not flags_csv.exists():
        raise FileNotFoundError(
            f"No clean_fluxes flag frame at {flags_csv}: the selection by "
            "quality class reads it; run clean_fluxes first.")
    out = pd.read_csv(output_csv, low_memory=False)
    flags = pd.read_csv(flags_csv, low_memory=False)
    for name, df in (("output", out), ("flag frame", flags)):
        if "TIMESTAMP_START" not in df.columns:
            raise ValueError(f"The {name} has no TIMESTAMP_START column.")

    sel = pd.DataFrame({"TIMESTAMP_START": _stamps(flags["TIMESTAMP_START"])})
    t0 = pd.to_datetime(sel["TIMESTAMP_START"], format="%Y%m%d%H%M", errors="coerce")
    if "TIMESTAMP_END" in flags.columns:
        t1 = pd.to_datetime(_stamps(flags["TIMESTAMP_END"]), format="%Y%m%d%H%M",
                            errors="coerce")
        middle = t0 + (t1 - t0) / 2
    else:
        middle = t0
    lo, hi = _parse_stamp(start), _parse_stamp(end)
    inside = middle.notna()
    if lo is not None:
        inside &= middle >= lo
    if hi is not None:
        inside &= middle <= hi
    sel["inside"] = inside.to_numpy()

    for f in ("H", "LE", "NEE"):
        if f not in flags.columns:
            sel[f] = np.nan
            sel[f + "_TAKEN"] = False
            continue
        value = _numbers(flags[f])
        moder = (np.nan_to_num(_numbers(flags[f + "_MODER_FLAG"]))
                 if f + "_MODER_FLAG" in flags.columns else np.zeros(len(flags)))
        kept = np.isfinite(value)
        taken = np.zeros(len(flags), dtype=bool)
        if "kept" in classes:
            taken |= kept & (moder <= 0)
        if "flagged" in classes:
            taken |= kept & (moder > 0)
        sel[f] = value
        sel[f + "_TAKEN"] = taken

    if ustar_csv is not None:
        ustar = pd.read_csv(ustar_csv, low_memory=False)
        if not {"TIMESTAMP_START", "NEE_USTAR_FLAG"} <= set(ustar.columns):
            raise ValueError(f"The u* table {ustar_csv} needs TIMESTAMP_START and "
                             "NEE_USTAR_FLAG columns.")
        flagged = pd.Series(_numbers(ustar["NEE_USTAR_FLAG"]) == 1,
                            index=_stamps(ustar["TIMESTAMP_START"]))
        flagged = flagged[~flagged.index.duplicated(keep="first")]
        removed = flagged.reindex(sel["TIMESTAMP_START"]).fillna(False).to_numpy(dtype=bool)
        sel["NEE_TAKEN"] = sel["NEE_TAKEN"].to_numpy() & ~removed

    key = _stamps(out["TIMESTAMP_START"])
    out = out.loc[key != ""].copy()
    out.index = key[key != ""]
    out = out[~out.index.duplicated(keep="first")]
    aligned = out.reindex(sel["TIMESTAMP_START"])
    for c in ("NETRAD", "PPFD_IN", "SW_IN", "NIGHT"):
        sel[c] = _numbers(aligned[c]) if c in aligned.columns else np.nan
    g_columns = [c for c in out.columns if G_PATTERN.match(str(c))]
    if g_columns:
        plates = np.column_stack([_numbers(aligned[c]) for c in g_columns])
        with np.errstate(all="ignore"):
            finite = np.isfinite(plates)
            count = finite.sum(axis=1)
            total = np.where(finite, plates, 0.0).sum(axis=1)
            sel["G"] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    sel.attrs["g_columns"] = g_columns
    sel.attrs["netrad_column"] = "NETRAD" in out.columns
    sel.attrs["output"] = str(output_csv)
    sel.attrs["flags"] = str(flags_csv)
    sel.attrs["ustar_flags"] = str(ustar_csv) if ustar_csv is not None else None
    return sel


# ─────────────────────────── the energy balance ───────────────────────────

def _f(x) -> float | None:
    """A float for JSON: None where not finite."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def fit_energy_balance(available, turbulent, *,
                       min_n: int = MIN_HALF_HOURS_ENERGY_BALANCE) -> dict:
    """Ordinary least squares of ``turbulent`` (H + LE) on ``available``
    (NETRAD - G), over the pairs where both are finite.

    Returns ``fit`` (bool), ``reason`` (None when fitted), ``n``, ``slope``,
    ``intercept``, their standard errors ``slope_se``, ``intercept_se`` (from
    the residual variance with n - 2 degrees of freedom), ``r2`` and the
    energy balance ratio ``ebr`` = sum(turbulent) / sum(available) of the
    same pairs (Wilson et al. 2002).
    """
    x = np.asarray(available, dtype=float)
    y = np.asarray(turbulent, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = int(x.size)
    result = {"fit": False, "reason": None, "n": n, "slope": None,
              "intercept": None, "slope_se": None, "intercept_se": None,
              "r2": None, "ebr": None}
    if n < max(int(min_n), 3):
        result["reason"] = (f"{n} half-hour{'s' if n != 1 else ''} with both the "
                            f"turbulent fluxes and the available energy; the fit "
                            f"needs {max(int(min_n), 3)}")
        return result
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    if not sxx > 0:
        result["reason"] = "the available energy does not vary"
        return result
    slope = float(((x - xm) * (y - ym)).sum()) / sxx
    intercept = float(ym - slope * xm)
    resid = y - (intercept + slope * x)
    ssr = float((resid ** 2).sum())
    sst = float(((y - ym) ** 2).sum())
    s2 = ssr / (n - 2)
    total_x = float(x.sum())
    result.update(
        fit=True, slope=slope, intercept=intercept,
        slope_se=math.sqrt(s2 / sxx),
        intercept_se=math.sqrt(s2 * (1.0 / n + xm ** 2 / sxx)),
        r2=(1.0 - ssr / sst) if sst > 0 else None,
        ebr=(float(y.sum()) / total_x) if total_x != 0 else None,
    )
    return {k: (_f(v) if isinstance(v, float) else v) for k, v in result.items()}


def energy_balance(output_csv, *, flags_csv=None, start: str | None = None,
                   end: str | None = None,
                   classes: tuple[str, ...] = DEFAULT_CLASSES) -> dict:
    """The energy balance fit of a run over the half-hours where H and LE are
    both in ``classes``, inside ``start``..``end`` (see :func:`load_selection`),
    with what it was made on. The dictionary :func:`write_energy_balance`
    writes."""
    sel = load_selection(output_csv, flags_csv=flags_csv, start=start, end=end,
                         classes=classes)
    units = output_units(output_csv)
    g_columns = sel.attrs["g_columns"]
    info = {
        "input": sel.attrs["output"], "flags": sel.attrs["flags"],
        "start": start, "end": end, "classes": list(classes),
        "x": "NETRAD - G" if g_columns else "NETRAD",
        "y": "H + LE",
        "g_columns": g_columns,
        "units": {"x": units.get("NETRAD"), "y": units.get("H")},
    }
    if not sel.attrs["netrad_column"] or not np.isfinite(sel["NETRAD"]).any():
        fit = fit_energy_balance([], [])
        fit["reason"] = "the output has no net radiation"
        return {**info, **fit, "line": None}
    available = sel["NETRAD"].to_numpy()
    if g_columns:
        available = available - sel["G"].to_numpy()
    turbulent = sel["H"].to_numpy() + sel["LE"].to_numpy()
    take = (sel["inside"].to_numpy() & sel["H_TAKEN"].to_numpy()
            & sel["LE_TAKEN"].to_numpy())
    x, y = available[take], turbulent[take]
    fit = fit_energy_balance(x, y)
    line = None
    if fit["fit"]:
        ok = np.isfinite(x) & np.isfinite(y)
        ends = [float(x[ok].min()), float(x[ok].max())]
        line = {"x": ends, "y": [fit["intercept"] + fit["slope"] * v for v in ends]}
    return {**info, **fit, "line": line}


def energy_balance_path(output_csv) -> Path:
    """``<stem>.energy_balance.json`` beside the output ``<stem>.csv``."""
    p = Path(output_csv)
    stem = p.name[:-4] if p.name.lower().endswith(".csv") else p.name
    return p.with_name(stem + ENERGY_BALANCE_SUFFIX)


# ─────────────────────────── the light response ───────────────────────────

def light_gpp(q, alpha: float, beta: float, theta: float = 0.0) -> np.ndarray:
    """The uptake of the light-response hyperbolas at light ``q`` (clipped
    at 0): the non-rectangular hyperbola's smaller root

        GPP = [aQ + b - sqrt((aQ + b)^2 - 4 theta a b Q)] / (2 theta)

    (Thornley & Johnson 1990; Gilmanov et al. 2003), written as the equal
    ``2abQ / (aQ + b + sqrt((aQ + b)^2 - 4 theta a b Q))`` so that it holds
    at ``theta`` = 0, where it is the rectangular hyperbola
    ``abQ / (aQ + b)`` (Michaelis-Menten form; Falge et al. 2001,
    Lasslop et al. 2010). The root is real for 0 <= theta <= 1, since
    (aQ + b)^2 - 4abQ = (aQ - b)^2."""
    q = np.clip(np.asarray(q, dtype=float), 0.0, None)
    p = alpha * beta * q
    s = alpha * q + beta
    disc = np.clip(s * s - 4.0 * theta * p, 0.0, None)
    den = s + np.sqrt(disc)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, 2.0 * p / den, 0.0)


def light_nee(q, alpha: float, beta: float, rd: float, theta: float = 0.0) -> np.ndarray:
    """NEE at light ``q``: daytime respiration less the uptake,
    ``rd - GPP(q)`` (:func:`light_gpp`), negative for uptake as FLUXNET's NEE."""
    return rd - light_gpp(q, alpha, beta, theta)


def _lr_guess(q: np.ndarray, nee: np.ndarray, model: str) -> np.ndarray:
    """A start the solver can walk from: respiration from the dimmest tenth,
    saturation from the brightest, the initial slope from the two."""
    lo = q <= np.percentile(q, 10)
    hi = q >= np.percentile(q, 90)
    rd0 = float(np.median(nee[lo]))
    sat = float(np.median(nee[hi]))
    spread = float(np.std(nee)) or 1.0
    beta0 = max(1.5 * (rd0 - sat), 0.1 * spread)
    alpha0 = beta0 / max(float(np.median(q[q > 0])) if (q > 0).any() else 1.0, 1e-9)
    start = [alpha0, beta0, rd0]
    if model == "non_rectangular":
        start.append(0.5)
    return np.asarray(start, dtype=float)


def fit_light_response(light, nee, *, model: str = "rectangular",
                       min_n: int = 0) -> dict:
    """Least squares of daytime ``nee`` on ``light`` by one of the
    hyperbolas of :func:`light_nee`, over the half-hours (not bins) where
    both are finite.

    ``model``:

    - ``rectangular`` (the default): ``NEE = rd - a b Q / (a Q + b)``, the
      Michaelis-Menten form (Falge et al. 2001; Lasslop et al. 2010 without
      their VPD limit);
    - ``non_rectangular``: ``NEE = rd - [aQ + b - sqrt((aQ + b)^2 - 4 theta
      a b Q)] / (2 theta)`` (Thornley & Johnson 1990; Gilmanov et al. 2003),
      whose curvature ``theta`` goes from the rectangular hyperbola (0) to
      Blackman's two lines (1).

    ``alpha`` is the quantum efficiency (the initial slope, NEE's unit per
    light's), ``beta`` the maximum uptake at light saturation and ``rd`` the
    daytime respiration (NEE's unit). Bounds: ``alpha``, ``beta`` >= 0,
    0 <= ``theta`` <= 1. Standard errors from the Jacobian at the solution,
    ``s^2 (J'J)^-1`` with n - p degrees of freedom; ``converged`` is the
    solver's success with a full-rank Jacobian; ``at_bound`` names the
    parameters the solution rests on a bound of (their errors say little).
    """
    from scipy.optimize import least_squares

    if model not in LIGHT_RESPONSE_MODELS:
        raise ValueError(f"model must be one of {', '.join(LIGHT_RESPONSE_MODELS)}; "
                         f"got {model!r}")
    names = ["alpha", "beta", "rd"] + (["theta"] if model == "non_rectangular" else [])
    q = np.asarray(light, dtype=float)
    y = np.asarray(nee, dtype=float)
    ok = np.isfinite(q) & np.isfinite(y)
    q, y = np.clip(q[ok], 0.0, None), y[ok]
    n = int(q.size)
    need = max(int(min_n or MIN_HALF_HOURS_LIGHT_RESPONSE), len(names) + 1)
    result = {"fit": False, "reason": None, "model": model, "n": n,
              "converged": False, "parameters": dict.fromkeys(names),
              "standard_errors": dict.fromkeys(names), "at_bound": [], "r2": None}
    if n < need:
        result["reason"] = (f"{n} daytime half-hour{'s' if n != 1 else ''} with NEE "
                            f"and light; the fit needs {need}")
        return result
    if not (q > 0).any() or float(np.ptp(q)) == 0.0:
        result["reason"] = "no daytime light varies across the half-hours"
        return result

    def residuals(p):
        theta = p[3] if len(p) == 4 else 0.0
        return light_nee(q, p[0], p[1], p[2], theta) - y

    lower = [0.0, 0.0, -np.inf] + ([0.0] if len(names) == 4 else [])
    upper = [np.inf, np.inf, np.inf] + ([1.0] if len(names) == 4 else [])
    x0 = np.clip(_lr_guess(q, y, model), lower, upper)
    if len(names) == 4:
        x0[3] = min(max(x0[3], 1e-3), 1 - 1e-3)
    sol = least_squares(residuals, x0, bounds=(lower, upper), jac="3-point",
                        x_scale="jac", max_nfev=2000 * len(names))
    params = sol.x
    resid = sol.fun
    ssr = float(resid @ resid)
    sst = float(((y - y.mean()) ** 2).sum())
    jac = sol.jac
    full_rank = bool(np.linalg.matrix_rank(jac) == len(names))
    se = [None] * len(names)
    if full_rank and n > len(names):
        try:
            cov = np.linalg.inv(jac.T @ jac) * ssr / (n - len(names))
            se = [_f(math.sqrt(v)) if v >= 0 else None for v in np.diag(cov)]
        except np.linalg.LinAlgError:
            full_rank = False
    result.update(
        fit=True,
        converged=bool(sol.success) and full_rank and bool(np.isfinite(params).all()),
        parameters={k: _f(v) for k, v in zip(names, params, strict=True)},
        standard_errors=dict(zip(names, se, strict=True)),
        at_bound=[k for k, a in zip(names, sol.active_mask, strict=True) if a != 0],
        r2=_f(1.0 - ssr / sst) if sst > 0 else None,
    )
    if not result["converged"]:
        result["reason"] = (sol.message if not sol.success
                            else "the parameters are not all determined by the data")
    return result


def light_bins(light, nee, width: float) -> list[dict]:
    """Box statistics of ``nee`` in bins of ``light`` ``width`` wide from 0
    (light below 0 counts in the first): per bin with any half-hour its edges
    ``lo``/``hi``, ``n``, the light's median, NEE's ``median``, quartiles
    ``q1``/``q3`` (numpy's linear interpolation) and Tukey's whiskers
    ``whisker_low``/``whisker_high`` (the furthest values within 1.5 IQR of
    the box)."""
    q = np.asarray(light, dtype=float)
    y = np.asarray(nee, dtype=float)
    ok = np.isfinite(q) & np.isfinite(y)
    q, y = q[ok], y[ok]
    if not width > 0:
        raise ValueError(f"the bin width must be positive, got {width}")
    out = []
    if not q.size:
        return out
    k = np.floor(np.clip(q, 0.0, None) / width).astype(int)
    for b in np.unique(k):
        v = y[k == b]
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        iqr = q3 - q1
        inner = v[(v >= q1 - 1.5 * iqr) & (v <= q3 + 1.5 * iqr)]
        out.append({
            "lo": float(b * width), "hi": float((b + 1) * width), "n": int(v.size),
            "light_median": float(np.median(q[k == b])),
            "median": float(med), "q1": float(q1), "q3": float(q3),
            "whisker_low": float(inner.min()), "whisker_high": float(inner.max()),
        })
    return out


def light_response(output_csv, *, flags_csv=None, ustar_csv=None,
                   start: str | None = None, end: str | None = None,
                   classes: tuple[str, ...] = DEFAULT_CLASSES,
                   model: str = DEFAULT_LIGHT_RESPONSE_MODEL,
                   bin_width: float | None = None) -> dict:
    """The light-response fit of a run's daytime NEE (``flags.csv``'s
    ``NEE``, kept or flagged as ``classes`` say, inside ``start``..``end``)
    on PPFD_IN, or SW_IN where the output has no PPFD_IN value, with the
    light bins' box statistics. Daytime is the output's ``NIGHT`` != 1 (every
    half-hour where the output has no ``NIGHT``). ``ustar_csv``, a u*
    filter's table (``TIMESTAMP_START``, ``NEE_USTAR_FLAG``), takes out the
    half-hours it flags 1. The dictionary :func:`write_light_response`
    writes."""
    if model not in LIGHT_RESPONSE_MODELS:
        raise ValueError(f"model must be one of {', '.join(LIGHT_RESPONSE_MODELS)}; "
                         f"got {model!r}")
    sel = load_selection(output_csv, flags_csv=flags_csv, ustar_csv=ustar_csv,
                         start=start, end=end, classes=classes)
    units = output_units(output_csv)
    light_name = next((k for k in ("PPFD_IN", "SW_IN")
                       if np.isfinite(sel[k].to_numpy()).any()), None)
    night = sel["NIGHT"].to_numpy()
    has_night = bool(np.isfinite(night).any())
    width = bin_width if bin_width is not None else DEFAULT_BIN_WIDTH.get(light_name)
    info = {
        "input": sel.attrs["output"], "flags": sel.attrs["flags"],
        "ustar_flags": sel.attrs["ustar_flags"],
        "start": start, "end": end, "classes": list(classes),
        "light": light_name, "day_from": "NIGHT" if has_night else None,
        "units": {"light": units.get(light_name) if light_name else None,
                  "nee": units.get("FC")},
        "bin_width": width,
    }
    if light_name is None:
        fit = fit_light_response([], [], model=model)
        fit["reason"] = "the output has no incoming light (PPFD_IN or SW_IN)"
        return {**info, **fit, "curve": None, "bins": []}
    day = ~(night == 1)
    take = sel["inside"].to_numpy() & sel["NEE_TAKEN"].to_numpy() & day
    q = sel[light_name].to_numpy()[take]
    y = sel["NEE"].to_numpy()[take]
    fit = fit_light_response(q, y, model=model)
    curve = None
    if fit["fit"]:
        p = fit["parameters"]
        top = float(np.nanmax(q))
        grid = np.linspace(0.0, top, CURVE_POINTS)
        values = light_nee(grid, p["alpha"], p["beta"], p["rd"], p.get("theta") or 0.0)
        curve = {"light": grid.tolist(), "nee": values.tolist()}
    return {**info, **fit, "curve": curve, "bins": light_bins(q, y, width)}


def light_response_path(output_csv) -> Path:
    """``<stem>.light_response.json`` beside the output ``<stem>.csv``."""
    p = Path(output_csv)
    stem = p.name[:-4] if p.name.lower().endswith(".csv") else p.name
    return p.with_name(stem + LIGHT_RESPONSE_SUFFIX)


def write_light_response(output_csv, path=None, **kwargs) -> Path:
    """:func:`light_response` written as JSON to ``path`` (default
    :func:`light_response_path`); returns the path."""
    result = light_response(output_csv, **kwargs)
    return _write(result, Path(path) if path else light_response_path(output_csv))


def _write(result: dict, path: Path) -> Path:
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path


def write_energy_balance(output_csv, path=None, **kwargs) -> Path:
    """:func:`energy_balance` written as JSON to ``path`` (default
    :func:`energy_balance_path`); returns the path."""
    result = energy_balance(output_csv, **kwargs)
    return _write(result, Path(path) if path else energy_balance_path(output_csv))


# ─────────────────────────── CLI ──────────────────────────────────────────

def _parse_classes(text: str) -> tuple[str, ...]:
    words = tuple(t.strip().lower() for t in text.split(",") if t.strip())
    bad = [w for w in words if w not in CLASSES]
    if bad or not words:
        raise argparse.ArgumentTypeError(
            f"invalid classes '{text}': one or more of {', '.join(CLASSES)}")
    return words


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--input", required=True, help="FluxIT output CSV")
    p.add_argument("--flags", default=None,
                   help="clean_fluxes flag frame (default <stem>.flags.csv)")
    p.add_argument("--start", default=None,
                   help="first half-hour middle taken, YYYYMMDDHHMM local standard")
    p.add_argument("--end", default=None,
                   help="last half-hour middle taken, YYYYMMDDHHMM local standard")
    p.add_argument("--classes", type=_parse_classes, default=DEFAULT_CLASSES,
                   help="quality classes taken: kept, flagged or both (default)")
    p.add_argument("--output", default=None, help="JSON written (default beside the input)")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m fluxit.relations",
        description="Fits on a run's relations: the energy balance line and "
                    "the light response.")
    sub = p.add_subparsers(dest="command", required=True)
    _common(sub.add_parser("energy-balance",
                           help="least-squares line of H + LE on NETRAD - G"))
    lr = sub.add_parser("light-response",
                        help="hyperbola of daytime NEE on PPFD_IN (else SW_IN)")
    _common(lr)
    lr.add_argument("--model", choices=LIGHT_RESPONSE_MODELS,
                    default=DEFAULT_LIGHT_RESPONSE_MODEL,
                    help=f"the hyperbola (default {DEFAULT_LIGHT_RESPONSE_MODEL})")
    lr.add_argument("--ustar-flags", default=None,
                    help="u* filter table whose NEE_USTAR_FLAG = 1 half-hours are left out")
    lr.add_argument("--bin-width", type=float, default=None,
                    help="light bin width (default 100 for PPFD_IN, 50 for SW_IN)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    common = {"flags_csv": args.flags, "start": args.start, "end": args.end,
              "classes": args.classes}
    if args.command == "light-response":
        path = write_light_response(args.input, args.output, ustar_csv=args.ustar_flags,
                                    model=args.model, bin_width=args.bin_width, **common)
    else:
        path = write_energy_balance(args.input, args.output, **common)
    logger.info("relations: %s -> %s", Path(args.input).name, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
