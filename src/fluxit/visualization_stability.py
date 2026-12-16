"""Median spectra and cospectra of a period by stability class, for a plotting
client, beside the time maps of ``visualization_overview``.

Read only. It reads the stored half-hour spectra of the reduction
(``S_<col>`` and ``Co_<x>_<y>``, each ``f S(f)`` or ``f Co(f)`` on the
reduction's log bins, with ``fft_var_<col>`` and ``fft_cov_<x>_<y>``), the
summary's stability (``stability``, (z-d)/L) and mean wind speed
(``wind_speed``), and the heights in the metadata timeline. It fits nothing
and changes nothing.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from fluxit.slot_metadata import SlotMetadata
from fluxit.steps.flux.cospectral_models import cospectrum_kaimal
from fluxit.store import Store
from fluxit.visualization import (
    UNIT_SPECTRA,
    ViewRequest,
    _conditioned,
    _epochs,
    counted,
    read_products,
)
from fluxit.xspectra import pair_key

#: The stability classes by z/L, ``(label, from, below)``: fluxit's own
#: three (``assess_api.MODEL_SET_CLASSES``, D11302), repeated here so this
#: reader does not import the assessment API; a test keeps them equal.
CLASSES = (("unstable", -math.inf, -0.1), ("near-neutral", -0.1, 0.1),
           ("stable", 0.1, math.inf))
#: The stable class's sub-classes in normalised frequency, by z/L: the
#: bounds between them (D13581).
STABLE_BOUNDS = (0.1, 0.3, 1.0, math.inf)
#: Each class's wind-speed sub-classes in natural frequency: the class's own
#: terciles of the mean wind speed (D13582).
WIND_SHARES = (1 / 3, 2 / 3)


@dataclass(frozen=True)
class SpectralModel:
    """One model curve fluxit has, as a UI lists it. ``forms`` are the
    variants a pair selects (``model_form``); ``applies_to`` says which
    curves it is a model of."""
    key: str
    name: str
    author: str
    forms: tuple[str, ...]
    applies_to: str


#: Every model curve fluxit has, evaluated for each group where the pair
#: allows (``cospectral_models``). Nothing is fitted.
MODELS = (
    SpectralModel(
        key="kaimal",
        name="Kaimal model cospectrum",
        author="Kaimal et al. (1972), as Moncrieff et al. (1997) give it",
        forms=("scalar", "momentum"),
        applies_to="the cospectrum of w with a scalar (scalar form) or with u "
                   "(momentum form), as f Co(f) / covariance"),
)


@dataclass
class Curve:
    """The median of a group's half-hour curves at ``x``, their 25th and
    75th percentiles, and ``counts``, how many half-hours have a value at
    each x; ``contributors`` have a value at any x."""
    x: np.ndarray
    median: np.ndarray
    q25: np.ndarray
    q75: np.ndarray
    counts: np.ndarray
    contributors: int = 0


@dataclass
class ModelCurve:
    """``MODELS[key]`` in ``form`` at ``x`` (``f Co(f) / covariance``),
    evaluated at the group's median z/L and mean wind speed and the
    station's heights z and d (their medians over the group's half-hours).
    In normalised frequency the model depends on z/L alone; ``z`` and ``d``
    are then the heights the normalisation used."""
    key: str
    form: str
    x: np.ndarray
    y: np.ndarray
    z_over_l: float
    wind_speed: float
    z: float
    d: float


@dataclass
class Group:
    """One class or sub-class of the period's half-hours.

    ``stability`` is the class (``CLASSES``' label); ``split`` is
    ``"class"`` for the whole class, ``"z/L"`` for a stable sub-class and
    ``"wind speed"`` for a wind-speed sub-class. ``z_over_l`` and
    ``wind_speed`` are the group's bounds, ``[from, below)``
    (``wind_speed`` None where the group is not split by it). ``periods``
    are its half-hours (UTC epoch seconds at the start), ``count`` how many.
    ``spectra`` maps each requested column to its median ``f S(f) /
    variance``; ``cospectrum`` is the pair's median ``f Co(f) /
    covariance`` (None for one column); ``models`` the model curves the
    pair allows."""
    label: str
    stability: str
    split: str
    z_over_l: tuple[float, float]
    wind_speed: tuple[float, float] | None
    count: int
    median_z_over_l: float
    median_wind_speed: float
    periods: tuple[int, ...] = ()
    spectra: dict[str, Curve] = field(default_factory=dict)
    cospectrum: Curve | None = None
    models: tuple[ModelCurve, ...] = ()


@dataclass
class StabilitySpectra:
    """``stability_spectra``'s result.

    ``normalised`` holds the groups in normalised frequency f(z-d)/U: each
    class, then the stable class's z/L sub-classes (``STABLE_BOUNDS``).
    ``natural`` holds them in natural frequency (Hz): each class followed by
    its wind-speed sub-classes (``WIND_SHARES``). ``classes`` gives each
    class's ``(label, from, below, count)``. ``selected`` is how many
    half-hours the request names, ``considered`` how many of them the
    reduction holds (after the day/night condition), ``classified`` how
    many have a z/L and a wind speed. ``models`` is every model fluxit has
    (``MODELS``), whether or not this pair allows one."""
    columns: tuple[str, ...]
    classes: tuple[tuple[str, float, float, int], ...] = ()
    normalised: tuple[Group, ...] = ()
    natural: tuple[Group, ...] = ()
    models: tuple[SpectralModel, ...] = MODELS
    model_form: str | None = None
    selected: int = 0
    considered: int = 0
    classified: int = 0
    normalised_label: str = "f(z-d)/U"
    natural_label: str = "Frequency (Hz)"
    spectrum_label: str = "f S(f) / variance"
    cospectrum_label: str = "f Co(f) / covariance"
    messages: list[str] = field(default_factory=list)


def model_form(columns) -> str | None:
    """The form of the model cospectrum of a pair: ``"momentum"`` for w and
    u, ``"scalar"`` for w and any other variable but v, None otherwise (one
    column, or a pair without w)."""
    if len(columns) != 2:
        return None
    bases = [str(c).partition("@")[0].upper() for c in columns]
    if "W" not in bases:
        return None
    other = bases[1 - bases.index("W")]
    if other == "U":
        return "momentum"
    return None if other in ("V", "W") else "scalar"


def _selection(store_dir, req):
    """The summary of the request's half-hours, with z/L and the wind."""
    if req.periods:
        periods = tuple(int(t) for t in req.periods)
        summary = read_products(store_dir, "summary", ("stability", "wind_speed"), periods,
                                req.slot_seconds, progress=req.progress)
        selected = len(set(periods))
    elif req.bounds:
        try:
            low, high = (float(b) for b in req.bounds)
        except (TypeError, ValueError):
            raise ValueError("Bounds are (start, end) in UTC epoch seconds") from None
        if not (np.isfinite(low) and np.isfinite(high) and low < high):
            raise ValueError("Bounds are (start, end) in UTC epoch seconds, start before end")
        summary = read_products(store_dir, "summary", ("stability", "wind_speed"), (),
                                req.slot_seconds, progress=req.progress)
        if not summary.empty:
            t = _epochs(summary["timestamp"])
            summary = summary.loc[(t >= low) & (t < high)]
        selected = len(summary)
    else:
        raise ValueError("Select at least one interval")
    metadata = SlotMetadata.from_store(Store.open(Path(store_dir)))
    return _conditioned(summary, req.condition, metadata, req.slot_seconds), metadata, selected


def _heights(metadata, times, columns):
    """Each half-hour's sonic height z and displacement height d, from its
    metadata state as a run builds its context: the sonic of the pair's w,
    else the metadata's first anemometer, else the only height declared.
    NaN where the state gives none."""
    from fluxit.context import build_slot_context
    from fluxit.metadata import build_md_struct
    z = np.full(len(times), np.nan)
    d = np.full(len(times), np.nan)
    if not len(metadata) or not len(times):
        return z, d
    wanted = next((c.partition("@")[2] for c in columns
                   if c.partition("@")[0].upper() == "W" and "@" in c), "")
    states = metadata.state_indices_at(np.asarray(times, np.int64))
    for state in np.unique(states):
        flat = {k: v for k, v in metadata.state(int(state)).items()
                if v is not None and not (isinstance(v, float) and not np.isfinite(v))}
        try:
            context = build_slot_context(build_md_struct(flat))
        except (KeyError, TypeError, ValueError):
            continue
        sonics = [k.split(".")[1] for k, v in flat.items() if k.startswith("instrument.")
                  and k.endswith(".type") and v in ("anemometer", "integrated")]
        handle = wanted if wanted in context.z else (
            sonics[0] if sonics and sonics[0] in context.z else
            next(iter(context.z)) if len(context.z) == 1 else None)
        try:
            height = float(context.z[handle]) if handle is not None else np.nan
            disp = float(context.d) if context.d is not None else np.nan
        except (TypeError, ValueError):
            continue
        z[states == state] = height
        d[states == state] = disp
    return z, d


def _array(value, n):
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) == n:
        return np.asarray(value, float)
    return None


def _scalar(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return np.nan
    return out if np.isfinite(out) else np.nan


def _curves(frame, columns, req, times):
    """Per half-hour of ``times``: the normalised spectra and cospectrum on
    the period's most common bin layout, and that layout's centres.

    Returns ``(grid, spectra, cospectrum, other)``: ``grid`` the bins'
    centres (the median over the half-hours of their stored centres),
    ``spectra[col]`` and ``cospectrum`` arrays of half-hours by bins (NaN
    rows where a half-hour has no such curve), ``other`` how many
    half-hours have spectra on another layout and are left out."""
    n = len(times)
    lengths = [len(v) if isinstance(v, (list, tuple, np.ndarray)) else 0
               for v in frame.get("freq_bins", [])]
    if not any(lengths):
        return np.zeros(0), {}, None, 0
    size = pd.Series([m for m in lengths if m]).mode().min()
    where = {int(t): i for i, t in enumerate(times)}
    stamps = _epochs(frame["timestamp"])
    centres = np.full((n, size), np.nan)
    spectra = {c: np.full((n, size), np.nan) for c in columns}
    pair = len(columns) == 2
    co_key, cov_key = (pair_key("Co", *columns), pair_key("fft_cov", *columns)) if pair else ("", "")
    cospectrum = np.full((n, size), np.nan) if pair else None
    other = 0
    for j, (_, row) in enumerate(counted(frame.iterrows(), req.progress, UNIT_SPECTRA, len(frame))):
        i = where.get(int(stamps[j]))
        if i is None:
            continue
        f = _array(row.get("freq_bins"), size)
        if f is None:
            other += 1
            continue
        centres[i] = f
        for c in columns:
            s, var = _array(row.get(f"S_{c}"), size), _scalar(row.get(f"fft_var_{c}"))
            if s is not None and var > 0:
                spectra[c][i] = s / var
        if pair:
            co, cov = _array(row.get(co_key), size), _scalar(row.get(cov_key))
            if co is not None and np.isfinite(cov) and cov != 0:
                cospectrum[i] = co / cov
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        grid = np.nanmedian(centres, axis=0) if n else np.full(size, np.nan)
    return grid, spectra, cospectrum, other


def _curve(x, rows) -> Curve | None:
    """The median, quartiles and counts of ``rows`` (half-hours by x)."""
    if rows is None or not len(rows):
        return None
    finite = np.isfinite(rows)
    if not finite.any():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(rows, axis=0)
        q25, q75 = np.nanpercentile(rows, [25, 75], axis=0)
    return Curve(np.asarray(x, float), median, q25, q75, finite.sum(axis=0),
                 int(finite.any(axis=1).sum()))


def _density(grid) -> int:
    """Bins per decade of the stored layout, from its finite centres."""
    idx = np.flatnonzero(np.isfinite(grid) & (grid > 0))
    if len(idx) < 2 or grid[idx[-1]] <= grid[idx[0]]:
        return 25
    return max(1, round((idx[-1] - idx[0]) / math.log10(grid[idx[-1]] / grid[idx[0]])))


def _normalised_grid(x, density):
    """Log bins of ``1 / density`` decade on a lattice of whole multiples
    of it, spanning every finite positive ``x``: ``(edges, centres)``."""
    x = x[np.isfinite(x) & (x > 0)]
    if not len(x):
        return np.zeros(0), np.zeros(0)
    low = math.floor(math.log10(x.min()) * density)
    high = max(math.ceil(math.log10(x.max()) * density), low + 1)
    k = np.arange(low, high + 1)
    return 10.0 ** (k / density), 10.0 ** ((k[:-1] + 0.5) / density)


def _rebin(values, x, edges):
    """Each half-hour's mean of ``values`` (half-hours by stored bins) in
    the bins ``edges`` of its own normalised frequencies ``x`` (same
    shape): half-hours by new bins, NaN where a half-hour has none."""
    m = max(len(edges) - 1, 0)
    out = np.full((len(values), m), np.nan)
    for i in range(len(values) if m else 0):
        ok = np.isfinite(values[i]) & np.isfinite(x[i]) & (x[i] > 0)
        if not ok.any():
            continue
        b = np.clip(np.searchsorted(edges, x[i][ok], side="right") - 1, 0, m - 1)
        n = np.bincount(b, minlength=m)
        s = np.bincount(b, weights=values[i][ok], minlength=m)
        np.divide(s, n, out=out[i], where=n > 0)
    return out


def _median(values):
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if len(finite) else float("nan")


def _bounds_label(name, low, high, unit=""):
    unit = f" {unit}" if unit else ""
    if low == -math.inf or low <= 0 and unit:
        return f"{name} below {high:.3g}{unit}"
    if high == math.inf:
        return f"{name} from {low:.3g}{unit}"
    return f"{name} {low:.3g} to {high:.3g}{unit}"


def _group(label, stability, split, zl_bounds, u_bounds, members, ctx, frame):
    """A ``Group`` of the half-hours ``members`` (indices) in ``frame``
    (``"normalised"`` or ``"natural"``)."""
    zl, u, z, d, times = ctx["zl"], ctx["u"], ctx["z"], ctx["d"], ctx["times"]
    group = Group(label, stability, split, zl_bounds, u_bounds, len(members),
                  _median(zl[members]), _median(u[members]),
                  tuple(int(t) for t in times[members]))
    if not len(members):
        return group
    x = ctx[f"{frame}_x"]
    for col, rows in ctx[f"{frame}_spectra"].items():
        curve = _curve(x, rows[members])
        if curve is not None:
            group.spectra[col] = curve
    if ctx[f"{frame}_cospectrum"] is not None:
        group.cospectrum = _curve(x, ctx[f"{frame}_cospectrum"][members])
    form = ctx["form"]
    if form is None or not len(x) or not np.isfinite(group.median_z_over_l):
        return group
    z_med, d_med = _median(z[members]), _median(d[members])
    if frame == "normalised":
        # The model depends on f(z-d)/U and z/L alone: unit heights and wind
        # put it at the normalised frequency x itself.
        y = cospectrum_kaimal(np.asarray(x, float), 1.0, 0.0, 1.0, group.median_z_over_l, form)
    elif np.isfinite(z_med) and np.isfinite(d_med) and group.median_wind_speed > 0:
        y = cospectrum_kaimal(np.asarray(x, float), z_med, d_med, group.median_wind_speed,
                              group.median_z_over_l, form)
    else:
        return group
    group.models = (ModelCurve("kaimal", form, np.asarray(x, float), y, group.median_z_over_l,
                               group.median_wind_speed, z_med, d_med),)
    return group


def stability_spectra(store_dir: Path, request: ViewRequest) -> StabilitySpectra:
    """The median spectra and cospectrum of a period, by stability class,
    with the model cospectra fluxit has, from the stored half-hour spectra.

    ``request`` is the maps' own: ``columns`` one variable or two (the
    spectra of each, and the pair's cospectrum), ``periods`` the half-hours
    (UTC epoch seconds at their start) or, without them, ``bounds`` (every
    reduced half-hour starting inside ``[start, end)``), ``slot_seconds``
    the reduction read, ``condition`` all, day or night, and ``progress``
    told how far the read is (the summary file, the spectra files, the
    spectra as each is used). Its other fields are not read.

    Each half-hour's spectrum is ``f S(f)`` over its variance
    (``fft_var_<col>``), its cospectrum ``f Co(f)`` over its covariance
    (``fft_cov_<x>_<y>``), as fluxit normalises them. Its class is by the
    reduction's z/L (``CLASSES``); a half-hour without a z/L or a positive
    mean wind speed is in no class. Within a group, each frequency's
    median, quartiles and count are over the half-hours with a value there.

    In natural frequency the curves stay on the reduction's log bins (the
    period's most common layout; a half-hour on another one is left out and
    a message says how many), at the median of the half-hours' stored
    centres. In normalised frequency each half-hour's centres are
    multiplied by its (z-d)/U (z and d from its metadata state, U its mean
    wind speed) and its values averaged into log bins as fine as the
    stored ones, on a lattice of whole fractions of a decade.

    The model curves (``MODELS``) are evaluated, never fitted, for a pair
    of w with u or a scalar (``model_form``), at each group's median z/L
    and wind speed and its median z and d. Read only."""
    req = request
    cols = tuple(req.columns)
    if not 1 <= len(cols) <= 2 or len(set(cols)) != len(cols):
        raise ValueError("Select one or two distinct variables")
    out = StabilitySpectra(cols, model_form=model_form(cols))
    summary, metadata, out.selected = _selection(store_dir, req)
    if summary.empty:
        out.messages.append("Prepare diagnostics, or choose intervals matching the filter.")
        return out
    out.considered = len(summary)
    times_all = _epochs(summary["timestamp"]).astype(np.int64)
    zl_all = pd.to_numeric(summary.get("stability"), errors="coerce").to_numpy(float) \
        if "stability" in summary else np.full(len(summary), np.nan)
    u_all = pd.to_numeric(summary.get("wind_speed"), errors="coerce").to_numpy(float) \
        if "wind_speed" in summary else np.full(len(summary), np.nan)
    keep = np.isfinite(zl_all) & np.isfinite(u_all) & (u_all > 0)
    times, zl, u = times_all[keep], zl_all[keep], u_all[keep]
    out.classified = int(keep.sum())
    out.classes = tuple((label, lo, hi, int(((zl >= lo) & (zl < hi)).sum()))
                        for label, lo, hi in CLASSES)
    if not len(times):
        out.messages.append("No half-hour of this selection has a stability (z/L) and a wind speed.")
        return out
    keys = ["freq_bins", *[f"S_{c}" for c in cols], *[f"fft_var_{c}" for c in cols]]
    if len(cols) == 2:
        keys += [pair_key("Co", *cols), pair_key("fft_cov", *cols)]
    frame = read_products(store_dir, "spectra", tuple(keys), tuple(int(t) for t in times),
                          req.slot_seconds, progress=req.progress)
    if frame.empty:
        out.messages.append("No stored spectra or cospectra for this selection.")
        return out
    grid, spectra, cospectrum, other = _curves(frame, cols, req, times)
    if other:
        out.messages.append(
            f"{other} half-hour{' has' if other == 1 else 's have'} another frequency-bin "
            "layout than the period's most common one and "
            f"{'is' if other == 1 else 'are'} left out.")
    on_grid = np.isfinite(grid) & (grid > 0)
    z, d = _heights(metadata, times, cols)
    factor = (z - d) / u
    factor[~(np.isfinite(factor) & (z > d))] = np.nan
    if not np.isfinite(factor).any():
        out.messages.append("Normalized frequency needs the sonic height, displacement height "
                            "and mean wind speed for each interval.")
    scaled = np.outer(factor, np.where(on_grid, grid, np.nan))
    edges, centres = _normalised_grid(scaled.ravel(), _density(grid))
    ctx = {"zl": zl, "u": u, "z": z, "d": d, "times": times, "form": out.model_form,
           "natural_x": grid[on_grid],
           "natural_spectra": {c: v[:, on_grid] for c, v in spectra.items()},
           "natural_cospectrum": cospectrum[:, on_grid] if cospectrum is not None else None,
           "normalised_x": centres,
           "normalised_spectra": {c: _rebin(v, scaled, edges) for c, v in spectra.items()},
           "normalised_cospectrum": (_rebin(cospectrum, scaled, edges)
                                     if cospectrum is not None else None)}
    scalable = np.isfinite(factor)
    normalised, natural = [], []
    for label, lo, hi in CLASSES:
        inside = (zl >= lo) & (zl < hi)
        normalised.append(_group(label, label, "class", (lo, hi), None,
                                 np.flatnonzero(inside & scalable), ctx, "normalised"))
        if label == "stable":
            for a, b in pairwise(STABLE_BOUNDS):
                sub = inside & (zl >= a) & (zl < b)
                normalised.append(_group(f"{label}, {_bounds_label('z/L', a, b)}", label, "z/L",
                                         (a, b), None, np.flatnonzero(sub & scalable), ctx,
                                         "normalised"))
        members = np.flatnonzero(inside)
        natural.append(_group(label, label, "class", (lo, hi), None, members, ctx, "natural"))
        if not len(members):
            continue
        cuts = np.percentile(u[members], [100 * s for s in WIND_SHARES])
        for a, b in zip((0.0, *cuts), (*cuts, math.inf)):
            sub = members[(u[members] >= a) & (u[members] < b)]
            natural.append(_group(f"{label}, {_bounds_label('U', a, b, 'm/s')}", label,
                                  "wind speed", (lo, hi), (float(a), float(b)), sub, ctx,
                                  "natural"))
    out.normalised, out.natural = tuple(normalised), tuple(natural)
    return out
