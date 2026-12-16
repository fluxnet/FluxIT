"""Read-only diagnostic views of a store, for plotting clients.

The store owns the measurements; the reference reduction owns the spectra,
correlations and slot statistics. This module joins selected products and
prepares display distributions/ensembles. It never changes a store, a recipe,
an assessment or a processing choice. All coordinates and sign conventions
are resolved here so a client only renders the returned arrays.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import gaussian_kde

from fluxit.columns import column_base, column_role_id
from fluxit.lenschow_noise import (
    DEFAULT_FORM,
    FORMS,
    LAGS,
    NO_SERIES,
    TOO_FEW_MEASURED,
    LenschowFit,
    lenschow_fit,
)
from fluxit.onboard_products import ACV_PREFIX, CCF_MAX_LAG_S, NOISE_COLUMNS
from fluxit.slot_metadata import SlotMetadata
from fluxit.solar import is_daytime
from fluxit.species import _FORM_LONG_TO_SHORT, parse_species_form
from fluxit.steps.raw.despike_raw_data import SPIKES_PREFIX
from fluxit.store import (
    BIOMET_TS_START,
    CHUNK_SECONDS,
    DEFAULT_SLOT_SECONDS,
    Store,
    close_open_handles,
)
from fluxit.units_profiles import get_profile_units
from fluxit.variables_taxonomy import get_var_type
from fluxit.xspectra import coherence, pair_key, pair_order, phase, relag_cospectrum

_READ_LOCK = Lock()
_BANDS = ((10, 90), (20, 80), (30, 70), (40, 60))


@dataclass(frozen=True)
class ViewRequest:
    columns: tuple[str, ...]
    periods: tuple[int, ...] = ()
    months: tuple[str, ...] = ()
    stream: str = "hf"
    slot_seconds: int = 1800
    condition: str = "all"
    normalize_frequency: bool = False
    normalize_power: bool = False
    lag_window: float = 20.0
    spectral_mode: str = "spectrum"
    shift_seconds: float = 0.0
    covariance: bool = False
    include_wind: bool = False
    include_reduction: bool = True
    trace_mode: str = "means"
    cancelled: object = None
    viewport: tuple[float, float] | None = None
    normalize_ogive: bool = False
    ogive_normalization: str = "fft"
    # The columns as logged, where ``columns`` names the mixing ratio a gas
    # logged as a density or a mole fraction is reduced to: a pair's found
    # lags are then the logged gas's own (``FoundLags``). () = ``columns``.
    logged_columns: tuple[str, ...] = ()
    # ``(start, end)``, UTC epoch seconds: the daily pattern ("diurnal") is
    # of the observations that start inside ``[start, end)``, and a biomet
    # request that names no months reads the months the bounds span.
    # () = everything the periods or months read. Read by the daily pattern.
    bounds: tuple[float, float] | tuple[()] = ()
    # ``progress(done, total, unit)``: how far the read is (see
    # ``report_progress``). Never part of what is read.
    progress: object = None


# The unit word of each counted stage of a view's read (``report_progress``).
UNIT_CHUNKS = "chunks"                    # five-minute store chunks of a trace
UNIT_VARIABLES = "variables"              # one interval's measurements, per variable
UNIT_MONTHS = "months"                    # biomet month files
UNIT_SPECTRA = "spectra"                  # interval spectra, as each is used
UNIT_CORRELATIONS = "correlations"        # interval correlations, as each is used
UNIT_METADATA_CHANGES = "metadata changes"
UNIT_ASSESSMENT_CLASSES = "assessment classes"
UNIT_HALF_HOURS = "half-hours"            # the coverage view's stored half-hours
PRODUCT_UNITS = {"summary": "summary files", "spectra": "spectra files",
                 "correlations": "correlation files"}


def report_progress(progress, done, total, unit):
    """Tell a view's progress hook that ``done`` of ``total`` ``unit`` are read.

    A view's read goes through one or more stages, each in its own unit word
    (the ``UNIT_*`` names, ``PRODUCT_UNITS``): a stage's first call has
    ``done`` 0, its count only rises, and its last call has ``done`` equal to
    ``total``. ``total`` is None while a stage cannot know it; its last call
    then gives the count it reached as the total. A view's last call ends its
    last stage, unless the read was cancelled. The hook runs on the reading
    thread, inside the store's read lock or (the coverage view, which takes the
    lock one half-hour at a time) between two holds of it: it must return at
    once and must not read the store. ``progress`` None reports nothing.
    """
    if progress is not None:
        progress(done, total, unit)


def counted(items, progress, unit, total=None):
    """``items``, reporting each one taken as one more ``unit`` read.

    With no hook this is ``items`` itself: the hook's absence costs nothing.
    """
    if progress is None:
        return items
    return _counting(items, progress, unit, total)


def _counting(items, progress, unit, total):
    progress(0, total, unit)
    done = 0
    for item in items:
        yield item
        done += 1
        progress(done, total, unit)
    if total is None:
        progress(done, done, unit)


@dataclass
class Trace:
    column: str
    x: np.ndarray
    y: np.ndarray
    unit: str = ""
    basis: str = "Onboarded"


@dataclass
class Distribution:
    column: str
    centers: np.ndarray
    widths: np.ndarray
    density: np.ndarray
    kde_values: np.ndarray
    kde_density: np.ndarray
    relative: bool = False


@dataclass
class Ensemble:
    x: np.ndarray
    median: np.ndarray
    bands: tuple[tuple[int, int, np.ndarray, np.ndarray], ...]
    traces: tuple[Trace, ...]
    x_label: str = ""
    y_label: str = ""
    signs: np.ndarray | None = None
    reference: tuple[np.ndarray, np.ndarray] | None = None
    contributors: int = 0
    counts: np.ndarray | None = None


@dataclass
class FoundLags:
    """The lags the reduction's time-lag step found for a pair of w and a gas,
    over the half-hours whose cross-correlation the view drew, read from the
    summary (``timelag_<kind>_<gas>``) and never recomputed.

    Every lag is in fluxit's sign, positive where the gas comes late, whichever
    column the pair names first. ``lags`` is ``timelag_actual_<gas>`` per
    half-hour (``periods``, UTC epoch seconds at the slot start). How each was
    found is ``timelag_method_<gas>`` (``methods``): ``covmax``, ``covmax_pw``,
    ``optimized`` and ``inherited_refined`` are a covariance peak inside the
    searched window; ``default`` and ``optimized_default`` are the fallback --
    the largest covariance sat on the window's edge (``lags`` then holds that
    edge) or there was none (``lags`` holds the fallback lag) -- and
    ``inherited`` the donor gas's lag; ``fell_back`` is True for those. The
    window searched is ``timelag_min_<gas>`` / ``timelag_max_<gas>`` per
    half-hour (``lows``, ``highs``; NaN where none was stored) and
    ``window`` their medians. ``summary`` (q25, median, q75) and
    ``distribution`` are over every lag, fallbacks included.
    """
    gas: str
    column: str
    method_column: str = ""
    periods: tuple[int, ...] = ()
    lags: tuple[float, ...] = ()
    methods: tuple[str, ...] = ()
    fell_back: tuple[bool, ...] = ()
    lows: tuple[float, ...] = ()
    highs: tuple[float, ...] = ()
    window: tuple[float, ...] = ()
    summary: dict = field(default_factory=dict)
    distribution: Distribution | None = None

    @property
    def fell_back_count(self) -> int:
        return int(sum(self.fell_back))


@dataclass
class WhiteNoise:
    """A variable's instrument white noise over the half-hours a view drew,
    by Lenschow, Wulfmeyer & Senff (2000): the autocovariance at lags 1-5
    samples fitted with a straight line R0 - C tau (``linear``, the default)
    or R0 - C tau^(2/3) (``two_thirds``) and extrapolated to lag 0, the
    noise variance R(0) - R0 (``fluxit.lenschow_noise``; DESIGN.md
    *Instrument white noise*, D39, D40). Every value is the reduction's, read
    from ``correlations/``; only the medians and the median curve's fit are
    formed here, the fit with the form the reduction fitted (``form``; the
    one most of the drawn half-hours were fitted with).

    Over more than one half-hour (``median`` True): ``lags`` and
    ``autocovariance`` are the median autocovariance taken lag by lag, over
    the half-hours with a measured series (not ``no_series`` nor
    ``too_few_measured``) and the sampling rate most of them share; ``fit``
    is the Lenschow fit of that median curve; ``noise_variance`` and
    ``noise_std`` are the medians of the half-hourly estimates. Over one
    half-hour every value is its own, and ``fit`` the reduction's.
    ``fit_lags`` are the lags the fit used, the ones to highlight.

    The half-hourly values, one per half-hour drawn, in order: ``periods``
    (UTC epoch seconds at the slot start), ``variances``, ``stds``,
    ``r0s``, ``cs``, ``fitted_lags`` (a count), ``ses``, ``reasons`` (""
    where there is an estimate, else ``lenschow_noise``'s reason) and
    ``forms`` (the form each was fitted with). ``count`` is how many have an
    estimate.

    Units: ``unit`` is the variable's as stored (``stored_unit``); the
    autocovariance, the variances, R0 and the standard errors are in unit
    squared, the standard deviations in unit, C in unit squared per s under
    ``linear`` and per s^(2/3) under ``two_thirds``, the lags in seconds.
    """
    column: str
    unit: str = ""
    median: bool = False
    lags: np.ndarray = field(default_factory=lambda: np.array([]))
    autocovariance: np.ndarray = field(default_factory=lambda: np.array([]))
    fit: LenschowFit | None = None
    fit_lags: np.ndarray = field(default_factory=lambda: np.array([]))
    noise_variance: float = float("nan")
    noise_std: float = float("nan")
    count: int = 0
    periods: tuple[int, ...] = ()
    variances: tuple[float, ...] = ()
    stds: tuple[float, ...] = ()
    r0s: tuple[float, ...] = ()
    cs: tuple[float, ...] = ()
    fitted_lags: tuple[int, ...] = ()
    ses: tuple[float, ...] = ()
    reasons: tuple[str, ...] = ()
    forms: tuple[str, ...] = ()
    form: str = DEFAULT_FORM


@dataclass
class SpikeCounts:
    """A variable's spikes over the half-hours a view drew: the samples the
    reduction's despiker replaced or removed in each, as the summary keeps
    them (``spikes_<col>``, recipe 52; ``despike_raw_data.spike_counts``).
    Every count is the reduction's; only the median and the total are formed
    here.

    ``periods`` (UTC epoch seconds at the slot start) and ``counts`` are the
    half-hourly values, one per half-hour drawn, in order; a count is NaN
    where the half-hour has none (the despiker did not run on the column, or
    the half-hour was not reduced). ``count`` is how many have one. Over the
    half-hours with a count, ``median`` is their median and ``total`` their
    sum; over one half-hour both are its own count. Unit: samples
    (``unit``)."""
    column: str
    unit: str = "samples"
    periods: tuple[int, ...] = ()
    counts: tuple[float, ...] = ()
    count: int = 0
    median: float = float("nan")
    total: int = 0


@dataclass
class DiagnosticView:
    metadata_events: tuple = ()
    series: tuple[Trace, ...] = ()
    distributions: tuple[Distribution, ...] = ()
    spectrum: Ensemble | None = None
    correlation: Ensemble | None = None
    x_label: str = "Sample in this half-hour"
    time_axis: bool = False
    summary_columns: tuple[str, ...] = ()
    summary_rows: tuple[tuple, ...] = ()
    preview_columns: tuple[str, ...] = ()
    preview_rows: tuple[tuple, ...] = ()
    messages: list[str] = field(default_factory=list)
    selected_count: int = 0
    used_count: int = 0
    reduction_ready: bool = False
    provenance: str = "Onboarded measurements"
    distribution_label: str = "Distribution of samples"
    # The peak of each drawn cross-correlation curve over the plot's whole
    # lag range (``ViewRequest.lag_window``), in the curve's own sign
    # (positive where the pair's first column comes late): not the lags the
    # reduction found, which are ``found_lags``.
    ccf_peak_lags: tuple[float, ...] = ()
    ccf_peak_summary: dict = field(default_factory=dict)
    ccf_peak_distribution: Distribution | None = None
    # How many of ``ccf_peak_lags`` lie outside the window the reduction
    # searched in their half-hour; None where no window was stored.
    ccf_peaks_outside: int | None = None
    found_lags: FoundLags | None = None
    decay_seconds: float | None = None
    # Per requested high-frequency column, its white noise (``WhiteNoise``),
    # where the reduction kept its autocovariance.
    noise: dict = field(default_factory=dict)
    # Per requested high-frequency column, its spikes (``SpikeCounts``),
    # where the reduction kept a count.
    spikes: dict = field(default_factory=dict)
    wind: dict = field(default_factory=dict)
    columns: tuple[str, ...] = ()
    gaps: tuple = ()


def available_periods(store_dir: Path, slot_seconds: int = 1800) -> tuple[int, ...]:
    """Every occupied interval, including intervals inside a long binary."""
    store = Store.open(Path(store_dir))
    return tuple(sorted({(e.first_chunk_utc + i * CHUNK_SECONDS) // slot_seconds * slot_seconds
                         for e in store.manifest.file_index
                         for i, n in enumerate(e.chunk_rows) if n > 0}))


def stored_unit(column: str) -> str:
    return get_profile_units("SI").get(get_var_type(column.split("@")[0]), "")


def distribution(column: str, values, *, relative: bool = False) -> Distribution:
    """Density histogram and Silverman KDE, without changing sample values."""
    y = np.asarray(values, dtype=float)
    y = y[np.isfinite(y)]
    if not len(y):
        empty = np.array([], dtype=float)
        return Distribution(column, empty, empty, empty, empty, empty)
    bins = min(80, max(20, len(y) // 200))
    if np.ptp(y) == 0:
        half_width = max(abs(float(y[0])) * .01, 1e-9)
        density, edges = np.histogram(y, bins=1, range=(y[0] - half_width, y[0] + half_width), density=True)
    else:
        density, edges = np.histogram(y, bins=bins, density=True)
    grid = np.array([], dtype=float)
    kde = grid
    if len(y) >= 10 and np.ptp(y) > 0:
        try:
            # Bound KDE evaluation cost for a long biomet month; every sample
            # remains in the histogram and in the displayed time series.
            sample = y[::max(1, len(y) // 20000)]
            grid = np.linspace(float(y.min()), float(y.max()), 200)
            kde = gaussian_kde(sample, bw_method="silverman")(grid)
        except (ValueError, np.linalg.LinAlgError):
            grid = kde = np.array([], dtype=float)
    if relative:
        if np.max(density) > 0:
            density = density / np.max(density)
        if len(kde) and np.max(kde) > 0:
            kde = kde / np.max(kde)
    return Distribution(column, (edges[1:] + edges[:-1]) / 2,
                        np.diff(edges), density, grid, kde, relative)


def ensemble(curves: list[Trace], *, log_x: bool = False, common_domain: bool = True) -> Ensemble | None:
    """Median and named percentile bands, on the actual shared coordinates.

    By default, interpolation uses each trace's own grid and the common domain.
    Nothing outside a curve's extent is extrapolated into an ensemble.
    With common_domain=False, retain the full extent on the densest native
    grid plus the outer endpoints; missing contributors remain NaN. This
    keeps normalized ogive endpoints without manufacturing spectral tails.
    """
    valid = []
    for curve in curves:
        mask = np.isfinite(curve.x) & np.isfinite(curve.y)
        if log_x:
            mask &= curve.x > 0
        if np.any(mask):
            x, indices = np.unique(curve.x[mask], return_index=True)
            valid.append(Trace(curve.column, x, curve.y[mask][indices], curve.unit))
    if not valid:
        return None
    lo, hi = max(c.x[0] for c in valid), min(c.x[-1] for c in valid)
    if common_domain and lo > hi:
        return None
    grid = max(valid, key=lambda c: len(c.x)).x
    if common_domain:
        grid = grid[(grid >= lo) & (grid <= hi)]
    else:
        grid = np.unique(np.r_[grid, min(c.x[0] for c in valid), max(c.x[-1] for c in valid)])
    if not len(grid):
        return None
    coordinates = np.log10(grid) if log_x else grid
    ys = np.asarray([np.interp(coordinates, np.log10(c.x) if log_x else c.x, c.y,
                               left=np.nan, right=np.nan)
                     for c in valid])
    percentile = np.percentile if common_domain else np.nanpercentile
    median = np.median if common_domain else np.nanmedian
    bands = tuple((a, b, percentile(ys, a, axis=0), percentile(ys, b, axis=0))
                  for a, b in _BANDS)
    return Ensemble(grid, median(ys, axis=0), bands, tuple(valid), contributors=len(valid),
                    counts=np.isfinite(ys).sum(axis=0))


def acf_decay_time(lags, acf) -> float | None:
    """First positive-lag 1/e crossing (the PoC's marker), not an integral.

    Use the stored nonuniform lag coordinates. No crossing in the available
    window means unavailable, rather than inventing a crossing at its end.
    """
    x, y = np.asarray(lags, float), np.asarray(acf, float)
    valid = (x >= 0) & np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    threshold = 1 / np.e
    for i in range(1, len(x)):
        if y[i - 1] > threshold >= y[i]:
            fraction = (y[i - 1] - threshold) / (y[i - 1] - y[i])
            return float(x[i - 1] + fraction * (x[i] - x[i - 1]))
    return None


def _epochs(series) -> np.ndarray:
    values = pd.to_datetime(series, utc=True)
    return ((values - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(seconds=1)).to_numpy(float)


def read_products(store_dir: Path, kind: str, columns: tuple[str, ...],
                  periods: tuple[int, ...] = (),
                  slot_seconds: int = DEFAULT_SLOT_SECONDS, *,
                  progress=None) -> pd.DataFrame:
    """Projected summary/spectrum/correlation reads, with UTC slot selection,
    from the reduction over ``slot_seconds`` (the store keeps one per
    averaging period; 30 minutes when the caller names none).

    ``progress`` counts the files read, in ``PRODUCT_UNITS[kind]``: the
    summary is one file, spectra and correlations one file per month."""
    if kind not in ("summary", "spectra", "correlations"):
        raise ValueError(f"Unknown diagnostic product {kind!r}")
    root = Store(Path(store_dir)).reduction_dir_for(slot_seconds)
    if kind == "summary":
        paths = [root / "summary.parquet"]
    else:
        months = {datetime.fromtimestamp(t, UTC).strftime("%Y-%m") for t in periods}
        paths = sorted((root / kind).glob("*.parquet"))
        if months:
            paths = [p for p in paths if p.stem in months]
    frames = []
    for path in counted(paths, progress, PRODUCT_UNITS[kind], len(paths)):
        if not path.is_file():
            continue
        schema = pq.read_schema(path).names
        chosen = [c for c in dict.fromkeys(("timestamp", "file_id", "filename", *columns)) if c in schema]
        if "timestamp" not in chosen:
            continue
        frame = pq.read_table(path, columns=chosen).to_pandas()
        if periods:
            frame = frame.loc[np.isin(_epochs(frame["timestamp"]), periods)]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).sort_values("timestamp") if frames else pd.DataFrame()


def read_measurements(store_dir: Path, column: str, period, stream: str = "hf",
                      slot_seconds: int = 1800) -> Trace:
    """Exact native-cadence values: sample order for HF, UTC for biomet."""
    with _READ_LOCK:
        try:
            store = Store.open_for_reading(Path(store_dir))
            if stream == "hf":
                frame = store.read_slot_as_stored(int(period), slot_seconds)
                x = np.arange(len(frame), dtype=float)
            elif stream == "biomet":
                frame = store.read_biomet_month(str(period))
                x = pd.to_numeric(frame[BIOMET_TS_START], errors="coerce").to_numpy(float) if not frame.empty else np.array([])
            else:
                raise ValueError(f"Unknown stream {stream!r}")
            if column not in frame:
                raise ValueError("This variable was not recorded in the selected period.")
            y = pd.to_numeric(frame[column], errors="coerce").to_numpy(float)
            if not np.isfinite(y).any():
                raise ValueError("This variable has no numeric measurements in the selected period.")
            unit = stored_unit(column) if stream == "hf" else store.manifest.biomet_units.get(column, "")
            return Trace(column, x, y, unit)
        finally:
            close_open_handles()


#: The ``timelag_method_`` values of a lag that is a covariance peak inside
#: the searched window; every other value is a fallback (``FoundLags``).
_PEAK_METHODS = frozenset({"covmax", "covmax_pw", "optimized", "inherited_refined"})
_LAG_KINDS = ("actual", "applied", "nominal", "min", "max", "method")


def _w_and_gas(columns) -> tuple[int, str] | None:
    """(the index of w, the other column) for a pair of w and another column."""
    bases = [column_base(c) for c in columns]
    if len(columns) != 2 or bases.count("W") != 1:
        return None
    w = bases.index("W")
    return w, columns[1 - w]


def _lag_candidates(columns, logged=()) -> tuple[str, ...]:
    """The gas columns whose found lags a pair of w and a gas carries, first
    choice first: the gas as logged (``ViewRequest.logged_columns``), the
    gas drawn, then the same species on the same instrument in its other
    forms -- a density whose spectra and correlations the reduction keeps
    under the mixing ratio it converts it to, while its lag may be stored
    under the column the time-lag step shifted."""
    pair = _w_and_gas(columns)
    if pair is None:
        return ()
    w, gas = pair
    names = [logged[1 - w]] if len(logged) == 2 else []
    names.append(gas)
    for name in tuple(names):
        species, _form = parse_species_form(name)
        if species:
            at = f"@{column_role_id(name)}" if column_role_id(name) else ""
            names += [f"{species}_{form}{at}" for form in _FORM_LONG_TO_SHORT]
    return tuple(dict.fromkeys(names))


def _summary_columns(columns, logged=()):
    return tuple([f"{stat}_{c}" for c in columns for stat in
                  ("mean", "std", "median", "skew", "kurt", "n_valid", "n_total", "spikes")]
                 + [f"cov_w_{c}" for c in columns]
                 + ["wind_speed", "wind_direction", "wind_u_unrot", "wind_v_unrot", "wind_w_unrot"]
                 # The summary's names (onboard_products._add_timelag_persisted),
                 # not the step's TIMELAG_<KIND>_<col> (fluxit-137).
                 + [f"timelag_{kind}_{c}" for c in dict.fromkeys((*columns, *_lag_candidates(columns, logged)))
                    for kind in _LAG_KINDS])


def _found_lags(columns, logged, summary, drawn, peaks) -> tuple[FoundLags | None, int | None]:
    """The found lags of a pair of w and a gas over the ``drawn`` half-hours,
    and how many of the curves' ``peaks`` (the curve's sign) lie outside
    their half-hour's searched window; (None, None) for any other pair or
    where the summary has no found lag for the gas."""
    pair = _w_and_gas(columns)
    if pair is None or summary.empty or not drawn:
        return None, None
    rows = summary.assign(_t=_epochs(summary["timestamp"]).astype(np.int64))
    rows = rows.drop_duplicates("_t").set_index("_t").reindex(np.asarray(drawn, np.int64))

    def numbers(kind, gas):
        key = f"timelag_{kind}_{gas}"
        return (pd.to_numeric(rows[key], errors="coerce").to_numpy(float) if key in rows
                else np.full(len(rows), np.nan))

    gas = next((g for g in _lag_candidates(columns, logged) if np.isfinite(numbers("actual", g)).any()), None)
    if gas is None:
        return None, None
    actual, lows, highs = numbers("actual", gas), numbers("min", gas), numbers("max", gas)
    method_column = f"timelag_method_{gas}"
    methods = (rows[method_column].astype(object).where(rows[method_column].notna(), "").astype(str).to_numpy()
               if method_column in rows else np.full(len(rows), "", dtype=object))
    # The curve is positive where the pair's first column comes late: the
    # gas's lag is the curve's where the gas is first, turned where w is.
    turned = np.asarray(peaks, float) * (-1.0 if pair[0] == 0 else 1.0)
    windowed = np.isfinite(lows) & np.isfinite(highs)
    outside = (int(np.sum(windowed & ((turned < lows - 1e-9) | (turned > highs + 1e-9))))
               if windowed.any() else None)
    keep = np.isfinite(actual)
    lags = actual[keep]
    fell_back = tuple(bool(m.endswith("default") or m == "inherited") for m in methods[keep])
    low, high = lows[keep], highs[keep]
    window = ((float(np.nanmedian(low)), float(np.nanmedian(high)))
              if np.isfinite(low).any() and np.isfinite(high).any() else ())
    found = FoundLags(
        gas=gas, column=f"timelag_actual_{gas}", method_column=method_column if method_column in rows else "",
        periods=tuple(int(t) for t in np.asarray(drawn, np.int64)[keep]), lags=tuple(lags.tolist()),
        methods=tuple(str(m) for m in methods[keep]), fell_back=fell_back,
        lows=tuple(low.tolist()), highs=tuple(high.tolist()), window=window,
        summary=dict(zip(("q25", "median", "q75"), np.percentile(lags, [25, 50, 75]).tolist())),
        distribution=distribution("Found lag (s)", lags))
    return found, outside


def _conditioned(frame, mode, metadata, seconds):
    if frame.empty or mode == "all":
        return frame
    if mode not in ("day", "night"):
        raise ValueError("Condition must be all, day or night")
    keep = []
    for t in _epochs(frame["timestamp"]):
        md = metadata.flat_at(int(t)) if len(metadata) else {}
        try:
            day = is_daytime(datetime.fromtimestamp(t + seconds / 2, UTC),
                             float(md["Site.latitude"]), float(md["Site.longitude"]))
            keep.append(day if mode == "day" else not day)
        except (KeyError, TypeError, ValueError):
            keep.append(False)
    return frame.loc[keep]


def _scalar(row, key, default=np.nan):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _normal_frequency(md, row, column):
    from fluxit.context import build_slot_context
    from fluxit.metadata import build_md_struct

    context = build_slot_context(build_md_struct(md))
    handle = column.partition("@")[2]
    if handle not in context.z and len(context.z) == 1:
        handle = next(iter(context.z))
    try:
        z = float(context.z[handle])
        d = float(context.d) if context.d is not None else None
        # Use the same primary sonic's pre-rotation vector as the wind view.
        # A summary may also contain copied wind channels on another device;
        # its generic wind_speed must not select those for normalization.
        u, v = _scalar(row, "wind_u_unrot"), _scalar(row, "wind_v_unrot")
        speed = float(np.hypot(u, v)) if np.isfinite(u) and np.isfinite(v) else _scalar(row, "wind_speed")
        if d is not None and z > d and np.isfinite(speed) and speed > 0:
            return (z - d) / speed
    except (KeyError, ValueError, TypeError):
        pass
    return None


def _spectral_view(view, req, spectra, correlations, summary, metadata):
    cols = req.columns
    pair = len(cols) == 2
    views, ccfs = [], []
    drawn = []
    signs = []
    crosses, stamps = [], []
    summaries = {int(t): row for t, (_, row) in zip(_epochs(summary["timestamp"]), summary.iterrows())} if not summary.empty else {}
    for _, row in counted(spectra.iterrows(), req.progress, UNIT_SPECTRA, len(spectra)):
        t = int(pd.Timestamp(row["timestamp"]).timestamp())
        f = np.asarray(row.get("freq_bins", []), float)
        key = pair_key("Co", *cols) if pair else f"S_{cols[0]}"
        if key not in row or not isinstance(row[key], (list, np.ndarray)):
            continue
        y = np.asarray(row[key], float)
        if len(y) != len(f):
            continue
        if pair:
            q = row.get(pair_key("Q", *cols))
            sx, sy = row.get(f"S_{cols[0]}"), row.get(f"S_{cols[1]}")
            if req.spectral_mode in ("coherence", "phase"):
                if not all(isinstance(a, (list, np.ndarray)) and len(a) == len(f) for a in (q, sx, sy)):
                    continue
                arrays = (f, y, np.asarray(q, float), np.asarray(sx, float), np.asarray(sy, float))
                valid = np.logical_and.reduce([np.isfinite(a) for a in arrays]) & (f > 0)
                if np.any(valid):
                    crosses.append(tuple(a[valid] for a in arrays))
                    stamps.append(str(t))
                continue
            if req.shift_seconds:
                if not isinstance(q, (list, np.ndarray)):
                    view.messages.append("Quadrature is missing; prepare diagnostics before adjusting the displayed lag.")
                    continue
                y = relag_cospectrum(y, q, f, req.shift_seconds, leading=cols[1], col_x=cols[0], col_y=cols[1])
        if req.normalize_power:
            var = _scalar(row, f"fft_var_{cols[0]}")
            denominator = np.sqrt(var * _scalar(row, f"fft_var_{cols[1]}")) if pair else var
            if not np.isfinite(denominator) or denominator <= 0:
                continue
            y = y / denominator
        if req.normalize_frequency:
            md = metadata.flat_at(t) if len(metadata) else {}
            factor = _normal_frequency(md, summaries.get(t, {}), cols[0])
            if factor is None:
                view.messages.append("Normalized frequency needs the sonic height, displacement height and mean wind speed for each interval.")
                continue
            f = f * factor
        signs.append(Trace(str(t), f, np.sign(y)))
        views.append(Trace(str(t), f, np.abs(y) if pair else y))
    if crosses:
        # Coherence is formed from arithmetic ensemble cross-/auto-spectra,
        # never by taking a median of independently computed coherence curves.
        lo, hi = max(c[0][0] for c in crosses), min(c[0][-1] for c in crosses)
        ref = max(crosses, key=lambda c: len(c[0]))[0]
        ref = ref[(ref >= lo) & (ref <= hi)]
        if not len(ref):
            view.messages.append("Selected cross-spectra have no common frequency domain.")
            crosses = []
        else:
            aligned = np.asarray([[np.interp(np.log10(ref), np.log10(c[0]), a) for a in c[1:]] for c in crosses])
            co, qu, sx, sy = np.mean(aligned, axis=0)
    if crosses:
        turned = cols[0] != pair_order(*cols)[0]

        def estimate(co, qu, sx, sy):
            if req.spectral_mode == "coherence":
                return coherence(co, qu, sx, sy)
            return -phase(co, qu) if turned else phase(co, qu)

        y = estimate(co, qu, sx, sy)
        if req.spectral_mode == "coherence" and len(crosses) == 1:
            view.messages.append("Coherence from one interval is noisy; select several comparable intervals.")
        views = [Trace("Ensemble", ref, y)]
    view.spectrum = ensemble(views, log_x=True)
    if view.spectrum:
        group = view.spectrum
        if crosses:
            group.contributors = len(crosses)
            # The line stays the estimate from the mean cross-spectra; the
            # percentile bands are the spread of each interval's own
            # estimate (on its frequency-binned spectra), as the cospectrum's
            # are of each interval's cospectrum.
            spread = ensemble([Trace(s, c[0], estimate(*c[1:])) for s, c in zip(stamps, crosses)],
                              log_x=True) if len(crosses) > 1 else None
            if spread is not None and len(spread.x) > 1:
                at, on = np.log10(group.x), np.log10(spread.x)
                group.bands = tuple((a, b, np.interp(at, on, lo, left=np.nan, right=np.nan),
                                     np.interp(at, on, hi, left=np.nan, right=np.nan))
                                    for a, b, lo, hi in spread.bands)
                group.traces = spread.traces
        group.x_label = "f(z-d)/U" if req.normalize_frequency and not crosses else "Frequency (Hz)"
        group.y_label = ("Coherence" if req.spectral_mode == "coherence" and pair else
                         "Phase (rad)" if req.spectral_mode == "phase" and pair else
                         "|f Co(f)| / (sigma1 sigma2)" if pair and req.normalize_power else
                         "|f Co(f)|" if pair else "f S(f) / variance" if req.normalize_power else "f S(f)")
        if signs and pair:
            sign_group = ensemble(signs, log_x=True)
            if sign_group is not None and np.array_equal(sign_group.x, group.x):
                group.signs = sign_group.median
        if not crosses:
            valid = (group.x > 0) & (group.median > 0)
            x, y = group.x[valid], group.median[valid]
            mid = len(x) // 2
            if len(x) > 1:
                group.reference = (x[mid:], y[mid] * (x[mid:] / x[mid]) ** (-4 / 3 if pair else -2 / 3))
    for _, row in counted(correlations.iterrows(), req.progress, UNIT_CORRELATIONS, len(correlations)):
        key = pair_key("CCF", *cols) if pair else f"ACF_{cols[0]}"
        if key not in row or not isinstance(row[key], (list, np.ndarray)):
            continue
        x, y = np.asarray(row.get("acf_lags", []), float), np.asarray(row[key], float)
        if len(x) != len(y):
            continue
        if pair and cols[0] != pair_order(*cols)[0]:
            x, y = -x[::-1], y[::-1]
        mask = np.isfinite(x) & np.isfinite(y) & (np.abs(x) <= req.lag_window)
        if not pair:
            mask &= x >= 0
        x, y = x[mask], y[mask]
        if len(x):
            if pair:
                view.ccf_peak_lags += (float(x[np.argmax(np.abs(y))]),)
                drawn.append(int(pd.Timestamp(row["timestamp"]).timestamp()))
            ccfs.append(Trace(str(row["timestamp"]), x, np.abs(y) if pair and len(correlations) > 1 else y))
    view.correlation = ensemble(ccfs)
    if view.correlation:
        view.correlation.x_label = "Lag (s)"
        # The stored CCFs are taken before the time-lag compensation (recipe
        # v33), so they peak at the lag found; the cospectra beside them are
        # the compensated frame's.
        view.correlation.y_label = (
            "|Cross-correlation| before time-lag compensation" if pair and len(ccfs) > 1 else
            "Cross-correlation before time-lag compensation" if pair else "Autocorrelation")
        if pair:
            view.ccf_peak_summary = dict(zip(("q25", "median", "q75"),
                                             np.percentile(view.ccf_peak_lags, [25, 50, 75]).tolist()))
            view.ccf_peak_distribution = distribution("Cross-correlation peak lag (s)", view.ccf_peak_lags)
            view.found_lags, view.ccf_peaks_outside = _found_lags(
                cols, req.logged_columns, summary, drawn, view.ccf_peak_lags)
        else:
            view.decay_seconds = acf_decay_time(view.correlation.x, view.correlation.median)


def _noise_keys(column: str) -> list[str]:
    return [f"{ACV_PREFIX}{column}", *(f"{prefix}{column}" for prefix in NOISE_COLUMNS)]


def _float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def spike_counts(column: str, summary: pd.DataFrame) -> SpikeCounts | None:
    """``column``'s ``SpikeCounts`` over the rows of ``summary`` (as
    ``read_products`` gives them: ``timestamp`` and the column's
    ``spikes_<col>``); None where none of them has a count."""
    key = f"{SPIKES_PREFIX}{column}"
    if summary.empty or key not in summary or "timestamp" not in summary:
        return None
    counts = pd.to_numeric(summary[key], errors="coerce").to_numpy(float)
    found = np.isfinite(counts)
    if not found.any():
        return None
    return SpikeCounts(
        column=column, periods=tuple(int(t) for t in _epochs(summary["timestamp"])),
        counts=tuple(counts.tolist()), count=int(found.sum()),
        median=float(np.median(counts[found])), total=int(counts[found].sum()))


def white_noise(column: str, correlations: pd.DataFrame,
                lag_window: float = CCF_MAX_LAG_S) -> WhiteNoise | None:
    """``column``'s ``WhiteNoise`` over the rows of ``correlations`` (as
    ``read_products`` gives them: ``timestamp``, ``acf_lags``, and the
    column's ``ACV_`` and ``NOISE_*``); None where none of them has its
    autocovariance. The returned curve reaches ``lag_window`` seconds."""
    key = f"{ACV_PREFIX}{column}"
    if correlations.empty or key not in correlations or "acf_lags" not in correlations:
        return None
    attrs = list(NOISE_COLUMNS.items())
    periods: list[int] = []
    values: dict[str, list] = {attr: [] for _, attr in attrs}
    grids: dict[bytes, list[tuple[np.ndarray, np.ndarray, float]]] = {}
    for _, row in correlations.iterrows():
        acv = row.get(key)
        if not isinstance(acv, (list, np.ndarray)):
            continue
        periods.append(int(pd.Timestamp(row["timestamp"]).timestamp()))
        for prefix, attr in attrs:
            value = row.get(f"{prefix}{column}")
            if attr == "reason":
                values[attr].append(value if isinstance(value, str) else NO_SERIES)
            elif attr == "form":
                values[attr].append(value if value in FORMS else "")
            elif attr == "lags":
                values[attr].append(int(value) if np.isfinite(_float(value)) else 0)
            else:
                values[attr].append(_float(value))
        if values["reason"][-1] in (NO_SERIES, TOO_FEW_MEASURED):
            continue
        x = np.asarray(row["acf_lags"], np.float32)
        y = np.asarray(acv, float)
        if len(x) == len(y):
            grids.setdefault(x.tobytes(), []).append((x.astype(float), y, values["se"][-1]))
    if not periods:
        return None
    variances = np.asarray(values["noise_variance"], float)
    stds = np.asarray(values["noise_std"], float)
    found = np.isfinite(variances)
    out = WhiteNoise(
        column=column, unit=stored_unit(column), median=len(periods) > 1,
        count=int(found.sum()), periods=tuple(periods),
        variances=tuple(variances.tolist()), stds=tuple(stds.tolist()),
        r0s=tuple(values["r0"]), cs=tuple(values["c"]), fitted_lags=tuple(values["lags"]),
        ses=tuple(values["se"]), reasons=tuple(values["reason"]),
        forms=tuple(values["form"]))
    # The form the reduction fitted them with (one store, one form; the most
    # common one should a view ever mix stores).
    fitted = [f for f in values["form"] if f]
    out.form = max(FORMS, key=fitted.count) if fitted else DEFAULT_FORM
    if found.any():
        out.noise_variance = float(np.median(variances[found]))
        out.noise_std = float(np.median(stds[found]))
    if not grids:
        return out
    # The sampling rate most half-hours share: a median lag by lag is taken
    # over curves on one grid only.
    curves = max(grids.values(), key=len)
    x = curves[0][0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a lag no curve has
        y = np.nanmedian(np.vstack([c[1] for c in curves]), axis=0)
    ahead = x >= 0
    x, y = x[ahead], y[ahead]
    if len(periods) == 1:
        # One half-hour: the fit the reduction made, on its own curve.
        out.fit = LenschowFit(
            noise_variance=values["noise_variance"][0], noise_std=values["noise_std"][0],
            r0=values["r0"][0], c=values["c"][0], lags=values["lags"][0],
            variance=float(y[0]) if len(y) else float("nan"), se=values["se"][0],
            reason=values["reason"][0], form=out.form)
    elif len(x) > 1:
        # The median of n estimates scatters sqrt(pi/2) times as much as
        # their mean: the standard error the median curve's deficit is
        # judged by (an approximation; DESIGN.md D39).
        ses = np.asarray([c[2] for c in curves], float)
        se = (float(np.sqrt(np.pi / 2) * np.nanmedian(ses) / np.sqrt(np.isfinite(ses).sum()))
              if np.isfinite(ses).any() else None)
        out.fit = lenschow_fit(y, 1.0 / (x[1] - x[0]), form=out.form, se=se)
    used = x[1:LAGS + 1]
    out.fit_lags = used[np.isfinite(y[1:LAGS + 1])]
    shown = np.isfinite(y) & (x <= lag_window)
    out.lags, out.autocovariance = x[shown], y[shown]
    return out


def _statistics(series):
    columns = ("Variable", "Unit", "Basis", "Valid", "Missing", "Mean", "Std", "Min", "Q25", "Median", "Q75", "Max", "Skew")
    rows = []
    for trace in series:
        finite = trace.y[np.isfinite(trace.y)]
        if len(finite):
            rows.append((trace.column, trace.unit, trace.basis, len(finite), len(trace.y) - len(finite), float(np.mean(finite)),
                         float(np.std(finite, ddof=1)) if len(finite) > 1 else np.nan,
                         *np.percentile(finite, [0, 25, 50, 75, 100]).tolist(),
                         float(pd.Series(finite).skew()) if len(finite) > 2 else np.nan))
    return columns, tuple(rows)


def read_view(store_dir: Path, request: ViewRequest) -> DiagnosticView:
    """A linked single/pair and single/multiple-period diagnostic selection.

    ``request.progress`` is told how far the read is, stage by stage
    (``report_progress``): biomet, the months of each variable; one interval,
    the summary file, then its variables; many, the summary file (and the
    spectra files of a covariance). Then, with the reduction, the spectra
    and correlation files and the spectra and correlations as they are used;
    the wind view's own stage; last the trace's chunks."""
    req = request
    if not 1 <= len(req.columns) <= 2 or len(set(req.columns)) != len(req.columns):
        raise ValueError("Select one or two distinct variables")
    if req.stream == "hf" and not req.periods:
        raise ValueError("Select at least one interval")
    view = DiagnosticView(selected_count=len(req.periods) if req.stream == "hf" else len(req.months), columns=req.columns)
    store = Store.open(Path(store_dir))
    if req.stream == "biomet":
        series = []
        for c in req.columns:
            parts = []
            for month in counted(req.months, req.progress, UNIT_MONTHS, len(req.months)):
                try:
                    parts.append(read_measurements(store_dir, c, month, "biomet"))
                except ValueError as exc:
                    view.messages.append(str(exc))
            if parts:
                series.append(Trace(c, np.concatenate([p.x for p in parts]),
                                    np.concatenate([p.y for p in parts]), parts[0].unit))
        view.series = tuple(series)
        view.time_axis, view.x_label = True, "Time (UTC)"
        view.used_count = len(req.months) if series else 0
    else:
        metadata = SlotMetadata.from_store(store)
        summary = (read_products(store_dir, "summary", _summary_columns(req.columns, req.logged_columns), req.periods,
                                 req.slot_seconds, progress=req.progress)
                   if req.include_reduction else pd.DataFrame())
        summary = _conditioned(summary, req.condition, metadata, req.slot_seconds)
        view.reduction_ready = not summary.empty
        used = tuple(int(t) for t in _epochs(summary["timestamp"])) if not summary.empty else req.periods
        if len(req.periods) == 1:
            traces = []
            if req.condition != "all":
                stub = pd.DataFrame({"timestamp": pd.to_datetime(req.periods, unit="s", utc=True)})
                if _conditioned(stub, req.condition, metadata, req.slot_seconds).empty:
                    view.messages.append("No interval matches the day/night filter, or site coordinates are missing.")
                    return view
            for c in counted(req.columns, req.progress, UNIT_VARIABLES, len(req.columns)):
                try:
                    traces.append(read_measurements(store_dir, c, req.periods[0], slot_seconds=req.slot_seconds))
                except ValueError as exc:
                    view.messages.append(str(exc))
            view.series = tuple(traces)
            view.used_count = 1 if traces else 0
        elif not summary.empty:
            x = _epochs(summary["timestamp"])
            if req.covariance and len(req.columns) == 2:
                a, b = req.columns
                covariance_key = pair_key("fft_cov", a, b)
                covariance = read_products(store_dir, "spectra", (covariance_key,), used,
                                           req.slot_seconds, progress=req.progress)
                from fluxit.visualization_gaps import covariance_gaps
                view.gaps, available = covariance_gaps(req.columns, req.periods if req.condition == "all" else used, summary, covariance,
                                                      covariance_key, req.slot_seconds)
                if covariance_key in covariance:
                    view.series = (Trace(f"Covariance of {a} and {b}", _epochs(covariance["timestamp"]), pd.to_numeric(covariance[covariance_key], errors="coerce").to_numpy(float),
                                         f"{stored_unit(a)} * {stored_unit(b)}", "Reference interval covariances (fast Fourier transform)"),)
                else:
                    view.messages.append("This pair has no stored fast-Fourier-transform covariance; prepare diagnostics or choose a science-variable pair.")
            else:
                traces = []
                for c in req.columns:
                    if f"mean_{c}" not in summary:
                        continue
                    values = pd.to_numeric(summary[f"mean_{c}"], errors="coerce").to_numpy(float).copy()
                    unrotated = False
                    base, _, handle = c.partition("@")
                    key = {"U": "wind_u_unrot", "V": "wind_v_unrot", "W": "wind_w_unrot"}.get(base)
                    if key and key in summary:
                        for i, t in enumerate(x):
                            md = metadata.flat_at(int(t)) if len(metadata) else {}
                            sonics = [k.split(".")[1] for k, v in md.items() if k.startswith("instrument.")
                                      and k.endswith(".type") and v in ("anemometer", "integrated")]
                            if sonics and handle == sonics[0]:
                                values[i] = _scalar(summary.iloc[i], key)
                                unrotated = True
                    traces.append(Trace(c, x, values, stored_unit(c),
                                        "Pre-rotation reference means" if unrotated else "Reference interval means"))
                view.series = tuple(traces)
            view.time_axis, view.x_label = True, "Interval start (UTC)"
            view.used_count = len(summary)
            if req.covariance and len(req.columns) == 2:
                view.used_count = available
                if view.gaps:
                    view.messages.append(f"Covariance available for {available}/{available + sum(g.count for g in view.gaps)} intervals. "
                                         "Shaded gaps mark unavailable pairs; hover a gap for dates and the stored reason.")
            view.provenance = "Reference reduction: interval means" if not req.covariance else "Reference reduction: interval covariances (fast Fourier transform)"
            if any(t.basis.startswith("Pre-rotation") for t in view.series):
                view.provenance = "Interval means: primary wind before rotation; scalars from reference reduction"
            view.distribution_label = "Distribution of interval means" if not req.covariance else "Distribution of interval covariances"
        elif len(req.periods) > 1:
            view.messages.append("Prepare diagnostics to view interval statistics and ensembles.")
        if req.condition != "all" and not view.used_count:
            view.messages.append("No reduced interval matches this filter; check the period and site coordinates.")
        view.spikes = {c: spikes for c in req.columns
                       if (spikes := spike_counts(c, summary)) is not None}
        if not summary.empty:
            spec_keys =["freq_bins", *[f"S_{c}" for c in req.columns], *[f"fft_var_{c}" for c in req.columns]]
            corr_keys = ["acf_lags", *[f"ACF_{c}" for c in req.columns],
                         *[k for c in req.columns for k in _noise_keys(c)]]
            if len(req.columns) == 2:
                spec_keys += [pair_key(prefix, *req.columns) for prefix in ("Co", "Q")]
                corr_keys += [pair_key("CCF", *req.columns)]
            spectra = read_products(store_dir, "spectra", tuple(spec_keys), used, req.slot_seconds,
                                    progress=req.progress)
            corrs = read_products(store_dir, "correlations", tuple(corr_keys), used,
                                  req.slot_seconds, progress=req.progress)
            _spectral_view(view, req, spectra, corrs, summary, metadata)
            view.noise = {c: noise for c in req.columns
                          if (noise := white_noise(c, corrs, req.lag_window)) is not None}
        if view.spectrum is None:
            view.messages.append("Spectra and correlations use the reference reduction, not the untouched measurement trace. Prepare diagnostics if they are missing; diagnostic flags and auxiliary channels have summaries only.")
        if req.include_wind and (req.include_reduction or len(req.periods) == 1):
            view.wind = wind_view(store_dir, used, req.slot_seconds, progress=req.progress)
    if req.stream == "hf" and req.trace_mode in ("samples", "averages") and not req.covariance:
        selected = used if not summary.empty else req.periods if req.condition == "all" else ()
        if req.trace_mode == "averages" or req.viewport:
            from fluxit.visualization_traces import adaptive_traces
            view.series = adaptive_traces(store_dir, req.columns, selected, req.slot_seconds, req.cancelled, req.trace_mode, req.viewport,
                                          progress=req.progress)
        else:
            view.series = bounded_traces(store_dir, req.columns, selected, req.slot_seconds, req.cancelled,
                                         progress=req.progress)
        view.time_axis, view.x_label = True, "Time (UTC, from the stored record)"
        view.provenance = "Onboarded measurements · " + ("consecutive-sample block means" if req.trace_mode == "averages" else "evenly subsampled") + "; half-hour point budget; gaps retained"
        view.distribution_label = "Distribution of displayed " + ("block means" if req.trace_mode == "averages" else "subsampled measurements")
        view.used_count = len(selected)
    # Means/covariances must also break across nonadjacent intervals.
    elif req.stream == "hf" and view.time_axis:
        view.series = tuple(with_time_gaps(t, req.slot_seconds) for t in view.series)
    return _describe_traces(view)


def _describe_traces(view):
    view.distributions = tuple(distribution(t.column, t.y, relative=len(view.series) == 2) for t in view.series)
    view.summary_columns, view.summary_rows = _statistics(view.series)
    if view.series:
        trace = view.series[0]
        indices = list(range(min(8, len(trace.x))))
        if len(trace.x) > 16:
            indices += list(range(len(trace.x) - 8, len(trace.x)))
        elif len(trace.x) > 8:
            indices += list(range(8, len(trace.x)))
        view.preview_columns = (view.x_label, *[t.column for t in view.series])
        view.preview_rows = tuple((float(trace.x[i]), *[float(t.y[i]) if i < len(t.y) else np.nan for t in view.series]) for i in indices)
    return view


def read_trace_view(store_dir: Path, request: ViewRequest) -> DiagnosticView:
    """Refresh only visible measurements and their distribution, not spectra."""
    from fluxit.visualization_traces import adaptive_traces
    req = request
    store = Store.open(Path(store_dir))
    if req.trace_mode not in ("averages", "samples"):
        raise ValueError("Viewport traces use averages or samples")
    metadata = SlotMetadata.from_store(store)
    stub = pd.DataFrame({"timestamp": pd.to_datetime(req.periods, unit="s", utc=True)})
    selected = _conditioned(stub, req.condition, metadata, req.slot_seconds)
    periods = tuple(int(t) for t in _epochs(selected.timestamp))
    view = DiagnosticView(time_axis=True, x_label="Time (UTC, from the stored record)",
                          selected_count=len(req.periods), used_count=len(periods))
    view.series = adaptive_traces(store_dir, req.columns, periods, req.slot_seconds,
                                 req.cancelled, req.trace_mode, req.viewport, progress=req.progress)
    view.provenance = "Visible measurements: " + ("consecutive-sample block means" if req.trace_mode == "averages" else "evenly subsampled")
    view.distribution_label = "Distribution of the visible " + ("block means" if req.trace_mode == "averages" else "samples")
    return _describe_traces(view)



def with_time_gaps(trace, interval):
    boundaries = np.flatnonzero(np.diff(trace.x) > interval * 1.01) + 1
    if not len(boundaries):
        return trace
    return Trace(trace.column, np.insert(trace.x, boundaries, trace.x[boundaries] - .001),
                 np.insert(trace.y, boundaries, np.nan), trace.unit, trace.basis)


def bounded_traces(store_dir, columns, periods, slot_seconds=1800, cancelled=None, *, progress=None):
    """At most a nominal half-hour of points, plus explicit gap separators.

    Samples are uniformly positioned within their stored five-minute chunk,
    using declared acquisition frequency when available. These are chunk-
    clock coordinates, not a claim that original sample stamps were retained.
    ``progress`` counts the selected periods' chunks, each as it is read
    (``UNIT_CHUNKS``; a chunk the store does not hold counts too).
    """
    if not periods:
        return ()
    periods = tuple(sorted(set(periods)))
    with _READ_LOCK:
        try:
            if cancelled and cancelled():
                return ()
            store = Store.open_for_reading(Path(store_dir))
            metadata = SlotMetadata.from_store(store)
            fs = None
            if len(metadata):
                from fluxit.onboard import resolve_onboard_sampling_frequency
                try:
                    fs = resolve_onboard_sampling_frequency(metadata.assemble(periods[0])[1], {})
                except (ValueError, KeyError):
                    pass
            first = store.read_slot_columns(periods[0], slot_seconds, columns)
            budget = max(1, round(fs * slot_seconds) if fs else len(first))
            chunk_times = sorted({t + k * CHUNK_SECONDS for t in periods
                                  for k in range(slot_seconds // CHUNK_SECONDS)})
            selected_chunks = set(chunk_times)
            total = 0
            for entry in store.manifest.file_index:
                for k, n in enumerate(entry.chunk_rows):
                    if entry.first_chunk_utc + k * CHUNK_SECONDS in selected_chunks:
                        total += n
            stride = max(1, int(np.ceil(total / budget)))
            xs, ys = [], {c: [] for c in columns}
            offset, last_end, gap_pending = 0, None, False
            rates = {}
            for timestamp in counted(chunk_times, progress, UNIT_CHUNKS, len(chunk_times)):
                if cancelled and cancelled():
                    return ()
                frame = store.read_slot_columns(timestamp, CHUNK_SECONDS, columns)
                if frame.empty:
                    continue
                n = len(frame)
                if last_end is not None and timestamp > last_end:
                    gap_pending = True
                indices = np.arange((-offset) % stride, n, stride)
                if len(indices):
                    if gap_pending and xs:
                        xs.append(np.array([timestamp - .001]))
                        for c in columns:
                            ys[c].append(np.array([np.nan]))
                    rate = fs
                    if len(metadata):
                        state = metadata.state_index_at(timestamp)
                        if state not in rates:
                            try:
                                rates[state] = resolve_onboard_sampling_frequency(metadata.assemble(timestamp)[1], {})
                            except (ValueError, KeyError):
                                rates[state] = None
                        rate = rates[state]
                    rate = rate or n / CHUNK_SECONDS
                    xs.append(timestamp + indices / rate)
                    for c in columns:
                        values = pd.to_numeric(frame[c], errors="coerce").to_numpy(float) if c in frame else np.full(n, np.nan)
                        ys[c].append(values[indices])
                    gap_pending = False
                offset += n
                last_end = timestamp + CHUNK_SECONDS
            x = np.concatenate(xs) if xs else np.array([])
            return tuple(Trace(c, x, np.concatenate(ys[c]) if ys[c] else np.array([]), stored_unit(c),
                               f"Onboarded samples, every {stride}th point") for c in columns)
        finally:
            close_open_handles()


def wind_view(store_dir: Path, periods: tuple[int, ...],
              slot_seconds: int = DEFAULT_SLOT_SECONDS, *, progress=None) -> dict:
    """Logged component scatter, or reference-reduction wind/plane diagnostics.

    Existing validated planar-fit assessment owns the fit and its selection.
    The view never applies a fit or changes the pipeline's rotation method.
    ``progress`` counts the three wind components of one interval
    (``UNIT_VARIABLES``), or the summary file of many.

    Of many, every angle is from geographic north (``wd`` is the summary's
    WD; ``sector_edges`` bin it): ``plane_sector_edges`` are where the
    preview's twelve planar-fit sectors start, fitted in their own frame
    (magnetic) and turned by ``declination`` (D, degrees east) to be drawn.
    """
    from fluxit.slot_metadata import SlotMetadata
    from fluxit.steps.flux.planar_fit_assessment import (
        PlanarFitConfig,
        describe,
        planar_fit_assessment,
    )
    from fluxit.steps.flux.planar_fit_io import (
        load_slots,
        sector_directions,
        slot_declinations,
    )

    store = Store.open(Path(store_dir))
    if len(periods) == 1:
        cols = store.manifest.column_schema
        u = next((c for c in cols if c.startswith("U@")), None)
        handle = u.partition("@")[2] if u else ""
        names = (u, f"V@{handle}", f"W@{handle}")
        if not u or not all(c in cols for c in names):
            return {}
        try:
            traces = [read_measurements(store_dir, c, periods[0])
                      for c in counted(names, progress, UNIT_VARIABLES, len(names))]
        except ValueError:
            return {}
        n = min(len(t.y) for t in traces)
        data = np.column_stack([t.y[:n] for t in traces])
        data = data[np.isfinite(data).all(axis=1)]
        if len(data) < 3:
            return {}
        means = data.mean(axis=0)
        lines = []
        for axis in (0, 1):
            if np.std(data[:, axis]) > 0:
                fit = np.polyfit(data[:, axis], data[:, 2], 1)
                x = np.array([data[:, axis].min(), data[:, axis].max()])
                lines.append((x, np.polyval(fit, x)))
            else:
                lines.append(None)
        step = max(1, len(data) // 3000)
        return {"mode": "single", "u": data[::step, 0], "v": data[::step, 1], "w": data[::step, 2],
                "lines": lines, "text": f"Logged wind components, instrument {handle}; before reference reduction. "
                f"Mean U/V/W: {means[0]:.3g}, {means[1]:.3g}, {means[2]:.3g} m/s. "
                f"Yaw: {np.degrees(np.arctan2(means[1], means[0])):.2f} deg; "
                f"pitch: {np.degrees(np.arctan2(means[2], np.hypot(means[0], means[1]))):.2f} deg. "
                "Lines show component regressions; this preview applies no rotation."}
    keys = ("wind_u_unrot", "wind_v_unrot", "wind_w_unrot", "wind_direction", "wind_speed")
    # Sigma is read for the same sonic whose unrotated means the reduction
    # records. Additional sonic channels are not silently mixed into it.
    w = next((c for c in store.manifest.column_schema if c.startswith("W@")), None)
    summary = read_products(store_dir, "summary", (*keys, f"std_{w}"), periods, slot_seconds,
                            progress=progress)
    if summary.empty or not all(c in summary for c in keys[:4]):
        return {}
    ts, u, v, vertical, wd = load_slots(summary)
    valid = np.isfinite(u) & np.isfinite(v) & np.isfinite(vertical) & np.isfinite(wd)
    if not np.any(valid):
        return {}
    ts, u, v, vertical, wd = [a[valid] for a in (ts, u, v, vertical, wd)]
    sigma = pd.to_numeric(summary.get(f"std_{w}", pd.Series(np.nan, index=summary.index)), errors="coerce").to_numpy(float)[valid]
    # The rose is in geographic north (WD, the summary's wind_direction);
    # the planar fit's sectors are in its sector frame, magnetic by default,
    # so the preview bins the slots by their magnetic direction as the
    # assessment does and turns its sector edges by D to be drawn (fluxit-240).
    pf_cfg = PlanarFitConfig(n_sectors=12, periods="whole")
    metadata = SlotMetadata.from_store(store)
    declination = slot_declinations(ts, metadata)
    radians = np.deg2rad(wd)
    valid_sigma = np.isfinite(sigma) & (sigma >= 0)
    bins = np.linspace(0, 360, 13)
    counts, _ = np.histogram(wd % 360, bins)
    result = planar_fit_assessment(ts.astype(int), u, v, vertical,
                                   sector_directions(ts, wd, metadata, pf_cfg.sector_frame),
                                   cfg=pf_cfg)
    d = float(np.median(declination)) if pf_cfg.sector_frame == "magnetic" else 0.0
    plane_edges = np.mod(pf_cfg.sector_offset_deg + bins[:-1] + d, 360.0)
    return {"mode": "ensemble", "wd": wd, "mean_w": vertical,
            "polar_x": sigma[valid_sigma] * np.sin(radians[valid_sigma]),
            "polar_y": sigma[valid_sigma] * np.cos(radians[valid_sigma]),
            "sector_edges": bins, "sector_counts": counts,
            "declination": d, "plane_sector_edges": plane_edges,
            "text": "Pre-rotation reference-reduction wind. Sector counts describe this selection. "
            "The existing FluxIT planar-fit assessment below is a preview and is not applied to a pipeline.\n" + describe(result)}


def read_meteo(store_dir: Path, months: tuple[str, ...] = (), *, progress=None) -> DiagnosticView:
    """All numeric biomet channels at native cadence, for linked small multiples.

    ``progress`` counts the month files read (``UNIT_MONTHS``)."""
    with _READ_LOCK:
        store = Store.open_for_reading(Path(store_dir))
        frame = store.read_biomet(list(months) if months else None,
                                  progress=None if progress is None else
                                  (lambda done, total: progress(done, total, UNIT_MONTHS)))
        view = DiagnosticView(time_axis=True, x_label="Time (UTC)", selected_count=len(months))
        if frame.empty:
            view.messages.append("No weather or soil measurements are onboarded for this selection.")
            return view
        x = pd.to_numeric(frame[BIOMET_TS_START], errors="coerce").to_numpy(float)
        traces = []
        for c in store.manifest.biomet_column_schema:
            if c in frame:
                y = pd.to_numeric(frame[c], errors="coerce").to_numpy(float)
                if np.isfinite(y).any():
                    traces.append(Trace(c, x, y, store.manifest.biomet_units.get(c, "")))
        view.series = tuple(traces)
        view.used_count = len(frame)
        view.provenance = "Onboarded weather and soil, at their recorded cadence"
        return view
