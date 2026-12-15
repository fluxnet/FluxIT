"""Read-only time maps and exploratory summaries for plotting clients.

This module consumes stored reference products. It never changes a recipe,
assessment, metadata or measurements. Missing cells remain missing.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.integrate import cumulative_trapezoid

from fluxit.slot_metadata import SlotMetadata
from fluxit.store import DEFAULT_ASSESSMENT_NAME, DEFAULT_SLOT_SECONDS, Store
from fluxit.timeline import _resolve_utc_offset_and_source
from fluxit.visualization import (
    UNIT_ASSESSMENT_CLASSES,
    UNIT_CORRELATIONS,
    UNIT_METADATA_CHANGES,
    UNIT_SPECTRA,
    Ensemble,
    Trace,
    ViewRequest,
    _conditioned,
    _epochs,
    available_periods,
    counted,
    ensemble,
    pair_key,
    read_products,
    read_view,
    stored_unit,
)


@dataclass(frozen=True)
class MetadataEvent:
    timestamp: int
    changes: tuple[tuple[str, str, str], ...]


@dataclass
class Map:
    title: str
    x_edges: np.ndarray
    y_edges: np.ndarray
    values: np.ndarray  # rows by Y, columns by time
    label: str
    rows: tuple[str, ...] = ()
    y_label: str = ""
    log_y: bool = False
    signed: bool = False
    members: tuple[tuple[int, ...], ...] = ()
    counts: np.ndarray | None = None
    cell_members: dict = field(default_factory=dict)
    column: str = ""
    levels: tuple[float, float] | None = None
    default_x_range: tuple[float, float] | None = None
    # Seconds east of UTC of the clock the columns are days of (the daily
    # pattern's station local standard time); x_edges stay UTC instants.
    # None: UTC days, or not a day map.
    clock_offset: float | None = None


@dataclass
class CurvePanel:
    title: str
    traces: tuple[Trace, ...]
    x_label: str
    y_label: str
    log_x: bool = False
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    counts: np.ndarray | None = None
    time_axis: bool = False
    ensemble: Ensemble | None = None


@dataclass
class Overview:
    title: str
    caption: str
    maps: list[Map] = field(default_factory=list)
    curves: list[CurvePanel] = field(default_factory=list)
    events: tuple[MetadataEvent, ...] = ()
    messages: list[str] = field(default_factory=list)
    table_columns: tuple[str, ...] = ()
    table_rows: tuple[tuple, ...] = ()
    scatter: dict = field(default_factory=dict)
    quality_scores: tuple[str, ...] = ()


def metadata_events(store_dir: Path, start=None, end=None, *, progress=None) -> tuple[MetadataEvent, ...]:
    """Changes actually resolved at onboarding, dated at their first slot.

    The initial state is not a change. Pending journal edits are deliberately
    excluded: a store describes the metadata with which it was onboarded.
    ``progress`` counts the slots where the state changes, each as it is
    compared (``UNIT_METADATA_CHANGES``), once the timeline is read.
    """
    md = SlotMetadata.from_store(Store.open(Path(store_dir)))
    times = np.asarray(md.timestamps, dtype=np.int64)
    if len(times) < 2:
        if progress is not None:
            progress(0, 0, UNIT_METADATA_CHANGES)
        return ()
    # Each slot compared with the one before it, as each reads its metadata.
    # Two slots read under the same state cannot differ, so only the slots
    # whose state index changes are compared, and each pair of states once.
    states = md.state_indices_at(times)
    later = np.flatnonzero(states[1:] != states[:-1]) + 1
    if start is not None:
        later = later[times[later] >= start]
    if end is not None:
        later = later[times[later] <= end]
    compared: dict[tuple[int, int], tuple[tuple[str, str, str], ...]] = {}
    result = []
    for k in counted(later, progress, UNIT_METADATA_CHANGES, len(later)):
        pair = (int(states[k - 1]), int(states[k]))
        if pair not in compared:
            compared[pair] = _state_changes(md.state(pair[0]), md.state(pair[1]))
        if compared[pair]:
            result.append(MetadataEvent(int(times[k]), compared[pair]))
    return tuple(result)


def _state_changes(previous: dict, current: dict) -> tuple[tuple[str, str, str], ...]:
    """The site, station, instrument and variable keys that differ, sorted."""
    keys = sorted(k for k in previous.keys() | current.keys()
                  if k.startswith(("site.", "station.", "instrument.", "vid.")))
    return tuple((k, str(previous.get(k, "")), str(current.get(k, "")))
                 for k in keys if previous.get(k) != current.get(k))


def _grid(periods, slot=1800, limit=1024):
    periods = np.asarray(sorted(set(periods)), dtype=np.int64)
    if not len(periods):
        raise ValueError("Select at least one interval")
    step = max(slot, int(np.ceil((periods[-1] - periods[0] + slot) / (limit * slot))) * slot)
    edges = np.arange(periods[0], periods[-1] + slot + step, step, dtype=float)
    if len(edges) < 2:
        edges = np.array([periods[0], periods[0] + step], float)
    indices = np.minimum(np.searchsorted(edges, periods, side="right") - 1, len(edges) - 2)
    members = tuple(tuple(int(t) for t in periods[indices == i]) for i in range(len(edges) - 1))
    return edges, members


def _bin_rows(times, matrix, edges):
    """Finite means and contributor counts; empty/invalid cells are NaN."""
    matrix = np.asarray(matrix, float)
    values = np.full((matrix.shape[0], len(edges) - 1), np.nan)
    counts = np.zeros_like(values, dtype=int)
    bins = np.searchsorted(edges, times, side="right") - 1
    inside = np.flatnonzero((bins >= 0) & (bins < values.shape[1]))
    if not len(inside):
        return values, counts
    # Columns grouped by cell, each cell's in time order (a stable sort).
    # Cells with the same number of members are summed together as one
    # (rows, cells, members) block along its last axis: each cell is then
    # summed exactly as its own columns alone are, bit for bit (numpy sums a
    # run pairwise, which np.add.reduceat and np.bincount do not).
    inside = inside[np.argsort(bins[inside], kind="stable")]
    cells, starts, sizes = np.unique(bins[inside], return_index=True, return_counts=True)
    part = matrix[:, inside]
    finite = np.isfinite(part)
    filled = np.where(finite, part, 0)
    for size in np.unique(sizes):
        which = np.flatnonzero(sizes == size)
        columns = starts[which][:, None] + np.arange(size)
        n = finite[:, columns].sum(axis=2)
        means = np.full(n.shape, np.nan)
        np.divide(filled[:, columns].sum(axis=2), n, out=means, where=n > 0)
        counts[:, cells[which]] = n
        values[:, cells[which]] = means
    return values, counts


def _summary(store_dir, periods, columns, condition, slot_seconds=DEFAULT_SLOT_SECONDS, progress=None):
    summary = read_products(store_dir, "summary", tuple(columns), periods, slot_seconds,
                            progress=progress)
    md = SlotMetadata.from_store(Store.open(Path(store_dir)))
    return _conditioned(summary, condition, md, slot_seconds)


def _schema(store_dir, slot_seconds=DEFAULT_SLOT_SECONDS):
    path = Store(Path(store_dir)).reduction_dir_for(slot_seconds) / "summary.parquet"
    return pq.read_schema(path).names if path.is_file() else []


def quality_view(store_dir, periods, *, include_reduction=True, fill_gaps=True, qc_metric="",
                 slot_seconds=DEFAULT_SLOT_SECONDS, progress=None):
    """Stored coverage, valid reference samples and unclassified QC scores.

    ``progress`` counts the metadata changes, then the summary file (when
    the reduction is included and present)."""
    store = Store.open(Path(store_dir))
    edges, members = _grid(periods)
    view = Overview("Data quality", "Onboarded coverage and reference-reduction quality. Grey cells have no result; scores retain their recorded scale. Grouped time cells average finite interval values.")
    view.events = metadata_events(store_dir, min(periods), max(periods), progress=progress)
    occupied = np.fromiter(set(available_periods(store_dir)), dtype=np.int64)
    # Bound a very long record without allocating its entire half-hour grid.
    if fill_gaps and (max(periods) - min(periods)) / 1800 + 1 > 200000:
        raise ValueError("Select a shorter range for a quality map (at most 200,000 intervals).")
    coverage_times = np.arange(min(periods), max(periods) + 1800, 1800) if fill_gaps else np.asarray(periods)
    coverage, counts = _bin_rows(coverage_times, np.where(np.isin(coverage_times, occupied), 100., 0.)[None, :], edges)
    view.maps.append(Map("Onboarded intervals", edges, np.array([0., 1.]), coverage,
                         "Coverage (%)", ("Onboarded",), members=members, counts=counts, levels=(0., 100.)))
    schema = _schema(store_dir, slot_seconds) if include_reduction else []
    columns = list(store.manifest.column_schema)
    fields = [f"{prefix}_{c}" for c in columns for prefix in ("n_valid", "n_total")]
    qc = [c for c in schema if c.startswith("qc_")]
    view.quality_scores = tuple(qc)
    frame = (read_products(store_dir, "summary", tuple(fields + qc), tuple(periods), slot_seconds,
                           progress=progress)
             if schema else pd.DataFrame())
    if frame.empty:
        view.messages.append("Prepare diagnostics to see valid sample percentages and recorded quality-control scores.")
        return view
    times = _epochs(frame.timestamp)
    matrix, labels = [], []
    for c in columns:
        a, b = f"n_valid_{c}", f"n_total_{c}"
        if a in frame and b in frame:
            valid, total = np.asarray(frame[a], float), np.asarray(frame[b], float)
            ratio = np.full(len(frame), np.nan)
            np.divide(100 * valid, total, out=ratio, where=total > 0)
            matrix.append(ratio)
            labels.append(c)
    if matrix:
        data, counts = _bin_rows(times, matrix, edges)
        view.maps.append(Map("Valid samples after reference processing", edges, np.arange(len(labels) + 1), data,
                             "Valid samples (%)", tuple(labels), members=members, counts=counts, levels=(0., 100.)))
    # QC fields do not share units or pass thresholds: separate charts prevent
    # interpreting a common colour as a common pass/fail decision.
    for key in (c for c in qc if c == qc_metric):
        values = pd.to_numeric(frame[key], errors="coerce").to_numpy(float)
        if np.isfinite(values).any():
            data, counts = _bin_rows(times, [values], edges)
            view.maps.append(Map(key, edges, np.array([0., 1.]), data, "Recorded score", (key,), members=members, counts=counts))
    return view


def _lag_traces(summary, col, times):
    """The lag panel's traces for one gas column: the candidate peak, the
    applied shift and, where the slot's lag fell back, the fallback.

    A slot falls back when the covariance peak sat on the search window's
    edge or there was no covariance at all; ``timelag_actual`` then holds
    that edge or the fallback itself, not a peak, so it is not drawn as a
    candidate. The summary keeps ``timelag_method``, not the step's
    ``TIMELAG_DECISION``: the reduction's recipe pins plain covmax without
    inheritance, under which method ``default`` is exactly the decisions
    ``edge_nominal`` and ``nocov_nominal`` (``optimized_default`` is the same
    fallback under ``optimized``). The fallback trace carries the lag applied
    in those slots; the applied trace keeps every slot.
    """
    def numbers(kind):
        return pd.to_numeric(summary[f"timelag_{kind}_{col}"], errors="coerce").to_numpy(float)

    method_key = f"timelag_method_{col}"
    fell_back = (summary[method_key].astype(str).str.endswith("default").to_numpy(bool)
                 if method_key in summary else np.zeros(len(summary), bool))
    traces = []
    if f"timelag_actual_{col}" in summary:
        traces.append(Trace(f"actual · {col}", times, np.where(fell_back, np.nan, numbers("actual")), "s"))
    if f"timelag_applied_{col}" in summary:
        applied = numbers("applied")
        traces.append(Trace(f"applied · {col}", times, applied, "s"))
        if fell_back.any():
            traces.append(Trace(f"fallback · {col}", times, np.where(fell_back, applied, np.nan), "s"))
    return tuple(traces)


def temporal_view(store_dir, request):
    req = request
    cols = req.columns
    pair = len(cols) == 2
    power = pair_key("Co", *cols) if pair else f"S_{cols[0]}"
    corr = pair_key("CCF", *cols) if pair else f"ACF_{cols[0]}"
    view = Overview("Spectral and lag maps", "Stored reference products over time. Cospectral colours retain sign; cospectra are lag-compensated, cross-correlations are taken before the time-lag compensation, so a cross-correlation peaks at the lag the reduction found. An interval whose lag fell back (no covariance peak inside the search window) is drawn as a fallback, not as a candidate peak.")
    edges, _members = _grid(req.periods)
    fields = [f"timelag_{kind}_{c}" for c in cols for kind in ("actual", "applied", "method")]
    summary = (_summary(store_dir, req.periods, fields, req.condition, req.slot_seconds, req.progress)
               if req.include_reduction else pd.DataFrame())
    if summary.empty:
        view.messages.append("Prepare diagnostics, or choose intervals matching the filter.")
        return view
    times = _epochs(summary.timestamp)
    periods = tuple(int(t) for t in times)
    for product, key, coordinate, log, title in (("spectra", power, "freq_bins", True, "Cospectral power" if pair else "Spectral power"),
                                                 ("correlations", corr, "acf_lags", False, "Cross-correlation before time-lag compensation" if pair else "Autocorrelation")):
        frame = read_products(store_dir, product, (key, coordinate), periods, req.slot_seconds,
                              progress=req.progress)
        curves = []
        unit = UNIT_SPECTRA if product == "spectra" else UNIT_CORRELATIONS
        for _, row in counted(frame.iterrows(), req.progress, unit, len(frame)):
            if key not in row:
                continue
            x, y = np.asarray(row[coordinate], float), np.asarray(row[key], float)
            if len(x) != len(y):
                continue
            if not log:
                if pair:
                    from fluxit.xspectra import pair_order
                    if cols[0] != pair_order(*cols)[0]:
                        x, y = -x[::-1], y[::-1]
                keep = np.abs(x) <= req.lag_window
                if not pair:
                    keep &= x >= 0
                x, y = x[keep], y[keep]
            curves.append(Trace(str(int(pd.Timestamp(row.timestamp).timestamp())), x, y))
        common = ensemble(curves, log_x=log)
        if common is None:
            view.messages.append(f"No stored {title.lower()} for this selection.")
            continue
        grid = common.x
        matrix = np.asarray([np.interp(np.log10(grid) if log else grid,
                                      np.log10(t.x) if log else t.x, t.y) for t in common.traces]).T
        if len(grid) < 2:
            continue
        coords = np.log10(grid) if log else grid
        y_edges = np.r_[coords[0] - (coords[1] - coords[0]) / 2,
                        (coords[:-1] + coords[1:]) / 2, coords[-1] + (coords[-1] - coords[-2]) / 2]
        data, counts = _bin_rows(np.array([int(t.column) for t in common.traces]), matrix, edges)
        actual_times = np.array([int(t.column) for t in common.traces])
        bins = np.searchsorted(edges, actual_times, side="right") - 1
        actual_members = tuple(tuple(int(t) for t in actual_times[bins == i]) for i in range(len(edges) - 1))
        view.maps.append(Map(title, edges, y_edges, data, "Signed f Co(f)" if log and pair else "f S(f)" if log else "Correlation",
                             y_label="Frequency (Hz)" if log else "Lag (s)", log_y=log, signed=pair, members=actual_members, counts=counts))
    for col in cols:
        traces = _lag_traces(summary, col, times)
        if traces:
            view.curves.append(CurvePanel(f"Candidate and applied lag · {col}", traces, "Interval start (UTC)", "Lag (s)", time_axis=True))
    view.events = metadata_events(store_dir, min(req.periods), max(req.periods), progress=req.progress)
    return view


def _selected_series(store_dir, req):
    view = read_view(store_dir, req)
    return view.series, view.messages


def _zone(offset_seconds: float) -> str:
    """``UTC+01:00`` for 3600 s; ``UTC-05:30`` for -19800 s."""
    minutes = round(offset_seconds / 60)
    sign = "-" if minutes < 0 else "+"
    return f"UTC{sign}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}"


def _station_clock(store_dir, times):
    """``(offset_seconds, note, inferred)``: the station's local standard
    time offset in force at ``times``, resolved from the store's metadata
    timeline (the slot's own state; before the first slot, the first's) as
    the output resolves it (``timeline._resolve_utc_offset``, which
    ``run._site_utc_offset_s`` calls): ``Site.utc_offset`` where a state
    declares it, else the standard-time offset of the time zone at
    ``Site.latitude`` / ``Site.longitude``. ``inferred`` is True when any
    state's offset came from the position. The reader has the store, not a
    project, so the deprecated ``time.input_timezone`` is not consulted
    (D12901).

    None, with a note saying why, when the timeline does not give one offset
    for the whole selection: no timeline, a state with neither the offset
    nor a position it can be inferred from, or an offset that changes within
    the selection. A daily pattern then stays on UTC rather than mix two
    clocks in one hour-of-day axis. The note goes in the caption, not the
    messages: a client shows messages as the station's information line,
    and a store without an offset is not a fault.
    """
    times = np.asarray(times, float)
    times = times[np.isfinite(times)]
    if not len(times):
        return None, "", False
    metadata = SlotMetadata.from_store(Store.open_for_reading(Path(store_dir)))
    if not len(metadata):
        return None, "the store's metadata gives no station UTC offset", False
    stamps = np.asarray(metadata.timestamps, np.int64)
    rows = np.unique(np.clip(np.searchsorted(stamps, times, side="right") - 1, 0, None))
    offsets, inferred = set(), False
    for state in {metadata.state_index_at(int(stamps[r])) for r in rows}:
        flat = {k: v for k, v in metadata.state(state).items()
                if v is not None and not (isinstance(v, float) and not np.isfinite(v))}
        try:
            offset, source = _resolve_utc_offset_and_source(flat)
        except ValueError:
            return None, "the store's metadata gives no station UTC offset for this selection", False
        offsets.add(offset.total_seconds())
        inferred |= source is not None
    if len(offsets) > 1:
        zones = ", ".join(_zone(o) for o in sorted(offsets))
        return None, f"the station's UTC offset changes within this selection ({zones})", False
    return offsets.pop(), "", inferred


def _bounded(req):
    """``(request, (start, end) or None)``: the request's bounds checked,
    and a biomet request that names no months given the UTC months the
    bounds span (``[start, end)``)."""
    if not req.bounds:
        return req, None
    try:
        low, high = (float(b) for b in req.bounds)
    except (TypeError, ValueError):
        raise ValueError("Bounds are (start, end) in UTC epoch seconds") from None
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError("Bounds are (start, end) in UTC epoch seconds, start before end")
    if req.stream == "biomet" and not req.months:
        first, last = pd.to_datetime([low, high - 1], unit="s")
        months = tuple(pd.period_range(first, last, freq="M").strftime("%Y-%m"))
        req = replace(req, months=months)
    return req, (low, high)


def diurnal_view(store_dir, req):
    view = Overview("Diurnal and seasonal patterns", "Daily cycles show median and 10–90% ranges; daily heatmap cells show finite means of interval quantities or native biomet observations. Hover for counts.")
    # A daily/seasonal summary must never interpret HF sample indices as dates.
    if req.stream == "hf" and len(req.periods) < 2:
        view.messages.append("Select a range or the whole record to compare daily cycles.")
        return view
    req, window = _bounded(req)
    traces, messages = _selected_series(store_dir, req)
    view.messages.extend(messages)
    if window is not None:
        low, high = window
        traces = [replace(t, x=np.asarray(t.x, float)[keep], y=np.asarray(t.y, float)[keep])
                  for t in traces for keep in [(np.asarray(t.x, float) >= low) & (np.asarray(t.x, float) < high)]]
        traces = [t for t in traces if len(t.x)]
        if not traces and not view.messages:
            view.messages.append("No observations inside this period.")
    # The station's clock: a local day binned on UTC days splits into two
    # columns (walk finding 075/64). Map edges stay UTC instants -- those of
    # the station's local midnights -- so every Map's x is one time base.
    offset, note, inferred = _station_clock(
        store_dir, np.concatenate([np.asarray(t.x, float) for t in traces]) if traces else ())
    zone = "UTC" if offset is None else _zone(offset)
    clock = (f"Station local standard time ({zone}, inferred from the station's position)." if offset is not None and inferred
             else f"Station local standard time ({zone})." if offset is not None
             else f"UTC clock: {note}." if note else "UTC clock.")
    view.caption = f"{clock} {view.caption}"
    shift = offset or 0.
    hour_label = f"Hour ({zone})"
    for t in traces:
        local = np.asarray(t.x, float) + shift
        dates = pd.to_datetime(local, unit="s", utc=True)
        hours = (dates.hour * 2 + dates.minute // 30).to_numpy(int)
        valid = np.isfinite(t.y)
        median, lo, hi = (np.full(48, np.nan) for _ in range(3))
        count = np.zeros(48, int)
        for hour in range(48):
            values = t.y[(hours == hour) & valid]
            count[hour] = len(values)
            if len(values):
                lo[hour], median[hour], hi[hour] = np.percentile(values, [10, 50, 90])
        view.curves.append(CurvePanel(t.column, (Trace(t.column, np.arange(48) / 2, median, t.unit),), hour_label, t.unit or "Value", lower=lo, upper=hi, counts=count))
        day = np.floor(local / 86400) * 86400
        first, last = day.min(), day.max()
        step = max(86400, np.ceil((last - first + 86400) / (512 * 86400)) * 86400)
        edges = np.arange(first, last + 86400 + step, step) - shift
        sums = np.zeros((48, len(edges) - 1))
        counts = np.zeros_like(sums, dtype=int)
        bins = np.searchsorted(edges, t.x, side="right") - 1
        valid = np.isfinite(t.y) & (bins >= 0) & (bins < sums.shape[1])
        np.add.at(sums, (hours[valid], bins[valid]), t.y[valid])
        np.add.at(counts, (hours[valid], bins[valid]), 1)
        values = np.full_like(sums, np.nan)
        np.divide(sums, counts, out=values, where=counts > 0)
        cell_members = {}
        if req.stream == "hf":
            grouped = pd.DataFrame({"timestamp": t.x[valid], "cell": hours[valid] * counts.shape[1] + bins[valid]}).groupby("cell")["timestamp"].unique()
            cell_members = {(int(cell) // counts.shape[1], int(cell) % counts.shape[1]): tuple(int(x) for x in stamps)
                            for cell, stamps in grouped.items()}
        view.maps.append(Map(f"Daily pattern · {t.column}", edges, np.arange(49) / 2, values, t.unit or "Value",
                             y_label=hour_label, counts=counts, cell_members=cell_members, column=t.column,
                             clock_offset=offset))
    return view


def relationship_view(store_dir, req):
    view = Overview("Relationships", "Paired finite observations only. High-frequency data use samples for one interval, reference means for many; no fit or processing choice is applied.")
    if len(req.columns) != 2:
        view.messages.append("Enable Compare two variables and select a second variable.")
        return view
    traces, messages = _selected_series(store_dir, req)
    view.messages.extend(messages)
    if len(traces) != 2:
        return view
    a, b = traces
    frame = pd.DataFrame({"t": a.x, "x": a.y}).merge(pd.DataFrame({"t": b.x, "y": b.y}), on="t", how="inner")
    frame = frame[np.isfinite(frame.x) & np.isfinite(frame.y)]
    if frame.empty:
        view.messages.append("No finite paired observations in this selection.")
        return view
    x, y = frame.x.to_numpy(), frame.y.to_numpy()
    density, xe, ye = np.histogram2d(x, y, bins=min(60, max(8, int(np.sqrt(len(x))))))
    members = []
    indices = np.clip(np.searchsorted(xe, x, side="right") - 1, 0, len(xe) - 2)
    # Membership per density cell enables exact linked interval selection for
    # summaries; single-slot HF samples all belong to that same interval.
    yi = np.clip(np.searchsorted(ye, y, side="right") - 1, 0, len(ye) - 2)
    cell_ids = yi * (len(xe) - 1) + indices
    grouped = frame.groupby(cell_ids)["t"].unique() if req.stream == "hf" and len(req.periods) > 1 else {}
    for cell in range((len(ye) - 1) * (len(xe) - 1)):
        if req.stream != "hf":
            members.append(())
        elif len(req.periods) == 1:
            members.append((int(req.periods[0]),) if density.T.flat[cell] > 0 else ())
        else:
            members.append(tuple(sorted(int(t) for t in grouped.get(cell, ()))))
    view.scatter = {"x": x[::max(1, len(x) // 10000)], "y": y[::max(1, len(y) // 10000)],
                    "density": density.T, "x_edges": xe, "y_edges": ye, "members": tuple(members),
                    "x_label": f"{a.column} · {a.unit}", "y_label": f"{b.column} · {b.unit}"}
    view.table_columns = ("Paired observations", "Pearson r", "X mean", "Y mean")
    r = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else np.nan
    view.table_rows = ((len(x), r, float(x.mean()), float(y.mean())),)
    return view


def binned_ogive(frequency, weighted_power):
    """Approximate signed tail integral over observed finite bin centres.

    Stored power is f*S(f) or f*Co(f), so integrate against ln(f).
    No normalization to the FFT covariance, no invented DC/Nyquist tails.
    The endpoint is zero at the highest observed centre, not at Nyquist.
    """
    f, p = np.asarray(frequency, float), np.asarray(weighted_power, float)
    keep = np.isfinite(f) & np.isfinite(p) & (f > 0)
    f, p = f[keep], p[keep]
    order = np.argsort(f)
    f, p = f[order], p[order]
    f, unique = np.unique(f, return_index=True)
    p = p[unique]
    if len(f) < 2:
        return f, np.full(len(f), np.nan)
    tail = -cumulative_trapezoid(p[::-1], np.log(f[::-1]), initial=0)[::-1]
    return f, tail


def ogive_view(store_dir, req):
    if req.ogive_normalization not in ("fft", "integral"):
        raise ValueError("Ogive normalization must be fft or integral")
    view = Overview("Binned ogives", "Approximate signed cumulative integral over finite observed bin centres, interpolating between them. Excludes unobserved low/high-frequency tails; not an exact full-spectrum covariance.")
    if not req.include_reduction:
        view.messages.append("Wait for diagnostic preparation to finish.")
        return view
    summary = _summary(store_dir, req.periods, (), req.condition, req.slot_seconds, req.progress)
    if summary.empty:
        view.messages.append("Prepare diagnostics, or choose intervals matching the filter.")
        return view
    pair = len(req.columns) == 2
    key = pair_key("Co", *req.columns) if pair else f"S_{req.columns[0]}"
    denominator = pair_key("fft_cov", *req.columns) if pair else f"fft_var_{req.columns[0]}"
    frame = read_products(store_dir, "spectra", ("freq_bins", key, denominator,
                          *[f"fft_var_{c}" for c in req.columns]), tuple(int(t) for t in _epochs(summary.timestamp)),
                          req.slot_seconds, progress=req.progress)
    traces = []
    skipped = 0
    for _, row in counted(frame.iterrows(), req.progress, UNIT_SPECTRA, len(frame)):
        if key in row:
            x, y = binned_ogive(row.freq_bins, row[key])
            if req.normalize_ogive:
                if req.ogive_normalization == "integral":
                    scale = y[0] if len(y) else np.nan
                    variance_scale = np.sum(np.abs(np.diff(y))) if len(y) else np.nan
                else:
                    scale = row.get(denominator, np.nan)
                    variance_scale = np.sqrt(abs(np.prod([row.get(f"fft_var_{c}", np.nan) for c in req.columns]))) if pair else abs(scale)
                if not np.isfinite(scale) or scale == 0 or (pair and np.isfinite(variance_scale) and abs(scale) <= variance_scale * 1e-12) or (not pair and scale < 0):
                    skipped += 1
                    continue
                y = y / scale
            traces.append(Trace(str(row.timestamp), x, y))
    group = ensemble(traces, log_x=True, common_domain=False)
    if group:
        unit = ("Fraction of integral" if req.ogive_normalization == "integral" else "Fraction of covariance" if pair else "Fraction of variance") if req.normalize_ogive else " × ".join(stored_unit(c) for c in req.columns) if pair else f"({stored_unit(req.columns[0])})²"
        group.x_label, group.y_label = "Frequency (Hz)", unit
        view.curves.append(CurvePanel("Median binned ogive", (Trace(key, group.x, group.median, unit),), "Frequency (Hz)", unit,
                                     log_x=True, lower=group.bands[0][2], upper=group.bands[0][3], counts=group.counts, ensemble=group))
        if np.any(group.counts != group.contributors):
            view.caption += (f" Available intervals contribute at each frequency without extrapolation: "
                             f"{group.counts[0]} of {group.contributors} at the lowest frequency; "
                             f"{group.counts.min()}–{group.counts.max()} across the band.")
    else:
        view.messages.append("No stored spectral product for these variables.")
    if req.normalize_ogive:
        if req.ogive_normalization == "integral":
            view.caption += " Each interval is divided by the signed total of this same displayed spectral estimate, so its low-frequency endpoint is one. This is the represented binned Welch band; it is not the variance or covariance of the full-record fast Fourier transform."
        else:
            view.caption += " Each interval is divided by its stored fast-Fourier-transform variance or signed covariance. The endpoint is not forced to one: the Welch estimator, missing tails and bin approximation differ from that full-record statistic."
    if skipped:
        view.messages.append(f"{skipped} interval(s) omitted: missing or near-zero normalization (co)variance.")
    return view


def read_overview(store_dir, request: ViewRequest, kind: str, *, fill_gaps=True, qc_metric="",
                  assessment=DEFAULT_ASSESSMENT_NAME):
    """``assessment`` names the station's spectral assessment the
    ``assessment`` overview shows, at the request's averaging period
    (``ViewRequest.slot_seconds``); the default is the one a pipeline that
    names none uses.

    ``request.progress`` is told how far each view's read is, stage by stage
    (``visualization.report_progress``): quality, metadata changes then the
    summary file; temporal, the summary file, then spectra files and spectra,
    correlation files and correlations, then metadata changes; diurnal and
    relationship, the stages of ``read_view``; ogive, the summary file, the
    spectra files and the spectra; assessment, its classes. An overview that
    returns a message without reading anything reports nothing.

    ``request.bounds`` (``(start, end)``, UTC epoch seconds) cuts the daily
    pattern ("diurnal") to the observations starting inside ``[start, end)``;
    a biomet request may give the bounds instead of ``months``, and reads
    the months they span."""
    readers = {"temporal": temporal_view, "diurnal": diurnal_view, "relationship": relationship_view, "ogive": ogive_view,
               "assessment": lambda store, req: assessment_view(store, req, assessment=assessment)}
    if kind == "quality":
        if request.stream != "hf":
            return Overview("Data quality", "Choose a high-frequency variable for reference quality-control maps.")
        return quality_view(store_dir, request.periods, include_reduction=request.include_reduction, fill_gaps=fill_gaps,
                            qc_metric=qc_metric, slot_seconds=request.slot_seconds, progress=request.progress)
    if kind not in readers:
        raise ValueError(f"Unknown overview {kind!r}")
    if request.stream != "hf" and kind in ("temporal", "ogive"):
        return Overview("Reference diagnostics", "Spectral and correlation products require high-frequency measurements.")
    return readers[kind](store_dir, request)


def assessment_view(store_dir, req, assessment=DEFAULT_ASSESSMENT_NAME):
    """Stored fitted responses, explicitly distinct from observed ensembles:
    the station's spectral assessment named ``assessment`` at the request's
    averaging period."""
    import json

    from fluxit.steps.flux.spectral_assessment_io import read_assessment
    from fluxit.steps.flux.transfer_functions import tf_iir_empirical, tf_iir_with_phase

    view = Overview("Spectral assessment", "Saved assessment classes and fitted responses across the assessment's own selection, not a new fit to the selected intervals. Observed fitting ensembles are not retained in this JSON.")
    if not req.include_reduction:
        view.messages.append("Wait for diagnostic preparation to finish before reading assessment products.")
        return view
    path = Store(Path(store_dir)).spectral_assessment_path(req.slot_seconds, assessment)
    if not path.is_file():
        view.messages.append(f"No saved spectral assessment named {assessment!r} for "
                             f"{req.slot_seconds / 60:g} minutes. Make one on the Assessments page, "
                             "or run a pipeline using the spectral assessment to produce one.")
        return view
    document = json.loads(path.read_text(encoding="utf-8"))
    assessment = read_assessment(path)
    view.table_columns = ("Gas", "Class", "Cutoff (Hz)", "Scale", "Model", "Status", "Effective maximum (Hz)")
    rows = []
    groups = {}
    fits = assessment.tf_params.items()
    for (gas, key), fit in counted(fits, req.progress, UNIT_ASSESSMENT_CLASSES, len(fits)):
        status = "Unresolved" if fit.unresolved else "Carried from another class" if fit.carried else "Fitted"
        rows.append((gas, str(key), fit.fc, fit.Fn, fit.tf_model, status, fit.fmax_eff))
        if fit.unresolved or not np.isfinite(fit.fc) or fit.fc <= 0:
            continue
        frequency = np.geomspace(max(1e-5, fit.fc / 100), fit.fc * 100, 150)
        if fit.tf_model == "iir":
            response = tf_iir_empirical(frequency, fit.fc)
        elif fit.tf_model == "iir_phase" and fit.t_lpf is not None:
            response = tf_iir_with_phase(frequency, 1 / (2 * np.pi * fit.fc), fit.t_lpf)
        else:
            view.messages.append(f"No response renderer for {gas} class {key}: {fit.tf_model}.")
            continue
        groups.setdefault(gas, []).append(Trace(f"Class {key} · {status}", frequency, response))
    view.table_rows = tuple(rows)
    for gas, traces in groups.items():
        view.curves.append(CurvePanel(f"{gas} · fitted transfer response", tuple(traces), "Frequency (Hz)", "Transfer response", log_x=True))
    if not document.get("reduction"):
        view.messages.append("This saved assessment has no reference-reduction identity; its freshness cannot be verified here.")
    else:
        record = Store.open(Path(store_dir)).manifest.reduction_for(req.slot_seconds)
        if document["reduction"] != (record.signature if record is not None else {}):
            view.messages.append("Saved assessment differs from the store's current reduction identity. Reassess before using it for processing.")
    return view
