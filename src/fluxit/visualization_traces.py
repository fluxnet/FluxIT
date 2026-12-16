"""Bounded, gap-aware display averages; never processing input."""
from pathlib import Path

import numpy as np
import pandas as pd


def adaptive_traces(store_dir, columns, periods, slot_seconds=1800, cancelled=None,
                    mode="averages", window=None, *, progress=None):
    """``progress`` counts the chunks inside ``window`` that hold samples,
    each as it is read (``visualization.UNIT_CHUNKS``)."""
    from fluxit.onboard import resolve_onboard_sampling_frequency
    from fluxit.slot_metadata import SlotMetadata
    from fluxit.store import CHUNK_SECONDS, Store, close_open_handles
    from fluxit.visualization import (
        _READ_LOCK,
        UNIT_CHUNKS,
        Trace,
        report_progress,
        stored_unit,
    )
    if mode not in ("averages", "samples"):
        raise ValueError("Display traces use averages or samples")
    if not periods:
        return ()
    with _READ_LOCK:
        try:
            if cancelled and cancelled():
                return ()
            store = Store.open_for_reading(Path(store_dir))
            metadata = SlotMetadata.from_store(store)
            selected = {int(t) + k * CHUNK_SECONDS for t in periods
                        for k in range(slot_seconds // CHUNK_SECONDS)}
            counts = {e.first_chunk_utc + k * CHUNK_SECONDS: n
                      for e in store.manifest.file_index for k, n in enumerate(e.chunk_rows)
                      if e.first_chunk_utc + k * CHUNK_SECONDS in selected and n}
            rates, chunks, budget = {}, [], 0
            fallback_budget = sum(n for t, n in counts.items() if min(periods) <= t < min(periods) + slot_seconds)
            for t, n in sorted(counts.items()):
                if window and (t + CHUNK_SECONDS <= window[0] or t >= window[1]):
                    continue
                state = metadata.state_index_at(t) if len(metadata) else -1
                if state not in rates:
                    try:
                        rates[state] = resolve_onboard_sampling_frequency(metadata.assemble(t)[1], {}) if len(metadata) else None
                    except (ValueError, KeyError):
                        rates[state] = None
                fs = rates[state] or n / CHUNK_SECONDS
                budget = max(budget, round(rates[state] * slot_seconds) if rates[state] else fallback_budget)
                lo = max(0, min(n, int(np.ceil((window[0] - t) * fs - 1e-5)))) if window else 0
                hi = max(0, min(n, int(np.ceil((window[1] - t) * fs - 1e-5)))) if window else n
                if hi > lo:
                    chunks.append((t, lo, hi, fs))
            runs = []
            for chunk in chunks:
                t, lo, hi, fs = chunk
                previous = runs[-1][-1] if runs else None
                if previous and fs == previous[3] and abs(t + lo / fs - (previous[0] + previous[2] / fs)) < .5 / fs:
                    runs[-1].append(chunk)
                else:
                    runs.append([chunk])
            report_progress(progress, 0, len(chunks), UNIT_CHUNKS)
            if not runs:
                return ()
            sizes = np.array([sum(hi - lo for _, lo, hi, _ in run) for run in runs])
            target = min(int(sizes.sum()), max(budget, len(runs), 1))
            ideal = sizes * target / sizes.sum()
            allocation = np.maximum(1, np.floor(ideal).astype(int))
            while allocation.sum() < target:
                i = int(np.argmax(ideal - allocation))
                allocation[i] += 1
            while allocation.sum() > target:
                candidates = np.where(allocation > 1, allocation - ideal, -np.inf)
                allocation[int(np.argmax(candidates))] -= 1
            xs, ys = [], {c: [] for c in columns}
            done = 0
            for run, size, amount in zip(runs, sizes, allocation):
                edges = np.floor(np.arange(amount + 1) * size / amount).astype(int)
                xsum = np.zeros(amount)
                sums = {c: np.zeros(amount) for c in columns}
                valid = {c: np.zeros(amount) for c in columns}
                offset = 0
                for t, lo, hi, fs in run:
                    if cancelled and cancelled():
                        return ()
                    frame = store.read_slot_columns(t, CHUNK_SECONDS, columns)
                    indices = np.arange(lo, hi)
                    bins = np.searchsorted(edges[1:], offset + np.arange(hi - lo), side="right")
                    if mode == "samples":
                        picks = np.searchsorted(offset + np.arange(hi - lo), edges[:-1])
                        chosen = (edges[:-1] >= offset) & (edges[:-1] < offset + hi - lo)
                        xsum[chosen] = t + indices[picks[chosen]] / fs
                    else:
                        base = int(bins[0])
                        totals = np.bincount(bins - base, weights=t + indices / fs)
                        xsum[base:base + len(totals)] += totals
                    for c in columns:
                        values = pd.to_numeric(frame[c], errors="coerce").to_numpy(float)[lo:hi] if c in frame else np.full(hi - lo, np.nan)
                        if mode == "samples":
                            sums[c][chosen] = values[picks[chosen]]
                            valid[c][chosen] = 1
                        else:
                            finite = np.isfinite(values)
                            total = np.bincount(bins - base, weights=np.where(finite, values, 0))
                            count = np.bincount(bins - base, weights=finite.astype(float))
                            sums[c][base:base + len(total)] += total
                            valid[c][base:base + len(count)] += count
                    offset += hi - lo
                    done += 1
                    report_progress(progress, done, len(chunks), UNIT_CHUNKS)
                x = xsum if mode == "samples" else xsum / np.diff(edges)
                if xs:
                    xs.append(np.array([x[0] - .001]))
                    for c in columns:
                        ys[c].append(np.array([np.nan]))
                xs.append(x)
                for c in columns:
                    ys[c].append(np.divide(sums[c], valid[c], out=np.full(amount, np.nan), where=valid[c] > 0))
            x = np.concatenate(xs)
            basis = "Consecutive finite-sample block means" if mode == "averages" else "Evenly subsampled measurements"
            return tuple(Trace(c, x, np.concatenate(ys[c]), stored_unit(c), basis) for c in columns)
        finally:
            close_open_handles()
