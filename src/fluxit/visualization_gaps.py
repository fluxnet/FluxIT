"""Explain absent display values from stored reference evidence only."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MissingSpan:
    start: int
    end: int
    count: int
    reason: str


def covariance_gaps(columns, periods, summary, covariance, key, seconds=1800):
    def indexed(frame):
        if frame.empty:
            return {}
        return {int(pd.Timestamp(row['timestamp']).timestamp()): row for _, row in frame.iterrows()}
    summaries, products = indexed(summary), indexed(covariance)
    spans = []
    used = 0
    for timestamp in sorted(set(periods)):
        row = products.get(timestamp, {})
        value = row.get(key, np.nan)
        if pd.notna(value) and np.isfinite(float(value)):
            used += 1
            continue
        facts = summaries.get(timestamp)
        absent = [c for c in columns if facts is not None and facts.get(f'n_valid_{c}', np.nan) == 0]
        reason = (f"{', '.join(absent)}: zero valid samples in the reference reduction; covariance needs both channels."
                  if absent else "No reference reduction for this interval." if facts is None
                  else "No finite fast-Fourier-transform covariance saved for this pair.")
        if spans and spans[-1].end == timestamp and spans[-1].reason == reason:
            old = spans.pop()
            spans.append(MissingSpan(old.start, timestamp + seconds, old.count + 1, reason))
        else:
            spans.append(MissingSpan(timestamp, timestamp + seconds, 1, reason))
    return tuple(spans), used
