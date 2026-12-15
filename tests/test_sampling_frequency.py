"""`metadata.resolve_sampling_frequency`: the metadata first, then a time index only.

A frame read without timestamps has a row-number index. Its spacing of 1
was read as one nanosecond, so the sampling frequency came out at 1e9 Hz
and a covariance search over a 3e8-sample window never ended
(`test_per_sa.py::TestMultiSonicE2E`, from cadfa93 on).
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fluxit.metadata import resolve_sampling_frequency
from fluxit.steps.raw.compensate_timelag import compensate_timelag_covmax


def _frame(index) -> pd.DataFrame:
    return pd.DataFrame({"x": np.arange(len(index), dtype=float)}, index=index)


def test_metadata_wins_over_the_index():
    d = _frame(pd.date_range("2025-01-01", periods=5, freq="100ms"))
    assert resolve_sampling_frequency({"Site": {"sampling_frequency": 20}}, d) == 20.0


def test_a_row_number_index_is_no_frequency():
    assert resolve_sampling_frequency({}, _frame(pd.RangeIndex(50))) == 0.0


def test_an_integer_index_is_no_frequency():
    assert resolve_sampling_frequency({}, _frame(pd.Index([0, 2, 4, 6]))) == 0.0


def test_a_datetime_index_with_freq():
    d = _frame(pd.date_range("2025-01-01", periods=5, freq="50ms"))
    assert resolve_sampling_frequency({}, d) == pytest.approx(20.0)


@pytest.mark.parametrize("unit", ["ns", "us", "ms"])
def test_a_datetime_index_without_freq_in_any_resolution(unit):
    t = pd.to_datetime(["2025-01-01 00:00:00.0", "2025-01-01 00:00:00.1",
                        "2025-01-01 00:00:00.2", "2025-01-01 00:00:00.3"])
    idx = pd.DatetimeIndex(t.values.astype(f"datetime64[{unit}]"))
    assert idx.freq is None
    assert resolve_sampling_frequency({}, _frame(idx)) == pytest.approx(10.0)


def test_a_timedelta_index():
    d = _frame(pd.to_timedelta([0.0, 0.1, 0.2, 0.3], unit="s"))
    assert resolve_sampling_frequency({}, d) == pytest.approx(10.0)


def test_covmax_without_a_frequency_skips_at_once():
    """No frequency in the metadata and no time index: the covariance search
    is skipped and says why, rather than searching a 3e8-sample window."""
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"W@A": rng.normal(0, 0.1, 50),
                      "CO2_MIXING_RATIO@B": rng.normal(400, 2, 50)})
    before = d.copy()

    res = SimpleNamespace(raw={})
    _, _, out, res = compensate_timelag_covmax({}, {"instrument.B": {"path_type": "closed"}},
                                               d, res)
    pd.testing.assert_frame_equal(out, before)
    assert not any(k.startswith("TIMELAG_") for k in res.raw)
