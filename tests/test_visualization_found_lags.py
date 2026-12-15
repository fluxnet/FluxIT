"""A pair of w and a gas carries the lags the reduction found (fluxit-224).

The view's ``found_lags`` are the summary's ``timelag_actual_<gas>`` over the
half-hours whose cross-correlation was drawn, in fluxit's sign (positive where
the gas comes late) whichever column is first, with how each was found
(``timelag_method_<gas>``) and the window searched; the curves' own peaks over
the plot's lag range are ``ccf_peak_lags``, counted where they fall outside
that window.
"""
import numpy as np
import pandas as pd
import pytest

from fluxit.store import FileEntry, Store
from fluxit.visualization import ViewRequest, read_view

START = 1704067200
STAMPS = [START, START + 1800, START + 3600]
CO2 = "CO2_MIXING_RATIO@B"
CO2_MD = "CO2_MOLAR_DENSITY@B"
LAGS = np.round(np.arange(-10.0, 10.01, 0.5), 2)


def _curve(peak):
    """A stored CCF (first column late at positive lags) peaked at ``peak``."""
    return list(np.exp(-((LAGS - peak) ** 2)))


def _store(tmp_path, lag_gas, *, extra=None, gas=CO2):
    store = Store.create(tmp_path / "station.fluxit", tmp_path)
    columns = ["W@A", gas]
    raw = pd.DataFrame({"W@A": [0.1, -0.1, 0.2, -0.2], gas: [1.0, 2.0, 1.0, 2.0]})
    store.write_daily_parquet("2024-01-01", [raw, raw, raw])
    store.manifest.column_schema = columns
    store.manifest.column_sets = [columns]
    store.manifest.file_index = [FileEntry(t, "2024-01-01", i, 4, f"f{i}", 0, [4])
                                 for i, t in enumerate(STAMPS)]
    store.save_manifest()
    summary = pd.DataFrame({"timestamp": pd.to_datetime(STAMPS, unit="s"),
                            "mean_W@A": [0.0] * 3, f"mean_{gas}": [1.5] * 3})
    for name, values in {"actual": [0.2, 0.3, 0.5], "applied": [0.2, 0.3, 0.3],
                         "min": [0.0] * 3, "max": [0.5] * 3,
                         "method": ["optimized", "optimized_default", "optimized_default"]}.items():
        summary[f"timelag_{name}_{lag_gas}"] = values
    for key, values in (extra or {}).items():
        summary[key] = values
    root = store.reduction_dir_for(1800)
    root.mkdir(parents=True, exist_ok=True)
    summary.to_parquet(root / "summary.parquet", index=False)
    # Stored order is sorted (gas before W): positive where the gas is late.
    # Two curves peak where the reduction found the lag, one at 8 s, far
    # outside the window searched -- the case Viz's histogram showed.
    correlations = pd.DataFrame({"timestamp": summary.timestamp, "acf_lags": [list(LAGS)] * 3,
                                 f"CCF_{gas}_W@A": [_curve(0.0), _curve(0.5), _curve(8.0)]})
    (root / "correlations").mkdir()
    correlations.to_parquet(root / "correlations" / "2024-01.parquet", index=False)
    (root / "spectra").mkdir()
    pd.DataFrame({"timestamp": summary.timestamp, "freq_bins": [[0.1, 0.2]] * 3}).to_parquet(
        root / "spectra" / "2024-01.parquet", index=False)
    return store.root


@pytest.mark.parametrize("columns", [("W@A", CO2), (CO2, "W@A")])
def test_the_view_carries_the_summarys_found_lags_in_fluxits_sign(tmp_path, columns):
    root = _store(tmp_path, CO2)
    view = read_view(root, ViewRequest(columns, tuple(STAMPS), lag_window=10.0))
    found = view.found_lags
    assert found.gas == CO2 and found.column == f"timelag_actual_{CO2}"
    assert found.method_column == f"timelag_method_{CO2}"
    assert found.periods == tuple(STAMPS)
    assert found.lags == (0.2, 0.3, 0.5)
    assert found.methods == ("optimized", "optimized_default", "optimized_default")
    assert found.fell_back == (False, True, True) and found.fell_back_count == 2
    assert found.lows == (0.0,) * 3 and found.highs == (0.5,) * 3
    assert found.window == (0.0, 0.5)
    assert found.summary == pytest.approx({"q25": 0.25, "median": 0.3, "q75": 0.4})
    assert found.distribution.centers.size
    # The curves' peaks stay in the curve's sign: positive where the first
    # column is late, so turned when w is first.
    sign = -1.0 if columns[0] == "W@A" else 1.0
    assert view.ccf_peak_lags == pytest.approx((0.0, sign * 0.5, sign * 8.0))
    assert view.ccf_peak_summary["median"] == pytest.approx(sign * 0.5)
    assert view.ccf_peak_distribution.centers.size
    assert view.ccf_peaks_outside == 1


def test_found_lags_cover_only_the_half_hours_drawn(tmp_path):
    root = _store(tmp_path, CO2)
    view = read_view(root, ViewRequest(("W@A", CO2), tuple(STAMPS[1:]), lag_window=10.0))
    assert view.found_lags.periods == tuple(STAMPS[1:])
    assert view.found_lags.lags == (0.3, 0.5)
    assert view.ccf_peaks_outside == 1


def test_a_density_drawn_as_its_mixing_ratio_gets_its_own_found_lags(tmp_path):
    # The time-lag step shifted the density; the correlation is kept under
    # the mixing ratio it is reduced to.
    root = _store(tmp_path, CO2_MD)
    view = read_view(root, ViewRequest(("W@A", CO2), tuple(STAMPS), lag_window=10.0))
    assert view.found_lags.gas == CO2_MD
    assert view.found_lags.lags == (0.2, 0.3, 0.5)


def test_the_logged_column_is_the_first_choice(tmp_path):
    # Both forms carry lags: the request names the logged density, so its
    # lags are carried, not the mixing ratio's.
    other = {f"timelag_actual_{CO2_MD}": [0.1, 0.1, 0.1], f"timelag_min_{CO2_MD}": [0.0] * 3,
             f"timelag_max_{CO2_MD}": [0.4] * 3, f"timelag_method_{CO2_MD}": ["optimized"] * 3}
    root = _store(tmp_path, CO2, extra=other)
    drawn = read_view(root, ViewRequest(("W@A", CO2), tuple(STAMPS), lag_window=10.0))
    assert drawn.found_lags.gas == CO2
    logged = read_view(root, ViewRequest(("W@A", CO2), tuple(STAMPS), lag_window=10.0,
                                         logged_columns=("W@A", CO2_MD)))
    assert logged.found_lags.gas == CO2_MD
    assert logged.found_lags.lags == (0.1, 0.1, 0.1) and logged.found_lags.window == (0.0, 0.4)


def test_no_found_lags_without_w_or_without_stored_lags(tmp_path):
    root = _store(tmp_path, CO2)
    view = read_view(root, ViewRequest(("W@A", CO2), (STAMPS[0],)))
    assert view.found_lags.lags == (0.2,)
    bare = _store(tmp_path / "bare", "CH4_MIXING_RATIO@C")
    view = read_view(bare, ViewRequest(("W@A", CO2), tuple(STAMPS), lag_window=10.0))
    assert view.found_lags is None and view.ccf_peaks_outside is None
    assert len(view.ccf_peak_lags) == 3
