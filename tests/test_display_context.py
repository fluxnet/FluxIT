import numpy as np
import pandas as pd
from test_visualization import view_store as view_store  # noqa: PLC0414

from fluxit.store import Store
from fluxit.visualization import ViewRequest
from fluxit.visualization_clock import clock_context
from fluxit.visualization_overview import ogive_view


def test_ogive_uses_stored_variance_without_forcing_low_frequency_to_one(view_store):
    root, start = view_store
    view = ogive_view(root, ViewRequest(("U@A",), (start, start + 1800), normalize_ogive=True))
    np.testing.assert_allclose(view.curves[0].traces[0].y, [4.5 * np.log(2), 3 * np.log(2), 0])
    assert view.curves[0].y_label == "Fraction of variance"
    assert "not forced to one" in view.caption
    path = root / "ec/reduction/1800/spectra/2024-01.parquet"
    frame = pd.read_parquet(path)
    frame["fft_cov_CO2_MIXING_RATIO@B_U@A"] = [-1., 0.]
    frame.to_parquet(path, index=False)
    pair = ogive_view(root, ViewRequest(("U@A", "CO2_MIXING_RATIO@B"), (start, start + 1800), normalize_ogive=True))
    np.testing.assert_allclose(pair.curves[0].traces[0].y, -np.array([3.5 * np.log(2), 3 * np.log(2), 0]))
    assert "1 interval" in pair.messages[0]


def test_station_local_offset_and_nights_use_engine_potential_radiation(view_store):
    root, start = view_store
    store = Store.open(root)
    store.write_metadata_timeline(pd.DataFrame({"timestamp_utc": [start], "Site.utc_offset": ["+02:00"],
                                                "Site.latitude": [0.], "Site.longitude": [0.]}))
    context = clock_context(root, tuple(start + i * 1800 for i in range(48)))
    assert context["offsets"][0][2] == 7200
    assert any(a <= start < b for a, b in context["nights"])
    assert not any(a <= start + 12 * 3600 < b for a, b in context["nights"])
    # A range that starts and ends mid-night (01:00-03:30 UTC on the equator at
    # Greenwich) gets the whole night, sunset to sunrise, not 01:00-03:30.
    midnight = clock_context(root, tuple(start + 3600 + i * 1800 for i in range(6)))
    assert len(midnight["nights"]) == 1
    a, b = midnight["nights"][0]
    assert start - 7 * 3600 < a < start - 5 * 3600 and start + 5 * 3600 < b < start + 7 * 3600
    # A range that starts and ends in daylight is not stretched.
    noon = clock_context(root, tuple(start + 10 * 3600 + i * 1800 for i in range(8)))
    assert not noon["nights"]
    store.write_metadata_timeline(pd.DataFrame({"timestamp_utc": [start], "Site.sampling_frequency": [10.]}))
    missing = clock_context(root, (start,))
    assert missing["offsets"][0][2] is None and not missing["nights"]


def test_raw_data_clock_infers_the_offset_the_output_uses_and_a_declared_one_wins(view_store):
    # fluxit-236: a station that declares no offset is on the standard-time
    # offset of the zone at its position, as the output and the daily
    # pattern are (D12941); a declared offset wins over the same position.
    root, start = view_store
    store = Store.open(root)
    store.write_metadata_timeline(pd.DataFrame({"timestamp_utc": [start],
                                                "Site.latitude": [41.], "Site.longitude": [-96.]}))
    inferred = clock_context(root, tuple(start + i * 1800 for i in range(4)))
    assert inferred["offsets"] == ((start, start + 4 * 1800, -21600.),)
    store.write_metadata_timeline(pd.DataFrame({"timestamp_utc": [start], "Site.utc_offset": ["+01:00"],
                                                "Site.latitude": [41.], "Site.longitude": [-96.]}))
    declared = clock_context(root, tuple(start + i * 1800 for i in range(4)))
    assert declared["offsets"] == ((start, start + 4 * 1800, 3600.),)
