"""csi-week's daily pattern is on the clock its output is on (fluxit-235).

csi-week (US-MBP) declares no ``Site.utc_offset``: onboarding places its
slots at the standard-time offset of the time zone at the station's position,
UTC-06:00, and the output reads the same (``run._site_utc_offset_s``). The
daily pattern of its biomet used to stay on UTC because it read only a
declared offset. Three hours of the set are onboarded, EC and biomet, the
bench read in place and never written. Skipped where it is absent.
"""
# The stamps are a logger's naive clock.
# ruff: noqa: DTZ001
from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest
from test_biomet_onboards_bench import _ini_text, _naive, _onboard, needs_csi
from test_biomet_onboards_bench import csi as csi  # noqa: PLC0414

from fluxit.run import _site_utc_offset_s
from fluxit.slot_metadata import SlotMetadata
from fluxit.visualization import ViewRequest
from fluxit.visualization_clock import clock_context
from fluxit.visualization_overview import read_overview


@pytest.fixture(scope="module")
def station(csi, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("csi_clock")
    keys = {"project.id": "US-MBP", "project.version": "0.0.1",
            "project.file_name_template": csi["raw"].ini["project.file_name_template"],
            "metadata.base_file": str(csi["md"]), "metadata.validation": "warn",
            "io.raw_data_dir": csi["raw"].ini["io.raw_data_dir"],
            "io.output_dir": str(tmp / "out"), "io.store_dir": str(tmp / "store"),
            "onboarding.start_date": "2023-05-01 00:00",
            "onboarding.end_date": "2023-05-01 03:00",
            **csi["bio"].ini,
            "biomet.columns": "TA = Air_TempC_Avg [degC], RH [percent]",
            "time.slot_minutes": 30, "runtime.num_workers": 1, "units.enabled": "true"}
    (tmp / "out").mkdir()
    ini = tmp / "project.ini"
    ini.write_text(_ini_text(keys), encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        store = _onboard(ini, mp)
    return store


@needs_csi
def test_csi_week_s_biomet_daily_pattern_is_on_the_output_s_inferred_clock(station):
    store = station
    metadata = SlotMetadata.from_store(store)
    assert not any("Site.utc_offset" in s for s in metadata.states)    # declares none
    first = min(e.timestamp for e in store.manifest.file_index)
    placed = _naive(datetime(2023, 5, 1)) - first
    assert placed == _site_utc_offset_s({}, metadata, [first]) == -21600
    view = read_overview(store.root, ViewRequest(("TA",), stream="biomet", months=("2023-05",)), "diurnal")
    panel, = view.curves
    assert panel.x_label == "Hour (UTC-06:00)" and view.maps[0].clock_offset == placed
    assert view.caption.startswith("Station local standard time (UTC-06:00, inferred from the station's position).")
    # the six records start 00:00 .. 02:30 local: the first six half-hours
    np.testing.assert_array_equal(np.flatnonzero(panel.counts), np.arange(6))


@needs_csi
def test_csi_week_s_raw_data_clock_is_on_the_output_s_inferred_clock(station):
    # fluxit-236: the high-frequency clock (offset segments, night shading)
    # resolves the offset as the output does, not only a declared one.
    first = min(e.timestamp for e in station.manifest.file_index)
    periods = tuple(first + i * 1800 for i in range(6))
    context = clock_context(station.root, periods)
    assert context["offsets"] == ((first, first + 6 * 1800, -21600.),)
    assert context["offsets"][0][2] == _site_utc_offset_s({}, SlotMetadata.from_store(station), [first])


@needs_csi
def test_csi_week_s_daily_pattern_is_of_the_hour_its_bounds_give(station):
    # 01:00-02:00 local is 07:00-08:00 UTC
    start = _naive(datetime(2023, 5, 1, 1)) + 21600
    view = read_overview(station.root, ViewRequest(("TA",), stream="biomet", bounds=(start, start + 3600)), "diurnal")
    np.testing.assert_array_equal(np.flatnonzero(view.curves[0].counts), [2, 3])
