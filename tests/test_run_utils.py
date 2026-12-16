from datetime import datetime

import pandas as pd
import pytest
from hypothesis import given, strategies as st

from datetime import timedelta

from fluxit.run import (
    SysCfg,
    build_timeline,
    convert_for_output_copy,
    extract_timestamp_from_filename,
    floor_to_slot,
    load_project_settings,
)
from fluxit.timeline import (
    local_standard_to_utc_epoch,
    label_local_from_epoch,
)
from fluxit.metadata import vids_to_canonical_map
from fluxit.units import _units_from_vids


def test_load_project_settings_flattens_sections(tmp_path):
    ini = tmp_path / "proj.ini"
    ini.write_text("[section]\nkey=value\n", encoding="utf-8")
    cfg = load_project_settings(str(ini))
    assert cfg == {"section.key": "value"}


@given(
    st.integers(min_value=2000, max_value=2030),
    st.integers(min_value=1, max_value=12),
    st.integers(min_value=1, max_value=28),
    st.integers(min_value=0, max_value=23),
    st.integers(min_value=0, max_value=59),
)
def test_extract_timestamp_handles_generated_dates(year, month, day, hour, minute):
    md = {"file_name_template": "yyyymmdd_HHMM_site.dat"}
    fname = f"{year:04d}{month:02d}{day:02d}_{hour:02d}{minute:02d}_site.dat"
    parsed = extract_timestamp_from_filename(fname, md)
    assert parsed == datetime(year, month, day, hour, minute)


def test_floor_and_label_round_trip():
    utc_offset = timedelta(0)  # UTC
    ts = local_standard_to_utc_epoch(datetime(2025, 1, 1, 0, 41), utc_offset)
    slot = floor_to_slot(ts, 1800)
    assert slot == local_standard_to_utc_epoch(datetime(2025, 1, 1, 0, 30), utc_offset)
    # End-of-period label: 00:30 + 30min = 01:00
    assert label_local_from_epoch(slot, utc_offset, 1800) == "20250101_0100"


def test_convert_for_output_respects_overrides(tmp_path):
    df = pd.DataFrame({"CO2": [0.0004], "H2O": [0.002]})
    df.attrs["_units_current"] = {"CO2": "mol/mol", "H2O": "mol/mol"}
    ini_path = tmp_path / "project.ini"
    ini_path.write_text("", encoding="utf-8")

    cfg = {
        "units.enabled": "true",
        "units.output_profile": "FLUXNET",
        "units.override.CO2": "ppm",
    }

    converted = convert_for_output_copy(cfg, df, str(ini_path))

    assert df.loc[0, "CO2"] == pytest.approx(0.0004)
    assert converted.loc[0, "CO2"] == pytest.approx(400)
    # H2O recognized as h2o_concentration: mol/mol → FLUXNET mmol/mol = 0.002 * 1e3
    assert converted.loc[0, "H2O"] == pytest.approx(2.0)


def test_vids_to_canonical_prefers_first_occurrence():
    mapping = vids_to_canonical_map(["U@A", "U@B", "CO2_MIXING_RATIO@B"])
    assert mapping["U"] == "U@A"
    assert mapping["CO2_MIXING_RATIO"] == "CO2_MIXING_RATIO@B"


def test_units_from_vids_picks_source_units():
    vids_dict = {
        "vid.U@A": {"source_units": "cm/s"},
        "vid.CO2": {"units": "mol/mol"},
    }
    units = _units_from_vids(vids_dict, ["U@A", "CO2"])
    assert units["U@A"] == "cm/s"
    assert "CO2" not in units


def test_build_timeline_single_file(tmp_path):
    fname = "20250102_1530_site.dat"
    (tmp_path / fname).write_text("dummy", encoding="utf-8")

    syscfg = SysCfg(
        input_dir=tmp_path,
        output_path=tmp_path / "out.parquet",
        slot_seconds=1800,
        input_timezone="UTC",
        glob_pattern="*",
        cfg={},
    )

    slots = build_timeline(syscfg, {
        "project.file_name_template": "yyyymmdd_HHMM_site.dat",
        "Site.utc_offset": "0",
    })

    assert len(slots) == 1
    # End-of-period label: 15:30 start + 30min = 16:00
    assert slots[0].ts_label == "20250102_1600"
    assert slots[0].file_path.name == fname
