from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from pint import UnitRegistry

from fluxit.run import (
    SysCfg,
    _build_unit_registry,
    _convert_reuse_entry_to_canonical,
    _infer_canonical_units_from_metrics,
    _parse_wind_direction_ranges,
    _resolve_path_cfg,
    Checkpoint,
    load_checkpoint,
    save_checkpoint,
    OrderedWriter,
    OrderedWriter,
    ResultRow,
    Slot,
    _parse_metric_key,
    build_timeline,
    despiking_vitale21,
    despike_mauder13,
    harmonize_units_on_ingest_from_metadata,
    correct_anemometer_tilt_driver,
    load_raw_file_with_profile,
)
from fluxit.config import normalize_cfg
from fluxit.aggregates import Aggregates, SonicResults
from fluxit.units import _convert_stats_to_canonical, _scale_metrics_for_output


def test_parse_metric_key_handles_suffix_and_missing():
    assert _parse_metric_key("CO2_MEAN") == ("CO2", "mean")
    assert _parse_metric_key("CO2_SIGMA") == ("CO2", "std")
    assert _parse_metric_key("CO2") == ("CO2", None)


def test_convert_reuse_entry_to_canonical_scales_values():
    entry = {
        "data": {"CO2_MEAN": 400, "CO2_MISSING": 2},
        "units_current": {"CO2": "umol/mol"},
    }
    out = _convert_reuse_entry_to_canonical(entry, UnitRegistry())
    # CO2 recognized as co2_concentration: umol/mol → mol/mol = 400e-6
    assert out["CO2_MEAN"] == pytest.approx(400e-6)
    assert out["CO2_MISSING"] == 2.0


def test_convert_stats_to_canonical_respects_counts():
    row = {"CO2_MEAN": 400, "CO2_COUNT": 5}
    out = _convert_stats_to_canonical(row, "FLUXNET", UnitRegistry())
    # CO2 recognized as co2_concentration: FLUXNET umol/mol → SI mol/mol = 400e-6
    assert out["CO2_MEAN"] == pytest.approx(400e-6)
    assert out["CO2_COUNT"] == 5


def test_infer_canonical_units_from_metrics():
    flat = {"CO2": 1, "U_SIGMA": 2}
    units = _infer_canonical_units_from_metrics(flat)
    assert units["U"] == "m/s"


# The reuse cache's loader is tested in tests/test_reuse_identity_level.py.


def test_build_timeline_respects_window_and_duplicates(tmp_path):
    template = "yyyymmdd_HHMM_site.dat"
    files = [
        ("20250102_0030_site.dat", "first"),
        ("20250102_0030_site_dup.dat", "dup"),
        ("20250102_0100_site.dat", "second"),
        ("20241231_2359_site.dat", "out_of_window"),
    ]
    for name, _ in files:
        (tmp_path / name).write_text("x", encoding="utf-8")

    cfg = {"project.start_date": "2025-01-02T00:30", "project.end_date": "2025-01-02T01:30"}
    syscfg = SysCfg(
        input_dir=tmp_path,
        output_path=tmp_path / "out.parquet",
        slot_seconds=1800,
        input_timezone="UTC",
        glob_pattern="*",
        cfg=cfg,
    )
    slots = build_timeline(syscfg, {"project.file_name_template": template,
                                    "Site.utc_offset": "+00:00"})

    # Labels are end-of-period, local standard time (UTC+0 here)
    assert [s.ts_label for s in slots] == ["20250102_0100", "20250102_0130"]
    assert slots[0].file_path.name == "20250102_0030_site.dat"


def test_build_timeline_skips_nonmatching_files(tmp_path):
    (tmp_path / "notevenclose.txt").write_text("x", encoding="utf-8")
    syscfg = SysCfg(
        input_dir=tmp_path,
        output_path=tmp_path / "out.parquet",
        slot_seconds=1800,
        input_timezone="UTC",
        glob_pattern="*",
        cfg={},
    )
    slots = build_timeline(syscfg, {"project.file_name_template": "yyyymmdd_HHMM_site.dat",
                                    "Site.utc_offset": "+00:00"})
    assert slots == []


def test_despiking_replaces_clear_outlier():
    x = np.array([0.0, 0.05, 10.0, 0.1, 0.0])
    res = despiking_vitale21(x, wsignal=5, wscale=5, wby=1, zth=2, noise_rel=0.0)
    assert len(res["ts_cleaned"]) == len(x)
    assert isinstance(res["spike_loc"], list)


def test_despiking_mauder13_replaces_spikes(tmp_path):
    # Science column name: despiking defaults to science columns only.
    df = pd.DataFrame({"W": [0.0, 0.0, 0.0, 10.0, 0.0, 0.0]})
    cfg = normalize_cfg({"raw.despiking.mauder13.zlim": "7"}, str(tmp_path / "project.ini"))
    md = {}
    cfg2, md2, out_df, res = despike_mauder13(cfg, md, df, SonicResults())
    # Spike at index 3 set to NaN (interpolation is a separate pipeline step)
    assert np.isnan(out_df["W"].iloc[3])
    assert res.raw["W_spikes"] == 1
    assert md2["despiking.mauder13.spikes"]["W"]["spike_samples"] == 1


def test_despiking_skips_auxiliary_columns_by_default(tmp_path):
    """Non-science columns (auxiliaries, diagnostics) are not despiked
    unless the .columns config key opts them in."""
    df = pd.DataFrame({"FRATTINI_K": [0.0, 0.0, 0.0, 10.0, 0.0, 0.0]})
    cfg = normalize_cfg({"raw.despiking.mauder13.zlim": "7"}, str(tmp_path / "project.ini"))
    cfg2, md2, out_df, res = despike_mauder13(cfg, {}, df, SonicResults())
    assert out_df["FRATTINI_K"].iloc[3] == 10.0  # untouched
    cfg = normalize_cfg({"raw.despiking.mauder13.zlim": "7",
                         "raw.despike_raw_data.columns": "FRATTINI_K"},
                        str(tmp_path / "project.ini"))
    cfg2, md2, out_df, res = despike_mauder13(cfg, {}, df.copy(), SonicResults())
    assert np.isnan(out_df["FRATTINI_K"].iloc[3])  # explicit opt-in works


def test_repeated_median_filter_on_a_line_is_the_line():
    rm_filter = pytest.importorskip(
        "fluxit.steps.raw._despike_kernels",
        reason="the _despike_kernels extension is not built").rm_filter
    arr = 2.0 + 0.5 * np.arange(40.0)
    level, slope = rm_filter(arr, 7)
    np.testing.assert_allclose(level, arr, rtol=1e-12)        # edges extrapolated
    np.testing.assert_allclose(slope, 0.5, rtol=1e-12)


def test_coordinates_rotation_double_basic(tmp_path):
    cfg = normalize_cfg({"raw.correct_anemometer_tilt": "double"}, str(tmp_path / "project.ini"))
    md = {}
    df = pd.DataFrame({"U": [1.0, 1.0], "V": [0.0, 0.0], "W": [0.0, 0.0]})
    cfg2, md2, out_df, res = correct_anemometer_tilt_driver(cfg, md, df, SonicResults())
    assert "U" in out_df.columns
    assert "rotation.double.theta" in (res.raw or {})


def test_coordinates_rotation_custom(tmp_path):
    plug = tmp_path / "rot.py"
    plug.write_text(
        "def do(cfg, md, d, res):\n"
        "    d = d.copy(); d['U'] = d['U'] * -1\n"
        "    if getattr(res, 'raw', None) is None:\n"
        "        res.raw = {}\n"
        "    res.raw['rotated'] = True\n"
        "    return cfg, md, d, res\n",
        encoding="utf-8",
    )
    cfg = normalize_cfg({
        "raw.correct_anemometer_tilt": "custom",
        "raw.correct_anemometer_tilt.custom_callable": "rot.do",
        "raw.correct_anemometer_tilt.custom_extra_path": str(tmp_path),
    }, str(tmp_path / "project.ini"))
    md = {}
    df = pd.DataFrame({"U": [1.0], "V": [0.0], "W": [0.0]})
    cfg2, md2, out_df, res = correct_anemometer_tilt_driver(cfg, md, df, SonicResults())
    assert list(out_df["U"]) == [-1.0]
    assert res.raw["rotated"] is True


def test_scale_metrics_for_output_scales_and_preserves_counts(tmp_path):
    flat = {"CO2": 0.0004, "CO2_MISSING": 1}
    units_current = {"CO2": "mol/mol"}
    cfg = {"units.enabled": "true", "units.output_profile": "FLUXNET"}
    out = _scale_metrics_for_output(cfg, flat, units_current, str(tmp_path / "proj.ini"))
    # CO2 recognized as co2_concentration: mol/mol → FLUXNET umol/mol = 0.0004 * 1e6
    assert out["CO2"] == pytest.approx(400.0)
    assert out["CO2_MISSING"] == 1


@pytest.mark.parametrize("profile", ["FLUXNET", "Human", "SI"])
def test_scale_metrics_for_output_leaves_detrend_parameters_as_computed(tmp_path, profile):
    """fluxit-218: the detrending's parameters end in the column's name,
    which the taxonomy reads as a gas concentration (nmol mol-1 under
    FLUXNET and Human), so they were written x 1e9. They are written as
    computed under every profile; the gas mean beside them still scales."""
    flat = {"DETREND_SLOPE_CO2_MIXING_RATIO": 2.5e-10,
            "DETREND_SLOPE_CH4_MOLE_FRACTION": -3.0e-13,
            "DETREND_SLOPE_H2O_MOLAR_DENSITY": 1.0e-6,
            "DETREND_SLOPE_T_SONIC": 4.0e-5,
            "DETREND_SLOPE_U": -2.0e-5,
            "DETREND_TIME_CONSTANT_CO2_MIXING_RATIO": 250.0,
            "DETREND_ALS_LAM_CO2_MIXING_RATIO": 1.0e5,
            "DETREND_ALS_P_CO2_MIXING_RATIO": 0.01,
            "CO2": 0.0004}
    # As run._slot_output builds them: every key the taxonomy types gets its
    # SI unit, the DETREND_* of a gas column a concentration's.
    units_current = _infer_canonical_units_from_metrics(flat)
    assert units_current["DETREND_SLOPE_CO2_MIXING_RATIO"] == "mol/mol"
    cfg = {"units.enabled": "true", "units.output_profile": profile}
    out = _scale_metrics_for_output(cfg, flat, units_current, str(tmp_path / "proj.ini"))
    for k, v in flat.items():
        if k.startswith("DETREND_"):
            assert out[k] == v, k
    assert out["CO2"] == pytest.approx(0.0004 if profile == "SI" else 400.0)


def test_build_unit_registry_loads_custom_definitions(tmp_path):
    defs = tmp_path / "units.txt"
    defs.write_text("blink = 3 * meter\n", encoding="utf-8")
    ini_path = tmp_path / "project.ini"
    ini_path.write_text("", encoding="utf-8")
    cfg = {"units.definitions_file": "units.txt"}
    ureg = _build_unit_registry(cfg, str(ini_path))
    assert ureg.Quantity(1, "blink").to("meter").magnitude == pytest.approx(3.0)


def test_load_raw_and_harmonize_units(tmp_path, caplog):
    raw = tmp_path / "raw.csv"
    raw.write_text("100,0.002\n200,0.003\n", encoding="utf-8")
    profile = {
        "separator": ",",
        "header_rows": 0,
        "decimal": ".",
        "encoding": "utf-8",
        "expected_cols": 2,
        "vids": ["U", "H2O"],
    }
    cfg = {"units.enabled": "true"}
    base_meta = {"vids": {}}
    md, df, _ = load_raw_file_with_profile(raw, cfg, base_meta, profile)
    vids_dict = {"vid.U": {"source_units": "cm/s"}, "vid.H2O": {"source_units": "mol/mol"}}
    harmonize_units_on_ingest_from_metadata(cfg, df, vids_dict, ["U", "H2O"], str(tmp_path / "project.ini"))
    assert pytest.approx(df["U"].iloc[0]) == 1.0
    assert pytest.approx(df["H2O"].iloc[0]) == 0.002
    assert df.attrs["_units_current"]["U"] == "m/s"
    assert not any("Missing canonical vars" in rec.message for rec in caplog.records)


def test_ordered_writer_handles_missing_and_ok(tmp_path):
    slots = [
        Slot(timestamp=0, ts_label="t0", file_path=None),
        Slot(timestamp=10, ts_label="t1", file_path=tmp_path / "f"),
    ]
    syscfg = SysCfg(
        input_dir=tmp_path,
        output_path=tmp_path / "out.csv",
        output_format="csv",
        glob_pattern="*",
        slot_seconds=1800,
        input_timezone="UTC",
        num_workers=1,
        max_retries=1,
        cfg={"project.id": "T", "project.version": "0"},
    )
    writer = OrderedWriter(syscfg, slots, project_id="T", project_version="0", slot_res_keys=["U"])

    row = ResultRow(
        timestamp=10,
        ts_label="t1",
        data={"U": 1.0},
        file_path=str(tmp_path / "f"),
        file_hash="abc",
        status="ok",
        reason=None,
        units_current={"U": "m/s"},
    )
    writer.submit(row)
    writer.close()

    df = pd.read_csv(syscfg.output_path)
    assert set(df["status"]) == {"missing", "ok"}
    assert "U" in df.columns


def test_ordered_writer_parquet_branch(tmp_path, monkeypatch):
    slots = [Slot(timestamp=0, ts_label="t0", file_path=None)]
    syscfg = SysCfg(
        input_dir=tmp_path,
        output_path=tmp_path / "out.parquet",
        output_format="parquet",
        glob_pattern="*",
        slot_seconds=1800,
        input_timezone="UTC",
        num_workers=1,
        max_retries=1,
        cfg={"project.id": "T", "project.version": "0", "units.enabled": "false"},
    )
    writer = OrderedWriter(syscfg, slots, project_id="T", project_version="0", slot_res_keys=["U"])

    row = ResultRow(
        timestamp=0,
        ts_label="t0",
        data={"U": 2.0},
        file_path=None,
        file_hash=None,
        status="ok",
        reason=None,
        units_current={"U": "m/s"},
    )
    writer.submit(row)
    writer.close()
    assert syscfg.output_path.exists()


def test_parse_wind_direction_ranges_and_resolve_path_cfg(tmp_path):
    ranges = _parse_wind_direction_ranges("10-20, 350-5")
    assert (10.0, 20.0) in ranges and (350.0, 5.0) in ranges

    rel = _resolve_path_cfg(tmp_path, "sub/file.txt")
    abs_path = _resolve_path_cfg(tmp_path, str(tmp_path / "abs.txt"))
    assert str(rel).endswith("sub\\file.txt") or str(rel).endswith("sub/file.txt")
    assert abs_path == (tmp_path / "abs.txt").resolve()


def test_checkpoint_roundtrip_and_restore_progress(tmp_path):
    syscfg = SysCfg(
        input_dir=tmp_path,
        output_path=tmp_path / "out.csv",
        output_format="csv",
        glob_pattern="*",
        slot_seconds=1800,
        input_timezone="UTC",
        num_workers=1,
        max_retries=1,
        cfg={"project.id": "T", "project.version": "0"},
        checkpoint_path=None,
    )

    cp_in = Checkpoint(last_written_ts=100)
    save_checkpoint(syscfg, cp_in)
    cp_out = load_checkpoint(syscfg)
    assert cp_out.last_written_ts == 100

    slots = [
        Slot(timestamp=50, ts_label="t0", file_path=None),
        Slot(timestamp=100, ts_label="t1", file_path=None),
        Slot(timestamp=150, ts_label="t2", file_path=None),
    ]
    # The output the checkpoint speaks of: this run's header and its first
    # two half hours (a resume reads where to go on from the file).
    head = ",".join([*OrderedWriter.BASE_COLS, "U"])
    syscfg.output_path.write_text(f"{head}\nT,50,t0,ok,,,,1\nT,100,t1,ok,,,,2\n",
                                  encoding="utf-8")
    writer = OrderedWriter(syscfg, slots, project_id="T", project_version="0", slot_res_keys=["U"])
    writer.restore_progress(cp_out)
    assert writer.next_idx == 2
    writer.restore_progress(Checkpoint())  # reset to start
    assert writer.next_idx == 0
    writer.close()


def test_end_date_is_the_end_of_the_last_slot(tmp_path):
    """CONFIG.md's case: start 00:00, end 00:30 is ONE slot, not two."""
    for name in ("20230601_0000_site.dat", "20230601_0030_site.dat"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    cfg = {"project.start_date": "2023-06-01T00:00", "project.end_date": "2023-06-01T00:30"}
    syscfg = SysCfg(input_dir=tmp_path, output_path=tmp_path / "out.parquet",
                    slot_seconds=1800, input_timezone="UTC", glob_pattern="*", cfg=cfg)
    slots = build_timeline(syscfg, {"project.file_name_template": "yyyymmdd_HHMM_site.dat",
                                    "Site.utc_offset": "+00:00"})
    assert [s.ts_label for s in slots] == ["20230601_0030"]


def test_split_day_groups_keeps_days_and_order():
    from fluxit.run import _TASKS_PER_WORKER, _split_day_groups
    days = {f"2021-11-{d:02d}": list(range(d * 48, d * 48 + 48)) for d in range(1, 20)}
    out = _split_day_groups(days, num_workers=8)
    assert len(out) >= 8 * _TASKS_PER_WORKER
    flat = [i for k in sorted(out) for i in out[k]]
    assert flat == [i for k in sorted(days) for i in days[k]]          # same slots, same order
    for k, idxs in out.items():                                           # no chunk crosses a day
        day = k.split("#")[0]
        assert set(idxs) <= set(days[day])
    many = {f"d{i:03d}": [i] for i in range(100)}
    assert _split_day_groups(many, num_workers=8) is many                 # enough days: untouched


def test_raw_timeline_is_continuous_between_files(tmp_path):
    """Gaps between raw files become no-file slots (written as missing rows),
    like the store timeline."""
    for name in ("20230601_0000_site.dat", "20230601_0130_site.dat"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    syscfg = SysCfg(input_dir=tmp_path, output_path=tmp_path / "out.parquet",
                    slot_seconds=1800, input_timezone="UTC", glob_pattern="*", cfg={})
    slots = build_timeline(syscfg, {"project.file_name_template": "yyyymmdd_HHMM_site.dat",
                                    "Site.utc_offset": "+00:00"})
    assert [s.ts_label for s in slots] == ["20230601_0030", "20230601_0100",
                                           "20230601_0130", "20230601_0200"]
    assert [s.file_path is not None for s in slots] == [True, False, False, True]
