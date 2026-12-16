"""``ep2fluxit --biomet-data``: both EddyPro biomet layouts, units read and
converted to the ICOS L2 Meteo units fluxit's reader assumes.

Until 2026-10-19 the converter took only the EP-input layout (``TIMESTAMP_1``)
and skipped the units row, so the biomet file EddyPro itself writes (date,
time, DOY; K, Pa, m) could not be converted, and its units would have been
read as ICOS's. The e2e snapshot ``bedor_biomet`` is built from such a file.
"""
from __future__ import annotations

import pathlib

import pandas as pd
import pytest

from fluxit.ep2fluxit._biomet_data import convert


def _write(path: pathlib.Path, names: str, units: str, rows: list[str]) -> pathlib.Path:
    path.write_text("\n".join([names, units, *rows]) + "\n", encoding="utf-8")
    return path


def test_the_ep_output_layout_is_read_and_its_units_converted(tmp_path):
    src = _write(tmp_path / "eddypro_X_biomet_adv.csv",
                 "date,time,DOY,Ta,Pa,RH,Rn,P,SNOWd,Ts,SHF,SWC",
                 "[yyyy-mm-dd],[HH:MM],[ddd.ddd],[K],[Pa],[%],[W/m^2],[m],[m],[K],[W/m^2],[m^3/m^3]",
                 ["2022-11-23,00:30,327.0208,280.080,96910.0,91.53,-8.89,0.0012,0.05,280.35,-9999,0.4521",
                  "2022-11-23,01:00,327.0417,-9999,96900.0,90.00,-9.00,0.0000,0.05,280.30,3.5,0.4500"])
    res = convert(src, tmp_path / "meteo_X_L2.csv")
    out = pd.read_csv(res.output_path)
    assert list(out.columns) == ["TIMESTAMP_START", "TIMESTAMP_END", "TA", "PA", "RH",
                                 "NETRAD", "P", "D_SNOW", "TS_1", "G_1", "SWC_1"]
    assert out.TIMESTAMP_START.tolist() == [202211230000, 202211230030]
    assert out.TIMESTAMP_END.tolist() == [202211230030, 202211230100]
    assert out.TA.iloc[0] == pytest.approx(6.93, abs=1e-6)        # K -> degC
    assert out.TA.iloc[1] == -9999                                 # missing stays the sentinel
    assert out.PA.iloc[0] == pytest.approx(96.91)                  # Pa -> kPa
    assert out.RH.iloc[0] == pytest.approx(91.53)                  # % is the ICOS unit
    assert out.P.iloc[0] == pytest.approx(1.2)                     # m -> mm
    assert out.D_SNOW.iloc[0] == pytest.approx(5.0)                # m -> cm
    assert out.TS_1.iloc[0] == pytest.approx(7.2, abs=1e-6)        # K -> degC
    assert out.G_1.iloc[0] == -9999 and out.G_1.iloc[1] == pytest.approx(3.5)
    assert out.SWC_1.iloc[0] == pytest.approx(45.21)               # fraction -> percent
    assert res.unit_conversions == {"TA": ("K", "degC"), "PA": ("Pa", "kPa"), "P": ("m", "mm"),
                                    "D_SNOW": ("m", "cm"), "TS_1": ("K", "degC"),
                                    "SWC_1": ("m^3/m^3", "percent")}
    assert res.notes == [] and res.columns_dropped == []


def test_a_fraction_already_in_percent_is_not_scaled_and_is_noted(tmp_path):
    src = _write(tmp_path / "b.csv", "date,time,Ta,SWC", "[yyyy-mm-dd],[HH:MM],[K],[m^3/m^3]",
                 ["2022-11-23,00:30,280.08,45.21", "2022-11-23,01:00,280.08,13.31"])
    res = convert(src, tmp_path / "out.csv")
    out = pd.read_csv(res.output_path)
    assert out.SWC_1.tolist() == pytest.approx([45.21, 13.31])
    assert "SWC_1" not in res.unit_conversions
    assert len(res.notes) == 1 and "already in percent" in res.notes[0]


def test_the_ep_input_layout_keeps_its_units_and_assumes_cm_for_rain(tmp_path):
    src = _write(tmp_path / "in.csv", "TIMESTAMP_1,Ta,Pa,RH,P", "yyyymmddHHMM,degC,kPa,%,",
                 ["202305010030,12.5,101.3,55.0,0.25"])
    res = convert(src, tmp_path / "out.csv")
    out = pd.read_csv(res.output_path)
    assert out.TIMESTAMP_START.iloc[0] == 202305010000 and out.TIMESTAMP_END.iloc[0] == 202305010030
    assert out.TA.iloc[0] == 12.5 and out.PA.iloc[0] == 101.3 and out.RH.iloc[0] == 55.0
    assert out.P.iloc[0] == pytest.approx(2.5)                     # no unit declared: EP-input cm -> mm
    assert res.unit_conversions == {"P": ("cm", "mm")}
    src2 = _write(tmp_path / "in2.csv", "TIMESTAMP_1,P", "yyyymmddHHMM,mm", ["202305010030,0.25"])
    out2 = pd.read_csv(convert(src2, tmp_path / "out2.csv").output_path)
    assert out2.P.iloc[0] == pytest.approx(0.25)                   # declared mm: as it is


def test_a_vpd_column_is_kept_in_hpa_and_reaches_the_output_as_vpd(tmp_path):
    """bench-043 added VPD in hPa to long's biomet; the converter dropped it."""
    from fluxit.biomet import biomet_output_names

    src = _write(tmp_path / "v.csv", "date,time,Ta,RH,VPD", "[yyyy-mm-dd],[HH:MM],[K],[%],[hPa]",
                 ["2022-11-23,00:30,280.08,91.53,0.844421", "2022-11-23,01:00,280.08,90.0,-9999"])
    res = convert(src, tmp_path / "out.csv")
    out = pd.read_csv(res.output_path)
    assert "VPD" in res.columns_mapped and res.columns_dropped == []
    assert "VPD" not in res.unit_conversions                       # hPa is the reader's unit
    assert out.VPD.iloc[0] == pytest.approx(0.844421) and out.VPD.iloc[1] == -9999
    assert biomet_output_names(["TA", "RH", "VPD"])["VPD"] == "VPD"
    src2 = _write(tmp_path / "v2.csv", "date,time,VPD", "[yyyy-mm-dd],[HH:MM],[kPa]",
                  ["2022-11-23,00:30,0.0844421"])
    res2 = convert(src2, tmp_path / "out2.csv")
    assert pd.read_csv(res2.output_path).VPD.iloc[0] == pytest.approx(0.844421)
    assert res2.unit_conversions == {"VPD": ("kPa", "hPa")}


def test_an_unreadable_or_incompatible_unit_leaves_the_column_and_says_so(tmp_path, caplog):
    src = _write(tmp_path / "c.csv", "date,time,Ta,Pa,Rn,junk", "[yyyy-mm-dd],[HH:MM],[bananas],[kg],[W/m^2],[]",
                 ["2022-11-23,00:30,280.08,96910,-8.89,1"])
    res = convert(src, tmp_path / "out.csv")
    out = pd.read_csv(res.output_path)
    assert out.TA.iloc[0] == pytest.approx(280.08) and out.PA.iloc[0] == pytest.approx(96910)
    assert res.unit_conversions == {}
    assert any("TA" in n and "not read" in n for n in res.notes)
    assert any("PA" in n and "cannot be converted" in n for n in res.notes)
    assert res.columns_dropped == ["junk"]


def test_a_file_with_neither_timestamp_nor_date_and_time_is_refused(tmp_path):
    src = _write(tmp_path / "d.csv", "DOY,Ta", "[ddd.ddd],[K]", ["327.02,280.08"])
    with pytest.raises(ValueError, match="No TIMESTAMP column, and no date"):
        convert(src, tmp_path / "out.csv")
