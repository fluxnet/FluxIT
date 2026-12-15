"""No value is kept in a unit other than the one it is said to be in
(fluxit-287, from fluxit-285's survey).

- A number ``wrap_res_quantities`` wrapped as "dimensionless" whose column
  has a dimensional unit (WS_MAX, m/s) is the plain number it is: written
  under its column's unit, never labelled "1".
- On the reuse input side, a number whose conversion back to SI fails is
  missing, never kept in the output's unit where SI is assumed; a text is
  kept as it is.
- An earlier run's unit table never survives beside a new output.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass

import pint
import pytest

from fluxit import output_units
from fluxit.config import SysCfg, normalize_cfg
from fluxit.units import (
    _convert_reuse_entry_to_canonical,
    _convert_stats_to_canonical,
    _scale_metrics_for_output,
)
from fluxit.writer import OrderedWriter, ResultRow

_UREG = pint.UnitRegistry()


@pytest.mark.parametrize("profile", ["FLUXNET", "SI"])
def test_a_dimensionless_wrapped_wind_speed_is_written_in_m_per_s(profile):
    written: dict[str, str] = {}
    failures: dict[str, str] = {}
    out = _scale_metrics_for_output(
        {"units.output_profile": profile},
        {"WS": 3.0, "WS_MAX": _UREG.Quantity(5.5, "dimensionless")}, {"WS": "m/s"}, "",
        written_units=written, failures=failures)
    assert out["WS_MAX"] == 5.5 and not isinstance(out["WS_MAX"], pint.Quantity)
    assert written["WS_MAX"] == "m/s" == written["WS"]
    assert failures == {}


def test_a_dimensionless_wrapped_number_that_converts_is_converted_as_before():
    """A mole fraction a step left as a plain number goes to umol/mol, as it
    always did: only a number that cannot convert is taken as plain."""
    written: dict[str, str] = {}
    out = _scale_metrics_for_output(
        {"units.output_profile": "FLUXNET"},
        {"CO2_MIXING_RATIO": _UREG.Quantity(4e-4, "dimensionless")}, {}, "",
        written_units=written)
    assert out["CO2_MIXING_RATIO"] == pytest.approx(400.0)
    assert written["CO2_MIXING_RATIO"] == "umol/mol"


def test_a_quantity_whose_own_unit_cannot_reach_its_column_is_written_in_its_own():
    """A gas statistic in mol m-3 under a mole fraction's umol/mol (a run
    without a store): written in the unit it carries, which the unit table
    names, as before. Nothing is under a unit it is not in, so it is not a
    failure."""
    written: dict[str, str] = {}
    failures: dict[str, str] = {}
    out = _scale_metrics_for_output(
        {"units.output_profile": "FLUXNET"},
        {"CO2_MEAS_MEDIAN": _UREG.Quantity(0.0167, "mol/m^3")}, {}, "",
        written_units=written, failures=failures)
    assert out["CO2_MEAS_MEDIAN"] == 0.0167
    assert written["CO2_MEAS_MEDIAN"] == "mol/m^3"
    assert failures == {}


class _BrokenRegistry:
    """A unit registry whose every conversion raises."""

    def Quantity(self, *args, **kwargs):
        raise pint.DimensionalityError("a", "b")


def test_a_reused_value_whose_conversion_fails_is_missing(caplog):
    entry = {"data": {"FC": 2.0, "H": 5.0, "NOTE": "text", "GONE": None,
                      "FC_COUNT": 3},
             "units_current": {"FC": "umol/m^2/s"}}
    out = _convert_reuse_entry_to_canonical(entry, _BrokenRegistry())
    # FC needed a conversion that failed: missing, not 2.0 umol under SI.
    assert out["FC"] is None
    # H needed none (no unit said for it); a count needs none.
    assert out["H"] == 5.0 and out["FC_COUNT"] == 3.0
    # A text and a missing value stay as they are.
    assert out["NOTE"] == "text" and out["GONE"] is None
    assert "FC" in caplog.text


def test_a_reused_value_converts_back_to_si():
    entry = {"data": {"FC": 2.0}, "units_current": {"FC": "umol/m^2/s"}}
    assert _convert_reuse_entry_to_canonical(entry, _UREG)["FC"] == pytest.approx(2e-6)


def test_a_reused_stat_whose_conversion_fails_is_missing():
    out = _convert_stats_to_canonical({"FC": 2.0, "NOTE": "x", "GONE": float("nan")},
                                      "FLUXNET", _BrokenRegistry())
    assert out == {"FC": None, "NOTE": "x", "GONE": None}
    assert _convert_stats_to_canonical({"FC": 2.0}, "FLUXNET", _UREG)["FC"] == \
        pytest.approx(2e-6)


@dataclass
class _Slot:
    timestamp: int
    ts_label: str
    file_path: str = "/p"
    store_dir: object = None


def _writer(tmp_path) -> OrderedWriter:
    cfg = normalize_cfg({"project.id": "T", "units.output_profile": "FLUXNET"},
                        str(tmp_path / "p.ini"))
    syscfg = SysCfg(input_dir=tmp_path, output_path=tmp_path / "out.csv",
                    output_format="csv", slot_seconds=1800, input_timezone="UTC",
                    glob_pattern="*", cfg=cfg)
    return OrderedWriter(syscfg, [_Slot(0, "t0"), _Slot(1800, "t1")], project_id="T",
                         project_version="v", slot_res_keys=["FC"])


def _row(i: int) -> ResultRow:
    return ResultRow(timestamp=1800 * i, ts_label=f"t{i}", data={"FC": 1e-6},
                     file_path="/p", file_hash="h", status="ok", reason="processed")


def _stale(tmp_path):
    path = output_units.units_path(tmp_path / "out.csv")
    path.write_text('{"output": "out.csv", "units": {"FC": "mol/m^2/s"}}\n',
                    encoding="utf-8")
    return path


def test_an_earlier_unit_table_goes_when_the_new_output_is_opened(tmp_path):
    stale = _stale(tmp_path)
    writer = _writer(tmp_path)
    writer.submit(_row(0))
    # The run is killed here: no table of its own, and not the earlier one.
    assert not stale.exists()
    writer.submit(_row(1))
    writer.close()
    assert output_units.read_units(tmp_path / "out.csv")["FC"] == "umol/m^2/s"


def test_no_unit_table_is_left_when_writing_it_fails(tmp_path, monkeypatch, caplog):
    stale = _stale(tmp_path)

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(output_units, "write_units", broken)
    writer = _writer(tmp_path)
    writer.submit(_row(0))
    writer.submit(_row(1))
    writer.close()
    assert not stale.exists()
    assert "the output has none" in caplog.text
    with (tmp_path / "out.csv").open(newline="", encoding="utf-8") as fh:
        assert [r["status"] for r in csv.DictReader(fh)] == ["ok", "ok"]
