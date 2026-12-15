"""A value that is not a number says no unit for its column (fluxit-285).

``units._scale_metrics_for_output`` converts a plain number by
``float(v) * scale`` (or Pint, for an affine change). A value that is not a
number -- ``None`` for a value the slot lost, a text -- raised there, and
the handler recorded the column's unconverted unit for it. The writer keeps
a column's first recorded unit, so a first row that had lost its air
temperature labelled the whole column K in the unit table, over the degC
of every later row. Such a value now records no unit.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass

import pytest

from fluxit import output_units
from fluxit.config import SysCfg, normalize_cfg
from fluxit.units import _scale_metrics_for_output
from fluxit.writer import OrderedWriter, ResultRow


def _cfg(tmp_path):
    return normalize_cfg({"project.id": "T", "units.output_profile": "FLUXNET"},
                         str(tmp_path / "p.ini"))


@pytest.mark.parametrize("value", [None, "n/a"])
def test_a_value_that_is_not_a_number_records_no_unit(tmp_path, value):
    record: dict[str, str] = {}
    out = _scale_metrics_for_output(_cfg(tmp_path), {"TA": value}, {"TA": "K"}, "",
                                    written_units=record)
    assert out["TA"] == value
    assert "TA" not in record


def test_a_number_is_converted_and_says_its_unit(tmp_path):
    record: dict[str, str] = {}
    out = _scale_metrics_for_output(_cfg(tmp_path), {"TA": 293.15}, {"TA": "K"}, "",
                                    written_units=record)
    assert out["TA"] == pytest.approx(20.0)
    assert record["TA"] != "K"


@dataclass
class _Slot:
    timestamp: int
    ts_label: str
    file_path: str = "/p"
    store_dir: object = None


def test_a_first_row_without_the_value_does_not_label_the_column(tmp_path):
    record: dict[str, str] = {}
    _scale_metrics_for_output(_cfg(tmp_path), {"TA": 293.15}, {"TA": "K"}, "",
                              written_units=record)
    syscfg = SysCfg(input_dir=tmp_path, output_path=tmp_path / "out.csv",
                    output_format="csv", slot_seconds=1800, input_timezone="UTC",
                    glob_pattern="*", cfg=_cfg(tmp_path))
    writer = OrderedWriter(syscfg, [_Slot(0, "t0"), _Slot(1800, "t1")], project_id="T",
                           project_version="v", slot_res_keys=["TA"])
    for i, ta in enumerate([None, 293.15]):
        writer.submit(ResultRow(timestamp=1800 * i, ts_label=f"t{i}", data={"TA": ta},
                                file_path="/p", file_hash="h", status="ok",
                                units_current={"TA": "K"}))
    writer.close()

    with syscfg.output_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert float(rows[1]["TA"]) == pytest.approx(20.0)
    assert output_units.read_units(syscfg.output_path)["TA"] == record["TA"]
