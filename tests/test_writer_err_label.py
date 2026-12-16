"""Tests for OrderedWriter's err_label default selection.

FLUXNET / ICOS convention is ``-9999`` for missing values; FluxIT defaults
its other output profiles to ``NaN`` for plain-CSV interoperability.
``output.err_label`` always overrides.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fluxit.config import SysCfg, normalize_cfg
from fluxit.writer import OrderedWriter, ResultRow


@dataclass
class _Slot:
    timestamp: int
    ts_label: str
    file_path: str = "/p"
    store_dir: object = None


def _writer(tmp_path: Path, **cfg_extra) -> OrderedWriter:
    cfg_flat = {"project.id": "T", "units.enabled": "false"}
    cfg_flat.update(cfg_extra)
    cfg = normalize_cfg(cfg_flat, str(tmp_path / "p.ini"))
    syscfg = SysCfg(input_dir=tmp_path,
                     output_path=tmp_path / "out.csv",
                     # Explicit: err_label is a CSV rendering question, and
                     # SysCfg defaults to parquet. Before 2026-09-12 the
                     # parquet writer always raised and fell back to CSV, so
                     # these tests passed without asking.
                     output_format="csv",
                     slot_seconds=1800,
                     input_timezone="UTC",
                     glob_pattern="*",
                     cfg=cfg)
    return OrderedWriter(syscfg, [_Slot(0, "0"), _Slot(1800, "1")], project_id="T",
                         project_version="v",
                         slot_res_keys=["X"])


def _emit_one(w: OrderedWriter) -> str:
    """Write a value, then a NaN in the same column, and return the second
    line."""
    for ts, value in ((0, 1.0), (1800, float("nan"))):
        w.submit(ResultRow(timestamp=ts, ts_label=str(ts), data={"X": value},
                           file_path="/p", file_hash="h", status="ok"))
    w.close()
    return w.syscfg.output_path.read_text().splitlines()[-1]


def test_a_column_no_row_fills_is_written_and_named(tmp_path):
    """The schema decides the columns, not the data (fluxit-089): a column no
    row fills is written with the missing value in every row, and the writer
    names it for the run summary."""
    w = _writer(tmp_path, **{"units.output_profile": "FLUXNET"})
    for ts in (0, 1800):
        w.submit(ResultRow(timestamp=ts, ts_label=str(ts), data={"X": float("nan")},
                           file_path="/p", file_hash="h", status="ok"))
    w.close()
    lines = w.syscfg.output_path.read_text().splitlines()
    header = lines[0].split(",")
    assert header[:4] == ["project_id", "timestamp", "ts_label", "status"]
    assert header[-1] == "X"
    assert [ln.rsplit(",", 1)[1] for ln in lines[1:]] == ["-9999", "-9999"]
    assert w.unfilled_columns() == ["X"]


def test_err_label_explicit_override(tmp_path):
    w = _writer(tmp_path, **{"output.err_label": "-999.0"})
    line = _emit_one(w)
    assert line.endswith(",-999.0")


def test_err_label_fluxnet_default_is_minus_9999(tmp_path):
    """When ``units.output_profile = FLUXNET`` and no override, default to -9999."""
    w = _writer(tmp_path, **{"units.output_profile": "FLUXNET"})
    line = _emit_one(w)
    assert line.endswith(",-9999")


def test_err_label_si_profile_keeps_nan(tmp_path):
    w = _writer(tmp_path, **{"units.output_profile": "SI"})
    line = _emit_one(w)
    assert line.endswith(",NaN")


def test_err_label_no_profile_is_the_default_profile_minus_9999(tmp_path):
    """A project that names no profile writes the default one, FLUXNET
    (fluxit-209), and so its -9999."""
    w = _writer(tmp_path)
    line = _emit_one(w)
    assert line.endswith(",-9999")


def test_err_label_empty_override_falls_through_to_default(tmp_path):
    """Empty ``output.err_label`` must not be treated as the literal value."""
    w = _writer(tmp_path, **{"output.err_label": "", "units.output_profile": "FLUXNET"})
    line = _emit_one(w)
    assert line.endswith(",-9999")
