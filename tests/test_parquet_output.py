"""The parquet output path has to survive the columns that hold text.

Parquet is the default output format (``SysCfg.output_format``) and is chosen
for any output path that does not end in ``.csv``. Its schema typed every
metric column ``float64`` while the key list carries real strings: which
time-lag method ran, which spectral-correction path was taken and why, the
BADM instrument descriptors. Every end-to-end run in this repository writes
``.csv``, which is why the default path was never exercised.
"""

from __future__ import annotations

import dataclasses
import pathlib

import pytest

from fluxit.config import SysCfg
from fluxit.writer import ResultRow, is_text_column

pq = pytest.importorskip("pyarrow.parquet")


TEXT_KEYS = ["FC_SCF_PATH", "FC_SCF_PATH_REASON", "TIMELAG_DETECTION_METHOD",
             "CO2_TLAG_METHOD", "BADM_INST_MODEL_SA",
             # fluxit-256: the per-gas analyser model and the sonic's wref
             "BADM_INST_MODEL_GA_CO2", "BADM_INST_MODEL_GA_H2O", "BADM_INST_SA_GILL_ALIGN"]
NUMBER_KEYS = ["FC", "FC_SCF", "H_RANDUNC_HF", "FC_NR",
               # their numeric BADM neighbours stay numbers
               "BADM_INST_HEIGHT_SA", "BADM_INST_GA_CP_TUBE_LENGTH_GA_CO2",
               "BADM_INSTPAIR_EASTWARD_SEP_GA_H2O"]


@pytest.mark.parametrize("key", TEXT_KEYS)
def test_text_columns_are_recognised(key):
    assert is_text_column(key)


@pytest.mark.parametrize("key", NUMBER_KEYS)
def test_measurements_stay_numeric(key):
    assert not is_text_column(key)


def _syscfg(tmp_path: pathlib.Path) -> SysCfg:
    # Units off: the values are written as given. Without a cfg the output
    # scaling raised, and the row was written unscaled all the same until a
    # row whose scaling fails became a failed slot (fluxit-285).
    return SysCfg(input_dir=tmp_path,
                  output_path=tmp_path / "out.parquet",
                  output_format="parquet",
                  cfg={"units.enabled": "false"})


class _Slot:
    def __init__(self, ts):
        self.timestamp = ts


def test_a_row_with_text_columns_writes(tmp_path):
    """The case that failed: a run that recorded a correction path."""
    from fluxit.writer import OrderedWriter

    keys = NUMBER_KEYS + TEXT_KEYS
    ts = 1_600_000_000
    w = OrderedWriter(_syscfg(tmp_path), slots=[_Slot(ts)], project_id="TEST",
                      project_version="0", slot_res_keys=keys)
    assert w.syscfg.output_format == "parquet", "fell back to CSV instead of writing parquet"

    data = {k: 1.5 for k in NUMBER_KEYS}
    data.update({"FC_SCF_PATH": "ibrom", "FC_SCF_PATH_REASON": "small_flux",
                 "TIMELAG_DETECTION_METHOD": "covmax",
                 "CO2_TLAG_METHOD": "optimized", "BADM_INST_MODEL_SA": "R3-50",
                 "BADM_INST_MODEL_GA_CO2": "LI-7200RS", "BADM_INST_MODEL_GA_H2O": "LI-7200RS",
                 "BADM_INST_SA_GILL_ALIGN": "spar"})
    w.submit(ResultRow(timestamp=ts, ts_label="2020-09-13 12:00",
                       status="ok", reason="", file_path="f.dat", file_hash="h",
                       data=data))
    w.close()

    table = pq.read_table(tmp_path / "out.parquet")
    assert table.num_rows == 1
    schema = {f.name: str(f.type) for f in table.schema}
    for k in TEXT_KEYS:
        assert schema[k] == "string", f"{k} typed {schema[k]}"
    for k in NUMBER_KEYS:
        assert schema[k] == "double", f"{k} typed {schema[k]}"
    row = table.to_pylist()[0]
    assert row["FC_SCF_PATH"] == "ibrom"
    assert row["BADM_INST_MODEL_GA_CO2"] == "LI-7200RS"
    assert row["BADM_INST_SA_GILL_ALIGN"] == "spar"
    assert row["FC"] == pytest.approx(1.5)


def test_parquet_is_the_default_format(tmp_path):
    """Not an accident of this test: it is what SysCfg defaults to."""
    cfg = SysCfg(input_dir=tmp_path, output_path=tmp_path / "x.parquet")
    assert cfg.output_format == "parquet"
    assert dataclasses.replace(cfg, output_format="csv").output_format == "csv"
