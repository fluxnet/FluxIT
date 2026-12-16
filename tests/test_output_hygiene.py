"""Three small output items (task 012, item 4).

ET has no SSITC axis of its own: its flag is FH2O's, and the entry it had
read a ``qc.foken.ET`` that nothing writes. The writer's detection of a
resumed CSV's header catches what can actually fail there and says so.
"""
from __future__ import annotations

import logging

from fluxit.config import SysCfg
from fluxit.output_fluxnet import _ssitc_itc_axis, derive_ssitc
from fluxit.timeline import Slot
from fluxit.writer import Checkpoint, OrderedWriter


def test_et_is_not_an_ssitc_axis_but_carries_fh2o_s_flag():
    assert "ET" not in _ssitc_itc_axis()
    out = {"FH2O": 1.0, "ET": 0.1, "qc.foken.LE": 10.0, "W_ITC_STAT": 20.0}
    d = derive_ssitc(out)
    assert d["ET_SSITC_TEST"] == d["FH2O_SSITC_TEST"]
    assert "ET_SSITC_TEST" not in derive_ssitc({"ET": 0.1, "W_ITC_STAT": 20.0})


def _writer(tmp_path):
    slots = [Slot(timestamp=0, ts_label="t0", file_path=tmp_path / "f0"),
             Slot(timestamp=1800, ts_label="t1", file_path=tmp_path / "f1")]
    syscfg = SysCfg(input_dir=tmp_path, output_path=tmp_path / "out.csv", output_format="csv",
                    glob_pattern="*", slot_seconds=1800, input_timezone="UTC", num_workers=1,
                    max_retries=1, cfg={"project.id": "T", "project.version": "0"})
    return OrderedWriter(syscfg, slots, project_id="T", project_version="0", slot_res_keys=["U"])


# A checkpoint is resumed from only when the output it names holds this
# run's rows (fluxit-229): otherwise the run writes the output again from
# its first half hour, and the log says why.

def test_a_resumed_csv_with_another_run_s_columns_is_written_again(tmp_path, caplog):
    w = _writer(tmp_path)
    (tmp_path / "out.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        w.restore_progress(Checkpoint(last_written_ts=1800))
    assert (w.next_idx, w._resumed, w._csv_header_written) == (0, False, False)
    assert [m for m in caplog.messages if "columns are not this run's" in m]


def test_an_empty_resumed_csv_is_written_again(tmp_path, caplog):
    w = _writer(tmp_path)
    (tmp_path / "out.csv").write_text("", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        w.restore_progress(Checkpoint(last_written_ts=1800))
    assert (w.next_idx, w._resumed, w._csv_header_written) == (0, False, False)
    assert [m for m in caplog.messages if "holds no header" in m]


def test_an_unreadable_resumed_csv_is_said_so(tmp_path, caplog, monkeypatch):
    w = _writer(tmp_path)
    (tmp_path / "out.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    def refuse(self, *a, **k):
        raise PermissionError("locked")

    monkeypatch.setattr(type(w.syscfg.output_path), "open", refuse)
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        w.restore_progress(Checkpoint(last_written_ts=1800))
    assert (w.next_idx, w._resumed, w._csv_header_written) == (0, False, False)
    assert [m for m in caplog.messages if "cannot be read" in m and "locked" in m]
