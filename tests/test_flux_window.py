"""The flux averaging period is the stored slot's, and a project that asks
for another stops rather than being served wrong, or ignored.

Until 2026-09-21 ``[time] window_minutes`` was documented as free ("15, 20,
30, 60, or any divisor of 1440") and accepted unchecked. A run with a window
other than the slot exited 0 and wrote plausible rows: a 15-minute window
loaded the whole 30-minute slot and reported its flux under a 15-minute label,
a 60-minute window loaded the first half-hour of each hour and never read the
second. The key is gone; the end-to-end test below is that run, and it must
not produce output. See docs/evidence/2026-09-21-flux-window-support.md.
"""

from pathlib import Path

import pytest
from test_run_from_store import _run_main, _write_metadata_ini, _write_project_ini

from fluxit.config import build_syscfg_from_cfg, normalize_cfg


def _syscfg(tmp_path: Path, **time_keys):
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    flat = {"io.raw_data_dir": str(raw), "io.output_dir": str(tmp_path / "out")}
    flat.update({f"time.{k}": v for k, v in time_keys.items()})
    ini = tmp_path / "project.ini"
    return build_syscfg_from_cfg(normalize_cfg(flat, str(ini)), str(ini))


def test_the_period_is_the_slot(tmp_path):
    syscfg = _syscfg(tmp_path, slot_minutes="60")
    assert syscfg.slot_seconds == 3600
    assert not hasattr(syscfg, "window_seconds")


@pytest.mark.parametrize("window", ["15", "20", "30", "60", "22.5", "half an hour"])
def test_a_project_that_sets_window_minutes_stops(tmp_path, window):
    # Refused whatever the value, the slot's own included: a removed key that
    # is ignored gives half-hourly fluxes to someone who asked for 15 minutes.
    with pytest.raises(ValueError, match="window_minutes"):
        _syscfg(tmp_path, slot_minutes="30", window_minutes=window)


@pytest.mark.parametrize("window", ["15", "60"])
def test_processing_a_store_at_another_window_writes_nothing(monkeypatch, tmp_path, window):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "20250101_0000_test.csv").write_text("1,2,0.10\n3,4,-0.05\n", encoding="utf-8")
    (raw_dir / "20250101_0030_test.csv").write_text("5,6,0.02\n7,8,-0.03\n", encoding="utf-8")
    metadata_ini = tmp_path / "metadata.ini"
    _write_metadata_ini(metadata_ini)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    ini = tmp_path / "project.ini"
    _write_project_ini(ini, metadata_ini, raw_dir, out_dir, tmp_path / "store")
    _run_main(monkeypatch, ["python", "onboard", "--project-settings", str(ini)])

    ini.write_text(ini.read_text(encoding="utf-8").replace(
        "slot_minutes = 30\n", f"slot_minutes = 30\nwindow_minutes = {window}\n"),
        encoding="utf-8")
    with pytest.raises(ValueError, match="window_minutes"):
        _run_main(monkeypatch, ["python", "process", "--project-settings", str(ini)])
    assert not list(out_dir.glob("*output*.csv"))
