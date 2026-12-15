"""A controlled refusal and a crash are two different things (aqueduct task
fluxit-227): ``python -m fluxit.run`` logs a refusal (``fluxit.refusal.Refusal``)
as one ERROR line, "Refused: <reason>", without a traceback, and keeps
"Fatal error during run" with the traceback for anything else. Both exit 2.
fluxit-228 gave run.py's own worded refusals (and config.py's, onboard.py's,
store.py's on the run's path) a refusal class."""
from __future__ import annotations

import logging
import os
import pathlib
import subprocess
import sys

import pytest
from test_planar_fit_e2e import _MD, _slot_csv  # tests/ is on sys.path

from fluxit import run as fluxit_run
from fluxit.calibration import CalibrationError
from fluxit.dl_bundle import BundleError
from fluxit.drift import DriftError
from fluxit.io import SourceCollisionError
from fluxit.leave_out import LeaveOutError
from fluxit.refusal import (
    AssessmentRefusal,
    Refusal,
    SettingRefusal,
    StoreMissing,
    StoreRefusal,
    refusal_line,
)
from fluxit.steps.flux.spectral_assessment import NoAcceptedHalfHour
from fluxit.steps.flux.transfer_functions import UndeclaredSpeciesData
from fluxit.tob3 import Tob3Error

_SRC = pathlib.Path(fluxit_run.__file__).resolve().parents[1]

#: Every refusal class, with the built-in class it was before fluxit-227:
#: each ``except ValueError`` / ``except LookupError`` still catches it.
REFUSALS = {
    SourceCollisionError: ValueError,
    LeaveOutError: ValueError,
    Tob3Error: ValueError,
    BundleError: ValueError,
    CalibrationError: ValueError,
    DriftError: ValueError,
    NoAcceptedHalfHour: ValueError,
    UndeclaredSpeciesData: LookupError,
}


@pytest.mark.parametrize("cls", list(REFUSALS), ids=lambda c: c.__name__)
def test_each_refusal_class_is_a_refusal_and_what_it_was(cls):
    assert issubclass(cls, Refusal)
    assert issubclass(cls, REFUSALS[cls])


def test_the_reason_is_one_line():
    assert refusal_line(SourceCollisionError("two files\n  share a name\n")) == \
        "two files share a name"


def _guarded(monkeypatch, exc):
    def boom():
        raise exc
    monkeypatch.setattr(fluxit_run, "main", boom)
    monkeypatch.delenv("FLUXIT_DEBUG", raising=False)
    with pytest.raises(SystemExit) as stop:
        fluxit_run._main_guarded()
    return stop.value.code


def test_a_refusal_is_one_error_line_without_a_traceback(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="fluxit")
    code = _guarded(monkeypatch, LeaveOutError("leave_out names FOO,\nwhich the station lacks."))
    assert code == fluxit_run.EXIT_FATAL == 2
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert [r.getMessage() for r in errors] == [
        "Refused: leave_out names FOO, which the station lacks."]
    assert errors[0].exc_info is None
    assert not any("Fatal error" in r.getMessage() for r in caplog.records)


def test_a_crash_keeps_fatal_error_and_its_traceback(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="fluxit")
    code = _guarded(monkeypatch, KeyError("nobody expected this"))
    assert code == 2
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert [r.getMessage() for r in errors] == ["Fatal error during run"]
    assert errors[0].exc_info is not None and errors[0].exc_info[0] is KeyError
    assert not any(r.getMessage().startswith("Refused") for r in caplog.records)


def test_a_plain_value_error_is_still_a_crash(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="fluxit")
    _guarded(monkeypatch, ValueError("not a refusal class"))
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == [
        "Fatal error during run"]


def test_fluxit_debug_re_raises_a_refusal(monkeypatch):
    def boom():
        raise DriftError("no anchors")
    monkeypatch.setattr(fluxit_run, "main", boom)
    monkeypatch.setenv("FLUXIT_DEBUG", "1")
    with pytest.raises(DriftError):
        fluxit_run._main_guarded()


def _cli(*args, cwd):
    env = {**os.environ, "PYTHONPATH": str(_SRC)}
    env.pop("FLUXIT_DEBUG", None)
    return subprocess.run([sys.executable, "-m", "fluxit.run", *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=300, check=False)


def test_the_command_says_refused_for_two_files_of_one_name(tmp_path):
    """A real refusal through ``python -m fluxit.run``: two raw files share a
    bare name (fluxit-223's ``SourceCollisionError``)."""
    raw = tmp_path / "raw"
    for folder in ("a", "b"):
        (raw / folder).mkdir(parents=True)
        _slot_csv(raw / folder / "20250101_0000_test.csv", seed=1, n_rows=200)
    (tmp_path / "metadata.ini").write_text(_MD, encoding="utf-8")
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = RF\nversion = 0.0.1\nfile_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {tmp_path / 'metadata.ini'}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {tmp_path / 'out'}\n"
        f"store_dir = {tmp_path / 'store'}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\n", encoding="utf-8")
    done = _cli("--project-settings", str(ini), "onboard", cwd=tmp_path)
    assert done.returncode == 2, done.stderr[-2000:]
    refused = [ln for ln in done.stderr.splitlines() if "Refused: " in ln]
    assert len(refused) == 1, done.stderr[-2000:]
    assert "20250101_0000_test.csv" in refused[0]
    assert str(raw / "a" / "20250101_0000_test.csv") in refused[0]
    assert "Traceback" not in done.stderr and "Fatal error" not in done.stderr


def _project(tmp_path, *, metadata=True, output=True, store=None) -> pathlib.Path:
    """A one-file project: ``metadata`` False names no base_file, ``output``
    False no output_dir; ``store`` a manifest text written into the store."""
    raw = tmp_path / "raw"
    raw.mkdir()
    _slot_csv(raw / "20250101_0000_test.csv", seed=1, n_rows=200)
    (tmp_path / "metadata.ini").write_text(_MD, encoding="utf-8")
    if store is not None:
        (tmp_path / "store").mkdir()
        (tmp_path / "store" / "manifest.json").write_text(store, encoding="utf-8")
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = RF\nversion = 0.0.1\nfile_name_template = yyyymmdd_HHMM_test.csv\n\n"
        + (f"[metadata]\nbase_file = {tmp_path / 'metadata.ini'}\n\n" if metadata else "")
        + f"[io]\nraw_data_dir = {raw}\n"
        + (f"output_dir = {tmp_path / 'out'}\n" if output else "")
        + f"store_dir = {tmp_path / 'store'}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\n", encoding="utf-8")
    return ini


def _one_refusal(done) -> str:
    assert done.returncode == fluxit_run.EXIT_FATAL == 2, done.stderr[-2000:]
    refused = [ln for ln in done.stderr.splitlines() if "Refused: " in ln]
    assert len(refused) == 1, done.stderr[-2000:]
    assert "Traceback" not in done.stderr and "Fatal error" not in done.stderr
    return refused[0]


@pytest.mark.parametrize("cls, builtin", [
    (SettingRefusal, ValueError), (StoreRefusal, ValueError),
    (StoreMissing, FileNotFoundError), (AssessmentRefusal, ValueError)],
    ids=lambda c: getattr(c, "__name__", ""))
def test_run_py_worded_refusals_are_refusals_and_what_they_were(cls, builtin):
    """fluxit-228: the refusals run.py raised as a plain ValueError /
    FileNotFoundError keep that class, so every caller's except still holds."""
    assert issubclass(cls, Refusal)
    assert issubclass(cls, builtin)


def test_the_command_refuses_a_project_with_no_metadata(tmp_path):
    """No ``[metadata] base_file``: run.py's worded refusal (fluxit-228)."""
    ini = _project(tmp_path, metadata=False)
    line = _one_refusal(_cli("--project-settings", str(ini), "onboard", cwd=tmp_path))
    assert line.endswith("Refused: Missing [metadata].base_file (site metadata INI).")


def test_the_command_refuses_a_project_with_no_output_folder(tmp_path):
    """No ``[io] output_dir``: config.py's worded refusal (fluxit-228)."""
    ini = _project(tmp_path, output=False)
    line = _one_refusal(_cli("--project-settings", str(ini), "onboard", cwd=tmp_path))
    assert line.endswith("Refused: Missing [io].output_dir in INI.")


def test_the_command_refuses_to_reduce_before_onboarding(tmp_path):
    """``reduce`` with no store yet: a refusal, not a FileNotFoundError crash."""
    ini = _project(tmp_path)
    line = _one_refusal(_cli("--project-settings", str(ini), "reduce", cwd=tmp_path))
    assert f"No store at {tmp_path / 'store'}. Run 'fluxit onboard' first." in line


def test_the_command_keeps_the_traceback_for_a_crash(tmp_path):
    """A store whose manifest is not JSON: the reader's JSONDecodeError is a
    ValueError but no refusal class, so the command says "Fatal error during
    run" and prints the traceback."""
    ini = _project(tmp_path, store="{ this is not json")
    done = _cli("--project-settings", str(ini), "reduce", cwd=tmp_path)
    assert done.returncode == 2, done.stderr[-2000:]
    assert "Fatal error during run" in done.stderr and "Traceback" in done.stderr
    assert "Refused: " not in done.stderr
