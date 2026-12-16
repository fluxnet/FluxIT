"""A variable whose output scaling fails is written missing; the slot stays
``ok`` (fluxit-287).

fluxit-285 made a row whose scaling raised a failed slot, so a failure in
one secondary variable failed every half hour of a run. Now a failure tied
to one variable writes that variable's missing value in that slot, the rest
of the row is written scaled, and the slot stays ``ok``; the writer says each
variable and distinct error once, at error level, with the slots it hit, and
:meth:`OrderedWriter.scaling_failed_columns` gives the run's summary the
variables. A failure not tied to one variable (the output units cannot be
read at all) is still fluxit-285's failed slot.
"""
from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from datetime import timedelta

import pytest

from fluxit import output_units
from fluxit import units as units_mod
from fluxit.config import SysCfg, normalize_cfg
from fluxit.writer import OrderedWriter, ResultRow


@dataclass
class _Slot:
    timestamp: int
    ts_label: str
    file_path: str = "/p"
    store_dir: object = None


_KEYS = ["TIMESTAMP_START", "TIMESTAMP_END", "DOY_START", "DOY_END", "FC", "H", "TA", "PA"]
_N = 4


def _syscfg(tmp_path, profile: str = "FLUXNET") -> SysCfg:
    cfg = normalize_cfg({"project.id": "T", "units.output_profile": profile},
                        str(tmp_path / "p.ini"))
    return SysCfg(input_dir=tmp_path, output_path=tmp_path / "out.csv",
                  output_format="csv", slot_seconds=1800, input_timezone="UTC",
                  glob_pattern="*", cfg=cfg)


def _ok(i: int) -> ResultRow:
    # SI, as a slot's results are: FC mol m-2 s-1, TA K, PA Pa.
    return ResultRow(timestamp=1800 * i, ts_label=f"t{i}",
                     data={"FC": 1e-6 * (i + 1), "H": 10.0 * (i + 1),
                           "TA": 293.15 + i, "PA": 101325.0 + i},
                     file_path=f"/p{i}", file_hash=f"h{i}", status="ok", reason="processed")


def _read(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write(tmp_path, name: str, profile: str = "FLUXNET"):
    (tmp_path / name).mkdir()
    syscfg = _syscfg(tmp_path / name, profile)
    writer = OrderedWriter(syscfg, [_Slot(1800 * i, f"t{i}") for i in range(_N)],
                           project_id="T", project_version="v", slot_res_keys=_KEYS,
                           utc_offset=timedelta(hours=1))
    written: list[ResultRow] = []
    for i in range(_N):
        written += writer.submit(_ok(i))
    writer.close()
    return _read(syscfg.output_path), written, writer, syscfg


def _failing_for(monkeypatch, key: str, exc: Exception) -> None:
    """Make the conversion of output key ``key`` raise ``exc``; every other
    key is converted by the real function."""
    real = units_mod._scale_value

    def scale(k, *args, **kwargs):
        if k == key:
            raise exc
        return real(k, *args, **kwargs)

    monkeypatch.setattr(units_mod, "_scale_value", scale)


@pytest.mark.parametrize("profile, missing", [("FLUXNET", "-9999"), ("Human", "NaN")])
def test_a_variable_whose_scaling_fails_is_written_missing(tmp_path, monkeypatch, caplog,
                                                           profile, missing):
    reference, _, _, _ = _write(tmp_path, "ref", profile)
    _failing_for(monkeypatch, "PA", KeyError("no conversion for PA"))
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        rows, written, writer, syscfg = _write(tmp_path, "run", profile)

    for i in range(_N):
        # The variable is the output's missing value in every slot ...
        assert rows[i]["PA"] == missing
        assert reference[i]["PA"] not in ("", "-9999", "NaN")
        # ... every other column is written as without the failure, scaled ...
        assert {k: v for k, v in rows[i].items() if k != "PA"} == \
               {k: v for k, v in reference[i].items() if k != "PA"}
        # ... and the slot is ok, for the file and for the run's summary.
        assert (rows[i]["status"], rows[i]["reason"]) == ("ok", "processed")
        assert (written[i].status, written[i].reason) == ("ok", "processed")
    # Scaled for real: FC in umol m-2 s-1 under both profiles, TA in degC
    # under FLUXNET.
    assert float(rows[0]["FC"]) == pytest.approx(1.0)
    if profile == "FLUXNET":
        assert float(rows[0]["TA"]) == pytest.approx(20.0)
    # One error line for the variable and its error, with the slots it hit;
    # nothing at warning level per row.
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "PA" in errors[0] and f"{_N} slot(s)" in errors[0]
    assert "KeyError: 'no conversion for PA'" in errors[0]
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]
    assert writer.scaling_failed_columns() == {"PA": _N}
    # The unit table names the column's profile unit, never an SI one: no
    # row wrote it, so no row's unit is recorded for it.
    reference_units = output_units.read_units(tmp_path / "ref" / "out.csv")
    assert output_units.read_units(syscfg.output_path) == reference_units


def test_each_variable_and_error_is_said_once(tmp_path, monkeypatch, caplog):
    real = units_mod._scale_value

    def scale(k, value, *args, **kwargs):
        if k == "PA" and float(value) in (101325.0, 101327.0):
            raise ValueError("bad PA")
        if k == "PA":
            raise TypeError("odd PA")
        if k == "TA" and float(value) == 293.15:
            raise ValueError("bad TA")
        return real(k, value, *args, **kwargs)

    monkeypatch.setattr(units_mod, "_scale_value", scale)
    with caplog.at_level(logging.ERROR, logger="fluxit"):
        rows, _, writer, _ = _write(tmp_path, "run")

    messages = sorted(r.getMessage() for r in caplog.records if r.levelno == logging.ERROR)
    assert len(messages) == 3
    assert [m for m in messages if "PA" in m and "2 slot(s)" in m and "ValueError: bad PA" in m]
    assert [m for m in messages if "PA" in m and "2 slot(s)" in m and "TypeError: odd PA" in m]
    assert [m for m in messages if "TA" in m and "1 slot(s)" in m and "ValueError: bad TA" in m]
    assert writer.scaling_failed_columns() == {"PA": 4, "TA": 1}
    assert [r["TA"] == "-9999" for r in rows] == [True, False, False, False]
    assert all(r["status"] == "ok" for r in rows)


def test_a_failure_tied_to_no_variable_is_still_a_failed_slot(tmp_path, monkeypatch, caplog):
    """The output units cannot be read at all: nothing ties the failure to
    one variable, so the row is fluxit-285's failed slot."""
    real = units_mod.get_profile_units

    def no_profile(name):
        # The SI profile the writer infers the computed units from still
        # reads; the output's does not.
        if name == "SI":
            return real(name)
        raise KeyError(f"no profile {name}")

    monkeypatch.setattr(units_mod, "get_profile_units", no_profile)
    with caplog.at_level(logging.ERROR, logger="fluxit"):
        rows, written, writer, _ = _write(tmp_path, "run")

    for i in range(_N):
        assert rows[i]["status"] == "error"
        assert rows[i]["reason"] == "output scaling failed: KeyError: 'no profile FLUXNET'"
        assert rows[i]["FC"] == rows[i]["PA"] == "-9999"
        assert written[i].status == "error"
    assert writer.scaling_failed_columns() == {}
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and f"{_N} slot(s)" in errors[0]


def test_a_quantity_whose_conversion_fails_is_written_missing(tmp_path, monkeypatch):
    """The value that arrives as a pint quantity follows the same rule: it
    used to be written in its own unit, labelled so."""
    import pint

    ureg = pint.UnitRegistry()
    _failing_for(monkeypatch, "TA", pint.DimensionalityError("kelvin", "pascal"))
    syscfg = _syscfg(tmp_path)
    writer = OrderedWriter(syscfg, [_Slot(0, "t0")], project_id="T", project_version="v",
                           slot_res_keys=_KEYS)
    row = _ok(0)
    row.data["TA"] = ureg.Quantity(293.15, "K")
    writer.submit(row)
    writer.close()
    (out,) = _read(syscfg.output_path)
    assert out["TA"] == "-9999" and out["status"] == "ok"
    assert writer.scaling_failed_columns() == {"TA": 1}


def test_the_scaler_reports_its_failures_by_key(monkeypatch):
    """``_scale_metrics_for_output(failures=)`` names each key it wrote
    missing; the key is ``None`` in what it returns and has no unit."""
    _failing_for(monkeypatch, "TA", RuntimeError("boom"))
    failures: dict[str, str] = {}
    written: dict[str, str] = {}
    out = units_mod._scale_metrics_for_output(
        {"units.output_profile": "FLUXNET"}, {"TA": 293.15, "FC": 2e-6, "TA_COUNT": 5},
        {"TA": "K", "FC": "mol/m^2/s"}, "", written_units=written, failures=failures)
    assert failures == {"TA": "RuntimeError: boom"}
    assert out["TA"] is None and "TA" not in written
    assert out["FC"] == pytest.approx(2.0) and out["TA_COUNT"] == 5
