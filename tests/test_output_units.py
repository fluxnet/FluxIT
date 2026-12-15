"""The unit of every output column (fluxit-255).

The writer's scaling reports the unit it leaves each value in
(``units._scale_metrics_for_output(written_units=...)``); the writer keeps
them per column and writes ``<output stem>.units.json`` beside the output
(``fluxit.output_units``), which ``read_units`` gives back. A flux's unit is
the one its value was converted to, so FC is in umol, FH2O in mmol and FCH4
in nmol m-2 s-1 under FLUXNET, and the value is the SI value in that unit.
The bench test runs one ghg-week day through the default chain and checks
every column has a unit and the flux columns' units against their values.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pint
import pytest
import testdata

from fluxit import output_units
from fluxit.units import _scale_metrics_for_output

_UREG = pint.UnitRegistry()


def _scaled(profile: str, flat: dict, units_current: dict, **cfg) -> tuple[dict, dict]:
    written: dict = {}
    out = _scale_metrics_for_output({"units.output_profile": profile, **cfg}, flat,
                                    units_current, "", written_units=written)
    return out, written


@pytest.mark.parametrize(("flux", "unit"), [("FC", "umol/m^2/s"), ("FH2O", "mmol/m^2/s"),
                                            ("FCH4", "nmol/m^2/s")])
def test_a_flux_is_written_in_the_unit_the_table_names(flux, unit):
    si = 2.5e-6
    out, written = _scaled("FLUXNET", {flux: si}, {flux: "mol/m^2/s"})
    assert written[flux] == unit
    assert out[flux] == pytest.approx(_UREG.Quantity(si, "mol/m^2/s").to(unit).magnitude)


def test_a_quantity_is_written_in_the_unit_it_was_converted_to():
    out, written = _scaled("FLUXNET", {"FCH4": _UREG.Quantity(3e-9, "mol/m^2/s")}, {})
    assert written["FCH4"] == "nmol/m^2/s" and out["FCH4"] == pytest.approx(3.0)


def test_under_si_a_flux_stays_in_mol():
    out, written = _scaled("SI", {"FC": 2.5e-6}, {"FC": "mol/m^2/s"})
    assert written["FC"] == "mol/m^2/s" and out["FC"] == 2.5e-6


def test_unscaled_output_names_the_units_the_values_are_in():
    flat = {"FC": 2.5e-6, "T_SONIC": 290.0, "U_COUNT": 18000}
    out, written = _scaled("FLUXNET", flat, {"FC": "mol/m^2/s", "T_SONIC": "K"},
                           **{"units.enabled": "false"})
    assert out == flat
    assert written == {"FC": "mol/m^2/s", "T_SONIC": "K", "U_COUNT": "1"}


def test_a_temperature_and_its_spread_are_in_degc():
    out, written = _scaled("FLUXNET", {"T_SONIC": 290.0, "T_SONIC_SIGMA": 0.5},
                           {"T_SONIC": "K"})
    assert written == {"T_SONIC": "degC", "T_SONIC_SIGMA": "degC"}
    assert out["T_SONIC"] == pytest.approx(16.85) and out["T_SONIC_SIGMA"] == 0.5


def test_the_table_takes_the_record_first_then_its_rules():
    cols = ["timestamp", "status", "TIMESTAMP_START", "FC", "FC_SCF", "CO2_TLAG_USED",
            "W_CO2_MEAS_COV", "W_T_SONIC_COV", "U_V_COV", "USTAR", "ET_UNCORR", "FCH4",
            "HPATH_GA_CH4", "VPD_USED"]
    t = output_units.table(cols, {"FC": "umol/m^2/s"}, {"units.output_profile": "FLUXNET"},
                           filled=set(cols) - {"FCH4"})
    assert list(t) == cols
    assert t == {"timestamp": "s", "status": "-", "TIMESTAMP_START": "YYYYMMDDHHMM",
                 "FC": "umol/m^2/s", "FC_SCF": "1", "CO2_TLAG_USED": "s",
                 "W_CO2_MEAS_COV": "m*umol/mol/s", "W_T_SONIC_COV": "K*m/s",
                 "U_V_COV": "m^2/s^2", "USTAR": "m/s", "ET_UNCORR": "mm/h",
                 # FCH4 no row filled: the unit a value of its type is written in
                 "FCH4": "nmol/m^2/s", "HPATH_GA_CH4": "cm", "VPD_USED": "hPa"}


def test_a_filled_column_the_scaling_did_not_convert_is_not_given_the_profiles_unit():
    # FC typed as a CO2 flux, filled, never recorded: the scaling left it as
    # it was computed, so umol (the profile's) would be a guess.
    t = output_units.table(["FC"], {}, {"units.output_profile": "FLUXNET"}, filled={"FC"})
    assert t == {"FC": ""}


def test_an_override_names_the_unit_it_converts_to():
    cfg = {"units.output_profile": "FLUXNET", "units.override.FC": "mol/m^2/s"}
    assert output_units.column_unit("FC", cfg) == "mol/m^2/s"


def test_the_table_is_written_beside_the_output_and_read_back(tmp_path):
    out = tmp_path / "fluxit__X__output.csv"
    out.write_text("timestamp,FC\n", encoding="utf-8")
    path = output_units.write_units(out, ["timestamp", "FC"], {"FC": "umol/m^2/s"},
                                    {"units.output_profile": "FLUXNET"}, {"FC"})
    assert path == tmp_path / "fluxit__X__output.units.json"
    assert output_units.read_units(out) == {"timestamp": "s", "FC": "umol/m^2/s"}
    assert json.loads(path.read_text(encoding="utf-8"))["profile"] == "FLUXNET"


# ── One ghg-week day through the default chain ──

_BENCH = testdata.bench()
_GHG = _BENCH / "ghg-week"
_AUX = ("U@B", "V@B", "W@B", "T_SONIC@B")


def _run(*argv: str) -> None:
    from fluxit import run as fluxit_run
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["python", *argv])
        fluxit_run.main()


@pytest.fixture(scope="module")
def ghg_output(tmp_path_factory) -> tuple[Path, Path]:
    if not (_GHG / "data").is_dir():
        pytest.skip(f"the test bench is absent: {_BENCH} lacks ghg-week")
    from fluxit.identify import identify
    root = tmp_path_factory.mktemp("ghg255")
    subprocess.run([sys.executable, "-m", "fluxit.build_metadata_timeline", "--from-ghg",
                    str(_GHG / "data"), "--out-dir", str(root / "md"), "--id", "KH"],
                   capture_output=True, text=True, check=True)
    lines = []
    for ln in (root / "md" / "metadata_KH.ini").read_text(encoding="utf-8").splitlines(keepends=True):
        if ln.startswith("columns = "):
            head, body = ln.split("=", 1)
            ln = head + "= " + ", ".join("IGNORE" if c.strip() in _AUX else c.strip()
                                         for c in body.split(",")) + "\n"
        lines.append(ln)
    md = root / "md" / "metadata.ini"
    md.write_text("".join(lines), encoding="utf-8")
    r = identify([_GHG])
    (raw,) = r.groups["raw"]
    (bio,) = r.groups["biomet"]
    keys = {"project.id": "GHG255", "metadata.base_file": str(md), "metadata.validation": "warn",
            "io.raw_data_dir": raw.ini["io.raw_data_dir"], **bio.ini,
            "onboarding.start_date": "2025-04-05 00:00", "onboarding.end_date": "2025-04-06 00:00",
            "io.output_dir": str(root / "out"), "io.store_dir": str(root / "store"),
            "runtime.num_workers": "2",
            "output.dynamic_filename_pattern": "fluxit__${id}__output.csv"}
    sections: dict[str, list[str]] = {}
    for k, v in keys.items():
        s, key = k.split(".", 1)
        sections.setdefault(s, []).append(
            f"{key} = " + ("\n    ".join(map(str, v)) if isinstance(v, list) else str(v)))
    ini = root / "project.ini"
    ini.write_text("".join(f"[{s}]\n" + "\n".join(b) + "\n\n" for s, b in sections.items()),
                   encoding="utf-8")
    _run("run", "--project-settings", str(ini))
    return root / "out" / "fluxit__GHG255__output.csv", root / "store"


def _columns(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    out = {}
    for i, name in enumerate(rows[0]):
        vals = []
        for r in rows[1:]:
            try:
                v = float(r[i])
            except ValueError:
                v = np.nan
            vals.append(np.nan if v in (-9999.0, -6999.0) else v)
        out[name] = np.asarray(vals)
    return out


def test_ghg_week_every_column_has_a_unit(ghg_output):
    out, store = ghg_output
    with out.open(newline="", encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    units = output_units.read_units(out)
    assert list(units) == header
    # The only columns without one: the biomet logger's own channels the
    # store keeps no unit for (the LI-COR biomet header declares "other" for
    # most of them, and onboarding keeps no unit for an untyped column).
    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    untyped = set(manifest["biomet_column_schema"]) - set(manifest["biomet_units"])
    unknown = {c for c, u in units.items() if not u}
    assert unknown <= untyped, unknown - untyped


def test_ghg_week_flux_units_match_their_values(ghg_output):
    out, _store = ghg_output
    units = output_units.read_units(out)
    assert units["FC"] == "umol/m^2/s" and units["FH2O"] == "mmol/m^2/s"
    assert units["LE"] == units["H"] == "W/m^2" and units["SPECIFIC_HEAT_EVAP"] == "J/kg"
    assert units["RHO_DRY"] == "mol/m^3" and units["W_CO2_MEAS_COV"] == "m*umol/mol/s"
    c = _columns(out)
    # LE [W m-2] = FH2O x M_w x lambda: FH2O in mmol m-2 s-1 is x 1e-3 mol.
    fh2o_si = _UREG.Quantity(c["FH2O"], units["FH2O"]).to("mol/m^2/s").magnitude
    le = fh2o_si * 18.01528e-3 * c["SPECIFIC_HEAT_EVAP"]
    ok = np.isfinite(le) & np.isfinite(c["LE"]) & (np.abs(c["LE"]) > 5)
    assert ok.sum() >= 10
    assert np.median(c["LE"][ok] / le[ok]) == pytest.approx(1.0, rel=0.02)
    # FC_UNCORR = rho_dry x w'c' (a dry mixing ratio, no WPL term): the two
    # units must agree to within the corrections' size, not a 1e6.
    fc_si = _UREG.Quantity(c["FC_UNCORR"], units["FC_UNCORR"]).to("mol/m^2/s").magnitude
    cov_si = _UREG.Quantity(c["W_CO2_MEAS_COV"], units["W_CO2_MEAS_COV"]).to("m/s").magnitude
    ok = np.isfinite(fc_si) & np.isfinite(cov_si) & (np.abs(cov_si) > 0)
    assert ok.sum() >= 10
    ratio = np.median(fc_si[ok] / (c["RHO_DRY"][ok] * cov_si[ok]))
    assert 0.8 < ratio < 1.25, ratio
