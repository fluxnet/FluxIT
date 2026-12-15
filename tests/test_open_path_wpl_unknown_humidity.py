"""An open-path gas whose WPL dilution term cannot be formed keeps the thermal
term, as in EddyPro (task 084).

EddyPro's open-path cascade (src_rp/fluxes23_rp.f90:419-439 for co2, 620-636
for ch4, 795-813 for gas4) takes both WPL terms where E, H and sigma are
known, the thermal term alone where E or sigma is not,

    F = F_raw + (H + Burba terms) c / (rho cp Ta),

the water term alone where H is not, and none where neither is. E and LE need
sigma (66-79) and are lost. fluxit refused (sigma None) or gave NaN (sigma
NaN) for every open-path gas instead; since tasks 079 and 082 a slot of
unknown humidity -- the H2O mean NaN or at or below zero -- is computed with
dry air, sigma NaN, and so had FC empty where EddyPro has a number.

Each gas's WPL record now says which terms it carries (``terms``), and the
output's ``<FLUX>_WPL_TERMS`` writes it beside every corrected flux. fluxit
has no Burba terms (BURBA_METHOD 0), so they are zero here as in EddyPro
without them.
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd
import pytest
from slot_science import slot_science

from fluxit import run as fluxit_run
from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.constants import MU, MW
from fluxit.run import _final_fx_value, _flatten_sa_results
from fluxit.steps.flux.fluxes import (
    WPL_TERMS_FULL,
    WPL_TERMS_THERMAL,
    _apply_humidity_correction,
    _matter_wpl,
    _strip_pint,
    h2o_humidity_fixed_point,
)
from fluxit.steps.flux.thermodynamics import AIR_DENSITY_DRY_AIR, thermodynamics_driver
from fluxit.writer import is_text_column

TS = 271.4            # K, the sonic mean: cold, dry air
P = 100_100.0         # Pa
MEAN_CO2 = 0.0175     # mol m-3
MEAN_CH4 = 8.6e-5     # mol m-3
F_H2O = 1.2e-3        # mol m-2 s-1, the raw open-path water flux
F_CO2 = -6e-6         # mol m-2 s-1
F_CH4 = 2e-9          # mol m-2 s-1
H_RAW = 60.0          # W m-2, the sonic heat flux


def _raw(flux: float, path_type: str = "open") -> dict:
    return {"raw": flux, "raw_scf": flux, "scf": 1.0, "measure_type": "MD",
            "path_type": path_type, "allow_openpath_mr": False, "mass_factor": 1.0}


def _dry_air_td(h2o_mean: float) -> dict:
    """What thermodynamics hands the flux stage for this H2O mean: dry air
    where it is NaN or at or below zero (tasks 079, 082)."""
    st = {"T_SONIC@A": TS, "PA@B": P, "H2O_MOLAR_DENSITY@B": h2o_mean,
          "CO2_MOLAR_DENSITY@B": MEAN_CO2}
    res = SonicResults(anemometer_id="A", st=st)
    md = {"Site": {"elevation": "40"},
          "instrument.A": {"id": "sonic", "type": "anemometer", "model": "gill_hs"},
          "instrument.B": {"id": "irga", "type": "gas_analyzer", "model": "li7500"}}
    _, _, res = thermodynamics_driver(normalize_cfg({}, "x.ini"), md, res, science_variables=slot_science(res.st), bm=None,
                                      primary_h2o_ga="B")
    return _strip_pint(res.td)          # as fluxes_driver hands it over


def _matter(*, h2o: float | None = F_H2O, path_type: str = "open"):
    matter = {"CO2_MOLAR_DENSITY@B": {"raw": _raw(F_CO2, path_type)},
              "CH4_MOLAR_DENSITY@B": {"raw": _raw(F_CH4, path_type)}}
    if h2o is not None:
        matter["H2O_MOLAR_DENSITY@B"] = {"raw": _raw(h2o, path_type)}
    return matter


def _corrections(matter: dict, td: dict, st: dict) -> dict:
    """fluxes_driver's order: the water WPL with the raw H, the humidity
    correction of H, the two iterated together, then the other gases."""
    energy = {"H": {"raw": {"raw": H_RAW, "scf": 1.0}}}
    fx = {"matter": matter, "energy": energy}
    _matter_wpl(matter, td, st, energy, "wpl_h2o")
    _apply_humidity_correction(energy, fx, td)
    h2o_humidity_fixed_point(fx, td, st)
    _matter_wpl(matter, td, st, energy, "wpl")
    return fx


def _flatten(fx: dict, td: dict) -> dict:
    sa = SonicResults(anemometer_id="A")
    sa.fx = fx
    sa.td = td
    out: dict = {}
    _flatten_sa_results("A", sa, {}, out)
    return out


def _eddypro_thermal_only(f_raw: float, c: float, td: dict, h: float) -> float:
    """fluxes23_rp.f90:426-430 with the Burba terms zero: the gas flux plus
    (H / (rho cp Ta)) times its mean density."""
    return f_raw + h * c / (td["RHO_CP"] * td["TA"])


@pytest.mark.parametrize("h2o_mean", [-0.045, 0.0, float("nan")],
                         ids=["negative", "zero", "nan"])
def test_a_dry_air_slot_keeps_each_gas_with_the_thermal_term_as_eddypro(h2o_mean):
    td = _dry_air_td(h2o_mean)
    assert td["AIR_DENSITY_ASSUMPTION"] == AIR_DENSITY_DRY_AIR
    assert not math.isfinite(td["SIGMA"])
    st = {"H2O_MOLAR_DENSITY@B": h2o_mean, "CO2_MOLAR_DENSITY@B": MEAN_CO2,
          "CH4_MOLAR_DENSITY@B": MEAN_CH4}
    matter = _matter()
    fx = _corrections(matter, td, st)

    # E unknown: EddyPro leaves H without its humidity correction (158-169)
    assert fx["energy"]["H"]["humidity"]["raw"] == H_RAW
    for var, f_raw, c in (("CO2_MOLAR_DENSITY@B", F_CO2, MEAN_CO2),
                          ("CH4_MOLAR_DENSITY@B", F_CH4, MEAN_CH4)):
        wpl = matter[var]["wpl"]
        assert wpl["terms"] == WPL_TERMS_THERMAL
        assert not wpl["skipped"] and not wpl.get("refused")
        assert wpl["dilution_term"] is None and wpl["h2o_source"] is None
        assert "density ratio is unknown" in wpl["reason"]
        assert wpl["flux"] == pytest.approx(
            _eddypro_thermal_only(f_raw, c, td, H_RAW), rel=1e-12)
        assert _final_fx_value(matter[var]) == wpl["flux"]

    out = _flatten(fx, td)
    assert np.isfinite(out["FC@B"]) and np.isfinite(out["FCH4@B"])
    assert out["FC_WPL_TERMS@B"] == out["FCH4_WPL_TERMS@B"] == "thermal"
    assert not any("_WPL_H2O_SOURCE" in k for k in out)
    # the water flux stays lost, and LE with it
    fh2o = out.get("FH2O@B")
    assert fh2o is None or not np.isfinite(fh2o)
    assert out.get("LE") is None or not np.isfinite(out["LE"])
    assert "FH2O_WPL_TERMS@B" not in out


def test_without_sigma_the_gases_keep_the_thermal_term_and_h2o_is_refused():
    """sigma absent (not NaN): H2O is refused as before; the gases do as above."""
    td = _dry_air_td(-0.045)
    td.pop("SIGMA", None)
    st = {"H2O_MOLAR_DENSITY@B": -0.045, "CO2_MOLAR_DENSITY@B": MEAN_CO2,
          "CH4_MOLAR_DENSITY@B": MEAN_CH4}
    matter = _matter()
    _corrections(matter, td, st)
    assert matter["H2O_MOLAR_DENSITY@B"]["wpl"]["refused"]
    assert _final_fx_value(matter["H2O_MOLAR_DENSITY@B"]) is None
    co2 = matter["CO2_MOLAR_DENSITY@B"]["wpl"]
    assert co2["terms"] == WPL_TERMS_THERMAL
    assert co2["flux"] == pytest.approx(
        _eddypro_thermal_only(F_CO2, MEAN_CO2, td, H_RAW), rel=1e-12)


# A moist slot: biomet humidity known, so sigma is.
MOIST = {"TA": 293.15, "RHO_CP": 1200.0, "RHO_DRY": 40.9, "SIGMA": 0.0106,
         "RHO_W": 0.0108, "RHO_AIR": 1.19, "LAMBDA": 2.45e6, "Q": 0.0105}


def test_sigma_known_but_no_water_vapour_flux_keeps_the_thermal_term():
    """An open-path CO2 analyser on a site with no water-vapour flux at all:
    EddyPro's Flux3%E is missing, so its thermal-only branch."""
    st = {"CO2_MOLAR_DENSITY@B": MEAN_CO2, "CH4_MOLAR_DENSITY@B": MEAN_CH4}
    matter = _matter(h2o=None)
    fx = _corrections(matter, dict(MOIST), st)
    co2 = matter["CO2_MOLAR_DENSITY@B"]["wpl"]
    assert co2["terms"] == WPL_TERMS_THERMAL
    assert "no water-vapour flux" in co2["reason"]
    assert co2["flux"] == pytest.approx(
        _eddypro_thermal_only(F_CO2, MEAN_CO2, MOIST, H_RAW), rel=1e-12)
    out = _flatten(fx, dict(MOIST))
    assert out["FC_WPL_TERMS@B"] == "thermal"


def test_sigma_known_and_the_water_flux_nan_keeps_the_thermal_term():
    """The analyser's water covariance missing (NaN) beside a known sigma."""
    st = {"H2O_MOLAR_DENSITY@B": 0.6, "CO2_MOLAR_DENSITY@B": MEAN_CO2,
          "CH4_MOLAR_DENSITY@B": MEAN_CH4}
    matter = _matter(h2o=float("nan"))
    fx = _corrections(matter, dict(MOIST), st)
    co2 = matter["CO2_MOLAR_DENSITY@B"]["wpl"]
    assert co2["terms"] == WPL_TERMS_THERMAL
    # H keeps its uncorrected value where the water flux is unknown (task 079)
    assert fx["energy"]["H"]["humidity"]["raw"] == H_RAW
    assert co2["flux"] == pytest.approx(
        _eddypro_thermal_only(F_CO2, MEAN_CO2, MOIST, H_RAW), rel=1e-12)
    h2o = matter["H2O_MOLAR_DENSITY@B"]["wpl"]["flux"]
    assert h2o is None or not math.isfinite(h2o)


def test_a_normal_slot_is_computed_exactly_as_before():
    """sigma and E known: both terms, the same number as before the change
    (Webb et al. 1980 eq. 24 through the corrected E), and the record and
    columns say so."""
    st = {"H2O_MOLAR_DENSITY@B": 0.6, "CO2_MOLAR_DENSITY@B": MEAN_CO2,
          "CH4_MOLAR_DENSITY@B": MEAN_CH4}
    matter = _matter()
    fx = _corrections(matter, dict(MOIST), st)
    h = fx["energy"]["H"]["humidity"]["raw"]
    assert h != H_RAW                                   # the correction ran
    e_mol = matter["H2O_MOLAR_DENSITY@B"]["wpl"]["flux"]
    assert math.isfinite(e_mol)
    for var, f_raw, c in (("CO2_MOLAR_DENSITY@B", F_CO2, MEAN_CO2),
                          ("CH4_MOLAR_DENSITY@B", F_CH4, MEAN_CH4)):
        wpl = matter[var]["wpl"]
        before = (f_raw + (c / MOIST["RHO_DRY"]) * (e_mol * MW["H2O"] / MW["H2O"])
                  / (1.0 + MU * MOIST["SIGMA"])
                  + (c / MOIST["TA"]) * (h / MOIST["RHO_CP"]))
        assert wpl["flux"] == pytest.approx(before, rel=1e-15)
        assert wpl["terms"] == WPL_TERMS_FULL
        assert wpl["h2o_source"] == "H2O_MOLAR_DENSITY@B"
        assert "reason" not in wpl
    assert matter["H2O_MOLAR_DENSITY@B"]["wpl"]["terms"] == WPL_TERMS_FULL
    out = _flatten(fx, dict(MOIST))
    assert out["FC_WPL_TERMS@B"] == out["FCH4_WPL_TERMS@B"] == "dilution+thermal"
    assert out["FH2O_WPL_TERMS@B"] == "dilution+thermal"
    assert out["FC_WPL_H2O_SOURCE@B"] == "H2O_MOLAR_DENSITY@B"


def test_a_closed_path_density_is_not_given_the_open_path_branch():
    """The task is the open path; a closed-path molar density without sigma
    is refused as before, and with sigma NaN stays NaN."""
    st = {"H2O_MOLAR_DENSITY@B": 0.6, "CO2_MOLAR_DENSITY@B": MEAN_CO2,
          "CH4_MOLAR_DENSITY@B": MEAN_CH4}
    td = dict(MOIST)
    td.pop("SIGMA")
    matter = _matter(path_type="closed")
    _corrections(matter, td, st)
    assert matter["CO2_MOLAR_DENSITY@B"]["wpl"]["refused"]
    td = dict(MOIST, SIGMA=float("nan"))
    matter = _matter(path_type="closed")
    fx = _corrections(matter, td, st)
    assert not math.isfinite(matter["CO2_MOLAR_DENSITY@B"]["wpl"]["flux"])
    assert not any(k.startswith("FC_WPL_TERMS") for k in _flatten(fx, td))


def test_the_terms_column_is_text():
    assert is_text_column("FC_WPL_TERMS")
    assert is_text_column("FCH4_WPL_TERMS")
    assert is_text_column("FH2O_WPL_TERMS")


# ---------------------------------------------------------------------------
# Through the engine: an open-path site, the second slot's H2O mean below zero

_MD = """[Site]
latitude = 55.486
longitude = 11.646
elevation = 40
measurement_height = 3.5
canopy_height = 1.0
sampling_frequency = 10
utc_offset = +00:00
input_timestamp = utc
input_timestamp_reference = start

[instrument.A]
id = sonic
type = anemometer
model = csat3
height = 3.5
north_offset = 0
wformat = uvw
wref = spar

[instrument.B]
id = irga
type = gas_analyzer
model = LI-7500
path_type = open

[profile.v1]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MOLAR_DENSITY@B, H2O_MOLAR_DENSITY@B
expected_cols = 6

[vid.U@A]
source_units = m/s

[vid.V@A]
source_units = m/s

[vid.W@A]
source_units = m/s

[vid.T_SONIC@A]
source_units = K

[vid.CO2_MOLAR_DENSITY@B]
source_units = mol/m^3

[vid.H2O_MOLAR_DENSITY@B]
source_units = mol/m^3

[metadata.defaults]
profile_id = v1
"""


def _slot_csv(path, seed: int, h2o_mean: float, n_rows: int = 600) -> None:
    rng = np.random.default_rng(seed)
    w = 0.2 * rng.standard_normal(n_rows)
    cols = [
        2.0 + 0.4 * rng.standard_normal(n_rows),
        0.1 * rng.standard_normal(n_rows),
        w,
        272.0 + 0.3 * rng.standard_normal(n_rows) + 0.5 * w,
        0.0175 + 2e-4 * rng.standard_normal(n_rows) - 1e-4 * w,
        h2o_mean + 2e-3 * rng.standard_normal(n_rows) + 1e-3 * w,
    ]
    path.write_text("\n".join(
        ",".join(f"{c[i]:.7g}" for c in cols) for i in range(n_rows)
    ) + "\n", encoding="utf-8")


def test_the_engine_writes_fc_and_its_terms_for_a_dry_air_open_path_slot(
        tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i, (stamp, h2o) in enumerate((("20250101_0000", 0.2),
                                      ("20250101_0030", -0.05))):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, h2o_mean=h2o)
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = SRC\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\noutput_profile = FLUXNET\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["python", "--project-settings", str(ini)])
    fluxit_run.main()

    df = pd.read_csv(out / "fluxit__SRC__output.csv", na_values=[-9999])
    assert (df["status"] == "ok").all()
    moist, dry = df.iloc[0], df.iloc[1]
    assert dry["AIR_DENSITY_ASSUMPTION"] == "dry_air"
    assert moist["FC_WPL_TERMS"] == "dilution+thermal"
    assert dry["FC_WPL_TERMS"] == "thermal"
    assert np.isfinite(moist["FC"]) and np.isfinite(dry["FC"])
    assert not np.isfinite(dry["LE"])
