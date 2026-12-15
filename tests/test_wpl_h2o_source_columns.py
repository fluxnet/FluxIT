"""The water-vapour source of the density and humidity corrections reaches
the output.

``steps/flux/fluxes.py`` records which water-vapour flux entered each
correction -- ``entry["wpl"]["h2o_source"]`` for a gas flux's WPL dilution
term (the analyser's own H2O, else the station's primary one) and
``energy["H"]["humidity"]["h2o_source"]`` for the humidity correction of H,
with ``:wpl`` or ``:raw`` -- and until 2026-10-08 the flatten dropped both.
Two text columns now carry them, following ``<SPECIES>_TLAG_METHOD`` and
``<FLUX>_SCF_PATH_REASON``: ``<FLUX>_WPL_H2O_SOURCE`` and
``H_HUMCORR_H2O_SOURCE``. These tests run the flux stage's own functions on
hand-built matter entries and read the flattened output; the last one runs
the engine on a closed-path site under the three output profiles.

Evidence: docs/evidence/2026-10-08-wpl-h2o-source-columns.md.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from fluxit import run as fluxit_run
from fluxit.aggregates import SonicResults
from fluxit.run import _flatten_sa_results
from fluxit.steps.flux.fluxes import _apply_humidity_correction, _matter_wpl
from fluxit.writer import is_text_column

# A plausible open-path state: 20 degC, dry-air molar density, water in the
# air, the sonic heat flux. Only the provenance is asserted, not the numbers.
TD = {"TA": 293.15, "RHO_CP": 1200.0, "RHO_DRY": 41.0, "SIGMA": 0.01,
      "RHO_W": 0.01, "RHO_AIR": 1.2, "LAMBDA": 2.45e6, "Q": 0.008}
ENERGY_RAW_H = 80.0


def _raw(flux, measure_type, path_type):
    return {"raw": flux, "raw_scf": flux, "scf": 1.0, "measure_type": measure_type,
            "path_type": path_type, "allow_openpath_mr": False, "mass_factor": 1.0}


def _open_path_matter(handles=("B",), co2_handles=None):
    """H2O and CO2 molar densities on each analyser in ``handles``; CO2 only
    (no water) on each in ``co2_handles``."""
    matter, st = {}, {}
    for h in handles:
        matter[f"H2O_MOLAR_DENSITY@{h}"] = {"raw": _raw(1.5e-3, "MD", "open")}
        matter[f"CO2_MOLAR_DENSITY@{h}"] = {"raw": _raw(-8e-6, "MD", "open")}
        st[f"H2O_MOLAR_DENSITY@{h}"] = 0.5
        st[f"CO2_MOLAR_DENSITY@{h}"] = 0.016
    for h in (co2_handles or ()):
        matter[f"CO2_MOLAR_DENSITY@{h}"] = {"raw": _raw(-7e-6, "MD", "open")}
        st[f"CO2_MOLAR_DENSITY@{h}"] = 0.016
    return matter, st


def _run_corrections(matter, st):
    """The flux stage's own sequence: the water WPL, the gases' WPL, the
    humidity correction of H (fluxes_driver's order)."""
    energy = {"H": {"raw": {"raw": ENERGY_RAW_H, "scf": 1.0}}}
    fx = {"matter": matter, "energy": energy}
    _matter_wpl(matter, TD, st, energy, "wpl_h2o")
    _matter_wpl(matter, TD, st, energy, "wpl")
    _apply_humidity_correction(energy, fx, TD)
    return fx


def _flatten(fx) -> dict:
    sa = SonicResults(anemometer_id="A")
    sa.fx = fx
    sa.td = {}
    out: dict = {}
    _flatten_sa_results("A", sa, {}, out)
    return out


def test_the_co2_flux_names_its_own_analysers_water():
    """Two analysers measuring H2O: B's CO2 flux names B's H2O, A's names A's
    (the analyser-local rule of fluxes._matter_wpl)."""
    matter, st = _open_path_matter(handles=("A", "B"))
    out = _flatten(_run_corrections(matter, st))
    assert out["FC_WPL_H2O_SOURCE@B"] == "H2O_MOLAR_DENSITY@B"
    assert out["FC_WPL_H2O_SOURCE@A"] == "H2O_MOLAR_DENSITY@A"
    # The water flux itself carries no such column: its WPL is self-referencing.
    assert not any(k.startswith("FH2O_WPL_H2O_SOURCE") for k in out)
    # And the numbers the columns describe are there.
    assert np.isfinite(out["FC@B"]) and np.isfinite(out["FC@A"])


def test_an_analyser_without_water_names_the_stations_primary_source():
    matter, st = _open_path_matter(handles=("B",), co2_handles=("C",))
    out = _flatten(_run_corrections(matter, st))
    assert out["FC_WPL_H2O_SOURCE@C"] == "H2O_MOLAR_DENSITY@B"
    assert out["FC_WPL_H2O_SOURCE@B"] == "H2O_MOLAR_DENSITY@B"


def test_h_on_an_open_path_slot_names_the_wpl_corrected_water():
    matter, st = _open_path_matter(handles=("B",))
    out = _flatten(_run_corrections(matter, st))
    assert out["H_HUMCORR_H2O_SOURCE"] == "H2O_MOLAR_DENSITY@B:wpl"
    assert out["H"] != ENERGY_RAW_H          # the correction ran


def test_a_closed_path_mixing_ratio_site_has_no_wpl_column_and_a_raw_h_source():
    """No WPL for a mixing ratio, so no ``_WPL_H2O_SOURCE``. The humidity
    correction of H runs there too, from the raw water flux, and says so:
    ``:raw`` -- the pass-through ``wpl`` entry of a skipped WPL does not make
    the flux a corrected one."""
    matter = {"H2O_MIXING_RATIO@B": {"raw": _raw(1.5e-3, "MR", "closed")},
              "CO2_MIXING_RATIO@B": {"raw": _raw(-8e-6, "MR", "closed")}}
    st = {"H2O_MIXING_RATIO@B": 0.012, "CO2_MIXING_RATIO@B": 400e-6}
    out = _flatten(_run_corrections(matter, st))
    assert not any("_WPL_H2O_SOURCE" in k for k in out), [k for k in out if "WPL" in k]
    assert out["H_HUMCORR_H2O_SOURCE"] == "H2O_MIXING_RATIO@B:raw"


def test_a_refused_wpl_writes_no_source():
    """The dilution term was not computed: nothing to attribute."""
    matter, st = _open_path_matter(handles=("B",))
    td = dict(TD)
    # refuses every WPL. Not sigma: since task 084 an open-path gas without
    # it keeps the thermal term, as in EddyPro.
    td["TA"] = None
    energy = {"H": {"raw": {"raw": ENERGY_RAW_H, "scf": 1.0}}}
    fx = {"matter": matter, "energy": energy}
    _matter_wpl(matter, td, st, energy, "wpl_h2o")
    _matter_wpl(matter, td, st, energy, "wpl")
    assert matter["CO2_MOLAR_DENSITY@B"]["wpl"].get("refused")
    out = _flatten(fx)
    assert not any("_WPL_H2O_SOURCE" in k for k in out)


def test_the_source_is_written_as_the_metadata_vid_not_the_engines_alias():
    """The flux stage keys its matter by the engine's alias (``H2O_MR@B``);
    the column carries the metadata's VID, with the handle and the
    qualifier kept."""
    matter = {"H2O_MR@B": {"raw": _raw(1.5e-3, "MD", "open")},
              "CO2_MD@B": {"raw": _raw(-8e-6, "MD", "open")}}
    st = {"H2O_MR@B": 0.5, "CO2_MD@B": 0.016}
    fx = _run_corrections(matter, st)
    sa = SonicResults(anemometer_id="A")
    sa.fx = fx
    sa.td = {}
    out: dict = {}
    # aliases.build_alias_map: alias -> physical, keyed with the handle
    _flatten_sa_results("A", sa, {"H2O_MR@B": "H2O_MOLAR_DENSITY@B",
                                  "CO2_MD@B": "CO2_MOLAR_DENSITY@B"}, out)
    assert out["FC_WPL_H2O_SOURCE@B"] == "H2O_MOLAR_DENSITY@B"
    assert out["H_HUMCORR_H2O_SOURCE"] == "H2O_MOLAR_DENSITY@B:wpl"


def test_the_writer_types_both_columns_as_text():
    assert is_text_column("FC_WPL_H2O_SOURCE")
    assert is_text_column("FCH4_WPL_H2O_SOURCE")
    assert is_text_column("H_HUMCORR_H2O_SOURCE")
    assert not is_text_column("FC_WPL")
    assert not is_text_column("H")


# ---------------------------------------------------------------------------
# Through the engine and the three profile writers (a closed-path site, so the
# H column; the WPL column's path through the writer is the open-path evidence)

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
model = LI-7200
path_type = closed

[profile.v1]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B, H2O_MIXING_RATIO@B
expected_cols = 6

[vid.U@A]
source_units = m/s

[vid.V@A]
source_units = m/s

[vid.W@A]
source_units = m/s

[vid.T_SONIC@A]
source_units = K

[vid.CO2_MIXING_RATIO@B]
source_units = mol/mol

[vid.H2O_MIXING_RATIO@B]
source_units = mol/mol

[metadata.defaults]
profile_id = v1
"""


def _slot_csv(path, seed=0, n_rows=600):
    rng = np.random.default_rng(seed)
    cols = [
        2.0 + 0.4 * rng.standard_normal(n_rows),
        0.1 * rng.standard_normal(n_rows),
        0.2 * rng.standard_normal(n_rows),
        290.0 + 0.3 * rng.standard_normal(n_rows),
        400e-6 + 5e-6 * rng.standard_normal(n_rows),
        10e-3 + 0.5e-3 * rng.standard_normal(n_rows),
    ]
    path.write_text("\n".join(
        ",".join(f"{c[i]:.6g}" for c in cols) for i in range(n_rows)
    ) + "\n", encoding="utf-8")


@pytest.mark.parametrize("profile", ["FLUXNET", "SI", "Human"])
def test_the_h_source_column_survives_every_output_profile(tmp_path, monkeypatch, profile):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i, stamp in enumerate(("20250101_0000", "20250101_0030")):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1)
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
        f"[units]\nenabled = true\noutput_profile = {profile}\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["python", "--project-settings", str(ini)])
    fluxit_run.main()

    df = pd.read_csv(out / "fluxit__SRC__output.csv")
    assert (df["status"] == "ok").all()
    assert "H_HUMCORR_H2O_SOURCE" in df.columns, list(df.columns)[:40]
    # the H2O column's output name, not the VID: one analyser, so no instrument id
    assert df["H_HUMCORR_H2O_SOURCE"].tolist() == ["H2O_MIXING_RATIO:raw"] * 2
    assert not any("_WPL_H2O_SOURCE" in c for c in df.columns)
    assert pd.api.types.is_numeric_dtype(df["H"])
