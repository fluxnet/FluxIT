"""The output columns follow the metadata and the configuration (fluxit-089).

Grey's rule (10 Nov): a column is written when the metadata declares its
input and the configuration switches on the step that makes it, and it stays
when every half hour is missing -- the run summary names it. A column is
absent only when there is nothing to compute it from (FCH4 without a CH4
variable) or its step is off (the SCF columns under spectral correction
"none", yaw and pitch under rotation "none", the planar-fit columns without
the planar fit). Where no spectral correction ran, the fluxes before it
(``_STAGE2``, and momentum's ``_UNCORR``) equal the flux.

The schema checks call ``_output_schema_for_view`` on a metadata view; the
two run checks go through the CLI on the store column-type tests' site (a
CSAT3B and an open-path LI-7500DS logging CO2 and H2O molar density, TA and
PA). The planar-fit run has its own site: ``test_planar_fit_e2e.py``.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from test_store_column_types import _cli, _project, _site

from fluxit import run as fluxit_run

_GAS_COLUMNS = "U@A, V@A, W@A, T_SONIC@A, CO2_MOLAR_DENSITY@B, H2O_MOLAR_DENSITY@B"


def _view(columns: str = _GAS_COLUMNS) -> dict:
    n = len([c for c in columns.split(",") if c.strip()])
    return {
        "flat": {},
        "instruments": {
            "instrument.A": {"id": "sonic", "type": "anemometer", "model": "csat3b"},
            "instrument.B": {"id": "irga", "type": "gas_analyzer", "model": "li7500ds",
                             "path_type": "open"},
        },
        "profiles": {"profile.p": {"columns": columns, "expected_cols": str(n)}},
    }


def _schema(cfg: dict, columns: str = _GAS_COLUMNS) -> set[str]:
    return set(fluxit_run._output_schema_for_view(cfg, _view(columns)))


# ---------------------------------------------------------------------------
# Nothing to compute it from
# ---------------------------------------------------------------------------

def test_without_a_ch4_variable_there_is_no_fch4():
    keys = _schema({})
    assert not {k for k in keys if k.startswith(("FCH4", "CH4_"))}
    assert {"FC", "FH2O", "LE"} <= keys
    with_ch4 = _schema({}, _GAS_COLUMNS + ", CH4_MOLAR_DENSITY@B")
    assert {"FCH4", "FCH4_UNCORR", "FCH4_STAGE2"} <= with_ch4


# ---------------------------------------------------------------------------
# A step that is off
# ---------------------------------------------------------------------------

def test_with_rotation_none_there_is_no_yaw_or_pitch():
    off = _schema({"raw.correct_anemometer_tilt": "none"})
    assert not {"ROT_YAW", "ROT_PITCH", "ROT_ROLL",
                "ROTATION_DOUBLE_THETA", "ROTATION_DOUBLE_PHI"} & off
    assert not {k for k in off if k.startswith("ROTATION_PLANAR_FIT_")}
    # The default (double rotation) has both angles and no roll.
    double = _schema({})
    assert {"ROT_YAW", "ROT_PITCH"} <= double and "ROT_ROLL" not in double


def test_the_planar_fit_has_its_columns_and_not_the_double_rotations():
    keys = _schema({"raw.correct_anemometer_tilt": "planar_fit"})
    assert {"ROT_YAW", "ROT_PITCH", "ROT_ROLL"} <= keys
    for k in ("W_OFFSET", "W_RESIDUAL", "RMSE", "SECTOR", "FALLBACK"):
        assert f"ROTATION_PLANAR_FIT_{k}" in keys
    assert not {"ROTATION_DOUBLE_THETA", "ROTATION_DOUBLE_PHI"} & keys


def test_a_planar_fit_that_can_fall_back_names_the_double_rotations_angles():
    """fluxit-218: a slot with no plane falls back to the double rotation and
    writes its angles, so the schema names them under every profile. Under
    FLUXNET both rotations' angles are ROT_YAW / ROT_PITCH, so nothing is
    added and the order stays; under SI and Human they follow the planar
    fit's columns. A fallback of "none" leaves the slot unrotated: no angles."""
    pf = {"raw.correct_anemometer_tilt": "planar_fit"}
    for profile in ("SI", "Human"):
        for fallback in (None, "neighbour", "double"):
            cfg = {**pf, "units.output_profile": profile}
            if fallback:
                cfg["raw.correct_anemometer_tilt.planar_fit.fallback"] = fallback
            keys = list(fluxit_run._output_schema_for_view(cfg, _view()))
            assert keys.index("ROTATION_DOUBLE_THETA") > keys.index("ROTATION_PLANAR_FIT_HARMONICS")
            assert "ROTATION_DOUBLE_PHI" in keys
        none = _schema({**pf, "units.output_profile": profile,
                        "raw.correct_anemometer_tilt.planar_fit.fallback": "none"})
        assert not {"ROTATION_DOUBLE_THETA", "ROTATION_DOUBLE_PHI"} & none
    fluxnet = list(fluxit_run._output_schema_for_view(pf, _view()))
    assert fluxnet.count("ROT_YAW") == 1 and fluxnet.count("ROT_PITCH") == 1
    assert fluxnet.index("ROT_YAW") < fluxnet.index("ROT_PITCH") < fluxnet.index("ROT_ROLL")


def test_with_spectral_correction_none_there_are_no_scf_columns():
    off = _schema({"flux_computation.correct_spectral_attenuations": "none"})
    assert not {k for k in off if "_SCF" in k}
    # the uncorrected and staged fluxes stay: they equal the flux
    assert {"FC_UNCORR", "H_UNCORR", "TAU_UNCORR", "FC_STAGE2"} <= off
    on = _schema({"flux_computation.correct_spectral_attenuations": "moncrieff97"})
    assert {"FC_SCF", "H_SCF", "TAU_SCF"} <= on
    # Every method has the path columns since fluxit-147: a half-hour with no
    # factor is published uncorrected and its path says so.
    assert {"FC_SCF_PATH", "FC_SCF_PATH_REASON", "H_SCF_PATH", "TAU_SCF_PATH"} <= on


# ---------------------------------------------------------------------------
# Through a run
# ---------------------------------------------------------------------------

def _run(tmp_path, monkeypatch, caplog, dead_ta: bool = False,
         spectral: str | None = None) -> pd.DataFrame:
    raw, md = _site(tmp_path, "separate")
    if dead_ta:
        # The air temperature sensor (column 7 of the profile) is dead all run.
        for path in raw.glob("*.csv"):
            rows = path.read_text(encoding="utf-8").splitlines()
            cells = [r.split(",") for r in rows]
            for c in cells:
                c[6] = "NAN"
            path.write_text("\n".join(",".join(c) for c in cells) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    ini = tmp_path / "project.ini"
    _project(ini, md, raw, out, None, "none")
    if spectral is not None:
        ini.write_text(ini.read_text(encoding="utf-8")
                       + f"\n[flux_computation]\ncorrect_spectral_attenuations = {spectral}\n",
                       encoding="utf-8")
    with caplog.at_level(logging.INFO, logger="fluxit"):
        _cli(monkeypatch, "--project-settings", str(ini))
    df = pd.read_csv(out / "fluxit__TYPES__output.csv")
    assert (df["status"] == "ok").all()
    return df


def _listed_empty(caplog) -> list[str]:
    lead = "Columns with no value in any half hour ("
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith(lead)]
    return line.split("): ", 1)[1].split(", ")


def _missing(series: pd.Series) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce")
    return series.isna() | num.isin([-9999.0, -6999.0])


def test_a_sensor_dead_all_run_keeps_its_columns_and_is_listed(tmp_path, monkeypatch, caplog):
    df = _run(tmp_path, monkeypatch, caplog, dead_ta=True)
    assert "TA" in df.columns
    assert _missing(df["TA"]).all()
    assert "TA" in _listed_empty(caplog)
    # The fluxes still come: thermodynamics takes another temperature.
    assert not _missing(df["H"]).any() and not _missing(df["FC"]).any()


def test_with_spectral_correction_none_the_uncorrected_flux_is_the_flux(
        tmp_path, monkeypatch, caplog):
    """No factor was applied, so the pre-spectral flux (STAGE2, EddyPro's
    Flux2) is the flux, and so is ``_UNCORR`` (Flux0: before the humidity and
    density corrections too) where neither applies, momentum. H, LE and the
    gas fluxes' ``_UNCORR`` are Flux0 and differ from the flux by those
    corrections (D4381); they are filled, and STAGE1 (no Burba) is them.
    The project names ``none``: a project that names nothing runs the
    default pipeline, which corrects H and TAU even without a store
    (fluxit-209)."""
    df = _run(tmp_path, monkeypatch, caplog, spectral="none")
    assert not {c for c in df.columns if "_SCF" in c}

    def num(col):
        values = pd.to_numeric(df[col])
        assert values.notna().all() and not _missing(df[col]).any(), col
        return values.to_numpy()

    for flux in ("TAU", "H", "LE", "FC", "FH2O"):
        assert np.array_equal(num(f"{flux}_STAGE2"), num(flux)), flux
        assert np.array_equal(num(f"{flux}_STAGE1"), num(f"{flux}_UNCORR")), flux
    for flux in ("TAU", "USTAR"):
        assert np.allclose(num(f"{flux}_UNCORR"), num(flux), rtol=1e-12, atol=0), flux
    assert np.allclose(num("TAU_CORRDIFF"), 0.0, atol=1e-12)
