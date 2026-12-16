"""The spectral assessment takes the gases of every gas analyser (fluxit-204).

``run._build_column_map`` read the VIDs of the first gas analyser alone, so a
second analyser's gas (csi-week: the LI-7700's CH4 beside an LI-7500A) never
entered the assessment, had no cut-off frequency, and its flux was published
uncorrected with reason ``no_fc``. Each gas is now taken from its own analyser,
in the form its flux is computed from on that analyser's path, and the
sorbing fc(RH) fit reads the path of the gas's own analyser. A species two
analysers measure is taken from the first of them, as before. A station with
one analyser gets the map it had, with the path per gas instead of one.
"""
from __future__ import annotations

from test_rolling_sorbing_fc_rh import _dataset

from fluxit.run import _build_column_map
from fluxit.steps.flux import spectral_assessment as sa
from fluxit.steps.flux.spectral_assessment import GasEntry, SpectralAssessmentConfig

_SONIC = {"A": {"type": "anemometer", "model": "csat3"}}
_SONIC_VIDS = ["U@A", "V@A", "W@A", "T_SONIC@A"]
_SONIC_KEYS = {"S_Ts": "S_T_SONIC@A", "Co_w_Ts": "Co_T_SONIC@A_W@A",
               "cov_w_Ts": "cov_w_T_SONIC@A", "var_Ts": "var_T_SONIC@A",
               "qc_hf5_W": "qc_hf5_W@A", "qc_hf5_Ts": "qc_hf5_T_SONIC@A"}


def _meta(instruments: dict, vids: list[str]) -> dict:
    return {"instruments": {f"instrument.{k}": v for k, v in {**_SONIC, **instruments}.items()},
            "vids": {f"vid.{v}": {} for v in _SONIC_VIDS + vids},
            "flat": {}}


def _gas_keys(sp: str, col: str, path: str) -> dict[str, str]:
    return {f"S_{sp}": f"S_{col}", f"cov_w_{sp}": f"cov_w_{col}",
            f"var_{sp}": f"var_{col}", f"qc_hf5_{sp}": f"qc_hf5_{col}",
            f"Co_w_{sp}": f"Co_{min(col, 'W@A')}_{max(col, 'W@A')}",
            f"path_type_{sp}": path}


def _gases(column_map: dict) -> list[str]:
    return [k[2:] for k in column_map if k.startswith("S_") and k != "S_Ts"]


_LI7500A = {"type": "gas_analyzer", "model": "li7500a", "path_type": "open"}
_LI7700 = {"type": "gas_analyzer", "model": "li7700", "path_type": "open"}
_LI7200 = {"type": "gas_analyzer", "model": "li7200", "path_type": "closed"}


def test_a_second_analyser_s_gas_enters_the_column_map():
    """csi-week's layout: the LI-7500A first, the LI-7700 second."""
    cm = _build_column_map({}, _meta(
        {"B": _LI7500A, "C": _LI7700},
        ["CO2_MOLAR_DENSITY@B", "H2O_MOLAR_DENSITY@B", "PA@B", "SA_DIAG@A",
         "CH4_MOLAR_DENSITY@C", "GA_DIAG@C", "GA_DIAG@B"]))
    assert cm == {**_SONIC_KEYS,
                  **_gas_keys("co2", "CO2_MOLAR_DENSITY@B", "open"),
                  **_gas_keys("h2o", "H2O_MOLAR_DENSITY@B", "open"),
                  **_gas_keys("ch4", "CH4_MOLAR_DENSITY@C", "open")}
    assert _gases(cm) == ["co2", "h2o", "ch4"]


def test_each_gas_takes_its_own_analyser_s_form_and_path():
    """A closed path first, an open path second: CO2 is the closed path's
    mixing ratio, CH4 the open path's density (its mixing ratio is not
    flux-grade there), and each gas carries its own analyser's path."""
    cm = _build_column_map({}, _meta(
        {"B": _LI7200, "C": _LI7700},
        ["CO2_MIXING_RATIO@B", "CO2_MOLAR_DENSITY@B", "H2O_MIXING_RATIO@B",
         "CH4_MIXING_RATIO@C", "CH4_MOLAR_DENSITY@C"]))
    assert cm["S_co2"] == "S_CO2_MIXING_RATIO@B"
    assert cm["S_ch4"] == "S_CH4_MOLAR_DENSITY@C"
    assert cm["Co_w_ch4"] == "Co_CH4_MOLAR_DENSITY@C_W@A"
    assert (cm["path_type_co2"], cm["path_type_h2o"], cm["path_type_ch4"]) == (
        "closed", "closed", "open")


def test_a_closed_second_analyser_s_mole_fraction_is_converted_by_its_own_h2o():
    """The first raw step turns a closed path's mole fractions into mixing
    ratios when that analyser has H2O; the map follows each analyser's own."""
    with_h2o = _build_column_map({}, _meta(
        {"B": _LI7500A, "C": _LI7200},
        ["CO2_MOLAR_DENSITY@B", "H2O_MOLAR_DENSITY@B",
         "CH4_MOLE_FRACTION@C", "H2O_MOLE_FRACTION@C"]))
    assert with_h2o["S_ch4"] == "S_CH4_MIXING_RATIO@C"
    assert with_h2o["S_h2o"] == "S_H2O_MOLAR_DENSITY@B"      # the first analyser's
    assert with_h2o["path_type_ch4"] == "closed"
    assert with_h2o["path_type_h2o"] == "open"
    without_h2o = _build_column_map({}, _meta(
        {"B": _LI7500A, "C": _LI7200},
        ["CO2_MOLAR_DENSITY@B", "H2O_MOLAR_DENSITY@B", "CH4_MOLE_FRACTION@C"]))
    assert without_h2o["S_ch4"] == "S_CH4_MOLE_FRACTION@C"


def test_a_species_two_analysers_measure_comes_from_the_first():
    """Whatever order the VIDs come in."""
    cm = _build_column_map({}, _meta(
        {"B": _LI7500A, "C": _LI7200},
        ["CO2_MIXING_RATIO@C", "H2O_MIXING_RATIO@C", "CH4_MIXING_RATIO@C",
         "CO2_MOLAR_DENSITY@B", "H2O_MOLAR_DENSITY@B"]))
    assert cm["S_co2"] == "S_CO2_MOLAR_DENSITY@B"
    assert cm["S_h2o"] == "S_H2O_MOLAR_DENSITY@B"
    assert cm["S_ch4"] == "S_CH4_MIXING_RATIO@C"
    assert (cm["path_type_co2"], cm["path_type_ch4"]) == ("open", "closed")


def test_one_analyser_s_map_is_unchanged():
    """The map a one-analyser station had, written out; only its path is
    now per gas. An open path's density, a closed path's mixing ratio."""
    open_cm = _build_column_map({}, _meta(
        {"B": {"type": "gas_analyzer", "model": "li7500ds"}},
        ["CO2_MIXING_RATIO@B", "CO2_MOLAR_DENSITY@B", "H2O_MIXING_RATIO@B",
         "H2O_MOLAR_DENSITY@B"]))
    assert open_cm == {**_SONIC_KEYS,
                       **_gas_keys("co2", "CO2_MOLAR_DENSITY@B", "open"),
                       **_gas_keys("h2o", "H2O_MOLAR_DENSITY@B", "open")}
    closed_cm = _build_column_map({}, _meta(
        {"B": _LI7200}, ["CO2_MOLE_FRACTION@B", "H2O_MOLE_FRACTION@B", "CH4_MOLE_FRACTION@B"]))
    assert closed_cm == {**_SONIC_KEYS,
                         **_gas_keys("co2", "CO2_MIXING_RATIO@B", "closed"),
                         **_gas_keys("h2o", "H2O_MIXING_RATIO@B", "closed"),
                         **_gas_keys("ch4", "CH4_MIXING_RATIO@B", "closed")}


def test_no_gas_analyser_leaves_the_map_without_gases():
    cm = _build_column_map({}, _meta({}, []))
    assert cm == {}


def _spy_fc_rh(monkeypatch) -> list[bool]:
    seen: list[bool] = []
    real = sa.fit_h2o_fc_vs_rh

    def spy(tf_params, is_open_path=False, **kw):
        seen.append(is_open_path)
        return real(tf_params, is_open_path=is_open_path, **kw)

    monkeypatch.setattr(sa, "fit_h2o_fc_vs_rh", spy)
    return seen


def test_each_sorbing_gas_s_fc_rh_fit_reads_its_own_analyser_s_path(monkeypatch):
    """H2O on an open path (B), NH3 on a closed one (C): each fc(RH) fit is
    told its own gas's path, not the first analyser's for both."""
    summary, spectra, cmap = _dataset()
    cmap = {**cmap, "path_type_h2o": "open", "path_type_nh3": "closed"}
    seen = _spy_fc_rh(monkeypatch)
    result = sa._assess_static(spectra, summary, SpectralAssessmentConfig(tf_source="psa", min_samples_per_class=5),
                               cmap, [GasEntry("h2o", True), GasEntry("nh3", True)])
    assert seen == [True, False]
    assert set(result.sorbing_fc_models) == {"h2o", "nh3"}


def test_the_rolling_fc_rh_fits_read_each_gas_s_own_path(monkeypatch):
    summary, spectra, cmap = _dataset()
    cmap = {**cmap, "path_type_h2o": "closed", "path_type_nh3": "open"}
    seen = _spy_fc_rh(monkeypatch)
    config = SpectralAssessmentConfig(tf_source="psa", classification_mode="rolling", window_days=2,
                                      step_days=1, min_samples_per_class=5)
    sa._assess_rolling(spectra, summary, config, cmap,
                       [GasEntry("h2o", True), GasEntry("nh3", True)])
    # Gases are fitted one after the other, every period of each.
    assert False in seen and True in seen
    assert seen == sorted(seen)
