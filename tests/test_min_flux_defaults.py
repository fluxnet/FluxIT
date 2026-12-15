"""The default minimum flux of each gas (fluxit-203).

One table, ``SpectralAssessmentConfig``'s ``min_cov_w_gas`` and its per-gas
entries, read through ``default_min_cov_w_gas``, is the minimum both the
spectral screen (``gas_cov_bounds``) and the default time-lag windows' votes
(``timelag_assessment.min_flux_for``) take. Kinematic, mol mol-1 m s-1; at
41.6 mol m-3 of air: CO2 2 umol m-2 s-1, H2O |LE| 20 W m-2, CH4 10 nmol
m-2 s-1, N2O 1 nmol m-2 s-1, and N2O's for any other gas. Until fluxit-203
every gas but H2O took CO2's, which no methane flux reaches.
"""
import numpy as np
import pandas as pd
import pytest

from fluxit.run import _build_sa_config
from fluxit.steps.flux import timelag_io as TIO
from fluxit.steps.flux.spectral_assessment import (
    SpectralAssessmentConfig,
    accumulate_ensembles,
    default_min_cov_w_gas,
    gas_cov_bounds,
)
from fluxit.steps.flux.timelag_assessment import (
    NOMINAL_DRY_AIR_DENSITY,
    TimelagConfig,
    min_flux_for,
)

F12 = "flux_computation.correct_spectral_attenuations.in_situ."
RHO = 40.0                                   # mol m-3, csi-week's is 40.69
CH4_OPEN = "CH4_MOLAR_DENSITY@A"             # an LI-7700's CH4, mol m-3
CH4_CLOSED = "CH4_MIXING_RATIO@B"
N2O_CLOSED = "N2O_MIXING_RATIO@B"
NH3_CLOSED = "NH3_MIXING_RATIO@B"            # a fourth gas, in species.ini


@pytest.mark.parametrize(("gas", "kinematic", "flux"), [
    ("co2", 4.8e-8, 2.0e-6),                 # mol m-2 s-1 at 41.6 mol m-3
    ("ch4", 2.4e-10, 10e-9),
    ("n2o", 2.4e-11, 1e-9),
])
def test_each_gas_has_its_own_default(gas, kinematic, flux):
    assert default_min_cov_w_gas(gas) == kinematic
    assert default_min_cov_w_gas(gas.upper()) == kinematic
    assert kinematic * NOMINAL_DRY_AIR_DENSITY == pytest.approx(flux, rel=0.01)


def test_h2o_unchanged():
    # 1.1e-5 mol/mol m/s x 41.6 mol m-3 x 44.1 kJ mol-1 ~ 20 W m-2.
    assert default_min_cov_w_gas("h2o") == 1.1e-5
    assert 1.1e-5 * NOMINAL_DRY_AIR_DENSITY * 44.1e3 == pytest.approx(20.2, abs=0.1)


@pytest.mark.parametrize("gas", ["nh3", "so2", "C5H8", "a gas no registry declares"])
def test_any_other_gas_takes_n2o_s(gas):
    assert default_min_cov_w_gas(gas) == default_min_cov_w_gas("n2o") == 2.4e-11
    assert SpectralAssessmentConfig(tf_source="psa").min_cov_w_gas == 2.4e-11


@pytest.mark.parametrize(("col", "gas", "factor"), [
    (CH4_OPEN, "ch4", RHO), (CH4_CLOSED, "ch4", 1.0),
    (N2O_CLOSED, "n2o", 1.0), (NH3_CLOSED, "nh3", 1.0),
    ("CO2_MIXING_RATIO@B", "co2", 1.0), ("H2O_MOLAR_DENSITY@A", "h2o", RHO)])
def test_both_screens_take_the_one_default(col, gas, factor):
    """The time-lag votes and the spectral screen, per gas, in the column's
    unit: a molar density's covariance is a flux, so times the density."""
    lo, _hi = gas_cov_bounds(gas, SpectralAssessmentConfig(tf_source="psa"), f"cov_w_{col}", RHO)
    assert min_flux_for(col, TimelagConfig(), RHO) == lo
    assert lo == pytest.approx(default_min_cov_w_gas(gas) * factor, rel=1e-12)


def test_an_open_path_methane_flux_of_10_nmol_votes():
    # 9.6e-9 mol m-2 s-1 at 40 mol m-3: 20 nmol m-2 s-1 votes, 5 does not.
    assert min_flux_for(CH4_OPEN, TimelagConfig(), RHO) == pytest.approx(9.6e-9)


def _selection(gas, col, covs, **cfg):
    """One half-hour per covariance in ``covs``, every other test passed (the
    spectra of ``test_spectral_min_cov_open_path``)."""
    f = np.logspace(-2, np.log10(5), 60)
    ref = 10.0 * f / (1 + 10 * f) ** 1.7
    spec = 0.98 * ref / (1 + (f / 0.5) ** 2)
    srows, prows = [], []
    for t, cov in zip(pd.date_range("2025-01-01", periods=len(covs), freq="30min"),
                      covs, strict=True):
        srows.append({"timestamp": t, "cov_w_T_SONIC@A": 0.05, f"cov_w_{col}": cov,
                      "friction_velocity": 0.3, "rh": 50.0, "dry_air_molar_density": RHO,
                      f"fft_var_{col}": 1.0, "fft_var_T_SONIC@A": 1.0})
        prows.append({"timestamp": t, "freq_bins": f.tolist(), "S_T_SONIC@A": ref.tolist(),
                      f"S_{col}": spec.tolist()})
    cmap = {"S_Ts": "S_T_SONIC@A", f"S_{gas}": f"S_{col}",
            "cov_w_Ts": "cov_w_T_SONIC@A", f"cov_w_{gas}": f"cov_w_{col}"}
    sel: dict = {}
    accumulate_ensembles(pd.DataFrame(prows), pd.DataFrame(srows), gas,
                         SpectralAssessmentConfig(**{"tf_source": "psa", "min_samples_per_class": 5,
                                                     **cfg}),
                         cmap, sorbing=False, selection_out=sel)
    return sel


def test_the_spectral_screen_keeps_methane_above_10_nmol():
    # Open path, 40 mol m-3: 5 nmol m-2 s-1 is low_flux, 20 nmol m-2 s-1 is in.
    # At CO2's minimum (1.9e-6 mol m-2 s-1 here) both were left out.
    sel = _selection("ch4", CH4_OPEN, [5e-9] * 20 + [2e-8] * 20)
    assert sel["reasons"].get("low_flux", 0) == 20
    assert sel["n_accepted"] == 20


def test_a_projects_own_minimum_for_a_gas_wins():
    sa = _build_sa_config({F12 + "min_cov_w_gas.ch4": "1e-9", F12 + "min_cov_w_gas.co2": "1e-7"})
    assert gas_cov_bounds("ch4", sa, f"cov_w_{CH4_CLOSED}", RHO)[0] == 1e-9
    assert gas_cov_bounds("co2", sa, "cov_w_CO2_MIXING_RATIO@B", RHO)[0] == 1e-7
    # The others keep their defaults.
    assert gas_cov_bounds("n2o", sa, f"cov_w_{N2O_CLOSED}", RHO)[0] == 2.4e-11
    assert gas_cov_bounds("h2o", sa, "cov_w_H2O_MIXING_RATIO@B", RHO)[0] == 1.1e-5
    # All of them only in this project: the defaults are not touched.
    assert default_min_cov_w_gas("ch4") == 2.4e-10


def test_a_projects_scalar_is_every_unlisted_gas_minimum():
    """``min_cov_w_gas`` is the minimum of a gas without one of its own:
    NH3's here, not CO2's, H2O's, CH4's or N2O's (decision 10101)."""
    sa = _build_sa_config({F12 + "min_cov_w_gas": "1e-9"})
    assert gas_cov_bounds("nh3", sa, f"cov_w_{NH3_CLOSED}", RHO)[0] == 1e-9
    assert gas_cov_bounds("ch4", sa, f"cov_w_{CH4_CLOSED}", RHO)[0] == 2.4e-10
    assert gas_cov_bounds("co2", sa, "cov_w_CO2_MIXING_RATIO@B", RHO)[0] == 4.8e-8


def test_a_projects_own_time_lag_minimum_wins():
    own = TIO.build_timelag_config({TIO.CONFIG_PREFIX + "min_flux_ch4": "5e-9"})
    assert own.min_flux == {"ch4": 5e-9}
    assert min_flux_for(CH4_OPEN, own, RHO) == 5e-9          # as it is, the column's unit
    assert min_flux_for(N2O_CLOSED, own, RHO) == 2.4e-11     # the others: their default
    assert min_flux_for(CH4_OPEN, TimelagConfig(min_flux={"ch4": 0.0}), RHO) is None
