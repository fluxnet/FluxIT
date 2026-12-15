"""The spectral assessment's gas covariance bounds in the column's own unit
(fluxit-198).

``min_cov_w_gas`` / ``max_cov_w_gas`` are kinematic, mol mol-1 m s-1. An open
path's molar-density covariance is a flux in mol m-2 s-1, so for it the bounds
are multiplied by the median dry-air density of the half-hours assessed --
the conversion the default time-lag minimum takes (fluxit-194,
``timelag_assessment.in_column_unit``). A closed path's mixing ratio is
compared as before.
"""
import numpy as np
import pandas as pd
import pytest

from fluxit.steps.flux.spectral_assessment import (
    SpectralAssessmentConfig,
    accumulate_ensembles,
    accumulate_ensembles_rolling,
    gas_cov_bounds,
)
from fluxit.steps.flux.timelag_assessment import (
    NOMINAL_DRY_AIR_DENSITY,
    TimelagConfig,
    in_column_unit,
    min_flux_for,
)

RHO = 40.0                                   # mol m-3, csi-week's is 40.69
OPEN = "CO2_MOLAR_DENSITY@A"                 # an LI-7500's CO2, mol m-3
CLOSED = "CO2_MIXING_RATIO@B"                # a closed path's CO2, mol mol-1
KINEMATIC_MIN = SpectralAssessmentConfig(tf_source="psa").min_cov_w_gas_overrides["co2"]   # 4.8e-8


def _cmap(gas_col):
    return {"S_Ts": "S_T_SONIC@A", "S_co2": f"S_{gas_col}",
            "cov_w_Ts": "cov_w_T_SONIC@A", "cov_w_co2": f"cov_w_{gas_col}"}


def _dataset(gas_col, covs, density=RHO):
    """One half-hour per covariance in ``covs``, every other test passed:
    H, u*, the spectra and their variances as ``test_spectra_selection``'s."""
    f = np.logspace(-2, np.log10(5), 60)
    ref = 10.0 * f / (1 + 10 * f) ** 1.7
    gas = 0.98 * ref / (1 + (f / 0.5) ** 2)
    srows, prows = [], []
    for t, cov in zip(pd.date_range("2025-01-01", periods=len(covs), freq="30min"),
                      covs, strict=True):
        row = {"timestamp": t, "cov_w_T_SONIC@A": 0.05, f"cov_w_{gas_col}": cov,
               "friction_velocity": 0.3, "rh": 50.0,
               f"fft_var_{gas_col}": 1.0, "fft_var_T_SONIC@A": 1.0}
        if density is not None:
            row["dry_air_molar_density"] = density
        srows.append(row)
        prows.append({"timestamp": t, "freq_bins": f.tolist(), "S_T_SONIC@A": ref.tolist(),
                      f"S_{gas_col}": gas.tolist()})
    return pd.DataFrame(srows), pd.DataFrame(prows)


def _selection(gas_col, covs, density=RHO, **cfg):
    summary, spectra = _dataset(gas_col, covs, density)
    sel: dict = {}
    accumulate_ensembles(spectra, summary, "co2",
                         SpectralAssessmentConfig(**{"tf_source": "psa", "min_samples_per_class": 5,
                                                     **cfg}),
                         _cmap(gas_col), sorbing=False, selection_out=sel)
    return sel


def test_open_path_below_the_converted_minimum_is_left_out():
    # 1e-6 mol m-2 s-1 (about 1 umol m-2 s-1) clears the kinematic 4.8e-8 but
    # not 4.8e-8 x 40 = 1.9e-6; 1e-5 clears both.
    sel = _selection(OPEN, [1e-6] * 20 + [1e-5] * 20)
    assert sel["reasons"].get("low_flux", 0) == 20
    assert sel["n_accepted"] == 20


def test_closed_path_unchanged():
    # The same numbers on a mixing ratio are kinematic: 1e-7 clears 4.8e-8,
    # 1e-8 does not, whatever density the summary holds.
    sel = _selection(CLOSED, [1e-8] * 20 + [1e-7] * 20)
    assert sel["reasons"].get("low_flux", 0) == 20
    assert sel["n_accepted"] == 20


def test_open_path_maximum_converted_too():
    # max 1e-6 kinematic is 4e-5 mol m-2 s-1 at 40 mol m-3: 1e-5 stays in.
    sel = _selection(OPEN, [1e-5] * 20 + [1e-4] * 20, max_cov_w_gas=1e-6)
    assert sel["reasons"].get("high_flux", 0) == 20
    assert sel["n_accepted"] == 20


def test_rolling_screens_in_the_column_unit():
    summary, spectra = _dataset(OPEN, [1e-6] * 20 + [1e-5] * 20)
    cfg = SpectralAssessmentConfig(tf_source="psa", min_samples_per_class=5, classification_mode="rolling")
    (ens,) = accumulate_ensembles_rolling(spectra, summary, "co2", cfg, _cmap(OPEN)).values()
    assert int(np.max(ens["count"])) == 20


@pytest.mark.parametrize(("col", "density", "factor"), [
    (OPEN, RHO, RHO), (OPEN, None, NOMINAL_DRY_AIR_DENSITY), (CLOSED, RHO, 1.0)])
def test_bounds_in_the_column_unit(col, density, factor):
    cfg = SpectralAssessmentConfig(tf_source="psa", max_cov_w_gas=1e-5)
    lo, hi = gas_cov_bounds("co2", cfg, f"cov_w_{col}", density)
    assert lo == pytest.approx(KINEMATIC_MIN * factor, rel=1e-12)
    assert hi == pytest.approx(1e-5 * factor, rel=1e-12)
    assert gas_cov_bounds("co2", SpectralAssessmentConfig(tf_source="psa"), f"cov_w_{col}", density)[1] is None


def test_one_conversion_for_the_time_lag_and_the_spectral_minimum():
    # The default time-lag minimum and the spectral screen take one function.
    for col in (OPEN, CLOSED):
        assert min_flux_for(col, TimelagConfig(), RHO) == gas_cov_bounds(
            "co2", SpectralAssessmentConfig(tf_source="psa"), f"cov_w_{col}", RHO)[0]
        assert in_column_unit(KINEMATIC_MIN, col, RHO) == min_flux_for(col, TimelagConfig(), RHO)
