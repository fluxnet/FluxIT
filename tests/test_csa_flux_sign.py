"""The cospectral (csa) ensembles' flux-sign vote counts only the half-hours
an ensemble can take (fluxit-168).

A csa ensemble keeps the half-hours whose reference w'T' is positive and
whose gas covariance has the gas's dominant sign. That sign used to be voted
over the whole record, nights included; on station long the nocturnal
respiration (1712 + against 1208 -) won the vote, so the CO2 class was built
from the 33 daytime emission half-hours, the minority of the daytime ones
(332 + against 1036 -), whose w'T' cospectra hold 3-8 times less of their
covariance between 0.07 and 1 Hz than w'CO2' does: Fn 2.6-3.1. The record
below is that situation in miniature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit.steps.flux.spectral_assessment import (
    CSA_REF_SIGN,
    SpectralAssessmentConfig,
    _dominant_flux_sign,
    accumulate_ensembles,
    accumulate_ensembles_rolling,
)

TS, CO2 = "cov_w_T_SONIC@A", "cov_w_CO2_MIXING_RATIO@B"
N_DAYS = 4
N_NIGHT, N_EMIT, N_UPTAKE = 24, 4, 20   # per day: 24 night, then 4 + 20 daytime slots
F = np.logspace(-2, np.log10(5), 100)
REF = 10.0 * F / (1 + 10 * F) ** 1.7
H2 = 1.0 / (1.0 + (F / 0.5) ** 2)


def _regime(k: int) -> tuple[float, float]:
    """(cov w'T', cov w'CO2') of slot ``k`` of a day: stable nights with
    respiration, a few daytime emission slots, a daytime uptake majority."""
    if k < 12 or k >= 36:
        return -0.03, 3e-6
    if k < 12 + N_EMIT:
        return 0.03, 2e-6
    return 0.08, -6e-6


def _record():
    ts = pd.date_range("2025-01-01", periods=48 * N_DAYS, freq="30min")
    summary, spectra = [], []
    for i, t in enumerate(ts):
        c_ts, c_co2 = _regime(i % 48)
        summary.append({"timestamp": t, TS: c_ts, CO2: c_co2, "friction_velocity": 0.3,
                        "rh": 50.0, "qc_hf5_W@A": 0.1, "qc_hf5_T_SONIC@A": 0.1,
                        "qc_hf5_CO2_MIXING_RATIO@B": 0.1})
        spectra.append({"timestamp": t, "freq_bins": F.tolist(),
                        "S_T_SONIC@A": REF.tolist(), "S_CO2_MIXING_RATIO@B": REF.tolist(),
                        "Co_T_SONIC@A_W@A": (c_ts * REF).tolist(),
                        "Co_CO2_MIXING_RATIO@B_W@A": (c_co2 * REF * H2).tolist(),
                        "fft_cov_T_SONIC@A_W@A": c_ts,
                        "fft_cov_CO2_MIXING_RATIO@B_W@A": c_co2,
                        "fft_var_T_SONIC@A": 1.0, "fft_var_CO2_MIXING_RATIO@B": 1.0})
    return pd.DataFrame(summary), pd.DataFrame(spectra)


COLUMN_MAP = {
    "S_Ts": "S_T_SONIC@A", "S_co2": "S_CO2_MIXING_RATIO@B",
    "Co_w_Ts": "Co_T_SONIC@A_W@A", "Co_w_co2": "Co_CO2_MIXING_RATIO@B_W@A",
    "cov_w_Ts": TS, "cov_w_co2": CO2,
    "qc_hf5_W": "qc_hf5_W@A", "qc_hf5_Ts": "qc_hf5_T_SONIC@A",
    "qc_hf5_co2": "qc_hf5_CO2_MIXING_RATIO@B",
}
CO2_MIN = SpectralAssessmentConfig().min_cov_w_gas_overrides["co2"]   # CO2's low_flux gate


def test_record_is_outvoted_by_its_nights():
    """The premise: over the whole record the positive gas covariance wins."""
    summary, _ = _record()
    assert (summary[CO2] > 0).sum() > (summary[CO2] < 0).sum()


def test_vote_is_taken_among_daytime_candidates():
    summary, _ = _record()
    cfg = SpectralAssessmentConfig()
    assert _dominant_flux_sign(summary, CO2, CO2_MIN, TS, cfg.min_cov_w_Ts) == -1


def test_rows_no_ensemble_can_take_do_not_vote():
    """Negative w'T', w'T' under the low_H gate and a gas covariance under the
    low_flux gate are all left out of the vote; two candidates decide it."""
    rows = ([(0.01, -1e-5)] * 5         # w'T' > 0 but under min_cov_w_Ts
            + [(-0.05, -1e-5)] * 5      # stable: w'T' < 0
            + [(0.05, -1e-8)] * 5       # gas under min_cov_w_gas
            + [(0.05, 1e-5)] * 2)       # the only candidates
    summary = pd.DataFrame(rows, columns=[TS, CO2])
    cfg = SpectralAssessmentConfig()
    assert (summary[CO2] < -CO2_MIN).sum() > (summary[CO2] > 0).sum()
    assert _dominant_flux_sign(summary, CO2, CO2_MIN, TS, cfg.min_cov_w_Ts) == +1


@pytest.mark.parametrize("drop", [TS, CO2])
def test_missing_column_is_neutral(drop):
    summary, _ = _record()
    cfg = SpectralAssessmentConfig()
    assert _dominant_flux_sign(summary.drop(columns=drop), CO2, CO2_MIN,
                               TS, cfg.min_cov_w_Ts) == +1


def test_no_candidate_is_neutral():
    summary = pd.DataFrame({TS: [-0.05, -0.04], CO2: [-1e-5, -2e-5]})
    cfg = SpectralAssessmentConfig()
    assert _dominant_flux_sign(summary, CO2, CO2_MIN, TS, cfg.min_cov_w_Ts) == +1


def test_static_ensemble_takes_the_daytime_majority():
    summary, spectra = _record()
    cfg = SpectralAssessmentConfig(tf_source="csa", min_samples_per_class=20)
    sel: dict = {}
    ens = accumulate_ensembles(spectra, summary, "co2", cfg, COLUMN_MAP, selection_out=sel)
    assert CSA_REF_SIGN == +1
    assert sel["n_accepted"] == N_UPTAKE * N_DAYS
    assert sel["reasons"] == {"csa_sign": (N_NIGHT + N_EMIT) * N_DAYS}
    (cls,) = ens
    # Each half-hour over its own (negative) covariance: the ratio is the TF.
    ratio = ens[cls]["gas_spec"] / ens[cls]["ref_spec"]
    np.testing.assert_allclose(ratio, H2, rtol=1e-12)


def test_rolling_ensembles_take_the_daytime_majority():
    summary, spectra = _record()
    cfg = SpectralAssessmentConfig(tf_source="csa", classification_mode="rolling",
                                   window_days=2, step_days=1, min_samples_per_class=20)
    periods = accumulate_ensembles_rolling(spectra, summary, "co2", cfg, COLUMN_MAP)
    # Under the whole-record vote only the emission slots qualified, at most
    # 4 a day: no window reached 20.
    assert periods
    for ens in periods.values():
        assert np.max(ens["count"]) % N_UPTAKE == 0
        np.testing.assert_allclose(ens["gas_spec"] / ens["ref_spec"], H2, rtol=1e-12)
