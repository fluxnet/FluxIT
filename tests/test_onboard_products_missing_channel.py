import numpy as np
import pandas as pd

from fluxit.onboard_products import compute_slot_spectra


def test_missing_channel_keeps_other_spectral_products_numerically_identical():
    x = np.arange(512.)
    good = pd.DataFrame({"W@A": np.sin(x / 15), "T_SONIC@A": np.cos(x / 12)})
    options = dict(timestamp="2023-05-01", file_id="test", w_col="W@A", ts_col="T_SONIC@A")
    baseline = compute_slot_spectra(good, list(good), 10, **options)
    mixed = good.assign(CH4_MOLAR_DENSITY=np.full(len(good), np.nan))
    result = compute_slot_spectra(mixed, list(mixed), 10, **options)
    for key, value in baseline.items():
        if isinstance(value, (list, np.ndarray, float)):
            np.testing.assert_allclose(result[key], value, equal_nan=True)
        else:
            assert result[key] == value
    assert np.isnan(result["ACF_CH4_MOLAR_DENSITY"]).all()
    assert len(result["ACF_CH4_MOLAR_DENSITY"]) == len(result["acf_lags"])
    assert np.isnan(result["CCF_CH4_MOLAR_DENSITY_W@A"]).all()
