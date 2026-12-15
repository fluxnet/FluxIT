"""One key sets the Fratini et al. 2012 fit range for every gas without its own.

`fit_range.<gas>` set a gas's fit range and nothing set the default, so a
project that wanted 0.05 Hz for every gas wrote one line per gas and a gas it
did not name kept 0.005 Hz. `fit_range` is that default; `fit_range.<gas>`
still wins for its gas, and without the key the default stays (0.005, 2.0).
"""
from __future__ import annotations

from fluxit.run import _build_sa_config
from fluxit.steps.flux.spectral_assessment import _gas_fit_range

F12 = "flux_computation.correct_spectral_attenuations.in_situ."


def test_without_the_key_the_default_stays():
    sa = _build_sa_config({})
    assert sa.default_fit_range == (0.005, 2.0)
    assert _gas_fit_range("ch4", sa) == (0.005, 2.0)


def test_the_key_sets_every_gas_without_its_own():
    sa = _build_sa_config({F12 + "fit_range": "0.05, 2"})
    assert sa.default_fit_range == (0.05, 2.0)
    assert sa.fit_range == {}
    for gas in ("co2", "h2o", "ch4", "n2o"):
        assert _gas_fit_range(gas, sa) == (0.05, 2.0)


def test_a_gas_of_its_own_wins():
    sa = _build_sa_config({F12 + "fit_range": "0.05,2", F12 + "fit_range.h2o": "0.01,1.5"})
    assert _gas_fit_range("h2o", sa) == (0.01, 1.5)
    assert _gas_fit_range("co2", sa) == (0.05, 2.0)


def test_an_empty_or_malformed_key_keeps_the_default():
    assert _build_sa_config({F12 + "fit_range": ""}).default_fit_range == (0.005, 2.0)
    assert _build_sa_config({F12 + "fit_range": "0.05"}).default_fit_range == (0.005, 2.0)
