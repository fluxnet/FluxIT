"""The net flux splits into transport by the mean flow and by turbulence.

Kowalski, Serrano-Ortiz, Miranda-García & Fratini (2021, BLM 179) partition
the gas flux into a non-diffusive part carried by the Stefan flow that
evaporation forces, and a diffusive part defined on the mass fraction. The net
is the flux this engine already reports, so the partition must sum back to it
exactly.

The water case is an identity rather than a computation, and the paper says so
in its Section 7.1: since the specific humidity IS the water mass fraction,
the non-diffusive share of evaporation is q and the diffusive share 1 − q,
which is WPL80's own Eq. 23.
"""

from __future__ import annotations

import pytest

from fluxit.constants import MW
from fluxit.steps.flux.stefan_partition import (partition_fluxes,
                                                stefan_velocity)

RHO_AIR = 1.22        # kg/m3, the paper's Table 3 conditions
RHO_DRY = 41.6        # mol/m3
RHO_WET = 42.3        # mol/m3
LE_FLUX = 90.0        # W/m2
LAMBDA = 2.45e6       # J/kg
E_KG = LE_FLUX / LAMBDA                      # kg/m2/s
FC_NET = -20e-6       # mol/m2/s, midday uptake
CHI_CO2 = 400e-6      # mol/mol, dry mixing ratio


class _Res:
    def __init__(self, fx, st, td):
        self.fx, self.st, self.td = fx, st, td


def _res(gas_col="CO2_MIXING_RATIO@B", mean=CHI_CO2, net=FC_NET):
    fx = {
        "energy": {"H2O_MOLAR_DENSITY@B": {"raw": {"E": E_KG, "LE": LE_FLUX}}},
        "matter": {gas_col: {"wpl": {"flux": net}}},
    }
    st = {gas_col: mean}
    td = {"RHO_AIR": RHO_AIR, "RHO_DRY": RHO_DRY, "RHO_WET": RHO_WET}
    return _Res(fx, st, td)


def test_stefan_velocity_is_evaporation_over_air_density():
    assert stefan_velocity(E_KG, RHO_AIR) == pytest.approx(E_KG / RHO_AIR)
    assert stefan_velocity(None, RHO_AIR) is None
    assert stefan_velocity(E_KG, None) is None
    assert stefan_velocity(E_KG, 0.0) is None


def test_the_parts_sum_to_the_reported_flux():
    """The point of doing it by remainder: no published number moves."""
    got = partition_fluxes({}, _res())["CO2_MIXING_RATIO@B"]
    assert got["ndiff"] + got["diff"] == pytest.approx(FC_NET, rel=1e-12)


def test_the_non_diffusive_part_is_the_stefan_flow_times_the_gas_density():
    got = partition_fluxes({}, _res())["CO2_MIXING_RATIO@B"]
    expected = (E_KG / RHO_AIR) * CHI_CO2 * RHO_DRY
    assert got["ndiff"] == pytest.approx(expected, rel=1e-12)
    assert got["w_stefan"] == pytest.approx(E_KG / RHO_AIR, rel=1e-12)


def test_it_is_upward_and_opposes_uptake():
    """Evaporation carries CO2 up whatever the surface does, so on a slot of
    net uptake the turbulent flux must be more negative than the net."""
    got = partition_fluxes({}, _res())["CO2_MIXING_RATIO@B"]
    assert got["ndiff"] > 0
    assert got["diff"] < FC_NET


def test_the_water_case_is_the_specific_humidity_identity():
    """Section 7.1: the non-diffusive share of evaporation is q, the
    diffusive share 1 − q. WPL80's Eq. 23, reached from the other side."""
    e_molar = E_KG / MW["H2O"]
    rho_v_molar = 0.5                                     # mol/m3
    q = rho_v_molar * MW["H2O"] / RHO_AIR                 # = rho_v / rho

    res = _Res(
        fx={"energy": {"W": {"raw": {"E": E_KG}}},
            "matter": {"H2O_MOLAR_DENSITY@B": {"wpl": {"flux": e_molar}}}},
        st={"H2O_MOLAR_DENSITY@B": rho_v_molar},
        td={"RHO_AIR": RHO_AIR, "RHO_DRY": RHO_DRY, "RHO_WET": RHO_WET},
    )
    got = partition_fluxes({}, res)["H2O_MOLAR_DENSITY@B"]
    assert got["ndiff"] == pytest.approx(q * e_molar, rel=1e-12)
    assert got["diff"] == pytest.approx((1.0 - q) * e_molar, rel=1e-12)


@pytest.mark.parametrize("form,mean,rho", [
    ("CO2_MIXING_RATIO@B", CHI_CO2, RHO_DRY),
    ("CO2_MOLE_FRACTION@B", CHI_CO2, RHO_WET),
    ("CO2_MOLAR_DENSITY@B", CHI_CO2 * RHO_DRY, 1.0),
])
def test_every_reported_form_gives_the_same_density(form, mean, rho):
    """A mixing ratio, a mole fraction and a density describe the same air,
    so the non-diffusive term must not depend on which one was reported."""
    got = partition_fluxes({}, _res(form, mean))[form]
    assert got["ndiff"] == pytest.approx((E_KG / RHO_AIR) * mean * rho, rel=1e-12)


def test_it_declines_rather_than_approximates():
    """No evaporation, no Stefan flow, no partition -- not a zero."""
    res = _res()
    res.fx["energy"] = {}
    assert partition_fluxes({}, res) == {}

    res = _res()
    res.td.pop("RHO_AIR")
    assert partition_fluxes({}, res) == {}

    res = _res()
    res.td.pop("RHO_DRY")          # a mixing ratio needs the dry-air density
    assert partition_fluxes({}, res) == {}
