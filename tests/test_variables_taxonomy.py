import pytest

from fluxit.variables_taxonomy import get_var_type


@pytest.mark.parametrize(
    "name,expected",
    [
        ("U", "velocity"),
        ("v", "velocity"),
        ("T_SONIC", "temperature"),
        ("CO2_MIXING_RATIO", "co2_concentration"),
        ("CH4_MOLE_FRACTION", "gas_concentration"),
        # Bare FLUXNET short name CO2 is the mole fraction → classified as a
        # CO2 concentration (it must be unit-scaled), not "unknown".
        ("CO2", "co2_concentration"),
    ],
)
def test_known_mappings(name, expected):
    assert get_var_type(name) == expected


@pytest.mark.parametrize("name", [
    "cov_W_CO2", "COV_W_T_SONIC", "cov_u_v", "Cov_W_H2O",
])
def test_covariance_prefix_is_detected(name):
    """``cov_``-prefixed covariance keys classify as covariance."""
    assert get_var_type(name) == "covariance"


@pytest.mark.parametrize("name,expected", [
    # Flux columns classify into species-/quantity-specific flux types (so the
    # unit pipeline applies the correct scale factor), not a generic "flux".
    ("FC", "co2_flux"),
    ("FH2O", "h2o_flux"),
    ("FCH4", "gas_flux"),
    ("FN2O", "gas_flux"),
    ("H", "energy_flux"),
    ("LE", "energy_flux"),
    ("TAU", "momentum_flux"),
])
def test_flux_types_are_specific(name, expected):
    assert get_var_type(name) == expected


@pytest.mark.parametrize("name", [
    "FLOW_RATE", "TUBE_FLOW_RATE",
])
def test_flow_rate_is_not_a_flux(name):
    """A gas analyzer's tube flow rate (L/min) starts with F but must not
    be swept up by the F-prefix gas-flux fallback (found by B. Conrad:
    the flux-unit conversion on L/min killed every slot)."""
    assert get_var_type(name) == "unknown"


@pytest.mark.parametrize("name", [
    "FC_LSR_STAT", "FC_FMR_STAT", "H_COV_STAT", "U_HF5_STAT",
    "FC_LSR_FLAG", "W_KID_FLAG",
])
def test_qc_stats_and_flags_are_not_fluxes(name):
    """QC battery statistics/flags are dimensionless or counts; the F-/
    name-prefix flux fallbacks must not classify them (they were never
    unit-converted in practice — this pins the classification too)."""
    assert get_var_type(name) == "unknown"


def test_real_fluxes_still_classified():
    assert get_var_type("FC") == "co2_flux"
    assert get_var_type("FCH4") == "gas_flux"
    assert get_var_type("FC_RANDUNC_HF") == "co2_flux"
    assert get_var_type("FC_UNCORR") == "co2_flux"


@pytest.mark.parametrize("name,expected", [
    ("FNH3", "gas_flux"),
    ("FNO2", "gas_flux"),
    ("FO3", "gas_flux"),
    ("FH2", "gas_flux"),
    ("FNH3_UNCORR", "gas_flux"),
    ("FO3_RANDUNC_HF", "gas_flux"),
    ("FNH3_STAGE1", "gas_flux"),
])
def test_every_registry_species_has_a_flux_type(name, expected):
    """The flux type comes from ``species.ini``, so declaring a species there
    is the whole change. NH3, NO2, O3 and H2 were missing from the hardcoded
    CO2/H2O/CH4/N2O lists and reached a flux type only through the F-prefix
    blanket, which the suffixed variants above never saw."""
    assert get_var_type(name) == expected


@pytest.mark.parametrize("name", [
    "FC_SCF", "FH2O_SCF", "FCH4_SCF",
    "FC_SCF_PATH", "FC_SCF_PATH_REASON",
    "FETCH_10", "FETCH_MAX", "FILE_NR", "FILENAME_HF",
    "FRESH", "CO2_FLUX", "FC_VADV",
])
def test_names_that_only_look_like_fluxes(name):
    """A name is a gas flux when what follows the F is a species in the
    registry, not because it starts with F or contains FLUX. ``FC_SCF`` is a
    dimensionless correction factor and ``FC_SCF_PATH_REASON`` is a string;
    both classified as ``gas_flux`` until 2026-09-12."""
    assert get_var_type(name) == "unknown"


def test_a_species_that_is_not_declared_is_not_a_flux():
    """The no-heuristics rule: SF6 is a real gas and a real flux, and it is
    still "unknown" here until someone declares it in species.ini."""
    assert get_var_type("FSF6") == "unknown"
