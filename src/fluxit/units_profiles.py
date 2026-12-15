"""FluxIT Output Unit Profiles
Defines standard output unit profiles for presentation.
All units are ASCII to avoid encoding issues.
"""

OUTPUT_PROFILES = {
    "FLUXNET": {
        "velocity": "m/s",
        "temperature": "degC",
        "pressure": "kPa",
        "relative_humidity": "percent",
        "radiation": "W/m^2",
        "ppfd": "umol/m^2/s",
        "gas_mass_ratio": "kg/kg",
        "gas_mass_density": "kg/m^3",
        # Gas-specific concentration types
        "co2_concentration": "umol/mol",
        "h2o_concentration": "mmol/mol",
        "gas_concentration": "nmol/mol",  # all other gases
        "gas_density": "mol/m^3",
        "covariance": "umol/m/s",
        # Species-specific flux types
        "co2_flux": "umol/m^2/s",
        "h2o_flux": "mmol/m^2/s",
        "gas_flux": "nmol/m^2/s",
        "energy_flux": "W/m^2",
        "momentum_flux": "kg/m/s^2",
        "flux": "umol/m^2/s",  # fallback
        # Biomet columns, written under their FLUXNET names in FLUXNET's
        # units: soil water content in percent, VPD in hPa.
        "vpd": "hPa",
        "wind_speed": "m/s",
        "wind_direction": "deg",
        "precipitation": "mm",
        "snowfall": "mm",
        "snow_depth": "m",
        "soil_water_content": "percent",
        "soil_heat_flux": "W/m^2",
        "albedo": "1",
    },
    "SI": {
        "velocity": "m/s",
        "temperature": "K",
        "pressure": "Pa",
        "relative_humidity": "percent",
        "radiation": "W/m^2",
        "ppfd": "umol/m^2/s",
        "gas_mass_ratio": "kg/kg",
        "gas_mass_density": "kg/m^3",
        "co2_concentration": "mol/mol",
        "h2o_concentration": "mol/mol",
        # Every ratio is mol/mol inside the engine: the flux (rho x cov), the
        # plausibility bounds (species.ini), the QC floors and the WPL all
        # assume it. This read "nmol/mol" until 2026-10-19, so a trace gas
        # logged as a mixing ratio (a TGA's methane) was stored a billion
        # times too large for every one of them: screened out entirely, and
        # once not, a flux of 6e8 nmol m-2 s-1 (REPORT-002, finding 3). The
        # output profiles above and below keep nmol/mol for presentation.
        "gas_concentration": "mol/mol",
        "gas_density": "mol/m^3",
        "covariance": "mol/m/s",
        "co2_flux": "mol/m^2/s",
        "h2o_flux": "mol/m^2/s",
        "gas_flux": "mol/m^2/s",
        "energy_flux": "W/m^2",
        "momentum_flux": "kg/m/s^2",
        "flux": "mol/m^2/s",
        # Biomet additions (used by the ICOS L2 Meteo reader; not consumed
        # by EC processing but kept canonical for self-consistency in res.bm).
        "vpd": "Pa",
        "wind_speed": "m/s",
        "wind_direction": "deg",
        "precipitation": "mm",
        "snowfall": "mm",
        "snow_depth": "m",
        "soil_water_content": "1",
        "soil_heat_flux": "W/m^2",
        "albedo": "1",
    },
    "Human": {
        "velocity": "cm/s",
        "temperature": "K",
        "pressure": "Pa",
        "relative_humidity": "percent",
        "radiation": "W/m^2",
        "ppfd": "umol/m^2/s",
        "gas_mass_ratio": "kg/kg",
        "gas_mass_density": "kg/m^3",
        "co2_concentration": "umol/mol",
        "h2o_concentration": "mmol/mol",
        "gas_concentration": "nmol/mol",
        "gas_density": "mol/m^3",
        "covariance": "umol/m/s",
        "co2_flux": "umol/m^2/s",
        "h2o_flux": "mmol/m^2/s",
        "gas_flux": "nmol/m^2/s",
        "energy_flux": "W/m^2",
        "momentum_flux": "kg/m/s^2",
        "flux": "umol/m^2/s",
    },
}


def get_profile_units(profile_name: str) -> dict:
    """Return the dictionary of type->unit for the requested profile name."""
    from fluxit.biomet_catalogue import EXTRA_CANONICAL_UNITS
    if profile_name not in OUTPUT_PROFILES:
        return {}
    return {**EXTRA_CANONICAL_UNITS, **OUTPUT_PROFILES[profile_name]}


if __name__ == "__main__":
    for name, vals in OUTPUT_PROFILES.items():
        print(f"Profile: {name}")
        for k, v in vals.items():
            print(f"  {k:12s} = {v}")
