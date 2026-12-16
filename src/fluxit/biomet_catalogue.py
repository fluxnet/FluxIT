"""Named meteo measurements shared by ingestion and authoring clients.

ICOS raw meteorological format, version 20240119, Table 1:
https://doi.org/10.18160/tpp4-4smp
These are measurement codes, not the BADM management/template field names.
Extra established L2/FluxIT names are retained alongside the raw meteo list.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class BiometVariable:
    code: str
    label: str
    kind: str
    source_unit: str


_ROWS = """
TA|Air temperature|temperature|degC
TS|Soil temperature|temperature|degC
T_CANOPY|Canopy temperature|temperature|degC
T_BOLE|Stem temperature|temperature|degC
T_DP|Dew-point temperature|temperature|degC
LW_T_BODY|Longwave radiometer body temperature|temperature|degC
SW_T_BODY|Shortwave radiometer body temperature|temperature|degC
PA|Air pressure|pressure|kPa
WCP|Water-column pressure|pressure|Pa
WTD|Water-table depth (negative below ground)|distance|m
RH|Relative humidity|relative_humidity|percent
VPD|Vapour pressure deficit|vpd|hPa
WS|Wind speed|wind_speed|m/s
WS_MAX|Maximum wind speed|wind_speed|m/s
WD|Wind direction|wind_direction|degree
P|Precipitation|precipitation|mm
P_RAIN|Rainfall|precipitation|mm
P_SNOW|Snowfall|snowfall|mm
THROUGHFALL|Throughfall|precipitation|mm
STEMFLOW|Stemflow|precipitation|mm
D_SNOW|Snow depth|snow_depth|cm
SW_IN|Incoming shortwave radiation|radiation|W/m^2
SW_OUT|Outgoing shortwave radiation|radiation|W/m^2
SW_DIF|Diffuse shortwave radiation|radiation|W/m^2
SW_BC_IN|Below-canopy shortwave radiation|radiation|W/m^2
LW_IN|Incoming longwave radiation|radiation|W/m^2
LW_OUT|Outgoing longwave radiation|radiation|W/m^2
NETRAD|Net radiation|radiation|W/m^2
ALB|Albedo|albedo|1
PPFD_IN|Incoming photon flux density|ppfd|umol/m^2/s
PPFD_OUT|Outgoing photon flux density|ppfd|umol/m^2/s
PPFD_DIF|Diffuse photon flux density|ppfd|umol/m^2/s
PPFD_DIR|Direct photon flux density|ppfd|umol/m^2/s
PPFD_BC_IN|Below-canopy incoming photon flux density|ppfd|umol/m^2/s
PPFD_BC_OUT|Below-canopy outgoing photon flux density|ppfd|umol/m^2/s
SWC|Soil water content|soil_water_content|percent
G|Soil heat flux|soil_heat_flux|W/m^2
G_SF|Heat-flux plate sensitivity|calibration_factor|microvolt*m^2/W
G_ISCAL|Heat-flux plate calibration flag|flag|1
LEAF_WET|Leaf wetness|fraction|percent
CBH|Stem circumference at breast height|distance|micrometer
RBH|Stem radius at breast height|distance|micrometer
"""

VARIABLES = {parts[0]: BiometVariable(*parts) for line in _ROWS.strip().splitlines()
             if (parts := line.split("|"))}

EXTRA_CANONICAL_UNITS = {"distance": "m", "fraction": "1", "flag": "1",
                         "calibration_factor": "V*m^2/W"}


def biomet_variables():
    """Every named measurement, including established aliases, in code order."""
    aliases = {"PAR": "PPFD_IN", "PPFD": "PPFD_IN", "SHF": "G", "RN": "NETRAD"}
    result = dict(VARIABLES)
    for alias, target in aliases.items():
        value = VARIABLES[target]
        kind = "radiation" if alias == "SHF" else value.kind  # existing taxonomy spelling
        result[alias] = BiometVariable(alias, value.label, kind, value.source_unit)
    return tuple(result[name] for name in sorted(result))
