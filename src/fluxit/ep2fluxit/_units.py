"""EP→FluxIT translation tables for unit strings and variable labels.

These tables encode mechanical 1-to-1 mappings extracted from
EddyPro source (`m_rp_global_var.f90`, `read_metadata.f90`,
`retrieve_sensor_params.f90`) and FluxIT conventions
(`docs/DESIGN.md`, `src/fluxit/columns.py`).

No logic here — only data tables.
"""
from __future__ import annotations

# ─────────────────────────────────────────────────────────────────────
# Unit strings: EP `unit_in` value → FluxIT `source_units` token.
#
# EP accepts a mixed case and a flat namespace (`m_sec`, `mmol_m3`,
# `umol_m2sec1`, `mol_mol`, etc.). FluxIT parses Pint-style strings,
# so we normalise to the canonical Pint form.
# ─────────────────────────────────────────────────────────────────────
EP_UNIT_TO_FLUXIT: dict[str, str] = {
    # speed
    "m_sec":        "m/s",
    "cm_sec":       "cm/s",
    # temperature
    "kelvin":       "K",
    "celsius":      "degC",
    "c":            "degC",
    "k":            "K",
    # pressure
    "pa":           "Pa",
    "hpa":          "hPa",
    "kpa":          "kPa",
    "mmhg":         "mmHg",
    "bar":          "bar",
    "psi":          "psi",
    # concentration / mixing ratio / mole fraction
    "ppt":          "mmol/mol",   # parts-per-thousand → H2O mixing ratio
    "ppm":          "umol/mol",   # parts-per-million → CO2 / CH4 mixing ratio
    "ppb":          "nmol/mol",   # parts-per-billion → N2O / CH4 trace
    "umol_mol":     "umol/mol",
    "mmol_mol":     "mmol/mol",
    "nmol_mol":     "nmol/mol",
    "mol_mol":      "mol/mol",
    # molar density (volume basis)
    "mmol_m3":      "mmol/m^3",
    "umol_m3":      "umol/m^3",
    "nmol_m3":      "nmol/m^3",
    "mol_m3":       "mol/m^3",
    # mass density
    "g_m3":         "g/m^3",
    "kg_m3":        "kg/m^3",
    "mg_m3":        "mg/m^3",
    "ug_m3":        "ug/m^3",
    # angles
    "deg":          "deg",
    "degrees":      "deg",
    "rad":          "rad",
    "radians":      "rad",
    # radiation / fluxes
    "w_m2":         "W/m^2",
    "umol_m2sec1":  "umol/m^2/s",
    "umol_m2_s":    "umol/m^2/s",
    # humidity
    "percent":      "percent",
    "%":            "percent",
    # length
    "m":            "m",
    "cm":           "cm",
    "mm":           "mm",
    # time
    "s":            "s",
    "sec":          "s",
    "min":          "min",
    "hour":         "h",
    "h":            "h",
    # other
    "v":            "V",
    "volt":         "V",
    "volts":        "V",
    "ma":           "mA",
    # placeholders
    "dimensionless":"dimensionless",
    "other":        "dimensionless",
    "none":         "dimensionless",
    "":             "dimensionless",
}


def map_ep_unit(ep_unit: str | None) -> str:
    """Translate one EP unit string to its FluxIT/Pint equivalent.

    Falls back to the input string trimmed/lower-cased if no entry matches —
    Pint usually parses common forms. The caller is responsible for any
    further validation.
    """
    if ep_unit is None:
        return "dimensionless"
    key = str(ep_unit).strip().lower()
    if key in EP_UNIT_TO_FLUXIT:
        return EP_UNIT_TO_FLUXIT[key]
    return ep_unit.strip()


# ─────────────────────────────────────────────────────────────────────
# Variable labels: (EP `variable`, EP `measure_type`) → FluxIT internal base.
#
# EP `measure_type` ∈ {"", "molar_density", "mole_fraction", "mixing_ratio"}.
# Wind/sonic-T/diagnostic variables ignore measure_type.
# Diagnostic variables use the per-instrument-type FluxIT convention
# (SA_DIAG@<sa>, GA_DIAG@<ga>); the converter assigns the @handle.
# ─────────────────────────────────────────────────────────────────────
_GAS_FORM = {
    "":              "MIXING_RATIO",   # EP default for blank measure_type
    "mixing_ratio":  "MIXING_RATIO",
    "mole_fraction": "MOLE_FRACTION",
    "molar_density": "MOLAR_DENSITY",
}

_GASES = {"co2", "h2o", "ch4", "n2o", "gas4"}


#: EddyPro's per-gas signal strengths of the LI-7200. FluxIT's vocabulary
#: has one signal-strength column per instrument (``columns.INSTRUMENTAL_BASES``:
#: ``SIGNAL_STRENGTH``, ``AGC``, ``RSSI``; the drift proxy reads any of them),
#: so the CO2 one is declared as it and the H2O one is reported, not
#: declared (aqueduct/DECISIONS.md 381). ``avg_`` and ``delta_`` are
#: EddyPro's derived words and stay untranslated.
SIGNAL_STRENGTH_DECLARED: dict[str, str] = {"co2_signal_strength_7200": "SIGNAL_STRENGTH"}
SIGNAL_STRENGTH_REPORTED: dict[str, str] = {"h2o_signal_strength_7200": "co2_signal_strength_7200"}


def map_ep_variable(ep_variable: str, ep_measure_type: str | None,
                    inst_type: str) -> str | None:
    """Translate (EP variable, EP measure_type, instrument-type) to a FluxIT label.

    Returns ``None`` for EP `not_numeric` (a column that EP parses but ignores —
    FluxIT has no analogue and the converter omits the variable from the profile).
    For diagnostics (`diag_72/75/77`, `flag*`) returns the bare ``SA_DIAG`` /
    ``GA_DIAG`` token; the caller appends ``@handle``.
    """
    var = str(ep_variable or "").strip().lower()
    mt = str(ep_measure_type or "").strip().lower()

    if var in {"u", "v", "w"}:
        return var.upper()
    if var in {"ts", "tsonic"}:
        return "T_SONIC"
    if var == "sos":
        # The speed of sound, m/s. EddyPro turns it into a sonic temperature
        # on read (Ts = c^2 / 403 K, define_all_var_set.f90); FluxIT has no
        # such step yet, so the column keeps its own name and unit rather
        # than being declared a temperature in m/s, which the gate refused
        # on every US-Jo3 state logging it (REPORT-003, left open).
        return "SOS"
    if var in {"t_air", "ta", "air_t"}:
        return "TA"          # FLUXNET's name, as biomet and the output use
    if var in {"p_air", "pa", "air_p"}:
        return "PA"
    if var in {"cell_t", "cell_temp"}:
        return "T_CELL"
    if var in {"int_t_1", "cell_t_in"}:
        return "T_CELL_IN"
    if var in {"int_t_2", "cell_t_out"}:
        return "T_CELL_OUT"
    if var in {"int_p", "cell_p"}:
        return "PRESS_CELL"
    if var == "anemometer_diagnostic":
        # EddyPro's sonic diagnostic word, whatever the sonic. The screening
        # rule is the model's in instruments.ini, never inferred from a name.
        return "SA_DIAG"
    if var in SIGNAL_STRENGTH_DECLARED:
        return SIGNAL_STRENGTH_DECLARED[var]
    if var in SIGNAL_STRENGTH_REPORTED:
        return None
    if var.startswith("diag_") or var in {"diag", "diag_value"}:
        return "GA_DIAG" if inst_type == "gas_analyzer" else "SA_DIAG"
    if var.startswith("flag"):
        return "GA_DIAG" if inst_type == "gas_analyzer" else "SA_DIAG"
    if var == "not_numeric":
        return None
    if var in _GASES:
        species = "GAS4" if var == "gas4" else var.upper()
        form = _GAS_FORM.get(mt)
        if form is None:
            # Unknown measure type — default to mixing ratio and let the
            # caveats report flag it.
            form = "MIXING_RATIO"
        return f"{species}_{form}"
    # Unknown variable name — let the caller decide. None signals "drop".
    return None


# ─────────────────────────────────────────────────────────────────────
# Per-species absolute-limit unit factors (multiply EP value by factor
# to reach FluxIT SI internal units).
#
# EP units are documented in `test_absolute_limits.f90`:
#   T   in degC (then +273.15)            → K
#   CO2 in µmol/mol or mmol/m³            → mol/mol or mol/m³
#   H2O in mmol/mol or mmol/m³            → mol/mol or mol/m³
#   CH4 in µmol/mol or mmol/m³            → mol/mol or mol/m³
#   N2O in µmol/mol or mmol/m³            → mol/mol or mol/m³
# ─────────────────────────────────────────────────────────────────────
GAS_ABSLIM_FACTOR_MR = {
    "co2": 1e-6,   # µmol/mol → mol/mol
    "h2o": 1e-3,   # mmol/mol → mol/mol
    "ch4": 1e-6,
    "n2o": 1e-6,
}
# EddyPro's standard molar volume (m3/mol, 25 degC and 101.325 kPa), the constant its
# absolute-limits test uses to compare a molar density with a mole-fraction bound
# (`m_common_global_var.f90` StdVair).
EP_STD_VAIR = 0.02245
GAS_ABSLIM_FACTOR_MD = {
    # Molar density: the bound the user enters is STILL a mole fraction (umol/mol for
    # CO2, CH4, N2O; mmol/mol for H2O). `test_absolute_limits.f90` compares the density
    # in mmol/m3 times StdVair (times 1e3 for the umol/mol gases) with that bound, so the
    # equivalent bound on a density in mol/m3 is the mole fraction (mol/mol) divided by
    # StdVair. The 1e-3 used until 2026-09-14 read the bound as mmol/m3 and put every
    # CO2 sample (0.017 mol/m3 against 0.2-0.9) outside the range: CEH and US-JO1 lost
    # every analyser sample in the campaign of 2026-09.
    "co2": 1e-6 / EP_STD_VAIR,
    "h2o": 1e-3 / EP_STD_VAIR,
    "ch4": 1e-6 / EP_STD_VAIR,
    "n2o": 1e-6 / EP_STD_VAIR,
}
