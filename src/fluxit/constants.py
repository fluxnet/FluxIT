"""Physical constants used throughout FluxIT (SI units)."""
from __future__ import annotations

import math

# Universal gas constant [J mol-1 K-1]
RU = 8.314462618

# Molecular weights [kg mol-1].
#
# Gas values come from species.ini, so declaring a gas there is enough and
# this table cannot fall behind the registry -- which it had: it stopped at
# the eight species the registry held before 2026-09-12 and knew none of the
# seven added that day. Dry air is not a species, so it stays a literal.
MW_AIR = 0.0289652        # kg/mol, standard dry air


class _MolecularWeights(dict):
    """kg/mol per species, read from the registry on first use."""

    def _load(self):
        if not self:
            from fluxit.species import load_species_registry
            self["AIR"] = MW_AIR
            for name, rec in load_species_registry().items():
                mm = rec.get("molar_mass")
                if isinstance(mm, (int, float)):
                    self[name] = float(mm) * 1e-3     # registry is g/mol

    def __getitem__(self, key):
        self._load()
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._load()
        return super().get(key, default)

    def __contains__(self, key):
        self._load()
        return super().__contains__(key)

    def keys(self):
        self._load()
        return super().keys()

    def items(self):
        self._load()
        return super().items()


MW = _MolecularWeights()

# Derived gas constants [J kg-1 K-1]
RD = RU / MW["AIR"]
RV = RU / MW["H2O"]

# Von Karman constant (dimensionless). Foken (2006) reviews the
# determinations; 0.4 is the value EddyPro uses and the one every
# Monin-Obukhov length in this codebase assumes.
KAPPA = 0.4

# Standard gravity [m s-2] (CODATA, exact by definition: 9.80665). The
# rounded 9.81 appeared inline in two places; the difference is 7e-4
# relative on every Obukhov length that used it.
G = 9.80665

# Density of liquid water [kg m-3] at 25 degC, for converting an
# evapotranspiration mass flux to a depth.
RHO_WATER = 997.0

# Ratio of dry air to water vapor molecular weights (dimensionless)
MU = MW["AIR"] / MW["H2O"]

# Plausible site-elevation band [m a.s.l.]. Outside this, an "elevation" is
# treated as missing — guarding the barometric-pressure fallback against the
# -9999 "missing" sentinel found in some EP .metadata files. Passing -9999 m
# through P = 101300·exp(-h/8200) gives P ≈ 343 kPa → ρ ≈ 4.2 → every
# density-bearing flux (H, LE, FC, FH2O, TAU) inflated ~3.4×.
# The sonic temperature from the speed of sound, T_s = c^2 / SOS_TO_T_SONIC
# in kelvin from m/s (steps/raw/derive_sonic_temperature.py). Physically
# gamma * R_d of dry air, 1.4 x 287.04 = 401.9 J/(kg K); EddyPro rounds it to
# 403 (src_common/define_all_var_set.f90:103) and FluxIT takes EddyPro's
# number so a sonic that logs the speed of sound gets the same temperature
# in both (DESIGN.md D14).
SOS_TO_T_SONIC = 403.0

MIN_PLAUSIBLE_ELEVATION_M = -500.0   # below the Dead Sea shore (~ -430 m)
MAX_PLAUSIBLE_ELEVATION_M = 9000.0   # above Everest (8849 m)


def plausible_elevation(value: object) -> float | None:
    """Return ``value`` as a float if it is a physically plausible site
    elevation [m a.s.l.], else ``None`` (missing / sentinel / out of range).

    Callers fall back to a sea-level default pressure (101325 Pa) when this
    returns ``None``.
    """
    try:
        z = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(z):
        return None
    if z < MIN_PLAUSIBLE_ELEVATION_M or z > MAX_PLAUSIBLE_ELEVATION_M:
        return None
    return z
