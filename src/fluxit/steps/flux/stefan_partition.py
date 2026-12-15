"""Partition each reported gas flux into non-diffusive and diffusive transport.

Kowalski, Serrano-Ortiz, Miranda-García & Fratini (2021, *Boundary-Layer
Meteorology* 179, "Disentangling turbulent gas diffusion from non-diffusive
transport in the boundary layer") argue from linear-momentum conservation that
the scalar whose gradient drives diffusion is the mass fraction
:math:`f_c=\\rho_c/\\rho`, and split the net flux of a gas into

.. math:: F_c = \\underbrace{w_s\\,\\bar\\rho_c}_{\\text{non-diffusive}}
                + \\underbrace{\\bar\\rho\\,\\overline{w''f_c''}}_{\\text{diffusive}},

with :math:`w_s = E/\\bar\\rho` the Stefan-flow velocity forced by evaporation
(their Eq. 4). The **net** flux is the one this engine already reports: their
Fig. 2 gives a slope of 1.0013 and an :math:`R^2` of 1.000 against the
traditional calculation over a year of data.

What this module computes
-------------------------
The non-diffusive term from quantities the engine has already produced and
corrected, and the diffusive term **as the remainder**:

.. math:: F_{c,\\mathrm{ndiff}} = \\frac{E}{\\bar\\rho}\\,\\bar\\rho_c,
          \\qquad
          F_{c,\\mathrm{diff}} = F_c - F_{c,\\mathrm{ndiff}}.

Three things follow, and they are the reason it is done this way.

*The two parts sum to the reported flux exactly*, by construction, so adding
this changes no published number. Distributing the spectral correction over
both parts instead would not: the engine applies a gas's own correction factor
to its covariance only, while the two density terms carry the corrections of
the sensible-heat and water fluxes, so multiplying the whole net by that
factor overshoots by :math:`(CF-1)` times those terms.

*It needs only slot means*, so it works for a closed path as well as an open
one. Computing the diffusive term directly instead -- the density-weighted
covariance of the vertical wind with the mass fraction, reconstructed sample by
sample -- needs water vapour at high frequency in the same air as the gas, and
a closed-path analyser measures in a cell at its own temperature and pressure.

*The diffusive term here is not an independent estimate.* It inherits whatever
is in the net, including any error in the spectral correction. The difference
between this remainder and a directly computed
:math:`\\bar\\rho\\,\\overline{w''f_c''}` is precisely what the open question
about correcting the components separately turns on; see
``docs/design/cospectral-tf-and-timelag.md``, Route D.

A check the method carries with it
----------------------------------
For water the partition reduces to an identity: since
:math:`q = \\rho_v/\\rho`, the non-diffusive part is :math:`\\bar q\\,E` and the
diffusive part :math:`(1-\\bar q)\\,E`. That is WPL80's own Eq. 23, as the paper
notes in its Section 7.1, and ``tests/test_stefan_partition.py`` asserts it.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from fluxit.constants import MW
from fluxit.species import parse_species_form

logger = logging.getLogger("fluxit")

__all__ = ["stefan_velocity", "partition_fluxes"]


def _mag(val):
    if val is None:
        return None
    val = getattr(val, "magnitude", val)
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def stefan_velocity(evaporation_kg: float | None,
                    rho_air_kg: float | None) -> float | None:
    """:math:`w_s = E/\\bar\\rho` [m s⁻¹], or None if either input is missing.

    ``evaporation_kg`` is the net water-vapour flux [kg m⁻² s⁻¹] the engine
    reports, and ``rho_air_kg`` the mean moist-air density [kg m⁻³]. The
    paper solves :math:`E` and :math:`w_s` together because its :math:`E` is
    itself partitioned; taking the reported net evaporation as given removes
    the iteration, and the two agree to the 0.1 % their Fig. 2 shows.
    """
    e = _mag(evaporation_kg)
    rho = _mag(rho_air_kg)
    if e is None or rho is None or rho <= 0:
        return None
    return e / rho


def _mean_molar_density(var: str, mean_val: float, td: dict) -> float | None:
    """Mean molar density of a gas [mol m⁻³] from its reported slot mean.

    The form decides the conversion, exactly as the flux does: a molar
    density is already one, a dry mixing ratio needs the dry-air molar
    density and a mole fraction the moist-air one.
    """
    _species, form = parse_species_form(var)
    if form == "MD":
        return mean_val
    if form == "MR":
        rho_d = _mag(td.get("RHO_DRY"))
        return None if rho_d is None else mean_val * rho_d
    if form == "MF":
        rho_w = _mag(td.get("RHO_WET"))
        return None if rho_w is None else mean_val * rho_w
    return None


def partition_fluxes(md: Dict[str, Any], res, cfg: Dict[str, Any] | None = None
                     ) -> Dict[str, Dict[str, float]]:
    """Split every reported gas flux into its two transport mechanisms.

    Returns ``{column: {"ndiff": ..., "diff": ..., "w_stefan": ...}}`` in the
    flux's own units (mol m⁻² s⁻¹ for a gas). Columns whose inputs cannot be
    resolved are omitted rather than partitioned approximately.
    """
    td = res.td or {}
    st = res.st or {}
    fx = res.fx or {}

    rho_air = _mag(td.get("RHO_AIR"))                      # kg m-3
    e_kg = _evaporation_kg(fx)
    w_s = stefan_velocity(e_kg, rho_air)
    if w_s is None:
        logger.debug("stefan partition: no evaporation or air density; "
                     "not partitioning this slot.")
        return {}

    out: Dict[str, Dict[str, float]] = {}
    for var, entry in (fx.get("matter") or {}).items():
        species, form = parse_species_form(str(var))
        if not species or form not in ("MR", "MF", "MD"):
            continue
        net = _final_flux(entry)
        mean_val = _mag(st.get(var))
        if net is None or mean_val is None:
            continue
        rho_c_molar = _mean_molar_density(str(var), mean_val, td)
        if rho_c_molar is None:
            continue
        ndiff = w_s * rho_c_molar
        out[str(var)] = {"ndiff": ndiff, "diff": net - ndiff, "w_stefan": w_s}
    return out


def _evaporation_kg(fx: dict) -> float | None:
    """The reported net evaporation [kg m⁻² s⁻¹], from the energy results."""
    energy = fx.get("energy") or {}
    for entry in energy.values():
        if not isinstance(entry, dict):
            continue
        for stage in ("humidity", "raw"):
            block = entry.get(stage)
            if isinstance(block, dict):
                e = _mag(block.get("E"))
                if e is not None:
                    return e
    return None


def _final_flux(entry: dict) -> float | None:
    """The reported flux for one gas column, best-corrected stage first.

    Mirrors ``run._final_fx_value``; kept local so this module does not
    depend on the orchestrator.
    """
    if not isinstance(entry, dict):
        return None
    for stage in ("wpl", "wpl_h2o", "raw"):
        block = entry.get(stage)
        if not isinstance(block, dict):
            continue
        for key in ("flux", "raw_scf", "raw"):
            v = _mag(block.get(key))
            if v is not None:
                return v
    return None
