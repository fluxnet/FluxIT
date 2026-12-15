"""A slot whose EC pressure or humidity is NaN, not absent (task 066, csi-week).

US-MBP, 2023-05-01 16:30 UTC to 05-03 15:00 UTC: the LI-7500A writes "NAN"
for co2, h2o and press while the CSAT3 runs on. ``check_max_missing`` NaNs the
PA@B column rather than dropping it, so the slot's statistics carry
``PA@B = nan`` and ``H2O_MOLAR_DENSITY@B = nan``: present, not absent.

Until task 074 the thermodynamics driver fell back only on ``None``:

* pressure -- ``_find_stat_value`` returned the NaN, the site-elevation
  fallback (steps/flux/thermodynamics.py, ``if pa_val is None``) never ran,
  and PA_USED and air density were NaN for 93 slots on csi-week with a
  complete sonic record;
* humidity -- the vapour pressure is NaN and ``max(0, min(100, nan))`` is
  100.0 in Python, so RH_USED read 100 % for the whole outage.

Task 074 treats a non-finite TA, PA or RH as a missing one, so the chain goes
on to its next source, and keeps an unknown humidity NaN.
"""
from __future__ import annotations

import math

import pytest
from slot_science import slot_science

from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.steps.flux.thermodynamics import (
    _find_stat_value,
    _resolve_biomet_var,
    thermodynamics_driver,
)

ELEV = 416.0   # m, US-MBP
ISA = 101325.0 * (1.0 - 0.0065 * ELEV / 288.15) ** 5.2561


def _mag(v):
    return getattr(v, "magnitude", v)


def _td(st, bm=None):
    res = SonicResults(anemometer_id="A", st=st)
    md = {"Site": {"elevation": str(ELEV)},
          "instrument.A": {"id": "sonic", "type": "anemometer", "model": "csat3"},
          "instrument.B": {"id": "irga", "type": "gas_analyzer", "model": "li7500a",
                           "path_type": "open"}}
    _, _, res = thermodynamics_driver(normalize_cfg({}, "x.ini"), md, res, science_variables=slot_science(res.st), bm=bm,
                                      primary_h2o_ga="B")
    return res.td


def test_absent_pressure_takes_the_elevation_fallback():
    """The baseline the NaN case should match."""
    assert _mag(_td({"T_SONIC@A": 280.0})["PA"]) == pytest.approx(ISA)


def test_nan_pressure_takes_the_elevation_fallback():
    td = _td({"T_SONIC@A": 280.0, "PA@B": math.nan, "H2O_MOLAR_DENSITY@B": math.nan})
    assert _mag(td["PA"]) == pytest.approx(ISA)


def test_nan_humidity_is_not_reported_as_saturation():
    td = _td({"T_SONIC@A": 280.0, "PA@B": 95900.0, "H2O_MOLAR_DENSITY@B": math.nan})
    rh = td.get("RH")
    assert rh is None or not math.isfinite(_mag(rh))


def test_infinite_pressure_is_missing_too():
    td = _td({"T_SONIC@A": 280.0, "PA@B": math.inf})
    assert _mag(td["PA"]) == pytest.approx(ISA)


def test_a_nan_pressure_does_not_hide_a_finite_one():
    """The search goes on past a NaN candidate to the next source."""
    td = _td({"T_SONIC@A": 280.0, "PA@B": math.nan, "PA@C": 95900.0})
    assert _mag(td["PA"]) == pytest.approx(95900.0)


def test_nan_air_temperature_falls_back_to_the_sonic():
    td = _td({"T_SONIC@A": 280.0, "TA@B": math.nan})
    assert _mag(td["TA"]) == pytest.approx(280.0)


def test_a_nan_sonic_temperature_is_not_replaced_by_its_count():
    """``statistics_driver`` writes ``T_SONIC@A_COUNT`` etc. beside the mean;
    the finite search must not take the count (0) as a temperature."""
    td = _td({"T_SONIC@A": math.nan, "T_SONIC@A_STD": math.nan, "T_SONIC@A_MIN": math.nan,
              "T_SONIC@A_MAX": math.nan, "T_SONIC@A_COUNT": 0, "T_SONIC@A_MISSING": 600})
    assert td.get("TA") is None


def test_a_pressure_count_is_not_a_pressure():
    td = _td({"T_SONIC@A": 280.0, "PA@B": math.nan, "PA@B_COUNT": 0, "PA@B_MISSING": 600})
    assert _mag(td["PA"]) == pytest.approx(ISA)


def test_nan_rh_stat_is_derived_from_the_vapour_pressure():
    """A NaN RH statistic gives way to RH = e / e_s from the analyser's H2O."""
    with_nan = _td({"T_SONIC@A": 280.0, "PA@B": 95900.0,
                    "H2O_MOLE_FRACTION@B": 0.008, "RH@B": math.nan})
    without = _td({"T_SONIC@A": 280.0, "PA@B": 95900.0,
                   "H2O_MOLE_FRACTION@B": 0.008})
    rh = _mag(with_nan["RH"])
    assert math.isfinite(rh) and 0.0 < rh < 100.0
    assert rh == pytest.approx(_mag(without["RH"]))


def test_nan_biomet_pressure_falls_through_to_the_ec_one():
    td = _td({"T_SONIC@A": 280.0, "PA@B": 95900.0}, bm={"PA": math.nan})
    assert _mag(td["PA"]) == pytest.approx(95900.0)


def test_infinite_biomet_value_is_missing():
    assert _resolve_biomet_var({}, {"PA": math.inf}, "PA") is None
    assert _resolve_biomet_var({}, {"PA_1_1_1": math.inf, "PA_2_1_1": 95900.0},
                               "PA") == 95900.0


def test_finite_values_are_unchanged():
    """A slot with valid inputs computes exactly what it did before."""
    st = {"T_SONIC@A": 285.0, "PA@B": 95900.0, "H2O_MOLE_FRACTION@B": 0.01}
    td = _td(st)
    assert _mag(td["PA"]) == 95900.0
    assert 0.0 < _mag(td["RH"]) < 100.0
    assert math.isfinite(_mag(td["RHO_AIR"]))


def test_plain_lookup_keeps_returning_the_first_candidate():
    """Without ``finite`` the lookup is as it was: the first match, NaN or not."""
    st = {"T_SONIC@A": math.nan, "T_SONIC@Z": 280.0}
    assert math.isnan(_find_stat_value(st, ["T_SONIC"], "A"))
    assert _find_stat_value(st, ["T_SONIC"], "A", finite=True) == 280.0


def test_plain_lookup_never_takes_a_summary_for_the_mean():
    """The plain lookup (thermodynamics' sonic temperature for the humidity
    correction) found the first ``T_SONIC@`` key in the statistics' order:
    where the sonic's own is absent and another sonic's summary comes before
    its mean, the summary was the temperature (fluxit-219)."""
    st = {"T_SONIC@B_STD": 0.4, "T_SONIC@B": 291.0, "T_SONIC@B_COUNT": 600}
    assert _find_stat_value(st, ["T_SONIC"], "A") == 291.0
    # The sonic's own mean still comes first, NaN or not.
    assert math.isnan(_find_stat_value({"T_SONIC@A_COUNT": 600, "T_SONIC@A": math.nan},
                                       ["T_SONIC"], "A"))
