"""Thermodynamics picks its H2O statistic by an explicit form preference.

Before 2026-09-12 the picker returned whichever H2O key the stats dict held
first, so an analyser reporting two forms could hand thermodynamics either
one depending on insertion order. The order is now mixing ratio, mole
fraction, molar density, stated in ``_H2O_FORM_PREFERENCE``.
"""

from __future__ import annotations

from fluxit.aggregates import SonicResults
from fluxit.leave_out import RUN_SCIENCE_VARIABLES
from fluxit.steps.flux.thermodynamics import (
    _collect_gas_stats,
    _mag,
    _select_h2o_stat,
    _statistics_names,
    thermodynamics_driver,
)


def test_mixing_ratio_wins_whatever_the_dict_order():
    mf_first = {"H2O_MOLE_FRACTION@B": 0.0100, "H2O_MIXING_RATIO@B": 0.0101}
    mr_first = {"H2O_MIXING_RATIO@B": 0.0101, "H2O_MOLE_FRACTION@B": 0.0100}
    for st in (mf_first, mr_first):
        key, val, form = _select_h2o_stat(st, st, "B")
        assert (key, val, form) == ("H2O_MIXING_RATIO@B", 0.0101, "MR")


def test_mole_fraction_beats_molar_density():
    st = {"H2O_MOLAR_DENSITY@B": 0.41, "H2O_MOLE_FRACTION@B": 0.0100}
    assert _select_h2o_stat(st, st, "B")[2] == "MF"


def test_molar_density_is_used_when_it_is_all_there_is():
    st = {"H2O_MOLAR_DENSITY@B": 0.41}
    assert _select_h2o_stat(st, st, "B")[2] == "MD"


def test_the_primary_analyser_still_wins_over_a_better_form_elsewhere():
    """Which analyser comes first, then which form within it. A second
    analyser's mixing ratio does not displace the primary one's density."""
    st = {"H2O_MIXING_RATIO@C": 0.0101, "H2O_MOLAR_DENSITY@B": 0.41}
    key, _, form = _select_h2o_stat(st, st, "B")
    assert key == "H2O_MOLAR_DENSITY@B"
    assert form == "MD"


def test_no_primary_named_falls_back_to_the_preference_across_analysers():
    st = {"H2O_MOLAR_DENSITY@B": 0.41, "H2O_MIXING_RATIO@C": 0.0101}
    assert _select_h2o_stat(st, st, None)[2] == "MR"


def test_nothing_to_pick():
    st = {"CO2_MIXING_RATIO@B": 4e-4}
    assert _select_h2o_stat(st, st, "B") == (None, None, None)


# ── The statistics' summaries are not means (fluxit-218) ──

#: A slot's statistics as the statistics step writes them: each mean with its
#: summaries beside it, a summary before its mean here to rule out the order.
_ST_WITH_SUMMARIES = {
    "H2O_MIXING_RATIO@B_STD": 2.0e-4,
    "H2O_MIXING_RATIO@B": 0.0101,
    "H2O_MIXING_RATIO@B_MIN": 0.0095,
    "H2O_MIXING_RATIO@B_MAX": 0.0107,
    "H2O_MIXING_RATIO@B_COUNT": 600.0,
    "H2O_MIXING_RATIO@B_MISSING": 0.0,
    "CO2_MIXING_RATIO@B_COUNT": 600.0,
    "CO2_MIXING_RATIO@B": 4.1e-4,
    "CO2_MIXING_RATIO@B_STD": 3.0e-6,
    "CH4_MOLAR_DENSITY@C_MISSING": 12.0,
    "CH4_MOLAR_DENSITY@C": 8.0e-5,
}
#: The run's science variables (``leave_out.science_variables``): the store's
#: columns, so no summary is among them.
_RUN = ("H2O_MIXING_RATIO@B", "CO2_MIXING_RATIO@B", "CH4_MOLAR_DENSITY@C")


def test_no_primary_named_takes_the_mean_not_a_summary_listed_first():
    assert _select_h2o_stat(_ST_WITH_SUMMARIES, _RUN, None) == ("H2O_MIXING_RATIO@B", 0.0101, "MR")


def test_gas_means_are_collected_from_the_means_alone():
    """A summary read as a mean made an analyser ``B_STD`` whose "mean" was
    converted between forms: ``CO2_COUNT`` came out of the output as 594
    for 600 samples."""
    got = _collect_gas_stats(_ST_WITH_SUMMARIES, _RUN)
    assert set(got) == {("H2O", "B"), ("CO2", "B"), ("CH4", "C")}
    assert got[("H2O", "B")]["MR"] == 0.0101
    assert got[("H2O", "B")]["MF"] == 0.0101 / 1.0101
    assert got[("CO2", "B")]["MF"] == 4.1e-4 * (1.0 - 0.0101 / 1.0101)
    assert got[("CH4", "C")] == {"MD": 8.0e-5}


# ── Only the run's science variables are read (fluxit-219) ──

def test_a_mean_that_is_not_a_science_variable_of_the_run_is_not_read():
    """The statistics are looked up by the run's names, not walked: a gas
    mean in ``st`` that the run's list does not name (left out, say) is
    neither a gas mean nor the humidity."""
    run = ("CO2_MIXING_RATIO@B", "CH4_MOLAR_DENSITY@C")
    assert _select_h2o_stat(_ST_WITH_SUMMARIES, run, None) == (None, None, None)
    assert _select_h2o_stat(_ST_WITH_SUMMARIES, run, "B") == (None, None, None)
    got = _collect_gas_stats(_ST_WITH_SUMMARIES, run)
    assert set(got) == {("CO2", "B"), ("CH4", "C")}


def test_a_science_variable_the_slot_has_no_mean_for_is_skipped():
    """An instrument the record has but not this slot: its names are in the
    run's list and not in the slot's statistics."""
    run = _RUN + ("H2O_MOLE_FRACTION@D", "N2O_MOLE_FRACTION@D")
    assert _select_h2o_stat(_ST_WITH_SUMMARIES, run, "D") == ("H2O_MIXING_RATIO@B", 0.0101, "MR")
    assert set(_collect_gas_stats(_ST_WITH_SUMMARIES, run)) == {
        ("H2O", "B"), ("CO2", "B"), ("CH4", "C")}


def test_a_store_column_is_looked_up_under_the_names_the_raw_steps_give_it():
    """The statistics key a mean by its alias, and a closed path's molar
    density or mole fraction converted point by point reaches them under its
    converted name: those, and only those, are looked up."""
    assert _statistics_names(("CO2_MOLAR_DENSITY@B",)) == (
        "CO2_MD@B", "CO2_MOLAR_DENSITY@B", "CO2_MF@B", "CO2_MOLE_FRACTION@B",
        "CO2_MR@B", "CO2_MIXING_RATIO@B")
    assert _statistics_names(("H2O_MIXING_RATIO@B", "U@A", "T_SONIC@A", "PA@B")) == (
        "H2O_MR@B", "H2O_MIXING_RATIO@B")
    # The alias, as the statistics write it, and the converted name, as a
    # closed path's converted density reaches them.
    st = {"H2O_MR@B": 0.0101, "H2O_MR@B_STD": 2e-4, "CO2_MIXING_RATIO@B": 4.1e-4}
    run = ("H2O_MIXING_RATIO@B", "CO2_MOLAR_DENSITY@B")
    assert _select_h2o_stat(st, run, "B") == ("H2O_MR@B", 0.0101, "MR")
    assert _collect_gas_stats(st, run)[("CO2", "B")]["MR"] == 4.1e-4


def _driver_td(cfg: dict, **kw) -> dict:
    st = {"T_SONIC@A": 291.0, "PA@B": 97000.0, "H2O_MR@B": 0.011, "CO2_MR@B": 4.1e-4}
    res = SonicResults(anemometer_id="A", st=st)
    md = {"Site": {"elevation": "40"},
          "instrument.A": {"id": "sonic", "type": "anemometer", "model": "gill_hs"},
          "instrument.B": {"id": "irga", "type": "gas_analyzer", "model": "li7200"}}
    return thermodynamics_driver(cfg, md, res, primary_h2o_ga="B", **kw)[2].td


def test_the_driver_takes_the_runs_list_from_the_cfg_the_run_keeps_it_in():
    run = ("U@A", "W@A", "T_SONIC@A", "H2O_MIXING_RATIO@B", "CO2_MIXING_RATIO@B")
    from_cfg = _driver_td({RUN_SCIENCE_VARIABLES: run})
    given = _driver_td({}, science_variables=run)
    assert "CO2_MIXING_RATIO@B" in from_cfg and "H2O_MOLE_FRACTION@B" in from_cfg
    assert set(from_cfg) == set(given)
    assert _mag(from_cfg["E"], "Pa") == _mag(given["E"], "Pa")


def test_without_a_list_the_slot_has_no_gas_means():
    td = _driver_td({})
    assert not [k for k in td if "MIXING_RATIO" in k or "MOLE_FRACTION" in k], sorted(td)


def test_with_no_primary_the_list_order_decides_within_a_form():
    st = {"H2O_MIXING_RATIO@C": 0.0102, "H2O_MIXING_RATIO@B": 0.0101}
    assert _select_h2o_stat(st, ("H2O_MIXING_RATIO@B", "H2O_MIXING_RATIO@C"), None)[0] \
        == "H2O_MIXING_RATIO@B"
