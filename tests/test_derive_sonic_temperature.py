"""The sonic temperature derived from the speed of sound (DESIGN.md D14).

A sonic that logs the speed of sound and no temperature gets
``T_SONIC = SOS^2 / 403`` K from the first raw step, EddyPro's conversion on
read (``src_common/define_all_var_set.f90:103``); a sonic that logs both keeps
the logged temperature; the slot says which it had in ``T_SONIC_SOURCE``; and
the output schema lists the derived column, or the writer would drop it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit import run as fluxit_run
from fluxit.aggregates import SonicResults
from fluxit.columns import is_instrumental_column, is_science_column
from fluxit.constants import SOS_TO_T_SONIC
from fluxit.recipe import REDUCTION_RECIPE
from fluxit.steps.raw.derive_sonic_temperature import (
    SOURCE_DERIVED,
    SOURCE_LOGGED,
    derive_sonic_temperature_driver,
)
from fluxit.steps.raw.pipeline import RAW_PIPELINE, RAW_PIPELINE_VERSION
from fluxit.variables_taxonomy import get_var_type


def _frame(sos=None, t_sonic=None, n=6, unit="m/s"):
    d = pd.DataFrame({"U@A": np.full(n, 2.0), "V@A": np.zeros(n), "W@A": np.zeros(n)})
    units = {"U@A": "m/s", "V@A": "m/s", "W@A": "m/s"}
    if sos is not None:
        d["SOS@A"] = sos
        units["SOS@A"] = unit
    if t_sonic is not None:
        d["T_SONIC@A"] = t_sonic
        units["T_SONIC@A"] = "K"
    d.attrs["sa_handle"] = "A"
    d.attrs["_sonic_cols"] = {b: f"{b}@A" for b in ("U", "V", "W", "T_SONIC", "SOS") if f"{b}@A" in d}
    d.attrs["_units_current"] = units
    d.attrs["_stat_cols"] = list(d.columns)
    d.attrs["vid_type_map"] = {c: "anemometer" for c in ("U@A", "V@A", "W@A")}
    d.attrs["vid_inst_map"] = {c: "A" for c in d.columns}
    d.attrs["_alias_map"] = {}
    return d


def test_the_constant_is_eddypros_and_343_metres_per_second_is_291_9_kelvin():
    assert SOS_TO_T_SONIC == 403.0
    d = _frame(sos=343.0)
    _, _, d, res = derive_sonic_temperature_driver({}, {}, d, SonicResults(anemometer_id="A"))
    assert "T_SONIC@A" in d.columns
    assert d["T_SONIC@A"].iloc[0] == pytest.approx(343.0 ** 2 / 403.0)
    assert d["T_SONIC@A"].iloc[0] == pytest.approx(291.9, abs=0.05)
    assert res.raw["T_SONIC_SOURCE"] == SOURCE_DERIVED
    # registered where a logged column would be
    assert d.attrs["_sonic_cols"]["T_SONIC"] == "T_SONIC@A"
    assert d.attrs["_units_current"]["T_SONIC@A"] == "K"
    assert "T_SONIC@A" in d.attrs["_stat_cols"]
    assert d.attrs["vid_type_map"]["T_SONIC@A"] == "anemometer"
    assert d.attrs["vid_inst_map"]["T_SONIC@A"] == "A"


def test_a_logged_temperature_wins_and_the_speed_of_sound_stays_auxiliary():
    d = _frame(sos=343.0, t_sonic=290.0)
    _, _, d, res = derive_sonic_temperature_driver({}, {}, d, SonicResults(anemometer_id="A"))
    assert (d["T_SONIC@A"] == 290.0).all()
    assert res.raw["T_SONIC_SOURCE"] == SOURCE_LOGGED
    assert is_instrumental_column("SOS@A") and not is_science_column("SOS@A")
    assert is_science_column("T_SONIC@A")


def test_an_all_missing_logged_column_is_no_logged_temperature():
    """A store's daily parquet carries the union of its files' columns: a
    speed-of-sound archive read from the store comes with an all-missing
    T_SONIC@A beside it, which is not a logged temperature."""
    d = _frame(sos=343.0, t_sonic=np.nan)
    _, _, d, res = derive_sonic_temperature_driver({}, {}, d, SonicResults(anemometer_id="A"))
    assert d["T_SONIC@A"].iloc[0] == pytest.approx(343.0 ** 2 / 403.0)
    assert res.raw["T_SONIC_SOURCE"] == SOURCE_DERIVED
    d = _frame(sos=np.nan, t_sonic=np.nan)            # neither has a value: nothing to say
    _, _, d, res = derive_sonic_temperature_driver({}, {}, d, SonicResults(anemometer_id="A"))
    assert "T_SONIC_SOURCE" not in res.raw and d["T_SONIC@A"].isna().all()


def test_without_a_speed_of_sound_nothing_is_derived_and_nothing_is_said():
    d = _frame()
    _, _, d, res = derive_sonic_temperature_driver({}, {}, d, SonicResults(anemometer_id="A"))
    assert "T_SONIC@A" not in d.columns and "T_SONIC_SOURCE" not in res.raw


def test_none_switches_the_derivation_off_and_a_missing_value_stays_missing():
    d = _frame(sos=343.0)
    _, _, d, res = derive_sonic_temperature_driver({"raw.derive_sonic_temperature": "none"}, {}, d,
                                                   SonicResults(anemometer_id="A"))
    assert "T_SONIC@A" not in d.columns and "T_SONIC_SOURCE" not in res.raw
    d = _frame(sos=np.array([343.0, np.nan, 340.0, 343.0, 343.0, 343.0]))
    _, _, d, _ = derive_sonic_temperature_driver({}, {}, d, SonicResults(anemometer_id="A"))
    assert np.isnan(d["T_SONIC@A"].iloc[1]) and d["T_SONIC@A"].iloc[2] == pytest.approx(340.0 ** 2 / 403.0)


def test_a_speed_of_sound_in_other_units_is_taken_to_metres_per_second_first():
    d = _frame(sos=34300.0, unit="cm/s")
    _, _, d, _ = derive_sonic_temperature_driver({}, {}, d, SonicResults(anemometer_id="A"))
    assert d["T_SONIC@A"].iloc[0] == pytest.approx(343.0 ** 2 / 403.0)
    assert get_var_type("SOS") == "velocity"      # onboarding canonicalises it to m/s


def test_the_step_is_first_in_both_pipelines_and_the_versions_moved():
    assert RAW_PIPELINE[0].name == "derive_sonic_temperature" and RAW_PIPELINE[0].omitted is None
    assert RAW_PIPELINE_VERSION >= 2
    assert REDUCTION_RECIPE["raw.derive_sonic_temperature"] == "auto"


def test_the_output_schema_lists_the_derived_temperature_and_its_source():
    sos_only = {"flat": {}, "profiles": {"profile.p": {"columns": "U@A, V@A, W@A, SOS@A",
                                                        "expected_cols": "4"}}}
    keys = fluxit_run._output_schema_for_view({}, sos_only)
    assert "T_SONIC" in keys and "T_SONIC_SIGMA" in keys and "T_SONIC_SOURCE" in keys
    assert "SOS" in keys                    # the auxiliary median
    logged = {"flat": {}, "profiles": {"profile.p": {"columns": "U@A, V@A, W@A, T_SONIC@A",
                                                     "expected_cols": "4"}}}
    assert "T_SONIC_SOURCE" in fluxit_run._output_schema_for_view({}, logged)
    out = fluxit_run._rename_metric_keys({"T_SONIC_SOURCE": "derived_sos"}, {})
    assert out.get("T_SONIC_SOURCE") == "derived_sos"
