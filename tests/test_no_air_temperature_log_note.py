"""fluxit-177: a run without an air temperature says so in its log, once.

Where no slot has an air temperature thermodynamics and the classing RH
take the sonic's, quietly; the reduction and the process run each say it in
one line, with how many of how many slots where only some did.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from fluxit import run as fluxit_run
from fluxit.steps.flux.thermodynamics import (
    NO_AIR_TEMPERATURE_NOTE,
    air_temperature_note,
)

PARTIAL = ("no air temperature in 2 of 4 half-hours: "
           "the sonic's is used for RH and density")


def test_no_slot_with_an_air_temperature_is_the_line_alone():
    assert air_temperature_note(["sonic"] * 5) == NO_AIR_TEMPERATURE_NOTE
    assert NO_AIR_TEMPERATURE_NOTE == ("no air temperature: "
                                       "the sonic's is used for RH and density")


def test_every_air_temperature_implausible_is_the_line_alone():
    sources = ["sonic:ec_day_far", "sonic:biomet_implausible", "sonic"]
    assert air_temperature_note(sources) == NO_AIR_TEMPERATURE_NOTE


def test_some_slots_fall_back_how_many_of_how_many():
    sources = ["biomet", "sonic", "ec:day_follows", "sonic:ec_implausible"]
    assert air_temperature_note(sources) == PARTIAL


def test_slots_without_a_source_are_not_counted():
    sources = ["ec", "", None, np.nan, "sonic", "biomet", "sonic:ec_implausible"]
    assert air_temperature_note(sources) == PARTIAL


def test_another_averaging_period_is_named():
    assert air_temperature_note(["ec", "sonic"], 60) == (
        "no air temperature in 1 of 2 60-minute slots: "
        "the sonic's is used for RH and density")


def test_an_air_temperature_everywhere_or_no_source_says_nothing():
    assert air_temperature_note(["biomet", "ec", "ec:day_close"]) is None
    assert air_temperature_note(["", None]) is None
    assert air_temperature_note([]) is None


class _Store:
    def __init__(self, root):
        self.root = root

    def reduction_dir_for(self, seconds):
        return self.root / str(int(seconds))


def _reduced(tmp_path, sources) -> _Store:
    store = _Store(tmp_path)
    folder = store.reduction_dir_for(1800)
    folder.mkdir(parents=True)
    pd.DataFrame({"rh_ec_ta_source": sources}).to_parquet(folder / "summary.parquet")
    return store


def _notes(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "no air temperature" in r.getMessage()]


def test_the_reduction_says_it_once_where_no_slot_has_an_air_temperature(tmp_path, caplog):
    store = _reduced(tmp_path, ["sonic"] * 3 + [""])
    with caplog.at_level(logging.INFO, logger=fluxit_run.logger.name):
        fluxit_run._log_reduction_air_temperature(store, {"time.slot_minutes": 30})
    assert _notes(caplog) == [NO_AIR_TEMPERATURE_NOTE]


def test_the_reduction_counts_the_slots_that_fell_back(tmp_path, caplog):
    store = _reduced(tmp_path, ["biomet", "sonic", "ec", "sonic:biomet_implausible", ""])
    with caplog.at_level(logging.INFO, logger=fluxit_run.logger.name):
        fluxit_run._log_reduction_air_temperature(store, {"time.slot_minutes": 30})
    assert _notes(caplog) == [PARTIAL]


def test_the_reduction_with_an_air_temperature_says_nothing(tmp_path, caplog):
    store = _reduced(tmp_path, ["biomet", "ec"])
    with caplog.at_level(logging.INFO, logger=fluxit_run.logger.name):
        fluxit_run._log_reduction_air_temperature(store, {"time.slot_minutes": 30})
    assert _notes(caplog) == []
