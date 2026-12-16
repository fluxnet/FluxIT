"""A run that would fit an object an earlier run already fitted -- the same
kind, settings, configuration, reduction and objects before it -- uses that
one and fits nothing; run objects can be deleted and a run's copy outlives
them (fluxit-178, DESIGN.md D33).

On the planar-fit site of ``test_planar_fit_e2e`` (six half-hours): the
project's ``min_slots`` keeps the station's ``default`` from serving it, so
the first run fits its own planes.
"""

from __future__ import annotations

import logging
import re

import pytest
from test_planar_fit_e2e import _slot_csv
from test_planar_fit_e2e import site as site  # noqa: PLC0414

from fluxit import assess_api
from fluxit.store import (
    Store,
    read_assessment_record,
    run_objects_dir,
    saved_assessments,
)

_PF = "[raw.correct_anemometer_tilt.planar_fit]\n"


def _ini(site):
    return site["tmp"] / "project.ini"


def _output_to(site, name: str):
    """Point the project's output at a folder of its own; the output file."""
    out = site["tmp"] / name
    out.mkdir()
    text = re.sub(r"output_dir = [^\n]*\n", lambda _m: f"output_dir = {out}\n",
                  _ini(site).read_text(encoding="utf-8"))
    _ini(site).write_text(text, encoding="utf-8")
    return out / "fluxit__PF__output.csv"


def _planes(out) -> dict:
    (obj,) = [o for o in assess_api.run_objects(out)["objects"] if o["kind"] == "planar_fit"]
    return obj


def _run_objects(site) -> list[str]:
    return [s.name for s in saved_assessments(Store.open(site["store"]), 1800)
            if s.made_by == "run"]


def _process(site, name: str):
    out = _output_to(site, name)
    site["cli"]("process")
    return out


@pytest.fixture
def onboarded(site):
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    return site


def test_two_identical_runs_keep_one_object_and_the_second_fits_nothing(onboarded, caplog):
    site = onboarded
    out1 = _process(site, "first")
    (name,) = _run_objects(site)
    record = read_assessment_record(Store(site["store"]).named_assessment_dir(1800, name))
    identity = record["kinds"]["planar_fit"]["identity"]
    assert set(identity) == {"kind", "slot_seconds", "settings", "config", "reduction", "uses"}
    assert (identity["kind"], identity["slot_seconds"]) == ("planar_fit", 1800)
    fitted = Store(site["store"]).planar_fit_path_for(1800, name).read_bytes()

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="fluxit"):
        out2 = _process(site, "second")
    assert _run_objects(site) == [name], "an identical run keeps no second object"
    assert Store(site["store"]).planar_fit_path_for(1800, name).read_bytes() == fitted
    obj1, obj2 = _planes(out1), _planes(out2)
    assert obj2["name"] == obj1["name"] == name and obj2["made_by"] == "run"
    assert obj2["run"] == name, "the object names the run that fitted it"
    assert assess_api.run_objects(out2)["run"] is None, "the second run fitted nothing"
    said = [r.getMessage() for r in caplog.records if "fitting nothing" in r.getMessage()]
    assert said and name in said[0] and "planar-fit" in said[0]
    assert not any("planar-fit step fits its own" in r.getMessage() for r in caplog.records)
    assert assess_api.load_run(out2, "planar_fit").path.read_bytes() == fitted


def test_a_changed_setting_makes_a_new_object(onboarded):
    site = onboarded
    _process(site, "first")
    (first,) = _run_objects(site)
    _ini(site).write_text(_ini(site).read_text(encoding="utf-8").replace(
        _PF, _PF + "max_abs_w = 0.5\n"), encoding="utf-8")
    out = _process(site, "second")
    assert len(_run_objects(site)) == 2
    assert _planes(out)["name"] != first


def test_where_the_output_goes_is_not_a_setting_of_the_object(onboarded):
    """The output folder changes between the runs above: it is ``[io]``,
    which the settings record leaves out, so it does not part them."""
    site = onboarded
    _process(site, "first")
    _process(site, "second")
    _process(site, "third")
    assert len(_run_objects(site)) == 1


def test_a_reduction_with_new_data_makes_a_new_object(onboarded):
    site = onboarded
    _process(site, "first")
    (first,) = _run_objects(site)
    raw = site["tmp"] / "raw"
    _slot_csv(raw / "20250101_0300_test.csv", seed=7, speed=2.0, direction_deg=0.0)
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    out = _process(site, "second")
    assert len(_run_objects(site)) == 2
    assert _planes(out)["name"] != first


def test_a_reduce_that_redoes_nothing_leaves_the_object_reusable(onboarded):
    site = onboarded
    _process(site, "first")
    site["cli"]("reduce")
    _process(site, "second")
    assert len(_run_objects(site)) == 1


def test_a_deleted_run_object_still_loads_from_the_runs_copy_and_the_next_run_fits_again(onboarded):
    site = onboarded
    out1 = _process(site, "first")
    (name,) = _run_objects(site)
    station = Store(site["store"]).planar_fit_path_for(1800, name)
    original = station.read_bytes()
    copies = {p: p.read_bytes() for p in run_objects_dir(out1).rglob("*") if p.is_file()}

    assess_api.delete(site["store"], 1800, name)
    assert not station.parent.exists()
    assert {p: p.read_bytes() for p in copies} == copies, "a delete leaves the run's copies"
    kept = assess_api.load_run(out1, "planar_fit")
    assert kept.path.read_bytes() == original and kept.made_by == "run"

    out2 = _process(site, "second")
    (again,) = _run_objects(site)
    assert _planes(out2)["name"] == again == assess_api.run_objects(out2)["run"], \
        "with the object gone, the next run fits its own again"
    assert assess_api.load_run(out1, "planar_fit").path.read_bytes() == original


def test_the_default_is_not_deleted_and_a_run_object_is_deleted_one_kind_at_a_time(onboarded):
    site = onboarded
    _process(site, "first")
    (name,) = _run_objects(site)
    with pytest.raises(ValueError, match="only one the user saved or a run fitted"):
        assess_api.delete(site["store"], 1800, "default")
    assert Store(site["store"]).planar_fit_path_for(1800).is_file()
    assess_api.delete(site["store"], 1800, name, assess_api.PLANAR_FIT)
    assert name not in _run_objects(site)
