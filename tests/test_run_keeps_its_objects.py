"""Each run keeps a fixed copy of every saved assessment it used beside its
output, and its output names them (fluxit-170, DESIGN.md D33).

On the planar-fit site of ``test_planar_fit_e2e`` (six half-hours, a tilt
the planes take out): a run fits its own planes or uses the station's
``default`` or a user's, and ``<output>.objects/`` holds the copy and
``objects.json``, read back through ``assess_api.run_objects``,
``list_run`` and ``load_run``.
"""

from __future__ import annotations

import re

from test_planar_fit_e2e import site as site  # noqa: PLC0414

from fluxit import assess_api
from fluxit.store import Store, run_objects_dir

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


def _set_planar_fit(site, lines: str, *, drop_min_slots: bool = False) -> None:
    text = _ini(site).read_text(encoding="utf-8")
    if drop_min_slots:
        text = text.replace("min_slots = 3\n", "")
    _ini(site).write_text(text.replace(_PF, _PF + lines), encoding="utf-8")


def _of_kind(doc: dict, kind: str) -> list[dict]:
    """The run's objects of ``kind``. A project that names no time-lag
    method runs ``optimized`` (fluxit-176), so every run here also uses a
    time-lag assessment, the station's ``default``."""
    return [o for o in doc["objects"] if o["kind"] == kind]


def _files(folder) -> dict:
    return {p: p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def _onboarded(site) -> None:
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")


def test_a_run_keeps_a_copy_of_the_planes_it_fitted_and_the_copy_reloads_equal(site):
    _onboarded(site)
    out = _output_to(site, "first")
    site["cli"]("process")

    doc = assess_api.run_objects(out)
    assert doc["output"] == out.name
    (obj,) = _of_kind(doc, "planar_fit")
    assert obj["kind"] == "planar_fit" and obj["made_by"] == "run"
    assert obj["name"] == obj["run"] == doc["run"] and obj["name"].startswith("run-")
    assert obj["slot_seconds"] == 1800 and obj["reduction"] and obj["made"]
    assert obj["settings"]["raw.correct_anemometer_tilt.planar_fit.min_slots"] == "3"
    assert obj["source"] == str(Store(site["store"]).planar_fit_path_for(1800, obj["name"]))
    (lag,) = _of_kind(doc, "timelag")
    assert (lag["name"], lag["made_by"]) == ("default", "onboarding")

    kept = assess_api.load_run(out, "planar_fit")
    station = assess_api.load_saved(site["store"], 1800, obj["name"], "planar_fit")
    assert kept.path != station.path and kept.path.is_relative_to(run_objects_dir(out))
    assert kept.path.read_bytes() == station.path.read_bytes()
    assert (kept.document, kept.settings, kept.made, kept.reduction) == \
        (station.document, station.settings, station.made, station.reduction)
    assert (kept.name, kept.made_by, kept.run, kept.current) == (obj["name"], "run", obj["name"], True)

    listed = {s.name: s for s in assess_api.list_run(out)}[obj["name"]]
    assert (listed.name, listed.made_by, listed.slot_seconds) == (obj["name"], "run", 1800)
    assert set(listed.kinds) == {"planar_fit"}


def test_a_second_run_with_other_settings_leaves_the_first_runs_objects_untouched(site):
    _onboarded(site)
    out1 = _output_to(site, "first")
    site["cli"]("process")
    (obj1,) = _of_kind(assess_api.run_objects(out1), "planar_fit")
    station1 = Store(site["store"]).named_assessment_dir(1800, obj1["name"])
    default = Store(site["store"]).named_assessment_dir(1800, "default")
    before = {**_files(station1), **_files(run_objects_dir(out1)), **_files(default)}

    _set_planar_fit(site, "max_abs_w = 0.5\n")
    out2 = _output_to(site, "second")
    site["cli"]("process")

    (obj2,) = _of_kind(assess_api.run_objects(out2), "planar_fit")
    assert obj2["made_by"] == "run" and obj2["name"] != obj1["name"]
    assert {p: p.read_bytes() for p in before} == before, \
        "a second run writes over neither the first run's object, its copy, nor the default"
    assert assess_api.load_run(out2, "planar_fit").document["config"]["max_abs_w"] == 0.5
    assert assess_api.load_run(out1, "planar_fit").document["config"]["max_abs_w"] != 0.5


def test_a_run_copies_a_users_assessment_it_names_and_the_copy_outlives_it(site):
    _onboarded(site)
    site["cli"]("assess", "planar-fit", "--name", "planes")
    _set_planar_fit(site, "assessment = planes\n")
    out = _output_to(site, "named")
    site["cli"]("process")

    doc = assess_api.run_objects(out)
    assert doc["run"] is None, "a run that fitted nothing has no name of its own"
    (obj,) = _of_kind(doc, "planar_fit")
    assert (obj["name"], obj["made_by"], obj["run"]) == ("planes", "user", None)
    station = Store(site["store"]).planar_fit_path_for(1800, "planes")
    original = station.read_bytes()

    assess_api.delete(site["store"], 1800, "planes")
    assert not station.exists()
    kept = assess_api.load_run(out, "planar_fit")
    assert kept.path.read_bytes() == original and kept.made_by == "user"


def test_a_run_that_uses_the_default_copies_it_as_made_at_onboarding(site):
    _onboarded(site)
    _set_planar_fit(site, "", drop_min_slots=True)
    out = _output_to(site, "default")
    site["cli"]("process")

    (obj,) = _of_kind(assess_api.run_objects(out), "planar_fit")
    assert (obj["name"], obj["made_by"], obj["run"]) == ("default", "onboarding", None)
    assert [s.name for s in assess_api.list(site["store"], 1800)] == ["default"], \
        "a run the default serves fits nothing"
    assert assess_api.load_run(out, "planar_fit").path.read_bytes() == \
        Store(site["store"]).planar_fit_path_for(1800).read_bytes()


def test_a_run_that_used_no_assessment_says_so_in_words(site, tmp_path):
    out = tmp_path / "nothing" / "fluxit__PF__output.csv"
    try:
        assess_api.run_objects(out)
    except FileNotFoundError as exc:
        assert "kept no saved assessments" in str(exc)
    else:
        raise AssertionError("a run without objects must say so")
