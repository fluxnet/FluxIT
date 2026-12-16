"""A real assessment through real runs: the default serves when it can.

`tests/test_assessment_rerun.py` builds the recorded settings by hand, so it
cannot see a drift between what an assessment writes into its ``config``
and what ``run._assessment_rerun`` compares. This runs the time-lag
assessment through the real ``process`` command on the synthetic site of
`test_planar_fit_e2e.py`, spies on the assessment entry point, and asserts
that a project at the defaults reads onboarding's default without calling
it, while a changed setting fits the run's own, kept as a new ``run-...``
assessment beside a default left byte for byte as it was (fluxit-170). The
classes stay unresolved on six synthetic slots; the assessment still writes
its file with its ``config``, which is all the rerun check reads.
"""
from __future__ import annotations

import json
import sys

import pytest
from test_planar_fit_e2e import (  # tests/ is on sys.path, the repo root is not
    _DIRECTIONS,
    _MD,
    _slot_csv,
)

from fluxit import run as fluxit_run
from fluxit.store import MADE_BY_RUN, Store, saved_assessments


@pytest.fixture
def site(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    store_dir = tmp_path / "store"
    ini = tmp_path / "project.ini"
    ini.write_text(
        "[project]\nid = TL\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
        f"store_dir = {store_dir}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[raw]\ncompensate_timelag = optimized\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    for i, stamp in enumerate(("20250101_0000", "20250101_0030",
                               "20250101_0100", "20250101_0130",
                               "20250101_0200", "20250101_0230")):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, speed=1.5 + 0.5 * i,
                  direction_deg=_DIRECTIONS[i])

    def cli(*argv):
        monkeypatch.setattr(sys, "argv",
                            ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()

    return {"tmp": tmp_path, "store": store_dir, "out": out, "cli": cli, "ini": ini}


def _run_objects(store_dir) -> list:
    """What runs fitted and kept (fluxit-170), oldest name first."""
    return [s for s in saved_assessments(Store.open(store_dir), 1800)
            if s.made_by == MADE_BY_RUN]


def test_the_default_serves_the_defaults_and_other_settings_fit_one_run_object(
        site, monkeypatch):
    calls: list[int] = []
    real = fluxit_run._assess_timelag_command

    def spy(cfg, syscfg):
        calls.append(1)
        return real(cfg, syscfg)

    monkeypatch.setattr(fluxit_run, "_assess_timelag_command", spy)

    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    # Onboarding left the station's default time-lag assessment, at the
    # default settings (fluxit-164): a project at the defaults reads it.
    site["cli"]("process")
    assert calls == [], "the onboarding default serves a project at the defaults"

    site["cli"]("process")
    assert calls == [], "unchanged settings must not recompute the assessment"
    default = Store.open(site["store"]).timelag_path_for(1800)
    first = default.read_bytes()
    assert _run_objects(site["store"]) == []

    # Another setting: the default does not serve, so the run fits its own and
    # keeps it as a new assessment of its own; the default is never written over.
    ini = site["ini"]
    ini.write_text(ini.read_text(encoding="utf-8")
                   + "\n[raw.compensate_timelag.optimized]\nhigh_pct = 85\n",
                   encoding="utf-8")
    site["cli"]("process")
    assert calls == [1], "a changed setting must recompute the assessment"
    assert default.read_bytes() == first
    (one,) = _run_objects(site["store"])
    assert one.name.startswith("run-") and one.run == one.name
    path = one.kinds["timelag"]["file"]
    assert json.loads(path.read_text(encoding="utf-8"))["config"]["high_pct"] == 85.0
    kept = path.read_bytes()

    # The next run is identical: it uses that object and fits nothing
    # (fluxit-178); nothing is written over.
    site["cli"]("process")
    assert calls == [1]
    assert default.read_bytes() == first and path.read_bytes() == kept
    assert [s.name for s in _run_objects(site["store"])] == [one.name]


def _transfer_functions(path) -> dict:
    """The transfer functions a saved spectral assessment holds."""
    from fluxit.steps.flux.spectral_assessment_io import read_assessment
    return read_assessment(path).tf_params


def test_each_run_fits_its_spectral_assessment_on_the_reduction_the_store_holds(
        site, monkeypatch):
    """The spectral assessment is a fit to the stored spectra. Six noise
    slots give onboarding's default no transfer function
    (tests/test_default_assessments.py), and it is not made with these
    settings, so each run fits its own and keeps it as a new assessment (fluxit-170).
    ``run`` reduces first: after a re-reduction under a new recipe its fit
    reads the spectra the store now holds, and the earlier run's fit stays
    as it was made. Since fluxit-111 no project key changes the spectra:
    the recipe is the one trigger."""
    import fluxit.reduce as reduce_mod

    calls: list[int] = []
    real = fluxit_run._assess_command

    def spy(cfg, syscfg):
        calls.append(1)
        return real(cfg, syscfg)

    monkeypatch.setattr(fluxit_run, "_assess_command", spy)
    ini = site["ini"]
    # Six slots of noise carry no flux to speak of; the selection thresholds
    # that keep a real site's quiet intervals out of the ensembles would
    # reject every one of them, and a species with no accepted slot gets no
    # fit (fluxit-205). The selection is not what is under
    # test here: its diagnostic mode takes every finite interval. Noise keeps
    # no cospectral sign either: power spectra (the default is the cospectra
    # since fluxit-189).
    ini.write_text(ini.read_text(encoding="utf-8")
                   + "\n[flux_computation]\ncorrect_spectral_attenuations = in_situ\n"
                   "\n[flux_computation.correct_spectral_attenuations.in_situ]\n"
                   "skip_qc = true\ntf_source = psa\n",
                   encoding="utf-8")

    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    store = Store.open(site["store"])
    # Onboarding's default is saved holding no transfer function: its default
    # selection accepts none of the six noise slots, and a gas with no
    # accepted slot gets no fit (fluxit-205). It does not serve these settings.
    default_path = store.spectral_assessment_path(1800)
    assert not _transfer_functions(default_path)
    default_bytes = default_path.read_bytes()
    site["cli"]("process")
    assert calls == [1], "the first process must run the assessment"
    (first,) = _run_objects(site["store"])
    first_path = first.kinds["spectral"]["file"]
    doc = json.loads(first_path.read_text(encoding="utf-8"))
    assert doc["reduction"] == store.manifest.reduction_for(1800).signature
    assert "spectral" not in doc["reduction"]
    kept = first_path.read_bytes()
    assert default_path.read_bytes() == default_bytes, "a process never writes the default"

    monkeypatch.setattr(reduce_mod, "REDUCTION_RECIPE_VERSION",
                        reduce_mod.REDUCTION_RECIPE_VERSION + 1000)
    site["cli"]("run")
    assert calls == [1, 1], "run re-reduced the store and fits its own assessment"
    store = Store.open(site["store"])
    signature = store.manifest.reduction_for(1800).signature
    assert signature["recipe"] == reduce_mod.REDUCTION_RECIPE_VERSION
    (second,) = [s for s in _run_objects(site["store"]) if s.name != first.name]
    doc = json.loads(second.kinds["spectral"]["file"].read_text(encoding="utf-8"))
    assert doc["reduction"] == signature, \
        "the assessment the fluxes read is a fit to the spectra the store holds"
    assert first_path.read_bytes() == kept, "the earlier run's fit is never written over"
    # The run's reduce refitted onboarding's default under the new recipe; it
    # still holds no transfer function.
    assert not _transfer_functions(store.spectral_assessment_path(1800))
    assert list((site["out"]).glob("*.csv")), "the run wrote its output"
