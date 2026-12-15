"""What ``fluxit run`` decides about the store, before doing anything.

A configured store is used for any method. GHG archives force the store
even when none is configured, because streaming cannot open an archive:
US-Jo3 without ``store_dir`` used to write 884 error rows ("Expected 1
fields") and no explanation. Onboarding from ``run`` is incremental, so
it is planned whenever a store is in play and skipped only on
``io.onboard = false``.
"""
from __future__ import annotations

from types import SimpleNamespace

from fluxit.run import plan_store_use, raw_input_is_ghg


def _cfg(**kw):
    base = {"project.file_name_template": "yyyymmdd_HHMM_site.csv"}
    base.update(kw)
    return base


def _sys(tmp_path):
    return SimpleNamespace(input_dir=tmp_path)


# ── recognising GHG input ─────────────────────────────────────────────

def test_the_template_says_ghg(tmp_path):
    assert raw_input_is_ghg({"project.file_name_template": "yyyy-mm-ddTHHMMSS_smart3.ghg"}, _sys(tmp_path))
    assert not raw_input_is_ghg({"project.file_name_template": "yyyymmdd_HHMM.csv"}, _sys(tmp_path))


def test_without_a_template_the_folder_is_looked_at(tmp_path):
    (tmp_path / "2021-11-14T000000_smart3.ghg").write_bytes(b"PK")
    assert raw_input_is_ghg({}, _sys(tmp_path))
    other = tmp_path / "text"
    other.mkdir()
    (other / "20211114_0000.csv").write_text("1,2\n")
    assert not raw_input_is_ghg({}, SimpleNamespace(input_dir=other))


# ── the plan ──────────────────────────────────────────────────────────

def test_ghg_forces_the_store_and_onboards_on_run(tmp_path):
    plan = plan_store_use(_cfg(**{"project.file_name_template": "yyyy-mm-ddTHHMM??_smart3.ghg"}),
                          _sys(tmp_path), "run")
    assert plan.ghg and plan.configured and plan.needs_store and plan.onboard_now


def test_text_input_without_a_store_streams(tmp_path):
    plan = plan_store_use(_cfg(), _sys(tmp_path), "run")
    assert not plan.configured and not plan.needs_store and not plan.onboard_now and not plan.ghg


def test_a_configured_store_is_used_and_onboarded_for_any_method(tmp_path):
    plan = plan_store_use(_cfg(**{"io.store_dir": str(tmp_path / "s.fluxit")}), _sys(tmp_path), "run")
    assert plan.configured and plan.onboard_now
    assert not plan.needs_store, "nothing requires it; it is used because it was asked for"


def test_onboard_false_is_the_only_opt_out(tmp_path):
    cfg = _cfg(**{"io.store_dir": str(tmp_path / "s.fluxit"), "io.onboard": "false"})
    assert not plan_store_use(cfg, _sys(tmp_path), "run").onboard_now
    cfg["io.onboard"] = "true"
    assert plan_store_use(cfg, _sys(tmp_path), "run").onboard_now


def test_only_run_onboards(tmp_path):
    cfg = _cfg(**{"project.file_name_template": "x.ghg"})
    for command in ("process", "onboard", "reduce", "assess"):
        assert not plan_store_use(cfg, _sys(tmp_path), command).onboard_now


def test_store_requiring_methods_still_need_it(tmp_path):
    assert plan_store_use(_cfg(**{"raw.correct_anemometer_tilt": "planar_fit"}), _sys(tmp_path), "run").needs_store
    assert plan_store_use(_cfg(**{"flux_computation.correct_spectral_attenuations": "in_situ"}),
                          _sys(tmp_path), "run").needs_store
