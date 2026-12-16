"""A relative path in the project resolves against the project INI's folder.

DESIGN.md D13: `io.*` and `metadata.*` did so already; the five keys here
resolved against the working directory, so one project wrote its
intermediates to different places depending on where it was launched from.
One rule now, ``config.resolve_cfg_path``; a path found only at the working
directory is still used, with one warning per key, so an older project
keeps running.
"""
from __future__ import annotations

import logging
import pathlib

import pandas as pd
import pytest

from fluxit import config, output, reuse
from fluxit import r as run_r
from fluxit.config import resolve_cfg_path
from fluxit.steps.flux import spectral_corrections as sc


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project INI in ``tmp/proj`` and a working directory elsewhere."""
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "project.ini").write_text("[project]\nid = T\n", encoding="utf-8")
    cwd = tmp_path / "elsewhere"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(config, "_PATH_RULE_SAID", set())
    return proj, cwd


def _cfg(proj: pathlib.Path, **keys) -> dict:
    return {"project.id": "T", "__ini_path__": str(proj / "project.ini"), **keys}


def test_the_rule(project, caplog):
    proj, cwd = project
    cfg = _cfg(proj, k="out/x", a=str(cwd / "abs"))
    assert resolve_cfg_path(cfg, "k") == (proj / "out" / "x").resolve()      # relative: the INI's folder
    assert resolve_cfg_path(cfg, "a") == cwd / "abs"                          # absolute: as it is
    assert resolve_cfg_path(cfg, "unset") is None
    assert resolve_cfg_path(cfg, "unset", "./d") == (proj / "d").resolve()   # the default follows the rule
    assert resolve_cfg_path({"k": "out/x"}, "k") == pathlib.Path("out/x")           # no INI known: as written, as before


def test_a_path_found_only_at_the_working_directory_is_used_with_one_warning(project, caplog):
    proj, cwd = project
    (cwd / "legacy").mkdir()
    cfg = _cfg(proj, k="legacy")
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        assert resolve_cfg_path(cfg, "k") == (cwd / "legacy").resolve()
        assert resolve_cfg_path(cfg, "k") == (cwd / "legacy").resolve()
    said = [m for m in caplog.messages if "project INI's folder" in m]
    assert len(said) == 1 and "k = legacy" in said[0]
    (proj / "legacy").mkdir()                     # once it exists beside the project, that one wins
    assert resolve_cfg_path(cfg, "k") == (proj / "legacy").resolve()


def test_intermediate_dumps_land_beside_the_project(project):
    proj, cwd = project
    cfg = _cfg(proj, **{"output.taps": "after_despike_raw_data", "output.intermediate.dir": "out/inter",
                        "_slot_seconds": 1800})
    md = {"_slot_label_local": "20250101_0030"}
    output.dump_intermediate("after_despike_raw_data", cfg, md, pd.DataFrame({"a": [1.0, 2.0]}))
    assert list((proj / "out" / "inter").rglob("*.feather"))
    assert not (cwd / "out").exists()


def test_r_steps_find_their_script_and_tmp_dir_beside_the_project(project, monkeypatch):
    proj, cwd = project
    seen: list[list[str]] = []

    def fake_run(cmd, **kw):
        seen.append(cmd)
        pd.read_feather(cmd[cmd.index("--in") + 1]).to_feather(cmd[cmd.index("--out") + 1])

    monkeypatch.setattr(run_r.subprocess, "run", fake_run)
    cfg = _cfg(proj, **{"plugins.r.after_despike_raw_data": "s", "plugins.r.tmp.dir": "out/tmp",
                        "plugins.r.step.s.script": "scripts/s.R"})
    md = {"_slot_label_local": "20250101_0030", "_slot_minutes": 30}
    run_r.run_r_plugins("after_despike_raw_data", cfg, md, pd.DataFrame({"a": [1, 2]}), {})
    assert seen and seen[0][1] == str((proj / "scripts" / "s.R").resolve())
    assert seen[0][seen[0].index("--in") + 1].startswith(str((proj / "out" / "tmp").resolve()))
    assert not (cwd / "out").exists()


def test_the_assessment_file_is_read_beside_the_project(project):
    proj, _ = project
    cfg = _cfg(proj, **{"flux_computation.correct_spectral_attenuations.in_situ.assessment_file": "sa.json"})
    assert sc._resolve_assessment_path(cfg) == str((proj / "sa.json").resolve())


def test_the_prior_results_folder_is_looked_for_beside_the_project(project):
    proj, _ = project
    cfg = _cfg(proj, **{"reuse.prior_results_folder": "prior"})
    assert reuse.read_root(cfg, None) == (proj / "prior").resolve()
