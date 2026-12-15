from pathlib import Path

import pandas as pd
import pytest

from fluxit import run as fluxit_run


def test_run_single_r_step_writes_output(monkeypatch, tmp_path):
    in_feather = tmp_path / "in.feather"
    out_feather = tmp_path / "out.feather"
    stderr_txt = tmp_path / "stderr.txt"

    df = pd.DataFrame({"a": [1, 2]})
    df.to_feather(in_feather)

    def fake_run(cmd, capture_output, text, timeout, check):
        # simulate R writing an output feather
        pd.read_feather(in_feather).to_feather(out_feather)
        return None

    monkeypatch.setattr(fluxit_run.subprocess, "run", fake_run)

    cfg = {"plugins.r.step.step1.script": "fake.R"}
    fluxit_run._run_single_r_step("step1", cfg, {"meta": "x"}, in_feather, out_feather, stderr_txt, timeout=1)
    assert out_feather.exists()
    assert not stderr_txt.exists()


def test_run_r_steps_success_and_cleanup(monkeypatch, tmp_path):
    df = pd.DataFrame({"a": [1, 2]})

    calls = []

    def fake_run_single(step_name, cfg, md, in_feather, out_feather, stderr_txt, timeout):
        calls.append(step_name)
        pd.read_feather(in_feather).assign(a=lambda x: x.a + 1).to_feather(out_feather)

    monkeypatch.setattr(fluxit_run.run_r, "_run_single_r_step", fake_run_single)

    cfg = {
        "project.id": "T",
        "plugins.r.after_run_qc_tests_post_timelag": "s1",
        "plugins.r.tmp.dir": str(tmp_path / "tmp"),
        "plugins.r.keep_intermediates": "false",
    }
    md = {"_slot_utc_label": "20250101_0000Z", "_slot_minutes": 30}

    cfg2, md2, out_df, res = fluxit_run.run_r_plugins("after_run_qc_tests_post_timelag", cfg, md, df, {})
    assert calls == ["s1"]
    assert list(out_df["a"]) == [2, 3]

    base_dir = Path(cfg["plugins.r.tmp.dir"]) / "T" / "after_run_qc_tests_post_timelag" / "2025" / "01" / "01"
    assert not list(base_dir.glob("*_out__*.feather"))


def test_run_r_steps_skip_policy(monkeypatch, tmp_path):
    df = pd.DataFrame({"a": [1, 2]})

    def fake_run_single(step_name, cfg, md, in_feather, out_feather, stderr_txt, timeout):
        raise RuntimeError("boom")

    monkeypatch.setattr(fluxit_run.run_r, "_run_single_r_step", fake_run_single)

    cfg = {
        "project.id": "T",
        "plugins.r.after_run_qc_tests_post_timelag": "s1",
        "plugins.r.tmp.dir": str(tmp_path / "tmp"),
        "plugins.r.failure_policy": "skip",
    }
    md = {"_slot_utc_label": "20250101_0000Z", "_slot_minutes": 30}

    cfg2, md2, out_df, res = fluxit_run.run_r_plugins("after_run_qc_tests_post_timelag", cfg, md, df, {})
    assert list(out_df["a"]) == [1, 2]


def _failing_step_cfg(tmp_path, policy):
    return {
        "project.id": "T",
        "plugins.r.after_run_qc_tests_post_timelag": "s1",
        "plugins.r.tmp.dir": str(tmp_path / "tmp"),
        "plugins.r.failure_policy": policy,
    }


def test_run_r_steps_warn_policy(monkeypatch, tmp_path, caplog):
    """Item 5.4: ``warn`` continues with the last good frame, logging a WARNING.

    It was documented in docs/CONFIG.md but never implemented — the code
    branched only on ``skip``, so ``warn`` fell through to the raise and
    behaved as ``fail``.
    """
    df = pd.DataFrame({"a": [1, 2]})

    def fake_run_single(step_name, cfg, md, in_feather, out_feather, stderr_txt, timeout):
        raise RuntimeError("boom")

    monkeypatch.setattr(fluxit_run.run_r, "_run_single_r_step", fake_run_single)
    md = {"_slot_utc_label": "20250101_0000Z", "_slot_minutes": 30}

    with caplog.at_level("WARNING"):
        _c, _m, out_df, _r = fluxit_run.run_r_plugins(
            "after_run_qc_tests_post_timelag", _failing_step_cfg(tmp_path, "warn"),
            md, df, {})

    assert list(out_df["a"]) == [1, 2]
    assert any(r.levelname == "WARNING" and "warn" in r.message for r in caplog.records)


def test_run_r_steps_warn_policy_on_missing_output(monkeypatch, tmp_path, caplog):
    """A step that exits 0 but writes nothing is also survivable under ``warn``."""
    df = pd.DataFrame({"a": [1, 2]})

    def fake_run_single(step_name, cfg, md, in_feather, out_feather, stderr_txt, timeout):
        return None  # exits cleanly, produces no output file

    monkeypatch.setattr(fluxit_run.run_r, "_run_single_r_step", fake_run_single)
    md = {"_slot_utc_label": "20250101_0000Z", "_slot_minutes": 30}

    with caplog.at_level("WARNING"):
        _c, _m, out_df, _r = fluxit_run.run_r_plugins(
            "after_run_qc_tests_post_timelag", _failing_step_cfg(tmp_path, "warn"),
            md, df, {})

    assert list(out_df["a"]) == [1, 2]
    assert any("no output" in r.message for r in caplog.records)


def test_run_r_steps_fail_policy_still_raises(monkeypatch, tmp_path):
    """Guard: implementing ``warn`` must not soften the default."""
    df = pd.DataFrame({"a": [1, 2]})

    def fake_run_single(step_name, cfg, md, in_feather, out_feather, stderr_txt, timeout):
        raise RuntimeError("boom")

    monkeypatch.setattr(fluxit_run.run_r, "_run_single_r_step", fake_run_single)
    md = {"_slot_utc_label": "20250101_0000Z", "_slot_minutes": 30}

    with pytest.raises(RuntimeError):
        fluxit_run.run_r_plugins("after_run_qc_tests_post_timelag",
                                 _failing_step_cfg(tmp_path, "fail"), md, df, {})
