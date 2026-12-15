import importlib
import sys
from pathlib import Path

import pandas as pd
import pytest

from fluxit.plugin_runner import run_python_plugins
from fluxit.utils import _iter_extra_paths


def test_run_python_plugins_executes_and_updates(tmp_path, monkeypatch):
    plugin_file = tmp_path / "plug.py"
    plugin_file.write_text(
        "def run(cfg, md, df, res):\n"
        "    df = df.copy()\n"
        "    df['U'] = df['U'] * 2\n"
        "    res = res or {}\n"
        "    res['called'] = True\n"
        "    return cfg, md, df, res\n",
        encoding="utf-8",
    )

    sys.path.append(str(tmp_path))
    df = pd.DataFrame({"U": [1, 2]})
    cfg = {"plugins.python.hf": "plug.run"}
    cfg, md, out_df, res = run_python_plugins("hf", cfg, {}, df, {})
    assert list(out_df["U"]) == [2, 4]
    assert res["called"] is True


def test_run_python_plugins_failure_policy_skip(tmp_path):
    plugin_file = tmp_path / "plug.py"
    plugin_file.write_text(
        "def bad(cfg, md, df, res):\n"
        "    raise RuntimeError('boom')\n",
        encoding="utf-8",
    )
    sys.path.append(str(tmp_path))
    df = pd.DataFrame({"U": [1]})
    cfg = {
        "plugins.python.hf": "plug.bad",
        "plugins.python.hf.failure_policy": "skip",
    }
    cfg, md, out_df, res = run_python_plugins("hf", cfg, {}, df, {})
    assert list(out_df["U"]) == [1]


def test_run_python_plugins_accepts_extra_path_semicolon(tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    plugin_file = plugin_dir / "plug.py"
    plugin_file.write_text(
        "def run(cfg, md, df, res):\n"
        "    df = df.copy()\n"
        "    df['U'] = df['U'] + 1\n"
        "    return cfg, md, df, res\n",
        encoding="utf-8",
    )

    df = pd.DataFrame({"U": [1]})
    cfg = {
        "plugins.python.hf": "plug.run",
        "plugins.python.hf.extra_path": f"{plugin_dir};",
    }
    cfg, md, out_df, res = run_python_plugins("hf", cfg, {}, df, {})
    assert list(out_df["U"]) == [2]


def test_iter_extra_paths_accepts_platform_separator(monkeypatch):
    monkeypatch.setattr("fluxit.utils.os.pathsep", ":", raising=False)
    parsed = _iter_extra_paths("/tmp/a:/tmp/b;/tmp/c")
    assert parsed == ["/tmp/a", "/tmp/b", "/tmp/c"]
