"""Every ``(bool)`` configuration key is read by the one reader.

``config.flag_on`` holds the set of tokens a boolean key accepts; the INI
reader leaves every value a string, so each reader used to keep its own set,
and five of them (``plugin_runner``, ``r``, ``output``, ``biomet``, ``units``)
compared with ``== "true"``, which made ``1``, ``yes`` and ``on`` false there
and true everywhere else. The keys are read from CONFIG.md, as the
recipe-key test reads it, so a key documented ``(bool)`` is checked here
without being listed here.
"""
from __future__ import annotations

import pathlib
import re

import pandas as pd
import pytest

from fluxit import plugin_runner
from fluxit import r as run_r
from fluxit.config import FALSE_TOKENS, TRUE_TOKENS, flag_on, normalize_cfg

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "fluxit"


def _documented_bool_keys() -> list[str]:
    """The keys CONFIG.md marks ``(bool``, as ``section.key``; a ``<name>``
    placeholder in a section becomes a literal name."""
    keys: list[str] = []
    section = prefix = None
    for line in (ROOT / "docs" / "CONFIG.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^## \[([a-z_.<>]+)\]", line)
        if m:
            section = prefix = m.group(1).replace("<name>", "x")
            continue
        if line.startswith("#"):
            # a sub-heading may name the keys' prefix: "#### Planar fit (`raw.x.planar_fit.*`)"
            m = re.search(r"`([a-z_.]+)\.\*`", line)
            prefix = m.group(1) if m else section
            continue
        if "(bool" not in line or not line.lstrip().startswith("- `"):
            continue
        head = line.split("(bool", 1)[0]
        for tok in re.findall(r"`([A-Za-z0-9_.]+)`", head):
            keys.append(tok if tok.startswith(f"{section}.") else f"{prefix}.{tok}")
    assert keys, "CONFIG.md names no (bool) key"
    return sorted(set(keys))


@pytest.mark.parametrize("key", _documented_bool_keys())
def test_every_documented_bool_key_accepts_the_whole_set(key, tmp_path):
    ini = tmp_path / "project.ini"
    ini.write_text("[project]\nid = T\n", encoding="utf-8")
    for tok in TRUE_TOKENS | {"True", "YES", " on "}:
        cfg = normalize_cfg({key: tok}, str(ini))
        assert flag_on(cfg.get(key)) is True, (key, tok, cfg.get(key))
    for tok in FALSE_TOKENS | {"False", "OFF"}:
        cfg = normalize_cfg({key: tok}, str(ini))
        assert flag_on(cfg.get(key)) is False, (key, tok, cfg.get(key))


def test_flag_on_edges():
    assert flag_on(None) is False and flag_on(None, True) is True
    assert flag_on("") is False and flag_on("  ", True) is True
    assert flag_on(True) is True and flag_on(False, True) is False
    assert flag_on("maybe") is False
    assert flag_on("1") and flag_on("y") and flag_on("ON")


def test_no_reader_compares_with_the_word_true():
    """The defect was ``== "true"``; the rule is the one set in ``config``."""
    strict = []
    for f in SRC.rglob("*.py"):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r'[=!]=\s*["\']true["\']', line):
                strict.append(f"{f.relative_to(ROOT)}:{n}")
    assert not strict, strict


def test_the_strict_readers_now_take_the_set(monkeypatch, tmp_path):
    """``enabled = 0`` switches an R step off; ``yes`` keeps it on and the
    step runs. ``plugins.python.step.<name>.enabled = off`` skips the step."""
    ran: list[str] = []

    def fake_run(step_name, cfg, md, in_feather, out_feather, stderr_txt, timeout):
        ran.append(step_name)
        pd.read_feather(in_feather).to_feather(out_feather)

    monkeypatch.setattr(run_r, "_run_single_r_step", fake_run)
    df = pd.DataFrame({"a": [1, 2]})
    md = {"_slot_label_local": "20250101_0000", "_slot_minutes": 30}
    cfg = {"project.id": "T", "plugins.r.after_despike_raw_data": "off_step, on_step",
           "plugins.r.tmp.dir": str(tmp_path / "tmp"),
           "plugins.r.step.off_step.enabled": "0", "plugins.r.step.on_step.enabled": "yes"}
    run_r.run_r_plugins("after_despike_raw_data", cfg, md, df, {})
    assert ran == ["on_step"]

    calls: list[str] = []
    monkeypatch.setattr(plugin_runner, "_load_callable",
                        lambda dotted: (lambda c, m, p, r: (calls.append(dotted) or (c, m, p, r))))
    cfg = {"plugins.python.after_despike_raw_data": "a, b",
           "plugins.python.step.a.callable": "mod.a", "plugins.python.step.a.enabled": "off",
           "plugins.python.step.b.callable": "mod.b", "plugins.python.step.b.enabled": "1"}
    plugin_runner.run_python_plugins("after_despike_raw_data", cfg, {}, df, {})
    assert calls == ["mod.b"]
