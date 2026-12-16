"""A key nothing reads is warned about once, by name, and the run goes on.

Five keys stayed documented as "not read" after their readers went: the
reference INI still carried one, a host's project files may carry
any of them, and a refusal would turn a stale line into a failed run. The
loader warns once with what applies instead; the key is left in the
configuration, where it is harmless.
"""
from __future__ import annotations

import logging
import pathlib

from fluxit.config import UNREAD_KEYS, normalize_cfg, warn_unread_keys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "fluxit"


def _tail(key: str) -> str:
    """The last two components: distinctive, and what a reader would spell."""
    return ".".join(key.rsplit(".", 2)[-2:])


def test_the_unread_keys_have_no_reader_and_no_documentation():
    sources = {f: f.read_text(encoding="utf-8") for f in SRC.rglob("*.py") if f.name != "config.py"}
    # a documented key is a bullet "- `key`" or a table row "| `key` |"; the
    # preamble's list of the unread keys is not documentation of a reader
    documented = [ln for ln in (ROOT / "docs" / "CONFIG.md").read_text(encoding="utf-8").splitlines()
                  if ln.lstrip().startswith(("- `", "| `"))]
    reference = [ln for ln in (ROOT / "src" / "config" / "project.ini").read_text(encoding="utf-8").splitlines()
                 if not ln.lstrip().startswith((";", "#"))]
    for key in UNREAD_KEYS:
        tail = _tail(key)
        readers = [str(f.relative_to(ROOT)) for f, text in sources.items() if tail in text]
        assert not readers, (key, readers)
        last = key.rsplit(".", 1)[-1]
        assert not [ln for ln in documented if f"{tail}`" in ln or f"| `{last}` |" in ln], key
        assert not any(ln.split("=")[0].strip() == last for ln in reference), key


def test_a_set_unread_key_warns_once_by_name_and_the_run_goes_on(caplog, tmp_path):
    flat = {"project.id": "T", "raw.qc_level": "basic", "raw.sample_hz": "10"}
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        found = warn_unread_keys(flat)
    assert found == ["raw.qc_level"]
    said = [r for r in caplog.records if "qc_level" in r.message]
    assert len(said) == 1 and "not read" in said[0].message and "run_qc_tests" in said[0].message
    ini = tmp_path / "project.ini"
    ini.write_text("[project]\nid = T\n", encoding="utf-8")
    cfg = normalize_cfg(flat, str(ini))
    assert cfg.get("raw.qc_level") == "basic"          # left in place, not refused


def test_a_project_without_them_says_nothing(caplog):
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        assert warn_unread_keys({"project.id": "T", "raw.run_qc_tests": "vitale20"}) == []
    assert not [r for r in caplog.records if "not read" in r.message]
