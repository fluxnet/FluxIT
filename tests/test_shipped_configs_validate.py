"""Item 6 regression: every shipped example configuration must validate.

Each committed metadata example under ``tests/e2e/configs/`` and ``src/config/``
is run through the same strict metadata-timeline gate the pipeline applies at
the start of every command. A shipped example that fails the software's own
validator is the first thing a reader will try, and all 33 of them were failing
before this test existed — 32 for a missing sonic ``diag_rule`` and 15 (with
overlap) for a ``TIMESTAMP@<handle>`` referencing an instrument that does not
exist.

This is a data test with no fixtures: it walks the real committed files, so a
newly added example is covered automatically.
"""

from __future__ import annotations

import pathlib

import pytest

from fluxit.metadata import build_md_index, load_metadata_base_ini
from fluxit.metadata_validation import validate_md_index


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _example_metadata_files() -> list[pathlib.Path]:
    """Every committed metadata example, EC only.

    Biomet metadata INIs are a different schema (no [profile.*], no [vid.*]
    instrument binding) and are not what this gate validates.
    """
    out: list[pathlib.Path] = []
    # docs/metadata holds the reference base that declares every key, with
    # the guide for writing the pair (docs/metadata/README.md).
    for root in (REPO_ROOT / "tests" / "e2e" / "configs", REPO_ROOT / "src" / "config",
                 REPO_ROOT / "docs" / "metadata"):
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.ini")):
            name = p.name.lower()
            if "biomet" in name:
                continue
            if "metadata" not in name:
                continue
            out.append(p)
    return out


def test_there_are_example_metadata_files_to_check():
    """Guard: a glob that silently matches nothing would make this suite vacuous."""
    files = _example_metadata_files()
    assert len(files) >= 30, f"only found {len(files)} example metadata files"


@pytest.mark.parametrize(
    "ini", _example_metadata_files(),
    ids=lambda p: str(p.relative_to(REPO_ROOT)).replace("\\", "/"),
)
def test_shipped_metadata_example_has_no_validation_errors(ini: pathlib.Path):
    # Same entry point the pipeline and `python -m fluxit.build_metadata_timeline`
    # use: build the timeline index (no change log here — the base state is
    # what a shipped example must get right) and validate it.
    base_meta = load_metadata_base_ini(str(ini))
    report = validate_md_index(build_md_index(base_meta, [], {}))
    assert not report.errors, (
        f"{ini.relative_to(REPO_ROOT)} fails the metadata validation gate:\n"
        + report.render()
    )
