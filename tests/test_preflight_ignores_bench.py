"""Pre-flight and onboarding agree on the file set, on real archives.

Grey, 2026-11-04 (feedback 185820, 204825): pointed at the bench's
``ghg-week\\data``, which then held the week's ``.ghg`` archives and the
``.metadata`` extracted from the first of them, the pre-flight listed that
``.metadata`` as a warning, a name no template matches. Files of other kinds
are skipped, not reported.

Three archives of the week are copied into a scratch folder with the two
EddyPro descriptions from ``ghg-week\\meta`` beside them and a small CSV
named like an archive (the template grammar counts its literals, so it reads
that name too). The pre-flight command's report and onboarding's log must
not name any of the three; onboarding lists them as ignored, in the log,
and stores the archives alone. Skipped where the bench is absent.
"""
from __future__ import annotations

import json
import logging
import shutil
import sys

import pytest
import testdata

from fluxit import run as fluxit_run
from fluxit.build_metadata_timeline import scrape_ghg_folder
from fluxit.store import Store

_BENCH = testdata.bench()
_WEEK = _BENCH / "ghg-week"

pytestmark = pytest.mark.skipif(
    not (_WEEK / "data").is_dir(),
    reason=f"the test bench is absent: {_WEEK / 'data'} is not a folder")

_N = 3
_EP_DESCRIPTIONS = ("2025-04-05T000000_AIU-1464.metadata",
                    "2025-04-05T000000_AIU-1464-biomet.metadata")
# Same length as an archive's name: the template reads it, under another extension.
_LOOKALIKE = "2025-04-05T003000_AIU-1464.csv"


@pytest.fixture(scope="module")
def site(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("ghg_week_other_files")
    data = root / "data"
    data.mkdir()
    archives = sorted((_WEEK / "data").glob("*.ghg"))[:_N]
    for a in archives:
        shutil.copy2(a, data / a.name)
    for name in _EP_DESCRIPTIONS:
        shutil.copy2(_WEEK / "meta" / name, data / name)
    (data / _LOOKALIKE).write_text("TIMESTAMP,FC\n2025-04-05 00:30,1.2\n", encoding="utf-8")

    scraped = scrape_ghg_folder(data)
    base = root / "metadata.ini"
    base.write_text(scraped.base_text, encoding="utf-8")
    assert not scraped.changes_rows, "three archives of one week: one state"
    ini = root / "project.ini"
    ini.write_text(
        "[project]\nid = KH\nversion = 0\n\n"
        # The scraped week declares SA_DIAG without a rule for its sonic
        # (validation's diag-rule-missing); beside the point here.
        f"[metadata]\nbase_file = {base}\nvalidation = warn\n\n"
        f"[io]\nraw_data_dir = {data}\noutput_dir = {root / 'out'}\n"
        f"store_dir = {root / 'store'}\nmissing_values = NaN\n\n"
        "[time]\nslot_minutes = 30\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n",
        encoding="utf-8")
    return {"root": root, "ini": ini, "archives": [a.name for a in archives],
            "others": [*_EP_DESCRIPTIONS, _LOOKALIKE]}


def _run(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["python", *argv])
    fluxit_run.main()


def _naming(records, names, level=logging.WARNING) -> list[str]:
    return [r.getMessage() for r in records
            if r.levelno >= level and any(n in r.getMessage() for n in names)]


def test_the_preflight_report_does_not_name_the_other_files(site, monkeypatch, capsys, caplog):
    report = site["root"] / "preflight_report.json"
    with caplog.at_level(logging.INFO, logger="fluxit"), pytest.raises(SystemExit):
        _run(monkeypatch, "preflight", "--project-settings", str(site["ini"]),
             "--report", str(report))

    j = json.loads(report.read_text(encoding="utf-8"))
    assert sorted(f["name"] for f in j["files"]) == site["archives"]
    assert j["n_files"] == _N
    assert "template_unmatched" not in {f["kind"] for f in j["findings"]}
    shown = capsys.readouterr().out + json.dumps(j)
    assert not [n for n in site["others"] if n in shown], shown
    # In the log, a count and nothing louder.
    assert not _naming(caplog.records, site["others"])
    assert [r for r in caplog.records if r.levelno == logging.INFO and r.getMessage().startswith(
        f"preflight: {len(site['others'])} file(s) under the raw sources ignored")]


def test_onboarding_lists_them_as_ignored_and_stores_the_archives(site, monkeypatch, caplog):
    with caplog.at_level(logging.DEBUG, logger="fluxit"):
        _run(monkeypatch, "onboard", "ec", "--project-settings", str(site["ini"]),
             "--log-level", "debug")

    assert not _naming(caplog.records, site["others"]), "no warning names them"
    (count,) = [r for r in caplog.records if r.getMessage().startswith("Ignored 3 file(s)")]
    assert count.levelno == logging.INFO
    assert all(n in count.getMessage() for n in site["others"])
    listed = {r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG}
    assert {f"Ignored {n}: not raw data of the kind the metadata declares." for n in site["others"]} \
        <= listed
    # Nor did the gate warn: none of its "preflight [kind]" lines is about them.
    assert not [m for m in (r.getMessage() for r in caplog.records)
                if m.startswith("preflight [template_unmatched]")]

    store = Store.open(site["root"] / "store")
    assert sorted(store.onboarded_files()) == site["archives"]
