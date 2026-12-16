"""The pre-flight over the first rows of the raw files the 2026-09 campaign broke on.

Each folder under the test data's fixtures/preflight_corpus (tests/testdata.py) holds the first rows of a site's first raw
file and the description that was in force when onboarding failed on it (the converter's
output of the time, or the owner's). The expected findings are the ones a person had to
find by hand that night (docs/evidence/2026-09-14-ep-campaign.md); a rule change that stops
seeing one of them fails here. The files are short, so every fixture also reports a short
file, which is ignored below.
"""
from __future__ import annotations

import shutil

import pytest
import testdata

from fluxit.config import build_syscfg_from_cfg, load_project_settings, normalize_cfg
from fluxit.metadata import (
    build_md_index,
    load_metadata_base_ini,
    load_metadata_changes,
    load_metadata_types,
)
from fluxit.preflight import run_preflight
from fluxit.run import _resolve_path_cfg

CORPUS = testdata.path("fixtures", "preflight_corpus")
pytestmark = testdata.needs(CORPUS)

EXPECTED = {
    # site: {(kind, column-prefix): severity}
    "ceh": {("sentinels", ""): "info",                        # the logger's NAN, recognised since 4f498f1
            ("unit_form", "CO2_MOLAR_DENSITY@C"): "info",      # mg/m3 for a molar density
            ("unit_form", "N2O_MOLAR_DENSITY@B"): "info",      # ug/m3 for a molar density
            ("screen_dry_run", "CO2_MOLAR_DENSITY@C"): "error",  # the converter's old bounds: 0.2-0.9 mol/m3
            ("screen_dry_run", "GA_DIAG@B"): "error"},         # a NaN diagnostic screens everything
    "us_mbp": {("unit_form", "CO2_MOLAR_DENSITY@B"): "info",
               ("unit_form", "H2O_MOLAR_DENSITY@B"): "info"},
    "el_padul": {("field_count", ""): "warn",                 # the DATA label again: 51 fields against 50 columns
                 ("unit_form", "T_SONIC@A"): "error"},        # the speed of sound (m/s) mapped onto the sonic temperature
    "agroflux": {("field_count", ""): "warn"},                # the DATA label: a leading IGNORE is proposed
}


# What a fixture's description says today and said that night differ where
# the gate refuses the old description outright (fluxit-288): el_padul's
# speed of sound in m/s on the sonic temperature, whose values are kelvin.
# The pre-flight is run on the description of that night.
CAMPAIGN = {"el_padul": ("fluxit_metadata_el-padul.ini",
                         "[vid.T_SONIC@A]\nsource_units = K\n",
                         "[vid.T_SONIC@A]\nsource_units = m/s\n")}


def _load(tmp_path, site, *, campaign=False):
    work = tmp_path / site
    shutil.copytree(CORPUS / site, work)
    if campaign and site in CAMPAIGN:
        name, now, then = CAMPAIGN[site]
        text = (work / name).read_text(encoding="utf-8")
        assert now in text, f"{site}: {name} no longer says {now!r}"
        (work / name).write_text(text.replace(now, then), encoding="utf-8")
    ini = next(work.glob("fluxit_project_*.ini"))
    cfg = normalize_cfg(load_project_settings(str(ini)), str(ini))
    cfg["__ini_path__"] = str(ini)
    base_dir = ini.parent
    md_index = build_md_index(
        load_metadata_base_ini(str(_resolve_path_cfg(base_dir, cfg["metadata.base_file"]))),
        load_metadata_changes(None, base_dir, "wide"), load_metadata_types(None, base_dir))
    return cfg, md_index, ini


def _run(tmp_path, site):
    cfg, md_index, ini = _load(tmp_path, site, campaign=True)
    syscfg = build_syscfg_from_cfg(cfg, str(ini))
    return run_preflight(cfg, md_index, syscfg, deep=True)


def test_the_metadata_gate_passes_the_el_padul_description(tmp_path):
    """The fixture as the bundle ships it declares T_SONIC@A in K, as its
    values are (307 K once the leading DATA label is ignored), so the gate
    that refuses every unit the run cannot convert lets it through."""
    from fluxit.metadata_validation import validate_md_index
    cfg, md_index, _ini = _load(tmp_path, "el_padul")
    report = validate_md_index(md_index, cfg=cfg)
    assert not report.errors, [(f.code, f.subject, f.message) for f in report.errors]


@pytest.mark.parametrize("site", sorted(EXPECTED))
def test_the_campaign_findings_are_still_found(tmp_path, site):
    report = _run(tmp_path, site)
    found = {(f.kind, f.column): f for f in report.findings}
    for (kind, column), severity in EXPECTED[site].items():
        matches = [f for (k, c), f in found.items() if k == kind and (c == column if column else True)]
        assert matches, f"{site}: no {kind} finding on {column or 'the file'}:\n{report.render()}"
        assert any(f.severity == severity for f in matches), f"{site}: {kind} {column} severity\n{report.render()}"
    if site in {"agroflux", "el_padul"}:
        assert "leading IGNORE" in found[("field_count", "")].proposal
    if site == "ceh":
        assert "'NAN'" in found[("sentinels", "")].message
    # nothing but the expected kinds, the short-file notice and information should be there
    unexpected = [f for f in report.findings
                  if f.severity != "info" and f.kind != "file_extent"
                  and (f.kind, f.column) not in EXPECTED[site]
                  and not any(k == f.kind and c == "" for k, c in EXPECTED[site])]
    assert not unexpected, f"{site}: unexpected findings\n" + "\n".join(f"{f.kind} {f.column} {f.message}" for f in unexpected)
