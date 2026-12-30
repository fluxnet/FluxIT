"""Tests for ep2fluxit .eddypro flux-settings translation.

Focus: EP lf_meth (low-frequency / high-pass spectral correction) → fluxit
``flux_computation.correct_spectral_attenuations.low_frequency``. EP runs this
ON (lf_meth=1) in operational ICOS configs; before the mapping existed ep2fluxit
emitted nothing and fluxit defaulted to ``none``, ~1.5%-under-estimating fluxes
at tall forests where low-frequency flux dominates.
"""
from __future__ import annotations

import pathlib
import re

import pytest

from fluxit.ep2fluxit._eddypro import (
    _biom_selector_mapped,
    _spectral_settings,
    convert_eddypro,
)
from fluxit.ep2fluxit import _caveats as cav

# A real EP project file, kept as a unit-test fixture in its own right. It used
# to live inside tests/e2e/configs/frfon_test12_biomet/, which coupled these
# unit tests to an e2e configuration set — and that set had to be removed
# (it declared [biomet] with config keys deleted in the ICOS-L2 rewrite, so it
# could not run at all).
_EDDYPRO_FIXTURE = (pathlib.Path(__file__).resolve().parents[1]
                    / "tests" / "fixtures" / "ep" / "FR-Fon-1day.eddypro")


def _low_freq(ep_proj: dict, ep_sa: dict | None = None):
    """Run _spectral_settings and return (low_frequency token, lf_meth caveats)."""
    lines: list[str] = []
    log = cav.CaveatLog()
    _spectral_settings(ep_proj, ep_sa or {}, set(), lines, log)
    lf_lines = [ln for ln in lines
                if ln.startswith("correct_spectral_attenuations.low_frequency")]
    assert len(lf_lines) == 1, lines
    token = lf_lines[0].split("=", 1)[1].strip()
    lf_caveats = [c for c in log.items if "lf_meth" in c.ep_keys]
    return token, lf_caveats


def test_lf_meth_on_maps_to_analytic():
    """EP lf_meth=1 → low_frequency = analytic (the correction EP applies)."""
    token, caveats = _low_freq({"hf_meth": "1", "lf_meth": "1"})
    assert token == "analytic"
    assert caveats == []


def test_lf_meth_off_maps_to_none():
    """EP lf_meth=0 → low_frequency = none, no caveat."""
    token, caveats = _low_freq({"hf_meth": "1", "lf_meth": "0"})
    assert token == "none"
    assert caveats == []


def test_lf_meth_absent_defaults_to_none():
    """No lf_meth in the EP project → none (EP's own default)."""
    token, caveats = _low_freq({"hf_meth": "1"})
    assert token == "none"
    assert caveats == []


def test_lf_meth_unknown_warns_and_falls_back_to_none():
    """An unrecognised lf_meth → none + a warn caveat (EP defines only 0/1)."""
    token, caveats = _low_freq({"hf_meth": "1", "lf_meth": "7"})
    assert token == "none"
    assert len(caveats) == 1
    assert caveats[0].severity == "warn"
    assert "lf_meth=7" in caveats[0].summary


def test_low_frequency_independent_of_hf_meth():
    """LF correction is emitted regardless of the HF method (they're
    independent in EP): hf_meth=0 (no HF) still carries lf_meth=1 → analytic."""
    token, _ = _low_freq({"hf_meth": "0", "lf_meth": "1"})
    assert token == "analytic"


# ── biomet per-variable use_for_td translation ──────────────────────────────
# EP's biom_ta/biom_pa/biom_rh are per-variable column selectors: -1 = unmapped
# (EP computes that TD variable from EC/cell data even with a biomet file
# attached). Collapsing use_biom into one global switch forced all three from
# biomet and biased LE/FC ~1-4% on BE-Bra. Mirror EP per variable.

def test_biom_selector_mapped_helper():
    assert _biom_selector_mapped("-1") is False
    assert _biom_selector_mapped("") is False
    assert _biom_selector_mapped("   ") is False
    assert _biom_selector_mapped("-1.0") is False
    assert _biom_selector_mapped("garbage") is False
    assert _biom_selector_mapped("0") is True
    assert _biom_selector_mapped("5") is True


def _biomet_section(text: str) -> list[str]:
    """Return the non-comment lines of the [biomet] section."""
    out, in_sec = [], False
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("[") and s.endswith("]"):
            in_sec = (s == "[biomet]")
            continue
        if in_sec and s and not s.startswith(";"):
            out.append(s)
    return out


def _convert_patched(tmp_path, **selectors):
    """Convert the fixture .eddypro with the given biom_* keys patched in."""
    text = _EDDYPRO_FIXTURE.read_text(encoding="utf-8", errors="replace")
    for key, val in selectors.items():
        text = re.sub(rf"(?m)^{key}=.*$", f"{key}={val}", text)
    p = tmp_path / "patched.eddypro"
    p.write_text(text, encoding="utf-8")
    return convert_eddypro(p)


def test_all_selectors_unset_all_use_for_td_false(tmp_path):
    """ICOS operational case: use_biom=2, every selector -1 → all three
    use_for_td.{TA,PA,RH}=false, enabled stays true (biomet still on output).
    This is what makes FluxIT-biomet reproduce FluxIT-no-biomet, matching EP."""
    r = _convert_patched(tmp_path, use_biom=2, biom_ta=-1, biom_pa=-1, biom_rh=-1)
    sec = _biomet_section(r.text)
    assert "enabled = true" in sec
    assert "use_for_td.TA = false" in sec
    assert "use_for_td.PA = false" in sec
    assert "use_for_td.RH = false" in sec
    # No global use_for_td key (per-variable is exhaustive and explicit).
    assert not any(s.startswith("use_for_td =") for s in sec)


def test_mixed_selectors_map_per_variable(tmp_path):
    """biom_ta set, biom_pa/biom_rh unset → TA true, PA/PH false, plus an INFO
    caveat naming the per-variable source."""
    r = _convert_patched(tmp_path, use_biom=2, biom_ta=4, biom_pa=-1, biom_rh=-1)
    sec = _biomet_section(r.text)
    assert "use_for_td.TA = true" in sec
    assert "use_for_td.PA = false" in sec
    assert "use_for_td.RH = false" in sec

    info = [c for c in r.log.items
            if c.category == "Biomet" and "Thermodynamic source" in c.summary]
    assert len(info) == 1 and info[0].severity == "info", info
    assert "TA: biomet" in info[0].summary
    assert "PA: computed" in info[0].summary
    assert "RH: computed" in info[0].summary


def test_use_biom_zero_emits_no_use_for_td(tmp_path):
    """No biomet (use_biom=0) → enabled=false and no use_for_td keys at all."""
    r = _convert_patched(tmp_path, use_biom=0)
    sec = _biomet_section(r.text)
    assert "enabled = false" in sec
    assert not any("use_for_td" in s for s in sec)


# ── in_situ spectral preset + HF-noise translation ────────────────────────

def _section(text: str, name: str) -> list[str]:
    out, in_sec = [], False
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("[") and s.endswith("]"):
            in_sec = (s == f"[{name}]")
            continue
        if in_sec and s and not s.startswith(";"):
            out.append(s)
    return out


def _convert_with_species(tmp_path, species, **patches):
    """Convert with species present (so per-gas spectral keys are emitted)."""
    text = _EDDYPRO_FIXTURE.read_text(encoding="utf-8", errors="replace")
    for key, val in patches.items():
        text = re.sub(rf"(?m)^{key}=.*$", f"{key}={val}", text)
    p = tmp_path / "patched.eddypro"
    p.write_text(text, encoding="utf-8")
    return convert_eddypro(p, species_to_handle={s: "B" for s in species})


@pytest.mark.parametrize(("hf_meth", "anemometric"), [
    (0, None), (1, None), (4, None), (5, "massman00")])
def test_h_and_tau_take_massman_only_under_massman_00(tmp_path, hf_meth, anemometric):
    """EddyPro's BPCF_Massman00 overwrites H and TAU; every other hf_meth
    keeps them on Moncrieff's chain, which is the anemometric key's default
    when the run-wide method is on (fluxit-162, D30)."""
    sec = _section(_convert_patched(tmp_path, hf_meth=hf_meth).text, "flux_computation")
    keys = [s for s in sec if s.startswith("correct_spectral_attenuations.anemometric")]
    assert keys == ([f"correct_spectral_attenuations.anemometric = {anemometric}"]
                    if anemometric else [])


@pytest.mark.parametrize("hf_meth", [1, 4])
def test_no_spectral_keys_are_emitted(tmp_path, hf_meth):
    """The reduction's spectral representation is the recipe's (fluxit-111):
    EP's full-record FFT, tap_win and nbins become no project key, for any
    spectral-correction method."""
    r = _convert_patched(tmp_path, hf_meth=hf_meth, tap_win=3, nbins=50)
    assert not any(s.startswith("spectral.") for s in _section(r.text, "onboarding"))


@pytest.mark.parametrize("code,name", [("0", "boxcar"), ("1", "bartlett"),
                                       ("2", "welch"), ("3", "hamming"),
                                       ("4", "hann")])
def test_spectral_estimation_is_one_info_caveat(tmp_path, code, name):
    """One caveat says what EP did (its taper, by EddyPro's enumeration in
    read_ini_rp.f90, and its bin count) and that FluxIT does not reproduce it."""
    r = _convert_patched(tmp_path, hf_meth=4, tap_win=code, nbins=50)
    caveats = [c for c in r.log.items if c.category == "Spectral estimation"]
    assert len(caveats) == 1
    assert caveats[0].severity == "info"
    assert caveats[0].code == "spectral-estimation-fixed"
    assert f"{name} taper" in caveats[0].summary and "50 bins" in caveats[0].summary


def test_nonblock_detrend_meth_warns(tmp_path):
    """FluxIT hardcodes block detrend before the FFT; a non-zero EP detrend_meth is
    a silent low-frequency mismatch → warn."""
    r = _convert_patched(tmp_path, hf_meth=4, detrend_meth=1)
    caveats = [c for c in r.log.items if "detrend_meth" in c.ep_keys]
    assert len(caveats) == 1 and caveats[0].severity == "warn"


def test_sa_hfn_translates_to_linear(tmp_path):
    """EP sa_hfn_<gas>_fmin > 0 → FluxIT hf_noise_method=linear + hfn_fmin (EP's
    HFN estimate has no psa_a21 counterpart)."""
    r = _convert_with_species(tmp_path, ("co2", "h2o"),
                              hf_meth=4, sa_hfn_co2_fmin="1.0",
                              sa_hfn_h2o_fmin="1.0")
    fc = _section(r.text, "flux_computation")
    assert "correct_spectral_attenuations.in_situ.hf_noise_method = linear" in fc
    assert "correct_spectral_attenuations.in_situ.hfn_fmin = 1" in fc


def test_sa_hfn_zero_translates_to_none(tmp_path):
    """sa_hfn_*_fmin = 0 → EP applies no HF-noise subtraction → hf_noise_method=none."""
    r = _convert_with_species(tmp_path, ("co2", "h2o"),
                              hf_meth=4, sa_hfn_co2_fmin="0",
                              sa_hfn_h2o_fmin="0")
    fc = _section(r.text, "flux_computation")
    assert "correct_spectral_attenuations.in_situ.hf_noise_method = none" in fc
    assert not any(s.startswith("correct_spectral_attenuations.in_situ.hfn_fmin")
                   for s in fc)


# ── in_situ fallback currency + ensemble QA + BA/ZOH (parity fixes) ────────

def test_fix1_low_flux_thresholds_in_ep_currency(tmp_path):
    """EP's Flux0 low-flux thresholds are translated: |H| and |LE| in W/m²
    verbatim; CO2 in µmol/m²/s scaled ×1e-6 to FluxIT's mol/m²/s. H2O uses LE, so
    no molar threshold is emitted for it."""
    r = _convert_with_species(tmp_path, ("co2", "h2o"), hf_meth=4,
                              sa_min_un_h="20.0", sa_min_un_le="20.0",
                              sa_min_un_co2="2.0")
    sec = _section(r.text, "flux_computation")
    assert "correct_spectral_attenuations.in_situ.min_un_H = 20" in sec
    assert "correct_spectral_attenuations.in_situ.min_un_LE = 20" in sec
    assert ("correct_spectral_attenuations.in_situ.min_un_gas_flux.co2 = 2e-06"
            in sec)
    assert not any("min_un_gas_flux.h2o" in s for s in sec)


def test_fix1_ch4_threshold_scaled_like_co2(tmp_path):
    """CH4's Flux0 is scaled ×1e-3 into µmol/m²/s on read (read_ex_record.f90)
    before EddyPro tests it, so sa_min_un_ch4 is µmol/m²/s like CO2 — one ×1e-6
    to FluxIT's mol/m²/s, no caveat needed."""
    r = _convert_with_species(tmp_path, ("co2", "ch4"), hf_meth=4,
                              sa_min_un_ch4="0.01")
    sec = _section(r.text, "flux_computation")
    assert ("correct_spectral_attenuations.in_situ.min_un_gas_flux.ch4 = 1e-08"
            in sec)
    assert not any("sa_min_un_ch4" in c.ep_keys for c in r.log.items)


def test_fix2_min_ustar_translated(tmp_path):
    """EP sa_min_un_ustar → FluxIT min_ustar (else defaults 0.1, wrong slot set)."""
    r = _convert_patched(tmp_path, hf_meth=4, sa_min_un_ustar="0.2")
    assert ("correct_spectral_attenuations.in_situ.min_ustar = 0.2"
            in _section(r.text, "flux_computation"))


def test_fix3_min_samples_translated(tmp_path):
    """EP sa_min_smpl → FluxIT min_samples_per_class (else defaults 20)."""
    r = _convert_patched(tmp_path, hf_meth=4, sa_min_smpl="10")
    assert ("correct_spectral_attenuations.in_situ.min_samples_per_class = 10"
            in _section(r.text, "flux_computation"))


def test_ba_zoh_caveat_is_info_matches_eddypro(tmp_path):
    """EddyPro hardcodes the BA/ZOH flags to false, so not translating them
    matches EddyPro — the caveat is INFO, not MANUAL, and says so."""
    r = _convert_patched(tmp_path, hf_meth=4)
    caveats = [c for c in r.log.items if "hf_correct_ghg_ba" in c.ep_keys]
    assert len(caveats) == 1 and caveats[0].severity == "info"
    assert "matches EddyPro" in caveats[0].summary
    assert "hardcodes both to false" in caveats[0].summary
    # No phantom config key is emitted for these.
    assert not any("hf_correct_ghg" in s for s in _section(r.text, "flux_computation"))


def test_non_fratini_omits_fallback_thresholds(tmp_path):
    """Moncrieff (hf_meth=1) doesn't use the in_situ fallback → no min_un_* keys."""
    r = _convert_patched(tmp_path, hf_meth=1)
    sec = _section(r.text, "flux_computation")
    assert not any("min_un_H" in s or "min_un_gas_flux" in s for s in sec)


# ── H2O fc(RH) fit method + month-class translation (Part B) ─────────────────

def _convert_fc(tmp_path, species, fc_rh_fit=None, **patches):
    text = _EDDYPRO_FIXTURE.read_text(encoding="utf-8", errors="replace")
    for k, v in patches.items():
        text = re.sub(rf"(?m)^{k}=.*$", f"{k}={v}", text)
    p = tmp_path / "patched.eddypro"
    p.write_text(text, encoding="utf-8")
    kw = {} if fc_rh_fit is None else {"fc_rh_fit": fc_rh_fit}
    return convert_eddypro(p, species_to_handle={s: "B" for s in species}, **kw)


def test_fc_rh_fit_defaults_to_eddypro_with_warning(tmp_path):
    """B.1/B.2 — ep2fluxit writes fc_rh_fit=eddypro by default and warns that the
    linear-residual fit collapses at high humidity."""
    r = _convert_fc(tmp_path, ("co2", "h2o"), hf_meth=4)
    fc = _section(r.text, "flux_computation")
    assert "correct_spectral_attenuations.in_situ.fc_rh_fit = eddypro" in fc
    warns = [c for c in r.log.items if "fc(RH)" in c.summary]
    assert len(warns) == 1 and "linear-residual" in warns[0].summary


def test_compatibility_mode_eddypro(tmp_path):
    """Parity master switch: ep2fluxit pins [compatibility] mode = eddypro, which
    drives ensemble selection, the railed-fc band-pass and the degraded-
    covariance DC bin together (no separate per-behaviour selection line)."""
    r = _convert_fc(tmp_path, ("co2", "h2o"), hf_meth=4)
    compat = _section(r.text, "compatibility")
    assert "mode = eddypro" in compat
    # The redundant per-behaviour selection line is gone (mode derives it).
    fc = _section(r.text, "flux_computation")
    assert not any("in_situ.selection = " in ln for ln in fc)


def test_selection_writes_per_species_bounds(tmp_path):
    """Bug 1: BOTH bounds per species, each from its own EddyPro thresholds —
    not just CO2's scalar gate (which crosses H2O's / CH4's own bounds). The
    H2O maximum in particular (from sa_max_le, previously never read) must be
    emitted so its window has positive width."""
    r = _convert_fc(tmp_path, ("co2", "h2o", "ch4"), hf_meth=4)
    fc = _section(r.text, "flux_computation")
    p = "correct_spectral_attenuations.in_situ."
    # H2O max from sa_max_le=1000 W/m² ÷ 1.83e6 ≈ 5.46e-04 (the missing bound).
    assert f"{p}max_cov_w_gas.h2o = 0.000546448" in fc
    # CO2 both bounds from sa_min_un_co2=2 / sa_max_co2=100 µmol ÷ 41.6.
    assert f"{p}min_cov_w_gas.co2 = 4.80769e-08" in fc
    assert f"{p}max_cov_w_gas.co2 = 2.40385e-06" in fc
    # CH4 min from sa_min_un_ch4=0.01 µmol ÷ 41.6 ≈ 2.4e-10 (200× below co2's).
    assert f"{p}min_cov_w_gas.ch4 = 2.40385e-10" in fc


def test_fc_rh_fit_override_writes_log_lnis_no_warning(tmp_path):
    """B.1 — the override lets a migrating user pick fluxit's own method; no
    parity warning then."""
    r = _convert_fc(tmp_path, ("co2", "h2o"), fc_rh_fit="log_lnis", hf_meth=4)
    fc = _section(r.text, "flux_computation")
    assert "correct_spectral_attenuations.in_situ.fc_rh_fit = log_lnis" in fc
    assert not any("fc(RH)" in c.summary for c in r.log.items)


def test_ep2fluxit_month_class_single_group_omitted(tmp_path):
    """B.3 — a single group spanning 1–12 is fluxit's default (one class): emit
    no month_class keys."""
    r = _convert_fc(tmp_path, ("co2",), hf_meth=4)   # fixture: sa_co2_g1 = 1..12
    assert not any("month_class." in s for s in _section(r.text, "flux_computation"))


def test_ep2fluxit_month_class_two_groups_emitted(tmp_path):
    """B.3 — group 1 = months 1–6 (7–12 uncovered → class 0) is two classes:
    emit the per-month split."""
    r = _convert_fc(tmp_path, ("co2",), hf_meth=4, sa_co2_g1_stop=6)
    fc = _section(r.text, "flux_computation")
    assert "correct_spectral_attenuations.in_situ.month_class.3 = 1" in fc
    assert "correct_spectral_attenuations.in_situ.month_class.9 = 0" in fc


def test_ep2fluxit_month_class_absent_preserves_default(tmp_path):
    """B.3 — no groups at all → no keys (fluxit's default month_class_map)."""
    r = _convert_fc(tmp_path, ("co2",), hf_meth=4,
                    sa_co2_g1_start=0, sa_co2_g1_stop=0)
    assert not any("month_class." in s for s in _section(r.text, "flux_computation"))


# ── Operational ep2fluxit fixes ──────────────────────────────────────────────────

def test_run_options_has_fc_rh_fit_and_run_works(tmp_path):
    """Blocker 1 — RunOptions() (the programmatic path every script/notebook
    uses) must carry fc_rh_fit; run() must not AttributeError on it."""
    from fluxit.ep2fluxit.cli import RunOptions, run
    assert RunOptions().fc_rh_fit == "eddypro"
    # Patch hf_meth=4 so the in_situ block (which emits fc_rh_fit) runs.
    text = _EDDYPRO_FIXTURE.read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"(?m)^hf_meth=.*$", "hf_meth=4", text)
    ep = tmp_path / "site.eddypro"
    ep.write_text(text, encoding="utf-8")
    opts = RunOptions(
        eddypro=ep,
        metadata=_EDDYPRO_FIXTURE.parent / "FR-Fon.metadata",
        out_dir=tmp_path,
    )
    res = run(opts)            # would raise AttributeError before the fix
    proj = "".join(p.read_text(encoding="utf-8") for p in res.written
                   if p.suffix == ".ini")
    assert "fc_rh_fit = eddypro" in proj


def test_store_dir_pinned_beside_output_not_raw(tmp_path):
    """Blocker 2 — store_dir is pinned next to the output (writable), not left
    to default to <raw_data_dir>.fluxit (read-only archive → PermissionError)."""
    import pathlib
    r = _convert_patched(tmp_path)
    io = _section(r.text, "io")
    store = [s for s in io if s.startswith("store_dir")][0].split("=", 1)[1].strip()
    out = [s for s in io if s.startswith("output_dir")][0].split("=", 1)[1].strip()
    raw = [s for s in io if s.startswith("raw_data_dir")][0].split("=", 1)[1].strip()
    assert pathlib.PureWindowsPath(store).name == "store"
    # sibling of the output dir …
    assert (pathlib.PureWindowsPath(store).parent
            == pathlib.PureWindowsPath(out).parent)
    # … and NOT next to the raw data.
    assert not store.startswith(raw)
    assert store.lower() != (raw + ".fluxit").lower()


_STORE_BESIDE_OUTPUT = pytest.mark.parametrize(("out_path", "expected"), [
    (r"${E2E_ROOT}\fr-fon\out_eddypro", r"${E2E_ROOT}\fr-fon\store"),
    (r"C:\sites\fr-fon\out_eddypro", r"C:\sites\fr-fon\store"),
    ("C:/sites/fr-fon/out_eddypro", r"C:\sites\fr-fon\store"),
    ("/data/fr-fon/out_eddypro", "/data/fr-fon/store"),
    ("${E2E_ROOT}/fr-fon/out_eddypro", "${E2E_ROOT}/fr-fon/store"),
], ids=["windows-placeholder", "windows-drive", "windows-drive-slashes",
        "posix-absolute", "posix-placeholder"])


@pytest.mark.parametrize("host", [pathlib.PureWindowsPath, pathlib.PurePosixPath],
                         ids=["windows-host", "posix-host"])
@_STORE_BESIDE_OUTPUT
def test_store_dir_beside_output_whatever_system_takes_it_apart(monkeypatch, host,
                                                                out_path, expected):
    """The store path is built beside the project's out_path whichever
    separators the project used and whichever system runs the conversion.
    The running system's path class is forced on the module only around the
    taking-apart of out_path, so either host's case is checked on any machine
    (taken apart as a POSIX path, a Windows out_path is one name whose parent
    is '.', and the store landed in the working folder). Nothing is read or
    written here: forcing the path class on the converter's own file reading
    would corrupt the real paths it reads (on Python 3.11 a POSIX path built
    as a Windows one turns its slashes into backslashes)."""
    import types

    from fluxit.ep2fluxit import _eddypro

    forced = types.SimpleNamespace(**{n: getattr(pathlib, n) for n in pathlib.__all__})
    forced.Path = host
    monkeypatch.setattr(_eddypro, "pathlib", forced)
    assert _eddypro._beside(out_path, "store") == expected


@_STORE_BESIDE_OUTPUT
def test_store_dir_beside_output_whatever_system_converts(tmp_path, out_path, expected):
    """End to end on the real system: the converter reads the project with
    the system's own paths and writes store_dir beside its out_path."""
    text = _EDDYPRO_FIXTURE.read_text(encoding="utf-8", errors="replace")
    # A function replacement: the backslashes of a Windows path are not escapes.
    text = re.sub(r"(?m)^out_path=.*$", lambda _m: f"out_path={out_path}", text)
    p = tmp_path / "out_path.eddypro"
    p.write_text(text, encoding="utf-8")
    r = convert_eddypro(p)
    io = dict(s.split("=", 1) for s in _section(r.text, "io"))
    io = {k.strip(): v.strip() for k, v in io.items()}
    assert io["output_dir"] == out_path
    assert io["store_dir"] == expected


def test_fc_rh_caveat_has_no_site_specific_numbers(tmp_path):
    """Fix 4 — the fc(RH) warning must not quote FR-Fon's figures at every site
    (ep2fluxit has no assessment, so it can't compute this site's own decay)."""
    r = _convert_with_species(tmp_path, ("co2", "h2o"), hf_meth=4)
    warns = [c for c in r.log.items if "fc(RH)" in c.summary]
    assert len(warns) == 1
    blob = warns[0].summary + warns[0].detail
    for token in ("FR-Fon", "927", "1e-4", "×8"):
        assert token not in blob
    assert "under-predict" in blob or "under-weight" in blob


def test_hfn_at_or_above_nyquist_warns(tmp_path):
    """'Worth knowing' — a noise floor at/above Nyquist (10 Hz site with
    sa_hfn=5) is a degenerate range; warn (but still translate faithfully)."""
    text = _EDDYPRO_FIXTURE.read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"(?m)^hf_meth=.*$", "hf_meth=4", text)
    text = re.sub(r"(?m)^sa_hfn_co2_fmin=.*$", "sa_hfn_co2_fmin=5.0", text)
    p = tmp_path / "p.eddypro"
    p.write_text(text, encoding="utf-8")
    # 10 Hz acquisition → Nyquist 5 Hz; hfn_fmin=5 is degenerate.
    r = convert_eddypro(p, species_to_handle={"co2": "B"},
                        sampling_frequency_hz=10.0)
    warns = [c for c in r.log.items if "Nyquist" in c.summary]
    assert len(warns) == 1 and warns[0].severity == "warn"
    # still faithfully translated
    assert "correct_spectral_attenuations.in_situ.hfn_fmin = 5" in _section(
        r.text, "flux_computation")
    # 20 Hz acquisition → Nyquist 10 Hz; hfn_fmin=5 is fine → no warning.
    r2 = convert_eddypro(p, species_to_handle={"co2": "B"},
                         sampling_frequency_hz=20.0)
    assert not any("Nyquist" in c.summary for c in r2.log.items)


# ── Settings mapped to a closest equivalent carry a caveat (task 096) ──────

_APPROXIMATIONS = (
    # EP key, value, the FluxIT line written, the caveat's code
    ("rot_meth", "2", "correct_anemometer_tilt = double", "rotation-triple-as-double"),
    ("detrend_meth", "3", "detrend_raw_data = running_median",
     "detrend-exponential-as-median"),
    ("tlag_meth", "3", "compensate_timelag = covmax", "timelag-covmax-falls-back"),
)


@pytest.mark.parametrize("key,value,line,code", _APPROXIMATIONS)
def test_closest_equivalent_settings_carry_a_warn_caveat(tmp_path, key, value, line, code):
    """Triple rotation taken as double, exponentially weighted detrending taken
    as a running median, and covariance maximisation without default taken as
    covmax (which falls back to the default) are each named with a warn caveat
    whose code is a registered note code."""
    from fluxit.notes import NOTE_CODES
    r = _convert_patched(tmp_path, **{key: value})
    assert line in r.text
    caveats = [c for c in r.log.items if c.code == code]
    assert len(caveats) == 1
    c = caveats[0]
    assert c.severity == "warn"
    assert c.ep_keys == (key,) and c.ep_values == (value,)
    assert c.subject == key and c.summary and c.detail
    assert NOTE_CODES[code].origin == "eddypro"


@pytest.mark.parametrize("key,exact", [("rot_meth", "1"), ("detrend_meth", "2"),
                                       ("tlag_meth", "2")])
def test_one_to_one_settings_carry_no_approximation_caveat(tmp_path, key, exact):
    """Double rotation, running mean and covariance maximisation with default
    are EP's own methods in FluxIT: none of the three caveats is written."""
    r = _convert_patched(tmp_path, **{key: exact})
    codes = {c.code for c in r.log.items}
    assert not codes & {code for *_, code in _APPROXIMATIONS}


# ── The standalone report names each caveat's code (task 096) ──────────────

def _report_blocks(text: str) -> dict[str, list[str]]:
    """{caveat heading: the lines under it, up to the next heading}."""
    blocks: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        if line.startswith("#"):
            current = line if line.startswith("### [") else None
            if current:
                blocks[current] = []
        elif current and line.strip():
            blocks[current].append(line)
    return blocks


def test_report_writes_each_caveats_code_beside_it():
    log = cav.CaveatLog()
    cav.warn_triple_rotation(log)
    cav.warn_ibrom07(log)
    log.add("info", "Misc", code="", summary="A caveat without a code.")
    blocks = _report_blocks(cav.render_report(log))
    assert blocks["### [WARN] EP rot_meth=2 (triple rotation) taken as double rotation."][0] \
        == "- Code: `rotation-triple-as-double`"
    ibrom = next(lines for head, lines in blocks.items() if "Ibrom" in head)
    assert ibrom[0] == "- Code: `hf-method-ibrom`"
    assert ibrom[1] == "- EP settings: `hf_meth=3`"
    # No code, no empty Code line.
    bare = next(lines for head, lines in blocks.items() if "without a code" in head)
    assert not any(ln.startswith("- Code:") for ln in bare)


def test_every_caveat_of_a_conversion_has_its_code_in_the_report(tmp_path):
    """A real conversion: each caveat's block carries exactly its own code."""
    r = _convert_patched(tmp_path, rot_meth=2, detrend_meth=3, tlag_meth=3)
    blocks = _report_blocks(cav.render_report(r.log))
    assert len(blocks) == len(r.log)
    for c in r.log.items:
        head = f"### [{c.severity.upper()}] {c.summary}"
        assert c.code, c.summary
        assert f"- Code: `{c.code}`" in blocks[head]


# ── EddyPro's time-lag optimisation is FluxIT's `optimized` (task 100) ─────

_TO_PFX = "compensate_timelag.optimized."


def _raw_lines(r) -> list[str]:
    return [ln for ln in _section(r.text, "raw")
            if ln.startswith("compensate_timelag")]


def _codes(r) -> dict[str, list]:
    out: dict[str, list] = {}
    for c in r.log.items:
        out.setdefault(c.code, []).append(c)
    return out


def test_timelag_optimization_maps_to_optimized_with_its_settings(tmp_path):
    """tlag_meth=4 on the fly (the fixture's to_mode=1, to_subset=0,
    to_h2o_nclass=10, automatic windows) -> `optimized`, 10 % RH classes, no
    subperiod; the plausibility range and the minimum fluxes, which FluxIT has
    no key for, carry one warn caveat each; the old covmax_pw caveat is gone."""
    from fluxit.notes import NOTE_CODES
    r = _convert_patched(tmp_path, tlag_meth=4)
    assert _raw_lines(r) == ["compensate_timelag = optimized",
                             f"{_TO_PFX}rh_class_width = 10"]
    codes = _codes(r)
    pg = codes["timelag-optimization-plausibility-range"]
    assert len(pg) == 1 and pg[0].ep_keys == ("to_pg_range",)
    assert pg[0].ep_values == ("1.5",)
    mf = codes["timelag-optimization-min-flux"]
    assert len(mf) == 1
    assert dict(zip(mf[0].ep_keys, mf[0].ep_values)) == {
        "to_co2_min_flux": "2.000", "to_ch4_min_flux": "0.200",
        "to_gas4_min_flux": "0.020", "to_le_min_flux": "20.0"}
    for code in ("timelag-optimization-plausibility-range", "timelag-optimization-min-flux"):
        assert codes[code][0].severity == "warn"
        assert NOTE_CODES[code].origin == "eddypro"
    assert "timelag-optimization-search-window" not in codes
    assert "timelag-optimization-file-not-read" not in codes
    assert "timelag-optimization-substituted" not in codes
    assert "timelag-optimization-substituted" not in NOTE_CODES
    assert "covmax_pw" not in r.text


def test_timelag_optimization_subperiod_is_carried(tmp_path):
    r = _convert_patched(tmp_path, tlag_meth=4, to_subset=1,
                         to_start_date="2017-09-01", to_start_time="06:00",
                         to_end_date="2017-09-13", to_end_time="23:59")
    lines = _raw_lines(r)
    assert f"{_TO_PFX}start = 2017-09-01 06:00" in lines
    assert f"{_TO_PFX}end = 2017-09-13 23:59" in lines


def test_timelag_optimization_subperiod_warns_of_the_timezone(tmp_path):
    """EddyPro reads to_start/to_end in the files' clock, FluxIT as UTC: a
    warn with its own code, as the planar-fit window has; an empty end time is
    EddyPro's 23:59."""
    from fluxit.notes import NOTE_CODES
    r = _convert_patched(tmp_path, tlag_meth=4, to_subset=1,
                         to_start_date="2017-09-01", to_start_time="06:00",
                         to_end_date="2017-09-13", to_end_time="")
    c = _codes(r)["timelag-optimization-period-timezone"]
    assert len(c) == 1 and c[0].severity == "warn"
    assert c[0].subject == "compensate_timelag.optimized.start/end"
    assert dict(zip(c[0].ep_keys, c[0].ep_values)) == {
        "to_start_date": "2017-09-01", "to_start_time": "06:00",
        "to_end_date": "2017-09-13", "to_end_time": "23:59"}
    assert "UTC" in c[0].summary
    assert not [x for x in r.log.items if x.code == "setting-translated"
                and "subperiod" in x.summary]
    assert NOTE_CODES["timelag-optimization-period-timezone"].origin == "eddypro"


def test_timelag_optimization_subperiod_absent_without_to_subset(tmp_path):
    r = _convert_patched(tmp_path, tlag_meth=4, to_subset=0,
                         to_start_date="2017-09-01", to_end_date="2017-09-13")
    assert not [ln for ln in _raw_lines(r)
                if ln.startswith((f"{_TO_PFX}start", f"{_TO_PFX}end"))]
    assert "timelag-optimization-period-timezone" not in _codes(r)


@pytest.mark.parametrize("nclass,width", [("5", "20"), ("1", "100"), ("0", "100"),
                                          ("4", "25"), ("3", None)])
def test_timelag_optimization_rh_classes(tmp_path, nclass, width):
    """n RH classes -> a width of 100/n when n divides 100, one class when
    n <= 1, else FluxIT's default and a caveat naming n."""
    r = _convert_patched(tmp_path, tlag_meth=4, to_h2o_nclass=nclass)
    widths = [ln for ln in _raw_lines(r) if "rh_class_width" in ln]
    caveats = _codes(r).get("timelag-optimization-rh-classes", [])
    if width is None:
        assert widths == []
        assert len(caveats) == 1 and caveats[0].ep_values == (nclass,)
    else:
        assert widths == [f"{_TO_PFX}rh_class_width = {width}"]
        assert caveats == []


def test_timelag_optimization_user_search_window_carries_a_caveat(tmp_path):
    """A window is the user's when neither bound is below -1000 (EddyPro's
    threshold); an automatic gas (-1000.1) is not named."""
    r = _convert_patched(tmp_path, tlag_meth=4, to_co2_min_lag="0.0",
                         to_co2_max_lag="3.5", to_h2o_min_lag="0.5")
    sw = _codes(r)["timelag-optimization-search-window"]
    assert len(sw) == 1
    assert sw[0].ep_keys == ("to_co2_min_lag", "to_co2_max_lag")
    assert sw[0].ep_values == ("0.0", "3.5")


def test_timelag_optimization_from_a_file_is_not_read(tmp_path):
    """to_mode=0: EddyPro reads its own optimisation file; FluxIT carries none
    of the on-the-fly settings and says the file is not read."""
    r = _convert_patched(tmp_path, tlag_meth=4, to_mode=0,
                         to_file="C:/ep/timelag_opt.txt")
    assert _raw_lines(r) == ["compensate_timelag = optimized"]
    codes = _codes(r)
    f = codes["timelag-optimization-file-not-read"]
    assert len(f) == 1 and f[0].severity == "warn"
    assert f[0].ep_values == ("0", "C:/ep/timelag_opt.txt")
    assert not {k for k in codes if k.startswith("timelag-optimization-")} - {
        "timelag-optimization-file-not-read"}


@pytest.mark.parametrize("rot", ["5", "9", "x"])
def test_unknown_rotation_is_none_with_a_warn_caveat(tmp_path, rot):
    """EddyPro's `case default` is no rotation; the converter does the same and
    names the value."""
    from fluxit.notes import NOTE_CODES
    r = _convert_patched(tmp_path, rot_meth=rot)
    assert "correct_anemometer_tilt = none" in r.text
    assert "correct_anemometer_tilt = double" not in r.text
    c = _codes(r)["rotation-unknown-as-none"]
    assert len(c) == 1 and c[0].severity == "warn"
    assert c[0].ep_keys == ("rot_meth",) and c[0].ep_values == (rot,)
    assert rot in c[0].summary
    assert NOTE_CODES["rotation-unknown-as-none"].origin == "eddypro"


@pytest.mark.parametrize("rot", ["0", "1", "2", "3", "4"])
def test_known_rotations_carry_no_unknown_caveat(tmp_path, rot):
    r = _convert_patched(tmp_path, rot_meth=rot)
    assert "rotation-unknown-as-none" not in _codes(r)


@pytest.mark.parametrize("gas,base", [("gas4", "GAS4_MIXING_RATIO"),
                                      ("n2o", "N2O_MIXING_RATIO")])
def test_fourth_gas_spike_limit_is_carried(tmp_path, gas, base):
    """EddyPro's fourth-gas limit (sr%lim_gas4) is read from `sr_lim_n2o`
    whatever the gas is called; a column the metadata names `gas4` gets it as
    well as one named `n2o`."""
    r = _convert_with_species(tmp_path, ("co2", "h2o", gas), test_sr=1,
                              despike_vm=0, sr_lim_n2o="6.5")
    raw = _section(r.text, "raw")
    assert "despike_raw_data = vickers97" in raw
    assert "despike_raw_data.vickers97.lim_default = 3.5" in raw
    assert f"despike_raw_data.vickers97.lim.{base} = 6.5" in raw


@pytest.mark.parametrize("gas,mt,base", [
    ("gas4", "mixing_ratio", "GAS4_MIXING_RATIO"),
    ("n2o", "mixing_ratio", "N2O_MIXING_RATIO"),
    ("gas4", "molar_density", "GAS4_MOLAR_DENSITY"),
])
def test_fourth_gas_absolute_limits_are_carried(tmp_path, gas, mt, base):
    """EddyPro's fourth-gas absolute limits (al%gas4_min/max) are read from
    `al_n2o_min/max` whatever the gas is called and compared in µmol/mol like
    CH4's; a column named `gas4` gets them as well as one named `n2o`, with the
    molar-density factor when the column is a density."""
    from fluxit.ep2fluxit._units import GAS_ABSLIM_FACTOR_MD, GAS_ABSLIM_FACTOR_MR
    text = _EDDYPRO_FIXTURE.read_text(encoding="utf-8", errors="replace")
    for key, val in (("test_al", "1"), ("filter_al", "1"),
                     ("al_n2o_min", "0.032"), ("al_n2o_max", "1000.000")):
        text = re.sub(rf"(?m)^{key}=.*$", f"{key}={val}", text)
    p = tmp_path / "patched.eddypro"
    p.write_text(text, encoding="utf-8")
    r = convert_eddypro(p, species_to_handle={s: "B" for s in ("co2", "h2o", gas)},
                        species_measure_type={gas: mt})
    raw = _section(r.text, "raw")
    factor = (GAS_ABSLIM_FACTOR_MD if mt == "molar_density" else GAS_ABSLIM_FACTOR_MR)["n2o"]
    assert f"filter_physical_thresholds.min.{base} = {0.032 * factor:.6g}" in raw
    assert f"filter_physical_thresholds.max.{base} = {1000.0 * factor:.6g}" in raw
    assert sum(ln.startswith(f"filter_physical_thresholds.min.{gas.upper()}_")
               for ln in raw) == 1


_PF_PFX = "correct_anemometer_tilt.planar_fit."
_PF_DATES = {"rot_meth": 3, "pf_start_date": "2017-09-01", "pf_start_time": "06:00",
             "pf_end_date": "2017-09-13", "pf_end_time": ""}


def _pf_window(r) -> list[str]:
    return [ln for ln in _section(r.text, "raw")
            if ln.startswith((f"{_PF_PFX}start", f"{_PF_PFX}end"))]


def test_planar_fit_period_is_carried_with_a_timezone_warning(tmp_path):
    """pf_subset=1: the window is carried as written (an empty time is 00:00),
    and a warn caveat says EddyPro reads it in the files' clock and FluxIT as
    UTC, since the project file does not say which clock the files keep."""
    from fluxit.notes import NOTE_CODES
    r = _convert_patched(tmp_path, pf_subset=1, **_PF_DATES)
    assert _pf_window(r) == [f"{_PF_PFX}start = 2017-09-01 06:00",
                             f"{_PF_PFX}end = 2017-09-13 00:00"]
    c = _codes(r)["planar-fit-period-timezone"]
    assert len(c) == 1 and c[0].severity == "warn"
    assert dict(zip(c[0].ep_keys, c[0].ep_values)) == {
        "pf_start_date": "2017-09-01", "pf_start_time": "06:00",
        "pf_end_date": "2017-09-13", "pf_end_time": "00:00"}
    assert "UTC" in c[0].summary
    assert NOTE_CODES["planar-fit-period-timezone"].origin == "eddypro"


def test_planar_fit_period_is_not_carried_without_pf_subset(tmp_path):
    """EddyPro reads pf_start/pf_end only with pf_subset=1 and otherwise fits
    the whole record; the GUI writes dates either way."""
    r = _convert_patched(tmp_path, pf_subset=0, **_PF_DATES)
    assert _pf_window(r) == []
    assert "planar-fit-period-timezone" not in _codes(r)


@pytest.mark.parametrize("pf_mode", ["0", ""])
def test_planar_fit_period_is_not_carried_without_pf_mode(tmp_path, pf_mode):
    """With pf_mode other than 1 EddyPro reads its planar-fit file and never
    the dates (read_ini_rp.f90:420-424, 489), whatever pf_subset says."""
    r = _convert_patched(tmp_path, pf_subset=1, pf_mode=pf_mode, **_PF_DATES)
    assert _pf_window(r) == []
    assert "planar-fit-period-timezone" not in _codes(r)
    assert "planar-fit-refit" in _codes(r)


def test_planar_fit_period_with_an_offset_is_read_as_that_offset():
    """The remedy the caveat names: a window written with its offset is read
    at that offset, a naive one as UTC."""
    from fluxit.steps.flux.planar_fit_assessment import _parse_utc
    assert _parse_utc("2017-09-01 06:00+01:00") == _parse_utc("2017-09-01 05:00")
