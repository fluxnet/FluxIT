"""Golden values: the spectral correction factors and the fluxes they move.

Pinned from the code at 5955934 (fluxit-157), before the spectral driver was
split into per-flux parts, so that the split -- and fluxit-158's method per
variable, wherever no per-variable key is set -- is shown to move nothing.
The cases fluxit-162 and fluxit-163 changed on purpose say so where they are
pinned. fluxit-241 added a path and reason to every analytic factor
(``_analytic``) and moved no number.
Until then no unit test pinned a moncrieff97 or massman00 gas factor; only the
hand-run e2e comparisons against EddyPro did (fluxit-148).

The slot is synthetic and fully described: a sonic ``A`` with a path length
and a response time, a closed-path analyser ``B`` (tube, flow, separation,
bandwidth; a laminar flow, so the tube term differs by species) logging CO2,
H2O and CH4 mixing ratios, and an open-path analyser
``C`` logging a CO2 molar density. in_situ runs on an assessment held in
memory (CO2 and CH4 cut-offs, an H2O fc(RH) model, both Ibrom branches) and
on a slot cospectrum handed in as the orchestrator hands it in.

Each case pins every factor in ``res.scf``, every path and reason the
correction and the flux step write, and the final gas fluxes, H, LE and TAU.
Floats are compared at the relative tolerance of ``pinned``: CI runs three
operating systems, whose numpy may sum in another order; the bit-for-bit proof
of a refactor is its old-vs-new run comparison, not this file.
"""
from __future__ import annotations

import math

import numpy as np
import pinned
import pytest

from fluxit.aggregates import SonicResults
from fluxit.run import _final_fx_value
from fluxit.steps.flux import fluxes, spectral_corrections
from fluxit.steps.flux.fluxes import fluxes_driver
from fluxit.steps.flux.spectral_assessment import (
    CorrectionFactorModel,
    FcRhModel,
    SpectralAssessmentConfig,
    SpectralAssessmentResult,
    TFParams,
)
from fluxit.steps.flux.spectral_corrections import correct_spectral_attenuations_driver

CO2, H2O, CH4 = "CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B", "CH4_MIXING_RATIO@B"
CO2_OP = "CO2_MOLAR_DENSITY@C"
T, U, V, W = "T_SONIC@A", "U@A", "V@A", "W@A"
METHOD = "flux_computation.correct_spectral_attenuations"


def _slot(*, no_ta: bool = False) -> tuple[dict, SonicResults]:
    res = SonicResults(anemometer_id="A")
    w_row = {CO2: -5e-6, H2O: 1.5e-4, CH4: 2e-8, CO2_OP: -2e-4,
             T: 0.12, U: -0.08, V: 0.01}
    res.cv = {W: dict(w_row), **{k: {W: v} for k, v in w_row.items()}}
    res.tu = {"WS": 2.5, "ZL": -0.15}
    res.st = {T: 293.15, CO2: 4.1e-4, H2O: 0.012, CH4: 1.9e-6, CO2_OP: 0.0165,
              "PA": 98000.0}
    if no_ta:
        del res.st[T]
    res.td = {"RHO_CP": 1200.0, "RHO_DRY": 40.0, "RHO_WET": 41.0, "RHO_AIR": 1.2,
              "LAMBDA": 2.45e6, "TA": 293.15, "Q": 0.008, "SIGMA": 0.012,
              "RHO_W": 0.01}
    md = {
        "z": {"A": 3.5}, "d": 0.4,
        "Site": {"sampling_frequency": 10.0, "elevation": 250.0},
        "_slot_epoch_utc": 1_700_000_000,
        "instrument.A": {"model": "custom", "type": "anemometer",
                         "path_length": 100, "hpath_length": 58,
                         "response_time": 50},
        "instrument.B": {"model": "custom", "type": "gas_analyzer",
                         "path_type": "closed", "path_length": 125,
                         "path_width": 9, "response_time": 100,
                         "tube_length": 71.1, "tube_inner_diam": 5.33,
                         "flow_rate": 6, "offset_east": 10, "offset_north": 15,
                         "offset_vertical": 0, "bandwidth": 0.016},
        "instrument.C": {"model": "custom", "type": "gas_analyzer",
                         "path_type": "open", "path_length": 125,
                         "path_width": 9, "response_time": 100,
                         "offset_east": -20, "offset_north": 5,
                         "offset_vertical": -10, "bandwidth": 0.016},
    }
    return md, res


def _assessment() -> SpectralAssessmentResult:
    tf = {("co2", 0): TFParams(fc=1.5, Fn=1.0, tf_model="iir"),
          ("ch4", 0): TFParams(fc=0.9, Fn=1.0, tf_model="iir")}
    return SpectralAssessmentResult(
        tf_params=tf, h2o_fc_model=FcRhModel(A=0.0, B=-0.02, C=math.log(2.0)),
        ibrom_stable=CorrectionFactorModel(c1=0.05, c2=0.3),
        ibrom_unstable=CorrectionFactorModel(c1=0.04, c2=0.2),
        config=SpectralAssessmentConfig(sampling_frequency=10.0),
        classification_mode="static")


def _spectra_row() -> dict:
    f = np.logspace(-3, np.log10(5), 80)
    return {"freq_bins": f, "CoFull_w_ts": 10.0 * f / (1 + 10 * f) ** 1.7}


def _cfg(method: str, *, lf: str = "none", detrend: str | None = None) -> dict:
    cfg = {METHOD: method, f"{METHOD}.low_frequency": lf,
           "_slot_seconds": 1800, "raw.sample_hz": 10,
           "_spectral_assessment_cache": _assessment(),
           "_in_situ_column_map": {"Co_w_Ts": "Co_w_ts"},
           "_slot_spectra_row": _spectra_row()}
    if detrend:
        cfg["raw.detrend_raw_data"] = detrend
    return cfg


def _observe(method: str, *, lf: str = "none", detrend: str | None = None,
             no_ta: bool = False, policy: str | None = None) -> dict:
    """Run the correction and the flux step on the slot; every pinned value."""
    md, res = _slot(no_ta=no_ta)
    cfg = _cfg(method, lf=lf, detrend=detrend)
    if policy:
        cfg[f"{METHOD}.failure_policy"] = policy
    correct_spectral_attenuations_driver(cfg, md, res)
    out: dict = {f"scf {k}": v for k, v in res.scf.get(W, {}).items()}
    out["scf keys"] = sorted(res.scf)
    fluxes_driver(cfg, md, res)
    out.update({f"path {k}": v for k, v in res.scf_path.get(W, {}).items()})
    out.update({f"reason {k}": v for k, v in res.scf_reason.get(W, {}).items()})
    out.update({f"flux {k}": _final_fx_value(e) for k, e in res.fx["matter"].items()})
    out["flux H"] = _final_fx_value(res.fx["energy"]["H"])
    out["flux LE"] = res.fx["energy"][H2O]["humidity"]["LE"]
    out["flux TAU"] = res.tu["raw"]["tau"]
    return out


def _same(got: dict, want: dict) -> None:
    assert list(got) == list(want)
    for key, value in want.items():
        if isinstance(value, float):
            assert got[key] == pinned.approx(value), key
        else:
            assert got[key] == value, key


@pytest.fixture(autouse=True)
def _fresh_warnings():
    fluxes._UNCORRECTED_WARNED.clear()
    yield
    fluxes._UNCORRECTED_WARNED.clear()


CASES = {
    "moncrieff97": {"method": "moncrieff97"},
    "moncrieff97 high-pass": {"method": "moncrieff97", "lf": "analytic"},
    "moncrieff97 no TA": {"method": "moncrieff97", "lf": "analytic", "no_ta": True},
    "massman00": {"method": "massman00"},
    "massman00 high-pass": {"method": "massman00", "lf": "analytic"},
    "massman00 linear high-pass": {"method": "massman00", "lf": "analytic",
                                   "detrend": "linear"},
    "in_situ": {"method": "in_situ"},
    "in_situ high-pass": {"method": "in_situ", "lf": "analytic"},
    "in_situ no TA": {"method": "in_situ", "lf": "analytic", "no_ta": True},
    "false is off": {"method": "false", "lf": "analytic"},
    "unknown value": {"method": "bogus", "lf": "analytic"},
}

def _analytic(method: str, *variables: str) -> list[tuple[str, str, str]]:
    """An analytic factor's path is its method, its reason ``analytic``
    (fluxit-241)."""
    return [(v, method, "analytic") for v in variables]


def _declined(reason: str, *variables: str) -> list[tuple[str, str, str]]:
    return [(v, "uncorrected", reason) for v in variables]


def _labels(*rows: tuple[str, str, str]) -> dict:
    """Every ``path`` then every ``reason``, in the order the factors were
    labelled, as ``_observe`` reads them."""
    return {**{f"path {v}": p for v, p, _ in rows},
            **{f"reason {v}": r for v, _, r in rows}}


GOLDEN: dict[str, dict] = {
    "moncrieff97": {
        "scf CO2_MIXING_RATIO@B": 1.0999200828065907,
        "scf H2O_MIXING_RATIO@B": 1.0947458070222356,
        "scf CH4_MIXING_RATIO@B": 1.0958138306703435,
        "scf CO2_MOLAR_DENSITY@C": 1.101073601469239,
        "scf T_SONIC@A": 1.0300952342156786,
        "scf U@A": 1.011597510171228,
        "scf keys": ["W@A"],
        **_labels(*_analytic("moncrieff97", CO2, H2O, CH4, CO2_OP), *_analytic("moncrieff97", T, U)),
        "flux CO2_MIXING_RATIO@B": -0.00021998401656131815,
        "flux H2O_MIXING_RATIO@B": 0.006568474842133413,
        "flux CH4_MIXING_RATIO@B": 8.766510645362749e-07,
        "flux CO2_MOLAR_DENSITY@C": -0.00021145372890021147,
        "flux H": 130.1113198168959,
        "flux LE": 289.91563796227365,
        "flux TAU": -0.09785195389025163,
    },
    "moncrieff97 high-pass": {
        "scf CO2_MIXING_RATIO@B": 1.102476240146525,
        "scf H2O_MIXING_RATIO@B": 1.0972899396130704,
        "scf CH4_MIXING_RATIO@B": 1.098360445292855,
        "scf CO2_MOLAR_DENSITY@C": 1.1036324395268384,
        "scf T_SONIC@A": 1.0324891222216626,
        "scf U@A": 1.0139484104239858,
        "scf keys": ["W@A"],
        **_labels(*_analytic("moncrieff97", CO2, H2O, CH4, CO2_OP), *_analytic("moncrieff97", T, U)),
        "flux CO2_MIXING_RATIO@B": -0.000220495248029305,
        "flux H2O_MIXING_RATIO@B": 0.006583739637678422,
        "flux CH4_MIXING_RATIO@B": 8.78688356234284e-07,
        "flux CO2_MOLAR_DENSITY@C": -0.00021194513642120658,
        "flux H": 130.4136917895122,
        "flux LE": 290.58938689869456,
        "flux TAU": -0.09807594072389127,
    },
    # fluxit-162: H and TAU have their own gate, without TA, so they are
    # corrected here (the high-pass case's factors); the gases still need TA.
    # The open-path CO2 moves with H, which its WPL thermal term uses.
    "moncrieff97 no TA": {
        "scf T_SONIC@A": 1.0324891222216626,
        "scf U@A": 1.0139484104239858,
        "scf keys": ["W@A"],
        **_labels(*_analytic("moncrieff97", T, U),
                *_declined("not_computed", CO2, H2O, CH4, CO2_OP)),
        "flux CO2_MIXING_RATIO@B": -0.0002,
        "flux H2O_MIXING_RATIO@B": 0.005999999999999999,
        "flux CH4_MIXING_RATIO@B": 8e-07,
        "flux CO2_MOLAR_DENSITY@C": -0.00019138143783435478,
        "flux H": 131.97954828698846,
        "flux LE": 264.824616,
        "flux TAU": -0.09807594072389127,
    },
    "massman00": {
        "scf CO2_MIXING_RATIO@B": 1.0450143719920642,
        "scf H2O_MIXING_RATIO@B": 1.0450143719920642,
        "scf CH4_MIXING_RATIO@B": 1.0450143719920642,
        "scf CO2_MOLAR_DENSITY@C": 1.0496638763501769,
        "scf T_SONIC@A": 1.0300952342156786,
        "scf U@A": 1.011597510171228,
        "scf keys": ["W@A"],
        **_labels(*_analytic("massman00", CO2, H2O, CH4, CO2_OP), *_analytic("moncrieff97", T, U)),
        "flux CO2_MIXING_RATIO@B": -0.00020900287439841285,
        "flux H2O_MIXING_RATIO@B": 0.006270086231952385,
        "flux CH4_MIXING_RATIO@B": 8.360114975936513e-07,
        "flux CO2_MOLAR_DENSITY@C": -0.00020125499645161056,
        "flux H": 130.9117344433261,
        "flux LE": 276.74552977727956,
        "flux TAU": -0.09785195389025163,
    },
    # fluxit-163: a massman00 factor holds its own high-pass (Massman's a and
    # b terms), so low_frequency = analytic no longer multiplies the separate
    # high-pass factor into it: the gases' factors are the plain massman00
    # case's (-0.2319 %), and their fluxes and LE move with them. H and TAU
    # are moncrieff97 here (the anemometric key unset) and keep the high-pass
    # factor; H moves +0.0298 % through its humidity term.
    "massman00 high-pass": {
        "scf CO2_MIXING_RATIO@B": 1.0450143719920642,
        "scf H2O_MIXING_RATIO@B": 1.0450143719920642,
        "scf CH4_MIXING_RATIO@B": 1.0450143719920642,
        "scf CO2_MOLAR_DENSITY@C": 1.0496638763501769,
        "scf T_SONIC@A": 1.0324891222216626,
        "scf U@A": 1.0139484104239858,
        "scf keys": ["W@A"],
        **_labels(*_analytic("massman00", CO2, H2O, CH4, CO2_OP), *_analytic("moncrieff97", T, U)),
        "flux CO2_MIXING_RATIO@B": -0.00020900287439841285,
        "flux H2O_MIXING_RATIO@B": 0.006270086231952385,
        "flux CH4_MIXING_RATIO@B": 8.360114975936513e-07,
        "flux CO2_MOLAR_DENSITY@C": -0.000201238893302886,
        "flux H": 131.25505357413414,
        "flux LE": 276.74552977727956,
        "flux TAU": -0.09807594072389127,
    },
    # fluxit-163: as above; the linear detrend's separate high-pass factor
    # (-0.6475 %) is gone from the gases, Massman's t_det = T/5.3 stays.
    "massman00 linear high-pass": {
        "scf CO2_MIXING_RATIO@B": 1.0519347523458686,
        "scf H2O_MIXING_RATIO@B": 1.0519347523458686,
        "scf CH4_MIXING_RATIO@B": 1.0519347523458686,
        "scf CO2_MOLAR_DENSITY@C": 1.0566461411282795,
        "scf T_SONIC@A": 1.0368090832184635,
        "scf U@A": 1.0181907966065877,
        "scf keys": ["W@A"],
        **_labels(*_analytic("massman00", CO2, H2O, CH4, CO2_OP), *_analytic("moncrieff97", T, U)),
        "flux CO2_MIXING_RATIO@B": -0.00021038695046917373,
        "flux H2O_MIXING_RATIO@B": 0.006311608514075212,
        "flux CH4_MIXING_RATIO@B": 8.41547801876695e-07,
        "flux CO2_MOLAR_DENSITY@C": -0.00020259470739783308,
        "flux H": 131.7632184696359,
        "flux LE": 278.5782168470498,
        "flux TAU": -0.09848016238959398,
    },
    # fluxit-162: the in_situ cases no longer label H and TAU direct /
    # in_bounds; their factors are the anemometric key's moncrieff97, as before.
    "in_situ": {
        "scf CO2_MIXING_RATIO@B": 1.1245907703343334,
        "scf H2O_MIXING_RATIO@B": 1.2683308120801287,
        "scf CH4_MIXING_RATIO@B": 1.0909090909090908,
        "scf CO2_MOLAR_DENSITY@C": 1.1245907703343334,
        "scf T_SONIC@A": 1.0300952342156786,
        "scf U@A": 1.011597510171228,
        "scf keys": ["W@A"],
        **_labels((CO2, "direct", "in_bounds"), (H2O, "direct", "in_bounds"),
                (CH4, "ibrom", "low_flux"), (CO2_OP, "direct", "in_bounds"),
                *_analytic("moncrieff97", T, U)),
        "flux CO2_MIXING_RATIO@B": -0.0002249181540668667,
        "flux H2O_MIXING_RATIO@B": 0.007609984872480771,
        "flux CH4_MIXING_RATIO@B": 8.727272727272726e-07,
        "flux CO2_MOLAR_DENSITY@C": -0.000215866713477863,
        "flux H": 127.31751390936464,
        "flux LE": 335.88522027008827,
        "flux TAU": -0.09785195389025163,
    },
    "in_situ high-pass": {
        "scf CO2_MIXING_RATIO@B": 1.1272042610751127,
        "scf H2O_MIXING_RATIO@B": 1.2712783472378564,
        "scf CH4_MIXING_RATIO@B": 1.0934443071702695,
        "scf CO2_MOLAR_DENSITY@C": 1.1272042610751127,
        "scf T_SONIC@A": 1.0324891222216626,
        "scf U@A": 1.0139484104239858,
        "scf keys": ["W@A"],
        **_labels((CO2, "direct", "in_bounds"), (H2O, "direct", "in_bounds"),
                (CH4, "ibrom", "low_flux"), (CO2_OP, "direct", "in_bounds"),
                *_analytic("moncrieff97", T, U)),
        "flux CO2_MIXING_RATIO@B": -0.00022544085221502255,
        "flux H2O_MIXING_RATIO@B": 0.007627670083427138,
        "flux CH4_MIXING_RATIO@B": 8.747554457362155e-07,
        "flux CO2_MOLAR_DENSITY@C": -0.0002163683765465979,
        "flux H": 127.61339322166086,
        "flux LE": 336.66580013637997,
        "flux TAU": -0.09807594072389127,
    },
    "in_situ no TA": {
        "scf CO2_MIXING_RATIO@B": 1.1272042610751127,
        "scf H2O_MIXING_RATIO@B": float("nan"),
        "scf CH4_MIXING_RATIO@B": 1.0934443071702695,
        "scf CO2_MOLAR_DENSITY@C": 1.1272042610751127,
        "scf T_SONIC@A": 1.0324891222216626,
        "scf U@A": 1.0139484104239858,
        "scf keys": ["W@A"],
        **_labels((CO2, "direct", "in_bounds"), (H2O, "uncorrected", "no_fc"),
                (CH4, "ibrom", "low_flux"), (CO2_OP, "direct", "in_bounds"),
                *_analytic("moncrieff97", T, U)),
        "flux CO2_MIXING_RATIO@B": -0.00022544085221502255,
        "flux H2O_MIXING_RATIO@B": 0.005999999999999999,
        "flux CH4_MIXING_RATIO@B": 8.747554457362155e-07,
        "flux CO2_MOLAR_DENSITY@C": -0.00021682229004937732,
        "flux H": 131.97954828698846,
        "flux LE": 264.824616,
        "flux TAU": -0.09807594072389127,
    },
    # fluxit-162: `false` is an off word (config.STEP_OFF), as every other
    # step reads it. Until then it was an unknown value: its gases took a
    # factor of 1 times the high-pass factor and H and TAU were corrected.
    "false is off": {
        "scf keys": [],
        "flux CO2_MIXING_RATIO@B": -0.0002,
        "flux H2O_MIXING_RATIO@B": 0.005999999999999999,
        "flux CH4_MIXING_RATIO@B": 8e-07,
        "flux CO2_MOLAR_DENSITY@C": -0.00019159998488658055,
        "flux H": 127.32012513353516,
        "flux LE": 264.824616,
        "flux TAU": -0.09674709297958257,
    },
    # fluxit-162: an unknown value declines every gas (unknown_method) and
    # publishes it uncorrected; H and TAU take the anemometric default,
    # moncrieff97 (the run-wide method is not off), times the high-pass factor.
    "unknown value": {
        "scf CO2_MIXING_RATIO@B": float("nan"),
        "scf H2O_MIXING_RATIO@B": float("nan"),
        "scf CH4_MIXING_RATIO@B": float("nan"),
        "scf CO2_MOLAR_DENSITY@C": float("nan"),
        "scf T_SONIC@A": 1.0324891222216626,
        "scf U@A": 1.0139484104239858,
        "scf keys": ["W@A"],
        **_labels(*_declined("unknown_method", CO2, H2O, CH4, CO2_OP), *_analytic("moncrieff97", T, U)),
        "flux CO2_MIXING_RATIO@B": -0.0002,
        "flux H2O_MIXING_RATIO@B": 0.005999999999999999,
        "flux CH4_MIXING_RATIO@B": 8e-07,
        "flux CO2_MOLAR_DENSITY@C": -0.00019138143783435478,
        "flux H": 131.97954828698846,
        "flux LE": 264.824616,
        "flux TAU": -0.09807594072389127,
    },
}


@pytest.mark.parametrize("case", list(CASES))
def test_golden(case):
    _same(_observe(**CASES[case]), GOLDEN[case])


@pytest.mark.parametrize(("alias", "method"), [("moncrieff", "moncrieff97"),
                                               ("massman", "massman00"),
                                               ("IN_SITU", "in_situ"),
                                               ("MONCRIEFF97", "moncrieff97")])
def test_an_alias_computes_its_method(alias, method):
    _same(_observe(alias, lf="analytic"), GOLDEN[f"{method} high-pass"])


@pytest.mark.parametrize("method", ["none", "off", "skip", "", "false", "no", "0", " None "])
def test_an_off_value_computes_nothing(method):
    got = _observe(method, lf="analytic")
    assert got["scf keys"] == []
    assert not [k for k in got if k.startswith(("path ", "reason "))]


@pytest.mark.parametrize("method", ["moncrieff97", "massman00", "in_situ"])
def test_a_failure_drops_every_factor_of_the_half_hour(monkeypatch, method):
    # H and TAU are computed after every gas: a failure there leaves no
    # factor at all, the gases' included, under every method.
    def boom(*_a, **_k):
        raise RuntimeError("boom")
    monkeypatch.setattr(spectral_corrections, "_analytic_anemometric_bpcf", boom)
    got = _observe(method, lf="analytic", policy="skip")
    assert got["scf keys"] == []
    with pytest.raises(RuntimeError, match="boom"):
        _observe(method, lf="analytic")
