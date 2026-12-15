"""The model cospectra and transfer functions of a half-hour (fluxit-221).

``assess_api.model_cospectra`` draws Moncrieff et al. (1997)'s model
cospectrum and the transfer functions the analytic correction multiplies;
``model_cospectra_set`` the same for a representative set of half-hours.
What they return must be what the correction integrates: the factor
integrated from the returned curves, by the correction's own rules, is the
factor the spectral correction step gives for the same half-hour.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from test_assess_api import site as site  # noqa: PLC0414

from fluxit import assess_api
from fluxit.model_cospectra import (
    CURVE_KEYS,
    GAS_LABELS,
    INPUT_KEYS,
    SONIC_LABELS,
    curves,
)
from fluxit.run import _slot_md_and_context
from fluxit.steps.flux import spectral_corrections as sc
from fluxit.steps.flux.cospectral_models import cospectrum_kaimal

M = "flux_computation.correct_spectral_attenuations"
MONCRIEFF = {M: "moncrieff97", f"{M}.anemometric": "moncrieff97",
             f"{M}.low_frequency": "analytic"}
FLUXES = ("H", "TAU", "co2", "h2o")


@pytest.fixture
def loaded(site):
    return assess_api.load(site["store"], 1800)


def _inputs(loaded, settings, i):
    """The half-hour's inputs as the step reads them, built here from the
    reduction's summary and the metadata timeline."""
    cfg = assess_api._cfg(loaded, settings)
    cfg["_slot_seconds"] = 1800
    t = int(assess_api._summary_epochs(loaded)[i])
    _flat, md, _ctx = _slot_md_and_context(loaded.metadata, SimpleNamespace(timestamp=t), cfg)
    row = loaded.summary.iloc[i]
    tu = {"ZL": assess_api._num(row["stability"]), "WS": assess_api._num(row["wind_speed"])}
    st = {}
    for name in ("T_SONIC@A", *(c[5:] for c in loaded.summary.columns
                               if c.startswith("mean_PA@"))):
        value = assess_api._num(row.get(f"mean_{name}"))
        if value is not None:
            st[name] = value
    return cfg, md, tu, st


def _step(cfg, md, tu, st, variable):
    """The spectral correction step's factor for the flux of ``variable``."""
    res = SimpleNamespace(anemometer_id="A", cv={"W@A": {variable: 1.0}}, tu=tu, st=st,
                          td={}, scf={}, scf_path={}, scf_reason={})
    sc.correct_spectral_attenuations_driver(cfg, md, res)
    return (res.scf.get("W@A") or {}).get(variable)


def _from_curves(d):
    """The factor integrated from the returned curves by the correction's
    rules: the low-pass by its left Riemann sum in df, the high-pass by the
    midpoint rule in ln f against the scalar model, each clamped, multiplied."""
    f = d["f"]
    low = sc._clamped_bpcf(sc._integrate_bpcf(f, d["model"], d["low_pass"]), "test")
    if not d["high_pass_applied"]:
        return low
    inp = d["inputs"]
    co = cospectrum_kaimal(f, inp["z"], inp["d"], inp["U"], inp["zL"], flux_type="scalar")
    hp, dl = d["high_pass"], np.diff(np.log(f))
    co_m, hp_m = 0.5 * (co[:-1] + co[1:]), 0.5 * (hp[:-1] + hp[1:])
    return low * sc._clamped_bpcf(np.sum(co_m * dl) / np.sum(hp_m * co_m * dl), "test")


# -- one half-hour ------------------------------------------------------------

def test_model_fluxes_are_the_sonic_ones_and_each_gas(loaded):
    fluxes = assess_api.model_fluxes(loaded)
    assert [*fluxes] == ["H", "TAU", "co2", "h2o"]
    assert fluxes["H"]["variable"] == "T_SONIC@A"
    assert fluxes["TAU"]["variable"] == "U@A"
    assert fluxes["co2"] == {"variable": "CO2_MIXING_RATIO@B", "analyser": "B",
                             "species": "CO2"}


@pytest.mark.parametrize("variant", [
    {},
    {f"{M}.low_frequency": "none"},
    {"raw.detrend_raw_data": "linear"},
    {"raw.detrend_raw_data": "running_mean"},
    {"raw.detrend_raw_data": "als"},
    {f"{M}.moncrieff97.diffusivity": "fuller66", f"{M}.moncrieff97.grid_fmax": "50"},
])
@pytest.mark.parametrize("flux", FLUXES)
def test_the_factor_from_the_curves_is_the_steps(loaded, flux, variant):
    settings = {**MONCRIEFF, **variant}
    for i in range(len(loaded.summary)):
        t = int(assess_api._summary_epochs(loaded)[i])
        d = assess_api.model_cospectra(loaded, settings, t, flux)
        step = _step(*_inputs(loaded, settings, i), d["variable"])
        assert d["refusal"] is None and d["missing"] == {}
        assert step is not None and math.isfinite(step)
        assert _from_curves(d) == step
        assert d["factor"] == step
        assert d["low_pass"] is not None
        # The product drawn is the transfer functions', times the high-pass
        # where the correction applies it.
        assert np.allclose(np.prod([*d["transfer_functions"].values()], axis=0),
                           d["low_pass"], rtol=1e-12, atol=0)
        expected = d["low_pass"] * (d["high_pass"] if d["high_pass_applied"] else 1.0)
        assert np.array_equal(d["product"], expected)
        assert np.array_equal(d["attenuated"], d["model"] * d["product"])


def test_a_closed_path_tube_is_a_named_curve_and_the_steps(loaded):
    """A laminar tube (low flow): the attenuation depends on the gas, the
    temperature and, with fuller66, the pressure; the curves still give the
    step's factor."""
    settings = {**MONCRIEFF, f"{M}.moncrieff97.diffusivity": "fuller66"}
    cfg, md, tu, st = _inputs(loaded, settings, 2)
    md["instrument.B"] = {**md["instrument.B"], "path_type": "closed", "tube_length": "50",
                          "tube_inner_diam": "4", "flow_rate": "1"}
    out = {}
    for var in ("CO2_MIXING_RATIO@B", "H2O_MIXING_RATIO@B"):
        d = curves(cfg, md, "A", tu, st, var, "B")
        assert [*d["transfer_functions"]] == [*GAS_LABELS]
        assert d["inputs"]["analyser"]["tube_length_m"] == pytest.approx(0.5)
        assert d["inputs"]["diffusivity"] == "fuller66"
        assert _from_curves(d) == d["factor"] == _step(cfg, md, tu, st, var)
        out[var] = d["transfer_functions"]["tube_attenuation"]
    # A laminar tube attenuates the two gases differently (their diffusivities).
    assert not np.allclose(out["CO2_MIXING_RATIO@B"], out["H2O_MIXING_RATIO@B"])


def test_the_sonic_fluxes_carry_the_sonic_transfer_function_squared(loaded):
    d = assess_api.model_cospectra(loaded, MONCRIEFF, int(loaded.summary["timestamp"].iloc[0]
                                                         .timestamp()), "TAU")
    assert d["kind"] == "momentum" and d["analyser"] is None
    assert [*d["transfer_functions"]] == [*SONIC_LABELS]
    inp = d["inputs"]
    assert np.array_equal(d["model"], cospectrum_kaimal(d["f"], inp["z"], inp["d"], inp["U"],
                                                        inp["zL"], flux_type="momentum"))


def test_the_curves_are_on_the_corrections_grid(loaded):
    t = int(assess_api._summary_epochs(loaded)[0])
    d = assess_api.model_cospectra(loaded, {**MONCRIEFF, f"{M}.moncrieff97.grid_nfreq": "300"},
                                   t, "co2")
    cfg = assess_api._cfg(loaded, {f"{M}.moncrieff97.grid_nfreq": "300"})
    assert np.array_equal(d["f"], sc._resolve_freq_grid(cfg))
    assert d["inputs"]["grid"] == {"n": 300, "f_min": d["f"][0], "f_max": d["f"][-1]}


def test_an_unnamed_method_is_the_one_a_run_names(loaded):
    """A project that names no spectral method: a run on this store (it has a
    reduction) corrects the gases in situ and H and TAU by moncrieff97, and
    the dict says so."""
    t = int(assess_api._summary_epochs(loaded)[0])
    gas = assess_api.model_cospectra(loaded, {}, t, "co2")
    assert gas["method"] == "in_situ" and gas["method_note"] is not None
    sonic = assess_api.model_cospectra(loaded, {}, t, "H")
    assert sonic["method"] == "moncrieff97" and sonic["method_note"] is None
    # The curves and the factor do not depend on the method named.
    assert gas["factor"] == assess_api.model_cospectra(loaded, {M: "moncrieff97"}, t,
                                                       "co2")["factor"]


def test_another_method_is_said(loaded):
    t = int(assess_api._summary_epochs(loaded)[0])
    d = assess_api.model_cospectra(loaded, {M: "in_situ"}, t, "co2")
    assert d["method"] == "in_situ"
    assert d["method_note"].startswith("The project corrects this flux by in_situ: ")
    assert d["factor"] is not None
    off = assess_api.model_cospectra(loaded, {M: "none"}, t, "co2")["method_note"]
    assert off.startswith("The project does not correct this flux spectrally: ")
    # H and TAU follow the anemometric key.
    assert assess_api.model_cospectra(loaded, {M: "in_situ"}, t, "H")["method"] == "moncrieff97"
    assert assess_api.model_cospectra(loaded, MONCRIEFF, t, "co2")["method_note"] is None


@pytest.mark.parametrize("column, value, flux, missing", [
    ("stability", float("nan"), "co2", "zL"),
    ("stability", float("nan"), "H", "zL"),
    ("wind_speed", 0.0, "TAU", "U"),
    ("mean_T_SONIC@A", float("nan"), "co2", "T"),
])
def test_a_half_hour_without_an_input_is_refused_by_name(loaded, column, value, flux,
                                                         missing):
    loaded.summary.loc[loaded.summary.index[1], column] = value
    t = int(assess_api._summary_epochs(loaded)[1])
    d = assess_api.model_cospectra(loaded, MONCRIEFF, t, flux)
    assert [*d["missing"]] == [missing]
    assert d["factor"] is None and d["factor_low_pass"] is None
    assert d["refusal"].startswith("No factor for this half-hour: ")
    assert f"{missing} is missing" in d["refusal"]
    # The step gives no factor either.
    assert _step(*_inputs(loaded, MONCRIEFF, 1), d["variable"]) is None
    # What the inputs allow is still drawn.
    assert (d["model"] is None) == (missing != "T")
    assert d["transfer_functions"]["sonic_response"] is not None


def test_a_gas_without_temperature_leaves_h_its_factor(loaded):
    loaded.summary.loc[loaded.summary.index[1], "mean_T_SONIC@A"] = float("nan")
    t = int(assess_api._summary_epochs(loaded)[1])
    assert assess_api.model_cospectra(loaded, MONCRIEFF, t, "H")["factor"] is not None


def test_an_unknown_half_hour_or_flux_is_an_error(loaded):
    t = int(assess_api._summary_epochs(loaded)[0])
    with pytest.raises(ValueError, match=rf"the nearest starts .* \({t}\)"):
        assess_api.model_cospectra(loaded, MONCRIEFF, t + 60, "co2")
    with pytest.raises(ValueError, match="its fluxes are H, TAU, co2, h2o"):
        assess_api.model_cospectra(loaded, MONCRIEFF, t, "ch4")


#: The keys a UI reads, written out: a change here is a change there.
CONTRACT = {
    "t", "flux", "variable", "analyser", "species", "kind", "method", "method_note", "f",
    "model", "transfer_functions", "labels", "low_pass", "high_pass", "high_pass_name",
    "high_pass_applied", "high_pass_note", "product", "attenuated", "factor_low_pass",
    "factor_high_pass", "factor", "inputs", "missing", "refusal"}
CONTRACT_INPUTS = {
    "z", "d", "z_minus_d", "U", "zL", "T", "P", "diffusivity", "detrending", "low_frequency",
    "slot_seconds", "sampling_frequency", "grid", "sonic", "analyser"}


def test_the_dict_is_the_apps_contract(loaded):
    """A UI reads these keys: a change here is a change there."""
    assert CURVE_KEYS | {"t", "flux"} == CONTRACT
    assert INPUT_KEYS == CONTRACT_INPUTS
    assert assess_api.MODEL_SET_KEYS == {"flux", "rule", "classes", "considered", "members"}
    t = int(assess_api._summary_epochs(loaded)[0])
    for flux in FLUXES:
        d = assess_api.model_cospectra(loaded, MONCRIEFF, t, flux)
        assert set(d) == CONTRACT
        assert set(d["inputs"]) == CONTRACT_INPUTS
        assert d["t"] == t and d["flux"] == flux
        assert d["missing"] == {} and d["refusal"] is None
        assert isinstance(d["high_pass_applied"], bool)
        assert all(isinstance(v, str) for v in d["labels"].values())
        assert set(d["inputs"]["sonic"]) == {"id", "model", "response_time_s",
                                             "path_length_m"}
        if flux in ("H", "TAU"):
            assert d["inputs"]["analyser"] is None
        else:
            assert set(d["inputs"]["analyser"]) == {
                "id", "model", "path_type", "response_time_s", "path_length_m",
                "path_width_m", "horizontal_separation_m", "vertical_separation_m",
                "tube_length_m", "tube_inner_diameter_m", "flow_rate_m3_s"}
        assert set(d["labels"]) == set(d["transfer_functions"])
        for key in ("model", "low_pass", "high_pass", "product", "attenuated",
                    *(f"tf:{k}" for k in d["transfer_functions"])):
            curve = d["transfer_functions"][key[3:]] if key.startswith("tf:") else d[key]
            assert curve.shape == d["f"].shape, key
        assert d["high_pass_name"] == "block_average"
        assert isinstance(d["factor"], float)
    members = assess_api.model_cospectra_set(loaded, MONCRIEFF, "co2")["members"]
    assert members and all(set(m) == CONTRACT | {"class", "why"} for m in members)


# -- the representative set -----------------------------------------------------

def _shape(loaded, zl, u):
    loaded.summary.loc[:, "stability"] = zl
    loaded.summary.loc[:, "wind_speed"] = u


def test_the_set_spans_the_classes_and_wind_speeds(loaded):
    # unstable: slots 0-3 (by wind speed 1, 2, 0, 3); near-neutral: 4; stable: 5
    _shape(loaded, [-0.5, -0.3, -0.2, -0.4, 0.05, 0.5], [3.0, 1.0, 2.0, 4.0, 2.0, 2.0])
    out = assess_api.model_cospectra_set(loaded, MONCRIEFF, "co2")
    assert set(out) == assess_api.MODEL_SET_KEYS
    assert out["rule"] == assess_api.MODEL_SET_RULE
    assert out["classes"] == {"unstable": 4, "near-neutral": 1, "stable": 1}
    assert out["considered"] == 6
    epochs = assess_api._summary_epochs(loaded)
    # Nearest rank of 10, 50 and 90 % of four: the 1st, 3rd and 4th by speed.
    assert [m["t"] for m in out["members"]] == [int(epochs[i]) for i in (1, 0, 3, 4, 5)]
    assert [m["class"] for m in out["members"]] == ["unstable"] * 3 + ["near-neutral", "stable"]
    assert out["members"][0]["why"].startswith("unstable (z/L below -0.1; z/L = -0.3); "
                                               "the class's low wind speed")
    assert "1.00 m/s, 1 of 4 by wind speed" in out["members"][0]["why"]
    assert "median" in out["members"][1]["why"] and "high" in out["members"][2]["why"]
    for m in out["members"]:
        assert set(m) == CURVE_KEYS | {"t", "flux", "class", "why"}
        one = assess_api.model_cospectra(loaded, MONCRIEFF, m["t"], "co2")
        assert m["factor"] == one["factor"]
        assert np.array_equal(m["attenuated"], one["attenuated"])


def test_the_set_leaves_out_what_a_flux_cannot_draw(loaded):
    _shape(loaded, [-0.5, -0.3, float("nan"), -0.4, 0.05, 0.5], [3.0, 0.0, 2.0, 4.0, 2.0, 2.0])
    loaded.summary.loc[loaded.summary.index[3], "mean_T_SONIC@A"] = float("nan")
    gas = assess_api.model_cospectra_set(loaded, MONCRIEFF, "co2")
    sonic = assess_api.model_cospectra_set(loaded, MONCRIEFF, "H")
    assert gas["considered"] == 3 and sonic["considered"] == 4
    assert all(m["factor"] is not None for m in gas["members"] + sonic["members"])
