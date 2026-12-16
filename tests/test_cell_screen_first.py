"""The cell temperature and pressure are screened before the steps that read
them (task 098).

The drift correction takes the cell's T/P as the state of its operating
point, and the closed-path MD->MF conversion multiplies by RT/p sample by
sample. The plausibility screen's cell part runs ahead of both, under the
screen's own switch; the gases keep their screen after the drift correction.
The pipeline's steps are run in their real order, from the cell screen to the
MF->MR conversion, on a closed-path slot built by the drift tests.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_concentration_drift import P_PA, _biased_frame, _cfg, _md

from fluxit.steps.raw.filter_physical_thresholds import (
    filter_physical_thresholds_driver,
)
from fluxit.steps.raw.pipeline import RAW_PIPELINE, reduction_steps

SPIKES = [100, 200, 300]


def _labels(steps):
    return [s.label or s.name for s in steps]


def _through_conversion():
    """RAW_PIPELINE's steps from the cell screen to the MF->MR conversion."""
    labels = _labels(RAW_PIPELINE)
    first = labels.index("filter_physical_thresholds_cell")
    last = labels.index("convert_gas_mf_to_mr")
    return RAW_PIPELINE[first:last + 1]


def _run(d, cfg, md):
    """Run the steps in order; return what the drift correction and the
    conversion were handed (copies) and the results."""
    res = SimpleNamespace(raw={})
    seen: dict[str, pd.DataFrame] = {}
    for step in _through_conversion():
        seen[step.label or step.name] = d.copy()
        cfg, md, d, res = step.driver(cfg, md, d, res, **step.kwargs)
    return d, res, seen


def test_the_cell_part_runs_ahead_of_its_readers_in_both_phases():
    for steps in (RAW_PIPELINE, reduction_steps()):
        labels = _labels(steps)
        cell = labels.index("filter_physical_thresholds_cell")
        assert cell < labels.index("correct_concentration_drift")
        assert cell < labels.index("convert_gas_mf_to_mr")
        # the rest of the screen keeps its place, after the drift correction
        assert labels.index("filter_physical_thresholds") > labels.index(
            "correct_concentration_drift")
    screens = [s for s in RAW_PIPELINE if s.name == "filter_physical_thresholds"]
    assert [dict(s.kwargs) for s in screens] == [{"part": "cell"}, {"part": "rest"}]
    # one switch for both
    assert {s.method_key for s in screens} == {"raw.filter_physical_thresholds"}


@pytest.mark.parametrize("bad", [0.0, 500.0])      # kPa: a dead transducer, a wild one
def test_the_drift_correction_sees_a_pressure_spike_removed(tmp_path, bad):
    clean, col, *_ = _biased_frame(form="MD")
    d = clean.copy()
    d.loc[SPIKES, "PRESS_CELL@B"] = bad

    _, res, seen = _run(d, _cfg(tmp_path), _md())
    handed = seen["correct_concentration_drift"]["PRESS_CELL@B"]
    assert handed.loc[SPIKES].isna().all()
    assert handed.notna().sum() == len(d) - len(SPIKES)
    assert res.raw["nrex.abslim.PRESS_CELL@B"] == len(SPIKES)

    # the gain is the clean slot's: the cell is constant, so the mean of
    # what is left is the true pressure
    _, res_clean, _ = _run(clean.copy(), _cfg(tmp_path), _md())
    gain = res.raw["drift_correction"][col]["gain"]
    assert gain == pytest.approx(res_clean.raw["drift_correction"][col]["gain"], rel=1e-12)
    assert res.raw["drift_correction"][col]["state"] == "cell"


def test_a_temperature_spike_is_removed_before_the_drift_correction(tmp_path):
    clean, col, *_ = _biased_frame(form="MF")
    d = clean.copy()
    d.loc[SPIKES, "T_CELL@B"] = 150.0                # degC: above any cell
    _, res, seen = _run(d, _cfg(tmp_path), _md())
    assert seen["correct_concentration_drift"]["T_CELL@B"].loc[SPIKES].isna().all()
    _, res_clean, _ = _run(clean.copy(), _cfg(tmp_path), _md())
    assert res.raw["drift_correction"][col]["gain"] == pytest.approx(
        res_clean.raw["drift_correction"][col]["gain"], rel=1e-12)


def test_the_md_to_mf_conversion_sees_the_spike_removed(tmp_path):
    """A screened cell sample is a missing one: its gas sample has no MF,
    and every other sample converts as in the clean slot."""
    clean, col, *_ = _biased_frame(form="MD")
    d = clean.copy()
    d.loc[SPIKES, "PRESS_CELL@B"] = 500.0
    cfg = {"raw.correct_concentration_drift": "none"}
    out, _, seen = _run(d, cfg, _md())
    assert seen["convert_gas_mf_to_mr"]["PRESS_CELL@B"].loc[SPIKES].isna().all()
    out_clean, _, _ = _run(clean.copy(), cfg, _md())

    gas = "CO2_MIXING_RATIO@B"
    assert gas in out.columns and col not in out.columns
    assert out[gas].loc[SPIKES].isna().all()
    keep = out.index.difference(SPIKES)
    np.testing.assert_array_equal(out[gas].loc[keep].to_numpy(),
                                  out_clean[gas].loc[keep].to_numpy())


def test_with_the_switch_off_neither_pass_runs(tmp_path):
    clean, *_ = _biased_frame(form="MD")
    d = clean.copy()
    d.loc[SPIKES, "PRESS_CELL@B"] = 500.0
    cfg = _cfg(tmp_path)
    cfg["raw.filter_physical_thresholds"] = "none"
    out, res, seen = _run(d, cfg, _md())
    # the drift correction and the conversion read the spike as it is
    assert (seen["correct_concentration_drift"]["PRESS_CELL@B"].loc[SPIKES] == 500.0).all()
    assert (seen["convert_gas_mf_to_mr"]["PRESS_CELL@B"].loc[SPIKES] == 500.0).all()
    assert np.isfinite(out["CO2_MIXING_RATIO@B"].loc[SPIKES]).all()
    assert not any(k.startswith("nrex.abslim.") for k in res.raw)
    # ... and the later pass screens nothing either
    cfg, _, after, res = filter_physical_thresholds_driver(cfg, _md(), out, res, part="rest")
    assert (after["PRESS_CELL@B"].loc[SPIKES] == 500.0).all()
    assert "physical_threshold_filtered_total" not in res.raw


def test_a_cell_emptied_for_the_slot_is_a_missing_cell(tmp_path):
    """A dead transducer reads zero all slot: the screen empties the column
    and the drift correction takes the ambient chain, as for no cell column."""
    clean, col, *_ = _biased_frame(form="MF")
    d = clean.copy()
    d["PRESS_CELL@B"] = 0.0
    d["PA"] = P_PA
    d.attrs["_units_current"] = {**d.attrs.get("_units_current", {}), "PA": "Pa"}
    d["TA"] = 293.15
    d.attrs["_units_current"]["TA"] = "K"
    _, res, seen = _run(d, _cfg(tmp_path), _md())
    assert seen["correct_concentration_drift"]["PRESS_CELL@B"].isna().all()
    info = res.raw["drift_correction"][col]
    assert info["state"] != "cell"
    assert np.isfinite(info["gain"])


def test_a_gas_spike_is_still_screened_after_the_drift_correction(tmp_path):
    clean, col, *_ = _biased_frame(form="MF")
    d = clean.copy()
    d.loc[SPIKES, col] = 0.5                         # mol/mol: no CO2 is that
    d.loc[[400, 500], "PRESS_CELL@B"] = 0.0          # and two cell samples
    cfg = _cfg(tmp_path)
    out, res, seen = _run(d, cfg, _md())
    # the cell pass leaves the gas alone: the drift correction sees the spike
    assert (seen["correct_concentration_drift"][col].loc[SPIKES] == 0.5).all()
    assert not any(k.startswith("nrex.abslim.CO2") for k in res.raw)

    # the later pass, where it always stood, screens the gas
    gas = "CO2_MIXING_RATIO@B"
    _, _, out, res = filter_physical_thresholds_driver(cfg, _md(), out, res, part="rest")
    assert out[gas].loc[SPIKES].isna().all()
    assert res.raw[f"nrex.abslim.{gas}"].magnitude == len(SPIKES)
    # the cell columns are not screened twice: the later pass does not
    # recount them, and the total counts the whole screen once
    assert res.raw["nrex.abslim.PRESS_CELL@B"].magnitude == 2
    assert res.raw["physical_threshold_filtered_total"].magnitude == len(SPIKES) + 2
