"""A declared nominal time lag keeps its sign (fluxit-242), and any declared
nominal lifts a closed path's floor of 0 (fluxit-244).

A station whose records lead w by a fixed offset (csi-week's gases, by
0.11-0.38 s, fluxit-232) declares a negative nominal. The search window is
placed round it, an open path's centred on it. A closed path's floor of 0 --
a closed path cannot see the air before the sonic does -- goes wherever a
nominal is declared, of either sign: an artificial shift in the data can put
the gas anywhere against w, and the declaration is how a station accounts
for it (Grey, 24 Nov). A nominal fluxit estimates from the tube is no
declaration and keeps the floor; with no nominal at all nothing changes.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fluxit.steps.flux.timelag_io import pipeline_lags
from fluxit.steps.raw import compensate_timelag as TL

FS = 20.0
N = 12000
CO2 = "CO2_MIXING_RATIO@B"
H2O = "H2O_MIXING_RATIO@B"


def _ar1(n, seed, phi=0.95):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x / x.std()


def _slot(lag=-3, seed=0):
    """CO2 and H2O shifted by ``lag`` samples from w: negative, the gases
    record each eddy before w does (positive lag: the gas behind w)."""
    rng = np.random.default_rng(seed)
    w = _ar1(N, seed + 1)
    co2 = 400e-6 + 2e-6 * np.roll(w, lag) + 1e-7 * rng.standard_normal(N)
    h2o = 10e-3 + 5e-4 * np.roll(w, lag) + 2e-5 * rng.standard_normal(N)
    d = pd.DataFrame({"W@A": w, CO2: co2, H2O: h2o})
    d.attrs["vid_type_map"] = {CO2: "gas_analyzer", H2O: "gas_analyzer"}
    d.attrs["sa_handle"] = "A"
    return d


#: ghg-week's LI-7200 as the GHG scrape writes it: no nominal declared, the
#: tube and the cell's volume over the flow, 0.142 s, estimated by fluxit.
LI7200_GHG_WEEK = {"type": "gas_analyzer", "model": "li7200", "path_type": "closed",
                   "tube_length": "78", "tube_inner_diam": "5.334", "flow_rate": "14.14"}


def _md(path_type="closed", nominal_ms=None, windows=None, block=None):
    """A closed path with a short tube and no geometry; ``nominal_ms``
    declared per gas when given; ``block`` replaces the analyser's."""
    block = dict(block) if block is not None else {"path_type": path_type}
    if nominal_ms is not None:
        block["physical_delay.CO2"] = nominal_ms
        block["physical_delay.H2O"] = nominal_ms
    md = {"Site": {"sampling_frequency": FS}, "instrument.B": block}
    if windows is not None:
        md[TL.LAG_WINDOWS_MD_KEY] = windows
    return md


def _covmax(cfg, md, **slot):
    res = SimpleNamespace(raw={}, bm={})
    TL.compensate_timelag_covmax(cfg, md, _slot(**slot), res)
    return res.raw


# ────────────────────────── the windows ──────────────────────────

def test_without_a_declared_nominal_the_windows_are_what_they_were():
    def window(*a):
        return TL.search_window_s(*a, declared=False)
    assert window(0.0, False, False) == pytest.approx((0.0, 0.3))
    assert window(0.0, False, True) == pytest.approx((0.0, 0.3))
    assert window(0.0, True, False) == pytest.approx((-0.9, 0.9))
    assert window(0.16, False, False) == pytest.approx((0.0, 0.78))
    assert window(0.16, False, True) == pytest.approx((0.0, 2.06))
    assert window(0.142, False, False)[0] == 0.0      # fluxit's tube estimate
    # an unknown nominal (NaN) is taken as it always was
    assert window(float("nan"), True, False) == pytest.approx((-0.9, 0.9))
    assert window(float("nan"), False, False)[0] == 0.0


def test_a_negative_nominal_on_a_closed_path_takes_the_window_below_zero():
    def window(*a):
        return TL.search_window_s(*a, declared=True)
    assert window(-0.15, False, False) == pytest.approx((-2.15, 0.45))
    assert window(-0.1, False, False) == pytest.approx((-2.1, 0.4))
    assert window(-0.1, False, True) == pytest.approx((-2.1, 1.2))
    lo, hi = window(-0.1, False, False)
    assert lo < -0.1 < hi


def test_a_declared_positive_nominal_lifts_a_closed_paths_floor_too():
    """2 s below the declaration, as below a negative one; where that is
    above 0 nothing moves."""
    def window(*a):
        return TL.search_window_s(*a, declared=True)
    assert window(0.1, False, False) == pytest.approx((-1.9, 0.6))
    assert window(0.1, False, True) == pytest.approx((-1.9, 1.4))
    assert window(0.074, False, False)[0] == pytest.approx(-1.926)
    assert window(2.5, False, False) == pytest.approx((0.5, 7.8))


def test_an_open_paths_window_is_centred_on_the_signed_nominal():
    """Moved by the declared offset, never narrower than the undeclared
    +/-0.9 s: the offset says nothing of the separation."""
    lo, hi = TL.search_window_s(-0.1, True, False, declared=True)
    assert (lo, hi) == pytest.approx((-1.0, 0.8))
    assert (lo + hi) / 2 == pytest.approx(-0.1)
    lo, hi = TL.search_window_s(1.0, True, False, declared=True)
    assert (lo, hi) == pytest.approx((-1.3, 3.3))


def test_the_floor_holds_on_a_closed_path_unless_a_nominal_is_declared():
    assert TL.floors_at_zero(False, False)
    assert not TL.floors_at_zero(False, True)
    assert not TL.floors_at_zero(True, False)
    assert not TL.floors_at_zero(True, True)


def test_an_assessed_window_below_zero_is_kept_without_the_floor():
    assert TL.assessed_window_samples(-0.4, 0.1, -0.15, FS, False) == (-8, 2, -3)
    assert TL.assessed_window_samples(-0.4, 0.1, -0.15, FS, True) == (0, 2, 0)


def test_the_first_looks_window_is_placed_round_the_signed_nominal():
    def first_look(nominal_ms, sorbs, declared):
        return TL.first_look_window_samples(nominal_ms, FS, 20.0, is_open=False,
                                            sorbs=sorbs, declared=declared)
    assert first_look(-100.0, False, True) == (-42, 8)
    assert first_look(-100.0, True, True) == (-42, 400)
    assert first_look(100.0, False, True) == (-38, 12)
    assert first_look(100.0, True, True) == (-38, 400)
    assert first_look(160.0, False, False) == (0, 16)
    assert first_look(160.0, True, False) == (0, 400)


# ──────────────────── declared, estimated or none ────────────────────

@pytest.mark.parametrize(("block", "nominal_ms", "declared"), [
    pytest.param({"path_type": "closed", "physical_delay.CO2": "100"}, 100.0, True,
                 id="declared +0.1 s per gas"),
    pytest.param({"path_type": "closed", "physical_delay": "-150"}, -150.0, True,
                 id="declared -0.15 s for the analyser"),
    pytest.param({"path_type": "closed", "physical_delay": "0"}, 0.0, True,
                 id="declared 0"),
    pytest.param({"path_type": "closed"}, 0.0, False, id="none"),
    pytest.param({"path_type": "closed", "electronic_delay": "50"}, 50.0, False,
                 id="the electronic delay alone"),
])
def test_a_nominal_is_declared_by_a_physical_delay_only(block, nominal_ms, declared):
    md = _md(block=block)
    assert TL._nominal_lag(md, None, CO2) == pytest.approx(nominal_ms)
    assert TL.nominal_declared(md, None, CO2) is declared


def test_fluxits_tube_estimate_is_no_declaration():
    md = _md(block=LI7200_GHG_WEEK)
    assert TL._nominal_lag(md, None, CO2) == pytest.approx(142.0, abs=0.5)
    assert TL.nominal_declared(md, None, CO2) is False


def test_the_projects_nominal_is_a_declaration():
    """``raw.compensate_timelag.nominal.<col>`` overrides the metadata and
    declares, as a ``physical_delay`` does (decision 14201)."""
    cfg = {f"raw.compensate_timelag.nominal.{CO2}": "100"}
    md = _md(block=LI7200_GHG_WEEK)
    assert TL._nominal_lag(md, cfg, CO2) == pytest.approx(100.0)
    assert TL.nominal_declared(md, cfg, CO2) is True
    assert TL.nominal_declared(md, cfg, H2O) is False


# ──────────────────── a synthetic closed-path station ────────────────────

def test_a_closed_path_station_with_a_negative_nominal_finds_its_negative_lag():
    """The gases lead w by 3 samples (-0.15 s). Declared at -100 ms, covmax
    finds -0.15 s inside the window; undeclared, the floor of 0 holds and
    the peak lies outside it."""
    raw = _covmax({}, _md(nominal_ms=-100.0))
    for col in (CO2, H2O):
        assert raw[f"TIMELAG_APPLIED_{col}"] == pytest.approx(-0.15)
        assert raw[f"TIMELAG_METHOD_{col}"] == "covmax"
        assert raw[f"TIMELAG_NOMINAL_{col}"] == pytest.approx(-0.1)
        assert raw[f"TIMELAG_MIN_{col}"] == pytest.approx(-2.1)
    undeclared = _covmax({}, _md())
    for col in (CO2, H2O):
        assert undeclared[f"TIMELAG_MIN_{col}"] == 0.0
        assert undeclared[f"TIMELAG_APPLIED_{col}"] == 0.0
        assert undeclared[f"TIMELAG_DECISION_{col}"] == "edge_nominal"


@pytest.mark.parametrize(("nominal_ms", "lower_s"), [(100.0, -1.9), (-150.0, -2.15)])
def test_a_declared_nominal_of_either_sign_finds_the_lag_below_zero(nominal_ms, lower_s):
    """The gases lead w by 3 samples (-0.15 s): declared at +0.1 s or at
    -0.15 s, the window reaches 2 s below the declaration and covmax finds
    the lag; the summary records the declaration."""
    raw = _covmax({}, _md(nominal_ms=nominal_ms))
    for col in (CO2, H2O):
        assert raw[f"TIMELAG_MIN_{col}"] == pytest.approx(lower_s)
        assert raw[f"TIMELAG_APPLIED_{col}"] == pytest.approx(-0.15)
        assert raw[f"TIMELAG_DECISION_{col}"] == "found"
        assert raw[f"TIMELAG_DECLARED_{col}"] == 1.0


@pytest.mark.parametrize("block", [LI7200_GHG_WEEK, {"path_type": "closed"}],
                         ids=["estimated 0.142 s", "none"])
def test_an_estimated_or_absent_nominal_keeps_the_floor(block):
    raw = _covmax({}, _md(block=block))
    for col in (CO2, H2O):
        assert raw[f"TIMELAG_MIN_{col}"] == 0.0
        assert raw[f"TIMELAG_DECISION_{col}"] == "edge_nominal"
        assert raw[f"TIMELAG_DECLARED_{col}"] == 0.0
    first = _covmax({TL.FIRST_LOOK_KEY: 20.0}, _md(block=block))
    for col in (CO2, H2O):
        assert first[f"TIMELAG_MIN_{col}"] == 0.0
        assert np.isnan(first[f"TIMELAG_FIRSTLOOK_{col}"])


@pytest.mark.parametrize("nominal_ms", [-100.0, 100.0])
def test_the_reductions_first_look_finds_the_negative_lag(nominal_ms):
    raw = _covmax({TL.FIRST_LOOK_KEY: 20.0}, _md(nominal_ms=nominal_ms))
    for col in (CO2, H2O):
        assert raw[f"TIMELAG_FIRSTLOOK_{col}"] == pytest.approx(-0.15)
        assert raw[f"TIMELAG_APPLIED_{col}"] == pytest.approx(-0.15)


@pytest.mark.parametrize("nominal_ms", [-100.0, 100.0])
def test_an_assessed_window_below_zero_decides_a_negative_lag(nominal_ms):
    """The window the time-lag assessment found for the gas (here -0.4 to
    0.1 s round -0.15 s) is searched as found, not floored at 0, wherever a
    nominal is declared; without one it is floored."""
    windows = {CO2: (-0.4, 0.1, -0.15, "all")}
    raw = _covmax({TL.FIRST_LOOK_KEY: 20.0}, _md(nominal_ms=nominal_ms, windows=windows))
    assert raw[f"TIMELAG_APPLIED_{CO2}"] == pytest.approx(-0.15)
    assert raw[f"TIMELAG_METHOD_{CO2}"] == "optimized"
    assert (raw[f"TIMELAG_MIN_{CO2}"], raw[f"TIMELAG_MAX_{CO2}"]) == pytest.approx((-0.4, 0.1))
    floored = _covmax({TL.FIRST_LOOK_KEY: 20.0}, _md(block=LI7200_GHG_WEEK, windows=windows))
    assert floored[f"TIMELAG_MIN_{CO2}"] == 0.0


def test_a_positive_lag_is_found_as_before_with_a_positive_nominal():
    raw = _covmax({}, _md(nominal_ms=100.0), lag=4)
    assert raw[f"TIMELAG_APPLIED_{CO2}"] == pytest.approx(0.2)
    assert raw[f"TIMELAG_MIN_{CO2}"] == pytest.approx(-1.9)
    undeclared = _covmax({}, _md(), lag=4)
    assert undeclared[f"TIMELAG_APPLIED_{CO2}"] == pytest.approx(0.2)
    assert undeclared[f"TIMELAG_MIN_{CO2}"] == 0.0


# ───────────────── what is sought again in the stored products ─────────────────

def test_a_lag_sought_again_in_the_store_follows_the_declaration():
    """``pipeline_lags`` re-seeks a covmax lag in the stored cross-correlation
    round the reduction's nominal: below 0 where the reduction recorded the
    nominal as declared, floored at 0 where it did not."""
    grid = np.arange(-40, 41) / FS
    values = np.exp(-((grid + 0.15) / 0.1) ** 2)       # the peak at -0.15 s
    epoch = 1_700_000_000

    def lag(declared):
        summary = pd.DataFrame({"timestamp": [pd.Timestamp(epoch, unit="s", tz="UTC")],
                                f"timelag_nominal_{CO2}": [0.1],
                                f"timelag_declared_{CO2}": [declared],
                                f"timelag_applied_{CO2}": [np.nan]})
        out, reason = pipeline_lags({"raw.compensate_timelag": "covmax"}, summary, None,
                                    [CO2], fs=FS, ccf={CO2: {epoch: (grid, values)}})
        assert reason is None
        return out[CO2][epoch]
    assert lag(1.0) == pytest.approx(-0.15)
    assert lag(0.0) >= 0.0
