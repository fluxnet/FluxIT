"""The ambient class: TA, PA and RH.

Slow ambient state, usually the gas analyser's own air temperature and
pressure, feeds the thermodynamics as a slot mean. A mean of an
unscreened channel is dangerous, so ambient columns are screened like
science (plausibility thresholds, despiking) but treated as what they
are otherwise: never lagged, detrended, covaried or spectrally
analysed, and summarised by their mean alone. A quantised slow channel
gets its resolution as a floor on the despiking scale, so the steps it
takes are not spikes but a real outlier still is.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit.aggregates import SonicResults
from fluxit.columns import (
    is_ambient_column,
    is_instrumental_column,
    is_science_column,
    select_screened_columns,
)
from fluxit.config import normalize_cfg

N = 3000    # five minutes at 10 Hz


def _frame(seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    co2 = rng.normal(0.0165, 0.0002, N)
    co2[700] = 0.03                                 # a spike on a science column
    aux = rng.normal(5.0, 0.1, N)
    aux[900] = 50.0                                 # a spike nobody may touch
    ta = 293.15 + 0.01 * np.round(np.linspace(0, 50, N))   # 0.5 K drift on a 0.01 K grid
    ta[1500] = 340.0                                # a real outlier, inside the thresholds
    pa = 85000.0 + 10.0 * ((np.arange(N) // 600) % 3)      # 10 Pa steps every minute
    pa[800] = 84000.0                               # 100 quanta off
    return pd.DataFrame({
        "U@A": rng.normal(2.0, 0.4, N),
        "V@A": rng.normal(0.0, 0.3, N),
        "W@A": rng.normal(0.0, 0.2, N),
        "T_SONIC@A": rng.normal(293.0, 0.3, N),
        "CO2_MOLAR_DENSITY@B": co2,
        "TA@B": ta,
        "PA@B": pa,
        "RH@B": np.full(N, 45.0),                   # constant: nothing to flag
        "T_CELL@B": np.full(N, 300.0),
        "FRATTINI_K@B": aux,
    })


def _res() -> SonicResults:
    return SonicResults(anemometer_id="A")


# ── the class ─────────────────────────────────────────────────────────

def test_membership():
    for col in ("TA@B", "PA", "RH@C", "T_AIR@B"):
        assert is_ambient_column(col)
        assert not is_science_column(col)
        assert not is_instrumental_column(col)
    for col in ("T_CELL@B", "PRESS_CELL@B", "T_SONIC@A", "FRATTINI_K@B", "P@B"):
        assert not is_ambient_column(col)


def test_screened_columns_are_science_and_ambient_in_frame_order():
    assert select_screened_columns(_frame()) == [
        "U@A", "V@A", "W@A", "T_SONIC@A", "CO2_MOLAR_DENSITY@B",
        "TA@B", "PA@B", "RH@B"]


# ── screening ─────────────────────────────────────────────────────────

def test_thresholds_have_ambient_defaults():
    from fluxit.steps.raw.filter_physical_thresholds import (
        _filter_physical_thresholds_default,
    )

    d = _frame()
    d.loc[10, "TA@B"] = 50.0          # K: impossible
    d.loc[11, "PA@B"] = 200e3         # Pa: impossible
    d.loc[12, "RH@B"] = 150.0         # percent: impossible
    d.loc[13, "FRATTINI_K@B"] = 1e9   # auxiliary: no bounds, left alone
    _, _, d, _ = _filter_physical_thresholds_default(normalize_cfg({}, "x.ini"), {}, d, _res())
    assert np.isnan(d.loc[10, "TA@B"]) and np.isnan(d.loc[11, "PA@B"]) and np.isnan(d.loc[12, "RH@B"])
    assert d.loc[13, "FRATTINI_K@B"] == 1e9


@pytest.mark.parametrize("method", ["mauder13", "vickers97", "vitale21"])
def test_despiking_screens_ambient_like_science_but_spares_the_grid(method):
    from fluxit.steps.raw.despike_raw_data import despike_raw_data_driver

    d = _frame()
    cfg = normalize_cfg({"raw.despike_raw_data": method, "time.slot_minutes": "30"}, "x.ini")
    # The frame has no time index, so the frequency is declared, as the
    # metadata does: a despiking window is a time (fluxit-184).
    md = {"Site": {"sampling_frequency": 10.0}}
    _, _, d, res = despike_raw_data_driver(cfg, md, d, _res())

    # the real outliers went, and (but for an edge sample of vitale21's
    # repeated-median window) only they did
    slack = 1 if method == "vitale21" else 0
    assert np.isnan(d.loc[1500, "TA@B"]) and d["TA@B"].isna().sum() <= 1 + slack
    assert np.isnan(d.loc[800, "PA@B"]) and d["PA@B"].isna().sum() <= 1 + slack
    assert d["RH@B"].notna().all(), "a constant channel has no spikes"
    # science is screened as before (vitale21's repeated-median window is
    # its own tests' business), the auxiliary spike is nobody's
    if method != "vitale21":
        assert np.isnan(d.loc[700, "CO2_MOLAR_DENSITY@B"])
    assert d.loc[900, "FRATTINI_K@B"] == 50.0
    assert "T_CELL@B_spikes" not in res.raw


def test_the_scale_floor_is_the_channel_resolution():
    from fluxit.steps.raw.despike_raw_data import _ambient_scale_floor

    assert _ambient_scale_floor(np.array([85000.0, 85010.0, 85020.0, 85010.0])) == 10.0
    assert _ambient_scale_floor(np.array([293.15, 293.16, np.nan, 293.15])) == pytest.approx(0.01)
    assert _ambient_scale_floor(np.full(5, 45.0)) == 0.0
    assert _ambient_scale_floor(np.array([np.nan])) == 0.0


# ── statistics ────────────────────────────────────────────────────────

def test_statistics_keep_only_the_mean_of_an_ambient_column():
    from fluxit.steps.stats.statistics import _statistics_default

    d = _frame()
    d.attrs["vid_inst_map"] = {c: c.split("@", 1)[1] for c in d.columns}
    md = {"instrument.A": {"id": "sonic", "type": "anemometer", "model": "csat3"},
          "instrument.B": {"id": "irga", "type": "gas_analyzer", "path_type": "open"}}
    _, _, res = _statistics_default(normalize_cfg({}, "x.ini"), md, d, _res())

    assert res.raw["TA@B_MEAN"] == pytest.approx(float(d["TA@B"].mean()))
    assert "TA@B_MEDIAN" not in res.raw and "TA@B_STD" not in res.raw
    assert getattr(res.st["PA@B"], "magnitude", res.st["PA@B"]) == pytest.approx(float(d["PA@B"].mean()))
    # auxiliary stays a median; ambient never enters the covariances
    assert "FRATTINI_K@B_MEDIAN" in res.raw
    assert not any("TA@B" in k or "PA@B" in k for k in res.cv)


# ── onboarding ────────────────────────────────────────────────────────

def test_onboarding_gives_ambient_no_spectra():
    from fluxit.onboard_products import spectral_columns

    cols = ["U@A", "V@A", "W@A", "T_SONIC@A", "CO2_MOLAR_DENSITY@B",
            "TA@B", "PA@B", "RH@B", "T_AIR@C", "GA_DIAG@B"]
    assert spectral_columns(cols) == ["U@A", "V@A", "W@A", "T_SONIC@A", "CO2_MOLAR_DENSITY@B"]


# ── the timeline, the dialect, the readers ────────────────────────────

def test_validation_knows_ambient_and_wants_its_units():
    from fluxit.metadata_validation import validate_metadata

    md = {
        "Site": {"latitude": "48.476", "longitude": "2.780"},
        "instrument.A": {"id": "sonic", "type": "anemometer", "model": "csat3"},
        "instrument.B": {"id": "irga", "type": "gas_analyzer",
                         "model": "li7500", "path_type": "open"},
        "profile.v1": {"columns": "U@A, V@A, W@A, T_SONIC@A, "
                                  "CO2_MOLAR_DENSITY@B, TA@B, PA@B, RH, FRATTINI_K@B"},
        "vid.U@A": {"source_units": "m/s"},
        "vid.V@A": {"source_units": "m/s"},
        "vid.W@A": {"source_units": "m/s"},
        "vid.T_SONIC@A": {"source_units": "K"},
        "vid.CO2_MOLAR_DENSITY@B": {"source_units": "mmol/m^3"},
        "vid.TA@B": {"source_units": "degC"},
        "vid.RH": {"source_units": "percent"},
        # PA@B declares no units
    }
    report = validate_metadata(md)
    aux = {f.subject for f in report.findings if f.code == "vid-auxiliary"}
    assert aux == {"vid.FRATTINI_K@B"}, "ambient is known, unbound or not"
    missing = [f for f in report.findings if f.code == "vid-units-missing"]
    assert [f.subject for f in missing] == ["vid.PA@B"]
    assert missing[0].message.startswith("ambient variable")


def test_the_dialect_writes_fluxnet_names():
    from fluxit.ep2fluxit._units import map_ep_variable

    assert map_ep_variable("air_t", None, "gas_analyzer") == "TA"
    assert map_ep_variable("air_p", None, "gas_analyzer") == "PA"


def test_p_is_not_pressure():
    from fluxit.reduce import _find_special_cols

    _, p_col, _ = _find_special_cols({"T_SONIC": "T_SONIC@A", "P": "P@B"})
    assert p_col is None
    _, p_col, _ = _find_special_cols({"T_SONIC": "T_SONIC@A", "PA": "PA@B"})
    assert p_col == "PA@B"
