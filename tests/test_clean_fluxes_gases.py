"""The CH4 and N2O fluxes' quality classes (fluxit-265).

A gas flux beyond the four (FCH4, FN2O, any species the registry declares)
is classed by fmr, lgd, lsr, the hf/hd/kid tests on w and the gas series and
itc, at the four fluxes' thresholds; never by stationarity. Its columns are
named as the four fluxes' are, and adding it changes none of theirs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit.clean_fluxes import (
    FLUXES,
    build_regular_grid,
    clean_fluxes,
    compute_severity,
    gas_flag_columns,
    gas_fluxes,
)

N = 48 * 12
HZ = 20
# The four fluxes' count thresholds at 20 Hz on a half-hour:
# SCTH1 = 20*1800*0.04 = 1440, SCTH2 = 20*1800*0.01 = 360; ModErr above half.
SCTH1, SCTH2 = 1440.0, 360.0


def _frame(n=N, gas=True, **cols):
    ts = pd.date_range("2023-04-01 00:30", periods=n, freq="30min")
    df = pd.DataFrame({"ts_label": ts.strftime("%Y%m%d_%H%M")})
    rng = np.random.default_rng(7)
    for f in ("FC", "LE", "H"):
        df[f] = rng.normal(0, 3, n)
    df["TAU"] = rng.normal(-0.2, 0.05, n)
    if gas:
        df["FCH4"] = rng.normal(20.0, 5.0, n)
        for t in ("FMR", "LGD", "N0"):
            df[f"FCH4_{t}_STAT"] = 0.0
        df["FCH4_LSR_STAT"] = 1.0
        for t in ("HF5", "HF10", "HD5", "HD10", "KID"):
            df[f"CH4_MOLAR_DENSITY_{t}_STAT"] = 0.0
    for k, v in cols.items():
        df[k] = v
    return build_regular_grid(df)


def _set(df, col, i, value):
    df.loc[df.index[i], col] = value
    return df


# One CH4 half-hour per test, at a value breaching it moderately and one
# breaching it severely (the four fluxes' thresholds for the same test).
CASES = [
    ("FCH4_FMR_STAT", 10.0, 20.0),                 # 5 % / 15 %
    ("FCH4_LGD_STAT", 120.0, 200.0),               # 90 s / 180 s
    ("FCH4_LSR_STAT", 0.993, 0.98),                # <= 0.995 / < 0.99
    ("CH4_MOLAR_DENSITY_HF5_STAT", SCTH1 * 0.75, SCTH1 * 1.5),
    ("CH4_MOLAR_DENSITY_HF10_STAT", SCTH2 * 0.75, SCTH2 * 1.5),
    ("CH4_MOLAR_DENSITY_HD5_STAT", SCTH1 * 0.75, SCTH1 * 1.5),
    ("CH4_MOLAR_DENSITY_HD10_STAT", SCTH2 * 0.75, SCTH2 * 1.5),
    ("CH4_MOLAR_DENSITY_KID_STAT", 40.0, 60.0),    # 30 / 50
    ("W_KID_STAT", 40.0, 60.0),                    # w is half the flux
    ("W_ITC_STAT", 50.0, 150.0),                   # 30 % / 100 %
]


@pytest.mark.parametrize(("col", "moderate", "severe"), CASES,
                         ids=[c[0] for c in CASES])
def test_each_test_classes_a_ch4_half_hour(col, moderate, severe):
    df = _frame()
    if col not in df.columns:
        df[col] = 0.0 if col != "W_ITC_STAT" else 10.0
    _set(df, col, 3, moderate)
    _set(df, col, 5, severe)
    sev = compute_severity(df, hz=HZ)["FCH4"]
    assert sev["mod"][3] and not sev["sev"][3]
    assert sev["sev"][5]
    others = np.ones(N, dtype=bool)
    others[[3, 5]] = False
    assert not (sev["sev"] | sev["mod"])[others].any()

    flags = clean_fluxes(df, hz=HZ, despike=False, storage=())
    assert flags["FCH4_MODER_FLAG"].iloc[3] == 1
    assert flags["FCH4_DATA_FLAG"].iloc[3] == 0     # ModErr alone keeps it
    assert flags["FCH4_DATA_FLAG"].iloc[5] == 2
    assert flags["FCH4_OVERALL_FLAG"].iloc[5] == 1
    assert np.isnan(flags["FCH4"].iloc[5])


def test_stationarity_does_not_class_a_ch4_flux():
    df = _frame(FCH4_M98_STAT=1.0, FCH4_FOKEN_STAT=5.0, FC_M98_STAT=1.0)
    _set(df, "FCH4_M98_STAT", 4, 10.0)       # far beyond M98's severe limit
    _set(df, "FCH4_FOKEN_STAT", 4, 500.0)
    _set(df, "FC_M98_STAT", 4, 10.0)         # the same breach on the CO2 flux
    sev = compute_severity(df, hz=HZ)
    assert sev["NEE"]["sev"][4]              # the four still read it
    assert not sev["FCH4"]["sev"][4] and not sev["FCH4"]["mod"][4]
    flags = clean_fluxes(df, hz=HZ, despike=False, storage=())
    assert flags["FCH4_DATA_FLAG"].iloc[4] == 0
    assert "FCH4_M98_FLAG" not in flags.columns


def test_the_tests_left_out_do_not_class_it():
    # Absolute limits, dynamic range and dip on the gas series: not in the set.
    df = _frame(CH4_MOLAR_DENSITY_AL1_STAT=0.9, CH4_MOLAR_DENSITY_DDI_STAT=0.0,
                CH4_MOLAR_DENSITY_DIP_STAT=0.9)
    _set(df, "CH4_MOLAR_DENSITY_AL1_STAT", 2, 0.1)
    _set(df, "CH4_MOLAR_DENSITY_DDI_STAT", 2, 1e9)
    _set(df, "CH4_MOLAR_DENSITY_DIP_STAT", 2, 0.01)
    sev = compute_severity(df, hz=HZ)["FCH4"]
    assert not sev["sev"][2] and not sev["mod"][2]


def test_the_stuck_signal_count_is_a_value_not_a_class():
    df = _frame()
    _set(df, "FCH4_N0_STAT", 7, 30000.0)
    flags = clean_fluxes(df, hz=HZ, despike=False, storage=())
    assert flags["FCH4_N0_STAT"].iloc[7] == 30000.0
    assert flags["FCH4_DATA_FLAG"].iloc[7] == 0
    assert flags["FCH4_MODER_FLAG"].iloc[7] == 0


def test_a_missing_ch4_flux_is_missing_and_its_sentinels_are_not_tested():
    df = _frame()
    _set(df, "FCH4", 8, -9999.0)             # the output's missing value
    _set(df, "FCH4_LSR_STAT", 9, -9999.0)    # LSR not computed: not tested
    _set(df, "CH4_MOLAR_DENSITY_KID_STAT", 9, -9999.0)
    sev = compute_severity(df, hz=HZ)["FCH4"]
    assert sev["miss"][8] and sev["sev"][8]
    assert not sev["sev"][9] and not sev["mod"][9]
    flags = clean_fluxes(df, hz=HZ, despike=False, storage=())
    assert flags["FCH4_DATA_FLAG"].iloc[8] == 2
    assert np.isnan(flags["FCH4_UNCLEANED"].iloc[8])
    assert np.isnan(flags["CH4_KID_FLAG"].iloc[8])     # masked where missing
    assert np.isnan(flags["FCH4_LSR_FLAG"].iloc[8])


def test_the_columns_are_named_as_the_four_fluxes_are():
    df = _frame()
    flags = clean_fluxes(df, hz=HZ, despike=False, storage=())
    cols = gas_flag_columns("FCH4", "CH4")
    assert set(cols) <= set(flags.columns)
    assert {"FCH4_DATA_FLAG", "FCH4_OVERALL_FLAG", "FCH4_SEVER_FLAG",
            "FCH4_MODER_FLAG", "FCH4_FMR_FLAG", "FCH4_LGD_FLAG",
            "FCH4_LSR_FLAG", "CH4_HF5_FLAG", "CH4_KID_FLAG"} <= set(cols)
    # what the four fluxes have and a gas flux does not
    assert "FCH4_OOR_FLAG" not in flags.columns
    assert "SCH4" not in flags.columns
    info = flags.attrs["clean_fluxes"]
    assert info["names"]["FCH4"] == "FCH4"
    assert info["gases"]["FCH4"]["species"] == "CH4"
    assert info["gases"]["FCH4"]["columns"] == cols


def test_the_run_names_the_columns(caplog):
    df = _frame()
    with caplog.at_level("INFO", logger="fluxit"):
        clean_fluxes(df, hz=HZ, despike=False, storage=())
    text = caplog.text
    assert "FCH4: classed by fmr, lgd, lsr, hf, hd, kid, itc" in text
    assert "FCH4_DATA_FLAG" in text and "CH4_HF5_FLAG" in text


def test_an_n2o_flux_is_classed_in_its_mixing_ratio():
    df = _frame(gas=False, FN2O=np.full(N, 0.5), FN2O_FMR_STAT=0.0,
                N2O_MIXING_RATIO_KID_STAT=0.0)
    _set(df, "N2O_MIXING_RATIO_KID_STAT", 2, 60.0)
    assert gas_fluxes(df.columns) == {"FN2O": "N2O"}
    sev = compute_severity(df, hz=HZ)["FN2O"]
    assert sev["sev"][2]
    flags = clean_fluxes(df, hz=HZ, despike=False, storage=())
    assert flags["N2O_KID_FLAG"].iloc[2] == 2


def test_no_gas_flux_column_no_gas_class():
    df = _frame(gas=False, CH4_MOLAR_DENSITY_KID_STAT=0.0)
    assert gas_fluxes(df.columns) == {}
    flags = clean_fluxes(df, hz=HZ, despike=False, storage=())
    assert not any(c.startswith(("FCH4", "CH4_")) for c in flags.columns)


@pytest.mark.parametrize("despike", [False, True])
def test_the_four_fluxes_are_unchanged_to_the_bit(despike):
    """With a CH4 flux beside them -- breached everywhere, gappy enough that
    its own spike guard fails -- the four fluxes' columns are those of the
    same frame without it, bit for bit."""
    base = _frame(gas=False, FC_M98_STAT=1.0, W_ITC_STAT=10.0)
    _set(base, "FC_M98_STAT", 11, 2.5)
    _set(base, "FC", 13, 200.0)
    rng = np.random.default_rng(3)
    with_gas = base.copy()
    ch4 = rng.normal(20.0, 5.0, N)
    ch4[::3] = -9999.0
    with_gas["FCH4"] = ch4
    with_gas["FCH4_FMR_STAT"] = rng.uniform(0, 30, N)
    with_gas["FCH4_LSR_STAT"] = rng.uniform(0.98, 1.0, N)
    with_gas["CH4_MOLAR_DENSITY_KID_STAT"] = rng.uniform(0, 80, N)
    a = clean_fluxes(base, hz=HZ, despike=despike, storage=())
    b = clean_fluxes(with_gas, hz=HZ, despike=despike, storage=())
    assert a.attrs["clean_fluxes"]["despiked"] == despike
    assert b.attrs["clean_fluxes"]["despiked"] == despike
    assert not b.attrs["clean_fluxes"]["gases"]["FCH4"]["despiked"]
    for c in a.columns:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if x.dtype.kind == "f":
            assert np.array_equal(x, y, equal_nan=True), c
        else:
            assert (x == y).all(), c
    sa = compute_severity(base, hz=HZ)
    sb = compute_severity(with_gas, hz=HZ)
    for f in FLUXES:
        for k in ("sev", "mod", "miss"):
            assert np.array_equal(sa[f][k], sb[f][k]), (f, k)


def test_a_ch4_flux_is_despiked_under_its_own_guard():
    df = _frame()
    x = df["FCH4"].to_numpy().copy()
    x[100] = 400.0
    df["FCH4"] = x
    _set(df, "FCH4_FMR_STAT", 100, 10.0)    # ModErr: a spike there is dropped
    flags = clean_fluxes(df, hz=HZ, despike=True, storage=())
    info = flags.attrs["clean_fluxes"]
    assert info["gases"]["FCH4"]["despiked"]
    assert info["spikes"]["FCH4"] >= 1
    assert flags["FCH4_OUTLYING_FLAG"].iloc[100] == 1
    assert flags["FCH4_DATA_FLAG"].iloc[100] == 1
