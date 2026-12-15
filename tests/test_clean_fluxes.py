"""Unit tests for the Vitale flux-series QC tool (fluxit.clean_fluxes)
and its stlplus decomposition backend.

The stlplus test validates against an R-computed reference fixture
(fixtures/fluxqc/stlplus_reference.csv in the test data, generated with R
stlplus 0.5.2 on the exact configuration RFlux cleanFlux uses). The four
fixtures are in the test data's core part (``tests/testdata.py``); a test
that reads one skips without it. The end-to-end flag comparison against
RFlux cleanFlux itself lives in tests/fluxqc/.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import testdata

from fluxit.clean_fluxes import (
    FLUXES,
    StorageMissingError,
    boxplot_outliers,
    build_regular_grid,
    clean_fluxes,
    compute_severity,
    despike_guard_ok,
    detect_spikes,
    fivenum,
    main,
    na_approx,
    screen_storage,
)
from fluxit.stlplus import stlplus

FIXTURES = testdata.path("fixtures", "fluxqc")
_STLPLUS_REF = FIXTURES / "stlplus_reference.csv"
_STORAGE_REF = FIXTURES / "storage_screen_reference.csv"
_FRFON = FIXTURES / "frfon_11d_input.csv"
_GOLDEN = FIXTURES / "frfon_11d_no_storage_golden.csv"


# ───────────────────────────── stlplus ───────────────────────────────────

@testdata.needs(_STLPLUS_REF)
def test_stlplus_matches_r_reference():
    ref = pd.read_csv(_STLPLUS_REF)
    x = ref["x"].to_numpy(dtype=float)
    mod = stlplus(x, n_p=48, s_window=7, s_degree=0, t_window=48 * 7 + 1,
                  fc_degree=[1, 0], fc_window=[48 * 7 + 1, 7], outer=20)
    for name, py in (("seasonal", mod.seasonal), ("fc1", mod.fc[0]),
                     ("fc2", mod.fc[1]), ("weights", mod.weights)):
        r = ref[name].to_numpy(dtype=float)
        assert np.nanmax(np.abs(py - r)) < 1e-9, name


def test_stlplus_requires_t_window():
    with pytest.raises(NotImplementedError):
        stlplus(np.arange(96.0), n_p=48, s_window=7)


def test_stlplus_rejects_all_nan_subseries():
    x = np.random.default_rng(1).normal(size=48 * 12)
    x[0::48] = np.nan  # subseries 1 entirely missing
    with pytest.raises(ValueError):
        stlplus(x, n_p=48, s_window=7, t_window=337)


# ───────────────────────────── grid ──────────────────────────────────────

def _frame(n=48 * 12, **cols):
    ts = pd.date_range("2023-04-01 00:30", periods=n, freq="30min")
    df = pd.DataFrame({"ts_label": ts.strftime("%Y%m%d_%H%M")})
    rng = np.random.default_rng(7)
    for f in ("FC", "LE", "H"):
        df[f] = rng.normal(0, 3, n)
    df["TAU"] = rng.normal(-0.2, 0.05, n)
    for k, v in cols.items():
        df[k] = v
    return build_regular_grid(df)


def test_build_regular_grid_fills_gaps():
    df = _frame(n=100)
    dropped = pd.concat([df.iloc[:40], df.iloc[60:]])
    dropped = dropped.reset_index().rename(columns={"timestamp_end": "ts"})
    dropped["ts_label"] = dropped["ts"].dt.strftime("%Y%m%d_%H%M")
    grid = build_regular_grid(dropped.drop(columns="ts"))
    assert len(grid) == 100
    assert grid["FC"].isna().iloc[45]


# ───────────────────────────── severity ──────────────────────────────────

def test_oor_flags_severe():
    df = _frame()
    df.loc[df.index[3], "FC"] = 100.0     # NEE > 70
    df.loc[df.index[4], "LE"] = -400.0    # LE < -300
    df.loc[df.index[5], "TAU"] = 0.5      # TAU > 0.1
    sev = compute_severity(df, hz=20)
    assert sev["NEE"]["sev"][3]
    assert sev["LE"]["sev"][4]
    assert sev["TAU"]["sev"][5]
    assert not sev["H"]["sev"][3]


def test_missing_flux_flags_severe():
    df = _frame()
    df.loc[df.index[10], "H"] = np.nan
    sev = compute_severity(df, hz=20)
    assert sev["H"]["sev"][10]
    assert sev["H"]["miss"][10]


def test_m98_thresholds():
    df = _frame()
    df["FC_M98_STAT"] = 1.0
    df.loc[df.index[2], "FC_M98_STAT"] = 2.5   # ModErr
    df.loc[df.index[3], "FC_M98_STAT"] = 3.5   # SevErr
    sev = compute_severity(df, hz=20)
    assert sev["NEE"]["mod"][2] and not sev["NEE"]["sev"][2]
    assert sev["NEE"]["sev"][3]


def test_hf_count_thresholds_scale_with_hz():
    df = _frame()
    # SCTH1 = hz*60*30*0.04 -> 1440 @ 20 Hz, 720 @ 10 Hz.
    df["W_HF5_STAT"] = 0.0
    df.loc[df.index[1], "W_HF5_STAT"] = 1000.0
    assert not compute_severity(df, hz=20)["H"]["sev"][1]   # 1000 < 1440
    assert compute_severity(df, hz=10)["H"]["sev"][1]        # 1000 > 720
    # ModErr at half the severe threshold
    assert compute_severity(df, hz=20)["H"]["mod"][1]        # 1000 > 720


def test_itc_applies_to_all_fluxes():
    df = _frame()
    df["W_ITC_STAT"] = 10.0
    df.loc[df.index[6], "W_ITC_STAT"] = 150.0
    sev = compute_severity(df, hz=20)
    for f in FLUXES:
        assert sev[f]["sev"][6]


def test_sa_diag_and_wind_sector():
    df = _frame()
    df["SA_DIAG_ZERO_COUNT"] = 0.0
    df.loc[df.index[7], "SA_DIAG_ZERO_COUNT"] = 5.0
    df["WD"] = 100.0
    df.loc[df.index[8], "WD"] = 181.0
    sev = compute_severity(df, hz=20, invalid_sectors=[(180.0, 30.0)])
    assert sev["NEE"]["sev"][7]
    assert sev["NEE"]["sev"][8]
    assert not sev["NEE"]["sev"][9]


def test_invalid_sectors_are_compared_with_the_magnetic_direction(caplog):
    """fluxit-059: a sector is entered against magnetic north, so it is
    compared with WD_MAG; WD adds the declination (here +12.35 deg) and is
    not used when WD_MAG is there."""
    import logging

    df = _frame()
    df["WD_MAG"] = 100.0
    df["WD"] = 112.35
    # slot 3: magnetic 175 inside the 165-195 sector, geographic 187.35 too;
    # slot 4: magnetic inside, geographic outside;
    # slot 5: geographic inside, magnetic outside.
    df.loc[df.index[3], ["WD_MAG", "WD"]] = [175.0, 187.35]
    df.loc[df.index[4], ["WD_MAG", "WD"]] = [190.0, 202.35]
    df.loc[df.index[5], ["WD_MAG", "WD"]] = [160.0, 172.35]
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        sev = compute_severity(df, hz=20, invalid_sectors=[(180.0, 30.0)])
    assert not [r for r in caplog.records if "WD_MAG" in r.getMessage()]
    wd_bad = sev["_slot"]["wd_bad"]
    assert wd_bad[3] and wd_bad[4]
    assert not wd_bad[5]
    assert wd_bad.sum() == 2
    for f in FLUXES:
        assert sev[f]["sev"][4] and not sev[f]["sev"][5]


def test_a_table_without_wd_mag_falls_back_to_wd_and_says_so(caplog):
    """Older FluxIT output and third-party files carry WD alone."""
    import logging

    df = _frame()
    df["WD"] = 100.0
    df.loc[df.index[5], "WD"] = 172.35
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        sev = compute_severity(df, hz=20, invalid_sectors=[(180.0, 30.0)])
    assert sev["_slot"]["wd_bad"][5]
    assert any("No WD_MAG column" in r.getMessage() for r in caplog.records)


def test_nan_stats_do_not_flag():
    """Missing metrics behave like R's which(NA > thr): no flag."""
    df = _frame()  # no *_STAT columns at all
    sev = compute_severity(df, hz=20)
    assert not sev["NEE"]["sev"].any()


# ───────────────────────────── despiking ─────────────────────────────────

def test_despike_guard_min_days():
    short = {"NEE": np.zeros(48 * 5)}
    assert not despike_guard_ok(short)


def test_despike_guard_gappy_subseries():
    x = np.random.default_rng(3).normal(size=48 * 12)
    x[5::48] = np.nan  # subseries 6 nearly all missing
    assert not despike_guard_ok({"NEE": x})


def test_detect_spikes_finds_planted_spikes():
    rng = np.random.default_rng(11)
    n = 48 * 20
    t = np.arange(n)
    x = 5 * np.sin(2 * np.pi * t / 48) + rng.normal(0, 0.5, n)
    planted = np.array([333, 777, 555])
    x[planted] += 30.0
    spikes = detect_spikes(x)
    assert set(planted).issubset(set(spikes.tolist()))
    # false-positive rate stays small
    assert spikes.size < 0.03 * n


def test_spike_needs_moderr_to_discard():
    rng = np.random.default_rng(13)
    n = 48 * 20
    t = np.arange(n)
    df = _frame(n=n)
    x = 5 * np.sin(2 * np.pi * t / 48) + rng.normal(0, 0.5, n)
    x[444] += 30.0
    x[888] += 30.0
    df["FC"] = x
    # slot 444 also ModErr via M98; slot 888 clean otherwise
    df["FC_M98_STAT"] = 1.0
    df.loc[df.index[444], "FC_M98_STAT"] = 2.5
    flags = clean_fluxes(df, hz=20, storage=())
    assert flags["NEE_DATA_FLAG"].iloc[444] == 1      # spike ∧ ModErr
    assert flags["NEE_OUTLYING_FLAG"].iloc[888] == 1  # detected...
    assert flags["NEE_DATA_FLAG"].iloc[888] == 0      # ...but kept
    assert flags["NEE_OVERALL_FLAG"].iloc[444] == 1
    assert flags["NEE_OVERALL_FLAG"].iloc[888] == 0


def test_overall_flag_binary_and_severe_wins():
    df = _frame()
    df.loc[df.index[3], "FC"] = 100.0  # OoR SevErr
    flags = clean_fluxes(df, hz=20, despike=False, storage=())
    assert flags["NEE_DATA_FLAG"].iloc[3] == 2
    assert flags["NEE_OVERALL_FLAG"].iloc[3] == 1
    assert set(flags["NEE_OVERALL_FLAG"].unique()) <= {0, 1}


def test_sa_diag_zero_fraction_knob():
    """Default 0.0 = RFlux parity (any error sample -> SevErr); a fraction
    threshold tolerates transient errors and scales with hz."""
    df = _frame()
    df["SA_DIAG_ZERO_COUNT"] = 0.0
    df.loc[df.index[4], "SA_DIAG_ZERO_COUNT"] = 3.0  # 3 / 36000 samples @20Hz
    assert compute_severity(df, hz=20)["NEE"]["sev"][4]  # default: any -> Sev
    sev = compute_severity(df, hz=20, sa_diag_max_zero_fraction=0.001)
    assert not sev["NEE"]["sev"][4]  # 8.3e-5 < 1e-3
    # same count at 10 Hz is twice the fraction — still under 1e-3 here,
    # but a 400-sample burst crosses it at either rate
    df.loc[df.index[4], "SA_DIAG_ZERO_COUNT"] = 400.0
    assert compute_severity(df, hz=20,
                            sa_diag_max_zero_fraction=0.001)["NEE"]["sev"][4]


def test_na_propagation_on_empty_slot():
    """A slot with no data reports NaN ('not tested'), never a clean 0 —
    RFlux cleanFlux semantics (OOR on own flux NA; SA/WSECT on H's missing
    index; GA on LE∪NEE's)."""
    df = _frame()
    for c in ("FC", "LE", "H", "TAU"):
        df.loc[df.index[5], c] = np.nan
    flags = clean_fluxes(df, hz=20, despike=False, storage=())
    for col in ("SA_DIAG_FLAG", "WSECT_FLAG", "GA_DIAG_FLAG",
                "NEE_OOR_FLAG", "W_HF5_FLAG", "T_SONIC_KID_FLAG",
                "FC_M98_FLAG", "ITC_FLAG"):
        assert np.isnan(flags[col].iloc[5]), col
    # a populated slot still reports an explicit 0
    assert flags["SA_DIAG_FLAG"].iloc[6] == 0
    assert flags["NEE_OOR_FLAG"].iloc[6] == 0


def test_per_test_flag_emission():
    """All 57 per-test flag columns exist with RFlux's 0/1/2 encoding and
    naming (short CO2/H2O prefixes; NEE's own-flux stats named FC_*)."""
    df = _frame()
    scth1 = 20 * 60 * 30 * 0.04  # 1440
    df["W_HF5_STAT"] = 0.0
    df.loc[df.index[2], "W_HF5_STAT"] = scth1 / 2 + 1   # ModErr
    df.loc[df.index[3], "W_HF5_STAT"] = scth1 + 1       # SevErr
    df["FC_LSR_STAT"] = 1.0
    df.loc[df.index[4], "FC_LSR_STAT"] = 0.992           # ModErr
    df.loc[df.index[5], "FC_LSR_STAT"] = 0.98            # SevErr
    df["T_SONIC_DIP_STAT"] = 0.5
    df.loc[df.index[6], "T_SONIC_DIP_STAT"] = 0.05       # ModErr
    flags = clean_fluxes(df, hz=20, despike=False, storage=())
    assert flags["W_HF5_FLAG"].iloc[2] == 1
    assert flags["W_HF5_FLAG"].iloc[3] == 2
    assert flags["FC_LSR_FLAG"].iloc[4] == 1
    assert flags["FC_LSR_FLAG"].iloc[5] == 2
    assert flags["T_SONIC_DIP_FLAG"].iloc[6] == 1
    # DIP can never reach 2 (SevErr is p < 0) — RFlux's rule, kept verbatim
    assert set(flags["T_SONIC_DIP_FLAG"].dropna().unique()) <= {0.0, 1.0}
    for v in ("U", "V", "W", "T_SONIC", "CO2", "H2O"):
        for t in ("HF5", "HF10", "HD5", "HD10", "AL1", "DDI", "DIP", "KID"):
            assert f"{v}_{t}_FLAG" in flags.columns, (v, t)
    for pfx in ("FC", "LE", "H", "TAU"):
        assert f"{pfx}_LSR_FLAG" in flags.columns
        assert f"{pfx}_M98_FLAG" in flags.columns
    assert "ITC_FLAG" in flags.columns
    # per-test flags on a clean slot: 0, and the aggregate is untouched
    assert flags["NEE_DATA_FLAG"].iloc[3] == 2  # W HF5 SevErr hits NEE too


# ───────────────────────────── storage ───────────────────────────────────

def _with_storage(n=48 * 12, sc=0.25, **cols):
    """A frame with storage terms: SC constant (no outliers for the screen
    to find, so NEE is FC + 0.25 exactly), SLE and SH random."""
    rng = np.random.default_rng(21)
    df = _frame(n=n, **cols)
    df["SC"] = sc
    df["SLE"] = rng.normal(0, 5, n)
    df["SH"] = rng.normal(0, 5, n)
    return df


def test_fivenum_is_r_fivenum():
    # R: fivenum(1:4); fivenum(c(1, 2, 3, 4, 5, 6, 100)); NA dropped.
    assert fivenum(np.array([1.0, 2, 3, 4])).tolist() == [1, 1.5, 2.5, 3.5, 4]
    assert fivenum(np.array([1.0, 2, 3, 4, 5, 6, 100])).tolist() == [1, 2.5, 4, 5.5, 100]
    assert fivenum(np.array([np.nan, 3.0])).tolist() == [3, 3, 3, 3, 3]


def test_boxplot_outliers_are_beyond_three_iqr_per_group():
    # Nine values: Tukey's hinges 2 and 6, IQR 4, fences -10 and 18.
    x = np.array([1.0, 2, 3, 4, 5, 6, 7, 30, -20, np.nan])
    g = np.zeros(x.size, dtype=int)
    assert boxplot_outliers(x, g).tolist() == [False] * 7 + [True, True, False]
    # On a fence is not beyond it.
    on_fence = np.array([1.0, 2, 3, 4, 5, 6, 7, 18, -10])
    assert not boxplot_outliers(on_fence, np.zeros(9, dtype=int)).any()
    # The same values in another group are judged against that group.
    g2 = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    assert not boxplot_outliers(x, g2).any()


def test_na_approx_keeps_the_ends():
    x = np.array([np.nan, 1.0, np.nan, 3.0, np.nan])
    assert np.array_equal(na_approx(x), [np.nan, 1, 2, 3, np.nan], equal_nan=True)


@testdata.needs(_STORAGE_REF)
def test_storage_screen_matches_rflux():
    """cleanFlux.R:390-393 run in R on a fabricated series
    (tests/fluxqc/storage_screen_reference.R)."""
    ref = pd.read_csv(_STORAGE_REF)
    sc = ref["storage"].to_numpy(dtype=float)
    screened, counts = screen_storage(sc, per_day=48)
    r = ref["screened"].to_numpy(dtype=float)
    assert np.array_equal(np.isnan(screened), np.isnan(r))
    assert np.nanmax(np.abs(screened - r)) < 1e-12
    assert counts == {"oor": 3, "outliers": 6}
    # Missing from the start: stays missing.
    assert np.isnan(screened[[0, 1, 299]]).all()
    # Out of range with nothing before it to interpolate from: missing.
    assert np.isnan(screened[2])
    # Out of range (95, -130) and a 3 IQR outlier inside: interpolated.
    for i in (99, 199, 149):
        assert screened[i] == pytest.approx((sc[i - 1] + sc[i + 1]) / 2)
    # An outlier at the end: removed, nothing after it, missing.
    assert np.isnan(screened[-1]) and np.isfinite(sc[-1])


ALL_STORAGE = ("NEE", "LE", "H")


def test_storage_goes_to_nee_alone_by_default():
    """A UI's call: NEE = FC + SC; LE and H are cleaned and named as
    themselves, and their storage terms are neither read nor needed."""
    df = _with_storage()
    flags = clean_fluxes(df, hz=20, despike=False)
    assert np.allclose(flags["NEE"], df["FC"] + 0.25)
    assert np.allclose(flags["LE"], df["LE"])
    assert np.allclose(flags["H"], df["H"])
    for name in ("LE_PLUS_SLE", "H_PLUS_SH", "SLE", "SH"):
        assert name not in flags.columns, name
    for name in ("LE_UNCLEANED", "LE_DATA_FLAG", "H_OVERALL_FLAG", "SC"):
        assert name in flags.columns, name
    info = flags.attrs["clean_fluxes"]
    assert info["names"] == {"NEE": "NEE", "LE": "LE", "H": "H", "TAU": "TAU"}
    assert set(info["storage"]) == {"NEE"} and set(info["lost_to_storage"]) == {"NEE"}
    # Without SLE and SH in the input at all: nothing is refused.
    bare = df.drop(columns=["SLE", "SH"])
    pd.testing.assert_frame_equal(clean_fluxes(bare, hz=20, despike=False), flags)
    # LE and H are what they are without storage; NEE is what it is with it.
    none = clean_fluxes(df, hz=20, despike=False, storage=())
    for f in ("LE", "H", "TAU"):
        for k in ("", "_UNCLEANED", "_DATA_FLAG", "_OVERALL_FLAG", "_MODER_FLAG"):
            assert np.array_equal(flags[f + k], none[f + k], equal_nan=True), f + k
    every = clean_fluxes(df, hz=20, despike=False, storage=ALL_STORAGE)
    for k in ("", "_UNCLEANED", "_DATA_FLAG", "_OVERALL_FLAG"):
        assert np.array_equal(flags["NEE" + k], every["NEE" + k], equal_nan=True), k


def test_storage_names_are_checked():
    df = _with_storage()
    with pytest.raises(ValueError, match="TAU"):
        clean_fluxes(df, hz=20, despike=False, storage=("NEE", "TAU"))
    a = clean_fluxes(df, hz=20, despike=False, storage="nee,le")
    b = clean_fluxes(df, hz=20, despike=False, storage=("LE", "NEE"))
    pd.testing.assert_frame_equal(a, b)
    assert a.attrs["clean_fluxes"]["names"]["LE"] == "LE_PLUS_SLE"
    assert a.attrs["clean_fluxes"]["names"]["H"] == "H"


def test_the_cli_takes_the_storage_fluxes(tmp_path):
    df = _with_storage()
    src = tmp_path / "in.csv"
    df.reset_index(drop=True).to_csv(src, index=False)
    out = {}
    for arg in ("default", "NEE,LE,H", "none"):
        o = tmp_path / f"{arg.replace(',', '_')}.csv"
        extra = [] if arg == "default" else ["--storage", arg]
        assert main(["--input", str(src), "--output", str(o), "--hz", "20",
                     "--no-despike", *extra]) == 0
        out[arg] = pd.read_csv(o).columns
    assert "LE" in out["default"] and "LE_PLUS_SLE" not in out["default"]
    assert "SC" in out["default"]
    assert "LE_PLUS_SLE" in out["NEE,LE,H"] and "H_PLUS_SH" in out["NEE,LE,H"]
    assert "SC" not in out["none"] and "NEE" in out["none"]
    with pytest.raises(SystemExit):
        main(["--input", str(src), "--output", str(tmp_path / "x.csv"), "--hz", "20",
              "--storage", "TAU"])


def test_each_flux_gets_its_storage_term():
    df = _with_storage()
    flags = clean_fluxes(df, hz=20, despike=False, storage=ALL_STORAGE)
    assert np.allclose(flags["NEE"], df["FC"] + 0.25)
    assert np.allclose(flags["LE_PLUS_SLE"], df["LE"] + df["SLE"])
    assert np.allclose(flags["H_PLUS_SH"], df["H"] + df["SH"])
    assert np.allclose(flags["TAU"], df["TAU"])
    assert np.allclose(flags["NEE_UNCLEANED"], df["FC"] + flags["SC"])
    assert np.allclose(flags["LE_PLUS_SLE_UNCLEANED"], df["LE"] + flags["SLE"])
    # The sum is never written under the bare flux's name.
    for bare in ("LE", "H", "LE_UNCLEANED", "H_DATA_FLAG", "LE_OVERALL_FLAG"):
        assert bare not in flags.columns, bare
    # The storage terms stand before the sums, as cleanFlux's SC does.
    cols = list(flags.columns)
    assert cols.index("SC") < cols.index("NEE_UNCLEANED")
    assert cols.index("SLE") < cols.index("LE_PLUS_SLE_UNCLEANED")


def test_a_missing_storage_term_makes_a_gap_not_the_bare_flux():
    df = _with_storage()
    df.loc[df.index[10], "SC"] = np.nan
    df.loc[df.index[11], "SLE"] = -9999.0     # fluxit's own "no value"
    df.loc[df.index[12], "SH"] = np.nan
    flags = clean_fluxes(df, hz=20, despike=False, storage=ALL_STORAGE)
    assert np.isnan(flags["NEE"].iloc[10]) and np.isfinite(df["FC"].iloc[10])
    assert np.isnan(flags["LE_PLUS_SLE"].iloc[11])
    assert np.isnan(flags["LE_PLUS_SLE_UNCLEANED"].iloc[11])
    assert np.isnan(flags["H_PLUS_SH"].iloc[12])
    # The neighbours are untouched, and a gap for want of storage keeps its
    # flux's flags (cleanFlux: the flags are the flux's QC).
    assert np.isfinite(flags["NEE"].iloc[9]) and np.isfinite(flags["H_PLUS_SH"].iloc[11])
    assert flags["NEE_DATA_FLAG"].iloc[10] == 0
    info = flags.attrs["clean_fluxes"]
    assert info["lost_to_storage"] == {"NEE": 1, "LE": 1, "H": 1}


def test_the_storage_term_is_masked_where_its_flux_is_missing():
    df = _with_storage()
    df.loc[df.index[5], "FC"] = np.nan
    flags = clean_fluxes(df, hz=20, despike=False)
    assert np.isnan(flags["SC"].iloc[5]) and np.isnan(flags["NEE_UNCLEANED"].iloc[5])
    assert flags["SC"].iloc[6] == 0.25


def test_storage_changes_no_step_two_flag():
    df = _with_storage()
    df.loc[df.index[3], "FC"] = 100.0           # SevErr
    df["FC_M98_STAT"] = 1.0
    df.loc[df.index[4], "FC_M98_STAT"] = 2.5    # ModErr
    df.loc[df.index[10], "SH"] = np.nan
    on = clean_fluxes(df, hz=20, despike=False, storage=ALL_STORAGE)
    off = clean_fluxes(df, hz=20, despike=False, storage=())
    for f, name in (("NEE", "NEE"), ("LE", "LE_PLUS_SLE"), ("H", "H_PLUS_SH")):
        for k in ("DATA_FLAG", "OVERALL_FLAG", "SEVER_FLAG", "MODER_FLAG",
                  "OOR_FLAG", "FMR_FLAG", "LGD_FLAG"):
            assert np.array_equal(on[f"{name}_{k}"], off[f"{f}_{k}"], equal_nan=True), (f, k)


def test_an_older_output_uses_its_single_point_columns():
    df = _with_storage()
    old = df.rename(columns={"SC": "SC_SINGLE", "SLE": "SLE_SINGLE", "SH": "SH_SINGLE"})
    a = clean_fluxes(df, hz=20, despike=False, storage=ALL_STORAGE)
    b = clean_fluxes(old, hz=20, despike=False, storage=ALL_STORAGE)
    pd.testing.assert_frame_equal(a, b)
    assert b.attrs["clean_fluxes"]["storage"]["NEE"]["column"] == "SC_SINGLE"
    # Both present: the unsuffixed one is read.
    both = df.assign(SC_SINGLE=99.0)
    assert np.allclose(clean_fluxes(both, hz=20, despike=False)["SC"], 0.25)


def test_no_storage_term_is_refused_unless_asked(tmp_path, capsys):
    df = _frame()
    with pytest.raises(StorageMissingError, match="--storage none"):
        clean_fluxes(df, hz=20, despike=False)
    src = tmp_path / "in.csv"
    df.reset_index(drop=True).to_csv(src, index=False)
    with pytest.raises(SystemExit) as e:
        main(["--input", str(src), "--output", str(tmp_path / "o.csv"), "--hz", "20"])
    assert e.value.code == 2
    assert "no storage term for NEE (SC or SC_SINGLE)" in capsys.readouterr().err
    assert main(["--input", str(src), "--output", str(tmp_path / "o.csv"),
                 "--hz", "20", "--storage", "none"]) == 0


@testdata.needs(_GOLDEN)
@testdata.needs(_FRFON)
def test_no_storage_reproduces_the_previous_output(tmp_path):
    """--storage none is cleanFlux's storage = FALSE, and the tool's output
    before storage existed, byte for byte: the golden was written by
    583e6de from an 11-day FR-Fon slice on which step 3 runs. Line endings
    are the platform's (pandas writes os.linesep, git checks out either),
    so they are compared as lines."""
    out = tmp_path / "flags.csv"
    assert main(["--input", str(_FRFON),
                 "--output", str(out), "--hz", "20", "--storage", "none"]) == 0
    golden = _GOLDEN.read_bytes()
    assert out.read_bytes().splitlines() == golden.splitlines()


@testdata.needs(_FRFON)
def test_storage_on_the_real_slice():
    """The same slice with storage: an output that has only the _SINGLE
    columns, SC within cleanFlux's range, step 3 still running."""
    raw = pd.read_csv(_FRFON)
    flags = clean_fluxes(build_regular_grid(raw), hz=20, storage=ALL_STORAGE)
    info = flags.attrs["clean_fluxes"]
    assert info["despiked"]
    assert {v["column"] for v in info["storage"].values()} == {
        "SC_SINGLE", "SLE_SINGLE", "SH_SINGLE"}
    assert np.nanmax(np.abs(flags["SC"])) < 70
    assert np.isfinite(flags["NEE"]).sum() > 300


# ───────────────────────────── u* ────────────────────────────────────────

def test_ustar_carries_the_momentum_flux_flags():
    """u* is made of TAU's covariances: its flag is TAU's data flag, 2 where
    u* itself is missing, and the cleaned u* is u* where that flag is 0."""
    df = _with_storage()
    df["USTAR"] = np.sqrt(np.abs(df["TAU"]) / 1.2)
    df.loc[df.index[5], "TAU"] = 0.5           # TAU out of range: SevErr
    df["TAU_M98_STAT"] = 1.0
    df.loc[df.index[6], "TAU_M98_STAT"] = 2.5  # ModErr only: kept
    df.loc[df.index[7], "USTAR"] = -9999.0     # u* missing, TAU fine
    df.loc[df.index[8], "U_KID_STAT"] = 60.0   # U's KID SevErr: TAU and u*
    df.loc[df.index[9], "FC"] = 100.0          # NEE's SevErr is not u*'s
    flags = clean_fluxes(df, hz=20, despike=False)
    tau, u = flags["TAU_DATA_FLAG"].to_numpy(), flags["USTAR_DATA_FLAG"].to_numpy()
    assert tau[[5, 8]].tolist() == [2, 2] and u[[5, 8]].tolist() == [2, 2]
    assert tau[6] == 0 and u[6] == 0
    assert tau[7] == 0 and u[7] == 2
    assert u[9] == 0 and flags["NEE_DATA_FLAG"].iloc[9] == 2
    keep = np.ones(len(df), dtype=bool)
    keep[[5, 7, 8]] = False
    assert np.array_equal(u[keep], tau[keep])
    assert np.array_equal(flags["USTAR_OVERALL_FLAG"], (u > 0).astype(int))
    assert np.array_equal(np.isnan(flags["USTAR"]), u > 0)
    assert np.allclose(flags["USTAR"][u == 0], df["USTAR"][u == 0])
    assert np.isnan(flags["USTAR_UNCLEANED"].iloc[7])
    assert flags.attrs["clean_fluxes"]["ustar_flags_from"] == "TAU"


@testdata.needs(_FRFON)
def test_ustar_takes_tau_spikes():
    """A TAU spike that is also ModErr discards u* in the same slot."""
    raw = pd.read_csv(_FRFON)
    df = build_regular_grid(raw)
    df["USTAR"] = np.sqrt(np.abs(pd.to_numeric(df["TAU"], errors="coerce")) / 1.2)
    flags = clean_fluxes(df, hz=20, storage=())
    assert flags.attrs["clean_fluxes"]["despiked"]
    tau = flags["TAU_DATA_FLAG"].to_numpy()
    u = flags["USTAR_DATA_FLAG"].to_numpy()
    finite = np.isfinite(flags["USTAR_UNCLEANED"].to_numpy())
    assert np.array_equal(u[finite], tau[finite])
    assert (u == 1).sum() == (tau[finite] == 1).sum()


def test_an_open_path_gas_is_tested_in_its_molar_density():
    """An open path writes its gas statistics under the molar density; a
    closed path may write an empty molar density column beside the mixing
    ratio it measured. Either way the gas's own tests are read."""
    open_path = _with_storage()
    open_path["CO2_MOLAR_DENSITY_KID_STAT"] = 0.0
    open_path.loc[open_path.index[4], "CO2_MOLAR_DENSITY_KID_STAT"] = 60.0
    open_path["H2O_MOLAR_DENSITY_HF5_STAT"] = 0.0
    open_path.loc[open_path.index[6], "H2O_MOLAR_DENSITY_HF5_STAT"] = 1e6
    flags = clean_fluxes(open_path, hz=20, despike=False)
    assert flags["CO2_KID_FLAG"].iloc[4] == 2 and flags["NEE_DATA_FLAG"].iloc[4] == 2
    assert flags["H2O_HF5_FLAG"].iloc[6] == 2 and flags["LE_DATA_FLAG"].iloc[6] == 2
    assert flags["LE_DATA_FLAG"].iloc[4] == 0
    closed = _with_storage()
    closed["CO2_MOLAR_DENSITY_KID_STAT"] = np.nan
    closed["CO2_MIXING_RATIO_KID_STAT"] = 0.0
    closed.loc[closed.index[4], "CO2_MIXING_RATIO_KID_STAT"] = 60.0
    assert clean_fluxes(closed, hz=20, despike=False)["NEE_DATA_FLAG"].iloc[4] == 2
    # The mixing ratio is read first when both hold values.
    both = closed.assign(CO2_MOLAR_DENSITY_KID_STAT=0.0)
    assert clean_fluxes(both, hz=20, despike=False)["NEE_DATA_FLAG"].iloc[4] == 2


def test_no_ustar_column_writes_no_ustar_flags():
    flags = clean_fluxes(_with_storage(), hz=20, despike=False)
    assert not [c for c in flags.columns if c.startswith("USTAR")]
    assert flags.attrs["clean_fluxes"]["ustar_flags_from"] is None
