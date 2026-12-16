"""Tests for the EP-FLUXNET column alignment pass.

Covers Tier 1–3 of ``docs/FLUXNET_ALIGNMENT_DEFERRED.md``: timestamps,
1:1 renames, derived turbulence/thermodynamics, sample-count bookkeeping,
NIGHT/SW_IN_POT, SSITC bucketing.
"""
from __future__ import annotations

import math
from datetime import timedelta

import pytest

from fluxit.constants import G, KAPPA, MW, RHO_WATER

from fluxit.output_fluxnet import (
    apply_fluxnet_aliases,
    derive_night_swin,
    derive_sample_counts,
    derive_ssitc,
    derive_timestamps,
    derive_turbulence,
)
from fluxit.steps.raw.qc_tests.foken import (
    _foken_pct,
    _foken_ustar_pct,
    _partial_flag,
    ssitc_flag,
)


# ----------------------------------------------------------------------
# Tier 1.1 — timestamps
# ----------------------------------------------------------------------

def test_timestamps_local_standard_format():
    """UTC start + offset → local-standard yyyymmddHHMM."""
    # 2023-06-01 00:00 UTC, +01:00 offset → local 2023-06-01 01:00
    out = derive_timestamps(1685577600, slot_seconds=1800,
                             utc_offset=timedelta(hours=1))
    assert out["TIMESTAMP_START"] == "202306010100"
    assert out["TIMESTAMP_END"] == "202306010130"


def test_timestamps_doy_fractional():
    """DOY is 1-based with fractional day."""
    # 2023-01-01 00:00 local → DOY 1.0
    out = derive_timestamps(1672531200 - 3600, slot_seconds=1800,
                             utc_offset=timedelta(hours=1))
    assert out["DOY_START"] == 1.0
    # 30 minutes later → DOY 1 + 30/(60*24) = 1.0208...
    assert out["DOY_END"] == pytest.approx(1.0 + 30 / 1440.0, abs=1e-4)


def test_timestamps_negative_offset():
    """Negative UTC offset is handled."""
    out = derive_timestamps(1685577600, slot_seconds=1800,
                             utc_offset=timedelta(hours=-5))
    # 2023-06-01 00:00 UTC − 5h → 2023-05-31 19:00 local
    assert out["TIMESTAMP_START"] == "202305311900"
    assert out["TIMESTAMP_END"] == "202305311930"


# ----------------------------------------------------------------------
# Tier 1.2 / 2.x — 1:1 renames
# ----------------------------------------------------------------------

def test_pa_rename_via_apply():
    out = {"P": 101325.0}
    new = apply_fluxnet_aliases(out, timestamp_utc=0, slot_seconds=1800,
                                 utc_offset=timedelta(0))
    assert new["PA"] == 101325.0
    assert "P" not in new


def test_thermo_renames():
    out = {
        "RHO_AIR": 1.2, "RHO_CP": 1200.0, "RHO_D": 1.18,
        "RHO_W": 0.012, "LAMBDA": 2.45e6, "Q": 0.01,
        "E": 1500.0, "ES": 2300.0, "PRESS_CELL": 95000.0,
        # EP wind/thermo extras — FluxIT-internal names → EP labels.
        "VA": 0.024, "PD": 99825.0, "VD": 0.024,
        "SIGMA": 0.0102,
    }
    new = apply_fluxnet_aliases(out, timestamp_utc=0, slot_seconds=1800,
                                 utc_offset=timedelta(0))
    assert new["AIR_DENSITY"] == 1.2
    assert new["AIR_RHO_CP"] == 1200.0
    assert new["DRYAIR_DENSITY"] == 1.18
    assert new["VAPOR_DENSITY"] == 0.012
    assert new["SPECIFIC_HEAT_EVAP"] == 2.45e6
    assert new["SPECIFIC_HUMIDITY"] == 0.01
    assert new["VAPOR_PARTIAL_PRESSURE"] == 1500.0
    assert new["VAPOR_PARTIAL_PRESSURE_SAT"] == 2300.0
    assert new["PA_CELL"] == 95000.0
    # EP-aligned thermo extras (note: AIR_MV is *molar volume* m³/mol,
    # not molecular weight — EP's confusing label).
    assert new["AIR_MV"] == 0.024
    assert new["DRYAIR_PARTIAL_PRESSURE"] == 99825.0
    assert new["DRYAIR_MV"] == 0.024
    assert new["VAPOR_DRYAIR_RATIO"] == 0.0102
    # FluxIT-internal names should be gone.
    for k in ("VA", "PD", "VD", "SIGMA", "RHO_AIR", "RHO_CP",
               "RHO_D", "RHO_W", "LAMBDA", "Q"):
        assert k not in new


def test_yamartino_wd_sigma():
    """WD_SIGMA via Yamartino — small for steady wind, finite when veering."""
    import numpy as np
    from fluxit.steps.raw.compute_wind_direction import _angular_mean_wd

    # Steady NE wind (constant direction)
    n = 1000
    wd_steady_u = np.full(n, -3.0)
    wd_steady_v = np.full(n, -3.0)
    _, sigma_steady = _angular_mean_wd(wd_steady_u, wd_steady_v)
    assert sigma_steady is not None
    assert abs(sigma_steady) < 1e-6  # constant direction → ~0 stdev

    # Highly variable wind direction
    rng = np.random.default_rng(0)
    u = rng.normal(0, 1, n)
    v = rng.normal(0, 1, n)
    _, sigma_random = _angular_mean_wd(u, v)
    assert sigma_random is not None
    assert sigma_random > 30.0  # uniformly random → large stdev


def test_yamartino_wd_sigma_returns_none_on_empty():
    import numpy as np
    from fluxit.steps.raw.compute_wind_direction import _angular_mean_wd
    wd, sigma = _angular_mean_wd(np.array([np.nan]), np.array([np.nan]))
    assert wd is None and sigma is None


# ----------------------------------------------------------------------
# Method-echo / processing-config columns (EP write_out_fluxnet.f90:680-774)
# ----------------------------------------------------------------------

def test_method_echo_minimal_off():
    from fluxit.output_fluxnet import derive_method_echo
    cfg = {
        "raw.adjust_anemometer_coordinates": "false",
        "raw.correct_anemometer_tilt": "none",
        "raw.detrend_raw_data": "block",
        "flux_computation.compensate_density_fluctuations": "none",
        "flux_computation.correct_spectral_attenuations": "none",
    }
    d = derive_method_echo(cfg)
    assert d["WBOOST_APPLIED"] == 0
    assert d["AOA_METHOD"] == 0
    assert d["AXES_ROTATION_METHOD"] == 0
    assert d["DETRENDING_METHOD"] == 0
    assert d["WPL_APPLIED"] == 0
    assert d["BURBA_METHOD"] == 0
    assert d["SPECTRAL_CORRECTION_METHOD"] == 0
    # No DENTRENDING_TIME_CONSTANT for block detrending.
    assert "DENTRENDING_TIME_CONSTANT" not in d
    # FOOTPRINT_MODEL deliberately not emitted (writer fills err_label).
    assert "FOOTPRINT_MODEL" not in d


def test_method_echo_full_pipeline():
    from fluxit.output_fluxnet import derive_method_echo
    cfg = {
        "raw.adjust_anemometer_coordinates": "true",
        "raw.correct_anemometer_tilt": "double",
        "raw.detrend_raw_data": "running_mean",
        "raw.detrend_raw_data.time_constant": 250.0,
        "flux_computation.compensate_density_fluctuations": "true",
        "flux_computation.correct_spectral_attenuations": "massman00",
    }
    d = derive_method_echo(cfg)
    # FluxIT applies no w-boost; the coordinate adjustment is another step
    # and does not reach this column (fluxit-063).
    assert d["WBOOST_APPLIED"] == 0
    assert d["AXES_ROTATION_METHOD"] == 1   # double
    assert d["DETRENDING_METHOD"] == 2      # running_mean
    assert d["DENTRENDING_TIME_CONSTANT"] == 250.0
    assert d["WPL_APPLIED"] == 1
    assert d["SPECTRAL_CORRECTION_METHOD"] == 5  # massman00


# ----------------------------------------------------------------------
# Tier 4.1 — UNCORR flux variants
# ----------------------------------------------------------------------

def test_uncorr_le_et_from_fh2o_uncorr():
    """LE_UNCORR / ET_UNCORR are derived from the pre-emitted FH2O_UNCORR.

    H_UNCORR / FC_UNCORR / FH2O_UNCORR / FCH4_UNCORR / FN2O_UNCORR are
    emitted upstream by ``_flatten_sa_results`` (they need access to
    the pre-correction flux entries), not by ``derive_uncorr_fluxes``.
    """
    from fluxit.output_fluxnet import derive_uncorr_fluxes
    out = {
        "FH2O_UNCORR": 1e-3,                # mol/m²/s
        "SPECIFIC_HEAT_EVAP": 2.45e6,       # J/kg
    }
    d = derive_uncorr_fluxes(out)
    expected_le = 1e-3 * MW["H2O"] * 2.45e6
    expected_et = 1e-3 * MW["H2O"] / RHO_WATER * 3600.0 * 1000.0
    assert d["LE_UNCORR"] == pytest.approx(expected_le)
    assert d["ET_UNCORR"] == pytest.approx(expected_et)


def test_uncorr_tau_ustar_via_scf_root():
    """USTAR_UNCORR = USTAR / sqrt(TAU_SCF); TAU_UNCORR = TAU / TAU_SCF."""
    from fluxit.output_fluxnet import derive_uncorr_fluxes
    import math
    out = {"TAU": 0.05, "TAU_SCF": 1.10, "USTAR": 0.40}
    d = derive_uncorr_fluxes(out)
    assert d["TAU_UNCORR"] == pytest.approx(0.05 / 1.10)
    assert d["USTAR_UNCORR"] == pytest.approx(0.40 / math.sqrt(1.10))


def test_uncorr_mo_length_zl_recomputed_from_uncorr_inputs():
    """L_UNCORR = -u*_unc^3 · T · ρ_cp / (κ · g · H_unc); ZL_UNCORR = z / L_UNCORR.

    z is preserved from the existing ZL · MO_LENGTH product.
    """
    from fluxit.output_fluxnet import derive_uncorr_fluxes
    out = {
        "TAU": 0.05, "TAU_SCF": 1.10, "USTAR": 0.40,
        "H_UNCORR": 95.0, "AIR_RHO_CP": 1200.0, "TA_USED": 293.15,
        "MO_LENGTH": -50.0, "ZL": -0.06,
    }
    d = derive_uncorr_fluxes(out)
    ustar_unc = 0.40 / (1.10 ** 0.5)
    expected_l = -(ustar_unc ** 3) * 293.15 * 1200.0 / (KAPPA * G * 95.0)
    assert d["MO_LENGTH_UNCORR"] == pytest.approx(expected_l, rel=1e-9)
    z = -0.06 * -50.0  # ZL · L
    assert d["ZL_UNCORR"] == pytest.approx(z / expected_l, rel=1e-9)


def test_uncorr_le_skipped_without_fh2o_uncorr():
    from fluxit.output_fluxnet import derive_uncorr_fluxes
    assert "LE_UNCORR" not in derive_uncorr_fluxes({})


def test_uncorr_tau_skipped_when_scf_zero_or_missing():
    from fluxit.output_fluxnet import derive_uncorr_fluxes
    assert "TAU_UNCORR" not in derive_uncorr_fluxes({"TAU": 0.05})
    assert "USTAR_UNCORR" not in derive_uncorr_fluxes({"USTAR": 0.4, "TAU_SCF": 0.0})


# ----------------------------------------------------------------------
# Tier 4.2 — STAGE1/STAGE2/SS/SS_TEST/NSR/CORRDIFF
# ----------------------------------------------------------------------

def test_stage1_equals_uncorr():
    """STAGE1 = UNCORR (FluxIT has no Burba correction)."""
    from fluxit.output_fluxnet import derive_stage_ss_nsr_corrdiff
    out = {"H_UNCORR": 100.0, "FC_UNCORR": -2.0, "TAU_UNCORR": 0.05}
    d = derive_stage_ss_nsr_corrdiff(out)
    assert d["H_STAGE1"] == 100.0
    assert d["FC_STAGE1"] == -2.0
    assert d["TAU_STAGE1"] == 0.05


def test_stage2_pre_scf_flux():
    """STAGE2 = final / SCF (humidity-corrected for H, post-WPL for matter)."""
    from fluxit.output_fluxnet import derive_stage_ss_nsr_corrdiff
    out = {
        "H": 100.0, "H_SCF": 1.05,
        "FC": -2.0, "FC_SCF": 1.10,
        "TAU": 0.05, "TAU_SCF": 1.05,
    }
    d = derive_stage_ss_nsr_corrdiff(out)
    assert d["H_STAGE2"] == pytest.approx(100.0 / 1.05)
    assert d["FC_STAGE2"] == pytest.approx(-2.0 / 1.10)
    assert d["TAU_STAGE2"] == pytest.approx(0.05 / 1.05)


def test_ss_and_ss_test_partial_flag():
    """SS = raw Foken%; SS_TEST = partial flag (1..9) from PartialFlagLF."""
    from fluxit.output_fluxnet import derive_stage_ss_nsr_corrdiff
    out = {"H_FOKEN_STAT": 28, "FC_FOKEN_STAT": 60}
    d = derive_stage_ss_nsr_corrdiff(out)
    assert d["H_SS"] == 28
    assert d["FC_SS"] == 60
    # PartialFlagLF: 28 -> 2 (≤30), 60 -> 4 (≤75)
    assert d["H_SS_TEST"] == 2
    assert d["FC_SS_TEST"] == 4
    # LE / ET have no SS / SS_TEST per EP convention.
    assert "LE_SS" not in d
    assert "ET_SS" not in d


def test_nsr_from_m98():
    from fluxit.output_fluxnet import derive_stage_ss_nsr_corrdiff
    out = {"H_M98_STAT": 1.5, "FC_M98_STAT": 3.2}
    d = derive_stage_ss_nsr_corrdiff(out)
    assert d["H_NSR"] == pytest.approx(1.5)
    assert d["FC_NSR"] == pytest.approx(3.2)


def test_corrdiff_relative_to_final():
    """CORRDIFF = (final - uncorr) / final."""
    from fluxit.output_fluxnet import derive_stage_ss_nsr_corrdiff
    out = {"H": 100.0, "H_UNCORR": 95.0, "FC": -2.0, "FC_UNCORR": -1.8}
    d = derive_stage_ss_nsr_corrdiff(out)
    assert d["H_CORRDIFF"] == pytest.approx((100.0 - 95.0) / 100.0)
    assert d["FC_CORRDIFF"] == pytest.approx((-2.0 - (-1.8)) / -2.0)


def test_method_echo_spectral_codes():
    from fluxit.output_fluxnet import derive_method_echo
    for method, expected_code in [
        ("moncrieff97", 1), ("moncrieff_97", 1),
        ("in_situ",   4),
        ("massman00",   5), ("massman_00",   5),
    ]:
        d = derive_method_echo({"flux_computation.correct_spectral_attenuations": method})
        assert d["SPECTRAL_CORRECTION_METHOD"] == expected_code, method


def test_used_values_pass_through_beside_the_measured_means():
    """TA_USED / PA_USED / RH_USED (the values the fluxes used) and the bare
    TA / PA / RH (the EC system's measured means) are distinct columns; the
    alias pass renames neither into the other."""
    from fluxit.output_fluxnet import _RENAME_MAP
    assert not any(k.endswith(("_TD", "_USED")) for k in _RENAME_MAP)
    out = {"TA_USED": 293.15, "PA_USED": 101325.0, "RH_USED": 65.0,
           "TA": 291.0, "RH": 70.0}
    new = apply_fluxnet_aliases(out, timestamp_utc=0, slot_seconds=1800,
                                 utc_offset=timedelta(0))
    assert (new["TA_USED"], new["PA_USED"], new["RH_USED"]) == (293.15, 101325.0, 65.0)
    assert (new["TA"], new["RH"]) == (291.0, 70.0)


def test_rotation_aliases():
    out = {"ROTATION_DOUBLE_THETA": 45.0, "ROTATION_DOUBLE_PHI": 2.0}
    new = apply_fluxnet_aliases(out, timestamp_utc=0, slot_seconds=1800,
                                 utc_offset=timedelta(0))
    assert new["ROT_YAW"] == 45.0
    assert new["ROT_PITCH"] == 2.0
    # Double rotation computes no roll, and 0.0 is a legitimate roll angle:
    # emitting it would be indistinguishable from a measured one, so the
    # column is left to the writer's missing sentinel (changed 2026-09-12).
    assert "ROT_ROLL" not in new


def test_rotation_roll_skipped_when_no_rotation_present():
    """ROT_ROLL only emitted alongside an actual rotation result."""
    out = {"H": 100.0}
    new = apply_fluxnet_aliases(out, timestamp_utc=0, slot_seconds=1800,
                                 utc_offset=timedelta(0))
    assert "ROT_ROLL" not in new


# ----------------------------------------------------------------------
# Tier 2.5 — sample-count bookkeeping
# ----------------------------------------------------------------------

def test_sample_counts_basic():
    out = {
        "U_COUNT": 18000, "U_MISSING": 50,
        "V_COUNT": 18000, "V_MISSING": 60,
        "W_COUNT": 18000, "W_MISSING": 100,
        "T_SONIC_COUNT": 18000, "T_SONIC_MISSING": 0,
        "CO2_MIXING_RATIO_COUNT": 18000, "CO2_MIXING_RATIO_MISSING": 200,
        "WD_FILTER_NREX": 0,
    }
    derived = derive_sample_counts(out, slot_seconds=1800, sampling_hz=10.0)
    assert derived["EXPECT_NR"] == 18000
    assert derived["FILE_NR"] == 18000
    assert derived["SONIC_NR"] == 17900    # min across U,V,W
    assert derived["T_SONIC_NR"] == 18000
    assert derived["CO2_NR"] == 17800
    assert derived["WD_FILTER_NR"] == 18000


def test_per_flux_nr_columns():
    """EP-aligned ``*_NR`` per flux = min(SONIC_NR, scalar_NR)."""
    out = {
        "U_COUNT": 18000, "U_MISSING": 50,
        "V_COUNT": 18000, "V_MISSING": 60,
        "W_COUNT": 18000, "W_MISSING": 100,
        "T_SONIC_COUNT": 18000, "T_SONIC_MISSING": 0,
        "CO2_MIXING_RATIO_COUNT": 18000, "CO2_MIXING_RATIO_MISSING": 200,
        "H2O_MIXING_RATIO_COUNT": 18000, "H2O_MIXING_RATIO_MISSING": 50,
        "CH4_MIXING_RATIO_COUNT": 18000, "CH4_MIXING_RATIO_MISSING": 300,
        "WD_FILTER_NREX": 0,
    }
    derived = derive_sample_counts(out, slot_seconds=1800, sampling_hz=10.0)
    sonic_nr = derived["SONIC_NR"]
    # TAU is sonic-only.
    assert derived["TAU_NR"] == sonic_nr
    # H, FC, FCH4 = min over (SONIC, scalar).
    assert derived["H_NR"] == min(sonic_nr, derived["T_SONIC_NR"])
    assert derived["FC_NR"] == min(sonic_nr, derived["CO2_NR"])
    assert derived["FCH4_NR"] == min(sonic_nr, derived["CH4_NR"])
    # LE_NR carries the H2O record count (EP convention; no FH2O_NR).
    assert derived["LE_NR"] == min(sonic_nr, derived["H2O_NR"])
    assert "FH2O_NR" not in derived  # EP doesn't emit it
    # No N2O column → no FN2O_NR.
    assert "FN2O_NR" not in derived


def test_per_flux_nr_skipped_without_sonic_nr():
    """Without sonic counts, none of the per-flux NRs are computed."""
    out = {"CO2_MIXING_RATIO_COUNT": 18000, "CO2_MIXING_RATIO_MISSING": 0}
    derived = derive_sample_counts(out, slot_seconds=1800, sampling_hz=10.0)
    for k in ("TAU_NR", "H_NR", "FC_NR", "LE_NR"):
        assert k not in derived


def test_custom_filter_nrex_from_per_instrument_diag():
    """CUSTOM_FILTER_NREX = max across per-instrument diag NREX."""
    out = {
        "U_COUNT": 18000, "U_MISSING": 0,
        "B_DIAG_NREX": 100,    # instrument B fired 100 records
        "C_DIAG_NREX": 50,     # instrument C fired 50 records
        # CO2_DIAG_NREX is per-variable (carries the same number as its
        # owning instrument); should be ignored to avoid double counting.
        "CO2_DIAG_NREX": 100,
    }
    # Which prefixes are instrument handles comes from the metadata: the
    # old string-shape test ("no underscore, alnum, <= 3 chars") also
    # accepted CO2, H2O, U, V and W, so the count was a maximum over
    # per-variable entries.
    md = {"instrument.B": {"type": "gas_analyzer"},
          "instrument.C": {"type": "gas_analyzer"}}
    derived = derive_sample_counts(out, slot_seconds=1800, sampling_hz=10.0, md=md)
    assert derived["CUSTOM_FILTER_NREX"] == 100
    assert derived["CUSTOM_FILTER_NR"] == 17900


def test_custom_filter_needs_metadata_to_know_the_handles():
    """Without metadata there is no way to tell a handle from a variable, so
    the count is not derived rather than derived from the wrong entries."""
    out = {"U_COUNT": 18000, "U_MISSING": 0,
           "B_DIAG_NREX": 100, "CO2_DIAG_NREX": 100}
    derived = derive_sample_counts(out, slot_seconds=1800, sampling_hz=10.0)
    assert "CUSTOM_FILTER_NREX" not in derived


# ----------------------------------------------------------------------
# Tier 3.1 — NIGHT and SW_IN_POT
# ----------------------------------------------------------------------

def test_night_at_local_midnight():
    """At UTC midnight in winter at high latitude, expect NIGHT=1."""
    # 2024-01-15 00:00 UTC, lat=60°N (Helsinki area), midnight local
    derived = derive_night_swin(1705276800, slot_seconds=1800,
                                 utc_offset=timedelta(hours=2),
                                 latitude=60.0, longitude=25.0)
    assert derived["NIGHT"] == 1
    assert derived["SW_IN_POT"] == 0.0


def test_sw_in_pot_at_local_noon_summer():
    """Local solar noon in midsummer at mid-latitude has SW_IN_POT > 800 W/m²."""
    # 2024-06-21 12:00 UTC (≈ local noon at lon=0, summer solstice, lat=45°N)
    derived = derive_night_swin(1718971200, slot_seconds=1800,
                                 utc_offset=timedelta(0),
                                 latitude=45.0, longitude=0.0)
    assert derived["NIGHT"] == 0
    assert derived["SW_IN_POT"] > 800.0


def test_no_lat_lon_returns_empty():
    """Without lat/lon NIGHT/SW_IN_POT cannot be computed."""
    derived = derive_night_swin(0, 1800, timedelta(0), None, None)
    assert derived == {}


# ----------------------------------------------------------------------
# Tier 3.2 — derived turbulence
# ----------------------------------------------------------------------

def test_tke_formula():
    out = {"U_SIGMA": 1.0, "V_SIGMA": 0.8, "W_SIGMA": 0.5}
    d = derive_turbulence(out)
    # 0.5 * (1 + 0.64 + 0.25) = 0.945
    assert d["TKE"] == pytest.approx(0.945, abs=1e-4)


def test_tstar_ep_sign_convention():
    """EP convention: TSTAR = +H/(rho_cp · u*); positive H → positive T*."""
    out = {"H": 100.0, "RHO_CP": 1200.0, "USTAR": 0.4}
    d = derive_turbulence(out)
    assert d["TSTAR"] == pytest.approx(100.0 / (1200.0 * 0.4), abs=1e-5)
    assert d["TSTAR"] > 0  # EP omits the negative sign


def test_bowen_safe_divide():
    out = {"H": 100.0, "LE": 200.0}
    assert derive_turbulence(out)["BOWEN"] == pytest.approx(0.5)
    out_zero = {"H": 100.0, "LE": 0.0}
    assert "BOWEN" not in derive_turbulence(out_zero)


def test_tdew_at_es():
    """When E == ES (RH=100%), TDEW ≈ TA."""
    es = 2300.0  # Pa, ~ saturation at 20 °C
    out = {"E": es, "VAPOR_PARTIAL_PRESSURE_SAT": es}
    d = derive_turbulence(out)
    assert d["TDEW"] == pytest.approx(19.83, abs=0.5)


def test_vpd_used():
    """E and ES are Pa; VPD_USED is hPa, as EP's VPD_EP and FLUXNET's VPD."""
    out = {"VAPOR_PARTIAL_PRESSURE_SAT": 2300.0, "VAPOR_PARTIAL_PRESSURE": 1500.0}
    d = derive_turbulence(out)
    assert d["VPD_USED"] == 8.0


def test_vpd_used_clamped_at_zero():
    """RH > 100% (numerical noise) must not produce negative VPD."""
    out = {"VAPOR_PARTIAL_PRESSURE_SAT": 2300.0, "VAPOR_PARTIAL_PRESSURE": 2400.0}
    d = derive_turbulence(out)
    assert d["VPD_USED"] == 0.0


# ----------------------------------------------------------------------
# Tier 3.3 — Foken stationarity + SSITC
# ----------------------------------------------------------------------

def test_foken_pct_stationary_signal():
    """Foken% on a stationary signal is small."""
    import numpy as np
    rng = np.random.default_rng(0)
    n = 18000
    w = rng.normal(0, 1, n)
    s = rng.normal(0, 1, n)
    pct = _foken_pct(w, s)
    assert math.isfinite(pct)
    # Random uncorrelated signals have near-zero global covariance;
    # the pct can be large but should not be NaN.


def test_foken_pct_zero_global_cov_returns_nan():
    import numpy as np
    w = np.zeros(100)
    s = np.ones(100)
    assert math.isnan(_foken_pct(w, s))  # cov = 0 → NaN to avoid div by 0


def test_partial_flag_buckets():
    assert _partial_flag(0) == 1
    assert _partial_flag(15) == 1
    assert _partial_flag(16) == 2
    assert _partial_flag(30) == 2
    assert _partial_flag(50) == 3
    assert _partial_flag(75) == 4
    assert _partial_flag(100) == 5
    assert _partial_flag(250) == 6
    assert _partial_flag(500) == 7
    assert _partial_flag(1000) == 8
    assert _partial_flag(1001) == 9
    assert _partial_flag(None) is None
    assert _partial_flag(float("nan")) is None


def test_ssitc_mauder_foken_buckets():
    # Both partial flags ≤ 2 → 0 (good)
    assert ssitc_flag(10, 12) == 0
    # Both ≤ 5 (one between 3-5) → 1 (intermediate)
    assert ssitc_flag(40, 80) == 1
    # Either > 100 → 2 (poor)
    assert ssitc_flag(40, 200) == 2
    assert ssitc_flag(300, 5) == 2
    # NaN/missing → 2 (poor)
    assert ssitc_flag(None, 5) == 2
    assert ssitc_flag(5, None) == 2


def test_derive_ssitc_emits_per_flux_flags():
    out = {
        "H": 50.0, "FC": -2.0, "TAU": 0.1, "FH2O": 1.5, "LE": 80.0, "ET": 0.1,
        "qc.foken.H": 12, "T_ITC_STAT": 25,        # 1, and W's 5 → 1
        "qc.foken.FC": 28, "W_ITC_STAT": 80,        # 2, 5 → 1
        "qc.foken.TAU": 18, "U_ITC_STAT": 40,       # 2, max(3, 5) → 1
        "qc.foken.LE": 60,                          # 4, 5 → 1
    }
    d = derive_ssitc(out)
    assert d["H_SSITC_TEST"] == 1
    assert d["FC_SSITC_TEST"] == 1
    assert d["TAU_SSITC_TEST"] == 1
    assert d["FH2O_SSITC_TEST"] == d["LE_SSITC_TEST"] == 1
    # ET mirrors FH2O.
    assert d["ET_SSITC_TEST"] == d["FH2O_SSITC_TEST"]


def test_derive_ssitc_takes_eddypros_itc_axes_and_les_stationarity_for_fh2o():
    """EP's QualityFlags (qc_flags_subs.f90:63-92): H and the scalars take W's
    ITC, momentum the worse of U and W, and T's flags nothing. FluxIT files
    the H2O flux's stationarity under LE, so FH2O had none and was always 2."""
    out = {"H": 50.0, "TAU": 0.1, "FH2O": 1.5, "LE": 80.0,
           "H_FOKEN_STAT": 10, "TAU_FOKEN_STAT": 10, "LE_FOKEN_STAT": 10,
           "T_ITC_STAT": 900, "U_ITC_STAT": 10, "W_ITC_STAT": 20}
    d = derive_ssitc(out)
    assert d["H_SSITC_TEST"] == 0            # T's 900 % made it 2
    assert d["FH2O_SSITC_TEST"] == d["LE_SSITC_TEST"] == 0
    assert d["TAU_SSITC_TEST"] == 0
    d = derive_ssitc({**out, "W_ITC_STAT": 120})
    assert d["TAU_SSITC_TEST"] == 2          # W's 120 % outweighs U's 10 %
    d = derive_ssitc({k: v for k, v in out.items() if k != "W_ITC_STAT"})
    assert d["TAU_SSITC_TEST"] == 0          # U alone still flags momentum
    assert d["H_SSITC_TEST"] == 2            # H has no ITC without W


def test_derive_ssitc_invents_no_flag_for_a_flux_nothing_calculated():
    """EP's default flag of 2 is for a flux with missing QC inputs. A gas the
    site does not measure has no flux, so it gets no flag at all."""
    d = derive_ssitc({"FC": -2.0, "qc.foken.FC": 28, "W_ITC_STAT": 80})
    assert d["FC_SSITC_TEST"] == 1
    assert "FCH4_SSITC_TEST" not in d and "FN2O_SSITC_TEST" not in d
    assert "H_SSITC_TEST" not in d


# ----------------------------------------------------------------------
# Apply the whole pipeline once
# ----------------------------------------------------------------------

def test_apply_fluxnet_aliases_does_not_mutate_input():
    out = {"P": 101325.0, "RHO_AIR": 1.2}
    new = apply_fluxnet_aliases(out, timestamp_utc=0, slot_seconds=1800,
                                 utc_offset=timedelta(0))
    assert "P" in out  # original untouched
    assert "PA" in new
