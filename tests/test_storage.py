"""Tests for single-point storage flux (EP ``storage.f90`` port)."""
from __future__ import annotations

import math

import pytest

from fluxit.storage import (
    _MW_H2O,
    _RHO_WATER,
    SOURCE_PROFILE,
    SOURCE_SINGLE_POINT,
    compute_single_point_storage,
    fill_storage,
    fill_storage_columns,
    storage_keys,
    storage_terms,
)


def _mk(**overrides):
    """Default 'realistic' SI-unit slot result with overrides.

    Uses the **wet** mole-fraction columns (``CO2`` / ``H2O`` / ``CH4``)
    that EP's ``Stats%chi`` is in — the storage formula references those,
    not the ``*_DRY`` mixing ratios.
    """
    base = {
        "TA_USED": 293.15,             # K
        "PA_USED": 101325.0,           # Pa
        "AIR_RHO_CP": 1200.0,          # J/m³/K
        "SPECIFIC_HEAT_EVAP": 2.45e6,  # J/kg
        "CO2": 400e-6,                 # mol/mol (wet)
        "H2O": 10e-3,                  # mol/mol (wet)
        "CH4": 1.9e-6,                 # mol/mol (wet)
    }
    base.update(overrides)
    return base


def test_no_previous_returns_empty():
    assert compute_single_point_storage(_mk(), {}, z=2.0, slot_seconds=1800) == {}


def test_missing_height_returns_empty():
    cur = _mk()
    prev = _mk(TA_USED=293.0)
    assert compute_single_point_storage(cur, prev, z=None, slot_seconds=1800) == {}
    assert compute_single_point_storage(cur, prev, z=0.0, slot_seconds=1800) == {}


def test_zero_change_yields_zero_storage():
    cur = _mk()
    prev = _mk()  # identical means → zero rate of change
    out = compute_single_point_storage(cur, prev, z=2.5, slot_seconds=1800)
    assert out["SH_SINGLE"] == 0.0
    assert out["SC_SINGLE"] == 0.0
    assert out["SH2O_SINGLE"] == 0.0
    assert out["SLE_SINGLE"] == 0.0
    assert out["SET_SINGLE"] == 0.0


def test_sensible_heat_storage_formula():
    """SH = ρ_cp · ΔT · z / Δt (matches EP storage.f90:165)."""
    cur = _mk(TA_USED=294.15)
    prev = _mk(TA_USED=293.15)  # ΔT = +1 K
    out = compute_single_point_storage(cur, prev, z=3.0, slot_seconds=1800)
    expected = 1200.0 * 1.0 * 3.0 / 1800.0  # 2.0 W/m²
    assert out["SH_SINGLE"] == pytest.approx(expected, abs=1e-6)


def test_co2_storage_formula():
    """SC = Δχ_wet · ρ_mol · z / Δt (matches EP storage.f90:178-181)."""
    cur = _mk(CO2=410e-6)
    prev = _mk(CO2=400e-6)  # +10 ppm
    out = compute_single_point_storage(cur, prev, z=2.0, slot_seconds=1800)
    rho_mol = 101325.0 / (8.31446 * 293.15)
    expected = (10e-6) * rho_mol * 2.0 / 1800.0
    assert out["SC_SINGLE"] == pytest.approx(expected, abs=1e-12)
    assert out["SC_SINGLE"] > 0  # CO2 increased → positive storage


def test_h2o_le_and_et_consistency():
    """SLE = SH2O · MW_H2O · λ; SET = SH2O · MW_H2O / ρ_w × 3600 × 1000 (mm/h)."""
    cur = _mk(H2O=11e-3)
    prev = _mk(H2O=10e-3)
    out = compute_single_point_storage(cur, prev, z=2.0, slot_seconds=1800)
    sh2o = out["SH2O_SINGLE"]
    assert sh2o > 0
    assert out["SLE_SINGLE"] == pytest.approx(sh2o * _MW_H2O * 2.45e6, abs=1e-12)
    expected_set = sh2o * _MW_H2O / _RHO_WATER * 3600.0 * 1000.0
    assert out["SET_SINGLE"] == pytest.approx(expected_set, abs=1e-12)


def test_negative_change_negative_storage():
    cur = _mk(CO2=395e-6)
    prev = _mk(CO2=400e-6)
    out = compute_single_point_storage(cur, prev, z=2.0, slot_seconds=1800)
    assert out["SC_SINGLE"] < 0


def test_missing_inputs_skip_individual_species():
    """When a gas mean is missing, only that species is skipped."""
    cur = _mk()
    cur.pop("CH4")
    prev = _mk(CO2=399e-6, H2O=10.5e-3)
    out = compute_single_point_storage(cur, prev, z=2.0, slot_seconds=1800)
    assert "SC_SINGLE" in out
    assert "SH2O_SINGLE" in out
    assert "SCH4_SINGLE" not in out
    assert "SN2O_SINGLE" not in out


def test_falls_back_to_dry_when_wet_missing():
    """When only the ``_DRY`` columns are present, storage still computes."""
    cur = {"TA_USED": 293.15, "AIR_RHO_CP": 1200.0, "PA_USED": 101325.0,
           "CO2_DRY": 405e-6}
    prev = {"TA_USED": 293.15, "CO2_DRY": 400e-6}
    out = compute_single_point_storage(cur, prev, z=2.0, slot_seconds=1800)
    assert "SC_SINGLE" in out
    assert out["SC_SINGLE"] > 0  # increase → positive


def test_falls_back_to_legacy_keys():
    """If only ``RHO_CP`` / ``LAMBDA`` are present, still works."""
    cur = {"TA_USED": 293.15, "RHO_CP": 1200.0, "LAMBDA": 2.45e6,
           "PA_USED": 101325.0, "CO2": 405e-6}
    prev = {"TA_USED": 293.0, "CO2": 400e-6}
    out = compute_single_point_storage(cur, prev, z=2.0, slot_seconds=1800)
    assert "SH_SINGLE" in out
    assert "SC_SINGLE" in out
    # SH = 1200 · 0.15 · 2 / 1800 = 0.2 W/m²
    assert out["SH_SINGLE"] == pytest.approx(0.2, abs=1e-6)


def test_the_measured_ta_is_not_the_used_one():
    """Storage needs the temperature and pressure the fluxes used. The bare TA
    and PA are the EC system's own measurements, which the fluxes may not have
    used (biomet has priority), so a slot carrying only those gets none."""
    cur = {"TA": 293.15, "PA": 101325.0, "AIR_RHO_CP": 1200.0, "CO2": 405e-6}
    prev = {"TA": 293.0, "CO2": 400e-6}
    out = compute_single_point_storage(cur, prev, z=2.0, slot_seconds=1800)
    assert "SH_SINGLE" not in out
    assert "SC_SINGLE" not in out


def test_does_not_mutate_inputs():
    cur = _mk(CO2=405e-6)
    prev = _mk()
    cur_copy = dict(cur)
    prev_copy = dict(prev)
    compute_single_point_storage(cur, prev, z=2.0, slot_seconds=1800)
    assert cur == cur_copy
    assert prev == prev_copy


def test_invalid_temperature_returns_empty_for_gases():
    """ρ_mol from ideal gas needs T > 0 K; missing TA → no gas storage."""
    cur = _mk()
    cur.pop("TA_USED")
    prev = _mk(CO2=399e-6)
    out = compute_single_point_storage(cur, prev, z=2.0, slot_seconds=1800)
    assert "SC_SINGLE" not in out
    assert "SH2O_SINGLE" not in out
    # SH still skipped because it needs TA too.
    assert "SH_SINGLE" not in out


def test_storage_values_finite():
    """Spot-check magnitudes are physically plausible."""
    # 30-min slot, 1 ppm CO2 increase, z = 2 m → SC ≈ 0.046 µmol/m²/s
    rho_mol = 101325.0 / (8.31446 * 293.15)
    expected = 1e-6 * rho_mol * 2.0 / 1800.0
    cur = _mk(CO2=401e-6)
    prev = _mk()
    out = compute_single_point_storage(cur, prev, z=2.0, slot_seconds=1800)
    assert out["SC_SINGLE"] == pytest.approx(expected)
    # As µmol/m²/s the value should be order 0.01–0.1 — sanity check.
    assert 0.01 < expected * 1e6 < 1.0


# ── The unsuffixed storage terms (task 026) ──────────────────────────────

def test_fill_takes_the_profile_where_there_is_one():
    assert fill_storage(2.0, 1.0) == (2.0, SOURCE_PROFILE)


def test_fill_falls_back_to_the_single_point():
    assert fill_storage(None, 1.0) == (1.0, SOURCE_SINGLE_POINT)
    # A non-finite profile value is no value.
    assert fill_storage(float("nan"), 1.0) == (1.0, SOURCE_SINGLE_POINT)


def test_fill_with_both_missing_is_missing():
    assert fill_storage(None, None) == (None, None)
    assert fill_storage(float("nan"), float("inf")) == (None, None)


def test_without_a_profile_every_term_is_its_single_point_twin():
    cur = _mk(CO2=401e-6, H2O=10.1e-3, CH4=1.91e-6, TA_USED=293.25)
    single = compute_single_point_storage(cur, _mk(), z=2.0, slot_seconds=1800)
    filled = fill_storage_columns(single)
    assert {"SC", "SH2O", "SCH4", "SH", "SLE", "SET"} <= set(filled)
    for term in ("SC", "SH2O", "SCH4", "SH", "SLE", "SET"):
        assert filled[term] == single[f"{term}_SINGLE"], term
        assert filled[f"{term}_SOURCE"] == SOURCE_SINGLE_POINT
    # No single-point N2O, no profile: no term at all, not a NaN.
    assert "SN2O" not in filled and "SN2O_SOURCE" not in filled


def test_a_profile_value_wins_term_by_term():
    single = {"SC_SINGLE": 1e-6, "SLE_SINGLE": 5.0}
    filled = fill_storage_columns(single, profile={"SC": 3e-6, "SH": 7.0})
    assert (filled["SC"], filled["SC_SOURCE"]) == (3e-6, SOURCE_PROFILE)
    assert (filled["SLE"], filled["SLE_SOURCE"]) == (5.0, SOURCE_SINGLE_POINT)
    # The profile alone is enough: no single point needed.
    assert (filled["SH"], filled["SH_SOURCE"]) == (7.0, SOURCE_PROFILE)


def test_each_term_sits_between_its_single_point_twin_and_its_source():
    keys = storage_keys()
    for term in storage_terms():
        i = keys.index(term)
        assert keys[i - 1] == f"{term}_SINGLE" and keys[i + 1] == f"{term}_SOURCE"
    assert {"SC", "SH2O", "SCH4", "SN2O", "SH", "SLE", "SET"} <= set(storage_terms())


def test_the_output_schema_carries_the_terms_beside_their_twins():
    from fluxit.run import _fluxnet_align_schema
    schema = _fluxnet_align_schema(["FC", "LE", "H"])
    for term in ("SC", "SH2O", "SCH4", "SN2O", "SH", "SLE", "SET"):
        assert schema.count(term) == 1, term
        assert schema.index(term) == schema.index(f"{term}_SINGLE") + 1


def test_a_term_has_its_twins_type_and_units():
    from fluxit.units_profiles import get_profile_units
    from fluxit.variables_taxonomy import get_var_type
    fluxnet = get_profile_units("FLUXNET")
    for term in storage_terms():
        assert get_var_type(term) == get_var_type(f"{term}_SINGLE") != "unknown", term
        assert get_var_type(f"{term}_SOURCE") == "unknown"
    # What clean_fluxes adds them to: SC in umol m-2 s-1 like FC, SLE and SH
    # in W m-2 like LE and H.
    assert fluxnet[get_var_type("SC")] == fluxnet[get_var_type("FC")] == "umol/m^2/s"
    assert fluxnet[get_var_type("SLE")] == fluxnet[get_var_type("LE")] == "W/m^2"
    assert fluxnet[get_var_type("SH")] == fluxnet[get_var_type("H")] == "W/m^2"


def test_the_writer_writes_each_term_beside_its_twin(tmp_path):
    """Two consecutive slots: the first has no storage (no previous slot),
    the second the same number under both names, scaled alike, and says it
    came from the single point."""
    import csv
    from dataclasses import dataclass

    from fluxit.config import SysCfg, normalize_cfg
    from fluxit.writer import OrderedWriter, ResultRow

    @dataclass
    class _Slot:
        timestamp: int
        ts_label: str
        file_path: str = "/p"
        store_dir: object = None

    cfg = normalize_cfg({"project.id": "T", "units.enabled": "true",
                         "units.output_profile": "FLUXNET"},
                        str(tmp_path / "p.ini"))
    syscfg = SysCfg(input_dir=tmp_path, output_path=tmp_path / "out.csv",
                    output_format="csv", slot_seconds=1800,
                    input_timezone="UTC", glob_pattern="*", cfg=cfg)
    keys = ["FC"] + storage_keys()
    writer = OrderedWriter(syscfg, [_Slot(0, "0"), _Slot(1800, "1")],
                           project_id="T", project_version="v",
                           slot_res_keys=keys, storage_z=2.0)
    for ts, co2 in ((0, 400e-6), (1800, 401e-6)):
        writer.submit(ResultRow(timestamp=ts, ts_label=str(ts),
                                data={**_mk(CO2=co2), "FC": 1e-6},
                                file_path="/p", file_hash="h", status="ok"))
    writer.close()
    with syscfg.output_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert "SC" not in rows[0] or rows[0]["SC"] in ("", "-9999")
    second = rows[1]
    rho_mol = 101325.0 / (8.31446 * 293.15)
    expected_umol = 1e-6 * rho_mol * 2.0 / 1800.0 * 1e6
    assert float(second["SC"]) == pytest.approx(expected_umol, rel=1e-4)
    assert second["SC"] == second["SC_SINGLE"]
    assert second["SC_SOURCE"] == SOURCE_SINGLE_POINT
    assert second["SH"] == second["SH_SINGLE"] and second["SH_SOURCE"] == SOURCE_SINGLE_POINT
    assert second["SLE"] == second["SLE_SINGLE"]
