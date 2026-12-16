"""The reuse path must produce the same output as a fresh run.

Before this, a reused slot's output was built by INVERTING the previous run's
output CSV — undoing the output-label rename, the output-unit scaling and the
text round trip — and then patching the recomputed downstream over the top. None
of those three inverted cleanly, and 71 of 424 columns differed from a fresh run
over 2927 slots:

  * ``T_SONIC_SIGMA`` off by exactly +273.15 — an affine K->degC conversion
    applied to a dispersion statistic, which must take only the multiplicative
    part;
  * ``*_NUM_SPIKES`` lost, and ``CUSTOM_FILTER_NR`` / ``TKE`` / ``*_SS_TEST``
    appearing where a fresh run emitted nothing — raw/QC diagnostic columns
    displaced by the label round trip;
  * ~52 columns differing at ~1e-13 from the CSV text round trip.

The fix reconstructs the aggregates from the JSON cache alone (internal keys,
canonical SI, full float precision) and then calls the SAME
``_flatten_aggregates`` a fresh run calls, so the two agree by construction.

These tests pin the invariants that makes that true. The end-to-end proof is in
docs/evidence/2026-09-06-fix-report.md: 424/424 columns identical over 2927 slots, bar the two
provenance columns that are meant to differ.
"""

from __future__ import annotations

import json

import pytest

from fluxit.aggregates import Aggregates, SonicResults
from fluxit.run import (
    _flatten_aggregates,
    _rebuild_aggregates_from_reuse,
    _write_reuse_cache,
)


def _populated_results() -> Aggregates:
    res = Aggregates()
    sa = SonicResults(anemometer_id="A")
    sa.st = {
        "U@A": 3.25, "U@A_STD": 0.5123456789012345,
        "T_SONIC@A": 293.15, "T_SONIC@A_STD": 0.0858192960020011,
        "U@A_COUNT": 36000, "U@A_MISSING": 0,
    }
    sa.cv = {"W@A": {"T_SONIC@A": 0.05123, "U@A": -0.0212}}
    sa.raw = {"U_spikes": 3, "nrex.wd_filter": 0}
    # WD_MAG: the same direction against magnetic north (declination 12.5)
    sa.tu = {"WD": 212.53125, "WD_MAG": 200.03125, "WD_SIGMA": 18.0625}
    res.sa["A"] = sa
    return res


def _roundtrip(res: Aggregates, tmp_path) -> Aggregates:
    """Write the cache exactly as a run does, then rebuild from it."""
    _write_reuse_cache({"_output_dir": str(tmp_path), "project.id": "T"}, 1700000000, res)
    payload = json.loads(
        next((tmp_path / "reuse_cache").glob("*/1700000000.json")).read_text(encoding="utf-8"))
    return _rebuild_aggregates_from_reuse({}, {}, payload)


def test_cache_roundtrip_preserves_every_raw_phase_section(tmp_path):
    before = _populated_results()
    after = _roundtrip(before, tmp_path)
    for section in ("st", "cv", "raw", "tu"):
        assert getattr(after.sa["A"], section) == getattr(before.sa["A"], section), section


def test_cache_roundtrip_is_bit_exact_on_floats(tmp_path):
    """json round-trips a Python float exactly; the old CSV path did not.

    The ~1e-13 noise across ~52 columns came from the text round trip, so this
    is the invariant that removes it.
    """
    before = _populated_results()
    after = _roundtrip(before, tmp_path)
    for key, value in before.sa["A"].st.items():
        got = after.sa["A"].st[key]
        assert got == value, f"{key}: {got!r} != {value!r}"
    assert after.sa["A"].tu["WD"] == 212.53125


def test_dispersion_statistics_are_not_offset_by_a_unit_conversion(tmp_path):
    """T_SONIC_STD must survive as a dispersion, not gain +273.15."""
    before = _populated_results()
    after = _roundtrip(before, tmp_path)
    assert after.sa["A"].st["T_SONIC@A_STD"] == pytest.approx(0.0858192960020011)
    assert after.sa["A"].st["T_SONIC@A_STD"] < 1.0


def test_flatten_agrees_between_a_fresh_and_a_restored_aggregate(tmp_path):
    """The whole point: one flatten, two paths, identical output.

    A fresh run flattens the aggregates it computed; a reused run flattens the
    aggregates it restored. If the restore is faithful the flattened dicts are
    equal, which is what makes the two runs byte-identical downstream.
    """
    before = _populated_results()
    after = _roundtrip(before, tmp_path)
    alias_map: dict[str, str] = {}
    assert _flatten_aggregates(after, alias_map) == _flatten_aggregates(before, alias_map)


def test_raw_diagnostics_survive_the_roundtrip(tmp_path):
    """*_NUM_SPIKES and friends live in res.raw and were being lost."""
    before = _populated_results()
    after = _roundtrip(before, tmp_path)
    assert after.sa["A"].raw["U_spikes"] == 3
    assert "nrex.wd_filter" in after.sa["A"].raw


def test_wind_direction_survives_the_roundtrip(tmp_path):
    """WD / WD_SIGMA are raw-phase; nothing downstream recomputes them."""
    before = _populated_results()
    after = _roundtrip(before, tmp_path)
    assert after.sa["A"].tu["WD"] == pytest.approx(212.53125)
    assert after.sa["A"].tu["WD_MAG"] == pytest.approx(200.03125)
    assert after.sa["A"].tu["WD_SIGMA"] == pytest.approx(18.0625)


def test_the_output_carries_the_magnetic_direction_beside_wd(tmp_path):
    """fluxit-059: WD_MAG is written beside WD, fresh or reused, for
    clean_fluxes' invalid sectors (DESIGN.md D16)."""
    before = _populated_results()
    after = _roundtrip(before, tmp_path)
    for res in (before, after):
        out = _flatten_aggregates(res, {})
        assert out["WD"] == 212.53125
        assert out["WD_MAG"] == 200.03125


def test_counters_stay_integers_through_the_cache(tmp_path):
    """A counter is a Python int that ``wrap_res_quantities`` wraps as a
    dimensionless Quantity. The cache wrote ``float(magnitude)``, so a run
    from the cache wrote ``35995.0`` where the fresh run wrote ``35995``
    (fluxit-190, 34 columns on long). It keeps the int now; a float stays a
    float."""
    from fluxit.units import wrap_res_quantities

    res = _populated_results()
    sa = res.sa["A"]
    sa.raw = wrap_res_quantities({}, {"U_spikes": 3, "nrex.wd_filter": 0,
                                      "rotation.sector": 1, "qc.hf5.U@A": 2.0})
    sa.st = {**sa.st, **wrap_res_quantities({}, {"U@A_COUNT": 36000, "U@A_MISSING": 0})}
    after = _roundtrip(res, tmp_path).sa["A"]
    for section, key, value in (("raw", "U_spikes", 3), ("raw", "nrex.wd_filter", 0),
                                ("raw", "rotation.sector", 1), ("st", "U@A_COUNT", 36000),
                                ("st", "U@A_MISSING", 0)):
        # Since fluxit-216 the cache keeps the unit too: the quantity
        # comes back as the fresh run held it.
        got, fresh = getattr(after, section)[key], getattr(sa, section)[key]
        assert type(got.magnitude) is int and got.magnitude == value, f"{key}: {got!r}"
        assert str(got.units) == str(fresh.units)
        assert str(got.magnitude) == str(fresh.magnitude)
    assert type(after.raw["qc.hf5.U@A"].magnitude) is float
    assert after.raw["qc.hf5.U@A"].magnitude == 2.0


def test_multi_sonic_roundtrip(tmp_path):
    res = _populated_results()
    sa_c = SonicResults(anemometer_id="C")
    sa_c.st = {"U@C": 2.5}
    sa_c.tu = {"WD": 45.0}
    res.sa["C"] = sa_c
    after = _roundtrip(res, tmp_path)
    assert set(after.sa) == {"A", "C"}
    assert after.sa["C"].tu["WD"] == 45.0
