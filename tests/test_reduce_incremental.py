"""Reduction recomputes what changed and merges it into what did not.

Every reduction product is written whole — ``summary.parquet`` is one file, the
spectra and correlation directories are one file per month. So a partial
reduction is only safe if it merges: writing the two slots that changed,
without carrying the rest over, leaves a two-row ``summary.parquet`` where a
200-row one had been. That is exactly what the fused onboard-and-reduce did.

What counts as changed is a fingerprint over three things and only these three:
the source file's hash, the slot's resolved metadata (from the store's own
timeline, which onboarding rewrites when metadata drifts), and the reduction
recipe version. Anything else is not allowed to matter, or the products stop
being the output of a known recipe.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from fluxit import run as fluxit_run
from fluxit.store import Store


_MD = """[Site]
latitude = 55.486
longitude = 11.646
elevation = 40
measurement_height = 3.5
canopy_height = {canopy_height}
sampling_frequency = 10
utc_offset = +00:00
input_timestamp = utc
input_timestamp_reference = start

[instrument.A]
id = sonic
type = anemometer
model = csat3
height = 3.5
north_offset = {north_offset}
wformat = uvw
wref = spar

[instrument.B]
id = irga
type = gas_analyzer
model = LI-7200
path_type = closed

[profile.v1]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B, H2O_MIXING_RATIO@B
expected_cols = 6

[vid.U@A]
source_units = m/s

[vid.V@A]
source_units = m/s

[vid.W@A]
source_units = m/s

[vid.T_SONIC@A]
source_units = K

[vid.CO2_MIXING_RATIO@B]
source_units = mol/mol

[vid.H2O_MIXING_RATIO@B]
source_units = mol/mol

[metadata.defaults]
profile_id = v1
"""


def _slot_csv(path, seed=0, n_rows=600):
    rng = np.random.default_rng(seed)
    cols = [
        2.0 + 0.4 * rng.standard_normal(n_rows),
        0.1 * rng.standard_normal(n_rows),
        0.2 * rng.standard_normal(n_rows),
        290.0 + 0.3 * rng.standard_normal(n_rows),
        400e-6 + 5e-6 * rng.standard_normal(n_rows),
        10e-3 + 0.5e-3 * rng.standard_normal(n_rows),
    ]
    path.write_text("\n".join(
        ",".join(f"{c[i]:.6g}" for c in cols) for i in range(n_rows)
    ) + "\n", encoding="utf-8")


@pytest.fixture
def site(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(); out.mkdir()
    md = tmp_path / "metadata.ini"
    store_dir = tmp_path / "store"
    ini = tmp_path / "project.ini"

    def write_md(north_offset="0", canopy_height="1.0"):
        md.write_text(_MD.format(north_offset=north_offset,
                                 canopy_height=canopy_height),
                      encoding="utf-8")

    write_md()
    ini.write_text(
        "[project]\nid = INC\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
        f"store_dir = {store_dir}\n\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")

    def add_slot(stamp, seed=0):
        _slot_csv(raw / f"{stamp}_test.csv", seed=seed)

    def cli(*argv):
        monkeypatch.setattr(sys, "argv",
                            ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()

    for i, stamp in enumerate(("20250101_0000", "20250101_0030",
                               "20250101_0100", "20250101_0130")):
        add_slot(stamp, seed=i + 1)

    return {"tmp": tmp_path, "raw": raw, "store": store_dir, "cli": cli,
            "add_slot": add_slot, "write_md": write_md}


def _summary(store_dir):
    return pd.read_parquet(Store(store_dir).reduction_dir_for(1800) / "summary.parquet")


def _log(caplog):
    return "\n".join(r.getMessage() for r in caplog.records)


def _onboard_and_reduce(site):
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")


# ---------------------------------------------------------------------------

def test_a_second_reduce_does_nothing(site, caplog):
    _onboard_and_reduce(site)
    caplog.clear()
    with caplog.at_level("INFO"):
        site["cli"]("reduce")
    assert "up to date" in _log(caplog), _log(caplog)


def test_a_second_reduce_leaves_the_products_untouched(site):
    _onboard_and_reduce(site)
    path = Store(site["store"]).reduction_dir_for(1800) / "summary.parquet"
    stamp = path.stat().st_mtime_ns
    site["cli"]("reduce")
    assert path.stat().st_mtime_ns == stamp


def test_only_a_changed_slot_is_reduced_again(site, caplog):
    _onboard_and_reduce(site)
    before = _summary(site["store"]).set_index("timestamp")

    site["add_slot"]("20250101_0100", seed=99)     # one slot's data changes
    site["cli"]("onboard", "ec")
    caplog.clear()
    with caplog.at_level("INFO"):
        site["cli"]("reduce")
    assert "Reducing 1 of 4" in _log(caplog), _log(caplog)

    after = _summary(site["store"]).set_index("timestamp")
    assert len(after) == 4, "the other three slots were dropped"
    changed = [ts for ts in after.index
               if not after.loc[ts].equals(before.loc[ts])]
    assert len(changed) == 1, changed


def test_a_new_slot_joins_without_disturbing_the_others(site):
    _onboard_and_reduce(site)
    before = _summary(site["store"]).set_index("timestamp")

    site["add_slot"]("20250101_0200", seed=42)
    _onboard_and_reduce(site)

    after = _summary(site["store"]).set_index("timestamp")
    assert len(after) == 5
    for ts in before.index:
        assert after.loc[ts].equals(before.loc[ts]), ts


def test_metadata_drift_reaches_the_reduction(site, caplog):
    """The store's data does not move, but its interpretation does.

    ``canopy_height`` sets the displacement height (d = 0.67 h_c), which the
    reduction folds into the stability parameter (z-d)/L. The stored parquet is
    byte-identical either way -- onboarding only formats -- so nothing but the
    metadata fingerprint can know the reduction has gone stale.
    """
    _onboard_and_reduce(site)
    before = _summary(site["store"]).set_index("timestamp")

    site["write_md"](canopy_height="3.0")
    caplog.clear()
    with caplog.at_level("INFO"):
        _onboard_and_reduce(site)
    assert "Reducing 4 slots" in _log(caplog), _log(caplog)

    after = _summary(site["store"]).set_index("timestamp")
    assert len(after) == 4
    assert not after["stability"].equals(before["stability"]), (
        "a displacement-height change left the stability parameter untouched")


def test_north_offset_reaches_the_reported_wind_direction(site, caplog):
    """A rotation-frame change must move the direction, and only the direction.

    This test used to assert the opposite -- that changing ``north_offset``
    left the reduction byte-identical. It did, because the summary derived
    wind direction from the *rotated* components, where it is 180 degrees by
    construction and the offset cannot reach it.
    """
    _onboard_and_reduce(site)
    before = _summary(site["store"]).set_index("timestamp")

    site["write_md"](north_offset="90")
    caplog.clear()
    with caplog.at_level("INFO"):
        _onboard_and_reduce(site)
    assert "Reducing 4 slots" in _log(caplog), _log(caplog)

    after = _summary(site["store"]).set_index("timestamp")
    shift = (after["wind_direction"] - before["wind_direction"]) % 360.0
    assert np.allclose(shift, 90.0, atol=1e-6), shift.tolist()

    # Everything else is invariant to the frame: the rotation removes it.
    for col in ("wind_speed", "friction_velocity", "stability"):
        assert np.allclose(after[col], before[col], rtol=1e-9, equal_nan=True), col


def test_a_recipe_change_invalidates_everything(site, caplog, monkeypatch):
    _onboard_and_reduce(site)

    import fluxit.reduce as reduce_mod
    monkeypatch.setattr(reduce_mod, "REDUCTION_RECIPE_VERSION",
                        reduce_mod.REDUCTION_RECIPE_VERSION + 1)
    caplog.clear()
    with caplog.at_level("INFO"):
        site["cli"]("reduce")
    msg = _log(caplog)
    assert "up to date" not in msg, msg
    assert len(_summary(site["store"])) == 4


def test_deleting_the_products_forces_a_full_rebuild(site):
    """The manifest must not claim a reduction the store no longer holds."""
    _onboard_and_reduce(site)
    (Store(site["store"]).reduction_dir_for(1800) / "summary.parquet").unlink()

    site["cli"]("reduce")
    assert len(_summary(site["store"])) == 4


def test_the_manifest_records_only_what_was_reduced(site):
    _onboard_and_reduce(site)
    store = Store.open(site["store"])
    reduced = store.manifest.reduction_for(1800).reduced
    assert len(reduced) == 4
    stamps = {str(s.timestamp) for s in store.manifest.file_index}
    assert set(reduced) == stamps


def test_month_partitioned_products_merge_too(site):
    """Spectra live one file per month; a partial reduce must not truncate one."""
    _onboard_and_reduce(site)
    spectra_dir = Store(site["store"]).reduction_dir_for(1800) / "spectra"
    before = sum(len(pd.read_parquet(f)) for f in spectra_dir.glob("*.parquet"))
    assert before == 4

    site["add_slot"]("20250101_0100", seed=99)
    _onboard_and_reduce(site)

    after = sum(len(pd.read_parquet(f)) for f in spectra_dir.glob("*.parquet"))
    assert after == 4, "the month file was rewritten from the changed slot alone"


def test_a_biomet_change_invalidates_the_reduction(site):
    """The summary carries biomet (bm_ echo, and rh under use_for_td.RH), so
    biomet onboarded or changed after a reduction must re-reduce."""
    import fluxit.reduce as reduce_mod
    _onboard_and_reduce(site)
    store = Store.open(site["store"])
    before = reduce_mod._slot_fingerprints(store)
    assert not reduce_mod._stale_slots(store, before, 1800)
    store.manifest.biomet_files = {"meteo_L2.csv": "abc123"}
    after = reduce_mod._slot_fingerprints(store)
    assert set(after) == set(before)
    assert all(after[t] != before[t] for t in before)
    assert reduce_mod._stale_slots(store, after, 1800) == set(before)


def test_the_runs_biomet_use_does_not_invalidate_the_reduction(site):
    """The reduction takes the store's biomet by the recipe's fixed rule
    (fluxit-120): no project setting of biomet use reaches it, so none
    changes a fingerprint -- before, use_for_td.RH = false or enabled =
    false re-reduced the store. The biomet sources still do
    (test_a_biomet_change_invalidates_the_reduction)."""
    import fluxit.reduce as reduce_mod
    _onboard_and_reduce(site)
    store = Store.open(site["store"])
    store.manifest.biomet_files = {"meteo_L2.csv": "abc123"}
    default = reduce_mod._slot_fingerprints(store)
    assert reduce_mod._slot_fingerprints(store, {}) == default
    for keys in ({"biomet.use_for_td.RH": "true", "biomet.enabled": "true"},
                 {"biomet.use_for_td.RH": "false"}, {"biomet.use_for_td": "false"},
                 {"biomet.enabled": "false"}, {"biomet.thermodynamics.RH": "RH_2"},
                 {"biomet.rh_day_check": "false", "biomet.rh_day_flat_range": "5"}):
        assert reduce_mod._slot_fingerprints(store, keys) == default, keys


# ---------------------------------------------------------------------------
# The spectral settings (DESIGN.md, D1 and D2)
# ---------------------------------------------------------------------------

_SPECTRAL_KEYS = ("n_bins", "nperseg_mode", "window", "power_of_two")


def _n_bins_on_disk(store_dir) -> set[int]:
    spectra_dir = Store(store_dir).reduction_dir_for(1800) / "spectra"
    out: set[int] = set()
    for f in sorted(spectra_dir.glob("*.parquet")):
        out |= {len(v) for v in pd.read_parquet(f)["freq_bins"]}
    return out


def _set_spectral(site, **values):
    """Write the four retired [onboarding] spectral keys into the project."""
    ini = site["tmp"] / "project.ini"
    text = ini.read_text(encoding="utf-8") + "\n[onboarding]\n" + "".join(
        f"spectral.{k} = {v}\n" for k, v in values.items())
    ini.write_text(text, encoding="utf-8")


def _new_recipe(monkeypatch, n_bins: int):
    """Another recipe, as a version bump with another bin count makes it."""
    import fluxit.reduce as reduce_mod
    monkeypatch.setattr(reduce_mod, "REDUCTION_RECIPE_VERSION",
                        reduce_mod.REDUCTION_RECIPE_VERSION + 1000)
    monkeypatch.setitem(reduce_mod.SPECTRAL_REPRESENTATION, "n_bins", n_bins)


def test_the_spectral_representation_is_the_recipes_not_the_projects(site):
    """fluxit-111: the four spectral settings are no project keys. A project
    that still sets them changes no fingerprint, no stored spectrum and no
    signature: the reduction does not let them cross."""
    import fluxit.reduce as reduce_mod
    from fluxit.recipe import allowed_from_project
    _onboard_and_reduce(site)
    store = Store.open(site["store"])
    default = reduce_mod._slot_fingerprints(store)
    off = {"onboarding.spectral.n_bins": "50",
           "onboarding.spectral.nperseg_mode": "full",
           "onboarding.spectral.window": "hamming",
           "onboarding.spectral.power_of_two": "true"}
    assert reduce_mod._slot_fingerprints(store, off) == default
    assert not any(allowed_from_project(k) for k in off)
    ss = reduce_mod._build_spectral_settings(off)
    assert {k: getattr(ss, k) for k in _SPECTRAL_KEYS} == reduce_mod.SPECTRAL_REPRESENTATION
    assert reduce_mod.SPECTRAL_REPRESENTATION == {
        "n_bins": 100, "nperseg_mode": "welch", "window": "hann",
        "power_of_two": False}
    # The completed reduction recorded what its products are the output of:
    # the recipe and the slot length, nothing of the project's beyond it.
    signature = store.manifest.reduction_for(1800).signature
    assert signature == reduce_mod.reduction_signature(off)
    assert set(signature) == {"recipe", "recipe_hash", "slot_seconds"}


def test_a_project_that_sets_n_bins_reduces_as_any_other(site, caplog):
    _onboard_and_reduce(site)
    assert _n_bins_on_disk(site["store"]) == {100}
    _set_spectral(site, n_bins=50, window="hamming")
    caplog.clear()
    with caplog.at_level("INFO"):
        site["cli"]("reduce")
    assert "up to date" in _log(caplog), _log(caplog)
    assert _n_bins_on_disk(site["store"]) == {100}


def test_an_interrupted_re_reduction_is_healed_by_the_next_pass(site, monkeypatch):
    """Spectra are flushed month by month. A crash after January was flushed
    under 50 bins leaves February at 100, the summary unwritten and no stale
    slot recorded as reduced; the assessment reader refuses the mixed table,
    and the next reduce redoes every slot."""
    import fluxit.reduce as reduce_mod
    from fluxit.steps.flux.spectral_assessment_io import read_diagnostics

    site["add_slot"]("20250201_0000", seed=7)      # a second month
    _onboard_and_reduce(site)
    assert _n_bins_on_disk(site["store"]) == {100}
    assert len(Store.open(site["store"]).manifest.reduction_for(1800).reduced) == 5

    _new_recipe(monkeypatch, n_bins=50)
    real = reduce_mod.write_diagnostics
    flushes: list[int] = []
    crash = [True]

    def crash_on_the_second_flush(*args, **kwargs):
        flushes.append(1)
        if crash[0] and len(flushes) == 2:
            raise RuntimeError("simulated crash between month flushes")
        return real(*args, **kwargs)

    monkeypatch.setattr(reduce_mod, "write_diagnostics", crash_on_the_second_flush)
    with pytest.raises(RuntimeError, match="simulated crash"):
        site["cli"]("reduce")

    assert _n_bins_on_disk(site["store"]) == {50, 100}, "January at 50, February still at 100"
    store = Store.open(site["store"])
    record = store.manifest.reduction_for(1800)
    assert record.reduced == {}, "a crash must leave no stale slot recorded as reduced"
    assert record.signature["recipe"] == reduce_mod.REDUCTION_RECIPE_VERSION - 1000, \
        "the signature is written on completion only"
    with pytest.raises(ValueError, match="did not complete"):
        read_diagnostics(store.reduction_dir_for(1800))

    crash[0] = False
    site["cli"]("reduce")
    assert _n_bins_on_disk(site["store"]) == {50}
    store = Store.open(site["store"])
    record = store.manifest.reduction_for(1800)
    assert len(record.reduced) == 5
    assert record.signature["recipe"] == reduce_mod.REDUCTION_RECIPE_VERSION
    summary_df, spectra_df = read_diagnostics(store.reduction_dir_for(1800))
    assert len(summary_df) == 5 and len(spectra_df) == 5


# ---------------------------------------------------------------------------
# Progress (task 127)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("workers", [1, 2])
def test_reduce_counts_every_slot_as_it_finishes(site, caplog, workers):
    """Grey, 14 Nov 16:46: reduction showed a moving bar, not a count, for most
    of its run. One "Progress: reduced K / N slots" per finished slot, from the
    first, counted from the workers (in parallel, through a manager queue), the
    last before the reduction says what it wrote."""
    ini = site["tmp"] / "project.ini"
    ini.write_text(ini.read_text(encoding="utf-8").replace(
        "num_workers = 1", f"num_workers = {workers}"), encoding="utf-8")
    site["cli"]("onboard", "ec")
    caplog.clear()
    with caplog.at_level("INFO"):
        site["cli"]("reduce")
    msgs = [r.getMessage() for r in caplog.records]
    assert f"({workers} workers)" in next(m for m in msgs if m.startswith("Reducing"))
    at = [i for i, m in enumerate(msgs) if m.startswith("Progress: reduced")]
    assert [msgs[i] for i in at] == [f"Progress: reduced {k} / 4 slots" for k in range(1, 5)]
    assert at[-1] < next(i for i, m in enumerate(msgs) if m.startswith("Wrote reduction"))


def test_a_slot_that_fails_is_still_counted(monkeypatch):
    """The count is of slots done, failed or not: the worker puts the slot on
    the progress queue whatever its reduction returns or raises."""
    import queue
    from types import SimpleNamespace

    import fluxit.reduce as reduce_mod

    def boom(args):
        raise RuntimeError("no")

    q = queue.Queue()
    monkeypatch.setattr(reduce_mod, "_reduce_slot_result", boom)
    monkeypatch.setitem(reduce_mod._REDUCE_STATE, "progress", q)
    with pytest.raises(RuntimeError):
        reduce_mod._reduce_one_slot((None, SimpleNamespace(timestamp=1800), None, None))
    assert q.get_nowait() == 1800
