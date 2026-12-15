"""A cached statistic is reused only for the data it was computed from.

``reuse.prior_results_folder`` compared settings and nothing else: six
configuration groups, the metadata file and the file-name template. The data
behind the statistics was never compared, so a store re-onboarded with one
raw file changed, or a metadata change dated mid-record, left the prior run's
statistics in use for slots whose measurements no longer existed -- and the
output said ``reused`` with nothing to say reused from what.

Each cache entry now records what its slot's data was: the reduction
fingerprint of a store slot (``reduce._slot_fingerprints``: the source file's
hash, the resolved metadata, the recipe, the biomet sources, the species
registry, the slot length), the file's hash of a raw-file slot. An entry is
reused only while that still equals the slot's current identity. These tests
run the engine end to end on a four-slot site, change one thing between two
runs with identical settings, and read the ``reason`` column: the slots whose
data moved are ``processed``, the others ``reused`` with the same values.

Evidence: docs/evidence/2026-10-07-reuse-cache-fingerprint.md.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest

from fluxit import run as fluxit_run

_MD = """[Site]
latitude = 55.486
longitude = 11.646
elevation = 40
measurement_height = 3.5
canopy_height = 1.0
sampling_frequency = 10
utc_offset = +00:00
input_timestamp = utc
input_timestamp_reference = start

[instrument.A]
id = sonic
type = anemometer
model = csat3
height = 3.5
north_offset = 0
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

# The four slots, as UTC epoch seconds of their start (the ``timestamp``
# column): 2025-01-01 00:00, 00:30, 01:00, 01:30.
T0, T1, T2, T3 = 1735689600, 1735691400, 1735693200, 1735695000
STAMPS = {T0: "20250101_0000", T1: "20250101_0030",
          T2: "20250101_0100", T3: "20250101_0130"}

# Not compared: provenance, and the one column these tests are about.
PROVENANCE = ("project_id", "ts_label", "status", "reason", "file_path", "file_hash")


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


class _InlineFuture:
    def __init__(self, fn, *args, **kwargs):
        try:
            self._result, self._exc = fn(*args, **kwargs), None
        except Exception as e:  # noqa: BLE001 -- the executor's contract
            self._result, self._exc = None, e

    def result(self):
        if self._exc:
            raise self._exc
        return self._result


class _InlineExecutor:
    """The process phase in this process, so its log lines reach caplog and
    the worker initializer still runs once with its initargs."""

    def __init__(self, *args, **kwargs):
        init = kwargs.get("initializer")
        if init is not None:
            init(*kwargs.get("initargs", ()))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def submit(self, fn, *args, **kwargs):
        return _InlineFuture(fn, *args, **kwargs)


@pytest.fixture
def site(tmp_path, monkeypatch):
    """Four slots on 2025-01-01 and the machinery to run the engine on them
    with a store or straight from the files, into a fresh output folder per
    run, reusing an earlier run's folder when asked."""
    raw = tmp_path / "raw"
    raw.mkdir()
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    changes = tmp_path / "changes.csv"
    ini = tmp_path / "project.ini"
    store_dir = tmp_path / "store"

    monkeypatch.setattr(fluxit_run, "ProcessPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(fluxit_run, "as_completed", lambda f: f)

    def write_changes(*rows):
        changes.write_text("timestamp_utc,key,value\n"
                           + "".join(r + "\n" for r in rows), encoding="utf-8")

    def write_project(out: str, store: bool = True, reuse_from=None,
                      with_changes: bool = False, raw_lines: str = ""):
        out_dir = tmp_path / out
        out_dir.mkdir(exist_ok=True)
        store_line = f"store_dir = {store_dir}\n" if store else ""
        raw_section = f"[raw]\n{raw_lines}\n" if raw_lines else ""
        changes_lines = (f"changes.path = {changes}\nchanges.format = long\n"
                         if with_changes else "")
        # A store run's cache lives in the store (<store>/ec/cache/<identity>)
        # and is read under ``enabled``; a raw-file run's lives beside its
        # output and a later run names that folder.
        reuse_section = ("" if reuse_from is None else
                         "[reuse]\nenabled = true\n\n" if store else
                         f"[reuse]\nprior_results_folder = {reuse_from}\n\n")
        ini.write_text(
            "[project]\nid = IDN\nversion = 0.0.1\n"
            "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
            f"[metadata]\nbase_file = {md}\n{changes_lines}\n"
            f"[io]\nraw_data_dir = {raw}\noutput_dir = {out_dir}\n{store_line}\n"
            "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
            "[runtime]\nnum_workers = 1\nretries = 1\n\n"
            "[units]\nenabled = true\n\n"
            f"{reuse_section}{raw_section}"
            "[output]\ndynamic_filename_pattern = fluxit__${id}__${now}__output.csv\n",
            encoding="utf-8")
        return out_dir

    def add_slot(ts: int, seed: int):
        _slot_csv(raw / f"{STAMPS[ts]}_test.csv", seed=seed)

    def cli(*argv):
        monkeypatch.setattr(sys, "argv",
                            ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()

    for i, ts in enumerate((T0, T1, T2, T3)):
        add_slot(ts, seed=i + 1)

    return {"tmp": tmp_path, "cli": cli, "add_slot": add_slot,
            "write_project": write_project, "write_changes": write_changes}


def _rows(out_dir) -> pd.DataFrame:
    csvs = list(out_dir.glob("fluxit__*__output.csv"))
    assert len(csvs) == 1, csvs
    df = pd.read_csv(csvs[0]).set_index("timestamp")
    assert (df["status"] == "ok").all(), df[["ts_label", "status", "reason"]]
    return df


def _log(caplog) -> str:
    return "\n".join(r.getMessage() for r in caplog.records)


def _differing_columns(first: pd.DataFrame, second: pd.DataFrame, ts: int) -> list[str]:
    out = []
    for c in first.columns:
        if c in PROVENANCE or c not in second.columns:
            continue
        a, b = first.loc[ts, c], second.loc[ts, c]
        if pd.isna(a) and pd.isna(b):
            continue
        if pd.api.types.is_numeric_dtype(first[c]) and pd.api.types.is_numeric_dtype(second[c]):
            if not np.isclose(float(a), float(b), rtol=1e-9, atol=0.0):
                out.append(c)
        elif a != b:
            out.append(c)
    return out


def _assert_same_values(first: pd.DataFrame, second: pd.DataFrame, ts: int,
                        after_a_changed_slot: bool = False) -> None:
    """A reused slot carries the first run's values: the point of the cache.

    The one cross-slot quantity is the single-point storage term (``*_SINGLE``:
    the change of the slot mean from the previous slot) and the storage term
    filled from it (``SC``, ``SH`` ...), so the slot right after a changed one
    may differ there and nowhere else.
    """
    from fluxit.storage import storage_keys
    assert len(first.columns) > 20, list(first.columns)
    differ = _differing_columns(first, second, ts)
    if after_a_changed_slot:
        differ = [c for c in differ if c not in storage_keys()]
    assert not differ, (ts, differ)


# ---------------------------------------------------------------------------
# From a store: the identity is the reduction fingerprint

def test_store_an_unchanged_store_is_reused_whole(site):
    out1 = site["write_project"]("out1")
    site["cli"]("run")
    first = _rows(out1)
    assert (first["reason"] == "processed").all()

    out2 = site["write_project"]("out2", reuse_from=out1)
    site["cli"]("run")
    second = _rows(out2)
    assert (second["reason"] == "reused").all(), second["reason"]
    for ts in (T0, T1, T2, T3):
        _assert_same_values(first, second, ts)


def test_store_a_project_that_says_nothing_reads_the_cache(site):
    """The cache is on by default (fluxit-216): a second run of a project
    with no ``[reuse]`` section reuses every slot and writes the first run's
    values; ``reuse.enabled = false`` recomputes them, to the same values."""
    out1 = site["write_project"]("out1")
    site["cli"]("run")
    first = _rows(out1)
    assert (first["reason"] == "processed").all()

    out2 = site["write_project"]("out2")
    site["cli"]("run")
    second = _rows(out2)
    assert (second["reason"] == "reused").all(), second["reason"]

    out3 = site["write_project"]("out3", raw_lines="[reuse]\nenabled = false")
    site["cli"]("run")
    third = _rows(out3)
    assert (third["reason"] == "processed").all(), third["reason"]
    for ts in (T0, T1, T2, T3):
        _assert_same_values(first, second, ts)
        _assert_same_values(first, third, ts)
    # Cell for cell, the file path and every column the frame's units leave
    # out included: a reused row is written with the fresh row's units and
    # file (on csi-week the <GAS>_MEAS_* columns came out 10^6 larger).
    for other in (second, third):
        pd.testing.assert_frame_equal(first.drop(columns="reason"),
                                      other.drop(columns="reason"), check_exact=True)


def test_store_a_changed_raw_setting_recomputes_every_slot(site):
    """A raw-phase setting the project changes is another cache identity:
    no slot is reused, and the values are the new setting's. Back at the
    first setting, the first run's entries are reused again."""
    out1 = site["write_project"]("out1", raw_lines=_COVMAX)
    site["cli"]("run")
    first = _rows(out1)

    out2 = site["write_project"]("out2", raw_lines=_COVMAX + "despike_raw_data = none\n")
    site["cli"]("run")
    second = _rows(out2)
    assert (second["reason"] == "processed").all(), second["reason"]

    out3 = site["write_project"]("out3", raw_lines=_COVMAX)
    site["cli"]("run")
    third = _rows(out3)
    assert (third["reason"] == "reused").all(), third["reason"]
    for ts in (T0, T1, T2, T3):
        _assert_same_values(first, third, ts)


def test_store_turning_the_random_uncertainty_on_recomputes_and_fills_it(site):
    """The random uncertainty is a raw step, so its method is in the cache
    identity: a run that turns it on after a run without it recomputes every
    slot and fills every ``*_RANDUNC_HF``. It was not, and every slot was
    reused with -9999 there and no warning (fluxit-258)."""
    out1 = site["write_project"]("out1")
    site["cli"]("run")
    first = _rows(out1)
    assert (first["reason"] == "processed").all()
    assert not [c for c in first.columns if c.endswith("_RANDUNC_HF")], "the step is off by default"

    on = "[flux_computation]\nrandom_uncertainty = finkelstein_sims_01\n"
    out2 = site["write_project"]("out2", reuse_from=out1, raw_lines=on)
    site["cli"]("run")
    second = _rows(out2)
    assert (second["reason"] == "processed").all(), second["reason"]
    randunc = [c for c in second.columns if c.endswith("_RANDUNC_HF")]
    assert {"TAU_RANDUNC_HF", "H_RANDUNC_HF", "FC_RANDUNC_HF"} <= set(randunc), randunc
    for c in randunc:
        values = pd.to_numeric(second[c], errors="coerce")
        assert (values.notna() & (values != -9999)).all(), (c, second[c].tolist())

    # A sub-key is in the identity too, and the same settings again reuse.
    out3 = site["write_project"]("out3", reuse_from=out2,
                                 raw_lines=on + "random_uncertainty.its_method = cross_0\n")
    site["cli"]("run")
    assert (_rows(out3)["reason"] == "processed").all()
    out4 = site["write_project"]("out4", reuse_from=out2, raw_lines=on)
    site["cli"]("run")
    fourth = _rows(out4)
    assert (fourth["reason"] == "reused").all(), fourth["reason"]
    for ts in (T0, T1, T2, T3):
        _assert_same_values(second, fourth, ts)


def _slot_lines(caplog) -> list[str]:
    """The run's closing count of slots: computed, skipped by reason, failed."""
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("Slots: ")]


def test_store_a_reused_slot_keeps_the_reason_its_gate_gave(site, caplog):
    """A slot a raw-phase gate ended says why in ``NO_FLUX_REASON`` and is
    counted as skipped under that reason. Its cache entry records the reason,
    and a run that reuses the entry says and counts what the fresh run did.
    The reuse path read it off the wrapper ``_match_reuse_entries`` puts round
    the entry, so a reused slot lost the gate's words (fluxit-200)."""
    from fluxit.writer import NO_FLUX_REASON_COLUMN

    # T1's vertical wind is missing on two thirds of its samples: more than
    # raw.max_missing_percent (30) lets through.
    path = site["tmp"] / "raw" / f"{STAMPS[T1]}_test.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    for i in range(400):
        cells = lines[i].split(",")
        cells[2] = "nan"
        lines[i] = ",".join(cells)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    caplog.set_level("INFO", logger="fluxit")
    out1 = site["write_project"]("out1")
    site["cli"]("run")
    first = _rows(out1)
    fresh_counts = _slot_lines(caplog)
    assert (first["reason"] == "processed").all(), first["reason"]
    gated = first.loc[T1, NO_FLUX_REASON_COLUMN]
    assert "max_missing_percent" in str(gated), first[NO_FLUX_REASON_COLUMN]
    assert first[NO_FLUX_REASON_COLUMN].drop(T1).isna().all(), first[NO_FLUX_REASON_COLUMN]
    assert len(fresh_counts) == 1 and "1 skipped" in fresh_counts[0], fresh_counts

    caplog.clear()
    out2 = site["write_project"]("out2", reuse_from=out1)
    site["cli"]("run")
    second = _rows(out2)
    assert (second["reason"] == "reused").all(), second["reason"]
    assert second.loc[T1, NO_FLUX_REASON_COLUMN] == gated
    assert second[NO_FLUX_REASON_COLUMN].drop(T1).isna().all(), second[NO_FLUX_REASON_COLUMN]
    assert _slot_lines(caplog) == fresh_counts
    for ts in (T0, T1, T2, T3):
        _assert_same_values(first, second, ts)


#: A time lag and a tilt that read no assessment, for the tests of one slot's
#: data: under the optimized default a re-reduction refits the station's
#: default time-lag assessment, which every slot applies (fluxit-181), and
#: under the planar-fit default (fluxit-209) the station's default planes.
_COVMAX = "compensate_timelag = covmax\ncorrect_anemometer_tilt = double\n"


def test_store_a_re_onboarded_file_is_not_reused(site, caplog):
    """One raw file changes; ``run`` re-onboards and re-reduces that slot.
    Its cached statistics are for measurements the store no longer holds."""
    out1 = site["write_project"]("out1", raw_lines=_COVMAX)
    site["cli"]("run")
    first = _rows(out1)

    site["add_slot"](T2, seed=99)
    out2 = site["write_project"]("out2", reuse_from=out1, raw_lines=_COVMAX)
    with caplog.at_level("INFO"):
        site["cli"]("run")
    second = _rows(out2)

    assert second.loc[T2, "reason"] == "processed"
    for ts in (T0, T1, T3):
        assert second.loc[ts, "reason"] == "reused", (ts, second["reason"])
        _assert_same_values(first, second, ts, after_a_changed_slot=(ts == T3))
    # The slot after the changed one is rightly reused -- its own samples did
    # not move -- and its storage term still follows the new neighbour,
    # because that term is computed downstream from the two slots' means.
    assert any(c.endswith("_SINGLE") for c in _differing_columns(first, second, T3))
    assert "1 cached slot(s)" in _log(caplog) and "other data" in _log(caplog), _log(caplog)


def test_store_a_re_onboarded_file_refits_the_default_time_lag_for_every_slot(site):
    """The same change under the optimized default: re-reducing the changed
    slot refits the station's default time-lag assessment, whose windows
    every slot's lag was sought in, so no slot's entry is the statistic
    this run computes (fluxit-181). Until then the other three were reused
    with the old windows."""
    from fluxit.store import DEFAULT_ASSESSMENT_NAME, Store
    site["write_project"]("out1")
    site["cli"]("run")
    store = Store.open(site["tmp"] / "store")
    default = store.assessment_file(1800, DEFAULT_ASSESSMENT_NAME, "timelag")
    before = default.read_bytes()

    site["add_slot"](T2, seed=99)
    out2 = site["write_project"]("out2", reuse_from="store")
    site["cli"]("run")
    assert default.read_bytes() != before
    assert (_rows(out2)["reason"] == "processed").all(), _rows(out2)["reason"]


def test_store_a_mid_record_metadata_change_is_not_reused_after_it(site):
    """The data does not move; its interpretation does, from 01:00 on. The
    settings are identical between the runs -- the changes file is the same
    path with other content -- so only the fingerprint can know."""
    site["write_changes"]()
    out1 = site["write_project"]("out1", with_changes=True, raw_lines=_COVMAX)
    site["cli"]("run")
    first = _rows(out1)

    site["write_changes"]("2025-01-01T01:00:00Z,instrument.A.north_offset,90")
    out2 = site["write_project"]("out2", reuse_from=out1, with_changes=True, raw_lines=_COVMAX)
    site["cli"]("run")
    second = _rows(out2)

    for ts in (T0, T1):
        assert second.loc[ts, "reason"] == "reused", (ts, second["reason"])
        _assert_same_values(first, second, ts)
    for ts in (T2, T3):
        assert second.loc[ts, "reason"] == "processed", (ts, second["reason"])
    # And the reprocessing was not for nothing: the frame moved by 90 degrees.
    shift = (second.loc[[T2, T3], "WD"] - first.loc[[T2, T3], "WD"]) % 360.0
    assert np.allclose(shift, 90.0, atol=1e-6), shift.tolist()


def test_store_the_cache_records_the_fingerprint(site):
    """The cache lives in the store, one folder per cache identity with the
    identity's parts in the clear, and each entry carries the slot's
    fingerprint and what it was computed from."""
    from fluxit import reuse
    site["write_project"]("out1")
    site["cli"]("run")
    (folder,) = [p for p in (site["tmp"] / "store" / "ec" / "cache").iterdir() if p.is_dir()]
    identity = reuse.read_identity_file(folder)
    assert identity["identity"] == folder.name and len(folder.name) == 16
    # the settings as the project resolves them (a bool normalises to "True");
    # the run names the tilt it resolved, planar fit on a reduced store
    # (fluxit-209)
    assert set(identity["settings"]) == {"time.slot_minutes", "units.enabled",
                                         "raw.correct_anemometer_tilt"}
    assert identity["settings"]["raw.correct_anemometer_tilt"] == "planar_fit"
    assert identity["settings"]["time.slot_minutes"] == "30"
    assert identity["settings"]["units.enabled"].lower() == "true"
    assert identity["raw_pipeline_version"] >= 1
    assert len(identity["species_registry"]) == 16 and len(identity["instrument_registry"]) == 16
    entries = sorted(p for p in folder.glob("*.json") if p.stem.isdigit())
    assert len(entries) == 4
    for path in entries:
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["version"] == 6
        assert payload["identity"] == folder.name
        assert payload["source_kind"] == "fingerprint"
        assert len(payload["source_identity"]) == 40     # the reduction fingerprint
        assert len(payload["fingerprint"]) == 40


# ---------------------------------------------------------------------------
# What the store's cache holds for a project, asked before a run (fluxit-122)

def test_reuse_status_counts_the_slots_a_run_reuses(site, caplog):
    from fluxit.assess_api import reuse_status
    store, ini = site["tmp"] / "store", site["tmp"] / "project.ini"
    out1 = site["write_project"]("out1", raw_lines=_COVMAX)
    site["cli"]("run")
    got = reuse_status(store, ini)
    assert (got.reusable, got.total, got.reason) == (4, 4, "")
    assert got.enabled, "a project that says nothing reads the cache (fluxit-216)"
    assert got.cache_dir == str(store / "ec" / "cache" / got.identity)
    site["write_project"]("out1", raw_lines=_COVMAX + "\n[reuse]\nenabled = false")
    assert not reuse_status(store, ini).enabled, "the project turned it off"

    # Under covmax: the run's reduce refits no assessment the slots read.
    site["write_project"]("out2", reuse_from=out1, raw_lines=_COVMAX)
    assert reuse_status(store, ini).enabled
    # A changed file counts once the store holds it, as the run sees it.
    site["add_slot"](T2, seed=99)
    assert reuse_status(store, ini).reusable == 4
    site["cli"]("onboard")
    got = reuse_status(store, ini)
    assert (got.reusable, got.total) == (3, 4)
    site["cli"]("run")
    second = _rows(site["tmp"] / "out2")
    assert int((second["reason"] == "reused").sum()) == got.reusable

    # A project that names a folder: a store run reads the store's cache.
    out3 = site["tmp"] / "out3"
    site["write_project"]("out3", store=True, raw_lines=_COVMAX)
    text = (site["tmp"] / "project.ini").read_text(encoding="utf-8")
    (site["tmp"] / "project.ini").write_text(
        text + f"\n[reuse]\nprior_results_folder = {site['tmp'] / 'nowhere'}\n",
        encoding="utf-8")
    assert reuse_status(store, ini).enabled
    with caplog.at_level("WARNING"):
        site["cli"]("process")
    assert (_rows(out3)["reason"] == "reused").all()
    assert "prior_results_folder" in _log(caplog) and "is ignored" in _log(caplog)


def test_reuse_status_says_why_none(site):
    from fluxit.assess_api import project_cfg, reuse_status
    from fluxit.run import reuse_status as run_reuse_status
    store, ini = site["tmp"] / "store", site["tmp"] / "project.ini"
    site["write_project"]("out1")
    site["cli"]("onboard")
    site["cli"]("reduce")
    got = reuse_status(store, ini)
    assert (got.reusable, got.total) == (0, 4)
    assert got.reason == "No run has left results in the store's cache yet."

    site["cli"]("process")
    cfg = project_cfg(ini)
    other = run_reuse_status(cfg.copy_with(**{"raw.despike_raw_data": "mauder13"}), store)
    assert other.reusable == 0 and other.identity != got.identity
    assert "1 other configuration(s)" in other.reason
    assert "raw.despike_raw_data None vs 'mauder13'" in other.reason, other.reason

    pinned = run_reuse_status(cfg.copy_with(**{"reuse.identity": "0123456789abcdef"}), store)
    assert pinned.reusable == 0 and "pins reuse.identity 0123456789abcdef" in pinned.reason

    # Every entry made from other data: the reduction moved under them. Under
    # covmax no assessment is refitted, so the store's cache can be counted.
    # A folder of its own: in out1, a run in the same second as the process
    # above writes the same ``${now}`` name, resumes that run's checkpoint
    # (``<output>.ckpt.json``), processes no slot and caches none.
    site["write_project"]("out2", raw_lines=_COVMAX)
    site["cli"]("run")
    site["add_slot"](T0, seed=91)
    site["add_slot"](T1, seed=92)
    site["add_slot"](T2, seed=93)
    site["add_slot"](T3, seed=94)
    site["cli"]("onboard")
    moved = reuse_status(store, ini)
    assert (moved.reusable, moved.total) == (0, 4)
    assert moved.reason.startswith("The store's cache holds 4 slot(s) of this project's"), \
        moved.reason


def test_reuse_status_waits_for_a_reduction_that_refits_the_default(site):
    """After an onboard and before the reduce, the station's default
    time-lag assessment is the one ``run``'s reduce replaces: counted
    against it, the status promised slots the run then recomputed
    (fluxit-184). It counts none and says the reduction comes first; once
    the reduction is made it counts again, and the run keeps the count."""
    from fluxit.assess_api import reuse_status
    store, ini = site["tmp"] / "store", site["tmp"] / "project.ini"
    site["write_project"]("out1")
    site["cli"]("run")
    assert reuse_status(store, ini).reusable == 4

    # One file changes and is onboarded: one slot of the reduction is stale.
    site["add_slot"](T2, seed=99)
    site["cli"]("onboard")
    got = reuse_status(store, ini)
    assert (got.reusable, got.total) == (0, 4)
    assert got.reason == (
        "The store's reduction comes first (1 of 4 slots out of date for 30 min): a run "
        "makes it and fits the station's default time-lag and planar-fit assessment again "
        "from it, so "
        "which of the cached slots it reuses is known only after the reduction."), got.reason
    out2 = site["write_project"]("out2", reuse_from="store")
    site["cli"]("run")
    assert (_rows(out2)["reason"] == "processed").all(), _rows(out2)["reason"]

    # Reduced and current: the count is a promise again.
    assert reuse_status(store, ini).reusable == 4
    out3 = site["write_project"]("out3", reuse_from="store")
    site["cli"]("run")
    assert (_rows(out3)["reason"] == "reused").all(), _rows(out3)["reason"]


def test_reuse_status_names_both_defaults_a_reduction_refits(site):
    """Under a planar fit as well, both of the station's defaults the raw
    phase reads are named; a project that names its own time-lag
    assessment keeps it through a reduction, so only the planar fit is."""
    from fluxit.assess_api import project_cfg, reuse_status
    from fluxit.run import _store_chosen_raw_phase_kinds
    store, ini = site["tmp"] / "store", site["tmp"] / "project.ini"
    site["write_project"]("out1", raw_lines="correct_anemometer_tilt = planar_fit\n")
    site["cli"]("run")
    assert reuse_status(store, ini).reusable == 4
    site["add_slot"](T0, seed=98)
    site["cli"]("onboard")
    got = reuse_status(store, ini)
    assert got.reusable == 0
    assert got.reason.startswith(
        "The store's reduction comes first (1 of 4 slots out of date for 30 min): a run "
        "makes it and fits the station's default time-lag and planar-fit assessment "
        "again"), got.reason

    # Named by the project, or a file of its own: a reduction leaves it be.
    cfg = project_cfg(ini)
    assert _store_chosen_raw_phase_kinds(cfg) == ["time-lag", "planar-fit"]
    assert _store_chosen_raw_phase_kinds(cfg.copy_with(**{
        "raw.compensate_timelag.optimized.assessment": "mine"})) == ["planar-fit"]
    assert _store_chosen_raw_phase_kinds(cfg.copy_with(**{
        "raw.correct_anemometer_tilt.planar_fit.assessment_path": "planes.json"})) == ["time-lag"]
    assert _store_chosen_raw_phase_kinds(cfg.copy_with(**{
        "raw.compensate_timelag": "covmax",
        "raw.correct_anemometer_tilt": "double"})) == []


# ---------------------------------------------------------------------------
# From a store: the assessments the raw phase applies (fluxit-181)

#: Per kind: the ``assess`` command's word, the [raw] lines that make the
#: pipeline read an assessment named "mine", and a setting of the fit that
#: makes a refit another assessment.
_ASSESSED = {
    "timelag": ("timelag", "compensate_timelag.optimized.assessment = mine\n",
                ("compensate_timelag.optimized.low_pct = 7\n"
                 "compensate_timelag.optimized.high_pct = 93\n")),
    "planar_fit": ("planar-fit", ("correct_anemometer_tilt = planar_fit\n"
                                  "correct_anemometer_tilt.planar_fit.assessment = mine\n"),
                   "correct_anemometer_tilt.planar_fit.outlier_sigma = 9\n"),
}


def _with_raw(site, out, raw_lines, reuse_from=None):
    """The site's project for ``out`` with a ``[raw]`` section."""
    return site["write_project"](out, reuse_from=reuse_from, raw_lines=raw_lines)


@pytest.mark.parametrize("kind", sorted(_ASSESSED))
def test_store_a_refitted_assessment_recomputes_the_slots(site, kind):
    """The settings in the cache identity name the assessment the raw phase
    reads, never its content: an assessment deleted and fitted again under
    the same name, the project unchanged, left every entry reusable, and a
    run applied the old windows or rotation to the new run's slots. The
    slot fingerprint carries the content: an unchanged assessment is
    reused, a refitted one recomputes every slot, and the run after that
    reuses again."""
    from fluxit.assess_api import delete, reuse_status
    word, pipeline, refit = _ASSESSED[kind]
    store, ini = site["tmp"] / "store", site["tmp"] / "project.ini"
    _with_raw(site, "out1", pipeline)
    site["cli"]("onboard")
    site["cli"]("reduce")
    site["cli"]("assess", word, "--name", "mine")
    site["cli"]("process")
    assert (_rows(site["tmp"] / "out1")["reason"] == "processed").all()

    out2 = _with_raw(site, "out2", pipeline, reuse_from="store")
    assert reuse_status(store, ini).reusable == 4
    site["cli"]("process")
    assert (_rows(out2)["reason"] == "reused").all()

    # Fitted again under the same name, with another setting of the fit
    # given to the `assess` command only: the project the runs read is as it was.
    delete(store, 1800, "mine", kind)
    _with_raw(site, "refit", pipeline + refit)
    site["cli"]("assess", word, "--name", "mine")
    out3 = _with_raw(site, "out3", pipeline, reuse_from="store")
    got = reuse_status(store, ini)
    assert (got.reusable, got.total) == (0, 4)
    assert "planar-fit assessment the raw phase reads" in got.reason, got.reason
    site["cli"]("process")
    assert (_rows(out3)["reason"] == "processed").all(), _rows(out3)["reason"]

    out4 = _with_raw(site, "out4", pipeline, reuse_from="store")
    assert reuse_status(store, ini).reusable == 4
    site["cli"]("process")
    assert (_rows(out4)["reason"] == "reused").all()


def test_store_reuse_status_chooses_the_time_lag_assessment_as_a_run_does(site):
    """``reuse_status`` chooses the assessments as a run would and fits
    none. A project whose settings the station's default does not serve
    uses the object an earlier run fitted (fluxit-178), so its slots count;
    once that object is deleted, the run fits its own again before its
    slots, and which entries serve is known only then. Here the refit is
    the deleted object's content to the byte (the same settings on the
    same reduction), so the run reuses every slot: the fingerprint carries
    the content, not the name."""
    from fluxit.assess_api import delete, reuse_status
    from fluxit.store import Store, saved_assessments
    store, ini = site["tmp"] / "store", site["tmp"] / "project.ini"
    _with_raw(site, "out1", _ASSESSED["timelag"][2], reuse_from="store")
    site["cli"]("run")
    (fitted,) = [s.name for s in saved_assessments(Store.open(store), 1800)
                 if s.name.startswith("run-") and "timelag" in s.kinds]
    got = reuse_status(store, ini)
    assert got.reusable == 4, got.reason

    delete(store, 1800, fitted, "timelag")
    got = reuse_status(store, ini)
    assert got.reusable == 0
    assert got.reason.startswith("A run of this project fits its own time-lag assessment "
                                 "first"), got.reason
    _with_raw(site, "out2", _ASSESSED["timelag"][2], reuse_from="store")
    site["cli"]("process")
    assert (_rows(site["tmp"] / "out2")["reason"] == "reused").all()
    assert reuse_status(store, ini).reusable == 4


# ---------------------------------------------------------------------------
# From raw files: the identity is the file's hash

def test_raw_a_changed_file_is_not_reused(site, caplog):
    out1 = site["write_project"]("out1", store=False)
    site["cli"]("run")
    first = _rows(out1)
    assert (first["reason"] == "processed").all()
    payload = json.loads(next((out1 / "reuse_cache").glob("*/[0-9]*.json"))
                         .read_text(encoding="utf-8"))
    assert payload["source_kind"] == "file_hash"
    assert payload["source_identity"] in set(first["file_hash"])

    site["add_slot"](T2, seed=99)
    out2 = site["write_project"]("out2", store=False, reuse_from=out1)
    with caplog.at_level("INFO"):
        site["cli"]("run")
    second = _rows(out2)

    assert second.loc[T2, "reason"] == "processed"
    for ts in (T0, T1, T3):
        assert second.loc[ts, "reason"] == "reused", (ts, second["reason"])
        _assert_same_values(first, second, ts, after_a_changed_slot=(ts == T3))
    assert f"Slot {STAMPS[T2]}" not in _log(caplog)   # labelled by its END
    assert "cached statistics are for other data (file_hash" in _log(caplog), _log(caplog)


def test_raw_a_cache_without_identities_is_not_reused_at_all(site, caplog):
    """A cache written before the identity (entries straight under
    ``reuse_cache``, as every run wrote them until 2026-10-19): nothing says
    which raw phase computed it, so it is refused as stale, once per run, and
    the warning names the folder."""
    import shutil
    out1 = site["write_project"]("out1", store=False)
    site["cli"]("run")
    (folder,) = [p for p in (out1 / "reuse_cache").iterdir() if p.is_dir()]
    for path in folder.glob("[0-9]*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key in ("identity", "fingerprint", "source_identity", "source_kind"):
            payload.pop(key, None)
        payload["version"] = 3
        (out1 / "reuse_cache" / f"reuse__IDN__{path.stem}.json").write_text(
            json.dumps(payload), encoding="utf-8")
    shutil.rmtree(folder)

    out2 = site["write_project"]("out2", store=False, reuse_from=out1)
    with caplog.at_level("WARNING"):
        site["cli"]("run")
    second = _rows(out2)
    assert (second["reason"] == "processed").all(), second["reason"]
    warned = [r.getMessage() for r in caplog.records if "predates the cache identity" in r.getMessage()]
    assert len(warned) == 1, _log(caplog)
    assert out1.name in warned[0] and "refused as stale" in warned[0], warned[0]
