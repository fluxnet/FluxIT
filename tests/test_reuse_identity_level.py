"""The statistics reuse cache's identity level (fluxit.reuse, DESIGN.md D12).

The per-slot half -- an entry is for the data it was computed from -- has
been there since 2026-10-07. This is the other half: what makes a cache the
cache this run would write at all. The identity is the raw pipeline's
version, the resolved raw-phase settings, the species registry and the
instrument registry; a slot's fingerprint is that identity with the slot's
data and metadata; compatibility is equality and nothing else.
"""
from __future__ import annotations

import json
import logging

import pytest

from fluxit import reuse
from fluxit.run import load_reuse_cache
from fluxit.timeline import Slot, SlotSource


def _cfg(**over):
    base = {"raw.despike_raw_data": "vickers97", "time.slot_minutes": "30",
            "units.enabled": "true", "io.store_dir": "/somewhere", "project.id": "X",
            "flux_computation.correct_spectral_attenuations": "moncrieff97"}
    base.update(over)
    return base


def test_the_identity_is_the_raw_phase_and_nothing_downstream():
    same = reuse.cache_identity(_cfg())
    assert same.hex == reuse.cache_identity(_cfg(
        **{"flux_computation.correct_spectral_attenuations": "none",
           "io.store_dir": "/elsewhere", "output.dynamic_filename_pattern": "x"})).hex, \
        "the flux phase, the paths and the output are not the raw phase"
    for key, value in (("raw.despike_raw_data", "mauder13"), ("time.slot_minutes", "60"),
                       ("units.enabled", "false"), ("plugins.python.hf", "a.b"),
                       ("biomet.enabled", "false"),
                       # the drift correction's ambient-TA check (task 081)
                       ("onboarding.air_temperature_tolerance", "8"),
                       ("flux_computation.air_temperature_sonic_fallback", "false"),
                       # the random uncertainty is a raw step (fluxit-258)
                       ("flux_computation.random_uncertainty", "finkelstein_sims_01"),
                       ("flux_computation.random_uncertainty.its_method", "cross_0"),
                       ("flux_computation.random_uncertainty.tlag_max_sec", "5"),
                       ("flux_computation.random_uncertainty.failure_policy", "fail")):
        assert reuse.cache_identity(_cfg(**{key: value})).hex != same.hex, key
    assert same.parts["settings"] == {"raw.despike_raw_data": "vickers97",
                                      "time.slot_minutes": "30", "units.enabled": "true"}
    assert same.parts["raw_pipeline_version"] >= 1
    assert len(same.parts["species_registry"]) == 16 and len(same.parts["instrument_registry"]) == 16


def test_the_raw_pipeline_version_and_the_registries_move_the_identity(monkeypatch):
    before = reuse.cache_identity(_cfg()).hex
    monkeypatch.setattr(reuse, "RAW_PIPELINE_VERSION", reuse.RAW_PIPELINE_VERSION + 1)
    assert reuse.cache_identity(_cfg()).hex != before
    monkeypatch.undo()
    import fluxit.instruments as inst
    monkeypatch.setattr(inst, "registry_signature", lambda path=None: "0000000000000000")
    assert reuse.cache_identity(_cfg()).hex != before
    monkeypatch.undo()
    import fluxit.reduce as red
    monkeypatch.setattr(red, "_species_registry_signature", lambda: "1111111111111111")
    assert reuse.cache_identity(_cfg()).hex != before
    monkeypatch.undo()
    assert reuse.cache_identity(_cfg()).hex == before


def test_the_slot_fingerprint_is_identity_data_and_metadata():
    fp = reuse.slot_fingerprint("id", "data", "md")
    assert fp and len(fp) == 40
    assert reuse.slot_fingerprint("id2", "data", "md") != fp
    assert reuse.slot_fingerprint("id", "data2", "md") != fp
    assert reuse.slot_fingerprint("id", "data", "md2") != fp
    assert reuse.slot_fingerprint("id", None, "md") is None, "no data identity, no entry matches"
    sig = reuse.metadata_signature({"instrument.A.height": "3", "_slot_epoch_utc": 1})
    assert sig == reuse.metadata_signature({"instrument.A.height": "3", "_slot_epoch_utc": 2}), \
        "the run's own keys are not metadata"
    assert sig != reuse.metadata_signature({"instrument.A.height": "4"})


def test_the_identity_names_the_folder_and_writes_its_parts(tmp_path):
    cfg = _cfg(_output_dir=str(tmp_path / "out"))
    ident = reuse.cache_identity(cfg)
    assert reuse.write_root(cfg, tmp_path / "store") == tmp_path / "store" / "ec" / "cache"
    assert reuse.write_root(cfg, None) == tmp_path / "out" / "reuse_cache"
    folder = ident.folder(reuse.write_root(cfg, None))
    assert folder.name == ident.hex
    reuse.write_identity_file(folder, ident)
    data = json.loads((folder / reuse.IDENTITY_FILE).read_text(encoding="utf-8"))
    assert data["identity"] == ident.hex and data["settings"] == ident.parts["settings"]
    assert reuse.read_identity_file(folder) == data
    # reading is on unless the project says false (fluxit-216): a prior
    # folder, or the write root
    off = {"reuse.enabled": "false"}
    assert reuse.read_root(cfg, None) == tmp_path / "out" / "reuse_cache"
    assert reuse.read_root(_cfg(**off, _output_dir=str(tmp_path / "out")), None) is None
    assert reuse.read_root(_cfg(**{"reuse.enabled": "true"}, _output_dir=str(tmp_path / "out")), None) \
        == tmp_path / "out" / "reuse_cache"
    assert reuse.read_root(_cfg(**{"reuse.prior_results_folder": str(tmp_path / "p")}), None) \
        == (tmp_path / "p").resolve()
    assert reuse.ignored_prior_folder(
        _cfg(**{"reuse.prior_results_folder": str(tmp_path / "p")}), None) is None
    # a run from a store reads the store's cache, whatever folder it names
    # (fluxit-122), and says which it ignores
    store = tmp_path / "store"
    assert reuse.read_root(cfg, store) == store / "ec" / "cache"
    assert reuse.read_root(_cfg(**off), store) is None
    assert reuse.read_root(_cfg(**{"reuse.enabled": "true"}), store) == store / "ec" / "cache"
    named = _cfg(**{"reuse.prior_results_folder": str(tmp_path / "p")})
    assert reuse.read_root(named, store) == store / "ec" / "cache"
    assert reuse.ignored_prior_folder(named, store) == (tmp_path / "p").resolve()
    assert reuse.ignored_prior_folder(cfg, store) is None


def _slots(*ts, store=True):
    return [Slot(timestamp=t, ts_label=str(t), source=SlotSource.STORE if store else SlotSource.RAW_FILE)
            for t in ts]


def _entry(folder, ts, ident_hex, fingerprint, version=reuse.CACHE_VERSION):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{ts}.json").write_text(json.dumps(
        {"version": version, "identity": ident_hex, "fingerprint": fingerprint,
         "source_kind": "fingerprint", "sa": {}}), encoding="utf-8")


def test_only_the_folder_of_this_identity_is_read_and_only_matching_slots(tmp_path, caplog):
    root = tmp_path / "cache"
    cfg = _cfg(**{"reuse.prior_results_folder": str(root)}, _output_dir=str(tmp_path / "out"))
    ident = reuse.cache_identity(cfg)
    slots = _slots(100, 200, 300)
    for s, fp in zip(slots, ("fp-100", "fp-200", "fp-300")):
        s.fingerprint = fp
    _entry(ident.folder(root), 100, ident.hex, "fp-100")
    _entry(ident.folder(root), 200, ident.hex, "fp-moved")
    _entry(ident.folder(root), 300, ident.hex, None)          # no fingerprint
    other = reuse.CacheIdentity("ffffffffffffffff", {**ident.parts, "raw_pipeline_version": 99})
    _entry(other.folder(root), 100, other.hex, "fp-100")
    reuse.write_identity_file(other.folder(root), other)

    with caplog.at_level(logging.INFO, logger="fluxit"):
        got = load_reuse_cache(cfg, slots, None, ident)
    assert set(got) == {100} and got[100]["fingerprint"] == "fp-100"
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "1 cached slot(s)" in text and "other data" in text
    assert "1 entry(ies)" in text and "no fingerprint" in text

    # a root holding only another identity's cache: nothing reused, and the
    # log says which parts differ
    caplog.clear()
    lone = tmp_path / "lone"
    _entry(other.folder(lone), 100, other.hex, "fp-100")
    reuse.write_identity_file(other.folder(lone), other)
    cfg2 = _cfg(**{"reuse.prior_results_folder": str(lone)}, _output_dir=str(tmp_path / "out"))
    with caplog.at_level(logging.INFO, logger="fluxit"):
        assert load_reuse_cache(cfg2, slots, None, ident) == {}
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "No cache of this run's identity" in text and "raw_pipeline_version 99" in text


def test_a_cache_without_identity_is_refused_once_and_a_pin_is_a_guard(tmp_path, caplog):
    prior = tmp_path / "prior_run"
    legacy = prior / "reuse_cache"
    legacy.mkdir(parents=True)
    for ts in (100, 200):
        (legacy / f"reuse__X__{ts}.json").write_text(
            json.dumps({"version": 4, "identity": "h", "identity_kind": "file_hash", "sa": {}}),
            encoding="utf-8")
    cfg = _cfg(**{"reuse.prior_results_folder": str(prior)}, _output_dir=str(tmp_path / "out"),
               _reuse_write_dir=str(tmp_path / "out" / "reuse_cache" / "new"))
    ident = reuse.cache_identity(cfg)
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        assert load_reuse_cache(cfg, _slots(100, 200, store=False), None, ident) == {}
    warned = [r.getMessage() for r in caplog.records if "predates the cache identity" in r.getMessage()]
    assert len(warned) == 1 and str(prior) in warned[0] and ident.hex in warned[0]

    caplog.clear()
    pinned = _cfg(**{"reuse.prior_results_folder": str(prior), "reuse.identity": "0123456789abcdef"},
                  _output_dir=str(tmp_path / "out"))
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        assert load_reuse_cache(pinned, _slots(100), None, reuse.cache_identity(pinned)) == {}
    assert any("pins 0123456789abcdef" in r.getMessage() for r in caplog.records)


def test_raw_file_entries_are_kept_for_the_worker_to_check(tmp_path):
    root = tmp_path / "cache"
    cfg = _cfg(**{"reuse.prior_results_folder": str(root)}, _output_dir=str(tmp_path / "out"))
    ident = reuse.cache_identity(cfg)
    _entry(ident.folder(root), 100, ident.hex, "fp-100")
    slots = _slots(100, store=False)          # no fingerprint yet: the file is hashed later
    got = load_reuse_cache(cfg, slots, None, ident)
    assert got[100]["fingerprint"] == "fp-100"


@pytest.mark.parametrize("version", [3, 4])
def test_an_entry_of_an_older_version_in_this_folder_is_not_reused(tmp_path, version):
    root = tmp_path / "cache"
    cfg = _cfg(**{"reuse.prior_results_folder": str(root)}, _output_dir=str(tmp_path / "out"))
    ident = reuse.cache_identity(cfg)
    _entry(ident.folder(root), 100, ident.hex, "fp-100", version=version)
    slots = _slots(100)
    slots[0].fingerprint = "fp-100"
    assert load_reuse_cache(cfg, slots, None, ident) == {}
