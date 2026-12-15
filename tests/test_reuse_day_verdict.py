"""The reuse cache knows the air temperature's day verdict (task 087).

With the drift correction on, the raw phase reads the slot's day verdict on
the air temperature (task 086: the drift's ambient TA follows it), so a
statistic cached under one verdict is not the one another verdict gives. The
slot's verdicts are part of its reuse fingerprint then, and only then.
"""
from __future__ import annotations

import json

from fluxit import reuse, run
from fluxit.plausibility import SLOT_AIR_CHECKS
from fluxit.run import load_reuse_cache
from fluxit.timeline import Slot, SlotSource

KEPT = {"ta": {"ec:TA@A": "follows"}}
SONIC = {"ta": {"ec:TA@A": "far"}}


def _cfg(drift="fratini14", **over):
    base = {"raw.correct_concentration_drift": drift, "time.slot_minutes": "30",
            "project.id": "X"}
    base.update(over)
    return base


def _store_slots(*ts):
    return [Slot(timestamp=t, ts_label=str(t), source=SlotSource.STORE, identity=f"red-{t}")
            for t in ts]


def _stamp(monkeypatch, cfg, slots, checks):
    monkeypatch.setattr(run, "slot_metadata_at", lambda md, ts: ({"Site.elevation": "10"}, {}))
    run._stamp_slot_fingerprints(cfg, slots, None, "ident", checks)


def test_the_verdict_moves_the_fingerprint_and_nothing_else_does():
    fp = reuse.slot_fingerprint("id", "data", "md")
    assert reuse.with_day_verdicts(fp, None) == fp
    assert reuse.with_day_verdicts(fp, {}) == fp
    assert reuse.with_day_verdicts(None, KEPT) is None, "no data identity, no entry matches"
    kept, sonic = reuse.with_day_verdicts(fp, KEPT), reuse.with_day_verdicts(fp, SONIC)
    assert len({fp, kept, sonic}) == 3
    assert reuse.with_day_verdicts(fp, {"ta": {"ec:TA@A": "follows"}}) == kept


def test_only_the_drift_correction_puts_the_verdict_in_the_fingerprint():
    assert run._reuse_day_verdicts(_cfg(), KEPT) == KEPT
    assert run._reuse_day_verdicts(_cfg(drift="offset"), KEPT) == KEPT
    for off in ("none", "off", "", None):
        assert run._reuse_day_verdicts(_cfg(drift=off), KEPT) is None
    assert run._reuse_day_verdicts(_cfg(), None) is None


def test_a_store_entry_made_under_another_verdict_is_not_reused(monkeypatch, tmp_path):
    cfg = _cfg(**{"reuse.prior_results_folder": str(tmp_path / "cache")},
               _output_dir=str(tmp_path / "out"))
    ident = reuse.cache_identity(cfg)

    # the run that wrote the cache: slot 100 kept TA, slot 200 kept TA
    before = _store_slots(100, 200)
    _stamp(monkeypatch, cfg, before, {100: KEPT, 200: KEPT})
    folder = ident.folder(tmp_path / "cache")
    folder.mkdir(parents=True)
    for s in before:
        (folder / f"{s.timestamp}.json").write_text(json.dumps(
            {"version": reuse.CACHE_VERSION, "identity": ident.hex,
             "fingerprint": s.fingerprint, "source_kind": "fingerprint", "sa": {}}),
            encoding="utf-8")

    # the next run: same data and metadata, slot 200's day now takes the sonic
    now = _store_slots(100, 200)
    _stamp(monkeypatch, cfg, now, {100: KEPT, 200: SONIC})
    got = load_reuse_cache(cfg, now, None, ident)
    assert set(got) == {100}

    # drift off: the verdict is not read by the raw phase, both are reused
    off = _cfg(drift="none", **{"reuse.prior_results_folder": str(tmp_path / "c2")},
               _output_dir=str(tmp_path / "out"))
    ident_off = reuse.cache_identity(off)
    a, b = _store_slots(100), _store_slots(100)
    _stamp(monkeypatch, off, a, {100: KEPT})
    _stamp(monkeypatch, off, b, {100: SONIC})
    assert a[0].fingerprint == b[0].fingerprint
    assert ident_off.hex != ident.hex


def test_a_raw_file_slot_checks_the_verdict_its_cfg_carries(monkeypatch):
    monkeypatch.setattr(run, "fast_file_hash", lambda p: "hash-1")
    slot = Slot(timestamp=100, ts_label="100", source=SlotSource.RAW_FILE, file_path="f.ghg")
    slot.md_signature = "md"
    cfg = _cfg(_reuse_identity="ident", **{SLOT_AIR_CHECKS: KEPT})
    written = run._slot_current_fingerprint(cfg, slot)
    assert run._reuse_entry_is_for_this_data(cfg, slot, {"fingerprint": written})
    other = _cfg(_reuse_identity="ident", **{SLOT_AIR_CHECKS: SONIC})
    assert not run._reuse_entry_is_for_this_data(other, slot, {"fingerprint": written})
