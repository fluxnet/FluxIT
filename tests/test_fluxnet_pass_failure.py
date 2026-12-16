"""A slot whose FLUXNET alias pass raises fails (fluxit-285).

``run._slot_output`` caught any exception from ``apply_fluxnet_aliases`` and
went on with the row's native names under a FLUXNET header: the EC pressure
mean stayed ``P``, FLUXNET's precipitation column, and the biomet rain moved
to ``P_BIOMET``. The exception now ends the slot, and ``slot_task`` writes
it as a failed slot whose reason names the pass.
"""
from __future__ import annotations

import pytest

from fluxit import run as fluxit_run
from fluxit.aggregates import Aggregates
from fluxit.timeline import Slot


def _boom(*args, **kwargs):
    raise KeyError("no such column")


def test_a_failing_fluxnet_pass_fails_the_slot(monkeypatch):
    monkeypatch.setattr(fluxit_run, "apply_fluxnet_aliases", _boom)
    slot = Slot(timestamp=1_600_000_200, ts_label="t0", file_path=None)
    with pytest.raises(RuntimeError, match=r"FLUXNET alias pass failed: KeyError: "
                                           r"'no such column'"):
        fluxit_run._slot_output({"units.output_profile": "FLUXNET"}, {},
                                {"Site.utc_offset": "+01:00"}, slot,
                                Aggregates(), {}, {}, None, None)


def test_other_profiles_do_not_run_the_pass(monkeypatch):
    monkeypatch.setattr(fluxit_run, "apply_fluxnet_aliases", _boom)
    slot = Slot(timestamp=1_600_000_200, ts_label="t0", file_path=None)
    out, _ = fluxit_run._slot_output({"units.output_profile": "SI"}, {}, {}, slot,
                                     Aggregates(), {}, {}, None, None)
    assert isinstance(out, dict)
