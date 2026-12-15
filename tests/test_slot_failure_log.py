"""A failed slot says where it failed.

``slot_task`` logged a failure as its type and message only. On US-Jo3 every
slot failed with ``AttributeError: 'NoneType' object has no attribute
'upper'`` and nothing said which of the pipeline's ``.upper()`` calls it was;
finding it took a ``sitecustomize`` hook. The first failure at each raise
site now logs its traceback; repeats log the message, so a run whose every
slot fails the same way does not print the same traceback per slot.
"""
from __future__ import annotations

import logging

from fluxit import run as fluxit_run

_MESSAGE = "'NoneType' object has no attribute 'upper'"


def _raise_here(msg):
    raise AttributeError(msg)


def _raise_elsewhere(msg):
    raise AttributeError(msg)


def _caught(raiser, msg=_MESSAGE):
    try:
        raiser(msg)
    except AttributeError as e:
        return e
    raise AssertionError("did not raise")


def _failures(caplog):
    return [r for r in caplog.records if r.getMessage().startswith("slot_task failed")]


def test_first_failure_at_a_site_logs_its_traceback(caplog, monkeypatch):
    monkeypatch.setattr(fluxit_run, "_LOGGED_SLOT_TRACEBACKS", set())
    with caplog.at_level(logging.ERROR, logger="fluxit"):
        fluxit_run._log_slot_failure("20250101_0030", _caught(_raise_here))
        fluxit_run._log_slot_failure("20250101_0100", _caught(_raise_here))

    first, second = _failures(caplog)
    # The message line is unchanged: hosts scrape it.
    assert first.getMessage() == f"slot_task failed for 20250101_0030: AttributeError: {_MESSAGE}"
    assert first.exc_info is not None
    assert "_raise_here" in caplog.text
    assert second.getMessage() == f"slot_task failed for 20250101_0100: AttributeError: {_MESSAGE}"
    assert second.exc_info is None


def test_another_raise_site_logs_its_own_traceback(caplog, monkeypatch):
    monkeypatch.setattr(fluxit_run, "_LOGGED_SLOT_TRACEBACKS", set())
    with caplog.at_level(logging.ERROR, logger="fluxit"):
        fluxit_run._log_slot_failure("20250101_0030", _caught(_raise_here))
        fluxit_run._log_slot_failure("20250101_0100", _caught(_raise_elsewhere))
    assert [r.exc_info is not None for r in _failures(caplog)] == [True, True]
