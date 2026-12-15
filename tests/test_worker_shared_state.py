"""Item 2: run-constant state reaches the worker via initargs, not per-submit.

``md_index`` / ``project_id`` / ``reuse_cache`` / ``biomet`` are constant for a
run and read-only inside ``slot_task``, but used to be arguments of every
``ex.submit``. ``ProcessPoolExecutor`` pickles submitted arguments once per
task, so a 2841-entry reuse cache was serialized 2927 times on the orchestrator
thread. They now travel once per worker through ``initargs``.

These tests pin the contract that refactor depends on:
  * the initializer caches what it is given (and stays a pure BLAS-capping call
    when given nothing, so existing callers keep working);
  * ``slot_task`` reads the cached state when the arguments are omitted;
  * an explicit argument still wins;
  * a missing cache raises rather than silently substituting empty metadata.
"""

import os

import pytest

import fluxit.run as fluxit_run
from fluxit.run import _init_pool_worker, _worker_state


@pytest.fixture(autouse=True)
def _isolate_worker_state():
    """Each test gets a clean module-level worker cache."""
    saved = dict(fluxit_run._WORKER_STATE)
    fluxit_run._WORKER_STATE.clear()
    try:
        yield
    finally:
        fluxit_run._WORKER_STATE.clear()
        fluxit_run._WORKER_STATE.update(saved)


def test_initializer_caps_blas_threads():
    _init_pool_worker()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert os.environ.get(var) is not None


def test_initializer_without_args_caches_nothing():
    """A bare call stays a pure BLAS-capping call and leaves the cache alone."""
    _init_pool_worker()
    assert fluxit_run._WORKER_STATE == {}


def test_initializer_caches_shared_state():
    md_index = {"base": {"flat": {}}}
    biomet = object()
    _init_pool_worker(md_index, "SITE", {7: {"data": {}}}, biomet)

    assert _worker_state("md_index") is md_index
    assert _worker_state("project_id") == "SITE"
    assert _worker_state("reuse_cache") == {7: {"data": {}}}
    assert _worker_state("biomet") is biomet


def test_initializer_normalises_a_none_reuse_cache():
    """A run with no prior results caches an empty dict, not None."""
    _init_pool_worker({"base": {"flat": {}}}, "SITE", None, None)
    assert _worker_state("reuse_cache") == {}


def test_initializer_does_not_clobber_cached_state_on_a_bare_call():
    _init_pool_worker({"base": {"flat": {}}}, "SITE", {}, None)
    _init_pool_worker()
    assert _worker_state("project_id") == "SITE"


def test_worker_state_raises_when_the_pool_had_no_initargs():
    """Missing state is an error, never a silent empty default.

    Substituting an empty md_index or reuse cache would produce wrong numbers
    instead of a failure, which is the whole reason this is not a ``.get()``.
    """
    with pytest.raises(RuntimeError, match="shared worker state 'md_index'"):
        _worker_state("md_index")


def test_slot_task_reads_cached_state_when_arguments_are_omitted(monkeypatch):
    """Omitted arguments resolve from the worker cache; explicit ones win."""
    seen = {}

    def _fake_assemble(md_index, ts):
        seen["md_index"] = md_index
        raise RuntimeError("stop here — the lookup is all we are checking")

    monkeypatch.setattr(fluxit_run, "slot_metadata_at", _fake_assemble)

    from fluxit.timeline import Slot
    slot = Slot(timestamp=1681560000, ts_label="20230415_1230")

    cached = {"base": {"flat": {"cached": True}}}
    _init_pool_worker(cached, "SITE", {}, None)

    # slot_task swallows the exception into an error row, which is fine: the
    # assertion is on which md_index the worker reached for.
    fluxit_run.slot_task(slot, {})
    assert seen["md_index"] is cached

    explicit = {"base": {"flat": {"explicit": True}}}
    fluxit_run.slot_task(slot, {}, md_index=explicit)
    assert seen["md_index"] is explicit
