"""Session-wide test hooks.

A test that reads the bundle (``testdata``) carries its own ``skipif`` on the
file it needs; ``testdata.needs`` gives one whose reason names the missing
part and its size. When the bundle is not found at all, a test that skips on
a reason of its own skips with ``testdata.missing("core")`` instead, so a run
without data reads the same everywhere; a reason from ``testdata`` is kept,
and tests in the same module that need no data run as usual.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import testdata


def _reads_test_data(module) -> bool:
    """The module uses ``testdata``, or holds a bundle path another test module gave it."""
    for value in vars(module).values():
        if value is testdata:
            return True
        if isinstance(value, Path) and (value == testdata._ABSENT or testdata._ABSENT in value.parents):
            return True
    return False


def pytest_collection_modifyitems(config, items):
    if testdata.root() is not None:
        return
    for item in items:
        module = getattr(item, "module", None)
        if module is None or not _reads_test_data(module):
            continue
        active = [m for m in item.iter_markers(name="skipif") if m.args and m.args[0] is True]
        if not active or any(str(m.kwargs.get("reason", "")).startswith(testdata.MISSING_PREFIX)
                             for m in active):
            continue
        item.add_marker(pytest.mark.skipif(True, reason=testdata.missing("core")), append=False)
