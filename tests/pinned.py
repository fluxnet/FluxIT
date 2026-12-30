"""A number pinned in a test, compared to a tolerance that holds on every system.

A float pinned on one machine (a golden factor, a flux) comes out with other
last bits on another: numpy builds and processors order the same sums
differently. CI's Linux jobs differed from the numbers pinned on Windows by up
to 9.2e-11 relative on the spectral factors and fluxes (fluxit-294). ``RTOL``
is about ten times that, and far below anything a change of method or of an
input moves. The bit-for-bit proof of a refactor is its old-vs-new run
comparison, not a pinned number.

The tolerance is relative only: a small pinned number (a methane flux of
1e-6) is held to the same share of itself as a factor of order one. Only
floats get it; names, paths, flags, counts and keys stay exact.

``test_kernels_parity`` holds a compiled kernel's float outputs to the same
tolerance against its Python version, where a C compiler may fuse a
multiply and an add into one rounding; its decisions stay exact.
"""
from __future__ import annotations

import pytest

RTOL = 1e-9


def approx(expected):
    """``expected``, a pinned float or a sequence of them, as ``pytest.approx``
    at ``RTOL`` relative and no absolute slack; NaN equals NaN."""
    return pytest.approx(expected, rel=RTOL, abs=0.0, nan_ok=True)
