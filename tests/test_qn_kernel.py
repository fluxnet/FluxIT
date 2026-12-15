"""The Qn kernel ``qn_rb`` uses: compiled (``steps/raw/qc_tests/_qn.pyx``), or
its NumPy version (``_qn_np.py``) under ``FLUXIT_PURE_PYTHON``.

Three properties, each pinned by a test: the extension is actually built (so
CI can never quietly run on the slower NumPy fallback); it returns the same
double, bit for bit, as statsmodels' kernel, the code it derives from,
wherever that one runs (n ≤ 46 340); and beyond statsmodels' 32-bit boundary
it returns what ``robustbase::Qn`` does. Golden values: R 4.5.3 / robustbase
0.99-7 on byte-identical input, docs/evidence/2026-09-11-qn-r-vs-python.md.
statsmodels is a test dependency only (the dev extra).
"""

from __future__ import annotations

import numpy as np
import pytest
from statsmodels.robust.scale import _qn as sm_qn

from fluxit.kernels import built, pure_python
from fluxit.steps.raw.qc_tests import _common as C


def test_the_compiled_kernel_is_in_use():
    if pure_python():   # FLUXIT_PURE_PYTHON asks for the NumPy version
        assert C.QN_KERNEL == "numpy"
        return
    if not built("fluxit.steps.raw.qc_tests._qn"):
        pytest.skip("the _qn extension is not built (installed without a C compiler): "
                    "no compiled kernel to be in use")
    assert C.QN_KERNEL == "fluxit", (
        "the _qn extension is not built; run `uv sync --reinstall-package fluxit`")


@pytest.mark.parametrize(
    "n", [2, 3, 4, 5, 7, 8, 12, 13, 14, 101, 1000, 4999, 18000])
def test_kernel_matches_statsmodels_bit_for_bit(n):
    x = np.random.default_rng(n).standard_normal(n)
    assert C._qn_raw(x) == float(sm_qn(x.copy(), 1.0))


def test_kernel_matches_statsmodels_on_ties_and_quantized_data():
    rng = np.random.default_rng(11)
    x = np.round(rng.standard_normal(5000), 1)          # heavy ties
    assert C._qn_raw(x) == float(sm_qn(x.copy(), 1.0))
    y = rng.integers(0, 5, 3001).astype(float)          # five distinct values
    assert C._qn_raw(y) == float(sm_qn(y.copy(), 1.0))
    z = np.full(999, 2.5)                               # constant
    assert C._qn_raw(z) == 0.0 == float(sm_qn(z.copy(), 1.0))


def test_kernel_does_not_modify_its_input():
    x = np.random.default_rng(12).standard_normal(1000)
    before = x.copy()
    C._qn_raw(x)
    assert np.array_equal(x, before)


def test_kernel_rejects_fewer_than_two_samples():
    with pytest.raises(ValueError):
        C._qn_raw(np.array([1.0]))


# White noise from np.random.default_rng(seed).standard_normal(n), seed = n —
# the series the R comparison was run on.
@pytest.mark.parametrize("n, r_value", [
    (18000, 0.99639659580580187),
    (36000, 0.99118673012975733),
])
def test_qn_rb_equals_robustbase_qn(n, r_value):
    x = np.random.default_rng(n).standard_normal(n)
    assert C.qn_rb(x) == r_value


def test_qn_rb_beyond_the_32_bit_boundary_equals_robustbase():
    """statsmodels' kernel segfaults at n = 46 341 and overflows at 72 000
    (a 60-min slot at 20 Hz); FluxIT's kernels, compiled and NumPy, do
    neither. R's values are from these exact draws — one generator, in this
    order."""
    rng = np.random.default_rng(7)
    x_46340 = rng.standard_normal(46340)
    x_46341 = rng.standard_normal(46341)
    x_72000 = rng.standard_normal(72000)
    assert C.qn_rb(x_46340) == 0.99687492517632881
    assert C.qn_rb(x_46341) == 0.99854325530261434
    assert C.qn_rb(x_72000) == 0.99832909041131546
