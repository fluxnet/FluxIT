"""The compiled kernels and their Python versions: which one runs, and the
warning when it is the Python one.

Three steps have a kernel compiled from C (``setup.py``): the Qn estimator
(``steps/raw/qc_tests/_qn.pyx``), the despikers' loops
(``steps/raw/_despike_kernels.pyx``) and the Vitale time lag's AR fit
(``steps/raw/_timelag_kernels.pyx``). The extensions are optional at build:
an install without a C compiler skips them, and each module that imports one
falls back to its Python version, slower and otherwise the same, with the
warning ``fallback_warning`` words.

``FLUXIT_PURE_PYTHON`` set to anything but empty or ``0`` makes every such
module take its Python version even when the extensions are built: for the
tests and for CI's no-compiler job. It is read once, when each module is
first imported.
"""
from __future__ import annotations

import importlib.util
import os

#: The environment variable that makes FluxIT run the Python versions.
PURE_PYTHON_ENV = "FLUXIT_PURE_PYTHON"

#: The compiled extensions, by dotted name.
EXTENSIONS = ("fluxit.steps.raw.qc_tests._qn", "fluxit.steps.raw._despike_kernels",
              "fluxit.steps.raw._timelag_kernels")

#: Where a user who sees the warning learns how to build the compiled kernels.
DEVELOP_POINTER = (
    "For the compiled versions, see the Develop section of the README: "
    "https://github.com/fluxnet/FluxIT#develop")


def pure_python() -> bool:
    """True when ``FLUXIT_PURE_PYTHON`` asks for the Python versions."""
    return os.environ.get(PURE_PYTHON_ENV, "").strip() not in ("", "0")


def built(module: str) -> bool:
    """True when the compiled extension ``module`` (one of ``EXTENSIONS``) is
    installed: an install without a C compiler has none of them. Whether it
    is used is the importing module's business (``FLUXIT_PURE_PYTHON``)."""
    try:
        return importlib.util.find_spec(module) is not None
    except ImportError:
        return False


def fallback_warning(module: str, consequence: str) -> str:
    """The warning for a kernel FluxIT does not use: ``module`` is the
    extension's dotted name, ``consequence`` what runs instead. Under
    ``FLUXIT_PURE_PYTHON`` it says that; otherwise the extension is not
    compiled and the warning says where to learn to compile it."""
    if pure_python():
        return f"{PURE_PYTHON_ENV} is set, {module} is not used; {consequence}."
    return f"{module} is not compiled; {consequence}. {DEVELOP_POINTER}"
