"""Compiled extensions only — everything else is declared in pyproject.toml.

Three Cython extensions: the exact Qn kernel behind the HF/HD QC tests
(src/fluxit/steps/raw/qc_tests/_qn.pyx), the per-sample loops of the
despikers (src/fluxit/steps/raw/_despike_kernels.pyx) and the Levinson-Durbin
recursion of the Vitale time lag (src/fluxit/steps/raw/_timelag_kernels.pyx).
They build with any C compiler setuptools can find (MSVC on Windows,
clang/gcc elsewhere). All three are optional: without a compiler the build
of each fails with a warning, the install goes on, and FluxIT runs the
slower Python versions, saying so with a warning when it imports them.

Two things make that so. ``cythonize`` returns new Extension objects
without the ``optional`` flag, so it is set on what it returns. And
setuptools lets an optional extension fail only on the errors it expects
from a compiler, while a missing MSVC raises another one before anything
compiles: ``OptionalBuildExt`` catches any failure of one optional
extension, warns, and leaves that extension out of what the build copies
and reports.

Rebuild after editing a .pyx:  uv sync --extra dev --reinstall-package fluxit
"""

import sys

from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

# gcc and clang may fuse a*b + c into one rounding where MSVC and Python round
# twice; without fusing, the despike kernel decides spikes alike on every system.
NO_FUSED_MULTIPLY_ADD = [] if sys.platform == "win32" else ["-ffp-contract=off"]


class OptionalBuildExt(build_ext):
    """build_ext where an optional extension that fails to build is a
    warning, never an error, whatever the failure."""

    def run(self):
        self._failed = set()
        super().run()

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as exc:  # any failure of one extension: warn, go on
            if not ext.optional:
                raise
            self._failed.add(ext.name)
            self.warn(
                f"building the compiled extension {ext.name} failed ({exc}); "
                "FluxIT will run its Python version, slower. See the Develop "
                "section of the README for the compiled versions.")

    def _built(self):
        failed = getattr(self, "_failed", set())
        return [ext for ext in self.extensions if ext.name not in failed]

    def _without_failed(self, method):
        every = self.extensions
        self.extensions = self._built()
        try:
            return method()
        finally:
            self.extensions = every

    def copy_extensions_to_source(self):
        return self._without_failed(super().copy_extensions_to_source)

    def get_outputs(self):
        return self._without_failed(super().get_outputs)

    def get_output_mapping(self):
        return self._without_failed(super().get_output_mapping)


EXTENSIONS = cythonize(
    [
        Extension(
            "fluxit.steps.raw.qc_tests._qn",
            ["src/fluxit/steps/raw/qc_tests/_qn.pyx"],
            optional=True,
        ),
        Extension(
            "fluxit.steps.raw._despike_kernels",
            ["src/fluxit/steps/raw/_despike_kernels.pyx"],
            extra_compile_args=NO_FUSED_MULTIPLY_ADD,
            optional=True,
        ),
        Extension(
            "fluxit.steps.raw._timelag_kernels",
            ["src/fluxit/steps/raw/_timelag_kernels.pyx"],
            optional=True,
        ),
    ],
    compiler_directives={"language_level": "3"},
)
for _ext in EXTENSIONS:     # cythonize does not carry the flag over
    _ext.optional = True

setup(cmdclass={"build_ext": OptionalBuildExt}, ext_modules=EXTENSIONS)
