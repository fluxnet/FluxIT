"""Every registry FluxIT reads from its own package directory reaches a wheel.

The engine opens ``species.ini``, ``instruments.ini``, ``metadata_types.ini``,
``config_types.ini`` and ``metadata_keys.toml`` beside its modules
(``Path(__file__).parent``). setuptools puts a non-Python file into a wheel
only when ``[tool.setuptools.package-data]`` names it, so a registry missing
from that table is missing from every non-editable install: the four ``.ini``
were, until fluxit-041 declared them.

CI's wheel test (``[tool.cibuildwheel] test-command``) loads every registry
through the engine's own loader, so a built wheel without one fails there;
the last two tests keep that command in step with the package directory and
run it here.
"""

import fnmatch
import os
import pathlib
import shlex
import subprocess
import sys
import tomllib

import pytest

from fluxit.kernels import EXTENSIONS, built

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "fluxit"
REGISTRIES = {"species.ini", "instruments.ini", "metadata_types.ini",
              "config_types.ini", "metadata_keys.toml"}

#: How the wheel test loads each registry: the loader the engine reads it
#: with. The ``.ini`` loaders return an empty registry for a missing file, so
#: the test asserts the result is not empty. A registry added to the package
#: directory needs a line here and the same ``assert`` in the test-command.
WHEEL_TEST_LOADS = {
    "species.ini": "species.load_species_registry()",
    "instruments.ini": "instruments.registry_entries()",
    "metadata_types.ini": "metadata.load_metadata_types(None, here)",
    "config_types.ini":
        "config.load_config_types(str(config._default_config_types_path()), here)",
    "metadata_keys.toml": "metadata_keys.load()",
}


def _pyproject() -> dict:
    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)


def _declared_patterns() -> list[str]:
    return _pyproject()["tool"]["setuptools"]["package-data"]["fluxit"]


def _wheel_test_code() -> str:
    """The Python the wheel test-command's first command runs:
    ``python -c "<code>"``."""
    argv = shlex.split(_pyproject()["tool"]["cibuildwheel"]["test-command"][0])
    assert argv[:2] == ["python", "-c"] and len(argv) == 3, argv
    return argv[2]


def _registry_files() -> list[str]:
    return sorted(p.name for p in PACKAGE.iterdir()
                  if p.is_file() and p.suffix in {".ini", ".toml"})


def test_the_registries_the_code_opens_are_in_the_package_directory():
    assert REGISTRIES <= set(_registry_files())


def test_every_registry_in_the_package_directory_is_package_data():
    patterns = _declared_patterns()
    undeclared = [name for name in _registry_files()
                  if not any(fnmatch.fnmatch(name, pat) for pat in patterns)]
    assert undeclared == []


def test_the_wheel_test_loads_every_registry_in_the_package_directory():
    code = _wheel_test_code()
    unloaded = [name for name in _registry_files()
                if name not in WHEEL_TEST_LOADS
                or f"assert {WHEEL_TEST_LOADS[name]}, '{name}'" not in code]
    assert unloaded == []


def test_the_wheel_tests_exist_and_read_no_data():
    # cibuildwheel copies them alone into an empty folder: no conftest, no
    # test-data bundle, no sibling test module to import.
    sources = _pyproject()["tool"]["cibuildwheel"]["test-sources"]
    assert sources
    for rel in sources:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "testdata" not in text and "conftest" not in text, rel


def test_the_wheel_test_passes_on_this_install(tmp_path):
    # Away from the repository, with src/ on the path as pytest.ini puts it:
    # the command as CI runs it against an installed wheel. The command
    # asserts the compiled kernels, so on an install that has none (no C
    # compiler) there is nothing for it to check, as for the kernels' own
    # "in use" tests. A wheel without them still fails: wheels.yml runs the
    # command itself on each wheel.
    if not all(built(m) for m in EXTENSIONS):
        pytest.skip("the compiled extensions are not built (installed without a C compiler): "
                    "no compiled kernel for the wheel test to find")
    env = dict(os.environ)
    env.pop("FLUXIT_PURE_PYTHON", None)   # the command checks the built kernels
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(ROOT / "src"), env.get("PYTHONPATH")) if p)
    done = subprocess.run([sys.executable, "-c", _wheel_test_code()],
                          cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
