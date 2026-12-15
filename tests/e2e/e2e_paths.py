"""The two machine roots the saved e2e configurations reference.

A snapshot under ``tests/e2e/configs/`` (and ``qc_compare/configs/``) names
its raw data and its test tree through two placeholders rather than the
paths of the machine it was authored on:

* ``${E2E_ROOT}`` -- the dev-local test tree (metadata pairs, EddyPro
  project and metadata files, reference outputs, workspaces), the folder
  ``tests/e2e/PLAYBOOK.md`` documents;
* ``${DATA_ROOT}`` -- the raw high-frequency data, one folder per site;
* ``${CONFIGS_ROOT}`` -- this repository's ``tests/e2e/configs``, for a
  snapshot that names a file of another snapshot (the ICOS minimal tests'
  project files name their metadata there); it needs no flag.

The first two resolve, in this order, from a command-line flag
(``--e2e-root``, ``--data-root``), an environment variable
(``FLUXIT_E2E_ROOT``, ``FLUXIT_E2E_DATA_ROOT``) or the default below: the
``e2e/tree`` and ``e2e/raw`` folders of the test data bundle, found the way
every test finds it (``tests/testdata.py``). The campaigns' raw data and
tree are not in bundle v1, so a runner without a flag or the environment
says which root is missing and stops. ``resolve`` rewrites a
configuration's text before a runner copies it into its workspace; the
snapshots themselves are never changed by a run.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import testdata

#: placeholder -> (environment variable, default)
PLACEHOLDERS: dict[str, tuple[str, str]] = {
    "E2E_ROOT": ("FLUXIT_E2E_ROOT", str(testdata.path("e2e", "tree"))),
    "DATA_ROOT": ("FLUXIT_E2E_DATA_ROOT", str(testdata.path("e2e", "raw"))),
}


def add_root_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--e2e-root", default=None, metavar="DIR",
                        help="the dev-local test tree the snapshots name as ${E2E_ROOT} "
                             f"(default: $FLUXIT_E2E_ROOT, else {PLACEHOLDERS['E2E_ROOT'][1]})")
    parser.add_argument("--data-root", default=None, metavar="DIR",
                        help="the raw-data root the snapshots name as ${DATA_ROOT} "
                             f"(default: $FLUXIT_E2E_DATA_ROOT, else {PLACEHOLDERS['DATA_ROOT'][1]})")


#: The repository's own snapshot folder, ``${CONFIGS_ROOT}``: a snapshot that
#: names a file of another snapshot (the ICOS minimal tests' EddyPro projects
#: name their metadata there) does so through it, and it needs no flag.
CONFIGS_ROOT = Path(__file__).resolve().parent / "configs"


def roots(args: argparse.Namespace | None = None) -> dict[str, str]:
    """``{placeholder: path}``: the flag, else the environment, else the default."""
    out: dict[str, str] = {}
    for name, (env, default) in PLACEHOLDERS.items():
        flag = getattr(args, name.lower(), None) if args is not None else None
        value = flag or os.environ.get(env) or default
        out[name] = str(Path(value))
    out["CONFIGS_ROOT"] = str(CONFIGS_ROOT)
    return out


def resolve(text: str, roots_map: dict[str, str]) -> str:
    """``text`` with every ``${NAME}`` placeholder replaced by its root."""
    for name, value in roots_map.items():
        text = text.replace("${" + name + "}", value)
    return text


def check(roots_map: dict[str, str]) -> list[str]:
    """The roots that do not exist, one line each, for a runner to refuse on."""
    return [f"{name}: {path} does not exist (set --{name.lower().replace('_', '-')} "
            f"or ${PLACEHOLDERS[name][0]})"
            for name, path in roots_map.items() if not Path(path).is_dir()]
