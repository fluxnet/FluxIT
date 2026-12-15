"""Regression test for the EddyPro Slurm submit template argument order.

``run_linux.sh`` expects ``<project.eddypro> [--rp-only|--fcc-only]`` — the
project path FIRST, the optional mode SECOND ($1=project, $2=mode). The
template must therefore render ``{eddypro_runner} {ep_project} {runner_mode}``.

The bug this pins: the fields were swapped (``... {runner_mode} {ep_project}``),
which was latent while ``runner_mode`` was empty but broke once the wrapper
started defaulting it to ``--rp-only`` — run_linux.sh then read ``--rp-only``
as the project path and died with "Project file not found: --rp-only"
(canary job 2661).
"""
from __future__ import annotations

import pathlib

_TMPL = (pathlib.Path(__file__).resolve().parents[1]
         / "tests" / "e2e" / "slurm" / "submit_ep.sh.tmpl")

_RUNNER = "/home/x/dev/eddypro/run_linux.sh"
_PROJECT = "/bundle/site.eddypro"


def _runner_line(text: str) -> str:
    """The rendered run_linux.sh invocation line (the one naming the runner,
    excluding the echo/comment lines)."""
    for ln in text.splitlines():
        s = ln.strip()
        if _RUNNER in s and not s.startswith(("#", "echo", ";")):
            return s
    raise AssertionError(f"runner invocation line not found in:\n{text}")


def _render(runner_mode: str) -> str:
    tmpl = _TMPL.read_text(encoding="utf-8")
    return tmpl.format(
        job_name="site_ep", mail_user="x@example.com",
        bundle_dir="/bundle", ep_project=_PROJECT,
        eddypro_runner=_RUNNER, runner_mode=runner_mode,
    )


def test_project_precedes_mode_when_rp_only():
    """With --rp-only, the rendered command is `run_linux.sh <project> --rp-only`
    (project before mode)."""
    line = _runner_line(_render("--rp-only"))
    assert line == f"{_RUNNER} {_PROJECT} --rp-only", line
    # Order guard: the project path must come before the mode flag.
    assert line.index(_PROJECT) < line.index("--rp-only"), line


def test_empty_mode_renders_project_only():
    """Empty runner_mode → `run_linux.sh <project>` (trailing space tolerated),
    i.e. run_linux.sh's default rp+fcc path."""
    line = _runner_line(_render(""))
    assert line.split() == [_RUNNER, _PROJECT], line
