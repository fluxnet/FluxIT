"""Item 8 regression: CI must run on the branch where development lands.

The three-branch model (CLAUDE.md) is main <- dev <- feature-*. The workflow
triggered only on main/master and pull requests, so CI never ran on ``dev`` —
it first ran once work had already reached main, which is the wrong end of the
loop.

Parsed as YAML when PyYAML is available, and by a narrow text scan otherwise,
so the test is useful in any environment. PyYAML is not a declared dependency
of this project.
"""

from __future__ import annotations

import pathlib

import pytest


WORKFLOW = (pathlib.Path(__file__).resolve().parents[1]
            / ".github" / "workflows" / "ci.yml")


def test_workflow_file_exists():
    assert WORKFLOW.is_file(), f"missing {WORKFLOW}"


def _push_branches() -> list[str]:
    text = WORKFLOW.read_text(encoding="utf-8")
    try:
        import yaml  # noqa: F401
    except ImportError:
        # Narrow fallback: read the branch list under the `push:` key.
        lines = text.splitlines()
        out, in_push, in_branches = [], False, False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("push:"):
                in_push = True
                continue
            if in_push and stripped.startswith("branches:"):
                in_branches = True
                continue
            if in_branches:
                if stripped.startswith("- "):
                    out.append(stripped[2:].strip())
                    continue
                if stripped and not stripped.startswith("#"):
                    break
        return out
    import yaml
    doc = yaml.safe_load(text)
    # `on` is parsed as the boolean True by YAML 1.1; accept either spelling.
    triggers = doc.get("on", doc.get(True, {})) or {}
    return list((triggers.get("push") or {}).get("branches") or [])


def test_ci_runs_on_the_development_branch():
    branches = _push_branches()
    assert branches, "no push branches parsed from ci.yml"
    assert "dev" in branches, (
        f"CI does not run on 'dev'; push branches are {branches}. "
        "Development lands on dev (see CLAUDE.md, Git Workflow)."
    )


def test_ci_still_runs_on_the_stable_branch():
    """Guard: adding dev must not displace main."""
    branches = _push_branches()
    assert "main" in branches, f"push branches are {branches}"


def test_ci_runs_on_pull_requests():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "pull_request:" in text
