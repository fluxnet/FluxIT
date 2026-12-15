from __future__ import annotations

import importlib
import os
import sys
from typing import Callable


def _iter_extra_paths(extra_path: str | None) -> list[str]:
    if not extra_path:
        return []
    raw = str(extra_path).strip()
    if not raw:
        return []
    if os.pathsep != ";":
        raw = raw.replace(os.pathsep, ";")
    return [part.strip() for part in raw.split(";") if part.strip()]


def _load_callable_from_str(dotted: str, extra_path: str | None = None) -> Callable:
    for p in _iter_extra_paths(extra_path):
        if p not in sys.path:
            sys.path.append(p)
    if "." not in dotted:
        raise ValueError(f"Invalid callable path '{dotted}' (expected module.attr).")
    mod_name, attr = dotted.rsplit(".", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, attr, None)
    if not callable(fn):
        raise ValueError(f"Callable '{dotted}' is not callable.")
    return fn
