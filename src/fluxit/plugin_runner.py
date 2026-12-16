"""
Lightweight plugin loader/runner for Python hooks.

Contract: callable(cfg, md, payload, res) -> (cfg, md, payload, res)
"""

import importlib
import sys
from typing import Callable, Iterable

from fluxit.config import flag_on
from fluxit.utils import _iter_extra_paths


def _extend_sys_path(extra: str | None) -> None:
    for p in _iter_extra_paths(extra):
        if p and p not in sys.path:
            sys.path.append(p)


def _load_callable(dotted: str) -> Callable:
    if "." not in dotted:
        raise ValueError(f"Invalid plugin path (expected module.attr): {dotted}")
    mod_name, attr = dotted.rsplit(".", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, attr, None)
    if not callable(fn):
        raise ValueError(f"Plugin '{dotted}' is not callable.")
    return fn


def run_python_plugins(group_key: str, cfg: dict, md: dict, payload, res: dict):
    """
    Execute python plugins for a given group_key.
    Config keys:
        plugins.python.<group_key> = comma-separated dotted paths or step names
        plugins.python.<group_key>.extra_path = optional extra sys.path entries
            separated by ';' and/or the platform path separator
        plugins.python.<group_key>.failure_policy = fail|skip|warn (default fail)
        plugins.python.step.<name>.callable = module.func (when using step names)
        plugins.python.step.<name>.enabled = true|false (default true)
    """
    plugins_raw = cfg.get(f"plugins.python.{group_key}")
    if not plugins_raw:
        return cfg, md, payload, res

    failure_policy = str(cfg.get(f"plugins.python.{group_key}.failure_policy", "fail")).lower()
    extra_path = cfg.get(f"plugins.python.{group_key}.extra_path")
    _extend_sys_path(extra_path)

    res = res or {}
    md = md or {}

    plugins: Iterable[str] = [p.strip() for p in str(plugins_raw).split(",") if p.strip()]
    for token in plugins:
        try:
            if "." in token:
                dotted = token
            else:
                step_prefix = f"plugins.python.step.{token}"
                enabled = flag_on(cfg.get(f"{step_prefix}.enabled", "true"))
                if not enabled:
                    continue
                dotted = cfg.get(f"{step_prefix}.callable")
                if not dotted:
                    raise ValueError(f"Missing plugins.python.step.{token}.callable")
            fn = _load_callable(dotted)
            result = fn(cfg, md, payload, res)
            if not isinstance(result, tuple) or len(result) != 4:
                raise ValueError(f"Plugin '{dotted}' must return (cfg, md, payload, res)")
            cfg, md, payload, res = result
        except Exception as e:
            if failure_policy == "skip":
                continue
            if failure_policy == "warn":
                print(f"[plugin warn] {dotted}: {e}")
                continue
            raise
    return cfg, md, payload, res


def run_python_plugins_simple(group_key: str, cfg: dict, md: dict, payload):
    """
    Execute python plugins for a given group_key with a simplified signature.
    Contract: callable(cfg, md, payload) -> (cfg, md, payload)
    """
    plugins_raw = cfg.get(f"plugins.python.{group_key}")
    if not plugins_raw:
        return cfg, md, payload

    failure_policy = str(cfg.get(f"plugins.python.{group_key}.failure_policy", "fail")).lower()
    extra_path = cfg.get(f"plugins.python.{group_key}.extra_path")
    _extend_sys_path(extra_path)

    md = md or {}

    plugins: Iterable[str] = [p.strip() for p in str(plugins_raw).split(",") if p.strip()]
    for token in plugins:
        try:
            if "." in token:
                dotted = token
            else:
                step_prefix = f"plugins.python.step.{token}"
                enabled = flag_on(cfg.get(f"{step_prefix}.enabled", "true"))
                if not enabled:
                    continue
                dotted = cfg.get(f"{step_prefix}.callable")
                if not dotted:
                    raise ValueError(f"Missing plugins.python.step.{token}.callable")
            fn = _load_callable(dotted)
            result = fn(cfg, md, payload)
            if not isinstance(result, tuple) or len(result) != 3:
                raise ValueError(f"Plugin '{dotted}' must return (cfg, md, payload)")
            cfg, md, payload = result
        except Exception as e:
            if failure_policy == "skip":
                continue
            if failure_policy == "warn":
                print(f"[plugin warn] {dotted}: {e}")
                continue
            raise
    return cfg, md, payload
