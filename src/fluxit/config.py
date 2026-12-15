from __future__ import annotations

import configparser
import copy
import dataclasses
import fnmatch
import logging
import os
import pathlib
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Optional, Any, Iterable

from fluxit.refusal import SettingRefusal

logger = logging.getLogger("fluxit")


@dataclass(frozen=True)
class SysCfg:
    input_dir: pathlib.Path
    output_path: pathlib.Path
    output_format: str = "parquet"
    glob_pattern: str = "*"

    slot_seconds: int = 1800
    # No default: a guessed timezone silently shifts every slot, and it
    # would have to be wrong by a whole hour to look wrong. Resolution
    # is timeline._resolve_utc_offset, which raises when it cannot
    # determine an offset -- a default here fed it a fabricated one.
    input_timezone: str | None = None

    store_dir: Optional[pathlib.Path] = None

    num_workers: int = max(os.cpu_count() - 1, 1)
    max_retries: int = 3
    checkpoint_path: Optional[pathlib.Path] = None
    cfg: Optional[dict] = None
    # Every entry of ``io.raw_data_dir``, each a folder or a single file;
    # ``input_dir`` is the first. Empty means ``(input_dir,)``.
    input_sources: tuple = ()

    @property
    def sources(self) -> tuple:
        """The raw sources, in the order ``io.raw_data_dir`` lists them."""
        return tuple(self.input_sources) or (self.input_dir,)


def raw_data_entries(value: Any) -> list[str]:
    """The entries of ``io.raw_data_dir``: one per line.

    One line is one entry, exactly as the key always read; several sources
    are written as the INI's continuation lines, one path per line::

        raw_data_dir = D:/site/2021
                       E:/archive/2020

    A line, not a separator character, because a comma or a semicolon is a
    legal character in a path, and a repeated key is refused by the INI
    reader for every key of the file.
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        lines = [str(v) for v in value]
    else:
        lines = str(value).splitlines()
    return [ln.strip() for ln in lines if ln.strip()]


class CfgNode:
    def __init__(self, data: dict):
        self._data = data

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        data = object.__getattribute__(self, "__dict__").get("_data")
        if not isinstance(data, dict):
            return None
        if name == "value":
            return data.get("_value")
        if name in data and name != "_value":
            val = data[name]
            return CfgNode(val) if isinstance(val, dict) else val
        return None

    def get(self, key: str, default: Any = None) -> Any:
        if key == "value":
            return self._data.get("_value", default)
        return self._data.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def items(self) -> Iterable:
        return self._data.items()

    def __bool__(self) -> bool:
        return bool(self._data.get("_value"))

    def __str__(self) -> str:
        val = self._data.get("_value")
        return "" if val is None else str(val)


class Cfg:
    def __init__(self, flat: dict, tree: dict):
        self._flat = flat
        self._tree = tree

    @property
    def flat(self) -> dict:
        return self._flat

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        tree = object.__getattribute__(self, "__dict__").get("_tree")
        if isinstance(tree, dict) and name in tree:
            val = tree[name]
            return CfgNode(val) if isinstance(val, dict) else val
        return None

    def get(self, key: str, default: Any = None) -> Any:
        if "." in key:
            return self._flat.get(key, default)
        if key in self._tree:
            val = self._tree[key]
            return CfgNode(val) if isinstance(val, dict) else val
        return self._flat.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self._flat[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._flat[key] = value
        _set_tree_value(self._tree, key, value)

    def items(self) -> Iterable:
        return self._flat.items()

    def copy_with(self, **extras: Any) -> "Cfg":
        """Return a shallow copy of this Cfg with extra flat-only keys merged.

        The returned Cfg has its own ``_flat`` dict (so mutations to the copy
        don't leak back to the parent), but shares ``_tree`` with the parent.
        Used at ProcessPoolExecutor submit sites where per-task state must be
        attached to cfg without races against the executor's queue thread.
        """
        new_flat = dict(self._flat)
        new_flat.update(extras)
        return Cfg(new_flat, self._tree)

    def copy(self) -> "Cfg":
        """An independent copy: its own flat dict and its own tree, so that
        a key set on it leaves this one as it was.

        ``copy.copy`` does not give that: it copies the object and shares
        both dicts, so a key set on the "copy" lands in the original. The
        reduction's recipe overrides reached the run's own settings that
        way whenever the reduction ran in the main process (one worker, or
        one stale slot), and the ``process`` that ``run`` chains next ran
        the raw phase under the recipe's choices instead of the user's.
        """
        return Cfg(dict(self._flat), copy.deepcopy(self._tree))


def _parse_log_level(level_raw: Optional[str]) -> int:
    """
    Map user-friendly level strings to logging constants.
    Accepts dev/debug vs prod/deploy aliases.
    """
    if not level_raw:
        return logging.INFO
    lvl = str(level_raw).strip().upper()
    if lvl in {"DEV", "DEBUG"}:
        return logging.DEBUG
    if lvl in {"PROD", "PRODUCTION", "DEPLOY", "INFO"}:
        return logging.INFO
    if lvl in {"WARN", "WARNING"}:
        return logging.WARNING
    if lvl == "ERROR":
        return logging.ERROR
    if lvl == "CRITICAL":
        return logging.CRITICAL
    return logging.INFO


def _configure_log_level(level: int) -> None:
    """Ensure both root and fluxit loggers use the chosen level."""
    logging.getLogger().setLevel(level)
    logging.getLogger("fluxit").setLevel(level)


def load_project_settings(filepath: str) -> Dict[str, Any]:
    config = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(";", "#"))
    config.optionxform = lambda option: option
    read = config.read(filepath)
    if not read:
        raise FileNotFoundError(f"Project settings INI not found: {filepath}")
    cfg: Dict[str, Any] = {}
    for section in config.sections():
        for key, value in config.items(section):
            cfg[f"{section}.{key}"] = value
    return cfg


def load_config_types(path: str | None, ini_base_dir: pathlib.Path) -> dict:
    if not path:
        return {}
    p = _resolve_path(ini_base_dir, path)
    if p is None or not p.exists():
        raise FileNotFoundError(p)
    cfgp = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(";", "#"))
    cfgp.optionxform = str
    read = cfgp.read(p)
    if not read:
        raise FileNotFoundError(p)
    out = {}
    for sec in cfgp.sections():
        out[sec] = dict(cfgp.items(sec))
    return out


def _default_config_types_path() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent / "config_types.ini"


#: The tokens a ``(bool)`` configuration key accepts, either way. Every
#: reader of such a key goes through :func:`flag_on`; a module that keeps
#: its own set is how ``1``, ``yes`` and ``on`` came to be false in five
#: places and true everywhere else (2026-10-19).
TRUE_TOKENS = frozenset({"1", "true", "yes", "y", "on"})
FALSE_TOKENS = frozenset({"0", "false", "no", "n", "off"})

#: The method words that switch a step off, lower-cased and stripped. One set
#: for every reader of a method key -- the run's step gates, the output
#: schema, the spectral correction and its FLUXNET columns -- so that no
#: value is off in one place and an unknown method in another (fluxit-162).
STEP_OFF = frozenset({"", "none", "off", "skip", "false", "0", "no"})

#: What a step does when it raises and its ``<step>.failure_policy`` is
#: unset: the half-hour fails. (Random uncertainty keeps its own, ``warn``.)
DEFAULT_FAILURE_POLICY = "fail"

#: ``biomet.use_for_td`` unset: the biomet TA, PA and RH are used for the
#: thermodynamics when there are any.
DEFAULT_USE_BIOMET_FOR_TD = True

#: ``metadata.validation`` unset: a metadata error stops the run.
DEFAULT_METADATA_VALIDATION = "strict"


def flag_on(value: Any, default: bool = False) -> bool:
    """The one reader of a ``(bool)`` configuration key.

    The INI reader leaves every value a string, so ``bool(value)`` is wrong
    (``bool("false")`` is True) and the typed keys of ``config_types.ini``
    arrive as Python booleans; both forms are read here. ``None`` and an
    empty value are ``default``; any other token outside :data:`TRUE_TOKENS`
    is off.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if not s:
        return default
    return s in TRUE_TOKENS


#: Keys a project may still carry that no code reads, with what applies
#: instead. The loader warns once, by name, and goes on: an INI the UI wrote
#: yesterday must still run, and a refusal would turn a stale line into a
#: failed run. The reference INI and CONFIG.md no longer name them.
UNREAD_KEYS: dict[str, str] = {
    "raw.filter_diagnostic_flags.columns":
        "the diagnostic columns and their bitmask come from the instrument "
        "model's diag_rule in instruments.ini, overridable per VID",
    "raw.despike_raw_data.vickers97.sample_hz":
        "the sampling frequency is the slot's, from the metadata",
    "raw.qc_level":
        "the QC battery is chosen by raw.run_qc_tests",
    "flux_computation.correct_spectral_attenuations.cospectral_model":
        "moncrieff97's cospectral model is Kaimal's",
    "flux_computation.correct_spectral_attenuations.in_situ.ibrom_degradation_tf":
        "the degraded covariances always use the amplitude transfer function",
    "output.extra_metrics":
        "every column fluxit.extra_metrics lists is written under every output "
        "profile whenever the run has it (fluxit-226)",
}

#: When a key of :data:`UNREAD_KEYS` lost its reader, where that is not the
#: 2026-08-20 the first ones share.
UNREAD_SINCE: dict[str, str] = {
    "output.extra_metrics": "2026-11-22",
}


def warn_unread_keys(flat: dict) -> list[str]:
    """Warn once, by name, for every key of :data:`UNREAD_KEYS` the project
    sets, and return those keys. Nothing is removed and nothing refused."""
    found = [k for k in UNREAD_KEYS if k in (flat or {})]
    for k in found:
        section, _, key = k.rpartition(".")
        if k in UNREAD_SINCE:
            logger.warning(
                "[%s] %s = %s is set but not read (no reader since %s): %s. "
                "Remove the key from the project.",
                section, key, flat[k], UNREAD_SINCE[k], UNREAD_KEYS[k])
            continue
        logger.warning(
            "[%s] %s = %s is set but not read (no reader since 2026-08-20 at the "
            "latest): %s. Remove the key from the project.",
            section, key, flat[k], UNREAD_KEYS[k])
    return found


def _cast_bool(val: Any) -> Any:
    if isinstance(val, bool):
        return val
    if val is None:
        return val
    s = str(val).strip().lower()
    if s in TRUE_TOKENS:
        return True
    if s in FALSE_TOKENS:
        return False
    return val


def _cast_value(val: Any, type_name: str) -> Any:
    if val is None:
        return val
    t = str(type_name).strip().lower()
    try:
        if t in {"str", "string", "text"}:
            return str(val)
        if t in {"int", "integer"}:
            return int(val)
        if t in {"float", "double"}:
            return float(val)
        if t in {"bool", "boolean"}:
            return _cast_bool(val)
    except Exception:
        return val
    return val


def _lookup_type(types_map: dict, section: str, key: str) -> str | None:
    if section in types_map and key in types_map[section]:
        return types_map[section][key]
    for sec_pat, keys in (types_map or {}).items():
        if sec_pat == section:
            continue
        if fnmatch.fnmatchcase(section, sec_pat) and key in keys:
            return keys[key]
    return None


def _apply_types(flat: dict, types_map: dict) -> dict:
    if not types_map:
        return flat
    out = {}
    for k, v in (flat or {}).items():
        if "." not in k:
            out[k] = v
            continue
        sec, key = k.rsplit(".", 1)
        t = _lookup_type(types_map, sec, key)
        out[k] = _cast_value(v, t) if t else v
    return out


def _set_tree_value(tree: dict, key: str, value: Any) -> None:
    if "." not in key:
        tree[key] = value
        return
    parts = key.split(".")
    cur = tree
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {"_value": nxt} if nxt is not None else {}
            cur[part] = nxt
        cur = nxt
    leaf = parts[-1]
    if leaf in cur and isinstance(cur[leaf], dict):
        cur[leaf]["_value"] = value
    else:
        cur[leaf] = value


def _ensure_node(tree: dict, parts: list[str]) -> dict:
    cur = tree
    for part in parts:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {"_value": nxt} if nxt is not None else {}
            cur[part] = nxt
        cur = nxt
    return cur


def _build_tree(flat: dict) -> dict:
    tree: dict = {}
    for k, v in (flat or {}).items():
        _set_tree_value(tree, k, v)
    return tree


def normalize_cfg(cfg_flat: dict, ini_path: str) -> Cfg:
    base_dir = pathlib.Path(ini_path).resolve().parent
    types_path = cfg_flat.get("config.types_file")
    if not types_path:
        default = _default_config_types_path()
        if default.exists():
            types_path = str(default)
    types_map = load_config_types(types_path, base_dir) if types_path else {}
    typed_flat = _apply_types(cfg_flat, types_map)
    tree = _build_tree(typed_flat)
    raw = _ensure_node(tree, ["raw"])
    for sec in ("filter_wind_direction", "correct_anemometer_tilt",
                "despike_raw_data", "interpolate_gaps", "detrend_raw_data",
                "compensate_timelag", "filter_physical_thresholds",
                "run_qc_tests", "adjust_anemometer_coordinates", "stats"):
        _ensure_node(raw, [sec])
    despike = _ensure_node(raw, ["despike_raw_data"])
    _ensure_node(despike, ["vickers97"])
    _ensure_node(despike, ["mauder13"])
    _ensure_node(despike, ["vitale21"])
    _ensure_node(despike, ["lim"])
    return Cfg(typed_flat, tree)


def load_global_metadata(filepath: str) -> Dict[str, Any]:
    config = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(";", "#"))
    config.optionxform = lambda option: option
    read = config.read(filepath)
    if not read:
        raise FileNotFoundError(f"Global metadata INI not found: {filepath}")
    md: Dict[str, Any] = {}
    for section in config.sections():
        for key, value in config.items(section):
            md[f"{section}.{key}"] = value
    return md


def dataclasses_replace(syscfg: SysCfg, **changes) -> SysCfg:
    # Use dataclasses.replace to avoid deep-copying nested config objects.
    return dataclasses.replace(syscfg, **changes)


def _resolve_path(base_dir: pathlib.Path, p: str | None) -> pathlib.Path | None:
    if not p:
        return None
    pth = pathlib.Path(p)
    return pth if pth.is_absolute() else (base_dir / pth)


def _resolve_path_cfg(base_dir: pathlib.Path, p: str | None) -> pathlib.Path | None:
    if not p:
        return None
    pth = pathlib.Path(p)
    return (pth if pth.is_absolute() else (base_dir / pth)).resolve()


def project_dir(cfg) -> pathlib.Path | None:
    """The folder of the project INI a run was started from, or None when
    the configuration did not come from a file (a bare dict in a test)."""
    ini = cfg.get("__ini_path__") if hasattr(cfg, "get") else None
    return pathlib.Path(str(ini)).resolve().parent if ini else None


_PATH_RULE_SAID: set[str] = set()


def resolve_cfg_path(cfg, key: str, default: str | None = None) -> pathlib.Path | None:
    """A path-valued key, resolved by the one rule (DESIGN.md D13).

    A relative path is relative to the folder of the project INI, whichever
    key names it; an absolute path is taken as it is. A path that does not
    exist there but does relative to the working directory is used, with one
    warning per key naming the rule, so a project written when these keys
    resolved against the working directory keeps running. Without a known
    INI the path is returned as written, relative to the working directory
    as before. ``None`` when neither
    the key nor ``default`` gives a path.
    """
    raw = cfg.get(key)
    if raw is None or not str(raw).strip():
        raw = default
    if raw is None or not str(raw).strip():
        return None
    p = pathlib.Path(str(raw).strip()).expanduser()
    if p.is_absolute():
        return p
    base = project_dir(cfg)
    if base is None:
        return p
    at_ini = (base / p).resolve()
    at_cwd = p.resolve()
    if at_ini != at_cwd and not at_ini.exists() and at_cwd.exists():
        if key not in _PATH_RULE_SAID:
            _PATH_RULE_SAID.add(key)
            logger.warning(
                "%s = %s: a relative path resolves against the project INI's folder "
                "(%s); it exists only at the working directory, so %s is used -- "
                "make it absolute, or move it beside the project.",
                key, raw, base, at_cwd)
        return at_cwd
    return at_ini


def _cfg_int(cfg: dict, key: str, default: int) -> int:
    try:
        return int(cfg.get(key, default))
    except Exception:
        return default


def _slot_minutes(cfg: dict) -> int:
    """``[time] slot_minutes``: the flux averaging period, a processing choice.

    Any whole number of the store's chunks that tiles the day -- the store
    holds the high-frequency data in 5-minute chunks whatever the raw files
    lasted, and a slot is a read of whole chunks. So: a multiple of 5 that
    divides 1440. It is not the duration of the raw files; that is
    ``[Site] file_duration`` in the metadata.
    """
    from fluxit.store import CHUNK_SECONDS
    raw = cfg.get("time.slot_minutes")
    if raw is None or str(raw).strip() == "":
        from fluxit.store import DEFAULT_SLOT_SECONDS
        return DEFAULT_SLOT_SECONDS // 60
    try:
        minutes = int(str(raw).strip())
    except ValueError:
        raise ValueError(
            f"[time] slot_minutes = {raw!r} is not a whole number of minutes.") from None
    chunk = CHUNK_SECONDS // 60
    if minutes <= 0 or minutes % chunk or 1440 % minutes:
        raise ValueError(
            f"[time] slot_minutes = {minutes} cannot be served: the flux averaging "
            f"period must be a multiple of {chunk} minutes that divides the day "
            "(5, 10, 15, 20, 30, 60, 120, ...).")
    return minutes


def _refuse_window_minutes(cfg: dict) -> None:
    """``time.window_minutes`` was removed; a project that still sets it stops.

    The key promised a flux averaging period other than the stored slot's and
    never delivered one: it ran, exited 0 and was wrong
    (docs/evidence/2026-09-21-flux-window-support.md). Ignoring it instead
    would hand someone who asked for 15 minutes half-hourly fluxes in silence.
    """
    raw = cfg.get("time.window_minutes")
    if raw is not None and str(raw).strip() != "":
        raise ValueError(
            f"[time] window_minutes = {raw} is no longer a setting: the flux "
            "averaging period is slot_minutes. "
            "Remove the key.")


def _max_supported_workers() -> int:
    logical_cpus = os.cpu_count() or 1
    # concurrent.futures.ProcessPoolExecutor has a hard limit on Windows.
    if sys.platform.startswith("win"):
        return min(logical_cpus, 61)
    return logical_cpus


def build_syscfg_from_cfg(cfg: dict, ini_path: str) -> SysCfg:
    # First: the drift's anchors and interpolation are station metadata now
    # (fluxit-121), and a project still setting them stops whatever else it
    # holds.
    from fluxit.steps.raw.correct_concentration_drift import refuse_retired_drift_keys
    refuse_retired_drift_keys(cfg)

    base = pathlib.Path(ini_path).resolve().parent

    entries = raw_data_entries(cfg.get("io.raw_data_dir"))
    sources = tuple(_resolve_path_cfg(base, e) for e in entries)
    missing = [s for s in sources if not s.exists()]
    if not sources or (len(sources) == 1 and missing):
        logger.error("Invalid or missing [io].raw_data_dir: %s", cfg.get("io.raw_data_dir"))
        raise SettingRefusal("Missing or invalid [io].raw_data_dir in INI.")
    if missing:
        logger.error("Invalid [io].raw_data_dir entries: %s",
                     ", ".join(str(s) for s in missing))
        raise SettingRefusal(
            f"[io].raw_data_dir lists {len(sources)} sources and "
            f"{len(missing)} of them do not exist: "
            + ", ".join(str(s) for s in missing))
    input_dir = sources[0]
    if len(sources) == 1:
        logger.info("Input directory resolved to: %s", input_dir)
    else:
        logger.info("Input sources resolved to: %s",
                    ", ".join(str(s) for s in sources))

    # Store directory (default: {raw_data_dir}.fluxit). Several sources have
    # no such default: which of them would name it is a guess, and a guess
    # that moves when the list is reordered starts an empty store elsewhere.
    store_dir_raw = cfg.get("io.store_dir")
    if store_dir_raw:
        store_dir = _resolve_path_cfg(base, store_dir_raw)
    elif len(sources) > 1:
        raise SettingRefusal(
            f"[io].raw_data_dir lists {len(sources)} sources and [io].store_dir "
            "is not set. With one source the store defaults to "
            "{raw_data_dir}.fluxit; with several it has no default. Set "
            "[io].store_dir -- to keep the store a single-source run of this "
            f"project used, store_dir = {input_dir.parent / (input_dir.name + '.fluxit')}")
    else:
        store_dir = input_dir.parent / f"{input_dir.name}.fluxit"

    output_dir = _resolve_path_cfg(base, cfg.get("io.output_dir"))
    if output_dir is None:
        logger.error("Missing [io].output_dir in INI.")
        raise SettingRefusal("Missing [io].output_dir in INI.")
    from fluxit import path_limit
    path_limit.check(output_dir, "its output folder", folder=True,
                     shorten="the output folder ([io] output_dir)")
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output directory confirmed at: %s", output_dir)

    pattern = str(cfg.get("output.dynamic_filename_pattern", "fluxit__${id}__output.csv"))
    project_id = str(cfg.get("project.id", "PROJECT"))
    filename = pattern.replace("${id}", project_id)

    def _expand_now(match):
        fmt = match.group(1) if match.group(1) else "%Y%m%dT%H%M%SZ"
        try:
            return datetime.now(timezone.utc).strftime(fmt)
        except Exception:
            return "INVALIDDATE"

    filename = re.sub(r"\$\{now:([^}]+)\}", _expand_now, filename)
    filename = re.sub(
        r"\$\{now\}",
        lambda m: _expand_now(re.match(r"\$\{now:(.*)\}", "${now:%Y%m%dT%H%M%SZ}")),
        filename,
    )
    logger.info("Dynamic output filename pattern expanded to: %s", filename)
    output_path = output_dir / filename
    logger.info("Final output path: %s", output_path)

    output_format = "parquet" if str(output_path).lower().endswith(".parquet") \
        else "csv" if str(output_path).lower().endswith(".csv") else "parquet"
    logger.info("Output format inferred as: %s", output_format)

    slot_minutes = _slot_minutes(cfg)
    input_timezone = cfg.get("time.input_timezone") or None

    default_workers = max((os.cpu_count() or 1) - 1, 1)
    requested_workers = _cfg_int(cfg, "runtime.num_workers", default_workers)
    max_workers = _max_supported_workers()
    if requested_workers < 1:
        logger.warning("Invalid [runtime].num_workers=%d; using 1.", requested_workers)
        num_workers = 1
    elif requested_workers > max_workers:
        logger.warning(
            "[runtime].num_workers=%d exceeds this machine limit (%d); using %d.",
            requested_workers,
            max_workers,
            max_workers,
        )
        num_workers = max_workers
    else:
        num_workers = requested_workers
    retries = _cfg_int(cfg, "runtime.retries", 3)

    file_template = cfg.get("project.file_name_template")
    tmpl_suffix = pathlib.Path(file_template).suffix if file_template else ""
    glob_pattern = f"*{tmpl_suffix}" if tmpl_suffix else "*"

    _refuse_window_minutes(cfg)

    return SysCfg(
        input_dir=input_dir,
        output_path=output_path,
        output_format=output_format,
        glob_pattern=glob_pattern,
        slot_seconds=slot_minutes * 60,
        input_timezone=input_timezone,
        store_dir=store_dir,
        num_workers=num_workers,
        max_retries=retries,
        checkpoint_path=None,
        cfg=cfg,
        input_sources=sources,
    )
