"""The statistics reuse cache's identity: what makes a cached raw-phase
statistic the statistic this run would compute.

Two levels, as the store's own discipline has them (DESIGN.md, D12):

* the **cache identity**, constant across the slots of a run and naming the
  cache folder: the raw pipeline's version (``RAW_PIPELINE_VERSION``, bumped
  when a raw step changes behaviour under unchanged settings), the resolved
  settings the raw phase reads (``raw.*``, ``time.slot_minutes``,
  ``units.*``, ``plugins.*``, ``biomet.*``, ``variables.*``, the
  random uncertainty's ``flux_computation.random_uncertainty`` and its
  sub-keys, the drift correction's two keys), the species registry as parsed
  and the instrument registry as parsed;
* the **slot fingerprint**, one per entry: the identity, what the slot's data
  is (a store slot's reduction fingerprint, a raw file's hash), the
  slot's resolved metadata and, where the raw phase reads them, its day
  verdicts and the content of the time-lag and planar-fit assessments it
  applies (fluxit-181).

Compatibility is equality: an entry is reused when its fingerprint equals
the one this run computes for the slot, and nothing else is compared. A
cache lives in one folder per identity, ``<root>/<identity>/``, with an
``identity.json`` holding the parts in the clear so a mismatch can be
explained; the root is ``<store>/ec/cache`` for a run from a store (always:
``reuse.prior_results_folder`` names nothing there since fluxit-122) and
``<output_dir>/reuse_cache`` for a run from raw files, or the folder
``reuse.prior_results_folder`` names. Until 2026-10-19 validity was the
equality of six settings groups plus the per-slot data identity, which no
change of the raw code, of ``instruments.ini`` or, on the raw-file pathway,
of the metadata's content could invalidate.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pathlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from fluxit import atomic
from fluxit.config import flag_on, resolve_cfg_path
from fluxit.steps.raw.pipeline import RAW_PIPELINE_VERSION

logger = logging.getLogger("fluxit")

#: The settings the raw phase reads: every key under these prefixes, as the
#: project resolves it, is part of the identity. A key absent from the project
#: is a default, and a default that changes in code is a RAW_PIPELINE_VERSION
#: bump, which is how the two stay complete together.
#: ``variables.`` is what the pipeline leaves out (fluxit.leave_out): a
#: left-out column is not in the frame the statistics are made from.
#: ``flux_computation.random_uncertainty.`` is the random-uncertainty step's
#: sub-keys (its_method, tlag_max_sec, failure_policy): the step is a raw
#: step (``steps.raw.pipeline``), so its estimates are in the cached entry.
IDENTITY_PREFIXES: tuple[str, ...] = ("raw.", "units.", "plugins.", "biomet.", "variables.",
                                      "flux_computation.random_uncertainty.")
#: The keys outside those prefixes: the slot length, the drift correction's
#: ambient-TA check (task 081), read by the raw phase, and the random
#: uncertainty's method. Without it, a run that turned the step on reused
#: every slot of a run without it and wrote -9999 in every *_RANDUNC_HF
#: (fluxit-258).
IDENTITY_KEYS: tuple[str, ...] = ("time.slot_minutes",
                                  "onboarding.air_temperature_tolerance",
                                  "flux_computation.air_temperature_sonic_fallback",
                                  "flux_computation.random_uncertainty")

#: ``reuse.enabled`` unset: a run reads the cache (fluxit-216). Every run
#: writes it, and an entry is reused only when its fingerprint equals the one
#: this run computes, so reading it can only give the statistics the run
#: would compute; ``reuse.enabled = false`` recomputes every slot.
DEFAULT_ENABLED = True

#: Cache entries written with an identity carry this version; anything lower
#: (the per-slot-identity caches of 2026-10-07, the older ones) is refused.
CACHE_VERSION = 6        # 6: the entry records the row's units and file (fluxit-216)
IDENTITY_FILE = "identity.json"


@dataclass(frozen=True)
class CacheIdentity:
    hex: str
    parts: dict

    def folder(self, root: pathlib.Path) -> pathlib.Path:
        return pathlib.Path(root) / self.hex


def _settings_of(cfg: Any) -> dict[str, str]:
    flat = getattr(cfg, "flat", None)
    if flat is None:
        flat = dict(cfg or {})
    out: dict[str, str] = {}
    for k, v in flat.items():
        k = str(k)
        if k.startswith(IDENTITY_PREFIXES) or k in IDENTITY_KEYS:
            if v is None or str(v).strip() == "":
                continue
            out[k] = str(v)
    return dict(sorted(out.items()))


def cache_identity(cfg: Any) -> CacheIdentity:
    """The identity of the cache this configuration would write or read."""
    from fluxit.instruments import registry_signature
    from fluxit.reduce import _species_registry_signature

    parts = {
        "raw_pipeline_version": int(RAW_PIPELINE_VERSION),
        "settings": _settings_of(cfg),
        "species_registry": _species_registry_signature(),
        "instrument_registry": registry_signature(),
    }
    body = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return CacheIdentity(hashlib.sha1(body.encode("utf-8")).hexdigest()[:16], parts)


def metadata_signature(md_flat: Mapping[str, Any]) -> str:
    """One comparable string for a slot's resolved metadata: every key the
    pair declares, none of the run's own ``_`` keys."""
    items = sorted((str(k), str(v)) for k, v in (md_flat or {}).items()
                   if not str(k).startswith("_"))
    body = "\x1e".join(f"{k}={v}" for k, v in items)
    return hashlib.sha1(body.encode("utf-8", "replace")).hexdigest()[:16]


def slot_fingerprint(identity_hex: str, source_identity: str | None,
                     md_signature: str | None) -> str | None:
    """What an entry is reused on; None when the slot's data has no identity
    (a raw file that could not be hashed), which no entry ever matches."""
    if not source_identity:
        return None
    body = "\x1f".join((identity_hex, source_identity, md_signature or ""))
    return hashlib.sha1(body.encode("utf-8")).hexdigest()


def with_day_verdicts(fingerprint: str | None, verdicts: Mapping[str, Any] | None) -> str | None:
    """A slot fingerprint that also carries the slot's day verdicts
    (``plausibility.SLOT_AIR_CHECKS``), for a raw phase that reads them:
    the drift correction's ambient TA follows the day's verdict (task 086),
    so an entry made under one verdict is not the statistic another would
    give. Unchanged without verdicts, so a run without them keeps its
    entries."""
    if not fingerprint or not verdicts:
        return fingerprint
    body = fingerprint + "\x1f" + json.dumps(verdicts, sort_keys=True, default=str)
    return hashlib.sha1(body.encode("utf-8")).hexdigest()


def assessments_signature(files: Mapping[str, Any]) -> str:
    """The content of the assessments a run's raw phase reads, as one
    string: per kind (``timelag``, ``planar_fit``), the sha-256 (16 hex) of
    the file the step reads -- the digest ``timelag_io.
    pipeline_timelag_signature`` takes of the time-lag one -- or
    ``missing`` when it cannot be read. Empty when the raw phase reads none.

    The settings in the cache identity name an assessment, never its
    content, and a run fits or picks its own object by name (fluxit-170,
    178): a refitted assessment under the same name changed nothing the
    identity sees, while every lag or rotation the raw phase applied came
    from it (fluxit-181)."""
    parts = []
    for kind in sorted(files):
        path = files[kind]
        try:
            digest = hashlib.sha256(pathlib.Path(str(path)).read_bytes()).hexdigest()[:16]
        except (OSError, TypeError, ValueError):
            digest = "missing"
        parts.append(f"{kind}={digest}")
    return ";".join(parts)


def with_assessments(fingerprint: str | None, signature: str | None) -> str | None:
    """A slot fingerprint that also carries the content of the assessments
    the raw phase reads (:func:`assessments_signature`), so an entry made
    under one time-lag or planar-fit assessment is not reused under
    another. Unchanged when the raw phase reads none."""
    if not fingerprint or not signature:
        return fingerprint
    body = fingerprint + "\x1f" + "assessments:" + signature
    return hashlib.sha1(body.encode("utf-8")).hexdigest()


def write_root(cfg: Any, store_dir: pathlib.Path | None) -> pathlib.Path:
    """Where this run writes its cache: the store's ``ec/cache``, else
    ``reuse_cache`` beside the output. One folder per identity under it."""
    if store_dir is not None:
        return pathlib.Path(store_dir) / "ec" / "cache"
    return pathlib.Path(cfg["_output_dir"]) / "reuse_cache"


def read_root(cfg: Any, store_dir: pathlib.Path | None) -> pathlib.Path | None:
    """Where this run looks for a cache, or None when it does not.

    A run from a store reads the store's ``ec/cache``, where every run of
    the store writes, whenever reuse is on (``reuse.enabled``, on unless the
    project says false, or a ``reuse.prior_results_folder`` left from before
    fluxit-122, which then names nothing: :func:`ignored_prior_folder`). A
    run from raw files writes beside its own output, so a run into a new
    output folder reads another's only through ``reuse.prior_results_folder``
    (a cache root, or a prior run's output folder); else, under
    ``reuse.enabled``, the root it writes to."""
    folder = resolve_cfg_path(cfg, "reuse.prior_results_folder")
    enabled = flag_on(cfg.get("reuse.enabled"), DEFAULT_ENABLED)
    if store_dir is not None:
        if folder is not None or enabled:
            return write_root(cfg, store_dir)
        return None
    if folder is not None:
        return folder.resolve()
    if enabled:
        return write_root(cfg, store_dir)
    return None


def ignored_prior_folder(cfg: Any, store_dir: pathlib.Path | None) -> pathlib.Path | None:
    """The ``reuse.prior_results_folder`` a run from a store does not read
    (its cache is the store's, :func:`read_root`), for the log; None for a
    run from raw files or without the key."""
    if store_dir is None:
        return None
    folder = resolve_cfg_path(cfg, "reuse.prior_results_folder")
    return folder.resolve() if folder is not None else None


@dataclass(frozen=True)
class ReuseStatus:
    """What the store's cache holds for a run of one project
    (``assess_api.reuse_status``): ``reusable`` of the ``total`` slots of
    the project's period that hold data have an entry the run would reuse;
    ``enabled`` is whether the run reads the cache at all
    (``reuse.enabled``); ``reason`` says in words why none is reusable
    (``""`` when some are); ``identity`` and ``cache_dir`` are the
    project's cache identity and its folder, ``<store>/ec/cache/<identity>``."""
    identity: str
    cache_dir: str
    reusable: int
    total: int
    enabled: bool
    reason: str


def write_identity_file(folder: pathlib.Path, identity: CacheIdentity) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / IDENTITY_FILE
    if path.exists():
        return
    atomic.write_text(path, json.dumps({"identity": identity.hex, **identity.parts},
                                       indent=2, sort_keys=True))


def read_identity_file(folder: pathlib.Path) -> dict | None:
    path = pathlib.Path(folder) / IDENTITY_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def explain_mismatch(mine: CacheIdentity, theirs: dict | None) -> str:
    """Which parts of another cache's identity differ from this run's."""
    if not theirs:
        return "its identity file is missing or unreadable"
    diffs = []
    for key in ("raw_pipeline_version", "species_registry", "instrument_registry"):
        if theirs.get(key) != mine.parts[key]:
            diffs.append(f"{key} {theirs.get(key)!r} vs {mine.parts[key]!r}")
    a, b = dict(theirs.get("settings") or {}), mine.parts["settings"]
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            diffs.append(f"{k} {a.get(k)!r} vs {b.get(k)!r}")
    return "; ".join(diffs) if diffs else "no part differs"


def candidate_folders(root: pathlib.Path, identity: CacheIdentity) -> list[pathlib.Path]:
    """Where a cache of this identity may sit under ``root``: the root itself
    laid out by identity, or a prior run's output folder (its ``reuse_cache``
    laid out by identity)."""
    root = pathlib.Path(root)
    return [identity.folder(root), identity.folder(root / "reuse_cache")]


def is_legacy_cache(root: pathlib.Path) -> bool:
    """A cache written before the identity: ``reuse__*.json`` entries straight
    under ``reuse_cache`` (or under ``root``), with no identity folder."""
    root = pathlib.Path(root)
    for folder in (root / "reuse_cache", root):
        if folder.is_dir() and any(folder.glob("reuse__*__*.json")):
            return True
    return False


def other_identities(root: pathlib.Path, identity: CacheIdentity) -> list[dict]:
    """The identity files of the other caches under ``root``, for the log."""
    out = []
    root = pathlib.Path(root)
    for base in (root, root / "reuse_cache"):
        if not base.is_dir():
            continue
        for d in sorted(p for p in base.iterdir() if p.is_dir() and p.name != identity.hex):
            info = read_identity_file(d)
            if info:
                out.append(info)
    return out


__all__ = [
    "CACHE_VERSION",
    "IDENTITY_FILE",
    "CacheIdentity",
    "ReuseStatus",
    "assessments_signature",
    "cache_identity",
    "candidate_folders",
    "explain_mismatch",
    "ignored_prior_folder",
    "is_legacy_cache",
    "metadata_signature",
    "other_identities",
    "read_identity_file",
    "read_root",
    "slot_fingerprint",
    "with_assessments",
    "write_identity_file",
    "write_root",
]
