"""Instrument registry: factory specifications, and the contract that makes a
named model usable.

Ships ``instruments.ini`` with entries for the sonic anemometers, gas
analysers and integrated EC systems FluxIT knows by name. User metadata
fields override the registry values; ``model = custom`` bypasses the
registry; the ``generic_*`` models are registry entries that carry no
figures and exist so a site can name what it has without claiming specs.

**The completeness contract (2026-09-16).** A named model either carries
every value the engine reads for its role, each taken from a vendor
document, or it is not a usable model: the resolver hands over what the
entry has, and the metadata gate (``metadata_validation``) refuses the run
until the metadata declares what the entry lacks. There are no placeholder
values in the registry -- an unknown figure is an empty key, never a zero
or a round number -- so completeness is derived from presence
(:func:`spec_gaps`), and the ``status`` each entry declares is checked
against the derived state by ``tests/test_instrument_registry.py``.

Roles. A sonic role reads ``path_length``, ``hpath_length`` and
``response_time``; a gas role reads ``path_type``, ``path_length``,
``path_width`` and ``response_time`` (plus the optional ``bandwidth`` and
``diag_rule``). An integrated entry carries both under ``sa_`` / ``ga_``
prefixes, and :func:`resolve_sa_specs` / :func:`resolve_ga_specs` project
the prefix for the role asked, so every reader sees the plain names.
Metadata overrides for an integrated instrument use the same prefixes.

Resolution order (per field):
    1. User metadata field (from ``[instrument.X]`` in the metadata INI)
    2. Registry lookup (via ``model``)
    3. Absent -- reported by the validation gate, read as zero by a
       consumer only when validation is off
"""
from __future__ import annotations

import configparser
import dataclasses
import logging
import pathlib
from collections.abc import Iterable
from functools import lru_cache
from typing import Any

logger = logging.getLogger("fluxit")

#: Keys the engine reads for a sonic role, all required for a described entry.
SA_REQUIRED: tuple[str, ...] = ("path_length", "hpath_length", "response_time")
#: Keys the engine reads for a gas role, all required for a described entry.
GA_REQUIRED: tuple[str, ...] = ("path_type", "path_length", "path_width",
                                "response_time")
#: Gas-role keys that are read when present but not required.
GA_OPTIONAL: tuple[str, ...] = ("bandwidth", "diag_rule", "cell_pressure")
#: Sonic-role keys that are read when present but not required.
SA_OPTIONAL: tuple[str, ...] = ("diag_rule", "north_offset_adj", "negate_u",
                                "uv_rotation", "uv_rotation_always", "negate_v")

#: The numeric keys, in the registry's units.
SPEC_UNITS: dict[str, str] = {
    "path_length": "mm", "hpath_length": "mm", "path_width": "mm",
    "response_time": "ms", "bandwidth": "s", "cell_pressure": "kPa",
}

VALID_PATH_TYPES: frozenset[str] = frozenset({"open", "closed"})

STATUS_DESCRIBED = "described"
STATUS_INCOMPLETE = "incomplete"
STATUS_GENERIC = "generic"
VALID_STATUSES: frozenset[str] = frozenset(
    {STATUS_DESCRIBED, STATUS_INCOMPLETE, STATUS_GENERIC})

_ROLE_OF_KIND = {"sa": "sa", "ga": "ga"}
_KIND_OF_TYPE = {"anemometer": "sa", "gas_analyzer": "ga",
                 "integrated": "integrated"}


def _default_instruments_path() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent / "instruments.ini"


@lru_cache(maxsize=256)
def _normalize_model(name: str) -> str:
    """Normalize an instrument model name for registry lookup.

    Treats ``-``, ``_``, and spaces as equivalent separators and strips them.
    e.g. ``HS-50``, ``hs_50``, ``hs 50`` all normalize to ``hs50``.
    """
    return name.strip().lower().replace("-", "").replace("_", "").replace(" ", "")


@lru_cache(maxsize=4)
def _load_instruments_db(path: str | None = None) -> dict[str, dict[str, str]]:
    """Load the registry INI into ``{normalised section: {key: value}}``.

    Empty values are dropped at load time: an empty key in the file means
    "unknown", and a consumer must see it as absent, not as ``""``.

    Cached: the file is read-only shipped data, and without this it was
    re-parsed on every lookup -- about seven times per averaging interval,
    ~4.4% of the reduction phase. The cache is keyed on ``path`` so an explicit
    override still loads its own file. Callers must treat the returned dict as
    read-only; it is shared rather than freshly built.
    """
    p = pathlib.Path(path) if path else _default_instruments_path()
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(str(p), encoding="utf-8")
    db: dict[str, dict[str, str]] = {}
    for sec in cp.sections():
        prefix, _, model = sec.lower().partition(".")
        norm_sec = f"{prefix}.{_normalize_model(model)}" if model else sec.lower()
        db[norm_sec] = {k: v for k, v in cp[sec].items()
                        if v is not None and str(v).strip() != ""}
    return db


def registry_signature(path: str | None = None) -> str:
    """Hash of the registry as parsed -- every entry's declared keys and
    values -- so that a changed path length, delay, rule or convention
    changes it while a comment or a reordering does not. Part of the
    statistics reuse cache's identity (``fluxit.reuse``), beside the species
    registry's (``reduce._species_registry_signature``)."""
    import hashlib
    db = _load_instruments_db(path)
    body = "\x1e".join(
        f"{sec}=" + ",".join(f"{k}:{db[sec][k]}" for k in sorted(db[sec]))
        for sec in sorted(db))
    return hashlib.sha1(body.encode("utf-8", "replace")).hexdigest()[:16]


def _type_prefix(inst_type: str) -> str:
    """Map instrument type to registry section prefix."""
    return _KIND_OF_TYPE.get(inst_type.strip().lower(), "")


def lookup_instrument(model: str, inst_type: str,
                      db_path: str | None = None) -> dict[str, str]:
    """Look up the registry entry for a known model.

    Parameters
    ----------
    model : str
        Model identifier (e.g., ``csat3``, ``li7200``).
    inst_type : str
        Instrument type: ``anemometer``, ``gas_analyzer``, or ``integrated``.
    db_path : str, optional
        Path to an alternative instruments.ini file.

    Returns
    -------
    dict
        The entry's declared keys, or an empty dict if the model is unknown.
    """
    db = _load_instruments_db(db_path)
    prefix = _type_prefix(inst_type)
    if not prefix:
        return {}
    key = f"{prefix}.{_normalize_model(model)}"
    return dict(db.get(key, {}))


def project_role(specs: dict, role: str | None) -> dict:
    """The plain-named view of an integrated entry for one role.

    ``sa_path_length`` becomes ``path_length`` for ``role="sa"``, and every
    key of the other role is dropped; unprefixed keys (``path_type``,
    ``north_offset_adj``, ``manufacturer`` ...) are kept for both roles. A
    non-integrated entry, or ``role=None``, is returned as it is.
    """
    if role not in ("sa", "ga"):
        return dict(specs)
    if str(specs.get("type") or "").strip().lower() != "integrated":
        return dict(specs)
    out: dict = {}
    mine = f"{role}_"
    for k, v in specs.items():
        if k.startswith(("sa_", "ga_")):
            if k.startswith(mine):
                out[k[len(mine):]] = v
        else:
            out[k] = v
    return out


def resolve_instrument_specs(md: dict, inst_handle: str,
                             db_path: str | None = None,
                             role: str | None = None) -> dict[str, Any]:
    """Resolve an instrument's specs: the registry entry, overridden by the
    metadata block.

    Parameters
    ----------
    md : dict
        Full metadata dictionary (flat ``section.key`` format).
    inst_handle : str
        Instrument role identifier (e.g., ``A``, ``B``).
    db_path : str, optional
        Path to an alternative instruments.ini file.
    role : {"sa", "ga"}, optional
        For an integrated instrument, which half the caller reads: the
        ``sa_`` / ``ga_`` prefixed keys of that half are returned under their
        plain names (see :func:`project_role`). Without it an integrated
        entry is returned with its prefixes, which only descriptive readers
        want.

    Returns
    -------
    dict
        Merged specs: metadata fields override registry values. Only keys
        that are actually declared somewhere are present.

    Raises
    ------
    ValueError
        If ``model`` is not recognised and is not ``custom``.
    """
    block = md.get(f"instrument.{inst_handle}", {})
    if not isinstance(block, dict):
        block = {}

    model = str(block.get("model") or "").strip().lower()
    inst_type = str(block.get("type") or "").strip().lower()

    declared = {k: v for k, v in block.items()
                if v is not None and str(v).strip() != ""}

    if not model or model == "custom":
        # No registry: the metadata must say everything.
        return project_role(declared, role)

    db_specs = lookup_instrument(model, inst_type, db_path)
    if not db_specs:
        raise ValueError(
            f"Unknown instrument model '{model}' (type={inst_type}, "
            f"instrument.{inst_handle}). Use 'model = custom' or one of the "
            f"generic models for an unlisted instrument and declare its specs."
        )

    merged = dict(db_specs)
    merged.update(declared)
    return project_role(merged, role)


def resolve_sa_specs(md: dict, sa_id: str,
                     db_path: str | None = None) -> dict[str, Any]:
    """The sonic-role specs of an anemometer or an integrated system."""
    return resolve_instrument_specs(md, sa_id, db_path, role="sa")


def resolve_ga_specs(md: dict, ga_id: str,
                     db_path: str | None = None) -> dict[str, Any]:
    """The gas-role specs of a gas analyser or an integrated system."""
    return resolve_instrument_specs(md, ga_id, db_path, role="ga")


# ---------------------------------------------------------------------------
# The completeness contract
# ---------------------------------------------------------------------------

def _positive_number(val: Any) -> bool:
    try:
        return float(val) > 0
    except (TypeError, ValueError):
        return False


def spec_gaps(specs: dict, role: str) -> list[str]:
    """The required keys of ``role`` that ``specs`` does not carry with a
    usable value, in contract order. Empty means described.

    A numeric key must parse as a number greater than zero -- zero is how a
    consumer reads "absent", so it is never a valid spec. ``path_type`` must
    be ``open`` or ``closed``.
    """
    required = SA_REQUIRED if role == "sa" else GA_REQUIRED
    gaps: list[str] = []
    for key in required:
        val = specs.get(key)
        if val is None or str(val).strip() == "":
            gaps.append(key)
        elif key == "path_type":
            if str(val).strip().lower() not in VALID_PATH_TYPES:
                gaps.append(key)
        elif not _positive_number(val):
            gaps.append(key)
    return gaps


def entry_gaps(kind: str, entry: dict) -> list[str]:
    """The gaps of a registry entry or a merged block, named as the entry
    spells them: plain for a sonic or a gas analyser, ``sa_`` / ``ga_``
    prefixed for an integrated one (``path_type`` stays plain)."""
    if kind == "integrated":
        typed = {**entry, "type": "integrated"}
        gaps = [f"sa_{k}" for k in spec_gaps(project_role(typed, "sa"), "sa")]
        gaps += [k if k == "path_type" else f"ga_{k}"
                 for k in spec_gaps(project_role(typed, "ga"), "ga")]
        return gaps
    return spec_gaps(entry, _ROLE_OF_KIND.get(kind, "ga"))


def instrument_gaps(md: dict, inst_handle: str,
                    db_path: str | None = None) -> list[str]:
    """What the metadata still has to declare for ``inst_handle`` before it
    is described: the contract applied to the merged specs, whether the
    model is a registry entry, a generic one, or ``custom``.

    Raises ``ValueError`` for an unknown model, as the resolver does.
    """
    block = md.get(f"instrument.{inst_handle}", {})
    if not isinstance(block, dict):
        block = {}
    kind = _type_prefix(str(block.get("type") or ""))
    if not kind:
        return []
    merged = resolve_instrument_specs(md, inst_handle, db_path)
    return entry_gaps(kind, merged)


def derived_status(kind: str, entry: dict) -> str:
    """``described`` when the entry meets the contract, else ``incomplete``.
    A generic entry declares itself and is never derived."""
    return STATUS_DESCRIBED if not entry_gaps(kind, entry) else STATUS_INCOMPLETE


# ---------------------------------------------------------------------------
# Gas analysers: path type, and the forms a flux may be computed from
# ---------------------------------------------------------------------------

#: Every gas measurement form, in the order a flux prefers them when all are
#: valid: a mixing ratio needs no density correction, a mole fraction the
#: moist-air density, a molar density WPL.
FLUX_FORMS_ANY = ("MR", "MF", "MD", "MMR", "MMF", "MMD")

#: An open-path analyser's mixing ratio or mole fraction is derived inside the
#: instrument from its own density, temperature and pressure. It is not
#: flux-grade unless the user declares it so (``allow_openpath_mr``); the flux
#: comes from the molar density, with WPL.
FLUX_FORMS_OPEN_PATH = ("MD", "MMD")


def gas_path_type(md: dict, inst_handle: str) -> str:
    """``open`` / ``closed`` for a gas analyser or an integrated instrument.

    The metadata's ``path_type`` wins; without one, the registry's value for
    the model. ``""`` when neither says: callers treat that as a closed
    path, and metadata validation reports it.
    """
    block = md.get(f"instrument.{inst_handle}", {}) if inst_handle else {}
    if not isinstance(block, dict):
        return ""
    declared = str(block.get("path_type") or "").strip().lower()
    if declared:
        return declared
    try:
        specs = resolve_instrument_specs(md, inst_handle)
    except ValueError:
        return ""
    return str(specs.get("path_type") or "").strip().lower()


def allow_openpath_mr(md: dict, inst_handle: str) -> bool:
    """Whether the user declared this analyser's mixing ratio and mole
    fraction flux-grade on an open path (``instrument.<h>.allow_openpath_mr``)."""
    block = md.get(f"instrument.{inst_handle}", {}) if inst_handle else {}
    if not isinstance(block, dict):
        return False
    val = block.get("allow_openpath_mr")
    return val is not None and str(val).strip().lower() in {"1", "true", "yes", "y", "on"}


def flux_form_order(md: dict, inst_handle: str) -> tuple[str, ...]:
    """The measurement forms a flux may be computed from, best first.

    The one rule for every step that picks a gas column for a flux or for
    something derived from it (its QC, random uncertainty, spectra, record
    count, an inherited time lag), so they all pick the column the flux used.
    """
    if gas_path_type(md, inst_handle) == "open" and not allow_openpath_mr(md, inst_handle):
        return FLUX_FORMS_OPEN_PATH
    return FLUX_FORMS_ANY


def get_sa_spec(md: dict, sa_id: str, key: str,
                default: Any = None, db_path: str | None = None) -> Any:
    """Get a single SA spec value with fallback."""
    specs = resolve_sa_specs(md, sa_id, db_path)
    val = specs.get(key)
    return val if val is not None else default


def get_ga_spec(md: dict, ga_id: str, key: str,
                default: Any = None, db_path: str | None = None) -> Any:
    """Get a single GA spec value with fallback."""
    specs = resolve_ga_specs(md, ga_id, db_path)
    val = specs.get(key)
    return val if val is not None else default


# ---------------------------------------------------------------------------
# The registry as a whole: what it says about itself, and the tables
# CONFIG.md carries (rendered from here so they cannot drift)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class RegistryEntry:
    section: str            # as written in the file, e.g. "ga.li7200"
    kind: str               # "sa" | "ga" | "integrated"
    model: str              # the section's model token, e.g. "li7200"
    entry: dict[str, str]   # the declared keys (empty values dropped)

    @property
    def manufacturer(self) -> str:
        return self.entry.get("manufacturer", "")

    @property
    def instrument(self) -> str:
        return self.entry.get("instrument", self.model)

    @property
    def declared_status(self) -> str:
        return self.entry.get("status", "")

    @property
    def is_generic(self) -> bool:
        return self.declared_status == STATUS_GENERIC

    @property
    def status(self) -> str:
        """The status the contract derives; ``generic`` when declared so."""
        if self.is_generic:
            return STATUS_GENERIC
        return derived_status(self.kind, self.entry)

    @property
    def gaps(self) -> list[str]:
        return entry_gaps(self.kind, self.entry)

    @property
    def path_type(self) -> str:
        return self.entry.get("path_type", "")


def registry_entries(db_path: str | None = None) -> list[RegistryEntry]:
    """Every section of the registry, in file order."""
    p = pathlib.Path(db_path) if db_path else _default_instruments_path()
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(str(p), encoding="utf-8")
    out: list[RegistryEntry] = []
    for sec in cp.sections():
        kind, _, model = sec.partition(".")
        entry = {k: v for k, v in cp[sec].items()
                 if v is not None and str(v).strip() != ""}
        out.append(RegistryEntry(section=sec, kind=kind.lower(),
                                 model=model, entry=entry))
    return out


def _coordinate_convention(entry: dict) -> str:
    parts: list[str] = []
    adj = entry.get("north_offset_adj")
    if adj not in (None, ""):
        try:
            parts.append(f"north_offset {float(adj):+g}°")
        except ValueError:
            parts.append(f"north_offset_adj {adj}")
    flag = {"true", "1", "yes"}
    if str(entry.get("negate_u", "")).lower() in flag:
        parts.append("negate U")
    rot = entry.get("uv_rotation")
    if rot not in (None, ""):
        when = ("for every `wref`" if str(entry.get("uv_rotation_always", "")).lower()
                in flag else "when `wref = axis`")
        parts.append(f"{rot}° UV rotation {when}")
    if str(entry.get("negate_v", "")).lower() in flag:
        parts.append("negate V")
    return "; ".join(parts) if parts else "none"


def _describe_gaps(e: RegistryEntry) -> str:
    if e.is_generic:
        return "everything: declare the specs in the metadata"
    gaps = e.gaps
    return ", ".join(f"`{g}`" for g in gaps) if gaps else "—"


def render_registry_tables(db_path: str | None = None) -> str:
    """The three model tables in CONFIG.md, as Markdown.

    A row is one registry section. ``status`` is the derived one, and the
    last column names what a site must declare in its metadata before the
    instrument is described.
    """
    entries = registry_entries(db_path)
    by_kind: dict[str, list[RegistryEntry]] = {"sa": [], "ga": [], "integrated": []}
    for e in entries:
        by_kind.setdefault(e.kind, []).append(e)

    lines: list[str] = []

    lines.append("| `model` | Instrument | Manufacturer | Status | Coordinate correction | Declare in metadata |")
    lines.append("|---|---|---|---|---|---|")
    for e in by_kind["sa"]:
        lines.append(f"| `{e.model}` | {e.instrument} | {e.manufacturer} | {e.status} "
                     f"| {_coordinate_convention(e.entry)} | {_describe_gaps(e)} |")
    lines.append("")

    lines.append("| `model` | Instrument | Manufacturer | Status | Path type | Declare in metadata |")
    lines.append("|---|---|---|---|---|---|")
    for e in by_kind["ga"]:
        lines.append(f"| `{e.model}` | {e.instrument} | {e.manufacturer} | {e.status} "
                     f"| {e.path_type or '—'} | {_describe_gaps(e)} |")
    lines.append("")

    lines.append("| `model` | Instrument | Manufacturer | Status | Coordinate correction | Path type | Declare in metadata |")
    lines.append("|---|---|---|---|---|---|---|")
    for e in by_kind["integrated"]:
        lines.append(f"| `{e.model}` | {e.instrument} | {e.manufacturer} | {e.status} "
                     f"| {_coordinate_convention(e.entry)} | {e.path_type or '—'} "
                     f"| {_describe_gaps(e)} |")
    return "\n".join(lines) + "\n"


REGISTRY_TABLES_BEGIN = "<!-- instrument-registry-tables: rendered by `python -m fluxit.instruments`; do not edit by hand -->"
REGISTRY_TABLES_END = "<!-- /instrument-registry-tables -->"


def registry_tables_block(db_path: str | None = None) -> str:
    """The rendered tables wrapped in the markers CONFIG.md carries."""
    return f"{REGISTRY_TABLES_BEGIN}\n{render_registry_tables(db_path)}{REGISTRY_TABLES_END}\n"


def _main(argv: Iterable[str] | None = None) -> int:
    import argparse
    import sys

    ap = argparse.ArgumentParser(
        prog="python -m fluxit.instruments",
        description="Render the instrument registry's model tables (Markdown), "
                    "or rewrite the block CONFIG.md carries.")
    ap.add_argument("--write", metavar="CONFIG_MD",
                    help="replace the marked block in this file in place")
    args = ap.parse_args(list(argv) if argv is not None else None)
    block = registry_tables_block()
    if not args.write:
        sys.stdout.write(block)
        return 0
    p = pathlib.Path(args.write)
    text = p.read_text(encoding="utf-8")
    i = text.find(REGISTRY_TABLES_BEGIN)
    j = text.find(REGISTRY_TABLES_END)
    if i < 0 or j < 0:
        sys.stderr.write(f"{p}: markers not found\n")
        return 2
    j += len(REGISTRY_TABLES_END) + 1
    p.write_text(text[:i] + block + text[j:], encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
