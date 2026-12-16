"""The science variables a pipeline leaves out (``[variables] leave_out``, fluxit-217).

A station's science variables are what its store holds that a flux can be
made from: the high-frequency columns -- the sonic's wind components and
temperature, every gas in a measurement form, the ambient air temperature,
pressure and humidity -- named as the store names them (``CH4_MOLAR_DENSITY@C``),
and its biomet variables, named as the biomet data names them (``TA``,
``TA_1_1_1``). Every one is in by default; a project lists those it leaves
out, comma-separated::

    [variables]
    leave_out = CH4_MOLAR_DENSITY@C, TA

A high-frequency variable left out is dropped where a half-hour's frame is
read (``drop_columns``), so no raw or flux step sees it, no flux is made from
it and the output has no column for it. A biomet variable left out is taken out
of the run's biomet (``without_biomet``): nothing reads it, its output column
goes, and the thermodynamics fall to the next source they take
(``what_takes_its_place``). The sonic's components and temperature cannot be
left out -- every flux needs them -- and a name the station does not have is
refused (``resolve``).

The reduction is the store's and is processing-independent: it is not
touched, so leaving a variable out never re-reduces a store.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

from fluxit.columns import column_base, is_ambient_column, is_science_column
from fluxit.refusal import Refusal

logger = logging.getLogger("fluxit")

KEY = "variables.leave_out"
#: Where a run keeps its science variables (``science_variables``) in its
#: cfg, for the slots: a private key, not a setting, so no cache identity or
#: recipe reads it.
RUN_SCIENCE_VARIABLES = "_science_variables"
#: Nothing left out: every science variable the station has is used.
DEFAULT_LEAVE_OUT = ""

#: The sonic's wind components and temperature (``SOS``, the speed of sound,
#: is the temperature as some sonics record it): never left out.
SONIC_BASES = frozenset({"U", "V", "W", "T_SONIC", "SOS"})

#: The thermodynamic variables a biomet column can serve, each with what the
#: thermodynamics take when no biomet column is left for it
#: (``thermodynamics.slot_air_temperature``, ``slot_pressure``, the RH read).
_BIOMET_ROLES = ("TA", "PA", "RH")
_HF_BASES = {"TA": ("TA", "T_AIR"), "PA": ("PA",), "RH": ("RH",)}
_LAST_RESORT = {
    "TA": "the sonic temperature",
    "PA": "the pressure at the station's elevation",
    "RH": "no other source: the run has no relative humidity",
}


class LeaveOutError(Refusal, ValueError):
    """A ``[variables] leave_out`` the station cannot honour; one line."""


def names(cfg: Any) -> list[str]:
    """The names ``[variables] leave_out`` lists, in order, each once."""
    raw = cfg.get(KEY, DEFAULT_LEAVE_OUT) if cfg is not None else DEFAULT_LEAVE_OUT
    out: list[str] = []
    for part in str(raw or "").replace("\n", ",").split(","):
        name = part.strip()
        if name and name not in out:
            out.append(name)
    return out


def hf_names(cfg: Any) -> frozenset[str]:
    """The high-frequency names left out (those that carry an instrument)."""
    return frozenset(n for n in names(cfg) if "@" in n)


def biomet_names(cfg: Any) -> frozenset[str]:
    """The biomet names left out (those that carry none)."""
    return frozenset(n for n in names(cfg) if "@" not in n)


def is_sonic(col: str) -> bool:
    return "@" in col and column_base(col) in SONIC_BASES


def is_hf_science(col: str) -> bool:
    """A store column a flux can be made from: sonic, gas or ambient."""
    if "@" not in col:
        return False
    return is_sonic(col) or is_science_column(col) or is_ambient_column(col)


def science_variables(hf_columns: Iterable[str],
                      left_out: Iterable[str] = ()) -> tuple[str, ...]:
    """The run's high-frequency science variables: the station's columns a
    flux can be made from (``is_hf_science``, as ``fluxit variables`` lists
    them) less the ones the pipeline leaves out, each once, in the order
    given. Resolved once per run (``run``) and handed to the steps that look
    a variable's statistics up by name (``thermodynamics``, fluxit-219)."""
    gone = set(left_out)
    out: list[str] = []
    for c in hf_columns:
        if is_hf_science(c) and c not in gone and c not in out:
            out.append(c)
    return tuple(out)


@dataclass(frozen=True)
class LeaveOut:
    hf: frozenset[str]
    biomet: frozenset[str]

    def __bool__(self) -> bool:
        return bool(self.hf or self.biomet)


def resolve(cfg: Any, hf_columns: Iterable[str] | None,
            biomet_columns: Iterable[str]) -> LeaveOut:
    """What the project leaves out at this station, or a refusal.

    ``hf_columns`` is the store's column schema; ``None`` (a run without a
    store, whose columns are known only file by file) checks the sonic rule
    but not whether the station has a high-frequency name."""
    asked = names(cfg)
    sonic = [n for n in asked if is_sonic(n)]
    if sonic:
        raise LeaveOutError(
            f"[variables] leave_out names {', '.join(sonic)}: the sonic's wind components "
            "and temperature make every flux and cannot be left out.")
    hf_known = None if hf_columns is None else {c for c in hf_columns if is_hf_science(c)}
    bm_known = set(biomet_columns or ())
    unknown = [n for n in asked
               if (n not in bm_known if "@" not in n
                   else hf_known is not None and n not in hf_known)]
    if unknown:
        have = sorted(hf_known or ()) + sorted(bm_known)
        raise LeaveOutError(
            f"[variables] leave_out names {', '.join(unknown)}, which this station does "
            f"not have as a science variable (it has: {', '.join(have) or 'none'}).")
    return LeaveOut(frozenset(n for n in asked if "@" in n),
                    frozenset(n for n in asked if "@" not in n))


# ── The high-frequency frame ──────────────────────────────────────────

def drop_columns(d, left_out: Iterable[str]):
    """``d`` without the left-out columns, its attrs pruned to match: a
    column map, a list of columns, a map onto a column lose the entry."""
    gone = set(left_out) & set(d.columns)
    if not gone:
        return d
    out = d.drop(columns=sorted(gone))
    attrs = {}
    for k, v in d.attrs.items():
        if isinstance(v, dict):
            v = {kk: vv for kk, vv in v.items()
                 if kk not in gone and not (isinstance(vv, str) and vv in gone)}
        elif isinstance(v, (list, tuple)):
            v = type(v)(x for x in v if not (isinstance(x, str) and x in gone))
        attrs[k] = v
    out.attrs = attrs
    return out


# ── Biomet ────────────────────────────────────────────────────────────

def without_biomet(bundle, left_out: Iterable[str]):
    """The run's biomet without the left-out variables: no slot carries
    them, so nothing reads them and the output has no column for them."""
    gone = set(left_out) & set(bundle.vars)
    if not gone:
        return bundle
    return replace(
        bundle,
        by_slot={ts: {k: v for k, v in row.items() if k not in gone}
                 for ts, row in bundle.by_slot.items()},
        vars=[v for v in bundle.vars if v not in gone],
        units={k: v for k, v in bundle.units.items() if k not in gone},
        extremes={ts: {k: v for k, v in row.items() if k not in gone}
                  for ts, row in bundle.extremes.items()})


def _role_of(cfg: Any, name: str) -> str | None:
    for var in _BIOMET_ROLES:
        mapped = cfg.get(f"biomet.thermodynamics.{var}") if cfg is not None else None
        if (mapped and str(mapped).strip() == name) or name == var \
                or name.startswith(f"{var}_"):
            return var
    return None


def what_takes_its_place(cfg: Any, name: str, biomet_left: Iterable[str],
                         hf_columns: Iterable[str]) -> str:
    """In words, what fluxit takes where it would have used biomet ``name``:
    the thermodynamics' resolver over the biomet that is left
    (``thermodynamics._resolve_biomet_item``: the mapped name, the exact
    name, the first replicate), then the high-frequency column, then the
    last resort."""
    var = _role_of(cfg, name)
    if var is None:
        return "fluxit reads it nowhere else and the output has no column for it"
    left = [b for b in biomet_left if b != name]
    mapped = cfg.get(f"biomet.thermodynamics.{var}") if cfg is not None else None
    if mapped and str(mapped).strip() in left:
        return f"{var} comes from biomet {str(mapped).strip()}"
    if var in left:
        return f"{var} comes from biomet {var}"
    replicates = sorted(b for b in left if b.startswith(f"{var}_"))
    if replicates:
        return f"{var} comes from biomet {replicates[0]}"
    hf = sorted(c for c in hf_columns if "@" in c and column_base(c) in _HF_BASES[var])
    if hf:
        return f"{var} comes from the high-frequency {hf[0]}"
    return f"{var} comes from {_LAST_RESORT[var]}" if var != "RH" else _LAST_RESORT[var]


def log_biomet(cfg: Any, left: LeaveOut, biomet_vars: Iterable[str],
               hf_columns: Iterable[str]) -> None:
    """One line per biomet variable left out, saying what takes its place."""
    remaining = [b for b in biomet_vars if b not in left.biomet]
    hf_left = [c for c in hf_columns if c not in left.hf]
    for name in sorted(left.biomet):
        logger.info("[variables] leave_out: biomet %s is not used; %s.", name,
                    what_takes_its_place(cfg, name, remaining, hf_left))
    if left.hf:
        logger.info("[variables] leave_out: %s left out of every half-hour.",
                    ", ".join(sorted(left.hf)))


# ── `fluxit variables` ────────────────────────────────────────────────

def _hf_kind(col: str) -> str:
    if is_sonic(col):
        return "sonic"
    return "ambient" if is_ambient_column(col) else "gas"


def station_variables(cfg: Any, store) -> dict:
    """A station's science variables as ``fluxit variables`` writes them:
    the high-frequency ones (sonic first) and the biomet ones, each with its
    name, its instrument, its unit, whether it can be left out and whether
    this project leaves it out -- and ``refused``, the one line a run would
    stop on (``resolve``), or None. A high-frequency unit is the store's (SI);
    a biomet unit is the one onboarding stored it in."""
    from fluxit.slot_metadata import SlotMetadata, record_views
    from fluxit.units import get_profile_units, get_var_type

    manifest = store.manifest
    asked = set(names(cfg))
    instruments: dict[str, dict] = {}
    if store.metadata_timeline_path.exists():
        for view in record_views(SlotMetadata.from_store(store)):
            for section, block in (view.get("instruments") or {}).items():
                instruments[section.split(".", 1)[1]] = block
    si = get_profile_units("SI")
    order = {"sonic": 0, "gas": 1, "ambient": 2}
    sonic = ("U", "V", "W", "T_SONIC", "SOS")

    def place(c: str) -> tuple:
        base = column_base(c)
        return (order[_hf_kind(c)], sonic.index(base) if base in sonic else 0, c)

    hf = sorted((c for c in manifest.column_schema if is_hf_science(c)), key=place)
    high_frequency = []
    for col in hf:
        handle = col.split("@", 1)[1]
        block = instruments.get(handle, {})
        high_frequency.append({
            "name": col,
            "kind": _hf_kind(col),
            "instrument": handle,
            "instrument_name": block.get("id") or block.get("model") or None,
            "unit": si.get(get_var_type(column_base(col))),
            "can_leave_out": not is_sonic(col),
            "left_out": col in asked,
        })
    biomet = [{
        "name": name,
        "instrument": None,
        "instrument_name": None,
        "unit": (manifest.biomet_units or {}).get(name),
        "can_leave_out": True,
        "left_out": name in asked,
    } for name in manifest.biomet_column_schema or []]
    try:
        resolve(cfg, manifest.column_schema, manifest.biomet_column_schema or [])
        refused = None
    except LeaveOutError as e:
        refused = str(e)
    return {"key": KEY, "high_frequency": high_frequency, "biomet": biomet,
            "refused": refused}
