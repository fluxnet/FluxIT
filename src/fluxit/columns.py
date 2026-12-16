"""Column naming helpers for instrument-tagged variables."""
from __future__ import annotations

from typing import Iterable


def split_vid(vid: str) -> tuple[str, str | None]:
    if "@" in vid:
        base, role = vid.split("@", 1)
        return base, role
    return vid, None


def role_id_from_role(role: str | None) -> str | None:
    if not role:
        return None
    return role.split(".")[-1] if "." in role else role


def vid_to_physical_name(vid: str) -> tuple[str, str, str | None, str | None]:
    """Split a VID into (column_name, base, role_full, role_id).

    No normalization is applied — the VID must already use canonical names.
    """
    base, role_full = split_vid(vid)
    role_id = role_id_from_role(role_full)
    col = f"{base}@{role_id}" if role_id else base
    return col, base, role_full, role_id


def column_base(col: str) -> str:
    if not col:
        return col
    return col.split("@", 1)[0]


def column_role_id(col: str) -> str | None:
    if "@" not in col:
        return None
    role_id = col.split("@", 1)[1]
    return role_id or None


def resolve_column(d, base: str, role_id: str | None = None) -> str | None:
    if role_id:
        cand = f"{base}@{role_id}"
        if cand in d.columns:
            return cand
    if base in d.columns:
        return base
    prefix = f"{base}@"
    for col in d.columns:
        if col.startswith(prefix):
            return col
    return None


def expand_base_columns(d, bases: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for base in bases:
        if base in d.columns and base not in seen:
            out.append(base)
            seen.add(base)
            continue
        prefix = f"{base}@"
        for col in d.columns:
            if col.startswith(prefix) and col not in seen:
                out.append(col)
                seen.add(col)
    return out


# ── Science-column selection ──────────────────────────────────────────
# Science variables are the sonic wind/temperature components plus any
# species-form gas column. This is THE default working set for raw-phase
# mutating steps (despiking, gap interpolation, detrending) and for full
# statistics. Auxiliary variables (declared in the profile but not
# instrument science) and diagnostics are carried, summarized and stored
# — but never transformed implicitly; steps take an explicit ``.columns``
# config key to widen their scope.
_SCIENCE_BASES = {"U", "V", "W", "T_SONIC"}


def is_science_column(col: str) -> bool:
    """True if *col* is a science variable (sonic or species-form gas)."""
    from fluxit.species import parse_species_form
    base = col.split("@", 1)[0]
    if base in _SCIENCE_BASES:
        return True
    species, form = parse_species_form(base)
    return bool(species and form)


def select_science_columns(d) -> list[str]:
    """Numeric science columns of DataFrame *d*, in frame order."""
    import numpy as np
    return [c for c in d.select_dtypes(include=[np.number]).columns
            if is_science_column(c)]


# ── Ambient columns ──────────────────────────────────────────
# Slow ambient state measured alongside the turbulence, usually by the
# gas analyser itself (an LI-7500's air temperature and pressure) or a
# co-logged slow sensor: air temperature, pressure, relative humidity.
# Their slot MEANS feed the thermodynamics (air density, WPL), so they
# are screened like science columns -- plausibility thresholds, then
# despiking -- because a mean of an unscreened channel is dangerous. But
# they are not turbulence: never lag-shifted, never detrended, no
# covariances, no spectra, and only the mean is summarised.
#
# ``T_AIR`` is a read alias: timelines scraped before 2026-09-11 carry it
# where the dialect now writes ``TA``.
AMBIENT_BASES = {"TA", "PA", "RH", "T_AIR"}


def is_ambient_column(col: str) -> bool:
    """True if *col* is ambient state (air temperature, pressure, RH)."""
    return col.split("@", 1)[0] in AMBIENT_BASES


def select_ambient_columns(d) -> list[str]:
    """Numeric ambient columns of DataFrame *d*, in frame order."""
    import numpy as np
    return [c for c in d.select_dtypes(include=[np.number]).columns
            if is_ambient_column(c)]


def select_screened_columns(d) -> list[str]:
    """The columns the screening steps (thresholds, despiking) act on by
    default: science and ambient, in frame order."""
    import numpy as np
    return [c for c in d.select_dtypes(include=[np.number]).columns
            if is_science_column(c) or is_ambient_column(c)]


# ── Instrumental columns ──────────────────────────────────────────────
# Diagnostic flags: identified here, but their ERROR SEMANTICS are never
# inferred from the name — screening and QC counting both use the
# declared per-instrument/per-VID ``diag_rule`` policy. Diagnostics are
# consumed (sample screening, QC error counts) and then dropped: no
# summary statistic of a flag/bit field is meaningful, so they never
# reach the output as summaries.
DIAGNOSTIC_BASES = {"SA_DIAG", "GA_DIAG", "DIAG"}

# Instrument state / housekeeping (diagnostics included): instrument-
# bound, never physics inputs, never mutated by the raw-phase steps,
# never lag-shifted. Non-diagnostic members are summarized by a per-slot
# median.
INSTRUMENTAL_BASES = DIAGNOSTIC_BASES | {
    "T_CELL", "T_CELL_IN", "T_CELL_OUT",
    "PRESS_CELL", "FLOW_RATE",
    "AGC", "RSSI", "SIGNAL_STRENGTH",
    # The speed of sound: what the first raw step derives T_SONIC from
    # (derive_sonic_temperature); the temperature is the science column.
    "SOS",
}


def is_diagnostic_column(col: str) -> bool:
    """True if *col* is a diagnostic-flag column (``*_DIAG`` family)."""
    base = col.split("@", 1)[0]
    return base in DIAGNOSTIC_BASES or base.endswith("_DIAG")


def diagnostic_role(col: str) -> str:
    """``sa`` for a sonic diagnostic column, ``ga`` for any other.

    Which half of an integrated instrument's registry entry a diagnostic
    column's rule comes from (``sa_diag_rule`` / ``ga_diag_rule``): its
    sonic and gas flags are different words with different layouts.
    """
    base = col.split("@", 1)[0].upper()
    return "sa" if base.startswith("SA_") else "ga"


def is_instrumental_column(col: str) -> bool:
    """True if *col* is instrument state/housekeeping (diagnostics incl.)."""
    base = col.split("@", 1)[0]
    return base in INSTRUMENTAL_BASES or is_diagnostic_column(col)
