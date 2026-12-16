"""Metadata validation — the up-front gate on the metadata timeline.

FluxIT's metadata (the store's sole source of truth) is validated ONCE,
before any slot is processed, instead of each consumer defending itself
with per-slot warnings buried in worker logs. The unit of validation is
the metadata timeline (an ``md_index`` from
:func:`fluxit.metadata.build_md_index`): every distinct metadata state is
checked, plus transition-level diffs a single-state view cannot express.

The :class:`ValidationReport` is the shared currency between headless
use (rendered to the log / stdout, hard failure under the default strict
policy) and a UI (rendered as an actionable review
checklist before onboarding).

Checks follow the variable-class taxonomy in :mod:`fluxit.columns` and
the no-automatic-association principle: a variable is either fully
described or explicitly unknown (auxiliary). In particular a diagnostic
column's error semantics are NEVER inferred from its name — an
unresolvable ``diag_rule`` is an error, not a silent fallback.
"""
from __future__ import annotations

import dataclasses
import logging
import math
from datetime import datetime, timezone

from fluxit import name_template
from fluxit.columns import (
    diagnostic_role,
    is_ambient_column,
    is_diagnostic_column,
    is_instrumental_column,
    is_science_column,
    vid_to_physical_name,
)
from fluxit.instruments import (
    SPEC_UNITS,
    STATUS_GENERIC,
    STATUS_INCOMPLETE,
    VALID_PATH_TYPES,
    instrument_gaps,
    lookup_instrument,
    resolve_instrument_specs,
)
from fluxit.metadata import (
    ANGLE_FRAMES,
    PROFILE_IGNORE_TOKEN,
    build_md_struct,
    md_effective_resolver,
    parse_diag_rule,
    parse_profile,
)

logger = logging.getLogger("fluxit")

_VALID_INSTRUMENT_TYPES = {"anemometer", "gas_analyzer", "integrated"}
# The instrument types with a sonic, and what only a sonic measures: the
# wind components and the sonic temperature, or the speed of sound it is
# derived from (fluxit.columns: science and instrumental bases).
_SONIC_TYPES = frozenset({"anemometer", "integrated"})
_SONIC_BASES = frozenset({"U", "V", "W", "T_SONIC", "SOS"})

# The keys with a closed vocabulary. The engine does not reject an unknown
# token at runtime -- ``wformat = uwv`` applies no transform, ``path_type =
# opne`` is read as a closed path, ``allow_openpath_mr = ture`` is false,
# ``input_timestamp = local`` is assumed local_standard with a warning -- so
# the gate is where a typo is caught.
_WFORMATS = frozenset({"uvw", "polar_w", "axis"})
# ``na`` is EddyPro's token for a sonic with no u-axis reference (every
# non-Gill head); the GHG scrape copies it verbatim, and the engine reads
# wref only to decide whether the registry's UV rotation applies (it does
# for ``axis`` alone), so ``na`` and ``spar`` are the same thing: no
# rotation. Refusing it blocked every METEK archive (REPORT-001, finding 2).
_WREFS = frozenset({"spar", "axis", "na"})
_BOOL_TOKENS = frozenset({"1", "true", "yes", "y", "on",
                          "0", "false", "no", "n", "off"})
# ``angle_frame``: anything but ``geographic`` reads as magnetic at run time
# (metadata.resolve_angle_frames), so ``geographc`` would leave a true
# bearing taken as a magnetic one.
_ANGLE_FRAMES = frozenset(ANGLE_FRAMES)
_INPUT_TIMESTAMPS_SUPPORTED = frozenset({"local_standard", "utc", "fixed_offset"})
_INPUT_TIMESTAMP_REFERENCES = frozenset({"start", "end"})


@dataclasses.dataclass(frozen=True)
class Resolution:
    """One way to resolve a finding, as rows of the overrides file.

    ``name`` is a stable token a reader keys on (``ignore``, ``reassign``);
    ``instrument`` the handle the resolution gives the columns to, empty
    when it gives them to none. ``overrides`` are ``(flat key, value)``
    pairs written together, each the key's whole new value, dated by the
    writer at the first of the finding's states. The finding's message
    says the same in words.
    """
    name: str
    overrides: tuple[tuple[str, str], ...]
    instrument: str = ""

    def to_dict(self) -> dict:
        """JSON shape; ``actions`` as the pre-flight's (``target``, ``key``,
        ``value``), so one writer applies both."""
        return {"name": self.name, "instrument": self.instrument,
                "actions": [{"target": "overrides", "key": k, "value": v}
                            for k, v in self.overrides]}


@dataclasses.dataclass(frozen=True)
class Finding:
    level: str      # "error" | "warning" | "info"
    code: str       # stable machine-readable slug, e.g. "diag-rule-missing"
    subject: str    # the metadata entity, e.g. "vid.SA_DIAG@A"
    message: str
    states: tuple[str, ...] = ()   # timeline states the finding applies to
    #: The ways out the message names, for a reader that applies one
    #: without parsing the message; empty for most checks.
    resolutions: tuple[Resolution, ...] = ()


@dataclasses.dataclass
class ValidationReport:
    findings: list[Finding] = dataclasses.field(default_factory=list)
    n_states: int = 1

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "warning"]

    @property
    def infos(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "info"]

    def render(self) -> str:
        head = (f"Metadata validation: {len(self.errors)} error(s), "
                f"{len(self.warnings)} warning(s), {len(self.infos)} "
                f"notice(s) across {self.n_states} metadata state(s)")
        lines = [head]
        for f in self.findings:
            where = ""
            if f.states and self.n_states > 1:
                where = f"  [states: {', '.join(f.states)}]"
            lines.append(f"  {f.level.upper():7s} [{f.code}] "
                         f"{f.subject}: {f.message}{where}")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────
# Single-state validation
# ─────────────────────────────────────────────────────────────────────

def _check_site(md: dict, out: list[Finding]) -> None:
    site = md.get("Site")
    if not isinstance(site, dict):
        out.append(Finding("error", "site-missing", "Site",
                           "no [Site] section in metadata"))
        return
    for key, lo, hi in (("latitude", -90.0, 90.0),
                        ("longitude", -180.0, 180.0)):
        val = site.get(key)
        if val is None or str(val).strip() == "":
            out.append(Finding(
                "error", f"site-{key}-missing", "Site",
                f"'{key}' is required (solar position"
                + (", ITC" if key == "latitude" else "") + ")"))
            continue
        try:
            v = float(val)
        except (TypeError, ValueError):
            out.append(Finding("error", f"site-{key}-invalid", "Site",
                               f"'{key}' is not a number: {val!r}"))
            continue
        if not (lo <= v <= hi):
            out.append(Finding("error", f"site-{key}-invalid", "Site",
                               f"'{key}' out of range [{lo}, {hi}]: {v}"))
    _check_site_keys(site, out)


def _present(block: dict, key: str) -> str | None:
    """The key's value as a stripped string, or None when absent or blank."""
    val = block.get(key)
    if val is None or str(val).strip() == "":
        return None
    return str(val).strip()


def _check_site_keys(site: dict, out: list[Finding]) -> None:
    """The [Site] keys that have a grammar or a vocabulary, checked with the
    engine's own parsers where it has one, so the two can never disagree.
    Every check is on a declared key: an absent key is the runtime's
    assumption (announced there, once), not an error here."""
    from fluxit.constants import (
        MAX_PLAUSIBLE_ELEVATION_M,
        MIN_PLAUSIBLE_ELEVATION_M,
    )
    from fluxit.timeline import parse_utc_offset

    if (v := _present(site, "utc_offset")) is not None:
        try:
            parse_utc_offset(v)
        except ValueError as e:
            out.append(Finding("error", "site-utc-offset-invalid", "Site", str(e)))

    convention = _present(site, "input_timestamp")
    if convention is not None:
        if convention.lower() == "local_with_dst":
            out.append(Finding(
                "error", "site-input-timestamp-invalid", "Site",
                "input_timestamp = local_with_dst is recognised but not "
                "supported: onboarding stops on it. Use local_standard or utc, "
                "or fixed_offset with input_timestamp_offset for a clock that "
                "kept daylight time all through."))
        elif convention.lower() not in _INPUT_TIMESTAMPS_SUPPORTED:
            out.append(Finding(
                "error", "site-input-timestamp-invalid", "Site",
                f"input_timestamp {convention!r} is not local_standard, utc or "
                "fixed_offset (the engine would assume local_standard, with a "
                "warning)"))

    fixed = (convention or "").lower() == "fixed_offset"
    clock = _present(site, "input_timestamp_offset")
    if clock is not None:
        try:
            parse_utc_offset(clock)
        except ValueError as e:
            out.append(Finding("error", "site-input-timestamp-offset-invalid",
                               "Site", str(e)))
        if not fixed:
            out.append(Finding(
                "warning", "site-input-timestamp-offset-unread", "Site",
                f"input_timestamp_offset = {clock} is read only under "
                "input_timestamp = fixed_offset; under "
                f"{convention or 'local_standard (assumed)'} it is ignored."))
    elif fixed:
        out.append(Finding(
            "error", "site-input-timestamp-offset-missing", "Site",
            "input_timestamp = fixed_offset needs input_timestamp_offset, the "
            "clock's offset from UTC (-06:00 for a logger on MDT): onboarding "
            "stops without it."))

    if (v := _present(site, "input_timestamp_reference")) is not None:
        if v.lower() not in _INPUT_TIMESTAMP_REFERENCES:
            out.append(Finding(
                "error", "site-input-timestamp-reference-invalid", "Site",
                f"input_timestamp_reference {v!r} is not start or end (the "
                "engine would assume start, with a warning)"))

    if (v := _present(site, "file_duration")) is not None:
        if _positive_number(v) is None:
            out.append(Finding(
                "error", "site-file-duration-invalid", "Site",
                f"file_duration = {v!r} is not a positive number of minutes: "
                "a bare number (file_duration = 30), no unit word"))

    if (v := _present(site, "sampling_frequency")) is not None:
        if _positive_number(v) is None:
            out.append(Finding(
                "error", "site-sampling-frequency-invalid", "Site",
                f"sampling_frequency = {v!r} is not a positive number of Hz"))

    v = _present(site, "file_name_template")
    if v is not None and (why := name_template.problem(v)):
        out.append(Finding(
            "error", "site-file-name-template-invalid", "Site",
            f"file_name_template {v!r} cannot be read: {why}; every other "
            f"character is fixed text the file name must match, except "
            f"{name_template.WILDCARD}, which matches any one character"))

    if (v := _present(site, "elevation")) is not None:
        try:
            z = float(v)
        except ValueError:
            out.append(Finding("error", "site-elevation-invalid", "Site",
                               f"elevation {v!r} is not a number"))
        else:
            if not (MIN_PLAUSIBLE_ELEVATION_M <= z <= MAX_PLAUSIBLE_ELEVATION_M):
                out.append(Finding(
                    "warning", "site-elevation-implausible", "Site",
                    f"elevation {z:g} m is outside "
                    f"[{MIN_PLAUSIBLE_ELEVATION_M:g}, {MAX_PLAUSIBLE_ELEVATION_M:g}] "
                    "m a.s.l. and is treated as missing: the barometric "
                    "fallback uses sea-level pressure"))


def _positive_number(text: str) -> float | None:
    try:
        v = float(text)
    except ValueError:
        return None
    return v if math.isfinite(v) and v > 0 else None


def _check_instrument_tokens(sec: str, block: dict, out: list[Finding]) -> None:
    """The [instrument.*] keys with a closed vocabulary (see _WFORMATS)."""
    for key, allowed, code in (
            ("wformat", _WFORMATS, "instrument-wformat-invalid"),
            ("wref", _WREFS, "instrument-wref-invalid"),
            ("path_type", VALID_PATH_TYPES, "instrument-path-type-invalid"),
            ("allow_openpath_mr", _BOOL_TOKENS, "instrument-allow-openpath-mr-invalid"),
            ("angle_frame", _ANGLE_FRAMES, "instrument-angle-frame-invalid")):
        v = _present(block, key)
        if v is not None and v.lower() not in allowed:
            out.append(Finding(
                "error", code, sec,
                f"{key} = {v!r} is not one of {', '.join(sorted(allowed))}"))


def _default_ureg():
    from fluxit.units import _build_unit_registry
    return _build_unit_registry({}, "")


def _units_parse(units: str, ureg) -> bool:
    """Whether ``units`` is a unit string the registry accepts."""
    try:
        ureg.Quantity(1.0, units)
    except Exception:  # noqa: BLE001 -- pint raises several unrelated types
        return False
    return True


def source_unit_refusal(ureg, column: str, units: str, *, biomet: bool = False):
    """``fluxit.units.source_unit_refusal``: the unit table and the
    conversion are the run's own (imported here, as the registry is)."""
    from fluxit.units import source_unit_refusal as _refusal
    return _refusal(ureg, column, units, biomet=biomet)


def validate_output_units(cfg, ureg, states=()) -> list[Finding]:
    """The project file's output units: ``units.output_profile`` names a
    profile, and every ``units.override.<VAR>`` is a unit the output
    scaling can convert ``<VAR>`` to (fluxit-286).

    The scaling converts a typed variable from its internal unit (the SI
    profile's for its EC type, or its biomet type's: ``P`` is pressure to
    one, precipitation to the other, and the scaling takes whichever its
    unit fits), an untyped one from the unit its source declares; ``states``
    are the metadata's resolved flat states, where those declarations are.
    With ``units.enabled`` off nothing is converted and nothing is checked.
    """
    from fluxit.columns import column_base
    from fluxit.config import flag_on
    from fluxit.units import DEFAULT_ENABLED, DEFAULT_OUTPUT_PROFILE, internal_unit
    from fluxit.units_profiles import OUTPUT_PROFILES

    out: list[Finding] = []
    if cfg is None or not flag_on(cfg.get("units.enabled", DEFAULT_ENABLED)):
        return out
    profile = str(cfg.get("units.output_profile") or DEFAULT_OUTPUT_PROFILE)
    if profile not in OUTPUT_PROFILES:
        out.append(Finding(
            "error", "units-output-profile-unknown", "units.output_profile",
            f"output_profile = {profile!r} names no output profile, so no "
            f"value would be converted for output. Name one of "
            f"{', '.join(OUTPUT_PROFILES)} (spelt as here)."))

    def _converts(from_u: str, to_u: str) -> bool:
        try:
            ureg.Quantity(1.0, from_u).to(to_u)
        except Exception:  # noqa: BLE001 -- pint raises several unrelated types
            return False
        return True

    for key, value in cfg.items():
        if not str(key).startswith("units.override."):
            continue
        var = str(key)[len("units.override."):]
        unit = str(value).strip()
        if not _units_parse(unit, ureg):
            out.append(Finding(
                "error", "units-override-invalid", str(key),
                f"{var} = {unit!r} is not a unit the engine can parse. Write "
                "exponents with ^ (umol/m^2/s, W/m^2) and parts-per-million "
                "as umol/mol."))
            continue
        base = column_base(var)
        sources = sorted({u for u, _t in (internal_unit(base), internal_unit(base, biomet=True))
                          if u})
        if not sources:
            # Untyped: written from the unit its source declares.
            sources = sorted({str(v) for flat in states for k, v in flat.items()
                              if v and str(k).endswith(".source_units")
                              and (str(k).startswith(f"vid.{base}@")
                                   or str(k) in (f"vid.{base}.source_units",
                                                 f"biomet.vid.{base}.source_units"))})
            bad = [u for u in sources if _units_parse(u, ureg) and not _converts(u, unit)]
            if bad:
                out.append(Finding(
                    "error", "units-override-invalid", str(key),
                    f"{var} = {unit!r}: the metadata declares {var} in "
                    f"{', '.join(bad)}, which does not convert to {unit!r}. "
                    f"Override it with a unit of the same dimension."))
            continue
        if not any(_converts(u, unit) for u in sources):
            out.append(Finding(
                "error", "units-override-invalid", str(key),
                f"{var} = {unit!r} does not convert from {' or '.join(sources)}, "
                f"the unit FluxIT computes {var} in. Override it with a unit of "
                f"the same dimension, such as {', '.join(_override_examples(base))}."))
    return out


def validate_biomet_column_units(cfg, ureg, states=()) -> list[Finding]:
    """The units the project's ``biomet.columns`` gives a plain biomet CSV
    (``format = csv``): checked as onboarding checks them
    (``onboard_biomet.declared_unit_problems``: a ``[unit]`` the registry
    does not read, or one that does not convert to the column's SI unit,
    unless the metadata declares the column's unit over it), under every
    metadata state, so a bad one stops the run before any file is read
    (fluxit-288). A unit a data file declares in its own header is checked
    where that file is read. A ``biomet.columns`` that does not parse is
    onboarding's to refuse, as it refuses the rest of the layout."""
    from fluxit import biomet_tables
    from fluxit.biomet import _select_stored_columns
    from fluxit.onboard_biomet import _with_declared_units, declared_unit_problems

    if cfg is None or str(cfg.get("biomet.format") or "").strip().lower() != "csv":
        return []
    try:
        entries = biomet_tables.parse_columns(cfg.get("biomet.columns"))
    except ValueError:
        return []
    units, unreadable = biomet_tables.declared_units((n, u) for n, _c, u in entries)
    stored = _select_stored_columns([n for n, _c, _u in entries])
    found: dict[str, str] = {}
    for flat in (states or [{}]):
        problems = declared_unit_problems(stored, _with_declared_units(flat, units), unreadable,
                                          cfg, str(cfg.get("__ini_path__") or ""), ureg=ureg)
        for col, why in problems.items():
            found.setdefault(col, why)
    return [Finding("error", "biomet-units-invalid", "biomet.columns",
                    f"column {col} {why} Or correct the [unit] biomet.columns gives it.")
            for col, why in found.items()]


def _override_examples(base: str) -> list[str]:
    from fluxit.units import internal_unit, unit_examples
    seen: list[str] = []
    for biomet in (False, True):
        _u, vtype = internal_unit(base, biomet=biomet)
        for u in unit_examples(vtype):
            if u not in seen:
                seen.append(u)
    return seen


def _check_calibration_units(md: dict, out: list[Finding]) -> None:
    """``[calibration.*] density_units`` / ``pressure_units``: the spellings
    the curve reader knows (``calibration.DENSITY_UNITS``,
    ``PRESSURE_UNITS``), no other."""
    from fluxit.calibration import DENSITY_UNITS, PRESSURE_UNITS
    for sec, blk in md.items():
        if not (str(sec).startswith("calibration.") and isinstance(blk, dict)):
            continue
        for key, table in (("density_units", DENSITY_UNITS),
                           ("pressure_units", PRESSURE_UNITS)):
            v = _present(blk, key)
            if v is not None and v.strip().lower() not in table:
                out.append(Finding(
                    "error", "calibration-units-invalid", sec,
                    f"{key} = {v!r} is not a unit the calibration curves are "
                    f"read in. Accepted (any case): {', '.join(table)}."))


def _check_biomet_units(md: dict, ureg, out: list[Finding]) -> None:
    for sec, blk in md.items():
        if not (sec.startswith("biomet.vid.") and isinstance(blk, dict)):
            continue
        units = _present(blk, "source_units")
        if units is None:
            continue
        if not _units_parse(units, ureg):
            out.append(Finding(
                "error", "biomet-units-invalid", sec,
                f"source_units {units!r} is not a unit the engine can parse "
                "(onboarding would stop on it). Write exponents with ^ "
                "(W/m^2, mmol/m^3)."))
            continue
        why = source_unit_refusal(ureg, sec[len("biomet.vid."):], units, biomet=True)
        if why:
            # The code of a unit that does not parse: both stop onboarding
            # on the same key, and the app has words for it.
            out.append(Finding("error", "biomet-units-invalid", sec, why))


def _vid_forms_of(md: dict, handle: str) -> dict[str, set[str]]:
    """species -> the measurement forms the profiles declare for one handle."""
    from fluxit.species import parse_species_form
    forms: dict[str, set[str]] = {}
    for key, block in md.items():
        if not (isinstance(key, str) and key.startswith("profile.")
                and isinstance(block, dict)):
            continue
        for tok in str(block.get("columns") or "").split(","):
            base, _, h = tok.strip().partition("@")
            if h != handle:
                continue
            species, form = parse_species_form(base)
            if species and form:
                forms.setdefault(species, set()).add(form)
    return forms


def _check_gas_path(md: dict, handle: str, sec: str, out: list[Finding]) -> None:
    """Whether the path type is known, and whether an open path can give fluxes."""
    from fluxit.instruments import allow_openpath_mr, gas_path_type
    forms = _vid_forms_of(md, handle)
    if not forms:
        return
    path = gas_path_type(md, handle)
    if not path:
        out.append(Finding(
            "warning", "gas-analyzer-path-type-unknown", sec,
            "no path_type, and the instrument registry has none for its "
            "model: processed as a closed path (mixing ratio preferred, no "
            "WPL). Declare path_type = open or closed."))
        return
    if path == "open" and not allow_openpath_mr(md, handle):
        for species, fs in sorted(forms.items()):
            if not fs & {"MD", "MMD"}:
                out.append(Finding(
                    "warning", "open-path-no-molar-density", sec,
                    f"{species} is logged only as {', '.join(sorted(fs))} on "
                    "an open-path analyser, and its flux needs the molar "
                    "density unless allow_openpath_mr = true declares those "
                    f"forms flux-grade: no {species} flux will be computed."))


def _logged_bases_of(md: dict, handle: str) -> set[str]:
    """The VID bases the profiles declare for one handle."""
    bases: set[str] = set()
    for key, block in md.items():
        if not (isinstance(key, str) and key.startswith("profile.")
                and isinstance(block, dict)):
            continue
        for tok in str(block.get("columns") or "").split(","):
            base, _, h = tok.strip().partition("@")
            if h == handle:
                bases.add(base)
    return bases


def _check_closed_path_cell(md: dict, handle: str, sec: str, out: list[Finding]) -> None:
    """A closed path that gives a gas only as a molar density needs its own
    cell temperature and pressure, with their units, to turn it into the
    mixing ratio its flux is computed from (``convert_gas_mf_to_mr``).
    Without them the run computes no flux for the gas (task fluxit-246):
    the open-path treatment, ambient WPL, is wrong for a closed path."""
    from fluxit.instruments import gas_path_type
    from fluxit.steps.raw.convert_gas_mf_to_mr import (
        cell_units_undeclared,
        molar_density_only_species,
    )
    if gas_path_type(md, handle) != "closed":
        return
    species = molar_density_only_species(_vid_forms_of(md, handle))
    missing = cell_units_undeclared(md, handle)
    if not species or not missing:
        return
    logged = _logged_bases_of(md, handle)
    unlogged = [c for c in missing if c.split("@", 1)[0] not in logged]
    keys = " and ".join(f"vid.{c}.source_units" for c in missing)
    names = ", ".join(species)
    msg = (f"{names} {'is' if len(species) == 1 else 'are'} logged only as "
           f"{'a molar density' if len(species) == 1 else 'molar densities'} on "
           "a closed-path analyser. A closed path's flux is computed from the "
           "mixing ratio, formed with the analyser's own cell temperature and "
           f"pressure, which need their units: declare {keys}. Until then no "
           f"{names} flux is computed (the open-path treatment does not apply "
           "to a closed path).")
    if unlogged:
        msg += (f" {' and '.join(unlogged)} {'is' if len(unlogged) == 1 else 'are'} "
                "not among the profile's columns either: name the column that "
                "holds it.")
    out.append(Finding("warning", "closed-path-cell-units-missing", sec, msg))


def _spec_with_unit(key: str) -> str:
    plain = key[3:] if key.startswith(("sa_", "ga_")) else key
    if plain == "path_type":
        return f"{key} (open | closed)"
    unit = SPEC_UNITS.get(plain)
    return f"{key} [{unit}]" if unit else key


def _check_instrument_specs(md: dict, handle: str, sec: str, block: dict,
                            out: list[Finding]) -> None:
    """The completeness contract: every spec the engine reads for the
    instrument's role is declared, by the registry or by this section.

    A named model whose registry entry is incomplete is treated like a
    generic one -- what the entry lacks, the metadata must say -- so a
    placeholder never reaches a correction. Zero is not a value.
    """
    gaps = instrument_gaps(md, handle)
    if not gaps:
        return
    model = str(block.get("model") or "").strip()
    itype = str(block.get("type") or "").strip().lower()
    hint = (" (an integrated instrument declares them with the sa_ / ga_ "
            "prefixes)" if itype == "integrated" else "")
    if not model:
        # The way out is naming the model, not typing its figures: the GHG
        # scrape writes no model for EddyPro's `none` (REPORT-001, finding 3).
        out.append(Finding(
            "error", "instrument-specs-missing", sec,
            "no model is declared: name it (model = a registry name; "
            "docs/CONFIG.md lists them) so the registry supplies its figures, "
            f"or declare {', '.join(_spec_with_unit(g) for g in gaps)} in this "
            f"section{hint}, from the instrument's documentation. Without them "
            "the instrument is not described and its spectral correction and "
            "time-lag geometry would run on zeros."))
        return
    if model.lower() == "custom":
        origin = "model = custom carries no registry entry"
    else:
        entry = lookup_instrument(model, itype)
        status = entry.get("status") or STATUS_INCOMPLETE
        origin = (f"the registry entry for model '{model}' is {status}"
                  if status != STATUS_GENERIC
                  else f"model '{model}' is generic and carries no figures")
    out.append(Finding(
        "error", "instrument-specs-missing", sec,
        f"{origin}: declare {', '.join(_spec_with_unit(g) for g in gaps)} "
        f"in this section{hint}, from the instrument's documentation. "
        "Without them the instrument is not described and its spectral "
        "correction and time-lag geometry would run on zeros."))


def _check_instruments(md: dict, out: list[Finding]) -> None:
    for sec, block in md.items():
        if not sec.startswith("instrument.") or not isinstance(block, dict):
            continue
        handle = sec.split(".", 1)[1]
        if "." in handle:
            # A nested block of an instrument, not an instrument: the
            # per-species nominal lags (``instrument.B.physical_delay.CO2``
            # lands as ``instrument.B.physical_delay = {CO2: ...}``, which
            # compensate_timelag reads as such).
            continue
        itype = str(block.get("type") or "").strip().lower()
        if itype not in _VALID_INSTRUMENT_TYPES:
            out.append(Finding(
                "error", "instrument-type-invalid", sec,
                f"type {itype!r} is not one of "
                f"{sorted(_VALID_INSTRUMENT_TYPES)}"))
            continue
        _check_instrument_tokens(sec, block, out)
        if itype in {"gas_analyzer", "integrated"}:
            _check_gas_path(md, handle, sec, out)
            _check_closed_path_cell(md, handle, sec, out)
        model = str(block.get("model") or "").strip()
        if not model:
            out.append(Finding(
                "info", "instrument-no-model", sec,
                "no model declared; the registry supplies nothing for this "
                "instrument (no diag_rule, no coordinate convention), so "
                "every spec must be declared here"))
        elif model.lower() == "none":
            # EddyPro's token for a model never set, copied by the GHG
            # scrape (ep2fluxit._metadata): an unknown model with a known
            # origin, so the message says where it came from and what to
            # do, and the specs check does not pile on (REPORT-001,
            # finding 3).
            out.append(Finding(
                "error", "instrument-model-unknown", sec,
                "model = none: EddyPro's token for a sonic or analyser whose "
                "model was never set, copied by the GHG scrape. Name the "
                "model (one of the registry's; docs/CONFIG.md lists them), or "
                "model = custom with every spec declared in this section."))
            continue
        else:
            try:
                resolve_instrument_specs(md, handle)
            except ValueError as e:
                out.append(Finding("error", "instrument-model-unknown", sec,
                                   str(e)))
                continue
        _check_instrument_specs(md, handle, sec, block, out)


def _resolve_declared_diag_rule(md: dict, col: str, handle: str):
    """(spec, origin) for ``col``'s diag_rule, or (None, None).

    Mirrors the runtime resolution in ``filter_diagnostic_flags``:
    per-VID override first, else the instrument model's registry entry.
    """
    vid_block = md.get(f"vid.{col}", {})
    if isinstance(vid_block, dict) and vid_block.get("diag_rule") is not None:
        return vid_block.get("diag_rule"), f"vid.{col}"
    try:
        # An integrated instrument's sonic and gas flags have different
        # layouts, so its entry carries sa_diag_rule / ga_diag_rule and the
        # column's role picks one.
        specs = resolve_instrument_specs(md, handle, role=diagnostic_role(col))
    except ValueError:
        return None, None            # model error reported separately
    if specs.get("diag_rule") is not None:
        return specs.get("diag_rule"), f"instrument.{handle} (registry)"
    return None, None


def _check_mass_density_form(col: str, base: str, seen: set, out: list[Finding]) -> None:
    """A ``<SPECIES>_MASS_DENSITY`` VID is refused with the declaration that
    works: the molar-density VID with the mass unit in ``source_units``,
    which onboarding divides by the species' molar mass (``units.py``,
    since 2026-09-13). The mass ratios (MMR, MMF) have no such ingest route
    and are left as they are."""
    from fluxit.species import molar_mass, parse_species_form
    species, form = parse_species_form(base)
    if form != "MMD" or not species:
        return
    key = ("vid-mass-density", col)
    if key in seen:
        return
    seen.add(key)
    mm = molar_mass(species)
    by = (f" (divided by {mm:g} g/mol on ingest)" if mm is not None
          else f" -- and {species} must declare molar_mass in species.ini for that")
    out.append(Finding(
        "error", "vid-mass-density", f"vid.{col}",
        f"'{base}' is a mass density, a form the processing does not read: "
        f"declare the column as {species}_MOLAR_DENSITY with the mass unit it "
        f"is logged in as source_units (mg/m^3, g/m^3), and onboarding "
        f"converts it to a molar density{by}."))


def _check_profile_vids(md: dict, out: list[Finding], ureg=None) -> None:
    ureg = ureg if ureg is not None else _default_ureg()
    profiles = {sec: blk for sec, blk in md.items()
                if sec.startswith("profile.") and isinstance(blk, dict)}
    if not profiles:
        out.append(Finding("error", "profile-missing", "profile",
                           "no [profile.*] section in metadata"))
        return

    referenced: set[str] = set()
    seen: set[tuple[str, str]] = set()     # (code, col) dedup across profiles
    for sec, blk in profiles.items():
        try:
            prof = parse_profile(blk)
        except Exception as e:
            out.append(Finding("error", "profile-invalid", sec,
                               f"profile does not parse: {e}"))
            continue
        for col in prof.get("vids") or []:
            referenced.add(col)
            base = col.split("@", 1)[0]
            handle = col.split("@", 1)[1] if "@" in col else None

            # A mass density is declared as the molar density it becomes on
            # ingest: the store, the thermodynamics and every flux stage
            # know the molar forms only, and a *_MASS_DENSITY column reached
            # the flux stage with no vapour pressure, no dry-air density and
            # so no flux at all (Campbell open paths, REPORT-002 finding 1).
            _check_mass_density_form(col, base, seen, out)

            # A declared unit that does not parse stops onboarding, whatever
            # the variable; the timestamp pseudo-VID's is never parsed.
            if base.upper() != "TIMESTAMP":
                units = _declared_units(md, col)
                key = ("vid-units-invalid", col)
                if units is not None and key not in seen:
                    if not _units_parse(units, ureg):
                        seen.add(key)
                        out.append(Finding(
                            "error", "vid-units-invalid", f"vid.{col}",
                            f"source_units {units!r} is not a unit the engine "
                            "can parse (onboarding would stop on it). Write "
                            "exponents with ^ (mmol/m^3, W/m^2) and "
                            "parts-per-billion as nmol/mol."))
                    else:
                        # Parses, but not into the column's internal unit:
                        # ingest would stop on it (fluxit-286). Same code.
                        why = source_unit_refusal(
                            ureg, vid_to_physical_name(col)[0], units)
                        if why:
                            seen.add(key)
                            out.append(Finding("error", "vid-units-invalid",
                                               f"vid.{col}", why))

            # ``TIMESTAMP@<handle>`` is a pseudo-VID, not an instrument-bound
            # measurement: ``io.load_raw_file_with_profile`` parses it, sets it
            # as the frame's datetime index and removes it from ``vids`` before
            # anything resolves an instrument, and ``run.py`` skips it when it
            # collects output variables. The handle is therefore decorative, so
            # demanding a matching ``[instrument.<handle>]`` section is a false
            # positive — and one that failed the strict gate on 15 of the
            # shipped example configurations. Report it, do not fail on it.
            if base.upper() == "TIMESTAMP":
                if handle is not None and f"instrument.{handle}" not in md:
                    key = ("vid-timestamp-handle", col)
                    if key not in seen:
                        seen.add(key)
                        out.append(Finding(
                            "info", "vid-timestamp-handle", f"vid.{col}",
                            f"timestamp pseudo-variable references instrument "
                            f"'{handle}', which has no [instrument.{handle}] "
                            f"section; the handle is unused — the column is "
                            f"consumed as the datetime index and dropped"))
                continue

            if handle is None:
                if is_science_column(col) or is_diagnostic_column(col):
                    key = ("vid-no-instrument", col)
                    if key not in seen:
                        seen.add(key)
                        out.append(Finding(
                            "error", "vid-no-instrument", f"vid.{col}",
                            f"'{base}' is a "
                            + ("science" if is_science_column(col)
                               else "diagnostic")
                            + " variable and must be associated to an "
                              "instrument (LABEL@HANDLE)"))
                elif is_ambient_column(col):
                    # Known, and legitimately unbound (a co-logged slow
                    # sensor): only its units matter.
                    if _declares_no_units(md, col):
                        key = ("vid-units-missing", col)
                        if key not in seen:
                            seen.add(key)
                            out.append(_units_missing(col, "ambient"))
                else:
                    key = ("vid-auxiliary", col)
                    if key not in seen:
                        seen.add(key)
                        out.append(Finding(
                            "info", "vid-auxiliary", f"vid.{col}",
                            "unknown variable with no instrument "
                            "association; treated as auxiliary "
                            "(carried through, median-only summary)"))
                continue

            if f"instrument.{handle}" not in md:
                key = ("vid-instrument-unknown", col)
                if key not in seen:
                    seen.add(key)
                    out.append(Finding(
                        "error", "vid-instrument-unknown", f"vid.{col}",
                        f"references instrument '{handle}' but there is "
                        f"no [instrument.{handle}] section"))
                continue

            if is_diagnostic_column(col):
                spec, origin = _resolve_declared_diag_rule(md, col, handle)
                if spec is None:
                    key = ("diag-rule-missing", col)
                    if key not in seen:
                        seen.add(key)
                        out.append(Finding(
                            "error", "diag-rule-missing", f"vid.{col}",
                            "diagnostic column has no diag_rule: declare one "
                            f"as an override row 'vid.{col}.diag_rule = "
                            f"<rule>' (or in [vid.{col}] of the base file), "
                            "or for the instrument model in instruments.ini. "
                            "Grammar: nonzero | zero | below X | above X | "
                            "outside LO HI | bitmask MASK EXPECTED -- "
                            "'nonzero' for a word that is 0 when healthy, "
                            "'zero' for the ICOS SA_DIAG convention, "
                            "'bitmask 63 0' for the EC100 sonic word."))
                else:
                    try:
                        parse_diag_rule(spec)
                    except ValueError as e:
                        key = ("diag-rule-malformed", col)
                        if key not in seen:
                            seen.add(key)
                            out.append(Finding(
                                "error", "diag-rule-malformed",
                                f"vid.{col}",
                                f"diag_rule from {origin} does not "
                                f"parse: {e}"))
            elif is_science_column(col) or is_ambient_column(col):
                if _declares_no_units(md, col):
                    key = ("vid-units-missing", col)
                    if key not in seen:
                        seen.add(key)
                        out.append(_units_missing(
                            col, "science" if is_science_column(col) else "ambient"))
            elif not is_instrumental_column(col):
                key = ("vid-auxiliary", col)
                if key not in seen:
                    seen.add(key)
                    out.append(Finding(
                        "info", "vid-auxiliary", f"vid.{col}",
                        "unknown variable; treated as auxiliary "
                        "(carried through, median-only summary)"))

    for sec in md:
        if sec.startswith("vid.") and sec.split(".", 1)[1] not in referenced:
            out.append(Finding(
                "info", "vid-unreferenced", sec,
                "vid block is not referenced by any profile"))


# ── Wind declared on an instrument with no sonic ─────────────────────────

def _column_numbers(positions: list[int]) -> str:
    """1-based numbers of 0-based profile positions, runs as ranges:
    [18, 19, 20, 21] gives 19-22. A profile counts every field of the file,
    a leading row label included, so the number is the file's field."""
    runs: list[list[int]] = []
    for p in sorted(positions):
        if runs and p == runs[-1][1] + 1:
            runs[-1][1] = p
        else:
            runs.append([p, p])
    return ", ".join(str(a + 1) if a == b else f"{a + 1}-{b + 1}" for a, b in runs)


def _columns_word(positions: list[int]) -> str:
    return ("columns " if len(positions) > 1 else "column ") + _column_numbers(positions)


def _vid_block(md: dict, vid: str) -> dict[str, str]:
    """The keys a ``[vid.*]`` section declares, blank ones left out."""
    blk = md.get(f"vid.{vid}")
    if not isinstance(blk, dict):
        return {}
    return {k: str(v).strip() for k, v in blk.items()
            if v is not None and str(v).strip() != ""}


def _instrument_types(md: dict) -> dict[str, str]:
    """handle -> declared type, for every [instrument.<handle>]."""
    out: dict[str, str] = {}
    for sec, blk in md.items():
        if not (sec.startswith("instrument.") and isinstance(blk, dict)):
            continue
        handle = sec.split(".", 1)[1]
        if "." not in handle:
            out[handle] = str(blk.get("type") or "").strip().lower()
    return out


def _check_wind_on_non_anemometer(md: dict, out: list[Finding]) -> None:
    """A wind component or sonic temperature declared on a gas analyser.

    LI-COR's own ``.metadata`` does this: the bench's ghg-week assigns
    columns u, v, w, ts to the LI-7200 beside the same variables on the
    sonic, and the GHG scrape follows it as U@B ... T_SONIC@B. No rule
    decides what they are and nothing is patched: the finding names the
    two ways out as override rows, so the user's choice is recorded in the
    overrides file. A warning, so the run goes on: io.vid_column_type
    does not type an analyser's U as wind in the meantime.
    """
    types = _instrument_types(md)
    sonics = sorted(h for h, t in types.items() if t in _SONIC_TYPES)
    for sec, blk in sorted(md.items()):
        if not (sec.startswith("profile.") and isinstance(blk, dict)):
            continue
        try:
            prof = parse_profile(blk)
        except Exception:  # noqa: BLE001, S112 -- profile-invalid, said by _check_profile_vids
            continue
        tokens = list(prof["columns_raw"])
        on: dict[str, list[int]] = {}
        for i, tok in enumerate(tokens):
            base, _, handle = tok.partition("@")
            kind = types.get(handle)
            if (base in _SONIC_BASES and kind in _VALID_INSTRUMENT_TYPES
                    and kind not in _SONIC_TYPES):
                on.setdefault(handle, []).append(i)
        for handle, positions in sorted(on.items()):
            out.append(_wind_finding(md, sec, prof, tokens, handle, positions, sonics))


def _wind_finding(md: dict, sec: str, prof: dict, tokens: list[str], handle: str,
                  positions: list[int], sonics: list[str]) -> Finding:
    """The finding for one analyser's sonic columns in one profile, with
    its two ways out: the columns ignored, or given to the anemometer that
    also declares them (to each anemometer when none does)."""
    labels = [tokens[i] for i in positions]
    bases = [t.partition("@")[0] for t in labels]
    where = _columns_word(positions)
    names = prof.get("names") or []
    insts = prof.get("name_instruments") or []
    said = ""
    if len(names) == len(tokens):
        said = ", the file's " + ", ".join(names[i] or "?" for i in positions)
        of = (sorted({insts[i] for i in positions if insts[i]})
              if len(insts) == len(tokens) else [])
        if of:
            said += " of " + ", ".join(of)
    model = str((md.get(f"instrument.{handle}") or {}).get("model") or "").strip()
    msg = (f"{', '.join(labels)} ({where} of {sec}{said}) declare wind or sonic "
           f"temperature on instrument {handle}, a gas analyser"
           + (f" ({model})" if model else "")
           + ": only an anemometer measures them.")

    # The anemometers declaring the same variables in the same profile.
    own: dict[str, list[int]] = {}
    for a in sonics:
        hits = [j for j, t in enumerate(tokens)
                if t.partition("@")[2] == a and t.partition("@")[0] in bases]
        if hits:
            own[a] = hits
            msg += (f" Anemometer {a} also declares "
                    f"{', '.join(tokens[j] for j in hits)} ({_columns_word(hits)}).")

    columns_key = f"{sec}.columns"
    ignored = list(tokens)
    for i in positions:
        ignored[i] = PROFILE_IGNORE_TOKEN
    resolutions = [Resolution("ignore", ((columns_key, ", ".join(ignored)),))]
    ways = [f"{PROFILE_IGNORE_TOKEN} in {where} if they are not a sonic's"]
    blocked: list[str] = []
    for a in sorted(own) or sonics:
        moved = list(tokens)
        rows: list[tuple[str, str]] = []
        clash: list[str] = []
        for i, base in zip(positions, bases):
            moved[i] = f"{base}@{a}"
            src = _vid_block(md, f"{base}@{handle}")
            dst = _vid_block(md, f"{base}@{a}")
            if dst and dst != src:
                clash.append(f"[vid.{base}@{a}]")
            elif not dst:
                # The column keeps the description it was declared with.
                rows += [(f"vid.{base}@{a}.{k}", v) for k, v in sorted(src.items())]
        if clash:
            blocked.append(
                f"Giving them to {a} is not offered as an override: "
                f"{', '.join(clash)} differ{'s' if len(clash) == 1 else ''} from "
                f"{handle}'s description of them, and an override cannot remove "
                "a key; edit by hand.")
            continue
        for j in own.get(a, []):
            moved[j] = PROFILE_IGNORE_TOKEN
        resolutions.append(Resolution(
            "reassign", ((columns_key, ", ".join(moved)), *rows), instrument=a))
        way = f"{', '.join(moved[i] for i in positions)} in {where}"
        if own.get(a):
            way += f" and {PROFILE_IGNORE_TOKEN} in {a}'s {_columns_word(own[a])}"
        if rows:
            way += " (with " + ", ".join(f"{k} = {v}" for k, v in rows) + ")"
        ways.append(way + f" if they are {a}'s")
    msg += (f" Say which with an override row of {columns_key}: "
            + "; or ".join(ways) + ".")
    if blocked:
        msg += " " + " ".join(blocked)
    if not sonics:
        msg += (" No anemometer is declared: if they are a sonic's, declare "
                "it as an instrument and give the columns its handle.")
    return Finding("warning", "wind-on-non-anemometer", f"instrument.{handle}",
                   msg, resolutions=tuple(resolutions))


def _declared_units(md: dict, col: str) -> str | None:
    vid_block = md.get(f"vid.{col}", {})
    return _present(vid_block, "source_units") if isinstance(vid_block, dict) else None


def _declares_no_units(md: dict, col: str) -> bool:
    return _declared_units(md, col) is None


def _units_missing(col: str, kind: str) -> Finding:
    return Finding(
        "error", "vid-units-missing", f"vid.{col}",
        f"{kind} variable declares no source_units. Nothing converts it: the "
        "values are carried through as if they were already in FluxIT's "
        "internal SI units, so a CO2 column in umol/mol becomes a mixing "
        "ratio a million times too large, with no further trace. Declare "
        f"source_units for vid.{col}.")


def validate_metadata(md: dict, *, ureg=None) -> ValidationReport:
    """Validate one structured metadata state (``build_md_struct`` shape).

    ``ureg`` is the unit registry the units are checked against: the
    project's (``fluxit.units._build_unit_registry``, which loads its
    ``units.definitions_file``) when the caller has one, else pint's default.
    """
    ureg = ureg if ureg is not None else _default_ureg()
    out: list[Finding] = []
    _check_site(md, out)
    _check_instruments(md, out)
    _check_profile_vids(md, out, ureg)
    _check_wind_on_non_anemometer(md, out)
    _check_biomet_units(md, ureg, out)
    _check_calibration_units(md, out)
    order = {"error": 0, "warning": 1, "info": 2}
    out.sort(key=lambda f: (order[f.level], f.code, f.subject))
    return ValidationReport(findings=out, n_states=1)


# ─────────────────────────────────────────────────────────────────────
# Timeline (md_index) validation
# ─────────────────────────────────────────────────────────────────────

def _iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


_STRUCTURAL_PREFIXES = ("vid.", "profile.", "instrument.")


def validate_md_index(md_index: dict, *, ureg=None, cfg=None) -> ValidationReport:
    """Validate every distinct state of a metadata timeline + transitions.

    States are enumerated at every change-log AND override transition, so a
    user correction (the override layer) is validated exactly like a scraped
    or authored change; override states are labelled as such in the report.

    ``cfg``, the project's settings when the caller has them, adds the
    project file's output units (:func:`validate_output_units`) and the
    units its ``biomet.columns`` declares (:func:`validate_biomet_column_units`).
    """
    from fluxit.metadata import timeline_state_times
    times = timeline_state_times(md_index)
    override_ts = set(md_index.get("override_times") or [])

    # The synthetic "base" state is the metadata in effect just before the
    # first transition. When that transition is at or before the epoch the
    # base covers only t < 1970, which no eddy-covariance record occupies —
    # it is shadowed by construction, and validating it reports errors
    # against a state no slot can ever resolve to. That matters because a
    # whole-record correction in the override layer is dated at the epoch
    # precisely to mean "this was always wrong": without this, such a
    # correction could never clear the error it was written to fix.
    skip_base = bool(times) and times[0] <= 0

    state_ts = ([] if skip_base else [(times[0] - 1) if times else 0]) + list(times)
    state_labels = ([] if skip_base else ["base"]) + [
        _iso(t) + (" (override)" if t in override_ts else "") for t in times]

    merged: dict[tuple, list[str]] = {}
    ordered: list[Finding] = []
    prev_flat: dict | None = None
    transitions: list[Finding] = []
    flats: list[dict] = []

    state_at = md_effective_resolver(md_index)      # the states in time order
    for ts, label in zip(state_ts, state_labels):
        flat = state_at(ts)
        flats.append(flat)
        md = build_md_struct(flat)
        for f in validate_metadata(md, ureg=ureg).findings:
            # The resolutions too: an override row is a key's whole value
            # at that state, so states with another value are another finding.
            key = (f.level, f.code, f.subject, f.message, f.resolutions)
            if key not in merged:
                merged[key] = []
                ordered.append(f)
            merged[key].append(label)

        if prev_flat is not None:
            changed = sorted(
                k for k in set(prev_flat) | set(flat)
                if prev_flat.get(k) != flat.get(k))
            if changed:
                structural = [k for k in changed
                              if k.startswith(_STRUCTURAL_PREFIXES)]
                shown = ", ".join(changed[:8])
                if len(changed) > 8:
                    shown += f", ... (+{len(changed) - 8} more)"
                transitions.append(Finding(
                    "warning" if structural else "info",
                    "transition-structural" if structural else "transition",
                    label,
                    f"{len(changed)} key(s) change at this state: {shown}"))
        prev_flat = flat

    findings = [dataclasses.replace(f, states=tuple(merged[
                    (f.level, f.code, f.subject, f.message, f.resolutions)]))
                for f in ordered] + transitions
    project_ureg = ureg if ureg is not None else _default_ureg()
    findings += validate_output_units(cfg, project_ureg, flats)
    findings += validate_biomet_column_units(cfg, project_ureg, flats)
    order = {"error": 0, "warning": 1, "info": 2}
    findings.sort(key=lambda f: (order[f.level], f.code, f.subject))
    return ValidationReport(findings=findings, n_states=len(state_ts))
