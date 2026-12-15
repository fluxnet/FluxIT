"""Convert an EP GHG metadata file (``.metadata``) to a FluxIT metadata INI."""
from __future__ import annotations

import dataclasses
import math
import pathlib
import re
from typing import Optional

from . import _caveats as cav
from ._common import (
    collect_indexed,
    collect_indexed_all,
    get_float,
    get_int,
    get_str,
    is_truthy,
    read_ep_ini,
)
from fluxit.instruments import STATUS_GENERIC, lookup_instrument
from fluxit.species import parse_species_form, species_names
from ._instruments import (
    _strip_ep_suffix,
    detect_ep_instrument_type,
    detect_ep_path_type,
    ep_path_cm_to_mm,
    ep_path_key_mm,
    map_ep_model,
)
from ._units import SIGNAL_STRENGTH_REPORTED, map_ep_unit, map_ep_variable


# ─────────────────────────────────────────────────────────────────────
# Public result struct
# ─────────────────────────────────────────────────────────────────────
@dataclasses.dataclass
class MetadataConvertResult:
    text: str                                # the rendered FluxIT metadata INI
    instrument_handles: dict[str, str]       # EP model token  → FluxIT handle (A/B/C/...)
    species_to_handle: dict[str, str]        # 'co2'/'h2o'/... → FluxIT handle
    profile_id: str
    sampling_frequency_hz: float | None
    avrg_minutes: int | None                 # file_duration; useful for project conv.
    log: cav.CaveatLog
    # 1-based EP column index → FluxIT ``LABEL@HANDLE`` (or ``"ignore"``).
    # Used by the project converter to translate ``flag<N>_column`` references
    # into per-VID ``diag_rule`` advice in the caveats report.
    column_index_to_label: dict[int, str] = dataclasses.field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────
_HANDLE_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _slug(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", str(s).strip())
    return re.sub(r"_+", "_", s).strip("_")


def _profile_id_from_name(site_name: str) -> str:
    base = _slug(site_name).lower() or "site"
    return f"{base}_v1"


def _ep_pc_time_to_fluxit(pc_time: str) -> str:
    """Map EP ``pc_time_settings`` to FluxIT ``input_timestamp``.

    EP values: ``local`` / ``utc`` / ``standard``. FluxIT values: ``utc`` /
    ``local_standard`` / ``local_civil``. EP ``local`` is "local standard
    time" (no DST shift); ``utc`` is UTC.
    """
    s = (pc_time or "").strip().lower()
    if s == "utc":
        return "utc"
    if s in {"local", "standard", "local_standard"}:
        return "local_standard"
    if s == "civil":
        return "local_civil"
    return "local_standard"


def _ep_tstamp_end_to_fluxit(files_section: dict) -> str:
    """``tstamp_end=1`` → FluxIT ``end``; ``0`` → ``start``."""
    return "end" if is_truthy(files_section.get("tstamp_end")) else "start"


# ─────────────────────────────────────────────────────────────────────
# Instrument writer
# ─────────────────────────────────────────────────────────────────────
def _build_instrument_section(handle: str,
                              ep_block: dict,
                              site_height: float | None,
                              log: cav.CaveatLog) -> tuple[str, str, str]:
    """Render one ``[instrument.<handle>]`` block.

    Returns ``(text, inst_type, fluxit_model)`` so the caller can route gas
    species to the right handle later.
    """
    ep_model = get_str(ep_block, "model")
    # EddyPro's `none` (`instr_1_model=none_1`: the model left unset in the
    # GHG software, US-Jo3 2021-10) is NO model, not a model the registry
    # lacks. Written as `model = custom` it claimed a described instrument
    # and carried EddyPro's placeholder figures for it, and the gate then
    # asked for every figure of a custom sonic (REPORT-001, finding 3). It
    # is written as `model = none`, the token itself: the gate reports it as
    # an unknown model (instrument-model-unknown, the finding the model
    # picker fixes) and says what the token is. Writing no model line is
    # not an option: a key cannot be removed by a change row, so a later
    # state's `none` would silently inherit the earlier state's model.
    undeclared = _strip_ep_suffix(ep_model).strip().lower() in {"", "none"}
    fluxit_model = "" if undeclared else map_ep_model(ep_model)
    inst_type = detect_ep_instrument_type(ep_block)

    lines = [f"[instrument.{handle}]"]
    inst_id = get_str(ep_block, "id")
    if not inst_id:
        # EP sometimes leaves id blank; synthesise from model, else the role.
        inst_id = fluxit_model.upper().replace("_", "-") or inst_type
    lines.append(f"id = {inst_id}")
    lines.append(f"type = {inst_type}")
    # A model FluxIT's registry does not know (other vendors) cannot be
    # written as its name: the validation gate refuses an unknown model. It
    # becomes `model = custom` with the specs EddyPro carries for it -- path
    # lengths (EddyPro stores cm, FluxIT mm) and the response time (EddyPro
    # s, FluxIT ms). Found on CEH's HT8500, AGROFLUX's Metek and the LI-COR
    # CDR sites (2026-09-13). EddyPro's generic_sonic / generic_open_path /
    # generic_closed_path map to FluxIT's generic entries by name, which
    # carry no figures, so they get EddyPro's specs the same way.
    known = lookup_instrument(fluxit_model, inst_type) if fluxit_model else {}
    custom = bool(fluxit_model) and not known
    generic = known.get("status") == STATUS_GENERIC
    if undeclared:
        lines.append("model = none")
        manufacturer = get_str(ep_block, "manufacturer")
        if manufacturer:
            lines.append(f"manufacturer = {manufacturer}")
        log.add(
            "warn", "Instruments", code="instrument-model-unknown",
            subject=f"instrument.{handle}",
            ep_keys=("instr_*_model",),
            ep_values=(ep_model,),
            summary=(f"{handle}: EddyPro declares no model ('{ep_model or ''}'); written "
                     "as model = none, and EddyPro's placeholder path lengths and "
                     f"response time are not copied. Name it ([instrument.{handle}] "
                     "model = a registry name, docs/CONFIG.md lists them) or model = "
                     "custom with its specs; the gate refuses `none` "
                     "(instrument-model-unknown) until then."),
        )
    elif custom or generic:
        lines.append("model = custom" if custom else f"model = {fluxit_model}")
        manufacturer = get_str(ep_block, "manufacturer")
        if manufacturer:
            lines.append(f"manufacturer = {manufacturer}")
        lines.append(f"instrument = {get_str(ep_block, 'model') or fluxit_model}")
        tau = get_float(ep_block, "tau")
        # EddyPro's hpath_length is the sonic's horizontal path and the
        # analyser's transverse dimension; FluxIT names those differently.
        for ep_key in ("vpath_length", "hpath_length"):
            value_cm = get_float(ep_block, ep_key)
            fluxit_key = ep_path_key_mm(ep_key, inst_type)
            if value_cm is not None and fluxit_key is not None:
                lines.append(
                    f"{fluxit_key} = {_fmt_num(ep_path_cm_to_mm(value_cm))}")
        if tau is not None:
            lines.append(f"response_time = {_fmt_num(tau * 1000.0)}")
        what = ("is not in fluxit's instruments.ini; written as model = custom"
                if custom else
                f"is a generic model; written as model = {fluxit_model}")
        log.add(
            "warn", "Instruments",
            code="instrument-model-custom" if custom else "instrument-model-generic",
            subject=f"instrument.{handle}",
            ep_keys=("instr_*_model",),
            ep_values=(get_str(ep_block, "model"),),
            summary=(f"{handle}: EP model '{get_str(ep_block, 'model')}' {what} with "
                     "EddyPro's path lengths and response time (check them, EddyPro "
                     "leaves 1 cm / 0.1 s for a model it does not know)."),
        )
    else:
        lines.append(f"model = {fluxit_model}")

    # Physical placement on the tower.
    height = get_float(ep_block, "height")
    if height is not None:
        lines.append(f"height = {_fmt_num(height)}")
    elif site_height is not None and inst_type == "anemometer":
        # EP often leaves anemometer height on the [Site] section only.
        lines.append(f"height = {_fmt_num(site_height)}")

    # Sonic-only fields.
    if inst_type in {"anemometer", "integrated"}:
        north_offset = get_float(ep_block, "north_offset")
        if north_offset is not None:
            lines.append(f"north_offset = {_fmt_num(north_offset)}")
        wfmt = get_str(ep_block, "wformat")
        if wfmt:
            lines.append(f"wformat = {wfmt}")
        wref = get_str(ep_block, "wref")
        if wref:
            lines.append(f"wref = {wref}")

    # Gas-analyzer fields.
    if inst_type in {"gas_analyzer", "integrated"}:
        path_type = detect_ep_path_type(ep_block, fluxit_model)
        if path_type:
            lines.append(f"path_type = {path_type}")
        for ep_key, fluxit_key in (
            ("tube_length", "tube_length"),
            ("tube_diameter", "tube_inner_diam"),
            ("tube_flowrate", "flow_rate"),
        ):
            val = get_float(ep_block, ep_key)
            if val is not None:
                lines.append(f"{fluxit_key} = {_fmt_num(val)}")
        for ep_key, fluxit_key in (
            ("eastward_separation", "offset_east"),
            ("northward_separation", "offset_north"),
            ("vertical_separation", "offset_vertical"),
        ):
            val = get_float(ep_block, ep_key)
            if val is not None:
                lines.append(f"{fluxit_key} = {_fmt_num(val)}")

    # Electronic delay: EddyPro does not store it on the metadata file (it is
    # a project-side knob), and the .eddypro converter fills it in later when
    # the user provided one. The key is deliberately NOT written here: a
    # zero is a physical claim that moves the nominal time lag of every
    # closed-path analyser, and once written it is indistinguishable from a
    # measured zero. Leaving it absent keeps FluxIT's own handling visible.

    # Flag any unsupported sub-keys for the caveats report.
    handled = {
        "id", "model", "manufacturer", "type", "height", "north_offset",
        "wformat", "wref", "path_type", "tube_length", "tube_diameter",
        "tube_flowrate", "eastward_separation", "northward_separation",
        "vertical_separation", "sw_version", "tau", "hpath_length",
        "vpath_length", "kw", "ko", "kc", "ka",
    }
    extra = {k: v for k, v in ep_block.items() if k not in handled and str(v).strip()}
    if extra:
        log.add(
            "info", "Instruments", code="instrument-fields-ignored",
            subject=f"instrument.{handle}",
            ep_keys=tuple(f"instr_*_{k}" for k in extra),
            ep_values=tuple(extra.values()),
            summary=f"Unrecognised EP instrument fields on {handle} ignored.",
            detail="FluxIT resolves the remaining specs from its instrument database.",
        )

    return "\n".join(lines) + "\n", inst_type, fluxit_model


def _gas_nominal_lag(fluxit_label: str, col: dict
                     ) -> tuple[str, float, float | None, float | None] | None:
    """``(SPECIES, nominal, min, max)`` in s, signed, of a gas column's
    declared time lag (``col_<N>_nom_timelag``, ``_min_``, ``_max_``), or
    None: not a gas of the species registry, no nominal, or all three 0 --
    EddyPro's unset, which its GUI writes for every column. A nominal of 0
    with a window is declared, and carried as 0."""
    species, form = parse_species_form(fluxit_label)
    if not form or species not in species_names():
        return None
    nom = get_float(col, "nom_timelag")
    lo, hi = get_float(col, "min_timelag"), get_float(col, "max_timelag")
    if nom is None or not math.isfinite(nom) or not any(v for v in (nom, lo, hi)):
        return None
    return species, nom, lo, hi


def _nominal_lag_lines(by_gas: dict[str, tuple]) -> list[str]:
    """An instrument's ``physical_delay.<GAS>`` lines (ms, signed) for the
    lags its gases' columns declare: the nominal is the gas's whole lag,
    as FluxIT's nominal is electronic_delay + physical_delay and the
    converter writes no electronic delay. EddyPro's min/max window goes in
    a comment above it: FluxIT places its own window round the nominal
    (compensate_timelag.search_window_s)."""
    lines: list[str] = []
    for species, (idx, nom, lo, hi) in sorted(by_gas.items()):
        if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi):
            lines.append(f"; {species} (column {idx}): EddyPro's time-lag window "
                         f"{_fmt_num(lo * 1000.0)} to {_fmt_num(hi * 1000.0)} ms")
        lines.append(f"physical_delay.{species} = {_fmt_num(nom * 1000.0)}")
    return lines


def _fmt_num(x: float) -> str:
    """Render a float compactly (drop trailing zeroes; integers as int)."""
    if x is None:
        return ""
    if isinstance(x, int) or float(x).is_integer():
        return str(int(x))
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return s if s else "0"


# ─────────────────────────────────────────────────────────────────────
# Variable / column writer
# ─────────────────────────────────────────────────────────────────────

# Raw-file header tokens that can resolve columns the EP metadata marks
# ``not_numeric``. EP metadata cannot express the sonic diagnostic of the
# ICOS raw format (there is no EP variable for it, so operators mark the
# column not_numeric), which silently drops a live QC input: SA_DIAG == 0
# raises SevErr on all four fluxes in the Vitale et al. 2020 scheme.
_HEADER_RESOLVABLE = {"SA_DIAG": "anemometer", "GA_DIAG": "gas_analyzer"}


def _handle_for_inst_type(ep_inst_to_handle: dict[str, str],
                          ep_inst_to_type: dict[str, str],
                          wanted: str) -> tuple[str, str] | None:
    """(handle, ep-instrument-token) of the first instrument of ``wanted``
    type (``integrated`` matches either); None if the site has none."""
    cands = []
    for inst, handle in ep_inst_to_handle.items():
        t = ep_inst_to_type.get(inst, "")
        if t == wanted or t == "integrated":
            cands.append((handle, inst))
    if not cands:
        return None
    return sorted(cands)[0]


_SEP_CHARS = {"comma": ",", "semicolon": ";", "tab": "\t", "space": " "}


def _read_raw_header(raw_sample: str | pathlib.Path, sep_name: str,
                     header_rows: int, log: cav.CaveatLog) -> list[str] | None:
    """First line of a sample raw file, split into column tokens."""
    if header_rows < 1:
        log.add("warn", "Profile columns", code="raw-sample-no-header",
                subject="raw sample",
                summary="--raw-sample given but the EP metadata declares "
                        "header_rows=0; header resolution skipped.")
        return None
    try:
        with open(pathlib.Path(raw_sample), "r", encoding="utf-8",
                  errors="replace") as fh:
            line = fh.readline()
    except OSError as e:
        log.add("warn", "Profile columns", code="raw-sample-unreadable",
                subject="raw sample",
                summary=f"--raw-sample unreadable ({e}); header resolution skipped.")
        return None
    sep_char = _SEP_CHARS.get(sep_name, ",")
    return [t.strip().lstrip("#").strip()
            for t in line.rstrip("\r\n").split(sep_char)]


def _columns_and_vids(file_descr: dict,
                      ep_inst_to_handle: dict[str, str],
                      ep_inst_to_type: dict[str, str],
                      ep_inst_to_model: dict[str, str],
                      log: cav.CaveatLog,
                      raw_header: list[str] | None = None,
                      profile_id: str = "",
                      nominal_lags: dict[str, dict[str, tuple]] | None = None,
                      ) -> tuple[list[str], list[str],
                                 dict[str, str], dict[int, str]]:
    """Walk EP ``col_<N>_*`` items in numeric order.

    ``nominal_lags``, when given, is filled with each gas's declared time
    lag: ``{handle: {SPECIES: (column index, nominal, min, max)}}``, in s
    and signed (``_gas_nominal_lag``), the first column of a gas on an
    analyser winning.

    Returns
    -------
    column_names : list[str]
        The FluxIT column sequence for the ``[profile.<id>]`` ``columns =`` line.
        Includes ``ignore`` placeholders for EP ``not_numeric`` columns.
    vid_blocks : list[str]
        Rendered ``[vid.X@Y]`` sections (one per non-ignored column).
    species_to_handle : dict[str, str]
        Map of ``co2/h2o/ch4/n2o`` → FluxIT handle of the analyzer that measured it.
        Used by the project-file converter to translate per-species settings.
    column_index_to_label : dict[int, str]
        1-based EP column index → FluxIT ``LABEL@HANDLE`` (or ``"ignore"``).
        Used by the project converter to resolve ``flag<N>_column`` references.
    """
    cols = collect_indexed_all(file_descr, "col")
    column_names: list[str] = []
    vid_blocks: list[str] = []
    species_to_handle: dict[str, str] = {}
    column_index_to_label: dict[int, str] = {}
    seen_labels: dict[str, int] = {}
    # Columns dropped, said once each as a list after the walk: one note
    # per column buried the rest (Kronenhof: 9 of 38 notes).
    not_read: list[tuple[int, str]] = []        # no FluxIT equivalent
    not_numeric: list[tuple[int, str]] = []     # EddyPro's not_numeric

    for idx in sorted(cols):
        col = cols[idx]
        ep_var = get_str(col, "variable")
        ep_inst = get_str(col, "instrument")
        ep_mt = get_str(col, "measure_type")
        ep_unit_in = get_str(col, "unit_in")

        handle = ep_inst_to_handle.get(ep_inst, "A")
        inst_type = ep_inst_to_type.get(ep_inst, "anemometer")

        fluxit_label = map_ep_variable(ep_var, ep_mt, inst_type)
        from_header = False     # SA_DIAG resolved from an ICOS raw-file header
        if fluxit_label == "SOS":
            log.add(
                "info", "Variables", code="speed-of-sound",
                subject=f"vid.SOS@{handle}", columns=((idx, ep_var),),
                ep_keys=(f"col_{idx}_variable",),
                ep_values=(ep_var,),
                summary=(f"Column {idx}: the sonic logs the speed of sound, written as "
                         f"SOS@{handle} (m/s). FluxIT derives T_SONIC@{handle} = "
                         "SOS^2 / 403 K from it at the start of the raw pipeline, as "
                         "EddyPro does on read; the output's T_SONIC_SOURCE says "
                         "'derived_sos' on those slots."),
            )
        if fluxit_label is None:
            # not_numeric or unrecognised. Before dropping the column, try
            # the raw-file header: EP metadata carries no information for
            # not_numeric columns, but ICOS raw files name them (SA_DIAG).
            pos0 = len(column_names)  # 0-based position of this column
            token = ""
            if raw_header is not None and pos0 < len(raw_header):
                token = raw_header[pos0].strip().strip('"').strip().upper()
            wanted_type = _HEADER_RESOLVABLE.get(token)
            resolved = (_handle_for_inst_type(ep_inst_to_handle,
                                              ep_inst_to_type, wanted_type)
                        if wanted_type else None)
            if resolved is not None:
                handle, ep_inst = resolved
                inst_type = wanted_type
                fluxit_label = token
                ep_unit_in = "dimensionless"
                from_header = True
                log.add(
                    "info", "Profile columns", code="column-from-header",
                    subject=f"vid.{fluxit_label}@{handle}", columns=((idx, ep_var),),
                    ep_keys=(f"col_{idx}_variable",),
                    ep_values=(ep_var,),
                    summary=(f"Column {idx} ('{ep_var}') resolved to "
                             f"{fluxit_label}@{handle} from the raw-file "
                             "header (--raw-sample)."),
                )
                # fall through to the normal VID path below
            else:
                column_names.append("ignore")
                column_index_to_label[int(idx)] = "ignore"
                if ep_var.lower() in SIGNAL_STRENGTH_REPORTED:
                    primary = SIGNAL_STRENGTH_REPORTED[ep_var.lower()]
                    log.add(
                        "info", "Profile columns", code="signal-strength-not-declared",
                        subject=f"vid.SIGNAL_STRENGTH@{handle}", columns=((idx, ep_var),),
                        ep_keys=(f"col_{idx}_variable",),
                        ep_values=(ep_var,),
                        summary=(f"Column {idx} ('{ep_var}'): FluxIT keeps one signal "
                                 f"strength per instrument, declared from '{primary}' as "
                                 f"SIGNAL_STRENGTH@{handle}; this one is not declared."),
                        detail="aqueduct/DECISIONS.md 381: per-gas signal strengths are not in the vocabulary.",
                    )
                elif ep_var.lower() == "ignore":
                    pass    # EddyPro's own word for a column it skips: nothing to say
                elif ep_var and ep_var.lower() != "not_numeric":
                    not_read.append((int(idx), ep_var))
                else:
                    not_numeric.append((int(idx), ep_var))
                continue

        full_label = f"{fluxit_label}@{handle}"
        # De-duplicate identical labels (e.g., two cell temperatures on
        # the same analyzer — EP allows this, FluxIT does not).
        if full_label in seen_labels:
            seen_labels[full_label] += 1
            log.add(
                "warn", "Profile columns", code="column-duplicate",
                subject=f"vid.{full_label}", columns=((idx, ep_var),),
                ep_keys=(f"col_{idx}_variable",),
                ep_values=(ep_var,),
                summary=f"Duplicate column '{full_label}' (seen {seen_labels[full_label]} times); only the first is kept.",
            )
            column_names.append("ignore")
            column_index_to_label[int(idx)] = "ignore"
            continue
        seen_labels[full_label] = 1

        column_names.append(full_label)
        column_index_to_label[int(idx)] = full_label

        fluxit_unit = map_ep_unit(ep_unit_in)
        if not str(ep_unit_in or "").strip():
            if fluxit_label == "SIGNAL_STRENGTH":
                fluxit_unit = "percent"         # the LI-7200 reports it as a percentage
            elif fluxit_label.endswith("_DIAG"):
                fluxit_unit = "dimensionless"
        block = [f"[vid.{full_label}]"]
        block.append(f"source_units = {fluxit_unit}")
        # ICOS raw files carry the sonic diagnostic as SA_DIAG with the
        # convention "0 = error state" (what RFlux counts). FluxIT never
        # infers a diagnostic policy from the name, so declare it -- for the
        # header-resolved column only: a sonic diagnostic EddyPro declares
        # (anemometer_diagnostic) screens by its model's rule in
        # instruments.ini, and the caveat below says when the model has none.
        if fluxit_label == "SA_DIAG" and from_header:
            block.append("diag_rule = zero")
            log.add(
                "info", "Diagnostics", code="diag-rule-declared",
                subject=f"vid.{full_label}", columns=((idx, ep_var),),
                ep_keys=(f"col_{idx}_variable",),
                ep_values=(ep_var,),
                summary=(f"'{full_label}': declared 'diag_rule = zero' "
                         "(ICOS convention: SA_DIAG reads 0 in the error "
                         "state)."),
            )
        # Per-column linear conversions are not consumed by FluxIT at ingest.
        # Flag one EddyPro would apply: a and b mean nothing unless
        # col_<N>_conversion selects one (_ep_scaling).
        scaling = _ep_scaling(col)
        if scaling:
            log.add(
                "manual", "Profile columns", code="column-scaling",
                subject=f"vid.{full_label}", columns=((idx, ep_var),),
                ep_keys=(f"col_{idx}_conversion", f"col_{idx}_a_value",
                         f"col_{idx}_b_value"),
                ep_values=(get_str(col, "conversion"), get_str(col, "a_value"),
                           get_str(col, "b_value")),
                summary=f"Column {idx} ('{ep_var}') has linear scaling ({scaling}); apply it before ingest.",
            )
        # Diagnostic columns need a screening policy. fluxit resolves it from
        # the instrument registry at runtime; if the model declares none (and
        # there is no per-VID override to hand-write), the column is fail-safe
        # *unfiltered* — flag it so the user can declare a rule if they want
        # screening. Same treatment as other untranslatable EP settings.
        if fluxit_label.endswith("_DIAG"):
            fluxit_model = ep_inst_to_model.get(ep_inst, "")
            reg = lookup_instrument(fluxit_model, inst_type) if fluxit_model else {}
            if not reg.get("diag_rule"):
                log.add(
                    "manual", "Diagnostics", code="diag-rule-missing",
                    subject=f"vid.{full_label}", columns=((idx, ep_var),),
                    ep_keys=(f"col_{idx}_variable",),
                    ep_values=(ep_var,),
                    summary=(f"Diagnostic column '{full_label}': model "
                             f"'{fluxit_model or '?'}' declares no diag_rule in "
                             "instruments.ini; the column is declared and the "
                             "rule is yours to give."),
                    detail=(
                        "The metadata gate refuses the pair (diag-rule-missing) "
                        "until a rule is declared: add it to "
                        f"[vid.{full_label}] in the FluxIT metadata or as an "
                        f"override row 'vid.{full_label}.diag_rule = <rule>' -- "
                        "nonzero | zero | below X | above X | outside LO HI | "
                        "bitmask MASK EXPECTED, from the instrument's manual -- "
                        "or declare one for the model in instruments.ini. "
                        "No rule is invented from the variable's name."
                    ),
                )
        vid_blocks.append("\n".join(block) + "\n")

        if nominal_lags is not None:
            declared = _gas_nominal_lag(fluxit_label, col)
            if declared is not None:
                nominal_lags.setdefault(handle, {}).setdefault(
                    declared[0], (int(idx), *declared[1:]))

        # Track gas-species → handle mapping.
        v = ep_var.lower()
        if v in {"co2", "h2o", "ch4", "n2o", "gas4"} and v not in species_to_handle:
            species_to_handle[v] = handle

    if not_read:
        listed = ", ".join(f"{i} ('{n}')" for i, n in not_read)
        log.add(
            "warn", "Profile columns", code="columns-not-read",
            subject=f"profile.{profile_id}", columns=not_read,
            ep_keys=tuple(f"col_{i}_variable" for i, _n in not_read),
            ep_values=tuple(n for _i, n in not_read),
            summary=(f"Column {listed} has no FluxIT equivalent; ignored."
                     if len(not_read) == 1 else
                     f"{len(not_read)} columns have no FluxIT equivalent; "
                     f"ignored: {listed}."),
        )
    if not_numeric:
        listed = ", ".join(str(i) for i, _n in not_numeric)
        log.add(
            "warn", "Profile columns", code="columns-not-numeric",
            subject=f"profile.{profile_id}", columns=not_numeric,
            ep_keys=tuple(f"col_{i}_variable" for i, _n in not_numeric),
            ep_values=tuple(n for _i, n in not_numeric),
            summary=((f"Column {listed} is 'not_numeric' in the EP metadata "
                      "and was DROPPED." if len(not_numeric) == 1 else
                      f"Columns {listed} are 'not_numeric' in the EP metadata "
                      "and were DROPPED.")
                     + " ICOS raw files often carry the sonic diagnostic "
                       "(SA_DIAG) in such columns — a live QC input (SevErr "
                       "source in the Vitale et al. 2020 scheme)."),
            detail=("Re-run with --raw-sample <one raw data file> "
                    "so the converter can resolve the column from "
                    "the file header, or map it by hand in the "
                    "generated profile."),
        )

    return column_names, vid_blocks, species_to_handle, column_index_to_label


def file_column_names(file_descr: dict, prefix_tokens: int = 0
                      ) -> tuple[list[str], list[str]]:
    """The file's own names for the profile's columns, from the EddyPro
    description alone: ``(names, instruments)``, one entry per ``columns``
    token, in the same order.

    A column is named by its ``col_<N>_variable`` and its instrument by
    ``col_<N>_instrument``, as the operator set them in EddyPro; the
    ``prefix_tokens`` leading tokens of a data row (the DATA of a ``.ghg``
    data member) are named by ``data_label``, with no instrument. Never the
    data file's own header line: for a GHG archive the ``.metadata`` is the
    description (Grey, 2026-11-04).
    """
    cols = collect_indexed_all(file_descr, "col")
    label = (get_str(file_descr, "data_label") or "").strip()
    if label.lower() in {"not set", "none"}:
        label = ""
    names = [label] * prefix_tokens
    instruments = [""] * prefix_tokens
    for idx in sorted(cols):
        names.append(get_str(cols[idx], "variable"))
        instruments.append(get_str(cols[idx], "instrument"))
    return names, instruments


def _profile_list(tokens: list[str]) -> str:
    """A positional list for a profile key: an unnamed position stays an
    empty token, so the list stays aligned with ``columns``."""
    return ", ".join(tokens)


# EddyPro's linear conversions (read_metadata_file.f90: any other token is
# 'none'; define_all_var_set.f90 LinearConversion applies them).
_EP_LINEAR_CONVERSIONS = ("gain_offset", "zero_fullscale")


def _ep_scaling(col: dict) -> str | None:
    """The linear conversion EddyPro applies to a column, in words, or None.

    ``col_<N>_a_value`` and ``_b_value`` mean something only when
    ``col_<N>_conversion`` is ``gain_offset`` (x -> a*x + b) or
    ``zero_fullscale`` (x in [min, max] -> [a, b]); with ``none`` -- every
    LI-COR column, where EddyPro writes a=0 b=0 -- EddyPro applies nothing
    and neither is there anything to say. An identity conversion
    (gain_offset 1/0, zero_fullscale with [a, b] = [min, max]) is none.
    """
    conv = get_str(col, "conversion").lower()
    if conv not in _EP_LINEAR_CONVERSIONS:
        return None
    a_val = get_float(col, "a_value")
    b_val = get_float(col, "b_value")
    if conv == "gain_offset":
        if a_val == 1.0 and b_val == 0.0:
            return None
        return f"gain_offset, a={a_val}, b={b_val}"
    lo = get_float(col, "min_value")
    hi = get_float(col, "max_value")
    if a_val is not None and a_val == lo and b_val is not None and b_val == hi:
        return None
    return f"zero_fullscale, {lo}..{hi} -> {a_val}..{b_val}"


# ─────────────────────────────────────────────────────────────────────
# Driver
# ─────────────────────────────────────────────────────────────────────
def convert_metadata(ep_metadata_path: str | pathlib.Path,
                     *,
                     site_id_override: str | None = None,
                     raw_sample: str | pathlib.Path | None = None,
                     data_row_prefix_tokens: int = 0,
                     carry_nominal_lags: bool = True,
                     ) -> MetadataConvertResult:
    """Read an EP ``.metadata`` file and render the FluxIT equivalent.

    ``raw_sample``: optional path to one raw data file; its header names
    resolve columns the EP metadata marks ``not_numeric`` (e.g. the ICOS
    ``SA_DIAG`` sonic diagnostic, which EP metadata cannot express).

    ``data_row_prefix_tokens``: leading per-row tokens the physical file
    carries that the EP column description does not count. The ``.data``
    member of a ``.ghg`` archive prefixes every row with a literal ``DATA``
    token, so the GHG scrape passes 1; the emitted profile then declares
    that many leading IGNORE columns and a matching ``expected_cols``, and
    the payload reads as the plain delimited text it is.

    ``carry_nominal_lags``: write each gas column's declared time lag as
    ``physical_delay.<GAS>`` (``_nominal_lag_lines``). The GHG scrape
    passes False: a ``.ghg`` archive's nominal is the logging software's
    own transit estimate from that file's measured flow, not a declaration,
    and it differs in every archive (73.6-75.4 ms at the GHG week), so it
    would make a metadata state per half-hour, and the time-lag assessment
    cuts its periods at each.
    """
    p = pathlib.Path(ep_metadata_path)
    sections = read_ep_ini(p)
    log = cav.CaveatLog()

    site = sections.get("Site", {}) or sections.get("site", {})
    timing = sections.get("Timing", {}) or sections.get("timing", {})
    files = sections.get("Files", {}) or sections.get("files", {})
    instruments = sections.get("Instruments", {}) or sections.get("instruments", {})
    file_descr = sections.get("FileDescription", {}) or sections.get("filedescription", {})

    site_id = site_id_override or get_str(site, "site_id") or get_str(site, "site_name") or p.stem
    site_name = get_str(site, "site_name") or site_id
    profile_id = _profile_id_from_name(site_id)

    # ── [Site] ────────────────────────────────────────────────────────
    site_lines = ["[Site]"]
    site_lines.append(f"name = {site_name}")
    for ep_key, fluxit_key in (("latitude", "latitude"),
                           ("longitude", "longitude")):
        v = get_str(site, ep_key)
        if v:
            site_lines.append(f"{fluxit_key} = {v}")
    # altitude: EP uses -9999 (and similar) as a "missing" sentinel. Passing it
    # through would make FluxIT's barometric-pressure fallback yield absurd pressure
    # (-9999 m -> ~343 kPa -> rho ~4.2 -> ~3.4x inflation of every density-
    # bearing flux). Treat altitude <= -1000 m (or unparseable) as missing and
    # omit elevation so FluxIT uses its sea-level default — mirror the
    # displacement_height=0 omit.
    alt = get_str(site, "altitude")
    if alt:
        try:
            alt_f = float(alt)
        except ValueError:
            alt_f = None
        if alt_f is not None and alt_f > -1000.0:
            site_lines.append(f"elevation = {alt}")
        else:
            log.add(
                "info", "Site", code="site-elevation-missing", subject="Site.elevation",
                ep_keys=("altitude",),
                ep_values=(alt,),
                summary="EP altitude is a missing sentinel (<= -1000 m); "
                        "elevation omitted so FluxIT uses its sea-level default.",
                detail=(
                    "EP uses -9999 (and similar) as a 'missing altitude' "
                    "sentinel. Passing it through would make FluxIT's "
                    "barometric-pressure fallback produce absurd pressure "
                    "(and ~3.4x inflate every density-bearing flux). The "
                    "converter omitted elevation; set a real elevation in the "
                    "FluxIT metadata if one is known."
                ),
            )
    canopy = get_str(site, "canopy_height")
    if canopy:
        site_lines.append(f"canopy_height = {canopy}")
    # displacement_height: EP treats 0 as the "auto-estimate as 0.67 ×
    # canopy_height" sentinel, not a literal zero; FluxIT takes 0 literally
    # (per docs/EP_DIFFERENCES.md §7h). So omit the key on 0 (FluxIT then applies
    # its own 0.67 × canopy_height default, matching EP) and pass any real
    # nonzero value through verbatim.
    disp = get_str(site, "displacement_height")
    if disp:
        try:
            disp_f = float(disp)
        except ValueError:
            disp_f = None
        if disp_f == 0.0:
            log.add(
                "info", "Site", code="displacement-estimated",
                subject="Site.displacement_height",
                ep_keys=("displacement_height",),
                ep_values=(disp,),
                summary="EP displacement_height=0 (auto sentinel) omitted; FluxIT auto-estimates 0.67 × canopy_height.",
                detail=(
                    "EP treats displacement_height=0 as 'auto-estimate as "
                    "0.67 × canopy_height', not a literal zero. The converter "
                    "omitted the key from the FluxIT metadata so FluxIT applies its "
                    "own 0.67 × canopy_height default, matching EP. No action needed."
                ),
            )
            # key intentionally omitted from site_lines
        elif disp_f is not None:
            site_lines.append(f"displacement_height = {disp}")
    rough = get_float(site, "roughness_length")
    if rough is not None and rough != 0.0:
        site_lines.append(f"roughness_length = {_fmt_num(rough)}")

    # ── [Timing] / [Files] derived fields ─────────────────────────────
    freq = get_float(timing, "acquisition_frequency")
    if freq is not None:
        site_lines.append(f"sampling_frequency = {_fmt_num(freq)}")
    # How long a raw file lasts, in minutes, as [Site] file_duration takes it.
    # Left out when the .metadata declares none (or not a positive number):
    # FluxIT then assumes 30 minutes and says so, which is the truth.
    file_minutes = get_float(timing, "file_duration")
    if file_minutes is not None and math.isfinite(file_minutes) and file_minutes > 0:
        site_lines.append(f"file_duration = {_fmt_num(file_minutes)}")
    pc_time = _ep_pc_time_to_fluxit(get_str(timing, "pc_time_settings"))
    site_lines.append(f"input_timestamp = {pc_time}")
    site_lines.append(f"input_timestamp_reference = {_ep_tstamp_end_to_fluxit(files)}")
    site_lines.append("magnetic_offset = 0  ; override from .eddypro mag_dec if available")

    # site measurement_height: EP doesn't have a dedicated key; we leave
    # FluxIT to fall through to the per-instrument anemometer height.

    # ── Instruments ───────────────────────────────────────────────────
    # Group the [Instruments] section by index.
    inst_indexed = collect_indexed_all(instruments, "instr")
    inst_blocks: list[str] = []
    block_of_handle: dict[str, int] = {}
    ep_inst_to_handle: dict[str, str] = {}
    ep_inst_to_type: dict[str, str] = {}
    ep_inst_to_model: dict[str, str] = {}
    for n, idx in enumerate(sorted(inst_indexed)):
        if n >= len(_HANDLE_LETTERS):
            log.add("manual", "Instruments", code="instruments-dropped",
                    subject="Instruments",
                    summary=f"More than {len(_HANDLE_LETTERS)} instruments — extra ones dropped.")
            break
        handle = _HANDLE_LETTERS[n]
        block = inst_indexed[idx]
        # site fallback for height (only sonics typically use this)
        ep_height = get_float(block, "height")
        text, inst_type, fluxit_model = _build_instrument_section(
            handle, block, ep_height, log,
        )
        block_of_handle[handle] = len(inst_blocks)
        inst_blocks.append(text)
        # Map EP model token (e.g. ``hs_50_1``) to handle so column
        # references resolve correctly.
        ep_model_token = get_str(block, "model")
        if ep_model_token:
            ep_inst_to_handle[ep_model_token] = handle
            ep_inst_to_type[ep_model_token] = inst_type
            ep_inst_to_model[ep_model_token] = fluxit_model

    # ── Variables / columns / profile ─────────────────────────────────
    sep = (get_str(file_descr, "separator") or get_str(files, "end_of_line") or "comma").lower()
    if sep in {"crlf", "lf", ""}:
        sep = "comma"
    raw_header = None
    if raw_sample is not None:
        raw_header = _read_raw_header(raw_sample, sep,
                                      get_int(file_descr, "header_rows", 1), log)
    nominal_lags: dict[str, dict[str, tuple]] = {}
    column_names, vid_blocks, species_to_handle, column_index_to_label = _columns_and_vids(
        file_descr, ep_inst_to_handle, ep_inst_to_type, ep_inst_to_model, log,
        raw_header=raw_header, profile_id=profile_id,
        nominal_lags=nominal_lags if carry_nominal_lags else None,
    )
    # Each gas's declared time lag, signed, on its analyser's block
    # (fluxit-242): negative where the records lead w by a fixed offset.
    for handle, by_gas in nominal_lags.items():
        if handle in block_of_handle:
            k = block_of_handle[handle]
            inst_blocks[k] += "\n".join(_nominal_lag_lines(by_gas)) + "\n"
    # EddyPro's data_label names the token that starts every data row and is
    # not one of the counted columns: the DATA of a .ghg data member (54
    # fields against 53 columns at AGROFLUX and KAPITI, 2026-09 campaign).
    # The GHG scrape passes the count explicitly; a converted GHG project
    # gets it from the label.
    data_label = (get_str(file_descr, "data_label") or "").strip()
    if data_row_prefix_tokens == 0 and data_label and data_label.lower() not in {"not set", "none"}:
        data_row_prefix_tokens = 1
        log.add("info", "Profile columns", code="data-row-label",
                subject=f"profile.{profile_id}",
                ep_keys=("data_label",), ep_values=(data_label,),
                summary=f"Every data row starts with the label {data_label!r} (EddyPro data_label); "
                        "a leading IGNORE column was added for it.")
    if data_row_prefix_tokens > 0:
        column_names = (["IGNORE"] * data_row_prefix_tokens) + column_names
    expected_cols = len(column_names)
    profile_lines = [f"[profile.{profile_id}]"]
    profile_lines.append(f"separator = {sep}")
    profile_lines.append(f"header_rows = {get_int(file_descr, 'header_rows', 1)}")
    profile_lines.append("encoding = utf-8")
    profile_lines.append(f"columns = {', '.join(column_names)}")
    profile_lines.append(f"expected_cols = {expected_cols}")
    # The file's own names for those columns, as EddyPro's description has
    # them, so a reader names a column as the operator sees it. Positional,
    # beside columns; read by nothing in the processing.
    names, name_instruments = file_column_names(file_descr, data_row_prefix_tokens)
    listable = not any(set(n) & set(",;#") for n in names + name_instruments)
    if len(names) == expected_cols and any(names) and listable:
        profile_lines.append(f"names = {_profile_list(names)}")
        if any(name_instruments):
            profile_lines.append(f"name_instruments = {_profile_list(name_instruments)}")

    # ── Assemble ──────────────────────────────────────────────────────
    parts: list[str] = []
    parts.append(cav.render_inline_block(log, source=str(p)))
    parts.append("\n".join(site_lines) + "\n")
    parts.append("\n".join(inst_blocks))
    parts.append("\n".join(vid_blocks))
    parts.append("\n".join(profile_lines) + "\n")
    parts.append(f"[metadata.defaults]\nprofile_id = {profile_id}\n")

    text = "\n".join(p_ for p_ in parts if p_)

    return MetadataConvertResult(
        text=text,
        instrument_handles={k: v for k, v in ep_inst_to_handle.items()},
        species_to_handle=species_to_handle,
        profile_id=profile_id,
        sampling_frequency_hz=freq,
        avrg_minutes=get_int(timing, "file_duration", 30) or 30,
        log=log,
        column_index_to_label=column_index_to_label,
    )
