"""Validate a metadata pair formally, without raw data.

Two layers, one report. First the **files themselves** -- what a converter
written from someone's own records gets wrong before any state is resolved:
a section the engine does not know, a key it does not read (a typo), a value
that is not the number the schema says, a change-log row whose timestamp is
an epoch integer or does not parse, two rows for one key at one instant with
different values, a blank value (read as "unchanged": a key cannot be
removed), a row that changes nothing. Then the **timeline gate**
(``metadata_validation.validate_md_index``): every distinct state of base +
changes + overrides and every transition, as the pipeline checks them at the
start of every command. Whether the metadata describes the raw files is the
pre-flight's question (``fluxit.run preflight``), not this one's.

::

    python -m fluxit.validate_metadata --base metadata.ini \\
        [--changes changes.csv --changes-format long] \\
        [--overrides overrides.csv --overrides-format long] [--json]
    python -m fluxit.validate_metadata --project-settings project.ini [--json]

Exit 0 with no error, 2 with errors, 1 when a file could not be read.
Guide: docs/metadata/README.md.
"""

from __future__ import annotations

import argparse
import configparser
import difflib
import json
import pathlib
import sys
from typing import Any, Iterable

import pandas as pd

from fluxit.config import _resolve_path
from fluxit.metadata import (
    OVERRIDE_RELEASE_TOKEN,
    _lookup_type,
    _same_value,
    build_md_index,
    is_override_release,
    load_metadata_base_ini,
    load_metadata_changes,
    load_metadata_types,
    md_effective_resolver,
)
from fluxit.metadata_validation import Finding, ValidationReport, validate_md_index

# ── The keys the engine reads, by section kind ──────────────────────────
# Kept here, in one place, from the readers: metadata.py, metadata_validation.py,
# instruments.py, timeline.py, calibration.py, biomet.py, onboard_biomet.py,
# the raw steps (compensate_timelag's per-species delays). A key not listed
# is carried through and never read -- a warning, since it is most often a
# misspelling of one that is. Each is described, with its unit and accepted
# values, in metadata_keys.toml (fluxit.metadata_keys); a key added here is
# added there too, or tests/test_metadata_keys.py fails.

SITE_KEYS = {
    "name", "latitude", "longitude", "elevation", "utc_offset",
    "input_timestamp", "input_timestamp_offset", "input_timestamp_reference",
    "file_name_template",
    "file_duration", "sampling_frequency", "measurement_height",
    "canopy_height", "displacement_height", "roughness_length",
    "magnetic_offset", "logger_swver",
}
INSTRUMENT_KEYS = {
    # ``instrument``: the unit's own model name, echoed to the output as
    # BADM_INST_MODEL_SA / BADM_INST_MODEL_GA_<gas> in place of ``model``
    # (output_badm.py); the GHG scrape writes EddyPro's token there when
    # ``model`` is custom or generic.
    "id", "type", "model", "instrument", "manufacturer", "height", "north_offset",
    "wformat", "wref", "electronic_delay", "physical_delay", "tube_length",
    "tube_inner_diam", "flow_rate", "path_length", "hpath_length",
    "path_width", "response_time", "bandwidth", "cell_pressure", "diag_rule", "path_type",
    "allow_openpath_mr", "offset_u", "offset_v", "offset_w", "offset_east",
    "offset_north", "offset_vertical", "angle_frame",
    # the integrated instrument's two roles
    "sa_path_length", "sa_hpath_length", "sa_response_time", "sa_diag_rule",
    "ga_path_length", "ga_path_width", "ga_response_time", "ga_bandwidth",
    "ga_diag_rule",
}
VID_KEYS = {"source_units", "format", "diag_rule",
            "cal_raw_units", "cal_gain", "cal_offset"}
# ``names`` / ``name_instruments``: the file's own names for the columns,
# positional, read by nothing in the processing (metadata.profile_names).
PROFILE_KEYS = {"separator", "header_rows", "decimal", "encoding",
                "columns", "expected_cols", "names", "name_instruments"}
# ``drift_*``: the analyser's drift anchors and their interpolation, read by
# the concentration-drift correction (fluxit-121; DRIFT_METADATA_KEYS).
CALIBRATION_KEYS = {"serial_number", "band_broadening", "density_units",
                    "pressure_units", "source", "calibrated_on", "broadened",
                    "drift_anchors", "drift_model", "drift_offset_form",
                    "drift_extrapolate", "drift_max_extrapolation_days",
                    "drift_proxy"}
BIOMET_VID_KEYS = {"source_units"}
DEFAULTS_KEYS = {"profile_id"}
# The pair's own [project]: the file-name template the GHG scrape derives
# from the archive names, read by run.py when neither the project file nor
# [Site] carries one. The validator used to call the whole section unread
# (REPORT-001, finding 4).
PROJECT_KEYS = {"file_name_template"}


def _species() -> set[str]:
    from fluxit.species import species_names
    return {s.upper() for s in species_names()}


def classify_key(flat_key: str) -> tuple[str | None, str]:
    """``(kind, remainder)`` of a flat ``section.key``: the section kind the
    engine knows (``Site``, ``project``, ``instrument``, ``calibration``,
    ``vid``, ``profile``, ``biomet.vid``, ``metadata.defaults``) and the key
    inside it; kind ``None`` for a section the engine does not read."""
    if flat_key.startswith("Site."):
        return "Site", flat_key[len("Site."):]
    if flat_key.startswith("project."):
        return "project", flat_key[len("project."):]
    if flat_key.startswith("metadata.defaults."):
        return "metadata.defaults", flat_key[len("metadata.defaults."):]
    if flat_key.startswith("biomet.vid."):
        rest = flat_key[len("biomet.vid."):]
        return "biomet.vid", rest.rsplit(".", 1)[-1] if "." in rest else ""
    for kind in ("instrument", "calibration", "vid", "profile"):
        if flat_key.startswith(kind + "."):
            rest = flat_key[len(kind) + 1:]
            if "." not in rest:
                return kind, ""
            _handle, remainder = rest.split(".", 1)
            return kind, remainder
    return None, flat_key


def known_key(kind: str, key: str) -> tuple[bool, str | None]:
    """Whether the engine reads ``key`` in a section of ``kind``; with the
    closest known key when it does not."""
    if kind == "Site":
        vocab = SITE_KEYS
    elif kind == "project":
        vocab = PROJECT_KEYS
    elif kind == "instrument":
        if key.startswith("physical_delay."):
            return key.split(".", 1)[1].upper() in _species(), None
        vocab = INSTRUMENT_KEYS
    elif kind == "vid":
        vocab = VID_KEYS
    elif kind == "profile":
        vocab = PROFILE_KEYS
    elif kind == "calibration":
        if key.upper() in _species():
            return True, None
        vocab = CALIBRATION_KEYS
    elif kind == "biomet.vid":
        vocab = BIOMET_VID_KEYS
    elif kind == "metadata.defaults":
        vocab = DEFAULTS_KEYS
    else:
        return False, None
    if key in vocab:
        return True, None
    close = difflib.get_close_matches(key, sorted(vocab), n=1, cutoff=0.6)
    return False, (close[0] if close else None)


def _type_error(types_map: dict, section: str, key: str, value: Any) -> str | None:
    """The reason ``value`` is not of the type the schema declares, or None."""
    t = _lookup_type(types_map, section, key)
    if not t or value is None:
        return None
    s = str(value).strip()
    if s == "" or isinstance(value, float) and pd.isna(value):
        return None
    t = t.strip().lower()
    try:
        if t in {"int", "integer"}:
            int(s)
        elif t in {"float", "double"}:
            float(s)
        elif t in {"bool", "boolean"} and s.lower() not in {
                "true", "false", "1", "0", "yes", "no", "on", "off"}:
            raise ValueError(s)
    except ValueError:
        return f"{value!r} is not a{'n' if t[0] in 'aeiou' else ''} {t} (metadata_types.ini)"
    return None


def _section_and_key(flat_key: str) -> tuple[str, str]:
    """How the engine splits a flat key for its type lookup."""
    if "." not in flat_key:
        return flat_key, ""
    sec, key = flat_key.rsplit(".", 1)
    return sec, key


# ── The base file ──────────────────────────────────────────────────────

def check_base_file(path: pathlib.Path, types_map: dict) -> list[Finding]:
    out: list[Finding] = []
    cfgp = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(";", "#"))
    cfgp.optionxform = str
    try:
        with open(path, encoding="utf-8") as fh:
            cfgp.read_file(fh)
    except (configparser.Error, OSError, UnicodeDecodeError) as e:
        return [Finding("error", "ini-parse", path.name, f"the base file does not parse: {e}")]
    for sec in cfgp.sections():
        kind, _ = classify_key(f"{sec}.x")
        if kind is None:
            hint = ""
            if sec.lower() == "site":
                hint = " (sections are case-sensitive: write [Site])"
            elif sec.lower().startswith("instruments."):
                hint = " (write [instrument.<handle>], singular)"
            out.append(Finding("warning", "section-unknown", sec,
                               f"the engine reads no [{sec}] section; its keys are "
                               f"carried through and never used{hint}"))
            continue
        for key, value in cfgp.items(sec):
            ok, close = known_key(kind, key)
            if not ok:
                out.append(Finding(
                    "warning", "key-unknown", f"{sec}.{key}",
                    "not a key the engine reads in this section"
                    + (f"; did you mean '{close}'?" if close else "")))
            reason = _type_error(types_map, *_section_and_key(f"{sec}.{key}"), value)
            if reason:
                out.append(Finding("error", "value-type", f"{sec}.{key}", reason))
    return out


# ── A change log or an overrides file ──────────────────────────────────

def _read_log(path: pathlib.Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    # The values are checked as the file writes them: with an inferred dtype
    # a wide column that some rows leave blank is read as float, and an int
    # key written 15 is checked -- and refused -- as 15.0. timestamp_utc keeps
    # inference, which is how an epoch number is told from a date.
    header = pd.read_csv(path, nrows=0).columns
    return pd.read_csv(path, dtype={c: str for c in header if c != "timestamp_utc"})


def _timestamp_finding(label: str, row: int, value: Any) -> Finding | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if pd.isna(value):
            return Finding("error", "timestamp-missing", f"{label} row {row}",
                           "timestamp_utc is empty")
        return Finding("error", "timestamp-epoch", f"{label} row {row}",
                       f"timestamp_utc {value!r} is a number: it would be read as "
                       "nanoseconds since 1970, not as a date. Write ISO 8601, "
                       "e.g. 2024-03-15T10:00:00Z")
    try:
        pd.Timestamp(str(value), tz="UTC")
    except (ValueError, TypeError) as e:
        return Finding("error", "timestamp-invalid", f"{label} row {row}",
                       f"timestamp_utc {value!r} does not parse: {e}")
    return None


def _as_rows(df: pd.DataFrame, fmt: str, label: str, out: list[Finding]
             ) -> list[tuple[int, int, str, Any]]:
    """``(row number, ts_utc, key, value)`` for every declared change, with
    the file-level findings appended to ``out`` on the way."""
    rows: list[tuple[int, int, str, Any]] = []
    if "timestamp_utc" not in df.columns:
        out.append(Finding("error", "log-columns", label,
                           "no 'timestamp_utc' column"))
        return rows
    if fmt == "long" and not {"key", "value"}.issubset(df.columns):
        out.append(Finding("error", "log-columns", label,
                           "the long format needs the columns timestamp_utc,key,value"))
        return rows
    for i, (_, r) in enumerate(df.iterrows(), start=2):   # 1 is the header
        f = _timestamp_finding(label, i, r["timestamp_utc"])
        if f is not None:
            out.append(f)
            continue
        ts = int(pd.Timestamp(str(r["timestamp_utc"]), tz="UTC").value // 10**9)
        if fmt == "long":
            key, value = r["key"], r["value"]
            if pd.isna(key) or str(key).strip() == "":
                out.append(Finding("error", "key-missing", f"{label} row {i}", "the key is empty"))
                continue
            if pd.isna(value) or str(value).strip() == "":
                out.append(Finding("warning", "change-blank-value", f"{label} row {i}",
                                   f"'{key}' has no value: the loader reads a blank as "
                                   "\"unchanged\". A key cannot be removed; to retire a "
                                   "channel, take it out of the profile in force"))
                continue
            rows.append((i, ts, str(key).strip(), value))
        else:
            cells = {k: r[k] for k in df.columns if k != "timestamp_utc" and pd.notna(r[k])}
            if not cells:
                out.append(Finding("warning", "change-empty-row", f"{label} row {i}",
                                   "every cell is blank: the row changes nothing"))
            for key, value in cells.items():
                rows.append((i, ts, str(key).strip(), value))
    return rows


def check_log_file(path: pathlib.Path, fmt: str, label: str, types_map: dict,
                   in_force: Any = None) -> list[Finding]:
    """The formal checks of one change log or overrides file. ``in_force``,
    when given, is ``lambda ts: flat`` -- the metadata in force just before
    each row under the layers below it -- for the no-op check. The rows come
    in time order, so a :func:`fluxit.metadata.md_effective_resolver` serves
    them without replaying the log from the start for each."""
    out: list[Finding] = []
    try:
        df = _read_log(path)
    except (OSError, ValueError, pd.errors.ParserError) as e:
        return [Finding("error", "log-unreadable", label, f"{path}: {e}")]
    rows = _as_rows(df, fmt, label, out)
    seen: dict[tuple[int, str], tuple[int, Any]] = {}
    for i, ts, key, value in rows:
        kind, remainder = classify_key(key)
        if kind is None:
            out.append(Finding("warning", "key-unknown", f"{label} row {i}",
                               f"'{key}' names no section the engine reads"))
        else:
            ok, close = known_key(kind, remainder) if remainder else (True, None)
            if not ok:
                out.append(Finding("warning", "key-unknown", f"{label} row {i}",
                                   f"'{key}' is not a key the engine reads"
                                   + (f"; did you mean '{close}'?" if close else "")))
        release = is_override_release(value)
        if release and label != "overrides":
            out.append(Finding("warning", "release-outside-overrides", f"{label} row {i}",
                               f"'{key}' is set to {value!r}: {OVERRIDE_RELEASE_TOKEN} ends "
                               "an override only in the overrides file; here it is read "
                               "as a literal value"))
        reason = None if release and label == "overrides" else _type_error(
            types_map, *_section_and_key(key), value)
        if reason:
            out.append(Finding("error", "value-type", f"{label} row {i}", f"'{key}': {reason}"))
        prev = seen.get((ts, key))
        if prev is not None:
            prev_row, prev_value = prev
            if _same_value(prev_value, value):
                out.append(Finding("info", "change-repeated", f"{label} row {i}",
                                   f"'{key}' is set to the same value as row {prev_row}, "
                                   "at the same instant"))
            else:
                out.append(Finding("error", "change-duplicate", f"{label} row {i}",
                                   f"'{key}' is set at the same instant as row {prev_row} "
                                   f"with another value ({prev_value!r} then {value!r}); "
                                   "the last one wins silently"))
        seen[(ts, key)] = (i, value)
        if in_force is not None:
            before = in_force(ts - 1).get(key)
            if before is not None and _same_value(before, value):
                out.append(Finding("info", "change-noop", f"{label} row {i}",
                                   f"'{key}' is already {value!r} just before this instant: "
                                   "the row changes nothing (a mis-dated row, or a redundant one?)"))
    return out


# ── The pair ───────────────────────────────────────────────────────────

def validate_pair(base: str | pathlib.Path,
                  changes: str | pathlib.Path | None = None,
                  changes_format: str = "wide",
                  overrides: str | pathlib.Path | None = None,
                  overrides_format: str = "wide",
                  ureg=None, cfg=None) -> ValidationReport:
    """The formal checks of the files, then the timeline gate; one report.

    ``ureg`` is the unit registry the gate checks ``source_units`` against;
    the project mode passes the project's, so a ``units.definitions_file``
    counts. Without one, pint's default. ``cfg``, the project's settings in
    the project mode, adds the check of its output units, as the run's
    gate does.
    """
    base = pathlib.Path(base)
    if not base.exists():
        return ValidationReport([Finding("error", "file-missing", str(base),
                                         "the base file does not exist")])
    types_map = load_metadata_types(None, base.parent)
    base_findings = check_base_file(base, types_map)
    findings = list(base_findings)

    base_meta = load_metadata_base_ini(str(base))
    change_rows: list = []
    override_rows: list = []
    if changes is not None:
        cp = pathlib.Path(changes)
        if not cp.exists():
            findings.append(Finding("error", "file-missing", str(cp),
                                    "the change log does not exist"))
        else:
            try:
                change_rows = load_metadata_changes(cp.name, cp.parent, changes_format)
            except (ValueError, KeyError) as e:
                findings.append(Finding("error", "log-unreadable", cp.name, str(e)))
            idx_changes = build_md_index(base_meta, change_rows)
            findings += check_log_file(cp, changes_format, "changes", types_map,
                                       in_force=md_effective_resolver(idx_changes))
    if overrides is not None:
        op = pathlib.Path(overrides)
        if not op.exists():
            findings.append(Finding("error", "file-missing", str(op),
                                    "the overrides file does not exist"))
        else:
            try:
                override_rows = load_metadata_changes(op.name, op.parent, overrides_format)
            except (ValueError, KeyError) as e:
                findings.append(Finding("error", "log-unreadable", op.name, str(e)))
            idx_full = build_md_index(base_meta, change_rows, overrides=override_rows)
            findings += check_log_file(op, overrides_format, "overrides", types_map,
                                       in_force=md_effective_resolver(idx_full))

    index = build_md_index(base_meta, change_rows, overrides=override_rows)
    from fluxit.metadata import timeline_state_times
    times = timeline_state_times(index)
    if times and times[0] <= 0:
        # The timeline gate also excludes the synthetic pre-epoch base when
        # a whole-record correction shadows it. Preserve the formal finding
        # as information only if this key is valid in EVERY effective state.
        state_at = md_effective_resolver(index)
        states = [state_at(t) for t in [0, *[t for t in times if t > 0]]]
        base_errors = {f.subject for f in base_findings if f.code == 'value-type'}
        revised = []
        for finding in findings:
            key = finding.subject
            if (finding.code == 'value-type' and key in base_errors
                    and all(str(state.get(key, '')).strip() and state.get(key) is not None
                            and _type_error(types_map, *_section_and_key(key), state[key]) is None
                            for state in states)):
                revised.append(Finding('info', 'value-type-shadowed', key,
                                       finding.message + '; superseded by valid values throughout the record'))
            else:
                revised.append(finding)
        findings = revised
    gate = validate_md_index(index, ureg=ureg, cfg=cfg)
    return ValidationReport(findings + gate.findings, n_states=gate.n_states)


def _from_project(path: pathlib.Path) -> dict[str, Any]:
    """The pair a project file names, resolved against the project file."""
    from fluxit.config import load_project_settings
    from fluxit.units import _build_unit_registry
    flat = load_project_settings(str(path))
    base_dir = path.resolve().parent

    def _p(key: str):
        v = flat.get(key)
        return _resolve_path(base_dir, v) if v else None

    if not flat.get("metadata.base_file"):
        raise ValueError(f"{path}: [metadata] base_file is not set")
    return {"base": _p("metadata.base_file"),
            "changes": _p("metadata.changes.path"),
            "changes_format": flat.get("metadata.changes.format") or "wide",
            "overrides": _p("metadata.overrides.path"),
            "overrides_format": flat.get("metadata.overrides.format") or "wide",
            "ureg": _build_unit_registry(flat, str(path)),
            "cfg": flat}


def _to_json(report: ValidationReport) -> str:
    return json.dumps({
        "errors": len(report.errors), "warnings": len(report.warnings),
        "notices": len(report.infos), "states": report.n_states,
        "findings": [{"level": f.level, "code": f.code, "subject": f.subject,
                      "message": f.message, "states": list(f.states),
                      "resolutions": [r.to_dict() for r in f.resolutions]}
                     for f in report.findings]}, indent=1)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m fluxit.validate_metadata",
        description="Validate a metadata pair formally: the files, then the "
                    "timeline gate. Needs no raw data and no store.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--base", type=pathlib.Path, metavar="INI", help="the base metadata file")
    src.add_argument("--project-settings", type=pathlib.Path, metavar="INI",
                     help="a project file; the pair is what its [metadata] section names")
    ap.add_argument("--changes", type=pathlib.Path, metavar="CSV|PARQUET", default=None)
    ap.add_argument("--changes-format", choices=["wide", "long"], default="wide")
    ap.add_argument("--overrides", type=pathlib.Path, metavar="CSV|PARQUET", default=None)
    ap.add_argument("--overrides-format", choices=["wide", "long"], default="wide")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(list(argv) if argv is not None else None)

    try:
        if args.project_settings is not None:
            pair = _from_project(args.project_settings)
        else:
            pair = {"base": args.base, "changes": args.changes,
                    "changes_format": args.changes_format,
                    "overrides": args.overrides,
                    "overrides_format": args.overrides_format}
        report = validate_pair(**pair)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(_to_json(report) if args.json else report.render())
    return 0 if not report.errors else 2


if __name__ == "__main__":
    sys.exit(main())
