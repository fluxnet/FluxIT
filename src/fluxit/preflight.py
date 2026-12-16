"""Pre-flight: the raw files against their description, before the first store write.

Design: ``docs/design/onboarding-preflight.md``. The checks read the files the way
onboarding will (same placement in time, same profile, same reader for the deep ones),
write nothing, and report findings grouped by signature with a proposal where the
correction is mechanical. Two actions follow: accept a proposal (the user's, or a UI's on
their behalf), or delete the files an extent finding lists, on record.
"""
from __future__ import annotations

import csv
import io as _io
import json
import logging
import os
import zipfile
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pint

from fluxit.config import SysCfg
from fluxit.io import (
    SourceCollisionError,
    as_sources,
    describe_sources,
    find_source_files,
    missing_value_tokens,
    sources_of,
)
from fluxit.metadata import assemble_metadata, parse_profile, timeline_state_times
from fluxit.notes import Note
from fluxit.slot_metadata import metadata_view
from fluxit.species import molar_mass, parse_species_form
from fluxit.timeline import (
    FileClock,
    check_raw_name_collisions,
    declared_raw,
    label_local_from_epoch,
)
from fluxit.units_profiles import get_profile_units
from fluxit.variables_taxonomy import get_var_type

logger = logging.getLogger("fluxit")

#: ``metadata.preflight`` unset: the pre-flight findings are logged and the
#: run continues.
DEFAULT_POLICY = "warn"

SEVERITIES = ("error", "warn", "info")
SHORT_FRACTION = 0.5      # below this share of the expected rows: an interruption
LONG_FRACTION = 1.5       # above: the file spans several slots
SCREEN_WARN = 0.5         # a screen removing this share of samples is a warning
SCREEN_ALL = 0.999        # ... and this share, everything: an error, unless the
#                           same screen passes another file of the state (_settle_screens)
DELETED_MANIFEST = "preflight_deleted.txt"

_BOUNDS_PROPOSAL = ("check the bounds' units against the variable's canonical units, or turn the "
                    "screen off for this column")
_DIAG_PROPOSAL = "a NaN diagnostic counts as failed today: ignore the column, or fix the rule"
_OUTAGE_PROPOSAL = ("none in the description: the screen passes the instrument's data in other files, "
                    "and the half-hours of these files are processed without the samples it removes")
_NUL_PADDING_PROPOSAL = ("none in the description: the half-hour is processed from the rows before "
                         "the padding")


@dataclass
class Finding:
    kind: str
    severity: str
    column: str
    message: str
    proposal: str = ""
    files: list[str] = field(default_factory=list)
    count: int = 0
    sample: str = ""
    deletable: bool = False
    #: The proposal in a form a writer can apply without reading the text,
    #: one dict per edit: ``{"target": "overrides", "key": "profile.v1.columns",
    #: "value": "IGNORE, U@A, ..."}`` (a row of the overrides file, dated by
    #: the writer at the finding's state), ``{"target": "project", "key":
    #: "io.missing_values", "value": "-9999, NAN"}`` (a project INI key, the
    #: whole new value) or ``{"target": "files", "key": "delete", "value": ""}``
    #: (the finding's ``files``, on record). Empty where the proposal needs a
    #: person. The text stays beside it.
    actions: list[dict] = field(default_factory=list)

    @property
    def signature(self) -> tuple[str, str, str]:
        return (self.kind, self.column, self.proposal)


@dataclass
class FileFacts:
    name: str
    slot: str = ""
    fields: int | None = None
    rows: int | None = None
    expected_rows: int | None = None
    note: str = ""


@dataclass
class PreflightReport:
    findings: list[Finding] = field(default_factory=list)
    files: list[FileFacts] = field(default_factory=list)
    n_files: int = 0
    n_deep: int = 0
    input_dir: str = ""
    #: What placing the files assumed (``FileClock.assumption_notes``):
    #: coded notes (:mod:`fluxit.notes`), never findings -- nothing gates on
    #: them.
    notes: list[Note] = field(default_factory=list)

    def _by(self, severity: str) -> list[Finding]:
        return [f for f in self.findings if f.severity == severity]

    @property
    def errors(self) -> list[Finding]:
        return self._by("error")

    @property
    def warnings(self) -> list[Finding]:
        return self._by("warn")

    @property
    def infos(self) -> list[Finding]:
        return self._by("info")

    def deletable_files(self) -> list[str]:
        out: list[str] = []
        for f in self.findings:
            if f.deletable:
                out.extend(n for n in f.files if n not in out)
        return out

    def render(self) -> str:
        head = (f"Pre-flight: {self.n_files} file(s) in {self.input_dir}, {self.n_deep} read in full; "
                f"{len(self.errors)} error(s), {len(self.warnings)} warning(s), {len(self.infos)} notice(s)")
        lines = [head]
        order = {"error": 0, "warn": 1, "info": 2}
        for f in sorted(self.findings, key=lambda x: (order[x.severity], x.kind, x.column)):
            tag = {"error": "ERROR", "warn": "WARN ", "info": "INFO "}[f.severity]
            where = f" {f.column}" if f.column else ""
            n = len(f.files)
            files = ""
            if n == 1:
                files = f" [{f.files[0]}]"
            elif n > 1:
                files = f" [{n} files, {f.files[0]} .. {f.files[-1]}]"
            lines.append(f"  [{tag}] {f.kind}{where}: {f.message}{files}")
            if f.sample:
                lines.append(f"          e.g. {f.sample}")
            if f.proposal:
                lines.append(f"          proposal: {f.proposal}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"input_dir": self.input_dir, "n_files": self.n_files, "n_deep": self.n_deep,
                "findings": [asdict(f) for f in self.findings],
                "files": [asdict(x) for x in self.files],
                "notes": [n.to_dict() for n in self.notes]}

    def write_json(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


# ── helpers ────────────────────────────────────────────────────────────

def _is_number(tok: str) -> bool:
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _payload_lines(path: Path, encoding: str, padding: dict | None = None):
    """The text lines of a raw file; for a .ghg archive those of its .data member.

    A text file cut short and padded with NUL bytes gives the lines the
    onboarding reader reads of it, its complete lines before the padding
    (:func:`fluxit.io._text_before_nul_padding`), and ``padding``, when given,
    receives ``byte``, ``size`` and ``dropped`` (the bytes of the line the
    padding cut off). A file with no complete line before the padding raises
    ``ValueError``, as the reader does."""
    if path.suffix.lower() == ".ghg":
        with zipfile.ZipFile(path) as zf:
            member = next((n for n in zf.namelist()
                           if n.lower().endswith(".data") and not n.lower().endswith("-biomet.data")), None)
            if member is None:
                return None
            return _io.TextIOWrapper(_io.BytesIO(zf.read(member)), encoding=encoding, errors="replace")
    from fluxit.io import _text_before_nul_padding
    source, cut = _text_before_nul_padding(path, encoding)
    if cut is None:
        return open(path, "r", encoding=encoding, errors="replace", newline="")
    if padding is not None:
        padding.update(byte=cut[0], size=cut[1], dropped=cut[2])
    return _io.TextIOWrapper(source, encoding=encoding, errors="replace", newline="")


def _cheap_scan(path: Path, sep: str, header_rows: int, encoding: str,
                padding: dict | None = None) -> tuple[list[str], int, list[str], list[str]]:
    """Header lines, data-row count, first and last data row (split on the
    separator), of what onboarding reads: a file padded with NUL bytes up to
    the padding, which ``padding`` then describes (:func:`_payload_lines`)."""
    header: list[str] = []
    first: list[str] = []
    last_line = ""
    rows = 0
    fh = _payload_lines(path, encoding, padding)
    if fh is None:
        return header, 0, [], []
    with fh:
        for i, line in enumerate(fh):
            if i < header_rows:
                header.append(line.rstrip("\r\n"))
                continue
            s = line.rstrip("\r\n")
            if "\x00" in s:
                # Left only in an encoding whose line end is not one byte,
                # where the reader does not cut the padding off either.
                raise ValueError("NUL bytes in a text data row; the file may be truncated or zero-padded")
            if not s.strip():
                continue
            rows += 1
            if not first:
                first = next(csv.reader([s], delimiter=sep))
            last_line = s
    last = next(csv.reader([last_line], delimiter=sep)) if last_line else []
    return header, rows, first, last


def _profile_for(md_flat: dict) -> tuple[str, dict] | tuple[None, None]:
    prof_id = (md_flat.get("profile_id") or md_flat.get("metadata.active_profile")
               or md_flat.get("metadata.defaults.profile_id"))
    if not prof_id:
        return None, None
    sec = metadata_view(md_flat)["profiles"].get(f"profile.{prof_id}")
    if not sec:
        return None, None
    return str(prof_id), parse_profile(sec)


def _sampling_frequency(md: dict, cfg: dict) -> float | None:
    from fluxit.onboard import resolve_onboard_sampling_frequency
    try:
        return float(resolve_onboard_sampling_frequency(md, cfg))
    except (ValueError, KeyError, TypeError):   # unknown frequency: reported by the caller
        return None


def _state_index(md_index: dict, ts: int) -> int:
    times = timeline_state_times(md_index)
    return sum(1 for t in times if t <= ts)


# ── the checks ─────────────────────────────────────────────────────────

def _override(key: str, value: str) -> dict:
    return {"target": "overrides", "key": key, "value": value}


def _project_key(key: str, value: str) -> dict:
    return {"target": "project", "key": key, "value": value}


_DELETE_FILES = {"target": "files", "key": "delete", "value": ""}

#: How a file placed by its payload (fluxit.campbell) is named in a note.
_PAYLOAD_KINDS = {"tob1": "TOB1 binary", "tob3": "TOB3 binary",
                  "dl-bundle": "EasyFlux DL bundle",
                  "ghg-multi": "GHG archive of several file periods"}


class _Collector:
    def __init__(self) -> None:
        self._map: dict[tuple[str, str, str, str], Finding] = {}
        #: Every screen dry run, flagged or not: (proposal, column) -> one
        #: (file, metadata state, share removed, column NaN throughout) per
        #: file read in full; what _settle_screens rates the findings by.
        self.screened: dict[tuple[str, str], list[tuple[str, int, float, bool]]] = defaultdict(list)

    def add(self, kind: str, severity: str, column: str, message: str, *, proposal: str = "",
            file: str | None = None, count: int = 0, sample: str = "", deletable: bool = False,
            actions: list[dict] | None = None) -> None:
        # Grouped by signature, and by the edits the proposal stands for: the
        # same words for two profiles are two findings.
        key = (kind, column, proposal, json.dumps(actions or [], sort_keys=True))
        f = self._map.get(key)
        if f is None:
            f = Finding(kind=kind, severity=severity, column=column, message=message, proposal=proposal,
                        deletable=deletable, actions=[dict(a) for a in (actions or [])])
            self._map[key] = f
        if SEVERITIES.index(severity) < SEVERITIES.index(f.severity):
            f.severity = severity
        if file and file not in f.files:
            f.files.append(file)
        f.count += count
        if sample and not f.sample:
            f.sample = sample
        f.deletable = f.deletable or deletable

    def findings(self) -> list[Finding]:
        return list(self._map.values())


def _profile_edits(profile: str, columns: str, expected: int, *, leading: bool) -> list[dict]:
    """The two override rows that add an IGNORE column to a profile."""
    if not profile:
        return []
    cols = [t.strip() for t in str(columns).split(",") if t.strip()]
    cols = ["IGNORE", *cols] if leading else [*cols, "IGNORE"]
    return [_override(f"profile.{profile}.columns", ", ".join(cols)),
            _override(f"profile.{profile}.expected_cols", str(expected + 1))]


def _check_field_count(c: _Collector, name: str, header: list[str], first: list[str], last: list[str],
                       expected: int, sep: str = ",", *, profile: str = "", columns: str = "") -> None:
    if not first:
        c.add("field_count", "error", "", "no data rows", file=name)
        return
    n_first, n_last = len(first), len(last) if last else len(first)
    if n_first == expected and n_last == expected:
        return
    if n_first == expected + 1 and n_last == expected + 1:
        if not _is_number(first[0]) and first[0].strip() and not _is_number(last[0]) and first[0] == last[0]:
            c.add("field_count", "warn", "",
                  f"{n_first} fields against {expected} declared columns; every row starts with the label "
                  f"{first[0]!r}, which the declared columns do not count",
                  proposal=f"add a leading IGNORE column (columns = IGNORE, ...; expected_cols = {expected + 1})",
                  file=name, sample=first[0],
                  actions=_profile_edits(profile, columns, expected, leading=True))
            return
        hdr_last = header[-1].split(sep)[-1].strip().strip('"') if header else ""
        if (not _is_number(first[-1]) and first[-1].strip() != "") or hdr_last.upper() == "CHK":
            c.add("field_count", "warn", "",
                  f"{n_first} fields against {expected} declared columns; every row ends with a non-numeric "
                  f"field ({first[-1]!r}), a checksum or label the declared columns do not count",
                  proposal=f"add a trailing IGNORE column (expected_cols = {expected + 1})",
                  file=name, sample=first[-1],
                  actions=_profile_edits(profile, columns, expected, leading=False))
            return
        if first[-1].strip() == "" and (not last or last[-1].strip() == ""):
            c.add("field_count", "info", "",
                  f"{n_first} fields against {expected} declared columns; the last field is empty "
                  "(a trailing separator), which the loader drops",
                  file=name)
            return
    c.add("field_count", "error", "",
          f"{n_first} fields on the first data row and {n_last} on the last, against {expected} declared "
          "columns; the description and the file disagree",
          file=name, sample=",".join(first[:6]) + (",..." if len(first) > 6 else ""))


def _check_header_is_data(c: _Collector, name: str, header: list[str], first: list[str],
                          sep: str = ",", *, profile: str = "") -> None:
    """The declared header lines at the end of the header that are data rows.

    A header line is a data row when every one of its fields parses as a
    number and it has as many fields as the first data row. Only the last
    declared lines count, from the end: a header that is data stops being
    a header from that line on. The loader skips such lines as declared,
    so each one is a record dropped from every file it opens; the finding
    asks, the metadata is not changed.
    """
    if not header or not first:
        return
    data_like = 0
    for line in reversed(header):
        fields = next(csv.reader([line], delimiter=sep)) if line.strip() else []
        if len(fields) != len(first) or not all(_is_number(t) for t in fields):
            break
        data_like += 1
    if not data_like:
        return
    declared = len(header)
    keep = declared - data_like
    lines = (f"line {declared}" if data_like == 1
             else f"lines {keep + 1}-{declared}")
    line = header[keep]
    fields = next(csv.reader([line], delimiter=sep))
    c.add("header_is_data", "warn", "",
          f"{lines} of the file, declared a header (header_rows = {declared}), "
          f"{'is a data row' if data_like == 1 else 'are data rows'}: {len(fields)} fields, every one "
          f"a number, as many as each data row has; read as declared, the file loses "
          f"{'its first record' if data_like == 1 else f'its first {data_like} records'}",
          proposal=f"header_rows = {keep}",
          file=name, count=data_like,
          sample=sep.join(fields[:6]) + (sep + "..." if len(fields) > 6 else ""),
          actions=[_override(f"profile.{profile}.header_rows", str(keep))] if profile else [])


def _check_extent(c: _Collector, name: str, rows: int, expected_rows: int | None) -> None:
    if not expected_rows or rows <= 0:
        return
    share = rows / expected_rows
    if share < SHORT_FRACTION:
        c.add("file_extent", "warn", "",
              f"short file: fewer than half the {expected_rows} records of a slot (an acquisition "
              "interruption); the slot is processed from what is there",
              proposal="delete the file (preflight --delete-extent) or keep it and accept a sparse slot",
              file=name, count=rows, sample=f"{name}: {rows} rows", deletable=True,
              actions=[_DELETE_FILES])
    elif share > LONG_FRACTION:
        c.add("file_extent", "warn", "",
              f"long file: more than {LONG_FRACTION:g} times the {expected_rows} records of a slot; FluxIT "
              "reads a text file as ONE slot (EddyPro reads the first period)",
              proposal="delete the file (preflight --delete-extent), or split it into half-hour files by "
                       "its time stamps if it carries any",
              file=name, count=rows, sample=f"{name}: {rows} rows ({share:.1f} slots)", deletable=True,
              actions=[_DELETE_FILES])


def _check_tokens(c: _Collector, name: str, path: Path, prof: dict, sentinels: set[str], *,
                  missing_values: str = "") -> None:
    """Non-numeric tokens in the kept columns, and the sentinel spellings present.
    ``missing_values`` is the project's ``io.missing_values`` as written (or its
    default), the list a token proposal extends."""
    fh = _payload_lines(path, prof["encoding"])
    if fh is None:
        return
    with fh:
        df = pd.read_csv(fh, sep=prof["separator"], header=None, skiprows=prof["header_rows"],
                         dtype=str, engine="python", keep_default_na=False, on_bad_lines="skip")
    ignored = set(prof.get("ignore_positions") or [])
    vids = list(prof.get("vids") or [])
    k = 0
    numeric_sentinels = {s for s in sentinels if _is_number(s)}
    seen_sentinels: dict[str, int] = defaultdict(int)
    for j in range(df.shape[1]):
        if j in ignored:
            continue
        vid = vids[k] if k < len(vids) else f"column {j + 1}"
        k += 1
        col = df.iloc[:, j].astype(str).str.strip()
        is_sent = col.isin(sentinels)
        for tok, n in col[is_sent].value_counts().items():
            if tok in numeric_sentinels:
                seen_sentinels[tok] += int(n)
        rest = col[~is_sent]
        bad = rest[~rest.map(_is_number)]
        if len(bad):
            share = len(bad) / max(len(col), 1)
            tok = str(bad.iloc[0])
            severity = "error" if share >= 0.999 else "warn"
            looks_like_token = tok.replace("-", "").replace("+", "").replace(".", "").isalpha()
            proposal = (f"add {tok!r} to [io] missing_values if it stands for a missing sample"
                        if looks_like_token else
                        "map the column to ignore or fix the file: a variable cannot carry text")
            actions = ([_project_key("io.missing_values",
                                     f"{missing_values}, {tok}" if missing_values else tok)]
                       if looks_like_token else [])
            c.add("non_numeric", severity, vid,
                  f"{'all' if severity == 'error' else 'some'} values are not numbers"
                  f" ({100 * share:.1f} % of the rows)",
                  proposal=proposal, file=name, count=len(bad), sample=f"{tok!r}", actions=actions)
    for tok, n in seen_sentinels.items():
        c.add("sentinels", "info", "", f"missing-value token {tok!r} present (already recognised)",
              file=name, count=n)


def _check_unit_forms(c: _Collector, cfg: dict, md_flat: dict, prof: dict, ini_path: str) -> None:
    from fluxit.units import _build_unit_registry
    ureg = _build_unit_registry(cfg, ini_path)
    vids_dict = metadata_view(md_flat)["vids"]
    canon = get_profile_units("SI")
    mass_per_vol = ureg("kg/m^3").dimensionality
    mol_per_vol = ureg("mol/m^3").dimensionality
    for vid in prof.get("vids") or []:
        unit = (vids_dict.get(f"vid.{vid}", {}) or {}).get("source_units")
        if not unit:
            continue
        base = vid.split("@", 1)[0]
        try:
            dim = ureg(unit).dimensionality
        except (pint.errors.PintError, ValueError, TypeError):
            c.add("unit_form", "error", vid, f"source_units {unit!r} is not a unit Pint knows",
                  proposal="write the unit in a form Pint parses, or declare it in [units] definitions_file")
            continue
        species, form = parse_species_form(base)
        if form == "MD" and dim == mass_per_vol:
            mm = molar_mass(species) if species else None
            if mm is None:
                c.add("unit_form", "error", vid,
                      f"a mass density ({unit}) for a molar-density variable, and species {species!r} "
                      "declares no molar_mass in species.ini",
                      proposal="declare the species' molar mass in species.ini")
            else:
                c.add("unit_form", "info", vid,
                      f"a mass density ({unit}) for a molar-density variable: divided by the molar mass "
                      f"of {species} ({mm:g} g/mol) on ingest")
            continue
        canon_u = canon.get(get_var_type(base))
        if canon_u and ureg(canon_u).dimensionality != dim and not (form == "MD" and dim == mol_per_vol):
            c.add("unit_form", "error", vid,
                  f"source_units {unit!r} has the dimension of {dim}, the variable needs that of {canon_u}",
                  proposal="fix source_units in the [vid] block, or the column mapping")


def _screened_series(cfg: dict, md: dict, d: pd.DataFrame) -> list[tuple[Any, str, np.ndarray]]:
    """``(entry, label, values)`` for every bound the run's screen applies to
    ``d``: the plan of ``filter_physical_thresholds.screen_plan``, the one
    path from settings to bounds, once per anemometer as the run takes it
    (each screens its own U and V by their joint speed where that has
    bounds). An entry's bounds are in the unit its column is held in, so a
    cell column logged in degC or kPa is compared with its SI bounds
    converted, as the run does; ``values`` are the column's, or the joint
    speed's."""
    from fluxit.run import _attach_sa_context, _build_sa_index
    from fluxit.steps.raw.filter_physical_thresholds import (
        KIND_COLUMN,
        KIND_JOINT,
        screen_plan,
    )
    d = d.copy(deep=False)
    seen: dict[tuple, tuple[Any, str, np.ndarray]] = {}
    for sa_id, info in (_build_sa_index(md, d) or {"": {"cols": {}}}).items():
        _attach_sa_context(d, sa_id, info)
        for entry in screen_plan(cfg, md, d, "all", warn=False):
            key = (entry.kind, entry.columns)
            if not entry.screened or key in seen or entry.kind not in (KIND_COLUMN, KIND_JOINT):
                continue
            arrays = [pd.to_numeric(d[c], errors="coerce").to_numpy(float) for c in entry.columns]
            if entry.kind == KIND_JOINT:
                seen[key] = (entry, f"{entry.column} ({', '.join(entry.columns)})",
                             np.sqrt(arrays[0] ** 2 + arrays[1] ** 2))
            else:
                seen[key] = (entry, entry.column, arrays[0])
    return list(seen.values())


def _check_screens(c: _Collector, name: str, path: Path, cfg: dict, md_index: dict, md_flat: dict,
                   md: dict, ts: int, file_seconds: int, state: int = 0) -> None:
    """A dry run of the plausibility bounds and the diagnostic rules on the file, read for real.

    Every screen's share is kept in ``c.screened`` under the file's metadata
    ``state``, flagged or not, for :func:`_settle_screens`."""
    from fluxit.onboard import _get_reader
    md = dict(md)
    md["_piece_epoch_utc"] = int(ts)
    try:
        d = _get_reader(path)(path, cfg, md_index, md_flat, md)
    except Exception as e:  # noqa: BLE001 - whatever the reader raises IS the finding
        c.add("read", "error", "", f"the onboarding reader refuses the file: {e}", file=name)
        return
    if d is None or d.empty:
        return
    from fluxit.steps.raw.filter_physical_thresholds import DEFAULT_METHOD as _D_ABSLIM
    algo = str(cfg.get("raw.filter_physical_thresholds") or _D_ABSLIM).lower()
    if algo not in {"none", "off", "skip"}:
        for entry, label, x in _screened_series(cfg, md, d):
            ok = np.isfinite(x)
            if not ok.any():
                continue
            lo, hi = entry.min, entry.max
            out = ((x < lo) | (x > hi)) & ok
            share = out.sum() / ok.sum()
            c.screened[(_BOUNDS_PROPOSAL, label)].append((name, state, float(share), False))
            if share >= SCREEN_WARN:
                unit = f" {entry.unit}" if entry.unit else ""
                c.add("screen_dry_run", "error" if share >= SCREEN_ALL else "warn", label,
                      f"the plausibility bounds [{lo:g}, {hi:g}]{unit} remove {100 * share:.0f} % of the "
                      f"finite samples (values {np.nanmin(x):.4g} to {np.nanmax(x):.4g})",
                      proposal=_BOUNDS_PROPOSAL, file=name, count=int(out.sum()))
    from fluxit.steps.raw.filter_diagnostic_flags import DEFAULT_METHOD as _D_DIAG
    algo = str(cfg.get("raw.filter_diagnostic_flags") or _D_DIAG).lower()
    if algo not in {"none", "off", "skip"}:
        from fluxit.steps.raw.filter_diagnostic_flags import _resolve_diag_rules
        try:
            rules = _resolve_diag_rules(md, d)
        except (ValueError, TypeError) as e:
            c.add("screen_dry_run", "error", "", f"a diag_rule does not parse: {e}", file=name)
            rules = {}
        for col, rule in rules.items():
            x = pd.to_numeric(d[col], errors="coerce").to_numpy(float)
            bad = rule.evaluate(x)
            share = bad.mean() if len(bad) else 0.0
            all_nan = not np.isfinite(x).any()
            c.screened[(_DIAG_PROPOSAL, str(col))].append((name, state, float(share), all_nan))
            if share >= SCREEN_WARN:
                c.add("screen_dry_run", "error" if share >= SCREEN_ALL else "warn", str(col),
                      f"the diagnostic rule ({rule.kind} {' '.join(f'{p:g}' for p in rule.params)}) flags "
                      f"{100 * share:.0f} % of the samples" + (" (the column is NaN throughout)" if all_nan else ""),
                      proposal=_DIAG_PROPOSAL, file=name, count=int(bad.sum()))


def _settle_screens(c: _Collector) -> None:
    """Rate the screen findings over every file read in full, not file by file.

    A screen that removes everything in a file is an error when it is the
    screen that is wrong -- bounds in the wrong unit, a rule that fails healthy
    words, a diagnostic column that is never filled -- and then it removes
    everything in every file of the metadata state. Where the same screen, in
    the same state, passes the data of another file read in full, it is shown
    to work, and the files it empties are an outage of the instrument (csi-week
    2023-05-01/02: the LI-7500A's columns empty, the LI-7700's word the
    logger's missing value): a warning, with nothing to change in the
    description."""
    for f in c.findings():
        if f.kind != "screen_dry_run" or f.severity != "error":
            continue
        seen = c.screened.get((f.proposal, f.column))
        if not seen:
            continue
        passing = {state for _n, state, share, _a in seen if share < SCREEN_ALL}
        emptied = [(n, state, share, a) for n, state, share, a in seen if share >= SCREEN_ALL]
        if not emptied or any(state not in passing for _n, state, _s, _a in emptied):
            continue
        flagged = [(n, share, a) for n, _st, share, a in seen if share >= SCREEN_WARN]
        rest = [share for _n, _st, share, _a in seen if share < SCREEN_WARN]
        lo, hi = min(s for _n, s, _a in flagged), max(s for _n, s, _a in flagged)
        span = f"{100 * hi:.0f}" if round(100 * lo) == round(100 * hi) else f"{100 * lo:.0f} to {100 * hi:.0f}"
        what = f.message.split(" remove ")[0] if f.proposal == _BOUNDS_PROPOSAL else f.message.split(" flags ")[0]
        verb, of = (("remove", "the finite samples") if f.proposal == _BOUNDS_PROPOSAL
                    else ("flags", "the samples"))
        nan = sum(1 for _n, _s, a in flagged if a)
        f.severity = "warn"
        f.message = (f"{what} {verb} {span} % of {of} in {len(flagged)} of the {len(seen)} files "
                     "read in full"
                     + (f" (the column is NaN throughout {nan} of them)" if nan else "")
                     + (f" and at most {100 * max(rest):.0f} % in the other {len(rest)}" if rest else "")
                     + ": the screen passes the instrument's data elsewhere, so these files are an outage "
                       "of that instrument, not a fault of the description")
        f.proposal = _OUTAGE_PROPOSAL


# ── the run ────────────────────────────────────────────────────────────

def _checked(files: list, level: int):
    """Yield ``files`` in turn, logging "Progress: checked K / N files" as the
    loop leaves each one -- whichever ``continue`` it leaves by, so the count
    is of files the checks are done with, not of files started. Hosts (a
    UI) scrape this exact form, as they do onboard's
    "Progress: onboarded K / N files"; keep it stable. N is every file under
    the sources, ignored ones included: the walk passes each of them."""
    total = len(files)
    for k, p in enumerate(files, 1):
        yield p
        logger.log(level, "Progress: checked %d / %d files", k, total)


def run_preflight(cfg: dict, md_index: dict, syscfg: SysCfg, *, deep: bool = False,
                  first_only: bool = False) -> PreflightReport:
    """Check the raw files under ``syscfg.sources`` against their description.

    Only raw data of the kind the metadata declares is checked
    (:func:`fluxit.timeline.declared_raw`, the rule onboarding applies);
    every other file under the sources is left out of the report entirely,
    and only their count is logged.

    ``deep`` reads every file in full (tokens, screens); the default reads the first file
    of every metadata state and one file per day in full and every file cheaply.
    ``first_only`` is the onboarding gate: cheap checks and the unit check on the first
    file of every state only.
    """
    c = _Collector()
    sources = sources_of(syscfg)
    report = PreflightReport(input_dir=describe_sources(sources))
    ini_path = str(cfg.get("__ini_path__") or "")
    clock = FileClock.from_index(md_index, cfg)
    if not clock.templates:
        c.add("template", "error", "", "no file_name_template in the project or the metadata")
        report.findings = c.findings()
        report.notes = clock.assumption_notes()
        return report
    files = find_source_files(sources, glob_pattern=syscfg.glob_pattern)
    check_raw_name_collisions(files, clock)
    sentinels = set(missing_value_tokens(cfg))
    # What a token proposal extends: the key as the project writes it, or the
    # default the reader applies without it (io.missing_value_tokens).
    missing_values_text = str(cfg.get("io.missing_values") or "-9999").strip()

    from fluxit import multiday_text
    from fluxit.onboard import ghg_payload_start
    stamp_cols = multiday_text.stamp_columns(md_index, clock)
    seen_states: set[int] = set()
    seen_days: set[str] = set()
    unit_checked: set[int] = set()
    ignored: list[str] = []
    n_deep = 0
    for p in _checked(sorted(files, key=lambda x: str(x)),
                      logging.DEBUG if first_only else logging.INFO):
        p = Path(p)
        facts = FileFacts(name=p.name)
        if p.suffix.lower() in (".dat", ".tar", ".ghg"):
            from fluxit.campbell import placed_by_payload
            kind = placed_by_payload(p)
            if kind is not None:
                facts.note = (f"{_PAYLOAD_KINDS[kind]}: placed by its own time "
                              "stamps, content checks not applied")
                report.files.append(facts)
                continue
        is_text = p.suffix.lower() in multiday_text.TEXT_SUFFIXES
        if stamp_cols and is_text and multiday_text.multiday(p, stamp_cols) is not None:
            facts.note = ("delimited text holding several days: placed by its own "
                          "time stamps, content checks not applied")
            report.files.append(facts)
            continue
        # Only raw data of the kind the metadata declares is looked at; any
        # other file under the sources is not reported at all (onboarding
        # skips the same files).
        if not declared_raw(p, clock):
            ignored.append(p.name)
            continue
        report.files.append(facts)
        near = None
        if p.suffix.lower() == ".ghg" and not clock.is_decided(p.name):
            near = ghg_payload_start(p)
        placed = clock.place(p.name, near=near)
        why = multiday_text.undeclared_refusal(p) if is_text and placed is None else None
        if why:
            c.add("multiday_text", "error", "", f"onboarding refuses it: {why}",
                  proposal="declare the time-stamp column in the metadata profile",
                  file=p.name)
            continue
        if placed is None:
            c.add("template_unmatched", "warn", "",
                  "the name matches no file_name_template and the file would not be onboarded",
                  proposal=f"rename the file or widen the template ({', '.join(clock.templates)})", file=p.name)
            continue
        ts = int(placed[0])
        md_flat, md = assemble_metadata(md_index, ts)
        keys = clock.keys_at(ts)
        # What a FILE should hold is its own duration's worth, which is
        # metadata; the flux slot has nothing to say about it.
        file_seconds = int(keys.file_seconds)
        facts.slot = label_local_from_epoch(ts, keys.utc_offset, file_seconds)
        state = _state_index(md_index, ts)
        _prof_id, prof = _profile_for(md_flat)
        if prof is None:
            c.add("profile", "error", "", "no profile resolves for the slot's metadata state", file=p.name)
            continue
        fs = _sampling_frequency(md, cfg)
        expected_rows = round(fs * file_seconds) if fs else None
        facts.expected_rows = expected_rows
        if fs is None and state not in seen_states:
            c.add("sampling_frequency", "error", "", "no sampling frequency in the metadata ([Site] "
                  "sampling_frequency) or the project (raw.sample_hz)")
        first_of_state = state not in seen_states
        seen_states.add(state)
        if first_only and not first_of_state:
            continue

        padding: dict = {}
        try:
            header, rows, first, last = _cheap_scan(p, prof["separator"], prof["header_rows"], prof["encoding"],
                                                    padding)
        except (OSError, UnicodeError, csv.Error, ValueError) as exc:
            facts.note = str(exc)
            c.add("read", "error", "", f"the text scan refuses the file: {exc}", file=p.name)
            continue
        if padding:
            # Onboarding reads such a file up to the padding and keeps a note
            # of it (docs/design/onboarding-preflight.md, "Damaged text
            # inputs"): a fact about the file, not a fault of the description.
            facts.note = (f"cut short and padded with NUL bytes from byte {padding['byte']} "
                          f"of {padding['size']}: {rows} complete rows before the padding")
            c.add("read", "warn", "",
                  "cut short and padded with NUL bytes (a write the logger did not finish): onboarding "
                  "reads the complete rows before the padding, drops the line it cut off, and keeps a note",
                  proposal=_NUL_PADDING_PROPOSAL, file=p.name, count=rows,
                  sample=f"{p.name}: {rows} rows before the padding at byte {padding['byte']} "
                         f"of {padding['size']}")
        facts.fields = len(first) if first else 0
        facts.rows = rows
        _check_field_count(c, p.name, header, first, last, int(prof["expected_cols"]), prof["separator"],
                           profile=str(_prof_id or ""),
                           columns=str(md_flat.get(f"profile.{_prof_id}.columns") or ""))
        _check_header_is_data(c, p.name, header, first, prof["separator"], profile=str(_prof_id or ""))
        # A long text file a template names may be text holding several
        # days, which onboarding refuses unless a profile reads its stamps.
        why = (multiday_text.undeclared_refusal(p)
               if is_text and expected_rows and rows > LONG_FRACTION * expected_rows else None)
        if why:
            c.add("multiday_text", "error", "", f"onboarding refuses it: {why}",
                  proposal="declare the time-stamp column in the metadata profile",
                  file=p.name)
            continue
        _check_extent(c, p.name, rows, expected_rows)
        if state not in unit_checked:
            unit_checked.add(state)
            _check_unit_forms(c, cfg, md_flat, prof, ini_path)
        if first_only:
            continue
        day = facts.slot[:8]
        do_deep = deep or first_of_state or day not in seen_days
        seen_days.add(day)
        if not do_deep:
            continue
        n_deep += 1
        if facts.fields == int(prof["expected_cols"]):
            _check_tokens(c, p.name, p, prof, sentinels, missing_values=missing_values_text)
            _check_screens(c, p.name, p, cfg, md_index, md_flat, md, ts, file_seconds, state)
        if p.suffix.lower() == ".ghg":
            epoch = ghg_payload_start(p)
            if epoch is not None and abs(int(epoch) - ts) > 2:
                c.add("ghg_epoch", "warn", "",
                      f"the archive's first sample is {int(epoch) - ts:+d} s from the slot its name was placed "
                      "at through the metadata",
                      proposal="check Site.utc_offset, input_timestamp and input_timestamp_reference",
                      file=p.name)
    report.n_files = len(report.files)
    if ignored:
        # The log only: the report is about the raw files. The gate stays
        # quiet, onboarding says it next.
        logger.log(logging.DEBUG if first_only else logging.INFO,
                   "preflight: %d file(s) under the raw sources ignored: not raw data of "
                   "the kind the metadata declares, e.g. %s.",
                   len(ignored), ", ".join(ignored[:3]))
    report.n_deep = n_deep
    _settle_screens(c)
    report.findings = c.findings()
    report.notes = clock.assumption_notes()
    return report


def delete_files(report: PreflightReport, input_dir, manifest_dir: Path, *, yes: bool) -> list[Path]:
    """Delete the files the extent findings list. Without ``yes`` nothing is removed and the
    list is returned for review; with it every deletion is appended to the manifest.

    ``input_dir`` is the raw sources -- one folder, or every entry of ``io.raw_data_dir`` --
    and a listed name is the file of that name under them; a name found nowhere is looked
    for at the top of the first source, as it always was, and so is not removed.
    """
    names = report.deletable_files()
    sources = as_sources(input_dir)
    where = {Path(f).name: Path(f) for f in reversed(find_source_files(sources))} if names else {}
    paths = [where.get(n, sources[0] / n) for n in names]
    if not yes:
        return paths
    facts = {f.name: f for f in report.files}
    manifest_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    deleted: list[Path] = []
    with open(manifest_dir / DELETED_MANIFEST, "a", encoding="utf-8") as fh:
        for p in paths:
            if not p.exists():
                continue
            size = p.stat().st_size
            rows = facts[p.name].rows if p.name in facts else None
            expected = facts[p.name].expected_rows if p.name in facts else None
            reason = "short" if rows is not None and expected and rows < SHORT_FRACTION * expected else "long"
            os.remove(p)
            deleted.append(p)
            fh.write(f"{stamp}\t{p.name}\t{size}\t{rows}\t{expected}\t{reason}\n")
            logger.info("preflight: deleted %s (%s bytes, %s rows, %s)", p.name, size, rows, reason)
    return deleted


def gate(cfg: dict, md_index: dict, syscfg: SysCfg) -> None:
    """The onboarding gate: cheap checks and the unit check on the first file of every state.

    ``[metadata] preflight = strict | warn | off`` (default warn): warn logs the findings and
    continues, strict raises on an error, off skips. The gate never blocks on its own
    failure under warn.
    """
    policy = str(cfg.get("metadata.preflight") or DEFAULT_POLICY).lower()
    if policy in {"off", "none", "skip"}:
        return
    try:
        report = run_preflight(cfg, md_index, syscfg, first_only=True)
    except SourceCollisionError:
        # Not the gate's own failure: the set of sources is refused, and
        # onboarding would refuse it next.
        raise
    except Exception as e:
        if policy == "strict":
            raise
        logger.warning("preflight: skipped on an error of its own (%s)", e)
        return
    for f in report.warnings:
        logger.warning("preflight [%s] %s: %s%s", f.kind, f.column, f.message,
                       f" (proposal: {f.proposal})" if f.proposal else "")
    for f in report.infos:
        logger.info("preflight [%s] %s: %s", f.kind, f.column, f.message)
    if report.errors:
        text = report.render()
        if policy == "strict":
            raise ValueError("Pre-flight found errors - fix the description or the files, or set "
                             "[metadata] preflight = warn to continue:\n" + text)
        logger.warning("Pre-flight found errors (continuing: [metadata] preflight = warn):\n%s", text)


__all__ = ["FileFacts", "Finding", "PreflightReport", "delete_files", "gate", "run_preflight"]
