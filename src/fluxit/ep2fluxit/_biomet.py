"""Convert an EP biomet metadata file (``-biomet.metadata``) to a FluxIT biomet INI."""
from __future__ import annotations

import dataclasses
import pathlib
import re

from . import _caveats as cav
from ._common import (
    collect_indexed_all,
    get_int,
    get_str,
    read_ep_ini,
)
from ._units import map_ep_unit


@dataclasses.dataclass
class BiometConvertResult:
    text: str
    profile_id: str
    log: cav.CaveatLog


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(s).strip()).strip("_").lower() or "biomet"


def convert_biomet(ep_biomet_path: str | pathlib.Path,
                   *,
                   site_id: str | None = None) -> BiometConvertResult:
    """Read an EP biomet metadata file and render the FluxIT equivalent."""
    p = pathlib.Path(ep_biomet_path)
    sections = read_ep_ini(p)
    log = cav.CaveatLog()

    desc = sections.get("BiometFileDescription", {}) \
        or sections.get("biometfiledescription", {})
    vars_section = sections.get("BiometVariables", {}) \
        or sections.get("biometvariables", {})

    site_slug = _slug(site_id or p.stem.replace("-biomet", ""))
    profile_id = f"biomet_{site_slug}"

    sep = (get_str(desc, "biomet_separator") or "comma").lower()
    if sep == "tab":
        sep = "tab"
    header_rows = get_int(desc, "biomet_header_rows", 2)

    # Walk biomet_<N>_<key> entries.
    grouped = collect_indexed_all(vars_section, "biomet")

    column_names: list[str] = []
    vid_blocks: list[str] = []
    timestamp_index = 0

    for n in sorted(grouped):
        v = grouped[n]
        ep_var = get_str(v, "variable")
        ep_id = get_str(v, "id")
        ep_unit = get_str(v, "unit_in")
        gain = get_str(v, "gain")
        offset = get_str(v, "offset")

        # Choose a FluxIT label. EP biomet uses physical names like ``TA``, ``RH``,
        # ``PPFD_1_1_1`` or location-coded labels — keep the same name.
        label = ep_var or ep_id
        if not label:
            column_names.append("ignore")
            continue

        # EP DATE / TIME columns become a single combined TIMESTAMP_<i>@BIO.
        if label.upper() == "DATE":
            timestamp_index += 1
            ts_label = f"TIMESTAMP_{timestamp_index}@BIO"
            column_names.append(ts_label)
            # Defer format until we know if a TIME column follows.
            vid_blocks.append(f"[vid.{ts_label}]\nformat = %Y-%m-%d")
            continue
        if label.upper() == "TIME":
            # If the previous column was a DATE, merge the format token.
            if column_names and column_names[-1].startswith("TIMESTAMP_"):
                ts_label = column_names[-1]
                # Replace prior format with combined format.
                for i in range(len(vid_blocks) - 1, -1, -1):
                    if vid_blocks[i].startswith(f"[vid.{ts_label}]"):
                        vid_blocks[i] = (f"[vid.{ts_label}]\n"
                                         "format = %Y-%m-%d %H:%M")
                        break
                column_names.append("ignore")
                continue
            timestamp_index += 1
            ts_label = f"TIMESTAMP_{timestamp_index}@BIO"
            column_names.append(ts_label)
            vid_blocks.append(f"[vid.{ts_label}]\nformat = %H:%M")
            continue

        column_names.append(label)
        fluxit_unit = map_ep_unit(ep_unit)
        block = [f"[vid.{label}]"]
        block.append(f"source_units = {fluxit_unit}")
        if gain or offset:
            log.add(
                "manual", "Biomet variables", code="biomet-scaling",
                subject=f"vid.{label}",
                ep_keys=(f"biomet_{n}_gain", f"biomet_{n}_offset"),
                ep_values=(gain, offset),
                summary=f"Biomet variable '{label}' has linear scaling (gain/offset); apply before ingest.",
            )
        vid_blocks.append("\n".join(block))

    # ── Assemble ──────────────────────────────────────────────────────
    expected = len(column_names)
    profile_block = [
        f"[profile.{profile_id}]",
        f"separator = {sep}",
        f"header_rows = {header_rows}",
        f"expected_cols = {expected}",
        f"columns = {', '.join(column_names)}",
    ]

    parts: list[str] = []
    parts.append(cav.render_inline_block(log, source=str(p)))
    parts.append("[metadata]\n"
                 f"defaults.profile_id = {profile_id}\n")
    parts.append("\n".join(profile_block) + "\n")
    parts.append("\n\n".join(vid_blocks) + "\n")
    text = "\n".join(p_ for p_ in parts if p_)

    return BiometConvertResult(text=text, profile_id=profile_id, log=log)
