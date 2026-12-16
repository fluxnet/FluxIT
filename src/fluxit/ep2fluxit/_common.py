"""Shared parser helpers for EP files.

EP ``.eddypro`` and ``.metadata`` files are INI-flavoured but quirky:

* The first line is a leading-semicolon comment (``;EDDYPRO_PROCESSING``,
  ``;GHG_METADATA``, ``;GHG_BIOMET_METADATA``) — Python's ``configparser``
  handles that fine if we set ``inline_comment_prefixes=(";",)``.
* Keys may have empty values (e.g., ``col_1_a_value=``) which we keep as
  empty string, not ``None``.
* Sections may repeat (rare). We use ``strict=False``.
"""
from __future__ import annotations

import configparser
import pathlib


def read_ep_ini(path: str | pathlib.Path) -> dict[str, dict[str, str]]:
    """Read an EP INI file and return ``{section_lower: {key: value}}``."""
    p = pathlib.Path(path)
    return parse_ep_ini_text(p.read_text(encoding="utf-8", errors="replace"))


def parse_ep_ini_text(text: str) -> dict[str, dict[str, str]]:
    """:func:`read_ep_ini` on the text of an EP INI (an archive member)."""
    cp = configparser.ConfigParser(
        interpolation=None,
        inline_comment_prefixes=(";",),
        strict=False,
    )
    cp.optionxform = str  # preserve key case (EP keys are lowercase anyway)
    # Strip the leading marker line (``;EDDYPRO_PROCESSING`` / ``;GHG_METADATA``)
    # so that configparser sees a well-formed file even if the marker is on
    # the same line as the first section header (rare but seen).
    cp.read_string(text)
    return {sec: dict(cp.items(sec)) for sec in cp.sections()}


def get_int(d: dict, key: str, default: int = 0) -> int:
    val = d.get(key)
    if val is None or str(val).strip() == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def get_float(d: dict, key: str, default: float = 0.0) -> float | None:
    val = d.get(key)
    if val is None or str(val).strip() == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def get_str(d: dict, key: str, default: str = "") -> str:
    val = d.get(key)
    if val is None:
        return default
    return str(val).strip()


def is_truthy(val) -> bool:
    """EP convention: integer-valued flag, ``1`` is on, ``0`` / blank is off."""
    if val is None:
        return False
    s = str(val).strip().lower()
    return s in {"1", "true", "yes", "on"}


def collect_indexed(d: dict, prefix: str, suffix_keys: list[str]) -> dict[int, dict[str, str]]:
    """Walk EP-style ``<prefix>_<N>_<key>`` items and group by N.

    Example: ``collect_indexed(file_descr_section, "col", ["variable", "unit_in"])``
    returns ``{1: {"variable": "u", "unit_in": "m_sec"}, 2: {...}}``.
    """
    out: dict[int, dict[str, str]] = {}
    plen = len(prefix) + 1  # leading "<prefix>_"
    for k, v in d.items():
        if not k.startswith(prefix + "_"):
            continue
        rest = k[plen:]
        # rest looks like "<N>_<key>"
        idx_end = rest.find("_")
        if idx_end < 0:
            continue
        idx_str = rest[:idx_end]
        if not idx_str.isdigit():
            continue
        idx = int(idx_str)
        sub_key = rest[idx_end + 1:]
        if suffix_keys and sub_key not in suffix_keys:
            continue
        out.setdefault(idx, {})[sub_key] = v
    return out


def collect_indexed_all(d: dict, prefix: str) -> dict[int, dict[str, str]]:
    """Like :func:`collect_indexed` but keeps every sub-key encountered."""
    out: dict[int, dict[str, str]] = {}
    plen = len(prefix) + 1
    for k, v in d.items():
        if not k.startswith(prefix + "_"):
            continue
        rest = k[plen:]
        idx_end = rest.find("_")
        if idx_end < 0:
            continue
        idx_str = rest[:idx_end]
        if not idx_str.isdigit():
            continue
        idx = int(idx_str)
        sub_key = rest[idx_end + 1:]
        out.setdefault(idx, {})[sub_key] = v
    return out


def join_date_time(date_str: str, time_str: str) -> str:
    """Combine EP ``yyyy-mm-dd`` + ``HH:MM`` into ISO ``yyyy-mm-ddTHH:MM``.

    Returns an empty string if either part is missing/blank.
    """
    d = (date_str or "").strip()
    t = (time_str or "").strip()
    if not d:
        return ""
    if not t:
        t = "00:00"
    return f"{d}T{t}"
