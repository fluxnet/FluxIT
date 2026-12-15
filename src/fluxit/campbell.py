"""Which raw files FluxIT places by the time stamps inside them.

A file read through a ``file_name_template`` is placed by its name. Campbell
binaries are placed by their payload instead, because one file holds many
slots: a TOB1 time series and a TOB3 ring-memory file (both ``.dat``), and an
EasyFlux DL bundle (``.tar``), whose Time_Series table is a TOB1. So is a
LI-COR ``.ghg`` archive holding several file periods (``fluxit.ghg_archive``),
by its members' ``Date`` and ``Time``. Onboarding, the name-collision check and
preflight ask this one question the same way.
"""
from __future__ import annotations

import pathlib

#: The kinds, as fluxit.identify names them.
TOB1 = "tob1"
TOB3 = "tob3"
DL_BUNDLE = "dl-bundle"
GHG_MULTI = "ghg-multi"


def placed_by_payload(path: str | pathlib.Path) -> str | None:
    """``"tob1"``, ``"tob3"``, ``"dl-bundle"`` or ``"ghg-multi"`` for a file
    FluxIT places by its own time stamps; None for every other file."""
    p = pathlib.Path(path)
    suffix = p.suffix.lower()
    if suffix == ".dat":
        from fluxit import tob1, tob3
        if tob1.is_tob1(p):
            return TOB1
        if tob3.is_tob3(p):
            return TOB3
    elif suffix == ".tar":
        from fluxit import dl_bundle
        if dl_bundle.is_dl_bundle(p):
            return DL_BUNDLE
    elif suffix == ".ghg":
        from fluxit import ghg_archive
        if ghg_archive.is_multi(p):
            return GHG_MULTI
    return None
