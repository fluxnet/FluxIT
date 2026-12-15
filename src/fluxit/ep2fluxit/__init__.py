"""EddyPro-to-FluxIT configuration converter.

Converts EP project files (``.eddypro``), GHG metadata (``.metadata``),
biomet metadata (``-biomet.metadata``), and dynamic metadata (CSV) into
the equivalent FluxIT INI/CSV inputs, plus a Markdown report listing
every untranslated EP setting and known scientific caveat.

Entry point: ``python -m fluxit.ep2fluxit ...``  (see :mod:`fluxit.ep2fluxit.cli`).
"""
from __future__ import annotations

from .cli import main, run

__all__ = ["main", "run"]
