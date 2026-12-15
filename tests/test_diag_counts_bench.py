"""The reduction's summary keeps each instrument's diagnostic drops, per
half-hour (fluxit-233, recipe 47), on the bench's csi-week and ghg-week.

One day of each set, onboarded and reduced with fluxit's defaults (the
fixtures of ``test_found_lags_bench``). For every instrument a registry rule
screens, ``nrex.diag.<handle>`` is in every half-hour of the summary, read
through ``visualization.read_products`` as a UI reads it, and equals the
instrument's rule applied to the stored diagnostic word of that half-hour;
the records are ``n_total_<diagnostic column>``. An instrument no rule
screens (csi-week's CSAT3, ghg-week's uSonic-3) has no count. Skipped where
the bench is absent.
"""
from __future__ import annotations

import configparser
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
from test_found_lags_bench import csi as csi  # noqa: PLC0414
from test_found_lags_bench import ghg as ghg  # noqa: PLC0414
from test_found_lags_bench import pytestmark as pytestmark  # noqa: PLC0414

from fluxit.metadata import parse_diag_rule
from fluxit.store import Store
from fluxit.visualization import read_products


def _registry_rule(section: str):
    reg = configparser.ConfigParser(interpolation=None, strict=False, inline_comment_prefixes=(";",))
    reg.read_string(resources.files("fluxit").joinpath("instruments.ini").read_text(encoding="utf-8"))
    return parse_diag_rule(reg[section]["diag_rule"])


def _check(store: Path, screened: dict[str, tuple[str, str]], unscreened: tuple[str, ...]) -> dict:
    """``screened``: handle -> (its diagnostic column, its registry section)."""
    wanted = (*(f"nrex.diag.{h}" for h in (*screened, *unscreened)),
              *(f"n_total_{col}" for col, _ in screened.values()))
    summary = read_products(store, "summary", wanted, slot_seconds=1800)
    assert len(summary) >= 36
    for h in unscreened:
        assert f"nrex.diag.{h}" not in summary.columns, h
    stamps = ((pd.to_datetime(summary["timestamp"], utc=True) - pd.Timestamp(0, tz="UTC"))
              .dt.total_seconds().astype(int).to_numpy())
    st = Store.open(store)
    dropped: dict[str, int] = {}
    for handle, (col, section) in screened.items():
        rule = _registry_rule(section)
        counts = pd.to_numeric(summary[f"nrex.diag.{handle}"]).to_numpy()
        records = pd.to_numeric(summary[f"n_total_{col}"]).to_numpy()
        assert np.isfinite(counts).all(), f"{handle}: a half-hour without its count"
        assert ((counts >= 0) & (counts <= records)).all()
        for t, n in zip(stamps, counts, strict=True):
            word = pd.to_numeric(st.read_slot_columns(int(t), 1800, [col])[col],
                                 errors="coerce").to_numpy(float)
            assert int(rule.evaluate(word).sum()) == int(n), (handle, int(t))
        dropped[handle] = int(counts.sum())
    return dropped


def test_csi_week_keeps_the_li7500a_and_li7700_drops(csi):
    dropped = _check(csi, {"B": ("GA_DIAG@B", "ga.li7500a"), "C": ("GA_DIAG@C", "ga.li7700")},
                     unscreened=("A",))
    # The first day's afternoon is the gas outage (both analysers' words are
    # missing): the counts are not all zero.
    assert dropped["B"] > 0 and dropped["C"] > 0


def test_ghg_week_keeps_the_li7200s_drops(ghg):
    _check(ghg, {"B": ("GA_DIAG@B", "ga.li7200")}, unscreened=("A",))
