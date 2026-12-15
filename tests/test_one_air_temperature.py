"""One air temperature for thermodynamics and the classing RH (task 101).

``thermodynamics.slot_air_temperature`` is the one air temperature of a
slot: the biomet TA thermodynamics takes, else the EC system's, each judged
against the sonic (by its day's verdict, or alone), else the sonic. The
classing RH's EC half takes it in all its users -- the reduction's ``rh``
and ``rh_ec`` (redone after the merge with the ``bm_`` echo), the time lag's
RH class and the spectral correction's fc(RH) lookup -- so where the slot
keeps a measured TA each equals thermodynamics' own RH (``td["RH"]``).

Before this task the EC half always took the humidity-corrected sonic: at
BE-Dor (bedor_biomet), whose sonic reads ~6 K above the biomet TA that
thermodynamics takes, ``rh_ec`` sat 26 RH points (median) below the
biomet RH.
"""
from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest
from slot_science import slot_science

from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.onboard_products import (
    compute_slot_summary,
    rh_at_air_temperature,
    rh_from_means,
    summary_ec_classing_rh,
    summary_ec_classing_rh_sourced,
)
from fluxit.plausibility import SLOT_AIR_CHECKS, elevation_pressure
from fluxit.recipe import build_reduction_cfg
from fluxit.reduce import _apply_rh_day_check, _build_vid_map, _find_special_cols
from fluxit.steps.flux.spectral_corrections import _resolve_slot_rh
from fluxit.steps.flux.thermodynamics import slot_air_temperature, thermodynamics_driver
from fluxit.steps.raw import compensate_timelag as TL

ELEV = 300.0
N_SLOTS = 6
T0 = pd.Timestamp("2024-06-01 00:00:00")
_ALIASES = {"H2O_MIXING_RATIO": "H2O_MR"}


def _frame(i: int, probe_offset_k: float) -> pd.DataFrame:
    """Slot ``i``: a sonic, a closed path's H2O, and a TA probe
    ``probe_offset_k`` from the sonic (about 1.1 K above the corrected one)."""
    rng = np.random.default_rng(300 + i)
    n = 3000
    ts = 295.0 + 0.4 * i
    d = pd.DataFrame({
        "U@A": 3 + rng.standard_normal(n), "V@A": rng.standard_normal(n),
        "W@A": 0.3 * rng.standard_normal(n),
        "T_SONIC@A": ts + 0.3 * rng.standard_normal(n),
        "H2O_MIXING_RATIO@B": 0.012 + 1e-4 * i + 1e-4 * rng.standard_normal(n),
        "TA@A": ts + probe_offset_k + 0.1 * rng.standard_normal(n),
    })
    d.attrs["sa_handle"] = "A"
    return d


def _stats(d: pd.DataFrame) -> dict:
    st = {}
    for c in d.columns:
        base, _, inst = c.partition("@")
        key = f"{_ALIASES.get(base, base)}@{inst}"
        st[key] = float(d[c].mean(skipna=True))
        st[f"{key}_STD"] = float(d[c].std(skipna=True))
    return st


class _Store:
    def __init__(self, root):
        self._root = root
        self.manifest = types.SimpleNamespace(reduce_notes=[])

    def reduction_dir_for(self, slot_seconds):
        return self._root


def _reduce(tmp_path, monkeypatch, frames, bms, project) -> pd.DataFrame:
    import fluxit.plausibility
    import fluxit.run
    import fluxit.slot_metadata
    monkeypatch.setattr(fluxit.slot_metadata.SlotMetadata, "from_store",
                        staticmethod(lambda store: None))
    # The site's time base, which the reduction's day tests -- always on
    # since fluxit-120 -- read from the store's metadata.
    monkeypatch.setattr(fluxit.run, "_site_utc_offset_s", lambda cfg, md, ts: 0)
    monkeypatch.setattr(fluxit.plausibility, "site_elevations_at",
                        lambda md, epochs: np.full(len(epochs), ELEV))
    rows = []
    for i, d in enumerate(frames):
        vid_map = _build_vid_map(d)
        t_col, p_col, h2o_col = _find_special_cols(vid_map)
        row = compute_slot_summary(
            d, list(d.columns), timestamp=str(T0 + pd.Timedelta(minutes=30 * i)),
            filename="f", file_id="", vid_map=vid_map, T_col=t_col, P_col=p_col,
            h2o_col=h2o_col, elevation_m=ELEV)
        for var, val in (bms[i] or {}).items():
            row[f"bm_{var}"] = val
        rows.append(row)
    pd.DataFrame(rows).to_parquet(tmp_path / "summary.parquet", index=False)
    _apply_rh_day_check(_Store(tmp_path), build_reduction_cfg(project), project)
    return pd.read_parquet(tmp_path / "summary.parquet")


def _thermo(cfg, d, bm):
    res = SonicResults(anemometer_id="A", st=_stats(d))
    _, _, res = thermodynamics_driver(cfg, {"Site": {"elevation": str(ELEV)}}, res, science_variables=slot_science(res.st),
                                      bm=bm, primary_h2o_ga="B")
    td = res.td
    return (float(getattr(td["TA"], "magnitude", td["TA"])),
            float(getattr(td["PA"], "magnitude", td["PA"])),
            float(getattr(td["RH"], "magnitude", td["RH"])), td["TA_SOURCE"])


def _users(cfg, d, bm) -> tuple[float, float]:
    """The time lag's and the spectral correction's classing RH."""
    md = {"Site": {"elevation": ELEV}}
    dd = d.copy()
    dd.attrs.update(sa_handle="A", _biomet_slot=bm)
    lag = TL._slot_rh(cfg, md, dd, SonicResults(anemometer_id="A"))
    corr, _ = _resolve_slot_rh(cfg, md, bm or {}, _stats(d), "A")
    return lag, corr


def _project(**keys):
    return normalize_cfg({"biomet.rh_day_check": "false", **keys}, "x.ini")


def test_a_kept_probe_is_the_classing_rhs_air_temperature(tmp_path, monkeypatch):
    frames = [_frame(i, -3.0) for i in range(N_SLOTS)]
    bms = [None] * N_SLOTS
    project = _project()
    out = _reduce(tmp_path, monkeypatch, frames, bms, project)
    assert list(out["rh_ec_ta_col"]) == ["TA@A"] * N_SLOTS
    assert list(out["rh_ec_ta_source"]) == ["ec"] * N_SLOTS
    for i, d in enumerate(frames):
        ta, pa, rh_td, source = _thermo(project, d, None)
        assert source == "ec" and ta == pytest.approx(d["TA@A"].mean(), rel=1e-12)
        expected = rh_at_air_temperature(d["H2O_MIXING_RATIO@B"].mean(), "MR", ta, pa)
        assert rh_td == pytest.approx(expected, rel=1e-6), i     # pow(2.718281828, .)
        lag, corr = _users(project, d, None)
        for got in (out["rh"][i], out["rh_ec"][i], lag, corr):
            assert got == pytest.approx(expected, rel=1e-12), i
        # the sonic would have read it a few points lower
        assert expected > rh_from_means(d["H2O_MIXING_RATIO@B"].mean(),
                                        d["T_SONIC@A"].mean(), pa) + 3.0


def test_a_dead_probe_leaves_the_corrected_sonic(tmp_path, monkeypatch):
    frames = [_frame(i, -40.0) for i in range(N_SLOTS)]
    bms = [None] * N_SLOTS
    project = _project()
    out = _reduce(tmp_path, monkeypatch, frames, bms, project)
    # the probe the reduction saw, and the source it took: the sonic (task 107)
    assert list(out["rh_ec_ta_col"]) == ["TA@A"] * N_SLOTS
    assert list(out["rh_ec_ta_source"]) == ["sonic:ec_implausible"] * N_SLOTS
    for i, d in enumerate(frames):
        _, pa, _, source = _thermo(project, d, None)
        assert source == "sonic:ec_implausible"
        expected = rh_from_means(d["H2O_MIXING_RATIO@B"].mean(), d["T_SONIC@A"].mean(), pa)
        lag, corr = _users(project, d, None)
        for got in (out["rh"][i], out["rh_ec"][i], lag, corr):
            assert got == pytest.approx(expected, rel=1e-12), i


def test_a_biomet_ta_comes_first_and_reaches_rh_ec_after_the_merge(tmp_path, monkeypatch):
    frames = [_frame(i, -40.0) for i in range(N_SLOTS)]
    bms = [{"TA": float(d["T_SONIC@A"].mean()) - 2.0,
            "PA": 0.99 * elevation_pressure(ELEV)} for d in frames]
    project = _project()
    out = _reduce(tmp_path, monkeypatch, frames, bms, project)
    assert list(out["rh_ec_ta_source"]) == ["biomet"] * N_SLOTS
    for i, d in enumerate(frames):
        ta, pa, rh_td, source = _thermo(project, d, bms[i])
        assert source == "biomet" and ta == pytest.approx(bms[i]["TA"])
        assert pa == pytest.approx(bms[i]["PA"])
        expected = rh_at_air_temperature(d["H2O_MIXING_RATIO@B"].mean(), "MR", ta, pa)
        assert rh_td == pytest.approx(expected, rel=1e-6), i
        lag, corr = _users(project, d, bms[i])
        for got in (out["rh"][i], out["rh_ec"][i], lag, corr):
            assert got == pytest.approx(expected, rel=1e-12), i


def test_a_day_for_the_sonic_sends_the_probe_to_the_sonic(tmp_path, monkeypatch):
    """A day verdict (task 086) that takes the sonic for ``ec:TA@A``: the
    post-merge pass and the processing users follow it, as thermodynamics."""
    frames = [_frame(i, -3.0) for i in range(N_SLOTS)]
    project = _project()
    out = _reduce(tmp_path, monkeypatch, frames, [None] * N_SLOTS, project)
    redone = summary_ec_classing_rh(out, ELEV, {}, None, [{"ec:TA@A": "far"}] * N_SLOTS)
    _rh, sources = summary_ec_classing_rh_sourced(out, ELEV, {}, None,
                                                  [{"ec:TA@A": "far"}] * N_SLOTS)
    assert list(sources) == ["sonic:ec_day_far"] * N_SLOTS
    cfg = project.copy_with(**{SLOT_AIR_CHECKS: {"ta": {"ec:TA@A": "far"}}})
    for i, d in enumerate(frames):
        _, pa, _, source = _thermo(cfg, d, None)
        assert source == "sonic:ec_day_far"
        expected = rh_from_means(d["H2O_MIXING_RATIO@B"].mean(), d["T_SONIC@A"].mean(), pa)
        lag, corr = _users(cfg, d, None)
        for got in (redone[i], lag, corr):
            assert got == pytest.approx(expected, rel=1e-12), i


def test_slot_air_temperature_off_switch_keeps_any_ta():
    cfg = normalize_cfg({"flux_computation.air_temperature_sonic_fallback": "false"}, "x.ini")
    st = {"T_SONIC@A": 300.0, "TA@A": 260.0}
    assert slot_air_temperature(cfg, bm=None, st=st, sonic_id="A", h2o=0.01,
                                h2o_form="MR", pa=1e5) == (260.0, "ec", False)
    assert slot_air_temperature({}, bm=None, st=st, sonic_id="A", h2o=0.01,
                                h2o_form="MR", pa=1e5) == (300.0, "sonic:ec_implausible", True)
    assert slot_air_temperature({}, bm=None, st={"T_SONIC@A": 300.0}, sonic_id="A") == (
        300.0, "sonic", True)
