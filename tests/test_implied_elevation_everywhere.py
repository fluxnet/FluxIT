"""One pressure per half hour in a run whose barometer contradicts the declared
elevation (task 092).

Task 088 keeps such a barometer and judges every reading at the elevation it
implies. Thermodynamics now also fills a slot without a reading at that
elevation, and the classing RH -- the reduction's ``rh``, the time lag's RH
class, the spectral correction's fc(RH) lookup -- takes its pressure by the
same verdict, so the four agree on the pressure in every slot. The
reduction cannot see the whole run while it reduces a slot, so it redoes the
EC half after the merge, from the slot means it kept.
"""
from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest

from fluxit import run as run_mod
from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.onboard_products import compute_slot_summary, rh_from_means
from fluxit.plausibility import (
    SLOT_AIR_CHECKS,
    elevation_pressure,
    summary_pressure_verdict,
)
from fluxit.recipe import build_reduction_cfg
from fluxit.reduce import _apply_rh_day_check, _build_vid_map, _find_special_cols
from fluxit.steps.flux.spectral_corrections import _resolve_slot_rh
from fluxit.steps.flux.thermodynamics import thermodynamics_driver
from fluxit.steps.raw import compensate_timelag as TL

TRUE_ELEV = 300.0
WRONG_ELEV = TRUE_ELEV + 1500.0
N_SLOTS = 24
GAPS = {5, 11, 17}                                   # slots without a PA reading
T0 = pd.Timestamp("2024-06-01 00:00:00")
_ALIASES = {"H2O_MIXING_RATIO": "H2O_MR"}


def _frame(i: int) -> pd.DataFrame:
    """Slot ``i``: a closed path's H2O mixing ratio, a sonic and a barometer
    at the true elevation with a few hundred pascals of weather."""
    rng = np.random.default_rng(i)
    n = 3000
    d = pd.DataFrame({
        "U@A": 3 + rng.standard_normal(n), "V@A": rng.standard_normal(n),
        "W@A": 0.3 * rng.standard_normal(n),
        "T_SONIC@A": 288.0 + 0.2 * i + 0.3 * rng.standard_normal(n),
        "H2O_MIXING_RATIO@B": 0.0105 + 1e-4 * i + 1e-4 * rng.standard_normal(n),
    })
    p = elevation_pressure(TRUE_ELEV) * (1 + 0.004 * np.sin(i / 4.0))
    d["PA@B"] = np.nan if i in GAPS else p + 20.0 * rng.standard_normal(n)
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


def _summary(frames, elevation) -> pd.DataFrame:
    rows = []
    for i, d in enumerate(frames):
        vid_map = _build_vid_map(d)
        t_col, p_col, h2o_col = _find_special_cols(vid_map)
        rows.append(compute_slot_summary(
            d, list(d.columns), timestamp=str(T0 + pd.Timedelta(minutes=30 * i)),
            filename="f", file_id="", vid_map=vid_map, T_col=t_col, P_col=p_col,
            h2o_col=h2o_col, elevation_m=elevation))
    return pd.DataFrame(rows)


class _Store:
    def __init__(self, root):
        self._root = root
        self.manifest = types.SimpleNamespace(reduce_notes=[])

    def reduction_dir_for(self, slot_seconds):
        return self._root


@pytest.fixture
def frames():
    return [_frame(i) for i in range(N_SLOTS)]


def _reduce(tmp_path, monkeypatch, frames, elevation) -> pd.DataFrame:
    """The summary's ``rh`` after the reduction's post-merge pass."""
    import fluxit.plausibility
    import fluxit.run
    import fluxit.slot_metadata
    monkeypatch.setattr(fluxit.slot_metadata.SlotMetadata, "from_store",
                        staticmethod(lambda store: None))
    monkeypatch.setattr(fluxit.plausibility, "site_elevations_at",
                        lambda md, epochs: np.full(len(epochs), elevation))
    # The site's time base, which the reduction's day tests -- always on
    # since fluxit-120 -- read from the store's metadata.
    monkeypatch.setattr(fluxit.run, "_site_utc_offset_s", lambda cfg, md, ts: 0)
    _summary(frames, elevation).to_parquet(tmp_path / "summary.parquet", index=False)
    project = normalize_cfg({"biomet.rh_day_check": "false"}, "x.ini")
    _apply_rh_day_check(_Store(tmp_path), build_reduction_cfg(project), project)
    return pd.read_parquet(tmp_path / "summary.parquet")


def _process_cfg(summary, elevation):
    """A slot's cfg as processing hands it: the project's, plus the run's
    barometer verdict where it keeps one (``run._air_checks_by_slot``)."""
    cfg = normalize_cfg({"biomet.rh_day_check": "false"}, "x.ini")
    verdict = summary_pressure_verdict(summary, elevation, cfg)
    return (cfg.copy_with(**{SLOT_AIR_CHECKS: {"pa": verdict}}) if verdict else cfg), verdict


def _thermo_pa(cfg, d, elevation) -> float:
    res = SonicResults(anemometer_id="A", st=_stats(d))
    _, _, res = thermodynamics_driver(cfg, {"Site": {"elevation": str(elevation)}}, res,
                                      bm=None, primary_h2o_ga="B")
    return float(getattr(res.td["PA"], "magnitude", res.td["PA"]))


def _users(cfg, d, elevation) -> tuple[float, float]:
    md = {"Site": {"elevation": elevation}}
    d = d.copy()
    d.attrs.update(sa_handle="A", _biomet_slot=None)
    lag = TL._slot_rh(cfg, md, d, SonicResults(anemometer_id="A"))
    corr, _ = _resolve_slot_rh(cfg, md, {}, _stats(d), "A")
    return lag, corr


def test_the_three_users_take_thermodynamics_pressure_in_a_kept_run(
        tmp_path, monkeypatch, frames):
    out = _reduce(tmp_path, monkeypatch, frames, WRONG_ELEV)
    cfg, verdict = _process_cfg(out, WRONG_ELEV)
    assert verdict is not None and verdict["barometer"] == "ec:PA@B"
    assert verdict["elevation"] == pytest.approx(TRUE_ELEV, abs=60.0)
    for i, d in enumerate(frames):
        p = _thermo_pa(cfg, d, WRONG_ELEV)
        if i in GAPS:      # the implied elevation's pressure, not the declared one's
            assert p == pytest.approx(elevation_pressure(verdict["elevation"], cfg))
        else:              # the barometer
            assert p == pytest.approx(d["PA@B"].mean())
        expected = rh_from_means(d["H2O_MIXING_RATIO@B"].mean(), d["T_SONIC@A"].mean(), p)
        lag, corr = _users(cfg, d, WRONG_ELEV)
        assert out["rh"][i] == pytest.approx(expected, rel=1e-9), i
        assert lag == pytest.approx(expected, rel=1e-9), i
        assert corr == pytest.approx(expected, rel=1e-9), i
    # the slot reduced alone took the declared elevation's pressure for its
    # EC half, about 18 % low; since task 101 the post-merge pass rewrites
    # rh_ec with the whole run's EC half, as rh (no biomet RH here)
    assert np.allclose(out["rh_ec"], out["rh"], rtol=1e-12)


def test_a_normal_run_keeps_its_rh(tmp_path, monkeypatch, frames):
    out = _reduce(tmp_path, monkeypatch, frames, TRUE_ELEV)
    cfg, verdict = _process_cfg(out, TRUE_ELEV)
    assert verdict is None
    np.testing.assert_array_equal(out["rh"].to_numpy(), out["rh_ec"].to_numpy())
    for i, d in enumerate(frames):
        lag, corr = _users(cfg, d, TRUE_ELEV)
        assert lag == pytest.approx(out["rh"][i], rel=1e-9)
        assert corr == pytest.approx(out["rh"][i], rel=1e-9)


def test_the_reduction_redo_is_idempotent(tmp_path, monkeypatch, frames):
    _reduce(tmp_path, monkeypatch, frames, WRONG_ELEV)
    before = (tmp_path / "summary.parquet").stat().st_mtime_ns
    project = normalize_cfg({"biomet.rh_day_check": "false"}, "x.ini")
    _apply_rh_day_check(_Store(tmp_path), build_reduction_cfg(project), project)
    assert (tmp_path / "summary.parquet").stat().st_mtime_ns == before


def test_the_time_lags_reuse_entry_knows_the_barometer_verdict():
    kept = {"pa": {"barometer": "ec:PA@B", "elevation": 300.0}}
    optimized = {"raw.compensate_timelag": "optimized"}
    assert run_mod._reuse_day_verdicts(optimized, kept) == kept
    assert run_mod._reuse_day_verdicts({"raw.compensate_timelag": "covmax"}, kept) is None
    assert run_mod._reuse_day_verdicts(optimized, {"ta": {}}) is None


def test_the_rh_day_test_takes_the_implied_elevation(monkeypatch):
    import fluxit.plausibility as P
    seen = {}

    def fake_table(summary, rule, **kw):
        seen.update(kw)
        return pd.DataFrame(columns=["verdict"])

    monkeypatch.setattr(P, "rh_day_table", fake_table)
    monkeypatch.setattr(P, "rh_day_failures", lambda *a, **k: {})
    monkeypatch.setattr(run_mod, "_site_utc_offset_s", lambda cfg, md, ts: 0)
    summary = pd.DataFrame({"timestamp": [T0]})
    slots = [types.SimpleNamespace(timestamp=int(T0.timestamp()))]
    cfg = normalize_cfg({}, "x.ini")
    run_mod._rh_day_check(cfg, summary, None, slots, {"barometer": "ec:PA@B",
                                                      "elevation": 310.0})
    assert seen["elevation"] == 310.0
