"""One pressure chain for thermodynamics and the classing RH (task 097).

``thermodynamics.slot_pressure`` is the one pressure of a slot: the biomet PA
thermodynamics takes, else the EC PA, each judged plausible at the run's
elevation, else the pressure at that elevation by the project's formula.
The classing RH takes it in all three of its users -- the reduction's ``rh``
(redone after the merge with the biomet PA from the ``bm_`` echo), the time
lag's RH class and the spectral correction's fc(RH) lookup -- so each equals
``rh_from_means`` at thermodynamics' pressure, slot by slot.

Before this task the classing RH read only the EC PA and fell back to
Campbell & Norman's pressure while thermodynamics took a biomet PA first and
fell back by the project's formula (ISA by default).
"""
from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest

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
from fluxit.steps.flux.thermodynamics import (
    PA_SOURCE_BIOMET,
    PA_SOURCE_DEFAULT,
    PA_SOURCE_EC,
    PA_SOURCE_ELEVATION,
    slot_pressure,
    thermodynamics_driver,
)
from fluxit.steps.raw import compensate_timelag as TL

TRUE_ELEV = 1300.0
N_SLOTS = 12
GAPS = {3, 8}                       # slots without an EC PA reading
BM_GAP = 5                          # a slot whose biomet PA is missing
BM_BAD = 9                          # a slot whose biomet PA is implausible (hPa as Pa x 10)
T0 = pd.Timestamp("2024-06-01 00:00:00")
_ALIASES = {"H2O_MIXING_RATIO": "H2O_MR"}


def _frame(i: int, with_pa: bool) -> pd.DataFrame:
    """Slot ``i``: a closed path's H2O mixing ratio, a sonic, and (with
    ``with_pa``) an EC barometer reading 2 % above the elevation's pressure."""
    rng = np.random.default_rng(100 + i)
    n = 3000
    d = pd.DataFrame({
        "U@A": 3 + rng.standard_normal(n), "V@A": rng.standard_normal(n),
        "W@A": 0.3 * rng.standard_normal(n),
        "T_SONIC@A": 290.0 + 0.3 * i + 0.3 * rng.standard_normal(n),
        "H2O_MIXING_RATIO@B": 0.011 + 1e-4 * i + 1e-4 * rng.standard_normal(n),
    })
    if with_pa:
        p = 1.02 * elevation_pressure(TRUE_ELEV) * (1 + 0.003 * np.sin(i / 3.0))
        d["PA@B"] = np.nan if i in GAPS else p + 20.0 * rng.standard_normal(n)
    d.attrs["sa_handle"] = "A"
    return d


def _bm(i: int) -> dict:
    """Slot ``i``'s biomet means: a PA 1 % below the elevation's pressure, so
    neither the EC PA nor the formula; one slot missing, one implausible."""
    p = 0.99 * elevation_pressure(TRUE_ELEV) * (1 - 0.002 * np.cos(i / 3.0))
    if i == BM_GAP:
        p = np.nan
    elif i == BM_BAD:
        p = 10.0 * p
    return {"PA": float(p)}


def _stats(d: pd.DataFrame) -> dict:
    st = {}
    for c in d.columns:
        base, _, inst = c.partition("@")
        key = f"{_ALIASES.get(base, base)}@{inst}"
        st[key] = float(d[c].mean(skipna=True))
        st[f"{key}_STD"] = float(d[c].std(skipna=True))
    return st


def _project(formula: str | None):
    raw = {"biomet.rh_day_check": "false"}
    if formula:
        raw["flux_computation.barometric_pressure_formula"] = formula
    return normalize_cfg(raw, "x.ini")


class _Store:
    def __init__(self, root):
        self._root = root
        self.manifest = types.SimpleNamespace(reduce_notes=[])

    def reduction_dir_for(self, slot_seconds):
        return self._root


def _reduce(tmp_path, monkeypatch, frames, bms, elevation, project) -> pd.DataFrame:
    """The summary after the reduction's post-merge pass, with the biomet
    means echoed as ``bm_`` columns, as ``_overlay_biomet_on_summary`` does."""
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
    rows = []
    for i, d in enumerate(frames):
        vid_map = _build_vid_map(d)
        t_col, p_col, h2o_col = _find_special_cols(vid_map)
        row = compute_slot_summary(
            d, list(d.columns), timestamp=str(T0 + pd.Timedelta(minutes=30 * i)),
            filename="f", file_id="", vid_map=vid_map, T_col=t_col, P_col=p_col,
            h2o_col=h2o_col, elevation_m=elevation)
        for var, val in (bms[i] or {}).items():
            row[f"bm_{var}"] = val
        rows.append(row)
    pd.DataFrame(rows).to_parquet(tmp_path / "summary.parquet", index=False)
    _apply_rh_day_check(_Store(tmp_path), build_reduction_cfg(project), project)
    return pd.read_parquet(tmp_path / "summary.parquet")


def _process_cfg(project, summary, elevation):
    verdict = summary_pressure_verdict(summary, elevation, project)
    return (project.copy_with(**{SLOT_AIR_CHECKS: {"pa": verdict}}) if verdict
            else project), verdict


def _thermo_pa(cfg, d, bm, elevation) -> float:
    res = SonicResults(anemometer_id="A", st=_stats(d))
    _, _, res = thermodynamics_driver(cfg, {"Site": {"elevation": str(elevation)}}, res,
                                      bm=bm, primary_h2o_ga="B")
    return float(getattr(res.td["PA"], "magnitude", res.td["PA"]))


def _check(out, cfg, frames, bms, elevation) -> list[float]:
    """Each processing user's classing RH equals ``rh_from_means`` at
    thermodynamics' pressure under the project's ``cfg``, and the
    reduction's ``rh`` the same under the defaults: the reduction's rule is
    fixed (fluxit-120), so it equals processing's where the project keeps
    them and departs where it does not. Returns processing's pressures."""
    md = {"Site": {"elevation": elevation}}
    fixed, _ = _process_cfg(normalize_cfg({}, "x.ini"), out, elevation)
    pressures = []
    for i, d in enumerate(frames):
        p = _thermo_pa(cfg, d, bms[i], elevation)
        pressures.append(p)
        expected = rh_from_means(d["H2O_MIXING_RATIO@B"].mean(), d["T_SONIC@A"].mean(), p)
        reduced = rh_from_means(d["H2O_MIXING_RATIO@B"].mean(), d["T_SONIC@A"].mean(),
                                _thermo_pa(fixed, d, bms[i], elevation))
        dd = d.copy()
        dd.attrs.update(sa_handle="A", _biomet_slot=bms[i])
        lag = TL._slot_rh(cfg, md, dd, SonicResults(anemometer_id="A"))
        corr, _ = _resolve_slot_rh(cfg, md, bms[i] or {}, _stats(d), "A")
        assert out["rh"][i] == pytest.approx(reduced, rel=1e-9), i
        assert lag == pytest.approx(expected, rel=1e-9), i
        assert corr == pytest.approx(expected, rel=1e-9), i
    return pressures


def test_a_biomet_pa_is_the_classing_rhs_pressure_as_thermodynamics(tmp_path, monkeypatch):
    frames = [_frame(i, with_pa=True) for i in range(N_SLOTS)]
    bms = [_bm(i) for i in range(N_SLOTS)]
    project = _project(None)
    out = _reduce(tmp_path, monkeypatch, frames, bms, TRUE_ELEV, project)
    cfg, verdict = _process_cfg(project, out, TRUE_ELEV)
    assert verdict is None
    pressures = _check(out, cfg, frames, bms, TRUE_ELEV)
    for i, p in enumerate(pressures):
        if i == BM_BAD or i == BM_GAP:      # no usable biomet PA: the EC one, or the formula
            ref = (elevation_pressure(TRUE_ELEV, cfg) if i in GAPS
                   else frames[i]["PA@B"].mean())
        else:                               # the biomet PA, gap or no EC gap
            ref = bms[i]["PA"]
        assert p == pytest.approx(ref, rel=1e-12), i
    # the slot reduced alone has no biomet: its rh_ec took the EC PA, and
    # since task 101 the post-merge pass rewrites it with the biomet PA's
    assert np.allclose(out["rh_ec"], out["rh"], rtol=1e-12)


def test_without_biomet_use_for_pa_the_ec_pa_stands(tmp_path, monkeypatch):
    frames = [_frame(i, with_pa=True) for i in range(N_SLOTS)]
    bms = [_bm(i) for i in range(N_SLOTS)]
    project = normalize_cfg({"biomet.rh_day_check": "false",
                             "biomet.use_for_td.PA": "false"}, "x.ini")
    out = _reduce(tmp_path, monkeypatch, frames, bms, TRUE_ELEV, project)
    cfg, _ = _process_cfg(project, out, TRUE_ELEV)
    pressures = _check(out, cfg, frames, bms, TRUE_ELEV)
    for i, p in enumerate(pressures):
        ref = elevation_pressure(TRUE_ELEV, cfg) if i in GAPS else frames[i]["PA@B"].mean()
        assert p == pytest.approx(ref, rel=1e-12), i
    # The project's choice does not reach the reduction (fluxit-120), which
    # takes the biomet PA wherever it is usable, as under the defaults.
    for i in range(N_SLOTS):
        if i not in (BM_BAD, BM_GAP):
            assert out["rh_ec_pa_source"][i] == "biomet", i


def test_an_ec_pa_only(tmp_path, monkeypatch):
    frames = [_frame(i, with_pa=True) for i in range(N_SLOTS)]
    bms = [None] * N_SLOTS
    project = _project(None)
    out = _reduce(tmp_path, monkeypatch, frames, bms, TRUE_ELEV, project)
    cfg, _ = _process_cfg(project, out, TRUE_ELEV)
    pressures = _check(out, cfg, frames, bms, TRUE_ELEV)
    for i, p in enumerate(pressures):
        ref = elevation_pressure(TRUE_ELEV, cfg) if i in GAPS else frames[i]["PA@B"].mean()
        assert p == pytest.approx(ref, rel=1e-12), i


@pytest.mark.parametrize("formula", ["isa", "campbell_norman"])
def test_no_pa_takes_the_projects_formula(tmp_path, monkeypatch, formula):
    frames = [_frame(i, with_pa=False) for i in range(N_SLOTS)]
    bms = [None] * N_SLOTS
    project = _project(formula)
    out = _reduce(tmp_path, monkeypatch, frames, bms, TRUE_ELEV, project)
    cfg, verdict = _process_cfg(project, out, TRUE_ELEV)
    assert verdict is None
    pressures = _check(out, cfg, frames, bms, TRUE_ELEV)
    expected = (101325.0 * (1.0 - 0.0065 * TRUE_ELEV / 288.15) ** 5.2561 if formula == "isa"
                else 101300.0 * np.exp(-TRUE_ELEV / 8200.0))
    assert pressures == pytest.approx([expected] * N_SLOTS, rel=1e-12)


@pytest.mark.parametrize("formula", ["isa", "campbell_norman"])
def test_a_kept_run(tmp_path, monkeypatch, formula):
    """The elevation declared 1500 m high: the run keeps its barometer, and
    every user takes the implied elevation's pressure in the gaps."""
    wrong = TRUE_ELEV + 1500.0
    frames = [_frame(i, with_pa=True) for i in range(N_SLOTS)]
    bms = [None] * N_SLOTS
    project = _project(formula)
    out = _reduce(tmp_path, monkeypatch, frames, bms, wrong, project)
    cfg, verdict = _process_cfg(project, out, wrong)
    assert verdict is not None and verdict["barometer"] == "ec:PA@B"
    pressures = _check(out, cfg, frames, bms, wrong)
    for i in GAPS:
        assert pressures[i] == pytest.approx(elevation_pressure(verdict["elevation"], cfg))


def test_slot_pressure_sources():
    cfg = _project(None)
    p_elev = elevation_pressure(TRUE_ELEV, cfg)
    assert slot_pressure(cfg, elevation=TRUE_ELEV, bm={"PA": p_elev * 0.99},
                         ec_pa=p_elev) == (pytest.approx(p_elev * 0.99), PA_SOURCE_BIOMET)
    # an implausible EC candidate gives way to the next, as thermodynamics' order
    assert slot_pressure(cfg, elevation=TRUE_ELEV, bm={},
                         ec_pa=[p_elev / 1000.0, p_elev * 1.01]) == (
        pytest.approx(p_elev * 1.01), PA_SOURCE_EC)
    assert slot_pressure(cfg, elevation=TRUE_ELEV, ec_pa=np.nan) == (
        pytest.approx(p_elev), PA_SOURCE_ELEVATION)
    assert slot_pressure(cfg, elevation=-9999, ec_pa=None) == (101325.0, PA_SOURCE_DEFAULT)


# ── The biomet RH's day test takes the same pressure (task 101) ──────────

def _day_summary() -> pd.DataFrame:
    """A summary whose sonic is instrument B, with two EC barometers (A's
    first in column order, B's the sonic's own) and two biomet PAs; the
    slots' gaps and implausible readings walk every rung of the chain."""
    p0 = elevation_pressure(TRUE_ELEV)
    i = np.arange(N_SLOTS)
    pa_b = 1.02 * p0 * (1 + 0.003 * np.sin(i / 3.0))
    pa_b[[3, 8]] = np.nan                       # the sonic's barometer missing
    pa_b[4] = pa_b[4] / 1000.0                  # ... or in kPa read as Pa
    pa_a = 1.01 * p0 * (1 + 0.002 * np.cos(i / 2.0))
    pa_a[8] = np.nan                            # both missing: the formula
    bm = 0.99 * p0 * (1 - 0.002 * np.cos(i / 3.0))
    bm[BM_GAP], bm[BM_BAD] = np.nan, 10.0 * bm[BM_BAD]
    return pd.DataFrame({
        "timestamp": [T0 + pd.Timedelta(minutes=30 * k) for k in i],
        "mean_T_SONIC@B": 290.0 + 0.3 * i, "mean_H2O_MIXING_RATIO@B": 0.011 + 1e-4 * i,
        "mean_PA@A": pa_a, "mean_PA@B": pa_b, "bm_PA": bm, "bm_PA_2": 0.985 * p0 + 0 * i,
        "bm_TA": 289.0 + 0.3 * i,
    })


def _thermo_pa_of_row(cfg, row, elevation) -> float:
    st = {c[5:]: float(row[c]) for c in row.index if c.startswith("mean_")}
    bm = {c[3:]: float(row[c]) for c in row.index if c.startswith("bm_")}
    res = SonicResults(anemometer_id="B", st=st)
    _, _, res = thermodynamics_driver(cfg, {"Site": {"elevation": str(elevation)}}, res,
                                      bm=bm, primary_h2o_ga="B")
    return float(getattr(res.td["PA"], "magnitude", res.td["PA"]))


@pytest.mark.parametrize("keys", [
    {},
    {"biomet.use_for_td.PA": "false"},
    {"biomet.use_for_td": "false"},
    {"biomet.thermodynamics.PA": "PA_2"},
    {"flux_computation.barometric_pressure_formula": "campbell_norman"},
])
def test_the_rh_day_tests_pressure_is_thermodynamics(keys):
    from fluxit.plausibility import _analyser_pressure, analyser_humidity
    cfg = normalize_cfg(keys, "x.ini")
    s = _day_summary()
    got = _analyser_pressure(s, TRUE_ELEV, cfg)
    want = [_thermo_pa_of_row(cfg, s.iloc[k], TRUE_ELEV) for k in range(len(s))]
    assert got == pytest.approx(want, rel=1e-12)
    e_a = analyser_humidity(s, TRUE_ELEV, cfg)[0]
    x = s["mean_H2O_MIXING_RATIO@B"] / (1 + s["mean_H2O_MIXING_RATIO@B"])
    assert e_a == pytest.approx((x * np.asarray(want)).to_numpy(), rel=1e-12)


def test_the_rh_day_tests_pressure_takes_the_sonics_barometer_first():
    """Without biomet the sonic's own barometer (B) comes before A's, which
    the day test took first before task 101, and A's fills B's gaps."""
    cfg = normalize_cfg({"biomet.use_for_td.PA": "false"}, "x.ini")
    from fluxit.plausibility import _analyser_pressure
    s = _day_summary()
    got = _analyser_pressure(s, TRUE_ELEV, cfg)
    assert got[0] == pytest.approx(s["mean_PA@B"][0], rel=1e-12)
    for k in (3, 4):                            # B missing, B implausible: A
        assert got[k] == pytest.approx(s["mean_PA@A"][k], rel=1e-12)
    assert got[8] == pytest.approx(elevation_pressure(TRUE_ELEV, cfg), rel=1e-12)
