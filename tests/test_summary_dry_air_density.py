"""The summary's dry-air molar density is thermodynamics' (fluxit-172).

The reduction keeps, per slot, ``dry_air_molar_density`` [mol m-3]: the
``RHO_DRY = (p - e) / (R T)`` the flux computation turns a mixing ratio's
covariance into a flux with, from the classing RH's air state -- the
pressure ``slot_pressure`` takes, the air temperature
``slot_air_temperature`` takes, the water vapour of the biomet RH where the
slot's ``rh`` took one, else of the H2O mean, else none (dry air) -- with
where each came from (``dry_air_pa_source``, ``dry_air_ta_source``,
``dry_air_h2o_source``). The host read no density from the reduction and
worked one out from the cell pressure.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from slot_science import slot_science
from test_one_pressure_chain import (
    BM_BAD,
    BM_GAP,
    GAPS,
    N_SLOTS,
    TRUE_ELEV,
    _bm,
    _frame,
    _process_cfg,
    _project,
    _reduce,
    _stats,
)

from fluxit.aggregates import SonicResults
from fluxit.config import normalize_cfg
from fluxit.constants import RU
from fluxit.onboard_products import (
    DRY_AIR_COLUMNS,
    DRY_AIR_H2O_BIOMET,
    DRY_AIR_H2O_EC,
    DRY_AIR_H2O_NONE,
    ec_dry_air_density_sourced,
    rh_from_means,
)
from fluxit.plausibility import elevation_pressure
from fluxit.reduce import REDUCTION_RECIPE_VERSION
from fluxit.steps.flux.thermodynamics import (
    PA_SOURCE_BIOMET,
    PA_SOURCE_EC,
    PA_SOURCE_ELEVATION,
    TA_SOURCE_BIOMET,
    TA_SOURCE_EC,
    TA_SOURCE_SONIC,
    dry_air_molar_density,
    slot_pressure,
    thermodynamics_driver,
)

ELEV = 253.0
TS = 292.0


def _driver(st: dict, bm: dict | None = None, cfg=None, elevation=ELEV) -> dict:
    """thermodynamics' ``td`` for one slot's statistics ``st``."""
    res = SonicResults(anemometer_id="A", st=dict(st))
    _, _, res = thermodynamics_driver(cfg if cfg is not None else normalize_cfg({}, "x.ini"),
                                      {"Site": {"elevation": str(elevation)}}, res, science_variables=slot_science(res.st),
                                      bm=bm or {}, primary_h2o_ga="B")
    return res.td


def _mag(v) -> float:
    return float(getattr(v, "magnitude", v))


def _ours(st: dict, h2o_key: str | None, form: str | None, bm: dict | None = None,
          cfg=None, elevation=ELEV) -> tuple[float, str, str, str]:
    """The summary's density for the same slot, through the reduction's own
    function, with the biomet RH where ``bm`` carries one."""
    ta_key = next((k for k in st if k.startswith("TA@")), None)
    return ec_dry_air_density_sourced(
        h2o_mean=st.get(h2o_key) if h2o_key else None, h2o_form=form,
        t_sonic_k=st["T_SONIC@A"], p_pa=st.get("PA@A"), elevation_m=elevation,
        cfg=cfg if cfg is not None else normalize_cfg({}, "x.ini"), bm=bm,
        ec_ta={ta_key: st[ta_key]} if ta_key else None, sonic_id="A",
        rh_pct=(bm or {}).get("RH"))


_CASES = {
    # name: (statistics, H2O key, form, biomet means)
    "closed path, sonic, elevation": ({"T_SONIC@A": TS, "H2O_MR@B": 0.0133}, "H2O_MR@B",
                                      "MR", None),
    "closed path, EC barometer": ({"T_SONIC@A": TS, "H2O_MR@B": 0.0133, "PA@A": 97_900.0},
                                  "H2O_MR@B", "MR", None),
    "mole fraction, EC TA": ({"T_SONIC@A": TS, "H2O_MF@B": 0.0131, "TA@A": 290.6},
                             "H2O_MF@B", "MF", None),
    "open path, sonic": ({"T_SONIC@A": TS, "H2O_MD@B": 0.55}, "H2O_MD@B", "MD", None),
    "open path, EC TA": ({"T_SONIC@A": TS, "H2O_MD@B": 0.55, "TA@A": 290.4}, "H2O_MD@B",
                         "MD", None),
    "biomet RH, sonic": ({"T_SONIC@A": TS, "H2O_MR@B": 0.0133}, "H2O_MR@B", "MR",
                         {"RH": 58.0}),
    "biomet RH, TA and PA": ({"T_SONIC@A": TS, "H2O_MR@B": 0.0133}, "H2O_MR@B", "MR",
                             {"RH": 58.0, "TA": 290.7, "PA": 98_100.0}),
    "no humidity: NaN H2O": ({"T_SONIC@A": TS, "H2O_MR@B": math.nan}, "H2O_MR@B", "MR", None),
    "no humidity: negative H2O": ({"T_SONIC@A": TS, "H2O_MD@B": -0.01}, "H2O_MD@B", "MD",
                                  None),
    "no humidity: no H2O": ({"T_SONIC@A": TS}, None, None, None),
}


@pytest.mark.parametrize("name", list(_CASES))
def test_the_density_is_the_drivers_rho_dry(name):
    st, h2o_key, form, bm = _CASES[name]
    td = _driver(st, bm)
    rho, *_ = _ours(st, h2o_key, form, bm)
    assert rho == pytest.approx(_mag(td["RHO_DRY"]), rel=1e-12, abs=0.0)


def test_the_sources_name_each_input():
    st = {"T_SONIC@A": TS, "H2O_MR@B": 0.0133}
    assert _ours(st, "H2O_MR@B", "MR")[1:] == (PA_SOURCE_ELEVATION, TA_SOURCE_SONIC,
                                               DRY_AIR_H2O_EC)
    st_ec = {**st, "PA@A": 97_900.0, "TA@A": 290.6}
    assert _ours(st_ec, "H2O_MR@B", "MR")[1:] == (PA_SOURCE_EC, TA_SOURCE_EC, DRY_AIR_H2O_EC)
    bm = {"RH": 58.0, "TA": 290.7, "PA": 98_100.0}
    assert _ours(st, "H2O_MR@B", "MR", bm)[1:] == (PA_SOURCE_BIOMET, TA_SOURCE_BIOMET,
                                                   DRY_AIR_H2O_BIOMET)
    assert _ours({"T_SONIC@A": TS}, None, None)[1:] == (PA_SOURCE_ELEVATION, TA_SOURCE_SONIC,
                                                        DRY_AIR_H2O_NONE)
    # Dry air takes the sonic as it is: no humidity, no correction.
    p, _ = slot_pressure(None, elevation=ELEV)
    assert _ours({"T_SONIC@A": TS}, None, None)[0] == pytest.approx(p / (RU * TS), rel=1e-15)


def test_no_sonic_no_density():
    assert math.isnan(ec_dry_air_density_sourced(
        h2o_mean=0.013, h2o_form="MR", t_sonic_k=None, p_pa=None, elevation_m=ELEV)[0])
    assert dry_air_molar_density(math.nan, t_sonic_k=TS) is None
    assert dry_air_molar_density(98_000.0, t_sonic_k=-1.0) is None


def test_a_stations_long_like_slot():
    """No barometer, no air temperature, a closed path's mixing ratio at 253
    m (station long): the elevation's pressure and the corrected sonic, about
    40 mol m-3 -- not the cell pressure's lower figure."""
    rho, pa_src, ta_src, h2o_src = ec_dry_air_density_sourced(
        h2o_mean=0.01334, h2o_form="MR", t_sonic_k=292.19, p_pa=None, elevation_m=ELEV)
    assert (pa_src, ta_src, h2o_src) == ("elevation", "sonic", "ec")
    p, _ = slot_pressure(None, elevation=ELEV)
    assert p == pytest.approx(elevation_pressure(ELEV), rel=1e-12)
    assert 39.8 < rho < 40.4
    assert rho < p / (RU * 292.19)              # the water's share is not dry air


def _thermo_rho(cfg, d, bm, elevation) -> float:
    res = SonicResults(anemometer_id="A", st=_stats(d))
    _, _, res = thermodynamics_driver(cfg, {"Site": {"elevation": str(elevation)}}, res, science_variables=slot_science(res.st),
                                      bm=bm or {}, primary_h2o_ga="B")
    return _mag(res.td["RHO_DRY"])


def test_the_reductions_density_is_processings(tmp_path, monkeypatch):
    """After the post-merge pass each slot's density is what thermodynamics
    forms under the reduction's fixed rule: the biomet PA where it is
    usable, else the EC PA, else the elevation's, with the sources saying
    which."""
    frames = [_frame(i, with_pa=True) for i in range(N_SLOTS)]
    bms = [_bm(i) for i in range(N_SLOTS)]
    out = _reduce(tmp_path, monkeypatch, frames, bms, TRUE_ELEV, _project(None))
    fixed, _ = _process_cfg(normalize_cfg({}, "x.ini"), out, TRUE_ELEV)
    for i, d in enumerate(frames):
        expected = _thermo_rho(fixed, d, bms[i], TRUE_ELEV)
        assert out["dry_air_molar_density"][i] == pytest.approx(expected, rel=1e-9), i
        pa_src = (PA_SOURCE_BIOMET if i not in (BM_GAP, BM_BAD)
                  else PA_SOURCE_ELEVATION if i in GAPS else PA_SOURCE_EC)
        assert out["dry_air_pa_source"][i] == pa_src, i
        assert out["dry_air_pa_source"][i] == out["rh_ec_pa_source"][i], i
        assert out["dry_air_ta_source"][i] == TA_SOURCE_SONIC, i
        assert out["dry_air_h2o_source"][i] == DRY_AIR_H2O_EC, i
    assert set(DRY_AIR_COLUMNS) <= set(out.columns)


def test_a_biomet_rh_taken_is_the_densitys_water(tmp_path, monkeypatch):
    """Where the slot's ``rh`` is the biomet RH, the density's vapour
    pressure is that RH's, as thermodynamics forms it."""
    frames = [_frame(i, with_pa=False) for i in range(N_SLOTS)]
    p = elevation_pressure(TRUE_ELEV)
    bms = []
    for i, d in enumerate(frames):
        rh_ec = rh_from_means(d["H2O_MIXING_RATIO@B"].mean(), d["T_SONIC@A"].mean(), p)
        bms.append({"RH": float(rh_ec + 2.0 + 0.3 * np.sin(i))})
    out = _reduce(tmp_path, monkeypatch, frames, bms, TRUE_ELEV, _project(None))
    fixed, _ = _process_cfg(normalize_cfg({}, "x.ini"), out, TRUE_ELEV)
    took = out["rh_source"].to_numpy() == "biomet"
    assert took.sum() >= N_SLOTS // 2
    for i, d in enumerate(frames):
        bm = bms[i] if took[i] else {}
        assert out["dry_air_molar_density"][i] == pytest.approx(
            _thermo_rho(fixed, d, bm, TRUE_ELEV), rel=1e-9), i
        assert out["dry_air_h2o_source"][i] == (DRY_AIR_H2O_BIOMET if took[i]
                                                else DRY_AIR_H2O_EC), i


def test_without_an_h2o_column_the_air_is_dry(tmp_path, monkeypatch):
    """A store with no H2O: no RH, and the density is dry air's at the
    elevation's pressure and the sonic as it is, as thermodynamics takes it."""
    frames = [_frame(i, with_pa=False).drop(columns=["H2O_MIXING_RATIO@B"])
              for i in range(4)]
    out = _reduce(tmp_path, monkeypatch, frames, [None] * 4, TRUE_ELEV, _project(None))
    fixed, _ = _process_cfg(normalize_cfg({}, "x.ini"), out, TRUE_ELEV)
    assert out["rh"].isna().all()
    for i, d in enumerate(frames):
        assert out["dry_air_molar_density"][i] == pytest.approx(
            _thermo_rho(fixed, d, None, TRUE_ELEV), rel=1e-9), i
        assert out["dry_air_h2o_source"][i] == DRY_AIR_H2O_NONE
        assert out["dry_air_pa_source"][i] == PA_SOURCE_ELEVATION


def test_the_columns_came_with_recipe_36():
    assert REDUCTION_RECIPE_VERSION >= 36


def test_a_summary_row_has_the_columns():
    """A slot reduced alone carries the columns too (no biomet yet)."""
    from fluxit.onboard_products import compute_slot_summary
    from fluxit.reduce import _build_vid_map, _find_special_cols
    d = _frame(0, with_pa=False)
    vid_map = _build_vid_map(d)
    t_col, p_col, h2o_col = _find_special_cols(vid_map)
    row = compute_slot_summary(d, list(d.columns), timestamp=str(pd.Timestamp("2024-06-01")),
                               filename="f", file_id="", vid_map=vid_map, T_col=t_col,
                               P_col=p_col, h2o_col=h2o_col, elevation_m=TRUE_ELEV)
    assert row["dry_air_pa_source"] == PA_SOURCE_ELEVATION
    assert row["dry_air_h2o_source"] == DRY_AIR_H2O_EC
    assert 30.0 < row["dry_air_molar_density"] < 40.0      # 1300 m
