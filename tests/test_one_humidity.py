"""One EC humidity for thermodynamics, the classing RH and the biomet RH's
day test (task 105).

``thermodynamics.ec_humidity`` forms a slot's vapour pressure and air
temperature from the EC system's H2O mean as the driver does where no biomet
RH is used: at a measured TA, the mole fraction times the pressure; at the
sonic, the sonic corrected with the specific humidity and ``e`` (an open
path's at that corrected temperature, solved together since task 107; it was
at the sonic as it is). The classing RH's sonic path took the
mass mixing ratio before (0.02 K at 20 mmol/mol) and an open path's ``e`` at
a fixed point of the corrected sonic; the biomet RH's day test took its own
air temperature, with no day verdict and no use_for_td switch. Each now
equals thermodynamics' own ``td["RH"]`` and ``td["TA"]``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from slot_science import slot_science

from fluxit.aggregates import SonicResults
from fluxit.onboard_products import ec_classing_rh
from fluxit.plausibility import DAY_CONFIRMED, analyser_humidity
from fluxit.steps.flux.thermodynamics import thermodynamics_driver

_ELEV = 300.0
_MD = {"Site": {"elevation": _ELEV}}
_EPOCH0 = int(pd.Timestamp("2024-06-01 10:00:00", tz="UTC").timestamp())

#: The slot statistics, by form, as the statistics step names them: a
#: closed path's mixing ratio or mole fraction with its barometer, an open
#: path's molar density without one (the elevation's pressure).
_FORMS = {
    "MR": ({"H2O_MR@B": 0.020}, "PA@B"),
    "MF": ({"H2O_MF@B": 0.020 / 1.020}, "PA@B"),
    "MD": ({"H2O_MD@C": 0.80}, None),
}


def _td(st: dict, bm: dict | None = None, cfg: dict | None = None) -> dict:
    res = SonicResults(anemometer_id="A", st=dict(st))
    _cfg, _md, res = thermodynamics_driver(cfg or {}, dict(_MD), res, science_variables=slot_science(res.st), bm=bm or {})
    return res.td


def _mag(v, unit):
    return float(v.to(unit).magnitude if hasattr(v, "to") else v)


def _stats(form: str, *, ta: float | None = None) -> tuple[dict, float, list | None]:
    gas, pa_key = _FORMS[form]
    st = {"T_SONIC@A": 296.0, **gas}
    if pa_key:
        st[pa_key] = 97000.0
    if ta is not None:
        st["TA@A"] = ta
    h2o = next(iter(gas.values()))
    return st, h2o, ([97000.0] if pa_key else None)


@pytest.mark.parametrize("form", list(_FORMS))
def test_the_classing_rh_at_the_sonic_is_thermodynamics(form):
    st, h2o, pa = _stats(form)
    td = _td(st)
    assert td["TA_SOURCE"] == "sonic"
    rh = ec_classing_rh(h2o_mean=h2o, h2o_form=form, t_sonic_k=296.0, p_pa=pa,
                        elevation_m=_ELEV, cfg={})
    assert rh == pytest.approx(_mag(td["RH"], "percent"), rel=1e-12)


@pytest.mark.parametrize("form", list(_FORMS))
def test_the_classing_rh_at_a_probe_is_thermodynamics(form):
    st, h2o, pa = _stats(form, ta=294.5)
    td = _td(st)
    assert td["TA_SOURCE"] == "ec" and _mag(td["TA"], "K") == pytest.approx(294.5)
    rh = ec_classing_rh(h2o_mean=h2o, h2o_form=form, t_sonic_k=296.0, p_pa=pa,
                        elevation_m=_ELEV, cfg={}, ec_ta={"TA@A": 294.5}, sonic_id="A")
    assert rh == pytest.approx(_mag(td["RH"], "percent"), rel=1e-12)


def test_the_sonic_correction_takes_the_specific_humidity():
    """At 20 mmol/mol the mass mixing ratio's correction sat 0.02 K warm
    (D4765): about 0.1 RH point at 60 %."""
    st, h2o, pa = _stats("MR")
    rh = ec_classing_rh(h2o_mean=h2o, h2o_form="MR", t_sonic_k=296.0, p_pa=pa,
                        elevation_m=_ELEV, cfg={})
    e = h2o / (1 + h2o) * 97000.0
    q_mass = h2o * 18.015 / 28.97
    t_old = 296.0 / (1 + 0.51 * q_mass)
    t_new = _mag(_td(st)["TA"], "K")
    assert 0.01 < t_new - t_old < 0.03
    rh_old = 100 * e / (np.exp(77.345 + 0.0057 * t_old - 7235.0 / t_old) / t_old ** 8.2)
    assert 0.05 < rh_old - rh < 0.2


# ── The biomet RH's day test takes thermodynamics' air temperature ──

def _summary(bm_ta: list[float], ec_ta: list[float] | None = None) -> pd.DataFrame:
    n = len(bm_ta)
    d = {"timestamp": [pd.Timestamp(_EPOCH0 + 1800 * i, unit="s") for i in range(n)],
         "mean_T_SONIC@A": [296.0 + 0.1 * i for i in range(n)],
         "mean_H2O_MIXING_RATIO@B": [0.015] * n,
         "mean_PA@B": [97000.0] * n,
         "bm_TA": bm_ta, "bm_RH": [60.0] * n}
    if ec_ta is not None:
        d["mean_TA@A"] = ec_ta
    return pd.DataFrame(d)


def _thermo(summary: pd.DataFrame, i: int, cfg: dict | None = None, bm_rh: bool = False):
    """Thermodynamics' (e, TA) for the summary's slot ``i`` without the
    biomet RH (the day test's analyser humidity)."""
    row = summary.iloc[i]
    st = {"T_SONIC@A": row["mean_T_SONIC@A"], "H2O_MR@B": row["mean_H2O_MIXING_RATIO@B"],
          "PA@B": row["mean_PA@B"]}
    if "mean_TA@A" in summary:
        st["TA@A"] = row["mean_TA@A"]
    td = _td(st, bm={"TA": row["bm_TA"]}, cfg=cfg)
    return _mag(td["E"], "Pa"), _mag(td["TA"], "K"), td["TA_SOURCE"]


def test_the_day_test_takes_thermodynamics_air_temperature_slot_by_slot():
    # slot 0 a biomet TA thermodynamics keeps, slot 1 one 8 K off (the
    # sonic's), slot 2 a biomet TA that is NaN (the EC probe's)
    s = _summary([294.0, 304.5, np.nan], ec_ta=[293.0, 293.5, 294.6])
    e_a, rh_a, t = analyser_humidity(s, _ELEV, {})
    sources = []
    for i in range(len(s)):
        e, ta, source = _thermo(s, i)
        sources.append(source)
        assert t[i] == pytest.approx(ta, rel=1e-12)
        assert e_a[i] == pytest.approx(e, rel=1e-12)
        assert rh_a[i] == pytest.approx(100 * e / (
            pow(2.718281828, 77.345 + 0.0057 * ta - 7235.0 / ta) / ta ** 8.2), rel=1e-9)
    assert sources == ["biomet", "sonic:biomet_implausible", "ec"]


def test_the_day_test_follows_the_air_temperatures_day_verdict():
    """A day whose biomet TA does not follow the sonic sends thermodynamics
    to the sonic in every slot of it; the day test now goes with it (it took
    the biomet TA whatever its day)."""
    s = _summary([294.0, 294.2])
    checks = {_EPOCH0 + 1800 * i: {"biomet:TA": DAY_CONFIRMED} for i in range(len(s))}
    _e, _rh, kept = analyser_humidity(s, _ELEV, {})
    _e, _rh, judged = analyser_humidity(s, _ELEV, {}, ta_checks=checks)
    assert kept == pytest.approx([294.0, 294.2])
    cfg = {"_slot_air_checks": {"ta": {"biomet:TA": DAY_CONFIRMED}}}
    for i in range(len(s)):
        _e_i, ta, source = _thermo(s, i, cfg=cfg)
        assert source.startswith("sonic:")
        assert judged[i] == pytest.approx(ta, rel=1e-12)


def test_the_day_test_honours_use_for_td():
    s = _summary([294.0], ec_ta=[293.0])
    cfg = {"biomet.use_for_td.TA": "false"}
    _e, _rh, t = analyser_humidity(s, _ELEV, cfg)
    _e_i, ta, source = _thermo(s, 0, cfg=cfg)
    assert source == "ec" and t[0] == pytest.approx(ta) == pytest.approx(293.0)
