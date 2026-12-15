"""One classing RH per slot (fluxit-083).

The reduction's ``rh`` (the column the H2O spectral and time-lag assessments
class on), the time lag's RH class and the spectral correction's fc(RH)
lookup all call ``onboard_products.classing_rh`` with their own slot means,
so they cannot drift apart: biomet RH where thermodynamics uses it, else the
estimate from the slot's H2O, sonic temperature and pressure means. A
raw-file RH column is never read -- it may be a cell's (Grey, 10 Nov).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from slot_science import slot_science

from fluxit.aggregates import SonicResults
from fluxit.biomet import BiometBundle
from fluxit.onboard_products import (
    CLASSING_RH_BIOMET,
    CLASSING_RH_EC,
    CLASSING_RH_UNAVAILABLE,
    classing_rh,
    compute_slot_summary,
    ec_classing_rh,
    rh_from_means,
)
from fluxit.plausibility import humidity_corrected_sonic
from fluxit.reduce import _build_vid_map, _find_special_cols, _overlay_biomet_on_summary
from fluxit.steps.flux.spectral_corrections import _get_fratini_fc, _resolve_slot_rh
from fluxit.steps.flux.thermodynamics import (
    ec_humidity,
    saturation_vapour_pressure,
    thermodynamics_driver,
)
from fluxit.steps.raw import compensate_timelag as TL

_TS = "2024-06-01 10:00:00"                     # UTC, as the reduction labels it
_EPOCH = int(pd.Timestamp(_TS, tz="UTC").timestamp())
_ELEV = 300.0
# Thermodynamics' fallback under the default formula, ISA (task 097; it was
# Campbell & Norman's before, while thermodynamics took the ISA one).
_P_ELEV = 101325.0 * (1.0 - 0.0065 * _ELEV / 288.15) ** 5.2561
_MD = {"Site": {"elevation": _ELEV}}


def _frame(*, open_path: bool = False, raw_rh: bool = False, n: int = 6000,
           seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = 0.3 * rng.standard_normal(n)
    d = pd.DataFrame({
        "U@A": 3 + rng.standard_normal(n), "V@A": rng.standard_normal(n), "W@A": w,
        "T_SONIC@A": 291.0 + 0.3 * rng.standard_normal(n),
    })
    if open_path:
        d["H2O_MOLAR_DENSITY@C"] = 0.55 + 0.01 * rng.standard_normal(n)
    else:
        d["H2O_MIXING_RATIO@B"] = 0.0110 + 1e-4 * rng.standard_normal(n)
        d["PA@B"] = 97000.0 + 20.0 * rng.standard_normal(n)
    if raw_rh:
        # The bare column the reduction read first until fluxit-083: an RH
        # that may be a cell's, far from the air's.
        d["RH"] = 12.0
    d.attrs["sa_handle"] = "A"
    return d


def _bundle(bm: dict) -> BiometBundle:
    return BiometBundle(enabled=True, by_slot={_EPOCH: dict(bm)}, vars=list(bm),
                        units={k: "percent" for k in bm}, use_for_td=True)


def reduction_rh(d: pd.DataFrame, cfg: dict, bm: dict | None) -> float:
    """The ``rh`` the reduction stores: the summary's EC half, then the
    biomet overlay, as ``reduce.reduce_store`` runs them."""
    vid_map = _build_vid_map(d)
    t_col, p_col, h2o_col = _find_special_cols(vid_map)
    row = compute_slot_summary(d, list(d.columns), timestamp=_TS, filename="f",
                               file_id="", vid_map=vid_map, T_col=t_col,
                               P_col=p_col, h2o_col=h2o_col, elevation_m=_ELEV)
    if bm:
        _overlay_biomet_on_summary(cfg, [row], _bundle(bm))
    return row["rh"]


def time_lag_rh(d: pd.DataFrame, cfg: dict, bm: dict | None) -> float | None:
    d = d.copy()
    d.attrs.update(sa_handle="A", _biomet_slot=dict(bm) if bm else None)
    return TL._slot_rh(cfg, _MD, d, SonicResults(anemometer_id="A"))


#: The statistics name a gas column by its alias, not its long name: a
#: lookup by long name found nothing at process time and declined every H2O
#: correction (caught by the fluxit-083 bench check).
_ALIASES = {"H2O_MIXING_RATIO": "H2O_MR", "H2O_MOLE_FRACTION": "H2O_MF",
            "H2O_MOLAR_DENSITY": "H2O_MD"}


def _stats(d: pd.DataFrame) -> dict:
    """The slot statistics as ``statistics_driver`` writes them: each
    column's own mean, NaN skipped, under its alias, with a standard
    deviation beside it."""
    st = {}
    for c in d.columns:
        base, _, inst = c.partition("@")
        key = f"{_ALIASES.get(base, base)}@{inst}" if inst else c
        st[key] = float(d[c].mean(skipna=True))
        st[f"{key}_STD"] = float(d[c].std(skipna=True))
    return st


def correction_rh(d: pd.DataFrame, cfg: dict, bm: dict | None) -> float | None:
    rh, _source = _resolve_slot_rh(cfg, _MD, bm or {}, _stats(d), "A")
    return rh


def _all_three(d, cfg, bm) -> list:
    return [reduction_rh(d, cfg, bm), time_lag_rh(d, cfg, bm), correction_rh(d, cfg, bm)]


def _expected_ec(d: pd.DataFrame) -> float:
    ts = float(d["T_SONIC@A"].mean())
    if "H2O_MOLAR_DENSITY@C" in d:
        # an open path's e at the corrected sonic, as thermodynamics forms it
        e, t = ec_humidity(float(d["H2O_MOLAR_DENSITY@C"].mean()), "MD", pa=_P_ELEV,
                           t_sonic_k=ts)
        return 100.0 * e / saturation_vapour_pressure(t)
    return rh_from_means(float(d["H2O_MIXING_RATIO@B"].mean()), ts,
                         float(d["PA@B"].mean()))


@pytest.mark.parametrize("open_path", [False, True], ids=["closed_path", "open_path"])
def test_the_three_give_one_rh_without_biomet(open_path):
    d = _frame(open_path=open_path)
    expected = _expected_ec(d)
    assert 20.0 < expected < 95.0
    for rh in _all_three(d, {}, None):
        assert rh == pytest.approx(expected, rel=1e-9)


def test_the_three_give_one_rh_with_biomet():
    d = _frame()
    for rh in _all_three(d, {}, {"RH": 64.0, "TA": 285.0}):
        assert rh == pytest.approx(64.0)
    # Biomet RH not used for thermodynamics: all three take the EC estimate.
    for rh in _all_three(d, {"biomet.use_for_td.RH": "false"}, {"RH": 64.0}):
        assert rh == pytest.approx(_expected_ec(d), rel=1e-9)


def test_biomet_rh_is_the_variable_thermodynamics_takes():
    """A biomet RH named by its position (RH_1_1_1) is the one thermodynamics
    resolves, and the one all three class by; an out-of-range one is not
    used."""
    d = _frame()
    for rh in _all_three(d, {}, {"RH_1_1_1": 58.5}):
        assert rh == pytest.approx(58.5)
    for rh in _all_three(d, {}, {"RH": -9999.0}):
        assert rh == pytest.approx(_expected_ec(d), rel=1e-9)


def test_a_raw_file_rh_column_is_ignored():
    with_rh, without = _frame(raw_rh=True), _frame()
    for got, ref in zip(_all_three(with_rh, {}, None), _all_three(without, {}, None)):
        assert got == pytest.approx(ref, rel=1e-12)
        assert got != pytest.approx(12.0, abs=1.0)


def test_each_mean_is_the_slots_own():
    """A pressure gap no longer drops the H2O and sonic samples beside it, and
    an all-NaN pressure falls back to the elevation's, as thermodynamics does,
    rather than leaving the slot without an RH."""
    d = _frame()
    d.loc[: len(d) // 3, "PA@B"] = np.nan
    expected = rh_from_means(float(d["H2O_MIXING_RATIO@B"].mean()),
                             float(d["T_SONIC@A"].mean()), float(d["PA@B"].mean()))
    for rh in _all_three(d, {}, None):
        assert rh == pytest.approx(expected, rel=1e-9)
    d["PA@B"] = np.nan
    expected = rh_from_means(float(d["H2O_MIXING_RATIO@B"].mean()),
                             float(d["T_SONIC@A"].mean()), _P_ELEV)
    for rh in _all_three(d, {}, None):
        assert rh == pytest.approx(expected, rel=1e-9)


def test_classing_rh_sources():
    kw = {"h2o_mean": 0.011, "h2o_form": "MR", "t_sonic_k": 291.0, "p_pa": 97000.0}
    assert classing_rh({}, {"RH": 70.0}, **kw) == (70.0, CLASSING_RH_BIOMET)
    rh, src = classing_rh({}, {}, **kw)
    assert src == CLASSING_RH_EC and rh == pytest.approx(rh_from_means(0.011, 291.0, 97000.0))
    # No H2O mean, or one that is not a humidity: no RH from anywhere.
    assert classing_rh({}, {}, **{**kw, "h2o_mean": None}) == (None, CLASSING_RH_UNAVAILABLE)
    assert classing_rh({}, {}, **{**kw, "h2o_mean": -0.001}) == (None, CLASSING_RH_UNAVAILABLE)


def test_a_mole_fraction_and_the_mixing_ratio_it_equals_give_one_rh():
    """Task 085: an H2O mole fraction becomes the mixing ratio exactly,
    MR = MF / (1 - MF). Taken as the mixing ratio it read RH about 1 % low
    at 10 mmol/mol."""
    mr = 0.0110
    mf = mr / (1.0 + mr)
    kw = {"t_sonic_k": 291.0, "p_pa": 97000.0}
    rh_mr = ec_classing_rh(h2o_mean=mr, h2o_form="MR", **kw)
    assert ec_classing_rh(h2o_mean=mf, h2o_form="MF", **kw) == pytest.approx(rh_mr, rel=1e-12)
    # the old reading, MF as MR, is about 1 % of RH low
    assert rh_mr - ec_classing_rh(h2o_mean=mf, h2o_form="MR", **kw) > 0.5
    assert ec_classing_rh(h2o_mean=1.0, h2o_form="MF", **kw) is None

    # the three callers, each with its own slot means
    as_mr = _frame()
    as_mf = as_mr.rename(columns={"H2O_MIXING_RATIO@B": "H2O_MOLE_FRACTION@B"})
    as_mf["H2O_MOLE_FRACTION@B"] = as_mr["H2O_MIXING_RATIO@B"] / (
        1.0 + as_mr["H2O_MIXING_RATIO@B"])
    # the mean of the converted samples is not the converted mean, to the
    # sample variance's curvature term: 1e-8 / 1e-2 of the mixing ratio
    for got, ref in zip(_all_three(as_mf, {}, None), _all_three(as_mr, {}, None)):
        assert got == pytest.approx(ref, rel=1e-5)


# ── The spectral correction looks fc(RH) up at the classing RH ──

class _FcIsRh:
    """An fc(RH) model whose fc is the RH it was evaluated at."""

    def eval(self, rh):
        return float(rh)


def _assessment():
    return SimpleNamespace(classification_mode="static", h2o_fc_model=None,
                           sorbing_fc_models={"h2o": _FcIsRh()})


def _probe_stats() -> dict:
    """A slot whose TA probe reads 2 K above the humidity-corrected sonic --
    inside the 5 K plausibility tolerance, so thermodynamics takes it.

    Each mean comes before its ``_STD``, as the statistics step writes them
    (``steps/stats/statistics.py``): thermodynamics takes the first key that
    parses as an H2O form, and ``H2O_MR@B_STD`` parses as one, so with the
    standard deviation first it read 2e-4 as the H2O mean (task 105)."""
    st = {"T_SONIC@A": 291.0, "H2O_MR@B": 0.011, "H2O_MR@B_STD": 2e-4, "PA@B": 97000.0}
    st["TA@C"] = float(humidity_corrected_sonic(291.0, 0.011, "MR", 97000.0)) + 2.0
    return st


def _thermodynamics_rh(st: dict, bm: dict) -> float:
    res = SonicResults(anemometer_id="A", st=dict(st))
    _cfg, _md, res = thermodynamics_driver({}, dict(_MD), res, science_variables=slot_science(res.st), bm=bm)
    rh = res.td["RH"]
    return float(rh.to("percent").magnitude if hasattr(rh, "to") else rh)


def test_fc_is_looked_up_at_thermodynamics_rh_the_probes_temperature():
    """Since task 101 the classing RH takes thermodynamics' air temperature,
    the probe's where the slot keeps it, so fc is looked up at the RH
    thermodynamics reports; fluxit-083 had looked it up at the sonic's, 2 K
    and a 10-point class away."""
    st = _probe_stats()
    sonic = rh_from_means(0.011, 291.0, 97000.0)
    thermo = _thermodynamics_rh(st, {})
    assert abs(thermo - sonic) > 5.0          # 2 K: another 10-point class
    fc, tp = _get_fratini_fc("h2o", dict(_MD), st, _assessment(), cfg={}, bm={},
                             sa_id="A")
    assert tp is None
    assert fc == pytest.approx(thermo, rel=1e-6)    # thermodynamics' pow(2.718281828, .)


def test_with_biomet_rh_the_lookup_is_unchanged():
    st, bm = _probe_stats(), {"RH": 64.0}
    assert _thermodynamics_rh(st, bm) == pytest.approx(64.0)
    fc, _tp = _get_fratini_fc("h2o", dict(_MD), st, _assessment(), cfg={}, bm=bm,
                              sa_id="A")
    assert fc == pytest.approx(64.0)
