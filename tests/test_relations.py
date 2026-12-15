"""The fits on a run's relations (``fluxit.relations``): the energy balance
line, checked against a hand computation on synthetic data, and the
selection of half-hours a UI plots."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fluxit import relations


def _ols_by_hand(x, y):
    """The textbook line: (X'X)^-1 X'y and s^2 (X'X)^-1 with n - 2 dof."""
    X = np.column_stack([np.ones_like(x), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    s2 = resid @ resid / (len(x) - 2)
    se = np.sqrt(np.diag(s2 * xtx_inv))
    r2 = 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
    return beta, se, r2


def test_energy_balance_line_matches_the_hand_computation_and_recovers_the_truth():
    rng = np.random.default_rng(267)
    x = rng.uniform(-80, 600, 400)
    y = 12.0 + 0.78 * x + rng.normal(0, 25, x.size)
    fit = relations.fit_energy_balance(x, y)
    beta, se, r2 = _ols_by_hand(x, y)
    assert fit["fit"] and fit["reason"] is None and fit["n"] == 400
    assert fit["intercept"] == pytest.approx(beta[0], rel=1e-10)
    assert fit["slope"] == pytest.approx(beta[1], rel=1e-10)
    assert fit["intercept_se"] == pytest.approx(se[0], rel=1e-10)
    assert fit["slope_se"] == pytest.approx(se[1], rel=1e-10)
    assert fit["r2"] == pytest.approx(r2, rel=1e-10)
    assert fit["ebr"] == pytest.approx(y.sum() / x.sum(), rel=1e-12)
    # The known line, within two standard errors.
    assert abs(fit["slope"] - 0.78) < 2 * fit["slope_se"]
    assert abs(fit["intercept"] - 12.0) < 2 * fit["intercept_se"]


def test_energy_balance_ignores_pairs_with_a_missing_value():
    x = np.arange(20.0)
    y = 2 * x + 1
    x[3], y[7] = np.nan, np.nan
    fit = relations.fit_energy_balance(x, y)
    assert fit["n"] == 18
    assert fit["slope"] == pytest.approx(2.0) and fit["intercept"] == pytest.approx(1.0)


def test_too_few_half_hours_is_no_fit_with_a_reason():
    fit = relations.fit_energy_balance(np.arange(5.0), np.arange(5.0))
    assert not fit["fit"] and fit["slope"] is None and fit["n"] == 5
    assert "5 half-hours" in fit["reason"] and "10" in fit["reason"]


def test_a_constant_available_energy_is_no_fit_with_a_reason():
    fit = relations.fit_energy_balance(np.full(30, 100.0), np.arange(30.0))
    assert not fit["fit"] and "does not vary" in fit["reason"]


# ─────────────────────────── a run on disk ───────────────────────────────

def _run(tmp_path, n=96, *, g_columns=("G_1", "G_2"), netrad=True, seed=1):
    """A FluxIT-like output and its clean_fluxes flag frame, half-hourly from
    1 June 2023 00:00 local standard, with H + LE = 5 + 0.8 (NETRAD - G)."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2023-06-01 00:00")
    start = pd.date_range(t0, periods=n, freq="30min")
    end = start + pd.Timedelta(minutes=30)
    hour = start.hour + start.minute / 60
    rn = np.clip(600 * np.sin(np.pi * (hour - 6) / 12), -60, None)
    g1, g2 = 0.08 * rn + 2, 0.12 * rn - 2
    g = (g1 + g2) / 2 if g_columns else 0.0
    turbulent = 5 + 0.8 * (rn - g) + rng.normal(0, 10, n)
    h = 0.4 * turbulent
    le = turbulent - h
    out = pd.DataFrame({
        "TIMESTAMP_START": start.strftime("%Y%m%d%H%M").astype(int),
        "TIMESTAMP_END": end.strftime("%Y%m%d%H%M").astype(int),
        "H": h, "LE": le, "FC": np.zeros(n),
        "NIGHT": (rn <= 0).astype(int),
    })
    if netrad:
        out["NETRAD"] = rn
    for name, v in zip(g_columns, (g1, g2), strict=False):
        out[name] = v
    flags = pd.DataFrame({
        "TIMESTAMP_START": start.strftime("%Y%m%d%H%M"),
        "TIMESTAMP_END": end.strftime("%Y%m%d%H%M"),
        "H": h, "H_MODER_FLAG": 0, "LE": le, "LE_MODER_FLAG": 0,
        "NEE": np.zeros(n), "NEE_MODER_FLAG": 0,
    })
    path = tmp_path / "fluxit__P1__output.csv"
    out.to_csv(path, index=False)
    return path, out, flags


def _write_flags(path, flags):
    flags.to_csv(path.with_name(path.stem + ".flags.csv"), index=False, na_rep="-9999")


def test_energy_balance_of_a_run_takes_the_kept_and_flagged_half_hours(tmp_path):
    path, out, flags = _run(tmp_path)
    flags.loc[10:14, "H"] = np.nan          # discarded: never taken
    flags.loc[20:29, "LE_MODER_FLAG"] = 1    # flagged
    _write_flags(path, flags)
    both = relations.energy_balance(path)
    kept_only = relations.energy_balance(path, classes=("kept",))
    assert both["n"] == 96 - 5 and kept_only["n"] == 96 - 5 - 10
    assert both["x"] == "NETRAD - G" and both["g_columns"] == ["G_1", "G_2"]
    assert both["slope"] == pytest.approx(0.8, abs=3 * both["slope_se"])
    take = np.ones(96, bool)
    take[10:15] = False
    x = (out["NETRAD"] - (out["G_1"] + out["G_2"]) / 2).to_numpy()[take]
    y = (flags["H"] + flags["LE"]).to_numpy()[take]
    by_hand = relations.fit_energy_balance(x, y)
    assert both["slope"] == pytest.approx(by_hand["slope"], rel=1e-12)
    assert both["ebr"] == pytest.approx(y.sum() / x.sum(), rel=1e-12)
    assert both["line"]["x"] == [pytest.approx(x.min()), pytest.approx(x.max())]


def test_the_period_bounds_the_half_hours_by_their_middle(tmp_path):
    path, _, flags = _run(tmp_path)
    _write_flags(path, flags)
    # 06:00..11:59: the half-hours starting 06:00..11:30 have their middle inside.
    fit = relations.energy_balance(path, start="202306010600", end="202306011159")
    assert fit["n"] == 12
    assert fit["start"] == "202306010600" and fit["end"] == "202306011159"


def test_without_a_soil_heat_flux_the_available_energy_is_netrad(tmp_path):
    path, out, flags = _run(tmp_path, g_columns=())
    _write_flags(path, flags)
    fit = relations.energy_balance(path)
    assert fit["x"] == "NETRAD" and fit["g_columns"] == []
    by_hand = relations.fit_energy_balance(out["NETRAD"], flags["H"] + flags["LE"])
    assert fit["slope"] == pytest.approx(by_hand["slope"], rel=1e-12)


def test_without_net_radiation_there_is_no_fit_and_a_reason(tmp_path):
    path, _, flags = _run(tmp_path, netrad=False)
    _write_flags(path, flags)
    fit = relations.energy_balance(path)
    assert not fit["fit"] and fit["reason"] == "the output has no net radiation"


def test_a_run_without_its_flag_frame_is_refused(tmp_path):
    path, _, _ = _run(tmp_path)
    with pytest.raises(FileNotFoundError, match="clean_fluxes"):
        relations.energy_balance(path)


def test_the_command_writes_the_file_beside_the_output(tmp_path):
    path, _, flags = _run(tmp_path)
    _write_flags(path, flags)
    assert relations.main(["energy-balance", "--input", str(path),
                           "--classes", "kept"]) == 0
    written = json.loads((tmp_path / "fluxit__P1__output.energy_balance.json")
                         .read_text(encoding="utf-8"))
    assert written["fit"] is True and written["classes"] == ["kept"]
    assert set(written) >= {"slope", "intercept", "slope_se", "intercept_se", "r2",
                            "n", "ebr", "line", "units", "x", "y", "reason"}


# ─────────────────────────── the light response ──────────────────────────

def test_the_non_rectangular_hyperbola_is_the_textbook_root_and_the_rectangular_at_zero():
    q = np.linspace(0, 2000, 41)
    a, b, theta = 0.04, 22.0, 0.6
    textbook = (a * q + b - np.sqrt((a * q + b) ** 2 - 4 * theta * a * b * q)) / (2 * theta)
    np.testing.assert_allclose(relations.light_gpp(q, a, b, theta), textbook, rtol=1e-12)
    np.testing.assert_allclose(relations.light_gpp(q, a, b, 0.0), a * b * q / (a * q + b),
                               rtol=1e-12)
    # Blackman's two lines at theta = 1.
    np.testing.assert_allclose(relations.light_gpp(q, a, b, 1.0), np.minimum(a * q, b),
                               rtol=1e-12, atol=1e-12)
    assert relations.light_nee(0.0, a, b, 3.0, theta) == pytest.approx(3.0)


def _curve_fit_by_hand(q, y, f, p0, bounds):
    """scipy's curve_fit, an independent route to the same least squares."""
    from scipy.optimize import curve_fit
    popt, pcov = curve_fit(f, q, y, p0=p0, bounds=bounds, max_nfev=20000)
    return popt, np.sqrt(np.diag(pcov))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_rectangular_fit_recovers_known_parameters_within_their_errors(seed):
    rng = np.random.default_rng(seed)
    truth = {"alpha": 0.03, "beta": 25.0, "rd": 4.0}
    q = rng.uniform(0, 1800, 600)
    y = relations.light_nee(q, **truth) + rng.normal(0, 2.0, q.size)
    fit = relations.fit_light_response(q, y)
    assert fit["fit"] and fit["converged"] and fit["model"] == "rectangular"
    assert fit["reason"] is None and fit["n"] == 600 and fit["at_bound"] == []
    assert set(fit["parameters"]) == {"alpha", "beta", "rd"}
    for k, v in truth.items():
        assert abs(fit["parameters"][k] - v) < 2.5 * fit["standard_errors"][k], k
    popt, se = _curve_fit_by_hand(
        q, y, lambda x, a, b, r: relations.light_nee(x, a, b, r),
        [0.02, 20, 2], ([0, 0, -np.inf], [np.inf, np.inf, np.inf]))
    for i, k in enumerate(("alpha", "beta", "rd")):
        assert fit["parameters"][k] == pytest.approx(popt[i], rel=1e-4), k
        assert fit["standard_errors"][k] == pytest.approx(se[i], rel=1e-2), k
    resid = y - relations.light_nee(q, *popt)
    assert fit["r2"] == pytest.approx(1 - resid @ resid / ((y - y.mean()) @ (y - y.mean())),
                                      rel=1e-6)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_non_rectangular_fit_recovers_known_parameters_within_their_errors(seed):
    rng = np.random.default_rng(seed)
    truth = {"alpha": 0.04, "beta": 20.0, "rd": 3.0, "theta": 0.7}
    q = rng.uniform(0, 2000, 1500)
    y = relations.light_nee(q, **truth) + rng.normal(0, 1.0, q.size)
    fit = relations.fit_light_response(q, y, model="non_rectangular")
    assert fit["fit"] and fit["converged"] and fit["at_bound"] == []
    for k, v in truth.items():
        assert abs(fit["parameters"][k] - v) < 2.5 * fit["standard_errors"][k], k
    popt, se = _curve_fit_by_hand(
        q, y, lambda x, a, b, r, t: relations.light_nee(x, a, b, r, t),
        [0.03, 15, 2, 0.5], ([0, 0, -np.inf, 0], [np.inf, np.inf, np.inf, 1]))
    for i, k in enumerate(("alpha", "beta", "rd", "theta")):
        assert fit["parameters"][k] == pytest.approx(popt[i], rel=1e-3), k
        assert fit["standard_errors"][k] == pytest.approx(se[i], rel=2e-2), k


def test_too_few_daytime_half_hours_is_no_fit_with_a_reason():
    fit = relations.fit_light_response(np.arange(10.0) * 100, -np.arange(10.0))
    assert not fit["fit"] and not fit["converged"] and fit["n"] == 10
    assert "20" in fit["reason"] and fit["parameters"] == dict.fromkeys(("alpha", "beta", "rd"))


def test_no_light_is_no_fit_with_a_reason():
    fit = relations.fit_light_response(np.zeros(50), np.ones(50))
    assert not fit["fit"] and "light" in fit["reason"]


def test_an_unknown_model_is_refused():
    with pytest.raises(ValueError, match="rectangular"):
        relations.fit_light_response(np.arange(50.0), np.arange(50.0), model="blackman")


def test_the_light_bins_are_tukey_boxes():
    q = np.array([-3, 10, 20, 30, 40, 99, 150, 160, 170, 180, 190, 195], dtype=float)
    y = np.array([1, 2, 3, 4, 50, 5, -1, -2, -3, -4, -5, -6], dtype=float)
    bins = relations.light_bins(q, y, 100.0)
    assert [(b["lo"], b["hi"], b["n"]) for b in bins] == [(0, 100, 6), (100, 200, 6)]
    first = bins[0]
    v = y[:6]
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    assert (first["q1"], first["median"], first["q3"]) == (q1, med, q3)
    # 50 lies beyond q3 + 1.5 IQR: the whisker stops at 5.
    assert first["whisker_high"] == 5.0 and first["whisker_low"] == 1.0
    assert first["light_median"] == float(np.median(q[:6]))


def _light_run(tmp_path, *, ppfd=True, sw=True, days=6, seed=4):
    """A run whose daytime NEE follows the rectangular hyperbola on PPFD_IN
    (alpha 0.03, beta 25, rd 4), half-hourly from 1 June 2023."""
    rng = np.random.default_rng(seed)
    n = 48 * days
    start = pd.date_range(pd.Timestamp("2023-06-01 00:00"), periods=n, freq="30min")
    end = start + pd.Timedelta(minutes=30)
    hour = start.hour + start.minute / 60
    sun = np.clip(np.sin(np.pi * (hour - 5) / 15), 0, None) * rng.uniform(0.4, 1.0, n)
    par = 1900 * sun
    nee = relations.light_nee(par, 0.03, 25.0, 4.0) + rng.normal(0, 1.5, n)
    out = pd.DataFrame({
        "TIMESTAMP_START": start.strftime("%Y%m%d%H%M").astype(int),
        "TIMESTAMP_END": end.strftime("%Y%m%d%H%M").astype(int),
        "FC": nee, "NIGHT": (sun <= 0).astype(int),
        "PPFD_IN": par if ppfd else -9999.0,
    })
    if sw:
        out["SW_IN"] = par / 2.0
    flags = pd.DataFrame({
        "TIMESTAMP_START": start.strftime("%Y%m%d%H%M"),
        "TIMESTAMP_END": end.strftime("%Y%m%d%H%M"),
        "H": 0.0, "LE": 0.0, "NEE": nee, "NEE_MODER_FLAG": 0,
    })
    path = tmp_path / "fluxit__P1__output.csv"
    out.to_csv(path, index=False)
    return path, out, flags


def test_light_response_of_a_run_takes_kept_daytime_nee_on_ppfd(tmp_path):
    path, out, flags = _light_run(tmp_path)
    flags.loc[30:35, "NEE"] = np.nan        # discarded
    flags.loc[60:65, "NEE_MODER_FLAG"] = 1   # flagged
    _write_flags(path, flags)
    lr = relations.light_response(path)
    day = (out["NIGHT"] != 1).to_numpy()
    take = day & np.isfinite(flags["NEE"].to_numpy())
    assert lr["light"] == "PPFD_IN" and lr["day_from"] == "NIGHT"
    assert lr["model"] == "rectangular" and lr["n"] == int(take.sum())
    assert lr["converged"] and lr["bin_width"] == 100.0
    by_hand = relations.fit_light_response(out["PPFD_IN"][take], flags["NEE"][take])
    assert lr["parameters"] == pytest.approx(by_hand["parameters"], rel=1e-9)
    assert sum(b["n"] for b in lr["bins"]) == lr["n"]
    assert len(lr["curve"]["light"]) == relations.CURVE_POINTS
    assert lr["curve"]["light"][0] == 0 and lr["curve"]["nee"][0] == pytest.approx(
        lr["parameters"]["rd"])
    kept_only = relations.light_response(path, classes=("kept",))
    flagged_in_day = int((day[60:66] & np.isfinite(flags["NEE"].to_numpy()[60:66])).sum())
    assert kept_only["n"] == lr["n"] - flagged_in_day


def test_light_response_falls_back_to_sw_in_and_says_so(tmp_path):
    path, _, flags = _light_run(tmp_path, ppfd=False)
    _write_flags(path, flags)
    lr = relations.light_response(path, model="non_rectangular")
    assert lr["light"] == "SW_IN" and lr["bin_width"] == 50.0
    assert lr["model"] == "non_rectangular" and "theta" in lr["parameters"]


def test_light_response_without_light_is_no_fit_with_a_reason(tmp_path):
    path, _, flags = _light_run(tmp_path, ppfd=False, sw=False)
    _write_flags(path, flags)
    lr = relations.light_response(path)
    assert not lr["fit"] and lr["light"] is None and "incoming light" in lr["reason"]
    assert lr["curve"] is None and lr["bins"] == []


def test_the_ustar_table_takes_its_flagged_half_hours_out(tmp_path):
    path, _, flags = _light_run(tmp_path)
    _write_flags(path, flags)
    ustar = pd.DataFrame({"TIMESTAMP_START": flags["TIMESTAMP_START"],
                          "NEE_USTAR_FLAG": 0})
    ustar.loc[96:143, "NEE_USTAR_FLAG"] = 1   # the third day, whole
    ustar_csv = tmp_path / "u.csv"
    ustar.to_csv(ustar_csv, index=False)
    every = relations.light_response(path)
    less = relations.light_response(path, ustar_csv=ustar_csv)
    day_three = relations.light_response(path, start="202306030000", end="202306032359")
    assert less["n"] == every["n"] - day_three["n"] and day_three["n"] > 0
    assert less["ustar_flags"] == str(ustar_csv)


def test_the_light_response_command_writes_its_file(tmp_path):
    path, _, flags = _light_run(tmp_path)
    _write_flags(path, flags)
    assert relations.main(["light-response", "--input", str(path),
                           "--model", "non_rectangular", "--bin-width", "200"]) == 0
    written = json.loads((tmp_path / "fluxit__P1__output.light_response.json")
                         .read_text(encoding="utf-8"))
    assert written["model"] == "non_rectangular" and written["bin_width"] == 200.0
    assert set(written) >= {"fit", "reason", "n", "converged", "parameters",
                            "standard_errors", "at_bound", "r2", "curve", "bins",
                            "light", "units", "day_from", "classes", "start", "end"}
    assert relations.DEFAULT_LIGHT_RESPONSE_MODEL == "rectangular"
