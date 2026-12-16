"""Compare EddyPro FLUXNET output with FluxIT output for an e2e test.

Loads the EP FLUXNET CSV and the latest FluxIT output CSV from the test folder,
aligns rows by timestamp, and compares key variables.

Evaluation tiers:
  * DATA QUALITY — a physical-plausibility pre-filter drops slots whose EP or
    FluxIT value is outside a per-variable physical band (riming / sensor-fault
    slots emit impossible values like H ~ 1e7 W/m²); what/why/how-many is
    always reported, never silent. Riming sites self-identify via the deep-cold
    mean air temperature on the flagged slots.
  * FULL (all surviving slots) + CORE (top 1% by |FluxIT-EP| trimmed) + a
    per-variable outlier list.
  * SWEEP — a Theil–Sen robust slope/intercept headline (outlier-immune, no
    trimming) plus, for each flux variable, the *minimum* trim each criterion
    independently needs: slope (|slope-1| ≤ tol), R² (≥ tol), offset
    (|intercept| ≤ rel·RMS(EP)). NR ("not reached") is itself the finding — a
    genuine systematic, not outliers.

Optionally writes a PDF report (--pdf-out PATH, default
``<test_folder>/comparison_report.pdf``) mirroring the tables with a scatter
plot per key variable.

Usage:
    python tests/e2e/e2e_compare.py <test_folder>
    python tests/e2e/e2e_compare.py <test_folder> --no-pdf
    python tests/e2e/e2e_compare.py <test_folder> --slope-tol 0.01 --r2-tol 0.99
    python tests/e2e/e2e_compare.py <test_folder> --no-quality-filter --no-sweep
"""

import argparse
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as _spstats

# ── Column mapping: (EP name, FluxIT name, label, unit, [kind]) ─────────────────
#
# Optional 5th field "kind" selects how the row is evaluated:
#   "flux"  (default) — N / means / diffs / RMSE / MaxAbsDiff + NSE/R²/slope/intercept.
#                       NSE is agreement with the 1:1 line; R² is the OLS
#                       coefficient of determination. They are different
#                       numbers and both are reported.
#                       Standard linear-regression metrics on FluxIT vs EP.
#   "ratio" — N / means / diffs / RMSE / MaxAbsDiff + bias%/relRMSE%/P5/P95/within±1%.
#             For near-constant multipliers (SCF) where R² collapses on small
#             variance; multiplicative agreement on r = FluxIT/EP is what matters.
#   "count" — N / means / diffs / RMSE / MaxAbsDiff only, plus a "divergent by
#             design" marker. For step diagnostics that diverge by construction
#             (EP inline interpolation vs FluxIT NaN) — see EP_DIFFERENCES.md §1.
COLUMN_MAP = [
    # Fluxes
    ("H",                "H",                       "H  (sensible heat)",    "W/m2"),
    ("LE",               "LE",                      "LE (latent heat)",      "W/m2"),
    ("FC",               "FC",                      "FC (CO2 flux)",         "umol/m2/s"),
    ("FH2O",             "FH2O",                    "FH2O",                  "mmol/m2/s"),
    ("FCH4",             "FCH4",                    "FCH4 (CH4 flux)",       "nmol/m2/s"),
    ("FN2O",             "FN2O",                    "FN2O (N2O flux)",       "nmol/m2/s"),
    ("TAU",              "TAU",                      "TAU (momentum)",        "kg/m/s2"),
    # Turbulence
    ("USTAR",            "USTAR",                   "u*",                    "m/s"),
    ("MO_LENGTH",        "MO_LENGTH",               "L (Obukhov)",           "m"),
    ("ZL",               "ZL",                      "z/L (stability)",       "--"),
    # Wind
    ("WS",               "WS",                      "wind speed",            "m/s"),
    ("WD",               "WD",                      "wind direction",        "deg"),
    # Rotation
    ("ROT_YAW",          "ROT_YAW",                 "rotation yaw",          "deg"),
    ("ROT_PITCH",        "ROT_PITCH",               "rotation pitch",        "deg"),
    # Thermodynamics
    ("T_SONIC",          "T_SONIC",                 "T sonic",               "degC"),
    # EddyPro's *_EP are the values its flux equations used (biomet when
    # available); FluxIT's are the *_USED columns. Its bare TA / PA / RH are
    # the biomet station's, or the EC system's own where there is no biomet.
    ("TA_EP",            "TA_USED",                 "T air",                 "degC"),
    ("PA_EP",            "PA_USED",                 "pressure",              "kPa"),
    ("RH_EP",            "RH_USED",                 "rel. humidity",         "%"),
    ("VPD_EP",           "VPD_USED",                "VPD",                   "hPa"),
    # Concentrations
    ("CO2_MIXING_RATIO", "CO2_DRY",                 "CO2 (dry)",             "umol/mol"),
    ("H2O_MIXING_RATIO", "H2O_DRY",                 "H2O (dry)",             "mmol/mol"),
    ("CO2",              "CO2",                      "CO2 (mole frac)",       "umol/mol"),
    ("H2O",              "H2O",                      "H2O (mole frac)",       "mmol/mol"),
    # SCF — ratio kind: near-constant multipliers; R² collapses on small variance.
    ("TAU_SCF",          "TAU_SCF",                 "TAU SCF",               "--", "ratio"),
    ("H_SCF",            "H_SCF",                   "H SCF",                 "--", "ratio"),
    ("LE_SCF",           "LE_SCF",                  "LE SCF",                "--", "ratio"),
    ("ET_SCF",           "ET_SCF",                  "ET SCF",                "--", "ratio"),
    ("FC_SCF",           "FC_SCF",                  "FC SCF",                "--", "ratio"),
    ("FH2O_SCF",         "FH2O_SCF",                "FH2O SCF",              "--", "ratio"),
    # NREX (records excluded by amplitude limits) — count kind: diverges by design.
    ("U_ABSLIM_NREX",    "U_ABSLIM_NREX",           "U abslim nrex",         "#", "count"),
    ("V_ABSLIM_NREX",    "V_ABSLIM_NREX",           "V abslim nrex",         "#", "count"),
    ("W_ABSLIM_NREX",    "W_ABSLIM_NREX",           "W abslim nrex",         "#", "count"),
    ("T_SONIC_ABSLIM_NREX", "T_SONIC_ABSLIM_NREX",  "Ts abslim nrex",        "#", "count"),
    ("CO2_ABSLIM_NREX",  "CO2_ABSLIM_NREX",         "CO2 abslim nrex",       "#", "count"),
    ("H2O_ABSLIM_NREX",  "H2O_ABSLIM_NREX",         "H2O abslim nrex",       "#", "count"),
    # Spike detection — count kind.
    ("U_NUM_SPIKES",      "U_NUM_SPIKES",            "U num spikes",          "#", "count"),
    ("V_NUM_SPIKES",      "V_NUM_SPIKES",            "V num spikes",          "#", "count"),
    ("W_NUM_SPIKES",      "W_NUM_SPIKES",            "W num spikes",          "#", "count"),
    ("T_SONIC_NUM_SPIKES","T_SONIC_NUM_SPIKES",      "Ts num spikes",         "#", "count"),
    ("CO2_NUM_SPIKES",    "CO2_NUM_SPIKES",           "CO2 num spikes",        "#", "count"),
    ("H2O_NUM_SPIKES",    "H2O_NUM_SPIKES",           "H2O num spikes",        "#", "count"),
    ("U_SPIKE_NREX",      "U_SPIKE_NREX",            "U spike nrex",          "#", "count"),
    ("V_SPIKE_NREX",      "V_SPIKE_NREX",            "V spike nrex",          "#", "count"),
    ("W_SPIKE_NREX",      "W_SPIKE_NREX",            "W spike nrex",          "#", "count"),
    ("T_SONIC_SPIKE_NREX","T_SONIC_SPIKE_NREX",      "Ts spike nrex",         "#", "count"),
    ("CO2_SPIKE_NREX",    "CO2_SPIKE_NREX",           "CO2 spike nrex",        "#", "count"),
    ("H2O_SPIKE_NREX",    "H2O_SPIKE_NREX",           "H2O spike nrex",        "#", "count"),
    # Timelag
    ("CO2_TLAG_USED",     "CO2_TLAG_USED",           "CO2 tlag used",         "s"),
    ("CO2_TLAG_ACTUAL",   "CO2_TLAG_ACTUAL",          "CO2 tlag actual",       "s"),
    ("CO2_TLAG_NOMINAL",  "CO2_TLAG_NOMINAL",         "CO2 tlag nominal",      "s"),
    ("H2O_TLAG_USED",     "H2O_TLAG_USED",           "H2O tlag used",         "s"),
    ("H2O_TLAG_ACTUAL",   "H2O_TLAG_ACTUAL",          "H2O tlag actual",       "s"),
    ("H2O_TLAG_NOMINAL",  "H2O_TLAG_NOMINAL",         "H2O tlag nominal",      "s"),
    # WD filter: EP WD_FILTER_NREX is cumulative (unusable), so we don't
    # compare it directly. Instead compare via load_ep_fluxnet which
    # computes EP_WD_FILTER_NREX = FILE_NR - WD_FILTER_NR.
    ("EP_WD_FILTER_NREX", "WD_FILTER_NREX",          "WD filter nrex",        "#", "count"),
]

# Note shown next to "count"-kind rows to make their by-design divergence
# explicit instead of dropping nonsense regression numbers there.
_COUNT_NOTE = "divergent by design — see EP_DIFFERENCES.md §1"


def _entry_fields(entry: tuple) -> tuple[str, str, str, str, str]:
    """Unpack a COLUMN_MAP entry, defaulting kind to "flux" for 4-tuples."""
    ep_col, fluxit_col, label, unit = entry[:4]
    kind = entry[4] if len(entry) > 4 else "flux"
    return ep_col, fluxit_col, label, unit, kind


def load_ep_fluxnet(test_folder: Path) -> pd.DataFrame:
    """Load the EddyPro FLUXNET CSV, index by end-of-period label."""
    candidates = sorted(test_folder.glob("out_eddypro/*fluxnet*.csv"))
    if not candidates:
        raise SystemExit("No EddyPro FLUXNET output found in out_eddypro/")
    path = candidates[-1]  # latest
    print(f"  EP file: {path.name}")
    df = pd.read_csv(path, na_values=["-9999", "-9999.0", "NaN", ""])
    # TIMESTAMP_END is end-of-period in local standard time: YYYYMMDDHHmm
    df["_slot"] = df["TIMESTAMP_END"].astype(str)
    # EP WD_FILTER_NREX is cumulative (bug); compute per-slot from NR columns.
    # Use CUSTOM_FILTER_NR - WD_FILTER_NR (records lost between custom and WD stages).
    # Note: on files shorter than expected, EP pads to EXPECT_NR with error values
    # which inflates the difference. These slots will show a false discrepancy.
    if "CUSTOM_FILTER_NR" in df.columns and "WD_FILTER_NR" in df.columns:
        df["EP_WD_FILTER_NREX"] = pd.to_numeric(df["CUSTOM_FILTER_NR"], errors="coerce") - \
                                   pd.to_numeric(df["WD_FILTER_NR"], errors="coerce")
    return df.set_index("_slot").sort_index()


def load_fluxit(test_folder: Path) -> pd.DataFrame:
    """Load the latest FluxIT output CSV, index by end-of-period label."""
    candidates = sorted(test_folder.glob("out_fluxit/*output*.csv"))
    if not candidates:
        raise SystemExit("No FluxIT output found in out_fluxit/")
    path = candidates[-1]
    print(f"  FluxIT file: {path.name}")
    df = pd.read_csv(path, na_values=["", "NaN", "-9999", "-9999.0"])
    # ts_label is end-of-period in local standard time: YYYYMMDD_HHMM
    # Strip underscore to match EP format (YYYYMMDDHHmm)
    df["_slot"] = df["ts_label"].str.replace("_", "", regex=False)
    return df.set_index("_slot").sort_index()


def _base_stats(ev: np.ndarray, cv: np.ndarray) -> dict:
    """N / means / MeanDiff / RMSE / MaxAbsDiff — common to all kinds."""
    n = len(ev)
    diff = cv - ev
    return {
        "n": n,
        "ep_mean": float(np.mean(ev)) if n else float("nan"),
        "fluxit_mean": float(np.mean(cv)) if n else float("nan"),
        "mean_diff": float(np.mean(diff)) if n else float("nan"),
        "rmse": float(np.sqrt(np.mean(diff**2))) if n else float("nan"),
        "max_abs": float(np.max(np.abs(diff))) if n else float("nan"),
    }


def _flux_stats(ev: np.ndarray, cv: np.ndarray) -> dict:
    """Linear regression FluxIT = slope*EP + intercept on top of the base stats.

    Emits TWO goodness-of-fit numbers, because they are not the same thing and
    this function used to report one under the other's name:

    * ``nse``  Nash-Sutcliffe efficiency, ``1 - sum((y-x)^2)/sum((x-xbar)^2)``.
      Measures agreement with the 1:1 line, so it penalises bias and slope
      error. This is the quantity that was previously emitted as ``r2``, and it
      is what the numbers quoted in tests/e2e/TEST_LOG.md are — the historical
      narrative depends on it, so it is kept and merely named correctly.
    * ``r2``   the ordinary least-squares coefficient of determination, i.e.
      the squared Pearson correlation. Measures how much of the variance the
      fitted line explains, and is indifferent to bias. This is what a reader
      expects from a column labelled R-squared.

    NSE <= R2 always, with equality only for a perfect 1:1 fit. The sweep
    criterion deliberately keeps using ``nse`` so the trim it selects is
    unchanged by this renaming.
    """
    out = _base_stats(ev, cv)
    n = out["n"]
    if n >= 2:
        ss_res = float(np.sum((cv - ev) ** 2))
        ss_tot = float(np.sum((ev - np.mean(ev)) ** 2))
        if ss_tot > 0:
            out["nse"] = 1.0 - ss_res / ss_tot
            out["slope"] = float(np.sum((ev - np.mean(ev)) * (cv - np.mean(cv))) / ss_tot)
            out["intercept"] = float(np.mean(cv) - out["slope"] * np.mean(ev))
            # True OLS R^2 = squared Pearson correlation of (ev, cv).
            cv_var = float(np.sum((cv - np.mean(cv)) ** 2))
            if cv_var > 0:
                cov = float(np.sum((ev - np.mean(ev)) * (cv - np.mean(cv))))
                out["r2"] = (cov * cov) / (ss_tot * cv_var)
            else:
                out["r2"] = float("nan")
        else:
            out["nse"] = out["r2"] = float("nan")
            out["slope"] = out["intercept"] = float("nan")
    else:
        out["nse"] = out["r2"] = float("nan")
        out["slope"] = out["intercept"] = float("nan")
    return out


def _ratio_stats(ev: np.ndarray, cv: np.ndarray) -> dict:
    """Ratio-based metrics for near-constant SCF rows.

    Computes r = FluxIT/EP per overlapping slot (guarding EP ≈ 0). Reports:
      * bias%       — (mean(r) − 1) × 100, the multiplicative flux bias
      * relRMSE%    — RMSE / mean(|EP|) × 100
      * P5 / P95    — 5th–95th percentile of r (consistency band)
      * within±1%   — fraction of slots with |r − 1| < 0.01

    R² and slope are deliberately NOT included: on near-constant
    multipliers the regression denominator (SS_tot) collapses and the
    numbers become meaningless.
    """
    out = _base_stats(ev, cv)
    mask = np.abs(ev) > 1e-10
    if int(mask.sum()) < 1:
        out.update(bias_pct=float("nan"), rel_rmse_pct=float("nan"),
                   p5=float("nan"), p95=float("nan"),
                   within_1pct=float("nan"))
        return out
    ev_m = ev[mask]
    cv_m = cv[mask]
    r = cv_m / ev_m
    diff = cv_m - ev_m
    ep_abs_mean = float(np.mean(np.abs(ev_m)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    out["bias_pct"] = float(np.mean(r) - 1.0) * 100.0
    out["rel_rmse_pct"] = (
        float(rmse / ep_abs_mean * 100.0) if ep_abs_mean > 0 else float("nan")
    )
    out["p5"] = float(np.quantile(r, 0.05))
    out["p95"] = float(np.quantile(r, 0.95))
    out["within_1pct"] = float(np.mean(np.abs(r - 1.0) < 0.01))
    return out


# ── Trim-to-target sweep ────────────────────────────────────────────────────
#
# Motivation: a fixed top-1% CORE trim mis-grades real runs. One window-edge
# slot with impossible EP values can tank TAU/u* R² to ~0 at 0% trim, while L
# (Obukhov) blows up to ±1e6 in near-neutral/stable conditions and needs a
# larger trim than everything else. The sweep finds, per variable, the *minimum*
# trim percentile at which R² reaches a target — so a clean site reports 0% and
# a single bad edge slot is surfaced (and labelled an edge artifact) rather than
# silently failing the whole comparison.

# How many slots at each end of the sorted shared index count as "window edge".
_EDGE_WINDOW = 3

DEFAULT_TRIM_GRID = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0)


def _build_trim_grid(trim_grid: str | None, trim_step: float | None,
                     max_trim: float) -> list[float]:
    """Resolve the trim percentile grid from CLI inputs.

    Precedence: explicit ``--trim-grid`` (comma list) > ``--trim-step``
    (0, step, 2·step, … up to max_trim) > the built-in default. The grid is
    always sorted ascending, de-duplicated, clamped to [0, max_trim], and
    guaranteed to start at 0.0 (so a clean site can report 0% trim).
    """
    if trim_grid:
        vals = [float(x) for x in trim_grid.replace(";", ",").split(",")
                if x.strip() != ""]
    elif trim_step and trim_step > 0:
        vals = []
        p = 0.0
        while p <= max_trim + 1e-9:
            vals.append(round(p, 6))
            p += trim_step
    else:
        vals = list(DEFAULT_TRIM_GRID)
    vals = [v for v in vals if 0.0 <= v <= max_trim + 1e-9]
    vals.append(0.0)
    return sorted(set(round(v, 6) for v in vals))


def _rank_metric(ev: np.ndarray, cv: np.ndarray,
                 robust: np.ndarray | None) -> np.ndarray:
    """Per-slot ranking magnitude for the sweep.

    Default is ``|FluxIT − EP|``. When ``robust`` is supplied (the companion
    z/L residual for MO_LENGTH), it is used instead so that near-neutral
    huge-|L| slots — which carry a large absolute L residual but a tiny
    stability residual — don't dominate the ranking.
    """
    if robust is not None:
        return np.abs(robust)
    return np.abs(cv - ev)


# ── Agreement criterion: slope / R² / offset, plus a robust Theil–Sen slope ──
#
# The NSE "R²" we report hides systematic gain error: across clean sites
# H/LE/FC slopes cluster at 0.98–0.99 (FluxIT ~1–2% under EP) while NSE ≈ 0.999,
# and an OLS slope on un-filtered data is itself dragged toward ~0.98 by a few
# riming outliers. So the sweep reports, independently, the minimum trim each
# of three criteria needs — slope, R², offset (scale-relative intercept) — and
# a Theil–Sen robust slope/intercept as the outlier-immune headline number
# (no trimming). Where OLS@0% and Theil–Sen diverge, that gap *is* the outlier
# contamination.
DEFAULT_SLOPE_TOL = 0.01
DEFAULT_R2_TOL = 0.99
DEFAULT_OFFSET_REL = 0.01
# Tiny absolute floor on the offset band so a near-constant variable
# (rms(EP) ≈ 0) doesn't get a zero-width, impossible-to-satisfy band.
_OFFSET_FLOOR = 1e-9
# Relative std below which EP is treated as constant (regression undefined):
# e.g. the *_tlag_nominal rows are a single repeated value → var(EP) = 0.
_CONSTANT_STD_REL = 1e-9


def _is_constant(x: np.ndarray) -> bool:
    """True if ``x`` has effectively zero variance (regression undefined)."""
    if len(x) < 2:
        return True
    std = float(np.std(x))
    scale = float(np.mean(np.abs(x))) + 1.0
    return std <= _CONSTANT_STD_REL * scale


def _theil_sen(ev: np.ndarray, cv: np.ndarray) -> tuple[float, float]:
    """Theil–Sen robust slope + intercept of FluxIT = slope·EP + intercept.

    Median of pairwise slopes — outlier-immune, so it gives the true
    systematic gain/offset with no trimming. Returns (nan, nan) on
    degenerate input.
    """
    if len(ev) < 2 or _is_constant(ev):
        return float("nan"), float("nan")
    try:
        res = _spstats.theilslopes(cv, ev)
        return float(res[0]), float(res[1])
    except Exception:
        return float("nan"), float("nan")


def _offset_tol(rms_ep_kept: float, offset_rel: float) -> float:
    """Scale-relative offset tolerance ``offset_rel · RMS(EP_kept)`` with a
    small absolute floor. Units follow the variable (intercept is in EP units)."""
    return max(offset_rel * rms_ep_kept, _OFFSET_FLOOR)


def _sweep_variable(ev: np.ndarray, cv: np.ndarray, slots: np.ndarray, *,
                    grid: list[float], slope_tol: float, r2_tol: float,
                    offset_rel: float, edge_slots: set[str],
                    robust_resid: np.ndarray | None = None) -> dict:
    """Multi-criterion trim sweep for one flux variable.

    All criteria share one slot ranking (drop largest |FluxIT−EP| first). Over the
    trim grid, reports the minimum trim % to *independently* satisfy each of:

      * slope  — ``|slope − 1| ≤ slope_tol``
      * R²     — ``NSE >= r2_tol``. The criterion is the Nash-Sutcliffe
                 efficiency, kept as-is so historical trim selections and the
                 numbers in TEST_LOG.md remain reproducible.
      * offset — ``|intercept| ≤ offset_rel · RMS(EP_kept)`` (scale-relative)

    A criterion not met within the grid reports ``None`` (rendered ``NR``) —
    itself the finding: a genuine systematic, not outliers. Also computes a
    Theil–Sen robust slope/intercept (no trimming) as the headline number, and
    OLS slope/intercept/R² at ``best_trim`` (the max of the satisfied trims, or
    the largest grid trim if none are satisfied). Constant-EP variables are
    flagged and skipped (regression undefined).
    """
    n = len(ev)
    ts_slope, ts_icpt = _theil_sen(ev, cv)
    if _is_constant(ev):
        return {"n": n, "constant": True,
                "ts_slope": ts_slope, "ts_intercept": ts_icpt,
                "criterion": {"slope_tol": slope_tol, "r2_tol": r2_tol,
                              "offset_rel": offset_rel},
                "grid": [], "trim_slope": None, "trim_r2": None,
                "trim_offset": None, "best_trim": 0.0, "at_best": None,
                "dropped": [], "edge_note": None}

    order = np.argsort(-_rank_metric(ev, cv, robust_resid), kind="stable")
    grid_stats: list[dict] = []
    trim_slope: float | None = None
    trim_r2: float | None = None
    trim_offset: float | None = None
    for p in grid:
        n_drop = int(np.ceil(n * p / 100.0))
        n_drop = min(n_drop, max(n - 2, 0))  # keep ≥2 for a regression
        keep_idx = order[n_drop:]
        ek, ck = ev[keep_idx], cv[keep_idx]
        s = _flux_stats(ek, ck)
        rms_kept = float(np.sqrt(np.mean(ek ** 2))) if len(ek) else 0.0
        off_tol = _offset_tol(rms_kept, offset_rel)
        slope_ok = (s["slope"] is not None and np.isfinite(s["slope"])
                    and abs(s["slope"] - 1.0) <= slope_tol)
        # Deliberately NSE, not the OLS R2: this is the criterion the historical
        # trims and the numbers in TEST_LOG.md were selected with, and renaming
        # the field must not move the selection.
        r2_ok = (s["nse"] is not None and np.isfinite(s["nse"])
                 and s["nse"] >= r2_tol)
        off_ok = (s["intercept"] is not None and np.isfinite(s["intercept"])
                  and abs(s["intercept"]) <= off_tol)
        grid_stats.append({"p": p, "n_kept": int(len(keep_idx)),
                           "r2": s["r2"], "nse": s["nse"],
                           "slope": s["slope"],
                           "intercept": s["intercept"], "rmse": s["rmse"],
                           "off_tol": off_tol,
                           "slope_ok": slope_ok, "r2_ok": r2_ok,
                           "off_ok": off_ok})
        if trim_slope is None and slope_ok:
            trim_slope = p
        if trim_r2 is None and r2_ok:
            trim_r2 = p
        if trim_offset is None and off_ok:
            trim_offset = p

    reached = [t for t in (trim_slope, trim_r2, trim_offset) if t is not None]
    best_trim = max(reached) if reached else (grid[-1] if grid else 0.0)
    at_best = next((g for g in grid_stats if g["p"] == best_trim),
                   grid_stats[-1] if grid_stats else None)

    n_drop = int(np.ceil(n * best_trim / 100.0)) if best_trim else 0
    n_drop = min(n_drop, max(n - 2, 0))
    dropped_idx = order[:n_drop]
    dropped = [(str(slots[i]), float(ev[i]), float(cv[i]),
                float(cv[i] - ev[i])) for i in dropped_idx]
    dropped.sort(key=lambda t: abs(t[3]), reverse=True)

    edge_note = None
    if dropped:
        n_edge = sum(1 for slot, *_ in dropped if slot in edge_slots)
        if n_edge == len(dropped):
            edge_note = ("all dropped slots are at the window edge / "
                         "deployment start -- edge artifact, not regression")
        elif n_edge:
            edge_note = (f"{n_edge}/{len(dropped)} dropped slots at the "
                         f"window edge -- likely edge artifact")

    return {
        "n": n,
        "constant": False,
        "ts_slope": ts_slope,
        "ts_intercept": ts_icpt,
        "criterion": {"slope_tol": slope_tol, "r2_tol": r2_tol,
                      "offset_rel": offset_rel},
        "grid": grid_stats,
        "trim_slope": trim_slope,
        "trim_r2": trim_r2,
        "trim_offset": trim_offset,
        "best_trim": best_trim,
        "at_best": None if at_best is None else {
            "n_kept": at_best["n_kept"], "r2": at_best["r2"],
            "nse": at_best.get("nse", float("nan")),
            "slope": at_best["slope"], "intercept": at_best["intercept"],
            "rmse": at_best["rmse"]},
        "dropped": dropped,
        "edge_note": edge_note,
    }


def _stats_for_kind(kind: str, ev: np.ndarray, cv: np.ndarray) -> dict:
    """Dispatch the per-row stats computation by kind.

    "flux"  → linear regression on top of base stats.
    "ratio" → ratio-band metrics on r = FluxIT/EP.
    "count" → base stats only (R²/slope on integer counts is nonsense
              because EP and FluxIT diverge by design — see EP_DIFFERENCES.md §1).
    """
    if kind == "ratio":
        return _ratio_stats(ev, cv)
    if kind == "count":
        return _base_stats(ev, cv)
    return _flux_stats(ev, cv)


def _format_row(label: str, unit: str, s: dict) -> str:
    """Render a flux-kind row: 11 fixed-width columns."""
    return (f"  {label:<25s} {unit:<12s} "
            f"{s['n']:>4d} {s['ep_mean']:>12.4f} {s['fluxit_mean']:>12.4f} "
            f"{s['mean_diff']:>12.4f} {s['rmse']:>12.4f} {s['max_abs']:>12.4f} "
            f"{s['nse']:>8.5f} {s['r2']:>8.5f} "
            f"{s['slope']:>8.5f} {s['intercept']:>12.4f}")


def _format_ratio_row(label: str, unit: str, s: dict) -> str:
    """Render a ratio-kind row: base 6 columns + 5 ratio columns.

    within±1% is expressed as a percentage for symmetry with the others.
    """
    return (f"  {label:<25s} {unit:<8s} "
            f"{s['n']:>4d} {s['ep_mean']:>10.4f} {s['fluxit_mean']:>10.4f} "
            f"{s['mean_diff']:>10.4f} {s['rmse']:>10.4f} {s['max_abs']:>10.4f} "
            f"{s.get('bias_pct', float('nan')):>+8.3f} "
            f"{s.get('rel_rmse_pct', float('nan')):>9.3f} "
            f"{s.get('p5', float('nan')):>7.4f} "
            f"{s.get('p95', float('nan')):>7.4f} "
            f"{s.get('within_1pct', float('nan')) * 100.0:>8.1f}")


_SWEEP_HEADER = (f"  {'Variable':<25s} {'Unit':<8s} {'N':>5s} "
                 f"{'TS_slope':>9s} {'TS_icpt':>10s} "
                 f"{'t->slope':>9s} {'t->R2':>7s} {'t->offset':>9s} "
                 f"{'slope@b':>8s} {'icpt@b':>10s} {'R2@b':>9s}")


def _trim_txt(p: float | None) -> str:
    """Render a per-criterion trim-to-target: the % if met, else ``NR``."""
    return "NR" if p is None else f"{p:g}"


def _format_sweep_row(label: str, unit: str, sw: dict) -> str:
    """Render a sweep row: Theil–Sen headline slope/intercept, the three
    independent trim-to-target %s, and OLS slope/intercept/R² at best_trim."""
    if sw.get("constant"):
        return (f"  {label:<25s} {unit:<8s} {sw['n']:>5d} "
                f"{'n/a (constant)':>9s}")
    ts_s = sw["ts_slope"]
    ts_i = sw["ts_intercept"]
    at = sw["at_best"] or {}
    slope = at.get("slope", float("nan"))
    icpt = at.get("intercept", float("nan"))
    r2 = at.get("r2", float("nan"))

    def _f(x, w, p):
        x = float("nan") if x is None else x
        return f"{x:>{w}.{p}f}"

    return (f"  {label:<25s} {unit:<8s} {sw['n']:>5d} "
            f"{_f(ts_s, 9, 4)} {_f(ts_i, 10, 4)} "
            f"{_trim_txt(sw['trim_slope']):>9s} {_trim_txt(sw['trim_r2']):>7s} "
            f"{_trim_txt(sw['trim_offset']):>9s} "
            f"{_f(slope, 8, 4)} {_f(icpt, 10, 4)} {_f(r2, 9, 5)}")


def _format_count_row(label: str, unit: str, s: dict) -> str:
    """Render a count-kind row: base 6 columns + the divergent-by-design note."""
    return (f"  {label:<25s} {unit:<8s} "
            f"{s['n']:>4d} {s['ep_mean']:>10.2f} {s['fluxit_mean']:>10.2f} "
            f"{s['mean_diff']:>10.2f} {s['rmse']:>10.2f} {s['max_abs']:>10.2f}   "
            f"{_COUNT_NOTE}")


# Variable whose sweep gets the robust z/L ranking + companion surfacing.
_L_EP_COL = "MO_LENGTH"
_ZL_EP_COL, _ZL_FLUXIT_COL = "ZL", "ZL"


# ── Physical-plausibility pre-filter ────────────────────────────────────────
#
# Riming / sensor-fault slots in cold-snap blocks make EP emit impossible
# values (H up to ~1e7 W/m², u* > 10 m/s). Those slots aren't a FluxIT regression —
# they're an EP/sensor artifact — but they wreck the comparison. So before
# computing any metric we drop, *per variable*, the slots whose EP or FluxIT value
# falls outside a physical band. A slot bad for H stays usable for, e.g., CO2.
# Bounds are (low, high) on the value itself; keyed by EP column name.
DEFAULT_QUALITY_BOUNDS: dict[str, tuple[float, float]] = {
    "H":         (-2000.0, 2000.0),    # W/m2
    "LE":        (-2000.0, 2000.0),    # W/m2
    "FC":        (-100.0, 100.0),      # umol/m2/s
    "FH2O":      (-50.0, 50.0),        # mmol/m2/s
    "TAU":       (-10.0, 10.0),        # kg/m/s2
    "USTAR":     (0.0, 5.0),           # m/s
    "WS":        (0.0, 40.0),          # m/s
    "MO_LENGTH": (-1.0e5, 1.0e5),      # m
}
# Air-temperature columns (EP fluxnet, °C) used to surface the mean temperature
# on flagged slots — riming self-identifies via deep-cold means.
_TEMP_EP_COLS = ("TA_EP", "TA_1_1_1")


def parse_quality_bounds(spec: str | None,
                         base: dict[str, tuple[float, float]] | None = None
                         ) -> dict[str, tuple[float, float]]:
    """Parse a ``--quality-bounds`` override string onto the default bounds.

    Format: comma-separated ``NAME=lo:hi`` (e.g. ``H=-3000:3000,FC=-200:200``)
    or ``NAME=hi`` for a symmetric ``(-hi, hi)`` band. NAME is an EP column.
    """
    bounds = dict(base if base is not None else DEFAULT_QUALITY_BOUNDS)
    if not spec:
        return bounds
    for item in spec.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise SystemExit(f"--quality-bounds: expected NAME=lo:hi, got {item!r}")
        name, rng = item.split("=", 1)
        name, rng = name.strip(), rng.strip()
        if ":" in rng:
            lo_s, hi_s = rng.split(":", 1)
            bounds[name] = (float(lo_s), float(hi_s))
        else:
            hi = abs(float(rng))
            bounds[name] = (-hi, hi)
    return bounds


def collect_compare(ep: pd.DataFrame, fluxit: pd.DataFrame, *,
                    trim_pct: float = 1.0,
                    do_sweep: bool = True,
                    slope_tol: float = DEFAULT_SLOPE_TOL,
                    r2_tol: float = DEFAULT_R2_TOL,
                    offset_rel: float = DEFAULT_OFFSET_REL,
                    trim_grid: list[float] | None = None,
                    sweep_vars: list[str] | None = None,
                    robust_l: bool = False,
                    quality_filter: bool = True,
                    quality_bounds: dict[str, tuple[float, float]] | None = None
                    ) -> dict:
    """Compute the physical-plausibility pre-filter + data-quality block,
    FULL + CORE stats, outliers, and the multi-criterion trim sweep for every
    COLUMN_MAP entry.

    Returns a dict::

        {
            "n_shared": int, "n_ep": int, "n_fluxit": int, "trim_pct": float,
            "sweep":        {"enabled", "slope_tol", "r2_tol", "offset_rel", "grid"},
            "data_quality": {"enabled", "bounds", "temp_col", "per_var",
                             "n_union", "n_shared", "union_pct",
                             "union_mean_temp"},
            "rows": [
                {"ep_col", "fluxit_col", "label", "unit", "kind",
                 "full": {...}, "core": {...}, "sweep": {...},
                 "outliers": [(slot,ep,fluxit,diff), ...]}, ...
            ],
        }

    The text printer and the PDF renderer both consume this structure so
    they cannot drift apart.
    """
    grid = trim_grid if trim_grid is not None else list(DEFAULT_TRIM_GRID)
    bounds = (parse_quality_bounds(None) if quality_bounds is None
              else quality_bounds)
    shared = ep.index.intersection(fluxit.index)
    n_shared = int(len(shared))
    out = {
        "n_shared": n_shared,
        "n_ep":     int(len(ep)),
        "n_fluxit":     int(len(fluxit)),
        "trim_pct": trim_pct,
        "sweep":    {"enabled": bool(do_sweep), "slope_tol": slope_tol,
                     "r2_tol": r2_tol, "offset_rel": offset_rel, "grid": grid},
        "data_quality": {"enabled": bool(quality_filter), "bounds": bounds,
                         "temp_col": None, "per_var": [], "n_union": 0,
                         "n_shared": n_shared, "union_pct": 0.0,
                         "union_mean_temp": None},
        "rows":     [],
    }
    if shared.empty:
        return out
    ep = ep.loc[shared]
    fluxit = fluxit.loc[shared]

    # Air-temperature series (EP fluxnet, °C) for the data-quality diagnostic:
    # riming self-identifies via deep-cold means on the flagged slots.
    temp_col = next((t for t in _TEMP_EP_COLS if t in ep.columns), None)
    temp_series = (pd.to_numeric(ep[temp_col], errors="coerce")
                   if temp_col is not None else None)
    out["data_quality"]["temp_col"] = temp_col
    dq_per_var: list[dict] = []
    union_flagged: set = set()

    # Slots at either end of the chronologically-sorted shared index — used
    # to flag dropped-slot clusters as window-edge / deployment-start artifacts.
    sorted_slots = sorted(str(s) for s in shared)
    edge_slots = set(sorted_slots[:_EDGE_WINDOW] + sorted_slots[-_EDGE_WINDOW:])

    def _wants_sweep(ep_col: str, label: str) -> bool:
        if not do_sweep:
            return False
        if sweep_vars is None:
            return True
        wanted = {v.strip().lower() for v in sweep_vars}
        return ep_col.lower() in wanted or label.lower() in wanted

    for entry in COLUMN_MAP:
        ep_col, fluxit_col, label, unit, kind = _entry_fields(entry)
        row: dict = {"ep_col": ep_col, "fluxit_col": fluxit_col,
                     "label": label, "unit": unit, "kind": kind,
                     "full": None, "core": None, "sweep": None,
                     "outliers": []}
        if ep_col not in ep.columns or fluxit_col not in fluxit.columns:
            row["missing"] = True
            out["rows"].append(row)
            continue
        e = pd.to_numeric(ep[ep_col], errors="coerce")
        c = pd.to_numeric(fluxit[fluxit_col], errors="coerce")
        mask = e.notna() & c.notna()

        # ── Physical-plausibility pre-filter (per variable, before metrics) ──
        # Drop slots whose EP or FluxIT value falls outside the physical band, and
        # record what/why/how-many so riming sites self-flag. Never silent.
        var_bounds = bounds.get(ep_col) if quality_filter else None
        if var_bounds is not None:
            lo, hi = var_bounds
            oob = ((e < lo) | (e > hi) | (c < lo) | (c > hi)).fillna(False)
            flagged_idx = e.index[oob]
            n_flagged = int(len(flagged_idx))
            mask = mask & ~oob
            union_flagged.update(flagged_idx)
            mean_t = None
            if temp_series is not None and n_flagged:
                mt = temp_series.loc[flagged_idx].mean()
                mean_t = None if pd.isna(mt) else float(mt)
            dq_per_var.append({
                "ep_col": ep_col, "label": label, "unit": unit,
                "lo": lo, "hi": hi,
                "n_flagged": n_flagged,
                "pct": (100.0 * n_flagged / n_shared) if n_shared else 0.0,
                "mean_temp": mean_t})

        if mask.sum() == 0:
            out["rows"].append(row)
            continue
        ev, cv = e[mask].values, c[mask].values
        row["full"] = _stats_for_kind(kind, ev, cv)

        # CORE trimming and per-variable outlier lists apply only to
        # flux-kind rows. For ratio (SCF) and count rows the "top 1%
        # by |FluxIT-EP|" concept doesn't translate meaningfully.
        if kind != "flux":
            out["rows"].append(row)
            continue
        diff_abs = (c - e).abs()
        valid = mask & diff_abs.notna()
        if valid.sum() == 0:
            out["rows"].append(row)
            continue
        cutoff = np.quantile(diff_abs[valid].values, 1 - trim_pct / 100.0)
        keep = valid & (diff_abs <= cutoff)
        dropped = valid & (diff_abs > cutoff)
        row["core"] = _stats_for_kind(kind, e[keep].values, c[keep].values)
        if dropped.any():
            slots = e.index[dropped]
            outl = [(str(slot), float(e.loc[slot]), float(c.loc[slot]),
                     float(c.loc[slot] - e.loc[slot]))
                    for slot in slots]
            outl.sort(key=lambda t: abs(t[3]), reverse=True)
            row["outliers"] = outl

        # Multi-criterion trim sweep (flux rows only; additive to FULL/CORE).
        if _wants_sweep(ep_col, label) and valid.sum() >= 2:
            ev_s = e[valid].values
            cv_s = c[valid].values
            slot_s = np.asarray([str(s) for s in e.index[valid]])

            # Robust z/L ranking for the Obukhov-length row: rank by the
            # stability residual instead of |ΔL| so near-neutral huge-|L|
            # slots don't dominate. Falls back to |ΔL| if ZL is absent.
            robust_resid = None
            if robust_l and ep_col == _L_EP_COL \
                    and _ZL_EP_COL in ep.columns and _ZL_FLUXIT_COL in fluxit.columns:
                zl_e = pd.to_numeric(ep[_ZL_EP_COL], errors="coerce")
                zl_c = pd.to_numeric(fluxit[_ZL_FLUXIT_COL], errors="coerce")
                rr = (zl_c - zl_e).reindex(e.index[valid]).values
                if np.isfinite(rr).all():
                    robust_resid = rr

            sweep = _sweep_variable(
                ev_s, cv_s, slot_s, grid=grid, slope_tol=slope_tol,
                r2_tol=r2_tol, offset_rel=offset_rel,
                edge_slots=edge_slots, robust_resid=robust_resid)

            # Surface the well-behaved companion z/L in the L row so its
            # long tail doesn't read as a flat failure.
            if ep_col == _L_EP_COL \
                    and _ZL_EP_COL in ep.columns and _ZL_FLUXIT_COL in fluxit.columns:
                zl_e = pd.to_numeric(ep[_ZL_EP_COL], errors="coerce")
                zl_c = pd.to_numeric(fluxit[_ZL_FLUXIT_COL], errors="coerce")
                zm = zl_e.notna() & zl_c.notna()
                if zm.sum() >= 2:
                    sweep["companion"] = {
                        "label": "z/L", **_flux_stats(zl_e[zm].values,
                                                       zl_c[zm].values)}
            row["sweep"] = sweep
        out["rows"].append(row)

    # ── Finalise the data-quality block ─────────────────────────────────────
    out["data_quality"]["per_var"] = dq_per_var
    out["data_quality"]["n_union"] = len(union_flagged)
    out["data_quality"]["union_pct"] = (
        100.0 * len(union_flagged) / n_shared if n_shared else 0.0)
    if temp_series is not None and union_flagged:
        umt = temp_series.loc[list(union_flagged)].mean()
        out["data_quality"]["union_mean_temp"] = (
            None if pd.isna(umt) else float(umt))
    return out


def _fmt_temp(t: float | None) -> str:
    """Mean-temperature cell for the data-quality block (°C, ASCII degC)."""
    return "--" if t is None else f"{t:+.1f} degC"


def _render_data_quality(dq: dict) -> list[str]:
    """Render the physical-plausibility DATA QUALITY block.

    Always emitted — even with zero flagged — so dropped slots are never
    silent. Riming sites self-identify via the per-variable flagged % and the
    deep-cold mean temperature on the flagged slots.
    """
    lines: list[str] = []
    if not dq:
        return lines
    lines.append("")
    if not dq.get("enabled", True):
        lines.append("== DATA QUALITY (physical-plausibility pre-filter: "
                     "DISABLED via --no-quality-filter) ==")
        return lines
    lines.append("== DATA QUALITY (physical-plausibility pre-filter) ==")
    per_var = dq.get("per_var", [])
    if not per_var:
        lines.append("  (no bounded variables present)")
        return lines
    # Bounds summary line.
    bsumm = "; ".join(f"{r['label'].split()[0] if r['label'] else r['ep_col']}"
                      f" in [{r['lo']:g},{r['hi']:g}]" for r in per_var)
    lines.append(f"  bounds: {bsumm}")
    tcol = dq.get("temp_col")
    header = (f"  {'Variable':<25s} {'Unit':<10s} {'flagged':>8s} "
              f"{'%':>7s} {'meanT(flagged)':>16s}")
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for r in per_var:
        lines.append(f"  {r['label']:<25s} {r['unit']:<10s} "
                     f"{r['n_flagged']:>8d} {r['pct']:>6.1f}% "
                     f"{_fmt_temp(r['mean_temp']):>16s}")
    union_pct = dq.get("union_pct", 0.0)
    tcol_note = f"  [temp col: {tcol}]" if tcol else "  [no temp column]"
    lines.append("  " + "-" * (len(header) - 2))
    lines.append(
        f"  {'union (>=1 var)':<25s} {'':<10s} "
        f"{dq.get('n_union', 0):>8d} {union_pct:>6.1f}% "
        f"{_fmt_temp(dq.get('union_mean_temp')):>16s}{tcol_note}")
    return lines


def render_compare(report: dict, *, outlier_label_count: int = 5) -> list[str]:
    """Build the comparison report text as a list of lines.

    Returns the same content `print_compare` would emit to stdout, so the
    text report on disk and the live console output stay byte-identical.
    """
    lines: list[str] = []
    lines.append("")
    lines.append(f"  Overlapping slots: {report['n_shared']}")
    lines.append(f"  EP slots: {report['n_ep']},  FluxIT slots: {report['n_fluxit']}")
    lines.append("")

    if report["n_shared"] == 0:
        lines.append("No overlapping timestamps found!")
        return lines

    flux_rows = [r for r in report["rows"] if r.get("kind", "flux") == "flux"]
    ratio_rows = [r for r in report["rows"] if r.get("kind") == "ratio"]
    count_rows = [r for r in report["rows"] if r.get("kind") == "count"]

    lines.extend(_render_data_quality(report.get("data_quality", {})))

    flux_header = (f"  {'Variable':<25s} {'Unit':<12s} "
                   f"{'N':>4s} {'EP mean':>12s} {'FluxIT mean':>12s} "
                   f"{'MeanDiff':>12s} {'RMSE':>12s} {'MaxAbsDiff':>12s} "
                   f"{'NSE':>8s} {'R2':>8s} {'Slope':>8s} {'Intercept':>12s}")

    lines.append("== FULL (all slots) ==")
    lines.append(flux_header)
    lines.append("  " + "-" * (len(flux_header) - 2))
    for r in flux_rows:
        if r.get("missing"):
            lines.append(f"  {r['label']:<25s} {'MISSING':>12s}")
            continue
        if r["full"] is None:
            lines.append(f"  {r['label']:<25s} {r['unit']:<12s} {'no data':>4s}")
            continue
        lines.append(_format_row(r["label"], r["unit"], r["full"]))

    lines.append("")
    lines.append(f"== CORE (top {report['trim_pct']:.1f}% by |FluxIT-EP| trimmed) ==")
    lines.append(flux_header)
    lines.append("  " + "-" * (len(flux_header) - 2))
    for r in flux_rows:
        if r.get("missing") or r["core"] is None:
            continue
        lines.append(_format_row(r["label"], r["unit"], r["core"]))

    # Multi-criterion trim sweep — Theil–Sen headline slope/intercept plus the
    # minimum trim each criterion (slope / R² / offset) independently needs.
    sweep_meta = report.get("sweep", {})
    sweep_rows = [r for r in flux_rows if r.get("sweep") is not None]
    if sweep_meta.get("enabled") and sweep_rows:
        slope_tol = sweep_meta.get("slope_tol", DEFAULT_SLOPE_TOL)
        r2_tol = sweep_meta.get("r2_tol", DEFAULT_R2_TOL)
        offset_rel = sweep_meta.get("offset_rel", DEFAULT_OFFSET_REL)
        grid = sweep_meta.get("grid", [])
        grid_txt = ", ".join(f"{g:g}" for g in grid)
        lines.append("")
        lines.append(
            f"== SWEEP (Theil-Sen slope/icpt; min trim per criterion: "
            f"|slope-1|<={slope_tol:g}, R2>={r2_tol:g}, "
            f"|icpt|<={offset_rel:g}*RMS(EP); grid [{grid_txt}]) ==")
        lines.append(_SWEEP_HEADER)
        lines.append("  " + "-" * (len(_SWEEP_HEADER) - 2))
        for r in sweep_rows:
            lines.append(_format_sweep_row(r["label"], r["unit"], r["sweep"]))
        lines.append("  (t->X = min trim % to meet criterion X; NR = not "
                     "reached within max trim -> a real systematic, not outliers)")

        # Per-variable dropped slots at best_trim + edge-cluster note + the
        # well-behaved companion z/L for the L row.
        detail = []
        for r in sweep_rows:
            sw = r["sweep"]
            if sw.get("constant"):
                continue
            has_detail = (sw["dropped"] or "companion" in sw or sw["edge_note"]
                          or sw["trim_slope"] is None or sw["trim_r2"] is None
                          or sw["trim_offset"] is None)
            if not has_detail:
                continue
            detail.append(f"  {r['label']}:")
            nr = [name for name, p in (("slope", sw["trim_slope"]),
                                       ("R2", sw["trim_r2"]),
                                       ("offset", sw["trim_offset"]))
                  if p is None]
            if nr:
                detail.append(
                    f"    NR for {', '.join(nr)} within max trim -- "
                    f"genuine systematic (Theil-Sen slope={sw['ts_slope']:.4f})")
            if "companion" in sw:
                comp = sw["companion"]
                detail.append(
                    f"    companion {comp['label']}: full R2={comp['r2']:.5f} "
                    f"slope={comp['slope']:.4f} (well-behaved)")
            for slot, ev_val, fluxit_val, d in sw["dropped"][:outlier_label_count]:
                detail.append(
                    f"    drop slot {slot}  EP={ev_val:>11.4f}  "
                    f"FluxIT={fluxit_val:>11.4f}  diff={d:+.4f}")
            if len(sw["dropped"]) > outlier_label_count:
                detail.append(
                    f"    ... +{len(sw['dropped']) - outlier_label_count} more")
            if sw["edge_note"]:
                detail.append(f"    NOTE: {sw['edge_note']}")
        if detail:
            lines.append("")
            lines.append("  -- sweep detail (dropped slots at chosen trim) --")
            lines.extend(detail)

    # Spectral correction factors — ratio kind. R² collapses on these,
    # so report multiplicative agreement on r = FluxIT/EP instead.
    if ratio_rows:
        ratio_header = (f"  {'Variable':<25s} {'Unit':<8s} "
                        f"{'N':>4s} {'EP mean':>10s} {'FluxIT mean':>10s} "
                        f"{'MeanDiff':>10s} {'RMSE':>10s} {'MaxAbsDiff':>10s} "
                        f"{'bias%':>8s} {'relRMSE%':>9s} "
                        f"{'P5':>7s} {'P95':>7s} {'within1%':>8s}")
        lines.append("")
        lines.append("== SPECTRAL CORRECTION FACTORS (ratio metrics on r = FluxIT/EP) ==")
        lines.append(ratio_header)
        lines.append("  " + "-" * (len(ratio_header) - 2))
        for r in ratio_rows:
            if r.get("missing"):
                lines.append(f"  {r['label']:<25s} {'MISSING':>12s}")
                continue
            if r["full"] is None:
                lines.append(f"  {r['label']:<25s} {r['unit']:<8s} {'no data':>4s}")
                continue
            lines.append(_format_ratio_row(r["label"], r["unit"], r["full"]))

    # Count diagnostics — diverge by design (EP interpolates inline, FluxIT
    # NaNs). Show base stats but skip R²/slope and the CORE/outlier flow.
    if count_rows:
        count_header = (f"  {'Variable':<25s} {'Unit':<8s} "
                        f"{'N':>4s} {'EP mean':>10s} {'FluxIT mean':>10s} "
                        f"{'MeanDiff':>10s} {'RMSE':>10s} {'MaxAbsDiff':>10s}   "
                        f"Note")
        lines.append("")
        lines.append("== COUNT DIAGNOSTICS (R²/slope not meaningful) ==")
        lines.append(count_header)
        lines.append("  " + "-" * (len(count_header) - 2))
        for r in count_rows:
            if r.get("missing"):
                lines.append(f"  {r['label']:<25s} {'MISSING':>12s}")
                continue
            if r["full"] is None:
                lines.append(f"  {r['label']:<25s} {r['unit']:<8s} {'no data':>4s}")
                continue
            lines.append(_format_count_row(r["label"], r["unit"], r["full"]))

    rows_with_outliers = [r for r in report["rows"] if r["outliers"]]
    if rows_with_outliers:
        lines.append("")
        lines.append(
            f"== OUTLIERS dropped from CORE (top {report['trim_pct']:.1f}% by |FluxIT-EP|) =="
        )
        for r in rows_with_outliers:
            shown = r["outliers"][:outlier_label_count]
            lines.append(f"  {r['label']}:")
            for slot, ep_val, fluxit_val, d in shown:
                lines.append(
                    f"    slot {slot}  EP={ep_val:>10.4f}  "
                    f"FluxIT={fluxit_val:>10.4f}  diff={d:+.4f}"
                )
            if len(r["outliers"]) > outlier_label_count:
                lines.append(f"    ... +{len(r['outliers']) - outlier_label_count} more")
    return lines


def print_compare(report: dict, *, outlier_label_count: int = 5) -> None:
    """Render the structured compare report to stdout."""
    for line in render_compare(report, outlier_label_count=outlier_label_count):
        print(line)


# Plot variable order — focused on the science-relevant columns. SCF / NREX
# / TLAG / spike-count entries from COLUMN_MAP are excluded from the PDF
# scatter pages because they are step diagnostics, not flux quantities.
_PDF_PLOT_LABELS = (
    "H  (sensible heat)", "LE (latent heat)",
    "FC (CO2 flux)", "FH2O",
    "TAU (momentum)", "u*",
    "L (Obukhov)", "z/L (stability)",
    "wind speed", "wind direction",
    "rotation yaw", "rotation pitch",
    "T sonic", "T air",
    "rel. humidity", "CO2 (dry)",
    "H2O (dry)", "pressure",
)


def write_pdf_report(report: dict,
                     ep: pd.DataFrame, fluxit: pd.DataFrame,
                     out_path: Path,
                     *,
                     ep_file: str = "",
                     fluxit_file: str = "",
                     test_folder_name: str = "") -> None:
    """Write a multi-page PDF mirroring the text output plus per-variable
    scatter plots (FluxIT vs EP, 1:1 reference, regression on CORE, outliers
    highlighted)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    shared = ep.index.intersection(fluxit.index)
    ep = ep.loc[shared]
    fluxit = fluxit.loc[shared]

    with PdfPages(out_path) as pdf:
        # ── Page 1: header + tables (text rendered onto a figure) ────────
        fig = plt.figure(figsize=(11.0, 8.5))
        fig.subplots_adjust(left=0.04, right=0.99, top=0.97, bottom=0.04)
        ax = fig.add_axes((0, 0, 1, 1))
        ax.axis("off")
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        lines = [
            f"E2E comparison: EddyPro vs FluxIT",
            f"  Test folder: {test_folder_name or '(unspecified)'}",
            f"  EP file: {ep_file}",
            f"  FluxIT file: {fluxit_file}",
            f"  Generated: {ts}",
            f"  Slots: shared {report['n_shared']} (EP {report['n_ep']}, FluxIT {report['n_fluxit']})",
            f"  Trim: top {report['trim_pct']:.1f}% by |FluxIT-EP| (CORE)",
            "",
            "Fluxes / scalars",
            "{:<22s} {:>4s} {:>10s} {:>10s} {:>10s} {:>10s}  {:>4s} {:>10s} {:>10s} {:>10s} {:>10s}  {:>4s}".format(
                "Variable", "N",
                "EPmean", "CPmean", "RMSE", "MaxAbsD", "",
                "R²(F)", "slp(F)", "R²(C)", "slp(C)", "Out"),
        ]
        for r in report["rows"]:
            if r.get("kind", "flux") != "flux":
                continue
            if r.get("missing") or r["full"] is None:
                continue
            f = r["full"]; c = r["core"]
            lines.append(
                "{:<22s} {:>4d} {:>10.3f} {:>10.3f} {:>10.4f} {:>10.4f}  {:>4s} "
                "{:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f}  {:>4d}".format(
                    r["label"][:22], f["n"],
                    f["ep_mean"], f["fluxit_mean"], f["rmse"], f["max_abs"], "",
                    f["r2"], f["slope"],
                    (c["r2"] if c else float("nan")),
                    (c["slope"] if c else float("nan")),
                    len(r["outliers"])))

        # Data-quality summary (one line per bounded variable + union).
        dq = report.get("data_quality", {})
        if dq.get("enabled") and dq.get("per_var"):
            lines.append("")
            lines.append("Data quality (physical-plausibility pre-filter)")
            lines.append("{:<22s} {:>8s} {:>7s} {:>14s}".format(
                "Variable", "flagged", "%", "meanT(flagged)"))
            for r in dq["per_var"]:
                lines.append("{:<22s} {:>8d} {:>6.1f}% {:>14s}".format(
                    r["label"][:22], r["n_flagged"], r["pct"],
                    _fmt_temp(r["mean_temp"])))
            lines.append("{:<22s} {:>8d} {:>6.1f}% {:>14s}  [{}]".format(
                "union (>=1 var)", dq.get("n_union", 0), dq.get("union_pct", 0.0),
                _fmt_temp(dq.get("union_mean_temp")),
                dq.get("temp_col") or "no temp col"))

        sweep_meta = report.get("sweep", {})
        sweep_rows = [r for r in report["rows"]
                      if r.get("kind", "flux") == "flux"
                      and r.get("sweep") is not None]
        if sweep_meta.get("enabled") and sweep_rows:
            slope_tol = sweep_meta.get("slope_tol", DEFAULT_SLOPE_TOL)
            r2_tol = sweep_meta.get("r2_tol", DEFAULT_R2_TOL)
            offset_rel = sweep_meta.get("offset_rel", DEFAULT_OFFSET_REL)
            lines.append("")
            lines.append(
                f"Sweep — Theil–Sen slope/icpt + min trim per criterion "
                f"(|slope−1|≤{slope_tol:g}, R²≥{r2_tol:g}, "
                f"|icpt|≤{offset_rel:g}·RMS(EP); NR = not reached)")
            lines.append(
                "{:<20s} {:>8s} {:>9s} {:>8s} {:>6s} {:>8s} {:>8s} {:>9s} {:>8s}".format(
                    "Variable", "TS_slope", "TS_icpt", "t→slope", "t→R²",
                    "t→offset", "slope@b", "icpt@b", "R²@b"))
            for r in sweep_rows:
                sw = r["sweep"]
                if sw.get("constant"):
                    lines.append("{:<20s} {:>8s}".format(
                        r["label"][:20], "n/a (constant)"))
                    continue
                at = sw["at_best"] or {}
                lines.append(
                    "{:<20s} {:>8.4f} {:>9.4f} {:>8s} {:>6s} {:>8s} "
                    "{:>8.4f} {:>8.4f} {:>9.5f}".format(
                        r["label"][:20], sw["ts_slope"], sw["ts_intercept"],
                        _trim_txt(sw["trim_slope"]), _trim_txt(sw["trim_r2"]),
                        _trim_txt(sw["trim_offset"]),
                        at.get("slope", float("nan")),
                        at.get("intercept", float("nan")),
                        at.get("r2", float("nan"))))

        ratio_rows = [r for r in report["rows"] if r.get("kind") == "ratio"]
        if ratio_rows:
            lines.append("")
            lines.append("Spectral correction factors (ratio metrics on r = FluxIT/EP)")
            lines.append(
                "{:<22s} {:>4s} {:>10s} {:>10s} {:>10s}  {:>8s} {:>9s} {:>7s} {:>7s} {:>8s}".format(
                    "Variable", "N", "EPmean", "CPmean", "RMSE",
                    "bias%", "relRMSE%", "P5", "P95", "within1%"))
            for r in ratio_rows:
                if r.get("missing") or r["full"] is None:
                    continue
                f = r["full"]
                lines.append(
                    "{:<22s} {:>4d} {:>10.4f} {:>10.4f} {:>10.4f}  "
                    "{:>+8.3f} {:>9.3f} {:>7.4f} {:>7.4f} {:>8.1f}".format(
                        r["label"][:22], f["n"],
                        f["ep_mean"], f["fluxit_mean"], f["rmse"],
                        f.get("bias_pct", float("nan")),
                        f.get("rel_rmse_pct", float("nan")),
                        f.get("p5", float("nan")),
                        f.get("p95", float("nan")),
                        f.get("within_1pct", float("nan")) * 100.0))

        count_rows = [r for r in report["rows"] if r.get("kind") == "count"]
        if count_rows:
            lines.append("")
            lines.append("Count diagnostics (R²/slope not meaningful — see EP_DIFFERENCES.md §1)")
            lines.append(
                "{:<22s} {:>4s} {:>10s} {:>10s} {:>10s} {:>10s}".format(
                    "Variable", "N", "EPmean", "CPmean", "MeanDiff", "RMSE"))
            for r in count_rows:
                if r.get("missing") or r["full"] is None:
                    continue
                f = r["full"]
                lines.append(
                    "{:<22s} {:>4d} {:>10.2f} {:>10.2f} {:>10.2f} {:>10.2f}".format(
                        r["label"][:22], f["n"],
                        f["ep_mean"], f["fluxit_mean"],
                        f["mean_diff"], f["rmse"]))
        ax.text(0.0, 1.0, "\n".join(lines),
                family="monospace", fontsize=7,
                verticalalignment="top", horizontalalignment="left")
        pdf.savefig(fig)
        plt.close(fig)

        # ── Outlier list page ────────────────────────────────────────────
        outlier_rows = [r for r in report["rows"] if r["outliers"]]
        if outlier_rows:
            fig = plt.figure(figsize=(11.0, 8.5))
            fig.subplots_adjust(left=0.04, right=0.99, top=0.97, bottom=0.04)
            ax = fig.add_axes((0, 0, 1, 1))
            ax.axis("off")
            lines = [f"OUTLIERS dropped from CORE (top {report['trim_pct']:.1f}% by |FluxIT-EP|)", ""]
            for r in outlier_rows:
                lines.append(f"{r['label']}  ({r['unit']})")
                for slot, ev, cv, d in r["outliers"][:10]:
                    lines.append(f"    {slot}  EP={ev:>11.4f}  FluxIT={cv:>11.4f}  diff={d:+.4f}")
                extra = len(r["outliers"]) - 10
                if extra > 0:
                    lines.append(f"    ... +{extra} more")
                lines.append("")
            ax.text(0.0, 1.0, "\n".join(lines),
                    family="monospace", fontsize=7,
                    verticalalignment="top", horizontalalignment="left")
            pdf.savefig(fig)
            plt.close(fig)

        # ── Scatter pages: 4 plots per page in a 2x2 grid ────────────────
        # Only flux-kind rows get scatter plots; SCF (ratio) and count
        # rows aren't regression-friendly. The label allowlist is
        # already curated, but the kind check is the load-bearing one.
        rows_to_plot = [r for r in report["rows"]
                        if r.get("kind", "flux") == "flux"
                        and r["label"] in _PDF_PLOT_LABELS and r["full"] is not None
                        and r["ep_col"] in ep.columns and r["fluxit_col"] in fluxit.columns]
        for page_start in range(0, len(rows_to_plot), 4):
            chunk = rows_to_plot[page_start: page_start + 4]
            fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.5))
            axes = axes.flatten()
            for i in range(4):
                ax = axes[i]
                if i >= len(chunk):
                    ax.axis("off")
                    continue
                r = chunk[i]
                e = pd.to_numeric(ep[r["ep_col"]], errors="coerce")
                c = pd.to_numeric(fluxit[r["fluxit_col"]], errors="coerce")
                m = e.notna() & c.notna()
                ev = e[m].values; cv = c[m].values
                # Identify outlier slot indices for highlighting.
                outlier_slots = {t[0] for t in r["outliers"]}
                idx_str = e.index[m].astype(str)
                is_out = np.array([s in outlier_slots for s in idx_str])
                ax.scatter(ev[~is_out], cv[~is_out], s=8, alpha=0.55, color="#1f77b4",
                           edgecolors="none", label="core")
                if is_out.any():
                    ax.scatter(ev[is_out], cv[is_out], s=22, color="#d62728",
                               edgecolors="black", linewidths=0.4,
                               label=f"outlier ({is_out.sum()})")
                lo = float(min(np.nanmin(ev), np.nanmin(cv)))
                hi = float(max(np.nanmax(ev), np.nanmax(cv)))
                pad = 0.02 * max(abs(hi), abs(lo), 1.0)
                ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad],
                        color="black", linewidth=0.8, linestyle="--",
                        label="1:1")
                # Regression line from CORE fit (if available).
                if r["core"] is not None and np.isfinite(r["core"]["slope"]):
                    s, b = r["core"]["slope"], r["core"]["intercept"]
                    xs = np.array([lo - pad, hi + pad])
                    ax.plot(xs, s * xs + b, color="#2ca02c", linewidth=1.0,
                            label="CORE fit")
                f = r["full"]; cstats = r["core"]
                stats_txt = (
                    f"FULL  R²={f['r2']:.5f}  slope={f['slope']:.4f}\n"
                    f"CORE  R²={cstats['r2']:.5f}  slope={cstats['slope']:.4f}\n"
                    f"RMSE={f['rmse']:.4g}  MaxAbs={f['max_abs']:.4g}  N={f['n']}"
                ) if cstats is not None else (
                    f"FULL  R²={f['r2']:.5f}  slope={f['slope']:.4f}\n"
                    f"RMSE={f['rmse']:.4g}  N={f['n']}"
                )
                ax.text(0.04, 0.96, stats_txt, transform=ax.transAxes,
                        family="monospace", fontsize=6.5,
                        verticalalignment="top",
                        bbox=dict(boxstyle="round,pad=0.25",
                                  facecolor="white", alpha=0.85,
                                  edgecolor="#cccccc"))
                ax.set_title(f"{r['label']}  [{r['unit']}]", fontsize=9)
                ax.set_xlabel("EP", fontsize=8)
                ax.set_ylabel("FluxIT", fontsize=8)
                ax.tick_params(labelsize=7)
                ax.legend(loc="lower right", fontsize=6, frameon=False)
                ax.grid(True, alpha=0.25)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def render_timelag_fallback(ep: pd.DataFrame, fluxit: pd.DataFrame) -> list[str]:
    """Per-gas timelag fallback consistency table as a list of lines.

    EP has no explicit fallback flag, so we infer fallback from
    ACTUAL ≠ USED (within 1 ms) and compare against FluxIT's explicit
    TLAG_DEF == 1.
    """
    lines = [
        "",
        "  Timelag fallback consistency (EP inferred vs FluxIT explicit)",
        f"  {'Gas':<6s} {'EP fallback':>12s} {'FluxIT fallback':>12s} "
        f"{'agree':>8s} {'disagree':>10s}",
    ]
    for gas in ("CO2", "H2O"):
        # The FluxIT column set is dynamic: a run without time-lag
        # compensation writes no TLAG_* columns at all (the schema follows
        # the steps switched on), and DataFrame.get() then hands back None,
        # which pd.to_numeric turns into a scalar NaN rather than a Series.
        needed = ((ep, f"{gas}_TLAG_ACTUAL"), (ep, f"{gas}_TLAG_USED"),
                  (fluxit, f"{gas}_TLAG_DEF"))
        if any(col not in df.columns for df, col in needed):
            lines.append(f"  {gas:<6s} (columns missing)")
            continue
        ep_a = pd.to_numeric(ep[f"{gas}_TLAG_ACTUAL"], errors="coerce")
        ep_u = pd.to_numeric(ep[f"{gas}_TLAG_USED"], errors="coerce")
        fluxit_d = pd.to_numeric(fluxit[f"{gas}_TLAG_DEF"], errors="coerce")
        ep_fb = (ep_a - ep_u).abs() > 1e-3   # ≠ within 1 ms
        fluxit_fb = fluxit_d == 1
        mask = ep_fb.notna() & fluxit_fb.notna()
        ep_fb, fluxit_fb = ep_fb[mask], fluxit_fb[mask]
        agree = int((ep_fb == fluxit_fb).sum())
        disagree = int((ep_fb != fluxit_fb).sum())
        lines.append(
            f"  {gas:<6s} {int(ep_fb.sum()):>12d} {int(fluxit_fb.sum()):>12d} "
            f"{agree:>8d} {disagree:>10d}"
        )
    return lines


def compare_timelag_fallback(ep: pd.DataFrame, fluxit: pd.DataFrame) -> None:
    """Print the timelag fallback consistency table to stdout."""
    for line in render_timelag_fallback(ep, fluxit):
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare EP vs FluxIT e2e outputs")
    parser.add_argument("test_folder", type=Path, help="Path to e2e test directory")
    parser.add_argument("--trim", type=float, default=1.0,
                        help="Trim top N%% by |FluxIT-EP| from the CORE regression "
                             "(default 1.0). The trimmed slots are listed in "
                             "the OUTLIERS report below the table.")
    parser.add_argument("--outlier-rows", type=int, default=5,
                        help="Max number of outlier rows shown per variable "
                             "(default 5). Use 0 to suppress the list.")
    # ── Physical-plausibility pre-filter ─────────────────────────────────
    parser.add_argument("--no-quality-filter", dest="quality_filter",
                        action="store_false", default=True,
                        help="Disable the physical-plausibility pre-filter "
                             "(default: on). When on, slots whose EP or FluxIT value "
                             "is outside the per-variable physical band are "
                             "dropped (per variable) and reported in the DATA "
                             "QUALITY block.")
    parser.add_argument("--quality-bounds", type=str, default=None,
                        help="Override plausibility bounds, comma-separated "
                             "NAME=lo:hi (or NAME=hi for a symmetric +/-hi "
                             "band), e.g. 'H=-3000:3000,FC=-200:200'. NAME is "
                             "an EP column.")
    # ── Multi-criterion trim sweep (additive to FULL/CORE) ───────────────
    sweep_grp = parser.add_mutually_exclusive_group()
    sweep_grp.add_argument("--sweep", dest="sweep", action="store_true",
                           default=True,
                           help="Enable the trim sweep (default on).")
    sweep_grp.add_argument("--no-sweep", dest="sweep", action="store_false",
                           help="Disable the trim sweep.")
    parser.add_argument("--slope-tol", type=float, default=DEFAULT_SLOPE_TOL,
                        help="Slope band: min trim where |slope-1| <= tol "
                             f"(default {DEFAULT_SLOPE_TOL}).")
    parser.add_argument("--r2-tol", type=float, default=DEFAULT_R2_TOL,
                        help=f"R² band: min trim where R² >= tol (default "
                             f"{DEFAULT_R2_TOL}).")
    parser.add_argument("--offset-rel", type=float, default=DEFAULT_OFFSET_REL,
                        help="Offset band: min trim where |intercept| <= "
                             "offset_rel * RMS(EP_kept) (scale-relative; "
                             f"default {DEFAULT_OFFSET_REL}).")
    parser.add_argument("--max-trim", type=float, default=10.0,
                        help="Maximum trim percentile considered by the sweep "
                             "(default 10).")
    parser.add_argument("--trim-grid", type=str, default=None,
                        help="Comma-separated trim percentiles, e.g. "
                             "'0,0.5,1,2,3,5,7,10'. Overrides --trim-step. "
                             "Clamped to [0, --max-trim]; 0 is always included.")
    parser.add_argument("--trim-step", type=float, default=None,
                        help="Build the trim grid as 0, step, 2·step, … up to "
                             "--max-trim. Ignored if --trim-grid is given.")
    parser.add_argument("--sweep-vars", type=str, default=None,
                        help="Comma-separated EP column names or labels to "
                             "restrict the sweep to (default: all flux vars).")
    parser.add_argument("--robust-l-ranking", action="store_true",
                        help="Rank the MO_LENGTH sweep by the z/L residual "
                             "instead of |FluxIT-EP| of L, so near-neutral "
                             "huge-|L| slots don't dominate.")
    parser.add_argument("--pdf-out", type=Path, default=None,
                        help="Write a PDF report to this path. "
                             "Default: <repo>/tests/e2e/configs/<test_folder_name>/"
                             "comparison_report.pdf — versioned alongside the "
                             "config snapshots, regardless of where the test "
                             "data physically lives on disk. If the test folder "
                             "is already inside tests/e2e/configs/, the PDF "
                             "lands there directly.")
    parser.add_argument("--no-pdf", action="store_true",
                        help="Skip PDF generation.")
    parser.add_argument("--report-out", type=Path, default=None,
                        help="Write the plain-text comparison report to this "
                             "path. Default: <test_folder>/comparison_report.txt "
                             "— next to ep_bundle/fluxit_bundle/out_* in the "
                             "run-root data folder (NOT the tests/e2e/configs/ "
                             "snapshot dir where the PDF defaults). The file "
                             "content is byte-identical to what is printed to "
                             "stdout.")
    parser.add_argument("--no-report", action="store_true",
                        help="Skip writing the text report file (stdout still "
                             "gets the same content).")
    args = parser.parse_args()

    folder = args.test_folder.resolve()
    if not folder.is_dir():
        raise SystemExit(f"Not a directory: {folder}")

    print("Loading outputs...")
    ep_path = sorted(folder.glob("out_eddypro/*fluxnet*.csv"))[-1] \
        if list(folder.glob("out_eddypro/*fluxnet*.csv")) else None
    fluxit_path = sorted(folder.glob("out_fluxit/*output*.csv"))[-1] \
        if list(folder.glob("out_fluxit/*output*.csv")) else None
    ep = load_ep_fluxnet(folder)
    fluxit = load_fluxit(folder)

    grid = _build_trim_grid(args.trim_grid, args.trim_step, args.max_trim)
    sweep_vars = ([v.strip() for v in args.sweep_vars.split(",") if v.strip()]
                  if args.sweep_vars else None)
    bounds = parse_quality_bounds(args.quality_bounds)

    report = collect_compare(
        ep, fluxit, trim_pct=args.trim,
        do_sweep=args.sweep, slope_tol=args.slope_tol,
        r2_tol=args.r2_tol, offset_rel=args.offset_rel,
        trim_grid=grid, sweep_vars=sweep_vars,
        robust_l=args.robust_l_ranking,
        quality_filter=args.quality_filter, quality_bounds=bounds)

    # Build report + timelag-fallback text once so stdout and the file
    # are byte-identical.
    shared = ep.index.intersection(fluxit.index)
    body_lines = render_compare(report, outlier_label_count=args.outlier_rows)
    body_lines.extend(render_timelag_fallback(ep.loc[shared], fluxit.loc[shared]))
    body_lines.append("")
    body_text = "\n".join(body_lines)
    print(body_text)

    if not args.no_report:
        report_out = args.report_out or (folder / "comparison_report.txt")
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(body_text + "\n", encoding="utf-8")
        print(f"Text report: {report_out}")

    if not args.no_pdf:
        pdf_out = args.pdf_out or _default_pdf_path(folder)
        try:
            write_pdf_report(
                report, ep, fluxit, pdf_out,
                ep_file=(ep_path.name if ep_path else ""),
                fluxit_file=(fluxit_path.name if fluxit_path else ""),
                test_folder_name=folder.name,
            )
            print(f"PDF report: {pdf_out}")
        except Exception as e:
            print(f"PDF generation failed: {e}")


def _default_pdf_path(test_folder: Path) -> Path:
    """Resolve the default PDF location.

    PDFs are versioned alongside the config snapshots in
    ``<repo>/tests/e2e/configs/<test_name>/`` — the test data folder
    where runs actually happen is developer-local and not checked in.

    If ``test_folder`` is already inside ``tests/e2e/configs/`` (i.e.,
    the test was run from a checked-in config snapshot), the PDF lands
    there directly. Otherwise the script creates
    ``tests/e2e/configs/<test_folder.name>/`` and writes there.
    """
    test_folder = test_folder.resolve()
    # This script lives at <repo>/tests/e2e/e2e_compare.py.
    repo_configs = (Path(__file__).resolve().parent / "configs").resolve()
    try:
        test_folder.relative_to(repo_configs)
        target_dir = test_folder
    except ValueError:
        target_dir = repo_configs / test_folder.name
        target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / "comparison_report.pdf"


if __name__ == "__main__":
    main()
