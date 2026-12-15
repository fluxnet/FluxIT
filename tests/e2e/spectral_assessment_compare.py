"""Compare EddyPro vs FluxIT spectral assessment outputs for an e2e test.

For a given test folder this script reads:
  EP : out_eddypro/eddypro_spectral_analysis/
         *_passive_gases_ensemble_spectra_*.csv  (CO2 ensemble)
         *_h2o_ensemble_spectra_*.csv             (H2O ensemble per RH bin)
         *_spectral_assessment_*.txt              (fc/Fn per class, fc(RH) coeffs,
                                                    Ibrom CF model)
  FluxIT : <site>.fluxit/ec/assessment/<seconds>/<name>/  (the station's, DESIGN.md D23)
         spectral_assessment.json                  (tf_params, h2o_fc_model,
                                                    ibrom_stable/unstable, config)
         ensemble_spectra.parquet                  (per-class ensembles used by
                                                    the IIR fits — required to
                                                    reproduce the in_situ plot)

It writes everything to ``<test_folder>/out_compare/spectral_assessment/``:
  REPORT.pdf           — multi-page bundle: rendered numerical tables +
                          all comparison plots (the canonical artifact)
  REPORT.txt           — same content as REPORT.pdf, plain text
  tf_params.csv        — machine-readable per-(gas, class) table
  co2_assessment.png   — 3-panel CO2 (spectra | ratio + fits | fitted IIR TFs)
  h2o_assessment.png   — N×3 grid, one row per RH class
  fc_vs_rh.png         — H2O fc(RH) parametric models (EP exp, FluxIT quadratic-in-log)
                          overlaid with the per-class fitted points

EP fc(RH) model (from EP's ``fit_rh_to_cutoff.f90``):
    fc(RH%) = exp(e1 · (RH/100)² + e2 · (RH/100) + e3)
FluxIT fc(RH) model (from ``fluxit.steps.flux.spectral_assessment.fit_h2o_fc_vs_rh``):
    fc(RH%) = exp(A · RH² + B · RH + C)         (RH in percent)

Both are reduced to a common ``fc vs RH%`` curve in the plot and the report.

Usage
-----
    python tests/e2e/spectral_assessment_compare.py <test_folder>
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless: no display, just file output
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
import pyarrow.parquet as pq


# ────────────────────────────────────────────────────────────────────────────
# Path discovery
# ────────────────────────────────────────────────────────────────────────────

def _slot_seconds(folder: Path, slot_minutes: float | None) -> int:
    """The averaging period whose assessment to read: ``slot_minutes``, else
    the ``[time] slot_minutes`` of the folder's one ``fluxit_project*.ini``,
    else 30 minutes."""
    from fluxit.config import load_project_settings
    from fluxit.store import DEFAULT_SLOT_SECONDS, slot_seconds_of
    if slot_minutes:
        return round(float(slot_minutes) * 60)
    inis = sorted(folder.glob("fluxit_project*.ini"))
    return (slot_seconds_of(load_project_settings(str(inis[0]))) if len(inis) == 1
            else DEFAULT_SLOT_SECONDS)


def _discover_paths(folder: Path, name: str = "default",
                    slot_minutes: float | None = None) -> dict[str, Path]:
    """Locate the EP analysis dir and the FluxIT store inside ``folder``, and
    the station's assessment ``name`` at the period in the store
    (``ec/assessment/<seconds>/<name>/``, DESIGN.md D23)."""
    from fluxit.store import Store
    ep_dir = folder / "out_eddypro" / "eddypro_spectral_analysis"
    if not ep_dir.is_dir():
        raise SystemExit(f"EP spectral analysis dir not found: {ep_dir}")

    stores = sorted(folder.glob("*.fluxit"))
    stores = [s for s in stores if s.is_dir()]
    if not stores:
        raise SystemExit(f"No FluxIT store (*.fluxit/) found in {folder}")
    if len(stores) > 1:
        raise SystemExit(
            f"Multiple FluxIT stores in {folder}: {[s.name for s in stores]} — "
            "specify which one to use by removing the others or extend this script."
        )
    fluxit_store = stores[0]

    fluxit_assess_dir = Store(fluxit_store).named_assessment_dir(
        _slot_seconds(folder, slot_minutes), name)
    if not fluxit_assess_dir.is_dir():
        raise SystemExit(
            f"FluxIT assessment dir not found: {fluxit_assess_dir} "
            "(run `python -m fluxit.run assess spectral-attenuations ...` first)"
        )

    return {"ep_dir": ep_dir, "fluxit_store": fluxit_store, "fluxit_assess_dir": fluxit_assess_dir}


def _latest(d: Path, pattern: str) -> Path | None:
    files = sorted(d.glob(pattern))
    return files[-1] if files else None


# ────────────────────────────────────────────────────────────────────────────
# EddyPro readers
# ────────────────────────────────────────────────────────────────────────────

def _parse_ep_assessment_txt(path: Path) -> dict[str, Any]:
    """Parse the EP spectral_assessment.txt into a structured dict.

    Returns a dict with keys:
        h2o_classes : {rh_center_pct: {"Fn", "fc", "n"}}
        h2o_fc_model: {"e1", "e2", "e3"}        (placeholders only if no data)
        co2         : {"Fn", "fc"}              (single class — first valid month)
        co2_months  : {month_idx: {"Fn", "fc"}} (1..12)
        ibrom_unstable : {"c1", "c2"}
        ibrom_stable   : {"c1", "c2"}
    """
    text = path.read_text(encoding="utf-8")
    out: dict[str, Any] = {}

    # H2O per RH class
    h2o = {}
    pat_rh = re.compile(
        r"RH class\s+(\d+)\s*-\s*(\d+)%\s*=\s*"
        r"([\d.eE+-]+)\s+([\d.eE+-]+)\s+(\d+)"
    )
    for m in pat_rh.finditer(text):
        lo, hi, Fn, fc, n = m.groups()
        center = (int(lo) + int(hi)) // 2
        h2o[center] = {"Fn": float(Fn), "fc": float(fc), "n": int(n)}
    out["h2o_classes"] = h2o

    # CO2 by month (use English month-name-anchored lines)
    months = ["January", "February", "March", "April", "May", "June",
              "July", "August", "September", "October", "November", "December"]
    co2_months: dict[int, dict[str, float]] = {}
    co2_block = re.search(
        r"CO2\s+TFP\s+Fn\s+fc\s*\n((?:.+\n){12})", text
    )
    if co2_block:
        for i, line in enumerate(co2_block.group(1).splitlines(), start=1):
            parts = line.split("=")
            if len(parts) < 2:
                continue
            tokens = parts[1].split()
            if len(tokens) < 2:
                continue
            try:
                Fn, fc = float(tokens[0]), float(tokens[1])
            except ValueError:
                continue
            co2_months[i] = {"Fn": Fn, "fc": fc}
    out["co2_months"] = co2_months
    # First valid (non -9999) month is the canonical CO2 entry — EP repeats
    # the same Fn/fc across all months when configured as a single group.
    co2_single = None
    for i in sorted(co2_months):
        v = co2_months[i]
        if v["fc"] > -9000:
            co2_single = v
            break
    out["co2"] = co2_single

    # H2O fc(RH) exponential fit parameters
    fc_block = re.search(
        r"RH/fc_exponential_fit_parameters[^\n]*\n[-]+\n[^\n]+\n"
        r"\s*([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)",
        text,
    )
    if fc_block:
        out["h2o_fc_model"] = {
            "e1": float(fc_block.group(1)),
            "e2": float(fc_block.group(2)),
            "e3": float(fc_block.group(3)),
        }
    else:
        out["h2o_fc_model"] = None

    # Ibrom CF model (unstable / stable)
    pat_ibrom = re.compile(
        r"^(unstable|stable)\s*=\s*([\d.eE+-]+)\s+([\d.eE+-]+)",
        re.MULTILINE,
    )
    out["ibrom_unstable"] = None
    out["ibrom_stable"] = None
    for m in pat_ibrom.finditer(text):
        kind, c1, c2 = m.groups()
        out[f"ibrom_{kind}"] = {"c1": float(c1), "c2": float(c2)}

    return out


def _read_ep_passive_ensemble(path: Path) -> tuple[pd.DataFrame, int]:
    """Read EP passive_gases ensemble CSV. Returns (DataFrame, n_slots).

    File structure (from EP's output_spectral_results.f90):
        line 0 : banner
        line 1 : ',n_=_NNNN,'
        line 2 : column header (nat_freq, avrg_sp(T), avrg_sp(co2), pred_sp(co2))
        line 3+: data
    """
    n_line = path.read_text(encoding="utf-8").splitlines()[1]
    n = 0
    for tok in n_line.split(","):
        if tok.strip().startswith("n_=_"):
            try:
                n = int(tok.strip().split("_")[-1])
            except ValueError:
                pass
            break
    df = pd.read_csv(path, skiprows=2, na_values=["-9999.0", "-9999"])
    df.columns = [c.strip() for c in df.columns]
    return df, n


def _read_ep_h2o_ensemble(path: Path) -> tuple[pd.DataFrame, dict[int, int], dict[int, int]]:
    """Read EP h2o ensemble CSV.

    Returns (df, n_per_class, base_col_per_class).

    Each RH class block has 4 columns: avrg_sp(T), avrg_sp(h2o),
    denoised_avrg_sp(h2o), pred_sp(h2o).  Pandas auto-renames repeated
    column names with .1/.2/... suffixes — we just track the integer
    column index per class.
    """
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if len(lines) < 4:
        raise SystemExit(f"H2O ensemble file too short: {path}")

    rh_centers: list[int] = []
    for tok in lines[1].split(","):
        m = re.search(r"RH=([\d.]+)", tok.strip())
        if m:
            rh_centers.append(int(round(float(m.group(1)) * 100)))

    n_per_block: list[int] = []
    for tok in lines[2].split(","):
        m = re.search(r"n_=_(\d+)", tok.strip())
        if m:
            n_per_block.append(int(m.group(1)))

    n_per_class = {rh_centers[i]: n_per_block[i]
                   for i in range(min(len(rh_centers), len(n_per_block)))}

    df = pd.read_csv(path, skiprows=3, na_values=["-9999.0", "-9999"])
    df.columns = [c.strip() for c in df.columns]
    base_col_per_class = {rh: 1 + i * 4 for i, rh in enumerate(rh_centers)}
    return df, n_per_class, base_col_per_class


# ────────────────────────────────────────────────────────────────────────────
# FluxIT readers
# ────────────────────────────────────────────────────────────────────────────

def _read_fluxit_assessment(path: Path) -> dict[str, Any]:
    """Read FluxIT spectral_assessment.json into a plain dict."""
    return json.loads(path.read_text(encoding="utf-8"))


def _read_fluxit_ensemble_spectra(path: Path) -> dict[str, dict[Any, dict]]:
    """Read FluxIT ensemble_spectra.parquet → {gas: {class: {f_bins, ref_spec, gas_spec, n_slots}}}."""
    df = pq.read_table(path).to_pandas()
    out: dict[str, dict[Any, dict]] = {}
    for _, row in df.iterrows():
        gas = str(row["gas"])
        cls = row["class"]
        # class is int for h2o (RH bin) and 0/int for non-sorbing
        try:
            cls_key = int(cls)
        except (TypeError, ValueError):
            cls_key = cls
        out.setdefault(gas, {})[cls_key] = {
            "f_bins": np.asarray(row["f_bins"], dtype=float),
            "ref_spec": np.asarray(row["ref_spec"], dtype=float),
            "gas_spec": np.asarray(row["gas_spec"], dtype=float),
            "n_slots": int(row["n_slots"]),
        }
    return out


# ────────────────────────────────────────────────────────────────────────────
# fc(RH) model evaluation
# ────────────────────────────────────────────────────────────────────────────

def _eval_ep_fc_model(rh_pct: np.ndarray, e1: float, e2: float, e3: float) -> np.ndarray:
    """EP exponential fc(RH%) model: fc = exp(e1·x² + e2·x + e3) with x = RH/100."""
    x = rh_pct / 100.0
    return np.exp(e1 * x * x + e2 * x + e3)


def _eval_fluxit_fc_model(rh_pct: np.ndarray, A: float, B: float, C: float) -> np.ndarray:
    """FluxIT quadratic-in-log fc(RH%) model: fc = exp(A·RH² + B·RH + C) (RH in percent)."""
    return np.exp(A * rh_pct * rh_pct + B * rh_pct + C)


# ────────────────────────────────────────────────────────────────────────────
# Plotting
# ────────────────────────────────────────────────────────────────────────────

_F_FIT_LO_DEFAULT = 0.005
_F_FIT_HI_DEFAULT = 2.0


def _plot_co2(
    ep_df: pd.DataFrame, n_ep: int, ep_co2: dict[str, float] | None,
    fluxit_co2_ens: dict | None, fluxit_co2_tf: dict | None,
    fit_range: tuple[float, float],
) -> Figure:
    """3-panel CO2 plot: spectra (A), ratio + fits (B), fitted IIR TFs (C)."""
    f_lo, f_hi = fit_range

    ep_f = ep_df["nat_freq"].to_numpy(dtype=float)
    ep_T = ep_df["avrg_sp(T)"].to_numpy(dtype=float)
    ep_co2_spec = ep_df["avrg_sp(co2)"].to_numpy(dtype=float)
    mask_ep = (ep_f > 0) & np.isfinite(ep_T) & np.isfinite(ep_co2_spec)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    n_fluxit = fluxit_co2_ens["n_slots"] if fluxit_co2_ens else 0
    fig.suptitle(
        f"CO2 ensemble spectra — in_situ assessment fit "
        f"(EP n={n_ep}, FluxIT n={n_fluxit})",
        fontsize=12, fontweight="bold",
    )

    # Panel A — spectra
    ax = axes[0]
    ax.loglog(ep_f[mask_ep], ep_T[mask_ep], "C0-", lw=1.5,
              label=r"EP $f S_T/\sigma^2_T$")
    ax.loglog(ep_f[mask_ep], ep_co2_spec[mask_ep], "C0--", lw=1.5,
              label=r"EP $f S_{CO_2}/\sigma^2_{CO_2}$")
    if fluxit_co2_ens is not None:
        cf = fluxit_co2_ens["f_bins"]
        cT = fluxit_co2_ens["ref_spec"]
        cG = fluxit_co2_ens["gas_spec"]
        m = (cf > 0) & np.isfinite(cT) & np.isfinite(cG)
        ax.loglog(cf[m], cT[m], "C1-", lw=1.5,
                  label=r"FluxIT $f S_T/\sigma^2_T$")
        ax.loglog(cf[m], cG[m], "C1--", lw=1.5,
                  label=r"FluxIT $f S_{CO_2}/\sigma^2_{CO_2}$")
    ax.axvspan(f_lo, f_hi, color="grey", alpha=0.10, label="fit band")
    ax.set_xlim(1e-3, 10)
    ax.set_xlabel("f  [Hz]")
    ax.set_ylabel(r"$f \cdot S(f) / \sigma^2$")
    ax.set_title("A — ensemble spectra")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, which="both", alpha=0.3)

    # Panel B — ratio CO2/T + fitted models
    ax = axes[1]
    f_grid = np.geomspace(1e-3, 10.0, 300)
    mB = mask_ep & (ep_T > 0)
    ax.loglog(ep_f[mB], ep_co2_spec[mB] / ep_T[mB], "C0o", ms=3, alpha=0.6,
              label="EP ratio CO2/T")
    if fluxit_co2_ens is not None:
        cf = fluxit_co2_ens["f_bins"]
        cT = fluxit_co2_ens["ref_spec"]
        cG = fluxit_co2_ens["gas_spec"]
        m = (cf > 0) & np.isfinite(cT) & np.isfinite(cG) & (cT > 0)
        ax.loglog(cf[m], cG[m] / cT[m], "C1s", ms=3, alpha=0.6,
                  label="FluxIT ratio CO2/T")
    if ep_co2 is not None:
        ep_fc = ep_co2["fc"]
        ep_Fn = ep_co2["Fn"]
        H2 = 1.0 / (1.0 + (f_grid / ep_fc) ** 2)
        ax.loglog(f_grid, ep_Fn * H2, "C0-", lw=1.5,
                  label=f"EP fit  Fn={ep_Fn:.3f}, fc={ep_fc:.3g}")
    if fluxit_co2_tf is not None:
        fluxit_fc = fluxit_co2_tf["fc"]
        fluxit_Fn = fluxit_co2_tf["Fn"]
        fluxit_b  = fluxit_co2_tf.get("b")
        H2 = 1.0 / (1.0 + (f_grid / fluxit_fc) ** 2)
        if fluxit_b is None or not np.isfinite(fluxit_b) or fluxit_b == 0.0:
            ax.loglog(f_grid, fluxit_Fn * H2, "C1-", lw=1.5,
                      label=f"FluxIT fit  Fn={fluxit_Fn:.3f}, fc={fluxit_fc:.3g}")
        else:
            ax.loglog(f_grid, fluxit_Fn * H2, "C1--", lw=1.0, alpha=0.5,
                      label=f"FluxIT signal Fn·H² (fc={fluxit_fc:.3g})")
            if fluxit_co2_ens is not None:
                cf = np.asarray(fluxit_co2_ens["f_bins"], dtype=float)
                cT = np.asarray(fluxit_co2_ens["ref_spec"], dtype=float)
                msk = (cf > 0) & np.isfinite(cT) & (cT > 0)
                H2_b = 1.0 / (1.0 + (cf[msk] / fluxit_fc) ** 2)
                full_ratio = fluxit_Fn * H2_b + cf[msk] * fluxit_b / cT[msk]
                ax.loglog(cf[msk], np.maximum(full_ratio, 1e-12),
                          "C1-", lw=1.5,
                          label=f"FluxIT fit Fn={fluxit_Fn:.3f} "
                                f"fc={fluxit_fc:.3g} b={fluxit_b:.2g}")
    ax.axvspan(f_lo, f_hi, color="grey", alpha=0.10)
    ax.set_xlim(1e-3, 10)
    ax.set_xlabel("f  [Hz]")
    ax.set_ylabel(r"$S_{CO_2}/S_T$")
    ax.set_title("B — ratio + fitted models")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, which="both", alpha=0.3)

    # Panel C — TFs only
    ax = axes[2]
    if ep_co2 is not None:
        ax.semilogx(f_grid, 1.0 / (1.0 + (f_grid / ep_co2["fc"]) ** 2),
                    "C0-", lw=2, label=f"EP TF, fc={ep_co2['fc']:.3g}")
    if fluxit_co2_tf is not None:
        ax.semilogx(f_grid, 1.0 / (1.0 + (f_grid / fluxit_co2_tf["fc"]) ** 2),
                    "C1-", lw=2, label=f"FluxIT TF, fc={fluxit_co2_tf['fc']:.3g}")
    ax.axvspan(f_lo, f_hi, color="grey", alpha=0.10, label="fit band")
    ax.axhline(1.0, color="k", lw=0.5, ls=":")
    ax.set_xlim(1e-3, 10)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("f  [Hz]")
    ax.set_ylabel(r"$H^2(f) = 1/(1+(f/f_c)^2)$")
    ax.set_title("C — fitted IIR TFs")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    return fig


def _plot_h2o(
    ep_df: pd.DataFrame, ep_n_per_class: dict[int, int],
    ep_block_cols: dict[int, int], ep_h2o_classes: dict[int, dict[str, float]],
    fluxit_h2o_ens: dict[int, dict] | None, fluxit_h2o_tf: dict[int, dict[str, float]] | None,
    fit_range: tuple[float, float],
) -> Figure | None:
    """N×3 H2O plot, one row per RH class shared by either EP or FluxIT.

    Returns None when no class has data on either side.
    """
    f_lo, f_hi = fit_range
    fluxit_classes = set(fluxit_h2o_ens.keys()) if fluxit_h2o_ens else set()
    ep_classes = {rh for rh, n in ep_n_per_class.items() if n > 0}
    rh_classes = sorted(ep_classes | fluxit_classes)
    if not rh_classes:
        return None

    n = len(rh_classes)
    fig, axes = plt.subplots(n, 3, figsize=(16, 3.4 * n), squeeze=False)
    f_grid = np.geomspace(1e-3, 10.0, 300)

    for i, cls in enumerate(rh_classes):
        # --- A: spectra
        ax = axes[i, 0]
        ep_n = ep_n_per_class.get(cls, 0)
        ep_cols = None
        if cls in ep_block_cols:
            base = ep_block_cols[cls]
            cols = ep_df.columns.tolist()
            if base + 3 < len(cols):
                ep_cols = (cols[base], cols[base + 1])
        fluxit_block = fluxit_h2o_ens.get(cls) if fluxit_h2o_ens else None

        if ep_cols and ep_n > 0:
            f = ep_df["nat_freq"].to_numpy(dtype=float)
            sT = ep_df[ep_cols[0]].to_numpy(dtype=float)
            sH = ep_df[ep_cols[1]].to_numpy(dtype=float)
            m = (f > 0) & np.isfinite(sT) & np.isfinite(sH)
            ax.loglog(f[m], sT[m], "C0-", lw=1.2, label=r"EP $fS_T/\sigma^2$")
            ax.loglog(f[m], sH[m], "C0--", lw=1.2, label=r"EP $fS_{H_2O}/\sigma^2$")
        fluxit_n = fluxit_block["n_slots"] if fluxit_block else 0
        if fluxit_block is not None:
            cf = fluxit_block["f_bins"]
            cT = fluxit_block["ref_spec"]
            cG = fluxit_block["gas_spec"]
            m = (cf > 0) & np.isfinite(cT) & np.isfinite(cG)
            ax.loglog(cf[m], cT[m], "C1-", lw=1.2, label=r"FluxIT $fS_T/\sigma^2$")
            ax.loglog(cf[m], cG[m], "C1--", lw=1.2, label=r"FluxIT $fS_{H_2O}/\sigma^2$")
        ax.axvspan(f_lo, f_hi, color="grey", alpha=0.10)
        ax.set_xlim(1e-3, 10)
        ax.set_xlabel("f [Hz]")
        ax.set_ylabel(r"$f \cdot S(f)/\sigma^2$")
        ax.set_title(f"RH ~ {cls-5}-{cls+5}%   (EP n={ep_n}, FluxIT n={fluxit_n})",
                     fontsize=10)
        if i == 0:
            ax.legend(fontsize=7, loc="lower left")
        ax.grid(True, which="both", alpha=0.3)

        # --- B: ratio + fits
        ax = axes[i, 1]
        ep_fit = ep_h2o_classes.get(cls)
        fluxit_fit = fluxit_h2o_tf.get(cls) if fluxit_h2o_tf else None

        if ep_cols and ep_n > 0:
            f = ep_df["nat_freq"].to_numpy(dtype=float)
            sT = ep_df[ep_cols[0]].to_numpy(dtype=float)
            sH = ep_df[ep_cols[1]].to_numpy(dtype=float)
            m = (f > 0) & np.isfinite(sT) & np.isfinite(sH) & (sT > 0)
            ax.loglog(f[m], sH[m] / sT[m], "C0o", ms=2.5, alpha=0.5,
                      label="EP ratio")
        if fluxit_block is not None:
            cf = fluxit_block["f_bins"]
            cT = fluxit_block["ref_spec"]
            cG = fluxit_block["gas_spec"]
            m = (cf > 0) & np.isfinite(cT) & np.isfinite(cG) & (cT > 0)
            ax.loglog(cf[m], cG[m] / cT[m], "C1s", ms=2.5, alpha=0.5,
                      label="FluxIT ratio")
        if ep_fit is not None and ep_fit["fc"] > -9000:
            H2 = 1.0 / (1.0 + (f_grid / ep_fit["fc"]) ** 2)
            ax.loglog(f_grid, ep_fit["Fn"] * H2, "C0-", lw=1.5,
                      label=f"EP fit Fn={ep_fit['Fn']:.3f} fc={ep_fit['fc']:.3g}")
        if fluxit_fit is not None:
            fluxit_fmax_eff = fluxit_fit.get("fmax_eff")
            if fluxit_fmax_eff is not None and np.isfinite(fluxit_fmax_eff):
                ax.axvline(fluxit_fmax_eff, color="C1", lw=1.0, ls=":",
                           alpha=0.7,
                           label=f"FluxIT fmax_eff={fluxit_fmax_eff:.3g}")
            H2 = 1.0 / (1.0 + (f_grid / fluxit_fit["fc"]) ** 2)
            fluxit_b = fluxit_fit.get("b")
            if fluxit_b is None or not np.isfinite(fluxit_b) or fluxit_b == 0.0:
                # Pure 2-param fit
                ax.loglog(f_grid, fluxit_fit["Fn"] * H2, "C1-", lw=1.5,
                          label=f"FluxIT fit Fn={fluxit_fit['Fn']:.3f} "
                                f"fc={fluxit_fit['fc']:.3g}")
            else:
                # 3-param fit: ratio_fit = Fn·H² + f·b/ref(f)
                # Plot signal-only as a faint dashed reference, full
                # fit (signal + noise) as the bold line at the binned f.
                ax.loglog(f_grid, fluxit_fit["Fn"] * H2, "C1--", lw=1.0, alpha=0.5,
                          label=f"FluxIT signal Fn·H² (fc={fluxit_fit['fc']:.3g})")
                if fluxit_block is not None:
                    cf = np.asarray(fluxit_block["f_bins"], dtype=float)
                    cT = np.asarray(fluxit_block["ref_spec"], dtype=float)
                    msk = (cf > 0) & np.isfinite(cT) & (cT > 0)
                    H2_b = 1.0 / (1.0 + (cf[msk] / fluxit_fit["fc"]) ** 2)
                    full_ratio = fluxit_fit["Fn"] * H2_b + cf[msk] * fluxit_b / cT[msk]
                    ax.loglog(cf[msk], np.maximum(full_ratio, 1e-12),
                              "C1-", lw=1.5,
                              label=f"FluxIT fit Fn={fluxit_fit['Fn']:.3f} "
                                    f"fc={fluxit_fit['fc']:.3g} b={fluxit_b:.2g}")
        ax.axvspan(f_lo, f_hi, color="grey", alpha=0.10)
        ax.set_xlim(1e-3, 10)
        ax.set_xlabel("f [Hz]")
        ax.set_ylabel(r"$S_{H_2O}/S_T$")
        ax.set_title(f"RH ~ {cls-5}-{cls+5}%  ratio + fits", fontsize=10)
        ax.legend(fontsize=7, loc="lower left")
        ax.grid(True, which="both", alpha=0.3)

        # --- C: fitted TFs
        ax = axes[i, 2]
        if ep_fit is not None and ep_fit["fc"] > -9000:
            ax.semilogx(f_grid, 1.0 / (1.0 + (f_grid / ep_fit["fc"]) ** 2),
                        "C0-", lw=2, label=f"EP fc={ep_fit['fc']:.3g}")
        if fluxit_fit is not None:
            ax.semilogx(f_grid, 1.0 / (1.0 + (f_grid / fluxit_fit["fc"]) ** 2),
                        "C1-", lw=2, label=f"FluxIT fc={fluxit_fit['fc']:.3g}")
        ax.axvspan(f_lo, f_hi, color="grey", alpha=0.10, label="fit band")
        ax.axhline(1.0, color="k", lw=0.5, ls=":")
        ax.set_xlim(1e-3, 10)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("f [Hz]")
        ax.set_ylabel(r"$H^2(f)$")
        ax.set_title(f"RH ~ {cls-5}-{cls+5}%  IIR TF", fontsize=10)
        ax.legend(fontsize=7, loc="lower left")
        ax.grid(True, which="both", alpha=0.3)

    fig.suptitle("H2O ensemble spectra — in_situ assessment fit per RH class",
                 fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout()
    return fig


def _plot_fc_vs_rh(
    ep_h2o_classes: dict[int, dict[str, float]],
    fluxit_h2o_tf: dict[int, dict[str, float]] | None,
    ep_fc_model: dict[str, float] | None,
    fluxit_fc_model: dict[str, float] | None,
) -> Figure:
    """fc(RH) parametric models, EP exp vs FluxIT quadratic-in-log, with fitted points."""
    fig, ax = plt.subplots(figsize=(7, 5))
    rh_grid = np.linspace(5, 95, 181)

    # EP fitted points
    if ep_h2o_classes:
        rh_ep = np.array([rh for rh, v in sorted(ep_h2o_classes.items())
                          if v["fc"] > -9000 and v["n"] > 0])
        fc_ep = np.array([ep_h2o_classes[rh]["fc"] for rh in rh_ep])
        if rh_ep.size:
            ax.semilogy(rh_ep, fc_ep, "C0o", ms=8, label="EP per-class fc")

    # FluxIT fitted points
    if fluxit_h2o_tf:
        rh_fluxit = np.array(sorted(fluxit_h2o_tf.keys()))
        fc_fluxit = np.array([fluxit_h2o_tf[r]["fc"] for r in rh_fluxit])
        ax.semilogy(rh_fluxit, fc_fluxit, "C1s", ms=8, label="FluxIT per-class fc")

    # EP parametric model
    if ep_fc_model is not None:
        e1, e2, e3 = ep_fc_model["e1"], ep_fc_model["e2"], ep_fc_model["e3"]
        # EP uses 1d-15 placeholder coefficients when no real fit was performed
        # (m < 4); detect that and skip the curve.
        is_placeholder = abs(e1) < 1e-10 and abs(e2) < 1e-10
        if not is_placeholder:
            fc_ep_curve = _eval_ep_fc_model(rh_grid, e1, e2, e3)
            ax.semilogy(rh_grid, fc_ep_curve, "C0-", lw=1.5,
                        label=f"EP model  fc=exp({e1:.3g}·x²+{e2:.3g}·x+{e3:.3g}), x=RH/100")

    # FluxIT parametric model
    if fluxit_fc_model is not None:
        A, B, C = fluxit_fc_model["A"], fluxit_fc_model["B"], fluxit_fc_model["C"]
        fc_fluxit_curve = _eval_fluxit_fc_model(rh_grid, A, B, C)
        ax.semilogy(rh_grid, fc_fluxit_curve, "C1--", lw=1.5,
                    label=f"FluxIT model  fc=exp({A:.4g}·RH²+{B:.4g}·RH+{C:.4g})")

    ax.set_xlabel("Relative humidity [%]")
    ax.set_ylabel("H2O cut-off frequency  fc  [Hz]")
    ax.set_title("H2O fc(RH) parametric model — EP vs FluxIT")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig


# ────────────────────────────────────────────────────────────────────────────
# Reporting (text + CSV)
# ────────────────────────────────────────────────────────────────────────────

def _ratio_str(fluxit: float, ep: float) -> str:
    if ep is None or fluxit is None:
        return "    n/a"
    if not (np.isfinite(fluxit) and np.isfinite(ep)) or ep == 0:
        return "    n/a"
    return f"{fluxit / ep:7.4f}"


def _maybe(v: Any, fmt: str = "{:.5f}") -> str:
    if v is None or not np.isfinite(v):
        return "       n/a"
    return fmt.format(v)


def _section_header(folder: Path, paths: dict[str, Path]) -> list[str]:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out = ["=" * 80,
           "Spectral assessment report — FluxIT vs EddyPro",
           "=" * 80,
           f"Test folder : {folder}",
           f"Generated   : {ts}",
           f"EP assess   : {paths['ep_txt'].name}"]
    if paths.get("ep_co2_csv"):
        out.append(f"EP CO2 ens  : {paths['ep_co2_csv'].name}")
    if paths.get("ep_h2o_csv"):
        out.append(f"EP H2O ens  : {paths['ep_h2o_csv'].name}")
    out.append(f"FluxIT store    : {paths['fluxit_store'].name}")
    return out


def _section_fluxit_config(fluxit_doc: dict[str, Any]) -> list[str]:
    cfg = fluxit_doc.get("config", {}) or {}
    out = ["FluxIT assessment configuration",
           "-" * 80,
           f"  classification mode  : {cfg.get('classification_mode', 'static')}",
           f"  TF source            : {cfg.get('tf_source', 'psa')}",
           f"  fitting method       : {cfg.get('fitting_method', 'h')}",
           f"  ensemble averaging   : {cfg.get('ensemble_method', 'mean')}",
           f"  fit range (default)  : {tuple(cfg.get('default_fit_range', (np.nan, np.nan)))}"]
    fit_range = cfg.get("fit_range", {}) or {}
    for k in sorted(fit_range):
        out.append(f"  fit range [{k}]      : {tuple(fit_range[k])}")
    out.append(f"  IIR TF model         : {cfg.get('tf_model', 'iir')}")
    out.append(f"  RH bins              : {cfg.get('rh_bins', [])}")
    return out


def _section_co2(ep_assess: dict[str, Any], fluxit_doc: dict[str, Any],
                 fit_range_co2: tuple[float, float]) -> list[str]:
    ep_co2 = ep_assess.get("co2")
    co2_dict = (fluxit_doc.get("tf_params", {}) or {}).get("co2", {}) or {}
    fluxit_co2 = co2_dict.get("0") or (next(iter(co2_dict.values())) if co2_dict else None)
    n_ep_co2 = sum(1 for v in (ep_assess.get("co2_months") or {}).values()
                   if v.get("fc", -9999) > -9000)
    out = ["CO2 IIR transfer function fits  (single month-group class)",
           "-" * 80,
           f"  fit band             : {fit_range_co2[0]} – {fit_range_co2[1]} Hz",
           f"  {'':<22s} {'EP':>14s}  {'FluxIT':>14s}  {'FluxIT/EP':>9s}"]
    if ep_co2 is not None or fluxit_co2 is not None:
        ep_Fn = ep_co2["Fn"] if ep_co2 else None
        ep_fc = ep_co2["fc"] if ep_co2 else None
        fluxit_Fn = fluxit_co2["Fn"] if fluxit_co2 else None
        fluxit_fc = fluxit_co2["fc"] if fluxit_co2 else None
        out.append(f"  {'Fn':<22s} {_maybe(ep_Fn):>14s}  {_maybe(fluxit_Fn):>14s}  "
                   f"{_ratio_str(fluxit_Fn, ep_Fn)}")
        out.append(f"  {'fc [Hz]':<22s} {_maybe(ep_fc, '{:.4f}'):>14s}  "
                   f"{_maybe(fluxit_fc, '{:.4f}'):>14s}  {_ratio_str(fluxit_fc, ep_fc)}")
    out.append(f"  EP months with valid fit : {n_ep_co2:>3d} / 12")
    return out


def _section_h2o_classes(ep_assess: dict[str, Any], ep_n_per_class: dict[int, int],
                         fluxit_doc: dict[str, Any], fluxit_n_per_class: dict[int, int],
                         fit_range_h2o: tuple[float, float]) -> list[str]:
    out = ["H2O IIR transfer function fits per RH class",
           "-" * 80,
           f"  fit band             : {fit_range_h2o[0]} – {fit_range_h2o[1]} Hz",
           "",
           f"  {'RH%':>5s}  {'EP n':>6s}  {'FluxIT n':>6s}  "
           f"{'EP Fn':>9s}  {'FluxIT Fn':>9s}  {'Fn ratio':>9s}  "
           f"{'EP fc':>10s}  {'FluxIT fc':>10s}  {'fc ratio':>9s}",
           "  " + "-" * 78]
    fluxit_h2o_tf = (fluxit_doc.get("tf_params", {}) or {}).get("h2o", {}) or {}
    fluxit_h2o_tf_int: dict[int, dict] = {}
    for k, v in fluxit_h2o_tf.items():
        try:
            fluxit_h2o_tf_int[int(k)] = v
        except (TypeError, ValueError):
            pass
    ep_classes = ep_assess.get("h2o_classes", {}) or {}
    rh_keys = sorted(set(ep_classes.keys()) | set(fluxit_h2o_tf_int.keys()))
    for rh in rh_keys:
        ep_v = ep_classes.get(rh)
        fluxit_v = fluxit_h2o_tf_int.get(rh)
        ep_n = ep_n_per_class.get(rh, 0)
        fluxit_n = fluxit_n_per_class.get(rh, 0)
        ep_Fn = ep_v["Fn"] if ep_v else None
        ep_fc = ep_v["fc"] if ep_v else None
        fluxit_Fn = fluxit_v["Fn"] if fluxit_v else None
        fluxit_fc = fluxit_v["fc"] if fluxit_v else None
        if ep_v is None or ep_n == 0 or (ep_fc is not None and ep_fc < -9000):
            ep_Fn = None
            ep_fc = None
        out.append(f"  {rh:>5d}  {ep_n:>6d}  {fluxit_n:>6d}  "
                   f"{_maybe(ep_Fn, '{:.4f}'):>9s}  {_maybe(fluxit_Fn, '{:.4f}'):>9s}  "
                   f"{_ratio_str(fluxit_Fn, ep_Fn):>9s}  "
                   f"{_maybe(ep_fc, '{:.4f}'):>10s}  {_maybe(fluxit_fc, '{:.4f}'):>10s}  "
                   f"{_ratio_str(fluxit_fc, ep_fc):>9s}")
    return out


def _section_fc_rh(ep_assess: dict[str, Any], fluxit_doc: dict[str, Any]) -> list[str]:
    ep_m = ep_assess.get("h2o_fc_model")
    fluxit_m = fluxit_doc.get("h2o_fc_model")
    out = ["H2O fc(RH) parametric model",
           "-" * 80,
           "  EP model :  fc = exp( e1·x² + e2·x + e3 ),  x = RH/100",
           "  FluxIT model :  fc = exp(  A·RH² + B·RH + C  ),  RH in percent",
           ""]
    if ep_m is not None:
        out.append(f"  EP : e1 = {ep_m['e1']:>14.6f}   e2 = {ep_m['e2']:>14.6f}   "
                   f"e3 = {ep_m['e3']:>14.6f}")
    else:
        out.append("  EP : (not present)")
    if fluxit_m is not None:
        out.append(f"  FluxIT :  A = {fluxit_m['A']:>14.6g}    B = {fluxit_m['B']:>14.6g}    "
                   f"C = {fluxit_m['C']:>14.6g}")
    else:
        out.append("  FluxIT : (not present)")
    out.append("")
    if ep_m is not None or fluxit_m is not None:
        out.append("  Predicted fc at common RH grid:")
        out.append(f"  {'RH%':>5s}  {'EP fc':>12s}  {'FluxIT fc':>12s}  {'FluxIT/EP':>9s}")
        out.append("  " + "-" * 44)
        for rh in (10, 20, 30, 40, 50, 60, 70, 80, 90):
            fc_e = (_eval_ep_fc_model(np.array([rh]), ep_m["e1"], ep_m["e2"], ep_m["e3"])[0]
                    if ep_m is not None else None)
            fc_c = (_eval_fluxit_fc_model(np.array([rh]), fluxit_m["A"], fluxit_m["B"], fluxit_m["C"])[0]
                    if fluxit_m is not None else None)
            out.append(f"  {rh:>5d}  {_maybe(fc_e, '{:.4f}'):>12s}  "
                       f"{_maybe(fc_c, '{:.4f}'):>12s}  {_ratio_str(fc_c, fc_e)}")
    return out


def _section_ibrom(ep_assess: dict[str, Any], fluxit_doc: dict[str, Any]) -> list[str]:
    out = ["Ibrom (2007) high-pass correction-factor model",
           "  CF = c1·U / (c2 + fc) + 1",
           "-" * 80,
           f"  {'':<14s} {'EP':>14s}  {'FluxIT':>14s}  {'FluxIT/EP':>9s}"]
    for kind in ("unstable", "stable"):
        ep_i = ep_assess.get(f"ibrom_{kind}")
        fluxit_i = fluxit_doc.get(f"ibrom_{kind}")
        for coeff in ("c1", "c2"):
            ep_v = ep_i[coeff] if ep_i else None
            fluxit_v = fluxit_i[coeff] if fluxit_i else None
            out.append(f"  {kind+' '+coeff:<14s} {_maybe(ep_v, '{:.7f}'):>14s}  "
                       f"{_maybe(fluxit_v, '{:.7f}'):>14s}  {_ratio_str(fluxit_v, ep_v)}")
    return out


def _build_text_report(
    folder: Path, paths: dict[str, Path],
    ep_assess: dict[str, Any], ep_n_per_class: dict[int, int],
    fluxit_doc: dict[str, Any], fluxit_n_per_class: dict[int, int],
    fit_range_co2: tuple[float, float], fit_range_h2o: tuple[float, float],
) -> list[list[str]]:
    """Build the report as a list of sections, each a list of lines.

    Sections (in order):
        0  header
        1  FluxIT config
        2  CO2 fits
        3  H2O per-RH-class fits
        4  H2O fc(RH) parametric model
        5  Ibrom CF model
    """
    return [
        _section_header(folder, paths),
        _section_fluxit_config(fluxit_doc),
        _section_co2(ep_assess, fluxit_doc, fit_range_co2),
        _section_h2o_classes(ep_assess, ep_n_per_class,
                             fluxit_doc, fluxit_n_per_class, fit_range_h2o),
        _section_fc_rh(ep_assess, fluxit_doc),
        _section_ibrom(ep_assess, fluxit_doc),
    ]


def _write_text_report(sections: list[list[str]], out_path: Path) -> None:
    """Concatenate sections (separated by blank lines) into REPORT.txt."""
    blocks = ["\n".join(s) for s in sections]
    body = "\n\n".join(blocks)
    footer = "\n\n" + "=" * 80 + "\nEnd of report\n" + "=" * 80 + "\n"
    out_path.write_text(body + footer, encoding="utf-8")


def _write_csv_table(
    ep_assess: dict[str, Any],
    ep_n_per_class: dict[int, int],
    fluxit_doc: dict[str, Any],
    fluxit_n_per_class: dict[int, int],
    out_path: Path,
) -> None:
    """Write a flat per-(gas, class) CSV with EP and FluxIT fits side by side."""
    rows = []

    # CO2 (single class)
    ep_co2 = ep_assess.get("co2") or {}
    fluxit_co2_dict = (fluxit_doc.get("tf_params", {}) or {}).get("co2", {}) or {}
    fluxit_co2 = fluxit_co2_dict.get("0") or (next(iter(fluxit_co2_dict.values())) if fluxit_co2_dict else {})
    rows.append({
        "gas": "co2", "class": "0",
        "ep_n": "",  # EP doesn't expose per-class n for non-sorbing
        "fluxit_n": fluxit_co2.get("n_slots", "") if fluxit_co2 else "",
        "ep_Fn": ep_co2.get("Fn"), "fluxit_Fn": (fluxit_co2 or {}).get("Fn"),
        "ep_fc": ep_co2.get("fc"), "fluxit_fc": (fluxit_co2 or {}).get("fc"),
    })

    # H2O per RH class
    fluxit_h2o = (fluxit_doc.get("tf_params", {}) or {}).get("h2o", {}) or {}
    fluxit_h2o_int: dict[int, dict] = {}
    for k, v in fluxit_h2o.items():
        try:
            fluxit_h2o_int[int(k)] = v
        except (TypeError, ValueError):
            pass
    ep_classes = ep_assess.get("h2o_classes", {}) or {}
    rh_keys = sorted(set(ep_classes.keys()) | set(fluxit_h2o_int.keys()))
    for rh in rh_keys:
        ep_v = ep_classes.get(rh) or {}
        fluxit_v = fluxit_h2o_int.get(rh) or {}
        ep_n = ep_n_per_class.get(rh, 0)
        ep_fc = ep_v.get("fc")
        # mask placeholder fits
        if ep_n == 0 or (ep_fc is not None and ep_fc < -9000):
            ep_v = {}
        rows.append({
            "gas": "h2o", "class": str(rh),
            "ep_n": ep_n, "fluxit_n": fluxit_n_per_class.get(rh, 0),
            "ep_Fn": ep_v.get("Fn"), "fluxit_Fn": fluxit_v.get("Fn"),
            "ep_fc": ep_v.get("fc"), "fluxit_fc": fluxit_v.get("fc"),
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["gas", "class", "ep_n", "fluxit_n",
                  "ep_Fn", "fluxit_Fn", "ep_fc", "fluxit_fc"]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: ("" if row.get(k) is None else row[k]) for k in fieldnames})


# ────────────────────────────────────────────────────────────────────────────
# PDF rendering — text pages and bundle
# ────────────────────────────────────────────────────────────────────────────

# Letter portrait, slightly wider than 8.5 to accommodate the H2O table
_PDF_TEXT_PAGESIZE = (9.0, 11.0)
_PDF_TEXT_FONTSIZE = 9.0


def _render_text_page(lines: list[str], figsize: tuple[float, float] | None = None
                      ) -> Figure:
    """Render a list of lines as a portrait page using a monospace font.

    The page height auto-grows when the content would not fit at the
    default font size, so even the tall H2O table renders without clipping.
    """
    if figsize is None:
        figsize = _PDF_TEXT_PAGESIZE
    w, h = figsize
    # Estimate vertical room: at fontsize 9pt and 1.0× line spacing, one
    # line ≈ 9/72 inch. With ~0.6 inch top+bottom margins, the usable height
    # is (h - 1.2) inches. Grow the page if we'd overflow.
    line_h_inch = _PDF_TEXT_FONTSIZE / 72.0 * 1.15
    needed_h = len(lines) * line_h_inch + 1.2
    if needed_h > h:
        h = needed_h
    fig = plt.figure(figsize=(w, h))
    fig.text(
        0.04, 1.0 - 0.4 / h,
        "\n".join(lines),
        family="monospace",
        fontsize=_PDF_TEXT_FONTSIZE,
        verticalalignment="top",
        horizontalalignment="left",
    )
    return fig


def _save_pdf_report(out_pdf: Path, pages: list[Any]) -> None:
    """Write a multi-page PDF.

    ``pages`` is an ordered list whose entries are either:
      - ``("text", lines)``  — render lines as a monospaced text page, OR
      - ``("figure", fig)``  — embed an existing matplotlib Figure as one page.

    All embedded figures are closed after the PDF is written.
    """
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    figs_to_close: list[Figure] = []
    with PdfPages(str(out_pdf)) as pdf:
        for kind, payload in pages:
            if kind == "text":
                fig = _render_text_page(payload)
                # Keep the natural figsize so all text pages are letter-portrait
                # (height grows for tall content via _render_text_page).
                pdf.savefig(fig)
                figs_to_close.append(fig)
            elif kind == "figure":
                if payload is None:
                    continue
                pdf.savefig(payload, bbox_inches="tight")
                figs_to_close.append(payload)
            else:
                raise ValueError(f"Unknown PDF page kind: {kind}")
    for fig in figs_to_close:
        plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────
# Driver
# ────────────────────────────────────────────────────────────────────────────

def _gas_fit_range(fluxit_doc: dict[str, Any], gas: str) -> tuple[float, float]:
    cfg = fluxit_doc.get("config", {}) or {}
    fr_overrides = cfg.get("fit_range", {}) or {}
    if gas in fr_overrides:
        return tuple(fr_overrides[gas])
    dfr = cfg.get("default_fit_range", (_F_FIT_LO_DEFAULT, _F_FIT_HI_DEFAULT))
    return tuple(dfr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_folder", type=Path,
                        help="Path to e2e test directory")
    parser.add_argument("--out-subdir", default="spectral_assessment",
                        help="Subdir under <test_folder>/out_compare/ "
                             "(default: spectral_assessment)")
    parser.add_argument("--name", default="default",
                        help="The station's assessment to read (default: 'default', the "
                             "one a pipeline that names none uses)")
    parser.add_argument("--slot-minutes", type=float, default=None,
                        help="The averaging period it was made at (default: the [time] "
                             "slot_minutes of the folder's fluxit_project*.ini, else 30)")
    args = parser.parse_args()

    folder = args.test_folder.resolve()
    if not folder.is_dir():
        raise SystemExit(f"Not a directory: {folder}")

    print(f"Test folder: {folder}")
    paths = _discover_paths(folder, args.name, args.slot_minutes)
    print(f"  EP analysis dir : {paths['ep_dir']}")
    print(f"  FluxIT store        : {paths['fluxit_store']}")

    # Resolve EP files
    ep_txt = _latest(paths["ep_dir"], "*spectral_assessment*.txt")
    if ep_txt is None:
        raise SystemExit(f"No EP spectral_assessment txt in {paths['ep_dir']}")
    ep_co2_csv = _latest(paths["ep_dir"], "*passive_gases_ensemble_spectra*.csv")
    ep_h2o_csv = _latest(paths["ep_dir"], "*h2o_ensemble_spectra*.csv")
    paths["ep_txt"] = ep_txt
    if ep_co2_csv:
        paths["ep_co2_csv"] = ep_co2_csv
    if ep_h2o_csv:
        paths["ep_h2o_csv"] = ep_h2o_csv

    # Resolve FluxIT files
    fluxit_json = paths["fluxit_assess_dir"] / "spectral_assessment.json"
    fluxit_ens_pq = paths["fluxit_assess_dir"] / "ensemble_spectra.parquet"
    if not fluxit_json.is_file():
        raise SystemExit(f"FluxIT spectral_assessment.json not found: {fluxit_json}")

    print(f"  EP txt          : {ep_txt.name}")
    if ep_co2_csv: print(f"  EP CO2 ens      : {ep_co2_csv.name}")
    if ep_h2o_csv: print(f"  EP H2O ens      : {ep_h2o_csv.name}")
    print(f"  FluxIT json         : {fluxit_json.name}")
    print(f"  FluxIT ensembles    : {fluxit_ens_pq.name}"
          f"{' (missing)' if not fluxit_ens_pq.is_file() else ''}")

    # Load
    print("\nLoading inputs...")
    ep_assess = _parse_ep_assessment_txt(ep_txt)
    ep_co2_df, n_ep_co2 = (None, 0)
    if ep_co2_csv:
        ep_co2_df, n_ep_co2 = _read_ep_passive_ensemble(ep_co2_csv)
    ep_h2o_df, ep_n_per_class, ep_block_cols = (None, {}, {})
    if ep_h2o_csv:
        ep_h2o_df, ep_n_per_class, ep_block_cols = _read_ep_h2o_ensemble(ep_h2o_csv)

    fluxit_doc = _read_fluxit_assessment(fluxit_json)
    fluxit_ens: dict[str, dict[Any, dict]] = {}
    if fluxit_ens_pq.is_file():
        fluxit_ens = _read_fluxit_ensemble_spectra(fluxit_ens_pq)

    fluxit_co2_ens = None
    fluxit_h2o_ens = None
    if "co2" in fluxit_ens:
        # Single class: pick whichever key exists
        first = sorted(fluxit_ens["co2"].keys(), key=str)[0]
        fluxit_co2_ens = fluxit_ens["co2"][first]
    if "h2o" in fluxit_ens:
        fluxit_h2o_ens = fluxit_ens["h2o"]

    fluxit_h2o_tf_raw = (fluxit_doc.get("tf_params", {}) or {}).get("h2o", {}) or {}
    fluxit_h2o_tf: dict[int, dict] = {}
    for k, v in fluxit_h2o_tf_raw.items():
        try:
            fluxit_h2o_tf[int(k)] = v
        except (TypeError, ValueError):
            pass

    fluxit_n_per_class = {rh: ens["n_slots"] for rh, ens in (fluxit_h2o_ens or {}).items()}

    fluxit_co2_tf_dict = (fluxit_doc.get("tf_params", {}) or {}).get("co2", {}) or {}
    fluxit_co2_tf = (fluxit_co2_tf_dict.get("0")
                 or (next(iter(fluxit_co2_tf_dict.values())) if fluxit_co2_tf_dict else None))

    # Output dir
    out_dir = folder / "out_compare" / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput dir: {out_dir}")

    fr_co2 = _gas_fit_range(fluxit_doc, "co2")
    fr_h2o = _gas_fit_range(fluxit_doc, "h2o")

    # Build plot figures (no I/O yet)
    co2_fig: Figure | None = None
    if ep_co2_df is not None or fluxit_co2_ens is not None:
        co2_fig = _plot_co2(
            ep_df=ep_co2_df if ep_co2_df is not None else pd.DataFrame(
                {"nat_freq": [], "avrg_sp(T)": [], "avrg_sp(co2)": []}
            ),
            n_ep=n_ep_co2,
            ep_co2=ep_assess.get("co2"),
            fluxit_co2_ens=fluxit_co2_ens,
            fluxit_co2_tf=fluxit_co2_tf,
            fit_range=fr_co2,
        )

    h2o_fig: Figure | None = None
    if ep_h2o_df is not None or fluxit_h2o_ens is not None:
        h2o_fig = _plot_h2o(
            ep_df=ep_h2o_df if ep_h2o_df is not None else pd.DataFrame({"nat_freq": []}),
            ep_n_per_class=ep_n_per_class,
            ep_block_cols=ep_block_cols,
            ep_h2o_classes=ep_assess.get("h2o_classes", {}) or {},
            fluxit_h2o_ens=fluxit_h2o_ens,
            fluxit_h2o_tf=fluxit_h2o_tf,
            fit_range=fr_h2o,
        )

    fc_fig: Figure = _plot_fc_vs_rh(
        ep_h2o_classes=ep_assess.get("h2o_classes", {}) or {},
        fluxit_h2o_tf=fluxit_h2o_tf,
        ep_fc_model=ep_assess.get("h2o_fc_model"),
        fluxit_fc_model=fluxit_doc.get("h2o_fc_model"),
    )

    # Save standalone PNGs
    for fig, name in [(co2_fig, "co2_assessment.png"),
                      (h2o_fig, "h2o_assessment.png"),
                      (fc_fig,  "fc_vs_rh.png")]:
        if fig is None:
            continue
        out_path = out_dir / name
        fig.savefig(out_path, dpi=140, bbox_inches="tight")
        print(f"  Wrote {out_path.relative_to(folder)}")

    # Build numerical sections (used by both REPORT.txt and REPORT.pdf)
    sections = _build_text_report(
        folder=folder, paths=paths,
        ep_assess=ep_assess, ep_n_per_class=ep_n_per_class,
        fluxit_doc=fluxit_doc, fluxit_n_per_class=fluxit_n_per_class,
        fit_range_co2=fr_co2, fit_range_h2o=fr_h2o,
    )

    txt_path = out_dir / "REPORT.txt"
    _write_text_report(sections, txt_path)
    print(f"  Wrote {txt_path.relative_to(folder)}")

    csv_path = out_dir / "tf_params.csv"
    _write_csv_table(
        ep_assess=ep_assess, ep_n_per_class=ep_n_per_class,
        fluxit_doc=fluxit_doc, fluxit_n_per_class=fluxit_n_per_class,
        out_path=csv_path,
    )
    print(f"  Wrote {csv_path.relative_to(folder)}")

    # Multi-page REPORT.pdf — one canonical artifact bundling tables + plots.
    # Sections: 0=header 1=fluxit_config 2=co2 3=h2o_classes 4=fc_rh 5=ibrom
    pdf_path = out_dir / "REPORT.pdf"
    pdf_pages: list[tuple[str, Any]] = [
        # Page 1: header + FluxIT config + Ibrom CF (compact summary cover)
        ("text", sections[0] + [""] + sections[1] + [""] + sections[5]),
        # Page 2: CO2 fits table
        ("text", sections[2]),
        # Page 3: CO2 plot
        ("figure", co2_fig),
        # Page 4: H2O per-class table
        ("text", sections[3]),
        # Page 5: H2O ensemble plot (tall N×3 grid)
        ("figure", h2o_fig),
        # Page 6: H2O fc(RH) parametric model — text
        ("text", sections[4]),
        # Page 7: fc(RH) plot
        ("figure", fc_fig),
    ]
    _save_pdf_report(pdf_path, pdf_pages)
    print(f"  Wrote {pdf_path.relative_to(folder)}")

    # Echo the report text to stdout for convenience
    print("\n" + txt_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
