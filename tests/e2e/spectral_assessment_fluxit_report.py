"""Generate a FluxIT-only spectral-assessment report (no EP comparison).

Reads from a FluxIT store, the station's assessment by period and name:
  <store>/ec/assessment/<seconds>/<name>/spectral_assessment.json  (per-(gas, class) TF params,
                                                   fc(RH) parametric model,
                                                   Ibrom CF model, config)
  <store>/ec/assessment/<seconds>/<name>/ensemble_spectra.parquet  (per-(gas, class) ensemble
                                                   averages used by the fits)

Writes to <store>/ec/assessment/<seconds>/<name>/ (alongside the data):
  REPORT.pdf              — multi-page bundle: tables + plots
  REPORT.txt              — plain-text version of the same content
  tf_params.csv           — machine-readable per-(gas, class) table
  co2_assessment.png      — 3-panel CO2 (spectra | ratio + fit | IIR TF)
  h2o_assessment.png      — N×3 grid, one row per H2O RH class
  fc_vs_rh.png            — H2O fc(RH) parametric model + per-class points

Usage:
  python tests/e2e/spectral_assessment_fluxit_report.py <store_dir>
  python tests/e2e/spectral_assessment_fluxit_report.py <test_folder>

If a test folder is passed (e.g. C:/.../e2e/fr-fon), the script auto-locates
a single ``*.fluxit`` store inside it.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure


# ─────────────────────────────────────────────────────────────────────────────
# I/O
# ─────────────────────────────────────────────────────────────────────────────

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


def _assessment_dir(store: Path, slot_seconds: int, name: str) -> Path:
    """The station's assessment ``name`` at the period, in the store
    (``ec/assessment/<seconds>/<name>/``, DESIGN.md D23)."""
    from fluxit.store import Store
    return Store(store).named_assessment_dir(slot_seconds, name)


def _resolve_store(target: Path) -> Path:
    """Accept either a *.fluxit store directly, or a test folder containing one."""
    target = target.resolve()
    if target.is_dir() and (target / "ec" / "assessment").is_dir():
        return target
    # Test folder layout: look for a single *.fluxit
    candidates = [p for p in target.iterdir() if p.is_dir() and p.suffix == ".fluxit"]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise SystemExit(
            f"Multiple *.fluxit stores in {target}; pass the specific one explicitly."
        )
    raise SystemExit(f"No FluxIT store found in or at {target}.")


def _load_fluxit(assess_dir: Path) -> tuple[dict, pd.DataFrame]:
    """Load the FluxIT assessment JSON (raw dict) and ensemble parquet."""
    import json
    json_path = assess_dir / "spectral_assessment.json"
    if not json_path.exists():
        raise SystemExit(f"Missing assessment JSON: {json_path}")
    with json_path.open("r", encoding="utf-8") as f:
        doc = json.load(f)
    parq = assess_dir / "ensemble_spectra.parquet"
    if parq.exists():
        ens = pd.read_parquet(parq)
    else:
        ens = pd.DataFrame()
    return doc, ens


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

def _draw_iir_fit(
    ax: plt.Axes,
    f_grid: np.ndarray,
    Fn: float,
    fc: float,
    b: float | None,
    f_bins: np.ndarray | None,
    ref_spec: np.ndarray | None,
    color: str = "C1",
    label_signal: str | None = None,
    label_full: str | None = None,
) -> None:
    """Plot Fn·H²(f) (signal) and (when b set) the full Fn·H²+f·b/ref fit."""
    H2 = 1.0 / (1.0 + (f_grid / fc) ** 2)
    if b is None or not np.isfinite(b) or b == 0.0 or f_bins is None or ref_spec is None:
        ax.loglog(f_grid, Fn * H2, color + "-", lw=1.5, label=label_signal or label_full)
        return
    # Signal-only as faint dashed reference
    ax.loglog(f_grid, Fn * H2, color + "--", lw=1.0, alpha=0.5,
              label=label_signal or f"signal Fn·H² (fc={fc:.3g})")
    # Full 3-term fit at binned frequencies (where ref is sampled)
    f_bins = np.asarray(f_bins, dtype=float)
    ref_spec = np.asarray(ref_spec, dtype=float)
    msk = (f_bins > 0) & np.isfinite(ref_spec) & (ref_spec > 0)
    if msk.any():
        H2_b = 1.0 / (1.0 + (f_bins[msk] / fc) ** 2)
        full_ratio = Fn * H2_b + f_bins[msk] * b / ref_spec[msk]
        ax.loglog(f_bins[msk], np.maximum(full_ratio, 1e-12),
                  color + "-", lw=1.5,
                  label=label_full or f"fit Fn={Fn:.3f} fc={fc:.3g} b={b:.2g}")


def _ens_for(ens: pd.DataFrame, gas: str, cls: str | int) -> dict | None:
    """Return the ensemble row as a dict for the (gas, class), or None."""
    if ens.empty:
        return None
    sub = ens[(ens["gas"] == gas) & (ens["class"].astype(str) == str(cls))]
    if sub.empty:
        return None
    row = sub.iloc[0]
    return {
        "f_bins": np.asarray(row.get("f_bins"), dtype=float),
        "gas_spec": np.asarray(row.get("gas_spec"), dtype=float),
        "ref_spec": np.asarray(row.get("ref_spec"), dtype=float),
        "n_slots": int(row.get("n_slots", 0)),
        "fc": float(row.get("fc", float("nan"))),
        "Fn": float(row.get("Fn", float("nan"))),
        "b": (float(row["b"]) if "b" in row.index and pd.notna(row.get("b")) else None),
    }


def _plot_co2(ens: pd.DataFrame, doc: dict, fit_range: tuple[float, float]) -> Figure | None:
    co2_tf = (doc.get("tf_params", {}) or {}).get("co2", {}) or {}
    if not co2_tf:
        return None
    cls_key = next(iter(co2_tf))
    tf = co2_tf[cls_key]
    block = _ens_for(ens, "co2", cls_key)
    if block is None:
        return None
    f_lo, f_hi = fit_range
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    f_grid = np.geomspace(1e-3, 10.0, 300)

    # A — spectra
    ax = axes[0]
    cf, cT, cG = block["f_bins"], block["ref_spec"], block["gas_spec"]
    m = (cf > 0) & np.isfinite(cT) & np.isfinite(cG)
    ax.loglog(cf[m], cT[m], "C1-", lw=1.2, label=r"FluxIT $fS_T/\sigma^2$")
    ax.loglog(cf[m], cG[m], "C1--", lw=1.2, label=r"FluxIT $fS_{CO_2}/\sigma^2$")
    ax.axvspan(f_lo, f_hi, color="grey", alpha=0.10, label="fit band")
    ax.set_xlim(1e-3, 10); ax.set_xlabel("f [Hz]")
    ax.set_ylabel(r"$f \cdot S(f)/\sigma^2$")
    ax.set_title("A — CO2 ensemble spectra"); ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, which="both", alpha=0.3)

    # B — ratio + fit
    ax = axes[1]
    mB = m & (cT > 0)
    ax.loglog(cf[mB], cG[mB] / cT[mB], "C1s", ms=3, alpha=0.6, label="ratio CO2/T")
    _draw_iir_fit(ax, f_grid, tf["Fn"], tf["fc"], tf.get("b"),
                   block["f_bins"], block["ref_spec"], color="C1",
                   label_full=f"fit Fn={tf['Fn']:.3f} fc={tf['fc']:.3g}"
                              + (f" b={tf['b']:.2g}" if tf.get("b") else ""))
    ax.axvspan(f_lo, f_hi, color="grey", alpha=0.10)
    ax.set_xlim(1e-3, 10); ax.set_xlabel("f [Hz]"); ax.set_ylabel(r"$S_{CO_2}/S_T$")
    ax.set_title("B — ratio + fit"); ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, which="both", alpha=0.3)

    # C — IIR TF
    ax = axes[2]
    H2 = 1.0 / (1.0 + (f_grid / tf["fc"]) ** 2)
    ax.semilogx(f_grid, H2, "C1-", lw=2, label=f"fc={tf['fc']:.3g}")
    ax.axvspan(f_lo, f_hi, color="grey", alpha=0.10, label="fit band")
    ax.axhline(1.0, color="k", lw=0.5, ls=":")
    ax.set_xlim(1e-3, 10); ax.set_ylim(0, 1.05); ax.set_xlabel("f [Hz]")
    ax.set_ylabel(r"$H^2(f)$"); ax.set_title("C — fitted IIR TF")
    ax.legend(fontsize=8, loc="lower left"); ax.grid(True, which="both", alpha=0.3)

    fig.suptitle("CO2 spectral assessment (FluxIT)", y=1.02)
    fig.tight_layout()
    return fig


def _plot_h2o(ens: pd.DataFrame, doc: dict, fit_range: tuple[float, float]) -> Figure | None:
    h2o_tf = (doc.get("tf_params", {}) or {}).get("h2o", {}) or {}
    if not h2o_tf:
        return None
    rh_classes = sorted(int(k) for k in h2o_tf.keys() if str(k).isdigit())
    if not rh_classes:
        return None
    f_lo, f_hi = fit_range
    n = len(rh_classes)
    fig, axes = plt.subplots(n, 3, figsize=(16, 3.4 * n), squeeze=False)
    f_grid = np.geomspace(1e-3, 10.0, 300)

    for i, cls in enumerate(rh_classes):
        tf = h2o_tf[str(cls)]
        block = _ens_for(ens, "h2o", cls)
        ax = axes[i, 0]
        if block is not None:
            cf, cT, cG = block["f_bins"], block["ref_spec"], block["gas_spec"]
            m = (cf > 0) & np.isfinite(cT) & np.isfinite(cG)
            ax.loglog(cf[m], cT[m], "C1-", lw=1.2, label=r"$fS_T/\sigma^2$")
            ax.loglog(cf[m], cG[m], "C1--", lw=1.2, label=r"$fS_{H_2O}/\sigma^2$")
        ax.axvspan(f_lo, f_hi, color="grey", alpha=0.10)
        ax.set_xlim(1e-3, 10); ax.set_xlabel("f [Hz]")
        ax.set_ylabel(r"$f \cdot S(f)/\sigma^2$")
        n_slots = block["n_slots"] if block else 0
        ax.set_title(f"RH ~ {cls-5}-{cls+5}%   (n={n_slots})", fontsize=10)
        if i == 0: ax.legend(fontsize=7, loc="lower left")
        ax.grid(True, which="both", alpha=0.3)

        # B — ratio + fit
        ax = axes[i, 1]
        if block is not None:
            cf = block["f_bins"]; cT = block["ref_spec"]; cG = block["gas_spec"]
            mB = (cf > 0) & np.isfinite(cT) & np.isfinite(cG) & (cT > 0)
            ax.loglog(cf[mB], cG[mB] / cT[mB], "C1s", ms=2.5, alpha=0.5, label="ratio")
        fmax_eff = tf.get("fmax_eff")
        if fmax_eff is not None and np.isfinite(fmax_eff):
            ax.axvline(fmax_eff, color="C1", lw=1.0, ls=":", alpha=0.7,
                       label=f"fmax_eff={fmax_eff:.3g}")
        _draw_iir_fit(ax, f_grid, tf["Fn"], tf["fc"], tf.get("b"),
                       block["f_bins"] if block else None,
                       block["ref_spec"] if block else None,
                       color="C1",
                       label_full=f"fit Fn={tf['Fn']:.3f} fc={tf['fc']:.3g}"
                                  + (f" b={tf['b']:.2g}" if tf.get("b") else ""))
        ax.axvspan(f_lo, f_hi, color="grey", alpha=0.10)
        ax.set_xlim(1e-3, 10); ax.set_xlabel("f [Hz]")
        ax.set_ylabel(r"$S_{H_2O}/S_T$")
        ax.set_title(f"RH ~ {cls-5}-{cls+5}%  ratio + fit", fontsize=10)
        ax.legend(fontsize=7, loc="lower left"); ax.grid(True, which="both", alpha=0.3)

        # C — IIR TF
        ax = axes[i, 2]
        H2 = 1.0 / (1.0 + (f_grid / tf["fc"]) ** 2)
        ax.semilogx(f_grid, H2, "C1-", lw=2, label=f"fc={tf['fc']:.3g}")
        ax.axvspan(f_lo, f_hi, color="grey", alpha=0.10, label="fit band")
        ax.axhline(1.0, color="k", lw=0.5, ls=":")
        ax.set_xlim(1e-3, 10); ax.set_ylim(0, 1.05); ax.set_xlabel("f [Hz]")
        ax.set_ylabel(r"$H^2(f)$"); ax.set_title(f"RH ~ {cls-5}-{cls+5}%  IIR TF", fontsize=10)
        ax.legend(fontsize=7, loc="lower left"); ax.grid(True, which="both", alpha=0.3)

    fig.suptitle("H2O ensemble spectra and IIR fits per RH class (FluxIT)", y=1.00)
    fig.tight_layout()
    return fig


def _plot_fc_rh(doc: dict) -> Figure | None:
    h2o_tf = (doc.get("tf_params", {}) or {}).get("h2o", {}) or {}
    fc_model = doc.get("h2o_fc_model")
    if not h2o_tf and not fc_model:
        return None
    rh_classes = sorted(int(k) for k in h2o_tf.keys() if str(k).isdigit())
    fig, ax = plt.subplots(figsize=(8, 5.5))
    if rh_classes:
        rh_arr = np.array(rh_classes, dtype=float)
        fc_arr = np.array([h2o_tf[str(int(r))]["fc"] for r in rh_arr])
        ax.semilogy(rh_arr, fc_arr, "C1s", ms=8, label="per-class fc")
    if fc_model is not None:
        A = fc_model["A"] if isinstance(fc_model, dict) else fc_model[0]
        B = fc_model["B"] if isinstance(fc_model, dict) else fc_model[1]
        C = fc_model["C"] if isinstance(fc_model, dict) else fc_model[2]
        rh_grid = np.linspace(5, 95, 91)
        fc_grid = np.exp(A * rh_grid ** 2 + B * rh_grid + C)
        ax.semilogy(rh_grid, fc_grid, "C1--", lw=1.5,
                    label=f"model  fc=exp({A:.4g}·RH²+{B:.4g}·RH+{C:.4g})")
    ax.set_xlim(0, 100); ax.set_xlabel("Relative humidity [%]")
    ax.set_ylabel("H2O cut-off frequency  fc  [Hz]")
    ax.set_title("H2O fc(RH) parametric model (FluxIT)")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=10)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Text report
# ─────────────────────────────────────────────────────────────────────────────

def _format_report(doc: dict, ens: pd.DataFrame, store: Path) -> tuple[str, list[dict]]:
    cfg = doc.get("config", {}) or {}
    fr = (cfg.get("default_fit_range") or [0.005, 2.0])
    fr_t = (float(fr[0]), float(fr[1]))
    rh_bins = cfg.get("rh_bins", [10, 20, 30, 40, 50, 60, 70, 80, 90])

    lines = []
    lines.append("=" * 80)
    lines.append("Spectral assessment report — FluxIT")
    lines.append("=" * 80)
    lines.append(f"Store        : {store}")
    lines.append(f"Generated    : {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    lines.append("Assessment configuration")
    lines.append("-" * 80)
    for label, key in [
        ("classification mode", "classification_mode"),
        ("TF source",           "tf_source"),
        ("fitting method",      "fitting_method"),
        ("ensemble averaging",  "ensemble_method"),
        ("noise method",        "hf_noise_method"),
        ("HF noise fmin",       "hfn_fmin"),
        ("min samples per class","min_samples_per_class"),
    ]:
        if key in cfg:
            lines.append(f"  {label:<22}: {cfg[key]}")
    lines.append(f"  {'fit range (default)':<22}: {fr_t}")
    fr_overrides = cfg.get("fit_range") or {}
    for gas, rng in fr_overrides.items():
        lines.append(f"  {'fit range [' + gas + ']':<22}: {tuple(rng)}")
    lines.append(f"  {'RH bins':<22}: {rh_bins}")
    lines.append("")

    # CO2 fit
    co2_tf = (doc.get("tf_params", {}) or {}).get("co2", {}) or {}
    if co2_tf:
        lines.append("CO2 IIR transfer function fit")
        lines.append("-" * 80)
        for cls_key, tf in co2_tf.items():
            n = 0
            sub = ens[(ens["gas"] == "co2") & (ens["class"].astype(str) == str(cls_key))]
            if not sub.empty: n = int(sub.iloc[0].get("n_slots", 0))
            b_str = f"{tf.get('b'):.4g}" if tf.get("b") is not None else "-"
            lines.append(
                f"  class={cls_key!s:<8}  n={n:<6d}  Fn={tf['Fn']:.4f}  "
                f"fc={tf['fc']:.4f} Hz  b={b_str}  noise_method={tf.get('noise_method','-')}"
            )
        lines.append("")

    # H2O per-class fits
    h2o_tf = (doc.get("tf_params", {}) or {}).get("h2o", {}) or {}
    rows: list[dict] = []
    if h2o_tf:
        lines.append("H2O IIR transfer function fits per RH class")
        lines.append("-" * 80)
        lines.append(f"  {'RH%':>5s}  {'n':>6s}  {'Fn':>9s}  {'fc[Hz]':>9s}  {'b':>10s}")
        lines.append("  " + "-" * 50)
        rh_keys = sorted(int(k) for k in h2o_tf.keys() if str(k).isdigit())
        for rh in rh_keys:
            tf = h2o_tf[str(rh)]
            sub = ens[(ens["gas"] == "h2o") & (ens["class"].astype(str) == str(rh))]
            n = int(sub.iloc[0].get("n_slots", 0)) if not sub.empty else 0
            b_str = f"{tf.get('b'):.4g}" if tf.get("b") is not None else "-"
            lines.append(f"  {rh:>5d}  {n:>6d}  {tf['Fn']:>9.4f}  "
                         f"{tf['fc']:>9.4f}  {b_str:>10}")
            rows.append({"gas":"h2o","class":rh,"n_slots":n,
                         "Fn":tf['Fn'],"fc":tf['fc'],"b":tf.get('b'),
                         "noise_method":tf.get('noise_method')})
        lines.append("")

    # fc(RH) parametric
    fc_model = doc.get("h2o_fc_model")
    if fc_model is not None:
        if isinstance(fc_model, dict):
            A, B, C = fc_model["A"], fc_model["B"], fc_model["C"]
        else:
            A, B, C = fc_model[0], fc_model[1], fc_model[2]
        lines.append("H2O fc(RH) parametric model")
        lines.append("-" * 80)
        lines.append(f"  fc = exp(A·RH² + B·RH + C),  RH in percent")
        lines.append(f"    A = {A:.6g}    B = {B:.6g}    C = {C:.6g}")
        lines.append("  Predicted fc at common RH grid:")
        lines.append(f"  {'RH%':>5s}  {'fc [Hz]':>12s}")
        for rh in [10, 20, 30, 40, 50, 60, 70, 80, 90]:
            lines.append(f"  {rh:>5d}  {np.exp(A * rh ** 2 + B * rh + C):>12.4g}")
        lines.append("")

    # Ibrom CF model
    for label, key in [("Ibrom unstable", "ibrom_unstable"),
                       ("Ibrom stable",   "ibrom_stable")]:
        cf = doc.get(key)
        if cf:
            lines.append(f"{label} CF model:  CF = c1·U / (c2 + fc) + 1")
            lines.append("-" * 80)
            lines.append(f"  c1 = {cf.get('c1'):.6g}    c2 = {cf.get('c2'):.6g}")
            lines.append("")

    lines.append("=" * 80)
    lines.append("End of report")
    lines.append("=" * 80)
    return "\n".join(lines), rows


def _write_tf_params_csv(rows: list[dict], path: Path) -> None:
    if not rows: return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path,
                        help="Path to a FluxIT store (*.fluxit/) or a test folder")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output directory for the report "
                             "(default: the assessment's <store>/ec/assessment/<seconds>/<name>/)")
    parser.add_argument("--name", default="default",
                        help="The station's assessment to read (default: 'default', the "
                             "one a pipeline that names none uses)")
    parser.add_argument("--slot-minutes", type=float, default=None,
                        help="The averaging period it was made at (default: the [time] "
                             "slot_minutes of the fluxit_project*.ini beside the store, "
                             "else 30)")
    args = parser.parse_args()

    store = _resolve_store(args.target)
    assess_dir = _assessment_dir(store, _slot_seconds(store.parent, args.slot_minutes),
                                 args.name)
    out_dir = args.out_dir if args.out_dir else assess_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    doc, ens = _load_fluxit(assess_dir)
    cfg = doc.get("config", {}) or {}
    fr = cfg.get("default_fit_range") or [0.005, 2.0]
    fr_t = (float(fr[0]), float(fr[1]))

    text, rows = _format_report(doc, ens, store)
    print(text)

    (out_dir / "REPORT.txt").write_text(text, encoding="utf-8")
    print(f"\nWrote {out_dir / 'REPORT.txt'}")

    _write_tf_params_csv(rows, out_dir / "tf_params.csv")

    co2_fig = _plot_co2(ens, doc, fr_t)
    if co2_fig is not None:
        co2_fig.savefig(out_dir / "co2_assessment.png", dpi=110, bbox_inches="tight")
    h2o_fig = _plot_h2o(ens, doc, fr_t)
    if h2o_fig is not None:
        h2o_fig.savefig(out_dir / "h2o_assessment.png", dpi=110, bbox_inches="tight")
    fc_fig = _plot_fc_rh(doc)
    if fc_fig is not None:
        fc_fig.savefig(out_dir / "fc_vs_rh.png", dpi=110, bbox_inches="tight")

    # Multi-page PDF
    pdf_path = out_dir / "REPORT.pdf"
    try:
        with PdfPages(pdf_path) as pdf:
            # Text page
            tfig = plt.figure(figsize=(8.5, 11))
            ax = tfig.add_subplot(111); ax.axis("off")
            ax.text(0, 1, text, family="monospace", fontsize=7,
                    va="top", ha="left", transform=ax.transAxes)
            pdf.savefig(tfig); plt.close(tfig)
            for fig in (co2_fig, h2o_fig, fc_fig):
                if fig is not None:
                    pdf.savefig(fig, bbox_inches="tight")
        print(f"Wrote {pdf_path}")
    except PermissionError:
        print(f"WARN: could not write {pdf_path} (likely open in another app)")

    for fig in (co2_fig, h2o_fig, fc_fig):
        if fig is not None: plt.close(fig)


if __name__ == "__main__":
    main()
