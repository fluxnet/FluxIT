"""Compare the quality flags FluxIT writes with EddyPro's, slot by slot.

    python tests/e2e/compare_flags.py <test_folder> [--ep <fluxnet csv>] [--fluxit <output csv>]

EddyPro's FLUXNET output always carries the nine-class results of the stationarity test
(``<FLUX>_SS_TEST``) and of the integral-turbulence test (``U/W/T_SONIC_ITC_TEST``), and
carries the combined 0/1/2 flags (``<FLUX>_SSITC_TEST``) only when the project ran with
``qc_meth = 1`` (Mauder and Foken 2004). FluxIT writes ``<FLUX>_SS_TEST`` classes,
``<FLUX>_FOKEN_STAT`` / ``<VAR>_ITC_STAT`` percentages and ``<FLUX>_SSITC_TEST`` flags.

For every column present on both sides the script reports the fraction of shared slots
with an identical value, the fraction within one class, and the confusion matrix. Where
EddyPro has no combined flag it composes one from its own classes with the same rule
FluxIT documents (both classes <= 2 -> 0, both <= 5 -> 1, else 2) so the flag logic can
still be compared; that composed column is labelled ``(composed)``.

Exit status is 0 always: this is a report, the judgement is the reader's.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2e_compare import load_ep_fluxnet
from e2e_compare import load_fluxit as load_fluxit_output

FLUXES = ["TAU", "H", "LE", "ET", "FC", "FH2O"]
# EddyPro pairs each flux's stationarity with one ITC series (qc_flags_subs.f90):
# momentum with the worse of u and w, every scalar flux with w.
EP_ITC_FOR = {"TAU": ("U", "W"), "H": ("W",), "LE": ("W",), "ET": ("W",), "FC": ("W",), "FH2O": ("W",)}
# EddyPro derives LE and ET from the H2O flux, so their stationarity is FH2O's.
EP_SS_FOR = {"TAU": "TAU", "H": "H", "LE": "FH2O", "ET": "FH2O", "FC": "FC", "FH2O": "FH2O"}
FLUXIT_ITC_NAME = {"U": "U_ITC_STAT", "W": "W_ITC_STAT", "T_SONIC": "T_ITC_STAT"}
CLASS_EDGES = [15, 30, 50, 75, 100, 250, 500, 1000]   # Foken et al. 2004, percent deviation


def pct_to_class(p: pd.Series) -> pd.Series:
    """Percent deviation -> class 1..9 (Foken 2004); NaN stays NaN."""
    out = pd.Series(np.nan, index=p.index)
    ok = p.notna()
    out[ok] = 1 + np.searchsorted(CLASS_EDGES, p[ok].values, side="left")
    return out


def compose_flag(ss_class: pd.Series, itc_class: pd.Series) -> pd.Series:
    """Mauder and Foken (2004) 0/1/2 from two 1..9 classes."""
    both = pd.concat([ss_class, itc_class], axis=1).max(axis=1)
    out = pd.Series(np.nan, index=ss_class.index)
    ok = ss_class.notna() & itc_class.notna()
    out[ok] = np.where(both[ok] <= 2, 0, np.where(both[ok] <= 5, 1, 2))
    return out


def agreement(a: pd.Series, b: pd.Series) -> dict:
    ok = a.notna() & b.notna()
    n = int(ok.sum())
    if n == 0:
        return {"n": 0}
    x, y = a[ok].astype(int), b[ok].astype(int)
    eq = float((x == y).mean())
    within1 = float(((x - y).abs() <= 1).mean())
    cm = pd.crosstab(x.rename("ep"), y.rename("fluxit"))
    return {"n": n, "equal": eq, "within1": within1, "cm": cm,
            "n_ep_only": int((a.notna() & b.isna()).sum()), "n_fluxit_only": int((a.isna() & b.notna()).sum())}


def report(ep: pd.DataFrame, fl: pd.DataFrame) -> list[str]:
    shared = ep.index.intersection(fl.index)
    ep, fl = ep.loc[shared], fl.loc[shared]
    lines = [f"shared slots: {len(shared)}  (EP {len(ep)}, FluxIT {len(fl)})", ""]

    def num(df, col):
        return pd.to_numeric(df[col], errors="coerce") if col in df.columns else None

    def add(title, a, b):
        if a is None or b is None:
            lines.append(f"{title:32} missing on {'EP' if a is None else 'FluxIT'}")
            return
        r = agreement(a, b)
        if r["n"] == 0:
            lines.append(f"{title:32} no slot with a value on both sides "
                         f"(EP-only {int(a.notna().sum())}, FluxIT-only {int(b.notna().sum())})")
            return
        lines.append(f"{title:32} n={r['n']:5d}  equal={100 * r['equal']:6.1f} %  within 1 class={100 * r['within1']:6.1f} %"
                     f"  (EP-only {r['n_ep_only']}, FluxIT-only {r['n_fluxit_only']})")
        cm = r["cm"]
        lines.append("    confusion (rows EP, columns FluxIT):")
        for row in cm.to_string().splitlines():
            lines.append("      " + row)

    lines.append("== stationarity classes (1..9) ==")
    for f in ["TAU", "H", "FC", "FH2O"]:
        add(f"{f}_SS_TEST", num(ep, f"{f}_SS_TEST"), num(fl, f"{f}_SS_TEST"))
    lines.append("")
    lines.append("== ITC classes (1..9): EP class vs FluxIT percentage binned ==")
    # EddyPro's U_ITC_TEST is already max(u, w) (qc_flags_subs.f90:66), the
    # class the momentum flag uses; FluxIT keeps the axes apart, so the U row
    # bins the worse of its U and W percentages.
    for v in ["U", "W", "T_SONIC"]:
        if v == "U":
            u, w = num(fl, FLUXIT_ITC_NAME["U"]), num(fl, FLUXIT_ITC_NAME["W"])
            b = pd.concat([u, w], axis=1).max(axis=1) if u is not None and w is not None else None
            label = "U_ITC_TEST (EP = max(u,w))"
        else:
            b = num(fl, FLUXIT_ITC_NAME[v])
            label = f"{v}_ITC_TEST"
        add(label, num(ep, f"{v}_ITC_TEST"), pct_to_class(b) if b is not None else None)
    lines.append("")
    lines.append("== combined SSITC flags (0/1/2) ==")
    for f in FLUXES:
        a = num(ep, f"{f}_SSITC_TEST")
        b = num(fl, f"{f}_SSITC_TEST")
        label = f"{f}_SSITC_TEST"
        if a is None or a.notna().sum() == 0:
            ss = num(ep, f"{EP_SS_FOR[f]}_SS_TEST")
            itcs = [num(ep, f"{v}_ITC_TEST") for v in EP_ITC_FOR[f]]
            if ss is not None and all(i is not None for i in itcs):
                a = compose_flag(ss, pd.concat(itcs, axis=1).max(axis=1))
                label += " (composed)"
        add(label, a, b)
    return lines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("test_folder", type=Path)
    p.add_argument("--ep", type=Path, default=None, help="EddyPro FLUXNET csv (default: out_eddypro/*fluxnet*.csv)")
    p.add_argument("--fluxit", type=Path, default=None, help="FluxIT output csv (default: newest out_fluxit/*output*.csv)")
    args = p.parse_args()
    ep = _load_ep(args.ep) if args.ep else load_ep_fluxnet(args.test_folder)
    fl = _load_fluxit(args.fluxit) if args.fluxit else load_fluxit_output(args.test_folder)
    print("\n".join(report(ep, fl)))


def _load_ep(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=["", "NaN", "-9999", "-9999.0"])
    df["_slot"] = df["TIMESTAMP_END"].astype(str)
    return df.set_index("_slot").sort_index()


def _load_fluxit(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=["", "NaN", "-9999", "-9999.0"], low_memory=False)
    df["_slot"] = df["ts_label"].str.replace("_", "", regex=False)
    return df.set_index("_slot").sort_index()


if __name__ == "__main__":
    main()
