"""Isolation test for EP_DIFFERENCES.md section 15 (open path: which sensible heat enters the
Webb term of the water flux, and which water flux enters the humidity correction of H).

    python tests/e2e/isolate_open_path_h2o.py <workspace> [<workspace> ...]

With the Webb correction on, EddyPro (``fluxes23_rp.f90``) corrects the sonic heat flux
with the RAW water flux (``Flux0%E``, van Dijk et al. 2004 eq. 3.53) and then recomputes the water
flux with that corrected H (Level 3); FluxIT computes the water flux once, with the raw H,
and corrects H with that WPL-corrected water flux (Kaimal & Gaynor 1991 form). This tool
rebuilds EddyPro's H, FH2O and LE from FluxIT's own uncorrected fluxes and thermodynamics
(``H_UNCORR``, ``FH2O_UNCORR``, ``TA_USED``, ``PA_USED``, ``H2O``, ``AIR_RHO_CP``,
``T_SONIC``, ``W_T_SONIC_COV``) and regresses EddyPro's published values on the rebuilt
ones: a slope of 1.0000 says the difference is the one named and nothing else. Only valid
for runs WITHOUT spectral correction (EddyPro's Level 1 = Level 0 then).
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2e_compare import load_fluxit
from isolate_dry_volume import load_ep_full_output, ols

R = 8.314462618        # J mol-1 K-1
M_W = 18.01528e-3      # kg mol-1 (FluxIT); EddyPro uses 18.02e-3 (section 16)
M_W_EP = 18.02e-3
M_D = 28.9645e-3       # kg mol-1
MU = M_D / M_W
ALPHA = 0.51


def wpl_on(ws: Path) -> bool:
    """EddyPro's wpl_meth of the workspace project (the Webb terms enter only when it is 1)."""
    for ep in sorted(ws.glob("*.eddypro")):
        for line in ep.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip().startswith("wpl_meth="):
                return line.strip().split("=", 1)[1].strip() == "1"
    return True


def rebuild(both: pd.DataFrame, wpl: bool = True) -> pd.DataFrame:
    g = lambda c: pd.to_numeric(both[c], errors="coerce").to_numpy(float)
    H1 = g("H_UNCORR_fl") if "H_UNCORR_fl" in both else g("H_UNCORR")
    E1_mol = g("FH2O_UNCORR") * 1e-3                       # mol m-2 s-1
    E1 = E1_mol * M_W                                      # kg m-2 s-1
    Ta = g("TA_USED") + 273.15
    P = g("PA_USED") * 1e3
    chi = g("H2O_fl") * 1e-3 if "H2O_fl" in both else g("H2O") * 1e-3   # mole fraction
    e = chi * P
    rho_w = e * M_W / (R * Ta)
    rho_d = (P - e) * M_D / (R * Ta)
    rho_a = rho_d + rho_w
    sigma = rho_w / rho_d
    Q = rho_w / rho_a
    rho_cp = g("AIR_RHO_CP")
    Ts = g("T_SONIC_fl") + 273.15 if "T_SONIC_fl" in both else g("T_SONIC") + 273.15
    cov_wts = g("W_T_SONIC_COV")
    lam = (3147.5 - 2.37 * Ta) * 1e3
    # EddyPro Level 2 H: van Dijk eq. 3.53 with the raw water flux
    H_ep = H1 - rho_cp * ALPHA * Ts * E1 / rho_a - rho_cp * ALPHA * Q * cov_wts
    # EddyPro Level 3 E: Webb with the corrected H (Level 3 = Level 2 without spectral
    # correction); with wpl_meth=0 the water flux stays at Level 1.
    E_ep = (1.0 + MU * sigma) * (E1 + H_ep * rho_w / (rho_cp * Ta)) if wpl else E1
    # The CO2 flux is not rebuilt: FluxIT's published FC is not FC_UNCORR plus the Webb terms
    # formed from its published means to better than 1 %, so the term is not the one to test.
    return pd.DataFrame({"H_rebuilt": H_ep, "FH2O_rebuilt": E_ep / M_W_EP * 1e3,
                         "LE_rebuilt": E_ep * lam}, index=both.index)


def main() -> None:
    print(f"{'workspace':30s} {'var':5s} {'n':>4s} {'slope EP~FluxIT':>15s} {'slope EP~rebuilt':>16s} {'icpt':>8s} {'r2':>8s}")
    for arg in sys.argv[1:]:
        ws = Path(arg)
        try:
            ep = load_ep_full_output(ws)
            fl = load_fluxit(ws)
        except SystemExit as e:   # a workspace without both outputs is reported, not fatal
            print(f"{ws.name:30s} skipped: {e}")
            continue
        both = ep.join(fl, how="inner", lsuffix="_ep", rsuffix="_fl")
        wpl = wpl_on(ws)
        rb = rebuild(both, wpl)
        for ep_col, fl_col in [("H", "H"), ("h2o_flux", "FH2O"), ("LE", "LE")]:
            e = pd.to_numeric(both.get(ep_col + "_ep", both.get(ep_col)), errors="coerce").to_numpy(float)
            f = pd.to_numeric(both.get(fl_col + "_fl", both.get(fl_col)), errors="coerce").to_numpy(float)
            r = rb[fl_col + "_rebuilt"].to_numpy(float)
            s0, _, _ = ols(f, e)
            s1, i1, r2 = ols(r, e)
            n = int(np.sum(np.isfinite(e) & np.isfinite(r)))
            print(f"{ws.name:30s} {fl_col:5s} {n:4d} {s0:15.5f} {s1:16.5f} {i1:8.4f} {r2:8.5f}"
                  + ("" if wpl else "   (wpl_meth=0)"))


if __name__ == "__main__":
    main()
