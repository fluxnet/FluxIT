"""QC test battery for raw EC data.

Tests are organised by computation unit (matching RFlux's source
layout) and grouped by Vitale et al. 2020 Table 1 source-of-error categories
within each module:

    per_variable.py — IPT statistics applied to each measured variable:
        Source 3 (Aberrant structural changes):  hf, hd, kid
        qcStat informational extras:             skew, kurt, kid0, al1, ddi, dip

    per_flux.py     — Statistics over W-scalar flux pairs:
        Source 1 (EC malfunction):               fmr, lgd
        Source 2 (Low signal resolution):        lsr
        Source 5 (Non-stationarity):             m98
        qcStat informational extras:             n0, cov_ws

    itc.py          — Source 4 (Poorly developed turbulence): itc
                      Foken-Wichura 1996; not in RFlux qcStat.

    sa_diag.py      — Slot-level: count of SA_DIAG == 0.

Each function exposes the standard pipeline signature
``(cfg, md, d, res) -> (cfg, md, d, res)`` and writes its result(s)
to ``res.raw["qc.<test>.<key>"]``. Threshold evaluation is a separate
concern.

Adding a new test = drop a function in the right module + add a row
in `REGISTRY` below. Removing a test = drop the entry from cfg
``raw.run_qc_tests.tests``.

Each registry entry is ``(callable, phase)`` where ``phase`` is one of:

    "pre_interp"    Run before ``interpolate_gaps``: tests whose inputs
                    require the original NaN structure of the slot
                    (gap-counting, frozen-signal detection, low-signal-
                    resolution detection on un-interpolated values).
    "post_timelag"  Run after ``compensate_timelag``: tests whose inputs
                    are physically meaningful only after rotation,
                    detrending, and time-lag alignment (covariance
                    stationarity, ITC, IPT statistics on fluctuations).

The driver in ``run_qc_tests.py`` is invoked twice per slot, once per
phase, and dispatches only the tests assigned to the current phase.
"""
from __future__ import annotations

from typing import Callable

from . import per_variable, per_flux, itc as _itc, sa_diag as _sa_diag, foken as _foken


REGISTRY: dict[str, tuple[Callable, str]] = {
    # Per-flux — Source 1 (need NaN structure)
    "fmr":     (per_flux.fmr,     "pre_interp"),
    "lgd":     (per_flux.lgd,     "pre_interp"),
    # Per-flux — Source 2 (sensitive to interpolation-induced linear runs)
    "lsr":     (per_flux.lsr,     "pre_interp"),
    # Per-flux qcStat extra — frozen-signal detection
    "n0":      (per_flux.n0,      "pre_interp"),
    # Per-variable — Source 3 (high-pass filtered; flux-relevant signal)
    "hf":      (per_variable.hf,  "post_timelag"),
    "hd":      (per_variable.hd,  "post_timelag"),
    "kid":     (per_variable.kid, "post_timelag"),
    # Source 4 — ITC on rotated, detrended fluctuations
    "itc":     (_itc.run,         "post_timelag"),
    # Per-flux — Source 5 — stationarity on time-lag-aligned cov(w, scalar)
    "m98":     (per_flux.m98,     "post_timelag"),
    # Per-flux qcStat extra — covariance recomputed (post-timelag)
    "cov_ws":  (per_flux.cov_ws,  "post_timelag"),
    # EP-compatible Foken & Wichura 1996 stationarity — used for SSITC mapping
    "foken":   (_foken.run,       "post_timelag"),
    # Per-variable qcStat extras (moments / autocorrelation on fluctuations)
    "skew":    (per_variable.skew, "post_timelag"),
    "kurt":    (per_variable.kurt, "post_timelag"),
    "kid0":    (per_variable.kid0, "post_timelag"),
    "al1":     (per_variable.al1,  "post_timelag"),
    "ddi":     (per_variable.ddi,  "post_timelag"),
    "dip":     (per_variable.dip,  "post_timelag"),
    # Slot-level qcStat extra — independent of data interpolation
    "sa_diag": (_sa_diag.run,      "post_timelag"),
}

PHASES: tuple[str, ...] = ("pre_interp", "post_timelag")


# Default = full Vitale et al. 2020 + RFlux qcStat parity + Foken (for SSITC).
DEFAULT_TESTS: list[str] = [
    "fmr", "lgd",
    "lsr",
    "hf", "hd", "kid",
    "itc",
    "m98",
    "foken",
    "skew", "kurt", "kid0", "al1", "ddi", "dip",
    "n0", "cov_ws",
    "sa_diag",
]
