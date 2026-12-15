"""Caveat catalog for the EP→FluxIT converter.

Each caveat captures one EP setting (or group of settings) that cannot be
translated 1:1 into FluxIT. The catalog is the single source of truth for
both the comment block at the top of generated FluxIT files and the standalone
``<id>_CONVERSION_REPORT.md`` written alongside them.

Severity levels:

* ``info``   — the EP setting is informational only (e.g., creation date).
* ``warn``   — translated to a closest-equivalent FluxIT behaviour; expect
  some divergence; user may want to verify.
* ``manual`` — no FluxIT equivalent; the user must add or implement the
  behaviour themselves. The FluxIT file is still runnable (a sensible default
  was written), but the EP setting was *not* honoured.

A ``Caveat`` is created via :class:`CaveatLog.add` during conversion and
emitted by :func:`render_report` and :func:`render_inline_block`.

Every caveat carries a stable ``code`` from :data:`fluxit.notes.NOTE_CODES`
and a ``subject``, the metadata entity it is about, as the checks' findings
do: the GHG scrape hands them on as notes (:func:`fluxit.notes.note_from_caveat`).
"""
from __future__ import annotations

import dataclasses
import datetime
from typing import Iterable


@dataclasses.dataclass
class Caveat:
    severity: str           # "info" | "warn" | "manual"
    category: str           # e.g. "Despiking", "Spectral corrections"
    ep_keys: tuple[str, ...]   # EP key names involved
    ep_values: tuple[str, ...] # corresponding EP values, parallel to ep_keys
    summary: str            # one-line headline
    detail: str             # multi-line explanation, what was/wasn't done
    impact: str = ""        # optional: known qualitative impact
    code: str = ""          # stable slug, a key of fluxit.notes.NOTE_CODES
    subject: str = ""       # the metadata entity ("instrument.B", "vid.X@A",
    #                         "profile.<id>"); else the first EP key
    #: Raw-file columns the caveat is about: (1-based EddyPro column index,
    #: the name the .metadata gives it in col_<N>_variable).
    columns: tuple[tuple[int, str], ...] = ()


class CaveatLog:
    """Accumulates :class:`Caveat` records during conversion."""

    def __init__(self) -> None:
        self._items: list[Caveat] = []

    def add(self, severity: str, category: str, *,
            code: str,
            subject: str = "",
            columns: Iterable[tuple[int, str]] = (),
            ep_keys: Iterable[str] = (),
            ep_values: Iterable[str] = (),
            summary: str,
            detail: str = "",
            impact: str = "") -> None:
        ep_keys = tuple(ep_keys)
        self._items.append(Caveat(
            severity=severity,
            category=category,
            ep_keys=ep_keys,
            ep_values=tuple(str(v) for v in ep_values),
            summary=summary,
            detail=detail,
            impact=impact,
            code=code,
            subject=subject or (ep_keys[0] if ep_keys else ""),
            columns=tuple((int(i), str(n)) for i, n in columns),
        ))

    @property
    def items(self) -> list[Caveat]:
        return list(self._items)

    def __bool__(self) -> bool:
        return bool(self._items)

    def __len__(self) -> int:
        return len(self._items)


# ─────────────────────────────────────────────────────────────────────
# Standard caveat templates. Helpers keep call sites short.
# ─────────────────────────────────────────────────────────────────────
def note_planar_fit(log: CaveatLog, rot_meth: str) -> None:
    log.add(
        "info", "Tilt correction", code="planar-fit-refit",
        ep_keys=("rot_meth",),
        ep_values=(rot_meth,),
        summary="Planar fit translated; FluxIT fits its own planes from the store.",
        detail=(
            "EP rot_meth=3/4 maps to `correct_anemometer_tilt = planar_fit` / "
            "`planar_fit_no_bias`. FluxIT does not read EP's planar-fit file: it "
            "fits the planes itself from the reduction's run means (`fluxit assess "
            "planar-fit`), with EP's window, thresholds and sectors carried over. "
            "The plane can differ from EP's where the run selection differs."
        ),
        impact=(
            "Small differences in ROT_PITCH/ROT_ROLL and hence in TAU, u* are "
            "possible; parity against an EP planar-fit run is not yet verified."
        ),
    )


def warn_planar_fit_period_timezone(log: CaveatLog,
                                    settings: list[tuple[str, str]]) -> None:
    log.add(
        "warn", "Tilt correction", code="planar-fit-period-timezone",
        subject="correct_anemometer_tilt.planar_fit.start/end",
        ep_keys=tuple(k for k, _ in settings),
        ep_values=tuple(v for _, v in settings),
        summary="EP's planar-fit period is carried as written; FluxIT reads it as UTC.",
        detail=(
            "EddyPro compares pf_start/pf_end with the raw files' own timestamps, "
            "in whatever clock the files keep; FluxIT reads planar_fit.start/end as "
            "UTC. The project file does not say which clock the files keep, so the "
            "dates were not shifted. If the files are not in UTC, subtract their "
            "UTC offset ([Site] utc_offset) from both, or write them with the "
            "offset, e.g. `2017-09-01 06:00+01:00`."
        ),
        impact="With files in local time the fit window is shifted by the UTC "
               "offset: slots at its two ends enter or leave the fit.",
    )


def warn_timelag_optimization_period_timezone(log: CaveatLog,
                                              settings: list[tuple[str, str]]) -> None:
    log.add(
        "warn", "Time-lag compensation", code="timelag-optimization-period-timezone",
        subject="compensate_timelag.optimized.start/end",
        ep_keys=tuple(k for k, _ in settings),
        ep_values=tuple(v for _, v in settings),
        summary="EP's time-lag optimisation subperiod is carried as written; "
                "FluxIT reads it as UTC.",
        detail=(
            "EddyPro compares to_start/to_end with the raw files' own timestamps, "
            "in whatever clock the files keep; FluxIT compares "
            "compensate_timelag.optimized.start/end with the slots' UTC start times. "
            "The project file does not say which clock the files keep, so the "
            "dates were not shifted. If the files are not in UTC, subtract their "
            "UTC offset ([Site] utc_offset) from both."
        ),
        impact="With files in local time the optimisation window is shifted by the "
               "UTC offset: slots at its two ends enter or leave the lag statistics.",
    )


def warn_planar_fit_sectors(log: CaveatLog, widths: list[float]) -> None:
    log.add(
        "manual", "Tilt correction", code="planar-fit-sectors-unequal",
        ep_keys=("pf_sect_N_width",),
        ep_values=(",".join(f"{w:g}" for w in widths),),
        summary="EP planar-fit sectors are not equal width; FluxIT sectors are.",
        detail=(
            "FluxIT's planar fit splits the wind rose into n equal sectors from "
            "sector_offset_deg. EP's unequal sectors were not translated; the "
            "converter left n_sectors at its default (1)."
        ),
        impact="One plane for all directions instead of EP's per-sector planes.",
    )


def warn_burba(log: CaveatLog, bu_corr: str) -> None:
    log.add(
        "manual", "Open-path corrections", code="burba-unsupported",
        ep_keys=("bu_corr",),
        ep_values=(bu_corr,),
        summary="Burba surface-heating correction requested in EP; not implemented in FluxIT.",
        detail=(
            "EP applies the Burba et al. 2008 correction (`l_*` and `m_*` regression "
            "coefficients in the .eddypro file) to LI-7500-family open-path analyzer "
            "outputs to account for instrument surface heating. FluxIT does not currently "
            "implement Burba correction — the converter ignored the coefficients."
        ),
        impact=(
            "Expect bias on open-path LE (W/m^2) and FC (umol/m^2/s) during sunny daytime "
            "and clear-sky nighttime conditions on cold days. Closed/enclosed-path setups are "
            "unaffected."
        ),
    )


def warn_horst07(log: CaveatLog) -> None:
    log.add(
        "warn", "Spectral corrections", code="hf-method-horst",
        ep_keys=("hf_meth",),
        ep_values=("2",),
        summary="EP hf_meth=2 (Horst 1997) substituted with Moncrieff97 in FluxIT.",
        detail=(
            "FluxIT does not implement Horst 1997's analytical/in-situ correction. "
            "The converter wrote `correct_spectral_attenuations = moncrieff97` as the "
            "closest fully-analytical equivalent. The EP behaviour also requires a prior "
            "spectral assessment file, which FluxIT generates via in_situ if needed."
        ),
        impact=(
            "Expect small differences in HF spectral correction factors, larger for "
            "closed-path systems with significant tube attenuation."
        ),
    )


def warn_ibrom07(log: CaveatLog) -> None:
    log.add(
        "warn", "Spectral corrections", code="hf-method-ibrom",
        ep_keys=("hf_meth",),
        ep_values=("3",),
        summary="EP hf_meth=3 (Ibrom et al. 2007) substituted with in_situ in FluxIT.",
        detail=(
            "FluxIT does not implement Ibrom et al. 2007. The converter wrote "
            "`correct_spectral_attenuations = in_situ` as the closest fully-in-situ "
            "equivalent (both fit transfer functions to measured spectra)."
        ),
        impact=(
            "Method differs in detail (PSA vs CSA fitting, RH binning vs flux-class binning)."
        ),
    )


def warn_qc_battery(log: CaveatLog, qc_meth: str, tests_active: bool) -> None:
    detail = (
        "FluxIT uses the Vitale et al. 2020 / RFlux QC battery, which is not "
        "1:1 compatible with EP's Mauder04 / Foken03 flag schemes. The converter "
        "set `run_qc_tests = vitale20`. QC flag values in the output will not "
        "match EP's QC columns."
    )
    src = "qc_meth" if qc_meth in {"1", "2"} else "test_*"
    log.add(
        "warn", "QC tests", code="qc-battery",
        ep_keys=(src,),
        ep_values=(qc_meth if src == "qc_meth" else "1",),
        summary="EP QC tests are active; FluxIT uses a different QC battery.",
        detail=detail,
    )


def warn_drift_correction(log: CaveatLog, active_keys: list[str]) -> None:
    if not active_keys:
        return
    log.add(
        "manual", "Drift correction", code="drift-correction-unsupported",
        ep_keys=tuple(active_keys),
        ep_values=("various",),
        summary="EP drift-correction parameters set; not converted.",
        detail=(
            "EP drift_co2_*/drift_h2o_* settings calibrate IRGA span/zero drift over time. "
            "The converter ignored these fields. FluxIT's drift correction "
            "(raw.correct_concentration_drift = offset | fratini14) reads its "
            "calibration checks from the analyser's metadata: a calibration-check "
            "CSV named by [calibration.<HANDLE>] drift_anchors, interpolated by "
            "drift_model. Write that file from the EP dates and offsets by hand."
        ),
    )


def warn_aoa(log: CaveatLog) -> None:
    log.add(
        "manual", "Angle-of-attack filter", code="angle-of-attack-unsupported",
        ep_keys=("test_aa", "aa_min", "aa_max", "aa_lim"),
        ep_values=("1", "varies", "varies", "varies"),
        summary="EP angle-of-attack test requested; not implemented in FluxIT.",
        detail=(
            "FluxIT does not currently implement the Nakai/van der Molen angle-of-attack "
            "test. The QC battery (Vitale et al. 2020) covers most of the same failure modes via "
            "absolute limits and despiking."
        ),
    )


def warn_timelag_optimization_file(log: CaveatLog, to_mode: str, to_file: str) -> None:
    log.add(
        "warn", "Time-lag compensation", code="timelag-optimization-file-not-read",
        ep_keys=("to_mode", "to_file"),
        ep_values=(to_mode, to_file),
        summary="EP reads its time-lag optimisation from a file; FluxIT optimises "
                "from the store.",
        detail=(
            "EP tlag_meth=4 maps to `compensate_timelag = optimized`. With to_mode "
            "other than 1 EddyPro takes the lags and windows from its own "
            "optimisation file, which FluxIT does not read: `fluxit assess timelag` "
            "fits them from the reduction over the whole record, with FluxIT's "
            "default settings (RH classes 10 % wide, percentile windows)."
        ),
        impact="The windows and default lags differ from those in EP's file.",
    )


def warn_timelag_optimization_rh_classes(log: CaveatLog, nclass: str) -> None:
    log.add(
        "warn", "Time-lag compensation", code="timelag-optimization-rh-classes",
        ep_keys=("to_h2o_nclass",),
        ep_values=(nclass,),
        summary=f"EP's {nclass} RH classes are not FluxIT classes; FluxIT's default "
                "width (10 %) is kept.",
        detail=(
            "EddyPro splits RH into classes floor(100/n) % wide; FluxIT's "
            "`compensate_timelag.optimized.rh_class_width` must divide 100, and "
            f"100/{nclass} does not. Set the width by hand if 10 % is not wanted."
        ),
    )


def warn_timelag_optimization_plausibility_range(log: CaveatLog, pg_range: str) -> None:
    log.add(
        "warn", "Time-lag compensation", code="timelag-optimization-plausibility-range",
        ep_keys=("to_pg_range",),
        ep_values=(pg_range,),
        summary="EP's time-lag plausibility range (median ± k·MAD) has no FluxIT key; "
                "FluxIT uses percentiles.",
        detail=(
            f"EddyPro bounds each gas's search window at the median ± {pg_range} "
            "MAD/0.6745 of the lags it found (per side for H2O). FluxIT's window is "
            "the `low_pct`/`high_pct` percentiles (10/90), widened to "
            "`min_half_width_s` around the median; the converter left them at their "
            "defaults."
        ),
        impact="The search windows differ in width, so edge slots and their "
               "fallback lags can differ from EP's.",
    )


def warn_timelag_optimization_min_flux(log: CaveatLog,
                                       settings: list[tuple[str, str]]) -> None:
    log.add(
        "warn", "Time-lag compensation", code="timelag-optimization-min-flux",
        ep_keys=tuple(k for k, _ in settings),
        ep_values=tuple(v for _, v in settings),
        summary="EP's minimum fluxes for the time-lag optimisation have no FluxIT key.",
        detail=(
            "EddyPro optimises from the slots whose flux exceeds these thresholds. "
            "FluxIT's assessment uses every slot whose covariance peak was inside "
            "the search window (`peaks_only`), with no flux threshold."
        ),
        impact="Weak-flux slots enter FluxIT's lag statistics and not EP's.",
    )


def warn_timelag_optimization_search_window(log: CaveatLog,
                                            settings: list[tuple[str, str]]) -> None:
    log.add(
        "warn", "Time-lag compensation", code="timelag-optimization-search-window",
        ep_keys=tuple(k for k, _ in settings),
        ep_values=tuple(v for _, v in settings),
        summary="EP's own time-lag optimisation search windows have no FluxIT key.",
        detail=(
            "EddyPro searched these windows when it collected the lags to optimise. "
            "FluxIT's reduction searches the automatic windows (EddyPro's fixed "
            "rules) and the assessment works from those lags."
        ),
        impact="Lags outside EP's windows can enter FluxIT's statistics, and lags "
               "EP found outside the automatic windows do not.",
    )


def warn_unknown_rotation(log: CaveatLog, rot_meth: str) -> None:
    log.add(
        "warn", "Tilt correction", code="rotation-unknown-as-none",
        ep_keys=("rot_meth",),
        ep_values=(rot_meth,),
        summary=f"EP rot_meth={rot_meth} is not a rotation method; no rotation, as "
                "in EddyPro.",
        detail=(
            f"rot_meth={rot_meth} is none of EddyPro's methods (0-4). EddyPro applies "
            "no rotation for an unrecognised value, so the converter wrote "
            "`correct_anemometer_tilt = none`. Check the project file."
        ),
    )


def warn_covmax_without_default(log: CaveatLog) -> None:
    log.add(
        "warn", "Time-lag compensation", code="timelag-covmax-falls-back",
        ep_keys=("tlag_meth",),
        ep_values=("3",),
        summary="EP tlag_meth=3 (covariance maximisation, no default) taken as covmax, "
                "which falls back to the default lag.",
        detail=(
            "EP's plain covariance maximisation keeps the lag it finds even when it "
            "sits on the edge of the search window. FluxIT's `covmax` behaves like "
            "EP's tlag_meth=2 (with default): a lag on the window edge is replaced "
            "by the nominal (default) lag. The converter wrote "
            "`compensate_timelag = covmax`."
        ),
        impact=(
            "Slots whose covariance peak lies on the window edge get the default lag "
            "in FluxIT and the edge lag in EP; their fluxes differ."
        ),
    )


def warn_triple_rotation(log: CaveatLog) -> None:
    log.add(
        "warn", "Tilt correction", code="rotation-triple-as-double",
        ep_keys=("rot_meth",),
        ep_values=("2",),
        summary="EP rot_meth=2 (triple rotation) taken as double rotation.",
        detail=(
            "FluxIT has no triple rotation. The converter wrote "
            "`correct_anemometer_tilt = double`: the first two rotations are the "
            "same as EP's, the third (about the new x axis, nulling the v'w' "
            "covariance) is not applied."
        ),
        impact=(
            "v'w' is not zero in FluxIT, and u'w' (hence TAU and u*) and the "
            "scalar fluxes differ slightly from EP's where the third angle is not "
            "small."
        ),
    )


def warn_exponential_detrend(log: CaveatLog) -> None:
    log.add(
        "warn", "Detrending", code="detrend-exponential-as-median",
        ep_keys=("detrend_meth",),
        ep_values=("3",),
        summary="EP detrend_meth=3 (exponentially weighted average) taken as a "
                "running median.",
        detail=(
            "FluxIT has no exponentially weighted detrending. The converter wrote "
            "`detrend_raw_data = running_median` with EP's time constant: a "
            "centred, robust running filter rather than EP's recursive "
            "exponentially weighted mean."
        ),
        impact=(
            "The two filters remove different low-frequency content at the same "
            "time constant, so the fluxes differ from EP's."
        ),
    )


def warn_unsupported_filter(log: CaveatLog, key: str, value: str, name: str) -> None:
    log.add(
        "manual", "Filtering", code="filter-unsupported",
        ep_keys=(key,),
        ep_values=(value,),
        summary=f"EP {name} ({key}={value}) is enabled; not supported in FluxIT.",
        detail=(
            f"The EP `{name}` setting was active. FluxIT has no direct equivalent."
        ),
    )


def info_translated(log: CaveatLog, category: str, summary: str, detail: str = "") -> None:
    log.add("info", category, code="setting-translated", summary=summary, detail=detail)


# ─────────────────────────────────────────────────────────────────────
# Rendering
# ─────────────────────────────────────────────────────────────────────
_SEVERITY_LABEL = {"info": "ℹ", "warn": "⚠", "manual": "✗"}
_SEVERITY_ORDER = {"manual": 0, "warn": 1, "info": 2}


def render_inline_block(log: CaveatLog, *, source: str = "") -> str:
    """Return a comment block (each line prefixed ``; ``) for the top of a
    generated FluxIT file. Empty if there are no caveats."""
    if not log:
        return ""
    items = sorted(log.items, key=lambda c: (_SEVERITY_ORDER.get(c.severity, 9),
                                             c.category, c.summary))
    lines = []
    lines.append("; " + "=" * 72)
    lines.append(f"; CONVERTED FROM EDDYPRO  ({source or 'unspecified source'})")
    if log.items:
        lines.append("; " + "-" * 72)
        lines.append(";   ! UNTRANSLATED OR APPROXIMATE EP SETTINGS - see CONVERSION_REPORT.md")
    lines.append("; " + "=" * 72)
    for c in items:
        lines.append(f";   [{c.severity.upper():6s}] {c.category}: {c.summary}")
    lines.append("; " + "=" * 72)
    lines.append("")
    return "\n".join(lines)


def render_report(log: CaveatLog, *, source: str = "", target: str = "") -> str:
    """Return a Markdown report listing every caveat.

    Each caveat is a ``### [SEVERITY] summary`` heading followed by a
    ``- Code:`` line naming its code (a key of :data:`fluxit.notes.NOTE_CODES`)
    in backticks, the ``- EP settings:`` line, the detail and the impact.
    """
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines: list[str] = []
    lines.append("# EP → FluxIT Conversion Report")
    lines.append("")
    lines.append(f"- **Generated**: {now}")
    if source:
        lines.append(f"- **Source (EP)**: `{source}`")
    if target:
        lines.append(f"- **Output (FluxIT)**: `{target}`")
    lines.append("")
    if not log:
        lines.append("No caveats — every encountered EP setting was translated.")
        lines.append("")
        return "\n".join(lines)
    counts = {"manual": 0, "warn": 0, "info": 0}
    for c in log.items:
        counts[c.severity] = counts.get(c.severity, 0) + 1
    lines.append(f"**{counts.get('manual', 0)}** manual / "
                 f"**{counts.get('warn', 0)}** warn / "
                 f"**{counts.get('info', 0)}** info")
    lines.append("")
    lines.append("Severity legend:")
    lines.append("- **manual** — no FluxIT equivalent; the converter wrote a sensible default but"
                 " the EP setting was *not* honoured.")
    lines.append("- **warn** — translated to a closest-equivalent FluxIT behaviour; some"
                 " divergence is expected.")
    lines.append("- **info** — informational only.")
    lines.append("")
    items = sorted(log.items, key=lambda c: (_SEVERITY_ORDER.get(c.severity, 9),
                                             c.category, c.summary))
    last_cat = None
    for c in items:
        if c.category != last_cat:
            lines.append(f"## {c.category}")
            lines.append("")
            last_cat = c.category
        lines.append(f"### [{c.severity.upper()}] {c.summary}")
        lines.append("")
        if c.code:
            lines.append(f"- Code: `{c.code}`")
        if c.ep_keys:
            paired = ", ".join(f"`{k}={v}`" if v else f"`{k}`"
                               for k, v in zip(c.ep_keys, c.ep_values or ("",) * len(c.ep_keys)))
            lines.append(f"- EP settings: {paired}")
        if c.detail:
            lines.append("")
            lines.append(c.detail.strip())
        if c.impact:
            lines.append("")
            lines.append(f"**Impact**: {c.impact.strip()}")
        lines.append("")
    return "\n".join(lines)
