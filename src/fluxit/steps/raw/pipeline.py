"""The raw pipeline, defined once, as data.

``RAW_PIPELINE`` is the ordered sequence of raw-phase steps. Both consumers
read it: ``run._run_raw_pipeline`` (``fluxit process``) runs every step under
the project's settings, each followed by its hooks -- the intermediate dump
and the Python and R plugins at ``after_<label>`` -- and
``reduce._run_reduction_pipeline`` runs the steps the reduction owns, under
the recipe (``fluxit.recipe``), without hooks, stopping after
``REDUCTION_STOP``.

A step the reduction does not run says why, here, in ``omitted``. The
omission is then explicit, and ``tests/test_reduction_recipe.py`` asserts
that every step is either run by the reduction or marked: a new step reaches
both pipelines by default, and keeping it out of the reduction is a decision
someone has to write down. Before 2026-10-07 the reduction kept its own
hand-written call list, and ``correct_concentration_drift`` had been added
to one pipeline and not the other.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from fluxit.species import parse_species_form
from fluxit.steps.flux.random_uncertainty import random_uncertainty_driver
from fluxit.steps.raw.adjust_anemometer_coordinates import (
    adjust_anemometer_coordinates_driver,
)
from fluxit.steps.raw.compensate_timelag import compensate_timelag_driver
from fluxit.steps.raw.convert_gas_mf_to_mr import convert_gas_mf_to_mr_driver
from fluxit.steps.raw.correct_anemometer_tilt import correct_anemometer_tilt_driver
from fluxit.steps.raw.correct_concentration_drift import (
    correct_concentration_drift_driver,
)
from fluxit.steps.raw.derive_sonic_temperature import derive_sonic_temperature_driver
from fluxit.steps.raw.despike_raw_data import despike_raw_data_driver
from fluxit.steps.raw.detrend_raw_data import detrend_raw_data_driver
from fluxit.steps.raw.filter_diagnostic_flags import filter_diagnostic_flags_driver
from fluxit.steps.raw.filter_physical_thresholds import (
    filter_physical_thresholds_driver,
)
from fluxit.steps.raw.filter_wind_direction import filter_wind_direction_driver
from fluxit.steps.raw.interpolate_gaps import interpolate_gaps_driver
from fluxit.steps.raw.meas_statistics import meas_statistics_driver
from fluxit.steps.raw.run_qc_tests import run_qc_tests_driver
from fluxit.steps.stats.statistics import statistics_driver

#: The raw phase's behaviour under unchanged settings, as one number: part
#: of the statistics reuse cache's identity (``fluxit.reuse``), so that a
#: cache written by an older raw phase is refused rather than reused.
#: BUMP IT whenever a raw step's result changes with no project key changing
#: -- a despiking or QC floor, a plausibility bound's derivation, a default,
#: a step added to or reordered in RAW_PIPELINE -- and say so beside the
#: number, as ``REDUCTION_RECIPE_VERSION`` (reduce.py) does for the
#: reduction. On 2026-09-12 the despiking floors, the QC scale floors and the
#: screening all changed while every ``raw.*`` key stayed the same; nothing
#: in the cache's old comparison noticed.
#: 1: the identity's introduction (2026-10-19, DESIGN.md D12).
#: 2: derive_sonic_temperature added first: a sonic that logs the speed of
#:    sound and no temperature now has T_SONIC = SOS^2 / 403 K from the start
#:    of the pipeline (2026-10-19, DESIGN.md D14).
#: 3: the wind-direction filter compares in the magnetic frame (no site
#:    declination), and compute_wind_direction keeps WD_MAG beside WD in
#:    res.tu, which the cache holds (2026-11-09, DESIGN.md D16).
#: 4: the planar fit places a slot in its sector by WD_MAG, not WD; the
#:    identity does not see the assessment file, so a slot rotated by the
#:    geographic rule would be reused (2026-11-09, DESIGN.md D16).
#: 5: `raw.filter_wind_direction.method = none` switches the sector filter
#:    off; before, the driver never read the dotted key and applied the
#:    ranges, so a cache written under `none` holds filtered statistics
#:    while its keys are unchanged (2026-11-09, fluxit-062).
#: 6: adjust_anemometer_coordinates always runs; before, a project with
#:    `raw.adjust_anemometer_coordinates = false` skipped it, so a cache
#:    written under that key holds unadjusted statistics while its keys are
#:    unchanged (2026-11-09, fluxit-063).
#: 7: a slot the raw filters empty records which filter removed the most
#:    wind (`no_flux_reason`, held in the cache entry); an entry written
#:    before holds the gate's bare reason, or none (2026-11-09, fluxit-067).
#:    No statistic changes.
#: 8: the cache entry records which filter removed the sonic temperature
#:    (`temperature_lost`), and a slot the raw gate ended records its gases'
#:    time-lag decision as `not_run`; an entry written before holds neither,
#:    so a reused slot would word its no-flux reason differently from a
#:    fresh one (2026-11-10, fluxit-070). No statistic changes.
#: 9: under a bitmask diag_rule a negative status word is bad, so records an
#:    LI-7700 logged as -2147483648 are screened out (2026-11-10, fluxit-080).
#: 10: <SPECIES>_MEAS_* leave out the records the analyser's diagnostic rules
#:    flag, under raw.filter_diagnostic_flags = basic (2026-11-10, fluxit-080).
#: 11: with the drift correction on, an ambient TA beyond the tolerance of the
#:    humidity-corrected sonic gives way to the next rung of its state chain
#:    (2026-11-10, fluxit-081).
#: 12: the drift correction reads TA, PA and the sonic temperature in the
#:    unit the frame holds them in, not again from source_units, which had
#:    converted them twice (2026-11-10, fluxit-085).
#: 13: the time lag's classing RH converts an H2O mole fraction to the
#:    mixing ratio exactly (2026-11-10, fluxit-085).
#: 14: the drift step's ambient TA follows the day's verdict, and it and the
#:    time lag's classing RH take an implausible PA as missing (2026-11-10,
#:    fluxit-086).
#: 15: the plausibility screen bounds the cell temperatures and pressure
#:    in a pass of its own ahead of the drift correction and the MF->MR
#:    conversion, which read them (2026-11-11, fluxit-098).
#: 16: convert_gas_mf_to_mr always runs; before, a project with
#:    `raw.convert_gas_mf_to_mr = none` kept its mole fractions, so a cache
#:    written under that key holds unconverted statistics while the key,
#:    now read by nothing, is unchanged (2026-11-17, fluxit-155).
#: 17: a project that names no time-lag method runs `optimized` (`covmax`
#:    without a reduced record to assess) where it ran `none`, so a cache
#:    written without the key holds unshifted statistics (2026-11-20,
#:    fluxit-176).
#: 18: `optimized` finds every peak on the first differences of w and the
#:    gas, as `covmax_pw` does (2026-11-20, fluxit-188), so a cache written
#:    under the same settings holds statistics at other lags.
#: 19: 18 reverted: `optimized` finds every peak on the plain
#:    cross-covariance again (2026-11-20, fluxit-193), so a cache written at
#:    18 under the same settings holds statistics at other lags.
#: 20: a project that names none of them fills gaps linearly (was none),
#:    runs no wind-direction filter (was basic) and harmonises units (was
#:    off) and detrends by block averaging (was none, the same numbers on
#:    csi-week): fluxit's defaults are the default pipeline's (2026-11-21,
#:    fluxit-209), so a cache written without those keys holds other
#:    statistics.
#: 21: the diagnostic screening writes its counts (`nrex.diag.*`) as 0 in a
#:    half hour it flagged nothing, where it wrote none (2026-11-22,
#:    fluxit-229), so a cache written at 20 holds no count for those slots.
#: 22: a declared nominal time lag keeps its sign: the search window is
#:    placed round it, an open path's centred on it, and a closed path's
#:    floor of 0 goes for a negative one (2026-11-24, fluxit-242), so a cache
#:    written at 21 for such a station holds statistics at other lags.
#: 23: the Mahrt (1998) ratio divides the sixth record's within-record
#:    spread by its own number of segments less one, as Mahrt's Eq. 8 does,
#:    not by the slot's 36 segments (2026-11-24, fluxit-243), so a cache
#:    written at 22 holds a higher `qc.m98` for every slot with six records.
#: 24: any declared nominal time lag lifts a closed path's floor of 0, not
#:    only a negative one; fluxit's own tube estimate keeps it (2026-11-24,
#:    fluxit-244), so a cache written at 23 for a closed path with a declared
#:    positive nominal holds statistics at other lags.
#: 25: the cache entry records, per anemometer, which step took each gas the
#:    max-missing gate blanked (`gas_lost`, the `<FLUX>_NO_FLUX_REASON` of a
#:    slot that keeps its wind); an entry written at 24 holds none, so a
#:    reused slot would word its gas reasons otherwise than a fresh one
#:    (2026-11-25, fluxit-249). No statistic changes.
RAW_PIPELINE_VERSION = 25

logger = logging.getLogger("fluxit")

#: ``raw.max_missing_percent`` unset: a column missing more than this share
#: of the slot's samples is blanked (%).
DEFAULT_MAX_MISSING_PERCENT = 30


@dataclass(frozen=True)
class RawStep:
    """One step of the raw pipeline.

    ``name`` is the driver's ``verb_noun``; its method key is ``raw.<name>``
    unless ``key`` says otherwise, and its hook label ``after_<label>``
    (``label`` defaults to ``name``; the QC battery runs twice, with a phase
    each). ``omitted`` is ``None`` when the reduction runs the step, else the
    reason it does not. ``reduction_method`` is the one per-phase override:
    the method the reduction runs the step with when the project runs it
    at all (``fluxit.recipe.build_reduction_cfg`` pins the method key to it,
    or to ``none`` when the project has the step off); ``None`` means the
    recipe's own pin, whatever the project says. ``switch`` is False for a
    step that always runs and has no method key a project sets: its
    ``method_key`` is then only the name the loss tallies and the slot
    trace give it, and nothing reads it as configuration.
    """
    name: str
    driver: Callable
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    label: str | None = None
    key: str | None = None
    hooks: bool = True          # dump + Python + R plugins after the step
    gate: bool = False          # may empty the frame, which ends the slot's pipeline
    gate_reason: str | None = None  # why, when it does: the run summary counts slots by it
    terminal: bool = False      # (cfg, md, d, res) -> (cfg, md, res); the simple Python hook
    omitted: str | None = None
    reduction_method: str | None = None
    switch: bool = True

    @property
    def hook(self) -> str:
        return f"after_{self.label or self.name}"

    @property
    def method_key(self) -> str:
        return self.key or f"raw.{self.name}"


def _check_max_missing(cfg: dict, d: pd.DataFrame, res) -> bool:
    """Exclude variables with too many missing samples; skip slot if wind is lost.

    After all raw filtering (diagnostics, amplitude limits, despiking, etc.),
    if more than ``max_lack`` percent of samples are NaN for a variable,
    NaN the entire column.  If any wind component (U, V, W) is excluded,
    return True to signal that the slot should be skipped.

    Config: ``raw.max_missing_percent`` (default 30).
    """
    # EddyPro rejects a slot above 10 % missing by default; Vitale
    # (2020) puts the FMR severe-error boundary at 15 %. FluxIT keeps
    # 30 % as a deliberately permissive gate, since its own QC flags
    # the gappy slots rather than dropping them. Explicitly not `or`:
    # a configured 0 means "reject any gap", not "use the default".
    _max_pct_cfg = cfg.get("raw.max_missing_percent")
    max_pct = float(DEFAULT_MAX_MISSING_PERCENT if _max_pct_cfg is None else _max_pct_cfg)
    n_total = len(d)
    if n_total == 0:
        return True

    wind_bases = {"U", "V", "W"}
    skip = False

    for col in list(d.columns):
        base = col.split("@", 1)[0]
        arr = pd.to_numeric(d[col], errors="coerce")
        n_missing = int(arr.isna().sum())
        pct = 100.0 * n_missing / n_total
        if pct > max_pct:
            logger.info("max_missing: %s %.1f%% missing (>%.0f%%) — excluded", col, pct, max_pct)
            d[col] = np.nan
            if base in wind_bases:
                skip = True
    if skip:
        logger.info("max_missing: wind component excluded — skipping slot")
    return skip


def check_max_missing_driver(cfg, md, d, res):
    """The max-missing gate as a step: empties the frame when the slot is
    to be skipped, which ends its pipeline (``RawStep.gate``)."""
    if _check_max_missing(cfg, d, res):
        d.drop(d.index, inplace=True)
    return cfg, md, d, res


#: The wind components without which a slot has no flux: a record is usable
#: while all three are finite.
WIND_BASES = ("U", "V", "W")

#: The source of the records that had no wind before any step ran.
RAW_DATA_SOURCE = "the raw data"

_SHARE_SUFFIX = re.compile(r" \(\d+(?:\.\d+)?% of records\)$")


def no_flux_reason_key(reason: str) -> str:
    """The reason a run summary counts a slot under: the slot's own reason
    without its share, so that slots emptied by the same filter count
    together (``wind removed by raw.filter_wind_direction``)."""
    return _SHARE_SUFFIX.sub("", reason)


class WindLoss:
    """Which raw step removed the active anemometer's wind, and how much.

    The raw filters -- diagnostics, wind direction, plausibility,
    despiking -- set what they exclude to NaN and leave the frame its
    length, so a slot they empty only ends at the max-missing gate, under
    the gate's reason, or, with ``raw.max_missing_percent`` at 100, not at
    all: its row is written "ok" with no flux and no reason (fluxit-062,
    ghg-week: the wind-direction filter emptied 30 of 48 slots). This
    tallies, per step, the records whose wind (U, V and W of the anemometer
    in ``d.attrs["_sonic_cols"]``) was finite before the step and its hooks
    and is not after, and the records with no wind before any step ran
    (``RAW_DATA_SOURCE``). It reads the frame and changes nothing.

    ``bases`` and ``what`` tally another of the anemometer's signals the
    same way: ``("T_SONIC",)``, "sonic temperature" -- without it the slot
    has no air temperature unless biomet gives one, so no flux (fluxit-070).
    A signal the first step derives (T_SONIC from the speed of sound) is not
    in the frame yet when the tally starts: it is picked up after the first
    step that adds it, its records missing by then counted as missing in
    the raw data.
    """

    def __init__(self, d: pd.DataFrame, bases: tuple[str, ...] = WIND_BASES,
                 what: str = "wind"):
        self.bases = tuple(bases)
        self.what = what
        self.n_total = len(d)
        self.lost: dict[str, int] = {}
        self.cols: list[str] = []
        self._usable: np.ndarray | None = None
        self._start(d)

    def _start(self, d: pd.DataFrame) -> None:
        sonic = d.attrs.get("_sonic_cols") or {}
        self.cols = [c for c in (sonic.get(b, b) for b in self.bases) if c in d.columns]
        self._usable = self._mask(d)
        if self._usable is not None:
            missing = self.n_total - int(self._usable.sum())
            if missing:
                self.lost[RAW_DATA_SOURCE] = missing

    def _columns(self, d: pd.DataFrame) -> list[str]:
        """The frame's columns this tally follows (``GasLoss`` follows a gas
        across a rename)."""
        return self.cols

    def _mask(self, d: pd.DataFrame) -> np.ndarray | None:
        cols = self._columns(d)
        if not cols or not self.n_total or any(c not in d.columns for c in cols):
            return None
        arr = np.column_stack([pd.to_numeric(d[c], errors="coerce").to_numpy(dtype=float)
                               for c in cols])
        return np.isfinite(arr).all(axis=1)

    def after(self, source: str, d: pd.DataFrame) -> None:
        """Count the records ``source`` (a step's key) took the wind from."""
        if self._usable is None:
            if not self.lost and len(d) == self.n_total:
                self._start(d)
            return
        now = self._mask(d)
        if now is None:
            return
        if len(now) == len(self._usable):
            n = int((self._usable & ~now).sum())
        else:
            n = max(0, int(self._usable.sum()) - int(now.sum()))
        if n:
            self.lost[source] = self.lost.get(source, 0) + n
        self._usable = now

    def emptied(self, d: pd.DataFrame) -> bool:
        """Whether a wind component has no finite value left: no rotation,
        so no flux."""
        cols = self._columns(d)
        if (self._usable is None or len(d) != self.n_total or not cols
                or any(c not in d.columns for c in cols)):
            return False
        return any(not np.isfinite(pd.to_numeric(d[c], errors="coerce")
                                   .to_numpy(dtype=float)).any() for c in cols)

    def top(self) -> tuple[str, float] | None:
        """The source that removed the most records, and its share in
        percent; the earliest in the pipeline on a tie."""
        if not self.lost or not self.n_total:
            return None
        source = max(self.lost, key=lambda s: self.lost[s])
        return source, 100.0 * self.lost[source] / self.n_total

    def reason(self, emptied: bool, gate_reason: str | None = None) -> str | None:
        """The slot's ``no_flux_reason``. ``emptied``: the filters left a wind
        component with no value, whatever the gate did; else ``gate_reason``,
        the gate that ended a slot they left some wind in. ``None`` when
        neither, or when no record was removed (the gate's reason stands)."""
        top = self.top()
        if top is None or not (emptied or gate_reason):
            return None
        source, share = top
        what = ("missing in the raw data" if source == RAW_DATA_SOURCE
                else f"removed by {source}")
        if emptied:
            return f"{self.what} {what} ({share:.1f}% of records)"
        return f"{gate_reason}; most {what} ({share:.1f}% of records)"


def gas_key(column: str) -> tuple[str, str] | None:
    """``(species, analyser handle)`` of a gas column of the frame, ``None``
    for any other column. A gas keeps its key when a step renames it
    (``convert_gas_mf_to_mr``: a mole fraction becomes a mixing ratio)."""
    column = str(column)
    if "@" not in column:
        return None
    species, form = parse_species_form(column)
    if not species or not form:
        return None
    return species, column.split("@", 1)[1]


class GasLoss(WindLoss):
    """``WindLoss`` for one gas of one analyser (fluxit-249): which step took
    its records. The max-missing gate blanks a gas the filters left too few
    records of -- or none: an analyser that logged nothing (csi-week, 1-3
    May 2023: the LI-7500A wrote NAN) -- and the slot keeps its wind, so its
    row has H and no flux of that gas. The run then says why beside the
    missing flux (``<FLUX>_NO_FLUX_REASON``) from this tally, worded as the
    sonic temperature's: "CO2 missing in the raw data (100.0% of records)",
    "CH4 excluded by raw.max_missing_percent; most removed by
    raw.filter_diagnostic_flags (74.2% of records)". The gas is followed by
    its key (``gas_key``), so a rename does not lose it."""

    def __init__(self, d: pd.DataFrame, column: str):
        key = gas_key(column)
        if key is None:
            raise ValueError(f"{column!r} is not a gas column")
        self.key = key
        super().__init__(d, bases=(str(column),), what=key[0])

    def _columns(self, d: pd.DataFrame) -> list[str]:
        if self.cols and all(c in d.columns for c in self.cols):
            return self.cols
        renamed = [c for c in d.columns if gas_key(c) == self.key]
        if renamed:
            self.cols = [str(renamed[0])]
        return self.cols

    @property
    def column(self) -> str | None:
        """The gas's column as the frame names it now."""
        return self.cols[0] if self.cols else None


def gas_losses(d: pd.DataFrame) -> list[GasLoss]:
    """One ``GasLoss`` per gas column of the frame."""
    return [GasLoss(d, str(c)) for c in d.columns if gas_key(c) is not None]


#: The raw pipeline, in order. Two things about it are load-bearing and easy
#: to get wrong (CLAUDE.md): ``meas_statistics`` runs first, so the
#: as-measured statistics see the signals before the MF->MR conversion and
#: before the time lag; ``correct_concentration_drift`` runs next, after
#: the screen's cell part (a cell T/P outside its bounds must not be the
#: state it reads) and before the rest of the plausibility screen -- a
#: drifted analyser reads outside the plausible range, which is what drift
#: means -- and before the MF->MR conversion,
#: which consumes the analyser's own H2O. The QC battery runs twice: the
#: gap-structure tests (fmr/lgd/lsr/n0) on un-interpolated data, the
#: flux-relevant ones (m98/itc/cov_ws/IPT) on rotated, detrended,
#: time-lag-aligned data, as EddyPro runs them after TimeLagHandle.
RAW_PIPELINE: tuple[RawStep, ...] = (
    # First, before anything reads the sonic temperature: a sonic that logs
    # the speed of sound and no temperature gets T_SONIC derived from it, as
    # EddyPro does on read (DESIGN.md D14). Both phases run it: the
    # reduction's products (the summary's sonic statistics, the ITC, the
    # spectra of w'T') need the temperature as much as the fluxes do.
    RawStep("derive_sonic_temperature", derive_sonic_temperature_driver),
    RawStep("meas_statistics", meas_statistics_driver, omitted=(
        "the as-measured statistics (<SPECIES>_MEAS_*) are a product of "
        "`process`; no assessment reads them")),
    # Both phases run the drift correction, not the same part of it
    # (decided 2026-10-07; docs/design/concentration-drift.md §5, DESIGN.md
    # D3). `process` applies the project's method -- `offset` or `fratini14`
    # -- on the samples. The reduction applies the mean shift only, whatever
    # the project's method: its products are not fluxes, so the gain is not
    # its concern, and what it needs corrected are the means, for two
    # consumers -- the species plausibility screen, which must not reject a
    # slot because the analyser was dirty, and the H2O mean that sorts slots
    # into the RH classes of the water-vapour cut-off model. What determines
    # the offset -- each analyser's anchor file and interpolation settings --
    # is station metadata ([calibration.<HANDLE>] drift_*, fluxit-121), read
    # from the slot's metadata by both phases, because the reduction must use
    # the same a0(t) as `process` or the two disagree about what the data is;
    # the project chooses only the method, and with drift off in the project
    # the step is a no-op here too.
    # The plausibility screen's cell part, ahead of the two steps that read
    # an analyser's cell temperature and pressure: the drift correction's
    # state (the operating point on the calibration curve) and the
    # closed-path MD->MF factor RT/p. A cell value outside its bounds would
    # otherwise reach both. Same switch, bounds and unit handling as the
    # rest of the screen (raw.filter_physical_thresholds), which stays below
    # the drift correction: the gas bounds must see drift-corrected values
    # (task 098; D4424 superseded).
    RawStep("filter_physical_thresholds", filter_physical_thresholds_driver,
            kwargs={"part": "cell"}, label="filter_physical_thresholds_cell"),
    RawStep("correct_concentration_drift", correct_concentration_drift_driver,
            reduction_method="offset"),
    # No switch: a mole fraction is converted to mixing ratio whenever the
    # analyser's water is available (Grey, 17 Nov 2026; fluxit-155).
    RawStep("convert_gas_mf_to_mr", convert_gas_mf_to_mr_driver, switch=False),
    RawStep("filter_diagnostic_flags", filter_diagnostic_flags_driver),
    RawStep("adjust_anemometer_coordinates", adjust_anemometer_coordinates_driver),
    RawStep("filter_wind_direction", filter_wind_direction_driver, omitted=(
        "a flux-processing choice -- which wind sectors a project keeps; the "
        "reduction summarises every slot, and the assessments select by "
        "direction themselves where it matters (the planar fit's sectors)")),
    # Every bound but the cell's: wind, sonic, ambient state, gases.
    RawStep("filter_physical_thresholds", filter_physical_thresholds_driver,
            kwargs={"part": "rest"}),
    RawStep("despike_raw_data", despike_raw_data_driver),
    RawStep("run_qc_tests", run_qc_tests_driver, kwargs={"phase": "pre_interp"},
            label="run_qc_tests_pre_interp"),
    RawStep("check_max_missing", check_max_missing_driver, key="raw.max_missing_percent",
            hooks=False, gate=True,
            gate_reason="wind component excluded by raw.max_missing_percent",
            omitted=(
                "a flux-processing gate (raw.max_missing_percent, a project "
                "setting): the reduction summarises the slot it has, and the "
                "QC battery's gap tests report its gaps")),
    RawStep("interpolate_gaps", interpolate_gaps_driver),
    RawStep("correct_anemometer_tilt", correct_anemometer_tilt_driver),
    RawStep("detrend_raw_data", detrend_raw_data_driver),
    RawStep("compensate_timelag", compensate_timelag_driver),
    RawStep("run_qc_tests", run_qc_tests_driver, kwargs={"phase": "post_timelag"},
            label="run_qc_tests_post_timelag"),
    # ── the reduction stops here (REDUCTION_STOP) ──
    RawStep("random_uncertainty", random_uncertainty_driver,
            key="flux_computation.random_uncertainty", hooks=False, omitted=(
                "after the reduction's stop point: a flux-phase quantity "
                "(Finkelstein & Sims 2001) of the project's own fluctuations")),
    RawStep("statistics", statistics_driver, key="raw.stats.method", terminal=True, omitted=(
        "after the stop point: the project's statistics; the reduction takes "
        "its own summary (onboard_products.compute_slot_summary)")),
)

#: The label of the last step the reduction runs.
REDUCTION_STOP = "run_qc_tests_post_timelag"


def reduction_steps() -> tuple[RawStep, ...]:
    """The steps the reduction runs, in order: those not marked omitted, up
    to and including ``REDUCTION_STOP``."""
    out: list[RawStep] = []
    for step in RAW_PIPELINE:
        if step.omitted is None:
            out.append(step)
        if (step.label or step.name) == REDUCTION_STOP:
            break
    else:
        raise RuntimeError(f"REDUCTION_STOP {REDUCTION_STOP!r} is not a step of RAW_PIPELINE")
    return tuple(out)
