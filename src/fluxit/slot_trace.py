"""One half-hour through the raw steps, with a project's settings, step by step.

``trace_slot(store_dir, slot_utc, project)`` reads one slot from the store
and runs it as ``fluxit process`` runs it -- the same preparation, the same
``run.slot_task`` code path (``run._fresh_raw_phase``, ``run._run_downstream``,
``run._slot_output``), every step of ``steps.raw.pipeline.RAW_PIPELINE`` in
order -- and records, for each raw step, the frame before and after it and
what the step recorded in the slot's results (the rotation angles, the
detrending's slopes, the time lag's window and lag, the QC battery's
statistics, ...). Then the downstream runs as a run's does, so the trace also
carries the slot's thermodynamics, spectral correction factors and its output
row. It writes nothing: no output file, no statistics cache, no assessment,
no intermediate dump and no plugin (a project's ``[plugins.*]`` hooks are not
run; the trace says so in ``notes``).

What it shows is what a run computes for that half-hour, with two
exceptions the trace names in ``notes``: a missing or outdated assessment a
run would make first (planar fit, optimized time lag, in_situ) is not made
here, and the single-point storage terms, which need the previous half-hour,
are not in ``row``.
"""
from __future__ import annotations

import logging
import pathlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from fluxit import leave_out
from fluxit.steps.flux.spectral_corrections import uses_in_situ

logger = logging.getLogger("fluxit")

#: The result dicts of a slot's ``SonicResults`` a step may write to, in the
#: order a step's ``results`` merges them.
RESULT_FIELDS = ("raw", "tu", "st", "cv", "td", "fx")

#: The fields of the time lag's ``TIMELAG_<FIELD>_<column>`` results.
TIMELAG_FIELDS = ("HDI_LOWER", "HDI_UPPER", "ACTUAL", "APPLIED", "NOMINAL", "MIN", "MAX",
                  "METHOD", "DECISION", "CLASS", "DONOR", "COMBINATION", "CORRELATION",
                  "COVARIANCE")


@dataclass
class StepTrace:
    """One raw step of one anemometer's pipeline, as it ran on the slot.

    ``before`` and ``after`` are the numeric columns of the frame ahead of
    the step and once it is done (the next step's ``before`` is this
    ``after``, the same object). ``results`` is what the step wrote to the
    slot's results, new or changed keys only, values as plain numbers
    (``units`` holds the unit of each that had one). ``setting`` is the
    project's value of the step's key (``method_key``), None where the
    project leaves it to the step's default or the step has no switch
    (``RawStep.switch``)."""
    name: str
    label: str
    method_key: str
    setting: Any
    anemometer: str
    before: pd.DataFrame
    after: pd.DataFrame
    results: dict[str, Any] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)

    def _aligned(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        cols = list(dict.fromkeys([*self.before.columns, *self.after.columns]))
        return (self.before.reindex(columns=cols),
                self.after.reindex(index=self.before.index, columns=cols))

    @property
    def added(self) -> list[str]:
        """Columns the step put in the frame (MF->MR renames a gas, the
        sonic temperature is derived from the speed of sound)."""
        return [c for c in self.after.columns if c not in self.before.columns]

    @property
    def dropped(self) -> list[str]:
        """Columns the step took out of the frame."""
        return [c for c in self.before.columns if c not in self.after.columns]

    @property
    def removed(self) -> pd.DataFrame:
        """Per sample and column: finite before the step, not after (set to
        NaN by a filter, or the record dropped)."""
        b, a = self._aligned()
        return pd.DataFrame(np.isfinite(b.to_numpy(float)) & ~np.isfinite(a.to_numpy(float)),
                            index=b.index, columns=b.columns)

    @property
    def filled(self) -> pd.DataFrame:
        """Per sample and column: not finite before the step, finite after
        (an interpolated gap)."""
        b, a = self._aligned()
        return pd.DataFrame(~np.isfinite(b.to_numpy(float)) & np.isfinite(a.to_numpy(float)),
                            index=b.index, columns=b.columns)

    @property
    def changed(self) -> pd.DataFrame:
        """Per sample and column: the value differs after the step (removed,
        filled or replaced; NaN before and after is unchanged)."""
        b, a = self._aligned()
        x, y = b.to_numpy(float), a.to_numpy(float)
        same = (x == y) | (np.isnan(x) & np.isnan(y))
        return pd.DataFrame(~same, index=b.index, columns=b.columns)

    def difference(self, column: str) -> np.ndarray:
        """``before - after`` for one column, sample by sample: the trend
        the detrending took out, the shift a rotation made."""
        b, a = self._aligned()
        return b[column].to_numpy(float) - a[column].to_numpy(float)


@dataclass
class SlotTrace:
    """One slot traced through a project's pipeline (``trace_slot``).

    ``steps``: every raw step of every anemometer, in the order they ran.
    ``timelag``, ``qc``, ``spectral`` and ``thermodynamics`` are the first
    anemometer's, the one the output row is (``run._keep_first_anemometer_sonic``).
    ``timelag``: per gas column, the search window (``min``, ``max``, s),
    the lag found (``actual``), the one applied, the nominal one, the method
    and the decision. ``qc``: the QC battery's results (``qc.*``) and the
    flags the output derives from them (``*_SSITC_TEST``). ``spectral``:
    ``factors``, ``paths`` and ``reasons`` of the spectral correction, per
    flux. ``thermodynamics``: the slot's air state (``res.td``). ``row``:
    the output row as a run writes it, in the output units, without the
    storage terms. ``aggregates``: the slot's results themselves."""
    slot_utc: int
    ts_label: str
    seconds: int
    steps: tuple[StepTrace, ...]
    timelag: dict[str, dict[str, Any]]
    qc: dict[str, Any]
    spectral: dict[str, dict[str, Any]]
    thermodynamics: dict[str, Any]
    row: dict[str, Any]
    no_flux_reason: str | None
    notes: tuple[str, ...]
    aggregates: Any

    def step(self, label: str, anemometer: str | None = None) -> StepTrace:
        """The step under its label (``filter_physical_thresholds_cell``,
        ``run_qc_tests_pre_interp``, ``detrend_raw_data``, ...), the first
        anemometer's unless one is named."""
        for s in self.steps:
            if s.label == label and (anemometer is None or s.anemometer == anemometer):
                return s
        raise KeyError(f"No step {label!r} in this trace"
                       + (f" for anemometer {anemometer!r}" if anemometer else ""))


def _plain(value: Any) -> tuple[Any, str | None]:
    """A result value without its Pint wrapper, and its unit."""
    if hasattr(value, "magnitude") and hasattr(value, "units"):
        mag = value.magnitude
        mag = float(mag) if np.ndim(mag) == 0 else np.asarray(mag)
        return mag, str(value.units)
    return value, None


def _plain_dict(values: Mapping | None) -> dict[str, Any]:
    return {k: _plain(v)[0] for k, v in (values or {}).items()}


def _same(a: Any, b: Any) -> bool:
    if a is b:
        return True
    try:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))
        eq = a == b
        if isinstance(eq, (bool, np.bool_)):
            if eq:
                return True
            fa, fb = _plain(a)[0], _plain(b)[0]
            return (isinstance(fa, float) and isinstance(fb, float)
                    and np.isnan(fa) and np.isnan(fb))
        return bool(np.all(eq))
    except Exception:  # noqa: BLE001 -- not comparable: counted as changed
        return False


def _snapshot(d: pd.DataFrame, columns) -> pd.DataFrame:
    """The frame's numeric columns (of ``columns``, when given) as a copy,
    without its attrs."""
    cols = [c for c in d.columns if (columns is None or c in columns)
            and pd.api.types.is_numeric_dtype(d[c])]
    return pd.DataFrame({c: d[c].to_numpy(dtype=float, copy=True) for c in cols},
                        index=d.index.copy())


def _results_snapshot(res) -> dict[str, dict]:
    return {f: dict(getattr(res, f, None) or {}) for f in RESULT_FIELDS}


class _Recorder:
    """The observer ``run._run_raw_pipeline`` calls around every step."""

    def __init__(self, cfg, columns):
        self.cfg = cfg
        self.columns = None if columns is None else set(columns)
        self.steps: list[StepTrace] = []
        self._frame: pd.DataFrame | None = None
        self._anemometer: str | None = None
        self._results: dict[str, dict] = {}

    def before(self, step, d, res) -> None:
        # Nothing runs between one step's end and the next one's start, so
        # the last ``after`` is this step's ``before``; a new anemometer's
        # pipeline starts from the frame as the previous one left it.
        if self._frame is None or res.anemometer_id != self._anemometer:
            self._frame = _snapshot(d, self.columns)
            self._anemometer = res.anemometer_id
        self._results = _results_snapshot(res)

    def after(self, step, d, res) -> None:
        after = _snapshot(d, self.columns)
        results: dict[str, Any] = {}
        units: dict[str, str] = {}
        for f in RESULT_FIELDS:
            old = self._results.get(f, {})
            for k, v in (getattr(res, f, None) or {}).items():
                if k in old and _same(old[k], v):
                    continue
                results[k], unit = _plain(v)
                if unit:
                    units[k] = unit
        self.steps.append(StepTrace(
            name=step.name, label=step.label or step.name, method_key=step.method_key,
            setting=self.cfg.get(step.method_key) if step.switch else None,
            anemometer=res.anemometer_id,
            before=self._frame, after=after, results=results, units=units))
        self._frame = after


def _timelag(raw: Mapping) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, value in raw.items():
        if not key.startswith("TIMELAG_"):
            continue
        rest = key[len("TIMELAG_"):]
        for f in TIMELAG_FIELDS:
            if rest.startswith(f + "_"):
                out.setdefault(rest[len(f) + 1:], {})[f.lower()] = _plain(value)[0]
                break
    return out


def _name_default_methods(cfg, store, seconds: int) -> None:
    """The methods a project leaves unnamed, resolved into ``cfg`` as
    ``run.main`` resolves them before anything reads them (fluxit-176,
    fluxit-209): on a store holding a reduction over the period, the planar
    fit and the in-situ spectral corrections (H and TAU after Moncrieff et
    al. 1997), the time lag's default being read where its key is absent;
    without one, the no-record defaults, the time lag's written in. Said
    nowhere: the run says it once. Without this, a project naming neither a
    tilt nor a spectral method -- the default pipeline, as a UI sends it
    -- was traced with double rotation and no spectral correction while the
    run used the planar fit and corrected every flux (fluxit-231)."""
    from fluxit.steps.flux.spectral_corrections import name_default_spectral
    from fluxit.steps.raw.compensate_timelag import name_default_timelag
    from fluxit.steps.raw.correct_anemometer_tilt import name_default_tilt
    no_record = None
    if not (store.reduction_dir_for(seconds) / "summary.parquet").exists():
        no_record = f"the store holds no reduction over {seconds / 60:g} minutes"
        name_default_timelag(cfg, no_record)
    name_default_tilt(cfg, no_record, quiet=True)
    name_default_spectral(cfg, no_record, quiet=True)


def _assessment_notes(run, cfg, store, seconds: int) -> list[str]:
    """What a run would assess before it processes, and the trace does not:
    the assessments the project's methods read, missing or made under other
    settings or on another reduction (``run._assessment_rerun``)."""
    from dataclasses import asdict

    from fluxit.steps.flux.planar_fit_io import (
        PLANAR_FIT_METHODS,
        build_planar_fit_config,
    )
    from fluxit.steps.flux.spectral_assessment_io import _config_to_dict
    from fluxit.steps.flux.timelag_io import OPTIMIZED_METHODS, build_timelag_config
    from fluxit.steps.raw.compensate_timelag import timelag_method
    from fluxit.store import assessment_path_of

    record = store.manifest.reduction_for(seconds)
    signature = (record.signature or None) if record is not None else None
    wanted = []
    if uses_in_situ(cfg):
        own = not cfg.get("flux_computation.correct_spectral_attenuations.in_situ.assessment_file")
        wanted.append(("spectral", own, lambda: _config_to_dict(run._build_sa_config(cfg)),
                       run._SPECTRAL_ASSESSMENT_DERIVED))
    from fluxit.steps.raw.correct_anemometer_tilt import (
        NO_RECORD_DEFAULT_METHOD as _D_TILT,
    )
    if str(cfg.get("raw.correct_anemometer_tilt") or _D_TILT).lower() in PLANAR_FIT_METHODS:
        own = not cfg.get("raw.correct_anemometer_tilt.planar_fit.assessment_path")
        wanted.append(("planar_fit", own, lambda: asdict(build_planar_fit_config(cfg)), ()))
    if timelag_method(cfg) in OPTIMIZED_METHODS:
        own = not cfg.get("raw.compensate_timelag.optimized.assessment_path")
        wanted.append(("timelag", own, lambda: asdict(build_timelag_config(cfg)), ()))
    notes = []
    for kind, own, settings, ignore in wanted:
        named = run.assessment_named_by(cfg, kind) if own else None
        if named:
            path = store.assessment_file(seconds, named, kind)
            why = None if path.is_file() else "missing"
        else:
            path = assessment_path_of(cfg, store.root, kind)
            why = run._assessment_rerun(path, settings() if own else None, ignore=ignore,
                                        reduction=signature if own else None)
        if why:
            notes.append(f"The {kind.replace('_', ' ')} assessment this project reads is "
                         f"{'missing' if why == 'missing' else 'out of date (' + why + ')'}: "
                         "a run would make it first; the trace uses what the store holds.")
    return notes


def trace_slot(store_dir, slot_utc: int, project, *, columns=None) -> SlotTrace:
    """Trace the slot starting at ``slot_utc`` (UTC epoch seconds, on the
    project's averaging period) through ``project``'s pipeline.

    ``project`` is a project INI path or its settings as a flat
    ``section.key`` mapping (``assess_api.project_cfg``); the store is
    ``store_dir`` whatever the project's ``io.store_dir`` says. ``columns``
    keeps only those frame columns in the steps' ``before`` / ``after``
    (default: every numeric column). Raises ``ValueError`` where the
    project's period has no such slot or the store does not hold it."""
    from fluxit import run
    from fluxit.aggregates import Aggregates
    from fluxit.assess_api import project_cfg
    from fluxit.biomet import load_biomet_bundle
    from fluxit.plausibility import SLOT_AIR_CHECKS
    from fluxit.slot_metadata import SlotMetadata
    from fluxit.store import Store, close_open_handles, slot_seconds_of
    from fluxit.timeline import build_timeline_from_store
    from fluxit.units import _scale_metrics_for_output
    from fluxit.visualization import _READ_LOCK

    store_dir = pathlib.Path(store_dir).resolve()
    ini = (str(pathlib.Path(project).resolve()) if not isinstance(project, Mapping)
           else str(store_dir / "project.ini"))
    with _READ_LOCK:
        try:
            # The run's own preparation (run.main, for a run from the store),
            # without what writes: no output folder, no cache, no assessment.
            cfg = project_cfg(project, store_dir)
            cfg["__ini_path__"] = ini
            seconds = slot_seconds_of(cfg)
            cfg["_slot_seconds"] = seconds
            cfg["io.store_dir"] = str(store_dir)
            cfg["_store_root"] = str(store_dir)
            store = Store.open(store_dir)
            run._require_current_onboarding(store)
            _name_default_methods(cfg, store, seconds)
            md_source = SlotMetadata.from_store(store)
            # The fields of a SysCfg the store timeline and biomet read.
            sys_view = SimpleNamespace(store_dir=store_dir, slot_seconds=seconds, cfg=cfg)
            slots = build_timeline_from_store(sys_view, md_source)
            slot = next((s for s in slots if int(s.timestamp) == int(slot_utc)), None)
            if slot is None:
                raise ValueError(
                    f"The project's {seconds / 60:g}-minute period has no slot starting at "
                    f"{int(slot_utc)} (UTC epoch s) in this store.")
            # The slot's own biomet and no other: the steps read no
            # neighbour's, and a station's biomet record can span years.
            biomet = load_biomet_bundle(cfg, sys_view, None, store=store, store_only=True,
                                        slots=(int(slot.timestamp),))
            # What the pipeline leaves out, as `process` takes it
            # (fluxit.leave_out); the frame drops its columns in
            # run._fresh_raw_phase.
            hf_schema = list(store.manifest.column_schema)
            left_out = leave_out.resolve(cfg, hf_schema, biomet.vars)
            biomet = leave_out.without_biomet(biomet, left_out.biomet)
            # The run's science variables, as run.main sets them.
            run._set_science_variables(cfg, hf_schema, md_source, left_out)
            notes = _assessment_notes(run, cfg, store, seconds)
            if uses_in_situ(cfg):
                cfg["_in_situ_column_map"] = run._record_column_map(cfg, md_source)
            air_checks = run._air_checks_by_slot(cfg, store_dir, md_source, slots)
            cfg = cfg.copy_with(**{SLOT_AIR_CHECKS: air_checks.get(int(slot.timestamp))}) \
                if air_checks else cfg
            if any(str(k).startswith(("plugins.python.", "plugins.r.")) and v
                   for k, v in cfg.items()):
                notes.append("The project's plugins are not run by the trace.")
            notes.append("The single-point storage terms need the previous half-hour and are "
                          "not in the row.")

            # slot_task's fresh path, as a run takes it.
            cfg["_slot_timestamp"] = slot.timestamp
            md_flat, md, slot_ctx = run._slot_md_and_context(md_source, slot, cfg)
            biomet_slot = (biomet.by_slot.get(slot.timestamp)
                           if biomet and biomet.enabled else None)
            agg = Aggregates()
            recorder = _Recorder(cfg, columns)
            project_id = str(cfg.get("project.id", "PROJECT"))
            cfg, md, fresh = run._fresh_raw_phase(cfg, md, md_flat, md_source, slot, project_id,
                                                  agg, biomet, biomet_slot, hooks=False,
                                                  observer=recorder)
            if fresh is None:
                raise ValueError(f"The store holds no data for the slot starting at "
                                 f"{int(slot.timestamp)} (UTC epoch s).")
            cfg, md, agg = run._run_downstream(cfg, md, agg, slot_ctx)
            reason = run._slot_final_no_flux_reason(md, slot, agg, fresh.no_flux_reason,
                                                    fresh.temperature_lost)
            out, units = run._slot_output(cfg, md, md_flat, slot, agg,
                                          fresh.d.attrs.get("_alias_map", {}) or {},
                                          fresh.canonical_units, biomet, reason)
            row = _scale_metrics_for_output(cfg, dict(out), units, ini_path=ini)
        finally:
            close_open_handles()

    first = next(iter(agg.sa.values()), None)
    raw = (first.raw if first is not None else {}) or {}
    qc = {k: _plain(v)[0] for k, v in raw.items() if str(k).startswith("qc.")}
    qc.update({k: v for k, v in row.items() if str(k).endswith("_SSITC_TEST")})
    return SlotTrace(
        slot_utc=int(slot.timestamp), ts_label=slot.ts_label, seconds=int(seconds),
        steps=tuple(recorder.steps), timelag=_timelag(raw), qc=qc,
        spectral={"factors": _plain_dict(getattr(first, "scf", None)),
                  "paths": dict(getattr(first, "scf_path", None) or {}),
                  "reasons": dict(getattr(first, "scf_reason", None) or {})},
        thermodynamics=_plain_dict(getattr(first, "td", None)),
        row=row, no_flux_reason=reason, notes=tuple(notes), aggregates=agg)
