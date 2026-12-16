from __future__ import annotations

import csv
import io
import json
import logging
import pathlib
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Dict, List, Optional

from fluxit import extra_metrics
from fluxit.config import SysCfg, dataclasses_replace
from fluxit.output_fluxnet import derive_night_swin, derive_timestamps
from fluxit.storage import (
    compute_single_point_storage,
    fill_storage_columns,
    storage_source_keys,
)
from fluxit.units import (
    DEFAULT_OUTPUT_PROFILE,
    _infer_canonical_units_from_metrics,
    _scale_metrics_for_output,
    short_error,
)

logger = logging.getLogger("fluxit")


#: Output columns that carry text, not numbers. Two shapes: a suffix that
#: names a choice the engine made (which time-lag method ran, which spectral
#: correction path was taken and why), and the BADM instrument descriptors,
#: which are model and manufacturer names. Everything else in the metric key
#: list is a measurement or a count.
_TEXT_COLUMN_SUFFIXES = (
    "_SCF_PATH", "_SCF_PATH_REASON", "_SCF_METHOD", "_TLAG_METHOD", "_TLAG_CLASS",
    "_TLAG_DONOR", "_TLAG_DECISION", "_DETECTION_METHOD",
    # the water-vapour flux a correction used: the H2O column's output name,
    # with :wpl/:raw for H
    "_WPL_H2O_SOURCE", "_HUMCORR_H2O_SOURCE",
    # which WPL terms a gas flux carries: dilution+thermal, or thermal
    "_WPL_TERMS",
    # why a gas flux is not computed (fluxes.closed_path_left_out)
    "_NO_FLUX_REASON",
)
#: Prefixes whose columns are text. BADM_INST_ is NOT among them: most
#: of that family is numeric (heights, tube geometry, intervals), and
#: only the descriptors below are strings.
_TEXT_COLUMN_PREFIXES = ("MANUFACTURER_", "TIMESTAMP_")
#: Why an "ok" row computed no flux (``ResultRow.no_flux_reason``), empty
#: where it computed one. The last column of the schema; like any column no
#: slot fills, it is dropped from a run in which every slot has a flux.
NO_FLUX_REASON_COLUMN = "NO_FLUX_REASON"
_TEXT_COLUMN_NAMES = frozenset({
    "TIMELAG_DETECTION_METHOD",
    "T_SONIC_SOURCE",
    # where TA_USED came from (thermodynamics.TA_SOURCE_*)
    "TA_USED_SOURCE",
    # "dry_air" where the humidity was unknown
    # (thermodynamics.AIR_DENSITY_DRY_AIR)
    "AIR_DENSITY_ASSUMPTION",
    NO_FLUX_REASON_COLUMN,
})
#: The BADM instrument descriptors that are names rather than numbers.
_TEXT_BADM_SUFFIXES = ("_MODEL_SA", "_MODEL_GA", "_SA_WIND_FORMAT",
                       "_SA_NORTH_ALIGNEMENT", "_GA_PATH_TYPE",
                       # the sonic's wref as written, e.g. "spar" (output_badm)
                       "_SA_GILL_ALIGN")
#: The per-gas analyser model, ``BADM_INST_MODEL_GA_<gas>`` (output_badm):
#: the gas is any in the species registry, so it is matched by its prefix.
_TEXT_BADM_PREFIXES = ("BADM_INST_MODEL_GA_",)


def is_text_column(key: str) -> bool:
    """Whether an output column holds text rather than a number.

    The parquet schema used to type every metric column float64, which fails
    on the first row for any run that records a correction path or a time-lag
    method -- that is, any run with spectral corrections.
    """
    if key in _TEXT_COLUMN_NAMES:
        return True
    # where each storage term came from: profile | single_point
    if key in storage_source_keys():
        return True
    if key.startswith(_TEXT_COLUMN_PREFIXES):
        return True
    if key.startswith("BADM_INST_"):
        return key.endswith(_TEXT_BADM_SUFFIXES) or key.startswith(_TEXT_BADM_PREFIXES)
    return key.endswith(_TEXT_COLUMN_SUFFIXES)


def _arrow_type(pa, key: str):
    """Arrow type for an output column: string where it holds text."""
    return pa.string() if is_text_column(key) else pa.float64()


_MISSING_NUMBERS = (-9999.0, -6999.0)


def _carries_value(v: Any) -> bool:
    """Whether an output cell holds a result rather than a missing-value mark."""
    if v is None:
        return False
    if isinstance(v, str):
        return v.strip() != ""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return True
    return f == f and f not in _MISSING_NUMBERS


def _csv_cell(v: Any, err_label: str) -> Any:
    """A metric as the CSV writes it: the missing-value label for None or NaN."""
    return err_label if v is None or (isinstance(v, float) and (v != v)) else v


def _listed_as_text(key: str) -> bool:
    """Whether :mod:`fluxit.extra_metrics` lists ``key`` as text
    (``rand_uncer.form.<FLUX>``, ``<TERM>_SOURCE``)."""
    entry = extra_metrics.matching(key)
    return entry is not None and entry.unit == "text"


def _parquet_cell(v: Any, text: bool) -> Any:
    """A kept extra value as its parquet column takes it."""
    if v is None:
        return None
    if text:
        return str(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


#: The start of a failed row's ``reason`` when the row's values could not be
#: scaled for output (fluxit-285); the exception follows it.
SCALING_FAILED = "output scaling failed"

class _NotResumable(Exception):
    """Why an output's rows cannot be resumed from (the message)."""


@dataclass
class Checkpoint:
    last_written_ts: Optional[int] = None


def checkpoint_file(syscfg: SysCfg) -> pathlib.Path:
    if syscfg.checkpoint_path:
        return syscfg.checkpoint_path
    return syscfg.output_path.with_suffix(syscfg.output_path.suffix + ".ckpt.json")


def load_checkpoint(syscfg: SysCfg) -> Checkpoint:
    p = checkpoint_file(syscfg)
    if p.exists():
        try:
            return Checkpoint(**json.loads(p.read_text()))
        except Exception as e:
            logger.warning("Failed to read checkpoint, starting fresh: %s", e)
    return Checkpoint()


def save_checkpoint(syscfg: SysCfg, cp: Checkpoint) -> None:
    p = checkpoint_file(syscfg)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"last_written_ts": cp.last_written_ts}))
    import time
    for attempt in range(5):
        try:
            tmp.replace(p)
            return
        except PermissionError:
            if attempt < 4:
                time.sleep(0.2)
            else:
                raise


# Keys read from a slot result for next-slot single-point storage. Snapshot
# only what the storage formulas need — we keep the rest of ``row.data`` out
# of memory.
_STORAGE_SNAPSHOT_KEYS = (
    "TA_USED", "PA_USED",
    # Wet mole fractions (EP's ``chi`` — preferred for storage).
    "CO2", "H2O", "CH4", "N2O",
    # Mixing ratios kept as a fallback if the wet mole-fraction column
    # is absent (open-path setups where MF is not computed).
    "CO2_DRY", "H2O_DRY", "CH4_DRY", "N2O_DRY",
    "AIR_RHO_CP", "RHO_CP",
    "SPECIFIC_HEAT_EVAP", "LAMBDA",
)


def _snapshot_storage_inputs(data: Dict[str, Any]) -> Dict[str, Any]:
    """Pluck only the columns single-point storage needs for the next slot."""
    if not isinstance(data, dict):
        return {}
    return {k: data[k] for k in _STORAGE_SNAPSHOT_KEYS if k in data}


@dataclass
class ResultRow:
    timestamp: int
    ts_label: str
    data: Dict[str, Any]
    file_path: Optional[str]
    file_hash: Optional[str]
    status: str
    reason: Optional[str] = None
    units_current: Optional[Dict[str, str]] = None
    #: Why a row whose ``status`` is ``"ok"`` computed no flux, or ``None``
    #: when it did: a slot a raw-pipeline gate ended (``raw.max_missing_percent``
    #: excluding a wind component) still runs downstream and writes its row
    #: -- biomet means and all -- as it always has, but the run's summary and
    #: exit status count it as skipped, not as a flux. So does a slot that
    #: kept its wind and ended with no finite flux (no air temperature, say).
    #: The row carries it as ``NO_FLUX_REASON``.
    no_flux_reason: str | None = None


class OrderedWriter:
    BASE_COLS = ("project_id", "timestamp", "ts_label", "status", "reason", "file_path", "file_hash")

    def __init__(self, syscfg: SysCfg, slots: List, project_id: str, project_version: str,
                 slot_res_keys: list[str] | None = None,
                 storage_z: float | None = None,
                 utc_offset: timedelta | None = None,
                 position=None):
        self.syscfg = syscfg
        # The site's standard-time offset, for the FLUXNET timestamps of a
        # row that has no result (None: such rows carry none).
        self._utc_offset = utc_offset
        # The site's (latitude, longitude), or a callable giving it in force
        # at a slot, for the NIGHT and SW_IN_POT of a row that has no result
        # (None: such rows carry none).
        self._position = position
        self.slots = slots
        self.project_id = project_id
        self.project_version = project_version
        self.idx_by_ts: Dict[int, int] = {s.timestamp: i for i, s in enumerate(slots)}
        self.next_idx: int = 0
        self.buffer: Dict[int, ResultRow] = {}
        self._pa_writer = None
        self._csv_fh = None
        self._csv_writer = None
        self._csv_header_written = False
        self.slot_res_keys = slot_res_keys or []
        if not self.slot_res_keys:
            logger.warning("No slot_res_keys provided; output will include base columns only.")
        # Single-point storage state — populated after each successful write
        # so the next slot can reference the previous slot's mean values.
        self._storage_z = storage_z
        self._slot_seconds = int(syscfg.slot_seconds or 0)
        self._prev_storage_inputs: Optional[Dict[str, Any]] = None
        self._prev_storage_ts: Optional[int] = None
        # Metric columns some written row carried a value for; the rest are
        # listed by the run summary (unfilled_columns).
        self._filled: set[str] = set()
        self._resumed = False
        # A resumed parquet output's earlier rows, written first when the
        # file is opened again (a parquet file cannot be appended to).
        self._carried = None
        self._pa = self._pq = self._schema = None
        # The extra columns (fluxit-226): every key fluxit.extra_metrics lists
        # that a written row carries outside the schema, kept per row in
        # write order and appended as columns when the writer closes.
        self._schema_set = set(self.BASE_COLS) | set(self.slot_res_keys)
        self._is_extra: Dict[str, bool] = {}
        self._extra_rows: List[Dict[str, Any]] = []
        self._extra_filled: set[str] = set()
        # The unit each column's values were written in, as the scaling left
        # them (units._scale_metrics_for_output); the output's unit table
        # (fluxit.output_units) is written from it when the writer closes.
        self._units: dict[str, str] = {}
        # The rows whose scaling for output raised, by error: each is written
        # as a failed slot, and each error is said once when the writer closes.
        self._scaling_failures: dict[str, int] = {}
        # The values whose own conversion raised, by (column, error): each is
        # written missing in its slot, the slot stays ok (fluxit-287).
        self._variable_failures: dict[tuple[str, str], int] = {}
        self._open_sink()

    def _open_sink(self) -> None:
        if self.syscfg.output_format.lower() == "parquet":
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq
                self._pa = pa
                self._pq = pq
                fields = [
                    pa.field("project_id", pa.string()),
                    pa.field("timestamp", pa.int64()),
                    pa.field("ts_label", pa.string()),
                    pa.field("status", pa.string()),
                    pa.field("reason", pa.string()),
                    pa.field("file_path", pa.string()),
                    pa.field("file_hash", pa.string()),
                ]
                for key in self.slot_res_keys:
                    fields.append(pa.field(key, _arrow_type(pa, key)))
                self._schema = pa.schema(fields)
                self.syscfg = dataclasses_replace(self.syscfg, output_format="parquet")
                return
            except ImportError as e:
                # pyarrow is genuinely absent: CSV is the right answer, and
                # the path is renamed so the file is not a mislabelled .parquet.
                logger.warning("pyarrow is not available (%s); writing CSV to "
                               "%s instead.", e,
                               self.syscfg.output_path.with_suffix(".csv"))
                self.syscfg = dataclasses_replace(
                    self.syscfg,
                    output_path=self.syscfg.output_path.with_suffix(".csv"))
        self.syscfg = dataclasses_replace(self.syscfg, output_format="csv")

    def _is_parquet(self) -> bool:
        return self.syscfg.output_format.lower() == "parquet"

    def _ensure_open(self) -> None:
        """Open the output at the first row it gets, not when the writer is
        made: a resumed run (:meth:`restore_progress`) appends to the rows an
        earlier process wrote, where opening the file to write at once
        truncated them (fluxit-229)."""
        if self._pa_writer is not None or self._csv_fh is not None:
            return
        if not self._resumed:
            # An earlier run's unit table describes an output this one
            # replaces: it goes with it, so a run that never writes its own
            # (killed, or the table fails at close) leaves none (fluxit-287).
            self._drop_units()
        if self._is_parquet():
            self._pa_writer = self._pq.ParquetWriter(str(self.syscfg.output_path),
                                                     self._schema)
            if self._carried is not None:
                self._pa_writer.write_table(self._carried)
                self._carried = None
            return
        mode = "a" if self._resumed else "w"
        self._csv_fh = self.syscfg.output_path.open(mode, newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_fh)

    def _close_sink(self) -> None:
        # A run that wrote nothing still leaves its output, as one that
        # opened the file when the writer was made did; a resumed run's
        # output is the earlier process's, left as it is.
        if not self._resumed:
            self._ensure_open()
        if self._pa_writer:
            self._pa_writer.close()
            self._pa_writer = None
        if self._csv_fh:
            self._csv_fh.flush()
            self._csv_fh.close()
            self._csv_fh = None

    def _write_one(self, row: ResultRow) -> None:
        rec = {
            "project_id": self.project_id,
            "timestamp": int(row.timestamp),
            "ts_label": row.ts_label,
            "status": row.status,
            "reason": row.reason,
            "file_path": row.file_path,
            "file_hash": row.file_hash,
        }

        # ── Single-point storage (in SI; converted by the unit pipeline below) ──
        # Computed before unit scaling so values land in the same canonical
        # space as their flux counterparts (mol/m²/s for gas storages,
        # W/m² for energy storages).
        storage_extras: Dict[str, Any] = {}
        if row.status == "ok" and isinstance(row.data, dict) \
                and row.data and self._slot_seconds > 0:
            single_point: dict[str, Any] = {}
            if (self._prev_storage_inputs is not None
                    and self._prev_storage_ts is not None
                    and int(row.timestamp) - self._prev_storage_ts == self._slot_seconds):
                # A callable gives the height the slot itself was measured
                # at: a sonic raised mid-record changes the storage term.
                z = (self._storage_z(int(row.timestamp))
                     if callable(self._storage_z) else self._storage_z)
                single_point = compute_single_point_storage(
                    row.data, self._prev_storage_inputs,
                    z=z, slot_seconds=self._slot_seconds,
                )
            # The unsuffixed storage terms: a profile's value where one
            # exists, the single point's elsewhere. There is no profile
            # source yet; its reader's values for this slot replace ``None``
            # here, the one place they enter, and nothing else changes.
            storage_extras = {**single_point,
                              **fill_storage_columns(single_point, profile=None)}
            if storage_extras:
                row.data.update(storage_extras)
            # Snapshot inputs for the next slot regardless of whether we
            # produced a storage value this round (lets us recover after
            # one bad slot).
            self._prev_storage_inputs = _snapshot_storage_inputs(row.data)
            self._prev_storage_ts = int(row.timestamp)
        elif row.status != "ok":
            # Reset the chain on a failed/missing slot — EP also skips.
            self._prev_storage_inputs = None
            self._prev_storage_ts = None

        try:
            units_current = row.units_current or _infer_canonical_units_from_metrics(row.data)
            # Storage extras land in row.data after slot_task captured
            # ``units_current``; re-infer for those keys so the unit
            # pipeline picks them up (mol/m²/s → µmol/m²/s for SC_SINGLE,
            # W/m² → W/m² for SH_SINGLE, etc.).
            if storage_extras:
                from_storage = _infer_canonical_units_from_metrics(storage_extras)
                units_current = dict(units_current or {})
                for k, v in from_storage.items():
                    units_current.setdefault(k, v)
            written_units: dict[str, str] = {}
            failed_keys: dict[str, str] = {}
            metrics_dict = _scale_metrics_for_output(
                self.syscfg.cfg,
                row.data,
                units_current,
                ini_path=self.syscfg.cfg.get("__ini_path__", ""),
                written_units=written_units,
                failures=failed_keys,
            )
            self._keep_units(written_units, row.ts_label)
        except Exception as e:  # noqa: BLE001 -- the row is written as a failed slot
            # A failure tied to no one variable: writing the row as computed
            # put SI values under a header and a unit table that name the
            # profile's units (fluxit-285).
            self._fail_unscaled(row, rec, short_error(e))
            metrics_dict = {}
        else:
            # A failure tied to one variable writes that variable missing and
            # leaves the slot ok (fluxit-287).
            for key, error in failed_keys.items():
                self._variable_failures[(key, error)] = \
                    self._variable_failures.get((key, error), 0) + 1

        # TIMESTAMP_START / _END are the slot's, not a result: the output
        # contract has them on every row, including one that failed, was
        # skipped or had no file, whose data is empty.
        # A callable gives the offset in force at the slot itself, as
        # ``_storage_z`` does for the height: the offset is a timeline key.
        utc_offset = (self._utc_offset(int(row.timestamp))
                      if callable(self._utc_offset) else self._utc_offset)
        if utc_offset is not None and self._slot_seconds > 0:
            stamp_keys = [k for k in ("TIMESTAMP_START", "TIMESTAMP_END",
                                      "DOY_START", "DOY_END")
                          if k in self.slot_res_keys
                          and not _carries_value(metrics_dict.get(k))]
            if stamp_keys:
                stamps = derive_timestamps(int(row.timestamp), self._slot_seconds,
                                           utc_offset)
                metrics_dict = {**metrics_dict, **{k: stamps[k] for k in stamp_keys}}
        # So are NIGHT and SW_IN_POT: the sun at the slot's midpoint over the
        # site, never a measurement. A row without them broke every night
        # that touched a gap in the record, and lost the nights a gap held
        # whole, for a reader that marks the nights by them (fluxit-225).
        sun_keys = [k for k in ("NIGHT", "SW_IN_POT")
                    if k in self.slot_res_keys and not _carries_value(metrics_dict.get(k))]
        if sun_keys and self._slot_seconds > 0:
            where = (self._position(int(row.timestamp)) if callable(self._position)
                     else self._position)
            if where is not None:
                sun = derive_night_swin(int(row.timestamp), self._slot_seconds,
                                        timedelta(0), where[0], where[1])
                metrics_dict = {**metrics_dict, **{k: sun[k] for k in sun_keys if k in sun}}

        for key in self.slot_res_keys:
            if key not in self._filled and _carries_value(metrics_dict.get(key)):
                self._filled.add(key)
        self._keep_extras(metrics_dict)

        self._ensure_open()
        if self._pa_writer:
            for key in self.slot_res_keys:
                rec[key] = metrics_dict.get(key)
            tbl = self._pa.Table.from_pylist([rec], schema=self._schema)
            self._pa_writer.write_table(tbl)
            return

        mk = list(self.slot_res_keys)
        if not self._csv_header_written:
            header = list(self.BASE_COLS) + mk
            self._csv_writer.writerow(header)
            self._csv_header_written = True

        err_label = self._err_label()

        def _metric_value(key: str):
            return _csv_cell(metrics_dict.get(key), err_label)

        self._csv_writer.writerow([
            rec["project_id"],
            rec["timestamp"],
            rec["ts_label"],
            rec["status"],
            rec["reason"],
            rec["file_path"],
            rec["file_hash"],
        ] + [_metric_value(k) for k in mk])

    def _fail_unscaled(self, row: ResultRow, rec: dict[str, Any], error: str) -> None:
        """Make ``row``, whose values could not be scaled for output, a failed
        slot: ``status`` "error", a reason naming the failure, no data. The
        row object is the run's: the rows :meth:`submit` returns are what the
        run's summary counts. Like any failed slot it ends the storage chain,
        and its timestamps are written as for any row without a result."""
        row.status = "error"
        row.reason = f"{SCALING_FAILED}: {error}"
        row.data = {}
        row.no_flux_reason = None
        rec["status"], rec["reason"] = row.status, row.reason
        self._prev_storage_inputs = None
        self._prev_storage_ts = None
        self._scaling_failures[error] = self._scaling_failures.get(error, 0) + 1

    def _say_scaling_failures(self) -> None:
        """One error line per distinct scaling failure, with the slots it hit."""
        for error, n in self._scaling_failures.items():
            logger.error("Output scaling failed in %d slot(s) (%s); each is written as a "
                         "failed slot, with no data.", n, error)
        for (key, error), n in self._variable_failures.items():
            logger.error("Output scaling of %s failed in %d slot(s) (%s); its value is "
                         "written missing there, the rest of each row as computed.",
                         key, n, error)

    def scaling_failed_columns(self) -> dict[str, int]:
        """``{column: slots}``: the columns written missing in some slot
        because their own conversion for output failed, with the number of
        slots, for the run's summary (fluxit-287)."""
        out: dict[str, int] = {}
        for (key, _error), n in self._variable_failures.items():
            out[key] = out.get(key, 0) + n
        return out

    def _err_label(self) -> str:
        """The missing-value label of the output.

        FLUXNET / ICOS convention: ``-9999`` (matches EP's default at
        write_processing_project_variables.f90:327). Other output profiles
        keep ``NaN`` for plain CSV interoperability."""
        cfg_label = self.syscfg.cfg.get("output.err_label")
        if cfg_label is not None and str(cfg_label).strip() != "":
            return str(cfg_label)
        if (str(self.syscfg.cfg.get("units.output_profile") or DEFAULT_OUTPUT_PROFILE).upper()
                == "FLUXNET"):
            return "-9999"
        return "NaN"

    def _keep_units(self, written_units: dict[str, str], ts_label: str) -> None:
        """Keep the units a row's values were written in. A column has one
        unit for the whole file; a row that wrote it in another is said."""
        for key, unit in written_units.items():
            had = self._units.setdefault(key, unit)
            if had != unit:
                logger.warning("%s of %s was written in %s where earlier rows were in %s; "
                               "the unit table names %s.", key, ts_label, unit, had, had)

    def _keep_extras(self, metrics_dict: Dict[str, Any]) -> None:
        """Keep the row's values of the keys :mod:`fluxit.extra_metrics` lists
        that the schema does not carry (fluxit-226)."""
        kept: Dict[str, Any] = {}
        for key, value in (metrics_dict or {}).items():
            if key in self._schema_set:
                continue
            is_extra = self._is_extra.get(key)
            if is_extra is None:
                is_extra = (extra_metrics.matching(key) is not None
                            and not extra_metrics.not_offered(key))
                self._is_extra[key] = is_extra
            if not is_extra:
                continue
            kept[key] = value
            if key not in self._extra_filled and _carries_value(value):
                self._extra_filled.add(key)
        self._extra_rows.append(kept)

    def extra_columns(self) -> list[str]:
        """The extra columns the output gets: every key
        :data:`fluxit.extra_metrics.EXTRA_METRICS` lists that some written
        row carried a value for outside the schema, in the table's order and
        by name within an entry. A key no row has a value for is no column:
        the run did not have it."""
        order = {e.key: i for i, e in enumerate(extra_metrics.EXTRA_METRICS)}

        def _rank(key: str) -> tuple[int, str]:
            entry = extra_metrics.matching(key)
            return (order[entry.key] if entry is not None else len(order), key)
        return sorted(self._extra_filled, key=_rank)

    def _append_extra_columns(self) -> None:
        """Append :meth:`extra_columns` to the closed output, in place.

        The rows are written as they come, so a key a later half hour first
        carries (the storage terms start at the second slot, a diagnostic
        count at the first slot an instrument flags) cannot be in the header
        when the first row is written: the columns are added once every row
        is, the file replaced in one step. The rows of the file are the ones
        this process wrote, in order. A resumed run's file also holds the
        rows an earlier process wrote, whose extra values died with it: it
        adds no extra columns, and says so (fluxit-229)."""
        columns = self.extra_columns()
        path = self.syscfg.output_path
        if not columns or not path.exists():
            return
        if self._resumed:
            logger.info("The extra columns (%d) are not added to a resumed output: the "
                        "earlier process's rows are in it, their values of those keys "
                        "are not. Run again to a new output to have them: %s",
                        len(columns), ", ".join(columns))
            return
        from fluxit.atomic import written_beside
        if self.syscfg.output_format.lower() == "parquet":
            pa, pq = self._pa, self._pq
            table = pq.read_table(str(path))
            if table.num_rows != len(self._extra_rows):
                logger.warning("The output has %d rows and the writer kept %d; the "
                               "extra columns are not added.", table.num_rows,
                               len(self._extra_rows))
                return
            for key in columns:
                text = is_text_column(key) or _listed_as_text(key)
                values = [_parquet_cell(r.get(key), text) for r in self._extra_rows]
                table = table.append_column(
                    pa.field(key, pa.string() if text else pa.float64()),
                    pa.array(values, type=pa.string() if text else pa.float64()))
            with written_beside(path) as tmp:
                pq.write_table(table, str(tmp))
        else:
            with path.open(newline="", encoding="utf-8") as fh:
                rows = list(csv.reader(fh))
            if not rows or len(rows) - 1 != len(self._extra_rows):
                logger.warning("The output has %d rows and the writer kept %d; the "
                               "extra columns are not added.", max(len(rows) - 1, 0),
                               len(self._extra_rows))
                return
            err_label = self._err_label()
            with written_beside(path) as tmp, tmp.open("w", newline="", encoding="utf-8") as fh:
                out = csv.writer(fh)
                out.writerow(rows[0] + columns)
                for row, kept in zip(rows[1:], self._extra_rows):
                    out.writerow(row + [_csv_cell(kept.get(k), err_label) for k in columns])
        logger.info("Extra columns written (%d), the keys of fluxit.extra_metrics the "
                    "half hours carried: %s", len(columns), ", ".join(columns))

    def _synth_missing(self, idx: int) -> ResultRow:
        s = self.slots[idx]
        return ResultRow(
            timestamp=s.timestamp,
            ts_label=s.ts_label,
            data={},
            file_path=None,
            file_hash=None,
            status="missing",
            reason="no_file",
        )

    def restore_progress(self, cp: Checkpoint) -> None:
        """Resume after the rows an earlier process wrote to this output.

        The output itself says where to resume, not the checkpoint alone:
        the run resumes after the last whole row in the file, which it
        appends to (a parquet output is read and written again first). A
        row cut short by a killed process is dropped. When the output is
        gone, unreadable, has another run's columns, or ends on a half hour
        this run does not have, the run writes it again from its first half
        hour and the log says why: nothing is appended to a file it cannot
        vouch for (fluxit-229)."""
        self.next_idx = 0
        self.buffer.clear()
        self._csv_header_written = False
        self._resumed = False
        self._carried = None
        if not cp.last_written_ts:
            return
        path = self.syscfg.output_path
        try:
            last_ts, carried, cut_at = self._written_so_far(path)
        except _NotResumable as why:
            logger.warning("The checkpoint %s says %s holds the half hours up to %s, but %s: "
                           "the output is written again from its first half hour.",
                           checkpoint_file(self.syscfg).name, path.name,
                           cp.last_written_ts, why)
            return
        if cut_at is not None:
            with path.open("r+b") as fh:
                fh.truncate(cut_at)
            logger.info("%s ended in a row cut short, dropped; the run writes that "
                        "half hour again.", path.name)
        if last_ts is not None and last_ts != cp.last_written_ts:
            logger.info("The checkpoint names %s and the output's last row %s; the run "
                        "resumes after the output's.", cp.last_written_ts, last_ts)
        self._resumed = True
        self._csv_header_written = True
        self._carried = carried
        self.next_idx = 0 if last_ts is None else self.idx_by_ts[last_ts] + 1
        next_label = self.slots[self.next_idx].ts_label if self.next_idx < len(self.slots) else "<done>"
        logger.info("Checkpoint restored: resume at idx %d (ts=%s)", self.next_idx, next_label)

    def _written_so_far(self, path: pathlib.Path):
        """``(last timestamp, parquet table, truncate at)`` of the rows an
        earlier process wrote to ``path``; raises :class:`_NotResumable`
        with the reason when they cannot be resumed from."""
        if not path.exists():
            raise _NotResumable("the file is not there")
        header = list(self.BASE_COLS) + list(self.slot_res_keys)
        if self._is_parquet():
            try:
                table = self._pq.read_table(str(path))
            except Exception as e:  # any unreadable file is one reason
                raise _NotResumable(f"it cannot be read ({type(e).__name__}: {e}); a "
                                    "parquet output a killed process left has no "
                                    "footer") from e
            if table.schema.names != header:
                raise _NotResumable("its columns are not this run's")
            stamps = table.column("timestamp").to_pylist()
            last = int(stamps[-1]) if stamps else None
            if last is not None and last not in self.idx_by_ts:
                raise _NotResumable(f"its last row ({last}) is not a half hour of this run")
            return last, table, None
        try:
            data = path.read_bytes()
        except OSError as e:
            raise _NotResumable(f"it cannot be read ({e})") from e
        end = data.rfind(b"\n") + 1
        rows = list(csv.reader(io.StringIO(data[:end].decode("utf-8", errors="replace"),
                                           newline="")))
        if not rows or rows[0] != header:
            raise _NotResumable("its columns are not this run's" if rows
                                else "it holds no header")
        last = None
        if len(rows) > 1:
            try:
                last = int(rows[-1][1])
            except (IndexError, ValueError) as e:
                raise _NotResumable("its last row has no timestamp") from e
            if last not in self.idx_by_ts:
                raise _NotResumable(f"its last row ({last}) is not a half hour of this run")
        return last, None, (end if end < len(data) else None)

    def submit(self, row: Optional[ResultRow]) -> List[ResultRow]:
        written: List[ResultRow] = []
        if row is not None:
            idx = self.idx_by_ts.get(row.timestamp)
            if idx is None:
                logger.error("Result for unknown timestamp %s ignored.", row.ts_label)
            else:
                self.buffer[idx] = row

        while self.next_idx < len(self.slots):
            if self.next_idx in self.buffer:
                r = self.buffer.pop(self.next_idx)
                self._write_one(r)
                written.append(r)
                self.next_idx += 1
                continue
            s = self.slots[self.next_idx]
            if s.file_path is None and s.store_dir is None:
                r = self._synth_missing(self.next_idx)
                self._write_one(r)
                written.append(r)
                self.next_idx += 1
                continue
            break
        # The rows are on disk before the caller's checkpoint says they are:
        # a process killed after it saves the checkpoint has written them.
        if written and self._csv_fh is not None:
            self._csv_fh.flush()
        return written

    def flush_placeholders(self) -> List[ResultRow]:
        return self.submit(None)

    def is_done(self) -> bool:
        return self.next_idx >= len(self.slots)

    def close(self) -> None:
        self._say_scaling_failures()
        self._close_sink()
        try:
            self._append_extra_columns()
        except Exception as e:  # noqa: BLE001 -- the output stays as written
            logger.warning("The extra columns could not be added to %s (%s: %s); the "
                           "output keeps its schema's columns.", self.syscfg.output_path,
                           type(e).__name__, e)
        try:
            self._write_units()
        except Exception as e:  # noqa: BLE001 -- the output stays as written
            # The table already there (a resumed run's earlier one) does not
            # describe the output as it now is.
            dropped = self._drop_units()
            logger.warning("The unit table of %s could not be written (%s: %s); the output "
                           "has none%s.", self.syscfg.output_path, type(e).__name__, e,
                           "" if dropped else " (and the earlier table could not be removed)")

    def _drop_units(self) -> bool:
        """Remove the unit table beside the output, if there is one; whether
        none is left."""
        from fluxit import output_units
        try:
            output_units.units_path(self.syscfg.output_path).unlink(missing_ok=True)
        except OSError as e:
            logger.warning("The unit table beside %s could not be removed (%s).",
                           self.syscfg.output_path, e)
            return False
        return True

    def _write_units(self) -> None:
        """Write the output's unit table beside it (:mod:`fluxit.output_units`):
        one unit for every column the file has. A resumed run keeps the units
        the earlier process recorded for the rows it wrote."""
        from fluxit import output_units
        path = self.syscfg.output_path
        if not path.exists():
            return
        columns = list(self.BASE_COLS) + list(self.slot_res_keys)
        if not self._resumed:
            columns += self.extra_columns()
        recorded = dict(self._units)
        if self._resumed:
            try:
                earlier = output_units.read_units(path)
            except (OSError, ValueError, TypeError):
                earlier = {}
            for key, unit in earlier.items():
                recorded.setdefault(key, unit)
        # A resumed run cannot see which columns the earlier rows filled: it
        # counts every column as filled, so none takes a profile's unit unseen.
        filled = (set(columns) if self._resumed
                  else self._filled | self._extra_filled)
        output_units.write_units(path, columns, recorded, self.syscfg.cfg, filled)

    def unfilled_columns(self) -> list[str] | None:
        """The written metric columns no half hour of this run has a value
        in, in schema order; ``None`` for a resumed run, which cannot see
        the rows an earlier process wrote.

        Every schema column is written, filled or not (fluxit-089): the
        schema already holds only what the metadata declares an input for
        and a switched-on step makes, so a column empty all run is a
        result -- a sensor dead all run, say -- and the run summary lists
        it rather than the file losing it.
        """
        if self._resumed:
            return None
        return [k for k in self.slot_res_keys if k not in self._filled]
