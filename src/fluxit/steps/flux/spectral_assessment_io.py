"""I/O helpers for spectral assessment results and diagnostics.

Handles reading/writing the spectral_assessment.json result file and
reading the diagnostics parquet files (summary.parquet, spectra.parquet).
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow import concat_tables as pa_concat

from fluxit import atomic
from fluxit.steps.flux.spectral_assessment import (
    CorrectionFactorModel,
    FcRhModel,
    SpectralAssessmentConfig,
    SpectralAssessmentResult,
    TFParams,
    recorded_tf_source,
)

logger = logging.getLogger("fluxit")

_ASSESSMENT_VERSION = 2


def _fc_rh_to_dict(m) -> dict:
    """Serialize an FcRhModel (or a legacy (A,B,C) tuple) to JSON."""
    if hasattr(m, "A"):
        return {"A": m.A, "B": m.B, "C": m.C,
                "rh_scale": m.rh_scale, "fc_max_rh": m.fc_max_rh}
    A, B, C = m
    return {"A": A, "B": B, "C": C, "rh_scale": "percent", "fc_max_rh": None}


def _dict_to_fc_rh(d: dict) -> FcRhModel:
    return FcRhModel(d["A"], d["B"], d["C"],
                     d.get("rh_scale", "percent"), d.get("fc_max_rh"))


# ──────────────────────────────────────────────────────────────────────
# Assessment JSON I/O
# ──────────────────────────────────────────────────────────────────────

def write_assessment(result: SpectralAssessmentResult, path: Path,
                     reduction: dict | None = None) -> None:
    """Write spectral assessment results to JSON.

    Parameters
    ----------
    result : SpectralAssessmentResult
    path : output file path (e.g. the project's own
        <store>/ec/assessment/<project id>/spectral_assessment.json)
    reduction : the store manifest's reduction signature
        (``reduce.reduction_signature``) at the time the diagnostics were
        read -- what these fits are fits *to*. ``run`` compares it with the
        store's and recomputes the assessment when they differ.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    doc: dict[str, Any] = {
        "version": _ASSESSMENT_VERSION,
        "classification_mode": result.classification_mode,
        "config": _config_to_dict(result.config),
        "tf_params": _tf_params_to_dict(result.tf_params),
        "h2o_fc_model": None,
        "ibrom_stable": None,
        "ibrom_unstable": None,
    }
    if reduction:
        doc["reduction"] = reduction

    # Phase B rolling-mode extensions
    if result.period_timestamps is not None:
        doc["period_timestamps"] = result.period_timestamps
    if result.h2o_fc_periods is not None:
        doc["h2o_fc_periods"] = {
            k: _fc_rh_to_dict(v) for k, v in result.h2o_fc_periods.items()
        }
    # Every sorbing gas's per-period models, H2O's included: a gas missing
    # here has no rolling cut-off after a reload (only H2O has the
    # ``h2o_fc_periods`` fallback).
    if result.sorbing_fc_periods:
        doc["sorbing_fc_periods"] = {
            gas: {k: _fc_rh_to_dict(v) for k, v in periods.items()}
            for gas, periods in result.sorbing_fc_periods.items()
        }

    if result.h2o_fc_model is not None:
        doc["h2o_fc_model"] = _fc_rh_to_dict(result.h2o_fc_model)
    # Every sorbing gas's fc(RH) model, H2O's included: the correction reads
    # this map first, so a gas missing here is published uncorrected after a
    # reload (only H2O has the ``h2o_fc_model`` fallback).
    if result.sorbing_fc_models:
        doc["sorbing_fc_models"] = {
            gas: _fc_rh_to_dict(m)
            for gas, m in result.sorbing_fc_models.items()
        }

    if result.ibrom_stable is not None:
        doc["ibrom_stable"] = asdict(result.ibrom_stable)

    if result.ibrom_unstable is not None:
        doc["ibrom_unstable"] = asdict(result.ibrom_unstable)

    if result.selection_report is not None:
        doc["selection_report"] = result.selection_report
    # Only when there is something to say: an assessment of every gas is
    # written as before.
    if result.notes:
        doc["notes"] = list(result.notes)
    # A cospectral fit's rotation to the pipeline's lags (``relag_to_pipeline``).
    if result.relag is not None:
        doc["relag"] = result.relag
    # The fc(RH) endpoint guard's pooling, which the correction follows to
    # find a pooled class's fit.
    if result.pooled_classes:
        doc["pooled_classes"] = {
            gas: {str(cls): into for cls, into in pooled.items()}
            for gas, pooled in result.pooled_classes.items()
        }

    with atomic.written_beside(Path(path)) as tmp, open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, allow_nan=False, default=_json_default)

    logger.info("Wrote spectral assessment to %s", path)


def read_assessment(path: Path) -> SpectralAssessmentResult:
    """Read spectral assessment results from JSON.

    Parameters
    ----------
    path : path to spectral_assessment.json

    Returns
    -------
    SpectralAssessmentResult
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)

    version = doc.get("version", 1)
    if version > _ASSESSMENT_VERSION:
        logger.warning("Assessment file version %d > expected %d; "
                       "some fields may be unrecognized.", version, _ASSESSMENT_VERSION)

    # Parse config: one that does not say its transfer function's source is
    # refused, not read as either (fluxit-214).
    recorded_tf_source(doc.get("config"), f"The spectral assessment {path}")
    config = _dict_to_config(doc["config"])

    # Parse tf_params
    tf_params = _dict_to_tf_params(doc.get("tf_params", {}))

    # Parse h2o_fc_model
    h2o_fc_model = None
    h2o_doc = doc.get("h2o_fc_model")
    if h2o_doc is not None:
        h2o_fc_model = _dict_to_fc_rh(h2o_doc)
    # A file written before the key existed has only H2O's model, which the
    # correction finds through ``h2o_fc_model``; its other sorbing gases stay
    # uncorrected until the assessment is fitted again.
    sorbing_fc_models = None
    sorbing_doc = doc.get("sorbing_fc_models")
    if sorbing_doc:
        sorbing_fc_models = {gas: _dict_to_fc_rh(d)
                             for gas, d in sorbing_doc.items()}

    # Parse Ibrom models
    ibrom_stable = None
    ibrom_unstable = None
    if doc.get("ibrom_stable"):
        ibrom_stable = CorrectionFactorModel(**doc["ibrom_stable"])
    if doc.get("ibrom_unstable"):
        ibrom_unstable = CorrectionFactorModel(**doc["ibrom_unstable"])

    # Phase B extensions
    classification_mode = doc.get("classification_mode", "static")
    period_timestamps = doc.get("period_timestamps")
    h2o_fc_periods = None
    h2o_fc_per_doc = doc.get("h2o_fc_periods")
    if h2o_fc_per_doc:
        h2o_fc_periods = {k: _dict_to_fc_rh(v) for k, v in h2o_fc_per_doc.items()}
    # A rolling file written before the per-gas map has only H2O's periods;
    # its other sorbing gases stay uncorrected until it is fitted again.
    sorbing_fc_periods = None
    sorbing_per_doc = doc.get("sorbing_fc_periods")
    if sorbing_per_doc:
        sorbing_fc_periods = {
            gas: {k: _dict_to_fc_rh(v) for k, v in periods.items()}
            for gas, periods in sorbing_per_doc.items()
        }

    return SpectralAssessmentResult(
        tf_params=tf_params,
        h2o_fc_model=h2o_fc_model,
        sorbing_fc_models=sorbing_fc_models,
        ibrom_stable=ibrom_stable,
        ibrom_unstable=ibrom_unstable,
        classification_mode=classification_mode,
        period_timestamps=period_timestamps,
        h2o_fc_periods=h2o_fc_periods,
        sorbing_fc_periods=sorbing_fc_periods,
        config=config,
        selection_report=doc.get("selection_report"),
        notes=list(doc.get("notes") or []),
        relag=doc.get("relag"),
        pooled_classes=({gas: {_class_key(cls): into for cls, into in pooled.items()}
                         for gas, pooled in doc["pooled_classes"].items()}
                        if doc.get("pooled_classes") else None),
    )


def _class_key(cls_str: str) -> Any:
    """A class key as the fit made it: an int (month or RH bin) when the JSON
    key reads as one, a float for a fractional RH bin (``55.5``), else the
    string (a rolling period)."""
    for kind in (int, float):
        try:
            return kind(cls_str)
        except ValueError:
            pass
    return cls_str


def _tf_params_to_dict(tf_params: dict) -> dict[str, dict[str, dict]]:
    """Convert {(gas, class_key): TFParams} -> nested JSON-ready dict.

    Output: {"co2": {"1": {"fc": 0.95, "Fn": 1.02, "tf_model": "iir"}, ...}, ...}
    """
    out: dict[str, dict[str, dict]] = {}
    for (gas, cls), tp in tf_params.items():
        if gas not in out:
            out[gas] = {}
        out[gas][str(cls)] = asdict(tp)
    return out


def _dict_to_tf_params(doc: dict) -> dict[tuple[str, Any], TFParams]:
    """Convert nested JSON dict back to {(gas, class_key): TFParams}."""
    result: dict[tuple[str, Any], TFParams] = {}
    for gas, classes in doc.items():
        for cls_str, tp_dict in classes.items():
            result[(gas, _class_key(cls_str))] = TFParams(**tp_dict)
    return result


def _config_to_dict(config: SpectralAssessmentConfig) -> dict:
    """Convert config to JSON-serializable dict."""
    d = asdict(config)
    # Convert tuple values in fit_range to lists
    if 'fit_range' in d:
        d['fit_range'] = {k: list(v) for k, v in d['fit_range'].items()}
    if 'bpcf_bounds' in d:
        d['bpcf_bounds'] = {k: list(v) for k, v in d['bpcf_bounds'].items()}
    # Convert int keys in month_class_map to strings for JSON
    if 'month_class_map' in d:
        d['month_class_map'] = {str(k): v for k, v in d['month_class_map'].items()}
    # Unset (every gas), the key is not recorded: an assessment written before
    # it existed fitted every gas too, and ``run`` compares this dict with the
    # recorded one to decide whether to fit again.
    if d.get('gases') is None:
        d.pop('gases', None)
    # Off, the quality gate is not recorded either, for the same reason: an
    # assessment written before it had no gate or an old one switched off.
    if d.get('quality_gate') == 'off':
        d.pop('quality_gate', None)
    # A power-spectral fit reads no lag: its settings say nothing of one.
    if d.get('pipeline_timelag') is None:
        d.pop('pipeline_timelag', None)
    return d


def _dict_to_config(doc: dict) -> SpectralAssessmentConfig:
    """Convert JSON dict back to SpectralAssessmentConfig (``read_assessment``
    has refused one that names no ``tf_source``)."""
    # Restore tuple values in fit_range
    if 'fit_range' in doc:
        doc['fit_range'] = {k: tuple(v) for k, v in doc['fit_range'].items()}
    if 'bpcf_bounds' in doc:
        doc['bpcf_bounds'] = {k: tuple(v) for k, v in doc['bpcf_bounds'].items()}
    # Restore int keys in month_class_map
    if 'month_class_map' in doc:
        doc['month_class_map'] = {int(k): v for k, v in doc['month_class_map'].items()}

    # A key the config no longer has (the Mauder-Foken gate's, before
    # fluxit-149) is left out, so an assessment written before still loads.
    return SpectralAssessmentConfig(**{k: v for k, v in doc.items()
                                       if k in SpectralAssessmentConfig.__dataclass_fields__})


def _json_default(obj):
    """JSON serializer fallback for numpy types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


# ──────────────────────────────────────────────────────────────────────
# Diagnostics parquet I/O
# ──────────────────────────────────────────────────────────────────────

def read_spectra(
    diagnostics_dir: Path,
    columns: list[str] | None = None,
    months: list[str] | None = None,
) -> pd.DataFrame:
    """Read the (month-partitioned) spectra table. ``columns`` prunes columns;
    ``months`` (``YYYY-MM`` strings) prunes files. Falls back to a legacy
    single ``spectra.parquet`` when the partitioned directory is absent."""
    diagnostics_dir = Path(diagnostics_dir)
    spec_dir = diagnostics_dir / _SPECTRA_DIR
    legacy = diagnostics_dir / "spectra.parquet"
    if spec_dir.is_dir():
        files = sorted(spec_dir.glob("*.parquet"))
        if months is not None:
            keep = set(months)
            files = [f for f in files if f.stem in keep]
        if not files:
            return pd.DataFrame()
        tables = [pq.read_table(str(f), columns=columns) for f in files]
        return pa_concat(tables).to_pandas()
    if legacy.exists():
        return pq.read_table(str(legacy), columns=columns).to_pandas()
    raise FileNotFoundError(
        f"Spectra not found under {spec_dir} or {legacy}")


def spectra_column_names(diagnostics_dir: Path) -> list[str]:
    """Column names of the spectra table without reading any row groups
    (partitioned dir or legacy single file). Raises FileNotFoundError if
    neither exists."""
    diagnostics_dir = Path(diagnostics_dir)
    spec_dir = diagnostics_dir / _SPECTRA_DIR
    if spec_dir.is_dir():
        files = sorted(spec_dir.glob("*.parquet"))
        if files:
            return list(pq.ParquetFile(str(files[0])).schema_arrow.names)
    legacy = diagnostics_dir / "spectra.parquet"
    if legacy.exists():
        return list(pq.ParquetFile(str(legacy)).schema_arrow.names)
    raise FileNotFoundError(f"Spectra not found under {spec_dir} or {legacy}")


def read_diagnostics(
    diagnostics_dir: Path,
    spectra_columns: list[str] | None = None,
    months: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read summary.parquet and the spectra table from the diagnostics directory.

    ``spectra_columns`` / ``months`` prune the (potentially large) spectra read;
    the assessment path passes neither and gets everything.

    Returns
    -------
    (summary_df, spectra_df)
    """
    diagnostics_dir = Path(diagnostics_dir)
    summary_path = diagnostics_dir / "summary.parquet"
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")

    summary_df = pq.read_table(str(summary_path)).to_pandas()
    spectra_df = read_spectra(diagnostics_dir, columns=spectra_columns,
                              months=months)
    _require_uniform_bins(spectra_df)

    logger.info("Read diagnostics: %d summary rows, %d spectra rows.",
                len(summary_df), len(spectra_df))
    return summary_df, spectra_df


def _require_uniform_bins(spectra_df: pd.DataFrame) -> None:
    """Refuse a spectra table whose rows carry different bin counts.

    A re-reduction under a new recipe (``reduce.SPECTRAL_REPRESENTATION``)
    flushes month by month, so a crash mid-way leaves months at the new bin
    count beside months at the old one. The manifest then records those slots as not reduced and the
    next ``reduce`` heals the store; until it runs, an ensemble cannot be
    formed from the mix, and a fit on it would be a fit to nothing.
    """
    if spectra_df.empty or "freq_bins" not in spectra_df.columns:
        return
    lengths = spectra_df["freq_bins"].map(
        lambda v: -1 if v is None else len(v))
    counts = sorted(int(n) for n in lengths.unique() if n >= 0)
    if len(counts) > 1:
        raise ValueError(
            f"the reduction's spectra carry {counts} frequency bins in "
            "different rows: a re-reduction under a new recipe did not "
            "complete. Run `fluxit reduce` "
            "(or `fluxit run`, which reduces first) to finish it before "
            "assessing.")


def write_ensemble_spectra(
    rows: list[dict],
    assessment_dir: Path,
    filename: str = "ensemble_spectra.parquet",
) -> None:
    """Write the per-(gas, class) ensemble spectra used for the IIR TF fits.

    EddyPro writes equivalent CSVs (``*_ensemble_spectra_*.csv``) for the
    fits it performs — without these, downstream tools have no way to
    reproduce the assessment plot, because the slot-level QC inside the
    assessment routine (min_ustar, min_cov_w_Ts, RH-bin/month classification)
    selects a strict subset of slots that's hard to reproduce from
    diagnostics/spectra.parquet alone.

    Each row has:
        gas, class, n_slots, fc, Fn,
        f_bins[], bin_counts[], gas_spec[], ref_spec[], count[]
    where gas_spec/ref_spec are ensemble means (or medians, depending on
    ``ensemble_method``) of the variance-preserving normalised spectra
    f·S(f)/var (autospectra) or f·Co(f)/cov (cospectra).
    """
    import pyarrow as pa

    if not rows:
        return
    assessment_dir = Path(assessment_dir)
    assessment_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    table = pa.Table.from_pandas(df, preserve_index=False)
    with atomic.written_beside(assessment_dir / filename) as tmp:
        pq.write_table(table, str(tmp), compression="snappy")
    logger.info("Wrote %d ensemble-spectra rows to %s.",
                len(df), assessment_dir / filename)


def read_ensemble_spectra(
    assessment_dir: Path,
    filename: str = "ensemble_spectra.parquet",
) -> pd.DataFrame | None:
    """Read the per-(gas, class) ensemble spectra written by ``write_ensemble_spectra``.

    Returns None if the file does not exist.
    """
    p = Path(assessment_dir) / filename
    if not p.exists():
        return None
    return pq.read_table(str(p)).to_pandas()


# Diagnostics store layout (Part C). ACF/CCF are ~87 % of the per-slot payload
# and are read only by the (archived) UI, never by the assessment path — so
# they live in a separate `correlations` table. Both spectra and correlations
# are partitioned by month so a time-range query prunes whole files, written
# with row groups (so within a file only the needed groups are read) and zstd.
_SPECTRA_DIR = "spectra"
_CORRELATIONS_DIR = "correlations"
_ROW_GROUP_SIZE = 256
_KEEP_KEYS = ("timestamp", "file_id")


def _is_correlation_key(k: str) -> bool:
    # ACV_ and NOISE_ are onboard_products' ACV_PREFIX and NOISE_COLUMNS: the
    # autocovariance and its white noise live beside the ACF (fluxit-247).
    return k.startswith(("ACF_", "ACV_", "NOISE_", "CCF_", "DCCF_")) or k == "acf_lags"


def write_summary_frame(df: pd.DataFrame, diagnostics_dir: Path) -> None:
    """Write ``df`` whole as ``<diagnostics_dir>/summary.parquet``."""
    table = pa.Table.from_pandas(df, preserve_index=False)
    with atomic.written_beside(Path(diagnostics_dir) / "summary.parquet") as tmp:
        pq.write_table(table, str(tmp),
                       row_group_size=_ROW_GROUP_SIZE, compression="zstd")
    logger.info("Wrote %d summary rows to diagnostics.", len(df))


def _merge_on_timestamp(existing: pd.DataFrame,
                        new: pd.DataFrame) -> pd.DataFrame:
    """New rows replace existing rows with the same timestamp; the rest stay.

    Column sets are unioned rather than intersected: a re-reduction that gains
    a column (a site adds an analyser) must not silently drop it, and one that
    loses a column must not silently drop it from the rows that still have it.
    """
    if existing is None or existing.empty:
        return new.reset_index(drop=True)
    if new.empty:
        return existing.reset_index(drop=True)

    replaced = set(new["timestamp"].astype(str))
    kept = existing[~existing["timestamp"].astype(str).isin(replaced)]

    cols = list(dict.fromkeys(list(existing.columns) + list(new.columns)))
    out = pd.concat([kept.reindex(columns=cols), new.reindex(columns=cols)],
                    ignore_index=True)
    return out.sort_values("timestamp").reset_index(drop=True)


def _write_month_partitioned(df: pd.DataFrame, out_dir: Path,
                             merge: bool = False) -> int:
    """Write one parquet per calendar month (``YYYY-MM.parquet``), row-grouped
    and zstd-compressed. Returns the number of files written.

    A month file is written whole, so with ``merge`` the months this call
    touches are read back first and their surviving rows carried over. Without
    it, writing one slot's month would replace every other slot in that month.
    Months this call does not touch are left alone either way.
    """
    import pyarrow as pa

    out_dir.mkdir(parents=True, exist_ok=True)
    months = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m")
    n = 0
    for month, sub in df.groupby(months, sort=True):
        sub = sub.reset_index(drop=True)
        path = out_dir / f"{month}.parquet"
        if merge and path.exists():
            sub = _merge_on_timestamp(pq.read_table(str(path)).to_pandas(), sub)
        table = pa.Table.from_pandas(sub, preserve_index=False)
        with atomic.written_beside(path) as tmp:
            pq.write_table(table, str(tmp),
                           row_group_size=_ROW_GROUP_SIZE, compression="zstd")
        n += 1
    return n


def write_diagnostics(
    summary_rows: list[dict],
    spectra_rows: list[dict],
    diagnostics_dir: Path,
    merge: bool = False,
) -> None:
    """Write the diagnostics store: ``summary.parquet``, a month-partitioned
    ``spectra/`` directory (S_/Co_/Q_/CoFull_/fft_var_/fft_cov_/freq_bins/bin_counts,
    the narrow peaks PKF_/PKH_/PKW_/PKV_ and psd_df -- DESIGN.md D26), and a
    month-partitioned ``correlations/`` directory (ACF_/ACV_/NOISE_*/CCF_/
    DCCF_/acf_lags).

    Parameters
    ----------
    summary_rows : list of dicts from compute_slot_summary()
    spectra_rows : list of dicts from compute_slot_spectra()
    diagnostics_dir : path to <store_root>/ec/reduction/<slot seconds>/
    merge : bool
        Keep rows already on disk whose timestamp is not among ``summary_rows``
        / ``spectra_rows``, instead of replacing the products wholesale. This
        is what makes a partial re-reduction possible: every product here is
        written whole, so without it, reducing two changed slots out of two
        hundred would leave two rows behind.
    """
    import pyarrow as pa

    diagnostics_dir = Path(diagnostics_dir)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    if summary_rows:
        df = pd.DataFrame(summary_rows)
        summary_path = diagnostics_dir / "summary.parquet"
        if merge and summary_path.exists():
            df = _merge_on_timestamp(
                pq.read_table(str(summary_path)).to_pandas(), df)
        write_summary_frame(df, diagnostics_dir)

    if spectra_rows:
        spec_rows, corr_rows = [], []
        for r in spectra_rows:
            spec_rows.append({k: v for k, v in r.items()
                              if not _is_correlation_key(k)})
            corr = {k: v for k, v in r.items()
                    if _is_correlation_key(k) or k in _KEEP_KEYS}
            if any(_is_correlation_key(k) for k in corr):
                corr_rows.append(corr)
        nfiles = _write_month_partitioned(pd.DataFrame(spec_rows),
                                          diagnostics_dir / _SPECTRA_DIR,
                                          merge=merge)
        logger.info("Wrote %d spectra rows to diagnostics/%s (%d monthly files).",
                    len(spec_rows), _SPECTRA_DIR, nfiles)
        if corr_rows:
            _write_month_partitioned(pd.DataFrame(corr_rows),
                                     diagnostics_dir / _CORRELATIONS_DIR,
                                     merge=merge)
            logger.info("Wrote %d correlation rows to diagnostics/%s.",
                        len(corr_rows), _CORRELATIONS_DIR)


def read_slot_cospectrum(
    spectra_df: pd.DataFrame,
    timestamp: Any,
    column_name: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Read one slot's cospectrum from spectra_df.

    Parameters
    ----------
    spectra_df : DataFrame from spectra.parquet
    timestamp : slot timestamp (will be matched with tolerance)
    column_name : cospectrum column name (e.g. 'Co_W@A_CO2_MIXING_RATIO@B')

    Returns
    -------
    (f_bins, co_wTs) or None if not found.
    """
    if column_name not in spectra_df.columns:
        return None
    if 'freq_bins' not in spectra_df.columns:
        return None

    ts = pd.Timestamp(timestamp)
    ts_col = pd.to_datetime(spectra_df['timestamp'])

    # Nearest-timestamp lookup with 5-second tolerance
    delta = (ts_col - ts).abs()
    min_idx = delta.idxmin()
    if delta.loc[min_idx] > pd.Timedelta(seconds=5):
        return None

    row = spectra_df.loc[min_idx]
    f_bins = row.get('freq_bins')
    co = row.get(column_name)

    if f_bins is None or co is None:
        return None

    f_arr = np.array(f_bins, dtype=float) if not isinstance(f_bins, np.ndarray) else f_bins.astype(float)
    co_arr = np.array(co, dtype=float) if not isinstance(co, np.ndarray) else co.astype(float)

    if len(f_arr) == 0 or len(co_arr) == 0:
        return None

    return f_arr, co_arr
