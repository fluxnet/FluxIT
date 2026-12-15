"""Time-lag assessment: the reduction in, the assessment file out.

Mirrors :mod:`planar_fit_io`: the configuration builder (knobs under
``raw.compensate_timelag.optimized.*``), the view of the stored reduction a
fit reads (``lag_view``: the summary and, with a reach, the stored
cross-correlations), the JSON writer and reader, and the bridge from the
project config to the file's location, which the ``optimized`` timelag
method uses at process time.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fluxit import atomic
from fluxit.config import flag_on
from fluxit.steps.flux.timelag_assessment import (
    TimelagAssessmentResult,
    TimelagConfig,
    as_dict,
    from_dict,
    summary_epochs,
    timelag_columns,
    with_first_looks,
    within_reach,
)

logger = logging.getLogger("fluxit")

CONFIG_PREFIX = "raw.compensate_timelag.optimized."

# Method names that select the assessment-driven search at the timelag step.
OPTIMIZED_METHODS = {"optimized", "optimised", "timelag_optimization",
                     "timelag_optimisation"}


def _truthy(val: Any) -> bool:
    return flag_on(val)


#: The ``raw.compensate_timelag.optimized.*`` keys read straight into
#: ``TimelagConfig``'s field of the same name; unset, the field's default.
PROJECT_KEYS = ("min_slots", "low_pct", "high_pct", "min_half_width_s",
                "rh_class_width", "peaks_only", "start", "end")


def build_timelag_config(cfg) -> TimelagConfig:
    """``TimelagConfig`` from the project config; defaults where unset."""
    tc = TimelagConfig()
    if cfg.get(CONFIG_PREFIX + "min_runs") not in (None, ""):
        raise ValueError(f"{CONFIG_PREFIX}min_runs was renamed min_slots (2026-09-22): a slot is "
                         "the averaging period, and a run is the command")
    for key in PROJECT_KEYS:
        val = cfg.get(CONFIG_PREFIX + key)
        if val is None or str(val).strip() == "":
            continue
        current = getattr(tc, key)
        if isinstance(current, bool):
            setattr(tc, key, _truthy(val))
        elif isinstance(current, int):
            setattr(tc, key, int(float(val)))
        elif isinstance(current, float):
            setattr(tc, key, float(val))
        else:
            setattr(tc, key, str(val).strip())
    if not (0.0 <= tc.low_pct < tc.high_pct <= 100.0):
        raise ValueError(f"{CONFIG_PREFIX}low_pct/high_pct must satisfy "
                         f"0 <= low < high <= 100, got {tc.low_pct}/{tc.high_pct}")
    if tc.rh_class_width <= 0 or 100.0 % tc.rh_class_width:
        raise ValueError(f"{CONFIG_PREFIX}rh_class_width must divide 100, got "
                         f"{tc.rh_class_width}")
    raw = cfg.get(CONFIG_PREFIX + "period_breaks")
    if raw:
        from fluxit.steps.flux.timelag_assessment import parse_break
        tc.period_breaks = [s.strip() for s in str(raw).split(",") if s.strip()]
        for entry in tc.period_breaks:
            parse_break(entry, 0)                       # refuse what cannot be read, up front
    _user_version_knobs(cfg, tc)
    return tc


def _user_version_knobs(cfg, tc: TimelagConfig) -> None:
    """``reach_s`` and the ``min_flux_<species>`` into ``tc``, refused when
    they cannot mean anything: a reach outside (0, 20] s, the stored
    cross-correlations' (``onboard_products.CCF_MAX_LAG_S``); a negative
    minimum; a ``min_flux_`` key naming no species of the registry, in lower
    case (``species.ini``: a key that is read by nothing would look applied)."""
    from fluxit.onboard_products import CCF_MAX_LAG_S
    from fluxit.species import species_names

    val = cfg.get(CONFIG_PREFIX + "reach_s")
    if val is not None and str(val).strip() != "":
        reach = float(val)
        if not 0.0 < reach <= CCF_MAX_LAG_S:
            raise ValueError(f"{CONFIG_PREFIX}reach_s must lie in (0, {CCF_MAX_LAG_S:g}] s, "
                             f"the reach of the stored cross-correlations; got {val}")
        tc.reach_s = reach
    species = [s.lower() for s in species_names()]
    prefix = CONFIG_PREFIX + "min_flux_"
    for key, val in (cfg.items() if hasattr(cfg, "items") else ()):
        if not str(key).startswith(prefix) or val is None or str(val).strip() == "":
            continue
        name = str(key)[len(prefix):]
        if name not in species:
            raise ValueError(f"{key}: {name!r} is not a species of the registry; the key is "
                             f"min_flux_<species> in lower case, one of {', '.join(species)}")
        minimum = float(val)
        if not minimum >= 0.0:
            raise ValueError(f"{key} must be a kinematic flux >= 0, got {val}")
        tc.min_flux[name] = minimum


def lag_view(summary_df: pd.DataFrame, tl_cfg: TimelagConfig, reduction_dir,
             ccf: dict | None = None, open_paths=frozenset()) -> pd.DataFrame:
    """The reduction summary as a time-lag fit with ``tl_cfg`` reads it: a
    gas's lags are its first looks (``with_first_looks``), as the
    reduction's own windows are derived from; with a ``reach_s``, every peak
    beyond it is sought again inside it in the stored cross-correlations,
    where the first looks were found (``within_reach``;
    ``open_paths``, the open-path analysers' handles, give
    each gas's first-look window). Stored products only -- the summary and
    ``correlations/`` under ``reduction_dir`` -- never the high-frequency
    data, and nothing is written. ``ccf`` is :func:`stored_lag_ccf`'s result
    when the caller keeps it (a UI, between fits); read here otherwise,
    and only for a reach."""
    view = with_first_looks(summary_df)
    if tl_cfg.reach_s is None:
        return view
    if ccf is None:
        ccf = stored_lag_ccf(reduction_dir, timelag_columns(view))
    return within_reach(view, tl_cfg.reach_s, ccf, open_paths)


def stored_lag_ccf(reduction_dir, columns, *, differenced: bool = False,
                   ) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """``{col: {slot start, UTC epoch s: (lags_s, ccf)}}``: each gas column's
    cross-correlation with w before the time-lag compensation, as the
    reduction stored it (``correlations/YYYY-MM.parquet``, ``CCF_<x>_<y>``
    for the sorted pair), the lag positive where the gas lags w. With
    ``differenced``, the cross-correlation of the two series' first
    differences instead (``DCCF_<x>_<y>``, recipe v40): the curve
    ``covmax_pw`` seeks its peaks on. Only
    ``timestamp``, ``acf_lags`` and those pairs are read.

    ``onboard_products._fft_xcorr`` forms ``CCF_<x>_<y>[k] = sum x[n+k] y[n]``,
    so a gas delayed by L behind w peaks at +L in ``CCF_<gas>_<w>`` and at -L
    in ``CCF_<w>_<gas>``, whose lags are negated. w is the column whose base
    is ``W``, the sorted first of several. The lags are stored as float32;
    they are returned as the decimals the float32 holds (``0.05``, not
    ``0.0500000007``), which for 10 or 20 Hz is the lag k/fs exactly."""
    from fluxit.steps.flux.spectral_assessment_io import _CORRELATIONS_DIR

    out: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {col: {} for col in columns}
    folder = Path(reduction_dir) / _CORRELATIONS_DIR
    if not folder.is_dir():
        return out
    import pyarrow.parquet as pq

    grids: dict[tuple[str, bytes, bool], np.ndarray] = {}
    for path in sorted(folder.glob("*.parquet")):
        names = set(pq.read_schema(path).names)
        if not {"timestamp", "acf_lags"} <= names:
            continue
        prefix = "DCCF_" if differenced else "CCF_"
        pairs = {col: pair for col in columns if (pair := _pair_with_w(col, names, prefix))}
        if not pairs:
            continue
        frame = pq.read_table(path, columns=["timestamp", "acf_lags",
                                             *(name for name, _ in pairs.values())]).to_pandas()
        epochs = summary_epochs(frame)
        lag_cells = frame["acf_lags"].to_numpy()
        for col, (name, flip) in pairs.items():
            for t, lags, values in zip(epochs, lag_cells, frame[name].to_numpy(), strict=True):
                # A slot without the pair holds a null where its arrays would be.
                if (not isinstance(lags, np.ndarray) or not isinstance(values, np.ndarray)
                        or values.shape != lags.shape):
                    continue
                out[col][int(t)] = (_grid(lags, flip, grids), values[::-1] if flip else values)
    return out


def _pair_with_w(col: str, names, prefix: str = "CCF_") -> tuple[str, bool] | None:
    """``(<prefix> column, whether its lags are negated)`` of ``col`` with w
    among ``names``, or None."""
    from fluxit.columns import column_base

    found = []
    for name in names:
        if name.startswith(f"{prefix}{col}_"):
            other, flip = name[len(f"{prefix}{col}_"):], False
        elif name.startswith(prefix) and name.endswith(f"_{col}"):
            other, flip = name[len(prefix):-len(col) - 1], True
        else:
            continue
        if column_base(other) == "W":
            found.append((other, name, flip))
    if not found:
        return None
    _w, name, flip = min(found)
    return name, flip


def _grid(lags, flip: bool, grids: dict) -> np.ndarray:
    """A stored lag axis in seconds as float64, negated and reversed (to
    stay ascending) when ``flip``; one array per distinct axis."""
    stored = np.asarray(lags)
    key = (stored.dtype.str, stored.tobytes(), flip)
    if key not in grids:
        grid = stored.astype(str).astype(float)
        grids[key] = 0.0 - grid[::-1] if flip else grid
    return grids[key]


def pipeline_lags(cfg, summary_df: pd.DataFrame, reduction_dir, columns, *,
                  fs: float | None, open_paths=frozenset(),
                  ccf: dict | None = None) -> tuple[dict[str, dict[int, float]], str | None]:
    """The lag in seconds the pipeline's time-lag method applies to each gas
    column in each half-hour, sought again in what the reduction stored:
    ``({col: {slot start, UTC epoch s: lag}}, None)``, or ``({}, reason)``
    when the method's lag cannot be had from the stored products. The lag is
    positive where the gas lags w, as ``timelag_applied_<col>``.

    - ``none``: 0.
    - ``constant``: the nominal, the project's ``raw.compensate_timelag.nominal.<col>``
      (ms) else the reduction's ``timelag_nominal_<col>``.
    - ``covmax``: the stored cross-correlation's peak inside the physical window
      round the nominal (``compensate_timelag.search_window_s``); the nominal
      when the peak is on the window's edge. A closed path's window is
      floored at 0 unless the nominal is declared: the project's nominal is,
      else the reduction's ``timelag_declared_<col>`` says.
    - ``covmax_pw``: the same on the stored cross-correlation of first
      differences (``DCCF_``).
    - ``optimized``, also a project's that names none: the peak inside the
      window the time-lag assessment the
      pipeline names found for the gas -- for a sorbing gas, for the RH class
      of the summary's ``rh``, the classing RH the step reads -- and that
      class's median on the edge; plain covmax for a gas it does not resolve.

    Every lag is placed on the sample grid (``fs``). The stored
    cross-correlations are dense to +/-2 s and every 8th sample beyond, so a
    peak sought there is placed on that grid; where the method seeks on the
    plain cross-correlation, as the reduction does, the reduction's own lag
    lies strictly inside the window and the stored peak is no further from it
    than the grid's step, the reduction's lag is the peak (it was found on
    every sample). A slot with no stored cross-correlation is NaN for the
    searching methods. The Vitale methods, ``custom`` and an ``inherit_from``
    donor are not sought again: their reason is returned instead.
    """
    from fluxit.columns import column_base, column_role_id
    from fluxit.species import is_sorbing, parse_species_form
    from fluxit.steps.raw.compensate_timelag import (
        _inherit_settings,
        assessed_window_samples,
        floors_at_zero,
        search_window_s,
        timelag_method,
    )

    method = timelag_method(cfg)
    columns = list(columns)
    epochs = summary_epochs(summary_df) if len(summary_df) else np.zeros(0, dtype=np.int64)
    if method == "none":
        return {col: dict.fromkeys((int(t) for t in epochs), 0.0) for col in columns}, None
    if method not in {"constant", "covmax", "covmax_pw", *OPTIMIZED_METHODS}:
        return {}, (f"the time-lag method {method!r} is not sought again in the stored "
                    "products (only none, constant, covmax, covmax_pw and optimized are)")
    # The curve the method's step seeks on: first differences for covmax_pw
    # alone, the plain one for covmax and optimized (fluxit-193).
    differenced = method == "covmax_pw"
    if _inherit_settings(cfg)[0] is not None:
        return {}, ("raw.compensate_timelag.inherit_from is set; a lag inherited from a "
                    "donor gas is not sought again in the stored products")
    if not fs or fs <= 0:
        return {}, "the sampling frequency is not known, so no lag can be placed on its grid"

    def numbers(name: str) -> np.ndarray:
        return (pd.to_numeric(summary_df[name], errors="coerce").to_numpy(dtype=float)
                if name in summary_df.columns else np.full(len(summary_df), np.nan))

    def on_grid(x: float) -> float:
        return float(round(x * fs) / fs) if np.isfinite(x) else float(x)

    assessment = None
    if method in OPTIMIZED_METHODS:
        try:
            assessment = load_timelag_assessment(cfg)
        except (OSError, ValueError, KeyError) as exc:
            return {}, f"the time-lag assessment the pipeline names cannot be read: {exc}"
    if method != "constant" and ccf is None:
        ccf = stored_lag_ccf(reduction_dir, columns, differenced=differenced)
    rh = numbers("rh")
    out: dict[str, dict[int, float]] = {}
    for col in columns:
        override = cfg.get(f"raw.compensate_timelag.nominal.{col}")
        try:
            nominal = np.full(len(summary_df), float(override) / 1000.0)
            declared = np.ones(len(summary_df), dtype=bool)
        except (TypeError, ValueError):
            nominal = numbers("timelag_nominal_" + col)
            declared = numbers("timelag_declared_" + col) == 1.0
        if method == "constant":
            out[col] = {int(t): on_grid(n) for t, n in zip(epochs, nominal, strict=True)}
            continue
        applied = numbers("timelag_applied_" + col)
        species, _form = parse_species_form(column_base(col))
        is_open = column_role_id(col) in open_paths
        sorbs = is_sorbing(species)
        by_slot = (ccf or {}).get(col, {})
        lags: dict[int, float] = {}
        for i, t in enumerate(epochs):
            stored = by_slot.get(int(t))
            if stored is None:
                lags[int(t)] = float("nan")
                continue
            entry = assessment.column_at(col, int(t)) if assessment is not None else None
            if entry is not None and entry.overall.resolved:
                stats = entry.stats_for_rh(rh[i] if entry.sorbing else None)
                lo, hi, centre = assessed_window_samples(
                    stats.window_min_s, stats.window_max_s, stats.median_s, fs,
                    floors_at_zero(is_open, bool(declared[i])))
                lo_s, hi_s, fallback = lo / fs, hi / fs, centre / fs
            else:
                lo_s, hi_s = search_window_s(nominal[i], is_open, sorbs,
                                             declared=bool(declared[i]))
                lo_s, hi_s, fallback = on_grid(lo_s), on_grid(hi_s), on_grid(nominal[i])
            # The reduction's lag was found on the plain curve: it stands in
            # for a nearby stored peak only where the method seeks there too.
            peak = _seek_peak(stored[0], stored[1], lo_s, hi_s,
                              float("nan") if differenced else applied[i])
            lags[int(t)] = peak if np.isfinite(peak) else fallback
        out[col] = lags
    return out, None


def pipeline_timelag_signature(cfg) -> str:
    """What ``pipeline_lags`` reads of the project, as one string: the
    method, its nominal overrides and donor, and for ``optimized`` the
    content (sha-256, 16 hex) of the time-lag assessment it names -- the
    spectral assessment records it, so that a change refits a cospectral fit."""
    import hashlib

    from fluxit.steps.raw.compensate_timelag import _inherit_settings, timelag_method

    method = timelag_method(cfg)
    parts: dict[str, Any] = {"method": method}
    nominal = {str(k): str(v) for k, v in cfg.items()
               if str(k).startswith("raw.compensate_timelag.nominal.") and v not in (None, "")}
    if nominal:
        parts["nominal"] = nominal
    donor, refine_s = _inherit_settings(cfg)
    if donor is not None:
        parts["inherit_from"], parts["inherit_refine_s"] = donor, refine_s
    if method in OPTIMIZED_METHODS:
        try:
            parts["assessment"] = hashlib.sha256(
                timelag_assessment_path(cfg).read_bytes()).hexdigest()[:16]
        except (OSError, ValueError):
            parts["assessment"] = None
    return json.dumps(parts, sort_keys=True)


def cospectral_refusal(config: dict, cfg, what: str) -> str | None:
    """Why a pipeline (``cfg``) cannot use the spectral assessment whose
    recorded ``config`` this is, in words; None when it can.

    A cospectral (``csa``) fit rotated the cospectra to the lags of the
    time-lag setup it was fitted under (``pipeline_timelag``, fluxit-165):
    it holds only under that setup, so one fitted under another is refused
    (fluxit-170). A power-spectral (``psa``) fit reads no lag and goes with
    any setup. ``what`` names the assessment in the sentence."""
    differ = cospectral_setup_differences(config, cfg, what)
    if differ is None:
        return None
    return (f"{what} is a cospectral (csa) fit, and the time-lag setup it was fitted under is "
            f"not this pipeline's: {'; '.join(differ)}. A "
            "cospectral fit holds only under the time lags it was fitted with (a power-spectral, "
            "psa, one goes with any). Use one fitted under this pipeline's time-lag setup or a "
            "psa one, or name none and the run fits its own.")


def cospectral_setup_differences(config: dict, cfg,
                                 what: str = "The spectral assessment") -> list[str] | None:
    """How the time-lag setup a cospectral fit (its recorded ``config``)
    was fitted under differs from the pipeline's (``cfg``), in words
    (:func:`timelag_setup_differences`); None for a power-spectral fit or
    one fitted under this setup -- :func:`cospectral_refusal`'s test. A
    ``config`` that names no ``tf_source`` is refused (``ValueError``): it is
    not read as either (fluxit-214)."""
    from fluxit.steps.flux.spectral_assessment import recorded_tf_source
    if recorded_tf_source(config, what) != "csa":
        return None
    fitted, now = config.get("pipeline_timelag"), pipeline_timelag_signature(cfg)
    if fitted == now:
        return None
    return timelag_setup_differences(fitted, now)


def timelag_setup_differences(fitted: str | None, now: str) -> list[str]:
    """How two :func:`pipeline_timelag_signature` strings differ, in words
    (``fitted`` the recorded one, ``now`` the pipeline's)."""
    def parse(sig):
        try:
            doc = json.loads(sig) if sig else None
        except (TypeError, ValueError):
            return None
        return doc if isinstance(doc, dict) else None

    was, is_ = parse(fitted), parse(now) or {}
    if was is None:
        return ["the fit records no time-lag setup"]
    out = []
    if was.get("method") != is_.get("method"):
        out.append(f"the method ({was.get('method')} there, {is_.get('method')} here)")
    if (was.get("nominal") or {}) != (is_.get("nominal") or {}):
        def lags(d):
            return ", ".join(f"{k.rsplit('.', 1)[-1]} = {v}" for k, v in sorted(d.items())) or "none"
        out.append(f"the nominal lags ({lags(was.get('nominal') or {})} there, "
                   f"{lags(is_.get('nominal') or {})} here)")
    if (was.get("inherit_from"), was.get("inherit_refine_s")) != \
            (is_.get("inherit_from"), is_.get("inherit_refine_s")):
        def inherit(d):
            return (f"from {d['inherit_from']} within {d.get('inherit_refine_s')} s"
                    if d.get("inherit_from") else "none")
        out.append(f"the inherited lags ({inherit(was)} there, {inherit(is_)} here)")
    if was.get("assessment") != is_.get("assessment") and not out:
        out.append("the time-lag assessment the lags come from (another one, or one with "
                   "other windows)")
    return out or ["the recorded setup"]


def spectral_pipeline_lags(cfg, summary_df: pd.DataFrame, reduction_dir, column_map: dict,
                           *, fs: float | None, store_md) -> dict | str:
    """``pipeline_lags`` for the gases a spectral assessment reads
    (``column_map``'s ``S_<gas>`` columns), in the form
    ``spectral_assessment(lags=...)`` takes: the lags, or the reason they
    cannot be had. ``store_md`` is the store's metadata (open-path analysers)."""
    from fluxit.slot_metadata import record_views

    columns = [v[2:] for k, v in column_map.items()
               if k.startswith("S_") and k != "S_Ts" and v]
    open_paths = frozenset().union(*(open_path_instruments(v) for v in record_views(store_md)))
    lags, why = pipeline_lags(cfg, summary_df, reduction_dir, columns, fs=fs,
                              open_paths=open_paths)
    return why if why is not None else lags


def _seek_peak(grid: np.ndarray, values: np.ndarray, lo_s: float, hi_s: float,
               reduction_lag: float) -> float:
    """``timelag_assessment._peak_on_grid`` in [lo_s, hi_s], or the reduction's
    lag when that lies strictly inside the window and the stored peak is no
    further from it than the stored grid's step there."""
    from fluxit.steps.flux.timelag_assessment import _GRID_TOL_S, _peak_on_grid

    peak = _peak_on_grid(grid, values, lo_s, hi_s)
    if not (np.isfinite(peak) and np.isfinite(reduction_lag)
            and lo_s < reduction_lag < hi_s):
        return peak
    grid = np.asarray(grid, dtype=float)
    k = int(np.argmin(np.abs(grid - peak)))
    step = max(abs(grid[min(k + 1, grid.size - 1)] - grid[k]), abs(grid[k] - grid[max(k - 1, 0)]))
    return float(reduction_lag) if abs(peak - reduction_lag) <= step + _GRID_TOL_S else peak


def open_path_instruments(base_meta: dict) -> frozenset[str]:
    """Handles of the gas analysers whose ``path_type`` is ``open`` in the
    base metadata -- the analysers whose H2O is not classed by RH."""
    out = set()
    for section, block in (base_meta.get("instruments") or {}).items():
        if str((block or {}).get("path_type") or "").strip().lower() == "open":
            out.add(section.split(".", 1)[1] if section.startswith("instrument.") else section)
    return frozenset(out)


def write_timelag(result: TimelagAssessmentResult, path: Path, *,
                  reduction: dict | None = None) -> None:
    """Write the assessment. ``reduction`` is the signature of the reduction
    it was made from (``Manifest.reduction_for(seconds).signature``): with
    it, ``run`` sees that an assessment was made on a reduction the store
    no longer holds -- another recipe or another averaging period -- and
    makes it again, as for the spectral assessment."""
    path = Path(path)
    doc = as_dict(result)
    if reduction:
        doc["reduction"] = reduction
    with atomic.written_beside(path) as tmp, open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
    logger.info("Timelag assessment written: %s (%d gas columns)",
                path, len(result.columns))


def read_timelag(path: Path) -> TimelagAssessmentResult:
    with open(path, encoding="utf-8") as fh:
        return from_dict(json.load(fh))


def timelag_assessment_path(cfg) -> Path:
    """Where the assessment lives for this run.

    ``raw.compensate_timelag.optimized.assessment_path`` overrides;
    otherwise the station's assessment the pipeline names, at its period,
    ``<store>/ec/assessment/<seconds>/<name>/timelag_assessment.json``
    (DESIGN.md D23), from the store root the orchestrator passes in
    (``_store_root``) or from ``io.store_dir``.
    """
    explicit = cfg.get(CONFIG_PREFIX + "assessment_path")
    if explicit:
        return Path(str(explicit))
    store_dir = cfg.get("_store_root") or cfg.get("io.store_dir")
    if not store_dir:
        raise ValueError(
            "raw.compensate_timelag = optimized needs a store (io.store_dir) or "
            "raw.compensate_timelag.optimized.assessment_path")
    from fluxit.store import assessment_path_of
    return assessment_path_of(cfg, store_dir, "timelag")


_CACHE: dict[str, tuple[int, TimelagAssessmentResult]] = {}


def load_timelag_assessment(cfg) -> TimelagAssessmentResult:
    """The assessment for this run, cached by file mtime."""
    path = timelag_assessment_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(
            f"Timelag assessment not found at {path}. Run `fluxit reduce` then "
            "`fluxit assess timelag` (or `fluxit run`, which does both).")
    stamp = path.stat().st_mtime_ns
    cached = _CACHE.get(str(path))
    if cached is not None and cached[0] == stamp:
        return cached[1]
    result = read_timelag(path)
    _CACHE[str(path)] = (stamp, result)
    return result
