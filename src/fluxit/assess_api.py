"""The spectral, planar-fit and time-lag assessments in process, for a UI.

A UI's assessments page turns an assessment's knobs and redraws the fit
while the user watches, so it cannot run ``fluxit assess`` per knob: that
reads the store's reduction each time. Here the reduction is read once and
kept, and each fit is a function of the loaded store and the settings:

- ``reduction_status(store_dir, project)`` says whether the reduction over
  the project's averaging period exists and is current (the store keeps
  one per period), for the host to offer to compute it;
- ``reuse_status(store_dir, project)`` says how many of the project's slots
  have raw-phase results in the store's cache a run would reuse, and why
  none when none (fluxit-122);
- ``load(store_dir, slot_seconds)`` reads the reduction over the pipeline's
  averaging period (summary and spectra, joined per slot once), the
  slot-mean winds and the metadata timeline into a :class:`Loaded` the host
  keeps;
- ``spectral(loaded, settings)`` and ``planar_fit(loaded, settings)`` take the
  settings as the project's keys hold them (``section.key``: value, the
  flat form of the project INI) and return the fit and every array the page
  draws, as plain numpy arrays and numbers; ``timelag(loaded, settings)``
  likewise for the time-lag statistics and the per-slot lags;
- ``half_hour_spectrum(loaded, settings, t, gas)`` gives one kept
  half-hour's spectra, ratio, cospectra and factor as the page draws a
  class's (fluxit-138); ``spectral``'s ``lag`` rotates the drawn w'gas'
  cospectra by a display lag;
- ``model_cospectra(loaded, settings, t, flux)`` gives one half-hour's
  Moncrieff et al. (1997) model cospectrum, the transfer functions the
  analytic correction multiplies for that flux, their product, the
  attenuated model, the inputs and the factor, made by the correction's own
  functions; ``model_cospectra_set(loaded, settings, flux)`` the same for a
  few half-hours spanning the stability classes and wind speeds, and
  ``model_fluxes(loaded)`` the fluxes they draw (fluxit-221);
- ``peaks(loaded, settings)`` gives, per gas, the narrow spectral peaks the
  reduction found in the half-hours the spectral assessment keeps, grouped
  by frequency, and the full-resolution spectrum of the half-hour carrying
  the strongest (DESIGN.md D26);
- ``wind_sectors(store_dir, slot_seconds)`` gives the wind-direction step's
  twelve 30-degree sectors from the reduction's summary: per sector the
  median wind speed and sigma_w with their counts, and the sectors it
  suggests excluding, with why (``sector_statistics`` does the same from
  arrays; fluxit-139);
- ``save(loaded, name, kind, result)`` keeps a fit as the station's, under
  a name, at the loaded period (``<store>/ec/assessment/<seconds>/<name>/``,
  DESIGN.md D23), with its settings, its reduction and when it was made;
  ``list(store_dir)``, ``load_saved``, ``rename`` and ``delete`` manage the
  saved ones. An assessment belongs to the station, not to a pipeline: a
  pipeline names the one it uses (fluxit-124).

The fits are the CLI's: the same configuration builders
(``run._build_sa_config``, ``planar_fit_io.build_planar_fit_config``), the
same column map and the same pure functions, so ``save`` writes what
``fluxit assess spectral-attenuations|planar-fit|timelag`` writes for those settings
(``tests/test_assess_api.py``). Everything else here only reads the fit
and the stored spectra to draw them; no number the pipeline uses is made
here.
"""

from __future__ import annotations

import logging
import math
import pathlib
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from fluxit import atomic
from fluxit.aggregates import SCF_PATH_UNCORRECTED

logger = logging.getLogger(__name__)

SPECTRAL = "spectral"
PLANAR_FIT = "planar_fit"
TIMELAG = "timelag"
KINDS = (SPECTRAL, PLANAR_FIT, TIMELAG)

F12 = "flux_computation.correct_spectral_attenuations.in_situ."
#: What a cospectral fit made at the stored lags says of itself
#: (``spectral(stored_lags=True)``, onboarding's default; fluxit-189).
STORED_LAGS_NOTE = ("the cospectra are fitted at the time lags the reduction stored them at, "
                    "the default time-lag setup's own: none is turned")
#: Not project keys: the host's period for the spectral page (local standard
#: dates, ``yyyy-mm-dd``, both days included).
PERIOD_START = "period.start"
PERIOD_END = "period.end"

#: The spectral selection's reasons in words, for the funnel.
REASON_WORDS = {
    "outside_period": "outside the period",
    "nonfinite": "a covariance or u* missing",
    "low_H": "|w'T'| below its minimum",
    "high_H": "|w'T'| above its maximum",
    "low_flux": "|w'gas'| below its minimum",
    "high_flux": "|w'gas'| above its maximum",
    "low_ustar": "u* below its minimum",
    "high_ustar": "u* above its maximum",
    "hf5": "too many samples beyond 5 sigma",
    "stationarity": "a stationarity or integral turbulence error (Vitale et al. 2020)",
    "csa_sign": "cospectrum of the other sign",
    "unclassified": "in no class",
    "no_spectrum": "no spectrum stored",
    "norm": "no variance to normalise by",
    "snr": "noise-dominated at the top of the fit range",
    "class_too_small": "in a class with too few half-hours",
}

#: What a run under the in-situ correction does with a gas its spectral
#: assessment holds no transfer function for (``fluxes._applied_scf``;
#: Grey, 17 Nov, fluxit-147): the page's line beside :func:`no_fit_why`.
NO_FIT_INSTEAD = (f"a run publishes its flux uncorrected (factor 1) and warns in its log; "
                  f"each half-hour reads '{SCF_PATH_UNCORRECTED}' in the flux's _SCF_PATH "
                  "and 'no_fc' in its _SCF_PATH_REASON")

#: The planar fit's reasons, in the order its selection applies them.
PLANAR_REASONS = ("missing", "low_wind", "high_wind", "large_w", "outside_window",
                  "excluded_sector")


@dataclass
class Loaded:
    """One store's reduction, read once; kept by the host between fits."""

    store_dir: pathlib.Path
    store: Any                      # fluxit.store.Store
    metadata: Any                   # fluxit.slot_metadata.SlotMetadata
    summary: pd.DataFrame
    spectra: pd.DataFrame | None
    spectra_error: str | None       # why the spectra could not be read
    reduction: dict | None          # the period's reduction signature (manifest)
    slot_seconds: int               # the averaging period the reduction is over
    fs_hz: float | None
    rows: list[dict]                # summary joined with spectra, one dict per slot
    row_ts: np.ndarray              # each row's slot start, UTC epoch seconds
    winds: tuple                    # (ts, u, v, w, wd) per slot (planar_fit_io.load_slots)
    timings: dict[str, float] = field(default_factory=dict)
    cache: dict = field(default_factory=dict)
    last: dict = field(default_factory=dict)   # kind -> the last fit made on it


@dataclass
class SpectralFit:
    """``spectral``'s result. ``per_gas[gas]`` holds the page's arrays:

    - ``classes``: per class a dict ``label, n, f, gas, reference, ratio,
      model, fc, fn, noise_b, fmax, status, rh`` -- the binned ensemble
      spectra of the gas and the reference (f·S over the slot's FFT
      variance, averaged), the measured ratio over Fn and the fitted model
      on the same axis (the transfer function, plus the noise term where
      the fit has one), the fit's numbers and its status; and beside the
      curves ``gas_bands``, ``reference_bands``, ``ratio_bands`` (see
      *bands* below) of the half-hours the class's ensemble took;
    - ``class_details``: per class what else the fit says (``count`` per
      bin, ``bin_counts``, ``transfer_function``, ``unresolved``,
      ``rolloff_diag``, ``carried``, ``tf_model``), in the order of
      ``classes``, and the class's own ``t`` (the starts, UTC epoch s, of
      the half-hours its ensemble took), ``cospectra`` and ``ogives``, made
      from those half-hours exactly as the ones below are from all kept
      (empty for a class carried from a neighbour, which took none);
    - ``fit_range``, ``noise_from`` (Hz; None without a noise term);
    - ``fc_rh``: ``rh, fc`` (the fitted classes) and ``model_rh, model_fc``
      (the fc(RH) model), or None for a gas without one;
    - ``cospectra``: ``f, w_ts, w_gas`` (the ensemble of the kept slots'
      cospectra over their FFT covariance) and ``model`` (Kaimal, Moncrieff
      et al. 1997, at the kept slots' median wind speed and stability),
      with ``u, zL, z_minus_d``;
    - ``ogives``: ``f, w_ts, w_gas``, the ensemble cospectra integrated
      from the top frequency down over the bins that hold data (1 is the
      whole FFT covariance, which the Welch band need not reach); NaN below
      the lowest bin with data. ``left_out`` names, per curve, the bins with
      no data (a boolean per bin), which the integral bridges or stops at;
    - *bands*: ``cospectra`` and ``ogives`` (overall and per class) carry
      ``w_ts_bands``, ``w_gas_bands``; each band list is the percentile
      spread, bin by bin, of the half-hours behind its curve (each
      half-hour's own normalised spectrum, cospectrum, ratio or ogive): a
      list of (lower, upper) arrays on the curve's own f, outer band first
      (``BAND_PERCENTILES``: 10-90, then 25-75), NaN where the curve is NaN,
      [] when the curve took no half-hour. Read only: no fit, factor or
      curve depends on them;
    - ``factors``: ``t`` (slot start, UTC epoch s) and ``factor``, what the
      fitted model gives each kept slot (``factor_note`` says how);
    - ``funnel`` (reason in words, count), ``kept``, ``slots`` (``t``,
      ``reason`` code or "", ``class`` label or "");
    - ``no_fit``: why the fit holds no transfer function for the gas, in one
      line (:func:`no_fit_why`), and ``instead``: what a run with these
      settings does with its flux then (:data:`NO_FIT_INSTEAD`); both None
      when the gas has one (fluxit-231). Read only.

    ``funnel``, ``total`` and ``kept`` at the top count every slot once: a
    slot is kept if any gas keeps it, else counted under the first gas's
    reason. ``assessment`` is the fit itself (what ``save`` writes) and
    ``ensemble_rows`` its ensembles.

    ``lag`` is the display lag the w'gas' cospectra and ogives were rotated
    by, per gas in seconds (``spectral``'s ``lag``; {} for none).
    ``stored_lags``: the fit read the cospectra at the lags the reduction
    stored them at, turning none (``spectral``'s ``stored_lags``).
    ``slot_verdicts`` and ``slot_spectra`` are the fit's per-half-hour
    verdicts and normalised (gas, reference) spectra, per gas, as its
    selection made them (``half_hour_spectrum`` reads them); neither is
    saved.
    """

    gases: list[str]
    per_gas: dict[str, dict]
    funnel: list[tuple[str, int]]
    total: int
    kept: int
    assessment: Any                 # SpectralAssessmentResult
    ensemble_rows: list[dict]
    reduction: dict | None
    settings: dict[str, str]
    seconds: float = 0.0
    lag: dict[str, float] = field(default_factory=dict)
    slot_verdicts: dict = field(default_factory=dict)
    slot_spectra: dict = field(default_factory=dict)
    stored_lags: bool = False


@dataclass
class PlanarFit:
    """``planar_fit``'s result.

    - ``assessment``: the fit as ``planar_fit_assessment.json`` holds it
      (``config``, ``selection``, ``periods`` with their sectors, planes and
      detected-sector evidence);
    - ``slots``: per slot ``t, u, v, w, wd, speed`` (``wd`` in the sector
      frame), ``period`` and ``sector`` (-1 for none), ``w_after`` (w less
      its sector's plane; NaN where no plane applies), ``reason`` ("" for
      a slot the plane was fitted to, else ``missing``, ``low_wind``,
      ``high_wind``, ``large_w``, ``outside_window``, ``excluded_sector``,
      ``unresolved_sector`` or ``trimmed``);
    - ``edges``: per period its sector boundaries, degrees clockwise from
      the sector frame's north ([] for one sector);
    - ``curves``: per period, per fitted sector, ``(wd, w)``: the plane's w
      across the sector at the period's median wind speed;
    - ``per_sector``: per period ``(sector label, fitted, left out)``;
    - ``sectors``: per period per sector ``sector, from_deg, to_deg,
      fitted, left_out, residual_mean_w, tilt_deg, tilt_azimuth_deg,
      unresolved_reason``.
    """

    assessment: dict
    slots: dict[str, np.ndarray]
    edges: list[list[float]]
    curves: list[list[tuple[np.ndarray, np.ndarray]]]
    per_sector: list[list[tuple[str, int, int]]]
    sectors: list[list[dict]]
    result: Any                     # PlanarFitResult
    settings: dict[str, str]
    seconds: float = 0.0


@dataclass
class TimelagFit:
    """``timelag``'s result.

    - ``assessment``: the statistics as ``timelag_assessment.json`` holds
      them (``config``, ``n_slots``, ``columns`` per gas with ``overall`` and,
      for a sorbing gas on a closed path, its RH ``classes``, and ``periods``
      with their own);
    - ``columns``: the gas columns the reduction found lags for (VIDs such
      as ``H2O_MIXING_RATIO@B``);
    - ``slots``: per column ``t`` (slot start, UTC epoch s), ``lag`` (s, the
      covariance maximum the reduction found -- beyond the settings' reach,
      the one sought again inside it in the stored cross-correlations; NaN
      where none), ``rh`` (%), ``method`` (how it was found) and ``used``
      (whether the statistics took the slot).
    """

    columns: list[str]
    slots: dict[str, dict[str, np.ndarray]]
    assessment: dict
    result: Any                     # TimelagAssessmentResult
    reduction: dict | None
    settings: dict[str, str]
    seconds: float = 0.0


# -- load -----------------------------------------------------------------

def load(store_dir, slot_seconds: int = 1800) -> Loaded:
    """Read a store's reduction over one averaging period once: the summary
    and the spectra (joined per slot), the slot-mean winds, the metadata
    timeline. ``slot_seconds`` is the period (the store keeps one reduction
    per period, under ``ec/reduction/<seconds>/``); an assessment starts
    from the 30-minute one unless told otherwise (Grey, 14 Nov: assessments
    come before any pipeline). Refuses a store onboarded by an older
    recipe, or with no reduction over that period, as ``fluxit assess``
    does."""
    from fluxit.run import (
        _record_view,
        _require_current_onboarding,
        _safe_sampling_freq,
    )
    from fluxit.slot_metadata import SlotMetadata
    from fluxit.steps.flux.planar_fit_io import load_slots
    from fluxit.steps.flux.spectral_assessment_io import read_diagnostics
    from fluxit.store import Store

    t0 = time.perf_counter()
    store = Store.open(pathlib.Path(store_dir))
    _require_current_onboarding(store)
    reduction_dir = store.reduction_dir_for(slot_seconds)
    summary_path = reduction_dir / "summary.parquet"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Reduction products not found at {reduction_dir}: the store holds no "
            f"reduction over {int(slot_seconds) / 60:g} minutes yet. Run 'fluxit "
            "reduce' (or 'fluxit run') for a project with that period first.")
    spectra, spectra_error = None, None
    try:
        summary, spectra = read_diagnostics(reduction_dir)
    except (FileNotFoundError, ValueError) as exc:
        import pyarrow.parquet as pq
        summary = pq.read_table(str(summary_path)).to_pandas()
        spectra_error = str(exc)
    t1 = time.perf_counter()
    metadata = SlotMetadata.from_store(store)
    fs_hz = _safe_sampling_freq(_record_view(metadata)["flat"])
    rows: list[dict] = []
    if spectra is not None:
        rows = pd.merge(summary, spectra, on="timestamp", how="inner",
                        suffixes=("_sum", "_spec")).to_dict("records")
    row_ts = np.array([_epoch(r["timestamp"]) for r in rows], dtype=np.int64)
    winds = load_slots(summary)
    t2 = time.perf_counter()
    record = store.manifest.reduction_for(slot_seconds)
    return Loaded(store_dir=pathlib.Path(store_dir), store=store, metadata=metadata,
                  summary=summary, spectra=spectra, spectra_error=spectra_error,
                  reduction=record.signature if record is not None else {},
                  slot_seconds=int(slot_seconds), fs_hz=fs_hz, rows=rows,
                  row_ts=row_ts, winds=winds,
                  timings={"read": t1 - t0, "prepare": t2 - t1})


def _epoch(value) -> int:
    """A summary timestamp (datetime-like or epoch seconds) as UTC epoch s."""
    if isinstance(value, (int, np.integer)):
        return int(value)
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.timestamp())


def _cfg(loaded: Loaded, settings: Mapping | None):
    """The settings as ``run`` reads a project INI: flat ``section.key``
    strings, typed by the config types file (``config.normalize_cfg``)."""
    return _settings_cfg(loaded.store_dir, settings)


def _settings_cfg(store_dir, settings: Mapping | None):
    """:func:`_cfg` for the store at ``store_dir``, unloaded."""
    from fluxit.config import normalize_cfg
    flat = {str(k): str(v) for k, v in (settings or {}).items()
            if v is not None and str(v).strip() != ""}
    return normalize_cfg(flat, str(pathlib.Path(store_dir) / "project.ini"))


def default_spectral_settings(slot_seconds: int) -> dict[str, str]:
    """The settings onboarding fits the station's default spectral
    assessment with (fluxit-189): the default ones, with the transfer
    function's source named -- the cospectra -- so that its record says
    which it is, and the period."""
    from fluxit.steps.flux.spectral_assessment import DEFAULT_TF_SOURCE
    return {F12 + "tf_source": DEFAULT_TF_SOURCE,
            "time.slot_minutes": f"{int(slot_seconds) / 60:g}"}


def default_spectral_unpaired(store_dir, slot_seconds: int) -> str | None:
    """How the station's default spectral assessment no longer goes with
    its default time-lag assessment, in words; None when it does, or when
    there is no default to check (or it cannot be read). A cospectral fit
    records the time-lag setup it holds under, the default one's content
    with it (``timelag_io.pipeline_timelag_signature``); a default time-lag
    assessment refitted since leaves it under another (fluxit-189)."""
    import json

    from fluxit.steps.flux.timelag_io import cospectral_setup_differences
    from fluxit.store import DEFAULT_ASSESSMENT_NAME, Store

    path = Store(pathlib.Path(store_dir)).assessment_file(
        int(slot_seconds), DEFAULT_ASSESSMENT_NAME, SPECTRAL)
    try:
        config = json.loads(path.read_text(encoding="utf-8")).get("config") or {}
    except (OSError, ValueError, AttributeError):
        return None
    cfg = _settings_cfg(store_dir, default_spectral_settings(slot_seconds))
    cfg["_store_root"] = str(store_dir)
    try:
        differ = cospectral_setup_differences(config, cfg)
    except ValueError as exc:
        return str(exc)
    return "; ".join(differ) if differ else None


def _utc_offset_s(loaded: Loaded, cfg) -> int:
    from fluxit.run import _site_utc_offset_s
    key = ("utc_offset", str(cfg.get("time.input_timezone") or ""))
    if key not in loaded.cache:
        loaded.cache[key] = _site_utc_offset_s(cfg, loaded.metadata, loaded.winds[0])
    return loaded.cache[key]


def _sonic(loaded: Loaded) -> str | None:
    from fluxit.run import _record_choice
    from fluxit.steps.flux.planar_fit_io import first_sonic_handle
    if "sonic" not in loaded.cache:
        loaded.cache["sonic"] = _record_choice(loaded.metadata, first_sonic_handle,
                                               "first sonic")
    return loaded.cache["sonic"]


# -- spectral -------------------------------------------------------------

def spectral(loaded: Loaded, settings: Mapping | None, *,
             lag: float | Mapping[str, float] | None = None,
             stored_lags: bool = False, on_its_own: bool = True) -> SpectralFit:
    """The spectral assessment (Fratini et al. 2012) for these settings, and
    what the page draws (:class:`SpectralFit`). Raises ``ValueError`` with
    the reason in words where the CLI would refuse or fail.

    ``lag`` rotates the w'gas' cospectra the page draws (``cospectra`` and
    ``ogives``, overall and per class) to the time lag they would have had
    with the gas moved that many seconds earlier, from the stored
    cospectrum and quadrature (``xspectra.relag_cospectrum``, as the Viz
    spectral view's ``shift_seconds``): a number for every gas, or one per
    gas (``{"co2": 0.4}``); None or 0 draws them as stored. The fit, the
    class ensembles and the factors never read it. When the last fit on
    ``loaded`` was made with the same settings, it is reused and only the
    views are made again, so turning the lag does not refit.

    ``stored_lags``: a cospectral (``csa``) fit reads the cospectra at the
    lags the reduction stored them at and turns none -- onboarding's
    default (fluxit-189), whose settings' time-lag setup is the default
    one, the lags the reduction stores every gas at (fluxit-182). Without
    it each half-hour is turned to the lag the settings' own setup gives it
    (``timelag_io.spectral_pipeline_lags``). A power-spectral fit reads no
    lag either way.

    ``on_its_own`` (the Fit): a gas the selection leaves without an accepted
    half-hour makes it refuse, ``NoAcceptedHalfHour`` in one line. Onboarding's
    default passes False and is saved with that gas not fitted (fluxit-205)."""
    from fluxit.run import _build_sa_config
    from fluxit.steps.flux.spectral_assessment import (
        GasEntry,
        refuse_gases_without_half_hours,
        rh_classed,
        select_gases,
        spectral_assessment,
    )

    t0 = time.perf_counter()
    as_given = {str(k): str(v) for k, v in (settings or {}).items()}
    if loaded.spectra is None:
        raise ValueError(f"The store holds no spectra to assess: {loaded.spectra_error}")
    cfg = _cfg(loaded, settings)
    _check_reduction(loaded, cfg)
    # A cospectral fit reads the station's time-lag assessment the settings
    # name (``timelag_io.pipeline_lags``), from this store.
    if not cfg.get("_store_root"):
        cfg["_store_root"] = str(loaded.store_dir)
    sa_config = _build_sa_config(cfg)
    if loaded.fs_hz:
        sa_config.sampling_frequency = loaded.fs_hz
    if sa_config.classification_mode == "rolling":
        raise ValueError(
            "classification_mode = rolling fits one model per window and keeps no "
            "class ensembles to draw; the page shows the static classes only. Run "
            "`fluxit assess spectral` for a rolling fit.")
    column_map = _column_map(loaded, cfg)
    gases = [GasEntry(species=k[2:], sorbing=rh_classed(
                 k[2:], column_map.get(f"path_type_{k[2:]}", "closed")))
             for k in column_map
             if k.startswith("S_") and k != "S_Ts" and column_map[k] in loaded.spectra.columns]
    if not gases:
        raise ValueError("No gas spectrum is stored for the analysers' gases; "
                         "the store's spectra cannot be assessed.")
    fitted = select_gases(gases, sa_config)[0]
    if not fitted:
        raise ValueError("The settings' gases leave out every gas the store holds a "
                         "spectrum for; there is nothing to assess.")

    rows, row_ts, summary, spectra = loaded.rows, loaded.row_ts, loaded.summary, loaded.spectra
    outside = _outside_period(loaded, cfg, settings, row_ts)
    if outside.any():
        rows = [r for r, out in zip(rows, outside) if not out]
        inside_ts = set(row_ts[~outside].tolist())
        summary = summary[[_epoch(t) in inside_ts for t in summary["timestamp"]]]
        spectra = spectra[[_epoch(t) in inside_ts for t in spectra["timestamp"]]]
    lags = _display_lags(lag, [g.species for g in gases])
    last = loaded.last.get(SPECTRAL)
    if (isinstance(last, SpectralFit) and last.settings == as_given and last.slot_verdicts
            and last.stored_lags == stored_lags):
        result, ensemble_rows = last.assessment, last.ensemble_rows
        verdicts, slot_spectra = last.slot_verdicts, last.slot_spectra
    else:
        ensemble_rows = []
        verdicts, slot_spectra = {}, {}
        pipeline = None
        if sa_config.tf_source == "csa" and not stored_lags:
            # The cospectral fit is made under the settings' own time lags
            # (``run._assess_command``); the optimized method reads the
            # station's time-lag assessment from the store.
            from fluxit.steps.flux.timelag_io import spectral_pipeline_lags
            pipeline = spectral_pipeline_lags(
                cfg, summary, loaded.store.reduction_dir_for(loaded.slot_seconds),
                column_map, fs=loaded.fs_hz, store_md=loaded.metadata)
        result = spectral_assessment(spectra, summary, sa_config, column_map, tuple(gases),
                                     ensemble_rows=ensemble_rows, merged_rows=rows,
                                     slot_verdicts=verdicts, slot_spectra=slot_spectra,
                                     lags=pipeline)
        if sa_config.tf_source == "csa" and stored_lags:
            result.notes.append(STORED_LAGS_NOTE)
    if on_its_own:
        # A gas with no accepted half-hour: the Fit refuses in one line
        # (NoAcceptedHalfHour, a ValueError); onboarding's default is saved
        # with the gas not fitted (fluxit-205).
        refuse_gases_without_half_hours(result)
    # The page draws the gases the assessment fitted; one the settings left out
    # is in ``fit.assessment.notes``.
    gases = fitted
    t1 = time.perf_counter()
    z_minus_d = _z_minus_d(loaded)
    per_gas = {}
    for ge in gases:
        per_gas[ge.species] = _gas_view(loaded, ge, result, sa_config, column_map,
                                        ensemble_rows, verdicts.get(ge.species, {}),
                                        z_minus_d, outside,
                                        slot_spectra.get(ge.species, {}),
                                        lags.get(ge.species, 0.0))
    funnel, kept = _union_funnel(loaded.rows, outside, [verdicts.get(g.species, {})
                                                        for g in gases])
    fit = SpectralFit(gases=[g.species for g in gases], per_gas=per_gas, funnel=funnel,
                      total=len(loaded.row_ts), kept=kept, assessment=result,
                      ensemble_rows=ensemble_rows, reduction=loaded.reduction,
                      settings=as_given, lag={g: x for g, x in lags.items() if x},
                      slot_verdicts=verdicts, slot_spectra=slot_spectra,
                      stored_lags=stored_lags)
    fit.seconds = time.perf_counter() - t0
    loaded.timings["spectral_fit"] = t1 - t0
    loaded.timings["spectral_views"] = fit.seconds - (t1 - t0)
    loaded.last[SPECTRAL] = fit
    return fit


def _check_reduction(loaded: Loaded, cfg) -> None:
    """The CLI's refusal: a store reduced under another recipe is not what
    this code would hold, and settings naming another averaging period than
    the one loaded are not this reduction's. The slot length is the loaded
    period's unless the settings name one."""
    from fluxit.reduce import reduction_signature
    expected = reduction_signature(cfg)
    if cfg.get("time.slot_minutes") in (None, ""):
        expected["slot_seconds"] = loaded.slot_seconds
    if expected["slot_seconds"] != loaded.slot_seconds:
        raise ValueError(
            f"These settings average over {expected['slot_seconds'] / 60:g} minutes "
            f"and the reduction loaded is the {loaded.slot_seconds / 60:g}-minute one. "
            "Load the store with the pipeline's own period.")
    recorded = loaded.reduction
    if not recorded:
        return
    if recorded != expected:
        raise ValueError(
            f"The store's reduction was computed under recipe {recorded.get('recipe')} "
            f"with {recorded.get('slot_seconds')} s slots; this fluxit uses recipe "
            f"{expected['recipe']} with {expected['slot_seconds']} s slots. Reduce the "
            "store again (`fluxit reduce`) before assessing it.")


def _display_lags(lag, gases) -> dict[str, float]:
    """``spectral``'s ``lag`` as seconds per gas: one number for every gas,
    or a mapping by gas (a gas it leaves out is not rotated)."""
    if lag is None:
        return {}
    items = lag.items() if isinstance(lag, Mapping) else ((g, lag) for g in gases)
    out = {}
    for gas, value in items:
        x = _num(value)
        if x is None:
            raise ValueError(f"The display lag of {gas} is not a number of seconds: {value!r}")
        out[str(gas)] = x
    return out


def _outside_period(loaded, cfg, settings, row_ts) -> np.ndarray:
    """Which rows fall outside the page's period (local standard dates)."""
    from fluxit.steps.flux.planar_fit_assessment import parse_break
    out = np.zeros(row_ts.size, bool)
    start = str((settings or {}).get(PERIOD_START) or "").strip()
    end = str((settings or {}).get(PERIOD_END) or "").strip()
    if not (start or end):
        return out
    offset = _utc_offset_s(loaded, cfg)
    try:
        if start:
            out |= row_ts < parse_break(start, offset)
        if end:
            out |= row_ts >= parse_break(end, offset) + 86400
    except ValueError as exc:
        raise ValueError(f"The period: {exc}") from exc
    if out.all():
        raise ValueError("No half-hour of the store falls inside the period.")
    return out


def _z_minus_d(loaded: Loaded) -> float | None:
    """The first sonic's height above the displacement height, from the
    record's metadata, as ``context.build_slot_context`` takes them."""
    from fluxit.run import _record_view
    if "z_minus_d" in loaded.cache:
        return loaded.cache["z_minus_d"]
    view = _record_view(loaded.metadata)
    flat = view.get("flat", {})
    sonic = _sonic(loaded)
    z = _num((view.get("instruments", {}).get(f"instrument.{sonic}", {}) or {}).get("height"))
    if z is None:
        z = _num(flat.get("Site.measurement_height"))
    d = _num(flat.get("Site.displacement_height"))
    if d is None and _num(flat.get("Site.canopy_height")) is not None:
        d = 0.67 * _num(flat.get("Site.canopy_height"))
    out = None if z is None else z - (d or 0.0)
    loaded.cache["z_minus_d"] = out
    return out


def _num(value) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _class_label(gas_sorbing: bool, cls, config) -> str:
    if gas_sorbing:
        bins = [*config.rh_bins]
        half = (bins[1] - bins[0]) / 2.0 if len(bins) >= 2 else 5.0
        c = float(cls)
        return f"RH {max(c - half, 0):g}-{min(c + half, 100):g} %"
    months = [m for m, k in sorted(config.month_class_map.items()) if str(k) == str(cls)]
    if len(months) == 12:
        return "all months"
    return "months " + ", ".join(str(m) for m in months) if months else f"class {cls}"


def _class_curves(f, gas_spec, ref_spec, tp, config, bin_counts):
    """The measured ratio over Fn and the fitted model on the same axis,
    and the transfer function alone, for one class."""
    from fluxit.steps.flux.spectral_assessment import _denoise_spectrum
    from fluxit.steps.flux.transfer_functions import tf_iir_empirical
    nan = np.full(f.size, np.nan)
    if tp is None or not tp.Fn:
        return nan, nan, nan
    gas = gas_spec
    if tp.noise_method == "linear" and config.hfn_fmin > 0:
        gas, _slope = _denoise_spectrum(f, gas_spec, config.hfn_fmin,
                                        bin_counts if config.unbin else None)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ref_spec > 0, gas / (tp.Fn * ref_spec), np.nan)
        if tp.tf_model == "iir_phase":
            from fluxit.steps.flux.transfer_functions import tf_iir_with_phase
            tf = np.real(tf_iir_with_phase(f, 1.0 / (2.0 * math.pi * tp.fc), tp.t_lpf or 0.0))
        else:
            tf = tf_iir_empirical(f, tp.fc)
        model = tf.copy()
        if tp.noise_method in ("psa_a21", "h_hp") and tp.b is not None:
            model = tf + np.where(ref_spec > 0, f * tp.b / (tp.Fn * ref_spec), np.nan)
    return ratio, model, tf


BAND_PERCENTILES = ((10.0, 90.0), (25.0, 75.0))
"""The percentile bands given beside each ensemble curve, outer first."""


def _bands(stack, curve) -> list[tuple[np.ndarray, np.ndarray]]:
    """The percentile bands (``BAND_PERCENTILES``) of the rows of ``stack``,
    one row per half-hour, bin by bin: a list of (lower, upper) on the
    curve's own f, outer band first. NaN where the curve is NaN (a bin the
    ensemble left out, a bin no half-hour fills), so the shade lies on the
    curve's own support; [] without half-hours."""
    curve = np.asarray(curve, float)
    if stack is None:
        return []
    stack = np.asarray(stack, float)
    if stack.ndim != 2 or stack.shape[0] == 0 or stack.shape[1] != curve.size:
        return []
    shown = np.isfinite(curve)
    out = []
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for lo, hi in BAND_PERCENTILES:
            p = np.nanpercentile(stack, [lo, hi], axis=0)
            out.append((np.where(shown, p[0], np.nan), np.where(shown, p[1], np.nan)))
    return out


def _class_bands(f, rows, g, ref, ratio, tp, config, bc) -> dict:
    """A class's ``gas_bands``, ``reference_bands`` and ``ratio_bands`` from
    the normalised spectra of the half-hours its ensemble took (``rows``,
    (gas, ref) each); each half-hour's ratio is made as the class's own
    (``_class_curves``, the fitted Fn and noise treatment)."""
    rows = [(np.asarray(a, float), np.asarray(b, float)) for a, b in rows
            if len(a) == f.size and len(b) == f.size]
    if not rows:
        return {"gas_bands": [], "reference_bands": [], "ratio_bands": []}
    gs = np.vstack([a for a, _ in rows])
    rs = np.vstack([b for _, b in rows])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ratios = np.vstack([_class_curves(f, a, b, tp, config, bc)[0] for a, b in rows])
    return {"gas_bands": _bands(gs, g), "reference_bands": _bands(rs, ref),
            "ratio_bands": _bands(ratios, ratio)}


def _gas_view(loaded, ge, result, config, column_map, ensemble_rows, verdict, z_minus_d,
              outside, slot_spectra=None, lag: float = 0.0) -> dict:
    from fluxit.steps.flux.spectral_assessment import _gas_fit_range
    gas, sorbing = ge.species, ge.sorbing
    sel = (result.selection_report or {}).get("gases", {}).get(gas, {})
    per_class_n = sel.get("per_class", {})
    classes, details = [], []
    tps = {str(k[1]): tp for k, tp in result.tf_params.items() if k[0] == gas}
    f_range = _gas_fit_range(gas, config)
    # The half-hours each class's ensemble took, by the verdict that names
    # the class (after the endpoint guard's pooling), in time order.
    class_spectra: dict[str, list] = {}
    for row in loaded.rows:
        v = verdict.get(row["timestamp"])
        if isinstance(v, tuple) and slot_spectra and row["timestamp"] in slot_spectra:
            class_spectra.setdefault(str(v[1]), []).append(slot_spectra[row["timestamp"]])
    for r in (x for x in ensemble_rows if x["gas"] == gas):
        cls = r["class"]
        tp = tps.get(cls)
        f = np.asarray(r["f_bins"], float)
        g = np.asarray(r["gas_spec"], float)
        ref = np.asarray(r["ref_spec"], float)
        bc = np.asarray(r["bin_counts"], float) if r.get("bin_counts") is not None else None
        ratio, model, tf = _class_curves(f, g, ref, tp, config, bc)
        bands = _class_bands(f, class_spectra.get(str(cls), []), g, ref, ratio, tp, config, bc)
        if tp is None:
            status = "fit failed"
        elif tp.unresolved:
            status = f"unresolved: {tp.rolloff_diag or 'fc not constrained'}"
        elif tp.carried:
            status = "carried from a neighbouring class"
        else:
            status = "ok"
        classes.append({
            "label": _class_label(sorbing, cls, config),
            "n": int(per_class_n.get(cls, {}).get("n_slots", r.get("n_slots", 0))),
            "f": f, "gas": g, "reference": ref, "ratio": ratio, "model": model,
            "fc": float(tp.fc) if tp is not None else float("nan"),
            "fn": float(tp.Fn) if tp is not None else float("nan"),
            "noise_b": float(tp.b) if tp is not None and tp.b is not None else float("nan"),
            "fmax": float(r["fmax_eff"]) if np.isfinite(r["fmax_eff"]) else float(f_range[1]),
            "status": status,
            "rh": float(cls) if sorbing else float("nan"),
            **bands,
        })
        details.append({"class": cls, "count": np.asarray(r["count"], int),
                        "bin_counts": bc, "transfer_function": tf,
                        "unresolved": bool(tp.unresolved) if tp else False,
                        "rolloff_diag": tp.rolloff_diag if tp else None,
                        "carried": bool(tp.carried) if tp else False,
                        "tf_model": tp.tf_model if tp else ""})
    # Classes the fit made without an ensemble row (back-filled ones).
    for cls, tp in tps.items():
        if not any(c["class"] == cls for c in details):
            nan = np.full(0, np.nan)
            classes.append({"label": _class_label(sorbing, cls, config), "n": 0, "f": nan,
                            "gas": nan, "reference": nan, "ratio": nan, "model": nan,
                            "fc": float(tp.fc), "fn": float(tp.Fn),
                            "noise_b": float(tp.b) if tp.b is not None else float("nan"),
                            "fmax": float(f_range[1]),
                            "status": "carried from a neighbouring class" if tp.carried
                            else "ok", "rh": float(cls) if sorbing else float("nan"),
                            "gas_bands": [], "reference_bands": [], "ratio_bands": []})
            details.append({"class": cls, "count": np.zeros(0, int), "bin_counts": None,
                            "transfer_function": nan, "unresolved": bool(tp.unresolved),
                            "rolloff_diag": tp.rolloff_diag, "carried": bool(tp.carried),
                            "tf_model": tp.tf_model})

    fc_model = (result.sorbing_fc_models or {}).get(gas)
    fc_rh = None
    if sorbing and tps:
        pts = sorted((float(c), float(tp.fc)) for c, tp in tps.items()
                     if tp.fc and not tp.carried)
        grid = np.linspace(0.0, 100.0, 101)
        fc_rh = {"rh": np.array([p[0] for p in pts]), "fc": np.array([p[1] for p in pts]),
                 "model_rh": grid if fc_model is not None else np.zeros(0),
                 "model_fc": (np.array([fc_model.eval(x) for x in grid])
                              if fc_model is not None else np.zeros(0))}

    kept_idx = [i for i, t in enumerate(loaded.row_ts)
                if isinstance(verdict.get(loaded.rows[i]["timestamp"]), tuple)]
    cospectra, ogives = _cospectra(loaded, gas, column_map, kept_idx, z_minus_d, lag)
    _class_cospectra(loaded, gas, column_map, kept_idx, verdict, details, z_minus_d, lag)
    factors = _factors(loaded, gas, sorbing, result, config, column_map, kept_idx, tps,
                       fc_model)
    reasons: dict[str, int] = {}
    slot_reason, slot_class = [], []
    for i, row in enumerate(loaded.rows):
        v = "outside_period" if outside[i] else verdict.get(row["timestamp"], "no_spectrum")
        if isinstance(v, tuple):
            slot_reason.append("")
            slot_class.append(_class_label(sorbing, v[1], config))
        else:
            reasons[v] = reasons.get(v, 0) + 1
            slot_reason.append(v)
            slot_class.append("")
    no_fit = no_fit_why(result, gas)
    return {
        "gas": gas, "sorbing": sorbing,
        "fit_range": (float(f_range[0]), float(f_range[1])),
        "noise_from": (float(config.hfn_fmin)
                       if config.hf_noise_method not in ("none", "off") else None),
        "classes": classes, "class_details": details, "fc_rh": fc_rh,
        "cospectra": cospectra, "ogives": ogives, "factors": factors,
        "funnel": [(REASON_WORDS.get(k, k), n) for k, n in reasons.items() if n],
        "kept": len(kept_idx),
        "slots": {"t": loaded.row_ts.copy(), "reason": np.array(slot_reason, dtype=object),
                  "class": np.array(slot_class, dtype=object)},
        "no_fit": no_fit, "instead": NO_FIT_INSTEAD if no_fit else None,
    }


def no_fit_why(result, gas: str) -> str | None:
    """Why the spectral assessment ``result`` holds no transfer function for
    ``gas``, in one line; None when it holds one (fluxit-231): no spectrum
    to fit, no accepted half-hour (the selection's counts), no class with
    the half-hours a fit needs (how many were kept), or a fit that failed
    in every class. Onboarding's warning for a default saved with none says
    the same, gas by gas (``reduce._default_holds_nothing``)."""
    from fluxit.steps.flux.spectral_assessment import selection_counts
    if any(key[0] == gas for key in (result.tf_params or {})):
        return None
    s = (result.selection_report or {}).get("gases", {}).get(gas)
    if s is None:
        return "no spectrum to fit"
    if s.get("n_accepted", None) == 0:
        return f"no accepted half-hour, {selection_counts(s.get('reasons') or {})}"
    if not s.get("per_class"):
        return (f"no class holds the {int(result.config.min_samples_per_class)} half-hours "
                f"a fit needs ({int(s.get('n_accepted', 0))} kept)")
    return "the fit failed in every class"


def _fft_cov_column(co_col: str | None) -> str | None:
    if not co_col:
        return None
    return f"fft_cov_{co_col[3:]}" if co_col.startswith("Co_") else f"fft_cov_{co_col}"


def _stack(loaded, idx, col) -> np.ndarray | None:
    """The slots' binned spectra in ``col`` as one array, a row per slot."""
    if not col or not idx:
        return None
    arrays = [loaded.rows[i].get(col) for i in idx]
    n = max((len(a) for a in arrays if a is not None), default=0)
    if n == 0:
        return None
    out = np.full((len(arrays), n), np.nan)
    for j, a in enumerate(arrays):
        if a is not None and len(a) == n:
            out[j] = np.asarray(a, float)
    return out


def _pair_of(co_col: str, member: str) -> tuple[str, str] | None:
    """The stored pair ``(x, y)`` of ``Co_<x>_<y>`` when ``member`` is one
    of them, else None (column names may hold underscores themselves)."""
    body = co_col.removeprefix("Co_")
    if body.startswith(member + "_"):
        return member, body[len(member) + 1:]
    if body.endswith("_" + member):
        return body[:-len(member) - 1], member
    return None


def _relagged_stack(loaded, idx, col, gas_col, lag) -> tuple[np.ndarray | None, int]:
    """``_stack`` of the w'gas' cospectrum ``col``, each half-hour's rotated
    by ``lag`` seconds of the gas (``xspectra.relag_cospectrum`` with the
    stored quadrature ``Q_<x>_<y>``, at the row's own bin centres); a
    half-hour without a quadrature is a row of NaN, and so is a bin with no
    centre frequency (no FFT line of the record falls in it), which cannot
    be rotated. Also how many half-hours had no quadrature."""
    from fluxit.xspectra import relag_cospectrum
    stack = _stack(loaded, idx, col)
    pair = _pair_of(col, gas_col) if gas_col else None
    if stack is None:
        return None, 0
    if pair is None:
        return np.full(stack.shape, np.nan), len(idx)
    q_col = "Q_" + col[3:]
    missing = 0
    for j, i in enumerate(idx):
        row = loaded.rows[i]
        q, f = row.get(q_col), row.get("freq_bins")
        if q is None or f is None or isinstance(q, float) or len(q) != stack.shape[1] \
                or len(f) != stack.shape[1]:
            stack[j] = np.nan
            missing += 1
            continue
        stack[j] = relag_cospectrum(stack[j], np.asarray(q, float), np.asarray(f, float),
                                    lag, leading=gas_col, col_x=pair[0], col_y=pair[1])
    return stack, missing


def _cospectra(loaded, gas, column_map, kept_idx, z_minus_d, lag: float = 0.0):
    """The kept slots' cospectra of w'T' and w'gas', each over its FFT
    covariance, averaged; the Kaimal model at their median U and z/L; and
    the ogives of both. With ``lag`` (s) each w'gas' cospectrum is first
    rotated to the gas moved that much earlier (``_relagged_stack``), still
    over the stored FFT covariance, so its ogive need not end at 1;
    ``lag`` and ``lag_missing`` (half-hours with no quadrature, left out)
    say so."""
    from fluxit.steps.flux.cospectral_models import cospectrum_kaimal
    empty = {"f": np.zeros(0), "w_ts": np.zeros(0), "w_gas": np.zeros(0),
             "w_ts_bands": [], "w_gas_bands": []}
    if not kept_idx:
        return ({**empty, "model": np.zeros(0), "lag": float(lag), "lag_missing": 0},
                {**empty, "left_out": {"w_ts": np.zeros(0, bool), "w_gas": np.zeros(0, bool)}})
    f = np.asarray(loaded.rows[kept_idx[0]].get("freq_bins"), float)
    out = {"f": f, "lag": float(lag), "lag_missing": 0}
    normed: dict[str, np.ndarray | None] = {}
    for name, key in (("w_ts", "Co_w_Ts"), ("w_gas", f"Co_w_{gas}")):
        col = column_map.get(key)
        if name == "w_gas" and lag and col:
            stack, out["lag_missing"] = _relagged_stack(
                loaded, kept_idx, col, (column_map.get(f"S_{gas}") or "")[2:], lag)
        else:
            stack = _stack(loaded, kept_idx, col)
        cov_col = _fft_cov_column(col)
        normed[name] = None
        if stack is None or stack.shape[1] != f.size:
            out[name] = np.full(f.size, np.nan)
            out[f"{name}_bands"] = []
            continue
        cov = np.array([_num(loaded.rows[i].get(cov_col)) if cov_col else None
                        for i in kept_idx], dtype=float)
        ok = np.isfinite(cov) & (np.abs(cov) > 1e-12)
        # A bin no slot fills (the lowest ones, often) is NaN, not a warning.
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            normed[name] = stack[ok] / cov[ok, None] if ok.any() else None
            out[name] = (np.nanmean(normed[name], axis=0) if ok.any()
                         else np.full(f.size, np.nan))
        out[f"{name}_bands"] = _bands(normed[name], out[name])
    u = np.array([_num(loaded.rows[i].get("wind_speed")) for i in kept_idx], dtype=float)
    zl = np.array([_num(loaded.rows[i].get("stability")) for i in kept_idx], dtype=float)
    u_med = float(np.nanmedian(u)) if np.isfinite(u).any() else float("nan")
    zl_med = float(np.nanmedian(zl)) if np.isfinite(zl).any() else float("nan")
    if z_minus_d and math.isfinite(u_med) and u_med > 0 and math.isfinite(zl_med):
        out["model"] = cospectrum_kaimal(f, z_minus_d, 0.0, u_med, zl_med)
    else:
        out["model"] = np.full(f.size, np.nan)
    out.update({"u": u_med, "zL": zl_med, "z_minus_d": z_minus_d})
    ogives = {"f": f, "left_out": {}}
    for name in ("w_ts", "w_gas"):
        ogives[name] = _tail_ogive(f, out[name])
        ogives["left_out"][name] = ~(np.isfinite(out[name]) & np.isfinite(f) & (f > 0))
        # Each half-hour's own ogive, made as the ensemble's is.
        rows = normed[name]
        ogives[f"{name}_bands"] = (
            _bands(np.vstack([_tail_ogive(f, c) for c in rows]), ogives[name])
            if rows is not None and len(rows) else [])
    return out, ogives


def _tail_ogive(f: np.ndarray, fco: np.ndarray) -> np.ndarray:
    """∫ Co df from the highest bin that holds data down to each bin, over
    the bins that hold data only: the trapezoid of ``f·Co`` against ln f
    between their centres (how the spectral corrections integrate the same
    bins). A bin with no data inside that range is bridged by the same
    trapezoid; below the lowest bin with data and above the highest the
    ogive is NaN, not held flat. Zero at the top bin with data.

    The Welch cospectra fill the log bins only where a bin is wider than
    the segments' frequency step: below about ten times that step most bins
    are empty, and below the step itself all are. Summing bin by bin with
    empty bins as zero (fluxit-131) dropped the covariance between the
    filled ones, so the ogives levelled off below 1 at low frequency."""
    f = np.asarray(f, float)
    fco = np.asarray(fco, float)
    tail = np.full(f.size, np.nan)
    has = np.isfinite(fco) & np.isfinite(f) & (f > 0)
    if has.sum() < 2:
        return tail
    order = np.argsort(f[has])
    lf, p = np.log(f[has][order]), fco[has][order]
    seg = 0.5 * (p[:-1] + p[1:]) * np.diff(lf)
    node = np.append(np.cumsum(seg[::-1])[::-1], 0.0)
    inside = np.isfinite(f) & (f > 0)
    inside[inside] = (np.log(f[inside]) >= lf[0]) & (np.log(f[inside]) <= lf[-1])
    lx = np.log(f[inside])
    j = np.searchsorted(lf, lx, side="left")
    px = np.interp(lx, lf, p)
    tail[inside] = node[j] + 0.5 * (px + p[j]) * (lf[j] - lx)
    return tail


def _class_cospectra(loaded, gas, column_map, kept_idx, verdict, details, z_minus_d,
                     lag: float = 0.0) -> None:
    """Each class's own ``t``, ``cospectra`` and ``ogives``, into its
    ``class_details`` entry: the kept slots whose verdict names the class,
    which are the half-hours its ensemble (and so its fit) took, after the
    endpoint guard's pooling; a back-filled class took none. Reads only:
    the fit, the factors and the all-kept curves do not depend on it."""
    by_class: dict[str, list[int]] = {}
    for i in kept_idx:
        by_class.setdefault(str(verdict[loaded.rows[i]["timestamp"]][1]), []).append(i)
    for d in details:
        idx = by_class.get(str(d["class"]), [])
        d["t"] = np.array([loaded.row_ts[i] for i in idx], dtype=np.int64)
        d["cospectra"], d["ogives"] = _cospectra(loaded, gas, column_map, idx, z_minus_d, lag)


def _factors(loaded, gas, sorbing, result, config, column_map, kept_idx, tps, fc_model):
    """Each kept slot's factor from the fitted model: Fratini et al. (2012)'s
    direct factor on the slot's stored w'T' cospectrum, with the class's fc
    (or the fc(RH) model's at the slot's RH, for a sorbing gas), within the
    gas's factor bounds; NaN where the class's fc is unresolved."""
    from fluxit.steps.flux.spectral_assessment import _gas_bpcf_bounds
    from fluxit.steps.flux.spectral_corrections import _fratini12_factor
    t = np.array([loaded.row_ts[i] for i in kept_idx], dtype=np.int64)
    out = np.full(t.size, np.nan)
    col = column_map.get("Co_w_Ts")
    lo, hi = _gas_bpcf_bounds(gas, sorbing, config)
    for j, i in enumerate(kept_idx):
        row = loaded.rows[i]
        co = row.get(col) if col else None
        f = row.get("freq_bins")
        if co is None or f is None:
            continue
        # A cospectral fit's t_lpf goes into the integral with the cut-off,
        # as at process time (``spectral_corrections._fitted_t_lpf``).
        cls = _slot_class(row, sorbing, config)
        tp = tps.get(str(cls))
        if sorbing and fc_model is not None and _num(row.get("rh")) is not None:
            fc = fc_model.eval(_num(row.get("rh")))
        else:
            if tp is None or tp.unresolved:
                continue
            fc = tp.fc
        t_lpf = (tp.t_lpf if tp is not None and tp.tf_model == "iir_phase"
                 and tp.t_lpf is not None and math.isfinite(tp.t_lpf) else None)
        x = _fratini12_factor(np.asarray(f, float), np.asarray(co, float), fc, t_lpf=t_lpf)
        if np.isfinite(x):
            out[j] = min(max(x, lo), hi)
    return {"t": t, "factor": out,
            "factor_note": "Fratini et al. 2012's direct factor on the slot's stored w'T' "
                           "cospectrum (binned, the sonic's own transfer function not "
                           "deconvolved), within the gas's factor bounds"}


def _slot_class(row, sorbing, config):
    from fluxit.steps.flux.spectral_assessment import _classify_interval
    return _classify_interval(pd.Timestamp(row["timestamp"]), row.get("rh", np.nan),
                              sorbing, config)


def _union_funnel(rows, outside, verdicts: list[dict]) -> tuple[list[tuple[str, int]], int]:
    """Every slot once: kept if any gas keeps it, else under the first gas's
    reason."""
    counts: dict[str, int] = {}
    kept = 0
    for i, row in enumerate(rows):
        if outside[i]:
            counts["outside_period"] = counts.get("outside_period", 0) + 1
            continue
        found = [d.get(row["timestamp"]) for d in verdicts]
        if any(isinstance(v, tuple) for v in found):
            kept += 1
            continue
        reason = next((v for v in found if v), "no_spectrum")
        counts[reason] = counts.get(reason, 0) + 1
    return [(REASON_WORDS.get(k, k), n) for k, n in counts.items() if n], kept


# -- one half-hour --------------------------------------------------------

def _spectral_fit_for(loaded: Loaded, settings: Mapping | None) -> SpectralFit:
    """The last ``spectral`` fit on ``loaded`` when it was made with these
    settings, else a new one."""
    as_given = {str(k): str(v) for k, v in (settings or {}).items()}
    fit = loaded.last.get(SPECTRAL)
    if isinstance(fit, SpectralFit) and fit.settings == as_given:
        return fit
    return spectral(loaded, settings)


def half_hour_spectrum(loaded: Loaded, settings: Mapping | None, t, gas: str, *,
                       lag: float | None = None, full_resolution: bool = False) -> dict:
    """One kept half-hour of ``gas`` as the Spectral page draws a class:
    its own normalised spectra, its ratio and its class's model, its
    cospectra and ogives and its factor. ``t`` is the half-hour's start (UTC
    epoch s, or anything ``pd.Timestamp`` reads as UTC), one of the half-hours
    the spectral assessment keeps for ``gas`` under these settings (the
    ``factors``' ``t``); any other raises ``ValueError`` naming the nearest
    kept one. Reuses the last ``spectral`` fit on ``loaded`` when it was
    made with the same settings, else fits. Read only: no fit, factor or
    saved file depends on it.

    The dict holds ``t``, ``gas``, ``class`` (its class's label, after the
    endpoint guard's pooling), ``rh``, ``u`` (m/s) and ``zL``; ``f`` (Hz,
    the class's bins) with ``gas_spectrum``, ``reference`` (f·S over the half-hour's
    FFT variance -- or the two cospectra over their covariances in
    cospectra mode -- NaN in a bin its ensemble did not take), ``ratio`` (the
    gas over Fn times the reference, with the class's noise treatment, as
    the class's own ratio) and ``model`` (the class's fitted model on the
    same axis); ``fc``, ``fn`` and ``status`` of the class; ``cospectra``
    and ``ogives`` as ``SpectralFit``'s, of this half-hour alone (``lag``
    rotates its w'gas' one as ``spectral``'s does); ``factor``, the factor
    the fit gives it. With ``full_resolution`` also ``spectrum``, the gas's
    full-resolution spectrum recomputed from the store as ``peaks`` gives
    the strongest peak's (``t, f, psd, background, threshold, peaks``), or
    None with ``spectrum_error`` saying why (about a second, cached)."""
    fit = _spectral_fit_for(loaded, settings)
    if gas not in fit.per_gas:
        raise ValueError(f"No spectral fit of {gas!r}; the fit's gases are "
                         f"{', '.join(fit.gases)}.")
    t = _epoch(t)
    view = fit.per_gas[gas]
    kept_t = np.asarray(view["factors"]["t"], dtype=np.int64)
    hit = np.flatnonzero(kept_t == t)
    if not hit.size:
        if not kept_t.size:
            raise ValueError(f"The spectral assessment keeps no half-hour of {gas}.")
        near = int(kept_t[np.argmin(np.abs(kept_t - t))])
        raise ValueError(
            f"The half-hour starting {pd.Timestamp(t, unit='s', tz='UTC'):%Y-%m-%d %H:%M} UTC "
            f"({t}) is not one the spectral assessment keeps for {gas}; the nearest kept "
            f"one starts {pd.Timestamp(near, unit='s', tz='UTC'):%Y-%m-%d %H:%M} UTC ({near}).")
    i = int(np.flatnonzero(loaded.row_ts == t)[0])
    row = loaded.rows[i]
    cfg = _cfg(loaded, settings)
    from fluxit.run import _build_sa_config
    config = _build_sa_config(cfg)
    if loaded.fs_hz:
        config.sampling_frequency = loaded.fs_hz
    column_map = _column_map(loaded, cfg)
    sorbing = bool(view["sorbing"])
    cls = str(fit.slot_verdicts[gas][row["timestamp"]][1])
    tp = next((p for k, p in fit.assessment.tf_params.items()
               if k[0] == gas and str(k[1]) == cls), None)
    ens = next((r for r in fit.ensemble_rows
                if r["gas"] == gas and str(r["class"]) == cls), None)
    g, ref = fit.slot_spectra.get(gas, {}).get(row["timestamp"], (None, None))
    if ens is not None:
        f = np.asarray(ens["f_bins"], float)
        bc = np.asarray(ens["bin_counts"], float) if ens.get("bin_counts") is not None else None
    else:
        f, bc = np.asarray(row.get("freq_bins", []), float), None
    if g is None or len(g) != f.size:
        g = ref = np.full(f.size, np.nan)
    g, ref = np.asarray(g, float), np.asarray(ref, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ratio, _model, _tf = _class_curves(f, g, ref, tp, config, bc)
    label = _class_label(sorbing, cls, config)
    shown = next((c for c in view["classes"] if c["label"] == label), None)
    model = (np.asarray(shown["model"], float) if shown is not None
             and len(shown["model"]) == f.size else np.full(f.size, np.nan))
    cospectra, ogives = _cospectra(loaded, gas, column_map, [i], _z_minus_d(loaded),
                                   float(lag or 0.0))
    out = {
        "t": t, "gas": gas, "class": label,
        "rh": _num(row.get("rh")) if _num(row.get("rh")) is not None else float("nan"),
        "u": cospectra.get("u", float("nan")), "zL": cospectra.get("zL", float("nan")),
        "f": f, "gas_spectrum": g, "reference": ref, "ratio": ratio, "model": model,
        "fc": float(tp.fc) if tp is not None else float("nan"),
        "fn": float(tp.Fn) if tp is not None else float("nan"),
        "status": shown["status"] if shown is not None else "fit failed",
        "cospectra": cospectra, "ogives": ogives,
        "factor": float(np.asarray(view["factors"]["factor"], float)[hit[0]]),
    }
    if full_resolution:
        col = (column_map.get(f"S_{gas}") or "")[2:]
        out["spectrum"], out["spectrum_error"] = (
            _peak_spectrum(loaded, cfg, t, col) if col
            else (None, "the gas has no stored spectrum"))
    return out


# -- the model cospectra and transfer functions (fluxit-221) ---------------

#: The representative set's stability classes, by z/L: (label, from, below).
MODEL_SET_CLASSES = (("unstable", -math.inf, -0.1), ("near-neutral", -0.1, 0.1),
                     ("stable", 0.1, math.inf))
#: The ranks of wind speed the set takes within each class, as shares of the
#: class (nearest rank), with their words.
MODEL_SET_RANKS = ((0.1, "low"), (0.5, "median"), (0.9, "high"))
#: The set's rule in words (DECISIONS.md D11302).
MODEL_SET_RULE = (
    "The half-hours with a wind speed and a stability in the reduction (and, for a gas, a "
    "sonic temperature), inside the page's period, in three classes of z/L: unstable below "
    "-0.1, near-neutral from -0.1 to below 0.1, stable from 0.1. In each class, the "
    "half-hours at the 10th, 50th and 90th percentile of the class's wind speed (nearest "
    "rank): up to nine half-hours, fewer where a class has fewer.")
#: Every key of ``model_cospectra_set``'s dict; each of its members holds
#: ``model_cospectra``'s keys and ``class`` and ``why``.
MODEL_SET_KEYS = frozenset({"flux", "rule", "classes", "considered", "members"})


def model_fluxes(loaded: Loaded) -> dict[str, dict]:
    """The fluxes ``model_cospectra`` draws for this store: ``H`` and
    ``TAU`` where the store has a sonic (H where it has its temperature),
    then each gas, by its species in lower case (``co2``) -- with
    ``@<analyser>`` where two analysers measure one species. Each maps to
    ``{"variable", "analyser", "species"}``: the stored column whose
    covariance with w is the flux (any of a gas's forms: the transfer
    functions depend on the species and the analyser, not the form)."""
    from fluxit.columns import column_base, column_role_id
    from fluxit.model_cospectra import flux_variable
    from fluxit.species import parse_species_form
    if "model_fluxes" in loaded.cache:
        return loaded.cache["model_fluxes"]
    cols = [*loaded.summary.columns]   # `list` is this module's own (fluxit-124)
    sa = _sonic(loaded) or ""
    out: dict[str, dict] = {}
    if sa and f"cov_w_{flux_variable('H', sa)}" in cols:
        out["H"] = {"variable": flux_variable("H", sa), "analyser": None, "species": None}
    if sa and f"mean_{flux_variable('TAU', sa)}" in cols:
        out["TAU"] = {"variable": flux_variable("TAU", sa), "analyser": None, "species": None}
    gases: dict[tuple[str, str], str] = {}
    for col in cols:
        if not col.startswith("cov_w_"):
            continue
        var = col[len("cov_w_"):]
        species, _form = parse_species_form(column_base(var))
        if species:
            gases.setdefault((species, (column_role_id(var) or "").upper()), var)
    for (species, ga), var in gases.items():
        shared = sum(1 for s, _g in gases if s == species) > 1
        name = f"{species.lower()}@{ga}" if shared else species.lower()
        out[name] = {"variable": var, "analyser": ga, "species": species}
    loaded.cache["model_fluxes"] = out
    return out


def _model_flux(loaded: Loaded, flux: str) -> dict:
    fluxes = model_fluxes(loaded)
    if flux not in fluxes:
        raise ValueError(f"No flux {flux!r} in this store; its fluxes are "
                         f"{', '.join(fluxes) or 'none'}.")
    return fluxes[flux]


def _summary_epochs(loaded: Loaded) -> np.ndarray:
    if "summary_epochs" not in loaded.cache:
        loaded.cache["summary_epochs"] = np.array(
            [_epoch(v) for v in loaded.summary["timestamp"]], dtype=np.int64)
    return loaded.cache["summary_epochs"]


def _model_cfg(loaded: Loaded, settings: Mapping | None):
    """The settings as a run on this store takes them: the spectral method a
    project leaves unnamed is the one a run names for a store with a
    reduction (``name_default_spectral``), so ``method`` says what the run
    applies."""
    from fluxit.steps.flux.spectral_corrections import name_default_spectral
    cfg = _cfg(loaded, settings)
    cfg["_slot_seconds"] = loaded.slot_seconds
    name_default_spectral(cfg, None, quiet=True)
    return cfg


def _summary_column(loaded: Loaded, col: str) -> np.ndarray:
    if col not in loaded.summary.columns:
        return np.full(len(loaded.summary), np.nan)
    return pd.to_numeric(loaded.summary[col], errors="coerce").to_numpy(float)


def _model_at(loaded: Loaded, cfg, i: int, spec: dict) -> dict:
    """``model_cospectra.curves`` for the summary's row ``i``: the
    half-hour's metadata as a run assembles it, its U and z/L and its slot
    means of the sonic temperature and the pressure as the reduction
    stored them."""
    from types import SimpleNamespace

    from fluxit.model_cospectra import curves
    from fluxit.run import _slot_md_and_context
    t = int(_summary_epochs(loaded)[i])
    _flat, md, _ctx = _slot_md_and_context(loaded.metadata, SimpleNamespace(timestamp=t), cfg)
    row = loaded.summary.iloc[i]
    sa = _sonic(loaded) or ""
    tu = {"ZL": _num(row.get("stability")), "WS": _num(row.get("wind_speed"))}
    st = {}
    for col in loaded.summary.columns:
        name = col[len("mean_"):]
        if col.startswith("mean_") and (name == f"T_SONIC@{sa}" or name.startswith("PA@")):
            value = _num(row.get(col))
            if value is not None:
                st[name] = value
    return curves(cfg, md, sa, tu, st, spec["variable"], spec["analyser"])


def model_cospectra(loaded: Loaded, settings: Mapping | None, t, flux: str) -> dict:
    """Moncrieff et al. (1997)'s model cospectrum and transfer functions of
    one half-hour and one flux (``model_fluxes``' names: ``H``, ``TAU``,
    ``co2``, ...), on the frequency grid the analytic correction integrates
    on, made by the correction's own functions (``model_cospectra.curves``,
    whose docstring lists every key). ``t`` is the half-hour's start (UTC
    epoch s, or anything ``pd.Timestamp`` reads as UTC), any half-hour of
    the reduction; another raises ``ValueError`` naming the nearest.

    The half-hour's U and z/L are the reduction's (``wind_speed``,
    ``stability``), its T and P the reduction's slot means of the sonic
    temperature and the pressure; z, d and the instruments' figures are the
    metadata at the half-hour. A run's own U and z/L, after its rotation and
    detrending, differ from them a little, so ``factor`` is the factor the
    correction gives for these inputs. A half-hour without what a curve
    needs is not an error: ``missing`` and ``refusal`` say what is missing,
    and the curves it allows are given. Read only."""
    spec = _model_flux(loaded, flux)
    t = _epoch(t)
    epochs = _summary_epochs(loaded)
    hit = np.flatnonzero(epochs == t)
    if not hit.size:
        if not epochs.size:
            raise ValueError("The reduction holds no half-hour.")
        near = int(epochs[np.argmin(np.abs(epochs - t))])
        when = pd.Timestamp(t, unit="s", tz="UTC")
        raise ValueError(
            f"The reduction has no half-hour starting {when:%Y-%m-%d %H:%M} UTC ({t}); the "
            f"nearest starts {pd.Timestamp(near, unit='s', tz='UTC'):%Y-%m-%d %H:%M} UTC "
            f"({near}).")
    out = _model_at(loaded, _model_cfg(loaded, settings), int(hit[0]), spec)
    return {"t": t, "flux": flux, **out}


def model_cospectra_set(loaded: Loaded, settings: Mapping | None, flux: str) -> dict:
    """``model_cospectra`` for a few half-hours that span the record's
    conditions, for the page to draw together, chosen by ``MODEL_SET_RULE``
    (three stability classes, three wind speeds in each; D11302).

    Returns ``flux``, ``rule`` (the rule in words), ``classes`` (class ->
    how many half-hours it holds), ``considered`` (how many half-hours the
    rule chose among) and ``members``: per chosen half-hour, in class order
    and by wind speed within it, ``model_cospectra``'s dict with ``class``
    and ``why`` (the class, the wind speed and its rank in words). Read
    only."""
    spec = _model_flux(loaded, flux)
    cfg = _model_cfg(loaded, settings)
    epochs = _summary_epochs(loaded)
    u = _summary_column(loaded, "wind_speed")
    zl = _summary_column(loaded, "stability")
    ok = np.isfinite(u) & (u > 0) & np.isfinite(zl)
    if spec["species"] is not None:
        ok &= np.isfinite(_summary_column(loaded, f"mean_T_SONIC@{_sonic(loaded) or ''}"))
    if epochs.size:
        ok &= ~_outside_period(loaded, cfg, settings, epochs)
    members: list[dict] = []
    classes: dict[str, int] = {}
    for label, lo, hi in MODEL_SET_CLASSES:
        idx = np.flatnonzero(ok & (zl >= lo) & (zl < hi))
        classes[label] = int(idx.size)
        order = idx[np.argsort(u[idx], kind="stable")]
        taken: list[int] = []
        for share, word in MODEL_SET_RANKS:
            if not order.size:
                break
            k = math.floor(share * (order.size - 1) + 0.5)
            i = int(order[k])
            if i in taken:
                continue
            taken.append(i)
            bounds = (f"z/L below {hi:g}" if lo == -math.inf else
                      f"z/L from {lo:g}" if hi == math.inf else f"z/L from {lo:g} to below {hi:g}")
            why = (f"{label} ({bounds}; z/L = {zl[i]:.3g}); the class's {word} wind speed "
                   f"({share * 100:g}th percentile): {u[i]:.2f} m/s, {k + 1} of {order.size} "
                   "by wind speed")
            members.append({"t": int(epochs[i]), "flux": flux, "class": label, "why": why,
                            **_model_at(loaded, cfg, i, spec)})
    return {"flux": flux, "rule": MODEL_SET_RULE, "classes": classes,
            "considered": int(ok.sum()), "members": members}


# -- narrow peaks ---------------------------------------------------------

#: Two peaks of different half-hours are one line when their frequencies
#: lie within this many full-resolution bin widths (``psd_df``) of each
#: other, chained: a line's frequency drifts by a fraction of a bin between
#: half-hours, and the detector places it to a quarter of one.
PEAK_GROUP_BINS = 2.0


@dataclass
class Peaks:
    """``peaks``'s result. ``per_gas[gas]`` holds:

    - ``column``: the stored spectral column the gas's peaks are of;
    - ``kept``: how many half-hours the spectral assessment keeps for the
      gas; ``kept_searched``: how many of them were searched (the share's
      denominator); ``searched``: how many half-hours were
      searched at all (``share_all``'s): a half-hour with no spectrum of
      the gas, or with less than 90 % of its samples measured, is not;
    - ``groups``: the kept half-hours' peaks grouped by frequency, the most
      widespread first, each a dict ``f`` (Hz, the median), ``f_lo``,
      ``f_hi``, ``n`` (kept half-hours carrying it), ``share`` (``n /
      kept_searched``), ``n_all`` and ``share_all`` (over every half-hour searched),
      ``height`` (median peak over its local background) and
      ``height_max``, ``width`` (median full width at half the excess, Hz),
      ``variance_share`` (median share of the gas's variance), ``t_max``
      (the kept half-hour where it is highest, UTC epoch s);
    - ``strongest``: ``t, f, height`` of the highest peak in a kept
      half-hour, or None where no kept half-hour carries one;
    - ``spectrum``: that half-hour's full-resolution spectrum, recomputed
      from the store by the reduction's own code: ``t``, ``f`` (Hz),
      ``psd`` (one-sided density), ``background`` (the detector's local
      mean, NaN where no bin is tested), ``threshold`` (the ratio to the
      background a peak exceeds), ``peaks`` (``f, height, width,
      variance_share`` arrays); or None, with ``spectrum_error`` saying why.

    ``df_hz`` is the full-resolution bin width; ``group_hz`` the grouping
    tolerance (``PEAK_GROUP_BINS`` bins).
    """

    gases: list[str]
    per_gas: dict[str, dict]
    df_hz: float | None
    group_hz: float | None
    settings: dict[str, str]
    seconds: float = 0.0


def peaks(loaded: Loaded, settings: Mapping | None, *, spectrum: bool = True) -> Peaks:
    """The narrow spectral peaks the reduction found (DESIGN.md D26), per
    gas, over the half-hours the spectral assessment keeps for these
    settings (:class:`Peaks`). Reuses the last ``spectral`` fit on
    ``loaded`` when it was made with the same settings, else fits. With
    ``spectrum`` the full-resolution spectrum of the half-hour carrying the
    strongest peak is recomputed from the store (about a second, cached on
    ``loaded``)."""
    t0 = time.perf_counter()
    as_given = {str(k): str(v) for k, v in (settings or {}).items()}
    fit = _spectral_fit_for(loaded, settings)
    cfg = _cfg(loaded, settings)
    column_map = _column_map(loaded, cfg)
    df_vals = np.array([_num(r.get("psd_df")) for r in loaded.rows], dtype=float)
    df_hz = float(np.nanmedian(df_vals)) if np.isfinite(df_vals).any() else None
    tol = PEAK_GROUP_BINS * df_hz if df_hz else None
    per_gas = {}
    for gas in fit.gases:
        col = (column_map.get(f"S_{gas}") or "")[2:]
        kept = fit.per_gas[gas]["slots"]["reason"] == ""
        per_gas[gas] = _gas_peaks(loaded, cfg, col, kept, tol, spectrum)
    out = Peaks(gases=[*fit.gases], per_gas=per_gas, df_hz=df_hz, group_hz=tol,
                settings=as_given)
    out.seconds = time.perf_counter() - t0
    return out


def _column_map(loaded: Loaded, cfg) -> dict:
    """The record's column map (``run._record_column_map``), cached per
    settings as ``spectral`` caches it."""
    from fluxit.run import _record_column_map
    key = ("column_map", tuple(sorted((k, str(v)) for k, v in cfg.items()
                                      if not str(k).startswith(F12))))
    if key not in loaded.cache:
        loaded.cache[key] = _record_column_map(cfg, loaded.metadata)
    return loaded.cache[key]


def _slot_peaks(row: dict, col: str) -> tuple | None:
    """A row's stored peak lists for ``col`` (f, height, width, variance
    share), or None where it holds no search (no spectrum, or too few
    measured samples: ``PKS_<col>`` false)."""
    from fluxit.onboard_products import PEAK_COLUMNS, PEAK_SEARCHED_PREFIX
    searched = row.get(f"{PEAK_SEARCHED_PREFIX}{col}")
    if searched is None or (isinstance(searched, float) and math.isnan(searched)) \
            or not bool(searched):
        return None
    lists = []
    for prefix in PEAK_COLUMNS:
        v = row.get(f"{prefix}{col}")
        if v is None or isinstance(v, float):
            return None
        lists.append(np.asarray(v, float))
    return tuple(lists)


def _gas_peaks(loaded, cfg, col, kept, tol, spectrum) -> dict:
    searched_idx, found = [], []          # found: (f, height, width, share, i)
    for i, row in enumerate(loaded.rows):
        p = _slot_peaks(row, col) if col else None
        if p is None:
            continue
        searched_idx.append(i)
        found += [(f, h, w, v, i) for f, h, w, v in zip(*p)]
    n_kept = sum(1 for i in searched_idx if kept[i])
    out = {"column": col, "kept": int(np.sum(kept)), "kept_searched": n_kept,
           "searched": len(searched_idx), "groups": [],
           "strongest": None, "spectrum": None, "spectrum_error": None}
    if not searched_idx:
        out["spectrum_error"] = ("the reduction holds no peak search for this gas"
                                 if col else "the gas has no stored spectrum")
        return out
    kept_found = sorted((p for p in found if kept[p[4]]), key=lambda p: p[0])
    groups: list[list[tuple]] = []
    for p in kept_found:
        if groups and tol and p[0] - groups[-1][-1][0] <= tol:
            groups[-1].append(p)
        else:
            groups.append([p])
    for g in groups:
        f_lo, f_hi = g[0][0], g[-1][0]
        slots = {p[4] for p in g}
        pad = tol or 0.0
        all_slots = {p[4] for p in found if f_lo - pad <= p[0] <= f_hi + pad}
        top = max(g, key=lambda p: p[1])
        out["groups"].append({
            "f": float(np.median([p[0] for p in g])), "f_lo": float(f_lo),
            "f_hi": float(f_hi), "n": len(slots),
            "share": len(slots) / n_kept if n_kept else float("nan"),
            "n_all": len(all_slots), "share_all": len(all_slots) / len(searched_idx),
            "height": float(np.median([p[1] for p in g])), "height_max": float(top[1]),
            "width": float(np.median([p[2] for p in g])),
            "variance_share": float(np.median([p[3] for p in g])),
            "t_max": int(loaded.row_ts[top[4]])})
    out["groups"].sort(key=lambda d: (-d["n"], -d["height_max"]))
    if not kept_found:
        out["spectrum_error"] = "no kept half-hour carries a peak"
        return out
    top = max(kept_found, key=lambda p: p[1])
    t = int(loaded.row_ts[top[4]])
    out["strongest"] = {"t": t, "f": float(top[0]), "height": float(top[1])}
    if spectrum:
        out["spectrum"], out["spectrum_error"] = _peak_spectrum(loaded, cfg, t, col)
    return out


def _peak_spectrum(loaded, cfg, t, col):
    """One slot's full-resolution spectrum of ``col``, recomputed from the
    store (``reduce.slot_full_resolution``), cached on ``loaded``."""
    from fluxit.reduce import slot_full_resolution
    key = ("peak_spectrum", int(t), col)
    if key not in loaded.cache:
        try:
            spectra = slot_full_resolution(loaded.store, cfg, t, [col])
        except Exception as exc:  # noqa: BLE001 - the panel says why, the rest stands
            return None, f"the spectrum could not be recomputed: {exc}"
        if col not in spectra:
            return None, "the slot holds no spectrum of this gas"
        loaded.cache[key] = {"t": int(t), **spectra[col]}
    return loaded.cache[key], None


# -- planar fit -----------------------------------------------------------

def planar_fit(loaded: Loaded, settings: Mapping | None) -> PlanarFit:
    """The planar-fit assessment for these settings, and what the page draws
    (:class:`PlanarFit`)."""
    from fluxit.steps.flux.planar_fit_assessment import planar_fit_assessment
    from fluxit.steps.flux.planar_fit_io import (
        build_planar_fit_config,
        planar_fit_doc,
        sector_directions,
        sonic_splits,
    )

    t0 = time.perf_counter()
    cfg = _cfg(loaded, settings)
    pf_cfg = build_planar_fit_config(cfg)
    sonic = _sonic(loaded)
    ts, u, v, w, wd_raw = loaded.winds
    key = ("wd", pf_cfg.sector_frame)
    if key not in loaded.cache:
        loaded.cache[key] = sector_directions(ts, wd_raw, loaded.metadata, pf_cfg.sector_frame)
    wd = loaded.cache[key]
    if "splits" not in loaded.cache:
        loaded.cache["splits"] = sonic_splits(loaded.metadata, sonic)
    result = planar_fit_assessment(ts, u, v, w, wd, cfg=pf_cfg, splits=loaded.cache["splits"],
                                   sonic=sonic, utc_offset_s=_utc_offset_s(loaded, cfg))
    view = _planar_view(result, pf_cfg, ts, u, v, w, wd)
    fit = PlanarFit(assessment=planar_fit_doc(result), result=result,
                    settings={str(k): str(v) for k, v in (settings or {}).items()}, **view)
    fit.seconds = time.perf_counter() - t0
    loaded.timings["planar_fit"] = fit.seconds
    loaded.last[PLANAR_FIT] = fit
    return fit


def planar_reasons(ts, u, v, w, wd, cfg) -> np.ndarray:
    """Each slot's reason for leaving the planar fit's selection, as
    ``planar_fit_assessment`` counts them ("" for a candidate)."""
    from fluxit.steps.flux.planar_fit_assessment import (
        _fixed_edges,
        _parse_utc,
        sector_of,
    )
    ts = np.asarray(ts, np.int64)
    u, v, w, wd = (np.asarray(x, float) for x in (u, v, w, wd))
    fixed = _fixed_edges(cfg)
    by_sector = cfg.sectors == "detected" or (fixed is not None and len(fixed) > 1) \
        or (cfg.sectors == "equal" and cfg.n_sectors > 1)
    finite = np.isfinite(u) & np.isfinite(v) & np.isfinite(w)
    if by_sector:
        finite &= np.isfinite(wd)
    reason = np.full(ts.size, "", dtype=object)
    reason[~finite] = "missing"
    speed = np.hypot(u, v)
    slow = finite & (speed < cfg.min_wind_speed)
    fast = finite & ~slow & (speed > cfg.max_wind_speed)
    steep = finite & ~slow & ~fast & (np.abs(w) > cfg.max_abs_w)
    reason[slow], reason[fast], reason[steep] = "low_wind", "high_wind", "large_w"
    keep = finite & ~slow & ~fast & ~steep
    lo, hi = _parse_utc(cfg.start), _parse_utc(cfg.end)
    outside = np.zeros(ts.size, bool)
    if lo is not None:
        outside |= ts < lo
    if hi is not None:
        outside |= ts >= hi
    reason[keep & outside] = "outside_window"
    keep &= ~outside
    if cfg.sectors == "equal" and cfg.exclude_sectors:
        sectors = np.array([sector_of(x, cfg) if np.isfinite(x) else -1 for x in wd])
        excluded = np.isin(sectors, [int(k) - 1 for k in cfg.exclude_sectors])
        reason[keep & excluded] = "excluded_sector"
    return reason


def _planar_view(result, cfg, ts, u, v, w, wd) -> dict:
    from fluxit.steps.flux.planar_fit_assessment import plane_fit_kept
    ts = np.asarray(ts, np.int64)
    speed = np.hypot(u, v)
    reason = planar_reasons(ts, u, v, w, wd, cfg)
    candidate = reason == ""
    n = ts.size
    period = np.full(n, -1)
    sector = np.full(n, -1)
    w_after = np.full(n, np.nan)
    edges_all, curves_all, per_sector_all, sectors_all = [], [], [], []
    for pi, p in enumerate(result.periods):
        in_p = (ts >= p.start_utc) & ((ts < p.end_utc) if p.end_utc is not None else True)
        first = in_p & (period < 0)        # the tilt step takes the first period holding a slot
        period[first] = pi
        cand = in_p & candidate
        if p.harmonics is not None and not p.sectors:
            sector[first & np.isfinite(wd)] = 0
            reason[cand & (p.harmonics.get("unresolved_reason") is not None)] = "unresolved_sector"
            edges_all.append([])
            curves_all.append([])
            per_sector_all.append([("all directions", int(cand.sum()),
                                    int((in_p & ~cand).sum()))])
            sectors_all.append([])
            continue
        idx = np.flatnonzero(in_p)
        if len(p.sectors) > 1:
            sec = np.array([p.sector_index(x, cfg) if np.isfinite(x) else -1
                            for x in wd[idx]], dtype=int)
        else:
            sec = np.zeros(idx.size, int)
        sector[idx[period[idx] == pi]] = sec[period[idx] == pi]
        edges_all.append(_period_edges(p, cfg))
        curves, counts, rows = [], [], []
        u_med = float(np.median(speed[cand])) if cand.any() else float("nan")
        phase = _phase(wd[cand], u[cand], v[cand])
        for s in p.sectors:
            mine = idx[(sec == s.sector) & candidate[idx]]
            here = idx[sec == s.sector]
            fitted = 0
            resid_mean = float("nan")
            if s.fit is not None and mine.size:
                fit, kept = plane_fit_kept(u[mine], v[mine], w[mine], cfg)
                reason[mine[~kept]] = "trimmed"
                fitted = int(kept.sum())
                after = w[here] - (fit.b0 + fit.b1 * u[here] + fit.b2 * v[here])
                own = period[here] == pi
                w_after[here[own]] = after[own]
                resid_mean = float(np.mean(w[mine[kept]] - (fit.b0 + fit.b1 * u[mine[kept]]
                                                            + fit.b2 * v[mine[kept]])))
                curve = _plane_curve(s, fit, edges_all[-1], len(p.sectors), cfg, u_med, phase)
                if curve is not None:
                    curves.append(curve)
            elif mine.size:
                reason[mine] = "unresolved_sector"
            label = _sector_label(s, edges_all[-1], len(p.sectors), cfg)
            counts.append((label, fitted, int(here.size) - fitted))
            rows.append({"sector": s.sector, "label": label,
                         "from_deg": _span(s, edges_all[-1], len(p.sectors), cfg)[0],
                         "to_deg": _span(s, edges_all[-1], len(p.sectors), cfg)[1],
                         "fitted": fitted, "left_out": int(here.size) - fitted,
                         "residual_mean_w": resid_mean,
                         "tilt_deg": s.fit.tilt_deg if s.fit else float("nan"),
                         "tilt_azimuth_deg": s.fit.tilt_azimuth_deg if s.fit else float("nan"),
                         "unresolved_reason": s.unresolved_reason})
        curves_all.append(curves)
        per_sector_all.append(counts)
        sectors_all.append(rows)
    slots = {"t": ts, "u": np.asarray(u, float), "v": np.asarray(v, float),
             "w": np.asarray(w, float), "wd": np.asarray(wd, float), "speed": speed,
             "period": period, "sector": sector, "w_after": w_after, "reason": reason}
    return {"slots": slots, "edges": edges_all, "curves": curves_all,
            "per_sector": per_sector_all, "sectors": sectors_all}


def _period_edges(p, cfg) -> list[float]:
    if p.edges is not None:
        return [float(e) for e in p.edges] if len(p.edges) > 1 else []
    n = max(1, int(cfg.n_sectors))
    if n == 1:
        return []
    return [float((cfg.sector_offset_deg + k * cfg.sector_width()) % 360.0) for k in range(n)]


def _span(s, edges, n_sectors, cfg) -> tuple[float, float]:
    if s.from_deg is not None and s.to_deg is not None:
        return float(s.from_deg), float(s.to_deg)
    if n_sectors <= 1 or not edges:
        return 0.0, 360.0
    return edges[s.sector], edges[(s.sector + 1) % len(edges)]


def _sector_label(s, edges, n_sectors, cfg) -> str:
    a, b = _span(s, edges, n_sectors, cfg)
    return "all directions" if (a, b) == (0.0, 360.0) else f"{a:.0f}-{b:.0f}"


def _phase(wd, u, v) -> tuple[float, float] | None:
    """How a wind direction maps to the sonic's u, v: ``atan2(v, u) =
    sign * wd + c`` (degrees). The sign and c are the ones the slots agree
    on best (the larger mean resultant length); None with no slots."""
    ok = np.isfinite(wd) & np.isfinite(u) & np.isfinite(v)
    if not ok.any():
        return None
    phi = np.degrees(np.arctan2(v[ok], u[ok]))
    best = None
    for sign in (-1.0, 1.0):
        c = np.radians(phi - sign * wd[ok])
        r = np.hypot(np.mean(np.cos(c)), np.mean(np.sin(c)))
        if best is None or r > best[0]:
            best = (r, sign, float(np.degrees(np.arctan2(np.mean(np.sin(c)),
                                                         np.mean(np.cos(c))))))
    return best[1], best[2]


def _plane_curve(s, fit, edges, n_sectors, cfg, u_med, phase):
    """The plane's w across the sector at the period's median wind speed."""
    if phase is None or not math.isfinite(u_med):
        return None
    a, b = _span(s, edges, n_sectors, cfg)
    width = (b - a) % 360.0 or 360.0
    wd = (a + np.linspace(0.0, width, 61)) % 360.0
    phi = np.radians(phase[0] * wd + phase[1])
    return wd, fit.b0 + u_med * (fit.b1 * np.cos(phi) + fit.b2 * np.sin(phi))


# -- time lag -------------------------------------------------------------

def timelag(loaded: Loaded, settings: Mapping | None) -> TimelagFit:
    """The time-lag assessment for these settings (the ``raw.compensate_timelag
    .optimized.*`` keys), and the per-slot lags the page draws
    (:class:`TimelagFit`). The statistics are ``fluxit assess timelag``'s: the
    same configuration builder, the same view of the stored reduction
    (``timelag_io.lag_view``), the same open-path analysers and metadata
    splits, the same pure function. Stored products only: the loaded summary
    and, with a reach, the stored cross-correlations, read once and kept on
    ``loaded`` so that turning a knob does not read them again."""
    from fluxit.run import _site_utc_offset_s, _timelag_splits
    from fluxit.slot_metadata import record_views
    from fluxit.steps.flux.timelag_assessment import (
        as_dict,
        summary_epochs,
        timelag_assessment,
        timelag_columns,
    )
    from fluxit.steps.flux.timelag_io import (
        build_timelag_config,
        lag_view,
        open_path_instruments,
        stored_lag_ccf,
    )

    t0 = time.perf_counter()
    columns = timelag_columns(loaded.summary)
    if not columns:
        raise ValueError("The reduction summary carries no per-slot timelags: it predates "
                         "recipe version 7. Run 'fluxit reduce' to bring it up to date.")
    cfg = _cfg(loaded, settings)
    _check_reduction(loaded, cfg)
    tl_cfg = build_timelag_config(cfg)
    reduction_dir = loaded.store.reduction_dir_for(loaded.slot_seconds)
    ccf = None
    if tl_cfg.reach_s is not None:
        if "timelag_ccf" not in loaded.cache:
            loaded.cache["timelag_ccf"] = stored_lag_ccf(reduction_dir, columns)
        ccf = loaded.cache["timelag_ccf"]
    open_paths = (loaded.cache["timelag"][1] if "timelag" in loaded.cache
                  else frozenset().union(
                      *(open_path_instruments(v) for v in record_views(loaded.metadata))))
    # A gas's lags are its first looks (recipe v34, v39 for every gas), as
    # the reduction's own windows are derived from; with a reach, the peaks
    # beyond it are sought again in the stored cross-correlations.
    summary = lag_view(loaded.summary, tl_cfg, reduction_dir, ccf=ccf, open_paths=open_paths)
    if "timelag" not in loaded.cache:
        epochs = summary_epochs(summary)
        loaded.cache["timelag"] = (epochs, open_paths,
                                   _timelag_splits(loaded.metadata, summary))
    epochs, open_paths, splits = loaded.cache["timelag"]
    key = ("utc_offset_timelag", str(cfg.get("time.input_timezone") or ""))
    if key not in loaded.cache:
        loaded.cache[key] = _site_utc_offset_s(cfg, loaded.metadata, epochs)
    result = timelag_assessment(summary, tl_cfg, open_paths, splits=splits,
                                utc_offset_s=loaded.cache[key])
    fit = TimelagFit(columns=columns, slots=_timelag_slots(summary, epochs, columns, tl_cfg),
                     assessment=as_dict(result), result=result, reduction=loaded.reduction,
                     settings={str(k): str(v) for k, v in (settings or {}).items()})
    fit.seconds = time.perf_counter() - t0
    loaded.timings["timelag"] = fit.seconds
    loaded.last[TIMELAG] = fit
    return fit


def _timelag_slots(summary, epochs, columns, tl_cfg) -> dict[str, dict[str, np.ndarray]]:
    """Per gas column each slot's lag in the fit's view of the reduction
    (``timelag_io.lag_view``) and whether the statistics took it: the slots
    that vote (``timelag_assessment.votes``, the statistics' own selection)
    inside ``start``/``end``."""
    from fluxit.steps.flux.timelag_assessment import (
        COL_ACTUAL,
        COL_METHOD,
        dry_air_density,
        votes,
    )

    density = dry_air_density(summary)
    inside = np.ones(len(summary), dtype=bool)
    if tl_cfg.start or tl_cfg.end:
        ts = pd.to_datetime(summary["timestamp"])
        if tl_cfg.start:
            inside &= (ts >= pd.Timestamp(tl_cfg.start)).to_numpy()
        if tl_cfg.end:
            inside &= (ts < pd.Timestamp(tl_cfg.end)).to_numpy()
    rh = pd.to_numeric(summary["rh"], errors="coerce").to_numpy(dtype=float) \
        if "rh" in summary.columns else np.full(len(summary), np.nan)
    out = {}
    for col in columns:
        lag = pd.to_numeric(summary[COL_ACTUAL + col], errors="coerce").to_numpy(dtype=float)
        method = (summary[COL_METHOD + col].astype(str).str.lower().to_numpy()
                  if COL_METHOD + col in summary.columns else np.full(len(summary), ""))
        used = inside & votes(summary, col, tl_cfg, density)
        out[col] = {"t": np.asarray(epochs, dtype=np.int64), "lag": lag, "rh": rh,
                    "method": method, "used": used}
    return out


# -- the wind-direction step's sectors ------------------------------------

#: The wind-direction step's sectors: twelve of 30 degrees, clockwise from
#: north, as fluxit's former UI drew them (fluxit-139).
N_WIND_SECTORS = 12
WIND_SECTOR_WIDTH = 360.0 / N_WIND_SECTORS

#: Why a sector is suggested, in words: its median sigma_w lies above or
#: below the fences of the sector medians, or its median wind speed below.
SECTOR_REASONS = {"sigma_w_high": "σw high", "sigma_w_low": "σw low",
                  "speed_low": "wind slow"}


@dataclass
class SectorStatistic:
    """One half-hourly statistic per wind sector (``wind_sectors``).

    - ``counts``: the half-hours in each sector with a direction and a
      finite value;
    - ``minimum``: the fewest a sector needs to have a median,
      max(3, ceil(median of the occupied sectors' counts / 10));
    - ``medians``: each sector's median, NaN in one holding fewer;
    - ``q1``, ``q3``, ``low_fence``, ``high_fence``: the quartiles of the
      sector medians and Q1 - 1.5 IQR, Q3 + 1.5 IQR (NaN with fewer than
      three sectors holding a median);
    - ``low``, ``high``: the sectors whose median lies below the low fence
      or above the high one.
    """

    counts: np.ndarray
    minimum: int
    medians: np.ndarray
    q1: float
    q3: float
    low_fence: float
    high_fence: float
    low: np.ndarray
    high: np.ndarray


@dataclass
class WindSectors:
    """``wind_sectors``' and ``sector_statistics``' result.

    - ``edges``: the sectors' boundaries, degrees from north (one more than
      the sectors: 13 for the default 12);
    - ``n``: the half-hours with a finite wind direction;
    - ``speed``, ``sigma_w``: the median wind speed and the median
      standard deviation of the vertical wind (m/s) per sector, with their
      counts (:class:`SectorStatistic`);
    - ``reasons``: per sector the reasons it is suggested, as
      ``SECTOR_REASONS`` keys ([] for none);
    - ``suggested``: the sectors suggested for exclusion, adjacent ones
      joined (across north too), as ``(start, end, why)``: degrees, ``end``
      below ``start`` for a range that crosses north, and the reasons in
      words (``SECTOR_REASONS``), comma-separated, each once;
    - ``sigma_w_column``: the store column whose standard deviation was
      read ("" for arrays); ``slot_seconds``: the reduction's period (0 for
      arrays);
    - ``declination``: D, degrees east of geographic north (``[Site]
      magnetic_offset``; geographic = magnetic + D), 0 where none is given;
    - ``suggested_magnetic``: ``suggested`` turned to magnetic north
      (:func:`ranges_in_magnetic`), what ``raw.filter_wind_direction.ranges``
      takes.

    The edges, the statistics and ``suggested`` are in geographic north,
    the north of the summary's ``wind_direction`` (WD), which the rose is
    drawn in (Grey, 24 Nov: "the rose uses geographic north, always").
    """

    edges: np.ndarray
    n: int
    speed: SectorStatistic
    sigma_w: SectorStatistic
    reasons: list[list[str]]
    suggested: list[tuple[float, float, str]]
    sigma_w_column: str = ""
    slot_seconds: int = 0
    declination: float = 0.0
    suggested_magnetic: list[tuple[float, float, str]] = field(default_factory=list)


def _sector_statistic(index: np.ndarray, values: np.ndarray,
                      n_sectors: int = N_WIND_SECTORS) -> SectorStatistic:
    """One statistic's sector counts, medians and fences; ``index`` is each
    half-hour's sector (-1 without a direction), of ``n_sectors``."""
    keep = (index >= 0) & np.isfinite(values)
    counts = np.bincount(index[keep], minlength=n_sectors)
    occupied = counts[counts > 0]
    minimum = max(3, math.ceil(float(np.median(occupied)) / 10.0)) if len(occupied) else 3
    medians = np.full(n_sectors, np.nan)
    for i in range(n_sectors):
        if counts[i] >= minimum:
            medians[i] = float(np.median(values[keep & (index == i)]))
    low = np.zeros(n_sectors, bool)
    high = np.zeros(n_sectors, bool)
    q1 = q3 = lo = hi = math.nan
    held = medians[np.isfinite(medians)]
    if len(held) >= 3:
        q1, q3 = (float(q) for q in np.percentile(held, [25, 75]))
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        with np.errstate(invalid="ignore"):
            low = np.isfinite(medians) & (medians < lo)
            high = np.isfinite(medians) & (medians > hi)
    return SectorStatistic(counts=counts, minimum=minimum, medians=medians, q1=q1,
                           q3=q3, low_fence=lo, high_fence=hi, low=low, high=high)


def _joined(*texts: str) -> str:
    return ", ".join(dict.fromkeys(w for t in texts for w in t.split(", ") if w))


def _turned(ranges, by: float) -> list[tuple]:
    """Each ``(start, end, ...)`` of ``ranges`` turned clockwise by ``by``
    degrees, folded to [0, 360): ``end`` below ``start`` for a range that
    then crosses north, an end on north kept as 360 (as ``suggested`` gives
    it), a whole circle left whole. Whatever follows ``end`` is kept."""
    out = []
    for start, end, *rest in ranges:
        start, end = float(start), float(end)
        if end - start >= 360.0:
            out.append((0.0, 360.0, *rest))
            continue
        lo = float(np.mod(start + by, 360.0))
        hi = float(np.mod(end + by, 360.0))
        lo = 0.0 if lo >= 360.0 else lo
        hi = 360.0 if hi == 0.0 or hi >= 360.0 else hi
        out.append((lo, hi, *rest))
    return out


def ranges_in_geographic(ranges, declination: float) -> list[tuple]:
    """Ranges of wind direction typed against magnetic north, as
    ``raw.filter_wind_direction.ranges`` and the planar-fit sectors take
    them, turned to geographic north to be drawn on the rose and counted
    against WD: each ``(start, end, ...)`` plus the declination
    (:attr:`WindSectors.declination`). The filter still applies them
    against magnetic north; this moves only where they are drawn."""
    return _turned(ranges, float(declination))


def ranges_in_magnetic(ranges, declination: float) -> list[tuple]:
    """Ranges in geographic north (the rose's, :attr:`WindSectors.suggested`)
    turned to magnetic north, what ``raw.filter_wind_direction.ranges``
    takes: each ``(start, end, ...)`` less the declination."""
    return _turned(ranges, -float(declination))


def sector_statistics(direction, speed, sigma_w,
                      n_sectors: int = N_WIND_SECTORS, *,
                      declination: float = 0.0) -> WindSectors:
    """The wind-direction step's sector statistics from per-half-hour
    arrays: wind direction (degrees from geographic north; WD, the
    summary's ``wind_direction``), wind speed and sigma_w
    (m/s), each one value per half-hour, over ``n_sectors`` equal sectors
    starting at north (12 of 30 degrees unless told otherwise; any count of
    at least one, whether or not it divides 360 — sector ``i`` holds the
    directions from ``edges[i]`` up to, not including, ``edges[i + 1]``).

    Advisory only: it suggests sectors to the user writing the step's
    ``ranges`` and reaches no run. A sector is suggested when its median
    sigma_w lies outside 1.5 IQR of the sector medians (either side: a wake
    or an unusually quiet fetch) or its median wind speed below it (low
    side only: an unusually fast sector is often the prevailing wind), the
    medians counting only in sectors that hold at least ``minimum``
    half-hours (:class:`SectorStatistic`). The rule is fluxit's former UI's
    on sigma_w with a UI's speed test beside it.

    ``declination``, D in degrees east (``[Site] magnetic_offset``), turns
    the suggestion to magnetic north, ``suggested_magnetic``, the north
    the step's ``ranges`` are typed and applied in; 0 leaves them alike.
    """
    direction = np.asarray(direction, dtype=float)
    speed = np.asarray(speed, dtype=float)
    sigma_w = np.asarray(sigma_w, dtype=float)
    if not (len(direction) == len(speed) == len(sigma_w)):
        raise ValueError("direction, speed and sigma_w must hold one value per "
                         f"half-hour each, not {len(direction)}, {len(speed)} and "
                         f"{len(sigma_w)}.")
    if isinstance(n_sectors, bool) or not isinstance(n_sectors, (int, np.integer)) \
            or n_sectors < 1:
        raise ValueError(f"n_sectors must be a whole number of at least 1, not {n_sectors!r}.")
    n_sectors = int(n_sectors)
    width = 360.0 / n_sectors
    edges = np.linspace(0.0, 360.0, n_sectors + 1)
    found = np.isfinite(direction)
    index = np.full(len(direction), -1, dtype=np.int64)
    folded = np.mod(direction[found], 360.0)
    # np.mod returns 360.0 for a direction a hair below 0 (north), and a
    # width that is not exact can put a direction a hair below 360 one past
    # the last sector: the first is sector 0, the second the last sector.
    folded[folded >= 360.0] = 0.0
    index[found] = np.minimum((folded // width).astype(np.int64), n_sectors - 1)
    by_speed = _sector_statistic(index, speed, n_sectors)
    by_sigma = _sector_statistic(index, sigma_w, n_sectors)
    reasons: list[list[str]] = []
    for i in range(n_sectors):
        why = (["sigma_w_high"] if by_sigma.high[i] else
               ["sigma_w_low"] if by_sigma.low[i] else [])
        reasons.append(why + (["speed_low"] if by_speed.low[i] else []))
    suggested: list[tuple[float, float, str]] = []
    for i, why in enumerate(reasons):
        if not why:
            continue
        lo, hi = float(edges[i]), float(edges[i + 1])
        words = ", ".join(SECTOR_REASONS[r] for r in why)
        if suggested and suggested[-1][1] == lo:
            start, _end, before = suggested[-1]
            suggested[-1] = (start, hi, _joined(before, words))
        else:
            suggested.append((lo, hi, words))
    if len(suggested) > 1 and suggested[0][0] == 0.0 and suggested[-1][1] == 360.0:
        start, _end, last = suggested.pop()
        _start, end, first = suggested.pop(0)
        suggested.append((start, end, _joined(last, first)))
    declination = float(declination)
    if not math.isfinite(declination):
        raise ValueError(f"The declination must be a number of degrees, not {declination!r}.")
    return WindSectors(edges=edges,
                       n=int(found.sum()), speed=by_speed, sigma_w=by_sigma,
                       reasons=reasons, suggested=suggested, declination=declination,
                       suggested_magnetic=ranges_in_magnetic(suggested, declination))


def wind_sectors(store_dir, slot_seconds: int = 1800) -> WindSectors:
    """``sector_statistics`` of a store's reduction over ``slot_seconds``
    (the reference reduction, 30 minutes unless told otherwise): the
    summary's ``wind_direction``, ``wind_speed`` and the standard deviation
    of the vertical wind of the sonic the reduction summarises (the first
    sonic, as ``planar_fit`` takes it). Reads three summary columns; no
    spectra, no metadata beyond the sonic's handle and the declination
    (:func:`store_declination`), which gives ``suggested_magnetic``."""
    from fluxit.run import _record_choice, _require_current_onboarding
    from fluxit.slot_metadata import SlotMetadata
    from fluxit.steps.flux.planar_fit_io import first_sonic_handle
    from fluxit.store import Store
    from fluxit.visualization import read_products

    store = Store.open(pathlib.Path(store_dir))
    _require_current_onboarding(store)
    if not (store.reduction_dir_for(slot_seconds) / "summary.parquet").exists():
        raise FileNotFoundError(
            f"The store holds no reduction over {int(slot_seconds) / 60:g} minutes yet: "
            "run 'fluxit reduce' (or 'fluxit run') for a project with that period first.")
    metadata = SlotMetadata.from_store(store)
    handle = _record_choice(metadata, first_sonic_handle, "first sonic")
    w = f"W@{handle}" if handle and f"W@{handle}" in store.manifest.column_schema else ""
    sigma = f"std_{w}" if w else ""
    summary = read_products(pathlib.Path(store_dir), "summary",
                            tuple(c for c in ("wind_direction", "wind_speed", sigma) if c),
                            slot_seconds=int(slot_seconds))

    def column(name):
        if not name or name not in summary:
            return np.full(len(summary), np.nan)
        return pd.to_numeric(summary[name], errors="coerce").to_numpy(float)

    direction = column("wind_direction")
    result = sector_statistics(direction, column("wind_speed"), column(sigma),
                               declination=_summary_declination(summary, direction, metadata))
    result.sigma_w_column = w
    result.slot_seconds = int(slot_seconds)
    return result


def _summary_declination(summary: pd.DataFrame, direction: np.ndarray, metadata) -> float:
    """The declination of a reduction's half-hours: the median of the
    ``[Site] magnetic_offset`` in force at each half-hour with a wind
    direction (one value where the record has one; 0 with no direction)."""
    from fluxit.steps.flux.planar_fit_io import slot_declinations

    found = np.isfinite(direction)
    if not found.any() or "timestamp" not in summary:
        return 0.0
    ts = pd.to_datetime(summary["timestamp"])
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize("UTC")
    ts_utc = ((ts - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
    return float(np.median(slot_declinations(ts_utc, metadata, found)[found]))


def store_declination(store_dir, slot_seconds: int = 1800) -> float:
    """The declination D (degrees east; geographic = magnetic + D) of a
    store's reduction over ``slot_seconds``, as :func:`wind_sectors` gives
    it: what turns the step's magnetic ranges and the planar-fit sectors
    to the rose's geographic north (:func:`ranges_in_geographic`)."""
    from fluxit.run import _require_current_onboarding
    from fluxit.slot_metadata import SlotMetadata
    from fluxit.store import Store
    from fluxit.visualization import read_products

    store = Store.open(pathlib.Path(store_dir))
    _require_current_onboarding(store)
    summary = read_products(pathlib.Path(store_dir), "summary", ("wind_direction",),
                            slot_seconds=int(slot_seconds))
    if summary.empty or "wind_direction" not in summary:
        return 0.0
    direction = pd.to_numeric(summary["wind_direction"], errors="coerce").to_numpy(float)
    return _summary_declination(summary, direction, SlotMetadata.from_store(store))


# -- the reduction a project reads ----------------------------------------

def project_cfg(project, store_dir=None):
    """A project's settings as ``run`` reads them: from a project INI path,
    or from a flat ``section.key`` mapping (typed as ``spectral`` types the
    page's settings)."""
    from fluxit.config import load_project_settings, normalize_cfg
    if isinstance(project, Mapping):
        flat = {str(k): str(v) for k, v in project.items()
                if v is not None and str(v).strip() != ""}
        base = pathlib.Path(store_dir) if store_dir is not None else pathlib.Path.cwd()
        return normalize_cfg(flat, str(base / "project.ini"))
    path = pathlib.Path(project)
    if not path.is_file():
        raise ValueError(f"A project is a project INI or its settings, not {project!r}: "
                         "the averaging period and the reduction's inputs are read "
                         "from it.")
    return normalize_cfg(load_project_settings(str(path)), str(path))


def reduction_status(store_dir, project):
    """Whether the reduction a project reads -- the one over its averaging
    period, ``[time] slot_minutes`` -- exists in the store and is current,
    so the host can say "not computed yet for 60 min" and offer to compute
    it (``fluxit reduce`` or ``fluxit run`` with the project's INI computes
    exactly that period and leaves the others alone).

    ``project`` is the project INI's path or its settings as a flat
    ``section.key`` mapping. Returns a :class:`fluxit.reduce.ReductionStatus`:
    ``slot_seconds``, ``exists``, ``current``, ``stale`` and ``total`` slot
    counts, and ``reason`` in words ("" when current). Changes nothing.
    Raises as :func:`load` does for a store onboarded by an older recipe."""
    from fluxit.reduce import reduction_status as _status
    from fluxit.run import _require_current_onboarding
    from fluxit.store import Store

    store = Store.open(pathlib.Path(store_dir))
    _require_current_onboarding(store)
    return _status(store, project_cfg(project, store_dir))


def reuse_status(store_dir, project):
    """Whether the store's cache (``<store>/ec/cache``, where every run of
    the store writes its raw-phase statistics) holds results a run of this
    project can reuse, so the host can say so instead of asking for a folder
    (Grey, 14 Nov; fluxit-122).

    ``project`` is the project INI's path or its settings as a flat
    ``section.key`` mapping; the INI gives the exact answer, since a path in
    the mapping resolves against the store's folder. Returns a
    :class:`fluxit.reuse.ReuseStatus`: ``reusable`` of ``total`` slots (the
    project's period, the slots that hold data), ``enabled`` (whether the
    project's run reads the cache: ``[reuse] enabled``), ``reason`` in
    words when none is reusable ("" otherwise), ``identity`` and
    ``cache_dir``. The count is for ``fluxit run``: where the project's
    reduction is missing or out of date and the raw phase reads an
    assessment the store chooses (the station's default, which the reduce
    fits again), none is counted and the reason says the reduction comes
    first (fluxit-184). Changes nothing. Raises as :func:`load` does for a store
    onboarded by an older recipe."""
    from fluxit.run import _require_current_onboarding
    from fluxit.run import reuse_status as _status
    from fluxit.store import Store

    store = Store.open(pathlib.Path(store_dir))
    _require_current_onboarding(store)
    cfg = project_cfg(project, store_dir)
    if not isinstance(project, Mapping):
        # As ``run`` has it: the settings an object a run fitted is found
        # by are the INI's own (``run._assess_settings``; fluxit-181).
        cfg["__ini_path__"] = str(pathlib.Path(project).resolve())
    return _status(cfg, store_dir)


# -- save -----------------------------------------------------------------

#: The kinds a saved assessment may hold: the three this module fits, and
#: the changes assessment ``fluxit assess changes`` writes beside them.
CHANGES = "changes"
SAVED_KINDS = (*KINDS, CHANGES)


@dataclass
class Saved:
    """One kind of a saved assessment, as ``load_saved`` reads it:
    ``document`` is the file as written (the fit's JSON), ``settings`` the
    flat ``section.key`` strings it was made with (the page's knobs: pass
    them to ``spectral``/``planar_fit``/``timelag`` to redraw it), ``made``
    when (UTC, ISO 8601), ``reduction`` the reduction signature it read and
    ``current`` whether that is the one the store holds for the period now
    (a run uses a stale one as it is: a saved assessment is never refitted).
    ``made_by`` says how it was made (``onboarding``, ``run``, ``user``)
    and ``run`` which run made it."""

    name: str
    slot_seconds: int
    kind: str
    path: pathlib.Path
    document: dict
    settings: dict[str, str]
    made: str
    reduction: dict | None
    current: bool
    made_by: str = ""
    run: str | None = None


def save(loaded: Loaded, name, kind: str, result=None) -> pathlib.Path:
    """Keep a fit as a new saved assessment of the station, the user's,
    named ``name``, at the loaded period:
    ``<store>/ec/assessment/<seconds>/<name key>/spectral_assessment.json``
    (and ``ensemble_spectra.parquet`` beside it),
    ``planar_fit_assessment.json`` or ``timelag_assessment.json``, and in
    the folder's ``assessment.json`` the name, that the user made it, the
    settings the fit was made with, the reduction it read and when. A
    pipeline uses it by naming it (``...in_situ.assessment``,
    ``...planar_fit.assessment``, ``...optimized.assessment``). ``result``
    is a fit this module made; anything else (the host's own view of one)
    stands for the last fit of that kind on ``loaded``.

    A saved assessment is never written over (fluxit-170): a name that
    already holds this kind is refused, and so are ``default``
    (onboarding's) and names beginning ``run-`` (what runs fit). Returns
    the file written."""
    from fluxit.store import (
        DEFAULT_ASSESSMENT_NAME,
        MADE_BY_USER,
        RUN_ASSESSMENT_PREFIX,
        assessment_key,
    )

    shown = str(name or "").strip()
    if shown and (assessment_key(shown) == DEFAULT_ASSESSMENT_NAME
                  or shown.startswith(RUN_ASSESSMENT_PREFIX)):
        raise ValueError(f"The name {shown!r} is kept for what onboarding ('default') and runs "
                         f"('{RUN_ASSESSMENT_PREFIX}...') make; save under a name of your own.")
    if kind in KINDS and shown and loaded.store.assessment_file(
            loaded.slot_seconds, shown, kind).exists():
        raise ValueError(f"The station already holds a {kind} assessment named {shown!r} for "
                         f"{loaded.slot_seconds / 60:g} minutes; a saved assessment is never "
                         "written over: save under another name.")
    return _save(loaded, name, kind, result, made_by=MADE_BY_USER)


def _save(loaded: Loaded, name, kind: str, result, *, made_by: str) -> pathlib.Path:
    """:func:`save` without its guards, for onboarding's reduce, which
    writes the station's ``default`` (``made_by`` ``onboarding``) and
    refits it when the reduction changes."""
    from fluxit.steps.flux.planar_fit_io import write_planar_fit
    from fluxit.steps.flux.spectral_assessment_io import (
        write_assessment,
        write_ensemble_spectra,
    )
    from fluxit.steps.flux.timelag_io import write_timelag
    from fluxit.store import claim_assessment_name, record_assessment

    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    if not str(name or "").strip():
        raise ValueError("An assessment is saved under a name; give one.")
    wanted = {SPECTRAL: SpectralFit, PLANAR_FIT: PlanarFit, TIMELAG: TimelagFit}[kind]
    if not isinstance(result, wanted):
        result = loaded.last.get(kind)
        if result is None:
            raise ValueError(f"No {kind} fit has been made on this store to save.")
    path = loaded.store.assessment_file(loaded.slot_seconds, name, kind)
    claim_assessment_name(path.parent, name)
    reduction = loaded.reduction or None
    if kind == SPECTRAL:
        write_assessment(result.assessment, path, reduction=reduction)
        if result.ensemble_rows:
            write_ensemble_spectra(result.ensemble_rows, path.parent)
    elif kind == TIMELAG:
        write_timelag(result.result, path, reduction=reduction)
    else:
        write_planar_fit(result.result, path, reduction=reduction)
    settings = {**result.settings, "time.slot_minutes": f"{loaded.slot_seconds / 60:g}"}
    record_assessment(path.parent, name, loaded.slot_seconds, kind,
                      settings=settings, reduction=reduction, made_by=made_by)
    return path


def _open_store(store_dir):
    from fluxit.store import Store
    return Store.open(pathlib.Path(store_dir))


def list(store_dir, slot_seconds: int | None = None):  # the host's word (fluxit-124)
    """The station's saved assessments, every averaging period or one:
    a list of :class:`fluxit.store.SavedAssessment` -- ``name``,
    ``slot_seconds``, ``kinds`` (per kind ``file``, ``made``, ``settings``,
    ``reduction``, ``current``), ``made`` (the latest kind's) and
    ``current`` (every kind made on the reduction the store holds for the
    period now; a run uses a stale one as it is), ``made_by`` (how it was
    made: ``onboarding`` for ``default``, ``run`` for what a run fitted,
    ``user`` for a name of the user's) and ``run`` (the run that made it).
    Sorted by period, then name. Changes nothing."""
    from fluxit.store import saved_assessments
    return saved_assessments(_open_store(store_dir), slot_seconds)


def _find(store, slot_seconds: int, name):
    from fluxit.store import read_assessment_record
    folder = store.named_assessment_dir(slot_seconds, name)
    held = read_assessment_record(folder).get("name")
    if not folder.is_dir() or (held is not None and str(held) != str(name).strip()):
        raise FileNotFoundError(
            f"The store holds no assessment named {str(name)!r} for "
            f"{int(slot_seconds) / 60:g} minutes.")
    return folder


def load_saved(store_dir, slot_seconds: int, name, kind: str) -> Saved:
    """One kind of a saved assessment (:class:`Saved`): the file as written
    and what made it. ``kind`` is one of :data:`SAVED_KINDS`. Raises
    ``FileNotFoundError`` in words when the store holds none."""
    if kind not in SAVED_KINDS:
        raise ValueError(f"kind must be one of {SAVED_KINDS}, not {kind!r}")
    store = _open_store(store_dir)
    _find(store, slot_seconds, name)
    path = store.assessment_file(slot_seconds, name, kind)
    found = next((s for s in list(store_dir, slot_seconds) if s.folder == path.parent), None)
    return _saved_of(found, kind, path, str(name).strip(), int(slot_seconds))


def refusal(store_dir, slot_seconds: int, name, project) -> str | None:
    """Why a pipeline cannot use the station's saved spectral assessment
    ``name``, in the words its run would stop with; None when it can.

    A cospectral (``csa``) fit is refused unless the pipeline's time-lag
    setup -- method, nominal lags, inherited lags and, for an optimized
    method, the time-lag assessment it reads -- is the one it was fitted
    under; a power-spectral (``psa``) fit goes with any (fluxit-170).
    ``project`` is the pipeline's INI or its flat ``section.key`` settings
    (:func:`project_cfg`). The time-lag assessment is the one the pipeline
    names, else the station's ``default``: a run that fits its own time
    lag compares against that instead. Raises ``FileNotFoundError`` in
    words when the station holds no such spectral assessment."""
    from fluxit.steps.flux.timelag_io import cospectral_refusal
    saved = load_saved(store_dir, slot_seconds, name, SPECTRAL)
    cfg = project_cfg(project, store_dir)
    cfg["_store_root"] = str(store_dir)
    cfg["time.slot_minutes"] = f"{int(slot_seconds) / 60:g}"
    return cospectral_refusal(saved.document.get("config") or {}, cfg,
                              f"The spectral assessment {saved.name!r} "
                              f"({int(slot_seconds) / 60:g} min)")


def _saved_of(found, kind: str, path: pathlib.Path, name: str, slot_seconds: int) -> Saved:
    """One kind of a listed assessment (``found``) as :class:`Saved`."""
    import json

    entry = found.kinds.get(kind) if found is not None else None
    if entry is None:
        raise FileNotFoundError(
            f"The assessment {name!r} for {slot_seconds / 60:g} minutes holds "
            f"no {kind} assessment.")
    return Saved(name=name, slot_seconds=slot_seconds, kind=kind,
                 path=path, document=json.loads(path.read_text(encoding="utf-8")),
                 settings=entry["settings"], made=entry["made"],
                 reduction=entry["reduction"], current=entry["current"],
                 made_by=found.made_by, run=found.run)


def _users_own(folder: pathlib.Path, name, action: str) -> None:
    """Refuse ``action`` on a saved assessment the user did not make:
    onboarding's ``default`` and what runs fitted stay as they were made."""
    from fluxit.store import MADE_BY_USER, _made_words, read_assessment_record
    made_by = read_assessment_record(folder).get("made_by")
    if made_by != MADE_BY_USER:
        raise ValueError(f"The assessment {str(name).strip()!r} was made "
                         f"{_made_words(made_by) if made_by else 'without saying by whom'}; "
                         f"only an assessment the user saved can be {action}.")


def rename(store_dir, slot_seconds: int, name, new_name) -> pathlib.Path:
    """Rename a saved assessment (every kind it holds). A pipeline that
    names the old name does not follow: its INI still says the old one.
    Refuses a new name the period already holds, one kept for onboarding or
    runs (``default``, ``run-...``), and an assessment the user did not
    save. Returns the new folder."""
    import json

    from fluxit.store import (
        ASSESSMENT_RECORD_FILENAME,
        DEFAULT_ASSESSMENT_NAME,
        RUN_ASSESSMENT_PREFIX,
        assessment_key,
        read_assessment_record,
    )
    if not str(new_name or "").strip():
        raise ValueError("An assessment is renamed to a name; give one.")
    if (assessment_key(new_name) == DEFAULT_ASSESSMENT_NAME
            or str(new_name).strip().startswith(RUN_ASSESSMENT_PREFIX)):
        raise ValueError(f"The name {str(new_name).strip()!r} is kept for what onboarding "
                         f"('default') and runs ('{RUN_ASSESSMENT_PREFIX}...') make.")
    store = _open_store(store_dir)
    folder = _find(store, slot_seconds, name)
    _users_own(folder, name, "renamed")
    target = store.named_assessment_dir(slot_seconds, new_name)
    if target.exists() and target != folder:
        raise ValueError(f"The store already holds an assessment named "
                         f"{read_assessment_record(target).get('name') or target.name!r} "
                         f"for {int(slot_seconds) / 60:g} minutes.")
    if target != folder:
        folder.rename(target)
    doc = read_assessment_record(target)
    doc["name"] = str(new_name).strip()
    doc["slot_seconds"] = int(slot_seconds)
    atomic.write_text(target / ASSESSMENT_RECORD_FILENAME, json.dumps(doc, indent=2))
    return target


def _deletable(folder: pathlib.Path, name) -> None:
    """Refuse to delete what neither the user saved nor a run fitted:
    onboarding's ``default``, which the next onboarding remakes, and an
    object whose record does not say who made it."""
    from fluxit.store import (
        MADE_BY_RUN,
        MADE_BY_USER,
        _made_words,
        read_assessment_record,
    )
    made_by = read_assessment_record(folder).get("made_by")
    if made_by not in (MADE_BY_USER, MADE_BY_RUN):
        raise ValueError(f"The assessment {str(name).strip()!r} was made "
                         f"{_made_words(made_by) if made_by else 'without saying by whom'}; "
                         "only one the user saved or a run fitted can be deleted.")


def delete(store_dir, slot_seconds: int, name, kind: str | None = None) -> None:
    """Delete a saved assessment, or one kind of it (``kind``; the spectral
    one takes its ensemble spectra along). The user's action, from a UI,
    on what the user saved or a run fitted (fluxit-178); onboarding's
    ``default`` is refused, and a run never deletes one. The copies a run
    kept beside its output (``<output>.objects/``) are not the store's and
    stay: the run's objects still load from them (:func:`load_run`). A
    pipeline that names a deleted one then stops and says so; a run that
    named none fits its own again."""
    import json
    import shutil

    from fluxit.store import (
        ASSESSMENT_FILES,
        ASSESSMENT_RECORD_FILENAME,
        read_assessment_record,
    )
    store = _open_store(store_dir)
    folder = _find(store, slot_seconds, name)
    _deletable(folder, name)
    if kind is None:
        shutil.rmtree(folder)
        return
    if kind not in SAVED_KINDS:
        raise ValueError(f"kind must be one of {SAVED_KINDS}, not {kind!r}")
    store.assessment_file(slot_seconds, name, kind).unlink(missing_ok=True)
    if kind == SPECTRAL:
        (folder / "ensemble_spectra.parquet").unlink(missing_ok=True)
    if not any((folder / f).is_file() for f in ASSESSMENT_FILES.values()):
        shutil.rmtree(folder)
        return
    doc = read_assessment_record(folder)
    (doc.get("kinds") or {}).pop(kind, None)
    atomic.write_text(folder / ASSESSMENT_RECORD_FILENAME, json.dumps(doc, indent=2))


# -- what a run used (fluxit-170) --------------------------------------------

def run_objects(output) -> dict:
    """What a run's output says of the assessments it used: the record
    ``<output file>.objects/objects.json`` beside it -- ``output`` (the
    file's name), ``run`` (the run's name for what it fitted, None when it
    fitted nothing), ``store_reduction`` and ``objects``, one per kind used:
    ``kind``, ``name``, ``made_by`` (``onboarding``, ``run``, ``user``),
    ``run``, ``slot_seconds``, ``settings``, ``reduction``, ``made``,
    ``source`` (the file the run read) and ``copy`` (the copy's path in the
    folder). ``output`` is the run's output file. Raises
    ``FileNotFoundError`` in words when the run kept none."""
    from fluxit.store import read_run_objects
    return read_run_objects(output)


def list_run(output):
    """The copies a run kept of the assessments it used, as :func:`list`
    gives a station's (:class:`fluxit.store.SavedAssessment`, ``folder`` in
    the run's ``.objects`` folder); ``current`` is against the reduction
    the store held for the run. ``output`` is the run's output file."""
    from fluxit.store import run_saved_assessments
    return run_saved_assessments(output)


def load_run(output, kind: str) -> Saved:
    """The copy a run kept of the assessment of ``kind`` it used, as
    :func:`load_saved` reads a station's (:class:`Saved`; ``path`` is the
    copy). A run uses one assessment per kind. Raises ``FileNotFoundError``
    in words when it used none of that kind."""
    from fluxit.store import run_objects_dir
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    entry = next((o for o in run_objects(output).get("objects") or []
                  if o.get("kind") == kind), None)
    if entry is None:
        raise FileNotFoundError(f"The run whose output is {pathlib.Path(str(output)).name!r} "
                                f"used no {kind} assessment.")
    path = run_objects_dir(output) / entry["copy"]
    found = next((s for s in list_run(output) if s.folder == path.parent), None)
    return _saved_of(found, kind, path, str(entry["name"]), int(entry["slot_seconds"]))
