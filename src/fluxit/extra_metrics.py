"""The extra output columns (fluxit-216; always written since fluxit-226).

A run puts keys in a slot's result that the output schema
(``run._output_schema_for_view``) does not carry: this module lists them.
Every key it lists is written, under every output profile, whenever the run
has it -- that is, whenever some written row carries a value for it: the
writer keeps each row's values of them (``writer.OrderedWriter._keep_extras``)
and appends them as columns, after the schema's, when it closes
(``OrderedWriter.extra_columns``). Nothing is asked for: the setting that once
chose among them is gone. :func:`as_json` gives the table as JSON, with what
each column is, its unit and where it comes from.

Each entry's ``key`` is a template. Its placeholders: ``<VARIABLE>`` a
column's variable (``PA``, ``T_CELL``; a gas under its short name, ``CO2``);
``<INSTRUMENT>`` an instrument's handle (``A``); ``<NAME>`` either of the
two; ``<GAS>`` a gas (``CO2``, ``H2O``, ``CH4``); ``<COLUMN>`` a column's
internal name without its handle (``U``, ``CO2_MIXING_RATIO``); ``<TERM>`` a
storage term (``SH``, ``SC``, ``SH2O`` ...); ``<FLUX>`` a flux's name
(``FC``, ``FH2O``, ``H``, ``TAU``). ``unit`` is the unit the number is
WRITTEN in, after the writer's scaling (``units._scale_metrics_for_output``):
a key the variable taxonomy does not type is written as computed, and
counts are never scaled.

Not written (:data:`NOT_OFFERED`), though a run's result carries them:

- The steps' bookkeeping (``md_to_mf_converted``, ``mf_to_mr_converted``,
  ``md_closed_path_unconverted``, ``drift_correction``,
  ``drift_correction_skipped``): lists of the columns a step touched, not
  per-slot numbers.

``tests/test_extra_metrics.py`` runs the engine and holds every key the
writer scales outside the schema to one of the two lists.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from functools import cache
from typing import Any


@dataclass(frozen=True)
class ExtraMetric:
    """One family of extra output columns."""

    key: str
    meaning: str
    unit: str
    produced_by: str
    when: str = ""


#: Under FLUXNET these are schema columns already; under SI and Human they
#: are extra columns.
_NON_FLUXNET = "under SI or Human (under FLUXNET a schema column)"
_STORAGE = ("the slot and the one before it computed a flux; " + _NON_FLUXNET)
_RANDUNC = ("flux_computation.random_uncertainty is on, under SI or Human (FLUXNET "
            "writes <FLUX>_RANDUNC_HF from it instead)")

EXTRA_METRICS: tuple[ExtraMetric, ...] = (
    # ── Screening counts ──
    ExtraMetric(
        "<NAME>_DIAG_NREX",
        "Records the instrument's diagnostic flag marked bad in the slot, whose data "
        "were left out: per instrument (NAME its handle, e.g. A_DIAG_NREX) and per "
        "column of that instrument (NAME the column's variable, e.g. PA_DIAG_NREX). "
        "The output already carries it for U, V, W, T_SONIC and the gases.",
        "count", "steps.raw.filter_diagnostic_flags._filter_diagnostic_flags_basic",
        "an instrument declares a diagnostic column with a diag_rule (0 in a half hour "
        "it flags nothing; a column no rule screens has no count)"),
    ExtraMetric(
        "<VARIABLE>_ABSLIM_NREX",
        "Samples outside the column's plausibility bounds, set to NaN. The output "
        "carries it for U, V, W, T_SONIC and the gases in its schema; the extra "
        "columns are the ambient (TA, PA, RH) and cell (T_CELL, PRESS_CELL) columns'.",
        "count", "steps.raw.filter_physical_thresholds._filter_physical_thresholds_default",
        "raw.filter_physical_thresholds is on"),
    ExtraMetric(
        "<VARIABLE>_NUM_SPIKES",
        "Spike events the despiker found (a run of consecutive outlying samples is "
        "one event). The output carries it for the sonic and the gases in its "
        "schema; the extra columns are the ambient columns' (TA, PA, RH).",
        "count", "steps.raw.despike_raw_data.despike_vickers97",
        "raw.despike_raw_data = vickers97 or mauder13"),
    ExtraMetric(
        "<VARIABLE>_SPIKE_NREX",
        "Samples the despiker marked as spikes and replaced (set to NaN under "
        "vitale21). A schema column for the sonic and the gases; the extra "
        "columns are the ambient columns'.",
        "count", "steps.raw.despike_raw_data.despike_vickers97",
        "raw.despike_raw_data is on"),
    ExtraMetric(
        "physical_threshold_filtered_cell",
        "Values the plausibility screen's cell pass (the cell columns, ahead of the "
        "drift correction) set to NaN in the slot.",
        "count", "steps.raw.filter_physical_thresholds._filter_physical_thresholds_default",
        "raw.filter_physical_thresholds is on"),
    ExtraMetric(
        "physical_threshold_filtered_total",
        "Values the whole plausibility screen set to NaN in the slot, the cell pass "
        "included.",
        "count", "steps.raw.filter_physical_thresholds._filter_physical_thresholds_default",
        "raw.filter_physical_thresholds is on"),
    # ── Summaries and state ──
    ExtraMetric(
        "<VARIABLE>_MEDIAN",
        "The slot median of an auxiliary or instrumental column (T_CELL, PRESS_CELL, "
        "FLOW_RATE, AGC, SOS ...), the one summary such a column gets.",
        "the column's internal unit: SI where the variable taxonomy types the column "
        "(SOS: m s-1), else the source_units it was logged in (T_CELL in degC)",
        "steps.stats.statistics._statistics_default",
        "the profile logs an auxiliary column"),
    ExtraMetric(
        "RHO_DRY", "Molar density of dry air, P_d / (R T).",
        "mol m-3", "steps.flux.thermodynamics.thermodynamics_driver"),
    ExtraMetric(
        "RHO_WET", "Molar density of moist air, P / (R T).",
        "mol m-3", "steps.flux.thermodynamics.thermodynamics_driver"),
    ExtraMetric(
        "north_offset_effective",
        "The offset applied to the wind direction: the sonic's metadata north_offset "
        "plus its model's adjustment from the instrument registry.",
        "deg", "steps.raw.adjust_anemometer_coordinates.adjust_anemometer_coordinates_driver"),
    # ── Fluxes before corrections ──
    ExtraMetric(
        "H_UNCORR",
        "Sensible heat flux before the spectral and humidity corrections, rho cp "
        "cov(w, Ts).",
        "W m-2", "run._flatten_sa_results", _NON_FLUXNET),
    ExtraMetric(
        "F<GAS>_UNCORR",
        "A gas's flux before the spectral correction and the WPL terms, rho "
        "cov(w, gas), under the flux's name (FC for CO2, FH2O, FCH4 ...).",
        "the flux's unit in the profile: mol m-2 s-1 under SI; under Human umol m-2 "
        "s-1 (FC), mmol m-2 s-1 (FH2O), nmol m-2 s-1 (any other gas)",
        "run._flatten_sa_results", _NON_FLUXNET),
    # ── Storage (single point) ──
    ExtraMetric(
        "SH", "Sensible heat storage below the sonic, from the single-point change "
        "of the air temperature since the previous slot.",
        "W m-2", "storage.fill_storage_columns", _STORAGE),
    ExtraMetric(
        "SLE", "Latent heat storage below the sonic, SH2O M_w lambda.",
        "W m-2", "storage.fill_storage_columns", _STORAGE + "; with H2O"),
    ExtraMetric(
        "SET", "Evapotranspiration storage below the sonic, SH2O M_w / rho_water.",
        "mm h-1", "storage.fill_storage_columns", _STORAGE + "; with H2O"),
    ExtraMetric(
        "<TERM>_SINGLE",
        "A storage term's single-point estimate (SH, SLE, SET, SC, SH2O, S<GAS>); "
        "the term itself equals it while no profile source exists.",
        "as its term", "storage.compute_single_point_storage", _STORAGE),
    ExtraMetric(
        "<TERM>_SOURCE",
        "Where a storage term came from: single_point, or profile.",
        "text", "storage.fill_storage_columns", _STORAGE),
    ExtraMetric(
        "S<GAS>",
        "A gas's storage below the sonic, from the single-point change of its mole "
        "fraction since the previous slot (SC for CO2, SH2O, SCH4 ...).",
        "mol m-2 s-1 under SI; under Human umol m-2 s-1 (SC), mmol m-2 s-1 (SH2O), "
        "nmol m-2 s-1 (any other gas)",
        "storage.fill_storage_columns", _STORAGE),
    # ── Random uncertainty ──
    ExtraMetric(
        "rand_uncer.cov.<FLUX>",
        "Finkelstein and Sims (2001) standard error of the covariance behind the "
        "flux, before it is turned into a flux (<FLUX>_RANDUNC_HF under FLUXNET).",
        "m s-1 times the scalar's internal unit: m2 s-2 (TAU), m s-1 K (H), "
        "m s-1 mol mol-1 (a mixing ratio or mole fraction), m s-1 mol m-3 (a molar "
        "density)",
        "steps.flux.random_uncertainty.random_uncertainty_driver",
        _RANDUNC),
    ExtraMetric(
        "rand_uncer.its.<FLUX>",
        "The integral turbulence scale the standard error used.",
        "s", "steps.flux.random_uncertainty.random_uncertainty_driver",
        _RANDUNC),
    ExtraMetric(
        "rand_uncer.form.<FLUX>",
        "The gas form the covariance was taken in: MR, MF or MD.",
        "text", "steps.flux.random_uncertainty.random_uncertainty_driver",
        _RANDUNC),
    # ── Detrending parameters ──
    ExtraMetric(
        "DETREND_SLOPE_<COLUMN>",
        "The slope of the linear trend removed from the column.",
        "the column's internal unit per sample, under every profile (U: m s-1; "
        "T_SONIC: K; a gas: mol mol-1, or mol m-3 for a molar density)",
        "steps.raw.detrend_raw_data._detrend_linear",
        "raw.detrend_raw_data = linear"),
    ExtraMetric(
        "DETREND_TIME_CONSTANT_<COLUMN>",
        "The running mean's or median's time constant.",
        "s",
        "steps.raw.detrend_raw_data._detrend_running_mean",
        "raw.detrend_raw_data = running_mean or running_median"),
    ExtraMetric(
        "DETREND_ALS_LAM_<COLUMN>",
        "The asymmetric least squares baseline's smoothness penalty.",
        "dimensionless",
        "steps.raw.detrend_raw_data._detrend_als", "raw.detrend_raw_data = als"),
    ExtraMetric(
        "DETREND_ALS_P_<COLUMN>",
        "The asymmetric least squares baseline's asymmetry weight.",
        "dimensionless",
        "steps.raw.detrend_raw_data._detrend_als", "raw.detrend_raw_data = als"),
    # ── Fluxes left out ──
    ExtraMetric(
        "<FLUX>_NO_FLUX_REASON",
        "Why the gas flux is missing from a row that has the wind (FC_NO_FLUX_REASON, "
        "FH2O_NO_FLUX_REASON, FCH4_NO_FLUX_REASON): a closed-path analyser gives the "
        "gas only as a molar density it cannot be made a mixing ratio from; the raw "
        "phase left the gas no data -- missing in the raw data, or excluded by "
        "raw.max_missing_percent after a filter took most of it, named with its share "
        "of records; the WPL correction it needs could not be made; its covariance "
        "with w is not finite; or the flux computation left it not finite.",
        "text", "run._gas_no_flux_reason",
        "a gas flux missing from a row"),
    # ── Metadata echoes (FLUXNET profile) ──
    ExtraMetric(
        "ROUGHNESS_LENGTH", "The metadata's Site.roughness_length.",
        "m", "output_badm.derive_badm",
        "under FLUXNET, where the base metadata does not declare it (else a column)"),
    ExtraMetric(
        "BADM_INST_SA_GILL_ALIGN", "The sonic's wref, the reference of its u axis.",
        "text", "output_badm.derive_badm",
        "under FLUXNET, where the base metadata does not declare it (else a column)"),
    ExtraMetric(
        "BADM_INST_GA_CP_TUBE_LENGTH_GA_<GAS>",
        "The closed-path analyser's inlet tube length (tube_length).",
        "cm", "output_badm.derive_badm",
        "under FLUXNET, a closed path whose base metadata does not declare it "
        "(else a column)"),
    ExtraMetric(
        "BADM_INST_GA_CP_TUBE_IN_DIAM_GA_<GAS>",
        "The closed-path analyser's inlet tube inner diameter (tube_inner_diam).",
        "mm", "output_badm.derive_badm",
        "under FLUXNET, a closed path whose base metadata does not declare it "
        "(else a column)"),
    ExtraMetric(
        "BADM_INST_GA_CP_TUBE_FLOW_RATE_GA_<GAS>",
        "The flow through the closed-path analyser's inlet tube (flow_rate).",
        "L min-1", "output_badm.derive_badm",
        "under FLUXNET, a closed path whose base metadata does not declare it "
        "(else a column)"),
)

#: Keys a run's result carries that are not written (the module docstring
#: says why), as templates like :data:`EXTRA_METRICS`' keys.
NOT_OFFERED: tuple[str, ...] = (
    "md_to_mf_converted",
    "mf_to_mr_converted",
    "md_closed_path_unconverted",
    "drift_correction",
    "drift_correction_skipped",
)

_PLACEHOLDERS = {
    "<VARIABLE>": r"[A-Za-z0-9_]+?",
    "<NAME>": r"[A-Za-z0-9_]+?",
    "<COLUMN>": r"[A-Za-z0-9_]+?",
    "<TERM>": r"[A-Za-z0-9_]+?",
    "<INSTRUMENT>": r"[A-Za-z0-9]+",
    "<GAS>": r"[A-Za-z0-9]+",
    "<FLUX>": r"[A-Za-z0-9]+",
    "<STAT>": r"(?:MIN|MAX|SIGMA|COUNT|MISSING)",
}
_PLACEHOLDER_RE = re.compile("|".join(re.escape(p) for p in _PLACEHOLDERS))


@cache
def _compiled(template: str) -> re.Pattern[str]:
    parts: list[str] = []
    pos = 0
    for m in _PLACEHOLDER_RE.finditer(template):
        parts.append(re.escape(template[pos:m.start()]))
        parts.append(_PLACEHOLDERS[m.group(0)])
        pos = m.end()
    parts.append(re.escape(template[pos:]))
    return re.compile("".join(parts))


def template_matches(template: str, key: str) -> bool:
    """Whether ``key`` is an instance of ``template``."""
    return _compiled(template).fullmatch(key) is not None


def matching(key: str) -> ExtraMetric | None:
    """The entry of :data:`EXTRA_METRICS` whose template ``key`` fits, else None.

    Entries are tried in order, so a literal key (``SH``) is found before a
    template it also fits (``S<GAS>``)."""
    return next((e for e in EXTRA_METRICS if template_matches(e.key, key)), None)


def not_offered(key: str) -> bool:
    """Whether ``key`` is one of the result keys :data:`NOT_OFFERED` lists."""
    return any(template_matches(t, key) for t in NOT_OFFERED)


def as_json() -> list[dict[str, Any]]:
    """:data:`EXTRA_METRICS` as JSON: one dict per entry with ``key``,
    ``meaning``, ``unit``, ``produced_by`` and ``when``."""
    return [asdict(e) for e in EXTRA_METRICS]
