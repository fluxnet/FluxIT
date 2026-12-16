"""The reduction's configuration: a recipe fixed in code, and closed.

The reduction (``reduce.py``) runs the raw pipeline's steps under settings
that do not depend on the user's project, so that its products -- the
per-slot summary, spectra, cospectra and correlations under
``<store>/ec/reduction/<slot seconds>/`` -- are a canonical reference for ``assess`` and do
not drift with a project configuration (DESIGN.md, D3).

Until 2026-10-07 that configuration was the user's project with a list of
keys overridden: the *method* of each step was pinned, its parameters were
not, and every other key a driver read came from the project. Two users
with different time-lag reference variables got different reductions of the
same store, and the fingerprint could not tell them apart.

It is now built the other way round:

* ``REDUCTION_RECIPE`` is every key the reduction's steps read, method and
  parameters alike, with an explicit value. A key ending in ``.*`` pins a
  family of per-variable keys (``raw.filter_physical_thresholds.min.<VAR>``)
  to one value, a more specific pin winning.
* ``REDUCTION_ALLOW`` is the only way a project key crosses: the input and
  store paths, the metadata paths, the runtime settings, and the few
  settings the reduction legitimately resolves from the project -- the slot
  length, the biomet sources, the drift correction's temperature check -- each of which
  is part of every slot's fingerprint when it is off its default.
* ``ReductionCfg`` is the view the steps see. A read of any other key
  raises ``RecipeKeyError`` the first time it happens, so a step that reads a
  key nobody pinned fails in the test suite rather than silently inheriting
  the project's value or a built-in default.
* ``recipe_signature`` hashes the recipe's content into every slot's
  fingerprint, so a changed pin re-reduces whether or not
  ``REDUCTION_RECIPE_VERSION`` was bumped; the version stays for changes in
  the code the dictionary cannot see.

``tests/test_reduction_recipe.py`` holds the cross-checks: every step of the
raw pipeline has its method key here, every key here is one the
configuration reference documents, and the recipe stays out of the project.
"""

from __future__ import annotations

import copy
import hashlib
from typing import Any

from fluxit.config import Cfg, CfgNode, _build_tree
from fluxit.steps.raw.despike_raw_data import VICKERS97_DEFAULTS
from fluxit.steps.raw.filter_physical_thresholds import DEFAULT_THRESHOLDS

#: Every key the reduction reads, with the value it reads. The pins from
#: before the recipe was closed keep the spelling they had as overrides
#: (``"true"`` for the axis adjustment): the drivers parse them, and the
#: products were bit-identical to the reduction before
#: (docs/evidence/2026-10-07-reduction-recipe-isolation.md). The despiker's
#: parameters and the sonic's bounds are the default pipeline's, taken from
#: the drivers' own defaults (fluxit-196). A ``None`` is an explicit value
#: too: no column restriction, no override, no bound.
#: Changing any value is a recipe change -- the hash below re-reduces every
#: store -- and the products stop being comparable with earlier ones.
REDUCTION_RECIPE: dict[str, Any] = {
    # ── The steps the reduction runs, in pipeline order ──
    # (steps/raw/pipeline.py: method keys first, then each step's parameters)
    "raw.derive_sonic_temperature": "auto",
    "raw.convert_gas_mf_to_mr.failure_policy": "fail",   # the step has no switch

    "raw.filter_diagnostic_flags": "basic",
    "raw.filter_diagnostic_flags.failure_policy": "fail",

    "raw.adjust_anemometer_coordinates": "true",

    "raw.filter_physical_thresholds": "default",
    "raw.filter_physical_thresholds.failure_policy": "fail",
    "raw.filter_physical_thresholds.columns": None,     # every eligible column
    # The sonic's bounds are the default pipeline's, taken from the driver's
    # table (fluxit-196, recipe v43; they were U, V ±30, W ±5, T_SONIC
    # 233.15-323.15 K), so the reduction keeps the samples a default run keeps
    # and a change of the table changes the recipe's hash.
    **{f"raw.filter_physical_thresholds.{side}.{base}": DEFAULT_THRESHOLDS[base][i]
       for base in ("U", "V", "W", "T_SONIC")
       for i, side in enumerate(("min", "max"))},
    # Every other column's bounds: none from the recipe. Gas bounds come from
    # species.ini, in every form, so that the recipe screens CH4 or NH3
    # exactly as it screens CO2 (the registry is part of the fingerprint);
    # the ambient columns from the driver's own table; WS -- the joint
    # horizontal-speed screen -- is not set, so U and V are screened one by
    # one by the bounds above. A default run screens every column alike.
    "raw.filter_physical_thresholds.min.*": None,
    "raw.filter_physical_thresholds.max.*": None,

    # Vickers & Mahrt (1997) despiking with the default pipeline's
    # parameters, whatever the project despikes with (fluxit-196, recipe
    # v43): the driver's own defaults (VICKERS97_DEFAULTS), the window a
    # sixth of the project's slot (`time.slot_minutes`, allowed below), no
    # per-column limit. With the bounds above, the reduction's spectra,
    # cospectra and first looks come from the samples a default run's
    # covariances do. Until v42 it was Mauder & Foken (2013), z 7, 10 passes,
    # pinned in August so the classing RH's means would match `process`'s; on
    # a project that despikes otherwise they did not (DESIGN.md D21, task
    # 110), and now they do on every default run.
    "raw.despike_raw_data": "vickers97",
    "raw.despike_raw_data.failure_policy": "fail",
    "raw.despike_raw_data.columns": None,               # the screened columns
    "raw.despike_raw_data.zth": None,                   # lim_default is pinned
    "raw.despike_raw_data.vickers97.avrg_len_minutes": None,   # time.slot_minutes
    "raw.despike_raw_data.vickers97.columns": None,
    **{f"raw.despike_raw_data.vickers97.{k}": v for k, v in VICKERS97_DEFAULTS.items()},
    "raw.despike_raw_data.vickers97.lim.*": None,

    # Full Vitale et al. 2020 battery, lenient on per-slot failures so a single
    # bad slot doesn't abort the reduction job.
    "raw.run_qc_tests": "vitale20",
    "raw.run_qc_tests.tests": None,
    "raw.run_qc_tests.failure_policy": "warn",
    # The HF/HD scale estimator is part of the recipe: exact Qn (the Vitale
    # 2020 / RFlux statistic) since recipe v6. Recipes v3-v5 pinned qn_dec8
    # (exact Qn on every 8th sample: docs/evidence/2026-09-06-qn-study.md)
    # while exact Qn cost half the reduce phase; the compiled kernel removed
    # that reason.
    "raw.run_qc_tests.scale_estimator": "qn",
    "raw.run_qc_tests.ipt.columns": None,               # the sonic columns + one per gas
    "raw.run_qc_tests.ipt.detrend": False,
    "raw.run_qc_tests.lsr.max_lag": 25,
    "raw.run_qc_tests.lsr.fmr_skip": 15.0,
    "raw.run_qc_tests.lsr.lgd_skip": 180.0,
    "raw.run_qc_tests.m98.fmr_skip": 15.0,
    "raw.run_qc_tests.m98.lgd_skip": 180.0,
    "raw.run_qc_tests.n0.fmr_skip": 15.0,
    "raw.run_qc_tests.n0.lgd_skip": 180.0,
    "raw.run_qc_tests.cov_ws.fmr_skip": 15.0,
    "raw.run_qc_tests.cov_ws.lgd_skip": 180.0,

    "raw.interpolate_gaps": "linear",
    "raw.interpolate_gaps.failure_policy": "fail",
    "raw.interpolate_gaps.columns": None,               # the science columns
    "raw.interpolate_gaps.max_gap": 0,                  # no long-gap mask
    "raw.interpolate_gaps.max_gap_seconds": None,
    "raw.interpolate_gaps.spline": None,

    "raw.correct_anemometer_tilt": "double",
    "raw.correct_anemometer_tilt.failure_policy": "fail",

    # Block detrending = mean-preserving no-op for stats; the FFT in
    # compute_slot_spectra applies its own mean removal independently.
    "raw.detrend_raw_data": "block",
    "raw.detrend_raw_data.failure_policy": "fail",

    # Every peak is found on the plain cross-covariance, as ``optimized``
    # finds it at a run (recipe v41: fluxit-188's first differences reverted).
    "raw.compensate_timelag": "covmax",
    "raw.compensate_timelag.failure_policy": "fail",
    "raw.compensate_timelag.reference_variable": None,  # W of the sonic
    "raw.compensate_timelag.inherit_from": None,        # every gas searched
    "raw.compensate_timelag.inherit_refine_s": None,
    "raw.compensate_timelag.nominal.*": None,           # nominal lags from the instruments
    # Every gas gets a first look -- a sorbing gas on a closed path up to 20 s
    # (the reach of the stored cross-correlations), any other in its physical
    # window -- and is decided inside the window the time-lag assessment finds
    # for it over those first looks, by RH class where it has classes
    # (reduce._default_timelag_assessment; fluxit-156 recipe v34, fluxit-182).
    "raw.compensate_timelag.sorbing_first_look_s": 20.0,

    # The drift correction: the base is off. steps/raw/pipeline.py declares
    # the per-phase override -- the reduction runs it as `offset` (the mean
    # shift) whenever the project runs it at all -- and build_reduction_cfg
    # applies it; what determines the offset is the slot's metadata
    # ([calibration.<HANDLE>] drift_*, fluxit-121).
    "raw.correct_concentration_drift": "none",
    "raw.correct_concentration_drift.failure_policy": "fail",

    # ── The steps the reduction does not run (pipeline.py says why) ──
    "raw.meas_statistics": "none",
    "raw.filter_wind_direction": "none",
    "raw.max_missing_percent": None,
    "flux_computation.random_uncertainty": "none",
    "raw.stats.method": None,

    # ── Biomet: a fixed rule, not the project's (fluxit-120) ──
    # Where the store holds a biomet TA, PA or RH (the variable named so,
    # else the first finite `<VAR>_*`), the reduction takes it wherever it
    # passes the fixed light cleaning -- its physical bounds, the day tests
    # at their default thresholds, and for RH the slot screen
    # (plausibility.biomet_rh_screen) -- else the EC estimate; the summary
    # records which per slot. Whether `process` takes biomet, and which
    # variable, stays the project's choice ([biomet] use_for_td,
    # [biomet.thermodynamics]). The sources themselves cross (REDUCTION_ALLOW).
    "biomet.enabled": None,                 # where the store holds biomet
    "biomet.use_for_td": "true",
    "biomet.use_for_td.*": None,
    "biomet.thermodynamics.*": None,
    "biomet.rh_day_check": "true",
    "biomet.rh_day_*": None,                # the RH day test's default thresholds

    # ── Read on the way, outside [raw] ──
    # build_slot_context resolves the primary H2O analyser by its own rule
    # (a closed-path analyser first); no reduction step reads the choice.
    "output.primary_h2o_gas_analyzer": None,
}

#: The project keys the reduction may read. A prefix (ending in ``.``) or
#: an exact key. Everything else the project holds -- the whole of ``[raw]``,
#: the flux computation, the output, the plugins -- does not cross.
REDUCTION_ALLOW: tuple[str, ...] = (
    "io.",                     # the input and store paths
    "metadata.",               # the timeline's files
    "runtime.",                # workers
    "time.slot_minutes",       # the slot length: every product is per slot (fingerprint)
    "biomet.",                 # the biomet sources (fingerprint); their use is pinned above
    "units.definitions_file",  # the project's unit definitions, for the Pint registry
    # The acquisition frequency when the metadata declares none: a data
    # declaration, not a processing choice (fingerprint when set).
    "raw.sample_hz",
    # (The degraded covariances' EddyPro parity crossed here until recipe
    # 31: the reduction now stores both variants and the spectral
    # assessment takes one by the project's `degraded_cov`, fluxit-120.)
    # (The drift correction's inputs -- the anchor file and the settings
    # that interpolate it -- crossed here until fluxit-121: they are station
    # metadata now, in [calibration.<HANDLE>], read from the slot's metadata
    # and fingerprinted with it; the anchor files' content by
    # correct_concentration_drift.drift_anchor_signature.)
    # The drift correction's check its ambient air temperature passes before it is used (task
    # 081): the tolerance from the humidity-corrected sonic and the switch,
    # as thermodynamics reads them, so the reduction's mean shift and
    # `process` take the same temperature. In the fingerprint when drift is on.
    "onboarding.air_temperature_tolerance",
    "flux_computation.air_temperature_sonic_fallback",
    # The white-noise fit's form (fluxit-264): a straight line by default,
    # tau^(2/3) on request. It changes the NOISE_* keys only, which no
    # assessment reads; in the fingerprint when off its default.
    "onboarding.noise_fit",
)

#: What a project says to run a step off.
_OFF = {"", "none", "off", "skip", "false", "0"}

#: Keys ``run.main`` sets on the project configuration at start-up that the
#: reduction's steps read: the project file's path (the unit registry), the
#: log level, and the slot length in seconds (the QC battery's expected
#: sample count). Nothing else of the run's state crosses.
REDUCTION_INTERNAL: tuple[str, ...] = ("__ini_path__", "__log_level__", "_slot_seconds")


class RecipeKeyError(KeyError):
    """The reduction read a key that is neither pinned nor allowed."""


def allowed_from_project(key: str) -> bool:
    return any(key.startswith(p) if p.endswith(".") else key == p
               for p in REDUCTION_ALLOW)


def _split_recipe(recipe: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(exact pins, family pins)``: a family key ends in ``*`` and pins
    every key its prefix starts (``raw.x.*`` the keys under ``raw.x``,
    ``biomet.rh_day_*`` every ``biomet.rh_day_<name>``); an exact pin of
    a key in a family wins over the family's."""
    exact = {k: v for k, v in recipe.items() if not k.endswith("*")}
    families = {k[:-1]: v for k, v in recipe.items() if k.endswith("*")}
    return exact, families


def _unpinned(key: str) -> RecipeKeyError:
    return RecipeKeyError(
        f"The reduction read '{key}', which is neither pinned in "
        "fluxit.recipe.REDUCTION_RECIPE nor allowed from the project "
        "(REDUCTION_ALLOW). Pin it with the value the recipe means, or allow "
        "it with a reason; the reduction never inherits a project setting.")


class RecipeNode(CfgNode):
    """Attribute access into the recipe (``cfg.raw.despike_raw_data.vickers97
    .step``): a name under ``raw`` that is not pinned raises, as ``get``
    does; an allowed or internal name that is absent reads as ``None``."""

    def __init__(self, data: dict, path: str, owner: "ReductionCfg"):
        super().__init__(data)
        self.__dict__["_path"] = path
        self.__dict__["_owner"] = owner

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        data = self.__dict__["_data"]
        path = f"{self.__dict__['_path']}.{name}"
        if name == "value":
            return data.get("_value")
        if name in data and name != "_value":
            val = data[name]
            return (RecipeNode(val, path, self.__dict__["_owner"])
                    if isinstance(val, dict) else val)
        return self.__dict__["_owner"]._absent(path)

    def get(self, key: str, default: Any = None) -> Any:
        data = self.__dict__["_data"]
        if key == "value":
            return data.get("_value", default)
        if key in data:
            return data[key]
        val = self.__dict__["_owner"]._absent(f"{self.__dict__['_path']}.{key}")
        return default if val is None else val


class ReductionCfg(Cfg):
    """The configuration the reduction's steps see: the recipe, plus the
    project keys ``REDUCTION_ALLOW`` lets through. Built by
    ``build_reduction_cfg``; a read of anything else raises."""

    def __init__(self, flat: dict, tree: dict, families: dict[str, Any]):
        super().__init__(flat, tree)
        self._families = dict(families)

    # ── what a key that is not in the flat dict reads as ──
    def _family_default(self, key: str) -> tuple[bool, Any]:
        for prefix in sorted(self._families, key=len, reverse=True):
            if key.startswith(prefix):
                return True, self._families[prefix]
        return False, None

    def _absent(self, key: str) -> Any:
        """The value of a key the flat dict does not hold: a family's pin,
        ``None`` for an allowed or internal key, else an error."""
        hit, value = self._family_default(key)
        if hit:
            return value
        if key.startswith("_") or allowed_from_project(key):
            return None
        raise _unpinned(key)

    # ── the Cfg interface, closed ──
    def get(self, key: str, default: Any = None) -> Any:
        if "." not in key:
            # a section node (``cfg.get("raw")``), as Cfg gives it
            return super().get(key, default)
        if key in self._flat:
            val = self._flat[key]
            return default if val is None else val
        val = self._absent(key)
        return default if val is None else val

    def __getitem__(self, key: str) -> Any:
        if key in self._flat:
            return self._flat[key]
        hit, value = self._family_default(key)
        if hit:
            return value
        if key.startswith("_") or allowed_from_project(key):
            raise KeyError(key)
        raise _unpinned(key)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        tree = object.__getattribute__(self, "__dict__").get("_tree")
        if isinstance(tree, dict) and name in tree:
            val = tree[name]
            return RecipeNode(val, name, self) if isinstance(val, dict) else val
        return None

    def copy(self) -> "ReductionCfg":
        return ReductionCfg(dict(self._flat), copy.deepcopy(self._tree), self._families)

    def copy_with(self, **extras: Any) -> "ReductionCfg":
        new_flat = dict(self._flat)
        new_flat.update(extras)
        return ReductionCfg(new_flat, self._tree, self._families)


def build_reduction_cfg(cfg) -> ReductionCfg:
    """The reduction's configuration from the project's: the allowed keys
    cross, the recipe is laid over them, nothing else is carried."""
    if isinstance(cfg, ReductionCfg):
        return cfg
    from fluxit.steps.raw.pipeline import RAW_PIPELINE

    source = cfg.flat if hasattr(cfg, "flat") else dict(cfg or {})
    exact, families = _split_recipe(REDUCTION_RECIPE)
    # A project key under an allowed prefix that a family pins (the biomet
    # selection) does not cross: the pin, not the project, answers it.
    flat = {k: v for k, v in source.items()
            if (allowed_from_project(k) or k in REDUCTION_INTERNAL)
            and not any(k.startswith(p) for p in families)}
    flat.update(exact)
    # The per-phase overrides the sequence declares: a step the project runs
    # at all, the reduction runs with its own method; off stays off.
    for step in RAW_PIPELINE:
        if step.reduction_method is not None:
            project_method = str(source.get(step.method_key) or "").strip().lower()
            flat[step.method_key] = ("none" if project_method in _OFF
                                     else step.reduction_method)
    return ReductionCfg(flat, _build_tree(flat), families)


def recipe_signature() -> str:
    """The recipe's content as a fingerprint part: every pin and its value,
    so that a changed pin re-reduces whether or not the version was bumped."""
    body = "\x1e".join(f"{k}={REDUCTION_RECIPE[k]!r}" for k in sorted(REDUCTION_RECIPE))
    return hashlib.sha1(body.encode("utf-8", "replace")).hexdigest()[:16]


def project_signature(cfg) -> str:
    """The allowed project keys that change a product, as a fingerprint part:
    ``""`` under the defaults, so a store reduced under them keeps its
    fingerprints (as the biomet overlay does)."""
    view = build_reduction_cfg(cfg or {})
    parts = []
    fs = view.get("raw.sample_hz")
    if fs not in (None, ""):
        parts.append(f"sample_hz={fs}")
    # Drift on: the reduction applies the mean shift. What determines it --
    # the anchors and their interpolation -- is the slot's metadata
    # (fluxit-121), in the fingerprint with it, and the anchor files'
    # content is reduce's own part (drift_anchor_signature). Drift off:
    # nothing, and the fingerprints of a store reduced without it stay as
    # they were.
    if view.get("raw.correct_concentration_drift") == "offset":
        parts.append("drift=offset")
        # Which ambient temperature the step takes: one beyond the tolerance
        # of the humidity-corrected sonic gives way to the sonic (task 081).
        from fluxit.plausibility import sonic_fallback_from, tolerance_from
        parts.append(f"ta_tolerance={tolerance_from(view)};"
                     f"ta_sonic_fallback={sonic_fallback_from(view)}")
        # The step reads TA, PA and the sonic in the unit the frame holds
        # them in; before task 085 it converted them a second time from
        # source_units. Only a store reduced with drift on re-reduces.
        parts.append("drift_state_units=frame")
    # The white-noise fit's form, off its default (fluxit-264). A word that
    # is no form raises here, before any slot is reduced.
    from fluxit.lenschow_noise import DEFAULT_FORM, form_from
    form = form_from(view)
    if form != DEFAULT_FORM:
        parts.append(f"noise_fit={form}")
    return "|".join(parts)
