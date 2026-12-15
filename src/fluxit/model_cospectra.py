"""Moncrieff et al. (1997)'s model cospectrum and transfer functions of one
half-hour, for drawing (fluxit-221).

The analytic spectral correction (``steps/flux/spectral_corrections.py``)
integrates, per half-hour and per flux, the Kaimal model cospectrum of that
half-hour's z-d, U and z/L against the product of the transfer functions the
station's instruments impose, and divides. :func:`curves` returns those
curves -- on the correction's own frequency grid, made by the correction's own
functions, in the order it multiplies them -- with the inputs they were made
from and the factor the correction's own functions give for them, so that
what is drawn is what the correction integrates
(``tests/test_model_cospectra.py`` integrates the curves and compares with
the step).

Read only: nothing in the pipeline calls this module, and it changes no
number the pipeline computes.
"""
from __future__ import annotations

import numpy as np

from fluxit.columns import column_base
from fluxit.instruments import resolve_ga_specs, resolve_sa_specs
from fluxit.species import parse_species_form
from fluxit.steps.flux import spectral_corrections as sc
from fluxit.steps.flux.cospectral_models import cospectrum_kaimal
from fluxit.steps.flux.transfer_functions import (
    UndeclaredSpeciesData,
    tf_dynamic_response,
    tf_highpass_block_average,
    tf_highpass_linear_detrend,
    tf_highpass_running_mean,
    tf_path_averaging_irga,
    tf_path_averaging_sonic,
    tf_sensor_separation,
    tf_tube_attenuation,
)
from fluxit.steps.raw.detrend_raw_data import DEFAULT_METHOD as DETREND_DEFAULT
from fluxit.store import DEFAULT_SLOT_SECONDS

#: The sonic fluxes, by the name the page gives them: (variable base, the
#: model cospectrum's kind, the clamp warning's name).
SONIC_FLUXES = {"H": ("T_SONIC", "scalar", "sensible heat"),
                "TAU": ("U", "momentum", "momentum")}

#: Every key of :func:`curves`'s dict, the host's contract.
CURVE_KEYS = frozenset({
    "variable", "analyser", "species", "kind", "method", "method_note", "f", "model",
    "transfer_functions", "labels", "low_pass", "high_pass", "high_pass_name",
    "high_pass_applied", "high_pass_note", "product", "attenuated", "factor_low_pass",
    "factor_high_pass", "factor", "inputs", "missing", "refusal"})

#: Every key of ``curves(...)["inputs"]``.
INPUT_KEYS = frozenset({
    "z", "d", "z_minus_d", "U", "zL", "T", "P", "diffusivity", "detrending",
    "low_frequency", "slot_seconds", "sampling_frequency", "grid", "sonic", "analyser"})

#: The transfer functions in the order the correction multiplies them
#: (``_moncrieff97_factor``; ``_analytic_anemometric_bpcf`` for H and TAU),
#: with their words.
GAS_LABELS = {
    "sonic_response": "sonic anemometer, first-order response",
    "sonic_path_averaging": "sonic anemometer, line averaging (Moore 1986)",
    "analyser_response": "gas analyser, first-order response",
    "analyser_path_averaging": "gas analyser, line averaging (Moore 1986)",
    "horizontal_separation": "horizontal separation of sonic and analyser",
    "vertical_separation": "vertical separation of sonic and analyser",
    "tube_attenuation": "attenuation in the sampling tube",
}
SONIC_LABELS = {
    "sonic_response": "sonic anemometer, first-order response, on w and on its partner "
                      "(squared)",
    "sonic_path_averaging": "sonic anemometer, line averaging (Moore 1986), on w and on its "
                            "partner (squared)",
}
HIGH_PASS_LABELS = {
    "block_average": "block averaging over the averaging period",
    "linear_detrend": "linear detrending over the averaging period",
    "running_mean": "running-mean detrending",
}


def flux_variable(flux: str, sa_id: str) -> str:
    """The variable whose flux with W is ``flux`` (``H``, ``TAU``)."""
    base = SONIC_FLUXES[flux][0]
    return f"{base}@{sa_id}" if sa_id else base


def _high_pass(cfg, md, f) -> tuple[str | None, np.ndarray | None, str | None]:
    """The high-pass transfer function ``_compute_highpass_correction``
    integrates, built as it builds it: ``(name, curve, None)``, or
    ``(None, None, why)`` for a detrending with no analytic one."""
    method = str(cfg.get("raw.detrend_raw_data") or DETREND_DEFAULT).strip().lower()
    canonical = sc._DETREND_METHOD_MAP.get(method)
    if canonical is None:
        return None, None, (f"the detrending '{method}' has no analytic transfer function, "
                            "so the correction multiplies no high-pass factor")
    slot_ctx = md.get("_slot_ctx")
    fs = slot_ctx.sampling_frequency if slot_ctx is not None else None
    if fs is None:
        fs = float(cfg.get("raw.sample_hz") or 20)
    slot_seconds = float(cfg.get("_slot_seconds") or DEFAULT_SLOT_SECONDS)
    time_constant_raw = cfg.get("raw.detrend_raw_data.time_constant")
    time_constant = float(time_constant_raw) if time_constant_raw else slot_seconds
    if canonical == "block":
        return "block_average", tf_highpass_block_average(f, slot_seconds), None
    if canonical == "linear":
        return ("linear_detrend", tf_highpass_linear_detrend(f, slot_seconds, time_constant),
                None)
    return ("running_mean", tf_highpass_running_mean(f, fs, sc._running_time_constant(cfg)),
            None)


def curves(cfg, md: dict, sa_id: str, tu: dict, st: dict, variable: str,
           analyser: str | None) -> dict:
    """The model cospectrum, the transfer functions and the factors of the
    flux of ``variable`` with W for one half-hour, as Moncrieff et al.
    (1997)'s correction (``moncrieff97``) makes them.

    ``cfg`` is the project's (with ``_slot_seconds``); ``md`` the half-hour's
    metadata as a run assembles it (``run._slot_md_and_context``: ``z``,
    ``d``, ``_slot_ctx``, the instrument blocks); ``tu`` holds ``ZL`` and
    ``WS``, ``st`` the slot means (``T_SONIC@<sonic>``, ``PA@<handle>``), as
    the step reads them (``_resolve_deployment``). ``variable`` is a gas
    column (``CO2_MIXING_RATIO@B``) whose analyser is ``analyser``, or the
    sonic temperature (H) or U (TAU).

    Returns a dict with the keys :data:`CURVE_KEYS`:

    - ``f``: the correction's frequency grid (Hz, ``_resolve_freq_grid``);
    - ``model``: the Kaimal model cospectrum on it, variance-preserving and
      normalised by the covariance (f·Co(f)/cov, the form the correction
      integrates; ``cospectrum_kaimal``), momentum's for TAU;
    - ``transfer_functions``: name -> curve, each low-pass transfer function
      the correction multiplies for this flux at this station, in its order
      (``labels`` gives their words); a curve its inputs do not allow is
      None;
    - ``low_pass``: their product as the correction forms it (for H and TAU
      the sonic's transfer function squared: w and its partner each carry
      it); ``factor_low_pass`` the factor the correction's own function gives
      (``_moncrieff97_factor``, or for H and TAU the anemometric chain),
      which is ∫model/f df over ∫low_pass·model/f df by its left Riemann sum
      in df, clamped to 1-20;
    - ``high_pass``: the block-averaging or detrending transfer function
      (``high_pass_name``), ``factor_high_pass`` the factor
      ``_compute_highpass_correction`` gives (midpoint rule in ln f, against
      the scalar model for every flux, TAU too, as the step integrates it),
      and ``high_pass_applied`` whether the correction multiplies it in
      (``low_frequency = analytic``; ``high_pass_note`` says why not);
    - ``product``: ``low_pass`` times ``high_pass`` where applied;
      ``attenuated``: ``model`` times ``product``;
    - ``factor``: what the correction makes the flux's factor: the low-pass
      factor, times the high-pass one where applied;
    - ``inputs``: the half-hour's z, d, z-d, U, z/L, T (K), P (Pa), the
      diffusivity model, the detrending, the setting of low_frequency, the
      grid and the instruments' figures used (``sonic``, ``analyser``);
    - ``method``: the project's method for this flux and ``method_note``,
      when it is not moncrieff97, saying these curves are not what the run
      applies;
    - ``missing``: input -> what it leaves out, and ``refusal``: why there is
      no factor, None when there is one. A half-hour without z, U or z/L has
      no model; a gas without the air temperature has no factor (the
      correction's gate, ``_family_ready``); a curve its inputs allow is
      still given.
    """
    sonic_flux = next(((kind, what) for name, (_base, kind, what) in SONIC_FLUXES.items()
                       if variable == flux_variable(name, sa_id)), None)
    is_gas = sonic_flux is None
    flux_kind = None if is_gas else sonic_flux[0]
    deploy = sc._resolve_deployment(md, sa_id, tu, st, cfg)
    try:
        sa_specs = resolve_sa_specs(md, sa_id)
    except ValueError:
        sa_specs = {}
    slot = sc._Slot(
        cfg=cfg, md=md, bm=None, sa_id=sa_id, w_key=f"W@{sa_id}" if sa_id else "W",
        cv={}, tu=tu, td={}, st=st, z=deploy["z"], d=deploy["d"], zL=deploy["zL"],
        U=deploy["U"], TA=deploy["TA"], PA=deploy["PA"], sa_specs=sa_specs,
        scf={}, scf_path={}, scf_reason={})
    z, d, zL, U, TA, PA = slot.z, slot.d, slot.zL, slot.U, slot.TA, slot.PA
    f = slot.grid()

    missing: dict[str, str] = {}
    if z is None:
        missing["z"] = "the measurement height: no model cospectrum"
    if U is None or U <= 0:
        missing["U"] = "the mean wind speed: no model cospectrum, no path or separation term"
    if zL is None:
        missing["zL"] = "the stability z/L: no model cospectrum (its shape depends on it)"
    if is_gas and TA is None:
        missing["T"] = ("the air temperature: the correction computes no factor for a gas "
                        "without it (the tube's transfer function needs it)")
    has_model = z is not None and U is not None and U > 0 and zL is not None
    has_u = U is not None and U > 0

    species = None
    diff_mode = None
    analyser_inputs: dict | None = None
    tfs: dict[str, np.ndarray | None] = {}
    low_pass = None
    factor_low = None
    if is_gas:
        species, _form = parse_species_form(column_base(variable))
        try:
            ga_specs = resolve_ga_specs(md, analyser) if analyser else {}
        except ValueError:
            ga_specs = {}
        ga_path = float(ga_specs.get("path_length", 0) or 0) / 1000.0
        ga_width = float(ga_specs.get("path_width", 0) or 0) / 1000.0
        ga_tau = float(ga_specs.get("response_time", 0) or 0) / 1000.0
        path_type = str(ga_specs.get("path_type", "")).lower()
        h_sep, v_sep = sc._resolve_separations(ga_specs)
        tube_length, tube_diam, flow_rate = (0.0, 0.0, 0.0)
        if path_type == "closed":
            tube_length, tube_diam, flow_rate = sc._resolve_tube_params(ga_specs)
        # The tube's diffusivity model as the correction resolves it: fuller66
        # falls back to Massman (1998)'s table where no pressure resolves.
        diff_mode = sc._analytic_context(slot).diff_mode
        if not species:
            missing["species"] = (f"the gas of '{variable}': the correction computes no "
                                  "factor for a column of no species")
        analyser_inputs = {
            "id": analyser, "model": ga_specs.get("model"), "path_type": path_type or None,
            "response_time_s": ga_tau, "path_length_m": ga_path, "path_width_m": ga_width,
            "horizontal_separation_m": h_sep, "vertical_separation_m": v_sep,
            "tube_length_m": tube_length, "tube_inner_diameter_m": tube_diam,
            "flow_rate_m3_s": flow_rate}
        tfs["sonic_response"] = tf_dynamic_response(f, slot.sa_tau)
        tfs["sonic_path_averaging"] = (tf_path_averaging_sonic(f, slot.sa_path, U)
                                       if has_u else None)
        # The path term as the correction forms it: in the wind, or along a
        # cell the flow drives at the gas speed in it (or none, a figure missing).
        avg_path, avg_width, ga_speed = sc._analyser_averaging(analyser, ga_specs, PA)
        tfs["analyser_response"] = tf_dynamic_response(f, ga_tau)
        tfs["analyser_path_averaging"] = (
            tf_path_averaging_irga(f, avg_path, U if ga_speed is None else ga_speed)
            if has_u else None)
        tfs["horizontal_separation"] = tf_sensor_separation(f, h_sep, U) if has_u else None
        tfs["vertical_separation"] = tf_sensor_separation(f, v_sep, U) if has_u else None
        if tube_length > 0:
            tfs["tube_attenuation"] = None
            if TA is not None and species:
                try:
                    tfs["tube_attenuation"] = tf_tube_attenuation(
                        f, tube_length, tube_diam, flow_rate, TA, PA, species, diff_mode)
                except UndeclaredSpeciesData as exc:
                    missing["species_data"] = (f"{exc}: the correction computes no factor "
                                               "for this gas")
        labels = {k: GAS_LABELS[k] for k in tfs}
        if all(v is not None for v in tfs.values()):
            # The correction's own product: ones, multiplied in its order.
            low_pass = np.ones_like(f)
            for curve in tfs.values():
                low_pass *= curve
        if not missing:
            factor_low = sc._moncrieff97_factor(
                f, z, d, U, zL, slot.sa_tau, slot.sa_path, ga_tau, avg_path, avg_width,
                h_sep, v_sep, tube_length, tube_diam, flow_rate, TA, PA, species,
                diffusivity_mode=diff_mode, ga_speed=ga_speed)
    else:
        what = sonic_flux[1]
        dyn = tf_dynamic_response(f, slot.sa_tau)
        path = tf_path_averaging_sonic(f, slot.sa_path, U) if has_u else None
        tfs["sonic_response"] = dyn ** 2
        tfs["sonic_path_averaging"] = path ** 2 if path is not None else None
        labels = dict(SONIC_LABELS)
        if path is not None:
            low_pass = (dyn * path) ** 2   # sonic_TF ** 2, as the correction forms it
        if not missing:
            factor_low = sc._clamped_bpcf(sc._analytic_anemometric_bpcf(
                f, z, d, U, zL, slot.sa_tau, slot.sa_path, flux_kind), what)

    model = (cospectrum_kaimal(f, z, d, U, zL, flux_type="scalar" if is_gas else flux_kind)
             if has_model else None)

    hp_name, hp_curve, hp_why = _high_pass(cfg, md, f)
    lf = str(cfg.get("flux_computation.correct_spectral_attenuations.low_frequency")
             or sc.DEFAULT_LOW_FREQUENCY).strip().lower()
    applied = hp_curve is not None and lf in {"analytic", "moncrieff04"}
    if hp_curve is None:
        hp_note = hp_why
    elif not applied:
        hp_note = (f"low_frequency = {lf}: the correction multiplies no high-pass factor; "
                   "the curve is what the averaging does to the cospectrum all the same")
    else:
        hp_note = None
    factor_high = None
    if hp_curve is not None and has_model:
        factor_high = sc._compute_highpass_correction(cfg, md, f, z, d, U, zL, {}, slot.w_key)
    product = None
    if low_pass is not None:
        product = low_pass * hp_curve if applied else low_pass.copy()
    attenuated = model * product if model is not None and product is not None else None
    factor = None
    if factor_low is not None:
        factor = factor_low * factor_high if applied and factor_high is not None else factor_low

    method = sc.method_name(sc.method_for(cfg, variable))
    note = None
    if method != "moncrieff97":
        how = ("does not correct this flux spectrally" if method == "none"
               else f"corrects this flux by {method}")
        note = (f"The project {how}: these are Moncrieff et al. (1997)'s curves and "
                "factor, which the run does not apply.")
    refusal = None
    if factor is None:
        refusal = "No factor for this half-hour: " + "; ".join(
            f"{k} is missing ({v})" for k, v in missing.items())
    slot_ctx = md.get("_slot_ctx")
    return {
        "variable": variable, "analyser": analyser if is_gas else None, "species": species,
        "kind": "scalar" if is_gas else flux_kind, "method": method, "method_note": note,
        "f": f, "model": model, "transfer_functions": tfs, "labels": labels,
        "low_pass": low_pass, "high_pass": hp_curve, "high_pass_name": hp_name,
        "high_pass_applied": applied, "high_pass_note": hp_note,
        "product": product, "attenuated": attenuated,
        "factor_low_pass": factor_low, "factor_high_pass": factor_high, "factor": factor,
        "inputs": {
            "z": z, "d": d, "z_minus_d": (z - d) if z is not None else None,
            "U": U, "zL": zL, "T": TA, "P": PA, "diffusivity": diff_mode,
            "detrending": str(cfg.get("raw.detrend_raw_data") or DETREND_DEFAULT
                              ).strip().lower(),
            "low_frequency": lf,
            "slot_seconds": float(cfg.get("_slot_seconds") or DEFAULT_SLOT_SECONDS),
            "sampling_frequency": (slot_ctx.sampling_frequency
                                   if slot_ctx is not None else None),
            "grid": {"n": int(f.size), "f_min": float(f[0]), "f_max": float(f[-1])},
            "sonic": {"id": sa_id, "model": sa_specs.get("model"),
                      "response_time_s": slot.sa_tau, "path_length_m": slot.sa_path},
            "analyser": analyser_inputs,
        },
        "missing": missing, "refusal": refusal,
    }
