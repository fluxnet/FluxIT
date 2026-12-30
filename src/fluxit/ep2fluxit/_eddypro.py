"""Convert an EP project file (``.eddypro``) into a FluxIT project INI."""
from __future__ import annotations

import dataclasses
import pathlib
import re
from typing import Optional

from fluxit import name_template

from . import _caveats as cav
from ._common import (
    collect_indexed_all,
    get_float,
    get_int,
    get_str,
    is_truthy,
    join_date_time,
    read_ep_ini,
)
from ._units import GAS_ABSLIM_FACTOR_MD, GAS_ABSLIM_FACTOR_MR


# ─────────────────────────────────────────────────────────────────────
# Lookup tables for EP enum-style settings.
# ─────────────────────────────────────────────────────────────────────
_DETREND_MAP = {
    "0": ("block",          None),
    "1": ("linear",         None),
    "2": ("running_mean",   "time_constant"),
    "3": ("running_median", "time_constant"),  # EP "exponentially weighted"; caveat
}

_ROT_MAP = {
    "0": ("none",   False),
    "1": ("double", False),
    "2": ("double", False),   # EP triple rotation, third rotation dropped; caveat
    "3": ("planar_fit", True),          # planar fit (Wilczak et al. 2001)
    "4": ("planar_fit_no_bias", True),  # plane through the origin (van Dijk et al. 2004)
}
# Any other rot_meth: EddyPro's ``case default`` is no rotation
# (read_ini_rp.f90); the converter does the same and says so.
_ROT_UNKNOWN = ("none", False)

_TLAG_MAP = {
    "0": "none",
    "1": "constant",
    "2": "covmax",
    "3": "covmax",            # EP covmax without default; FluxIT falls back; caveat
    "4": "optimized",         # EP time-lag optimisation; its settings carried below
}

# EddyPro's time-lag optimisation: the gases it optimises (``to_<gas>_*``) and
# the threshold under which a search-window bound means "automatic"
# (``gui_tlag_threshold``, adjust_timelag_opt_settings.f90:47; the GUI writes
# -1000.1 for an automatic window).
_TO_GASES = ("co2", "h2o", "ch4", "gas4")
_TO_AUTO_LAG = -1000.0

_HF_METH_MAP = {
    "0": "none",
    "1": "moncrieff97",
    "2": "moncrieff97",       # horst_97 not in FluxIT; warn
    "3": "in_situ",         # ibrom_07 not in FluxIT; warn
    "4": "in_situ",
    "5": "massman00",
    "6": "moncrieff97",       # custom; warn
}


@dataclasses.dataclass
class ProjectConvertResult:
    text: str
    log: cav.CaveatLog


_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:")


def _beside(path_text: str, name: str) -> str:
    """``name`` as a sibling of the last part of ``path_text``.

    A path read from an EddyPro project was written on the machine that made
    the project, usually with Windows separators, while the conversion may
    run on any system. Taken apart with the running system's rules, a
    Windows path on Linux or macOS is one single name whose parent is ``.``.
    The path's own form decides instead: a backslash or a drive letter makes
    it a Windows path, anything else a POSIX one, on every system.
    """
    is_windows = "\\" in path_text or _WINDOWS_DRIVE.match(path_text)
    flavour = pathlib.PureWindowsPath if is_windows else pathlib.PurePosixPath
    return str(flavour(path_text).parent / name)


def _check_ep_output_biomet(biom_file: str, log: cav.CaveatLog) -> None:
    """Warn if `biom_file` looks like an EP *output* biomet file rather than an
    EP *input* biomet file.

    EP-output biomet (saved by a previous EP run) has a header like
    ``date,time,DOY,Ta,Pa,RH,...`` with a second row of bracketed unit tokens
    (``[yyyy-mm-dd],[HH:MM],[K],[Pa],...``). That format is *not* valid as
    EP biomet input — EP input expects ``TIMESTAMP_<n>`` columns described
    by an associated ``-biomet.metadata`` file. FluxIT likewise needs a FluxIT
    biomet metadata INI to interpret it. Caught on BE-Dor 2026-05-02.
    """
    try:
        p = pathlib.Path(biom_file)
        if not p.exists():
            return
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            header = fh.readline().strip().lower()
            units = fh.readline().strip()
    except Exception:
        return
    looks_like_ep_output = (
        header.startswith("date,time,doy") or header.startswith("date,time,")
    ) and units.startswith("[")
    if not looks_like_ep_output:
        return
    log.add(
        "manual", "Biomet", code="biomet-file-is-output",
        ep_keys=("biom_file",), ep_values=(biom_file,),
        summary="biom_file looks like an EP-output biomet, not a valid EP/FluxIT biomet input.",
        detail=(
            "The first row begins with `date,time,DOY,...` and the second row "
            "uses bracketed unit tokens (`[K]`, `[Pa]`, ...). That is the "
            "format EP *writes* when `out_biomet=1`, not the format EP or FluxIT "
            "*reads* (which expects `TIMESTAMP_<n>` columns described by a "
            "separate biomet metadata file). The FluxIT run will either fail to "
            "parse this file or produce NaN biomet values that get silently "
            "filled into the slot timeline. Either point biom_file at a real "
            "biomet input file (with TIMESTAMP_<n> column), or hand-write a "
            "FluxIT biomet metadata INI matching the columns of this file."
        ),
    )


# EP tapering-window integer (`tap_win`) → scipy window name. Authoritative
# enumeration from EddyPro read_ini_rp.f90:458-469 (and tapering.f90):
#   0 squared, 1 bartlett, 2 welch, 3 hamming, 4 hann.
# EP 'squared' is the rectangular window = scipy 'boxcar'. scipy.signal has no
# 'welch' taper, so code 2 has no direct equivalent (handled via a caveat).
_TAP_WIN_MAP = {
    "0": "boxcar",
    "1": "bartlett",
    "3": "hamming",
    "4": "hann",
}


def _note_spectral_estimation(proj, log: cav.CaveatLog) -> None:
    """One caveat: EddyPro's spectral estimation is not carried.

    EP takes one full-record FFT per averaging period, tapered by ``tap_win``
    and binned into ``nbins``; FluxIT's reduction takes Welch segments, a Hann
    taper and 100 bins for every project (``reduce.SPECTRAL_REPRESENTATION``),
    so the assessments a pipeline reads do not depend on its settings. The
    spectra (and an in-situ spectral assessment fitted to them) can differ
    from EP's point by point, most at the lowest frequencies.
    """
    code = get_str(proj, "tap_win", "").strip()
    window = _TAP_WIN_MAP.get(code) or ("welch" if code == "2" else code or "<absent>")
    nbins = get_int(proj, "nbins", 0)
    log.add(
        "info", "Spectral estimation", code="spectral-estimation-fixed",
        ep_keys=("tap_win", "nbins", "power_of_two"),
        ep_values=(code or "<absent>", str(nbins or "<absent>"),
                   str(proj.get("power_of_two") or "<absent>")),
        summary=f"EP's spectra (one full-record FFT, {window} taper, "
                f"{nbins or '?'} bins) are not reproduced: FluxIT's reduction "
                "uses Welch segments, a Hann taper and 100 bins for every "
                "project.",
        detail="The reduction's spectral representation is part of its recipe "
               "(reduce.SPECTRAL_REPRESENTATION), not a project setting, so an "
               "in-situ spectral assessment can differ from EP's, most at the "
               "lowest frequencies.",
    )


def _biom_selector_mapped(raw: str) -> bool:
    """True iff an EP biomet column selector (``biom_ta``/``biom_pa``/…) maps a
    column. EP uses ``-1`` (or an unset/blank value) for "no column"; a
    non-negative index means the variable is taken from biomet."""
    raw = (raw or "").strip()
    if not raw:
        return False
    try:
        return int(float(raw)) >= 0
    except ValueError:
        return False


# ─────────────────────────────────────────────────────────────────────
# Section translators
# ─────────────────────────────────────────────────────────────────────
# EP custom-flag threshold sentinel: when ``flag<N>_threshold = -9999.0``
# the flag is inactive even if ``flag<N>_column != 0``.
_FLAG_INACTIVE_THRESHOLD = -9999.0


def _translate_custom_flags(ep_proj: dict,
                            column_index_to_label: dict[int, str],
                            log: cav.CaveatLog) -> bool:
    """Translate EP ``flag<N>_column``/``threshold``/``upper`` settings.

    EP exposes up to 10 custom flag columns; each picks a column number,
    a numeric threshold, and a direction (upper=1 → record bad if value
    is *above* threshold; upper=0 → bad if *below*).

    EP scopes the flag at the *whole record across all instruments*; FluxIT
    scopes its diagnostic screen *per instrument*. The two are not
    mechanically equivalent, so we cannot silently rewrite the metadata
    file. Instead we emit a ``manual`` caveat per active flag asking the
    user to add the appropriate ``diag_rule`` to the matching
    ``[vid.<LABEL>@<HANDLE>]`` block.

    Returns ``True`` if at least one active flag was found (signal to the
    project converter to switch ``filter_diagnostic_flags`` from
    ``none`` to ``basic`` so the user-added rules will run).
    """
    active = False
    for n in range(1, 11):
        col_idx_raw = ep_proj.get(f"flag{n}_column")
        thr_raw = ep_proj.get(f"flag{n}_threshold")
        upper_raw = ep_proj.get(f"flag{n}_upper")
        try:
            col_idx = int(float(col_idx_raw)) if col_idx_raw is not None else 0
        except (TypeError, ValueError):
            col_idx = 0
        if col_idx <= 0:
            continue
        try:
            threshold = float(thr_raw) if thr_raw is not None else _FLAG_INACTIVE_THRESHOLD
        except (TypeError, ValueError):
            threshold = _FLAG_INACTIVE_THRESHOLD
        if threshold == _FLAG_INACTIVE_THRESHOLD:
            continue

        upper = is_truthy(upper_raw)
        # EP semantics: ``upper=1`` flags *above* the threshold; ``upper=0``
        # flags *below*. Map directly to the FluxIT rule grammar.
        rule = f"above {threshold}" if upper else f"below {threshold}"

        fluxit_label = column_index_to_label.get(col_idx, "?")
        log.add(
            "manual", "Diagnostic flags", code="diagnostic-flag-untranslated",
            subject=f"vid.{fluxit_label}",
            ep_keys=(f"flag{n}_column", f"flag{n}_threshold", f"flag{n}_upper"),
            ep_values=(str(col_idx), str(threshold), "1" if upper else "0"),
            summary=(
                f"EP flag{n} (column {col_idx} → FluxIT {fluxit_label}, threshold {threshold}, "
                f"upper={1 if upper else 0}); add ``diag_rule = {rule}`` to "
                f"[vid.{fluxit_label}] in the FluxIT metadata file."
            ),
            detail=(
                "EP drops the entire record across all instruments when the flag "
                "fires. FluxIT's diagnostic screen scopes the bad-mask per instrument: "
                "only the instrument that owns this VID has its data NaN'd on "
                "the flagged rows. Other instruments' samples are kept. If you "
                "need EP's record-wide behaviour, attach the same ``diag_rule`` "
                "to a representative VID on every instrument."
            ),
        )
        active = True
    return active


def _convert_file_template(prototype: str) -> str:
    """Translate EP ``file_prototype`` to FluxIT ``file_name_template``.

    EP uses literal ``yyyy``/``yy``/``mm``/``dd``/``ddd``/``HH``/``MM``/``SS``
    and ``?`` as a single-character wildcard. FluxIT's grammar
    (:mod:`fluxit.name_template`) reads the same date and time tokens --
    ``ddd`` the day of the year, ``yy`` a two-digit year -- and the same
    ``?``; every other character is fixed text it matches exactly. Seconds
    are not read, so ``SS`` becomes ``??``; the rest passes through as it is.
    """
    return prototype.replace("SS", 2 * name_template.WILDCARD)


def _despike_settings(ep_proj: dict,
                      species_present: set[str],
                      species_measure_type: dict[str, str],
                      lines: list[str]) -> None:
    """Append FluxIT despiking settings derived from EP ``test_sr`` and ``despike_vm``.

    EP polarity (``read_ini_rp.f90:157``):
      * ``test_sr = 0``                  -> no despiking
      * ``test_sr = 1``, ``despike_vm = 0`` (default) -> Vickers & Mahrt 1997
      * ``test_sr = 1``, ``despike_vm = 1``           -> Mauder & Foken 2013

    ``species_present`` is the set of gas-species short names (``co2``,
    ``h2o``, ...) that actually appear in the metadata file. Only those
    species contribute per-variable thresholds.
    """
    if not is_truthy(ep_proj.get("test_sr")):
        lines.append("despike_raw_data = none")
        return
    # EP key is ``despike_vm``: 0 → Vickers, 1 → Mauder. Default 0.
    use_mauder = is_truthy(ep_proj.get("despike_vm"))
    if use_mauder:
        # EP Mauder13 hardcodes zlim=7 (test_spike_detection_mauder_13.f90:72)
        # — FluxIT defaults to 7 too, so no override is needed.
        lines.append("despike_raw_data = mauder13")
        return
    lines.append("despike_raw_data = vickers97")
    num_spk = get_int(ep_proj, "sr_num_spk", 3)
    lines.append(f"despike_raw_data.vickers97.num_spk = {num_spk}")
    # EP per-variable thresholds → FluxIT per-base limits.
    sr_map: list[tuple[str, str]] = [
        ("sr_lim_u", "U"),
        ("sr_lim_u", "V"),  # EP merges horizontal components under one limit
        ("sr_lim_w", "W"),
    ]
    form_token = {
        "mixing_ratio":  "MIXING_RATIO",
        "mole_fraction": "MOLE_FRACTION",
        "molar_density": "MOLAR_DENSITY",
    }
    # EP's fourth gas has one limit, ``sr%lim_gas4``, read from the key
    # ``sr_lim_n2o`` (read_ini_rp.f90:170) whatever the gas is called: the
    # metadata may name its column ``n2o`` or ``gas4`` (-> FluxIT GAS4_<form>).
    for gas, ep_key in (("co2", "sr_lim_co2"), ("h2o", "sr_lim_h2o"),
                        ("ch4", "sr_lim_ch4"), ("n2o", "sr_lim_n2o"),
                        ("gas4", "sr_lim_n2o")):
        if gas not in species_present:
            continue
        mt = (species_measure_type.get(gas) or "mixing_ratio").lower()
        token = form_token.get(mt, "MIXING_RATIO")
        sr_map.append((ep_key, f"{gas.upper()}_{token}"))
    per_var: list[tuple[str, float]] = []
    for ep_key, base in sr_map:
        v = get_float(ep_proj, ep_key)
        if v is None:
            continue
        per_var.append((base, v))
    if not per_var:
        return
    # Use the most common value as `lim_default`, write overrides for the rest.
    counts: dict[float, int] = {}
    for _, v in per_var:
        counts[v] = counts.get(v, 0) + 1
    default_val = max(counts, key=counts.get)
    lines.append(f"despike_raw_data.vickers97.lim_default = {default_val:g}")
    for base, v in per_var:
        if v != default_val:
            lines.append(f"despike_raw_data.vickers97.lim.{base} = {v:g}")


def _absolute_limit_settings(ep_proj: dict, ep_md_section_gases: dict[str, str],
                             species_present: set[str],
                             lines: list[str]) -> None:
    """Append FluxIT absolute-limit overrides if EP test_al + filter_al are both set.

    ``ep_md_section_gases`` maps species name (``co2``/``h2o``/...) to the
    EP ``measure_type`` declared in the metadata file. We need it because
    the unit factor is different for ``molar_density`` vs mixing-ratio /
    mole-fraction columns (see ``_units.GAS_ABSLIM_FACTOR_*``).
    """
    if not (is_truthy(ep_proj.get("test_al")) and is_truthy(ep_proj.get("filter_al"))):
        return
    lines.append("filter_physical_thresholds = basic")
    # Wind speed (horizontal) — EP filters sqrt(u²+v²) > al_u_max.
    u_max = get_float(ep_proj, "al_u_max")
    if u_max is not None:
        lines.append(f"filter_physical_thresholds.max.WS = {u_max:g}")
    # Vertical wind |w|.
    w_max = get_float(ep_proj, "al_w_max")
    if w_max is not None:
        lines.append(f"filter_physical_thresholds.min.W = {-abs(w_max):g}")
        lines.append(f"filter_physical_thresholds.max.W = {abs(w_max):g}")
    # Sonic temperature: EP stores °C and adds 273.15 internally.
    t_min = get_float(ep_proj, "al_tson_min")
    t_max = get_float(ep_proj, "al_tson_max")
    if t_min is not None:
        lines.append(f"filter_physical_thresholds.min.T_SONIC = {t_min + 273.15:g}")
    if t_max is not None:
        lines.append(f"filter_physical_thresholds.max.T_SONIC = {t_max + 273.15:g}")
    # Per-gas limits — pick the right FluxIT base name based on the species
    # measure_type, and the right unit factor likewise. Only emit for
    # species that actually appear in the metadata. EP's fourth gas has one
    # pair of limits, ``al%gas4_min/max``, read from the keys ``al_n2o_min/max``
    # (read_ini_rp.f90:188-189) whatever the gas is called, and compared like
    # CH4's in µmol/mol (filter_dataset_for_physical_thresholds.f90:98-106): a
    # column the metadata names ``gas4`` (-> FluxIT GAS4_<form>) gets them too.
    for gas, ep_gas in (("co2", "co2"), ("h2o", "h2o"), ("ch4", "ch4"),
                        ("n2o", "n2o"), ("gas4", "n2o")):
        if gas not in species_present:
            continue
        lo = get_float(ep_proj, f"al_{ep_gas}_min")
        hi = get_float(ep_proj, f"al_{ep_gas}_max")
        if lo is None and hi is None:
            continue
        mt = (ep_md_section_gases.get(gas) or "").strip().lower() or "mixing_ratio"
        form_token = {
            "mixing_ratio":  "MIXING_RATIO",
            "mole_fraction": "MOLE_FRACTION",
            "molar_density": "MOLAR_DENSITY",
        }.get(mt, "MIXING_RATIO")
        factor = (GAS_ABSLIM_FACTOR_MD if mt == "molar_density" else GAS_ABSLIM_FACTOR_MR)[ep_gas]
        fluxit_base = f"{gas.upper()}_{form_token}"
        if lo is not None:
            lines.append(f"filter_physical_thresholds.min.{fluxit_base} = {lo * factor:.6g}")
        if hi is not None:
            lines.append(f"filter_physical_thresholds.max.{fluxit_base} = {hi * factor:.6g}")


def _qc_settings(ep_proj: dict, lines: list[str], log: cav.CaveatLog) -> None:
    qc_meth = get_str(ep_proj, "qc_meth", "0")
    statistical = any(is_truthy(ep_proj.get(f"test_{k}"))
                      for k in ("aa", "ar", "do", "ds", "ns", "sk", "tl"))
    if qc_meth in {"1", "2"} or statistical:
        lines.append("run_qc_tests = vitale20")
        cav.warn_qc_battery(log, qc_meth, statistical)
        if is_truthy(ep_proj.get("test_aa")):
            cav.warn_aoa(log)
    else:
        lines.append("run_qc_tests = none")


def _detrend_settings(ep_proj: dict, lines: list[str], log: cav.CaveatLog) -> None:
    meth = get_str(ep_proj, "detrend_meth", "0").strip()
    fluxit_method, side_key = _DETREND_MAP.get(meth, ("block", None))
    lines.append(f"detrend_raw_data = {fluxit_method}")
    if meth == "3":
        cav.warn_exponential_detrend(log)
    if side_key == "time_constant":
        tc = get_float(ep_proj, "timeconst")
        if tc is not None and tc > 0:
            lines.append(f"detrend_raw_data.time_constant = {tc:g}")


def _timelag_settings(ep_proj: dict, lines: list[str], log: cav.CaveatLog) -> None:
    meth = get_str(ep_proj, "tlag_meth", "0").strip()
    fluxit_method = _TLAG_MAP.get(meth, "none")
    lines.append(f"compensate_timelag = {fluxit_method}")
    if meth == "3":
        cav.warn_covmax_without_default(log)
    elif meth == "4":
        _timelag_optimization_settings(ep_proj, lines, log)


def _timelag_optimization_settings(ep_proj: dict, lines: list[str],
                                   log: cav.CaveatLog) -> None:
    """EddyPro's time-lag optimisation knobs -> ``compensate_timelag.optimized.*``.

    EddyPro reads them only when it optimises on the fly (``to_mode=1``,
    read_ini_rp.f90:448-563); otherwise it reads the lags from its own
    optimisation file, which FluxIT does not read. Carried: the subperiod
    (``to_subset``, ``to_start_*``/``to_end_*``) and the number of RH classes
    (``to_h2o_nclass`` -> ``rh_class_width``). The plausibility range, the
    minimum fluxes and user search windows have no FluxIT key: one caveat each.
    """
    pfx = "compensate_timelag.optimized."
    if get_str(ep_proj, "to_mode", "") != "1":
        cav.warn_timelag_optimization_file(log, get_str(ep_proj, "to_mode", ""),
                                           get_str(ep_proj, "to_file", ""))
        return
    # The subperiod: EddyPro compares to_start/to_end with the raw files' own
    # timestamps; FluxIT with the slots' UTC start times. The .eddypro does not
    # say which clock the files keep, so the dates are carried as written with
    # a warn, as the planar-fit window is.
    if get_str(ep_proj, "to_subset", "0") == "1":
        carried = []
        for which, default_t in (("start", "00:00"), ("end", "23:59")):
            date = get_str(ep_proj, f"to_{which}_date", "")
            if date:
                t = get_str(ep_proj, f"to_{which}_time", default_t) or default_t
                lines.append(f"{pfx}{which} = {date} {t}")
                carried.append((f"to_{which}_date", date))
                carried.append((f"to_{which}_time", t))
        if carried:
            cav.warn_timelag_optimization_period_timezone(log, carried)
    nclass_raw = get_str(ep_proj, "to_h2o_nclass", "")
    if nclass_raw:
        nclass = get_int(ep_proj, "to_h2o_nclass", 1)
        # EddyPro: more than one class -> classes floor(100/n) % wide; else
        # one population (read_ini_rp.f90:559-562, set_timelags.f90:73).
        if nclass <= 1:
            lines.append(f"{pfx}rh_class_width = 100")
        elif 100 % nclass == 0:
            lines.append(f"{pfx}rh_class_width = {100 // nclass}")
        else:
            cav.warn_timelag_optimization_rh_classes(log, nclass_raw)
    pg_range = get_str(ep_proj, "to_pg_range", "")
    if pg_range:
        cav.warn_timelag_optimization_plausibility_range(log, pg_range)
    flux_keys = ("to_co2_min_flux", "to_ch4_min_flux", "to_gas4_min_flux",
                 "to_le_min_flux")
    flux_set = [(k, get_str(ep_proj, k, "")) for k in flux_keys]
    flux_set = [(k, v) for k, v in flux_set if v]
    if flux_set:
        cav.warn_timelag_optimization_min_flux(log, flux_set)
    windows = []
    for gas in _TO_GASES:
        lo = get_float(ep_proj, f"to_{gas}_min_lag")
        hi = get_float(ep_proj, f"to_{gas}_max_lag")
        # EddyPro keeps a user window only when neither bound is below the
        # threshold (adjust_timelag_opt_settings.f90:86-103).
        if lo is not None and hi is not None and lo >= _TO_AUTO_LAG and hi >= _TO_AUTO_LAG:
            windows.append((f"to_{gas}_min_lag", get_str(ep_proj, f"to_{gas}_min_lag")))
            windows.append((f"to_{gas}_max_lag", get_str(ep_proj, f"to_{gas}_max_lag")))
    if windows:
        cav.warn_timelag_optimization_search_window(log, windows)


def _tilt_settings(ep_proj: dict, lines: list[str], log: cav.CaveatLog) -> None:
    meth = get_str(ep_proj, "rot_meth", "0").strip()
    fluxit_method, planar = _ROT_MAP.get(meth, _ROT_UNKNOWN)
    lines.append(f"correct_anemometer_tilt = {fluxit_method}")
    if meth not in _ROT_MAP:
        cav.warn_unknown_rotation(log, meth)
    if meth == "2":
        cav.warn_triple_rotation(log)
    if planar:
        _planar_fit_settings(ep_proj, lines, log, meth)


def _planar_fit_settings(ep_proj: dict, lines: list[str], log: cav.CaveatLog,
                         rot_meth: str) -> None:
    """EddyPro's planar-fit knobs -> ``correct_anemometer_tilt.planar_fit.*``.

    EddyPro fits one set of planes for a date window over equal-width
    sectors; fluxit's default splits the record where the sonic's metadata
    changes, so ``periods = whole`` is written to reproduce the source run.
    """
    pfx = "correct_anemometer_tilt.planar_fit."
    lines.append(f"{pfx}periods = whole")
    for ep_key, key in (("pf_u_min", "min_wind_speed"), ("pf_w_max", "max_abs_w"),
                        ("pf_min_num_per_sec", "min_slots"),
                        ("pf_north_offset", "sector_offset_deg")):
        val = get_str(ep_proj, ep_key, "").strip()
        if val:
            lines.append(f"{pfx}{key} = {val}")
    # The fit window: EddyPro reads pf_start/pf_end only when it fits on the
    # fly (pf_mode=1; otherwise it reads its planar-fit file, read_ini_rp.f90:
    # 420-424, 489) and then only with pf_subset=1 (read_ini_rp.f90:490-494,
    # eddypro-rp_main.f90:862-882), and compares them with the raw files' own
    # timestamps; FluxIT reads planar_fit.start/end as UTC
    # (planar_fit_assessment._parse_utc). The .eddypro does not say which
    # clock the files keep, so the dates are carried as written with a warn.
    if (get_str(ep_proj, "pf_mode", "").strip() == "1"
            and get_str(ep_proj, "pf_subset", "0").strip() == "1"):
        carried = []
        for ep_key, key in (("pf_start_date", "start"), ("pf_end_date", "end")):
            val = get_str(ep_proj, ep_key, "").strip()
            if val and val != "0":
                time_key = ep_key.replace("_date", "_time")
                t = get_str(ep_proj, time_key, "00:00").strip() or "00:00"
                lines.append(f"{pfx}{key} = {val} {t}")
                carried.append((ep_key, val))
                carried.append((time_key, t))
        if carried:
            cav.warn_planar_fit_period_timezone(log, carried)
    # Sectors: EP lists pf_sect_N_width / pf_sect_N_exclude. Equal widths map
    # onto n_sectors; anything else is a caveat, not a silent approximation.
    widths, excluded = [], []
    for n in range(1, 37):
        w = get_str(ep_proj, f"pf_sect_{n}_width", "").strip()
        if not w:
            break
        widths.append(float(w))
        if get_str(ep_proj, f"pf_sect_{n}_exclude", "0").strip() in {"1", "true"}:
            excluded.append(str(n))
    if widths:
        if len(set(widths)) == 1 and abs(sum(widths) - 360.0) < 1e-6:
            lines.append(f"{pfx}n_sectors = {len(widths)}")
            if excluded:
                lines.append(f"{pfx}exclude_sectors = {','.join(excluded)}")
        else:
            cav.warn_planar_fit_sectors(log, widths)
    cav.note_planar_fit(log, rot_meth)


def _ep_month_classes(ep_sa: dict, gas: str) -> dict[int, int] | None:
    """Translate EddyPro ``sa_<gas>_g<N>_start/stop`` (N = 1..12) into
    {month: class}. Group N covers months start..stop inclusive → class N;
    groups with start <= 0 are skipped; months covered by no group → class 0.
    Returns None when the gas defines no groups (keep fluxit's default)."""
    mapping: dict[int, int] = {}
    any_group = False
    for n in range(1, 13):
        start = get_int(ep_sa, f"sa_{gas}_g{n}_start", 0)
        if not start or start <= 0:
            continue
        stop = get_int(ep_sa, f"sa_{gas}_g{n}_stop", 0)
        hi = stop if stop and stop >= start else start
        any_group = True
        for m in range(start, hi + 1):
            if 1 <= m <= 12:
                mapping[m] = n
    if not any_group:
        return None
    return {m: mapping.get(m, 0) for m in range(1, 13)}


def _spectral_settings(ep_proj: dict, ep_sa: dict,
                       species_present: set[str],
                       lines: list[str], log: cav.CaveatLog,
                       fc_rh_fit: str = "eddypro",
                       ac_freq: float | None = None) -> None:
    hf_meth = get_str(ep_proj, "hf_meth", "0").strip()
    fluxit_method = _HF_METH_MAP.get(hf_meth, "none")
    lines.append(f"correct_spectral_attenuations = {fluxit_method}")
    # H and TAU: EddyPro gives them Moncrieff's analytic chain under every
    # hf_meth but massman_00, whose BPCF_Massman00 overwrites them
    # (bpcf_massman_00.f90:155-158) -- fluxit's anemometric key, which
    # otherwise follows the run-wide switch as moncrieff97 (D30).
    if fluxit_method == "massman00":
        lines.append("correct_spectral_attenuations.anemometric = massman00")

    # Low-frequency (high-pass) spectral correction — independent of hf_meth.
    # EP reads lf_meth (write_processing_project_variables.f90:239-245):
    #   0 -> 'none', 1 -> 'analytic' (theoretical high-pass, Moncrieff/Massman).
    # Operational ICOS configs run lf_meth=1; without this, FluxIT defaults to
    # `low_frequency = none` and skips the correction EP applies, ~1.5%
    # under-estimating fluxes at tall forests where low-frequency flux dominates.
    lf_meth = get_str(ep_proj, "lf_meth", "0").strip()
    lf_fluxit = {"0": "none", "1": "analytic"}.get(lf_meth)
    if lf_fluxit is None:
        lf_fluxit = "none"
        log.add(
            "warn", "Spectral corrections", code="lf-method-unsupported",
            ep_keys=("lf_meth",), ep_values=(lf_meth,),
            summary=f"EP lf_meth={lf_meth} has no FluxIT equivalent; "
                    "low-frequency correction set to none.",
            detail="FluxIT's low_frequency accepts none | analytic | moncrieff04. "
                   "The EP lf_meth value was unrecognised (EP defines only 0=none, "
                   "1=analytic), so no high-pass correction was configured. Set "
                   "flux_computation.correct_spectral_attenuations.low_frequency "
                   "manually if a correction is wanted.",
        )
    lines.append(f"correct_spectral_attenuations.low_frequency = {lf_fluxit}")

    if hf_meth == "2":
        cav.warn_horst07(log)
    elif hf_meth == "3":
        cav.warn_ibrom07(log)
    elif hf_meth == "6":
        log.add(
            "manual", "Spectral corrections", code="hf-method-custom",
            ep_keys=("hf_meth",), ep_values=("6",),
            summary="EP hf_meth=6 (custom) substituted with Moncrieff97.",
            detail="FluxIT has no equivalent of EP's user-supplied custom HF method.",
        )
    if fluxit_method == "in_situ":
        # Pull the per-gas fit ranges from EP's spectral assessment block.
        # Only emit for species actually present in the metadata.
        for gas in ("co2", "h2o", "ch4", "gas4"):
            if gas not in species_present:
                continue
            lo = get_float(ep_sa, f"sa_fmin_{gas}")
            hi = get_float(ep_sa, f"sa_fmax_{gas}")
            if lo is not None and hi is not None:
                lines.append(
                    f"correct_spectral_attenuations.in_situ.fit_range.{gas} = "
                    f"{lo:g}, {hi:g}"
                )
        # Horst & Lenschow 2009 correction. EP `horst_lens` enum
        # (read_ini_fcc.f90:155-161): 0/blank -> none, 1 -> full,
        # 2 -> cross_and_vertical.  FluxIT key:
        # `flux_computation.correct_spectral_attenuations.in_situ.horst_lenschow09`.
        hl_raw = get_str(ep_sa, "horst_lens", "0").strip()
        hl_map = {"0": "none", "1": "full", "2": "cross_and_vertical"}
        hl_fluxit = hl_map.get(hl_raw, "none")
        if hl_fluxit != "none":
            lines.append(
                f"correct_spectral_attenuations.in_situ.horst_lenschow09 = {hl_fluxit}"
            )
        # Sonic low-pass transfer function (`add_sonic_lptf`).  EP applies
        # an extra w-Ts deconvolution before in_situ integration when 1.
        # FluxIT key: `...in_situ.deconvolve_w_ts`, default false.
        if is_truthy(ep_sa.get("add_sonic_lptf")):
            lines.append(
                "correct_spectral_attenuations.in_situ.deconvolve_w_ts = true"
            )
        # HF noise. EP subtracts a linear high-frequency noise estimate above
        # `sa_hfn_<gas>_fmin` (per gas) before fitting the in-situ transfer
        # function. FluxIT's default (`psa_a21`) has no EP counterpart, so select
        # EP's `linear` method and carry the fmin. EP stores one fmin per gas;
        # FluxIT's `hfn_fmin` is single-valued, so use the present gases' common
        # value (CO2 if present) and warn if they disagree.
        hfn: dict[str, float] = {}
        for gas in ("co2", "h2o", "ch4", "gas4"):
            if gas not in species_present:
                continue
            v = get_float(ep_sa, f"sa_hfn_{gas}_fmin")
            if v is not None:
                hfn[gas] = v
        if hfn:
            fmin = hfn.get("co2", sorted(hfn.values())[0])
            pref = "correct_spectral_attenuations.in_situ."
            if any(v > 0 for v in hfn.values()):
                lines.append(f"{pref}hf_noise_method = linear")
                lines.append(f"{pref}hfn_fmin = {fmin:g}")
                # A noise-fit floor at or above Nyquist is degenerate: EP's
                # noise range runs from Nyquist to Nyquist. Common at 10 Hz
                # sites that set sa_hfn_h2o_fmin = 5.0. Faithfully translated,
                # but the resulting range is empty — flag it.
                if ac_freq and fmin >= ac_freq / 2.0:
                    log.add(
                        "warn", "Spectral corrections", code="hf-noise-above-nyquist",
                        ep_keys=("sa_hfn_*_fmin",), ep_values=(f"{fmin:g}",),
                        summary=f"HF-noise floor hfn_fmin={fmin:g} Hz is at/above "
                                f"Nyquist ({ac_freq / 2.0:g} Hz at {ac_freq:g} Hz "
                                "acquisition); the noise-fit range is degenerate.",
                        detail="EddyPro fits the HF noise from hfn_fmin to "
                               "Nyquist; with hfn_fmin >= Nyquist that band is "
                               "empty, so no noise is subtracted. fluxit inherits "
                               "the same degenerate range. Lower hfn_fmin (or set "
                               f"{pref}hf_noise_method = none) if noise "
                               "subtraction was intended.",
                    )
            else:
                # sa_hfn_*_fmin = 0 → EP applies no HF-noise subtraction.
                lines.append(f"{pref}hf_noise_method = none")
            if len(set(hfn.values())) > 1:
                log.add(
                    "warn", "Spectral corrections", code="hf-noise-per-gas",
                    ep_keys=tuple(f"sa_hfn_{g}_fmin" for g in hfn),
                    ep_values=tuple(f"{v:g}" for v in hfn.values()),
                    summary="EP has a per-gas HF-noise fmin; FluxIT uses a single "
                            f"hfn_fmin. Used {fmin:g} Hz.",
                    detail=f"Per-gas sa_hfn_*_fmin: {hfn}. If the gases need "
                           "different noise cut-offs, run the assessment per gas.",
                )

        pref = "correct_spectral_attenuations.in_situ."

        # Low-flux Ibrom-fallback thresholds, in EP's Flux0 currency
        # (bpcf_fratini_12.f90:205-223): EP falls back to Ibrom when
        # |H| < sa_min_un_h OR the gas's own uncorrected flux < sa_min_un_<gas>.
        # FluxIT historically thresholded covariances (much laxer, different slots).
        un_h = get_float(ep_sa, "sa_min_un_h")
        if un_h is not None:
            lines.append(f"{pref}min_un_H = {un_h:g}")          # W/m²
        un_le = get_float(ep_sa, "sa_min_un_le")
        if un_le is not None:
            lines.append(f"{pref}min_un_LE = {un_le:g}")        # W/m²
        # Per-gas molar-flux thresholds → FluxIT's SI mol/m²/s (×1e-6). CO2, CH4 and
        # gas4 are all compared in µmol/m²/s inside EddyPro: co2's Flux0 is
        # native µmol/m²/s, and ch4/gas4 are scaled ×1e-3 into µmol/m²/s on read
        # (read_ex_record.f90:313) before bpcf_fratini_12.f90 tests them against
        # the unscaled sa_min_un_<gas> (read_ini_fcc.f90:277-279). So one ×1e-6
        # is correct for all three. H2O uses LE (above), not a molar threshold.
        for gas in ("co2", "ch4", "gas4"):
            if gas not in species_present:
                continue
            v = get_float(ep_sa, f"sa_min_un_{gas}")
            if v is None:
                continue
            lines.append(f"{pref}min_un_gas_flux.{gas} = {v * 1e-6:g}")

        # Ensemble-QA thresholds that otherwise fall back to FluxIT defaults and
        # change which slots enter the ensembles.
        #   u* gate (cospectra_qaqc.f90:114): EP sa_min_un_ustar; FluxIT min_ustar=0.1.
        un_ust = get_float(ep_sa, "sa_min_un_ustar")
        if un_ust is not None:
            lines.append(f"{pref}min_ustar = {un_ust:g}")
        #   minimum samples per RH/month class: EP sa_min_smpl; FluxIT default 20.
        min_smpl = get_int(ep_sa, "sa_min_smpl", 0)
        if min_smpl > 0:
            lines.append(f"{pref}min_samples_per_class = {min_smpl}")

        # ── Spectra selection (eddypro parity) ──
        # The selection MODE is set once, globally, via [compatibility] mode =
        # eddypro (emitted below) — it drives the ensemble selection, the
        # railed-fc band-pass and the degraded-covariance DC bin together. Here
        # we only write the per-species covariance GATES that eddypro selection
        # needs. EddyPro thresholds are FLUXES; the FluxIT ensemble gates are
        # COVARIANCES, related by nominal constants (air molar density
        # ρ≈41.6 mol/m³; ρ·cp≈1200 J/m³K; H2O ρ·MW·λ≈1.83e6). Approximate —
        # validate/tune on the cluster.
        # EddyPro applies sa_min_smpl per BIN (normalize_mean_spectra_cospectra
        # .f90:54), not only per class.
        if min_smpl > 0:
            lines.append(f"{pref}min_samples_per_bin = {min_smpl}")
        _RHO_MOLAR = 41.6      # mol/m³, nominal air molar density
        _RHO_CP = 1200.0       # J/(m³·K), nominal ρ·cp
        _H2O_FAC = 1.83e6      # ρ·MW_H2O·λ, W/m² per (mol/mol·m/s)
        # Sensible-heat covariance gate from sa_min_un_h / sa_max_h (W/m²).
        if un_h is not None:
            lines.append(f"{pref}min_cov_w_Ts = {un_h / _RHO_CP:g}")
        max_h = get_float(ep_sa, "sa_max_h")
        if max_h is not None:
            lines.append(f"{pref}max_cov_w_Ts = {max_h / _RHO_CP:g}")
        # Per-species gas covariance gates — BOTH bounds, each from its OWN
        # EddyPro flux thresholds. A single co2 branch would leave every other
        # species on co2's scalar gate: its min (co2's, tuned for co2) can exceed
        # a species' own max, crossing the bounds and emptying that assessment
        # (H2O via a too-low max, CH4/N2O via a 200× too-high min). EP's gas4 is
        # fluxit's n2o; H2O gates on LE (W/m²), the rest on µmol/m²/s.
        _gas_keys = {
            "co2": ("sa_min_un_co2", "sa_max_co2", 1e-6 / _RHO_MOLAR),
            "ch4": ("sa_min_un_ch4", "sa_max_ch4", 1e-6 / _RHO_MOLAR),
            "n2o": ("sa_min_un_gas4", "sa_max_gas4", 1e-6 / _RHO_MOLAR),
            "h2o": ("sa_min_un_le", "sa_max_le", 1.0 / _H2O_FAC),
        }
        for gas, (kmin, kmax, fac) in _gas_keys.items():
            if gas not in species_present:
                continue
            vmin = get_float(ep_sa, kmin)
            if vmin is not None:
                lines.append(f"{pref}min_cov_w_gas.{gas} = {vmin * fac:g}")
            vmax = get_float(ep_sa, kmax)
            if vmax is not None:
                lines.append(f"{pref}max_cov_w_gas.{gas} = {vmax * fac:g}")
        # Scalar fallback (any species without explicit EP thresholds), from CO2.
        if "co2" in species_present:
            un_co2 = get_float(ep_sa, "sa_min_un_co2")
            if un_co2 is not None:
                lines.append(f"{pref}min_cov_w_gas = {un_co2 * 1e-6 / _RHO_MOLAR:g}")
            max_co2 = get_float(ep_sa, "sa_max_co2")
            if max_co2 is not None:
                lines.append(f"{pref}max_cov_w_gas = {max_co2 * 1e-6 / _RHO_MOLAR:g}")
        # u* upper bound (sa_max_ustar, m/s — same units, no conversion).
        max_ust = get_float(ep_sa, "sa_max_ustar")
        if max_ust is not None:
            lines.append(f"{pref}max_ustar = {max_ust:g}")

        # hf_correct_ghg_ba / hf_correct_ghg_zoh: EddyPro reads these LI-7550
        # ANALOG-signal filter flags (block averaging / zero-order hold in the
        # instrument electronics — NOT the 30-min block-average high-pass) from
        # the ini but then hardcodes both to .false.
        # (write_processing_project_variables.f90:293-294), so
        # bpcf_fratini_12.f90:152-162 resets those TFs to 1 and the flags never
        # take effect. Not translating them therefore matches EddyPro exactly —
        # informational only.
        ba_raw = get_str(ep_proj, "hf_correct_ghg_ba", "1").strip()
        zoh_raw = get_str(ep_proj, "hf_correct_ghg_zoh", "1").strip()
        log.add(
            "info", "Spectral corrections", code="sonic-tf-flags",
            ep_keys=("hf_correct_ghg_ba", "hf_correct_ghg_zoh"),
            ep_values=(ba_raw, zoh_raw),
            summary="EP's BA/ZOH sonic-TF flags are read from the ini but "
                    "EddyPro hardcodes both to false "
                    "(write_processing_project_variables.f90:293-294), so they "
                    "never take effect. Not translating them matches EddyPro.",
            detail="These are the LI-7550's analog block-averaging and "
                   "zero-order-hold low-pass filters, not the 30-min "
                   "block-average high-pass. Because EddyPro forces both flags "
                   "false, bpcf_fratini_12.f90:152-162 resets ba_sonic/ba_irga/"
                   "zoh_sonic to 1.0 regardless of the .eddypro value, so "
                   f"hf_correct_ghg_ba={ba_raw}/zoh={zoh_raw} has no effect "
                   "in either code.",
        )

        # H2O fc(RH) fit method (Part A). ep2fluxit defaults to 'eddypro' to
        # reproduce the source run; the --fc-rh-fit override lets a user
        # migrating to fluxit pick fluxit's own 'log_lnis' instead.
        method = (fc_rh_fit or "eddypro").strip().lower()
        lines.append(f"{pref}fc_rh_fit = {method}")
        if method == "eddypro":
            # No site-specific magnitude here: ep2fluxit converts the .eddypro
            # config, not the assessment, so it can't compute this site's own
            # decay. The severity varies widely across sites (ICOS 35-site
            # median EP-fitted/per-class fc ≈ 0.41; FR-Fon 0.05 is among the
            # worst, IT-Ren 0.97 / IT-BCi 1.16 barely differ).
            log.add(
                "warn", "Spectral corrections", code="h2o-fc-rh-eddypro-fit",
                ep_keys=("hf_meth",), ep_values=(hf_meth,),
                summary="H2O fc(RH) uses EddyPro's linear-residual fit, which "
                        "tends to under-predict fc at high humidity. Selected "
                        "for parity with the source run.",
                detail="EddyPro fits fc(RH)=exp(A·(RH/100)²+B·(RH/100)+C) with a "
                       "linear residual dominated by the low-RH, high-fc classes, "
                       "so it under-weights the high-RH tail — the size of the "
                       "effect is site-specific. Anyone MIGRATING to fluxit "
                       "(rather than testing against this run) should use "
                       f"fluxit's own method: {pref}fc_rh_fit = log_lnis.",
            )

        # CO2/CH4/gas4 month classes (Part B.3). EP groups (read_ini_fcc.f90):
        # sa_<gas>_g<N>_start..stop → class N over those months. fluxit uses one
        # month_class_map for all non-sorbing gases; translate CO2's groups
        # (caveat if CH4/gas4 differ). Emit only when non-trivial (>1 class); a
        # single 1–12 group is fluxit's default {m: 0} and needs nothing.
        month_class = _ep_month_classes(ep_sa, "co2")
        if month_class and len(set(month_class.values())) > 1:
            for m in range(1, 13):
                lines.append(f"{pref}month_class.{m} = {month_class[m]}")
            for g in ("ch4", "gas4"):
                if g in species_present and _ep_month_classes(ep_sa, g) not in (None, month_class):
                    log.add(
                        "warn", "Spectral corrections", code="spectral-month-groups",
                        ep_keys=(f"sa_{g}_g1_start",), ep_values=(get_str(ep_sa, f"sa_{g}_g1_start"),),
                        summary=f"EP {g} spectral month groups differ from CO2's; "
                                "fluxit uses one month_class_map for all "
                                "non-sorbing gases (CO2's was translated).",
                        detail="fluxit classifies non-sorbing gases by a single "
                               "month→class map, so per-gas EP month groups "
                               "cannot all be represented. Only CO2's were used.",
                    )
    # Burba correction
    if is_truthy(ep_proj.get("bu_corr")):
        cav.warn_burba(log, "1")


def _wpl_settings(ep_proj: dict, lines: list[str]) -> None:
    wpl = get_str(ep_proj, "wpl_meth", "0").strip()
    if wpl in {"", "0"}:
        lines.append("compensate_density_fluctuations = none")
    else:
        lines.append("compensate_density_fluctuations = true")


def _drift_settings(ep_proj_section: dict, log: cav.CaveatLog) -> None:
    nonzero = [k for k, v in ep_proj_section.items()
               if k.startswith("drift_") and not k.endswith("_date")
               and (str(v).strip() not in ("", "0", "0.0"))]
    if nonzero:
        cav.warn_drift_correction(log, nonzero)


def _wd_filter_settings(ep_proj: dict, log: cav.CaveatLog, lines: list[str]) -> None:
    """EP doesn't have a per-sector wind-direction filter in the .eddypro file
    (it lives in the GUI's per-run options table). The most common EP user
    workflow uses the planar-fit sector exclusions (``pf_sect_*``) — those
    are not equivalent to a FluxIT wind-direction filter. We emit a comment.
    """
    pf_sectors = [k for k in ep_proj if k.startswith("pf_sect_") and k.endswith("_exclude")
                  and is_truthy(ep_proj.get(k))]
    if pf_sectors:
        log.add(
            "warn", "Wind direction", code="planar-fit-sector-exclusions",
            ep_keys=tuple(pf_sectors),
            ep_values=("1",) * len(pf_sectors),
            summary="EP planar-fit sector exclusions detected; not the same as a WD filter.",
            detail=(
                "EP `pf_sect_N_exclude=1` excludes a wind-direction sector from the "
                "planar-fit yaw/pitch *fit only* (the slot is still processed). FluxIT's "
                "`raw.filter_wind_direction.ranges` excludes whole slots from processing. "
                "If you intended to filter by wind direction at processing time, set the "
                "ranges manually."
            ),
        )


# ─────────────────────────────────────────────────────────────────────
# Main driver
# ─────────────────────────────────────────────────────────────────────
def convert_eddypro(ep_eddypro_path: str | pathlib.Path,
                    *,
                    site_id_override: str | None = None,
                    metadata_path_override: str | None = None,
                    species_to_handle: dict[str, str] | None = None,
                    species_measure_type: dict[str, str] | None = None,
                    column_index_to_label: dict[int, str] | None = None,
                    fluxit_metadata_filename: str | None = None,
                    fluxit_biomet_data_filename: str | None = None,
                    fluxit_changes_filename: str | None = None,
                    start_override: str | None = None,
                    end_override: str | None = None,
                    fc_rh_fit: str = "eddypro",
                    sampling_frequency_hz: float | None = None,
                    out_dir: pathlib.Path | None = None
                    ) -> ProjectConvertResult:
    """Convert the EP project file at ``ep_eddypro_path`` to a FluxIT project INI.

    Optional inputs from a prior metadata conversion let the project file
    use the right species→handle routing for absolute-limit overrides and
    point at the correct FluxIT metadata path.
    """
    p = pathlib.Path(ep_eddypro_path)
    sections = read_ep_ini(p)
    log = cav.CaveatLog()

    # EP key names are unique across sections (no collisions). Flatten so a
    # single ``proj`` dict gives every setting regardless of which
    # ``[RawProcess_*]`` section it lives in. The ``[Project]`` and
    # ``[FluxCorrection_SpectralAnalysis_General]`` sections are handled
    # alongside the flattened core for the same reason.
    proj: dict[str, str] = {}
    for sec_name, sec_body in sections.items():
        proj.update(sec_body)

    drift = sections.get("RawProcess_DriftCorrection", {})
    sa = sections.get("FluxCorrection_SpectralAnalysis_General", {})

    site_id = site_id_override or get_str(proj, "project_id") or p.stem
    species_to_handle = species_to_handle or {}
    species_measure_type = species_measure_type or {}
    species_present = set(species_to_handle)
    column_index_to_label = column_index_to_label or {}

    # ── [project] ─────────────────────────────────────────────────────
    project_lines = ["[project]"]
    project_lines.append(f"id = {site_id}")
    title = get_str(proj, "project_title")
    if title and title != site_id:
        project_lines.append(f"; title (from EP project_title): {title}")
    file_template = _convert_file_template(get_str(proj, "file_prototype"))
    if file_template:
        project_lines.append(f"file_name_template = {file_template}")
    # Processing window. EP's pr_start/pr_end are meaningful only when
    # pr_subset=1; with pr_subset=0 EP processes the entire dataset and
    # those dates are placeholders (often 2000-01-01 → a far-past stamp).
    # Translated literally they would exclude every real slot and FluxIT would
    # process nothing. An explicit override from the caller (e.g. a reuse-EP
    # window pinned from the fluxnet TIMESTAMP_END range) is the single
    # source of truth and always wins.
    if start_override or end_override:
        if start_override:
            project_lines.append(f"start_date = {start_override}")
        if end_override:
            project_lines.append(f"end_date = {end_override}")
    elif is_truthy(proj.get("pr_subset")):
        start_iso = join_date_time(get_str(proj, "pr_start_date"),
                                   get_str(proj, "pr_start_time"))
        end_iso = join_date_time(get_str(proj, "pr_end_date"),
                                 get_str(proj, "pr_end_time"))
        if start_iso:
            project_lines.append(f"start_date = {start_iso}")
        if end_iso:
            project_lines.append(f"end_date = {end_iso}")
    # else: pr_subset=0/absent and no override → omit → FluxIT processes all raw.

    # ── [metadata] ────────────────────────────────────────────────────
    md_lines = ["[metadata]"]
    base_md = metadata_path_override or fluxit_metadata_filename or get_str(proj, "proj_file")
    if base_md:
        md_lines.append(f"base_file = {base_md}")
    if is_truthy(proj.get("use_dyn_md_file")):
        if fluxit_changes_filename:
            md_lines.append(f"changes.path = {fluxit_changes_filename}")
            md_lines.append("changes.format = wide")
        else:
            log.add(
                "warn", "Dynamic metadata", code="dynamic-metadata-referenced",
                ep_keys=("use_dyn_md_file", "dyn_metadata_file"),
                ep_values=("1", get_str(proj, "dyn_metadata_file")),
                summary="EP dynamic metadata file referenced; convert it separately and wire it in.",
                detail=(
                    "Run `python -m fluxit.ep2fluxit --dynamic-metadata <file>` to generate the "
                    "FluxIT-format CSV, then point [metadata] changes.path at it."
                ),
            )

    # ── [io] ──────────────────────────────────────────────────────────
    io_lines = ["[io]"]
    raw_dir = get_str(proj, "data_path")
    if raw_dir:
        io_lines.append(f"raw_data_dir = {raw_dir}")
    out_dir_val = get_str(proj, "out_path")
    # Pin the store explicitly, next to the output (writable), NOT next to the
    # raw data. Otherwise fluxit defaults store_dir to <raw_data_dir>.fluxit —
    # and the operational layout reads raw data from a read-only archive, so
    # onboarding dies with PermissionError. Prefer a `store/` sibling of the
    # output dir; fall back to the ep2fluxit bundle dir when EP set no out_path.
    store_dir_val = None
    if out_dir_val:
        io_lines.append(f"output_dir = {out_dir_val}")
        store_dir_val = _beside(out_dir_val, "store")
    elif out_dir is not None:
        store_dir_val = str(pathlib.Path(out_dir) / "store")
    if store_dir_val:
        io_lines.append(f"store_dir = {store_dir_val}")
    # EP missing-data sentinel (`err_label`, default -9999.0) -> FluxIT `io.missing_values`.
    err_label = get_str(proj, "err_label")
    if err_label:
        io_lines.append(f"missing_values = {err_label}")

    # ── [biomet] ──────────────────────────────────────────────────────
    # EP `use_biom`: 0 = none, 1 = embedded in GHG, 2 = external file,
    # 3 = external folder. See write_processing_project_variables.f90:188.
    biomet_lines = ["[biomet]"]
    # Comment block explaining the two independent knobs that biomet exposes,
    # so the generated file is self-documenting.
    biomet_lines.append(
        "; enabled          - read biomet CSV and report TA/PA/RH/RG/... on output\n"
        "; use_for_td.{VAR} - use biomet TA/PA/RH for thermodynamics, PER VARIABLE.\n"
        ";                    false keeps biomet on the output but computes that\n"
        ";                    variable from EC-derived data (sonic T humidity-\n"
        ";                    corrected, P from the barometric formula, RH from\n"
        ";                    H2O & es). Flip to true for measured biomet instead.\n"
        "; Ingestion (enabled) and TD use (use_for_td) are independent knobs."
    )
    use_biom_raw = get_str(proj, "use_biom", "0")
    try:
        use_biom = int(float(use_biom_raw))
    except ValueError:
        use_biom = 1 if is_truthy(use_biom_raw) else 0
    if use_biom > 0 or fluxit_biomet_data_filename:
        biomet_lines.append("enabled = true")
        biom_file = get_str(proj, "biom_file")
        biom_dir = get_str(proj, "biom_dir")
        # EP can write its biomet output to the same name a user later uses
        # as biomet input (`eddypro_<id>_biomet_<ts>_adv.csv`). Detect that.
        # The header signature is `date,time,DOY,...` with a units row of
        # bracketed tokens — that is *EP output*, not valid as EP biomet input.
        if fluxit_biomet_data_filename:
            # A biomet *data* CSV was converted to ICOS L2 alongside this
            # project (via --biomet-data). Point FluxIT at the converted file:
            # it is in FluxIT's schema, unlike the raw EP `biom_file`.
            biomet_lines.append(f"data_path = {fluxit_biomet_data_filename}")
        elif use_biom == 3 and biom_dir:
            biomet_lines.append(f"data_dir = {biom_dir}")
        elif use_biom == 2 and biom_file:
            _check_ep_output_biomet(biom_file, log)
            biomet_lines.append(f"data_path = {biom_file}")
        elif use_biom == 1:
            log.add(
                "manual", "Biomet", code="biomet-embedded",
                ep_keys=("use_biom",), ep_values=(use_biom_raw,),
                summary="EP use_biom=1 (embedded biomet inside GHG file); FluxIT needs an external CSV.",
                detail=(
                    "EP can read biomet variables from inside an L1 .ghg archive. "
                    "FluxIT needs a separate biomet CSV. Extract the biomet data "
                    "from the GHG files manually, then point [biomet] data_path or "
                    "data_dir at it."
                ),
            )
        # The ICOS-L2 biomet reader (fluxit.biomet) needs no biomet metadata
        # INI, no input_timestamp_ref (it reads TIMESTAMP_START/END from the
        # L2 CSV directly), and no [vid.*]/profile — those keys were retired
        # with the legacy multi-profile reader. Emit only what it consumes.
        biomet_lines.append("missing_values = -9999")
        # Per-variable TD source. EP's biom_ta/biom_pa/biom_rh are column
        # selectors: -1 (or unset) means the variable is NOT mapped, so EP
        # computes it from EC/cell data even with a biomet file attached; a
        # non-negative index means EP takes it from biomet. Mirror that exactly
        # and per variable — collapsing use_biom into a single global switch
        # would wrongly force all three from biomet (the LE/FC ~1-4% bias we
        # hit on BE-Bra) and cannot represent "TA from biomet, PA/RH computed".
        # Emit all three explicitly so the translation is self-documenting and
        # robust to a future change of the global default.
        td_src: list[tuple[str, str]] = []
        for var, key in (("TA", "biom_ta"), ("PA", "biom_pa"), ("RH", "biom_rh")):
            mapped = _biom_selector_mapped(get_str(proj, key))
            biomet_lines.append(f"use_for_td.{var} = {'true' if mapped else 'false'}")
            td_src.append((var, "biomet" if mapped else "computed"))
        log.add(
            "info", "Biomet", code="thermodynamic-sources",
            ep_keys=("biom_ta", "biom_pa", "biom_rh"),
            ep_values=(get_str(proj, "biom_ta"), get_str(proj, "biom_pa"),
                       get_str(proj, "biom_rh")),
            summary=("Thermodynamic source per variable — "
                     + ", ".join(f"{v}: {s}" for v, s in td_src)
                     + " (biomet still reaches the output regardless)."),
            detail=(
                "EP uses a biomet column for a TD variable only when its selector "
                "(biom_ta/biom_pa/biom_rh) is set; -1 means unmapped and EP "
                "computes that variable from EC/cell data. FluxIT mirrors this via "
                "biomet.use_for_td.{TA,PA,RH}. Set any to true to use measured "
                "biomet instead — arguably better science, but it diverges from "
                "what this EP run did."
            ),
        )
    else:
        biomet_lines.append("enabled = false")

    # ── [time] ────────────────────────────────────────────────────────
    time_lines = ["[time]"]
    avrg = get_int(proj, "avrg_len", 30)
    if avrg <= 0:
        avrg = 30
    time_lines.append(f"slot_minutes = {avrg}")

    # ── [runtime] / [output] / [units] ────────────────────────────────
    runtime_lines = ["[runtime]", "num_workers = 8", "retries = 1"]
    output_lines = ["[output]",
                    f"dynamic_filename_pattern = fluxit__${{id}}__${{now}}__output.csv"]
    units_lines = ["[units]", "enabled = true", "output_profile = FLUXNET"]

    # ── [raw] ─────────────────────────────────────────────────────────
    raw_lines = ["[raw]"]
    # mag_dec lives in [RawProcess_General] but is really a Site property.
    # We pulled it via the flattened proj dict; surface it for user attention.
    mag_dec = get_float(proj, "mag_dec")
    if mag_dec is not None and mag_dec != 0.0:
        log.add(
            "info", "Site", code="magnetic-declination", subject="Site.magnetic_offset",
            ep_keys=("mag_dec",), ep_values=(str(mag_dec),),
            summary="EP mag_dec is non-zero; copy it to [Site] magnetic_offset in the metadata file.",
        )
    max_lack = get_float(proj, "max_lack")
    if max_lack is not None:
        raw_lines.append(f"max_missing_percent = {max_lack:g}")
    # EP custom flag1..flag10 columns: convert to per-VID ``diag_rule``
    # advice (the user must edit the metadata file). Setting FluxIT's own
    # ``filter_diagnostic_flags`` mode depends on whether the user is
    # expected to declare any rules — if any custom flag was active, switch
    # to ``basic`` and emit caveats, otherwise keep ``none`` for parity
    # with the existing CSV-input convention.
    flag_diag_active = _translate_custom_flags(proj, column_index_to_label, log)
    if flag_diag_active:
        raw_lines.append("filter_diagnostic_flags = basic")
    else:
        raw_lines.append("filter_diagnostic_flags = none")
    raw_lines.append("adjust_anemometer_coordinates = true")
    _absolute_limit_settings(proj, species_measure_type, species_present, raw_lines)
    if not is_truthy(proj.get("test_al")) or not is_truthy(proj.get("filter_al")):
        # If only one of the two is set, EP does nothing — emit none and warn.
        if is_truthy(proj.get("test_al")) ^ is_truthy(proj.get("filter_al")):
            log.add(
                "info", "Filtering", code="angle-filter-inert",
                ep_keys=("test_al", "filter_al"),
                ep_values=(get_str(proj, "test_al"), get_str(proj, "filter_al")),
                summary="EP requires both test_al and filter_al = 1 to filter; only one was set, so EP did nothing.",
            )
        if "filter_physical_thresholds" not in "\n".join(raw_lines):
            raw_lines.append("filter_physical_thresholds = none")
    _despike_settings(proj, species_present, species_measure_type, raw_lines)
    _qc_settings(proj, raw_lines, log)
    raw_lines.append("interpolate_gaps = none")
    _detrend_settings(proj, raw_lines, log)
    _timelag_settings(proj, raw_lines, log)
    _tilt_settings(proj, raw_lines, log)
    _wd_filter_settings(proj, log, raw_lines)
    raw_lines.append("stats.method = basic")
    raw_lines.append("stats_exclude = SA_DIAG,GA_DIAG")

    # ── [flux_computation] ────────────────────────────────────────────
    flux_lines = ["[flux_computation]"]
    _wpl_settings(proj, flux_lines)
    _spectral_settings(proj, sa, species_present, flux_lines, log,
                       fc_rh_fit=fc_rh_fit, ac_freq=sampling_frequency_hz)
    flux_lines.append("barometric_pressure_formula = campbell_norman")

    # ── [onboarding] ──────────────────────────────────────────────────
    # EddyPro's spectral estimation (one full-record FFT, its tapering window
    # tap_win, its bin count nbins) has no FluxIT counterpart to carry it to:
    # the reduction's spectra are the recipe's (Welch, Hann, 100 bins;
    # reduce.SPECTRAL_REPRESENTATION, fluxit-111), so that an assessment does
    # not depend on one pipeline's settings. Said once, as a caveat.
    onboarding_lines = ["[onboarding]"]
    _note_spectral_estimation(proj, log)
    # FluxIT hardcodes block-average detrending before the spectral FFT
    # (onboard_products.py). EP's detrend_meth=0 (block average) matches; any
    # other value would be a silent low-frequency mismatch, so flag it.
    detrend_meth = get_str(proj, "detrend_meth", "0").strip()
    if detrend_meth not in ("", "0"):
        log.add(
            "warn", "Spectral estimation", code="spectra-detrend",
            ep_keys=("detrend_meth", "timeconst"),
            ep_values=(detrend_meth, get_str(proj, "timeconst")),
            summary=f"EP detrend_meth={detrend_meth} for spectra, but FluxIT "
                    "hardcodes block-average detrending before the FFT.",
            detail="FluxIT always removes the slot mean (block average) before the "
                   "spectral FFT; EP used linear/running-mean detrending, so "
                   "the onboarded spectra will differ at low frequencies. No FluxIT "
                   "knob exposes the FFT detrend yet.",
        )

    # ── Drift correction caveats ──────────────────────────────────────
    _drift_settings(drift, log)

    # ── [compatibility] ───────────────────────────────────────────────
    # ep2fluxit exists to reproduce a source EddyPro run, so it pins the master
    # parity switch. This one mode sets the defaults for ensemble selection,
    # the railed-fc band-pass and the degraded-covariance DC bin; each stays
    # individually overridable, and the assessment prints a manifest of what it
    # set and what (if anything) was overridden.
    compatibility_lines = ["[compatibility]", "mode = eddypro"]

    # ── Misc plumbing ─────────────────────────────────────────────────
    plugin_lines = ["[plugins.r]", "[plugins.python]"]
    reuse_lines = ["[reuse]"]
    log_lines = ["[logging]", "mode = dev"]

    # ── Assemble ──────────────────────────────────────────────────────
    blocks = [
        cav.render_inline_block(log, source=str(p)),
        "\n".join(project_lines),
        "\n".join(md_lines),
        "\n".join(io_lines),
        "\n".join(biomet_lines),
        "\n".join(time_lines),
        "\n".join(runtime_lines),
        "\n".join(output_lines),
        "\n".join(units_lines),
        "\n".join(raw_lines),
        "\n".join(flux_lines),
        "\n".join(onboarding_lines),
        "\n".join(compatibility_lines),
        "\n".join(plugin_lines),
        "\n".join(reuse_lines),
        "\n".join(log_lines),
    ]
    text = "\n\n".join(b for b in blocks if b).rstrip() + "\n"

    return ProjectConvertResult(text=text, log=log)
