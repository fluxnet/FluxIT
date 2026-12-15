"""EP→FluxIT instrument-model translation and type detection.

EP encodes instrument model strings as ``<base>_<digit>`` (e.g.,
``hs_50_1``, ``li7200_1``); ``retrieve_sensor_params.f90:48`` strips
``len_trim - 2`` characters (the trailing underscore and one digit) when
looking up factory specs. We replicate that rule and then normalise the
result through FluxIT's instrument resolver
(:mod:`fluxit.instruments`), which is case- and separator-insensitive.

EP type detection: EP doesn't store an explicit ``type``. We infer from
manufacturer + presence of tube fields:

* ``manufacturer`` ∈ {``gill``, ``campbell``, ``metek``, ``rmyoung``,
  ``rm young``, ``young``} ⇒ anemometer
* ``manufacturer`` ∈ {``licor``, ``li-cor``, ``picarro``, ``los gatos``,
  ``aerodyne``, ``healthy photon``, ``miro``} ⇒ gas analyzer
* IRGASON / EC150 / LI-720 ⇒ integrated
"""
from __future__ import annotations

# Manufacturer aliases that classify the instrument type.
_MFR_ANEMOMETER = {
    "gill", "campbell", "campbell scientific", "metek",
    "rmyoung", "rm young", "young", "rm_young",
}
_MFR_GAS_ANALYZER = {
    "licor", "li-cor", "li_cor", "li cor",
    "picarro", "los gatos", "los_gatos", "los gatos research",
    "aerodyne", "healthy photon", "healthy_photon", "miro",
}
# Models that are *integrated* sonics+IRGAs (sonic head + open/enclosed gas).
_INTEGRATED_MODELS = {"irgason", "ec150", "li720", "li-720", "li_720"}


def _strip_ep_suffix(model: str) -> str:
    """Strip EP's trailing ``_<digit>`` revision tag.

    EP source: ``model(1:len_trim - 2)`` in ``retrieve_sensor_params.f90``,
    which removes the last two characters when they are an underscore +
    one digit. We match that behaviour but also accept multi-digit
    suffixes (defensive — EP only uses single digits in practice).
    """
    s = (model or "").strip()
    if not s:
        return s
    # Find the rightmost underscore. If the tail after it is all digits,
    # drop the underscore + tail.
    idx = s.rfind("_")
    if idx >= 0 and idx + 1 < len(s) and s[idx + 1:].isdigit():
        return s[:idx]
    return s


def map_ep_model(ep_model: str) -> str:
    """Translate EP model token to the FluxIT ``model`` string.

    The FluxIT resolver normalises ``-``/``_``/space and is case-insensitive,
    so ``hs_50`` and ``HS-50`` resolve to the same DB entry. We return a
    lower-cased, hyphenated form for readability in generated INI files.
    """
    base = _strip_ep_suffix(ep_model).lower()
    return _EP_MODEL_ALIASES.get(base, base)


# EP model tokens whose FluxIT registry entry carries another name.
_EP_MODEL_ALIASES = {
    "usoni3_cage_mp": "usonic3_mp",       # METEK uSonic-3 Cage MP  -> [sa.usonic3_mp]
    "usoni3_classa_mp": "usonic3_classa",  # METEK uSonic-3 Class A  -> [sa.usonic3_classa]
    "usa1_standard": "usa1",               # METEK USA-1 Standard    -> [sa.usa1]
}


def detect_ep_instrument_type(ep_block: dict[str, str]) -> str:
    """Return ``anemometer``, ``gas_analyzer``, or ``integrated``.

    ``ep_block`` is the per-instrument key/value dict harvested from the
    EP ``[Instruments]`` section (e.g., ``manufacturer``, ``model``,
    ``tube_length``, ``tube_diameter``, ``tube_flowrate``).
    """
    mfr = str(ep_block.get("manufacturer") or "").strip().lower()
    model_raw = str(ep_block.get("model") or "").strip().lower()
    base = _strip_ep_suffix(model_raw)

    if base in _INTEGRATED_MODELS:
        return "integrated"
    # Open-path GA flags (path_type already set explicitly): trust them.
    pt = str(ep_block.get("path_type") or "").strip().lower()
    if pt in {"open", "closed", "enclosed"}:
        # path_type is a GA-only field
        return "gas_analyzer"
    # Tube fields ⇒ closed-path gas analyzer
    if any(ep_block.get(k) for k in ("tube_length", "tube_diameter", "tube_flowrate")):
        return "gas_analyzer"
    # Optical absorption coefficients ⇒ gas analyzer
    if any(ep_block.get(k) for k in ("kw", "ko", "ka", "kc")):
        return "gas_analyzer"
    if mfr in _MFR_GAS_ANALYZER:
        return "gas_analyzer"
    if mfr in _MFR_ANEMOMETER:
        return "anemometer"
    # Final guess from the model name.
    if base in {"hs_50", "hs_100", "csat3", "csat3b", "wm", "wmpro",
                "r2", "r3_50", "r3_100", "r3a_100",
                "usa1_standard", "usa1_fast",
                "usoni3_cage_mp", "usoni3_classa_mp",
                "81000", "81000v", "81000re", "81000vre"}:
        return "anemometer"
    if base in {"li7500", "li7500a", "li7500rs", "li7500ds", "li7000",
                "li6262", "li7700", "li7200", "li7200rs", "ec155",
                "tga100", "tga100a", "tga200", "tga200a",
                "fgga", "fma1", "fma2", "dlt100", "g2311f", "g1301f",
                "qcl", "ht8700", "ht8600", "ht8600p", "ht8500", "mgagp"}:
        return "gas_analyzer"
    # Fallback: flag the row in the caveats report and treat as anemometer.
    return "anemometer"


def detect_ep_path_type(ep_block: dict[str, str], fluxit_model: str) -> str | None:
    """Return ``open`` / ``closed`` for a gas analyzer block, or ``None`` if
    the type cannot be determined and the user must set it.

    FluxIT knows two path types. "Enclosed" is LI-COR's word for the
    LI-7200's short-intake design, and it is a closed path: a cell, a tube
    and a flow. We trust an explicit ``path_type`` when present, then fall
    back to model-based rules matching the FluxIT registry
    (`instruments.ini`). The LI-720 is an open-path NDIR head by LI-COR's
    own description, not an enclosed one.
    """
    explicit = str(ep_block.get("path_type") or "").strip().lower()
    if explicit == "enclosed":
        return "closed"
    if explicit in {"open", "closed"}:
        return explicit
    base = (fluxit_model or "").lower().replace("-", "").replace("_", "")
    if base in {"li7500", "li7500a", "li7500rs", "li7500ds", "li7700",
                "ec150", "irgason", "li720", "genericopenpath"}:
        return "open"
    if base in {"li7200", "li7200rs", "li7000", "li6262", "ec155",
                "genericclosedpath"}:
        return "closed"
    if any(ep_block.get(k) for k in ("tube_length", "tube_diameter", "tube_flowrate")):
        return "closed"
    return None


def ep_path_key_mm(ep_key: str, inst_type: str) -> str | None:
    """The FluxIT key an EddyPro path length goes to, or ``None`` if none does.

    EddyPro's ``vpath_length`` is a sonic's slant path and an analyser's
    sensing length, both FluxIT's ``path_length``; its ``hpath_length`` is a
    sonic's horizontal path (``hpath_length``) and an analyser's transverse
    dimension (``path_width``). The value goes through `ep_path_cm_to_mm`.
    """
    if ep_key == "vpath_length":
        return "path_length"
    if ep_key == "hpath_length":
        if inst_type == "anemometer":
            return "hpath_length"
        if inst_type in {"gas_analyzer", "integrated"}:
            return "path_width"
    return None


def ep_path_cm_to_mm(value_cm: float) -> float:
    """An EddyPro path length (cm) in FluxIT's unit for it (mm).

    The one conversion for every path length the converters copy, static
    metadata and dynamic metadata alike: FluxIT's ``path_length``,
    ``hpath_length`` and ``path_width`` are in mm (``metadata_keys.toml``).
    """
    return value_cm * 10.0
