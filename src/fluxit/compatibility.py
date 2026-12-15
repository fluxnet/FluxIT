"""EddyPro-compatibility mode.

One master switch — ``compatibility.mode = eddypro | native`` — that sets the
default for every parity-only behaviour, while each behaviour stays
independently overridable by its own config key. The point of the switch is to
stop "parity run" from being an accumulation of scattered defaults nobody can
audit six months later; the point of keeping the overrides is that isolating one
effect at a time (railed-fc vs selection vs degraded-covariance) is how each of
these was diagnosed in the first place.

``compatibility_manifest`` prints exactly what the mode sets, what has been
overridden away from it, and which EddyPro source line each item reproduces — so
a run that claims to be pure ``eddypro`` but carries two overrides can't hide it.

The behaviours (all default to the EddyPro variant under ``mode = eddypro`` and
the native variant under ``mode = native``):

- ``selection``       — ensemble slot selection (``eddypro`` | ``optimal``).
- ``railed_bandpass`` — how a railed-fc gas band-pass is computed
                        (``eddypro`` = full band-pass with the railed cut-off |
                        ``optimal`` = experimental low-pass term set to 1).
- ``degraded_cov``    — degraded-covariance DC bin (``eddypro`` = include the DC
                        cross-term from the non-de-meaned slice | ``native`` =
                        drop it, de-meaned).
"""
from __future__ import annotations

_MASTER_KEY = "compatibility.mode"
#: ``compatibility.mode`` unset.
DEFAULT_MODE = "native"

# name -> (override config key, eddypro value, native value, EddyPro source, what it does)
_BEHAVIOURS: dict[str, dict] = {
    "selection": {
        "key": "flux_computation.correct_spectral_attenuations.in_situ.selection",
        "eddypro": "eddypro",
        "native": "optimal",
        "ep_source": "cospectra_qaqc.f90:76-118 + normalize_mean_spectra_cospectra.f90:54",
        "what": "ensemble slot selection (open RH intervals, flagged back-fill, "
                "hf5 disabled, per-species covariance gates)",
    },
    "railed_bandpass": {
        "key": "flux_computation.correct_spectral_attenuations.in_situ.railed_bandpass",
        "eddypro": "eddypro",
        "native": "optimal",
        "ep_source": "bpcf_fratini_12.f90:116-178",
        "what": "railed-fc gas band-pass (eddypro: run the full band-pass with "
                "the railed cut-off; optimal: experimental low-pass term = 1)",
    },
    "degraded_cov": {
        "key": "flux_computation.correct_spectral_attenuations.in_situ.degraded_cov",
        "eddypro": "eddypro",
        "native": "native",
        "ep_source": "degraded_covariances.f90:61-72 + spectral_density.f90:16 "
                     "(IIR evaluated one bin high — reproduced off-by-one; "
                     "residual-slice DC included)",
        "what": "degraded-covariance EP quirks (eddypro: pair Cospectrum(j) with "
                "the IIR at the NEXT bin's frequency, and include the residual-"
                "slice DC; native: correct IIR pairing, DC dropped)",
    },
}


def _mode(cfg) -> str:
    mode = str(cfg.get(_MASTER_KEY) or DEFAULT_MODE).strip().lower()
    return mode if mode in ("eddypro", "native") else DEFAULT_MODE


def resolve_compatibility(cfg) -> dict:
    """Resolve the effective compatibility settings from ``cfg``.

    Returns ``{'mode': 'eddypro'|'native', 'behaviours': {name: {'effective',
    'source' ('mode'|'override'), 'default', 'ep_source', 'what'}}}``.
    """
    mode = _mode(cfg)

    behaviours: dict[str, dict] = {}
    for name, spec in _BEHAVIOURS.items():
        default = spec["eddypro"] if mode == "eddypro" else spec["native"]
        override = cfg.get(spec["key"])
        if override not in (None, ""):
            behaviours[name] = {
                "effective": str(override).strip().lower(),
                "source": "override",
            }
        else:
            behaviours[name] = {"effective": default, "source": "mode"}
        behaviours[name].update(
            default=default, ep_source=spec["ep_source"], what=spec["what"])
    return {"mode": mode, "behaviours": behaviours}


def compatibility_behaviour(cfg, name: str) -> str:
    """Effective value of one behaviour: its override key if set, else what
    the mode sets. Reads only the two keys it needs. The reduction reads
    none of them: it stores both degraded-covariance variants and the
    spectral assessment takes one (fluxit-120)."""
    spec = _BEHAVIOURS[name]
    override = cfg.get(spec["key"])
    if override not in (None, ""):
        return str(override).strip().lower()
    return spec["eddypro"] if _mode(cfg) == "eddypro" else spec["native"]


def compatibility_manifest(cfg) -> str:
    """Human-readable manifest of what the compatibility mode sets, what has
    been overridden away from it, and the EddyPro source each item reproduces."""
    r = resolve_compatibility(cfg)
    lines = [f"Compatibility mode: {r['mode']}"]
    overridden: list[str] = []
    for name, b in r["behaviours"].items():
        if b["source"] == "override":
            tag = f"(OVERRIDDEN; mode would set {b['default']})"
            overridden.append(name)
        else:
            tag = f"(from mode = {r['mode']})"
        lines.append(f"  {name} = {b['effective']}  {tag}")
        lines.append(f"      {b['what']}")
        lines.append(f"      EddyPro: {b['ep_source']}")
    if overridden:
        lines.append(
            f"  NOTE: {len(overridden)} behaviour(s) overridden — this is NOT a "
            f"pure '{r['mode']}' run: {', '.join(overridden)}")
    return "\n".join(lines)
