"""Aggregated containers for post-stats processing."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Any

#: The ``scf_path`` of a flux whose spectral correction factor is missing --
#: NaN or never computed, for any reason -- and which is therefore published
#: uncorrected (factor 1; Grey, 17 Nov, fluxit-147). Its ``scf_reason`` says
#: why: "no_fc", "no_assessment", "no_species", "undeclared_species",
#: "not_finite" or "not_computed" (``fluxes.UNCORRECTED_REASONS``).
SCF_PATH_UNCORRECTED = "uncorrected"


@dataclass
class SonicResults:
    """Per-sonic-anemometer results for one SA in one slot."""
    anemometer_id: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)
    st: Dict[str, Any] = field(default_factory=dict)
    cv: Dict[str, Any] = field(default_factory=dict)
    td: Dict[str, Any] = field(default_factory=dict)
    fx: Dict[str, Any] = field(default_factory=dict)
    tu: Dict[str, Any] = field(default_factory=dict)
    scf: Dict[str, Any] = field(default_factory=dict)
    # Which spectral-correction path produced each scf value, keyed exactly
    # like ``scf`` (``scf_path[w_key][var]`` -> "direct" | "ibrom" in situ,
    # "moncrieff97" | "massman00" for an analytic factor (fluxit-241), or
    # ``SCF_PATH_UNCORRECTED``). Emitted
    # as ``*_SCF_PATH`` output columns so the per-slot Fratini/Ibrom choice is
    # visible without DEBUG logs.
    scf_path: Dict[str, Any] = field(default_factory=dict)
    # Why that path was taken, keyed exactly like ``scf_path``. For an
    # analytic factor: "analytic". For 'direct':
    # "in_bounds". For 'ibrom': the trigger — "low_H" | "low_flux" |
    # "bpcf_range". For 'unresolved' (fit railed): the flatness diagnostic —
    # "no_rolloff" (no attenuation resolvable; applying none is correct) |
    # "unrepresentable" (attenuation present but the IIR form can't fit it, so
    # 'no correction' is a silent under-correction). Emitted as
    # ``*_SCF_PATH_REASON`` — the part that cannot be reconstructed afterwards.
    scf_reason: Dict[str, Any] = field(default_factory=dict)
    # The spectral correction method of each flux (``spectral_corrections.
    # method_name``: none, moncrieff97, massman00, in_situ, or an unknown
    # value as written), keyed like ``scf``. Filled only when a per-variable
    # method key is set; emitted as ``*_SCF_METHOD``.
    scf_method: dict[str, Any] = field(default_factory=dict)
    # Why the raw phase left a gas no data while the wind stayed: its column
    # as the gate saw it -> the reason in words (``raw_pipeline.GasLoss``).
    # Written as that gas's ``<FLUX>_NO_FLUX_REASON`` (fluxit-249) and held
    # in the reuse cache, as nothing downstream can tell it again.
    gas_lost: dict[str, str] = field(default_factory=dict)


@dataclass
class Aggregates:
    sa: Dict[str, SonicResults] = field(default_factory=dict)
    bm: Dict[str, Any] = field(default_factory=dict)
    misc: Dict[str, Any] = field(default_factory=dict)
