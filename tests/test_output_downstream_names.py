"""Two output columns that crossed the boundary in FluxIT's input vocabulary
(REPORT-001, 2026-10-18): the drift correction's per-slot gain and offset
stayed under their internal keys and no schema listed them (finding 6), and
the water-vapour provenance columns carried an instrument-tagged VID
(finding 8). Both now carry downstream names."""
from __future__ import annotations

from fluxit.run import (
    _build_output_rename_map,
    _map_output_labels,
    _rename_metric_keys,
)


def test_the_drift_gain_and_offset_take_the_species_name():
    out = _map_output_labels({
        "drift_gain_CO2_MOLE_FRACTION@B": 1.0123,
        "drift_a0_CO2_MOLE_FRACTION@B": 0.0021,
        "drift_gain_H2O_MOLE_FRACTION@B": 0.998,
        "drift_a0_H2O_MOLE_FRACTION@B": -0.0004,
    })
    assert out == {"CO2_DRIFT_GAIN": 1.0123, "CO2_DRIFT_OFFSET": 0.0021,
                   "H2O_DRIFT_GAIN": 0.998, "H2O_DRIFT_OFFSET": -0.0004}


def _md(analysers: dict[str, str]) -> dict:
    md = {"instrument.A": {"id": "sonic", "type": "anemometer", "model": "csat3"}}
    cols = ["U@A", "V@A", "W@A", "T_SONIC@A"]
    for handle, ident in analysers.items():
        md[f"instrument.{handle}"] = {"id": ident, "type": "gas_analyzer", "model": "li7500"}
        cols += [f"CO2_MOLAR_DENSITY@{handle}", f"H2O_MOLAR_DENSITY@{handle}"]
    md["profile.p"] = {"columns": ", ".join(cols), "expected_cols": str(len(cols))}
    return md


def test_the_h2o_source_names_the_column_the_file_uses_not_the_vid():
    # one analyser: the handle is dropped from the columns, and from the value
    md = _md({"B": "li7500_main"})
    out = {"H2O_MOLAR_DENSITY@B": 0.4, "FC@B": -3.0,
           "FC_WPL_H2O_SOURCE@B": "H2O_MOLAR_DENSITY@B",
           "H_HUMCORR_H2O_SOURCE": "H2O_MOLAR_DENSITY@B:wpl"}
    renamed = _rename_metric_keys(out, _build_output_rename_map(out, md))
    assert renamed["FC_WPL_H2O_SOURCE"] == "H2O_MOLAR_DENSITY"
    assert renamed["H_HUMCORR_H2O_SOURCE"] == "H2O_MOLAR_DENSITY:wpl"
    assert not any("@" in str(v) for v in renamed.values())

    # two analysers: the columns carry the instruments' output ids, and so
    # does the value -- the same name the reader finds in the header
    md = _md({"B": "li7500_main", "C": "li7500_spare"})
    out = {"H2O_MOLAR_DENSITY@B": 0.4, "H2O_MOLAR_DENSITY@C": 0.41, "FC@B": -3.0,
           "FC_WPL_H2O_SOURCE@B": "H2O_MOLAR_DENSITY@B",
           "H_HUMCORR_H2O_SOURCE": "H2O_MOLAR_DENSITY@C:raw"}
    col_map = _build_output_rename_map(out, md)
    renamed = _rename_metric_keys(out, col_map)
    (h2o_b,) = [k for k in renamed if k.startswith("H2O_MOLAR_DENSITY") and "main" in k]
    (h2o_c,) = [k for k in renamed if k.startswith("H2O_MOLAR_DENSITY") and "spare" in k]
    (wpl_key,) = [k for k in renamed if k.startswith("FC_WPL_H2O_SOURCE")]
    assert renamed[wpl_key] == h2o_b
    assert renamed["H_HUMCORR_H2O_SOURCE"] == f"{h2o_c}:raw"
    assert "@B" not in renamed[wpl_key] and "@C" not in renamed["H_HUMCORR_H2O_SOURCE"]
