"""The extra output columns (fluxit-216; always written since fluxit-226).

``fluxit.extra_metrics`` lists the keys a run's result carries outside the
output schema, and every one is written, under every profile, whenever the
run has it. These tests hold the list to the code: every template is unique
and finds its examples, every producer it names exists, a real run's result
carries no key outside the schema that the list neither lists nor explains,
and every listed key a run carries is a column of its output. The setting
that once chose among them, ``output.extra_metrics``, warns as unread.
"""

from __future__ import annotations

import importlib
import re

import numpy as np
import pandas as pd
import pytest
from test_reuse_cache_identity import STAMPS
from test_reuse_cache_identity import site as site  # noqa: PLC0414

from fluxit import defaults, extra_metrics, writer
from fluxit.extra_metrics import EXTRA_METRICS, matching, not_offered


def test_every_template_is_unique():
    keys = [e.key for e in EXTRA_METRICS]
    assert len(keys) == len(set(keys))


@pytest.mark.parametrize("key, template", [
    ("B_DIAG_NREX", "<NAME>_DIAG_NREX"),
    ("PA_DIAG_NREX", "<NAME>_DIAG_NREX"),
    ("PA_ABSLIM_NREX", "<VARIABLE>_ABSLIM_NREX"),
    ("PA_NUM_SPIKES", "<VARIABLE>_NUM_SPIKES"),
    ("PA_SPIKE_NREX", "<VARIABLE>_SPIKE_NREX"),
    ("T_CELL_MEDIAN", "<VARIABLE>_MEDIAN"),
    ("RHO_DRY", "RHO_DRY"),
    ("RHO_WET", "RHO_WET"),
    ("north_offset_effective", "north_offset_effective"),
    ("physical_threshold_filtered_total", "physical_threshold_filtered_total"),
    ("BADM_INST_GA_CP_TUBE_LENGTH_GA_CO2", "BADM_INST_GA_CP_TUBE_LENGTH_GA_<GAS>"),
    ("BADM_INST_SA_GILL_ALIGN", "BADM_INST_SA_GILL_ALIGN"),
    ("SH", "SH"),
    ("SC", "S<GAS>"),
    ("SH2O_SINGLE", "<TERM>_SINGLE"),
    ("FC_UNCORR", "F<GAS>_UNCORR"),
    ("rand_uncer.cov.FC", "rand_uncer.cov.<FLUX>"),
    ("DETREND_SLOPE_CO2_MIXING_RATIO", "DETREND_SLOPE_<COLUMN>"),
])
def test_matching_finds_each_example(key, template):
    found = matching(key)
    assert found is not None and found.key == template


def test_a_key_outside_every_family_matches_nothing():
    assert matching("FC") is None
    assert matching("rand_uncer.cov") is None
    assert not not_offered("RHO_DRY")
    assert not_offered("drift_correction")
    # The gas-summary artefacts are gone from the result (fluxit-218), so
    # nothing lists them any more.
    assert not not_offered("CO2_DRY_COUNT") and matching("CO2_DRY_COUNT") is None


def test_every_producer_named_exists():
    for e in EXTRA_METRICS:
        module, func = e.produced_by.rsplit(".", 1)
        assert callable(getattr(importlib.import_module(f"fluxit.{module}"), func)), e.key


def test_fluxit_defaults_offers_no_choice_of_them():
    """Nothing chooses among the extra columns, so ``fluxit defaults`` lists
    none as a choice; the table stays readable as JSON."""
    got = defaults.station_defaults({})
    assert "extra_metrics" not in got
    assert got["version"] == defaults.DEFAULTS_FILE_VERSION == 2
    assert {"key", "meaning", "unit", "produced_by", "when"} == set(extra_metrics.as_json()[0])


# ── The list is the code's ──

#: A site with what the plain one lacks: a sonic diagnostic word, an ambient
#: pressure with two implausible samples and a spike, and a cell temperature.
_RICH_MD = """[Site]
latitude = 55.486
longitude = 11.646
elevation = 40
measurement_height = 3.5
canopy_height = 1.0
sampling_frequency = 10
utc_offset = +00:00
input_timestamp = utc
input_timestamp_reference = start

[instrument.A]
id = sonic
type = anemometer
model = csat3
height = 3.5
north_offset = 0
wformat = uvw
wref = spar

[instrument.B]
id = irga
type = gas_analyzer
model = LI-7200
path_type = closed

[profile.v1]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A, SA_DIAG@A, CO2_MIXING_RATIO@B, H2O_MIXING_RATIO@B, PA@B, T_CELL@B
expected_cols = 9

[vid.U@A]
source_units = m/s

[vid.V@A]
source_units = m/s

[vid.W@A]
source_units = m/s

[vid.T_SONIC@A]
source_units = K

[vid.SA_DIAG@A]
source_units = dimensionless
diag_rule = zero

[vid.CO2_MIXING_RATIO@B]
source_units = mol/mol

[vid.H2O_MIXING_RATIO@B]
source_units = mol/mol

[vid.PA@B]
source_units = kPa

[vid.T_CELL@B]
source_units = degC

[metadata.defaults]
profile_id = v1
"""


def _rich_csv(path, seed, n_rows=600):
    rng = np.random.default_rng(seed)
    diag = (np.arange(n_rows) % 10 + 1).astype(float)
    diag[[5, 50, 300]] = 0
    pa = 101.0 + 0.01 * rng.standard_normal(n_rows)
    pa[[100, 101]] = 5.0
    pa[400] = 101.5
    cols = [
        2.0 + 0.4 * rng.standard_normal(n_rows),
        0.1 * rng.standard_normal(n_rows),
        0.2 * rng.standard_normal(n_rows),
        290.0 + 0.3 * rng.standard_normal(n_rows),
        diag,
        400e-6 + 5e-6 * rng.standard_normal(n_rows),
        10e-3 + 0.5e-3 * rng.standard_normal(n_rows),
        pa,
        20.0 + 0.1 * rng.standard_normal(n_rows),
    ]
    path.write_text("\n".join(
        ",".join(f"{c[i]:.6g}" for c in cols) for i in range(n_rows)
    ) + "\n", encoding="utf-8")


def _extras(site, monkeypatch, *, rich=False, raw_lines="", units_lines="",
            parquet=False):
    """Run the engine; return the keys the writer scaled that the output's
    schema does not carry, having checked that the output's columns are the
    schema's followed by exactly the listed ones of them some row carried a
    value for (fluxit-226)."""
    if rich:
        (site["tmp"] / "metadata.ini").write_text(_RICH_MD, encoding="utf-8")
        for i, stamp in enumerate(STAMPS.values()):
            _rich_csv(site["tmp"] / "raw" / f"{stamp}_test.csv", seed=i + 1)
    scaled: set[str] = set()
    valued: set[str] = set()
    schema: list[str] = []
    scale = writer._scale_metrics_for_output
    write_one = writer.OrderedWriter._write_one

    def scale_and_keep(cfg, flat, units_current, ini_path, **kw):
        out = scale(cfg, flat, units_current, ini_path, **kw)
        scaled.update(out)
        valued.update(k for k, v in out.items() if writer._carries_value(v))
        return out

    def write_and_keep(self, row):
        if not schema:
            schema.extend(self.slot_res_keys)
        return write_one(self, row)

    monkeypatch.setattr(writer, "_scale_metrics_for_output", scale_and_keep)
    monkeypatch.setattr(writer.OrderedWriter, "_write_one", write_and_keep)
    out_dir = site["write_project"]("out1", raw_lines=raw_lines)
    ini = site["tmp"] / "project.ini"
    text = ini.read_text(encoding="utf-8")
    if units_lines:
        assert "[units]\nenabled = true\n" in text
        text = text.replace("[units]\nenabled = true\n",
                            "[units]\nenabled = true\n" + units_lines)
    if parquet:
        assert "__output.csv\n" in text
        text = text.replace("__output.csv\n", "__output.parquet\n")
    ini.write_text(text, encoding="utf-8")
    site["cli"]("run")
    assert schema and scaled
    extras = scaled - set(schema)
    (out,) = list(out_dir.glob("fluxit__*__output.csv")) + list(
        out_dir.glob("fluxit__*__output.parquet"))
    written = (pd.read_parquet(out) if out.suffix == ".parquet"
               else pd.read_csv(out, na_values=["-9999"]))
    header = list(written.columns)
    base = list(writer.OrderedWriter.BASE_COLS)
    carried = sorted(k for k in extras & valued if matching(k) and not not_offered(k))
    assert header[:len(base) + len(schema)] == base + schema
    assert sorted(header[len(base) + len(schema):]) == carried
    for k in carried:
        assert written[k].notna().any(), k
    return extras


def _unexplained(keys):
    return sorted(k for k in keys if matching(k) is None and not not_offered(k))


# ── Every listed key the run has is written, under every profile (fluxit-226) ──

#: Under SI and Human these were written only when asked for.
_ONCE_ASKED_FOR = {"RHO_DRY", "RHO_WET", "north_offset_effective",
                   "physical_threshold_filtered_total", "H_UNCORR", "FC_UNCORR",
                   "FH2O_UNCORR", "SH", "SH_SINGLE", "SH_SOURCE", "SC", "SLE", "SET"}


@pytest.mark.parametrize("profile", ["SI", "Human"])
def test_si_and_human_outputs_carry_the_listed_keys(site, monkeypatch, profile):
    extras = _extras(site, monkeypatch, units_lines=f"output_profile = {profile}\n")
    assert _ONCE_ASKED_FOR <= extras


def test_a_parquet_output_carries_them_too(site, monkeypatch):
    extras = _extras(site, monkeypatch, units_lines="output_profile = SI\n", parquet=True)
    assert _ONCE_ASKED_FOR <= extras


def test_a_fluxnet_run_has_no_unlisted_key(site, monkeypatch):
    extras = _extras(site, monkeypatch)
    assert not _unexplained(extras)
    assert {"RHO_DRY", "RHO_WET", "north_offset_effective",
            "physical_threshold_filtered_total"} <= extras
    assert not _gas_summary_artefacts(extras)


# ── The detrending's parameters are written as computed (fluxit-218) ──

_DETREND_KEYS = ("DETREND_SLOPE_CO2_MIXING_RATIO", "DETREND_SLOPE_H2O_MIXING_RATIO",
                 "DETREND_SLOPE_U", "DETREND_SLOPE_T_SONIC")


@pytest.mark.parametrize("profile", ["FLUXNET", "Human", "SI"])
def test_detrend_slopes_are_written_as_computed_under_every_profile(site, monkeypatch,
                                                                    profile):
    """The slope is in the column's internal unit per sample under every
    profile. A gas column's was written x 1e9 under FLUXNET and Human: the
    taxonomy reads ``..._CO2_MIXING_RATIO`` as a concentration."""
    computed: dict[str, list[float]] = {k: [] for k in _DETREND_KEYS}
    scale = writer._scale_metrics_for_output

    def scale_and_keep(cfg, flat, units_current, ini_path, **kw):
        out = scale(cfg, flat, units_current, ini_path, **kw)
        for k in _DETREND_KEYS:
            if k in flat:
                assert out[k] == flat[k], (profile, k, flat[k], out[k])
                computed[k].append(float(flat[k]))
        return out

    monkeypatch.setattr(writer, "_scale_metrics_for_output", scale_and_keep)
    (site["tmp"] / "metadata.ini").write_text(_RICH_MD, encoding="utf-8")
    for i, stamp in enumerate(STAMPS.values()):
        _rich_csv(site["tmp"] / "raw" / f"{stamp}_test.csv", seed=i + 1)
    out_dir = site["write_project"]("out1", raw_lines="detrend_raw_data = linear\n")
    ini = site["tmp"] / "project.ini"
    text = ini.read_text(encoding="utf-8").replace(
        "[units]\nenabled = true\n", f"[units]\nenabled = true\noutput_profile = {profile}\n")
    ini.write_text(text, encoding="utf-8")
    site["cli"]("run")

    (csv,) = out_dir.glob("fluxit__*__output.csv")
    written = pd.read_csv(csv, na_values=["-9999"])
    for k in _DETREND_KEYS:
        assert len(computed[k]) == len(STAMPS), k
        assert written[k].to_numpy() == pytest.approx(computed[k], rel=1e-9), k
    # mol mol-1 per sample: the synthetic CO2 is 400e-6 +- 5e-6 over 600 samples.
    assert np.nanmax(np.abs(written["DETREND_SLOPE_CO2_MIXING_RATIO"])) < 1e-7


def _gas_summary_artefacts(keys):
    """Keys like ``CO2_COUNT`` or ``H2O_DRY_SIGMA``: the thermodynamics read a
    gas column's summaries as means until fluxit-218 and wrote these."""
    pattern = re.compile(r"[A-Z0-9]+(?:_DRY|_MD)?_(?:MIN|MAX|SIGMA|COUNT|MISSING)")
    return sorted(k for k in keys if pattern.fullmatch(k))


def test_an_si_run_with_more_sensors_and_steps_has_no_unlisted_key(site, monkeypatch):
    extras = _extras(site, monkeypatch, rich=True,
                     raw_lines="detrend_raw_data = linear\n",
                     units_lines=("output_profile = SI\n\n[flux_computation]\n"
                                  "random_uncertainty = fs01\n"))
    assert not _unexplained(extras)
    assert {"A_DIAG_NREX", "PA_ABSLIM_NREX", "PA_NUM_SPIKES", "PA_SPIKE_NREX",
            "T_CELL_MEDIAN", "H_UNCORR", "FC_UNCORR", "SC", "SH_SINGLE", "SH_SOURCE",
            "rand_uncer.cov.FC", "rand_uncer.its.H", "rand_uncer.form.FC",
            "DETREND_SLOPE_U", "DETREND_SLOPE_CO2_MIXING_RATIO"} <= extras
    assert not _gas_summary_artefacts(extras)
