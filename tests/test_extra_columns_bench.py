"""Every extra column is written, under every profile, on the bench (fluxit-226).

One day of the bench's csi-week, onboarded and reduced with fluxit's
defaults, then processed under SI, Human and FLUXNET with nothing asked for:
every key ``fluxit.extra_metrics`` lists that a half hour carries a value for
is a column of the output, after the schema's, and the keys SI and Human
once wrote only when ``output.extra_metrics`` named them are among them. That
setting is no longer read: a project that still sets it is warned, by name,
and the run goes on. Skipped where the bench is absent.
"""
from __future__ import annotations

import logging

import pandas as pd
import pytest
from test_found_lags_bench import _CSI, _csi_keys, _reduced, _run, _write_ini

from fluxit import writer
from fluxit.config import warn_unread_keys
from fluxit.extra_metrics import matching, not_offered

#: csi-week's keys SI and Human wrote only when asked for, before fluxit-226
#: (the open-path IRGASON: CO2, H2O; the LI-7700: CH4; PA logged by the EC100).
_CSI_EXTRAS = {"RHO_DRY", "RHO_WET", "north_offset_effective",
               "physical_threshold_filtered_cell", "physical_threshold_filtered_total",
               "PA_ABSLIM_NREX", "PA_NUM_SPIKES", "PA_SPIKE_NREX",
               "H_UNCORR", "FC_UNCORR", "FH2O_UNCORR", "FCH4_UNCORR",
               "SH", "SH_SINGLE", "SH_SOURCE", "SC", "SH2O", "SCH4", "SLE", "SET"}
#: Of them, the ones FLUXNET has in its schema already.
_FLUXNET_SCHEMA = {"H_UNCORR", "FC_UNCORR", "FH2O_UNCORR", "FCH4_UNCORR",
                   "SH", "SH_SINGLE", "SH_SOURCE", "SC", "SH2O", "SCH4", "SLE", "SET"}

pytestmark = pytest.mark.skipif(not (_CSI / "meta").is_dir(),
                                reason=f"the test bench is absent: no {_CSI}")


@pytest.fixture(scope="module")
def csi(tmp_path_factory):
    root = tmp_path_factory.mktemp("csi226")
    keys = _csi_keys(root)
    _reduced(root, keys)
    return root, keys


@pytest.mark.parametrize("profile", ["SI", "Human", "FLUXNET"])
def test_csi_week_output_carries_every_listed_key_it_has(csi, monkeypatch, caplog, profile):
    root, keys = csi
    valued: set[str] = set()
    schema: list[str] = []
    scale = writer._scale_metrics_for_output
    write_one = writer.OrderedWriter._write_one

    # Whatever the writer passes goes through: a spy with its own signature
    # raised on the writer's new keyword, which the writer caught, writing
    # every row unscaled and leaving nothing seen (fluxit-282).
    def scale_and_keep(*args, **kwargs):
        out = scale(*args, **kwargs)
        valued.update(k for k, v in out.items() if writer._carries_value(v))
        return out

    def write_and_keep(self, row):
        if not schema:
            schema.extend(self.slot_res_keys)
        return write_one(self, row)

    monkeypatch.setattr(writer, "_scale_metrics_for_output", scale_and_keep)
    monkeypatch.setattr(writer.OrderedWriter, "_write_one", write_and_keep)
    out_dir = root / f"out_{profile}"
    ini = _write_ini({**keys, "metadata.validation": "warn", "io.output_dir": str(out_dir),
                      "io.store_dir": str(root / "store"), "runtime.num_workers": "2",
                      "units.output_profile": profile,
                      "output.dynamic_filename_pattern": "fluxit__${id}__output.csv"},
                     root / f"project_{profile}.ini")
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        _run("process", "--project-settings", str(ini))
    assert not [r.message for r in caplog.records
                if r.message.startswith("Output scaling failed")]

    written = pd.read_csv(out_dir / f"fluxit__{keys['project.id']}__output.csv",
                          na_values=["-9999"])
    header = list(written.columns)
    base = list(writer.OrderedWriter.BASE_COLS)
    carried = {k for k in valued - set(schema) if matching(k) and not not_offered(k)}
    assert header[:len(base) + len(schema)] == base + schema
    assert sorted(header[len(base) + len(schema):]) == sorted(carried)
    expected = _CSI_EXTRAS - (_FLUXNET_SCHEMA if profile == "FLUXNET" else set())
    assert expected <= carried, sorted(expected - carried)
    for k in _CSI_EXTRAS:
        assert written[k].notna().any(), k
    if profile != "FLUXNET":
        assert not set(_FLUXNET_SCHEMA) & set(schema)


def test_the_old_key_warns_as_unread_and_the_run_goes_on(caplog):
    flat = {"project.id": "T", "output.extra_metrics": "RHO_DRY, SH"}
    with caplog.at_level(logging.WARNING, logger="fluxit"):
        assert warn_unread_keys(flat) == ["output.extra_metrics"]
    (said,) = [r.message for r in caplog.records if "extra_metrics" in r.message]
    assert said.startswith("[output] extra_metrics = RHO_DRY, SH is set but not read "
                           "(no reader since 2026-11-22): ")
    assert said.endswith("Remove the key from the project.")
