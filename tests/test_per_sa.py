"""Tests for per-sonic-anemometer (SA) architecture."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fluxit.aggregates import Aggregates, SonicResults
from fluxit.run import (
    _build_sa_index,
    _attach_sa_context,
    _flatten_sa_results,
    _flatten_aggregates,
    _flatten_downstream,
    _write_reuse_cache,
    _rebuild_aggregates_from_reuse,
    _parse_metric_key,
)
from fluxit.steps.flux.fluxes import (
    energy_fluxes_driver,
    matter_fluxes_driver,
    momentum_fluxes_driver,
    fluxes_driver,
)
from fluxit.steps.flux.thermodynamics import thermodynamics_driver
from fluxit.config import normalize_cfg
import fluxit.run as fluxit_run


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _md_single_sonic():
    """Metadata with one anemometer (A) and one gas analyzer (B)."""
    return {
        "instrument.A": {
            "id": "CSAT3",
            "type": "anemometer",
            "model": "csat3",
            "north_offset": -180,
        },
        "instrument.B": {
            "id": "LI7200",
            "type": "gas_analyzer",
            "model": "LI-7200",
            "path_type": "closed",
        },
    }


def _md_two_sonics():
    """Metadata with two anemometers (A, C) and one gas analyzer (B)."""
    md = _md_single_sonic()
    md["instrument.C"] = {
        "id": "Gill_R3",
        "type": "anemometer",
        "model": "r3",
    }
    return md


def _df_single_sonic():
    """DataFrame with columns for one sonic (A) + one GA (B)."""
    n = 100
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "U@A": rng.normal(3.0, 0.5, n),
        "V@A": rng.normal(0.0, 0.3, n),
        "W@A": rng.normal(0.0, 0.1, n),
        "T_SONIC@A": rng.normal(293.0, 0.5, n),
        "CO2_MIXING_RATIO@B": rng.normal(400.0, 2.0, n),
        "H2O_MIXING_RATIO@B": rng.normal(10.0, 0.5, n),
    })


def _df_two_sonics():
    """DataFrame with columns for two sonics (A, C) + one GA (B)."""
    df = _df_single_sonic()
    n = len(df)
    rng = np.random.default_rng(99)
    df["U@C"] = rng.normal(3.0, 0.5, n)
    df["V@C"] = rng.normal(0.0, 0.3, n)
    df["W@C"] = rng.normal(0.0, 0.1, n)
    df["T_SONIC@C"] = rng.normal(293.0, 0.5, n)
    return df


# ---------------------------------------------------------------------------
# _build_sa_index
# ---------------------------------------------------------------------------

class TestBuildSaIndex:
    def test_single_sonic(self):
        md = _md_single_sonic()
        d = _df_single_sonic()
        idx = _build_sa_index(md, d)
        assert "A" in idx
        assert "B" not in idx  # GA should not appear
        assert idx["A"]["cols"]["U"] == "U@A"
        assert idx["A"]["cols"]["W"] == "W@A"
        assert idx["A"]["cols"]["T_SONIC"] == "T_SONIC@A"
        assert idx["A"]["model"] == "csat3"

    def test_two_sonics(self):
        md = _md_two_sonics()
        d = _df_two_sonics()
        idx = _build_sa_index(md, d)
        assert set(idx.keys()) == {"A", "C"}
        assert idx["A"]["cols"]["U"] == "U@A"
        assert idx["C"]["cols"]["U"] == "U@C"

    def test_no_anemometer_returns_empty(self):
        md = {"instrument.B": {"type": "gas_analyzer", "model": "LI-7200"}}
        d = pd.DataFrame({"CO2@B": [1, 2]})
        idx = _build_sa_index(md, d)
        assert idx == {}

    def test_anemometer_without_data_columns_skipped(self):
        md = _md_single_sonic()
        d = pd.DataFrame({"X": [1, 2]})  # no U/V/W/T_SONIC columns
        idx = _build_sa_index(md, d)
        assert idx == {}

    def test_integrated_instrument_included(self):
        md = {"instrument.X": {"type": "integrated", "model": "IRGASON", "id": "X"}}
        d = pd.DataFrame({"U@X": [1.0], "V@X": [2.0], "W@X": [0.1], "T_SONIC@X": [293.0]})
        idx = _build_sa_index(md, d)
        assert "X" in idx
        assert idx["X"]["type"] == "integrated"


# ---------------------------------------------------------------------------
# _attach_sa_context
# ---------------------------------------------------------------------------

class TestAttachSaContext:
    def test_setssa_handle_and_cols(self):
        d = _df_single_sonic()
        sa_info = {
            "block": {"model": "csat3", "north_offset": -180},
            "model": "csat3",
            "cols": {"U": "U@A", "V": "V@A", "W": "W@A", "T_SONIC": "T_SONIC@A"},
        }
        _attach_sa_context(d, "A", sa_info)
        assert d.attrs["sa_handle"] == "A"
        assert d.attrs["_sonic_cols"]["W"] == "W@A"

    def test_overwrites_on_next_sa(self):
        d = _df_two_sonics()
        info_a = {"block": {"model": "csat3"}, "model": "csat3", "cols": {"U": "U@A"}}
        info_c = {"block": {"model": "r3"}, "model": "r3", "cols": {"U": "U@C"}}
        _attach_sa_context(d, "A", info_a)
        assert d.attrs["sa_handle"] == "A"
        _attach_sa_context(d, "C", info_c)
        assert d.attrs["sa_handle"] == "C"
        assert d.attrs["_sonic_cols"]["U"] == "U@C"


# ---------------------------------------------------------------------------
# _flatten_sa_results / _flatten_aggregates
# ---------------------------------------------------------------------------

class TestFlattenSaResults:
    def test_flattens_stats(self):
        sa_res = SonicResults()
        sa_res.st = {"U@A": 3.0, "U@A_STD": 0.5}
        out = {}
        _flatten_sa_results("A", sa_res, {}, out)
        assert out["U@A"] == 3.0
        assert out["U@A_std"] == 0.5

    def test_flattens_td(self):
        sa_res = SonicResults()
        sa_res.st = {"TA": 291.0}               # the EC system's own TA mean
        sa_res.td = {"TA": 293.0, "PA": 101325.0, "RH": 55.0}
        out = {}
        _flatten_sa_results("A", sa_res, {}, out)
        # The thermodynamic TA / PA / RH are the values the flux equations
        # used, labelled *_USED as ICOS does; the bare TA is the measured
        # mean, which the td value used to overwrite under the same name.
        assert out["TA_USED"] == 293.0
        assert out["PA_USED"] == 101325.0
        assert out["RH_USED"] == 55.0
        assert out["TA"] == 291.0
        assert "P" not in out and "RH" not in out

    def test_flattens_covariance_matrix(self):
        # EP-suffix form: ``<X>_<Y>_COV``, upper triangle only, diagonal
        # skipped. EP-aligned naming: gas operands carry ``_MEAS``;
        # pairs containing W put W first. Each gas operand contributes
        # its FLUXNET concentration factor (1e6 for CO2, 1e3 for H2O, ...).
        sa_res = SonicResults()
        sa_res.cv = {
            "W@A":      {"T_SONIC@A": 0.05, "W@A": 0.01,
                         "CO2_MR@B": -0.005, "H2O_MR@B": 0.002},
            "T_SONIC@A": {"W@A": 0.05, "T_SONIC@A": 0.25,
                          "CO2_MR@B": 0.001},
            "CO2_MR@B": {"W@A": -0.005, "T_SONIC@A": 0.001,
                         "CO2_MR@B": 4.0, "H2O_MR@B": 0.0003},
            "H2O_MR@B": {"W@A": 0.002, "CO2_MR@B": 0.0003,
                         "H2O_MR@B": 0.5},
        }
        out = {}
        _flatten_sa_results("A", sa_res, {}, out)
        # Sonic-only pair: no scaling.
        assert out["W_T_SONIC_COV"] == 0.05
        # W × CO2 (gas): ×1e6.
        assert out["W_CO2_MEAS_COV"] == -0.005 * 1e6
        # W × H2O (gas): ×1e3.
        assert out["W_H2O_MEAS_COV"] == 0.002 * 1e3
        # T_SONIC × CO2 (one gas operand): ×1e6.
        assert out["CO2_MEAS_T_SONIC_COV"] == 0.001 * 1e6
        # CO2 × H2O (two gas operands): ×1e6 ×1e3.
        assert out["CO2_MEAS_H2O_MEAS_COV"] == 0.0003 * 1e6 * 1e3
        # Diagonal must NOT be emitted.
        assert "W_W_COV" not in out
        assert "T_SONIC_T_SONIC_COV" not in out
        # Legacy / wrong-order / non-_MEAS forms must NOT appear.
        assert "COV_W@A_T_SONIC@A" not in out
        assert "T_SONIC_W_COV" not in out
        assert "CO2_W_COV" not in out
        assert "T_SONIC_CO2_COV" not in out

    def test_flattens_fx(self):
        sa_res = SonicResults()
        sa_res.fx = {
            "energy": {
                "H": {"raw": {"raw": 150.0, "cov": 0.05}},
            }
        }
        out = {}
        _flatten_sa_results("A", sa_res, {}, out)
        assert out["H"] == 150.0

    def test_flattens_tu(self):
        sa_res = SonicResults()
        sa_res.tu = {"raw": {"ustar": 0.3, "tau": -0.1}}
        out = {}
        _flatten_sa_results("A", sa_res, {}, out)
        assert out["USTAR"] == 0.3
        assert out["TAU"] == -0.1

    def test_biomet_does_not_overwrite_the_ec_systems_own_means(self):
        """US-Jo3: the LI-7500 reads 87 kPa, the archives' biomet a flat
        102 kPa. The fluxes use the biomet value (PA_USED); the biomet PA
        takes the FLUXNET name and the analyser's own survives the suffix
        strip as PA_EC (owner, 2026-09-13: biomet means are output columns)."""
        from fluxit.run import (
            _build_output_rename_map,
            _merge_biomet_into_output,
            _rename_metric_keys,
        )

        res = Aggregates()
        sa = SonicResults(anemometer_id="A")
        sa.st = {"PA@B": 87288.0, "TA@B": 280.0}
        sa.td = {"PA": 102200.0, "TA": 282.5}
        res.sa["A"] = sa
        res.bm = {"PA": 102200.0, "TA": 282.5, "SW_IN": 350.0}
        out = _flatten_aggregates(res, {})
        md = {"instrument.A": {"type": "anemometer", "id": "sonic"},
              "instrument.B": {"type": "gas_analyzer", "id": "irga"},
              "profile.p": {"columns": "U@A, PA@B, TA@B", "expected_cols": "3"}}
        out = _rename_metric_keys(out, _build_output_rename_map(out, md))
        assert out["PA"] == 87288.0 and out["TA"] == 280.0
        assert "SW_IN" not in out      # written by the merge, not the flattener
        units = {"PA": "Pa", "TA": "K"}
        out = _merge_biomet_into_output(out, res.bm, {"SW_IN": "W/m^2"}, units)
        assert out["PA"] == 102200.0 and out["TA"] == 282.5 and out["SW_IN"] == 350.0
        assert out["PA_EC"] == 87288.0 and out["TA_EC"] == 280.0
        assert units == {"PA_EC": "Pa", "TA_EC": "K", "SW_IN": "W/m^2"}
        assert out["PA_USED"] == 102200.0 and out["TA_USED"] == 282.5

    def test_flatten_aggregates_multi_sa(self):
        res = Aggregates()
        sa_a = SonicResults()
        sa_a.tu = {"raw": {"ustar": 0.3}}
        sa_c = SonicResults()
        sa_c.tu = {"raw": {"ustar": 0.5}}
        res.sa["A"] = sa_a
        res.sa["C"] = sa_c
        out = _flatten_aggregates(res, {})
        # Both produce USTAR: the first anemometer's is kept (fluxit-118;
        # the last one used to win).
        assert "USTAR" in out
        only_a = Aggregates()
        only_a.sa["A"] = sa_a
        assert out == _flatten_aggregates(only_a, {})


# ---------------------------------------------------------------------------
# _flatten_downstream
# ---------------------------------------------------------------------------

class TestFlattenDownstream:
    def test_flattens_td_and_tu(self):
        res = Aggregates()
        sa = SonicResults()
        sa.td = {"TA": 293.0}
        sa.tu = {"raw": {"ustar": 0.3}}
        sa.fx = {"energy": {"H": {"raw": {"raw": 100.0}}}}
        res.sa["A"] = sa
        out = _flatten_downstream(res)
        assert out["TA_USED"] == 293.0     # the value the fluxes used
        assert "TA" not in out
        assert out["USTAR"] == 0.3
        assert out["H"] == 100.0


# ---------------------------------------------------------------------------
# Reuse cache v2 round-trip
# ---------------------------------------------------------------------------

class TestReuseCacheV2:
    def test_write_and_rebuild(self, tmp_path):
        res = Aggregates()
        sa_a = SonicResults()
        sa_a.st = {"U@A": 3.0, "T_SONIC@A": 293.0}
        sa_a.cv = {"W@A": {"T_SONIC@A": 0.05, "U@A": -0.02}}
        sa_a.tu = {"WD": 212.5, "WD_SIGMA": 18.0}
        sa_c = SonicResults()
        sa_c.st = {"U@C": 2.5}
        sa_c.cv = {"W@C": {"U@C": -0.01}}
        res.sa["A"] = sa_a
        res.sa["C"] = sa_c

        cfg = {
            "_output_dir": str(tmp_path),
            "project.id": "TEST",
        }
        _write_reuse_cache(cfg, 1700000000, res)

        # v5 (2026-10-19): the entry lives in the folder of the cache's
        # identity (fluxit.reuse) and is named by its slot alone.
        from fluxit import reuse
        identity = reuse.cache_identity(cfg)
        cache_file = tmp_path / "reuse_cache" / identity.hex / "1700000000.json"
        assert cache_file.exists()

        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        # v3 added "tu": WD / WD_SIGMA are written by the RAW phase and nothing
        # downstream recomputes them, so a v2 cache restored a slot with no wind
        # direction at all. v4 added the slot's data identity; v5 the cache
        # identity and the slot fingerprint over it, which a later run reuses
        # the entry on. Written without a fingerprint here, which no run ever
        # reuses.
        assert payload["version"] == 6
        assert payload["identity"] == identity.hex
        assert payload["fingerprint"] is None
        assert payload["source_identity"] is None and payload["source_kind"] is None
        assert "A" in payload["sa"]
        assert "C" in payload["sa"]
        assert payload["sa"]["A"]["st"]["U@A"] == 3.0
        assert payload["sa"]["C"]["cv"]["W@C"]["U@C"] == -0.01
        assert payload["sa"]["A"]["tu"] == {"WD": 212.5, "WD_SIGMA": 18.0}
        assert payload["sa"]["C"]["tu"] == {}

    def test_rebuild_restores_tu(self, tmp_path):
        """A v3 cache round-trips the raw-phase wind direction."""
        cache_payload = {
            "version": 3,
            "sa": {"A": {"st": {"U@A": 3.0}, "cv": {}, "raw": {},
                         "tu": {"WD": 212.5, "WD_SIGMA": 18.0}}},
        }
        res = _rebuild_aggregates_from_reuse({}, {}, cache_payload)
        assert res.sa["A"].tu == {"WD": 212.5, "WD_SIGMA": 18.0}

    def test_rebuild_from_a_v2_cache_still_works(self, tmp_path):
        """Backward compatibility: no tu section, no crash, empty tu."""
        cache_payload = {
            "version": 2,
            "sa": {"A": {"st": {"U@A": 3.0}, "cv": {}, "raw": {}}},
        }
        res = _rebuild_aggregates_from_reuse({}, {}, cache_payload)
        assert res.sa["A"].st["U@A"] == 3.0
        assert res.sa["A"].tu == {}

    def test_rebuild_uses_the_cache_when_metrics_are_empty(self, tmp_path):
        """The normal path passes no metrics; the cache must not be discarded."""
        cache_payload = {
            "version": 3,
            "sa": {"A": {"st": {"U@A": 3.0}, "cv": {"W@A": {"U@A": -0.02}},
                         "raw": {"U_spikes": 4}, "tu": {}}},
        }
        res = _rebuild_aggregates_from_reuse({}, {}, cache_payload)
        assert res.sa["A"].st["U@A"] == 3.0
        assert res.sa["A"].cv["W@A"]["U@A"] == -0.02
        assert res.sa["A"].raw["U_spikes"] == 4

    def test_rebuild_v2(self, tmp_path):
        cache_payload = {
            "version": 2,
            "sa": {
                "A": {
                    "st": {"U@A": 3.0},
                    "cv": {"W@A": {"T_SONIC@A": 0.05}},
                },
                "C": {
                    "st": {"U@C": 2.5},
                    "cv": {},
                },
            },
        }
        cfg = normalize_cfg({"units.enabled": "false"}, str(tmp_path / "p.ini"))
        res = _rebuild_aggregates_from_reuse(cfg, {"U@A": 3.0}, cache_payload)
        assert "A" in res.sa
        assert "C" in res.sa
        assert res.sa["A"].cv["W@A"]["T_SONIC@A"] == 0.05

    def test_rebuild_v1_legacy(self, tmp_path):
        cache_payload = {
            "st": {"U@A": 3.0},
            "cv": {"W@A": {"T_SONIC@A": 0.05}},
        }
        cfg = normalize_cfg({"units.enabled": "false"}, str(tmp_path / "p.ini"))
        res = _rebuild_aggregates_from_reuse(cfg, {"U@A": 3.0}, cache_payload)
        # Legacy wraps in SA "A"
        assert "A" in res.sa
        assert res.sa["A"].cv["W@A"]["T_SONIC@A"] == 0.05


# ---------------------------------------------------------------------------
# Flux drivers (unit tests)
# ---------------------------------------------------------------------------

def _make_sa_res_with_cv():
    """Build a SonicResults with realistic covariance matrix and thermodynamics."""
    sa_res = SonicResults(anemometer_id="A")
    sa_res.cv = {
        "W@A": {
            "W@A": 0.01,
            "U@A": -0.05,
            "V@A": 0.002,
            "T_SONIC@A": 0.03,
            "CO2_MR@B": -0.005,
            "H2O_MR@B": 0.002,
        },
        "U@A": {"W@A": -0.05, "U@A": 0.25, "V@A": 0.01, "T_SONIC@A": 0.01},
        "V@A": {"W@A": 0.002, "U@A": 0.01, "V@A": 0.09, "T_SONIC@A": 0.005},
        "T_SONIC@A": {"W@A": 0.03, "U@A": 0.01, "V@A": 0.005, "T_SONIC@A": 0.25},
        "CO2_MR@B": {"W@A": -0.005, "CO2_MR@B": 4.0},
        "H2O_MR@B": {"W@A": 0.002, "H2O_MR@B": 0.25},
    }
    sa_res.td = {
        "TA": 293.0,
        "PA": 101325.0,
        "RHO_CP": 1210.0,
        "LAMBDA": 2450000.0,
        "RHO_AIR": 1.2,
        "RHO_DRY": 40.0,   # mol/m3
        "RHO_WET": 41.5,   # mol/m3
        "RHO_W": 0.008,    # kg/m3
        "RHO_D": 1.19,     # kg/m3
        "SIGMA": 0.007,
    }
    sa_res.st = {
        "CO2_MR@B": 0.015,   # mol/m3 mean
        "H2O_MR@B": 0.5,     # mol/m3 mean
    }
    sa_res.scf = {
        "W@A_T_SONIC@A": 1.0,
        "W@A_U@A": 1.0,
        "W@A_V@A": 1.0,
        "W@A_CO2_MR@B": 1.0,
        "W@A_H2O_MR@B": 1.0,
    }
    return sa_res


class TestMomentumFluxes:
    def test_computes_ustar_and_tau(self):
        sa_res = _make_sa_res_with_cv()
        md = {}
        cfg = {}
        _, _, sa_res = momentum_fluxes_driver(cfg, md, sa_res)
        tu = sa_res.tu
        assert "raw" in tu
        assert tu["raw"]["ustar"] > 0
        assert tu["raw"]["tau"] is not None
        assert tu["raw"]["w"] == "W@A"
        assert tu["raw"]["u"] == "U@A"

    def test_no_cv_returns_early(self):
        sa_res = SonicResults(anemometer_id="A")
        md = {}
        _, _, sa_res = momentum_fluxes_driver({}, md, sa_res)
        assert sa_res.tu == {}

    def test_nosa_handle_returns_early(self):
        sa_res = _make_sa_res_with_cv()
        sa_res.anemometer_id = ""
        md = {}
        _, _, sa_res = momentum_fluxes_driver({}, md, sa_res)
        assert sa_res.tu == {}


class TestEnergyFluxes:
    def test_computes_H(self):
        sa_res = _make_sa_res_with_cv()
        md = {}
        _, _, sa_res = energy_fluxes_driver({}, md, sa_res, stage="raw")
        H_data = sa_res.fx.get("energy", {}).get("H", {}).get("raw")
        assert H_data is not None
        assert H_data["raw"] == pytest.approx(1210.0 * 0.03, rel=1e-6)

    def test_no_cv_returns_early(self):
        sa_res = SonicResults(anemometer_id="A")
        md = {}
        _, _, sa_res = energy_fluxes_driver({}, md, sa_res, stage="raw")
        assert sa_res.fx == {}


class TestMatterFluxes:
    def test_computes_raw_fluxes(self):
        sa_res = _make_sa_res_with_cv()
        md = {"instrument.B": {"path_type": "closed"}}
        _, _, sa_res = matter_fluxes_driver({}, md, sa_res, stage="raw")
        matter = sa_res.fx.get("matter", {})
        assert len(matter) > 0
        # CO2_MR@B should have a raw entry
        co2_entry = matter.get("CO2_MR@B", {}).get("raw")
        assert co2_entry is not None
        assert co2_entry["measure_type"] == "MR"
        assert co2_entry["cov"] == -0.005

    def test_nosa_handle_returns_early(self):
        sa_res = _make_sa_res_with_cv()
        sa_res.anemometer_id = ""
        md = {}
        _, _, sa_res = matter_fluxes_driver({}, md, sa_res, stage="raw")
        assert sa_res.fx == {}


class TestFluxesDriver:
    def test_full_pipeline(self):
        sa_res = _make_sa_res_with_cv()
        md = {"instrument.B": {"path_type": "closed"}}
        _, _, sa_res = fluxes_driver({}, md, sa_res)
        assert "energy" in sa_res.fx
        assert "matter" in sa_res.fx
        assert "raw" in sa_res.tu
        assert sa_res.tu["raw"]["ustar"] > 0


# ---------------------------------------------------------------------------
# Multi-sonic end-to-end
# ---------------------------------------------------------------------------

class TestMultiSonicE2E:
    def test_two_sonics_produce_separate_results(self, monkeypatch, tmp_path):
        raw_dir = tmp_path / "raw"
        out_dir = tmp_path / "out"
        raw_dir.mkdir()
        out_dir.mkdir()

        # Metadata with two anemometers and one gas analyzer
        metadata_ini = tmp_path / "metadata.ini"
        metadata_ini.write_text(
            "[Site]\n"
            "latitude = 48.476\n"
            "longitude = 2.780\n\n"
            "[instrument.A]\n"
            "id = CSAT3\n"
            "type = anemometer\n"
            "model = csat3\n\n"
            "[instrument.B]\n"
            "id = LI7200\n"
            "type = gas_analyzer\n"
            "model = LI-7200\n"
            "path_type = closed\n\n"
            "[instrument.C]\n"
            "id = Gill_R3\n"
            "type = anemometer\n"
            "model = r3_50\n\n"
            "[profile.test]\n"
            "separator = comma\n"
            "header_rows = 0\n"
            "columns = U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B, "
            "H2O_MIXING_RATIO@B, U@C, V@C, W@C, T_SONIC@C\n"
            "expected_cols = 10\n\n"
            "[vid.U@A]\nsource_units = m/s\n"
            "[vid.V@A]\nsource_units = m/s\n"
            "[vid.W@A]\nsource_units = m/s\n"
            "[vid.T_SONIC@A]\nsource_units = K\n"
            "[vid.CO2_MIXING_RATIO@B]\nsource_units = umol/mol\n"
            "[vid.H2O_MIXING_RATIO@B]\nsource_units = mmol/mol\n"
            "[vid.U@C]\nsource_units = m/s\n"
            "[vid.V@C]\nsource_units = m/s\n"
            "[vid.W@C]\nsource_units = m/s\n"
            "[vid.T_SONIC@C]\nsource_units = K\n\n"
            "[metadata.defaults]\nprofile_id = test\n",
            encoding="utf-8",
        )

        # Generate raw data with 10 columns
        rng = np.random.default_rng(42)
        n = 50
        data = pd.DataFrame({
            "c0": rng.normal(3.0, 0.5, n),    # U@A
            "c1": rng.normal(0.0, 0.3, n),    # V@A
            "c2": rng.normal(0.0, 0.1, n),    # W@A
            "c3": rng.normal(293.0, 0.5, n),  # T_SONIC@A
            "c4": rng.normal(400.0, 2.0, n),  # CO2_MR@B
            "c5": rng.normal(10.0, 0.5, n),   # H2O_MR@B
            "c6": rng.normal(2.5, 0.4, n),    # U@C
            "c7": rng.normal(0.0, 0.2, n),    # V@C
            "c8": rng.normal(0.0, 0.08, n),   # W@C
            "c9": rng.normal(292.0, 0.4, n),  # T_SONIC@C
        })
        raw_file = raw_dir / "20250101_0000_test.csv"
        data.to_csv(raw_file, index=False, header=False)

        project_ini = tmp_path / "project.ini"
        project_ini.write_text(
            "[project]\n"
            "id = MULTI\n"
            "version = 0.0.1\n"
            "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
            "[metadata]\n"
            f"base_file = {metadata_ini}\n\n"
            "[io]\n"
            f"raw_data_dir = {raw_dir}\n"
            f"output_dir = {out_dir}\n\n"
            "[time]\n"
            "slot_minutes = 30\n"
            "input_timezone = UTC\n\n"
            "[runtime]\n"
            "num_workers = 1\n"
            "retries = 1\n\n"
            "[units]\n"
            "enabled = false\n\n"
            "[output]\n"
            "dynamic_filename_pattern = fluxit__${id}__output.csv\n",
            encoding="utf-8",
        )

        # Inline executor to avoid spawning processes during tests
        class InlineFuture:
            def __init__(self, fn, *args, **kwargs):
                try:
                    self._result = fn(*args, **kwargs)
                    self._exc = None
                except Exception as e:
                    self._result = None
                    self._exc = e
            def result(self):
                if self._exc:
                    raise self._exc
                return self._result

        class InlineExecutor:
            def __init__(self, *args, **kwargs):
                # Emulate the real executor: run the initializer once, with
                # initargs — slot_task reads shared state from worker globals.
                init = kwargs.get("initializer")
                if init is not None:
                    init(*kwargs.get("initargs", ()))
            def __enter__(self):
                return self
            def __exit__(self, exc_type, exc, tb):
                return False
            def submit(self, fn, *args, **kwargs):
                return InlineFuture(fn, *args, **kwargs)

        monkeypatch.setattr(fluxit_run, "ProcessPoolExecutor", InlineExecutor)
        monkeypatch.setattr(fluxit_run, "as_completed", lambda futures: futures)
        monkeypatch.setattr(sys, "argv", ["python", "--project-settings", str(project_ini)])

        # 50 records with units off: no air density, so no flux; the row is
        # written and the run says so in its exit status.
        with pytest.raises(SystemExit) as exc:
            fluxit_run.main()
        assert exc.value.code == fluxit_run.EXIT_NO_FLUX

        out_file = out_dir / "fluxit__MULTI__output.csv"
        assert out_file.exists()
        df = pd.read_csv(out_file)
        assert df.loc[0, "status"] == "ok"

        # Sonic vars have no instrument suffix — results are per-sonic
        # (subfolder separation not yet implemented; both sonics write to
        # the same file with bare names, last sonic overwrites first)
        cols = set(df.columns)

        # Wind stats should be present with bare names
        for base in ("U", "V", "W", "T_SONIC"):
            assert base in cols, f"Missing {base}"

        # No sonic-suffixed columns should exist
        sonic_suffixed = [c for c in cols if "@CSAT3" in c or "@Gill_R3" in c]
        assert len(sonic_suffixed) == 0, f"Unexpected sonic suffixes: {sonic_suffixed}"

        # SCF columns, when a spectral correction runs, carry bare per-flux
        # names (H_SCF, not T_SONIC_SCF). This run names none and has no
        # store, so the default pipeline corrects H after Moncrieff et al.
        # (1997) (fluxit-209).
        assert "T_SONIC_SCF" not in cols
        assert "H_SCF" in cols
