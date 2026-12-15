"""`raw.filter_wind_direction.method` reaches the driver (fluxit-062).

The driver read `method` and `failure_policy` only when the config node was
truthy, and a CfgNode is truthy only when it carries a bare value of its own.
The documented keys are all dotted, so a project writing
`filter_wind_direction.method = none` -- what a UI writes when the
step is not chosen -- still had its ranges applied.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fluxit.aggregates import SonicResults
from fluxit.config import load_project_settings, normalize_cfg
from fluxit.steps.raw.filter_wind_direction import filter_wind_direction_driver


def _cfg(tmp_path, raw_lines: list[str]):
    ini = tmp_path / "project.ini"
    ini.write_text("[raw]\n" + "\n".join(raw_lines) + "\n", encoding="utf-8")
    return normalize_cfg(load_project_settings(str(ini)), str(ini))


def _slot(direction_deg: float = 100.0, n: int = 600):
    """A steady wind blowing FROM ``direction_deg`` (sonic frame, offset 0)."""
    ang = np.radians(180.0 - direction_deg)
    d = pd.DataFrame({"U@A": np.full(n, 3.0 * np.cos(ang)),
                      "V@A": np.full(n, 3.0 * np.sin(ang)),
                      "W@A": np.zeros(n)})
    d.attrs["_sonic_cols"] = {"U": "U@A", "V": "V@A", "W": "W@A"}
    d.attrs["sa_handle"] = "A"
    res = SonicResults(anemometer_id="A")
    res.raw["north_offset_effective"] = 0.0
    return {"instrument.A": {}}, d, res


def _excluded(cfg) -> float:
    md, d, res = _slot()
    _, _, d_out, _ = filter_wind_direction_driver(cfg, md, d, res)
    return float(d_out["U@A"].isna().mean())


@pytest.mark.parametrize("off", ["none", "off", "skip", "None"])
def test_method_none_with_ranges_excludes_nothing(tmp_path, off):
    cfg = _cfg(tmp_path, [f"filter_wind_direction.method = {off}",
                          "filter_wind_direction.ranges = 90-110"])
    assert not cfg.raw.filter_wind_direction  # the node that hid the key
    assert _excluded(cfg) == 0.0


def test_method_basic_applies_the_ranges(tmp_path):
    cfg = _cfg(tmp_path, ["filter_wind_direction.method = basic",
                          "filter_wind_direction.ranges = 90-110"])
    assert _excluded(cfg) == 1.0


def test_no_method_defaults_to_none(tmp_path):
    """The default pipeline runs no wind-direction filter (fluxit-209): ranges
    without a method exclude nothing."""
    cfg = _cfg(tmp_path, ["filter_wind_direction.ranges = 90-110"])
    assert _excluded(cfg) == 0.0


def test_metadata_ranges_are_off_too_under_none(tmp_path):
    """Ranges from the metadata (`wind_direction_ranges`) are the same filter:
    `none` switches it off whichever source declares them."""
    cfg = _cfg(tmp_path, ["filter_wind_direction.method = none"])
    md, d, res = _slot()
    md["wind_direction_ranges"] = "90-110"
    _, _, d_out, _ = filter_wind_direction_driver(cfg, md, d, res)
    assert not d_out["U@A"].isna().any()


def test_failure_policy_is_read_from_its_dotted_key(tmp_path):
    """`failure_policy = skip` reaches the driver: a custom callable that
    cannot be loaded is logged and the slot passes through."""
    cfg = _cfg(tmp_path, ["filter_wind_direction.method = custom",
                          "filter_wind_direction.custom_callable = no_such_module.f",
                          "filter_wind_direction.failure_policy = skip"])
    assert _excluded(cfg) == 0.0
    cfg = _cfg(tmp_path, ["filter_wind_direction.method = custom",
                          "filter_wind_direction.custom_callable = no_such_module.f"])
    md, d, res = _slot()
    with pytest.raises(ImportError):
        filter_wind_direction_driver(cfg, md, d, res)


@pytest.mark.parametrize("method,runs", [("none", False), ("basic", True)])
def test_stats_method_is_read_from_its_dotted_key(tmp_path, monkeypatch, method, runs):
    """The one other step whose method is a dotted key, `raw.stats.method`,
    reads it without a truthiness gate: `none` reaches its branch."""
    from fluxit.steps.stats import statistics

    called = []
    monkeypatch.setattr(statistics, "_statistics_default",
                        lambda cfg, md, d, res: called.append(1) or (cfg, md, res))
    cfg = _cfg(tmp_path, [f"stats.method = {method}"])
    assert not cfg.raw.stats
    md, d, res = _slot()
    statistics.statistics_driver(cfg, md, d, res)
    assert bool(called) is runs
