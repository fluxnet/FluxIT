"""A project that names no time-lag method runs ``optimized`` (fluxit-176).

``raw.compensate_timelag`` absent or empty: the step runs ``optimized`` with
the store's time-lag assessment -- the station's ``default`` when it serves,
else one the run fits first and keeps as ``run-<UTC>`` -- on a closed path
and on an open one. Without a store there is no record to assess, and the
run says so and searches each gas round its nominal lag (``covmax``).
``none`` stays a method a project can name.

The stations are synthetic: six half-hours whose gases lag w by 0.4 s,
inside the closed path's window round a 0.3 s nominal and the open path's
round zero.
"""
from __future__ import annotations

import logging
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

from fluxit import run as fluxit_run
from fluxit.steps.raw.compensate_timelag import (
    DEFAULT_METHOD,
    NO_RECORD_DEFAULT_METHOD,
    name_default_timelag,
    timelag_method,
)
from fluxit.store import Store, saved_assessments

_FS = 10
_LAG_SAMPLES = 4          # the gases lag w by 0.4 s
_STAMPS = ("20250101_0000", "20250101_0030", "20250101_0100",
           "20250101_0130", "20250101_0200", "20250101_0230")

_SITE = """[Site]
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

"""

_CLOSED = """[instrument.B]
id = irga
type = gas_analyzer
model = LI-7200
path_type = closed
physical_delay = 300

[profile.v1]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B, H2O_MIXING_RATIO@B
expected_cols = 6

[vid.CO2_MIXING_RATIO@B]
source_units = mol/mol

[vid.H2O_MIXING_RATIO@B]
source_units = mol/mol
"""

_OPEN = """[instrument.B]
id = irga
type = gas_analyzer
model = LI-7500
path_type = open

[profile.v1]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MOLAR_DENSITY@B, H2O_MOLAR_DENSITY@B
expected_cols = 6

[vid.CO2_MOLAR_DENSITY@B]
source_units = mol/m^3

[vid.H2O_MOLAR_DENSITY@B]
source_units = mol/m^3
"""

_WIND = """
[vid.U@A]
source_units = m/s

[vid.V@A]
source_units = m/s

[vid.W@A]
source_units = m/s

[vid.T_SONIC@A]
source_units = K

[metadata.defaults]
profile_id = v1
"""


def _slot_csv(path, seed: int, open_path: bool, n_rows: int = 600) -> None:
    """One half-hour whose gases follow w ``_LAG_SAMPLES`` samples late."""
    rng = np.random.default_rng(seed)
    w = 0.3 * rng.standard_normal(n_rows)
    late = np.roll(w, _LAG_SAMPLES)
    if open_path:
        co2 = 0.0175 - 4e-4 * late + 2e-5 * rng.standard_normal(n_rows)
        h2o = 0.5 + 2e-2 * late + 1e-3 * rng.standard_normal(n_rows)
    else:
        co2 = 400e-6 - 8e-6 * late + 4e-7 * rng.standard_normal(n_rows)
        h2o = 10e-3 + 1e-3 * late + 5e-5 * rng.standard_normal(n_rows)
    cols = [2.0 + 0.4 * rng.standard_normal(n_rows), 0.1 * rng.standard_normal(n_rows), w,
            285.0 + 0.3 * rng.standard_normal(n_rows) + 0.5 * w, co2, h2o]
    path.write_text("\n".join(",".join(f"{c[i]:.8g}" for c in cols)
                              for i in range(n_rows)) + "\n", encoding="utf-8")


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _ini(tmp, name: str, store_dir, extra: str = "") -> object:
    """A project at ``tmp/<name>.ini`` writing to its own output folder, so
    that no run resumes another's checkpoint."""
    out = tmp / f"out_{name}"
    out.mkdir()
    store_line = f"store_dir = {store_dir}\n" if store_dir is not None else ""
    ini = tmp / f"{name}.ini"
    ini.write_text(
        f"[project]\nid = {name.upper()}\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {tmp / 'metadata.ini'}\n\n"
        f"[io]\nraw_data_dir = {tmp / 'raw'}\noutput_dir = {out}\n{store_line}\n"
        "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        f"{extra}"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")
    return ini


def _cli(ini, *argv) -> list[str]:
    lines = _Lines()
    log = logging.getLogger("fluxit")
    log.addHandler(lines)
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(sys, "argv", ["python", *argv, "--project-settings", str(ini)])
            fluxit_run.main()
    finally:
        log.removeHandler(lines)
    return lines.lines


def _output(ini) -> pd.DataFrame:
    name = ini.stem
    (path,) = (ini.parent / f"out_{name}").glob(f"fluxit__{name.upper()}__output.csv")
    df = pd.read_csv(path)
    df = df[df["status"] == "ok"].copy()              # a units row may follow the header
    if "CO2_TLAG_USED" in df.columns:
        df["CO2_TLAG_USED"] = pd.to_numeric(df["CO2_TLAG_USED"])
    return df


@pytest.fixture(scope="module", params=["closed", "open"])
def station(request, tmp_path_factory):
    open_path = request.param == "open"
    tmp = tmp_path_factory.mktemp(f"default_timelag_{request.param}")
    raw = tmp / "raw"
    raw.mkdir()
    (tmp / "metadata.ini").write_text(_SITE + (_OPEN if open_path else _CLOSED) + _WIND,
                                      encoding="utf-8")
    for i, stamp in enumerate(_STAMPS):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, open_path=open_path)
    store_dir = tmp / "store"
    ini = _ini(tmp, "onboard", store_dir)
    _cli(ini, "onboard", "ec")
    _cli(ini, "reduce")
    return {"tmp": tmp, "store": store_dir, "path": request.param}


# -- the reader ---------------------------------------------------------------

@pytest.mark.parametrize("settings", [{}, {"raw.compensate_timelag": ""},
                                      {"raw.compensate_timelag": "  "}])
def test_no_method_named_reads_as_optimized(settings):
    assert DEFAULT_METHOD == "optimized"
    assert timelag_method(settings) == "optimized"


@pytest.mark.parametrize(("word", "method"), [("none", "none"), ("off", "none"),
                                              ("covmax", "covmax"), ("Optimised", "optimized")])
def test_a_named_method_is_read_as_named(word, method):
    assert timelag_method({"raw.compensate_timelag": word}) == method


def test_a_run_writes_only_the_fallback_and_leaves_a_named_method_alone():
    """On a reduced record the settings stay as the project wrote them (the
    reuse cache's identity is the project's settings, an absent key the
    code's default); without one, covmax is a computation of its own and is
    written, so that its cache identity is its own too."""
    reduced: dict = {}
    assert name_default_timelag(reduced, None) == "optimized"
    assert reduced == {}
    bare: dict = {}
    assert name_default_timelag(bare, "there is no store") == NO_RECORD_DEFAULT_METHOD
    assert NO_RECORD_DEFAULT_METHOD == "covmax"
    assert bare == {"raw.compensate_timelag": "covmax"}
    named = {"raw.compensate_timelag": "none"}
    assert name_default_timelag(named, None) is None
    assert name_default_timelag(named, "there is no store") is None
    assert named == {"raw.compensate_timelag": "none"}


# -- process on a store ---------------------------------------------------------

def test_no_method_named_runs_optimized_with_the_station_default(station):
    ini = _ini(station["tmp"], "unnamed", station["store"])
    log = _cli(ini, "process")
    assert any(line.startswith("No time-lag method is named: each gas is shifted by optimized")
               for line in log)
    assert "Using the station's default time-lag assessment (30 min)." in log
    assert not any(s.made_by == "run" for s in saved_assessments(Store.open(station["store"]), 1800))
    df = _output(ini)
    assert len(df) == len(_STAMPS)
    assert set(df["TIMELAG_DETECTION_METHOD"]) == {"optimized"}
    # The 0.4 s the gases lag w, found inside the windows.
    np.testing.assert_allclose(df["CO2_TLAG_USED"], _LAG_SAMPLES / _FS, atol=1e-9)
    assert set(df["CO2_TLAG_DECISION"]) == {"found"}


def test_a_store_without_a_default_has_one_fitted_first(station):
    """As a run naming ``optimized`` does (fluxit-170): the run fits its own
    time-lag assessment and keeps it as ``run-<UTC>``."""
    tmp = station["tmp"]
    store_dir = tmp / "store_no_default"
    shutil.copytree(station["store"], store_dir)
    Store.open(store_dir).assessment_file(1800, "default", "timelag").unlink()
    ini = _ini(tmp, "nodefault", store_dir)
    log = _cli(ini, "process")
    assert any(line.startswith("The time-lag step fits its own assessment: the station "
                               "holds no default; keeping it as 'run-") for line in log)
    (own,) = [s for s in saved_assessments(Store.open(store_dir), 1800) if s.made_by == "run"]
    assert set(own.kinds) == {"timelag"} and own.kinds["timelag"]["file"].is_file()
    assert set(_output(ini)["TIMELAG_DETECTION_METHOD"]) == {"optimized"}


def test_none_stays_a_method_a_project_can_name(station):
    ini = _ini(station["tmp"], "named_none", station["store"],
               "[raw]\ncompensate_timelag = none\n\n")
    log = _cli(ini, "process")
    assert not any("time-lag assessment" in line or "No time-lag method" in line
                   for line in log)
    df = _output(ini)
    assert len(df) == len(_STAMPS)
    assert set(df["TIMELAG_DETECTION_METHOD"]) == {"none"}
    assert "CO2_TLAG_USED" not in df.columns          # no lag decided, none written


# -- process without a store ----------------------------------------------------

def test_without_a_store_no_method_named_searches_round_the_nominal(station):
    ini = _ini(station["tmp"], "storeless", None)
    log = _cli(ini, "process")
    assert any(line.startswith("No time-lag method is named and there is no store to assess "
                               "lags in: each gas is shifted by covmax") for line in log)
    df = _output(ini)
    assert set(df["TIMELAG_DETECTION_METHOD"]) == {"covmax"}
    np.testing.assert_allclose(df["CO2_TLAG_USED"], _LAG_SAMPLES / _FS, atol=1e-9)


def test_a_store_without_a_reduction_searches_round_the_nominal(station):
    """Onboarded and never reduced over the period: no record to assess, so
    covmax, said in the log, where a named ``optimized`` stops for want of
    the reduction."""
    tmp = station["tmp"]
    store_dir = tmp / "store_unreduced"
    shutil.copytree(station["store"], store_dir)
    shutil.rmtree(Store.open(store_dir).reduction_dir_for(1800))
    ini = _ini(tmp, "unreduced", store_dir)
    log = _cli(ini, "process")
    assert any(line.startswith("No time-lag method is named and the store holds no reduction "
                               "over 30 minutes to assess lags in: each gas is shifted by covmax")
               for line in log)
    df = _output(ini)
    assert len(df) == len(_STAMPS)
    assert set(df["TIMELAG_DETECTION_METHOD"]) == {"covmax"}
    np.testing.assert_allclose(df["CO2_TLAG_USED"], _LAG_SAMPLES / _FS, atol=1e-9)
