"""The one-slot trace (aqueduct task fluxit-137): one half-hour taken through
a project's raw steps, step by step, ends where a run ends.

A real ``fluxit run`` (onboard -> reduce -> process) on a small store, then
``trace_slot`` on each of its slots with the same project: the trace's output
row equals the row the run wrote, every step of ``RAW_PIPELINE`` is in it in
order, each step's masks show what it did, and the trace writes nothing."""
from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd
import pytest
from test_planar_fit_e2e import _MD, _slot_csv  # tests/ is on sys.path

from fluxit import run as fluxit_run
from fluxit.slot_trace import trace_slot
from fluxit.steps.raw.pipeline import RAW_PIPELINE
from fluxit.store import Store

_STAMPS = ("20250101_0000", "20250101_0030", "20250101_0100", "20250101_0130")
_T0 = 1735689600  # 2025-01-01 00:00 UTC
_SPIKES = (100, 400, 700)       # W records made spikes (inside |W| <= 10 m/s)
_HOT = (300, 301, 302)          # T_SONIC records out of the plausible range


def _project_text(tmp, raw, out, store):
    return ("[project]\nid = TR\nversion = 0.0.1\n"
            "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
            f"[metadata]\nbase_file = {tmp / 'metadata.ini'}\n\n"
            f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\nstore_dir = {store}\n\n"
            "[time]\nslot_minutes = 30\ninput_timezone = UTC\n\n"
            "[runtime]\nnum_workers = 1\nretries = 1\n\n"
            "[units]\nenabled = true\n\n"
            "[raw]\nfilter_physical_thresholds = default\ndespike_raw_data = mauder13\n"
            "interpolate_gaps = linear\ncorrect_anemometer_tilt = double\n"
            "detrend_raw_data = linear\ncompensate_timelag = covmax\n\n"
            "[flux_computation]\ncorrect_spectral_attenuations = moncrieff97\n\n"
            "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n")


def _doctor(path):
    """Spikes in W, an implausible sonic temperature, and a trend in CO2."""
    lines = path.read_text(encoding="utf-8").splitlines()
    for i in _SPIKES:
        f = lines[i].split(",")
        f[2] = "6.5"
        lines[i] = ",".join(f)
    for i in _HOT:
        f = lines[i].split(",")
        f[3] = "500"
        lines[i] = ",".join(f)
    for i in range(len(lines)):
        f = lines[i].split(",")
        f[4] = f"{float(f[4]) + 2e-9 * i:.6g}"
        lines[i] = ",".join(f)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("slot_trace")
    raw, out, store = tmp / "raw", tmp / "out", tmp / "store"
    raw.mkdir()
    out.mkdir()
    (tmp / "metadata.ini").write_text(_MD, encoding="utf-8")
    for i, stamp in enumerate(_STAMPS):
        _slot_csv(raw / f"{stamp}_test.csv", seed=i + 1, n_rows=1200, speed=2.0 + 0.5 * i,
                  direction_deg=40.0 + 50.0 * i)
        _doctor(raw / f"{stamp}_test.csv")
    ini = tmp / "project.ini"
    ini.write_text(_project_text(tmp, raw, out, store), encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["python", "run", "--project-settings", str(ini)])
        fluxit_run.main()
    (path,) = out.glob("fluxit__TR__output.csv")
    written = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {"ini": ini, "store": store, "out": out, "written": written}


def _snapshot(root):
    return {p.relative_to(root): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


def _written_row(site, ts):
    df = site["written"]
    rows = df[df["timestamp"] == str(ts)]
    assert len(rows) == 1
    return rows.iloc[0]


def _equal(text: str, value) -> bool:
    if isinstance(value, str) or value is None and text == "":
        return text == (value or "")
    missing = value is None or (isinstance(value, float) and math.isnan(value))
    if text in ("-9999", "NaN", "nan", ""):
        return missing or float(value) == -9999
    try:
        number = float(text)
    except ValueError:
        return text == str(value)
    if missing:
        return False
    return math.isclose(number, float(value), rel_tol=1e-12, abs_tol=0.0)


@pytest.mark.parametrize("k", range(len(_STAMPS)))
def test_the_trace_ends_where_the_run_does(site, k):
    ts = _T0 + 1800 * k
    trace = trace_slot(site["store"], ts, site["ini"])
    written = _written_row(site, ts)
    assert written["status"] == "ok"
    common = [c for c in trace.row if c in written.index]
    # The fluxes, the statistics, the QC flags and the corrections are all there.
    for col in ("H", "FC", "LE", "TAU", "USTAR", "FC_SCF", "H_SSITC_TEST"):
        assert col in common, col
    differ = {c: (written[c], trace.row[c]) for c in common if not _equal(written[c], trace.row[c])}
    assert not differ
    assert np.isfinite(float(trace.row["H"])) and np.isfinite(float(trace.row["FC"]))


def test_every_raw_step_is_traced_in_order(site):
    trace = trace_slot(site["store"], _T0 + 1800, site["ini"])
    assert [s.label for s in trace.steps] == [s.label or s.name for s in RAW_PIPELINE]
    assert {s.anemometer for s in trace.steps} == {"A"}
    for previous, step in zip(trace.steps, trace.steps[1:]):
        assert step.before is previous.after
    assert trace.step("detrend_raw_data").setting == "linear"
    assert trace.step("despike_raw_data").setting == "mauder13"


def test_each_step_says_what_it_did(site):
    trace = trace_slot(site["store"], _T0 + 1800, site["ini"])
    sonic_t = next(c for c in trace.steps[0].before if c.startswith("T_SONIC"))
    w = next(c for c in trace.steps[0].before if c.startswith("W@"))
    screen = trace.step("filter_physical_thresholds")
    assert screen.removed[sonic_t].to_numpy().nonzero()[0].tolist() == list(_HOT)
    interp = trace.step("interpolate_gaps")
    assert interp.filled[sonic_t].to_numpy()[list(_HOT)].all()
    spikes = trace.step("despike_raw_data")
    assert spikes.changed[w].to_numpy()[list(_SPIKES)].all()
    assert spikes.results  # the spike counts
    rotation = trace.step("correct_anemometer_tilt")
    assert {"rotation.double.theta", "rotation.double.phi"} <= set(rotation.results)
    assert rotation.changed[w].to_numpy().all()
    detrend = trace.step("detrend_raw_data")
    co2 = next(c for c in detrend.before if c.startswith("CO2"))
    trend = detrend.difference(co2)
    fit = np.polyfit(np.arange(len(trend)), trend, 1)
    assert np.allclose(trend, np.polyval(fit, np.arange(len(trend))), atol=1e-12)
    # Per gas: the search window and the lag found, in seconds.
    lag = next(v for c, v in trace.timelag.items() if c.startswith("CO2"))
    assert lag["min"] <= lag["actual"] <= lag["max"] and lag["method"] == "covmax"
    assert any(k.startswith("qc.") for k in trace.qc) and "H_SSITC_TEST" in trace.qc
    assert trace.spectral["factors"] and trace.thermodynamics
    # The store keeps no plugin, assessment or previous slot for this project.
    assert not any("assessment" in n for n in trace.notes)


def test_the_physical_screen_says_which_bounds_it_applied(site):
    """fluxit-141: the step plots draw the bounds, not only the counts."""
    trace = trace_slot(site["store"], _T0 + 1800, site["ini"])
    screen = trace.step("filter_physical_thresholds")
    sonic_t = next(c for c in screen.before if c.startswith("T_SONIC"))
    assert screen.results[f"nrex.abslim.{sonic_t}"] == len(_HOT)
    assert (screen.results[f"abslim.min.{sonic_t}"],
            screen.results[f"abslim.max.{sonic_t}"]) == (200.0, 350.0)
    assert screen.units[f"abslim.min.{sonic_t}"] == "kelvin"
    counted = {k[len("nrex.abslim."):] for k in screen.results if k.startswith("nrex.abslim.")}
    for col in counted:
        assert screen.results[f"abslim.min.{col}"] < screen.results[f"abslim.max.{col}"]
    # bounds are for the trace: neither the run's file nor the trace's row has them
    assert not [c for c in site["written"].columns if "abslim." in c.lower()]
    assert not [c for c in trace.row if "abslim." in c.lower()]


def test_the_trace_writes_nothing(site):
    before = (_snapshot(site["store"]), _snapshot(site["out"]))
    trace_slot(site["store"], _T0, site["ini"])
    trace_slot(site["store"], _T0, {"raw.detrend_raw_data": "block",
                                    "metadata.base_file": str(site["ini"].parent / "metadata.ini")})
    assert (_snapshot(site["store"]), _snapshot(site["out"])) == before


def test_another_setting_changes_the_trace_and_not_the_run(site):
    flat = {"raw.detrend_raw_data": "block", "time.slot_minutes": "30"}
    block = trace_slot(site["store"], _T0, flat)
    assert block.step("detrend_raw_data").setting == "block"
    linear = trace_slot(site["store"], _T0, site["ini"])
    co2 = next(c for c in linear.step("detrend_raw_data").before if c.startswith("CO2"))
    assert not np.allclose(block.step("detrend_raw_data").difference(co2),
                           linear.step("detrend_raw_data").difference(co2))


@pytest.mark.parametrize("flat", [{"raw.compensate_timelag": "optimized"},
                                  {"raw.compensate_timelag": ""},
                                  {"raw.correct_anemometer_tilt": "planar_fit"}])
def test_an_assessment_the_project_does_not_name_is_found_in_the_store(site, flat):
    """fluxit-181 item 3: the trace looked for the
    station's assessment through ``run.assessment_path_of``, which lives in
    ``fluxit.store``, so a project that names no assessment and reads one
    (an optimized time lag, the default since fluxit-176; a planar fit)
    stopped the trace with an AttributeError. The reduction made the
    station's defaults, which serve these settings: no note."""
    cfg = {"time.slot_minutes": "30",
           "metadata.base_file": str(site["ini"].parent / "metadata.ini"), **flat}
    trace = trace_slot(site["store"], _T0, cfg)
    assert not any("assessment" in n for n in trace.notes), trace.notes


@pytest.fixture(scope="module")
def default_site(site, tmp_path_factory):
    """``site``'s raw data run by a project that names no tilt, no time-lag
    and no spectral method: the default pipeline, as a UI sends it."""
    tmp = tmp_path_factory.mktemp("slot_trace_default")
    out, store = tmp / "out", tmp / "store"
    out.mkdir()
    named = ("correct_anemometer_tilt = ", "compensate_timelag = ",
             "correct_spectral_attenuations = ")
    text = _project_text(site["ini"].parent, site["ini"].parent / "raw", out, store)
    text = "\n".join(ln for ln in text.splitlines() if not ln.startswith(named)) + "\n"
    ini = tmp / "project.ini"
    ini.write_text(text, encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["python", "run", "--project-settings", str(ini)])
        fluxit_run.main()
    (path,) = out.glob("fluxit__TR__output.csv")
    written = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {"ini": ini, "store": store, "written": written}


@pytest.mark.parametrize("k", range(len(_STAMPS)))
def test_a_project_naming_no_method_is_traced_as_the_run_takes_it(default_site, k):
    """fluxit-231: the run writes the tilt and the spectral method a project
    leaves unnamed into its settings (the planar fit; the gases in situ, H
    and TAU after Moncrieff); the trace did not, so it rotated nothing and
    corrected nothing, and a UI's page said FluxIT gave no spectral
    correction factor for half-hours whose output row had five."""
    ts = _T0 + 1800 * k
    trace = trace_slot(default_site["store"], ts, default_site["ini"])
    written = _written_row(default_site, ts)
    assert trace.step("correct_anemometer_tilt").setting == "planar_fit"
    assert np.isfinite(float(trace.row["H_SCF"])) and np.isfinite(float(trace.row["TAU_SCF"]))
    assert written["FC_SCF_PATH"] == trace.row["FC_SCF_PATH"]
    common = [c for c in trace.row if c in written.index]
    differ = {c: (written[c], trace.row[c]) for c in common if not _equal(written[c], trace.row[c])}
    assert not differ


def test_a_slot_outside_the_period_is_refused(site):
    with pytest.raises(ValueError, match="no slot starting at"):
        trace_slot(site["store"], _T0 + 17, site["ini"])


def test_the_trace_asks_for_its_own_slots_biomet_only(site, monkeypatch):
    """fluxit-185: the trace aggregated the whole biomet record (years, on a
    station) to read one half-hour of it; it now asks for its slot alone."""
    import fluxit.biomet as biomet_mod

    asked = []
    whole = biomet_mod.load_biomet_bundle

    def spy(*args, **kwargs):
        asked.append(kwargs.get("slots"))
        return whole(*args, **kwargs)

    monkeypatch.setattr(biomet_mod, "load_biomet_bundle", spy)
    trace_slot(site["store"], _T0 + 1800, site["ini"])
    assert asked == [(_T0 + 1800,)]


def test_the_summary_view_asks_for_the_lags_under_their_stored_names(site):
    """fluxit-137 item 3: ``visualization._summary_columns`` asked for
    ``TIMELAG_ACTUAL_<col>``; the summary stores ``timelag_actual_<col>``."""
    import pyarrow.parquet as pq

    from fluxit.visualization import _summary_columns
    path = Store(site["store"]).reduction_dir_for(1800) / "summary.parquet"
    names = set(pq.read_schema(path).names)
    co2 = next(c[len("timelag_actual_"):] for c in names if c.startswith("timelag_actual_CO2"))
    asked = [c for c in _summary_columns([co2]) if "timelag" in c.lower()]
    assert asked and set(asked) <= names
