"""A store-backed frame must type its columns as a raw-read frame does.

``vid_type_map`` does not repeat the instrument's type. It marks the columns
the gas-analyser steps (time lag, covariances, gas-form conversions, random
uncertainty, measured statistics) treat as gas, and the wind the anemometer
steps treat as wind. The raw reader typed a column ``gas_analyzer`` only when
its base parses as a species form, on a gas analyser or an integrated
instrument; the store reader copied the instrument's type onto every column
the instrument owned. Two consequences, both on real stations:

* an analyser that logs its ambient ``TA`` / ``PA`` (LI-7500 dialect, US-Jo3)
  had them selected for time-lag compensation, where ``covmax`` asked the
  species registry whether the species of ``TA`` -- None -- sorbs, and every
  slot failed; ``constant`` shifted the ambient columns by the gas's lag;
* an IRGASON's gas columns were typed ``integrated``, which no gas step
  selects, so a store run computed no gas covariances while the raw run did.

The runs below process the same files from raw and from the store and must
agree.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from fluxit import run as fluxit_run
from fluxit.io import load_window_from_store, vid_column_type

_SITE = """[Site]
latitude = 32.712
longitude = -106.830
elevation = 1322.8
canopy_height = 0.1
sampling_frequency = 10
utc_offset = +00:00
input_timestamp = utc
input_timestamp_reference = start
"""

_SEPARATE = """
[instrument.A]
id = sonic
type = anemometer
model = csat3b
height = 2.75
north_offset = 0
wformat = uvw
wref = spar

[instrument.B]
id = irga
type = gas_analyzer
model = li7500ds
path_type = open
offset_east = -16
offset_north = -15
offset_vertical = 0

[profile.p]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MOLAR_DENSITY@B, H2O_MOLAR_DENSITY@B, TA@B, PA@B
expected_cols = 8
"""

_INTEGRATED = """
[instrument.A]
id = irgason
type = integrated
model = irgason
height = 2.75
north_offset = 0
wformat = uvw
wref = spar
path_type = open
; the registry's IRGASON entry is incomplete: Campbell publishes no optical
; path width and no time constant, so a site declares them
ga_path_width = 10
ga_response_time = 100

[profile.p]
separator = comma
header_rows = 0
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MOLAR_DENSITY@A, H2O_MOLAR_DENSITY@A, TA@A, PA@A
expected_cols = 8
"""

_UNITS = {"U": "m/s", "V": "m/s", "W": "m/s", "T_SONIC": "degC",
          "CO2_MOLAR_DENSITY": "mmol/m^3", "H2O_MOLAR_DENSITY": "mmol/m^3",
          "TA": "degC", "PA": "kPa"}

_LAYOUTS = {
    "separate": (_SEPARATE, {"U": "A", "V": "A", "W": "A", "T_SONIC": "A",
                             "CO2_MOLAR_DENSITY": "B", "H2O_MOLAR_DENSITY": "B",
                             "TA": "B", "PA": "B"}),
    "integrated": (_INTEGRATED, {base: "A" for base in _UNITS}),
}


def _metadata(layout: str) -> str:
    instruments, handles = _LAYOUTS[layout]
    vids = "".join(f"\n[vid.{base}@{handle}]\nsource_units = {_UNITS[base]}\n"
                   for base, handle in handles.items())
    return _SITE + instruments + vids + "\n[metadata.defaults]\nprofile_id = p\n"


def _slot_csv(path, seed, n_rows=18000):         # half an hour at 10 Hz
    rng = np.random.default_rng(seed)
    w = 0.2 * rng.standard_normal(n_rows)
    cols = [
        2.0 + 0.4 * rng.standard_normal(n_rows),
        0.1 * rng.standard_normal(n_rows),
        w,
        20.0 + 0.3 * rng.standard_normal(n_rows) + 0.5 * w,
        # the gas lags w by 3 samples, so covmax has something to find
        16.0 + 0.2 * rng.standard_normal(n_rows) - 1.5 * np.roll(w, 3),
        400.0 + 5.0 * rng.standard_normal(n_rows) + 20.0 * np.roll(w, 3),
        20.0 + 0.3 * rng.standard_normal(n_rows),
        87.0 + 0.01 * rng.standard_normal(n_rows),
    ]
    rows = [",".join(f"{c[i]:.6g}" for c in cols) for i in range(n_rows)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _project(path, md, raw, out, store, method):
    store_line = f"store_dir = {store}\n" if store else ""
    path.write_text(
        "[project]\nid = TYPES\nversion = 0.0.1\n"
        "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
        f"[metadata]\nbase_file = {md}\n\n"
        f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n{store_line}\n"
        "[time]\nslot_minutes = 30\n\n"
        "[runtime]\nnum_workers = 1\nretries = 1\n\n"
        "[units]\nenabled = true\n\n"
        f"[raw]\ncompensate_timelag = {method}\n\n"
        "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
        encoding="utf-8")


class _InlineFuture:
    def __init__(self, fn, *args, **kwargs):
        try:
            self._result, self._exc = fn(*args, **kwargs), None
        except Exception as e:  # noqa: BLE001 -- re-raised by result()
            self._result, self._exc = None, e

    def result(self):
        if self._exc:
            raise self._exc
        return self._result


class _InlineExecutor:
    def __init__(self, *args, **kwargs):
        init = kwargs.get("initializer")
        if init is not None:
            init(*kwargs.get("initargs", ()))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def submit(self, fn, *args, **kwargs):
        return _InlineFuture(fn, *args, **kwargs)


def _cli(monkeypatch, *argv):
    monkeypatch.setattr(fluxit_run, "ProcessPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(fluxit_run, "as_completed", lambda futures: futures)
    monkeypatch.setattr(sys, "argv", ["python", *argv])
    fluxit_run.main()


def _site(tmp_path, layout):
    raw = tmp_path / "raw"
    raw.mkdir()
    _slot_csv(raw / "20250101_0000_test.csv", seed=1)
    _slot_csv(raw / "20250101_0030_test.csv", seed=2)
    md = tmp_path / "metadata.ini"
    md.write_text(_metadata(layout), encoding="utf-8")
    return raw, md


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("base, inst_type, expected", [
    ("U", "anemometer", "anemometer"),
    ("T_SONIC", "integrated", "anemometer"),
    ("W", "gas_analyzer", None),
    ("CO2_MOLAR_DENSITY", "gas_analyzer", "gas_analyzer"),
    ("H2O_MIXING_RATIO", "integrated", "gas_analyzer"),
    ("CH4_MOLE_FRACTION", "anemometer", None),
    ("TA", "gas_analyzer", None),
    ("PA", "integrated", None),
    ("T_CELL", "gas_analyzer", None),
    ("GA_DIAG", "gas_analyzer", None),
    ("CO2_MOLAR_DENSITY", "", None),
])
def test_vid_column_type(base, inst_type, expected):
    assert vid_column_type(base, inst_type) == expected


@pytest.mark.parametrize("layout", ["separate", "integrated"])
def test_store_frame_types_columns_like_the_raw_reader(tmp_path, monkeypatch, layout):
    raw, md = _site(tmp_path, layout)
    store = tmp_path / "store"
    (tmp_path / "out").mkdir()
    ini = tmp_path / "project.ini"
    _project(ini, md, raw, tmp_path / "out", store, "none")
    _cli(monkeypatch, "onboard", "--project-settings", str(ini))

    instruments = ({"instrument.A": {"type": "anemometer"},
                    "instrument.B": {"type": "gas_analyzer"}}
                   if layout == "separate" else
                   {"instrument.A": {"type": "integrated"}})
    d = load_window_from_store(store, 1735689600, 1800, instruments)
    assert not d.empty
    gas = "B" if layout == "separate" else "A"
    assert d.attrs["vid_type_map"] == {
        "U@A": "anemometer", "V@A": "anemometer", "W@A": "anemometer",
        "T_SONIC@A": "anemometer",
        f"CO2_MOLAR_DENSITY@{gas}": "gas_analyzer",
        f"H2O_MOLAR_DENSITY@{gas}": "gas_analyzer",
    }
    assert d.attrs["vid_inst_map"][f"TA@{gas}"] == gas

    from fluxit.steps.raw.compensate_timelag import _select_timelag_columns
    assert sorted(_select_timelag_columns(d)) == [f"CO2_MOLAR_DENSITY@{gas}",
                                                   f"H2O_MOLAR_DENSITY@{gas}"]


# ---------------------------------------------------------------------------
# Through the pipeline: raw and store agree, ambient columns are not lagged
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["covmax", "constant"])
@pytest.mark.parametrize("layout", ["separate", "integrated"])
def test_store_run_matches_raw_run_with_ambient_columns(tmp_path, monkeypatch,
                                                        layout, method):
    raw, md = _site(tmp_path, layout)
    frames = {}
    for source in ("raw", "store"):
        out = tmp_path / f"out_{source}"
        out.mkdir()
        store = tmp_path / "store" if source == "store" else None
        ini = tmp_path / f"project_{source}.ini"
        _project(ini, md, raw, out, store, method)
        if store is not None:
            _cli(monkeypatch, "onboard", "--project-settings", str(ini))
            _cli(monkeypatch, "process", "--project-settings", str(ini))
        else:
            _cli(monkeypatch, "--project-settings", str(ini))
        df = pd.read_csv(out / "fluxit__TYPES__output.csv")
        assert (df["status"] == "ok").all(), df[["status", "reason"]].to_string()
        frames[source] = df

    for df in frames.values():
        assert df["CO2_TLAG_USED"].notna().all() and df["H2O_TLAG_USED"].notna().all()
        assert not {"TA_TLAG_USED", "PA_TLAG_USED"} & set(df.columns)

    drop = ["file_path", "file_hash"]
    pd.testing.assert_frame_equal(
        frames["raw"].drop(columns=drop).reset_index(drop=True),
        frames["store"].drop(columns=drop).reset_index(drop=True),
        check_exact=False, rtol=1e-9)
