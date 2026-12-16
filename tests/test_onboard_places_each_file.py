"""Onboarding places every file in time, and reads it, with its own metadata.

A file name is a local time until metadata turns it into a slot: the UTC
offset, the timestamp convention, the start/end reference and the file-name
template. The acquisition profile says which column is which. Every one of
them can change mid-record, and onboarding resolved all of them once, from
the base state, for every file. US-Jo3 2021 had 2374 of 2711 archive names
read one hour off that way.
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from fluxit import run as fluxit_run
from fluxit.metadata import build_md_index
from fluxit.onboard_biomet import ICOS_L2_SPEC, _read_table_under_each_state
from fluxit.store import BIOMET_TS_START, ONBOARD_RECIPE_VERSION, Store
from fluxit.timeline import _PLACEMENT_WARNED, FileClock, build_timeline

DAY = 1735689600          # 2025-01-01T00:00:00Z
T = DAY + 3600            # the change: 2025-01-01T01:00:00Z


def _index(**changed) -> dict:
    """A metadata index whose base state is UTC+00:00, local-standard,
    start-stamped names; ``changed`` keys take effect at ``T``."""
    flat = {"Site.latitude": "48.0", "Site.longitude": "2.0",
            "Site.utc_offset": "+00:00", "Site.input_timestamp": "local_standard",
            "Site.input_timestamp_reference": "start",
            "project.file_name_template": "yyyymmdd_HHMM_test.csv"}
    flat.update(changed.pop("base", {}))
    changes = [(T, dict(changed))] if changed else []
    return build_md_index({"flat": flat, "instruments": {}, "vids": {},
                           "profiles": {}}, changes)


def _placed(clock: FileClock, *names: str) -> list[int]:
    return [clock.place(n)[0] - DAY for n in names]


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

def test_each_file_takes_the_utc_offset_of_its_own_time():
    clock = FileClock.from_index(_index(**{"Site.utc_offset": "+01:00"}))
    assert _placed(clock, "20250101_0000_test.csv", "20250101_0030_test.csv",
                   "20250101_0200_test.csv", "20250101_0230_test.csv") \
        == [0, 1800, 3600, 5400]


def test_a_logger_switched_from_local_time_to_utc():
    clock = FileClock.from_index(_index(base={"Site.utc_offset": "+02:00"},
                                        **{"Site.input_timestamp": "utc"}))
    assert _placed(clock, "20250101_0000_test.csv", "20250101_0500_test.csv") \
        == [-7200, 5 * 3600]


def test_a_change_of_start_end_reference():
    clock = FileClock.from_index(_index(**{"Site.input_timestamp_reference": "end"}))
    assert _placed(clock, "20250101_0000_test.csv", "20250101_0200_test.csv") \
        == [0, 5400]


def test_a_change_of_file_name_template():
    clock = FileClock.from_index(_index(**{"project.file_name_template":
                                           "site_yyyymmddHHMM.csv"}))
    assert _placed(clock, "20250101_0000_test.csv", "site_202501010100.csv") == [0, 3600]
    assert clock.place("junk.csv") is None


def test_a_name_in_repeated_local_time_is_placed_early_and_reported(caplog):
    """After a switch from UTC+02:00 local time to UTC, the names 01:00 to
    03:00 were written twice."""
    clock = FileClock.from_index(_index(base={"Site.utc_offset": "+02:00"},
                                        **{"Site.input_timestamp": "utc"}))
    _PLACEMENT_WARNED.clear()          # reported once per process
    with caplog.at_level("WARNING"):
        assert _placed(clock, "20250101_0200_test.csv") == [0]
    assert "repeats local times" in caplog.text


def test_a_name_in_skipped_local_time_is_placed_early_and_reported(caplog):
    clock = FileClock.from_index(_index(**{"Site.utc_offset": "+01:00"}))
    _PLACEMENT_WARNED.clear()          # reported once per process
    with caplog.at_level("WARNING"):
        assert _placed(clock, "20250101_0100_test.csv") == [0]
    assert "dated inside the time it covers" in caplog.text


def test_an_archives_own_first_sample_decides_a_name_the_change_leaves_open(caplog):
    clock = FileClock.from_index(_index(base={"Site.utc_offset": "+02:00"},
                                        **{"Site.input_timestamp": "utc"}))
    _PLACEMENT_WARNED.clear()
    with caplog.at_level("WARNING"):
        ts, _keys = clock.place("20250101_0200_test.csv", near=DAY + 7200 + 3)
    assert ts - DAY == 7200
    assert "reads as" not in caplog.text
    assert not clock.is_decided("20250101_0200_test.csv")
    assert clock.is_decided("20250101_0500_test.csv")


def test_the_first_sample_of_a_ghg_archive(tmp_path):
    import zipfile
    from fluxit.onboard import ghg_payload_start

    arc = tmp_path / "2025-01-01T000000_x.ghg"
    with zipfile.ZipFile(arc, "w") as zf:
        zf.writestr("2025-01-01T000000_x-biomet.data", "DATAH\tDATE\nDATA\t9\n")
        zf.writestr("2025-01-01T000000_x.data",
                    "Model:\tLI-7500DS\nTimezone:\tEtc/GMT-1\n"
                    "DATAH\tSeconds\tNanoseconds\nDATA\t1735689600\t50000000\n")
    assert ghg_payload_start(arc) == DAY
    assert ghg_payload_start(tmp_path / "missing.ghg") is None


def test_the_store_less_timeline_places_each_file(tmp_path):
    for stamp in ("0000", "0030", "0200", "0230"):
        (tmp_path / f"20250101_{stamp}_test.csv").write_text("1,2,3\n", encoding="utf-8")
    syscfg = SimpleNamespace(input_dir=tmp_path, glob_pattern="*.csv",
                             slot_seconds=1800, cfg={})
    md = _index(**{"Site.utc_offset": "+01:00"})
    slots = build_timeline(syscfg, md["base"]["flat"], md)
    assert [s.timestamp - DAY for s in slots] == [0, 1800, 3600, 5400]
    assert [s.ts_label for s in slots][-1] == "20250101_0300"      # +01:00, end


def test_biomet_records_take_the_offset_and_units_of_their_own_time(tmp_path):
    csv = tmp_path / "meteo.csv"
    csv.write_text("TIMESTAMP_START,TIMESTAMP_END,TA\n"
                   "202501010000,202501010030,5.0\n"
                   "202501010030,202501010100,6.0\n"
                   "202501010200,202501010230,280.0\n"
                   "202501010230,202501010300,281.0\n", encoding="utf-8")
    md = _index(**{"Site.utc_offset": "+01:00", "biomet.vid.TA.source_units": "K"})
    out, units = _read_table_under_each_state(csv, ICOS_L2_SPEC, {}, "", md,
                                              FileClock.from_index(md))
    assert list(out[BIOMET_TS_START] - DAY) == [0, 1800, 3600, 5400]
    assert units["TA"] == "K"
    assert list(out["TA"]) == pytest.approx([278.15, 279.15, 280.0, 281.0])


# ---------------------------------------------------------------------------
# Through onboarding
# ---------------------------------------------------------------------------

_MD = """[Site]
latitude = 48.476
longitude = 2.780
sampling_frequency = 0.00111
utc_offset = +00:00
input_timestamp = local_standard
input_timestamp_reference = start

[instrument.main]
id = main
type = anemometer
model = custom
path_length = 125
hpath_length = 110
response_time = 20
height = 3.0

[profile.test]
separator = comma
header_rows = 0
columns = U@main, V@main, W@main
expected_cols = 3

[vid.U@main]
source_units = m/s

[vid.V@main]
source_units = m/s

[vid.W@main]
source_units = m/s

[metadata.defaults]
profile_id = test
"""


class _InlineFuture:
    def __init__(self, fn, *args, **kwargs):
        try:
            self._result, self._exc = fn(*args, **kwargs), None
        except Exception as e:           # noqa: BLE001 - re-raised in result()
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

    def __exit__(self, *exc):
        return False

    def submit(self, fn, *args, **kwargs):
        return _InlineFuture(fn, *args, **kwargs)


@pytest.fixture
def site(tmp_path, monkeypatch):
    raw, out, store_dir = tmp_path / "raw", tmp_path / "out", tmp_path / "store"
    raw.mkdir()
    out.mkdir()
    md = tmp_path / "metadata.ini"
    md.write_text(_MD, encoding="utf-8")
    ini = tmp_path / "project.ini"
    changes = tmp_path / "changes.csv"

    def add(stamp: str, rows: str = "1,2,0.10\n3,4,-0.05\n"):
        (raw / f"20250101_{stamp}_test.csv").write_text(rows, encoding="utf-8")

    def configure(*change_rows: tuple[str, str]):
        chg = ""
        if change_rows:
            changes.write_text("timestamp_utc,key,value\n" + "".join(
                f"2025-01-01T01:00:00Z,{k},{v}\n" for k, v in change_rows),
                encoding="utf-8")
            chg = f"changes.path = {changes}\nchanges.format = long\n"
        ini.write_text(
            "[project]\nid = TEST\nversion = 0.0.1\n"
            "file_name_template = yyyymmdd_HHMM_test.csv\n\n"
            f"[metadata]\nbase_file = {md}\n{chg}\n"
            f"[io]\nraw_data_dir = {raw}\noutput_dir = {out}\n"
            f"store_dir = {store_dir}\n\n"
            "[time]\nslot_minutes = 30\n\n"
            "[runtime]\nnum_workers = 1\nretries = 1\n\n"
            "[units]\nenabled = true\n\n"
            "[output]\ndynamic_filename_pattern = fluxit__${id}__output.csv\n",
            encoding="utf-8")

    def cli(*argv):
        monkeypatch.setattr(fluxit_run, "ProcessPoolExecutor", _InlineExecutor)
        monkeypatch.setattr(fluxit_run, "as_completed", lambda futures: futures)
        monkeypatch.setattr(sys, "argv",
                            ["python", *argv, "--project-settings", str(ini)])
        fluxit_run.main()

    def set_recipe(n: int):
        path = store_dir / "manifest.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["onboard_recipe"] = n
        path.write_text(json.dumps(doc), encoding="utf-8")

    configure()
    return SimpleNamespace(store=store_dir, out=out, add=add, configure=configure,
                           cli=cli, set_recipe=set_recipe)


def _slot_times(store_dir) -> list[int]:
    return sorted(s.timestamp - DAY for s in Store.open(store_dir).manifest.file_index)


def test_onboarding_places_each_file_with_its_own_offset(site):
    for stamp in ("0000", "0030", "0200", "0230"):
        site.add(stamp)
    site.configure(("Site.utc_offset", "+01:00"))
    site.cli("onboard", "ec")
    assert _slot_times(site.store) == [0, 1800, 3600, 5400]

    # Wind alone (no sonic temperature, no gas) never gives a slot a flux; the
    # rows are written and the run says so in its exit status.
    with pytest.raises(SystemExit) as exc:
        site.cli("process")
    assert exc.value.code == fluxit_run.EXIT_NO_FLUX
    out = pd.read_csv(site.out / "fluxit__TEST__output.csv")
    assert list(out["TIMESTAMP_START"]) == [202501010000, 202501010030,
                                            202501010200, 202501010230]


def test_onboarding_reads_a_file_with_the_profile_of_its_own_time(site):
    site.add("0000", "1,2,0.10\n3,4,-0.05\n")
    site.add("0100", "0.5,6,5\n-0.5,8,7\n")
    site.configure(("profile.test.columns", '"W@main, V@main, U@main"'))
    site.cli("onboard", "ec")

    store = Store.open(site.store)
    first_u = {s.timestamp - DAY: float(store.read_file(s)["U@main"].iloc[0])
               for s in store.manifest.file_index}
    assert first_u == {0: 1.0, 3600: 5.0}


def test_a_store_from_the_older_recipe_is_refused_then_rebuilt(site, caplog):
    for stamp in ("0000", "0030", "0200", "0230"):
        site.add(stamp)
    site.configure(("Site.utc_offset", "+01:00"))
    site.cli("onboard", "ec")
    site.set_recipe(0)

    with pytest.raises(ValueError, match="older recipe"):
        site.cli("process")

    with caplog.at_level("WARNING"):
        site.cli("onboard", "ec")
    assert "onboarded by an older recipe" in caplog.text
    assert Store.open(site.store).manifest.onboard_recipe == ONBOARD_RECIPE_VERSION
    assert _slot_times(site.store) == [0, 1800, 3600, 5400]


def test_a_single_state_store_from_the_older_recipe_is_only_stamped(site, caplog):
    for stamp in ("0000", "0030"):
        site.add(stamp)
    site.cli("onboard", "ec")
    site.set_recipe(0)

    with caplog.at_level("INFO"):
        site.cli("onboard", "ec")
    assert "older recipe" not in caplog.text
    assert "Nothing to onboard: 2 file(s)" in caplog.text
    assert Store.open(site.store).manifest.onboard_recipe == ONBOARD_RECIPE_VERSION


def test_a_store_of_recipe_1_holding_a_nul_padded_file_is_rebuilt(site, caplog):
    """Recipe 1 read a text file padded with NUL bytes up to the first NUL,
    the line it cut off a sample (fluxit-069); a store holding one is
    rebuilt, even under metadata of a single state."""
    site.add("0000")
    site.add("0030", "1,2,0.10\n3,4,-0.05\n5,6," + "\x00" * 32)
    site.cli("onboard", "ec")
    site.set_recipe(1)

    with caplog.at_level("WARNING"):
        site.cli("onboard", "ec")
    assert "onboarded by an older recipe (1; this build is 2)" in caplog.text
    assert "1 text file(s) padded with NUL bytes" in caplog.text
    manifest = Store.open(site.store).manifest
    assert manifest.onboard_recipe == ONBOARD_RECIPE_VERSION
    assert sorted(e.n_rows for e in manifest.file_index) == [2, 2]
    assert [n["values"]["file"] for n in manifest.onboard_notes
            if n["code"] == "file-nul-padded"] == ["20250101_0030_test.csv"]


def test_a_store_of_recipe_1_without_nul_padding_is_only_stamped(site, caplog):
    site.add("0000")
    site.cli("onboard", "ec")
    site.set_recipe(1)
    with caplog.at_level("INFO"):
        site.cli("onboard", "ec")
    assert "older recipe" not in caplog.text
    assert Store.open(site.store).manifest.onboard_recipe == ONBOARD_RECIPE_VERSION


def test_a_clock_of_many_states_works_out_its_templates_and_placements_once():
    """A clock is asked for its templates and its distinct placements for
    every file it places; they depend on its states alone, so they are worked
    out when it is built -- first of each, in state order, as before."""
    flat = {"Site.utc_offset": "+00:00", "Site.input_timestamp": "local_standard",
            "Site.input_timestamp_reference": "start",
            "project.file_name_template": "yyyymmdd_HHMM_test.csv"}
    changes = [(DAY + 600 * i, {"Site.canopy_height": str(i)}) for i in range(1, 400)]
    changes += [(DAY + 400 * 600, {"Site.utc_offset": "+01:00"}),
                (DAY + 401 * 600, {"project.file_name_template": "yyyymmddHHMM.csv"}),
                (DAY + 402 * 600, {"Site.utc_offset": "+00:00"})]
    clock = FileClock.from_index(build_md_index({"flat": flat, "instruments": {}, "vids": {},
                                                 "profiles": {}}, changes))
    assert clock.n_states == 403
    assert clock.templates == ["yyyymmdd_HHMM_test.csv", "yyyymmddHHMM.csv"]
    distinct = clock._distinct_placements()
    assert [clock._keys.index(k) for k in distinct] == [0, 400]
    assert clock.place("20250101_0200_test.csv") == (DAY + 7200, clock.keys_at(DAY + 7200))
