"""The GHG scrape over a set of sources.

``scrape_ghg_folder`` and ``--from-ghg`` take one folder or several sources,
folders (walked recursively, as onboarding walks ``io.raw_data_dir``) and/or
single ``.ghg`` archives. The timeline is the one a flat folder holding their
union gives -- base = the earliest state of the union, changes from the
union -- and a bare archive name held twice is an error naming both paths.

Synthetic archives; ``test_several_sources_bench.py`` repeats the substance
on the bench's real ones. Onboarding over a set is
``test_onboard_several_sources.py``.
"""
from __future__ import annotations

import pathlib
import re
import zipfile

import pytest

from fluxit.build_metadata_timeline import (
    collect_ghg_archives,
    scrape_ghg_folder,
)
from fluxit.build_metadata_timeline import (
    main as timeline_main,
)
from fluxit.io import (
    SourceCollisionError,
    check_name_collisions,
    describe_sources,
    find_source_files,
)

_FIXTURE = (pathlib.Path(__file__).resolve().parent
            / "e2e" / "configs" / "frfon_test1_minimal" / "FR-Fon.metadata")


# ── io: the set of sources ───────────────────────────────────────────────

def test_sources_are_walked_recursively_and_a_file_counts_once(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    (a / "sub").mkdir(parents=True)
    b.mkdir()
    for p in (a / "1.csv", a / "sub" / "2.csv", b / "3.csv", b / "x.txt"):
        p.write_text("1\n", encoding="utf-8")

    found = find_source_files([a, b / "3.csv", a / "sub"], glob_pattern="*.csv")
    assert sorted(pathlib.Path(f).name for f in found) == ["1.csv", "2.csv", "3.csv"]
    # A single folder lists exactly what the one-folder walk always listed.
    assert sorted(find_source_files(a)) == sorted(str(p) for p in (a / "1.csv", a / "sub" / "2.csv"))
    # A named file outside the pattern is not read.
    assert find_source_files([b / "x.txt"], glob_pattern="*.csv") == []
    assert describe_sources(a) == str(a)


def test_a_name_held_twice_is_an_error_naming_both_paths(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "f.csv").write_text("1\n", encoding="utf-8")
    (b / "f.csv").write_text("2\n", encoding="utf-8")
    with pytest.raises(SourceCollisionError) as err:
        check_name_collisions([str(a / "f.csv"), str(b / "f.csv")])
    assert str(a / "f.csv") in str(err.value) and str(b / "f.csv") in str(err.value)
    # The same file reached twice is not two files.
    check_name_collisions([str(a / "f.csv"), str(a / "." / "f.csv")])


# ── the scrape ───────────────────────────────────────────────────────────

def _archive(folder: pathlib.Path, name: str, canopy: str | None = None) -> pathlib.Path:
    text = _FIXTURE.read_text(encoding="utf-8", errors="replace")
    if canopy is not None:
        text = re.sub(r"(?m)^canopy_height=.*$", f"canopy_height={canopy}", text, count=1)
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(folder / name, "w") as zf:
        zf.writestr(name.replace(".ghg", ".metadata"), text)
    return folder / name


_NAMES = [f"2016-06-0{i}T000000_AIU-0838.ghg" for i in range(1, 7)]


def _week(folder_of, canopy_of=lambda i: "31.5" if i >= 3 else None):
    for i, name in enumerate(_NAMES):
        _archive(folder_of(i), name, canopy_of(i))


def test_a_set_scrapes_to_the_bytes_of_the_flat_folder(tmp_path):
    _week(lambda i: tmp_path / "flat")
    # Older half in A, newer in B with one in a subfolder, the last named alone.
    _week(lambda i: tmp_path / ("A" if i < 3 else "B" if i < 4 else "B/sub" if i < 5 else "C"))
    flat = scrape_ghg_folder(tmp_path / "flat")
    sources = [tmp_path / "C" / _NAMES[5], tmp_path / "B", tmp_path / "A"]
    split = scrape_ghg_folder(sources)
    assert flat.changes_rows
    assert split.base_text == flat.base_text
    assert split.changes_csv_text() == flat.changes_csv_text()
    assert [p.name for p in collect_ghg_archives(sources)] == _NAMES


def test_two_scrapes_of_one_folder_are_byte_identical(tmp_path):
    """The base INI's header used to name the scrape's temporary copy."""
    _week(lambda i: tmp_path / "flat")
    one, two = scrape_ghg_folder(tmp_path / "flat"), scrape_ghg_folder(tmp_path / "flat")
    assert one.base_text == two.base_text
    assert f"; CONVERTED FROM EDDYPRO  ({_NAMES[0]}, its .metadata member)" in one.base_text


def test_one_folder_is_walked_recursively(tmp_path):
    _week(lambda i: tmp_path / "site" / ("2016" if i < 3 else "2016/june"))
    _week(lambda i: tmp_path / "flat")
    nested, flat = scrape_ghg_folder(tmp_path / "site"), scrape_ghg_folder(tmp_path / "flat")
    assert nested.n_archives == 6
    assert nested.base_text == flat.base_text
    assert nested.changes_csv_text() == flat.changes_csv_text()


def test_the_base_is_the_earliest_state_of_the_union(tmp_path):
    _week(lambda i: tmp_path / ("old" if i < 3 else "new"))
    newer = scrape_ghg_folder(tmp_path / "new")
    both = scrape_ghg_folder([tmp_path / "new", tmp_path / "old"])
    assert newer.changes_rows == [] and "canopy_height = 31.5" in newer.base_text
    assert both.state_files[0] == ("base", _NAMES[0])
    (row,) = both.changes_rows
    assert float(row["Site.canopy_height"]) == 31.5
    assert both.state_files[1][1] == _NAMES[3]


def test_a_name_in_two_sources_is_refused_with_both_paths(tmp_path):
    one = _archive(tmp_path / "a", _NAMES[0])
    two = _archive(tmp_path / "b" / "deep", _NAMES[0])
    with pytest.raises(SourceCollisionError) as err:
        scrape_ghg_folder([tmp_path / "a", tmp_path / "b"])
    assert str(one) in str(err.value) and str(two) in str(err.value)


def test_a_source_must_exist_and_a_file_must_be_an_archive(tmp_path):
    _archive(tmp_path / "a", _NAMES[0])
    with pytest.raises(FileNotFoundError, match="gone"):
        scrape_ghg_folder([tmp_path / "a", tmp_path / "gone"])
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a .ghg archive"):
        scrape_ghg_folder([tmp_path / "a", tmp_path / "notes.txt"])
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="No .ghg archives"):
        scrape_ghg_folder(tmp_path / "empty")


def test_the_cli_repeats_or_lists_from_ghg(tmp_path):
    _week(lambda i: tmp_path / "flat")
    _week(lambda i: tmp_path / ("A" if i < 3 else "B"))
    out = {k: tmp_path / f"o_{k}" for k in ("flat", "repeat", "list")}
    assert timeline_main(["--from-ghg", str(tmp_path / "flat"), "--out-dir", str(out["flat"]),
                          "--id", "flat"]) == 0
    assert timeline_main(["--from-ghg", str(tmp_path / "A"), "--from-ghg", str(tmp_path / "B"),
                          "--out-dir", str(out["repeat"]), "--id", "flat"]) == 0
    assert timeline_main(["--from-ghg", str(tmp_path / "A"), str(tmp_path / "B"),
                          "--out-dir", str(out["list"]), "--id", "flat"]) == 0
    names = sorted(p.name for p in out["flat"].iterdir())
    assert names == ["metadata_changes_flat.csv", "metadata_flat.ini"]
    for k in ("repeat", "list"):
        for n in names:
            assert (out[k] / n).read_bytes() == (out["flat"] / n).read_bytes()
    # Without --id the files take the first source's name.
    assert timeline_main(["--from-ghg", str(tmp_path / "B"), str(tmp_path / "A"),
                          "--out-dir", str(tmp_path / "o_b")]) == 0
    assert (tmp_path / "o_b" / "metadata_B.ini").is_file()
