"""The test data finder (``tests/testdata.py``), without the network.

The download path is the real ``fetch`` given a local zip through a
``file://`` URL: a good part unpacks into the cache, a second part lands
beside the first, a corrupted file is refused and leaves the cache as it was.
The lookup order is pinned too: the environment wins and an empty folder there
means no data; the local file comes next; and with neither, no cache and no
record, ``root()`` is ``None``. With a record, only the core part is fetched
by itself. ``SHA256SUMS`` puts each file in the part its dataset belongs to.
"""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pytest
import testdata


def _bundle(tmp_path: Path, files: dict[str, bytes], part: str = "core") -> tuple[Path, dict[str, str]]:
    archive = tmp_path / "served" / testdata.zip_name(part)
    archive.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    sums = {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}
    return archive, sums


_FILES = {"bench/set-a/data/one.csv": b"a,b\n1,2\n", "fixtures/two.dat": b"\x00\x01\x02"}


def test_fetch_unpacks_a_good_bundle(tmp_path):
    archive, sums = _bundle(tmp_path, _FILES)
    dest = tmp_path / "cache" / "v1"
    got = testdata.fetch(archive.as_uri(), dest, sums)
    assert got == dest
    assert (dest / "bench/set-a/data/one.csv").read_bytes() == _FILES["bench/set-a/data/one.csv"]
    assert sorted(p.name for p in dest.parent.iterdir()) == ["v1"]  # no work folder left


_ICOS_FILES = {"bench/icos-ascii/data/x.csv": b"1,2\n", "bench/icos-dk-sor/meta/y.txt": b"y"}


def test_a_second_part_lands_beside_the_first(tmp_path):
    core, core_sums = _bundle(tmp_path, _FILES, "core")
    icos, icos_sums = _bundle(tmp_path, _ICOS_FILES, "icos")
    dest = tmp_path / "cache" / "v1"
    testdata.fetch(core.as_uri(), dest, core_sums)
    testdata.fetch(icos.as_uri(), dest, icos_sums)
    got = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    assert got == sorted({**_FILES, **_ICOS_FILES})
    testdata.fetch(icos.as_uri(), dest, icos_sums)  # again: replaces its own datasets only
    assert sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()) == got
    assert sorted(p.name for p in dest.parent.iterdir()) == ["v1"]


def test_fetch_refuses_a_corrupted_file(tmp_path):
    archive, sums = _bundle(tmp_path, {**_FILES, "fixtures/two.dat": b"\x00\x01\xff"})
    sums["fixtures/two.dat"] = hashlib.sha256(_FILES["fixtures/two.dat"]).hexdigest()
    dest = tmp_path / "cache" / "v1"
    with pytest.raises(ValueError, match="checksum mismatch"):
        testdata.fetch(archive.as_uri(), dest, sums)
    assert not dest.exists()
    assert list(dest.parent.iterdir()) == []


def test_a_refused_part_leaves_the_other_part_in_place(tmp_path):
    core, core_sums = _bundle(tmp_path, _FILES, "core")
    icos, icos_sums = _bundle(tmp_path, _ICOS_FILES, "icos")
    dest = tmp_path / "cache" / "v1"
    testdata.fetch(core.as_uri(), dest, core_sums)
    icos_sums["bench/icos-dk-sor/meta/y.txt"] = "0" * 64
    with pytest.raises(ValueError, match="1 checksum mismatch"):
        testdata.fetch(icos.as_uri(), dest, icos_sums)
    assert sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()) == sorted(_FILES)


def test_fetch_refuses_a_missing_file(tmp_path):
    archive, sums = _bundle(tmp_path, _FILES)
    sums["bench/set-a/data/three.csv"] = "0" * 64
    with pytest.raises(ValueError, match="1 missing"):
        testdata.fetch(archive.as_uri(), tmp_path / "cache" / "v1", sums)


def test_fetch_through_a_monkeypatched_opener(tmp_path):
    archive, sums = _bundle(tmp_path, _FILES)
    seen = []

    def opener(url):
        seen.append(url)
        return archive.open("rb")

    url = testdata.zenodo_url("123", "icos")
    testdata.fetch(url, tmp_path / "cache" / "v1", sums, opener=opener)
    assert seen == ["https://zenodo.org/records/123/files/fluxit-test-data-v1-icos.zip?download=1"]


def test_the_command_fetches_into_a_named_folder(fresh, monkeypatch, capsys):
    archive, sums = _bundle(fresh, _FILES)
    seen = []

    def opener(url):
        seen.append(url)
        return archive.open("rb")

    real_fetch = testdata.fetch
    monkeypatch.setattr(testdata, "fetch",
                        lambda url, dest, part_sums: real_fetch(url, dest, part_sums, opener=opener))
    monkeypatch.setattr(testdata, "ZENODO_RECORD", "123")
    monkeypatch.setattr(testdata, "read_parts", lambda: {"core": sums, "icos": {}})
    into = fresh / "ci" / ".test-data" / "v1"
    assert testdata.main(["core", "--into", str(into)]) == 0
    assert seen == [testdata.zenodo_url("123", "core")]
    assert f"into {into}" in capsys.readouterr().out
    assert (into / "bench/set-a/data/one.csv").read_bytes() == _FILES["bench/set-a/data/one.csv"]
    assert not (fresh / "cache").exists()  # the per-user cache is left alone
    monkeypatch.setenv(testdata.ENV_VAR, str(into))  # and the environment variable finds it
    assert testdata.root() == into
    assert testdata.path("fixtures", "two.dat").read_bytes() == _FILES["fixtures/two.dat"]


def test_into_without_a_folder_is_refused(capsys):
    assert testdata.main(["core", "--into"]) == 2
    assert "--into needs a folder" in capsys.readouterr().err


def test_read_parts_reads_sha256sum_format_under_part_lines(tmp_path):
    f = tmp_path / "SHA256SUMS"
    f.write_text(f"# part core: c.zip\n{'a' * 64}  bench/x.csv\n{'B' * 64} *fixtures/y.dat\n\n"
                 f"# part icos: i.zip\n{'c' * 64}  bench/icos-ascii/z.csv\n", encoding="utf-8")
    assert testdata.read_parts(f) == {"core": {"bench/x.csv": "a" * 64, "fixtures/y.dat": "b" * 64},
                                      "icos": {"bench/icos-ascii/z.csv": "c" * 64}}
    assert testdata.read_sums(f) == {"bench/x.csv": "a" * 64, "fixtures/y.dat": "b" * 64,
                                     "bench/icos-ascii/z.csv": "c" * 64}


def test_a_part_digest_moves_with_its_own_part_only(tmp_path):
    core, icos = f"{'a' * 64}  bench/x.csv\n", f"{'c' * 64}  bench/icos-ascii/z.csv\n"
    f = tmp_path / "SHA256SUMS"
    f.write_text(f"# part core: c.zip\n{core}# part icos: i.zip\n{icos}", encoding="utf-8")
    before = testdata.part_digest("core", f)
    f.write_text(f"# part core: c.zip\n{core}# part icos: i.zip\n{icos.replace('c', 'd', 64)}",
                 encoding="utf-8")
    assert testdata.part_digest("core", f) == before
    f.write_text(f"# part core: c.zip\n{core.replace('a', 'b', 64)}# part icos: i.zip\n{icos}",
                 encoding="utf-8")
    assert testdata.part_digest("core", f) != before


def test_a_checksum_before_any_part_line_is_refused(tmp_path):
    f = tmp_path / "SHA256SUMS"
    f.write_text(f"{'a' * 64}  bench/x.csv\n", encoding="utf-8")
    with pytest.raises(ValueError, match="before any '# part' line"):
        testdata.read_parts(f)


def test_the_repo_copy_of_the_sums_puts_every_file_in_its_part_once():
    parts = testdata.read_parts()
    assert list(parts) == list(testdata.PARTS)
    lines = [s for s in testdata.SUMS_FILE.read_text(encoding="utf-8").splitlines()
             if s.strip() and not s.startswith("#")]
    assert len(lines) == sum(len(files) for files in parts.values()) == len(testdata.read_sums())
    for part, files in parts.items():
        assert files, f"part {part} is empty"
        assert all(len(d) == 64 for d in files.values())
        assert {testdata.assigned_part(n) for n in files} == {part}
    assert {testdata.dataset_of(n) for n in parts["icos"]} == set(testdata.ICOS_SETS)


def test_part_of_names_the_part_from_the_path():
    assert testdata.part_of("bench/icos-ascii/data/BE-Dor_EC_202409010000_v01.csv") == "icos"
    assert testdata.part_of("bench/icos-dk-sor") == "icos"
    assert testdata.part_of("bench/icos-ascii-noheader/data") == "core"
    assert testdata.part_of("fixtures/tob3") == "core"
    assert testdata.part_of(testdata.bench() / "icos-dk-sor" / "meta") == "icos"
    assert testdata.part_of(testdata.bench() / "ghg-week") == "core"


@pytest.fixture
def fresh(monkeypatch, tmp_path):
    """``testdata`` with nothing found: no env, no local file, an empty cache, no record."""
    testdata._datasets()  # cached from the real sums before a test replaces read_parts
    monkeypatch.setattr(testdata, "_resolved", False)
    monkeypatch.setattr(testdata, "_root", None)
    monkeypatch.delenv(testdata.ENV_VAR, raising=False)
    monkeypatch.setattr(testdata, "LOCAL_FILE", tmp_path / "local_test_data.txt")
    monkeypatch.setattr(testdata, "cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setattr(testdata, "ZENODO_RECORD", None)
    return tmp_path  # monkeypatch restores the real resolution afterwards


def test_nothing_found_means_none_and_an_absent_path(fresh):
    assert testdata.root() is None
    assert not testdata.bench().exists()
    assert testdata.skip_reason("x") == testdata.missing("core")
    assert testdata.skip_reason(testdata.bench() / "icos-ascii") == testdata.missing("icos")


def test_the_skip_reason_names_the_part_and_its_size():
    said = testdata.missing("icos")
    assert said.startswith(testdata.MISSING_PREFIX)
    assert "'icos'" in said and "fluxit-test-data-v1-icos.zip" in said and " GB" in said


def test_with_only_the_core_an_icos_test_skips_naming_its_part(fresh, monkeypatch):
    copy = fresh / "copy"
    for dataset in testdata._datasets()["core"]:
        (copy / dataset).mkdir(parents=True)
    monkeypatch.setenv(testdata.ENV_VAR, str(copy))
    assert testdata.has_part("core") and not testdata.has_part("icos")
    icos = testdata.bench() / "icos-dk-sor" / "data"
    assert testdata.skip_reason(icos) == testdata.missing("icos")
    assert testdata.skip_reason(testdata.bench() / "ghg-week" / "gone.ghg").startswith("absent from")


def test_an_empty_folder_in_the_environment_means_no_data(fresh, monkeypatch):
    (fresh / "empty").mkdir()
    (fresh / "copy").mkdir()
    (fresh / "copy" / "bench").mkdir()
    fresh.joinpath("local_test_data.txt").write_text(str(fresh / "copy"), encoding="utf-8")
    monkeypatch.setenv(testdata.ENV_VAR, str(fresh / "empty"))
    assert testdata.root() is None


def test_the_local_file_names_the_copy(fresh):
    (fresh / "copy" / "bench").mkdir(parents=True)
    fresh.joinpath("local_test_data.txt").write_text(f"# a local copy\n{fresh / 'copy'}\n",
                                                     encoding="utf-8")
    assert testdata.root() == fresh / "copy"
    assert testdata.bench() == fresh / "copy" / "bench"


def test_a_set_record_downloads_the_core_only_into_the_cache(fresh, monkeypatch):
    core, core_sums = _bundle(fresh, _FILES, "core")
    icos, icos_sums = _bundle(fresh, _ICOS_FILES, "icos")
    asked = []

    def url(record, part):
        asked.append(part)
        return {"core": core, "icos": icos}[part].as_uri()

    monkeypatch.setattr(testdata, "ZENODO_RECORD", "123")
    monkeypatch.setattr(testdata, "zenodo_url", url)
    monkeypatch.setattr(testdata, "read_parts", lambda: {"core": core_sums, "icos": icos_sums})
    assert testdata.root() == fresh / "cache"
    assert asked == ["core"]
    assert (fresh / "cache" / "fixtures" / "two.dat").is_file()
    assert not (fresh / "cache" / "bench" / "icos-ascii").exists()
    assert testdata.main(["icos"]) == 0
    assert asked == ["core", "icos"]
    assert (fresh / "cache" / "bench" / "icos-ascii" / "data" / "x.csv").is_file()
    assert (fresh / "cache" / "fixtures" / "two.dat").is_file()


def test_a_failed_download_means_no_data(fresh, monkeypatch, capsys):
    monkeypatch.setattr(testdata, "ZENODO_RECORD", "123")
    monkeypatch.setattr(testdata, "zenodo_url", lambda record, part: (fresh / "nowhere.zip").as_uri())
    monkeypatch.setattr(testdata, "read_parts", lambda: {"core": {}, "icos": {}})
    assert testdata.root() is None
    err = capsys.readouterr().err
    assert "download of fluxit-test-data-v1-core.zip from Zenodo record 123 failed" in err


def test_the_command_refuses_an_unknown_part(capsys):
    assert testdata.main(["everything"]) == 2
    assert "the parts are core, icos" in capsys.readouterr().err
