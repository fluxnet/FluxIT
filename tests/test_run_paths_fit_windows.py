"""A run never writes a path Windows refuses (fluxit-250).

bench-066 lost the default run to ``WinError 206``: under a 114-character
root, the station "CSI TAR normal-operation" and the host's run folder, the
copies of the assessments a run keeps went into
``<output file name>.objects``, the station's name once more. They now go
into ``objects/<the output's stamp>/``, and a path that would still pass
Windows' limit (259 characters for a file, 247 for a folder, without long
paths) is refused in words before anything is computed. The limit is
patched in so that the tests say the same on every system.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import pytest
from test_planar_fit_e2e import site as site  # noqa: PLC0414

from fluxit import assess_api, path_limit
from fluxit.refusal import PathRefusal
from fluxit.store import keep_run_objects, run_objects_dir

CODE = "CSI-TAR-NORMAL-OPERATION"
RUN_ID = f"{CODE}-A9FA7F43"


@pytest.fixture
def windows_limit(monkeypatch):
    monkeypatch.setattr(path_limit, "limits",
                        lambda: (path_limit.WINDOWS_FILE_LIMIT, path_limit.WINDOWS_FOLDER_LIMIT))


@pytest.fixture
def root_of_length(tmp_path):
    """Make a folder whose absolute path is ``n`` characters.

    Under ``tmp_path`` when it is short enough. The test's temporary folder
    is as long as the system makes it (macOS's runs past a hundred
    characters), so otherwise the folder goes in a temporary folder of its
    own under a shorter root the system has (its temporary folder, then
    ``/tmp``), taken by its real path so that no link lengthens it, and
    removed afterwards. Only when no root is short enough is the test
    skipped."""
    made: list[str] = []

    def make(n: int) -> Path:
        base = os.path.abspath(str(tmp_path))
        if len(base) + 1 >= n:
            base = None
            for short in dict.fromkeys(os.path.realpath(r) for r in _short_roots()):
                if not os.path.isdir(short):
                    continue
                own = os.path.realpath(tempfile.mkdtemp(prefix="fx", dir=short))
                if len(own) + 1 < n:
                    made.append(own)
                    base = own
                    break
                shutil.rmtree(own, ignore_errors=True)
            if base is None:
                pytest.skip(f"no folder on this system is short enough to hold a root of {n} "
                            f"characters (the test's temporary folder is {len(str(tmp_path))})")
        root = Path(base) / ("r" * (n - len(base) - 1))
        root.mkdir()
        assert len(os.path.abspath(str(root))) == n
        return root

    yield make
    for own in made:
        shutil.rmtree(own, ignore_errors=True)


def _short_roots() -> list[str]:
    roots = [tempfile.gettempdir()]
    if os.name != "nt":
        roots += ["/tmp", "/var/tmp"]
    return roots


def _as_the_app_names_it(site, root):
    """The project pointed at the host's run folder under ``root``, with its
    id and output name as the host gives them (its
    ``DEFAULT_FILENAME_PATTERN``)."""
    out = root / "runs" / f"{CODE}__DEFAULT-PIPELINE__a9fa7f43" / "out"
    ini = site["tmp"] / "project.ini"
    text = ini.read_text(encoding="utf-8")
    text = re.sub(r"output_dir = [^\n]*\n", lambda _m: f"output_dir = {out}\n", text)
    text = text.replace("id = PF\n", f"id = {RUN_ID}\n")
    text = text.replace("dynamic_filename_pattern = fluxit__${id}__output.csv",
                        "dynamic_filename_pattern = fluxit__${id}__${now}__output.csv")
    ini.write_text(text, encoding="utf-8")
    return out


def test_the_run_bench_066_lost_finishes_under_its_root_and_station_name(site, root_of_length,
                                                                          windows_limit):
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    # 115 is the longest root this station name and the host's naming leave:
    # the checkpoint beside the output is root + 144 characters.
    out = _as_the_app_names_it(site, root_of_length(115))
    site["cli"]("process")

    (output,) = out.glob(f"fluxit__{RUN_ID}__*__output.csv")
    doc = assess_api.run_objects(output)
    assert doc["output"] == output.name and doc["objects"]
    stamp = re.search(r"\d{8}T\d{6}Z", output.name).group(0)
    assert run_objects_dir(output) == out / "objects" / stamp
    written = [p for p in out.rglob("*") if p.is_file()]
    assert len(written) > 3
    for p in written:
        assert len(os.path.abspath(str(p))) <= path_limit.WINDOWS_FILE_LIMIT, p
        below = p.relative_to(out).as_posix()
        assert below.count(CODE) <= 1, f"the station's name more than once under the run: {below}"
    assert (out / f"project__{stamp}.ini").is_file()
    assert assess_api.load_run(output, "planar_fit").path.is_relative_to(run_objects_dir(output))


def test_a_root_too_long_for_the_runs_files_is_refused_in_words_before_anything_runs(
        site, root_of_length, windows_limit):
    site["cli"]("onboard", "ec")
    site["cli"]("reduce")
    out = _as_the_app_names_it(site, root_of_length(140))
    with pytest.raises(PathRefusal) as refused:
        site["cli"]("process")
    words = str(refused.value)
    assert "Windows refuses a file path longer than 259 characters" in words
    assert "Shorten the output folder ([io] output_dir)" in words and "by at least" in words
    assert not list(out.glob("*.csv")), "the run computed nothing"


def test_an_output_folder_past_the_limit_is_refused_before_it_is_made(site, root_of_length,
                                                                      windows_limit):
    out = _as_the_app_names_it(site, root_of_length(200))
    with pytest.raises(PathRefusal, match="cannot write its output folder"):
        site["cli"]("process")
    assert not out.exists()


def test_a_kept_copy_past_the_limit_is_refused_and_nothing_is_written(root_of_length,
                                                                       windows_limit):
    root = root_of_length(120)
    src = root / ("a-users-timelag-file-with-a-long-name-" * 3 + ".json")
    src.write_text(json.dumps({"reduction": "x"}), encoding="utf-8")
    output = root / "fluxit__S__20261125T094457Z__output.csv"
    with pytest.raises(PathRefusal, match="the copy of the timelag assessment it uses"):
        keep_run_objects(output, [{"kind": "timelag", "path": src, "name": None}],
                         run=None, store_reduction=None)
    assert not (root / "objects").exists()


def test_the_objects_folder_is_named_by_the_stamp_or_a_short_hash_never_the_output(tmp_path):
    stamped = tmp_path / f"fluxit__{RUN_ID}__20261125T094457Z__output.csv"
    assert run_objects_dir(stamped) == tmp_path / "objects" / "20261125T094457Z"
    fixed = tmp_path / "fluxit__PF__output.csv"
    key = run_objects_dir(fixed).name
    assert run_objects_dir(fixed).parent == tmp_path / "objects"
    assert re.fullmatch(r"[0-9a-f]{8}", key)
    assert run_objects_dir(tmp_path / "fluxit__QF__output.csv").name != key


def test_the_limit_holds_to_the_character(root_of_length, windows_limit):
    n = 150
    root = root_of_length(n)
    path_limit.check(root / ("x" * (path_limit.WINDOWS_FILE_LIMIT - n - 1)), "a file")
    with pytest.raises(PathRefusal, match="would be 260 characters long"):
        path_limit.check(root / ("x" * (path_limit.WINDOWS_FILE_LIMIT - n)), "a file")
    path_limit.check(root / ("x" * (path_limit.WINDOWS_FOLDER_LIMIT - n - 1)), "a folder",
                     folder=True)
    with pytest.raises(PathRefusal, match="folder path longer than 247"):
        path_limit.check(root / ("x" * (path_limit.WINDOWS_FOLDER_LIMIT - n)), "a folder",
                         folder=True)
