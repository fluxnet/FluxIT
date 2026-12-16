"""identify names a TOB3 and an EasyFlux DL bundle as readable, by the
readers' own rules: a TOB3 when ``fluxit.tob3`` reads its header, a bundle
when ``fluxit.dl_bundle`` finds one Time_Series table by its header. What
the readers refuse is named with their reason.
"""
from __future__ import annotations

import io
import shutil
import struct
import tarfile
from pathlib import Path

import testdata

from fluxit import identify as ident
from fluxit import tob3
from fluxit.identify import identify, identify_file

FIX = testdata.path("fixtures", "tob3")
_NEEDS_FIX = testdata.needs(FIX)


def _roles(f) -> dict[str, bool]:
    return {r.group: r.readable for r in f.roles}


def _tob1(table: str, n: int = 20) -> bytes:
    head = (f'"TOB1","70306","CR1000X","70306","CR1000X.Std","CPU:t.cr1x","1","{table}"\r\n'
            '"SECONDS","NANOSECONDS","RECORD","Ux"\r\n"SECONDS","NANOSECONDS","RN","m s-1"\r\n'
            '"","","","Smp"\r\n"ULONG","ULONG","ULONG","IEEE4"\r\n').encode()
    return head + b"".join(struct.pack("<IIIf", 1154637000, 100_000_000 * (i % 10), i, 1.0)
                           for i in range(n))


def _tar(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


@_NEEDS_FIX
def test_a_tob3_the_reader_reads_is_readable_raw_data():
    f = identify_file(FIX / "types.dat")
    assert f.kind == "tob3" and _roles(f) == {"raw": True}
    assert f.roles[0].how.startswith("onboard reads it with the TOB3 reader")
    # the columns a profile lists: the reader's frame, the time columns first
    assert f.details["columns"] == tob3.read_header(FIX / "types.dat").frame_columns


@_NEEDS_FIX
def test_a_tob3_the_reader_refuses_is_named_with_its_reason():
    f = identify_file(FIX / "type_BOOL.dat")
    assert f.kind == "tob3" and _roles(f) == {"raw": False}
    assert "TOB3 reader does not read it" in f.roles[0].reason
    assert "BOOL" in f.roles[0].reason


@_NEEDS_FIX
def test_a_tob3_with_another_extension_is_named_but_not_read(tmp_path):
    p = tmp_path / "types.bin"
    shutil.copyfile(FIX / "types.dat", p)
    f = identify_file(p)
    assert f.kind == "tob3" and _roles(f) == {"raw": False}
    assert ".dat" in f.roles[0].reason


@_NEEDS_FIX
def test_a_tob3_sniff_reads_sub_seconds_as_the_reader_does():
    # SecUsec is ten microseconds, as Campbell's converter reads it.
    f = identify_file(FIX / "resolution_SecUsec.dat")
    assert f.start.microsecond == 950_000


def test_a_bundle_s_tables_are_known_by_their_header(tmp_path):
    p = _tar(tmp_path / "fluxcor.tar", {"fast.dat": _tob1("Time_Series"),
                                        "slow.dat": _tob1("Biomet", 3)})
    f = identify_file(p)
    assert f.kind == "dl-bundle" and _roles(f) == {"raw": True, "biomet": True}
    assert f.details["tables"] == {"Time_Series": "fast.dat", "Biomet": "slow.dat"}
    assert f.details["logger"] == "70306"
    assert f.details["columns"] == ["SECONDS", "NANOSECONDS", "RECORD", "Ux"]


def test_a_bundle_with_two_time_series_is_named_but_not_read(tmp_path):
    p = _tar(tmp_path / "two.tar", {"a.dat": _tob1("Time_Series"),
                                    "b.dat": _tob1("Time_Series")})
    f = identify_file(p)
    assert f.kind == "dl-bundle" and _roles(f) == {"raw": False}
    assert "2 Time_Series tables" in f.roles[0].reason


def test_a_payload_placed_candidate_says_what_the_template_is_for(tmp_path):
    _tar(tmp_path / "fluxcor.tar", {"x.Time_Series_1.dat": _tob1("Time_Series")})
    r = identify([tmp_path])
    (raw,) = r.groups["raw"]
    assert raw.readable and raw.kind == "dl-bundle"
    assert any("only has to end in '.tar'" in n for n in raw.notes)
    assert not r.empty and r.groups["biomet"] == []        # no Biomet member
    assert ident.NO_READER not in raw.reason
