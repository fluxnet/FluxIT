"""Where the tests find their data: one place, for every test and e2e script.

The repository carries no data. The files the tests read are one bundle,
``fluxit-test-data-v1``, published as one Zenodo record in two parts, each a
zip of part of the same ``data`` folder, which holds one folder per dataset
(``bench/<set>/...``, ``fixtures/...``, ``e2e/...``):

- ``core`` -- every dataset but the two ICOS two-month sets; what CI fetches;
- ``icos`` -- ``bench/icos-ascii`` and ``bench/icos-dk-sor`` (``ICOS_SETS``).

``tests/SHA256SUMS`` lists every file under a ``# part <name>: <zip>`` line,
so it says which part each file is in. A dataset belongs to one part, and the
part a test needs is the part of the path it reads (``part_of``).

``root()`` finds the ``data`` folder, in this order:

1. the folder in the environment variable ``FLUXIT_TEST_DATA``;
2. the folder named on the one line of ``tests/local_test_data.txt``
   (git-ignored: a local copy on one machine);
3. the per-user cache, ``cache_dir()``;
4. if none of those holds the core part and ``ZENODO_RECORD`` is set, the
   core zip downloaded from the record into the cache, every file checked
   against its part of ``tests/SHA256SUMS`` and unpacked.

The icos part is never downloaded on its own: ``python tests/testdata.py
icos`` fetches it into the cache. ``--into <folder>`` unpacks a part into
``<folder>`` instead, for ``FLUXIT_TEST_DATA`` to name (what CI does). A test
whose file is absent skips; when its whole part is absent the reason is
``missing(part)``, which names the part and its size -- missing data never
fails a test. Standard library only.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from functools import cache
from pathlib import Path

#: The Zenodo record that holds the two parts; ``None`` until it is
#: published, and then the record's number as a string.
ZENODO_RECORD: str | None = "25321252"

VERSION = "v1"
BUNDLE = f"fluxit-test-data-{VERSION}"
ENV_VAR = "FLUXIT_TEST_DATA"

#: The parts, in the order they are listed in ``SHA256SUMS``.
PARTS = ("core", "icos")
#: The datasets of the ``icos`` part; every other file of the bundle is ``core``.
ICOS_SETS = ("bench/icos-ascii", "bench/icos-dk-sor")
#: Each part's zip, as published: its size (what a download costs) and its
#: files and unpacked size, for the skip message and the README.
PART_SIZE = {"core": "3.68 GB zip, 2408 files, 5.10 GB unpacked",
             "icos": "4.96 GB zip, 5866 files, 14.05 GB unpacked"}

TESTS_DIR = Path(__file__).resolve().parent
LOCAL_FILE = TESTS_DIR / "local_test_data.txt"
SUMS_FILE = TESTS_DIR / "SHA256SUMS"

#: Every reason ``missing`` gives starts with this.
MISSING_PREFIX = "test data part "

#: A path that never exists, handed out in place of a dataset when the bundle
#: is not found, so a test's own ``is_file()`` / ``is_dir()`` check is false.
_ABSENT = TESTS_DIR / "<test data not found>"

_resolved = False
_root: Path | None = None


def zip_name(part: str) -> str:
    """The file name of one part's zip in the Zenodo record."""
    return f"{BUNDLE}-{part}.zip"


def missing(part: str) -> str:
    """Why a test skips when the part holding its data is not found."""
    return (f"{MISSING_PREFIX}{part!r} not found ({zip_name(part)}, {PART_SIZE[part]}): "
            f"set {ENV_VAR} or see tests/README")


def cache_dir() -> Path:
    """The per-user cache folder the parts are unpacked into, side by side."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "fluxit" / "test-data" / VERSION
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "fluxit" / "test-data" / VERSION
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "fluxit" / "test-data" / VERSION


def zenodo_url(record: str, part: str) -> str:
    return f"https://zenodo.org/records/{record}/files/{zip_name(part)}?download=1"


def dataset_of(rel: str) -> str:
    """The dataset a bundle path belongs to: its first two path parts (``bench/ghg-week``)."""
    return "/".join(rel.strip("/").split("/")[:2])


def assigned_part(rel: str) -> str:
    """The part a bundle file is put in when the zips are built: ``icos`` for ``ICOS_SETS``."""
    return "icos" if dataset_of(rel) in ICOS_SETS else "core"


def read_parts(path: Path = SUMS_FILE) -> dict[str, dict[str, str]]:
    """``{part: {relative posix path: sha256}}`` from ``SHA256SUMS``.

    The file is in ``sha256sum`` format, so ``sha256sum -c`` checks it (which
    skips ``#`` lines); a ``# part <name>: <zip>`` line starts each part.
    """
    parts: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            words = line[1:].split()
            if len(words) >= 2 and words[0] == "part":
                current = parts.setdefault(words[1].rstrip(":"), {})
            continue
        if current is None:
            raise ValueError(f"{path}: a checksum line before any '# part' line: {line[:80]}")
        digest, name = line.split(maxsplit=1)
        current[name.lstrip("*")] = digest.lower()
    return parts


def read_sums(path: Path = SUMS_FILE) -> dict[str, str]:
    """``{relative posix path: sha256}`` of every part together."""
    return {name: digest for files in read_parts(path).values() for name, digest in files.items()}


def part_digest(part: str, path: Path = SUMS_FILE) -> str:
    """A SHA-256 of one part's checksum lines: it changes when, and only when,
    that part's files do (CI keys its test-data cache on the core's)."""
    files = read_parts(path)[part]
    text = "".join(f"{digest}  {name}\n" for name, digest in sorted(files.items()))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@cache
def _datasets() -> dict[str, dict[str, str]]:
    """``{part: {dataset: part}}`` -- each part's datasets, from ``SHA256SUMS``."""
    return {part: {dataset_of(name): part for name in files}
            for part, files in read_parts().items()}


def part_of(target: Path | str) -> str:
    """The part that holds ``target`` (a bundle path, absolute or relative to the data folder)."""
    rel = target
    if isinstance(target, Path) and target.is_absolute():
        base = root() if root() is not None and target.is_relative_to(root()) else _ABSENT
        rel = target.relative_to(base).as_posix() if target.is_relative_to(base) else ""
    dataset = dataset_of(str(rel).replace("\\", "/"))
    for part, sets in _datasets().items():
        if dataset in sets:
            return part
    return "core"


def has_part(part: str, folder: Path | None = None) -> bool:
    """Every dataset of ``part`` is in ``folder`` (by default the data folder ``root()``)."""
    folder = root() if folder is None else folder
    sets = _datasets().get(part)
    return folder is not None and bool(sets) and all((folder / d).exists() for d in sets)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path, sums: dict[str, str], opener=urllib.request.urlopen) -> Path:
    """Download one part's zip from ``url``, check it and unpack it into ``dest``.

    ``sums`` is that part's files. The zip is unpacked into a temporary folder
    beside ``dest``; every file in ``sums`` must be there with its checksum,
    and nothing else may be, before its datasets are moved into ``dest``
    (replacing the same datasets there, leaving the other part's alone). A
    mismatch raises ``ValueError`` and leaves ``dest`` untouched. ``opener``
    is ``urllib.request.urlopen`` (a test passes its own).
    """
    name = Path(urllib.parse.urlparse(url).path).name or "the zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".fetch-", dir=dest.parent))
    try:
        archive = work / "part.zip"
        with opener(url) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        unpacked = work / "data"
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                target = (unpacked / info.filename).resolve()
                if not target.is_relative_to(unpacked.resolve()):
                    raise ValueError(f"unsafe path in {name}: {info.filename}")
            zf.extractall(unpacked)
        archive.unlink()
        found = {p.relative_to(unpacked).as_posix(): p
                 for p in unpacked.rglob("*") if p.is_file()}
        absent = sorted(set(sums) - set(found))
        extra = sorted(set(found) - set(sums))
        bad = sorted(n for n in set(sums) & set(found) if _sha256(found[n]) != sums[n])
        if absent or extra or bad:
            raise ValueError(f"{name} does not match SHA256SUMS: "
                             f"{len(bad)} checksum mismatch(es) {bad[:3]}, "
                             f"{len(absent)} missing {absent[:3]}, {len(extra)} unexpected {extra[:3]}")
        dest.mkdir(parents=True, exist_ok=True)
        for dataset in sorted({dataset_of(n) for n in sums}):
            there = dest / dataset
            if there.is_dir():
                shutil.rmtree(there)
            elif there.exists():
                there.unlink()
            there.parent.mkdir(parents=True, exist_ok=True)
            (unpacked / dataset).rename(there)
        return dest
    finally:
        shutil.rmtree(work, ignore_errors=True)


def fetch_part(part: str, dest: Path | None = None, record: str | None = None) -> Path:
    """Download ``part`` from the Zenodo record into ``dest`` (by default the
    cache, ``cache_dir()``); the folder it is unpacked into."""
    record = record or ZENODO_RECORD
    if not record:
        raise ValueError("no Zenodo record: ZENODO_RECORD in tests/testdata.py is not set yet")
    dest = cache_dir() if dest is None else dest
    return fetch(zenodo_url(record, part), dest, read_parts()[part])


def _local_copy() -> Path | None:
    if not LOCAL_FILE.is_file():
        return None
    lines = [s.strip() for s in LOCAL_FILE.read_text(encoding="utf-8").splitlines()]
    lines = [s for s in lines if s and not s.startswith("#")]
    return Path(lines[0]).expanduser() if lines else None


def _holds_data(folder: Path | None) -> bool:
    return folder is not None and folder.is_dir() and any(folder.iterdir())


def root() -> Path | None:
    """The bundle's ``data`` folder, or ``None`` when it cannot be found."""
    global _resolved, _root
    if _resolved:
        return _root
    _resolved = True
    env = os.environ.get(ENV_VAR)
    if env:
        # An explicit choice is final: an empty or missing folder means no data.
        _root = Path(env).expanduser() if _holds_data(Path(env).expanduser()) else None
        return _root
    local = _local_copy()
    if _holds_data(local):
        _root = local
        return _root
    cached = cache_dir()
    _root = cached if _holds_data(cached) else None
    if ZENODO_RECORD and not has_part("core", cached):
        try:
            _root = fetch_part("core")
        except (OSError, ValueError) as exc:
            print(f"fluxit test data: download of {zip_name('core')} from Zenodo record "
                  f"{ZENODO_RECORD} failed: {exc}", file=sys.stderr)
    return _root


def path(*parts: str) -> Path:
    """A dataset or file inside the bundle; a path that never exists when there is none."""
    found = root()
    return found.joinpath(*parts) if found is not None else _ABSENT.joinpath(*parts)


def bench() -> Path:
    """The bench sets: ``bench/<set>/...`` in the bundle."""
    return path("bench")


def skip_reason(target: Path | str) -> str:
    """Why a test that needs ``target`` skips: its part is missing, or this file is."""
    part = part_of(target)
    return missing(part) if not has_part(part) else f"absent from the test data: {target}"


def needs(target: Path):
    """A ``skipif`` mark for a test that reads ``target`` (a file or a folder of the bundle)."""
    import pytest

    return pytest.mark.skipif(not target.exists(), reason=skip_reason(target))


def main(argv: list[str]) -> int:
    """``python tests/testdata.py <part>... [--into <folder>]``: download parts
    into the cache, or into ``<folder>`` (which ``FLUXIT_TEST_DATA`` then names)."""
    args = list(argv)
    dest: Path | None = None
    if "--into" in args:
        at = args.index("--into")
        if at + 1 >= len(args):
            print("--into needs a folder", file=sys.stderr)
            return 2
        dest = Path(args[at + 1]).expanduser()
        del args[at:at + 2]
    wanted = args or ["core"]
    unknown = [p for p in wanted if p not in PARTS]
    if unknown:
        print(f"unknown part(s) {unknown}; the parts are {', '.join(PARTS)}", file=sys.stderr)
        return 2
    for part in wanted:
        print(f"fetching {zip_name(part)} ({PART_SIZE[part]}) into {dest or cache_dir()}")
        try:
            fetch_part(part, dest)
        except (OSError, ValueError) as exc:
            print(f"failed: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
