"""Store files written beside themselves and replaced in one step.

A store file that another process may open while fluxit rewrites it (the
manifest, the reduction's summary and month files, the assessments) is never
truncated in place: it is written whole to ``<name>.tmp`` in the same folder
and then moved over the old file with ``os.replace``, which is atomic on one
volume. A reader therefore opens the old file or the new one, never a partial
one.

On Windows the replace fails while a reader holds the old file open, so it is
retried for a few seconds; then it fails with one line that names the file.
"""
from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

#: How often a replace blocked by a reader is tried, and the pause between
#: tries: about three seconds in all, longer than a reader of the largest
#: store file (station long's summary) holds it open.
REPLACE_TRIES = 15
REPLACE_PAUSE_S = 0.2


class ReplaceBlocked(OSError):
    """A store file could not be replaced: another process held it open."""


def tmp_path(path: Path) -> Path:
    """The ``.tmp`` beside ``path`` that a write goes to first."""
    path = Path(path)
    return path.with_name(path.name + ".tmp")


def replace(tmp: Path, path: Path) -> None:
    """Move ``tmp`` over ``path`` in one step, retrying while a reader holds it."""
    last: OSError | None = None
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:
            last = exc
            if attempt < REPLACE_TRIES - 1:
                time.sleep(REPLACE_PAUSE_S)
    Path(tmp).unlink(missing_ok=True)
    raise ReplaceBlocked(
        f"could not replace {path}: another process kept it open for "
        f"{REPLACE_TRIES * REPLACE_PAUSE_S:.0f} s ({last})") from last


@contextmanager
def written_beside(path: Path) -> Iterator[Path]:
    """Yield the ``.tmp`` to write ``path``'s new content to; replace on success.

    The folder is made if missing. If the write raises, the ``.tmp`` is removed
    and ``path`` is left as it was.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path(path)
    try:
        yield tmp
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    replace(tmp, path)


def write_text(path: Path, text: str) -> None:
    """``text`` as UTF-8 at ``path``, through a ``.tmp`` beside it."""
    with written_beside(path) as tmp:
        tmp.write_text(text, encoding="utf-8")
