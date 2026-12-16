"""Windows' path limit, checked before a run writes beside its output
(fluxit-250).

Windows without long paths refuses a file path longer than 259 characters
(``MAX_PATH`` is 260 with the terminating NUL) and a folder path longer than
247 (``CreateDirectoryW`` keeps 12 for an 8.3 file name). Python is
long-path aware, so the limit goes once the system's long paths are switched
on; ``RtlAreLongPathsEnabled`` answers for this process. Past the limit the
write fails with ``WinError 206`` and nothing says which path or why: a run
checks its own paths with :func:`check` first and refuses in words
(:class:`fluxit.refusal.PathRefusal`). Other systems have no such limit and
are not checked.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from fluxit.refusal import PathRefusal

WINDOWS_FILE_LIMIT = 259
WINDOWS_FOLDER_LIMIT = 247


def _long_paths_enabled() -> bool:
    try:
        import ctypes

        fn = ctypes.WinDLL("ntdll").RtlAreLongPathsEnabled
    except (AttributeError, OSError):
        return False
    fn.restype = ctypes.c_ubyte
    fn.argtypes = []
    return bool(fn())


def limits() -> tuple[int, int] | None:
    """The longest file path and folder path this process may write, in
    characters, or None when there is no limit (not Windows, or Windows with
    long paths switched on)."""
    if sys.platform != "win32" or _long_paths_enabled():
        return None
    return WINDOWS_FILE_LIMIT, WINDOWS_FOLDER_LIMIT


def check(path, what: str, *, folder: bool = False,
          shorten: str = "the output folder ([io] output_dir) or the output file's name "
                         "([output] dynamic_filename_pattern, [project] id)") -> None:
    """Refuse in words when ``path`` (made absolute) is longer than the
    system takes. ``what`` names it for the reader ("its output file");
    ``shorten`` says what to make shorter."""
    bounds = limits()
    if bounds is None:
        return
    limit = bounds[1] if folder else bounds[0]
    full = os.path.abspath(str(Path(str(path))))
    if len(full) <= limit:
        return
    over = len(full) - limit
    raise PathRefusal(
        f"The run cannot write {what}: its path would be {len(full)} characters long, and "
        f"Windows refuses a {'folder' if folder else 'file'} path longer than {limit} "
        f"characters unless long paths are switched on. Shorten {shorten} by at least "
        f"{over} character{'' if over == 1 else 's'}, or switch on Windows' long paths. "
        f"The path: {full}")
