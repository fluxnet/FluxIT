"""A controlled refusal, told apart from a crash (fluxit-227).

A refusal is FluxIT declining to go on because an input or a setting cannot
be honoured, with the reason in its message: two raw files with one name, a
``leave_out`` the station cannot honour, a TOB3 file or a bundle it does not
read, an unusable calibration or drift anchor, a species constant nobody
declared, a gas the spectral selection left without a half-hour. Its message
is the whole story, so ``python -m fluxit.run`` logs it as one ERROR line
("Refused: <reason>") with no traceback. Any other exception is a crash and
keeps "Fatal error during run" with its traceback.

A refusal class inherits :class:`Refusal` beside the built-in class it
already had (``class SourceCollisionError(Refusal, ValueError)``), so every
``except ValueError`` that catches it today still does. The four classes
below carry the refusals ``run.py`` once raised as a plain ``ValueError`` /
``FileNotFoundError`` with the same words (fluxit-228).
"""
from __future__ import annotations


class Refusal(Exception):
    """FluxIT declines to go on, and its message says why in words."""


class SettingRefusal(Refusal, ValueError):
    """The project's settings or its site metadata ask for what cannot be
    done: no store where a step needs one, a missing ``[metadata]
    base_file``, metadata that fails validation, crossed selection bounds,
    an unknown gas or onboarding stream (fluxit-228)."""


class StoreRefusal(Refusal, ValueError):
    """The store is there but not in a state the step can use: onboarded or
    reduced by another recipe, written by another fluxit, or holding no
    metadata timeline (fluxit-228)."""


class StoreMissing(Refusal, FileNotFoundError):
    """The store, or the reduction the step reads, is not there yet: onboard
    or reduce first (fluxit-228)."""


class AssessmentRefusal(Refusal, ValueError):
    """The assessment the pipeline names cannot be used -- no such file or
    name, made under another time-lag setup -- or a name given for a new one
    is taken or kept (fluxit-228)."""


class PathRefusal(Refusal, OSError):
    """A path the run would write is longer than the system takes: Windows
    without long paths refuses a file path over 259 characters and a
    folder over 247 (``fluxit.path_limit``, fluxit-250)."""


def refusal_line(exc: BaseException) -> str:
    """The refusal's reason as one line: line breaks become spaces."""
    return " ".join(part.strip() for part in str(exc).splitlines() if part.strip())
