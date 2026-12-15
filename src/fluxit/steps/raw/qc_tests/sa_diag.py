"""qcStat extra — sonic diagnostic error count.

Counts the samples in the slot whose sonic diagnostic (``SA_DIAG``)
flags an error state.

The error state is INSTRUMENT-SPECIFIC, so the count uses the same
declared policy as ``filter_diagnostic_flags``: the ``diag_rule`` from
the column's ``[vid.*]`` block if present, else the one declared for the
instrument model in ``instruments.ini``. RFlux hardcodes
``length(which(raw_data$SA_DIAG == 0))`` because the ICOS setup it
serves uses the Gill HS, whose diagnostic reads 0 in the error state;
in fluxit that convention is declared, not assumed:
``diag_rule = zero``. With no declared policy the count is NOT computed
(no policy means "not assessable" — metadata validation rejects such
metadata up front, so this is only reachable with validation off).

NaN samples are missing records, not instrument errors — they are
counted by FMR, not here — so they are excluded from the count under
both the declared rule and the fallback.

The result key stays ``qc.sa_diag.zero_count`` (output column
``SA_DIAG_ZERO_COUNT``) for output-schema stability, even though under a
declared rule the counted state need not be zero.
"""
from __future__ import annotations

import logging

import numpy as np

from fluxit.steps.raw.filter_diagnostic_flags import _resolve_diag_rules

from . import _common as C

logger = logging.getLogger("fluxit")


def run(cfg, md, d, res):
    if d.empty:
        return cfg, md, d, res
    sa_col = C.resolve_sonic_col(d, "SA_DIAG")
    if not sa_col:
        return cfg, md, d, res
    arr = C.as_float_array(d[sa_col])
    finite = np.isfinite(arr)
    rule = _resolve_diag_rules(md, d).get(sa_col)
    if rule is None:
        logger.warning(
            "qc sa_diag: no diag_rule declared for '%s' - the error count "
            "is NOT computed (no policy = not assessable). Declare one, "
            "e.g. 'diag_rule = zero' for the ICOS SA_DIAG convention.",
            sa_col,
        )
        return cfg, md, d, res
    bad = rule.evaluate(arr) & finite
    res.raw["qc.sa_diag.zero_count"] = float(int(np.sum(bad)))
    return cfg, md, d, res
