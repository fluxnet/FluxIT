#!/usr/bin/env python
"""Check a FluxIT-only biomet run: the biomet means are in the output under
their FLUXNET names, and TA_USED / PA_USED / RH_USED are the biomet's where
the configuration says so.

    python tests/e2e/e2e_check_biomet.py <workspace or output CSV> <ICOS L2 CSV>

The workspace is the batch runner's (``<E2E_ROOT>/batch_runs/<test>``); the
newest ``*output*.csv`` under its ``out_fluxit`` is read. The ICOS L2 CSV is
the biomet file the run was configured with. Exit code 0 when every check
holds; the report is printed either way. ``tests/test_e2e_biomet_snapshot.py``
runs the same checks under pytest when the workspace exists.
"""
from __future__ import annotations

import pathlib
import sys
from dataclasses import dataclass, field

import pandas as pd

MISSING = -9999.0
#: FLUXNET names the biomet owns in the output; the EC system's own value of
#: each moves to ``<name>_EC`` and the value the fluxes used is ``<name>_USED``.
OWNED = ("TA", "PA", "RH")
#: Biomet variables the EC system never measures; present when the source has them.
BIOMET_ONLY = ("SW_IN", "SW_OUT", "LW_IN", "LW_OUT", "NETRAD", "PPFD_IN", "P", "D_SNOW", "TS_1", "G_1", "SWC_1")


@dataclass
class Report:
    output: pathlib.Path
    n_rows: int = 0
    n_ok: int = 0
    present: list[str] = field(default_factory=list)
    absent: list[str] = field(default_factory=list)
    used_from_biomet: dict[str, int] = field(default_factory=dict)
    matches_source: dict[str, int] = field(default_factory=dict)
    max_abs_diff_source: dict[str, float] = field(default_factory=dict)
    ec_columns: list[str] = field(default_factory=list)
    replicate_named: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [f"output: {self.output}", f"rows: {self.n_rows}, ok: {self.n_ok}",
                 f"biomet columns present: {', '.join(self.present)}"]
        if self.absent:
            lines.append(f"biomet columns absent: {', '.join(self.absent)}")
        lines.append("EC system's own values beside the biomet's: "
                     + (", ".join(self.ec_columns) if self.ec_columns else "none (it measures no TA, PA or RH)"))
        if self.replicate_named:
            lines.append("source columns with a replicate index, which the ICOS L2 reader does not consume "
                         "(CONFIG.md, [biomet]): " + ", ".join(self.replicate_named))
        for v in OWNED:
            if v in self.used_from_biomet:
                lines.append(f"{v}_USED == {v} (biomet) on {self.used_from_biomet[v]} of {self.n_ok} ok rows; "
                             f"{v} == source on {self.matches_source[v]} rows, "
                             f"max |diff| {self.max_abs_diff_source[v]:.3g}")
        lines.append("RESULT: " + ("PASS" if not self.failures else "FAIL\n  - " + "\n  - ".join(self.failures)))
        return "\n".join(lines)


def _latest_output(target: pathlib.Path) -> pathlib.Path:
    if target.is_file():
        return target
    candidates = sorted((target / "out_fluxit").glob("*output*.csv")) or sorted(target.glob("*output*.csv"))
    if not candidates:
        raise FileNotFoundError(f"no *output*.csv under {target}")
    return candidates[-1]


def check(target: pathlib.Path, source_csv: pathlib.Path) -> Report:
    out_path = _latest_output(pathlib.Path(target))
    out = pd.read_csv(out_path, na_values=[MISSING])
    rep = Report(output=out_path, n_rows=len(out))
    ok = out[out["status"] == "ok"] if "status" in out else out
    rep.n_ok = len(ok)
    if rep.n_ok == 0:
        rep.failures.append("no ok rows")
        return rep

    src = pd.read_csv(source_csv, na_values=[MISSING]).set_index("TIMESTAMP_END")
    for col in (*OWNED, *BIOMET_ONLY):
        (rep.present if col in out.columns else rep.absent).append(col)
    for col in OWNED:
        if col not in out.columns:
            rep.failures.append(f"{col}: the biomet mean is not in the output under its FLUXNET name")
            continue
        if f"{col}_USED" not in out.columns:
            rep.failures.append(f"{col}_USED is not in the output")
            continue
        # The EC system's own value, when it has one, moves to <name>_EC;
        # a site whose EC system measures none of TA, PA, RH has no such column.
        if f"{col}_EC" in out.columns:
            rep.ec_columns.append(f"{col}_EC")
        both = ok[[col, f"{col}_USED"]].dropna()
        same = (both[col] - both[f"{col}_USED"]).abs() <= 1e-6 * both[col].abs().clip(lower=1.0)
        rep.used_from_biomet[col] = int(same.sum())
        if not same.all():
            rep.failures.append(f"{col}_USED differs from the biomet {col} on {int((~same).sum())} ok rows")
        if both.empty:
            rep.failures.append(f"{col}: no ok row carries both {col} and {col}_USED")
        # the output's biomet mean is the source record ending at the slot's end
        ends = ok["TIMESTAMP_END"].astype("int64")
        source_vals = src[col].reindex(ends.values)
        pair = pd.DataFrame({"out": ok[col].values, "src": source_vals.values}).dropna()
        diff = (pair["out"] - pair["src"]).abs()
        rep.matches_source[col] = int((diff <= 5e-3).sum())
        rep.max_abs_diff_source[col] = float(diff.max()) if len(diff) else 0.0
        if len(pair) and not (diff <= 5e-3).all():
            rep.failures.append(f"{col}: {int((diff > 5e-3).sum())} rows differ from the source by more than 0.005")
    # A biomet-only variable is expected in the output when the source has a
    # value for it inside the run's window and its name is a bare primary
    # (the output keeps a declared column even when no row fills it, so the
    # window only says where a value is expected): a replicate-indexed column
    # (TS_1, G_1, SWC_1) is not consumed by the ICOS L2 reader.
    window = src.reindex(ok["TIMESTAMP_END"].astype("int64").values)
    for col in BIOMET_ONLY:
        if col not in src.columns:
            continue
        if col[-1].isdigit() and "_" in col:
            rep.replicate_named.append(col)
            continue
        if window[col].notna().any() and col not in out.columns:
            rep.failures.append(f"{col}: the source has values in the window but the output has no column")
    return rep


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    rep = check(pathlib.Path(argv[0]), pathlib.Path(argv[1]))
    print(rep.render())
    return 0 if not rep.failures else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
