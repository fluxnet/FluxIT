"""Collect the FluxIT-vs-EddyPro regressions of every campaign workspace into one table.

    python tests/e2e/campaign_summary.py <folder> [<folder> ...] [-o table.md] [--csv rows.csv]

Each folder is a workspace holding ``comparison_report_vet.txt`` or ``comparison_report.txt``
(``e2e_compare.py`` output) or a parent of such workspaces. For every flux row of the FULL
tier the table carries n, slope, intercept, NSE, R2 and the rubric verdict of
``docs/TESTING_DESIGN.md`` section 8: PASS when R2 >= 0.9999 and |slope - 1| <= 1e-4,
otherwise ATTRIBUTE (a named EP_DIFFERENCES.md section or listed outliers must explain it).
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

VARS = ["H", "LE", "FC", "FH2O", "FCH4", "FN2O", "TAU", "u*"]
ROW = re.compile(r"^  (H  |LE |FC |FH2O|FCH4|FN2O|TAU|u\* )")


def parse_report(path: Path) -> list[dict]:
    rows = []
    tier = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("== FULL"):
            tier = "FULL"
        elif line.startswith("== "):
            tier = None
        if tier != "FULL" or not ROW.match(line):
            continue
        parts = line.split()
        # label may be several words: "H (sensible heat)"; the unit and ten numbers end the row
        nums = parts[-10:]
        label = parts[0]
        try:
            n = int(nums[0])
            ep_mean, fl_mean, _mean_diff, rmse, _maxabs, nse, r2, slope, intercept = [float(x) for x in nums[1:10]]
        except ValueError:
            continue
        verdict = "PASS" if (r2 >= 0.9999 and abs(slope - 1.0) <= 1e-4) else "ATTRIBUTE"
        rows.append({"variable": label.replace("u*", "USTAR"), "n": n, "ep_mean": ep_mean, "fluxit_mean": fl_mean,
                     "slope": slope, "intercept": intercept, "nse": nse, "r2": r2, "rmse": rmse, "verdict": verdict})
    return rows


def find_reports(folders: list[Path]) -> list[tuple[str, Path]]:
    out = []
    for folder in folders:
        cands = [folder] + [p for p in sorted(folder.iterdir()) if p.is_dir()] if folder.is_dir() else []
        for ws in cands:
            for name in ("comparison_report_vet.txt", "comparison_report.txt"):
                p = ws / name
                if p.exists():
                    out.append((ws.name, p))
                    break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=None)
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()
    lines = ["| workspace | variable | n | slope | intercept | NSE | R2 | verdict |", "|---|---|---|---|---|---|---|---|"]
    all_rows = []
    for ws, report in find_reports(args.folders):
        for r in parse_report(report):
            r["workspace"] = ws
            all_rows.append(r)
            lines.append(f"| {ws} | {r['variable']} | {r['n']} | {r['slope']:.5f} | {r['intercept']:.4g} | "
                         f"{r['nse']:.5f} | {r['r2']:.5f} | {r['verdict']} |")
    n_pass = sum(1 for r in all_rows if r["verdict"] == "PASS")
    lines.append("")
    lines.append(f"{len(all_rows)} rows, {n_pass} PASS, {len(all_rows) - n_pass} to attribute")
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    if args.csv and all_rows:
        with open(args.csv, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["workspace", "variable", "n", "ep_mean", "fluxit_mean", "slope", "intercept",
                                               "nse", "r2", "rmse", "verdict"], lineterminator="\n")
            w.writeheader()
            w.writerows(all_rows)


if __name__ == "__main__":
    main()
