"""Command-line interface for ``python -m fluxit.ep2fluxit``.

Examples
--------
Convert a full EP project bundle::

    python -m fluxit.ep2fluxit \
        --eddypro path/to/site.eddypro \
        --metadata path/to/site.metadata \
        --biomet-metadata path/to/site-biomet.metadata \
        --biomet-data path/to/site_biomet.csv \
        --dynamic-metadata path/to/site_dynamic.txt \
        --out-dir converted/

Convert a single ``.metadata`` file standalone (no project)::

    python -m fluxit.ep2fluxit --metadata path/to/site.metadata --out-dir converted/

Each input is converted independently. Outputs are written to ``--out-dir``
with conventional filenames; ``<id>_CONVERSION_REPORT.md`` lists every
caveat flagged during conversion.
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import pathlib
import sys
from typing import Optional

from . import _caveats as cav
from ._biomet import BiometConvertResult, convert_biomet
from ._biomet_data import convert as convert_biomet_data
from ._common import get_str, read_ep_ini
from ._dynamic import DynamicConvertResult, convert_dynamic
from ._eddypro import ProjectConvertResult, convert_eddypro
from ._metadata import MetadataConvertResult, convert_metadata


logger = logging.getLogger("fluxit.ep2fluxit")


# ─────────────────────────────────────────────────────────────────────
# Orchestration
# ─────────────────────────────────────────────────────────────────────
@dataclasses.dataclass
class RunOptions:
    eddypro: pathlib.Path | None = None
    metadata: pathlib.Path | None = None
    biomet_metadata: pathlib.Path | None = None
    biomet_data: pathlib.Path | None = None
    dynamic_metadata: pathlib.Path | None = None
    out_dir: pathlib.Path = pathlib.Path(".")
    site_id: str | None = None
    input_timezone: str = "UTC"
    slot_minutes: int = 30
    start_date: str | None = None
    end_date: str | None = None
    force: bool = False
    fc_rh_fit: str = "eddypro"
    raw_sample: pathlib.Path | None = None


@dataclasses.dataclass
class RunResult:
    written: list[pathlib.Path]
    log: cav.CaveatLog


def _site_id_from_inputs(opts: RunOptions) -> str:
    """Derive a site id from any available source."""
    if opts.site_id:
        return opts.site_id
    if opts.metadata is not None:
        sections = read_ep_ini(opts.metadata)
        site = sections.get("Site", {}) or sections.get("site", {})
        sid = get_str(site, "site_id") or get_str(site, "site_name")
        if sid:
            return sid
    if opts.eddypro is not None:
        sections = read_ep_ini(opts.eddypro)
        proj = sections.get("Project", {}) or sections.get("project", {})
        sid = get_str(proj, "project_id")
        if sid:
            return sid
        sid = get_str(proj, "project_title")
        if sid:
            return sid
    if opts.metadata is not None:
        return opts.metadata.stem
    if opts.eddypro is not None:
        return opts.eddypro.stem
    if opts.biomet_metadata is not None:
        return opts.biomet_metadata.stem.replace("-biomet", "")
    if opts.dynamic_metadata is not None:
        return opts.dynamic_metadata.stem
    if opts.biomet_data is not None:
        return opts.biomet_data.stem
    return "site"


def _safe_write(path: pathlib.Path, text: str, *, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing file: {path}. Pass --force to overwrite."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def run(opts: RunOptions) -> RunResult:
    """Execute the conversion described by ``opts`` and return the results."""
    out_dir = opts.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    site_id = _site_id_from_inputs(opts)
    site_slug = site_id.lower().replace(" ", "-")

    written: list[pathlib.Path] = []
    overall = cav.CaveatLog()

    # Output filenames.
    fluxit_metadata_filename = f"fluxit_metadata_{site_slug}.ini"
    fluxit_biomet_filename = f"metadata_biomet_{site_slug}.ini"
    fluxit_biomet_data_filename = f"meteo_{site_slug}_L2.csv"
    fluxit_changes_filename = "fluxit_metadata_changes.csv"
    fluxit_project_filename = f"fluxit_project_{site_slug}.ini"
    report_filename = f"{site_slug}_CONVERSION_REPORT.md"

    # 1. Metadata first — it produces the species→handle map needed by the
    #    project and dynamic-metadata converters.
    md_res: MetadataConvertResult | None = None
    species_to_handle: dict[str, str] = {}
    species_measure_type: dict[str, str] = {}
    if opts.metadata is not None:
        md_res = convert_metadata(opts.metadata, site_id_override=site_id,
                                  raw_sample=opts.raw_sample)
        species_to_handle = md_res.species_to_handle
        # Extract measure_type per species from the EP metadata for the
        # project file's absolute-limit unit selection.
        sections = read_ep_ini(opts.metadata)
        file_descr = sections.get("FileDescription", {}) or sections.get("filedescription", {})
        for k, v in file_descr.items():
            if k.endswith("_variable"):
                idx = k.split("_")[1]
                gas = str(v).strip().lower()
                if gas in {"co2", "h2o", "ch4", "n2o", "gas4"}:
                    mt = file_descr.get(f"col_{idx}_measure_type", "")
                    species_measure_type[gas] = str(mt).strip().lower()
        target = out_dir / fluxit_metadata_filename
        _safe_write(target, md_res.text, force=opts.force)
        written.append(target)
        for c in md_res.log.items:
            overall._items.append(c)

    # 2. Biomet metadata.
    biomet_res: BiometConvertResult | None = None
    if opts.biomet_metadata is not None:
        biomet_res = convert_biomet(opts.biomet_metadata, site_id=site_id)
        target = out_dir / fluxit_biomet_filename
        _safe_write(target, biomet_res.text, force=opts.force)
        written.append(target)
        for c in biomet_res.log.items:
            overall._items.append(c)

    # 2b. Biomet data CSV → ICOS L2 Meteo CSV. Unlike the converters above
    #     (which translate *config*), this transforms an actual data file.
    #     The generated FluxIT project points [biomet] data_path at the result.
    have_biomet_data = False
    if opts.biomet_data is not None:
        target = out_dir / fluxit_biomet_data_filename
        if target.exists() and not opts.force:
            raise FileExistsError(
                f"Refusing to overwrite existing file: {target}. Pass --force to overwrite."
            )
        data_res = convert_biomet_data(
            opts.biomet_data, target, slot_minutes=opts.slot_minutes)
        written.append(target)
        have_biomet_data = True
        overall.add(
            "info", "Biomet data", code="biomet-data-converted",
            summary=(f"Converted biomet data CSV → {fluxit_biomet_data_filename} "
                     f"({data_res.n_rows} rows, {len(data_res.columns_mapped)} vars)."),
            detail=(f"Mapped: {', '.join(data_res.columns_mapped)}."
                    + (f" Dropped unrecognised: {', '.join(data_res.columns_dropped)}."
                       if data_res.columns_dropped else "")),
        )
        if data_res.columns_dropped:
            overall.add(
                "warn", "Biomet data", code="biomet-data-columns-dropped",
                summary=(f"{len(data_res.columns_dropped)} biomet column(s) dropped "
                         "(unrecognised): " + ", ".join(data_res.columns_dropped)),
                detail="Extend COLUMN_MAP in fluxit.ep2fluxit._biomet_data to keep them.",
            )
        if data_res.unit_conversions:
            overall.add(
                "info", "Biomet data", code="biomet-data-units-converted",
                summary=(f"{len(data_res.unit_conversions)} column(s) converted to the ICOS L2 "
                         "units from the file's units row: "
                         + ", ".join(f"{c} {a} -> {b}" for c, (a, b) in data_res.unit_conversions.items())),
                detail="fluxit's ICOS L2 reader assumes these units (fluxit.biomet.ICOS_L2_SOURCE_UNITS).",
            )
        for note in data_res.notes:
            overall.add(
                "warn", "Biomet data", code="biomet-data-unit-kept",
                subject=note.split(":", 1)[0], summary=note,
                detail="The column is written as the file carried it; check its unit before use.",
            )

    # 3. Dynamic metadata.
    dyn_res: DynamicConvertResult | None = None
    if opts.dynamic_metadata is not None:
        sonic_handle = next((h for ep_model, h in (md_res.instrument_handles.items()
                                                   if md_res else [])), "A")
        dyn_res = convert_dynamic(
            opts.dynamic_metadata,
            species_to_handle=species_to_handle,
            sonic_handle=sonic_handle,
            input_timezone=opts.input_timezone,
        )
        target = out_dir / fluxit_changes_filename
        _safe_write(target, dyn_res.text, force=opts.force)
        written.append(target)
        for c in dyn_res.log.items:
            overall._items.append(c)

    # 4. Project file.
    project_res: ProjectConvertResult | None = None
    if opts.eddypro is not None:
        project_res = convert_eddypro(
            opts.eddypro,
            site_id_override=site_id,
            metadata_path_override=fluxit_metadata_filename if md_res else None,
            species_to_handle=species_to_handle,
            species_measure_type=species_measure_type,
            column_index_to_label=md_res.column_index_to_label if md_res else None,
            fluxit_metadata_filename=fluxit_metadata_filename if md_res else None,
            fluxit_biomet_data_filename=fluxit_biomet_data_filename if have_biomet_data else None,
            fluxit_changes_filename=fluxit_changes_filename if dyn_res else None,
            start_override=opts.start_date,
            end_override=opts.end_date,
            fc_rh_fit=opts.fc_rh_fit,
            sampling_frequency_hz=md_res.sampling_frequency_hz if md_res else None,
            out_dir=out_dir,
        )
        target = out_dir / fluxit_project_filename
        _safe_write(target, project_res.text, force=opts.force)
        written.append(target)
        for c in project_res.log.items:
            overall._items.append(c)

    # 5. Combined caveats report.
    sources = [str(x) for x in (opts.eddypro, opts.metadata, opts.biomet_metadata,
                                opts.biomet_data, opts.dynamic_metadata)
               if x is not None]
    report = cav.render_report(overall,
                               source="\n  ".join(sources),
                               target=str(out_dir))
    report_path = out_dir / report_filename
    _safe_write(report_path, report, force=opts.force)
    written.append(report_path)

    return RunResult(written=written, log=overall)


# ─────────────────────────────────────────────────────────────────────
# argparse
# ─────────────────────────────────────────────────────────────────────
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m fluxit.ep2fluxit",
        description="Convert EddyPro project / metadata / biomet / dynamic "
                    "metadata files to the equivalent FluxIT inputs.",
    )
    p.add_argument("--eddypro", type=pathlib.Path,
                   help="Path to an EP project file (.eddypro).")
    p.add_argument("--metadata", type=pathlib.Path,
                   help="Path to an EP GHG metadata file (.metadata).")
    p.add_argument("--biomet-metadata", type=pathlib.Path,
                   help="Path to an EP biomet metadata file (-biomet.metadata).")
    p.add_argument("--biomet-data", type=pathlib.Path,
                   help="Path to an EP-input biomet data CSV (two-row header). "
                        "Converted to an ICOS L2 Meteo CSV (meteo_<id>_L2.csv) "
                        "and wired into the FluxIT project's [biomet] data_path.")
    p.add_argument("--slot-minutes", type=int, default=30,
                   help="Biomet slot length in minutes for --biomet-data (default 30).")
    p.add_argument("--dynamic-metadata", type=pathlib.Path,
                   help="Path to an EP dynamic metadata CSV.")
    p.add_argument("--out-dir", type=pathlib.Path, required=True,
                   help="Directory to write the converted files into.")
    p.add_argument("--id", dest="site_id",
                   help="Override site id (used in output filenames).")
    p.add_argument("--input-timezone", default="UTC",
                   help="Timezone of EP timestamps in the dynamic metadata file. "
                        "Use an IANA name like 'Europe/Paris', or 'UTC' (default).")
    p.add_argument("--start",
                   help="Processing-window start (e.g. 2024-01-01T00:00). Overrides "
                        "the EP pr_start_date; use when the .eddypro has placeholder "
                        "dates (pr_subset=0) but the true window is known.")
    p.add_argument("--end",
                   help="Processing-window end (e.g. 2024-10-01T00:00). Overrides the "
                        "EP pr_end_date. end_date is the end of the last slot.")
    p.add_argument("--fc-rh-fit", dest="fc_rh_fit", default="eddypro",
                   choices=("eddypro", "log_lnis", "log_all"),
                   help="H2O fc(RH) fit method to write. Default 'eddypro' "
                        "reproduces the source run; use 'log_lnis' when "
                        "migrating to fluxit's own (better) method.")
    p.add_argument("--raw-sample", type=pathlib.Path,
                   help="one raw data file whose header names resolve columns "
                        "the EP metadata marks not_numeric (e.g. the ICOS "
                        "SA_DIAG sonic diagnostic, which EP metadata cannot "
                        "express and which is a live QC input)")
    p.add_argument("--force", action="store_true",
                   help="Overwrite existing files in --out-dir.")
    p.add_argument("-v", "--verbose", action="count", default=0,
                   help="Increase log verbosity (-v, -vv).")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    level = logging.WARNING - 10 * min(args.verbose, 2)
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")

    if not any([args.eddypro, args.metadata, args.biomet_metadata,
                args.biomet_data, args.dynamic_metadata]):
        parser.error("at least one of --eddypro, --metadata, --biomet-metadata, "
                     "--biomet-data, --dynamic-metadata must be given")

    opts = RunOptions(
        eddypro=args.eddypro,
        metadata=args.metadata,
        biomet_metadata=args.biomet_metadata,
        biomet_data=args.biomet_data,
        dynamic_metadata=args.dynamic_metadata,
        out_dir=args.out_dir,
        site_id=args.site_id,
        input_timezone=args.input_timezone,
        slot_minutes=args.slot_minutes,
        start_date=args.start,
        end_date=args.end,
        force=args.force,
        raw_sample=args.raw_sample,
    )

    try:
        result = run(opts)
    except FileExistsError as e:
        print(str(e), file=sys.stderr)
        return 2

    print(f"Wrote {len(result.written)} file(s) to {opts.out_dir}:")
    for path in result.written:
        print(f"  {path}")
    if result.log:
        n_manual = sum(1 for c in result.log.items if c.severity == "manual")
        n_warn = sum(1 for c in result.log.items if c.severity == "warn")
        n_info = sum(1 for c in result.log.items if c.severity == "info")
        print(f"\n{len(result.log)} caveat(s): "
              f"{n_manual} manual / {n_warn} warn / {n_info} info "
              "(see CONVERSION_REPORT.md)")
    return 0
