# Biomet tables that declare their layout

> **Status: implemented** (fluxit-034, 2026-11-04). Canon: kept true to
> `src/fluxit/biomet_tables.py` and the `[biomet]` section of
> [CONFIG.md](../CONFIG.md). The aqueduct decisions are 901-920 in
> `..\DECISIONS.md` (outside this repo).

`onboard_biomet` reads ICOS L2 Meteo and the biomet embedded in a `.ghg`,
whose layouts a convention fixes. This note is about the biomet tables whose
layout is declared instead: by the table's own header (`format = campbell`:
Campbell TOA5 and TOB1 summary tables, and the Biomet table of an EasyFlux
DL bundle), or by the project (`format = csv`: a plain CSV). Both come out
of `fluxit.biomet_tables` as one `DeclaredTable` (the values
under their store names, each record's naive local start and end, the units
the file declares) and are placed and converted by `onboard_biomet` as an
ICOS L2 table is: each record on UTC with the `Site.utc_offset` in force at
its start, converted with the units of its own metadata state. Nothing else
is done to a value.

## D1. Campbell tables are one format, told apart by content

`format = campbell` reads a TOA5 (text) or TOB1 (binary) summary table,
whichever the file is: the first bytes say (`"TOA5"`, `"TOB1"`). *Rejected:*
a format per file type, which the one-format-per-project rule would turn
into refusing a TOA5 table beside a TOB1 one of the same logger.

## D2. A record ends at its stamp

A Campbell logger stores a summary record at the end of the interval it
covers and stamps it then. The record runs from its stamp minus the table's
interval to its stamp; the interval is the median spacing of the stamps (a
TOA5 or TOB1 declares none), so a gap does not change it. The bench shows
the convention: the EasyFlux bundle's Biomet records run 20:31 to 21:00
beside a time series from 20:30:00.1; Logan's CSFlux table, started 14:34,
has its first record at 15:00. *Rejected:* a declared start/end for Campbell
tables (the convention is the logger's, not the site's).

## D3. Names are the header's, the `_1_1_1` sensor the bare primary

A column keeps the name its header gives, except that the position-1 sensor
of an `_H_V_R` triplet is the bare primary (`TA_1_1_1` -> `TA`), by the rule
the GHG reader applies (`onboard_biomet.ghg_biomet_store_name`). Where the
table also holds the bare column (EasyFlux writes `G` beside `G_1_1_1`), the
logger's own bare column keeps the name and the other its triplet, which,
like every replicate, the store does not keep. *Rejected:* the names as
written (`TA_1_1_1` is a replicate name, so TA and RH would never reach the
flux computation); the triplet winning (the bare column is the one the
logger computed for the site).

## D4. Units: the metadata, then the header, then the ICOS convention

The unit of a column is the pair's `[biomet.vid.<name>] source_units` when
it declares one (or one for the base name), else the unit the header gives,
else the ICOS L2 convention for the name: the order the GHG reader already
uses for its DATAH units. Campbell writes units as factors with exponents
(`W m-2`, `m s-1`, `kg m-1 s-2`) and a few whole spellings (`deg C`, `%`,
`decimal degrees`); `biomet_tables.campbell_unit` gives them in the unit
registry's spelling and gives nothing for a unit the registry does not read
(`ugCH4 m-2 s-1`, `fraction`). A column whose type has a canonical unit and
whose header unit is not read, with no `[biomet.vid.*]` over it, refuses the
file, and the message names the declaration that fixes it; so does a unit
that does not convert. *Rejected:* the ICOS convention over a unit the file
states (a guess), and leaving the column out with a warning (TA would be
gone with a line in a log).

## D5. What is not a biomet table is left out, with the reason

A table whose first records are less than a second apart is a time series,
the EC stream's (identify's line, `SUMMARY_MIN_INTERVAL_S`, pinned equal to
`identify._HF_MAX_INTERVAL_S`); it is told by its first two records, so a
day's time series is never decoded for it. A table of one record has no
interval and is not read. A TOB3 summary table is not read (FluxIT reads
TOB3 time series). A column of words is not a variable: a TOB1 declares it
`ASCII(n)`, a TOA5 shows it by holding no number in any cell (`NAN` is a
missing number). Each is logged and the other files are read. *Rejected:*
refusing them: a logger's folder holds its time series beside its tables.

## D6. Missing values

`NAN` (a logger's) and `-9999` (the suite's sentinel, as in the other
biomet readers) are missing. *Rejected:* `NAN` only.

## D7. Read through the store

A run without a store reads an ICOS L2 file directly, as before; with
`format = campbell` or `csv` it stops and says to set `[io] store_dir`,
rather than read the table as an ICOS file. The format, and a CSV's whole
layout, are part of the onboarded stream's signature for the declared
formats only, so a store onboarded under another format or layout is
re-read and an ICOS L2 or GHG store is not.

## D8. An EasyFlux DL bundle's Biomet table is a Campbell table

A `.tar` under `format = campbell` is read as a bundle: its Biomet table
(known by the table name in its own header, `fluxit.dl_bundle`) is the TOB1
it is, read by D1-D6; a bundle without one is skipped. Bundles are read
whole, like a table, not bounded by the onboarding period as GHG archives
are. *Rejected:* a `dl_bundle` format of its own (D1), and bounding bundles
by their payload's time (a cost saving only: records outside the period are
stored, as an ICOS table's are). The bench bundle's values are all NaN, so
its values were compared on a scratch bundle with a week of Logan's CSFlux
records under its Biomet header
(evidence).

## D9. A plain CSV's layout is declared in `[biomet]`

`format = csv` reads a delimited file by what `[biomet]` declares: the
column(s) whose stamps mark each record's start (`timestamp_start_column`)
or end (`timestamp_end_column`), several joined with a space (`DATE,
TIME`); `timestamp_format`; and `columns = <name> = <column> [<unit>], ...`,
the variables. With both stamps a record runs from one to the other; with
one it lasts the stamps' median spacing (D2). Optional: `separator`,
`skip_rows` (a units row), `na_values`. An incomplete layout is refused
before any file is read, naming every key missing; a column the file lacks
is refused, naming the file's columns. Rows whose stamp does not read are
left out with one warning per file, as for multi-day text. *Rejected:* the
layout in the metadata pair as `[biomet.vid.<name>] column = ...` (it would
change with time, but the stamp column has to be known before the records
can be put in a metadata state; the seam for that is
`onboard_biomet.biomet_source_spec_at`).

## D10. No edge is assumed, and no column is read undeclared

Which edge a single stamp marks is said by the key that names its column;
there is no default, because a wrong one moves every record by its length.
`columns` is required: without it the index column, `DOY`, `DATE` and the
like would be stored as biomet. A unit may be left out where the metadata or
the ICOS convention gives it; one given is translated as a header's (D4)
and refused the same way when FluxIT does not read it. A declared name that
is a replicate (`TS_2`) is said and not kept, as the store keeps bare-name
primaries. identify gives what the file tells: the format, the file, the
separator, both stamp columns and their format when the file names both
edges (`TIMESTAMP_START`/`_END`), or the stamps' format and a note asking
which edge a single time column marks; and a note asking for `columns`.

## D11. `biomet.data_dir` is a set of sources

`data_dir` takes one source per line, as `io.raw_data_dir` does
(`config.raw_data_entries`): a folder is walked through its subfolders for
the format's files (or `glob_pattern`'s), a file is read when it matches.
This is how the biomet embedded in GHG archives spread over several raw
sources, or in a subfolder, is onboarded: the same sources are listed here.
A source that does not exist is an error naming it. *Rejected:* defaulting
a `format = ghg` project's biomet to `io.raw_data_dir` (it would change what
a project that sets the format and no source onboards, and the sources are
one line to list); an empty folder's silence for a missing one (a mistyped
source gave no biomet and no error).

## D12. One bare name, one file

The manifest knows a biomet file by its bare name (`biomet_files`), so two
distinct files of one name among the biomet sources, by any of the three
selectors, are refused with both paths (`io.check_name_collisions`,
`SourceCollisionError`), the raw sources' rule. A file reached twice is
read once. identify's GHG and bundle candidates give `biomet.data_dir` as
the list of their sources (`_sources`, as for `io.raw_data_dir`), the
bundles' with `glob_pattern = *.tar`.

## D13. The stored columns are predicted by the readers' own rules

`onboard_biomet.biomet_stored_columns(cfg, md_flat, source_columns=None)` says
which columns a biomet source gives the store, and so the pipeline, without
opening a file: the biomet counterpart of `io.profile_stored_columns`, for a UI
that offers biomet variables before onboarding (fluxit-161). It returns a
`BiometColumns`: per stored column a `BiometColumn` (store `name`, `source`
column, `source_unit` and canonical `unit` when converted, flux-output
`output_name`), the source columns `ignored` with the reason, whether the
prediction is `complete`, and the `problems` onboarding would refuse the source
for, in its words.

It calls what the readers call, never a copy: the GHG member's naming
(`ghg_biomet_columns`, factored out of `_read_ghg_biomet_member`), a Campbell
header's (`biomet_tables.campbell_header_columns`, on `campbell_store_names`
and the readers' stamp-column constants), the CSV layout (`csv_layout`,
`parse_columns`), `biomet._select_stored_columns`, the declared units
(`biomet_tables.declared_units`, `_with_declared_units`,
`_check_declared_units`) and the conversion (`biomet.biomet_conversion_plan`,
factored out of `_harmonize_units`). A CSV declares every column in `[biomet]`;
the other formats carry theirs in the file, so the caller passes that list as
`source_columns` (a GHG archive's `-biomet.metadata` through
`ghg_biomet_metadata_columns`, a Campbell header, an ICOS L2 header row), and
without it the metadata's `[biomet.vid.*]` sections name the columns, which
covers only those that declare a unit (`complete = False`). What a reader
drops by content (a Campbell text column, a GHG field the `-biomet.metadata`
does not describe, such as `CHK`) a description cannot show. *Rejected:*
reading each source's header inside the function (the task asks for no file
read, and a GHG archive is a zip to open); predicting from the metadata alone
for every format (it never names a unit-less column).
