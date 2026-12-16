# identify — what a path holds and how FluxIT would read it

> **Status: implemented 2026-11-04**, per file and grouped.
> `src/fluxit/identify.py`, `python -m fluxit.identify`. Tests:
> `tests/test_identify.py` (per file), `tests/test_identify_groups.py`
> (grouped), `tests/test_identify_bench.py` (every file of every set of the
> test bench named, read in place; skipped where the bench is absent).

## Why it is in the engine

The FluxIT store is the only way data enters a UI, and recognising
a file is reading it. A UI that recognises files itself, by extension, does
it twice and promises routes the engine then decides separately. The
engine says, once, what each file is and which of its readers takes it, and
the UI shows that.

## The call

```text
python -m fluxit.identify PATH [PATH ...] [--no-recursive] [--json | --files] [--out FILE]
```

The table (default) shows the groups, the conflicts and what was ignored;
`--files` adds a line per file; `--json` prints the result a UI reads;
`--out` also writes it to a file.

```python
from fluxit.identify import identify, identify_file
result = identify([folder, file, ...], recursive=True)   # IdentifyResult
result.to_json()                                          # what a UI reads
identify_file(path)                                       # FileId, one file
template_raw_kinds(template)                              # the raw kinds a file_name_template declares
```

Onboarding and the pre-flight ask `identify_file` of every file under the raw
sources that no template reads under its own extension, and leave it out
unless its kind is one of `template_raw_kinds` of the templates
(`timeline.declared_raw`, `design/onboarding-preflight.md`, *Which files*).

Folders are walked through their subfolders (`--no-recursive`: only the files
directly in them); a file reached twice is listed once; a path that does not
exist is listed under `missing`; a FluxIT store found inside a folder
(`manifest.json` beside `ec/` or `biomet/`, or a `*.fluxit` folder) is not
walked. The command exits 1 only when no path given exists.

## What a file is

Each file gets a **kind** and zero or more **roles**. A role is one way the
file feeds the onboarding INI: its group (`raw`, `base_metadata`, `changes`,
`overrides`, `biomet`), how FluxIT reads it, and whether FluxIT has that
reader today (`readable`). A file with no role is **ignored**, with the reason.
A kind FluxIT recognises but cannot read yet keeps its role, `readable =
false`, and a reason that begins "no reader yet".

| kind | what | roles | readable today |
|---|---|---|---|
| `ghg` | LI-COR GHG archive, one half hour | raw (`.ghg` reader); base_metadata (the scrape, `--from-ghg`) if it embeds a `.metadata`; biomet (`format = ghg`) if it embeds a `-biomet.data` | yes; no when its name carries no `yyyy-mm-ddTHHMMSS` stamp (the scrape skips it, onboarding cannot place it) |
| `ghg-multi` | GHG archive holding several file periods (one EC `.data` member each) | raw (`.ghg` reader, cut into 30-min pieces by each row's `Date` and `Time`; `ghg-several-periods.md`); base_metadata (the scrape, each period's `.metadata` dated by its member's name); biomet (`format = ghg`, each period's `-biomet.data`). Details: `template` (a one-period archive's, from the first member), `periods` | yes (since fluxit-037); base_metadata no when its members' names carry no stamp |
| `tob1` | Campbell TOB1, records < 1 s apart | raw (TOB1 reader, cut into 30-min pieces by its own stamps) | yes, with the `.dat` extension the reader is registered for |
| `tob3` | Campbell TOB3, record interval < 1 s | raw (TOB3 reader, cut into 30-min pieces by its own stamps; `campbell-binaries.md`) | yes, with the `.dat` extension, when the reader reads its header; otherwise the reader's reason (a type, interval or resolution it refuses) |
| `dl-bundle` | EasyFlux DL `.tar` with a `Time_Series` table (known by each member's header, as the reader knows it) | raw (the bundle reader: its Time_Series, a TOB1); biomet if it has a `Biomet` table; changes (`build_metadata_timeline --from-tar`) for a Campbell TAR (TOB3) whose Metadata table is a station configuration | raw yes, unless it holds two Time_Series tables; biomet yes (`format = campbell`; `biomet-tables.md` D8) |
| `text-slot` | delimited text, one file per slot: high-frequency rows (a time column < 1 s apart, or a long table of numbers with no time column), spanning a day and five minutes at most | raw (delimited-text reader under the metadata profile, placed by `file_name_template`) | yes when its extension is `.csv`, `.txt` or `.dat` and a template reads its name |
| `text-multiday` | delimited text whose own time stamps span more than a day and five minutes; `details.time_format` is the strftime format of its stamps | raw (the delimited-text reader in 30-min pieces cut by its own stamps, once the profile declares the stamp column as `TIMESTAMP@<handle>` with that format; `multiday-text.md`) | yes when its extension is `.csv`, `.txt` or `.dat`; onboarding refuses it while no profile declares the column |
| `eddypro-metadata` | EddyPro `.metadata` (`;GHG_METADATA`, or `[FileDescription]` + `[Instruments]`) | base_metadata (`ep2fluxit --metadata`) | yes |
| `eddypro-biomet-metadata` | EddyPro biomet `.metadata` | base_metadata (`ep2fluxit --biomet-metadata`: the base's `[biomet.vid.*]`) | yes |
| `fluxit-metadata` | FluxIT metadata INI (`[Site]` and an `instrument.`, `profile.` or `vid.` section) | base_metadata (`[metadata] base_file`) | yes |
| `fluxit-changes` / `fluxit-overrides` | `timestamp_utc` first (wide, or `key,value`: long); CSV or Parquet; overrides when the name says `override` | changes (`changes.path`) / overrides (`overrides.path`) | yes |
| `eddypro-dynamic-metadata` | `date,time,…` with EddyPro's dynamic keys | changes (`ep2fluxit --dynamic-metadata`) | yes |
| `icos-l2` | `TIMESTAMP_START`/`_END` (`yyyymmddHHMM`), every other name upper-case ICOS form, one known ICOS variable | biomet (`format = icos_l2`) | yes |
| `eddypro-biomet` | EddyPro biomet CSV, a units row under the names (input `TIMESTAMP_1` or output `date,time`) | biomet (`ep2fluxit --biomet-data` → ICOS L2) | yes |
| `campbell-table` | TOA5 / TOB1 / TOB3 with records ≥ 1 s apart | biomet (`format = campbell`, the tables listed in `data_files`; `biomet-tables.md`) | TOA5 and TOB1 yes; TOB3 no reader yet |
| `biomet-csv` | a regular time series ≥ 1 s apart, or ICOS stamps with other names | biomet (`format = csv` by its declared layout; the candidate's `ini` holds what the file tells, its notes what the user declares; `biomet-tables.md` D9-D10) | yes |

Ignored, with the reason: EddyPro project files (`.eddypro`: settings, which
`ep2fluxit --eddypro` turns into a project INI), FluxIT project INIs, a
LI-COR `.data` on its own (read inside its archive), a Campbell table of one
record, tables that are not a regular time series (a table of dated events, a
BADM table), JSON, binaries, prose, empty files.

## What is read

A sniff, never the payload. A zip's member list and its small `.metadata`
member (for `file_duration`); a tar's member list, each member's first line
and the `Time_Series` member's header and three records; a text file's first
16 KiB and last 4 KiB; a TOB1's ASCII header and three records; a TOB3's
ASCII header (checked by the TOB3 reader) and frame headers. A test identifies a 6 MB text file and a 3 MB TOB1 from under
64 KiB each.

## Times

`start` and `end` are each file's own clock — the logger's, or the name's —
naive, no zone applied: a GHG's name stamp plus its embedded `file_duration`;
a TOB1's first and last records; a TOB3's first frame and the last record of
its last *written* frame (a file the logger sized in advance, or ring slots
never written, are zeros; the last valid footer is found by bisection and its
records dated by the reader's own rule, `tob3.frame_record_times`, minor
frames included, so `end` is the time `read_tob3` gives the last record; a
pause inside the file, whose record numbers jump, does not change that; a
last record older than the first frame is a wrapped ring and gives no `end`;
sub-seconds in the reader's units, `SecUsec` being ten microseconds); a
text file's first and last rows; a per-slot text without a time column, its
name's time plus the most common step between the names of its kind.
Compact stamps are read by their digit count: `strptime` takes one digit for
a field when it can, and would read `202211230030` as 00:03:00.

## The template a name gives

Per-slot text is placed by `file_name_template`. The template is inferred
over every file of one name shape (digits masked) and layout: each
date-time-shaped run in the name (a year of four digits or two, a month and
day or a day of the year, hour, minute, the separators a logger writes,
every form of the grammar in `fluxit/name_template.py`) is tried. The
template keeps the names' own text where they all agree and writes `?` (the
grammar's one-character wildcard; every other character is matched exactly)
for the seconds and wherever the names differ outside the stamp, a whole run
of digits when one of its digits does: a counter, a card date, an id that
changes. Every name is read back through
`timeline.extract_timestamp_from_filename` — the function onboarding places
files with — and the run whose times vary across the names wins, the one
nearest the end of the name among equals, and of runs ending at one place the
longest (`2023_05_01_121500` is 1 May 12:15, not 12 January 2005 read from
`05_01_1215`). So `TOA5_1982.ts_data20230504_2023_05_01_0000.dat` gives
`TOA5_1982.ts_data20230504_yyyy_mm_dd_HHMM.dat`, not the card date, and
`CR3000_Flux_23121_0030.dat` gives `CR3000_Flux_yyddd_HHMM.dat`. A GHG's
template is the scrape's own (`_template_from_name`): its stamp as tokens,
the seconds `??` (a file restarted mid-slot), the instrument id and extension
exact, so another analyser's archives start a template of their own.

The grammar reads a token wherever its letters start, so a name's own
letters can spell one: `eddypro` holds `dd`, `Hamm` holds `mm`, a `y`
before the year makes `yyyy` start a place early. Both writers compose the
template through `name_template.compose`, which writes `?` over every fixed
letter the grammar would read as a token other than the stamp's own:
`eddypro_2023-05-01T0030.csv` gives `e??ypro_yyyy-mm-ddTHHMM.csv`,
`Hamm_20230501_0030.dat` gives `Ha??_yyyymmdd_HHMM.dat`.

## Copies of embedded metadata

An EddyPro `.metadata` (or biomet `.metadata`) whose bytes equal the member of
the same name inside a GHG archive of the same walk is marked `copy_of` that
member: it is the archive's description, not a second one.

## Grouped as the onboarding INI takes it

The roles are gathered into **candidates**, one list per group: `raw`,
`base_metadata`, `changes`, `overrides`, `biomet`. A candidate is one way to
fill its group:

- **raw**: the files of one kind and one layout — a GHG logger (the name with
  its stamp masked), a Campbell station + table + columns, a bundle's logger,
  a text name shape + header + columns. Its `ini` gives `io.raw_data_dir`
  (the folders holding it, a folder inside another left out; the files
  themselves where a folder also holds other files of the extension, since
  onboarding would read those too) and, for text, `project.file_name_template`.
  A TOB1, TOB3 or bundle candidate is placed by its own stamps; its note says
  the template only has to end in its extension, which onboarding takes as
  the pattern of the files it reads. A `ghg-multi` candidate is placed by its
  own stamps too; its note says the template comes with the scraped metadata.
- **base_metadata**: the metadata embedded in one logger's archives (with the
  standalone copies of it), and each distinct EddyPro `.metadata` or FluxIT
  INI — files with identical bytes are one candidate. The biomet `.metadata`
  is a `supplement`: it completes a base and competes with none.
- **changes**, **overrides**: each distinct file; and the Metadata tables
  of one logger's Campbell TAR archives (TOB3 bundles with a station
  configuration, `DESIGN.md` D44), with any loose configuration table in
  their folders (which stays an ignored file). It reads "the site and
  positions the Metadata tables of N archives record: K changes", K counted
  as `build_metadata_timeline --from-tar` counts them. Its command is that
  mode's, with placeholders for the base INI that describes the instruments
  and the handles; its first note says it needs the instruments described
  in Import, and another says how many records are refused whole.
- **biomet**: the GHG-embedded biomet of one logger and the Biomet tables of
  one logger's EasyFlux bundles, each with `biomet.data_dir` as the sources
  that hold them, one per line as `io.raw_data_dir` (and, for bundles,
  `biomet.glob_pattern = *.tar`, as a logger's folder also holds `.dat`
  tables); all ICOS L2 files together (`biomet.data_files`); one station's
  Campbell summary tables of one table and layout (`format = campbell`,
  `biomet.data_files`); each plain CSV (`format = csv`: its `ini` holds what
  the file tells of its layout, its notes what is left to declare;
  `biomet-tables.md` D9-D10); each other file or table.

Each candidate says `readable` (every file's role is), `first`/`last`, the
INI keys it fills (`ini`) or the command that converts it (`command`, with
`<out-dir>` for the caller to fill). Candidates are sorted readable first, then
by time, and numbered in that order (`raw-1`, `base-1`, …); each file's role
carries its candidate's id.

**Conflicts** are two candidates for one slot: two or more base candidates
(a project takes one base); two change logs, or two overrides files; raw
candidates whose files overlap in time (Logan's TOB1 and TOB3 of 07-18), a
file name held in two places (onboarding refuses it), two files of one
candidate starting at one time; biomet candidates overlapping in time (a
project reads one biomet format). A candidate whose time cannot be read
without its payload may overlap any other, and is said to.

**Empty** is nothing FluxIT can read: no readable candidate in any group. It
is said in `notes[0]` — no files, nothing of a kind FluxIT reads, or kinds
recognised that it cannot read, with each candidate's reason (no reader yet,
or what a reader refuses). Metadata or biomet without raw data is
not empty, but `notes[0]` says the minimum to import is one raw data file.

### The JSON

```json
{
 "fluxit_identify": 1,
 "paths": ["D:/site"], "recursive": true,
 "empty": false,
 "summary": "340 file(s); raw sources: 1 candidate(s); ...",
 "groups": {
  "raw": [{"id": "raw-1", "group": "raw", "kind": "ghg", "what": "...",
           "how": "...", "readable": true, "reason": "", "n_files": 336,
           "first": "2024-10-09T00:00:00", "last": "2024-10-16T00:00:00",
           "ini": {"io.raw_data_dir": ["D:/site/data"]}, "command": [],
           "supplement": false, "notes": [], "files": ["..."], "copies": []}],
  "base_metadata": [...], "changes": [...], "overrides": [...], "biomet": [...]
 },
 "conflicts": [{"group": "base_metadata", "candidates": ["base-1", "base-2"],
                "what": "2 candidates for the base metadata; a project takes one",
                "examples": [["path a", "path b"]]}],
 "ignored": [{"path": "...", "name": "README.md", "kind": "unrecognised",
              "what": "text", "reason": "..."}],
 "missing": [], "skipped": [{"path": "...", "reason": "a FluxIT store, not walked"}],
 "notes": [],
 "station_configuration": [{"source": "...", "table": "stn_confg_array",
            "format": "TOA5", "record_time": "2026-10-14 09:13:04", "records": 1,
            "units_declared": true, "sonic_model": "csat3",
            "values": [{"key": "Site.latitude", "value": 41.76499, "unit": "deg",
                        "columns": ["latitude", "hemisphere_NS"], "assumed": true,
                        "how": "|41.76499| x +1 = 41.76499"}],
            "undeclared": [{"key": "Site.displacement_height",
                            "columns": ["displacement_user"], "reason": "..."}],
            "reported": [{"column": "surface_type", "value": 2.0, "unit": "",
                          "meaning": "grass (code 2)", "assumed": true}],
            "assumptions": [{"column": "hemisphere_NS", "meaning": "..."}],
            "files": ["..."]}],
 "files": [{"path": "...", "name": "...", "kind": "ghg", "what": "...",
            "roles": [{"group": "raw", "how": "...", "readable": true,
                       "reason": "", "candidate": "raw-1"}],
            "ignored": false, "reason": "", "start": "...", "end": "...",
            "details": {"template": "...", "...": "..."}}]
}
```

`station_configuration` lists each distinct Campbell station configuration
the walk found (a loose `campbell-station-config` table, or a bundle's
metadata table), mapped to metadata keys with their `assumed` marks
(`fluxit.campbell_station`, [campbell-binaries.md](campbell-binaries.md)
D11-D12), once, with the `files` carrying it; each of those files'
`details["station_configuration"]` is its entry's index (from
`identify_file` alone, the mapping itself). Instrument keys name a role,
`instrument.<sonic>.`, `<co2_h2o_analyser>`, `<ch4_analyser>`, for the
reader to replace by its handles. The configuration feeds no group: it
describes the station, and the base metadata is built with its values. Its
sidecar `<stem>.fluxit.ini` (kind `campbell-station-config-sidecar`, ignored,
never base metadata) adds its keys to the entry, which then carries a
`sidecar` object: `path`, the `keys` added, `conflicts` with the table (the
table wins), `refused` keys with their reasons ([DESIGN.md](../DESIGN.md)
D43).

`kind` values are the keys of `fluxit.identify.KINDS`; `details` varies by
kind and is for display, with one exception: for a TOB1, a TOB3 and a
bundle's Time_Series, `columns` are the columns the reader hands the
profile, in order — a TOB3's begin with `SECONDS`, `NANOSECONDS`, `RECORD`
like its TOB1 conversion's, which its file header does not list. A text
file's `columns` are its header's names — an empty list when it has no
header row (`header_rows` 0) — and `n_columns` is its width either way. A GHG archive's `columns` and
`column_instruments` are its embedded `.metadata`'s `col_<N>_variable` and
`col_<N>_instrument`, after the `DATA` token every data row starts with (named
by `data_label`), in the order of the profile the scrape writes, which carries
them as `names` and `name_instruments`; never the `.data` member's header line
(a multi-period archive: its first period's). These are the files' own names a
profile's optional `names` key takes (`docs/metadata/metadata_reference.ini`).
`fluxit_identify` is the schema version: a change
that would break a reader of this shape raises it.

## Choices, and what was not taken

- **One second divides raw data from summary tables.** EC data are 5–20 Hz;
  biomet and flux tables are a minute or more. Not taken: column-name lists
  (a UI's former `is_tob1_biomet`), which miss the next logger program.
- **More than a day and a chunk (five minutes) of a text file's own stamps
  is multi-day text.** A day file is still one file, whose length the
  metadata declares as `[Site] file_duration` (any positive number of
  minutes), and one holding a few samples too many stays one. The line is
  onboarding's (`multiday_text.MULTIDAY_SPAN_SECONDS`; fluxit-033 moved it
  from exactly a day), so what identify calls multi-day is what onboarding
  cuts into pieces. Not taken: comparing with a declared file duration,
  which identify does not have.
- **Changes and overrides are told apart by name.** Both are the same wide
  (or long) CSV; a UI names its corrections `metadata_overrides_<slug>.csv`.
  Not taken: by content (there is no difference to find).
- **Overrides are a group of their own**, beside the four the import screen
  shows, because the INI takes them under their own key. Not taken: folding
  them into changes (one key could not be written from it).
- **Every candidate counts towards a conflict, readable or not.** Logan's
  TOB3 had no reader when this was written and has one since fluxit-032; the
  user resolves two sources for one day either way. Not taken: conflicts among readable candidates only.
- **Empty means nothing readable in any group.** Metadata alone is not empty
  (the raw data may be added next), and says so. Not taken: empty as "no raw
  data", which would refuse a first step the import allows.
