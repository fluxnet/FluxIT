# FluxIT configuration reference

This document describes the configuration keys currently read by the pipeline
from `project.ini`. Keys are stored as `section.key` strings in the in-memory
cfg dictionary.

Notes:
- Values are parsed as strings; numeric and boolean keys are cast in code. A
  `(bool)` key accepts `1`, `true`, `yes`, `y`, `on` and `0`, `false`, `no`,
  `n`, `off`, in any case; every reader is `config.flag_on`, so the set is
  the same for every key.
- A key that nothing reads any more (`config.UNREAD_KEYS`: the five of
  2026-10-19 are `raw.qc_level`, `raw.filter_diagnostic_flags.columns`,
  `raw.despike_raw_data.vickers97.sample_hz`,
  `correct_spectral_attenuations.cospectral_model` and
  `in_situ.ibrom_degradation_tf`; since 2026-11-22 `output.extra_metrics`,
  every extra column being written) is warned about once, by name, with
  what applies instead; the run goes on.
- A relative path resolves against the folder of the project INI, whichever
  key names it: `io.*`, `metadata.*`, `output.intermediate.dir`,
  `plugins.r.tmp.dir`, an R step's `script`,
  `correct_spectral_attenuations.in_situ.assessment_file`,
  `reuse.prior_results_folder`. A path that exists only relative to the
  working directory is used, with one warning naming the key and this rule,
  so a project written before 2026-10-19 keeps running; an absolute path is
  taken as it is (DESIGN.md D13).
- `config_types.ini` and `metadata_types.ini` ship with FluxIT; use `config.types_file`
  or `metadata.types_file` to override.
- For design rationale and evolving feature notes, see `docs/DESIGN.md`.

## Minimum required keys

You need these for the pipeline to run:
- `[project] id`
- `[metadata] base_file`
- `[project] file_name_template` (or metadata file provides `file_name_template`)
- `[io] raw_data_dir`
- `[io] output_dir`

Everything else is optional or has defaults.

### The default pipeline

A project that names the station and nothing else about methods runs the
default pipeline (fluxit-209): diagnostic flags (`basic`), plausibility
bounds (`default`), Vickers and Mahrt (1997) despiking, the Vitale et al.
(2020) tests, linear gap filling, the planar fit, block detrending, the optimized
time lag, WPL, the gases' spectral corrections in situ and H's and TAU's after
Moncrieff et al. (1997), units harmonised (`units.enabled = true`); no drift
correction, no wind-direction filter, no random uncertainty. The planar fit,
the time lag and the in-situ corrections read the station's `default`
assessments when they serve the project's settings. A run with no reduction
over its averaging period (no store, or a store not reduced at the project's
`time.slot_minutes`) has nothing to fit them to and takes double rotation,
`covmax`, and the gases uncorrected with H and TAU still after Moncrieff;
the run log says which, once.

`python -m fluxit.run defaults --project-settings <project.ini> [--report
<file.json>]` writes those defaults for the project's station as JSON and
touches nothing (`fluxit/defaults.py`, `station_defaults`): `version`,
`record` (whether the run has a reduced record) and `no_record` (why not),
`settings` (key → value in this file's vocabulary, every key above), and
beside the methods every setting of the steps that has one default whatever
the station (the despiking, interpolation, planar-fit, time-lag, detrending,
QC, spectral and random-uncertainty settings, the statistics, `biomet.use_for_td`,
the failure policies; null where the key's absence is its default: no bound,
no seed, the whole record), `per_name` (keys that carry a column, gas, month
or variable name, as `<NAME>` templates with the default of every name not
in `settings`), `computed` (key → what fluxit computes the default from: the
station's columns, its instruments, the averaging period, or another key such
as `compatibility.mode`), and
`steps`, one per step in pipeline order with `step`, `key`, `method`, `on`
and, for the three that read an assessment, `assessment_key` and
`assessment` (`default`, or null where the method reads none). A key the
project sets is not read: the file is fluxit's defaults, for a caller to
show beside the project's own choices. `version` is 2 since fluxit-226
removed the `extra_metrics` field: the extra output columns are no choice
(see *The extra columns* under `[output]`).

## [project]

- `id` (string, required)
  Project identifier used in outputs and intermediate paths.
- `version` (string, optional, default "0")
  Pipeline version stored in output rows and taps.
- `file_name_template` (string, required unless provided in metadata)
  Template for parsing timestamps from filenames. Tokens
  (`fluxit/name_template.py`): a year, `yyyy` or `yy` (two digits, read as
  Python's `%y`: 69-99 are 1969-1999, 00-68 are 2000-2068); a date, `mm` and
  `dd` or `ddd` (the day of the year, 001 = 1 January, 366 only in a leap
  year); `HH`, `MM`. Each once; a template with `ddd` and `mm` or `dd` is
  refused. Example: `yyyymmdd_HHMM_site.dat`, `site_yyyyddd_HHMM.dat`. Each
  token is read as its own number of digits, longest first (`yyyy` is never
  `yy` twice), so no separator is needed between them: ICOS names
  `BE-Dor_EC_202409010000_v01.csv` read with `BE-Dor_EC_yyyymmddHHMM_v01.csv`.
  Every other character is fixed text that must match the name exactly
  (`.dat` does not read `.csv`), except `?`, which matches any one character
  (seconds, a counter, an id that changes): `yyyy-mm-ddTHHMM??_AIU-1464.ghg`.
- `start_date` (string, optional)
  The start of the **first** slot (inclusive). Accepts `YYYY-MM-DD` or ISO
  datetime (`YYYY-MM-DDTHH:MM`), local standard time.
- `end_date` (string, optional)
  The end of the **last** slot: a slot is processed when it ends at or before
  `end_date` (`start_date 00:00`, `end_date 00:30` is one 30-min slot). Same
  format as `start_date`; local standard time, like `start_date`. At
  onboarding the pair bounds the EC files and, since 2026-10-19, the biomet
  archives of `[biomet] format = ghg` (one archive is one slot, placed by
  name) before any file is hashed or opened; a whole-period biomet table
  (`icos_l2`, a Campbell table, a bundle) is read whole and, since
  2026-11-09, only its records that overlap the period are stored (each
  whole), as for an archive of several periods.

## [metadata]

- `base_file` (path, required)
  Base metadata INI with instruments, VIDs, profiles, and defaults. A
  synthetic reference that declares every key with a comment on each, and
  passes the gate, is `docs/metadata/metadata_reference.ini`; its change
  log in both formats and its overrides sit beside it, and
  [`metadata/README.md`](metadata/README.md) is the guide for writing the
  pair from one's own records.
- `changes.path` (path, optional)
  CSV or Parquet file with sparse metadata changes over time.
  If relative, it is resolved against the `project.ini` folder.
- `changes.format` (string, optional, default "wide")
  `wide` expects `timestamp_utc` plus any changed keys per row.
  `long` expects columns `timestamp_utc,key,value`.
- `overrides.path` (path, optional)
  **User-correction layer**: same file formats as the change log, applied
  with *precedence* over base + changes. From an override row's effective
  time onward its value shadows the base and every change-log row for that
  key — including change rows with later timestamps — until a later
  override row for the same key. A later row whose value is the reserved
  word `RELEASE` (any case) ends the override: from its time the key
  resolves from base + changes again, as if no override had been set,
  including change rows dated while the override held. A file without the
  word resolves as it always did. This keeps a machine-scraped timeline
  (e.g. `metadata_timeline --from-ghg`) regenerable at will while user
  corrections survive in their own file; the diff between the layers is
  the record of what the user corrected. Overrides invalidate exactly the
  slots they affect, like any other metadata change.
- `overrides.format` (string, optional, default "wide")
  Same as `changes.format`.
- `types_file` (path, optional)
  INI file describing metadata value types (e.g., floats/ints). Wildcards in section
  names are supported (e.g., `instrument.*.sonic`). Defaults to the bundled
  `metadata_types.ini`.
- `validation` (string, optional, default "strict")
  Up-front validation of the metadata timeline (every distinct state of
  base + changes, plus transition diffs), run before any slot is
  processed. `strict` aborts on errors (missing/invalid Site lat/lon,
  unknown instrument model, dangling instrument reference, diagnostic
  column without a resolvable `diag_rule`, malformed `diag_rule`);
  `warn` logs the errors and continues; `off` disables the gate.
  Warnings (e.g. a science VID without `source_units`) and notices
  (e.g. an unknown variable treated as auxiliary) are always logged.
  The `validate-metadata` command prints the full report and exits
  (exit code 0 with no errors, 2 otherwise):
  `python -m fluxit.run validate-metadata --project-settings <project.ini>`.
  Without a project file, and with the formal checks of the files
  themselves first (unknown keys and sections, values of the wrong type,
  change-log timestamps, duplicate, blank and no-op rows):
  `python -m fluxit.validate_metadata --base <metadata.ini> [--changes …]
  [--overrides …]` (`metadata/README.md`, §5).
- `preflight` (string, optional, default "warn")
  The onboarding pre-flight: the raw files read the way onboarding reads
  them, against their description, before the first store write
  (`docs/design/onboarding-preflight.md`). The gate places every file by
  its name (template match) and runs the cheap checks (field count against
  `expected_cols`, file extent against the slot length) and the unit check
  on the first file of every metadata state; the diagnostic rules and the
  plausibility bounds are the command's alone. `strict` stops on an error, `warn` logs
  the findings and continues, `off` skips the gate. The `preflight`
  command runs the full check and exits (0 with no errors, 2 otherwise);
  it also scans the tokens, the sentinels, the diagnostic rules and the
  plausibility bounds of the first file of every state and one file per
  day (`--deep`: every file), groups the findings once per kind, column
  and proposal, prints them and writes `preflight_report.json` in the
  output folder (`--report <path>` elsewhere), with what placing the
  files assumed as coded `notes` (an inferred `utc_offset`, an
  undeclared time key; `docs/design/onboarding-preflight.md`). It writes
  nothing else.
  `python -m fluxit.run preflight --project-settings <project.ini> [--deep]`
  Files a `file_extent` finding lists (fewer than half the records of a
  slot, or more than one and a half slots) can be deleted on record:
  `preflight --delete-extent` lists them, `preflight --delete-extent
  --yes` removes them and appends each name, size, row count and reason
  to `preflight_deleted.txt` next to the report.

## [config]

- `types_file` (path, optional)
  INI file describing project.ini value types (e.g., floats/ints). Defaults to the
  bundled `config_types.ini`.

### Metadata assembly (per slot)
- Base metadata (`metadata.ini`) is loaded into a flat `section.key` map.
- Change-log entries (if any) are overlaid by timestamp to form `md_flat`.
- If `types_file` is provided (or a bundled file is present), typed casts are applied
  to `md_flat`.
- A structured `md` is built from `md_flat` for pipeline steps.

Metadata files (referenced by `base_file`) define:
- `instrument.*` sections for instrument metadata.
- `vid.*` sections with `source_units` and optional parsing details.
- `profile.*` sections defining column layout and parsing parameters.
- `metadata.defaults.profile_id` for the active profile.

### Supported instrument models

The `model` field in an `[instrument.*]` section selects the instrument's
entry in the registry, `src/fluxit/instruments.ini`: its coordinate
convention (axis rotation, north-offset adjustment), its path and response
specifications, its diagnostic policy (`diag_rule`) and, for the LI-7500
series, the electronic `bandwidth` the spectral corrections read. Matching is
case- and separator-insensitive: `HS-50`, `hs_50` and `hs 50` are the same
model. An unknown model is an error at the metadata gate.

**A named model is usable only when it is described.** The registry's
contract (`docs/INSTRUMENT_REGISTRY.md`): an entry either carries every spec
the engine reads for its role, each from a vendor document, or it is
`incomplete`, and the metadata gate refuses the run until the
`[instrument.*]` section declares what the entry lacks — the last column of
the tables below, in the registry's units. The three `generic_*` models carry
nothing and exist so a site can name an instrument class and declare its
specs; `model = custom` bypasses the registry and is checked the same way. A
zero is never a value: an unknown figure is an empty key, and the validation
report names it.

A sonic reads `path_length` (mm, the slant transducer-to-transducer distance,
not its vertical projection), `hpath_length` (mm, the horizontal projection)
and `response_time` (ms, 1000 / measurement rate). A gas analyser reads
`path_type` (`open` | `closed`), `path_length` (mm), `path_width` (mm) and
`response_time` (ms), plus the optional `bandwidth` (s), `diag_rule` and
`cell_pressure` (kPa). A closed path that carries `cell_pressure` is a cell
the sample flow drives (the TGAs: the TGA200A 3.1 kPa, the others 2 kPa as a placeholder): its averaging term
runs along the cell, `path_length` long, at the gas speed
`flow_rate × (ambient / cell pressure) / (π path_width² / 4)`, and with no
`flow_rate`, cell pressure, ambient pressure or bore it contributes no term.
A closed path without it (the LI-COR cells, the EC155) keeps the averaging of
a sensor in the wind. An
integrated system (`type = integrated`) carries both sets under `sa_` / `ga_`
prefixes, and a site overrides them with the same prefixes
(`ga_path_width = 10`); its sonic and gas diagnostic words have their own
`sa_diag_rule` / `ga_diag_rule`. The deployment keys (`north_offset`,
`wformat`, `wref`, `height`, `offset_*`, tube and flow) are the site's and
are never in the registry.

The three tables are rendered from the registry by
`python -m fluxit.instruments --write docs/CONFIG.md`;
`tests/test_instrument_registry.py` fails when they are stale.

<!-- instrument-registry-tables: rendered by `python -m fluxit.instruments`; do not edit by hand -->
| `model` | Instrument | Manufacturer | Status | Coordinate correction | Declare in metadata |
|---|---|---|---|---|---|
| `csat3` | CSAT3 | Campbell Scientific | described | north_offset -180° | — |
| `csat3a` | CSAT3A | Campbell Scientific | described | north_offset -180° | — |
| `csat3b` | CSAT3B | Campbell Scientific | described | north_offset -180° | — |
| `hs_50` | HS-50 | Gill | described | 30° UV rotation when `wref = axis` | — |
| `hs_100` | HS-100 | Gill | described | 30° UV rotation when `wref = axis` | — |
| `r2` | R2 | Gill | described | negate U; 30° UV rotation for every `wref` | — |
| `r3_50` | R3-50 | Gill | described | 30° UV rotation when `wref = axis` | — |
| `r3_100` | R3-100 | Gill | described | 30° UV rotation when `wref = axis` | — |
| `r3a_100` | R3A-100 | Gill | described | 30° UV rotation when `wref = axis` | — |
| `wm` | WindMaster | Gill | described | 30° UV rotation when `wref = axis` | — |
| `wmpro` | WindMaster Pro | Gill | described | 30° UV rotation when `wref = axis` | — |
| `usa1` | USA-1 Standard | METEK | incomplete | negate V | `path_length`, `hpath_length` |
| `usa1_fast` | USA-1 Fast | METEK | incomplete | negate V | `path_length`, `hpath_length` |
| `usonic3_mp` | uSonic-3 Multi-Path | METEK | described | north_offset +90° | — |
| `usonic3_classa` | uSonic-3 Class A | METEK | described | north_offset +90° | — |
| `usonic3_sci` | uSonic3 Scientific neo | METEK | incomplete | none | `path_length`, `hpath_length`, `response_time` |
| `usonic3_omni` | uSonic-3 Omni neo | METEK | incomplete | none | `path_length`, `hpath_length`, `response_time` |
| `81000` | 81000 | RM Young | incomplete | north_offset -90° | `hpath_length` |
| `81000v` | 81000V | RM Young | incomplete | north_offset -90° | `hpath_length` |
| `81000re` | 81000RE | RM Young | incomplete | north_offset -90° | `hpath_length` |
| `81000vre` | 81000VRE | RM Young | incomplete | north_offset -90° | `hpath_length` |
| `generic_sonic` | generic sonic anemometer |  | generic | none | everything: declare the specs in the metadata |

| `model` | Instrument | Manufacturer | Status | Path type | Declare in metadata |
|---|---|---|---|---|---|
| `li7200` | LI-7200 | LI-COR | described | closed | — |
| `li7200rs` | LI-7200RS | LI-COR | described | closed | — |
| `li7500` | LI-7500 | LI-COR | described | open | — |
| `li7500a` | LI-7500A | LI-COR | described | open | — |
| `li7500rs` | LI-7500RS | LI-COR | described | open | — |
| `li7500ds` | LI-7500DS | LI-COR | described | open | — |
| `li7000` | LI-7000 | LI-COR | described | closed | — |
| `li6262` | LI-6262 | LI-COR | described | closed | — |
| `li7700` | LI-7700 | LI-COR | described | open | — |
| `ec155` | EC155 | Campbell Scientific | described | closed | — |
| `ec150` | EC150 | Campbell Scientific | described | open | — |
| `tga100` | TGA100 | Campbell Scientific | described | closed | — |
| `tga100a` | TGA100 (A) | Campbell Scientific | described | closed | — |
| `tga200` | TGA200 | Campbell Scientific | described | closed | — |
| `tga200a` | TGA200 (A) | Campbell Scientific | described | closed | — |
| `tga300` | TGA300 | Campbell Scientific | described | closed | — |
| `fgga` | FGGA | Los Gatos Research | incomplete | closed | `path_length`, `path_width`, `response_time` |
| `fma1` | FMA1 | Los Gatos Research | incomplete | closed | `path_length`, `path_width`, `response_time` |
| `fma2` | FMA2 | Los Gatos Research | incomplete | closed | `path_length`, `path_width`, `response_time` |
| `dlt100` | DLT-100 | Los Gatos Research | incomplete | closed | `path_length`, `path_width` |
| `g2311f` | G2311-f | Picarro | incomplete | closed | `path_length`, `path_width`, `response_time` |
| `g1301f` | G1301-f | Picarro | incomplete | closed | `path_length`, `path_width`, `response_time` |
| `qcl` | QCL | Aerodyne | incomplete | closed | `path_length`, `path_width`, `response_time` |
| `ht8700` | HT8700 | Healthy Photon | incomplete | open | `path_width` |
| `ht8600` | HT8600 | Healthy Photon | incomplete | open | `path_length`, `path_width`, `response_time` |
| `ht8600p` | HT8600 (P) | Healthy Photon | incomplete | open | `path_length`, `path_width`, `response_time` |
| `ht8500` | HT8500 | Healthy Photon | incomplete | open | `path_width`, `response_time` |
| `mgagp` | MGA-GP | Miro | incomplete | closed | `path_length`, `path_width`, `response_time` |
| `generic_open_path` | generic open-path gas analyser |  | generic | open | everything: declare the specs in the metadata |
| `generic_closed_path` | generic closed-path gas analyser |  | generic | closed | everything: declare the specs in the metadata |

| `model` | Instrument | Manufacturer | Status | Coordinate correction | Path type | Declare in metadata |
|---|---|---|---|---|---|---|
| `irgason` | IRGASON | Campbell Scientific | described | north_offset -180° | open | — |
| `ec150` | EC150 | Campbell Scientific | described | north_offset -180° | open | — |
| `li720` | LI-720 | LI-COR | incomplete | none | open | `sa_path_length`, `sa_hpath_length`, `sa_response_time`, `ga_path_length`, `ga_path_width`, `ga_response_time` |
<!-- /instrument-registry-tables -->

The Gill and uSonic-3 figures reproduce EddyPro's table; no vendor sheet
could be read for them on 2026-09-16. The METEK USA-1 path lengths are marked
"to be verified" in EddyPro's own source and are therefore withheld: a USA-1
site declares them. The uSonic-3 Multi-Path and Class A offsets match EddyPro
7.0.9 and are documented by METEK: the CLASS-A MP manual (2018-08-14, section
2.5) puts the main mounting rod at "system north" and defines a right-handed
frame in which "a positive x-component points towards east", so the reported
u looks 90° clockwise of the arrow on the rod. The Scientific and Omni neo
heads carry nothing: the same manual flags the CLASS-A MP's right-handedness
as a characteristic to be regarded, and EddyPro handles METEK's non-MP heads
(USA-1) by negating v with no azimuth change, so a neo site declares its own
convention. See `docs/NEXT.md`.

The CSAT3A is the CSAT3 head on EC100 electronics, paired with the EC150 and
EC155 and built into the IRGASON; declare it as `csat3a` so its EC100 sonic
diagnostic word is screened. The EC150 appears as a gas analyser and as an
integrated system because it is deployed both ways (standalone head, or with
the CSAT3A on one EC100). The Campbell heads are incomplete because Campbell
publishes no optical path width and no time constant for them: the EC100
output filter is a selectable-bandwidth linear-phase low-pass, not a
first-order response, and the EC155's cell time constant is its residence
time at the site's flow. The LI-720 is undescribed pending its manual.

## [io]

- `raw_data_dir` (path, or several, required)
  Where the raw files are. One entry is one folder, walked recursively, as
  it always was. Several sources go one per line, as the INI's continuation
  lines, each a folder (walked recursively) or a single file:

  ```ini
  raw_data_dir = D:/site/2022
                 E:/archive/site/2021
                 F:/late/2022-03-14T120000_AIU-1464.ghg
  store_dir = D:/site.fluxit
  ```

  A line, not a separator, because a comma or a semicolon is a legal path
  character. The files read are those of one folder holding the union, and
  onboarding stays incremental across the set: adding a source reads its
  files and re-reads only the files already in the store whose resolved
  metadata changed. The store knows a file by its bare name, so two files
  that would be read under one name are an error naming both paths -- across
  sources and within one source's subfolders alike -- never one silently
  replacing the other; a name no file-name template reads may repeat. A
  relative entry resolves against the project INI's folder. With several
  entries `store_dir` must be set (below).
- `output_dir` (path, required)
  Output folder for the final CSV/Parquet and copied INI.
- `store_dir` (path, optional)
  Path to the `.fluxit` data store. When set, `fluxit run` onboards the
  raw files into it and processes from it, whatever the method. The
  onboarding is incremental: a file already in the store with the same
  content is skipped, so a run on an up-to-date store costs a hash pass
  and rebuilds nothing. When the raw files are LI-COR `.ghg` archives the
  store is used even if this is unset, at the default location
  `{raw_data_dir}.fluxit`, because an archive cannot be streamed. That
  default exists for one `raw_data_dir` entry only: with several, which of
  them would name the store is a guess that moves when the list is
  reordered, so an unset `store_dir` is an error. The message names the
  store a one-source run of the project used, `{first entry}.fluxit`, for
  a project that grew a second source and keeps its store.
  Processing straight from raw text files, without a store, remains and
  is on its way out.
- `onboard` (bool, optional)
  `false` stops `fluxit run` from onboarding; run `fluxit onboard`
  yourself. `true` is what happens anyway whenever a store is in play and
  is accepted for compatibility. `false` does not skip the reduction: a
  run needs one, so where the store has no reduction for the project's
  averaging period, or every slot of it is stale, `fluxit run` reduces it
  (and does not onboard). A reduction with only some stale slots is left as
  it is; run `fluxit reduce` to bring them up to date.
- `missing_values` (string, optional, default `-9999, -9999.0`; the textual tokens a
  logger writes for a missing number, `NaN`, `nan`, `NAN`, `INF`, `-INF`, are always
  sentinels on top of the configured list, and any other non-numeric token is set to
  NaN with a warning)
  Comma-separated tokens a raw text file uses for a missing value; each is
  read as NaN. Setting it replaces the whole default list. Read as files
  are onboarded: a file already in the store keeps what it was read with.

### Data store

When `io.store_dir` is configured, fluxit operates in phases:

1. **Onboard** (`fluxit onboard [ec|biomet]`): **formatting, and nothing
   else.** Reads raw files, applies VID naming, canonical units and
   calibrations, writes daily parquet files to the store, and materializes the
   metadata timeline. Each file is placed in time and read with the metadata
   of its own slot — UTC offset, timestamp convention and start/end
   reference, file-name template, profile, VIDs — and that metadata is
   written beside it, one row per slot of `metadata_timeline.parquet`. It
   does not despike, rotate, detrend or summarize: what it writes is the raw
   data in a standard shape. Naming no stream onboards every stream; an
   unknown one is an error.
2. **Reduce** (`fluxit reduce`): computes the processing-independent reduction
   of the onboarded data — per-slot summary statistics, 100-bin spectra and
   cospectra, correlations, structural QC, RH estimation — and writes them to
   `<store>/ec/reduction/<slot seconds>/`, the project's `[time]
   slot_minutes` in seconds: the store keeps one reduction per averaging
   period, and a project reads and reduces only its own (a store reduced
   before this layout is reduced again). Reads slots back from the store, not from raw
   files. Every *method* it uses is **hardcoded** (`fluxit/reduce.py`), so
   the products are a canonical reference that does not drift with the
   user's `[raw]` settings; those apply to `process` only. The gas set and
   its bounds are not hardcoded — they come from `species.ini`, which is
   why that file is part of the reduction fingerprint.
   After the reduction, `reduce` makes the station's **default
   assessments**, each its own step named so in the log (fluxit-164):
   - *Default time-lag assessment*: the time-lag assessment at its default
     settings, fitted to the reduction's lags (a sorbing gas's first
     looks) of the half-hours whose flux clears the gas's minimum, a thin
     RH class pooled into the nearest resolved drier one (recipe 37),
     kept as `<store>/ec/assessment/<seconds>/default/timelag_assessment.json`;
     the slots whose sorbing-gas lag its windows move are reduced from the
     store in them (progress line `Progress: default time-lag assessment
     reduced K / N slots`). Rewritten only when the fit changes.
   - *Default planar fit* and *default spectral assessment*: each fitted
     from the stored reduction at its defaults and kept beside it under
     `default`, when the reduction changed or the station has none yet. A
     fit that cannot be made (too few slots) logs a warning `Default <kind>:
     not made: <reason>`, and the reduction stands without it. A fit made
     but holding nothing a run can use is kept and said in a warning of its
     own (fluxit-192): `Default planar fit: saved with no plane: <why>;
     saved as the station's default (<path>) (<t> s).` when no period has a
     plane, `Default spectral assessment: saved with no transfer function:
     <gas>: <why>; ...; saved as the station's default (<path>) (<t> s).`
     when no gas has one. A default that holds its fit logs `Default <kind>:
     fitted with the default settings; saved as the station's default
     (<path>) (<t> s).`
     The default spectral assessment is cospectral (`tf_source = csa`,
     fluxit-189): the reduction stores every gas's cospectrum at the lag
     the default time-lag assessment gives it (fluxit-182), so the fit
     reads them as stored and turns none. Its record names the source, its
     `config` the time-lag setup it holds under (the default time-lag
     assessment's content with it), and its `notes` say that none was
     turned. A run under the default time-lag setup uses it as it is; when
     the default time-lag assessment changes under it and the reduction
     does not, the next reduce fits it again (`Default spectral assessment:
     refitted, since ...`).
   A station that has been reduced therefore opens with one `default`
   version of each assessment; versions made with other settings are fitted
   from the stored reduction and never reduce again.
3. **Assess** (`fluxit assess spectral-attenuations`): runs the spectral
   assessment batch step (ensemble accumulation, TF fitting, Ibrom model).
   Reads the reduction over the project's averaging period and writes the
   station's `<store>/ec/assessment/<seconds>/<name>/spectral_assessment.json`
   under `--name`, else the name the project gives the kind, else `default`
   (an assessment belongs to the station, several named ones per period,
   DESIGN.md D23). Only needed when
   `correct_spectral_attenuations = in_situ`. Can be re-run independently to
   iterate on fit parameters without re-onboarding or reprocessing.
4. **Process** (`fluxit process`): reads from the store, slices into flux
   windows, runs the pipeline. No re-parsing of raw files.
5. **Run** (`fluxit run`): onboards what is new or changed (nothing, for
   an identical store), reduces the stale slots, and assesses what the
   methods need (in_situ, the planar fit, time lag optimisation) when the
   store holds no assessment, or one computed with other settings than the
   run's; then processes. A reduction that changed does not by itself
   recompute an assessment: `fluxit assess` does.
   Default command. Only `assess` takes a sub-command
   (`spectral-attenuations`, `planar-fit`, `timelag`); only `onboard`
   takes a stream.

Past onboarding the store is the only source. `reduce`, `assess` and
`process` read each slot's metadata from `ec/metadata_timeline.parquet` and
its biomet from `biomet/data/`, never from the metadata pair or a biomet CSV
(`slot_metadata.SlotMetadata`). A record-wide assessment — the spectral
assessment's columns, the planar fit's sonic, the time-lag windows' open
paths — follows the metadata state that covers most slots, and warns when
another period would choose differently. An edit to the pair reaches the
fluxes through onboarding: `run` re-onboards the slots whose resolved metadata
changed, while `process` alone reads the store as it is.

The store is a self-contained `.fluxit` folder, one subtree per data stream so
that a stream gains a capability without the layout changing:
```
site.fluxit/
├── manifest.json                     # version, source files + hashes, schema,
│                                     # slot index, reduction state
├── ec/
│   ├── data/                         # daily parquets, one row group per slot
│   │   └── YYYY-MM-DD.parquet
│   ├── metadata_timeline.parquet     # one row per slot: all resolved metadata,
│   │                                 # what reduce, assess and process read
│   ├── reduction/<seconds>/          # processing-independent per-slot products,
│   │   ├── summary.parquet           # one reduction per averaging period
│   │   ├── spectra/YYYY-MM.parquet
│   │   └── correlations/YYYY-MM.parquet  # ACFs, autocovariances, white noise; CCFs before the time-lag shift
│   ├── assessment/<seconds>/         # the station's assessments per period
│   │   └── <name>/                   # one named assessment (DESIGN.md D23):
│   │       ├── assessment.json               # name, and per kind made/settings/reduction
│   │       ├── spectral_assessment.json      # in_situ, with
│   │       ├── ensemble_spectra.parquet
│   │       ├── planar_fit_assessment.json
│   │       ├── timelag_assessment.json
│   │       └── changes_assessment.json
│   └── provenance/                   # copies of the metadata inputs
└── biomet/
    ├── data/                         # monthly parquets, native cadence
    │   └── YYYY-MM.parquet
    ├── metadata_timeline.parquet     # not written yet — biomet has no
    │                                 # metadata stream of its own today
    └── provenance/                   # ditto
```

`reduction/` was called `diagnostics/`, which collided with the instrument
error flags that "diagnostic" means everywhere else in this codebase
(`diag_rule`, `filter_diagnostic_flags`, the `diagnostic` variable class). It
holds none of those.

### Incremental updates

Re-running `onboard` and `reduce` does only the work that is actually stale.

A raw file is re-onboarded when its content hash changed — or when the
**resolved metadata** for its slot changed, even though the file did not. That
second case matters: the store does not hold raw files, it holds raw files
interpreted through the metadata, so editing a source unit changes what should
be stored while leaving every file byte-identical. Invalidation is decided by
diffing the resolved metadata timeline row by row, not by hashing the metadata
INI, so a change dated mid-record invalidates the slots after it and leaves the
earlier ones alone.

A slot is re-reduced when its source hash, its resolved metadata, the
store's biomet source hashes, the parsed `species.ini` registry, or
`REDUCTION_RECIPE_VERSION` (in `fluxit/reduce.py`, bumped whenever the
reduction pipeline changes) differs from what the manifest records. The
project's `[biomet]` choices are not among them (fluxit-120): wherever the
store holds biomet, the reduction overlays it and takes a biomet TA, PA or
RH by a fixed rule — the biomet value where it passes the light cleaning
(physical bounds, the day tests at their default thresholds, the RH slot
screen), else the EC estimate — and records the RH's source per slot
(`rh_source`, `rh_biomet_rejected`, `rh_ec_pa_source`), and the dry-air
molar density thermodynamics forms from the same air with its inputs'
sources (`dry_air_molar_density` in mol m-3, `dry_air_pa_source`,
`dry_air_ta_source`, `dry_air_h2o_source`; DESIGN.md D35). `biomet.enabled`,
`use_for_td(.*)`, `[biomet.thermodynamics]` and the `rh_day_*` thresholds
are `process` choices: changing one never re-reduces the store, and the RH
the H2O spectral classes sort on is the same whatever they say. The
reduction products are merged, not replaced, so re-reducing three slots out of
two hundred leaves the other 197 exactly as they were.

Invalidation is deliberately conservative: any resolved-metadata difference
re-reads and re-reduces the slot, including keys that phase does not consume.
Deciding per key would mean guessing which keys matter, and a wrong guess is
silent.

**Onboarding recipe.** The manifest records the recipe a store was onboarded
with. When onboarding would place or read an unchanged file differently —
recipe 1 places and reads each file by the metadata of its own slot, not the
base state's — a store from before holds slots at the old times, which
re-onboarding cannot reach. `reduce`, `assess` and `process` refuse such a
store. `onboard` (and `run`) empties it and rebuilds it from the raw files
when its metadata changes over the record; with a single metadata state both
recipes give the same store, and it is only stamped.

## [onboarding]

### The reduction's configuration

`fluxit reduce` does not read the project's `[raw]` section. Its steps run
under a recipe fixed in code — `fluxit.recipe.REDUCTION_RECIPE`: every
method and every parameter the reduction's steps read, with an explicit
value — and the view they see raises on any key the recipe does not pin, so
no project setting reaches the reduction by omission (DESIGN.md, D3). The
project keys that do cross are an allow-list, `REDUCTION_ALLOW`: the `[io]`,
`[metadata]` and `[runtime]` sections, `time.slot_minutes`, the
`spectral.*` keys below, the `[biomet]` section's sources (how they are
used is pinned by the recipe, fluxit-120), `units.definitions_file`,
`raw.sample_hz`, the drift correction's ambient-temperature check
(`onboarding.air_temperature_tolerance`,
`flux_computation.air_temperature_sonic_fallback`) and the white-noise
fit's form (`onboarding.noise_fit`). The drift correction's
anchors and interpolation do not cross: they are station metadata
(`[calibration.<handle>] drift_*`, fluxit-121), read from the slot's
metadata; the method there is the reduction's own, `offset`. Of these, the ones that
change a product are part of every slot's fingerprint when off their
default. The recipe's content is hashed into the fingerprint too: a changed
pin re-reduces the store.

The reduction despikes and bounds the samples as a project that sets
nothing does: `vickers97` with its defaults below (a window of a sixth of
`time.slot_minutes`, `lim_default` 5, `lim_step` 0.1, `max_pass` 10), and
the default physical bounds (U, V ±50 m s-1, W ±10 m s-1, T_SONIC
200-350 K, the ambient and cell columns' table, the gases' `species.ini`
bounds). The recipe reads these from the drivers' own defaults, so they
cannot drift apart. Since recipe 43 (fluxit-196, 2026-11-21); until then the
reduction despiked with `mauder13` (z 7, 10 passes) and bounded U, V ±30,
W ±5 and T_SONIC 233.15-323.15 K, so its spectra, cospectra, first looks and
default assessments came from other samples than a default run's
covariances (DESIGN.md D3). A project's own despiking and bounds still
apply to `process` only.

Read at onboarding and by the reduction. `start_date` / `end_date` are read
at onboarding only and are part of no fingerprint. The four `spectral.*`
keys fix the representation of every stored spectrum and cospectrum, so they
are part of every slot's reduction fingerprint (DESIGN.md, D1): changing one
marks the whole store stale, the next `reduce` (or `run`) re-reduces every
slot, and the spectral assessment, which records the reduction it was fitted
on, is recomputed by the next `run` (D2). A store reduced under the defaults
keeps its fingerprints. `fluxit assess spectral-attenuations` refuses a store
whose reduction was computed under other settings than the project's, and a
spectra table whose rows carry different bin counts (a re-reduction that did
not complete), until `reduce` has run.

- `start_date` / `end_date` (string, optional)
  Read before `project.start_date` / `project.end_date`, and at onboarding
  only: which files are onboarded, EC files and the biomet archives of
  `[biomet] format = ghg` alike (see `[project]`). Same format, local
  standard time.
- The reduction's spectra are no project setting: Welch segments, a Hann
  window, 100 bins, no power-of-two truncation for every project
  (`reduce.SPECTRAL_REPRESENTATION`; DESIGN.md D1, fluxit-111). The four keys
  `spectral.n_bins`, `spectral.nperseg_mode`, `spectral.window` and
  `spectral.power_of_two` were removed and are ignored.
- `air_temperature_tolerance` (float, K, default 5)
  Read twice. By `process`, slot by slot: thermodynamics takes the
  humidity-corrected sonic temperature in a slot whose air temperature is
  further than this from it (`[flux_computation]
  air_temperature_sonic_fallback`, on by default), so it changes numbers
  there; the drift correction makes the same check on its ambient TA
  (`[flux_computation] air_temperature_sonic_fallback`). By `reduce`, after
  the reduction, and part of no fingerprint unless the drift correction is
  on (its mean shift reads it): otherwise it decides a note, never a
  product. Every `reduce` compares each
  reduced slot's mean air temperature from the EC system (`TA`, `T_AIR`,
  `AIR_TEMPERATURE`, the column thermodynamics prefers to the sonic's) with
  the air temperature the slot's sonic temperature gives once corrected for
  humidity (`T_s / (1 + 0.51 q)`, as thermodynamics corrects it). When the
  median absolute difference over the store's reduced slots exceeds this
  tolerance, the store manifest's `reduce_notes` carries one
  `air-temperature-implausible` warning for that column
  (`fluxit.plausibility`, values in `fluxit.notes.NOTE_VALUES`). The biomet
  TA thermodynamics takes before both (`[biomet] use_for_td`,
  `[biomet.thermodynamics] TA`; the summary's `bm_<variable>`, kelvin) is
  compared the same way, slot by slot as thermodynamics picks it, one note
  per biomet variable with the subject `biomet.vid.<variable>`. A slot
  without a humidity mean is not compared. The sonic-derived air
  temperature is normally within 1-2 K of a working probe; a dead one at
  San Joaquin was 40 K off. A value that is not a positive number reads as
  the default.
- `noise_fit` (string, `linear` | `two_thirds`, default `linear`)
  Read by `reduce`. The form the reduction fits to each half-hour's
  autocovariance at lags 1-5 samples to find the instrument's white noise
  (`fluxit.lenschow_noise`; DESIGN.md *Instrument white noise*, D40):
  `linear`, a straight line R0 - C tau, or `two_thirds`, R0 - C tau^(2/3).
  It changes the `NOISE_*` keys in `correlations/` only (each half-hour
  keeps the form it was fitted with, `NOISE_FORM_<col>`); no assessment
  and no flux reads them. Part of every slot's fingerprint when it is not
  `linear`, so changing it re-reduces the store. Case and surrounding
  spaces are ignored; any other word stops `reduce` before it starts.

## [biomet]

Ancillary ("biomet") data. Onboarded into the store by
[`src/fluxit/onboard_biomet.py`](../src/fluxit/onboard_biomet.py) and read back
per slot at flux runtime by
[`src/fluxit/biomet.py`](../src/fluxit/biomet.py).

`fluxit onboard biomet` (or `fluxit onboard`, which does every stream) writes
the records to `<store>/biomet/data/YYYY-MM.parquet` **at their native
cadence**, with timestamps as UTC epoch seconds and values in canonical SI.
Aggregation to flux slots is *not* done at onboarding — it depends on
`time.slot_minutes`, a processing setting — so the same store serves any slot
length. Where a store holds biomet it is the source; without a store, the
source CSV is read directly, exactly as before.

Re-onboarding rebuilds the whole biomet stream whenever any source file has
changed, or the metadata its records are placed and converted with — each
metadata state's `Site.utc_offset` and `[biomet.vid.*]` source units (biomet
is small, and a month can hold records from several files); when nothing has
changed, nothing is written. Source files are hashed in the manifest, **not**
copied into `provenance/`.

Each record is put on UTC with the `Site.utc_offset` in force at its own time
and converted with the source units of that time's metadata: a whole-period
table record by record, an archive's biomet with the metadata of the EC slot
the archive holds.

**Four input formats are accepted**, selected by `format`:

- `format = icos_l2` (default) — the ICOS ETC L2 Meteo CSV. A file without
  `TIMESTAMP_START` / `TIMESTAMP_END` columns is rejected with a
  `ValueError`. Single-row header, no units row; both timestamps
  `yyyymmddHHMM` in local standard time (no DST); `-9999` missing sentinel;
  replicates as a flat `_<n>` suffix with `_<n>_SD` / `_<n>_N` companions.
  Source units come from the metadata pair's `[biomet.vid.*]` sections when
  declared, else from the ICOS naming convention (zero-config).
- `format = ghg` — the biomet embedded in LI-COR `.ghg` archives
  (`*-biomet.data` members; `data_dir` defaults its glob to `*.ghg`). Rows
  at the logger's native cadence, DATE + TIME in local standard time; a row
  stamped `t` covers `[t, t+cadence)` with the cadence inferred from the
  median row spacing. The columns' names and units are the archive's
  `*-biomet.metadata` (`biomet_N_id`, else `biomet_N_variable`, and
  `biomet_N_unit_in`, field N of a record); the DATAH `NAME(unit)` header
  speaks only where there is no `-biomet.metadata` or it leaves a column
  out (LI-COR's record checksum `CHK`, the last field, is in no
  `-biomet.metadata`). `NAME_1_1_1`-style position-1 sensors map to the bare
  ICOS primaries (`TA_1_1_1` → `TA`). Source units resolve pair-first
  (`[biomet.vid.*]`, user-overridable), then that declaration, then the
  ICOS convention.
- `format = campbell` — a Campbell Scientific summary table: TOA5 (text)
  or TOB1 (binary), or the Biomet table of an EasyFlux DL bundle (`.tar`),
  told apart by content (`data_dir` defaults its glob to `*.dat` and
  `*.tar`; a bundle without a Biomet table is skipped). The header names
  every column and gives its unit; a record ends
  at its stamp and lasts the median spacing of the stamps. The `_1_1_1`
  sensor is the bare primary (`TA_1_1_1` → `TA`), unless the table has the
  bare column too, which then keeps the name. Units resolve pair-first, then
  the header's (`deg C`, `%`, `W m-2`, `m s-1`, ...), then the ICOS
  convention; a header unit FluxIT does not read, on a column that is
  converted, stops onboarding with the `[biomet.vid.<name>] source_units`
  that fixes it. `NAN` and `-9999` are missing. A time series (records less
  than a second apart), a table of one record and a TOB3 are left out with
  the reason. Read through the store only: a run without `io.store_dir`
  refuses it. See [docs/design/biomet-tables.md](design/biomet-tables.md).
- `format = csv` — a plain delimited file read by the layout these keys
  declare (an incomplete layout is refused, naming every key missing,
  before any file is read):
  - `timestamp_start_column` and/or `timestamp_end_column` — the column
    whose stamps mark each record's start, or its end; several columns are
    joined with a space (`DATE, TIME`). With both, each record runs from
    one to the other; with one, a record lasts the median spacing of the
    stamps. No edge is assumed: the key says which it is.
  - `timestamp_format` — the stamps' strftime format (`%Y%m%d%H%M`).
  - `columns` — the variables: `<name> = <column> [<unit>], ...`, the name
    in the store, the column it is read from and its unit. `= <column>`
    may be left out when the column has the name; `[<unit>]` when the
    metadata's `[biomet.vid.<name>]` or the ICOS convention for the name
    gives it. Units resolve pair-first, then the layout's, then the ICOS
    convention, as for a Campbell table. The metadata check refuses a
    `[<unit>]` that does not convert to the variable's unit, under every
    metadata state, before anything is onboarded (`biomet-units-invalid`
    on `biomet.columns`). Distinct positions/replicates
    (`TS_2`, `TS_1_2_1`) are kept independently; statistic/count companions
    remain excluded. No positioned channel is merged or promoted to a primary.
  - `separator` (`comma` default, `tab`, `semicolon`, `space` or the
    character), `skip_rows` (lines after the header that are not data,
    such as a units row; default 0), `na_values` (default `-9999`; a
    list replaces it).

  Rows whose stamp does not read are left out, with one warning per file.
  The layout is part of what the stream was onboarded with: changing it
  re-reads the files. Read through the store only, like `campbell`.

Anything else must be converted first — `python -m fluxit.ep2fluxit
--biomet-data <EP biomet CSV>` writes a conforming `meteo_<id>_L2.csv` from
either biomet table EddyPro has: the input file it ingests (`TIMESTAMP_1`
then the variables, a units row under the names) or the biomet file it
writes beside its output (`eddypro_<site>_biomet_<run>_adv.csv`: `date`,
`time`, `DOY`, units in square brackets). The units row is read and each
column converted to the unit the reader assumes for its name (K → degC,
Pa → kPa, m → mm for precipitation, m → cm for snow depth); the conversion
report names every conversion and every column it left as it was. The
shipped example is the e2e snapshot `tests/e2e/configs/bedor_biomet`
(FluxIT-only; `tests/e2e/e2e_check_biomet.py` checks its output), built
that way from BE-Dor's EddyPro biomet file
(`evidence/2026-10-19-python-matrix-and-biomet-e2e.md`).

Distinct measured positions/replicates (`TA_1`, `TS_1_2_1`) are retained at
native cadence and remain separate in runtime biomet summaries. The flux
equations still select their named primary inputs; no positioned sensor is
automatically promoted or averaged into a primary. `_SD` / `_N` companions
are excluded from the measurement stream.

- `enabled` (bool, optional)
  When unset, biomet auto-enables if a data file is configured and exists. An
  explicit `false` is final and wins over an existing file.
- `data_file` (path) / `data_path` (path)
  One ICOS L2 Meteo CSV, resolved relative to the project INI. `data_file` is
  checked first; the two are otherwise interchangeable.
- `data_files` (string, optional)
  A comma-separated list of paths and/or glob patterns, e.g.
  `data_files = meteo_2023.csv, meteo_2024.csv` or `data_files = meteo_*.csv`.
- `retain_removed_sources` (bool, default `false`)
  With a store, keep onboarded records whose source is no longer configured,
  including archives outside a newly narrowed onboarding period. Existing
  records from sources still configured are replaced when their bytes or
  resolved metadata/layout change. Re-adding a retained source checks both
  its hash and the metadata/layout it was read under. With `false`, rebuilding
  biomet replaces the stream with the configured sources, removing months
  that no longer have records. This changes store retention, not the readers,
  unit conversion, overlap rules or native cadence.
- `data_dir` (paths, optional) + `glob_pattern` (string, default the
  format's: `*.ghg`, `*.dat` and `*.tar` for `campbell`, else `*.csv`)
  A set of sources, one per line as `[io] raw_data_dir` takes them (the
  INI's continuation lines): each a folder, walked through its subfolders
  for every matching file, or a file, read when it matches. The GHG
  biomet of archives spread over several raw sources is read by listing
  the same sources here. A source that does not exist is an error naming
  it. A one-line `data_dir` reads its folder as it always did, and now its
  subfolders too.
- `format` (string, default `icos_l2`)
  The source format. `icos_l2` (default), `ghg` (the `-biomet.data`
  members embedded in .ghg archives, pair-first units), `campbell`
  (TOA5/TOB1 summary tables, an EasyFlux DL bundle's Biomet table) and
  `csv` (a plain CSV by its declared layout) are implemented; anything
  else is refused rather than guessed at. Multiple *files* are supported; multiple
  *formats* within one project are not.

All three selectors combine, and the result is deduplicated and **sorted by
filename**. A biomet file is known by its bare name, so two distinct files of
one name among them are refused, naming both (`SourceCollisionError`, as
among the raw sources); a file reached twice (listed and inside a listed
folder) is read once. Where records from two files cover the same interval,
the later file in that order wins — a site republishing a period is
correcting it — and both filenames are named in a warning, so an overlap is
never silent.
- `use_for_td` (bool, default `true`)
  Whether biomet may supply the thermodynamic inputs.
- `use_for_td.TA` / `use_for_td.PA` / `use_for_td.RH` (bool, optional)
  Per-variable override of the above. Resolution order is per-variable, then
  global, then `true`.
- `thermodynamics.TA` / `thermodynamics.PA` / `thermodynamics.RH` (string, optional)
  Pin which biomet column supplies a thermodynamic input when several sensors
  exist, e.g. `biomet.thermodynamics.TA = TA_1_1_1`. Without it the bare name is
  used, else the first `<VAR>_*` match in sorted order.
- `rh_day_check` (bool, default `true`)
  Judge each biomet RH (`RH`, `RH_*`) per local standard-time day against the
  EC analyser's humidity, from the reduction summary (task 090). The analyser's
  RH is its H2O mole fraction times the pressure thermodynamics takes (its own
  chain, `thermodynamics.slot_pressure`, with `biomet.use_for_td` and
  `[biomet.thermodynamics] PA`; task 101), over
  `es` at the air temperature (a biomet TA, else the EC system's, else the
  humidity-corrected sonic), and the biomet RH's vapour pressure is taken at
  the same temperature. A day is judged only where it has
  `rh_day_min_hours` of slots with both humidities and the analyser is physical
  (RH at or below `rh_day_physical_rh` in at least `rh_day_physical_share` of
  its slots). It **fails** when the biomet RH is **far** (the day's median
  `e_biomet / e_analyser` outside `rh_day_ratio_min`-`rh_day_ratio_max`; an RH
  given as a fraction does this) or **flat** (its range under
  `rh_day_flat_range` points while the analyser's is over
  `rh_day_analyser_range` points at a median under `rh_day_analyser_median_max`
  %). A sensor stuck high is not judged: it looks like a real humid day. On a
  failed day thermodynamics and the classing RH (the summary's `rh`, the time
  lag's and the spectral correction's RH) take the humidity a missing biomet RH
  takes; the biomet output columns keep the measured values. The reduction
  names each failed day in a `biomet-rh-implausible` note; `process` logs it.
  The reduction always runs the test at the defaults below (fluxit-120):
  `rh_day_check` and the thresholds change what `process` does, never the
  reduction, and changing them does not re-reduce the store.

  | key | default |
  |---|---|
  | `rh_day_flat_range` | 1 (points) |
  | `rh_day_analyser_range` | 15 (points) |
  | `rh_day_analyser_median_max` | 90 (%) |
  | `rh_day_ratio_min` / `rh_day_ratio_max` | 0.5 / 2 |
  | `rh_day_physical_rh` | 105 (%) |
  | `rh_day_physical_share` | 0.9 |
  | `rh_day_min_hours` | 12 (hours) |

  Each is its default where absent or not a positive number. The thresholds
  are fluxit-086's survey of 384 working days (median `e_b/e_a` 0.89-1.16).

**Only `TA`, `PA` and `RH` are consumed by the flux computation**, through the
precedence chains in `thermodynamics.py` (biomet -> EC statistics -> fallback).
Every biomet column's per-slot mean is an output column, under its FLUXNET
name (a GHG archive's SmartFlux labels are translated: `SWIN` -> `SW_IN`,
`RN` -> `NETRAD`, `SHF` -> `G`, `P_RAIN` -> `P`, ...; `biomet.FLUXNET_BIOMET_NAMES`).
A GHG or Campbell sensor at a position other than `_1_1_1` keeps its position
(`SWIN_1_1_2`), unless it is its variable's only positioned sensor and no
primary claims the name: then it takes the FLUXNET name (`SWIN_1_1_2` ->
`SW_IN`, a radiometer wired at `_1_1_2`).
Where the EC system measures the same quantity, the biomet station's value
takes the FLUXNET name for `TA`, `PA` and `RH` and the EC system's own is
`TA_EC`, `PA_EC`, `RH_EC`; the sonic keeps `WS` and `WD` and a biomet
anemometer is `WS_BIOMET`, `WD_BIOMET`; a suffixed column exists only where
the EC output has the bare name. The `_USED` columns say which
values the fluxes took. A biomet value that is missing or NaN for a slot is
treated as absent, so a sensor outage falls through to the EC-derived value
for that slot alone rather than poisoning it.

Per-slot aggregation is by semantic class, not by name (see
`variables_taxonomy.CLASS_AGGREGATION`): `sum` for precipitation and snowfall
(weighted by overlap fraction of each record), `angular_mean` for wind direction
(duration-weighted sin/cos averaging), and duration-weighted `mean` for
everything else, including state variables such as snow depth.

There is **no cleanup stage**: no range checks, no spike removal, no gap policy,
no derived variables, no replicate collapse. Unit harmonisation (from the
built-in `ICOS_L2_SOURCE_UNITS` table to canonical SI) is the only
transformation applied, and it is skipped entirely when `units.enabled` is not
`true`.

`fluxit onboard biomet` exists and is described above. The `process biomet` /
`aggregate biomet` subcommands described in
[docs/design/biomet-onboarding.md](docs/design/biomet-onboarding.md) **do not exist**; the cleanup and
derived-variable stages in that document remain a design, not a description of
current behaviour.

## [time]

- `slot_minutes` (int, default 30)
  The **slot**: the flux averaging period, in minutes. A processing choice,
  read by `reduce`, `assess` and `process`: any multiple of 5 that divides
  1440 (5, 10, 15, 20, 30, 60, 120, …), whatever the raw files last. The
  store holds the high-frequency data in 5-minute chunks and a slot is a read
  of whole chunks, so changing it needs no re-onboarding; it does re-reduce
  the store, since every reduction product is per slot, and the assessments
  are refitted. Anything else is refused. Without a store (raw files streamed)
  a flux is computed per file, and the slot must be the file duration.
  [`design/store-chunks.md`](design/store-chunks.md).

  **It is not the duration of the raw files.** That is acquisition metadata:
  `[Site] file_duration`, in minutes, in the metadata file (30 when
  undeclared, with a warning; `ep2fluxit` and the GHG scrape declare it from
  the `.metadata`'s `[Timing] file_duration`). It turns a file name that stamps the END of a
  file into its start, it is what a file's row count is checked against, and
  it is the boundary a file's samples are never laid past in the store.
- `window_minutes` — **removed (2026-09-21).** It promised a flux averaging
  period other than the raw files' and never delivered one
  (`evidence/2026-09-21-flux-window-support.md`);
  `slot_minutes` is that choice now. A project that still sets it is refused,
  whatever the value.
- `input_timezone` (string, deprecated, **no default**)
  Timezone name used to interpret timestamps extracted from filenames.
  Legacy: the offset is taken from `[Site] utc_offset`, else inferred
  from `Site.latitude`/`Site.longitude`; with neither, the run errors
  rather than assuming one. Setting this key warns. The default was
  removed deliberately in b95b577 — a wrong timezone silently shifts
  every slot.

## [runtime]

- `num_workers` (int, default cpu_count - 1)
  Process pool size. Values are automatically capped to the current machine
  limit (`os.cpu_count()`, and `<= 61` on Windows). Onboarding and the
  reduction use it too, with the same cap, and 4 when it is unset.
- `retries` (int, default 3)
  Attempts per slot: a slot that fails is tried again until it has had this
  many (3 means up to two retries; 1, none).

## [output]

- `dynamic_filename_pattern` (string, default `fluxit__${id}__output.csv`)
  Supports `${id}` and `${now}`. `${now:FORMAT}` uses Python `strftime`.
  Default `FORMAT` is `%Y%m%dT%H%M%SZ`.
  Output format is inferred from the filename extension.
- `taps` (string, optional)
  Comma-separated list of hook points to dump intermediate Feather files at.
  See [Hook points](#hook-points) for the full list. `after_statistics` is
  **not** tappable — the other fourteen are.
- `tap_sample_rate` (int, optional, default 1)
  Only dump every Nth slot for tapped steps. Alias: `output.tap.sample_rate`.
- `intermediate.dir` (path, default `./out/intermediate`)
  Root folder for intermediate dumps.
- `intermediate.compression` (string, default `zstd`)
  Feather compression: `zstd`, `lz4`, or `uncompressed`.
- `intermediate.sidecar_json` (bool, default true)
  Write a JSON sidecar with metadata for each tap.
- `intermediate.keep_only_original_columns` (bool, default false)
  Keep only the original raw columns in taps (no derived columns). Only a
  run that reads raw files knows them; a run from the store writes every
  column.
- `err_label` (string, optional)
  The missing-value label written to the output. Default `-9999` under the
  `FLUXNET` output profile, `NaN` under any other.
- `primary_h2o_gas_analyzer` (string, optional)
  The handle of the gas analyser taken as the primary source of H2O.
  Default: the closed-path analyser with H2O, else the first with H2O; a
  handle not among the analysers with H2O warns and falls back to that.
  Thermodynamics takes its water from it, the humidity correction of H takes
  its water-vapour flux, and so does the WPL dilution term of a gas whose own
  analyser measures no water (`<FLUX>_WPL_H2O_SOURCE`,
  `H_HUMCORR_H2O_SOURCE` name the one taken).

The extra columns. A run puts keys in a half hour's result that the output's
schema does not carry; `fluxit.extra_metrics` lists them, and every one is
written, under every output profile, whenever the run has it -- whenever a
written half hour carries a value for it (fluxit-226). Nothing chooses among
them: `output.extra_metrics`, which once did, is no longer read and a project
that still sets it gets the "set but not read" warning. The writer appends
them after the schema's columns when it closes (a key a later half hour first
carries, a storage term or a diagnostic count, cannot be in the header the
first row is written under), in the table's order below and by name within a
row of it, so the file has them only once the run has ended. A key is a
template: `<VARIABLE>` a column's variable (`PA`), `<NAME>` that or an
instrument's handle, `<GAS>` a gas (`CO2`), `<COLUMN>` a column's internal
name (`CO2_MIXING_RATIO`), `<TERM>` a storage term, `<FLUX>` a flux (`FC`,
`H`). "Other profiles" below is SI or Human: under FLUXNET those keys are
schema columns already. The steps' bookkeeping (`md_to_mf_converted`,
`mf_to_mr_converted`, `md_closed_path_unconverted`, `drift_correction`,
`drift_correction_skipped`: lists of the columns a step touched) is not
written.

| Key | What it is | Unit | When |
|---|---|---|---|
| `<NAME>_DIAG_NREX` | records an instrument's diagnostic flag marked bad, per instrument and per column | count | a declared `diag_rule` screens the instrument (0 in a half hour it flags nothing) |
| `<VARIABLE>_ABSLIM_NREX` | samples outside the plausibility bounds (ambient and cell columns) | count | thresholds on |
| `<VARIABLE>_NUM_SPIKES`, `<VARIABLE>_SPIKE_NREX` | spike events found, spike samples replaced (ambient columns) | count | `vickers97` / `mauder13` (events), any despiker (samples) |
| `physical_threshold_filtered_cell`, `_total` | values set to NaN by the cell pass, by the whole screen | count | thresholds on |
| `<VARIABLE>_MEDIAN` | slot median of an auxiliary column (T_CELL, PRESS_CELL ...) | the column's internal unit | an auxiliary column is logged |
| `RHO_DRY`, `RHO_WET` | molar density of dry, of moist air | mol m-3 | TA and PA known; RHO_DRY also the vapour pressure, or the dry-air assumption |
| `north_offset_effective` | north_offset plus the model's registry adjustment | deg | always |
| `H_UNCORR`, `F<GAS>_UNCORR` | fluxes before the spectral, humidity and WPL corrections | as the flux | other profiles |
| `SH`, `SLE`, `SET`, `S<GAS>`, `<TERM>_SINGLE`, `<TERM>_SOURCE` | single-point storage terms and their source | W m-2, mm h-1, as the gas flux, text | the half hour and the one before it computed a flux; other profiles |
| `rand_uncer.cov.<FLUX>`, `.its.<FLUX>`, `.form.<FLUX>` | random uncertainty of the covariance, its integral scale, the gas form | m s-1 times the scalar's unit, s, text | `random_uncertainty` on, other profiles |
| `DETREND_SLOPE_<COLUMN>`, `DETREND_TIME_CONSTANT_<COLUMN>`, `DETREND_ALS_LAM_<COLUMN>`, `DETREND_ALS_P_<COLUMN>` | the detrending's parameters | the column's internal unit per sample (U m s-1, T_SONIC K, a gas mol mol-1 or mol m-3), s, dimensionless; under every profile | `detrend_raw_data` = linear, running_mean / running_median, als |
| `ROUGHNESS_LENGTH`, `BADM_INST_SA_GILL_ALIGN`, `BADM_INST_GA_CP_TUBE_{LENGTH,IN_DIAM,FLOW_RATE}_GA_<GAS>` | metadata echoes | m, text, cm / mm / L min-1 | FLUXNET, where the base metadata does not declare them |

Resuming. The writer keeps a checkpoint beside the output,
`<output>.ckpt.json`, with the last slot written, and the engine never
removes it: a run whose output path has one resumes and appends to the
existing file (a parquet output is read and written again with the new
rows after it). The file, not the checkpoint, says where: the run goes on
after the last whole row the output holds, drops a row a killed process
cut short, and never writes a half hour twice; every row is flushed to
disk before the checkpoint names it. When the output is gone, cannot be
read (a parquet file a killed process left has no footer), has other
columns than this run's (another run's, or this one's with its extra
columns added at its end), or ends on a half hour this run does not have,
the run writes it again from its first half hour and the log says why.
Delete the checkpoint (or give the output another name, `${now}` in
`dynamic_filename_pattern`, as a UI may) to start over. Every
column of the schema is written, filled or not; a fresh run's log names, at
the end, the columns no row carried a value for ("Columns with no value in
any half hour"), and a resumed run, which cannot see the rows the earlier
process wrote, says it does not know them. A resumed run adds no extra
columns (the earlier rows' values of them died with that process), and the
first half hour it writes has no single-point storage terms, which need
the half hour before it in memory.

The assessments a run used. A run that uses a time-lag, planar-fit or
spectral assessment keeps a fixed copy of each beside its output,
`objects/<run key>/<seconds>/<name>/` in the output's folder (the file, the
spectral one's ensemble spectra, the record), and names them, and the
output, in `objects/<run key>/objects.json`. The run key is the output
name's UTC stamp (`20261125T094457Z`, from `${now}`) when it carries one,
else eight hex characters of the name's hash -- never the whole output name,
which carries the station's already. Its copy of the project is
`project__<stamp>.ini` beside the output (`project__<id>__unknown_time.ini`
without a stamp). On Windows without long paths a run refuses, in words and
before it computes anything, an output folder longer than 247 characters
or a file of its own longer than 259 (`fluxit.path_limit`, fluxit-250). The
record holds,
per kind the name, how it was made (`onboarding`, `run`, `user`) and by
which run, its settings, period, reduction and when, where it came from and
where its copy is (DESIGN.md D33). `fluxit.assess_api.run_objects(output)`,
`list_run(output)` and `load_run(output, kind)` read them as `list` and
`load_saved` read a station's. A run into an output path that already has
them copies them again.

A run that would fit an object an earlier run already fitted -- the same
kind, settings, step configuration, reduction (every reduced slot) and
objects chosen before it -- uses that one, names it in `objects.json` and its
log, and fits nothing (DESIGN.md D33). `fluxit.assess_api.delete` takes the
objects runs fitted as well as the user's; the station's `default` stays,
and a run's own copies beside its output stay and still load.

## Hook points

Sixteen named hook points, in pipeline order. Each is a place where the slot
DataFrame can be dumped (a *tap*, `[output] taps`), handed to a Python plugin
(`[plugins.python]`) or handed to an R plugin (`[plugins.r]`).

| # | Hook | Tap | Python | R |
|---|---|---|---|---|
| 1 | `after_meas_statistics` | yes | yes | yes |
| 2 | `after_filter_physical_thresholds_cell` | yes | yes | yes |
| 3 | `after_correct_concentration_drift` | yes | yes | yes |
| 4 | `after_convert_gas_mf_to_mr` | yes | yes | yes |
| 5 | `after_filter_diagnostic_flags` | yes | yes | yes |
| 6 | `after_adjust_anemometer_coordinates` | yes | yes | yes |
| 7 | `after_filter_wind_direction` | yes | yes | yes |
| 8 | `after_filter_physical_thresholds` | yes | yes | yes |
| 9 | `after_despike_raw_data` | yes | yes | yes |
| 10 | `after_run_qc_tests_pre_interp` | yes | yes | yes |
| 11 | `after_interpolate_gaps` | yes | yes | yes |
| 12 | `after_correct_anemometer_tilt` | yes | yes | yes |
| 13 | `after_detrend_raw_data` | yes | yes | yes |
| 14 | `after_compensate_timelag` | yes | yes | yes |
| 15 | `after_run_qc_tests_post_timelag` | yes | yes | yes |
| 16 | `after_statistics` | **no** | yes | **no** |

`after_filter_physical_thresholds_cell` follows the plausibility screen's
cell part (the cell temperatures and pressure, screened ahead of the drift
correction and MF→MR, which read them); `after_filter_physical_thresholds`
follows the rest of the screen.

`after_statistics` is the exception in three ways: it is Python-only, it has no
tap and no R hook, and its callables take the **reduced** three-argument
signature

```
callable(cfg, md, payload) -> (cfg, md, payload)
```

where `payload` is the results object, not the DataFrame. Hooks 1-15 use the
standard four-argument form `callable(cfg, md, payload, res) -> (cfg, md,
payload, res)` with the slot DataFrame as `payload`.

## [units]

- `enabled` (bool, default true)
  Enable units harmonization at ingest and output scaling at write time.
  `false` leaves every column in the units its source declares.
- `output_profile` (string, default `FLUXNET`)
  Output profile name. Available profiles: `FLUXNET`, `SI`, `Human`, spelt
  so: the metadata gate refuses any other name before the run starts
  (`units-output-profile-unknown`), as it refuses a `[units.override]` unit
  that does not parse or does not convert from the unit the variable is
  computed in (`units-override-invalid`).
- `definitions_file` (path, optional)
  Custom Pint unit definitions file, resolved relative to `project.ini`.

The output's units. The output file has no units row: data start on the line
after the header, as a FLUXNET reader expects. The unit of every column is in
`<output stem>.units.json` beside it (`{"output", "profile", "scaled",
"units": {column: unit}}`, the file's columns in order), which the writer
writes when it closes; `fluxit.output_units.read_units(<output>)` returns the
`units` map. A unit is the one the value was written in: the writer's scaling
reports what it converted each value to (FC in `umol/m^2/s`, FH2O in
`mmol/m^2/s`, FCH4 in `nmol/m^2/s` under FLUXNET, per the species'
`concentration_type`), and `fluxit.output_units` names the columns written as
computed (`USTAR` m/s, `VPD_USED` hPa, `ET` mm/h, the BADM echoes in their
metadata units), `1` for a dimensionless number (a ratio, count, flag or test
statistic), `-` for text or a method code, `YYYYMMDDHHMM` for the FLUXNET
timestamps, and `""` where fluxit does not know (a biomet logger channel whose
source declares no unit).

## [units.override]

Per-variable output unit overrides. Keys are variable names.
Example:
```
[units.override]
U = cm/s
CO2 = mmol/mol
```

## [variables]

The station's science variables a pipeline uses (`fluxit.leave_out`, fluxit-217).

- `leave_out` (comma-separated names, default empty: every science variable is used)
  The science variables this pipeline leaves out, by the names the store gives the
  high-frequency columns (`CH4_MOLAR_DENSITY@C`, `PA@B`) and the biomet data gives
  its variables (`TA`, `TA_1_1_1`).
  - **A high-frequency variable left out** is dropped where each half-hour's frame is
    read, so no step sees it: a gas takes its fluxes, its time lags, its spectral
    corrections and its storage term with it, and the output has no column for it.
  - **A biomet variable left out** is not used anywhere and has no output column.
    The thermodynamics take the next source they would take: another biomet column
    for the same quantity, the high-frequency one, else the sonic temperature (TA) or
    the pressure at the station's elevation (PA). The log says which, once.
  - **Refused, with one line**: the sonic's `U`, `V`, `W`, `T_SONIC` (and `SOS`), which
    every flux needs, and a name the station does not have as a science variable.
    Without a store, high-frequency names are not checked against the station.
  - The setting is part of the statistics cache's identity. The store's reduction
    does not read it: leaving a variable out never re-reduces the store.
  - `python -m fluxit.run variables --project-settings <ini> [--report <json>]`
    lists the station's science variables from its store: `high_frequency` (the
    sonic first, then the gases, then the ambient TA/PA/RH) and `biomet`, each with
    `name`, `instrument` (the handle), `instrument_name`, `unit` (the store's),
    `can_leave_out` and `left_out`; `refused` is the line a run would stop on, or
    `null`.

  ```
  [variables]
  leave_out = CH4_MOLAR_DENSITY@C, TA
  ```

## [raw]

This section controls all processing steps.

### Common
- `raw.sample_hz` (float, optional)
  A fallback sampling frequency in Hz. The metadata's `[Site]
  sampling_frequency` wins, and onboarding warns when the two differ by more
  than 1 %. Onboarding and the reduction use this only when the metadata has
  none (it is one of the few project keys the reduction reads, and part of
  its fingerprint when set); the spectral corrections only when a slot's
  context has none, and assume 20 when this is unset too.
- `raw.max_missing_percent` (float, default 30)
  After the raw screening, a column missing more than this share of its
  samples is set wholly missing, and a slot that loses U, V or W that way is
  skipped. `0` rejects any gap. Whatever its value, a slot whose wind the
  screening took is counted as skipped under the filter that removed the
  most records, with its share (DESIGN.md D18). A gas it sets missing while
  the wind stays has no flux in that half-hour, and `<FLUX>_NO_FLUX_REASON`
  says so the same way ("CO2 missing in the raw data (100.0% of records)",
  "CH4 excluded by raw.max_missing_percent; most removed by
  raw.filter_diagnostic_flags (74.2% of records)").
- `raw.meas_statistics` (string, default `default`)
  The as-measured statistics of each gas (`<SPECIES>_MEAS_*`), taken before
  any conversion: `default` (alias `basic`) or `none`/`off`/`skip`.
  The statistics skip the records the analyser itself flagged: the step runs
  before `filter_diagnostic_flags` but leaves out, per gas column, the records
  its instrument's diagnostic rules flag -- the same mask, under the same
  setting, `raw.filter_diagnostic_flags`: `basic` leaves them out, `none` and
  `custom` take every record (a custom callable screens the frame its own
  way and yields no mask to apply ahead of it). A slot whose records are all
  flagged writes its `<SPECIES>_MEAS_*` missing, as a slot without gas data.
- `raw.meas_statistics.failure_policy` (string, default `fail`)

### Physical thresholds

Screens each column against a plausible range and NaNs what falls outside.
**On by default** (`default`).

- `raw.filter_physical_thresholds` (string, default `default`)
  `default`, `none`/`off`/`skip`, or `custom`.
- `raw.filter_physical_thresholds.columns` (string, optional)
  Comma-separated columns to screen; all eligible columns if unset.
- `raw.filter_physical_thresholds.min.<VAR>` / `.max.<VAR>` (float, optional)
  Override for one variable. The lookup is by **column name then base name**,
  so the key is `max.CO2_MIXING_RATIO`, not `max.CO2` — a species name alone
  matches nothing and changes no threshold. Nor does a column the screen does
  not see: on a closed path it sees `CO2_MIXING_RATIO@B`, converted from the
  logged mole fraction, so `max.CO2_MOLE_FRACTION@B` matches nothing. A key
  that matches no column, no column's base and not `WS` is ignored, and the
  run warns once per key, naming the key that would work where one is close
  (the same gas in the form the screen sees, or the same base on another
  instrument or in another case). A bound set alone
  applies on its own: the other side is the default where there is one,
  else open (no bound on that side; `threshold_bounds` reports it as source
  `open`, -inf or +inf). A variable with no default is screened only once
  one of its two keys is set.
- `raw.filter_physical_thresholds.custom_callable` (string, required for
  `custom`)
- `raw.filter_physical_thresholds.custom_extra_path` (string, optional)
- `raw.filter_physical_thresholds.failure_policy` (string, default `fail`)

**Gas bounds come from `species.ini`, not from config.** A species declares
`plausible_min` / `plausible_max` as a dry mixing ratio in mol/mol, and the
bounds for its molar-density and mass forms are derived from those. A species
with no declared bounds is not screened, and the run says so once per column.

**The defaults for everything else** (`DEFAULT_THRESHOLDS` in
`steps/raw/filter_physical_thresholds.py`), in SI, as every override is:

| Variable | min | max | Unit |
|---|---|---|---|
| `U`, `V` | -50 | 50 | m/s |
| `W` | -10 | 10 | m/s |
| `T_SONIC`, `TA` (`T_AIR`) | 200 | 350 | K |
| `PA` | 50 000 | 110 000 | Pa |
| `RH` | 0 | 105 | % |
| `T_CELL`, `T_CELL_IN`, `T_CELL_OUT` | 200 | 373.15 | K |
| `PRESS_CELL` | 100 | 150 000 | Pa |

The cell bounds are generic, not per analyser model: `instruments.ini`
carries no operating ranges. They are the physical envelope, wider than any
working cell: the temperature from the air's 200 K up to water's boiling
point, since a cell is warmed above the air; the pressure from 0.1 kPa (a
dead transducer reading zero is screened, a low-pressure laser cell is not)
up to ambient plus what a sampling pump can add. A cell column is held in
the unit the logger wrote it in (the taxonomy does not type it, so ingest
does not convert it), so its bounds — the default or an override, both in K
or Pa — are converted to the VID's `source_units` before the comparison. A
cell column whose unit is not declared is not screened, and the run says so
once per column. The cell columns are screened in a pass of their own,
ahead of the drift correction and the closed-path MD→MF conversion, which
read the cell temperature and pressure: a cell value outside its bounds
reaches neither, and a cell column the screen empties for the whole slot
counts as missing there (the drift correction then takes the ambient state).
Every other bound is applied after them, as before — the gases must be
screened drift-corrected. Both passes are this one switch; with `custom`,
the callable runs once, at the later place (fluxit-098).

**The joint wind speed.** `min.WS` / `max.WS` (m/s, no default) screen the
sonic's U and V together by the horizontal wind speed sqrt(U² + V²), as
EddyPro's `al_u_max` does; once either is set, U and V are no longer screened
against bounds of their own. `max.WS` alone screens 0 ≤ WS ≤ max (a speed's
low side is 0); `min.WS` alone leaves the top open. Until fluxit-143 a lone
`max.WS` was ignored: the joint check never ran and U and V kept their ±50 m/s.

**A gas the later pass sees under its converted name.** A closed path's mole
fraction (and a molar density converted with the cell state) reaches the
later pass as a mixing ratio, so its override key is the mixing ratio's
(`max.CO2_MIXING_RATIO@B`, not `max.CO2_MOLE_FRACTION@B`).

**What applies, without a run.** `fluxit.threshold_bounds.threshold_bounds(project,
store_dir=None, at=None)` lists every column the screen sees under a station's
metadata (its store's timeline, or the project's metadata files), the bounds it
compares the column against in the column's unit, the unit an override is read
in, where each bound comes from (`override`, `default`, `species`, or `none`
with the reason), and the joint wind speed. It is the screen's own
`screen_plan` on an empty frame, so it lists what a run applies (fluxit-142).

### Diagnostic flags

Screens on the instrument's own diagnostic word.

- `raw.filter_diagnostic_flags` (string, default `basic`)
  `basic`, `none`/`off`/`skip`, or `custom`.
- `raw.filter_diagnostic_flags.custom_callable` (string, required for `custom`)
- `raw.filter_diagnostic_flags.custom_extra_path` (string, optional)
- `raw.filter_diagnostic_flags.failure_policy` (string, default `fail`)

The bitmask itself is per instrument, not per project: it comes from the
`diag_rule` of the model's `instruments.ini` entry, overridable per VID in the
metadata. Grammar and rationale:
[`design/diagnostic-filtering.md`](design/diagnostic-filtering.md).

### Concentration drift (Fratini et al. 2014)

An NDIR analyser's calibration curve is nonlinear, so a bias in absorptance
does not just shift the mean concentration — it moves the operating point to a
part of the curve with a different slope, which rescales the turbulent
fluctuations and therefore the flux, by roughly 30–40 % of the fractional
concentration error. Off by default. Full treatment:
[`design/concentration-drift.md`](design/concentration-drift.md).

- `raw.correct_concentration_drift` (string, default `none`)
  - `none` — no correction.
  - `offset` — shift the mean concentration to the anchored truth and leave the
    fluctuations alone. Needs **no calibration curve**. One constant per gas
    per slot, in the column's own quantity, so the raw covariance is untouched
    to machine precision: `cov(w, c − Δ) = cov(w, c)`. It therefore corrects
    the reported concentration, the storage term, and — for a gas that needs
    WPL — the flux terms carrying the mean concentration, but **not** the
    rescaling of the fluctuations, which is the error the paper is about and
    the part that needs the curve.
  - `fratini14` — the correction, with the curve evaluated exactly at both
    operating points and linearised only across the turbulent fluctuations.
    The calibration curve is consulted for two scalars per slot — where the
    operating point sits and how its slope moves there — and the gain is
    applied in the column's own quantity, so `corrected flux = g × uncorrected
    flux` holds exactly. The gain is reported per gas per slot.

    (`fratini14_gain` is accepted as an alias. The sample-by-sample form of
    Eq. (10) was implemented and dropped on 2026-09-13; it is exact only where
    the analyser's real per-sample cell state exists, and it survives as the
    reference the gain is tested against. See
    `evidence/2026-09-13-drift-gain-only.md`.)
- `raw.correct_concentration_drift.failure_policy` (string, default `fail`)
  `fail`, `warn` or `skip`.

**The anchors and their interpolation are station metadata** (fluxit-121),
not project settings: facts about the analyser's history, like its
calibration curve, so they live in the analyser's `[calibration.<handle>]`
section of the metadata INI, on the timeline (a revised file or model from
a date on is a dated row), and `reduce` and `process` read them from the
slot's metadata alike. Each analyser has its own; one that declares no
`drift_anchors` is left as measured, with a warning, and with no analyser
declaring any the correction fails. The project keys
`raw.correct_concentration_drift.anchors`, `.model`, `.offset_form`,
`.extrapolate`, `.max_extrapolation_days` and `.proxy` are refused at
start-up with a sentence naming the metadata key each moved to.

- `drift_anchors` (path, **required** for the analyser to be corrected)
  Calibration-check CSV: an absolute path, or one relative to the directory
  the engine runs in. No default: without a moment when the truth was known
  there is no drift to remove.

  Required columns `timestamp`, `gas`, `units`, and either
  `measured` + `reference` or `offset` + `reference`. Optional: `residual`
  (what it read after cleaning), `cleaning` (0/1 — the optics were cleaned
  straight after, so the bias resets and starts accumulating again),
  `temperature` (K or °C at the check), `pressure` (Pa or kPa), `h2o`
  (mmol/mol present at the check; 0, the default, is right for dry span gas),
  `proxy`, `note`. A row without units is refused rather than guessed.

  ```csv
  timestamp,gas,measured,reference,units,cleaning
  2023-12-06 17:16,CO2,466.7,400.0,umol/mol,1
  2024-01-15 10:00,CO2,470.2,400.0,umol/mol,0
  2024-01-15 10:00,H2O,14.9,11.18,mmol/mol,0
  ```

  `python -m fluxit.build_metadata_timeline --from-ghg` drafts this file from
  the analyser's own dated calibration record and fills in the timestamps.
- `drift_model` (string, default `linear`)
  What is assumed between anchors: `linear` (constant accumulation — the
  paper's original), `step` (the bias appears at the check and is held — the
  right model where deposition is episodic, which the paper's own field data
  suggest), `nearest`, `proxy` (interpolate on a contamination proxy rather
  than on time), `continuous` (a reference series exists throughout).
  Every model declines with NaN where it has nothing to say, and that means
  the slot is not corrected — never a silent zero.
- `drift_proxy` (string, optional)
  Column for the `proxy` model — signal strength, AGC, RSSI, reference counts.
  Given as a base name or a full VID; the slot mean is used. A proxy outside
  its own anchor endpoints is clamped, not extrapolated.
- `drift_offset_form` (string, default `exact`)
  `exact` inverts the paper's Eq. (9), `a₀ = (aₘ − a)/(1 − a)`. `eddypro`
  takes the plain difference `aₘ − a`, which is what EddyPro does and is
  smaller by `a/(1−a)` — about 14 % at ambient CO₂. For parity work.
- `drift_extrapolate` (string, default `hold`)
  Outside the anchored span: `hold` the nearest anchor's value, or `none`.
- `drift_max_extrapolation_days` (float, default 30)
  How far `hold` reaches before giving up and leaving the slot uncorrected.

**In the reduction.** With any method selected, `fluxit reduce` applies the
`offset` method — the mean shift — under the same anchors and settings, so
that its plausibility screen does not reject the slots a dirty analyser
produced and its RH classes sort on corrected water vapour; the gain is
`process`'s concern (DESIGN.md, D3). The settings above are part of the
slot's resolved metadata, so of its fingerprint, and the content of every
anchor file the store's metadata timeline names is added to every slot's
fingerprint: a revised anchor file re-reduces the store. With the method
`none`, nothing is added and the step does nothing there either.

The calibration curve itself is **metadata, not config** — it is a property of
the production unit, so it lives in a `[calibration.<handle>]` section of the
site metadata INI beside `[instrument.<handle>]`:

```ini
[calibration.B]
serial_number   = 72H-0638
band_broadening = 1.15          ; water foreign-gas broadening, ψ_w
CO2 = 9.96994e+01, 2.29587e+04, 4.13223e+06, 8.35128e+07, -1.82959e+10
H2O = 5.71765e+03, 4.58704e+06, -1.09117e+08
```

Coefficients run from the linear term up; the constant is zero by construction.
Defaults are the LI-COR convention — density in mmol m⁻³, pressure in kPa —
and `density_units = mol/m3` (also `mol/m^3`, `mol m-3`) / `pressure_units = hPa`
(also `mbar`) or `Pa` declare another; the metadata check refuses any other
spelling. **For
LI-COR analysers none of this needs typing:** the values ship inside every
`.ghg` archive in `system_config/co2app.conf`, and
`build_metadata_timeline --from-ghg` writes the section automatically.

### Sonic temperature from the speed of sound (the first raw step)
- `raw.derive_sonic_temperature` (string, default `auto`)
  `auto` / `none`. A sonic that logs the speed of sound (`SOS@<handle>`, m/s;
  what `ep2fluxit` writes for EddyPro's `sos`) and no sonic temperature gets
  `T_SONIC@<handle> = SOS² / 403` in kelvin, per sample, before any other
  step reads the sonic temperature — in `process` and in the reduction alike
  (`REDUCTION_RECIPE_VERSION` 11, `RAW_PIPELINE_VERSION` 2). The constant is
  EddyPro's (`src_common/define_all_var_set.f90:103`; physically γ·R_d of dry
  air, 401.9, which EddyPro rounds to 403), so the two engines agree to the
  digit (DESIGN.md D14). A sonic that logs both keeps the logged temperature;
  the speed of sound is then an auxiliary column (a per-slot median, `SOS`).
  The output says which the slot had: `T_SONIC_SOURCE` is `logged` or
  `derived_sos`. `none` leaves a speed-of-sound state without a temperature —
  no H, no ITC — as every run did before 2026-10-19; the key exists because
  the recipe pins every step by its method key (`aqueduct/DECISIONS.md` 463).

### Gas concentration form
The step `convert_gas_mf_to_mr` has **no switch**: it always runs, and there
is no key to keep a mole fraction (Grey, 17 Nov 2026; fluxit-155). A mixing
ratio the analyser logs is used as it is, whatever else it logs (onboarding
drops the same instrument's mole fraction of that gas). A mole fraction is
converted to dry mixing ratio whenever the analyser's water is available as
a mole fraction (logged, or reached from molar density below), point by point
(`MR = MF / (1 − χ_H2O)`; H2O itself `MR = MF / (1 − MF)`), on a closed path
or an analyser that declares no path. With no water on the analyser the gas
stays a mole fraction and its flux is `ρ_a · cov(w, MF)`, without WPL (the
fallback in `DESIGN.md`, *Uncorrected Flux Decision Tree*). A closed-path gas
reported **only** as molar density → mole fraction first, point by point
  with the analyser's cell temperature and pressure (`χ = ρ·R·T_cell/P_cell`),
  then dried the same way. The molar-density conversion needs `T_CELL@<GA>`
  and `PRESS_CELL@<GA>` columns **and** their `[vid.<VID>] source_units` in the
  metadata (cell variables are outside the variables taxonomy, so the store
  keeps them in the file's units); without them the gas stays molar density
  (`md_closed_path_unconverted`) and **no flux is computed for it**: the
  open-path treatment (ambient WPL) is wrong for a closed path. The extra
  column `<FLUX>_NO_FLUX_REASON` (`FC_NO_FLUX_REASON`, `FH2O_NO_FLUX_REASON`;
  written only in a run that has one) says why on every such half-hour, and
  metadata validation reports it before the run
  as `closed-path-cell-units-missing`, naming the keys to declare.
  Open-path molar density is never converted.
  Runs first because no cross-column sample-wise operation is valid after the
  timelag shift.
- `raw.convert_gas_mf_to_mr.failure_policy` (string, default `fail`)

### Stats
- `raw.stats.method` (string, default `basic`)
  `basic`, `custom`, or `none`.
- `raw.stats.failure_policy` (string, default `fail`)
  `fail`, `skip`, or `warn`.
- `raw.stats.custom_callable` (string, required for `custom`)
  Dotted path to callable: `module.func`.
- `raw.stats.custom_extra_path` (string, optional)
  Extra `sys.path` entries separated by `;` and/or the platform path separator.
- `raw.stats_include` (string, optional)
  Comma-separated list of columns to include in `statistics`.
- `raw.stats_exclude` (string, optional)
  Comma-separated list of columns to exclude from `statistics`.

### Wind-direction filtering
- `raw.filter_wind_direction.method` (string, default `none`)
  `basic`, `custom`, or `none`/`off`/`skip`. `none` switches the filter off
  whatever ranges the project (`ranges` below) or the metadata
  (`wind_direction_ranges`) declare, so a project that wants them applied
  names `basic`.
- `raw.filter_wind_direction.failure_policy` (string, default `fail`)
  `fail`, `skip`, or `warn`. `basic` logs its own errors and continues, so
  the policy applies to `custom`.
- `raw.filter_wind_direction.custom_callable` (string, required for `custom`)
  Dotted path to callable: `module.func`.
- `raw.filter_wind_direction.custom_extra_path` (string, optional)
  Extra `sys.path` entries separated by `;` and/or the platform path separator.
- `raw.filter_wind_direction.ranges` (string, optional)
  Exclusion ranges in degrees from local magnetic north, e.g.
  `170-190,230-250`: each record's direction is the sonic's own plus the
  effective north offset, without `[Site] magnetic_offset` — the slot's
  `WD_MAG`, not the reported `WD` (DESIGN.md D16).

### Coordinate rotation
- `raw.correct_anemometer_tilt` (string, default `planar_fit`; `double`
  for a run with no reduction over its averaging period)
  `double`, `planar_fit`, `planar_fit_no_bias`, `none`, or `custom`.
  The planar fit needs the store: its planes are fitted from the
  reduction's slot means by `fluxit assess planar-fit` (run automatically
  by `run` and `process` when the assessment file is missing or was
  computed with other settings) and read from the station's
  `<store>/ec/assessment/<seconds>/<name>/planar_fit_assessment.json` at
  the project's averaging period (DESIGN.md D23). See
  `docs/design/planar-fit.md`.
- `raw.correct_anemometer_tilt.planar_fit.assessment` (string, optional)
  The name of the station's planar-fit assessment this pipeline uses, at
  its averaging period (one made on the Assessments page, or by `fluxit
  assess planar-fit --name <name>`). `run` stops, saying so, when the store
  holds none by that name, and uses it as it is when it was made on a
  reduction the store no longer holds (a saved assessment is never written
  over, DESIGN.md D33); this pipeline's planar-fit settings are not applied
  to it. Unset, `run` uses the station's `default` when it was made with
  this pipeline's settings on the store's reduction, and otherwise fits its
  own and keeps it as a new assessment named `run-<UTC moment>`.
- `raw.correct_anemometer_tilt.custom_callable` (string, required for `custom`)
  Dotted path to callable: `module.func`.
- `raw.correct_anemometer_tilt.custom_extra_path` (string, optional)
  Extra `sys.path` entries separated by `;` and/or the platform path separator.
- `raw.correct_anemometer_tilt.failure_policy` (string, default `fail`)
  `fail`, `skip`, or `warn`.

#### Planar fit (`raw.correct_anemometer_tilt.planar_fit.*`)
Read by both `assess planar-fit` and the tilt step, so one setting
drives the fit and its application.
- `intercept` (bool, default `true`)
  Fit the w offset `b0` (Wilczak et al. 2001). `planar_fit_no_bias` as
  the method forces `false`: the plane passes through the origin (van
  Dijk et al. 2004, EddyPro rot_meth = 4).
- `n_sectors` (int, default `1`) and `sector_offset_deg` (float, default `0`)
  Equal-width wind sectors clockwise from north (`sector_frame`) plus the
  offset; one plane per sector.
- `sector_frame` (`magnetic` | `geographic`, default `magnetic`)
  The north every sector angle is measured from: this offset,
  `sector_edges`, the detected edges and the spans in the assessment.
  `magnetic` (angles taken with a compass, like every other angle a user
  enters): a slot is placed by its `WD_MAG`, in the assessment (the
  summary's `WD` less `[Site] magnetic_offset`) and at the tilt step alike.
  `geographic` (angles read off a map): by the reported `WD`, in both.
  With a declination of 0 the two are the same. The assessment records the
  frame as `config.sector_frame` (one written before 2026-11-09 has none and
  reads as `geographic`). An assessment fitted in the other frame is
  not used by `run` / `process` when it is the station's `default` (its
  recorded settings differ: the run fits its own, D33), and refused by the tilt step otherwise (an
  `assessment_path` file), as a mismatched `intercept` is -- unless no
  period has more than one sector, where the frame places nothing. Any
  other value is an error. DESIGN.md D16.
- `exclude_sectors` (comma list of 1-based sector numbers, default empty)
  Sectors whose slots are ignored and which get no plane.
- `min_wind_speed` (float m/s, default `0.5`)
  Slots with a smaller mean horizontal speed are not used.
- `max_wind_speed` (float m/s, default `20`)
  Slots with a larger mean horizontal speed are not used (EddyPro's
  hard-coded cap).
- `max_abs_w` (float m/s, default `0.35`)
  Slots with a larger |mean w| are not used.
- `min_slots` (int, default `30`)
  Fewer slots in a (period, sector) leaves it unresolved. (`min_runs`
  until 2026-09-22; the old name is refused, not defaulted.)
- `outlier_sigma` (float, default `0` = off)
  Refit once without slots whose residual exceeds this many residual
  standard deviations.
- `periods` (string, default `timeline`)
  `timeline` splits the record wherever the sonic's metadata changes;
  `whole` fits one collection for the entire record (EddyPro's model).
- `window_days`, `step_days` (float, default `0` = off)
  A rolling window on top of `periods`; a window never straddles a
  timeline split. `step_days` defaults to `window_days`.
- `start`, `end` (ISO 8601 UTC, optional)
  Bound the slots that feed the fit. A half-hour outside the fitted periods
  takes the fallback: double rotation, or none with `fallback = none`.
- `fallback` (string, default `neighbour`)
  For a slot whose sector has no plane: `neighbour` (the closest resolved
  sector of the period, then the double rotation), `double`, or `none`
  (left unrotated). Recorded per slot as `ROTATION_PLANAR_FIT_FALLBACK`:
  0 own sector, 1 neighbouring sector, 2 double rotation, 3 unrotated,
  4 the tangent plane of the period's continuous fit. A slot with code 2
  writes the double rotation's angles: `ROT_YAW` / `ROT_PITCH` under
  FLUXNET (where the planar fit's own go too; `ROT_ROLL` is missing), and
  `ROTATION_DOUBLE_THETA` / `ROTATION_DOUBLE_PHI` beside the planar fit's
  columns under SI and Human. With `neighbour` or `double` they are in the
  schema, empty where no slot falls back.
- `assessment_path` (path, optional)
  Read the assessment from here instead of the project's own in the store.
- `sectors` (string, default `equal`)
  Where the sector boundaries are. `equal`: `n_sectors` of one width
  (EddyPro's). `edges`: the boundaries in `sector_edges`, unequal widths
  allowed (what EddyPro's own unequal sectors translate to). `detected`:
  placed per period where the plane changes with direction, by merging
  direction bins under an effective-sample BIC; no sector is left
  unresolved, a rare direction joins the neighbour that costs least. The
  edges and the evidence for each are written into the assessment and the
  tilt step reads them from there. `continuous`: no sectors; the tilt is a
  function of wind direction (harmonics up to `harmonics_max`, and a
  direction-independent term, the order chosen by the data) and each slot is
  rotated with the tangent plane at its own mean wind, so the fluxes do not
  step between neighbouring directions. `exclude_sectors` numbers equal
  sectors and is refused with the other three. See `docs/design/planar-fit.md`
  D15 and D16.
- `sector_edges` (comma list of degrees clockwise from magnetic north, default empty)
  For `sectors = edges`: two or more boundaries; sector *k* slots from
  edge *k* to the next, the last one across north. Empty is one sector.
- `sector_bin_deg` (float, default `10`), `sector_min_width_deg` (float, default `30`)
  For `sectors = detected`: the bins that are merged, and the narrowest
  sector allowed. `min_slots` applies to every sector.
- `harmonics_max` (int, default `3`)
  For `sectors = continuous`: the most harmonics of wind direction the fit
  may take; the data chose one to three on twenty stations with five allowed.
- `robust` (bool, default `false`) and `robust_clip` (float, default `3.5`)
  Fit each plane with iterative trimming at `robust_clip` robust standard
  deviations: winter records hold slots of spurious mean w that `max_abs_w`
  only partly removes. Off by default, because ordinary least squares is
  what EddyPro and ECPack fit. The slots dropped are in the assessment
  (`n_trimmed`).
- `period_breaks` (comma list of ISO dates or timestamps, default empty)
  Days on which the user says the plane changed: what `fluxit assess
  changes` proposed and the user confirmed, or what a field log says and the
  metadata timeline cannot (a re-levelling changes no key). A date is that
  day's local standard midnight; a timestamp (`2023-04-16T12:00:00`) is UTC.
  The periods are cut there under `timeline` and `whole` alike (reason
  `confirmed` in the assessment), nothing in the store is touched, and
  changing the list refits the planes on the next `process`. See
  `docs/design/planar-fit.md` D10.

### Changes assessment (`assess.changes.*`)
Read by `fluxit assess changes`, which searches the record inside the
periods already known (the timeline's splits and the confirmed
`period_breaks`) for days on which a quantity's fit changed, and writes
the station's `<store>/ec/assessment/<seconds>/<name>/changes_assessment.json`
at the project's averaging period, under `--name` or `default`
(DESIGN.md D23): the proposals with their
evidence, the refusals with their reasons, each period's drift and wander.
It applies nothing, and `run` does not chain it: the user confirms a day in
the consuming assessment's `period_breaks`. Two quantities: the tilt (the
plane of the slot means; `planar_fit.period_breaks`) and, when the summary
carries per-slot lags, the time lag of each gas (`lag ~ 1`, or a quadratic
in RH for a sorbing gas on a closed path, with a floor of one sampling
step on the change it will call one; `optimized.period_breaks`), searched
over the half-hours that vote for the gas's window under the pipeline's
`optimized.*` keys — a peak found and a flux above the gas's minimum, the
time-lag assessment's own selection. See `docs/design/changes.md` and
`docs/design/planar-fit.md` D10–D14.
- `min_days` (int, default `14`)
  The shortest period the search may return; also the bandwidth that
  separates noise from change (the autocorrelation inflation is measured up
  to it), and the block length of the wander diagnostic. The sharper of the
  two knobs.
- `min_slots` (int, default `600`), `max_periods` (int, default `8`)
  Usable slots a period must hold, and the most periods a span may return.
- `k_sigma` (float, default `3`), `min_size` (float, default `0`)
  Two adjacent fits must lie `k_sigma` times further apart than the
  sampling noise of their own difference; `min_size` adds a floor in the
  quantity's unit (degrees for the tilt).
- `clip` (float, default `3.5`)
  The screening of spurious slots, in robust standard deviations.
- `tilt_max_abs_w` (float m/s, default `1.0`)
  The tilt search's own bound on |mean w|, wide on purpose: the planar
  fit's `max_abs_w` is a selection on the dependent variable that truncates
  a tilted sonic's strong winds. The other selection knobs of the planar fit
  (`min_wind_speed`, `max_wind_speed`, `start`, `end`) apply as they are.

### Despiking driver
- `raw.despike_raw_data` (string, default `vickers97`)
  `vickers97` (aliases `vickers_97`, `vickers`, and `vickers97_colwise`,
  `vickers_97_colwise`, `vickers_colwise`, `vickers97_columnwise`, which run
  the same code), `vitale21` (aliases `vitale_21`, `method_1`, `method1`,
  `m1`, `basic`), `mauder13` (`mauder_13`), `custom`, or
  `none`/`off`/`skip`. `method_2` (`method2`, `m2`) is not implemented and
  raises. Any other value warns and skips despiking.
- `raw.despike_raw_data.zth` (float, default 5.0)
  The fallback for `raw.despike_raw_data.vickers97.lim_default`.
- `raw.despike_raw_data.columns` (string, optional)
  Comma-separated list of columns to despike (default: the science columns
  -- sonic and species-form gas -- and the ambient ones, `TA`, `PA`, `RH`,
  whose slot means feed the thermodynamics; a quantised ambient channel
  gets its resolution as a floor on the running scale).
- `raw.despike_raw_data.failure_policy` (string, default `fail`)
  `fail`, `skip`, or `warn`.
- `raw.despike_raw_data.custom_callable` (string, required for `custom`)
  Dotted path to callable: `module.func`.
- `raw.despike_raw_data.custom_extra_path` (string, optional)
  Extra `sys.path` entries separated by `;` and/or the platform path separator.
Despiking sets detected spikes to NaN and returns per-variable spike counts in `res`
as `<var>_spikes`. The store's reduction keeps them per half-hour in its summary as
`spikes_<var>` (samples; recipe 52), which `fluxit.visualization.spike_counts` and
`read_view(...).spikes` read.

### Despiking parameters (vitale21)
These are used by `despike_vitale21` (Vitale et al. 2021, Sci Rep 11:91002):
RFlux's `despiking(variant = "v3")` step by step — gaps filled forward then
backward, a 1e-4 relative jitter, `robfilter::rm.filter` (Siegel repeated
median, edges extrapolated), the rolling robustbase Qn of the residuals,
spikes beyond `zth` local scales, which are set to NaN (RFlux replaces them
with the filtered signal; FluxIT's despikers blank and leave the gap to
`interpolate_gaps`). RFlux's 0.01 scale floor is in raw instrument units;
FluxIT applies the SI equivalent per variable, as the QC battery does.
`wsignal` must be odd and at least 5. About 0.3 s per 20 Hz column.
- `raw.despike_raw_data.vitale21.wsignal` (int, default 21)
- `raw.despike_raw_data.vitale21.wscale` (int, default 21)
- `raw.despike_raw_data.vitale21.wby` (int, default 1)
- `raw.despike_raw_data.vitale21.zth` (float, default 5)
- `raw.despike_raw_data.vitale21.seed` (int, optional)
  If set, provides deterministic noise for `despike_vitale21`.

### Despiking parameters (vickers97)
These are used by `despike_vickers97`.
- `raw.despike_raw_data.vickers97.avrg_len_minutes` (float, default `time.slot_minutes`)
  Window length is `avrg_len_minutes / 6`.
- `raw.despike_raw_data.vickers97.step` (int, default 100)
  Window advance in samples.
- `raw.despike_raw_data.vickers97.max_pass` (int, default 10)
  Max passes; forced to 1 when `filter_sr = false`.
- `raw.despike_raw_data.vickers97.lim_step` (float, default 0.1)
  Increase of the inliers range per pass.
- `raw.despike_raw_data.vickers97.num_spk` (int, default 3)
  Max consecutive samples treated as a spike run.
- `raw.despike_raw_data.vickers97.filter_sr` (bool, default true) — read
  but not used.
- `raw.despike_raw_data.vickers97.stdev_ddof` (int, default 0)
  Standard deviation ddof (0 matches EddyPro behavior).
- `raw.despike_raw_data.vickers97.error_value` (float, optional)
  Sentinel value to treat as missing (converted to NaN).
- `raw.despike_raw_data.vickers97.detect_only` (bool, default false)
  One pass only (`max_pass` = 1). The spikes found are still removed,
  unlike `mauder13.detect_only`.
- `raw.despike_raw_data.vickers97.lim_default` (float, default 5.0)
  Default per-column threshold multiplier.
- `raw.despike_raw_data.vickers97.lim.<COL>` (float, optional)
  Per-column threshold override (example: `lim.U = 3.5`).
- `raw.despike_raw_data.vickers97.columns` (string, optional)
  Comma-separated list of columns to process; read only when
  `raw.despike_raw_data.columns` is unset.

### Despiking parameters (mauder13)
These are used by `despike_mauder13`.
- `raw.despike_raw_data.mauder13.zlim` (float, default 7)
  Threshold multiplier for MAD.
- `raw.despike_raw_data.mauder13.max_pass` (int, default 10)
  Maximum passes while new spikes are detected.
- `raw.despike_raw_data.mauder13.error_value` (float, optional)
  Sentinel value to treat as missing (converted to NaN).
- `raw.despike_raw_data.mauder13.detect_only` (bool, default false)
  Count the spikes in one pass and leave the data as it was.
- `raw.despike_raw_data.mauder13.columns` (string, optional)
  Comma-separated list of columns to process; read only when
  `raw.despike_raw_data.columns` is unset.

### Interpolation
- `raw.interpolate_gaps` (string, default `linear`)
  `none`, `linear`, `spline`, `pchip`, `akima`, `nearest`, `ffill`, `bfill`, `custom`.
- `raw.interpolate_gaps.columns` (string, optional)
  Comma-separated list of columns to interpolate (default: the science columns).
- `raw.interpolate_gaps.failure_policy` (string, default `fail`)
  `fail`, `skip`, or `warn`.
- `raw.interpolate_gaps.custom_callable` (string, required for `custom`)
  Dotted path to callable: `module.func`.
- `raw.interpolate_gaps.custom_extra_path` (string, optional)
  Extra `sys.path` entries separated by `;` and/or the platform path separator.
- `raw.interpolate_gaps.max_gap` (int, optional)
  Maximum consecutive NaNs (in samples) to fill. Values <= 0 disable the limit.
- `raw.interpolate_gaps.max_gap_seconds` (float, optional)
  Alternative gap limit in seconds, converted to samples with the slot's
  sampling frequency; wins over `max_gap`.
- `raw.interpolate_gaps.spline.order` (int, default 3)
  Spline order when `raw.interpolate_gaps = spline`.

### Detrending

- `raw.detrend_raw_data` (string, default `block`)
  `none`, `block`, `linear`, `running_mean`, `running_median`, `als`, `custom`.

  **`none` and `block` are numerically identical.** Block averaging is always
  present — the flux is a covariance over the averaging period, which *is* a
  Reynolds decomposition — so `block` is a deliberate no-op that leaves the mean
  in place for the statistics driver to report, and `none` leaves the series
  untouched in exactly the same way. Both therefore resolve to the same
  block-average high-pass transfer function in the spectral corrections, and the
  spectral code's absent-key default is `block`, not `none`. `linear`,
  `running_mean` and `running_median` are high-pass filters applied *on top of*
  that block average, and contribute an additional transfer function.
- `raw.detrend_raw_data.failure_policy` (string, default `fail`)
  `fail`, `skip`, or `warn`.
- `raw.detrend_raw_data.columns` (string, optional)
  Comma-separated list of columns to detrend (default: the science columns).
- `raw.detrend_raw_data.time_constant` (float, default 200)
  Time constant in seconds for `running_mean` and `running_median`. The window
  width in samples is `round(time_constant * sampling_frequency)`.
  `raw.detrend_raw_data.running.time_constant` is read first, as an alias.
- `raw.detrend_raw_data.als.lam` (float, default 1e6)
  Smoothness penalty for the ALS baseline. Larger values produce smoother
  baselines. Typical range for EC data at 10–20 Hz: 1e4 – 1e9.
- `raw.detrend_raw_data.als.p` (float, default 0.001)
  Asymmetry weight. Points above the baseline are weighted by `p`, points
  below by `(1 - p)`. Small values (0.001–0.01) make the baseline track
  below positive emission bursts.
- `raw.detrend_raw_data.als.max_iter` (int, default 10)
  Maximum number of ALS iterations.
- `raw.detrend_raw_data.custom_callable` (string, required for `custom`)
  Dotted path to callable: `module.func`.
- `raw.detrend_raw_data.custom_extra_path` (string, optional)
  Extra `sys.path` entries separated by `;` and/or the platform path separator.

Methods:
- **none** — no detrending. Numerically the same as `block` (see above).
- **block** — block averaging. A no-op in the raw phase: the Reynolds mean
  removal is implicit in the covariance, so the mean is deliberately left in
  place for `statistics_driver` to report the true signal level. Named
  separately from `none` so the intent is explicit in a config.
- **linear** — remove a least-squares linear trend. Stores slope and intercept
  in `res.raw`. NaN values are preserved.
- **running_mean** — subtract a centered rolling mean. The window width is
  controlled by `time_constant` (seconds). This acts as a high-pass filter
  that removes variability at timescales longer than `time_constant`.
- **running_median** — like `running_mean` but uses the median instead of the
  mean. Robust to sporadic emission bursts: as long as bursts occupy less
  than 50% of the window, the median tracks the true baseline without being
  pulled up by positive excursions.
- **als** — Asymmetric Least Squares baseline estimation (Eilers & Boelens
  2005). Fits a smooth curve that follows the baseline while ignoring
  positive bursts. Designed for sporadic-emission species (N2O, CH4 from
  wetlands) where the time series consists of a slowly-varying baseline
  with intermittent positive excursions. The `p` parameter controls how
  aggressively bursts are ignored; `lam` controls baseline smoothness.

Note: the Vitale timelag methods (`vitale_pw`, `vitale_pwb`) perform their own
internal detrending (differencing + AR pre-whitening) for lag detection. This
pipeline detrending step is independent — it modifies the actual data for flux
computation.

### Timelag compensation

- `raw.compensate_timelag` (string, default `optimized`; `covmax` without a
  reduced record)
  `none`, `constant`, `covmax`, `covmax_pw`, `optimized`, `vitale_pw`,
  `vitale_pwb`, `custom`. Absent or empty, the project runs `optimized` with
  the store's time-lag assessment: the station's `default` when it serves,
  else one `process` fits first and keeps as `run-<UTC moment>`, as for a
  project that names `optimized`. A run without a store, or from a store
  that holds no reduction over the project's averaging period, has no
  record to assess and runs `covmax`. Either way the log says which. `none`
  (no shift) is named, never assumed. `covmax` and `optimized` find each
  peak on the covariance of the signals as they are; `covmax_pw` finds it
  on the first differences of w and the gas, and the flux is still the
  plain covariance at that lag (`docs/design/timelag-optimisation.md`,
  decisions 4 and 18).
- `raw.compensate_timelag.failure_policy` (string, default `fail`)
  `fail`, `skip`, or `warn`.

**Common keys:**

- `raw.compensate_timelag.nominal.<VID>` (float, optional)
  Per-VID total lag override in ms (e.g., `raw.compensate_timelag.nominal.H2O_MIXING_RATIO@B = 800`).
  Highest priority; bypasses all instrument-level delay fields. Read by
  `constant`, `covmax` and `covmax_pw`, and by `optimized` only for a gas
  the assessment did not resolve; the Vitale methods only report it.

**How each gas's lag was decided** is one text column per gas in the
process output, `<SPECIES>_TLAG_DECISION` (`TIMELAG_DECISION_<VID>` in the
slot's results), for every method but `none` and `custom`. It tells a
measured `_TLAG_ACTUAL` from a window edge or a fallback, and changes no
lag:

| Value | The lag applied (`_TLAG_USED`) | `_TLAG_ACTUAL` |
|---|---|---|
| `found` | the covariance peak inside the window (found on the first differences of w and the gas under `covmax_pw`) | the same peak |
| `edge_nominal` / `edge_assessed` / `edge_donor` | the fallback: the nominal lag, the assessed typical lag (`optimized`), the donor's lag (refined inheritance) | the window edge the largest covariance sat on |
| `nocov_nominal` / `nocov_assessed` / `nocov_donor` | the same fallbacks, there being no covariance at all | the fallback |
| `donor` | the donor's lag (inheritance without refinement) | the gas's own search, unused |
| `nominal` | the nominal lag (`constant`) | not written |
| `edge` | Vitale: the CCF peak on the ± `vitale.max_lag` bound, applied as it is (Vitale has no fallback) | not written |
| `nocov_zero` | Vitale: 0, no combination giving a correlation | not written |

Vitale's interior peak is `found` too. The column is in the process output
only: the reduction summary does not carry it, so the recipe is unchanged.

**covmax / covmax_pw / optimized keys:**

- `raw.compensate_timelag.reference_variable` (string, default `W`)
  Reference variable for cross-covariance (`W` or `T_SONIC`).
- The covmax search windows are fixed bounds on where the lag can
  physically be, round the nominal lag (the declared delays, else the
  tube's volume over its flow), and are not configurable. The nominal
  keeps its sign: negative where the records lead w by a fixed offset
  (the logger writing w later than the analyser). It is declared as
  `physical_delay` (or `physical_delay.<GAS>`, or
  `raw.compensate_timelag.nominal.<COLUMN>`); a nominal fluxit estimates
  from the tube's geometry is not a declaration:
  - closed path, passive gases (CO2, CH4, N2O): `[nominal − 2 s, nominal
    + 2 × |nominal| + 0.3 s]`, floored at 0 s unless a nominal is
    declared, of either sign. A closed path cannot see the air before the
    sonic does; a declaration says where the records place the gas, and an
    artificial shift in the data can place it anywhere, so the floor goes
    (DESIGN.md D38). The
    transit time is volume over flow, so a flow fallen to a third (a
    clogging filter, a wearing pump) triples it; the 0.3 s keeps the
    window open where the nominal is small or unknown.
  - closed path, sorbing species (H2O, NH3): `[nominal − 2 s, nominal + 10
    × |nominal| + 0.3 s]`, floored the same way. The gas is held on the
    tube walls longer the more humid the air: at BE-Dor in autumn 2024
    the default assessment's H2O windows run from 0.15–0.75 s at RH
    50–60 % to 1.25–4.65 s at RH 90–100 %, where CO2's is −0.10 to 0.50 s.
  - open path: centred on the nominal, `nominal ± (2 × max(|nominal|, 0.3
    s) + 0.3 s)`, so `±0.9 s` round 0 when the nominal is 0. The lag is
    the separation between the two paths crossed at the wind's speed: its
    sign follows the wind's direction across the separation and it grows as
    the wind along it weakens; a declared nominal moves the window by the
    records' offset and never narrows it.
  - The window the time-lag assessment found is floored at 0 s on a closed
    path by the same rule.

  A covariance peak on the window edge is a slope whose true peak lies
  outside the window, so it is not taken as a lag: the gas falls back to
  the nominal lag (`covmax`) or the assessed one (`optimized`); what
  happened is recorded per gas as `TIMELAG_METHOD_<VID>` (`covmax` /
  `default`).
- `raw.compensate_timelag.inherit_from` (string, optional)
  A species, e.g. `CO2`. Every non-sorbing gas measured by the same
  analyser as that species takes the species' lag instead of searching on
  its own signal (gases drawn through one line and cell share the transport
  delay, and the CO2 flux makes the search reliable where a CH4 or N2O flux
  does not). Sorbing species never inherit. Recorded as
  `TIMELAG_METHOD_<VID> = inherited` and `TIMELAG_DONOR_<VID>`.
- `raw.compensate_timelag.inherit_refine_s` (float, default 0)
  With `inherit_from`: refine the inherited lag by covariance maximisation
  within ± this many seconds of the donor's lag (`inherited_refined` when the
  peak is inside that window, else the donor's lag as is).
- `raw.compensate_timelag.sorbing_first_look_s` (float; the reduction's
  recipe sets 20, a project leaves it unset)
  Set, every gas gets a *first look*, recorded as `TIMELAG_FIRSTLOOK_<VID>`
  (NaN on the edge) with its covariance `TIMELAG_FIRSTCOV_<VID>`: a sorbing
  gas (`sorbing` in `species.ini`: H2O, NH3, ...) on an analyser that is not
  open path is searched from the sorbing window's lower bound up to this lag
  instead of in that window; any other gas in its physical window, as
  `covmax` searches it. The reduction then fits the time-lag assessment to
  the record's first looks and decides each slot inside each gas's window --
  per RH class where the gas has classes, its overall window otherwise
  (`optimized` / `optimized_default`, `TIMELAG_CLASS_<VID>`; recipe v34 for
  sorbing gases, fluxit-156; v39 for every gas, fluxit-182). A gas the
  assessment does not resolve keeps its first look.

**optimized keys** (`fluxit assess timelag`; design:
`docs/design/timelag-optimisation.md`):

`optimized`, the default, is time-lag optimisation: the reduction's per-slot
covmax lags (`timelag_*` summary columns, recipe ≥ 7; a gas's first look,
`timelag_firstlook_*`, recipe ≥ 34 for a sorbing gas on a closed path, ≥ 39
for every gas) are reduced by
`fluxit assess timelag` to, per gas — and per RH class for a sorbing species
on a closed path; an open path has no tube to sorb on and no classes — a
typical lag (median) and a plausibility window (low/high percentiles,
widened to a minimum half-width), from the half-hours whose flux is strong
enough to vote (`min_flux_<species>`). At process time covmax searches only
inside that window and falls back to the typical lag, not the nominal one.

Why it is the default: the window is the data's. A lag of 0 is never right
(the gas reaches the analyser a transit time or a separation after w
reaches the sonic). A nominal from geometry drifts with the flow and, for a
sorbing gas, with humidity. A wide window searched half-hour by half-hour
finds the noise's peak whenever the flux is weak, many at night and in humid
weather. The record's own strong-flux lags bound where the lag actually
lies, per gas and humidity class, and where a half-hour's peak is not
inside it, the lag the record measured stands in.

The assessment is the station's,
`<store>/ec/assessment/<seconds>/<name>/timelag_assessment.json` at the
project's averaging period (DESIGN.md D23); a pipeline that names none uses
the one named `default` (made by onboarding's reduce) and, when that is
missing, computed with other settings or on another reduction (another
recipe or averaging period), fits its own before `process` as a new
assessment named `run-<UTC moment>` (D33). Per gas the slot
records `TIMELAG_CLASS_<VID>` (`all`, or `rh<lo>-<hi>`) and
`TIMELAG_METHOD_<VID>` (`optimized` / `optimized_default`); a gas the
assessment could not resolve gets plain `covmax`.

A user's version of the assessment — any of these knobs, through `fluxit
assess timelag [--name N]`, `run` or a UI — is fitted from the stored
reduction only: the summary and, with a `reach_s`, the stored
cross-correlations (`correlations/`). It never reads the high-frequency data
and never reduces again (`timelag-optimisation.md` decision 12).

- `raw.compensate_timelag.optimized.min_slots` (int, default 30)
  Votes needed to resolve a gas or an RH class. An RH class with fewer is
  pooled into the nearest resolved drier class (with none drier, the
  nearest resolved one): that class's window is fitted over both classes'
  votes and serves both, and the assessment records it under
  `pooled_classes` (`{"rh60-70": "rh50-60"}`). With no class resolved, the
  gas's overall statistics serve every class. (`min_runs` until
  2026-09-22; the old name is refused, not defaulted.)
- `raw.compensate_timelag.optimized.low_pct` / `high_pct` (float, default 10 / 90)
  Percentiles of the peaks that bound the window.
- `raw.compensate_timelag.optimized.min_half_width_s` (float, default 0.3)
  The window always spans at least ± this around the median.
- `raw.compensate_timelag.optimized.rh_class_width` (float, default 10)
  RH class width in % for sorbing species (must divide 100).
- `raw.compensate_timelag.optimized.peaks_only` (bool, default true)
  Use only slots whose covariance peak was inside the search window.
- `raw.compensate_timelag.optimized.start` / `end` (UTC timestamps, optional)
  Restrict the slots the assessment uses.
- `raw.compensate_timelag.optimized.reach_s` (float, s, optional; unset = as
  far as the reduction looked)
  How far from zero a lag may be; at most 20 s, the reach of the stored
  cross-correlations, and more than 0 (anything else is refused). A slot
  whose peak lies beyond it — or whose first look sat on its window's edge —
  is sought again inside it in the stored cross-correlations before the
  time-lag compensation: from the window the first look searched (for a
  sorbing gas on a closed path, from the sorbing window's lower bound; for
  any other gas, its physical window) cut at ± the reach. A peak strictly inside is the slot's lag; on the range's
  edge, or with no correlation stored, the slot does not vote. Beyond ±2 s
  the stored correlations are every 8th sample (0.4 s at 20 Hz), so a peak
  found again there is placed to that grid.
- `raw.compensate_timelag.optimized.min_flux_<species>` (float ≥ 0, optional;
  `<species>` in lower case, any species of `species.ini`: `min_flux_h2o`,
  `min_flux_co2`, ...; unset = the spectral assessment's own minimum)
  A half-hour whose flux |`cov_w_<VID>`| is below this does not vote for
  the species' window; one without a stored flux does not vote either.
  Below a few W m⁻² of LE or a µmol m⁻² s⁻¹ of CO2 the cross-correlation's
  peak is as often the noise's as the lag's, and such half-hours, many at
  night and in humid weather, spread a window to the edge of the search.
  Unset, a gas votes with the minimum the spectral assessment screens its
  half-hours with, read from there (`min_cov_w_gas` and its per-gas
  overrides): 4.8e-8 for CO2 (≈ 2 µmol m⁻² s⁻¹), 1.1e-5 for H2O (|LE| ≈
  20 W m⁻²), 2.4e-10 for CH4 (≈ 10 nmol m⁻² s⁻¹), 2.4e-11 for N2O (≈ 1 nmol
  m⁻² s⁻¹) and for any other gas — for each a flux a few times a fast
  analyser's half-hourly noise on it, so that a voting half-hour has a real
  covariance peak. `0` lets every half-hour with a peak vote.
  The unit is the reduction's `cov_w_<VID>`: mol mol⁻¹ m s⁻¹ for a mixing
  ratio or mole fraction, mol m⁻² s⁻¹ for a molar density (× ≈ 41.6 mol m⁻³
  of air near sea level at 20 °C turns the first into the second). The
  defaults above are kinematic; for a molar density (an open path) the
  default is multiplied by the median of the reduction's own
  `dry_air_molar_density` (41.57 mol m⁻³, 101 325 Pa and 20 °C, when it
  holds none), so it stands for the same flux on either path. A value set
  here is taken as it is, in the column's unit. A gas is
  compared at its first look's own peak (`timelag_firstcov_<VID>`), not at
  the lag its window then applied, so its votes do not move with the
  windows. The default assessment made at
  onboarding votes with the defaults. A `min_flux_` key naming no species of
  the registry in lower case is refused.
- `raw.compensate_timelag.optimized.assessment_path` (path, optional)
  Read the assessment from here instead of the station's in the store.
- `raw.compensate_timelag.optimized.assessment` (string, optional)
  The name of the station's time-lag assessment this pipeline uses, at its
  averaging period (the Assessments page, or `fluxit assess timelag --name
  <name>`). `run` stops, saying so, when the store holds none by that name,
  and uses it as it is when it was made on a reduction the store no longer
  holds (D33); this pipeline's `optimized.*` settings are not applied to
  it. Unset, `run` uses `default` when it serves this pipeline's settings
  and otherwise fits its own as a new `run-<UTC moment>` assessment.
- `raw.compensate_timelag.optimized.period_breaks` (comma list of ISO dates or timestamps, default empty)
  Days on which the user says a lag changed: what `fluxit assess changes`
  proposed and the user confirmed (a tube shortened, a flow changed, a
  line that stopped sorbing). A date is that day's local standard midnight;
  a timestamp is UTC. The assessment then fits its statistics per period
  (also cut where the metadata of the sonic or of an analyser changes) and
  `optimized` takes the period's; the whole record's stand in where a
  period leaves a gas unresolved. Nothing in the store is touched, and
  changing the list refits on the next `process`.

**vitale_pw / vitale_pwb keys:**

Based on Vitale, Fratini et al. (2024) "A pre-whitening with block-bootstrap
cross-correlation procedure for temporal alignment of data sampled by eddy
covariance systems". Env. Ecol. Stat. 31:219-244.

Both methods always use W and T_SONIC from the current sonic anemometer,
evaluating 4 variable combinations (scalar×{W,T} × AR fitted on {scalar,ref})
and selecting the one with the strongest cross-correlation at the detected lag.

- `raw.compensate_timelag.vitale.max_lag` (float, default 10.0)
  Search window in seconds (±max_lag).
- `raw.compensate_timelag.vitale.n_boot` (int, default 99)
  Number of block-bootstrap replicates. Only used by `vitale_pwb`; ignored
  by `vitale_pw`.
- `raw.compensate_timelag.vitale.smoothing_width` (int, optional)
  Moving average width for smoothing bootstrap CCFs.
  Default: `int(sampling_freq / 2 + 1)`, following the paper's recommendation.

Stationarity is assessed per-series via the Breitung (2002) non-parametric
variance ratio test. If any series is non-stationary, all three are differenced
before AR fitting. AR order is selected by AIC via Yule-Walker.

**custom keys:**

- `raw.compensate_timelag.custom_callable` (string, required for `custom`)
  Dotted path to callable: `module.func`.
- `raw.compensate_timelag.custom_extra_path` (string, optional)
  Extra `sys.path` entries separated by `;` and/or the platform path separator.

### QC test battery

- `raw.run_qc_tests` (string, default `vitale20`)
  `none`/`off`/`skip` turns the battery off; any other value runs
  `raw.run_qc_tests.tests`. `vitale20` is the conventional value.
- `raw.run_qc_tests.tests` (string, optional)
  Comma-separated subset of the registry (see `qc_tests/__init__.py`);
  default is the full battery. `custom` among them runs
  `raw.run_qc_tests.custom_callable` as one more test, which is the only way
  a custom QC callable is called.
- `raw.run_qc_tests.custom_callable` (string, required when `tests` names
  `custom`)
  Dotted path to a callable with the tests' signature,
  `(cfg, md, d, res) -> (cfg, md, d, res)`.
- `raw.run_qc_tests.custom_extra_path` (string, optional)
- `raw.run_qc_tests.custom_phase` (string, default `post_timelag`)
  When the custom test runs: `pre_interp`, before gap filling, or
  `post_timelag`, after time-lag compensation.
- `raw.run_qc_tests.failure_policy` (string, default `fail`)
  `fail`, `skip`, or `warn`.
- `raw.run_qc_tests.scale_estimator` (string, default `qn`)
  Robust scale behind the HF5/HF10/HD5/HD10 threshold counts:
  `qn` (Rousseeuw–Croux, the Vitale et al. 2020 / RFlux behaviour — exact, via the
  compiled kernel `qc_tests/_qn.pyx`, faster than `robustbase::Qn`), `tau`
  (Yohai–Zamar τ-scale, `robustbase::scaleTau2` semantics, a few O(n)
  passes), `qn_dec8` (exact Qn on every 8th sample, same estimand, cheaper),
  or `mad`. Changes QC *statistics/flags only* — never a data
  value. Applies to `process`; the reduction recipe pins its own estimator
  regardless (exact `qn` since recipe v6; `qn_dec8` in v3–v5 — see
  `REDUCTION_RECIPE_VERSION` in `reduce.py`). Evidence for the alternatives:
  `docs/evidence/2026-09-06-qn-study.md`; for the kernel:
  `docs/evidence/2026-09-11-qn-kernel.md`.
- `raw.run_qc_tests.ipt.columns` (string, optional)
  Override of the per-variable (IPT) column set.
- `raw.run_qc_tests.ipt.detrend` (bool, default false)
  Linear-detrend fluctuations before HF/HD (RFlux's `detrend=TRUE`).
- `raw.run_qc_tests.lsr.max_lag` (int, default 25)
  The largest lag, in samples, of the cross-correlations the LSR test
  compares.
- `raw.run_qc_tests.<test>.fmr_skip` / `.lgd_skip` (float, default 15 / 180)
  For `lsr`, `m98`, `n0` and `cov_ws`: the test is not run on a slot whose
  FMR (%) or LGD (s) is above these, as in RFlux's `qcStat`.

Other keys:
- `raw.adjust_anemometer_coordinates` (bool) — **ignored** since fluxit-063.
  The sonic's coordinate adjustment from its metadata (`wformat`, `wref`,
  the user's `offset_u/v/w`, the model's axis and north convention) is a
  fact about the instrument and always runs, in processing as in the
  reduction. A project that sets the key false gets one warning that it is
  ignored; unset or true says nothing.
- `WBOOST_APPLIED` in the output is 0 on every row: FluxIT applies no Gill
  w-boost correction. The column is EddyPro's echo and stays for the schema;
  it no longer mirrors `raw.adjust_anemometer_coordinates`.

Note: `raw.*` keys are used when comparing configs for reuse.

## [plugins.r]

Global settings and hook mappings for R steps.

- `failure_policy` (string, default `fail`)
  `fail` (raise `RuntimeError`), `skip` (log at ERROR and continue with the last
  good frame) or `warn` (log at WARNING and continue with the last good frame).
  Applies to a step that exits non-zero, times out, **or** exits cleanly without
  writing its output file. Note this is a single global policy — unlike
  `plugins.python`, it is not settable per hook.
- `keep_intermediates` (bool, default true)
  Keep temporary R input/output files.
- `tmp.dir` (path, default `./out/tmp`)
  Base folder for R step inputs/outputs.

Hook mappings:

Maps a group key to a comma-separated list of R step names.
Example:
```
[plugins.r]
after_despike_raw_data = normalize, gapfill
```

Known group keys: see [Hook points](#hook-points). `after_statistics` is
**not** available to R plugins — the other fourteen are.

## [plugins.r.step.<name>]

Each step in `[plugins.r]` needs a section:
- `enabled` (bool, default true)
- `script` (path, required)
- `timeout_sec` (int, default 120)

## [plugins.python]

Python plugin hooks by group key:
- `plugins.python.<group_key>` (string, required)
  Comma-separated dotted callables or step names.
- `plugins.python.<group_key>.extra_path` (string, optional)
  Extra `sys.path` entries separated by `;` and/or the platform path separator.
- `plugins.python.<group_key>.failure_policy` (string, default `fail`)
  `fail` (re-raise), `skip` (continue silently), or `warn` (print
  `[plugin warn] <dotted>: <error>` and continue).

**There is no timeout.** Unlike R steps, a Python plugin is a callable executed
**in-process, inside the slot worker**. A plugin that blocks — an infinite loop,
a network call with no timeout of its own — blocks that worker indefinitely, and
neither the pool nor the failure policy can recover it; the run stalls with no
error. `failure_policy` only covers plugins that *raise*. If a plugin can block,
it must impose its own timeout, or be written as an R step (which gets
`plugins.r.step.<name>.timeout_sec`, default 120 s) or as a separate process.

## [plugins.python.step.<name>]

Optional per-step Python configuration when using step names in
`plugins.python.<group_key>`:
- `callable` (string, required)
  Dotted path to callable: `module.func`.
- `enabled` (bool, default true)

Group keys are the same as for `plugins.r` (see above).

## [reuse]

The statistics reuse cache: a slot's raw-phase statistics, written by every
run, that a later run with the same raw phase starts the flux phase from
instead of re-reading the high-frequency data (DESIGN.md, D12; the module
`fluxit.reuse`). Validity is equality of two fingerprints and nothing else:

- the **cache identity**, constant across a run's slots, names the cache's
  folder: the raw pipeline's version (`RAW_PIPELINE_VERSION`,
  `steps/raw/pipeline.py`, bumped when a raw step changes behaviour under
  unchanged settings), the resolved `raw.*`, `time.slot_minutes`, `units.*`,
  `plugins.*`, `biomet.*` and `variables.*` settings, the drift correction's
  `onboarding.air_temperature_tolerance` and
  `flux_computation.air_temperature_sonic_fallback`, the random uncertainty's
  `flux_computation.random_uncertainty` and its sub-keys (a raw step: its
  estimates are in the entry, so turning it on recomputes every slot), the
  species registry and the instrument registry as parsed. A folder holds an `identity.json` with those
  parts in the clear, so a mismatch is explained, not merely reported;
- the **slot fingerprint**, one per entry: the identity, what the slot's data
  is (a store slot's reduction fingerprint, a raw file's hash), the slot's
  resolved metadata, its day verdicts where the raw phase reads them,
  and the content of the time-lag assessment (under an optimized time lag)
  and the planar-fit assessment (under a planar-fit tilt correction) the raw
  phase applies: a refitted assessment, or the station's default refitted by
  a re-reduction, recomputes every slot. An entry is reused only when this
  run computes the same one for the slot.

A run writes its cache to `<store>/ec/cache/<identity>/` (from a store) or
`<output_dir>/reuse_cache/<identity>/` (from raw files), one `<timestamp>.json`
per slot. Reading is on by default (fluxit-216): an entry is reused only when
its fingerprint is the one this run computes for the slot, so reading it can
only give the statistics the run would compute itself.

- `enabled` (bool, default true)
  Read the cache of this run's identity under the root it writes to: a run
  from a store reuses what earlier runs with the same raw phase left in the
  store. `false` recomputes every slot's raw phase (the cache is still
  written).
- `prior_results_folder` (path, optional; runs from raw files only)
  For a run from raw files, read the cache of this run's identity under this
  folder instead -- a cache root, or a prior run's output folder (its
  `reuse_cache/`): such a run writes beside its own output, so a run into a
  new output folder reaches an earlier one's cache only this way. A relative
  path resolves against the project INI's folder, like every other. Sets
  reading on by itself. A run from a store ignores the folder and reads the
  store's `ec/cache`, where every run of the store writes, saying so once in
  the log (fluxit-122); the key still turns reading on there.

Before a run, `fluxit.assess_api.reuse_status(store_dir, project)` says how
many of the project's slots have an entry in the store's cache that the run
would reuse, of how many, whether the project reads the cache (`enabled`) and,
when none, why in words: no run has written one yet, the caches there are of
other raw-phase settings (and which settings differ), the slots' data or
metadata changed since, or a pinned `identity`. It counts for `fluxit run`:
when the project's reduction is missing or out of date and the raw phase
reads an assessment the store chooses (the station's default time-lag or
planar-fit assessment, which the run's reduce fits again), it counts none
and says the reduction comes first; a project that names its assessment,
or reads none, is counted as usual (fluxit-184).
- `identity` (string, optional)
  A guard: when it differs from this run's identity nothing is reused and the
  warning names both. Pinning is naming an identity; it never selects a
  cache of another one.

A slot whose fingerprint moved is reprocessed and the log says so, once per
run with the count and per slot at DEBUG. A cache written before the identity
existed (entries straight under `reuse_cache/`, before 2026-10-19) is refused
as stale with one warning; a root holding caches of other identities says
which parts differ. The flux-phase settings (`flux_computation.*`, `output.*`,
`io.*`, `reuse.*`) are free to differ between the runs: that is what the
cache is for. Evidence: `evidence/2026-10-19-reuse-cache-identity.md`
(the timings), `evidence/2026-10-07-reuse-cache-fingerprint.md` (the per-slot
half).

## [logging]

- `mode` or `level` (string, optional)
  Accepts: `debug`, `info`, `warning`, `error`, `critical`,
  plus aliases: `dev`, `prod`, `production`, `deploy`.

## [compatibility]

- `mode` (string, default `native`)
  `eddypro` or `native`; anything else is `native`. Sets the default of each
  EddyPro-parity behaviour of the Fratini et al. 2012 assessment -- `selection`,
  `railed_bandpass`, `degraded_cov` (see [flux_computation]) -- and each stays
  overridable by its own key. `compatibility.compatibility_manifest` reports
  what the mode set and what was overridden.

## [flux_computation]

- `compensate_density_fluctuations` (bool, default true)
  Enable WPL density corrections for open-path gas analysers.

### Spectral corrections (high-frequency losses)

- `correct_spectral_attenuations` (string, default `in_situ`; `none` for a
  run with no reduction over its averaging period, H and TAU then still
  corrected by the anemometric key's `moncrieff97`)
  `none`, `moncrieff97` (`moncrieff`), `massman00` (`massman`), `in_situ`.
  `in_situ` is the in-situ method, named for none of its parts, which keep
  their own papers (DESIGN.md, *In-situ spectral corrections*): the direct
  per-half-hour factor on the measured w'T' cospectrum and its low-flux
  fallback (Fratini et al. 2012), the transfer function fitted to ensemble
  spectra and the RH-dependent cut-off of sorbing gases (Ibrom et al. 2007),
  the fitted white-noise term (`hf_noise_method = psa_a21`, Aslan et al.
  2021), the cospectral approach (Peltola et al. 2021) and the separation term
  (`horst_lenschow09`, Horst & Lenschow 2009).
  Off is any of every step's off words: `none`, `off`, `skip`, `false`,
  `no`, `0` or empty. Any other value is an unknown method, handled as fluxit
  handles every unknown method, warn and skip (DESIGN.md D31): each gas it
  names is published uncorrected with the reason `unknown_method`, and the
  run log says the key and the value once per variable. A per-variable or
  anemometric key with an unknown value does the same to its own fluxes.
  With a correction on, a flux whose factor is missing (for any reason: a
  gas the assessment leaves out, no cut-off, no assessment, no stability for
  the half-hour) is published uncorrected: factor 1, every other correction
  still applied. The run log warns once per flux and reason, and the
  half-hour reads `uncorrected` in `<FLUX>_SCF_PATH` with the reason in
  `<FLUX>_SCF_PATH_REASON` (DESIGN.md D28). A corrected half-hour reads its
  path there too: `direct` or `ibrom` in situ, the method's name
  (`moncrieff97`, `massman00`) with the reason `analytic` otherwise. It is the method of every gas
  variable that names none of its own (below).
- `correct_spectral_attenuations.method.<GAS>@<instrument>` (string, optional)
  One gas variable's own method, with the same values: `.method.CO2@B =
  in_situ` corrects the CO2 of analyser `B` in situ while every other gas
  keeps the run-wide method (DESIGN.md D29). The variable is the gas at its
  instrument, written as the metadata's VID (`CO2_MOLE_FRACTION@B`) or the
  gas alone (`CO2@B`), in any case; the form is not part of it, since the raw
  phase converts a molar density or a mole fraction before the flux. Two
  analysers of one gas may take different methods. Empty is absent; a name
  that is no declared gas at an instrument is warned about and not read.
  - The store, the spectral assessment and the slot cospectrum are needed when
    any variable uses in_situ, the run-wide method or a variable's own. The
    assessment still fits every gas, so a variable's method can change
    without refitting it; each method's own `.moncrieff97.*` / `.in_situ.*`
    keys, `low_frequency` and `failure_policy` are shared by every flux.
  - A gas whose method is off has no `<FLUX>_SCF` and is not marked
    `uncorrected`; its `_UNCORR` and `_STAGE2` equal the flux.
  - With any per-variable key set, or the anemometric key below, every flux
    also says its method in `<FLUX>_SCF_METHOD` (`none`, `moncrieff97`,
    `massman00`, `in_situ`). `SPECTRAL_CORRECTION_METHOD` stays the run-wide
    method's EddyPro code.
  - A mixed run couples fluxes on purpose: H2O's method moves FH2O, LE and
    ET, and through them H's humidity correction, every open-path gas's WPL
    term and the published ZL, L and USTAR; CO2's moves FC alone.
- `correct_spectral_attenuations.anemometric` (string, default: follows the
  run-wide method's switch)
  H's and TAU's method: `moncrieff97` (`moncrieff`), `massman00` (`massman`)
  or `none` (DESIGN.md D30). The sonic's fluxes need no in-situ method and are
  always corrected analytically, whatever the gases take. Unset, it is
  `moncrieff97` when the run-wide method is on, whichever it is, and `none`
  when it is off; so a run-wide `in_situ` or `massman00` corrects H and TAU
  with Moncrieff's chain, as EddyPro's every method but `massman_00` does.
  - `moncrieff97` is EddyPro's anemometric chain (Kaimal cospectrum, the
    sonic's transfer function squared); `massman00` is Massman (2000)'s
    closed form with EddyPro's momentum time constants for both H and TAU,
    sqrt((l_h/2.8U)² + (l_v/5.7U)²), not Massman's l_w/8.4U for H.
  - H and TAU need z, U and z/L for the half-hour, and no air temperature
    (that gate is the gas tube's): with no TA the gases go uncorrected and
    H and TAU are still corrected. Neither carries an in-situ path label.
  - `low_frequency = analytic` multiplies its high-pass factor into H's and
    TAU's moncrieff97 factors as into every moncrieff97 gas's. A massman00
    factor holds its own high-pass and takes none (DESIGN.md D32).
  - `ep2fluxit` writes `anemometric = massman00` for an EddyPro `massman_00`
    project.
- `correct_spectral_attenuations.failure_policy` (string, default `fail`)
  `fail`, `skip`, or `warn`. Under `skip` and `warn` a failed correction
  leaves the slot's fluxes uncorrected, marked as above (`not_computed`).
- `correct_spectral_attenuations.low_frequency` (string, default `none`)
  `analytic` (alias `moncrieff04`) applies the analytic high-pass correction
  of block averaging and detrending, EddyPro's `lf_meth = 1`; anything else
  is none. It multiplies into the moncrieff97 and in_situ factors only:
  Massman (2000)'s closed form holds the block average and the detrending in
  its own terms whatever this key says, as EddyPro's `massman_00` does, so a
  massman00 flux is the same under either value (DESIGN.md D32).
- `correct_spectral_attenuations.moncrieff97.diffusivity` (string, default
  `massman98`)
  The gas diffusivity in the tube transfer function: `massman98` (Massman
  1998's table) or `fuller66` (Fuller et al. 1966, scaled by pressure; a slot with
  no pressure falls back to `massman98`). The pressure is the EC pressure
  thermodynamics takes (the sonic's `PA@<handle>`, then any instrument's,
  where `pressure_tolerance` keeps it), else the estimate from the site
  elevation; a biomet pressure is not read here.
- `correct_spectral_attenuations.moncrieff97.grid_nfreq` / `grid_fmin` /
  `grid_fmax` (default 500 / 1/7200 Hz / 10 Hz)
  The frequency grid the corrections integrate on, the high-pass correction
  included.
- `correct_spectral_attenuations.in_situ.deconvolve_w_ts` (bool, default `false`)
  Optional deconvolution, before the in_situ integration, of the measured w'Ts' cospectrum.
  Mirrors EP's `add_sonic_lptf=true` combined with `lf_meth=analytic`.
  When `true`, the binned Co_wTs is divided by a band-pass TF for the
  w-Ts pair (sonic dynamic response × vertical & horizontal path
  averaging × HP from current detrending) before BPCF integration.
  Tends to raise BPCF slightly because the high-frequency tail of Co_wTs
  is restored before the gas TF is applied.  LI-7550 BA/ZOH analog
  filters and the gas-side experimental low-pass are deliberately not
  included in this v1 (analyser-specific or gas-specific edge cases).

- `correct_spectral_attenuations.in_situ.horst_lenschow09` (string, default `none`)
  Optional additional sensor-separation correction (Horst & Lenschow 2009,
  BLM 130:275-300). Applied as a multiplicative ADDCF on top of the
  in_situ BPCF for gas fluxes only — never for sensible heat. Modes match
  EP's `horst_lens` setting:
    - `none` — no extra correction (default).
    - `full` — applies streamwise (x), cross-stream (y), and vertical (z)
      separation corrections.
    - `cross_and_vertical` — y and z only; recommended for closed-path
      systems where streamwise effects are small.
  Requires GA `offset_east`, `offset_north`, `offset_vertical` and the
  slot's wind direction. The separations are entered against magnetic
  north, so they are projected on the magnetic direction (`tu["WD_MAG"]`),
  not on the reported `WD` (DESIGN.md D16).

- `correct_spectral_attenuations.in_situ.assessment_file` (path, optional)
  Read the assessment from here instead of the station's
  `<store>/ec/assessment/<seconds>/<name>/spectral_assessment.json`.
- `correct_spectral_attenuations.in_situ.assessment` (string, optional)
  The name of the station's spectral assessment this pipeline uses, at its
  averaging period (the Assessments page, or `fluxit assess
  spectral-attenuations --name <name>`). `run` stops, saying so, when the
  store holds none by that name, and uses it as it is when it was made on a
  reduction the store no longer holds (D33); this pipeline's in_situ
  assessment settings are not applied to it. Unset, `run` uses `default`
  when it serves this pipeline's settings and otherwise fits its own as a
  new `run-<UTC moment>` assessment. The `default` is cospectral
  (fluxit-189): a pipeline under the default time-lag setup uses it as it
  is; one under another setup is refused it as a named one would be, the
  log says so in words ("The station's default spectral assessment (30 min)
  is a cospectral (csa) fit, and the time-lag setup it was fitted under is
  not this pipeline's: ...") and the run fits its own under its own lags.
  A cospectral (`tf_source = csa`) one
  is refused, with what differs in words, unless this pipeline's time-lag
  setup (method, nominal and inherited lags, the time-lag assessment) is
  the one it was fitted under; a psa one goes with any (DESIGN.md D33).
- **A fit that finds no roll-off** (its cut-off railed: `no_rolloff`,
  `unrepresentable`, `unresolved`), under `railed_bandpass = optimal`: a
  species whose `species.ini` says `no_rolloff = analytic` (CO2, H2O, CH4,
  N2O) takes Moncrieff et al. (1997)'s factor from the analyser's path,
  separation, response time and, on a closed path, tube; `<FLUX>_SCF_PATH`
  is `moncrieff97` and `<FLUX>_SCF_PATH_REASON` the fit's reason. Without
  one of those figures (or air temperature), and for every other species
  (NH3 and the rest: `unity`), the factor is 1.0 with the path `direct` and
  the fit's reason; so is a closed path's H2O (or any sorbing gas) in an RH
  class whose fit found no roll-off, whatever the fc(RH) model gives at its
  RH (fluxit-254, fluxit-257). The Campbell TGAs carry path length, cell
  bore, response time and `cell_pressure` in the registry: Ben Conrad's
  (Campbell Scientific) figures, to be validated, with the TGA300's bore and
  the cell pressure of every TGA but the TGA200A (Campbell's published
  3.1 kPa) as placeholders (fluxit-263, fluxit-269). The registry leaves the
  path length or the response time blank for the other closed-path CH4/N2O
  analysers it names (LGR, Picarro, Aerodyne QCL, MGA-GP) and for the
  HT8500/HT8600; those keep 1.0 until their metadata declares them.
- `correct_spectral_attenuations.in_situ.selection` and `railed_bandpass`
  (`eddypro` | `optimal`), `degraded_cov` (`eddypro` | `native`)
  The EddyPro-parity behaviours; unset, they follow `compatibility.mode`.
  The reduction reads none of them (fluxit-120): it stores both
  degraded-covariance variants, fluxit's own as `degH_*` and EddyPro's as
  `degH_ep_*`, and the Ibrom fit takes the one `degraded_cov` names, so
  changing it re-fits the assessment and never re-reduces the store.

**Spectral assessment knobs** (`fluxit assess spectral-attenuations`, all
under `flux_computation.correct_spectral_attenuations.in_situ.`; defaults
are `SpectralAssessmentConfig`'s, `steps/flux/spectral_assessment.py`, where
each is commented). Which transfer-function convention the correction
applies, and why it depends on the time-lag method:
`docs/design/cospectral-tf-and-timelag.md`.

| key | default | what it does |
|---|---|---|
| `tf_source` | `csa` | fit the TF to cospectra (`csa`, forces the Peltola H·H_p fit) or to power spectra (`psa`). The default since fluxit-189 (`DEFAULT_TF_SOURCE`): the reduction stores every gas's cospectrum at the default time-lag setup's own lag, so the station's `default` assessment is a cospectral fit to them as stored. A cospectral fit holds only under the time-lag setup it was fitted under (see `assessment` above); a power-spectral one under any |
| `hf_noise_method` | `psa_a21` | white-noise handling in the fit: `psa_a21` (Aslan et al. 2021, fitted), `linear` (EddyPro), `none` |
| `hfn_fmin` | `1.0` | Hz; lower edge of the noise estimate for `linear` |
| `ensemble_method` | `mean` | per-class ensemble: `mean` (EddyPro) or `median` (outlier-robust). BE-Dor vs EddyPro, 2026-09-12: neither closer overall (fc within 1-17 % either way); DE-Geb 1 week: the mean railed CO2 at the 100 Hz bound where the median gave 0.28 Hz. A class the `fc_rh_n_min_top` guard pools into the one below takes its half-hours with it, so either ensemble is over every half-hour the class counts |
| `unbin` | `true` | replicate each log bin by its FFT-line count before fitting (EddyPro) |
| `adaptive_fmax` | `false` | lower the upper fit frequency where the ratio is noise-dominated |
| `min_samples_per_class` | `20` | intervals needed to fit a class |
| `min_samples_per_bin` | `3` | contributing intervals needed for a bin to enter the fit |
| `classification_mode` | `static` | `static` classes, or `rolling` windows of `window_days` stepped by `step_days` (`30`, `7`). Either way each sorbing gas on a closed path is fitted in RH classes and corrected with its own fc(RH) model, per window in `rolling` (`sorbing_fc_periods` in the assessment file). A sorbing gas on an open path (an LI-7500A's or an IRGASON's water vapour) has no walls to hold it, so it is fitted as CO2 is, in the month classes, and its fit read as CO2's (fluxit-254) |
| `fc_rh_fit` | `log_lnis` | form of the H2O fc(RH) model; `fc_rh_n_min_top` (`30`) guards its highest-RH class |
| `min_ustar` / `max_ustar` | `0.1` / none | m/s; interval selection |
| `min_cov_w_Ts` / `max_cov_w_Ts` | `0.02` / none | K m/s; interval selection on the sonic flux |
| `min_cov_w_gas` / `max_cov_w_gas` | `2.4e-11` / none | interval selection on the flux of every gas without a bound of its own below (mol/mol m/s; × 41.6 mol/m³ of air gives mol/m²/s, so 2.4e-11 ≈ 1 nmol/m²/s, N2O's minimum: an unknown gas's flux has no known scale, and a minimum too high for it leaves it no half-hours at all). A molar-density (open-path) gas's covariance is a flux in mol/m²/s, so for it both bounds, and the per-gas ones below, are multiplied by the median dry-air density of the half-hours assessed (the summary's `dry_air_molar_density`; 41.6 mol/m³ when it holds none) before they are compared |
| `max_hf5_pct` | `4.0` | % of samples beyond 5σ; interval selection |
| `skip_qc` | `false` | bypass every interval-selection threshold above |
| `quality_gate` | `off` | quality gate after Vitale et al. (2020) on the reduction's QC statistics: stationarity after Mahrt (1998) on H and on the gas's own flux (moderate error above a ratio of 2, severe above 3), integral turbulence characteristics after Foken & Wichura (1996) on w (moderate above 30 %, severe above 100 %), the thresholds `clean_fluxes` applies. A half-hour takes its worst class; a statistic the slot could not assess counts as severe. `off`; `no_error` keeps no-error half-hours only; `no_or_moderate_error` also keeps moderate ones. Any other value is refused |
| `snr_gate` / `snr_min` / `snr_noise_octave` | `false` / `3.0` / `0.5` | reject intervals whose gas spectrum is noise-dominated near Nyquist |
| `min_un_H` / `min_un_LE` | `20` / `20` | W/m²; below these Level-0 fluxes the correction takes the Ibrom branch |
| `segment_boundaries` | none | comma-separated timestamps; a rolling window never looks back past one |
| `fit_range` | `0.005,2.0` | the fit's frequency range, `low,high` in Hz, for every gas without its own `fit_range.<gas>` |
| `fit_range.<gas>` | `fit_range` | per gas, in lower case: the fit's frequency range, `low,high` in Hz |
| `gases` | every gas | comma-separated species names (any case): the gases the assessment fits. Every gas analyser's gases are there, each taken from its own analyser in the form its flux is computed from on that analyser's path; a species two analysers measure is taken from the first of them in the metadata. A gas left out gets no fit and no factor, the assessment's `notes` say so, and the correction declines it (`no_fc`): its flux is published uncorrected, marked `uncorrected` in `<FLUX>_SCF_PATH`. A name `species.ini` does not declare is refused; empty is absent |
| `month_class.<month>` | one class | per month, 1-12: the class of the ensembles of every gas not fitted in RH classes (the non-sorbing gases, and a sorbing gas on an open path); a month left out is class 0 |
| `min_un_gas_flux.<gas>` | 2e-6 | per gas: the flux, mol/m²/s, below which the correction takes the Ibrom branch; H2O uses `min_un_LE` |
| `min_cov_w_gas.<gas>` / `max_cov_w_gas.<gas>` | `co2` 4.8e-8, `h2o` 1.1e-5, `ch4` 2.4e-10, `n2o` 2.4e-11 / none | per gas: the covariance gate, instead of the scalar one. The minima are each a flux a few times a fast analyser's half-hourly noise on that gas, so that a half-hour passing it has a real cospectrum to fit: CO2 ≈ 2 µmol/m²/s, H2O ≈ 0.46 mmol/m²/s (\|LE\| ≈ 20 W/m²), CH4 ≈ 10 nmol/m²/s, N2O ≈ 1 nmol/m²/s, at 41.6 mol/m³. The same minima are the default time lag's votes (`raw.compensate_timelag.optimized.min_flux_<species>`). A project's own line replaces the default of its gas; the scalar above does not reach these four |

Methods:
- **moncrieff97** — Numerical integration. Computes BPCF as the ratio of
  ideal-to-attenuated cospectral energy using a Kaimal cospectral model and
  individual transfer functions for each attenuation source (Moncrieff et al.
  1997).
- **massman00** — Closed-form. Combines all attenuations into a single
  effective time constant τ_e via quadrature, then applies an analytical
  formula (Massman 2000, 2001).

Both methods use instrument specs from the registry (`instruments.ini`)
with user metadata overrides; the metadata gate refuses a run whose
instruments do not carry them (see "Supported instrument models"). Required:
- SA: `path_length` (mm), `hpath_length` (mm), `response_time` (ms)
- GA: `path_length` (mm), `path_width` (mm), `response_time` (ms),
  `path_type` (open/closed); an integrated system carries both sets under
  `sa_` / `ga_` prefixes
- GA deployment: `offset_east`, `offset_north`, `offset_vertical` (cm, as
  in EddyPro's metadata)
- Closed-path: `tube_length` (cm), `tube_inner_diam` (mm), `flow_rate` (L/min)
- Site: `measurement_height` (m), `canopy_height` (m), optionally
  `displacement_height` (m, default: 0.67 × canopy_height)

`[Site] magnetic_offset` (degrees, east of true north positive) is the local
magnetic declination; `ep2fluxit` copies EddyPro's `mag_dec` into it. Every
angle you enter is read as relative to local magnetic north: the anemometer's
`north_offset`, `raw.filter_wind_direction.ranges`, `clean_fluxes`'
`--invalid-sector`, an analyser's `offset_north` / `offset_east` (the HL09
separation). FluxIT compares them in that frame, with the slot's magnetic
direction `WD_MAG` (the sonic's own plus the effective north offset; an
output column), and adds the declination once, to the reported wind
direction: `WD = WD_MAG + magnetic_offset`, the angle that places a slot on a
map (DESIGN.md D16). The axis rotation uses neither. A site whose angles were
all taken against geographic north declares 0, and `WD_MAG` and `WD` are then
the same number. The planar fit's sectors still use `WD` until fluxit-060
settles them.

Correction factors are stored in `res.scf` and applied multiplicatively to
fluxes by the flux computation driver.

### Random uncertainty

- `random_uncertainty` (string, default `none`)
  `finkelstein_sims_01` (aliases `finkelstein_sims`, `fs01`, `f&s_01`, `fs`)
  estimates each flux's random uncertainty (Finkelstein & Sims 2001),
  written as `<FLUX>_RANDUNC_HF`; `none`/`off`/`skip` does not. Any other
  value warns and skips.
- `random_uncertainty.its_method` (string, default `cross_e`)
  How far the integral turbulence scale integrates the cross-correlation:
  to its first 1/e crossing (`cross_e`, as EddyPro), its first zero
  crossing (`cross_0`), or over every lag (`full_integral`).
- `random_uncertainty.tlag_max_sec` (float, default 10)
  The largest lag, in seconds.
- `random_uncertainty.failure_policy` (string, default `warn`)

### Pressure from elevation

- `barometric_pressure_formula` (string, default `isa`)
  A slot with no measured pressure takes it from `[Site] elevation`: `isa`
  (the International Standard Atmosphere) or `campbell_norman` (Campbell &
  Norman 1998).
- `pressure_tolerance` (float, a fraction, default 0.10)
  A measured pressure, biomet or EC, further than this from the pressure at
  `[Site] elevation` (the formula above) is implausible -- a dead barometer, a
  kPa column read as Pa -- and is taken as a missing one, per slot: the chain
  goes on to the next source and ends at the elevation's pressure (task 086).
  Without a plausible elevation, a pressure outside 30-115 kPa is
  implausible. Thermodynamics, the drift correction's ambient state and the
  classing RH (the summary's `rh`, the time lag's and the spectral
  correction's RH class) make the same check. Thermodynamics and the classing
  RH take one pressure, by one function (task 097): a plausible biomet PA
  where `biomet.use_for_td` takes it, else a plausible EC PA, else the
  elevation's pressure by `barometric_pressure_formula`. In the reduction
  the biomet PA is taken by its fixed rule, wherever the store holds a
  plausible one, whatever `biomet.use_for_td` says (fluxit-120).
- `pressure_run_share` (float, a fraction, default 0.9) and
  `pressure_run_spread` (float, a fraction, default 0.02)
  With a store, the whole run's barometers are judged before the per-slot
  check (task 088), from the reduction summary: a barometer beyond
  `pressure_tolerance` in at least `pressure_run_share` of its half hours
  with a pressure, steadily (the 5-95 % range of `PA / p_elevation - 1`
  over 3.29, a standard deviation for normal weather, at most
  `pressure_run_spread`), at a plausible median
  (30-115 kPa) and not stuck (the 5-95 % range of its slot means at least
  1 Pa), is kept: the site elevation is what looks wrong. Every measured
  pressure of the run is then judged at the elevation that barometer's median
  implies (the formula above, inverted), in thermodynamics and the drift
  correction, and the reduction writes the `site-elevation-doubtful` note with
  that elevation. Not when another barometer stands by the declared elevation
  (beyond the tolerance in fewer than `pressure_run_share` of its half hours).
  A slot with no plausible measured pressure then takes the implied
  elevation's pressure (the formula above), not the declared one's, and the
  classing RH and the biomet RH's day test take their pressure the same way;
  the reduction redoes the summary's `rh` from the slot means it keeps once it
  has the whole run (task 092). So one pressure per half hour feeds
  thermodynamics, the corrections and the assessments.

### Air temperature

- `air_temperature_sonic_fallback` (bool, default `true`)
  Thermodynamics takes the slot's air temperature from a biomet TA
  (`[biomet] use_for_td`), else the EC system's (`TA`, `T_AIR`,
  `AIR_TEMPERATURE`), else the sonic temperature corrected for humidity
  (`T_s / (1 + 0.51 q)`, van Dijk et al. 2004). With this on, the TA taken
  is first compared with the slot's humidity-corrected sonic temperature
  (the primary H2O mean, the pressure resolved), and where they differ by
  more than `[onboarding] air_temperature_tolerance` (5 K) the slot takes
  the corrected sonic instead, as a slot with no TA does: air density, RH,
  `rho c_p`, H, LE, FC and every other flux follow. A dead probe at San
  Joaquin read 38-49 K below the sonic. A slot without a finite humidity,
  sonic or TA mean is not compared and keeps its TA. The output's
  `TA_USED_SOURCE` says, per slot, where `TA_USED` came from: `biomet`,
  `ec`, `sonic` (no TA), or `sonic:biomet_implausible` /
  `sonic:ec_implausible` (the sonic, because that TA was beyond the
  tolerance). The reduction's `air-temperature-implausible` note still
  names the TA. `false` takes the TA wherever it is finite, as before task
  075. The classing RH (the summary's `rh` and `rh_ec`, the time lag's RH
  class, the spectral correction's fc(RH) lookup) takes the same air
  temperature, by the same function (`thermodynamics.slot_air_temperature`,
  task 101; in the reduction a biomet TA wherever the store holds one,
  whatever `[biomet] use_for_td` says, fluxit-120), wherever the slot has
  no biomet RH, and the same vapour
  pressure and humidity correction (`thermodynamics.ec_humidity`, task 105);
  so does the biomet RH's day test, with the air temperatures' day verdicts
  (task 105). An open path's vapour pressure is its molar density's at the
  air temperature taken; where that is the sonic, at the sonic corrected for
  humidity from that same vapour pressure, solved together (task 107). The drift correction (`[raw] correct_concentration_drift`) makes the
  same check, with the same tolerance and this switch, on the ambient TA it
  reads where an analyser has no cell state (task 081): a raw `TA`/`T_AIR`/
  `TA@<analyser>` or a biomet TA beyond the tolerance of the slot's
  humidity-corrected sonic (the analyser's own H2O as measured, the pressure
  the step uses) counts as absent and the step descends to the next rung;
  its log's state word says so, e.g. `sonic T (TA implausible)`. With drift
  on, `reduce` reads both keys too (its mean shift) and they enter the
  reduction fingerprint. The spectral corrections' backup RH and the
  time-lag RH do not take the check.

  **Per local day (task 086).** With a store, `process` judges each air
  temperature of the site (every EC `TA`/`T_AIR`/`AIR_TEMPERATURE` column and
  every biomet `TA`/`TA_*`) per local standard-time day from the reduction's
  summary, against the sonic temperature as measured (T_s), and the day's
  verdict replaces the slot-by-slot check in every slot of that day, for
  whichever TA thermodynamics takes and for the drift correction's check:
  - the TA **follows** the sonic (r, slope and range ratio of TA on T_s within
    the keys below): TA in every slot, whatever the gap (an offset sonic, a
    wet sonic in fog, a humidity glitch);
  - it does not follow and the day's median |TA − corrected sonic| is beyond
    `air_temperature_day_far`: the corrected sonic in every slot;
  - it does not follow, the median is between the tolerance and
    `air_temperature_day_far`, and another air temperature of the site
    follows that day: the sonic; without one, TA;
  - it does not follow and the median is within the tolerance: TA;
  - a day with fewer compared slots (TA, sonic and humidity all present)
    than `air_temperature_day_min_hours` worth: each slot judged alone, as
    above.
  `TA_USED_SOURCE` then names the verdict: `ec:day_follows`,
  `biomet:day_close`, `ec:day_unconfirmed` (TA kept), `sonic:ec_day_far`,
  `sonic:biomet_day_confirmed` (the sonic taken); a slot judged alone keeps
  the values above. Each day that takes the sonic is logged with its r,
  slope, range ratio and median. The thresholds (bench-034: 30 working probe
  days at r 0.86-1.00, slope 0.86-1.11, range ratio 0.95-1.15; San Joaquin's
  dead probe at slope 0.03 and 0.30, range ratio 0.37 and 0.32):
- `air_temperature_day_far` (float, K, default 10)
- `air_temperature_day_r_min` (float, default 0.8)
- `air_temperature_day_slope_min`, `air_temperature_day_slope_max` (float,
  defaults 0.7, 1.3): the OLS slope of TA on T_s over the day
- `air_temperature_day_range_ratio_min`, `air_temperature_day_range_ratio_max`
  (float, defaults 0.5, 2): TA's daily range over T_s's
- `air_temperature_day_min_hours` (float, h, default 12: 24 half hours)

### Instrument registry

FluxIT ships `src/fluxit/instruments.ini`, the registry of the models it
knows by name. The `model` field in `[instrument.*]` sections selects an
entry; metadata fields override it. A named model is usable only when its
entry is described — every spec the engine reads, from a vendor document —
and an incomplete entry is treated as a generic one: the metadata declares
what it lacks or the gate refuses the run. For an instrument the registry
does not name, use `generic_sonic`, `generic_open_path`,
`generic_closed_path` or `model = custom` and declare every spec. The field
list, the contract and the per-model status are in "Supported instrument
models" above and in `docs/INSTRUMENT_REGISTRY.md`.

### Micrometeorology

Computed automatically from statistics and thermodynamics (no user config).
Two passes: preliminary (before spectral corrections) and final (after fluxes).

Parameters computed:
- `USTAR` — friction velocity [m/s]
- `L` — Obukhov length [m]
- `ZL` — stability parameter z/L
- `WS` — mean horizontal wind speed [m/s]
- `Z`, `D`, `Z_EFF` — measurement height, displacement height, effective height
