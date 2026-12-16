# The onboarding pre-flight

**Status:** canon, implemented 2026-09-14 (`src/fluxit/preflight.py`, command
`preflight`, gate `[metadata] preflight`). Born of the EddyPro campaign of
2026-09-13/14 (`docs/evidence/2026-09-14-ep-campaign.md`), where seven of the
nine foreign sites failed at the same seam and none failed where it happened.

## The seam

Onboarding reads a raw file through its description: the profile (separator,
header rows, columns, expected count), the VIDs' units, the sentinels, the
screens. Everything the campaign broke was a mismatch between that description
and the file itself, and every one surfaced late or not at all:

| what the file had | what happened |
|---|---|
| CO2 as mg m⁻³ under a molar-density variable (US-MBP, US-JO1, CEH) | onboarding stopped on a unit error, three files in |
| a whole column of `NAN`, a logger's token (CEH) | the daily parquet write failed, after the read |
| `-9999` where the project said `NaN` (AGROFLUX) | 6 222 samples of −9999 m s⁻¹ became wind: LE of 1 200 W m⁻² |
| a `DATA` label and a `CHK` checksum around the 53 declared columns (AGROFLUX, KAPITI) | refused as a column-count mismatch |
| 51 fields against 50 declared (EL_PADUL: the `DATA` label again, and the speed of sound mapped onto the sonic temperature in m s⁻¹) | refused on the count alone; the label and the unit were found by the pre-flight, afterwards |
| daily files, eleven-hour dumps under a half-hour name (US-JO1, CEH) | read whole as one slot; wind speed R² 0.96 against EddyPro |
| plausibility bounds a thousand times too high, converted from EddyPro (CEH, US-JO1) | every analyser sample screened, silently: no fluxes |
| a diagnostic column that is NaN throughout (CEH) | every sample of that analyser screened |

The engine does not guess (store-first design: headers help author metadata,
they are not metadata). What was missing is the step that reads the files the
way onboarding will, writes nothing, and says what it found in terms of the
description, with the correction spelled out where one is mechanical.

## What it does

`python -m fluxit.run preflight --project-settings <project.ini>` reads every raw
file the templates match, places it in time exactly as onboarding does
(`timeline.FileClock`), resolves the metadata state and profile of that slot,
and checks:

1. **Names.** Raw files of the declared kind that no template matches
   (`template_unmatched`); every other file is not looked at, see *Which
   files*. Files placed
   by their own stamps are not placed by name and get a note instead of the
   checks: Campbell binaries, and text holding several days whose stamp column
   a profile declares (`design/multiday-text.md`). Text holding several days
   that no profile reads by its stamps is an error (`multiday_text`), whether
   no template reads its name or one does and the file is long: onboarding
   refuses it, for the reason the finding gives.
2. **Field count** against `expected_cols`, on the first and last data row of
   every file (`field_count`). One extra field is diagnosed: a leading
   non-numeric token that repeats on every row (`DATA`) proposes a leading
   IGNORE column; a trailing non-numeric field (`CHK`) proposes a trailing one;
   a trailing empty field is what the loader already drops. Anything else is an
   error with no proposal: the description and the file disagree and a person
   has to look.
   **A declared header line that is data** (`header_is_data`, a warning): the
   last declared header lines whose every field parses as a number and that
   have as many fields as the first data row. Read as declared, each is a
   record dropped from every file. The proposal is `header_rows` less those
   lines, as an edit of the profile; the files are still read as declared
   until the user accepts it. Only lines at the end of the header count: a
   numeric line above a line of names is not where the header ends.
3. **Extent**: rows against the slot length at the declared sampling frequency
   (`file_extent`). Below half the expected count the file is an acquisition
   interruption; above one and a half times it spans several slots and FluxIT
   would read it whole (EddyPro reads a file's first period). Both are listed
   as deletable, see *Actions*.
4. **Tokens** in the kept columns of the deeply scanned files
   (`non_numeric`): anything that neither parses as a number nor is a known
   sentinel, with a count and a sample. A column that is entirely non-numeric
   is an error (a time stamp mapped to a variable). The numeric sentinel
   spellings seen are reported as information (`sentinels`).
5. **Units** against forms, once per metadata state (`unit_form`): a mass
   density on a molar-density variable is information (the ingest divides by
   the molar mass) unless the species declares none; a unit whose dimension
   does not fit the variable's type is an error.
6. **Screens**, a dry run of the configured plausibility bounds and
   diagnostic rules on the deeply scanned files, read through the real reader
   (`screen_dry_run`): the fraction of samples each would remove, per column;
   half or more is a warning, all of them an error — unless the same screen,
   in the same metadata state, passes the data of another file read in full:
   then it is shown to work, the files it empties are an outage of the
   instrument, and the finding is a warning with nothing to change in the
   description (task 237: csi-week's 2023-05-01/02 gas outage, the LI-7500A's
   columns empty and the LI-7700's word the logger's missing value, had read
   as two errors while the rules pass every other day). The bounds are the run's
   own plan (`filter_physical_thresholds.screen_plan`, once per anemometer):
   in the unit each column is held in, so a cell column the store keeps in
   degC or kPa is compared with its SI bounds converted, and U and V are
   screened by their joint speed where that has bounds. The finding states
   the bounds with that unit (task 173).
7. **Archives**: a `.ghg` whose payload epoch disagrees with the slot the name
   was placed at (`ghg_epoch`).

The cheap checks (1, 2, 3) run on every file. The deep ones (4, 6, 7) run on
the first file of every metadata state and one file per day, or on every file
with `--deep`. Findings are grouped by signature, kind plus column plus
proposal, and reported once each: severity from the worst instance, the number
of files, first and last file names, the full list in the JSON.

## Which files

The sources hold more than raw data: an EddyPro `.metadata` beside the
archives, a README, a project INI, a biomet table. The pre-flight and
onboarding look at **raw data of the kind the metadata declares** and at
nothing else, by one rule, `timeline.declared_raw`, so the two agree on the
file set (since 2026-11-04, fluxit-036, on Grey's notes 185820 and 204825:
"files with other extensions should be just ignored ... don't report them at
all"):

- a file placed by its own payload — a Campbell binary, an EasyFlux DL
  bundle, a GHG archive holding several file periods
  (`ghg-several-periods.md`), text holding several days whose stamps a profile
  reads — is raw, as before, and its content checks are not applied;
- a name a template reads, with the template's extension, is raw: it is the
  file the template describes, and a short or broken one is what the checks
  above are for;
- any other file is sniffed by `fluxit.identify` (`identify_file`, the
  headers only) and is raw when its kind is one the templates' readers take,
  `identify.template_raw_kinds`: a `.ghg` template takes LI-COR archives, a
  `.csv` / `.txt` one delimited text, a `.dat` one delimited text or a
  Campbell binary, a `.tar` one DL bundles. An archive or a raw table under a
  name no template reads is therefore still a `template_unmatched` warning;
  a `.metadata`, an INI, a biomet CSV, anything identify does not recognise,
  and a name a template reads only because the template grammar counts its
  literals rather than comparing them (`..._AIU-1464.csv` under
  `..._AIU-1464.ghg`) are not.

A file that is not raw data is in no finding, not in `files`, not in
`n_files` and never offered for deletion. Their count, with a few names, is
in the log at INFO (the gate's at DEBUG, as onboarding says it next).

## Actions

The report is a checklist, not a verdict. Two actions follow from it:

- **Accept** a proposal: the user (or a UI on their behalf) writes it into the
  overrides file for metadata corrections or the project INI for sentinels and
  screens. The engine proposes; nothing becomes metadata unaccepted. A
  mechanical proposal carries its edits beside the text, in the finding's
  `actions` (one dict per edit, in the JSON as in the dataclass): `{"target":
  "overrides", "key": "profile.v1.columns", "value": "IGNORE, U@A, ..."}` is a
  row of the overrides file, which the writer dates at the finding's state;
  `{"target": "project", "key": "io.missing_values", "value": "-9999, NAN"}`
  is a project INI key with its whole new value; `{"target": "files", "key":
  "delete", "value": ""}` is the deletion below, of the finding's `files`. A
  proposal that needs a person (a unit that fits no form, a screen to judge)
  has text and no actions. Since 2026-10-19 (REPORT-001, finding 10).
- **Delete** the files an extent finding lists: `preflight --delete-extent`
  prints them; with `--yes` it removes them and appends every name, size, row
  count and reason to `preflight_deleted.txt` next to the report, so the
  deletion is on record. The user's judgement, stated 2026-09-14: a site can
  afford to lose a few tens of files a year, short ones from acquisition
  interruptions and the odd long dump, and would rather delete them knowing
  no future run can use them than edit metadata around them. CEH's 54
  multi-hour files are a pattern (a logger table dumped on a schedule); the
  same action applies, or a split if the table carries a time stamp.

## The gate

`[metadata] preflight = strict | warn | off`, default `warn`. Onboarding runs
the cheap checks and the unit check on the first file of every metadata state
before its first write; `warn` logs the findings and continues, `strict` stops
on an error, `off` skips. The full report is the command's job; the gate exists
so that a state added later (a changes row, a new profile) is checked when it
first arrives.

## A UI

A UI runs the command line and shows the JSON (`preflight_report.json`) as a
second checklist after the metadata one: one row per finding, with severity,
column, files affected, the message and the proposal, and Accept / Ignore per
row. Accept hands the finding's `actions` to the engine's writers (overrides,
project INI) without reading the text; a deletion asks once, lists the files,
and shows the manifest afterwards. The UI holds no rules of its own; the finding
kinds and the three action targets above are the contract.

## What placing the files assumed

Where the metadata leaves a time key undeclared, placing a file assumes it:
`Site.utc_offset` is inferred from `Site.latitude` / `Site.longitude` (the
standard-time offset of the time zone there), `input_timestamp`,
`input_timestamp_reference` and `file_duration` take their defaults. The log
warns once per run, and since task 056 each assumption is also a coded note
(`fluxit.notes`, `FileClock.assumption_notes`), once per key and value:
`utc-offset-inferred` (values `utc_offset`, `latitude`, `longitude`,
`time_zone`) and `time-key-assumed` (value `value`), subject the key. The
pre-flight report's JSON carries them as `notes`, beside `findings`; an EC
onboarding writes them to the store manifest as `onboard_notes`. A note is
never a finding: nothing gates on it, and the value used does not change.

## What the period left out

Raw files outside the onboarding period (`[onboarding] start_date` ..
`end_date`, `[project]`'s as the fallback) are not onboarded. Since task 058
an EC onboarding counts them and says so: one log line, and one note in
`onboard_notes` beside the assumptions above, `files-outside-period` (level
`info`, subject `onboarding`, source `onboard`; values `count`, the period's
`start` and `end`, `first_file` / `first_time` and `last_file` /
`last_time`, the times in local standard time, ISO). A file placed by its own
stamps (TOB1, TOB3, bundles, multi-period GHG, multi-day text) counts when
none of its pieces lies inside the period; a file partly inside is onboarded
for those pieces and not counted. The notes describe the latest onboarding,
so a run that leaves nothing out drops an earlier run's note. The pre-flight
reads no period and carries no such note.

## Every other file left out

Since task 061 every other kind of file an EC onboarding leaves out is one
note per run in `onboard_notes` too (`fluxit.onboard.skip_note`; subject
`onboarding`, source `onboard`), beside the log lines that were already
there. Level `warning` for files it could not read, `info` for files it left
out on purpose. Values: `count` (distinct files) and `files`, the first five
names in name order — the one note value that is a list — plus what the
table says.

| Code | Level | Extra values | Which files |
|---|---|---|---|
| `pieces-outside-period` | info | `pieces`, `start`, `end` | placed by their own stamps and partly inside the period: `pieces` counts the half-hour pieces left out |
| `files-outside-pattern` | info | `pattern` | under the raw sources, not matching `glob_pattern` (the templates' extension), so never read |
| `files-not-raw` | info | | not raw data of the kind the metadata declares (`declared_raw`) |
| `files-no-template` | warning | | names no `file_name_template` reads |
| `files-multiday-undeclared` | warning | | text of several days no profile reads by its stamps |
| `files-slots-unreadable` | warning | | placed by their own stamps, whose slots could not be enumerated |
| `files-read-failed` | warning | | read in a worker, and the read failed |

A file already in the store and unchanged is not a skip: its data is in the
store, and "Nothing to onboard" / "(N skipped)" keep counting it. A run that
finds no file at all still writes the notes, so a pattern that matches nothing
says what it rejected.

Biomet onboarding (`onboard_biomet`) writes its own two into the same
`onboard_notes`, subject `biomet`, each with a log line:
`biomet-outside-period` (info; adds `start`, `end`) for sources wholly outside
the period — GHG archives placed outside it by name, and tables or
multi-period archives none of whose records overlaps it — and
`biomet-no-records` (warning) for sources that yielded no records (no biomet
member, no measurement columns). Each stream replaces only its own notes
(`notes.BIOMET_ONBOARD_CODES` are biomet's), so either can run alone without
dropping the other's. A biomet run that finds its sources unchanged reads
nothing: it keeps the last `biomet-no-records`, and for GHG archives decides
again which the period leaves out by name.

## Kept honest

The test data's `fixtures/preflight_corpus/` (`tests/testdata.py`) holds the first rows of the raw files this
campaign touched, each with the description that was in force, and
`tests/test_preflight_corpus.py` runs the pre-flight over them and asserts the
known findings. A rule change that stops seeing CEH's `NAN` token or its
thousandfold CO2 bounds, AGROFLUX's label or EL_PADUL's speed of sound fails
the suite.

## Decisions

1. **One command, `preflight`, beside `validate-metadata`.** Rejected: folding
   it into `validate-metadata`, which validates the timeline without touching
   files and should stay cheap; and `validate-raw`, which reads as a verdict on
   the data rather than on the description.
2. **The gate defaults to `warn`.** Rejected: `strict` by default, which would
   have stopped every existing site with a mis-specified diagnostic rule on
   its next onboard; the metadata gate is strict because a broken timeline
   cannot be processed at all, a screening rule that removes everything can.
3. **Deletion is an explicit action with a manifest, not an ignore list in
   the metadata.** Rejected: an `ignore_files` key, which is the metadata
   editing the user does not want and which would have to be carried through
   every future run; and quarantine folders, which are a second copy of the
   problem. A deleted file is gone on purpose and the manifest says so.
4. **Deep checks on a sample by default, every file on request.** Rejected:
   deep on every file by default, minutes per thousand files for token checks
   whose findings are properties of the description and repeat file to file;
   the cheap checks, which catch the per-file cases (extent, count), do run on
   every file.
5. **Proposals only where the correction is mechanical.** Rejected:
   proposing a fix for every finding; a field count that fits no known layout
   or a unit that fits no form needs a person, and a guessed proposal accepted
   in a hurry is the silent failure this step exists to prevent.
6. **The engine proposes, the user accepts.** As before: headers and file
   shapes may inform a proposal; the metadata the engine runs on is what the
   user wrote or accepted.
7. **Which files: the template first, identify for the rest** (*Which
   files*, 2026-11-04). Rejected: the extension alone (a `.ghg` that is not
   an archive, a `.dat` that is TOB1 or text, a same-length name under
   another extension all read wrongly); identify on every file, the
   template's own included (a sniff per archive on every onboard, and
   identify takes a short text file for no raw table at all, so the
   interrupted files the extent check lists would vanish from it); and a
   notice for the files left out (Grey: not reported at all).


### Damaged text inputs (6 November 2026)

The cheap text scan rejects NUL bytes in payload rows explicitly. I/O,
decoding, CSV and value errors become per-file `read` findings, preserving
the remaining scan and JSON report. Do not raise the global CSV field limit
or silently strip zero padding: a damaged file must remain identifiable.
The finding supplies no automatic deletion action. Normal reader, screen
and acquisition-extent findings are unchanged. The CSI week contains two
zero-padded payloads; both are now reported without aborting all 336 files.

Onboarding (10 November 2026, fluxit-077) reads such a file rather than
refusing it, and does not strip the padding silently either. The text reader
(`io.load_raw_file_with_profile`) reads the complete lines before the first
NUL, drops the line the padding cut off, and warns once per file with the
file, the rows kept and the byte where the padding starts; onboarding keeps a
`file-nul-padded` note per such file in the manifest's `onboard_notes` for as
long as the file is in the store. Before, the outcome depended on where the
cut fell: inside a quoted token the read failed and the whole file was lost
(the 1630 file, 8,105 complete rows); inside a number the cut-off line became a
sample (the 1700 file, a T_SONIC of 13.0 degC). `ONBOARD_RECIPE_VERSION` 2
rebuilds a store that holds such a file. Rejected: refusing every NUL-padded
file whole, which treats both files alike but discards the complete rows.

The pre-flight (24 November 2026, task 237) reads such a file as onboarding
does, through the reader's own cut (`io._text_before_nul_padding`): its
counts, first and last rows and tokens are of the complete lines before the
padding, and the file is a `read` *warning* that says so, with the rows kept
and the padding's byte in its sample, rather than the *error* "the text scan
refuses the file", which had outlived the reader's change. The file stays
identifiable; a short one is also a short-file extent warning. A file with no
complete line before the padding, which the reader refuses, is still an error.
