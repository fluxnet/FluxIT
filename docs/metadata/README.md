# Writing FluxIT metadata from your own records

For the person who keeps a station's history in another form — a database,
a spreadsheet, a logbook, another software's configuration — and will
generate FluxIT's metadata from it by script. It says what FluxIT reads,
what each file means, what a change can and cannot express, and how to
check the result before any data is processed. Nothing here needs FluxIT's
Python API: the deliverable is three text files.

The reference files beside this page are its companion. They are
synthetic, declare everything, and pass the gate:

| File | What it is |
|---|---|
| [`metadata_reference.ini`](metadata_reference.ini) | the base file with **every key**, a comment on each |
| [`changes_reference_long.csv`](changes_reference_long.csv) | the change log, long format (one row per time and key) |
| [`changes_reference_wide.csv`](changes_reference_wide.csv) | the same history, wide format (one row per time) |
| [`overrides_reference.csv`](overrides_reference.csv) | the correction layer |

`tests/test_reference_pair_validates.py` keeps them valid and keeps the two
logs equal. The comments of `metadata_reference.ini` are also machine-readable:
[`src/fluxit/metadata_keys.toml`](../../src/fluxit/metadata_keys.toml), shipped
with the package and read with `fluxit.metadata_keys.load()` / `lookup()`,
gives every key's section, unit, meaning, accepted values, what the engine
does without it and the checks that look at it; `tests/test_metadata_keys.py`
holds it equal to the keys the validator accepts and to the reference file.
For a coding agent doing this work, [`PROMPT.md`](PROMPT.md) is
the second half of its prompt: the deliverables, the rules of evidence and
the questions to ask, pointing here for the rest.

## 1. What FluxIT reads, and the one idea behind it

FluxIT describes a station as a **timeline of metadata states**, built from
two files (three with corrections) that the project file names under
`[metadata]` (`CONFIG.md`):

- **the base file** (`base_file`): an INI, the station's **earliest** state;
- **the change log** (`changes.path`, `changes.format`): dated rows, each
  saying *from this instant, this key has this value*;
- **the overrides** (`overrides.path`, `overrides.format`): the same shape,
  applied last, for corrections to a log you would rather not edit.

Every key lives in one flat namespace, `section.key` — `Site.latitude`,
`instrument.A.height`, `vid.CO2_MIXING_RATIO@B.source_units`,
`profile.v1.columns`, `metadata.defaults.profile_id`. The metadata in force
at an instant *t* is the base, with every change row dated at or before *t*
applied in order, then every override row dated at or before *t*. That is
the whole model, and three things follow from it:

1. **The base is the beginning of time, not the first file.** It has no start
   date. If the station was different before the period you first process,
   the base must describe that earlier state and a row dated at the
   transition brings in the later one. Data added later from an earlier
   period resolves to the base and whatever rows precede it — nothing has to
   be re-declared.
2. **Rows are forward-only.** A row cannot say "before this date it was
   otherwise"; it says "from here on". Write the history in time order from
   the earliest state.
3. **A key cannot be removed.** A blank value is read as "unchanged" (both
   formats). An instrument that leaves the station is retired by taking its
   variables out of the layout in force (a new profile, or a changed
   `columns` key), not by deleting its section.

What the engine does with the timeline: each raw file is read under the
state in force at the file's own time (one resolved state per file; a flux
window with no file of its own takes the preceding file's); every distinct
state and every transition is **validated before any file is read**, and a
run stops on an error; the store keeps the resolved rows, and an edit to the
pair later re-onboards exactly the files whose resolved state changed, and
no other.

## 2. The base file

Open `metadata_reference.ini` beside this. Section by section:

**`[Site]`** — the station. Required: `latitude`, `longitude` (decimal
degrees). Declare `sampling_frequency` (Hz; the project's `raw.sample_hz` is
only a fallback), `utc_offset` (`+HH:MM`, **local standard time**, never
daylight time — it does not change twice a year), `input_timestamp`
(`local_standard` or `utc`: what the file-name time is in),
`input_timestamp_reference` (`start` or `end`: what the file-name time marks),
`file_name_template` (a year `yyyy` or `yy`, a date `mm dd` or `ddd` — the
day of the year — then `HH MM`, each once, each read as its own number of
digits, so ICOS's `yyyymmddHHMM` and `yyyyddd_HHMM` need no separator;
`yy` reads 69-99 as 1969-1999 and 00-68 as 2000-2068; the grammar is
`fluxit/name_template.py`; every
other character is fixed text that must match the name exactly, so a
template ending `.dat` does not read a `.csv`, except `?`, which matches any
one character (a counter, seconds, an id that changes); the project file's
template wins when both exist),
`file_duration` (how long one raw file lasts, in minutes, a bare number:
`30`), `measurement_height`, `canopy_height`
(displacement height follows as 0.67 × canopy height unless
`displacement_height` is given), `roughness_length`, `magnetic_offset`,
`elevation` (a pressure fallback), `name`, `logger_swver`.

**`[instrument.<HANDLE>]`** — one section per instrument **role**, under a
short handle (`A`, `B`, `SONIC1`: letters, digits, underscore) that the
variables bind to. A role, not a serial number: when a unit is replaced, the
handle stays and the swap is a dated change of `id`, `model` and, for an
analyser with a curve, its `[calibration.<HANDLE>]` keys. `type` is
`anemometer`, `gas_analyzer` or `integrated` (one head giving both wind and
gas, declared with `sa_` and `ga_` prefixes). `model` names an entry of the
registry (`CONFIG.md`, *Supported instrument models*; `INSTRUMENT_REGISTRY.md`):
the entry supplies the coordinate convention, the path and response figures
and a diagnostic policy; a key you declare overrides it. An entry marked
*incomplete* lists what you must declare; `generic_sonic`,
`generic_open_path`, `generic_closed_path` and `custom` carry nothing, and
you declare `path_length`, `path_width`, `hpath_length`, `response_time` as
the role needs, in millimetres and milliseconds. Zero is never a value: an
unknown figure is left out, and the gate names it. The deployment keys are
always yours: `height`, `north_offset` (the mounting offset only, against
magnetic north like every angle you enter; the model's own convention is
applied on top, and `[Site] magnetic_offset` reaches only the reported wind
direction), `wformat`, `wref`,
`offset_east` / `offset_north` / `offset_vertical` (analyser relative to the
sonic, in centimetres, as EddyPro has them), `angle_frame` (`magnetic`, the
default, or `geographic`: the block's `north_offset`, `offset_north` and
`offset_east` are against true north, as a Campbell station configuration
gives them, and each slot turns them to magnetic north by the
`[Site] magnetic_offset` in force), `tube_length` (cm) /
`tube_inner_diam` (mm) / `flow_rate` (L/min) (closed path),
`electronic_delay`, `physical_delay` and the per-gas `physical_delay.CO2`,
`path_type` (`open` | `closed`), `allow_openpath_mr`.

**`[calibration.<HANDLE>]`** — an analyser's absorptance-to-density
polynomial, for the concentration-drift correction only
(`design/concentration-drift.md`). Omit the section if you do not use it.

**`[vid.<VARIABLE>@<HANDLE>]`** — one per channel of the raw file that you
want read, named `VARIABLE@HANDLE`. The variable name is FluxIT's own label
(`src/fluxit/columns.py`, `variables_taxonomy.py`), and the name decides
what the engine does with the column:

| Class | Labels | What it needs |
|---|---|---|
| science | `U`, `V`, `W`, `T_SONIC`; a gas as `<GAS>_MIXING_RATIO`, `<GAS>_MOLE_FRACTION` or `<GAS>_MOLAR_DENSITY`, `<GAS>` one of `species.ini` (CO2, H2O, CH4, N2O, NH3, NO2, O3, H2, CO, NO, SO2, COS, HCHO, CH3OH, C5H8) | a handle, and `source_units` |
| instrumental | `T_CELL`, `T_CELL_IN`, `T_CELL_OUT`, `PRESS_CELL`, `FLOW_RATE`, `AGC`, `RSSI`, `SIGNAL_STRENGTH` | a handle, `source_units`; summarised by a median, never a physics input |
| diagnostic | `SA_DIAG`, `GA_DIAG`, `DIAG` | a handle, and a `diag_rule` here or from the model: `nonzero`, `zero`, `below X`, `above X`, `outside LO HI`, `bitmask MASK EXPECTED` |
| ambient | `TA`, `PA`, `RH` (a slow sensor, may be unbound: no `@HANDLE`) | `source_units` |
| timestamp | `TIMESTAMP@<anything>` | `format` (strptime); consumed as the index. In a text file holding several days it is what onboarding cuts the file into pieces by; without it such a file is refused (`design/multiday-text.md`) |
| auxiliary | any other label | carried through; the gate notes it |

`source_units` is any unit Pint understands (`m/s`, `degC`, `K`, `umol/mol`,
`mmol/mol`, `nmol/mol`, `mmol/m^3`, `mg/m^3`, `kPa`, `hPa`, `percent`),
exponents written with `^` and parts per billion as `nmol/mol` (`mmol/m3`
and `ppb` do not parse); values are converted to SI on ingest. Where an
analyser reports a gas in two forms,
declare both: the loader keeps one by a fixed preference (mixing ratio over
mole fraction over density).

**`[profile.<NAME>]`** — one section per **layout** of the raw file the
record has seen: `separator` (`comma`, `tab`, `space` or the character),
`header_rows`, `decimal`, `encoding`, `columns` (one token per file column,
in order; `IGNORE` for a column you do not want), `expected_cols`. Name
profiles stably; a layout change is a dated change of
`metadata.defaults.profile_id`, never an edit of a profile that earlier
files were read under.

**`[biomet.vid.<NAME>]`** — source units of the ancillary stream's
variables, by their ICOS names, where the file's own header does not say.

**`[metadata.defaults]`** — `profile_id`, the layout in force.

Mapping your records onto this: your *station* record → `[Site]`; each
*deployment slot* (the sonic, the main analyser, the second analyser) → a
handle; each *logger program version* → a profile; each *channel* → a VID;
each *calibration certificate* → a `[calibration.*]` block; and every dated
event in your history — a raise, a swap, a reprogramming, a tube change —
→ rows in the change log.

## 3. The change log

Two formats, CSV or Parquet, chosen by `changes.format`. For a script, the
**long** format is the natural one:

```csv
timestamp_utc,key,value
2024-03-15T10:00:00Z,instrument.A.height,3.60
2024-03-15T10:00:00Z,Site.canopy_height,1.20
2024-05-01T00:00:00Z,metadata.defaults.profile_id,reference_v2
```

The **wide** format has one row per instant and one column per key that
ever changes; a blank cell means "unchanged":

```csv
timestamp_utc,Site.canopy_height,instrument.A.height,metadata.defaults.profile_id
2024-03-15T10:00:00Z,1.20,3.60,
2024-05-01T00:00:00Z,,,reference_v2
```

The two reference logs carry the same five events; the test proves they
resolve identically.

**Timestamps.** `timestamp_utc` is ISO 8601: `2024-03-15T10:00:00Z`, or
with an offset (`2024-03-15T12:00:00+02:00`, converted), or naive
(`2024-03-15 10:00:00`, taken as UTC), or a date (`2024-03-15`, midnight
UTC). **Not an integer**: an epoch number is read as nanoseconds and lands
in 1970. **Not a slash date**: the parser is lenient and reads
`03/04/2024` month-first, so a day-first record silently moves — write
ISO. Date a row at the UTC instant the new state first applies to the
data — the start of the first file acquired under it. A row dated inside a
file's period applies from the next file.

**Values** are text. Numbers as plain decimals (`3.60`, `400`, `1.2e-3`); a
list — calibration coefficients, a profile's `columns` — as one
comma-separated string inside CSV quotes:
`"1.00312e+02, 2.31002e+04, 4.09870e+06"`. The engine parses a number where
it needs one, so `3.60` and `3.6` are the same value; a token that must
stay text (a handle, a profile name, a serial number such as `0638`) is
safest in the long format, where the value column is read as text, since a
wide column of pure digits is read as numbers.

**What a row may change: any key.** A key that did not exist before comes
into existence from that instant, so a new analyser enters as its
`instrument.<H>.*` keys, its `vid.*.source_units` and the profile that reads
it, all dated the same; `metadata.defaults.profile_id` then switches to that
profile. A per-gas lag (`instrument.B.physical_delay.H2O`), a calibration
coefficient (`calibration.B.CO2`), a unit (`vid.X@Y.source_units`) are keys
like any other.

**What a row cannot do:** remove a key (§1); describe the past (§1); change
`Site.utc_offset` for daylight time (it is standard time; a real zone change
is a row).

## 4. The overrides

The same two formats (`overrides.format`), applied after the whole base +
changes resolution. An override row shadows the base and every change row
for its key from its time onward, including change rows dated later, until a
later override for the same key. Two uses:

- **a correction at a date**: `2024-03-15T10:00:00Z,instrument.A.north_offset,5`
  (the mounting offset was measured at that visit; whatever the log says
  after it, 5 holds);
- **a correction to the whole record**: date it at the epoch,
  `1970-01-01T00:00:00Z,Site.longitude,8.654421` — every instant is after
  it, so it edits the base without touching the base file.

**Ending a correction.** An override holds until a later override for the
same key. To hand the key back to the base and the change log, write the
reserved word `RELEASE` (any case) as its value:
`2024-06-01T00:00:00Z,instrument.A.north_offset,RELEASE`. From that instant
the key resolves as if no override had ever been set — so a change row dated
between the correction and the release takes effect at the release, and every
later one at its own time. Without the word, an override can only be ended by
restating, in the overrides file, every value the log gives the key after it.
`RELEASE` means this only in the overrides file; in the change log it is a
literal value, and `validate_metadata` warns about it.

The point of the layer is regenerability: a change log produced by a script
from your records can be regenerated at will, and the corrections someone
made by hand survive in their own file. If you generate everything, you may
not need it.

## 5. Check your output

Without a project file, on the pair alone:

```
python -m fluxit.validate_metadata --base metadata.ini \
    --changes changes.csv --changes-format long \
    [--overrides overrides.csv --overrides-format long] [--json]
```

or, with the pair a project file names under `[metadata]`:

```
python -m fluxit.validate_metadata --project-settings project.ini [--json]
```

It needs the installed package and nothing else: no raw data, no store.
It checks the **files** first, then runs the **timeline gate** — every
distinct state of base + changes + overrides and every transition, the
same check the pipeline makes at the start of every command — and prints
one report. Exit 0 with no error, 2 with errors, 1 when a file cannot be
read. (`python -m fluxit.build_metadata_timeline --base …` runs the gate
alone.)

**The report.** Text by default, one line per finding:
`LEVEL [code] subject: message [states: …]`. With `--json`, an object
`{"errors": n, "warnings": n, "notices": n, "states": n, "findings": [...]}`
whose findings carry `level`, `code`, `subject`, `message` and `states`
(the timeline states a gate finding applies to; empty for a file finding).
A script should branch on `code`, which is stable; the messages are prose.

**The file checks**, with their codes:

| Level | Code | What it says |
|---|---|---|
| error | `ini-parse` | the base file does not parse as an INI |
| warning | `section-unknown` | a section the engine does not read (`[site]`: case matters; `[instruments.A]`: singular); its keys are carried through and never used |
| warning | `key-unknown` | a key the engine does not read in that section, in the base or in a row; the nearest known key is named ("did you mean `north_offset`?") |
| error | `value-type` | a value that is not the type `metadata_types.ini` declares for the key (`height = 3,10`) |
| info | `value-type-shadowed` | an invalid base value superseded by valid values throughout the resolved record; a correction that starts later still leaves the original type error blocking |
| error | `log-unreadable`, `log-columns` | the log cannot be read, or lacks `timestamp_utc` (and, long format, `key`, `value`) |
| error | `timestamp-epoch` | `timestamp_utc` is a number: it would be read as nanoseconds since 1970 |
| error | `timestamp-invalid`, `timestamp-missing` | `timestamp_utc` does not parse, or is empty |
| error | `key-missing` | a long-format row with no key |
| error | `change-duplicate` | one key set twice at one instant with different values; the last wins silently |
| info | `change-repeated` | the same, with the same value |
| warning | `change-blank-value` | a long-format row with no value: read as "unchanged"; a key cannot be removed |
| warning | `change-empty-row` | a wide-format row with every cell blank |
| info | `change-noop` | the row sets the value already in force just before it — a mis-dated row, usually |
| error | `file-missing` | a named file does not exist |

Rows are numbered as in the file, the header being row 1.

**The gate's findings**, three levels:

- **ERROR**: the gate refuses the run — a missing or invalid latitude, an
  unknown model, an instrument whose registry entry lacks figures you did
  not declare, a variable bound to a handle with no section, a science
  variable without units, a diagnostic without a rule, a profile that does
  not parse. Also everything the engine would otherwise misread silently:
  a `[Site]` time key that does not parse (`site-utc-offset-invalid`,
  `site-input-timestamp-invalid`, `site-input-timestamp-reference-invalid`,
  `site-file-duration-invalid`, `site-sampling-frequency-invalid`,
  `site-file-name-template-invalid`, `site-elevation-invalid`), a token
  outside its vocabulary (`instrument-wformat-invalid`,
  `instrument-wref-invalid`, `instrument-path-type-invalid`,
  `instrument-allow-openpath-mr-invalid`, `instrument-angle-frame-invalid`),
  a unit string the engine
  cannot parse (`vid-units-invalid`, `biomet-units-invalid`: write
  exponents with `^`, `mmol/m^3`, and parts-per-billion as `nmol/mol`)
  or that parses but does not convert to the unit FluxIT holds the
  variable in (same codes; the unit is the SI profile's for the variable's
  taxonomy type, K / Pa for a cell's `T_CELL` / `PRESS_CELL`, tried with
  the conversion ingest runs; the message lists spellings that work), a
  `[calibration.*]` `density_units` / `pressure_units` the curve reader
  does not know (`calibration-units-invalid`; it reads mmol or mol per m³
  and kPa, hPa, mbar or Pa, fluxit-288), and, from the project file
  when the run or `--project-settings` validates, an `output_profile` that
  names no profile (`units-output-profile-unknown`), a
  `[units.override]` unit the output cannot convert the variable to
  (`units-override-invalid`) (fluxit-286), or a `[<unit>]` in a
  `format = csv` project's `biomet.columns` that onboarding could not read
  or convert (`biomet-units-invalid` on `biomet.columns`, fluxit-288; a
  unit a file's own header declares is checked when that file is read),
  and a gas logged as a mass density under a `<GAS>_MASS_DENSITY` name
  (`vid-mass-density`: declare `<GAS>_MOLAR_DENSITY` with the mass unit as
  `source_units`, `mg/m^3`, `g/m^3`; onboarding divides by the molar mass).
  A diagnostic without a rule (`diag-rule-missing`) names the override row
  to write, `vid.<COL>.diag_rule`, and the grammar: `nonzero` | `zero` |
  `below X` | `above X` | `outside LO HI` | `bitmask MASK EXPECTED`.
  Fix every one.
- **WARNING** `transition-structural`: at this instant an instrument, a
  variable or a profile key changed. Expected at every maintenance event —
  read the list as the diff of your history and check that each date is
  the one you meant. `site-elevation-implausible`: an elevation outside
  −500..9000 m, which the engine treats as missing.
  `wind-on-non-anemometer`: a profile declares a wind component or the
  sonic temperature (`U`, `V`, `W`, `T_SONIC`, `SOS`) on a gas analyser, as
  LI-COR's own `.metadata` does for a LI-7200's auxiliary inputs. The
  finding names the analyser, the columns, the anemometer that declares the
  same variables, and the two override rows of `profile.<NAME>.columns`
  that settle it: the columns set to `IGNORE`, or given to the anemometer's
  handle, with the anemometer's own copies set to `IGNORE`. Nothing decides
  for you; the row you write is the record of what you decided, and the
  warning is gone once it is in force.
- **INFO**: a transition of a plain key (`transition`), an unknown label
  treated as auxiliary (`vid-auxiliary`), a timestamp column's decorative
  handle (`vid-timestamp-handle`).

With the project file, the same gate runs at the start of every command,
and two of the engine's commands run checks alone:

```
python -m fluxit.run validate-metadata --project-settings project.ini
python -m fluxit.run preflight --project-settings project.ini [--deep]
```

The second reads the raw files the way onboarding will — the template
against the file names, `expected_cols` against the fields, the file extent
against the slot, the units against the values — and is the check that the
metadata describes the files, not only itself.

## 6. The reference history, read as a converter would write it

`metadata_reference.ini` is the earliest state. `changes_reference_long.csv`
then says: on 2024-03-15 at 10:00 UTC the sonic was raised to 3.60 m and the
canopy had grown to 1.20 m; on 2024-05-01 the logger was reprogrammed (the
open-path and CH4 analysers wired into the file: `profile_id` →
`reference_v2`) and the inlet tube replaced (100 cm, with the two per-gas
lags re-estimated); on 2024-06-10 at 12:30 the LI-7200 was swapped for the
spare (new `id`, new serial number, new curve coefficients, dated
certificate); on 2024-10-27 the CSAT3 was replaced by a CSAT3B; on
2025-01-01 the logger went to 10 Hz. `overrides_reference.csv` corrects a
longitude typo for the whole record and records the mounting offset measured
at the March visit. Six states, validated.

A converter's checklist, in the order the gate checks it: site coordinates;
one section per role with a known model or full specs; every channel named
by FluxIT's label with its handle and units; a rule for every diagnostic
word; one profile per layout with every column accounted for; the earliest
state in the base; every later event as dated rows, UTC, in time order; run
the validator; read the transitions.
