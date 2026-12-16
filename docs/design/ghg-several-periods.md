# GHG archives holding several file periods

> **Status: implemented** (2026-11-04, fluxit-037). Code: `src/fluxit/ghg_archive.py`,
> wired into `onboard.py` (the worklist and `_read_ghg_archive`), `campbell.py`
> (`placed_by_payload`), `preflight.py`, `onboard_biomet.py`,
> `build_metadata_timeline.py` (the scrape) and `identify.py`. Tests:
> `tests/test_ghg_several_periods.py`, and on the bench
> `tests/test_ghg_several_periods_bench.py`. The stamp fields (D1) and the
> biomet names and units (D6) from the `.metadata`: 2026-11-05, fluxit-042,
> `tests/test_ghg_meaning_from_metadata.py`.

A LI-COR `.ghg` archive normally holds one file period: an EC `.data` member,
its `.metadata`, and where the station logs biomet a `-biomet.data` and a
`-biomet.metadata`. It is placed by its name (`file_name_template`) and read
whole.

Some archives hold several periods: one set of members per period, each named
with its own start and each with its own `.metadata`. The bench's
`samples\arctic_tundra` holds two. `2026-03-01_to_2026-03-05_ATS-0001.ghg` has
five day-long members (`file_duration=1440`), the last of them half a day.
`2026-04-10_multi-profile_ATS-0001.ghg` has two half hours whose `.metadata`
describe different analysers (an LI-7200, then an LI-7500 with one column
fewer). Neither archive name carries a time stamp a template could read.

Such an archive is placed the way a Campbell TOB1 is
(`campbell-binaries.md`): by the stamps inside it. It is onboarded in pieces
of `TOB1_PIECE_SECONDS = 1800`, each piece a worklist entry of its own. Each
piece is read under the metadata in force at its own time, which the scrape
gives each period by its member's name.

## Decisions

**D1. The stamps are each row's `Date` and `Time`.** Where they are is the
member's `.metadata`'s to say: field N of a data row for the `col_N_variable`
that reads `date` and the one that reads `time` (the arctic samples' `DATE`
and `TIME`), the row's `DATA` label being field 0. Where the `.metadata`
names neither, they are found by name in the member's `DATAH` row, as before:
LI-COR's loggers call the two `not_numeric` (Kronenhof), which says what
EddyPro does with them and not what they are. They are read as
`%Y-%m-%d %H:%M:%S:%f` (`2026-04-10 00:29:59:900`), whatever the
`.metadata`'s `unit_in` says (`yyyymmdd`, `HHMMSSmmm` in the arctic samples,
which match no row). They are a naive logger time, read through
`input_timestamp` and `Site.utc_offset` as a file name is. They also agree
with the member names, which date each period in the scrape. The `Seconds`
field (the logger's UTC epoch) is compared with them, warn-only, once per
archive, as it is compared with a one-period archive's name; it is found by
name in the `DATAH` row (Kronenhof's `.metadata` calls it `ignore`). The
same comparison is also a coded note, as data (D9).
*Rejected:* the `DATAH` row always. A GHG archive's meaning is its
`.metadata`'s (Grey, 2026-11-04).
*Rejected:* `Seconds`. It bypasses the offset that places every other file
and dates every scraped state. In the arctic sample it is synthetic: every
day member starts at the same `Seconds`, so its five days would land on one.
*Rejected:* the member names plus `file_duration`. A member shorter than its
declared duration (the arctic half day) would list 24 empty pieces.

**D2. A piece is read as its member would be if the logger had cut the file
there.** The rows stamped in the piece are written, under their member's
header lines, to a temporary file. That file goes through `_read_csv_raw`,
the reader of a one-period archive's member. So a half hour stores the same
values in the same chunks as its own one-period archive. The test builds such
archives from the same members and compares the stores.
*Rejected:* decoding a member into a frame once and slicing it, as a TOB1 is.
That would be a second parser for the same text, and its values could differ
from the one-period read.

**D3. A sample's piece follows `input_timestamp_reference`**, the multi-day
text rule (`multiday-text.md` D2). `start` opens the piece at a stamp on its
boundary, and `end` closes the piece before it. Chunks inside a piece are cut
by the same rule. *Rejected:* the TOB1 rule always. GHG rows are stamped at
the start of their scan (a half hour's first row is `00:00:00:000`), so each
period would begin with a one-row piece.

**D4. What is read.** To tell such an archive: the zip's directory (more than
one EC `.data` member). To list its pieces: each EC member's first data row
and its last. The member is decompressed to its end to reach the last row (a
zip member does not seek), and not kept: about 0.3 s for a 113 MB day member.
Every piece from a member's first stamp to its last is listed, under the
metadata state in force at that first stamp, as a TOB1's are. To read a
piece: the members whose periods meet it. Each member is decompressed and its
stamps parsed once per worker (one member is held at a time). Then come the
piece's rows.

**D5. Refused with the reason, never guessed:**
- a member whose `.metadata` names no date and time column and whose `DATAH`
  names no `Date` and `Time`;
- a member whose first or last stamp does not read;
- two members whose periods overlap;
- a piece holding rows of two members whose `DATAH` rows differ, since one
  profile reads a piece.

A row whose stamp does not read is in no piece.

**D6. Biomet, period by period.** Each period's `-biomet.data` is placed by
its own first record's `DATE` and `TIME` and read with the metadata state in
force there. The archive is opened once for each. The archive's records are
read whatever the onboarding period, as a whole-period table is: its name
places nothing, and the periods inside it are not bounded one by one. They
are then cut to the period record by record, as a table's are, so only the
records overlapping it reach the store (fluxit-051). The
biomet reader takes the stamp columns in any case: LI-COR writes `DATE` and
`TIME`, the arctic archives `Date` and `Time`. Where they are, as every
biomet column's name and unit, is the period's `-biomet.metadata`'s to say
(`biomet_N_id`, else `biomet_N_variable`, and `biomet_N_unit_in`, field N of
a record); where there is none (the arctic archives) or it leaves a column
out, the `DATAH` row's `NAME(unit)` (fluxit-042).

**D7. The scrape reads every period.** Each period's `.metadata` is dated by
its member's name, in the zone its own `.data` declares, exactly as a
one-period archive is by its own. That zone is the preamble's `Timezone:`
line, the one thing the scrape reads from a `.data` member: the `.metadata`
declares none (its `[Timing]` holds `acquisition_frequency` and
`file_duration` only). The template it records is the one a
one-period archive of that member would carry: the member's stem with the
archive's extension (`yyyy-mm-ddTHHMM00_ATS-0001.ghg`). Onboarding needs a
template, and this one keeps the station's one-period archives readable
beside it. The converter is given no raw sample: the meaning of the columns
is the `.metadata`'s alone, and a member's first line is its preamble
(`Model:`), which names none. On the arctic
samples: two states, the second at `2026-04-09 23:30` UTC, when the LI-7500
half hour begins.

**D8. identify calls it readable** (`ghg-multi`), with the scrape's command
and the `[biomet] format = ghg` keys of a GHG archive. Its details carry
`template` and `periods`. It stays a kind of its own because it is placed by
its stamps, not its name.

**D9. The two clocks' disagreement is a coded note** (`archive-clock`,
`fluxit.notes`; task fluxit-054). Each period's first data row gives its
`Seconds` and its Date and Time (`ghg_archive.first_clock`, the D1 fields).
Where they part by more than 2 s, `ghg_archive.clock_notes` makes a
warning on `Site.utc_offset` whose `values` carry the first such period's
archive, member, `seconds`, `date_time` as written, `date_time_utc`, the
`utc_offset` it was read at, the `difference` (`seconds` less
`date_time_utc`), the `suggested_utc_offset` under which the two would agree
(whole hours only, within ±14 h, else null), and how many `periods`,
`archives` and distinct `differences` the note gathers. One note per
difference a time zone can make (a whole number of quarter hours), across
archives; one per archive for any other. Every one-period and several-period
archive is compared, and nothing is read or placed differently: the archive
is still placed by Date and Time. The scrape reads the Date and Time in the
zone that dates the period's name (the preamble's, or `--input-timezone`),
from the head it already reads for that zone (`CLOCK_HEAD_BYTES`), and
returns the notes with its others; `ghg_archive.archive_clock_notes(path,
clock)` reads one archive through the metadata, as onboarding places it,
for a caller that places files. Onboarding's log line (D1) stays as it was.
On the arctic samples: the multi-day archive, -7,788,400 s on its first day
and four more amounts after it (its `Seconds` is the same number in every
period), no offset suggested; the multi-profile archive, 25,200 s in both
periods, `-06:00` suggested. On Kronenhof: every archive compared, none
disagree.
*Rejected:* one note per distinct difference, everywhere. The multi-day
sample would be five notes for one archive; a stuck `Seconds` is one fault.
*Rejected:* one note per archive, everywhere. A site-year in the wrong zone
is 17,000 archives with one fault.
*Rejected:* onboarding returning notes. `onboard` returns the store and its
piece listing has one signature for every payload-placed kind; a function
the placing caller calls beside it changes neither.
