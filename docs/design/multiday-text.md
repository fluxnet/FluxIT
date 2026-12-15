# Delimited text holding several days

> **Status: implemented** (2026-11-04, fluxit-033). Code: `src/fluxit/multiday_text.py`,
> wired into `onboard.py` (the worklist and `_read_text_raw`), `preflight.py`
> and `identify.py`. Tests: `tests/test_multiday_text.py`, and on the bench
> `tests/test_icos_ascii_onboards.py`.

A text file named per slot is placed by its name (`file_name_template`) and
read whole, as one file. Some files hold days: a legacy export, a logger's
CSV over a week. Until now such a file was placed by its name, if a
template read it, and every row went into that one file's period. The rows
past the period stayed in its last chunk (`store-chunks.md` D4), so days of
samples sat in one slot.

Such a file is now placed the way a Campbell TOB1 is
(`campbell-binaries.md`). It is placed by the stamps inside it and
onboarded in pieces of `TOB1_PIECE_SECONDS = 1800`. Each piece is a worklist
entry of its own: skipped when unchanged, re-read when its metadata changed.

## What the metadata declares

The time-stamp column, the same declaration a per-slot file makes for its
index: a `TIMESTAMP@<handle>` entry in the profile's `columns` and its
strftime `format` in `[vid.TIMESTAMP@<handle>]`:

```ini
[profile.p]
columns = TIMESTAMP@C, U@A, V@A, W@A, T_SONIC@A
expected_cols = 5

[vid.TIMESTAMP@C]
source_units = datetime
format = %Y%m%d%H%M%S.%f
```

`python -m fluxit.identify` gives the format of a file's stamps as
`details.time_format`, and the column as `details.time_column`.
`project.file_name_template` is still required. It does not have to read
this file's name, but its extension decides which files are listed (`*.csv`
for a `.csv` template), so it must end in the file's. The stamps are read on
the metadata's `input_timestamp` clock, as a file name is.

## Decisions

**D1. Multi-day is more than a day and a chunk of a file's own stamps**
(`MULTIDAY_SPAN_SECONDS = 86400 + 300`). A day file holding a few samples
too many stays one file, as D4 of `store-chunks.md` wants. A per-slot file
with a stamp column is read exactly as before. `identify` draws its
`text-multiday` line in the same place. *Rejected:* exactly a day, which
would cut a day file with three extra samples into 48 pieces and give its
extra samples to the next day. *Rejected:* more than the declared file
duration, which would also cut a half-hour file holding a few samples too
many.

**D2. A sample belongs to the piece its stamp falls in under
`input_timestamp_reference`.** `end` stamps a sample at the end of its scan
interval, so a stamp on a boundary closes the piece before it: the TOB1
rule, and what ICOS and Campbell loggers write. `start` opens the piece
after it. Chunks inside a piece are cut by the same rule. *Rejected:* the
TOB1 rule always. A start-stamped file would then begin with a piece of one
sample before its first half hour.

**D3. Only pieces that hold a sample are listed.** The file's bytes are
bisected. A stretch whose two end lines fall in one piece or in neighbouring
ones is done. A stretch with no line inside it is a gap. Any other stretch is
split at the first line after its middle. A file with gaps therefore makes
no empty pieces, and no "gap in file" errors. That takes about
pieces × log(lines) stamp reads. *Rejected:* every piece between the first
and the last stamp, as for TOB1. A file of half hours days apart would log
an error for each missing piece, and a UI scrapes those errors as failed
files. *Rejected:* reading the whole stamp column in the parent, which costs
a full parse of the file on every onboarding run, even when the file is
unchanged.

**D4. A worker reads one piece's bytes, not the file.** Per worker and file,
an index holds the stamp of the first line after every MiB. A piece is read
from the index point before its start to the first one after its end, with
the profile's separator, header, decimal and missing values, and only the
columns the profile keeps. The piece then goes through
`apply_profile_to_frame` and unit harmonisation as any text file does. Its
rows are those stamped in it. *Rejected:* decoding the whole file per worker
and slicing it, as for TOB1. A week at 20 Hz with 13 columns is about 1.3 GB
per worker.

**D5. The stamps must be in time order.** Bisection and the index rely on
it. A file whose stamps are seen going back in time, by the bisection, the
index or inside a piece, is refused with that reason. *Rejected:* sorting.
Sorting needs the whole file in memory (D4), and a file out of order is more
likely two files concatenated than a log of one.

**D6. A row whose stamp does not read is left out, and said once per
file.** It cannot be placed. A per-slot file keeps such a row with a
missing index, as before.

**D7. Multi-day text that no profile reads by its stamps is refused, with
the reason.** "No profile reads it" means no profile declares the column, or
the declared format or field count does not fit. The reason names the
column and the format identify found, and what to declare. The refusal
happens wherever the file meets onboarding: in the worklist when no template
reads its name, in the reader when one does, and in the pre-flight
(`multiday_text`, an error). The file is told multi-day by identify's sniff
(its stamps, by identify's rule). *Rejected:* reading it as one file, which
is what it was before: days of rows in one slot. *Rejected:* refusing by row
count. A file of a few half hours days apart has few rows.

**D8. Two multi-day files of one name are refused** (`check_name_collisions`).
The store knows a file by its name, and multi-day text is read whatever
its name, so the template-based collision check does not see it.

## Limits

- The pieces are listed with the clock (UTC offset, convention, reference)
  of the metadata state at the file's first stamp. Each piece is then read
  with its own state's clock, as for TOB1. A zone change inside a file shifts
  the pieces after it by the difference.
- The preflight checks no content of a file placed by its stamps. It notes
  the file, as it does a Campbell binary.
- Without a store (`build_timeline`, a store-less run) a text file is still
  one file per name.
