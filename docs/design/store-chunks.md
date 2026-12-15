# The store in chunks: file duration, chunk and slot

**Status: implemented** (branch `feature-store-chunks`, 2026-09-21). Canon.
The measurements behind it are in
`evidence/2026-09-21-five-minute-chunks-cost.md`,
the verification in
`evidence/2026-09-21-store-chunks-implementation.md`,
the defects it replaces in
`evidence/2026-09-21-flux-window-support.md`.

## Three durations

They were one variable, `slot_seconds`, and are now three things with three
homes. **"Slot" never refers to raw files.**

| term | what it is | where it lives | who chooses |
|---|---|---|---|
| **file duration** | how long a raw file lasts | metadata, `[Site] file_duration` (minutes; 30 when undeclared, with a warning) | the logger |
| **chunk** | the store's unit: one row group of the daily parquet | `store.CHUNK_SECONDS = 300` | nobody — it is hidden |
| **slot** | the flux averaging period | `[time] slot_minutes`, read from `reduce` onward | the user, per run |

Onboarding lays every raw file on a fixed 5-minute grid whatever it lasted.
A slot is then a read of the chunks that start inside it: one file, two
half-hour files, a file and the one restarted after it, or a twelfth of a
daily file are the same read. `slot_minutes` is any multiple of 5 that divides
1440.

## Decisions

**D1. The store holds fixed chunks, not files.** A daily parquet has one row
group per chunk that holds samples. *Rejected:* keeping one row group per file
and cutting at read time — a parquet row group is the smallest unit read, so a
15-minute slot would decode a half-hour to use half of it, and the cut needs
the arithmetic that was wrong in three ways in `read_window`. *Rejected:* the
slot length as an onboarding setting — it gives the user one choice, made once
per store, and conflates storage with processing again.

**D2. Five minutes.** +8–9 % disk against +4 % for ten, and it divides 15; ten
minutes would lose 15-minute fluxes, fifteen would lose 10 and 20. Reads do
not distinguish them. *Rejected:* one minute — 1 440 row groups a day for no
slot length anyone computes fluxes over.

**D3. The index is per file; the chunks are implicit.** `FileEntry` carries
the file's first row group and its `chunk_rows` (rows per chunk, a zero for a
chunk without samples, which has no row group). A file's chunks are
consecutive row groups. The metadata timeline stays one row per file, since
metadata can change only between files. *Rejected:* an entry and a metadata
row per chunk — measured at six times the manifest, the timeline load and the
per-onboard drift check, +30 % on `process`, for information a list of six
integers holds.

**D4. A file's samples are laid out by row count from its start, and never
past the end of its own period** (`store.chunk_layout`,
`timeline.file_period_end_utc`). Sample *i* is at `start + i / fs`; the period
ends at the file-duration boundary after the start, on the logger's clock;
whatever the file holds beyond it stays in its last chunk. So a slot made of
one file's chunks is that file's rows exactly — 30-minute fluxes from
30-minute files are bit-identical to what they were — and a file restarted
mid-period is read whole in the slot it falls in, where it used to lose up to
94 % of its samples. *Rejected:* a split by time alone — 42 % of US-Ona's
files hold 1–3 samples too many, which would go to the next slot and change
its flux; a restarted file would be given a full file duration from its start
and run into the next period, which it did not record. *Rejected:* equal
parts — wrong for every short file. What is left approximate is a slot
boundary falling inside a file that is not its nominal length; that needs
per-sample time stamps, which the store does not hold.

**D5. Where the payload stamps every sample, the chunks are cut by those
stamps.** Campbell TOB1 and TOB3 (`campbell-binaries.md`): a sample stamped
on a boundary closes the chunk before it, as it closes the piece before it.
Such a file is onboarded in pieces of `TOB1_PIECE_SECONDS = 1800`, a unit of
work and of re-reading that has nothing to do with the slot. Delimited text
holding several days is cut the same way, by the stamp column its profile
declares, with the boundary sample going the way `input_timestamp_reference`
says (`multiday-text.md`). *Not done:* the same for `.ghg`, whose rows carry
a time too (`NEXT.md`).

**D6. The file duration is metadata.** It turns an end-stamped file name into
a start, it is what a file's row count is checked against (pre-flight, the
sampling-frequency cross-check), and it is the boundary of D4. All three read
`[time] slot_minutes` before. It lives in `FileTimeKeys`, resolved per
metadata state, so it may change mid-record like the rest of a file's time
keys. Undeclared, it is 30 minutes and says so once, as
`input_timestamp_reference` does. *Rejected:* falling back to `slot_minutes`
— that is the conflation being removed.

**D7. A slot is read in one call.** `Store.read_slot` collects the row groups
of the chunks that start in the slot and reads them with one
`read_row_groups` per daily file, on a handle opened with `pre_buffer=True`.
*Rejected:* a read per chunk and a concat — 3–4 times dearer; *and* the
default handle — six times the I/O requests, +50 % on a cold file cache
against +8 %.

**D8. The reduction is per slot.** `reduce` iterates over the slots of the
record at `slot_minutes`, and the slot length is part of every fingerprint
and of the reduction signature the manifest and the assessments record.
Products of another slot length are another grid, never merged with: the
store keeps one reduction per averaging period, `ec/reduction/<slot
seconds>/`, each with its own record (signature and slot fingerprints) in the
manifest's `reductions`, and a project reads and reduces its own (DESIGN.md
D25). *Rejected:*
deriving a longer slot's products from shorter ones — a 60-minute cospectrum
is not the mean of two 30-minute ones: the band between 1/60 and 1/30 min and
the mean removal are what the longer period adds, and rotation, detrending
and time lag are per slot too.

**D9. Without a store, a flux is per file.** Streaming raw files computes one
flux per file by construction, so `slot_minutes` other than the file duration
is refused there with the way out (`io.store_dir`).

**D10. The manifest is version 7 and older stores are refused**, as every
layout change has been: re-onboarding is cheap relative to reading row groups
as if they were files.

## What a slot of several files does not settle yet

Read and processed correctly, but with no rule of its own (`NEXT.md`): the
metadata of a slot is the state in force at its start, even if a file inside
it was read under a later one; a slot with a file missing is computed from
what is there, and says so only through `FILE_NR` against `EXPECT_NR`; the
reduction's `filename` for such a slot is the files' names joined by `;`.
