# Per-instrument diagnostic-flag screening — design & implementation plan

**Status**: **implemented** 2026-05-06 (per design dated 2026-05-03). The
mechanism described below is live; this doc is kept as the design record and
as the reference for the `diag_rule` grammar. Anchors re-verified 2026-09-07.

**Origin**: ported from a parallel project (OF). The OF version implements
the same mechanism; this doc adapts it to FluxIT's architecture (driver
pattern, VID-keyed metadata, per-VID rules, existing pipeline order).

**Where this fits**: replaced the then no-op
[`filter_diagnostic_flags_driver`](../../src/fluxit/steps/raw/filter_diagnostic_flags.py)
with a real implementation, called from `_run_raw_pipeline` in
[`run.py`](../../src/fluxit/run.py) — third step in the raw phase, after
`meas_statistics` and the MF→MR conversion and before rotation, despiking,
QC and timelag. (This originally cited `run.py:1344-1347`; `run.py` has since
grown to 3323 lines and the line numbers no longer hold — grep the driver
name instead.)

---

## Goal

Screen raw EC samples using per-column diagnostic rules **before any
statistic is computed**. When an instrument's diagnostic fires on a
record, NaN out that instrument's data on that record only — *not* the
whole record. This is the deliberate contrast with EddyPro's user-flag
filter, which drops the entire record across all instruments.

## Rule grammar

A `diag_rule` string. NaN samples are always considered bad regardless of
rule. There is **no implicit default**: a diagnostic column with no resolvable
rule is left *unfiltered* (see "Policy resolution" below).

```
nonzero                    value != 0
below   <X>                value < X
above   <X>                value > X
outside <LO> <HI>          value < LO or value > HI
bitmask <MASK> <EXPECTED>  value < 0 or (value & MASK) != EXPECTED   (bit fields)
```

Real IRGA/sonic diagnostics are **bit fields**, not thresholds, so `bitmask`
is the faithful kind for them. A sample is bad iff it is negative or
`(value & MASK) != EXPECTED` (`bitmask` args accept decimal or `0x` hex).

A status word is an unsigned bit field, so a negative one is never a status:
it is a logger's missing marker. Campbell's long-integer marker is
-2147483648 (0x80000000) in TOB1 and -2147484000 in TOA5 (the decimal text
rounds it). The low 16 bits of -2147483648 are clear, so without the sign
test a mask over the low bits with `EXPECTED = 0` -- the LI-7700's
`bitmask 61216 0` -- would accept it, and a stopped LI-7700 in a TOB1 file
would pass its frozen CH4 as healthy (2026-11-10, fluxit-080). The sign test
belongs to `bitmask` alone; the threshold kinds test the raw value as
written. The registry (`instruments.ini`)
carries the LI-COR masks, which mirror EddyPro's
`filter_dataset_for_diagnostics.f90`, and since 2026-09-16 the two words of
Campbell's EC100 electronics, from the IRGASON, EC150 and EC155 manuals:

```
LI-7200 / 7200RS   bitmask 4576 4576    ; bits 5-8 and bit 12 must be set (1=OK)
LI-7500 family     bitmask 224 224      ; bits 5-7 must be set (1=OK)
LI-7700            bitmask 61216 0       ; bit 5, bits 8-11, bits 13-15 must be 0
CSAT3A (EC100)     bitmask 63 0          ; Sonic Diagnostic Flag: any of bits 0-5 set is an error
EC150 / EC155      bitmask 1 0           ; Gas Diagnostic Flag: bit 0 "Bad Data" is the master flag for bits 1-22
```

An integrated system's sonic and gas words differ, so its entry carries
`sa_diag_rule` and `ga_diag_rule` (IRGASON, EC150 + CSAT3A on one EC100) and
a column's role -- `SA_*` or not, `fluxit.columns.diagnostic_role` -- picks
the one to read.

Parsed once at metadata-load time into a discriminated union.
Malformed rules raise immediately, not at slot time.

## Policy resolution

Diagnostic policy is a property of the instrument/data, not a user setting.
The rule for a diagnostic column is resolved in this order (first match wins):

1. explicit `diag_rule` in the column's `[vid.<col>]` block — a
   site/logger-specific override, always wins;
2. the instrument model's `diag_rule` from the registry (`instruments.ini`),
   keyed by `[instrument.<handle>].model` — fluxit's single source of truth,
   mirroring EddyPro's internal table;
3. **unknown ⇒ the column is NOT filtered**, and a prominent WARNING names it.

The legacy `*_DIAG ⇒ implicit nonzero` catch-all is **retired**. The `*_DIAG`
suffix now only *identifies* which columns are diagnostics; it never supplies
a rule. Silently discarding a whole species on a guessed `nonzero` is
impossible by construction — an unresolved policy fails safe (no filtering)
and is loud, never silent. As a second guard, screening that removes >90% of
an instrument's samples emits a WARNING regardless of how the rule resolved.

### Why no name-based heuristic can work (evidence)

One ICOS raw file carries two diagnostic columns with **opposite** conventions
side by side:

| column   | instrument | convention              | healthy      | error |
|----------|------------|-------------------------|--------------|-------|
| `GA_DIAG`| LI-7200    | bit field, 1 = OK/bit   | 8190, 8191   | bits cleared |
| `SA_DIAG`| Gill HS    | cycling counter         | 1…10         | 0     |

Over 2.16 M samples, `SA_DIAG` was uniform 1–10 with 965 zeros (0.045%), and at
every zero the sonic columns were `-9999` while the IRGA columns stayed valid.
Applying `nonzero ⇒ bad` fails in **opposite** directions on the same file: it
discards 100% of the gas (`GA_DIAG` — the crash we hit), and it would discard
the 99.955% healthy wind samples while keeping only the `-9999` error rows
(`SA_DIAG`) — silently corrupting wind instead of crashing. No heuristic keyed
on a column's *name* can serve both. Policy must be declared per instrument
(registry/metadata); an unresolved policy must fail safe. Regression:
`test_opposite_conventions_adjacent_columns`.

Note the sonic error rows are already `-9999`, which the `io` missing-value
sentinel converts to NaN *before* this step — so leaving an un-declared Gill
`SA_DIAG` unfiltered loses no error handling. A site that still wants it
actively screened can declare the counter rule per-VID (`diag_rule = below 1`,
i.e. bad iff the counter is 0). fluxit ships **no** Gill default because the
convention varies within Gill (some models treat 0/10/11 as healthy), and a
wrong default would mis-screen — exactly the failure this design forbids.

## Metadata schema

Add an optional `diag_rule` key to `[vid.<LABEL>@<HANDLE>]` blocks for
diagnostic columns:

```ini
[vid.TRANSMITTANCE@B]
source_units = percent
diag_rule = below 5

[vid.CLEAN_FLAG@B]
source_units = dimensionless
diag_rule = nonzero        ; explicit; no implicit default exists

[vid.GA_DIAG@C]
source_units = dimensionless
; no diag_rule → resolved from the instrument model (or unfiltered + warned)
```

A column is treated as a **diagnostic** iff its VID has `diag_rule` in
metadata, OR its base label matches the `*_DIAG` pattern. The suffix only
*identifies* the column; the rule itself comes from the resolution order
above (VID override → instrument-model registry → unfiltered). Diagnostic
columns are auxiliary — their values are NEVER NaN'd themselves; they're read
to construct the bad-mask, then left alone.

## Multi-diagnostic per instrument: disambiguation

**Decision**: option (A) — require unique VID labels per column.

FluxIT's metadata profile uses `<LABEL>@<HANDLE>` and `LABEL` is positional
in the `columns =` list. If a user has two diagnostic columns on
analyser `B` (e.g. Transmittance + Clean_Flag), they MUST give them
distinct labels. Two columns labelled `GA_DIAG@B` would silently
collide in the DataFrame; we don't paper over that.

This means the "is this column a diagnostic?" classification stops
being purely label-pattern-based (`*_DIAG`) and becomes "any VID with
`diag_rule` in its metadata, plus the legacy `*_DIAG` pattern for
back-compat."

OF used auto-suffixing (`ga.1_GA_DIAG_8`, `ga.1_GA_DIAG_16`); FluxIT
doesn't — its metadata is human-authored and unique-label-per-column
is a reasonable user contract.

## Driver implementation

Standard FluxIT driver pattern (`basic`/`none`/`custom` + `failure_policy`):

```ini
raw.filter_diagnostic_flags = basic                ; default; was 'none' in old configs
raw.filter_diagnostic_flags.failure_policy = fail
```

**No** separate sonic threshold knob — slot-skip on excessive sonic
diagnostic flagging is handled exclusively by the existing
`raw.max_missing_percent` (default 30). One threshold, one place.

Algorithm:

1. Identify diagnostic VIDs (`diag_rule` present, OR `*_DIAG` label) and
   resolve each one's rule (VID override → instrument-model registry →
   unfiltered + WARNING). Only resolvable columns are screened.
2. For each instrument handle `H` that owns at least one diagnostic VID:
   - For each diagnostic VID on `H`, evaluate its rule on the column
     values → per-sample bool mask. NaN → bad.
   - OR the per-sample masks across all of `H`'s diagnostic VIDs →
     per-instrument bad-mask.
   - Apply the mask to all **data** columns belonging to `H`
     (skip the diagnostic columns themselves). Use `vid_inst_map`
     in `df.attrs` to identify ownership.
3. Slot-skip behaviour: covered automatically by the downstream
   `_check_max_missing` test in `slot_task` — if a sonic-instrument's
   bad-mask drives the missing-percent above `raw.max_missing_percent`,
   the slot is skipped with the standard reason. No new logic.

Steps 1-2's mask is built in one function, `instrument_diag_masks`, and
`meas_statistics` calls it too (2026-11-10, fluxit-080). That step runs
earlier, on the signal as measured, so `<SPECIES>_MEAS_*` used to include the
records the analyser flagged: through an LI-7700 outage they reported a
frozen median with a sigma of 1e-20 while the CH4 flux was rightly empty.
Under `basic` it now leaves out, per gas column, the records its instrument's
mask flags, without NaN'ing anything in the frame; under `none` and `custom`
it takes every record (a custom callable yields no mask). One function keeps
the two steps from disagreeing about which records an analyser flagged.

## Logging

* DEBUG per rule: `diag_rule(<rule>) on <col>: flagged <N> samples`
* INFO per instrument: `filter_diagnostic_flags: instrument <H> NaN'd <Y>/<N> records (<pct>%)`
* No special sonic-warning — `_check_max_missing` already logs slot skips.

## Output / NREX columns

**Both per-variable and per-instrument** (option iii). They carry
different information:

* `<COL>_DIAG_NREX` — count of records on which `COL` was NaN'd by the
  diagnostic screen. Per-variable storage is consistent with the
  existing `<COL>_ABSLIM_NREX` and `<COL>_SPIKE_NREX` columns and lets
  users sum them per column for total-exclusion accounting. Within
  one instrument the value is the same across that instrument's
  variables (because the bad-mask is per-record-per-instrument by
  design) — that's redundant *within* the instrument but not *across*
  the slot, since other instruments' counts differ.
* `<HANDLE>_DIAG_NREX` — per-instrument summary, captures the bad-mask
  size cleanly. Useful at-a-glance and avoids forcing the user to pick
  any single column to read it from.

Storage:
* `res.raw["nrex.diag.<col>"] = <count>` for each affected variable
* `res.raw["nrex.diag.<handle>"] = <count>` for each instrument the
  screen ran on (a resolvable rule and at least one data column), 0 in a
  half hour it flagged nothing (fluxit-229; before, only an instrument
  with a record flagged had a count, so a clean half hour and a column
  no rule screens were the same empty cell). An instrument whose
  diagnostic column has no rule (csi-week's CSAT3, `model = csat3`, which
  the registry gives none) has no count: its columns stay empty.

Output writer maps those to `<COL>_DIAG_NREX` and `<HANDLE>_DIAG_NREX`
columns respectively.

The reduction's summary keeps the per-instrument count too, per half-hour,
under the same name, `nrex.diag.<handle>` (recipe 47, fluxit-233), so a plot
of the store can show what each rule dropped without a `process` run
(`filter_diagnostic_flags.diag_counts` takes it from the first anemometer's
pass; `onboard_products._add_diag_counts` writes it). The half-hour's
records are the summary's `n_total_<col>` of any of its columns, the
instrument's diagnostic column included. The per-column copies are not kept:
within an instrument they all equal its count. An instrument no rule screens
has no key, so its summary column is empty, as its output columns are.

Note on the `<COL>_ABSLIM_NREX` precedent: ABSLIM is genuinely
per-variable because thresholds differ per column (CO2 caps at 900 ppm,
H2O at 40 mmol/mol — the same record can fail one and pass the other).
DIAG's bad-mask is per-instrument, so its per-variable counts ARE the
same number for all of an instrument's variables — but the storage
shape stays the same as ABSLIM for consistency.

## ep2fluxit converter changes

Two EP mechanisms map here:

1. **Native diagnostic columns** (`diag_72`/`diag_75`/`diag_77`, and since
   2026-10-19 the sonic's `anemometer_diagnostic`).
   Translated as `[vid.GA_DIAG@<handle>]` / `[vid.SA_DIAG@<sonic>]` with no
   `diag_rule`; the rule is resolved at runtime from the instrument model in
   `instruments.ini` (the LI-COR bit-field masks above, matching EP's
   per-model `ibits` tests — not a `nonzero` threshold; the EC100 word of a
   CSAT3A/B). If the model declares no `diag_rule`, ep2fluxit emits a MANUAL
   caveat naming the override key and the grammar, and the metadata gate
   refuses the pair (`diag-rule-missing`) until the user declares one: no
   rule is invented from a variable's name (the METEK uSonic-3 is the case
   in hand, task 017). The ICOS raw-file `SA_DIAG` resolved from a file
   header (`--raw-sample`) is the one column written with `diag_rule = zero`,
   because that is the ICOS convention. Note: per `EP_DIFFERENCES.md §7d`, EP
   only auto-applies these for `.ghg` input; for ASCII CSV the user controls
   `col_diag_72=N`.
   The LI-7200's `co2_signal_strength_7200` is translated as
   `SIGNAL_STRENGTH@<7200>` in percent (the instrumental column the drift
   proxy and the per-slot median read); `h2o_signal_strength_7200` is
   reported, not declared, since the vocabulary has one signal strength per
   instrument (`aqueduct/DECISIONS.md` 381); `avg_` and `delta_` stay
   untranslated.
   Both behaviours map cleanly to FluxIT since FluxIT doesn't have implicit
   filtering — the user's FluxIT `[vid.GA_DIAG@B]` declaration is the
   single source of truth.

2. **Custom flag filter** (`flag1_column..flag10_column` + thresholds).
   Different scoping semantics: EP drops the *whole record across all
   instruments*; FluxIT per-instrument. Translate each non-default
   `flag<N>` block into a `[vid.<LABEL>@<HANDLE>]` with the appropriate
   `diag_rule` (`above` or `below` depending on `flag<N>_upper`), and
   emit a `manual` caveat in the conversion report explaining the
   per-record vs per-instrument scoping difference. NEXT.md already
   notes the missing user-flag facility — this delivers it.

## Tests (new file: `tests/test_filter_diagnostic_flags.py`)

**Rule unit tests** — one per kind, each constructs a tiny DataFrame
with passing samples + failing samples + a NaN, asserts the bad-mask:

* `test_rule_nonzero` — value != 0; NaN → bad.
* `test_rule_below` — value < X; NaN → bad.
* `test_rule_above` — value > X; NaN → bad.
* `test_rule_outside` — value < LO or > HI; NaN → bad.
* `test_rule_bitmask_li7200` — `bitmask 4576 4576` keeps 8190/8191, rejects
  8159/4095; NaN → bad. Plus `_li7700_expected_zero`, `_hex_equals_decimal`.
* `test_rule_parser_rejects_bad` / `test_rule_bitmask_rejects_bad` — malformed
  rule (incl. a `bitmask` `expected` with bits outside `mask`) raises at load.

**Integration tests** — end-to-end via the driver:

* `test_multi_diag_one_instrument` — two diag VIDs on `B`
  (Transmittance + Clean_Flag), independent rules, OR semantics on the
  per-sample mask. Verify both diag columns coexist as distinct
  DataFrame columns (no collision).
* `test_per_instrument_scope` — diag on `B` fires; columns owned by
  `A` (sonic) and `C` (other GA) are unchanged at those rows; columns
  on `B` are NaN at those rows.
* `test_slot_skip_via_max_missing` — sonic diag bad on > 30% of
  records → downstream `_check_max_missing` skips the slot. Confirms
  we don't need a separate sonic threshold.
* `test_backcompat_sa_diag_nonzero_clean_slot_is_noop` — `SA_DIAG@A` with an
  explicit `nonzero` rule on an all-zero column is a no-op.
* `test_registry_resolves_li7200_bitmask_by_model` /
  `test_all_healthy_li7200_diag_is_noop` — with no per-VID rule, the LI-7200
  model supplies `bitmask 4576 4576`; 8190/8191 retained (the BE-Bra case),
  cleared bits screened.
* `test_unknown_model_diag_not_filtered_and_warns` — a `custom`/unrecognised
  analyser leaves the diagnostic column unfiltered and logs a WARNING.
* `test_high_loss_fraction_warns` — screening away >90% of a species warns.
* `test_nrex_columns` — verify both shapes:
  - `res.raw["nrex.diag.<col>"]` populated for each B-data column
    with the same count (per-instrument bad-mask size);
  - `res.raw["nrex.diag.<handle>"]` populated per instrument that had
    flagged records;
  - output writer surfaces `<COL>_DIAG_NREX` and `<HANDLE>_DIAG_NREX`
    columns.

## Backward compatibility

Every existing test snapshot under `tests/e2e/configs/` sets
`filter_diagnostic_flags = none`. None of those declare a `diag_rule`.
After this change:

* Default value of `raw.filter_diagnostic_flags` flips from `none` to
  `basic` (the new behaviour). With no `diag_rule` in metadata and no
  legacy `*_DIAG` columns, the driver is a no-op, so existing tests
  continue to pass.
* Snapshots that DO have `*_DIAG` columns (`bedor_test1_fratini12_3weeks`,
  several DE-Geb / FR-Fon snapshots) currently set `filter_diagnostic_flags
  = none`. With `basic` enabled they would start filtering — but only for
  columns whose model declares a `diag_rule` in `instruments.ini` (LI-COR
  IRGAs now do). The screen uses the model's bit-field mask, not `nonzero`,
  so healthy values like 8190/8191 are retained. Decide per snapshot whether
  to keep the explicit `none` (matches the original comparison) or let the
  default screen (better correctness); run the e2e batch and re-snapshot any
  that diverge.

## Estimated scope

| Piece | Lines |
|---|---|
| `metadata.py` rule parser + types | ~40 |
| `filter_diagnostic_flags.py` driver | ~150 |
| `tests/test_filter_diagnostic_flags.py` | ~150 |
| `ep2fluxit/_eddypro.py` flag<N> translation | ~30 |
| `output.py` / writer NREX wiring | ~20 |
| `EP_DIFFERENCES.md` update | small |
| `docs/NEXT.md` strike "Custom flag filter" TODO | small |

Total ~400 LOC + ~150 test LOC.

## Open follow-ups not in this design

* What is open — instrument-specific diag-bit decoders (a `diag_decoder`
  layer ahead of the rule), what a NaN diagnostic means, the e2e snapshots
  that all run with the screen off — is kept in `../NEXT.md`,
  "Diagnostics". Bit decoding is out of scope here on purpose: the rule
  grammar is intentionally simple-numeric.
* Sonic record-level vs per-variable filtering parity with EP §7e
  (EP drops full record on sonic-bad, per-variable on IRGA-bad). FluxIT's
  per-instrument scoping is more granular and is the deliberate choice.
