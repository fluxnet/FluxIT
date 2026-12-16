# FLUXNET-output alignment — what was deferred, and what became of it

This document collected the EP→FluxIT FLUXNET column alignments that were
**not** in the Tier 1–3 rollout, each for a go/no-go decision. The queue has
since been worked: every Tier 4 entry is delivered, two Tier 5 entries that
were "not coming back" came back, and the rest are skipped by design, with the
reason kept here. **What is still open is in `NEXT.md`, "FLUXNET
alignment"** — the fixed-schema question at the end of this file, the
header-padder of 5.6, the true per-record union of 4.5, the release-notes
wording — and is not tracked here. Statuses verified against the code on
2026-09-21 (`evidence/2026-09-21-backlog-consolidation.md`).

Tier 1–3 (timestamps, `PA`, thermo renames, `_USED` suffix, rotation
angles, sample-count bookkeeping, `NIGHT`/`SW_IN_POT`/`TDEW`/`VPD_USED`,
`BOWEN`/`TKE`/`TSTAR`, `*_SSITC_TEST`) are tracked separately and are
considered baseline for ICOS beta. This doc is everything beyond that.

All four `_USED` columns are written: `TA_USED`, `PA_USED`, `RH_USED` and
`VPD_USED` carry the values that entered the flux equations (biomet when used,
EC-derived otherwise), as the ICOS convention labels them. The bare FLUXNET
name belongs to the instrument that measures the quantity (owner, 2026-09-13):
where a biomet station reports them, `TA`, `PA` and `RH` are its means and the
eddy-covariance system's own become `TA_EC`, `PA_EC`, `RH_EC`; without biomet
the bare names are the EC system's measured means, written only where it
measures them (`run._merge_biomet_into_output`;
`evidence/2026-09-13-biomet-in-output.md`). A column no slot of a run
calculates is not written.

---

## Tier 4 — Larger plumbing (all delivered)

### 4.1 `*_UNCORR` flux variants — DELIVERED

EP outputs the uncorrected flux alongside the corrected one, across H, LE,
FC, FH2O, TAU, USTAR, MO_LENGTH, and ZL; some QC pipelines flag suspect slots
as `|F − F_UNCORR|/|F| > threshold`.

Delivered as EP defines it — Flux0, with no spectral, density or humidity
correction, not merely the pre-SCF flux this entry first proposed.
`H_UNCORR` and `F<gas>_UNCORR` are flattened from the pre-correction flux
entries (`run._flatten_sa_results`); `output_fluxnet.derive_uncorr_fluxes`
adds `LE_UNCORR` / `ET_UNCORR` from `FH2O_UNCORR`, `TAU_UNCORR` /
`USTAR_UNCORR` from the final value over its SCF, and `MO_LENGTH_UNCORR` /
`ZL_UNCORR` recomputed from the uncorrected u* and H.

**Decision**: closed, nothing to size.

### 4.2 STAGE1 / STAGE2 / SS / SS_TEST / NSR / CORRDIFF — DELIVERED

Delivered in `output_fluxnet.derive_stage_ss_nsr_corrdiff`, per flux and for
every declared species, **with the meanings EP's source gives the columns**
(`write_out_fluxnet.f90:343-365`), which are not the ones this entry first
assumed: `*_STAGE1` and `*_STAGE2` are *fluxes*, not partial flags.

| Column | Content |
|---|---|
| `*_STAGE1` | EP's Flux1, the post-Burba flux. FluxIT runs no Burba correction, so `STAGE1 == UNCORR` |
| `*_STAGE2` | EP's Flux2: after WPL and the humidity correction, before the spectral correction |
| `*_SS` | the Foken & Wichura stationarity deviation, % |
| `*_SS_TEST` | the partial flag derived from it (Mauder–Foken `PartialFlagLF`, 1..9) |
| `*_NSR` | Mahrt 1998 non-stationarity ratio (`qc.m98`) |
| `*_CORRDIFF` | `(final − UNCORR) / final` |
| `*_SSITC_TEST` | the combined Mauder–Foken flag (0/1/2), Tier 3 |

EP skips LE and ET for SS / SS_TEST / NSR, since they share H2O's
stationarity; FluxIT follows.

**Decision**: closed, nothing to size.

### 4.3 Storage flux estimates (`SC_SINGLE`, `SH_SINGLE`, `SLE_SINGLE`, `SCH4_SINGLE`, `SET_SINGLE`) — DELIVERED

EP's "single-point" storage flux:

`SC = (CO2(t_end) − CO2(t_start)) × z / Δt`

where `z` is measurement height, `Δt` is slot duration. Same form for
each scalar.

**Delivered**, against this entry's own recommendation to defer:
`storage.compute_single_point_storage` is a direct port of EddyPro's 1-point
formulas (`src_rp/storage.f90`), from the change of the slot *mean* between
consecutive slots, for every declared species plus `SH_SINGLE`, `SLE_SINGLE`
and `SET_SINGLE`. The slot-independence problem this entry raised was solved
without touching the store: storage is computed at the orchestrator
(`OrderedWriter`), where slot order is enforced. It is skipped for the first
slot of a run, across a gap or restart, and when an input is missing.
Profile storage is not computed. Beside each `_SINGLE` column the output
carries FLUXNET's own name for the term (`SC`, `SH`, `SLE` …), filled from
a profile source where one exists and from the single point elsewhere, with
`<term>_SOURCE` saying which; with no profile source yet, each equals its
`_SINGLE` twin.

**Decision**: closed, nothing to size.

### 4.4 Random uncertainty (`*_RANDUNC_HF`) — DELIVERED

This entry described FluxIT as not computing random uncertainty. That is
no longer true and the entry is kept only to close it. Finkelstein & Sims
(2001) is implemented in
[`steps/flux/random_uncertainty.py`](../src/fluxit/steps/flux/random_uncertainty.py),
runs on the processed, timelag-aligned series, and reaches the output as
`<FLUX>_RANDUNC_HF` through
[`output_fluxnet.py`](../src/fluxit/output_fluxnet.py), each column scaled
into its flux's units. The lagged integral is computed by FFT
(`fluxit/lagsums.py`).

**Decision**: closed, nothing to size.

### 4.5 `CUSTOM_FILTER_NR` / `CUSTOM_FILTER_NREX` — DELIVERED, as an approximation

EP scope: per-record (any flag fires → whole record dropped from the
slot count).
FluxIT scope: per-instrument (already documented in `docs/design/diagnostic-filtering.md`).

Both columns are written (`output_fluxnet.derive_sample_counts`), with
`CUSTOM_FILTER_NR = FILE_NR − CUSTOM_FILTER_NREX`. The per-record union this
entry proposed — `nrex.diag.union`, the count of records on which **any**
instrument's mask fired, an extra OR across instruments in
`filter_diagnostic_flags.py` — was not built: the union is **approximated by
the maximum** of the per-instrument `<HANDLE>_DIAG_NREX`, exact when one
instrument's bad records contain the others' and an under-count otherwise.

**Decision**: closed as delivered; the exact union is tracked in `NEXT.md`.

---

## Tier 5 — Cannot align (or shouldn't)

Written as "these are *not* coming back". Two of them did (5.1, 5.7); 5.3,
5.4 and 5.5 stand as decisions, and are to be named in the ICOS beta release
notes so testers do not flag them as bugs (`NEXT.md`).

### 5.1 BADM site/instrument descriptors (~50 columns) — DELIVERED

`BADM_LOCATION_LAT`, `BADM_LOCATION_LONG`, `BADM_HEIGHTC`,
`BADM_INST_MODEL_GA_*`, `BADM_INST_HEIGHT_SA`,
`BADM_INSTPAIR_*_SEP_GA_*`, etc.

This entry argued for skipping them as informational. The opposite was
decided, for a reason it did not foresee: **metadata is dynamic**, and the
output row is where a downstream package reads it (suite contract,
`../../CLAUDE.md`: the per-row `BADM_LOCATION_*`, `BADM_HEIGHTC`,
`DISPLACEMENT_HEIGHT` and `ROUGHNESS_LENGTH` are the source of truth, not the
store). `output_badm.py` derives the columns per slot from the metadata
timeline and `instruments.ini`, so a change mid-record reaches the row. Two
departures from EP, deliberate: gases are enumerated as configured, not as
EP's fixed quartet with a `_GA_NONE` placeholder, and an open path's tube
fields carry the error label rather than zero.

### 5.2 Per-instrument diagnostic bit decoders (~30 columns)

`INST_LI7200_AGC_OR_RSSI`, `INST_LI7200_AUX_IN`, `INST_LI7200_CHOPPER`,
`INST_LI7200_DELTA_P`, `INST_LI7200_DETECTOR`, `INST_LI7200_HEAD_DETECT`,
`INST_LI7200_PLL`, `INST_LI7200_SYNC`, `INST_LI7200_T_IN`,
`INST_LI7200_T_OUT`, similarly for `LI7500_*`, `LI7700_*`.

These are EP's per-bit decode of LI-COR diagnostic words. FluxIT screens
diagnostic columns via the `diag_rule` mechanism
(`docs/design/diagnostic-filtering.md`) — semantically richer (any analyzer, any
column) but not bit-decoded.

**Why skip**: requires per-instrument bit-layout tables for every
analyzer model. Out of scope for the rule grammar by design. A
`diag_decoder = li7200_v8` layer could fill this in if there is demand; the
idea is kept in `NEXT.md`, "Diagnostics".

### 5.3 Footprint columns (~10)

`FETCH_10`, `FETCH_30`, `FETCH_50`, `FETCH_70`, `FETCH_80`, `FETCH_90`,
`FETCH_MAX`, `FETCH_OFFSET`, `FOOTPRINT_MODEL`.

EP runs Kljun et al. 2004 / 2015, Hsieh et al. 2000, or Kormann &
Meixner 2001 footprint models. FluxIT doesn't.

**Why skip**: footprint computation is a downstream concern; FluxIT's job
is fluxes. Users who need footprints typically use a dedicated package
(`fluxfm`, `kljun15.py`) downstream of either EP or FluxIT.

### 5.4 Vickers & Mahrt 1997 sub-statistics (~80 columns)

`*_KID`, `*_LGD`, `*_KUR`, `*_SKW`, `*_P25`, `*_P75`, `*_MEDIAN`,
`*_VM97_TEST`, `*_ZCD` for each of {U, V, W, T_SONIC, CO2, H2O, CH4,
NONE} — EP's per-test diagnostic outputs from the Vickers-Mahrt 1997
despike battery.

FluxIT runs the **Vitale et al. 2020** battery instead, which emits its own
per-test stats (`*_FMR_STAT`, `*_LGD_STAT`, `*_LSR_STAT`, `*_KID_STAT`,
`*_M98_STAT`, etc.). These are FluxIT-only and structurally similar but not
1:1 with VM97.

**Why skip**: different test batteries. Forcing FluxIT to emit VM97 names
when FluxIT doesn't run VM97 would be misleading. Vitale et al. 2020 is
intentionally more comprehensive (Vitale et al. 2020).

**Tester messaging**: "FluxIT ships per-test QC stats under
`*_<test>_STAT` / `*_<test>_FLAG`; the VM97 columns are EP-specific."

### 5.5 EP-Ibrom07 binned co-spectra (~10 columns)

`W_T_SONIC_COV_IBROM`, `W_T_SONIC_COV_IBROM_N0004`, ..., `*_N1626`.

EP emits the band-integrated cospectrum at fixed normalized-frequency
bins as part of its Ibrom et al. 2007 spectral correction. FluxIT uses
**Fratini et al. 2012** (which doesn't decompose this way).

**Why skip**: tied to EP's specific spectral-correction algorithm. FluxIT's
in_situ produces different (and arguably more informative) per-bin
stats, stored with the reduction (`ec/reduction/` in the store).

### 5.6 `NONE_*`, `FNONE`, `FNONE_*` — fourth-gas placeholder (~30 columns)

EP reserves a "fourth gas slot" (`gas4`/`NONE`) for unconfigured species
and emits empty columns for it (`NONE_KID`, `FNONE_SCF`, etc.) so the
column layout is fixed regardless of which gases are present.

FluxIT simply doesn't emit columns for absent species — cleaner downstream,
but breaks fixed-schema parsers.

**Why skip**: FluxIT's variable-schema is a deliberate design choice. If
ICOS pipelines need a fixed schema, the right fix is a header-padder in
the writer (~20 LOC, opt-in via `output.fixed_fluxnet_schema = true`). Not
built; kept in `NEXT.md`.

### 5.7 Static method-echo columns — DELIVERED

EP echoes algorithm choices into every output row:
`AOA_METHOD`, `AXES_ROTATION_METHOD`, `BURBA_METHOD`,
`DETRENDING_METHOD`, `DETRENDING_TIME_CONSTANT`,
`SPECTRAL_CORRECTION_METHOD`, `WBOOST_APPLIED`, `WPL_APPLIED`,
`MANUFACTURER_*`, `LOGGER_SWVER_*`, `RESPONSE_TIME_*`, `HPATH_*`,
`VPATH_*`, `ROUGHNESS_LENGTH`, `DISPLACEMENT_HEIGHT`.

The method codes are constant across a run; the instrument ones are not, and
follow the metadata timeline.

Delivered: `output_fluxnet.derive_method_echo` writes `AXES_ROTATION_METHOD`,
`DETRENDING_METHOD` with `DENTRENDING_TIME_CONSTANT` (EP's spelling),
`WPL_APPLIED`, `SPECTRAL_CORRECTION_METHOD` and `WBOOST_APPLIED` as EP's
integer codes, and `AOA_METHOD = 0` and `BURBA_METHOD = 0`, because FluxIT
runs neither correction. `output_badm.py` writes `MANUFACTURER_*`,
`LOGGER_SWVER_*`, `RESPONSE_TIME_*`, `HPATH_*`, `VPATH_*`,
`ROUGHNESS_LENGTH` and `DISPLACEMENT_HEIGHT`. `FOOTPRINT_MODEL` is left unset
(5.3).

---

## Open question for ICOS evaluation

*Still open; tracked in `NEXT.md`, "FLUXNET alignment". The
argument is kept here.*

Should FluxIT ship a **fixed-schema FLUXNET writer** that always emits the
exact EP column set in the exact EP order — empty (or `NaN`/`-9999`)
when FluxIT doesn't compute the value — to maximize downstream tooling
compatibility? Or is the current variable-schema approach (FluxIT only
emits what it computes) the better design?

The fixed-schema approach has a higher one-time cost (writing the
column-order table for ~480 columns) but means downstream pipelines
key on **column names that always exist**, which is the dominant
robustness pattern in real-world FLUXNET consumers.

This decision was to be made before Tier 4 was sized. Tier 4 was delivered
under the variable schema, so the question is now only about the writer.
