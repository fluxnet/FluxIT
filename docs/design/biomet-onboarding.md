# Biomet — Design Notes (onboarding, processing, aggregation)

> # ⚠ PART DESIGN PROPOSAL, PART SHIPPED — check each claim below
>
> This document is a **design proposal from the 2026-06-01 → 2026-06-19
> conversations**. It has twice been read as a specification of what FluxIT
> does. Roughly the onboarding half has since been built, **to a materially
> different layout than proposed here**; the processing and QA/QC half has
> not. Verified against the code on **2026-09-07**.
>
> **Built since — but read the code, not the proposal below, for the shape:**
>
> * `fluxit onboard biomet` and `fluxit onboard ec` **do** exist
>   (`_VALID_STREAMS = {"ec", "biomet"}` in `run.py`). `_VALID_COMMANDS` is
>   `{run, onboard, reduce, process, assess, validate-metadata}`.
> * **Biomet is written to the store**, by
>   [`src/fluxit/onboard_biomet.py`](../../src/fluxit/onboard_biomet.py) — at
>   the source's **native cadence** in **monthly** parquets, *not* as the
>   slot-aggregated artefacts **A**/**B** proposed below.
> * **Multi-file** ingestion: `biomet.data_files`, or `biomet.data_dir` +
>   `biomet.glob_pattern`; `data_dir` is a set of sources, one per line,
>   folders walked (fluxit-034). Sorted by name; on overlap the **later
>   file wins**; one bare name is one file.
> * Source formats, selected by `biomet.format`: `icos_l2` (default),
>   `ghg` (embedded `*-biomet.data` members) and, since fluxit-034,
>   `campbell` (TOA5/TOB1 summary tables, an EasyFlux DL bundle's Biomet
>   table) and `csv` (a plain CSV by the layout `[biomet]` declares); see
>   [biomet-tables.md](biomet-tables.md).
> * Biomet variable metadata lives in the **metadata timeline pair** under
>   `[biomet.vid.*]` sections — ICOS L2 needs none, the naming convention is
>   the metadata.
>
> **Still not implemented — do not cite, do not call:**
>
> * the subcommands `fluxit process biomet` and `fluxit aggregate biomet`
>   (`process` takes no noun; only `onboard` takes a stream and only `assess`
>   takes a type);
> * the QA/QC suite — range checks, stuck-value detection, cross-variable
>   consistency, gap-filling, derived variables (VPD, ALB and NETRAD are
>   harmonized *if present in the source*, never computed), replicate
>   collapse, `_SD` / `_N` companions (recognized in naming, ignored);
> * the "light despiking (MAD with z=5)" attributed below to the current
>   reader — **there is still no despiking of biomet anywhere in the codebase**;
> * multi-*source* merge and `[biomet.source.<id>]` config (multi-*file*
>   within one format is done; heterogeneous sources are not), and an
>   EP-style CSV reader (it is converted by `ep2fluxit --biomet-data`
>   instead).
>
> **Slot aggregation stayed at runtime**, in
> [`src/fluxit/biomet.py`](../../src/fluxit/biomet.py), deliberately: it
> depends on `time.slot_minutes`, a *processing* setting, so the same stored
> records must aggregate differently under 30- and 60-minute slots and neither
> answer belongs in the store. The legacy multi-profile reader is gone with its
> keys (`biomet.metadata_file`, `biomet.profile_id`, `[vid.*]` biomet sections,
> `biomet.despike.*`, `biomet.aggregation`, `biomet.input_timestamp_ref`).
>
> For the config keys that actually work, see the `[biomet]` section of
> [CONFIG.md](../CONFIG.md). For what was actually built and why, see
> 2026-09-04-store-rework.md §3 and
> 2026-09-06-ingest-report.md.

Status: **partially implemented — see the box above.** This document captures
the architecture agreed during the 2026-06-01 → 2026-06-19 conversations.
Spec details marked `(open)` await user input. The filename predates the
broadening of scope — the doc now covers onboard + process + aggregate.

Every section below is in the future tense even where the prose reads as
present tense. Sections that describe *current* behaviour are marked
**[CURRENT]**; everything else is **[PROPOSED]** — and `[CURRENT]` markers
predate the onboarding work, so verify them against the box above.

## Motivation

FluxIT currently ingests biomet at runtime in `src/fluxit/biomet.py`: each
call to `run` / `onboard` / `process` re-parses the biomet CSV, harmonizes
units, parses timestamps, aggregates to slot cadence, and injects per-slot
means into `res.bm`.

(The rest of this paragraph as originally written — "multiple source formats
are detected at runtime via a multi-profile mechanism in
`_load_biomet_file_with_profile`" — is **out of date**: that reader was
removed. Exactly one format is accepted now, the ICOS ETC L2 Meteo CSV, and
`biomet.metadata_file`, `biomet.profile_id`, `[vid.*]` biomet sections,
`biomet.despike.*`, `biomet.aggregation` and `biomet.input_timestamp_ref` no
longer exist as config keys.)

Three pressures motivate change:

1. **New bundled source formats are coming.** LI-COR `.ghg` archives (ZIP
   bundles, one per 30-min slot, containing raw EC + biomet + their two
   metadata files) and an analogous Campbell Scientific format. Detecting
   and parsing these at runtime via the profile mechanism is the wrong
   place for the work.
2. **ICOS interchange has a published L2 Meteo CSV format** (see reference
   below). FluxIT must be able to produce and consume that format.
3. **Biomet processing is flux-window-independent**, so the despike/QC/
   gap-fill/replicate-collapse work should be amortized once upstream of
   `process`, not redone every flux run.

## Subcommand structure — [PROPOSED, NOT IMPLEMENTED]

Verb-first, matching the existing `fluxit assess <noun>` precedent:

```
fluxit onboard ec              # current onboard behavior, disambiguated
fluxit onboard biomet          # new biomet onboarder
fluxit onboard                 # union (single sweep over bundles when applicable)
fluxit process ec              # current process behavior, disambiguated
fluxit process biomet          # new biomet processor (despike + future QA/QC suite)
fluxit aggregate biomet        # downsample artifact B to a target cadence
fluxit assess spectral-attenuations
```

Bare `fluxit onboard` and `fluxit process` preserve current behavior when
only EC config is present and call both halves when biomet is configured.

## Artifacts and dataflow — [PROPOSED, NOT IMPLEMENTED]

Two biomet artifacts, named `A` and `B`:

| Artifact | Cadence | Schema | Audience |
|---|---|---|---|
| **A** — raw harmonized | native | flexible; paired BADM-style metadata INI; replicates may use `_H_V_R` triplets | fluxit-internal intermediate (input to `process biomet`) |
| **B** — processed (ICOS L2 format) | native | ICOS L2 Meteo schema (single-row header, flat `_<n>` replicates, `_SD`/`_N` companions, `-9999` missing) | flux runtime; ICOS publishing; external consumers |

Dataflow:

```
   source(s) ──onboard biomet──► A ──process biomet──► B
                                                       │
                                aggregate biomet◄──────┤
                                       │               │
                                       ▼               ▼
                              B' (downsampled)   process ec reads B for
                                                 thermodynamics inputs
```

FluxIT can also *ingest* a user-supplied B (e.g. a real ICOS-published file
at 30-min cadence) directly, skipping `onboard biomet`/`process biomet`. The
schema is the same; cadence is whatever the file has.

The 30-min ICOS-published form is just B at 30-min cadence — not a distinct
artifact type. `aggregate biomet` is a downsampler on B that emits another B
with reduced cadence; schema unchanged.

## What "harmonized" means in artifact A — [PROPOSED, NOT IMPLEMENTED]

Strictly:

- **Names** → canonical taxonomy (case + spelling normalized; source aliases
  mapped to ICOS-master names).
- **Units** → fluxit canonical SI per `variables_taxonomy`.
- **Timestamps** → UTC. Source convention (start vs end of period, local
  standard vs UTC, DST handling) reconciled here.
- **Missing values** → NaN (source sentinels like `-9999` replaced).
- **Multi-source merge** → outer-join on the union timestamp grid; columns
  preserved with provenance via the paired metadata.

What is **not** applied to A:

- No despiking, no QC, no range checks.
- No gap-filling, no resampling.
- No aggregation (cadence stays native per source).
- No derived variables (VPD, ALB, NETRAD if not measured, etc. — computed
  at processing stage).
- No replicate collapse (sensors stay distinct).

A is the most-raw fluxit can offer the biomet processor.

## What `process biomet` does — [PROPOSED, NOT IMPLEMENTED]

Today: **nothing** — there is no biomet processing stage at all. (An earlier draft of this line claimed "light despiking (MAD with z=5)"; that described a reader that no longer exists and was never true of the current one.)

Eventually: a full biomet QA/QC suite — range checks per variable,
stuck-value detection, cross-variable consistency, gap-filling levels,
derived variables (VPD from TA+RH+PA, ALB from SW pair, NETRAD when not
measured, etc.), spatial aggregation across replicates to produce bare-name
primaries, computation of `_SD`/`_N` companions.

The output, B, conforms to the ICOS L2 Meteo schema and remains at native
cadence. Aggregation to a fixed cadence (e.g. 30-min for ICOS publication)
is a separate user step: `fluxit aggregate biomet`.

## ICOS L2 Meteo format — [CURRENT for the reader's input; the rest PROPOSED]

Verified against the
[ICOS ETC L2 Meteo DE-Tha file](https://meta.icos-cp.eu/objects/dqsPDP3mqAoo4Q_d14yQS86c).

**Timestamps.** Two columns — `TIMESTAMP_START`, `TIMESTAMP_END`, both
`yyyymmddHHMM`. Explicit interval; no start/end convention to assume.

**Header.** Single row of column names. **No units row.** Units are
implicit by ICOS spec / FLUXNET naming — fluxit's `variables_taxonomy`
carries them.

**Missing values.** `-9999` sentinel. Rows for slots where some variables
have no data still emit, with `-9999` in those columns (gap-tolerant
schema, gap-free timeline).

**Variable naming.** ALL-CAPS, underscore-separated. Examples from DE-Tha:

| Domain | Variables |
|---|---|
| Soil | `G_<n>`, `TS_<n>`, `SWC_<n>` |
| Atmosphere | `TA`, `PA`, `RH`, `VPD`, `WS`, `WD`, `TA_<n>`, `RH_<n>`, `VPD_<n>` |
| Radiation | `SW_IN`, `SW_OUT`, `LW_IN`, `LW_OUT`, `NETRAD`, `ALB` |
| PPFD | `PPFD_IN`, `PPFD_OUT`, `PPFD_DIF`, `PPFD_BC_IN` |
| Precipitation | `P`, `P_SNOW` |
| Other | `D_SNOW` |

Note variable name differences from the earlier speculative proposal
(superseded by this section):

| Earlier proposal | ICOS master |
|---|---|
| `Ta`, `Pa` | `TA`, `PA` |
| `Rn` | `NETRAD` |
| `LWin`/`LWout` | `LW_IN`/`LW_OUT` |
| `SWin`/`SWout` | `SW_IN`/`SW_OUT` |
| `PPFD{,d,r,bc}` | `PPFD_IN`/`PPFD_DIF`/`PPFD_OUT`/`PPFD_BC_IN` |
| `SNOWd` | `D_SNOW` |
| `Ts` | `TS_<n>` |
| `SHF` | `G_<n>` |

**Replicates** use flat `_<n>` indexing in B (the published form). The
full BADM-style positional information (depth, height, lat/lon offset)
lives in artifact A's paired metadata file and is published externally by
ICOS as BADM. When fluxit needs sensor positions internally, it reads A's
metadata alongside B.

**Companion statistics.** Variables that are spatially aggregated across
replicates carry `<var>_SD` and `<var>_N` columns (e.g. `G_1`, `G_1_SD`,
`G_1_N`). Single-source variables (`P`, `PA`, `TA`, `SW_IN`, ...) do not.
`variables_taxonomy` records the per-variable `has_SD_N` flag; the biomet
processor emits the companions when applicable.

**Cadence in published ICOS files is 30-min by convention**, but the
fluxit-produced B stays at native cadence. The reader at flux time accepts
any cadence and aggregates to the flux window. `aggregate biomet`
materializes a fixed-cadence variant on demand (e.g. for ICOS handoff).

## Flux output: only the flux-relevant fixed set — [SUPERSEDED 2026-09-13]

> **Superseded by the owner's decision of 2026-09-13: the per-slot biomet
> means are output columns**, under their FLUXNET names
> (`biomet.FLUXNET_BIOMET_NAMES`; an ICOS L2 source carries them already).
> The FLUXNET name belongs to the instrument that measures the quantity:
> the biomet station's for `TA`, `PA`, `RH`, radiation, soil and
> precipitation, the sonic's for `WS` and `WD`. The other measurement
> carries a suffix naming its source -- the EC system's own thermistor,
> barometer and hygrometer are `TA_EC`, `PA_EC`, `RH_EC`, a biomet
> anemometer `WS_BIOMET`, `WD_BIOMET` -- and an EC column is never
> overwritten (`run._merge_biomet_into_output`). The `_USED` columns still
> say which values the fluxes took. Evidence:
> `evidence/2026-09-13-biomet-in-output.md`. The text below is kept as the
> record of the earlier design and its reasons.

Current fluxit folds every biomet variable into the flux output file at
[run.py:2668-2671](../../src/fluxit/run.py#L2668): for each var in
`biomet.vars`, an output column is appended. This becomes obsolete.

Why removed:

- The full biomet timeseries already exists in artifact B. Duplicating it in
  every flux output row is wasteful and confusing.
- The flux output's purpose is fluxes and the thermodynamic quantities used
  to compute them, not the biomet record.
- The `_TD_SUFFIX_KEYS` machinery at
  [run.py:356-358](../../src/fluxit/run.py#L356) exists only to avoid name
  collisions between biomet bare-named columns and thermodynamic-derived
  columns. Without biomet bare columns in the output, the suffix becomes
  unnecessary — derived `TA`, `PA`, `RH`, `VPD`, `E`, `ES` use their bare
  names.

The flux output's biomet-related set is fixed: the thermodynamic quantities
fluxit already derives (`TA`, `PA`, `RH`, `VPD`, `E`, `ES`, `RHO_AIR`,
`RHO_CP`, `LAMBDA`, `RHO_D`, `RHO_W`, `Q`, `SIGMA`, ...), each populated
from biomet inputs when available and `biomet.use_for_td = true`, or from
fluxit-derived fallbacks otherwise. No biomet variables appear under their
raw bare names in the flux output.

Users wanting per-slot biomet alongside fluxes consult artifact B directly
(or join it to the flux output offline).

Implementation cleanup that follows from this:

- Remove the biomet-vars output loop at run.py:2668-2671.
- Remove `_TD_SUFFIX_KEYS` at run.py:356-358 and the `_TD`-suffix
  application throughout `_flatten_downstream` and the TD output loop.

## Variables taxonomy — [CURRENT: this one was done]

Rename `units_taxonomy.py` → `variables_taxonomy.py`. Reasons:

- The module classifies *variables* by physical type; units are derived
  downstream via `units_profiles.get_profile_units(profile)[vtype]`.
- New non-unit semantics are being added: aggregation rule, expected
  `_SD`/`_N` companions, eventually range bounds for QC.

Per-variable schema:

```
{
    "TA": {
        "class": "air_temperature",
        "canonical_unit": "K",
        "aggregation": "mean",
        "has_SD_N": True,
    },
    "P": {
        "class": "precipitation",
        "canonical_unit": "mm",
        "aggregation": "sum",
        "has_SD_N": False,
    },
    "WD": {
        "class": "wind_direction",
        "canonical_unit": "deg",
        "aggregation": "angular_mean",
        "has_SD_N": False,
    },
    ...
}
```

Aggregation values: `mean` (most state vars), `sum` (precipitation,
snowfall), `angular_mean` (wind direction — Yamartino, matching the EC
convention). Small enum, extend only when needed.

**Organization**: one module with sections (`# --- Shared ---`,
`# --- EC-specific ---`, `# --- Meteo-specific ---`). Splitting into two
files now would create an import-direction problem for the shared subset
(`TA`, `PA`, `RH`, `VPD`, ...). Revisit only if fluxit splits into `_ec`
and `_biomet` subpackages — then the taxonomy splits naturally with them.

## Source formats to support — [PROPOSED, NOT IMPLEMENTED]

- **LI-COR `.ghg`** (standard ZIP, deflate compression — readable with
  stdlib `zipfile`, no 7z dependency). Each archive contains a biomet CSV
  + biomet metadata. Extraction is cheap (sub-ms per archive); a site-year
  (~17.5k archives) is dominated by filesystem `open()` overhead.
  Trivially parallelizable. Read entries in-memory via
  `ZipFile.open(name)`; do not extract to disk.
- **Campbell Scientific** bundled format (analogous to GHG; spec pending).
- **EP-style CSV** (currently handled via
  [src/fluxit/ep2fluxit/_biomet.py](../../src/fluxit/ep2fluxit/_biomet.py); will be
  subsumed as a source reader under `onboard biomet`).
- **Plain CSV / external loggers** (current biomet.py multi-profile
  fallback; subsumed similarly).
- **ICOS L2 Meteo CSV** (a user can hand fluxit a pre-made B and skip
  onboard + process).

Architecturally: one per-source reader per format, all feeding a common
harmonizer that produces A. Adding a new source later is just a new reader.

## What changes at runtime — [PROPOSED, NOT IMPLEMENTED]

- `load_biomet_bundle` collapses to: read artifact B (any cadence),
  aggregate to the flux window per
  `variables_taxonomy[var].aggregation`, inject bare-name primaries into
  `res.bm`. No more despiking at runtime, no multi-profile detection.
- `_TD_SUFFIX_KEYS` and its uses removed (no collision to disambiguate).
- The biomet-vars output loop removed.
- `ep2fluxit` biomet path subsumed: the EP→FluxIT converter calls the EP-source
  reader under `onboard biomet` rather than emitting a FluxIT biomet INI.

## Open questions

Resolved during 2026-06-01 → 2026-06-19:

- **#1** Native cadence in artifact A.
- **#2** Artifact B follows ICOS L2 single-row-header convention; units in
  taxonomy, not file.
- **#4** Replicates: bare names = primary; flat `_<n>` = individual sensors
  (B) or BADM `_H_V_R` (A); EC consumes only bare names; BADM-style
  positions in A's paired metadata.
- **#5** Timestamp columns: `TIMESTAMP_START` + `TIMESTAMP_END`; no `@BIO`
  suffix needed.
- **#7** Gap-tolerant: emit rows with `-9999` for missing variables in
  present slots.
- **#10** B materialized by `process biomet`; `aggregate biomet` produces
  downsampled variants on demand.
- **Biomet vars in flux output**: removed; only the TD fixed set remains
  with bare names.
- **Aggregation rule placement**: in `variables_taxonomy`.
- **`units_taxonomy` rename**: to `variables_taxonomy`, one module with
  sections.

Still open:

- **#3 Concrete taxonomy entries** for the ~46 ICOS L2 columns. For each:
  canonical name, class, canonical SI unit, aggregation rule (`mean`/
  `sum`/`angular_mean`), `has_SD_N` flag. Mechanical work once the
  canonical-unit choices are pinned (e.g. K vs degC for `TS` — leaning K
  internally to match EC convention).
- **#6 ICOS QA/QC spec for `process biomet`** — despike method/threshold,
  per-variable range bounds, cross-variable consistency, gap-fill rules.
  Authority is the ICOS ETC QA/QC document (needs lookup). MAD with z=5 +
  per-variable range bounds is the placeholder until then.
- **#8 Multi-source merge sub-decisions**:
  - Config layout for source declarations (`[biomet.source.<id>]`).
  - Replicate index assignment across sources (default: source order →
    H-index, with explicit per-source override).
  - Same-variable from multiple sources kept as distinct `_H_V_R`
    triplets in A; collapse to bare-name primary is a `process biomet`
    decision (config-specified or rule-based).
  - Cadence mismatch handled by union-timestamp-grid outer join with NaN
    sparsity.
