# FluxIT documentation index

Every document in the repository, one line each, **sorted by lifetime** —
because "can I trust this today?" is the first question a reader has, and a
topic-sorted tree cannot answer it.

| Genre | Lives in | Contract |
|---|---|---|
| **Canon** | `docs/*.md`, `docs/design/` | Must be true **today**. Edited in place. A stale canon doc is a bug. |

---

## Canon — must be true today

| Document | What it answers |
|---|---|
| [`../README.md`](../README.md) | The front door, for users: what FluxIT is and why it was built, a little history, the four phases, install, run, where the documentation is, license |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Developer notes (the former root README): architecture, execution model, both pipeline pathways, installation |
| [`DEVELOPER.md`](DEVELOPER.md) | Developer reference moved out of CLAUDE.md: repository layout, full command reference, the driver pattern, metadata INI structure, test data, full documentation rules |
| [`DESIGN.md`](DESIGN.md) | The science: equations, assumptions, variable-label tables. Paper-ready, LaTeX math; numbered design decisions (D1, D2) with their rejected alternatives |
| [`CONFIG.md`](CONFIG.md) | Every `project.ini` key the pipeline reads |
| [`RELEASING.md`](RELEASING.md) | How a release is made: version, tag, publish on GitHub; what the two workflows (`ci.yml`, `wheels.yml`) run, and what the organisation must allow for them |
| [`metadata/README.md`](metadata/README.md) | The metadata pair for whoever writes it from their own records, by script: the model (the base is the earliest state, dated rows move it forward, overrides shadow), the base file section by section, the change log in both formats and what a row can and cannot do, the overrides, how to check the output, a worked history. Beside it in `metadata/`: the reference base that declares every key, its change log in both formats and its overrides, all validated by the test suite; and `PROMPT.md`, the second half of a prompt for a coding agent asked to generate the pair from someone's records |
| [`TESTING_DESIGN.md`](TESTING_DESIGN.md) | Onboarding a new EC dataset into the E2E harness; the canonical EP-comparison sequence |
| [`ROADMAP.md`](ROADMAP.md) | The short public roadmap, for users and contributors: what FluxIT does not do yet and what is planned, by area, with the known limitations a user would hit. A summary; the full backlog is kept internally |
| [`INSTRUMENT_REGISTRY.md`](INSTRUMENT_REGISTRY.md) | CANON. The instrument registry and its completeness contract: a named model is usable only when every spec the engine reads is sourced, else it is treated as generic and the gate refuses the run. What each key feeds, how integrated systems are read by role, which entries are described (22), incomplete (29) or generic (3) and why, the open closed-cell question, how to fill an entry |
| [`FLUXNET_ALIGNMENT_DEFERRED.md`](FLUXNET_ALIGNMENT_DEFERRED.md) | The FLUXNET-output alignments deferred past Tier 1–3 and what became of each: Tier 4 delivered (and how the delivery differs from the proposal), the Tier 5 columns skipped by design with the reason. No longer a queue; what is open is in `NEXT.md` |

### Canon — per-subsystem design

| Document | What it answers |
|---|---|
| [`design/diagnostic-filtering.md`](design/diagnostic-filtering.md) | Per-instrument diagnostic-flag screening; the `diag_rule` grammar. **Implemented** |
| [`design/column-filtering.md`](design/column-filtering.md) | Every stage that filters, selects or classifies a column, raw load → flux output |
| [`design/biomet-onboarding.md`](design/biomet-onboarding.md) | Biomet onboarding/processing/aggregation. **Part shipped, part proposal — read its status box** |
| [`design/biomet-tables.md`](design/biomet-tables.md) | Biomet tables that declare their layout: Campbell TOA5/TOB1 summary tables and an EasyFlux DL bundle's Biomet table (`format = campbell`), names and units from the header, records ending at their stamps; a plain CSV by the layout `[biomet]` declares (`format = csv`); what is left out and why; `biomet.data_dir` as a set of sources, walked, one bare name per file. **Implemented** |
| [`design/cospectral-tf-and-timelag.md`](design/cospectral-tf-and-timelag.md) | The cospectral transfer function is tied to the time-lag method: the $|H|^2$ derivation with its fixed-lag premise, what the in-situ correction applies today (G on covariance-maximised fluxes; √G in the Ibrom branch), the classification, the expected H₂O bias, and the three routes (with effort, effect and what would settle them) for when the decision is taken |
| [`design/timelag-optimisation.md`](design/timelag-optimisation.md) | `fluxit assess timelag` (EddyPro-style time-lag optimisation from the reduction's per-slot lags, H2O by RH class), the `optimized` method, lag inheritance between gases of one analyser, and since 2026-09-22 the statistics per period, cut where an instrument's metadata changes and at the days confirmed in `period_breaks` |
| [`design/concentration-drift.md`](design/concentration-drift.md) | Correcting fluxes for biases in gas concentration (Fratini et al. 2014): why a curvilinear calibration turns a concentration bias into a flux error, the three methods, where the anchors come from, and the two deliberate departures from EddyPro. **Implemented** |
| [`design/campbell-binaries.md`](design/campbell-binaries.md) | Campbell's TOB1 and TOB3 `.dat` and EasyFlux DL `.tar` bundles: placed by their own time stamps and onboarded in 30-minute pieces; a TOB3 decoded to the frame of its TOB1 conversion, every rule (byte orders, FP2, resolutions, footer flags, minor frames, the ring's reading order) the converter's; a bundle's tables known by their header and read as the TOB1 on disk; what is refused and why. **Implemented** |
| [`design/multiday-text.md`](design/multiday-text.md) | Delimited text holding several days: placed by the stamp column its profile declares (`TIMESTAMP@<handle>` with a format) and onboarded in 30-minute pieces; what "multi-day" is (more than a day and a chunk), which piece a boundary sample goes to (`input_timestamp_reference`), only pieces holding samples listed (bisection), a worker reading one piece's bytes, time order required, the refusal with its reason when no profile reads the stamps. **Implemented** |
| [`design/ghg-several-periods.md`](design/ghg-several-periods.md) | LI-COR `.ghg` archives holding several file periods (one `.data`/`.metadata` set per period): placed by each row's `Date` and `Time` and onboarded in 30-minute pieces; a piece read as its member would be if the logger had cut the file there; the piece rule (`input_timestamp_reference`); what is read; what is refused; biomet period by period. **Implemented** |
| [`design/identify.md`](design/identify.md) | `python -m fluxit.identify`: what each file under a set of paths is (raw EC data by reader, metadata, change logs, biomet by format, or ignored with the reason) and how FluxIT would read it, from a sniff; the kinds, what is read, the times, the template a name gives; the result grouped as the onboarding INI takes it (raw sources, base metadata, changes, overrides, biomet), conflicts and the empty case, and the JSON a UI reads. **Implemented** |
| [`design/onboarding-preflight.md`](design/onboarding-preflight.md) | The pre-flight: the raw files checked against their description before the first store write (`preflight` command, `[metadata] preflight` gate); the finding kinds, the proposals, the deletion of short or multi-slot files on record, the UI checklist contract, the corpus test |
| [`design/planar-fit.md`](design/planar-fit.md) | The planar-fit tilt correction as a store assessment: numbered decisions D1–D16 with their rejected alternatives (periods cut at sonic metadata changes, sectors and their fallback, OLS as in Wilczak and ECPack, what the output reports, the per-slot residual), the parity review against EddyPro's source, the first real-data run.; since 2026-09-22 the detection (D10–D16): period changes the metadata does not know proposed by `assess changes` and confirmed by the user in `period_breaks` (D10, decided), sector boundaries given or detected and carried per period in the file, a wandering plane flagged in the planes file and never cut into steps, the tilt as harmonics of direction. **Implemented** |
| [`design/changes.md`](design/changes.md) | `fluxit assess changes`: one verb and one file for the days on which a quantity of the record changed, a section per quantity, a model being four things (design, size, groups, its own test), the search confined to what is already known, confirmation as the consumer's setting and never the engine's act, the wander travelling with the fit, the time-lag model (D6: a floor of one sampling step, humidity as a quadratic, a class-by-class test); the next models (cut-off, north offset). **Implemented 2026-09-22, the tilt and the time lag** |
| [`design/planar-fit-continuous.md`](design/planar-fit-continuous.md) | The planar fit continuous in wind direction (`sectors = continuous`, D16): the tilt as harmonics of direction, the planar fit being the first, the order and a direction-independent cone chosen by the effective-sample BIC; what the tilt step applies (the tangent plane at the slot's mean wind, the roll from the derivative); against sectors, and against Ross and Grant 2015 read in full (same geometry, four differences of estimation). **Implemented 2026-09-22** |
| [`design/store-chunks.md`](design/store-chunks.md) | The store in chunks: the three durations that were one variable — *file duration* (metadata, `[Site] file_duration`), *chunk* (the store's hidden 5-minute unit) and *slot* (the flux averaging period, `[time] slot_minutes`, any multiple of 5 that divides 1440) — and decisions D1–D10 with their rejected alternatives: the index per file with chunks implicit, a file's samples never laid past the end of its own period, TOB1 cut by its time stamps, a slot read in one call, the reduction per slot, manifest 7. **Implemented** |

## Test-harness documentation

Lives with the tests, not here, because it is read while running them:

| Document | What it answers |
|---|---|
| `tests/e2e/PLAYBOOK.md` | Scripts, column mapping, regression testing |
| `tests/e2e/EP_DIFFERENCES.md` | Catalogue of known EddyPro/FluxIT divergences |
| `tests/e2e/TEST_LOG.md` | Per-test results: R², MaxAbsDiff, bugs found |
| `tests/e2e/E2E_BATCH.md` | Batch-run procedure |
| `tests/e2e/qc_compare/README.md` | Step-1 QC metrics vs RFlux `qcStat` |

## Not in version control

Deliberately gitignored, and deliberately **not** filed as evidence — they
are working documents, not repository content. Listed so their absence from
the tree above is not read as an oversight:

| Path | Why |
|---|---|
| `DATA_ANSWERS_desktop.md` | Local working document |
| `docs/design_handoff_fluxit_workflow/` | External design bundle |
