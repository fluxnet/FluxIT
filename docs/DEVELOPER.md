# FluxIT — developer reference

Canon, moved out of `CLAUDE.md` on 2026-11-08 so that it is not loaded into every call of every
session. `CLAUDE.md` says when to read which section. Keep it true as the code changes.

## Repository Layout

```
src/fluxit/
  run.py                  # Main pipeline orchestrator (slot_task, parallel dispatch)
  config.py               # Config loading and validation
  metadata.py             # INI metadata parsing (instruments, VIDs, profiles;
                          # a profile's optional, positional `names` and
                          # `name_instruments` are the file's own column
                          # names, read by nothing in the processing)
  metadata_validation.py  # Up-front validation of the metadata timeline
                          # (every distinct state + transitions); strict gate
                          # before every run, report shared with the UI
  metadata_keys.py        # Every metadata key described machine-readably in
                          # metadata_keys.toml (section, kind, type, Pint unit,
                          # meaning, accepted, values, absent, checks), package
                          # data; load() / lookup("instrument.B.tube_length").
                          # tests/test_metadata_keys.py holds it to the
                          # validator's keys
  notes.py                # The scrape's, the converter's and the file clock's
                          # (what placing files assumed) notes, coded as the
                          # checks are: Note(level, code, subject, message,
                          # columns, source, values); NOTE_CODES (each code's
                          # origin and meaning), SCRAPE_NOTE_CODES, NOTE_VALUES
                          # (the values a code carries); a note that repeats a
                          # check's code and subject is dropped
  plausibility.py         # The reduction's plausibility notes over the summary's
                          # per-slot means: air-temperature-implausible (TA, the
                          # EC system's or the biomet's thermodynamics takes,
                          # far from the humidity-corrected sonic), written by
                          # reduce to the manifest's reduce_notes; no number
                          # changes
  io.py                   # Raw file I/O, unit harmonization
  onboard.py              # Raw files -> store. FORMATTING ONLY: VID naming,
                          # units, calibrations, daily parquets, metadata
                          # timeline. Derives nothing. Reads the union of
                          # io.raw_data_dir's sources (one per line), and of
                          # them only raw data of the kind the metadata
                          # declares (timeline.declared_raw, the file set the
                          # pre-flight checks); any other file is counted in
                          # the log. Readers by extension: text (.csv/.txt;
                          # multi-day text cut by its stamp column), .dat
                          # (content-sniffed: TOB1 or TOB3 binary vs text),
                          # .ghg (zip; .data member, or several periods: see
                          # ghg_archive.py), .tar (EasyFlux DL bundle). Every
                          # file is laid on the store's 5-minute chunk grid
                          # (store.chunk_layout), never past the end of its
                          # own period; TOB1, TOB3, bundle, multi-period GHG
                          # and multi-day text files expand to one worklist
                          # entry per 30-min PIECE, cut by payload time.
  onboard_biomet.py       # Biomet source files -> store, at native cadence
                          # (monthly parquets). Multi-file; biomet.data_dir is
                          # a set of sources like io.raw_data_dir. Formats:
                          # icos_l2 (default; convention = metadata), ghg
                          # (embedded *-biomet.data members, named and their
                          # units declared by each -biomet.metadata, the DATAH
                          # header only where it is silent; pair-first units),
                          # campbell and csv (biomet_tables.py; store only).
                          # Optional retain_removed_sources keeps stored records
                          # from unlisted sources; per-file metadata signatures
                          # still detect a re-added source needing another read.
  biomet_tables.py        # Biomet tables that declare their layout: Campbell
                          # TOA5/TOB1 summary tables and a DL bundle's Biomet
                          # table (format campbell, by their header), a plain
                          # CSV by the layout [biomet] declares (format csv).
                          # Design: docs/design/biomet-tables.md
  identify.py             # `python -m fluxit.identify PATH...`: what each file
                          # under a set of paths is and how FluxIT would read
                          # it, grouped as the onboarding INI takes it (raw,
                          # base_metadata, changes, overrides, biomet), with
                          # conflicts, ignored files and the empty case; JSON
                          # or a table. Headers only, never the payload; a GHG
                          # archive's columns are named from its embedded
                          # .metadata. Design: docs/design/identify.md
  tob1.py                 # Campbell TOB1 binary reader (vectorized; FP2,
                          # Campbell epoch, 2-record time_range peek).
  tob3.py                 # Campbell TOB3 (ring-memory card format) reader:
                          # the frame Campbell's converter's TOB1 would give,
                          # column for column. Design:
                          # docs/design/campbell-binaries.md
  dl_bundle.py            # EasyFlux DL .tar bundles: Time_Series (TOB1, raw),
                          # Biomet (TOB1) and MetaData (TOA5) members, known by
                          # their table name, read as the files they are
  campbell_station.py     # Campbell's station-configuration table (loose or a
                          # bundle's metadata), known by its columns, mapped to
                          # metadata keys under the meanings of its COLUMNS
                          # table (documented / assumed). Design:
                          # docs/design/campbell-binaries.md D11-D12
  ghg_archive.py          # LI-COR .ghg archives holding several file periods
                          # (one .data/.metadata/-biomet.data set per period):
                          # cut into 30-min pieces by each row's own date and
                          # time, in the fields the period's .metadata names
                          # (col_N_variable date / time), else its DATAH row's
                          # Date and Time; each piece read as its own
                          # one-period archive would be; Seconds cross-checked
                          # on the DATAH row, warn-only, and as the coded note
                          # archive-clock (clock_notes, archive_clock_notes),
                          # which the scrape returns. Design:
                          # docs/design/ghg-several-periods.md
  campbell.py             # Which raw files are placed by their own payload
                          # stamps (TOB1, TOB3, DL bundle, multi-period GHG),
                          # asked the same way by onboarding, the
                          # name-collision check, preflight
  multiday_text.py        # Delimited text spanning more than a day, cut into
                          # 30-min pieces by the TIMESTAMP@ column its profile
                          # declares; refused with the reason when none does.
                          # Design: docs/design/multiday-text.md
  reduce.py               # Store -> ec/reduction/<slot s>/: per-SLOT summary, spectra,
                          # cospectra, correlations; iterates over the slots of
                          # the record at time.slot_minutes, which is part of
                          # every fingerprint. Hardcoded recipe, versioned by
                          # REDUCTION_RECIPE_VERSION.
  store.py                # The .fluxit store: manifest, file index (one entry
                          # per raw file, its chunks implicit), daily parquets
                          # of 5-minute CHUNKS, read_slot, incremental merge
  atomic.py               # Every store file is written to <name>.tmp beside
                          # itself and replaced in one step (retried while a
                          # Windows reader holds it): readers see old or new
  aggregates.py           # Aggregates dataclass (raw, st, cv, fx, td, tu, misc, scf, bm)
  columns.py              # Column naming conventions
  species.py              # Gas species registry (species.ini is the SOURCE
                          # OF TRUTH for the gas set: molar mass, plausibility
                          # bounds, sorbing flag, diffusivity, output scale),
                          # parse_species_form()
  variables_taxonomy.py   # What a variable IS: flux/storage naming and
                          # classification, registry-driven (no name heuristics)
  calibration.py          # Analyser calibration curves: absorptance <-> density,
                          # polynomial inversion, LI-COR co2app.conf parser
  drift.py                # Concentration-drift anchors and interpolation models
  xspectra.py             # Cross-spectra from the reduction: re-lag a stored
                          # cospectrum, coherence, phase, delay
  instruments.py          # The instrument database (instruments.ini) reader
  *.ini                   # The registries (species, instruments,
                          # metadata_types, config_types), opened beside the
                          # modules at run time: package data, like
                          # metadata_keys.toml, or a wheel lacks them
                          # (tests/test_package_data.py)
  context.py              # Per-slot deployment geometry (build_slot_context)
  timeline.py             # UTC offsets and the slot time base; FileClock places
                          # files and says what it assumed (assumption_notes)
  biomet.py               # Biomet variable naming and canonical units
  onboard_products.py     # The reduction's products: spectra, cospectra,
                          # quadrature spectra, correlations, autocovariances
  lenschow_noise.py       # A half-hour's white noise from its autocovariance
                          # (Lenschow et al. 2000; DESIGN.md D39)
  output_fluxnet.py       # The FLUXNET boundary: names, sentinels, DOY
  output_badm.py          # Per-row BADM site metadata columns
  compatibility.py        # ep2fluxit conversion helpers
  aliases.py / units_profiles.py / storage.py / utils.py
  constants.py            # Physical constants (RU, MW, RD, RV, MU, ...)
  units.py                # Pint-based unit conversion
  solar.py                # Solar position (NOAA/Meeus): elevation, is_daytime
  output.py / writer.py   # Output formatting (FLUXNET, SI, Human profiles)
  output_units.py         # The unit of every output column: <output>.units.json
                          # beside the output, read_units(<output path>)
  kernels.py              # The compiled kernels' warning when FluxIT runs their
                          # Python versions (an install without a C compiler)
  plugin_runner.py        # Plugin hook system (Python plugins; hook labels
                          # are dynamic — one per raw step, 15 today)
  lagsums.py              # Pairwise-complete lagged sums of two series for every
                          # lag at once (FFT): behind covmax timelag search, the
                          # LSR test's CCF and the Finkelstein-Sims integral.
                          # `LagSeries` prepares a series once for many partners.
                          # Same pairs/exclusions as the per-lag loops, to rounding;
                          # the loops stay next to each caller as the reference.
  stlplus.py              # NA-tolerant STL decomposition (NumPy port of R stlplus)
  clean_fluxes.py         # Standalone flux TIME-SERIES QC (Vitale et al. 2020 steps 2+3):
                          # severity flags + STL spike detection; separate tool —
                          # the pipeline handles raw data, this handles fluxes
  relations.py            # Fits on a cleaned run's relations: the energy balance
                          # line and ratio, the light-response hyperbolas and
                          # light bins; reads the output + flag frame, writes
                          # <stem>.energy_balance.json / .light_response.json
                          # (DESIGN.md D41, D42)
  report_bundle.py        # A report bundle for a station and a period (D45): the
                          # run's config, log and output rows, the store cut to the
                          # period in the store's format, the raw-file list; raw
                          # files copied only for named slots or --all-raw
  flux_totals.py          # One gap-filled flux (NEE, LE, H): its means by local-
                          # standard day (by week past WEEKLY_AFTER_DAYS) with the
                          # share filled, and its cumulative sum (g C m-2, MJ m-2);
                          # arrays in, a FluxTotals out, nothing written
  build_metadata_timeline.py  # Metadata timeline builder: one mode per source —
                          # --from-tar reads Campbell TAR Metadata tables over
                          # an authored base (DESIGN.md D44);
                          # --from-ghg scrapes embedded EddyPro .metadata from
                          # one or more sources, each a folder of .ghg archives
                          # (walked recursively) or one archive, as the flat
                          # folder holding their union would (payload never
                          # read: no column is named from a .data member;
                          # deduplicated; one archive name, one file;
                          # an archive of several periods dates each period
                          # by its own member's name) into base INI + changes
                          # CSV (profiles incl. the DATA row token and the
                          # columns' own names from the .metadata,
                          # Site.utc_offset from the Timezone line of a .data
                          # member's preamble, the one header read, as no
                          # .metadata declares a zone,
                          # Site.file_duration, file_name_template, biomet
                          # unit sections); --base validates an existing
                          # timeline pair. TELEMETRY KEYS (site position,
                          # analyser flow_rate) are live readings EddyPro
                          # writes per file: excluded from state detection
                          # (they are not metadata changes), kept in the base
                          # state, and reported once as a summary finding
                          # hinting jitter | step | drift.
                          # Future: CSI bundles.
  steps/
    raw/                  # Phase 1: despiking, QC, coord rotation, interpolation.
                          # `_despike_kernels.pyx`: the per-sample loops of
                          # mauder13 / vickers97, compiled (line-for-line from the
                          # `_*_pass_py` originals kept in despike_raw_data.py);
                          # vickers97's window nanmean/nanstd reproducing numpy's
                          # pairwise sum bit for bit (self-checked at import);
                          # vitale21's repeated-median filter and rolling Qn
                          # (robfilter / robustbase, RFlux v3; `_rm_filter_py`,
                          # `_rolling_qn_py` are their Python versions).
                          # `_timelag_kernels.pyx`: Levinson-Durbin + AIC behind
                          # compensate_timelag_vitale._fit_ar (`_fit_ar_py` is the
                          # reference; agreement to rounding, not bit-identical).
      qc_tests/           # QC test battery (Vitale et al. 2020), one module per statistic;
                          # `qc_tests/__init__.py` exposes the registry + DEFAULT_TESTS.
                          # `_qn.pyx`: the compiled exact-Qn kernel behind HF/HD
                          # (Cython; `qn_raw` selects the k-th difference by
                          # sampled brackets, ~4x faster on real windows than its
                          # bit-identical reference `qn_raw_cr`, statsmodels' BSD
                          # Croux–Rousseeuw code with an in-place select and
                          # 64-bit counters; safe at any n). `_qn_np.py`: the
                          # same algorithm in vectorised NumPy, the same value,
                          # about 3x slower; `_common.py` falls back to it, with a
                          # warning, if the extension is not built.
    stats/                # Phase 2: covariances, means, standard deviations
    flux/                 # Phase 3: fluxes, thermodynamics, spectral corrections;
                          # and the assessments, which fit a model per period to
                          # the reduction summary, one row per slot. That row is a
                          # SLOT in code, files and messages — never a "run", which
                          # is the command (Wilczak's word for it stays in the
                          # papers), and never a file:
                          # spectral_assessment.py, planar_fit_assessment.py (+ _io,
                          # _detection: sectors, the continuous fit, the tilt model),
                          # timelag_assessment.py (+ _io, _detection: the lag model),
                          # changes.py (+ changes_io.py): `fluxit assess changes`,
                          # the general change-point search behind the models.
                          # `src/fluxit/assess_api.py` runs the spectral and
                          # planar-fit assessments in process for a UI:
                          # load(store) once, spectral/planar_fit(loaded, settings)
                          # per knob, save(loaded, project, kind, result) (D24).
                          # `src/fluxit/model_cospectra.py`: curves(cfg, md, ...),
                          # one half-hour's Moncrieff97 model cospectrum, transfer
                          # functions and factors by the correction's own functions,
                          # for assess_api.model_cospectra; read only (fluxit-221).
                          # `src/fluxit/slot_trace.py`: trace_slot(store, slot_utc,
                          # project) runs one slot as `process` does (slot_task's own
                          # helpers) and keeps each raw step's frame before/after,
                          # its masks and results, the slot's time lags, QC, SCF,
                          # thermodynamics and output row; writes nothing.
                          # `src/fluxit/threshold_bounds.py`: threshold_bounds(project,
                          # store_dir=None, at=None), the plausibility screen's bounds
                          # per column and their sources, from the screen's own
                          # screen_plan on an empty frame; reads no data.
docs/                     # See docs/INDEX.md — the map. Sorted by lifetime:
  INDEX.md                # One line per document, naming its genre
  DESIGN.md               # CANON. Scientific design document (LaTeX, paper-ready)
  CONFIG.md               # CANON. Configuration reference
  TESTING_DESIGN.md       # CANON. E2E onboarding + test sequence for new sites
  NEXT.md                 # CANON. Roadmap, decisions, open questions
  FLUXNET_ALIGNMENT_DEFERRED.md  # CANON. Undecided FLUXNET alignment queue
  design/                 # CANON. Per-subsystem design notes
  evidence/               # IMMUTABLE, date-prefixed. Reports of work done;
                          # never edited after filing, cite don't restate
  history/                # SUPERSEDED. Briefs kept as record; not current
  handoff/                # Specs handed to other products (a UI)
  teaching/               # BY TOPIC, the one exception. The science explained,
                          # for webinars and training: generated explainers with
                          # their make_*.py, the spectral-corrections review with
                          # its simulations, the intro talk. README.md is the
                          # catalogue; evidence is linked from it, never moved
tests/                    # pytest suite
  e2e/qc_compare/         # Step-1 QC metrics vs RFlux qcStat (per-site configs)
  fluxqc/                 # Steps 2-3 flag comparison vs RFlux cleanFlux (R harness)
src/config/               # Example INI files (project, metadata, biomet)
```

## Running

```bash
# Full pipeline (onboard if needed + assess if needed + process fluxes)
python -m fluxit.run --project-settings "path/to/project.ini"

# Individual steps (useful for inspection and iteration)
python -m fluxit.run onboard --project-settings ...                        # raw + biomet → store (formatting only)
python -m fluxit.run onboard ec --project-settings ...                     # one stream: ec | biomet
python -m fluxit.run reduce --project-settings ...                         # store → ec/reduction/<slot s>/ (EC only, no noun)
python -m fluxit.run assess spectral-attenuations --project-settings ...   # reduction → spectral_assessment.json
python -m fluxit.run assess planar-fit --project-settings ...              # reduction → planar_fit_assessment.json
python -m fluxit.run assess timelag --project-settings ...                 # reduction → timelag_assessment.json (per-gas lag windows, H2O by RH class, per period)
python -m fluxit.run assess changes --project-settings ...                 # reduction → changes_assessment.json: the days on which the plane or a gas's lag
                                                                           #   changed, PROPOSED with their evidence; applies nothing, and `run` never runs it
python -m fluxit.run process --project-settings ...                        # store → fluxes (no onboard/reduce/assess)

# `run` chains onboard → reduce → assess → process. Only `onboard` takes a
# stream and only `assess` takes a type; any other noun is an error.
#
# A proposal of `assess changes` becomes a period only when the user confirms
# it in the consuming assessment's setting — `planar_fit.period_breaks` or
# `compensate_timelag.optimized.period_breaks`, ISO dates at local standard
# midnight. That is a PROCESSING CHOICE, never a metadata edit: what the
# station log knows (a sonic swapped, moved) is metadata and enters the
# timeline before onboarding; what the data show is confirmed here, touches
# nothing in the store, and refits on the next `process` because the
# settings changed (docs/design/planar-fit.md D10, docs/design/changes.md).
#
# A command that stops before or outside the slot loop exits 2 (run.EXIT_FATAL).
# A controlled refusal -- an exception class that inherits fluxit.refusal.Refusal:
# SourceCollisionError, LeaveOutError, Tob3Error, BundleError, CalibrationError,
# DriftError, NoAcceptedHalfHour, UndeclaredSpeciesData -- is ONE error line,
# "Refused: <reason>", without a traceback. Anything else is a crash: "Fatal error
# during run" and the traceback. FLUXIT_DEBUG=1 re-raises either. A new refusal
# class inherits Refusal beside its built-in base (fluxit-227).

# Flux time-series QC (Vitale et al. 2020 steps 2+3) on a fluxit output CSV
# (requires the *_STAT columns: run the pipeline with raw.run_qc_tests = vitale20,
# the default). Storage goes to NEE alone unless --storage NEE,LE,H | none.
python -m fluxit.clean_fluxes --input <fluxit output csv> --output <flags csv> --hz 20
# The same on a finished run, as a UI calls it (Python only):
#   fluxit.clean_fluxes.clean_run(<output csv>) -> summary dict; writes
#   <stem>.flags.csv (the flag frame) and <stem>.flags.json (the summary)
#   beside the output; hz from the output's BADM_INST_SAMPLING_INT (Hz).
# A gap-filled flux's daily (or weekly) means and its cumulative sum (Python only;
# reads and writes nothing):
#   fluxit.flux_totals.flux_totals(TIMESTAMP_START, values, filled, slot_seconds,
#                                  "NEE"|"LE"|"H") -> FluxTotals
#   (a day or week with more than one half-hour in twelve neither measured nor
#   filled, MAX_MISSING_SHARE, has no mean; the means' `missing` says how many)
# The energy balance line on a cleaned run (needs <stem>.flags.csv beside it):
# least squares of H + LE on NETRAD - G over the half-hours whose H and LE are
# kept/flagged and whose middle is in --start..--end (local standard), with the
# energy balance ratio; writes <stem>.energy_balance.json (DESIGN.md D41).
python -m fluxit.relations energy-balance --input <output csv> [--start YYYYMMDDHHMM]
    [--end YYYYMMDDHHMM] [--classes kept,flagged] [--flags <flags csv>] [--output <json>]
#   in Python: fluxit.relations.energy_balance(<output csv>, start=, end=, classes=)
# The light response of daytime NEE on PPFD_IN (else SW_IN), same selection,
# rectangular hyperbola unless --model non_rectangular, with the light bins' box
# statistics; writes <stem>.light_response.json (DESIGN.md D42).
python -m fluxit.relations light-response --input <output csv> [the same options]
    [--model rectangular|non_rectangular] [--ustar-flags <ustar csv>] [--bin-width W]
#   in Python: fluxit.relations.light_response(<output csv>, model=, ustar_csv=, ...)

# Validate the metadata timeline and exit (the same strict gate also runs
# up front in every command; policy knob: [metadata] validation = strict|warn|off)
python -m fluxit.run validate-metadata --project-settings ...

# fluxit's defaults for the project's station, as JSON (to stdout, or to
# --report <file>): the default pipeline a project that names no method runs
# (docs/CONFIG.md, "The default pipeline"; fluxit.defaults). Touches nothing.
python -m fluxit.run defaults --project-settings ... [--report defaults.json]

# The station's science variables, as JSON (to stdout, or to --report <file>),
# read from its store: high-frequency (sonic first) and biomet, each with its
# name, instrument, unit, can_leave_out and left_out (the project's
# [variables] leave_out, docs/CONFIG.md; fluxit.leave_out). Touches nothing.
python -m fluxit.run variables --project-settings ... [--report variables.json]

# Metadata timeline builder: scrape .ghg archives from one or more sources
# (folders of .ghg, or archives) into a timeline (base INI + wide changes CSV)
# + validation report, or validate an existing pair
python -m fluxit.build_metadata_timeline --from-ghg <source> [<source> ...] --out-dir <dir> [--id SITE]
# ... or read the Metadata tables of Campbell TAR archives (folders, .tar, loose
# configuration tables) over an authored base that describes the instruments
# (DESIGN.md D44): writes metadata_<tag>.ini, metadata_changes_<tag>.csv when a
# record changes, and metadata_report_<tag>.json (states, archives not taken, notes,
# validation findings)
python -m fluxit.build_metadata_timeline --from-tar <source> [<source> ...] --authored-base <base.ini> \
    --handle sonic=<h> [--handle co2_h2o_analyser=<h>] [--handle ch4_analyser=<h>] --out-dir <dir> [--id TAG]
python -m fluxit.build_metadata_timeline --base <metadata.ini> [--changes <changes.csv>]

# Identify: what each file under folders/files is and how FluxIT would read it,
# grouped as the onboarding INI takes it (table, or --json / --out <file.json>)
python -m fluxit.identify PATH... [--no-recursive] [--json] [--files] [--out <file.json>]

# Report bundle (DESIGN.md D45): what a report on FluxIT needs for a station and
# a period, into a new folder outside the station's own files -- config/ (the INI,
# the run's copy of it, its metadata files), run/ (the output rows of the period,
# units, the run's objects/, the logs given), store/ (the store cut to the period,
# in the store's format: it opens as a station), raw/ (only with --raw-slots or
# --all-raw) and bundle.json (version, commit, command, period, sizes, raw-file list
# with hashes). The period and the slots are local standard time. Prints the
# manifest as JSON; --dry-run writes nothing and prints the sizes.
python -m fluxit.report_bundle --project-settings <project.ini> --start "YYYY-MM-DD HH:MM" \
    --end "YYYY-MM-DD HH:MM" (--out <new folder> | --dry-run) [--store <store>] \
    [--output <the run's output>] [--log <file> ...] [--raw-slots "<slot start>" ... | --all-raw]

# Tests -- ask uv for the dev extra explicitly. pytest lives in the `dev`
# EXTRA, and the venv has twice lost it; a bare `uv run pytest` then falls
# through to the SYSTEM pytest silently (tell-tale: test_timeline_utc.py
# reports "2 skipped: timezonefinder/pytz not installed").
uv run --frozen --extra dev pytest
uv run --frozen --extra dev pytest --cov=fluxit
# or, equivalently: .venv/Scripts/python -m pytest

# The Cython kernels (setup.py: _qn.pyx, _despike_kernels.pyx,
# _timelag_kernels.pyx) are compiled by `uv sync`; rebuild after editing a
# .pyx or on a fresh clone. Needs a C compiler (MSVC on Windows, clang/gcc
# elsewhere). The despike kernel is built without fused multiply-adds
# (setup.py: -ffp-contract=off on clang/gcc; MSVC does not fuse by default),
# so its spike decisions are the same on every system.
# The three extensions are optional (setup.py): without a
# compiler the install completes and FluxIT runs every kernel's Python
# version, with a warning pointing to the README's Develop section. The
# tests that check a compiled kernel is in use (test_qn_kernel.py,
# test_kernels_parity.py, test_fit_ar_parity.py, test_qc_battery_bitwise.py,
# test_package_data.py) then skip, saying the extension is not built, so
# plain `pytest` passes on a machine with no compiler; CI's compiled jobs
# import the three extensions by name before the tests, so CI never runs
# degraded, and wheels.yml fails a wheel without them. In this editable tree the built
# modules sit beside the .pyx (src/fluxit/steps/raw/**/*.pyd or .so), so a
# rebuild that fails now leaves the previous build in place with only a
# warning: after editing a .pyx, check the build log or the parity tests.
# CI also builds binary wheels per OS
# (cibuildwheel, [tool.cibuildwheel] in pyproject.toml).
uv sync --extra dev --frozen --reinstall-package fluxit

# FLUXIT_PURE_PYTHON=1 (any value but empty or 0) makes FluxIT run every
# kernel's Python version even when the extensions are built
# (fluxit/kernels.py): the suite passes either way, and the "kernel in use"
# tests then check the Python versions are the ones in use.
```

**The run log's phases** (fluxit-208), one form a host app reads: a phase
starts with `<phase>...` (a count may come before the dots: `Computing
fluxes for 336 half-hours...`), ends with `<phase>: done in <s> s.`, and a
phase the pipeline does not run says `<phase>: off (<why>).` The phases of
`process` from a store, in order: `Assessing time lags`, `Assessing spectral
attenuations`, `Fitting the planar-fit planes` (`run._PHASE_WORDS`; an
assessment's own lines — "Using the …", "The … step fits its own assessment"
— fall between its start and end), `Computing fluxes`, `Writing the
output`; `clean_fluxes.clean_run` says `Quality control` the same way. The
u* filter and the gap filling are the host's, not fluxit's.

## Driver Pattern (slot_task pipeline)

Each raw processing step in `slot_task` (in `run.py`) follows a strict driver pattern.
This is the core of fluxit — most development happens here.

### Naming convention

All drivers and their files use **imperative `verb_noun`** naming:
- Driver function: `verb_noun_driver(cfg, md, d, res)` (e.g., `despike_raw_data_driver`)
- File name matches: `steps/raw/despike_raw_data.py`
- Internal methods: `verb_noun_method(cfg, md, d, res)` (e.g., `despike_vickers97`)
- Hook label: `"after_verb_noun"` (e.g., `"after_despike_raw_data"`)

### Driver structure

Every driver follows this template:

```python
def verb_noun_driver(cfg, md, d, res):
    if d.empty:
        return cfg, md, d, res

    algo = str(cfg.get("raw.section") or "default").lower()
    failure = str(cfg.get("raw.section.failure_policy") or "fail").lower()

    try:
        if algo in {"none", "off", "skip"}:
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo in {"method1", "method1_alias"}:
            cfg, md, d, res = verb_noun_method1(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if algo == "custom":
            cfg, md, d, res = verb_noun_custom(cfg, md, d, res)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        logger.warning("Unknown method '%s'; skipping.", algo)
        res.raw = wrap_res_quantities(cfg, res.raw)
        return cfg, md, d, res
    except Exception as e:
        if failure == "skip":
            logger.error("Step failed (skip): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        if failure == "warn":
            logger.warning("Step failed (warn): %s", e)
            res.raw = wrap_res_quantities(cfg, res.raw)
            return cfg, md, d, res
        raise
```

### Key rules

- **All methods use the full pipeline signature** `(cfg, md, d, res) -> (cfg, md, d, res)`.
  No wrappers — each method is directly callable by the driver.
- **Custom callables** are loaded via `_load_callable_from_str()` and must return the same 4-tuple.
- **Hook labels** (`"after_despike_raw_data"`, etc.) are used by `maybe_dump_intermediate()`,
  `maybe_run_python_plugins()`, and `maybe_run_r_plugins()` — they must match exactly.
- **Config access**: use `cfg.get("raw.section.key")` (not attribute access like `cfg.raw.section.key`)
  because `cfg.raw.section` returns `None` when no keys with that prefix exist in config.

### Pipeline order in slot_task (raw phase)

Defined by `_run_raw_pipeline` in `run.py`:

```
derive_sonic_temperature → meas_statistics
→ filter_physical_thresholds(part="cell") → correct_concentration_drift
→ convert_gas_mf_to_mr → filter_diagnostic_flags
→ adjust_anemometer_coordinates → filter_wind_direction
→ filter_physical_thresholds(part="rest") → despike_raw_data
→ run_qc_tests(phase="pre_interp") → [max_missing check] → interpolate_gaps
→ correct_anemometer_tilt (includes compute_wind_direction) → detrend_raw_data
→ compensate_timelag → run_qc_tests(phase="post_timelag")
→ random_uncertainty → statistics
```

Each step is followed by its hook label for intermediate dumps and plugin execution.

Two things about this order are load-bearing and easy to get wrong:

- **`meas_statistics` runs first, deliberately** — it emits the as-measured
  univariate stats and within-analyser cross-gas covariances (EP's `_MEAS_*`),
  so it must see the signals before MF→MR conversion and before timelag.
- **`correct_concentration_drift` runs second, before the plausibility
  screen** — a drifted analyser reads outside the plausible range, which is
  what drift means, so screening first would delete the slots the correction
  exists for. It is also before MF→MR, which consumes the analyser's own
  H2O; H2O is corrected before the gases whose equivalent pressure it enters.
  Off by default. See `docs/design/concentration-drift.md`.
- **The plausibility screen runs in two parts, under one switch.** The cell
  columns (`T_CELL`, `T_CELL_IN`, `T_CELL_OUT`, `PRESS_CELL`) are screened
  ahead of the drift correction and MF→MR, which read the cell state (hook
  `after_filter_physical_thresholds_cell`); every other bound stays after
  them, where the gases are screened drift-corrected (fluxit-098).
- **`run_qc_tests` is dispatched twice, in two phases.** `pre_interp` runs the
  gap-structure tests (fmr/lgd/lsr/n0) on un-interpolated data; `post_timelag`
  runs the flux-relevant tests (m98/itc/cov_ws/IPT) on rotated, detrended,
  timelag-aligned data — mirroring EP, where the stationarity and developed-
  turbulence tests run after `TimeLagHandle`. A new test must be registered
  into the correct phase; the hook labels are `after_run_qc_tests_pre_interp`
  and `after_run_qc_tests_post_timelag`, not `after_run_qc_tests`.

## Metadata INI Structure

The pair (base INI + changes CSV) has a third, optional layer:
`[metadata] overrides.path` — the USER-CORRECTION file (same formats as the
change log) applied with precedence over base + changes, so a scraped
timeline stays regenerable while user corrections survive separately.
Biomet variables live in the same pair under `[biomet.vid.*]` sections
(ICOS L2 needs none — the naming convention is the metadata).

Flat schema — no nested subsections. Instrument type is `anemometer`, `gas_analyzer`,
or `integrated` (for combined instruments like IRGASON).

```ini
[Site]
name = ...
latitude = ...                # required (ITC, solar position)
longitude = ...               # required (solar position)
elevation = 40                # m a.s.l., barometric pressure fallback
measurement_height = 3.5      # m AGL, fallback if no per-instrument height
canopy_height = ...           # m, for displacement height (d = 0.67 * h_c)
; displacement_height = ...   # m, optional explicit override
magnetic_offset = 0

[instrument.A]
id = CSAT3_main
type = anemometer
model = csat3
electronic_delay = 0        # ms
height = 3.5                # m AGL (overrides Site.measurement_height)
north_offset = 0            # mounting offset ONLY, against magnetic north
                            # (DESIGN.md D16). Model-specific
                            # conventions (e.g. the CSAT3 family's -180) come
                            # from instruments.ini and are applied on top — do
                            # not hand-compensate for them here.
wformat = uvw
wref = spar

[instrument.B]
id = LI7200
type = gas_analyzer
model = LI-7200
electronic_delay = 300      # ms
physical_delay =            # ms, optional empirical override
path_type = closed           # open | closed

[vid.U@A]
source_units = m/s

[profile.name_v1]
separator = comma
header_rows = 1
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MOLE_FRACTION@B, ...
expected_cols = 8
; names = u, v, w, ts, co2, ...  # optional, positional: the file's own name
                                 # per columns token; name_instruments beside it
```

## Test Data

The repository carries no data. Every file the tests read is in one bundle,
**FluxIT test data, v1** (a Zenodo record): `bench/<set>/` (raw high-frequency
sets: GHG, TOA5, TOB1/TOB3, Campbell TAR bundles, ICOS ASCII, synthetic GHG
weeks), `fixtures/tob3/`, `fixtures/preflight_corpus/` and `e2e/` (the biomet
snapshot and the end-to-end configurations' saved reference outputs). It is
published in two parts: `fluxit-test-data-v1-icos.zip` holds the two ICOS
two-month sets (`bench/icos-ascii`, `bench/icos-dk-sor`) and
`fluxit-test-data-v1-core.zip` everything else; `tests/SHA256SUMS` lists each
file under its part. `tests/testdata.py` finds the data (`FLUXIT_TEST_DATA`,
then `tests/local_test_data.txt`, then the per-user cache, then a download of
the core part from the record, checked against `tests/SHA256SUMS`); the ICOS
part is fetched by `python tests/testdata.py icos`. A test whose part is
missing skips, saying which part. `tests/README.md` says how. The e2e harness's
campaign data (`${E2E_ROOT}`, `${DATA_ROOT}`) is not in bundle v1: give it
with `--e2e-root`/`--data-root` or `FLUXIT_E2E_ROOT`/`FLUXIT_E2E_DATA_ROOT`.

The sample site is **Soroe, Denmark** — ICOS code **DK-Sor**. Every artefact in
and around this repo labels it `de-sor` / `DE-SOR` (directory names,
`project.id`, config filenames, the e2e tree). That label is a misnomer, kept
because `project.id` is embedded in output filenames and in the EddyPro
comparison references; use **DK-Sor** in anything written for publication.
Instruments: Gill R3-50 + LI-6262, closed-path, 10 Hz.

- `sample_de-sor/` — EuroFlux raw files, 8-9 columns; lives outside the repo
  (see `io.raw_data_dir` in the project INI), ~3100 files
- `src/config/*de-sor*` — sample project + metadata INIs. **Gitignored**: local
  working configs, not repo content. Two profiles (v1=8 cols, v2=9 cols w/ CH4)
- `tests/fluxit/e2e/de-sor/` (outside the repo) — the same raw data with an
  EddyPro reference run; the authoritative site description

## Documentation Rules

Docs are sorted by **lifetime**, not by topic — that is the property a reader
needs first, and the one a topic-sorted tree cannot encode. Three genres by
lifetime, and one folder that is sorted by topic on purpose:

- **Canon** (`docs/*.md`, `docs/design/`) — must be true *today*. Edited in
  place, and re-checked against the code whenever that area changes. A canon
  doc that has gone stale is a bug, not history.
- **Evidence** (`docs/evidence/`) — dated record of work done: reports,
  studies, verification campaigns. **Named `YYYY-MM-DD-<slug>.md`** and
  **never edited after filing**, so the date on the filename is an honest
  staleness signal. Canon *cites* evidence; it does not restate its
  conclusions, which is how the two drift apart.
- **History** (`docs/history/`) — briefs and proposals overtaken by events,
  kept as the record of what was planned and why. Every file says so at the
  top.
- **Teaching** (`docs/teaching/`) — the science explained: the maths, the
  simulations, the data-driven examples, gathered as source material for
  webinars and training sessions. It is sorted by topic, so **each item states
  its own lifetime**: the generated explainers are canon — every number in a
  page is computed from the engine by the `make_<name>.py` beside it — and the
  spectral-corrections review is a dated report. `docs/teaching/README.md` is
  the catalogue, by theme, and a new item gets a row there as well as in the
  index. What belongs: a document that *teaches*. A note that records a
  decision stays in `docs/design/`; a dated study stays in `docs/evidence/` and
  is **linked** from the catalogue, never moved or copied into the folder.
  Generators stay at `docs/teaching/<name>.py`, not deeper: they find the
  engine with `parents[2] / "src"`. A path a generator writes into its page is
  changed in the `.py` and the `.html` together, or the page is regenerated.

Two hard rules:

1. **Nothing new lands at the repository root.** Root is `README.md` +
   `CLAUDE.md`, matching the other repos in the family (fluxlens, fluxprism,
   fluxcompass, fluxgalileo, fluxiris, fluxaurora). A new report goes to
   `docs/evidence/` with a date prefix.
2. **Add a line to `docs/INDEX.md`** for every document added, moved, or
   retired. The index is what stops the next report defaulting to root.

When a doc's status changes (implemented, superseded, disproved), fix the
status box *first* — a stale warning box is worse than no box, because it is
read as current and trusted. Move the file to its new genre in the same commit.
