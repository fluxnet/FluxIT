# FluxIT — architecture (developer notes)

This document explains FluxIT's internal architecture, module structure, metadata system, and execution model.  
It is meant for developers extending or maintaining FluxIT.

**Where the rest of the documentation lives: [`docs/INDEX.md`](INDEX.md)** —
one line per document, sorted by lifetime (canon / evidence / history).
Start there for anything not covered below.

- `docs/DESIGN.md` — design rationale, scientific assumptions, the equations.
- `docs/CONFIG.md` — every `project.ini` key the pipeline reads.
- `docs/metadata/` — the metadata pair (base file, change log, overrides), for writing it from your own records: the guide and the reference files, together.
- `CLAUDE.md` — repository layout, conventions, and the driver pattern.

**There is no UI in this repository.** A user interface is a
separate product in a separate repo. FluxIT is the engine: it reads raw data
and metadata and writes the store, the reduction and the fluxes.

---

# 1. Architecture Overview

FluxIT is a **slot-based, parallel processing pipeline** driven entirely by a `project.ini`.  
Key principles:

- **Single source of truth:** all runtime parameters come from `project.ini`.  
- **Metadata-first design:** instruments, VIDs, profiles, and change-logs define raw file structure and units.  
- **Canonical internal units:** always SI internally.  
- **Parallel execution:** each slot is processed independently using `ProcessPoolExecutor`.  
- **Deterministic, ordered writing:** results are written in chronological order, with synthetic “missing” rows when files are absent.  
- **Pipeline modularity:** each processing step is a function `(cfg, md, df, res) → (cfg, md, df, res)`.  
- **Optional plugin hooks:** Python callables and R steps can be inserted at named hook points.  
- **Reuse system:** loads prior results, back-converts to canonical units, fully bypasses compute for matching slots.  

---

# 2. Codebase Structure

```
fluxit/
  run.py                 # Main entrypoint (python -m fluxit.run)
  validate_metadata.py   # Checks a metadata pair's formal validity (python -m fluxit.validate_metadata)
  onboard.py             # Raw files → store (formatting only)
  onboard_biomet.py      # Biomet source files → store (native cadence)
  reduce.py              # Store → ec/reduction/<slot seconds>/ (recipe-versioned)
  store.py               # The .fluxit store: manifest, slot index, parquet I/O
  units_profiles.py      # Output unit profiles
  variables_taxonomy.py  # Variable→semantic type
  columns.py             # Variable classes (science/instrumental/diagnostic)
  ...
```

The full annotated layout is in `CLAUDE.md` under
"Repository Layout"; it is kept current and this list is only a taster.

### Main Concepts

### **SysCfg**
Derived from `project.ini`.  
Contains absolute paths, output file, worker count, slot size, timezone, retries.

### **Metadata Index**
A merged structure containing:

- Base metadata (instruments, vids, profiles)
- Time-based change log
- Helper functions for resolving “effective metadata” at a given slot timestamp

### **Slots**
A timeline of 30-minute (or N-minute) UTC epochs created by scanning the raw directory for filenames matching the template.

---

# 3. Pipeline Execution Model

## 3.1 High-level Flow

There are **two pathways**, and which one runs depends on the config.

### Direct (no store)

Used when `io.store_dir` is not set. Raw files stream straight to fluxes.

1. Load `project.ini`  
2. Load global metadata & change-log; **validate the metadata timeline**
   (strict gate, see `[metadata] validation`)  
3. Build `SysCfg`  
4. Construct timeline (slots)  
5. Preload reuse cache  
6. For each slot:
   - If in reuse cache → short-circuit  
   - Load file via metadata profile  
   - Apply ingest unit harmonization  
   - Run processing steps  
   - Compute stats  
   - Convert to output units  
   - Write via `OrderedWriter`  
7. Copy used `project.ini` into output folder  
8. Save checkpoint

### Store-backed

Used when `io.store_dir` **is explicitly set** in the INI. A store that is
auto-derived from `raw_data_dir` is *not* used unless the user names it —
this preserves the legacy behaviour above. `fluxit run` chains the phases:

```
onboard → reduce → assess → process
```

1. **`onboard`** — raw files → store. **Formatting only: it derives nothing.**
   VID naming, units, calibrations, daily parquets, the materialized metadata
   timeline. Biomet onboards separately, at its native cadence, into monthly
   parquets.
2. **`reduce`** — store → `ec/reduction/<slot seconds>/`, one reduction per
   averaging period. The processing-independent per-slot products: summary,
   spectra, cospectra, correlations. A hardcoded recipe, versioned by
   `REDUCTION_RECIPE_VERSION`.
3. **`assess`** — reduction → `spectral_assessment.json`. Fits models to the
   reduction's products.
4. **`process`** — store → fluxes. Step 6 above, reading parquet instead of
   raw files.

Keeping onboard and reduce apart is what lets the store be re-reduced without
re-reading raw data, and what makes a recipe change distinguishable from a data
change. Re-running either does **only stale work**, on three independent
triggers: the source file's hash changed, the slot's resolved metadata changed,
or `REDUCTION_RECIPE_VERSION` changed.

Some configurations **cannot** run without a store: in_situ spectral
attenuation correction reads the project's own
`ec/assessment/<project id>/spectral_assessment.json` and the
per-slot binned spectra from it. A `run` therefore auto-onboards when
`flux_computation.correct_spectral_attenuations` is `in_situ` / `fratini`.
Setting `io.onboard = false` disables that explicitly, and the run then fails
at the same guard `process` hits without a store.

Note this gates **auto-onboarding**, not store *reads*: an explicitly
configured, existing store is processed from for **any** method.

See `CLAUDE.md` → "Store phases" and
`docs/evidence/2026-09-04-store-rework.md` for the invalidation rules and the
write-whole/change-one-slot bug class every partial writer has to handle.

---

# 4. File Loading Mechanism

Raw files are parsed via **profile sections** in global metadata:

```
[profile.my_profile]
separator = comma
header_rows = 1
columns = U@A, V@A, ...
expected_cols = 40
```

The loader:

- Reads CSV with the specified dialect  
- Trims trailing blank columns  
- Maps columns → VIDs by position  
- Converts VIDs → canonical names (U, V, W, T_SONIC, CO2, H2O...)  
- Extracts timestamp column if present  
- Stores VID→canonical mapping in `df.attrs["vid_map"]`  

---

# 5. Units System

## 5.1 Ingest Units → Canonical Units

Immediately after loading raw data, FluxIT converts all variables to **canonical SI** units using:

- `vid.*.source_units` from metadata  
- Canonical map (hardcoded in pipeline)  
- Pint UnitRegistry

This ensures:
- All downstream steps operate in consistent units
- Reuse system can compare apples-to-apples

## 5.2 Output Units

Final metric conversion uses:

- Semantic variable types (`velocity`, `temperature`, `co2_concentration`, etc.)
- Output profiles (FLUXNET, SI, Human)
- Optional `[units.override]`

This conversion operates on a **deep copy** to preserve canonical data.

---

# 6. Processing Steps

Each step has signature:

```python
(cfg, md, df, res) → (cfg, md, df, res)
```

Built-in steps include:

- `adjust_anemometer_coordinates_driver`
- `filter_wind_direction_driver`
- `despike_raw_data_driver`
- `interpolate_gaps_driver`
- `run_qc_tests_driver`
- `correct_anemometer_tilt_driver`
- `statistics_driver`

Driver functions use the `*_driver` suffix and select the configured method or custom
callable for the step.

You can insert steps anywhere or add new ones by following the same signature.

---

# 7. Plugin Hooks (Python and R)

FluxIT supports two plugin mechanisms that run at named hook points
(`after_adjust_anemometer_coordinates`, `after_filter_wind_direction`, `after_despike_raw_data`,
`after_run_qc_tests_pre_interp`, `after_interpolate_gaps`, `after_correct_anemometer_tilt`,
`after_detrend_raw_data`, `after_compensate_timelag`, `after_run_qc_tests_post_timelag`,
`after_statistics`):

## 7.1 Python Plugins

Hook definitions:

```
[plugins.python]
after_despike_raw_data = fix_spikes, qc_flags
after_despike_raw_data.extra_path = C:\path\to\plugins
after_despike_raw_data.failure_policy = skip

[plugins.python.step.fix_spikes]
callable = mypkg.filters.fix_spikes
enabled = true

[plugins.python.step.qc_flags]
callable = mypkg.qc.flags
```

`after_despike_raw_data.extra_path` accepts entries separated by `;` and/or the
platform path separator (`;` on Windows, `:` on macOS/Linux).

Raw-stage callables must accept and return `(cfg, md, df, res)`.
Post-statistics hooks use `(cfg, md, res)` and return `(cfg, md, res)`.

## 7.2 R Plugins

Hook definitions:

```
[plugins.r]
after_despike_raw_data = normalize
after_run_qc_tests_post_timelag = gapfill

[plugins.r.step.normalize]
script = ./r/normalize.R
timeout_sec = 120
```

FluxIT will:

- Export Feather + JSON metadata  
- Call the defined R script  
- Import the resulting Feather as `df`  

Failure behavior is configurable (`plugins.r.failure_policy`).

---

# 8. Reuse System

FluxIT detects prior runs by scanning:

```
reuse.prior_results_folder
```

It looks for:

- `project__*.ini`
- `fluxit__*__output.csv` or `.parquet`

To reuse a slot:

1. Compare raw-processing settings  
2. Extract row for matching timestamp  
3. Convert from *previous output profile units* → canonical SI  
4. Deliver metrics to pipeline as if newly computed

This makes large reprocessing efficient.

---

# 9. OrderedWriter

Responsible for:

- Strict chronological output  
- Filling missing slots with synthetic rows  
- Ensuring data durability on Windows and synced folders  
- Supporting CSV or Parquet writers  
- Enforcing final output-unit scaling (again, for reused rows)

---

# 10. Developer Tips

- **Never bypass ingest unit harmonization**.  
- **Do not mutate `df` inplace during output conversion**.  
- **Keep worker-callable functions top-level** (multiprocessing requirement).  
- **Ensure new steps store debug info in `md` only, not global state**.  
- **All paths in `project.ini` must be absolute**.  
- **VID structure defines the data model — never assume column names**.  

---

# 11. Installation

FluxIT uses [uv](https://github.com/astral-sh/uv) for dependency and
environment management. The Python version is pinned via `.python-version`
(currently 3.13). Locked dependency sets live in `uv.lock` (source of
truth) and the exported `requirements.lock` / `requirements-ui.lock`
(pip-compatible).

### Headless install (servers, CI, cluster nodes)

The default install excludes the desktop UI dependencies:

```bash
git clone https://github.com/<owner>/fluxit.git
cd fluxit
uv sync --frozen
```

`uv sync` creates `.venv/`, installs the locked runtime dependencies, and
installs `fluxit` itself in editable mode. Activate with
`.venv\Scripts\activate` (Windows) or `source .venv/bin/activate`
(Linux/macOS), or invoke commands directly with `uv run ...`.

For the test/dev extras (pytest, hypothesis, coverage):

```bash
uv sync --frozen --extra dev
```

### Reproducible installs from the pip-compatible lock

If you cannot use `uv sync` (e.g., constrained CI), install from the
exported lock file:

```bash
uv venv --python 3.13
uv pip install -r requirements.lock        # headless
uv pip install -r requirements-ui.lock     # with UI
uv pip install -e . --no-deps
```

### Behind a corporate TLS proxy

If `uv` cannot validate the certificate of your package mirror, pass
`--native-tls` to use the OS certificate store, e.g.
`uv sync --frozen --native-tls`.

---

# 12. Running in Dev Mode

From `src/`:

```bash
uv run python -m fluxit.run --project-settings "C:/path/project.ini"
```

Before the first run, check the metadata pair on its own — the files, then
every state of the timeline; no raw data, no store, no project file needed
(`docs/metadata/README.md`, section 5):

```bash
uv run python -m fluxit.validate_metadata --base metadata.ini \
    --changes changes.csv --changes-format long \
    [--overrides overrides.csv --overrides-format long] [--json]
# or, with the pair the project file names:
uv run python -m fluxit.validate_metadata --project-settings "C:/path/project.ini"
```

Exit 0 with no error, 2 with errors, 1 when a file cannot be read.

For faster iteration:

- Set `num_workers = 1`
- Narrow `[project.start_date]` / `[project.end_date]`
- Disable plugin hooks temporarily (`plugins.python.*` / `plugins.r.*`)
- Set `units.enabled = false` if debugging upstream logic

---

# 13. Extending FluxIT

Adding a new processing step:

1. Implement `def my_step(cfg, md, df, res): ...`
2. Insert into worker pipeline (inside `file_task`)
3. Add taps or plugin hooks as needed
4. Document expected units and variable usage  
5. Avoid side effects — return new state

Adding a new variable type:

1. Update `units_taxonomy.py`
2. Add output mapping to `units_profiles.py`
3. Define canonical ingest units if needed

---

# 14. Troubleshooting

### Outputs show duplicate metrics
Check final scaling: reused rows and new rows both get a second pass through conversion.

### Missing canonical variables
Verify VID-to-canonical mapping in metadata and profiles.

### Slot gaps or unexpected missing rows
Likely filename–template mismatch or incorrect time window in `project.ini`.

### Unit conversion errors
Check variable taxonomy and output profile definitions.

---

# 15. Summary

FluxIT is built for:

- Deterministic reproducibility  
- Fully declarative configuration  
- Parallel throughput  
- Clean modular processing  
- Strong unit discipline  
- Extensible metadata and pipeline hooks  

These developer notes should help you safely extend, debug, and evolve the system.
