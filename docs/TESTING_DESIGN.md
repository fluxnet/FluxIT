# Testing Design — FluxIT vs EddyPro E2E

How to onboard a new EC dataset into the E2E test harness and run an
incremental EP-comparison sequence until the pipeline is fully validated.

Companion docs:
- `tests/e2e/PLAYBOOK.md` — scripts, column mapping, regression testing
- `tests/e2e/EP_DIFFERENCES.md` — catalogue of known EP/FluxIT divergences
- `tests/e2e/TEST_LOG.md` — per-test results (R², MaxAbsDiff, bugs found)

---

## 1. Goal and philosophy

Match EddyPro to **99.9 %** on all comparable variables when settings are
identical. When agreement is worse, dig until either agreement is reached
or the exact cause is identified and documented in `EP_DIFFERENCES.md`.

**Incremental approach**: start with the simplest configuration possible
(one day, everything off), confirm exact agreement, then enable one
processing step at a time. Each passing step becomes a frozen regression
config. Never skip a step to "get to the interesting parts" — the goal is
a baseline of trust at every layer.

**First Commandment**: never trade accuracy for speed. Verify every unit,
equation, and config entry before writing.

---

## 2. When given a new dataset folder

Typical input: a path like `<your raw data folder>\<SITE>\`, containing:
- `raw/` — high-frequency CSV files (20 Hz typical), one per 30-min slot
- `meta/` — EP `.metadata`, EP `.eddypro`, biomet CSV, dynamic metadata

Output of the onboarding: a populated test folder at
`<your e2e folder>\<site>\` ready to run Test 1.

---

## 3. Directory conventions

### 3.1 Test data folder (per site)

```
<your e2e folder>\<site>\
  <SITE>.metadata                      # copy of EP metadata (paths may be
                                       ;   edited but settings untouched)
  <SITE>.eddypro                       # EP full-period project (paths
                                       ;   rewritten for Windows test folder)
  <SITE>-1day.eddypro                  # EP 1-day baseline (everything OFF)
  <SITE>_dynamic_metadata.txt          # copy (disabled in 1-day test)
  biomet/
    <SITE>_biomet.csv                  # copy of EP biomet export
  raw/                                 # symlink or copy of raw files
                                       ;   OR omit and point raw_data_dir
                                       ;   at <your raw data folder>\<SITE>\raw
  fluxit_metadata_<site>.ini           # FluxIT metadata (hand-translated)
  metadata_biomet_<site>.ini           # FluxIT biomet metadata (hand-translated)
  fluxit_project_<site>.ini            # FluxIT full-period project
  fluxit_project_<site>-1day.ini       # FluxIT 1-day baseline
  out_fluxit/                          # created by runs
  out_fluxit_1day/
  out_eddypro/
  out_eddypro_1day/
  <site>.fluxit/                       # FluxIT store (daily parquet)
```

Use lowercase site code in filenames (`fr-fon`, `de-geb`). Keep the
EP-style `SITE.metadata` / `SITE.eddypro` casing as EP writes it.

### 3.2 Raw data handling

If raw files are numerous (thousands) and already on disk under
`<your raw data folder>\<SITE>\raw`, **reference them in-place**:

```ini
; fluxit_project_*.ini
raw_data_dir = <your raw data folder>\<SITE>\raw
```

EP's `data_path` can point to the same location. No duplication.

### 3.3 Saved regression configs

Every passing test is archived under:

```
fluxit/tests/e2e/configs/<site>_testN_<short_name>/
  <SITE>.metadata
  <SITE>[-subset].eddypro
  fluxit_metadata_<site>.ini
  fluxit_project_<site>[-subset].ini
```

Site prefix (`degeb_test1_minimal`, `frfon_test1_minimal`) keeps numbered
tests from different sites from colliding.

---

## 4. Onboarding workflow

### Step 1 — Inspect source materials

Read the EP `.metadata` to extract:
- Site: lat, lon, altitude, canopy height, measurement height
- Timing: `acquisition_frequency`, `file_duration`, `pc_time_settings`, `tstamp_end`
- Instruments: anemometer model, wformat/wref/north_offset, IRGA model,
  tube length/diam/flow, separations
- Columns: per-column variable, instrument, unit_in, measure_type

Peek at one raw file (first 2-3 lines) to confirm the column order and
detect any columns EP marked `not_numeric` that are actually numeric
(e.g. integer SA_DIAG counters).

Note the timestamp convention: `pc_time_settings=local` + `tstamp_end=1`
means filename timestamp = local standard, end of slot.

### Step 2 — Create the test folder

```bash
mkdir -p <your e2e folder>/<site>/biomet
cp "<your raw data folder>"/<SITE>/meta/<SITE>.metadata           <dest>/
cp "<your raw data folder>"/<SITE>/meta/<SITE>_dynamic_metadata.* <dest>/
cp "<your raw data folder>"/<SITE>/meta/*biomet*.csv              <dest>/biomet/<SITE>_biomet.csv
```

Do **not** copy raw files unless necessary — reference them in-place.

### Step 3 — Write `fluxit_metadata_<site>.ini`

Translate from the EP `.metadata`. Key mappings:

| EP key                                | FluxIT key                          |
|---------------------------------------|---------------------------------|
| `latitude`, `longitude`, `altitude`   | `latitude`, `longitude`, `elevation` |
| `canopy_height`                       | `canopy_height`                 |
| `instr_N_height`                      | `measurement_height` + `[instrument.*] height` |
| `instr_N_wformat`, `wref`, `north_offset` | `[instrument.A] wformat`, `wref`, `north_offset` |
| `instr_N_tube_length` (cm)            | `tube_length` (cm)              |
| `instr_N_tube_diameter` (mm)          | `tube_inner_diam` (mm)          |
| `instr_N_tube_flowrate` (L/min)       | `flow_rate` (L/min)             |
| `instr_N_eastward_separation` (cm)    | `offset_east` (cm)              |
| `instr_N_northward_separation` (cm)   | `offset_north` (cm)             |
| `instr_N_vertical_separation` (cm)    | `offset_vertical` (cm)          |
| `instr_N_model`                       | `[instrument.*] model` (match `instruments.ini`) |
| `col_N_nom_timelag` (s) of a gas column | `[instrument.*] physical_delay.<GAS>` (ms, signed; not written when nominal, min and max are all 0, the unset value); `col_N_min/max_timelag` as a comment above it |
| `pc_time_settings=local` + `tstamp_end=1` | `input_timestamp=local_standard`, `utc_offset=+HH:MM` |

Per-column VID definitions:
- Sonic U/V/W/T_SONIC on instrument A
- CO2/H2O mixing-ratio or mole-fraction on instrument B (the EP
  `measure_type` field tells you which form)
- Auxiliaries (T_CELL, T_CELL_IN/OUT, PRESS_CELL, SA_DIAG, GA_DIAG) on
  their host instruments

Profile:
```ini
[profile.<site>_v1]
separator = comma
header_rows = 1
columns = U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B, H2O_MIXING_RATIO@B, SA_DIAG@A, GA_DIAG@B, T_CELL@B, T_CELL_IN@B, T_CELL_OUT@B, PRESS_CELL@B
expected_cols = 12

[metadata.defaults]
profile_id = <site>_v1
```

Use `IGNORE` for columns not wanted in FluxIT (matches EP's `not_numeric`).

### Step 4 — Write `metadata_biomet_<site>.ini`

EP-exported biomet CSVs have a 2-row header:
- Row 1: names (`date,time,Ta,Pa,RH,Rn,...`)
- Row 2: units in square brackets (`[yyyy-mm-dd],[HH:MM],[K],[Pa],...`)

Translate each column to a FluxIT VID (`TA`, `PA`, `RH`, `TS`, `SHF`, `SWC`,
`RN`, `SW_IN`, `SW_OUT`, `LW_IN`, `LW_OUT`, `PPFD`, etc.). Match the units
exactly — EP often exports `Ta` in K and `Pa` in Pa (not degC/kPa).
Units are what matters; names can be flexible.

### Step 5 — Write FluxIT project INIs

Two files per site: full-period + 1-day baseline.

**1-day baseline** — everything OFF except:
- `detrend_raw_data = block`
- `correct_anemometer_tilt = double`

```ini
[raw]
adjust_anemometer_coordinates = false
filter_diagnostic_flags = none     ; baseline: per-VID diag screening disabled
filter_physical_thresholds = none
despike_raw_data = none
run_qc_tests = none
interpolate_gaps = none
detrend_raw_data = block
compensate_timelag = none
correct_anemometer_tilt = double
stats.method = basic
stats_exclude = SA_DIAG,GA_DIAG    ; diagnostic cols out of cov/var

[flux_computation]
compensate_density_fluctuations = none
correct_spectral_attenuations = none
```

Biomet disabled in the 1-day baseline (`[biomet] enabled = false`);
enable once the dry pipeline is validated.

**Full period** — mirror de-geb's `fluxit_project_de-geb.ini` cumulative
settings. `correct_spectral_attenuations = none` until all non-spectral
tests pass (in_situ requires an onboarding/assessment run).

Project header:
```ini
[project]
id = <SITE>
file_name_template = <pattern with yyyymmddHHMM>
start_date = 2023-MM-DDTHH:MM       ; only in 1-day variant
end_date   = 2023-MM-DDTHH:MM

[io]
raw_data_dir = <your raw data folder>\<SITE>\raw
output_dir   = ...\out_fluxit[_1day]
store_dir    = ...\<site>.fluxit
```

### Step 6 — Adapt EP project files

Copy `<SITE>.eddypro` twice: full + `-1day`. Rewrite paths in both to
Windows test-folder locations (`data_path`, `proj_file`, `biom_file`,
`dyn_metadata_file`, `out_path`; set `ex_file=` empty).

**1-day variant** — flip everything off to match the FluxIT 1-day baseline:

| Key             | Value | Meaning                    |
|-----------------|-------|----------------------------|
| `pr_start_date` | 2023-MM-DD | (one day)             |
| `pr_end_date`   | next day  |                         |
| `pr_start_time` | 00:00     |                         |
| `pr_end_time`   | 00:00     |                         |
| `rot_meth`      | 1     | double rotation            |
| `detrend_meth`  | 0     | block                      |
| `tlag_meth`     | 0     | none                       |
| `hf_meth`       | 0     | no HF spectral correction  |
| `lf_meth`       | 0     | no LF spectral correction  |
| `wpl_meth`      | 0     | no WPL                     |
| `foot_meth`     | 0     | no footprint               |
| `qc_meth`       | 0     | no QC                      |
| `use_biom`      | 0     | no biomet                  |
| `use_dyn_md_file` | 0   | no dynamic metadata        |
| `filter_sr`     | 0     | no spike removal           |
| `filter_al`     | 0     | no absolute-limit filter   |
| `despike_vm`    | 0     | no VM despike (if present) |
| `test_*` (all)  | 0     | all tests off              |
| `out_biomet`    | 0     |                            |
| `out_bin_sp`    | 0     |                            |
| `out_full_cosp_w_ts` | 0 |                            |
| `out_qc_details`| 0     |                            |
| `fix_out_format`| 1     | clean FLUXNET output       |
| `out_metadata`  | 1     | keep for verification      |
| `out_rich`      | 1     | keep full output           |

EP integer → string mappings (confirmed against Fortran source in
`eddypro/src`):
- `rot_meth`: 0=none, 1=double, 2=triple, 3=planar_fit, 4=planar_fit_no_bias
- `detrend_meth`: 0=block, 1=linear, 2=running_mean, 3=exp_weighted
- `tlag_meth`: 0=none, 1=constant, 2=maxcov&default, 3=maxcov, 4=tlag_opt

---

## 5. Timezone and timestamp conventions

- **File name timestamp** = local standard time (no DST), **end** of slot
- EP has **no timezone handling** — all datetimes are opaque local clock
- FluxIT uses `utc_offset=+HH:MM` + `input_timestamp=local_standard` in the
  site metadata. Default to ICOS convention (no DST) unless the dataset
  explicitly says otherwise
- EP FLUXNET `TIMESTAMP_END` (YYYYMMDDHHmm) aligns with FluxIT `ts_label`
  (YYYYMMDD_HHMM)
- When comparing with external data (biomet, Grafana), add the UTC
  offset to FluxIT timestamps (FluxIT stores UTC internally)

---

## 6. Canonical test sequence

Each test enables exactly one processing option relative to the
baseline. Values in brackets are the known de-geb passing configs.

| # | Name                    | FluxIT key                              | EP key          |
|---|-------------------------|-------------------------------------|-----------------|
| 1 | minimal                 | block + double                      | baseline off    |
| 2 | abslim_wide             | physical thresholds ON (wide)       | `filter_al=1`, `test_al=1` |
| 3 | abslim_w_tight          | `max.W = 1.0`                       | `al_w_max=1.0`  |
| 4 | abslim_w_co2_tight      | `+ max.CO2_MIXING_RATIO = 850e-6`   | `+ al_co2_max=850` |
| 5b| wd_filter_20_60         | `filter_wind_direction.ranges=20-60`| `wdf_apply=1`, sector 20–60 |
| 6 | despiking_vickers97     | `despike_raw_data=vickers97_colwise`| `test_sr=1`, `despike_vm=0` |
| 7 | despiking_mauder13      | `despike_raw_data=mauder13`         | `test_sr=1`, `despike_vm=1` |
| 8 | gap_interpolation       | each method, FluxIT only                | —               |
| 9 | no_rotation             | `correct_anemometer_tilt=none`      | `rot_meth=0`    |
|10 | linear_detrend          | `detrend_raw_data=linear`           | `detrend_meth=1`|
|11 | running_mean_detrend    | `detrend_raw_data=running_mean`, 250 s | `detrend_meth=2`, `timeconst=250` |
|12 | timelag_covmax          | `compensate_timelag=covmax`         | `tlag_meth=2`   |
|13 | timelag_covmax_pw       | `compensate_timelag=covmax_pw`      | (FluxIT only)       |
|14 | moncrieff97_hf          | `correct_spectral_attenuations=moncrieff97` | `hf_meth=1` |
|15 | massman00_hf            | `correct_spectral_attenuations=massman00` | `hf_meth=2` |
|+n | biomet + dynamic md     | enable biomet, dynamic metadata     | `use_biom=2`, `use_dyn_md_file=1` |
|final | fratini12_full_period | full period, `in_situ`            | full period, `hf_meth=4` |

QC tests (EP Foken/Mauder vs FluxIT Vitale20) are **not comparable** —
skipped in EP comparison, tested independently.

Turn biomet + dynamic metadata on **before** extending from the 1-day
window to the full period.

---

## 7. Per-test workflow

1. **Save current state** — copy the current FluxIT+EP project files into
   `tests/e2e/configs/<site>_testN_<name>/` before running
2. **Clean** — delete `out_fluxit*`, `out_eddypro*`, `<site>.fluxit/`
   store. The `e2e_run.py` script does this mandatorily
3. **Run FluxIT** — `python tests/e2e/e2e_run.py <test_folder> --fluxit-only` (or full)
4. **Run EP** — `--ep-only` (or let `e2e_run.py` do both)
5. **Compare** — `python tests/e2e/e2e_compare.py <test_folder>`
6. **Log** — append a section to `tests/e2e/TEST_LOG.md` with R², MaxAbsDiff,
   N slots, status, and any bugs found/fixed
7. **Freeze** — commit both the test-folder snapshot and the copied
   configs with a message like
   `test N (<site>): <name> matches EP (R²=...)`

Always generate the 3-panel EP vs FluxIT spectral comparison plot after any
spectral-assessment run.

---

## 8. Accuracy targets and "passes"

Agreement is judged by the **regression of FluxIT on EP** — all three
parameters together — **not** by rRMSE or MaxAbsDiff alone. A small
rRMSE can coexist with a systematic gain error (slope ≠ 1) or bias
(intercept ≠ 0); residual-only metrics hide those. `e2e_compare.py`
reports R², slope, and intercept per variable; read all three.

### Strict rule

A slope of 0.98 (or any deviation beyond the numerical noise floor)
is **not** an automatic pass. It may only be accepted as a pass when
the deviation is **fully attributed** to one or more of:

- **Specific slot outliers** (explicitly listed in the log, with the
  root cause named — e.g., "one slot with 210 CO2 spikes, §1
  architectural difference"), OR
- **A named, documented algorithmic difference** in `EP_DIFFERENCES.md`
  whose predicted magnitude quantitatively matches the observed slope,
  OR
- **A sum of multiple documented contributions**, each individually
  verified by an isolation test (e.g., §8 baseline slope from Test 1
  × SCF-slope from Test 14 × despike-effect from Test 6), whose product
  reproduces the observed composite slope within ~0.1 pp.

"Probably caused by §X" is not enough. If the observed slope is larger
than the documented section's predicted magnitude — or the component
contributions don't reconstruct the observed value — the gap is
unexplained and the test **fails**.

### Per-variable rubric (OLS fit `FluxIT = slope · EP + intercept`)

- **PASS** — `R² ≥ 0.9999`, `slope ∈ [0.9999, 1.0001]`, and `intercept`
  within the variable's numerical noise floor.
- **PASS with attribution** — `R²` and `slope` outside the above but
  deviation is fully attributed to listed outlier slots or a named
  EP_DIFFERENCES section whose documented magnitude matches. The
  attribution line MUST name the slots or the section.
- **FAIL** — any deviation beyond PASS that is not fully attributed.
  Investigate; do not downgrade the label. Either the attribution is
  found and the entry moves to PASS-with-attribution, or the test
  remains FAIL in the log until fixed.

### Sanity check for "PASS with attribution"

Before accepting, always run `e2e_compare` on the subset that excludes
the claimed outliers (or with the claimed algorithmic knob off) and
confirm the slope returns to the PASS band. If it doesn't, the
attribution is incomplete.

rRMSE and MaxAbsDiff are reported for context (scale of the residual)
but do **not** by themselves constitute a pass.

Exact-integer matches (spike counts, filter NREX) must be exact where
the algorithms claim to be identical; tiny off-by-one on 1–2 slots is
usually ddof=0/1 or boundary-row differences.

---

## 9. Common pitfalls (from prior sessions)

- **Timezone mismatch**: EP reports local time, FluxIT stores UTC. Align
  before comparing (add UTC offset). Variances can look uncorrelated
  (R²=0.01) when they're actually R²=1.0
- **`despike_vm` inverted**: `despike_vm=0` ⇒ Vickers97;
  `despike_vm=1` ⇒ Mauder13 (EP naming is backwards)
- **WD filter wrap**: EP has a documented bug for sectors crossing north
  (340–20°). Test 5b avoids wrap; use non-wrapping sector 20–60 first
- **`tlag_meth=3`** (pure maxcov, no default fallback): easy to leave in
  accidentally after a timelag test — it breaks the next test's fluxes
- **Windows antivirus**: can lock checkpoint files during store writes.
  `e2e_run.py` has retry logic; don't disable it
- **NREX counters in EP**: absolute-limit and WD filter NREX columns
  have known EP reporting bugs (zeros or cumulative counters). Derive
  true per-slot counts from `FILE_NR - <STEP>_NR`
- **EP `tube_length`** is in **cm** — not m, not mm. Same in FluxIT
- **EP `fix_out_format=1`** is required for clean FLUXNET column set
- **`max_lack`** (EP) vs `raw.max_missing_percent` (FluxIT) — EP default 10
  samples, FluxIT default 30 %. On clean data this usually doesn't matter
- **Dynamic metadata**: EP applies the row whose date ≤ slot date.
  Easy to forget it's on — turn off in early baselines

---

## 10. EddyPro reference

- Binary: `C:\Program Files\LI-COR\EddyPro-7.0.9\bin\eddypro_rp.exe`
- Fortran source: `<eddypro clone>\src`

When debugging discrepancies, **never guess what EP does**. Grep the
Fortran source for the relevant variable/method name.
