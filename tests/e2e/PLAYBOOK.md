# E2E Testing

## FluxIT vs EddyPro Comparison

### Goal

Match EddyPro results to **99.9% accuracy** on all comparable variables
when settings are identical. When differences exceed this threshold,
**always investigate every discrepancy** until either:

- Agreement reaches 99.9%, or
- The exact cause is identified (which equation, which step, what
  assumption differs) and documented in `EP_DIFFERENCES.md (this folder)`.

### How to judge agreement (regression, not rRMSE)

`e2e_compare.py` fits `FluxIT = slope · EP + intercept` per variable and
reports **R², slope, and intercept**. Judge agreement by all three
together — not by rRMSE or MaxAbsDiff alone. A small rRMSE can coexist
with a systematic gain error (slope ≠ 1) or bias (intercept ≠ 0);
residual-only metrics hide that.

**A slope of 0.98 is NOT an automatic pass.** Any deviation beyond the
numerical noise floor must either be (a) driven by explicitly listed
outlier slots with named root cause, or (b) explained by a documented
algorithmic difference in `EP_DIFFERENCES.md` whose predicted
magnitude matches. "Probably caused by §X" is insufficient. Always
run a subset comparison (without the claimed outliers, or with the
claimed knob off) and confirm the slope returns to the PASS band;
if it doesn't, the attribution is incomplete. See
`docs/TESTING_DESIGN.md §8` for the full rubric.

### Scripts

```bash
python tests/e2e/e2e_clean.py   <test_folder>   # wipe output folders
python tests/e2e/e2e_run.py     <test_folder>    # run EddyPro + FluxIT in parallel
python tests/e2e/e2e_compare.py <test_folder>    # compare FLUXNET vs FluxIT output
```

`e2e_run.py` launches EP and FluxIT as independent subprocesses by default
(stdout/stderr tee'd to `ep_run.log` / `fluxit_run.log` in the test folder).
Wall-clock is the longer of the two.

Flags: `--ep-only`, `--fluxit-only`, `--serial` (run sequentially, old behaviour).

### Test folder structure

Test data root: `<your e2e folder>\`
Current dataset: `<your e2e folder>\de-geb`

Each test folder contains:

```
<test_folder>/
  *.eddypro                  # EddyPro project file(s)
  fluxit_project_*.ini       # FluxIT project file
  fluxit_metadata_*.ini      # FluxIT metadata file
  *.metadata                 # EddyPro metadata file
  raw/ or raw_clean_1day/    # raw data files
  out_eddypro/               # EP output (FLUXNET CSV used for comparison)
  out_fluxit/                # FluxIT output
```

### Workflow (end-to-end)

The five-step recipe a new test goes through, with section pointers for
each step:

1. **Set up the test folder** in `<your e2e folder>\<site>\`
   with EP and FluxIT project files configured to use comparable/identical
   settings (see [Test folder structure](#test-folder-structure)).
   For a new site, the EP→FluxIT converter can bootstrap the FluxIT files:
   `python -m fluxit.ep2fluxit --eddypro X.eddypro --metadata X.metadata --out-dir <test_folder>`.
   Then hand-tune the FluxIT project to match the EP setup (despike method,
   spectral correction, WPL, abs limits, ...) — see how the existing
   `tests/e2e/configs/<site>_test*` snapshots line up.

2. **Double-check** the EP and FluxIT configs side-by-side. The most common
   source of unexplained disagreement is a knob mismatch the user
   forgot about (Horst-Lenschow, `add_sonic_lptf`, despike threshold,
   etc.). `e2e_run.py` prints a one-page summary of the key settings
   from both files before launching — read it.

3. **Run** EP and FluxIT in parallel and confirm both completed cleanly:
   ```
   python tests/e2e/e2e_run.py <test_folder>
   ```
   For an in-situ spectral correction (Horst 1997, Ibrom et al. 2007, Fratini et al. 2012)
   or the ensemble spectra outputs, EddyPro needs `eddypro_fcc.exe` after
   `eddypro_rp.exe`; both runners chain it (`e2e_run.ep_needs_fcc`, log in
   `ep_fcc.log`). Set `keep_parent_fluxnet_file=1` in the project's
   `[FluxCorrection_SpectralAnalysis_General]` section if the rp-stage
   FLUXNET file should survive.

4. **Compare** the outputs and inspect the report:
   ```
   python tests/e2e/e2e_compare.py <test_folder>
   ```
   This prints the FULL + CORE + OUTLIERS tables and writes
   `comparison_report.pdf` into
   `tests/e2e/configs/<test_folder.name>/`. For in_situ / spectral
   tests also run:
   ```
   python tests/e2e/spectral_assessment_compare.py <test_folder>
   ```
   which writes `out_compare/spectral_assessment/REPORT.pdf` (+ companion
   plots and `tf_params.csv`) inside the **dev-local test folder**
   (`<your e2e folder>\<site>\`), not the repo.

5. **Evaluate** against the rubric in
   [How to judge agreement](#how-to-judge-agreement-regression-not-rrmse).
   Slope ≠ 1.0 must be either driven by named outliers (visible in the
   OUTLIERS block) or attributed to a documented item in
   `EP_DIFFERENCES.md`. "Probably caused by …" is insufficient — confirm
   the attribution by re-running with the claimed knob off / outliers
   excluded and verifying the slope returns to the PASS band.

6. **Snapshot** the result into the repo when it reaches a satisfying
   state — see [Snapshotting a satisfying result](#snapshotting-a-satisfying-result)
   for the required folder layout and the matching `TEST_LOG.md` entry.
   This step is **not optional** for a passing/attributed test:
   without it, the result isn't reproducible or auditable, and the
   auto-generated `tests/e2e/configs/<test_folder.name>/comparison_report.pdf`
   sits in a generic folder that doesn't encode the test variant.

Steps 1-4 are routine. Step 5 is where most of the work happens. Step
6 should always close the loop.

### Timestamp convention

- **File name timestamps** = local standard time, start of file content.
- **Output timestamps** = end of averaging period (file name + 30 min).
- No DST. Timezone handling is explicit via config (`input_timestamp`,
  `utc_offset`).

### Comparison alignment

EP FLUXNET `TIMESTAMP_END` (YYYYMMDDHHmm) aligned with FluxIT `ts_label`
(YYYYMMDD_HHMM, underscore stripped). Both are end-of-period in local
standard time.

### Key column mapping (EP FLUXNET → FluxIT)

| EP FLUXNET         | FluxIT                       | Variable           |
|--------------------|--------------------------|--------------------|
| H                  | H                        | Sensible heat      |
| LE                 | LE                       | Latent heat        |
| FC                 | FC                       | CO₂ flux           |
| FH2O               | FH2O                     | H₂O flux           |
| TAU                | TAU                      | Momentum           |
| USTAR              | USTAR                    | Friction velocity  |
| MO_LENGTH          | MO_LENGTH                | Obukhov length     |
| ZL                 | ZL                       | Stability          |
| WS                 | WS                       | Wind speed         |
| WD                 | WD                       | Wind direction     |
| ROT_YAW            | ROTATION_DOUBLE_THETA    | Yaw angle          |
| ROT_PITCH          | ROTATION_DOUBLE_PHI      | Pitch angle        |
| T_SONIC            | T_SONIC                  | Sonic temperature  |
| TA_EP              | TA                       | Air temperature    |
| PA_EP              | P                        | Pressure           |
| RH_EP              | RH                       | Relative humidity  |
| CO2_MIXING_RATIO   | CO2_DRY                  | CO₂ mixing ratio   |
| H2O_MIXING_RATIO   | H2O_DRY                  | H₂O mixing ratio   |
| CO2                | CO2                      | CO₂ mole fraction  |
| H2O                | H2O                      | H₂O mole fraction  |

### Known differences

Documented in `EP_DIFFERENCES.md (this folder)`:

1. **Despiking**: NaN vs inline interpolation between passes
2. **Barometric pressure**: ISA default vs Campbell & Norman (use
   `barometric_pressure_formula = campbell_norman` to match EP)
3. **Gap filling architecture**: fluxit separates detection from
   interpolation

### EddyPro location

```
Binary:  C:\Program Files\LI-COR\EddyPro-7.0.9\bin\eddypro_rp.exe
Source:  <eddypro clone>\src
```

**Important**: when investigating discrepancies, never guess what
EddyPro does. Always look up the relevant Fortran source code.

### Regression testing with saved configs

Passing test configurations are saved in `tests/e2e/configs/`:

```
tests/e2e/configs/
  degeb_test1_minimal/                   # everything OFF except block detrend + double rotation
  degeb_test2_abslim_wide/               # amplitude limits ON, wide ranges (no data filtered)
  bedor_test1_fratini12_3weeks/          # in_situ 1006-slot test
  <site>_testN_<name>/                   # site-prefixed naming (degeb, frfon, desor, bedor, ...)
  ...
```

Each folder contains EP `.eddypro`, FluxIT `.ini`, and metadata `.ini` files,
plus `comparison_report.pdf` and (for spectral tests) a
`spectral_assessment/` subfolder. Results log: `tests/e2e/TEST_LOG.md`.

#### Running saved tests

`tests/e2e/e2e_batch.py` is a parallel runner for the saved configs.
It sets up an isolated workspace per test under
`<your e2e folder>\batch_runs\<test_name>\`,
rewrites the FluxIT `output_dir` / `store_dir` and EP `out_path` to point
into that workspace, runs `eddypro_rp` + `fluxit.run` + `e2e_compare.py`,
and prints a summary table.

```
python tests/e2e/e2e_batch.py                          # run ALL saved tests
python tests/e2e/e2e_batch.py bedor_test1              # run a specific snapshot (substring match)
python tests/e2e/e2e_batch.py frfon test12             # run all snapshots matching either substring
python tests/e2e/e2e_batch.py --random 5               # 5 randomly-picked tests
python tests/e2e/e2e_batch.py --random 5 --seed 42     # reproducible random selection
python tests/e2e/e2e_batch.py --list                   # list available tests, exit
python tests/e2e/e2e_batch.py --workers 4              # parallelism (default 3)
python tests/e2e/e2e_batch.py --timeout-sec 1800       # bump per-subprocess timeout (default 600s)
python tests/e2e/e2e_batch.py --fluxit-only / --ep-only / --no-compare
```

Caveats:

* **Paths**: the saved project files name the raw data as `${DATA_ROOT}`
  and the dev-local test tree (metadata pairs, EddyPro files, reference
  outputs) as `${E2E_ROOT}` (`tests/e2e/e2e_paths.py`). The batch resolves
  both when it copies a snapshot into its workspace, from `--data-root` /
  `--e2e-root`, else `FLUXIT_E2E_DATA_ROOT` / `FLUXIT_E2E_ROOT`, else this
  machine's `<your raw data folder>` and `<your e2e folder>`,
  and refuses to start on a root that does not exist. A snapshot that
  names a file of another snapshot does so as `${CONFIGS_ROOT}/...`, this
  repository's `tests/e2e/configs`, which needs no flag. It still rewrites
  `output_dir` / `store_dir` / `out_path` for isolation. A new snapshot is
  written with the placeholders, never with a machine's path.
* **The fcc pass is chained since 2026-09-14.** A project with `hf_meth`
  2, 3 or 4, or `out_mean_cosp` / `out_mean_spec` set, stops at `-9999`
  fluxes after `eddypro_rp.exe`; `e2e_batch.py` and `e2e_run.py` run
  `eddypro_fcc.exe` right after it (`ep_fcc.log`). Before that the step was
  manual, which is why the two Fratini et al. 2012 snapshots kept EddyPro outputs
  of 2026-09-04 through the campaign of 2026-09-13.
* **Default timeout is 10 min/subprocess.** Long-period in_situ tests
  exceed this. Use `--timeout-sec 1800` or run those tests interactively
  via `e2e_run.py`.

### Snapshotting a satisfying result

When a comparison reaches a satisfying state (passing or with all
remaining residuals named and attributed), snapshot the test into
`tests/e2e/configs/<site>_test<N>_<short_description>/` so the run can
be reproduced later and the result is auditable. **Do this every time**
a test reaches a state worth keeping — there should never be a stray
artifact (PDF, output, generated config) outside such a folder.

Required contents of the snapshot folder:

```
tests/e2e/configs/<site>_testN_<name>/
  <site>.eddypro                 # EP project file used for the run
  <site>.metadata                # EP GHG metadata
  <site>_dynamic_metadata.txt    # if used
  fluxit_project_<site>*.ini     # FluxIT project file used for the run
  fluxit_metadata_<site>.ini     # FluxIT metadata
  fluxit_metadata_changes.csv    # if dynamic metadata used
  metadata_biomet_<site>.ini     # if biomet was used
  comparison_report.pdf          # output of e2e_compare.py
  spectral_assessment/           # only if an in_situ / spectral test
    REPORT.pdf                   # output of spectral_assessment_compare.py
    REPORT.txt
    co2_assessment.png
    h2o_assessment.png
    fc_vs_rh.png
    tf_params.csv
```

Plus one entry in `tests/e2e/TEST_LOG.md` documenting:

- Settings (which knobs are ON / OFF; key thresholds)
- Period and slot count
- A pointer to the snapshot folder
- The headline FULL/CORE table (slope + R² + RMSE per variable)
- Bugs found and fixed during the test (commit hashes)
- Open / known residuals, with attribution (link to `EP_DIFFERENCES.md` §
  or `docs/NEXT.md` item)

Naming convention: lowercase, no spaces. Site prefix without dash:
`bedor` (not `be-dor`), `frfon`, `degeb`, `desor`. `testN` numbered in
order within the site. Short descriptive suffix capturing the
distinguishing setting or scope: `fratini12_3weeks`,
`covmax_pw_ts`, `wd_filter_20_60`.

The snapshot folder belongs in the **repo** (`tests/e2e/configs/`),
not in the developer-local test-data folder
(`<your e2e folder>\<site>\`). The latter holds the
in-flight run artifacts (raw data symlink, store, output CSVs, logs);
the former holds the durable record. `e2e_compare.py` already writes
`comparison_report.pdf` to a config-specific folder by default — but
that path is keyed off `test_folder.name` (e.g. `be-dor`), which
doesn't encode the test variant. After a satisfying run, **rename or
copy** the auto-generated folder into the proper
`<site>_testN_<name>/` shape, drop in the spectral-assessment report
(if applicable), and append the TEST_LOG entry — all in the same
commit so the audit trail stays clean.

---

## Internal Consistency Tests

### Goal

Four execution modes must produce **identical** results (within floating-point tolerance):

1. **From raw data** (clean everything)
2. **From reuse cache** after raw (keep cache, clear output)
3. **From store** (clean everything, onboard + process)
4. **From reuse cache** after store (keep cache + store, clear output)

### Scripts

```bash
python tests/e2e/consistency_run.py     <test_folder>
python tests/e2e/consistency_compare.py <test_folder>            # default atol=1e-10
python tests/e2e/consistency_compare.py <test_folder> --atol 1e-8
```

Outputs saved to `<test_folder>/out_consistency/mode{1-4}_*.csv`.
