# E2E Batch Test Runner

Run multiple end-to-end tests in parallel with isolated output directories.
Each test gets its own workspace so EP and FluxIT outputs don't collide.

## Quick start

```bash
# Run all tests (EP + FluxIT + comparison)
python tests/e2e/e2e_batch.py

# Run specific tests by name (substring match)
python tests/e2e/e2e_batch.py test6 test10 test12

# List available tests
python tests/e2e/e2e_batch.py --list

# Run only FluxIT (skip EddyPro)
python tests/e2e/e2e_batch.py --fluxit-only

# Run only EddyPro (skip FluxIT)
python tests/e2e/e2e_batch.py --ep-only

# Skip the comparison step
python tests/e2e/e2e_batch.py --no-compare

# Limit parallelism (default: 3 workers)
python tests/e2e/e2e_batch.py --workers 2
```

## How it works

1. **Test discovery**: scans `tests/e2e/configs/` for directories containing
   a `fluxit_project_*.ini` file.

2. **Workspace isolation**: for each test, creates a dedicated workspace under
   `<your e2e folder>\batch_runs\<test_name>\` with
   separate `out_fluxit/`, `out_eddypro/`, and `store.fluxit/` directories.
   Config files are copied with output paths rewritten to the workspace.
   Raw data directories are shared (read-only).

3. **Parallel execution**: runs EP + FluxIT for each test as a subprocess.
   Tests run in parallel up to `--workers` limit (default 3).

4. **Comparison**: after both EP and FluxIT finish, runs `e2e_compare.py` against
   the workspace to compare outputs.

5. **Summary**: prints a pass/fail table and detailed comparison results.

## Test selection

Tests are matched by substring against folder names. Examples:

```bash
python tests/e2e/e2e_batch.py test6              # matches degeb_test6_despiking_vickers97
python tests/e2e/e2e_batch.py despike             # matches degeb_test6 and degeb_test7
python tests/e2e/e2e_batch.py desor               # matches desor_* tests
python tests/e2e/e2e_batch.py degeb               # matches degeb_* tests
python tests/e2e/e2e_batch.py test1 test2 test3   # multiple patterns
```

## Output structure

```
<your e2e folder>\batch_runs\
  degeb_test6_despiking_vickers97\
    fluxit_project_de-geb.ini     # rewritten config (output paths)
    De-Geb.eddypro                # rewritten config (output paths)
    out_fluxit\                   # FluxIT output
    out_eddypro\                  # EP output
    store.fluxit\                 # FluxIT data store
  degeb_test10_linear_detrend\
    ...
```

## Adding new tests

1. Create a new directory under `tests/e2e/configs/` with a descriptive name.
2. Add a `fluxit_project_*.ini` and optionally a `*.eddypro` file.
3. The batch runner will discover it automatically.

Config files name the raw data as `${DATA_ROOT}/<site>/...` and anything in
the dev-local test tree (`base_file`, `proj_file`, `dyn_metadata_file`) as
`${E2E_ROOT}/<site>/...`; the batch resolves both from `--data-root` /
`--e2e-root`, the `FLUXIT_E2E_DATA_ROOT` / `FLUXIT_E2E_ROOT` variables or
the defaults in `e2e_paths.py`. A file of another snapshot is named as
`${CONFIGS_ROOT}/<snapshot>/<file>` (this folder; no flag). The
`output_dir`, `store_dir`, and `out_path` will be overridden at runtime.
