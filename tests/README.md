# FluxIT tests

```bash
uv run --frozen --extra dev pytest
```

## Test data

The repository carries no data. The files the tests read — raw high-frequency
files from ICOS, Campbell Scientific and LI-COR stations, biomet files, EddyPro
projects and reference outputs — are one bundle, **FluxIT test data, v1**,
published as Zenodo record 25321252
([10.5281/zenodo.25321252](https://doi.org/10.5281/zenodo.25321252), CC BY
4.0) in two parts, two zips of the same `data` folder:

- `fluxit-test-data-v1-core.zip` — every dataset except the two ICOS
  two-month sets: 2,408 files, 3.68 GB to download, 5.10 GB unpacked. Most
  tests need only this part.
- `fluxit-test-data-v1-icos.zip` — `bench/icos-ascii` (BE-Dor) and
  `bench/icos-dk-sor` (DK-Sor), two months each: 5,866 files, 4.96 GB to
  download, 14.05 GB unpacked. Only the tests that read these two sets need it.

`tests/SHA256SUMS` lists every file under the part it is in (a
`# part <name>: <zip>` line before each part's files; `sha256sum -c` reads it).
`tests/testdata.py` finds the `data` folder, in this order:

1. `FLUXIT_TEST_DATA` — a folder holding the `data` folder's contents
   (`bench/`, `fixtures/`, `e2e/`);
2. `tests/local_test_data.txt` — one line, the path of such a folder
   (git-ignored, for a local copy);
3. the per-user cache: `%LOCALAPPDATA%\fluxit\test-data\v1` on Windows,
   `~/Library/Caches/fluxit/test-data/v1` on macOS,
   `${XDG_CACHE_HOME:-~/.cache}/fluxit/test-data/v1` on Linux;
4. otherwise the **core** part is downloaded from Zenodo record 25321252
   (`ZENODO_RECORD` in `tests/testdata.py`) into the cache, every file is
   checked against its part of `tests/SHA256SUMS`, and it is unpacked. If the
   download fails, one line on stderr says why and the tests that read data
   skip.

Both parts unpack into the same folder, side by side.

### The ICOS part

The ICOS part is never downloaded by itself, and CI (`.github/workflows/ci.yml`)
fetches the core part only, so there the tests that read the ICOS sets skip.
(CI fetches the core part once, in its first job, with `python tests/testdata.py core
--into .test-data/v1`, caches that folder, and every test job restores it and
sets `FLUXIT_TEST_DATA` to it; `--into <folder>` works for any part, anywhere.)
To get it into the cache:

```bash
uv run --frozen python tests/testdata.py icos
```

(`python tests/testdata.py core icos` fetches both.) Or download
`fluxit-test-data-v1-icos.zip` from the record,
<https://doi.org/10.5281/zenodo.25321252>, and unpack it into the folder that
holds the core part (`FLUXIT_TEST_DATA`, the folder in
`tests/local_test_data.txt`, or the cache).

### Without the data

A test whose data is absent skips; none fails for it. When the whole part it
needs is missing, the reason names the part and its size, for example
`test data part 'icos' not found (fluxit-test-data-v1-icos.zip, ...): set
FLUXIT_TEST_DATA or see tests/README`. With only the core part present, the
tests that read the ICOS sets skip and every other test runs.

The e2e scripts under `tests/e2e/` take their data root from the same place
(`tests/e2e/e2e_paths.py`).
