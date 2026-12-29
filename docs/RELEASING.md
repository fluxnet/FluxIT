# Releasing FluxIT

A release is a version on the GitHub
[Releases page](https://github.com/fluxnet/FluxIT/releases), with ready-built
wheels for Windows, macOS and Linux and Python 3.11 to 3.13, and the source
(sdist). Nothing goes to PyPI.

## The two workflows

- **`.github/workflows/ci.yml`** runs on every push to `main` and `dev` and on
  every pull request: the test suite on Linux, macOS and Windows with Python
  3.11, 3.12 and 3.13, plus one Linux job with `FLUXIT_PURE_PYTHON=1`, which
  tests the Python versions of the compiled kernels. The core part of the test
  data comes from Zenodo record 25321252
  ([10.5281/zenodo.25321252](https://doi.org/10.5281/zenodo.25321252), CC BY
  4.0): a first job downloads it through `tests/testdata.py` once and caches
  it under a key made of its checksums, for every OS, and each test job
  restores that one entry; the tests that read the ICOS part skip.
- **`.github/workflows/wheels.yml`** runs when a release is published (or by
  hand, from the Actions tab). cibuildwheel builds 12 wheels: CPython 3.11-3.13
  for Windows x86-64, macOS x86-64, macOS arm64 and Linux x86-64 (manylinux).
  Each is installed and tested: the three compiled extensions must import,
  so a wheel without them fails, and the data-free kernel tests run. An sdist
  is built too. A last job attaches all of them to the release. Run by hand,
  the files are only the run's artefacts.

## Making a release

1. On `dev`, set the version in `pyproject.toml` (`[project] version`, for
   example `0.2.0`), commit, and merge into `main`. CI must be green on `main`.
2. Tag the merge commit `vX.Y.Z`, the same version, and push `main` and the tag:
   `git push origin main`, then `git push origin refs/tags/vX.Y.Z`.
3. On GitHub, *Releases*, *Draft a new release*: choose the tag, write the
   notes, *Publish release*. Publishing (not drafting) starts `wheels.yml`.
4. Follow the run in the *Actions* tab. When it ends, the release lists 12
   `.whl` files and one `.tar.gz`. Check that the names carry the new version,
   and install one wheel in a fresh environment:
   `pip install fluxit-X.Y.Z-cp313-cp313-win_amd64.whl`, then
   `python -m fluxit.run --help`.

If a job fails, nothing is attached. A failure of the runner itself (a
download, a timeout) is rerun from the Actions tab; the rerun builds the same
tagged commit, and the upload replaces files of the same name (`--clobber`). A
failure of the code is fixed on `dev` and released as a new patch version.

## What GitHub must allow

The fluxnet organisation must allow GitHub Actions on the repository
(organisation *Settings*, *Actions*, *General*: Actions enabled for the
repository, and the actions it uses allowed: `actions/*`, `astral-sh/setup-uv`
and `pypa/cibuildwheel`). The last job writes to the release with the
workflow's own `GITHUB_TOKEN`, which needs `contents: write`. The workflow asks
for it itself; if the organisation limits workflow permissions, it must still
let a workflow request it (*Workflow permissions*).
