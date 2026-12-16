# FluxIT

**Eddy covariance processing: from raw high-frequency data and a station's
history to half-hourly fluxes.**

Contributors: Gerardo Fratini · Dario Papale · Gilberto Pastorello

## What it is

FluxIT is an open-source Python engine for processing eddy covariance data.
It takes raw eddy covariance measurements, ancillary (biomet) data and the metadata
describing how they were taken, and computes half-hourly fluxes of momentum,
heat, water vapour, CO₂ and other gases, with their quality flags and random
uncertainties, in FLUXNET format. It was developed within ICOS to succeed
EddyPro® in centralised processing, and serves the wider community as a
general-purpose tool.

## Why FluxIT

Eddy covariance is no longer used only by micrometeorologists. Ecologists,
agronomists, hydrologists and monitoring programmes run flux towers, and the
people who operate them are rarely the people who wrote the processing code.
When software's audience is no longer only its authors, architecture,
reproducibility and contributability become scientific concerns: the
correctness of a published flux depends on code most of its users cannot
inspect. FluxIT is built around three expectations:

- **A run reproduces itself.** A run is a project file applied to a store.
  It copies its exact configuration next to its outputs, and the metadata
  that applied to any half-hour can be recovered years later.
- **A station is a history, not a configuration.** The unit of description
  is the averaging period. Canopies grow, sensors are swapped, masts are
  re-levelled: each change is a dated row, and a decade at one mast is one
  continuous run. A station that never changed is the simple case.
- **The code is open to the people who understand the measurement.** FluxIT
  is written in Python and every processing step has the same signature, so
  it can be read, tested and extended by the community it serves.

## A little history

For most of its history, flux processing was a per-laboratory craft: each
group wrote its own chain, and results could be neither reproduced outside
it nor compared across sites. In 2009 the community began ECO₂S, the Eddy
COvariance COmmunity Software, under the CarboEurope-IP and IMECC projects.
In 2011 it became the basis of EddyPro®, the first single free implementation
of the processing chain, which let the field converge towards a standard and
was adopted by ICOS and across AmeriFlux. Fifteen years on, expectations of
reproducibility, scalability and contribution have moved past an
architecture written in Fortran in 2011. FluxIT starts again from those
expectations, built on twenty years of community flux-processing experience.

## How it works

A run has four phases, which are also FluxIT's four commands:

1. **Onboard** formats the raw data, the biomet data and the metadata into
   the store, once. It is the only phase that reads the raw files.
2. **Reduce** derives per-half-hour statistics, spectra and cospectra from
   the store.
3. **Assess** estimates what cannot be known from a single half-hour: the
   spectral transfer functions, the planar-fit planes, the time-lag windows.
4. **Process** computes the fluxes, using those assessments.

The processing chain covers instrument diagnostics, physical thresholds,
despiking, interpolation, coordinate rotation (double, planar fit
by sector), detrending, time-lag compensation, spectral and density
corrections, the statistical quality control of Vitale et al. (2020), and
random uncertainty.

## Install

FluxIT needs Python 3.11 or later. Each release on the
[Releases page](https://github.com/fluxnet/FluxIT/releases) carries
ready-built packages (wheels) for Windows, macOS and Linux and for
Python 3.11 to 3.13. Download the one for your system and Python version
and install it:

    pip install fluxit-<version>-<python>-<system>.whl

No compiler is needed.

## Run

    python -m fluxit.validate_metadata --project-settings project.ini
    python -m fluxit.run --project-settings project.ini

## Develop

To work on the code, clone the repository and install it with
[uv](https://github.com/astral-sh/uv):

    git clone https://github.com/fluxnet/FluxIT.git
    cd FluxIT
    uv sync --frozen

and run FluxIT with `uv run`, for example
`uv run python -m fluxit.run --project-settings project.ini`.

Three steps (the Qn estimator, despiking and the time-lag fit) have
versions compiled from C. Without a C compiler they are skipped at
install: FluxIT runs their Python versions, slower on long records, and
says so with a warning. To build the compiled versions, install a C
compiler:

- Windows: [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/),
  with the "Desktop development with C++" workload
- macOS: `xcode-select --install`
- Linux: gcc, for example `sudo apt install build-essential` (Debian,
  Ubuntu) or `sudo dnf install gcc` (Fedora)

then reinstall FluxIT:

    uv sync --frozen --reinstall-package fluxit

## Documentation

- `docs/INDEX.md`: every document, one line each
- `docs/CONFIG.md`: every key of the project file
- `docs/metadata/`: writing the metadata from your own station records
- `docs/DESIGN.md`: the science, the equations and the design decisions
- `docs/ARCHITECTURE.md`: the code's architecture, for developers
- `docs/ROADMAP.md`: what is planned and what FluxIT does not do yet

## License

BSD 3-Clause. Copyright © 2025–2026 CMCC Foundation.
See [LICENSE](LICENSE).

## Citing FluxIT

A description paper is in preparation; until then, please cite this
repository.

---
EddyPro® is a registered trademark of LI-COR, Inc.
