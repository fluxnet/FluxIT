# Design Notes

This document records architectural and scientific design choices for FluxIT.
It is intended to grow with the software and to serve as a reference for
implementation decisions and future publications.

## Scope

FluxIT processes Eddy Covariance (EC) data in two conceptual phases:
1. Raw data processing (record-level operations).
2. Aggregated/statistical computations (fluxes, turbulence, micromet variables).

The pipeline supports reuse of cached statistics to bypass raw processing
when appropriate.

## Architecture Highlights

- **Parallelism**: slot-based processing with one worker per raw file/time slot.
- **Cache/Re-use**: the raw-phase statistics of a prior run are the entry
  point to the downstream computations for a slot when two fingerprints are
  equal (D12): the cache identity — the raw pipeline's version, the resolved
  raw-phase settings, the two registries — which names the cache's folder
  under `<store>/ec/cache`, and the slot fingerprint — that identity, the
  slot's data (its reduction fingerprint, or a raw file's hash), its
  resolved metadata, the day verdicts and the content of the time-lag and
  planar-fit assessments where the raw phase reads them — which each entry
  carries (`docs/CONFIG.md`, `[reuse]`;
  `fluxit.reuse`).
- **Metadata & Profiles**: instrument profiles and per-column metadata drive
  ingest, variable naming, and unit harmonization.
- **Units**: raw ingest is converted to internal SI units; output units are
  applied at the final write stage.
- **Ordered Output**: results are written in chronological order with explicit
  placeholders for missing slots.
- **Plugins**: Python and R hooks can be inserted at named pipeline points.

## Store Phases and the Data Store

FluxIT's store-backed pathway has **four** phases, chained by `fluxit run`:

1. **Onboard** (`fluxit onboard`) — reads raw files, harmonises data
   (VIDs, canonical units, calibrations), writes daily parquet files into
   a self-contained store. This is the expensive step, done once per dataset.
   It is a **formatting** step and **derives nothing**. Biomet onboards as a
   separate stream (`fluxit onboard biomet`), at its native cadence into
   monthly parquets.
2. **Reduce** (`fluxit reduce`) — store → `ec/reduction/<slot seconds>/`,
   one reduction per averaging period (D25): the
   processing-independent per-slot products (summary, spectra, cospectra,
   correlations), from a recipe fixed in code (`fluxit.recipe`, D3): closed,
   hashed into every slot's fingerprint, and versioned by
   `REDUCTION_RECIPE_VERSION` for what the dictionary cannot see.
3. **Assess** (`fluxit assess <type>`) — fits models to the reduction's
   products, e.g. `spectral-attenuations` → `spectral_assessment.json`.
4. **Process** (`fluxit process`) — reads from the store's daily parquets,
   slices into flux windows, runs the full pipeline. Fast, repeatable with
   different settings.

`fluxit run` is the convenience wrapper: it onboards, reduces and assesses
if and only if that work is stale, then processes.

**A configured store is always used, and GHG input always goes through
one** (decided 2026-09-11, `run.plan_store_use`). Before, `run` streamed
raw files unless a store-requiring method was selected, even with
`io.store_dir` set, and a `.ghg` folder without a store produced one
error row per slot ("Expected 1 fields") and no explanation. Now
`io.store_dir` means "use the store"; `.ghg` input (by the file-name
template, else by looking at the folder) forces it at the default
location; and `run` onboards whenever a store is in play, which is cheap
because onboarding skips every file whose content hash is unchanged and
the reduction re-does only stale slots. Processing straight from raw
text files remains the path when no store is configured, and is on its
way out across the suite. Rejected: refusing GHG input without a store
(the user would have to learn the store before the first result);
streaming archives by unzipping on the fly (a second reader for the same
format, and nowhere for the reduction products to live); checking store
currency by file names and mtimes instead of content (a re-exported file
with the same name would be missed).

**Why onboard and reduce are separate.** Derivation in the formatting step
would mean re-reading raw data to change a derived product, and would make a
recipe change indistinguishable from a data change. Splitting them lets the
store be re-reduced in place, and lets `REDUCTION_RECIPE_VERSION` act as an
explicit, independent invalidation trigger.

Raw file parsing (CSV formats, profiles, separators, encodings) is isolated
in the onboard phase. The processing phase only reads parquet — fast,
uniform, no format complexity.

### Data store (`.fluxit` folder)

The store is a self-contained folder with a `.fluxit` extension:

```
site-X.fluxit/
├── manifest.json                 # store version, creation date, source raw folder
├── metadata_timeline.parquet     # one row per slot: all resolved metadata
├── data/
│   ├── 2025-01-01.parquet        # daily data files, VID columns, canonical units
│   └── ...
└── provenance/
    ├── metadata_base.ini         # copy of original metadata used at onboarding
    └── metadata_changes.csv      # copy of changes file (if any)
```

Key properties:
- **Self-describing**: data + metadata timeline + provenance in one folder.
- **Shareable**: hand someone the folder and they have everything.
- The store path is `[io] store_dir` in project.ini — optional, and
  defaulting to `{raw_data_dir}.fluxit` when `raw_data_dir` names one
  source; with several (one per line) it must be set.

### Metadata timeline

The metadata timeline is a parquet file inside the store: one row per slot,
all resolved metadata keys as columns. It is the "compiled" version of the
human-authored INI + changes files. The INI files are preserved in
`provenance/` for reference but the timeline is what the engine reads at
processing time.

Adding new data to an existing store:
- Later than existing → propagate last metadata entry forward.
- Earlier than existing → propagate first metadata entry backward.
- User can provide new/updated metadata for the new period.

### Onboarding: full harmonisation at import

At onboard time, data is fully harmonised: columns are named with VIDs,
units are converted to canonical (SI-based) form, linear calibrations
are applied, unrecognised columns are preserved with original names.
If two projects share raw data but use different metadata, they need
separate stores — the metadata *is* part of the data interpretation.

### Flux window independence

Flux windows (15, 30, 60 min, or user-defined) are independent of raw
file or parquet duration. Daily parquets are sliced into flux windows at
processing time. The `Slot` concept carries `window_seconds` + time range
within a daily parquet, not a file path.

## Notable Features (Current)

- Slot-based timeline built from filename templates and UTC timestamps.
- Metadata change-log support for time-varying station configuration.
- Instrument-tagged variables (e.g., `CO2_MIXING_RATIO@A`) resolved from VIDs.
- Alias mapping between canonical variables and physical column names.
- Configurable raw processing steps: diagnostic flags, wind direction filtering,
  physical threshold filtering, despiking, QC tests, interpolation, coordinate rotation.
- Aggregates container for statistics and derived quantities (e.g., `st`, `fx`,
  `td`, `tu`).
- Reuse cache that back-converts prior output to canonical SI for re-entry.
- Output unit profiles and optional per-variable overrides.

## Variable Ingestion and Recognition

### VID System

Every measured variable in FluxIT is identified by a **VID** (Variable-Instrument
Descriptor) of the form `VARIABLE@INSTRUMENT`, e.g., `CO2_MOLE_FRACTION@B`.
The `@` separator binds a physical quantity to the instrument that produced it.
This enables unambiguous column identification when multiple instruments measure
the same variable, or when the same instrument measures multiple quantities.

The instrument ID (e.g., `A`, `B`) corresponds to an `[instrument.X]` section
in the metadata INI, which declares the instrument's model, type (`sonic`,
`gas_analyzer`, `integrated`), and type-specific configuration (north offset, tube
length, etc.).

### Metadata INI: the Source of Truth

The metadata INI file is the single authoritative declaration of the station's
measurement setup. The UI and pipeline both read from it. It contains:

1. **`[Site]`** — site coordinates, elevation, measurement height.
2. **`[instrument.X]`** — instrument identity and configuration (flat, no subsections).
   - `type`: `anemometer`, `gas_analyzer`, or `integrated`.
   - `model`: instrument model name.
   - `electronic_delay`: fixed electronic/digital delay in ms.
   - `physical_delay`: empirical physical delay in ms (optional; for closed-path
     gas analyzers this accounts for tube transit time; defaults to 0).
   - Anemometer fields: `north_offset`, `wformat`, `wref`, `height`, `offset_u/v/w`.
   - Gas analyzer fields: `path_type` (`open`/`closed`), `sonic_id`, tube geometry.
   - `integrated` instruments (e.g., IRGASON) carry both anemometer and gas
     analyzer fields.
3. **`[vid.VARIABLE@INSTRUMENT]`** — per-variable metadata.
   - `source_units`: the unit in the raw data file (Pint-compatible string).
   - `format`: datetime format string (for TIMESTAMP VIDs only).
4. **`[profile.NAME]`** — file structure definition.
   - `separator`: `comma`, `tab`, `whitespace`.
   - `header_rows`: number of header rows to skip.
   - `columns`: ordered, comma-separated VID list mapping CSV column positions
     to variable identities (e.g., `U@A, V@A, W@A, T_SONIC@A, CO2_MOLE_FRACTION@B`).
   - `expected_cols`: expected column count (validation).
   - `decimal`: decimal separator (default `.`).
   - `encoding`: file encoding (default `utf-8`).
5. **`[metadata.defaults]`** — `profile_id` selects the active profile.

### Ingestion Flow

When a raw file is loaded for a given time slot:

1. **Profile lookup**: the active `profile_id` is resolved from metadata
   (potentially time-varying via the sparse change-log).

2. **CSV read**: the file is read with the profile's separator, header rows,
   decimal point, and encoding settings.

3. **Column assignment**: the profile's `columns` list is applied positionally
   to the DataFrame columns. Raw column 0 becomes `U@A`, column 1 becomes
   `V@A`, etc.

4. **VID splitting**: each VID is split by `vid_to_physical_name()` into
   base variable name and instrument ID. No normalization is applied —
   VIDs must use canonical names in the metadata file.

5. **Instrument type classification**: for each VID, the instrument's `type`
   field determines the variable's role:
   - Base in {`U`, `V`, `W`, `T_SONIC`} + type `anemometer` or `integrated`
     → classified as `"anemometer"`.
   - `parse_species_form(base)` returns a gas species + form + type
     `gas_analyzer` or `integrated` → classified as `"gas_analyzer"`.
   - These classifications (stored in `d.attrs["vid_type_map"]`) drive
     downstream decisions: which columns to compute covariances for, which
     fluxes to produce, etc.

6. **Unit harmonization** (if `units.enabled = true`):
   - `source_units` is read from the `[vid.*]` section for each VID.
   - The variable's semantic type is determined via `get_var_type()`, which
     uses the species registry and taxonomy module.
   - The SI profile provides the canonical target unit for that type.
   - Pint converts each column in-place (e.g., `umol/mol` → `mol/mol`).
   - The current unit state is stored in `d.attrs["_units_current"]`.

### Recognized vs Unrecognized Variables

A variable is **recognized** (canonical) if its base name is one of:

- `U`, `V`, `W`, `T_SONIC` — wind and sonic temperature.
- Any name ending in a gas measurement suffix: `_MIXING_RATIO`,
  `_MOLE_FRACTION`, `_MOLAR_DENSITY`, `_MASS_MIXING_RATIO`,
  `_MASS_FRACTION`, `_MASS_DENSITY`.

Recognition is determined by `vids_to_canonical_map()` in `metadata.py`.
Recognized variables appear in the canonical map and are eligible for
statistics computation, flux calculation, and output labeling.

**Ambient variables** (`TA`, `PA`, `RH`; `T_AIR` as a read alias) are a
class of their own (2026-09-11, `columns.py`): slow ambient state, usually
the gas analyser's own air temperature and pressure, whose slot **mean**
feeds the thermodynamics. They are screened like science variables --
plausibility thresholds with their own defaults, despiking with the
channel's resolution as a floor on the running scale -- because a mean of
an unscreened channel is dangerous; but they are not turbulence: never
lag-shifted, detrended, covaried or spectrally analysed, and only the mean
is kept. `P` is never read as pressure (it is precipitation in biomet).

**Unrecognized variables** (e.g., `DIAG@A`, `MY_CUSTOM_VAR@C`) are still
loaded into the DataFrame, carried through all pipeline steps, and available
to plugins. However, the pipeline will not automatically compute fluxes or
covariances for them.

### Species Registry and Semantic Typing

`species.ini` is the source of truth for which gases the engine knows.
Declaring one there is the whole change: flux classification and naming,
output units and scale factors, plausibility screening, QC pairing, the
scale floors of the instrument-resolution tests, time-lag treatment, the
single-point storage term and the spectral correction all read it, and none
of them keeps its own list. `tests/test_new_species_needs_no_code.py` adds a
species that appears nowhere in the source and asserts that every one of
those picks it up; it fails if that stops being true.

```ini
[species.CO2]
molar_mass = 44.0095            ; g/mol, IUPAC 2021 atomic weights
concentration_type = co2_concentration
sorbing = false
plausible_min = 100e-6          ; mol/mol, as a DRY mixing ratio
plausible_max = 1200e-6
diffusivity_stp = 1.381e-5      ; m2/s, Massman (1998) Table 2
```

| field | required | meaning |
|---|---|---|
| `molar_mass` | yes | g/mol. Grams, not kilograms; `constants.MW` converts |
| `concentration_type` | no, defaults to `gas_concentration` | exists only because CO2 and H2O carry their own output units; everything else is presented in nmol/mol |
| `sorbing` | no, defaults to false | adsorbs and desorbs on tube walls, so its time lag and cut-off frequency depend on humidity. The only reader is `is_sorbing` |
| `plausible_min` / `plausible_max` | no | mol/mol as a dry mixing ratio. A screen against sentinels and rails, not a climatology. Bounds for the other measurement forms are derived from these; a species with none is not screened, and the run says so once per column |
| `diffusivity_stp` | no | m²/s at STP, Massman (1998) Table 2. Needed by the tube transfer function; a closed-path gas without one is refused rather than given another gas's |

Fifteen species are declared: CO2, H2O, CH4, N2O, NH3, NO2, O3, H2, and —
added 2026-09-12, never yet exercised on real data — CO, NO, SO2, COS, HCHO,
CH3OH and C5H8.

`constants.MW` is derived from this file, so the molar masses exist once.
Editing `species.ini` changes what the reduction computes, so its parsed
contents are part of the reduction fingerprint and a change re-reduces every
store.

The function `parse_species_form()` decomposes a variable name into species
and measurement form, matching the longest suffix first so that
`CO2_MASS_MIXING_RATIO` is a mass mixing ratio and not the mixing ratio of a
species called `CO2_MASS`:
- `CO2_MIXING_RATIO` → `("CO2", "MR")`
- `H2O_MOLE_FRACTION` → `("H2O", "MF")`
- `CH4_MOLAR_DENSITY` → `("CH4", "MD")`

The form determines the broader type category:
- MR (mixing ratio), MF (mole fraction) → `gas_concentration`
- MD (molar density) → `gas_density`
- MMR, MMF → `gas_mass_ratio`
- MMD → `gas_mass_density`

### Unit Profiles

Three output profiles map semantic types to presentation units:

| Semantic type | SI (internal canonical) | FLUXNET (default output) |
|---|---|---|
| `velocity` | m/s | m/s |
| `temperature` | K | K |
| `pressure` | Pa | Pa |
| `co2_concentration` | mol/mol | µmol/mol |
| `h2o_concentration` | mol/mol | mmol/mol |
| `gas_concentration` | mol/mol (nmol/mol until 2026-10-19, D9) | nmol/mol |
| `gas_density` | mol/m³ | mol/m³ |

At output, `convert_for_output_copy()` reverses the ingest conversion:
SI canonical → output profile. Per-variable overrides are supported via
`[units.override]` in the project config.

### Adding a New Gas Species

1. Add a `[species.X]` section to `species.ini` with `molar_mass`, and its
   plausibility bounds if it should be screened. Everything else defaults.
2. In the metadata INI, declare `[vid.X_MIXING_RATIO@C]` with `source_units`
   (a science variable without them is a validation error, not a warning).
3. Include `X_MIXING_RATIO@C` in the profile's `columns` list.

There is no fourth step in the engine. Unit conversion, statistics, the QC
battery on its flux, plausibility screening, the flux itself and its output
columns follow from step 1. Two things do not, and both refuse rather than
guess: the tube transfer function needs `diffusivity_stp` and a Massman (1991)
Λ(Re) table, which is code, and a sorbing species needs `sorbing = true` to
get RH-classed treatment.

## Variable Labels (Internal vs Output)

This table is the naming reference for internal variables (code, `res.*`, `md`)
and output file labels. It aligns with ICOS/FLUXNET where possible. Extend this
table whenever new variables are introduced.

Notes:
- No gap-filling: no TA_F, TA_F_MDS, TA_ERA, VPD_F, etc.
- No NEE in the pipeline: the CO2 flux is `FC`, and NEE = FC + SC is made
  by `clean_fluxes`, which adds the storage term before step 3 to NEE
  alone by default (LE + SLE and H + SH on request, as `LE_PLUS_SLE` and
  `H_PLUS_SH`; `--storage NEE,LE,H`).
  **Single-point storage is computed**: `SC_SINGLE`, `SH2O_SINGLE`,
  `SCH4_SINGLE`, `SN2O_SINGLE` (one per declared species) and the energy
  equivalents `SH_SINGLE`, `SLE_SINGLE`, `SET_SINGLE` (`storage.py`; names
  from `variables_taxonomy.single_point_storage_name_for`,
  registry-driven). Beside each the output carries the **storage term**
  under FLUXNET's own name, `SC`, `SH2O`, …, `SH`, `SLE`, `SET`
  (`storage_name_for`): the profile storage where there is one, the
  single-point value where there is not (`storage.fill_storage`, the one
  place a profile source will enter), and `<term>_SOURCE` saying which
  (`profile` | `single_point`). No profile storage is computed or read yet,
  so every term equals its `_SINGLE` twin.
- Thermodynamics outputs have no matching ICOS labels in aux CSVs unless noted.
- Thermodynamics outputs are per-sonic; output labels include `@<sonic>` where applicable.
- `TA_USED`, `PA_USED`, `RH_USED` and `VPD_USED` are the values that entered the
  flux equations: biomet where `biomet.use_for_td` selects it, the
  eddy-covariance system's own otherwise. The bare `TA`, `PA` and `RH` are that
  system's measured means, written only where it measures them. A TA further
  than `[onboarding] air_temperature_tolerance` (5 K) from the slot's
  humidity-corrected sonic temperature is not used: the slot takes the
  corrected sonic, as one with no TA does (`[flux_computation]
  air_temperature_sonic_fallback`, task 075), and `TA_USED_SOURCE` says which
  the slot took (`biomet` | `ec` | `sonic` | `sonic:biomet_implausible` |
  `sonic:ec_implausible`).
- An H2O mean at or below zero (an open-path analyser's offset in dry, cold
  air) is unknown humidity, exactly as a NaN one: EddyPro computes $\rho_w$
  only for $\chi_{\mathrm{H_2O}} > 0$ and leaves $e$ and RH unknown otherwise
  (`src_rp/flux_params.f90:125-151`), and in every form the mean's sign is
  $\chi$'s. Such a slot is not checked against its TA (no humidity to correct
  the sonic with) and does not fall through to an RH statistic of the raw
  file, which may be a cell's and is read only where the slot has no H2O mean
  at all; a biomet RH in use still comes first. The H2O concentration columns
  and the other gases' mole fraction ↔ mixing ratio conversions keep the mean
  as measured (task 082).
- Where the slot's vapour pressure $e$ is unknown (no H2O mean and no RH, or
  an H2O mean that is NaN through an analyser outage or at or below zero) the
  air is taken as dry, as
  EddyPro does (`src_rp/flux_params.f90:172-214` with a slow TA, 289-301
  without, 323-326): $p_d = p$, $\rho_d = p_d / (R_d T)$, $\rho = \rho_d$,
  $c_{pd} = 1005 + (T - 273.15 + 23.12)^2 / 3364$ and $\rho c_p = c_{pd}
  \rho_d$, so $V_d = V_a$ and the molar densities of dry and moist air are
  equal. $T$ is `TA_USED`: the slow TA where there is one (EddyPro's
  `Stats%T`), otherwise the sonic mean uncorrected, $q$ being unknown —
  EddyPro's `Ambient%Ta` is that sonic mean already when it computes
  $\rho_d$, and its reset to `Mean(ts)` after it changes nothing. $e$, RH,
  $\rho_w$, $q$ and $\sigma$ stay unknown; `AIR_DENSITY_ASSUMPTION` reads
  `dry_air` in such a slot and is empty elsewhere (task 079).
- `ET` $= F_{\mathrm{H_2O}}\, M_{\mathrm{H_2O}} / \rho_w \times 3.6\times10^{6}$
  mm h⁻¹ with $\rho_w = 997$ kg m⁻³ (`constants.RHO_WATER`, liquid water at
  25 °C), the density `ET_UNCORR`, `ET_RANDUNC_HF` and `SET_SINGLE` use too.
  EddyPro's `h2o_to_ET = 0.0648` corresponds to 1000 kg m⁻³ truncated to three
  significant figures, so FluxIT's ET is 0.38 % larger for the same water flux
  (`tests/e2e/EP_DIFFERENCES.md` §13). LE does not involve $\rho_w$.
- A column no slot of a run calculates is not written. The schema lists what
  the metadata and configuration could produce; the writer drops every column
  that ends the run without a value (`writer.OrderedWriter`), except the
  `TIMESTAMP_*` / `DOY_*` columns the output contract promises.

| Group | Quantity | Code Label (internal) | Output Label (files) |
|---|---|---|---|
| **Fluxes** | Sensible heat flux | `H` | `H` |
| **Fluxes** | Latent heat flux | `LE` | `LE` |
| **Fluxes** | Evapotranspiration | from the H2O flux (see notes) | `ET` (mm h⁻¹) |
| **Fluxes** | Momentum flux | `TAU` | `TAU` |
| **Fluxes** | Friction velocity | `USTAR` | `USTAR` |
| **Fluxes** | CO2 flux | `CO2_*` (gas matter flux keys) | `FC` |
| **Fluxes** | Gas flux, any declared species | `<SPECIES>_*` | `F<SPECIES>`, CO2's shortened to `FC` (`variables_taxonomy.flux_name_for`) |
| **Fluxes** | Non-diffusive transport, by the Stefan flow | `fx["partition"][col]["ndiff"]` | `<FLUX>_NDIFF` |
| **Fluxes** | Diffusive (turbulent) transport | `fx["partition"][col]["diff"]` | `<FLUX>_DIFF` |
| **Fluxes** | Stefan-flow velocity, E / ρ | `fx["partition"][col]["w_stefan"]` | `W_STEFAN` |
| **Fluxes** | Provenance: the water-vapour flux whose value entered the gas flux's WPL dilution term — the analyser's own H₂O, else the station's primary one, named as the H₂O column is named in this file (the form; the instrument's output id only where two analysers measure H₂O, as the columns themselves); written only where the term was computed (molar-density forms), never for FH2O (self-referencing), a mixing ratio, or a refused WPL | `fx["matter"][var]["wpl"]["h2o_source"]` | `<FLUX>_WPL_H2O_SOURCE` (text, e.g. `H2O_MOLAR_DENSITY`) |
| **Fluxes** | Which WPL terms the flux carries: `dilution+thermal`, or `thermal` where an open-path gas's dilution term could not be formed (σ or the water-vapour flux unknown, as on a slot of unknown humidity; EddyPro's thermal-only branch, task 084); written beside every finite density-corrected flux, FH2O included, never for a mixing ratio, a refused WPL or a NaN flux | `fx["matter"][var]["wpl"]["terms"]` | `<FLUX>_WPL_TERMS` (text) |
| **Fluxes** | Why a gas flux is missing from a half-hour, in this order: a closed-path analyser gives the gas only as a molar density and the first raw step could not make it a mixing ratio (cell T/P units undeclared, or the cell columns missing; task fluxit-246); the raw phase left the gas no data — missing in the raw data, or excluded by `raw.max_missing_percent` after a filter took most of it, named with its share of records, as the wind's and the sonic temperature's (`raw_pipeline.GasLoss`, task fluxit-249: csi-week's LI-7500A logged NAN on 1-3 May 2023 while the sonic ran, so the rows had H and no gas flux); the WPL correction it needs was refused; its covariance with w is not finite; else the flux computation left it not finite. Written beside every missing gas flux, as an extra column (`extra_metrics`): a run without one has no such column | `fx["matter"][var]["left_out"]["reason"]`, `SonicResults.gas_lost` (`run._gas_no_flux_reason`) | `<FLUX>_NO_FLUX_REASON` (text) |
| **Fluxes** | Provenance: the water-vapour flux that formed $\overline{w'q'}$ in the humidity correction of H, named as above, with `:wpl` when it was the WPL-corrected flux and `:raw` when the raw one (every closed-path mixing-ratio site; on an open-path slot a diagnostic); written where the correction ran | `fx["energy"]["H"]["humidity"]["h2o_source"]` | `H_HUMCORR_H2O_SOURCE` (text, e.g. `H2O_MOLAR_DENSITY:wpl`) |
| **Storage** | Single-point storage flux of a gas below the EC system, from the change of its slot mean (EddyPro's 1-point formula), in its flux's units | computed in the writer (`storage.compute_single_point_storage`) | `SC_SINGLE`, `S<SPECIES>_SINGLE` |
| **Storage** | Single-point sensible- and latent-heat storage, W m⁻², and the water storage as depth, mm h⁻¹ | as above | `SH_SINGLE`, `SLE_SINGLE`, `SET_SINGLE` |
| **Storage** | The storage term: profile storage where there is one, the single-point value elsewhere (none is profile yet) | `storage.fill_storage_columns` | `SC`, `S<SPECIES>`, `SH`, `SLE`, `SET` |
| **Storage** | Provenance: where the slot's storage term came from | as above | `<term>_SOURCE` (text, `profile` \| `single_point`) |
| **Drift** | The concentration-drift correction's per-slot gain on the gas column, `fratini14` (§ Concentration Drift); 1 is no correction | `raw["drift_gain_<VID>"]` | `<SPECIES>_DRIFT_GAIN` (dimensionless) |
| **Drift** | The absorptance offset a₀ the correction interpolated to the slot, `fratini14`; written with the gain, and only for a corrected slot | `raw["drift_a0_<VID>"]` | `<SPECIES>_DRIFT_OFFSET` (absorptance, dimensionless) |
| **Core** | Air temperature measured by the EC system | `TA` | `TA` |
| **Core** | Sonic temperature | `T_SONIC` | `T_SONIC` |
| **Core** | Where the slot's sonic temperature came from: the sonic's own column, or derived from its speed of sound by the first raw step (D14) | `raw["T_SONIC_SOURCE"]` | `T_SONIC_SOURCE` (text: `logged` \| `derived_sos`) |
| **Instrumental** | The speed of sound a sonic logs, m/s; what D14 derives `T_SONIC` from where no temperature is logged; a per-slot median | `SOS@<SA>` | `SOS` |
| **Core** | Relative humidity measured by the EC system | `RH` | `RH` |
| **Core** | Air pressure measured by the EC system | `PA` | `PA` |
| **Core** | Wind speed | `WS` | `WS` |
| **Core** | Wind direction, from geographic north: `WD_MAG` plus `[Site] magnetic_offset` (D16) | `tu["WD"]` | `WD` |
| **Core** | Wind direction from local magnetic north, the frame of every angle a user enters: the sonic's own plus the effective north offset; what the sector filter, `clean_fluxes`' invalid sectors and HL09 compare with (D16) | `tu["WD_MAG"]` | `WD_MAG` (deg) |
| **Core** | Wind components | `U`, `V`, `W` | `U`, `V`, `W` |
| **Rotation (planar fit)** | Mean w the plane left in the run, in the plane's frame; a diagnostic that enters no flux (`teaching/planar-fit-residual-w.md`) | `raw["rotation.planar_fit.w_residual"]` | `ROTATION_PLANAR_FIT_W_RESIDUAL` (m s⁻¹) |
| **Rotation (planar fit)** | Scatter of the collection's run-mean w about the applied plane, the residual's yardstick | `raw["rotation.planar_fit.rmse"]` | `ROTATION_PLANAR_FIT_RMSE` (m s⁻¹) |
| **Rotation (planar fit)** | Order of the continuous fit's surface (`sectors = continuous`): the number of harmonics of wind direction the data chose; absent under sectors | `raw["rotation.planar_fit.harmonics"]` | `ROTATION_PLANAR_FIT_HARMONICS` (count) |
| **Biomet** | Incoming shortwave radiation | `SW_IN` | `SW_IN` |
| **Biomet** | Outgoing shortwave radiation | `SW_OUT` | `SW_OUT` |
| **Biomet** | Diffuse shortwave radiation | `SW_DIF` | `SW_DIF` |
| **Biomet** | Incoming longwave radiation | `LW_IN` | `LW_IN` |
| **Biomet** | Outgoing longwave radiation | `LW_OUT` | `LW_OUT` |
| **Biomet** | Net radiation | `RN` | `RN` |
| **Biomet** | Photosynthetic photon flux density | `PPFD` | `PPFD` |
| **Biomet** | PPFD diffuse | `PPFD_D` | `PPFD_D` |
| **Biomet** | PPFD reflected | `PPFD_R` | `PPFD_R` |
| **Biomet** | PPFD beam correction | `PPFD_BC` | `PPFD_BC` |
| **Biomet** | Precipitation (example) | `PRECIP` | `PRECIP` |
| **Biomet** | Snow depth (example) | `SNOW_DEPTH` | `SNOW_DEPTH` |
| **Biomet** | Soil temperature (example) | `TS` | `TS` |
| **Biomet** | Soil heat flux (example) | `SHF` | `SHF` |
| **Biomet** | Soil water content (example) | `SWC` | `SWC` |
| **Concentrations** | CO2 wet mole fraction | `CO2_MOLE_FRACTION` | `CO2` |
| **Concentrations** | CO2 dry mixing ratio | `CO2_MIXING_RATIO` | `CO2_DRY` |
| **Concentrations** | CO2 molar density | `CO2_MOLAR_DENSITY` | `CO2_MD` (fallback, not in aux CSVs) |
| **Concentrations** | CO2 mass mixing ratio | `CO2_MASS_MIXING_RATIO` (alias `CO2_MMR`) | `CO2_MMR` |
| **Concentrations** | CO2 mass fraction | `CO2_MASS_FRACTION` (alias `CO2_MMF`) | `CO2_MMF` |
| **Concentrations** | CO2 mass density | `CO2_MASS_DENSITY` (alias `CO2_MMD`) | `CO2_MMD` (fallback) |
| **Concentrations** | H2O wet mole fraction | `H2O_MOLE_FRACTION` | `H2O` |
| **Concentrations** | H2O dry mixing ratio | `H2O_MIXING_RATIO` | `H2O_DRY` |
| **Concentrations** | H2O molar density | `H2O_MOLAR_DENSITY` | `H2O_MD` (fallback, not in aux CSVs) |
| **Concentrations** | H2O mass mixing ratio | `H2O_MASS_MIXING_RATIO` (alias `H2O_MMR`) | `H2O_MMR` |
| **Concentrations** | H2O mass fraction | `H2O_MASS_FRACTION` (alias `H2O_MMF`) | `H2O_MMF` |
| **Concentrations** | H2O mass density | `H2O_MASS_DENSITY` (alias `H2O_MMD`) | `H2O_MMD` (fallback) |
| **Concentrations** | CH4 wet mole fraction | `CH4_MOLE_FRACTION` | `CH4` (fallback, not in aux CSVs) |
| **Concentrations** | CH4 dry mixing ratio | `CH4_MIXING_RATIO` | `CH4_DRY` (fallback, not in aux CSVs) |
| **Concentrations** | N2O wet mole fraction | `N2O_MOLE_FRACTION` | `N2O` (fallback, not in aux CSVs) |
| **Stats (res.raw)** | Per-raw-column stats | `<col>_MEAN`, `<col>_STD`, `<col>_MIN`, `<col>_MAX`, `<col>_COUNT`, `<col>_MISSING` | `<col>_MEAN`, `<col>_SIGMA`, `<col>_MIN`, `<col>_MAX`, `<col>_COUNT`, `<col>_MISSING` |
| **Stats (res.st)** | Per-alias stats | `<var>` (mean), `<var>_STD`, `<var>_MIN`, `<var>_MAX`, `<var>_COUNT`, `<var>_MISSING` | `<var>_MEAN`, `<var>_SIGMA`, `<var>_MIN`, `<var>_MAX`, `<var>_COUNT`, `<var>_MISSING` |
| **Thermodynamics (res.td)** | Air temperature used in the flux equations | `TA` | `TA_USED` |
| **Thermodynamics (res.td)** | Where that air temperature came from | `TA_SOURCE` | `TA_USED_SOURCE` (text: `biomet` \| `ec` \| `sonic` \| `sonic:biomet_implausible` \| `sonic:ec_implausible`) |
| **Thermodynamics (res.td)** | Air pressure used in the flux equations | `PA` | `PA_USED` |
| **Thermodynamics (res.td)** | Relative humidity used in the flux equations | `RH` | `RH_USED` |
| **Thermodynamics (res.td)** | Vapor pressure | `E` | `E` |
| **Thermodynamics (res.td)** | Saturation vapor pressure | `ES` | `ES` |
| **Thermodynamics (res.td)** | Molar volume (moist air) | `VA` | `VA` |
| **Thermodynamics (res.td)** | Molar volume (dry air) | `VD` | `VD` |
| **Thermodynamics (res.td)** | Molar density (moist air) | `RHO_WET` | `RHO_WET` |
| **Thermodynamics (res.td)** | Molar density (dry air) | `RHO_DRY` | `RHO_DRY` |
| **Thermodynamics (res.td)** | Mass density (water vapor) | `RHO_W` | `RHO_W` |
| **Thermodynamics (res.td)** | Mass density (dry air) | `RHO_D` | `RHO_D` |
| **Thermodynamics (res.td)** | Mass density (air) | `RHO_AIR` | `RHO_AIR` |
| **Thermodynamics (res.td)** | Volumetric heat capacity | `RHO_CP` | `RHO_CP` |
| **Thermodynamics (res.td)** | The densities and `RHO_CP` are dry air's: the vapour pressure was unknown | `AIR_DENSITY_ASSUMPTION` | `AIR_DENSITY_ASSUMPTION` (text: `dry_air`; empty where the humidity was known) |
| **Thermodynamics (res.td)** | Latent heat of vaporization | `LAMBDA` | `LAMBDA` |
| **Thermodynamics (res.td)** | Specific humidity | `Q` | `Q` |
| **Thermodynamics (res.td)** | Density ratio | `SIGMA` | `SIGMA` |
| **QC / Flags** | Missing data fraction | `qc.fmr.<var>` | `<VAR>_FMR_STAT` |
| **QC / Flags** | Missing data flag | `qc.flag.fmr.<var>` | `<VAR>_FMR_FLAG` |
| **QC / Flags** | Long gap duration | `qc.lgd.<var>` | `<VAR>_LGD_STAT` |
| **QC / Flags** | Long gap flag | `qc.flag.lgd.<var>` | `<VAR>_LGD_FLAG` |
| **QC / Flags** | Missing data overall flag | `qc.flag.missing.<var>` | `<VAR>_MISSING_FLAG` (fallback) |
| **QC / Flags** | LSR statistic | `qc.lsr.r2.<var>` | `<VAR>_LSR_STAT` |
| **QC / Flags** | LSR flag | `qc.flag.lsr.<var>` | `<VAR>_LSR_FLAG` |
| **QC / Flags** | High-freq 5 | `qc.hf5.<var>` | `<VAR>_HF5_STAT` |
| **QC / Flags** | High-freq 5 flag | `qc.flag.hf5.<var>` | `<VAR>_HF5_FLAG` |
| **QC / Flags** | High-freq 10 | `qc.hf1.<var>` | `<VAR>_HF10_STAT` |
| **QC / Flags** | High-freq 10 flag | `qc.flag.hf1.<var>` | `<VAR>_HF10_FLAG` |
| **QC / Flags** | High-diff 5 | `qc.hd5.<var>` | `<VAR>_HD5_STAT` |
| **QC / Flags** | High-diff 5 flag | `qc.flag.hd5.<var>` | `<VAR>_HD5_FLAG` |
| **QC / Flags** | High-diff 10 | `qc.hd1.<var>` | `<VAR>_HD10_STAT` |
| **QC / Flags** | High-diff 10 flag | `qc.flag.hd1.<var>` | `<VAR>_HD10_FLAG` |
| **QC / Flags** | Kurtosis/ID | `qc.kid.<var>` | `<VAR>_KID_STAT` |
| **QC / Flags** | Kurtosis/ID flag | `qc.flag.kid.<var>` | `<VAR>_KID_FLAG` |
| **QC / Flags** | Structural flag | `qc.flag.struct.<var>` | `<VAR>_STRUCT_FLAG` (fallback) |
| **QC / Flags** | ITC value | `qc.itc.<axis>` | `ITC_STAT_<AXIS>` (fallback) |
| **QC / Flags** | ITC flag | `qc.flag.itc.<axis>` | `ITC_FLAG_<AXIS>` (fallback) |
| **QC / Flags** | M98 non-stationarity | `qc.m98.<var>` | `<VAR>_M98_STAT` |
| **QC / Flags** | M98 flag | `qc.flag.m98.<var>` | `<VAR>_M98_FLAG` |
| **QC / Flags** | Overall QC flag | `qc.flag.overall.<var>` | `<VAR>_DATA_FLAG` (ICOS pattern for some vars) |
| **Res Raw** | Despiking spikes | `<var>_spikes` | `<VAR>_SPIKE_NREX` (AuxData) |
| **Res Raw** | Wind-direction filter count | `wind_direction_filtered_count` | `WIND_DIRECTION_FILTERED_COUNT` (fallback) |
| **Res Raw** | Rotation angles | `rotation.double.theta`, `rotation.double.phi` | `ROTATION_DOUBLE_THETA`, `ROTATION_DOUBLE_PHI` (fallback) |
| **Res CV** | Covariances | `cv[sonic_id][<var_i>][<var_j>]` | `COV_<VAR_I>_<VAR_J>` |
| **Res SCF** | Spectral correction factors | `scf[W@<sonic>_<var>]` | `<VAR>_SCF` |
| **Res FX** | Energy flux raw bundle | `fx[sonic_id].energy.<var>.raw` | `FX_<SONIC>_energy_<VAR>_raw_<FIELD>` |
| **Res FX** | Matter flux raw bundle | `fx[sonic_id].matter.<gas>.raw` | `FX_<SONIC>_matter_<VAR>_raw_<FIELD>` |
| **Res TU** | Momentum flux raw bundle | `tu[sonic_id].raw` | `TU_<SONIC>_raw_<FIELD>` |
| **Res Misc** | Reserved container | `misc` | internal only |
| **Site (Metadata)** | Legacy measurement height | `Site.measurement_height` | metadata only |
| **Site (Metadata)** | Canopy height | `Site.canopy_height` | metadata only |
| **Instruments (Metadata)** | Type | `instrument.<id>.type` | metadata only; `anemometer`, `gas_analyzer`, or `integrated` |
| **Instruments (Metadata)** | Model | `instrument.<id>.model` | `INST_MODEL` (output mapping only) |
| **Instruments (Metadata)** | Electronic delay | `instrument.<id>.electronic_delay` | metadata only; ms |
| **Instruments (Metadata)** | Physical delay | `instrument.<id>.physical_delay` | metadata only; ms (optional, defaults to 0) |
| **Instruments (Metadata)** | Serial number | `instrument.<id>.sn` | `INST_SN` (output mapping only) |
| **Instruments (Metadata)** | Firmware | `instrument.<id>.firmware` | `INST_FIRMWARE` (output mapping only) |
| **Anemometer (Metadata)** | Wind format | `instrument.<id>.wformat` | `INST_SA_WIND_FORMAT` (output mapping only) |
| **Anemometer (Metadata)** | Wind reference (Gill alignment: `spar`, `axis`) | `instrument.<id>.wref` | `INST_SA_GILL_ALIGN` (output mapping only) |
| **Anemometer (Metadata)** | Measurement height | `instrument.<id>.height` | metadata only |
| **Anemometer (Metadata)** | North offset | `instrument.<id>.north_offset` | `INST_SA_OFFSET_NORTH` (output mapping only) |
| **Anemometer (Metadata)** | Velocity offsets | `instrument.<id>.offset_u/v/w` | metadata only |
| **Gas Analyzer (Metadata)** | Path type | `instrument.<id>.path_type` | metadata only; `open` or `closed` |
| **Gas Analyzer (Metadata)** | Allow OP MR | `instrument.<id>.allow_openpath_mr` | metadata only |
| **Gas Analyzer (Metadata)** | Reference sonic id | `instrument.<id>.sonic_id` | metadata only |
| **Gas Analyzer (Metadata)** | East offset from sonic (cm) | `instrument.<id>.offset_east` | `BADM_INSTPAIR_EASTWARD_SEP_GA_<sp>` (against true north) |
| **Gas Analyzer (Metadata)** | North offset from sonic (cm) | `instrument.<id>.offset_north` | `BADM_INSTPAIR_NORTHWARD_SEP_GA_<sp>` (against true north) |
| **Gas Analyzer (Metadata)** | Vertical offset from sonic (cm) | `instrument.<id>.offset_vertical` | `BADM_INSTPAIR_HEIGHT_SEP_GA_<sp>` |
| **Gas Analyzer CP (Metadata)** | Tube length | `instrument.<id>.tube_length` | `INST_GA_CP_TUBE_LENGTH` |
| **Gas Analyzer CP (Metadata)** | Tube inner diam | `instrument.<id>.tube_inner_diam` | `INST_GA_CP_TUBE_IN_DIAM` |
| **Gas Analyzer CP (Metadata)** | Tube material | `instrument.<id>.tube_material` | `INST_GA_CP_TUBE_MAT` |
| **Gas Analyzer CP (Metadata)** | Tube thermal | `instrument.<id>.tube_thermal` | `INST_GA_CP_TUBE_THERM` |
| **Gas Analyzer CP (Metadata)** | Flow rate | `instrument.<id>.flow_rate` | `INST_GA_CP_FLOW_RATE` |
| **Gas Analyzer CP (Metadata)** | MFC present | `instrument.<id>.mfc` | `INST_GA_CP_MFC` |
| **Gas Analyzer CP (Metadata)** | Filters | `instrument.<id>.filters` | `INST_GA_CP_FILTERS` |

## Plugin Mechanism (Current)

- Plugins can be inserted at named hook points in the pipeline.
- Python plugins are callables with signature `(cfg, md, payload, res)`
  that return `(cfg, md, payload, res)`.
- R plugins are invoked as external scripts and can operate on serialized
  inputs produced at the hook point.
- The "payload" is the main object for the current stage:
  - raw-stage hooks receive the raw dataframe
  - post-statistics hooks receive the aggregates container
- Failure policies are configurable per hook (fail, warn, skip).

## Concentration Drift and Its Flux Error

A non-dispersive infrared analyser does not measure concentration. It measures
**absorptance** $a$ — the fraction of infrared power the gas removes over the
optical path — and converts it through a calibration curve

$$\frac{\rho}{P_e} = F\!\left(\frac{a}{P_e}\right)
  = A\,x + B\,x^2 + C\,x^3 + \dots , \qquad x = \frac{a}{P_e}$$

fitted per production unit, where $P_e$ is the **equivalent pressure**

$$P_e = P\,\bigl(1 + (\psi_w - 1)\,\chi_w\bigr)$$

with $\psi_w$ a foreign-gas broadening coefficient for water vapour
($1.1 < \psi_w < 1.6$ across models; 1.15 on the LI-7200) and $\chi_w$ the
water vapour mole fraction. Water broadens absorption lines more than dry air
does; the water band is not broadened by water, so H₂O curves take
$P_e = P$.

Because $F$ is curvilinear, an absorptance offset $a_0$ — from contamination,
ageing, thermal sensitivity or a bad calibration — does two things, not one.
It shifts the mean concentration, and it moves the operating point to a part
of the curve with a **different slope**, so the same turbulent fluctuation in
$a$ maps to a different fluctuation in $\rho$. The second is a flux error.
Following Fratini et al. (2014), with $z$ the instrument's adjustable zero
parameter and $z_0$ its correct value:

$$a_0 = 1 - \frac{z}{z_0}, \qquad
a_m = a_0 + (1 - a_0)\,a, \qquad
a = \frac{a_m - a_0}{1 - a_0}, \qquad
\Delta a_m = (1 - a_0)\,\Delta a$$

The last identity is the error: measured fluctuations are scaled by
$(1 - a_0)$ before the calibration curve is even applied.

### The correction reduces to a mean shift and a scalar gain

Half an hour of turbulence explores a very short arc of the curve, so $F$ may
be taken as straight across that span — though *not* across the bias, where
its curvature is the whole subject and is evaluated exactly:

$$\rho_{\text{corr}} = \bar{\rho}_{\text{true}}
  + g\,\bigl(\rho_{\text{meas}} - \bar{\rho}_{\text{meas}}\bigr), \qquad
g = \frac{F'(a_{\text{true}})}{F'(a_{\text{meas}})\,(1 - a_0)}$$

The gain is applied in the column's own reported quantity, which makes
$\overline{w'c'}_{\text{corr}} = g\,\overline{w'c'}$ exact to $10^{-15}$.

How close that is to the full sample-wise inversion was measured by correcting
one biased slot **both** ways and comparing the two resulting covariances. With
water held constant they differ by 2 parts in $10^{9}$ (2 µmol mol⁻¹ bias) to 4
parts in $10^{7}$ (70 µmol mol⁻¹). With water *fluctuating and correlated with*
$w$, as in any real half hour, the gap opens to $1.7\times10^{-3}$ for a molar
density and $1.5\times10^{-2}$ for a dry mixing ratio — $3.6\times10^{-3}$ on
real DE-Sor slots. Two mechanisms: the equivalent pressure
$P_e = P(1+(\psi_w-1)\chi_w)$ is per-sample in the full inversion and a slot
mean in the gain, and a dry mixing ratio is a nonlinear function of the
corrected density, so correcting the density is genuinely not a pure gain on
its covariance.

Since $g$ is one number per gas per slot and the corrected flux is simply the
uncorrected flux times $g$, the correction can be applied to a covariance in the
**reuse cache** — statistics computed under the user's own settings — without
the raw phase. Not to the store's reduction: those covariances follow a
recipe independent of user choices, exist to give `assess` a canonical view of
the data, and are not fluxes. The reduction applies the mean shift of the
correction and nothing of the gain (D3).

A positive bias inflates the measured fluctuations, so $g < 1$: the correction
shrinks them.

### Magnitude

The fractional flux error is consistently **smaller** than the fractional
concentration error, at about a third of it — measured at 0.28–0.35 across
baselines and bias magnitudes, reproducing the paper's "30–40 %". It is
therefore invisible in the data and material in the result: a 70 µmol mol⁻¹
drift, which the paper's field experiment reached in 45 unmaintained days, is
a 5 % error in $F_c$.

### Where it acts

`raw.correct_concentration_drift`, second in the raw pipeline: after
`meas_statistics`, so the as-measured statistics stay as measured; before
`convert_gas_mf_to_mr`, because the correction is defined on what the analyser
reported and that conversion consumes the analyser's own H₂O; and before
`filter_physical_thresholds`, because a drifted analyser reads outside the
plausible range by definition, and screening first would delete the slots the
correction exists for. H₂O is corrected before the other gases on the same
analyser, because the corrected water enters their equivalent pressure.

The absorption happens in the optical cell, so a closed path uses its own
`T_CELL`/`PRESS_CELL` and an open path uses ambient.

Two methods: `offset` (mean only, needs no curve, does not correct the flux)
and `fratini14` (the linearised form above; `fratini14_gain` is an accepted
alias). The sample-by-sample form of Eq. (10) was implemented and dropped on
2026-09-13 — it is the exact inversion only where the analyser's real
per-sample cell state exists, and it survives as the reference the gain is
tested against. The calibration curve is a property of the unit and lives in
`[calibration.<handle>]` of the site metadata; for LI-COR analysers it is
scraped automatically from the `system_config/co2app.conf` carried inside
every `.ghg` archive. Full treatment, including where the anchors come from
and two deliberate departures from EddyPro's implementation:
[`design/concentration-drift.md`](design/concentration-drift.md).

## Uncorrected Flux Decision Tree (Draft)

Definitions:
- **MR** = mixing ratio (gas / dry air)
- **MF** = mole fraction (gas / moist air)
- **MD** = molar density (gas / volume of moist air)
- **rho_dry** = dry-air molar density
- **rho_wet** = moist-air molar density

### Closed-path analyzers

| Input type | H₂O from same analyzer? | Uncorrected flux | Required inputs | Notes |
|---|---|---|---|---|
| MR | n/a | $F = \overline{\rho_d} \, \overline{w' \, \text{MR}'}$ | $\overline{\rho_d}$ | Direct and preferred |
| MF | yes | Convert MF → MR at raw level, then $F = \overline{\rho_d} \, \overline{w' \, \text{MR}'}$ | H₂O (same analyzer), $\overline{\rho_d}$ | Best case for MF |
| MF | no | $F = \overline{\rho_a} \, \overline{w' \, \text{MF}'}$ | $\overline{\rho_a}$ | Fallback; imperfect |

Selection priority (closed-path):
- Prefer `GAS_MR` when available (post raw-level MF to MR conversion).
- Otherwise use `GAS_MF` if present.
- A gas logged only as `GAS_MD` is made a mixing ratio at raw level with
  the analyser's cell temperature and pressure ($\chi = \rho R T_{cell} /
  P_{cell}$, then dried). Where that cannot be done (the cell variables'
  `source_units` undeclared, or the cell columns missing) the gas gets
  **no flux**, never the open-path treatment: the cell damps the
  temperature fluctuations the ambient WPL terms correct for. The output's
  `<FLUX>_NO_FLUX_REASON` says why, and metadata validation reports it
  (`closed-path-cell-units-missing`).

### Open-path analyzers

| Input type | Uncorrected flux | Required inputs | Notes |
|---|---|---|---|
| MD | $F = \overline{w' \, \text{MD}'}$ | covariance only | Temporary flux before WPL |
| MR or MF | Treat as closed-path rule above | $\overline{\rho_d}$ or $\overline{\rho_a}$ | Instrument claims internal conversion |

Selection priority (open-path):
- Default to `GAS_MD` even if `GAS_MR` exists.
- Allow `GAS_MR` (or `GAS_MF`) only if the user declares it flux-grade with
  `instrument.<id>.allow_openpath_mr = true`. The instrument registry has no
  such field, so the declaration is the user's alone. Without it a gas
  logged only as MR/MF gets no flux, and metadata validation says so
  (`open-path-no-molar-density`).
- `path_type` comes from the metadata, else from the registry for the model.
  If neither gives one, the analyser is processed as a closed path and
  validation warns (`gas-analyzer-path-type-unknown`).
- The same rule (`instruments.flux_form_order`) picks the column for
  everything derived from a flux: its QC tests, random uncertainty,
  spectral-assessment columns, record counts and inherited time lags.

### Corrections (post-uncorrected, later stages)

#### Overview

After raw (uncorrected) fluxes are computed, two corrections are applied:

1. **WPL density correction** (Webb, Pearman & Leuning, 1980) — corrects
   molar-density-based fluxes for the effects of simultaneous heat and water
   vapor transport on air density.
2. **Humidity correction for sensible heat** (van Dijk et al., 2004) — removes
   the humidity contamination from sonic temperature measurements to obtain the
   true sensible heat flux.

These corrections are interdependent: the WPL correction for CO2 and other
trace gases requires fully-corrected H and LE. The pipeline therefore executes
them in a specific order (see Execution Order below).

#### Execution order

The `fluxes_driver` orchestrates eight sequential steps:

```
1. matter_fluxes_driver(stage="raw")        Raw molar/mass fluxes for all gases
2. energy_fluxes_driver(stage="raw")        Raw H and LE (from raw H2O flux)
3. matter_fluxes_driver(stage="wpl_h2o")    WPL for H2O only (uses raw H)
4. energy_fluxes_driver(stage="humidity")   Humidity correction on H; recompute LE
5. h2o_humidity_fixed_point                 3 and 4 again, with the corrected H, until
                                            E and H stop moving (a handful of passes)
6. matter_fluxes_driver(stage="wpl")        WPL for CO2, CH4, etc. (uses corrected H & LE)
7. momentum_fluxes_driver                   u*, tau (independent of WPL)
8. partition_fluxes                         Stefan-flow / diffusive split
```

Step 8 (Kowalski et al. 2021, `steps/flux/stefan_partition.py`) splits each
gas flux into `<FLUX>_NDIFF` and `<FLUX>_DIFF` and emits `W_STEFAN`. It is
a partition of the reported flux, not a change to it: the two parts sum to
the flux by construction.

This ordering ensures that:
- The open-path water flux and the sensible heat flux are solved together. The
  Webb correction of E needs H and the humidity correction of H needs E; one
  pass from either end is not the answer (EddyPro takes it from the raw E,
  FluxIT took it from the raw H until 2026-09-14, `EP_DIFFERENCES.md` §15).
  Step 5 repeats steps 3 and 4 with the corrected H until neither flux moves
  by more than 10⁻⁹ relative; each pass shrinks the residual by about half
  the specific humidity, so four to six passes do it. The number of passes is
  kept with H.
- CO2/CH4/N2O/... WPL uses fully-corrected H (post-humidity) and fully-corrected
  H2O/LE (post-WPL).

#### WPL density correction

**Applicability.** WPL applies only to fluxes computed from molar density (MD)
measurements — typically from open-path gas analyzers. It does NOT apply to:

- **Mixing ratios (MR)**: inherently conserved under density fluctuations, so
  the flux $F = \overline{\rho_d} \, \overline{w' \, \text{MR}'}$ needs no density correction.
- **Mole fractions (MF)** that reached the flux stage: the raw flux already
  used `rho_wet` as the density multiplier. MF should normally have been
  converted to MR at the raw-data level; if it arrives unconverted, the raw
  flux definition is the best available and WPL does not apply.
- **Open-path MR with `allow_openpath_mr = true`**: some manufacturers claim
  their open-path instruments output flux-grade mixing ratios. When the user
  opts in via metadata (`instrument.<id>.allow_openpath_mr`),
  these are treated like closed-path MR (no WPL).

WPL is globally gated by the configuration flag `flux_computation.compensate_density_fluctuations`
(default: `true`). Setting it to `false` disables both WPL stages.

When WPL applies but one of its inputs is missing, the flux is not published.
The missing input can be the sensible heat flux, a water-vapour flux for the
dilution term, the gas's mean density, or the air's temperature or density.
The uncorrected molar-density flux is not the flux: it remains as
`<FLUX>_UNCORR`, and a warning names what was missing
(`fluxes._refuse_wpl`).

One exception, EddyPro's: an **open-path** gas other than H₂O whose dilution
term cannot be formed — σ absent or not finite, or no finite water-vapour flux
— keeps the thermal term alone,
$F_{c} = F_{c,\text{raw}} + (\overline{c}/\overline{T})(H/\rho c_p)$
(`fluxes23_rp.f90:426-430` for CO₂, `626-629` CH₄, `801-804` gas4, with the
Burba terms FluxIT does not have at zero). That is a slot of unknown humidity:
since tasks 079 and 082 it is computed with dry air, σ NaN and the water flux
lost, and until task 084 every open-path gas was lost with it. H₂O, E and LE
stay lost there, as in EddyPro. The record's `terms` (`thermal`, else
`dilution+thermal`) reaches the output as `<FLUX>_WPL_TERMS`. A closed-path
molar density is not given this branch, and EddyPro's other two open-path
branches — the dilution term alone where $H$ is unknown, no WPL where neither
term can be formed — are not FluxIT's: it refuses the flux without $H$, and
a NaN $H$, $T$ or $\rho c_p$ gives a NaN flux.

**Formula — generic gas $c$ (MD measurement):**

$$F_{c,\text{wpl}} = F_{c,\text{raw}} + \frac{\overline{c}}{\overline{\rho_d}} \, \frac{F_{\text{H}_2\text{O}}}{1 + \mu \sigma} + \frac{\overline{c}}{\overline{T}} \frac{H}{\rho c_p}$$

Where:
- $F_{c,\text{raw}}$ = uncorrected molar flux of gas $c$ [mol m⁻² s⁻¹]
- $\overline{c}$ = slot-mean molar density of gas $c$ [mol m⁻³] (from `res.st`)
- $\overline{\rho_d}$ = dry-air molar density [mol m⁻³] (from `res.td`)
- $\mu = M_d / M_w \approx 1.608$ (from `constants.MU`)
- $\sigma = \overline{\rho_w} / \overline{\rho_d}$ = water-vapour to dry-air mass density ratio
- $F_{\text{H}_2\text{O}}$ = WPL-corrected H₂O molar flux [mol m⁻² s⁻¹]
- $\overline{T}$ = air temperature [K] (from `res.td`)
- $H$ = sensible heat flux [W m⁻²] (humidity-corrected)
- $\rho c_p$ = volumetric heat capacity [J m⁻³ K⁻¹] (from `res.td`)

This is Webb et al. (1980) eq. 24, which the paper states with the *raw*
vapour covariance, $F_c = \overline{w'\rho_c'} + \mu (\overline{\rho_c}/\overline{\rho_d}) \overline{w'\rho_v'} + (1+\mu\sigma)(\overline{\rho_c}/\overline{T})\overline{w'T'}$,
rewritten with the corrected flux of eq. 25 and in molar quantities: $\mu$
cancels against the molar masses and, since $\overline{\rho_v}/\overline{\rho_d} = \mu\sigma$,
the thermal factor $(1+\mu\sigma)$ reduces to 1. EddyPro's open-path form
(`fluxes23_rp.f90`, Level 2 `co2`) is the same expression. Until 2026-09-13
the dilution term carried an extra $\mu$ and no $1/(1+\mu\sigma)$, 1.6 times
the paper's; it went unnoticed because the only open-path reference run had
the correction off on both engines (`docs/evidence/2026-09-13-vet-fluxit-session.md`).

**Formula — H₂O self-referencing form (wpl_h2o stage):**

$$F_{\text{H}_2\text{O},\text{wpl}} = \left(1 + \mu \, \sigma\right) \left[ F_{\text{H}_2\text{O},\text{raw}} + \frac{\overline{\rho_w}}{M_w \, \overline{T}} \frac{H_\text{raw}}{\rho c_p} \right]$$

Where:
- $\overline{\rho_w}$ = water vapor mass density [kg m⁻³] (from `res.td["RHO_W"]`)
- $H_\text{raw}$ = raw sensible heat flux (pre-humidity-correction)

This is eq. 25: the factor $(1 + \mu \, \sigma)$ multiplies both the
covariance and the thermal term. The raw $H$ is only the first pass: EddyPro
recomputes this flux once with the humidity-corrected $H$ (its Level 3 `E`),
and FluxIT repeats the pair until neither flux moves (step 5 of the execution
order above, since 2026-09-14; `tests/e2e/EP_DIFFERENCES.md` §15).

**H2O source selection for the dilution term.** When applying WPL to a trace
gas variable `GAS_MD@<inst_id>`, the implementation:
1. First looks for an H2O flux from the **same analyzer** (`H2O_*@<inst_id>`)
   in the same sonic's matter fluxes.
2. Falls back to **any available H2O flux** for that sonic if the same
   analyzer does not measure water.
3. Records which H2O source was used in the output entry for traceability
   (`h2o_source` field).

#### Humidity correction for sensible heat

Sonic anemometers derive temperature from the speed of sound, which is
affected by humidity. The raw sensible heat flux from sonic temperature
therefore contains a humidity contamination term that must be removed.

**Formula** (van Dijk et al., 2004):

$$H_\text{corr} = H_\text{raw} - \rho c_p \cdot 0.51 \, \overline{T} \, \overline{w'q'}$$

Where:
- $H_\text{raw}$ = raw sensible heat flux [W m⁻²] (from `energy["H"]["raw"]`)
- $\rho c_p$ = volumetric heat capacity [J m⁻³ K⁻¹]
- $\overline{T}$ = air temperature [K]
- $0.51$ = approximate coefficient for humidity effect on speed of sound
- $\overline{w'q'}$ = kinematic specific humidity flux [kg kg⁻¹ m s⁻¹]

The specific humidity flux is derived from the WPL-corrected H₂O molar flux:

$$\overline{w'q'} = \frac{F_{\text{H}_2\text{O},\text{wpl}} \cdot M_w}{\overline{\rho_a}}$$

where $\overline{\rho_a}$ is the moist air mass density [kg m⁻³] from `res.td`.

Where the water-vapour flux is unknown (no water channel, or a NaN one
through an analyser outage) $H$ is not corrected: $H_\text{corr} = H_\text{raw}$
and `H_HUMCORR_H2O_SOURCE` is empty, as EddyPro's `Flux2%H = Flux1%H` when
its $E$ is missing (`src_rp/fluxes23_rp.f90:158-169`; task 079). The same
holds where the water-vapour flux is known but $q$ is not (the slot's H2O
mean was at or below zero, so the air was taken as dry): EddyPro corrects
only for `Ambient%Q >= 0`, and the $(1 + 0.51\,\bar q)$ denominator would
otherwise make $H$ NaN (task 082).

After correcting $H$, the humidity stage also recomputes $LE$ from the
WPL-corrected H₂O flux:

$$E = F_{\text{H}_2\text{O},\text{wpl}} \cdot M_w \qquad [\text{kg m}^{-2}\text{ s}^{-1}]$$

$$LE = E \cdot \lambda \qquad [\text{W m}^{-2}]$$

#### Storage in `res.fx`

Results are stored per sonic, per category, per variable, per stage:

```
res.fx[sonic_id]["matter"][var]["raw"]       Raw flux + metadata
res.fx[sonic_id]["matter"][var]["wpl"]       WPL-corrected flux + diagnostics
res.fx[sonic_id]["energy"]["H"]["raw"]       Raw sensible heat flux
res.fx[sonic_id]["energy"]["H"]["humidity"]  Humidity-corrected H
res.fx[sonic_id]["energy"][h2o_var]["raw"]       Raw LE
res.fx[sonic_id]["energy"][h2o_var]["humidity"]  LE from WPL-corrected H2O
```

The `_flatten_downstream` function in `run.py` iterates all stages
generically, so WPL and humidity entries are automatically included in output.

#### Special cases

- Open-path instruments that output MR/MF are treated as closed-path for the
  uncorrected flux definition and WPL is skipped.
- Incompressible flow (aquatic EC) may bypass WPL — not yet implemented.
- LI-7700 and similar analyzers may need spectroscopic corrections — not yet
  implemented.

---

## Spectral Correction Factors

### Overview

Turbulent fluxes measured by eddy covariance are attenuated by both
**low-pass** (high-frequency loss) and **high-pass** (low-frequency loss)
filtering effects.  The band-pass correction factor (BPCF) accounts for both:

$$
\text{BPCF} = \frac{\displaystyle\int_0^\infty Co(f)\,\mathrm{d}\ln f}
                    {\displaystyle\int_0^\infty T_{\text{LP}}(f)\;T_{\text{HP}}(f)\;Co(f)\,\mathrm{d}\ln f}
$$

where $Co(f)$ is the theoretical cospectral model (e.g.\ Kaimal),
$T_{\text{LP}}(f)$ is the combined low-pass transfer function (sensor
response, path averaging, tube attenuation, separation), and
$T_{\text{HP}}(f)$ is the high-pass transfer function imposed by the
detrending method.

### Factorisation: $\text{BPCF} \approx \text{LPCF} \times \text{HPCF}$

In practice, the low-pass and high-pass transfer functions operate on
opposite ends of the frequency spectrum with negligible overlap:

- $T_{\text{LP}}$ attenuates at $f \gtrsim 1$\,Hz (sensor/tube/separation);
- $T_{\text{HP}}$ attenuates at $f \lesssim 0.01$\,Hz (detrending cutoff);
- the cospectral peak lies at $f \sim 0.01$--$0.1$\,Hz.

Define the individual correction factors:

$$
\text{LPCF} = \frac{\displaystyle\int Co(f)\,\mathrm{d}\ln f}
                    {\displaystyle\int T_{\text{LP}}(f)\;Co(f)\,\mathrm{d}\ln f},
\qquad
\text{HPCF} = \frac{\displaystyle\int Co(f)\,\mathrm{d}\ln f}
                    {\displaystyle\int T_{\text{HP}}(f)\;Co(f)\,\mathrm{d}\ln f}
$$

Let $I = \int Co\,\mathrm{d}\ln f$ (the ideal integral).  Then:

$$
\frac{1}{\text{BPCF}} = \frac{1}{I}\int T_{\text{LP}}\,T_{\text{HP}}\,Co\,\mathrm{d}\ln f
$$

Since $T_{\text{LP}} \approx 1$ where $T_{\text{HP}} < 1$ and vice versa, the
integrand splits:

$$
T_{\text{LP}}\,T_{\text{HP}}\,Co \;\approx\; T_{\text{LP}}\,Co + T_{\text{HP}}\,Co - Co
$$

Integrating and dividing by $I$:

$$
\frac{1}{\text{BPCF}} \approx \frac{1}{\text{LPCF}} + \frac{1}{\text{HPCF}} - 1
$$

For correction factors close to 1 (i.e.\ $\text{LPCF} = 1 + \epsilon_L$,
$\text{HPCF} = 1 + \epsilon_H$ with $\epsilon \ll 1$), this simplifies to:

$$
\boxed{\text{BPCF} \approx \text{LPCF} \times \text{HPCF}}
$$

This factorisation allows FluxIT to compute the low-pass correction
(Moncrieff et al. 1997, in situ) and the high-pass correction (detrending
method) independently and multiply them. Massman (2000)'s closed form is not
factorised: its a and b terms are the high-pass, always applied, so the
separate high-pass factor is never multiplied into a massman00 factor (D32).

### Low-pass correction factor (LPCF)

Computed by ``correct_spectral_attenuations_driver`` using either the Moncrieff (1997)
numerical integration or the Massman (2000) closed-form approximation.
Transfer function components: sensor dynamic response, path averaging,
tube attenuation (closed-path), sensor separation.

The analyser's path averaging treats an open path, and a closed path that
declares no cell pressure, as a sensor in the wind: Moore (1986)'s line term
at $x = \pi f L / U$ (Moncrieff), $\tau = L / 4U$ plus the volume term
$(0.2 + 0.4\,w/L)\,L/U$ (Massman). A closed cell that declares its pressure
(`cell_pressure`, the TGAs) is a cell the sample flow drives, averaged along
its length $L$ at the gas speed in it,

$$U_{\text{cell}} = \frac{Q \, p_a / p_{\text{cell}}}{\pi d^2 / 4},$$

with $Q$ the sample flow at ambient pressure $p_a$ and $d$ the cell's inner
diameter: $x = \pi f L / U_{\text{cell}}$, $\tau = L / 4U_{\text{cell}}$, and
no volume term. Missing $Q$, $p_{\text{cell}}$, $p_a$ or $d$ leaves the cell
with no averaging term, never the wind-driven one (Grey, 26 Nov 2026;
`spectral_corrections._analyser_averaging`). A TGA200A (12.7 mm, 3.1 kPa) at 15
L/min moves its gas at 64 m/s, so the term's half power sits near 28 Hz, where
the same 1.46 m cell read as a sensor in a 2.5 m/s wind cut at 1.1 Hz.

### High-pass correction factor (HPCF)

Depends on the detrending method used during raw processing.  Analytical
high-pass transfer functions (references: Moncrieff et al.\ 2004,
Kristensen 1998, Aubinet et al.\ 2000, Geissler \& Ibrom 2008):

| Detrending method | $T_{\text{HP}}(f)$ |
|---|---|
| **Block average** | $1 - \operatorname{sinc}^2(\pi f T)$ where $T$ = averaging period |
| **Linear detrend** | $1 - \operatorname{sinc}^2(\pi f T) - \frac{3\bigl[\operatorname{sinc}(\pi f \tau) - \cos(\pi f \tau)\bigr]^2}{(\pi f \tau)^2}$ where $\tau$ = time constant |
| **Running mean** | $\frac{\varphi^2}{1 + \varphi^2/\eta}$ where $\eta = e^{-\Delta t/\tau_c}$, $\varphi = 2\pi f \cdot \eta / [f_s(1-\eta)]$ |
| **Running median** | No closed form; approximated as running mean with same $\tau$ |
| **ALS baseline** | No closed form; not corrected (low-frequency correction negligible for block-length $\lambda$) |

The HPCF is computed by ``_apply_highpass`` under ``low_frequency = analytic``
and multiplied into the LPCF of every flux but a massman00 one (D32): the
final correction applied to such a flux is $\text{SCF} = \text{LPCF} \times \text{HPCF}$.

### Instrument registry (`instruments.ini`)

Ships with fluxit. Sections: `sa.<model>`, `ga.<model>`,
`integrated.<model>`. A sonic carries `path_length` (mm, slant),
`hpath_length` (mm) and `response_time` (ms); a gas analyser `path_type`
(open/closed), `path_length`, `path_width` (mm) and `response_time` (ms);
an integrated system both, under `sa_` / `ga_` prefixes. User metadata
overrides the registry. A named model is usable only when its entry carries
every one of those from a vendor document; an incomplete entry is treated as
generic and the metadata gate refuses the run until the site declares the
rest (`docs/INSTRUMENT_REGISTRY.md`). `generic_sonic`, `generic_open_path`,
`generic_closed_path` and `model = custom` name an instrument the registry
does not describe; an unknown model is an error.

### Two-pass micrometeorology

```
statistics → micromet_pass1 → spectral_corrections → thermodynamics
           → fluxes → micromet_pass2
```

Preliminary z/L before spectral corrections, final z/L after corrected
fluxes. One iteration is sufficient (spectral factors are weakly sensitive
to z/L).

### SCF dict format

`res.scf` uses the same nested dict format as `res.cv`:
`scf["W@A"]["CO2_MIXING_RATIO@B"]` = correction factor. Defaults to 1.0
when absent.

### Multi-slot methods (planned)

For in-situ spectral corrections (Fratini et al. 2012), planar fit, and time lag
optimisation. **Planar fit: implemented 2026-09-10** as
`fluxit assess planar-fit` plus `raw.correct_anemometer_tilt = planar_fit`;
decisions and rejected alternatives in `docs/design/planar-fit.md` (D1–D16;
D10–D16, 2026-09-22, are the detection of period changes and of wind sectors,
with the proposals made by `fluxit assess changes`, `docs/design/changes.md`,
and confirmed by the user in `period_breaks`).
- Moving window approach: use N days/months before current slot.
- Metadata change-log aware: truncate window at change points (instrument
  swaps, height changes).
- Slot-level summary cache for ensemble methods.

### In-situ spectral corrections (`in_situ`)

The method value is `in_situ`, not a paper's name: the method is a
composition, and each part keeps the citation of the paper it comes from.

- **Fratini et al. (2012)**: the direct factor, per half-hour, as the ratio of
  the integrals of the measured w'T' cospectrum without and with the gas's
  fitted transfer function (`_fratini12_factor`), and the fallback to the
  parametric factor when the fluxes are too small for the direct one
  (`min_un_*`, EddyPro's `bpcf_fratini_12.f90` test, `_fratini12_low_flux`).
- **Ibrom et al. (2007)**: the first-order (IIR) transfer function fitted to
  the class ensembles of the spectral ratio, the cut-off's dependence on RH
  for sorbing gases on a closed path (the fc(RH) model; an open path's water
  vapour has no walls to sorb on and is fitted as CO2 is, in one class,
  `spectral_assessment.rh_classed`, fluxit-254), and the parametric factor of the
  fallback, fitted on the degraded covariances (`degraded_cov`).
- **Aslan et al. (2021)**: the fitted white-noise term of the power-spectral
  fit (`hf_noise_method = psa_a21`).
- **Peltola et al. (2021)**: the cospectral approach (CSA) and the H·H_p
  transfer function (Phase B below).
- **Horst & Lenschow (2009)**: the optional separation term
  (`horst_lenschow09`).

Until fluxit-159 (18 Nov 2026) the value was `fratini12`, which credited the
whole method to one of its parts.

**Phase A (implemented)**: per-slot summary diagnostics, 100-bin spectra,
ensemble accumulation, IIR transfer function fitting (PSA and CSA
approaches), fc(RH) model for sorbing species, Ibrom parametric BPCF
fallback. Config namespace: `flux_computation.correct_spectral_attenuations.in_situ.*`.

**Phase B (implemented)**: Peltola H·H_p transfer functions, CSA
(cospectral approach) with flux-direction filtering, rolling-window
classification with segment boundaries, per-species sorbing/non-sorbing
trait from `species.ini`.

Architecture decisions:
1. The reduction runs the raw pipeline under a recipe fixed in code (block
   detrend, double rotation, covmax timelag, linear interpolation, vickers97
   despiking and the physical bounds at the default pipeline's settings
   (mauder13 until recipe 42, D3), the Vitale battery, and every parameter
   of each): a closed
   set the user's flux-processing config cannot reach, with an allow-list
   for the few project keys it reads (D3).
2. Gas discovery is dynamic from metadata VIDs, not hardcoded. Sorbing
   trait from `species.ini` determines RH vs month classification.
3. PSA normalises by variance; CSA normalises by signed covariance with
   flux-direction filtering (Peltola et al. 2021).
4. `fitting_method` derived from `tf_source`: PSA → H, CSA → H·H_p.
5. Fn bounds in `curve_fit` scale relative to initial guess (Fn0 × 0.01
   to Fn0 × 100).

---

## Spectral Analysis (reduction products)

> **Framing corrected 2026-09-07.** This section was written for a desktop UI
> in `src/fluxit/ui/` that was a proof of concept and **has been deleted**.
> There is no UI in this repository. The mathematics below is unchanged and
> still current — it describes the spectra the **reduce** phase computes and
> writes to `ec/reduction/`, which a UI (separate product,
> separate repo) reads and plots. Read "the UI does X" below as "the consumer
> of these products does X"; the display conventions are recorded here because
> they are what the products are shaped for.

The reduction computes power spectral density (PSD) for EC variables, stored in
variance-preserving form for display below a time-series plot.

### Computation

PSD is estimated via Welch's method, from segment transforms computed once
per column and shared by every auto- and cross-spectrum
(`onboard_products._welch_segment_ffts`, numerically identical to
`scipy.signal.welch` / `csd` with `detrend=False`):
- The slot mean is removed before segmenting; nothing is detrended inside a
  segment
- Hann window, 50 % overlap
- Segment length: $N_{\text{seg}} = \max(256,\; N/8)$
  (the recipe's `reduce.SPECTRAL_REPRESENTATION`, no project setting: D1)
- Result: one-sided PSD $S(f)$ with the DC component removed

The spectrum is displayed in **variance-preserving form** $f \cdot S(f)$, where
equal areas under the curve on a semi-logarithmic plot represent equal
contributions to total variance. Values are averaged into 100 logarithmically
spaced frequency bins between $1/T_{avg}$ and $f_s/2$
(`SpectralSettings.n_bins`) for visual smoothness; under the default segment
length the lowest frequency estimated is $8/T_{avg}$, so about 60 to 65 of the
100 bins are populated for a half-hour at 10 to 20 Hz and the rest are NaN.
The reduction stores the quadrature spectrum
`Q_<x>_<y>` beside every cospectrum `Co_<x>_<y>`, in the same form, which
is what lets `xspectra.py` re-lag a stored cospectrum and derive coherence
and phase without returning to raw data
(`docs/teaching/relagging-cospectra.md`: the mathematics, the procedure and
the error budget).

### Axes

**X-axis** (togglable):
- Natural frequency $f$ (Hz)
- Normalized frequency $n = f \cdot z_{\mathrm{eff}} / \bar{U}$, where
  $z_{\mathrm{eff}} = z_{\mathrm{sonic}} - 0.67 \, h_{\mathrm{canopy}}$ and
  $\bar{U} = \overline{\sqrt{u^2 + v^2}}$ is mean horizontal wind speed

For wind spectra, and for wind-gas cospectra, the UI uses the height of the
selected sonic anemometer. For gas-only spectra, it uses the first sonic height
defined in metadata. If `instrument.<id>.sonic.height` is missing, the legacy
`Site.measurement_height` field remains a fallback.

**Y-axis** (togglable):
- Absolute: $f \cdot S(f)$ (preserves physical units)
- Normalized: $f \cdot S(f) / \sigma^2$ (dimensionless)

A $-2/3$ slope reference line is overlaid in the high-frequency region as a
visual guide for the inertial subrange.

## Quality classes of the CH4, N2O and other gas fluxes

`clean_fluxes` classes NEE, LE, H and TAU by the Vitale et al. (2020)
battery after RFlux's `cleanFlux`. Every other gas the species registry
declares gets a class too when the output has its flux (`FCH4`, `FN2O`,
`flux_name_for`), from a subset of the battery (`GAS_FLUX_TESTS`,
`GAS_IPT_TESTS`), each at the threshold the four fluxes use for the same
test: the fraction of missing records and the longest gap (`FCH4_FMR_STAT`
> 5 / 15 %, `FCH4_LGD_STAT` > 90 / 180 s), low signal resolution
(`FCH4_LSR_STAT` ≤ 0.995 / < 0.99), the HF, HD and KID tests on w and on the
gas series (`CH4_<FORM>_HF5_STAT`, ...), and ITC on w, which is the same for
every flux of the half-hour. The wind-sector and sonic-diagnostic rules of
the slot apply as to every flux; the gas-analyser diagnostic column
(`--ga-diag-col`) stays NEE's and LE's.

Not stationarity: neither M98 nor Foken classes a gas flux (Grey,
27 Nov 2026: "stationarity wont do"), because a CH4 or N2O flux varies
within the half-hour for reasons of its sources, not of the measurement.
Nor the absolute limits, DDI or DIP of the gas series, and no out-of-range
limits, storage term or u* rule: the four fluxes' are numbers for CO2, water,
heat and momentum that have no counterpart here. The stuck-signal count
`FCH4_N0_STAT` has no Vitale threshold and is written beside the class as a
value. The columns follow the four fluxes' names (`FCH4_DATA_FLAG`,
`FCH4_OVERALL_FLAG`, `FCH4_SEVER_FLAG`, `FCH4_MODER_FLAG`, `FCH4_FMR_FLAG`,
`FCH4_LGD_FLAG`, `FCH4_LSR_FLAG`, `CH4_HF5_FLAG` ... `CH4_KID_FLAG`;
`gas_flag_columns`), and step 3 despikes a gas flux under its own
missing-data guard, so a gappy CH4 record never stops it for the four.
A gas flux's `-9999` and its statistics' are read as missing ("not tested"),
since it has no out-of-range limit to catch them.

## Non-stationarity: the Mahrt (1998) ratio

The M98 test of the Vitale et al. (2020) battery (Source 5, non-stationary
conditions) compares how much a flux varies between the parts of an
averaging period with the random error its variation within those parts
implies (Mahrt 1998, *J. Atmos. Oceanic Technol.* 15, 416–429, section 4c).
It is `qc.m98.<flux>` in the results, `<FLUX>_M98_STAT` (and the FLUXNET
`<FLUX>_NSR`) in the output, `qc_m98_<flux>` in the reduction's summary,
and `clean_fluxes` flags it moderate above 2 and severe above 3
(`per_flux.M98_MODERATE`, `M98_SEVERE`). For TAU it is the larger of the
(w, u) and (w, v) ratios.

### Mahrt's equations

The period is cut into $I$ records of $J$ segments each. With $F_{ij}$ the
flux (the covariance of $w$ and the scalar) of segment $j$ of record $i$,
$\bar F_i = \frac1J \sum_j F_{ij}$ and $\bar F = \frac1I \sum_i \bar F_i$:

$$\sigma_{wi} = \left[\frac{1}{J-1}\sum_{j=1}^{J}\left(F_{ij}-\bar F_i\right)^2\right]^{1/2},
\qquad \sigma_W = \frac1I \sum_{i=1}^{I}\sigma_{wi} \qquad \text{(Eq. 8)}$$

$$RE = \frac{\sigma_W}{\sqrt{J}} \qquad \text{(Eq. 9)}$$

$$\sigma_{btw} = \left[\frac{1}{I-1}\sum_{i=1}^{I}\left(\bar F_i-\bar F\right)^2\right]^{1/2}
\qquad \text{(Eq. 10)}$$

$$NR = \frac{\sigma_{btw}}{RE} \qquad \text{(Eq. 11)}$$

### The segmentation

`per_flux._m98_pair` takes RFlux's (`R/mahrt.R`, the implementation behind
Vitale et al. 2020). The pairs with a missing value are dropped first. A
record is $W_L = 2995$ pairs, or 5995 when more than 20,000 remain (20 Hz):
about five minutes. A segment is $W_L/6$ pairs, about 50 s, placed as R's
`zoo::rollapply` places a fractional window (start
$\lfloor 1 + k\,W_L/6 \rfloor$, length $\lfloor W_L/6 \rfloor$). A
complete half-hour therefore has $I = J = 6$. A record counts only when it
is whole, so the sixth exists only when at least $6\,W_L$ pairs remain:
17,970 of 18,000 at 10 Hz, 35,970 of 36,000 at 20 Hz. With more pairs
missing, the ratio is formed from five records.

### Where fluxit departs from Mahrt, and where RFlux does

**RFlux's error, which fluxit does not follow.** RFlux's `mahrt()` divides
records 1–5 by $J - 1 = 5$, as Eq. 8 does, but divides the sixth record's
sum by `length(COVw)`: the number of segments in the whole half-hour, 36.
That record's $\sigma_{wi}$ is then $\sqrt{5/36} = 0.37$ of Eq. 8's.
When the six records are alike, $\sigma_W$ is
$(5 + \sqrt{5/36})/6 = 0.895$ of Eq. 8's, and the ratio is
$6/(5 + \sqrt{5/36}) = 1.117$ times Mahrt's: **about 12 % high**. Since
fluxit-243 (D37) fluxit divides every record's sum by its own number of
segments less one, as Eq. 8 does. Until then `_m98_pair` copied RFlux
line for line, for parity (fluxit-225). On csi-week (10 Hz, whole week)
every half-hour with a ratio had six records, and on Farm Eagle (20 Hz)
515 of 517 did. The ratio fell by a median of 9–10 % for each flux on
both.

**Two smaller departures, which fluxit keeps from RFlux.**

1. *The centres.* A segment's flux is compared with its record's own
   covariance $F_i$, computed over the whole record, rather than with the
   mean of its segments' fluxes $\bar F_i$. The between-record spread is
   taken round the covariance of the whole half-hour $F$, rather than round
   the mean of the record fluxes $\bar F$. Since
   $\sum_j (F_{ij} - F_i)^2 = \sum_j (F_{ij} - \bar F_i)^2 + J(\bar F_i - F_i)^2$,
   and likewise for the records, either choice can only raise its spread.
   The first lowers the ratio and the second raises it. Each centre
   differs from Mahrt's mainly by the covariance between the segments'
   (or the records') means.
2. *The divisor of RE.* $\sigma_W$ is divided by the square root of the
   number of records counted, where Mahrt divides by $\sqrt J$. The two
   are equal whenever all six records are present. With five records
   (more than 30 pairs missing), the ratio is $\sqrt{5/6} = 0.91$ of
   Mahrt's.

## Instrument white noise: Lenschow, Wulfmeyer & Senff (2000)

White instrument noise is uncorrelated from one sample to the next, so it
adds to a series' autocovariance at lag 0 only. The signal's own
autocovariance $R(k)$ at lags $k = 1 \dots 5$ samples, $\tau_k = k / f_s$ in
seconds, is fitted and extrapolated to lag 0, with one of two forms
(`onboarding.noise_fit`, D40):

$$\text{linear (default):}\quad R(\tau) = R_0 - C\,\tau, \qquad
\text{two\_thirds:}\quad R(\tau) = R_0 - C\,\tau^{2/3},$$
$$\sigma^2_{\text{noise}} = R(0) - R_{\text{fit}}(0) = R(0) - R_0 .$$

The straight line is the published practice: Langford et al. (2015, *Atmos.
Meas. Tech.* 8, 4197–4213, Sect. 2.1) extrapolate linearly over lags 1–5 and
report that Lenschow et al. (2000) and Mauder et al. (2013) did too, the
departure from the 2/3 law at these lags likely the analyser's own
averaging; Rannik, Peltola & Mammarella (2016, *Atmos. Meas. Tech.* 9,
5163–5181, Sect. 2.2) fit a line over lags 1…5 (0.1–0.5 s at 10 Hz). The
$\tau^{2/3}$ form is the inertial subrange's, where the signal's structure
function grows as $\tau^{2/3}$.

Lenschow, Wulfmeyer & Senff (2000, *J. Atmos. Oceanic Technol.* 17,
1330–1347) give the method; Mauder et al. (2013, *Agric. For. Meteorol.*
169, 122–135) use it per half-hour, as fluxit does
(`fluxit.lenschow_noise`). The fit is made on the autocovariance, in the
variable's units squared, never on the normalised autocorrelation, and is
the ordinary least-squares line of $R(k)$ on $\tau_k$ (linear) or on
$\tau_k^{2/3}$ (two_thirds). Both forms take the same lags, the same
minimum of three finite lags, the same standard error (with the form's own
intercept weights) and the same rule for a fit above $R(0)$.

**Where it is kept.** The reduction computes it per half-hour and per
column that has an autocorrelation (`onboard_products.spectral_columns`:
the wind components, the sonic temperature, every gas), from the series the
ACF is taken from: gaps filled, linearly detrended. Beside `ACF_<col>`, in
`correlations/`, it keeps `ACV_<col>`, the same series' autocovariance,
unnormalised and unbiased at every lag (each lag's sum over its own
$n - |k|$ pairs), in the column's units squared on the `acf_lags` grid, and
the fit (`onboard_products.NOISE_COLUMNS`): `NOISE_VAR_<col>` (units²),
`NOISE_STD_<col>` (units), `NOISE_R0_<col>` (units²), `NOISE_C_<col>`
(units² s$^{-1}$ under linear, units² s$^{-2/3}$ under two_thirds),
`NOISE_LAGS_<col>` (the lags fitted), `NOISE_SE_<col>` (the variance's
standard error, units²), `NOISE_WHY_<col>` ("" when there is an estimate)
and `NOISE_FORM_<col>` (`linear` or `two_thirds`, the form fitted, so a
reader draws the line the half-hour was fitted with). The units are the
store's (`visualization.stored_unit`).

**Its standard error, and a fit above R(0).** The estimate is
$R(0) - \sum_{k \ge 1} a_k R(k)$, with $a_k$ the least-squares intercept's
weights on the lags ($\sum_k a_k = 1$), so it is the mean over $t$ of
$g_t = \sum_{k \ge 1} a_k\, d_t (d_t - d_{t+k})$, a product of the series
with its own small-lag increments, which decorrelates within a few samples.
Its standard error is that of $g$'s means over 30 blocks (one minute each in
a half-hour; `lenschow_noise.noise_se`). The fit's own residuals do not give
it: the autocovariance's sampling errors at neighbouring lags are nearly
one error, so the residuals are far smaller than the scatter. On a
synthetic von Kármán signal sampled exactly (circulant embedding) the
block standard error equals the scatter over realisations (8.6·10⁻⁴ of the
variance with no noise, 1.4·10⁻³ with a noise of 5 %), and the estimate is
unbiased to within it (`tests/test_lenschow_noise.py`). An $R_0$ above
$R(0)$ by more than two standard errors is no estimate
(`fit_above_variance`): the autocovariance is not the form's at these lags,
as where an instrument's low-pass filter flattens it under the $\tau^{2/3}$
form. Within two it reads 0, noise too small to see. (The synthetic checks
are per form: the von Kármán signal for two_thirds, a first-order
autoregression, straight at these lags, for linear.)

**No estimate** (`NOISE_WHY_`): `no_series` (no finite series),
`too_few_lags` (fewer than three finite lags), `fit_above_variance`, and
`too_few_measured`: a column with less than 90 % of its samples measured
(`spectral_peaks.MIN_MEASURED_SHARE`, the peak search's gate) keeps its fit
but no estimate, because the samples the gap interpolation filled carry no
noise. Above that share a slot reads up to a tenth low.

**Over a period** the view (`visualization.read_view`,
`DiagnosticView.noise`, `docs/design/visualization.md`) gives the median
autocovariance lag by lag with its own fit, and the median of the
half-hourly noise values; one half-hour gives its own.

## Design decisions

Numbered, each with the alternatives rejected. Per-subsystem decisions live
with their design notes under `docs/design/` (the planar fit, the drift
correction, the diagnostic filter); these are the ones with no other home.

### D1. The spectra's representation is the recipe's, not the project's (2026-11-14, fluxit-111; replaces the D1 of 2026-09-16)

The bin count, the segmenting (Welch, $\max(256, N/8)$), the window (Hann)
and the power-of-two truncation (none) of every stored spectrum and
cospectrum are fixed in `reduce.SPECTRAL_REPRESENTATION`. A change there is a
change of the recipe and bumps `REDUCTION_RECIPE_VERSION`. The slot length
(`time.slot_minutes`) is the one project input the products depend on. The
spectral and planar-fit assessments belong to a pipeline (a project) and are
fitted to the store's products, which several pipelines share; if one
pipeline's settings could change those products, another pipeline's
assessment would stop matching them. The project keys
`onboarding.spectral.n_bins`, `nperseg_mode`, `window` and `power_of_two` were
removed with no back compatibility (Grey, 10 Nov), and the EddyPro converter
no longer writes them: it adds one caveat instead.

*Rejected:* the D1 of 2026-09-16, which made the four settings project keys
in every slot's fingerprint. A pipeline that set them re-reduced the shared
store under its own representation, and every other pipeline's assessment
then had to be refitted, or `assess` refused the store.

*Rejected:* keeping the keys and refusing a project that sets them. A UI's
existing projects carry them as options, so every one would fail to
run until edited. Ignoring them costs nothing, because the reduction's
allow-list never lets them cross (`recipe.REDUCTION_ALLOW`).

### D2. The spectral assessment records the reduction it was fitted on (2026-09-16)

A completed reduction writes its signature — the recipe version, the recipe
hash and the slot length (`reduce.reduction_signature`; until fluxit-111 also
the four spectral settings, D1) — into the store manifest. The spectral assessment copies the manifest's signature into its
JSON as `reduction`, and `run` computes the assessment again when the store's
signature differs from the recorded one (`run._assessment_rerun`, outcome
`"reduction"`). `fluxit assess spectral-attenuations` refuses a store whose
manifest signature is not the project's, and a spectra table whose rows carry
different bin counts, which is what a re-reduction that did not complete
leaves behind until the next `reduce` heals it (the stale slots are dropped
from the manifest before the first product is touched).

*Rejected:* recording the four values in the assessment's `config` so they
compare as settings. The values would be the project's, not the products':
`fluxit process` on a store not yet re-reduced under a changed `n_bins` would
have recomputed the assessment on the old spectra and recorded the new value,
and the later re-reduction would then have found nothing to recompute.

*Rejected:* a signature over every slot's fingerprint. It would also catch
new data, so a live site would re-fit the assessment on every day it grows.
A data change was deliberately left to `fluxit assess` on demand, and nothing
about new slots changes what the existing spectra represent.

The planar-fit and time-lag assessments read run means and
covariance-maximised lags from the summary, which the spectral settings do
not touch; they keep comparing settings only.

### D3. The reduction's configuration is a closed recipe, and the raw pipeline is one sequence (2026-10-07)

The reduction's steps read `fluxit.recipe.REDUCTION_RECIPE`: every key they
read, method and parameter alike, with an explicit value, laid over the few
project keys `REDUCTION_ALLOW` lets through — the input, store and metadata
paths, the runtime settings, the slot length, the spectral representation
(D1), the biomet sources, the project's unit definitions, the fallback
sampling frequency, and the drift correction's ambient-temperature check
(below). The biomet treatment and the EddyPro parity of the degraded
covariances crossed too until fluxit-120: the recipe now pins how biomet is
used (D21) and the reduction stores both degraded-covariance variants, so
neither the project's `[biomet]` choices nor `degraded_cov` nor the
compatibility mode changes the reduction. The view the steps see (`ReductionCfg`)
raises on any other key, so a step that reads a key nobody pinned fails the
first time it runs, in the test suite, instead of inheriting the project's
value or a built-in default. The recipe's content is hashed into every
slot's fingerprint and into the reduction signature (D2), so a changed pin
re-reduces the store whether or not `REDUCTION_RECIPE_VERSION` was bumped;
the version is for what the dictionary cannot see. Of the allowed keys,
those that change a product are in the fingerprint when off their default,
as the biomet sources and the spectral settings already were.

The raw pipeline is defined once, as data (`steps/raw/pipeline.RAW_PIPELINE`).
`process` runs every step with its hooks under the project's settings; the
reduction runs the same sequence up to its stop point (the post-time-lag
QC), under the recipe and without hooks, and a step it does not run says
why in the sequence: the as-measured statistics, the wind-direction filter,
the max-missing gate, the random uncertainty and the statistics. A new step
reaches both pipelines by default, and keeping it out of the reduction is a
decision someone has to write down. `tests/test_reduction_recipe.py` holds
the cross-checks: every step is run or marked, every step's method key is
pinned, every pinned key is one `CONFIG.md` documents, two projects that
differ in every raw setting give one reduction.

Until this decision the reduction copied the project's configuration and
overrode the method keys. The methods were pinned; the parameters were not —
the time-lag reference variable, the lag inheritance, the plausibility
bounds of every column, the despiking, interpolation and QC knobs, each
step's failure policy crossed from the project — and the fingerprint could
not see them. One crossing key resolved to something on the campaign:
`despike_raw_data.mauder13.max_pass = 1` in the two in_situ store
projects, a convergence cap set below convergence; the recipe keeps the
despiker's cap of ten (decided 2026-10-08) and those two stores re-reduce
(`evidence/2026-10-07-reduction-recipe-isolation.md`, §4).

**The recipe despikes and bounds as the default pipeline does (fluxit-196,
2026-11-21, `REDUCTION_RECIPE_VERSION` 43).** The despiker is Vickers & Mahrt
(1997) with the driver's own defaults, `despike_raw_data.VICKERS97_DEFAULTS`
(a window of a sixth of the slot advanced by 100 samples, 5 standard
deviations widened by 0.1 a pass, 10 passes, runs of at most 3 samples), and
the sonic's bounds are `filter_physical_thresholds.DEFAULT_THRESHOLDS`' (U, V
±50 m s-1, W ±10 m s-1, T_SONIC 200-350 K). The recipe takes both from
those two tables rather than copying them, so they cannot drift apart from a
default run, and a change in either changes the recipe's hash and
re-reduces. Until recipe 42 the reduction despiked with Mauder & Foken
(2013), z 7, 10 passes, and bounded U, V ±30, W ±5, T_SONIC 233.15-323.15 K.
Mauder & Foken had been pinned in August 2026 "so the T_SONIC and H2O means
used by `_add_rh` agree with the process-time means"; task 110 showed they
did not wherever the project despiked otherwise (D21), and the default
pipeline does. So the stored spectra, cospectra, first looks and summary --
and every default assessment fitted to them -- came from other samples than
a default run's covariances. They now come from the same ones; the lag
(covmax inside the windows against `optimized`) and the QC battery's
post-lag tests still differ (aqueduct `reports/fluxit-190-*`, item 1b).
What is given up: Mauder & Foken's median/MAD test over the whole slot is
the more robust to a sustained run of bad samples -- on csi-week's foggy
night it removed 2,699 of 17,820 open-path H2O samples that Vickers & Mahrt
keeps (D21) -- and a project that despikes with mauder13 now differs from
the reduction where a default one no longer does. Grey's word (21 Nov):
the cheaper of fluxit-190's options, so that a default run can later start
from the reduction's statistics (fluxit-197). *Rejected:* the project's own
despiker and bounds in the reduction: every `[raw]` edit would enter every
fingerprint and re-reduce the store, which this decision exists to prevent.
*Rejected:* copying the default values into the recipe: two tables to keep
equal by hand, which is how the recipe's bounds came to be narrower than
the default run's.

**The drift correction runs in both phases, not with the same part of it.**
`process` applies the project's method, `offset` or `fratini14`, to the
samples. The reduction applies the mean shift only — `offset`, whatever the
project's method, and nothing when the project has the step off. Its
products are not fluxes, so the gain is not its concern; what it needs
corrected are the means, for two consumers: the species plausibility screen,
which must not reject a slot because the analyser was dirty, and the H₂O
mean that sorts slots into the RH classes of the water-vapour cut-off model.
What determines a₀(t) — the anchor file and the settings that interpolate
it — is station metadata, each analyser's `[calibration.<handle>] drift_*`
(fluxit-121; it crossed from the project until then), read by both phases
from the slot's metadata, because the reduction must use the same a₀(t)
as `process` or the two disagree about what the data is; the settings are
in the slot's metadata and so its fingerprint, and while drift is on the
content of every anchor file the timeline names is too, so a revised anchor
file re-reduces the store, a bounded cost as for biomet; while it is off,
nothing is added. A project setting the old `[raw]` keys is refused. The lags and the
normalised spectra the assessments fit are invariant to the gain the
reduction does not apply.

*Rejected:* overriding a copy of the project's configuration, the direction
of construction until now: every key not on the list crosses, and a new
step's keys cross by default. *Rejected:* pinning the EddyPro parity of the
degraded covariances to `native`: it would silently change the spectral
assessment of every project in eddypro mode; it crosses and is
fingerprinted, and storing both variants is the recipe change that would
remove the dependence. *Rejected:* the reduction applying the project's full
drift method: the gain is a flux concern, and the reduction's covariances
would then depend on the method the user chose. *Rejected:* leaving the
drift correction out of the reduction: the plausibility screen then deletes
the drifted slots the correction exists for, and the RH classes sort on
biased water vapour.

### D4. A process run in which every attempted slot failed exits 3 (2026-10-19)

A failed slot is a row with its reason, and a run in which every slot failed
still exited 0 (open since 2026-09-13; a UI's REPORT-001, finding
12). `run.EXIT_NOTHING_PROCESSED = 3` is returned when at least one slot
ended `error` and none ended `ok`; the log names the failures by reason.
Slots skipped as not in the store are not attempts and count neither way,
so a run whose period lies outside the store on purpose still exits 0. 2
stays the fatal error outside the slot loop. `aqueduct/DECISIONS.md` 38.
A run whose slots were ended by the max-missing gate exits 4 (D15).

*Rejected:* non-zero on any failed slot — one bad file would fail a year's
run, and the rows already say which slot failed.

*Rejected:* counting skips as failures, which fails the all-skip run that a
narrow period produces by design.

### D5. The drift figures and the H2O-source provenance carry downstream names (2026-10-19)

Two columns crossed the output boundary in the input vocabulary or not at
all (REPORT-001, findings 6 and 8). The drift correction's per-slot
`drift_gain_<VID>` and `drift_a0_<VID>` are written as `<SPECIES>_DRIFT_GAIN`
and `<SPECIES>_DRIFT_OFFSET` (the absorptance offset a₀), listed in the
schema under `fratini14` and dropped by the writer for a gas no slot
corrected. `<FLUX>_WPL_H2O_SOURCE` and `H_HUMCORR_H2O_SOURCE` held an
instrument-tagged VID; their value is now renamed with the same map that
names the columns (`run._rename_metric_keys`), so it reads as the H₂O
column is headed in the same file: the form alone with one analyser, the
form with the instrument's output id where two measure H₂O.
`aqueduct/DECISIONS.md` 35 and 36.

*Rejected:* `_DRIFT_A0`, the paper's symbol, which a reader of the file
cannot expand; writing the `offset` method's concentration shift under
`_DRIFT_OFFSET`, which would put two units in one column (it stays
unwritten).

*Rejected:* stripping the handle from the provenance unconditionally, which
makes the value ambiguous on the one station where it matters; a second
column pair carrying the instrument id, which doubles the provenance for
that rare station.

### D6. EddyPro's model `none` is the token `none`: an unknown model with a known origin (2026-10-19)

The GHG scrape wrote `instr_1_model=none_1` (the model left unset in the GHG
software) as `model = custom` with EddyPro's placeholder figures, and the
completeness gate then demanded every figure of a custom sonic (REPORT-001,
finding 3). It writes `model = none`, with no figures; the gate reports
`instrument-model-unknown` with a message naming the token's origin and the
two ways out, and runs no specs check on it. `wref = na`, EddyPro's token
for a sonic with no u-axis reference, is accepted by the gate as `spar` by
another name, which is how the engine reads it (finding 2).
`aqueduct/DECISIONS.md` 31 and 32.

*Rejected:* writing no `model` line. A change row cannot remove a key
(`docs/metadata/README.md` §3), so a later state's `none` inherited the
earlier state's model silently: US-Jo3's October sonic became `csat3b` by
accident of the first archive.

*Rejected:* keeping `custom`, a claim the scrape cannot make, with figures
EddyPro invents for a model it does not know.

### D7. The onboarding period bounds the biomet archives before they are hashed (2026-10-19)

The EC stream applied `[onboarding] start_date` / `end_date` before hashing
a file; the biomet stream on the same `.ghg` folder hashed every archive and
read every biomet member whatever the period, which is where a week out of
a 2711-archive folder spent its minutes (REPORT-001, finding 11; measured in
`evidence/2026-10-19-report-001-defects.md`). The window is one function,
`onboard.onboarding_window`, and the biomet stream applies it to the
archives of `format = ghg`, placed by name, before any is hashed or opened.
A whole-period table (`icos_l2`, a Campbell table, a bundle's Biomet) is read
whole, and its records, like a multi-period archive's, are then cut to the
period: a record is stored when any of it lies inside, and kept whole, so
each slot of the period aggregates from the records it would have seen in
the whole table (`onboard_biomet._records_in_period`; the period is part of
the biomet metadata signature). `aqueduct/DECISIONS.md` 39, 2363.

*Rejected:* caching archive hashes in the manifest, which keeps the reading;
leaving the stream as it was and documenting the cost.

### D8. A mass density is declared as the molar density it becomes on ingest (2026-10-19)

A Campbell open path logs CO₂ in mg m⁻³ and H₂O in g m⁻³. Declared as
`<GAS>_MASS_DENSITY`, the column flowed through the raw pipeline as a mass
form the thermodynamics never read: no vapour pressure, no dry-air density,
no `RHO_CP`, and `_refuse_wpl` wrote `FC_UNCORR` alone on every slot of both
TOB1 stations a UI reported (REPORT-002, finding 1). The engine's processing
vocabulary is the three molar forms, and the ingest already divides a mass
density declared for a molar-density VID by the species' molar mass
(`units.py`, 2026-09-13). So the gate refuses `<GAS>_MASS_DENSITY`
(`vid-mass-density`) and says what to declare: `<GAS>_MOLAR_DENSITY` with the
mass unit as `source_units`. Proven on San Joaquin and Logan: FC, LE and H
on every slot. `aqueduct/DECISIONS.md` 141.

*Rejected:* teaching the thermodynamics to read MMD. The flux stage already
converts mass forms (35d5b57), but the schema's flux names, the WPL's water
source, the QC pairing and the storage term each have their own form test;
every one is a place to miss silently, and the store would hold two
representations of one quantity.

*Rejected:* renaming the column on ingest. The store's columns are the
profile's VIDs, by construction (`onboard`'s precomputed schema,
`read_slot`); a renamed column breaks that identity.

The mass ratios (MMR, MMF) are untouched: the flux stage reads them, no
ingest route exists, and no station has logged one.

### D9. Every ratio is mol/mol inside the engine, and a store that holds a trace gas otherwise is refused (2026-10-19)

The SI profile said `nmol/mol` for every gas's ratio but CO₂'s and H₂O's
since the codipy days, while the plausibility bounds (species.ini, mol/mol),
the flux (ρ × cov), the WPL and the QC floors assume mol/mol. A TGA's methane
mixing ratio was therefore stored a billion times too large: every sample
outside the bounds (REPORT-002, finding 3, `CH4_ABSLIM_NREX` = 36000 of
36000 at Logan), and with the bounds alone corrected a flux of 6 × 10⁸
nmol m⁻² s⁻¹. The canonical unit is `mol/mol` for every ratio; the bounds
convert to the column's canonical unit by construction; a manifest records
`ratio_unit`, and `Store.open` refuses a store without it that holds a
trace-gas ratio column, naming the columns and the remedy. Logan's methane
flux is 0.6 nmol m⁻² s⁻¹ median after. `aqueduct/DECISIONS.md` 142.

*Rejected:* keeping nmol/mol and converting at every consumer: four found,
and each new reader of a ratio would have to know.

*Rejected:* bumping `MANIFEST_VERSION`, which re-onboards every store,
including the many without a trace-gas ratio column.

### D10. An assumed time key is announced when a placement first reads it (2026-10-19)

The clock warned, when the metadata was read, about each of the three
undeclared keys a FILE NAME needs. A TOB1 record is placed by its logger
stamps and reads `input_timestamp` alone, so every TOB1 onboard and run
warned about `input_timestamp_reference` and `file_duration` for nothing
(REPORT-002, finding 5). `FileTimeKeys` carries which keys were assumed;
`FileClock.readings` announces the three when a name is placed,
`place_instant` the one a stamp needs. `aqueduct/DECISIONS.md` 144.

*Rejected:* a per-format switch in the gate, which does not know the
format while the clock knows the placement; silencing TOB1 by name in the
clock, which would special-case one format.

### D11. A speed-of-sound column keeps its name; no sonic temperature is derived from it yet (2026-10-19)

**Superseded the same day by D14:** the raw step exists; the converter still
writes `SOS@<handle>`, and the engine derives the temperature from it.

EddyPro's `sos` (US-Jo3's CSAT3 from 2021-10-30) was converted as `T_SONIC`
in m/s; the gate refused every file of that state, the warning REPORT-001
and REPORT-003 saw and neither traced. EddyPro turns the column into a
temperature on read, Ts = c² / 403 K (`define_all_var_set.f90:103`). FluxIT
derives nothing on ingest and has no raw step for it, so the converter
writes `SOS@<handle>` with its unit and a caveat: the state onboards and has
no sonic temperature. The step is a backlog item (NEXT.md, ep2fluxit).
`aqueduct/DECISIONS.md` 145.

*Rejected:* converting in the scrape. The raw files hold m/s and the pair
describes the files; deriving belongs to a raw step, under the recipe.

### D12. The statistics reuse cache has the store's discipline: a cache identity and a slot fingerprint (2026-10-19)

A cached raw-phase statistic was reused when six settings groups compared
equal and, since 2026-10-07, when the slot's data was the data it was
computed from. Nothing in that covered the raw pipeline's own code, the
instrument registry (path types, delays, conventions) or, on the raw-file
pathway, the metadata's content: a cache written on 2026-09-11 was reusable
on 2026-10-19 under identical `raw.*` keys although the despiking floors,
the QC floors and the plausibility screen had all changed in between.

The cache now carries the two levels the reduction already has. The **cache
identity** (`reuse.cache_identity`) is constant across a run's slots and
names the cache's folder: `RAW_PIPELINE_VERSION` (`steps/raw/pipeline.py`,
bumped by hand when a raw step changes behaviour under unchanged settings),
the resolved settings the raw phase reads (`raw.*`, `time.slot_minutes`,
`units.*`, `plugins.*`, `biomet.*`), the species registry and the instrument
registry as parsed. The **slot fingerprint** is that identity, what the
slot's data is (a store slot's reduction fingerprint, a raw file's hash) and
the slot's resolved metadata; each entry carries it and is reused only when
this run computes the same one. Compatibility is equality. Caches live one
folder per identity under `<store>/ec/cache` (or `<output_dir>/reuse_cache`
from raw files), each with an `identity.json` of the parts in the clear, so
a mismatch is explained; pinning (`reuse.identity`) is naming an identity
and guards, never selects. A cache from before the identity is refused as
stale, once per run. A run from a store reads the store's cache and no
other: `reuse.prior_results_folder` is for runs from raw files, whose
cache sits beside each run's output, and `assess_api.reuse_status` tells
a UI before a run how many of a project's slots that cache serves, and
why none when none (fluxit-122, `aqueduct/DECISIONS.md` 5502; rejected:
keeping the folder for store runs too -- every run of a store writes to
the one place, so a folder to point at only lets a store run miss it).
Measured on DE-Geb test14 (336 slots, one worker, the
expensive raw phase, the two engines back to back): from cache 18.2 s
against 19.3 s before, 335 of 336
reused, 368 columns within 1e-9; the from-store time is the raw phase's and
untouched (`evidence/2026-10-19-reuse-cache-identity.md`).
`aqueduct/DECISIONS.md` 241.

The settings name the assessments the raw phase applies -- the time-lag
assessment under an optimized time lag, the planar fit under a planar-fit
tilt correction -- but never their content, and a run picks or fits its
own object by name (fluxit-170, 178): an assessment fitted again under the
same name, or the station's default refitted by a re-reduction of one
slot, left every entry reusable while each one's lags or rotation came
from the old fit. Since fluxit-181 the slot fingerprint also carries the
sha-256 of each assessment file the raw phase reads
(`reuse.assessments_signature`, the digest `pipeline_timelag_signature`
takes of the time-lag one), stamped in `main` after the run has chosen its
objects; `reuse_status` makes the same choice without fitting
(`run._choose_assessments(dry=True)`). A refit with the same bytes is
reused. Before a reduction that is missing or out of date, a choice that
falls to the store (the default, or an earlier run's object) is not known
yet -- the run's reduce fits the default again -- so `reuse_status` counts
nothing and says the reduction comes first (fluxit-184). The spectral assessment is not in it: the spectral correction is
a flux-phase step, which a reused slot runs again. *Rejected:* the
assessments' content in the cache identity -- every refit would leave a
whole folder of entries behind in the store for nothing to read
(`aqueduct/DECISIONS.md` 8961).

*Rejected:* score-based compatibility — a cache "close enough" on most
settings reused for the slots it covers. A score is how reuse goes silently
wrong: there is no statistic that is almost the right one.

*Rejected:* partial reuse across caches of different identities, or a
best-match selection among them. One identity, one folder, one answer; a
run that wants another cache runs under that cache's settings.

*Rejected:* hashing the raw steps' source in place of a version number. It
would invalidate every cache on every refactor, including the ones that
change nothing; the version is bumped when behaviour changes, and the
backlog says what that discipline costs.
### D13. A relative path in the project resolves against the project INI's folder (2026-10-19)

`io.*` and `metadata.*` paths resolved against the project INI;
`output.intermediate.dir`, `plugins.r.tmp.dir`, an R step's `script`,
`correct_spectral_attenuations.in_situ.assessment_file` and
`reuse.prior_results_folder` against the working directory, so the same
project put its intermediates in different places depending on where it
was launched from. One rule now, `config.resolve_cfg_path`: a relative
path is relative to the folder of the project INI, whichever key names it;
an absolute path is taken as it is. A path that exists only relative to
the working directory is still used, with one warning per key naming the
rule, so a project written before this date keeps running.
`aqueduct/DECISIONS.md` 281.

*Rejected:* the working directory, as the five keys had it. The project
is what a user moves, copies and hands to the UI, and what it names should
move with it; the working directory is an accident of the launch. Also
rejected: refusing a path found only at the working directory -- an INI
written before the rule must still run.

### D14. The sonic temperature is derived from the speed of sound by the first raw step, with EddyPro's constant (2026-10-19)

A sonic that logs the speed of sound and no temperature (US-Jo3's CSAT3
between 2021-10-30 and 2021-11-12, `SOS@A` in m/s after D11) had no sonic
temperature: no H, no humidity correction, no ITC. EddyPro converts such a
column on read, before any processing, `Ts = sos**2 / 403.` in kelvin
(`src_common/define_all_var_set.f90:103`, in the unit-conversion pass of
`DefineAllVarSet`, called from `import_native_data.f90`). The constant is
γ·R_d of dry air, 1.4 × 287.04 = 401.9 J kg⁻¹ K⁻¹, which EddyPro rounds to
403; FluxIT takes EddyPro's number (`constants.SOS_TO_T_SONIC`) so the two
agree to the digit. The step, `derive_sonic_temperature`, is the first of
`RAW_PIPELINE` and runs in both phases, so the derived `T_SONIC@<handle>`
is what the as-measured statistics, the plausibility screen, despiking,
the QC battery, the rotation and the flux stage see, and what the
reduction's summary, ITC and w'T' spectra are built from; `SOS` is an
instrumental column (velocity, canonical m/s, a per-slot median). A sonic
that logs both keeps the logged temperature (`aqueduct/DECISIONS.md` 461);
the output's `T_SONIC_SOURCE` says `logged` or `derived_sos` per slot
(462); the method key `raw.derive_sonic_temperature = auto | none` exists
because the recipe pins every step by its key (463). `RAW_PIPELINE_VERSION`
2 and `REDUCTION_RECIPE_VERSION` 11: every store re-reduces once. Proven on
a real US-Jo3 day rewritten to log √(403·T) in place of its temperature —
the five archives that declare `sos` hold no sonic samples — and on the
logged week, unchanged to the digit
(`evidence/2026-10-19-sonic-temperature-from-sos.md`).

*Rejected:* deriving in the converter (D11's reasoning stands: the pair
describes the files). *Rejected:* γ·R_d at its physical value, 401.9 — a
0.3 % difference in T_s, and a disagreement with EddyPro on every site
that logs the speed of sound, for no gain a user asked for. *Rejected:*
deriving always and preferring the derived value where both exist — the
logged value is the sonic's own word; comparing the two is a QC test, not
this step.

### D15. A slot the max-missing gate ended is skipped, not ok, and a run with no flux exits 4 (2026-11-09)

When `raw.max_missing_percent` excludes a wind component the gate empties
the frame, the raw pipeline stops, and the slot still runs downstream and
writes its row `status = ok` with its biomet means and no flux. The run
counted that row as ok, so a run in which every slot was gated ended
"Completed successfully, 48 slot(s) ok" with exit 0. Now the gate step names its reason
(`RawStep.gate_reason`), the frame carries it, and the row carries it as
`ResultRow.no_flux_reason` (not written; the reuse cache keeps it so a
reused slot counts the same). The run's counts follow it: "ok" in the
"All done" line is a slot that computed a flux, "skipped" adds the gated
slots to those not in the store, and a new line after it, `Slots: N
computed a flux, N skipped (<reason>: n, ...), N failed (<reason>: n,
...)`, gives the reasons on every run. A run in which no slot computed a
flux and at least one was gated logs `No slot computed a flux: ...` at
error level and exits `run.EXIT_NO_FLUX = 4`. D4's exit 3 is unchanged:
every attempted slot failed and none was gated. What is computed and
written is unchanged: the gated rows keep `status = ok`, their data and
their place in the single-point storage chain. `aqueduct/DECISIONS.md`
2341-2343.

*Rejected:* writing the gated row as `status = skip` — the row would lose
its biomet means, the retry loop would re-run every gated slot, and the
storage chain would reset at it, changing the next slot's `SC_SINGLE`: a
computed number. *Rejected:* reusing exit 3 — its line and its caller's
reading say "every slot failed", which a gated run is not.

### D16. Angles are magnetic: the declination reaches only the reported wind direction (2026-11-09)

Every angle a user enters is relative to local magnetic north, not to
geographic north (Grey, 2026-11-09). FluxIT works in that frame: a slot's
direction is the sonic's own plus the anemometer's effective north offset
(`north_offset` and the model's `north_offset_adj`), kept as
`res.tu["WD_MAG"]` by `compute_wind_direction`. `[Site] magnetic_offset`,
the declination, is added once, to the reported `WD = WD_MAG +
magnetic_offset`: the angle that places a slot on a map, which is what a
footprint or a geo-location needs. Nothing else adds it. The axis rotation
never used it. The raw wind-direction filter compares
`raw.filter_wind_direction.ranges` with each record's magnetic direction, and
its log line says "deg magnetic". From 2026-09-12 until then the declination
reached the filter too, so on a site that declared one the filter compared
two angles taken in different frames. The output carries `WD_MAG` beside
`WD`, and `clean_fluxes` compares its `--invalid-sector`s with that column (a
table without it, older FluxIT output or a third-party file, falls back to
`WD` with a warning). in_situ's Horst & Lenschow (2009) term projects the
analyser's `offset_north` / `offset_east` on `WD_MAG` (on `WD` less the
declination where a custom raw step wrote only `WD`). With a declination of
0 nothing changes to the bit: `WD` keeps its own expression, and `WD_MAG`
equals it; the new column is the only difference in the output.
`RAW_PIPELINE_VERSION` 3: the statistics reuse cache holds `res.tu` and the
filtered statistics, so every cache is recomputed once. The reduction is
unchanged: its recipe runs no wind-direction filter, and its summary's
`wind_direction` is still the reported `WD`, so stores do not re-reduce.
The planar fit's sectors are the one place the user picks the north
(fluxit-060, then fluxit-078 on Grey's word: "they could genuinely be both.
Default to magnetic"): `raw.correct_anemometer_tilt.planar_fit.sector_frame
= magnetic | geographic`, default `magnetic`, because a site's sector
offset and edges may come from a compass or from a map. Under `magnetic`
`fluxit assess planar-fit` places each slot by the summary's `WD` less the
declination in force at the slot (`planar_fit_io.magnetic_directions`, from
the store's metadata timeline), and the tilt step by `WD_MAG`; under
`geographic` both place it by `WD` (`planar_fit_io.sector_directions`,
`correct_anemometer_tilt._sector_direction`). The assessment records
`config.sector_frame`; one without it, written before 2026-11-09, binned by
`WD` and reads as `geographic`. An assessment in another frame than the
project's is refitted by `run` and `process` when it is the store's own
(its recorded settings differ) and refused by the tilt step otherwise, as a
mismatched intercept is, unless no period has more than one sector.
`RAW_PIPELINE_VERSION` 4: the reuse cache's identity does not see the
assessment. `aqueduct/DECISIONS.md` 2981-2982, 3001-3003, 3701-3703.

*Rejected:* keeping EddyPro's line, the declination in the reported
direction and in the sector filter — the user enters the sectors against the
same magnetic north as the north offset, so the filter then moved every
sector by the declination. *Rejected:* turning the user's angles into
geographic ones (each range plus the declination) and comparing with `WD` —
the same numbers, but the declination then reaches every consumer, and the
log would show sectors the user never typed. *Rejected:* a frame key per
setting (`ranges_frame = magnetic | geographic`) — surface nobody asked for;
a site whose angles are all geographic declares a declination of 0. The
planar fit's `sector_frame` is the one such key, because Grey asked for it
there (fluxit-078). *Rejected* for that key: applying an assessment in
another frame than the project's with a warning, as fluxit-060 did for an
old file — its planes were fitted on other slots, and the w-offset mismatch
is refused for the same reason; and turning an old assessment's spans into
the project's frame — the edges move with the declination, which varies
through the record, so no single shift is right.
*Rejected* for the planar fit: a magnetic-direction column in the reduction
summary — the same direction, but `REDUCTION_RECIPE_VERSION` would have to
change and every store re-reduce once for one subtraction the assessment can
do from the timeline it already reads.

**Angles a file gives against true north** (fluxit-234, 2026-11-23). A
Campbell station configuration's `sonic_azimuth` A is a bearing from true
north (EasyFlux DL manual, Table 4-1; CSI to Grey), so the sonic's north
offset against magnetic north is `A - D + 180 - north_offset_adj`, D the
declination in force, and the analysers' separations turn by the same
magnetic bearing. The table is read when the station is imported, and D may
be declared after it, or change in the metadata timeline. So the mapping
keeps the true values (`north_offset = A + 180 - north_offset_adj`, the
separations turned by the true bearing of +x) and marks their instrument
block `angle_frame = geographic`; `metadata.build_md_struct`, which every
slot's metadata passes through, turns such a block to magnetic north by the
slot's own D (`resolve_angle_frames`: `north_offset - D`, the separation
vector rotated by -D) and marks it `magnetic`. Every reader downstream sees
magnetic angles, as before. With D 0 or undeclared nothing is touched. The
reduction recipe does not change: the key is part of the resolved metadata,
so a store re-reduces when the key or D first appears. `aqueduct/DECISIONS.md`
12541.

*Rejected:* turning A by D when the table is mapped — right only for the D
known at import, and silently wrong once the declination is declared
afterwards, which is the usual order. *Rejected:* a new key holding A itself
and the separations in the sonic's frame, resolved at run time — the analyser
would need the sonic's bearing to resolve, and a UI's forms, which fill
`north_offset` and the separations today, would have nothing to fill until
rewritten. *Rejected:* declaring D 0 for such a site, as for one whose angles
are all geographic — its sectors and the wind-direction filter are still
entered against magnetic north.

### D17. The anemometer's coordinate adjustment always runs (2026-11-09)

`adjust_anemometer_coordinates` turns a polar or transducer-axis record into
u, v, w, subtracts the user's offsets, and applies the model's convention
(Gill axis-mode uv rotation, the left-handed Gill R2 inverted in u and
turned for every wref, METEK V negation, the CSAT3 -180 and uSonic-3
+90 north offsets), publishing `north_offset_effective`. These are facts
about the instrument, not processing choices (Grey, 2026-11-09). The
reduction recipe always pinned the step on; processing ran it only when the
project set `raw.adjust_anemometer_coordinates`, so a polar sonic yielded no
wind components, a CSAT3 or uSonic-3 had its direction off by 180 or 90
degrees and V mirrored, and the planar fit applied planes fitted on adjusted
data to slots placed by unadjusted directions. Processing now runs the step
whatever the key says; a project that sets it false gets one warning per run
(`warn_if_switched_off`, from `run.main`). The recipe is unchanged, so stores
do not re-reduce. `RAW_PIPELINE_VERSION` 6: a cache written under the key
false holds unadjusted statistics under unchanged keys. `WBOOST_APPLIED`,
which only mirrored the key, is 0 on every row: FluxIT applies no w-boost.
`aqueduct/DECISIONS.md` 3121-3123.

*Rejected:* dropping the key from the config types so a project setting it
fails — every existing project and the e2e configs write it; a warning says
the same without breaking them. *Rejected:* dropping `WBOOST_APPLIED` — it
changes the output schema EddyPro readers expect.

### D18. A slot the raw filters empty of wind names the filter that removed the most (2026-11-09)

The raw filters (diagnostics, wind direction, plausibility, despiking) set
what they exclude to NaN and keep the frame's length, so a slot they empty
of wind ends at the max-missing gate under the gate's own reason, which
does not say which filter did it, or, with `raw.max_missing_percent` at 100,
runs on and is written "ok" with no flux and no reason at all (fluxit-062:
the wind-direction filter emptied 30 of ghg-week's first 48 slots and took
most of 10 more). `_run_raw_pipeline` now keeps a tally
(`steps/raw/pipeline.py`, `WindLoss`) that reads the frame after each step
before the gate and counts the records whose wind — U, V and W of the
active anemometer, all three finite — that step and its hooks took away,
plus the records with no wind in the file (`the raw data`). Its reason:

- a wind component left with no value after the filters, gate or no gate:
  `wind removed by raw.filter_wind_direction (100.0% of records)` (or
  `wind missing in the raw data (…)`);
- the gate ended a slot the filters left some wind in:
  `wind component excluded by raw.max_missing_percent; most removed by
  raw.filter_physical_thresholds (66.7% of records)`;
- the gate fired and no step removed a record: the gate's reason, as D15.

The share is the named source's records over the slot's. The row carries
the full reason (`ResultRow.no_flux_reason`, in the reuse cache); the
`Slots:` line counts it without the share (`no_flux_reason_key`), so the
slots one filter emptied are one count, and each emptied slot logs one
INFO line with its reason. Several anemometers: the slot is no-flux only
when every one lost its wind. Nothing computed or written changes; the gate
still decides whether the pipeline stops. `RAW_PIPELINE_VERSION` 7: a cache
entry from before holds the bare gate reason, or none. `aqueduct/DECISIONS.md`
3341-3345.

*Rejected:* reading each filter's own count (`nrex.wd_filter`, the despiking
counts) — not every filter keeps one, and they count records of all
columns, not the wind. *Rejected:* the share inside the summary's count key —
every slot would be a reason of its own.

### D19. A slot is computed when it has a flux; the row says why it has none (2026-11-10)

D15 and D18 count a slot as no-flux only when the raw phase took its wind.
A slot can keep its wind and still end with every flux NaN: on ghg-week's
first day (sector 0-180) the wind-direction filter took 30.0 % of slot
20241009_0630's records and the sonic temperature lost a few more (30.1 %),
so the max-missing gate excluded the temperature and kept the wind; with no
air temperature there is no air density and no flux, yet the slot was
counted "computed a flux". After the downstream, `run._slot_has_flux` now
asks whether any anemometer's final H, gas flux (FC, FH2O, F<gas>; LE is
FH2O's) or TAU is finite; a slot with none and no raw reason gets one, in
this order:

- `wind covariances missing` — no finite covariance with w;
- `air temperature missing` — no TA, so no air density; where the raw phase
  saw the sonic temperature go, its tally says how instead (the D18 tally on
  `T_SONIC`): `sonic temperature excluded by raw.max_missing_percent; most
  removed by raw.filter_wind_direction (30.0% of records)` or `sonic
  temperature removed by raw.<filter> (…)`;
- `no flux finite after the flux computation` — everything else.

It is counted as skipped under that reason, logged on the per-slot INFO
line, and — for every reason, D15's and D18's too — written to the row:
`NO_FLUX_REASON`, a text column appended last to the schema, empty where the
slot has a flux, and dropped like any column no slot fills. A slot the gate
ended also records its gases' time-lag decision as `not_run`
(`<GAS>_TLAG_DECISION`; nothing under `compensate_timelag = none`). No
computed number changes. `RAW_PIPELINE_VERSION` 8: the reuse cache keeps
the sonic-temperature tally (`temperature_lost`) and the `not_run`
decisions. A run whose slots never had a flux (a wind-only file, say) now
counts them skipped and exits 4, as D15 says. `aqueduct/DECISIONS.md`
3441-3446.

*Rejected:* testing the written columns FC, LE, H, TAU by name — the gas set
is the species registry's. *Rejected:* one generic reason — the 0630 slot
would not say that the sector filter and the gate took its temperature.
*Rejected:* `NO_FLUX_REASON` as a base column — the base columns are the
suite's native contract.

### D20. The summary's n_valid counts measured samples, before the gap interpolation (2026-11-10)

The reduction has no max-missing gate and interpolates every gap of the
science columns (linear, no gap limit, both directions), so the frame it
summarises is full whatever was measured, and `n_valid_<col>` — its finite
count — read 100 % for a slot with 17 % of its CH4 (csi-week, 2023-05-03
15:00 UTC: 18,000 → 3,039). `_run_reduction_pipeline` now counts each
numeric column's finite samples just before the first anemometer's
`interpolate_gaps` (`onboard_products.finite_counts`) and leaves them on
the frame's `attrs`; `compute_slot_summary(measured_counts=…)` reports them
as `n_valid`. They are the samples measured and kept by the screening
(diagnostics, thresholds, despiking). The count comes before the time-lag
shift too, so a complete gas now reads `n_total` where it read `n_total`
less the lag's roll-off.

The moments (mean, std, median, skew, kurt) stay those of the interpolated
series. That is the series the covariances, `var_`, `qc_hf5_`, the spectra
and the QC tests come from. Nothing in `assess` or `process` reads the
moments: the plausibility notes read `mean_`, the viewers read `mean_` and
`std_W`. There is one exception. Below two measured samples the moments are
NaN, as they already were below two values: `limit_direction="both"`
stretches a single sample over the slot, and a std of 0 from it is not a
measurement. `REDUCTION_RECIPE_VERSION` 13: every store re-reduces once. On
csi-week's 143 slots only `n_valid_*` changed, and the process output is
identical. `aqueduct/DECISIONS.md` 3661-3663.

*Rejected:* carrying the measured mask through the time-lag shift for an
exact in-window count. That needs the applied lag in samples, and it
differs by at most the lag (6 of 18,000 samples on csi-week). *Rejected:*
a separate `n_measured` beside `n_valid`. The view would then have two
counts to choose between, and the one it reads would stay wrong.
*Rejected:* moments over the measured samples only. `mean_`/`std_` would
then disagree with `var_`, `cov_w_` and the spectra of the same slot.

### D21. A slot is classed by one RH (2026-11-10)

`onboard_products.classing_rh` gives a slot's classing RH: biomet RH where
thermodynamics uses it (`biomet.use_for_td.RH`, the variable
thermodynamics resolves, 0 < RH < 150), else `rh_from_means` of the slot's
H2O mean (an open path's molar density converted at the humidity-corrected
sonic temperature) and sonic mean at thermodynamics' own pressure
(`thermodynamics.slot_pressure`, since 2026-11-11: a plausible biomet PA
where thermodynamics takes it, else a plausible EC PA, else the pressure at
the run's elevation by `barometric_pressure_formula`, else 101325 Pa; it was
the EC PA, else Campbell & Norman's pressure, while thermodynamics took the
biomet PA first and fell back by the project's formula, ISA by default).
The reduction cannot see the biomet PA or the project's formula while it
reduces one slot, so it redoes `rh` from the kept slot means after the merge
(recipe 21; `aqueduct/DECISIONS.md` 4521-4523). Each mean is the slot's
own, over its finite samples, as the slot statistics are. The reduction
stores it as `rh` (`_add_rh` the EC half, the biomet overlay the other),
which the H2O spectral and time-lag assessments class on; the time lag's
`optimized` method picks its RH class by it (`_slot_rh`); and in_situ
looks a sorbing gas's fc(RH) up at it (`spectral_corrections.
_resolve_slot_rh`, from the slot statistics and the slot's biomet means).
The correction looked fc up at thermodynamics' RH, evaluated at TA, a
probe's where the site has one: 1 K is about 6 % of RH, so a slot assessed
at the corrected sonic's RH was corrected in another class. Thermodynamics'
RH (`RH_USED`) is unchanged. A raw-file RH column is not read: it may be a
cell's, not the air's (Grey, 10 Nov). EddyPro classes and corrects with
one RH. `REDUCTION_RECIPE_VERSION` 15. `aqueduct/DECISIONS.md` 3961-3980.

Since task 101 (2026-11-11) the EC half is also taken at thermodynamics'
air temperature, `thermodynamics.slot_air_temperature`: the biomet TA
where thermodynamics takes it, else the EC system's (`TA`, `T_AIR`,
`AIR_TEMPERATURE`, the sonic's instrument's first), each kept or sent to
the sonic by its day's verdict (task 086) or, without one, by the slot
check against the corrected sonic; else the corrected sonic as above. At a
measured TA the RH is `x P / es(TA)`, `x` the H2O mole fraction (a molar
density's at TA), as thermodynamics forms it, so where a slot has no
biomet RH it is classed and corrected at the RH thermodynamics computes.
The sonic alone read BE-Dor's `rh_ec` 26 points (median) under its biomet
RH: the corrected sonic there runs 5.7 K above the biomet TA thermodynamics
takes. The reduction keeps the EC TA it took (`rh_ec_ta`, `rh_ec_ta_col`)
and, after the merge, redoes the EC half with the `bm_` echo's TA and PA
and the air temperatures' day verdicts, writing it to `rh_ec` too.
`REDUCTION_RECIPE_VERSION` 23. `aqueduct/DECISIONS.md` 4761-4780.

Since task 105 the sonic path is thermodynamics' too. `thermodynamics.
ec_humidity` forms a slot's `e` and air temperature from the H2O mean as
the driver does where no biomet RH is used, in the driver's order of
operations: at a measured TA, `e = x P` at TA; at the sonic, `e = x P`
with an open path's `x = MD R T / P` (at the sonic as it is until task 107,
below), and `T = T_s / (1 + 0.51 q)` with the specific humidity `q = rho_w /
(rho_d + rho_w)`. The
classing RH had taken the mass mixing ratio `r Mw/Md` for `q` (0.02 K warm
at 20 mmol/mol, about 0.1 RH point) and an open path's `e` at a fixed point
of the corrected sonic (0.3-0.6 % of RH higher), and `exp` where the driver
takes `2.718281828` to the power (`thermodynamics.saturation_vapour_pressure`,
which the driver calls). Each user now equals `td["RH"]` to rounding
(`tests/test_one_humidity.py`). `REDUCTION_RECIPE_VERSION` 24.
`aqueduct/DECISIONS.md` 4881-4900.

Since task 107 an open path's vapour pressure is formed at thermodynamics'
air temperature wherever that is the sonic, not at the sonic as it is. A
molar density relates to a partial pressure through the temperature of the
air in the path, `e = MD R T`; the uncorrected sonic is a virtual-like
temperature, 1-2 K above the air from humidity alone, so `e` ran high by
`0.51 q` (0.2-0.3 % in the bench's typical air, 0.75 % in csi-week's
foggy night; aqueduct `reports/fluxit-107-*/RESULT.md`) and with it RH, `q`, the sonic correction and the dry-air density, and the
H2O mole fraction the output gives (`MD R T / P` at the corrected `T`) did
not equal `e / P`. Where the air temperature is the sonic corrected from
that same `e`, the two are solved together by fixed-point iteration from `T =
T_s` (`plausibility.open_path_mole_fraction`, eight steps; each shrinks the
error by `0.51 T dq/dT`, under 0.02 in any air, so the result is at the
fixed point to the last bit) -- the definition the TA checks
(`humidity_corrected_sonic`) already had. At a TA probe or a biomet TA `e`
was and is `MD R TA`. `ec_humidity` and the driver share the solve, so the
classing RH and the day test follow (`tests/test_open_path_vapour_pressure.py`).
`REDUCTION_RECIPE_VERSION` 25. `aqueduct/DECISIONS.md` 4981-5000.
*Rejected:* closing the form (the condition is a quadratic in `T`): exact,
but a second definition beside the TA checks' iteration, which already sat
at the fixed point.

`rh_ec_ta_col` names the probe the reduction saw, kept or not; the summary
also carries `rh_ec_ta_source`, the air temperature the EC half actually
took, in thermodynamics' `TA_USED_SOURCE` words (`biomet`, `ec`, `sonic`,
`sonic:ec_implausible`, `sonic:ec_day_<verdict>`, ...; empty where there is
no RH). The post-merge pass rewrites it with `rh_ec`
(`onboard_products.ec_classing_rh_sourced`). `REDUCTION_RECIPE_VERSION` 26.
*Rejected:* blanking `rh_ec_ta_col` where the probe was not taken: it would
hide which probe the reduction judged, which the day verdicts key on.

Since task 110 each of the EC half's means (`rh_ec_h2o`, `rh_ec_ts`,
`rh_ec_pa`, `rh_ec_ta`) is the mean of the samples measured and kept, taken
where `n_valid` is counted, before the reduction's gap interpolation
(`onboard_products.measured_means`, D20), not the filled series' mean.
`raw.interpolate_gaps` defaults to `linear` since fluxit-209 (the EddyPro
converter writes `none`); under `none`, `process`'s slot statistics -- from
which `RH_USED` and the time lag's and in_situ's classing RH are formed --
average those same samples. On sj-0707 the plausibility screen left a
2,810-sample H2O gap; filled linearly, it put the reduction's H2O mean
15.6 % low and `rh_ec` 8.5 points under `RH_USED`. The `mean_` columns stay
the filled series' (D20). `REDUCTION_RECIPE_VERSION` 27.

What still separates `rh_ec` from `RH_USED` is the screening, and that is
by design: the reduction screens by the recipe (D3: vickers97 despiking and
the default bounds since fluxit-196, mauder13 and narrower sonic bounds
until then; its covmax lag), `process` by the project. Where the two
screen a slot alike, the two RHs agree to rounding; where they do not, the
RHs differ. Under recipes 27-42, on csi-week's fog night (an open path, the sonic as air
temperature) mauder13 removes 15 % of the H2O samples (2,699 of 17,820,
averaging about 1.4 mol m-3) that the default vickers97 keeps (it removes
3). The H2O term is 99.6 % of the gap over that run's 28 slots with more than
0.01 point. The fill had offset part of it, so on the bench the largest gap
grows with this change where the despikers disagree (csi-week-sonic 18.6 to
29.8 points, ea4 4.1 to 7.1) and closes where they agree (sj-0707 8.5 to
0.13); no output moved (aqueduct `reports/fluxit-110-*`). *Rejected:* running
the project's screening (its diagnostics, bounds and despiker) a second time
in the reduction for the classing means: the means would be exact, but every
`[raw]` edit would enter every slot's fingerprint and re-reduce the store,
which is what D3 exists to prevent. *Rejected:* the means before the
recipe's despiker. They come closer to vickers97's few removals but move
further from a project that despikes with mauder13, and they are not the
samples the summary counts as `n_valid`. `aqueduct/DECISIONS.md` 5061-5063.

Since fluxit-120 the reduction takes biomet by a fixed rule of its recipe,
not by the project's choices: "where thermodynamics uses it" above is, in
the reduction, wherever the store holds a biomet TA, PA or RH (the
variable named so, else the first finite `<VAR>_*`) that passes the light
cleaning -- its physical bounds, the day tests (D22) at their default
thresholds and, for RH, the slot screen `plausibility.biomet_rh_screen` --
else the EC estimate. The summary records the RH's source per slot
(`rh_source`, `rh_biomet_rejected`, `rh_ec_pa_source`). `biomet.enabled`,
`use_for_td(.*)`, `[biomet.thermodynamics]` and `rh_day_check` /
`rh_day_*` are `process` choices only: changing one neither changes the
classing RH the assessments are fitted to nor re-reduces the store, and
`process` follows them, so its RH can differ from the summary's `rh` where
a project turns biomet off or tunes the thresholds.
`REDUCTION_RECIPE_VERSION` 32. *Rejected:* the project's `[biomet]`
choices in the reduction, as before: an assessment belongs to the store's
reduction, and two pipelines of one station would class the same slot by
two RHs, each change re-reducing the store.

*Rejected:* the raw-file RH column first, as the reduction had it: it sorted
the assessment only, never the time lag or the correction. *Rejected:*
the means over the samples where H2O, sonic and pressure are all finite, as
the reduction had them: a pressure outage then dropped the H2O and sonic
samples beside it and an all-NaN pressure left the slot unclassed, where
the statistics the process phase works from average each on its own.
*Rejected:* the correction reading the summary's stored `rh` for the slot:
exact, but a second read of the store per slot, and no number at all for
a slot the reduction did not reach.

### D22. A biomet RH is judged per local day against the analyser (2026-11-10)

`plausibility.rh_day_table` judges every biomet RH (`bm_RH`, `bm_RH_*`) per
local standard-time day (D21's day, task 086's) against the EC analyser's
humidity, and only where the analyser is physical (RH_a <= 105 % in 90 % of
its slots) over 12 hours of slots with both: **flat** (the biomet range
under 1 point while RH_a's is over 15 at a median under 90 %) or **far**
(the median e_b / e_a outside 0.5-2; an RH given as a fraction gives 0.01).
Both humidities are taken at the air temperature thermodynamics takes,
`thermodynamics.slot_air_temperature` on the summary's `bm_` echo and
`mean_` air temperatures with the air temperatures' day verdicts (task 105;
it had kept its own choice, the first biomet TA within 200-340 K whatever
`biomet.use_for_td` or the TA's day said), and the analyser's `e` is
thermodynamics' (`thermodynamics.ec_humidity`, D21). A failed
day's biomet RH is missing for thermodynamics and for the classing RH (D21)
in every slot of it; the `bm_` echo and the biomet output columns keep it.
`process` passes each slot its failures (`_slot_air_checks["rh"]`, only on a
failed day, so other slots' reuse fingerprints are unchanged); the
reduction keeps the EC half as `rh_ec` and redoes `rh` over the whole
summary after the merge, since a partial reduction cannot see a whole day.
`REDUCTION_RECIPE_VERSION` 18. `aqueduct/DECISIONS.md` 4241-4260.

The same pass applies the barometer's run verdict (task 088) to the
classing RH (task 092): where the whole run keeps a barometer against the
declared elevation, `rh` is redone from the EC half's slot means, which the
summary keeps beside it (`rh_ec_h2o`, `rh_ec_form`, `rh_ec_ts`,
`rh_ec_pa`), with the pressure judged and filled at the elevation the
barometer implies, as thermodynamics now fills a slot without a reading;
the biomet RH's day test takes the analyser's pressure the same way --
since task 101 by thermodynamics' own function, `thermodynamics.
slot_pressure`, on the summary's `bm_` echo and `mean_` pressures, where it
had kept a copy of the chain that took the first `bm_PA*` whatever
`biomet.use_for_td` said and the first PA column rather than the sonic's own.
`rh_ec` keeps the per-slot value. `REDUCTION_RECIPE_VERSION` 19.
`aqueduct/DECISIONS.md` 4401-4420.

*Rejected:* redoing the EC half from the summary's `mean_` columns, which
needs no new column: with two sonics or two H2O columns the summary does
not say which the reduction took, and a `mean_` is formed from two samples
where the classing RH asks for more than ten.

*Rejected:* a "stuck high" test (a share of RH_b >= 97 % while RH_a < 80 %):
on a humid day a sensor stuck at saturation is indistinguishable from the
real tail, and csi-week's fog day has that signature with the open-path
analyser at fault. *Rejected:* judging in the reduction worker per slot: it
sees one slot, not its day. *Rejected:* both humidities at the corrected
sonic temperature (the first cut): BE-Bra's sonic reads 5-13 K above its
air temperature, and 7 working days of 2023 read e_b / e_a 2.0-2.3.

### D23. Assessments belong to the station: several named ones per averaging period (2026-11-14, fluxit-124)

An assessment comes before any pipeline (Grey, 14 Nov: "one should be able to
generate an assessment independent from whether it's used in any pipeline").
It depends on a pipeline only through the averaging period, since it is made
on the reduction over one period (D25). So the store keeps assessments per
period and per name the user gives, several per station:

```
<store>/ec/assessment/<slot seconds>/<name key>/
    assessment.json              the record: name, period, and per kind
                                 file, made (UTC), settings, reduction
    spectral_assessment.json     + ensemble_spectra.parquet
    planar_fit_assessment.json
    timelag_assessment.json
    changes_assessment.json
```

The key is the name made one safe path component (`store.assessment_key`:
every character outside `[A-Za-z0-9._-]` becomes `_`, leading dots are
dropped, an empty name is `default`); the name as given is in the record, and
a second name that makes the same key is refused in words. Each kind's record
holds the flat `section.key` settings it was made with (what refits it), the
reduction signature it read (what says whether it is current: the store's
reduction for the period has the same signature) and when it was made. The
fit files are what they were (each also records its reduction, D2).

`fluxit assess <type>` writes the kind at the project's period under `--name`,
else the name the project gives that kind, else `default`, and records the
project INI's settings less `[io]`, `[output]`, `[plugins]`, `[runtime]`,
`[project]` and `[reuse]`. `fluxit.assess_api` makes them with no pipeline at
all: `load(store, slot_seconds=1800)` (an assessment starts at 30 minutes),
the fits, `save(loaded, name, kind, fit)`, and `list(store)`,
`load_saved(store, seconds, name, kind)`, `rename` and `delete` (the user's
action; a run never deletes one). The `Store` accessors are
`assessment_period_dir(seconds)`, `named_assessment_dir(seconds, name)`,
`assessment_file(seconds, name, kind)` and `spectral_assessment_path`,
`planar_fit_path_for`, `timelag_path_for`, `changes_path_for` taking
`(seconds, name="default")`; `store.assessment_path_of(cfg, store, kind)` is
the one a project reads. The layout before (`ec/assessment/<project key>/`,
fluxit-111/116) is not read and not deleted, with no back compatibility.

A pipeline names the assessment it uses, per kind, at its own period:
`flux_computation.correct_spectral_attenuations.in_situ.assessment`,
`raw.correct_anemometer_tilt.planar_fit.assessment`,
`raw.compensate_timelag.optimized.assessment` (`store.ASSESSMENT_NAME_KEYS`).
`run` reads that one (`run._use_named_assessment`): missing, it stops before
any slot and says which names the store holds and how to make it. Its
settings are its own, so the pipeline's are not compared. An explicit
`assessment_file`/`assessment_path` wins over both. *Since D33 (fluxit-170)
nothing writes over a saved assessment:* a stale named one is used as it is,
a pipeline that names none uses `default` when it serves its settings and
otherwise fits its own under a new name, and `fluxit assess` needs a name.

The changes assessment is a kind of a named assessment too: it is made with
settings (the planar fit's bounds and `period_breaks`, the time lag's,
`changes.*`) and on the period's slots, exactly like the other three, and its
proposals are for the planar fit and time lag beside it.

*Rejected (fluxit-111/116, reversed here):* one of each per pipeline, in
`ec/assessment/<project key>/`. It tied an assessment to a pipeline that need
not exist yet, and two pipelines wanting the same fit made it twice.

*Rejected:* one of each per period with no name. Two pipelines at one period
with different selection settings overwrote each other's in turn (the reason
fluxit-111 moved them per pipeline); names keep them apart without tying them
to a pipeline.

*Rejected:* the changes assessment one per period, unnamed. It is made with
settings, so it would have the same overwrite problem.

### D24. The assessments in process: load once, fit per knob (2026-11-14, fluxit-112)

A UI's assessments page refits while the user turns a knob, so
`fluxit.assess_api` keeps a store's reduction in memory and fits from it:
`load(store, slot_seconds)` reads the reduction of that averaging period (D25):
the summary, the spectra (joined per slot once, as dicts),
the slot-mean winds and the metadata timeline; `spectral(loaded, settings)`
and `planar_fit(loaded, settings)` take the project's flat `section.key`
settings and return the fit with every array the page draws; `save(loaded,
name, kind, result)` keeps the fit as the station's named assessment (D23). The
fits go through the CLI's own builders (`run._build_sa_config`,
`build_planar_fit_config`, `run._record_column_map`) and pure functions, and
`tests/test_assess_api.py` asserts that `save` writes the CLI's file for the
same settings. Two hooks were added to the pure spectral functions, neither of
which changes a number: `merged_rows` (the joined rows made once, used instead
of a merge and `iterrows` per gas) and `slot_verdicts` (each slot's reason or
class, so the page can say which half-hours were left out and why);
`planar_fit_assessment.plane_fit_kept` returns the slots a sector's robust fit
kept. Measured on a 3-week (1006 slots) and a 2-month (2841 slots) store: `load`
0.3-0.4 s, `spectral` 0.07-0.3 s, `planar_fit` under 0.1 s after the first call
(0.7 s, which fills the per-store caches: wind directions in the sector frame,
the sonic's splits, the UTC offset).

The plotted arrays are views of the fit, not new science: the measured ratio is
the class ensemble's gas over Fn times its reference, the model the fitted
transfer function on that axis (with the psa_a21 noise term where fitted); the
cospectra are the kept slots' stored cospectra over their FFT covariance with
Kaimal's model at their median U and z/L; the per-slot factor is Fratini et
al. (2012)'s direct factor on the slot's stored binned w'T' cospectrum, without
the sonic's transfer function deconvolved and without `process`'s full-resolution
cospectrum, so it approximates, and does not replace, the factor a run applies.

*Rejected:* calling `fluxit assess` per knob change. It rereads the reduction
each time; even the CLI's fit on 2 months (0.34 s) is fast, but the read, the
metadata timeline and the column map are not per-knob work.

*Rejected:* a `period` that the CLI also reads. The page's `period.start` /
`period.end` (local standard dates, both days included) only narrow the API's
fit; a run fits the whole store. A saved fit made over a period is the
period's.

**One half-hour, and a display lag (2026-11-17, fluxit-138).**
`half_hour_spectrum(loaded, settings, t, gas, *, lag=None, full_resolution=False)`
gives one half-hour the fit keeps for `gas` (one of `factors["t"]`) as the page
draws a class: `f`, `gas_spectrum` and `reference` (the normalised spectra its
ensemble took, kept on the fit as `SpectralFit.slot_spectra`), `ratio` (as the
class's, with the class's Fn and noise treatment), the class's `model`, `fc`,
`fn`, `status` and label, the half-hour's `cospectra` and `ogives`, its `factor`,
`rh`, `u`, `zL`; with `full_resolution` also the gas's full-resolution spectrum
`peaks` gives for the strongest peak. Any other `t` raises a `ValueError` naming
the nearest kept one. It reuses the last `spectral` fit made with the same
settings. `spectral(loaded, settings, *, lag=None)` rotates the drawn w'gas'
cospectra and ogives (overall and per class) to the gas moved `lag` seconds
earlier, from the stored `Co`/`Q` (`xspectra.relag_cospectrum`, the Viz
spectral view's `shift_seconds`): one number for every gas or a mapping by gas;
each half-hour stays over its stored FFT covariance, so a relagged ogive need
not end at 1, and a bin with no centre frequency cannot be rotated and is NaN.
`cospectra["lag"]` and `["lag_missing"]` (half-hours without a quadrature) say
what was drawn. The fit, the class ensembles, the class curves and the factors
never read it, and a call that differs from the last only by `lag` reuses the
last fit's assessment instead of refitting (`tests/test_assess_api_half_hour.py`).

*Rejected:* the lag as a settings key, as the period is. The settings are saved
with the fit (`assessment.json`), and a display rotation is not part of the
assessment. *Rejected:* rotating the classes' ensemble spectra too (in
cospectra mode they are cospectra): they are what the fit took, and the page's
ratio must stay the fitted one.

**The model cospectrum and the transfer functions of a half-hour (2026-11-22, fluxit-221).**
`model_cospectra(loaded, settings, t, flux)` gives, for any half-hour of the
reduction and one flux (`model_fluxes(loaded)`: `H`, `TAU`, then each gas by
its species in lower case, `co2@B` where two analysers measure one species),
what Moncrieff et al. (1997)'s analytic correction integrates
(`fluxit/model_cospectra.py`, `curves`): on the correction's own frequency
grid (`_resolve_freq_grid`, the `moncrieff97.grid_*` keys) the Kaimal `model`
cospectrum (f·Co(f)/cov, momentum's for TAU) of the half-hour's z, d, U and
z/L; the `transfer_functions` the correction multiplies for that flux, by name
and in its order (sonic and analyser response and line averaging, horizontal
and vertical separation, the tube for a closed path; for H and TAU the sonic's
two squared, since w and its partner each carry them); their product
`low_pass` and `factor_low_pass`, which `_moncrieff97_factor` (or the
anemometric chain) gives; the block-averaging or detrending `high_pass`, its
`factor_high_pass` (`_compute_highpass_correction`) and whether the correction
applies it (`low_frequency = analytic`); `product`, `attenuated` and `factor`
(low-pass times high-pass where applied); the `inputs` (z, d, z−d, U, z/L, T,
P, the diffusivity, the detrending, the grid and the instruments' figures);
the project's `method` for the flux with a `method_note` when it is not
moncrieff97; and `missing` and `refusal`, which name an input a half-hour lacks
(z, U, z/L, a gas's T, a species or its constants) instead of raising. The
curves are made by the correction's own functions in its order, so the factor
integrated from them by the correction's rules is the step's to the bit
(`tests/test_model_cospectra.py`, against `correct_spectral_attenuations_driver`
on the same inputs). U and z/L are the reduction's (`wind_speed`, `stability`),
T and P its slot means of the sonic temperature and the pressure, z, d and the
instruments the metadata at the half-hour; nothing in the pipeline calls it.

*Rejected:* a run's own U, z/L, T and P (`slot_trace.trace_slot`, about a
second a half-hour, a project and the raw phase): the page draws before any
run, and the reduction's inputs differ from a run's only by its processing.
*Rejected:* refactoring `_moncrieff97_factor` to return its curves: a change to
the correction, out of scope; the test that integrates the curves holds the two
together instead.

`model_cospectra_set(loaded, settings, flux)` gives the same for a few
half-hours that span the record's conditions, for the page to draw together
(`MODEL_SET_RULE`, D11302): among the half-hours with a wind speed and a
stability (and, for a gas, a sonic temperature) inside the page's period, three
classes of z/L — unstable below −0.1, near-neutral from −0.1 to below 0.1,
stable from 0.1 — and in each the half-hours at the 10th, 50th and 90th
percentile of the class's wind speed by nearest rank: up to nine. It returns
`flux`, `rule`, `classes` (class → half-hours in it), `considered` and
`members`, each `model_cospectra`'s dict with `class` and `why` (class, z/L,
wind speed, its rank). *Rejected:* the extremes of wind speed (often the odd
half-hours); more classes (more boundaries to defend for a display).

**The wind-direction step's sectors (2026-11-17, fluxit-139).**
`wind_sectors(store_dir, slot_seconds=1800) -> WindSectors` reads the
reduction's summary (`wind_direction`, `wind_speed` and `std_W@<sonic>` of the
first sonic, the one the reduction summarises) and returns, for twelve 30°
sectors from north: `edges` (13 values), `n` (half-hours with a direction),
`speed` and `sigma_w` (each a `SectorStatistic`: `counts`, `minimum`,
`medians`, the quartiles `q1`, `q3` of the sector medians, the fences
`low_fence` = Q1 − 1.5 IQR and `high_fence` = Q3 + 1.5 IQR, and the booleans
`low`, `high`), `reasons` per sector (`sigma_w_high`, `sigma_w_low`,
`speed_low`; `SECTOR_REASONS` gives their words) and `suggested`, a list of
`(start, end, why)` with adjacent sectors joined, across north too (`end <
start` then, e.g. `(330.0, 30.0, "σw high")`). `sector_statistics(direction,
speed, sigma_w, n_sectors=12)` does the same from per-half-hour arrays, over
`n_sectors` equal sectors from north (fluxit-146: any count of at least one,
36 for finer wedges, one that does not divide 360 too; `edges` then holds
`n_sectors + 1` values and sector `i` is `[edges[i], edges[i + 1])`); the
default gives the twelve sectors' result unchanged. The rule is the one
a UI computed itself until now: a sector whose
median σw lies outside the fences, either side, or whose median wind speed lies
below the low fence; a sector has a median only with at least max(3, ⌈median
of the occupied sectors' counts / 10⌉) half-hours, counted per statistic, and
the fences need three sectors with a median. Advisory: it suggests what the
user may type into `raw.filter_wind_direction.ranges` and reaches no run
(`tests/test_assess_api_wind_sectors.py`).

*Two norths (2026-11-24, fluxit-240).* The rose is in geographic north, always
(Grey, 24 Nov): `edges`, the statistics and `suggested` are of the summary's
`wind_direction`, WD. The step's ranges are typed and applied against magnetic
north (WD_MAG, D16), so `WindSectors` also carries `declination`, D in degrees
east (`[Site] magnetic_offset`; geographic = magnetic + D), and
`suggested_magnetic`, the suggestion less D: what the ranges field takes.
`ranges_in_geographic(ranges, D)` turns typed ranges (and the planar-fit
sectors, magnetic by default) to the rose's north for drawing and for the
shares they drop; `ranges_in_magnetic` the other way; `store_declination`
gives a store's D. `sector_statistics(..., declination=D)` takes it for
arrays (0 by default: both lists alike). A record whose declination changes
takes the median of its half-hours' D. The preview of the wind view
(`visualization.wind_view`) bins its planar fit by the magnetic direction, as
the assessment does, and gives `plane_sector_edges` turned by D. Nothing that
is applied moves: no computed flux changes (`tests/test_wind_north_bench.py`,
Farm Eagle with D = 11°). *Rejected:* computing the sectors on WD_MAG (the rose
would not be geographic); turning every half-hour by its own D for drawing (one
rose cannot show ranges that sit at two places).

*Rejected:* a high-speed test beside the low one. The fastest sector is often
the prevailing wind, the one a station is sited for. *Rejected:* leaving the
rule in a UI: the numbers are fluxit's
half-hours, and a second implementation would drift from the engine's.

### D25. One reduction per averaging period (2026-11-14, fluxit-113)

The reduction's recipe is fixed in code (D3) except for the averaging period,
which is a pipeline's choice: longer periods have other spectra, and every
product is per slot (store-chunks.md D8). Since the assessments belong to a
pipeline (D23), two pipelines of one station may average over different
periods, so the store keeps one reduction per period:
`ec/reduction/<slot seconds>/` (`Store.reduction_dir_for`), each with its own
record in the manifest (`Manifest.reductions[str(seconds)]`: the signature
`reduce.reduction_signature` and the per-slot fingerprints). `reduce`, and
`run` before processing, compute the project's period when it is missing or
stale and leave the others as they are. Every reader takes the period it
needs: `process` and the four assessments the project's (`[time]
slot_minutes`, `store.slot_seconds_of`); `assess_api.load(store, slot_seconds)`
the one it is given; the visualisation the period it is asked for
(`ViewRequest.slot_seconds`, 30 minutes when none).
`assess_api.reduction_status(store, project)` tells a UI whether the
project's period exists and is current (`reduce.ReductionStatus`: exists,
current, stale and total slots, the reason in words such as "not computed
yet for 60 min"), from the same fingerprints `reduce` compares. The plausibility notes
(`Manifest.reduce_notes`) stay one list for the store, rewritten by the
reduction of any period: what they judge is the station's.

No back compatibility: a store in the old layout (products directly in
`ec/reduction/`, top-level `reduced`/`reduction` in the manifest) reads as
unreduced; the next `reduce` removes the old products and reduces the
project's period into its folder.

*Rejected:* replacing the products whole when the period changes (the rule
until now). With two pipelines of one station at 30 and 60 minutes, each run
would throw away the other's reduction and redo it, and the assessments
fitted on it would never stay current.

*Rejected:* deriving the longer period from the shorter one's products, for
the reason D8 gives: a 60-minute cospectrum is not the mean of two 30-minute
ones.

### D26. Narrow spectral peaks, found at full resolution in the reduction (2026-11-14, fluxit-114)

A power line, an aliased vibration or a periodic logger glitch puts a line
into a variable's spectrum that the 100 stored log-bins smear into the
turbulence around it. The reduction therefore searches every spectral
column's Welch autospectrum (N/8 Hann segments, 50 % overlap) *before*
binning, per slot, and stores the peaks in the spectra row as four float64
lists per column, ordered by frequency and empty where there is none:
`PKF_<col>` frequency (Hz, the excess-weighted centroid of the lobe),
`PKH_<col>` height (the spectrum at the peak over the local background),
`PKW_<col>` width (full width at half the excess, Hz), `PKV_<col>` the
excess's share of the column's FFT variance (a sine of amplitude A carries
A^2/2); `psd_df` is the full-resolution bin width. `PKS_<col>` (bool) says
whether the column was searched at all: not where it has no spectrum, nor
where less than 90 % of its samples were measured (the reduction's counts
from before its gap interpolation) -- on the bench such mostly-filled slots
gave most of the spurious peaks. Recipe 28.

The detector (`fluxit.spectral_peaks`) is conservative: in a spectrum with no
line it claims one with probability at most 1e-3. The local background at bin
*k* is the median of the bins within 20 of it, leaving out the 3 either side
(a line's Hann lobe), divided by the median of chi^2(nu)/nu; a median over a
window symmetric in bin count is exact for a monotone spectrum and errs high
where it is convex, as a -5/3 law is. A bin is a candidate where its ratio to
that exceeds the chi^2(nu)/nu quantile at 1e-3 over the bins tested, nu the
Welch estimate's equivalent degrees of freedom (Percival & Walden 1993, eq.
292b; 28.5 for 15 Hann segments), raised by three standard errors of the
background's median: 3.5 at 10 and 20 Hz for 30-minute slots. A peak is a
local maximum whose excess halves within 4 bins (a sine has 1.5) and which is
not under a stronger peak's Hann sidelobe envelope (+10 dB). Bins below 21
bin widths (0.093 Hz for 30 minutes) are not tested: their window would be
one-sided on the steepest part of the spectrum. 4000 synthetic clean spectra
(white and -5/3, 10 and 20 Hz) gave no claim; the search costs 1-3 ms per
column per slot (`tests/test_spectral_peaks.py`, fluxit-114 report).

The Assessments page reads them through `assess_api.peaks(loaded, settings)`:
per gas, the peaks of the half-hours the spectral assessment keeps, grouped
by frequency, with the share of those half-hours carrying each, and the
full-resolution spectrum of the half-hour carrying the strongest, recomputed
from the store by the reduction's own code (`reduce.slot_full_resolution`).

*Rejected:* storing the full-resolution spectrum. At 1125-2250 bins per
column per slot it would multiply the spectra on disk several times over for
a panel that draws one of them; recomputing one slot from the store costs a
second and gives the same numbers, by the same code.

*Rejected:* searching the binned spectra. A line occupies a fraction of a
high-frequency bin's 40-odd raw bins: binned, a 1 % line is invisible.

### D27. A column is the instrument's the project uses, never the last of its name (2026-11-14, fluxit-116/118)

Two instruments may declare a column of one name: LI-COR's `.metadata`
declares an LI-7200's Aux 1-4 inputs as u, v, w, ts (`U@B` ... `T_SONIC@B`
beside the sonic's `@A`), and two analysers measuring one form store
`CO2_MIXING_RATIO@B` and `@C`. Wherever a step picks one column by its name
it takes the one the fluxes use:

- wind and sonic temperature: the first anemometer (`run._build_sa_index`
  order). The reduction's summary takes it (fluxit-116), and so does the
  output: another instrument's U, V, W, T_SONIC and SOS columns, their
  statistics and counts are left out of the row (they stay in the store), and
  with two anemometers every shared column is the first's (fluxit-118);
- the H2O of the classing RH: thermodynamics' primary H2O analyser (a closed
  path first, else the first with H2O; never a project's
  `output.primary_h2o_gas_analyzer`, as the reduction is every project's), in
  the preferred form MR, MF, MD;
- the pressure of the classing RH: the sonic's own PA, else the first;
- the summary's `cov_w_<col>` and `var_<col>`: every analyser's gas columns,
  not one per name -- the spectral assessment asks for its analyser's.

*Rejected:* writing another instrument's sonic-named columns to the output
under a suffixed name (`U@<id>`): new output columns for inputs nothing used.
*Rejected:* dropping an analyser's u v w ts at the GHG scrape: a sonic wired
to an LI-7200's Aux inputs is a real setup (fluxit-040).

### D28. With no spectral correction factor the flux is published uncorrected, and says so (2026-11-17, fluxit-147)

Grey, 17 Nov: "if the SCF is not available the final flux is the uncorrected
one, with due warning." With a spectral correction on, a flux whose factor is
missing -- NaN or never computed, for any reason -- takes a factor of 1 in the
flux step (`fluxes._applied_scf`): every other correction (WPL, the humidity
correction of H) still applies, the spectral one does not. Until then a NaN
factor (a gas the assessment leaves out, a `no_fc` decline) gave no flux at
all, and an absent one (no stability, `failure_policy = skip`) gave the
uncorrected flux with nothing said.

Each such flux is marked per half-hour in the columns the in_situ path
already had: `<FLUX>_SCF_PATH = uncorrected`, `<FLUX>_SCF_PATH_REASON` one of
`no_fc`, `no_assessment`, `no_species`, `undeclared_species`, `not_finite`,
`not_computed` (`fluxes.UNCORRECTED_REASONS`), and `<FLUX>_SCF` stays empty.
The two path columns are therefore in the schema under every correction
method, not only in_situ. A computed analytic factor fills them too: its
method (`moncrieff97`, `massman00`) and the reason `analytic` (fluxit-241). The run log warns once per flux and reason (per
worker process). The `_UNCORR`, `_STAGE2` and momentum's uncorrected columns
read the marker and take the factor as 1. in_situ with no assessment file
at all declines every gas (`no_assessment`) instead of raising; H and TAU,
which need no assessment, are corrected as usual. An assessment file named
explicitly that does not exist still raises: that is a configuration error.

For a closed-path mixing ratio the flux is then exactly `<FLUX>_UNCORR`. For
an open-path molar density it is the WPL-corrected flux without a spectral
correction, not `<FLUX>_UNCORR`.

*Rejected:* publishing `<FLUX>_UNCORR` itself as the flux. For a density
measurement that is the flux without WPL, which this engine refuses to publish
(`fluxes._refuse_wpl`). *Rejected:* a new marker column. The path and reason
columns say exactly this and a UI can label them. *Rejected:* marking
fluxes when the correction is switched off (`none`): uncorrected is then the
user's choice, not a missing factor.

### D29. A spectral correction method per gas variable (2026-11-18, fluxit-158)

Grey, 17 Nov: "it's per variable, not per flux ... not per gas". The run-wide
`correct_spectral_attenuations` stays and is the default;
`correct_spectral_attenuations.method.<GAS>@<instrument>` overrides it for one
gas variable, so CO2 can be corrected in situ (in_situ) while CH4 takes
moncrieff97, and two analysers of one gas can differ. The physics makes this
cheap: each gas's factor is computed on its own and never reads another
gas's, and z/L comes from uncorrected fluxes, so nothing in the reduction or
the assessment changes -- no recipe bump, no refit (fluxit-148). The driver
already computed each flux under its own method (fluxit-157);
`spectral_corrections.method_for(cfg, var)` is the one place that reads the
key, and every other reader -- the store plan, the assessment gate, the slot
trace, the flux step's uncorrected marking, the output schema -- asks it, or
`uses_in_situ`, instead of reading the run-wide key.

The variable is identified by its species and its instrument, not by the
column's full name: the raw phase converts a molar density to a mole fraction
and a mole fraction to a mixing ratio, so the column that reaches the flux may
carry another form than the metadata's VID. The key may be written either
way. A per-flux `<FLUX>_SCF_METHOD` column says each flux's method when any
per-variable key is set; `SPECTRAL_CORRECTION_METHOD`, one EddyPro integer
per row, stays the run-wide method's code, and runs without a per-variable
key keep their schema.

*Rejected:* per species (`.method.co2`), the first proposal: one gas measured
by an open and a closed path would get one method. *Rejected:* per
instrument: an analyser's gases may need different methods (a sorbing and a
non-sorbing gas in one tube). *Rejected:* the full VID as the identity: a
key naming the metadata's mole fraction would silently miss the converted
mixing ratio. *Rejected:* in `species.ini`: it is package data with no
per-project override, an edit re-reduces every store, and a method is a
processing choice, not a property of the gas. *Rejected:* a bare
`.<GAS>@<instrument>` under the run-wide key: it would share its namespace
with `failure_policy`, `low_frequency` and the methods' own keys.

### D30. H and TAU by their own key, always analytic (2026-11-18, fluxit-162)

Grey, 17 Nov: "H and TAU don't need an in situ method. They can always be
corrected analytically, no matter the methods ... they need to be corrected
with either Moncrieff or Massman, no matter what is chosen for the gases".
`correct_spectral_attenuations.anemometric = moncrieff97 | massman00 | none`
is the sonic's method; `method_for` gives it to the sonic temperature (H), U
and V (TAU, which the output schema reaches through either). Unset, it is
moncrieff97 when the run-wide method is on and none when it is off, which is
what every run computed before: H and TAU had always been Moncrieff's chain,
under in_situ and massman00 too. A set key counts as a per-variable key, so
`H_SCF_METHOD` / `TAU_SCF_METHOD` appear and a `none` is read downstream as
uncorrected by choice.

- **moncrieff97** is EddyPro's `bpcf_anemometric_fluxes.f90`: the Kaimal
  cospectrum attenuated by the sonic's transfer function squared, the same
  linear-df Riemann sum.
- **massman00** is Massman (2000)'s closed form (`_massman00_factor`) with
  the momentum time constants for both fluxes,
  t_e = sqrt((l_h/2.8U)² + (l_v/5.7U)²), as EddyPro's `BPCF_Massman00`
  overwrites H and TAU (`bpcf_massman_00.f90:155-158`). For H that is
  EddyPro's choice, not Massman's Table 1, which gives a scalar flux the
  sonic's l_w/(8.4U) alone. Kept for parity with EddyPro; Grey has been asked
  and may change it (decision 7782).
- **Their own gate**: z, U and z/L. The analytic gases' TA gate is the tube's
  (its transfer function needs the air's viscosity and diffusivity); the
  sonic has no tube, so a half-hour without TA still corrects H and TAU.
- **Labelled by their method**: in_situ used to label H and TAU `direct` /
  `in_bounds`. They were never in situ, so the analytic rule holds: a
  computed factor records its method as its path (`moncrieff97` or
  `massman00`) and `analytic` as its reason (fluxit-241; until then it
  recorded no path, and the two columns, in the schema under every method,
  stayed empty).

*Rejected:* H and TAU following the run-wide method (fluxit-158): it would
give them an in-situ label they never earned and no way to take Massman
under in_situ gases. *Rejected:* an in_situ value for the key: nothing in
the in-situ method corrects a sonic flux. *Rejected:* Massman's own
l_w/(8.4U) for H: no EddyPro output could then be matched under massman_00.

### D31. An unknown spectral correction method is warned about and skipped (2026-11-18, fluxit-162)

Grey, 17 Nov, on a wrong value in the configuration: "the same policy we
follow for everything else". That policy is warn and skip: detrend, tilt,
time lag, despiking, the diagnostic and threshold filters, drift, the QC
tests, random uncertainty and the statistics each log "Unknown ... method
'%s'; skipping" and leave their work undone, and so does the driver template
in DEVELOPER.md. Only a few newer settings refuse before any slot (the
assessment's `gases` and `quality_gate`, planar-fit sectors, `slot_minutes`,
retired keys), and none of them is a method choice.

For the spectral correction, skipping means the flux is published
uncorrected, the rule for any flux whose factor is missing (D28). A value
that is neither off nor a method -- run-wide, per variable (D29), or the
anemometric key (D30), `in_situ` included there -- puts the flux in the family
`unknown`. It is declined with the reason `unknown_method`
(`fluxes.UNCORRECTED_REASONS`): no factor, path `uncorrected`, a warning once
per variable and value that names the key and the values it takes. Until
then an unknown run-wide value gave each gas a factor of 1 times the
high-pass factor and looked corrected. Two per-variable keys naming one
variable with different methods join into `a|b`, which is unknown too.

The off words are every step's, `config.STEP_OFF` (`none`, `off`, `skip`,
`false`, `no`, `0`, empty), which `run.py`'s step gates, the output schema,
the driver and `output_fluxnet` all read. Until then the driver's set lacked
`false`, `no` and `0`, so `false` was an unknown method in the driver and off
in the schema and in `output_fluxnet`.

*Rejected:* refusing an unknown value at config load: the per-variable keys
need the metadata's instruments, which config load does not have, and no
other method key refuses. *Rejected:* a factor of 1 without a mark: a flux
that looks corrected and is not.

### D32. Massman (2000) holds its own high-pass, counted once (2026-11-18, fluxit-163)

Massman's closed form is a band-pass factor. Its a and b terms are the
detrending (t_det: T/5.3 for a linear detrend, the time constant for a
running mean, none for block averaging) and the block average
(t_b = T/2.8), and `_massman00_factor` always applies them, whatever
`low_frequency` says, as EddyPro's `BPCF_Massman00` does
(`bpcf_massman_00.f90:131-144, 170-171`). EddyPro runs no separate high-pass
under `massman_00` (`bpcf_bandpass_spectral_corrections.f90:135-139`).
FluxIT's `_apply_highpass` multiplied its high-pass factor into every factor
of the half-hour under `low_frequency = analytic`, massman00's included, so
the high-pass was counted twice (found by fluxit-148, confirmed by fluxit-162).

- **`_apply_highpass` leaves every massman00 flux alone**, by the flux's
  method (`method_for`), gas or sonic. Under massman00 `low_frequency`
  changes nothing; every other method takes the high-pass factor as before.
  A mixed half-hour (D29, D30) gives each flux what its own method gives it.
- **No low-pass time constant is p = 0**, not a factor of 1: with no path,
  separation, tube or bandwidth declared, the factor is the high-pass terms
  alone, as EddyPro's t_e = 0 for H and TAU with no sonic path gives. A
  factor of 1 there would count the high-pass no times now that the closed
  form is its only holder. A zero detrending time constant makes the
  correction 0 and stays a factor of 1, as it was.

*Rejected:* keeping `_apply_highpass` for massman00 and taking the high-pass
out of the closed form (t_det, t_b to infinity): `low_frequency = none` would
then drop the block average from Massman's factor, which no EddyPro run
does, and Massman's a, b and p combine in one expression, not as a product of
separate low-pass and high-pass factors. *Rejected:* skipping the high-pass
for a half-hour whose run-wide method is massman00: per-variable keys and
the anemometric key mix methods in one half-hour.

### D33. Saved assessments are immutable (2026-11-18, fluxit-170)

A saved assessment (time lag, planar fit, spectral; D23) is the fitted result
of a whole-record step, and a run's fluxes and a publication refer to it, so
it is never edited or written over (`aqueduct\design\2026-11-18-station-tabs-pipeline-steps.md`,
"Saved objects"). Each record says who made it, `made_by`:

- **`onboarding`** -- `default`, written by a reduce only (fluxit-164), which
  refits it when the reduction changes;
- **`run`** -- what a run fitted for itself, named `run-<UTC moment>`
  (`-2`, `-3`... when taken), with the run in the record as `run`;
- **`user`** -- a name of the user's: `fluxit assess <type> --name` or
  `assess_api.save`.

A pipeline step (`run._pipeline_assessment`) reads, in order, a file the
pipeline gives (`...assessment_path`/`...assessment_file`, which must exist),
the saved assessment the pipeline names (used as it is, stale or not: one
fitted on six months is meant to serve the week added after them), the
station's `default` when it serves the pipeline's settings and the store's
reduction (`_assessment_rerun`), then an object an earlier run fitted that
is identical to the one this run would fit (below), and else fits its own as
a new `run-...` object, which the slots then read. `fluxit assess <type>`
without `--name` (and without a name the pipeline gives) is refused, as is a
name that already holds the kind; names `default` and `run-...` are kept for
onboarding and runs. `assess_api.save` refuses the same; `rename` acts on
the user's own only, `delete` on the user's and the runs' (fluxit-178):
`default` stays, as the next onboarding remakes it, and the copies a run
kept beside its output are not the store's and stay. The changes
assessment, which no run reads, is the station's diagnosis and stays written
over at `default`.

**A run reuses an identical run object** (fluxit-178). Each object a run
fits records its `identity` (`run._run_object_identity`, per kind in
`assessment.json`): the kind and period; the digest of the settings record
it keeps (`_assess_settings`: the project's settings less where things are
and how the run runs); the digest of the step's own configuration as the
code builds it, less the fields the fit fills in itself, so a default
changed in code parts two runs of one INI; the digest of the reduction the
store holds for the period (its signature and every reduced slot with the
fingerprint it was reduced from: new data, changed metadata or biomet,
another recipe or species registry are another reduction, a reduce that
redid nothing is the same one); and the digest of the objects the run chose
before it (their bytes), as a cospectral fit reads the time lags of the one
before. A run whose identity an earlier run's object carries
(`store.find_run_object`; the first made when several do) uses that one,
logs "Using the <kind> assessment '<name>' (<n> min), which an earlier run
fitted with these settings on this reduction: fitting nothing.", names it
in `objects.json` (with the run that fitted it as `run`) and fits nothing.
Only objects runs fitted are looked at: a user's is the user's to name.

**Each run keeps what it used.** After its steps have chosen or fitted their
assessments and before any slot, a run copies each one whole
(`store.keep_run_objects`) into `objects/<run key>/<seconds>/<name key>/`
beside its output, the store's layout, and writes `objects.json` there. The
run key is the output's `${now}` stamp, else a short hash of its name
(fluxit-250): bench-066 lost a run to Windows' 260-character limit when the
folder was `<output name>.objects`, the station's name once more in every
path, and a path still past the limit is refused in words before the run
computes (`fluxit.path_limit`). *Rejected:* the whole output name (the
station's name twice per path); a hash always (unreadable where a stamp
says which run). `objects.json` holds, per
kind the name, `made_by`, `run`, settings, period, reduction, when, the
source file and the copy. The copy is what a publication cites and what
reloads when the station's original is deleted (`assess_api.run_objects`,
`list_run`, `load_run`). *Rejected:* naming the objects in the output file
itself (a parquet schema note, a CSV header line): the CSV has no place for
it that every reader skips, and the copies need a folder anyway.
*Rejected:* the slots reading the copy rather than the store's original:
nothing but a reduce rewrites the original (and only `default`), so during
a run both are the same bytes, and the readers' path resolution stays one.

**A cospectral object goes with its own time lags only.** A csa spectral
assessment rotated the cospectra to the lags of the time-lag setup it was
fitted under (fluxit-165) and records it (`config.pipeline_timelag`: the
method, nominal lags, inherited lags and, for an optimized method, the
time-lag assessment's content hash). A pipeline that names one, or gives
one as a file, under another setup stops before any slot
(`run._refuse_cospectral`), saying what differs in words
(`timelag_io.cospectral_refusal`, `timelag_setup_differences`); a UI asks
the same before a run with `assess_api.refusal(store, seconds, name,
project)`. A psa object reads no lag and goes with any setup. `default` and
a run's own are compared on their settings, `pipeline_timelag` included, so
a mismatch there makes the run fit its own rather than stop. *Rejected:*
rotating a csa object's cospectra again to the pipeline's lags at run time:
the object would no longer be the fit it was, which is what immutability
forbids.

*Rejected:* refitting a stale named assessment in place with its recorded
settings (fluxit-124's rule): it changed what an earlier run's output had
used. *Rejected* (fluxit-170, reversed by fluxit-178): a run never reusing
an earlier run's object, so that each run is fitted on the data it
processes: the identity's reduction digest gives the same promise, since it
changes with every slot reduced again, and fitting the same object once per
run filled the store with copies (about 40 KB each, a spectral one with its
ensemble spectra). *Rejected* for the identity: the reduction signature
alone (recipe and slot length), as `default` is judged: new data does not
change it, so a run would reuse a fit made on fewer slots; the step's
configuration alone, as `default` is judged: it holds what the code reads
today, and the settings record is what the object says it was made with.
*Rejected:* `fluxit assess` without a name writing a new automatically named
object: a name the user did not choose is one they cannot find again.

### D34. The summary keeps each variable's per-slot minimum and maximum (2026-11-19, fluxit-171)

A variable's range over the record is its lowest and highest sample, not
the lowest and highest slot mean (a UI's variables view has to show
those). The reduction summary now keeps them per slot, so the range is
a read of `summary.parquet` and never of the samples:

- **high frequency:** `min_<col>` / `max_<col>` for every numeric column,
  the extremes of the samples `n_valid_<col>` counts (D20): taken with the
  counts just before the first anemometer's `interpolate_gaps`
  (`onboard_products.measured_extremes`, `MEASURED_EXTREMES_ATTR`), so after
  the screening (cell bounds, diagnostics, thresholds, despiking) and the
  anemometer's axis adjustment, and before the gap fill, the rotation, the
  detrending and the time-lag shift. The wind's are the sonic's own frame,
  as `wind_*_unrot`; NaN with no measured sample.
- **biomet:** `min_bm_<var>` / `max_bm_<var>` / `n_valid_bm_<var>` beside
  the `bm_<var>` echo: the stored records that overlap the slot, as
  onboarded (the reduction applies nothing to the echo), and how many were
  finite (`biomet._aggregate_to_slots(extremes=...)`, asked by the reduction
  only). Not `bm_min_<var>`: every `bm_` column is read as a variable.

`REDUCTION_RECIPE_VERSION` 35. No other product changes; `process` reads
none of them. `aqueduct/DECISIONS.md` 8461-8464.

*Rejected:* the extremes of the frame the moments describe (rotated, filled,
lag-shifted). A rotated `min_W` beside the unrotated mean the view shows
would describe another series, and the count beside it would not be its
own. *Rejected:* reading every sample when the view opens: 228's limit,
seconds per variable on a long record.

### D35. The summary keeps the dry-air molar density thermodynamics forms (2026-11-19, fluxit-172)

A covariance in mixing ratio becomes a flux through the dry-air molar
density (`fluxes`, thermodynamics' `RHO_DRY`). A UI needs it to put
a minimum flux in a time-lag fit's units, and the reduction kept none, so
the UI worked one out from the analyser's cell pressure -- below ambient, and not the figure processing uses. The summary
now keeps it per slot:

| Column | Meaning |
|---|---|
| `dry_air_molar_density` | mol m-3: `(p - e) / (R T)`, `thermodynamics.dry_air_molar_density`, the driver's `RHO_DRY` to the last bits (tests/test_summary_dry_air_density.py). NaN without a sonic temperature. |
| `dry_air_pa_source` | where `p` came from, `thermodynamics.slot_pressure`'s `PA_SOURCE_*`: `biomet` (the stored biomet PA), `ec` (the EC system's own barometer, never the cell pressure), each only where plausible at the elevation; `elevation` (the pressure at the declared elevation, or at the one the run's barometer implies, by the ISA formula); `default` (101.325 kPa, no plausible elevation). |
| `dry_air_ta_source` | where `T` came from, `slot_air_temperature`'s `TA_USED_SOURCE`: `biomet`, `ec` (each with its day verdict where one was made), or `sonic` (the sonic mean corrected for humidity, `T_s / (1 + 0.51 q)`; `sonic:<why>` where a TA was refused). |
| `dry_air_h2o_source` | where `e` came from: `biomet` (the biomet RH the slot's `rh` took, `e = RH/100 es(T)`), `ec` (the EC system's H2O mean, `thermodynamics.ec_humidity`), `dry_air` (no humidity: an H2O mean missing, NaN or not positive -- the air taken as dry, as `AIR_DENSITY_ASSUMPTION` says in the output). |

The air state is the classing RH's (D-sections above, recipes 21-32): the
slot's own means (`rh_ec_h2o`, `rh_ec_ts`, `rh_ec_pa`, `rh_ec_ta`), redone
after every reduction by `reduce._apply_rh_day_check` with the biomet echo,
the run's barometer verdict and the air temperatures' day verdicts, under
the reduction's fixed biomet rule (fluxit-120). So the density is
processing's wherever the project keeps that rule (biomet on, the default
thresholds); a project that turns biomet off processes with another one. The
raw file's RH column, which thermodynamics takes for `e` only where a slot
has no H2O mean at all, is never read by the reduction. The sonic's means
are now kept with or without an H2O column, so a store without one gets
dry air's density. `rh_ec_pa` and `rh_ec_ta` are the EC system's measured
barometer and air temperature, NaN where it logs none (station long: only
the LI-7200's cell pressure and cell temperatures); the fallbacks then
apply, and the source columns say which. `REDUCTION_RECIPE_VERSION` 36.
`aqueduct/DECISIONS.md` 8501-8503.

*Rejected:* the density from the cell pressure and temperature: the gas in
the cell is not the air the flux is in, and processing never uses it.
*Rejected:* one text column naming all three sources (`pa=...;ta=...`): a
reader would have to parse it, and each source already has its vocabulary
in thermodynamics. *Rejected:* reusing `rh_ec_pa_source` and
`rh_ec_ta_source`: they are empty where there is no RH, and a slot without
humidity still has a density.

### D36. A gas with no accepted half-hour: a controlled failure, never a crash (2026-11-21, fluxit-205)

When the spectral assessment's selection keeps no half-hour of a gas (on a
station of one half-hour, the AIU station's CO2 lost to `csa_sign`), the
gas gets no fit. `_assess_static` records it in the selection report
(`n_accepted = 0` with the reason counts) and goes on to the next gas.
Grey's words: "A controlled failure and a crash are two different things."
What happens next depends on who asked:

- **An assessment asked for on its own** (`fluxit assess
  spectral-attenuations`, a UI's fit through `assess_api.spectral`)
  refuses. `refuse_gases_without_half_hours` raises `NoAcceptedHalfHour`, a
  `ValueError` whose one line names each gas, the counts and the hint.
  Nothing is written. The command logs that line at error level, with no
  traceback, and exits `run.EXIT_NOT_ASSESSED = 5`.
- **A run that fits its own assessment** goes on. The object is saved with
  the gas not fitted, and one warning per gas says `Spectral assessment: no
  accepted half-hour for CO2: the selection left out all 1 (low_H 1). It
  gets no fit, and its flux is published uncorrected (no_fc).` The
  correction declines the gas `no_fc` (D28). The other gases are corrected
  as fitted, and H and TAU keep their analytic correction (D30).
- **Onboarding's default** (`assess_api.spectral(..., on_its_own=False)`) is
  saved like a run's own. When no gas has a fit it is logged as "saved with
  no transfer function" (fluxit-192), and the reason reads
  `co2: no accepted half-hour, the selection left out all 1 (low_H 1)`.

`aqueduct/DECISIONS.md` 10201-10202.

*Rejected:* catching the error around the spectral step in `run.py`. That
would throw away the other gases' fits whenever one gas was empty, and it
would still be a crash inside the step.
*Rejected:* failing in a run too, controlled. Grey's rule of 17 Nov (D28)
says that with no factor the flux is published uncorrected, with due
warning, not left unpublished.

### D37. The Mahrt (1998) ratio follows Mahrt's Eq. 8, not RFlux (2026-11-24, fluxit-243)

RFlux's `mahrt()` divides the sixth record's within-record sum by 36, the
number of segments in the half-hour, where Eq. 8 and RFlux's own records
1–5 divide by $J - 1 = 5$. This is an error in RFlux: it raises the ratio
by about 12 % when the six records are alike (*Non-stationarity: the
Mahrt (1998) ratio*). Grey decided on 24 Nov: "yes, we fix the error, but
we need to propagate this to the paper ... as an error". `_m98_pair` now
divides every record by its own number of segments less one
(`_within_record_spread`). Records 1–5 are bit for bit what they were.

Only a half-hour with all six records moves: at most 30 pairs missing.
`REDUCTION_RECIPE_VERSION` 49 and `RAW_PIPELINE_VERSION` 23. The ratio
also reaches the summary (`qc_m98_<flux>`), which the default spectral
assessment's quality gate reads. Vitale's thresholds (2 and 3) are
unchanged.

On csi-week (whole week, 336 half-hours) every half-hour with a ratio
moved, and its M98 flag eased in 17 (FCH4) to 48 (TAU) half-hours per
flux. On Farm Eagle (20 Hz, 13 days, 517 half-hours with a ratio), 515
moved, and the flag eased in 68 (LE) to 83 (FC) per flux; the severe
flags fell from 217 to 174 for FC and from 320 to 276 for TAU. No flag
got worse on either station, and no flux moved. `aqueduct/DECISIONS.md`
14121-14123.

*Rejected:* RFlux parity, keeping the divisor 36. fluxit's M98 then
matched RFlux's to 1e-3 (`tests/e2e/qc_compare`). But the divisor is a
slip, not a convention: it treats one record of six unlike the other five,
so the ratio depends on which record happens to be last.
*Rejected:* also removing the two smaller departures (the centres, and
$\sqrt{I}$ for $\sqrt{J}$). The task kept them, and they are logged in
the section above. Each is one line in `_m98_pair` if it is ever wanted.

### D38. Any declared nominal time lag lifts a closed path's floor of 0 (2026-11-24, fluxit-244; replaces fluxit-242's reading, `aqueduct/DECISIONS.md` 14101)

A closed path's lag window is floored at 0 s: the gas cannot reach the
analyser's cell before the air passes the sonic. That holds for the
instruments; it does not hold for the records, where an artificial shift
(the logger writing w later than the analyser, fluxit-232) can place the
gas anywhere against w. fluxit-242 lifted the floor only for a negative
nominal, the one case where the declaration itself contradicts the
physics. Grey decided on 24 Nov: "Let's let it. If there's an artificial
shift in the data, one needs to be able to account for it." So the floor
now goes wherever a nominal is **declared**, of either sign, and the window
reaches 2 s below it (`[nominal − 2 s, nominal + 2 × |nominal| + 0.3 s]`,
`10 ×` for a sorbing gas): for the physical windows, the reduction's first
looks and the windows the time-lag assessment found alike.

A nominal is declared by the station's metadata (`physical_delay`,
`physical_delay.<GAS>`) or by the project
(`raw.compensate_timelag.nominal.<COLUMN>`). A nominal fluxit estimates
itself, the tube's and the cell's volume over the flow, is not a
declaration and keeps the floor; nor does an `electronic_delay` alone
(`compensate_timelag.nominal_declared`, `floors_at_zero`). The reduction
records per gas and half-hour whether the nominal was declared
(`timelag_declared_<col>` in the summary), so the second pass and every
re-seek in the stored products place the window as the raw step did.
`REDUCTION_RECIPE_VERSION` 50 and `RAW_PIPELINE_VERSION` 24.

The consequence fluxit-242 named is accepted: a station converted from
EddyPro carries LI-COR's tube estimate as a declared nominal (+0.074 s at
the GHG week), and its closed-path window then reaches about 2 s below 0,
where a weak flux's noise peak can land. The GHG scrape carries no
nominal (`aqueduct/DECISIONS.md` 14106), so the GHG week does not move: on
the whole week every lag and every output column is byte for byte what it
was. Nor does DK-Sor (bench `icos-dk-sor`, 1–7 May 2023), whose metadata
declares none (fluxit's tube estimate, 0.127 s).

*Rejected:* only a negative nominal lifts the floor (fluxit-242's reading,
14101). It keeps converted LI-COR stations searching from 0, but a
station that declares a positive nominal while a shift in its records puts
the gas ahead of w would never find that lag: the window would stop at 0.
A declaration is the station's account of its records whatever its sign.

### D39. The reduction keeps each half-hour's Lenschow white noise, judged by its own standard error (2026-11-24, fluxit-247)

Grey decided on 24 Nov (the DK-Sor sheets, item 8) that the instrument's
noise is Lenschow, Wulfmeyer & Senff (2000): the autocovariance at lags
1–5 samples fitted with $R_0 - C\tau^{2/3}$ and extrapolated to lag 0, per
half-hour and high-frequency variable, on the autocovariance and never the
normalised autocorrelation. The reduction keeps it beside the ACF
(*Instrument white noise* above; `REDUCTION_RECIPE_VERSION` 51), with the
autocovariance it is fitted on, so a view draws the fit on the curve it
came from and takes a period's median autocovariance lag by lag.

A fit above the measured $R(0)$ is withheld only beyond two standard errors
of the estimate, and that standard error comes from the data (block means
of the estimator's per-sample terms), not from the fit's residuals. Below
it the noise reads 0.

*Rejected:* the standard error of the fit's intercept from its residuals.
On a noise-free synthetic signal it withheld 13 of 40 half-hours, because
the autocovariance's errors at neighbouring lags are nearly one error and
the residuals miss them; the block standard error withheld 1 of 40, as two
standard errors should. *Rejected:* keeping a negative estimate as it
comes. A variance below 0 has no standard deviation, and within its error
it says only that the noise is too small to see. *Rejected:* an
autocovariance over the measured pairs only, with the gaps masked. The
mask would have to follow the rotation, which mixes the wind components,
and the time-lag shift, which moves the gases; the ACF beside it is of the
filled series, and the two would disagree. A slot below the peak search's
90 % measured share gets no estimate instead. *Rejected:* the noise in
`summary.parquet`. It is computed from the ACF's series, in the spectra
pass, and is read with the autocovariance it was fitted on.

### D40. The white-noise fit is a straight line by default; tau^(2/3) is offered (2026-11-27, fluxit-264)

Grey, 27 Nov 22:30: "Noise fit, offer both but default to straight line".
The reduction fits the autocovariance at lags 1–5 samples with
$R_0 - C\tau$ unless the project sets `onboarding.noise_fit = two_thirds`,
which fits $R_0 - C\tau^{2/3}$ as D39 did (*Instrument white noise* above;
`REDUCTION_RECIPE_VERSION` 53).
The line is the published practice (Langford et al. 2015, Sect. 2.1;
Rannik et al. 2016, Sect. 2.2). On DK-Sor's 31 May 2023 (bench
`icos-dk-sor`, 48 half-hours) the $\tau^{2/3}$ form withholds 39 w and 35 CO2
estimates as `fit_above_variance`; the line withholds none. Both forms share
everything but the abscissa, and each half-hour keeps the form it was
fitted with (`NOISE_FORM_<col>`), since $C$'s units differ between them.

The key is a project key the reduction may read (`recipe.REDUCTION_ALLOW`),
in every slot's fingerprint when it is not `linear`
(`recipe.project_signature`), as `raw.sample_hz` is. A word that is no form
stops the reduction before any slot is reduced. No assessment reads the
`NOISE_*` keys, so a pipeline that asks for the other form changes nothing
another pipeline's assessments were fitted to; it does re-reduce the shared
store, as any fingerprinted project key does.

*Rejected:* $\tau^{2/3}$ only (D39 as it was). At 10 Hz the first lags of a
closed-path analyser's or a sonic's autocovariance can be flattened by its
own averaging (Langford et al. 2015), and the curve's steep start puts the intercept above $R(0)$ in
most half-hours, so most have no estimate. *Rejected:* the line only. Where
the series' own decorrelation is fast at these lags (w near the ground) the
line misses the curvature and calls part of the signal noise; the
$\tau^{2/3}$ form is the one to compare against there, so both are kept.
*Rejected:* storing both forms in every half-hour. Fourteen keys per column
instead of eight for a choice a station makes once; the view refits the
median curve in the stored form either way. *Rejected:* a recipe pin. The
recipe holds what assessments are fitted to; the noise is a display product
no assessment reads, and a pin cannot be offered.

### D41. The energy balance line is fitted in FluxIT (2026-11-28, fluxit-267)

Grey, 27 Nov 22:43: "we can definitely put a regression line for the energy
balance in FluxIT". `fluxit.relations` fits $H + LE = a + b\,(R_n - G)$ by
ordinary least squares ($R_n$ alone when the output has no soil heat flux;
$G$ the mean of the output's `G*` columns) and the energy balance ratio
$\sum(H + LE) / \sum(R_n - G)$ (Wilson et al. 2002) over the half-hours a
UI's results page plots: H and LE both kept or flagged in the
`clean_fluxes` flag frame, their middle inside the period shown. It writes
`<stem>.energy_balance.json` beside the output; the UI draws the line and
prints its numbers, computing nothing (a UI owns no science). Below ten
half-hours, or with no net radiation, the file says why there is no fit.

*Rejected:* fluxiris. The suite contract lists energy balance closure under
fluxiris, and a closure study (storage terms, footprint, spectral causes)
belongs there; this is the one line on a UI's plot of a FluxIT run, over
the same selection the UI makes from FluxIT's own flag frame, and a run in
a UI has no fluxiris to call. *Rejected:* the fit in the UI. A UI owns
no science (`dev\CLAUDE.md`, *Engines and UIs*).

### D42. The light response: two hyperbolas on the half-hours, rectangular by default (2026-11-28, fluxit-267)

Grey, 27 Nov 22:43: "Which light-response curve? Guess :) both of course,
and default to rectangular". `fluxit.relations.light_response` fits daytime
NEE (the flag frame's `NEE`, kept or flagged; daytime = the output's
`NIGHT` != 1) on PPFD_IN, or SW_IN where the output has no PPFD_IN value,
by $NEE = R_d - \alpha\beta Q/(\alpha Q + \beta)$ (`rectangular`, the
Michaelis–Menten form; Falge et al. 2001, Lasslop et al. 2010) or by the
non-rectangular hyperbola with curvature $\theta$ (`non_rectangular`;
Thornley & Johnson 1990, Gilmanov et al. 2003), written in the conjugate
form $2\alpha\beta Q / (s + \sqrt{s^2 - 4\theta\alpha\beta Q})$,
$s = \alpha Q + \beta$, which holds at $\theta = 0$. Bounded least squares
($\alpha, \beta \ge 0$, $0 \le \theta \le 1$), standard errors from the
Jacobian, `converged` = solver success with a full-rank Jacobian. A u*
filter's table may take its flagged half-hours out, as a UI's plot
may. On DK-Sor (bench `icos-dk-sor`, May–June 2023, 1725 daytime
half-hours) the rectangular fit gives $\alpha$ 0.066 ± 0.006,
$\beta$ 33.9 ± 0.8, $R_d$ 6.2 ± 0.6 µmol m⁻² s⁻¹, $R^2$ 0.63; the
non-rectangular one the same $R^2$ with $\theta$ 0.12 ± 0.46.

The light bins' box statistics (median, quartiles, Tukey whiskers per
100 µmol m⁻² s⁻¹ of PPFD or 50 W m⁻² of SW_IN) are written with the fit, so
a UI's boxplots are of the same half-hours and it computes nothing.

*Rejected:* fitting the bins' medians. A bin's median weighs a sparse
bright bin as much as a full dim one and gives the parameters no honest
error; the half-hours are the data. *Rejected:* both models in every file.
The setting chooses the curve drawn, and a second fit nobody draws is a
second set of numbers to explain. *Rejected:* the bins in the UI. A
quartile is a number about the data; the engine computes those.

### D43. A sidecar beside a Campbell station configuration, for what the logger's table lacks (2026-11-28, fluxit-268)

A Campbell station configuration (`fluxit.campbell_station`,
[campbell-binaries.md](design/campbell-binaries.md) D11-D12) has no column
for a closed-path analyser's tube. Farm Eagle's TGA200 needs one, and the
table is the only metadata the station has. The figures go in a **sidecar**
beside the configuration: the file with the configuration's stem and
`.fluxit.ini`. `stn_confg_array_TOA5.dat` takes
`stn_confg_array_TOA5.fluxit.ini`, and a bundle `X.tar` takes
`X.fluxit.ini`. The sidecar uses FluxIT's metadata INI syntax (`;` and `#`
comments, inline too), with `[Site]` and `[instrument.<role>]` sections:

```ini
; the TGA200's sampling tube: placeholders, to be validated
[instrument.ch4_analyser]
tube_length = 500      ; cm
tube_inner_diam = 6    ; mm
flow_rate = 15         ; L/min
```

`campbell_station.with_sidecar` adds the sidecar's keys to the mapping,
wherever the configuration is read (`map_file`, and identify for a loose
table or a bundle's). The rules:

- **A role names the instrument.** The role is `sonic`, `co2_h2o_analyser`
  or `ch4_analyser`, the same roles the configuration's own keys use
  (`instrument.<ch4_analyser>.`). A handle is never used: Import chooses the
  handles (`TGA200 (A)`), and the user can change them. So the
  configuration's `_tga` separation and the sidecar's tube reach the same
  instrument by the same rule.
- **Numbers only, in FluxIT's units.** Each key must be one that FluxIT's
  metadata reads (`metadata_keys.toml`), in the unit the registry gives
  (tube length cm, inner diameter mm, flow L/min).
- **These are refused, each with its reason:** text keys; the angles
  (`north_offset`, `offset_north`, `offset_east`), whose north is the
  block's `angle_frame`, set by the configuration for its own angles; any
  other section.
- **A key the configuration gives keeps the configuration's value.** The
  conflict is logged and listed in the mapping's `sidecar.conflicts`. The
  table is what the logger computed its own fluxes with, and a correction
  to it belongs in the logger or in the station's description, where Import
  lets the user overwrite any field.
- **A key the configuration leaves undeclared is filled.** An example is a
  displacement written as 0, which means "not given". Its undeclared entry
  is then dropped.

The sidecar is never base metadata. Identify tells it by its name (kind
`campbell-station-config-sidecar`, ignored), even when its sections are
those of a metadata INI. The configuration stays the station's description,
so Import's "the configuration fills the form" path is unchanged. A file of
that name with no file of its stem beside it is read as before. A
configuration without a sidecar maps exactly as before: its mapping has no
`sidecar` entry.

*Rejected:* new columns in the logger's table. Campbell's program does not
write them, the copy would no longer be the logger's, and a reader of the
table would have to trust columns that only FluxIT knows. *Rejected:*
overrides at Import. That would mean a UI feature, and a second file
format for the same keys. The overrides CSV is a correction over time,
taken after Import, and it needs a FluxIT base. *Rejected:* a whole FluxIT
metadata INI. It replaces the configuration as the station's description
(identify takes it as base metadata), which rebuilds how the station
onboards. *Rejected:* one fixed name per folder. A folder can hold
configurations of more than one program, and a name tied to one file
cannot be misread. A folder-wide name can be added later if a year of TAR
bundles calls for it.

### D44. The Metadata tables of Campbell TAR archives are a timeline over an authored base (2026-12-07, fluxit-273)

Every Campbell TAR archive carries a `Metadata` table: the station's
position, heights, the sonic's azimuth, the analyser's separation. The
table names no instrument, no serial and no unit, so it cannot describe a
station alone. Until now identify took it as a station configuration that
fills a UI's import forms, and the UI kept the earliest archive's record only.

`build_metadata_timeline --from-tar` (mode 4) reads the tables **over an
authored base**. The caller gives the base INI that describes the
instruments (a UI writes it from its instruments step) and the
handle of each role the table addresses (`--handle sonic=A`,
`co2_h2o_analyser=B`, `ch4_analyser=C`). The mode then:

1. reads every archive's Metadata record, and every loose configuration
   table's, through `campbell_station.read`, `map_record`, `with_sidecar`
   and `StationConfiguration.ini_keys(handles)`, with their refusals key by
   key;
2. orders the records by record time and collapses identical consecutive
   states;
3. puts the first state's figures into the base where the base has none. A
   figure the base gives is kept, and the difference is noted;
4. writes a changes CSV row for every later value that differs. The row is
   dated at the start of that archive's data (its first Time_Series
   record, to the minute), placed in UTC by the base's clock keys as
   onboarding places the archive. So the archive is read with its own
   record. A loose table is dated at its record time.

A figure a TOB3 table stores as a 4-byte float is written as the shortest
text that reads back to that float (`1356.3`, not `1356.300048828125`).
States are compared as that text, so float noise is never a change.

**A record whose hemisphere codes are neither +1 nor -1 is refused whole.**
The codes are what tell the configuration from other tables (DECISIONS
11761). A record with no usable code describes no station: csi-tar's test
signal writes one number into every column, and a program whose site was
never set writes zeros. Refusing only the position would take its heights
and azimuth, which are the same signal, and every archive would be a false
change. A record with one usable code is taken, refused key by key as
before. Archives refused whole, or without a Metadata member, are listed
in the result and never stop the build.

Identify offers the result as a `changes` candidate of the TAR archives
(TOB3 bundles with a station configuration). It reads "the site and
positions the Metadata tables of N archives record: K changes", with K
counted as the mode counts it, and a note that it needs the instruments
described in Import. The `station_configuration` it reports is unchanged.

*Rejected:* a TAR as a `base_metadata` on its own. It names no instruments,
so a base built from it would have no instrument to hang the heights and
separations on. *Rejected:* keeping only the earliest record, which is what
happened before. Canopy growth and moved sensors would be lost without a
word.

### D45. A report bundle carries what the view was computed from, not raw data (2026-12-07, fluxit-274)

A UI's beta testers report bugs in FluxIT from their own computer,
by mail. A FluxIT bug often shows only in one station's data, it is often
about an aggregate object (a mean spectrum, an ensemble cospectrum, a
lag distribution) rather than one half-hour, and the tester seldom knows
what went wrong. `python -m fluxit.report_bundle` makes the bundle the UI
sends: a station's store, its project settings and a period in, one folder
out.

By default the bundle carries **what the view on screen was computed
from**, for the period shown: the run's configuration (`config/`: the INI
given, the copy the run kept beside its output, the metadata files the INI
names), the run's output rows for the period with its unit table, the
assessments it used and the logs its caller kept (`run/`), and the store's
per-half-hour products for the period's slots (`store/`). That reproduces
every aggregate object exactly at a few MB a day: one ghg-week day is
5.3 MB, the whole week 34.8 MB (23.9 MB zipped), against 20-100 MB for a
single day of raw 10 Hz data. Raw files come only on request, for named slots
(`--raw-slots`) or the whole station (`--all-raw`); the bundle always lists
the period's raw files with their sizes and the hashes onboarding recorded.

The store part is written **in the store's own format**, so a developer
opens it as a station and gets the same view. It is the store cut to the
period, by one rule per kind of file rather than a list of products: a
parquet with a `timestamp` column (the slot start) keeps the period's
slots, one with biomet's start and end keeps the records overlapping it,
the per-slot process cache keeps the period's slot files, and everything
else (metadata timeline, provenance, assessments) is copied whole. The
manifest indexes only the files holding a chunk in the period and records
only the period's reduced slots. A product the store gains later is cut by
the same rule without a change here. `ec/data` is never carried: the
high-frequency data are the raw files' job, and the store's copy of them is
as large as the raw files. The store is FluxIT's internal contract
(`dev\CLAUDE.md`); this command is FluxIT's own way out of it, for FluxIT's
developers, and no downstream package reads a bundle.

The bundle is written only into a new or empty folder outside the store,
the run's output folder and the raw sources. `--dry-run` builds the small
parts in a temporary folder, measures them and prints the manifest without
writing anything.

*Rejected:* a fixed slice of raw data around a failed half-hour (the
half-hour plus two days, say). It cannot reproduce an aggregate object such
as a mean spectrum over a period, which is where a tester's doubts often
are. *Rejected:* raw data by default. One day of 10 Hz is 20-100 MB and a
mail carries 25 MB; the per-slot products reproduce what was shown at a
few MB, and the raw files of the slots in question can be added by name.

### D46. A row whose output scaling fails is a failed slot (2026-12-15, fluxit-285)

The writer scales each row from the run's SI units to the output profile's
(`units._scale_metrics_for_output`) as it writes it. When that raised, the
writer logged a warning and wrote the row as computed: SI values under a
header and a unit table (`<stem>.units.json`) that name the profile's units.
Such a row is now a **failed slot**: `status` `error`, the reason
`output scaling failed: <exception type>: <first line of its message>`
(at most 160 characters of it), no data, and the slot's own
`TIMESTAMP_START`/`_END`, `DOY_*`, `NIGHT` and `SW_IN_POT` as any row
without a result has. It ends the single-point storage chain as any failed
slot does. The writer changes the row object the run handed it, and the run
counts a row as the writer wrote it (`run._collect_rows`), so the summary's
"failed" and the exit status (D4) include these rows. Each distinct error
is logged once, at error level, with the number of slots it hit, when the
writer closes.

*Rejected:* writing the row unscaled, as before: a value in another unit
than its column's says something false, and the one warning per row was
how a test went on passing for weeks with every row unscaled (fluxit-282).
*Rejected:* failing the whole run on the first such row: one bad half-hour
would stop a year's run, and the failed row already says which one and why.
*Rejected:* writing the row's columns that did scale and blanking the rest:
the scaling is one pass over the row, so a raise leaves nothing known to be
right. (Superseded in part by D47: the pass now catches per variable, so a
failure tied to one variable blanks that variable only.)

### D47. A variable whose output scaling fails is written missing; the slot fails only when no variable is to blame (2026-12-15, fluxit-287)

D46 failed the whole half hour for any scaling error, so an error in one
secondary variable that recurs every half hour failed the whole run. The
scaling now keeps the two kinds apart by where they arise:

- **Tied to one variable**: anything that raises while one variable is
  looked at: its output type, its conversion's probe (`_conversion`), the
  conversion of its value (`_scale_value`). That key is returned `None`, so
  the output's missing value is written in its column for that slot
  (`-9999` under FLUXNET, `NaN` elsewhere, null in parquet), no unit is
  recorded for it from that row, and the rest of the row is written scaled.
  The slot stays `ok`. The writer logs one error line per column and
  distinct error with the number of slots it hit, and the run's summary
  lists the columns (`OrderedWriter.scaling_failed_columns`). A value in a
  known unit that pint does not convert to the column's unit is not a
  failure. One example is a `<GAS>_MEAS_*` statistic in mol m-3 under a mole
  fraction's umol/mol, in a run without a store. It is written in its own
  unit, the unit table names that unit, and a warning is logged, as before:
  nothing is under a unit it is not in.
- **Tied to none**: what raises before any variable is looked at: reading
  the cfg, the output profile, the unit registry, and the writer's own
  inference of the computed units. That is still D46's failed slot. The
  metadata gate (fluxit-286) refuses these before a run starts.

The same rule holds around it. A number `wrap_res_quantities` wrapped as
"dimensionless" (every plain number a raw step leaves in `res.raw`) is a
number with no unit, not a ratio: when it cannot go to its column's unit it
is scaled as the plain number it is. `WS_MAX` (m/s) was written labelled `1`
in every run. On the reuse input side (`_convert_reuse_entry_to_canonical`,
`_convert_stats_to_canonical`), a number whose conversion back to SI fails is
missing, never kept in the output unit where SI is assumed; a text is kept.
The writer removes an earlier run's unit table when it opens a new output,
and the table beside the output when writing it fails, so no table survives
that describes another output.

*Rejected:* keeping a failed variable's value in the unit it was computed
in: a value under a column whose unit table names another unit says
something false (D46). *Rejected:* making the whole row missing for an
error in one variable: it is D46's bluntness again, and the rest of the row
is known to be right because each variable is converted on its own.
