# Known Implementation Differences: FluxIT vs EddyPro

This document tracks implementation differences between FluxIT and EddyPro
that lead to known, understood discrepancies in output values.

Each entry includes the root cause, affected variables, typical magnitude,
and rationale for the FluxIT design choice.

---

## 1. Mauder et al. 2013 despiking: NaN vs linear interpolation between passes

**EddyPro**: replaces detected spikes with linear interpolation in-place
before the next pass. Subsequent passes recompute median/MAD on the full
series including interpolated values.

**FluxIT**: sets spikes to NaN. Subsequent passes recompute median/MAD
using `nanmedian`, excluding NaN values. Linear interpolation is applied
afterward by the dedicated `interpolate_gaps` step.

**Effect**: median/MAD diverge slightly across passes, especially for
variables with many spikes. This causes fluxit to detect slightly more
spike events and samples.

**Typical magnitude** (DE-Geb, 48 half-hours, Mauder z=7):

| Variable | EP events | FluxIT events | EP samples | FluxIT samples |
|----------|-----------|-----------|------------|------------|
| W        | 241       | 246       | 827        | 832        |
| T_SONIC  | 17        | 18        | 41         | 42         |
| CO2      | 112       | 163       | 3623       | 3897       |

**Impact on fluxes**: negligible for most slots. Worst case observed:
FC differs by ~3.4 µmol/m²/s on a single nighttime slot with heavy
CO2 spiking (slot `0300`, DE-Geb 2023-06-01). H and FH2O unaffected
(R² = 1.00000 across all 48 slots).

**Rationale**: FluxIT separates spike detection from gap filling by
design. Despiking identifies bad data (→ NaN), interpolation fills gaps.
This is cleaner architecturally and allows the user to choose the
interpolation method independently of the despiking method.

The effect is amplified for Vickers & Mahrt 1997, which uses local
window statistics (5-minute windows). NaN exclusion has a bigger
impact on smaller window samples, and the iterative threshold
increase (`lim += 0.1` per pass) compounds the divergence.

**V&M typical magnitude** (DE-Geb, 48 half-hours):

| Variable | EP events | FluxIT events | EP samples | FluxIT samples |
|----------|-----------|-----------|------------|------------|
| W        | 142       | 1921      | 228        | 2880       |
| T_SONIC  | 414       | 347       | 740        | 602        |
| CO2      | 311       | 264       | 587        | 482        |
| H2O      | 81        | 61        | 143        | 106        |

W is most affected (13× more events in fluxit) because it has high
short-term variability. Despite this, H matches to R² = 0.99995 and
FH2O to R² = 0.99997.

---

## 2. Barometric pressure from elevation

**EddyPro**: `P = 101300 × exp(−h / 8200)` (Campbell & Norman 1998,
isothermal atmosphere approximation).

**FluxIT default**: `P = 101325 × (1 − 0.0065 h / 288.15)^5.2561`
(ICAO Standard Atmosphere, integrates hydrostatic equation with
6.5 K/km tropospheric lapse rate).

**FluxIT option**: set `flux_computation.barometric_pressure_formula =
campbell_norman` to match EddyPro.

**Typical magnitude**: ~113 Pa at 160 m elevation (~0.1%). Grows with
altitude: ~1% at 1500 m.

**Impact on fluxes**: negligible. Pressure enters via air density
(ρ = P / (Rd · Tv)), which affects flux unit conversion but not the
covariance itself.

**Rationale**: ICAO/ISA is the internationally adopted standard for
pressure–altitude relationships. The Campbell & Norman formula is a
simplification. Both are available; ISA is the default.

---

## 3. Gap filling after despiking vs absolute limit filtering

**EddyPro**: interpolates spikes inline during despiking (replaced with
linear interpolation immediately). Absolute limit violations are set to
`error` and **never** interpolated. Statistics (mean, std, covariance)
are computed skipping `error` values. This is internally inconsistent:
spike locations get interpolated values that contribute to statistics,
while abs-limit violations are excluded.

**FluxIT**: despiking sets spikes to NaN. A separate `interpolate_gaps`
step fills **all** NaN values (from spikes, abs limits, diagnostics)
with linear interpolation. This is architecturally cleaner (separation
of detection from gap filling) but means abs-limit violations are also
interpolated and contribute to statistics — different from EP.

**Workaround for comparison**: set `interpolation = none` in fluxit
config. Statistics then use NaN-aware functions (nanmean, nanstd),
skipping all NaN values regardless of origin. This matches EP's
treatment of abs-limit violations but diverges on spike treatment
(EP interpolates spikes, fluxit skips them).

**Impact**: affects FC on slots with many abs-limit violations (e.g.,
CO2 > 900 ppm). On DE-Geb slot 0300: 108 CO2 values exceed 900 ppm.
With interpolation on, fluxit fills them and includes in statistics;
EP excludes them. This changes CO2 std (55.07 vs 51.81) and w'CO2'
covariance, leading to ~4.8 µmol/m²/s FC difference on that slot.

**Design decision pending**: interpolation is needed for spectral
analysis (FFT requires continuous series) but should not affect
block-average statistics. Possible solution: compute statistics on
pre-interpolation data, interpolate only for spectral analysis.

---

## 4. Sonic temperature humidity correction: full vs partial recomputation

**EddyPro** (`flux_params.f90`): computes RHO_d, RHO_w, and Cpd using
uncorrected T_SONIC, then applies the humidity correction
`T_air = T_sonic / (1 + 0.51 * q)` and recomputes only Cpv with the
corrected T_air. RHO_d, RHO_w, and Cpd are NOT recomputed. This is a
partial iteration — the dominant term in rho_cp (`Cpd * RHO_d`) still
uses T_SONIC.

**FluxIT**: applies the same humidity correction, then fully recomputes
all derived quantities (RHO_d, RHO_w, Cpd, Cpv, ES, RH) with the
corrected T_air.

**Effect**: H = rho_cp * cov(w, T_sonic). The ~0.3% difference in
rho_cp propagates into H. FluxIT's rho_cp is more self-consistent
because all terms use the same corrected temperature.

**Typical magnitude** (DE-Geb, 307 slots, no WPL, no spectral corrections):

| Variable | MeanDiff | RMSE    | MaxAbsDiff | R²      |
|----------|----------|---------|------------|---------|
| H        | 0.18     | 0.29    | 0.81       | 0.99999 |
| FC       | 0.002    | 0.017   | 0.12       | 0.99999 |
| FH2O     | 0.002    | 0.004   | 0.015      | 0.99999 |
| T air    | 0.003    | 0.003   | 0.008      | 1.00000 |
| RH       | 0.15     | 0.18    | 0.42       | 0.99988 |

**Rationale**: FluxIT's full recomputation is physically more correct.
The difference is small (<0.5% on H) and vanishes when an external
temperature sensor or biomet T_air is available (no humidity correction
needed).

---

## 5. EddyPro wind direction filter bugs

### 5a. North-crossing sector wrapping

**EddyPro** (`filter_dataset_for_wind_direction.f90`): uses
`WD > wdf_start AND WD < wdf_end` with no wrapping. With a sector
specified as `-20 to 20`, since `SingleWindDirection` returns WD in
[0, 360), the condition becomes `WD > -20 AND WD < 20` = `WD < 20`.
Wind from 340°-360° is NOT filtered.

**FluxIT**: detects wrapping when `lo > hi` and uses
`(WD > lo) OR (WD < hi)`, correctly filtering both sides of north.

**Impact**: for a ±20° north exclusion sector, EP misses half the
intended filtering (the 340°-360° side).

### 5b. Cumulative WD_FILTER_NREX counter

**EddyPro**: `Essentials%m_wdf` is never reset between slots and
incremented by +1 at function entry (counting the function call).
The FLUXNET output `WD_FILTER_NREX` is therefore a running cumulative
total, not a per-slot count. Unusable for per-slot analysis.

**FluxIT**: stores per-slot count in `WD_FILTER_NREX`.

**Workaround for comparison**: use `EP FILE_NR - WD_FILTER_NR` to
derive per-slot exclusion count from EP output.

With the workaround the two filters agree exactly when no declination is
set: `bedor_test3_wd_filter_210_240` (BE-Dor, 2024-09-01..22, sector
210-240, task fluxit-094) excludes the same samples in every one of the
576 slots both engines compute (371 slots touched, 247 066 samples on
each side); TAU, USTAR, H and WS R² = 1.00000, slopes within 3e-4, WD
within 0.021 deg.

### 5c. The magnetic declination: which north the angles are read against

**EddyPro** (`read_ini_rp.f90`): `magnetic_declination = nint(mag_dec)`,
and only when `use_geo_north=1` (otherwise 0). It is added to the sonic's
north offset in the one wind direction every angle is compared with
(`SingleWindDirection(..., north_offset + magnetic_declination)` in
`filter_dataset_for_wind_direction.f90`, `sort_wind_by_sector.f90` and
`basic_stats.f90`): the wind filter's sectors, the planar fit's sectors
and the reported WD are all read against geographic north, with the
declination rounded to a whole degree.

**FluxIT** (DESIGN.md D16, fluxit-059/060/078): every entered angle is
read against magnetic north, compared with `WD_MAG`; `[Site]
magnetic_offset` is added once, unrounded, to the reported `WD`. The
planar fit's `sector_frame = geographic` reads its sectors against `WD`
as EddyPro does; the wind filter has no such option.

**Expected difference** for a declination D: the reported WD differs by
D - round(D) on every slot; EddyPro's filter sector and planar-fit sector
edges sit round(D) degrees counter-clockwise of FluxIT's in the magnetic
frame, so the slots whose samples or mean direction fall within round(D)
of an edge are filtered or placed differently (and, through the changed
sector membership, the fitted planes differ slightly). With D = 0 the two
are identical. `bedor_test4_pf_wdf_declination` (D = 10.4) is the config
that measures it; its EddyPro run did not complete in the 7000 s the
batch allows (the planar fit reads the three weeks twice at ~17 files/min),
so the measured numbers are not here yet (task fluxit-094 report).

---

## 6. Obukhov length: potential temperature and near-neutral divergence

**EddyPro**: uses potential temperature `Tp = T_air * (1e5 / P)^0.286`
in the Obukhov length formula `L = -Tp * u*³ / (k * g * cov(w,Ts))`.

**FluxIT**: also uses potential temperature
`Tp = T_air * (1e5 / P)^0.286` in the L formula (since 2026-04-17).
The remaining z/L difference (~2%) comes from §4 (different rho_cp
due to partial vs full thermodynamic recomputation after humidity
correction).

**u\* in L — fixed 2026-09-12.** EddyPro multiplies u\* by √BPCF(w,u)
at Level 1 (`fluxes1_rp.f90:155`) and uses that u\* in the final L
(`fluxes23_rp.f90:861`) and in its USTAR output. FluxIT's second
micrometeorology pass used the *uncorrected* u\* for USTAR, L and z/L while
TAU carried the corrected one. It now takes the momentum flux's corrected
u\*. DE-Geb test 14 (Moncrieff97, 335 slots), Theil–Sen slopes FluxIT vs EP:

| | u\* | L | z/L |
|---|---|---|---|
| before | 0.9961 | 1.0133 | 0.9842 |
| after | 0.9997 | 1.0244 | 0.9779 |

Dividing out (u\*ratio)³ leaves the same factor 1.025 on L in both runs:
the remaining z/L difference is §4's ρcp alone, which the uncorrected
u\* had been partly cancelling. The z/L slope moving *away* from 1 is
therefore the honest size of the §4 residual, not a regression.

**Near-neutral divergence**: when H ≈ 0, cov(w,T) → 0 and L → ±∞.
Small differences in rho_cp (from the humidity correction iteration
difference above) cause cov(w,T)*rho_cp to differ slightly, which at
near-zero H flips L between large positive and large negative values.

**Typical magnitude** (DE-Geb, 307 slots):
- 241/307 slots: |ΔL| < 1 m
- 287/307 slots: |ΔL| < 10 m
- 9/307 slots: |ΔL| > 100 m (all near-neutral, |H| < 2 W/m²)

**Impact on fluxes**: none. L and z/L affect spectral corrections and
QC, not raw flux computation. The divergence at near-neutral is a
fundamental limitation of the L parameterization, not a software bug.

### Downstream: z/L propagates into HF spectral corrections (2026-04-24)

The z/L difference from §4 propagates into the Kaimal cospectrum
shape used by Moncrieff97 / Massman00, which in turn shifts the SCF
per slot. Chain:

    §4 rho_cp difference (T_sonic vs T_air)
      → H difference
      → L difference (via L = −Tp·u*³ / (k·g·H/rho_cp))
      → z/L difference (z−d identical between softwares)
      → Kaimal Co(f; z/L) shape difference
      → BPCF = ∫Co df / ∫Co·TF df   slope ≠ 1 between FluxIT and EP

**Verified quantitatively** on FR-Fon Test 14 (Moncrieff, 48 slots):

- FluxIT Moncrieff97 formulas, frequency grid, integration, and per-model
  physical defaults (HS-50 vpath=0.125 m, LI-7200 vpath=0.127 m,
  sonic τ=0.020 s, IRGA τ=0.1 s, Massman 1998 diffusivity) verified
  term-by-term identical to EP's Fortran (`bpcf_moncrieff_97.f90`,
  `bpcf_analytic_transfer_functions.f90`, `retrieve_sensor_params.f90`).
- Sanity check on slot 202304020030 (most-stable slot, z/L=0.27):
  feeding **EP's z/L** into **FluxIT's** Moncrieff97 formula reproduces
  **EP's** SCF to 5 decimals (1.018883 vs 1.01887, diff 0.001 %).
  Per-slot SCF MaxAbsDiff across all 48 slots is <0.0002 on SCFs of
  ~1.02, i.e., <0.02 %.
- OLS regression `FLUXIT_SCF = slope · EP_SCF + intercept` gives
  slope ≈ 0.985 — this is not a bug, it is the linear-fit signature
  of a stability-dependent systematic shift when z/L itself differs
  by ~2 % between the two softwares. Net flux slope reconstructs as
  **1.003 (§8) × 0.985 (SCF) ≈ 0.988**, matching observed ~0.987 on
  LE/FC/FH2O to 0.1 pp.

**No FluxIT bug, no code change**. The FluxIT-EP HF-spectral slope drift is
fully attributed to the upstream §4 rho_cp difference. Anyone comparing
closely should either accept the ~1 % residual on LE/FC/FH2O as this
known chain, or modify FluxIT to mimic EP's partial recomputation (not
recommended — FluxIT's full recomputation is physically more correct).

---

## 7. EddyPro behavioral quirks affecting E2E comparison setup

These are not algorithmic differences but EddyPro behaviors that must be
accounted for when setting up E2E comparisons.

### 7a. Timestamps: end-of-period local vs start-of-period UTC

EddyPro outputs timestamps as **end-of-period in local standard time**.
FluxIT uses **start-of-period in UTC**. Alignment requires:
`FLUXIT_ts + UTC_offset + averaging_period = EP_ts`.

### 7b. Fortran parser rejects hex strings

EddyPro's Fortran CSV parser cannot read hex strings (e.g., Gill
`SA_DIAG_VALUE` like `'1a'`, `'6e'`). Even columns set to `ignore` in
the metadata cause a parse failure if they contain non-numeric text.
**Workaround**: replace hex columns with integer equivalents before
running EP.

### 7c. Absolute limits: test_al AND filter_al both required

Setting `filter_al=1` alone does nothing. Both `test_al=1` AND
`filter_al=1` must be set for absolute limit filtering to take effect.

### 7d. Diagnostic column filtering is implicit — ONLY for LI-COR `.ghg` archive input

For LI-COR `.ghg` archive input (`file_type=0`), EddyPro calls
`DefaultVarsSelection` from `read_licor_ghg_archive.f90:127`, which
walks the embedded metadata and any column whose `variable=diag_72`
matches the CO2 IRGA's model gets selected as the diagnostic source —
overwriting whatever the user had in `col_diag_72=...` in the
`.eddypro` project file (`default_vars_selection.f90:200-216`). That
column then receives `useit=.true.` in `define_used_variables.f90:78-80`
and enters the filter pipeline.

For ASCII CSV input (`file_type=1`, the common case for our test
datasets — BE-Dor, FR-Fon, DE-Geb) `DefaultVarsSelection` is **never**
called. The user's `col_diag_72=0` is honoured: the column is left
unread and no diagnostic filtering happens.

**Implication for E2E comparison**: when comparing FluxIT against EP on
CSV input, `col_diag_72=0` and `filter_diagnostic_flags = none` are
the matched pair. There is no hidden filtering to account for. (The
hidden-filtering issue surfaces *only* for `.ghg` workflows.)

### 7e. Sonic vs gas record filtering granularity

EddyPro removes the **entire record** (all columns) when sonic data is
flagged as bad. Gas data is filtered independently (only the gas column
is set to `error`). FluxIT filters **per instrument** (every VID owned by
the flagged instrument is NaN'd on the bad rows; other instruments are
untouched). For per-VID diagnostic rules and the EP `flag<N>_column`
mapping, see `docs/design/diagnostic-filtering.md`.

### 7f. Amplitude limit NREX reporting

EddyPro does not report per-variable amplitude limit exclusion counts
in the FLUXNET output. `CO2_ABSLIM_NREX`, `W_ABSLIM_NREX` etc. are
always zero even when filtering is active. The actual count can be
derived from `FILE_NR - SONIC_NR` (wind) or `FILE_NR - CO2_NR` (gas).

### 7g. `displacement_height = 0` interpretation

**EddyPro**: treats `displacement_height = 0` in the `.metadata` as
"unset, please estimate" and falls back to a canopy-based estimate
(typically 0.67 × canopy_height).

**FluxIT** (`run.py:422-439`): takes any non-None value at face value,
including 0. Only the absence of the key triggers the
`0.67 × canopy_height` fallback.

**Impact**: if a user copies an EP metadata file verbatim into the FluxIT
metadata and sets `displacement_height = 0`, the two softwares will
use different effective `z − d`, changing the Kaimal cospectrum
normalized frequency and therefore all HF spectral corrections. None
of the canopy-relative quantities (z/L, spectral corrections) will
match.

**Design decision (2026-04-24)**: FluxIT's behavior is deliberate — if the
user writes 0, they mean 0. Silent auto-estimation when zero is
ambiguous ("I don't know" vs "it's actually zero"). Users who want EP's
estimate behavior should omit the key from the FluxIT metadata instead of
writing 0.

**Workaround for comparison**: do not set `displacement_height = 0` in
FluxIT metadata when comparing against an EP run that has the same value.
Either omit the key (FluxIT will fall through to 0.67 × canopy_height) or
set the explicit canopy-based value in both.

### 7h. Default slot-skip threshold (max_lack vs max_missing_percent)

**EddyPro**: `max_lack = 10` (%). If more than 10 % of a slot's
records are lost (to amplitude limits, WD filter, diagnostic flags,
etc.) the entire slot is skipped and all fluxes reported as −9999.

**FluxIT**: `raw.max_missing_percent` defaults to **30** (%). Slots
with up to 30 % missing data are retained and fluxes computed from
the remaining samples.

**Impact**: when any filter (abslim, WD, diagnostics) triggers on a
non-trivial fraction of records, EP will drop slots that FluxIT keeps.
FluxIT's retained slots compute fluxes on fewer samples than the "clean"
fluxes EP would have produced had it not skipped — so the
comparison is not apples-to-apples on those slots.

**Alignment**: set `raw.max_missing_percent = 10` in the FluxIT project
to match EP exactly. Verified on FR-Fon Test 4 (WD filter 20–60°):
with default 30 %, 5 extra slots compared, slope 0.993 and intercept
−43 on FC. With 10 %, FluxIT skips the same 13 evening slots EP skips
and all retained-slot metrics return to R² ≥ 0.99998, slope 1.0026.

**Rationale**: 10 % is a strict operational default; 30 % is the
research-oriented "compute whenever physically possible" default.
Neither is wrong, but E2E comparisons require the same value on both
sides.

---

### 7i. Closed-path molar densities need `wpl_meth=1` for EddyPro to convert them

For a closed-path analyser whose columns are molar densities (the ICOS_npz
stations: `CO2_CONC`, `H2O_CONC` in mmol m-3 with `T_CELL` and `PRESS_CELL`),
EddyPro's "compensate density fluctuations" switch is the point-by-point
conversion to mixing ratios with the cell temperature and pressure
(`point_by_point_to_mixing_ratio.f90`). With `wpl_meth=0` it converts nothing
and publishes the raw density covariance as the flux: on DK-Sor, January 2023,
`FC = 1000 x w/co2_cov` and `FH2O = w/h2o_cov` exactly, 4.5 % (H2O) and 13 %
(CO2, a small flux) away from FluxIT. FluxIT converts a closed-path density to
mole fraction and then mixing ratio at the raw stage
(`convert_gas_mf_to_mr`), whatever `compensate_density_fluctuations` says, so
the two engines are the same experiment only with `wpl_meth=1`. With it, the
six variables agree within 0.15 % on that window. Found 2026-09-13 rehearsing
the ICOS stations for the campaign (`docs/evidence/2026-09-13-vet-fluxit-session.md`).

## 8. Dry molar volume uses sonic temperature instead of air temperature

**EddyPro** (`air_and_cell_parameters.f90:59`, `flux_params.f90:186`):
computes the moist air molar volume as `Va = R × T_sonic / P`, then
derives the dry air molar volume as `Vd = P × Va / p_d = R × T_sonic / p_d`.
For mixing-ratio data, the uncorrected flux is `FC = cov(w, chi) / Vd`.

Because `T_sonic ≈ T_air × (1 + 0.51 × q)`, the Vd used by EddyPro is
inflated by the factor `T_sonic / T_air`, which deflates all scalar
fluxes by the same factor.

**FluxIT** (`thermodynamics.py:333`): computes
`rho_d = p_d / (R × T_air)` using the humidity-corrected air temperature,
then `FC = rho_d × cov(w, chi) / Md`. Equivalent to using
`Vd = R × T_air / p_d`.

**Note on WPL interaction**: when WPL corrections are enabled, EddyPro's
approach is self-consistent — the WPL density terms absorb the humidity
effect on temperature, and the final corrected flux is unaffected. The
discrepancy only manifests with `wpl_meth = 0`.

**Note on Schotanus correction**: the Schotanus (SND) humidity
correction to sensible heat is independent of WPL in both softwares.
EP applies it unconditionally when Ts comes from a sonic
(`fluxes23_rp.f90:155-172`). FluxIT applies it unconditionally as the
`humidity` stage in `fluxes_driver` (`fluxes.py:629`).

**Numerical verification** (DE-Soroe, Gill R3-50 + LI-6262, 300 slots,
mixing-ratio input, all corrections off except double rotation + block
detrend):

| Quantity | Before correction (FluxIT/EP) | After EP × T_sonic/T_air |
|----------|---------------------------|--------------------------|
| FC slope | 1.00460 | 1.00003 |
| FH2O slope | 1.00437 | 1.00003 |
| LE slope | 1.00410 | 1.00001 |
| TAU slope | 1.00038 (unaffected) | — |
| u* slope | 1.00000 (unaffected) | — |

Slot-by-slot correction `EP_flux × (T_sonic / T_air)` reduces the bias
from ~0.4% to ~0.03%. The residual 0.03% is from small differences in
rho_d computation (§4 above).

Mean `T_sonic / T_air` across the dataset: 1.00403, matching the
theoretical prediction `1 + 0.51 × q` with mean `q = 0.0079`.

**Typical magnitude**: proportional to specific humidity. ~0.4% at
temperate summer conditions (q ~ 8 g/kg), ~0.2% in cold/dry conditions,
up to ~0.8% in tropical environments.

**Rationale**: FluxIT uses the physically correct temperature for
density computation. The molar volume of dry air depends on the
thermodynamic temperature of the gas, not the sonic-path-averaged
virtual temperature.

---

## 9. QC test battery vs RFlux `qcStat` (Vitale et al. 2020)

This section is not strictly an *EP* difference — it documents the
parity between fluxit's R-aligned QC battery and the original R
reference implementation RFlux,
which is what EddyPro's QC settings are typically compared against in
ICOS pipelines (Vitale et al. 2020, Biogeosciences 17, 1367–1391).

### What's compared

FluxIT's QC step lives in `src/fluxit/steps/raw/qc_tests/` — a registry
of independent test modules grouped by Vitale et al. 2020 Table 1's
"source of systematic error" categories, plus the per-variable and
per-flux informational metrics emitted by `qcStat`. The verification
test is at
[tests/e2e/qc_compare/](qc_compare/).
It feeds the *same* per-slot DataFrame to both implementations
(fluxit's `output.taps` writes the data entering `run_qc_tests` to a
Feather; the R harness reads that Feather), so any divergence is purely
algorithmic, not data-pipeline-driven.

### Single-slot verification (DE-Geb 2023-06-01T00:00, 36 000 rows)

90 metrics compared (FMR, LGD, LSR, HF5, HF10, HD5, HD10, KID per
flux/variable, M98 per flux, plus qcStat extras Skew, Kurt, KID0,
AL1, DDI, DIP, N0, COV, SADiag).

| Tier (rel_diff) | Count |
|---|---|
| EXACT (< 1e-9) | 54 |
| fp-eq (1e-9–1e-6) | 3 |
| match (1e-6–1e-3) | 27 |
| minor (1e-3–1e-2) | 3 |
| differ (≥ 1e-2) | 3 |
| missing in fluxit | 0 |

**87/90 metrics (96.7 %) match within 1 %; 84/90 (93 %) within 0.1 %.**

### Batch verification (DE-Geb week, 335 slots, 30 150 comparisons)

Run with `python tests/e2e/qc_compare/run_compare.py --batch`. ~13 min
total (7 min fluxit + 5.6 min R).

| Tier (rel_diff) | Count | Share | Cumulative |
|---|---|---|---|
| EXACT  (< 1e-9) | 18 882 | 62.6 % | 62.6 % |
| fp-eq  (< 1e-6) |    908 |  3.0 % | 65.6 % |
| match  (< 1e-3) |  8 686 | 28.8 % | 94.4 % |
| minor  (< 1e-2) |  1 248 |  4.1 % | 98.6 % |
| differ (≥ 1e-2) |    426 |  1.4 % | 100 % |

**94.4 % of all slot-metric pairs match within 1e-3; 98.6 % within 1 %.**

**57 of 90 metrics match on every one of the 335 slots** (no
minor/differ anywhere): all FMR, LGD, LSR (3/4), HF10, KID, Skew,
Kurt, KID0, AL1, DIP, N0, COV, SADiag — i.e. every test that
doesn't depend on histogram-bin convention or 5σ/10σ threshold
boundary precision is bit-stable across a full week.

The remaining 33 metrics' worst-case rel_diff distribution per group:

- **DDI**: U/V/W up to ~60 %, T_SONIC up to ~59 %, CO2 up to ~94 %,
  H2O up to ~60 %. Not algorithm — R's `hist(breaks="FD")` runs the FD
  width through `pretty()` and on some slots picks step=2 vs fluxit
  picking step=5 (or vice versa). FluxIT's port matches on 166–298 of
  335 slots per variable.
- **HD5/HD10/HF5/HF10**: mostly off-by-one in 5σ/10σ exceedance counts
  (29/79 differ rows are exactly ±1) caused by tiny precision drift in
  `Qn(d1)` at the threshold; rel_diff inflated when the reference
  count is single-digit.
- **M98**: always < 2.5 % across all 335 slots; max absolute change
  0.115 units — well below the Vitale et al. 2020 thresholds of 2 / 3, so
  never affects the SevEr/ModEr/NoEr classification.

See `tests/e2e/qc_compare/out_batch/{comparison,summary}.csv` for the
full per-slot tables.

### Known design choices that required adaptation

R's `qcStat` was written for raw-unit EC data (CO2 in µmol/mol, H2O in
mmol/mol, T in K, W in m/s) and hardcodes two raw-units constants:

- `replace_repeats(tol = 1e-3)` — flags `|Δx| < 1e-3` as an
  instrument-resolution-level repeat (used by HD5/HD10/KID).
- `qn_clamped(... , floor = 0.01)` — floors the Qn scale estimate at
  0.01 (used by HF5/HF10/HD5/HD10).

FluxIT harmonises gas concentrations to mol/mol at ingest. Hardcoding
R's literal `1e-3` / `0.01` would make every gas sample look like a
repeat (and zero out HF/HD counts). FluxIT maps these constants
per-variable in `qc_tests/_common.py` to the SI-scale equivalent:

| Variable | R unit | factor | SI repeat tol | SI Qn floor |
|---|---|---|---|---|
| U, V, W | m/s | 1 | 1e-3 | 0.01 |
| T_SONIC | K | 1 | 1e-3 | 0.01 |
| CO2 mixing-ratio / mole-fraction | µmol/mol → mol/mol | 1e-6 | 1e-9 | 1e-8 |
| H2O mixing-ratio / mole-fraction | mmol/mol → mol/mol | 1e-3 | 1e-6 | 1e-5 |
| CH4, N2O | nmol/mol → mol/mol | 1e-9 | 1e-12 | 1e-11 |

Numerically equivalent to running R on raw-unit data.

`COV(W, scalar)` is reported in fluxit's SI internal units
`(m/s)·(mol/mol)`; the verification harness multiplies by the unit
factor before comparing to R, so the reported `rel_diff` reflects
algorithm divergence rather than unit choice.

### Output label scheme (R-aligned, distinct from EP labels)

- Per-flux QC: `<FLUX>_<METRIC>_STAT` where `FLUX ∈ {H, Fc, LE, TAU}`.
  Examples: `H_FMR_STAT`, `Fc_M98_STAT`, `LE_LSR_STAT`, `TAU_N0_STAT`,
  `H_COV_STAT` (= COV(W, T_SONIC)).
- Per-IPT-variable QC: `<COL>_<METRIC>_STAT` where COL is the fluxit
  internal column name. Examples: `U_HF5_STAT`, `T_SONIC_KID_STAT`,
  `CO2_MIXING_RATIO_SKEW_STAT`.
- Slot-level: `SA_DIAG_ZERO_COUNT`.

These labels are **not** compatible with EP's QC output columns
(EP uses Mauder & Foken 2004 / Foken 2012 conventions); see
`tests/e2e/qc_compare/README.md` for the full mapping table.

---

## 10. Block-averaging high-pass transfer function: applied once (FluxIT) vs twice (EddyPro)

**EddyPro**: for a covariance `w'x'`, attenuates the cospectrum by the *square*
of the block-averaging high-pass transfer function (HP²).

**FluxIT**: applies it once, at the covariance level.

**Effect**: FluxIT is physically correct; this is an EddyPro bug. The difference
is small but systematic, and grows with the size of the low-frequency
correction. EddyPro reads high on H and TAU by ~0.2% (median) to ~2% (tall
tower, low wind, stable stratification).

### Where it comes from

EddyPro builds the system transfer function for a variable *pair* in
`bpcf_aux_subs.f90::BandPassTransferFunction`, which multiplies every component
for **both** members of the pair:

```fortran
BPTF%BP(varout) = LP(var1)%dsonic * LP(var2)%dsonic
                * LP(var1)%wsonic * LP(var2)%wsonic
                * ...
                * BPTF%HP(var1)   * BPTF%HP(var2)
```

`AnalyticHighPassTransferFunction` is called separately for `u`, `w` and `ts`
(`bpcf_anemometric_fluxes.f90:86-92`), so for `w_ts` the product contains
`HP(w)·HP(ts)` = **HP²**.

Doing this for the *low-pass* terms is correct: sensor dynamic response, path
averaging and sensor separation are genuine convolutions applied independently
to each signal, so `S_wx(f) → Co(f)·H_w(f)·H_x(f)`. When both signals come from
the sonic (as for `w'Ts'`) that legitimately yields `H_sonic²`, and FluxIT
reproduces it as `sonic_TF ** 2`.

Doing it for the *high-pass* is not correct. Block averaging removes the mean
computed **from the same record**, so it is a projection, not a stationary
filter, and it cannot be decomposed into two independent per-signal filters. The
exact finite-record algebra is

    (1/T)∫ x'y' dt  =  (1/T)∫ xy dt  −  x̄·ȳ

whose expectation is

    cov_measured = ∫ Co(f)·[1 − sinc²(πfT)] df

i.e. the high-pass enters the covariance **once**. The familiar expression
`1 − sin²(πfT)/(πfT)²` (Kaimal et al. 1989; Moncrieff et al. 2004) *is already*
the covariance-level transfer function — it is not a per-signal amplitude term
to be squared. Treating mean removal as a per-signal filter would instead give
`|1 − W(f)|² = 1 − 2·Re W + |W|²`, which is a different and also incorrect
expression.

### Numerical confirmation

Monte-Carlo over 400 independent 30-min blocks of correlated red-noise series
(20 Hz), comparing the covariance retained after block averaging against each
candidate transfer function:

| Quantity | Value |
|----------|-------|
| Observed covariance retention | **0.90209** |
| Predicted, HP applied once `[1 − sinc²]` | **0.90395** (err 0.0019) |
| Predicted, HP applied twice `[1 − sinc²]²` | 0.87646 (err 0.0256) |

Applying it once matches to 0.2%; twice is an order of magnitude worse.

### Magnitude of the divergence

Running FluxIT's own transfer-function code on EddyPro's exact per-slot inputs
(z−d, U and averaging interval taken from EP's full-cospectra headers; z/L from
its FLUXNET output), squaring the high-pass reproduces EddyPro's `H_SCF`
*exactly* — flat 1.0000 across the whole range — confirming that this single
term accounts for the entire discrepancy. EddyPro therefore over-corrects H by:

| EP `H_SCF` band | EddyPro over-correction |
|-----------------|-------------------------|
| 1.000 – 1.010   | +0.16%                  |
| 1.010 – 1.020   | +0.52%                  |
| 1.020 – 1.040   | +0.95%                  |
| 1.040 – 1.100   | +2.01%                  |

The error scales with the size of the low-frequency correction, so it is
negligible at short towers and largest for tall towers, low wind speed and
stable stratification. At FR-Fon (z−d up to 36.8 m) it produces a visible upward
bow in an `H_SCF` EddyPro-vs-FluxIT scatter plot; across the 30-site Moncrieff97
validation set — mostly shorter towers — it stayed inside the ~1% agreement
envelope and was not detectable.

### Which fluxes are affected

- **H and TAU — always.** `bpcf_anemometric_fluxes.f90` runs for every
  processing method, before and independently of the `hf_meth` selection, and
  calls `BandPassTransferFunction` for both `w_ts` and `w_u`.

- **Gases under `moncrieff_97`, `horst_97`, `ibrom_07` — yes.**
  `AnalyticHighPassTransferFunction` is called for `w` *and* for each gas, so
  the gas band-pass also carries `HP(w)·HP(gas)` = HP².

- **Gases under `fratini_12` — not affected.** The gas `BPTF` is initialised to
  1 and only the in-situ low-pass is set (`bpcf_fratini_12.f90:118`, comment:
  *"Combined TF (actually only low-pass insitu)"*), so `HP(w)·HP(gas)` = 1. The
  high-pass does appear in the deconvolution of the measured `w'Ts'` cospectrum,
  `H_theor = H_meas / hBPTF%BP(w_ts)`, where `hBPTF%BP` contains HP² — but it
  **cancels**: the deconvolution TF appears in both the numerator and the
  denominator of `BPCF = ∫Co_theor / ∫Co_theor·LP_gas`, and the high-pass acts in
  the band where `LP_gas ≈ 1`. Measured on 271 FR-Fon slots, the CO2 BPCF
  computed with HP¹ versus HP² in the deconvolution differs by **1.00001
  (+0.00%)**. The double-count has no effect on gas fluxes under Fratini12; it
  matters only where the high-pass *is* the correction — H and TAU. (An earlier
  revision of this note claimed the HP² deconvolution propagated into LE and FC
  with opposite sign; the measurement above refutes it. The gas high-pass is a
  separate divergence — see §11.)

**Rationale**: FluxIT applies the high-pass once, at the covariance level, which
is the physically correct treatment. We therefore accept a permanent, documented
divergence from EddyPro for H and TAU of roughly +0.2% (median) to +2% (tall
tower, large corrections), with EddyPro reading high. This should **not** be
"fixed" by matching EddyPro.

### Verified as matching (for reference)

Everything else in the H path is identical between the two codes, checked line
by line against both sources:

| Element | Status |
|---------|--------|
| Runs before/independently of `hf_meth` | matches |
| Frequency grid — EP `nseconds = 7200` hardcoded → 1/7200 … 10 Hz, 500 log points; FluxIT `_resolve_freq_grid` defaults | matches |
| Kaimal/Moncrieff97 coefficients (0.284/6.4, 2.34·A^−1.1, 12.92/26.7/1.375, 4.378/3.8/2.4, 20.78/31/1.575, 12.66/9.6/2.4) | byte-identical |
| Sonic dynamic response `1/√(1+(2πfτ)²)` | identical |
| Sonic path averaging `(2/x)[1+e^−2x/2 − 3(1−e^−2x)/4x]`, `x = πfL/U` | identical |
| Block-average HP formula `1 − sin²(πfT)/(πfT)²` | identical |
| Integration — linear `df`, clipped to `[1/5000, 100]` Hz | identical |
| Instrument specs — both take vpath 0.125 m, τ 0.020 s from their **model registry** (EP `retrieve_sensor_params.f90:48-52`), overriding the metadata's 1.0 m / 0.1 s | matches |
| Geometry — `d = 0.67 × canopy_height`, canopy from the **dynamic** metadata | matches; verified per slot, z−d median 21.570 m and range 18.64–36.80 m on both sides, r = 0.999979 |

Data the H correction depends on: `z` (static), `d = 0.67 × canopy` (dynamic,
daily), `U` and `z/L` per slot, sonic `vpath_length` and `τ` from the model
registry, averaging period, detrending method. It does **not** depend on air
temperature (which enters only the IRGA branch of
`AnalyticLowPassTransferFunction`) or on acquisition frequency (computed but
unused in the block-average branch).

---

## 11. Block-averaging high-pass correction on gas fluxes: FluxIT applies it, EddyPro does not

**EddyPro**: under `fratini_12`, applies no block-averaging high-pass correction
to the CO2 and H2O fluxes, while correcting H and TAU for exactly that loss.

**FluxIT**: applies the block-averaging high-pass to gas fluxes as well.

**Effect**: real in code, but numerically negligible at 30-minute averaging —
under 0.1 % at the 99th percentile across five ICOS sites. FluxIT is the
defensible side; the divergence should **not** be used to explain gas-flux
differences at these sites.

### Where it comes from

Traced through `bpcf_bandpass_spectral_corrections.f90`: `BPCF_AnemometricFluxes`
(line 83) is called unconditionally — that is where **H and TAU** get their
high-pass. For gases the `case('fratini_12')` branch (line 170) calls only
`BPCF_Fratini12` (then an optional Horst–Lenschow ADDCF).
`BPCF_OnlyLowFrequencyCorrection` exists but is wired only into the
`hf_meth='none'` branch (line 124), so Fratini12 bypasses it.

Inside `bpcf_fratini_12.f90` the analytic high-pass (lines 166–170) is applied
only to `hBPTF`, and only for `w` and `ts`:

```fortran
if (EddyProProj%lf_meth == 'analytic') then
    call AnalyticHighPassTransferFunction(nf, size(nf), w,  ... hBPTF)
    call AnalyticHighPassTransferFunction(nf, size(nf), ts, ... hBPTF)
end if
```

`hBPTF` only deconvolves the reference cospectrum (lines 174–179). The gas
transfer function `BPTF` (lines 119–122) is experimental IIR plus analytic
**low-pass** — it never receives the high-pass — so
`SCF_gas = ∫Co_ref / ∫(Co_ref·LP_gas)`, low-pass only. The asymmetry (H/TAU
corrected, gases not) looks like an omission — the routine exists, it is just not
invoked on this path — but the code carries no comment either way.

FluxIT instead derives one HPCF from the detrending method and multiplies it into
every entry of `scf[w_key]` — H, TAU, CO2 and H2O alike
(`spectral_corrections.py:1102-1109`). `lf_method` is set to `analytic` by ep2fluxit
whenever EddyPro has `lf_meth=1` (the ICOS default).

### Measured magnitude

HPCF over 600 (wind speed, stability) combinations per site — each site's own
`z−d`, a Kaimal scalar cospectrum, the block-average TF, 1800 s averaging:

| Site   | z−d (m) | HPCF p50 | p95    | p99    | max        |
|--------|---------|----------|--------|--------|------------|
| FR-Fon | 18.9    | 1.0000   | 1.0003 | 1.0010 | 1.0040     |
| FR-Pue | 7.8     | 1.0000   | 1.0001 | 1.0004 | 1.0061     |
| IT-BCi | 1.6     | 1.0000   | 1.0000 | 1.0001 | 1.0002     |
| IT-Ren | 16.9    | 1.0001   | 1.0010 | 1.0038 | **1.0177** |
| FI-Sii | 3.0     | 1.0000   | 1.0001 | 1.0006 | 1.0017     |

At 30-minute averaging the block-average cutoff (1/1800 ≈ 5.6 × 10⁻⁴ Hz) sits one
to two decades below the cospectral peak, so almost no flux resides there. The
correction only becomes material for a tall tower in persistently calm air
(IT-Ren's 1.8 % maximum) or for a shorter averaging period, where the cutoff
moves toward the peak.

### Assessment

FluxIT's behaviour is the defensible one: a 30-minute block average attenuates a
scalar covariance exactly as it does a kinematic heat flux, so there is no
physical reason to correct H and not CO2 — EddyPro's asymmetry is internally
inconsistent. Keep the high-pass on gas fluxes. But at 30-minute averaging the
divergence is worth essentially nothing; any residual gas-flux discrepancy of a
percent or more has another cause. (§10 is the same block-average high-pass on
H/TAU, in the opposite direction — EddyPro applies it twice there.)

*An earlier version of this section attributed a ~1–2 % gas-SCF offset to this
term (an FC_SCF/LE_SCF-vs-HPCF table with a "~1.5× second term"). That was
inferred, not measured, and is withdrawn: the per-site magnitudes above,
computed from each site's own geometry and conditions, are all under 0.1 % at
p99.*

---

## 12. Resolved non-difference: EddyPro's ensemble output is one bin short of its fit

**This is not a difference. It is written up so the next person comparing the
two ensemble files does not re-derive it as one.**

EddyPro's spectral-assessment output file ends one log bin below FluxIT's — with
50 bins at 20 Hz, EddyPro's file stops at the bin centred 7.489 Hz (45 bins)
while FluxIT keeps the (8.220, 10] bin centred 9.110 (46 bins). From the output
files alone this looks like the two codes integrating different frequency
ranges.

They are not. EddyPro **prints** one bin fewer than it **fits**:

- **writer** — `src_fcc/output_spectral_assessment_results.f90:75`
  `il: do i = 1, nbins - 1` — the printed loop stops one short.
- **fitter** — `src_fcc/fit_tf_models.f90:192` (`LongSpectraLength`) and `:238`
  (`UnbinSpectra`), both `do bin = 1, nbins` — the fit consumes every bin,
  topmost included.

So the topmost bin is present in the arrays the transfer-function and
high-frequency-noise fits run over, and absent only from the printed file.
Both codes integrate the same band; FluxIT's full-band behaviour is correct and
is now the only behaviour.

### History (why this entry exists)

A `band = full | eddypro` switch was briefly added to FluxIT (and defaulted to
`eddypro` in `ep2fluxit`) on the mistaken premise that the one-bin output difference
was a fit-band difference. It was removed once the loops above were read.
Turning it on made CO₂ cut-off parity *worse*, not better — the strongest
practical confirmation the premise was wrong:

| site | FluxIT `full` | FluxIT `eddypro` | EddyPro | gap `full` | gap `eddypro` |
|---|---|---|---|---|---|
| FR-Pue | 1.22 | 1.068 | 1.30 | −6 % | −18 % |
| FR-Fon | 1.36 | 1.207 | 1.46 | −7 % | −17 % |
| IT-Ren | 1.25 | 1.100 | 1.46 | −14 % | −25 % |

### Open observation (no action taken)

That ~12 % swing came from dropping a **single** bin out of 46, and not through
the TF fit — that runs over 0.005–2 Hz, far below the 7.5–9.1 Hz bin. It acted
entirely through the **high-frequency noise fit**, which runs from `hfn_fmin`
to the highest available frequency and is subtracted before the TF fit. A noise
floor that sensitive to its single topmost point is worth examining on its own;
flagged here so the observation is not lost with the switch.

---

## 13. Evapotranspiration: the density of water

FluxIT converts the water-vapour flux to evapotranspiration with
$\rho_w = 997$ kg m⁻³, liquid water at 25 °C (`constants.RHO_WATER`):

$ET = F_{\mathrm{H_2O}}\,M_{\mathrm{H_2O}} / \rho_w \times 3.6\times10^{6}$ mm h⁻¹,

the same density `ET_UNCORR`, `ET_RANDUNC_HF` and `SET_SINGLE` use. EddyPro
writes `ET = h2o * h2o_to_ET` with `h2o_to_ET = 0.0648` for a water flux in
mmol m⁻² s⁻¹, which is $M_{\mathrm{H_2O}} \times 3.6 / 1000 = 0.064854$
truncated to three significant figures. For the same water flux FluxIT's ET is
larger by:

| source | factor |
|---|---|
| density, 1000 / 997 | 1.00301 |
| truncation, 0.064854 / 0.0648 | 1.00083 |
| **total** | **1.00384** |

LE is unaffected; it does not involve the density of liquid water. ET was not
part of the comparison campaigns: FluxIT did not write a corrected `ET` until
2026-09-13 (`2de69d9`).

---

## 14. Random uncertainty of a gas flux measured as a molar density

FluxIT computes the Finkelstein & Sims (2001) error on the covariance the flux
is computed from, and scales it the way the flux is scaled: by the dry-air
molar density for a mixing ratio, by the moist-air molar density for a mole
fraction, and not at all for a molar density, whose covariance is already a
flux (`output_fluxnet.derive_random_uncertainty`). Until 2026-09-13 every gas
was multiplied by the dry-air molar density, whichever column the error was
computed on.

US-Jo3, 336 half-hours from 2021-11-20: an LI-7500DS open path whose archives
declare CO2 and H2O as `molar_density`. FluxIT against EddyPro's full output
for the same week, median (p1 to p99):

| column | before | after |
|---|---|---|
| `FC_RANDUNC_HF` | 1.000 (0.860 to 1.068) | 0.0229 (0.0198 to 0.0244) |
| `FH2O_RANDUNC_HF` | 1.000 (0.933 to 1.080) | 0.0229 (0.0215 to 0.0247) |
| `H_RANDUNC_HF`, `TAU_RANDUNC_HF` | 1.000 | 1.000 |

The fluxes did not change. FluxIT used to agree with EddyPro because both
carry the extra factor: FluxIT's old value is its new value times the dry-air
molar density (ratio 1.000000 from p1 to p99), and EddyPro's is FluxIT's new
value divided by EddyPro's own `air_molar_volume` (median 1.0036).

The new value is the right one. The error computed directly from the stored
series of six of those half-hours, with the density in mol m⁻³, is 0.012 to
0.080 µmol m⁻² s⁻¹ for integral scales of 1 to 20 s; FluxIT's new median is
0.11. EddyPro reports a median of 4.8 µmol m⁻² s⁻¹, 16.5 times the median
|FC|, while its H and TAU errors are 0.16 and 0.15 of their fluxes.

Where EddyPro applies the factor was not located. Its Level 0 code scales a
`molar_density` CO2 error by 10³ only (`fluxes0_rp.f90:101-112`) and leaves an
H2O one unscaled (`:152-157`), and its point-by-point conversion to mixing
ratios returns at once for an open-path H2O analyser
(`point_by_point_to_mixing_ratio.f90:57-58`). The factor observed is what its
`mole_fraction` branch applies, a division by the molar volume (`:129-144`,
`:158-173`).

---

## 15. Open-path water flux: EddyPro recomputes E with the humidity-corrected H

**Status:** documented divergence, small, closed path unaffected; isolated
2026-09-13 (`tests/e2e/isolate_open_path_h2o.py`).

Two loops through the same pair of corrections, closed in a different order.

*The water flux.* EddyPro computes the open-path water flux twice
(`fluxes23_rp.f90`): Level 2 with the raw sonic sensible heat, then Level 3
again with the humidity-corrected (and spectrally corrected) H, and Level 3
is what it publishes as FH2O, LE and ET and what enters the CO2 dilution
term. FluxIT computed it once, with the raw H (`fluxes._matter_wpl`, stage
`wpl_h2o`), and fed that value to the humidity correction of H and to the
other gases; since 2026-09-14 it iterates the two corrections to their joint
solution (`fluxes.h2o_humidity_fixed_point`: a handful of passes until E and
H move by less than 10⁻⁹), so the published E is Webb's with the published H
and the published H is corrected with the published E. EddyPro's is still
one pass from the other end.

*The sensible heat.* EddyPro's humidity correction of H (van Dijk et al. 2004
eq. 3.53, `fluxes23_rp.f90:162-164`) subtracts
$\rho c_p\,\alpha\,\bar T_s\,E_0/\rho_a + \rho c_p\,\alpha\,\bar q\,\overline{w'T_s'}$
with $E_0$ its **Level 0** water flux, the raw density covariance, whatever
`wpl_meth` says. FluxIT divides $\overline{w'T_s'} - 0.51\,\bar T\,\overline{w'q'}$
by $1 + 0.51\,\bar q$ (Kaimal & Gaynor 1991; the subtraction is its first-order
expansion) with $\overline{w'q'}$ from the **WPL-corrected** water flux, the
turbulent flux the sonic actually sees. With the Webb correction off both
engines use the raw water flux and H agrees to 1e-5; with it on, over a dry
surface, the Webb terms are a sizeable part of E and the two H differ.

Measured on US-Jo3 (LI-7500DS, semi-arid, 882 slots, both engines with the
Webb correction on, FluxIT at `0a470dc`): LE slope 1.00181, FH2O 1.00207,
H 0.99843, FC 0.99971 (`docs/evidence/2026-09-13-vet-fluxit-session.md`).

**Isolation.** `tests/e2e/isolate_open_path_h2o.py` rebuilds EddyPro's H, FH2O
and LE from FluxIT's own uncorrected fluxes and thermodynamics (`H_UNCORR`,
`FH2O_UNCORR`, `TA_USED`, `PA_USED`, `H2O`, `AIR_RHO_CP`, `T_SONIC`,
`W_T_SONIC_COV`) in EddyPro's order and regresses EddyPro's published values
on the rebuilt ones. US-Jo3 `test2_wpl`: H 1.00000 (intercept 0.0001 W m⁻²),
FH2O 1.00023, LE 1.00023, R² 1.00000 for all three; the plain regressions were
1.00157, 0.99793 and 0.99819. The 2.3e-4 left on the water flux is §4
(EddyPro's partially recomputed $\rho_w$, $\rho_d$). With `wpl_meth=0`
(`test1_minimal`) the same rebuild gives 1.00000, 1.00023, 1.00023. Those
numbers describe FluxIT's single pass at `0a470dc`. With the joint solution
(2026-09-14) the water flux lands on EddyPro's: US-Jo3 FH2O 0.99992 and LE
0.99966 (§16), EILAT FH2O 1.00002 and LE 0.99975, so EddyPro's Level-3 E and
the fixed point agree to 10⁻⁴. What remains is the sensible heat: EddyPro
corrects it with the raw density covariance, FluxIT with the true water flux,
and H is 0.99845 at US-Jo3 and 0.99289 at EILAT, the gap growing with the
share of E that the Webb terms are. The rebuild still reproduces EddyPro's
order from FluxIT's uncorrected fluxes (H 1.00000 and 1.00007 on those two
runs), so it stays the isolation of this section.

## 16. Latent heat: the molar mass of water

**Status:** documented divergence, constant, every site.

Both engines turn the water flux into a latent heat flux with the same
latent heat of vaporisation, $\lambda = (3147.5 - 2.37\,T_a) \times 10^3$
J kg⁻¹ (`flux_params.f90:336`, `thermodynamics.py:480`), times the molar mass
of water. EddyPro's is 18.02 g mol⁻¹ (`m_common_global_var.f90:172`), FluxIT's
18.01528 (`species.ini`). FluxIT's LE is therefore lower than EddyPro's by the
factor 18.01528 / 18.02 = 0.999738 for the same water flux, so the LE slope
sits 2.6 × 10⁻⁴ below the FH2O slope at every site, whatever else differs:

| workspace | FH2O slope | LE slope | LE / FH2O |
|---|---|---|---|
| DK-Sor, ICOS week (`icos_DK-Sor_test1_minimal`) | 1.00151 | 1.00125 | 0.99974 |
| DE-Geb `test1_minimal` | 1.00286 | 1.00260 | 0.99974 |
| FR-Fon `test1_minimal` | 1.00252 | 1.00226 | 0.99974 |

The remaining FH2O slope on those closed-path runs is §8; after its
$T_s / T_a$ correction (`tests/e2e/isolate_dry_volume.py`) FC and FH2O return
to 1.0000 ± 0.0001 and LE to 0.9997-0.9998, this factor.

---

## 17. LI-7700 methane: EddyPro's spectroscopic multipliers

**Status:** documented divergence, attributed by magnitude, not isolated.

For a CH4 flux from a LI-7700 EddyPro multiplies the raw covariance and both Webb terms
by the analyser's spectroscopic factors A, B and C (`fluxes23_rp.f90:597-615`,
`multipliers_7700.f90`, McDermitt et al. 2011): A is a key factor read from a table in
equivalent pressure and temperature, B and C carry collision-broadening terms in the
water mole fraction. FluxIT applies the plain Webb correction (`fluxes._matter_wpl`,
the same form as for any open-path gas) and no multiplier.

Measured on US-MBP (CSAT3 + LI-7500A + LI-7700, 10 Hz, June 2023, 672 slots, both
engines with the Webb correction and no spectral correction): FCH4 slope 1.02929
(FluxIT on EddyPro), intercept −1.8 nmol m⁻² s⁻¹, R² 1.00000, against 1.00035 for
FC over the same slots. A 3 % factor is what the LI-7700 manual's table gives for A near
20 °C and 98 kPa. The multiplier tables were not ported, so the attribution rests on the
magnitude; the port is the isolation, and the implementation, if wanted (NEXT.md).

---

## Differences from EddyPro found in the 35-site campaign

Established across all 35 ICOS sites, 2024, fluxit `7d4215d` against EddyPro
(`DATA_TEST_Fluxit` outputs). Each entry states the mechanism, the evidence, and
which code is correct. Where EddyPro is wrong, the difference is documented
rather than reproduced.

### C1. Degraded-covariance contamination in EddyPro's Ibrom fit

**EddyPro is wrong. fluxit is unaffected.**

#### Mechanism

EddyPro fits the Ibrom correction-factor model
`CF = c1·u/(c2 + f_co) + 1` by Levenberg-Marquardt on the raw covariance form
(`src_common/fcn.f90:94`):

```fortran
fvec = yFit - (c1 * u/(c2 + fc) + 1) * zzFit
```

The residual is **absolute**, in covariance units, so each slot's weight in the
least-squares scales with its covariance squared. Its only protection is
`QuickDespiking` (`src_fcc/correction_factor_model.f90:85`) — a single
non-robust 3.5σ pass whose σ is itself set by the outliers it is meant to remove.
At UK-AMo that gives a rejection window of ±902 K m s⁻¹ against a typical
covariance of 0.022, so essentially nothing is discarded. The routine is tagged
`\deprecated` in the source but is still called.

#### Evidence

EddyPro's published `W_T_SONIC_COV_IBROM` contains physically impossible values
at every site. Fraction of slots where EddyPro is ≥10× fluxit's value for the
same half-hour:

| site | contaminated | EddyPro max | fluxit max |
|---|---|---|---|
| UK-AMo | **4.51 %** | 2.5e4 | 4.0 |
| SE-Svb | 2.30 % | 5.5e4 | 13.9 |
| SE-Deg | 1.92 % | 9.3e4 | 11.6 |
| SE-Nor | 1.29 % | 9.9e3 | 2.4 |
| FR-Pue | 1.06 % | **3.8e5** | 1.4 |
| 30 others | 0.01–1.00 % | — | — |

The bulk of the record agrees per slot to 0.1 % (median FluxIT/EP = 1.00000,
p99 = 1.0026) and the Fl ratio is 1.0000 at all nine cut-offs, so this is a tail
of corrupt slots, not a methodological difference.

#### Consequence

Only reaches the fluxes where corrections are large enough to amplify it. At
UK-AMo — median LE_SCF 2.97, the highest in the campaign — EddyPro's fitted
parameters give CF = 2.70 at fc = 0.1 Hz against fluxit's 1.52, producing
**NEE −31.4 %** and **LE −11.8 %**. SE-Svb, SE-Deg and SE-Nor carry comparable
contamination but mild corrections, and agree within 1–3.3 %.

#### Verification performed

Reconstructing both fits from published inputs reproduces each side's own
published parameters exactly at BE-Bra (EddyPro 0.47432/0.96033 against its
published 0.47431/0.96023). Crossing the inputs shows the divergence follows the
covariances and is untouched by wind speed or stability.

### C2. Sonic humidity correction: which transfer function

**EddyPro is wrong. fluxit is correct.**

#### Mechanism

Sensible heat from a sonic requires `w'T' = w'Ts' − 0.51·T·w'q'`. The two
covariances have very different spectral attenuation: sonic temperature has no
tube and negligible separation loss (SCF ≈ 1.01), while closed-path water vapour
is heavily and RH-dependently attenuated (SCF 1.05–2.5 across these sites). Each
must therefore carry **its own** transfer function before they are summed.

EddyPro (`src_fcc/fluxes23.f90:162-164`) subtracts the humidity term using
`Flux0%E` — the Level 0 water-vapour flux, before spectral correction — and then
applies the **sonic** factor to the whole sum (`:185-187`):

```fortran
Flux3%H = Flux2%H * BPCF%of(w_ts)
```

so its humidity term is scaled by `SCF_wT` where it should be scaled by
`SCF_wq`, under-correcting it by the ratio of the two.

fluxit applies each factor to its own covariance, which is the correct procedure.

#### Evidence

The difference appears as a dependence of ΔH on LE — coefficient −0.0097,
negative at 34 of 35 sites. Predicting it per site as
`−0.060·(SCF_wq/SCF_wT − 1)` gives **r = +0.926 across 34 sites**, with the
ratio spanning 1.04 (DE-Tha) to 2.17 (FR-Lus). Observed amplitude is about half
the prediction; the remainder is fluxit's own missing `1/(1+0.51·q̄)` denominator,
worth ~0.35 % of H in the opposite direction (fixed separately — see below).

#### Note

EddyPro's second term, `− ρcp·α·Q̄·cov(w,ts)`, is the first-order expansion of
that same denominator, not an independent physical effect. EddyPro uses mean
**sonic** temperature in the humidity term where the derivation gives ambient
temperature; that is a second-order error worth ~0.04 % of H, and EddyPro carries
the ambient version commented out at `fluxes23.f90:166` as "alternative".

*fluxit fix (separate from the EddyPro difference above): the sonic humidity
correction now divides the numerator by `1 + 0.51·q̄` (Kaimal & Gaynor 1991),
which it previously omitted — H was ~0.35 % too high. The numerator (each
covariance with its own SCF) is unchanged; `T̄` is ambient (`TA`), already
correct.*

### C3. EddyPro's published fluxes carry the same corrupt slots

**EddyPro is wrong. Affects any statistic computed from its output.**

The contaminated half-hours are not confined to the spectral bookkeeping — they
are the same slots in the flux output. Overlap between "bad covariance" and
"bad H" slots is 70–95 % with 14–89× enrichment over chance (UK-AMo 91 %/17×,
FR-Pue 87 %/89×, FI-Hyy 95 %/72×).

At UK-AMo, EddyPro's H sums to **−1.7e7 W m⁻²** and its regression slope collapses
to −0.001 unless those slots are removed. Sensible heat is **not assessable** at
SE-Sto, SE-Svb and SE-Deg, where the two codes' H sums differ in sign
(SE-Sto: EddyPro +5579, fluxit −1816 W m⁻²).

Any comparison against EddyPro output must apply a plausibility filter first.

### C4. Degraded covariances: the IIR frequency offset (closed)

**EddyPro is wrong; fluxit reproduces it in `eddypro` mode only.**

EddyPro computes `iir = 1/sqrt(1 + (nf/f_co)²)` and multiplies it against
`Cospectrum(j)` for `j = 1..N/2`, but `Cospectrum(1)` is DC while `nf(1) = fs/N`,
the first non-zero frequency. Every bin is therefore weighted by the *next*
frequency's transfer function. Invisible at high cut-offs, growing as the cut-off
falls: 4.94 % error at 0.004 Hz.

Fixed under the `eddypro` compatibility behaviour and labelled as a reproduced
bug (`onboard_products.compute_degraded_covariances`, gated by `compatibility.mode
= eddypro`). After the fix the Fl ratio is **1.0000 at all nine cut-offs**.

### C5. Unadjudicated: residual NEE and LE offsets

**Not yet established which code is correct. Outstanding work.**

- **NEE ≈ −4 %** at NL-Loo, CZ-Lnz, DE-HoH, NO-Hur
- **LE +2 to +7 %** at DK-Sor, FR-Bil, IT-Cp2

At these sites everything upstream matches: raw covariances agree at slopes
0.997–1.000 (H₂O 1.0000, R² 1.00000), uncorrected fluxes at 1.001–1.005, and time
lags are identical in 88–94 % of slots with median difference 0.0000 s. The
cut-off frequencies agree (26 of 29 resolved sites within 5 %, median FluxIT/EP
0.9973) and the Ibrom parameters agree to three significant figures.

So both offsets are created **inside the spectral correction**, with everything
that feeds it matching. Two further constraints:

- `H_SCF` agrees to 0.06 %, so the high-pass term is not involved — sonic
  temperature receives essentially only that term. The divergence is in the
  low-pass gas correction.
- The difference is **one-sided**: p05 of FluxIT/EP is 1.0000 at every site, so
  fluxit never corrects *less*, only sometimes more.
- The excess scales with effective height (ρ = +0.77 for NEE, +0.81 for LE
  against z−d) and **not** with sensor separation over height (ρ = −0.78, −0.71),
  which rules out the Horst-Lenschow / ADDCF term.

Water-vapour cut-offs agree within 10 % for 146 of 257 RH-class pairs, with the
failures concentrated in the humid classes (RH 70–90: median FluxIT/EP 1.19–1.26)
where each class is fitted on only a few dozen spectra.

*Related trap (established during this campaign, not itself an EddyPro
difference): the stored `h2o_fc_model` in `spectral_assessment.json` extrapolates
to implausible cut-offs at high RH (DK-Sor: `fc(RH 90 %) = 2.7e-5 Hz`), because
`FcRhModel.eval` clamps to `fc_max_rh` only on the `log_lnis` endpoint-guard path
— the `eddypro` fit leaves it unset. The model **is** consumed at runtime
(`_get_fratini_fc` for H₂O), but the garbage `fc` drives the direct BPCF out of
the sorbing bounds `(0.8, 20)`, so the slot falls back to Ibrom and the flux stays
plausible. So the coefficients are a trap for a naive reader, not a live flux
bug; a universal `fc_max_rh` clamp would fix the trap but would flip those exact
humid-RH slots from ibrom→direct, i.e. it intersects the open item above — left
for that adjudication rather than changed blind.*

### Method notes for anyone repeating this

**Cumulative percentages are unreliable and should not be the primary evidence.**
`(ΣFluxIT − ΣEP)/|ΣEP|` divides by a sum that has already largely cancelled between
day and night. The ratio `c = |Σx|/Σ|x|` measures how much survives: at SE-Sto it
is 0.017 for H, so a 2 % per-slot difference reads as −30 %. Report regression
slope and RMSE alongside, and the absolute difference in budget units — a
percentage of a small annual budget is not comparable with a percentage of a
large one. Cumulating without prior QC is not a defensible comparison at all.

**Trimming can move a cumulative difference either way.** Removing the largest 1 %
of |ΔH| removes whichever sign dominates those slots in magnitude, so the
remaining sum can move further from zero, not toward it (BE-Dor H: −9.3 % → −13.3 %).

**Timestamps.** fluxit's store summary is slot-START in UTC; EddyPro's FLUXNET is
slot-END in local time. The output CSVs share EddyPro's convention. Aligning on
rank correlation of a covariance fails at contaminated sites — at UK-AMo it
returned 0.069 and a spurious +2.5 h shift until the outliers were masked.
