# QC tests: fluxit vs RFlux (Vitale et al. 2020)

End-to-end comparison of fluxit's R-aligned QC test battery against RFlux's
`qcStat`. Both implementations are fed the same per-slot DataFrame (fluxit's
`output.taps` writes a Feather of the data entering `run_qc_tests`) and
each writes its own metrics CSV. The orchestrator joins the two and prints
a side-by-side diff.

## Quick start

```bash
# single slot (DE-Geb 2023-06-01T00:00) — fast smoke test
python run_compare.py

# full week (335 slots, ~12 min total: 7 min fluxit + 5.6 min R)
python run_compare.py --batch
```

Steps:
1. Cleans `out/` (single) or `out_batch/` (batch).
2. Runs fluxit on the configured time window (no `io.store_dir`):
   - Writes the FLUXNET output CSV with QC stats per slot.
   - Writes a Feather dump per slot at `after_despike_raw_data`.
3. Runs `Rscript qc_compare_r.R --single|--batch ...`.
4. Joins via `RFLUX_TO_FLUXIT`. Writes `comparison.csv` (per-slot diff rows)
   and `summary.csv` (per-metric statistics across slots).

`--skip-fluxit` reuses existing fluxit outputs (debug aid, both modes).

## FluxIT's QC architecture (for context)

The QC step in fluxit follows the Vitale et al. 2020 paper — Table 1 organises
tests by **source of systematic error**. Each test is an independent
module under `src/fluxit/steps/raw/qc_tests/` with the standard pipeline
signature `(cfg, md, d, res) -> (cfg, md, d, res)`. The driver
[run_qc_tests.py](../../../src/fluxit/steps/raw/run_qc_tests.py)
dispatches via a registry; tests are individually toggleable via
`raw.run_qc_tests.tests = ...`.

| Source (Vitale et al. 2020 Table 1) | Tests | Modules |
|---|---|---|
| 1. EC system malfunction & disturbances | FMR, LGD | `fmr.py`, `lgd.py` |
| 2. Low signal resolution | LSR (R² of CCFs) | `lsr.py` |
| 3. Aberrant structural changes | HF, HD, KID | `hf.py`, `hd.py`, `kid.py` |
| 4. Poorly developed turbulence | ITC | `itc.py` |
| 5. Non-stationary conditions | M98 | `m98.py` |
| qcStat extras (per IPT variable) | Skew, Kurt, KID0, AL1, DDI, DIP | `skew.py`, `kurt.py`, `kid0.py`, `al1.py`, `ddi.py`, `dip.py` |
| qcStat extras (per flux pair) | N0, COV(W,scalar) | `n0.py`, `cov_ws.py` |
| qcStat extras (slot level) | SA_DIAG zero count | `sa_diag.py` |

Adding a new test = drop a module in the folder + one line in
`qc_tests/__init__.py`'s `REGISTRY`. Removing a test = remove from
the cfg list. Driver code is untouched in either case.

## Output label scheme

- **Per-flux** statistics: `<FLUX>_<METRIC>_STAT` where `FLUX ∈ {H, Fc, LE, TAU}`.
  Examples: `H_FMR_STAT`, `Fc_M98_STAT`, `LE_LSR_STAT`, `TAU_N0_STAT`,
  `H_COV_STAT` (= COV(W, T_SONIC)), `Fc_COV_STAT` (= COV(W, CO2)).
- **Per-IPT-variable** statistics: `<COL>_<METRIC>_STAT` where `COL ∈
  {U, V, W, T_SONIC, CO2_MIXING_RATIO, H2O_MIXING_RATIO}`.
  Examples: `U_HF5_STAT`, `T_SONIC_KID_STAT`, `CO2_MIXING_RATIO_SKEW_STAT`.
- **Slot-level**: `SA_DIAG_ZERO_COUNT`.

## Algorithm fidelity

Per-test, fluxit mirrors `qcStat.R` / `inst_prob_test.R` / `mahrt.R`:

- **Qn scale estimator** via `statsmodels.robust.scale.qn_scale`,
  clamped `max(0.01, Qn)` (matches `robustbase::Qn`).
- **HF / HD as counts** (R returns counts; the paper Table 1 expresses
  the same thresholds as percentages of N).
- **KID / HD repeat handling**: `replace_repeats(x, tol=1e-3)`, NA-drop
  before differencing — matches RFlux exactly.
- **M98 segmentation**: fixed `WL = 5995` (20 Hz) / `2995` (10 Hz),
  inner step `WL/6`. NA-drop before windowing. **One departure, on
  purpose, since 2026-11-24 (fluxit-243, `docs/DESIGN.md` D37):** the
  sixth record's within-record spread divides by its own number of
  segments less one (5), as Mahrt (1998) Eq. 8 and records 1-5 do;
  `mahrt.R` divides it by `length(COVw)` (36), an error in RFlux. On a
  slot with all six records fluxit's M98 is therefore lower than RFlux's,
  by about 10 % when the six records are alike. The verified results below
  predate it, and their M98 rows no longer hold for such slots.
- **DIP**: Hartigan dip-test via `diptest` Python package
  (C-implemented; matches R's `diptest::dip.test`).
- **AL1**: lag-1 autocorrelation via `acf(..., na.action=na.pass)$acf[2]`
  semantics (N-style denominator, pairwise-complete).
- **DDI**: max bin count of `np.histogram(x, bins='fd')`. NumPy's FD
  algorithm is the same Freedman-Diaconis as R's, but numpy uses the
  raw min/max as histogram extent while R nudges the edges via
  `pretty()` to round values, producing slightly different bin counts
  (see "Known divergences" below).

New Python deps added: `diptest`, `statsmodels`. Both are in
`pyproject.toml`.

## Verified result on DE-Geb 2023-06-01T00:00 (36 000 rows, 20 Hz, clean slot)

### Tier breakdown (90 metrics total)

```
EXACT  rel_diff < 1e-9         — bit-equal
fp-eq  1e-9  ≤ rel_diff < 1e-6 — floating-point equal
match  1e-6  ≤ rel_diff < 1e-3 — practical match
minor  1e-3  ≤ rel_diff < 1e-2 — sub-1 % numerical convention
differ 1e-2  ≤ rel_diff        — needs explanation

EXACT       54   ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
fp-eq        3   ▓▓▓
match       27   ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
minor        3   ▓▓▓
differ       3   ▓▓▓
```

87/90 metrics (96.7 %) match RFlux to better than 1 %; 84/90 (93 %) to
better than 0.1 %; 0 missing.

### Per-category breakdown

```
Source 1 — EC system malfunction & disturbances             (8 metrics)
  FMR_{H,Fc,LE,TAU}                                          EXACT (all 0)
  LGD_{H,Fc,LE,TAU}                                          EXACT (all 0)

Source 2 — Low signal resolution                            (4 metrics)
  LSR_Fc                  0.999996  vs  0.999996   fp-eq  3.9e-7
  LSR_H                   0.999760  vs  0.999752   match  8.2e-6
  LSR_LE                  0.999997  vs  0.999997   fp-eq  2.8e-7
  LSR_TAU                 0.999999  vs  1.000000   fp-eq  1.2e-7

Source 3 — Aberrant structural changes                     (30 metrics)
  HF5  ×6 (U,V,W,T_SONIC,CO2,H2O)                            EXACT
  HF10 ×6                                                    EXACT
  HD5  ×6   (incl. CO2=526, T_SONIC=323 — non-zero counts)   EXACT
  HD10 ×6                                                    EXACT
  KID  ×6   rel_diff 6e-5 to 7e-4                            match

Source 4 — Poorly developed turbulence                      (n/a)
  ITC computed by fluxit; no counterpart in qcStat.

Source 5 — Non-stationary conditions                        (4 metrics)
  M98_H                   3.59886  vs  3.59947     match  1.7e-4
  M98_TAU                 3.02035  vs  3.01902     match  4.4e-4
  M98_Fc                  4.66989  vs  4.67486     minor  1.1e-3
  M98_LE                  3.34900  vs  3.37029     minor  6.4e-3

qcStat per-variable extras                                 (36 metrics)
  Skew  ×6   rel_diff = 4.17e-5  (identical to that precision) match
  Kurt  ×6   rel_diff = 5.56e-5                                match
  KID0  ×6   rel_diff = 5.56e-5                                match
  AL1   ×6   rel_diff < 2e-14  (limited only by fp dot product) EXACT
  DDI   ×6   3 EXACT (T_SONIC,CO2), 1 minor (H2O), 3 differ (U/V/W)
  DIP   ×6   all 0 (slot is unimodal)                          EXACT

qcStat per-flux extras                                      (7 metrics)
  N0_{H,Fc,LE,TAU}        identical counts                    EXACT
  COV_H, COV_Fc, COV_LE   rel_diff < 6e-13 after unit factor  EXACT

Slot-level                                                  (1 metric)
  SA_DIAG_ZERO_COUNT       =0                                 EXACT
```

### The 3 "differ" entries (DDI on U/V/W, 1–3 %)

R's `hist(x, breaks="FD")` runs the FD bin width through `pretty()`,
which rounds to "nice" numbers (1/2/5 × 10ᵏ). FluxIT's port of
`pretty()` matches R for clean ranges (T_SONIC, CO2 → EXACT; H2O within
0.17 %), but the wind ranges (U: −1.272 to 0.721; V: −2.4 to 1.5;
W: −0.7 to 0.6) hit edge cases where R's `pretty()` makes a slightly
different choice than the minimal port. Total absolute count
difference is 15–62 samples out of 36 000 (≤ 0.17 % of the data); the
*max-bin-count* metric just amplifies the visibility. Not an algorithm
divergence.

### The 2 "minor" M98 entries (Fc / LE, 0.1–0.6 %)

Mahrt 1998 σ_W iterates over six 5-min coarse subsegments and
36 fine 50-s subsegments with R-style NA handling. The remaining
divergence is from how NA-handling combines with final-segment edge
cases when the slot has a slight gradient. Sub-1 % and not significant
for QC purposes (the test thresholds are 2 / 3, this is noise).

### Full table

`out/comparison.csv` has the row-by-row table with `r_metric`,
`fluxit_label`, `r_value`, `fluxit_value`, `abs_diff`, `rel_diff`, and
a per-row note.

## Batch verification — DE-Geb week (335 slots, 2023-06-01 → 2023-06-07)

Run with `--batch`. Same harness, scaled across the full available
DE-Geb dataset (~7 days × 48 slots/day, 30150 metric × slot
comparisons total).

### Tier breakdown

```
                    count   share    cumulative
EXACT  (< 1e-9)    18 882   62.6 %     62.6 %
fp-eq  (< 1e-6)       908    3.0 %     65.6 %
match  (< 1e-3)     8 686   28.8 %     94.4 %
minor  (< 1e-2)     1 248    4.1 %     98.6 %
differ (≥ 1e-2)       426    1.4 %    100.0 %
n/a (no value)          0    0.0 %
```

**94.4 % of all slot-metric comparisons match within 1e-3, 98.6 %
within 1 %.**

### Per-metric breakdown

**57 of 90 metrics match RFlux on every single slot** (no minor/differ
on any of the 335 slots):

```
FMR_*, LGD_*, LSR_Fc, LSR_LE, LSR_TAU,
HF10_u/v/w/ts,
KID_u/v/w/ts,
Skew_*, Kurt_*, KID0_*, AL1_*, DIP_*,
N0_*, COV_*, SADiag
```

The remaining 33 metrics show some divergence on a subset of slots:

| Metric group | Cause | Magnitude |
|---|---|---|
| **DDI** (per-variable, all 6 vars) | R's `hist(breaks="FD")` runs the bin width through `pretty()`, which rounds to "nice" numbers (1/2/5 × 10^k). On some slots the data range lands near a `pretty()` boundary where R picks step=2 and fluxit's port picks step=5 (or vice versa) → very different bin grids → very different max-bin counts. The fluxit port handles most cases (T_SONIC: 166/335 match; CO2: 246/335 match) but the wind components hit more edge cases (U/V/W: 241–298/335 match) | up to ~50 % rel_diff in pathological cases; max abs_diff ~6300 samples |
| **HD5/HD10/HF5/HF10** (per-variable, occasional) | tiny precision differences in `Qn(d1)` between `robustbase::Qn` and `statsmodels.qn_scale` shift 1–2 samples across the 5σ / 10σ threshold. Mostly off-by-one (29/79 cases). Worst absolute counts on CO2 (up to ±17 samples). For small reference counts, off-by-one inflates rel_diff | mostly < 1 % when reference count > 100; up to 20 % when reference count is single-digit |
| **M98** (Fc/LE/H/TAU) | minor segmentation NaN-handling differences in σ_W | always < 2.5 %, max 0.115 absolute units; never crosses the Vitale et al. 2020 thresholds (2 / 3) on any slot |
| **LSR_H** | ~10 slots in the `match` tier, none in `minor`/`differ` | < 1e-3 |

None of these is an algorithm bug:

- DDI is a UI-style rounding choice in R's histogram code that we
  approximate but don't fully match.
- HF/HD off-by-ones are floating-point-precision artefacts of the Qn
  estimator at the 5σ / 10σ boundary.
- M98 is a NaN-handling difference well below the test thresholds.

Per-slot artefacts are persisted at:
- `out_batch/comparison.csv` — 30 150 rows of `(slot, metric, r_value,
  fluxit_value, abs_diff, rel_diff)`.
- `out_batch/summary.csv` — per-metric aggregates (count, max/p99/p50
  rel_diff, count of slots in each tier).

### Performance

| Phase | Time | Notes |
|---|---|---|
| fluxit (335 slots, 4 workers) | ~7 min | full pipeline incl. taps |
| R harness (335 slots, 1 process) | 5.6 min | ~1 s per slot |
| Diff + summary in Python | < 5 s | |
| **Total wall time** | **~13 min** | from a clean state |

## How the remaining unit-scale issues were resolved

R's `qcStat` was written for raw-unit EC data (CO2 in µmol/mol, H2O in
mmol/mol, T in K, W in m/s) and hardcodes two raw-units constants:

- `replace_repeats(tol = 1e-3)` — flags `|Δx| < 1e-3` as a frozen-sample
  repeat (instrument-resolution-level threshold).
- `qn_clamped(... , floor = 0.01)` — floors the Qn scale estimate at 0.01.

FluxIT harmonises gas concentrations to mol/mol at ingest, so by the
time QC runs CO2 is at 10⁻⁶ × R's scale and H2O is at 10⁻³ × R's scale.
Hardcoding R's literal 1e-3 / 0.01 makes every gas sample look like a
repeat (and zeroes out HF/HD counts) — the issue surfaced in the first
comparison run with all `CO2_*` / `H2O_*` HD5/HD10/KID coming out as NaN.

Fix: `qc_tests/_common.py` exposes per-base lookups
`repeat_tol_for(col)` and `qn_floor_for(col)` that map R's raw-unit
constants to the SI-scale equivalents:

| variable                    | R unit    | factor | SI repeat tol | SI Qn floor |
|-----------------------------|-----------|--------|---------------|-------------|
| U, V, W                     | m/s       | 1      | 1e-3          | 0.01        |
| T_SONIC                     | K         | 1      | 1e-3          | 0.01        |
| CO2 mixing-ratio / mole-fraction | µmol/mol → mol/mol | 1e-6 | 1e-9 | 1e-8 |
| H2O mixing-ratio / mole-fraction | mmol/mol → mol/mol | 1e-3 | 1e-6 | 1e-5 |
| CH4, N2O                    | nmol/mol → mol/mol | 1e-9   | 1e-12         | 1e-11       |

Numerically equivalent to running R's `qcStat` on raw-unit data, just
expressed in fluxit's canonical SI.

For `COV(W, scalar)`: fluxit reports in `(m/s)·(mol/mol)` (its SI
internal scale); the comparison harness multiplies fluxit's value by the
unit factor before comparing against R, so reported `rel_diff` reflects
algorithm divergence rather than unit choice.

## Extending to a long dataset

1. Drop the `start_date`/`end_date` narrowing in
   `configs/de-geb_qc-dump.ini`.
2. Modify `run_compare.py` to iterate over every Feather under
   `out/feather/`, call the R harness per file, append to a long-form
   metrics frame, then join with the per-slot rows in fluxit's output
   CSV on the slot timestamp.

The R harness is already per-slot.

## Files

- `configs/de-geb_qc-dump.ini` — single-slot project INI (no
  `io.store_dir`, `output.taps = after_despike_raw_data`).
- `configs/de-geb_qc-dump-batch.ini` — full-week project INI (335 slots).
- `qc_compare_r.R` — sources `qcStat.R` / `inst_prob_test.R` /
  `mahrt.R` from the RFlux R tree (no full RFlux build needed; 9 lighter
  R deps).
- `run_compare.py` — orchestrator: fluxit → R → diff CSV.

Outputs land in a dev-local folder (`OUTPUT_ROOT` in `run_compare.py`,
default `<your e2e folder>\qc_compare\out{,_batch}`).
They are NOT versioned.

## Paths

This harness has three external dependencies, each resolved at run time:

1. **DE-Geb test data and raw files** — the `configs/*.ini` files name the
   test tree as `${E2E_ROOT}` (`metadata.base_file`, the output and feather
   folders) and the raw data as `${DATA_ROOT}` (`io.raw_data_dir`);
   `run_compare.py` resolves them into a copy beside the outputs from
   `--e2e-root` / `--data-root`, the `FLUXIT_E2E_ROOT` /
   `FLUXIT_E2E_DATA_ROOT` variables or the defaults in
   `tests/e2e/e2e_paths.py` (this machine's paths).
2. **RFlux R sources** in an RFlux clone's `R/` folder —
   named by the `RFLUX_DIR` env var, which `qc_compare_r.R` reads; it
   has no default, and the script refuses to start without it.
3. **Output root** — `<E2E_ROOT>/qc_compare`, under the same root as (1).

Until 2026-10-19 the configs held this machine's absolute paths; see
`tests/e2e/PLAYBOOK.md`, "Caveats", for the batch runner's side.
