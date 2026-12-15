# Column Filtering Stages

Every stage where columns/variables get filtered, selected, classified,
or excluded in the pipeline -- from raw file loading through to flux output.

> **Anchored on symbols, not line numbers.** This table originally cited line
> numbers; every one of them had drifted by 2026-09-07 (`io.py` grew past its
> cited ranges, `run.py` went from ~1200 to 3323 lines). Cite the enclosing
> function so the reference survives the next edit -- `grep -n "def <name>"`.

## Filtering chain

Verified against the code on **2026-09-07**.

| # | Where | Trigger | What happens |
|---|-------|---------|-------------|
| **1** | `io.py` &rarr; `profile_stored_columns()` | Profile VID list | Only `expected_cols` columns loaded; `IGNORE` markers dropped |
| **2** | `io.py` &rarr; `profile_mf_skip_mask()` | MF/MR dedup | MF column dropped when MR from same instrument exists |
| **3** | `io.py` &rarr; `apply_profile_to_frame()` | `TIMESTAMP@` prefix | TIMESTAMP columns parsed to index, removed from columns |
| **4** | `io.py` &rarr; `apply_profile_to_frame()` | Instrument metadata | Builds `vid_type_map` / `vid_inst_map` (anemometer vs gas_analyzer) -- not a drop, but a classification that gates downstream stages |
| **5** | `steps/raw/convert_gas_mf_to_mr.py` | MF&rarr;MR conversion | MF column physically dropped after conversion to MR |
| **6** | -- | -- | *Removed.* A hardcoded row-level rule NaN'd every sonic variable wherever any one of them was NaN. Dropped with the variable-class rework: **no sample-wise cross-column operations after timelag.** |
| **7** | `run.py` (raw ingest, after `harmonize_units_on_ingest_from_metadata`) | After unit harmonization | `d.attrs["_stat_cols"] = list(d.columns)` -- captures what's left for stats |
| **8** | `steps/stats/statistics.py` &rarr; `_statistics_default()` | `raw.stats_include` / `raw.stats_exclude` | User override: restrict which columns get any stats at all |
| **9** | `columns.py` &rarr; `is_science_column()` | Variable class | Science vars (U/V/W/T_SONIC + gas species) get full stats; everything else gets median only. **Moved out of `statistics.py`**, which now imports it, into the three-way taxonomy alongside `is_instrumental_column()` and `is_diagnostic_column()` |
| **10** | `steps/stats/statistics.py` &rarr; `_select_covariance_columns()` | Covariance selection | Covariances only for the current SA's wind + one gas variant per species per analyzer. T_CELL, PRESS_CELL, diagnostics excluded |
| **11** | `run.py` (SCF variable mapping) | Species/variable kind | SCF only for T_SONIC + gas species; wind components excluded. The former `_scf_candidate()` helper **no longer exists** -- the selection now sits in the SCF key mapping; re-derive the exact anchor before citing it |
| **12** | `run.py` (output schema build) | MR exists | MF columns + their stat/QC keys removed from the output schema. Anchor **not re-verified**; the previously cited site has moved |
| **13** | `run.py` &rarr; `parse_species_form()` call sites | Species recognition | Flux output keys only for recognized gas species |
| **14** | `reduce.py` | `is_numeric_dtype` | Diagnostics computed only for numeric columns. **Moved from `onboard.py` to `reduce.py`** by the onboard/reduce split -- onboard derives nothing |

## Attrs that carry filtering state

| Attr | Set where | Used by | Purpose |
|------|-----------|---------|---------|
| `_stat_cols` | `io.py`, `run.py` | `statistics.py` | Columns eligible for statistics |
| `_sonic_cols` | `run.py` (per-SA loop) | `statistics.py`, flux steps | Which SA's wind columns are active |
| `vid_type_map` | `io.py` | `convert_gas_mf_to_mr.py`, `statistics.py` | Classifies each column as anemometer/gas_analyzer/other |
| `vid_inst_map` | `io.py` | `statistics.py`, `spectral_corrections.py` | Which instrument each column belongs to |

## Variable-class classification

The taxonomy lives in **`columns.py`**, not in `statistics.py` -- which
imports `is_science_column` from it. Three predicates:
`is_science_column()`, `is_instrumental_column()`, `is_diagnostic_column()`.

- **Science** (full stats: mean, std, min, max, count, missing):
  U, V, W, T_SONIC, and any column where `parse_species_form(base)`
  returns a recognized gas species + measurement form (MR, MF, MD).

- **Instrumental / auxiliary** (median only):
  T_CELL, T_CELL_IN, T_CELL_OUT, PRESS_CELL, etc.

- **Diagnostic**: SA_DIAG, GA_DIAG and friends. Screened by the per-VID
  `diag_rule` mechanism (no rule = no count), and **dropped from the output
  summaries**. See [diagnostic-filtering.md](diagnostic-filtering.md).

## Covariance column selection

`_select_covariance_columns()` in `statistics.py` selects which columns
enter the covariance matrix:

1. Wind components from the current sonic anemometer: U, V, W, T_SONIC
   (from `d.attrs["_sonic_cols"]`)
2. One gas variant per species per analyzer, selected by path type:
   - **Closed-path**: MR > MF > MD
   - **Open-path**: MD preferred (unless `allow_openpath_mr=true`)

Auxiliary columns (cell temperatures, pressures, diagnostics) are
**never** included in the covariance matrix.

## MF/MR handling

MF (mole fraction) columns are progressively eliminated when MR
(mixing ratio) equivalents exist from the same instrument:

1. Dropped at load if MR exists in profile (Stage 1-2)
2. Dropped after MF->MR conversion (Stage 5)
3. Skipped in covariance selection -- MR preferred (Stage 10)
4. Skipped for SCF computation (Stage 11)
5. Removed from output schema entirely (Stage 12)

## Example: DE-Geb (40-column GHG file)

Raw file has 40 columns. After the filtering chain:

- **Stage 1**: 21 IGNORE columns dropped, leaving 19
- **Stage 2-3**: MF columns dropped (MR exists), TIMESTAMP to index -> ~12 columns
- **Stages 4-7**: Classification only, no further drops (the sonic NaN
  propagation that used to sit here was removed -- see Stage 6)
- **Stage 9**: T_CELL_IN, T_CELL_OUT, PRESS_CELL get median only; SA_DIAG and
  GA_DIAG are diagnostics and leave the output summaries entirely
- **Stage 10**: Covariance matrix: U@A, V@A, W@A, T_SONIC@A, CO2_MIXING_RATIO@B, H2O_MIXING_RATIO@B (6 columns)
- **Stage 13**: Flux output: CO2, H2O only

The auxiliary variables flow through but are increasingly marginalized.
They don't pollute covariances or fluxes, but they do occupy output
columns (with median values).

## Config keys for manual control

```ini
[raw]
; Restrict which columns get statistics (comma-separated bases)
stats_include = U,V,W,T_SONIC,CO2_MIXING_RATIO,H2O_MIXING_RATIO
; Or exclude specific columns
stats_exclude = SA_DIAG,GA_DIAG,T_CELL,T_CELL_IN,T_CELL_OUT,PRESS_CELL
```

These are rarely needed because the automatic filtering (Stages 9-10)
already excludes non-science columns from full stats and covariances.
