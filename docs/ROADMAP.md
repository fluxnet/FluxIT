# FluxIT roadmap

What FluxIT does not do yet, and what is planned, by area. It is written for
users, who want to know what they may run into, and for contributors, who want
to know where help is useful. Nothing here comes with a date. The science
behind what FluxIT does today is in [`DESIGN.md`](DESIGN.md); every project
key is in [`CONFIG.md`](CONFIG.md).

## Known limitations a user would hit

- **Some unit spellings are not read yet.** In a variable's declared source
  units, `ppb` and `ppmv` are not recognised, and a temperature in degrees
  Celsius must be written `degC`: `C`, `deg C`, `deg_C` and `oC` are refused
  (`C` alone would mean coulomb). Biomet tables that declare their own units in a header are not affected.
- **Clocks that follow daylight saving time are refused.** Raw time stamps
  must be in UTC or in local standard time.
- **A changes file cannot remove a metadata key**: an empty cell keeps the
  previous value. Moving platforms (a site whose position changes) are not
  supported.
- **Sonic anemometers outside the Campbell EC100 family** have no built-in
  rule for their diagnostic word: declare one per variable
  ([diagnostic filtering](design/diagnostic-filtering.md)).
- **Instrument entries.** Some instruments in the registry still lack a
  sourced specification (path lengths, tube bores, response times); for those
  the station's metadata must declare the missing values
  ([instrument registry](INSTRUMENT_REGISTRY.md)).
- **Gases never run on real data.** CO, NO, SO2, COS, HCHO, CH3OH and C5H8
  are in the species registry but have not been processed from a real record.
- **Biomet data are not cleaned**: no range, stuck-value or spike checks on
  biomet columns, and VPD, albedo and net radiation are not derived.

## Raw processing

- Resample raw data onto the expected time grid, so that loggers which drop
  rows silently are caught by the gap tests.
- The second despiking method is a placeholder; it is to be implemented or
  removed. The running-median detrend has only an approximate high-pass
  correction, and the ALS detrend none.
- Optional decoders that turn an instrument's diagnostic word into named bits.
- QC tests report statistics today; per-test pass/fail flags against
  thresholds are planned.
- Compute block statistics on the series before interpolation, and use the
  interpolated series for spectra only.
- Anchor the slot grid to local standard time, so hourly slots at sites with
  a half-hour UTC offset start on the local hour.

## Corrections

- **Spectral corrections**: tie the transfer function to the time-lag method
  ([cospectral transfer function and time lag](design/cospectral-tf-and-timelag.md));
  this changes fluxes, most of all closed-path H2O. Then transfer-function
  classes by wind speed and stability, and cross-spectral products (coherence,
  phase).
- **Methane from open-path analysers**: the spectroscopic multipliers of the
  LI-7700 (McDermitt et al. 2011) are not applied yet.
- **Not implemented**: the open-path surface-heating correction, the
  angle-of-attack correction, and a WPL bypass for incompressible flow
  (aquatic eddy covariance).
- **Concentration drift**
  ([concentration-drift correction](design/concentration-drift.md)): only one
  vendor's calibration files are parsed, other curves are declared by hand;
  the offset method's per-slot shift is not written to the output yet.
- **Tilt correction** ([planar fit](design/planar-fit.md)): a single-slot
  planar fit and a quadratic tilt surface are planned.
- **Storage term from profiles** is not computed yet.

## Assessments

- The spectral and time-lag assessments are fitted over the whole record, not
  period by period across instrument changes as the planar fit already is.
- More change models in `assess changes` ([changes](design/changes.md)):
  the cut-off frequency, then a north offset against a biomet wind direction.
- A humidity class for the time lag read from the closed-path cell rather
  than from biomet ([time-lag optimisation](design/timelag-optimisation.md)).

## Output

- An optional fixed-schema FLUXNET writer, so every file carries the same
  columns whatever the site measures.
- Per-axis sonic offsets in the output, and QC labels aligned with the ICOS
  naming.
- Not planned: footprint columns in the flux output.

## Metadata, units and input

- Read `ppb`, `ppmv` and the common Celsius spellings in declared units
  (see the first section).
- Turn a logger configuration that changes over time into a metadata changes
  file.
- Biomet ([biomet onboarding](design/biomet-onboarding.md)): cleaning,
  merging several sources, and the derived variables above.

## Performance

- The parallel speed-up is about 3–4× on 8 workers; the cause of the
  shortfall is not known yet.
- A flux-level cache, a cheaper in-situ spectral integration, a profiling
  option and a synthetic benchmark site.

## Testing and release

- Wider lint rules in continuous integration and a coverage figure.
- A citation file and a DOI for each release; a description paper is in
  preparation.
- Re-run the validation sites at each release, and grow
  [`DESIGN.md`](DESIGN.md) into the methods paper.

## Contributing

An item here is an invitation. Read the linked design document first where
there is one; changes to anything that alters a computed number need the
reasoning and the equations in `DESIGN.md` alongside the code.
